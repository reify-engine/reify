// engine/modules/platform/src/action_map.cpp — Game-declared AeActionMap -> AeInputEventV3 normalization.

#include "ae/platform/action_map.hpp"

#include <algorithm>
#include <cstring>

namespace ae::platform {

namespace {

int64_t detRoundScaled(float v, int32_t scale) noexcept {
    const double scaled = static_cast<double>(v) * static_cast<double>(scale);
    return (scaled >= 0.0) ? static_cast<int64_t>(scaled + 0.5)
                           : static_cast<int64_t>(scaled - 0.5);
}

std::string canonicalButtonName(std::string_view name) {
    if (name == "LeftShift" || name == "LShift") return "Shift";
    if (name == "RightShift")                    return "RShift";
    if (name == "LeftCtrl"  || name == "LCtrl")  return "Ctrl";
    if (name == "RightCtrl")                     return "RCtrl";
    if (name == "LeftAlt"   || name == "LAlt")   return "Alt";
    if (name == "RightAlt")                      return "RAlt";
    return std::string(name);
}

} // namespace

void AeActionMap::clear() {
    buttons_.clear();
    axes_.clear();
    heldButtons_.clear();
    hasTextCommit_ = false;
    textCommitAction_ = 0u;
    textCommitSource_ = 0u;
    hasPointerMotion_ = false;
    pointerMotionAction_ = 0u;
    pointerMotionSource_ = 1u;
    hasWheel_ = false;
    wheelAction_ = 0u;
    wheelSource_ = 1u;
    wheelScale_ = 1000;
}

void AeActionMap::bindButton(AeActionBinding binding) {
    binding.buttonName = canonicalButtonName(binding.buttonName);
    buttons_.push_back(std::move(binding));
}

void AeActionMap::bindAxis(AeAxisBinding binding) {
    axes_.push_back(std::move(binding));
}

void AeActionMap::bindTextCommit(uint32_t actionId, uint32_t sourceId) {
    hasTextCommit_    = true;
    textCommitAction_ = actionId;
    textCommitSource_ = sourceId;
}

void AeActionMap::clearTextCommit() {
    hasTextCommit_ = false;
}

void AeActionMap::bindPointerMotion(uint32_t actionId, uint32_t sourceId) {
    hasPointerMotion_    = true;
    pointerMotionAction_ = actionId;
    pointerMotionSource_ = sourceId;
}

void AeActionMap::clearPointerMotion() {
    hasPointerMotion_ = false;
}

void AeActionMap::bindWheel(uint32_t actionId, uint32_t sourceId, int32_t scale) {
    hasWheel_    = true;
    wheelAction_ = actionId;
    wheelSource_ = sourceId;
    wheelScale_  = (scale > 0) ? scale : 1000;
}

void AeActionMap::clearWheel() {
    hasWheel_ = false;
}

uint32_t AeActionMap::translate(const Happen& h,
                                uint64_t tick,
                                uint32_t& ioNextCommandId,
                                std::vector<AeInputEventV3>& outEvents,
                                std::vector<uint8_t>& outPayload,
                                ActionTranslateReport* outReport,
                                bool windowFocused) const {
    uint32_t emitted = 0u;
    const bool effectiveFocused = h.windowFocused && windowFocused;

    auto finishReport = [&](ActionTranslateDisposition disp, uint32_t matchedAction,
                            uint32_t firstCmd, bool allowIme) {
        if (outReport == nullptr) return;
        outReport->disposition     = disp;
        outReport->emittedCount    = emitted;
        outReport->matchedActionId = matchedAction;
        outReport->firstCommandId  = firstCmd;
        outReport->imeActive       = h.imeActive;
        outReport->allowDuringIme  = allowIme;
        outReport->windowFocused   = effectiveFocused;
    };

    if (h.kind == Happen::Blur) {
        heldButtons_.clear();
        finishReport(ActionTranslateDisposition::IgnoredEventKind, 0u, 0u, false);
        return 0u;
    }

    const bool isInputKind = (h.kind == Happen::Button || h.kind == Happen::Stick ||
                              h.kind == Happen::Point || h.kind == Happen::Wheel ||
                              h.kind == Happen::TextInput || h.kind == Happen::TextEditing);
    if (!effectiveFocused && isInputKind) {
        finishReport(ActionTranslateDisposition::WindowUnfocused, 0u, 0u, false);
        return 0u;
    }

    if (h.kind == Happen::TextEditing) {
        finishReport(h.imeActive ? ActionTranslateDisposition::ImeComposingGuard
                                 : ActionTranslateDisposition::IgnoredEventKind,
                     0u, 0u, false);
        return 0u;
    }

    if (h.kind == Happen::Button) {
        bool blockedByIme         = false;
        bool filteredRelease      = false;
        bool hasRejected          = false;
        uint32_t rejectedAction   = 0u;
        bool rejectedAllowIme     = false;

        uint32_t emittedAction    = 0u;
        uint32_t emittedFirstCmd  = 0u;
        bool emittedAllowIme      = false;

        const std::string canonName = canonicalButtonName(h.name);

        // Update live held-button set for deterministic stateful directional axis recomputation.
        if (h.down) {
            if (std::find(heldButtons_.begin(), heldButtons_.end(), canonName) == heldButtons_.end()) {
                heldButtons_.push_back(canonName);
            }
        } else {
            heldButtons_.erase(std::remove(heldButtons_.begin(), heldButtons_.end(), canonName), heldButtons_.end());
        }

        for (const auto& b : buttons_) {
            if (b.buttonName != canonName) continue;
            // IME collision guard: block game shortcut presses while IME text input is active.
            if (h.imeActive && !b.allowDuringIme && h.down) {
                blockedByIme = true;
                if (!hasRejected) {
                    hasRejected = true;
                    rejectedAction = b.actionId;
                    rejectedAllowIme = b.allowDuringIme;
                }
                continue;
            }
            if (!h.down && !b.emitOnRelease) {
                filteredRelease = true;
                if (!hasRejected) {
                    hasRejected = true;
                    rejectedAction = b.actionId;
                    rejectedAllowIme = b.allowDuringIme;
                }
                continue;
            }

            AeInputEventV3 ev{};
            ev.tick       = tick;
            ev.source     = b.sourceId;
            ev.command_id = ioNextCommandId++;
            ev.action     = b.actionId;
            ev.flags      = h.down ? 1u : 0u;
            const int64_t* vals = h.down ? b.pressValues : b.releaseValues;
            for (int i = 0; i < 4; ++i) ev.v[i] = vals[i];
            if (b.axisGroupId != 0u) {
                int64_t sumX = 0;
                int64_t sumY = 0;
                for (const auto& other : buttons_) {
                    if (other.axisGroupId != b.axisGroupId) continue;
                    if (std::find(heldButtons_.begin(), heldButtons_.end(), other.buttonName) != heldButtons_.end()) {
                        sumX += other.pressValues[0];
                        sumY += other.pressValues[1];
                    }
                }
                ev.v[0] = std::clamp<int64_t>(sumX, -1, 1);
                ev.v[1] = std::clamp<int64_t>(sumY, -1, 1);
            }
            if (b.keyCodeTag != 0 && ev.v[2] == 0) {
                ev.v[2] = b.keyCodeTag;
            }
            if (h.x >= 0.0f && h.y >= 0.0f) {
                // Mouse click normalized coords in milli-units on v[2], v[3] if default 0
                if (ev.v[2] == 0 && ev.v[3] == 0) {
                    ev.v[2] = detRoundScaled(h.x, 1000);
                    ev.v[3] = detRoundScaled(h.y, 1000);
                }
            }
            ev.payload_offset = 0u;
            ev.payload_len    = 0u;
            outEvents.push_back(ev);
            if (emitted == 0u) {
                emittedAction   = b.actionId;
                emittedFirstCmd = ev.command_id;
                emittedAllowIme = b.allowDuringIme;
            }
            ++emitted;
        }
        if (emitted > 0u) {
            finishReport(ActionTranslateDisposition::Emitted, emittedAction, emittedFirstCmd, emittedAllowIme);
        } else if (blockedByIme) {
            finishReport(ActionTranslateDisposition::ImeComposingGuard, rejectedAction, 0u, false);
        } else if (filteredRelease) {
            finishReport(ActionTranslateDisposition::ReleaseFiltered, rejectedAction, 0u, rejectedAllowIme);
        } else {
            finishReport(ActionTranslateDisposition::UnboundInput, 0u, 0u, false);
        }
        return emitted;
    }

    if (h.kind == Happen::Stick) {
        uint32_t matchedAct = 0u;
        uint32_t firstCmd   = 0u;
        for (const auto& a : axes_) {
            if (a.stickName != h.name) continue;
            AeInputEventV3 ev{};
            ev.tick       = tick;
            ev.source     = a.sourceId;
            ev.command_id = ioNextCommandId++;
            if (emitted == 0u) {
                firstCmd   = ev.command_id;
                matchedAct = a.actionId;
            }
            ev.action     = a.actionId;
            ev.flags      = 2u; // Analog axis update
            ev.v[0]       = detRoundScaled(h.x, a.scale);
            ev.v[1]       = detRoundScaled(h.y, a.scale);
            ev.v[2]       = 0;
            ev.v[3]       = 0;
            outEvents.push_back(ev);
            ++emitted;
        }
        finishReport(emitted > 0u ? ActionTranslateDisposition::Emitted
                                  : ActionTranslateDisposition::UnboundInput,
                     matchedAct, firstCmd, false);
        return emitted;
    }

    if (h.kind == Happen::Point) {
        if (hasPointerMotion_) {
            AeInputEventV3 ev{};
            ev.tick       = tick;
            ev.source     = pointerMotionSource_;
            ev.command_id = ioNextCommandId++;
            ev.action     = pointerMotionAction_;
            ev.flags      = h.relativeMouse ? (8u | 32u) : 8u; // Pointer motion (bit 5 = relative mode)
            ev.v[0]       = detRoundScaled(h.relX, 1000);
            ev.v[1]       = detRoundScaled(h.relY, 1000);
            ev.v[2]       = (h.x >= 0.0f) ? detRoundScaled(h.x, 1000) : 0;
            ev.v[3]       = (h.y >= 0.0f) ? detRoundScaled(h.y, 1000) : 0;
            outEvents.push_back(ev);
            ++emitted;
            finishReport(ActionTranslateDisposition::Emitted, pointerMotionAction_, ev.command_id, false);
            return emitted;
        }
        finishReport(ActionTranslateDisposition::UnboundInput, 0u, 0u, false);
        return 0u;
    }

    if (h.kind == Happen::Wheel) {
        if (hasWheel_) {
            AeInputEventV3 ev{};
            ev.tick       = tick;
            ev.source     = wheelSource_;
            ev.command_id = ioNextCommandId++;
            ev.action     = wheelAction_;
            ev.flags      = 16u; // Mouse wheel scroll update
            ev.v[0]       = detRoundScaled(h.wheelX, wheelScale_);
            ev.v[1]       = detRoundScaled(h.wheelY, wheelScale_);
            ev.v[2]       = (h.x >= 0.0f) ? detRoundScaled(h.x, 1000) : 0;
            ev.v[3]       = (h.y >= 0.0f) ? detRoundScaled(h.y, 1000) : 0;
            outEvents.push_back(ev);
            ++emitted;
            finishReport(ActionTranslateDisposition::Emitted, wheelAction_, ev.command_id, false);
            return emitted;
        }
        finishReport(ActionTranslateDisposition::UnboundInput, 0u, 0u, false);
        return 0u;
    }

    if (h.kind == Happen::TextInput) {
        if (hasTextCommit_ && !h.text.empty()) {
            AeInputEventV3 ev{};
            ev.tick           = tick;
            ev.source         = textCommitSource_;
            ev.command_id     = ioNextCommandId++;
            ev.action         = textCommitAction_;
            ev.flags          = 4u; // UTF-8 committed text payload
            ev.payload_offset = static_cast<uint32_t>(outPayload.size());
            ev.payload_len    = static_cast<uint32_t>(h.text.size());
            outPayload.insert(outPayload.end(), h.text.begin(), h.text.end());
            outEvents.push_back(ev);
            ++emitted;
            finishReport(ActionTranslateDisposition::Emitted, textCommitAction_, ev.command_id, true);
            return emitted;
        }
        finishReport(ActionTranslateDisposition::UnboundInput, 0u, 0u, false);
        return 0u;
    }

    finishReport(ActionTranslateDisposition::IgnoredEventKind, 0u, 0u, false);
    return emitted;
}

} // namespace ae::platform
