#pragma once
// ae/platform/ui_bridge.hpp — Header-only Direct Wiring between ae::platform::Happen and ae::ui.
// Routes IME composition/commit/backspace, pointer hover/click hit-test, Tab/directional focus,
// resize geometry, and window focus-lost release without coupling ae_ui to SDL3.

#include "ae/platform/window.hpp"
#include "ae/ui/frame_bridge.hpp"

#include <cstdint>
#include <vector>

namespace ae::platform {

struct PlatformUiBridgeState {
    uint32_t viewportW = 1280u;
    uint32_t viewportH = 720u;
    float    dpiScale  = 1.0f;
    uint32_t modMask   = ae::ui::AE_MOD_NONE;
    bool     lShiftDown = false;
    bool     rShiftDown = false;
    bool     lCtrlDown  = false;
    bool     rCtrlDown  = false;
    bool     lAltDown   = false;
    bool     rAltDown   = false;
};

inline void dispatchHappenToUi(const Happen& h,
                               const ae::ui::LayoutResult& layout,
                               PlatformUiBridgeState& state,
                               ae::ui::UiInputState& uiState,
                               ae::ui::ImeTextBuffer& ime,
                               ae::ui::ActionMapper& actionMapper,
                               std::vector<ae::ui::UiEvent>& outUiEvents,
                               std::vector<ae::ui::AeUiActionEvent>& outActionEvents) {
    switch (h.kind) {
        case Happen::Resized:
            if (h.pixelWidth > 0)  state.viewportW = static_cast<uint32_t>(h.pixelWidth);
            if (h.pixelHeight > 0) state.viewportH = static_cast<uint32_t>(h.pixelHeight);
            if (h.dpiScale > 0.0f) state.dpiScale  = h.dpiScale;
            break;

        case Happen::TextEditing:
            ime.set_composition(h.text);
            break;

        case Happen::TextInput:
            ime.commit_text(h.text);
            break;

        case Happen::Blur:
            state.lShiftDown = false;
            state.rShiftDown = false;
            state.lCtrlDown  = false;
            state.rCtrlDown  = false;
            state.lAltDown   = false;
            state.rAltDown   = false;
            state.modMask    = ae::ui::AE_MOD_NONE;
            uiState.on_window_focus_lost(actionMapper, ime, outUiEvents, outActionEvents);
            break;

        case Happen::Point: {
            const float px = h.x * static_cast<float>(state.viewportW);
            const float py = h.y * static_cast<float>(state.viewportH);
            uiState.on_pointer_move(layout, px, py, outUiEvents);
            break;
        }

        case Happen::Button: {
            auto updateModBit = [&](uint32_t bit, bool active) noexcept {
                if (active) state.modMask |= bit;
                else state.modMask &= ~bit;
            };
            if (h.name == "Shift" || h.name == "LShift") {
                state.lShiftDown = h.down;
                updateModBit(ae::ui::AE_MOD_SHIFT, state.lShiftDown || state.rShiftDown);
            } else if (h.name == "RShift") {
                state.rShiftDown = h.down;
                updateModBit(ae::ui::AE_MOD_SHIFT, state.lShiftDown || state.rShiftDown);
            } else if (h.name == "Ctrl" || h.name == "LCtrl") {
                state.lCtrlDown = h.down;
                updateModBit(ae::ui::AE_MOD_CTRL, state.lCtrlDown || state.rCtrlDown);
            } else if (h.name == "RCtrl") {
                state.rCtrlDown = h.down;
                updateModBit(ae::ui::AE_MOD_CTRL, state.lCtrlDown || state.rCtrlDown);
            } else if (h.name == "Alt" || h.name == "LAlt") {
                state.lAltDown = h.down;
                updateModBit(ae::ui::AE_MOD_ALT, state.lAltDown || state.rAltDown);
            } else if (h.name == "RAlt") {
                state.rAltDown = h.down;
                updateModBit(ae::ui::AE_MOD_ALT, state.lAltDown || state.rAltDown);
            }

            ae::ui::MouseButton mb{};
            if (ae::ui::mouseButtonFromPlatformName(h.name, mb)) {
                if (mb == ae::ui::MouseButton::LEFT) {
                    const float px = h.x * static_cast<float>(state.viewportW);
                    const float py = h.y * static_cast<float>(state.viewportH);
                    uiState.on_pointer_button(layout, px, py, h.down, outUiEvents);
                }
                actionMapper.on_physical_input(
                    ae::ui::InputDevice::MOUSE, static_cast<uint32_t>(mb), h.down, state.modMask, outActionEvents);
                break;
            }

            ae::ui::GamepadButton gb{};
            if (ae::ui::gamepadButtonFromPlatformName(h.name, gb)) {
                actionMapper.on_physical_input(
                    ae::ui::InputDevice::GAMEPAD, static_cast<uint32_t>(gb), h.down, state.modMask, outActionEvents);
                break;
            }

            const ae::ui::KeyCode kc = ae::ui::keyCodeFromPlatformName(h.name);
            if (h.down) {
                if (kc == ae::ui::KeyCode::BACKSPACE) {
                    ime.backspace();
                } else if (kc == ae::ui::KeyCode::TAB) {
                    const auto dir = (state.modMask & ae::ui::AE_MOD_SHIFT)
                        ? ae::ui::FocusMoveDir::PREV : ae::ui::FocusMoveDir::NEXT;
                    uiState.move_focus(layout, dir, outUiEvents);
                } else if (!ime.is_composing()) {
                    if (kc == ae::ui::KeyCode::UP)    uiState.move_focus(layout, ae::ui::FocusMoveDir::UP, outUiEvents);
                    if (kc == ae::ui::KeyCode::DOWN)  uiState.move_focus(layout, ae::ui::FocusMoveDir::DOWN, outUiEvents);
                    if (kc == ae::ui::KeyCode::LEFT)  uiState.move_focus(layout, ae::ui::FocusMoveDir::LEFT, outUiEvents);
                    if (kc == ae::ui::KeyCode::RIGHT) uiState.move_focus(layout, ae::ui::FocusMoveDir::RIGHT, outUiEvents);
                }
            }

            // Suppress non-IME game shortcuts while IME composition / text input is active.
            if (kc != ae::ui::KeyCode::NONE && !(h.imeActive && h.down)) {
                actionMapper.on_physical_input(
                    ae::ui::InputDevice::KEYBOARD, static_cast<uint32_t>(kc), h.down, state.modMask, outActionEvents);
            }
            break;
        }

        default:
            break;
    }
}

} // namespace ae::platform
