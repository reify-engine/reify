// engine/modules/verify/src/cli/why_causal_cli.cpp — Deterministic Why-Silent & Why-Ignored CLI commands.
// Self-registers `why-silent` and `why-ignored` via CliCommandRegistrar (zero main.cpp subcommand bloat).

#include "ae/verify/why_causal_cli.hpp"
#include "ae/verify/cli_registry.hpp"
#include "ae/abi_v3.h"
#include "ae/core/canonical_timeline.hpp"
#include "ae/core/hash.hpp"
#include "ae/json.hpp"
#include "ae/plugin_loader.hpp"
#include "ae/verify.hpp"

#if defined(AE_CLI_HAS_RUNTIME)
#include "ae/audio/audio_trace.hpp"
#include "ae/audio/device.hpp"
#include "ae/platform/action_map.hpp"
#include "ae/platform/window.hpp"
#include "ae/session/input_fate.hpp"
#include "ae/ui/input_ui.hpp"
#endif

#include <algorithm>
#include <cctype>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iostream>
#include <limits>
#include <map>
#include <set>
#include <stdexcept>
#include <string>
#include <vector>

namespace ae::verify {

namespace {

bool isAllDigits(const std::string& s) {
    if (s.empty()) return false;
    for (unsigned char c : s) {
        if (!std::isdigit(c)) return false;
    }
    return true;
}

uint64_t parseU64Strict(const std::string& s, const char* label) {
    if (s.empty()) throw std::runtime_error(std::string("Empty integer for ") + label);
    char* end = nullptr;
    const unsigned long long v = std::strtoull(s.c_str(), &end, 0);
    if (!end || *end != '\0') {
        throw std::runtime_error(std::string("Invalid integer for ") + label + ": " + s);
    }
    return static_cast<uint64_t>(v);
}

float parseFloatStrict(const std::string& s, const char* label) {
    if (s.empty()) throw std::runtime_error(std::string("Empty float for ") + label);
    char* end = nullptr;
    const float v = std::strtof(s.c_str(), &end);
    if (!end || *end != '\0') {
        throw std::runtime_error(std::string("Invalid float for ") + label + ": " + s);
    }
    return v;
}

#if defined(AE_CLI_HAS_RUNTIME)

// Canonical cue dispatch parameters shared with `reify play` (device.hpp default reverbSend = 0.25f).
constexpr float kCanonicalCueIntensity  = 0.70f;
constexpr float kCanonicalCueReverbSend = 0.25f;

std::vector<uint8_t> readOptionalFile(const std::string& path) {
    if (path.empty()) return {};
    std::ifstream f(path, std::ios::binary | std::ios::ate);
    if (!f) throw std::runtime_error("Cannot open file: " + path);
    const std::streamsize sz = f.tellg();
    if (sz < 0) throw std::runtime_error("Cannot stat file: " + path);
    std::vector<uint8_t> out(static_cast<size_t>(sz));
    f.seekg(0, std::ios::beg);
    if (sz > 0 && !f.read(reinterpret_cast<char*>(out.data()), sz)) {
        throw std::runtime_error("Failed reading file: " + path);
    }
    return out;
}

ae::platform::AeActionMap buildCanonicalActionMap() {
    ae::platform::AeActionMap actionMap;
    actionMap.bindButton({"A",           1u, 0u, {-1, 0, 0, 0}, {0, 0, 0, 0}, false, false});
    actionMap.bindButton({"D",           2u, 0u, { 1, 0, 0, 0}, {0, 0, 0, 0}, false, false});
    actionMap.bindButton({"W",           1u, 0u, { 0, 1, 0, 0}, {0, 0, 0, 0}, false, false});
    actionMap.bindButton({"S",           2u, 0u, { 0,-1, 0, 0}, {0, 0, 0, 0}, false, false});
    actionMap.bindButton({"Left",        1u, 0u, {-1, 0, 0, 0}, {0, 0, 0, 0}, false, false});
    actionMap.bindButton({"Right",       2u, 0u, { 1, 0, 0, 0}, {0, 0, 0, 0}, false, false});
    actionMap.bindButton({"Up",          1u, 0u, { 0, 1, 0, 0}, {0, 0, 0, 0}, false, false});
    actionMap.bindButton({"Down",        2u, 0u, { 0,-1, 0, 0}, {0, 0, 0, 0}, false, false});
    actionMap.bindButton({"Space",       1u, 0u, { 1, 0, 0, 0}, {0, 0, 0, 0}, false, false});
    actionMap.bindButton({"Enter",       3u, 0u, { 3, 0, 0, 0}, {0, 0, 0, 0}, false, false});
    actionMap.bindButton({"E",           4u, 0u, { 1, 0, 0, 0}, {0, 0, 0, 0}, false, false});
    actionMap.bindButton({"Q",           6u, 0u, { 1, 0, 0, 0}, {0, 0, 0, 0}, false, false});
    actionMap.bindButton({"1",           1u, 0u, { 1, 0, 0, 0}, {0, 0, 0, 0}, false, false});
    actionMap.bindButton({"2",           2u, 0u, { 2, 0, 0, 0}, {0, 0, 0, 0}, false, false});
    actionMap.bindButton({"3",           3u, 0u, { 3, 0, 0, 0}, {0, 0, 0, 0}, false, false});
    actionMap.bindButton({"MouseLeft",   10u, 1u, {1, 0, 0, 0}, {0, 0, 0, 0}, true, false});
    actionMap.bindButton({"MouseRight",  11u, 1u, {2, 0, 0, 0}, {0, 0, 0, 0}, true, false});
    actionMap.bindButton({"MouseMiddle", 12u, 1u, {3, 0, 0, 0}, {0, 0, 0, 0}, true, false});
    actionMap.bindTextCommit(5u, 0u);
    actionMap.bindPointerMotion(13u, 1u);
    return actionMap;
}

#endif // AE_CLI_HAS_RUNTIME

} // namespace

bool parseSpeedPair(const std::string& s, uint32_t& outNum, uint32_t& outDen) {
    const size_t slash = s.find('/');
    if (slash == std::string::npos) return false;
    try {
        const uint64_t n = parseU64Strict(s.substr(0, slash), "speed_num");
        const uint64_t d = parseU64Strict(s.substr(slash + 1), "speed_den");
        if (d == 0u) return false;
        outNum = static_cast<uint32_t>(n);
        outDen = static_cast<uint32_t>(d);
        return true;
    } catch (...) {
        return false;
    }
}

bool parseVec3Arg(const std::string& s, float out[3]) {
    const size_t c1 = s.find(',');
    if (c1 == std::string::npos) return false;
    const size_t c2 = s.find(',', c1 + 1u);
    if (c2 == std::string::npos) return false;
    try {
        out[0] = parseFloatStrict(s.substr(0, c1), "vec3.x");
        out[1] = parseFloatStrict(s.substr(c1 + 1u, c2 - c1 - 1u), "vec3.y");
        out[2] = parseFloatStrict(s.substr(c2 + 1u), "vec3.z");
        return true;
    } catch (...) {
        return false;
    }
}

bool parseUiRectArg(const std::string& s, uint32_t& outId, float outRect[4]) {
    std::vector<std::string> parts;
    size_t pos = 0u;
    while (pos <= s.size()) {
        const size_t next = s.find(',', pos);
        if (next == std::string::npos) {
            parts.push_back(s.substr(pos));
            break;
        }
        parts.push_back(s.substr(pos, next - pos));
        pos = next + 1u;
    }
    if (parts.size() != 5u) return false;
    try {
        outId      = static_cast<uint32_t>(parseU64Strict(parts[0], "ui_widget_id"));
        outRect[0] = parseFloatStrict(parts[1], "ui_rect.x");
        outRect[1] = parseFloatStrict(parts[2], "ui_rect.y");
        outRect[2] = parseFloatStrict(parts[3], "ui_rect.w");
        outRect[3] = parseFloatStrict(parts[4], "ui_rect.h");
        return true;
    } catch (...) {
        return false;
    }
}

void parseWhySilentSpec(const std::string& spec, WhySilentCliOptions& opts) {
    if (spec.empty()) return;
    if (spec.rfind("cause:", 0u) == 0u) {
        opts.has_cause_id   = true;
        opts.cause_event_id = parseU64Strict(spec.substr(6u), "--why-silent cause");
        return;
    }
    if (spec.rfind("cue:", 0u) == 0u) {
        opts.has_cue_id = true;
        opts.cue_id     = static_cast<uint32_t>(parseU64Strict(spec.substr(4u), "--why-silent cue"));
        return;
    }
    const size_t colon = spec.find(':');
    if (colon == std::string::npos) {
        opts.has_tick = true;
        opts.tick     = parseU64Strict(spec, "--why-silent tick");
        return;
    }
    opts.has_tick       = true;
    opts.tick           = parseU64Strict(spec.substr(0u, colon), "--why-silent tick");
    opts.has_cause_id   = true;
    opts.cause_event_id = parseU64Strict(spec.substr(colon + 1u), "--why-silent cause_event_id");
}

void parseWhyIgnoredSpec(const std::string& spec, WhyIgnoredCliOptions& opts) {
    if (spec.empty()) return;
    const size_t colon = spec.find(':');
    if (colon == std::string::npos) {
        opts.has_tick = true;
        opts.tick     = parseU64Strict(spec, "--why-ignored tick");
        return;
    }
    opts.has_tick = true;
    opts.tick     = parseU64Strict(spec.substr(0u, colon), "--why-ignored tick");
    const std::string rhs = spec.substr(colon + 1u);
    if (isAllDigits(rhs)) {
        opts.has_command_id = true;
        opts.command_id     = static_cast<uint32_t>(parseU64Strict(rhs, "--why-ignored command_id"));
    } else if (!rhs.empty()) {
        opts.key_name = rhs;
    }
}

int runWhySilentCli(const WhySilentCliOptions& opts) {
#if !defined(AE_CLI_HAS_RUNTIME)
    (void)opts;
    Json err = Json::object();
    err["status"] = "error";
    err["reason"] = "RUNTIME_UNAVAILABLE: why-silent requires ae_audio_device/ae_session build";
    std::cout << err.dump() << "\n";
    return 2;
#else
    if (opts.game_so.empty()) {
        throw std::runtime_error("why-silent requires --game <plugin.so>");
    }

    const auto cfgBytes = readOptionalFile(opts.config_path);
    const auto dpBytes  = readOptionalFile(opts.data_pack_path);

    GamePlugin plugin;
    plugin.load(opts.game_so);
    const AeGameV3* api     = plugin.v3Api();
    const AeGameSpecV3 spec = plugin.v3Spec();

    ae::core::RationalClockInfo clockInfo{};
    if (const auto cerr = ae::core::validateRationalClock(spec.clock, &clockInfo); !cerr.ok) {
        throw std::runtime_error("why-silent: " + cerr.formatted());
    }

    uint64_t seed = opts.seed;
    InputTapeV3Data tapeData;
    const bool hasTape = !opts.tape_path.empty();
    if (hasTape) {
        readAnyInputTape(opts.tape_path, tapeData);
        seed = tapeData.header.seed;
    }

    ae::audio::TickAudioPipeline pipe(seed, opts.ring_capacity, false);
    pipe.setTraceEnabled(true);
    if (opts.has_sfx_gain)    pipe.mixer().setSfxBusGainLinear(opts.sfx_gain_lin);
    if (opts.has_master_gain) pipe.mixer().setMasterGainLinear(opts.master_gain_lin);
    if (opts.cull_radius_m > 0.0f) pipe.mixer().setCullRadius(opts.cull_radius_m);
    if (opts.has_listener) {
        ae::audio::ListenerState lst{};
        lst.pos = {opts.listener_pos[0], opts.listener_pos[1], opts.listener_pos[2]};
        pipe.mixer().setListener(lst);
    }

    std::vector<float> drainBuf(ae::audio::kDeviceBlockFrames * 2u, 0.0f);

    if (hasTape) {
        ae::core::CanonicalTapeViewV3 tv{};
        tv.header        = tapeData.header;
        tv.events        = tapeData.events.empty() ? nullptr : tapeData.events.data();
        tv.event_count   = tapeData.events.size();
        tv.payload_bytes = tapeData.payload_bytes.empty() ? nullptr : tapeData.payload_bytes.data();
        tv.payload_size  = tapeData.payload_bytes.size();
        tv.is_legacy_v1  = tapeData.is_legacy_v1;

        ae::core::CanonicalStepperOptionsV3 ro{};
        ro.header_opts.is_legacy_v1 = tapeData.is_legacy_v1;
        ro.header_opts.tape_label   = "why_silent_tape";
        ro.validate_header          = true;
        ro.extract_step_events      = true;
        ro.synth_audio              = false;
        if (opts.has_tick) {
            if (opts.tick >= static_cast<uint64_t>(std::numeric_limits<uint32_t>::max())) {
                throw std::runtime_error("why-silent: --tick exceeds uint32 range");
            }
            if (tapeData.header.tick_count > 0u && opts.tick < tapeData.header.tick_count) {
                ro.has_tick_limit = true;
                ro.tick_limit     = static_cast<uint32_t>(opts.tick + 1u);
            }
        }

        ae::core::CanonicalTapeResultV3 cres{};
        const auto cerr = ae::core::runCanonicalTapeV3(
            api, spec, tv,
            cfgBytes.empty() ? nullptr : cfgBytes.data(), cfgBytes.size(),
            dpBytes.empty()  ? nullptr : dpBytes.data(),  dpBytes.size(),
            ro, cres,
            [&](const ae::core::CanonicalStepOutputV3& step, const void*, const void*) {
                if (!step.advanced) return;
                for (const auto& ae : step.audio_events) {
                    pipe.submitCueEvent(ae, seed, kCanonicalCueIntensity, kCanonicalCueReverbSend);
                }
                const uint32_t blocks = pipe.advanceTick(nullptr);
                if (opts.drain_ring) {
                    for (uint32_t b = 0u; b < blocks; ++b) {
                        pipe.ring().pullFrames(drainBuf.data(), ae::audio::kDeviceBlockFrames);
                    }
                }
            });
        if (!cerr.ok) {
            throw std::runtime_error("why-silent: " + cerr.formatted());
        }
    } else {
        const uint64_t totalTicks = opts.has_tick ? (opts.tick + 1u) : 1u;
        AlignedStateBuffer stateBuf(plugin.stateBytes(), plugin.stateAlign());
        const int rcCreate = plugin.createV3(
            seed,
            cfgBytes.empty() ? nullptr : cfgBytes.data(), static_cast<uint32_t>(cfgBytes.size()),
            dpBytes.empty()  ? nullptr : dpBytes.data(),  static_cast<uint32_t>(dpBytes.size()),
            stateBuf.data());
        if (rcCreate != AE_V3_OK) {
            throw std::runtime_error("why-silent: plugin create_v3 failed (" +
                                     plugin.formatLastError(rcCreate, stateBuf.data()) + ")");
        }

        const AeHostSpeedV3 hostSpeed = ae_host_speed_v3_make(1u, 1u);
        std::vector<AeHudSlotV2>      hudEvs(std::max<uint32_t>(spec.max_hud_slots, 64u));
        std::vector<AeContactEventV2> contactEvs(64u);
        std::vector<AeAudioEventV3>   audioEvs(64u);

        for (uint64_t t = 0u; t < totalTicks; ++t) {
            AeStepSummaryV3 sum{};
            uint32_t outRes = 0u;
            const int rcStep = plugin.stepV3(
                stateBuf.data(), nullptr, 0u, nullptr, 0u,
                &hostSpeed, &sum, nullptr, &outRes);
            if (rcStep != AE_V3_OK) {
                plugin.destroyV3(stateBuf.data());
                throw std::runtime_error("why-silent: plugin step_v3 failed at tick " + std::to_string(t));
            }

            uint32_t aCount = 0u;
            if (api->extract_step_events) {
                uint32_t hCount = static_cast<uint32_t>(hudEvs.size());
                uint32_t cCount = static_cast<uint32_t>(contactEvs.size());
                aCount          = static_cast<uint32_t>(audioEvs.size());
                int erc = api->extract_step_events(stateBuf.data(),
                                                   hudEvs.data(), &hCount,
                                                   contactEvs.data(), &cCount,
                                                   audioEvs.data(), &aCount);
                if (erc == AE_V3_ERR_BUFFER_TOO_SMALL || erc == AE_V3_ERR_TRUNCATION) {
                    if (hCount > hudEvs.size())     hudEvs.resize(hCount);
                    if (cCount > contactEvs.size()) contactEvs.resize(cCount);
                    if (aCount > audioEvs.size())   audioEvs.resize(aCount);
                    hCount = static_cast<uint32_t>(hudEvs.size());
                    cCount = static_cast<uint32_t>(contactEvs.size());
                    aCount = static_cast<uint32_t>(audioEvs.size());
                    erc = api->extract_step_events(stateBuf.data(),
                                                   hudEvs.data(), &hCount,
                                                   contactEvs.data(), &cCount,
                                                   audioEvs.data(), &aCount);
                }
                if (erc != AE_V3_OK || aCount > audioEvs.size()) {
                    plugin.destroyV3(stateBuf.data());
                    throw std::runtime_error("why-silent: extract_step_events failed at tick " +
                                             std::to_string(t) + " (rc=" + std::to_string(erc) + ")");
                }
            }
            for (uint32_t ai = 0u; ai < aCount; ++ai) {
                pipe.submitCueEvent(audioEvs[ai], seed, kCanonicalCueIntensity, kCanonicalCueReverbSend);
            }

            const uint32_t blocks = pipe.advanceTick(nullptr);
            if (opts.drain_ring) {
                for (uint32_t b = 0u; b < blocks; ++b) {
                    pipe.ring().pullFrames(drainBuf.data(), ae::audio::kDeviceBlockFrames);
                }
            }
        }
        plugin.destroyV3(stateBuf.data());
    }

    ae::audio::WhySilentQuery q{};
    q.has_tick           = opts.has_tick;
    q.tick               = opts.tick;
    q.has_cause_event_id = opts.has_cause_id;
    q.cause_event_id     = opts.cause_event_id;
    q.has_cue_id         = opts.has_cue_id;
    q.cue_id             = opts.cue_id;

    const auto report = pipe.queryWhySilent(q);
    std::cout << ae::audio::formatWhySilentJsonLine(report) << "\n";
    return 0;
#endif
}

int runWhyIgnoredCli(const WhyIgnoredCliOptions& opts) {
#if !defined(AE_CLI_HAS_RUNTIME)
    (void)opts;
    Json err = Json::object();
    err["status"] = "error";
    err["reason"] = "RUNTIME_UNAVAILABLE: why-ignored requires ae_platform/ae_ui/ae_session build";
    std::cout << err.dump() << "\n";
    return 2;
#else
    if (opts.game_so.empty()) {
        throw std::runtime_error("why-ignored requires --game <plugin.so>");
    }

    const auto cfgBytes = readOptionalFile(opts.config_path);
    const auto dpBytes  = readOptionalFile(opts.data_pack_path);
    const uint64_t actualCfgHash = cfgBytes.empty() ? 0ULL : ae::core::xxh3_64(cfgBytes.data(), cfgBytes.size(), 0ULL);
    const uint64_t actualDpHash  = dpBytes.empty()  ? 0ULL : ae::core::xxh3_64(dpBytes.data(),  dpBytes.size(),  0ULL);

    GamePlugin plugin;
    plugin.load(opts.game_so);
    const AeGameV3* api     = plugin.v3Api();
    const AeGameSpecV3 spec = plugin.v3Spec();

    ae::core::RationalClockInfo clockInfo{};
    if (const auto cerr = ae::core::validateRationalClock(spec.clock, &clockInfo); !cerr.ok) {
        throw std::runtime_error("why-ignored: " + cerr.formatted());
    }

    InputTapeV3Data tapeData;
    uint64_t seed = opts.seed;
    uint64_t targetTick = opts.has_tick ? opts.tick : 0u;
    const bool explicitSpeed = opts.has_explicit_speed || opts.speed_num != 1u || opts.speed_den != 1u;
    AeHostSpeedV3 hostSpeed = ae_host_speed_v3_make(opts.speed_num, opts.speed_den ? opts.speed_den : 1u);

    std::map<uint64_t, std::vector<AeInputEventV3>> eventsByTick;
    if (!opts.tape_path.empty()) {
        readAnyInputTape(opts.tape_path, tapeData);
        ae::core::TapeHeaderValidationOptions hopts{};
        hopts.is_legacy_v1 = tapeData.is_legacy_v1;
        hopts.tape_label   = "why_ignored_tape";
        if (const auto herr = ae::core::validateTapeHeaderV3(
                spec, tapeData.header, actualCfgHash, actualDpHash, hopts); !herr.ok) {
            throw std::runtime_error("why-ignored: " + herr.formatted());
        }
        for (size_t ei = 0u; ei < tapeData.events.size(); ++ei) {
            const auto& ev = tapeData.events[ei];
            if (ev.source == ae::core::kTapeSourceHostControl && ev.action == ae::core::kTapeHostActionSpeed) {
                continue;
            }
            const uint64_t endOff = static_cast<uint64_t>(ev.payload_offset) + static_cast<uint64_t>(ev.payload_len);
            if (ev.payload_len > 0u && endOff > static_cast<uint64_t>(tapeData.payload_bytes.size())) {
                throw std::runtime_error("why-ignored: TAPE_PAYLOAD_OOB: event " + std::to_string(ei) +
                                         " payload span [" + std::to_string(ev.payload_offset) + "+" +
                                         std::to_string(ev.payload_len) + "] exceeds payload_bytes (" +
                                         std::to_string(tapeData.payload_bytes.size()) + ")");
            }
        }
        seed = tapeData.header.seed;
        if (!opts.has_tick && tapeData.header.tick_count > 0u) {
            targetTick = tapeData.header.tick_count - 1u;
        }
        if (!explicitSpeed && tapeData.header.speed_den > 0u) {
            hostSpeed = ae_host_speed_v3_make(tapeData.header.speed_num, tapeData.header.speed_den);
        }
        for (const auto& ev : tapeData.events) {
            eventsByTick[ev.tick].push_back(ev);
        }
    }

    AlignedStateBuffer stateBuf(plugin.stateBytes(), plugin.stateAlign());
    AlignedStateBuffer prevBuf(plugin.stateBytes(), plugin.stateAlign());
    AlignedStateBuffer shadowBuf(plugin.stateBytes(), plugin.stateAlign());

    const int rcCreate = plugin.createV3(
        seed,
        cfgBytes.empty() ? nullptr : cfgBytes.data(), static_cast<uint32_t>(cfgBytes.size()),
        dpBytes.empty()  ? nullptr : dpBytes.data(),  static_cast<uint32_t>(dpBytes.size()),
        stateBuf.data());
    if (rcCreate != AE_V3_OK) {
        throw std::runtime_error("why-ignored: plugin create_v3 failed (" +
                                 plugin.formatLastError(rcCreate, stateBuf.data()) + ")");
    }
    std::memcpy(prevBuf.data(), stateBuf.data(), plugin.stateBytes());

    ae::session::InputFateRing fateRing;
    const auto actionMap = buildCanonicalActionMap();
    uint32_t nextCmdId = 1u;

    // Optional 2D UI layout hitbox for CONSUMED_BY_UI simulation
    ae::ui::LayoutResult uiLayout{};
    ae::ui::UiInputState uiState;
    std::vector<ae::ui::UiEvent> uiEvents;
    if (opts.has_ui_rect) {
        ae::ui::LayoutNodeResult node{};
        node.node_id      = opts.ui_widget_id;
        node.rect_px      = {opts.ui_rect[0], opts.ui_rect[1], opts.ui_rect[2], opts.ui_rect[3]};
        node.clip_rect_px = node.rect_px;
        node.z_order      = 10;
        node.visible      = true;
        node.clickable    = true;
        node.focusable    = true;
        uiLayout.nodes.push_back(node);
        if (opts.ui_focused) {
            uiState.set_focus(opts.ui_widget_id, uiEvents);
            uiEvents.clear();
        }
    }

    auto computePreHash = [&](const void* buf) -> uint64_t {
        return ae::core::xxh3_64(buf, plugin.stateBytes(), 0ULL);
    };
    uint64_t lastKnownHash = computePreHash(stateBuf.data());

    struct QueuedPausedEv {
        AeInputEventV3       ev{};
        std::vector<uint8_t> payload;
    };
    std::vector<QueuedPausedEv> pausedQueue;
    std::vector<AeCommandResultV3> cmdResults;
    const std::string emptyInputName;

    for (uint64_t t = 0u; t <= targetTick; ++t) {
        std::vector<AeInputEventV3> tickEvs;
        std::vector<uint8_t>        tickPl;
        std::string                 probeInputName;
        std::set<uint32_t>          probeCommandIds;

        auto it = eventsByTick.find(t);
        if (it != eventsByTick.end()) {
            for (const auto& raw : it->second) {
                if (raw.source == ae::core::kTapeSourceHostControl &&
                    raw.action == ae::core::kTapeHostActionSpeed) {
                    if (raw.v[0] < 0 || raw.v[1] <= 0 ||
                        raw.v[0] > static_cast<int64_t>(std::numeric_limits<uint32_t>::max()) ||
                        raw.v[1] > static_cast<int64_t>(std::numeric_limits<uint32_t>::max())) {
                        plugin.destroyV3(stateBuf.data());
                        throw std::runtime_error("why-ignored: invalid host speed control record at tick " +
                                                 std::to_string(t));
                    }
                    hostSpeed = ae_host_speed_v3_make(
                        static_cast<uint32_t>(raw.v[0]), static_cast<uint32_t>(raw.v[1]));
                    continue;
                }
                const uint8_t* slicePtr = (raw.payload_len > 0u)
                    ? (tapeData.payload_bytes.data() + raw.payload_offset) : nullptr;
                if (raw.command_id >= nextCmdId) nextCmdId = raw.command_id + 1u;

                if ((raw.flags & ae::core::kTapeFlagWhilePaused) != 0u) {
                    AeInputEventV3 norm = raw;
                    norm.flags         &= ~ae::core::kTapeFlagWhilePaused;
                    norm.payload_offset = 0u;
                    if (api->apply_paused_command) {
                        std::memcpy(prevBuf.data(), stateBuf.data(), plugin.stateBytes());
                        AeCommandResultV3 res{};
                        const int prc = api->apply_paused_command(stateBuf.data(), &norm, slicePtr, &res);
                        if (prc != AE_V3_OK) {
                            plugin.destroyV3(stateBuf.data());
                            throw std::runtime_error("why-ignored: apply_paused_command failed at tick " +
                                                     std::to_string(t) + " (rc=" + std::to_string(prc) + ")");
                        }
                        const uint64_t newHash = computePreHash(stateBuf.data());
                        uint32_t diffBytes = 0u;
                        const auto* a = static_cast<const uint8_t*>(prevBuf.data());
                        const auto* b = static_cast<const uint8_t*>(stateBuf.data());
                        for (size_t i = 0u; i < plugin.stateBytes(); ++i) {
                            if (a[i] != b[i]) ++diffBytes;
                        }
                        fateRing.recordPluginCommandOutcome(
                            t, norm, res, lastKnownHash, newHash, 0u, 1u,
                            diffBytes > 0u, diffBytes, false, 0ULL, emptyInputName);
                        lastKnownHash = newHash;
                    } else {
                        QueuedPausedEv q{};
                        q.ev = norm;
                        if (slicePtr && norm.payload_len > 0u) {
                            q.payload.assign(slicePtr, slicePtr + norm.payload_len);
                        }
                        pausedQueue.push_back(std::move(q));
                        fateRing.recordQueuedWhilePaused(t, norm, lastKnownHash, emptyInputName);
                    }
                    continue;
                }

                AeInputEventV3 ev = raw;
                if (slicePtr && ev.payload_len > 0u) {
                    const size_t newOff = tickPl.size();
                    tickPl.insert(tickPl.end(), slicePtr, slicePtr + ev.payload_len);
                    ev.payload_offset = static_cast<uint32_t>(newOff);
                } else {
                    ev.payload_offset = 0u;
                    ev.payload_len    = 0u;
                }
                tickEvs.push_back(ev);
            }
        }

        // At targetTick, run physical platform/IME/action-map/UI probe if --key or --mouse was requested
        if (t == targetTick && (!opts.key_name.empty() || opts.has_mouse)) {
            ae::platform::Happen h{};
            h.kind          = ae::platform::Happen::Button;
            h.name          = opts.has_mouse ? opts.mouse_button : opts.key_name;
            h.down          = true;
            h.x             = opts.has_mouse ? opts.mouse_x : -1.0f;
            h.y             = opts.has_mouse ? opts.mouse_y : -1.0f;
            h.imeActive     = opts.ime_active;
            h.windowFocused = !opts.unfocused;
            probeInputName  = h.name;

            // Stage 1: Window focus
            if (!h.windowFocused) {
                fateRing.recordWindowUnfocused(t, h.name, h.x, h.y);
                break;
            }
            // Stage 4 (pointer): UI hit-test interception before world action dispatch
            if (opts.has_mouse && opts.has_ui_rect) {
                uint32_t hitWidget = ae::ui::kInvalidNodeId;
                uiState.on_pointer_button(uiLayout, opts.mouse_x, opts.mouse_y, true, uiEvents, &hitWidget);
                if (hitWidget != ae::ui::kInvalidNodeId) {
                    fateRing.recordConsumedByUi(t, h.name, hitWidget, opts.mouse_x, opts.mouse_y);
                    break;
                }
            }
            // Stage 4 (keyboard): Focused UI widget interception
            if (!opts.has_mouse && opts.has_ui_rect && opts.ui_focused) {
                uint32_t focusedWidget = ae::ui::kInvalidNodeId;
                if (uiState.consumes_keyboard_input(&focusedWidget)) {
                    fateRing.recordConsumedByUi(t, h.name, focusedWidget, -1.0f, -1.0f);
                    break;
                }
            }
            // Stage 2 & 3: IME guard + AeActionMap translation
            ae::platform::ActionTranslateReport trep{};
            const size_t beforeEmit = tickEvs.size();
            const uint32_t emitted = actionMap.translate(
                h, t, nextCmdId, tickEvs, tickPl, &trep, !opts.unfocused);
            if (emitted == 0u) {
                if (trep.disposition == ae::platform::ActionTranslateDisposition::WindowUnfocused) {
                    fateRing.recordWindowUnfocused(t, h.name, h.x, h.y);
                } else if (trep.disposition == ae::platform::ActionTranslateDisposition::ImeComposingGuard) {
                    fateRing.recordImeComposingGuard(t, h.name, trep.matchedActionId);
                } else {
                    fateRing.recordUnboundInput(t, h.name, h.x, h.y);
                }
                break;
            }
            for (size_t pi = beforeEmit; pi < tickEvs.size(); ++pi) {
                probeCommandIds.insert(tickEvs[pi].command_id);
            }
        }

        // Stage 5: 0/1 PAUSED handling
        if (hostSpeed.speed_num == 0u) {
            for (const auto& ev : tickEvs) {
                const std::string& inputLabel =
                    (probeCommandIds.count(ev.command_id) > 0u) ? probeInputName : emptyInputName;
                AeInputEventV3 norm = ev;
                norm.flags         &= ~ae::core::kTapeFlagWhilePaused;
                norm.payload_offset = 0u;
                const uint8_t* plPtr = (ev.payload_len > 0u) ? (tickPl.data() + ev.payload_offset) : nullptr;
                if (api->apply_paused_command) {
                    std::memcpy(prevBuf.data(), stateBuf.data(), plugin.stateBytes());
                    AeCommandResultV3 res{};
                    const int prc = api->apply_paused_command(stateBuf.data(), &norm, plPtr, &res);
                    if (prc != AE_V3_OK) {
                        plugin.destroyV3(stateBuf.data());
                        throw std::runtime_error("why-ignored: apply_paused_command failed at tick " +
                                                 std::to_string(t) + " (rc=" + std::to_string(prc) + ")");
                    }
                    const uint64_t newHash = computePreHash(stateBuf.data());
                    uint32_t diffBytes = 0u;
                    const auto* a = static_cast<const uint8_t*>(prevBuf.data());
                    const auto* b = static_cast<const uint8_t*>(stateBuf.data());
                    for (size_t i = 0u; i < plugin.stateBytes(); ++i) {
                        if (a[i] != b[i]) ++diffBytes;
                    }
                    fateRing.recordPluginCommandOutcome(
                        t, norm, res, lastKnownHash, newHash, 0u, 1u,
                        diffBytes > 0u, diffBytes, false, 0ULL, inputLabel);
                    lastKnownHash = newHash;
                } else {
                    fateRing.recordQueuedWhilePaused(t, norm, lastKnownHash, inputLabel);
                }
            }
            break;
        }

        // Build canonical step batch: FIFO queued paused commands first, then live tick events
        std::vector<AeInputEventV3> batchEvs;
        std::vector<uint8_t>        batchPl;
        batchEvs.reserve(pausedQueue.size() + tickEvs.size());
        for (const auto& q : pausedQueue) {
            AeInputEventV3 ev = q.ev;
            ev.tick           = t;
            if (!q.payload.empty()) {
                ev.payload_offset = static_cast<uint32_t>(batchPl.size());
                ev.payload_len    = static_cast<uint32_t>(q.payload.size());
                batchPl.insert(batchPl.end(), q.payload.begin(), q.payload.end());
            } else {
                ev.payload_offset = 0u;
                ev.payload_len    = 0u;
            }
            batchEvs.push_back(ev);
        }
        pausedQueue.clear();
        for (const auto& rawEv : tickEvs) {
            AeInputEventV3 ev = rawEv;
            ev.tick           = t;
            if (ev.payload_len > 0u) {
                const size_t newOff = batchPl.size();
                batchPl.insert(batchPl.end(),
                               tickPl.data() + rawEv.payload_offset,
                               tickPl.data() + rawEv.payload_offset + rawEv.payload_len);
                ev.payload_offset = static_cast<uint32_t>(newOff);
            } else {
                ev.payload_offset = 0u;
                ev.payload_len    = 0u;
            }
            batchEvs.push_back(ev);
        }

        // Stage 6 & 7: Plugin step_v3 + state_hash / counterfactual diff check
        std::memcpy(prevBuf.data(), stateBuf.data(), plugin.stateBytes());
        AeStepSummaryV3 sum{};
        const uint32_t ec = static_cast<uint32_t>(batchEvs.size());
        cmdResults.resize(std::max<uint32_t>(1u, ec));
        uint32_t outRes = ec;
        const int rcStep = plugin.stepV3(
            stateBuf.data(),
            ec > 0u ? batchEvs.data() : nullptr, ec,
            batchPl.empty() ? nullptr : batchPl.data(), static_cast<uint32_t>(batchPl.size()),
            &hostSpeed, &sum,
            ec > 0u ? cmdResults.data() : nullptr, &outRes);
        if (rcStep != AE_V3_OK) {
            plugin.destroyV3(stateBuf.data());
            throw std::runtime_error("why-ignored: plugin step_v3 failed at tick " + std::to_string(t));
        }
        if (outRes > cmdResults.size()) {
            plugin.destroyV3(stateBuf.data());
            throw std::runtime_error("why-ignored: plugin returned out-of-bounds command_result_count (" +
                                     std::to_string(outRes) + " > " + std::to_string(cmdResults.size()) + ")");
        }

        if (t == targetTick && outRes > 0u) {
            for (uint32_t ci = 0u; ci < outRes; ++ci) {
                const auto& cr = cmdResults[ci];
                AeInputEventV3 ev{};
                ev.tick       = t;
                ev.command_id = cr.command_id;
                bool matchedEvent = false;
                for (const auto& candidate : batchEvs) {
                    if (candidate.command_id == cr.command_id) {
                        ev           = candidate;
                        matchedEvent = true;
                        break;
                    }
                }
                if (!matchedEvent && cr.command_id == 0u && ci < batchEvs.size()) {
                    ev = batchEvs[ci];
                }

                const std::string& inputLabel =
                    (probeCommandIds.count(ev.command_id) > 0u) ? probeInputName : emptyInputName;

                bool stateChanged       = (sum.state_hash_64 != lastKnownHash);
                uint32_t diffBytes      = 0u;
                bool counterfactualUsed = false;
                uint64_t cfHash         = 0ULL;

                if (cr.status == AE_CMD_ACCEPTED) {
                    // Always run 1-tick counterfactual shadow step WITHOUT this command, even if
                    // full-tick hash canceled out (e.g., two opposing commands in the same tick).
                    std::memcpy(shadowBuf.data(), prevBuf.data(), plugin.stateBytes());
                    std::vector<AeInputEventV3> otherEvs;
                    std::vector<uint8_t>        otherPl;
                    for (const auto& candidate : batchEvs) {
                        if (candidate.command_id == ev.command_id) continue;
                        AeInputEventV3 cpy = candidate;
                        if (cpy.payload_len > 0u) {
                            cpy.payload_offset = static_cast<uint32_t>(otherPl.size());
                            otherPl.insert(otherPl.end(),
                                           batchPl.data() + candidate.payload_offset,
                                           batchPl.data() + candidate.payload_offset + candidate.payload_len);
                        } else {
                            cpy.payload_offset = 0u;
                        }
                        otherEvs.push_back(cpy);
                    }
                    std::vector<AeCommandResultV3> cfRes(std::max<size_t>(1u, otherEvs.size()));
                    uint32_t cfOut = static_cast<uint32_t>(otherEvs.size());
                    AeStepSummaryV3 cfSum{};
                    const int cfRc = plugin.stepV3(
                        shadowBuf.data(),
                        otherEvs.empty() ? nullptr : otherEvs.data(),
                        static_cast<uint32_t>(otherEvs.size()),
                        otherPl.empty() ? nullptr : otherPl.data(),
                        static_cast<uint32_t>(otherPl.size()),
                        &hostSpeed, &cfSum,
                        otherEvs.empty() ? nullptr : cfRes.data(), &cfOut);
                    if (cfRc != AE_V3_OK) {
                        plugin.destroyV3(stateBuf.data());
                        throw std::runtime_error(
                            "why-ignored: COUNTERFACTUAL_UNAVAILABLE: shadow step_v3 failed at tick " +
                            std::to_string(t) + " (rc=" + std::to_string(cfRc) + ")");
                    }
                    counterfactualUsed = true;
                    cfHash             = cfSum.state_hash_64;
                    const auto* a = static_cast<const uint8_t*>(stateBuf.data());
                    const auto* b = static_cast<const uint8_t*>(shadowBuf.data());
                    for (size_t bi = 0u; bi < plugin.stateBytes(); ++bi) {
                        if (a[bi] != b[bi]) ++diffBytes;
                    }
                    stateChanged = (diffBytes > 0u || sum.state_hash_64 != cfSum.state_hash_64);
                }
                fateRing.recordPluginCommandOutcome(
                    t, ev, cr, lastKnownHash, sum.state_hash_64,
                    hostSpeed.speed_num, hostSpeed.speed_den,
                    stateChanged, diffBytes, counterfactualUsed, cfHash, inputLabel);
            }
        }
        lastKnownHash = sum.state_hash_64;
    }

    plugin.destroyV3(stateBuf.data());

    ae::session::WhyIgnoredQuery q{};
    q.has_tick       = true;
    q.tick           = targetTick;
    q.has_command_id = opts.has_command_id;
    q.command_id     = opts.command_id;
    if (!opts.key_name.empty()) q.input_name = opts.key_name;
    else if (opts.has_mouse)    q.input_name = opts.mouse_button;

    const auto report = fateRing.queryWhyIgnored(q);
    std::cout << ae::session::formatWhyIgnoredJsonLine(report) << "\n";
    return 0;
#endif
}

namespace {

int handleWhySilentCommand(const CliCommandContext& ctx) {
    WhySilentCliOptions opts{};
    for (int i = 2; i < ctx.argc; ++i) {
        const std::string a = ctx.argv[i];
        auto needVal = [&](const char* flag) -> std::string {
            if (i + 1 >= ctx.argc) throw std::runtime_error(std::string("Missing value for ") + flag);
            return ctx.argv[++i];
        };
        if (a == "--game")                opts.game_so        = needVal("--game");
        else if (a == "--tape")           opts.tape_path      = needVal("--tape");
        else if (a == "--config")         opts.config_path    = needVal("--config");
        else if (a == "--data-pack")      opts.data_pack_path = needVal("--data-pack");
        else if (a == "--seed")           opts.seed           = parseU64Strict(needVal("--seed"), "--seed");
        else if (a == "--tick")           { opts.has_tick = true; opts.tick = parseU64Strict(needVal("--tick"), "--tick"); }
        else if (a == "--cause-event-id") { opts.has_cause_id = true; opts.cause_event_id = parseU64Strict(needVal("--cause-event-id"), "--cause-event-id"); }
        else if (a == "--cue-id")         { opts.has_cue_id = true; opts.cue_id = static_cast<uint32_t>(parseU64Strict(needVal("--cue-id"), "--cue-id")); }
        else if (a == "--sfx-gain")       { opts.has_sfx_gain = true; opts.sfx_gain_lin = parseFloatStrict(needVal("--sfx-gain"), "--sfx-gain"); }
        else if (a == "--master-gain")    { opts.has_master_gain = true; opts.master_gain_lin = parseFloatStrict(needVal("--master-gain"), "--master-gain"); }
        else if (a == "--cull-radius")    opts.cull_radius_m  = parseFloatStrict(needVal("--cull-radius"), "--cull-radius");
        else if (a == "--listener")       {
            const std::string v = needVal("--listener");
            if (!parseVec3Arg(v, opts.listener_pos)) throw std::runtime_error("Invalid --listener x,y,z: " + v);
            opts.has_listener = true;
        }
        else if (a == "--ring-capacity")  opts.ring_capacity = static_cast<uint32_t>(parseU64Strict(needVal("--ring-capacity"), "--ring-capacity"));
        else if (a == "--no-drain-ring")  opts.drain_ring = false;
        else if (a == "--help" || a == "-h") {
            std::cout << "Usage: reify why-silent --game <lib.so> [--tape <.aei3>] [--tick <t>] [--cause-event-id <u64>] [--cue-id <u32>] [--sfx-gain <lin>] [--master-gain <lin>] [--cull-radius <m>] [--listener <x,y,z>] [--ring-capacity <frames>] [--no-drain-ring]\n";
            return 0;
        } else {
            throw std::runtime_error("Unknown option for why-silent: " + a);
        }
    }
    return runWhySilentCli(opts);
}

int handleWhyIgnoredCommand(const CliCommandContext& ctx) {
    WhyIgnoredCliOptions opts{};
    for (int i = 2; i < ctx.argc; ++i) {
        const std::string a = ctx.argv[i];
        auto needVal = [&](const char* flag) -> std::string {
            if (i + 1 >= ctx.argc) throw std::runtime_error(std::string("Missing value for ") + flag);
            return ctx.argv[++i];
        };
        if (a == "--game")            opts.game_so        = needVal("--game");
        else if (a == "--tape")       opts.tape_path      = needVal("--tape");
        else if (a == "--config")     opts.config_path    = needVal("--config");
        else if (a == "--data-pack")  opts.data_pack_path = needVal("--data-pack");
        else if (a == "--seed")       opts.seed           = parseU64Strict(needVal("--seed"), "--seed");
        else if (a == "--tick")       { opts.has_tick = true; opts.tick = parseU64Strict(needVal("--tick"), "--tick"); }
        else if (a == "--command-id") { opts.has_command_id = true; opts.command_id = static_cast<uint32_t>(parseU64Strict(needVal("--command-id"), "--command-id")); }
        else if (a == "--key")        opts.key_name       = needVal("--key");
        else if (a == "--mouse")      {
            const std::string v = needVal("--mouse");
            const size_t c1 = v.find(',');
            if (c1 == std::string::npos) throw std::runtime_error("Invalid --mouse x,y[,button]: " + v);
            const size_t c2 = v.find(',', c1 + 1u);
            opts.mouse_x = parseFloatStrict(v.substr(0u, c1), "--mouse.x");
            if (c2 == std::string::npos) {
                opts.mouse_y = parseFloatStrict(v.substr(c1 + 1u), "--mouse.y");
                opts.mouse_button = "MouseLeft";
            } else {
                opts.mouse_y = parseFloatStrict(v.substr(c1 + 1u, c2 - c1 - 1u), "--mouse.y");
                opts.mouse_button = v.substr(c2 + 1u);
            }
            opts.has_mouse = true;
        }
        else if (a == "--speed") {
            const std::string v = needVal("--speed");
            if (!parseSpeedPair(v, opts.speed_num, opts.speed_den)) {
                throw std::runtime_error("Invalid --speed num/den: " + v);
            }
            opts.has_explicit_speed = true;
        }
        else if (a == "--unfocused")  opts.unfocused  = true;
        else if (a == "--ime-active") opts.ime_active = true;
        else if (a == "--ui-focused") opts.ui_focused = true;
        else if (a == "--ui-rect") {
            const std::string v = needVal("--ui-rect");
            if (!parseUiRectArg(v, opts.ui_widget_id, opts.ui_rect)) {
                throw std::runtime_error("Invalid --ui-rect id,x,y,w,h: " + v);
            }
            opts.has_ui_rect = true;
        }
        else if (a == "--help" || a == "-h") {
            std::cout << "Usage: reify why-ignored --game <lib.so> [--tape <.aei3>] [--tick <t>] [--command-id <u32>] [--key <name>] [--mouse <x,y[,btn]>] [--speed <num/den>] [--unfocused] [--ime-active] [--ui-rect <id,x,y,w,h>] [--ui-focused]\n";
            return 0;
        } else {
            throw std::runtime_error("Unknown option for why-ignored: " + a);
        }
    }
    return runWhyIgnoredCli(opts);
}

const CliCommandRegistrar kRegWhySilent(
    "why-silent",
    "Reverse causal audio silence/drop tracer (reify.why_silent/1)",
    "reify why-silent --game <lib.so> [--tape <.aei3>] [--tick <t>] [--cause-event-id <u64>]",
    handleWhySilentCommand);

const CliCommandRegistrar kRegWhyIgnored(
    "why-ignored",
    "Reverse causal 7-stage input ignore/fate tracer (reify.why_ignored/1)",
    "reify why-ignored --game <lib.so> [--tape <.aei3>] [--tick <t>] [--command-id <u32>|--key <name>]",
    handleWhyIgnoredCommand);

} // namespace

} // namespace ae::verify
