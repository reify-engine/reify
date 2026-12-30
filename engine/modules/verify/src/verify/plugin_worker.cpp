// src/verify/plugin_worker.cpp — Isolated child-process worker (`ae_plugin_worker`) for candidate plugins.
// Runs 100% natively on ABI v3 (including lossless V2->V3 and V1->V3 up-adapters; zero V2->V1 downgrade).
// Supports:
//   --op verify-bundle : Independent V3 replay of input_tape + L1-L3 fuzz + geometry probe + selfplay
//   --op fuzz          : Sandboxed `reify fuzz`
//   --op run           : Sandboxed `reify run --mode bot|replay`

#include "ae/abi_v3.h"
#include "ae/core/hash.hpp"
#include "ae/core/save_format.hpp"
#include "ae/fd_io.hpp"
#include "ae/fuzzer_v3_mt.hpp"
#include "ae/json.hpp"
#include "ae/plugin_loader.hpp"
#include "ae/sha256.hpp"
#include "ae/verify.hpp"

#ifndef REIFY_GIT_COMMIT
#define REIFY_GIT_COMMIT "unknown"
#endif
#ifndef REIFY_GIT_COMMIT_FULL
#define REIFY_GIT_COMMIT_FULL "unknown"
#endif

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <map>
#include <stdexcept>
#include <string>
#include <vector>

namespace fs = std::filesystem;
using namespace ae;

#if defined(__SANITIZE_ADDRESS__)
#  define AE_WORKER_HAS_ASAN 1
#elif defined(__has_feature)
#  if __has_feature(address_sanitizer)
#    define AE_WORKER_HAS_ASAN 1
#  endif
#endif
#if defined(AE_WORKER_HAS_ASAN)
extern "C" const char* __asan_default_options() {
    // Allow hardware SIGSEGV from untrusted candidate plugins inside this isolated
    // child worker to terminate with real OS SIGSEGV (required by the sandbox contract),
    // while keeping ASan memory checks, LSan leak detection, and UBSan active.
    return "handle_segv=0";
}
#endif

namespace {

struct WorkerArgs {
    std::map<std::string, std::string> kv;
    std::map<std::string, bool> flags;

    static WorkerArgs parse(int argc, char** argv) {
        WorkerArgs a;
        for (int i = 1; i < argc; ++i) {
            std::string s = argv[i];
            if (s.rfind("--", 0) == 0) {
                if (i + 1 < argc && std::string(argv[i + 1]).rfind("--", 0) != 0) {
                    a.kv[s] = argv[++i];
                } else {
                    a.flags[s] = true;
                }
            }
        }
        return a;
    }

    bool has(const std::string& k) const { return kv.count(k) > 0 || flags.count(k) > 0; }
    std::string get(const std::string& k, const std::string& def = "") const {
        auto it = kv.find(k);
        return (it != kv.end()) ? it->second : def;
    }
    std::string req(const std::string& k) const {
        auto it = kv.find(k);
        if (it == kv.end() || it->second.empty()) throw std::runtime_error("worker missing flag: " + k);
        return it->second;
    }
    uint64_t getU64(const std::string& k, uint64_t def) const {
        auto it = kv.find(k);
        if (it == kv.end()) return def;
        const std::string& raw = it->second;
        if (raw.empty()) {
            throw std::runtime_error("INVALID_ARGUMENT: empty integer for " + k);
        }
        for (char c : raw) {
            if (c < '0' || c > '9') {
                throw std::runtime_error("INVALID_ARGUMENT: invalid unsigned integer for " + k + ": " + raw);
            }
        }
        try {
            size_t pos = 0;
            uint64_t val = std::stoull(raw, &pos, 10);
            if (pos != raw.size()) {
                throw std::runtime_error("INVALID_ARGUMENT: trailing characters for " + k + ": " + raw);
            }
            return val;
        } catch (const std::exception&) {
            throw std::runtime_error("INVALID_ARGUMENT: integer overflow for " + k + ": " + raw);
        }
    }

    uint64_t getBoundedU64(const std::string& k, uint64_t def, uint64_t min_val, uint64_t max_val) const {
        const uint64_t v = getU64(k, def);
        if (v < min_val || v > max_val) {
            throw std::runtime_error("ITERATION_LIMIT_EXCEEDED: " + k + "=" + std::to_string(v) +
                                     " outside supported range [" + std::to_string(min_val) +
                                     ", " + std::to_string(max_val) + "]");
        }
        return v;
    }
};

// Canonical iteration ceilings (kept in 1:1 parity with policy.schema.json and gate.cpp)
constexpr uint64_t kMaxFuzzTicks              = 100000000ULL;
constexpr uint64_t kMaxSelfplayGames          = 1000000ULL;
constexpr uint64_t kMaxSaveMigrateVerifyTicks = 10000000ULL;

std::vector<uint8_t> readAllFromFd(int fd) {
#if defined(_WIN32)
    (void)fd;
    throw std::runtime_error("POSIX fd inheritance readAllFromFd is not supported on _WIN32 (v1.1 scope)");
#else
    std::vector<uint8_t> bytes;
    char buf[16384];
    ssize_t n = 0;
    while ((n = ::read(fd, buf, sizeof(buf))) > 0) {
        bytes.insert(bytes.end(), reinterpret_cast<uint8_t*>(buf), reinterpret_cast<uint8_t*>(buf) + n);
    }
    return bytes;
#endif
}

AeHostSpeedV3 parseSpeed(const std::string& spec) {
    if (spec.empty()) return ae_host_speed_v3_make(1u, 1u);
    auto slash = spec.find('/');
    if (slash == std::string::npos) {
        uint32_t num = static_cast<uint32_t>(std::stoul(spec));
        return ae_host_speed_v3_make(num, 1u);
    }
    uint32_t num = static_cast<uint32_t>(std::stoul(spec.substr(0, slash)));
    uint32_t den = static_cast<uint32_t>(std::stoul(spec.substr(slash + 1)));
    if (den == 0u) throw std::runtime_error("Invalid --speed denominator 0");
    return ae_host_speed_v3_make(num, den);
}

void convertHudV2ToInspectSlots(const AeHudSlotV2* h2, uint32_t hc, uint32_t tick,
                                uint32_t render_w, uint32_t render_h,
                                AeHudSlot* out_slots) {
    std::memset(out_slots, 0, sizeof(AeHudSlot) * AE_ABI_HUD_SLOTS);
    const float rw = render_w ? static_cast<float>(render_w) : 320.0f;
    const float rh = render_h ? static_cast<float>(render_h) : 180.0f;
    const uint32_t n = std::min<uint32_t>(hc, AE_ABI_HUD_SLOTS);
    for (uint32_t i = 0; i < n; ++i) {
        out_slots[i].tick         = tick;
        out_slots[i].slot_id      = h2[i].slot_id;
        out_slots[i].flags        = h2[i].flags;
        out_slots[i].rect_xywh[0] = static_cast<float>(h2[i].x_px) / rw;
        out_slots[i].rect_xywh[1] = static_cast<float>(h2[i].y_px) / rh;
        out_slots[i].rect_xywh[2] = static_cast<float>(h2[i].w_px) / rw;
        out_slots[i].rect_xywh[3] = static_cast<float>(h2[i].h_px) / rh;
        out_slots[i].fg_rgba8     = h2[i].fg_rgba8;
        out_slots[i].bg_rgba8     = h2[i].bg_rgba8;
        out_slots[i].hp           = h2[i].hp;
        out_slots[i].max_hp       = h2[i].max_hp;
        out_slots[i].stamina      = h2[i].stamina;
        out_slots[i].max_stamina  = h2[i].max_stamina;
    }
}

void loadWorkerPlugin(const WorkerArgs& args, GamePlugin& plugin) {
    if (args.has("--plugin-fd")) {
        int fd = std::stoi(args.req("--plugin-fd"));
        std::string label = args.get("--plugin-label", "plugin_fd:" + std::to_string(fd));
        plugin.loadFromFd(fd, label);
    } else {
        plugin.load(args.req("--plugin"));
    }
}

void readWorkerTapeV3(const WorkerArgs& args, InputTapeV3Data& out_tape) {
    if (args.has("--tape-fd")) {
        int fd = std::stoi(args.req("--tape-fd"));
        std::vector<uint8_t> bytes = readAllFromFd(fd);
        readAnyInputTapeFromBytes(bytes.data(), bytes.size(), "tape_fd:" + std::to_string(fd), out_tape);
    } else {
        readAnyInputTape(args.req("--tape"), out_tape);
    }
}

int opVerifyBundle(const WorkerArgs& args) {
    GamePlugin plugin;
    loadWorkerPlugin(args, plugin);
    const AeGameV3* api = plugin.v3Api();
    const AeGameSpecV3& spec = plugin.v3Spec();

    InputTapeV3Data tape;
    readWorkerTapeV3(args, tape);

    std::vector<uint8_t> cfg_bytes;
    std::vector<uint8_t> dp_bytes;
    if (args.has("--config-fd")) {
        cfg_bytes = readAllFromFd(std::stoi(args.req("--config-fd")));
    } else if (args.has("--config")) {
        cfg_bytes = readRegularFileOnce(args.get("--config"), false).bytes;
    }
    if (args.has("--data-pack-fd")) {
        dp_bytes = readAllFromFd(std::stoi(args.req("--data-pack-fd")));
    } else if (args.has("--data-pack")) {
        dp_bytes = readRegularFileOnce(args.get("--data-pack"), false).bytes;
    }

    // 1. Independent deterministic V3 replay via single canonical timeline runner
    //    (gate.cpp evaluates game_id & tick_hz mismatches as structured exit-1 gate failures,
    //     while ABI/clock/config_xxh3_64/data_pack_xxh3_64 fail closed immediately).
    const uint32_t tick_hz = plugin.tickHz();
    const uint32_t sample_hz = plugin.sampleHz();
    const uint32_t samples_per_tick = static_cast<uint32_t>(plugin.samplesPerTick());
    const bool synth_audio = !args.has("--skip-audio");
    const uint32_t total_ticks = tape.header.tick_count;

    AlignedStateBuffer state_buf(plugin.stateBytes(), plugin.stateAlign());

    Sha256 hud_chain, contact_chain, audio_chain;
    std::vector<float> expected_f32;
    if (synth_audio) {
        expected_f32.reserve(static_cast<size_t>(total_ticks) * static_cast<size_t>(samples_per_tick) * 2u);
    }
    uint64_t replay_l3_mask = 0;
    std::vector<uint64_t> replay_l3_hits(api->l3_cell_count, 0);

    uint64_t replay_violations = 0;
    uint64_t replay_invariant_checks_executed = 0;
    const bool has_check_invariants_hook  = (api->check_invariants != nullptr);
    const bool declares_custom_invariants = ((spec.capability_flags & AE_CAP_BIT_CUSTOM_INVARIANTS) != 0u);
    std::string first_viol_id;
    int64_t first_viol_tick = -1;
    if (declares_custom_invariants && !has_check_invariants_hook) {
        replay_violations = 1u;
        first_viol_id = "MISSING_CUSTOM_INVARIANTS_HOOK";
        first_viol_tick = 0;
    }

    uint64_t contact_sample_offset_max = 0;
    uint64_t contact_without_sound = 0;
    uint32_t hud_overlaps_total = 0;
    uint32_t hud_oob_total = 0;
    uint64_t hud_active_sample_count = 0;
    double hud_min_contrast = 21.0;

    AeStepSummaryV3 prev{};
    AeHudSlot hud_insp[AE_ABI_HUD_SLOTS]{};
    char viol_buf[128]{};

    ae::core::CanonicalTapeViewV3 tapeView{};
    tapeView.header        = tape.header;
    tapeView.events        = tape.events.empty() ? nullptr : tape.events.data();
    tapeView.event_count   = tape.events.size();
    tapeView.payload_bytes = tape.payload_bytes.empty() ? nullptr : tape.payload_bytes.data();
    tapeView.payload_size  = tape.payload_bytes.size();
    tapeView.is_legacy_v1  = tape.is_legacy_v1;

    ae::core::CanonicalStepperOptionsV3 runOpts{};
    runOpts.header_opts.is_legacy_v1            = tape.is_legacy_v1;
    runOpts.header_opts.enforce_identity_and_hz = false; // gate.cpp checks gate.tape_game_id_mismatch / gate.tape_tick_hz_mismatch
    runOpts.header_opts.enforce_config_datapack = true;
    runOpts.header_opts.tape_label              = "bundle_tape";
    runOpts.extract_step_events                 = true;
    runOpts.synth_audio                         = synth_audio;
    runOpts.validate_header                     = true;
    runOpts.external_state                      = state_buf.data();

    ae::core::CanonicalTapeResultV3 canonicalRes{};
    const auto rerr = ae::core::runCanonicalTapeV3(
        api, spec, tapeView,
        cfg_bytes.empty() ? nullptr : cfg_bytes.data(), cfg_bytes.size(),
        dp_bytes.empty() ? nullptr : dp_bytes.data(), dp_bytes.size(),
        runOpts, canonicalRes,
        [&](const ae::core::CanonicalStepOutputV3& step, const void* statePtr, const void*) {
            const uint32_t t = step.tick_index;
            const AeStepSummaryV3& curr = step.summary;
            const uint32_t hc = static_cast<uint32_t>(std::min<size_t>(step.hud_slots.size(), AE_ABI_HUD_SLOTS));
            const uint32_t cc = static_cast<uint32_t>(step.contacts.size());
            const uint32_t ac = static_cast<uint32_t>(step.audio_events.size());
            convertHudV2ToInspectSlots(step.hud_slots.data(), hc, t, spec.render_width, spec.render_height, hud_insp);

            hud_chain.update(hud_insp, sizeof(hud_insp));
            if (cc > 0u) contact_chain.update(step.contacts.data(), cc * sizeof(AeContactEventV2));
            if (ac > 0u) audio_chain.update(step.audio_events.data(), ac * sizeof(AeAudioEventV3));

            replay_l3_mask |= curr.l3_event_mask;
            for (uint32_t c = 0; c < api->l3_cell_count; ++c) {
                if ((curr.l3_event_mask >> c) & 1ULL) ++replay_l3_hits[c];
            }

            if (api->check_invariants) {
                ++replay_invariant_checks_executed;
                viol_buf[0] = '\0';
                int inv_rc = api->check_invariants(statePtr, (t == 0u ? nullptr : &prev), &curr,
                                                   viol_buf, sizeof(viol_buf));
                if (inv_rc != 0) {
                    ++replay_violations;
                    if (first_viol_tick < 0) {
                        first_viol_tick = static_cast<int64_t>(t);
                        first_viol_id = (viol_buf[0] != '\0') ? std::string(viol_buf) : "INVARIANT_VIOLATION";
                    }
                }
            }

            // Genre-neutral audio sample-time alignment check:
            // Measure deviation of emitted audio events from tick sample boundary without
            // assuming any combat-specific "damage > 0 requires AE_CUE_CONTACT" genre rule.
            const uint64_t expected_sample = static_cast<uint64_t>(t) * samples_per_tick;
            for (uint32_t ai = 0; ai < ac; ++ai) {
                const uint64_t st = step.audio_events[ai].sample_time;
                const uint64_t diff = (st >= expected_sample)
                    ? (st - expected_sample)
                    : (expected_sample - st);
                if (diff > contact_sample_offset_max) contact_sample_offset_max = diff;
            }

            HudInspectResult hr = inspectHudSlots(hud_insp, hc);
            hud_overlaps_total += hr.overlap_pairs;
            hud_oob_total += hr.out_of_safe_area;
            if (hr.active_slots > 0u) {
                hud_active_sample_count += hr.active_slots;
                if (hr.min_wcag_contrast < hud_min_contrast) {
                    hud_min_contrast = hr.min_wcag_contrast;
                }
            }

            if (synth_audio && !step.audio_pcm.empty()) {
                expected_f32.insert(expected_f32.end(), step.audio_pcm.begin(), step.audio_pcm.end());
            }
            prev = curr;
        });
    if (!rerr.ok) {
        throw std::runtime_error(rerr.formatted());
    }
    const uint64_t cfg_xxh3 = canonicalRes.config_hash;
    const uint64_t dp_xxh3  = canonicalRes.data_pack_hash;
    const std::string replay_state_chain_sha256 = canonicalRes.state_chain_sha256;
    const uint64_t replay_final_state_hash      = canonicalRes.final_state_hash;
    const AeStepSummaryV3 curr                  = canonicalRes.last_summary;

    // 1b. Independent live-step verification (P1-4):
    //     Re-execute the exact same input events through a fresh live state + direct per-tick
    //     live command injection (NOT CanonicalTapeStepperV3 replay mode), computing an independent
    //     live_state_chain_sha256 and verifying 0-bit parity with replay_state_chain_sha256.
    std::string live_state_chain_sha256;
    bool live_equals_replay_independent = false;
    {
        AlignedStateBuffer live_state(plugin.stateBytes(), plugin.stateAlign());
        const int lc = api->create_v3(
            tape.header.seed,
            cfg_bytes.empty() ? nullptr : cfg_bytes.data(), static_cast<uint32_t>(cfg_bytes.size()),
            dp_bytes.empty() ? nullptr : dp_bytes.data(), static_cast<uint32_t>(dp_bytes.size()),
            live_state.data());
        if (lc == AE_V3_OK) {
            std::vector<std::vector<AeInputEventV3>> liveByTick(static_cast<size_t>(total_ticks) + 1u);
            bool liveOk = true;
            for (const auto& ev : tape.events) {
                if (ev.tick <= total_ticks) {
                    liveByTick[static_cast<size_t>(ev.tick)].push_back(ev);
                } else {
                    liveOk = false;
                    break;
                }
            }
            AeHostSpeedV3 liveSpeed = ae_host_speed_v3_make(
                (tape.header.speed_den > 0u) ? tape.header.speed_num : 1u,
                (tape.header.speed_den > 0u) ? tape.header.speed_den : 1u);
            struct LiveQueuedPaused {
                AeInputEventV3 ev{};
                std::vector<uint8_t> payload;
            };
            std::vector<LiveQueuedPaused> livePausedQueue;
            Sha256 liveChain;
            Sha256 liveCmdChain;
            uint64_t liveAccepted = 0u;
            uint64_t liveRejected = 0u;

            auto recordLiveCmdResult = [&](const AeCommandResultV3& cr) {
                liveCmdChain.update(&cr, sizeof(cr));
                if (cr.status == AE_CMD_ACCEPTED) ++liveAccepted;
                else ++liveRejected;
            };

            auto processPausedOrControlAt = [&](uint32_t t,
                                                std::vector<AeInputEventV3>* outTickEvs,
                                                std::vector<uint8_t>* outTickPl) -> bool {
                for (const auto& ev : liveByTick[static_cast<size_t>(t)]) {
                    if (ev.source == ae::core::kTapeSourceHostControl &&
                        ev.action == ae::core::kTapeHostActionSpeed) {
                        const uint32_t snum = static_cast<uint32_t>(ev.v[0]);
                        const uint32_t sden = static_cast<uint32_t>(ev.v[1] > 0 ? ev.v[1] : 1);
                        liveSpeed = ae_host_speed_v3_make(snum, sden);
                        continue;
                    }
                    const uint8_t* plPtr = nullptr;
                    if (ev.payload_len > 0u) {
                        if (static_cast<uint64_t>(ev.payload_offset) + static_cast<uint64_t>(ev.payload_len) >
                            tape.payload_bytes.size()) {
                            return false;
                        }
                        plPtr = tape.payload_bytes.data() + ev.payload_offset;
                    }
                    if ((ev.flags & ae::core::kTapeFlagWhilePaused) != 0u) {
                        // A158: Normalize paused flag and payload_offset before direct apply or queueing.
                        AeInputEventV3 clean = ev;
                        clean.flags &= ~ae::core::kTapeFlagWhilePaused;
                        clean.payload_offset = 0u;
                        clean.payload_len    = plPtr ? ev.payload_len : 0u;
                        if (api->apply_paused_command) {
                            AeCommandResultV3 pres{};
                            if (api->apply_paused_command(live_state.data(), &clean, plPtr, &pres) != AE_V3_OK) {
                                return false;
                            }
                            recordLiveCmdResult(pres);
                        } else {
                            LiveQueuedPaused qp{};
                            qp.ev = clean;
                            if (plPtr && clean.payload_len > 0u) {
                                qp.payload.assign(plPtr, plPtr + clean.payload_len);
                            }
                            livePausedQueue.push_back(std::move(qp));
                        }
                        continue;
                    }
                    if (!outTickEvs || !outTickPl) {
                        // Non-paused gameplay command at terminal tick == total_ticks is invalid.
                        return false;
                    }
                    AeInputEventV3 local = ev;
                    local.tick = t;
                    if (plPtr && ev.payload_len > 0u) {
                        local.payload_offset = static_cast<uint32_t>(outTickPl->size());
                        local.payload_len    = ev.payload_len;
                        outTickPl->insert(outTickPl->end(), plPtr, plPtr + ev.payload_len);
                    } else {
                        local.payload_offset = 0u;
                        local.payload_len    = 0u;
                    }
                    outTickEvs->push_back(local);
                }
                return true;
            };

            uint32_t liveTicksExecuted = 0u;
            for (uint32_t t = 0u; t < total_ticks && liveOk; ++t) {
                std::vector<AeInputEventV3> tickEvs;
                std::vector<uint8_t> tickPl;
                if (!processPausedOrControlAt(t, &tickEvs, &tickPl)) {
                    liveOk = false;
                    break;
                }
                if (liveSpeed.speed_num == 0u) break;

                std::vector<AeInputEventV3> batchEvs;
                std::vector<uint8_t> batchPl;
                if (!livePausedQueue.empty()) {
                    for (const auto& qp : livePausedQueue) {
                        AeInputEventV3 e = qp.ev;
                        e.tick = t;
                        if (!qp.payload.empty()) {
                            e.payload_offset = static_cast<uint32_t>(batchPl.size());
                            e.payload_len    = static_cast<uint32_t>(qp.payload.size());
                            batchPl.insert(batchPl.end(), qp.payload.begin(), qp.payload.end());
                        } else {
                            e.payload_offset = 0u;
                            e.payload_len    = 0u;
                        }
                        batchEvs.push_back(e);
                    }
                    for (const auto& le : tickEvs) {
                        AeInputEventV3 e = le;
                        if (le.payload_len > 0u) {
                            e.payload_offset = static_cast<uint32_t>(batchPl.size());
                            batchPl.insert(batchPl.end(),
                                           tickPl.begin() + le.payload_offset,
                                           tickPl.begin() + le.payload_offset + le.payload_len);
                        }
                        batchEvs.push_back(e);
                    }
                    livePausedQueue.clear();
                } else {
                    batchEvs = std::move(tickEvs);
                    batchPl  = std::move(tickPl);
                }

                const uint32_t evCnt = static_cast<uint32_t>(batchEvs.size());
                std::vector<AeCommandResultV3> cmdRes(std::max<size_t>(1u, batchEvs.size()), AeCommandResultV3{});
                uint32_t resCnt = evCnt;
                AeStepSummaryV3 lsum{};
                const int src = api->step_v3(
                    live_state.data(),
                    evCnt > 0u ? batchEvs.data() : nullptr,
                    evCnt,
                    batchPl.empty() ? nullptr : batchPl.data(),
                    static_cast<uint32_t>(batchPl.size()),
                    &liveSpeed,
                    &lsum,
                    evCnt > 0u ? cmdRes.data() : nullptr,
                    &resCnt);
                if (src != AE_V3_OK) {
                    liveOk = false;
                    break;
                }
                for (uint32_t ri = 0u; ri < resCnt && ri < cmdRes.size(); ++ri) {
                    recordLiveCmdResult(cmdRes[ri]);
                }
                liveChain.update(&lsum, sizeof(lsum));
                ++liveTicksExecuted;
                if (lsum.exec_state == AE_EXEC_FINISHED) {
                    break;
                }
            }

            // A159: Execute terminal paused / host-control events at tick == total_ticks (if reached)
            // and compare command outcomes + serialized post-run state parity alongside state_chain_sha256.
            if (liveOk && liveTicksExecuted == total_ticks && !liveByTick[total_ticks].empty()) {
                if (!processPausedOrControlAt(total_ticks, nullptr, nullptr)) {
                    liveOk = false;
                }
            }

            bool finalStateParity = true;
            if (liveOk && api->save_state) {
                const uint32_t cap = std::max<uint32_t>(plugin.stateBytes() * 2u, 4096u);
                std::vector<uint8_t> replaySnap(cap, 0u);
                std::vector<uint8_t> liveSnap(cap, 0u);
                uint32_t rLen = 0u, lLen = 0u;
                const int rrc = api->save_state(state_buf.data(), replaySnap.data(), cap, &rLen);
                const int lrc = api->save_state(live_state.data(), liveSnap.data(), cap, &lLen);
                if (rrc == AE_V3_OK && lrc == AE_V3_OK && rLen <= cap && lLen <= cap) {
                    finalStateParity = (rLen == lLen) &&
                                       (rLen == 0u || std::memcmp(replaySnap.data(), liveSnap.data(), rLen) == 0);
                } else {
                    finalStateParity = false;
                }
            }

            if (api->destroy) api->destroy(live_state.data());
            if (liveOk) {
                auto lb = liveChain.finalBytes();
                auto lcb = liveCmdChain.finalBytes();
                live_state_chain_sha256 = Sha256::toHex(lb.data());
                const std::string live_cmd_sha = Sha256::toHex(lcb.data());
                const bool cmdParity = (live_cmd_sha == canonicalRes.command_results_sha256) &&
                                       (liveAccepted == canonicalRes.accepted_commands) &&
                                       (liveRejected == canonicalRes.rejected_commands);
                live_equals_replay_independent = (!live_state_chain_sha256.empty() &&
                                                  live_state_chain_sha256 == replay_state_chain_sha256 &&
                                                  cmdParity &&
                                                  finalStateParity);
            }
        }
    }

    // Audio provenance hashes when synth_audio is enabled
    const uint64_t expected_audio_frames = expected_f32.size() / 2u;
    std::string expected_prewrite_sha256;
    std::string expected_wav_sha256;
    bool replay_prewrite_checked = false;
    bool replay_prewrite_frames_match = false;
    double replay_prewrite_max_abs_diff = 1e9;
    int64_t replay_prewrite_first_mismatch_frame = -1;
    std::string submitted_prewrite_sha256;

    if (synth_audio) {
        struct ExpectedPrewriteHdr {
            char     magic[8];
            uint32_t sample_hz;
            uint32_t channels;
            uint64_t frames;
        };
        static_assert(sizeof(ExpectedPrewriteHdr) == 24);
        ExpectedPrewriteHdr exp_phdr{};
        std::memcpy(exp_phdr.magic, "AEPCM32F", 8);
        exp_phdr.sample_hz = sample_hz;
        exp_phdr.channels  = 2u;
        exp_phdr.frames    = expected_audio_frames;

        Sha256 exp_pre_sha;
        exp_pre_sha.update(&exp_phdr, sizeof(exp_phdr));
        if (!expected_f32.empty()) {
            exp_pre_sha.update(expected_f32.data(), expected_f32.size() * sizeof(float));
        }
        auto exp_pre_bytes = exp_pre_sha.finalBytes();
        expected_prewrite_sha256 = Sha256::toHex(exp_pre_bytes.data());

        Sha256 exp_wav_sha;
        {
            const uint32_t ch = 2u;
            const uint32_t fr = static_cast<uint32_t>(expected_audio_frames);
            const uint32_t data_bytes = fr * ch * 3u;
            uint8_t wh[44]{};
            auto put32 = [&](size_t off, uint32_t v) {
                wh[off + 0] = static_cast<uint8_t>(v & 0xFFu);
                wh[off + 1] = static_cast<uint8_t>((v >> 8) & 0xFFu);
                wh[off + 2] = static_cast<uint8_t>((v >> 16) & 0xFFu);
                wh[off + 3] = static_cast<uint8_t>((v >> 24) & 0xFFu);
            };
            auto put16 = [&](size_t off, uint16_t v) {
                wh[off + 0] = static_cast<uint8_t>(v & 0xFFu);
                wh[off + 1] = static_cast<uint8_t>((v >> 8) & 0xFFu);
            };
            std::memcpy(wh + 0, "RIFF", 4);
            put32(4, 36u + data_bytes);
            std::memcpy(wh + 8, "WAVE", 4);
            std::memcpy(wh + 12, "fmt ", 4);
            put32(16, 16u);
            put16(20, 1u);
            put16(22, static_cast<uint16_t>(ch));
            put32(24, sample_hz);
            put32(28, sample_hz * ch * 3u);
            put16(32, static_cast<uint16_t>(ch * 3u));
            put16(34, 24u);
            std::memcpy(wh + 36, "data", 4);
            put32(40, data_bytes);
            exp_wav_sha.update(wh, sizeof(wh));

            std::vector<uint8_t> pcm_chunk;
            pcm_chunk.reserve(std::min<size_t>(data_bytes, 65536u * 3u));
            for (size_t i = 0; i < expected_f32.size(); ++i) {
                double s = std::clamp(static_cast<double>(expected_f32[i]), -1.0, 1.0);
                int32_t q = static_cast<int32_t>(std::llround(s * 8388607.0));
                q = std::clamp(q, -8388608, 8388607);
                uint32_t u = static_cast<uint32_t>(q);
                pcm_chunk.push_back(static_cast<uint8_t>(u & 0xFFu));
                pcm_chunk.push_back(static_cast<uint8_t>((u >> 8) & 0xFFu));
                pcm_chunk.push_back(static_cast<uint8_t>((u >> 16) & 0xFFu));
                if (pcm_chunk.size() >= 65536u * 3u) {
                    exp_wav_sha.update(pcm_chunk.data(), pcm_chunk.size());
                    pcm_chunk.clear();
                }
            }
            if (!pcm_chunk.empty()) exp_wav_sha.update(pcm_chunk.data(), pcm_chunk.size());
        }
        auto exp_wav_bytes = exp_wav_sha.finalBytes();
        expected_wav_sha256 = Sha256::toHex(exp_wav_bytes.data());

        if (args.has("--prewrite-fd")) {
            std::vector<uint8_t> sub_bytes = readAllFromFd(std::stoi(args.req("--prewrite-fd")));
            submitted_prewrite_sha256 = Sha256::hex(sub_bytes.data(), sub_bytes.size());
            replay_prewrite_checked = true;
            if (sub_bytes.size() >= sizeof(ExpectedPrewriteHdr)) {
                ExpectedPrewriteHdr sh{};
                std::memcpy(&sh, sub_bytes.data(), sizeof(sh));
                const size_t expected_total = sizeof(ExpectedPrewriteHdr) + expected_f32.size() * sizeof(float);
                if (std::memcmp(sh.magic, "AEPCM32F", 8) == 0 &&
                    sh.sample_hz == sample_hz &&
                    sh.channels == 2u &&
                    sh.frames == expected_audio_frames &&
                    sub_bytes.size() == expected_total) {
                    replay_prewrite_frames_match = true;
                    replay_prewrite_max_abs_diff = 0.0;
                    const uint8_t* ptr = sub_bytes.data() + sizeof(ExpectedPrewriteHdr);
                    for (size_t i = 0; i < expected_f32.size(); ++i) {
                        float sf = 0.0f;
                        std::memcpy(&sf, ptr + i * sizeof(float), sizeof(float));
                        double diff = (std::isfinite(sf) && std::isfinite(expected_f32[i]))
                                          ? std::abs(static_cast<double>(sf) - static_cast<double>(expected_f32[i]))
                                          : 1e9;
                        if (diff > replay_prewrite_max_abs_diff) replay_prewrite_max_abs_diff = diff;
                        if (diff > 1e-6 && replay_prewrite_first_mismatch_frame < 0) {
                            replay_prewrite_first_mismatch_frame = static_cast<int64_t>(i / 2u);
                        }
                    }
                }
            }
        }
    }

    AeGeometryProbe gp{};
    bool gp_area_ratios_measured = false;
    bool gp_supported = false;
    if (plugin.probeGeometryV3(state_buf.data(), 0u, &gp, &gp_area_ratios_measured, &gp_supported) != AE_V3_OK) {
        plugin.destroyV3(state_buf.data());
        throw std::runtime_error("Independent verify: plugin probe_geometry() returned non-zero");
    }
    plugin.destroyV3(state_buf.data());

    // 2. Independent L1-L3 fuzzing & snapshot restore verification
    const uint64_t fuzz_ticks = args.getBoundedU64("--fuzz-ticks", 50000ULL, 0ULL, kMaxFuzzTicks);
    const uint64_t fallback_inv_fuzz_ticks =
        args.getBoundedU64("--fuzz-ticks-if-invariants", 0ULL, 0ULL, kMaxFuzzTicks);
    const uint64_t effective_fuzz_ticks =
        (fuzz_ticks > 0u) ? fuzz_ticks
        : ((declares_custom_invariants || has_check_invariants_hook) ? fallback_inv_fuzz_ticks : 0u);
    FuzzSummary fz{};
    fz.has_check_invariants_hook = has_check_invariants_hook;
    fz.declares_custom_invariants = declares_custom_invariants;
    if (declares_custom_invariants && !has_check_invariants_hook) {
        fz.missing_custom_invariants_hook = true;
        fz.found_violation = true;
        fz.violation_id = "MISSING_CUSTOM_INVARIANTS_HOOK";
    } else if (effective_fuzz_ticks > 0u) {
        FuzzOptions fopts;
        fopts.seed = tape.header.seed;
        fopts.target_ticks = effective_fuzz_ticks;
        fopts.max_ticks_per_run = 240;
        fopts.snapshot_interval = 40;
        fopts.require_l3 = true;
        fopts.enable_shrink = false;
        fopts.config_bytes = cfg_bytes;
        fopts.data_pack_bytes = dp_bytes;
        fz = runFuzzer(plugin, fopts);
    }

    // 3. Independent G6 self-play verification (skipped when --selfplay-games 0)
    const uint64_t sp_games_u64 = args.getBoundedU64("--selfplay-games", 1000ULL, 0ULL, kMaxSelfplayGames);
    const uint64_t sp_max_ticks_u64 = args.getBoundedU64("--selfplay-max-ticks", 500ULL, 1ULL, kMaxFuzzTicks);
    SelfPlaySummary sp{};
    if (sp_games_u64 > 0u) {
        sp = runSelfPlay(plugin, tape.header.seed, static_cast<uint32_t>(sp_games_u64),
                         static_cast<uint32_t>(sp_max_ticks_u64), cfg_bytes, dp_bytes);
    }

    // 4. Independent G_SAVE_MIGRATE verification (when --legacy-save-fd is provided)
    bool has_save_migrate_probe = false;
    Json sm_out = Json::object();
    if (args.has("--legacy-save-fd")) {
        has_save_migrate_probe = true;
        const std::vector<uint8_t> legacy_raw = readAllFromFd(std::stoi(args.req("--legacy-save-fd")));
        const uint64_t verify_ticks_u64 =
            args.getBoundedU64("--migrate-verify-ticks", 60ULL, 1ULL, kMaxSaveMigrateVerifyTicks);
        const uint32_t verify_ticks = static_cast<uint32_t>(verify_ticks_u64);
        const bool has_ref = args.has("--ref-save-fd");
        const std::vector<uint8_t> ref_raw = has_ref
            ? readAllFromFd(std::stoi(args.req("--ref-save-fd")))
            : std::vector<uint8_t>{};

        const uint32_t cur_schema = api->state_schema_version;
        const bool plugin_has_migrate = (api->migrate != nullptr);
        sm_out["plugin_has_migrate"] = plugin_has_migrate;
        sm_out["current_schema_version"] = static_cast<int64_t>(cur_schema);
        sm_out["verify_ticks"] = static_cast<int64_t>(verify_ticks);

        ae::core::SaveParseResult leg_pr = ae::core::parseSaveContainer(legacy_raw.data(), legacy_raw.size(), "legacy_save");
        if (leg_pr.ok() && leg_pr.data.host_checkpoint_binding_hash != 0ULL) {
            leg_pr.error   = ae::core::SaveParseError::UnsupportedFormat;
            leg_pr.message = "CHECKPOINT_REQUIRED: companion .hostcp required for bound save";
        } else if (leg_pr.ok() && leg_pr.data.exec_state == AE_EXEC_FINISHED) {
            leg_pr.error   = ae::core::SaveParseError::UnsupportedFormat;
            leg_pr.message = "INPUT_AFTER_FINISH: cannot verify post-migrate ticks from a finished save";
        }
        sm_out["legacy_parse_ok"] = leg_pr.ok();
        if (!leg_pr.ok()) {
            sm_out["legacy_parse_error"] = leg_pr.message;
        }
        const std::string plugin_gid(spec.game_id, ::strnlen(spec.game_id, sizeof(spec.game_id)));
        const uint64_t expected_gid_hash = ae::core::computeSaveGameIdHash(plugin_gid);
        auto checkSaveGameIdCompat = [&](const ae::core::SaveContainerData& sd) -> bool {
            if (expected_gid_hash == 0ULL) return false;
            // Exact parity with StepperV3::loadSaveFileAtomic (stepper.cpp:496-519) for both LSS1 & LSS2:
            if (sd.game_id_hash != 0ULL && sd.game_id_hash != expected_gid_hash) {
                return false;
            }
            if (!sd.game_identity.empty() &&
                ae::core::computeSaveGameIdHash(sd.game_identity) != expected_gid_hash) {
                return false;
            }
            if (sd.game_id_hash == 0ULL && sd.game_identity.empty()) {
                return false;
            }
            return true;
        };

        const bool legacy_older     = leg_pr.ok() && (leg_pr.data.schema_version < cur_schema);
        const bool legacy_gid_match = leg_pr.ok() && checkSaveGameIdCompat(leg_pr.data);
        const bool legacy_cfg_match = leg_pr.ok() && (leg_pr.data.config_xxh3_64 == cfg_xxh3);
        const bool legacy_dp_match  = leg_pr.ok() && (leg_pr.data.data_pack_xxh3_64 == dp_xxh3);
        sm_out["plugin_game_id"] = plugin_gid;
        sm_out["expected_game_id_hash"] = hexU64(expected_gid_hash);
        sm_out["legacy_game_identity"] = leg_pr.ok() ? leg_pr.data.game_identity : std::string{};
        sm_out["legacy_game_id_hash"] = leg_pr.ok() ? hexU64(leg_pr.data.game_id_hash) : std::string("0x0000000000000000");
        sm_out["legacy_game_id_match"] = legacy_gid_match;
        sm_out["legacy_schema_version"] = leg_pr.ok() ? static_cast<int64_t>(leg_pr.data.schema_version) : -1;
        sm_out["legacy_schema_older"] = legacy_older;
        sm_out["legacy_saved_tick"] = leg_pr.ok() ? static_cast<int64_t>(leg_pr.data.tick) : -1;
        sm_out["legacy_seed"] = leg_pr.ok() ? static_cast<int64_t>(leg_pr.data.seed) : -1;
        sm_out["tape_tick_count"] = static_cast<int64_t>(tape.header.tick_count);
        sm_out["tape_seed"] = static_cast<int64_t>(tape.header.seed);
        sm_out["legacy_config_hash_match"] = legacy_cfg_match;
        sm_out["legacy_data_pack_hash_match"] = legacy_dp_match;

        ae::core::SaveParseResult ref_pr{};
        bool ref_gid_match = false;
        bool ref_cfg_match = false;
        bool ref_dp_match  = false;
        if (has_ref) {
            ref_pr = ae::core::parseSaveContainer(ref_raw.data(), ref_raw.size(), "reference_save");
            if (ref_pr.ok() && ref_pr.data.host_checkpoint_binding_hash != 0ULL) {
                ref_pr.error   = ae::core::SaveParseError::UnsupportedFormat;
                ref_pr.message = "CHECKPOINT_REQUIRED: companion .hostcp required for reference save";
            } else if (ref_pr.ok() && ref_pr.data.exec_state == AE_EXEC_FINISHED) {
                ref_pr.error   = ae::core::SaveParseError::UnsupportedFormat;
                ref_pr.message = "INPUT_AFTER_FINISH: reference save is already finished";
            }
            ref_gid_match = ref_pr.ok() && checkSaveGameIdCompat(ref_pr.data);
            ref_cfg_match = ref_pr.ok() && (ref_pr.data.config_xxh3_64 == cfg_xxh3);
            ref_dp_match  = ref_pr.ok() && (ref_pr.data.data_pack_xxh3_64 == dp_xxh3);
            sm_out["reference_parse_ok"] = ref_pr.ok();
            sm_out["reference_game_identity"] = ref_pr.ok() ? ref_pr.data.game_identity : std::string{};
            sm_out["reference_game_id_hash"]  = ref_pr.ok() ? hexU64(ref_pr.data.game_id_hash) : std::string("0x0000000000000000");
            sm_out["reference_game_id_match"] = ref_gid_match;
            sm_out["reference_config_hash_match"] = ref_cfg_match;
            sm_out["reference_data_pack_hash_match"] = ref_dp_match;
        }

        bool migrate_ok = false;
        bool tick_continuity_ok = false;
        int64_t post_migrate_tick = -1;
        int64_t post_step1_tick = -1;
        int64_t first_step_summary_tick = -1;
        uint64_t post_migrate_violations = 0;
        std::string first_mig_viol_id;
        bool reload_bit_exact = false;
        bool ref_checked = false;
        bool ref_bit_exact = false;
        bool cont_checked = false;
        bool cont_bit_exact = false;
        bool corrupt_all_passed = false;
        uint64_t corrupt_max_mutated = 0;

        auto observeEntityTick = [&](const void* st_ptr, uint64_t& out_tick) -> bool {
            AeEntityObsHeader hdr{};
            if (plugin.extractEntitiesV3(st_ptr, &hdr, nullptr, 0u) == AE_V3_OK) {
                out_tick = hdr.tick;
                return true;
            }
            return false;
        };

        auto runDeterministicTicks = [&](void* st_ptr, uint64_t base_tick, uint32_t n_ticks,
                                         uint64_t& out_final_hash,
                                         bool check_continuity,
                                         bool& out_mono_ok,
                                         int64_t& out_first_sum_tick,
                                         int64_t& out_after_step1_ent_tick,
                                         uint64_t& out_viols,
                                         std::string& out_first_viol) -> std::string {
            Sha256 chain;
            AeHostSpeedV3 sp1 = ae_host_speed_v3_make(1u, 1u);
            AeStepSummaryV3 prev_s{};
            out_mono_ok = true;
            out_first_sum_tick = -1;
            out_after_step1_ent_tick = -1;
            out_viols = 0;
            out_first_viol.clear();
            char vbuf[128]{};
            for (uint32_t t = 0; t < n_ticks; ++t) {
                AeInputEventV3 ev{};
                ev.tick = base_tick + t;
                ev.source = 0u;
                ev.command_id = static_cast<uint32_t>(1000u + t);
                ev.action = 1u;
                ev.v[0] = static_cast<int64_t>((t % 5u) + 1u);
                AeCommandResultV3 cr{};
                AeStepSummaryV3 sum{};
                uint32_t rcnt = 1u;
                if (plugin.stepV3(st_ptr, &ev, 1u, nullptr, 0u, &sp1, &sum, &cr, &rcnt) != AE_V3_OK) {
                    out_mono_ok = false;
                    return {};
                }
                if (t == 0u) {
                    out_first_sum_tick = static_cast<int64_t>(sum.tick);
                    uint64_t et1 = 0u;
                    if (observeEntityTick(st_ptr, et1)) {
                        out_after_step1_ent_tick = static_cast<int64_t>(et1);
                    }
                } else if (check_continuity && sum.tick != prev_s.tick + 1ULL) {
                    out_mono_ok = false;
                }
                if (check_continuity && api->check_invariants) {
                    vbuf[0] = '\0';
                    if (api->check_invariants(st_ptr, (t == 0u ? nullptr : &prev_s), &sum, vbuf, sizeof(vbuf)) != 0) {
                        ++out_viols;
                        if (out_first_viol.empty()) {
                            out_first_viol = (vbuf[0] != '\0') ? std::string(vbuf) : "POST_MIGRATE_INVARIANT";
                        }
                    }
                }
                chain.update(&sum, sizeof(sum));
                out_final_hash = sum.state_hash_64;
                prev_s = sum;
            }
            auto b = chain.finalBytes();
            return Sha256::toHex(b.data());
        };

        auto countMutatedBytes = [](const uint8_t* a, const uint8_t* b, size_t n) -> uint64_t {
            uint64_t diff = 0;
            for (size_t i = 0; i < n; ++i) {
                if (a[i] != b[i]) ++diff;
            }
            return diff;
        };

        if (plugin_has_migrate && leg_pr.ok() && legacy_older) {
            // 4a. Verify 5 corrupt save classes NEVER mutate even 1 byte of live state
            AlignedStateBuffer live_buf(plugin.stateBytes(), plugin.stateAlign());
            if (plugin.createV3(leg_pr.data.seed,
                                cfg_bytes.empty() ? nullptr : cfg_bytes.data(),
                                static_cast<uint32_t>(cfg_bytes.size()),
                                dp_bytes.empty() ? nullptr : dp_bytes.data(),
                                static_cast<uint32_t>(dp_bytes.size()),
                                live_buf.data()) == AE_V3_OK) {
                // Step once so live state is non-trivial
                AeHostSpeedV3 sp1 = ae_host_speed_v3_make(1u, 1u);
                AeStepSummaryV3 init_sum{};
                uint32_t r0 = 0;
                (void)plugin.stepV3(live_buf.data(), nullptr, 0u, nullptr, 0u, &sp1, &init_sum, nullptr, &r0);

                std::vector<uint8_t> live_snap(plugin.stateBytes());
                std::memcpy(live_snap.data(), live_buf.data(), plugin.stateBytes());

                auto attemptLoadRaw = [&](const std::vector<uint8_t>& candidate, const char* case_name,
                                          bool& out_rejected, uint64_t& out_mutated) {
                    ae::core::SaveParseResult pr = ae::core::parseSaveContainer(candidate.data(), candidate.size(), case_name);
                    if (!pr.ok() || pr.data.host_checkpoint_binding_hash != 0ULL) {
                        out_rejected = true;
                    } else if (pr.data.schema_version > cur_schema) {
                        out_rejected = true;
                    } else {
                        int rc = ae_v3_load_or_migrate_atomic(
                            api, live_buf.data(), pr.data.schema_version,
                            pr.data.payload.data(), static_cast<uint32_t>(pr.data.payload.size()));
                        out_rejected = (rc != AE_V3_OK);
                    }
                    out_mutated = countMutatedBytes(live_snap.data(),
                                                    static_cast<const uint8_t*>(live_buf.data()),
                                                    plugin.stateBytes());
                    if (out_mutated > corrupt_max_mutated) corrupt_max_mutated = out_mutated;
                };

                Json cases = Json::object();
                bool c_all = true;
                auto runCase = [&](const char* cname, const std::vector<uint8_t>& bytes) {
                    bool rej = false;
                    uint64_t mut = 0;
                    attemptLoadRaw(bytes, cname, rej, mut);
                    Json cj = Json::object();
                    cj["rejected"] = rej;
                    cj["mutated_bytes"] = static_cast<int64_t>(mut);
                    cases[cname] = cj;
                    if (!rej || mut != 0) c_all = false;
                };

                // Case 1: Bad magic
                {
                    auto b = legacy_raw;
                    if (!b.empty()) b[0] ^= 0xFFu;
                    runCase("bad_magic", b);
                }
                // Case 2: 1-bit flip in payload/checksum
                {
                    auto b = legacy_raw;
                    if (!b.empty()) b.back() ^= 0x01u;
                    runCase("checksum_bit_flip", b);
                }
                // Case 3: Truncated save
                {
                    auto b = legacy_raw;
                    if (b.size() > 8u) b.resize(b.size() - 8u);
                    else b.clear();
                    runCase("truncated", b);
                }
                // Case 4: Unsupported future schema version
                {
                    ae::core::SaveContainerData fut = leg_pr.data;
                    fut.schema_version = cur_schema + 99u;
                    runCase("unsupported_version", ae::core::encodeSaveLss2(fut));
                }
                // Case 5: Valid LSS2 container with corrupt inner payload rejected by plugin migrate()
                {
                    ae::core::SaveContainerData badp = leg_pr.data;
                    badp.payload = {0xDEu, 0xADu};
                    runCase("plugin_rejected_payload", ae::core::encodeSaveLss2(badp));
                }

                corrupt_all_passed = c_all;
                sm_out["corrupt_cases"] = cases;

                // 4b. Perform valid atomic migration from legacy_save -> verify tick continuity + run verify_ticks
                const int mrc = ae_v3_load_or_migrate_atomic(
                    api, live_buf.data(), leg_pr.data.schema_version,
                    leg_pr.data.payload.data(), static_cast<uint32_t>(leg_pr.data.payload.size()));
                migrate_ok = (mrc == AE_V3_OK);
                sm_out["migrate_rc"] = mrc;

                if (migrate_ok) {
                    uint64_t obs_pre_tick = 0u;
                    const bool has_pre_ent = observeEntityTick(live_buf.data(), obs_pre_tick);
                    if (has_pre_ent) post_migrate_tick = static_cast<int64_t>(obs_pre_tick);

                    // Capture upgraded v2 bytes right after migration
                    const uint32_t cap = std::max<uint32_t>(plugin.stateBytes() * 2u, 4096u);
                    std::vector<uint8_t> upg_bytes(cap);
                    uint32_t upg_len = 0u;
                    const bool save_ok = (api->save_state(live_buf.data(), upg_bytes.data(), cap, &upg_len) == AE_V3_OK && upg_len <= cap);
                    upg_bytes.resize(save_ok ? upg_len : 0u);

                    uint64_t mig_final = 0;
                    bool mono_ok = false;
                    const std::string mig_chain = runDeterministicTicks(
                        live_buf.data(), leg_pr.data.tick, verify_ticks, mig_final,
                        true, mono_ok, first_step_summary_tick, post_step1_tick,
                        post_migrate_violations, first_mig_viol_id);
                    sm_out["migrated_state_chain_sha256"] = mig_chain;
                    sm_out["migrated_final_hash"] = hexU64(mig_final);

                    const int64_t want_saved = static_cast<int64_t>(leg_pr.data.tick);
                    const bool sum_tick_ok = (first_step_summary_tick == want_saved + 1) ||
                                             (first_step_summary_tick == want_saved &&
                                              (post_step1_tick < 0 || post_step1_tick == want_saved + 1));
                    const bool pre_ent_ok = !has_pre_ent || (post_migrate_tick == want_saved);
                    const bool step1_ent_ok = (post_step1_tick < 0) || (post_step1_tick == want_saved + 1);
                    tick_continuity_ok = !mig_chain.empty() && mono_ok && sum_tick_ok && pre_ent_ok && step1_ent_ok;

                    // Reload upgraded bytes cleanly and verify 0-bit match across verify_ticks
                    if (save_ok && !mig_chain.empty()) {
                        AlignedStateBuffer rel_buf(plugin.stateBytes(), plugin.stateAlign());
                        if (plugin.createV3(leg_pr.data.seed,
                                            cfg_bytes.empty() ? nullptr : cfg_bytes.data(),
                                            static_cast<uint32_t>(cfg_bytes.size()),
                                            dp_bytes.empty() ? nullptr : dp_bytes.data(),
                                            static_cast<uint32_t>(dp_bytes.size()),
                                            rel_buf.data()) == AE_V3_OK &&
                            ae_v3_load_or_migrate_atomic(api, rel_buf.data(), cur_schema,
                                                         upg_bytes.data(), upg_len) == AE_V3_OK) {
                            uint64_t rel_final = 0;
                            bool d_mono = false;
                            int64_t d_ft = -1, d_et = -1;
                            uint64_t d_v = 0;
                            std::string d_vs;
                            const std::string rel_chain = runDeterministicTicks(
                                rel_buf.data(), leg_pr.data.tick, verify_ticks, rel_final,
                                false, d_mono, d_ft, d_et, d_v, d_vs);
                            reload_bit_exact = (!rel_chain.empty() && rel_chain == mig_chain && rel_final == mig_final);
                            sm_out["upgraded_reload_state_chain_sha256"] = rel_chain;
                        }
                        plugin.destroyV3(rel_buf.data());
                    }

                    // If reference_save was provided, verify game_id/config/data_pack/tick/seed AND 0-bit match
                    if (has_ref) {
                        if (ref_pr.ok() &&
                            ref_gid_match && ref_cfg_match && ref_dp_match &&
                            ref_pr.data.schema_version == cur_schema &&
                            ref_pr.data.tick == leg_pr.data.tick &&
                            ref_pr.data.seed == leg_pr.data.seed) {
                            AlignedStateBuffer ref_buf(plugin.stateBytes(), plugin.stateAlign());
                            if (plugin.createV3(ref_pr.data.seed,
                                                cfg_bytes.empty() ? nullptr : cfg_bytes.data(),
                                                static_cast<uint32_t>(cfg_bytes.size()),
                                                dp_bytes.empty() ? nullptr : dp_bytes.data(),
                                                static_cast<uint32_t>(dp_bytes.size()),
                                                ref_buf.data()) == AE_V3_OK &&
                                ae_v3_load_or_migrate_atomic(api, ref_buf.data(), cur_schema,
                                                             ref_pr.data.payload.data(),
                                                             static_cast<uint32_t>(ref_pr.data.payload.size())) == AE_V3_OK) {
                                ref_checked = true;
                                uint64_t ref_final = 0;
                                bool d_mono = false;
                                int64_t d_ft = -1, d_et = -1;
                                uint64_t d_v = 0;
                                std::string d_vs;
                                const std::string ref_chain = runDeterministicTicks(
                                    ref_buf.data(), ref_pr.data.tick, verify_ticks, ref_final,
                                    false, d_mono, d_ft, d_et, d_v, d_vs);
                                ref_bit_exact = (!ref_chain.empty() && ref_chain == mig_chain && ref_final == mig_final);
                                sm_out["reference_state_chain_sha256"] = ref_chain;
                                sm_out["reference_final_hash"] = hexU64(ref_final);
                            }
                            plugin.destroyV3(ref_buf.data());
                        }
                        sm_out["reference_baseline_checked"] = ref_checked;
                        sm_out["reference_bit_exact"] = ref_bit_exact;
                    } else if (leg_pr.data.seed == tape.header.seed && leg_pr.data.tick <= tape.header.tick_count) {
                        // Independent continuous baseline from scratch: canonical replay tape[0 .. saved_tick), then run verify_ticks
                        AlignedStateBuffer cont_buf(plugin.stateBytes(), plugin.stateAlign());
                        ae::core::CanonicalStepperOptionsV3 contOpts{};
                        contOpts.header_opts.is_legacy_v1            = tape.is_legacy_v1;
                        contOpts.header_opts.enforce_identity_and_hz = false;
                        contOpts.header_opts.enforce_config_datapack = true;
                        contOpts.has_tick_limit                      = true;
                        contOpts.tick_limit                          = static_cast<uint32_t>(leg_pr.data.tick);
                        contOpts.extract_step_events                 = false;
                        contOpts.synth_audio                         = false;
                        contOpts.validate_header                     = false;
                        contOpts.external_state                      = cont_buf.data();
                        ae::core::CanonicalTapeResultV3 contRes{};
                        const auto cerr = ae::core::runCanonicalTapeV3(
                            api, spec, tapeView,
                            cfg_bytes.empty() ? nullptr : cfg_bytes.data(), cfg_bytes.size(),
                            dp_bytes.empty() ? nullptr : dp_bytes.data(), dp_bytes.size(),
                            contOpts, contRes);
                        if (cerr.ok) {
                            cont_checked = true;
                            uint64_t cont_final = 0;
                            bool d_mono = false;
                            int64_t d_ft = -1, d_et = -1;
                            uint64_t d_v = 0;
                            std::string d_vs;
                            const std::string cont_chain = runDeterministicTicks(
                                cont_buf.data(), leg_pr.data.tick, verify_ticks, cont_final,
                                false, d_mono, d_ft, d_et, d_v, d_vs);
                            cont_bit_exact = (!cont_chain.empty() && cont_chain == mig_chain && cont_final == mig_final);
                            sm_out["continuous_baseline_state_chain_sha256"] = cont_chain;
                            sm_out["continuous_baseline_final_hash"] = hexU64(cont_final);
                            plugin.destroyV3(cont_buf.data());
                        }
                    }
                }
                plugin.destroyV3(live_buf.data());
            }
        }

        sm_out["migrate_succeeded"] = migrate_ok;
        sm_out["post_migrate_tick"] = post_migrate_tick;
        sm_out["post_step1_tick"] = post_step1_tick;
        sm_out["first_step_summary_tick"] = first_step_summary_tick;
        sm_out["tick_continuity_ok"] = tick_continuity_ok;
        sm_out["post_migrate_violations"] = static_cast<int64_t>(post_migrate_violations);
        if (!first_mig_viol_id.empty()) sm_out["first_post_migrate_violation_id"] = first_mig_viol_id;
        sm_out["upgraded_reload_bit_exact"] = reload_bit_exact;
        sm_out["reference_baseline_checked"] = ref_checked;
        sm_out["continuous_baseline_checked"] = cont_checked;
        sm_out["continuous_baseline_bit_exact"] = cont_bit_exact;
        sm_out["independent_baseline_verified"] = (ref_checked && ref_bit_exact) || (cont_checked && cont_bit_exact);
        sm_out["corrupt_reject_all_passed"] = corrupt_all_passed;
        sm_out["corrupt_max_mutated_bytes"] = static_cast<int64_t>(corrupt_max_mutated);
    }

    const bool worker_rejected =
        fz.missing_custom_invariants_hook ||
        (replay_violations > 0u) ||
        fz.found_violation;
    Json out = Json::object();
    if (worker_rejected) {
        out["status"] = "reject";
        out["error"] = fz.missing_custom_invariants_hook
            ? std::string("MISSING_CUSTOM_INVARIANTS_HOOK")
            : (!first_viol_id.empty() ? first_viol_id
               : (!fz.violation_id.empty() ? fz.violation_id : std::string("INVARIANT_VIOLATION")));
    } else {
        out["status"] = "ok";
    }

    Json spj = Json::object();
    spj["game_id"] = std::string(spec.game_id);
    spj["abi_version"] = static_cast<int64_t>(plugin.abiVersion());
    spj["abi_entry"] = std::string(pluginAbiKindName(plugin.abiKind()));
    spj["state_align"] = static_cast<int64_t>(plugin.stateAlign());
    spj["state_schema_version"] = static_cast<int64_t>(plugin.stateSchemaVersion());
    spj["tick_hz"] = static_cast<int64_t>(tick_hz);
    spj["sample_hz"] = static_cast<int64_t>(sample_hz);
    spj["state_bytes"] = static_cast<int64_t>(plugin.stateBytes());
    spj["layout_hash"] = hexU64(ae_abi_v3_compute_layout_hash());
    spj["capability_flags"] = static_cast<int64_t>(spec.capability_flags);
    spj["declares_custom_invariants"] = declares_custom_invariants;
    spj["has_check_invariants_hook"] = has_check_invariants_hook;
    out["plugin_spec"] = spj;

    auto hb = hud_chain.finalBytes();
    auto cb = contact_chain.finalBytes();
    auto ab = audio_chain.finalBytes();

    Json rj = Json::object();
    rj["ticks"] = static_cast<int64_t>(canonicalRes.ticks_executed);
    rj["paused"] = canonicalRes.paused;
    rj["config_xxh3_64"] = hexU64(cfg_xxh3);
    rj["data_pack_xxh3_64"] = hexU64(dp_xxh3);
    rj["exec_state"] = static_cast<int64_t>(curr.exec_state);
    rj["outcome_id"] = static_cast<int64_t>(curr.outcome_id);
    rj["final_state_hash_64"] = hexU64(replay_final_state_hash);
    rj["state_chain_sha256"] = replay_state_chain_sha256;
    rj["live_state_chain_sha256"] = live_state_chain_sha256;
    rj["live_equals_replay_independent"] = live_equals_replay_independent;
    rj["hud_chain_sha256"] = Sha256::toHex(hb.data());
    rj["contact_chain_sha256"] = Sha256::toHex(cb.data());
    rj["audio_chain_sha256"] = Sha256::toHex(ab.data());
    rj["violations"] = static_cast<int64_t>(replay_violations);
    rj["has_check_invariants_hook"] = has_check_invariants_hook;
    rj["invariant_checks_executed"] = static_cast<int64_t>(replay_invariant_checks_executed);
    rj["first_violation_id"] = first_viol_id;
    rj["first_violation_tick"] = first_viol_tick;
    rj["l3_event_mask"] = hexU64(replay_l3_mask);
    rj["contact_sample_offset_max"] = static_cast<int64_t>(contact_sample_offset_max);
    rj["contact_without_sound"] = static_cast<int64_t>(contact_without_sound);
    rj["hud_overlap_pairs"] = static_cast<int64_t>(hud_overlaps_total);
    rj["hud_out_of_safe_area"] = static_cast<int64_t>(hud_oob_total);
    rj["hud_active_sample_count"] = static_cast<int64_t>(hud_active_sample_count);
    rj["hud_min_wcag_contrast"] = (hud_active_sample_count > 0u) ? hud_min_contrast : 0.0;
    rj["expected_audio_frames"] = static_cast<int64_t>(expected_audio_frames);
    rj["expected_prewrite_sha256"] = expected_prewrite_sha256;
    rj["expected_wav_sha256"] = expected_wav_sha256;
    rj["submitted_prewrite_sha256"] = submitted_prewrite_sha256;
    rj["replay_prewrite_checked"] = replay_prewrite_checked;
    rj["replay_prewrite_frames_match"] = replay_prewrite_frames_match;
    rj["replay_prewrite_max_abs_diff"] = replay_prewrite_max_abs_diff;
    rj["replay_prewrite_first_mismatch_frame"] = replay_prewrite_first_mismatch_frame;
    Json rl3 = Json::object();
    for (uint32_t c = 0; c < api->l3_cell_count; ++c) {
        const char* nm = api->get_l3_cell_name ? api->get_l3_cell_name(c) : nullptr;
        std::string name = (nm && nm[0] != '\0') ? std::string(nm) : ("cell_" + std::to_string(c));
        rl3[name] = static_cast<int64_t>(replay_l3_hits[c]);
    }
    rj["l3_hits"] = rl3;
    out["replay"] = rj;

    const bool gp_penetration_measured = gp_supported;
    const bool gp_cancel_measured = gp_supported && (plugin.abiKind() == PluginAbiKind::V1);
    Json gpj = Json::object();
    gpj["pose_index"] = static_cast<int64_t>(gp.pose_index);
    gpj["probe_supported"] = gp_supported;
    gpj["penetration_measured"] = gp_penetration_measured;
    gpj["area_ratios_measured"] = gp_area_ratios_measured;
    gpj["cancel_continuity_measured"] = gp_cancel_measured;
    gpj["max_penetration_mm"] = gp_penetration_measured ? Json(gp.max_penetration_mm) : Json(nullptr);
    if (gp_area_ratios_measured) {
        gpj["min_area_ratio"] = gp.min_area_ratio;
        gpj["max_area_ratio"] = gp.max_area_ratio;
    } else {
        gpj["min_area_ratio"] = Json(nullptr);
        gpj["max_area_ratio"] = Json(nullptr);
    }
    gpj["ik_foot_slide_um"] = gp_cancel_measured ? Json(gp.ik_foot_slide_um) : Json(nullptr);
    gpj["cancel_continuity_um"] = gp_cancel_measured ? Json(gp.cancel_continuity_um) : Json(nullptr);
    out["geometry_probe"] = gpj;

    Json fj = Json::object();
    fj["ticks_executed"] = static_cast<int64_t>(fz.ticks_executed);
    fj["found_violation"] = fz.found_violation;
    fj["violation_id"] = fz.violation_id;
    fj["failing_seed"] = fz.failing_seed;
    fj["failing_tick"] = static_cast<int64_t>(fz.failing_tick);
    fj["snapshot_checks"] = static_cast<int64_t>(fz.snapshot_checks);
    fj["snapshot_mismatches"] = static_cast<int64_t>(fz.snapshot_mismatches);
    fj["has_check_invariants_hook"] = fz.has_check_invariants_hook;
    fj["declares_custom_invariants"] = fz.declares_custom_invariants;
    fj["missing_custom_invariants_hook"] = fz.missing_custom_invariants_hook;
    fj["invariant_checks_executed"] = static_cast<int64_t>(fz.invariant_checks_executed);
    Json fl3 = Json::object();
    for (const auto& [k, v] : fz.l3_hits) fl3[k] = static_cast<int64_t>(v);
    fj["l3_hits"] = fl3;
    Json req_names = Json::array();
    uint64_t rmask = api->get_l3_required_mask ? api->get_l3_required_mask() : 0ULL;
    for (uint32_t c = 0; c < api->l3_cell_count; ++c) {
        if ((rmask >> c) & 1ULL) {
            const char* nm = api->get_l3_cell_name ? api->get_l3_cell_name(c) : nullptr;
            req_names.push((nm && nm[0] != '\0') ? std::string(nm) : ("cell_" + std::to_string(c)));
        }
    }
    fj["l3_required_names"] = req_names;
    out["independent_fuzz"] = fj;

    Json sp_out = Json::object();
    sp_out["games"] = static_cast<int64_t>(sp.games);
    sp_out["exec_finished"] = static_cast<int64_t>(sp.exec_finished);
    sp_out["exec_paused"] = static_cast<int64_t>(sp.exec_paused);
    sp_out["exec_error"] = static_cast<int64_t>(sp.exec_error);
    sp_out["p0_wins"] = static_cast<int64_t>(sp.p0_wins);
    sp_out["p1_wins"] = static_cast<int64_t>(sp.p1_wins);
    sp_out["draws"] = static_cast<int64_t>(sp.draws);
    sp_out["unfinished"] = static_cast<int64_t>(sp.unfinished);
    sp_out["deadlocks"] = static_cast<int64_t>(sp.deadlocks);
    sp_out["p0_win_rate"] = sp.p0_win_rate;
    sp_out["median_ticks"] = static_cast<int64_t>(sp.median_ticks);
    sp_out["effective_max_ticks_per_game"] = static_cast<int64_t>(sp_max_ticks_u64);
    sp_out["has_first_unfinished_seed"] = sp.has_first_unfinished_seed;
    sp_out["first_unfinished_seed"] = sp.has_first_unfinished_seed ? Json(sp.first_unfinished_seed) : Json(nullptr);
    Json oc = Json::object();
    for (const auto& [oid, cnt] : sp.outcome_counts) {
        auto it = sp.outcome_names.find(oid);
        const std::string key = (it != sp.outcome_names.end()) ? it->second : std::to_string(oid);
        oc[key] = static_cast<int64_t>(cnt);
    }
    sp_out["outcome_counts"] = oc;
    out["independent_selfplay"] = sp_out;
    if (has_save_migrate_probe) {
        out["save_migrate"] = sm_out;
    }

    std::cout << out.dump() << "\n";
    return worker_rejected ? 1 : 0;
}

int opFuzz(const WorkerArgs& args) {
    GamePlugin plugin;
    loadWorkerPlugin(args, plugin);

    std::vector<uint8_t> cfg_bytes;
    std::vector<uint8_t> dp_bytes;
    if (args.has("--config")) cfg_bytes = readRegularFileOnce(args.get("--config"), false).bytes;
    if (args.has("--data-pack")) dp_bytes = readRegularFileOnce(args.get("--data-pack"), false).bytes;

    const bool has_golden = args.has("--golden") && !args.get("--golden").empty();
    if (args.has("--threads")) {
        ParallelFuzzOptions popts;
        popts.num_threads       = static_cast<uint32_t>(
            args.getBoundedU64("--threads", 1ULL, 1ULL, 64ULL));
        popts.target_ticks      = args.getBoundedU64("--ticks", 200000ULL, 0ULL, kMaxFuzzTicks);
        popts.seed              = args.getU64("--seed", 20261227ULL);
        popts.max_ticks_per_run = static_cast<uint32_t>(
            args.getBoundedU64("--max-ticks-per-run", 240ULL, 1ULL, kMaxFuzzTicks));
        popts.require_l3        = args.has("--require-l3");
        popts.enable_shrink     = !args.has("--no-shrink");
        popts.out_dir           = args.get("--out");
        popts.config_bytes      = cfg_bytes;
        popts.data_pack_bytes   = dp_bytes;

        ParallelFuzzSummary ps = runFuzzerV3Parallel(plugin, popts);
        Json rep = parallelFuzzV3ToJson(ps);
        rep["status"] = "ok";
        rep["game_id"] = std::string(plugin.v3Spec().game_id);
        rep["abi_version"] = static_cast<int64_t>(plugin.abiVersion());
        rep["seed"] = popts.seed;
        bool golden_ok = true;
        if (has_golden) {
            // A142: Perform L4 golden check alongside parallel fuzzing rather than silently dropping --threads.
            FuzzOptions gopts;
            gopts.seed = popts.seed;
            gopts.target_ticks = 0u;
            gopts.max_ticks_per_run = popts.max_ticks_per_run;
            gopts.require_l3 = false;
            gopts.enable_shrink = false;
            gopts.golden_path = args.get("--golden");
            gopts.config_bytes = cfg_bytes;
            gopts.data_pack_bytes = dp_bytes;
            FuzzSummary gs = runFuzzer(plugin, gopts);
            Json g = Json::object();
            g["match"] = gs.golden_match;
            g["expected_ticks"] = static_cast<int64_t>(gs.golden_expected_ticks);
            g["compared_ticks"] = static_cast<int64_t>(gs.golden_compared_ticks);
            g["final_state_hash_64"] = hexU64(gs.golden_final_state_hash);
            if (!gs.golden_match) g["first_diff_tick"] = static_cast<int64_t>(gs.golden_first_diff_tick);
            rep["l4_golden"] = g;
            golden_ok = (!gs.golden_checked || gs.golden_match);
        }
        const bool pass = !ps.found_violation && ps.snapshot_mismatches == 0u &&
                          (!popts.require_l3 || ps.l3_uncovered_required == 0u) && golden_ok;
        rep["fuzz_status"] = pass ? "pass" : "reject";
        if (!popts.out_dir.empty()) {
            fs::create_directories(popts.out_dir);
            const fs::path rep_path = fs::path(popts.out_dir) / "fuzz_report.json";
            std::ofstream f(rep_path, std::ios::binary | std::ios::trunc);
            f << rep.dump(2) << "\n";
            f.flush();
            f.close();
            if (!f) throw std::runtime_error("Failed writing fuzz_report.json: " + rep_path.string());
        }
        std::cout << rep.dump() << "\n";
        return 0;
    }

    FuzzOptions opts;
    opts.target_ticks = args.getBoundedU64("--ticks", 200000ULL, 0ULL, kMaxFuzzTicks);
    opts.seed = args.getU64("--seed", 20261227ULL);
    opts.max_ticks_per_run = static_cast<uint32_t>(
        args.getBoundedU64("--max-ticks-per-run", 240ULL, 1ULL, kMaxFuzzTicks));
    opts.require_l3 = args.has("--require-l3");
    opts.enable_shrink = !args.has("--no-shrink");
    opts.out_dir = args.get("--out");
    opts.golden_path = args.get("--golden");
    opts.config_bytes = std::move(cfg_bytes);
    opts.data_pack_bytes = std::move(dp_bytes);

    FuzzSummary s = runFuzzer(plugin, opts);

    Json rep = Json::object();
    rep["status"] = "ok";
    rep["protocol"] = "ae-fuzz/v3";
    rep["game_id"] = std::string(plugin.v3Spec().game_id);
    rep["abi_version"] = static_cast<int64_t>(plugin.abiVersion());
    rep["seed"] = opts.seed;
    rep["ticks_executed"] = static_cast<int64_t>(s.ticks_executed);
    rep["runs_executed"] = static_cast<int64_t>(s.runs_executed);
    rep["elapsed_ms"] = s.elapsed_ms;
    rep["ticks_per_sec"] = s.ticks_per_sec;
    rep["snapshot_checks"] = static_cast<int64_t>(s.snapshot_checks);
    rep["snapshot_mismatches"] = static_cast<int64_t>(s.snapshot_mismatches);
    rep["has_check_invariants_hook"] = s.has_check_invariants_hook;
    rep["declares_custom_invariants"] = s.declares_custom_invariants;
    rep["missing_custom_invariants_hook"] = s.missing_custom_invariants_hook;
    rep["invariant_checks_executed"] = static_cast<int64_t>(s.invariant_checks_executed);
    if (s.missing_custom_invariants_hook) {
        rep["error_code"] = "MISSING_CUSTOM_INVARIANTS_HOOK";
    }
    rep["found_violation"] = s.found_violation;
    if (s.found_violation) {
        Json ce = Json::object();
        ce["violation_id"] = s.violation_id;
        ce["failing_seed"] = s.failing_seed;
        ce["failing_tick"] = static_cast<int64_t>(s.failing_tick);
        ce["original_len"] = static_cast<int64_t>(s.original_len);
        ce["minimal_len"] = static_cast<int64_t>(s.minimal_len);
        ce["shrink_ms"] = s.shrink_ms;
        ce["shrink_ticks"] = static_cast<int64_t>(s.shrink_ticks);
        if (!s.minimal_tape_sha256.empty()) ce["minimal_tape_sha256"] = s.minimal_tape_sha256;
        if (!s.minimal_tape_path.empty()) ce["minimal_tape"] = s.minimal_tape_path;
        rep["counterexample"] = ce;
    }

    Json l3 = Json::object();
    l3["total_cells"] = static_cast<int64_t>(s.l3_total_cells);
    l3["covered_cells"] = static_cast<int64_t>(s.l3_covered_cells);
    l3["required_cells"] = static_cast<int64_t>(s.l3_required_cells);
    l3["uncovered_required"] = static_cast<int64_t>(s.l3_uncovered_required);
    Json hits = Json::object();
    for (const auto& [name, cnt] : s.l3_hits) hits[name] = static_cast<int64_t>(cnt);
    l3["hits"] = hits;
    Json missing = Json::array();
    for (const auto& name : s.l3_missing_required) missing.push(name);
    l3["missing_required"] = missing;
    rep["l3_matrix"] = l3;

    if (s.golden_checked) {
        Json g = Json::object();
        g["match"] = s.golden_match;
        g["expected_ticks"] = static_cast<int64_t>(s.golden_expected_ticks);
        g["compared_ticks"] = static_cast<int64_t>(s.golden_compared_ticks);
        g["final_state_hash_64"] = hexU64(s.golden_final_state_hash);
        if (!s.golden_match) g["first_diff_tick"] = static_cast<int64_t>(s.golden_first_diff_tick);
        rep["l4_golden"] = g;
    }

    bool pass = !s.found_violation && s.snapshot_mismatches == 0 &&
                (!opts.require_l3 || s.l3_uncovered_required == 0) &&
                (!s.golden_checked || s.golden_match);
    rep["fuzz_status"] = pass ? "pass" : "reject";

    if (!opts.out_dir.empty()) {
        fs::create_directories(opts.out_dir);
        const fs::path rep_path = fs::path(opts.out_dir) / "fuzz_report.json";
        std::ofstream f(rep_path, std::ios::binary | std::ios::trunc);
        f << rep.dump(2) << "\n";
        f.flush();
        f.close();
        if (!f) throw std::runtime_error("Failed writing fuzz_report.json: " + rep_path.string());
    }
    std::cout << rep.dump() << "\n";
    return 0;
}

int opRun(const WorkerArgs& args) {
    std::string mode = args.req("--mode");
    if (mode == "live") {
        throw std::runtime_error(
            "--mode live was removed in ABI v3 (deceptive label); use --mode bot for bot_policy or --mode replay");
    }
    if (mode != "bot" && mode != "replay") {
        throw std::runtime_error("sandboxed run supports --mode bot|replay (got '" + mode + "')");
    }

    const bool explicit_ticks = args.has("--ticks");
    const bool explicit_speed = args.has("--speed");
    uint64_t seed = args.getU64("--seed", 20261227ULL);
    uint32_t ticks = static_cast<uint32_t>(args.getBoundedU64("--ticks", 180ULL, 0ULL, kMaxFuzzTicks));
    std::string out_dir = args.get("--out");
    std::string record_path = args.get("--record");
    std::string input_path = args.get("--input");
    int64_t render_tick = args.has("--render-tick") ? static_cast<int64_t>(args.getU64("--render-tick", 60)) : -1;
    std::string wav_path = args.get("--write-wav");
    std::string prewrite_path = args.get("--write-prewrite");
    AeHostSpeedV3 host_speed = parseSpeed(args.get("--speed", "1/1"));

    std::vector<uint8_t> cfg_bytes, dp_bytes;
    if (args.has("--config")) cfg_bytes = readRegularFileOnce(args.get("--config"), false).bytes;
    if (args.has("--data-pack")) dp_bytes = readRegularFileOnce(args.get("--data-pack"), false).bytes;

    GamePlugin plugin;
    loadWorkerPlugin(args, plugin);
    const AeGameV3* api = plugin.v3Api();
    const AeGameSpecV3& spec = plugin.v3Spec();

    if (mode == "bot" && !api->bot_policy) {
        throw std::runtime_error("MISSING_BOT_POLICY: plugin '" + std::string(spec.game_id) +
                                 "' does not expose bot_policy required for --mode bot");
    }

    InputTapeV3Data replay_tape;
    if (mode == "replay") {
        if (input_path.empty()) throw std::runtime_error("replay mode requires --input <tape.aei3|aei1>");
        readAnyInputTape(input_path, replay_tape);
        if (args.has("--seed") && seed != replay_tape.header.seed) {
            throw std::runtime_error(
                "SEED_MISMATCH_IN_REPLAY: explicit --seed (" + std::to_string(seed) +
                ") does not match tape header seed (" + std::to_string(replay_tape.header.seed) + ")");
        }
        seed = replay_tape.header.seed;
        if (!explicit_ticks) {
            ticks = replay_tape.header.tick_count;
        } else if (ticks > replay_tape.header.tick_count) {
            throw std::runtime_error(
                "INVALID_ARGUMENT: explicit --ticks (" + std::to_string(ticks) +
                ") exceeds tape tick_count (" + std::to_string(replay_tape.header.tick_count) + ")");
        }
        if (!explicit_speed && replay_tape.header.speed_den > 0u) {
            host_speed = ae_host_speed_v3_make(replay_tape.header.speed_num, replay_tape.header.speed_den);
        }
    }

    if (!out_dir.empty()) fs::create_directories(out_dir);

    using Clock = std::chrono::steady_clock;
    auto t0 = Clock::now();

    Sha256 state_chain, hud_chain, contact_chain, audio_chain;
    std::vector<AeInputEventV3> recorded_v3;
    std::vector<uint8_t> recorded_payload;
    std::vector<AeInputFrame> recorded_v1;
    uint32_t recorded_init_speed_num = host_speed.speed_num;
    uint32_t recorded_init_speed_den = host_speed.speed_den ? host_speed.speed_den : 1u;
    recorded_v3.reserve(ticks);

    const uint32_t tick_hz = plugin.tickHz();
    const uint32_t sample_hz = plugin.sampleHz();
    const uint32_t samples_per_tick = static_cast<uint32_t>(plugin.samplesPerTick());
    const bool collect_audio = (!wav_path.empty() || !prewrite_path.empty());
    std::vector<float> master_f32;
    if (collect_audio) master_f32.reserve(size_t(ticks) * samples_per_tick * 2);

    uint64_t total_contacts = 0;
    uint64_t total_audio_events = 0;
    uint64_t contact_sample_offset_max = 0;
    uint64_t contact_without_sound = 0;
    uint32_t hud_overlaps_total = 0;
    uint32_t hud_oob_total = 0;
    uint64_t hud_active_sample_count = 0;
    double hud_min_contrast = 21.0;
    uint64_t l3_mask_acc = 0;

    AeStepSummaryV3 last_sum{};
    AeRenderTelemetry render_tel{};
    AeRenderSourceKind render_src = AE_RENDER_SOURCE_UNOBSERVED;
    bool did_render = false;
    std::string rendered_frame_path;

    AeHudSlotV2 hud_v2[AE_ABI_HUD_SLOTS]{};
    AeHudSlot hud_insp[AE_ABI_HUD_SLOTS]{};
    AeContactEventV2 contacts[AE_ABI_MAX_CONTACTS]{};
    AeAudioEventV3 audio[AE_ABI_MAX_AUDIO_EVENTS]{};
    std::vector<AeCommandResultV3> cmd_results;

    uint64_t cfg_xxh3 = 0, dp_xxh3 = 0;
    uint64_t final_state_hash = 0;
    std::string state_chain_hex;
    std::string cmd_results_sha256;
    uint64_t accepted_cmds = 0;
    uint64_t rejected_cmds = 0;
    uint32_t ticks_advanced = 0u;
    bool is_paused_speed = (host_speed.paused_flag != 0u);

    if (mode == "replay") {
        ae::core::CanonicalTapeViewV3 tapeView{};
        tapeView.header        = replay_tape.header;
        if (explicit_speed) {
            tapeView.header.speed_num = host_speed.speed_num;
            tapeView.header.speed_den = host_speed.speed_den;
        }
        tapeView.events        = replay_tape.events.empty() ? nullptr : replay_tape.events.data();
        tapeView.event_count   = replay_tape.events.size();
        tapeView.payload_bytes = replay_tape.payload_bytes.empty() ? nullptr : replay_tape.payload_bytes.data();
        tapeView.payload_size  = replay_tape.payload_bytes.size();
        tapeView.is_legacy_v1  = replay_tape.is_legacy_v1;

        ae::core::CanonicalStepperOptionsV3 runOpts{};
        runOpts.header_opts.is_legacy_v1 = replay_tape.is_legacy_v1;
        runOpts.header_opts.tape_label   = "replay_tape";
        runOpts.has_tick_limit           = explicit_ticks;
        runOpts.tick_limit               = ticks;
        runOpts.extract_step_events      = true;
        runOpts.synth_audio              = collect_audio;
        runOpts.validate_header          = true;

        ae::core::CanonicalTapeResultV3 canonicalRes{};
        const auto rerr = ae::core::runCanonicalTapeV3(
            api, spec, tapeView,
            cfg_bytes.empty() ? nullptr : cfg_bytes.data(), cfg_bytes.size(),
            dp_bytes.empty() ? nullptr : dp_bytes.data(), dp_bytes.size(),
            runOpts, canonicalRes,
            [&](const ae::core::CanonicalStepOutputV3& step, const void* statePtr, const void*) {
                const uint32_t t = step.tick_index;
                l3_mask_acc |= step.summary.l3_event_mask;

                const uint32_t hc = static_cast<uint32_t>(std::min<size_t>(step.hud_slots.size(), AE_ABI_HUD_SLOTS));
                const uint32_t cc = static_cast<uint32_t>(step.contacts.size());
                const uint32_t ac = static_cast<uint32_t>(step.audio_events.size());
                convertHudV2ToInspectSlots(step.hud_slots.data(), hc, t, spec.render_width, spec.render_height, hud_insp);

                hud_chain.update(hud_insp, sizeof(hud_insp));
                if (cc > 0u) contact_chain.update(step.contacts.data(), cc * sizeof(AeContactEventV2));
                if (ac > 0u) audio_chain.update(step.audio_events.data(), ac * sizeof(AeAudioEventV3));
                total_contacts += cc;
                total_audio_events += ac;

                const uint64_t expected_sample = static_cast<uint64_t>(t) * samples_per_tick;
                for (uint32_t ai = 0; ai < ac; ++ai) {
                    const uint64_t st = step.audio_events[ai].sample_time;
                    const uint64_t diff = (st >= expected_sample)
                        ? (st - expected_sample)
                        : (expected_sample - st);
                    if (diff > contact_sample_offset_max) contact_sample_offset_max = diff;
                }

                HudInspectResult hr = inspectHudSlots(hud_insp, hc);
                hud_overlaps_total += hr.overlap_pairs;
                hud_oob_total += hr.out_of_safe_area;
                if (hr.active_slots > 0u) {
                    hud_active_sample_count += hr.active_slots;
                    if (hr.min_wcag_contrast < hud_min_contrast) {
                        hud_min_contrast = hr.min_wcag_contrast;
                    }
                }

                if (collect_audio && !step.audio_pcm.empty()) {
                    master_f32.insert(master_f32.end(), step.audio_pcm.begin(), step.audio_pcm.end());
                }

                if (render_tick >= 0 && static_cast<int64_t>(t) == render_tick) {
                    FrameImage img;
                    img.width = spec.render_width ? spec.render_width : 64u;
                    img.height = spec.render_height ? spec.render_height : 64u;
                    render_src = plugin.renderCpuFrameV3(statePtr, img.width, img.height,
                                                         img.rgb, &img.depth, &img.ids, &render_tel);
                    img.nan_pixels = render_tel.nan_pixels;
                    img.inf_pixels = render_tel.inf_pixels;
                    did_render = true;
                    if (render_src != AE_RENDER_SOURCE_UNOBSERVED && !out_dir.empty()) {
                        rendered_frame_path = (fs::path(out_dir) / (mode + "_frame.aeraw")).string();
                        writeAeraw(rendered_frame_path, img);
                        writePngRgb24((fs::path(out_dir) / (mode + "_frame.png")).string(),
                                      img.width, img.height, img.rgb.data());
                    }
                }
            });
        if (!rerr.ok) {
            throw std::runtime_error(rerr.formatted());
        }

        cfg_xxh3           = canonicalRes.config_hash;
        dp_xxh3            = canonicalRes.data_pack_hash;
        ticks_advanced     = static_cast<uint32_t>(canonicalRes.ticks_executed);
        last_sum           = canonicalRes.last_summary;
        final_state_hash   = canonicalRes.final_state_hash;
        host_speed         = canonicalRes.final_speed;
        is_paused_speed    = (host_speed.paused_flag != 0u);
        state_chain_hex    = canonicalRes.state_chain_sha256;
        cmd_results_sha256 = canonicalRes.command_results_sha256;
        accepted_cmds      = canonicalRes.accepted_commands;
        rejected_cmds      = canonicalRes.rejected_commands;
        if (ticks_advanced == 0u && is_paused_speed) {
            last_sum.exec_state = AE_EXEC_PAUSED;
            last_sum.speed_num  = host_speed.speed_num;
            last_sum.speed_den  = host_speed.speed_den;
        }
        recorded_init_speed_num = tapeView.header.speed_num;
        recorded_init_speed_den = tapeView.header.speed_den ? tapeView.header.speed_den : 1u;
        const bool includeBoundaryAtFinalTick =
            (canonicalRes.halted_while_paused || canonicalRes.trailing_boundary_applied);
        recorded_v3.clear();
        recorded_v1.clear();
        recorded_payload.clear();
        for (const auto& ev : replay_tape.events) {
            if (ev.tick > ticks_advanced) continue;
            if (ev.tick == ticks_advanced) {
                const bool isHostSpeed =
                    (ev.source == ae::core::kTapeSourceHostControl &&
                     ev.action == ae::core::kTapeHostActionSpeed);
                const bool isPausedCmd = ((ev.flags & ae::core::kTapeFlagWhilePaused) != 0u);
                if (!includeBoundaryAtFinalTick || (!isHostSpeed && !isPausedCmd)) {
                    continue;
                }
            }
            AeInputEventV3 outEv = ev;
            if (ev.payload_len > 0u &&
                static_cast<uint64_t>(ev.payload_offset) + ev.payload_len <= replay_tape.payload_bytes.size()) {
                outEv.payload_offset = static_cast<uint32_t>(recorded_payload.size());
                recorded_payload.insert(recorded_payload.end(),
                                        replay_tape.payload_bytes.begin() + ev.payload_offset,
                                        replay_tape.payload_bytes.begin() + ev.payload_offset + ev.payload_len);
            } else {
                outEv.payload_offset = 0u;
                outEv.payload_len    = 0u;
            }
            recorded_v3.push_back(outEv);
            AeInputFrame f1{};
            f1.tick       = static_cast<uint32_t>(outEv.tick);
            f1.move_x     = static_cast<int8_t>(std::clamp<int64_t>(outEv.v[0], -127, 127));
            f1.move_z     = static_cast<int8_t>(std::clamp<int64_t>(outEv.v[1], -127, 127));
            f1.buttons    = static_cast<uint16_t>(outEv.flags & 0xFFFFu);
            f1.cursor_x   = static_cast<int16_t>(std::clamp<int64_t>(outEv.v[2], -32768, 32767));
            f1.cursor_y   = static_cast<int16_t>(std::clamp<int64_t>(outEv.v[3], -32768, 32767));
            f1.action_arg = static_cast<uint16_t>(outEv.action & 0xFFFFu);
            recorded_v1.push_back(f1);
        }
    } else {
        AlignedStateBuffer state_buf(plugin.stateBytes(), plugin.stateAlign());
        const int create_rc = plugin.createV3(seed,
                                              cfg_bytes.empty() ? nullptr : cfg_bytes.data(),
                                              static_cast<uint32_t>(cfg_bytes.size()),
                                              dp_bytes.empty() ? nullptr : dp_bytes.data(),
                                              static_cast<uint32_t>(dp_bytes.size()),
                                              state_buf.data(), &cfg_xxh3, &dp_xxh3);
        if (create_rc != AE_V3_OK) {
            throw std::runtime_error("Plugin create_v3() failed (" + plugin.formatLastError(create_rc, state_buf.data()) + ")");
        }

        const uint32_t effective_ticks = is_paused_speed ? 0u : ticks;
        for (uint32_t t = 0; t < effective_ticks; ++t) {
            AeInputEventV3 ev{};
            if (api->bot_policy) api->bot_policy(state_buf.data(), 0u, &ev);
            ev.tick = t;
            ev.command_id = t + 1u;
            recorded_v3.push_back(ev);
            AeInputFrame f1{};
            f1.tick       = static_cast<uint32_t>(ev.tick);
            f1.move_x     = static_cast<int8_t>(std::clamp<int64_t>(ev.v[0], -127, 127));
            f1.move_z     = static_cast<int8_t>(std::clamp<int64_t>(ev.v[1], -127, 127));
            f1.buttons    = static_cast<uint16_t>(ev.flags & 0xFFFFu);
            f1.cursor_x   = static_cast<int16_t>(std::clamp<int64_t>(ev.v[2], -32768, 32767));
            f1.cursor_y   = static_cast<int16_t>(std::clamp<int64_t>(ev.v[3], -32768, 32767));
            f1.action_arg = static_cast<uint16_t>(ev.action & 0xFFFFu);
            recorded_v1.push_back(f1);

            cmd_results.resize(1u);
            uint32_t res_cnt = 1u;
            AeStepSummaryV3 st{};
            if (plugin.stepV3(state_buf.data(), &ev, 1u, nullptr, 0u,
                              &host_speed, &st, cmd_results.data(), &res_cnt) != AE_V3_OK) {
                plugin.destroyV3(state_buf.data());
                throw std::runtime_error("Plugin step_v3() returned non-zero at tick " + std::to_string(t));
            }
            last_sum = st;
            final_state_hash = st.state_hash_64;
            ++ticks_advanced;
            l3_mask_acc |= st.l3_event_mask;

            uint32_t hc = AE_ABI_HUD_SLOTS;
            uint32_t cc = AE_ABI_MAX_CONTACTS;
            uint32_t ac = AE_ABI_MAX_AUDIO_EVENTS;
            std::memset(hud_v2, 0, sizeof(hud_v2));
            if (api->extract_step_events) {
                if (api->extract_step_events(state_buf.data(), hud_v2, &hc, contacts, &cc, audio, &ac) != AE_V3_OK ||
                    hc > AE_ABI_HUD_SLOTS || cc > AE_ABI_MAX_CONTACTS || ac > AE_ABI_MAX_AUDIO_EVENTS) {
                    plugin.destroyV3(state_buf.data());
                    throw std::runtime_error("Plugin extract_step_events failed or out-of-range");
                }
            } else {
                hc = cc = ac = 0u;
            }
            convertHudV2ToInspectSlots(hud_v2, hc, t, spec.render_width, spec.render_height, hud_insp);

            state_chain.update(&st, sizeof(st));
            hud_chain.update(hud_insp, sizeof(hud_insp));
            if (cc > 0u) contact_chain.update(contacts, cc * sizeof(AeContactEventV2));
            if (ac > 0u) audio_chain.update(audio, ac * sizeof(AeAudioEventV3));
            total_contacts += cc;
            total_audio_events += ac;

            const uint64_t expected_sample = static_cast<uint64_t>(t) * samples_per_tick;
            for (uint32_t ai = 0; ai < ac; ++ai) {
                const uint64_t st = audio[ai].sample_time;
                const uint64_t diff = (st >= expected_sample)
                    ? (st - expected_sample)
                    : (expected_sample - st);
                if (diff > contact_sample_offset_max) contact_sample_offset_max = diff;
            }

            HudInspectResult hr = inspectHudSlots(hud_insp, hc);
            hud_overlaps_total += hr.overlap_pairs;
            hud_oob_total += hr.out_of_safe_area;
            if (hr.active_slots > 0u) {
                hud_active_sample_count += hr.active_slots;
                if (hr.min_wcag_contrast < hud_min_contrast) {
                    hud_min_contrast = hr.min_wcag_contrast;
                }
            }

            if (collect_audio) {
                std::vector<float> blk(size_t(samples_per_tick) * 2, 0.0f);
                if (api->synth_audio_block) {
                    if (api->synth_audio_block(state_buf.data(), expected_sample, samples_per_tick,
                                               sample_hz, blk.data()) != AE_V3_OK) {
                        plugin.destroyV3(state_buf.data());
                        throw std::runtime_error("Plugin synth_audio_block() returned non-zero");
                    }
                }
                master_f32.insert(master_f32.end(), blk.begin(), blk.end());
            }

            if (render_tick >= 0 && static_cast<int64_t>(t) == render_tick) {
                FrameImage img;
                img.width = spec.render_width ? spec.render_width : 64u;
                img.height = spec.render_height ? spec.render_height : 64u;
                render_src = plugin.renderCpuFrameV3(state_buf.data(), img.width, img.height,
                                                     img.rgb, &img.depth, &img.ids, &render_tel);
                img.nan_pixels = render_tel.nan_pixels;
                img.inf_pixels = render_tel.inf_pixels;
                did_render = true;
                if (render_src != AE_RENDER_SOURCE_UNOBSERVED && !out_dir.empty()) {
                    rendered_frame_path = (fs::path(out_dir) / (mode + "_frame.aeraw")).string();
                    writeAeraw(rendered_frame_path, img);
                    writePngRgb24((fs::path(out_dir) / (mode + "_frame.png")).string(),
                                  img.width, img.height, img.rgb.data());
                }
            }
            if (st.exec_state == AE_EXEC_FINISHED) {
                break;
            }
        }

        if (is_paused_speed) {
            last_sum.exec_state = AE_EXEC_PAUSED;
            last_sum.speed_num  = host_speed.speed_num;
            last_sum.speed_den  = host_speed.speed_den;
        }
        auto sb = state_chain.finalBytes();
        state_chain_hex = Sha256::toHex(sb.data());
        plugin.destroyV3(state_buf.data());
    }

    if (!record_path.empty()) {
        if (record_path.size() >= 5 && record_path.substr(record_path.size() - 5) == ".aei1") {
            writeInputTape(record_path, seed, tick_hz, spec.game_id, recorded_v1);
        } else {
            writeInputTapeV3(record_path, seed, tick_hz, spec.game_id,
                             cfg_xxh3, dp_xxh3,
                             recorded_init_speed_num,
                             recorded_init_speed_den,
                             ticks_advanced, recorded_v3, recorded_payload);
        }
    }
    if (!prewrite_path.empty()) writePrewriteF32(prewrite_path, sample_hz, master_f32);
    if (!wav_path.empty()) writeWavPcm24(wav_path, sample_hz, master_f32);

    double elapsed_ms = std::chrono::duration<double, std::milli>(Clock::now() - t0).count();
    auto hb = hud_chain.finalBytes();
    auto cb = contact_chain.finalBytes();
    auto ab = audio_chain.finalBytes();
    const char* out_nm = api->get_outcome_name ? api->get_outcome_name(last_sum.outcome_id) : "none";

    Json rep = Json::object();
    rep["status"] = "ok";
    rep["protocol"] = "ae-run/v3";
    rep["sandboxed"] = true;
    rep["mode"] = mode;
    rep["input_source"] = (mode == "bot") ? "bot_policy" : "recorded_tape";
    rep["visual_quality"] = "not_measured";
    rep["game_id"] = std::string(spec.game_id);
    rep["abi_version"] = static_cast<int64_t>(plugin.abiVersion());
    rep["abi_entry"] = std::string(pluginAbiKindName(plugin.abiKind()));
    rep["abi_v3_layout_hash"] = hexU64(ae_abi_v3_compute_layout_hash());
    rep["config_xxh3_64"] = hexU64(cfg_xxh3);
    rep["data_pack_xxh3_64"] = hexU64(dp_xxh3);
    rep["speed_num"] = static_cast<int64_t>(host_speed.speed_num);
    rep["speed_den"] = static_cast<int64_t>(host_speed.speed_den);
    rep["paused"] = is_paused_speed;
    const bool run_finished = (last_sum.exec_state == AE_EXEC_FINISHED);
    rep["finished"] = run_finished;
    if (run_finished) {
        rep["stopped_reason"] = "finished";
    }
    rep["seed"] = seed;
    rep["ticks_requested"] = static_cast<int64_t>(ticks);
    rep["ticks_advanced"] = static_cast<int64_t>(ticks_advanced);
    rep["ticks"] = static_cast<int64_t>(ticks_advanced);
    rep["final_tick"] = static_cast<int64_t>(ticks_advanced);
    rep["elapsed_ms"] = elapsed_ms;
    rep["exec_state"] = static_cast<int64_t>(last_sum.exec_state);
    rep["outcome_id"] = static_cast<int64_t>(last_sum.outcome_id);
    rep["outcome_name"] = std::string(out_nm ? out_nm : "");
    rep["entity_count"] = static_cast<int64_t>(last_sum.entity_count);
    rep["contacts"] = static_cast<int64_t>(total_contacts);
    rep["audio_events"] = static_cast<int64_t>(total_audio_events);
    rep["contact_sample_offset_max"] = static_cast<int64_t>(contact_sample_offset_max);
    rep["contact_without_sound"] = static_cast<int64_t>(contact_without_sound);
    rep["hud_overlap_pairs"] = static_cast<int64_t>(hud_overlaps_total);
    rep["hud_out_of_safe_area"] = static_cast<int64_t>(hud_oob_total);
    rep["hud_active_sample_count"] = static_cast<int64_t>(hud_active_sample_count);
    rep["hud_min_wcag_contrast"] = (hud_active_sample_count > 0u) ? hud_min_contrast : 0.0;
    rep["l3_event_mask"] = hexU64(l3_mask_acc);
    rep["final_state_hash_64"] = hexU64(final_state_hash);
    rep["state_chain_sha256"] = state_chain_hex;
    if (mode == "replay") {
        rep["command_results_sha256"] = cmd_results_sha256;
        rep["command_accepted"] = static_cast<int64_t>(accepted_cmds);
        rep["command_rejected"] = static_cast<int64_t>(rejected_cmds);
    }
    rep["hud_chain_sha256"] = Sha256::toHex(hb.data());
    rep["contact_chain_sha256"] = Sha256::toHex(cb.data());
    rep["audio_chain_sha256"] = Sha256::toHex(ab.data());
    if (did_render) {
        Json rt = Json::object();
        rt["tick"] = render_tick;
        rt["render_source"] = std::string(renderSourceKindName(render_src));
        rt["width"] = static_cast<int64_t>(render_tel.width);
        rt["height"] = static_cast<int64_t>(render_tel.height);
        rt["nan_pixels"] = static_cast<int64_t>(render_tel.nan_pixels);
        rt["inf_pixels"] = static_cast<int64_t>(render_tel.inf_pixels);
        rt["frame_sha256"] = Sha256::toHex(render_tel.frame_sha256);
        if (!rendered_frame_path.empty()) rt["frame_path"] = rendered_frame_path;
        rep["render"] = rt;
    }

    if (!out_dir.empty()) {
        const fs::path rep_path = fs::path(out_dir) / (mode + "_report.json");
        std::ofstream f(rep_path, std::ios::binary | std::ios::trunc);
        f << rep.dump(2) << "\n";
        f.flush();
        f.close();
        if (!f) throw std::runtime_error("Failed writing run report: " + rep_path.string());
    }
    std::cout << rep.dump() << "\n";
    return 0;
}

} // namespace

int main(int argc, char** argv) {
    try {
        if (argc >= 2 && (std::string(argv[1]) == "--version" || std::string(argv[1]) == "-v")) {
            Json v = Json::object();
            v["engine"] = "Reify";
            v["version"] = ae::kReifyVersionString;
            v["component"] = "ae_plugin_worker";
            v["git_commit"] = REIFY_GIT_COMMIT;
            v["git_commit_full"] = REIFY_GIT_COMMIT_FULL;
            v["abi_v3_version"] = static_cast<int64_t>(AE_ABI_VERSION_3);
            v["abi_v3_layout_hash"] = hexU64(ae_abi_v3_compute_layout_hash());
            std::cout << v.dump(2) << "\n";
            return 0;
        }
        WorkerArgs args = WorkerArgs::parse(argc, argv);
        std::string op = args.req("--op");
        if (op == "verify-bundle") return opVerifyBundle(args);
        if (op == "fuzz")          return opFuzz(args);
        if (op == "run")           return opRun(args);
        throw std::runtime_error("Unknown worker --op: " + op);
    } catch (const std::exception& exc) {
        Json err = Json::object();
        err["status"] = "error";
        const std::string reason = Json::sanitizeUtf8(exc.what());
        err["reason"] = reason;
        const size_t colon = reason.find(':');
        if (colon != std::string::npos && colon > 0u && colon <= 48u) {
            bool all_code = true;
            for (size_t i = 0; i < colon; ++i) {
                const char c = reason[i];
                if (!((c >= 'A' && c <= 'Z') || (c >= '0' && c <= '9') || c == '_')) {
                    all_code = false;
                    break;
                }
            }
            if (all_code) err["error_code"] = reason.substr(0, colon);
        }
        std::cout << err.dump() << "\n";
        return 2;
    }
}
