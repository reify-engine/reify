// src/verify/fuzzer.cpp — Native ABI v3 L1-L4 Coverage-Guided Fuzzer, Delta Shrinker, L3 Matrix & Self-Play.
// Drives every plugin (V3, V2->V3, Rules->V3, V1->V3) strictly through AeGameV3 with zero V2->V1 downgrade.

#include "ae/verify.hpp"
#include "ae/sha256.hpp"

#include <algorithm>
#include <chrono>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <stdexcept>
#include <unordered_set>

namespace ae {

namespace {

struct SplitMix64 {
    uint64_t s;
    explicit SplitMix64(uint64_t seed) : s(seed ? seed : 0x9E3779B97F4A7C15ULL) {}
    uint64_t next() {
        uint64_t z = (s += 0x9E3779B97F4A7C15ULL);
        z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
        z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
        return z ^ (z >> 31);
    }
    uint64_t range(uint64_t n) { return (n > 0) ? (next() % n) : 0; }
};

bool replaysSameViolationV3(const GamePlugin& plugin,
                            uint64_t seed,
                            const std::vector<uint8_t>& config_bytes,
                            const std::vector<uint8_t>& data_pack_bytes,
                            const std::vector<AeInputEventV3>& trace,
                            const std::string& target_violation,
                            uint64_t& shrink_ticks) {
    const AeGameV3* api = plugin.v3Api();
    AlignedStateBuffer buf(plugin.stateBytes(), plugin.stateAlign());
    if (plugin.createV3(seed,
                        config_bytes.empty() ? nullptr : config_bytes.data(),
                        static_cast<uint32_t>(config_bytes.size()),
                        data_pack_bytes.empty() ? nullptr : data_pack_bytes.data(),
                        static_cast<uint32_t>(data_pack_bytes.size()),
                        buf.data()) != AE_V3_OK) return false;

    const AeHostSpeedV3 spd = ae_host_speed_v3_make(1u, 1u);
    AeStepSummaryV3 prev{};
    AeStepSummaryV3 curr{};
    AeCommandResultV3 cmd_res{};
    char viol_buf[128]{};

    bool hit = false;
    for (size_t i = 0; i < trace.size(); ++i) {
        AeInputEventV3 ev = trace[i];
        ev.tick = static_cast<uint64_t>(i);
        ev.command_id = static_cast<uint32_t>(i + 1u);
        uint32_t rc_cnt = 1u;
        if (plugin.stepV3(buf.data(), &ev, 1u, nullptr, 0u, &spd, &curr, &cmd_res, &rc_cnt) != AE_V3_OK) {
            plugin.destroyV3(buf.data());
            return false;
        }
        ++shrink_ticks;
        if (api->check_invariants) {
            viol_buf[0] = '\0';
            if (api->check_invariants(buf.data(), (i == 0 ? nullptr : &prev), &curr,
                                      viol_buf, sizeof(viol_buf)) != 0) {
                if (target_violation == viol_buf) {
                    hit = true;
                    break;
                }
            }
        }
        prev = curr;
        if (curr.exec_state != AE_EXEC_RUNNING) break;
    }
    plugin.destroyV3(buf.data());
    return hit;
}

// Delta debugging (ddmin) + suffix truncation + no-op canonicalization on V3 input events
std::vector<AeInputEventV3> shrinkTraceV3(const GamePlugin& plugin,
                                          uint64_t seed,
                                          const std::vector<uint8_t>& config_bytes,
                                          const std::vector<uint8_t>& data_pack_bytes,
                                          std::vector<AeInputEventV3> trace,
                                          const std::string& target_violation,
                                          uint64_t& shrink_ticks) {
    if (trace.size() <= 1) return trace;

    size_t lo = 1, hi = trace.size();
    while (lo < hi) {
        size_t mid = lo + (hi - lo) / 2;
        std::vector<AeInputEventV3> cand(trace.begin(), trace.begin() + static_cast<ptrdiff_t>(mid));
        if (replaysSameViolationV3(plugin, seed, config_bytes, data_pack_bytes, cand, target_violation, shrink_ticks)) {
            hi = mid;
        } else {
            lo = mid + 1;
        }
    }
    trace.resize(lo);

    size_t n = 2;
    while (trace.size() >= 2 && n > 0) {
        bool reduced = false;
        size_t chunk = (trace.size() + n - 1) / n;
        if (chunk == 0) break;
        for (size_t i = 0; i < trace.size(); i += chunk) {
            size_t end = std::min(trace.size(), i + chunk);
            if (end - i >= trace.size()) continue;
            std::vector<AeInputEventV3> cand;
            cand.reserve(trace.size() - (end - i));
            cand.insert(cand.end(), trace.begin(), trace.begin() + static_cast<ptrdiff_t>(i));
            cand.insert(cand.end(), trace.begin() + static_cast<ptrdiff_t>(end), trace.end());
            if (!cand.empty() && replaysSameViolationV3(plugin, seed, config_bytes, data_pack_bytes, cand, target_violation, shrink_ticks)) {
                trace = std::move(cand);
                n = std::max<size_t>(2, n - 1);
                reduced = true;
                break;
            }
        }
        if (!reduced) {
            if (n >= trace.size()) break;
            n = std::min(trace.size(), n * 2);
        }
    }

    AeInputEventV3 noop{};
    for (size_t i = 0; i < trace.size(); ++i) {
        AeInputEventV3 saved = trace[i];
        if (saved.action == 0 && saved.flags == 0 &&
            saved.v[0] == 0 && saved.v[1] == 0 && saved.v[2] == 0 && saved.v[3] == 0) {
            continue;
        }
        trace[i] = noop;
        if (!replaysSameViolationV3(plugin, seed, config_bytes, data_pack_bytes, trace, target_violation, shrink_ticks)) {
            trace[i] = saved;
        }
    }

    for (size_t i = 0; i < trace.size(); ++i) {
        trace[i].tick = static_cast<uint64_t>(i);
        trace[i].command_id = static_cast<uint32_t>(i + 1u);
    }
    return trace;
}

} // namespace

FuzzSummary runFuzzer(const GamePlugin& plugin, const FuzzOptions& opts) {
    using Clock = std::chrono::steady_clock;
    auto t0 = Clock::now();

    if (!plugin.loaded()) throw std::runtime_error("runFuzzer: plugin not loaded");
    const AeGameV3* api = plugin.v3Api();
    const AeGameSpecV3& spec = plugin.v3Spec();

    FuzzSummary res{};
    res.l3_total_cells = api->l3_cell_count;
    res.has_check_invariants_hook      = (api->check_invariants != nullptr);
    res.declares_custom_invariants     = ((spec.capability_flags & AE_CAP_BIT_CUSTOM_INVARIANTS) != 0u);
    res.missing_custom_invariants_hook = (res.declares_custom_invariants && !res.has_check_invariants_hook);
    const uint64_t required_mask = api->get_l3_required_mask ? api->get_l3_required_mask() : 0ULL;
    std::vector<uint64_t> l3_counts(res.l3_total_cells, 0);

    for (uint32_t c = 0; c < res.l3_total_cells; ++c) {
        if ((required_mask >> c) & 1ULL) ++res.l3_required_cells;
    }

    if (res.missing_custom_invariants_hook) {
        res.found_violation = true;
        res.violation_id    = "MISSING_CUSTOM_INVARIANTS_HOOK";
        res.failing_seed    = opts.seed;
        res.failing_tick    = 0u;
    }

    SplitMix64 frng(opts.seed);
    AlignedStateBuffer buf(plugin.stateBytes(), plugin.stateAlign());
    std::vector<uint8_t> snap_buf(plugin.stateBytes() + 4096u, 0);
    AlignedStateBuffer clone_buf(plugin.stateBytes(), plugin.stateAlign());

    struct CorpusEntry {
        uint64_t seed;
        std::vector<AeInputEventV3> trace;
    };
    std::vector<CorpusEntry> corpus;
    std::unordered_set<uint64_t> seen_edges;

    const AeHostSpeedV3 spd = ae_host_speed_v3_make(1u, 1u);
    if (opts.target_ticks > 0u && opts.max_ticks_per_run == 0u) {
        throw std::invalid_argument("runFuzzer: max_ticks_per_run must be > 0");
    }
    const uint32_t max_ticks_run = opts.max_ticks_per_run;
    char viol_buf[128]{};

    while (res.ticks_executed < opts.target_ticks && !res.found_violation) {
        ++res.runs_executed;
        const uint64_t remaining_ticks = opts.target_ticks - res.ticks_executed;
        const uint32_t run_tick_limit = static_cast<uint32_t>(
            std::min<uint64_t>(static_cast<uint64_t>(max_ticks_run), remaining_ticks));
        const bool splice = (!corpus.empty() && (res.runs_executed % 3 == 0));
        uint64_t run_seed = opts.seed + static_cast<uint64_t>(res.runs_executed) * 10007ULL;
        std::vector<AeInputEventV3> prefix;
        if (splice) {
            const auto& parent = corpus[static_cast<size_t>(frng.range(corpus.size()))];
            run_seed = (frng.range(3) == 0) ? run_seed : parent.seed;
            if (!parent.trace.empty()) {
                size_t cut = static_cast<size_t>(frng.range(parent.trace.size()));
                prefix.assign(parent.trace.begin(), parent.trace.begin() + static_cast<ptrdiff_t>(cut));
            }
        }

        buf.zero();
        uint64_t cfg_h = 0, dp_h = 0;
        const int create_rc = plugin.createV3(
            run_seed,
            opts.config_bytes.empty() ? nullptr : opts.config_bytes.data(),
            static_cast<uint32_t>(opts.config_bytes.size()),
            opts.data_pack_bytes.empty() ? nullptr : opts.data_pack_bytes.data(),
            static_cast<uint32_t>(opts.data_pack_bytes.size()),
            buf.data(), &cfg_h, &dp_h);
        if (create_rc != AE_V3_OK) {
            throw std::runtime_error("Plugin create_v3() failed during fuzzing (" +
                                     plugin.formatLastError(create_rc, buf.data()) + ")");
        }

        std::vector<AeInputEventV3> trace;
        trace.reserve(run_tick_limit);
        const uint32_t style = static_cast<uint32_t>(res.runs_executed % 5);

        AeStepSummaryV3 prev{};
        AeStepSummaryV3 curr{};
        AeCommandResultV3 cmd_res{};
        bool gained_coverage = false;

        for (uint32_t tick = 0; tick < run_tick_limit; ++tick) {
            AeInputEventV3 ev{};
            if (tick < prefix.size()) {
                ev = prefix[tick];
            } else if (style == 4 && api->bot_policy) {
                api->bot_policy(buf.data(), 0u, &ev);
            } else if (api->generate_fuzz_event) {
                api->generate_fuzz_event(buf.data(), frng.next(), style, &ev);
            } else {
                const uint64_t rv = frng.next();
                ev.v[0]  = static_cast<int64_t>((rv % 3ULL) - 1);
                ev.flags = static_cast<uint32_t>((rv >> 8) & 0x3Fu);
            }
            ev.tick = tick;
            ev.command_id = tick + 1u;
            trace.push_back(ev);

            bool do_snap = (opts.snapshot_interval > 0 && tick > 0 &&
                            (tick % opts.snapshot_interval == 0) && (res.runs_executed % 17 == 1));
            uint32_t snap_bytes = 0u;
            if (do_snap) {
                if (plugin.saveStateV3(buf.data(), snap_buf.data(),
                                       static_cast<uint32_t>(snap_buf.size()), &snap_bytes) != AE_V3_OK ||
                    snap_bytes == 0u || snap_bytes > snap_buf.size()) {
                    ++res.snapshot_mismatches;
                    do_snap = false;
                }
            }

            uint32_t rc_cnt = 1u;
            if (plugin.stepV3(buf.data(), &ev, 1u, nullptr, 0u, &spd, &curr, &cmd_res, &rc_cnt) != AE_V3_OK) {
                plugin.destroyV3(buf.data());
                throw std::runtime_error("Plugin step_v3() returned non-zero during fuzzing");
            }
            ++res.ticks_executed;

            if (do_snap) {
                ++res.snapshot_checks;
                clone_buf.zero();
                bool clone_ok = (plugin.createV3(
                    run_seed,
                    opts.config_bytes.empty() ? nullptr : opts.config_bytes.data(),
                    static_cast<uint32_t>(opts.config_bytes.size()),
                    opts.data_pack_bytes.empty() ? nullptr : opts.data_pack_bytes.data(),
                    static_cast<uint32_t>(opts.data_pack_bytes.size()),
                    clone_buf.data()) == AE_V3_OK);
                if (!clone_ok) {
                    ++res.snapshot_mismatches;
                } else {
                    bool load_ok = (plugin.loadOrMigrateV3Atomic(
                        clone_buf.data(), plugin.stateSchemaVersion(), snap_buf.data(), snap_bytes) == AE_V3_OK);
                    if (!load_ok) {
                        ++res.snapshot_mismatches;
                    } else {
                        AeStepSummaryV3 clone_sum{};
                        AeCommandResultV3 clone_cmd{};
                        uint32_t clone_rc_cnt = 1u;
                        int rc2 = plugin.stepV3(clone_buf.data(), &ev, 1u, nullptr, 0u, &spd,
                                                &clone_sum, &clone_cmd, &clone_rc_cnt);
                        if (rc2 != AE_V3_OK ||
                            std::memcmp(&curr, &clone_sum, sizeof(AeStepSummaryV3)) != 0 ||
                            clone_rc_cnt != rc_cnt) {
                            ++res.snapshot_mismatches;
                        }
                    }
                    plugin.destroyV3(clone_buf.data());
                }
            }

            uint64_t mask = curr.l3_event_mask;
            for (uint32_t c = 0; c < res.l3_total_cells && mask != 0; ++c) {
                if ((mask >> c) & 1ULL) {
                    if (l3_counts[c] == 0) gained_coverage = true;
                    ++l3_counts[c];
                }
            }

            const uint64_t edge = (curr.state_hash_64 & 0xFFFFULL) ^
                                  (curr.l3_event_mask << 16) ^
                                  (static_cast<uint64_t>(curr.exec_state) << 56) ^
                                  (static_cast<uint64_t>(curr.outcome_id) << 48);
            if (seen_edges.insert(edge).second) gained_coverage = true;

            if (api->check_invariants) {
                ++res.invariant_checks_executed;
                viol_buf[0] = '\0';
                if (api->check_invariants(buf.data(), (tick == 0 ? nullptr : &prev), &curr,
                                          viol_buf, sizeof(viol_buf)) != 0) {
                    res.found_violation = true;
                    res.violation_id = (viol_buf[0] != '\0') ? std::string(viol_buf) : "INVARIANT_VIOLATION";
                    res.failing_seed = run_seed;
                    res.failing_tick = tick;
                    res.original_len = static_cast<uint32_t>(trace.size());
                    if (opts.enable_shrink) {
                        auto ts0 = Clock::now();
                        res.minimal_events = shrinkTraceV3(plugin, run_seed,
                                                           opts.config_bytes, opts.data_pack_bytes,
                                                           trace, res.violation_id, res.shrink_ticks);
                        auto ts1 = Clock::now();
                        res.shrink_ms = std::chrono::duration<double, std::milli>(ts1 - ts0).count();
                        res.minimal_len = static_cast<uint32_t>(res.minimal_events.size());
                    } else {
                        res.minimal_events = trace;
                        res.minimal_len = res.original_len;
                    }
                    const std::vector<uint8_t> tape_raw = serializeInputTapeV3(
                        run_seed, plugin.tickHz(), spec.game_id, cfg_h, dp_h, 1u, 1u,
                        static_cast<uint32_t>(res.minimal_events.size()),
                        res.minimal_events, {});
                    res.minimal_tape_sha256 = Sha256::hex(tape_raw.data(), tape_raw.size());
                    if (!opts.out_dir.empty()) {
                        std::filesystem::create_directories(opts.out_dir);
                        res.minimal_tape_path = opts.out_dir + "/minimal_counterexample.aei3";
                        std::ofstream tf(res.minimal_tape_path, std::ios::binary | std::ios::trunc);
                        if (!tf) throw std::runtime_error("Cannot open minimal tape for write: " + res.minimal_tape_path);
                        tf.write(reinterpret_cast<const char*>(tape_raw.data()),
                                 static_cast<std::streamsize>(tape_raw.size()));
                        tf.flush();
                        tf.close();
                        if (!tf) throw std::runtime_error("Failed writing minimal tape: " + res.minimal_tape_path);
                    }
                    break;
                }
            }

            prev = curr;
            if (curr.exec_state != AE_EXEC_RUNNING) break;
        }

        if (gained_coverage && !res.found_violation && corpus.size() < 64) {
            corpus.push_back(CorpusEntry{run_seed, std::move(trace)});
        }
        plugin.destroyV3(buf.data());
    }

    if (!opts.golden_path.empty()) {
        res.golden_checked = true;
        Json g = Json::parseFile(opts.golden_path);
        const uint64_t gseed = g.at("seed").asU64();
        const auto& ghashes = g.at("state_hashes").asArray();
        InputTapeV3Data gtape;
        readAnyInputTape(g.at("tape_path").asString(), gtape);

        ae::core::CanonicalTapeViewV3 gview{};
        gview.header        = gtape.header;
        gview.events        = gtape.events.empty() ? nullptr : gtape.events.data();
        gview.event_count   = gtape.events.size();
        gview.payload_bytes = gtape.payload_bytes.empty() ? nullptr : gtape.payload_bytes.data();
        gview.payload_size  = gtape.payload_bytes.size();
        gview.is_legacy_v1  = gtape.is_legacy_v1;

        ae::core::CanonicalStepperOptionsV3 gopts{};
        gopts.header_opts.is_legacy_v1 = gtape.is_legacy_v1;
        gopts.header_opts.tape_label   = "golden_tape";
        gopts.has_seed_override        = true;
        gopts.seed_override            = gseed;
        gopts.extract_step_events      = false;
        gopts.synth_audio              = false;
        gopts.validate_header          = true;

        ae::core::CanonicalTapeStepperV3 gstepper;
        const auto ierr = gstepper.init(
            api, spec, gview,
            opts.config_bytes.empty() ? nullptr : opts.config_bytes.data(), opts.config_bytes.size(),
            opts.data_pack_bytes.empty() ? nullptr : opts.data_pack_bytes.data(), opts.data_pack_bytes.size(),
            gopts);
        if (!ierr.ok) {
            throw std::runtime_error(ierr.formatted());
        }

        const uint32_t plannedTicks = gstepper.plannedTicks();
        res.golden_expected_ticks   = plannedTicks;
        res.golden_compared_ticks   = 0u;
        res.golden_match            = true;
        bool recordedFirstDiff      = false;

        // Canonical tick-by-tick comparison across ALL ticks [0 .. N-1] (never drops empty ticks or splits multi-event ticks)
        for (uint32_t t = 0; t < plannedTicks; ++t) {
            ae::core::CanonicalStepOutputV3 step{};
            const auto serr = gstepper.stepNextTick(step);
            if (!serr.ok) {
                throw std::runtime_error(serr.formatted());
            }
            if (!step.advanced) {
                break;
            }
            if (static_cast<size_t>(t) < ghashes.size()) {
                ++res.golden_compared_ticks;
                const std::string h = Sha256::hex(&step.summary, sizeof(step.summary));
                if (h != ghashes[static_cast<size_t>(t)].asString()) {
                    res.golden_match = false;
                    if (!recordedFirstDiff) {
                        res.golden_first_diff_tick = t;
                        recordedFirstDiff = true;
                    }
                }
            }
        }

        const auto terr = gstepper.applyTrailingBoundary(nullptr);
        if (!terr.ok) {
            throw std::runtime_error(terr.formatted());
        }

        const ae::core::CanonicalTapeResultV3 gres = gstepper.finishResult();
        const uint32_t actualTicks = static_cast<uint32_t>(gres.ticks_executed);
        res.golden_expected_ticks =
            (gstepper.haltedWhilePaused() || gstepper.haltedFinished()) ? actualTicks : plannedTicks;
        res.golden_final_state_hash   = gres.final_state_hash;
        res.golden_state_chain_sha256 = gres.state_chain_sha256;

        if (ghashes.size() != static_cast<size_t>(res.golden_expected_ticks) ||
            res.golden_compared_ticks != res.golden_expected_ticks) {
            res.golden_match = false;
            if (!recordedFirstDiff) {
                res.golden_first_diff_tick = static_cast<uint32_t>(
                    std::min<size_t>(ghashes.size(), static_cast<size_t>(res.golden_expected_ticks)));
                recordedFirstDiff = true;
            }
        }
        if (g.has("final_state_hash_64") && g.at("final_state_hash_64").isString()) {
            if (hexU64(gres.final_state_hash) != g.at("final_state_hash_64").asString()) {
                res.golden_match = false;
                if (!recordedFirstDiff) {
                    res.golden_first_diff_tick = res.golden_expected_ticks;
                    recordedFirstDiff = true;
                }
            }
        }
        if (g.has("state_chain_sha256") && g.at("state_chain_sha256").isString()) {
            if (gres.state_chain_sha256 != g.at("state_chain_sha256").asString()) {
                res.golden_match = false;
                if (!recordedFirstDiff) {
                    res.golden_first_diff_tick = res.golden_expected_ticks;
                    recordedFirstDiff = true;
                }
            }
        }
    }

    for (uint32_t c = 0; c < res.l3_total_cells; ++c) {
        const char* cname = api->get_l3_cell_name ? api->get_l3_cell_name(c) : nullptr;
        std::string name = (cname && cname[0] != '\0') ? std::string(cname) : ("cell_" + std::to_string(c));
        res.l3_hits.emplace_back(name, l3_counts[c]);
        if (l3_counts[c] > 0) ++res.l3_covered_cells;
        if (((required_mask >> c) & 1ULL) && l3_counts[c] == 0) {
            ++res.l3_uncovered_required;
            res.l3_missing_required.push_back(name);
        }
    }

    auto t1 = Clock::now();
    res.elapsed_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
    res.ticks_per_sec = (res.elapsed_ms > 0.0) ? (static_cast<double>(res.ticks_executed) * 1000.0 / res.elapsed_ms) : 0.0;
    return res;
}

SelfPlaySummary runSelfPlay(const GamePlugin& plugin, uint64_t base_seed, uint32_t num_games, uint32_t max_ticks_per_game,
                            const std::vector<uint8_t>& config_bytes,
                            const std::vector<uint8_t>& data_pack_bytes) {
    using Clock = std::chrono::steady_clock;
    auto t0 = Clock::now();

    if (!plugin.loaded()) throw std::runtime_error("runSelfPlay: plugin not loaded");
    const AeGameV3* api = plugin.v3Api();
    const AeGameSpecV3& spec = plugin.v3Spec();
    if (num_games > 0u && !api->bot_policy) {
        throw std::runtime_error(
            "MISSING_BOT_POLICY: selfplay requires a plugin with a non-null bot_policy hook");
    }
    const bool track_versus_legacy =
        (plugin.abiKind() != PluginAbiKind::V3) ||
        ((spec.capability_flags & AE_CAP_BIT_VERSUS_BALANCE) != 0u);

    SelfPlaySummary res{};
    res.games = num_games;

    AlignedStateBuffer buf(plugin.stateBytes(), plugin.stateAlign());
    std::vector<uint32_t> durations;
    durations.reserve(num_games);
    const AeHostSpeedV3 spd = ae_host_speed_v3_make(1u, 1u);

    for (uint32_t g = 0; g < num_games; ++g) {
        const uint64_t seed = base_seed + g;
        buf.zero();
        const int sp_rc = plugin.createV3(
            seed,
            config_bytes.empty() ? nullptr : config_bytes.data(),
            static_cast<uint32_t>(config_bytes.size()),
            data_pack_bytes.empty() ? nullptr : data_pack_bytes.data(),
            static_cast<uint32_t>(data_pack_bytes.size()),
            buf.data());
        if (sp_rc != AE_V3_OK) {
            throw std::runtime_error("Plugin create_v3() failed during selfplay (" +
                                     plugin.formatLastError(sp_rc, buf.data()) + ")");
        }

        uint32_t final_tick = max_ticks_per_game;
        uint32_t exec_state = AE_EXEC_RUNNING;
        uint32_t outcome_id = 0u;

        for (uint32_t tick = 0; tick < max_ticks_per_game; ++tick) {
            AeInputEventV3 ev{};
            if (api->bot_policy) {
                api->bot_policy(buf.data(), 0u, &ev);
            }
            ev.tick = tick;
            ev.command_id = tick + 1u;

            AeStepSummaryV3 st{};
            AeCommandResultV3 cr{};
            uint32_t rcc = 1u;
            if (plugin.stepV3(buf.data(), &ev, 1u, nullptr, 0u, &spd, &st, &cr, &rcc) != AE_V3_OK) {
                plugin.destroyV3(buf.data());
                throw std::runtime_error("Plugin step_v3() failed during selfplay");
            }
            exec_state = st.exec_state;
            outcome_id = st.outcome_id;
            if (exec_state != AE_EXEC_RUNNING) {
                final_tick = tick + 1u;
                break;
            }
        }
        plugin.destroyV3(buf.data());
        durations.push_back(final_tick);
        if (final_tick > res.max_ticks) res.max_ticks = final_tick;

        // Always separate execution state from game-defined outcome_id
        if (exec_state == AE_EXEC_FINISHED) {
            ++res.exec_finished;
            ++res.outcome_counts[outcome_id];
            if (res.outcome_names.count(outcome_id) == 0u) {
                const char* nm = api->get_outcome_name ? api->get_outcome_name(outcome_id) : nullptr;
                res.outcome_names[outcome_id] = (nm && nm[0] != '\0') ? std::string(nm) : ("outcome_" + std::to_string(outcome_id));
            }
            if (track_versus_legacy) {
                if (outcome_id == 1u) ++res.p0_wins;
                else if (outcome_id == 2u) ++res.p1_wins;
                else if (outcome_id == 3u) ++res.draws;
            }
        } else if (exec_state == AE_EXEC_PAUSED) {
            ++res.exec_paused;
            ++res.unfinished;
            if (!res.has_first_unfinished_seed) {
                res.has_first_unfinished_seed = true;
                res.first_unfinished_seed = seed;
            }
        } else if (exec_state == AE_EXEC_ERROR) {
            ++res.exec_error;
            ++res.deadlocks;
            ++res.unfinished;
            if (!res.has_first_unfinished_seed) {
                res.has_first_unfinished_seed = true;
                res.first_unfinished_seed = seed;
            }
        } else {
            ++res.unfinished;
            if (!res.has_first_unfinished_seed) {
                res.has_first_unfinished_seed = true;
                res.first_unfinished_seed = seed;
            }
        }
    }

    if (!durations.empty()) {
        std::sort(durations.begin(), durations.end());
        res.median_ticks = durations[durations.size() / 2];
    }
    res.p0_win_rate = (track_versus_legacy && num_games > 0)
        ? (static_cast<double>(res.p0_wins) / static_cast<double>(num_games))
        : 0.0;
    auto t1 = Clock::now();
    res.elapsed_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
    return res;
}

} // namespace ae
