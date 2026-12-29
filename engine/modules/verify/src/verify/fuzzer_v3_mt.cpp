// src/verify/fuzzer_v3_mt.cpp — Real ABI v3 Parallel Branching Worlds (1T/8T/32T),
// Wave-Synchronized Deterministic Multi-Threaded Fuzzer, and `ddmin` Minimal Counterexample Shrinker.

#include "ae/fuzzer_v3_mt.hpp"
#include "ae/core/hash.hpp"
#include "ae/core/prng.hpp"
#include "ae/core/thread_pool.hpp"
#include "ae/sha256.hpp"

#if defined(AE_VERIFY_HAS_SIM)
#include "ae/sim/v3_branch_pool.hpp"
#endif

#include <algorithm>
#include <array>
#include <chrono>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <stdexcept>
#include <unordered_set>

namespace ae {

namespace {

inline uint64_t deriveSeed(uint64_t master_seed, uint64_t index) noexcept {
#if defined(AE_VERIFY_HAS_SIM)
    return ae::sim::derive_branch_seed(master_seed, index);
#else
    const uint64_t mixed = master_seed ^ ((index + 1ULL) * 0x9E3779B97F4A7C15ULL);
    ae::core::SplitMix64 sm(mixed == 0ULL ? 0x243F6A8885A308D3ULL : mixed);
    const uint64_t out = sm.next_u64();
    return out == 0ULL ? 1ULL : out;
#endif
}

inline uint64_t foldOrderedXxh3(const std::vector<uint64_t>& hashes, uint64_t seed) noexcept {
#if defined(AE_VERIFY_HAS_SIM)
    return ae::sim::fold_ordered_xxh3(hashes.empty() ? nullptr : hashes.data(), hashes.size(), seed);
#else
    if (hashes.empty()) return ae::core::xxh3_64(&seed, sizeof(seed), seed);
    std::vector<uint8_t> le(hashes.size() * 8u, 0u);
    for (size_t i = 0; i < hashes.size(); ++i) {
        for (int b = 0; b < 8; ++b) {
            le[i * 8u + static_cast<size_t>(b)] = static_cast<uint8_t>((hashes[i] >> (b * 8)) & 0xFFu);
        }
    }
    return ae::core::xxh3_64(le.data(), le.size(), seed);
#endif
}

template <typename WorkerFactory, typename ItemFn>
void runParallelItems(uint32_t threads, size_t count, WorkerFactory&& make_worker, ItemFn&& item_fn) {
    if (count == 0u) return;
    uint32_t eff = std::max<uint32_t>(1u, std::min<uint32_t>(threads, ae::core::kThreadPoolMaxWorkers));
    if (static_cast<size_t>(eff) > count) eff = static_cast<uint32_t>(count);
    if (eff <= 1u) {
        auto st = make_worker(0u);
        for (size_t i = 0; i < count; ++i) item_fn(st, i);
        return;
    }
    auto& pool = ae::core::shared_deterministic_pool(eff);
    pool.parallel_for_workers(
        count,
        eff,
        [&](uint32_t w, const std::function<bool(size_t&)>& next_item) {
            auto st = make_worker(w);
            size_t idx = 0u;
            while (next_item(idx)) {
                item_fn(st, idx);
            }
        });
}

bool checkStepViolation(const AeGameV3* api,
                        const void* state_buf,
                        const AeStepSummaryV3* prev_or_null,
                        const AeStepSummaryV3& curr,
                        int step_rc,
                        std::string& out_viol) {
    if (step_rc != AE_V3_OK) {
        out_viol = "STEP_ERROR_" + std::to_string(step_rc);
        return true;
    }
    if (api->check_invariants) {
        char vbuf[128]{};
        if (api->check_invariants(state_buf, prev_or_null, &curr, vbuf, sizeof(vbuf)) != 0) {
            out_viol = (vbuf[0] != '\0') ? std::string(vbuf) : "INVARIANT_VIOLATION";
            return true;
        }
    }
    if (curr.exec_state == AE_EXEC_ERROR) {
        const char* err = (api->get_last_error) ? api->get_last_error(state_buf) : nullptr;
        out_viol = (err && err[0] != '\0') ? ("EXEC_ERROR:" + std::string(err)) : "EXEC_ERROR";
        return true;
    }
    return false;
}

bool isNoopEvent(const AeInputEventV3& ev) {
    return ev.action == 0u && ev.flags == 0u &&
           ev.v[0] == 0 && ev.v[1] == 0 && ev.v[2] == 0 && ev.v[3] == 0 &&
           ev.payload_len == 0u;
}

void writeLeU64(std::vector<uint8_t>& out, uint64_t v) {
    for (int b = 0; b < 8; ++b) {
        out.push_back(static_cast<uint8_t>((v >> (b * 8)) & 0xFFu));
    }
}

void writeLeU32(std::vector<uint8_t>& out, uint32_t v) {
    for (int b = 0; b < 4; ++b) {
        out.push_back(static_cast<uint8_t>((v >> (b * 8)) & 0xFFu));
    }
}

} // namespace

bool verifyMinimalEventsReplayV3(const GamePlugin& plugin,
                                 uint64_t seed,
                                 const std::vector<uint8_t>& config_bytes,
                                 const std::vector<uint8_t>& data_pack_bytes,
                                 const std::vector<AeInputEventV3>& events,
                                 const std::string& expected_violation,
                                 uint32_t* out_reproduced_tick) {
    if (!plugin.loaded()) return false;
    const AeGameV3* api = plugin.v3Api();
    AlignedStateBuffer buf(plugin.stateBytes(), plugin.stateAlign());
    if (plugin.createV3(seed,
                        config_bytes.empty() ? nullptr : config_bytes.data(),
                        static_cast<uint32_t>(config_bytes.size()),
                        data_pack_bytes.empty() ? nullptr : data_pack_bytes.data(),
                        static_cast<uint32_t>(data_pack_bytes.size()),
                        buf.data()) != AE_V3_OK) {
        return false;
    }

    const AeHostSpeedV3 spd = ae_host_speed_v3_make(1u, 1u);
    AeStepSummaryV3 prev{}, curr{};
    AeCommandResultV3 cr{};
    bool hit = false;

    for (size_t i = 0; i < events.size(); ++i) {
        AeInputEventV3 ev = events[i];
        ev.tick = static_cast<uint64_t>(i);
        ev.command_id = static_cast<uint32_t>(i + 1u);
        uint32_t rcc = 1u;
        const int rc = plugin.stepV3(buf.data(), &ev, 1u, nullptr, 0u, &spd, &curr, &cr, &rcc);
        std::string viol;
        if (checkStepViolation(api, buf.data(), (i == 0u ? nullptr : &prev), curr, rc, viol)) {
            if (expected_violation.empty() || viol == expected_violation) {
                hit = true;
                if (out_reproduced_tick) *out_reproduced_tick = static_cast<uint32_t>(i);
                break;
            }
        }
        prev = curr;
        if (curr.exec_state != AE_EXEC_RUNNING) break;
    }

    plugin.destroyV3(buf.data());
    return hit;
}

bool verifyMinimalTapeReplayV3(const GamePlugin& plugin,
                               const std::string& tape_path,
                               const std::vector<uint8_t>& config_bytes,
                               const std::vector<uint8_t>& data_pack_bytes,
                               const std::string& expected_violation,
                               uint32_t* out_reproduced_tick) {
    InputTapeV3Data td;
    readInputTapeV3(tape_path, td);
    return verifyMinimalEventsReplayV3(plugin, td.header.seed, config_bytes, data_pack_bytes,
                                       td.events, expected_violation, out_reproduced_tick);
}

std::vector<AeInputEventV3> shrinkTraceDdminV3(const GamePlugin& plugin,
                                               uint64_t seed,
                                               const std::vector<uint8_t>& config_bytes,
                                               const std::vector<uint8_t>& data_pack_bytes,
                                               std::vector<AeInputEventV3> trace,
                                               const std::string& target_violation,
                                               uint64_t& out_shrink_ticks) {
    auto testCand = [&](const std::vector<AeInputEventV3>& cand) -> bool {
        if (cand.empty()) return false;
        out_shrink_ticks += static_cast<uint64_t>(cand.size());
        return verifyMinimalEventsReplayV3(plugin, seed, config_bytes, data_pack_bytes,
                                           cand, target_violation, nullptr);
    };

    if (trace.size() <= 1u) return trace;

    // Phase 1: Binary prefix truncation (minimal failing prefix)
    size_t lo = 1u, hi = trace.size();
    while (lo < hi) {
        const size_t mid = lo + (hi - lo) / 2u;
        std::vector<AeInputEventV3> cand(trace.begin(), trace.begin() + static_cast<ptrdiff_t>(mid));
        if (testCand(cand)) {
            hi = mid;
        } else {
            lo = mid + 1u;
        }
    }
    trace.resize(lo);

    // Phase 2: Zeller-Hildebrandt ddmin (subsets + complements)
    size_t n = 2u;
    while (trace.size() >= 2u && n > 0u) {
        bool reduced = false;
        const size_t sz = trace.size();
        const size_t chunk = (sz + n - 1u) / n;
        if (chunk == 0u) break;

        // 2a: Try single chunks (subset reduction)
        for (size_t i = 0; i < sz; i += chunk) {
            const size_t end = std::min(sz, i + chunk);
            if (end - i >= sz) continue;
            std::vector<AeInputEventV3> sub(trace.begin() + static_cast<ptrdiff_t>(i),
                                            trace.begin() + static_cast<ptrdiff_t>(end));
            if (testCand(sub)) {
                trace = std::move(sub);
                n = 2u;
                reduced = true;
                break;
            }
        }
        if (reduced) continue;

        // 2b: Try complements (remove chunk i)
        for (size_t i = 0; i < sz; i += chunk) {
            const size_t end = std::min(sz, i + chunk);
            if (end - i >= sz) continue;
            std::vector<AeInputEventV3> comp;
            comp.reserve(sz - (end - i));
            comp.insert(comp.end(), trace.begin(), trace.begin() + static_cast<ptrdiff_t>(i));
            comp.insert(comp.end(), trace.begin() + static_cast<ptrdiff_t>(end), trace.end());
            if (testCand(comp)) {
                trace = std::move(comp);
                n = std::max<size_t>(2u, n - 1u);
                reduced = true;
                break;
            }
        }
        if (!reduced) {
            if (n >= trace.size()) break;
            n = std::min(trace.size(), n * 2u);
        }
    }

    // Phase 3: Per-event no-op canonicalization (strip irrelevant inputs on remaining ticks)
    AeInputEventV3 noop{};
    for (size_t i = 0; i < trace.size(); ++i) {
        if (isNoopEvent(trace[i])) continue;
        const AeInputEventV3 saved = trace[i];
        trace[i] = noop;
        if (!testCand(trace)) {
            trace[i] = saved;
        }
    }

    // Canonicalize tick & command_id indices
    for (size_t i = 0; i < trace.size(); ++i) {
        trace[i].tick       = static_cast<uint64_t>(i);
        trace[i].command_id = static_cast<uint32_t>(i + 1u);
    }
    return trace;
}

BranchWorldsV3Summary runBranchWorldsV3Parallel(const GamePlugin& plugin, const BranchWorldsV3Options& opts) {
    using Clock = std::chrono::steady_clock;
    const auto t0 = Clock::now();

    if (!plugin.loaded()) throw std::runtime_error("runBranchWorldsV3Parallel: plugin not loaded");
    const AeGameV3* api = plugin.v3Api();
    const uint32_t l3_cells = std::min<uint32_t>(api->l3_cell_count, 64u);

    BranchWorldsV3Summary res{};
    res.num_threads  = std::max<uint32_t>(1u, opts.num_threads);
    res.trunk_ticks  = opts.trunk_ticks;
    res.num_branches = opts.num_branches;
    res.branch_ticks = opts.branch_ticks;
    res.l3_total_cells = l3_cells;

    // 1. Step common trunk once & capture verified V3 snapshot
    AlignedStateBuffer trunk_buf(plugin.stateBytes(), plugin.stateAlign());
    if (plugin.createV3(opts.seed,
                        opts.config_bytes.empty() ? nullptr : opts.config_bytes.data(),
                        static_cast<uint32_t>(opts.config_bytes.size()),
                        opts.data_pack_bytes.empty() ? nullptr : opts.data_pack_bytes.data(),
                        static_cast<uint32_t>(opts.data_pack_bytes.size()),
                        trunk_buf.data()) != AE_V3_OK) {
        throw std::runtime_error("runBranchWorldsV3Parallel: trunk create_v3() failed");
    }

    const AeHostSpeedV3 spd = ae_host_speed_v3_make(1u, 1u);
    ae::core::SplitMix64 trunk_rng(opts.seed ? opts.seed : 1ULL);
    AeStepSummaryV3 trunk_prev{};
    AeStepSummaryV3 trunk_last_summary{};
    bool has_trunk_prev = false;
    for (uint32_t t = 0; t < opts.trunk_ticks; ++t) {
        AeInputEventV3 ev{};
        if (api->bot_policy) {
            api->bot_policy(trunk_buf.data(), 0u, &ev);
        } else if (api->generate_fuzz_event) {
            api->generate_fuzz_event(trunk_buf.data(), trunk_rng.next_u64(), 0u, &ev);
        }
        ev.tick = t;
        ev.command_id = t + 1u;
        AeStepSummaryV3 sum{};
        AeCommandResultV3 cr{};
        uint32_t rcc = 1u;
        const int step_rc = plugin.stepV3(trunk_buf.data(), &ev, 1u, nullptr, 0u, &spd, &sum, &cr, &rcc);
        std::string viol;
        if (checkStepViolation(api, trunk_buf.data(), (has_trunk_prev ? &trunk_prev : nullptr), sum, step_rc, viol)) {
            plugin.destroyV3(trunk_buf.data());
            throw std::runtime_error("runBranchWorldsV3Parallel: trunk violation at tick " +
                                     std::to_string(t) + ": " + viol);
        }
        trunk_prev = sum;
        trunk_last_summary = sum;
        has_trunk_prev = true;
        if (sum.exec_state != AE_EXEC_RUNNING) break;
    }

    std::vector<uint8_t> raw_snap(plugin.stateBytes() + 4096u, 0u);
    uint32_t snap_len = 0u;
    if (plugin.saveStateV3(trunk_buf.data(), raw_snap.data(),
                           static_cast<uint32_t>(raw_snap.size()), &snap_len) != AE_V3_OK ||
        snap_len == 0u || snap_len > raw_snap.size()) {
        plugin.destroyV3(trunk_buf.data());
        throw std::runtime_error("runBranchWorldsV3Parallel: trunk save_state() failed");
    }
    plugin.destroyV3(trunk_buf.data());

#if defined(AE_VERIFY_HAS_SIM)
    ae::sim::V3SnapshotBlob snap_blob;
    snap_blob.seal(plugin.stateSchemaVersion(), opts.trunk_ticks, raw_snap.data(), snap_len);
    if (!snap_blob.verify()) {
        throw std::runtime_error("runBranchWorldsV3Parallel: snapshot seal verification failed");
    }
    res.trunk_snapshot_bytes = snap_blob.size();
    res.trunk_snapshot_xxh3  = snap_blob.header.payload_xxh3;
    const uint8_t* snap_ptr  = snap_blob.data();
    const uint32_t snap_sz   = static_cast<uint32_t>(snap_blob.size());
#else
    raw_snap.resize(snap_len);
    res.trunk_snapshot_bytes = snap_len;
    res.trunk_snapshot_xxh3  = ae::core::xxh3_64(raw_snap.data(), raw_snap.size(),
                                                 static_cast<uint64_t>(opts.trunk_ticks) ^ 0x5633534E41505348ULL);
    const uint8_t* snap_ptr  = raw_snap.data();
    const uint32_t snap_sz   = snap_len;
#endif

    // 2. Parallel execution of `num_branches` isolated worlds from the read-only snapshot
    struct BranchOutcome {
        uint64_t branch_seed      = 0u;
        uint32_t ticks_executed   = 0u;
        uint64_t final_state_hash = 0u;
        uint64_t trace_chain_xxh3 = 0u;
        uint32_t exec_state       = 0u;
        uint32_t outcome_id       = 0u;
        bool     load_ok          = false;
        bool     found_violation  = false;
        uint32_t failing_tick     = 0u;
        std::string violation_id;
        std::array<uint64_t, 64> l3_counts{};
    };

    std::vector<BranchOutcome> outcomes(opts.num_branches);

    struct WorkerCtx {
        const GamePlugin* plugin = nullptr;
        AlignedStateBuffer state;
        bool created = false;
        WorkerCtx() = default;
        WorkerCtx(const WorkerCtx&) = delete;
        WorkerCtx& operator=(const WorkerCtx&) = delete;
        WorkerCtx(WorkerCtx&& o) noexcept
            : plugin(o.plugin), state(std::move(o.state)), created(o.created) {
            o.created = false;
        }
        WorkerCtx& operator=(WorkerCtx&& o) noexcept {
            if (this != &o) {
                if (created && plugin && !state.empty()) plugin->destroyV3(state.data());
                plugin  = o.plugin;
                state   = std::move(o.state);
                created = o.created;
                o.created = false;
            }
            return *this;
        }
        ~WorkerCtx() {
            if (created && plugin && !state.empty()) {
                plugin->destroyV3(state.data());
            }
        }
    };

    const auto t_exec_start = Clock::now();
    runParallelItems(
        res.num_threads,
        opts.num_branches,
        [&](uint32_t /*worker_id*/) -> WorkerCtx {
            WorkerCtx wc;
            wc.plugin = &plugin;
            wc.state.resize(plugin.stateBytes(), plugin.stateAlign());
            if (plugin.createV3(opts.seed,
                                opts.config_bytes.empty() ? nullptr : opts.config_bytes.data(),
                                static_cast<uint32_t>(opts.config_bytes.size()),
                                opts.data_pack_bytes.empty() ? nullptr : opts.data_pack_bytes.data(),
                                static_cast<uint32_t>(opts.data_pack_bytes.size()),
                                wc.state.data()) != AE_V3_OK) {
                throw std::runtime_error("runBranchWorldsV3Parallel: worker create_v3() failed");
            }
            wc.created = true;
            return wc;
        },
        [&](WorkerCtx& wc, size_t b_idx) {
            BranchOutcome& out = outcomes[b_idx];
            out.branch_seed = deriveSeed(opts.seed, static_cast<uint64_t>(b_idx));

            if (api->load_state(wc.state.data(), snap_ptr, snap_sz) != AE_V3_OK) {
                out.load_ok = false;
                return;
            }
            out.load_ok = true;

            ae::core::SplitMix64 rng(out.branch_seed);
            ae::core::StateHashChain chain;
            chain.reset(out.branch_seed);
            const uint32_t style = static_cast<uint32_t>(b_idx % 5u);

            AeStepSummaryV3 prev = trunk_last_summary;
            AeStepSummaryV3 curr{};
            AeCommandResultV3 cr{};

            for (uint32_t t = 0; t < opts.branch_ticks; ++t) {
                AeInputEventV3 ev{};
                if (style == 4u && api->bot_policy) {
                    api->bot_policy(wc.state.data(), 0u, &ev);
                } else if (api->generate_fuzz_event) {
                    api->generate_fuzz_event(wc.state.data(), rng.next_u64(), style, &ev);
                } else {
                    const uint64_t rv = rng.next_u64();
                    ev.v[0]  = static_cast<int64_t>((rv % 3ULL) - 1);
                    ev.flags = static_cast<uint32_t>((rv >> 8) & 0x3Fu);
                }
                ev.tick       = static_cast<uint64_t>(opts.trunk_ticks + t);
                ev.command_id = static_cast<uint32_t>(opts.trunk_ticks + t + 1u);

                uint32_t rcc = 1u;
                const int rc = plugin.stepV3(wc.state.data(), &ev, 1u, nullptr, 0u, &spd, &curr, &cr, &rcc);
                ++out.ticks_executed;
                out.final_state_hash = curr.state_hash_64;
                out.exec_state       = curr.exec_state;
                out.outcome_id       = curr.outcome_id;
                chain.push(curr.tick, curr.state_hash_64);

                uint64_t mask = curr.l3_event_mask;
                for (uint32_t c = 0; c < l3_cells && mask != 0u; ++c) {
                    if ((mask >> c) & 1ULL) ++out.l3_counts[c];
                }

                std::string viol;
                const AeStepSummaryV3* prev_ptr = (t == 0u) ? (has_trunk_prev ? &trunk_last_summary : nullptr) : &prev;
                if (checkStepViolation(api, wc.state.data(), prev_ptr, curr, rc, viol)) {
                    out.found_violation = true;
                    out.violation_id    = std::move(viol);
                    out.failing_tick    = opts.trunk_ticks + t;
                    break;
                }
                prev = curr;
                if (curr.exec_state != AE_EXEC_RUNNING) break;
            }
            out.trace_chain_xxh3 = chain.chain_hash;
        }
    );
    const auto t_exec_end = Clock::now();
    (void)t_exec_start;
    (void)t_exec_end;

    // 3. Strict index-order reduction (b = 0 .. num_branches - 1) -> 1T == 8T == 32T 0-bit identical!
    std::vector<uint64_t> branch_hashes(opts.num_branches, 0u);
    std::array<uint64_t, 64> total_l3{};
    Sha256 agg_sha;
    std::vector<uint8_t> rec_buf;
    rec_buf.reserve(48);

    for (size_t b = 0; b < opts.num_branches; ++b) {
        const auto& o = outcomes[b];
        if (o.load_ok) {
            ++res.snapshot_loads;
        } else {
            ++res.snapshot_load_failures;
        }
        res.total_ticks += o.ticks_executed;
        for (uint32_t c = 0; c < l3_cells; ++c) total_l3[c] += o.l3_counts[c];

        if (o.found_violation) {
            ++res.violations_found;
            if (res.first_failing_branch < 0) {
                res.first_failing_branch = static_cast<int64_t>(b);
                res.first_failing_tick   = o.failing_tick;
                res.first_violation_id   = o.violation_id;
            }
        }

        rec_buf.clear();
        writeLeU64(rec_buf, static_cast<uint64_t>(b));
        writeLeU64(rec_buf, o.branch_seed);
        writeLeU64(rec_buf, o.final_state_hash);
        writeLeU64(rec_buf, o.trace_chain_xxh3);
        writeLeU32(rec_buf, o.ticks_executed);
        writeLeU32(rec_buf, o.exec_state);
        writeLeU32(rec_buf, o.outcome_id);
        writeLeU32(rec_buf, o.found_violation ? 1u : 0u);
        branch_hashes[b] = ae::core::xxh3_64(rec_buf.data(), rec_buf.size(), 0x4252414E43485633ULL);
        agg_sha.update(rec_buf.data(), rec_buf.size());
    }

    res.aggregate_xxh3_64 = foldOrderedXxh3(branch_hashes, 0x56334252414E4348ULL);
    auto dig = agg_sha.finalBytes();
    res.aggregate_sha256 = Sha256::toHex(dig.data());

    for (uint32_t c = 0; c < l3_cells; ++c) {
        const char* cname = api->get_l3_cell_name ? api->get_l3_cell_name(c) : nullptr;
        std::string name = (cname && cname[0] != '\0') ? std::string(cname) : ("cell_" + std::to_string(c));
        res.l3_hits.emplace_back(name, total_l3[c]);
        if (total_l3[c] > 0u) ++res.l3_covered_cells;
    }

    const auto t1 = Clock::now();
    res.elapsed_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
    res.ticks_per_sec = (res.elapsed_ms > 0.0)
        ? (static_cast<double>(res.total_ticks) * 1000.0 / res.elapsed_ms)
        : 0.0;
    return res;
}

ParallelFuzzSummary runFuzzerV3Parallel(const GamePlugin& plugin, const ParallelFuzzOptions& opts) {
    using Clock = std::chrono::steady_clock;
    const auto t0 = Clock::now();

    if (!plugin.loaded()) throw std::runtime_error("runFuzzerV3Parallel: plugin not loaded");
    const AeGameV3* api = plugin.v3Api();
    const AeGameSpecV3& spec = plugin.v3Spec();

    ParallelFuzzSummary res{};
    res.num_threads    = std::max<uint32_t>(1u, opts.num_threads);
    res.l3_total_cells = std::min<uint32_t>(api->l3_cell_count, 64u);
    res.has_check_invariants_hook      = (api->check_invariants != nullptr);
    res.declares_custom_invariants     = ((spec.capability_flags & AE_CAP_BIT_CUSTOM_INVARIANTS) != 0u);
    res.missing_custom_invariants_hook = (res.declares_custom_invariants && !res.has_check_invariants_hook);
    const uint64_t required_mask = api->get_l3_required_mask ? api->get_l3_required_mask() : 0ULL;
    for (uint32_t c = 0; c < res.l3_total_cells; ++c) {
        if ((required_mask >> c) & 1ULL) ++res.l3_required_cells;
    }
    if (res.missing_custom_invariants_hook) {
        res.found_violation = true;
        res.violation_id    = "MISSING_CUSTOM_INVARIANTS_HOOK";
        res.failing_seed    = opts.seed;
        res.failing_tick    = 0u;
        const auto t1 = Clock::now();
        res.elapsed_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
        return res;
    }

    struct CorpusEntry {
        uint64_t seed = 0u;
        std::vector<AeInputEventV3> trace;
    };
    std::vector<CorpusEntry> corpus;
    std::unordered_set<uint64_t> seen_edges;
    std::array<uint64_t, 64> total_l3{};
    std::vector<uint64_t> committed_run_hashes;
    Sha256 agg_sha;

    if (opts.target_ticks > 0u && opts.max_ticks_per_run == 0u) {
        throw std::invalid_argument("runFuzzerV3Parallel: max_ticks_per_run must be > 0");
    }
    if (opts.wave_size == 0u) {
        throw std::invalid_argument("runFuzzerV3Parallel: wave_size must be > 0");
    }
    const uint32_t max_ticks_run = opts.max_ticks_per_run;
    const uint32_t wave_size     = opts.wave_size;
    const AeHostSpeedV3 spd      = ae_host_speed_v3_make(1u, 1u);

    uint64_t cfg_xxh3 = opts.config_bytes.empty()
        ? 0ULL : ae::core::xxh3_64(opts.config_bytes.data(), opts.config_bytes.size(), 0ULL);
    uint64_t dp_xxh3  = opts.data_pack_bytes.empty()
        ? 0ULL : ae::core::xxh3_64(opts.data_pack_bytes.data(), opts.data_pack_bytes.size(), 0ULL);

    struct RunOutcome {
        uint32_t run_id              = 0u;
        uint64_t run_seed            = 0u;
        uint32_t ticks_executed      = 0u;
        uint32_t snapshot_checks     = 0u;
        uint32_t snapshot_mismatches = 0u;
        uint64_t invariant_checks_executed = 0u;
        uint64_t trace_chain_xxh3    = 0u;
        bool     found_violation     = false;
        uint32_t failing_tick        = 0u;
        std::string violation_id;
        std::array<uint64_t, 64> l3_counts{};
        std::vector<uint64_t> edges;
        std::vector<AeInputEventV3> trace;
        // Per-step deterministic records to allow exact target_ticks prefix trimming during wave commit.
        std::vector<uint64_t> step_ticks;
        std::vector<uint64_t> step_state_hashes;
        std::vector<uint64_t> step_l3_masks;
        std::vector<uint8_t>  step_snap_checks;
        std::vector<uint8_t>  step_snap_mismatches;
        std::vector<uint8_t>  step_inv_checks;
    };

    struct WorkerScratch {
        AlignedStateBuffer state;
        AlignedStateBuffer clone;
        std::vector<uint8_t> snap;
    };

    // Persistent per-worker scratch buffers reused across all waves (zero per-wave state alloc/free & 0 OS thread spawns).
    const uint32_t eff_workers = std::max<uint32_t>(
        1u, std::min<uint32_t>(res.num_threads, std::min<uint32_t>(ae::core::kThreadPoolMaxWorkers, wave_size)));
    std::vector<WorkerScratch> persistent_scratch(eff_workers);
    for (uint32_t w = 0u; w < eff_workers; ++w) {
        persistent_scratch[w].state.resize(plugin.stateBytes(), plugin.stateAlign());
        persistent_scratch[w].clone.resize(plugin.stateBytes(), plugin.stateAlign());
        persistent_scratch[w].snap.resize(plugin.stateBytes() + 4096u, 0u);
    }
    auto& fuzz_pool = ae::core::shared_deterministic_pool(eff_workers);

    uint32_t next_run_id = 0u;
    std::vector<AeInputEventV3> canonical_failing_trace;

    while (res.ticks_executed < opts.target_ticks && !res.found_violation) {
        ++res.waves_executed;
        const uint32_t wave_start = next_run_id;
        std::vector<RunOutcome> wave_out(wave_size);

        // Frozen read-only corpus snapshot for this wave -> 1T == 8T == 32T 0-bit identical!
        const size_t frozen_corpus_size = corpus.size();

        fuzz_pool.parallel_for_fast(
            wave_size,
            eff_workers,
            [&](uint32_t worker_id, size_t local_idx) {
                WorkerScratch& ws = persistent_scratch[worker_id];
                const uint32_t rid = wave_start + static_cast<uint32_t>(local_idx);
                RunOutcome& out = wave_out[local_idx];
                out.run_id = rid;

                const uint64_t base_seed = deriveSeed(opts.seed, static_cast<uint64_t>(rid));
                ae::core::SplitMix64 frng(base_seed);

                const bool splice = (frozen_corpus_size > 0u && ((rid + 1u) % 3u == 0u));
                uint64_t run_seed = base_seed;
                std::vector<AeInputEventV3> prefix;
                if (splice) {
                    const auto& parent = corpus[static_cast<size_t>(frng.next_u64() % frozen_corpus_size)];
                    run_seed = (frng.next_u64() % 3ULL == 0ULL) ? base_seed : parent.seed;
                    if (!parent.trace.empty()) {
                        const size_t cut = static_cast<size_t>(frng.next_u64() % parent.trace.size());
                        prefix.assign(parent.trace.begin(), parent.trace.begin() + static_cast<ptrdiff_t>(cut));
                    }
                }
                out.run_seed = run_seed;

                ws.state.zero();
                const int create_rc = plugin.createV3(
                    run_seed,
                    opts.config_bytes.empty() ? nullptr : opts.config_bytes.data(),
                    static_cast<uint32_t>(opts.config_bytes.size()),
                    opts.data_pack_bytes.empty() ? nullptr : opts.data_pack_bytes.data(),
                    static_cast<uint32_t>(opts.data_pack_bytes.size()),
                    ws.state.data());
                if (create_rc != AE_V3_OK) {
                    throw std::runtime_error("runFuzzerV3Parallel: create_v3() failed (" +
                                             plugin.formatLastError(create_rc, ws.state.data()) + ")");
                }

                std::vector<AeInputEventV3> trace;
                trace.reserve(max_ticks_run);
                const uint32_t style = (rid + 1u) % 5u;

                ae::core::StateHashChain chain;
                chain.reset(run_seed);
                AeStepSummaryV3 prev{}, curr{};
                AeCommandResultV3 cr{};

                for (uint32_t tick = 0; tick < max_ticks_run; ++tick) {
                    AeInputEventV3 ev{};
                    if (tick < prefix.size()) {
                        ev = prefix[tick];
                    } else if (style == 4u && api->bot_policy) {
                        api->bot_policy(ws.state.data(), 0u, &ev);
                    } else if (api->generate_fuzz_event) {
                        api->generate_fuzz_event(ws.state.data(), frng.next_u64(), style, &ev);
                    } else {
                        const uint64_t rv = frng.next_u64();
                        ev.v[0]  = static_cast<int64_t>((rv % 3ULL) - 1);
                        ev.flags = static_cast<uint32_t>((rv >> 8) & 0x3Fu);
                    }
                    ev.tick       = tick;
                    ev.command_id = tick + 1u;
                    trace.push_back(ev);

                    uint8_t step_sc = 0u;
                    uint8_t step_sm = 0u;
                    bool do_snap = (opts.snapshot_interval > 0u && tick > 0u &&
                                    (tick % opts.snapshot_interval == 0u) && ((rid + 1u) % 17u == 1u));
                    uint32_t snap_bytes = 0u;
                    if (do_snap) {
                        if (plugin.saveStateV3(ws.state.data(), ws.snap.data(),
                                               static_cast<uint32_t>(ws.snap.size()), &snap_bytes) != AE_V3_OK ||
                            snap_bytes == 0u || snap_bytes > ws.snap.size()) {
                            ++out.snapshot_mismatches;
                            ++step_sm;
                            do_snap = false;
                        }
                    }

                    uint32_t rcc = 1u;
                    const int step_rc = plugin.stepV3(ws.state.data(), &ev, 1u, nullptr, 0u, &spd, &curr, &cr, &rcc);
                    ++out.ticks_executed;
                    chain.push(curr.tick, curr.state_hash_64);
                    out.step_ticks.push_back(curr.tick);
                    out.step_state_hashes.push_back(curr.state_hash_64);
                    out.step_l3_masks.push_back(curr.l3_event_mask);

                    if (do_snap && step_rc == AE_V3_OK) {
                        ++out.snapshot_checks;
                        ++step_sc;
                        ws.clone.zero();
                        if (plugin.createV3(run_seed,
                                            opts.config_bytes.empty() ? nullptr : opts.config_bytes.data(),
                                            static_cast<uint32_t>(opts.config_bytes.size()),
                                            opts.data_pack_bytes.empty() ? nullptr : opts.data_pack_bytes.data(),
                                            static_cast<uint32_t>(opts.data_pack_bytes.size()),
                                            ws.clone.data()) != AE_V3_OK) {
                            ++out.snapshot_mismatches;
                            ++step_sm;
                        } else {
                            if (plugin.loadOrMigrateV3Atomic(ws.clone.data(), plugin.stateSchemaVersion(),
                                                             ws.snap.data(), snap_bytes) != AE_V3_OK) {
                                ++out.snapshot_mismatches;
                                ++step_sm;
                            } else {
                                AeStepSummaryV3 csum{};
                                AeCommandResultV3 ccmd{};
                                uint32_t crcc = 1u;
                                const int rc2 = plugin.stepV3(ws.clone.data(), &ev, 1u, nullptr, 0u, &spd,
                                                              &csum, &ccmd, &crcc);
                                if (rc2 != AE_V3_OK ||
                                    std::memcmp(&curr, &csum, sizeof(AeStepSummaryV3)) != 0 ||
                                    crcc != rcc) {
                                    ++out.snapshot_mismatches;
                                    ++step_sm;
                                }
                            }
                            plugin.destroyV3(ws.clone.data());
                        }
                    }
                    out.step_snap_checks.push_back(step_sc);
                    out.step_snap_mismatches.push_back(step_sm);

                    uint64_t mask = curr.l3_event_mask;
                    for (uint32_t c = 0; c < res.l3_total_cells && mask != 0u; ++c) {
                        if ((mask >> c) & 1ULL) ++out.l3_counts[c];
                    }

                    const uint64_t edge = (curr.state_hash_64 & 0xFFFFULL) ^
                                          (curr.l3_event_mask << 16) ^
                                          (static_cast<uint64_t>(curr.exec_state) << 56) ^
                                          (static_cast<uint64_t>(curr.outcome_id) << 48);
                    out.edges.push_back(edge);

                    std::string viol;
                    const uint8_t step_inv = api->check_invariants ? 1u : 0u;
                    if (step_inv) ++out.invariant_checks_executed;
                    out.step_inv_checks.push_back(step_inv);
                    if (checkStepViolation(api, ws.state.data(), (tick == 0u ? nullptr : &prev), curr, step_rc, viol)) {
                        out.found_violation = true;
                        out.violation_id    = std::move(viol);
                        out.failing_tick    = tick;
                        break;
                    }
                    prev = curr;
                    if (curr.exec_state != AE_EXEC_RUNNING) break;
                }

                out.trace_chain_xxh3 = chain.chain_hash;
                out.trace = std::move(trace);
                plugin.destroyV3(ws.state.data());
            }
        );

        // Deterministic wave commit in strict run_id order, trimmed to exact opts.target_ticks prefix.
        std::vector<uint8_t> rec_buf;
        rec_buf.reserve(40);
        for (size_t i = 0; i < wave_out.size(); ++i) {
            if (res.ticks_executed >= opts.target_ticks) {
                break;
            }
            auto& o = wave_out[i];
            const uint64_t remaining = opts.target_ticks - res.ticks_executed;
            if (static_cast<uint64_t>(o.ticks_executed) > remaining) {
                const uint32_t keep = static_cast<uint32_t>(remaining);
                o.ticks_executed = keep;
                o.trace.resize(keep);
                o.edges.resize(keep);
                o.l3_counts.fill(0u);
                o.snapshot_checks = 0u;
                o.snapshot_mismatches = 0u;
                o.invariant_checks_executed = 0u;
                ae::core::StateHashChain trim_chain;
                trim_chain.reset(o.run_seed);
                for (uint32_t k = 0u; k < keep; ++k) {
                    trim_chain.push(o.step_ticks[k], o.step_state_hashes[k]);
                    uint64_t m = o.step_l3_masks[k];
                    for (uint32_t c = 0u; c < res.l3_total_cells && m != 0u; ++c) {
                        if ((m >> c) & 1ULL) ++o.l3_counts[c];
                    }
                    o.snapshot_checks += o.step_snap_checks[k];
                    o.snapshot_mismatches += o.step_snap_mismatches[k];
                    o.invariant_checks_executed += o.step_inv_checks[k];
                }
                o.trace_chain_xxh3 = trim_chain.chain_hash;
                if (o.found_violation && o.failing_tick >= keep) {
                    o.found_violation = false;
                    o.violation_id.clear();
                    o.failing_tick = 0u;
                }
            }
            ++res.runs_executed;
            res.ticks_executed            += o.ticks_executed;
            res.snapshot_checks           += o.snapshot_checks;
            res.snapshot_mismatches       += o.snapshot_mismatches;
            res.invariant_checks_executed += o.invariant_checks_executed;

            bool gained_cov = false;
            for (uint32_t c = 0; c < res.l3_total_cells; ++c) {
                if (o.l3_counts[c] > 0u && total_l3[c] == 0u) gained_cov = true;
                total_l3[c] += o.l3_counts[c];
            }
            for (uint64_t e : o.edges) {
                if (seen_edges.insert(e).second) gained_cov = true;
            }

            rec_buf.clear();
            writeLeU32(rec_buf, o.run_id);
            writeLeU32(rec_buf, o.ticks_executed);
            writeLeU64(rec_buf, o.run_seed);
            writeLeU64(rec_buf, o.trace_chain_xxh3);
            writeLeU32(rec_buf, o.found_violation ? 1u : 0u);
            committed_run_hashes.push_back(
                ae::core::xxh3_64(rec_buf.data(), rec_buf.size(), 0x46555A5A56334D54ULL));
            agg_sha.update(rec_buf.data(), rec_buf.size());

            if (o.found_violation) {
                res.found_violation = true;
                res.failing_run_id  = o.run_id;
                res.failing_seed    = o.run_seed;
                res.failing_tick    = o.failing_tick;
                res.violation_id    = o.violation_id;
                res.original_len    = static_cast<uint32_t>(o.trace.size());
                canonical_failing_trace = std::move(o.trace);
                break;
            }

            if (gained_cov && corpus.size() < 64u) {
                corpus.push_back(CorpusEntry{o.run_seed, std::move(o.trace)});
            }
            if (res.ticks_executed >= opts.target_ticks) break;
        }
        next_run_id += wave_size;
    }

    // Deterministic `ddmin` shrink + standalone replay proof
    if (res.found_violation) {
        if (opts.enable_shrink) {
            const auto ts0 = Clock::now();
            res.minimal_events = shrinkTraceDdminV3(plugin, res.failing_seed,
                                                    opts.config_bytes, opts.data_pack_bytes,
                                                    canonical_failing_trace, res.violation_id,
                                                    res.shrink_ticks);
            const auto ts1 = Clock::now();
            res.shrink_ms = std::chrono::duration<double, std::milli>(ts1 - ts0).count();
        } else {
            res.minimal_events = canonical_failing_trace;
        }

        res.minimal_len = static_cast<uint32_t>(res.minimal_events.size());
        uint32_t active_cnt = 0u;
        for (const auto& ev : res.minimal_events) {
            if (!isNoopEvent(ev)) ++active_cnt;
        }
        res.minimal_active_events = active_cnt;
        const std::vector<uint8_t> minimal_tape_raw = serializeInputTapeV3(
            res.failing_seed, plugin.tickHz(), spec.game_id, cfg_xxh3, dp_xxh3, 1u, 1u,
            static_cast<uint32_t>(res.minimal_events.size()),
            res.minimal_events, {});
        res.minimal_tape_sha256 = Sha256::hex(minimal_tape_raw.data(), minimal_tape_raw.size());

        if (!opts.out_dir.empty()) {
            std::filesystem::create_directories(opts.out_dir);
            res.minimal_tape_path = (std::filesystem::path(opts.out_dir) / "minimal_counterexample.aei3").string();
            {
                std::ofstream tf(res.minimal_tape_path, std::ios::binary | std::ios::trunc);
                if (!tf) throw std::runtime_error("Cannot open minimal AEI3 tape for write: " + res.minimal_tape_path);
                tf.write(reinterpret_cast<const char*>(minimal_tape_raw.data()),
                         static_cast<std::streamsize>(minimal_tape_raw.size()));
                tf.flush();
                tf.close();
                if (!tf) throw std::runtime_error("Failed writing minimal AEI3 tape: " + res.minimal_tape_path);
            }
            res.minimal_replay_verified = verifyMinimalTapeReplayV3(
                plugin, res.minimal_tape_path, opts.config_bytes, opts.data_pack_bytes, res.violation_id, nullptr);
        } else {
            res.minimal_replay_verified = verifyMinimalEventsReplayV3(
                plugin, res.failing_seed, opts.config_bytes, opts.data_pack_bytes,
                res.minimal_events, res.violation_id, nullptr);
        }
    }

    res.aggregate_xxh3_64 = foldOrderedXxh3(committed_run_hashes, 0x563346555A5A4147ULL);
    auto dig = agg_sha.finalBytes();
    res.aggregate_sha256 = Sha256::toHex(dig.data());

    for (uint32_t c = 0; c < res.l3_total_cells; ++c) {
        const char* cname = api->get_l3_cell_name ? api->get_l3_cell_name(c) : nullptr;
        std::string name = (cname && cname[0] != '\0') ? std::string(cname) : ("cell_" + std::to_string(c));
        res.l3_hits.emplace_back(name, total_l3[c]);
        if (total_l3[c] > 0u) ++res.l3_covered_cells;
        if (((required_mask >> c) & 1ULL) && total_l3[c] == 0u) {
            ++res.l3_uncovered_required;
            res.l3_missing_required.push_back(name);
        }
    }

    const auto t1 = Clock::now();
    res.elapsed_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
    res.ticks_per_sec = (res.elapsed_ms > 0.0)
        ? (static_cast<double>(res.ticks_executed) * 1000.0 / res.elapsed_ms)
        : 0.0;
    return res;
}

Json branchWorldsV3ToJson(const BranchWorldsV3Summary& s) {
    Json j = Json::object();
    j["protocol"]               = "reify.branch_worlds_v3/1";
    j["num_threads"]            = static_cast<int64_t>(s.num_threads);
    j["trunk_ticks"]            = static_cast<int64_t>(s.trunk_ticks);
    j["num_branches"]           = static_cast<int64_t>(s.num_branches);
    j["branch_ticks"]           = static_cast<int64_t>(s.branch_ticks);
    j["total_ticks"]            = static_cast<int64_t>(s.total_ticks);
    j["elapsed_ms"]             = s.elapsed_ms;
    j["ticks_per_sec"]          = s.ticks_per_sec;
    j["trunk_snapshot_bytes"]   = static_cast<int64_t>(s.trunk_snapshot_bytes);
    j["trunk_snapshot_xxh3"]    = hexU64(s.trunk_snapshot_xxh3);
    j["snapshot_loads"]         = static_cast<int64_t>(s.snapshot_loads);
    j["snapshot_load_failures"] = static_cast<int64_t>(s.snapshot_load_failures);
    j["aggregate_xxh3_64"]      = hexU64(s.aggregate_xxh3_64);
    j["aggregate_sha256"]       = s.aggregate_sha256;
    j["violations_found"]       = static_cast<int64_t>(s.violations_found);
    j["first_failing_branch"]   = s.first_failing_branch;
    j["first_failing_tick"]     = static_cast<int64_t>(s.first_failing_tick);
    j["first_violation_id"]     = s.first_violation_id;
    j["l3_total_cells"]         = static_cast<int64_t>(s.l3_total_cells);
    j["l3_covered_cells"]       = static_cast<int64_t>(s.l3_covered_cells);
    return j;
}

Json parallelFuzzV3ToJson(const ParallelFuzzSummary& s) {
    Json j = Json::object();
    j["protocol"]            = "reify.fuzz_v3_mt/1";
    j["num_threads"]         = static_cast<int64_t>(s.num_threads);
    j["ticks_executed"]      = static_cast<int64_t>(s.ticks_executed);
    j["runs_executed"]       = static_cast<int64_t>(s.runs_executed);
    j["waves_executed"]      = static_cast<int64_t>(s.waves_executed);
    j["elapsed_ms"]          = s.elapsed_ms;
    j["ticks_per_sec"]       = s.ticks_per_sec;
    j["snapshot_checks"]                = static_cast<int64_t>(s.snapshot_checks);
    j["snapshot_mismatches"]            = static_cast<int64_t>(s.snapshot_mismatches);
    j["has_check_invariants_hook"]      = s.has_check_invariants_hook;
    j["declares_custom_invariants"]     = s.declares_custom_invariants;
    j["missing_custom_invariants_hook"] = s.missing_custom_invariants_hook;
    j["invariant_checks_executed"]      = static_cast<int64_t>(s.invariant_checks_executed);
    if (s.missing_custom_invariants_hook) {
        j["error_code"] = "MISSING_CUSTOM_INVARIANTS_HOOK";
    }
    j["aggregate_xxh3_64"]   = hexU64(s.aggregate_xxh3_64);
    j["aggregate_sha256"]    = s.aggregate_sha256;
    j["aggregate_hash"]      = s.aggregate_sha256;
    j["found_violation"]     = s.found_violation;
    if (s.found_violation) {
        Json ce = Json::object();
        ce["failing_run_id"]          = static_cast<int64_t>(s.failing_run_id);
        ce["failing_seed"]            = s.failing_seed;
        ce["failing_tick"]            = static_cast<int64_t>(s.failing_tick);
        ce["violation_id"]            = s.violation_id;
        ce["original_len"]            = static_cast<int64_t>(s.original_len);
        ce["minimal_len"]             = static_cast<int64_t>(s.minimal_len);
        ce["minimal_active_events"]   = static_cast<int64_t>(s.minimal_active_events);
        ce["shrink_ms"]               = s.shrink_ms;
        ce["shrink_ticks"]            = static_cast<int64_t>(s.shrink_ticks);
        ce["minimal_replay_verified"] = s.minimal_replay_verified;
        ce["minimal_tape_sha256"]     = s.minimal_tape_sha256;
        if (!s.minimal_tape_path.empty()) ce["minimal_tape"] = s.minimal_tape_path;
        j["counterexample"] = ce;
    }
    Json l3 = Json::object();
    l3["total_cells"]        = static_cast<int64_t>(s.l3_total_cells);
    l3["covered_cells"]      = static_cast<int64_t>(s.l3_covered_cells);
    l3["required_cells"]     = static_cast<int64_t>(s.l3_required_cells);
    l3["uncovered_required"] = static_cast<int64_t>(s.l3_uncovered_required);
    Json hits = Json::object();
    for (const auto& [name, cnt] : s.l3_hits) hits[name] = static_cast<int64_t>(cnt);
    l3["hits"] = hits;
    j["l3_matrix"] = l3;
    return j;
}

} // namespace ae
