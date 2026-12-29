#pragma once
// include/ae/fuzzer_v3_mt.hpp — Real ABI v3 Parallel Branching Worlds (1T/8T/32T),
// Wave-Synchronized Multi-Threaded V3 Fuzzer, and Deterministic `ddmin` Minimal Counterexample Shrinker.
// Guarantees 0-bit thread-count parity (1T == 8T == 32T) on aggregate hashes, coverage, and minimal counterexamples.

#include "ae/abi_v3.h"
#include "ae/json.hpp"
#include "ae/plugin_loader.hpp"
#include "ae/verify.hpp"

#include <cstdint>
#include <string>
#include <utility>
#include <vector>

namespace ae {

struct BranchWorldsV3Options {
    uint64_t seed          = 20261227ULL;
    uint32_t num_threads   = 1u;
    uint32_t trunk_ticks   = 20u;
    uint32_t num_branches  = 1024u;
    uint32_t branch_ticks  = 200u;
    std::vector<uint8_t> config_bytes;
    std::vector<uint8_t> data_pack_bytes;
};

struct BranchWorldsV3Summary {
    uint32_t num_threads            = 1u;
    uint32_t trunk_ticks            = 0u;
    uint32_t num_branches           = 0u;
    uint32_t branch_ticks           = 0u;
    uint64_t total_ticks            = 0u;
    double   elapsed_ms             = 0.0;
    double   ticks_per_sec          = 0.0;
    uint64_t trunk_snapshot_bytes   = 0u;
    uint64_t trunk_snapshot_xxh3    = 0u;
    uint64_t snapshot_loads         = 0u;
    uint64_t snapshot_load_failures = 0u;
    uint64_t aggregate_xxh3_64      = 0u;
    std::string aggregate_sha256;
    uint32_t violations_found       = 0u;
    int64_t  first_failing_branch   = -1;
    uint32_t first_failing_tick     = 0u;
    std::string first_violation_id;
    uint32_t l3_total_cells         = 0u;
    uint32_t l3_covered_cells       = 0u;
    std::vector<std::pair<std::string, uint64_t>> l3_hits;
};

struct ParallelFuzzOptions {
    uint64_t seed              = 20261227ULL;
    uint32_t num_threads       = 1u;
    uint64_t target_ticks      = 200000ULL;
    uint32_t max_ticks_per_run = 240u;
    uint32_t wave_size         = 64u;
    uint32_t snapshot_interval = 40u;
    bool     require_l3        = false;
    bool     enable_shrink     = true;
    std::string out_dir;
    std::vector<uint8_t> config_bytes;
    std::vector<uint8_t> data_pack_bytes;
};

struct ParallelFuzzSummary {
    uint32_t num_threads         = 1u;
    uint64_t ticks_executed      = 0u;
    uint32_t runs_executed       = 0u;
    uint32_t waves_executed      = 0u;
    double   elapsed_ms          = 0.0;
    double   ticks_per_sec       = 0.0;
    uint32_t snapshot_checks     = 0u;
    uint32_t snapshot_mismatches = 0u;
    bool     has_check_invariants_hook      = false;
    bool     declares_custom_invariants     = false;
    bool     missing_custom_invariants_hook = false;
    uint64_t invariant_checks_executed      = 0u;
    uint64_t aggregate_xxh3_64   = 0u;
    std::string aggregate_sha256;

    // Counterexample & ddmin shrinking
    bool        found_violation         = false;
    uint32_t    failing_run_id          = 0u;
    uint64_t    failing_seed            = 0u;
    uint32_t    failing_tick            = 0u;
    std::string violation_id;
    uint32_t    original_len            = 0u;
    uint32_t    minimal_len             = 0u;
    uint32_t    minimal_active_events   = 0u;
    double      shrink_ms               = 0.0;
    uint64_t    shrink_ticks            = 0u;
    bool        minimal_replay_verified = false;
    std::string minimal_tape_path;
    std::string minimal_tape_sha256;
    std::vector<AeInputEventV3> minimal_events;

    // L3 coverage matrix
    uint32_t l3_total_cells        = 0u;
    uint32_t l3_covered_cells      = 0u;
    uint32_t l3_required_cells     = 0u;
    uint32_t l3_uncovered_required = 0u;
    std::vector<std::pair<std::string, uint64_t>> l3_hits;
    std::vector<std::string> l3_missing_required;
};

// Explore N branching worlds from a real ABI v3 snapshot across `num_threads` (1T == 8T == 32T 0-bit parity).
BranchWorldsV3Summary runBranchWorldsV3Parallel(const GamePlugin& plugin, const BranchWorldsV3Options& opts);

// Run wave-synchronized deterministic multi-threaded V3 fuzzer + ddmin shrinker + standalone replay verification.
ParallelFuzzSummary runFuzzerV3Parallel(const GamePlugin& plugin, const ParallelFuzzOptions& opts);

// Standalone deterministic `ddmin` shrinker for any failing V3 input trace.
std::vector<AeInputEventV3> shrinkTraceDdminV3(const GamePlugin& plugin,
                                               uint64_t seed,
                                               const std::vector<uint8_t>& config_bytes,
                                               const std::vector<uint8_t>& data_pack_bytes,
                                               std::vector<AeInputEventV3> trace,
                                               const std::string& target_violation,
                                               uint64_t& out_shrink_ticks);

// Standalone replay verification from a fresh V3 state using ONLY a minimal `.aei3` file (or event trace).
bool verifyMinimalTapeReplayV3(const GamePlugin& plugin,
                               const std::string& tape_path,
                               const std::vector<uint8_t>& config_bytes,
                               const std::vector<uint8_t>& data_pack_bytes,
                               const std::string& expected_violation,
                               uint32_t* out_reproduced_tick = nullptr);

bool verifyMinimalEventsReplayV3(const GamePlugin& plugin,
                                 uint64_t seed,
                                 const std::vector<uint8_t>& config_bytes,
                                 const std::vector<uint8_t>& data_pack_bytes,
                                 const std::vector<AeInputEventV3>& events,
                                 const std::string& expected_violation,
                                 uint32_t* out_reproduced_tick = nullptr);

Json branchWorldsV3ToJson(const BranchWorldsV3Summary& s);
Json parallelFuzzV3ToJson(const ParallelFuzzSummary& s);

} // namespace ae
