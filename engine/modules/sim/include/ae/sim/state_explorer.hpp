#pragma once
// include/ae/sim/state_explorer.hpp — Wave 3 C14:
// Level-Synchronous Deterministic BFS State-Space Explorer (`reify explore`).
//
// Combines C07 zero-syscall `CowRadixArena` (4 KiB dirty-page CoW snapshots) +
// persistent `DeterministicThreadPool` + `IncrementalMerkleStateHasher` (64-way
// incremental state deduplication) to prove:
//   1. INVARIANT_VIOLATION (`check_invariants` / `AE_EXEC_ERROR` shortest counterexample)
//   2. SOFTLOCK_DEAD_END   (inescapable non-terminal trap / zero progress over `deadlock_horizon`)
//   3. TARGET_REACHABILITY (shortest input sequence to a target outcome/state predicate)
//
// Guarantees:
//   - 0-bit thread-count invariance (1T == 8T == 16T) on unique states, frontier hash,
//     findings, and shortest counterexample event sequence.
//   - Zero libm transcendental calls, zero game-specific vocabulary.

#include "ae/abi_v3.h"
#include "ae/core/cow_arena.hpp"
#include "ae/core/hash.hpp"
#include "ae/core/thread_pool.hpp"
#include "ae/core/types.hpp"

#include <cstddef>
#include <cstdint>
#include <functional>
#include <string>
#include <vector>

namespace ae::sim {

struct StateByteRange {
    core::u32 offset = 0u;
    core::u32 length = 0u;
};

enum class StateDedupMode : core::u32 {
    CowMerkle       = 0u, // 256-bit CowRadixArena / IncrementalMerkleStateHasher root (with optional byte masks)
    EntityQuantized = 1u, // ABI v3 extract_entities() + exec_state + outcome_id canonical XXH3-128 signature
    SummaryHash64   = 2u, // AeStepSummaryV3::state_hash_64 + exec_state + outcome_id
};

struct StateKey128 {
    core::u64 lo = 0u;
    core::u64 hi = 0u;

    [[nodiscard]] constexpr bool operator==(const StateKey128& o) const noexcept {
        return lo == o.lo && hi == o.hi;
    }
    [[nodiscard]] constexpr bool operator!=(const StateKey128& o) const noexcept {
        return !(*this == o);
    }
};

// Flat open-addressing 128-bit state-hash deduplication table (0 per-entry heap allocs).
// Supports wait-free concurrent read-only probes during parallel expansion waves and
// deterministic main-thread insertions during the level merge barrier.
class VisitedStateSet {
public:
    static constexpr core::u32 kNotFound = 0xFFFFFFFFu;

    VisitedStateSet() = default;
    explicit VisitedStateSet(core::usize initial_capacity) { reserve(initial_capacity); }

    void clear() noexcept;
    void reserve(core::usize expected_entries);

    // Wait-free read-only lookup (safe to call concurrently from worker threads during wave).
    [[nodiscard]] core::u32 find(const StateKey128& key) const noexcept;
    [[nodiscard]] bool      contains(const StateKey128& key) const noexcept { return find(key) != kNotFound; }

    // Main-thread insert during deterministic merge barrier.
    // Returns true if inserted (new state), false if already present (writes existing id to out_existing).
    bool insert(const StateKey128& key, core::u32 node_id, core::u32* out_existing = nullptr);

    [[nodiscard]] core::usize size() const noexcept { return count_; }
    [[nodiscard]] core::usize capacity() const noexcept { return slots_.size(); }

private:
    struct Slot {
        StateKey128 key{};
        core::u32   node_id  = kNotFound;
        core::u32   occupied = 0u;
    };

    void rehash(core::usize new_cap);

    std::vector<Slot> slots_;
    core::usize       mask_  = 0u;
    core::usize       count_ = 0u;
};

struct ExploreAction {
    AeInputEventV3        event{};
    std::vector<core::u8> payload;
    std::string           label;
};

enum class ExploreFindingKind : core::u32 {
    InvariantViolation = 0u,
    SoftlockDeadEnd    = 1u,
    TargetReachability = 2u,
};

[[nodiscard]] inline const char* exploreFindingKindName(ExploreFindingKind k) noexcept {
    switch (k) {
        case ExploreFindingKind::InvariantViolation: return "INVARIANT_VIOLATION";
        case ExploreFindingKind::SoftlockDeadEnd:    return "SOFTLOCK_DEAD_END";
        case ExploreFindingKind::TargetReachability: return "TARGET_REACHABILITY";
    }
    return "UNKNOWN";
}

struct StateExploreOptions {
    core::u64                   seed                   = 20261227ULL;
    core::u32                   num_threads            = 1u;
    core::u32                   max_depth              = 32u;
    core::u32                   max_unique_states      = 200000u;
    core::u32                   max_frontier_per_level = 65536u;
    // 0 = graph-exact inescapable closed-trap detection only (no false positives on long winnable puzzles);
    // >0 additionally flags states unable to reach a goal or new L3/outcome milestone within H steps.
    core::u32                   deadlock_horizon       = 0u;
    core::u32                   target_outcome_id      = 0u;
    core::u64                   target_l3_mask         = 0ULL;
    bool                        target_exec_finished   = true;
    bool                        detect_invariants      = true;
    bool                        detect_softlocks       = true;
    bool                        detect_target          = true;
    bool                        stop_on_invariant      = false;
    bool                        stop_on_target         = false;
    StateDedupMode              dedup_mode             = StateDedupMode::CowMerkle;
    std::vector<StateByteRange> ignore_byte_ranges;
    std::vector<ExploreAction>  action_space;
    std::vector<core::u8>       config_bytes;
    std::vector<core::u8>       data_pack_bytes;

    // Optional C++ predicates (nullptr => use ABI v3 outcome_id / l3_mask / exec_state rules).
    std::function<bool(const void* state, core::usize state_bytes, const AeStepSummaryV3& summary)>
        custom_target_predicate;
};

struct ExploreFinding {
    ExploreFindingKind          kind                = ExploreFindingKind::InvariantViolation;
    core::u32                   depth               = 0u;
    core::u32                   node_id             = 0u;
    core::u64                   state_hash_64       = 0u;
    core::u64                   merkle_root_64      = 0u;
    core::u32                   outcome_id          = 0u;
    core::u32                   exec_state          = 0u;
    core::u32                   trap_component_size = 0u;
    std::string                 detail;
    std::vector<core::u32>      action_path;
    std::vector<AeInputEventV3> counterexample_events;
    std::vector<core::u8>       counterexample_payload;
};

struct ExploreLevelStats {
    core::u32 depth                 = 0u;
    core::u32 frontier_size         = 0u;
    core::u64 transitions_evaluated = 0u;
    core::u64 new_unique_states     = 0u;
    core::u64 pruned_duplicates     = 0u;
    core::u64 level_frontier_hash   = 0u;
};

struct StateExploreResult {
    bool                           ok                        = false;
    std::string                    error_message;
    core::u32                      num_threads               = 1u;
    core::u32                      max_depth_reached         = 0u;
    core::u64                      unique_states_visited     = 0u;
    core::u64                      total_transitions         = 0u;
    core::u64                      duplicates_pruned         = 0u;
    core::u64                      cow_peak_active_snapshots = 0u;
    core::u64                      cow_total_allocated_bytes = 0u;
    core::u64                      aggregate_frontier_hash   = 0u;
    double                         elapsed_ms                = 0.0;
    double                         states_per_sec            = 0.0;
    bool                           exhausted_state_space     = false;
    bool                           hit_state_limit           = false;
    bool                           hit_frontier_limit        = false;
    bool                           found_invariant_violation = false;
    bool                           found_softlock            = false;
    bool                           found_target              = false;
    std::vector<ExploreFinding>    findings;
    std::vector<ExploreLevelStats> levels;
};

class StateSpaceExplorer {
public:
    // Executes level-synchronous deterministic BFS on any ABI v3 game plugin.
    // Produces 0-bit identical unique_states_visited, aggregate_frontier_hash, and findings
    // regardless of opts.num_threads (1T == 8T == 16T).
    [[nodiscard]] static StateExploreResult explore(const AeGameV3* api, const StateExploreOptions& opts);

    // Helper: build default action space [noop, action 1..N] when caller does not specify custom actions.
    [[nodiscard]] static std::vector<ExploreAction> buildDefaultActionSpace(core::u32 action_count,
                                                                            bool include_noop = false);
};

} // namespace ae::sim
