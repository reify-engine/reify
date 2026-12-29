#pragma once
// include/ae/sim/v3_branch_pool.hpp — Deterministic ABI v3 Snapshot Container & Parallel Branching Worker Pool.
// Guarantees:
//   - 0-bit thread-count invariance (1T == 8T == 32T) via deterministic per-item seed derivation
//     and strict index-order XXH3-64 reduction.
//   - Zero libm calls, zero game-specific vocabulary, zero implicit padding on POD structs.

#include "ae/core/hash.hpp"
#include "ae/core/prng.hpp"
#include "ae/core/thread_pool.hpp"
#include "ae/core/types.hpp"

#include <cstddef>
#include <cstdint>
#include <functional>
#include <vector>

namespace ae::sim {

inline constexpr core::u32 kV3SnapshotBlobMagic   = 0xAE535633u; // "AESV3"
inline constexpr core::u32 kV3SnapshotBlobVersion = 1u;
inline constexpr core::u32 kV3BranchPoolMaxThreads = 64u;

// Immutable verified snapshot header (32 bytes, zero implicit padding).
struct V3SnapshotBlobHeader {
    core::u32 magic          = 0u;
    core::u32 format_version = 0u;
    core::u32 schema_version = 0u;
    core::u32 _pad0          = 0u;
    core::u64 tick           = 0u;
    core::u64 payload_xxh3   = 0u;
};
AE_ASSERT_DETERMINISTIC_POD(V3SnapshotBlobHeader);
static_assert(sizeof(V3SnapshotBlobHeader) == 32, "V3SnapshotBlobHeader must be 32B with zero implicit padding");

// Verified snapshot blob captured from an ABI v3 plugin via save_state().
struct V3SnapshotBlob {
    V3SnapshotBlobHeader  header{};
    std::vector<core::u8> payload;

    void seal(core::u32 schema_version, core::u64 tick, const core::u8* bytes, core::usize len) {
        payload.assign(bytes, bytes + len);
        header.magic          = kV3SnapshotBlobMagic;
        header.format_version = kV3SnapshotBlobVersion;
        header.schema_version = schema_version;
        header._pad0          = 0u;
        header.tick           = tick;
        header.payload_xxh3   = payload.empty()
            ? 0ULL
            : core::xxh3_64(payload.data(), payload.size(), tick ^ 0x5633534E41505348ULL);
    }

    [[nodiscard]] bool verify() const noexcept {
        if (header.magic != kV3SnapshotBlobMagic || header.format_version != kV3SnapshotBlobVersion) {
            return false;
        }
        if (payload.empty()) return false;
        const core::u64 got = core::xxh3_64(payload.data(), payload.size(),
                                            header.tick ^ 0x5633534E41505348ULL);
        return got == header.payload_xxh3;
    }

    [[nodiscard]] core::usize size() const noexcept { return payload.size(); }
    [[nodiscard]] const core::u8* data() const noexcept { return payload.data(); }
};

// Pure deterministic per-branch / per-run seed derivation (invariant to thread count & scheduling).
[[nodiscard]] core::u64 derive_branch_seed(core::u64 master_seed, core::u64 branch_index) noexcept;

// Strict index-order XXH3-64 reduction over per-item hashes (1T == 8T == 32T 0-bit identical).
// Checked variant distinguishes null non-empty spans (returns false) from intentional empty spans (count == 0).
[[nodiscard]] bool fold_ordered_xxh3_checked(const core::u64* item_hashes,
                                             core::usize count,
                                             core::u64& out_hash,
                                             core::u64 seed = 0x523341464F4C4431ULL) noexcept;
[[nodiscard]] core::u64 fold_ordered_xxh3(const core::u64* item_hashes,
                                          core::usize count,
                                          core::u64 seed = 0x523341464F4C4431ULL) noexcept;

// Clamps requested thread count to [1, min(kV3BranchPoolMaxThreads, max(1, count))].
[[nodiscard]] core::u32 clamp_branch_threads(core::u32 requested_threads, core::usize item_count) noexcept;

// Executes `worker_fn(worker_id, next_item_fn)` across `eff_threads` threads where
// `next_item_fn()` yields unique item indices in `[0, item_count)` (returns `item_count` when done).
// Each worker can maintain thread-local state (e.g. its own ABI v3 AlignedStateBuffer) across items.
void execute_branch_workers(core::u32 requested_threads,
                            core::usize item_count,
                            const std::function<void(core::u32 worker_id,
                                                     const std::function<bool(core::usize&)>& next_item)>& worker_fn);

// Convenience template for thread-local per-worker context + per-item body.
// Dispatches through the persistent work-stealing DeterministicThreadPool (0 OS threads spawned per wave).
template <typename WorkerStateFactory, typename ItemFn>
void parallel_for_branch_items(core::u32 requested_threads,
                               core::usize item_count,
                               WorkerStateFactory&& make_worker_state,
                               ItemFn&& item_fn) {
    if (item_count == 0u) return;
    const core::u32 eff = clamp_branch_threads(requested_threads, item_count);
    if (eff <= 1u) {
        auto state = make_worker_state(0u);
        for (core::usize i = 0; i < item_count; ++i) {
            item_fn(state, i);
        }
        return;
    }

    auto& pool = core::shared_deterministic_pool(eff);
    pool.parallel_for_workers(
        item_count,
        eff,
        [&](core::u32 w, const std::function<bool(core::usize&)>& next_item) {
            auto state = make_worker_state(w);
            core::usize idx = 0u;
            while (next_item(idx)) {
                item_fn(state, idx);
            }
        });
}

} // namespace ae::sim
