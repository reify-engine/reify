#include "ae/sim/v3_branch_pool.hpp"

#include <exception>

namespace ae::sim {

core::u64 derive_branch_seed(core::u64 master_seed, core::u64 branch_index) noexcept {
    const core::u64 mixed = master_seed ^
                            ((branch_index + 1ULL) * 0x9E3779B97F4A7C15ULL);
    core::SplitMix64 sm(mixed == 0ULL ? 0x243F6A8885A308D3ULL : mixed);
    const core::u64 out = sm.next_u64();
    return (out == 0ULL) ? 1ULL : out;
}

bool fold_ordered_xxh3_checked(const core::u64* item_hashes,
                               core::usize count,
                               core::u64& out_hash,
                               core::u64 seed) noexcept {
    if (count > 0u && item_hashes == nullptr) {
        out_hash = 0ULL;
        return false;
    }
    if (count == 0u) {
        out_hash = core::xxh3_64(&seed, sizeof(seed), seed);
        return true;
    }
    // Explicit Little-Endian serialization of each 64-bit hash in strict index order 0..count-1.
    std::vector<core::u8> le_bytes(count * 8u, 0u);
    for (core::usize i = 0; i < count; ++i) {
        const core::u64 h = item_hashes[i];
        const core::usize off = i * 8u;
        for (int b = 0; b < 8; ++b) {
            le_bytes[off + static_cast<core::usize>(b)] =
                static_cast<core::u8>((h >> (b * 8)) & 0xFFu);
        }
    }
    out_hash = core::xxh3_64(le_bytes.data(), le_bytes.size(), seed);
    return true;
}

core::u64 fold_ordered_xxh3(const core::u64* item_hashes,
                            core::usize count,
                            core::u64 seed) noexcept {
    core::u64 out = 0ULL;
    if (!fold_ordered_xxh3_checked(item_hashes, count, out, seed)) {
        return 0ULL;
    }
    return out;
}

core::u32 clamp_branch_threads(core::u32 requested_threads, core::usize item_count) noexcept {
    if (item_count == 0u) return 1u;
    core::u32 t = (requested_threads == 0u) ? 1u : requested_threads;
    if (t > kV3BranchPoolMaxThreads) t = kV3BranchPoolMaxThreads;
    if (static_cast<core::usize>(t) > item_count) {
        t = static_cast<core::u32>(item_count);
    }
    return t;
}

void execute_branch_workers(core::u32 requested_threads,
                            core::usize item_count,
                            const std::function<void(core::u32 worker_id,
                                                     const std::function<bool(core::usize&)>& next_item)>& worker_fn) {
    if (item_count == 0u) return;
    const core::u32 eff = clamp_branch_threads(requested_threads, item_count);
    if (eff <= 1u) {
        core::usize cursor = 0u;
        const std::function<bool(core::usize&)> next_fn = [&](core::usize& out_idx) -> bool {
            if (cursor >= item_count) return false;
            out_idx = cursor++;
            return true;
        };
        worker_fn(0u, next_fn);
        return;
    }

    auto& pool = core::shared_deterministic_pool(eff);
    pool.parallel_for_workers(item_count, eff, worker_fn);
}

} // namespace ae::sim
