#pragma once
// Explicit Little-Endian FlatSnapshot + Rollback Ring Buffer (P0-03).
// Never reads or hashes struct padding bytes; atomic failure preservation on restore.

#include "ae/core/hash.hpp"
#include "ae/core/le_codec.hpp"
#include "ae/core/types.hpp"
#include "ae/sim/world_view.hpp"
#include <vector>

namespace ae::sim {

inline constexpr core::u32 kSnapshotMagic   = 0xAE51A902u;
inline constexpr core::u32 kSnapshotVersion = 2u;

struct LayerASnapshot {
    core::u32 magic      = 0;
    core::u32 version    = 0;
    core::u64 tick       = 0;
    core::u64 byte_size  = 0;
    core::u64 xxh3_hash  = 0;
    core::u64 fnv1a_hash = 0;
    std::vector<core::u8> payload;

    bool save_verified(const LayerAWorld& state, core::u64 current_tick) {
        if (!state.valid_entity_count() || current_tick != state.tick) {
            magic      = 0u;
            version    = 0u;
            tick       = 0u;
            byte_size  = 0u;
            xxh3_hash  = 0u;
            fnv1a_hash = 0u;
            payload.clear();
            return false;
        }
        std::vector<core::u8> staged;
        staged.reserve(4096);
        core::LeWriter w(staged);
        if (!state.serialize_state_le_checked(w, true)) {
            magic      = 0u;
            version    = 0u;
            tick       = 0u;
            byte_size  = 0u;
            xxh3_hash  = 0u;
            fnv1a_hash = 0u;
            payload.clear();
            return false;
        }

        payload    = std::move(staged);
        magic      = kSnapshotMagic;
        version    = kSnapshotVersion;
        tick       = current_tick;
        byte_size  = payload.size();
        xxh3_hash  = core::xxh3_64(payload.data(), payload.size(), current_tick);
        fnv1a_hash = core::fnv1a64(payload.data(), payload.size());
        return true;
    }

    // Atomic restore: validates header, length, dual hashes, exact EOF, and tick == state.tick before touching out_state.
    [[nodiscard]] bool restore_verified(LayerAWorld& out_state) const noexcept {
        if (magic != kSnapshotMagic || version != kSnapshotVersion) return false;
        if (byte_size != payload.size() || payload.empty()) return false;
        if (core::xxh3_64(payload.data(), payload.size(), tick) != xxh3_hash) return false;
        if (core::fnv1a64(payload.data(), payload.size()) != fnv1a_hash) return false;

        LayerAWorld staged{};
        core::LeReader r(payload.data(), payload.size());
        if (!staged.deserialize_state_le(r, true)) return false;
        if (staged.tick != tick) return false;
        out_state = staged;
        return true;
    }
};

template <core::usize Capacity>
class LayerASnapshotRing {
    static_assert((Capacity & (Capacity - 1)) == 0 && Capacity >= 2, "Capacity must be a power of 2");

public:
    void clear() noexcept { count_ = 0; write_idx_ = 0; }

    bool push_verified(const LayerAWorld& state, core::u64 tick) {
        LayerASnapshot staged{};
        if (!staged.save_verified(state, tick)) return false;
        slots_[write_idx_] = std::move(staged);
        write_idx_ = (write_idx_ + 1) & (Capacity - 1);
        if (count_ < Capacity) ++count_;
        return true;
    }

    [[nodiscard]] const LayerASnapshot* find_tick(core::u64 tick) const noexcept {
        for (core::usize i = 0; i < count_; ++i) {
            const core::usize idx = (write_idx_ + Capacity - 1 - i) & (Capacity - 1);
            if (slots_[idx].tick == tick) return &slots_[idx];
        }
        return nullptr;
    }

    [[nodiscard]] core::usize size() const noexcept { return count_; }

private:
    LayerASnapshot slots_[Capacity]{};
    core::usize write_idx_ = 0;
    core::usize count_     = 0;
};

} // namespace ae::sim
