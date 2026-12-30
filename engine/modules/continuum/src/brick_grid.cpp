// engine/modules/continuum/src/brick_grid.cpp
#include "ae/continuum/brick_grid.hpp"

#include <algorithm>
#include <cstring>

namespace ae::continuum {

void BrickGrid::init(const BrickPoolConfig& cfg) {
    cfg_ = cfg;
    if (cfg_.max_active_bricks == 0u) {
        cfg_.max_active_bricks = 1u;
    }
    if (cfg_.cell_size_m <= 0.0f) {
        cfg_.cell_size_m = 0.125f;
    }
    if (cfg_.dormant_idle_ticks == 0u) {
        cfg_.dormant_idle_ticks = 1u;
    }
    meta_.assign(cfg_.max_active_bricks, BrickMeta{});
    ordered_.assign(cfg_.max_active_bricks, MortonEntry{});
    count_         = 0u;
    active_count_  = 0u;
    dormant_count_ = 0u;
}

void BrickGrid::clear() noexcept {
    for (u32 i = 0u; i < count_; ++i) {
        meta_[i] = BrickMeta{};
        ordered_[i] = MortonEntry{};
    }
    count_         = 0u;
    active_count_  = 0u;
    dormant_count_ = 0u;
}

i32 BrickGrid::find_slot_by_morton(u64 morton) const noexcept {
    u32 lo = 0u;
    u32 hi = count_;
    while (lo < hi) {
        const u32 mid = lo + ((hi - lo) >> 1u);
        const u64 mv  = ordered_[mid].morton;
        if (mv < morton) {
            lo = mid + 1u;
        } else if (mv > morton) {
            hi = mid;
        } else {
            return static_cast<i32>(ordered_[mid].slot);
        }
    }
    return -1;
}

i32 BrickGrid::find_slot(i32 bx, i32 by, i32 bz) const noexcept {
    if (bx < kBrickCoordMin || bx > kBrickCoordMax ||
        by < kBrickCoordMin || by > kBrickCoordMax ||
        bz < kBrickCoordMin || bz > kBrickCoordMax) {
        return -1;
    }
    return find_slot_by_morton(encode_morton64(bx, by, bz));
}

i32 BrickGrid::allocate_brick(i32 bx, i32 by, i32 bz, bool* out_created) noexcept {
    if (out_created) *out_created = false;
    if (bx < kBrickCoordMin || bx > kBrickCoordMax ||
        by < kBrickCoordMin || by > kBrickCoordMax ||
        bz < kBrickCoordMin || bz > kBrickCoordMax) {
        return -1;
    }
    const u64 code = encode_morton64(bx, by, bz);

    // Binary search for insertion point in ordered_[0..count_)
    u32 lo = 0u;
    u32 hi = count_;
    while (lo < hi) {
        const u32 mid = lo + ((hi - lo) >> 1u);
        const u64 mv  = ordered_[mid].morton;
        if (mv < code) {
            lo = mid + 1u;
        } else if (mv > code) {
            hi = mid;
        } else {
            return static_cast<i32>(ordered_[mid].slot);
        }
    }

    if (count_ >= cfg_.max_active_bricks) {
        return -1; // ActiveBrickCap reached — zero heap allocation!
    }

    const u32 slot = count_;
    // Shift ordered_[lo..count_) right by 1 inside pre-allocated array (zero heap alloc)
    if (lo < count_) {
        std::memmove(&ordered_[lo + 1u], &ordered_[lo],
                     static_cast<usize>(count_ - lo) * sizeof(MortonEntry));
    }
    ordered_[lo] = MortonEntry{code, slot, 0u};
    ++count_;

    BrickMeta& m = meta_[slot];
    m = BrickMeta{};
    m.morton      = code;
    m.bx          = bx;
    m.by          = by;
    m.bz          = bz;
    m.state       = static_cast<u32>(BrickState::Active);
    m.idle_ticks  = 0u;
    m.dirty_epoch = 1u;
    ++active_count_;

    link_neighbors_for_slot(slot);
    if (out_created) *out_created = true;
    return static_cast<i32>(slot);
}

void BrickGrid::link_neighbors_for_slot(u32 slot) noexcept {
    BrickMeta& m = meta_[slot];
    for (u32 idx26 = 0u; idx26 < 26u; ++idx26) {
        i32 dx = 0, dy = 0, dz = 0;
        nbr26_offset(idx26, dx, dy, dz);
        const i32 nb = find_slot(m.bx + dx, m.by + dy, m.bz + dz);
        m.nbr26[idx26] = nb;
        if (nb >= 0) {
            meta_[static_cast<u32>(nb)].nbr26[nbr26_opposite(idx26)] = static_cast<i32>(slot);
        }
    }
    for (u32 f = 0u; f < 6u; ++f) {
        const i32 nb = find_slot(m.bx + kFaceDx[f], m.by + kFaceDy[f], m.bz + kFaceDz[f]);
        m.nbr6[f] = nb;
        if (nb >= 0) {
            meta_[static_cast<u32>(nb)].nbr6[kFaceOpposite[f]] = static_cast<i32>(slot);
        }
    }
}

void BrickGrid::set_seam_neighbor(i32 slot, u32 face6, i32 target_slot) noexcept {
    if (slot < 0 || static_cast<u32>(slot) >= count_ || face6 >= 6u) return;
    if (target_slot >= 0 && static_cast<u32>(target_slot) >= count_) return;
    meta_[static_cast<u32>(slot)].nbr6[face6] = target_slot;
    const u32 idx26 = nbr26_index(kFaceDx[face6], kFaceDy[face6], kFaceDz[face6]);
    meta_[static_cast<u32>(slot)].nbr26[idx26] = target_slot;
}

void BrickGrid::wake_brick(i32 slot, bool wake_neighbors, bool use_26) noexcept {
    if (slot < 0 || static_cast<u32>(slot) >= count_) return;
    auto wake_one = [this](i32 s) noexcept {
        if (s < 0 || static_cast<u32>(s) >= count_) return;
        BrickMeta& bm = meta_[static_cast<u32>(s)];
        if (bm.state == static_cast<u32>(BrickState::Dormant)) {
            bm.state = static_cast<u32>(BrickState::Active);
            if (dormant_count_ > 0u) --dormant_count_;
            ++active_count_;
        }
        bm.idle_ticks   = 0u;
        bm.wake_pending = 0u;
    };

    wake_one(slot);
    if (wake_neighbors) {
        const BrickMeta& bm = meta_[static_cast<u32>(slot)];
        if (use_26) {
            for (u32 k = 0u; k < 26u; ++k) {
                wake_one(bm.nbr26[k]);
            }
        } else {
            for (u32 f = 0u; f < 6u; ++f) {
                wake_one(bm.nbr6[f]);
            }
        }
    }
}

void BrickGrid::reconcile_hibernation(const f32* brick_max_delta,
                                      const u8*  brick_boundary_mask,
                                      bool       wake_26_neighbors,
                                      u32*       out_newly_dormant,
                                      u32&       out_newly_dormant_count) noexcept {
    out_newly_dormant_count = 0u;
    const f32 eps = cfg_.activity_epsilon;

    // Pass 1: Active bricks propagate wake stimuli to neighbors and update idle counters
    for (u32 oi = 0u; oi < count_; ++oi) {
        const u32 slot = ordered_[oi].slot;
        BrickMeta& bm  = meta_[slot];
        if (bm.state != static_cast<u32>(BrickState::Active)) continue;

        const f32 delta = brick_max_delta ? brick_max_delta[slot] : 0.0f;
        const u8  bmask = brick_boundary_mask ? brick_boundary_mask[slot] : 0u;

        if (delta > eps || bmask != 0u || bm.forced_active != 0u) {
            bm.idle_ticks = 0u;
            // Wake adjacent dormant bricks whenever this brick has active change or boundary flux
            if (delta > eps || bmask != 0u) {
                if (wake_26_neighbors) {
                    for (u32 k = 0u; k < 26u; ++k) {
                        const i32 nb = bm.nbr26[k];
                        if (nb >= 0 && meta_[static_cast<u32>(nb)].state == static_cast<u32>(BrickState::Dormant)) {
                            meta_[static_cast<u32>(nb)].wake_pending = 1u;
                        }
                    }
                } else {
                    for (u32 f = 0u; f < 6u; ++f) {
                        const i32 nb = bm.nbr6[f];
                        if (nb >= 0 && meta_[static_cast<u32>(nb)].state == static_cast<u32>(BrickState::Dormant)) {
                            if (bmask == 0u || ((bmask & static_cast<u8>(1u << f)) != 0u)) {
                                meta_[static_cast<u32>(nb)].wake_pending = 1u;
                            }
                        }
                    }
                }
            }
        } else {
            ++bm.idle_ticks;
        }
    }

    // Pass 2: Commit Active->Dormant and Dormant->Active transitions in deterministic Morton order
    for (u32 oi = 0u; oi < count_; ++oi) {
        const u32 slot = ordered_[oi].slot;
        BrickMeta& bm  = meta_[slot];
        if (bm.state == static_cast<u32>(BrickState::Dormant)) {
            if (bm.wake_pending != 0u) {
                bm.state        = static_cast<u32>(BrickState::Active);
                bm.idle_ticks   = 0u;
                bm.wake_pending = 0u;
            }
        } else if (bm.state == static_cast<u32>(BrickState::Active)) {
            if (bm.idle_ticks >= cfg_.dormant_idle_ticks && bm.forced_active == 0u && bm.wake_pending == 0u) {
                bm.state = static_cast<u32>(BrickState::Dormant);
                if (out_newly_dormant) {
                    out_newly_dormant[out_newly_dormant_count++] = slot;
                }
            }
            bm.wake_pending = 0u;
        }
    }

    recount_states();
}

void BrickGrid::recount_states() noexcept {
    u32 act = 0u;
    u32 dor = 0u;
    for (u32 oi = 0u; oi < count_; ++oi) {
        const u32 st = meta_[ordered_[oi].slot].state;
        if (st == static_cast<u32>(BrickState::Active)) ++act;
        else if (st == static_cast<u32>(BrickState::Dormant)) ++dor;
    }
    active_count_  = act;
    dormant_count_ = dor;
}

u64 BrickGrid::topology_hash() const noexcept {
    DetHasher64 h;
    h.mix_u32(count_);
    h.mix_u32(active_count_);
    h.mix_u32(dormant_count_);
    for (u32 oi = 0u; oi < count_; ++oi) {
        const u32 slot = ordered_[oi].slot;
        const BrickMeta& bm = meta_[slot];
        h.mix_u64(bm.morton);
        h.mix_u32(bm.state);
        // Include canonical 6-face neighbor connectivity (Morton coords, slot-index independent)
        // so periodic/seam boundary conditions are strictly distinguished in state_hash.
        for (u32 f = 0u; f < 6u; ++f) {
            const i32 nb = bm.nbr6[f];
            if (nb >= 0 && static_cast<u32>(nb) < count_) {
                h.mix_u32(1u);
                h.mix_u64(meta_[static_cast<u32>(nb)].morton);
            } else {
                h.mix_u32(0u);
                h.mix_u64(0ULL);
            }
        }
    }
    return h.h;
}

} // namespace ae::continuum
