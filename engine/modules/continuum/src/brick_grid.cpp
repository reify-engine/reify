// engine/modules/continuum/src/brick_grid.cpp
#include "ae/continuum/brick_grid.hpp"

#include <algorithm>
#include <cstring>

namespace ae::continuum {

namespace {

inline constexpr u32 kBrickGridSnapMagic   = 0x47424541u; // "AEBG" little-endian
inline constexpr u32 kBrickGridSnapVersion = 1u;

void appendU32Le(std::vector<u8>& dst, u32 v) {
    dst.push_back(static_cast<u8>(v & 0xFFu));
    dst.push_back(static_cast<u8>((v >> 8u) & 0xFFu));
    dst.push_back(static_cast<u8>((v >> 16u) & 0xFFu));
    dst.push_back(static_cast<u8>((v >> 24u) & 0xFFu));
}

void appendI32Le(std::vector<u8>& dst, i32 v) {
    appendU32Le(dst, std::bit_cast<u32>(v));
}

void appendU64Le(std::vector<u8>& dst, u64 v) {
    appendU32Le(dst, static_cast<u32>(v & 0xFFFFFFFFULL));
    appendU32Le(dst, static_cast<u32>(v >> 32u));
}

bool readU32Le(const u8* data, usize len, usize& cursor, u32& out) noexcept {
    if (cursor > len || len - cursor < 4u) return false;
    out = static_cast<u32>(data[cursor + 0u]) |
          (static_cast<u32>(data[cursor + 1u]) << 8u) |
          (static_cast<u32>(data[cursor + 2u]) << 16u) |
          (static_cast<u32>(data[cursor + 3u]) << 24u);
    cursor += 4u;
    return true;
}

bool readI32Le(const u8* data, usize len, usize& cursor, i32& out) noexcept {
    u32 raw = 0u;
    if (!readU32Le(data, len, cursor, raw)) return false;
    out = std::bit_cast<i32>(raw);
    return true;
}

bool readU64Le(const u8* data, usize len, usize& cursor, u64& out) noexcept {
    u32 lo = 0u, hi = 0u;
    if (!readU32Le(data, len, cursor, lo) || !readU32Le(data, len, cursor, hi)) return false;
    out = static_cast<u64>(lo) | (static_cast<u64>(hi) << 32u);
    return true;
}

u64 hashBytesCanonical(const u8* data, usize len) noexcept {
    DetHasher64 h;
    h.mix_u64(static_cast<u64>(len));
    usize i = 0u;
    while (i + 4u <= len) {
        const u32 w = static_cast<u32>(data[i + 0u]) |
                      (static_cast<u32>(data[i + 1u]) << 8u) |
                      (static_cast<u32>(data[i + 2u]) << 16u) |
                      (static_cast<u32>(data[i + 3u]) << 24u);
        h.mix_u32(w);
        i += 4u;
    }
    while (i < len) {
        h.mix_u32(static_cast<u32>(data[i++]));
    }
    return h.h;
}

} // namespace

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
    // Derive active/dormant counts directly from canonical per-brick state so topology_hash()
    // never depends on lazily updated cached counters.
    u32 act = 0u;
    u32 dor = 0u;
    for (u32 oi = 0u; oi < count_; ++oi) {
        const u32 st = meta_[ordered_[oi].slot].state;
        if (st == static_cast<u32>(BrickState::Active)) ++act;
        else if (st == static_cast<u32>(BrickState::Dormant)) ++dor;
    }

    DetHasher64 h;
    h.mix_u32(count_);
    h.mix_u32(act);
    h.mix_u32(dor);
    for (u32 oi = 0u; oi < count_; ++oi) {
        const u32 slot = ordered_[oi].slot;
        const BrickMeta& bm = meta_[slot];
        h.mix_u64(bm.morton);
        h.mix_u32(bm.state);
        h.mix_u32(bm.idle_ticks);
        h.mix_u32(bm.wake_pending);
        h.mix_u32(bm.forced_active);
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

bool BrickGrid::save_snapshot(std::vector<u8>& out_bytes) const {
    out_bytes.clear();
    if (cfg_.max_active_bricks == 0u || count_ > cfg_.max_active_bricks ||
        meta_.size() < count_ || ordered_.size() < count_) {
        return false;
    }

    // Build slot -> canonical Morton-order index mapping so snapshot bytes are slot-order independent.
    std::vector<i32> slot_to_order(meta_.size(), -1);
    for (u32 oi = 0u; oi < count_; ++oi) {
        const u32 slot = ordered_[oi].slot;
        if (slot >= count_) return false;
        slot_to_order[slot] = static_cast<i32>(oi);
    }

    constexpr usize kHeaderBytes = 28u;
    constexpr usize kBrickBytes  = (3u + 5u + 6u + 26u) * 4u; // 160 B per brick
    out_bytes.reserve(kHeaderBytes + static_cast<usize>(count_) * kBrickBytes + 8u);

    appendU32Le(out_bytes, kBrickGridSnapMagic);
    appendU32Le(out_bytes, kBrickGridSnapVersion);
    appendU32Le(out_bytes, cfg_.max_active_bricks);
    appendU32Le(out_bytes, std::bit_cast<u32>(cfg_.cell_size_m));
    appendU32Le(out_bytes, cfg_.dormant_idle_ticks);
    appendU32Le(out_bytes, std::bit_cast<u32>(cfg_.activity_epsilon));
    appendU32Le(out_bytes, count_);

    auto remap_nbr = [&](i32 nb) noexcept -> i32 {
        if (nb < 0 || static_cast<u32>(nb) >= count_) return -1;
        return slot_to_order[static_cast<u32>(nb)];
    };

    for (u32 oi = 0u; oi < count_; ++oi) {
        const u32 slot = ordered_[oi].slot;
        const BrickMeta& bm = meta_[slot];
        appendI32Le(out_bytes, bm.bx);
        appendI32Le(out_bytes, bm.by);
        appendI32Le(out_bytes, bm.bz);
        appendU32Le(out_bytes, bm.state);
        appendU32Le(out_bytes, bm.idle_ticks);
        appendU32Le(out_bytes, bm.dirty_epoch);
        appendU32Le(out_bytes, bm.wake_pending);
        appendU32Le(out_bytes, bm.forced_active);
        for (u32 f = 0u; f < 6u; ++f) {
            appendI32Le(out_bytes, remap_nbr(bm.nbr6[f]));
        }
        for (u32 k = 0u; k < 26u; ++k) {
            appendI32Le(out_bytes, remap_nbr(bm.nbr26[k]));
        }
    }

    const u64 checksum = hashBytesCanonical(out_bytes.data(), out_bytes.size());
    appendU64Le(out_bytes, checksum);
    return true;
}

bool BrickGrid::load_snapshot(const u8* data, usize len) {
    constexpr usize kHeaderBytes = 28u;
    constexpr usize kBrickBytes  = (3u + 5u + 6u + 26u) * 4u;
    if (data == nullptr || len < kHeaderBytes + 8u) return false;

    const usize payload_len = len - 8u;
    usize tail_cursor = payload_len;
    u64 want_checksum = 0ULL;
    if (!readU64Le(data, len, tail_cursor, want_checksum)) return false;
    if (hashBytesCanonical(data, payload_len) != want_checksum) return false;

    usize cursor = 0u;
    u32 magic = 0u, version = 0u;
    u32 max_bricks = 0u, cell_bits = 0u, dorm_ticks = 0u, eps_bits = 0u, count = 0u;
    if (!readU32Le(data, payload_len, cursor, magic) ||
        !readU32Le(data, payload_len, cursor, version) ||
        !readU32Le(data, payload_len, cursor, max_bricks) ||
        !readU32Le(data, payload_len, cursor, cell_bits) ||
        !readU32Le(data, payload_len, cursor, dorm_ticks) ||
        !readU32Le(data, payload_len, cursor, eps_bits) ||
        !readU32Le(data, payload_len, cursor, count)) {
        return false;
    }

    if (magic != kBrickGridSnapMagic || version != kBrickGridSnapVersion) return false;
    if (max_bricks == 0u || count > max_bricks || dorm_ticks == 0u) return false;

    const f32 cell_size_m = std::bit_cast<f32>(cell_bits);
    const f32 activity_eps = std::bit_cast<f32>(eps_bits);
    if (!ae::core::is_finite_f32(cell_size_m) || cell_size_m <= 0.0f ||
        !ae::core::is_finite_f32(activity_eps) || activity_eps < 0.0f) {
        return false;
    }

    const usize remaining = payload_len - cursor;
    if (static_cast<u64>(count) > static_cast<u64>(remaining / kBrickBytes) ||
        remaining != static_cast<usize>(count) * kBrickBytes) {
        return false;
    }

    BrickPoolConfig cfg{};
    cfg.max_active_bricks  = max_bricks;
    cfg.cell_size_m        = cell_size_m;
    cfg.dormant_idle_ticks = dorm_ticks;
    cfg.activity_epsilon   = activity_eps;

    BrickGrid tmp;
    tmp.init(cfg);
    tmp.count_ = count;

    for (u32 oi = 0u; oi < count; ++oi) {
        BrickMeta& bm = tmp.meta_[oi];
        bm = BrickMeta{};
        if (!readI32Le(data, payload_len, cursor, bm.bx) ||
            !readI32Le(data, payload_len, cursor, bm.by) ||
            !readI32Le(data, payload_len, cursor, bm.bz) ||
            !readU32Le(data, payload_len, cursor, bm.state) ||
            !readU32Le(data, payload_len, cursor, bm.idle_ticks) ||
            !readU32Le(data, payload_len, cursor, bm.dirty_epoch) ||
            !readU32Le(data, payload_len, cursor, bm.wake_pending) ||
            !readU32Le(data, payload_len, cursor, bm.forced_active)) {
            return false;
        }
        if (bm.bx < kBrickCoordMin || bm.bx > kBrickCoordMax ||
            bm.by < kBrickCoordMin || bm.by > kBrickCoordMax ||
            bm.bz < kBrickCoordMin || bm.bz > kBrickCoordMax) {
            return false;
        }
        if (bm.state > static_cast<u32>(BrickState::Dormant)) return false;

        bm.morton = encode_morton64(bm.bx, bm.by, bm.bz);
        if (oi > 0u && bm.morton <= tmp.ordered_[oi - 1u].morton) {
            return false; // Must be strictly ascending Morton order
        }
        tmp.ordered_[oi] = MortonEntry{bm.morton, oi, 0u};

        for (u32 f = 0u; f < 6u; ++f) {
            i32 nb = -1;
            if (!readI32Le(data, payload_len, cursor, nb)) return false;
            if (nb < -1 || (nb >= 0 && static_cast<u32>(nb) >= count)) return false;
            bm.nbr6[f] = nb;
        }
        for (u32 k = 0u; k < 26u; ++k) {
            i32 nb = -1;
            if (!readI32Le(data, payload_len, cursor, nb)) return false;
            if (nb < -1 || (nb >= 0 && static_cast<u32>(nb) >= count)) return false;
            bm.nbr26[k] = nb;
        }
    }

    if (cursor != payload_len) return false;
    tmp.recount_states();
    *this = std::move(tmp);
    return true;
}

} // namespace ae::continuum
