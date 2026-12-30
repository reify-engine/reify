#pragma once
// engine/modules/continuum/include/ae/continuum/brick_grid.hpp
// Unified Morton 8x8x8 Sparse Active Brick Substrate (`ae::continuum`).
//
// Guarantees:
//   - 64-bit signed-coordinate Morton (3D Z-order) encoding (21 bits/axis, +-1,048,575 bricks/axis).
//   - Fixed-capacity slab pool (`max_active_bricks`): ZERO dense 256^3/512^3 allocation, ZERO heap
//     allocation during runtime simulation steps.
//   - Precomputed 6-face and 26-neighbor direct slot indices for O(1) deterministic parallel gather.
//   - Automatic equilibrium hibernation (Active -> Dormant) and neighbor-stimulus wake.
//   - Zero libm calls, zero std::unordered_* iteration, 100% 0-bit parity across 1T == 8T & Clang == GCC.

#include "ae/core/types.hpp"

#include <array>
#include <bit>
#include <cstddef>
#include <cstdint>
#include <vector>

namespace ae::continuum {

using ae::core::f32;
using ae::core::f64;
using ae::core::i16;
using ae::core::i32;
using ae::core::i64;
using ae::core::u8;
using ae::core::u16;
using ae::core::u32;
using ae::core::u64;
using ae::core::usize;

inline constexpr i32 kBrickDim   = 8;
inline constexpr i32 kBrickCells = kBrickDim * kBrickDim * kBrickDim; // 512

// Signed brick coordinate bias for 21-bit unsigned Morton lanes (21 * 3 = 63 bits).
inline constexpr i32 kBrickCoordBias = 1 << 20;        // 1,048,576
inline constexpr i32 kBrickCoordMin  = -kBrickCoordBias;
inline constexpr i32 kBrickCoordMax  = kBrickCoordBias - 1;

// 6-face direction indices: 0=-X, 1=+X, 2=-Y, 3=+Y, 4=-Z, 5=+Z
inline constexpr i32 kFaceDx[6] = {-1, 1, 0, 0, 0, 0};
inline constexpr i32 kFaceDy[6] = {0, 0, -1, 1, 0, 0};
inline constexpr i32 kFaceDz[6] = {0, 0, 0, 0, -1, 1};
inline constexpr u32 kFaceOpposite[6] = {1u, 0u, 3u, 2u, 5u, 4u};

[[nodiscard]] inline constexpr i32 cell_index(i32 lx, i32 ly, i32 lz) noexcept {
    return (lz << 6) | (ly << 3) | lx;
}

[[nodiscard]] inline constexpr i32 floor_div8(i32 v) noexcept {
    // C++23 arithmetic right shift on 64-bit widened signed int: exact floor(v / 8), zero UB on INT32_MIN.
    return static_cast<i32>(static_cast<i64>(v) >> 3);
}

[[nodiscard]] inline constexpr i32 mod8(i32 v) noexcept {
    return static_cast<i32>(static_cast<i64>(v) - (static_cast<i64>(floor_div8(v)) << 3));
}
static_assert(floor_div8(-2147483647 - 1) == -268435456);
static_assert(mod8(-2147483647 - 1) == 0);
static_assert(floor_div8(-1) == -1 && mod8(-1) == 7);

// 21-bit Morton expansion (spreads bits 0..20 to bit positions 0, 3, 6, ..., 60)
[[nodiscard]] inline constexpr u64 expand_bits21(u32 v) noexcept {
    u64 x = static_cast<u64>(v & 0x1FFFFFu);
    x = (x | (x << 32u)) & 0x001F00000000FFFFULL;
    x = (x | (x << 16u)) & 0x001F0000FF0000FFULL;
    x = (x | (x << 8u))  & 0x100F00F00F00F00FULL;
    x = (x | (x << 4u))  & 0x10C30C30C30C30C3ULL;
    x = (x | (x << 2u))  & 0x1249249249249249ULL;
    return x;
}

[[nodiscard]] inline constexpr u32 compact_bits21(u64 x) noexcept {
    x &= 0x1249249249249249ULL;
    x = (x | (x >> 2u))  & 0x10C30C30C30C30C3ULL;
    x = (x | (x >> 4u))  & 0x100F00F00F00F00FULL;
    x = (x | (x >> 8u))  & 0x001F0000FF0000FFULL;
    x = (x | (x >> 16u)) & 0x001F00000000FFFFULL;
    x = (x | (x >> 32u)) & 0x00000000001FFFFFULL;
    return static_cast<u32>(x);
}

[[nodiscard]] inline constexpr u64 encode_morton64(i32 bx, i32 by, i32 bz) noexcept {
    const u32 ux = static_cast<u32>(bx + kBrickCoordBias) & 0x1FFFFFu;
    const u32 uy = static_cast<u32>(by + kBrickCoordBias) & 0x1FFFFFu;
    const u32 uz = static_cast<u32>(bz + kBrickCoordBias) & 0x1FFFFFu;
    return expand_bits21(ux) | (expand_bits21(uy) << 1u) | (expand_bits21(uz) << 2u);
}

inline constexpr void decode_morton64(u64 code, i32& bx, i32& by, i32& bz) noexcept {
    bx = static_cast<i32>(compact_bits21(code))       - kBrickCoordBias;
    by = static_cast<i32>(compact_bits21(code >> 1u)) - kBrickCoordBias;
    bz = static_cast<i32>(compact_bits21(code >> 2u)) - kBrickCoordBias;
}

// Compile-time self-check of 64-bit Morton roundtrip on negative, zero, and positive coordinates
static_assert(encode_morton64(0, 0, 0) != encode_morton64(1, 0, 0));
static_assert(compact_bits21(expand_bits21(0x15A3F7u)) == 0x15A3F7u);
static_assert([]() constexpr {
    i32 x = 0, y = 0, z = 0;
    decode_morton64(encode_morton64(-17, 42, -1023), x, y, z);
    return x == -17 && y == 42 && z == -1023;
}());

// 26-neighbor indexing for (dx, dy, dz) in {-1, 0, +1}^3 \ {(0,0,0)}
[[nodiscard]] inline constexpr u32 nbr26_index(i32 dx, i32 dy, i32 dz) noexcept {
    const u32 raw = static_cast<u32>((dz + 1) * 9 + (dy + 1) * 3 + (dx + 1));
    return (raw < 13u) ? raw : (raw - 1u);
}

[[nodiscard]] inline constexpr u32 nbr26_opposite(u32 idx26) noexcept {
    return 25u - idx26;
}

inline constexpr void nbr26_offset(u32 idx26, i32& dx, i32& dy, i32& dz) noexcept {
    const u32 raw = (idx26 < 13u) ? idx26 : (idx26 + 1u);
    dz = static_cast<i32>(raw / 9u) - 1;
    dy = static_cast<i32>((raw % 9u) / 3u) - 1;
    dx = static_cast<i32>(raw % 3u) - 1;
}

// Canonical bit-exact 64-bit deterministic hasher (canonicalizes -0.0f and NaNs)
struct DetHasher64 {
    u64 h = 0xCBF29CE484222325ULL;

    inline void mix_u32(u32 v) noexcept {
        h ^= static_cast<u64>(v);
        h *= 0x100000001B3ULL;
        h ^= (h >> 33u);
        h *= 0xFF51AFD7ED558CCDULL;
        h ^= (h >> 33u);
    }

    inline void mix_u64(u64 v) noexcept {
        mix_u32(static_cast<u32>(v & 0xFFFFFFFFULL));
        mix_u32(static_cast<u32>(v >> 32u));
    }

    inline void mix_f32(f32 f) noexcept {
        u32 bits = std::bit_cast<u32>(f);
        if (bits == 0x80000000u) {
            bits = 0u; // canonicalize -0.0f -> +0.0f
        } else if ((bits & 0x7FFFFFFFu) > 0x7F800000u) {
            bits = 0x7FC00000u; // canonical quiet NaN
        }
        mix_u32(bits);
    }

    inline void mix_f64(f64 d) noexcept {
        u64 bits = std::bit_cast<u64>(d);
        if (bits == 0x8000000000000000ULL) {
            bits = 0ULL;
        } else if ((bits & 0x7FFFFFFFFFFFFFFFULL) > 0x7FF0000000000000ULL) {
            bits = 0x7FF8000000000000ULL;
        }
        mix_u64(bits);
    }
};

struct BrickCoord {
    i32 x = 0;
    i32 y = 0;
    i32 z = 0;
};
AE_ASSERT_DETERMINISTIC_POD(BrickCoord);
static_assert(sizeof(BrickCoord) == 12);

enum class BrickState : u32 {
    Empty   = 0u,
    Active  = 1u,
    Dormant = 2u,
};

// Fixed-layout 64B-aligned brick metadata stored in pre-allocated slab pool.
struct alignas(64) BrickMeta {
    u64 morton       = 0ULL;
    i32 bx           = 0;
    i32 by           = 0;
    i32 bz           = 0;
    u32 state        = static_cast<u32>(BrickState::Empty);
    u32 idle_ticks   = 0u;
    u32 dirty_epoch  = 0u;
    u32 wake_pending = 0u;
    u32 forced_active = 0u; // non-zero if brick contains boundary source/driver
    i32 nbr6[6]      = {-1, -1, -1, -1, -1, -1};
    i32 nbr26[26]    = {
        -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1,
        -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1
    };
    u32 pad[6]       = {0u, 0u, 0u, 0u, 0u, 0u};
};
AE_ASSERT_DETERMINISTIC_POD(BrickMeta);
static_assert(sizeof(BrickMeta) == 192);
static_assert(sizeof(BrickMeta) % 64 == 0);

struct BrickPoolConfig {
    u32 max_active_bricks  = 1024u;
    f32 cell_size_m        = 0.125f;
    u32 dormant_idle_ticks = 4u;
    f32 activity_epsilon   = 1e-5f;
};

struct MortonEntry {
    u64 morton = 0ULL;
    u32 slot   = 0u;
    u32 pad    = 0u;
};
AE_ASSERT_DETERMINISTIC_POD(MortonEntry);
static_assert(sizeof(MortonEntry) == 16);

// Unified Morton 8x8x8 Sparse Brick Grid.
// All memory is allocated once inside init() up to `max_active_bricks` (ActiveBrickCap).
// All runtime queries, insertions (within cap), hibernation transitions, and neighbor lookups
// perform ZERO heap allocations.
class BrickGrid {
public:
    BrickGrid() = default;

    void init(const BrickPoolConfig& cfg);
    void clear() noexcept;

    [[nodiscard]] const BrickPoolConfig& config() const noexcept { return cfg_; }
    [[nodiscard]] u32 capacity() const noexcept { return cfg_.max_active_bricks; }
    [[nodiscard]] u32 count() const noexcept { return count_; }
    [[nodiscard]] u32 active_count() const noexcept { return active_count_; }
    [[nodiscard]] u32 dormant_count() const noexcept { return dormant_count_; }

    // Deterministic O(log N) binary search in Morton-sorted table. Returns -1 if absent.
    [[nodiscard]] i32 find_slot(i32 bx, i32 by, i32 bz) const noexcept;
    [[nodiscard]] i32 find_slot_by_morton(u64 morton) const noexcept;

    // Allocate brick from fixed-capacity slab pool (zero heap allocations).
    // Returns existing slot if already present, or -1 if capacity is exhausted.
    i32 allocate_brick(i32 bx, i32 by, i32 bz, bool* out_created = nullptr) noexcept;

    // Optional non-Euclidean face seam override (e.g., periodic or portal boundary).
    void set_seam_neighbor(i32 slot, u32 face6, i32 target_slot) noexcept;

    // Wake a dormant brick (and optionally its 6-face or 26 neighbors).
    void wake_brick(i32 slot, bool wake_neighbors = true, bool use_26 = false) noexcept;

    // Deterministic hibernation/wake reconciliation over all allocated bricks in strict Morton order.
    // `brick_max_delta[slot]` holds the max scalar change observed during the current step.
    // `brick_boundary_mask[slot]` holds a 6-bit mask of faces with significant boundary flux.
    // Any slot that transitions Active -> Dormant in this call is appended to `out_newly_dormant`
    // (up to capacity) so double-buffered callers can synchronize next[slot] = curr[slot] once.
    void reconcile_hibernation(const f32* brick_max_delta,
                               const u8*  brick_boundary_mask,
                               bool       wake_26_neighbors,
                               u32*       out_newly_dormant,
                               u32&       out_newly_dormant_count) noexcept;

    // Strict ascending 64-bit Morton order traversal: order_idx in [0, count()).
    [[nodiscard]] u32 ordered_slot(u32 order_idx) const noexcept { return ordered_[order_idx].slot; }
    [[nodiscard]] u64 ordered_morton(u32 order_idx) const noexcept { return ordered_[order_idx].morton; }

    [[nodiscard]] const BrickMeta& meta(u32 slot) const noexcept { return meta_[slot]; }
    [[nodiscard]] BrickMeta&       meta(u32 slot) noexcept { return meta_[slot]; }

    // Recomputes active_count_ and dormant_count_ deterministically from canonical BrickMeta::state.
    void recount_states() noexcept;

    // Canonical hash of brick topology (Morton order + Active/Dormant states + 6-face seam topology).
    // Derived purely from canonical brick metadata (never stale cached counters).
    [[nodiscard]] u64 topology_hash() const noexcept;

    // Deterministic binary snapshot serialization/deserialization (canonical Morton order,
    // preserves config, active/dormant hibernation metadata, and custom seam neighbor overrides).
    [[nodiscard]] bool save_snapshot(std::vector<u8>& out_bytes) const;
    [[nodiscard]] bool load_snapshot(const u8* data, usize len);
    [[nodiscard]] bool load_snapshot(const std::vector<u8>& bytes) {
        return load_snapshot(bytes.data(), bytes.size());
    }

private:
    void link_neighbors_for_slot(u32 slot) noexcept;

    BrickPoolConfig          cfg_{};
    u32                      count_         = 0u;
    u32                      active_count_  = 0u;
    u32                      dormant_count_ = 0u;
    std::vector<BrickMeta>   meta_;    // fixed size == capacity()
    std::vector<MortonEntry> ordered_; // fixed size == capacity(), first count_ sorted by morton
};

} // namespace ae::continuum
