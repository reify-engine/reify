// src/sim/spatial.cpp — Zone A Bit-Exact Deterministic Spatial Grid, LOS/Fog-of-War,
// and Planar ORCA Crowd Avoidance Kernel.
// ZERO <cmath>, ZERO libm calls, ZERO FMA, 0-bit parity across AVX2 / ARM64 NEON / Scalar & 1T / 8T.

#include "ae/sim/spatial.hpp"

#include <algorithm>
#include <array>
#include <cstring>
#include <limits>

#if defined(__AVX2__)
#include <immintrin.h>
#elif defined(__aarch64__) || defined(_M_ARM64)
#include <arm_neon.h>
#endif

namespace ae::sim::spatial {

namespace {

[[nodiscard]] inline constexpr core::f32 det_abs(core::f32 x) noexcept {
    return (x < 0.0f) ? -x : x;
}

[[nodiscard]] inline constexpr core::i64 det_abs_i64(core::i64 x) noexcept {
    return (x < 0) ? -x : x;
}

[[nodiscard]] inline constexpr core::f32 det_min(core::f32 a, core::f32 b) noexcept {
    return (a < b) ? a : b;
}

[[nodiscard]] inline constexpr core::f32 det_max(core::f32 a, core::f32 b) noexcept {
    return (a > b) ? a : b;
}

[[nodiscard]] inline core::f32 ieee_sqrt_f32(core::f32 x) noexcept {
    // IEEE-754 correctly rounded (0.5 ULP exact) single-precision sqrt:
    //   x86_64 vsqrtss == ARM64 fsqrt (0-bit difference across all non-negative f32, ZERO libm calls!).
    if (!(x > 0.0f)) return 0.0f;
#if defined(__SSE__) || defined(__AVX2__) || defined(__x86_64__) || defined(_M_X64)
    return _mm_cvtss_f32(_mm_sqrt_ss(_mm_set_ss(x)));
#elif defined(__aarch64__) || defined(_M_ARM64)
    return vget_lane_f32(vsqrt_f32(vdup_n_f32(x)), 0);
#else
    return core::det_sqrt(x);
#endif
}

[[nodiscard]] inline core::i32 floor_to_i32_clamped(core::f32 v, core::i32 lo, core::i32 hi) noexcept {
    if (!core::is_finite_f32(v)) return lo;
    const core::f32 flo = static_cast<core::f32>(lo);
    if (v <= flo) return lo;
    const core::f32 fhi = static_cast<core::f32>(hi);
    if (v >= fhi) return hi;
    // Fast inline floor when lo >= 0 (truncation towards zero equals floor for positive v)
    if (lo >= 0) {
        return static_cast<core::i32>(v);
    }
    const core::i32 t = static_cast<core::i32>(v);
    return (static_cast<core::f32>(t) > v) ? (t - 1) : t;
}

[[nodiscard]] inline core::i64 world_to_fixed16(core::f32 coord, core::f32 origin, core::f32 inv_cell_size) noexcept {
    if (!core::is_finite_f32(coord)) return 0;
    const core::f32 g = (coord - origin) * inv_cell_size;
    // Clamp to +/- 32767 cells to guarantee zero i64 overflow in Amanatides-Woo cross-multiplies
    const core::f32 clamped = det_max(-32767.0f, det_min(32767.0f, g));
    const core::f32 scaled  = clamped * 65536.0f;
    const core::i64 t       = static_cast<core::i64>(scaled);
    return (static_cast<core::f32>(t) > scaled) ? (t - 1LL) : t;
}

// ============================================================================
// Pure Integer / Fixed-Point 16.16 Amanatides-Woo DDA
// ============================================================================
[[nodiscard]] inline bool dda_los_cell_trace(const OccluderGrid2D& grid,
                                             core::i64 fx0, core::i64 fz0,
                                             core::i64 fx1, core::i64 fz1,
                                             core::u8 viewer_height,
                                             core::u64* vis_words) noexcept {
    const core::i32 w = static_cast<core::i32>(grid.width);
    const core::i32 h = static_cast<core::i32>(grid.height);
    if (w <= 0 || h <= 0) return false;

    const auto mark_vis = [&](core::i32 x, core::i32 z) noexcept {
        if (vis_words != nullptr && x >= 0 && x < w && z >= 0 && z < h) {
            const core::usize bit = static_cast<core::usize>(z) * static_cast<core::usize>(w) +
                                    static_cast<core::usize>(x);
            vis_words[bit >> 6u] |= (core::u64{1u} << (bit & 63u));
        }
    };

    const auto is_blocked = [&](core::i32 x, core::i32 z) noexcept -> bool {
        if (x < 0 || x >= w || z < 0 || z >= h) return true;
        return grid.occluder_height[static_cast<core::usize>(z) * static_cast<core::usize>(w) +
                                    static_cast<core::usize>(x)] > viewer_height;
    };

    core::i32 cx = static_cast<core::i32>(fx0 >> 16);
    core::i32 cz = static_cast<core::i32>(fz0 >> 16);
    const core::i32 tx = static_cast<core::i32>(fx1 >> 16);
    const core::i32 tz = static_cast<core::i32>(fz1 >> 16);

    if (cx < 0 || cx >= w || cz < 0 || cz >= h) return false;
    mark_vis(cx, cz);
    if (is_blocked(cx, cz)) return false;
    if (cx == tx && cz == tz) return true;

    const core::i64 dx = fx1 - fx0;
    const core::i64 dz = fz1 - fz0;
    const core::i32 step_x = (dx >= 0) ? 1 : -1;
    const core::i32 step_z = (dz >= 0) ? 1 : -1;
    const core::i64 abs_dx = det_abs_i64(dx);
    const core::i64 abs_dz = det_abs_i64(dz);

    const core::i64 frac_x = fx0 - (static_cast<core::i64>(cx) << 16);
    const core::i64 frac_z = fz0 - (static_cast<core::i64>(cz) << 16);

    const core::i64 dist_x = (dx > 0) ? (65536LL - frac_x) : ((dx < 0) ? (frac_x + 1LL) : 65536LL);
    const core::i64 dist_z = (dz > 0) ? (65536LL - frac_z) : ((dz < 0) ? (frac_z + 1LL) : 65536LL);

    // Exact cross-multiplied Amanatides-Woo numerators (zero divisions, zero floats):
    //   tMaxX = dist_x / abs_dx, tMaxZ = dist_z / abs_dz
    //   Compare dist_x * abs_dz vs dist_z * abs_dx.
    core::i64 num_x   = (abs_dx > 0) ? (dist_x * abs_dz) : (1LL << 60);
    core::i64 num_z   = (abs_dz > 0) ? (dist_z * abs_dx) : (1LL << 60);
    const core::i64 delta_x = (abs_dx > 0) ? (65536LL * abs_dz) : 0LL;
    const core::i64 delta_z = (abs_dz > 0) ? (65536LL * abs_dx) : 0LL;

    const core::i32 max_steps =
        static_cast<core::i32>(det_abs_i64(static_cast<core::i64>(tx - cx)) +
                               det_abs_i64(static_cast<core::i64>(tz - cz))) + 2;

    for (core::i32 step = 0; step < max_steps; ++step) {
        if (abs_dz == 0) {
            cx += step_x;
        } else if (abs_dx == 0) {
            cz += step_z;
        } else if (num_x < num_z) {
            num_x += delta_x;
            cx += step_x;
        } else if (num_z < num_x) {
            num_z += delta_z;
            cz += step_z;
        } else {
            // Exact grid vertex crossing: advance both axes symmetrically
            num_x += delta_x;
            num_z += delta_z;
            cx += step_x;
            cz += step_z;
        }

        if (cx < 0 || cx >= w || cz < 0 || cz >= h) return false;
        mark_vis(cx, cz);
        if (is_blocked(cx, cz)) {
            return false;
        }
        if (cx == tx && cz == tz) {
            return true;
        }
    }
    return false;
}

// ============================================================================
// Planar ORCA 2D Vector & Linear Programming Helpers (Zero FMA, Zero libm)
// ============================================================================
struct Vec2 {
    core::f32 x = 0.0f;
    core::f32 z = 0.0f;
};

struct OrcaLine {
    Vec2 point{};
    Vec2 dir{}; // unit direction vector; feasible half-plane lies to the LEFT of dir (det(dir, v - point) >= 0)
};

[[nodiscard]] inline constexpr Vec2 v2_add(Vec2 a, Vec2 b) noexcept { return {a.x + b.x, a.z + b.z}; }
[[nodiscard]] inline constexpr Vec2 v2_sub(Vec2 a, Vec2 b) noexcept { return {a.x - b.x, a.z - b.z}; }
[[nodiscard]] inline constexpr Vec2 v2_mul(Vec2 a, core::f32 s) noexcept { return {a.x * s, a.z * s}; }
[[nodiscard]] inline constexpr core::f32 v2_dot(Vec2 a, Vec2 b) noexcept { return (a.x * b.x) + (a.z * b.z); }
[[nodiscard]] inline constexpr core::f32 v2_det(Vec2 a, Vec2 b) noexcept { return (a.x * b.z) - (a.z * b.x); }
[[nodiscard]] inline constexpr core::f32 v2_len_sq(Vec2 a) noexcept { return (a.x * a.x) + (a.z * a.z); }

inline constexpr core::f32 kOrcaEps = 1e-5f;

[[nodiscard]] inline bool linear_program_1(const OrcaLine* lines,
                                           core::u32 line_no,
                                           core::f32 radius,
                                           Vec2 opt_vel,
                                           bool direction_opt,
                                           Vec2& result) noexcept {
    const OrcaLine& cur = lines[line_no];
    const core::f32 dot_prod = v2_dot(cur.point, cur.dir);
    const core::f32 discr = ((dot_prod * dot_prod) + (radius * radius)) - v2_len_sq(cur.point);
    if (discr < 0.0f) return false;

    const core::f32 sqrt_discr = ieee_sqrt_f32(discr);
    core::f32 t_left  = -dot_prod - sqrt_discr;
    core::f32 t_right = -dot_prod + sqrt_discr;

    for (core::u32 i = 0u; i < line_no; ++i) {
        const core::f32 denom = v2_det(cur.dir, lines[i].dir);
        const core::f32 numer = v2_det(lines[i].dir, v2_sub(cur.point, lines[i].point));

        if (det_abs(denom) <= kOrcaEps) {
            if (numer < 0.0f) return false;
            continue;
        }

        if (denom >= 0.0f) {
            if (numer < (t_right * denom)) {
                t_right = numer / denom;
                if (t_left > t_right) return false;
            }
        } else {
            if (numer < (t_left * denom)) {
                t_left = numer / denom;
                if (t_left > t_right) return false;
            }
        }
    }

    if (direction_opt) {
        if (v2_dot(opt_vel, cur.dir) > 0.0f) {
            result = v2_add(cur.point, v2_mul(cur.dir, t_right));
        } else {
            result = v2_add(cur.point, v2_mul(cur.dir, t_left));
        }
    } else {
        const core::f32 t = v2_dot(cur.dir, v2_sub(opt_vel, cur.point));
        if (t < t_left) {
            result = v2_add(cur.point, v2_mul(cur.dir, t_left));
        } else if (t > t_right) {
            result = v2_add(cur.point, v2_mul(cur.dir, t_right));
        } else {
            result = v2_add(cur.point, v2_mul(cur.dir, t));
        }
    }
    return true;
}

[[nodiscard]] inline core::u32 linear_program_2(const OrcaLine* lines,
                                                core::u32 num_lines,
                                                core::f32 radius,
                                                Vec2 opt_vel,
                                                bool direction_opt,
                                                Vec2& result) noexcept {
    if (direction_opt) {
        result = v2_mul(opt_vel, radius);
    } else if (v2_len_sq(opt_vel) > (radius * radius)) {
        const core::f32 len = ieee_sqrt_f32(v2_len_sq(opt_vel));
        result = (len > 1e-6f) ? v2_mul(opt_vel, radius / len) : Vec2{0.0f, 0.0f};
    } else {
        result = opt_vel;
    }

    for (core::u32 i = 0u; i < num_lines; ++i) {
        if (v2_det(lines[i].dir, v2_sub(lines[i].point, result)) > 0.0f) {
            const Vec2 temp = result;
            if (!linear_program_1(lines, i, radius, opt_vel, direction_opt, result)) {
                result = temp;
                return i;
            }
        }
    }
    return num_lines;
}

inline void linear_program_3(const OrcaLine* lines,
                             core::u32 num_lines,
                             core::u32 begin_line,
                             core::f32 radius,
                             Vec2& result) noexcept {
    core::f32 distance = 0.0f;
    OrcaLine proj_lines[kHardMaxNeighbors];

    for (core::u32 i = begin_line; i < num_lines; ++i) {
        if (v2_det(lines[i].dir, v2_sub(lines[i].point, result)) > distance) {
            core::u32 proj_count = 0u;
            for (core::u32 j = 0u; j < i; ++j) {
                OrcaLine line{};
                const core::f32 det_val = v2_det(lines[i].dir, lines[j].dir);
                if (det_abs(det_val) <= kOrcaEps) {
                    if (v2_dot(lines[i].dir, lines[j].dir) > 0.0f) {
                        continue;
                    }
                    line.point = v2_mul(v2_add(lines[i].point, lines[j].point), 0.5f);
                } else {
                    const core::f32 s = v2_det(lines[j].dir, v2_sub(lines[i].point, lines[j].point)) / det_val;
                    line.point = v2_add(lines[i].point, v2_mul(lines[i].dir, s));
                }
                const Vec2 diff_dir = v2_sub(lines[j].dir, lines[i].dir);
                const core::f32 dl = ieee_sqrt_f32(v2_len_sq(diff_dir));
                if (dl <= 1e-6f) continue;
                line.dir = v2_mul(diff_dir, 1.0f / dl);
                proj_lines[proj_count++] = line;
            }

            const Vec2 temp = result;
            const Vec2 opt_dir{-lines[i].dir.z, lines[i].dir.x};
            if (linear_program_2(proj_lines, proj_count, radius, opt_dir, true, result) < proj_count) {
                result = temp;
            }
            distance = v2_det(lines[i].dir, v2_sub(lines[i].point, result));
        }
    }
}

struct NeighborEntry {
    core::u64 key        = 0u; // (non-neg f32 d2_bits << 32) | entity_id -> 1-op (d2 ASC, eid ASC) compare
    core::f32 dist_sq    = 0.0f;
    core::u32 sorted_idx = 0u;
};

[[nodiscard]] inline core::u64 make_neighbor_key(core::f32 d2, core::u32 eid) noexcept {
    const core::u32 d2_bits = core::f32_to_bits(d2) & 0x7FFFFFFFu;
    return (static_cast<core::u64>(d2_bits) << 32u) | static_cast<core::u64>(eid);
}

inline void sort_neighbors_by_key(NeighborEntry* entries, core::u32 count) noexcept {
    for (core::u32 i = 1u; i < count; ++i) {
        const NeighborEntry cur = entries[i];
        core::u32 j = i;
        while (j > 0u && cur.key < entries[j - 1u].key) {
            entries[j] = entries[j - 1u];
            --j;
        }
        entries[j] = cur;
    }
}

inline void insert_sorted_top_k(NeighborEntry* entries,
                                core::u32 max_k,
                                core::u64 key,
                                core::f32 d2,
                                core::u32 s_idx) noexcept {
    if (key >= entries[max_k - 1u].key) return;
    core::u32 pos = max_k - 1u;
    while (pos > 0u && key < entries[pos - 1u].key) {
        entries[pos] = entries[pos - 1u];
        --pos;
    }
    entries[pos] = NeighborEntry{key, d2, s_idx};
}

// ============================================================================
// Standard FIPS 180-4 SHA-256 (self-contained, explicit LE streaming)
// ============================================================================
struct Sha256Ctx {
    core::u32 state[8] = {
        0x6a09e667u, 0xbb67ae85u, 0x3c6ef372u, 0xa54ff53au,
        0x510e527fu, 0x9b05688cu, 0x1f83d9abu, 0x5be0cd19u
    };
    core::u64 bit_len  = 0u;
    core::u8  buf[64]  = {};
    core::u32 buf_used = 0u;

    static inline constexpr core::u32 rotr(core::u32 x, core::u32 n) noexcept {
        return (x >> n) | (x << (32u - n));
    }

    void compress(const core::u8 block[64]) noexcept {
        static constexpr core::u32 kK[64] = {
            0x428a2f98u, 0x71374491u, 0xb5c0fbcfu, 0xe9b5dba5u, 0x3956c25bu, 0x59f111f1u, 0x923f82a4u, 0xab1c5ed5u,
            0xd807aa98u, 0x12835b01u, 0x243185beu, 0x550c7dc3u, 0x72be5d74u, 0x80deb1feu, 0x9bdc06a7u, 0xc19bf174u,
            0xe49b69c1u, 0xefbe4786u, 0x0fc19dc6u, 0x240ca1ccu, 0x2de92c6fu, 0x4a7484aau, 0x5cb0a9dcu, 0x76f988dau,
            0x983e5152u, 0xa831c66du, 0xb00327c8u, 0xbf597fc7u, 0xc6e00bf3u, 0xd5a79147u, 0x06ca6351u, 0x14292967u,
            0x27b70a85u, 0x2e1b2138u, 0x4d2c6dfcu, 0x53380d13u, 0x650a7354u, 0x766a0abbu, 0x81c2c92eu, 0x92722c85u,
            0xa2bfe8a1u, 0xa81a664bu, 0xc24b8b70u, 0xc76c51a3u, 0xd192e819u, 0xd6990624u, 0xf40e3585u, 0x106aa070u,
            0x19a4c116u, 0x1e376c08u, 0x2748774cu, 0x34b0bcb5u, 0x391c0cb3u, 0x4ed8aa4au, 0x5b9cca4fu, 0x682e6ff3u,
            0x748f82eeu, 0x78a5636fu, 0x84c87814u, 0x8cc70208u, 0x90befffaU, 0xa4506cebu, 0xbef9a3f7u, 0xc67178f2u
        };

        core::u32 w[64];
        for (core::u32 i = 0u; i < 16u; ++i) {
            w[i] = (static_cast<core::u32>(block[i * 4u + 0u]) << 24u) |
                   (static_cast<core::u32>(block[i * 4u + 1u]) << 16u) |
                   (static_cast<core::u32>(block[i * 4u + 2u]) << 8u)  |
                   (static_cast<core::u32>(block[i * 4u + 3u]));
        }
        for (core::u32 i = 16u; i < 64u; ++i) {
            const core::u32 s0 = rotr(w[i - 15u], 7u) ^ rotr(w[i - 15u], 18u) ^ (w[i - 15u] >> 3u);
            const core::u32 s1 = rotr(w[i - 2u], 17u) ^ rotr(w[i - 2u], 19u) ^ (w[i - 2u] >> 10u);
            w[i] = w[i - 16u] + s0 + w[i - 7u] + s1;
        }

        core::u32 a = state[0], b = state[1], c = state[2], d = state[3];
        core::u32 e = state[4], f = state[5], g = state[6], h = state[7];

        for (core::u32 i = 0u; i < 64u; ++i) {
            const core::u32 S1 = rotr(e, 6u) ^ rotr(e, 11u) ^ rotr(e, 25u);
            const core::u32 ch = (e & f) ^ ((~e) & g);
            const core::u32 t1 = h + S1 + ch + kK[i] + w[i];
            const core::u32 S0 = rotr(a, 2u) ^ rotr(a, 13u) ^ rotr(a, 22u);
            const core::u32 maj = (a & b) ^ (a & c) ^ (b & c);
            const core::u32 t2 = S0 + maj;

            h = g; g = f; f = e; e = d + t1;
            d = c; c = b; b = a; a = t1 + t2;
        }

        state[0] += a; state[1] += b; state[2] += c; state[3] += d;
        state[4] += e; state[5] += f; state[6] += g; state[7] += h;
    }

    void update(const core::u8* data, core::usize len) noexcept {
        bit_len += static_cast<core::u64>(len) * 8u;
        core::usize i = 0u;
        if (buf_used >= 64u) buf_used = 0u;
        if (buf_used > 0u) {
            while (i < len && buf_used < 64u) {
                buf[buf_used++] = data[i++];
            }
            if (buf_used == 64u) {
                compress(buf);
                buf_used = 0u;
            }
        }
        while (i + 64u <= len) {
            compress(data + i);
            i += 64u;
        }
        while (i < len && buf_used < 64u) {
            buf[buf_used++] = data[i++];
        }
    }

    void update_u32_le(core::u32 v) noexcept {
        const core::u8 b[4] = {
            static_cast<core::u8>(v & 0xFFu),
            static_cast<core::u8>((v >> 8u) & 0xFFu),
            static_cast<core::u8>((v >> 16u) & 0xFFu),
            static_cast<core::u8>((v >> 24u) & 0xFFu),
        };
        update(b, 4u);
    }

    void update_u64_le(core::u64 v) noexcept {
        core::u8 b[8];
        for (core::u32 k = 0u; k < 8u; ++k) {
            b[k] = static_cast<core::u8>((v >> (k * 8u)) & 0xFFu);
        }
        update(b, 8u);
    }

    void update_f32_le(core::f32 v) noexcept {
        update_u32_le(core::f32_to_bits(core::canonical_zero(v)));
    }

    Sha256Digest finish() noexcept {
        const core::u64 total_bits = bit_len;
        buf[buf_used++] = 0x80u;
        if (buf_used > 56u) {
            while (buf_used < 64u) buf[buf_used++] = 0u;
            compress(buf);
            buf_used = 0u;
        }
        while (buf_used < 56u) buf[buf_used++] = 0u;
        for (core::u32 k = 0u; k < 8u; ++k) {
            buf[56u + k] = static_cast<core::u8>((total_bits >> ((7u - k) * 8u)) & 0xFFu);
        }
        compress(buf);

        Sha256Digest out{};
        for (core::u32 i = 0u; i < 8u; ++i) {
            out[i * 4u + 0u] = static_cast<core::u8>((state[i] >> 24u) & 0xFFu);
            out[i * 4u + 1u] = static_cast<core::u8>((state[i] >> 16u) & 0xFFu);
            out[i * 4u + 2u] = static_cast<core::u8>((state[i] >> 8u) & 0xFFu);
            out[i * 4u + 3u] = static_cast<core::u8>(state[i] & 0xFFu);
        }
        return out;
    }
};

} // namespace

// ============================================================================
// UniformSpatialGrid2D Implementation
// ============================================================================
SpatialGridResult UniformSpatialGrid2D::init_checked(const SpatialGridConfig& cfg, core::u32 max_entities) {
    auto fail = [&](SpatialGridStatus st) noexcept -> SpatialGridResult {
        cfg_           = SpatialGridConfig{};
        inv_cell_size_ = 0.0f;
        total_cells_   = 0u;
        max_entities_  = 0u;
        entity_count_  = 0u;
        cell_counts_.clear();
        cell_start_.clear();
        cell_end_.clear();
        cell_cursor_.clear();
        worker_counts_.clear();
        layer_max_radius_.clear();
        worker_layer_max_radius_.clear();
        entity_cell_.clear();
        sorted_x_.clear();
        sorted_z_.clear();
        sorted_aux_.clear();
        last_result_ = SpatialGridResult{st, 0u};
        return last_result_;
    };

    if (!core::is_finite_f32(cfg.origin_x) ||
        !core::is_finite_f32(cfg.origin_z) ||
        !core::is_finite_f32(cfg.cell_size) ||
        cfg.cell_size <= 0.0f ||
        cfg.grid_w == 0u ||
        cfg.grid_h == 0u ||
        cfg.num_layers == 0u) {
        return fail(SpatialGridStatus::InvalidConfig);
    }

    const core::u64 wh64 = static_cast<core::u64>(cfg.grid_w) * static_cast<core::u64>(cfg.grid_h);
    if (wh64 > static_cast<core::u64>(std::numeric_limits<core::u32>::max())) {
        return fail(SpatialGridStatus::CellCountOverflow);
    }
    const core::u64 total64 = wh64 * static_cast<core::u64>(cfg.num_layers);
    if (total64 == 0u || total64 > static_cast<core::u64>(std::numeric_limits<core::u32>::max())) {
        return fail(SpatialGridStatus::CellCountOverflow);
    }

    cfg_           = cfg;
    inv_cell_size_ = 1.0f / cfg_.cell_size;
    total_cells_   = static_cast<core::u32>(total64);
    max_entities_  = max_entities;
    entity_count_  = 0u;

    cell_counts_.assign(total_cells_, 0u);
    cell_start_.assign(total_cells_, 0u);
    cell_end_.assign(total_cells_, 0u);
    cell_cursor_.assign(total_cells_, 0u);
    if (total_cells_ <= 131072u) {
        worker_counts_.assign(static_cast<core::usize>(kMaxBuildWorkers) * total_cells_, 0u);
    } else {
        worker_counts_.clear();
    }
    layer_max_radius_.assign(cfg_.num_layers, 0.0f);
    if (cfg_.num_layers <= 4096u) {
        worker_layer_max_radius_.assign(static_cast<core::usize>(kMaxBuildWorkers) * cfg_.num_layers, 0.0f);
    } else {
        worker_layer_max_radius_.clear();
    }

    entity_cell_.assign(max_entities_, 0u);
    sorted_x_.assign(static_cast<core::usize>(max_entities_) + 8u, 0.0f);
    sorted_z_.assign(static_cast<core::usize>(max_entities_) + 8u, 0.0f);
    sorted_aux_.assign(max_entities_, SortedEntityAux{});

    last_result_ = SpatialGridResult{SpatialGridStatus::Ok, 0u};
    return last_result_;
}

void UniformSpatialGrid2D::init(const SpatialGridConfig& cfg, core::u32 max_entities) {
    (void)init_checked(cfg, max_entities);
}

core::usize UniformSpatialGrid2D::allocated_bytes() const noexcept {
    auto vbytes = [](const auto& v) noexcept -> core::usize {
        using Elem = typename std::decay_t<decltype(v)>::value_type;
        return v.capacity() * sizeof(Elem);
    };
    return vbytes(cell_counts_) +
           vbytes(cell_start_) +
           vbytes(cell_end_) +
           vbytes(cell_cursor_) +
           vbytes(worker_counts_) +
           vbytes(layer_max_radius_) +
           vbytes(worker_layer_max_radius_) +
           vbytes(entity_cell_) +
           vbytes(sorted_x_) +
           vbytes(sorted_z_) +
           vbytes(sorted_aux_);
}

SpatialGridResult UniformSpatialGrid2D::build_checked(const core::f32* positions_x,
                                                      const core::f32* positions_z,
                                                      const core::f32* radii,
                                                      const core::u16* layers,
                                                      core::u32 count,
                                                      const core::f32* vel_x,
                                                      const core::f32* vel_z,
                                                      core::u32 num_threads,
                                                      core::DeterministicThreadPool* pool) noexcept {
    if (total_cells_ == 0u) {
        last_result_ = SpatialGridResult{SpatialGridStatus::NotInitialized, 0u};
        return last_result_;
    }
    if (count > max_entities_) {
        last_result_ = SpatialGridResult{SpatialGridStatus::CountExceedsCapacity, max_entities_};
        return last_result_;
    }
    if (count == 0u) {
        entity_count_ = 0u;
        std::memset(cell_start_.data(), 0, static_cast<core::usize>(total_cells_) * sizeof(core::u32));
        std::memset(cell_end_.data(), 0, static_cast<core::usize>(total_cells_) * sizeof(core::u32));
        std::fill(layer_max_radius_.begin(), layer_max_radius_.end(), 0.0f);
        last_result_ = SpatialGridResult{SpatialGridStatus::Ok, 0u};
        return last_result_;
    }
    if (positions_x == nullptr || positions_z == nullptr) {
        last_result_ = SpatialGridResult{SpatialGridStatus::NullInput, 0u};
        return last_result_;
    }

    const core::u32 nlayers = cfg_.num_layers;
    if (layers != nullptr) {
        for (core::u32 i = 0u; i < count; ++i) {
            if (static_cast<core::u32>(layers[i]) >= nlayers) {
                last_result_ = SpatialGridResult{SpatialGridStatus::InvalidLayer, i};
                return last_result_;
            }
        }
    }

    const core::u32 n = count;
    entity_count_ = n;
    std::fill(layer_max_radius_.begin(), layer_max_radius_.end(), 0.0f);

    const core::f32 ox      = cfg_.origin_x;
    const core::f32 oz      = cfg_.origin_z;
    const core::f32 inv_cs  = inv_cell_size_;
    const core::i32 max_cx  = static_cast<core::i32>(cfg_.grid_w) - 1;
    const core::i32 max_cz  = static_cast<core::i32>(cfg_.grid_h) - 1;
    const core::u32 gw      = cfg_.grid_w;
    const core::u32 gh      = cfg_.grid_h;

    core::u32*       ecell  = entity_cell_.data();
    core::u32*       cstart = cell_start_.data();
    core::u32*       cend   = cell_end_.data();
    core::f32*       sx     = sorted_x_.data();
    core::f32*       sz     = sorted_z_.data();
    SortedEntityAux* saux   = sorted_aux_.data();

    const core::u32 eff =
        (num_threads <= 1u || n < 2048u || worker_counts_.empty() || worker_layer_max_radius_.empty())
            ? 1u
            : ((num_threads <= kMaxBuildWorkers) ? num_threads : kMaxBuildWorkers);

    if (eff > 1u) {
        core::DeterministicThreadPool& tp =
            (pool != nullptr) ? *pool : core::shared_deterministic_pool(eff);
        tp.ensure_workers(eff);
        const core::usize stride  = static_cast<core::usize>(total_cells_);
        const core::usize lstride = static_cast<core::usize>(nlayers);
        core::u32* wbase  = worker_counts_.data();
        core::f32* wrmax  = worker_layer_max_radius_.data();

        // Pass 1 (Parallel): Disjoint contiguous entity ranges -> per-worker cell histograms + per-layer max radius.
        tp.parallel_for_static_ranges(
            n, eff, [&](core::u32 wid, core::usize begin, core::usize end) noexcept {
                core::u32* lcnt = wbase + static_cast<core::usize>(wid) * stride;
                core::f32* lmax = wrmax + static_cast<core::usize>(wid) * lstride;
                std::memset(lcnt, 0, stride * sizeof(core::u32));
                for (core::usize l = 0u; l < lstride; ++l) lmax[l] = 0.0f;

                if (nlayers == 1u || layers == nullptr) {
                    core::f32 rmax0 = 0.0f;
                    for (core::usize i = begin; i < end; ++i) {
                        const core::i32 cx = floor_to_i32_clamped((positions_x[i] - ox) * inv_cs, 0, max_cx);
                        const core::i32 cz = floor_to_i32_clamped((positions_z[i] - oz) * inv_cs, 0, max_cz);
                        const core::u32 c  = static_cast<core::u32>(cz) * gw + static_cast<core::u32>(cx);
                        ecell[i]  = c;
                        lcnt[c]  += 1u;
                        if (radii != nullptr) {
                            const core::f32 r = radii[i];
                            if (r > rmax0) rmax0 = r;
                        }
                    }
                    lmax[0] = rmax0;
                } else {
                    for (core::usize i = begin; i < end; ++i) {
                        const core::i32 cx = floor_to_i32_clamped((positions_x[i] - ox) * inv_cs, 0, max_cx);
                        const core::i32 cz = floor_to_i32_clamped((positions_z[i] - oz) * inv_cs, 0, max_cz);
                        const core::u32 ly = static_cast<core::u32>(layers[i]);
                        const core::u32 c = (ly * gh + static_cast<core::u32>(cz)) * gw + static_cast<core::u32>(cx);
                        ecell[i]  = c;
                        lcnt[c]  += 1u;
                        if (radii != nullptr) {
                            const core::f32 r = radii[i];
                            if (r > lmax[ly]) lmax[ly] = r;
                        }
                    }
                }
            });

        for (core::u32 ly = 0u; ly < nlayers; ++ly) {
            core::f32 best = 0.0f;
            for (core::u32 w = 0u; w < eff; ++w) {
                const core::f32 cand = wrmax[static_cast<core::usize>(w) * lstride + ly];
                if (cand > best) best = cand;
            }
            layer_max_radius_[ly] = best;
        }

        // Pass 2: Exclusive prefix sum -> global [cell_start[c], cell_end[c]) and exact per-worker cursors.
        // Because worker 0 < worker 1 < ... < worker (eff-1) in entity_id, every cell ends up in
        // strict entity_id ASC order — 100% bit-exact identical to 1T build().
        core::u32 running = 0u;
        for (core::u32 c = 0u; c < total_cells_; ++c) {
            cstart[c] = running;
            for (core::u32 w = 0u; w < eff; ++w) {
                core::u32& slot = wbase[static_cast<core::usize>(w) * stride + c];
                const core::u32 cnt = slot;
                slot = running;
                running += cnt;
            }
            cend[c] = running;
        }

        // Pass 3 (Parallel): Disjoint 3-stream scatter (sx, sz, 16B saux).
        tp.parallel_for_static_ranges(
            n, eff, [&](core::u32 wid, core::usize begin, core::usize end) noexcept {
                core::u32* lcur = wbase + static_cast<core::usize>(wid) * stride;
                if (radii != nullptr && vel_x != nullptr && vel_z != nullptr) {
                    for (core::usize i = begin; i < end; ++i) {
                        const core::u32 dst = lcur[ecell[i]]++;
                        sx[dst]   = positions_x[i];
                        sz[dst]   = positions_z[i];
                        saux[dst] = SortedEntityAux{radii[i], vel_x[i], vel_z[i], static_cast<core::u32>(i)};
                    }
                } else {
                    for (core::usize i = begin; i < end; ++i) {
                        const core::u32 dst = lcur[ecell[i]]++;
                        sx[dst]   = positions_x[i];
                        sz[dst]   = positions_z[i];
                        saux[dst] = SortedEntityAux{
                            (radii != nullptr) ? radii[i] : 0.0f,
                            (vel_x != nullptr) ? vel_x[i] : 0.0f,
                            (vel_z != nullptr) ? vel_z[i] : 0.0f,
                            static_cast<core::u32>(i)
                        };
                    }
                }
            });
        last_result_ = SpatialGridResult{SpatialGridStatus::Ok, 0u};
        return last_result_;
    }

    std::memset(cell_counts_.data(), 0, static_cast<core::usize>(total_cells_) * sizeof(core::u32));
    core::u32* counts = cell_counts_.data();

    // Pass 1 (1T): Assign each entity to its 2.5D cell and tally cell histograms + per-layer max radius.
    if (nlayers == 1u || layers == nullptr) {
        core::f32 rmax0 = 0.0f;
        for (core::u32 i = 0u; i < n; ++i) {
            const core::i32 cx = floor_to_i32_clamped((positions_x[i] - ox) * inv_cs, 0, max_cx);
            const core::i32 cz = floor_to_i32_clamped((positions_z[i] - oz) * inv_cs, 0, max_cz);
            const core::u32 c  = static_cast<core::u32>(cz) * gw + static_cast<core::u32>(cx);
            ecell[i]   = c;
            counts[c] += 1u;
            if (radii != nullptr) {
                const core::f32 r = radii[i];
                if (r > rmax0) rmax0 = r;
            }
        }
        layer_max_radius_[0] = rmax0;
    } else {
        for (core::u32 i = 0u; i < n; ++i) {
            const core::i32 cx = floor_to_i32_clamped((positions_x[i] - ox) * inv_cs, 0, max_cx);
            const core::i32 cz = floor_to_i32_clamped((positions_z[i] - oz) * inv_cs, 0, max_cz);
            const core::u32 ly = static_cast<core::u32>(layers[i]);
            const core::u32 c = (ly * gh + static_cast<core::u32>(cz)) * gw + static_cast<core::u32>(cx);
            ecell[i]   = c;
            counts[c] += 1u;
            if (radii != nullptr) {
                const core::f32 r = radii[i];
                if (r > layer_max_radius_[ly]) layer_max_radius_[ly] = r;
            }
        }
    }

    // Pass 2 (1T): Exclusive prefix sum -> [cell_start[c], cell_end[c]).
    core::u32* ccursor = cell_cursor_.data();
    core::u32 running  = 0u;
    for (core::u32 c = 0u; c < total_cells_; ++c) {
        cstart[c]  = running;
        ccursor[c] = running;
        running   += counts[c];
        cend[c]    = running;
    }

    // Pass 3 (1T): 3-stream scatter (sx, sz, 16B saux) in strictly ascending entity_id (0..n-1) order!
    if (radii != nullptr && vel_x != nullptr && vel_z != nullptr) {
        for (core::u32 i = 0u; i < n; ++i) {
            const core::u32 dst = ccursor[ecell[i]]++;
            sx[dst]   = positions_x[i];
            sz[dst]   = positions_z[i];
            saux[dst] = SortedEntityAux{radii[i], vel_x[i], vel_z[i], i};
        }
    } else {
        for (core::u32 i = 0u; i < n; ++i) {
            const core::u32 dst = ccursor[ecell[i]]++;
            sx[dst]   = positions_x[i];
            sz[dst]   = positions_z[i];
            saux[dst] = SortedEntityAux{
                (radii != nullptr) ? radii[i] : 0.0f,
                (vel_x != nullptr) ? vel_x[i] : 0.0f,
                (vel_z != nullptr) ? vel_z[i] : 0.0f,
                i
            };
        }
    }
    last_result_ = SpatialGridResult{SpatialGridStatus::Ok, 0u};
    return last_result_;
}

void UniformSpatialGrid2D::build(const core::f32* positions_x,
                                 const core::f32* positions_z,
                                 const core::f32* radii,
                                 const core::u16* layers,
                                 core::u32 count,
                                 const core::f32* vel_x,
                                 const core::f32* vel_z,
                                 core::u32 num_threads,
                                 core::DeterministicThreadPool* pool) noexcept {
    (void)build_checked(positions_x, positions_z, radii, layers, count, vel_x, vel_z, num_threads, pool);
}

core::u32 UniformSpatialGrid2D::query_radius_scalar(core::f32 qx, core::f32 qz,
                                                    core::f32 radius, core::u16 layer_id,
                                                    core::u32* out_ids, core::u32 max_out,
                                                    bool include_entity_radii) const noexcept {
    if (out_ids == nullptr || max_out == 0u || entity_count_ == 0u || radius < 0.0f) return 0u;
    if (layer_id >= cfg_.num_layers) return 0u;

    const core::i32 max_cx = static_cast<core::i32>(cfg_.grid_w) - 1;
    const core::i32 max_cz = static_cast<core::i32>(cfg_.grid_h) - 1;
    const core::f32 pad = include_entity_radii ? layer_max_radius_[layer_id] : 0.0f;
    const core::f32 search_r = radius + pad;
    const core::i32 cx0 = floor_to_i32_clamped(((qx - search_r) - cfg_.origin_x) * inv_cell_size_, 0, max_cx);
    const core::i32 cx1 = floor_to_i32_clamped(((qx + search_r) - cfg_.origin_x) * inv_cell_size_, 0, max_cx);
    const core::i32 cz0 = floor_to_i32_clamped(((qz - search_r) - cfg_.origin_z) * inv_cell_size_, 0, max_cz);
    const core::i32 cz1 = floor_to_i32_clamped(((qz + search_r) - cfg_.origin_z) * inv_cell_size_, 0, max_cz);

    const core::f32 r_sq = radius * radius;
    const core::f32* sx = sorted_x_.data();
    const core::f32* sz = sorted_z_.data();
    const SortedEntityAux* saux = sorted_aux_.data();

    core::u32 written = 0u;
    for (core::i32 cz = cz0; cz <= cz1; ++cz) {
        const core::u32 row_base = (static_cast<core::u32>(layer_id) * cfg_.grid_h +
                                    static_cast<core::u32>(cz)) * cfg_.grid_w;
        const core::u32 b = cell_start_[row_base + static_cast<core::u32>(cx0)];
        const core::u32 e = cell_end_[row_base + static_cast<core::u32>(cx1)];
        for (core::u32 idx = b; idx < e; ++idx) {
            const core::f32 dx = sx[idx] - qx;
            const core::f32 dz = sz[idx] - qz;
            const core::f32 d2 = (dx * dx) + (dz * dz);
            const core::f32 thresh_sq = include_entity_radii
                                            ? ((radius + saux[idx].r) * (radius + saux[idx].r))
                                            : r_sq;
            if (d2 <= thresh_sq) {
                if (written < max_out) out_ids[written++] = saux[idx].entity_id;
                else return written;
            }
        }
    }
    return written;
}

core::u32 UniformSpatialGrid2D::query_radius(core::f32 qx, core::f32 qz,
                                             core::f32 radius, core::u16 layer_id,
                                             core::u32* out_ids, core::u32 max_out,
                                             bool include_entity_radii) const noexcept {
    if (out_ids == nullptr || max_out == 0u || entity_count_ == 0u || radius < 0.0f) return 0u;
    if (layer_id >= cfg_.num_layers) return 0u;

    const core::i32 max_cx = static_cast<core::i32>(cfg_.grid_w) - 1;
    const core::i32 max_cz = static_cast<core::i32>(cfg_.grid_h) - 1;
    const core::f32 pad = include_entity_radii ? layer_max_radius_[layer_id] : 0.0f;
    const core::f32 search_r = radius + pad;
    const core::i32 cx0 = floor_to_i32_clamped(((qx - search_r) - cfg_.origin_x) * inv_cell_size_, 0, max_cx);
    const core::i32 cx1 = floor_to_i32_clamped(((qx + search_r) - cfg_.origin_x) * inv_cell_size_, 0, max_cx);
    const core::i32 cz0 = floor_to_i32_clamped(((qz - search_r) - cfg_.origin_z) * inv_cell_size_, 0, max_cz);
    const core::i32 cz1 = floor_to_i32_clamped(((qz + search_r) - cfg_.origin_z) * inv_cell_size_, 0, max_cz);

    const core::f32 r_sq = radius * radius;
    const core::f32* sx = sorted_x_.data();
    const core::f32* sz = sorted_z_.data();
    const SortedEntityAux* saux = sorted_aux_.data();

#if defined(__AVX2__)
    const __m256 v_qx  = _mm256_set1_ps(qx);
    const __m256 v_qz  = _mm256_set1_ps(qz);
    const __m256 v_r   = _mm256_set1_ps(radius);
    const __m256 v_rsq = _mm256_set1_ps(r_sq);
#elif defined(__aarch64__) || defined(_M_ARM64)
    const float32x4_t v_qx  = vdupq_n_f32(qx);
    const float32x4_t v_qz  = vdupq_n_f32(qz);
    const float32x4_t v_r   = vdupq_n_f32(radius);
    const float32x4_t v_rsq = vdupq_n_f32(r_sq);
    const uint32x4_t  v_bit = {1u, 2u, 4u, 8u};
#endif

    core::u32 written = 0u;
    for (core::i32 cz = cz0; cz <= cz1; ++cz) {
        const core::u32 row_base = (static_cast<core::u32>(layer_id) * cfg_.grid_h +
                                    static_cast<core::u32>(cz)) * cfg_.grid_w;
        core::u32 idx = cell_start_[row_base + static_cast<core::u32>(cx0)];
        const core::u32 e = cell_end_[row_base + static_cast<core::u32>(cx1)];

#if defined(__AVX2__)
        for (; idx + 8u <= e; idx += 8u) {
            const __m256 dx  = _mm256_sub_ps(_mm256_loadu_ps(sx + idx), v_qx);
            const __m256 dz  = _mm256_sub_ps(_mm256_loadu_ps(sz + idx), v_qz);
            const __m256 d2  = _mm256_add_ps(_mm256_mul_ps(dx, dx), _mm256_mul_ps(dz, dz));
            __m256 thr = v_rsq;
            if (include_entity_radii) {
                const __m256 vr = _mm256_setr_ps(
                    saux[idx + 0u].r, saux[idx + 1u].r, saux[idx + 2u].r, saux[idx + 3u].r,
                    saux[idx + 4u].r, saux[idx + 5u].r, saux[idx + 6u].r, saux[idx + 7u].r);
                const __m256 rt = _mm256_add_ps(v_r, vr);
                thr = _mm256_mul_ps(rt, rt);
            }
            const int mask = _mm256_movemask_ps(_mm256_cmp_ps(d2, thr, _CMP_LE_OQ));
            if (mask != 0) {
                core::u32 bits = static_cast<core::u32>(mask);
                while (bits != 0u) {
                    const core::u32 lane = static_cast<core::u32>(__builtin_ctz(bits));
                    bits &= (bits - 1u);
                    if (written < max_out) out_ids[written++] = saux[idx + lane].entity_id;
                    else return written;
                }
            }
        }
#elif defined(__aarch64__) || defined(_M_ARM64)
        for (; idx + 4u <= e; idx += 4u) {
            const float32x4_t dx = vsubq_f32(vld1q_f32(sx + idx), v_qx);
            const float32x4_t dz = vsubq_f32(vld1q_f32(sz + idx), v_qz);
            const float32x4_t d2 = vaddq_f32(vmulq_f32(dx, dx), vmulq_f32(dz, dz));
            float32x4_t thr = v_rsq;
            if (include_entity_radii) {
                const core::f32 r4[4] = {
                    saux[idx + 0u].r, saux[idx + 1u].r, saux[idx + 2u].r, saux[idx + 3u].r};
                const float32x4_t rt = vaddq_f32(v_r, vld1q_f32(r4));
                thr = vmulq_f32(rt, rt);
            }
            core::u32 bits = vaddvq_u32(vandq_u32(vcleq_f32(d2, thr), v_bit));
            while (bits != 0u) {
                const core::u32 lane = static_cast<core::u32>(__builtin_ctz(bits));
                bits &= (bits - 1u);
                if (written < max_out) out_ids[written++] = saux[idx + lane].entity_id;
                else return written;
            }
        }
#endif
        for (; idx < e; ++idx) {
            const core::f32 dx = sx[idx] - qx;
            const core::f32 dz = sz[idx] - qz;
            const core::f32 d2 = (dx * dx) + (dz * dz);
            const core::f32 thresh_sq = include_entity_radii
                                            ? ((radius + saux[idx].r) * (radius + saux[idx].r))
                                            : r_sq;
            if (d2 <= thresh_sq) {
                if (written < max_out) out_ids[written++] = saux[idx].entity_id;
                else return written;
            }
        }
    }
    return written;
}

core::u32 UniformSpatialGrid2D::query_cone_scalar(core::f32 qx, core::f32 qz,
                                                  core::f32 dir_x, core::f32 dir_z,
                                                  core::f32 radius, core::f32 cos_half_angle,
                                                  core::u16 layer_id,
                                                  core::u32* out_ids, core::u32 max_out) const noexcept {
    if (out_ids == nullptr || max_out == 0u || entity_count_ == 0u || radius < 0.0f) return 0u;
    if (layer_id >= cfg_.num_layers) return 0u;

    const core::f32 dlen2 = (dir_x * dir_x) + (dir_z * dir_z);
    if (!core::is_finite_f32(dlen2) || dlen2 <= 1e-12f) return 0u;
    const core::f32 inv_dl = 1.0f / ieee_sqrt_f32(dlen2);
    const core::f32 ux = dir_x * inv_dl;
    const core::f32 uz = dir_z * inv_dl;

    const core::i32 max_cx = static_cast<core::i32>(cfg_.grid_w) - 1;
    const core::i32 max_cz = static_cast<core::i32>(cfg_.grid_h) - 1;
    const core::i32 cx0 = floor_to_i32_clamped(((qx - radius) - cfg_.origin_x) * inv_cell_size_, 0, max_cx);
    const core::i32 cx1 = floor_to_i32_clamped(((qx + radius) - cfg_.origin_x) * inv_cell_size_, 0, max_cx);
    const core::i32 cz0 = floor_to_i32_clamped(((qz - radius) - cfg_.origin_z) * inv_cell_size_, 0, max_cz);
    const core::i32 cz1 = floor_to_i32_clamped(((qz + radius) - cfg_.origin_z) * inv_cell_size_, 0, max_cz);

    const core::f32 r_sq   = radius * radius;
    const core::f32 cos_sq = cos_half_angle * cos_half_angle;
    const bool narrow_cone = (cos_half_angle >= 0.0f);

    const core::f32* sx = sorted_x_.data();
    const core::f32* sz = sorted_z_.data();
    const SortedEntityAux* saux = sorted_aux_.data();

    core::u32 written = 0u;
    for (core::i32 cz = cz0; cz <= cz1; ++cz) {
        const core::u32 row_base = (static_cast<core::u32>(layer_id) * cfg_.grid_h +
                                    static_cast<core::u32>(cz)) * cfg_.grid_w;
        const core::u32 b = cell_start_[row_base + static_cast<core::u32>(cx0)];
        const core::u32 e = cell_end_[row_base + static_cast<core::u32>(cx1)];
        for (core::u32 idx = b; idx < e; ++idx) {
            const core::f32 dx = sx[idx] - qx;
            const core::f32 dz = sz[idx] - qz;
            const core::f32 d2 = (dx * dx) + (dz * dz);
            if (d2 > r_sq) continue;
            const core::f32 dot_v = (dx * ux) + (dz * uz);
            const bool in_cone = narrow_cone
                                     ? ((dot_v >= 0.0f) && ((dot_v * dot_v) >= (d2 * cos_sq)))
                                     : ((dot_v >= 0.0f) || ((dot_v * dot_v) <= (d2 * cos_sq)));
            if (in_cone) {
                if (written < max_out) out_ids[written++] = saux[idx].entity_id;
                else return written;
            }
        }
    }
    return written;
}

core::u32 UniformSpatialGrid2D::query_cone(core::f32 qx, core::f32 qz,
                                           core::f32 dir_x, core::f32 dir_z,
                                           core::f32 radius, core::f32 cos_half_angle,
                                           core::u16 layer_id,
                                           core::u32* out_ids, core::u32 max_out) const noexcept {
    if (out_ids == nullptr || max_out == 0u || entity_count_ == 0u || radius < 0.0f) return 0u;
    if (layer_id >= cfg_.num_layers) return 0u;

    const core::f32 dlen2 = (dir_x * dir_x) + (dir_z * dir_z);
    if (!core::is_finite_f32(dlen2) || dlen2 <= 1e-12f) return 0u;
    const core::f32 inv_dl = 1.0f / ieee_sqrt_f32(dlen2);
    const core::f32 ux = dir_x * inv_dl;
    const core::f32 uz = dir_z * inv_dl;

    const core::i32 max_cx = static_cast<core::i32>(cfg_.grid_w) - 1;
    const core::i32 max_cz = static_cast<core::i32>(cfg_.grid_h) - 1;
    const core::i32 cx0 = floor_to_i32_clamped(((qx - radius) - cfg_.origin_x) * inv_cell_size_, 0, max_cx);
    const core::i32 cx1 = floor_to_i32_clamped(((qx + radius) - cfg_.origin_x) * inv_cell_size_, 0, max_cx);
    const core::i32 cz0 = floor_to_i32_clamped(((qz - radius) - cfg_.origin_z) * inv_cell_size_, 0, max_cz);
    const core::i32 cz1 = floor_to_i32_clamped(((qz + radius) - cfg_.origin_z) * inv_cell_size_, 0, max_cz);

    const core::f32 r_sq   = radius * radius;
    const core::f32 cos_sq = cos_half_angle * cos_half_angle;
    const bool narrow_cone = (cos_half_angle >= 0.0f);

    const core::f32* sx = sorted_x_.data();
    const core::f32* sz = sorted_z_.data();
    const SortedEntityAux* saux = sorted_aux_.data();

#if defined(__AVX2__)
    const __m256 v_qx    = _mm256_set1_ps(qx);
    const __m256 v_qz    = _mm256_set1_ps(qz);
    const __m256 v_ux    = _mm256_set1_ps(ux);
    const __m256 v_uz    = _mm256_set1_ps(uz);
    const __m256 v_rsq   = _mm256_set1_ps(r_sq);
    const __m256 v_cossq = _mm256_set1_ps(cos_sq);
    const __m256 v_zero  = _mm256_setzero_ps();
#elif defined(__aarch64__) || defined(_M_ARM64)
    const float32x4_t v_qx    = vdupq_n_f32(qx);
    const float32x4_t v_qz    = vdupq_n_f32(qz);
    const float32x4_t v_ux    = vdupq_n_f32(ux);
    const float32x4_t v_uz    = vdupq_n_f32(uz);
    const float32x4_t v_rsq   = vdupq_n_f32(r_sq);
    const float32x4_t v_cossq = vdupq_n_f32(cos_sq);
    const float32x4_t v_zero  = vdupq_n_f32(0.0f);
    const uint32x4_t  v_bit   = {1u, 2u, 4u, 8u};
#endif

    core::u32 written = 0u;
    for (core::i32 cz = cz0; cz <= cz1; ++cz) {
        const core::u32 row_base = (static_cast<core::u32>(layer_id) * cfg_.grid_h +
                                    static_cast<core::u32>(cz)) * cfg_.grid_w;
        core::u32 idx = cell_start_[row_base + static_cast<core::u32>(cx0)];
        const core::u32 e = cell_end_[row_base + static_cast<core::u32>(cx1)];

#if defined(__AVX2__)
        for (; idx + 8u <= e; idx += 8u) {
            const __m256 dx     = _mm256_sub_ps(_mm256_loadu_ps(sx + idx), v_qx);
            const __m256 dz     = _mm256_sub_ps(_mm256_loadu_ps(sz + idx), v_qz);
            const __m256 d2     = _mm256_add_ps(_mm256_mul_ps(dx, dx), _mm256_mul_ps(dz, dz));
            const __m256 in_rad = _mm256_cmp_ps(d2, v_rsq, _CMP_LE_OQ);
            if (_mm256_movemask_ps(in_rad) == 0) continue;

            const __m256 dot_v   = _mm256_add_ps(_mm256_mul_ps(dx, v_ux), _mm256_mul_ps(dz, v_uz));
            const __m256 dot_sq  = _mm256_mul_ps(dot_v, dot_v);
            const __m256 rhs     = _mm256_mul_ps(d2, v_cossq);
            const __m256 pos_dot = _mm256_cmp_ps(dot_v, v_zero, _CMP_GE_OQ);
            __m256 in_cone;
            if (narrow_cone) {
                in_cone = _mm256_and_ps(pos_dot, _mm256_cmp_ps(dot_sq, rhs, _CMP_GE_OQ));
            } else {
                in_cone = _mm256_or_ps(pos_dot, _mm256_cmp_ps(dot_sq, rhs, _CMP_LE_OQ));
            }
            const int mask = _mm256_movemask_ps(_mm256_and_ps(in_rad, in_cone));
            if (mask != 0) {
                core::u32 bits = static_cast<core::u32>(mask);
                while (bits != 0u) {
                    const core::u32 lane = static_cast<core::u32>(__builtin_ctz(bits));
                    bits &= (bits - 1u);
                    if (written < max_out) out_ids[written++] = saux[idx + lane].entity_id;
                    else return written;
                }
            }
        }
#elif defined(__aarch64__) || defined(_M_ARM64)
        for (; idx + 4u <= e; idx += 4u) {
            const float32x4_t dx     = vsubq_f32(vld1q_f32(sx + idx), v_qx);
            const float32x4_t dz     = vsubq_f32(vld1q_f32(sz + idx), v_qz);
            const float32x4_t d2     = vaddq_f32(vmulq_f32(dx, dx), vmulq_f32(dz, dz));
            const uint32x4_t  in_rad = vcleq_f32(d2, v_rsq);
            if (vaddvq_u32(vandq_u32(in_rad, v_bit)) == 0u) continue;

            const float32x4_t dot_v   = vaddq_f32(vmulq_f32(dx, v_ux), vmulq_f32(dz, v_uz));
            const float32x4_t dot_sq  = vmulq_f32(dot_v, dot_v);
            const float32x4_t rhs     = vmulq_f32(d2, v_cossq);
            const uint32x4_t  pos_dot = vcgeq_f32(dot_v, v_zero);
            uint32x4_t in_cone;
            if (narrow_cone) {
                in_cone = vandq_u32(pos_dot, vcgeq_f32(dot_sq, rhs));
            } else {
                in_cone = vorrq_u32(pos_dot, vcleq_f32(dot_sq, rhs));
            }
            core::u32 bits = vaddvq_u32(vandq_u32(vandq_u32(in_rad, in_cone), v_bit));
            while (bits != 0u) {
                const core::u32 lane = static_cast<core::u32>(__builtin_ctz(bits));
                bits &= (bits - 1u);
                if (written < max_out) out_ids[written++] = saux[idx + lane].entity_id;
                else return written;
            }
        }
#endif
        for (; idx < e; ++idx) {
            const core::f32 dx = sx[idx] - qx;
            const core::f32 dz = sz[idx] - qz;
            const core::f32 d2 = (dx * dx) + (dz * dz);
            if (d2 > r_sq) continue;
            const core::f32 dot_v = (dx * ux) + (dz * uz);
            const bool in_cone = narrow_cone
                                     ? ((dot_v >= 0.0f) && ((dot_v * dot_v) >= (d2 * cos_sq)))
                                     : ((dot_v >= 0.0f) || ((dot_v * dot_v) <= (d2 * cos_sq)));
            if (in_cone) {
                if (written < max_out) out_ids[written++] = saux[idx].entity_id;
                else return written;
            }
        }
    }
    return written;
}

core::u64 UniformSpatialGrid2D::count_overlapping_pairs() const noexcept {
    if (entity_count_ == 0u || total_cells_ == 0u) return 0u;
    const core::i32 gw = static_cast<core::i32>(cfg_.grid_w);
    const core::i32 gh = static_cast<core::i32>(cfg_.grid_h);
    const core::f32* sx = sorted_x_.data();
    const core::f32* sz = sorted_z_.data();
    const SortedEntityAux* saux = sorted_aux_.data();

    core::u64 pairs = 0u;
    for (core::u32 ly = 0u; ly < cfg_.num_layers; ++ly) {
        const core::u32 layer_base = ly * cfg_.grid_h * cfg_.grid_w;
        for (core::i32 cz = 0; cz < gh; ++cz) {
            for (core::i32 cx = 0; cx < gw; ++cx) {
                const core::u32 c = layer_base + static_cast<core::u32>(cz * gw + cx);
                const core::u32 b = cell_start_[c];
                const core::u32 e = cell_end_[c];
                if (b == e) continue;

                const core::i32 nz0 = (cz > 0) ? (cz - 1) : 0;
                const core::i32 nz1 = (cz + 1 < gh) ? (cz + 1) : (gh - 1);
                const core::i32 nx0 = (cx > 0) ? (cx - 1) : 0;
                const core::i32 nx1 = (cx + 1 < gw) ? (cx + 1) : (gw - 1);

                for (core::u32 i = b; i < e; ++i) {
                    const core::u32 id_a = saux[i].entity_id;
                    const core::f32 ax = sx[i], az = sz[i], ar = saux[i].r;
                    for (core::i32 nz = nz0; nz <= nz1; ++nz) {
                        const core::u32 row_base = layer_base + static_cast<core::u32>(nz) * cfg_.grid_w;
                        const core::u32 nb = cell_start_[row_base + static_cast<core::u32>(nx0)];
                        const core::u32 ne = cell_end_[row_base + static_cast<core::u32>(nx1)];
                        for (core::u32 j = nb; j < ne; ++j) {
                            if (saux[j].entity_id <= id_a) continue;
                            const core::f32 dx = sx[j] - ax;
                            const core::f32 dz = sz[j] - az;
                            const core::f32 rsum = ar + saux[j].r;
                            const core::f32 d2 = (dx * dx) + (dz * dz);
                            if (d2 < (rsum * rsum) * 0.96f) {
                                ++pairs;
                            }
                        }
                    }
                }
            }
        }
    }
    return pairs;
}

// ============================================================================
// Deterministic Grid LOS & Fog-of-War
// ============================================================================
bool raycast_grid_los(const OccluderGrid2D& grid,
                      core::f32 x0, core::f32 z0,
                      core::f32 x1, core::f32 z1,
                      core::u8 viewer_height) noexcept {
    if (grid.width == 0u || grid.height == 0u) return false;
    const core::i64 fx0 = world_to_fixed16(x0, grid.origin_x, grid.inv_cell_size);
    const core::i64 fz0 = world_to_fixed16(z0, grid.origin_z, grid.inv_cell_size);
    const core::i64 fx1 = world_to_fixed16(x1, grid.origin_x, grid.inv_cell_size);
    const core::i64 fz1 = world_to_fixed16(z1, grid.origin_z, grid.inv_cell_size);
    return dda_los_cell_trace(grid, fx0, fz0, fx1, fz1, viewer_height, nullptr);
}

static void trace_observer_fow(const OccluderGrid2D& grid,
                               const VisionObserver& obs,
                               core::u64* vis_words) noexcept {
    const core::i64 fx0 = world_to_fixed16(obs.x, grid.origin_x, grid.inv_cell_size);
    const core::i64 fz0 = world_to_fixed16(obs.z, grid.origin_z, grid.inv_cell_size);
    const core::i32 cx0 = static_cast<core::i32>(fx0 >> 16);
    const core::i32 cz0 = static_cast<core::i32>(fz0 >> 16);
    const core::i32 w   = static_cast<core::i32>(grid.width);
    const core::i32 h   = static_cast<core::i32>(grid.height);
    if (cx0 < 0 || cx0 >= w || cz0 < 0 || cz0 >= h) return;

    const core::f32 r_cells_f = det_max(0.0f, obs.vision_radius * grid.inv_cell_size);
    const core::i32 r_cells   = floor_to_i32_clamped(r_cells_f, 0, (w > h ? w : h));
    if (r_cells == 0) {
        (void)dda_los_cell_trace(grid, fx0, fz0, fx0, fz0, obs.viewer_height, vis_words);
        return;
    }

    const core::i32 r2 = r_cells * r_cells;
    // Cast exact integer DDA rays to the perimeter of the vision box (clamped to circle radius),
    // marking every visible cell traversed before hitting an occluder.
    const auto cast_to_cell = [&](core::i32 tx, core::i32 tz) noexcept {
        const core::i32 dx = tx - cx0;
        const core::i32 dz = tz - cz0;
        if (dx * dx + dz * dz > r2) {
            // Pull endpoint onto discrete circle boundary using pure integer scaling
            const core::f32 d = ieee_sqrt_f32(static_cast<core::f32>(dx * dx + dz * dz));
            if (d <= 1e-6f) return;
            const core::f32 scale = static_cast<core::f32>(r_cells) / d;
            tx = cx0 + floor_to_i32_clamped(static_cast<core::f32>(dx) * scale + 0.5f, -w, w);
            tz = cz0 + floor_to_i32_clamped(static_cast<core::f32>(dz) * scale + 0.5f, -h, h);
        }
        if (tx < 0) tx = 0; else if (tx >= w) tx = w - 1;
        if (tz < 0) tz = 0; else if (tz >= h) tz = h - 1;
        const core::i64 fx1 = (static_cast<core::i64>(tx) << 16) + 32768LL;
        const core::i64 fz1 = (static_cast<core::i64>(tz) << 16) + 32768LL;
        (void)dda_los_cell_trace(grid, fx0, fz0, fx1, fz1, obs.viewer_height, vis_words);
    };

    for (core::i32 dx = -r_cells; dx <= r_cells; ++dx) {
        cast_to_cell(cx0 + dx, cz0 - r_cells);
        cast_to_cell(cx0 + dx, cz0 + r_cells);
    }
    for (core::i32 dz = -r_cells + 1; dz <= r_cells - 1; ++dz) {
        cast_to_cell(cx0 - r_cells, cz0 + dz);
        cast_to_cell(cx0 + r_cells, cz0 + dz);
    }
}

void compute_fog_of_war_zero_alloc(const OccluderGrid2D& grid,
                                   const VisionObserver* observers,
                                   core::u32 observer_count,
                                   core::u64* out_vis_words,
                                   FogOfWarScratch& scratch,
                                   core::u32 num_threads,
                                   core::DeterministicThreadPool* pool) noexcept {
    const core::usize words = grid.word_count();
    if (out_vis_words == nullptr || words == 0u) return;
    std::memset(out_vis_words, 0, words * sizeof(core::u64));
    if (observers == nullptr || observer_count == 0u) return;

    const core::u32 eff = (num_threads <= 1u || observer_count < 4u || scratch.max_workers <= 1u ||
                           scratch.words_per_worker < words)
                              ? 1u
                              : ((num_threads <= scratch.max_workers) ? num_threads : scratch.max_workers);

    if (eff <= 1u) {
        for (core::u32 i = 0u; i < observer_count; ++i) {
            trace_observer_fow(grid, observers[i], out_vis_words);
        }
        return;
    }

    core::DeterministicThreadPool& tp =
        (pool != nullptr) ? *pool : core::shared_deterministic_pool(eff);
    tp.ensure_workers(eff);

    const core::usize stride = scratch.words_per_worker;
    std::memset(scratch.worker_words.data(), 0,
                static_cast<core::usize>(eff) * stride * sizeof(core::u64));

    tp.parallel_for_static_ranges(
        observer_count, eff,
        [&](core::u32 wid, core::usize begin, core::usize end) noexcept {
            core::u64* local_vis = scratch.worker_words.data() + static_cast<core::usize>(wid) * stride;
            for (core::usize i = begin; i < end; ++i) {
                trace_observer_fow(grid, observers[i], local_vis);
            }
        });

    // Commutative & associative bitwise OR reduction -> 100% 0-bit identical across 1T == 8T.
    for (core::u32 w = 0u; w < eff; ++w) {
        const core::u64* local_vis = scratch.worker_words.data() + static_cast<core::usize>(w) * stride;
        for (core::usize k = 0u; k < words; ++k) {
            out_vis_words[k] |= local_vis[k];
        }
    }
}

void compute_fog_of_war(const OccluderGrid2D& grid,
                        const VisionObserver* observers,
                        core::u32 observer_count,
                        core::u64* out_vis_words,
                        core::u32 num_threads,
                        core::DeterministicThreadPool* pool) {
    FogOfWarScratch scratch;
    if (num_threads > 1u && observer_count >= 4u) {
        scratch.prepare(grid.word_count(), num_threads);
    }
    compute_fog_of_war_zero_alloc(grid, observers, observer_count, out_vis_words, scratch, num_threads, pool);
}

// ============================================================================
// Deterministic Planar ORCA Crowd Avoidance (20,000+ entities, L1-local SoA)
// ============================================================================
bool step_crowd_avoidance_checked(const UniformSpatialGrid2D& grid,
                                  const CrowdAvoidanceIO& io,
                                  const CrowdAvoidanceConfig& cfg,
                                  core::u32 num_threads,
                                  core::DeterministicThreadPool* pool) noexcept {
    if (!core::is_finite_f32(cfg.dt) || cfg.dt < 0.0f ||
        !core::is_finite_f32(cfg.time_horizon) || cfg.time_horizon <= 0.0f ||
        !core::is_finite_f32(cfg.neighbor_dist) || cfg.neighbor_dist < 0.0f) {
        return false;
    }
    if (cfg.clamp_bounds != 0u) {
        if (!core::is_finite_f32(cfg.min_x) || !core::is_finite_f32(cfg.max_x) ||
            !core::is_finite_f32(cfg.min_z) || !core::is_finite_f32(cfg.max_z) ||
            cfg.min_x > cfg.max_x || cfg.min_z > cfg.max_z) {
            return false;
        }
    }
    if (io.count == 0u) {
        return grid.entity_count() == 0u;
    }
    if (grid.entity_count() != io.count || grid.total_cells() == 0u) {
        return false;
    }
    if (io.pos_x == nullptr || io.pos_z == nullptr ||
        io.vel_x == nullptr || io.vel_z == nullptr ||
        io.pref_vx == nullptr || io.pref_vz == nullptr ||
        io.radii == nullptr || io.max_speed == nullptr ||
        io.out_vx == nullptr || io.out_vz == nullptr ||
        io.out_pos_x == nullptr || io.out_pos_z == nullptr) {
        return false;
    }

    const core::u32 n = io.count;
    // True zero-displacement no-advance step when dt == 0.0f.
    if (cfg.dt == 0.0f) {
        for (core::u32 id = 0u; id < n; ++id) {
            io.out_vx[id]    = core::canonical_zero(io.vel_x[id]);
            io.out_vz[id]    = core::canonical_zero(io.vel_z[id]);
            io.out_pos_x[id] = core::canonical_zero(io.pos_x[id]);
            io.out_pos_z[id] = core::canonical_zero(io.pos_z[id]);
        }
        return true;
    }

    const core::f32 dt = cfg.dt;
    const core::f32 inv_dt = 1.0f / dt;
    const core::f32 inv_tau = 1.0f / cfg.time_horizon;
    const core::f32 neighbor_dist = cfg.neighbor_dist;
    const core::f32 neighbor_dist_sq = neighbor_dist * neighbor_dist;
    const core::u32 max_k = (cfg.max_neighbors == 0u)
                                ? 1u
                                : ((cfg.max_neighbors > kHardMaxNeighbors) ? kHardMaxNeighbors : cfg.max_neighbors);

    const SpatialGridConfig& gcfg = grid.config();
    const core::f32 inv_cs = grid.inv_cell_size();
    const core::f32 ratio = neighbor_dist * inv_cs;
    const core::f32 rfloor = core::det_floor(ratio);
    const core::i32 cell_radius = (neighbor_dist <= 0.0f)
        ? 0
        : std::max<core::i32>(1, (ratio > rfloor) ? (static_cast<core::i32>(rfloor) + 1)
                                                  : static_cast<core::i32>(rfloor));

    const core::i32 gw = static_cast<core::i32>(gcfg.grid_w);
    const core::i32 gh = static_cast<core::i32>(gcfg.grid_h);
    const core::u32 gw_u = gcfg.grid_w;
    const core::u32 gh_u = gcfg.grid_h;
    const core::u32 cell_stride_layer = gw_u * gh_u;

    const core::f32*       sx      = grid.sorted_x();
    const core::f32*       sz      = grid.sorted_z();
    const SortedEntityAux* saux    = grid.sorted_aux();
    const core::u32*       cstarts = grid.cell_starts();
    const core::u32*       cends   = grid.cell_ends();
    const core::u32        total_c = grid.total_cells();

    auto process_range = [&](core::u32 /*wid*/, core::usize begin, core::usize end) noexcept {
        if (begin >= end) return;
        NeighborEntry neighbors[kHardMaxNeighbors];
        OrcaLine      orca_lines[kHardMaxNeighbors];

        // Locate starting cell once via binary search; advance monotonically with 0 divisions!
        core::u32 cur_c = static_cast<core::u32>(
            std::upper_bound(cends, cends + total_c, static_cast<core::u32>(begin)) - cends);
        core::u32 cur_ly = cur_c / cell_stride_layer;
        core::u32 cur_rem = cur_c - cur_ly * cell_stride_layer;
        core::i32 cur_cz = static_cast<core::i32>(cur_rem / gw_u);
        core::i32 cur_cx = static_cast<core::i32>(cur_rem - static_cast<core::u32>(cur_cz) * gw_u);

        constexpr core::usize kMaxRowSpans = 17u;
        core::u32 row_beg[kMaxRowSpans];
        core::u32 row_end[kMaxRowSpans];
        core::u32 row_cnt = 0u;
        bool      rows_cached = true;
        core::i32 cur_nx0 = 0, cur_nx1 = 0, cur_nz0 = 0, cur_nz1 = 0;
        core::u32 cur_layer_base = 0u;
        core::u32 cur_c_end = 0u;

        auto refresh_cell_rows = [&]() noexcept {
            cur_c_end = cends[cur_c];
            cur_nx0 = (cur_cx - cell_radius > 0) ? (cur_cx - cell_radius) : 0;
            cur_nx1 = (cur_cx + cell_radius < gw - 1) ? (cur_cx + cell_radius) : (gw - 1);
            cur_nz0 = (cur_cz - cell_radius > 0) ? (cur_cz - cell_radius) : 0;
            cur_nz1 = (cur_cz + cell_radius < gh - 1) ? (cur_cz + cell_radius) : (gh - 1);
            cur_layer_base = cur_ly * cell_stride_layer;
            row_cnt = 0u;
            rows_cached = true;
            for (core::i32 nz = cur_nz0; nz <= cur_nz1; ++nz) {
                const core::u32 row_base = cur_layer_base + static_cast<core::u32>(nz) * gw_u;
                const core::u32 rb = cstarts[row_base + static_cast<core::u32>(cur_nx0)];
                const core::u32 re = cends[row_base + static_cast<core::u32>(cur_nx1)];
                if (rb < re) {
                    if (row_cnt < kMaxRowSpans) {
                        row_beg[row_cnt] = rb;
                        row_end[row_cnt] = re;
                        ++row_cnt;
                    } else {
                        rows_cached = false;
                        break;
                    }
                }
            }
        };
        refresh_cell_rows();

        for (core::usize s_idx = begin; s_idx < end; ++s_idx) {
            if (static_cast<core::u32>(s_idx) >= cur_c_end) {
                do {
                    ++cur_c;
                    ++cur_cx;
                    if (cur_cx == gw) {
                        cur_cx = 0;
                        ++cur_cz;
                        if (cur_cz == gh) {
                            cur_cz = 0;
                            ++cur_ly;
                        }
                    }
                } while (cur_c < total_c && cends[cur_c] <= static_cast<core::u32>(s_idx));
                refresh_cell_rows();
            }

            const SortedEntityAux self_aux = saux[s_idx];
            const core::u32 id  = self_aux.entity_id;
            if (id >= n) continue;
            const core::f32 px  = sx[s_idx];
            const core::f32 pz  = sz[s_idx];
            const core::f32 vx  = self_aux.vx;
            const core::f32 vz  = self_aux.vz;
            const core::f32 rad = self_aux.r;
            const core::f32 max_spd = io.max_speed[id];
            const Vec2 pref{io.pref_vx[id], io.pref_vz[id]};

            core::u32 k_count = 0u;
            bool is_sorted = false;
            core::f32 cur_max_d2 = neighbor_dist_sq;

#if defined(__AVX2__)
            const __m256 v_px = _mm256_set1_ps(px);
            const __m256 v_pz = _mm256_set1_ps(pz);
            __m256 v_thr      = _mm256_set1_ps(cur_max_d2);
#elif defined(__aarch64__) || defined(_M_ARM64)
            const float32x4_t v_px  = vdupq_n_f32(px);
            const float32x4_t v_pz  = vdupq_n_f32(pz);
            float32x4_t       v_thr = vdupq_n_f32(cur_max_d2);
            const uint32x4_t  v_bit = {1u, 2u, 4u, 8u};
#endif

            auto add_candidate = [&](core::f32 cand_d2, core::u32 n_sidx) noexcept {
                if (n_sidx == static_cast<core::u32>(s_idx) || cand_d2 > cur_max_d2) return;
                const core::u32 n_eid = saux[n_sidx].entity_id;
                const core::u64 n_key = make_neighbor_key(cand_d2, n_eid);
                if (k_count < max_k) {
                    neighbors[k_count++] = NeighborEntry{n_key, cand_d2, n_sidx};
                    return;
                }
                if (!is_sorted) {
                    sort_neighbors_by_key(neighbors, max_k);
                    is_sorted = true;
                }
                insert_sorted_top_k(neighbors, max_k, n_key, cand_d2, n_sidx);
                cur_max_d2 = neighbors[max_k - 1u].dist_sq;
#if defined(__AVX2__)
                v_thr = _mm256_set1_ps(cur_max_d2);
#elif defined(__aarch64__) || defined(_M_ARM64)
                v_thr = vdupq_n_f32(cur_max_d2);
#endif
            };

            auto scan_row_span = [&](core::u32 j, core::u32 je) noexcept {
#if defined(__AVX2__)
                // sorted_x_ and sorted_z_ are +8 padded so short rows (1..7) execute in 1 AVX2 block!
                for (; j < je; j += 8u) {
                    const core::u32 rem = je - j;
                    const __m256 dx = _mm256_sub_ps(_mm256_loadu_ps(sx + j), v_px);
                    const __m256 dz = _mm256_sub_ps(_mm256_loadu_ps(sz + j), v_pz);
                    const __m256 d2 = _mm256_add_ps(_mm256_mul_ps(dx, dx), _mm256_mul_ps(dz, dz));
                    core::u32 bits = static_cast<core::u32>(
                        _mm256_movemask_ps(_mm256_cmp_ps(d2, v_thr, _CMP_LE_OQ)));
                    if (rem < 8u) bits &= ((1u << rem) - 1u);
                    if (bits != 0u) {
                        alignas(32) core::f32 d2_arr[8];
                        _mm256_store_ps(d2_arr, d2);
                        while (bits != 0u) {
                            const core::u32 lane = static_cast<core::u32>(__builtin_ctz(bits));
                            bits &= (bits - 1u);
                            add_candidate(d2_arr[lane], j + lane);
                        }
                    }
                }
#elif defined(__aarch64__) || defined(_M_ARM64)
                for (; j < je; j += 4u) {
                    const core::u32 rem = je - j;
                    const float32x4_t dx = vsubq_f32(vld1q_f32(sx + j), v_px);
                    const float32x4_t dz = vsubq_f32(vld1q_f32(sz + j), v_pz);
                    const float32x4_t d2 = vaddq_f32(vmulq_f32(dx, dx), vmulq_f32(dz, dz));
                    core::u32 bits       = vaddvq_u32(vandq_u32(vcleq_f32(d2, v_thr), v_bit));
                    if (rem < 4u) bits &= ((1u << rem) - 1u);
                    if (bits != 0u) {
                        alignas(16) core::f32 d2_arr[4];
                        vst1q_f32(d2_arr, d2);
                        while (bits != 0u) {
                            const core::u32 lane = static_cast<core::u32>(__builtin_ctz(bits));
                            bits &= (bits - 1u);
                            add_candidate(d2_arr[lane], j + lane);
                        }
                    }
                }
#else
                for (; j < je; ++j) {
                    const core::f32 dx = sx[j] - px;
                    const core::f32 dz = sz[j] - pz;
                    const core::f32 d2 = (dx * dx) + (dz * dz);
                    if (d2 <= cur_max_d2) {
                        add_candidate(d2, j);
                    }
                }
#endif
            };

            if (neighbor_dist > 0.0f) {
                if (rows_cached) {
                    for (core::u32 r_i = 0u; r_i < row_cnt; ++r_i) {
                        scan_row_span(row_beg[r_i], row_end[r_i]);
                    }
                } else {
                    for (core::i32 nz = cur_nz0; nz <= cur_nz1; ++nz) {
                        const core::u32 row_base = cur_layer_base + static_cast<core::u32>(nz) * gw_u;
                        const core::u32 rb = cstarts[row_base + static_cast<core::u32>(cur_nx0)];
                        const core::u32 re = cends[row_base + static_cast<core::u32>(cur_nx1)];
                        if (rb < re) {
                            scan_row_span(rb, re);
                        }
                    }
                }
            }

            if (!is_sorted && k_count > 1u) {
                sort_neighbors_by_key(neighbors, k_count);
            }

            Vec2 new_vel = pref;
            if (k_count == 0u) {
                const core::f32 psq = v2_len_sq(new_vel);
                if (psq > (max_spd * max_spd)) {
                    const core::f32 pl = ieee_sqrt_f32(psq);
                    new_vel = (pl > 1e-6f) ? v2_mul(new_vel, max_spd / pl) : Vec2{0.0f, 0.0f};
                }
            } else {
                // Gather neighbor SoA into 32B-aligned L1 stack buffers for SIMD batched IEEE-754 sqrt/div.
                alignas(32) core::f32 nb_rx[kHardMaxNeighbors];
                alignas(32) core::f32 nb_rz[kHardMaxNeighbors];
                alignas(32) core::f32 nb_rvx[kHardMaxNeighbors];
                alignas(32) core::f32 nb_rvz[kHardMaxNeighbors];
                alignas(32) core::f32 nb_d2[kHardMaxNeighbors];
                alignas(32) core::f32 nb_cr[kHardMaxNeighbors];
                core::u32             nb_oe[kHardMaxNeighbors];

                for (core::u32 ni = 0u; ni < k_count; ++ni) {
                    const core::u32 os = neighbors[ni].sorted_idx;
                    const SortedEntityAux& oaux = saux[os];
                    nb_rx[ni]  = sx[os] - px;
                    nb_rz[ni]  = sz[os] - pz;
                    nb_rvx[ni] = vx - oaux.vx;
                    nb_rvz[ni] = vz - oaux.vz;
                    nb_d2[ni]  = neighbors[ni].dist_sq;
                    nb_cr[ni]  = rad + oaux.r;
                    nb_oe[ni]  = oaux.entity_id;
                }

                auto build_special_orca_line = [&](core::u32 ni) noexcept {
                    const Vec2 rel_pos{nb_rx[ni], nb_rz[ni]};
                    const Vec2 rel_vel{nb_rvx[ni], nb_rvz[ni]};
                    const core::f32 dist_sq   = nb_d2[ni];
                    const core::f32 comb_r    = nb_cr[ni];
                    const core::f32 comb_r_sq = comb_r * comb_r;
                    const core::u32 oe        = nb_oe[ni];
                    OrcaLine line{};
                    Vec2 u{};
                    if (dist_sq > comb_r_sq) {
                        const Vec2 w = v2_sub(rel_vel, v2_mul(rel_pos, inv_tau));
                        const core::f32 w_len_sq = v2_len_sq(w);
                        const core::f32 w_len = ieee_sqrt_f32(w_len_sq);
                        const Vec2 unit_w = (w_len > 1e-6f) ? v2_mul(w, 1.0f / w_len) : Vec2{1.0f, 0.0f};
                        line.dir = {unit_w.z, -unit_w.x};
                        u = v2_mul(unit_w, (comb_r * inv_tau) - w_len);
                    } else {
                        const Vec2 w = v2_sub(rel_vel, v2_mul(rel_pos, inv_dt));
                        const core::f32 w_len_sq = v2_len_sq(w);
                        const core::f32 w_len = ieee_sqrt_f32(w_len_sq);
                        Vec2 unit_w{};
                        if (w_len > 1e-6f) {
                            unit_w = v2_mul(w, 1.0f / w_len);
                        } else if (dist_sq > 1e-12f) {
                            const core::f32 inv_d = 1.0f / ieee_sqrt_f32(dist_sq);
                            unit_w = {-rel_pos.x * inv_d, -rel_pos.z * inv_d};
                        } else {
                            unit_w = (id < oe) ? Vec2{-1.0f, 0.0f} : Vec2{1.0f, 0.0f};
                        }
                        line.dir = {unit_w.z, -unit_w.x};
                        u = v2_mul(unit_w, (comb_r * inv_dt) - w_len);
                    }
                    line.point = {vx + (0.5f * u.x), vz + (0.5f * u.z)};
                    orca_lines[ni] = line;
                };

#if defined(__AVX2__)
                // Pad tail of 8-wide block with safe dummy values (zero NaN/div-by-zero).
                const core::u32 pad_end = (k_count + 7u) & ~7u;
                for (core::u32 ni = k_count; ni < pad_end; ++ni) {
                    nb_rx[ni] = 2.0f; nb_rz[ni] = 0.0f;
                    nb_rvx[ni] = 0.0f; nb_rvz[ni] = 0.0f;
                    nb_d2[ni] = 4.0f; nb_cr[ni] = 0.5f;
                }
                const __m256 v_inv_tau = _mm256_set1_ps(inv_tau);
                const __m256 v_zero    = _mm256_setzero_ps();
                const __m256 v_one     = _mm256_set1_ps(1.0f);
                const __m256 v_half    = _mm256_set1_ps(0.5f);
                const __m256 v_eps     = _mm256_set1_ps(1e-12f);
                const __m256 v_vx      = _mm256_set1_ps(vx);
                const __m256 v_vz      = _mm256_set1_ps(vz);
                const __m256 v_signbit = _mm256_set1_ps(-0.0f);

                for (core::u32 base = 0u; base < k_count; base += 8u) {
                    const core::u32 rem = k_count - base;
                    const core::u32 valid_mask = (rem >= 8u) ? 0xFFu : ((1u << rem) - 1u);

                    const __m256 rx  = _mm256_load_ps(nb_rx + base);
                    const __m256 rz  = _mm256_load_ps(nb_rz + base);
                    const __m256 rvx = _mm256_load_ps(nb_rvx + base);
                    const __m256 rvz = _mm256_load_ps(nb_rvz + base);
                    const __m256 d2  = _mm256_load_ps(nb_d2 + base);
                    const __m256 cr  = _mm256_load_ps(nb_cr + base);
                    const __m256 cr2 = _mm256_mul_ps(cr, cr);

                    const __m256 wx = _mm256_sub_ps(rvx, _mm256_mul_ps(rx, v_inv_tau));
                    const __m256 wz = _mm256_sub_ps(rvz, _mm256_mul_ps(rz, v_inv_tau));
                    const __m256 w2 = _mm256_add_ps(_mm256_mul_ps(wx, wx), _mm256_mul_ps(wz, wz));
                    const __m256 dp = _mm256_add_ps(_mm256_mul_ps(wx, rx), _mm256_mul_ps(wz, rz));

                    const __m256 non_coll  = _mm256_cmp_ps(d2, cr2, _CMP_GT_OQ);
                    const __m256 is_cutoff = _mm256_and_ps(
                        _mm256_cmp_ps(dp, v_zero, _CMP_LT_OQ),
                        _mm256_cmp_ps(_mm256_mul_ps(dp, dp), _mm256_mul_ps(cr2, w2), _CMP_GT_OQ));
                    const __m256 leg_ok = _mm256_andnot_ps(is_cutoff, non_coll);

                    const __m256 diff   = _mm256_max_ps(_mm256_sub_ps(d2, cr2), v_zero);
                    const __m256 leg    = _mm256_sqrt_ps(diff);
                    const __m256 inv_d2 = _mm256_div_ps(v_one, _mm256_max_ps(d2, v_eps));

                    const __m256 det_rw = _mm256_sub_ps(_mm256_mul_ps(rx, wz), _mm256_mul_ps(rz, wx));
                    const __m256 is_pos = _mm256_cmp_ps(det_rw, v_zero, _CMP_GT_OQ);
                    const __m256 s_leg  = _mm256_blendv_ps(_mm256_xor_ps(leg, v_signbit), leg, is_pos);

                    const __m256 dir_x = _mm256_mul_ps(
                        _mm256_sub_ps(_mm256_mul_ps(rx, s_leg), _mm256_mul_ps(rz, cr)), inv_d2);
                    const __m256 dir_z = _mm256_mul_ps(
                        _mm256_add_ps(_mm256_mul_ps(rx, cr), _mm256_mul_ps(rz, s_leg)), inv_d2);
                    const __m256 dot2 = _mm256_add_ps(_mm256_mul_ps(rvx, dir_x), _mm256_mul_ps(rvz, dir_z));
                    const __m256 ux   = _mm256_sub_ps(_mm256_mul_ps(dir_x, dot2), rvx);
                    const __m256 uz   = _mm256_sub_ps(_mm256_mul_ps(dir_z, dot2), rvz);
                    const __m256 ptx  = _mm256_add_ps(v_vx, _mm256_mul_ps(v_half, ux));
                    const __m256 ptz  = _mm256_add_ps(v_vz, _mm256_mul_ps(v_half, uz));

                    alignas(32) core::f32 ptx_a[8], ptz_a[8], dx_a[8], dz_a[8];
                    _mm256_store_ps(ptx_a, ptx);
                    _mm256_store_ps(ptz_a, ptz);
                    _mm256_store_ps(dx_a, dir_x);
                    _mm256_store_ps(dz_a, dir_z);

                    const core::u32 lim = (rem < 8u) ? rem : 8u;
                    for (core::u32 lane = 0u; lane < lim; ++lane) {
                        orca_lines[base + lane] = OrcaLine{{ptx_a[lane], ptz_a[lane]}, {dx_a[lane], dz_a[lane]}};
                    }

                    core::u32 special = (~static_cast<core::u32>(_mm256_movemask_ps(leg_ok))) & valid_mask;
                    while (special != 0u) {
                        const core::u32 lane = static_cast<core::u32>(__builtin_ctz(special));
                        special &= (special - 1u);
                        build_special_orca_line(base + lane);
                    }
                }
#elif defined(__aarch64__) || defined(_M_ARM64)
                const core::u32 pad_end = (k_count + 3u) & ~3u;
                for (core::u32 ni = k_count; ni < pad_end; ++ni) {
                    nb_rx[ni] = 2.0f; nb_rz[ni] = 0.0f;
                    nb_rvx[ni] = 0.0f; nb_rvz[ni] = 0.0f;
                    nb_d2[ni] = 4.0f; nb_cr[ni] = 0.5f;
                }
                const float32x4_t v_inv_tau = vdupq_n_f32(inv_tau);
                const float32x4_t v_zero    = vdupq_n_f32(0.0f);
                const float32x4_t v_one     = vdupq_n_f32(1.0f);
                const float32x4_t v_half    = vdupq_n_f32(0.5f);
                const float32x4_t v_eps     = vdupq_n_f32(1e-12f);
                const float32x4_t v_vx      = vdupq_n_f32(vx);
                const float32x4_t v_vz      = vdupq_n_f32(vz);

                for (core::u32 base = 0u; base < k_count; base += 4u) {
                    const core::u32 rem = k_count - base;
                    const core::u32 valid_mask = (rem >= 4u) ? 0xFu : ((1u << rem) - 1u);

                    const float32x4_t rx  = vld1q_f32(nb_rx + base);
                    const float32x4_t rz  = vld1q_f32(nb_rz + base);
                    const float32x4_t rvx = vld1q_f32(nb_rvx + base);
                    const float32x4_t rvz = vld1q_f32(nb_rvz + base);
                    const float32x4_t d2  = vld1q_f32(nb_d2 + base);
                    const float32x4_t cr  = vld1q_f32(nb_cr + base);
                    const float32x4_t cr2 = vmulq_f32(cr, cr);

                    const float32x4_t wx = vsubq_f32(rvx, vmulq_f32(rx, v_inv_tau));
                    const float32x4_t wz = vsubq_f32(rvz, vmulq_f32(rz, v_inv_tau));
                    const float32x4_t w2 = vaddq_f32(vmulq_f32(wx, wx), vmulq_f32(wz, wz));
                    const float32x4_t dp = vaddq_f32(vmulq_f32(wx, rx), vmulq_f32(wz, rz));

                    const uint32x4_t non_coll  = vcgtq_f32(d2, cr2);
                    const uint32x4_t is_cutoff = vandq_u32(
                        vcltq_f32(dp, v_zero),
                        vcgtq_f32(vmulq_f32(dp, dp), vmulq_f32(cr2, w2)));
                    const uint32x4_t leg_ok = vbicq_u32(non_coll, is_cutoff);

                    const float32x4_t diff   = vmaxq_f32(vsubq_f32(d2, cr2), v_zero);
                    const float32x4_t leg    = vsqrtq_f32(diff);
                    const float32x4_t inv_d2 = vdivq_f32(v_one, vmaxq_f32(d2, v_eps));

                    const float32x4_t det_rw = vsubq_f32(vmulq_f32(rx, wz), vmulq_f32(rz, wx));
                    const uint32x4_t  is_pos = vcgtq_f32(det_rw, v_zero);
                    const float32x4_t s_leg  = vbslq_f32(is_pos, leg, vnegq_f32(leg));

                    const float32x4_t dir_x = vmulq_f32(
                        vsubq_f32(vmulq_f32(rx, s_leg), vmulq_f32(rz, cr)), inv_d2);
                    const float32x4_t dir_z = vmulq_f32(
                        vaddq_f32(vmulq_f32(rx, cr), vmulq_f32(rz, s_leg)), inv_d2);
                    const float32x4_t dot2 = vaddq_f32(vmulq_f32(rvx, dir_x), vmulq_f32(rvz, dir_z));
                    const float32x4_t ux   = vsubq_f32(vmulq_f32(dir_x, dot2), rvx);
                    const float32x4_t uz   = vsubq_f32(vmulq_f32(dir_z, dot2), rvz);
                    const float32x4_t ptx  = vaddq_f32(v_vx, vmulq_f32(v_half, ux));
                    const float32x4_t ptz  = vaddq_f32(v_vz, vmulq_f32(v_half, uz));

                    alignas(16) core::f32 ptx_a[4], ptz_a[4], dx_a[4], dz_a[4];
                    vst1q_f32(ptx_a, ptx);
                    vst1q_f32(ptz_a, ptz);
                    vst1q_f32(dx_a, dir_x);
                    vst1q_f32(dz_a, dir_z);

                    const core::u32 lim = (rem < 4u) ? rem : 4u;
                    for (core::u32 lane = 0u; lane < lim; ++lane) {
                        orca_lines[base + lane] = OrcaLine{{ptx_a[lane], ptz_a[lane]}, {dx_a[lane], dz_a[lane]}};
                    }

                    const core::u32 leg_bits = vaddvq_u32(vandq_u32(leg_ok, v_bit));
                    core::u32 special = (~leg_bits) & valid_mask;
                    while (special != 0u) {
                        const core::u32 lane = static_cast<core::u32>(__builtin_ctz(special));
                        special &= (special - 1u);
                        build_special_orca_line(base + lane);
                    }
                }
#else
                for (core::u32 ni = 0u; ni < k_count; ++ni) {
                    const Vec2 rel_pos{nb_rx[ni], nb_rz[ni]};
                    const Vec2 rel_vel{nb_rvx[ni], nb_rvz[ni]};
                    const core::f32 dist_sq   = nb_d2[ni];
                    const core::f32 comb_r    = nb_cr[ni];
                    const core::f32 comb_r_sq = comb_r * comb_r;
                    if (dist_sq > comb_r_sq) {
                        const Vec2 w = v2_sub(rel_vel, v2_mul(rel_pos, inv_tau));
                        const core::f32 w_len_sq = v2_len_sq(w);
                        const core::f32 dot_prod = v2_dot(w, rel_pos);
                        if (dot_prod < 0.0f && (dot_prod * dot_prod) > (comb_r_sq * w_len_sq)) {
                            build_special_orca_line(ni);
                        } else {
                            const core::f32 leg    = ieee_sqrt_f32(dist_sq - comb_r_sq);
                            const core::f32 inv_d2 = 1.0f / dist_sq;
                            const core::f32 s_leg  = (v2_det(rel_pos, w) > 0.0f) ? leg : -leg;
                            OrcaLine line{};
                            line.dir = {
                                ((rel_pos.x * s_leg) - (rel_pos.z * comb_r)) * inv_d2,
                                ((rel_pos.x * comb_r) + (rel_pos.z * s_leg)) * inv_d2
                            };
                            const core::f32 dot2 = v2_dot(rel_vel, line.dir);
                            const Vec2 u = v2_sub(v2_mul(line.dir, dot2), rel_vel);
                            line.point = {vx + (0.5f * u.x), vz + (0.5f * u.z)};
                            orca_lines[ni] = line;
                        }
                    } else {
                        build_special_orca_line(ni);
                    }
                }
#endif

                const core::u32 line_fail =
                    linear_program_2(orca_lines, k_count, max_spd, pref, false, new_vel);
                if (line_fail < k_count) {
                    linear_program_3(orca_lines, k_count, line_fail, max_spd, new_vel);
                }

                const core::f32 nsq = v2_len_sq(new_vel);
                if (nsq > (max_spd * max_spd)) {
                    const core::f32 nl = ieee_sqrt_f32(nsq);
                    if (nl > 1e-6f) {
                        new_vel = v2_mul(new_vel, max_spd / nl);
                    }
                }
            }

            core::f32 next_x = px + (new_vel.x * dt);
            core::f32 next_z = pz + (new_vel.z * dt);
            if (cfg.clamp_bounds != 0u) {
                const core::f32 lo_x = cfg.min_x + rad;
                const core::f32 hi_x = cfg.max_x - rad;
                const core::f32 lo_z = cfg.min_z + rad;
                const core::f32 hi_z = cfg.max_z - rad;
                if (next_x < lo_x) { next_x = lo_x; if (new_vel.x < 0.0f) new_vel.x = 0.0f; }
                else if (next_x > hi_x) { next_x = hi_x; if (new_vel.x > 0.0f) new_vel.x = 0.0f; }
                if (next_z < lo_z) { next_z = lo_z; if (new_vel.z < 0.0f) new_vel.z = 0.0f; }
                else if (next_z > hi_z) { next_z = hi_z; if (new_vel.z > 0.0f) new_vel.z = 0.0f; }
            }

            io.out_vx[id]    = core::canonical_zero(new_vel.x);
            io.out_vz[id]    = core::canonical_zero(new_vel.z);
            io.out_pos_x[id] = core::canonical_zero(next_x);
            io.out_pos_z[id] = core::canonical_zero(next_z);
        }
    };

    if (num_threads <= 1u || n < 64u) {
        process_range(0u, 0u, n);
    } else {
        core::DeterministicThreadPool& tp =
            (pool != nullptr) ? *pool : core::shared_deterministic_pool(num_threads);
        tp.ensure_workers(num_threads);
        tp.parallel_for_static_ranges(n, num_threads, process_range);
    }
    return true;
}

void step_crowd_avoidance(const UniformSpatialGrid2D& grid,
                          const CrowdAvoidanceIO& io,
                          const CrowdAvoidanceConfig& cfg,
                          core::u32 num_threads,
                          core::DeterministicThreadPool* pool) noexcept {
    (void)step_crowd_avoidance_checked(grid, io, cfg, num_threads, pool);
}

// ============================================================================
// SHA-256 State Digest
// ============================================================================
Sha256Digest compute_spatial_state_sha256(const core::f32* pos_x,
                                          const core::f32* pos_z,
                                          const core::f32* vel_x,
                                          const core::f32* vel_z,
                                          core::u32 entity_count,
                                          const core::u64* fog_words,
                                          core::usize fog_word_count) noexcept {
    Sha256Ctx ctx;
    ctx.update_u32_le(entity_count);
    for (core::u32 i = 0u; i < entity_count; ++i) {
        ctx.update_f32_le(pos_x[i]);
        ctx.update_f32_le(pos_z[i]);
        ctx.update_f32_le(vel_x[i]);
        ctx.update_f32_le(vel_z[i]);
    }
    ctx.update_u64_le(static_cast<core::u64>(fog_word_count));
    if (fog_words != nullptr) {
        for (core::usize k = 0u; k < fog_word_count; ++k) {
            ctx.update_u64_le(fog_words[k]);
        }
    }
    return ctx.finish();
}

std::string sha256_to_hex(const Sha256Digest& digest) {
    static constexpr char kHex[] = "0123456789abcdef";
    std::string out(64u, '0');
    for (core::usize i = 0u; i < 32u; ++i) {
        out[i * 2u + 0u] = kHex[(digest[i] >> 4u) & 0xFu];
        out[i * 2u + 1u] = kHex[digest[i] & 0xFu];
    }
    return out;
}

} // namespace ae::sim::spatial
