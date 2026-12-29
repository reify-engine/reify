#pragma once
// ae/ui/det_util.hpp — Deterministic UI Math, Color, and SHA-256 Utilities
// Determinism Zone A compliant: ZERO <cmath>, ZERO libm transcendentals, ZERO FMA.

#include <array>
#include <bit>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <string>

namespace ae::ui {

// =========================================================================
// 1. Deterministic Scalar Helpers (Zero <cmath>, Zero libm)
// =========================================================================
[[nodiscard]] inline constexpr float det_abs(float x) noexcept {
    return x < 0.0f ? -x : x;
}

[[nodiscard]] inline constexpr float det_min(float a, float b) noexcept {
    return a < b ? a : b;
}

[[nodiscard]] inline constexpr float det_max(float a, float b) noexcept {
    return a > b ? a : b;
}

[[nodiscard]] inline constexpr float det_clamp(float x, float lo, float hi) noexcept {
    return det_min(det_max(x, lo), hi);
}

[[nodiscard]] inline constexpr float det_median3(float a, float b, float c) noexcept {
    return det_max(det_min(a, b), det_min(det_max(a, b), c));
}

[[nodiscard]] inline bool det_is_finite(float x) noexcept {
    const uint32_t bits = std::bit_cast<uint32_t>(x);
    return (bits & 0x7F800000u) != 0x7F800000u;
}

// Pure IEEE-754 bit-level floor (zero libm, 0-bit identical across GCC/Clang).
[[nodiscard]] inline float det_floor(float x) noexcept {
    const uint32_t bits = std::bit_cast<uint32_t>(x);
    const uint32_t exp_raw = (bits >> 23u) & 0xFFu;
    if (exp_raw >= 150u) {
        return x; // Already integer, Inf, or NaN
    }
    const bool neg = (bits >> 31u) != 0u;
    if (exp_raw < 127u) {
        if ((bits & 0x7FFFFFFFu) == 0u) return x; // +/-0.0f
        return neg ? -1.0f : 0.0f;
    }
    const uint32_t shift = 150u - exp_raw;
    const uint32_t frac_mask = (1u << shift) - 1u;
    if ((bits & frac_mask) == 0u) {
        return x;
    }
    const uint32_t trunc_bits = bits & ~frac_mask;
    const float trunc_val = std::bit_cast<float>(trunc_bits);
    return neg ? (trunc_val - 1.0f) : trunc_val;
}

[[nodiscard]] inline float det_ceil(float x) noexcept {
    return -det_floor(-x);
}

[[nodiscard]] inline float det_round(float x) noexcept {
    return det_floor(x + 0.5f);
}

// Deterministic bit-exact square root using pure IEEE-754 integer seed + Newton-Raphson.
// Compiles to identical arithmetic instructions without invoking libm sqrtf or hardware variability.
[[nodiscard]] inline float det_sqrt(float x) noexcept {
    if (!det_is_finite(x)) {
        if (x > 0.0f) return x; // +Inf
        return std::bit_cast<float>(0x7FC00000u); // Canonical qNaN
    }
    if (x <= 0.0f) {
        if (x == 0.0f) return 0.0f;
        return std::bit_cast<float>(0x7FC00000u);
    }
    uint32_t bits = std::bit_cast<uint32_t>(x);
    int32_t exp = static_cast<int32_t>((bits >> 23u) & 0xFFu) - 127;
    // Normalize subnormals into [1, 2) range
    if (exp == -127) {
        x *= 16777216.0f; // 2^24
        bits = std::bit_cast<uint32_t>(x);
        exp = static_cast<int32_t>((bits >> 23u) & 0xFFu) - 127 - 24;
    }
    // Extract mantissa in [1, 2) or [2, 4) so exponent is even
    const int32_t half_exp = (exp >= 0) ? (exp / 2) : ((exp - 1) / 2);
    const int32_t rem_exp = exp - 2 * half_exp; // 0 or 1
    const uint32_t mant_bits = (bits & 0x007FFFFFu) | (static_cast<uint32_t>(127 + rem_exp) << 23u);
    const float m = std::bit_cast<float>(mant_bits); // m in [1.0, 4.0)

    // Linear initial guess accurate on [1, 4), followed by 5 fixed Newton-Raphson steps (full 24-bit convergence)
    float y = 0.41731f + 0.59016f * m;
    y = 0.5f * (y + m / y);
    y = 0.5f * (y + m / y);
    y = 0.5f * (y + m / y);
    y = 0.5f * (y + m / y);
    y = 0.5f * (y + m / y);

    // Reapply 2^half_exp
    const uint32_t scale_bits = static_cast<uint32_t>(half_exp + 127) << 23u;
    const float scale = std::bit_cast<float>(scale_bits);
    return y * scale;
}

// =========================================================================
// 2. RGBA8 Color Packing & WCAG 2.1 Linearization LUT (Zero std::pow)
//    Byte-order contract:
//      - ae::ui::rgba8_pack(r, g, b, a) packs little-endian memory-order RGBA
//        (`0xAABBGGRR`: R=[7:0], G=[15:8], B=[23:16], A=[31:24], bytes [R,G,B,A]).
//        Used identically by AeUiDrawCmd, AeFrame2D*V3, and GPU t1_ui_overlay.comp.
//      - AeHudSlot / AeHudSlotV2 (verified by `reify run`/`reify gate` WCAG check)
//        uses packed big-endian RGBA (`0xRRGGBBAA`: R=[31:24], G=[23:16], B=[15:8], A=[7:0]).
//        Use rgba8_to_hud_rgba8() / rgba8_to_hud_argb8888() when populating AeHudSlotV2.
// =========================================================================
[[nodiscard]] inline constexpr uint32_t rgba8_pack(uint8_t r, uint8_t g, uint8_t b, uint8_t a = 255u) noexcept {
    return static_cast<uint32_t>(r)
         | (static_cast<uint32_t>(g) << 8u)
         | (static_cast<uint32_t>(b) << 16u)
         | (static_cast<uint32_t>(a) << 24u);
}

[[nodiscard]] inline constexpr uint8_t rgba8_r(uint32_t c) noexcept { return static_cast<uint8_t>(c & 0xFFu); }
[[nodiscard]] inline constexpr uint8_t rgba8_g(uint32_t c) noexcept { return static_cast<uint8_t>((c >> 8u) & 0xFFu); }
[[nodiscard]] inline constexpr uint8_t rgba8_b(uint32_t c) noexcept { return static_cast<uint8_t>((c >> 16u) & 0xFFu); }
[[nodiscard]] inline constexpr uint8_t rgba8_a(uint32_t c) noexcept { return static_cast<uint8_t>((c >> 24u) & 0xFFu); }

// Convert ae::ui memory-order RGBA8 (0xAABBGGRR) -> AeHudSlotV2 packed HUD color (0xRRGGBBAA).
[[nodiscard]] inline constexpr uint32_t rgba8_to_hud_rgba8(uint32_t ui_rgba8) noexcept {
    return (static_cast<uint32_t>(rgba8_r(ui_rgba8)) << 24u)
         | (static_cast<uint32_t>(rgba8_g(ui_rgba8)) << 16u)
         | (static_cast<uint32_t>(rgba8_b(ui_rgba8)) << 8u)
         |  static_cast<uint32_t>(rgba8_a(ui_rgba8));
}

// Convert AeHudSlotV2 packed HUD color (0xRRGGBBAA) -> ae::ui memory-order RGBA8 (0xAABBGGRR).
[[nodiscard]] inline constexpr uint32_t hud_rgba8_to_rgba8(uint32_t hud_rgba8) noexcept {
    return rgba8_pack(
        static_cast<uint8_t>((hud_rgba8 >> 24u) & 0xFFu),
        static_cast<uint8_t>((hud_rgba8 >> 16u) & 0xFFu),
        static_cast<uint8_t>((hud_rgba8 >> 8u) & 0xFFu),
        static_cast<uint8_t>((hud_rgba8 >> 0u) & 0xFFu)
    );
}

// Alias for rgba8_to_hud_rgba8(): converts ae::ui::rgba8_pack (0xAABBGGRR) to AeHudSlotV2 HUD color (0xRRGGBBAA).
[[nodiscard]] inline constexpr uint32_t rgba8_to_hud_argb8888(uint32_t ui_rgba8) noexcept {
    return rgba8_to_hud_rgba8(ui_rgba8);
}

// Exact precomputed WCAG 2.1 sRGB-to-linear LUT for 0..255 (defined in ui_qa.cpp).
extern const float kSrgbToLinearLut256[256];

[[nodiscard]] inline float wcag_relative_luminance(uint32_t rgba8) noexcept {
    const float r = kSrgbToLinearLut256[rgba8_r(rgba8)];
    const float g = kSrgbToLinearLut256[rgba8_g(rgba8)];
    const float b = kSrgbToLinearLut256[rgba8_b(rgba8)];
    return (0.2126f * r + 0.7152f * g) + 0.0722f * b;
}

[[nodiscard]] inline float wcag_contrast_ratio(uint32_t fg_rgba8, uint32_t bg_rgba8) noexcept {
    const float l1 = wcag_relative_luminance(fg_rgba8);
    const float l2 = wcag_relative_luminance(bg_rgba8);
    const float hi = det_max(l1, l2);
    const float lo = det_min(l1, l2);
    return (hi + 0.05f) / (lo + 0.05f);
}

// Porter-Duff source-over alpha composite of two opaque/semi-transparent RGBA8 colors
[[nodiscard]] inline uint32_t rgba8_blend_over(uint32_t dst, uint32_t src) noexcept {
    const uint32_t sa = rgba8_a(src);
    if (sa == 0u) return dst;
    if (sa == 255u) return src;
    const uint32_t inv_sa = 255u - sa;
    const uint32_t da = rgba8_a(dst);
    const uint32_t out_r = (rgba8_r(src) * sa + rgba8_r(dst) * inv_sa + 127u) / 255u;
    const uint32_t out_g = (rgba8_g(src) * sa + rgba8_g(dst) * inv_sa + 127u) / 255u;
    const uint32_t out_b = (rgba8_b(src) * sa + rgba8_b(dst) * inv_sa + 127u) / 255u;
    const uint32_t out_a = sa + (da * inv_sa + 127u) / 255u;
    return rgba8_pack(
        static_cast<uint8_t>(out_r > 255u ? 255u : out_r),
        static_cast<uint8_t>(out_g > 255u ? 255u : out_g),
        static_cast<uint8_t>(out_b > 255u ? 255u : out_b),
        static_cast<uint8_t>(out_a > 255u ? 255u : out_a)
    );
}

// =========================================================================
// 3. Deterministic FIPS 180-4 SHA-256 Hasher
// =========================================================================
struct Sha256 {
    uint32_t state[8] = {
        0x6a09e667u, 0xbb67ae85u, 0x3c6ef372u, 0xa54ff53au,
        0x510e527fu, 0x9b05688cu, 0x1f83d9abu, 0x5be0cd19u
    };
    uint64_t total_bits = 0;
    uint8_t  block[64] = {};
    size_t   block_len = 0;

    void reset() noexcept {
        state[0] = 0x6a09e667u; state[1] = 0xbb67ae85u;
        state[2] = 0x3c6ef372u; state[3] = 0xa54ff53au;
        state[4] = 0x510e527fu; state[5] = 0x9b05688cu;
        state[6] = 0x1f83d9abu; state[7] = 0x5be0cd19u;
        total_bits = 0;
        block_len = 0;
    }

    void update(const void* data, size_t len) noexcept {
        const auto* p = static_cast<const uint8_t*>(data);
        total_bits += static_cast<uint64_t>(len) * 8ULL;
        size_t i = 0;
        if (block_len > 0) {
            const size_t need = 64u - block_len;
            const size_t take = len < need ? len : need;
            std::memcpy(block + block_len, p, take);
            block_len += take;
            i += take;
            if (block_len == 64u) {
                compress(block);
                block_len = 0;
            }
        }
        while (i + 64u <= len) {
            compress(p + i);
            i += 64u;
        }
        if (i < len) {
            block_len = len - i;
            std::memcpy(block, p + i, block_len);
        }
    }

    void update_u32_le(uint32_t v) noexcept {
        const uint8_t b[4] = {
            static_cast<uint8_t>(v & 0xFFu),
            static_cast<uint8_t>((v >> 8u) & 0xFFu),
            static_cast<uint8_t>((v >> 16u) & 0xFFu),
            static_cast<uint8_t>((v >> 24u) & 0xFFu)
        };
        update(b, 4u);
    }

    void update_f32_le(float v) noexcept {
        update_u32_le(std::bit_cast<uint32_t>(v));
    }

    [[nodiscard]] std::array<uint8_t, 32> final_bytes() noexcept {
        uint8_t pad[64] = {};
        pad[0] = 0x80u;
        const size_t pad_len = (block_len < 56u) ? (56u - block_len) : (120u - block_len);
        uint64_t saved_bits = total_bits;
        // Feed padding directly without altering saved_bits
        size_t offset = 0;
        while (offset < pad_len) {
            const size_t space = 64u - block_len;
            const size_t chunk = (pad_len - offset) < space ? (pad_len - offset) : space;
            std::memcpy(block + block_len, pad + (offset == 0 ? 0 : 1), chunk);
            block_len += chunk;
            offset += chunk;
            if (block_len == 64u) {
                compress(block);
                block_len = 0;
            }
        }
        uint8_t len_be[8];
        for (int i = 0; i < 8; ++i) {
            len_be[i] = static_cast<uint8_t>((saved_bits >> (56 - i * 8)) & 0xFFu);
        }
        std::memcpy(block + block_len, len_be, 8u);
        compress(block);
        block_len = 0;

        std::array<uint8_t, 32> digest{};
        for (size_t i = 0; i < 8u; ++i) {
            digest[i * 4u + 0u] = static_cast<uint8_t>((state[i] >> 24u) & 0xFFu);
            digest[i * 4u + 1u] = static_cast<uint8_t>((state[i] >> 16u) & 0xFFu);
            digest[i * 4u + 2u] = static_cast<uint8_t>((state[i] >> 8u) & 0xFFu);
            digest[i * 4u + 3u] = static_cast<uint8_t>(state[i] & 0xFFu);
        }
        return digest;
    }

    [[nodiscard]] std::string final_hex() noexcept {
        static constexpr char kHex[] = "0123456789abcdef";
        const auto d = final_bytes();
        std::string out(64u, '0');
        for (size_t i = 0; i < 32u; ++i) {
            out[i * 2u + 0u] = kHex[(d[i] >> 4u) & 0xFu];
            out[i * 2u + 1u] = kHex[d[i] & 0xFu];
        }
        return out;
    }

private:
    static inline constexpr uint32_t rotr(uint32_t x, uint32_t n) noexcept {
        return (x >> n) | (x << (32u - n));
    }

    void compress(const uint8_t blk[64]) noexcept {
        static constexpr uint32_t kK[64] = {
            0x428a2f98u, 0x71374491u, 0xb5c0fbcfu, 0xe9b5dba5u, 0x3956c25bu, 0x59f111f1u, 0x923f82a4u, 0xab1c5ed5u,
            0xd807aa98u, 0x12835b01u, 0x243185beu, 0x550c7dc3u, 0x72be5d74u, 0x80deb1feu, 0x9bdc06a7u, 0xc19bf174u,
            0xe49b69c1u, 0xefbe4786u, 0x0fc19dc6u, 0x240ca1ccu, 0x2de92c6fu, 0x4a7484aau, 0x5cb0a9dcu, 0x76f988dau,
            0x983e5152u, 0xa831c66du, 0xb00327c8u, 0xbf597fc7u, 0xc6e00bf3u, 0xd5a79147u, 0x06ca6351u, 0x14292967u,
            0x27b70a85u, 0x2e1b2138u, 0x4d2c6dfcu, 0x53380d13u, 0x650a7354u, 0x766a0abbu, 0x81c2c92eu, 0x92722c85u,
            0xa2bfe8a1u, 0xa81a664bu, 0xc24b8b70u, 0xc76c51a3u, 0xd192e819u, 0xd6990624u, 0xf40e3585u, 0x106aa070u,
            0x19a4c116u, 0x1e376c08u, 0x2748774cu, 0x34b0bcb5u, 0x391c0cb3u, 0x4ed8aa4au, 0x5b9cca4fu, 0x682e6ff3u,
            0x748f82eeu, 0x78a5636fu, 0x84c87814u, 0x8cc70208u, 0x90befffau, 0xa4506cebu, 0xbef9a3f7u, 0xc67178f2u
        };
        uint32_t w[64];
        for (size_t i = 0; i < 16u; ++i) {
            w[i] = (static_cast<uint32_t>(blk[i * 4u + 0u]) << 24u)
                 | (static_cast<uint32_t>(blk[i * 4u + 1u]) << 16u)
                 | (static_cast<uint32_t>(blk[i * 4u + 2u]) << 8u)
                 |  static_cast<uint32_t>(blk[i * 4u + 3u]);
        }
        for (size_t i = 16u; i < 64u; ++i) {
            const uint32_t s0 = rotr(w[i - 15u], 7u) ^ rotr(w[i - 15u], 18u) ^ (w[i - 15u] >> 3u);
            const uint32_t s1 = rotr(w[i - 2u], 17u) ^ rotr(w[i - 2u], 19u) ^ (w[i - 2u] >> 10u);
            w[i] = w[i - 16u] + s0 + w[i - 7u] + s1;
        }
        uint32_t a = state[0], b = state[1], c = state[2], d = state[3];
        uint32_t e = state[4], f = state[5], g = state[6], h = state[7];
        for (size_t i = 0; i < 64u; ++i) {
            const uint32_t S1 = rotr(e, 6u) ^ rotr(e, 11u) ^ rotr(e, 25u);
            const uint32_t ch = (e & f) ^ ((~e) & g);
            const uint32_t t1 = h + S1 + ch + kK[i] + w[i];
            const uint32_t S0 = rotr(a, 2u) ^ rotr(a, 13u) ^ rotr(a, 22u);
            const uint32_t maj = (a & b) ^ (a & c) ^ (b & c);
            const uint32_t t2 = S0 + maj;
            h = g; g = f; f = e; e = d + t1;
            d = c; c = b; b = a; a = t1 + t2;
        }
        state[0] += a; state[1] += b; state[2] += c; state[3] += d;
        state[4] += e; state[5] += f; state[6] += g; state[7] += h;
    }
};

[[nodiscard]] inline std::string sha256_hex(const void* data, size_t len) noexcept {
    Sha256 h;
    h.update(data, len);
    return h.final_hex();
}

} // namespace ae::ui
