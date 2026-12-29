#include "ae/core/det_math.hpp"
#include <cstring>

namespace ae::core {

namespace {

// Compile-time double-precision LUT generators (zero libm calls, 100% platform-independent).
consteval f64 ce_sqrt(f64 x) noexcept {
    if (x <= 0.0) return 0.0;
    f64 y = x > 1.0 ? x * 0.5 : 1.0;
    for (int i = 0; i < 32; ++i) {
        y = 0.5 * (y + x / y);
    }
    return y;
}

consteval f64 ce_sin_small(f64 x) noexcept {
    const f64 x2 = x * x;
    f64 term = x;
    f64 sum  = x;
    for (int n = 1; n <= 14; ++n) {
        term = -term * x2 / static_cast<f64>((2 * n) * (2 * n + 1));
        sum += term;
    }
    return sum;
}

consteval f64 ce_cos_small(f64 x) noexcept {
    const f64 x2 = x * x;
    f64 term = 1.0;
    f64 sum  = 1.0;
    for (int n = 1; n <= 14; ++n) {
        term = -term * x2 / static_cast<f64>((2 * n - 1) * (2 * n));
        sum += term;
    }
    return sum;
}

consteval f64 ce_sin_angle(f64 x) noexcept {
    constexpr f64 pi = 3.14159265358979323846264338327950288;
    constexpr f64 half_pi = pi * 0.5;
    if (x <= half_pi) return ce_sin_small(x);
    if (x <= pi)      return ce_sin_small(pi - x);
    if (x <= 1.5 * pi) return -ce_sin_small(x - pi);
    return -ce_sin_small(2.0 * pi - x);
}

consteval f64 ce_cos_angle(f64 x) noexcept {
    constexpr f64 pi = 3.14159265358979323846264338327950288;
    constexpr f64 half_pi = pi * 0.5;
    if (x <= half_pi) return ce_cos_small(x);
    if (x <= pi)      return -ce_cos_small(pi - x);
    if (x <= 1.5 * pi) return -ce_cos_small(x - pi);
    return ce_cos_small(2.0 * pi - x);
}

consteval f64 ce_atan(f64 z) noexcept {
    f64 r = z;
    r = r / (1.0 + ce_sqrt(1.0 + r * r));
    r = r / (1.0 + ce_sqrt(1.0 + r * r));
    const f64 r2 = r * r;
    f64 pow_r = r;
    f64 sum = 0.0;
    for (int n = 0; n < 18; ++n) {
        const f64 denom = static_cast<f64>(2 * n + 1);
        sum += (n % 2 == 0 ? 1.0 : -1.0) * (pow_r / denom);
        pow_r *= r2;
    }
    return 4.0 * sum;
}

template <usize N>
consteval std::array<f32, N> build_sin_lut() noexcept {
    constexpr f64 two_pi = 6.28318530717958647692528676655900576;
    std::array<f32, N> lut{};
    for (usize i = 0; i < N; ++i) {
        const f64 a = (static_cast<f64>(i) / static_cast<f64>(N)) * two_pi;
        lut[i] = static_cast<f32>(ce_sin_angle(a));
    }
    return lut;
}

template <usize N>
consteval std::array<f32, N> build_cos_lut() noexcept {
    constexpr f64 two_pi = 6.28318530717958647692528676655900576;
    std::array<f32, N> lut{};
    for (usize i = 0; i < N; ++i) {
        const f64 a = (static_cast<f64>(i) / static_cast<f64>(N)) * two_pi;
        lut[i] = static_cast<f32>(ce_cos_angle(a));
    }
    return lut;
}

template <usize N>
consteval std::array<f32, N> build_atan_lut() noexcept {
    std::array<f32, N> lut{};
    for (usize i = 0; i < N; ++i) {
        const f64 z0 = (static_cast<f64>(i) + 0.5) / static_cast<f64>(N);
        lut[i] = static_cast<f32>(ce_atan(z0));
    }
    return lut;
}

consteval std::array<f32, 512> build_sqrt_lut() noexcept {
    std::array<f32, 512> lut{};
    for (usize i = 0; i < 256; ++i) {
        const f64 m = 1.0 + (static_cast<f64>(i) + 0.5) / 256.0;
        lut[i]       = static_cast<f32>(ce_sqrt(m));
        lut[i + 256] = static_cast<f32>(ce_sqrt(2.0 * m));
    }
    return lut;
}

constexpr auto kSinLutArr      = build_sin_lut<256>();
constexpr auto kCosLutArr      = build_cos_lut<256>();
constexpr auto kAtanLutArr     = build_atan_lut<64>();
constexpr auto kSqrtSeedLutArr = build_sqrt_lut();

inline constexpr f32 kSinC3 = -1.0f / 6.0f;
inline constexpr f32 kSinC5 =  1.0f / 120.0f;
inline constexpr f32 kCosC2 = -0.5f;
inline constexpr f32 kCosC4 =  1.0f / 24.0f;
inline constexpr f32 kCosC6 = -1.0f / 720.0f;
inline constexpr f32 kAtanC3 = -1.0f / 3.0f;
inline constexpr f32 kAtanC5 =  1.0f / 5.0f;

inline constexpr f64 kTwoPiF64    = 6.28318530717958647692528676655900576;
inline constexpr f64 kInvTwoPiF64 = 0.15915494309189533576888376337251436;

// Thresholds for sincos fast-path vs small-angle vs Payne-Hanek exact large-angle reduction
inline constexpr u32 kSmallAngleMaxBits = 0x39800000u; // 2^-12 (~2.44e-4 rad)
inline constexpr u32 kLargeAngleMinBits = 0x49800000u; // 2^20 (1,048,576 rad — covers +/-1e6 in fast f64 path)

// Exact 256-bit binary expansion of 1 / (2*pi) for Payne-Hanek reduction up to FLT_MAX.
// W64[0] holds bits -1..-64, W64[3] holds bits -193..-256.
inline constexpr u64 kInvTwoPi256[4] = {
    0x28BE60DB9391054AULL,
    0x7F09D5F47D4D3770ULL,
    0x36D8A5664F10E410ULL,
    0x7F9458EAF7AEF158ULL,
};

// Exact Payne-Hanek modular reduction for finite |x| >= 2^20 (all the way to +/-FLT_MAX).
// Returns idx in [0, 255] and exact residual r in [0, 2*pi/256) with ZERO float->int UB.
void payne_hanek_reduce(f32 x, i32& out_idx, f32& out_r) noexcept {
    const u32 bits = f32_to_bits(x);
    const bool neg = (bits & 0x80000000u) != 0u;
    const i32 exp_unbiased = static_cast<i32>((bits >> 23) & 0xFFu) - 127;
    const u64 mant = static_cast<u64>((bits & 0x007FFFFFu) | 0x00800000u); // 24-bit integer
    const i32 e = exp_unbiased - 23; // x = +/- mant * 2^e, with e in [-3, 104]

    // Multiply 256-bit kInvTwoPi256 by 24-bit mant -> 320-bit product in limb[0..4] (LSB -> MSB)
    u64 limb[5] = {0, 0, 0, 0, 0};
    u64 carry = 0;
    for (int i = 0; i < 4; ++i) {
        const u64 w = kInvTwoPi256[3 - i];
        const unsigned __int128 prod = static_cast<unsigned __int128>(w) * static_cast<unsigned __int128>(mant)
                                     + static_cast<unsigned __int128>(carry);
        limb[i] = static_cast<u64>(prod);
        carry   = static_cast<u64>(prod >> 64);
    }
    limb[4] = carry;

    // Binary point of mant * 2^e * (1 / 2pi) is at bit bp = 256 - e (range [152, 259]).
    // Extract the 64 fractional bits immediately below bp: [bp - 64 .. bp - 1].
    const u32 lo_bit = static_cast<u32>(256 - e - 64); // range [88, 195]
    const u32 w_idx  = lo_bit >> 6;                    // range [1, 3]
    const u32 b_off  = lo_bit & 63u;
    u64 frac64 = (b_off == 0u)
        ? limb[w_idx]
        : ((limb[w_idx] >> b_off) | (limb[w_idx + 1] << (64u - b_off)));

    if (neg && frac64 != 0ULL) {
        frac64 = 0ULL - frac64; // Exact (1.0 - frac) mod 1 in 64-bit unsigned arithmetic
    }

    out_idx = static_cast<i32>((frac64 >> 56) & 0xFFULL);
    const u64 rem56 = frac64 & 0x00FFFFFFFFFFFFFFULL;
    // Scale rem56 * 2^-64 * (2*pi)
    constexpr f64 kScale = kTwoPiF64 * (1.0 / 18446744073709551616.0);
    out_r = static_cast<f32>(static_cast<f64>(rem56) * kScale);
}

inline void eval_sincos_from_reduced(i32 idx, f32 r, f32& out_sin, f32& out_cos) noexcept {
    const f32 r2  = r * r;
    const f32 sr  = r + ((r * r2) * (kSinC3 + (r2 * kSinC5)));
    const f32 cm1 = r2 * (kCosC2 + (r2 * (kCosC4 + (r2 * kCosC6))));
    const f32 s0  = kSinLut256[idx];
    const f32 c0  = kCosLut256[idx];
    out_sin = s0 + ((s0 * cm1) + (c0 * sr));
    out_cos = c0 + ((c0 * cm1) - (s0 * sr));
}

} // namespace

alignas(64) const f32 kSinLut256[256] = {
#define E(i) kSinLutArr[i]
#define E8(b) E(b+0), E(b+1), E(b+2), E(b+3), E(b+4), E(b+5), E(b+6), E(b+7)
#define E64(b) E8(b+0), E8(b+8), E8(b+16), E8(b+24), E8(b+32), E8(b+40), E8(b+48), E8(b+56)
    E64(0), E64(64), E64(128), E64(192)
#undef E64
#undef E8
#undef E
};

alignas(64) const f32 kCosLut256[256] = {
#define E(i) kCosLutArr[i]
#define E8(b) E(b+0), E(b+1), E(b+2), E(b+3), E(b+4), E(b+5), E(b+6), E(b+7)
#define E64(b) E8(b+0), E8(b+8), E8(b+16), E8(b+24), E8(b+32), E8(b+40), E8(b+48), E8(b+56)
    E64(0), E64(64), E64(128), E64(192)
#undef E64
#undef E8
#undef E
};

alignas(64) const f32 kAtanLut64[64] = {
#define E(i) kAtanLutArr[i]
#define E8(b) E(b+0), E(b+1), E(b+2), E(b+3), E(b+4), E(b+5), E(b+6), E(b+7)
    E8(0), E8(8), E8(16), E8(24), E8(32), E8(40), E8(48), E8(56)
#undef E8
#undef E
};

alignas(64) const f32 kSqrtSeedLut512[512] = {
#define E(i) kSqrtSeedLutArr[i]
#define E8(b) E(b+0), E(b+1), E(b+2), E(b+3), E(b+4), E(b+5), E(b+6), E(b+7)
#define E64(b) E8(b+0), E8(b+8), E8(b+16), E8(b+24), E8(b+32), E8(b+40), E8(b+48), E8(b+56)
    E64(0), E64(64), E64(128), E64(192), E64(256), E64(320), E64(384), E64(448)
#undef E64
#undef E8
#undef E
};

f32 det_floor(f32 x) noexcept {
    const u32 bits = f32_to_bits(x);
    const u32 sign = bits & 0x80000000u;
    const i32 exp  = static_cast<i32>((bits >> 23) & 0xFFu) - 127;
    if (exp >= 23) return x;
    if (exp < 0) {
        if ((bits & 0x7FFFFFFFu) == 0u) return x;
        return sign ? -1.0f : 0.0f;
    }
    const u32 frac_mask = (u32{1} << (23 - exp)) - 1u;
    const u32 trunc_bits = bits & ~frac_mask;
    if (sign && ((bits & frac_mask) != 0u)) {
        return bits_to_f32(trunc_bits) - 1.0f;
    }
    return bits_to_f32(trunc_bits);
}

f64 det_floor_f64(f64 x) noexcept {
    const u64 bits = f64_to_bits(x);
    const u64 sign = bits & 0x8000000000000000ULL;
    const i32 exp  = static_cast<i32>((bits >> 52) & 0x7FFULL) - 1023;
    if (exp >= 52) return x;
    if (exp < 0) {
        if ((bits & 0x7FFFFFFFFFFFFFFFULL) == 0ULL) return x;
        return sign ? -1.0 : 0.0;
    }
    const u64 frac_mask = (u64{1} << (52 - exp)) - 1ULL;
    const u64 trunc_bits = bits & ~frac_mask;
    if (sign && ((bits & frac_mask) != 0ULL)) {
        return bits_to_f64(trunc_bits) - 1.0;
    }
    return bits_to_f64(trunc_bits);
}

void det_sincos(f32 x, f32& out_sin, f32& out_cos) noexcept {
    const u32 abs_bits = f32_to_bits(x) & 0x7FFFFFFFu;

    // 1. Non-finite (NaN or +/-Inf): canonical qNaN, ZERO UB.
    if (abs_bits >= 0x7F800000u) {
        out_sin = kCanonicalQNaNF32;
        out_cos = kCanonicalQNaNF32;
        return;
    }

    // 2. Tiny / zero / subnormal (|x| < 2^-12): sin(x) = x (preserves -0.0 & subnormals), cos(x) = 1.0f.
    if (abs_bits < kSmallAngleMaxBits) {
        out_sin = x;
        out_cos = 1.0f;
        return;
    }

    // 3. Very large finite angles (|x| >= 2^20, up to FLT_MAX): exact 256-bit Payne-Hanek reduction.
    if (abs_bits >= kLargeAngleMinBits) {
        i32 idx = 0;
        f32 r = 0.0f;
        payne_hanek_reduce(x, idx, r);
        eval_sincos_from_reduced(idx, r, out_sin, out_cos);
        return;
    }

    // 4. Normal range (2^-12 <= |x| < 2^20, covers +/-1e6): exact f64 range reduction -> 0 UB, < 1 ULP!
    const f64 t = static_cast<f64>(x) * kInvTwoPiF64;
    const f64 k = det_floor_f64(t);
    f64 u = t - k;
    if (u >= 1.0 || u < 0.0) u = 0.0;
    i32 idx = static_cast<i32>(u * 256.0);
    if (idx < 0) idx = 0;
    if (idx > 255) idx = 255;
    const f64 frac = u - (static_cast<f64>(idx) * (1.0 / 256.0));
    const f32 r = static_cast<f32>(frac * kTwoPiF64);
    eval_sincos_from_reduced(idx, r, out_sin, out_cos);
}

f32 det_sin(f32 x) noexcept {
    f32 s = 0.0f, c = 0.0f;
    det_sincos(x, s, c);
    return s;
}

f32 det_cos(f32 x) noexcept {
    f32 s = 0.0f, c = 0.0f;
    det_sincos(x, s, c);
    return c;
}

f32 det_atan2(f32 y, f32 x) noexcept {
    const u32 xb = f32_to_bits(x);
    const u32 yb = f32_to_bits(y);
    const u32 ax_bits = xb & 0x7FFFFFFFu;
    const u32 ay_bits = yb & 0x7FFFFFFFu;
    const u32 y_sign  = yb & 0x80000000u;

    // 1. Explicit NaN guard: canonical qNaN, ZERO UB.
    if (ax_bits > 0x7F800000u || ay_bits > 0x7F800000u) {
        return kCanonicalQNaNF32;
    }

    // 2. Explicit +/-Inf guard: IEEE-754 quadrant constants, ZERO Inf/Inf NaN UB.
    const bool x_inf = (ax_bits == 0x7F800000u);
    const bool y_inf = (ay_bits == 0x7F800000u);
    if (x_inf || y_inf) {
        f32 res = 0.0f;
        if (x_inf && y_inf) {
            res = (xb & 0x80000000u) ? kThreeQuarterPi : kQuarterPi;
        } else if (y_inf) {
            res = kHalfPi;
        } else {
            res = (xb & 0x80000000u) ? kPi : 0.0f;
        }
        if (res == 0.0f) return 0.0f;
        return bits_to_f32(f32_to_bits(res) | y_sign);
    }

    // 3. Finite inputs: guaranteed finite ratio z in [0.0f, 1.0f], ZERO UB.
    const f32 ax = bits_to_f32(ax_bits);
    const f32 ay = bits_to_f32(ay_bits);
    const bool swap = ay > ax;
    const f32 mn = swap ? ax : ay;
    const f32 mx = swap ? ay : ax;
    const bool zero_mx = (mx == 0.0f);
    if (zero_mx) {
        return 0.0f;
    }

    f32 z = mn / mx;
    if (z < 0.0f) z = 0.0f;
    if (z > 1.0f) z = 1.0f;

    i32 idx = static_cast<i32>(z * 64.0f);
    if (idx < 0) idx = 0;
    if (idx > 63) idx = 63;

    const f32 z0 = (static_cast<f32>(idx) + 0.5f) * (1.0f / 64.0f);
    const f32 d  = (z - z0) / (1.0f + (z * z0));
    const f32 d2 = d * d;
    const f32 at = kAtanLut64[idx] + (d * (1.0f + (d2 * (kAtanC3 + (d2 * kAtanC5)))));

    f32 r = swap ? (kHalfPi - at) : at;
    if (x < 0.0f) r = kPi - r;
    if (r == 0.0f) return 0.0f;
    return bits_to_f32(f32_to_bits(r) ^ y_sign);
}

f32 det_sqrt(f32 x) noexcept {
    const u32 raw = f32_to_bits(x);
    const u32 abs_bits = raw & 0x7FFFFFFFu;

    // 1. Explicit NaN -> canonical qNaN (matches AVX2 bit-for-bit)
    if (abs_bits > 0x7F800000u) return kCanonicalQNaNF32;

    // 2. Non-positive (-Inf, negative finite, -0.0, +0.0) -> +0.0f (matches AVX2 bit-for-bit)
    if ((raw & 0x80000000u) != 0u || abs_bits == 0u) return 0.0f;

    // 3. +Inf -> +Inf (matches AVX2 bit-for-bit)
    if (abs_bits == 0x7F800000u) return bits_to_f32(0x7F800000u);

    // 4. Positive finite (including all positive subnormals 0x00000001..0x007FFFFF and FLT_MAX)
    const bool is_sub = raw < 0x00800000u;
    const f32 x_work = is_sub ? (x * 16777216.0f) : x;
    const u32 u = f32_to_bits(x_work);

    const i32 exp_biased = static_cast<i32>((u >> 23) & 0xFFu);
    const i32 exp = exp_biased - 127;
    const i32 exp_half = exp >> 1;
    const u32 exp_odd  = static_cast<u32>(exp & 1);
    const u32 mant_idx = (u >> 15) & 0xFFu;
    const u32 lut_idx  = (exp_odd << 8) | mant_idx;

    const u32 scale_bits = static_cast<u32>(exp_half + 127) << 23;
    f32 y = kSqrtSeedLut512[lut_idx] * bits_to_f32(scale_bits);

    y = 0.5f * (y + (x_work / y));
    y = 0.5f * (y + (x_work / y));

    return is_sub ? (y * (1.0f / 4096.0f)) : y;
}

void det_sin_batch_scalar(const f32* in, f32* out, usize n) noexcept {
    for (usize i = 0; i < n; ++i) out[i] = det_sin(in[i]);
}

void det_cos_batch_scalar(const f32* in, f32* out, usize n) noexcept {
    for (usize i = 0; i < n; ++i) out[i] = det_cos(in[i]);
}

void det_atan2_batch_scalar(const f32* in_y, const f32* in_x, f32* out, usize n) noexcept {
    for (usize i = 0; i < n; ++i) out[i] = det_atan2(in_y[i], in_x[i]);
}

void det_sqrt_batch_scalar(const f32* in, f32* out, usize n) noexcept {
    for (usize i = 0; i < n; ++i) out[i] = det_sqrt(in[i]);
}

#if defined(__AVX2__)

namespace {

inline void det_sincos_avx2_impl(__m256 x, __m256& out_sin, __m256& out_cos) noexcept {
    const __m256i x_bits    = _mm256_castps_si256(x);
    const __m256i abs_bits  = _mm256_and_si256(x_bits, _mm256_set1_epi32(0x7FFFFFFF));
    const __m256i small_lim = _mm256_set1_epi32(static_cast<i32>(kSmallAngleMaxBits));
    const __m256i large_lim = _mm256_set1_epi32(static_cast<i32>(kLargeAngleMinBits));

    // Check if any lane needs special handling (non-finite, |x| >= 2^20, or |x| < 2^-12)
    // Positive IEEE floats compare monotonically as signed 32-bit integers.
    const __m256i ge_large = _mm256_or_si256(_mm256_cmpgt_epi32(abs_bits, large_lim),
                                             _mm256_cmpeq_epi32(abs_bits, large_lim));
    const __m256i lt_small = _mm256_cmpgt_epi32(small_lim, abs_bits);
    const int special_mask = _mm256_movemask_epi8(_mm256_or_si256(ge_large, lt_small));

    if (__builtin_expect(special_mask != 0, 0)) {
        alignas(32) f32 xv[8];
        alignas(32) f32 sv[8];
        alignas(32) f32 cv[8];
        _mm256_store_ps(xv, x);
        for (int i = 0; i < 8; ++i) {
            det_sincos(xv[i], sv[i], cv[i]);
        }
        out_sin = _mm256_load_ps(sv);
        out_cos = _mm256_load_ps(cv);
        return;
    }

    // Fast path: all 8 lanes strictly in [2^-12, 2^20) — identical f64 range reduction to scalar!
    const __m256d v_inv2pi = _mm256_set1_pd(kInvTwoPiF64);
    const __m256d v_2pi    = _mm256_set1_pd(kTwoPiF64);
    const __m256d v_256    = _mm256_set1_pd(256.0);
    const __m256d v_inv256 = _mm256_set1_pd(1.0 / 256.0);
    const __m256d v_zero_d = _mm256_setzero_pd();
    const __m256d v_one_d  = _mm256_set1_pd(1.0);

    auto reduce4 = [&](__m128 xf, __m128i& out_idx4, __m128& out_r4) noexcept {
        const __m256d xd = _mm256_cvtps_pd(xf);
        const __m256d td = _mm256_mul_pd(xd, v_inv2pi);
        const __m256d kd = _mm256_floor_pd(td);
        __m256d ud = _mm256_sub_pd(td, kd);
        const __m256d bad_u = _mm256_or_pd(_mm256_cmp_pd(ud, v_one_d, _CMP_GE_OQ),
                                           _mm256_cmp_pd(ud, v_zero_d, _CMP_LT_OQ));
        ud = _mm256_blendv_pd(ud, v_zero_d, bad_u);
        __m128i idx4 = _mm256_cvttpd_epi32(_mm256_mul_pd(ud, v_256));
        idx4 = _mm_max_epi32(idx4, _mm_setzero_si128());
        idx4 = _mm_min_epi32(idx4, _mm_set1_epi32(255));
        const __m256d idx_d = _mm256_cvtepi32_pd(idx4);
        const __m256d frac  = _mm256_sub_pd(ud, _mm256_mul_pd(idx_d, v_inv256));
        out_idx4 = idx4;
        out_r4   = _mm256_cvtpd_ps(_mm256_mul_pd(frac, v_2pi));
    };

    __m128i idx_lo, idx_hi;
    __m128  r_lo, r_hi;
    reduce4(_mm256_castps256_ps128(x), idx_lo, r_lo);
    reduce4(_mm256_extractf128_ps(x, 1), idx_hi, r_hi);

    const __m256i idx = _mm256_insertf128_si256(_mm256_castsi128_si256(idx_lo), idx_hi, 1);
    const __m256  r   = _mm256_insertf128_ps(_mm256_castps128_ps256(r_lo), r_hi, 1);
    const __m256  r2  = _mm256_mul_ps(r, r);

    const __m256 sr = _mm256_add_ps(
        r,
        _mm256_mul_ps(_mm256_mul_ps(r, r2),
                      _mm256_add_ps(_mm256_set1_ps(kSinC3), _mm256_mul_ps(r2, _mm256_set1_ps(kSinC5))))
    );
    const __m256 cm1 = _mm256_mul_ps(
        r2,
        _mm256_add_ps(_mm256_set1_ps(kCosC2),
                      _mm256_mul_ps(r2, _mm256_add_ps(_mm256_set1_ps(kCosC4),
                                                      _mm256_mul_ps(r2, _mm256_set1_ps(kCosC6)))))
    );

    const __m256 s0 = _mm256_i32gather_ps(kSinLut256, idx, 4);
    const __m256 c0 = _mm256_i32gather_ps(kCosLut256, idx, 4);

    out_sin = _mm256_add_ps(s0, _mm256_add_ps(_mm256_mul_ps(s0, cm1), _mm256_mul_ps(c0, sr)));
    out_cos = _mm256_add_ps(c0, _mm256_sub_ps(_mm256_mul_ps(c0, cm1), _mm256_mul_ps(s0, sr)));
}

} // namespace

__m256 det_sin_avx2(__m256 x) noexcept {
    __m256 s, c;
    det_sincos_avx2_impl(x, s, c);
    return s;
}

__m256 det_cos_avx2(__m256 x) noexcept {
    __m256 s, c;
    det_sincos_avx2_impl(x, s, c);
    return c;
}

__m256 det_atan2_avx2(__m256 y, __m256 x) noexcept {
    const __m256i abs_mask_i = _mm256_set1_epi32(0x7FFFFFFF);
    const __m256i inf_bits_i = _mm256_set1_epi32(0x7F800000);
    const __m256i ax_i = _mm256_and_si256(_mm256_castps_si256(x), abs_mask_i);
    const __m256i ay_i = _mm256_and_si256(_mm256_castps_si256(y), abs_mask_i);

    const __m256i x_nf = _mm256_or_si256(_mm256_cmpgt_epi32(ax_i, inf_bits_i), _mm256_cmpeq_epi32(ax_i, inf_bits_i));
    const __m256i y_nf = _mm256_or_si256(_mm256_cmpgt_epi32(ay_i, inf_bits_i), _mm256_cmpeq_epi32(ay_i, inf_bits_i));

    if (__builtin_expect(_mm256_movemask_epi8(_mm256_or_si256(x_nf, y_nf)) != 0, 0)) {
        alignas(32) f32 yv[8];
        alignas(32) f32 xv[8];
        alignas(32) f32 rv[8];
        _mm256_store_ps(yv, y);
        _mm256_store_ps(xv, x);
        for (int i = 0; i < 8; ++i) rv[i] = det_atan2(yv[i], xv[i]);
        return _mm256_load_ps(rv);
    }

    const __m256 sign_mask = _mm256_castsi256_ps(_mm256_set1_epi32(static_cast<i32>(0x80000000u)));
    const __m256 v_zero    = _mm256_setzero_ps();
    const __m256 v_one     = _mm256_set1_ps(1.0f);

    const __m256 ax = _mm256_castsi256_ps(ax_i);
    const __m256 ay = _mm256_castsi256_ps(ay_i);
    const __m256 swap_mask = _mm256_cmp_ps(ay, ax, _CMP_GT_OQ);
    const __m256 mn = _mm256_blendv_ps(ay, ax, swap_mask);
    const __m256 mx = _mm256_blendv_ps(ax, ay, swap_mask);

    const __m256 zero_mx = _mm256_cmp_ps(mx, v_zero, _CMP_EQ_OQ);
    const __m256 safe_mx = _mm256_blendv_ps(mx, v_one, zero_mx);
    __m256 z = _mm256_blendv_ps(_mm256_div_ps(mn, safe_mx), v_zero, zero_mx);
    z = _mm256_min_ps(_mm256_max_ps(z, v_zero), v_one);

    __m256i idx = _mm256_cvttps_epi32(_mm256_mul_ps(z, _mm256_set1_ps(64.0f)));
    idx = _mm256_max_epi32(idx, _mm256_setzero_si256());
    idx = _mm256_min_epi32(idx, _mm256_set1_epi32(63));

    const __m256 z0 = _mm256_mul_ps(
        _mm256_add_ps(_mm256_cvtepi32_ps(idx), _mm256_set1_ps(0.5f)),
        _mm256_set1_ps(1.0f / 64.0f)
    );
    const __m256 d  = _mm256_div_ps(_mm256_sub_ps(z, z0), _mm256_add_ps(v_one, _mm256_mul_ps(z, z0)));
    const __m256 d2 = _mm256_mul_ps(d, d);
    const __m256 poly = _mm256_add_ps(
        v_one,
        _mm256_mul_ps(d2, _mm256_add_ps(_mm256_set1_ps(kAtanC3), _mm256_mul_ps(d2, _mm256_set1_ps(kAtanC5))))
    );
    const __m256 lut_val = _mm256_i32gather_ps(kAtanLut64, idx, 4);
    const __m256 at = _mm256_add_ps(lut_val, _mm256_mul_ps(d, poly));

    __m256 r = _mm256_blendv_ps(at, _mm256_sub_ps(_mm256_set1_ps(kHalfPi), at), swap_mask);
    const __m256 x_neg = _mm256_cmp_ps(x, v_zero, _CMP_LT_OQ);
    r = _mm256_blendv_ps(r, _mm256_sub_ps(_mm256_set1_ps(kPi), r), x_neg);
    const __m256 r_is_zero = _mm256_cmp_ps(r, v_zero, _CMP_EQ_OQ);
    r = _mm256_xor_ps(r, _mm256_and_ps(y, sign_mask));
    r = _mm256_blendv_ps(r, v_zero, _mm256_or_ps(zero_mx, r_is_zero));
    return r;
}

__m256 det_sqrt_avx2(__m256 x) noexcept {
    const __m256 v_zero  = _mm256_setzero_ps();
    const __m256 v_half  = _mm256_set1_ps(0.5f);
    const __m256i x_bits = _mm256_castps_si256(x);
    const __m256i abs_i  = _mm256_and_si256(x_bits, _mm256_set1_epi32(0x7FFFFFFF));
    const __m256i inf_i  = _mm256_set1_epi32(0x7F800000);

    // Detect NaN, +Inf, and finite positive lanes explicitly (0-bit parity with scalar!)
    const __m256 is_nan_ps = _mm256_castsi256_ps(_mm256_cmpgt_epi32(abs_i, inf_i));
    const __m256 is_pos_inf_ps = _mm256_castsi256_ps(_mm256_cmpeq_epi32(x_bits, inf_i));
    const __m256 pos_fin_mask = _mm256_andnot_ps(
        _mm256_or_ps(is_nan_ps, is_pos_inf_ps),
        _mm256_cmp_ps(x, v_zero, _CMP_GT_OQ)
    );

    const __m256 x_pos = _mm256_blendv_ps(_mm256_set1_ps(1.0f), x, pos_fin_mask);

    const __m256i raw = _mm256_castps_si256(x_pos);
    const __m256i min_norm = _mm256_set1_epi32(0x00800000);
    const __m256 is_sub_ps = _mm256_castsi256_ps(_mm256_cmpgt_epi32(min_norm, raw));

    const __m256 x_work = _mm256_blendv_ps(x_pos, _mm256_mul_ps(x_pos, _mm256_set1_ps(16777216.0f)), is_sub_ps);
    const __m256i u = _mm256_castps_si256(x_work);

    const __m256i exp_biased = _mm256_and_si256(_mm256_srli_epi32(u, 23), _mm256_set1_epi32(0xFF));
    const __m256i exp        = _mm256_sub_epi32(exp_biased, _mm256_set1_epi32(127));
    const __m256i exp_half   = _mm256_srai_epi32(exp, 1);
    const __m256i exp_odd    = _mm256_and_si256(exp, _mm256_set1_epi32(1));
    const __m256i mant_idx   = _mm256_and_si256(_mm256_srli_epi32(u, 15), _mm256_set1_epi32(0xFF));
    const __m256i lut_idx    = _mm256_or_si256(_mm256_slli_epi32(exp_odd, 8), mant_idx);

    const __m256i scale_bits = _mm256_slli_epi32(_mm256_add_epi32(exp_half, _mm256_set1_epi32(127)), 23);
    const __m256 seed = _mm256_i32gather_ps(kSqrtSeedLut512, lut_idx, 4);
    __m256 y = _mm256_mul_ps(seed, _mm256_castsi256_ps(scale_bits));

    y = _mm256_mul_ps(v_half, _mm256_add_ps(y, _mm256_div_ps(x_work, y)));
    y = _mm256_mul_ps(v_half, _mm256_add_ps(y, _mm256_div_ps(x_work, y)));

    y = _mm256_blendv_ps(y, _mm256_mul_ps(y, _mm256_set1_ps(1.0f / 4096.0f)), is_sub_ps);
    __m256 res = _mm256_blendv_ps(v_zero, y, pos_fin_mask);
    res = _mm256_blendv_ps(res, _mm256_castsi256_ps(inf_i), is_pos_inf_ps);
    res = _mm256_blendv_ps(res, _mm256_castsi256_ps(_mm256_set1_epi32(0x7FC00000)), is_nan_ps);
    return res;
}

void det_sin_batch_avx2(const f32* in, f32* out, usize n) noexcept {
    usize i = 0;
    for (; i + 8 <= n; i += 8) {
        _mm256_storeu_ps(out + i, det_sin_avx2(_mm256_loadu_ps(in + i)));
    }
    for (; i < n; ++i) out[i] = det_sin(in[i]);
}

void det_cos_batch_avx2(const f32* in, f32* out, usize n) noexcept {
    usize i = 0;
    for (; i + 8 <= n; i += 8) {
        _mm256_storeu_ps(out + i, det_cos_avx2(_mm256_loadu_ps(in + i)));
    }
    for (; i < n; ++i) out[i] = det_cos(in[i]);
}

void det_atan2_batch_avx2(const f32* in_y, const f32* in_x, f32* out, usize n) noexcept {
    usize i = 0;
    for (; i + 8 <= n; i += 8) {
        _mm256_storeu_ps(out + i, det_atan2_avx2(_mm256_loadu_ps(in_y + i), _mm256_loadu_ps(in_x + i)));
    }
    for (; i < n; ++i) out[i] = det_atan2(in_y[i], in_x[i]);
}

void det_sqrt_batch_avx2(const f32* in, f32* out, usize n) noexcept {
    usize i = 0;
    for (; i + 8 <= n; i += 8) {
        _mm256_storeu_ps(out + i, det_sqrt_avx2(_mm256_loadu_ps(in + i)));
    }
    for (; i < n; ++i) out[i] = det_sqrt(in[i]);
}

#else

void det_sin_batch_avx2(const f32* in, f32* out, usize n) noexcept { det_sin_batch_scalar(in, out, n); }
void det_cos_batch_avx2(const f32* in, f32* out, usize n) noexcept { det_cos_batch_scalar(in, out, n); }
void det_atan2_batch_avx2(const f32* in_y, const f32* in_x, f32* out, usize n) noexcept { det_atan2_batch_scalar(in_y, in_x, out, n); }
void det_sqrt_batch_avx2(const f32* in, f32* out, usize n) noexcept { det_sqrt_batch_scalar(in, out, n); }

#endif

#if defined(__aarch64__) || defined(_M_ARM64)

namespace {

inline void det_sincos_neon_impl(float32x4_t x, float32x4_t& out_sin, float32x4_t& out_cos) noexcept {
    const uint32x4_t x_bits    = vreinterpretq_u32_f32(x);
    const uint32x4_t abs_bits  = vandq_u32(x_bits, vdupq_n_u32(0x7FFFFFFFu));
    const uint32x4_t ge_large  = vcgeq_u32(abs_bits, vdupq_n_u32(kLargeAngleMinBits));
    const uint32x4_t lt_small  = vcltq_u32(abs_bits, vdupq_n_u32(kSmallAngleMaxBits));
    const uint32x4_t special   = vorrq_u32(ge_large, lt_small);

    if (__builtin_expect(vmaxvq_u32(special) != 0u, 0)) {
        alignas(16) f32 xv[4];
        alignas(16) f32 sv[4];
        alignas(16) f32 cv[4];
        vst1q_f32(xv, x);
        for (int i = 0; i < 4; ++i) {
            det_sincos(xv[i], sv[i], cv[i]);
        }
        out_sin = vld1q_f32(sv);
        out_cos = vld1q_f32(cv);
        return;
    }

    // Fast path: all 4 lanes strictly in [2^-12, 2^20) — exact IEEE-754 f64 reduction (ZERO FMA).
    const float64x2_t v_inv2pi = vdupq_n_f64(kInvTwoPiF64);
    const float64x2_t v_2pi    = vdupq_n_f64(kTwoPiF64);
    const float64x2_t v_256    = vdupq_n_f64(256.0);
    const float64x2_t v_inv256 = vdupq_n_f64(1.0 / 256.0);
    const float64x2_t v_zero_d = vdupq_n_f64(0.0);
    const float64x2_t v_one_d  = vdupq_n_f64(1.0);
    const int32x2_t   v_i0     = vdup_n_s32(0);
    const int32x2_t   v_i255   = vdup_n_s32(255);

    auto reduce2 = [&](float32x2_t xf, int32x2_t& out_idx2, float32x2_t& out_r2) noexcept {
        const float64x2_t xd = vcvt_f64_f32(xf);
        const float64x2_t td = vmulq_f64(xd, v_inv2pi);
        const float64x2_t kd = vrndmq_f64(td);
        float64x2_t ud       = vsubq_f64(td, kd);
        const uint64x2_t bad = vorrq_u64(vcgeq_f64(ud, v_one_d), vcltq_f64(ud, v_zero_d));
        ud = vbslq_f64(bad, v_zero_d, ud);
        int32x2_t idx2 = vmovn_s64(vcvtq_s64_f64(vmulq_f64(ud, v_256)));
        idx2 = vmin_s32(vmax_s32(idx2, v_i0), v_i255);
        const float64x2_t idx_d = vcvtq_f64_s64(vmovl_s32(idx2));
        const float64x2_t frac  = vsubq_f64(ud, vmulq_f64(idx_d, v_inv256));
        out_idx2 = idx2;
        out_r2   = vcvt_f32_f64(vmulq_f64(frac, v_2pi));
    };

    int32x2_t   idx_lo, idx_hi;
    float32x2_t r_lo, r_hi;
    reduce2(vget_low_f32(x),  idx_lo, r_lo);
    reduce2(vget_high_f32(x), idx_hi, r_hi);

    alignas(16) i32 idx_arr[4];
    vst1q_s32(idx_arr, vcombine_s32(idx_lo, idx_hi));
    alignas(16) f32 s0_arr[4] = {
        kSinLut256[idx_arr[0]], kSinLut256[idx_arr[1]],
        kSinLut256[idx_arr[2]], kSinLut256[idx_arr[3]]
    };
    alignas(16) f32 c0_arr[4] = {
        kCosLut256[idx_arr[0]], kCosLut256[idx_arr[1]],
        kCosLut256[idx_arr[2]], kCosLut256[idx_arr[3]]
    };

    const float32x4_t s0  = vld1q_f32(s0_arr);
    const float32x4_t c0  = vld1q_f32(c0_arr);
    const float32x4_t r   = vcombine_f32(r_lo, r_hi);
    const float32x4_t r2  = vmulq_f32(r, r);

    const float32x4_t sr = vaddq_f32(
        r,
        vmulq_f32(vmulq_f32(r, r2),
                  vaddq_f32(vdupq_n_f32(kSinC3), vmulq_f32(r2, vdupq_n_f32(kSinC5))))
    );
    const float32x4_t cm1 = vmulq_f32(
        r2,
        vaddq_f32(vdupq_n_f32(kCosC2),
                  vmulq_f32(r2, vaddq_f32(vdupq_n_f32(kCosC4),
                                          vmulq_f32(r2, vdupq_n_f32(kCosC6)))))
    );

    out_sin = vaddq_f32(s0, vaddq_f32(vmulq_f32(s0, cm1), vmulq_f32(c0, sr)));
    out_cos = vaddq_f32(c0, vsubq_f32(vmulq_f32(c0, cm1), vmulq_f32(s0, sr)));
}

} // namespace

float32x4_t det_sin_neon(float32x4_t x) noexcept {
    float32x4_t s, c;
    det_sincos_neon_impl(x, s, c);
    return s;
}

float32x4_t det_cos_neon(float32x4_t x) noexcept {
    float32x4_t s, c;
    det_sincos_neon_impl(x, s, c);
    return c;
}

float32x4_t det_atan2_neon(float32x4_t y, float32x4_t x) noexcept {
    const uint32x4_t abs_mask = vdupq_n_u32(0x7FFFFFFFu);
    const uint32x4_t inf_bits = vdupq_n_u32(0x7F800000u);
    const uint32x4_t ax_u     = vandq_u32(vreinterpretq_u32_f32(x), abs_mask);
    const uint32x4_t ay_u     = vandq_u32(vreinterpretq_u32_f32(y), abs_mask);
    const uint32x4_t nf       = vorrq_u32(vcgeq_u32(ax_u, inf_bits), vcgeq_u32(ay_u, inf_bits));

    if (__builtin_expect(vmaxvq_u32(nf) != 0u, 0)) {
        alignas(16) f32 yv[4];
        alignas(16) f32 xv[4];
        alignas(16) f32 rv[4];
        vst1q_f32(yv, y);
        vst1q_f32(xv, x);
        for (int i = 0; i < 4; ++i) rv[i] = det_atan2(yv[i], xv[i]);
        return vld1q_f32(rv);
    }

    const float32x4_t v_zero = vdupq_n_f32(0.0f);
    const float32x4_t v_one  = vdupq_n_f32(1.0f);
    const float32x4_t ax     = vreinterpretq_f32_u32(ax_u);
    const float32x4_t ay     = vreinterpretq_f32_u32(ay_u);

    const uint32x4_t  swap_mask = vcgtq_f32(ay, ax);
    const float32x4_t mn        = vbslq_f32(swap_mask, ax, ay);
    const float32x4_t mx        = vbslq_f32(swap_mask, ay, ax);

    const uint32x4_t  zero_mx = vceqq_f32(mx, v_zero);
    const float32x4_t safe_mx = vbslq_f32(zero_mx, v_one, mx);
    float32x4_t z             = vbslq_f32(zero_mx, v_zero, vdivq_f32(mn, safe_mx));
    z = vbslq_f32(vcltq_f32(z, v_zero), v_zero, z);
    z = vbslq_f32(vcgtq_f32(z, v_one),  v_one,  z);

    int32x4_t idx = vcvtq_s32_f32(vmulq_f32(z, vdupq_n_f32(64.0f)));
    idx = vminq_s32(vmaxq_s32(idx, vdupq_n_s32(0)), vdupq_n_s32(63));

    const float32x4_t z0 = vmulq_f32(
        vaddq_f32(vcvtq_f32_s32(idx), vdupq_n_f32(0.5f)),
        vdupq_n_f32(1.0f / 64.0f)
    );
    const float32x4_t d    = vdivq_f32(vsubq_f32(z, z0), vaddq_f32(v_one, vmulq_f32(z, z0)));
    const float32x4_t d2   = vmulq_f32(d, d);
    const float32x4_t poly = vaddq_f32(
        v_one,
        vmulq_f32(d2, vaddq_f32(vdupq_n_f32(kAtanC3), vmulq_f32(d2, vdupq_n_f32(kAtanC5))))
    );

    alignas(16) i32 idx_arr[4];
    vst1q_s32(idx_arr, idx);
    alignas(16) f32 lut_arr[4] = {
        kAtanLut64[idx_arr[0]], kAtanLut64[idx_arr[1]],
        kAtanLut64[idx_arr[2]], kAtanLut64[idx_arr[3]]
    };
    const float32x4_t at = vaddq_f32(vld1q_f32(lut_arr), vmulq_f32(d, poly));

    float32x4_t r = vbslq_f32(swap_mask, vsubq_f32(vdupq_n_f32(kHalfPi), at), at);
    const uint32x4_t x_neg = vcltq_f32(x, v_zero);
    r = vbslq_f32(x_neg, vsubq_f32(vdupq_n_f32(kPi), r), r);
    const uint32x4_t r_is_zero = vceqq_f32(r, v_zero);
    const uint32x4_t y_sign    = vandq_u32(vreinterpretq_u32_f32(y), vdupq_n_u32(0x80000000u));
    r = vreinterpretq_f32_u32(veorq_u32(vreinterpretq_u32_f32(r), y_sign));
    r = vbslq_f32(vorrq_u32(zero_mx, r_is_zero), v_zero, r);
    return r;
}

float32x4_t det_sqrt_neon(float32x4_t x) noexcept {
    const float32x4_t v_zero     = vdupq_n_f32(0.0f);
    const float32x4_t v_half     = vdupq_n_f32(0.5f);
    const uint32x4_t  x_bits     = vreinterpretq_u32_f32(x);
    const uint32x4_t  abs_u      = vandq_u32(x_bits, vdupq_n_u32(0x7FFFFFFFu));
    const uint32x4_t  inf_u      = vdupq_n_u32(0x7F800000u);
    const uint32x4_t  is_nan     = vcgtq_u32(abs_u, inf_u);
    const uint32x4_t  is_pos_inf = vceqq_u32(x_bits, inf_u);
    const uint32x4_t  pos_fin    = vbicq_u32(vcgtq_f32(x, v_zero), vorrq_u32(is_nan, is_pos_inf));

    const float32x4_t x_pos  = vbslq_f32(pos_fin, x, vdupq_n_f32(1.0f));
    const uint32x4_t  raw    = vreinterpretq_u32_f32(x_pos);
    const uint32x4_t  is_sub = vcltq_u32(raw, vdupq_n_u32(0x00800000u));

    const float32x4_t x_work = vbslq_f32(is_sub, vmulq_f32(x_pos, vdupq_n_f32(16777216.0f)), x_pos);
    const uint32x4_t  u      = vreinterpretq_u32_f32(x_work);

    const int32x4_t   exp_biased = vreinterpretq_s32_u32(vandq_u32(vshrq_n_u32(u, 23), vdupq_n_u32(0xFFu)));
    const int32x4_t   exp        = vsubq_s32(exp_biased, vdupq_n_s32(127));
    const int32x4_t   exp_half   = vshrq_n_s32(exp, 1);
    const uint32x4_t  exp_odd    = vandq_u32(vreinterpretq_u32_s32(exp), vdupq_n_u32(1u));
    const uint32x4_t  mant_idx   = vandq_u32(vshrq_n_u32(u, 15), vdupq_n_u32(0xFFu));
    const uint32x4_t  lut_idx    = vorrq_u32(vshlq_n_u32(exp_odd, 8), mant_idx);

    const uint32x4_t  scale_bits = vshlq_n_u32(vreinterpretq_u32_s32(vaddq_s32(exp_half, vdupq_n_s32(127))), 23);

    alignas(16) u32 lut_arr[4];
    vst1q_u32(lut_arr, lut_idx);
    alignas(16) f32 seed_arr[4] = {
        kSqrtSeedLut512[lut_arr[0]], kSqrtSeedLut512[lut_arr[1]],
        kSqrtSeedLut512[lut_arr[2]], kSqrtSeedLut512[lut_arr[3]]
    };

    float32x4_t y = vmulq_f32(vld1q_f32(seed_arr), vreinterpretq_f32_u32(scale_bits));
    y = vmulq_f32(v_half, vaddq_f32(y, vdivq_f32(x_work, y)));
    y = vmulq_f32(v_half, vaddq_f32(y, vdivq_f32(x_work, y)));

    y = vbslq_f32(is_sub, vmulq_f32(y, vdupq_n_f32(1.0f / 4096.0f)), y);
    float32x4_t res = vbslq_f32(pos_fin, y, v_zero);
    res = vbslq_f32(is_pos_inf, vreinterpretq_f32_u32(inf_u), res);
    res = vbslq_f32(is_nan, vreinterpretq_f32_u32(vdupq_n_u32(0x7FC00000u)), res);
    return res;
}

void det_sin_batch_neon(const f32* in, f32* out, usize n) noexcept {
    usize i = 0;
    for (; i + 8 <= n; i += 8) {
        vst1q_f32(out + i + 0, det_sin_neon(vld1q_f32(in + i + 0)));
        vst1q_f32(out + i + 4, det_sin_neon(vld1q_f32(in + i + 4)));
    }
    for (; i + 4 <= n; i += 4) {
        vst1q_f32(out + i, det_sin_neon(vld1q_f32(in + i)));
    }
    for (; i < n; ++i) out[i] = det_sin(in[i]);
}

void det_cos_batch_neon(const f32* in, f32* out, usize n) noexcept {
    usize i = 0;
    for (; i + 8 <= n; i += 8) {
        vst1q_f32(out + i + 0, det_cos_neon(vld1q_f32(in + i + 0)));
        vst1q_f32(out + i + 4, det_cos_neon(vld1q_f32(in + i + 4)));
    }
    for (; i + 4 <= n; i += 4) {
        vst1q_f32(out + i, det_cos_neon(vld1q_f32(in + i)));
    }
    for (; i < n; ++i) out[i] = det_cos(in[i]);
}

void det_atan2_batch_neon(const f32* in_y, const f32* in_x, f32* out, usize n) noexcept {
    usize i = 0;
    for (; i + 8 <= n; i += 8) {
        vst1q_f32(out + i + 0, det_atan2_neon(vld1q_f32(in_y + i + 0), vld1q_f32(in_x + i + 0)));
        vst1q_f32(out + i + 4, det_atan2_neon(vld1q_f32(in_y + i + 4), vld1q_f32(in_x + i + 4)));
    }
    for (; i + 4 <= n; i += 4) {
        vst1q_f32(out + i, det_atan2_neon(vld1q_f32(in_y + i), vld1q_f32(in_x + i)));
    }
    for (; i < n; ++i) out[i] = det_atan2(in_y[i], in_x[i]);
}

void det_sqrt_batch_neon(const f32* in, f32* out, usize n) noexcept {
    usize i = 0;
    for (; i + 8 <= n; i += 8) {
        vst1q_f32(out + i + 0, det_sqrt_neon(vld1q_f32(in + i + 0)));
        vst1q_f32(out + i + 4, det_sqrt_neon(vld1q_f32(in + i + 4)));
    }
    for (; i + 4 <= n; i += 4) {
        vst1q_f32(out + i, det_sqrt_neon(vld1q_f32(in + i)));
    }
    for (; i < n; ++i) out[i] = det_sqrt(in[i]);
}

#else

void det_sin_batch_neon(const f32* in, f32* out, usize n) noexcept { det_sin_batch_scalar(in, out, n); }
void det_cos_batch_neon(const f32* in, f32* out, usize n) noexcept { det_cos_batch_scalar(in, out, n); }
void det_atan2_batch_neon(const f32* in_y, const f32* in_x, f32* out, usize n) noexcept { det_atan2_batch_scalar(in_y, in_x, out, n); }
void det_sqrt_batch_neon(const f32* in, f32* out, usize n) noexcept { det_sqrt_batch_scalar(in, out, n); }

#endif

void det_sin_batch_simd(const f32* in, f32* out, usize n) noexcept {
#if defined(__AVX2__)
    det_sin_batch_avx2(in, out, n);
#elif defined(__aarch64__) || defined(_M_ARM64)
    det_sin_batch_neon(in, out, n);
#else
    det_sin_batch_scalar(in, out, n);
#endif
}

void det_cos_batch_simd(const f32* in, f32* out, usize n) noexcept {
#if defined(__AVX2__)
    det_cos_batch_avx2(in, out, n);
#elif defined(__aarch64__) || defined(_M_ARM64)
    det_cos_batch_neon(in, out, n);
#else
    det_cos_batch_scalar(in, out, n);
#endif
}

void det_atan2_batch_simd(const f32* in_y, const f32* in_x, f32* out, usize n) noexcept {
#if defined(__AVX2__)
    det_atan2_batch_avx2(in_y, in_x, out, n);
#elif defined(__aarch64__) || defined(_M_ARM64)
    det_atan2_batch_neon(in_y, in_x, out, n);
#else
    det_atan2_batch_scalar(in_y, in_x, out, n);
#endif
}

void det_sqrt_batch_simd(const f32* in, f32* out, usize n) noexcept {
#if defined(__AVX2__)
    det_sqrt_batch_avx2(in, out, n);
#elif defined(__aarch64__) || defined(_M_ARM64)
    det_sqrt_batch_neon(in, out, n);
#else
    det_sqrt_batch_scalar(in, out, n);
#endif
}

} // namespace ae::core
