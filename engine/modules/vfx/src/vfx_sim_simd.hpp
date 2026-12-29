#pragma once
// Internal header: Portable 0-bit-identical SIMD primitives (Scalar == AVX2 == ARM64 NEON)
// Guarantees: 0 libm calls, 0 FMA, exact IEEE-754 evaluation order across all platforms.

#include <cstdint>

#if defined(__AVX2__)
#include <immintrin.h>
#elif defined(__aarch64__) || defined(_M_ARM64)
#include <arm_neon.h>
#endif

namespace ae::vfx::detail {

struct SimdScalar {
    static constexpr uint32_t kWidth = 1u;
    using F32  = float;
    using I32  = int32_t;
    using U32  = uint32_t;
    using Mask = bool;

    static inline F32 splat_f32(float v) noexcept { return v; }
    static inline I32 splat_i32(int32_t v) noexcept { return v; }
    static inline U32 splat_u32(uint32_t v) noexcept { return v; }
    static inline F32 load_f32(const float* p) noexcept { return *p; }
    static inline void store_f32(float* p, F32 v) noexcept { *p = v; }

    static inline F32 add(F32 a, F32 b) noexcept { return a + b; }
    static inline F32 sub(F32 a, F32 b) noexcept { return a - b; }
    static inline F32 mul(F32 a, F32 b) noexcept { return a * b; }
    static inline F32 div(F32 a, F32 b) noexcept { return a / b; }

    static inline I32 add_i32(I32 a, I32 b) noexcept { return static_cast<int32_t>(static_cast<uint32_t>(a) + static_cast<uint32_t>(b)); }
    static inline I32 sub_i32(I32 a, I32 b) noexcept { return static_cast<int32_t>(static_cast<uint32_t>(a) - static_cast<uint32_t>(b)); }
    static inline U32 mul_u32(U32 a, U32 b) noexcept { return a * b; }
    static inline U32 xor_u32(U32 a, U32 b) noexcept { return a ^ b; }
    static inline U32 and_u32(U32 a, U32 b) noexcept { return a & b; }
    template <int Shift>
    static inline U32 shr_u32(U32 a) noexcept { return a >> Shift; }

    static inline U32 i32_to_u32(I32 a) noexcept { return static_cast<uint32_t>(a); }
    static inline I32 u32_to_i32(U32 a) noexcept { return static_cast<int32_t>(a); }
    static inline F32 cvt_i32_f32(I32 a) noexcept { return static_cast<float>(a); }
    static inline I32 trunc_f32_i32(F32 a) noexcept { return static_cast<int32_t>(a); }

    static inline Mask cmp_lt(F32 a, F32 b) noexcept { return a < b; }
    static inline Mask cmp_ge(F32 a, F32 b) noexcept { return a >= b; }
    static inline F32  select(Mask m, F32 t, F32 f) noexcept { return m ? t : f; }
    static inline I32  mask_to_one_i32(Mask m) noexcept { return m ? 1 : 0; }
};

#if defined(__AVX2__)
struct SimdAvx2 {
    static constexpr uint32_t kWidth = 8u;
    using F32  = __m256;
    using I32  = __m256i;
    using U32  = __m256i;
    using Mask = __m256;

    static inline F32 splat_f32(float v) noexcept { return _mm256_set1_ps(v); }
    static inline I32 splat_i32(int32_t v) noexcept { return _mm256_set1_epi32(v); }
    static inline U32 splat_u32(uint32_t v) noexcept { return _mm256_set1_epi32(static_cast<int32_t>(v)); }
    static inline F32 load_f32(const float* p) noexcept { return _mm256_loadu_ps(p); }
    static inline void store_f32(float* p, F32 v) noexcept { _mm256_storeu_ps(p, v); }

    static inline F32 add(F32 a, F32 b) noexcept { return _mm256_add_ps(a, b); }
    static inline F32 sub(F32 a, F32 b) noexcept { return _mm256_sub_ps(a, b); }
    static inline F32 mul(F32 a, F32 b) noexcept { return _mm256_mul_ps(a, b); }
    static inline F32 div(F32 a, F32 b) noexcept { return _mm256_div_ps(a, b); }

    static inline I32 add_i32(I32 a, I32 b) noexcept { return _mm256_add_epi32(a, b); }
    static inline I32 sub_i32(I32 a, I32 b) noexcept { return _mm256_sub_epi32(a, b); }
    static inline U32 mul_u32(U32 a, U32 b) noexcept { return _mm256_mullo_epi32(a, b); }
    static inline U32 xor_u32(U32 a, U32 b) noexcept { return _mm256_xor_si256(a, b); }
    static inline U32 and_u32(U32 a, U32 b) noexcept { return _mm256_and_si256(a, b); }
    template <int Shift>
    static inline U32 shr_u32(U32 a) noexcept { return _mm256_srli_epi32(a, Shift); }

    static inline U32 i32_to_u32(I32 a) noexcept { return a; }
    static inline I32 u32_to_i32(U32 a) noexcept { return a; }
    static inline F32 cvt_i32_f32(I32 a) noexcept { return _mm256_cvtepi32_ps(a); }
    static inline I32 trunc_f32_i32(F32 a) noexcept { return _mm256_cvttps_epi32(a); }

    static inline Mask cmp_lt(F32 a, F32 b) noexcept { return _mm256_cmp_ps(a, b, _CMP_LT_OQ); }
    static inline Mask cmp_ge(F32 a, F32 b) noexcept { return _mm256_cmp_ps(a, b, _CMP_GE_OQ); }
    static inline F32  select(Mask m, F32 t, F32 f) noexcept { return _mm256_blendv_ps(f, t, m); }
    static inline I32  mask_to_one_i32(Mask m) noexcept {
        return _mm256_and_si256(_mm256_castps_si256(m), _mm256_set1_epi32(1));
    }
};
#endif

#if defined(__aarch64__) || defined(_M_ARM64)
struct SimdNeon {
    static constexpr uint32_t kWidth = 4u;
    using F32  = float32x4_t;
    using I32  = int32x4_t;
    using U32  = uint32x4_t;
    using Mask = uint32x4_t;

    static inline F32 splat_f32(float v) noexcept { return vdupq_n_f32(v); }
    static inline I32 splat_i32(int32_t v) noexcept { return vdupq_n_s32(v); }
    static inline U32 splat_u32(uint32_t v) noexcept { return vdupq_n_u32(v); }
    static inline F32 load_f32(const float* p) noexcept { return vld1q_f32(p); }
    static inline void store_f32(float* p, F32 v) noexcept { vst1q_f32(p, v); }

    static inline F32 add(F32 a, F32 b) noexcept { return vaddq_f32(a, b); }
    static inline F32 sub(F32 a, F32 b) noexcept { return vsubq_f32(a, b); }
    static inline F32 mul(F32 a, F32 b) noexcept { return vmulq_f32(a, b); }
    static inline F32 div(F32 a, F32 b) noexcept { return vdivq_f32(a, b); }

    static inline I32 add_i32(I32 a, I32 b) noexcept { return vaddq_s32(a, b); }
    static inline I32 sub_i32(I32 a, I32 b) noexcept { return vsubq_s32(a, b); }
    static inline U32 mul_u32(U32 a, U32 b) noexcept { return vmulq_u32(a, b); }
    static inline U32 xor_u32(U32 a, U32 b) noexcept { return veorq_u32(a, b); }
    static inline U32 and_u32(U32 a, U32 b) noexcept { return vandq_u32(a, b); }
    template <int Shift>
    static inline U32 shr_u32(U32 a) noexcept { return vshrq_n_u32(a, Shift); }

    static inline U32 i32_to_u32(I32 a) noexcept { return vreinterpretq_u32_s32(a); }
    static inline I32 u32_to_i32(U32 a) noexcept { return vreinterpretq_s32_u32(a); }
    static inline F32 cvt_i32_f32(I32 a) noexcept { return vcvtq_f32_s32(a); }
    static inline I32 trunc_f32_i32(F32 a) noexcept { return vcvtq_s32_f32(a); }

    static inline Mask cmp_lt(F32 a, F32 b) noexcept { return vcltq_f32(a, b); }
    static inline Mask cmp_ge(F32 a, F32 b) noexcept { return vcgeq_f32(a, b); }
    static inline F32  select(Mask m, F32 t, F32 f) noexcept { return vbslq_f32(m, t, f); }
    static inline I32  mask_to_one_i32(Mask m) noexcept {
        return vreinterpretq_s32_u32(vandq_u32(m, vdupq_n_u32(1u)));
    }
};
#endif

// Exact finite clamp (no NaN-dependent min/max intrinsics)
template <typename S>
inline typename S::F32 clamp_f32(typename S::F32 x, typename S::F32 lo, typename S::F32 hi) noexcept {
    x = S::select(S::cmp_lt(x, lo), lo, x);
    x = S::select(S::cmp_lt(hi, x), hi, x);
    return x;
}

// Exact bit-identical floor to int32 for bounded lattice coordinates
template <typename S>
inline typename S::I32 floor_i32_bounded(typename S::F32 x) noexcept {
    const auto lim = S::splat_f32(1048576.0f);
    const auto nlim = S::splat_f32(-1048576.0f);
    const auto xc = clamp_f32<S>(x, nlim, lim);
    const auto tr = S::trunc_f32_i32(xc);
    const auto ftr = S::cvt_i32_f32(tr);
    return S::sub_i32(tr, S::mask_to_one_i32(S::cmp_lt(xc, ftr)));
}

// Deterministic 3D integer cell hash -> 3 signed 10-bit potential components in [-1, +1)
template <typename S>
inline void cell_potential3(typename S::I32 ix, typename S::I32 iy, typename S::I32 iz,
                            typename S::F32& ox, typename S::F32& oy, typename S::F32& oz) noexcept {
    auto h = S::xor_u32(
        S::xor_u32(S::mul_u32(S::i32_to_u32(ix), S::splat_u32(0x27d4eb2du)),
                   S::mul_u32(S::i32_to_u32(iy), S::splat_u32(0x165667b1u))),
        S::mul_u32(S::i32_to_u32(iz), S::splat_u32(0x9e3779b9u)));
    h = S::xor_u32(h, S::template shr_u32<16>(h));
    h = S::mul_u32(h, S::splat_u32(0x7feb352du));
    h = S::xor_u32(h, S::template shr_u32<15>(h));
    h = S::mul_u32(h, S::splat_u32(0x846ca68bu));
    h = S::xor_u32(h, S::template shr_u32<16>(h));

    const auto mask10 = S::splat_u32(1023u);
    const auto scale  = S::splat_f32(1.0f / 512.0f);
    const auto one    = S::splat_f32(1.0f);

    const auto vx = S::cvt_i32_f32(S::u32_to_i32(S::and_u32(h, mask10)));
    const auto vy = S::cvt_i32_f32(S::u32_to_i32(S::and_u32(S::template shr_u32<10>(h), mask10)));
    const auto vz = S::cvt_i32_f32(S::u32_to_i32(S::and_u32(S::template shr_u32<20>(h), mask10)));

    ox = S::sub(S::mul(vx, scale), one);
    oy = S::sub(S::mul(vy, scale), one);
    oz = S::sub(S::mul(vz, scale), one);
}

// Analytic divergence-free 3D curl-noise: curl(Psi) = (dPz/dy - dPy/dz, dPx/dz - dPz/dx, dPy/dx - dPx/dy)
// Uses C1 cubic Hermite smoothstep potential on 3D integer lattice (only 8 hashes, 0 libm, 0 FMA).
template <typename S>
inline void eval_curl_noise3(typename S::F32 px, typename S::F32 py, typename S::F32 pz,
                             typename S::F32 freq, typename S::F32 scroll_y,
                             typename S::F32& cx, typename S::F32& cy, typename S::F32& cz) noexcept {
    const auto x = S::mul(px, freq);
    const auto y = S::add(S::mul(py, freq), scroll_y);
    const auto z = S::mul(pz, freq);

    const auto ix0 = floor_i32_bounded<S>(x);
    const auto iy0 = floor_i32_bounded<S>(y);
    const auto iz0 = floor_i32_bounded<S>(z);
    const auto i1  = S::splat_i32(1);
    const auto ix1 = S::add_i32(ix0, i1);
    const auto iy1 = S::add_i32(iy0, i1);
    const auto iz1 = S::add_i32(iz0, i1);

    const auto fx = S::sub(x, S::cvt_i32_f32(ix0));
    const auto fy = S::sub(y, S::cvt_i32_f32(iy0));
    const auto fz = S::sub(z, S::cvt_i32_f32(iz0));

    const auto c1 = S::splat_f32(1.0f);
    const auto c2 = S::splat_f32(2.0f);
    const auto c3 = S::splat_f32(3.0f);
    const auto c6 = S::splat_f32(6.0f);

    const auto ux  = S::mul(S::mul(fx, fx), S::sub(c3, S::mul(c2, fx)));
    const auto uy  = S::mul(S::mul(fy, fy), S::sub(c3, S::mul(c2, fy)));
    const auto uz  = S::mul(S::mul(fz, fz), S::sub(c3, S::mul(c2, fz)));
    const auto dux = S::mul(S::mul(c6, fx), S::sub(c1, fx));
    const auto duy = S::mul(S::mul(c6, fy), S::sub(c1, fy));
    const auto duz = S::mul(S::mul(c6, fz), S::sub(c1, fz));

    typename S::F32 p000x, p000y, p000z, p100x, p100y, p100z;
    typename S::F32 p010x, p010y, p010z, p110x, p110y, p110z;
    typename S::F32 p001x, p001y, p001z, p101x, p101y, p101z;
    typename S::F32 p011x, p011y, p011z, p111x, p111y, p111z;

    cell_potential3<S>(ix0, iy0, iz0, p000x, p000y, p000z);
    cell_potential3<S>(ix1, iy0, iz0, p100x, p100y, p100z);
    cell_potential3<S>(ix0, iy1, iz0, p010x, p010y, p010z);
    cell_potential3<S>(ix1, iy1, iz0, p110x, p110y, p110z);
    cell_potential3<S>(ix0, iy0, iz1, p001x, p001y, p001z);
    cell_potential3<S>(ix1, iy0, iz1, p101x, p101y, p101z);
    cell_potential3<S>(ix0, iy1, iz1, p011x, p011y, p011z);
    cell_potential3<S>(ix1, iy1, iz1, p111x, p111y, p111z);

    auto lerp = [](typename S::F32 a, typename S::F32 b, typename S::F32 t) noexcept {
        return S::add(a, S::mul(S::sub(b, a), t));
    };

    // Partial derivatives of Psi_x: need dPx/dy and dPx/dz
    const auto x00 = lerp(p000x, p100x, ux);
    const auto x10 = lerp(p010x, p110x, ux);
    const auto x01 = lerp(p001x, p101x, ux);
    const auto x11 = lerp(p011x, p111x, ux);
    const auto dPx_dy = S::mul(lerp(S::sub(x10, x00), S::sub(x11, x01), uz), duy);
    const auto dPx_dz = S::mul(S::sub(lerp(x01, x11, uy), lerp(x00, x10, uy)), duz);

    // Partial derivatives of Psi_y: need dPy/dx and dPy/dz
    const auto y00 = lerp(p000y, p100y, ux);
    const auto y10 = lerp(p010y, p110y, ux);
    const auto y01 = lerp(p001y, p101y, ux);
    const auto y11 = lerp(p011y, p111y, ux);
    const auto dPy_dx_00 = S::sub(p100y, p000y);
    const auto dPy_dx_10 = S::sub(p110y, p010y);
    const auto dPy_dx_01 = S::sub(p101y, p001y);
    const auto dPy_dx_11 = S::sub(p111y, p011y);
    const auto dPy_dx = S::mul(lerp(lerp(dPy_dx_00, dPy_dx_10, uy), lerp(dPy_dx_01, dPy_dx_11, uy), uz), dux);
    const auto dPy_dz = S::mul(S::sub(lerp(y01, y11, uy), lerp(y00, y10, uy)), duz);

    // Partial derivatives of Psi_z: need dPz/dx and dPz/dy
    const auto z00 = lerp(p000z, p100z, ux);
    const auto z10 = lerp(p010z, p110z, ux);
    const auto z01 = lerp(p001z, p101z, ux);
    const auto z11 = lerp(p011z, p111z, ux);
    const auto dPz_dx_00 = S::sub(p100z, p000z);
    const auto dPz_dx_10 = S::sub(p110z, p010z);
    const auto dPz_dx_01 = S::sub(p101z, p001z);
    const auto dPz_dx_11 = S::sub(p111z, p011z);
    const auto dPz_dx = S::mul(lerp(lerp(dPz_dx_00, dPz_dx_10, uy), lerp(dPz_dx_01, dPz_dx_11, uy), uz), dux);
    const auto dPz_dy = S::mul(lerp(S::sub(z10, z00), S::sub(z11, z01), uz), duy);

    cx = S::mul(S::sub(dPz_dy, dPy_dz), freq);
    cy = S::mul(S::sub(dPx_dz, dPz_dx), freq);
    cz = S::mul(S::sub(dPy_dx, dPx_dy), freq);
}

} // namespace ae::vfx::detail
