#pragma once
// Bit-exact deterministic math library (ZERO libm calls, ZERO FMA, ZERO UB on non-finite inputs).
// Guarantees 0-bit difference across Scalar, x86_64 AVX2, and ARM64 NEON for ALL IEEE-754 f32 inputs:
//   NaN, +/-Inf, -0.0f, subnormals, normal range, and large angles up to +/-FLT_MAX.
//
// Coordinate & rotation conventions (aligned with ABI v2):
//   - Right-handed (RH), +Y up, camera forward -Z
//   - Quaternion storage order: (x, y, z, w)
//   - Mat3x4: row-major 3x4 with translation at indices 3, 7, 11

#include "ae/core/types.hpp"
#include <array>

#if defined(__AVX2__)
#include <immintrin.h>
#elif defined(__aarch64__) || defined(_M_ARM64)
#include <arm_neon.h>
#endif

namespace ae::core {

inline constexpr f32 kPi       = 3.14159265358979323846f;
inline constexpr f32 kTwoPi    = 6.28318530717958647692f;
inline constexpr f32 kHalfPi   = 1.57079632679489661923f;
inline constexpr f32 kQuarterPi = 0.78539816339744830962f;
inline constexpr f32 kThreeQuarterPi = 2.35619449019234492885f;
inline constexpr f32 kInvTwoPi = 0.15915494309189533577f;

// Compile-time generated 64-byte aligned lookup tables (identical across all platforms/compilers)
extern const f32 kSinLut256[256];
extern const f32 kCosLut256[256];
extern const f32 kAtanLut64[64];
extern const f32 kSqrtSeedLut512[512];

// Pure bit-level IEEE-754 floor (no libm, no UB)
[[nodiscard]] f32 det_floor(f32 x) noexcept;
[[nodiscard]] f64 det_floor_f64(f64 x) noexcept;

// Scalar deterministic transcendentals & sqrt (100% bit-exact with AVX2 variants)
[[nodiscard]] f32  det_sin(f32 x) noexcept;
[[nodiscard]] f32  det_cos(f32 x) noexcept;
void               det_sincos(f32 x, f32& out_sin, f32& out_cos) noexcept;
[[nodiscard]] f32  det_atan2(f32 y, f32 x) noexcept;
[[nodiscard]] f32  det_sqrt(f32 x) noexcept;

// Batch scalar, AVX2, NEON, and portable SIMD kernels (guaranteed 0-bit diff across all IEEE-754 inputs)
void det_sin_batch_scalar(const f32* in, f32* out, usize n) noexcept;
void det_cos_batch_scalar(const f32* in, f32* out, usize n) noexcept;
void det_atan2_batch_scalar(const f32* in_y, const f32* in_x, f32* out, usize n) noexcept;
void det_sqrt_batch_scalar(const f32* in, f32* out, usize n) noexcept;

void det_sin_batch_avx2(const f32* in, f32* out, usize n) noexcept;
void det_cos_batch_avx2(const f32* in, f32* out, usize n) noexcept;
void det_atan2_batch_avx2(const f32* in_y, const f32* in_x, f32* out, usize n) noexcept;
void det_sqrt_batch_avx2(const f32* in, f32* out, usize n) noexcept;

void det_sin_batch_neon(const f32* in, f32* out, usize n) noexcept;
void det_cos_batch_neon(const f32* in, f32* out, usize n) noexcept;
void det_atan2_batch_neon(const f32* in_y, const f32* in_x, f32* out, usize n) noexcept;
void det_sqrt_batch_neon(const f32* in, f32* out, usize n) noexcept;

void det_sin_batch_simd(const f32* in, f32* out, usize n) noexcept;
void det_cos_batch_simd(const f32* in, f32* out, usize n) noexcept;
void det_atan2_batch_simd(const f32* in_y, const f32* in_x, f32* out, usize n) noexcept;
void det_sqrt_batch_simd(const f32* in, f32* out, usize n) noexcept;

#if defined(__AVX2__)
[[nodiscard]] __m256 det_sin_avx2(__m256 x) noexcept;
[[nodiscard]] __m256 det_cos_avx2(__m256 x) noexcept;
[[nodiscard]] __m256 det_atan2_avx2(__m256 y, __m256 x) noexcept;
[[nodiscard]] __m256 det_sqrt_avx2(__m256 x) noexcept;
#elif defined(__aarch64__) || defined(_M_ARM64)
[[nodiscard]] float32x4_t det_sin_neon(float32x4_t x) noexcept;
[[nodiscard]] float32x4_t det_cos_neon(float32x4_t x) noexcept;
[[nodiscard]] float32x4_t det_atan2_neon(float32x4_t y, float32x4_t x) noexcept;
[[nodiscard]] float32x4_t det_sqrt_neon(float32x4_t x) noexcept;
#endif

// Deterministic 3D vector, quaternion (xyzw), and 3x4 affine matrix (all zero implicit padding)
struct Vec3 {
    f32 x = 0.0f;
    f32 y = 0.0f;
    f32 z = 0.0f;

    constexpr Vec3 operator+(Vec3 o) const noexcept { return {x + o.x, y + o.y, z + o.z}; }
    constexpr Vec3 operator-(Vec3 o) const noexcept { return {x - o.x, y - o.y, z - o.z}; }
    constexpr Vec3 operator-() const noexcept { return {-x, -y, -z}; }
    constexpr Vec3 operator*(f32 s) const noexcept { return {x * s, y * s, z * s}; }
    constexpr Vec3& operator+=(Vec3 o) noexcept { x += o.x; y += o.y; z += o.z; return *this; }
    constexpr Vec3& operator-=(Vec3 o) noexcept { x -= o.x; y -= o.y; z -= o.z; return *this; }
    constexpr Vec3& operator*=(f32 s) noexcept { x *= s; y *= s; z *= s; return *this; }
};
AE_ASSERT_DETERMINISTIC_POD(Vec3);
static_assert(sizeof(Vec3) == 12, "Vec3 must have zero implicit padding");

[[nodiscard]] inline constexpr f32 dot(Vec3 a, Vec3 b) noexcept {
    return (a.x * b.x + a.y * b.y) + a.z * b.z;
}

[[nodiscard]] inline constexpr Vec3 cross(Vec3 a, Vec3 b) noexcept {
    return {
        a.y * b.z - a.z * b.y,
        a.z * b.x - a.x * b.z,
        a.x * b.y - a.y * b.x
    };
}

[[nodiscard]] inline f32 length_sq(Vec3 v) noexcept { return dot(v, v); }
[[nodiscard]] inline f32 length(Vec3 v) noexcept { return det_sqrt(length_sq(v)); }
[[nodiscard]] inline Vec3 normalize_safe(Vec3 v, Vec3 fallback = {0.0f, 0.0f, 1.0f}) noexcept {
    const f32 l2 = length_sq(v);
    if (!is_finite_f32(l2) || l2 <= 1e-12f) return fallback;
    const f32 inv = 1.0f / det_sqrt(l2);
    return v * inv;
}

struct Quat {
    f32 x = 0.0f;
    f32 y = 0.0f;
    f32 z = 0.0f;
    f32 w = 1.0f;

    [[nodiscard]] static Quat from_axis_angle(Vec3 axis, f32 radians) noexcept {
        const Vec3 n = normalize_safe(axis, {0.0f, 1.0f, 0.0f});
        f32 s = 0.0f, c = 1.0f;
        det_sincos(radians * 0.5f, s, c);
        return {n.x * s, n.y * s, n.z * s, c};
    }

    [[nodiscard]] static Quat nlerp(Quat a, Quat b, f32 t) noexcept {
        const f32 d = ((a.x * b.x + a.y * b.y) + a.z * b.z) + a.w * b.w;
        if (d < 0.0f) b = {-b.x, -b.y, -b.z, -b.w};
        const Quat r{
            a.x + (b.x - a.x) * t,
            a.y + (b.y - a.y) * t,
            a.z + (b.z - a.z) * t,
            a.w + (b.w - a.w) * t
        };
        const f32 len = det_sqrt(((r.x * r.x + r.y * r.y) + r.z * r.z) + r.w * r.w);
        if (!is_finite_f32(len) || len <= 1e-12f) return {0.0f, 0.0f, 0.0f, 1.0f};
        const f32 inv = 1.0f / len;
        return {r.x * inv, r.y * inv, r.z * inv, r.w * inv};
    }
};
AE_ASSERT_DETERMINISTIC_POD(Quat);
static_assert(sizeof(Quat) == 16, "Quat must have zero implicit padding");

struct Mat3x4 {
    f32 m[12] = {1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0};

    [[nodiscard]] static Mat3x4 from_trs(Vec3 t, Quat q, Vec3 s = {1.0f, 1.0f, 1.0f}) noexcept {
        const f32 xx = q.x * q.x, yy = q.y * q.y, zz = q.z * q.z;
        const f32 xy = q.x * q.y, xz = q.x * q.z, yz = q.y * q.z;
        const f32 wx = q.w * q.x, wy = q.w * q.y, wz = q.w * q.z;
        Mat3x4 out{};
        out.m[0]  = (1.0f - 2.0f * (yy + zz)) * s.x;
        out.m[1]  = 2.0f * (xy - wz) * s.y;
        out.m[2]  = 2.0f * (xz + wy) * s.z;
        out.m[3]  = t.x;
        out.m[4]  = 2.0f * (xy + wz) * s.x;
        out.m[5]  = (1.0f - 2.0f * (xx + zz)) * s.y;
        out.m[6]  = 2.0f * (yz - wx) * s.z;
        out.m[7]  = t.y;
        out.m[8]  = 2.0f * (xz - wy) * s.x;
        out.m[9]  = 2.0f * (yz + wx) * s.y;
        out.m[10] = (1.0f - 2.0f * (xx + yy)) * s.z;
        out.m[11] = t.z;
        return out;
    }
};
AE_ASSERT_DETERMINISTIC_POD(Mat3x4);
static_assert(sizeof(Mat3x4) == 48, "Mat3x4 must have zero implicit padding");

} // namespace ae::core
