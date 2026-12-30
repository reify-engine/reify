#pragma once
// Unified ae::anim Deterministic Math (32-byte DualQuat, Quat NLERP, TRS, FNV-1a Hash)
// 100% zero-libm transcendentals via ae::core::det_math.

#include "ae/core/det_math.hpp"
#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <cstdint>
#include <cstring>

#if defined(__GNUC__) || defined(__clang__)
#define AE_ANIM_FORCEINLINE __attribute__((always_inline)) inline
#elif defined(_MSC_VER)
#define AE_ANIM_FORCEINLINE __forceinline
#else
#define AE_ANIM_FORCEINLINE inline
#endif

namespace ae::anim {

inline constexpr float kPi = 3.14159265358979323846f;
inline constexpr float kTwoPi = 6.28318530717958647692f;
inline constexpr float kHalfPi = 1.57079632679489661923f;
inline constexpr float kDeg2Rad = kPi / 180.0f;
inline constexpr float kRad2Deg = 180.0f / kPi;

AE_ANIM_FORCEINLINE float clampf(float x, float lo, float hi) noexcept {
    return (x < lo) ? lo : ((x > hi) ? hi : x);
}
AE_ANIM_FORCEINLINE float clamp01(float x) noexcept { return clampf(x, 0.0f, 1.0f); }
AE_ANIM_FORCEINLINE float lerpf(float a, float b, float t) noexcept { return a + (b - a) * t; }
inline float smootherstep(float x) noexcept {
    float t = clamp01(x);
    return t * t * t * (t * (t * 6.0f - 15.0f) + 10.0f);
}
AE_ANIM_FORCEINLINE bool isFiniteF32(float x) noexcept {
    const uint32_t bits = std::bit_cast<uint32_t>(x);
    return (bits & 0x7F800000u) != 0x7F800000u;
}
inline float detCanonicalZero(float x) noexcept {
    const uint32_t bits = std::bit_cast<uint32_t>(x);
    return ((bits & 0x7FFFFFFFu) == 0u) ? 0.0f : x;
}
AE_ANIM_FORCEINLINE float detAbs(float x) noexcept {
    const uint32_t bits = std::bit_cast<uint32_t>(x) & 0x7FFFFFFFu;
    return std::bit_cast<float>(bits);
}

inline float detFloor(float x) noexcept { return ae::core::det_floor(x); }
AE_ANIM_FORCEINLINE float detSqrt(float x) noexcept {
    // 0-bit identical inline positive-normal fast path matching ae::core::det_sqrt.
    const uint32_t raw = std::bit_cast<uint32_t>(x);
    if ((raw - 0x00800000u) < 0x7F000000u) [[likely]] {
        const uint32_t lut_idx = ((raw >> 15) ^ 0x100u) & 0x1FFu;
        const uint32_t scale_bits = ((raw + 0x3F800000u) >> 1) & 0x7F800000u;
        float y = ae::core::kSqrtSeedLut512[lut_idx] * std::bit_cast<float>(scale_bits);
        y = 0.5f * (y + (x / y));
        y = 0.5f * (y + (x / y));
        return y;
    }
    return ae::core::det_sqrt(x);
}
inline float detSin(float x) noexcept { return ae::core::det_sin(x); }
inline float detCos(float x) noexcept { return ae::core::det_cos(x); }
inline void  detSinCos(float x, float& s, float& c) noexcept { ae::core::det_sincos(x, s, c); }
inline float detAtan2(float y, float x) noexcept { return ae::core::det_atan2(y, x); }
inline float detAcos(float x) noexcept {
    float c = clampf(x, -1.0f, 1.0f);
    return ae::core::det_atan2(ae::core::det_sqrt(std::max(0.0f, 1.0f - c * c)), c);
}
inline float detFmod(float x, float y) noexcept {
    if (y == 0.0f) return 0.0f;
    float ay = (y < 0.0f) ? -y : y;
    float q = (x >= 0.0f) ? ae::core::det_floor(x / ay) : -ae::core::det_floor(-x / ay);
    return x - q * ay;
}

// Pure IEEE-754 bit-exact closed-form exp(x) (ZERO libm calls, 0-bit identical x86_64 == ARM64)
inline float det_exp_f32(float x) noexcept {
    if (!isFiniteF32(x)) {
        const uint32_t bits = std::bit_cast<uint32_t>(x);
        if ((bits & 0x007FFFFFu) != 0u) return std::bit_cast<float>(0x7FC00000u); // NaN
        return (bits & 0x80000000u) ? 0.0f : 3.40282346e38f; // -Inf -> 0, +Inf -> FLT_MAX
    }
    if (x <= -87.0f) return 0.0f;
    if (x >= 88.0f) return 1.65163625e38f;
    constexpr float kInvLn2 = 1.44269504088896340736f;
    constexpr float kLn2Hi  = 0.693145751953125f;
    constexpr float kLn2Lo  = 1.428606765330187045e-6f;
    const float kf = ae::core::det_floor(x * kInvLn2 + 0.5f);
    const int32_t k = static_cast<int32_t>(kf);
    const float r = (x - kf * kLn2Hi) - kf * kLn2Lo;
    float p = 1.0f / 720.0f;
    p = p * r + 1.0f / 120.0f;
    p = p * r + 1.0f / 24.0f;
    p = p * r + 1.0f / 6.0f;
    p = p * r + 0.5f;
    p = p * r + 1.0f;
    p = p * r + 1.0f;
    if (k < -126) return 0.0f;
    if (k > 127) return 3.40282346e38f;
    const uint32_t pow2Bits = static_cast<uint32_t>(k + 127) << 23u;
    return p * std::bit_cast<float>(pow2Bits);
}
inline float detExp(float x) noexcept { return det_exp_f32(x); }

struct Vec3 {
    float x = 0.0f, y = 0.0f, z = 0.0f;
    AE_ANIM_FORCEINLINE Vec3 operator+(const Vec3& o) const { return {x + o.x, y + o.y, z + o.z}; }
    AE_ANIM_FORCEINLINE Vec3 operator-(const Vec3& o) const { return {x - o.x, y - o.y, z - o.z}; }
    AE_ANIM_FORCEINLINE Vec3 operator-() const { return {-x, -y, -z}; }
    AE_ANIM_FORCEINLINE Vec3 operator*(float s) const { return {x * s, y * s, z * s}; }
    AE_ANIM_FORCEINLINE Vec3 operator/(float s) const { return {x / s, y / s, z / s}; }
    AE_ANIM_FORCEINLINE Vec3& operator+=(const Vec3& o) { x += o.x; y += o.y; z += o.z; return *this; }
    AE_ANIM_FORCEINLINE Vec3& operator-=(const Vec3& o) { x -= o.x; y -= o.y; z -= o.z; return *this; }
    AE_ANIM_FORCEINLINE Vec3& operator*=(float s) { x *= s; y *= s; z *= s; return *this; }
};

AE_ANIM_FORCEINLINE float dot(const Vec3& a, const Vec3& b) { return a.x * b.x + a.y * b.y + a.z * b.z; }
AE_ANIM_FORCEINLINE Vec3 cross(const Vec3& a, const Vec3& b) {
    return {a.y * b.z - a.z * b.y, a.z * b.x - a.x * b.z, a.x * b.y - a.y * b.x};
}
AE_ANIM_FORCEINLINE float lengthSq(const Vec3& v) { return dot(v, v); }
AE_ANIM_FORCEINLINE float length(const Vec3& v) { return detSqrt(lengthSq(v)); }
AE_ANIM_FORCEINLINE Vec3 normalize(const Vec3& v) {
    const float l = detSqrt(lengthSq(v));
    if (!(l > 1e-12f)) return Vec3{0.0f, 1.0f, 0.0f};
    const float inv = 1.0f / l;
    return {v.x * inv, v.y * inv, v.z * inv};
}
AE_ANIM_FORCEINLINE Vec3 lerp(const Vec3& a, const Vec3& b, float t) { return a + (b - a) * t; }

struct Quat {
    float x = 0.0f, y = 0.0f, z = 0.0f, w = 1.0f;
    AE_ANIM_FORCEINLINE static Quat identity() { return {0.0f, 0.0f, 0.0f, 1.0f}; }
    AE_ANIM_FORCEINLINE static Quat normalize(const Quat& q) {
        const float l = detSqrt(q.x * q.x + q.y * q.y + q.z * q.z + q.w * q.w);
        if (!(l > 1e-12f)) return identity();
        const float inv = 1.0f / l;
        return {q.x * inv, q.y * inv, q.z * inv, q.w * inv};
    }
    static Quat fromAxisAngle(const Vec3& axis, float rad) {
        Vec3 a = ae::anim::normalize(axis);
        float h = 0.5f * rad;
        float s = 0.0f, c = 1.0f;
        detSinCos(h, s, c);
        return {a.x * s, a.y * s, a.z * s, c};
    }
    static Quat fromEulerDeg(float rx, float ry, float rz) {
        return normalize(
            fromAxisAngle({0, 1, 0}, ry * kDeg2Rad) *
            fromAxisAngle({1, 0, 0}, rx * kDeg2Rad) *
            fromAxisAngle({0, 0, 1}, rz * kDeg2Rad));
    }
    static Quat fromRotVec(const Vec3& rv) {
        float ang = length(rv);
        if (ang < 1e-7f) return identity();
        return fromAxisAngle(rv / ang, ang);
    }
    static Quat fromToRotation(const Vec3& from, const Vec3& to) {
        Vec3 a = ae::anim::normalize(from), b = ae::anim::normalize(to);
        float d = std::clamp(dot(a, b), -1.0f, 1.0f);
        if (d < -0.999999f) {
            Vec3 orth = (detAbs(a.x) < 0.8f) ? Vec3{1, 0, 0} : Vec3{0, 0, 1};
            return fromAxisAngle(ae::anim::normalize(cross(a, orth)), kPi);
        }
        Vec3 c = cross(a, b);
        if (lengthSq(c) < 1e-14f && d > 0.0f) return identity();
        return normalize({c.x, c.y, c.z, 1.0f + d});
    }
    AE_ANIM_FORCEINLINE Quat operator-() const { return {-x, -y, -z, -w}; }
    AE_ANIM_FORCEINLINE Quat operator+(const Quat& o) const { return {x + o.x, y + o.y, z + o.z, w + o.w}; }
    AE_ANIM_FORCEINLINE Quat operator*(float s) const { return {x * s, y * s, z * s, w * s}; }
    AE_ANIM_FORCEINLINE Quat operator*(const Quat& o) const {
        return {
            w * o.x + x * o.w + y * o.z - z * o.y,
            w * o.y - x * o.z + y * o.w + z * o.x,
            w * o.z + x * o.y - y * o.x + z * o.w,
            w * o.w - x * o.x - y * o.y - z * o.z
        };
    }
    AE_ANIM_FORCEINLINE Quat conjugate() const { return {-x, -y, -z, w}; }
    AE_ANIM_FORCEINLINE Vec3 rotate(const Vec3& v) const {
        Vec3 u{x, y, z};
        Vec3 t = cross(u, v) * 2.0f;
        return v + t * w + cross(u, t);
    }
};

AE_ANIM_FORCEINLINE float dot(const Quat& a, const Quat& b) {
    return a.x * b.x + a.y * b.y + a.z * b.z + a.w * b.w;
}

AE_ANIM_FORCEINLINE Quat nlerp(const Quat& a, const Quat& b, float t) {
    Quat bb = (dot(a, b) < 0.0f) ? -b : b;
    return Quat::normalize({
        a.x + (bb.x - a.x) * t,
        a.y + (bb.y - a.y) * t,
        a.z + (bb.z - a.z) * t,
        a.w + (bb.w - a.w) * t
    });
}

struct BoneTRS {
    Vec3 t{0, 0, 0};
    Quat r = Quat::identity();
    float s = 1.0f;
    static BoneTRS blend(const BoneTRS& a, const BoneTRS& b, float k) {
        return {lerp(a.t, b.t, k), nlerp(a.r, b.r, k), lerpf(a.s, b.s, k)};
    }
};

struct alignas(16) DualQuat {
    Quat real = Quat::identity();
    Quat dual{0, 0, 0, 0};
    static DualQuat fromRotTrans(const Quat& rIn, const Vec3& t) {
        Quat r = Quat::normalize(rIn);
        Quat tq{t.x, t.y, t.z, 0.0f};
        return {r, (tq * r) * 0.5f};
    }
    AE_ANIM_FORCEINLINE static DualQuat fromUnitRotTrans(const Quat& r, const Vec3& t) noexcept {
        return {r, {
            0.5f * ( t.x * r.w + t.y * r.z - t.z * r.y),
            0.5f * (-t.x * r.z + t.y * r.w + t.z * r.x),
            0.5f * ( t.x * r.y - t.y * r.x + t.z * r.w),
            0.5f * (-t.x * r.x - t.y * r.y - t.z * r.z)
        }};
    }
    void normalizeInPlace() {
        float l = detSqrt(dot(real, real));
        if (l < 1e-12f) {
            real = Quat::identity();
            dual = {0, 0, 0, 0};
            return;
        }
        float inv = 1.0f / l;
        real = real * inv;
        dual = dual * inv;
        float d = dot(real, dual);
        dual = {dual.x - real.x * d, dual.y - real.y * d, dual.z - real.z * d, dual.w - real.w * d};
    }
    Vec3 transformPoint(const Vec3& p) const {
        Vec3 r = real.rotate(p);
        Quat tq = (dual * 2.0f) * real.conjugate();
        return r + Vec3{tq.x, tq.y, tq.z};
    }
    Vec3 transformDir(const Vec3& d) const {
        return real.rotate(d);
    }
};
static_assert(sizeof(DualQuat) == 32, "DualQuat must be exactly 32 bytes (33.3% bandwidth savings vs 48B Mat34)");

struct Mat34 {
    float m[3][4] = {{1,0,0,0},{0,1,0,0},{0,0,1,0}};
    static Mat34 fromRotTrans(const Quat& q, const Vec3& t) {
        return fromRotTransScale(q, t, 1.0f);
    }
    static Mat34 fromRotTransScale(const Quat& q, const Vec3& t, float s) {
        float xx = q.x*q.x, yy = q.y*q.y, zz = q.z*q.z;
        float xy = q.x*q.y, xz = q.x*q.z, yz = q.y*q.z;
        float wx = q.w*q.x, wy = q.w*q.y, wz = q.w*q.z;
        Mat34 r;
        r.m[0][0] = s * (1 - 2*(yy + zz)); r.m[0][1] = s * (2*(xy - wz));     r.m[0][2] = s * (2*(xz + wy));     r.m[0][3] = t.x;
        r.m[1][0] = s * (2*(xy + wz));     r.m[1][1] = s * (1 - 2*(xx + zz)); r.m[1][2] = s * (2*(yz - wx));     r.m[1][3] = t.y;
        r.m[2][0] = s * (2*(xz - wy));     r.m[2][1] = s * (2*(yz + wx));     r.m[2][2] = s * (1 - 2*(xx + yy)); r.m[2][3] = t.z;
        return r;
    }
    Vec3 transformPoint(const Vec3& p) const {
        return {
            m[0][0]*p.x + m[0][1]*p.y + m[0][2]*p.z + m[0][3],
            m[1][0]*p.x + m[1][1]*p.y + m[1][2]*p.z + m[1][3],
            m[2][0]*p.x + m[2][1]*p.y + m[2][2]*p.z + m[2][3]
        };
    }
    Vec3 transformDir(const Vec3& d) const {
        return {
            m[0][0]*d.x + m[0][1]*d.y + m[0][2]*d.z,
            m[1][0]*d.x + m[1][1]*d.y + m[1][2]*d.z,
            m[2][0]*d.x + m[2][1]*d.y + m[2][2]*d.z
        };
    }
};

inline uint64_t fnv1aHashBytes(uint64_t h, const void* data, size_t n) {
    const auto* p = static_cast<const uint8_t*>(data);
    for (size_t i = 0; i < n; ++i) {
        h ^= p[i];
        h *= 1099511628211ull;
    }
    return h;
}

inline bool isFiniteVec3(const Vec3& v) noexcept {
    return isFiniteF32(v.x) && isFiniteF32(v.y) && isFiniteF32(v.z);
}

inline bool isFiniteQuat(const Quat& q) noexcept {
    return isFiniteF32(q.x) && isFiniteF32(q.y) && isFiniteF32(q.z) && isFiniteF32(q.w);
}

// Tangent-space logarithm of unit quaternion (shortest-path rotation vector in radians, ||r|| <= pi)
inline Vec3 quatLog(const Quat& qIn) noexcept {
    Quat q = Quat::normalize(qIn);
    if (q.w < 0.0f) q = -q;
    const float vLen = detSqrt(q.x * q.x + q.y * q.y + q.z * q.z);
    if (vLen < 1e-7f) {
        return {2.0f * q.x, 2.0f * q.y, 2.0f * q.z};
    }
    const float ang = 2.0f * detAtan2(vLen, q.w);
    const float scale = ang / vLen;
    return {q.x * scale, q.y * scale, q.z * scale};
}

// Exponential map from tangent-space rotation vector (radians) to unit quaternion (zero gimbal lock)
inline Quat quatExp(const Vec3& rv) noexcept {
    const float ang = length(rv);
    if (!isFiniteF32(ang) || ang < 1e-7f) {
        return Quat::normalize({0.5f * rv.x, 0.5f * rv.y, 0.5f * rv.z, 1.0f});
    }
    float s = 0.0f, c = 1.0f;
    detSinCos(0.5f * ang, s, c);
    const float scale = s / ang;
    return Quat::normalize({rv.x * scale, rv.y * scale, rv.z * scale, c});
}

inline Vec3 clampVecLen(const Vec3& v, float maxLen) noexcept {
    const float l2 = lengthSq(v);
    if (!isFiniteF32(l2) || l2 <= maxLen * maxLen) return v;
    const float l = detSqrt(l2);
    return (l > 1e-12f) ? (v * (maxLen / l)) : Vec3{0.0f, 0.0f, 0.0f};
}

// Streaming FIPS 180-4 SHA-256 (zero heap allocations, exact 0-bit cross-ISA)
struct DetSha256 {
    uint32_t state[8] = {
        0x6a09e667u, 0xbb67ae85u, 0x3c6ef372u, 0xa54ff53au,
        0x510e527fu, 0x9b05688cu, 0x1f83d9abu, 0x5be0cd19u
    };
    uint8_t  buf[64]{};
    uint32_t bufLen = 0u;
    uint64_t totalBytes = 0u;

    static constexpr uint32_t rotr(uint32_t x, uint32_t n) noexcept {
        return (x >> n) | (x << (32u - n));
    }

    void transform(const uint8_t block[64]) noexcept {
        static constexpr uint32_t kK[64] = {
            0x428a2f98u,0x71374491u,0xb5c0fbcfu,0xe9b5dba5u,0x3956c25bu,0x59f111f1u,0x923f82a4u,0xab1c5ed5u,
            0xd807aa98u,0x12835b01u,0x243185beu,0x550c7dc3u,0x72be5d74u,0x80deb1feu,0x9bdc06a7u,0xc19bf174u,
            0xe49b69c1u,0xefbe4786u,0x0fc19dc6u,0x240ca1ccu,0x2de92c6fu,0x4a7484aau,0x5cb0a9dcu,0x76f988dau,
            0x983e5152u,0xa831c66du,0xb00327c8u,0xbf597fc7u,0xc6e00bf3u,0xd5a79147u,0x06ca6351u,0x14292967u,
            0x27b70a85u,0x2e1b2138u,0x4d2c6dfcu,0x53380d13u,0x650a7354u,0x766a0abbu,0x81c2c92eu,0x92722c85u,
            0xa2bfe8a1u,0xa81a664bu,0xc24b8b70u,0xc76c51a3u,0xd192e819u,0xd6990624u,0xf40e3585u,0x106aa070u,
            0x19a4c116u,0x1e376c08u,0x2748774cu,0x34b0bcb5u,0x391c0cb3u,0x4ed8aa4au,0x5b9cca4fu,0x682e6ff3u,
            0x748f82eeu,0x78a5636fu,0x84c87814u,0x8cc70208u,0x90befffau,0xa4506cebu,0xbef9a3f7u,0xc67178f2u
        };
        uint32_t w[64];
        for (int i = 0; i < 16; ++i) {
            const int o = i * 4;
            w[i] = (uint32_t(block[o]) << 24u) | (uint32_t(block[o + 1]) << 16u) |
                   (uint32_t(block[o + 2]) << 8u) | uint32_t(block[o + 3]);
        }
        for (int i = 16; i < 64; ++i) {
            const uint32_t s0 = rotr(w[i - 15], 7u) ^ rotr(w[i - 15], 18u) ^ (w[i - 15] >> 3u);
            const uint32_t s1 = rotr(w[i - 2], 17u) ^ rotr(w[i - 2], 19u) ^ (w[i - 2] >> 10u);
            w[i] = w[i - 16] + s0 + w[i - 7] + s1;
        }
        uint32_t a = state[0], b = state[1], c = state[2], d = state[3];
        uint32_t e = state[4], f = state[5], g = state[6], h = state[7];
        for (int i = 0; i < 64; ++i) {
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

    void update(const void* data, size_t len) noexcept {
        const auto* p = static_cast<const uint8_t*>(data);
        totalBytes += static_cast<uint64_t>(len);
        uint32_t bl = bufLen & 63u;
        size_t i = 0;
        if (bl > 0u) {
            while (i < len && bl < 64u) buf[bl++] = p[i++];
            if (bl == 64u) { transform(buf); bl = 0u; }
        }
        while (i + 64u <= len) {
            transform(p + i);
            i += 64u;
        }
        while (i < len && bl < 64u) buf[bl++] = p[i++];
        bufLen = bl;
    }

    void updateCanonicalF32(float v) noexcept {
        const uint32_t bits = std::bit_cast<uint32_t>(detCanonicalZero(v));
        uint8_t le[4] = {
            static_cast<uint8_t>(bits & 0xFFu),
            static_cast<uint8_t>((bits >> 8u) & 0xFFu),
            static_cast<uint8_t>((bits >> 16u) & 0xFFu),
            static_cast<uint8_t>((bits >> 24u) & 0xFFu)
        };
        update(le, 4u);
    }

    void finalizeHex(char outHex[65]) noexcept {
        const uint64_t totalBits = totalBytes * 8ull;
        uint32_t bl = bufLen & 63u;
        buf[bl++] = 0x80u;
        if (bl > 56u) {
            while (bl < 64u) buf[bl++] = 0u;
            transform(buf);
            bl = 0u;
        }
        while (bl < 56u) buf[bl++] = 0u;
        for (int i = 7; i >= 0; --i) {
            buf[bl++] = static_cast<uint8_t>((totalBits >> (i * 8)) & 0xFFu);
        }
        bufLen = bl;
        transform(buf);
        static constexpr char kHex[] = "0123456789abcdef";
        for (int i = 0; i < 8; ++i) {
            for (int n = 7; n >= 0; --n) {
                outHex[i * 8 + (7 - n)] = kHex[(state[i] >> (n * 4)) & 0xFu];
            }
        }
        outHex[64] = '\0';
    }
};

} // namespace ae::anim
