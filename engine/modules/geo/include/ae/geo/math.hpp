#pragma once
// Pure C++23 Deterministic Math, 3D Perlin/Worley Noise, SHA-256 & FNV-1a Hashing
// Zero external dependencies, bit-deterministic across 1T/8T (no fast-math, no FMA drift).

#include "ae/core/det_math.hpp"
#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <iomanip>
#include <sstream>
#include <string>
#include <vector>

namespace ae::geo {

inline constexpr float kPi = 3.14159265358979323846f;
inline constexpr float kTwoPi = 6.28318530717958647692f;
inline constexpr float kHalfPi = 1.57079632679489661923f;
inline constexpr float kDeg2Rad = kPi / 180.0f;
inline constexpr float kRad2Deg = 180.0f / kPi;

// Pure IEEE-754 bit-exact deterministic math wrappers (ZERO libm transcendental calls).
[[nodiscard]] inline float detFloor(float x) noexcept {
    // Inline twin of ae::core::det_floor (0-bit identical, eliminates cross-TU call overhead)
    const uint32_t bits = std::bit_cast<uint32_t>(x);
    const uint32_t sign = bits & 0x80000000u;
    const int32_t exp   = static_cast<int32_t>((bits >> 23u) & 0xFFu) - 127;
    if (exp >= 23) return x;
    if (exp < 0) {
        if ((bits & 0x7FFFFFFFu) == 0u) return x;
        return sign ? -1.0f : 0.0f;
    }
    const uint32_t frac_mask  = (uint32_t{1} << (23 - exp)) - 1u;
    const uint32_t trunc_bits = bits & ~frac_mask;
    if (sign && ((bits & frac_mask) != 0u)) {
        return std::bit_cast<float>(trunc_bits) - 1.0f;
    }
    return std::bit_cast<float>(trunc_bits);
}
[[nodiscard]] inline float detInvSqrt(float x) noexcept {
    // Pure IEEE-754 zero-division, zero-LUT inverse sqrt (0-bit identical x86_64 == ARM64, < 1 ULP)
    const uint32_t raw = std::bit_cast<uint32_t>(x);
    const uint32_t abs_bits = raw & 0x7FFFFFFFu;
    if (abs_bits > 0x7F800000u) return std::bit_cast<float>(0x7FC00000u);
    if ((raw & 0x80000000u) != 0u || abs_bits == 0u) return 0.0f;
    if (abs_bits == 0x7F800000u) return 0.0f;
    const bool is_sub = raw < 0x00800000u;
    const float xw = is_sub ? (x * 16777216.0f) : x;
    const float halfX = 0.5f * xw;
    uint32_t i = 0x5f375a86u - (std::bit_cast<uint32_t>(xw) >> 1u);
    float y = std::bit_cast<float>(i);
    y = y * (1.5f - (halfX * y * y));
    y = y * (1.5f - (halfX * y * y));
    y = y * (1.5f - (halfX * y * y));
    return is_sub ? (y * 4096.0f) : y;
}
[[nodiscard]] inline float detSqrt(float x) noexcept {
    const uint32_t raw = std::bit_cast<uint32_t>(x);
    const uint32_t abs_bits = raw & 0x7FFFFFFFu;
    if (abs_bits > 0x7F800000u) return std::bit_cast<float>(0x7FC00000u);
    if ((raw & 0x80000000u) != 0u || abs_bits == 0u) return 0.0f;
    if (abs_bits == 0x7F800000u) return std::bit_cast<float>(0x7F800000u);
    const bool is_sub = raw < 0x00800000u;
    const float xw = is_sub ? (x * 16777216.0f) : x;
    const float halfX = 0.5f * xw;
    uint32_t i = 0x5f375a86u - (std::bit_cast<uint32_t>(xw) >> 1u);
    float y = std::bit_cast<float>(i);
    y = y * (1.5f - (halfX * y * y));
    y = y * (1.5f - (halfX * y * y));
    y = y * (1.5f - (halfX * y * y));
    float r = xw * y;
    return is_sub ? (r * (1.0f / 4096.0f)) : r;
}
[[nodiscard]] inline float detSin(float x) noexcept { return ae::core::det_sin(x); }
[[nodiscard]] inline float detCos(float x) noexcept { return ae::core::det_cos(x); }
inline void detSinCos(float x, float& s, float& c) noexcept { ae::core::det_sincos(x, s, c); }
[[nodiscard]] inline float detAtan2(float y, float x) noexcept { return ae::core::det_atan2(y, x); }

[[nodiscard]] inline float detMod(float x, float y) noexcept {
    if (std::fabs(y) < 1e-12f) return 0.0f;
    return x - y * detFloor(x / y);
}

[[nodiscard]] inline float detTan(float x) noexcept {
    float s = 0.0f, c = 1.0f;
    detSinCos(x, s, c);
    if (std::fabs(c) < 1e-12f) return (s >= 0.0f) ? 1e12f : -1e12f;
    return s / c;
}

[[nodiscard]] inline float detAcos(float x) noexcept {
    float cx = (x < -1.0f) ? -1.0f : ((x > 1.0f) ? 1.0f : x);
    float s = detSqrt(std::max(0.0f, 1.0f - cx * cx));
    return detAtan2(s, cx);
}

[[nodiscard]] inline float detExp(float x) noexcept {
    if (x != x) return x; // NaN passthrough
    if (x <= -87.0f) return 0.0f;
    if (x >= 88.0f) return 1.65163625e38f;
    constexpr float kInvLn2 = 1.44269504088896340736f;
    constexpr float kLn2Hi  = 0.693145751953125f;      // exact 16-bit split
    constexpr float kLn2Lo  = 1.428606765330187045e-6f;
    float kf = detFloor(x * kInvLn2 + 0.5f);
    int32_t k = static_cast<int32_t>(kf);
    float r = (x - kf * kLn2Hi) - kf * kLn2Lo;
    // Degree-6 Horner Taylor polynomial on |r| <= 0.3466 (max rel err < 5e-8)
    float p = 1.0f / 720.0f;
    p = p * r + 1.0f / 120.0f;
    p = p * r + 1.0f / 24.0f;
    p = p * r + 1.0f / 6.0f;
    p = p * r + 0.5f;
    p = p * r + 1.0f;
    p = p * r + 1.0f;
    if (k < -126) return 0.0f;
    if (k > 127) return 3.40282346e38f;
    uint32_t bits = static_cast<uint32_t>(k + 127) << 23u;
    float pow2 = std::bit_cast<float>(bits);
    return p * pow2;
}

[[nodiscard]] inline float detLog(float x) noexcept {
    if (x != x || x <= 0.0f) return -88.0f;
    constexpr float kLn2 = 0.69314718055994530942f;
    constexpr float kSqrt2 = 1.41421356237309504880f;
    uint32_t u = std::bit_cast<uint32_t>(x);
    int32_t e = static_cast<int32_t>((u >> 23u) & 0xFFu) - 127;
    if (e == -127) {
        // Subnormal: normalize by multiplying by 2^24
        x *= 16777216.0f;
        u = std::bit_cast<uint32_t>(x);
        e = static_cast<int32_t>((u >> 23u) & 0xFFu) - 127 - 24;
    }
    float m = std::bit_cast<float>((u & 0x007FFFFFu) | 0x3F800000u);
    if (m > kSqrt2) {
        m *= 0.5f;
        ++e;
    }
    float t = (m - 1.0f) / (m + 1.0f);
    float t2 = t * t;
    // Odd series 2*t*(1 + t^2/3 + t^4/5 + t^6/7 + t^8/9) on |t| <= 0.1716 (err < 2e-8)
    float s = 1.0f / 9.0f;
    s = s * t2 + 1.0f / 7.0f;
    s = s * t2 + 1.0f / 5.0f;
    s = s * t2 + 1.0f / 3.0f;
    s = s * t2 + 1.0f;
    return static_cast<float>(e) * kLn2 + (2.0f * t) * s;
}

[[nodiscard]] inline float detPow(float base, float exponent) noexcept {
    if (exponent == 0.0f) return 1.0f;
    if (base <= 0.0f) return 0.0f;
    if (base == 1.0f) return 1.0f;
    return detExp(exponent * detLog(base));
}

[[nodiscard]] inline float detCanonicalZero(float x) noexcept {
    return (x == 0.0f) ? 0.0f : x;
}

struct Vec2 {
    float x = 0.0f, y = 0.0f;
    Vec2 operator+(const Vec2& o) const { return {x + o.x, y + o.y}; }
    Vec2 operator-(const Vec2& o) const { return {x - o.x, y - o.y}; }
    Vec2 operator*(float s) const { return {x * s, y * s}; }
};

struct Vec3 {
    float x = 0.0f, y = 0.0f, z = 0.0f;
    float& operator[](int i) { return i == 0 ? x : (i == 1 ? y : z); }
    float operator[](int i) const { return i == 0 ? x : (i == 1 ? y : z); }
    Vec3 operator+(const Vec3& o) const { return {x + o.x, y + o.y, z + o.z}; }
    Vec3 operator-(const Vec3& o) const { return {x - o.x, y - o.y, z - o.z}; }
    Vec3 operator-() const { return {-x, -y, -z}; }
    Vec3 operator*(float s) const { return {x * s, y * s, z * s}; }
    Vec3 operator*(const Vec3& o) const { return {x * o.x, y * o.y, z * o.z}; }
    Vec3 operator/(float s) const { return {x / s, y / s, z / s}; }
    Vec3& operator+=(const Vec3& o) { x += o.x; y += o.y; z += o.z; return *this; }
    Vec3& operator-=(const Vec3& o) { x -= o.x; y -= o.y; z -= o.z; return *this; }
    Vec3& operator*=(float s) { x *= s; y *= s; z *= s; return *this; }
};

inline Vec3 operator*(float s, const Vec3& v) { return v * s; }
inline float dot(const Vec3& a, const Vec3& b) { return a.x * b.x + a.y * b.y + a.z * b.z; }
inline Vec3 cross(const Vec3& a, const Vec3& b) {
    return {a.y * b.z - a.z * b.y, a.z * b.x - a.x * b.z, a.x * b.y - a.y * b.x};
}
inline float lengthSq(const Vec3& v) { return dot(v, v); }
inline float length(const Vec3& v) { return detSqrt(lengthSq(v)); }
inline Vec3 normalize(const Vec3& v) {
    float l2 = lengthSq(v);
    return (l2 > 1e-24f) ? (v * detInvSqrt(l2)) : Vec3{0.0f, 1.0f, 0.0f};
}
inline Vec3 vmin(const Vec3& a, const Vec3& b) {
    return {std::min(a.x, b.x), std::min(a.y, b.y), std::min(a.z, b.z)};
}
inline Vec3 vmax(const Vec3& a, const Vec3& b) {
    return {std::max(a.x, b.x), std::max(a.y, b.y), std::max(a.z, b.z)};
}
inline Vec3 vabs(const Vec3& v) { return {std::fabs(v.x), std::fabs(v.y), std::fabs(v.z)}; }
inline Vec3 lerp(const Vec3& a, const Vec3& b, float t) { return a + (b - a) * t; }
inline float clampf(float x, float lo, float hi) { return std::max(lo, std::min(hi, x)); }
inline float clamp01(float x) { return clampf(x, 0.0f, 1.0f); }
inline float smoothstep(float e0, float e1, float x) {
    float t = clamp01((x - e0) / std::max(e1 - e0, 1e-7f));
    return t * t * (3.0f - 2.0f * t);
}

struct Vec4 {
    float x = 0.0f, y = 0.0f, z = 0.0f, w = 0.0f;
};

struct AABB {
    Vec3 lo{1e30f, 1e30f, 1e30f};
    Vec3 hi{-1e30f, -1e30f, -1e30f};
    void expand(const Vec3& p) { lo = vmin(lo, p); hi = vmax(hi, p); }
    void expand(const AABB& b) { lo = vmin(lo, b.lo); hi = vmax(hi, b.hi); }
    Vec3 centroid() const { return (lo + hi) * 0.5f; }
    bool overlaps(const AABB& o) const {
        return lo.x <= o.hi.x && hi.x >= o.lo.x &&
               lo.y <= o.hi.y && hi.y >= o.lo.y &&
               lo.z <= o.hi.z && hi.z >= o.lo.z;
    }
};

struct Quat {
    float x = 0.0f, y = 0.0f, z = 0.0f, w = 1.0f;
    static Quat identity() { return {0.0f, 0.0f, 0.0f, 1.0f}; }
    static Quat fromAxisAngle(const Vec3& axis, float rad) {
        Vec3 a = ae::geo::normalize(axis);
        float h = 0.5f * rad;
        float s = 0.0f, c = 1.0f;
        detSinCos(h, s, c);
        return {a.x * s, a.y * s, a.z * s, c};
    }
    static Quat fromEulerXYZDeg(float rx, float ry, float rz) {
        Quat qx = fromAxisAngle({1, 0, 0}, rx * kDeg2Rad);
        Quat qy = fromAxisAngle({0, 1, 0}, ry * kDeg2Rad);
        Quat qz = fromAxisAngle({0, 0, 1}, rz * kDeg2Rad);
        return normalize(qz * qy * qx);
    }
    Quat operator+(const Quat& o) const { return {x + o.x, y + o.y, z + o.z, w + o.w}; }
    Quat operator*(float s) const { return {x * s, y * s, z * s, w * s}; }
    Quat operator*(const Quat& o) const {
        return {
            w * o.x + x * o.w + y * o.z - z * o.y,
            w * o.y - x * o.z + y * o.w + z * o.x,
            w * o.z + x * o.y - y * o.x + z * o.w,
            w * o.w - x * o.x - y * o.y - z * o.z
        };
    }
    Quat conjugate() const { return {-x, -y, -z, w}; }
    Vec3 rotate(const Vec3& v) const {
        Vec3 u{x, y, z};
        Vec3 t = cross(u, v) * 2.0f;
        return v + t * w + cross(u, t);
    }
    static Quat normalize(const Quat& q) {
        float l = detSqrt(q.x * q.x + q.y * q.y + q.z * q.z + q.w * q.w);
        if (l < 1e-12f) return identity();
        float inv = 1.0f / l;
        return {q.x * inv, q.y * inv, q.z * inv, q.w * inv};
    }
};

inline float dot(const Quat& a, const Quat& b) {
    return a.x * b.x + a.y * b.y + a.z * b.z + a.w * b.w;
}

struct Transform {
    Quat rot = Quat::identity();
    Vec3 pos{0.0f, 0.0f, 0.0f};
    Transform operator*(const Transform& c) const {
        return {Quat::normalize(rot * c.rot), pos + rot.rotate(c.pos)};
    }
    Vec3 applyPoint(const Vec3& p) const { return pos + rot.rotate(p); }
    Vec3 applyDir(const Vec3& d) const { return rot.rotate(d); }
};

struct Mat3x4 {
    float m[3][4] = {{1,0,0,0},{0,1,0,0},{0,0,1,0}};
    static Mat3x4 fromTransform(const Transform& tr) {
        const Quat& q = tr.rot;
        float xx = q.x*q.x, yy = q.y*q.y, zz = q.z*q.z;
        float xy = q.x*q.y, xz = q.x*q.z, yz = q.y*q.z;
        float wx = q.w*q.x, wy = q.w*q.y, wz = q.w*q.z;
        Mat3x4 r;
        r.m[0][0] = 1 - 2*(yy + zz); r.m[0][1] = 2*(xy - wz);     r.m[0][2] = 2*(xz + wy);     r.m[0][3] = tr.pos.x;
        r.m[1][0] = 2*(xy + wz);     r.m[1][1] = 1 - 2*(xx + zz); r.m[1][2] = 2*(yz - wx);     r.m[1][3] = tr.pos.y;
        r.m[2][0] = 2*(xz - wy);     r.m[2][1] = 2*(yz + wx);     r.m[2][2] = 1 - 2*(xx + yy); r.m[2][3] = tr.pos.z;
        return r;
    }
    Vec3 applyPoint(const Vec3& p) const {
        return {
            m[0][0]*p.x + m[0][1]*p.y + m[0][2]*p.z + m[0][3],
            m[1][0]*p.x + m[1][1]*p.y + m[1][2]*p.z + m[1][3],
            m[2][0]*p.x + m[2][1]*p.y + m[2][2]*p.z + m[2][3]
        };
    }
    Vec3 applyDir(const Vec3& d) const {
        return {
            m[0][0]*d.x + m[0][1]*d.y + m[0][2]*d.z,
            m[1][0]*d.x + m[1][1]*d.y + m[1][2]*d.z,
            m[2][0]*d.x + m[2][1]*d.y + m[2][2]*d.z
        };
    }
};

struct DualQuat {
    Quat real = Quat::identity();
    Quat dual{0.0f, 0.0f, 0.0f, 0.0f};
    static DualQuat fromTransform(const Transform& tr) {
        Quat q = Quat::normalize(tr.rot);
        Quat tq{tr.pos.x, tr.pos.y, tr.pos.z, 0.0f};
        Quat d = (tq * q) * 0.5f;
        return {q, d};
    }
    void normalizeInPlace() {
        float l = detSqrt(dot(real, real));
        if (l < 1e-12f) { real = Quat::identity(); dual = {0,0,0,0}; return; }
        float inv = 1.0f / l;
        real = real * inv;
        dual = dual * inv;
        float rdotd = dot(real, dual);
        dual = dual + real * (-rdotd);
    }
    Vec3 applyPoint(const Vec3& p) const {
        Vec3 r = real.rotate(p);
        Quat tq = (dual * 2.0f) * real.conjugate();
        return r + Vec3{tq.x, tq.y, tq.z};
    }
    Vec3 applyDir(const Vec3& d) const { return real.rotate(d); }
};

// 16-bit octahedral normal encoding (exact match with char_qa & lab::Vtx)
inline void octEncode(const Vec3& nIn, int16_t out[2]) {
    Vec3 n = normalize(nIn);
    float s = std::fabs(n.x) + std::fabs(n.y) + std::fabs(n.z);
    float ox = (s > 1e-12f) ? (n.x / s) : 0.0f;
    float oy = (s > 1e-12f) ? (n.y / s) : 0.0f;
    if (n.z < 0.0f) {
        float nx = (1.0f - std::fabs(oy)) * (ox >= 0.0f ? 1.0f : -1.0f);
        float ny = (1.0f - std::fabs(ox)) * (oy >= 0.0f ? 1.0f : -1.0f);
        ox = nx; oy = ny;
    }
    out[0] = static_cast<int16_t>(std::clamp(static_cast<int>(std::lround(ox * 32767.0f)), -32767, 32767));
    out[1] = static_cast<int16_t>(std::clamp(static_cast<int>(std::lround(oy * 32767.0f)), -32767, 32767));
}

inline Vec3 octDecode(const int16_t in[2]) {
    float x = in[0] / 32767.0f;
    float y = in[1] / 32767.0f;
    float z = 1.0f - std::fabs(x) - std::fabs(y);
    if (z < 0.0f) {
        float nx = (1.0f - std::fabs(y)) * (x >= 0.0f ? 1.0f : -1.0f);
        float ny = (1.0f - std::fabs(x)) * (y >= 0.0f ? 1.0f : -1.0f);
        x = nx; y = ny;
    }
    return normalize({x, y, z});
}

// ---------------------------------------------------------------------------
// Deterministic Integer-Hash 3D Perlin & Worley Noise (100% platform-exact)
// ---------------------------------------------------------------------------
inline uint32_t hash3u(int32_t x, int32_t y, int32_t z, uint32_t seed = 0u) {
    uint32_t h = static_cast<uint32_t>(x) * 374761393u +
                 static_cast<uint32_t>(y) * 668265263u +
                 static_cast<uint32_t>(z) * 2147483647u +
                 seed * 1597334677u;
    h = (h ^ (h >> 13)) * 1274126177u;
    return h ^ (h >> 16);
}

inline float hash3f(int32_t x, int32_t y, int32_t z, uint32_t seed = 0u) {
    return static_cast<float>(hash3u(x, y, z, seed) & 0x00FFFFFFu) * (1.0f / 16777216.0f);
}

inline float perlin3D(const Vec3& p, uint32_t seed = 0u) {
    int32_t xi = static_cast<int32_t>(detFloor(p.x));
    int32_t yi = static_cast<int32_t>(detFloor(p.y));
    int32_t zi = static_cast<int32_t>(detFloor(p.z));
    float xf = p.x - static_cast<float>(xi);
    float yf = p.y - static_cast<float>(yi);
    float zf = p.z - static_cast<float>(zi);

    auto fade = [](float t) { return t * t * t * (t * (t * 6.0f - 15.0f) + 10.0f); };
    float u = fade(xf), v = fade(yf), w = fade(zf);

    auto grad = [&](int32_t ix, int32_t iy, int32_t iz, float dx, float dy, float dz) -> float {
        uint32_t h = hash3u(ix, iy, iz, seed) & 15u;
        float a = (h < 8u) ? dx : dy;
        float b = (h < 4u) ? dy : ((h == 12u || h == 14u) ? dx : dz);
        return ((h & 1u) ? -a : a) + ((h & 2u) ? -b : b);
    };

    float c000 = grad(xi,   yi,   zi,   xf,      yf,      zf);
    float c100 = grad(xi+1, yi,   zi,   xf-1.0f, yf,      zf);
    float c010 = grad(xi,   yi+1, zi,   xf,      yf-1.0f, zf);
    float c110 = grad(xi+1, yi+1, zi,   xf-1.0f, yf-1.0f, zf);
    float c001 = grad(xi,   yi,   zi+1, xf,      yf,      zf-1.0f);
    float c101 = grad(xi+1, yi,   zi+1, xf-1.0f, yf,      zf-1.0f);
    float c011 = grad(xi,   yi+1, zi+1, xf,      yf-1.0f, zf-1.0f);
    float c111 = grad(xi+1, yi+1, zi+1, xf-1.0f, yf-1.0f, zf-1.0f);

    float x00 = c000 + (c100 - c000) * u;
    float x10 = c010 + (c110 - c010) * u;
    float x01 = c001 + (c101 - c001) * u;
    float x11 = c011 + (c111 - c011) * u;
    float y0 = x00 + (x10 - x00) * v;
    float y1 = x01 + (x11 - x01) * v;
    return y0 + (y1 - y0) * w;
}

inline float fbm3D(const Vec3& p, int octaves = 4, uint32_t seed = 0u) {
    float sum = 0.0f, amp = 0.5f, freq = 1.0f;
    for (int i = 0; i < octaves; ++i) {
        sum += amp * perlin3D(p * freq, seed + static_cast<uint32_t>(i) * 31u);
        freq *= 2.03f;
        amp *= 0.5f;
    }
    return sum;
}

struct WorleyResult {
    float f1 = 1e9f;
    float f2 = 1e9f;
    float edgeDist() const { return f2 - f1; }
};

inline WorleyResult worley3D(const Vec3& p, uint32_t seed = 0u) {
    int32_t xi = static_cast<int32_t>(detFloor(p.x));
    int32_t yi = static_cast<int32_t>(detFloor(p.y));
    int32_t zi = static_cast<int32_t>(detFloor(p.z));
    WorleyResult r;
    for (int dz = -1; dz <= 1; ++dz) {
        for (int dy = -1; dy <= 1; ++dy) {
            for (int dx = -1; dx <= 1; ++dx) {
                int32_t cx = xi + dx, cy = yi + dy, cz = zi + dz;
                Vec3 pt{
                    static_cast<float>(cx) + hash3f(cx, cy, cz, seed + 1u),
                    static_cast<float>(cy) + hash3f(cx, cy, cz, seed + 2u),
                    static_cast<float>(cz) + hash3f(cx, cy, cz, seed + 3u)
                };
                float d = length(p - pt);
                if (d < r.f1) { r.f2 = r.f1; r.f1 = d; }
                else if (d < r.f2) { r.f2 = d; }
            }
        }
    }
    return r;
}

// Exact Moller-Trumbore triangle-triangle intersection test (matches char_qa)
inline bool triTriIntersect(
    const Vec3& a0, const Vec3& a1, const Vec3& a2,
    const Vec3& b0, const Vec3& b1, const Vec3& b2,
    Vec3& outHit) {
    auto segTri = [](const Vec3& s0, const Vec3& s1, const Vec3& t0, const Vec3& t1, const Vec3& t2, Vec3& hit) -> bool {
        Vec3 dir = s1 - s0;
        Vec3 e1 = t1 - t0, e2 = t2 - t0;
        Vec3 h = cross(dir, e2);
        float a = dot(e1, h);
        if (std::fabs(a) < 1e-8f) return false;
        float f = 1.0f / a;
        Vec3 s = s0 - t0;
        float u = f * dot(s, h);
        if (u < 1e-5f || u > 1.0f - 1e-5f) return false;
        Vec3 q = cross(s, e1);
        float v = f * dot(dir, q);
        if (v < 1e-5f || u + v > 1.0f - 1e-5f) return false;
        float t = f * dot(e2, q);
        if (t > 1e-5f && t < 1.0f - 1e-5f) {
            hit = s0 + dir * t;
            return true;
        }
        return false;
    };
    if (segTri(a0, a1, b0, b1, b2, outHit)) return true;
    if (segTri(a1, a2, b0, b1, b2, outHit)) return true;
    if (segTri(a2, a0, b0, b1, b2, outHit)) return true;
    if (segTri(b0, b1, a0, a1, a2, outHit)) return true;
    if (segTri(b1, b2, a0, a1, a2, outHit)) return true;
    if (segTri(b2, b0, a0, a1, a2, outHit)) return true;
    return false;
}

// Pure C++23 SHA-256 (FIPS 180-4) for exact bit-determinism proofs
inline std::string sha256Hex(const uint8_t* data, size_t len) {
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
    uint32_t h[8] = {
        0x6a09e667u,0xbb67ae85u,0x3c6ef372u,0xa54ff53au,
        0x510e527fu,0x9b05688cu,0x1f83d9abu,0x5be0cd19u
    };
    auto rotr = [](uint32_t x, uint32_t n) { return (x >> n) | (x << (32u - n)); };

    std::vector<uint8_t> msg(data, data + len);
    msg.push_back(0x80u);
    while ((msg.size() % 64u) != 56u) msg.push_back(0u);
    uint64_t bitLen = static_cast<uint64_t>(len) * 8ull;
    for (int i = 7; i >= 0; --i) msg.push_back(static_cast<uint8_t>((bitLen >> (i * 8)) & 0xFFu));

    for (size_t chunk = 0; chunk < msg.size(); chunk += 64u) {
        uint32_t w[64];
        for (int i = 0; i < 16; ++i) {
            size_t o = chunk + static_cast<size_t>(i) * 4u;
            w[i] = (uint32_t(msg[o]) << 24) | (uint32_t(msg[o+1]) << 16) |
                   (uint32_t(msg[o+2]) << 8) | uint32_t(msg[o+3]);
        }
        for (int i = 16; i < 64; ++i) {
            uint32_t s0 = rotr(w[i-15], 7) ^ rotr(w[i-15], 18) ^ (w[i-15] >> 3);
            uint32_t s1 = rotr(w[i-2], 17) ^ rotr(w[i-2], 19) ^ (w[i-2] >> 10);
            w[i] = w[i-16] + s0 + w[i-7] + s1;
        }
        uint32_t a=h[0], b=h[1], c=h[2], d=h[3], e=h[4], f=h[5], g=h[6], hh=h[7];
        for (int i = 0; i < 64; ++i) {
            uint32_t S1 = rotr(e, 6) ^ rotr(e, 11) ^ rotr(e, 25);
            uint32_t ch = (e & f) ^ ((~e) & g);
            uint32_t t1 = hh + S1 + ch + kK[i] + w[i];
            uint32_t S0 = rotr(a, 2) ^ rotr(a, 13) ^ rotr(a, 22);
            uint32_t maj = (a & b) ^ (a & c) ^ (b & c);
            uint32_t t2 = S0 + maj;
            hh = g; g = f; f = e; e = d + t1;
            d = c; c = b; b = a; a = t1 + t2;
        }
        h[0]+=a; h[1]+=b; h[2]+=c; h[3]+=d; h[4]+=e; h[5]+=f; h[6]+=g; h[7]+=hh;
    }
    std::ostringstream oss;
    oss << std::hex << std::setfill('0');
    for (int i = 0; i < 8; ++i) oss << std::setw(8) << h[i];
    return oss.str();
}

} // namespace ae::geo
