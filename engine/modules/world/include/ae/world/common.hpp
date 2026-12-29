#pragma once

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <iomanip>
#include <sstream>
#include <string>
#include <vector>

namespace ae::world {

inline constexpr float kPi = 3.14159265358979323846f;
inline constexpr float kDegToRad = kPi / 180.0f;

inline float clampf(float x, float lo, float hi) {
    return (x < lo) ? lo : ((x > hi) ? hi : x);
}

inline float lerpf(float a, float b, float t) {
    return a + (b - a) * t;
}

struct Vec2 {
    float x = 0.0f, z = 0.0f;
};

struct Vec3 {
    float x = 0.0f, y = 0.0f, z = 0.0f;
    Vec3 operator+(const Vec3& o) const { return {x + o.x, y + o.y, z + o.z}; }
    Vec3 operator-(const Vec3& o) const { return {x - o.x, y - o.y, z - o.z}; }
    Vec3 operator*(float s) const { return {x * s, y * s, z * s}; }
};

inline float dot3(const Vec3& a, const Vec3& b) {
    return a.x * b.x + a.y * b.y + a.z * b.z;
}

inline float length3(const Vec3& a) {
    return std::sqrt(a.x * a.x + a.y * a.y + a.z * a.z);
}

struct SplitMix64 {
    uint64_t state = 0x9E3779B97F4A7C15ULL;

    explicit SplitMix64(uint64_t seed = 1ULL)
        : state(seed ? seed : 0x9E3779B97F4A7C15ULL) {}

    uint64_t nextU64() {
        uint64_t z = (state += 0x9E3779B97F4A7C15ULL);
        z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
        z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
        return z ^ (z >> 31);
    }

    float nextFloat01() {
        return static_cast<float>((nextU64() >> 40) * (1.0 / 16777216.0));
    }

    float range(float lo, float hi) {
        return lo + (hi - lo) * nextFloat01();
    }
};

inline uint64_t fnv1a64(const void* data, size_t len, uint64_t h = 14695981039346656037ULL) {
    const auto* p = static_cast<const uint8_t*>(data);
    // Fast 8-byte unrolled mixing while keeping exact FNV-style determinism
    size_t i = 0;
    for (; i + 8 <= len; i += 8) {
        uint64_t v = 0;
        for (int b = 0; b < 8; ++b) v |= uint64_t(p[i + b]) << (b * 8);
        h ^= v;
        h *= 1099511628211ULL;
    }
    for (; i < len; ++i) {
        h ^= p[i];
        h *= 1099511628211ULL;
    }
    return h;
}

inline std::string hexU64(uint64_t v) {
    std::ostringstream oss;
    oss << std::hex << std::setfill('0') << std::setw(16) << v;
    return oss.str();
}

inline double percentile(std::vector<double> v, double p) {
    if (v.empty()) return 0.0;
    std::sort(v.begin(), v.end());
    double idx = std::clamp(p, 0.0, 1.0) * static_cast<double>(v.size() - 1);
    size_t i0 = static_cast<size_t>(std::floor(idx));
    size_t i1 = std::min(v.size() - 1, i0 + 1);
    double frac = idx - static_cast<double>(i0);
    return v[i0] * (1.0 - frac) + v[i1] * frac;
}

} // namespace ae::world
