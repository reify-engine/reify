#pragma once
// Platform- and compiler-independent fixed-point Q32.32 and millimeter integer coordinates.
// Zero floating-point arithmetic inside arithmetic/sqrt paths -> 100% bit-exact across x86_64/ARM64/compilers.

#include "ae/core/types.hpp"

#include <compare>

namespace ae::core {

[[nodiscard]] inline constexpr u32 isqrt64(u64 n) noexcept {
    if (n == 0) return 0;
    u64 bit = u64{1} << 62;
    while (bit > n) bit >>= 2;
    u64 res = 0;
    while (bit != 0) {
        if (n >= res + bit) {
            n -= res + bit;
            res = (res >> 1) + bit;
        } else {
            res >>= 1;
        }
        bit >>= 2;
    }
    return static_cast<u32>(res);
}

[[nodiscard]] inline constexpr u64 isqrt128(unsigned __int128 n) noexcept {
    if (n == 0) return 0;
    unsigned __int128 bit = static_cast<unsigned __int128>(1) << 126;
    while (bit > n) bit >>= 2;
    unsigned __int128 res = 0;
    while (bit != 0) {
        if (n >= res + bit) {
            n -= res + bit;
            res = (res >> 1) + bit;
        } else {
            res >>= 1;
        }
        bit >>= 2;
    }
    return static_cast<u64>(res);
}

struct Fixed32_32 {
    static constexpr int kFracBits = 32;
    static constexpr i64 kOneRaw   = i64{1} << kFracBits;

    i64 raw = 0;

    static constexpr Fixed32_32 from_raw(i64 r) noexcept { return Fixed32_32{r}; }
    static constexpr Fixed32_32 from_int(i32 v) noexcept { return Fixed32_32{static_cast<i64>(v) << kFracBits}; }
    static constexpr Fixed32_32 from_ratio(i64 num, i64 den) noexcept {
        if (den == 0) return Fixed32_32{0};
        const __int128 scaled = (static_cast<__int128>(num) << kFracBits);
        return Fixed32_32{static_cast<i64>(scaled / static_cast<__int128>(den))};
    }

    [[nodiscard]] constexpr f64 to_double() const noexcept {
        return static_cast<f64>(raw) / static_cast<f64>(kOneRaw);
    }
    [[nodiscard]] constexpr f32 to_float() const noexcept {
        return static_cast<f32>(to_double());
    }
    [[nodiscard]] constexpr i32 to_int_floor() const noexcept {
        return static_cast<i32>(raw >> kFracBits);
    }
    [[nodiscard]] constexpr i32 to_int_trunc() const noexcept {
        return static_cast<i32>(raw / kOneRaw);
    }

    constexpr Fixed32_32 operator+() const noexcept { return *this; }
    constexpr Fixed32_32 operator-() const noexcept { return Fixed32_32{-raw}; }
    constexpr Fixed32_32 operator+(Fixed32_32 o) const noexcept { return Fixed32_32{raw + o.raw}; }
    constexpr Fixed32_32 operator-(Fixed32_32 o) const noexcept { return Fixed32_32{raw - o.raw}; }

    constexpr Fixed32_32 operator*(Fixed32_32 o) const noexcept {
        const __int128 p = static_cast<__int128>(raw) * static_cast<__int128>(o.raw);
        return Fixed32_32{static_cast<i64>(p >> kFracBits)};
    }

    constexpr Fixed32_32 operator/(Fixed32_32 o) const noexcept {
        if (o.raw == 0) return Fixed32_32{0};
        const __int128 n = static_cast<__int128>(raw) << kFracBits;
        return Fixed32_32{static_cast<i64>(n / static_cast<__int128>(o.raw))};
    }

    constexpr Fixed32_32& operator+=(Fixed32_32 o) noexcept { raw += o.raw; return *this; }
    constexpr Fixed32_32& operator-=(Fixed32_32 o) noexcept { raw -= o.raw; return *this; }
    constexpr Fixed32_32& operator*=(Fixed32_32 o) noexcept { *this = (*this) * o; return *this; }
    constexpr Fixed32_32& operator/=(Fixed32_32 o) noexcept { *this = (*this) / o; return *this; }

    constexpr bool operator==(Fixed32_32 o) const noexcept { return raw == o.raw; }
    constexpr auto operator<=>(Fixed32_32 o) const noexcept { return raw <=> o.raw; }

    [[nodiscard]] static constexpr Fixed32_32 abs(Fixed32_32 v) noexcept {
        return Fixed32_32{v.raw < 0 ? -v.raw : v.raw};
    }
    [[nodiscard]] static constexpr Fixed32_32 min(Fixed32_32 a, Fixed32_32 b) noexcept {
        return a.raw < b.raw ? a : b;
    }
    [[nodiscard]] static constexpr Fixed32_32 max(Fixed32_32 a, Fixed32_32 b) noexcept {
        return a.raw > b.raw ? a : b;
    }
    [[nodiscard]] static constexpr Fixed32_32 clamp(Fixed32_32 v, Fixed32_32 lo, Fixed32_32 hi) noexcept {
        return min(max(v, lo), hi);
    }
    [[nodiscard]] static constexpr Fixed32_32 sqrt(Fixed32_32 v) noexcept {
        if (v.raw <= 0) return Fixed32_32{0};
        const unsigned __int128 shifted = static_cast<unsigned __int128>(static_cast<u64>(v.raw)) << kFracBits;
        return Fixed32_32{static_cast<i64>(isqrt128(shifted))};
    }
};
AE_ASSERT_DETERMINISTIC_POD(Fixed32_32);
static_assert(sizeof(Fixed32_32) == 8, "Fixed32_32 must have zero implicit padding");

// Millimeter integer 3D vector (canonical Layer A coordinate: 1 unit = 1 mm, +/- 2,147 km range).
struct Vec3Mm {
    i32 x = 0;
    i32 y = 0;
    i32 z = 0;

    constexpr Vec3Mm operator+(Vec3Mm o) const noexcept { return {x + o.x, y + o.y, z + o.z}; }
    constexpr Vec3Mm operator-(Vec3Mm o) const noexcept { return {x - o.x, y - o.y, z - o.z}; }
    constexpr bool operator==(Vec3Mm o) const noexcept { return x == o.x && y == o.y && z == o.z; }

    [[nodiscard]] constexpr i64 dist_sq_mm(Vec3Mm o) const noexcept {
        const i64 dx = static_cast<i64>(x) - static_cast<i64>(o.x);
        const i64 dy = static_cast<i64>(y) - static_cast<i64>(o.y);
        const i64 dz = static_cast<i64>(z) - static_cast<i64>(o.z);
        return dx * dx + dy * dy + dz * dz;
    }

    [[nodiscard]] constexpr u32 dist_mm(Vec3Mm o) const noexcept {
        return isqrt64(static_cast<u64>(dist_sq_mm(o)));
    }
};
AE_ASSERT_DETERMINISTIC_POD(Vec3Mm);
static_assert(sizeof(Vec3Mm) == 12, "Vec3Mm must have zero implicit padding");

// Range-checked meters -> millimeters conversion (zero UB on NaN/Inf/overflow).
[[nodiscard]] inline constexpr i32 meters_to_mm(f32 meters) noexcept {
    if (!is_finite_f32(meters)) return 0;
    const f64 scaled = static_cast<f64>(meters) * 1000.0;
    if (scaled >= 2147483647.0) return 2147483647;
    if (scaled <= -2147483648.0) return -2147483648;
    return static_cast<i32>(scaled >= 0.0 ? (scaled + 0.5) : (scaled - 0.5));
}

[[nodiscard]] inline constexpr f32 mm_to_meters(i32 mm) noexcept {
    return static_cast<f32>(static_cast<f64>(mm) * 0.001);
}

} // namespace ae::core
