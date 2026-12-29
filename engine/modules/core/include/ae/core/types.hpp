#pragma once
// ae::core fundamental types, determinism guards, and structured error/result primitives.
// Zero external dependencies, pure C++23, no exceptions, no RTTI, zero implicit padding (-Wpadded clean).

#include <bit>
#include <cstddef>
#include <cstdint>
#include <type_traits>

#if defined(__FAST_MATH__)
static_assert(false, "ae::core forbids -ffast-math; compile with -ffp-contract=off -fno-fast-math");
#endif

namespace ae::core {

using u8    = std::uint8_t;
using u16   = std::uint16_t;
using u32   = std::uint32_t;
using u64   = std::uint64_t;
using i8    = std::int8_t;
using i16   = std::int16_t;
using i32   = std::int32_t;
using i64   = std::int64_t;
using f32   = float;
using f64   = double;
using usize = std::size_t;

inline constexpr usize kCacheLineBytes = 64;

template <typename T>
concept DeterministicPod = std::is_trivially_copyable_v<T> && std::is_standard_layout_v<T>;

#define AE_ASSERT_DETERMINISTIC_POD(T)                                                      \
    static_assert(std::is_trivially_copyable_v<T>, #T " must be trivially copyable");      \
    static_assert(std::is_standard_layout_v<T>, #T " must have standard layout")

enum class ErrorCode : u32 {
    Ok = 0,
    InvalidArgument,
    OutOfMemory,
    BufferTooSmall,
    CorruptSnapshot,
    DeterminismMismatch,
    PhysicsInitFailed,
    NavBakeFailed,
    InvariantViolation,
    UnitOverflow,
    NonFiniteValue,
};

// Reordered pointers-first so sizeof(Error) == 24 with ZERO implicit compiler padding (-Wpadded clean).
struct Error {
    const char* file   = "";
    const char* detail = "";
    ErrorCode   code   = ErrorCode::Ok;
    u32         line   = 0;

    [[nodiscard]] constexpr bool ok() const noexcept { return code == ErrorCode::Ok; }
    constexpr explicit operator bool() const noexcept { return ok(); }
};
static_assert(sizeof(Error) == 2 * sizeof(const char*) + 8, "Error must have zero implicit padding");

template <typename T>
struct Result {
    Error error{};
    T     value{};

    [[nodiscard]] constexpr bool ok() const noexcept { return error.ok(); }
    constexpr explicit operator bool() const noexcept { return ok(); }

    static constexpr Result success(T v) noexcept { return Result{Error{}, v}; }
    static constexpr Result fail(ErrorCode c, const char* file, u32 line, const char* detail) noexcept {
        return Result{Error{file, detail, c, line}, T{}};
    }
};

inline constexpr u32 f32_to_bits(f32 v) noexcept {
    return std::bit_cast<u32>(v);
}

inline constexpr f32 bits_to_f32(u32 b) noexcept {
    return std::bit_cast<f32>(b);
}

inline constexpr u64 f64_to_bits(f64 v) noexcept {
    return std::bit_cast<u64>(v);
}

inline constexpr f64 bits_to_f64(u64 b) noexcept {
    return std::bit_cast<f64>(b);
}

// Canonicalize -0.0f to +0.0f so bit-hashes never diverge on signed zero.
inline constexpr f32 canonical_zero(f32 v) noexcept {
    return (v == 0.0f) ? 0.0f : v;
}

inline constexpr f64 canonical_zero_f64(f64 v) noexcept {
    return (v == 0.0) ? 0.0 : v;
}

inline constexpr bool is_finite_f32(f32 v) noexcept {
    return (f32_to_bits(v) & 0x7F800000u) != 0x7F800000u;
}

inline constexpr bool is_nan_f32(f32 v) noexcept {
    const u32 b = f32_to_bits(v) & 0x7FFFFFFFu;
    return b > 0x7F800000u;
}

inline constexpr bool is_inf_f32(f32 v) noexcept {
    const u32 b = f32_to_bits(v) & 0x7FFFFFFFu;
    return b == 0x7F800000u;
}

inline constexpr f32 kCanonicalQNaNF32 = std::bit_cast<f32>(0x7FC00000u);

} // namespace ae::core
