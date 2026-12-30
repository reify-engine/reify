#pragma once
// ae/verify/affine_prover.hpp — Cross-ISA 0-Bit ULP-Sound Affine Arithmetic & Smear Branch-and-Prune Prover.
// Zero libm, zero fenv/fesetround, zero FMA, 100% bit-identical across Clang 18 & GCC 13 under -ffp-contract=off.

#include "ae/core/hash.hpp"
#include "ae/core/types.hpp"

#include <algorithm>
#include <array>
#include <bit>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <limits>
#include <string>
#include <vector>

namespace ae::verify {

using ae::core::f64;
using ae::core::i64;
using ae::core::u32;
using ae::core::u64;
using ae::core::usize;

inline constexpr f64 kPiF64      = 3.14159265358979323846264338327950288;
inline constexpr f64 kHalfPiF64  = 1.57079632679489661923132169163975144;
inline constexpr f64 kTwoPiF64   = 6.28318530717958647692528676655900577;
inline constexpr f64 kDeg2RadF64 = kPiF64 / 180.0;
inline constexpr f64 kRad2DegF64 = 180.0 / kPiF64;

inline constexpr usize kDefaultMaxAffineSymbols = 16u;
inline constexpr usize kMaxProverOutputs        = 8u;

// Certified argument bound for det_sincos_f64 & affine_sincos:
// |x| <= 2^20 * pi (~3.294e6) keeps |q| = |round(x / (pi/2))| <= 2^21 + 1 < 2^24,
// guaranteeing 0 int64_t overflow/UB and 100% exact 109-bit 3-part Cody-Waite reduction.
inline constexpr f64 kMaxCertifiedTrigArg = 1048576.0 * kPiF64;

// ============================================================================
// 1. Zero-libm, Zero-fesetround IEEE-754 f64 Software Outward ULP Rounding
// ============================================================================
[[nodiscard]] inline constexpr bool is_finite_f64(f64 x) noexcept {
    return (std::bit_cast<u64>(x) & 0x7FF0000000000000ULL) != 0x7FF0000000000000ULL;
}

[[nodiscard]] inline constexpr bool is_nan_f64(f64 x) noexcept {
    return (std::bit_cast<u64>(x) & 0x7FFFFFFFFFFFFFFFULL) > 0x7FF0000000000000ULL;
}

[[nodiscard]] inline constexpr f64 det_abs_f64(f64 x) noexcept {
    return std::bit_cast<f64>(std::bit_cast<u64>(x) & 0x7FFFFFFFFFFFFFFFULL);
}

[[nodiscard]] inline constexpr f64 pos_inf_f64() noexcept {
    return std::bit_cast<f64>(0x7FF0000000000000ULL);
}

[[nodiscard]] inline constexpr f64 neg_inf_f64() noexcept {
    return std::bit_cast<f64>(0xFFF0000000000000ULL);
}

[[nodiscard]] inline constexpr f64 canonical_qnan_f64() noexcept {
    return std::bit_cast<f64>(0x7FF8000000000000ULL);
}

// Moves an IEEE-754 f64 strictly upward by `ulps` representable steps using pure integer bit math.
// Never touches MXCSR/FPCR; handles signed zero, subnormals, zero-crossing, and overflow to +Inf.
[[nodiscard]] inline constexpr f64 ulp_up(f64 x, u64 ulps = 1ULL) noexcept {
    if (ulps == 0ULL || is_nan_f64(x)) return x;
    constexpr u64 kPosInfBits = 0x7FF0000000000000ULL;
    constexpr u64 kSignBit    = 0x8000000000000000ULL;
    if (x == 0.0) {
        return std::bit_cast<f64>(ulps >= kPosInfBits ? kPosInfBits : ulps);
    }
    const u64 b = std::bit_cast<u64>(x);
    if (x > 0.0) {
        if (b >= kPosInfBits) return x;
        if (kPosInfBits - b <= ulps) return pos_inf_f64();
        return std::bit_cast<f64>(b + ulps);
    }
    // x < 0.0
    const u64 mag = b & 0x7FFFFFFFFFFFFFFFULL;
    if (mag >= kPosInfBits) return x; // -Inf stays -Inf
    if (mag > ulps) {
        return std::bit_cast<f64>(kSignBit | (mag - ulps));
    }
    if (mag == ulps) {
        return 0.0;
    }
    const u64 rem = ulps - mag;
    return std::bit_cast<f64>(rem >= kPosInfBits ? kPosInfBits : rem);
}

[[nodiscard]] inline constexpr f64 ulp_down(f64 x, u64 ulps = 1ULL) noexcept {
    return -ulp_up(-x, ulps);
}

// Conservative certified upper bound on the RN-even rounding error of an operation whose result is `v`.
[[nodiscard]] inline constexpr f64 round_err_bound(f64 v, u64 ulps = 2ULL) noexcept {
    if (!is_finite_f64(v)) return pos_inf_f64();
    const f64 a  = det_abs_f64(v);
    const f64 up = ulp_up(a, ulps);
    if (!is_finite_f64(up)) return pos_inf_f64();
    return up - a;
}

// Exact-case aware addition/subtraction rounding error bound (Sterbenz / zero-identity aware).
[[nodiscard]] inline constexpr f64 add_err_bound(f64 u, f64 v, f64 res) noexcept {
    if (!is_finite_f64(res)) return pos_inf_f64();
    if (u == 0.0 || v == 0.0 || res == 0.0) return 0.0;
    return round_err_bound(res, 2ULL);
}

// Exact-case aware multiplication rounding error bound (handles subnormal underflow to 0 safely).
[[nodiscard]] inline constexpr f64 mul_err_bound(f64 u, f64 v, f64 res) noexcept {
    if (!is_finite_f64(res)) return pos_inf_f64();
    if (u == 0.0 || v == 0.0 || u == 1.0 || u == -1.0 || v == 1.0 || v == -1.0) return 0.0;
    // Exact power-of-2 scaling of a normal number that remains normal has 0 rounding error in IEEE-754.
    const u64 ub = std::bit_cast<u64>(u);
    const u64 vb = std::bit_cast<u64>(v);
    const u64 rb = std::bit_cast<u64>(res);
    const bool u_pow2 = (ub & 0x000FFFFFFFFFFFFFULL) == 0ULL;
    const bool v_pow2 = (vb & 0x000FFFFFFFFFFFFFULL) == 0ULL;
    const bool r_norm = ((rb & 0x7FF0000000000000ULL) != 0ULL);
    if ((u_pow2 || v_pow2) && r_norm) return 0.0;
    return round_err_bound(res, 2ULL);
}

// Pure integer/IEEE-754 rounding to nearest i64 (zero libm).
[[nodiscard]] inline constexpr i64 det_round_f64_to_i64(f64 x) noexcept {
    if (!is_finite_f64(x)) return 0;
    constexpr f64 kMaxSafe = 4503599627370496.0; // 2^52
    if (det_abs_f64(x) >= kMaxSafe) {
        if (x >= 9223372036854774784.0) return std::numeric_limits<i64>::max();
        if (x <= -9223372036854775808.0) return std::numeric_limits<i64>::min();
        return static_cast<i64>(x);
    }
    return (x >= 0.0) ? static_cast<i64>(x + 0.5) : static_cast<i64>(x - 0.5);
}

// Zero-libm bit-exact deterministic f64 sqrt & sincos (implemented in affine_prover.cpp).
[[nodiscard]] f64  det_sqrt_f64(f64 x) noexcept;
void               det_sincos_f64(f64 x, f64& out_s, f64& out_c) noexcept;
[[nodiscard]] f64  det_sin_f64(f64 x) noexcept;
[[nodiscard]] f64  det_cos_f64(f64 x) noexcept;

// ============================================================================
// 2. Outward-Rounded Interval [lo, hi]
// ============================================================================
struct Interval {
    f64 lo = 0.0;
    f64 hi = 0.0;

    [[nodiscard]] static constexpr Interval point(f64 v) noexcept { return {v, v}; }
    [[nodiscard]] static constexpr Interval entire() noexcept { return {neg_inf_f64(), pos_inf_f64()}; }

    [[nodiscard]] constexpr bool is_finite() const noexcept {
        return is_finite_f64(lo) && is_finite_f64(hi) && lo <= hi;
    }
    [[nodiscard]] constexpr f64 width() const noexcept { return hi - lo; }
    [[nodiscard]] constexpr f64 mid() const noexcept { return 0.5 * lo + 0.5 * hi; }
    [[nodiscard]] constexpr bool contains(f64 x) const noexcept { return x >= lo && x <= hi; }
    [[nodiscard]] constexpr bool contains_zero() const noexcept { return lo <= 0.0 && hi >= 0.0; }

    [[nodiscard]] constexpr Interval operator+(const Interval& o) const noexcept {
        return {ulp_down(lo + o.lo, 1ULL), ulp_up(hi + o.hi, 1ULL)};
    }
    [[nodiscard]] constexpr Interval operator-(const Interval& o) const noexcept {
        return {ulp_down(lo - o.hi, 1ULL), ulp_up(hi - o.lo, 1ULL)};
    }
    [[nodiscard]] constexpr Interval operator*(const Interval& o) const noexcept {
        const f64 p1 = lo * o.lo;
        const f64 p2 = lo * o.hi;
        const f64 p3 = hi * o.lo;
        const f64 p4 = hi * o.hi;
        const f64 mn = std::min(std::min(p1, p2), std::min(p3, p4));
        const f64 mx = std::max(std::max(p1, p2), std::max(p3, p4));
        return {ulp_down(mn, 1ULL), ulp_up(mx, 1ULL)};
    }
    [[nodiscard]] constexpr Interval operator*(f64 k) const noexcept {
        return (k >= 0.0) ? Interval{ulp_down(lo * k, 1ULL), ulp_up(hi * k, 1ULL)}
                          : Interval{ulp_down(hi * k, 1ULL), ulp_up(lo * k, 1ULL)};
    }
};

// Sound upper bound on IEEE-754 RN-even execution rounding error |fl(z) - z|
// for ANY scalar intermediate value z in `rng` (covers both normal 0.5*ulp(m) and subnormal 0.5*DBL_TRUE_MIN).
[[nodiscard]] inline constexpr f64 exec_round_err_bound(const Interval& rng) noexcept {
    if (!rng.is_finite()) return pos_inf_f64();
    const f64 m = std::max(det_abs_f64(rng.lo), det_abs_f64(rng.hi));
    if (m == 0.0) return 0.0;
    const f64 up = ulp_up(m, 1ULL);
    if (!is_finite_f64(up)) return pos_inf_f64();
    return up - m;
}

[[nodiscard]] inline constexpr bool is_exact_pow2_ge1_f64(f64 k) noexcept {
    if (!is_finite_f64(k)) return false;
    const f64 ak = det_abs_f64(k);
    if (ak < 1.0) return false;
    return (std::bit_cast<u64>(ak) & 0x000FFFFFFFFFFFFFULL) == 0ULL;
}

// ============================================================================
// 3. Sound Affine Form: x_hat = c + sum_{i=0}^{MaxSymbols-1} g[i]*eps_i + r*eps_err
//    with eps_i, eps_err in [-1, 1] and r >= 0.
// ============================================================================
template <usize MaxSymbols = kDefaultMaxAffineSymbols>
struct AffineForm;

template <usize MaxSymbols>
[[nodiscard]] inline AffineForm<MaxSymbols> affine_recip(const AffineForm<MaxSymbols>& x) noexcept;

template <usize MaxSymbols>
struct AffineForm {
    static_assert(MaxSymbols >= 1u, "AffineForm requires at least 1 noise symbol");

    f64                       c = 0.0;
    std::array<f64, MaxSymbols> g{};
    f64                       r = 0.0; // Non-negative accumulated nonlinear + rounding error radius

    [[nodiscard]] static constexpr AffineForm constant(f64 v) noexcept {
        AffineForm a{};
        if (!is_finite_f64(v)) {
            a.r = pos_inf_f64();
            return a;
        }
        a.c = ae::core::canonical_zero_f64(v);
        a.r = 0.0;
        return a;
    }

    [[nodiscard]] static constexpr AffineForm unbounded() noexcept {
        AffineForm a{};
        a.c = 0.0;
        a.r = pos_inf_f64();
        return a;
    }

    [[nodiscard]] static constexpr AffineForm from_interval(f64 lo, f64 hi, usize sym_idx) noexcept {
        if (!is_finite_f64(lo) || !is_finite_f64(hi) || sym_idx >= MaxSymbols) {
            return unbounded();
        }
        if (lo > hi) {
            const f64 tmp = lo;
            lo = hi;
            hi = tmp;
        }
        AffineForm a{};
        if (lo == hi) {
            a.c = ae::core::canonical_zero_f64(lo);
            a.r = 0.0;
            return a;
        }
        const f64 mid  = 0.5 * lo + 0.5 * hi;
        const f64 half = 0.5 * hi - 0.5 * lo;
        a.c            = ae::core::canonical_zero_f64(mid);
        a.g[sym_idx]   = half;

        // Knuth TwoSum error-free check on exact(mid - half) <= lo and exact(mid + half) >= hi.
        f64 err_lo = 0.0;
        {
            const f64 s = mid - half;
            const f64 v = s - mid;
            const f64 e = (mid - (s - v)) + (-half - v);
            if (!(s <= lo && (s < lo || e <= 0.0))) {
                const f64 gap = ulp_up(s - lo, 1ULL);
                const f64 tot = (e > 0.0) ? ulp_up(gap + e, 1ULL) : gap;
                if (tot > 0.0) err_lo = ulp_up(tot, 1ULL);
            }
        }
        f64 err_hi = 0.0;
        {
            const f64 s = mid + half;
            const f64 v = s - mid;
            const f64 e = (mid - (s - v)) + (half - v);
            if (!(s >= hi && (s > hi || e >= 0.0))) {
                const f64 gap = ulp_up(hi - s, 1ULL);
                const f64 tot = (e < 0.0) ? ulp_up(gap + (-e), 1ULL) : gap;
                if (tot > 0.0) err_hi = ulp_up(tot, 1ULL);
            }
        }
        a.r = std::max(err_lo, err_hi);
        if (!a.is_finite()) return unbounded();
        return a;
    }

    [[nodiscard]] constexpr bool is_finite() const noexcept {
        if (!is_finite_f64(c) || !is_finite_f64(r) || r < 0.0) return false;
        for (usize i = 0; i < MaxSymbols; ++i) {
            if (!is_finite_f64(g[i])) return false;
        }
        return true;
    }

    // Sound upper bound on sum(|g[i]|) + r.
    [[nodiscard]] constexpr f64 radius() const noexcept {
        if (!is_finite()) return pos_inf_f64();
        f64 acc = 0.0;
        for (usize i = 0; i < MaxSymbols; ++i) {
            const f64 ag = det_abs_f64(g[i]);
            if (ag != 0.0) {
                acc = (acc == 0.0) ? ag : ulp_up(acc + ag, 1ULL);
            }
        }
        if (r != 0.0) {
            acc = (acc == 0.0) ? r : ulp_up(acc + r, 1ULL);
        }
        return acc;
    }

    [[nodiscard]] constexpr Interval range() const noexcept {
        if (!is_finite()) return Interval::entire();
        const f64 rad = radius();
        if (!is_finite_f64(rad)) return Interval::entire();
        if (rad == 0.0) return {c, c};
        // Exact error-free Knuth TwoSum bounds so exact endpoints (e.g. [0.0, 4.0]) never suffer spurious ULP bloat
        // while any inexact rounding steps strictly outward by 1 ULP.
        const f64 s_lo = c - rad;
        f64       lo   = neg_inf_f64();
        if (is_finite_f64(s_lo)) {
            const f64 v = s_lo - c;
            const f64 e = (c - (s_lo - v)) + (-rad - v);
            lo          = (e < 0.0) ? ulp_down(s_lo, 1ULL) : ae::core::canonical_zero_f64(s_lo);
        }
        const f64 s_hi = c + rad;
        f64       hi   = pos_inf_f64();
        if (is_finite_f64(s_hi)) {
            const f64 v = s_hi - c;
            const f64 e = (c - (s_hi - v)) + (rad - v);
            hi          = (e > 0.0) ? ulp_up(s_hi, 1ULL) : ae::core::canonical_zero_f64(s_hi);
        }
        return {lo, hi};
    }

    [[nodiscard]] constexpr AffineForm operator-() const noexcept {
        if (!is_finite()) return unbounded();
        AffineForm res{};
        res.c = ae::core::canonical_zero_f64(-c);
        for (usize i = 0; i < MaxSymbols; ++i) {
            res.g[i] = ae::core::canonical_zero_f64(-g[i]);
        }
        res.r = r;
        return res;
    }

    [[nodiscard]] constexpr AffineForm operator+(const AffineForm& o) const noexcept {
        if (!is_finite() || !o.is_finite()) return unbounded();
        AffineForm res{};
        res.c   = ae::core::canonical_zero_f64(c + o.c);
        f64 err = (r == 0.0) ? o.r : ((o.r == 0.0) ? r : ulp_up(r + o.r, 1ULL));
        const f64 ec = add_err_bound(c, o.c, res.c);
        if (ec != 0.0) err = (err == 0.0) ? ec : ulp_up(err + ec, 1ULL);
        for (usize i = 0; i < MaxSymbols; ++i) {
            res.g[i]     = ae::core::canonical_zero_f64(g[i] + o.g[i]);
            const f64 eg = add_err_bound(g[i], o.g[i], res.g[i]);
            if (eg != 0.0) err = (err == 0.0) ? eg : ulp_up(err + eg, 1ULL);
        }
        res.r = err;
        const f64 e_exec = exec_round_err_bound(res.range());
        if (e_exec != 0.0) res.r = (res.r == 0.0) ? e_exec : ulp_up(res.r + e_exec, 1ULL);
        return res.is_finite() ? res : unbounded();
    }

    [[nodiscard]] constexpr AffineForm operator-(const AffineForm& o) const noexcept {
        if (!is_finite() || !o.is_finite()) return unbounded();
        AffineForm res{};
        res.c   = ae::core::canonical_zero_f64(c - o.c);
        f64 err = (r == 0.0) ? o.r : ((o.r == 0.0) ? r : ulp_up(r + o.r, 1ULL));
        const f64 ec = add_err_bound(c, -o.c, res.c);
        if (ec != 0.0) err = (err == 0.0) ? ec : ulp_up(err + ec, 1ULL);
        for (usize i = 0; i < MaxSymbols; ++i) {
            res.g[i]     = ae::core::canonical_zero_f64(g[i] - o.g[i]);
            const f64 eg = add_err_bound(g[i], -o.g[i], res.g[i]);
            if (eg != 0.0) err = (err == 0.0) ? eg : ulp_up(err + eg, 1ULL);
        }
        res.r = err;
        const f64 e_exec = exec_round_err_bound(res.range());
        if (e_exec != 0.0) res.r = (res.r == 0.0) ? e_exec : ulp_up(res.r + e_exec, 1ULL);
        return res.is_finite() ? res : unbounded();
    }

    [[nodiscard]] constexpr AffineForm operator+(f64 k) const noexcept {
        if (!is_finite() || !is_finite_f64(k)) return unbounded();
        if (k == 0.0) return *this;
        AffineForm res = *this;
        res.c          = ae::core::canonical_zero_f64(c + k);
        const f64 ec   = add_err_bound(c, k, res.c);
        if (ec != 0.0) res.r = (r == 0.0) ? ec : ulp_up(r + ec, 1ULL);
        const f64 e_exec = exec_round_err_bound(res.range());
        if (e_exec != 0.0) res.r = (res.r == 0.0) ? e_exec : ulp_up(res.r + e_exec, 1ULL);
        return res.is_finite() ? res : unbounded();
    }

    [[nodiscard]] constexpr AffineForm operator-(f64 k) const noexcept {
        return *this + (-k);
    }

    [[nodiscard]] constexpr AffineForm operator*(f64 k) const noexcept {
        if (!is_finite() || !is_finite_f64(k)) return unbounded();
        if (k == 0.0) return constant(0.0);
        if (k == 1.0) return *this;
        if (k == -1.0) return -(*this);
        AffineForm res{};
        res.c        = ae::core::canonical_zero_f64(c * k);
        const f64 ak = det_abs_f64(k);
        f64 err      = (r == 0.0) ? 0.0 : ulp_up(r * ak, 1ULL);
        const f64 ec = mul_err_bound(c, k, res.c);
        if (ec != 0.0) err = (err == 0.0) ? ec : ulp_up(err + ec, 1ULL);
        for (usize i = 0; i < MaxSymbols; ++i) {
            res.g[i]     = ae::core::canonical_zero_f64(g[i] * k);
            const f64 eg = mul_err_bound(g[i], k, res.g[i]);
            if (eg != 0.0) err = (err == 0.0) ? eg : ulp_up(err + eg, 1ULL);
        }
        res.r = err;
        // Exact powers of 2 with |k| >= 1 never round or underflow in IEEE-754 binary64 (overflow is caught by is_finite()).
        if (!is_exact_pow2_ge1_f64(k)) {
            const f64 e_exec = exec_round_err_bound(res.range());
            if (e_exec != 0.0) res.r = (res.r == 0.0) ? e_exec : ulp_up(res.r + e_exec, 1ULL);
        }
        return res.is_finite() ? res : unbounded();
    }

    // Sound Affine Multiplication: preserves 1st-order correlation, absorbs quadratic cross-term into r.
    [[nodiscard]] constexpr AffineForm operator*(const AffineForm& o) const noexcept {
        if (!is_finite() || !o.is_finite()) return unbounded();
        AffineForm res{};
        res.c   = ae::core::canonical_zero_f64(c * o.c);
        f64 err = mul_err_bound(c, o.c, res.c);

        for (usize i = 0; i < MaxSymbols; ++i) {
            const f64 t1 = c * o.g[i];
            const f64 t2 = o.c * g[i];
            res.g[i]     = ae::core::canonical_zero_f64(t1 + t2);
            const f64 e1 = mul_err_bound(c, o.g[i], t1);
            const f64 e2 = mul_err_bound(o.c, g[i], t2);
            const f64 e3 = add_err_bound(t1, t2, res.g[i]);
            if (e1 != 0.0) err = (err == 0.0) ? e1 : ulp_up(err + e1, 1ULL);
            if (e2 != 0.0) err = (err == 0.0) ? e2 : ulp_up(err + e2, 1ULL);
            if (e3 != 0.0) err = (err == 0.0) ? e3 : ulp_up(err + e3, 1ULL);
        }

        const f64 lin1 = (o.r == 0.0 || c == 0.0) ? 0.0 : ulp_up(det_abs_f64(c) * o.r, 1ULL);
        const f64 lin2 = (r == 0.0 || o.c == 0.0) ? 0.0 : ulp_up(det_abs_f64(o.c) * r, 1ULL);
        if (lin1 != 0.0) err = (err == 0.0) ? lin1 : ulp_up(err + lin1, 1ULL);
        if (lin2 != 0.0) err = (err == 0.0) ? lin2 : ulp_up(err + lin2, 1ULL);

        const f64 rx   = radius();
        const f64 ry   = o.radius();
        const f64 quad = (rx == 0.0 || ry == 0.0) ? 0.0 : ulp_up(rx * ry, 2ULL);
        if (quad != 0.0) err = (err == 0.0) ? quad : ulp_up(err + quad, 1ULL);

        res.r = err;
        const f64 e_exec = exec_round_err_bound(res.range());
        if (e_exec != 0.0) res.r = (res.r == 0.0) ? e_exec : ulp_up(res.r + e_exec, 1ULL);
        return res.is_finite() ? res : unbounded();
    }

    // Sound division via 0-guarded affine_recip.
    [[nodiscard]] AffineForm operator/(const AffineForm& o) const noexcept {
        return (*this) * affine_recip(o);
    }

    [[nodiscard]] AffineForm operator/(f64 k) const noexcept {
        if (!is_finite() || !is_finite_f64(k) || k == 0.0) return unbounded();
        return (*this) * affine_recip(constant(k));
    }
};

template <usize MaxSymbols>
[[nodiscard]] inline constexpr AffineForm<MaxSymbols> operator*(f64 k, const AffineForm<MaxSymbols>& a) noexcept {
    return a * k;
}

template <usize MaxSymbols>
[[nodiscard]] inline constexpr AffineForm<MaxSymbols> operator+(f64 k, const AffineForm<MaxSymbols>& a) noexcept {
    return a + k;
}

template <usize MaxSymbols>
[[nodiscard]] inline constexpr AffineForm<MaxSymbols> operator-(f64 k, const AffineForm<MaxSymbols>& a) noexcept {
    return (-a) + k;
}

// Tighter sound square: (c + u)^2 = c^2 + 2*c*u + u^2, with u^2 in [0, rad^2] -> center shift +0.5*rad^2!
template <usize MaxSymbols>
[[nodiscard]] inline constexpr AffineForm<MaxSymbols> affine_square(const AffineForm<MaxSymbols>& x) noexcept {
    if (!x.is_finite()) return AffineForm<MaxSymbols>::unbounded();
    const f64 rad  = x.radius();
    const f64 rad2 = (rad == 0.0) ? 0.0 : ulp_up(rad * rad, 2ULL);
    const f64 half = 0.5 * rad2;

    AffineForm<MaxSymbols> res{};
    const f64 c2 = x.c * x.c;
    res.c        = ae::core::canonical_zero_f64(c2 + half);
    f64 err      = mul_err_bound(x.c, x.c, c2);
    const f64 e_add = add_err_bound(c2, half, res.c);
    if (e_add != 0.0) err = (err == 0.0) ? e_add : ulp_up(err + e_add, 1ULL);
    if (half != 0.0) {
        // |u^2 - half| <= max(half, rad2 - half) <= ulp_up(half, 1)
        const f64 quad_err = ulp_up(std::max(half, ulp_up(rad2 - half, 1ULL)), 1ULL);
        err = (err == 0.0) ? quad_err : ulp_up(err + quad_err, 1ULL);
    }

    const f64 two_c = 2.0 * x.c;
    for (usize i = 0; i < MaxSymbols; ++i) {
        res.g[i]     = ae::core::canonical_zero_f64(two_c * x.g[i]);
        const f64 eg = mul_err_bound(two_c, x.g[i], res.g[i]);
        if (eg != 0.0) err = (err == 0.0) ? eg : ulp_up(err + eg, 1ULL);
    }
    const f64 lin_r = (x.r == 0.0 || two_c == 0.0) ? 0.0 : ulp_up(det_abs_f64(two_c) * x.r, 1ULL);
    if (lin_r != 0.0) err = (err == 0.0) ? lin_r : ulp_up(err + lin_r, 1ULL);

    res.r = err;
    const f64 e_exec = exec_round_err_bound(res.range());
    if (e_exec != 0.0) res.r = (res.r == 0.0) ? e_exec : ulp_up(res.r + e_exec, 1ULL);
    if (!res.is_finite()) return AffineForm<MaxSymbols>::unbounded();

    // Enforce mathematical non-negativity invariant: x^2 >= 0 for all real x.
    // Whenever the linearized affine lower bound dips below 0.0, tighten to an exact sound
    // non-negative enclosure [sq_lo, sq_hi] with range().lo >= 0.0 so downstream sqrt(x^2) stays finite.
    const Interval r_lin = res.range();
    if (!r_lin.is_finite()) return AffineForm<MaxSymbols>::unbounded();
    if (r_lin.lo < 0.0) {
        const Interval xrng = x.range();
        if (!xrng.is_finite()) return AffineForm<MaxSymbols>::unbounded();
        const f64 ax_lo   = det_abs_f64(xrng.lo);
        const f64 ax_hi   = det_abs_f64(xrng.hi);
        const f64 max_abs = std::max(ax_lo, ax_hi);
        const f64 min_abs = xrng.contains_zero() ? 0.0 : std::min(ax_lo, ax_hi);
        const f64 sq_lo   = (min_abs == 0.0) ? 0.0 : std::max(0.0, ulp_down(min_abs * min_abs, 1ULL));
        const f64 sq_hi   = (max_abs == 0.0) ? 0.0 : ulp_up(max_abs * max_abs, 2ULL);
        if (!is_finite_f64(sq_hi)) return AffineForm<MaxSymbols>::unbounded();

        AffineForm<MaxSymbols> nn{};
        if (sq_hi == 0.0) {
            return AffineForm<MaxSymbols>::constant(0.0);
        }
        const f64 rad_new = ulp_up(0.5 * (sq_hi - sq_lo), 1ULL);
        const f64 c_new   = (sq_lo == 0.0) ? rad_new : ulp_up(sq_lo + rad_new, 1ULL);
        nn.c = ae::core::canonical_zero_f64(c_new);
        nn.r = rad_new;
        return nn.is_finite() ? nn : AffineForm<MaxSymbols>::unbounded();
    }
    return res;
}

// Sound Reciprocal 1/x with strict 0-inclusion safety guard.
// Uses Chebyshev secant + AM-GM exact lower bound: 1/u + |alpha|*u >= 2*sqrt(|alpha|) for ALL u > 0!
template <usize MaxSymbols>
[[nodiscard]] inline AffineForm<MaxSymbols> affine_recip(const AffineForm<MaxSymbols>& x) noexcept {
    if (!x.is_finite()) return AffineForm<MaxSymbols>::unbounded();
    const Interval rng = x.range();
    if (!rng.is_finite() || rng.contains_zero()) {
        return AffineForm<MaxSymbols>::unbounded();
    }
    if (rng.hi < 0.0) {
        return -affine_recip(-x);
    }
    const f64 a = rng.lo; // strictly > 0
    const f64 b = rng.hi; // >= a > 0
    if (a == b) {
        const f64 inv = 1.0 / a;
        AffineForm<MaxSymbols> res = AffineForm<MaxSymbols>::constant(inv);
        res.r = round_err_bound(inv, 2ULL);
        return res.is_finite() ? res : AffineForm<MaxSymbols>::unbounded();
    }

    const f64 ab = a * b;
    if (!is_finite_f64(ab) || ab == 0.0) {
        // Fallback sound interval enclosure when a*b underflows or overflows
        const f64 inv_lo = ulp_down(1.0 / b, 2ULL);
        const f64 inv_hi = ulp_up(1.0 / a, 2ULL);
        if (!is_finite_f64(inv_lo) || !is_finite_f64(inv_hi)) return AffineForm<MaxSymbols>::unbounded();
        AffineForm<MaxSymbols> res{};
        res.c = 0.5 * inv_lo + 0.5 * inv_hi;
        res.r = ulp_up(std::max(ulp_up(inv_hi - res.c, 1ULL), ulp_up(res.c - inv_lo, 1ULL)), 2ULL);
        return res.is_finite() ? res : AffineForm<MaxSymbols>::unbounded();
    }

    const f64 alpha     = -1.0 / ab; // < 0
    const f64 abs_alpha = -alpha;
    // Convexity of d(u) = 1/u - alpha*u = 1/u + |alpha|*u:
    //   max on [a, b] is attained at endpoints a or b;
    //   global min for all u > 0 is 2*sqrt(|alpha|) by AM-GM!
    const f64 ua = ulp_up(ulp_up(1.0 / a, 1ULL) + ulp_up(abs_alpha * a, 1ULL), 1ULL);
    const f64 ub = ulp_up(ulp_up(1.0 / b, 1ULL) + ulp_up(abs_alpha * b, 1ULL), 1ULL);
    const f64 U  = std::max(ua, ub);
    const f64 L  = ulp_down(2.0 * ulp_down(det_sqrt_f64(abs_alpha), 2ULL), 2ULL);

    const f64 zeta  = 0.5 * U + 0.5 * L;
    const f64 delta = ulp_up(std::max(ulp_up(U - zeta, 1ULL), ulp_up(zeta - L, 1ULL)), 2ULL);

    AffineForm<MaxSymbols> res = x * alpha + zeta;
    if (!res.is_finite() || !is_finite_f64(delta)) return AffineForm<MaxSymbols>::unbounded();
    res.r = (res.r == 0.0) ? delta : ulp_up(res.r + delta, 1ULL);
    return res.is_finite() ? res : AffineForm<MaxSymbols>::unbounded();
}

// Sound Square Root sqrt(x) with domain guard (requires rng.lo >= 0).
// Uses Chebyshev secant + completing-the-square exact global upper bound: sqrt(u) - alpha*u <= 1/(4*alpha)!
template <usize MaxSymbols>
[[nodiscard]] inline AffineForm<MaxSymbols> affine_sqrt(const AffineForm<MaxSymbols>& x) noexcept {
    if (!x.is_finite()) return AffineForm<MaxSymbols>::unbounded();
    const Interval rng = x.range();
    if (!rng.is_finite() || rng.lo < 0.0) {
        return AffineForm<MaxSymbols>::unbounded();
    }
    if (rng.hi == 0.0) {
        return AffineForm<MaxSymbols>::constant(0.0);
    }
    const f64 a  = rng.lo;
    const f64 b  = rng.hi;
    const f64 sa = det_sqrt_f64(a);
    const f64 sb = det_sqrt_f64(b);
    if (a == b) {
        AffineForm<MaxSymbols> res = AffineForm<MaxSymbols>::constant(sa);
        res.r = round_err_bound(sa, 3ULL);
        return res;
    }

    const f64 alpha = 1.0 / (sa + sb); // > 0
    // Concavity of d(u) = sqrt(u) - alpha*u:
    //   min on [a, b] is attained at endpoints a or b;
    //   global max for all u >= 0 is 1 / (4*alpha).
    const f64 la = ulp_down(ulp_down(sa, 2ULL) - ulp_up(alpha * a, 1ULL), 1ULL);
    const f64 lb = ulp_down(ulp_down(sb, 2ULL) - ulp_up(alpha * b, 1ULL), 1ULL);
    const f64 L  = std::min(la, lb);
    const f64 U  = ulp_up(1.0 / ulp_down(4.0 * alpha, 1ULL), 2ULL);

    const f64 zeta  = 0.5 * U + 0.5 * L;
    const f64 delta = ulp_up(std::max(ulp_up(U - zeta, 1ULL), ulp_up(zeta - L, 1ULL)), 2ULL);

    AffineForm<MaxSymbols> res = x * alpha + zeta;
    if (!res.is_finite() || !is_finite_f64(delta)) return AffineForm<MaxSymbols>::unbounded();
    res.r = (res.r == 0.0) ? delta : ulp_up(res.r + delta, 1ULL);
    return res.is_finite() ? res : AffineForm<MaxSymbols>::unbounded();
}

// Certified Affine sin(x) and cos(x) over the certified Cody-Waite domain |x| <= kMaxCertifiedTrigArg.
// Any non-finite or out-of-domain input propagates strictly as unbounded() (NEVER falsely folds to [-1, 1]).
template <usize MaxSymbols>
inline void affine_sincos(const AffineForm<MaxSymbols>& x,
                          AffineForm<MaxSymbols>& out_s,
                          AffineForm<MaxSymbols>& out_c) noexcept {
    if (!x.is_finite()) {
        out_s = AffineForm<MaxSymbols>::unbounded();
        out_c = AffineForm<MaxSymbols>::unbounded();
        return;
    }
    const Interval rng = x.range();
    if (!rng.is_finite() ||
        det_abs_f64(rng.lo) > kMaxCertifiedTrigArg ||
        det_abs_f64(rng.hi) > kMaxCertifiedTrigArg) {
        out_s = AffineForm<MaxSymbols>::unbounded();
        out_c = AffineForm<MaxSymbols>::unbounded();
        return;
    }
    const f64 rad = x.radius();
    if (!is_finite_f64(rad) || rad >= kPiF64) {
        out_s   = AffineForm<MaxSymbols>{};
        out_s.r = 1.0;
        out_c   = AffineForm<MaxSymbols>{};
        out_c.r = 1.0;
        return;
    }
    f64 s0 = 0.0, c0 = 1.0;
    det_sincos_f64(x.c, s0, c0);

    // Conservative bound on det_sincos_f64 approximation error + Lagrange 2nd-order remainder 0.5*rad^2.
    const f64 trig_err = ulp_up(1.0e-13 + det_abs_f64(x.c) * 1.0e-15, 4ULL);
    const f64 rem_quad = (rad == 0.0) ? 0.0 : ulp_up(0.5 * ulp_up(rad * rad, 1ULL), 2ULL);
    const f64 base_err = ulp_up(ulp_up(trig_err + ulp_up(trig_err * rad, 1ULL), 1ULL) + rem_quad, 2ULL);

    out_s   = AffineForm<MaxSymbols>{};
    out_c   = AffineForm<MaxSymbols>{};
    out_s.c = ae::core::canonical_zero_f64(s0);
    out_c.c = ae::core::canonical_zero_f64(c0);

    f64 err_s = base_err;
    f64 err_c = base_err;
    for (usize i = 0; i < MaxSymbols; ++i) {
        out_s.g[i]    = ae::core::canonical_zero_f64(c0 * x.g[i]);
        out_c.g[i]    = ae::core::canonical_zero_f64(-s0 * x.g[i]);
        const f64 es  = mul_err_bound(c0, x.g[i], out_s.g[i]);
        const f64 ec  = mul_err_bound(-s0, x.g[i], out_c.g[i]);
        if (es != 0.0) err_s = ulp_up(err_s + es, 1ULL);
        if (ec != 0.0) err_c = ulp_up(err_c + ec, 1ULL);
    }
    if (x.r > 0.0) {
        err_s = ulp_up(err_s + ulp_up(det_abs_f64(c0) * x.r, 1ULL), 1ULL);
        err_c = ulp_up(err_c + ulp_up(det_abs_f64(s0) * x.r, 1ULL), 1ULL);
    }
    out_s.r = err_s;
    out_c.r = err_c;

    // If Taylor enclosure exceeds [-1, 1] on both sides, tighten to exact sound [-1, 1].
    const Interval rs = out_s.range();
    if (rs.lo < -1.0 && rs.hi > 1.0) {
        out_s   = AffineForm<MaxSymbols>{};
        out_s.r = 1.0;
    }
    const Interval rc = out_c.range();
    if (rc.lo < -1.0 && rc.hi > 1.0) {
        out_c   = AffineForm<MaxSymbols>{};
        out_c.r = 1.0;
    }
}

template <usize MaxSymbols>
[[nodiscard]] inline AffineForm<MaxSymbols> affine_sin(const AffineForm<MaxSymbols>& x) noexcept {
    AffineForm<MaxSymbols> s{}, c{};
    affine_sincos(x, s, c);
    return s;
}

template <usize MaxSymbols>
[[nodiscard]] inline AffineForm<MaxSymbols> affine_cos(const AffineForm<MaxSymbols>& x) noexcept {
    AffineForm<MaxSymbols> s{}, c{};
    affine_sincos(x, s, c);
    return c;
}

// Sound Chebyshev secant enclosure of |u| on [L, H]: preserves 1st-order correlation!
template <usize MaxSymbols>
[[nodiscard]] inline AffineForm<MaxSymbols> affine_abs(const AffineForm<MaxSymbols>& u) noexcept {
    if (!u.is_finite()) return AffineForm<MaxSymbols>::unbounded();
    const Interval rng = u.range();
    if (rng.lo >= 0.0) return u;
    if (rng.hi <= 0.0) return -u;

    const f64 L     = rng.lo; // < 0
    const f64 H     = rng.hi; // > 0
    const f64 span  = H - L;
    const f64 alpha = (H + L) / span; // in (-1, 1)

    // Convexity of d(t) = |t| - alpha*t on [L, H]:
    //   min is 0 at t = 0; max is at endpoints L or H.
    const f64 ul = ulp_up((-L) - ulp_down(alpha * L, 1ULL), 1ULL);
    const f64 uh = ulp_up(H - ulp_down(alpha * H, 1ULL), 1ULL);
    const f64 U  = std::max(0.0, std::max(ul, uh));
    const f64 zeta  = 0.5 * U;
    const f64 delta = ulp_up(std::max(zeta, ulp_up(U - zeta, 1ULL)), 2ULL);

    AffineForm<MaxSymbols> res = u * alpha + zeta;
    if (!res.is_finite() || !is_finite_f64(delta)) return AffineForm<MaxSymbols>::unbounded();
    res.r = (res.r == 0.0) ? delta : ulp_up(res.r + delta, 1ULL);
    return res.is_finite() ? res : AffineForm<MaxSymbols>::unbounded();
}

template <usize MaxSymbols>
[[nodiscard]] inline AffineForm<MaxSymbols> affine_max(const AffineForm<MaxSymbols>& a,
                                                       const AffineForm<MaxSymbols>& b) noexcept {
    if (!a.is_finite() || !b.is_finite()) return AffineForm<MaxSymbols>::unbounded();
    const AffineForm<MaxSymbols> diff = a - b;
    const Interval dr                 = diff.range();
    if (dr.lo >= 0.0) return a;
    if (dr.hi <= 0.0) return b;
    return (a + b) * 0.5 + affine_abs(diff) * 0.5;
}

template <usize MaxSymbols>
[[nodiscard]] inline AffineForm<MaxSymbols> affine_min(const AffineForm<MaxSymbols>& a,
                                                       const AffineForm<MaxSymbols>& b) noexcept {
    if (!a.is_finite() || !b.is_finite()) return AffineForm<MaxSymbols>::unbounded();
    const AffineForm<MaxSymbols> diff = a - b;
    const Interval dr                 = diff.range();
    if (dr.lo >= 0.0) return b;
    if (dr.hi <= 0.0) return a;
    return (a + b) * 0.5 - affine_abs(diff) * 0.5;
}

template <usize MaxSymbols>
[[nodiscard]] inline AffineForm<MaxSymbols> affine_clamp(const AffineForm<MaxSymbols>& x,
                                                         const AffineForm<MaxSymbols>& lo,
                                                         const AffineForm<MaxSymbols>& hi) noexcept {
    return affine_min(affine_max(x, lo), hi);
}

template <usize MaxSymbols>
[[nodiscard]] inline AffineForm<MaxSymbols> affine_clamp(const AffineForm<MaxSymbols>& x, f64 lo, f64 hi) noexcept {
    return affine_min(affine_max(x, AffineForm<MaxSymbols>::constant(lo)), AffineForm<MaxSymbols>::constant(hi));
}

// ============================================================================
// 4. Smear-Guided Branch-and-Prune Continuous Box Prover (`proveContinuousBox`)
// ============================================================================
enum class ProofVerdict : u32 {
    PROVED       = 0u,
    VIOLATED     = 1u,
    UNDETERMINED = 2u,
};

[[nodiscard]] const char* proofVerdictToString(ProofVerdict v) noexcept;

struct ProverBox {
    std::vector<f64> lo;
    std::vector<f64> hi;
    u32              depth = 0u;

    [[nodiscard]] usize dim() const noexcept { return lo.size(); }
    [[nodiscard]] f64   volume() const noexcept {
        if (lo.empty() || lo.size() != hi.size()) return 0.0;
        f64 v = 1.0;
        for (usize i = 0; i < lo.size(); ++i) {
            const f64 w = hi[i] - lo[i];
            if (w <= 0.0) return 0.0;
            v *= w;
        }
        return v;
    }
};

struct OutputConstraint {
    std::string name;
    bool        has_lo       = false;
    f64         lo           = 0.0;
    bool        has_hi       = false;
    f64         hi           = 0.0;
    f64         smear_weight = 1.0;
};

using Affine16 = AffineForm<kDefaultMaxAffineSymbols>;

using PointEvaluatorFn  = std::function<void(const f64* x, usize dim, f64* out, usize out_count)>;
using AffineEvaluatorFn = std::function<void(const Affine16* x, usize dim, Affine16* out, usize out_count)>;

struct ContinuousProofRequest {
    ProverBox                     root_box;
    std::vector<OutputConstraint> constraints;
    PointEvaluatorFn              point_eval;
    AffineEvaluatorFn             affine_eval;
    u32                           max_boxes = 8192u;
};

struct ContinuousProofResult {
    ProofVerdict          verdict                   = ProofVerdict::UNDETERMINED;
    u32                   boxes_evaluated           = 0u;
    u32                   boxes_certified           = 0u;
    u32                   undetermined_boxes        = 0u;
    u32                   max_depth_reached         = 0u;
    f64                   certified_volume_ratio    = 0.0;
    f64                   undetermined_volume_ratio = 1.0;
    std::vector<Interval> certified_enclosure; // Tight outer envelope across all certified boxes
    // Populated when verdict == VIOLATED
    std::vector<f64>      witness_point;
    std::vector<f64>      witness_outputs;
    u32                   violated_constraint_index = 0u;
    // Populated when verdict == UNDETERMINED
    ProverBox             worst_candidate_box;
    std::vector<Interval> worst_candidate_ranges;
    // Cross-compiler 0-bit deterministic 64-bit proof certificate hash (xxh3_64)
    u64                   proof_hash_64 = 0ULL;
};

[[nodiscard]] ContinuousProofResult proveContinuousBox(const ContinuousProofRequest& req);

// ============================================================================
// 5. Built-In Standard Physical/Kinematic Models & JSON Expression Model
// ============================================================================
struct JumpLandingDesign {
    f64 slope_compensation = 1.0;
    f64 bug_bump_strength  = 0.0;
};

struct BuiltinModelInfo {
    std::string                   name;
    std::string                   description;
    std::vector<std::string>      param_names;
    ProverBox                     default_domain;
    std::vector<OutputConstraint> constraints;
    PointEvaluatorFn              point_eval;
    AffineEvaluatorFn             affine_eval;
};

[[nodiscard]] std::vector<std::string> listBuiltinProverModels();
[[nodiscard]] bool                     buildBuiltinProverModel(const std::string& name, BuiltinModelInfo& out);

// Direct helper for the built-in jump-landing-recovery continuous model.
[[nodiscard]] ContinuousProofRequest makeJumpLandingProofRequest(const JumpLandingDesign& design,
                                                                 u32 max_boxes = 8192u);

// Declarative JSON expression AST node for arbitrary user-specified `reify prove --spec <file.json>`.
enum class ExprOp : u32 {
    Const = 0u,
    Var,
    Add,
    Sub,
    Mul,
    Div,
    Neg,
    Square,
    Sqrt,
    Sin,
    Cos,
    Abs,
    Min,
    Max,
    Clamp,
};

struct ExprNode {
    ExprOp                op        = ExprOp::Const;
    f64                   value     = 0.0;
    u32                   var_index = 0u;
    std::vector<ExprNode> children;
};

[[nodiscard]] f64      evalExprPoint(const ExprNode& node, const f64* vars, usize dim) noexcept;
[[nodiscard]] Affine16 evalExprAffine(const ExprNode& node, const Affine16* vars, usize dim) noexcept;

} // namespace ae::verify
