// engine/modules/verify/src/verify/affine_prover.cpp
// Cross-ISA 0-bit ULP-Sound Affine Arithmetic & Smear Branch-and-Prune Prover implementation.
// Strictly ZERO libm calls and ZERO fenv/fesetround usage.

#include "ae/verify/affine_prover.hpp"

#include <algorithm>
#include <array>
#include <bit>
#include <cstdint>
#include <queue>
#include <string>
#include <vector>

namespace ae::verify {

namespace {

inline void appendLeU32(std::vector<ae::core::u8>& buf, u32 v) {
    for (int i = 0; i < 4; ++i) buf.push_back(static_cast<ae::core::u8>((v >> (i * 8)) & 0xFFu));
}

inline void appendLeU64(std::vector<ae::core::u8>& buf, u64 v) {
    for (int i = 0; i < 8; ++i) buf.push_back(static_cast<ae::core::u8>((v >> (i * 8)) & 0xFFULL));
}

inline void appendLeF64(std::vector<ae::core::u8>& buf, f64 v) {
    const f64 c = is_nan_f64(v) ? canonical_qnan_f64() : ae::core::canonical_zero_f64(v);
    appendLeU64(buf, std::bit_cast<u64>(c));
}

inline bool isPointViolation(const std::vector<OutputConstraint>& constraints,
                             const std::vector<f64>& vals,
                             u32& out_first_idx) noexcept {
    for (usize k = 0; k < constraints.size(); ++k) {
        const f64 v = vals[k];
        // NaN signals an undefined / out-of-certified-domain evaluation (e.g. |x| > kMaxCertifiedTrigArg
        // or 0/0): it must NOT be reported as a proven VIOLATED counterexample; the unbounded affine
        // enclosure on the same box will honestly propagate UNDETERMINED.
        if (is_nan_f64(v)) {
            continue;
        }
        if (constraints[k].has_lo && v < constraints[k].lo) {
            out_first_idx = static_cast<u32>(k);
            return true;
        }
        if (constraints[k].has_hi && v > constraints[k].hi) {
            out_first_idx = static_cast<u32>(k);
            return true;
        }
    }
    return false;
}

inline f64 computeOverhangScore(const std::vector<OutputConstraint>& constraints,
                                const std::vector<Interval>& ranges,
                                bool& out_all_certified) noexcept {
    out_all_certified = true;
    f64 score         = 0.0;
    for (usize k = 0; k < constraints.size(); ++k) {
        const Interval& rng = ranges[k];
        const auto&     c   = constraints[k];
        if (!rng.is_finite()) {
            out_all_certified = false;
            return pos_inf_f64();
        }
        const f64 w = (c.smear_weight > 0.0 && is_finite_f64(c.smear_weight)) ? c.smear_weight : 1.0;
        if (c.has_lo && rng.lo < c.lo) {
            out_all_certified = false;
            score += w * (c.lo - rng.lo);
        }
        if (c.has_hi && rng.hi > c.hi) {
            out_all_certified = false;
            score += w * (rng.hi - c.hi);
        }
    }
    return score;
}

struct PendingCandidate {
    ProverBox             box;
    std::vector<Interval> ranges;
    f64                   overhang = 0.0;
    u64                   seq_id   = 0ULL;
    u32                   split_axis = 0u;
};

struct PendingHigherPriority {
    bool operator()(const PendingCandidate& a, const PendingCandidate& b) const noexcept {
        // Max-heap by overhang score; deterministic tie-breaker on smaller seq_id first.
        const bool a_inf = !is_finite_f64(a.overhang);
        const bool b_inf = !is_finite_f64(b.overhang);
        if (a_inf != b_inf) return !a_inf; // non-finite overhang has highest priority
        if (!a_inf && a.overhang != b.overhang) return a.overhang < b.overhang;
        return a.seq_id > b.seq_id;
    }
};

// ============================================================================
// Built-In Model Evaluators
// ============================================================================
void evalJumpLandingPoint(const f64* x, usize /*dim*/, f64* out, usize /*out_count*/,
                          const JumpLandingDesign& dv) noexcept {
    const f64 alpha_rad = x[0];
    const f64 tau       = x[1];
    const f64 v0        = x[2];

    f64 sa = 0.0, ca = 1.0;
    det_sincos_f64(alpha_rad, sa, ca);

    f64 q = 0.45 + 0.06 * tau + 0.04 * (v0 - 6.0) + 0.28 * sa;
    f64 p = 0.10 - 0.03 * tau + 0.05 * (v0 - 6.0) - 0.15 * (1.0 - ca);
    constexpr f64 c_rot = 0.950576;
    constexpr f64 s_rot = 0.133961;
    for (int t = 0; t < 24; ++t) {
        const f64 qn = c_rot * q - s_rot * p;
        const f64 pn = s_rot * q + c_rot * p;
        q            = qn;
        p            = pn;
    }

    const f64 impact_e = (v0 * sa * 0.42) + (0.18 * tau) + 1.5 * q;
    const f64 comp     = dv.slope_compensation * (v0 * sa * 0.42);
    f64       bug_term = 0.0;
    if (dv.bug_bump_strength > 0.0) {
        const f64 da    = alpha_rad - 0.5497787;
        const f64 dt    = tau - 1.80;
        const f64 denom = 1.0 + 900.0 * da * da + 25.0 * dt * dt;
        bug_term        = dv.bug_bump_strength / denom;
    }

    out[0] = 16.85 + 0.45 * (impact_e - comp) + 0.35 * (p - q) + 1.40 * bug_term;
    out[1] = 0.048 - 0.018 * (q * q + p * p) - 0.012 * (impact_e - comp) - 0.08 * bug_term;
}

void evalJumpLandingAffine(const Affine16* x, usize /*dim*/, Affine16* out, usize /*out_count*/,
                           const JumpLandingDesign& dv) noexcept {
    const Affine16& alpha_rad = x[0];
    const Affine16& tau       = x[1];
    const Affine16& v0        = x[2];

    Affine16 sa{}, ca{};
    affine_sincos(alpha_rad, sa, ca);

    Affine16 q = Affine16::constant(0.45) + tau * 0.06 + (v0 - 6.0) * 0.04 + sa * 0.28;
    Affine16 p = Affine16::constant(0.10) - tau * 0.03 + (v0 - 6.0) * 0.05 - (Affine16::constant(1.0) - ca) * 0.15;
    constexpr f64 c_rot = 0.950576;
    constexpr f64 s_rot = 0.133961;
    for (int t = 0; t < 24; ++t) {
        const Affine16 qn = q * c_rot - p * s_rot;
        const Affine16 pn = q * s_rot + p * c_rot;
        q                 = qn;
        p                 = pn;
    }

    const Affine16 v0_sa    = v0 * sa;
    const Affine16 impact_e = v0_sa * 0.42 + tau * 0.18 + q * 1.5;
    const Affine16 comp     = v0_sa * (0.42 * dv.slope_compensation);
    const Affine16 net_imp  = impact_e - comp;

    Affine16 bug_term = Affine16::constant(0.0);
    if (dv.bug_bump_strength > 0.0) {
        const Affine16 da    = alpha_rad - 0.5497787;
        const Affine16 dt    = tau - 1.80;
        const Affine16 denom = Affine16::constant(1.0) + affine_square(da) * 900.0 + affine_square(dt) * 25.0;
        bug_term             = Affine16::constant(dv.bug_bump_strength) / denom;
    }

    out[0] = Affine16::constant(16.85) + net_imp * 0.45 + (p - q) * 0.35 + bug_term * 1.40;
    out[1] = Affine16::constant(0.048) - (affine_square(q) + affine_square(p)) * 0.018
           - net_imp * 0.012 - bug_term * 0.08;
}

void evalProjectilePoint(const f64* x, usize /*dim*/, f64* out, usize /*out_count*/) noexcept {
    // x[0]=launch angle (rad), x[1]=speed (m/s), x[2]=gravity (m/s^2)
    f64 s = 0.0, c = 1.0;
    det_sincos_f64(x[0], s, c);
    const f64 vx = x[1] * c;
    const f64 vy = x[1] * s;
    const f64 g  = x[2];
    const f64 t_wall = 4.0 / vx;
    const f64 y_wall = 1.0 + vy * t_wall - 0.5 * g * t_wall * t_wall;
    const f64 range_m = (2.0 * vx * vy) / g;
    out[0] = y_wall - 1.25; // clearance over 1.25 m barrier at x = 4.0 m
    out[1] = range_m;       // horizontal landing range in m
}

void evalProjectileAffine(const Affine16* x, usize /*dim*/, Affine16* out, usize /*out_count*/) noexcept {
    Affine16 s{}, c{};
    affine_sincos(x[0], s, c);
    const Affine16 vx     = x[1] * c;
    const Affine16 vy     = x[1] * s;
    const Affine16& g     = x[2];
    const Affine16 t_wall = Affine16::constant(4.0) / vx;
    const Affine16 y_wall = Affine16::constant(1.0) + vy * t_wall - (g * affine_square(t_wall)) * 0.5;
    const Affine16 range_m = ((vx * vy) * 2.0) / g;
    out[0] = y_wall - 1.25;
    out[1] = range_m;
}

void evalSpringDamperPoint(const f64* x, usize /*dim*/, f64* out, usize /*out_count*/) noexcept {
    // x[0]=initial displacement, x[1]=stiffness k, x[2]=damping c
    f64 pos = x[0];
    f64 vel = 0.0;
    const f64 k  = x[1];
    const f64 c  = x[2];
    constexpr f64 dt = 1.0 / 60.0;
    f64 max_abs = det_abs_f64(pos);
    for (int t = 0; t < 16; ++t) {
        const f64 acc = -k * pos - c * vel;
        vel += acc * dt;
        pos += vel * dt;
        max_abs = std::max(max_abs, det_abs_f64(pos));
    }
    const f64 energy = 0.5 * k * pos * pos + 0.5 * vel * vel;
    out[0] = max_abs;
    out[1] = det_sqrt_f64(std::max(0.0, energy));
}

void evalSpringDamperAffine(const Affine16* x, usize /*dim*/, Affine16* out, usize /*out_count*/) noexcept {
    Affine16 pos = x[0];
    Affine16 vel = Affine16::constant(0.0);
    const Affine16& k = x[1];
    const Affine16& c = x[2];
    constexpr f64 dt = 1.0 / 60.0;
    Affine16 max_abs = affine_abs(pos);
    for (int t = 0; t < 16; ++t) {
        const Affine16 acc = -(k * pos) - (c * vel);
        vel = vel + acc * dt;
        pos = pos + vel * dt;
        max_abs = affine_max(max_abs, affine_abs(pos));
    }
    const Affine16 energy = (k * affine_square(pos)) * 0.5 + affine_square(vel) * 0.5;
    out[0] = max_abs;
    out[1] = affine_sqrt(affine_max(energy, Affine16::constant(0.0)));
}

} // namespace

// ============================================================================
// Zero-libm Deterministic f64 sqrt & sincos
// ============================================================================
f64 det_sqrt_f64(f64 x) noexcept {
    if (is_nan_f64(x) || x < 0.0) return canonical_qnan_f64();
    if (x == 0.0) return 0.0;
    if (!is_finite_f64(x)) return pos_inf_f64();

    // Normalize subnormals so the initial IEEE-754 bit seed is strictly accurate for all positive f64.
    constexpr f64 kMinNormal   = 0x1.0p-1022;
    constexpr f64 kScaleUp     = 0x1.0p+54;
    constexpr f64 kScaleDown   = 0x1.0p-27;
    bool          was_subnorm  = false;
    if (x < kMinNormal) {
        x *= kScaleUp;
        was_subnorm = true;
    }

    const u64 bits = std::bit_cast<u64>(x);
    f64       y    = std::bit_cast<f64>((bits >> 1u) + (0x3FF0000000000000ULL >> 1u));
    // 7 Newton-Raphson steps converge quadratically from ~7 bits to full 53-bit IEEE-754 precision.
    for (int i = 0; i < 7; ++i) {
        y = 0.5 * (y + x / y);
    }
    if (was_subnorm) {
        y *= kScaleDown;
    }
    return y;
}

void det_sincos_f64(f64 x, f64& out_s, f64& out_c) noexcept {
    // Reject non-finite inputs and inputs outside the certified Cody-Waite domain BEFORE any i64 cast
    // (guarantees zero int64_t overflow/UB and zero mantissa collapse).
    if (!is_finite_f64(x) || det_abs_f64(x) > kMaxCertifiedTrigArg) {
        out_s = canonical_qnan_f64();
        out_c = canonical_qnan_f64();
        return;
    }
    if (x == 0.0) {
        out_s = 0.0;
        out_c = 1.0;
        return;
    }

    // 3-part exact hex-float Cody-Waite split of pi/2 (109 bits total precision).
    // kHalfPi1 and kHalfPi2 each have <= 29 significant bits so q * kHalfPi1 and q * kHalfPi2
    // are 100% exact in IEEE-754 f64 for all |q| <= 2^21 + 1 < 2^24 (|x| <= kMaxCertifiedTrigArg).
    constexpr f64 kInvHalfPi = 0.636619772367581343075535053490057448;
    constexpr f64 kHalfPi1   = 0x1.921fb54p+0;
    constexpr f64 kHalfPi2   = 0x1.10b461p-30;
    constexpr f64 kHalfPi3   = 0x1.a62633145c07p-58;

    const i64 q  = det_round_f64_to_i64(x * kInvHalfPi);
    const f64 qf = static_cast<f64>(q);
    const f64 r  = ((x - qf * kHalfPi1) - qf * kHalfPi2) - qf * kHalfPi3;
    const f64 r2 = r * r;

    // Degree-15 sin(r) and degree-16 cos(r) Horner polynomials on |r| <= pi/4 (truncation err < 5e-17).
    const f64 sp = r * (1.0 + r2 * (-1.0 / 6.0
                            + r2 * (1.0 / 120.0
                            + r2 * (-1.0 / 5040.0
                            + r2 * (1.0 / 362880.0
                            + r2 * (-1.0 / 39916800.0
                            + r2 * (1.0 / 6227020800.0
                            + r2 * (-1.0 / 1307674368000.0))))))));

    const f64 cp = 1.0 + r2 * (-0.5
                       + r2 * (1.0 / 24.0
                       + r2 * (-1.0 / 720.0
                       + r2 * (1.0 / 40320.0
                       + r2 * (-1.0 / 3628800.0
                       + r2 * (1.0 / 479001600.0
                       + r2 * (-1.0 / 87178291200.0
                       + r2 * (1.0 / 20922789888000.0))))))));

    const u32 quad = static_cast<u32>(q) & 3u;
    switch (quad) {
        case 0u:
            out_s = sp;
            out_c = cp;
            break;
        case 1u:
            out_s = cp;
            out_c = -sp;
            break;
        case 2u:
            out_s = -sp;
            out_c = -cp;
            break;
        default:
            out_s = -cp;
            out_c = sp;
            break;
    }
    out_s = ae::core::canonical_zero_f64(out_s);
    out_c = ae::core::canonical_zero_f64(out_c);
}

f64 det_sin_f64(f64 x) noexcept {
    f64 s = 0.0, c = 1.0;
    det_sincos_f64(x, s, c);
    return s;
}

f64 det_cos_f64(f64 x) noexcept {
    f64 s = 0.0, c = 1.0;
    det_sincos_f64(x, s, c);
    return c;
}

const char* proofVerdictToString(ProofVerdict v) noexcept {
    switch (v) {
        case ProofVerdict::PROVED:       return "PROVED";
        case ProofVerdict::VIOLATED:     return "VIOLATED";
        case ProofVerdict::UNDETERMINED: return "UNDETERMINED";
    }
    return "UNDETERMINED";
}

// ============================================================================
// Smear-Guided Branch-and-Prune Continuous Box Prover
// ============================================================================
ContinuousProofResult proveContinuousBox(const ContinuousProofRequest& req) {
    ContinuousProofResult res{};
    const usize dim   = req.root_box.dim();
    const usize n_out = req.constraints.size();

    if (dim == 0u || dim > kDefaultMaxAffineSymbols || req.root_box.hi.size() != dim ||
        n_out == 0u || n_out > kMaxProverOutputs || !req.point_eval || !req.affine_eval ||
        req.max_boxes == 0u) {
        res.verdict                   = ProofVerdict::UNDETERMINED;
        res.certified_volume_ratio    = 0.0;
        res.undetermined_volume_ratio = 1.0;
        res.worst_candidate_box       = req.root_box;
        return res;
    }

    for (usize i = 0; i < dim; ++i) {
        if (!is_finite_f64(req.root_box.lo[i]) || !is_finite_f64(req.root_box.hi[i]) ||
            req.root_box.lo[i] > req.root_box.hi[i]) {
            res.verdict                   = ProofVerdict::UNDETERMINED;
            res.certified_volume_ratio    = 0.0;
            res.undetermined_volume_ratio = 1.0;
            res.worst_candidate_box       = req.root_box;
            return res;
        }
    }

    // Reject NaN / non-finite / inverted / empty constraint bounds so NaN thresholds can NEVER prove safe.
    for (usize k = 0; k < n_out; ++k) {
        const auto& c = req.constraints[k];
        const bool bad_sense  = (!c.has_lo && !c.has_hi);
        const bool bad_lo     = (c.has_lo && !is_finite_f64(c.lo));
        const bool bad_hi     = (c.has_hi && !is_finite_f64(c.hi));
        const bool bad_order  = (c.has_lo && c.has_hi && c.lo > c.hi);
        const bool bad_weight = is_nan_f64(c.smear_weight);
        if (bad_sense || bad_lo || bad_hi || bad_order || bad_weight) {
            res.verdict                   = ProofVerdict::UNDETERMINED;
            res.certified_volume_ratio    = 0.0;
            res.undetermined_volume_ratio = 1.0;
            res.worst_candidate_box       = req.root_box;
            return res;
        }
    }

    // Track normalized volume over non-degenerate axes so zero-width axes (point parameters) still compute valid ratios.
    std::vector<f64> root_widths(dim, 0.0);
    for (usize i = 0; i < dim; ++i) {
        root_widths[i] = req.root_box.hi[i] - req.root_box.lo[i];
    }
    auto boxNormVolume = [&](const ProverBox& b) noexcept -> f64 {
        f64 v = 1.0;
        for (usize i = 0; i < dim; ++i) {
            if (root_widths[i] > 0.0) {
                v *= (b.hi[i] - b.lo[i]) / root_widths[i];
            }
        }
        return v;
    };

    res.certified_enclosure.assign(n_out, Interval{pos_inf_f64(), neg_inf_f64()});

    std::vector<ae::core::u8> hash_stream;
    hash_stream.reserve(512u);

    // Bind root box bounds and every constraint sense + threshold into proof_hash_64.
    appendLeU32(hash_stream, static_cast<u32>(dim));
    for (usize i = 0; i < dim; ++i) {
        appendLeF64(hash_stream, req.root_box.lo[i]);
        appendLeF64(hash_stream, req.root_box.hi[i]);
    }
    appendLeU32(hash_stream, static_cast<u32>(n_out));
    for (usize k = 0; k < n_out; ++k) {
        const auto& c = req.constraints[k];
        const u32 sense = (c.has_lo ? 1u : 0u) | (c.has_hi ? 2u : 0u);
        appendLeU32(hash_stream, sense);
        if (c.has_lo) appendLeF64(hash_stream, c.lo);
        if (c.has_hi) appendLeF64(hash_stream, c.hi);
    }

    std::vector<f64>      mid(dim, 0.0);
    std::vector<f64>      pt_out(n_out, 0.0);
    std::array<Affine16, kDefaultMaxAffineSymbols> a_in{};
    std::array<Affine16, kMaxProverOutputs>        a_out{};

    std::priority_queue<PendingCandidate, std::vector<PendingCandidate>, PendingHigherPriority> pq;
    std::vector<PendingCandidate> unsplit_undetermined;
    u64                           next_seq = 0ULL;
    f64                           certified_norm_vol = 0.0;

    // Helper: evaluate a single box (point check + affine enclosure + smear axis selection).
    // Returns: 0 = certified safe, 1 = violated (witness recorded), 2 = undecided (candidate filled).
    auto evaluateBox = [&](const ProverBox& box, PendingCandidate& out_cand) -> int {
        ++res.boxes_evaluated;
        if (box.depth > res.max_depth_reached) res.max_depth_reached = box.depth;

        for (usize i = 0; i < dim; ++i) {
            mid[i] = 0.5 * box.lo[i] + 0.5 * box.hi[i];
        }
        req.point_eval(mid.data(), dim, pt_out.data(), n_out);

        u32 viol_idx = 0u;
        if (isPointViolation(req.constraints, pt_out, viol_idx)) {
            res.verdict                   = ProofVerdict::VIOLATED;
            res.witness_point             = mid;
            res.witness_outputs           = pt_out;
            res.violated_constraint_index = viol_idx;
            appendLeU32(hash_stream, 0x56494F4Cu); // 'VIOL'
            appendLeU32(hash_stream, viol_idx);
            for (f64 v : mid) appendLeF64(hash_stream, v);
            for (f64 v : pt_out) appendLeF64(hash_stream, v);
            return 1;
        }

        for (usize i = 0; i < dim; ++i) {
            a_in[i] = Affine16::from_interval(box.lo[i], box.hi[i], i);
        }
        req.affine_eval(a_in.data(), dim, a_out.data(), n_out);

        std::vector<Interval> ranges(n_out);
        for (usize k = 0; k < n_out; ++k) {
            ranges[k] = a_out[k].range();
        }

        bool      all_certified = false;
        const f64 overhang      = computeOverhangScore(req.constraints, ranges, all_certified);

        if (all_certified) {
            ++res.boxes_certified;
            certified_norm_vol += boxNormVolume(box);
            for (usize k = 0; k < n_out; ++k) {
                res.certified_enclosure[k].lo = std::min(res.certified_enclosure[k].lo, ranges[k].lo);
                res.certified_enclosure[k].hi = std::max(res.certified_enclosure[k].hi, ranges[k].hi);
                appendLeF64(hash_stream, ranges[k].lo);
                appendLeF64(hash_stream, ranges[k].hi);
            }
            return 0;
        }

        // Smear-guided axis selection: combine linear sensitivity |g_i| with nonlinear remainder attribution
        // (0.5 * r * (nw_i / max_nw)) so 2nd-order stationary axes (where |g_i| == 0, e.g. x^2 or sin^2+cos^2)
        // are bisected cleanly as soon as they become relatively wider than linear axes.
        u32 best_axis  = static_cast<u32>(dim);
        f64 best_smear = -1.0;

        f64 max_nw = 0.0;
        for (usize i = 0; i < dim; ++i) {
            const f64 m = 0.5 * box.lo[i] + 0.5 * box.hi[i];
            if (!(m > box.lo[i] && m < box.hi[i])) continue;
            const f64 nw = (root_widths[i] > 0.0) ? ((box.hi[i] - box.lo[i]) / root_widths[i]) : 0.0;
            if (nw > max_nw) max_nw = nw;
        }

        for (usize i = 0; i < dim; ++i) {
            const f64 m = 0.5 * box.lo[i] + 0.5 * box.hi[i];
            if (!(m > box.lo[i] && m < box.hi[i])) continue; // Cannot subdivide further in f64

            const f64 nw    = (root_widths[i] > 0.0) ? ((box.hi[i] - box.lo[i]) / root_widths[i]) : 0.0;
            const f64 rel_w = (max_nw > 0.0) ? (nw / max_nw) : 0.0;
            f64       sm    = 0.0;
            for (usize k = 0; k < n_out; ++k) {
                const auto& c    = req.constraints[k];
                const bool  viol = !ranges[k].is_finite()
                                || (c.has_lo && ranges[k].lo < c.lo)
                                || (c.has_hi && ranges[k].hi > c.hi);
                if (!viol || !a_out[k].is_finite()) continue;
                const f64 w = (c.smear_weight > 0.0 && is_finite_f64(c.smear_weight)) ? c.smear_weight : 1.0;
                sm += w * (det_abs_f64(a_out[k].g[i]) + 0.5 * a_out[k].r * rel_w);
            }
            if (sm > best_smear) {
                best_smear = sm;
                best_axis  = static_cast<u32>(i);
            }
        }

        // Fallback to widest normalized splittable axis if all smears are zero (e.g. non-finite or flat plateau).
        if (best_axis >= dim || best_smear <= 0.0) {
            f64 best_nw = -1.0;
            for (usize i = 0; i < dim; ++i) {
                const f64 m = 0.5 * box.lo[i] + 0.5 * box.hi[i];
                if (!(m > box.lo[i] && m < box.hi[i])) continue;
                const f64 nw = (root_widths[i] > 0.0) ? ((box.hi[i] - box.lo[i]) / root_widths[i]) : 0.0;
                if (nw > best_nw) {
                    best_nw   = nw;
                    best_axis = static_cast<u32>(i);
                }
            }
        }

        out_cand.box        = box;
        out_cand.ranges     = std::move(ranges);
        out_cand.overhang   = overhang;
        out_cand.seq_id     = next_seq++;
        out_cand.split_axis = best_axis;
        return 2;
    };

    // Evaluate root box first.
    {
        PendingCandidate root_cand{};
        const int        rc = evaluateBox(req.root_box, root_cand);
        if (rc == 2) {
            if (root_cand.split_axis < dim) {
                pq.push(std::move(root_cand));
            } else {
                unsplit_undetermined.push_back(std::move(root_cand));
            }
        }
    }

    // Smear-guided Branch-and-Prune loop bounded strictly by req.max_boxes.
    while (res.verdict != ProofVerdict::VIOLATED && !pq.empty() && res.boxes_evaluated < req.max_boxes) {
        PendingCandidate cur = pq.top();
        pq.pop();

        const u32 axis = cur.split_axis;
        const f64 m    = 0.5 * cur.box.lo[axis] + 0.5 * cur.box.hi[axis];

        ProverBox left  = cur.box;
        ProverBox right = cur.box;
        left.hi[axis]   = m;
        left.depth      = cur.box.depth + 1u;
        right.lo[axis]  = m;
        right.depth     = cur.box.depth + 1u;

        // Evaluate left child
        {
            PendingCandidate lc{};
            const int        rc = evaluateBox(left, lc);
            if (rc == 1) break;
            if (rc == 2) {
                if (lc.split_axis < dim) pq.push(std::move(lc));
                else unsplit_undetermined.push_back(std::move(lc));
            }
        }

        // If budget reached before evaluating right child, keep right child as undetermined!
        if (res.boxes_evaluated >= req.max_boxes) {
            PendingCandidate rc_pending{};
            rc_pending.box        = std::move(right);
            rc_pending.ranges     = cur.ranges;
            rc_pending.overhang   = cur.overhang;
            rc_pending.seq_id     = next_seq++;
            rc_pending.split_axis = axis;
            pq.push(std::move(rc_pending));
            break;
        }

        // Evaluate right child
        {
            PendingCandidate rc_cand{};
            const int        rc = evaluateBox(right, rc_cand);
            if (rc == 1) break;
            if (rc == 2) {
                if (rc_cand.split_axis < dim) pq.push(std::move(rc_cand));
                else unsplit_undetermined.push_back(std::move(rc_cand));
            }
        }
    }

    if (res.verdict == ProofVerdict::VIOLATED) {
        res.certified_volume_ratio    = std::clamp(certified_norm_vol, 0.0, 1.0);
        res.undetermined_boxes        = static_cast<u32>(pq.size() + unsplit_undetermined.size());
        res.undetermined_volume_ratio = std::max(0.0, 1.0 - res.certified_volume_ratio);
    } else if (pq.empty() && unsplit_undetermined.empty()) {
        res.verdict                   = ProofVerdict::PROVED;
        res.certified_volume_ratio    = 1.0;
        res.undetermined_volume_ratio = 0.0;
        res.undetermined_boxes        = 0u;
    } else {
        res.verdict            = ProofVerdict::UNDETERMINED;
        res.undetermined_boxes = static_cast<u32>(pq.size() + unsplit_undetermined.size());

        f64  rem_norm_vol = 0.0;
        bool have_worst   = false;
        f64  worst_oh     = -1.0;

        auto considerCandidate = [&](const PendingCandidate& c) {
            rem_norm_vol += boxNormVolume(c.box);
            const bool c_inf = !is_finite_f64(c.overhang);
            const bool w_inf = have_worst && !is_finite_f64(worst_oh);
            if (!have_worst || (c_inf && !w_inf) || (!w_inf && !c_inf && c.overhang > worst_oh)) {
                have_worst                = true;
                worst_oh                  = c.overhang;
                res.worst_candidate_box   = c.box;
                res.worst_candidate_ranges = c.ranges;
            }
        };

        while (!pq.empty()) {
            considerCandidate(pq.top());
            pq.pop();
        }
        for (const auto& c : unsplit_undetermined) {
            considerCandidate(c);
        }

        res.certified_volume_ratio    = std::clamp(certified_norm_vol, 0.0, 1.0);
        res.undetermined_volume_ratio = std::clamp(rem_norm_vol, 0.0, 1.0);

        appendLeU32(hash_stream, 0x554E4445u); // 'UNDE'
        for (f64 v : res.worst_candidate_box.lo) appendLeF64(hash_stream, v);
        for (f64 v : res.worst_candidate_box.hi) appendLeF64(hash_stream, v);
        for (const auto& r : res.worst_candidate_ranges) {
            appendLeF64(hash_stream, r.lo);
            appendLeF64(hash_stream, r.hi);
        }
    }

    if (res.boxes_certified == 0u) {
        res.certified_enclosure.clear();
    }

    appendLeU32(hash_stream, static_cast<u32>(res.verdict));
    appendLeU32(hash_stream, res.boxes_evaluated);
    appendLeU32(hash_stream, res.boxes_certified);
    appendLeU32(hash_stream, res.undetermined_boxes);
    appendLeU32(hash_stream, res.max_depth_reached);
    res.proof_hash_64 = ae::core::xxh3_64(hash_stream.data(), hash_stream.size(), 0xAFF14E0000000002ULL);
    return res;
}

// ============================================================================
// Built-In Standard Models
// ============================================================================
ContinuousProofRequest makeJumpLandingProofRequest(const JumpLandingDesign& design, u32 max_boxes) {
    ContinuousProofRequest req{};
    req.root_box.lo = {0.0, 0.0, 5.8};
    req.root_box.hi = {35.0 * kDeg2RadF64, 2.0, 6.2};
    req.constraints = {
        OutputConstraint{"recovery_ticks", true, 16.0, true, 18.0, 1.0},
        OutputConstraint{"terrain_clearance_m", true, 0.0, false, 0.0, 25.0},
    };
    req.point_eval = [design](const f64* x, usize d, f64* out, usize n) {
        evalJumpLandingPoint(x, d, out, n, design);
    };
    req.affine_eval = [design](const Affine16* x, usize d, Affine16* out, usize n) {
        evalJumpLandingAffine(x, d, out, n, design);
    };
    req.max_boxes = max_boxes;
    return req;
}

std::vector<std::string> listBuiltinProverModels() {
    return {
        "jump_landing_safe",
        "jump_landing_corner_defect",
        "projectile_clearance",
        "spring_damper_stability",
    };
}

bool buildBuiltinProverModel(const std::string& name, BuiltinModelInfo& out) {
    out = BuiltinModelInfo{};
    if (name == "jump_landing_safe" || name == "jump_landing_corner_defect") {
        const bool              buggy = (name == "jump_landing_corner_defect");
        const JumpLandingDesign dv{1.0, buggy ? 1.15 : 0.0};
        const auto              req = makeJumpLandingProofRequest(dv);
        out.name           = name;
        out.description    = buggy
            ? "24-tick coupled jump-landing recovery model with localized corner defect near alpha=31.5 deg, tau=1.8"
            : "24-tick coupled jump-landing recovery model with exact slope compensation (proves safe in 1 box)";
        out.param_names    = {"alpha_rad", "tau_ticks", "v0_mps"};
        out.default_domain = req.root_box;
        out.constraints    = req.constraints;
        out.point_eval     = req.point_eval;
        out.affine_eval    = req.affine_eval;
        return true;
    }
    if (name == "projectile_clearance") {
        out.name           = name;
        out.description    = "Ballistic arc clearance over 1.25 m barrier at x=4.0 m and landing range envelope";
        out.param_names    = {"launch_angle_rad", "launch_speed_mps", "gravity_mps2"};
        out.default_domain = ProverBox{{38.0 * kDeg2RadF64, 9.8, 9.75}, {46.0 * kDeg2RadF64, 10.4, 9.85}, 0u};
        out.constraints    = {
            OutputConstraint{"barrier_clearance_m", true, 0.0, false, 0.0, 5.0},
            OutputConstraint{"landing_range_m", true, 8.0, true, 12.0, 1.0},
        };
        out.point_eval  = evalProjectilePoint;
        out.affine_eval = evalProjectileAffine;
        return true;
    }
    if (name == "spring_damper_stability") {
        out.name           = name;
        out.description    = "16-tick coupled damped spring overshoot and RMS mechanical energy enclosure";
        out.param_names    = {"x0_m", "stiffness_k", "damping_c"};
        out.default_domain = ProverBox{{0.8, 18.0, 4.5}, {1.2, 22.0, 5.5}, 0u};
        out.constraints    = {
            OutputConstraint{"max_abs_displacement_m", true, 0.0, true, 1.25, 2.0},
            OutputConstraint{"rms_energy_sqrt", true, 0.0, true, 4.5, 1.0},
        };
        out.point_eval  = evalSpringDamperPoint;
        out.affine_eval = evalSpringDamperAffine;
        return true;
    }
    return false;
}

// ============================================================================
// Declarative Expression AST Evaluators (Point & Sound Affine)
// ============================================================================
f64 evalExprPoint(const ExprNode& node, const f64* vars, usize dim) noexcept {
    switch (node.op) {
        case ExprOp::Const:
            return node.value;
        case ExprOp::Var:
            return (node.var_index < dim) ? vars[node.var_index] : canonical_qnan_f64();
        case ExprOp::Add:
            return (node.children.size() == 2u)
                ? (evalExprPoint(node.children[0], vars, dim) + evalExprPoint(node.children[1], vars, dim))
                : canonical_qnan_f64();
        case ExprOp::Sub:
            return (node.children.size() == 2u)
                ? (evalExprPoint(node.children[0], vars, dim) - evalExprPoint(node.children[1], vars, dim))
                : canonical_qnan_f64();
        case ExprOp::Mul:
            return (node.children.size() == 2u)
                ? (evalExprPoint(node.children[0], vars, dim) * evalExprPoint(node.children[1], vars, dim))
                : canonical_qnan_f64();
        case ExprOp::Div: {
            if (node.children.size() != 2u) return canonical_qnan_f64();
            const f64 num = evalExprPoint(node.children[0], vars, dim);
            const f64 den = evalExprPoint(node.children[1], vars, dim);
            if (den == 0.0) return canonical_qnan_f64();
            return num / den;
        }
        case ExprOp::Neg:
            return (node.children.size() == 1u) ? -evalExprPoint(node.children[0], vars, dim) : canonical_qnan_f64();
        case ExprOp::Square: {
            if (node.children.size() != 1u) return canonical_qnan_f64();
            const f64 v = evalExprPoint(node.children[0], vars, dim);
            return v * v;
        }
        case ExprOp::Sqrt:
            return (node.children.size() == 1u) ? det_sqrt_f64(evalExprPoint(node.children[0], vars, dim))
                                                : canonical_qnan_f64();
        case ExprOp::Sin:
            return (node.children.size() == 1u) ? det_sin_f64(evalExprPoint(node.children[0], vars, dim))
                                                : canonical_qnan_f64();
        case ExprOp::Cos:
            return (node.children.size() == 1u) ? det_cos_f64(evalExprPoint(node.children[0], vars, dim))
                                                : canonical_qnan_f64();
        case ExprOp::Abs:
            return (node.children.size() == 1u) ? det_abs_f64(evalExprPoint(node.children[0], vars, dim))
                                                : canonical_qnan_f64();
        case ExprOp::Min:
            return (node.children.size() == 2u)
                ? std::min(evalExprPoint(node.children[0], vars, dim), evalExprPoint(node.children[1], vars, dim))
                : canonical_qnan_f64();
        case ExprOp::Max:
            return (node.children.size() == 2u)
                ? std::max(evalExprPoint(node.children[0], vars, dim), evalExprPoint(node.children[1], vars, dim))
                : canonical_qnan_f64();
        case ExprOp::Clamp: {
            if (node.children.size() != 3u) return canonical_qnan_f64();
            const f64 x  = evalExprPoint(node.children[0], vars, dim);
            const f64 lo = evalExprPoint(node.children[1], vars, dim);
            const f64 hi = evalExprPoint(node.children[2], vars, dim);
            return std::min(std::max(x, lo), hi);
        }
    }
    return canonical_qnan_f64();
}

Affine16 evalExprAffine(const ExprNode& node, const Affine16* vars, usize dim) noexcept {
    switch (node.op) {
        case ExprOp::Const:
            return Affine16::constant(node.value);
        case ExprOp::Var:
            return (node.var_index < dim) ? vars[node.var_index] : Affine16::unbounded();
        case ExprOp::Add:
            return (node.children.size() == 2u)
                ? (evalExprAffine(node.children[0], vars, dim) + evalExprAffine(node.children[1], vars, dim))
                : Affine16::unbounded();
        case ExprOp::Sub:
            return (node.children.size() == 2u)
                ? (evalExprAffine(node.children[0], vars, dim) - evalExprAffine(node.children[1], vars, dim))
                : Affine16::unbounded();
        case ExprOp::Mul:
            return (node.children.size() == 2u)
                ? (evalExprAffine(node.children[0], vars, dim) * evalExprAffine(node.children[1], vars, dim))
                : Affine16::unbounded();
        case ExprOp::Div:
            return (node.children.size() == 2u)
                ? (evalExprAffine(node.children[0], vars, dim) / evalExprAffine(node.children[1], vars, dim))
                : Affine16::unbounded();
        case ExprOp::Neg:
            return (node.children.size() == 1u) ? -evalExprAffine(node.children[0], vars, dim) : Affine16::unbounded();
        case ExprOp::Square:
            return (node.children.size() == 1u) ? affine_square(evalExprAffine(node.children[0], vars, dim))
                                                : Affine16::unbounded();
        case ExprOp::Sqrt:
            return (node.children.size() == 1u) ? affine_sqrt(evalExprAffine(node.children[0], vars, dim))
                                                : Affine16::unbounded();
        case ExprOp::Sin:
            return (node.children.size() == 1u) ? affine_sin(evalExprAffine(node.children[0], vars, dim))
                                                : Affine16::unbounded();
        case ExprOp::Cos:
            return (node.children.size() == 1u) ? affine_cos(evalExprAffine(node.children[0], vars, dim))
                                                : Affine16::unbounded();
        case ExprOp::Abs:
            return (node.children.size() == 1u) ? affine_abs(evalExprAffine(node.children[0], vars, dim))
                                                : Affine16::unbounded();
        case ExprOp::Min:
            return (node.children.size() == 2u)
                ? affine_min(evalExprAffine(node.children[0], vars, dim), evalExprAffine(node.children[1], vars, dim))
                : Affine16::unbounded();
        case ExprOp::Max:
            return (node.children.size() == 2u)
                ? affine_max(evalExprAffine(node.children[0], vars, dim), evalExprAffine(node.children[1], vars, dim))
                : Affine16::unbounded();
        case ExprOp::Clamp:
            return (node.children.size() == 3u)
                ? affine_clamp(evalExprAffine(node.children[0], vars, dim),
                               evalExprAffine(node.children[1], vars, dim),
                               evalExprAffine(node.children[2], vars, dim))
                : Affine16::unbounded();
    }
    return Affine16::unbounded();
}

} // namespace ae::verify
