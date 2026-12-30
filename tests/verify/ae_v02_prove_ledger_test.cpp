// tests/verify/ae_v02_prove_ledger_test.cpp
// Stage 1 Worker D (omega-v02-prove-ledger) Exit-Gate Verification Suite:
//   1. 100,000 random-sample soundness audit of ULP AffineForm<MaxSymbols> operations (0 violations allowed)
//   2. Smear Branch-and-Prune Prover (`proveContinuousBox`): 1-box PROVED, corner-defect VIOLATED, honest UNDETERMINED
//   3. SpacetimeLedger: lossless RLE-0 + overflow-escape round-trip (INT32_MIN..INT32_MAX, error == 0),
//      bit-parallel Onset + EventuallyWindow 100% match vs brute-force oracle across edge Delta values,
//      O(1) prefix-sum sensitivity over 1,048,576 universe-ticks, sibling bifurcation & column mask discovery,
//      binary AELG0001 persistence + tamper rejection
//   4. End-to-end `reify prove` and `reify query-causal` CLI registration & 0-bit deterministic JSON digests

#include "ae/core/hash.hpp"
#include "ae/json.hpp"
#include "ae/verify.hpp"
#include "ae/verify/affine_prover.hpp"
#include "ae/verify/spacetime_ledger.hpp"

#include <algorithm>
#include <array>
#include <bit>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <limits>
#include <sstream>
#include <string>
#include <vector>

#if !defined(_WIN32)
#include <sys/wait.h>
#include <unistd.h>
#endif

namespace fs = std::filesystem;
using namespace ae::verify;

namespace {

void require(bool cond, const std::string& msg) {
    if (!cond) {
        std::cerr << "[V02_PROVE_LEDGER][FAIL] " << msg << "\n";
        std::exit(1);
    }
}

u64 splitmix64(u64& state) noexcept {
    u64 z = (state += 0x9E3779B97F4A7C15ULL);
    z     = (z ^ (z >> 30u)) * 0xBF58476D1CE4E5B9ULL;
    z     = (z ^ (z >> 27u)) * 0x94D049BB133111EBULL;
    return z ^ (z >> 31u);
}

f64 nextUnit(u64& rng) noexcept {
    return static_cast<f64>(splitmix64(rng) >> 11u) * (1.0 / 9007199254740992.0);
}

f64 nextRange(u64& rng, f64 lo, f64 hi) noexcept {
    return lo + (hi - lo) * nextUnit(rng);
}

struct ProcResult {
    int         exit_code = -1;
    std::string stdout_str;
    std::string stderr_str;
};

ProcResult runProcess(const std::vector<std::string>& args) {
    ProcResult r{};
#if defined(_WIN32)
    (void)args;
    require(false, "POSIX process execution required");
#else
    int out_pipe[2]{-1, -1};
    int err_pipe[2]{-1, -1};
    require(pipe(out_pipe) == 0 && pipe(err_pipe) == 0, "pipe() failed");
    const pid_t pid = fork();
    require(pid >= 0, "fork() failed");
    if (pid == 0) {
        close(out_pipe[0]);
        close(err_pipe[0]);
        dup2(out_pipe[1], STDOUT_FILENO);
        dup2(err_pipe[1], STDERR_FILENO);
        close(out_pipe[1]);
        close(err_pipe[1]);
        std::vector<char*> argv;
        argv.reserve(args.size() + 1u);
        for (const auto& s : args) argv.push_back(const_cast<char*>(s.c_str()));
        argv.push_back(nullptr);
        execvp(argv[0], argv.data());
        _exit(127);
    }
    close(out_pipe[1]);
    close(err_pipe[1]);
    auto readAll = [](int fd) -> std::string {
        std::string out;
        char        buf[4096];
        for (;;) {
            const ssize_t n = read(fd, buf, sizeof(buf));
            if (n <= 0) break;
            out.append(buf, static_cast<usize>(n));
        }
        close(fd);
        return out;
    };
    r.stdout_str = readAll(out_pipe[0]);
    r.stderr_str = readAll(err_pipe[0]);
    int status   = 0;
    waitpid(pid, &status, 0);
    if (WIFEXITED(status)) r.exit_code = WEXITSTATUS(status);
    else if (WIFSIGNALED(status)) r.exit_code = 128 + WTERMSIG(status);
#endif
    return r;
}

void appendLeU64(std::vector<u8>& buf, u64 v) {
    for (int i = 0; i < 8; ++i) buf.push_back(static_cast<u8>((v >> (i * 8)) & 0xFFULL));
}

// =========================================================================
// 1. 100,000-Sample Soundness Audit of ULP Affine Arithmetic
// =========================================================================
u64 testAffineSoundness100k() {
    // 1a. Exact ULP rounding primitives & exact 1st-order self-cancellation (x - x == [0, 0]).
    require(ulp_up(0.0, 1ULL) > 0.0, "ulp_up(0.0) must be positive subnormal");
    require(ulp_down(0.0, 1ULL) < 0.0, "ulp_down(0.0) must be negative subnormal");
    require(ulp_up(-ulp_up(0.0, 1ULL), 2ULL) == ulp_up(0.0, 1ULL), "ulp_up must cross zero accurately");
    require(ulp_down(1.0, 1ULL) < 1.0 && ulp_up(1.0, 1ULL) > 1.0, "ulp_down/ulp_up around 1.0");

    {
        const Affine16 x = Affine16::from_interval(1.0, 3.0, 0u);
        const Affine16 z = x - x;
        const Interval r = z.range();
        require(r.lo == 0.0 && r.hi == 0.0, "Exact dyadic (x - x) must collapse to [0.0, 0.0]");
        const Affine16 z_pow2 = (x * 2.0 - x * 2.0);
        require(z_pow2.range().lo == 0.0 && z_pow2.range().hi == 0.0,
                "Exact power-of-2 linear cancellation must collapse to [0.0, 0.0]");
        const Affine16 z2 = (x * 2.5 - x * 2.5);
        require(z2.c == 0.0 && z2.g[0] == 0.0 && z2.range().width() < 1.0e-13,
                "General linear cancellation must eliminate 1st-order width completely");
    }

    // 1b. Safety guards: division by zero-containing interval & sqrt of negative-containing interval.
    {
        const Affine16 zero_crossing = Affine16::from_interval(-0.25, 0.5, 0u);
        const Affine16 inv_bad       = affine_recip(zero_crossing);
        require(!inv_bad.is_finite(), "affine_recip must return unbounded on zero-containing interval");
        const Affine16 div_bad = Affine16::constant(1.0) / zero_crossing;
        require(!div_bad.is_finite(), "operator/ must return unbounded on zero-containing denominator");
        const Affine16 sq_bad = affine_sqrt(zero_crossing);
        require(!sq_bad.is_finite(), "affine_sqrt must return unbounded when domain extends < 0");
        // Strictly positive & strictly negative reciprocals must succeed.
        const Affine16 neg_ok = affine_recip(Affine16::from_interval(-4.0, -0.5, 1u));
        require(neg_ok.is_finite() && neg_ok.range().lo <= -2.0 && neg_ok.range().hi >= -0.25,
                "affine_recip on negative interval must be finite and sound");
        // sqrt on [0, b] must succeed and enclose [0, sqrt(b)].
        const Affine16 sq_zero = affine_sqrt(Affine16::from_interval(0.0, 4.0, 2u));
        require(sq_zero.is_finite() && sq_zero.range().lo <= 0.0 && sq_zero.range().hi >= 2.0,
                "affine_sqrt on [0, 4] must be finite and enclose [0, 2]");
    }

    // 1c. 100,000 random samples across 200 diverse continuous hyperboxes (500 samples/box) testing
    //     +, -, *, /, square, sqrt, sin, cos, abs, min, max, clamp, and nonlinear compositions!
    u64 rng        = 0xAE0210000000CAFEULL;
    u64 violations = 0ULL;
    u64 total_pts  = 0ULL;
    std::vector<u8> digest_buf;
    digest_buf.reserve(200u * 16u);

    constexpr u32 kBoxes          = 200u;
    constexpr u32 kSamplesPerBox  = 500u; // 200 * 500 = 100,000 random points!

    for (u32 b = 0; b < kBoxes; ++b) {
        // Generate 4 random intervals:
        //   x0 in [-4, 4], x1 in [-3, 3], x2 in [0.25, 5.0] (strictly positive for div/sqrt), x3 in [-6.5, 6.5] (full angle)
        auto mkBox = [&](f64 dom_lo, f64 dom_hi, f64 max_w) -> Interval {
            const f64 a = nextRange(rng, dom_lo, dom_hi);
            const f64 w = nextRange(rng, 0.0, max_w);
            return Interval{a, std::min(dom_hi, a + w)};
        };
        const Interval b0 = mkBox(-4.0, 4.0, 1.5);
        const Interval b1 = mkBox(-3.0, 3.0, 1.5);
        const Interval b2 = mkBox(0.25, 5.0, 1.2);
        const Interval b3 = mkBox(-6.5, 6.5, 2.0);

        const Affine16 a0 = Affine16::from_interval(b0.lo, b0.hi, 0u);
        const Affine16 a1 = Affine16::from_interval(b1.lo, b1.hi, 1u);
        const Affine16 a2 = Affine16::from_interval(b2.lo, b2.hi, 2u);
        const Affine16 a3 = Affine16::from_interval(b3.lo, b3.hi, 3u);

        // Evaluate 6 distinct compound affine expressions covering every required operator:
        const Affine16 e_lin  = (a0 * 1.75 - a1 * 0.6) + (a2 - a0 * 0.75);
        const Affine16 e_mul  = (a0 * a1) + affine_square(a0 - a1);
        const Affine16 e_div  = (a0 + a1 * 0.5) / a2;
        const Affine16 e_sqrt = affine_sqrt(a2 + affine_square(a0));
        const Affine16 e_trig = affine_sin(a3) * a0 + affine_cos(a3) * a1;
        const Affine16 e_mm   = affine_clamp(affine_max(a0, a1) - affine_min(a1, a2) + affine_abs(a0 - a1), -2.5, 3.5);

        const std::array<Interval, 6> enc = {
            e_lin.range(), e_mul.range(), e_div.range(), e_sqrt.range(), e_trig.range(), e_mm.range()
        };
        for (const auto& iv : enc) {
            require(iv.is_finite(), "Affine enclosure must remain finite on valid domain");
            appendLeU64(digest_buf, std::bit_cast<u64>(ae::core::canonical_zero_f64(iv.lo)));
            appendLeU64(digest_buf, std::bit_cast<u64>(ae::core::canonical_zero_f64(iv.hi)));
        }

        for (u32 s = 0; s < kSamplesPerBox; ++s) {
            // Include corners on first 16 samples, uniform random interior thereafter.
            const f64 x0 = (s < 16u) ? ((s & 1u) ? b0.hi : b0.lo) : nextRange(rng, b0.lo, b0.hi);
            const f64 x1 = (s < 16u) ? ((s & 2u) ? b1.hi : b1.lo) : nextRange(rng, b1.lo, b1.hi);
            const f64 x2 = (s < 16u) ? ((s & 4u) ? b2.hi : b2.lo) : nextRange(rng, b2.lo, b2.hi);
            const f64 x3 = (s < 16u) ? ((s & 8u) ? b3.hi : b3.lo) : nextRange(rng, b3.lo, b3.hi);

            const f64 p_lin  = (x0 * 1.75 - x1 * 0.6) + (x2 - x0 * 0.75);
            const f64 p_mul  = (x0 * x1) + (x0 - x1) * (x0 - x1);
            const f64 p_div  = (x0 + x1 * 0.5) / x2;
            const f64 p_sqrt = det_sqrt_f64(x2 + x0 * x0);
            const f64 p_trig = det_sin_f64(x3) * x0 + det_cos_f64(x3) * x1;
            const f64 p_mm   = std::min(std::max(std::max(x0, x1) - std::min(x1, x2) + det_abs_f64(x0 - x1), -2.5), 3.5);

            const std::array<f64, 6> pts = {p_lin, p_mul, p_div, p_sqrt, p_trig, p_mm};
            for (usize k = 0; k < 6u; ++k) {
                if (pts[k] < enc[k].lo || pts[k] > enc[k].hi) {
                    ++violations;
                }
            }
            ++total_pts;
        }
    }

    require(total_pts == 100000ULL, "Must evaluate exactly 100,000 samples");
    require(violations == 0ULL, "Affine soundness violations detected: " + std::to_string(violations));

    const u64 digest = ae::core::xxh3_64(digest_buf.data(), digest_buf.size(), 0x100000AFF14E0001ULL);
    std::cout << "[PASS] 1. Affine 100,000-sample soundness: violations=0 digest=" << ae::hexU64(digest) << "\n";
    return digest;
}

// =========================================================================
// 2. Smear Branch-and-Prune Prover: PROVED (1 box), VIOLATED, UNDETERMINED
// =========================================================================
u64 testBranchAndPruneProver() {
    // 2a. Safe continuous design -> PROVED in exactly 1 box!
    const ContinuousProofRequest req_safe = makeJumpLandingProofRequest(JumpLandingDesign{1.0, 0.0}, 8192u);
    const ContinuousProofResult  res_safe = proveContinuousBox(req_safe);
    require(res_safe.verdict == ProofVerdict::PROVED, "Safe jump-landing design must return PROVED");
    require(res_safe.boxes_evaluated == 1u && res_safe.boxes_certified == 1u,
            "Safe jump-landing design must certify in exactly 1 box, got " + std::to_string(res_safe.boxes_evaluated));
    require(res_safe.certified_volume_ratio == 1.0 && res_safe.undetermined_volume_ratio == 0.0,
            "PROVED must certify 100% volume");
    require(res_safe.certified_enclosure.size() == 2u, "Expected 2 output enclosures");
    require(res_safe.certified_enclosure[0].lo >= 16.0 && res_safe.certified_enclosure[0].hi <= 18.0,
            "Certified recovery ticks must lie inside [16, 18]");
    require(res_safe.certified_enclosure[1].lo >= 0.0, "Certified clearance must be >= 0");

    // 2b. Narrow localized corner defect -> VIOLATED with verified counterexample witness!
    const ContinuousProofRequest req_bug = makeJumpLandingProofRequest(JumpLandingDesign{1.0, 1.15}, 8192u);
    const ContinuousProofResult  res_bug = proveContinuousBox(req_bug);
    require(res_bug.verdict == ProofVerdict::VIOLATED, "Corner-defect design must return VIOLATED");
    require(res_bug.witness_point.size() == 3u && res_bug.witness_outputs.size() == 2u,
            "VIOLATED must return 3D witness point and 2D outputs");
    for (usize i = 0; i < 3u; ++i) {
        require(res_bug.witness_point[i] >= req_bug.root_box.lo[i] &&
                res_bug.witness_point[i] <= req_bug.root_box.hi[i],
                "Witness point must lie inside root domain");
    }
    f64 recheck[2]{};
    req_bug.point_eval(res_bug.witness_point.data(), 3u, recheck, 2u);
    require(recheck[0] < 16.0 || recheck[0] > 18.0 || recheck[1] < 0.0,
            "Witness point must genuinely violate invariant upon independent point re-evaluation");

    // 2c. Tight max_boxes budget on corner-defect design -> honest UNDETERMINED (NEVER false PROVED!)
    const ContinuousProofRequest req_budget = makeJumpLandingProofRequest(JumpLandingDesign{1.0, 1.15}, 4u);
    const ContinuousProofResult  res_budget = proveContinuousBox(req_budget);
    require(res_budget.verdict == ProofVerdict::UNDETERMINED,
            "Exhausted max_boxes must return UNDETERMINED (never false PROVED)");
    require(res_budget.boxes_evaluated <= 4u, "Must strictly obey max_boxes budget");
    require(res_budget.undetermined_boxes > 0u && res_budget.undetermined_volume_ratio > 0.0,
            "UNDETERMINED must report positive undetermined_boxes and undetermined_volume_ratio");
    require(res_budget.worst_candidate_box.dim() == 3u && res_budget.worst_candidate_ranges.size() == 2u,
            "UNDETERMINED must populate worst_candidate_box and worst_candidate_ranges");

    // 2d. Additional built-in models (projectile_clearance & spring_damper_stability) -> PROVED!
    BuiltinModelInfo proj_info{}, spr_info{};
    require(buildBuiltinProverModel("projectile_clearance", proj_info), "projectile_clearance model missing");
    require(buildBuiltinProverModel("spring_damper_stability", spr_info), "spring_damper_stability model missing");
    const ContinuousProofResult res_proj = proveContinuousBox(ContinuousProofRequest{
        proj_info.default_domain, proj_info.constraints, proj_info.point_eval, proj_info.affine_eval, 2048u});
    const ContinuousProofResult res_spr = proveContinuousBox(ContinuousProofRequest{
        spr_info.default_domain, spr_info.constraints, spr_info.point_eval, spr_info.affine_eval, 2048u});
    require(res_proj.verdict == ProofVerdict::PROVED, "projectile_clearance must be PROVED");
    require(res_spr.verdict == ProofVerdict::PROVED, "spring_damper_stability must be PROVED");

    // 2e. [Astra P0-1] IEEE-754 execution rounding error preservation under algebraic cancellation!
    // On x in [-1, 1], ((x + 1.0) - 1.0) - x algebraically cancels x, yet in IEEE-754 double:
    // at x = 2^-54, (2^-54 + 1.0) rounds to 1.0, giving (1.0 - 1.0) - 2^-54 = -2^-54 != 0.
    {
        const f64 x_ce = std::ldexp(1.0, -54);
        const f64 exact_eval = ((x_ce + 1.0) - 1.0) - x_ce;
        require(exact_eval == -x_ce, "Sanity: IEEE-754 double counterexample ((2^-54+1)-1)-2^-54 must equal -2^-54");

        const Affine16 ax = Affine16::from_interval(-1.0, 1.0, 0u);
        const Affine16 ares = ((ax + 1.0) - 1.0) - ax;
        const Interval rng = ares.range();
        require(rng.is_finite() && rng.lo <= exact_eval && rng.hi >= x_ce,
                "P0-1: affine enclosure for ((x+1)-1)-x must soundly contain IEEE-754 rounding error -2^-54");

        ProverBox dom;
        dom.lo = {-1.0};
        dom.hi = { 1.0};
        const std::vector<OutputConstraint> cons = {OutputConstraint{"zero_inv", true, 0.0, true, 0.0, 1.0}};
        auto pt = [](const f64* p, usize, f64* out, usize) {
            out[0] = ((p[0] + 1.0) - 1.0) - p[0];
        };
        auto af = [](const Affine16* a, usize, Affine16* out, usize) {
            out[0] = ((a[0] + 1.0) - 1.0) - a[0];
        };
        const ContinuousProofResult res_cancel = proveContinuousBox(
            ContinuousProofRequest{dom, cons, pt, af, 64u});
        require(res_cancel.verdict != ProofVerdict::PROVED,
                "P0-1: ((x+1)-1)-x == 0 on [-1,1] must NEVER be falsely PROVED!");
    }

    // 2f. [Astra P0-2] Out-of-certified-domain sin/cos ([-1e20, 1e20], [1e20, 1e20]) -> UNDETERMINED, 0 UB!
    {
        const Affine16 a_huge_pt  = Affine16::from_interval(1.0e20, 1.0e20, 0u);
        const Affine16 a_huge_box = Affine16::from_interval(-1.0e20, 1.0e20, 0u);
        require(!affine_sin(a_huge_pt).is_finite(),  "P0-2: affine_sin([1e20, 1e20]) must propagate non-finite");
        require(!affine_sin(a_huge_box).is_finite(), "P0-2: affine_sin([-1e20, 1e20]) must propagate non-finite");
        require(!affine_cos(a_huge_pt).is_finite(),  "P0-2: affine_cos([1e20, 1e20]) must propagate non-finite");

        auto checkTrigUndet = [](f64 lo, f64 hi, const char* tag) {
            ProverBox dom;
            dom.lo = {lo};
            dom.hi = {hi};
            const std::vector<OutputConstraint> cons = {OutputConstraint{"unit_bound", true, -1.0, true, 1.0, 1.0}};
            auto pt = [](const f64* p, usize, f64* out, usize) {
                f64 s = 0.0, c = 0.0;
                det_sincos_f64(p[0], s, c);
                out[0] = s;
            };
            auto af = [](const Affine16* a, usize, Affine16* out, usize) {
                out[0] = affine_sin(a[0]);
            };
            const ContinuousProofResult r = proveContinuousBox(
                ContinuousProofRequest{dom, cons, pt, af, 64u});
            require(r.verdict == ProofVerdict::UNDETERMINED,
                    std::string("P0-2: sin(") + tag + ") must honestly return UNDETERMINED without UB");
        };
        checkTrigUndet( 1.0e20, 1.0e20, "[1e20, 1e20]");
        checkTrigUndet(-1.0e20, 1.0e20, "[-1e20, 1e20]");
    }

    std::vector<u8> hbuf;
    appendLeU64(hbuf, res_safe.proof_hash_64);
    appendLeU64(hbuf, res_bug.proof_hash_64);
    appendLeU64(hbuf, res_budget.proof_hash_64);
    appendLeU64(hbuf, res_proj.proof_hash_64);
    appendLeU64(hbuf, res_spr.proof_hash_64);
    const u64 digest = ae::core::xxh3_64(hbuf.data(), hbuf.size(), 0xB4A4C40000000002ULL);

    std::cout << "[PASS] 2. Branch-and-Prune Prover: safe=" << res_safe.boxes_evaluated
              << " box, bug=" << res_bug.boxes_evaluated << " boxes (alpha="
              << (res_bug.witness_point[0] * kRad2DegF64) << " deg), budget_rem_vol="
              << res_budget.undetermined_volume_ratio << " digest=" << ae::hexU64(digest) << "\n";
    return digest;
}

// =========================================================================
// 3. Spacetime Ledger: Lossless Escape, Temporal Oracle, O(1) Sensitivity, Bifurcation
// =========================================================================
u64 testSpacetimeLedger(const fs::path& tmp_dir) {
    // 3a. Extreme delta overflow escape + RLE-0 lossless reconstruction (error == 0 across INT32_MIN..INT32_MAX!)
    {
        constexpr u32 kU = 4u;
        constexpr u32 kT = 137u; // Non-multiple of 32 and 64!
        constexpr u32 kC = 4u;
        std::vector<i32> orig(static_cast<usize>(kU) * kT * kC, 0);
        u64 rng = 0xDEADBEEF12345678ULL;

        for (u32 u = 0; u < kU; ++u) {
            for (u32 t = 0; t < kT; ++t) {
                const usize base = (static_cast<usize>(u) * kT + t) * kC;
                // Col 0: Extreme INT32_MIN <-> INT32_MAX jumps + exact sentinel boundaries (-32768, -32767, -32766, +32767)
                if (t == 0u) orig[base + 0u] = std::numeric_limits<i32>::min();
                else if (t == 1u) orig[base + 0u] = std::numeric_limits<i32>::max();
                else if (t == 2u) orig[base + 0u] = std::numeric_limits<i32>::min();
                else if (t == 3u) orig[base + 0u] = 0;
                else if (t == 4u) orig[base + 0u] = -32768;
                else if (t == 5u) orig[base + 0u] = 0;
                else if (t == 6u) orig[base + 0u] = -32767;
                else if (t == 7u) orig[base + 0u] = 0;
                else if (t == 8u) orig[base + 0u] = -32766;
                else if (t == 9u) orig[base + 0u] = 0;
                else if (t == 10u) orig[base + 0u] = 32767;
                else if (t == 11u) orig[base + 0u] = 1000000000;
                else if (t == 12u) orig[base + 0u] = -1000000000;
                else orig[base + 0u] = static_cast<i32>(splitmix64(rng));

                // Col 1: Sparse RLE-0 with runs of length 1, 2, 3, 15, 31, and constant blocks!
                if (t < 32u) orig[base + 1u] = 42; // 100% constant block -> 0 RLE bytes
                else if (t == 35u || t == 37u || t == 40u || t == 58u || t == 95u) {
                    orig[base + 1u] = static_cast<i32>(t * 1000u * (u + 1u));
                } else {
                    orig[base + 1u] = orig[(static_cast<usize>(u) * kT + (t - 1u)) * kC + 1u];
                }

                // Col 2: Smooth small deltas within i16
                orig[base + 2u] = static_cast<i32>(t * 17u) - 500 + static_cast<i32>(u * 13u);

                // Col 3: Constant INT32_MAX to verify int64_t Layer 2 prefix-sum never overflows!
                orig[base + 3u] = 2000000000;
            }
        }

        SpacetimeLedger lg;
        require(lg.ingestQuantized(kU, kT, kC, 1u, {"extreme", "sparse_rle", "smooth", "huge_const"}, orig.data()),
                "ingestQuantized failed on extreme overflow test");
        require(lg.storageStats().escape_count > 0ULL, "Expected non-zero overflow escapes on INT32_MIN..INT32_MAX jumps");

        // Verify 0-error lossless reconstruction for every (u, c) and sub-slices + Layer 2 O(1) exact sum!
        auto verifyLossless = [&](const SpacetimeLedger& check_lg, const char* label) {
            std::vector<i32> slice;
            for (u32 u = 0; u < kU; ++u) {
                for (u32 c = 0; c < kC; ++c) {
                    require(check_lg.extractTrajectorySliceQ(c, u, 0u, kT - 1u, slice),
                            std::string(label) + ": extractTrajectorySliceQ failed");
                    require(slice.size() == kT, std::string(label) + ": wrong slice length");
                    i64 brute_sum = 0;
                    for (u32 t = 0; t < kT; ++t) {
                        const i32 expect = orig[(static_cast<usize>(u) * kT + t) * kC + c];
                        require(slice[t] == expect, std::string(label) + ": lossless reconstruction mismatch");
                        require(check_lg.pointValQ_O1(c, u, t) == expect,
                                std::string(label) + ": Layer 2 pointValQ_O1 mismatch");
                        brute_sum += static_cast<i64>(expect);
                    }
                    require(check_lg.windowSumQ_O1(c, u, 0u, kT - 1u) == brute_sum,
                            std::string(label) + ": Layer 2 int64_t prefix sum overflow/mismatch");
                }
            }
            // Random mid-block slice check
            require(check_lg.extractTrajectorySliceQ(0u, 2u, 19u, 98u, slice) && slice.size() == 80u,
                    std::string(label) + ": mid-block slice failed");
            for (u32 i = 0; i < 80u; ++i) {
                require(slice[i] == orig[(static_cast<usize>(2u) * kT + (19u + i)) * kC + 0u],
                        std::string(label) + ": mid-block slice value mismatch");
            }
        };

        verifyLossless(lg, "in-memory");

        // Binary AELG0001 round-trip + 1-bit tamper rejection!
        const fs::path bin_path = tmp_dir / "overflow_roundtrip.aelg";
        require(lg.saveBinary(bin_path.string()), "saveBinary failed");
        SpacetimeLedger lg_loaded;
        require(lg_loaded.loadBinary(bin_path.string()), "loadBinary failed");
        verifyLossless(lg_loaded, "binary-loaded");

        // Flip 1 bit in binary file and assert loadBinary strictly rejects it.
        {
            std::fstream bf(bin_path, std::ios::binary | std::ios::in | std::ios::out);
            require(static_cast<bool>(bf), "Cannot open binary ledger for tamper test");
            bf.seekg(20, std::ios::beg);
            char byte = 0;
            bf.read(&byte, 1);
            byte ^= 0x01;
            bf.seekp(20, std::ios::beg);
            bf.write(&byte, 1);
            bf.flush();
            bf.close();
            SpacetimeLedger tampered;
            require(!tampered.loadBinary(bin_path.string()), "loadBinary must reject 1-bit tampered ledger");
        }
    }

    // 3b. Temporal Onset + EventuallyWindow 100% match vs brute-force oracle across all edge Deltas & non-64 T!
    {
        constexpr u32 kU = 32u;
        constexpr u32 kT = 195u; // Crosses 3 full 64-bit words + partial 4th word (3 bits)
        constexpr u32 kC = 2u;
        std::vector<i32> data(static_cast<usize>(kU) * kT * kC, 0);
        u64 rng = 0x7E00904A10000001ULL;
        for (u32 u = 0; u < kU; ++u) {
            for (u32 t = 0; t < kT; ++t) {
                const u64 r = splitmix64(rng);
                // Column 0: multi-tick bursts of 1s (tests Onset rising edge across word boundaries 63->64, 127->128)
                data[(static_cast<usize>(u) * kT + t) * kC + 0u] = ((r & 7u) < 3u) ? 1 : 0;
                // Column 1: sparse target events
                data[(static_cast<usize>(u) * kT + t) * kC + 1u] = ((r >> 8u) & 15u) == 0u ? 1 : 0;
            }
            // Force exact word-boundary cases at tick 0, 63, 64, 127, 128, 194
            data[(static_cast<usize>(u) * kT + 63u) * kC + 0u] = (u & 1u) ? 1 : 0;
            data[(static_cast<usize>(u) * kT + 64u) * kC + 0u] = 1;
            data[(static_cast<usize>(u) * kT + 194u) * kC + 1u] = 1;
        }

        const std::vector<PredicateRule> rules = {
            PredicateRule{"P", 0u, PredicateOp::Eq, 1},
            PredicateRule{"Q", 1u, PredicateOp::Eq, 1},
        };
        SpacetimeLedger lg;
        require(lg.ingestQuantized(kU, kT, kC, 1u, {"p_col", "q_col"}, data.data(), rules),
                "Temporal oracle ledger ingest failed");

        const u32 deltas[] = {1u, 2u, 5u, 12u, 63u, 64u, 65u, 100u, 128u, 300u};
        for (u32 delta : deltas) {
            for (bool edge_only : {false, true}) {
                const CausalQueryResult actual = lg.queryCausal(CausalQuerySpec{"P", "Q", delta, edge_only});
                // Independent brute-force oracle:
                std::vector<CausalHit> expected;
                for (u32 u = 0; u < kU; ++u) {
                    for (u32 t0 = 0; t0 < kT; ++t0) {
                        const bool p_cur  = data[(static_cast<usize>(u) * kT + t0) * kC + 0u] == 1;
                        const bool p_prev = (t0 > 0u) && (data[(static_cast<usize>(u) * kT + (t0 - 1u)) * kC + 0u] == 1);
                        const bool active = edge_only ? (p_cur && !p_prev) : p_cur;
                        if (!active) continue;
                        const u32 t_lim = (delta >= kT - 1u - t0) ? (kT - 1u) : (t0 + delta);
                        for (u32 t1 = t0 + 1u; t1 <= t_lim; ++t1) {
                            if (data[(static_cast<usize>(u) * kT + t1) * kC + 1u] == 1) {
                                expected.push_back(CausalHit{u, t0, t1});
                                break;
                            }
                        }
                    }
                }
                require(actual.hits.size() == expected.size(),
                        "Temporal oracle hit count mismatch for delta=" + std::to_string(delta) +
                        " edge=" + std::to_string(edge_only));
                for (usize i = 0; i < expected.size(); ++i) {
                    require(actual.hits[i].universe == expected[i].universe &&
                            actual.hits[i].t0_onset == expected[i].t0_onset &&
                            actual.hits[i].t1_target == expected[i].t1_target,
                            "Temporal oracle exact hit mismatch at index " + std::to_string(i));
                }
            }
        }
    }

    // 3c. High-column (>32 cols) sibling bifurcation & exact column_mask + identical clone test!
    {
        constexpr u32 kU = 6u;
        constexpr u32 kT = 100u;
        constexpr u32 kC = 48u; // Exercises upper bits 32..47 of uint64_t column_mask!
        std::vector<i32> data(static_cast<usize>(kU) * kT * kC, 10);
        // Universe 1: exact clone of Universe 0 -> diverged == false
        // Universe 2: diverges at tick 0 on col 0 and col 45
        data[(static_cast<usize>(2u) * kT + 0u) * kC + 0u]  = 99;
        data[(static_cast<usize>(2u) * kT + 0u) * kC + 45u] = -7;
        // Universe 3: diverges at tick 31 (end of block 0) on col 33
        data[(static_cast<usize>(3u) * kT + 31u) * kC + 33u] = 77;
        // Universe 4: diverges at tick 32 (start of block 1) on col 5 and col 47
        data[(static_cast<usize>(4u) * kT + 32u) * kC + 5u]  = 11;
        data[(static_cast<usize>(4u) * kT + 32u) * kC + 47u] = 12;
        // Universe 5: diverges at last tick 99 on col 40
        data[(static_cast<usize>(5u) * kT + 99u) * kC + 40u] = -1;

        SpacetimeLedger lg;
        require(lg.ingestQuantized(kU, kT, kC, 1u, {}, data.data()), "48-col bifurcation ingest failed");

        const BifurcationPoint b1 = lg.findFirstBifurcation(0u, 1u);
        require(!b1.diverged, "Identical sibling must report diverged == false");

        const BifurcationPoint b2 = lg.findFirstBifurcation(0u, 2u);
        require(b2.diverged && b2.first_tick == 0u && b2.column_mask == ((1ULL << 0u) | (1ULL << 45u)),
                "Universe 2 bifurcation tick/mask mismatch");

        const BifurcationPoint b3 = lg.findFirstBifurcation(0u, 3u);
        require(b3.diverged && b3.first_tick == 31u && b3.column_mask == (1ULL << 33u),
                "Universe 3 bifurcation tick/mask mismatch");

        const BifurcationPoint b4 = lg.findFirstBifurcation(0u, 4u);
        require(b4.diverged && b4.first_tick == 32u && b4.column_mask == ((1ULL << 5u) | (1ULL << 47u)),
                "Universe 4 bifurcation tick/mask mismatch");

        const BifurcationPoint b5 = lg.findFirstBifurcation(0u, 5u);
        require(b5.diverged && b5.first_tick == 99u && b5.column_mask == (1ULL << 40u),
                "Universe 5 bifurcation tick/mask mismatch");

        const BifurcationMap bm = lg.findAllBifurcations(0u);
        require(bm.universes_diverged == 4u && bm.earliest_div_tick == 0u,
                "findAllBifurcations summary mismatch");
    }

    // 3d. Full 1,048,576 universe-tick (4,096 U x 256 T x 8 C) Track 1 multiverse verification!
    const SpacetimeLedger big = SpacetimeLedger::buildDemoMultiverse(4096u, 256u, 0x123456789ABCDEF0ULL);
    const CausalQueryResult q_all  = big.queryCausal(CausalQuerySpec{"stamina_zero", "heavy_damage", 12u, false});
    const CausalQueryResult q_edge = big.queryCausal(CausalQuerySpec{"stamina_zero", "heavy_damage", 12u, true});
    require(!q_all.hits.empty() && !q_edge.hits.empty() && q_edge.hits.size() < q_all.hits.size(),
            "Expected non-empty causal hits with edge_hits < all_hits on 1M-utick multiverse");

    const SensitivityReport s_all = big.computeSensitivityO1(q_all.hits, 30u, 4u, true);
    require(s_all.samples_used > 0ULL && s_all.per_column.size() == 8u, "O(1) sensitivity failed");
    // Speed (col 2) drives damage positively, threat_dist (col 6) inversely:
    require(s_all.per_column[2].pearson_corr > 0.7,
            "Expected strong positive speed-damage correlation, got " + std::to_string(s_all.per_column[2].pearson_corr));
    require(s_all.per_column[6].pearson_corr < -0.1,
            "Expected negative threat_dist-damage correlation, got " + std::to_string(s_all.per_column[6].pearson_corr));

    // Verify O(1) windowMean_O1 matches Layer 3 trajectory slice mean to < 1e-12 on a sample hit!
    {
        const auto& h = q_edge.hits[0];
        if (h.t0_onset >= 30u) {
            std::vector<f64> traj;
            require(big.extractTrajectorySlice(2u, h.universe, h.t0_onset - 30u, h.t0_onset, traj) && traj.size() == 31u,
                    "Trajectory slice extraction failed");
            f64 sum = 0.0;
            for (f64 v : traj) sum += v;
            const f64 brute_mean = sum / 31.0;
            const f64 o1_mean    = big.windowMean_O1(2u, h.universe, h.t0_onset - 30u, h.t0_onset);
            require(det_abs_f64(brute_mean - o1_mean) < 1.0e-12, "O(1) prefix mean must match Layer 3 trajectory mean");
        }
    }

    // 3e. [Astra P1-5] f64 quantization precision (8388609 @ scale=1) + finite/range rejection
    {
        require(det_round_f32_to_i32(8388609.0f) == 8388609,
                "P1-5: det_round_f32_to_i32(8388609.0f) must not lose ULP to f32 RN-even");
        require(det_round_f32_to_i32(-8388609.0f) == -8388609,
                "P1-5: det_round_f32_to_i32(-8388609.0f) must be exact");

        const std::vector<f32> vals = {8388609.0f, -8388609.0f};
        SpacetimeLedger lg_q;
        require(lg_q.ingestFloat32(1u, 2u, 1u, 1u, {"exact_i32"}, vals.data()),
                "P1-5: ingestFloat32(8388609, scale=1) must succeed");
        require(lg_q.pointValQ_O1(0u, 0u, 0u) == 8388609 && lg_q.pointValQ_O1(0u, 0u, 1u) == -8388609,
                "P1-5: quantized 8388609 must be exact (not 8388610)");

        std::vector<f64> traj;
        require(lg_q.extractTrajectorySlice(0u, 0u, 0u, 1u, traj) && traj.size() == 2u &&
                traj[0] == 8388609.0 && traj[1] == -8388609.0,
                "P1-5: extractTrajectorySlice must preserve exact f64 value");

        // Non-finite and int32-overflow inputs must be explicitly rejected
        const f32 bad_nan[1] = {std::numeric_limits<f32>::quiet_NaN()};
        const f32 bad_inf[1] = {std::numeric_limits<f32>::infinity()};
        const f32 bad_big[1] = {3.0e9f};
        SpacetimeLedger lg_bad;
        require(!lg_bad.ingestFloat32(1u, 1u, 1u, 1u, {"c"}, bad_nan), "P1-5: NaN must be rejected");
        require(!lg_bad.ingestFloat32(1u, 1u, 1u, 1u, {"c"}, bad_inf), "P1-5: Inf must be rejected");
        require(!lg_bad.ingestFloat32(1u, 1u, 1u, 1u, {"c"}, bad_big), "P1-5: >INT32_MAX must be rejected");
    }

    // 3f. [Astra P1-6] Symmetric predicate limit (kLedgerMaxPredicates == 256) on both write & read
    {
        const std::vector<i32> one_cell = {7};
        std::vector<PredicateRule> rules_257;
        rules_257.reserve(kLedgerMaxPredicates + 1u);
        for (u32 i = 0u; i < kLedgerMaxPredicates + 1u; ++i) {
            rules_257.push_back(PredicateRule{"p_" + std::to_string(i), 0u, PredicateOp::Eq, 7});
        }
        SpacetimeLedger lg_over;
        require(!lg_over.ingestQuantized(1u, 1u, 1u, 1u, {"c0"}, one_cell.data(), rules_257),
                "P1-6: ingestQuantized with 257 predicates must be rejected");

        std::vector<PredicateRule> rules_256(rules_257.begin(), rules_257.begin() + kLedgerMaxPredicates);
        SpacetimeLedger lg_max;
        require(lg_max.ingestQuantized(1u, 1u, 1u, 1u, {"c0"}, one_cell.data(), rules_256),
                "P1-6: ingestQuantized with exactly 256 predicates must succeed");
        require(!lg_max.addPredicateFromRule(PredicateRule{"p_256", 0u, PredicateOp::Eq, 7}),
                "P1-6: 257th addPredicateFromRule must be rejected");
        require(!lg_max.addPredicateBits("p_bits_256", std::vector<u64>{1ULL}),
                "P1-6: 257th addPredicateBits must be rejected");

        const fs::path max_pred_path = tmp_dir / "max_256_predicates.aelg";
        require(lg_max.saveBinary(max_pred_path.string()), "P1-6: saveBinary with 256 predicates must succeed");
        SpacetimeLedger lg_reload;
        require(lg_reload.loadBinary(max_pred_path.string()) &&
                lg_reload.predicates().size() == kLedgerMaxPredicates,
                "P1-6: loadBinary with 256 predicates must succeed symmetrically");
    }

    const BifurcationMap b_big = big.findAllBifurcations(0u);
    require(b_big.universes_diverged == 4095u && b_big.earliest_div_tick == 32u,
            "Expected 4095 diverged sibling universes starting at tick 32");

    std::vector<u8> hbuf;
    appendLeU64(hbuf, q_all.hits_hash_64);
    appendLeU64(hbuf, q_edge.hits_hash_64);
    appendLeU64(hbuf, s_all.sensitivity_hash_64);
    appendLeU64(hbuf, b_big.bifurcation_hash_64);
    const u64 digest = ae::core::xxh3_64(hbuf.data(), hbuf.size(), 0x57AC371E00000003ULL);

    std::cout << "[PASS] 3. SpacetimeLedger (1,048,576 uticks): q_all=" << q_all.hits.size()
              << " q_edge=" << q_edge.hits.size()
              << " speed_corr=" << s_all.per_column[2].pearson_corr
              << " threat_corr=" << s_all.per_column[6].pearson_corr
              << " comp=" << big.storageStats().compression_ratio << "x"
              << " digest=" << ae::hexU64(digest) << "\n";
    return digest;
}

// =========================================================================
// 4. End-to-End `reify prove` & `reify query-causal` CLI Registry & JSON Audit
// =========================================================================
u64 testCliSubcommands(const std::string& reify_bin, const fs::path& tmp_dir, const fs::path& dump_dir) {
    // 4a. Verify CliCommandRegistry self-registration (0 edits to main.cpp!)
    {
        const ProcResult r = runProcess({reify_bin, "--list-commands"});
        require(r.exit_code == 0, "reify --list-commands failed: " + r.stderr_str);
        const ae::Json j = ae::Json::parse(r.stdout_str);
        bool           found_prove = false, found_qc = false;
        for (const auto& c : j.at("commands").asArray()) {
            const std::string nm = c.at("name").asString();
            if (nm == "prove") {
                require(c.at("source").asString() == "registry", "prove must register via CliCommandRegistry");
                found_prove = true;
            }
            if (nm == "query-causal") {
                require(c.at("source").asString() == "registry", "query-causal must register via CliCommandRegistry");
                found_qc = true;
            }
        }
        require(found_prove && found_qc, "Both prove and query-causal must appear in --list-commands");
    }

    auto recordJson = [&](const std::string& tag, const std::string& content) -> u64 {
        if (!dump_dir.empty()) {
            fs::create_directories(dump_dir);
            std::ofstream f(dump_dir / (tag + ".json"), std::ios::binary | std::ios::trunc);
            require(static_cast<bool>(f), "Failed writing CLI JSON dump: " + tag);
            f.write(content.data(), static_cast<std::streamsize>(content.size()));
            f.flush();
        }
        return ae::core::xxh3_64(content.data(), content.size(), 0xC110000000000004ULL);
    };

    std::vector<u8> hbuf;

    // 4b. `reify prove --model jump_landing_safe`
    {
        const ProcResult r = runProcess({reify_bin, "prove", "--model", "jump_landing_safe"});
        require(r.exit_code == 0, "reify prove jump_landing_safe failed: " + r.stderr_str);
        const ae::Json j = ae::Json::parse(r.stdout_str);
        require(j.at("protocol").asString() == "reify.prove/1", "Unexpected prove protocol");
        require(j.at("verdict").asString() == "PROVED", "Expected PROVED verdict");
        require(j.at("boxes_evaluated").asInt() == 1, "Expected 1 box for safe model");
        appendLeU64(hbuf, recordJson("prove_safe", r.stdout_str));
    }

    // 4c. `reify prove --model jump_landing_corner_defect` -> VIOLATED (exit code 1)
    {
        const ProcResult r = runProcess({reify_bin, "prove", "--model", "jump_landing_corner_defect"});
        require(r.exit_code == 1, "reify prove jump_landing_corner_defect expected exit code 1, got " + std::to_string(r.exit_code) + ": " + r.stderr_str);
        const ae::Json j = ae::Json::parse(r.stdout_str);
        require(j.at("verdict").asString() == "VIOLATED", "Expected VIOLATED verdict");
        require(j.has("witness"), "VIOLATED JSON must include witness");
        appendLeU64(hbuf, recordJson("prove_violated", r.stdout_str));
    }

    // 4d. `reify prove --model jump_landing_corner_defect --max-boxes 4` -> UNDETERMINED (exit code 2)
    {
        const ProcResult r = runProcess({reify_bin, "prove", "--model", "jump_landing_corner_defect", "--max-boxes", "4"});
        require(r.exit_code == 2, "reify prove undetermined expected exit code 2, got " + std::to_string(r.exit_code) + ": " + r.stderr_str);
        const ae::Json j = ae::Json::parse(r.stdout_str);
        require(j.at("verdict").asString() == "UNDETERMINED", "Expected UNDETERMINED verdict");
        require(j.has("worst_candidate"), "UNDETERMINED JSON must include worst_candidate");
        appendLeU64(hbuf, recordJson("prove_undetermined", r.stdout_str));
    }

    // 4e. `reify prove --spec <custom_expr.json>`
    {
        const fs::path spec_path = tmp_dir / "custom_prove_spec.json";
        std::ofstream  sf(spec_path, std::ios::binary | std::ios::trunc);
        sf << R"({
  "name": "sin2_plus_cos2_invariant",
  "max_boxes": 256,
  "parameters": [
    { "name": "theta", "lo": -1.5, "hi": 1.5 },
    { "name": "scale", "lo": 0.9,  "hi": 1.1 }
  ],
  "constraints": [
    {
      "name": "scaled_unit_circle",
      "lo": 0.85,
      "hi": 1.15,
      "expr": {
        "op": "mul",
        "args": [
          "scale",
          {
            "op": "add",
            "args": [
              { "op": "square", "args": [{ "op": "sin", "args": ["theta"] }] },
              { "op": "square", "args": [{ "op": "cos", "args": ["theta"] }] }
            ]
          }
        ]
      }
    }
  ]
})";
        sf.close();
        const ProcResult r = runProcess({reify_bin, "prove", "--spec", spec_path.string()});
        require(r.exit_code == 0, "reify prove --spec failed: " + r.stderr_str);
        const ae::Json j = ae::Json::parse(r.stdout_str);
        require(j.at("verdict").asString() == "PROVED", "sin^2+cos^2 custom spec must be PROVED");
        appendLeU64(hbuf, recordJson("prove_spec", r.stdout_str));
    }

    // 4f. `reify query-causal --demo-multiverse --write-ledger <file.aelg>` and reload via `--ledger`
    {
        const fs::path lg_path = tmp_dir / "cli_demo.aelg";
        const ProcResult r1 = runProcess({
            reify_bin, "query-causal", "--demo-multiverse",
            "--universes", "512", "--ticks", "256",
            "--onset", "stamina_zero", "--within-ticks", "12", "--target", "heavy_damage",
            "--onset-mode", "edge", "--window", "30", "--target-col", "hp_delta", "--negate-target",
            "--write-ledger", lg_path.string()
        });
        require(r1.exit_code == 0, "reify query-causal --demo-multiverse failed: " + r1.stderr_str);
        const ae::Json j1 = ae::Json::parse(r1.stdout_str);
        require(j1.at("protocol").asString() == "reify.query_causal/1", "Unexpected query-causal protocol");
        require(j1.at("causal_query").at("hit_count").asInt() > 0, "Expected >0 hits in demo multiverse");
        // [U12] Deconfounded counterfactual ranking must place true causal trigger `stamina` above confounded `pos_y`!
        {
            const auto& rk = j1.at("sensitivity_ranking").at("ranking").asArray();
            int rank_stamina = -1, rank_pos_y = -1;
            for (usize idx = 0; idx < rk.size(); ++idx) {
                const std::string cname = rk[idx].at("column_name").asString();
                if (cname == "stamina") rank_stamina = static_cast<int>(idx);
                if (cname == "pos_y")   rank_pos_y   = static_cast<int>(idx);
            }
            require(rank_stamina >= 0 && rank_pos_y >= 0 && rank_stamina < rank_pos_y,
                    "U12: expected stamina to rank above confounded pos_y (stamina=" +
                    std::to_string(rank_stamina) + ", pos_y=" + std::to_string(rank_pos_y) + ")");
        }

        const ProcResult r2 = runProcess({
            reify_bin, "query-causal", "--ledger", lg_path.string(),
            "--onset", "stamina_zero", "--within-ticks", "12", "--target", "heavy_damage",
            "--onset-mode", "edge", "--window", "30", "--target-col", "hp_delta", "--negate-target"
        });
        require(r2.exit_code == 0, "reify query-causal --ledger failed: " + r2.stderr_str);
        require(r1.stdout_str == r2.stdout_str, "Binary .aelg reload must produce 0-bit identical CLI JSON!");
        appendLeU64(hbuf, recordJson("query_causal_demo", r1.stdout_str));
    }

    // 4g. `reify query-causal --input <ledger.json>`
    {
        const fs::path json_in = tmp_dir / "cli_input_ledger.json";
        std::ofstream  jf(json_in, std::ios::binary | std::ios::trunc);
        jf << R"({
  "universes": 2,
  "ticks": 8,
  "quant_scale": 10,
  "columns": ["stamina", "damage"],
  "predicates": [
    { "name": "low_stam", "column": "stamina", "op": "<=", "threshold": 0.0 },
    { "name": "hit",      "column": "damage",  "op": ">=", "threshold": 10.0 }
  ],
  "values": [
    5.0, 0.0,  2.0, 0.0,  0.0, 0.0,  0.0, 12.0,  3.0, 0.0,  3.0, 0.0,  3.0, 0.0,  3.0, 0.0,
    5.0, 0.0,  2.0, 0.0,  0.0, 0.0,  0.0,  0.0,  0.0, 15.0,  3.0, 0.0,  3.0, 0.0,  3.0, 0.0
  ]
})";
        jf.close();
        const ProcResult r = runProcess({
            reify_bin, "query-causal", "--input", json_in.string(),
            "--onset", "low_stam", "--within-ticks", "3", "--target", "hit",
            "--onset-mode", "edge", "--window", "2", "--target-col", "damage"
        });
        require(r.exit_code == 0, "reify query-causal --input failed: " + r.stderr_str);
        const ae::Json j = ae::Json::parse(r.stdout_str);
        require(j.at("causal_query").at("hit_count").asInt() == 2, "Expected 2 onset hits from JSON input ledger");
        require(j.at("bifurcation_map").at("universes_diverged").asInt() == 1, "Expected 1 diverged sibling universe");
        require(j.at("bifurcation_map").at("earliest_div_tick").asInt() == 3, "Expected divergence at tick 3");
        appendLeU64(hbuf, recordJson("query_causal_json", r.stdout_str));
    }

    const u64 digest = ae::core::xxh3_64(hbuf.data(), hbuf.size(), 0xC11F14A100000004ULL);
    std::cout << "[PASS] 4. CLI `reify prove` & `reify query-causal` JSON audit: digest=" << ae::hexU64(digest) << "\n";

    // 5. Anti-Spoofing & Soundness Regressions for `prove` and `query-causal`
    {
        // 5a. affine_square on straddling [-1, 1] must never have range().lo < 0.0
        const Affine16 x_straddle = Affine16::from_interval(-1.0, 1.0, 0u);
        const Affine16 sq = affine_square(x_straddle);
        require(sq.range().lo >= 0.0, "affine_square([-1, 1]) must clamp range().lo >= 0.0");

        // 5b. Constraint threshold/sense must change proof_hash_64; NaN bounds must return UNDETERMINED
        {
            const auto mk_req = [](f64 hi_bound) {
                ContinuousProofRequest req{};
                req.root_box.lo = {0.0};
                req.root_box.hi = {1.0};
                req.constraints.push_back(OutputConstraint{"c0", true, 0.0, true, hi_bound, 1.0});
                req.max_boxes   = 16u;
                req.affine_eval = [](const Affine16* vars, usize, Affine16* out, usize) { out[0] = vars[0]; };
                req.point_eval  = [](const f64* pt, usize, f64* out, usize) { out[0] = pt[0]; };
                return req;
            };
            const ContinuousProofResult c1 = proveContinuousBox(mk_req(2.0));
            const ContinuousProofResult c2 = proveContinuousBox(mk_req(3.0));
            require(c1.verdict == ProofVerdict::PROVED && c2.verdict == ProofVerdict::PROVED,
                    "Both threshold checks should prove");
            require(c1.proof_hash_64 != c2.proof_hash_64,
                    "Changing constraint threshold must change proof_hash_64");

            const ContinuousProofResult c_nan = proveContinuousBox(mk_req(std::numeric_limits<f64>::quiet_NaN()));
            require(c_nan.verdict == ProofVerdict::UNDETERMINED,
                    "NaN constraint threshold must be rejected (UNDETERMINED)");
        }

        // 5c. `reify prove --spec` combining `model` + custom `constraints` must be rejected (rc != 0)
        {
            const fs::path bad_spec = tmp_dir / "model_plus_constraints.json";
            std::ofstream sf(bad_spec, std::ios::binary | std::ios::trunc);
            sf << R"({
  "model": "jump_landing_safe",
  "constraints": [{"name": "extra", "lo": 0.0, "hi": 1.0, "expr": 0.5}]
})";
            sf.close();
            const ProcResult r = runProcess({reify_bin, "prove", "--spec", bad_spec.string()});
            require(r.exit_code != 0, "Combining --spec model + custom constraints must be rejected (rc != 0)");
        }

        // 5d. `reify query-causal` unknown predicate must be rejected (rc != 0)
        {
            const fs::path json_in = tmp_dir / "cli_input_ledger.json";
            const ProcResult r = runProcess({
                reify_bin, "query-causal", "--input", json_in.string(),
                "--onset", "typo_nonexistent_pred", "--within-ticks", "3", "--target", "hit"
            });
            require(r.exit_code != 0, "Unknown predicate name in query-causal must fail closed (rc != 0)");
        }

        // 5e. `reify query-causal --min-lag 0` detects same-tick co-occurrence & reports honest RAM stats
        {
            const fs::path same_tick_json = tmp_dir / "same_tick_and_const.json";
            std::ofstream jf(same_tick_json, std::ios::binary | std::ios::trunc);
            jf << R"({
  "universes": 2,
  "ticks": 6,
  "quant_scale": 10,
  "columns": ["trigger", "effect", "const_big"],
  "predicates": [
    { "name": "trig", "column": "trigger", "op": ">=", "threshold": 1.0 },
    { "name": "eff",  "column": "effect",  "op": ">=", "threshold": 1.0 }
  ],
  "values": [
    0.0, 0.0, 1000000.0,  0.0, 0.0, 1000000.0,  1.0, 1.0, 1000000.0,  0.0, 0.0, 1000000.0,  0.0, 0.0, 1000000.0,  0.0, 0.0, 1000000.0,
    0.0, 0.0, 1000000.0,  0.0, 0.0, 1000000.0,  0.0, 0.0, 1000000.0,  0.0, 0.0, 1000000.0,  0.0, 0.0, 1000000.0,  0.0, 0.0, 1000000.0
  ]
})";
            jf.close();
            const ProcResult r0 = runProcess({
                reify_bin, "query-causal", "--input", same_tick_json.string(),
                "--onset", "trig", "--min-lag", "0", "--within-ticks", "0", "--target", "eff",
                "--window", "2", "--target-col", "effect"
            });
            require(r0.exit_code == 0, "query-causal --min-lag 0 failed: " + r0.stderr_str);
            const ae::Json j0 = ae::Json::parse(r0.stdout_str);
            require(j0.at("causal_query").at("hit_count").asInt() == 1,
                    "--min-lag 0 --within-ticks 0 must detect same-tick co-occurrence");
            const auto& st = j0.at("storage_stats");
            require(st.has("compressed_stream_bytes") && st.has("total_resident_ram_bytes") &&
                    st.at("total_resident_ram_bytes").asU64() >= st.at("compressed_stream_bytes").asU64(),
                    "query-causal must report honest compressed_stream_bytes & total_resident_ram_bytes");

            // Constant high-offset column (1e6) must have 0.0 Pearson corr & null/0 counterfactual z (no variance cancellation!)
            for (const auto& entry : j0.at("sensitivity_ranking").at("ranking").asArray()) {
                if (entry.at("column_name").asString() == "const_big") {
                    const bool z_clean = entry.at("counterfactual_z").isNull() ||
                                         entry.at("counterfactual_z").asDouble() == 0.0;
                    const bool d_clean = entry.at("counterfactual_mean_delta").isNull() ||
                                         entry.at("counterfactual_mean_delta").asDouble() == 0.0;
                    require(z_clean && d_clean && entry.at("pearson_corr").asDouble() == 0.0,
                            "Constant 1e6 column must not suffer variance cancellation rank hijacking");
                }
            }
        }
    }

    return digest;
}

} // namespace

int main(int argc, char** argv) {
    require(argc >= 2, "Usage: ae_v02_prove_ledger_test <reify_bin> [--dump-dir <dir>]");
    const std::string reify_bin = argv[1];
    fs::path          dump_dir;
    for (int i = 2; i < argc; ++i) {
        if (std::string(argv[i]) == "--dump-dir" && i + 1 < argc) {
            dump_dir = argv[++i];
        }
    }

    const fs::path tmp_dir = fs::temp_directory_path() / ("ae_v02_prove_ledger_" + std::to_string(
#if !defined(_WIN32)
        static_cast<unsigned long>(::getpid())
#else
        0UL
#endif
    ));
    std::error_code ec;
    fs::remove_all(tmp_dir, ec);
    fs::create_directories(tmp_dir);

    const u64 d1 = testAffineSoundness100k();
    const u64 d2 = testBranchAndPruneProver();
    const u64 d3 = testSpacetimeLedger(tmp_dir);
    const u64 d4 = testCliSubcommands(reify_bin, tmp_dir, dump_dir);

    std::vector<u8> all_buf;
    appendLeU64(all_buf, d1);
    appendLeU64(all_buf, d2);
    appendLeU64(all_buf, d3);
    appendLeU64(all_buf, d4);
    const u64 combined = ae::core::xxh3_64(all_buf.data(), all_buf.size(), 0x0AE0200000000000ULL);

    if (!dump_dir.empty()) {
        fs::create_directories(dump_dir);
        std::ofstream df(dump_dir / "digests.txt", std::ios::binary | std::ios::trunc);
        df << "d1_affine_100k=" << ae::hexU64(d1) << "\n"
           << "d2_prover=" << ae::hexU64(d2) << "\n"
           << "d3_ledger=" << ae::hexU64(d3) << "\n"
           << "d4_cli_json=" << ae::hexU64(d4) << "\n"
           << "combined=" << ae::hexU64(combined) << "\n";
        df.flush();
    }

    fs::remove_all(tmp_dir, ec);
    std::cout << "[PASS] ae_v02_prove_ledger_test ALL GATES PASSED combined_hash_64=" << ae::hexU64(combined) << "\n";
    return 0;
}
