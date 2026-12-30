// tests/sim/ae_v03_chrono_crowd_test.cpp
// Reify v0.3 Track B Exit-Gate Suite:
//   - ae::sim::chrono: 0-byte-history 100k bodies x 1,000 fwd + 1,000 bwd 0-bit exact reversal,
//                      elastic spring coupling, Q16.16 TimeDilationField (0x/0.25x/2.0x),
//                      extreme int64 boundary safety, 1T == 8T parity, 0 step heap allocs.
//   - ae::sim::crowd:  100k agents tile-parallel Fast-Sweeping Eikonal + density backpressure +
//                      anisotropic flanking + 8-sector surround encirclement proof, sealed-cell
//                      Blocked halt, multi-target geodesic, 1T == 8T parity, 0 step heap allocs.
//   - `reify chrono-crowd` CLI (--verify-reversal & --verify-crowd) integration check.

#include "ae/sim/chrono.hpp"
#include "ae/sim/eikonal_crowd.hpp"
#include "ae/core/hash.hpp"
#include "ae/core/thread_pool.hpp"

#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <limits>
#include <new>
#include <sstream>
#include <string>
#include <vector>

#if defined(__has_feature)
#define AE_V03_HAS_ASAN __has_feature(address_sanitizer)
#else
#define AE_V03_HAS_ASAN 0
#endif

#if !defined(__SANITIZE_ADDRESS__) && !AE_V03_HAS_ASAN
#define AE_V03_TRACK_NEW 1
namespace {
std::atomic<bool>     gCountAllocs{false};
std::atomic<uint64_t> gAllocCalls{0};
} // namespace

#if defined(__GNUC__) || defined(__clang__)
#define AE_V03_NOINLINE __attribute__((noinline))
#else
#define AE_V03_NOINLINE
#endif

AE_V03_NOINLINE void* operator new(std::size_t sz) {
    if (gCountAllocs.load(std::memory_order_relaxed)) {
        gAllocCalls.fetch_add(1u, std::memory_order_relaxed);
    }
    void* p = std::malloc(sz ? sz : 1u);
    if (!p) throw std::bad_alloc();
    return p;
}
AE_V03_NOINLINE void* operator new[](std::size_t sz) { return ::operator new(sz); }
AE_V03_NOINLINE void  operator delete(void* p) noexcept { std::free(p); }
AE_V03_NOINLINE void  operator delete[](void* p) noexcept { std::free(p); }
AE_V03_NOINLINE void  operator delete(void* p, std::size_t) noexcept { std::free(p); }
AE_V03_NOINLINE void  operator delete[](void* p, std::size_t) noexcept { std::free(p); }
#else
#define AE_V03_TRACK_NEW 0
#endif

namespace {

using namespace ae::core;
using namespace ae::sim::chrono;
using namespace ae::sim::crowd;
using Clock = std::chrono::steady_clock;

int gFailures = 0;

void check(bool cond, const char* msg) {
    if (!cond) {
        std::fprintf(stderr, "[V03_CHRONO_CROWD][FAIL] %s\n", msg);
        ++gFailures;
    }
}

void setupSurroundScenario(EikonalCrowdWorld& w,
                           u32 grid,
                           usize agents,
                           u64 seed,
                           bool enable_surround,
                           usize& out_sealed_count) {
    CrowdConfig cfg{};
    cfg.dt                       = 1.0f / 30.0f;
    cfg.max_speed                = 11.0f;
    cfg.max_pack_density         = 3.5f;
    cfg.density_cost_weight      = 0.40f;
    cfg.sector_cost_weight       = 3.50f;
    cfg.longitudinal_stiffness   = 0.55f;
    cfg.transverse_stiffness     = 2.40f;
    cfg.surround_tangential_gain = 6.00f;
    cfg.surround_radius          = static_cast<f32>(grid) * 0.20f;
    cfg.arrival_radius           = 5.0f;
    cfg.eikonal_sweeps           = 2u;
    cfg.replan_interval_ticks    = 4u;
    cfg.enable_surround          = enable_surround ? 1u : 0u;

    w.init(grid, grid, agents, cfg);

    // Central barrier with two passages.
    const u32 wall_x0 = (grid * 42u) / 100u;
    const u32 wall_x1 = wall_x0 + 3u;
    const u32 mid_y   = grid / 2u;
    const u32 gate_lo = (grid * 22u) / 100u;
    const u32 gate_hi = (grid * 78u) / 100u;
    w.set_obstacle_rect(wall_x0, 0u, wall_x1, gate_lo - 4u);
    w.set_obstacle_rect(wall_x0, gate_lo + 6u, wall_x1, gate_hi - 6u);
    w.set_obstacle_rect(wall_x0, gate_hi + 6u, wall_x1, grid - 1u);

    // Completely sealed room in top-left [2..8] x [2..8] (wall on [1..9] perimeter).
    w.set_obstacle_rect(1u, 1u, 9u, 1u);
    w.set_obstacle_rect(1u, 9u, 9u, 9u);
    w.set_obstacle_rect(1u, 1u, 1u, 9u);
    w.set_obstacle_rect(9u, 1u, 9u, 9u);

    const u32 tgt_x = (grid * 72u) / 100u;
    const u32 tgt_y = mid_y;
    w.add_target(tgt_x, tgt_y);

    out_sealed_count = 16u;
    const usize active = agents - out_sealed_count;
    const f32 sx0 = static_cast<f32>(wall_x1 + 2u);
    const f32 sx1 = static_cast<f32>(tgt_x) - 6.0f;
    const f32 sy0 = static_cast<f32>(mid_y) - static_cast<f32>(grid) * 0.16f;
    const f32 sy1 = static_cast<f32>(mid_y) + static_cast<f32>(grid) * 0.16f;

    w.spawn_agents_rect(0u, active, sx0, sx1, sy0, sy1, seed);
    w.spawn_agents_rect(active, out_sealed_count, 3.0f, 7.0f, 3.0f, 7.0f, seed ^ 0xA5A5A5A5ULL);
}

u64 hashPhiGrid(const EikonalCrowdWorld& w) noexcept {
    u64 h = 0x5048494752494431ULL;
    u8 buf[256 * 4];
    const u32 width  = w.width();
    const u32 height = w.height();
    usize n = 0u;
    for (u32 y = 0u; y < height; ++y) {
        for (u32 x = 0u; x < width; ++x) {
            const u32 bits = f32_to_bits(canonical_zero(w.cell_phi(x, y)));
            buf[n * 4u + 0u] = static_cast<u8>(bits & 0xFFu);
            buf[n * 4u + 1u] = static_cast<u8>((bits >> 8) & 0xFFu);
            buf[n * 4u + 2u] = static_cast<u8>((bits >> 16) & 0xFFu);
            buf[n * 4u + 3u] = static_cast<u8>((bits >> 24) & 0xFFu);
            ++n;
            if (n == 256u) {
                h = xxh3_64(buf, n * 4u, h);
                n = 0u;
            }
        }
    }
    if (n > 0u) h = xxh3_64(buf, n * 4u, h);
    return h;
}

#if defined(AE_V03_CHRONO_CROWD_HAS_CLI)
std::string readFileText(const std::string& path) {
    std::ifstream f(path, std::ios::binary);
    if (!f) return {};
    std::ostringstream ss;
    ss << f.rdbuf();
    return ss.str();
}
#endif

} // namespace

int main(int argc, char** argv) {
    // Warm up persistent thread pool before zero-allocation measurements.
    (void)shared_deterministic_pool(8u);

    // =========================================================================
    // 1. ae::sim::chrono — 100,000 bodies x 1,000 fwd + 1,000 bwd (0 history B)
    // =========================================================================
    constexpr usize kBodies    = 100000u;
    constexpr u32   kRevTicks  = 1000u;
    constexpr u64   kSeed      = 20261229ULL;

    ReversibleChronoWorld chrono_1t;
    chrono_1t.init(kBodies, kSeed);
    const u64 chrono_h0_1t = chrono_1t.state_hash();
    check(chrono_1t.history_bytes() == 0u, "chrono_1t.history_bytes() == 0");

    ChronoStepStats st_fwd_1t{}, st_bwd_1t{};
    const auto cf1_s = Clock::now();
    chrono_1t.stepForward(kRevTicks, 1u, &st_fwd_1t);
    const auto cf1_e = Clock::now();
    const u64 chrono_hfwd_1t = chrono_1t.state_hash();
    check(chrono_hfwd_1t != chrono_h0_1t, "chrono forward evolved state");
    check(chrono_1t.tick() == static_cast<i64>(kRevTicks), "chrono forward tick == 1000");

    chrono_1t.stepBackward(kRevTicks, 1u, &st_bwd_1t);
    const u64 chrono_hrev_1t = chrono_1t.state_hash();
    check(chrono_hrev_1t == chrono_h0_1t, "chrono 1T 100k x 1000 fwd+bwd 0-bit exact match");
    check(chrono_1t.tick() == 0, "chrono 1T reverted tick == 0");
    check(chrono_1t.history_bytes() == 0u, "chrono 1T post-reversal history_bytes == 0");

    // 8T parity + strict zero heap allocation proof during 1,000 fwd + 1,000 bwd!
    ReversibleChronoWorld chrono_8t;
    chrono_8t.init(kBodies, kSeed);
    const u64 chrono_h0_8t = chrono_8t.state_hash();
    check(chrono_h0_8t == chrono_h0_1t, "chrono init hash 1T == 8T");

    ChronoStepStats st_fwd_8t{}, st_bwd_8t{};
#if AE_V03_TRACK_NEW
    gAllocCalls.store(0u, std::memory_order_relaxed);
    gCountAllocs.store(true, std::memory_order_relaxed);
#endif
    const auto cf8_s = Clock::now();
    chrono_8t.stepForward(kRevTicks, 8u, &st_fwd_8t);
    const auto cf8_e = Clock::now();
    const u64 chrono_hfwd_8t = chrono_8t.state_hash();

    const auto cb8_s = Clock::now();
    chrono_8t.stepBackward(kRevTicks, 8u, &st_bwd_8t);
    const auto cb8_e = Clock::now();
    const u64 chrono_hrev_8t = chrono_8t.state_hash();
#if AE_V03_TRACK_NEW
    gCountAllocs.store(false, std::memory_order_relaxed);
    const uint64_t chrono_step_allocs = gAllocCalls.load(std::memory_order_relaxed);
    check(chrono_step_allocs == 0u, "chrono 100k x 1000 fwd+bwd (8T) heap_allocs == 0");
#else
    const uint64_t chrono_step_allocs = 0u;
#endif

    check(chrono_hfwd_8t == chrono_hfwd_1t, "chrono forward hash 1T == 8T 0-bit exact");
    check(chrono_hrev_8t == chrono_h0_8t, "chrono 8T 100k x 1000 fwd+bwd 0-bit exact match");
    check(st_fwd_8t.total_substeps == st_fwd_1t.total_substeps, "chrono substeps 1T == 8T");

    const f64 chrono_fwd_us_1t = std::chrono::duration<f64, std::micro>(cf1_e - cf1_s).count() / kRevTicks;
    const f64 chrono_fwd_us_8t = std::chrono::duration<f64, std::micro>(cf8_e - cf8_s).count() / kRevTicks;
    const f64 chrono_bwd_us_8t = std::chrono::duration<f64, std::micro>(cb8_e - cb8_s).count() / kRevTicks;

    // =========================================================================
    // 2. ae::sim::chrono — Elastic Spring Coupling 0-Bit Reversibility (1T == 8T)
    // =========================================================================
    {
        ReversibleChronoWorld sp1, sp8;
        sp1.init(512u, 424242ULL);
        sp8.init(512u, 424242ULL);
        for (u32 i = 0u; i + 1u < 512u; ++i) {
            ElasticSpring es{i, i + 1u, 11u, 0u};
            sp1.add_spring(es);
            sp8.add_spring(es);
        }
        const u64 h0 = sp1.state_hash();
        sp1.step_forward(250u, 1u);
        sp8.step_forward(250u, 8u);
        check(sp1.state_hash() == sp8.state_hash(), "chrono elastic springs fwd 1T == 8T");
        check(sp1.state_hash() != h0, "chrono elastic springs evolved state");
        sp1.step_backward(250u, 1u);
        sp8.step_backward(250u, 8u);
        check(sp1.state_hash() == h0, "chrono elastic springs 1T 0-bit exact reversal");
        check(sp8.state_hash() == h0, "chrono elastic springs 8T 0-bit exact reversal");
    }

    // =========================================================================
    // 3. ae::sim::chrono — TimeDilationField (0x Freeze Dome, 0.25x Slow, 2.0x Fast)
    // =========================================================================
    {
        ReversibleChronoWorld tw;
        tw.resize(4u);
        ChronoForceConfig cfg{};
        cfg.gravity_y_q32     = 0;
        cfg.linear_shift      = 18u; // gentle restoring force so each body orbits inside its own bubble
        cfg.anharmonic_shift  = 24u;
        cfg.force_scale_shift = 6u;
        tw.set_config(cfg);

        // Place 4 bodies inside well-separated local time bubbles (freeze dome off-origin at z = +sep).
        const i64 sep = 200 * kChronoOneQ32;
        const ChronoBodyState init_b0{{0, 0, sep}, {kChronoOneQ32 >> 6, 0, 0}, 0};         // 0x freeze dome
        const ChronoBodyState init_b1{{sep, 0, 0}, {0, kChronoOneQ32 >> 6, 0}, 0};         // 0.25x slow sphere
        const ChronoBodyState init_b2{{-sep, 0, 0}, {0, 0, kChronoOneQ32 >> 6}, 0};        // 2.0x fast box
        const ChronoBodyState init_b3{{0, sep, 0}, {kChronoOneQ32 >> 6, 0, 0}, 0};         // 1.0x background
        check(tw.set_body(0u, init_b0), "set_body 0");
        check(tw.set_body(1u, init_b1), "set_body 1");
        check(tw.set_body(2u, init_b2), "set_body 2");
        check(tw.set_body(3u, init_b3), "set_body 3");

        TimeDilationBubble freeze_dome{};
        freeze_dome.center_z_q32 = sep;
        freeze_dome.half_x_q32   = 40 * kChronoOneQ32;
        freeze_dome.shape        = static_cast<u32>(TimeBubbleShape::Sphere);
        freeze_dome.rate_q16     = 0u;
        freeze_dome.priority     = 10u;

        TimeDilationBubble slow_pocket{};
        slow_pocket.center_x_q32 = sep;
        slow_pocket.half_x_q32   = 80 * kChronoOneQ32;
        slow_pocket.shape        = static_cast<u32>(TimeBubbleShape::Sphere);
        slow_pocket.rate_q16     = kChronoOneQ16 / 4u; // 0.25x
        slow_pocket.priority     = 5u;

        TimeDilationBubble fast_box{};
        fast_box.center_x_q32 = -sep;
        fast_box.half_x_q32   = 80 * kChronoOneQ32;
        fast_box.half_y_q32   = 80 * kChronoOneQ32;
        fast_box.half_z_q32   = 80 * kChronoOneQ32;
        fast_box.shape        = static_cast<u32>(TimeBubbleShape::Box);
        fast_box.rate_q16     = kChronoOneQ16 * 2u; // 2.0x
        fast_box.priority     = 5u;

        const usize idx_freeze = tw.time_field().add_bubble(freeze_dome);
        tw.time_field().add_bubble(slow_pocket);
        tw.time_field().add_bubble(fast_box);

        const u64 h_before = tw.state_hash();
        ChronoStepStats bstats{};
        tw.step_forward(100u, 4u, &bstats);

        ChronoBodyState s0{}, s1{}, s2{}, s3{};
        check(tw.get_body(0u, s0) && tw.get_body(1u, s1) && tw.get_body(2u, s2) && tw.get_body(3u, s3), "get_body all");
        check(s0.pos_q[0] == init_b0.pos_q[0] && s0.vel_q[0] == init_b0.vel_q[0] && s0.phase_acc_q16 == 0,
              "0x freeze dome holds body completely stationary");
        check(bstats.frozen_body_ticks == 100u, "frozen_body_ticks == 100");
        check(s1.phase_acc_q16 == static_cast<i64>(25u * kChronoOneQ16), "0.25x pocket accumulated 25 proper ticks");
        check(s2.phase_acc_q16 == static_cast<i64>(200u * kChronoOneQ16), "2.0x fast box accumulated 200 proper ticks");
        check(s3.phase_acc_q16 == static_cast<i64>(100u * kChronoOneQ16), "1.0x background accumulated 100 proper ticks");

        // Reverse 100 ticks -> exact 0-bit restoration inside bubbles!
        tw.step_backward(100u, 4u);
        check(tw.state_hash() == h_before, "TimeDilationField bubbles 100 fwd+bwd 0-bit exact match");

        // Test dynamic entry into 0x freeze dome + subsequent deactivation -> 0 state explosion!
        ReversibleChronoWorld enter_w;
        enter_w.resize(1u);
        ChronoForceConfig zero_f{};
        zero_f.gravity_y_q32 = 0;
        zero_f.max_force_q32 = 0; // pure inertial drift into freeze dome
        enter_w.set_config(zero_f);
        const i64 v_step = kChronoOneQ32; // 1.0 m/tick
        enter_w.set_body(0u, ChronoBodyState{{0, 0, 0}, {v_step, 0, 0}, 0});
        TimeDilationBubble ahead_freeze{};
        ahead_freeze.center_x_q32 = 15 * kChronoOneQ32;
        ahead_freeze.half_x_q32   = 5 * kChronoOneQ32; // x in [10, 20]
        ahead_freeze.shape        = static_cast<u32>(TimeBubbleShape::Box);
        ahead_freeze.half_y_q32   = 5 * kChronoOneQ32;
        ahead_freeze.half_z_q32   = 5 * kChronoOneQ32;
        ahead_freeze.rate_q16     = 0u;
        const usize af_idx = enter_w.time_field().add_bubble(ahead_freeze);
        enter_w.step_forward(40u, 1u); // enters [10, 20] at tick 10 and freezes cleanly at x = 10
        ChronoBodyState mid{};
        check(enter_w.get_body(0u, mid), "get_body mid");
        check(mid.pos_q[0] == 10 * kChronoOneQ32 && mid.vel_q[0] == v_step,
              "dynamic entry into 0x freeze dome halts cleanly without velocity explosion");
        check(enter_w.time_field().set_bubble_enabled(af_idx, false), "disable freeze dome");
        enter_w.step_forward(10u, 1u); // resumes smoothly to x = 20
        ChronoBodyState after{};
        check(enter_w.get_body(0u, after), "get_body after");
        check(after.pos_q[0] == 20 * kChronoOneQ32 && after.vel_q[0] == v_step,
              "release from 0x freeze dome resumes smoothly with 0 state explosion");
        (void)idx_freeze;
    }

    // =========================================================================
    // 4. ae::sim::chrono — Adversarial Edge Cases (N=0, ticks=0, INT64_MIN/MAX)
    // =========================================================================
    {
        ReversibleChronoWorld empty_w;
        empty_w.init(0u, 1ULL);
        empty_w.step_forward(10u, 4u);
        empty_w.step_backward(10u, 4u);
        check(empty_w.tick() == 0 && empty_w.body_count() == 0u, "chrono N=0 safe");

        ReversibleChronoWorld edge_w;
        edge_w.resize(4u);
        const i64 imax = std::numeric_limits<i64>::max();
        const i64 imin = std::numeric_limits<i64>::min();
        edge_w.set_body(0u, ChronoBodyState{{imax, imin, imax - 7}, {imax >> 2, imin >> 2, -12345}, imax - 100});
        edge_w.set_body(1u, ChronoBodyState{{imin, imax, -1}, {-999999, 999999, imax >> 3}, imin + 50});
        edge_w.set_body(2u, ChronoBodyState{{0, 0, 0}, {0, 0, 0}, 0});
        edge_w.set_body(3u, ChronoBodyState{{-kChronoOneQ32 * 100000, kChronoOneQ32 * 100000, imin / 2}, {1, -1, 2}, -1});

        // Verify extreme TimeDilationBubble containment has zero overflow UB.
        TimeDilationBubble huge_sphere{};
        huge_sphere.center_x_q32 = imin;
        huge_sphere.center_y_q32 = imax;
        huge_sphere.center_z_q32 = 0;
        huge_sphere.half_x_q32   = imax;
        huge_sphere.shape        = static_cast<u32>(TimeBubbleShape::Sphere);
        (void)TimeDilationField::bubble_contains(huge_sphere, imax, imin, imax);

        const u64 eh0 = edge_w.state_hash();
        edge_w.step_forward(0u, 4u);
        check(edge_w.state_hash() == eh0, "chrono ticks=0 no-op");
        edge_w.step_forward(64u, 4u);
        edge_w.step_backward(64u, 4u);
        check(edge_w.state_hash() == eh0, "chrono INT64_MIN/MAX 64 fwd+bwd 0-bit exact & 0 UB");
    }

    // =========================================================================
    // 5. ae::sim::crowd — 100,000 Agents Eikonal + 8-Sector Surround Proof
    // =========================================================================
    constexpr usize kAgents     = 100000u;
    constexpr u32   kGrid       = 128u;
    constexpr u32   kCrowdTicks = 80u;

    usize sealed_1t = 0u, sealed_8t = 0u, sealed_base = 0u;
    EikonalCrowdWorld crowd_1t;
    setupSurroundScenario(crowd_1t, kGrid, kAgents, kSeed, true, sealed_1t);
    const auto e1_s = Clock::now();
    crowd_1t.solve_eikonal(1u);
    const auto e1_e = Clock::now();
    const u64 phi_hash_1t = hashPhiGrid(crowd_1t);

    const auto cs1_s = Clock::now();
    crowd_1t.step(kCrowdTicks, 1u);
    const auto cs1_e = Clock::now();
    const u64 crowd_hash_1t = crowd_1t.state_hash();

    EikonalCrowdWorld crowd_8t;
    setupSurroundScenario(crowd_8t, kGrid, kAgents, kSeed, true, sealed_8t);

    // Zero heap allocation verification across BOTH solve_eikonal(8) and 80 ticks of step(8)!
#if AE_V03_TRACK_NEW
    gAllocCalls.store(0u, std::memory_order_relaxed);
    gCountAllocs.store(true, std::memory_order_relaxed);
#endif
    const auto e8_s = Clock::now();
    crowd_8t.solve_eikonal(8u);
    const auto e8_e = Clock::now();
    const u64 phi_hash_8t = hashPhiGrid(crowd_8t);

    const auto cs8_s = Clock::now();
    crowd_8t.step(kCrowdTicks, 8u);
    const auto cs8_e = Clock::now();
    const u64 crowd_hash_8t = crowd_8t.state_hash();
#if AE_V03_TRACK_NEW
    gCountAllocs.store(false, std::memory_order_relaxed);
    const uint64_t crowd_step_allocs = gAllocCalls.load(std::memory_order_relaxed);
    check(crowd_step_allocs == 0u, "crowd 100k solve_eikonal + 80 ticks step (8T) heap_allocs == 0");
#else
    const uint64_t crowd_step_allocs = 0u;
#endif

    check(phi_hash_1t == phi_hash_8t, "tile-parallel Eikonal phi 1T == 8T 0-bit exact");
    check(crowd_hash_1t == crowd_hash_8t, "crowd 100k 80-tick state_hash 1T == 8T 0-bit exact");

    // Verify all 16 sealed-room agents halted cleanly with Blocked flag & 0 NaN across all 100k agents.
    const CrowdSurroundMetrics sm = crowd_8t.compute_surround_metrics();
    check(sm.blocked_agents == sealed_8t, "all sealed-chamber agents flagged Blocked");
    bool any_nonfinite = false;
    bool sealed_moved  = false;
    for (usize i = 0u; i < kAgents; ++i) {
        if (!is_finite_f32(crowd_8t.pos_x()[i]) || !is_finite_f32(crowd_8t.pos_y()[i]) ||
            !is_finite_f32(crowd_8t.vel_x()[i]) || !is_finite_f32(crowd_8t.vel_y()[i])) {
            any_nonfinite = true;
            break;
        }
        if (i >= kAgents - sealed_8t) {
            if ((crowd_8t.flags()[i] & kAgentFlagBlocked) == 0u ||
                crowd_8t.vel_x()[i] != 0.0f || crowd_8t.vel_y()[i] != 0.0f) {
                sealed_moved = true;
            }
        }
    }
    check(!any_nonfinite, "crowd 100k zero NaN/Inf positions or velocities");
    check(!sealed_moved, "sealed-chamber agents have zero velocity and Blocked flag");

    // Baseline straight-line rush (enable_surround = 0) comparison.
    EikonalCrowdWorld crowd_base;
    setupSurroundScenario(crowd_base, kGrid, kAgents, kSeed, false, sealed_base);
    crowd_base.solve_eikonal(8u);
    crowd_base.step(kCrowdTicks, 8u);
    const CrowdSurroundMetrics bm = crowd_base.compute_surround_metrics();

    check(sm.occupied_sectors > bm.occupied_sectors,
          "surround mode occupies strictly more 8-way sectors around target than straight-line rush");
    check(sm.angular_spread_01 > bm.angular_spread_01,
          "surround mode increases normalized 8-sector angular spread over straight-line rush");

    const f64 eik_us_1t   = std::chrono::duration<f64, std::micro>(e1_e - e1_s).count();
    const f64 eik_us_8t   = std::chrono::duration<f64, std::micro>(e8_e - e8_s).count();
    const f64 crowd_us_1t = std::chrono::duration<f64, std::micro>(cs1_e - cs1_s).count() / kCrowdTicks;
    const f64 crowd_us_8t = std::chrono::duration<f64, std::micro>(cs8_e - cs8_s).count() / kCrowdTicks;

    // =========================================================================
    // 6. ae::sim::crowd — Multi-Target & Adversarial Edge Cases
    // =========================================================================
    {
        EikonalCrowdWorld deg;
        deg.init(0u, 0u, 0u);
        deg.solve_eikonal(4u);
        deg.step(5u, 4u);
        check(deg.agent_count() == 0u, "crowd 0x0 grid N=0 safe");

        EikonalCrowdWorld tiny;
        tiny.init(1u, 1u, 2u);
        tiny.set_agent(0u, -1e30f, 1e30f, kCanonicalQNaNF32, -kCanonicalQNaNF32, -5.0f);
        tiny.set_agent(1u, 0.5f, 0.5f, 0.0f, 0.0f, 0.85f);
        tiny.step(3u, 2u); // no targets -> both cleanly Blocked, 0 NaN
        check((tiny.flags()[0] & kAgentFlagBlocked) != 0u && (tiny.flags()[1] & kAgentFlagBlocked) != 0u,
              "crowd with no targets cleanly blocks all agents without NaN");
        check(is_finite_f32(tiny.pos_x()[0]) && is_finite_f32(tiny.vel_x()[0]),
              "crowd sanitizes extreme/NaN coordinates safely");

        // Multi-target Voronoi geodesic split: targets at (8, 16) and (24, 16).
        EikonalCrowdWorld mt;
        mt.init(32u, 32u, 2u);
        mt.add_target(6u, 16u);
        mt.add_target(26u, 16u);
        mt.set_agent(0u, 11.0f, 16.0f); // closer to left target (6, 16)
        mt.set_agent(1u, 21.0f, 16.0f); // closer to right target (26, 16)
        mt.solve_eikonal(4u);
        mt.step(20u, 4u);
        check(mt.pos_x()[0] < 11.0f && mt.pos_x()[1] > 21.0f,
              "multi-target Eikonal routes agents toward their nearest geodesic target");
    }

    // =========================================================================
    // 7. `reify chrono-crowd` CLI Self-Registration & JSON Output Check
    // =========================================================================
#if defined(AE_V03_CHRONO_CROWD_HAS_CLI)
    if (argc >= 2 && argv[1] && argv[1][0] != '\0') {
        const std::string reify_bin = argv[1];
        const std::filesystem::path tmp_dir =
            std::filesystem::temp_directory_path() / "ae_v03_chrono_crowd_cli_test";
        std::filesystem::create_directories(tmp_dir);
        const std::string rev_json_path   = (tmp_dir / "reversal.json").string();
        const std::string crowd_json_path = (tmp_dir / "crowd.json").string();

        const std::string cmd_rev = "\"" + reify_bin +
            "\" chrono-crowd --verify-reversal --bodies 2000 --ticks 100 --threads 4 --out \"" +
            rev_json_path + "\" > /dev/null";
        const int rc_rev = std::system(cmd_rev.c_str());
        check(rc_rev == 0, "CLI `reify chrono-crowd --verify-reversal` exited 0");
        const std::string rev_txt = readFileText(rev_json_path);
        check(rev_txt.find("\"reify.chrono_crowd/1\"") != std::string::npos, "CLI reversal protocol tag");
        check(rev_txt.find("\"history_bytes\": 0") != std::string::npos, "CLI reversal history_bytes == 0");
        check(rev_txt.find("\"zero_bit_exact\": true") != std::string::npos, "CLI reversal zero_bit_exact == true");

        const std::string cmd_crw = "\"" + reify_bin +
            "\" chrono-crowd --verify-crowd --agents 2000 --ticks 60 --grid 64 --threads 4 --out \"" +
            crowd_json_path + "\" > /dev/null";
        const int rc_crw = std::system(cmd_crw.c_str());
        check(rc_crw == 0, "CLI `reify chrono-crowd --verify-crowd` exited 0");
        const std::string crw_txt = readFileText(crowd_json_path);
        check(crw_txt.find("\"reify.chrono_crowd/1\"") != std::string::npos, "CLI crowd protocol tag");
        check(crw_txt.find("\"surround_improved\": true") != std::string::npos, "CLI crowd surround_improved == true");

        std::error_code ec;
        std::filesystem::remove_all(tmp_dir, ec);
    }
#else
    (void)argc;
    (void)argv;
#endif

    // =========================================================================
    // [Test 5] Chrono Thread Clamping, Crowd Wall Anti-Tunneling, NaN Config,
    //          Multi-Target Weighting & Snapshot Round-Trip Regressions
    // =========================================================================
    {
        // 5a. Chrono num_threads = 128 (> 64) must clamp safely with 0 stack OOB and 1T==128T parity
        ReversibleChronoWorld cw_1t, cw_128t;
        cw_1t.init(32u, 0xCAFE128ULL);
        cw_128t.init(32u, 0xCAFE128ULL);
        const u64 h_init = cw_128t.state_hash();
        cw_1t.step_forward(8u, 1u);
        cw_128t.step_forward(8u, 128u);
        check(cw_1t.state_hash() == cw_128t.state_hash(),
              "Chrono step_forward(128 threads) must clamp safely and match 1T 0-bit");
        cw_128t.step_backward(8u, 128u);
        check(cw_128t.state_hash() == h_init,
              "Chrono step_backward(128 threads) must reverse bit-exact without stack OOB");

        // 5b. Crowd fast-step 1-cell solid wall anti-tunneling (DDA segment check)
        CrowdConfig wc{};
        wc.dt                       = 0.05f;
        wc.max_speed                = 60.0f; // 60 * 0.05 = 3.0 cells/step (> 1-cell wall!)
        wc.density_cost_weight      = 0.0f;
        wc.sector_cost_weight       = 0.0f;
        wc.surround_tangential_gain = 0.0f;
        wc.enable_surround          = 0u;

        EikonalCrowdWorld wall_crowd;
        wall_crowd.init(16u, 16u, 1u, wc);
        wall_crowd.set_obstacle_rect(8u, 0u, 9u, 16u);
        wall_crowd.add_target(12u, 8u, 1.0f);
        wall_crowd.set_agent(0u, 7.5f, 8.5f, 60.0f, 0.0f, 1.0f);
        for (u32 t = 0u; t < 10u; ++t) {
            wall_crowd.step(1u, 1u);
            check(wall_crowd.pos_x()[0] < 8.0f,
                  "Fast-step crowd agent must NEVER tunnel through a 1-cell solid wall");
        }

        // 5c. Non-finite (NaN / Inf) config sanitization
        {
            CrowdConfig bad = wc;
            bad.max_speed                = std::numeric_limits<f32>::quiet_NaN();
            bad.surround_tangential_gain = std::numeric_limits<f32>::infinity();
            bad.density_cost_weight      = -std::numeric_limits<f32>::infinity();
            bad.sector_cost_weight       = std::numeric_limits<f32>::quiet_NaN();
            wall_crowd.set_config(bad);
            wall_crowd.step(1u, 1u);
            check(std::isfinite(wall_crowd.pos_x()[0]) && std::isfinite(wall_crowd.pos_y()[0]) &&
                  std::isfinite(wall_crowd.vel_x()[0]) && std::isfinite(wall_crowd.vel_y()[0]),
                  "Crowd NaN/Inf config gains must be sanitized without poisoning agent state");
        }

        // 5d. Multi-target & CrowdTarget::weight participation (targets_[1] affects cost/phi)
        {
            CrowdConfig mc{};
            mc.surround_radius = 6.0f;

            EikonalCrowdWorld mt_a, mt_b;
            mt_a.init(32u, 32u, 16u, mc);
            mt_b.init(32u, 32u, 16u, mc);
            mt_a.spawn_agents_rect(0u, 16u, 10.0f, 22.0f, 10.0f, 22.0f, 0x7A6E7ULL);
            mt_b.spawn_agents_rect(0u, 16u, 10.0f, 22.0f, 10.0f, 22.0f, 0x7A6E7ULL);
            mt_a.add_target(8u, 16u, 1.0f);
            mt_a.add_target(24u, 16u, 0.5f);
            mt_b.add_target(8u, 16u, 1.0f);
            mt_b.add_target(24u, 16u, 4.0f);
            mt_a.step(4u, 1u);
            mt_b.step(4u, 1u);
            check(mt_a.state_hash() != mt_b.state_hash(),
                  "Secondary active target weight must influence effective cost / crowd trajectories");
        }

        // 5e. Deterministic save_snapshot / restore_snapshot 0-bit round-trip & corruption rejection
        {
            CrowdConfig sc{};
            EikonalCrowdWorld cw_snap;
            cw_snap.init(32u, 32u, 32u, sc);
            cw_snap.spawn_agents_rect(0u, 32u, 2.0f, 30.0f, 2.0f, 30.0f, 0x5A7E50ULL);
            cw_snap.add_target(16u, 16u, 1.0f);
            cw_snap.step(5u, 2u);
            const u64 h_t5  = cw_snap.state_hash();
            const auto blob = cw_snap.save_snapshot();
            check(!blob.empty(), "EikonalCrowdWorld::save_snapshot must return non-empty bytes");

            cw_snap.step(5u, 2u);
            const u64 h_t10 = cw_snap.state_hash();
            check(h_t10 != h_t5, "Crowd state must advance between tick 5 and tick 10");

            // Corrupt snapshot must fail atomically without mutating live world
            auto bad_blob = blob;
            bad_blob[bad_blob.size() / 2u] ^= 0xFFu;
            check(!cw_snap.restore_snapshot(bad_blob), "Corrupt crowd snapshot must be rejected");
            check(cw_snap.state_hash() == h_t10, "Rejected snapshot must leave live crowd state untouched");

            // Valid restore + 5 steps must reproduce h_t10 0-bit identically
            check(cw_snap.restore_snapshot(blob), "Valid crowd snapshot must restore cleanly");
            check(cw_snap.state_hash() == h_t5,
                  "Restored crowd snapshot must match tick-5 hash 0-bit");
            cw_snap.step(5u, 2u);
            check(cw_snap.state_hash() == h_t10,
                  "Post-restore crowd continuation must match continuous run 0-bit");
        }
    }

    std::printf(
        "{\n"
        "  \"test\": \"ae_v03_chrono_crowd_test\",\n"
        "  \"chrono_100k\": {\n"
        "    \"bodies\": %zu,\n"
        "    \"ticks_fwd_bwd\": %u,\n"
        "    \"history_bytes\": %zu,\n"
        "    \"step_heap_allocs\": %llu,\n"
        "    \"fwd_us_per_tick_1t\": %.2f,\n"
        "    \"fwd_us_per_tick_8t\": %.2f,\n"
        "    \"bwd_us_per_tick_8t\": %.2f,\n"
        "    \"hash_t0\": \"0x%016llx\",\n"
        "    \"hash_fwd_1t\": \"0x%016llx\",\n"
        "    \"hash_fwd_8t\": \"0x%016llx\",\n"
        "    \"hash_rev_8t\": \"0x%016llx\",\n"
        "    \"exact_reversal\": %s,\n"
        "    \"parity_1t_8t\": %s\n"
        "  },\n"
        "  \"crowd_100k\": {\n"
        "    \"agents\": %zu,\n"
        "    \"grid\": \"%ux%u\",\n"
        "    \"ticks\": %u,\n"
        "    \"step_heap_allocs\": %llu,\n"
        "    \"eikonal_us_1t\": %.2f,\n"
        "    \"eikonal_us_8t\": %.2f,\n"
        "    \"step_us_per_tick_1t\": %.2f,\n"
        "    \"step_us_per_tick_8t\": %.2f,\n"
        "    \"ns_per_agent_8t\": %.2f,\n"
        "    \"phi_hash_1t\": \"0x%016llx\",\n"
        "    \"phi_hash_8t\": \"0x%016llx\",\n"
        "    \"state_hash_1t\": \"0x%016llx\",\n"
        "    \"state_hash_8t\": \"0x%016llx\",\n"
        "    \"surround_occupied_sectors\": %u,\n"
        "    \"baseline_occupied_sectors\": %u,\n"
        "    \"surround_angular_spread_01\": %.4f,\n"
        "    \"baseline_angular_spread_01\": %.4f,\n"
        "    \"surround_sector_counts\": [%u,%u,%u,%u,%u,%u,%u,%u],\n"
        "    \"baseline_sector_counts\": [%u,%u,%u,%u,%u,%u,%u,%u],\n"
        "    \"blocked_agents\": %u\n"
        "  },\n"
        "  \"failures\": %d,\n"
        "  \"ok\": %s\n"
        "}\n",
        kBodies, kRevTicks, chrono_8t.history_bytes(),
        static_cast<unsigned long long>(chrono_step_allocs),
        chrono_fwd_us_1t, chrono_fwd_us_8t, chrono_bwd_us_8t,
        static_cast<unsigned long long>(chrono_h0_8t),
        static_cast<unsigned long long>(chrono_hfwd_1t),
        static_cast<unsigned long long>(chrono_hfwd_8t),
        static_cast<unsigned long long>(chrono_hrev_8t),
        (chrono_hrev_8t == chrono_h0_8t) ? "true" : "false",
        (chrono_hfwd_1t == chrono_hfwd_8t) ? "true" : "false",
        kAgents, kGrid, kGrid, kCrowdTicks,
        static_cast<unsigned long long>(crowd_step_allocs),
        eik_us_1t, eik_us_8t, crowd_us_1t, crowd_us_8t,
        (crowd_us_8t * 1000.0) / static_cast<f64>(kAgents),
        static_cast<unsigned long long>(phi_hash_1t),
        static_cast<unsigned long long>(phi_hash_8t),
        static_cast<unsigned long long>(crowd_hash_1t),
        static_cast<unsigned long long>(crowd_hash_8t),
        sm.occupied_sectors, bm.occupied_sectors,
        static_cast<f64>(sm.angular_spread_01), static_cast<f64>(bm.angular_spread_01),
        sm.sector_counts[0], sm.sector_counts[1], sm.sector_counts[2], sm.sector_counts[3],
        sm.sector_counts[4], sm.sector_counts[5], sm.sector_counts[6], sm.sector_counts[7],
        bm.sector_counts[0], bm.sector_counts[1], bm.sector_counts[2], bm.sector_counts[3],
        bm.sector_counts[4], bm.sector_counts[5], bm.sector_counts[6], bm.sector_counts[7],
        sm.blocked_agents,
        gFailures,
        (gFailures == 0) ? "true" : "false");

    return (gFailures == 0) ? 0 : 1;
}
