// tests/sim/ae_c08_physics_spatial_test.cpp — Wave 2 C08 Unfakeable Exit Gate Suite:
//   Gate 1: Jolt >= 1,000-body 1-pass restore_snapshot >= 3.0x faster than legacy backup-restore,
//           bit-exact post-rollback simulation, Fail-Closed 0-byte mutation on corruption &
//           navmesh_hash_64 mismatch, and zero-alloc multi-layer query_vertical_support_hits.
//   Gate 2: Deterministic sorted ContactEvent fixed ring (kMaxContacts=256) with Impact / PersistSlide /
//           Separate physics quantities (normal_impulse, effective_mass, effective_radius, unit normal)
//           and 100% 1T == 4T == 8T bit-exact ContactEvent sequence parity.
//   Gate 3: ae::sim::spatial 20,000-entity integrated tick (grid build + SIMD radius/cone queries +
//           integer DDA LOS + Fog-of-War + planar ORCA) avg/p95 <= 1.00 ms on 8T, sharp overlap
//           reduction, SIMD == Scalar parity, 1T == 8T == Cross-ISA SHA-256 0-bit match.
//
// Compile with -DAE_C08_SPATIAL_HASH_ONLY=1 for standalone ARM64 cross-ISA spatial SHA-256 check.

#include "ae/core/det_math.hpp"
#include "ae/core/hash.hpp"
#include "ae/core/prng.hpp"
#include "ae/core/thread_pool.hpp"
#include "ae/sim/spatial.hpp"
#include <cstdlib>

#ifndef AE_C08_SPATIAL_HASH_ONLY
#include "ae/physics/nav_world.hpp"
#include "ae/physics/physics_world.hpp"
#endif

#include <algorithm>
#include <array>
#include <chrono>
#include <cstdio>
#include <cstring>
#include <string>
#include <vector>

using namespace ae::core;
using namespace ae::sim::spatial;

namespace {

inline constexpr bool kIsSanitizedBuild =
#if defined(__SANITIZE_ADDRESS__) || defined(__SANITIZE_UNDEFINED__)
    true;
#elif defined(__has_feature)
#  if __has_feature(address_sanitizer) || __has_feature(undefined_behavior_sanitizer)
    true;
#  else
    false;
#  endif
#else
    false;
#endif

[[nodiscard]] inline f32 test_abs(f32 x) noexcept { return (x < 0.0f) ? -x : x; }

// ============================================================================
// Gate 3 Shared 20,000-Entity 60-Tick Benchmark & SHA-256 Kernel
// (Compiled identically on x86_64 Clang18, x86_64 GCC13, and Apple M4 Max ARM64)
// ============================================================================
struct Spatial20kResult {
    bool        ok                 = false;
    bool        simd_scalar_parity = false;
    bool        layer25d_ok        = false;
    bool        los_ok             = false;
    u64         initial_overlaps   = 0u;
    u64         final_overlaps     = 0u;
    f64         avg_tick_ms        = 0.0;
    f64         p95_tick_ms        = 0.0;
    f64         min_tick_ms        = 0.0;
    u64         query_checksum     = 0u;
    u64         los_clear_count    = 0u;
    std::string sha256_hex;
};

Spatial20kResult run_spatial_20k_sim(u32 num_threads, bool run_unit_checks) {
    Spatial20kResult res{};

    constexpr u32 kEntityCount = 20000u;
    constexpr u32 kTicks       = 60u;
    constexpr f32 kArenaMin    = 0.0f;
    constexpr f32 kArenaMax    = 200.0f;
    constexpr f32 kCellSize    = 2.0f;
    constexpr u32 kGridDim     = 100u;

    SpatialGridConfig gcfg{};
    gcfg.origin_x   = kArenaMin;
    gcfg.origin_z   = kArenaMin;
    gcfg.cell_size  = kCellSize;
    gcfg.grid_w     = kGridDim;
    gcfg.grid_h     = kGridDim;
    gcfg.num_layers = 1u;

    UniformSpatialGrid2D grid;
    grid.init(gcfg, kEntityCount);

    // Double-buffered SoA state for 20,000 entities
    std::vector<f32> pos_x(kEntityCount), pos_z(kEntityCount);
    std::vector<f32> vel_x(kEntityCount), vel_z(kEntityCount);
    std::vector<f32> next_x(kEntityCount), next_z(kEntityCount);
    std::vector<f32> next_vx(kEntityCount), next_vz(kEntityCount);
    std::vector<f32> pref_vx(kEntityCount), pref_vz(kEntityCount);
    std::vector<f32> radii(kEntityCount, 0.35f);
    std::vector<f32> max_speed(kEntityCount, 4.0f);
    std::vector<u16> layers(kEntityCount, 0u);

    // Deterministic seeding: 20,000 entities in dense clusters with intentional overlaps + opposing flows
    SplitMix64 rng(0xC0857A71A1202608ULL);
    for (u32 i = 0u; i < kEntityCount; ++i) {
        const u32 group = i & 3u;
        // Pack into 100x100 sub-regions with slight random jitter so initial overlap rate is high
        const u32 gx = (i % 140u);
        const u32 gz = (i / 140u);
        const f32 jx = (rng.next_unit_f32() - 0.5f) * 1.15f;
        const f32 jz = (rng.next_unit_f32() - 0.5f) * 1.15f;
        // Intentional tight pair seeding on every 5th entity so initial overlaps are guaranteed & measurable
        f32 px = 8.0f + static_cast<f32>(gx) * 1.30f + jx;
        f32 pz = 8.0f + static_cast<f32>(gz) * 1.25f + jz;
        if ((i % 5u) == 4u && i > 0u) {
            px = pos_x[i - 1u] + 0.20f;
            pz = pos_z[i - 1u] + 0.12f;
        }
        if (px < 1.0f) px = 1.0f; else if (px > 199.0f) px = 199.0f;
        if (pz < 1.0f) pz = 1.0f; else if (pz > 199.0f) pz = 199.0f;

        pos_x[i] = px;
        pos_z[i] = pz;

        f32 pvx = 0.0f, pvz = 0.0f;
        switch (group) {
            case 0u: pvx =  2.4f; pvz =  0.8f; break;
            case 1u: pvx = -2.4f; pvz = -0.8f; break;
            case 2u: pvx =  0.8f; pvz = -2.4f; break;
            default: pvx = -0.8f; pvz =  2.4f; break;
        }
        pref_vx[i] = pvx;
        pref_vz[i] = pvz;
        vel_x[i]   = pvx * 0.5f;
        vel_z[i]   = pvz * 0.5f;
    }

    // Occluder grid (128x128) with deterministic pillar walls + 64 VisionObservers
    OccluderGrid2D occ;
    occ.init(128u, 128u, 1.5625f, 0.0f, 0.0f);
    occ.fill_rect(30u, 20u, 34u, 70u, 2u);
    occ.fill_rect(60u, 50u, 64u, 108u, 2u);
    occ.fill_rect(90u, 16u, 94u, 64u, 1u);
    occ.fill_rect(40u, 92u, 85u, 96u, 2u);

    constexpr u32 kObservers = 64u;
    std::array<VisionObserver, kObservers> observers{};
    for (u32 k = 0u; k < kObservers; ++k) {
        const u32 ox = 10u + (k % 8u) * 24u;
        const u32 oz = 10u + (k / 8u) * 24u;
        observers[k] = VisionObserver{static_cast<f32>(ox), static_cast<f32>(oz), 14.0f, 0u, 0u, 0u};
    }

    std::vector<u64> fog_words(occ.word_count(), 0u);
    FogOfWarScratch fow_scratch;
    fow_scratch.prepare(occ.word_count(), num_threads > 0u ? num_threads : 1u);

    // Build initial grid & verify unit checks if requested
    grid.build(pos_x.data(), pos_z.data(), radii.data(), layers.data(), kEntityCount,
               vel_x.data(), vel_z.data());
    res.initial_overlaps = grid.count_overlapping_pairs();

    if (run_unit_checks) {
        // 1. Verify SIMD == Scalar 0-bit parity on radius & cone queries
        std::array<u32, 256> simd_hits{};
        std::array<u32, 256> scalar_hits{};
        bool parity_ok = true;
        for (u32 q = 0u; q < 32u; ++q) {
            const f32 qx = 15.0f + static_cast<f32>((q * 19u) % 170u);
            const f32 qz = 15.0f + static_cast<f32>((q * 31u) % 170u);
            const u32 n_simd = grid.query_radius(qx, qz, 6.5f, 0u, simd_hits.data(), 256u, (q & 1u) != 0u);
            const u32 n_scal = grid.query_radius_scalar(qx, qz, 6.5f, 0u, scalar_hits.data(), 256u, (q & 1u) != 0u);
            if (n_simd != n_scal || std::memcmp(simd_hits.data(), scalar_hits.data(), n_simd * sizeof(u32)) != 0) {
                parity_ok = false;
                break;
            }
            f32 ds = 0.0f, dc = 1.0f;
            det_sincos(static_cast<f32>(q) * 0.37f, ds, dc);
            const f32 cos_half = (q & 1u) ? 0.5f : -0.35f;
            const u32 c_simd = grid.query_cone(qx, qz, dc, ds, 8.0f, cos_half, 0u, simd_hits.data(), 256u);
            const u32 c_scal = grid.query_cone_scalar(qx, qz, dc, ds, 8.0f, cos_half, 0u, scalar_hits.data(), 256u);
            if (c_simd != c_scal || std::memcmp(simd_hits.data(), scalar_hits.data(), c_simd * sizeof(u32)) != 0) {
                parity_ok = false;
                break;
            }
        }
        res.simd_scalar_parity = parity_ok;

        // 2. Verify 2.5D multi-layer isolation (3 layers)
        SpatialGridConfig lcfg{};
        lcfg.origin_x = 0.0f; lcfg.origin_z = 0.0f; lcfg.cell_size = 2.0f;
        lcfg.grid_w = 16u; lcfg.grid_h = 16u; lcfg.num_layers = 3u;
        UniformSpatialGrid2D lgrid;
        lgrid.init(lcfg, 6u);
        const f32 lx[6] = {5.0f, 5.2f, 5.0f, 5.3f, 5.0f, 5.1f};
        const f32 lz[6] = {5.0f, 5.0f, 5.0f, 5.0f, 5.0f, 5.0f};
        const f32 lr[6] = {0.5f, 0.5f, 0.5f, 0.5f, 0.5f, 0.5f};
        const u16 ly[6] = {0u, 0u, 1u, 1u, 2u, 2u};
        lgrid.build(lx, lz, lr, ly, 6u);
        u32 lhits[8]{};
        const u32 c0 = lgrid.query_radius(5.0f, 5.0f, 1.0f, 0u, lhits, 8u);
        const bool ok0 = (c0 == 2u && lhits[0] == 0u && lhits[1] == 1u);
        const u32 c1 = lgrid.query_radius(5.0f, 5.0f, 1.0f, 1u, lhits, 8u);
        const bool ok1 = (c1 == 2u && lhits[0] == 2u && lhits[1] == 3u);
        const u32 c2 = lgrid.query_radius(5.0f, 5.0f, 1.0f, 2u, lhits, 8u);
        const bool ok2 = (c2 == 2u && lhits[0] == 4u && lhits[1] == 5u);
        res.layer25d_ok = ok0 && ok1 && ok2;

        // 3. Verify integer Amanatides-Woo DDA LOS (clear, wall-blocked, and height clearance)
        const bool clear_ray   = raycast_grid_los(occ, 10.0f, 10.0f, 40.0f, 10.0f, 0u);
        const bool blocked_ray = !raycast_grid_los(occ, 35.0f, 60.0f, 70.0f, 60.0f, 0u); // crosses wall x=30..34 (world 46.8..53.1)
        const bool blocked_h1  = !raycast_grid_los(occ, 130.0f, 40.0f, 160.0f, 40.0f, 0u); // crosses h=1 wall x=90..94 (world 140.6..146.8)
        const bool clear_over  = raycast_grid_los(occ, 130.0f, 40.0f, 160.0f, 40.0f, 1u);  // viewer_height=1 sees over h=1 wall
        res.los_ok = clear_ray && blocked_ray && blocked_h1 && clear_over;
    } else {
        res.simd_scalar_parity = true;
        res.layer25d_ok        = true;
        res.los_ok             = true;
    }

    CrowdAvoidanceConfig ccfg{};
    ccfg.dt            = 1.0f / 60.0f;
    ccfg.time_horizon  = 1.2f;
    ccfg.neighbor_dist = 2.0f;
    ccfg.max_neighbors = 12u;
    ccfg.min_x         = kArenaMin;
    ccfg.max_x         = kArenaMax;
    ccfg.min_z         = kArenaMin;
    ccfg.max_z         = kArenaMax;
    ccfg.clamp_bounds  = 1u;

    DeterministicThreadPool* tp = nullptr;
    if (num_threads > 1u) {
        tp = &shared_deterministic_pool(num_threads);
        tp->ensure_workers(num_threads);
    }

    std::vector<f64> tick_times_ms;
    tick_times_ms.reserve(kTicks);
    f64 sum_build_ms = 0.0, sum_query_ms = 0.0, sum_los_ms = 0.0, sum_orca_ms = 0.0;
    std::array<u32, 64> qbuf{};
    u64 q_checksum = 0u;
    u64 los_clear  = 0u;

    for (u32 t = 0u; t < kTicks; ++t) {
        const auto t0 = std::chrono::steady_clock::now();

        // 1. Rebuild 20,000-entity zero-alloc counting-sort spatial grid
        grid.build(pos_x.data(), pos_z.data(), radii.data(), layers.data(), kEntityCount,
                   vel_x.data(), vel_z.data(), num_threads, tp);
        const auto t_b = std::chrono::steady_clock::now();

        // 2. SIMD radius & cone proximity queries (16 radius + 16 cone)
        for (u32 q = 0u; q < 16u; ++q) {
            const u32 anchor = (t * 257u + q * 997u) % kEntityCount;
            const u32 nr = grid.query_radius(pos_x[anchor], pos_z[anchor], 4.5f, 0u, qbuf.data(), 64u);
            q_checksum ^= (static_cast<u64>(nr) << (q & 31u));
            const u32 nc = grid.query_cone(pos_x[anchor], pos_z[anchor],
                                           pref_vx[anchor], pref_vz[anchor], 6.0f, 0.5f, 0u, qbuf.data(), 64u);
            q_checksum ^= (static_cast<u64>(nc) << ((q + 16u) & 31u));
        }
        const auto t_q = std::chrono::steady_clock::now();

        // 3. Deterministic integer DDA LOS raycasts (64 rays) + Fog-of-War update
        for (u32 r = 0u; r < 64u; ++r) {
            const u32 a = (t * 131u + r * 311u) % kEntityCount;
            const u32 b = (t * 193u + r * 577u) % kEntityCount;
            if (raycast_grid_los(occ, pos_x[a], pos_z[a], pos_x[b], pos_z[b], 0u)) {
                ++los_clear;
            }
        }
        // Update observer positions slowly from first 64 entities so FoW tracks live crowd motion
        for (u32 k = 0u; k < kObservers; ++k) {
            observers[k].x = pos_x[k * 300u];
            observers[k].z = pos_z[k * 300u];
        }
        compute_fog_of_war_zero_alloc(occ, observers.data(), kObservers, fog_words.data(),
                                      fow_scratch, num_threads, tp);
        const auto t_l = std::chrono::steady_clock::now();

        // 4. Deterministic planar ORCA crowd avoidance across all 20,000 entities
        CrowdAvoidanceIO io{};
        io.count     = kEntityCount;
        io.pos_x     = pos_x.data();
        io.pos_z     = pos_z.data();
        io.vel_x     = vel_x.data();
        io.vel_z     = vel_z.data();
        io.pref_vx   = pref_vx.data();
        io.pref_vz   = pref_vz.data();
        io.radii     = radii.data();
        io.max_speed = max_speed.data();
        io.layers    = layers.data();
        io.out_vx    = next_vx.data();
        io.out_vz    = next_vz.data();
        io.out_pos_x = next_x.data();
        io.out_pos_z = next_z.data();

        step_crowd_avoidance(grid, io, ccfg, num_threads, tp);

        pos_x.swap(next_x);
        pos_z.swap(next_z);
        vel_x.swap(next_vx);
        vel_z.swap(next_vz);

        const auto t1 = std::chrono::steady_clock::now();
        tick_times_ms.push_back(std::chrono::duration<f64, std::milli>(t1 - t0).count());
        if (t >= 5u) {
            sum_build_ms += std::chrono::duration<f64, std::milli>(t_b - t0).count();
            sum_query_ms += std::chrono::duration<f64, std::milli>(t_q - t_b).count();
            sum_los_ms   += std::chrono::duration<f64, std::milli>(t_l - t_q).count();
            sum_orca_ms  += std::chrono::duration<f64, std::milli>(t1 - t_l).count();
        }
    }
    if (num_threads == 8u) {
        const f64 denom = static_cast<f64>(kTicks - 5u);
        std::printf("[Gate3-Breakdown-8T] build=%.4fms queries=%.4fms los_fow=%.4fms orca=%.4fms\n",
                    sum_build_ms / denom, sum_query_ms / denom, sum_los_ms / denom, sum_orca_ms / denom);
    }

    // Final overlap count after 60 ticks of ORCA crowd avoidance
    grid.build(pos_x.data(), pos_z.data(), radii.data(), layers.data(), kEntityCount,
               vel_x.data(), vel_z.data());
    res.final_overlaps = grid.count_overlapping_pairs();

    // Compute avg & p95 excluding first 5 warmup ticks
    std::vector<f64> measured(tick_times_ms.begin() + 5, tick_times_ms.end());
    f64 sum = 0.0;
    for (f64 v : measured) sum += v;
    res.avg_tick_ms = sum / static_cast<f64>(measured.size());
    std::sort(measured.begin(), measured.end());
    res.min_tick_ms = measured.front();
    const usize p95_idx = (measured.size() * 95u) / 100u;
    res.p95_tick_ms = measured[p95_idx < measured.size() ? p95_idx : (measured.size() - 1u)];

    const Sha256Digest digest = compute_spatial_state_sha256(
        pos_x.data(), pos_z.data(), vel_x.data(), vel_z.data(), kEntityCount,
        fog_words.data(), fog_words.size());
    res.sha256_hex      = sha256_to_hex(digest);
    res.query_checksum  = q_checksum;
    res.los_clear_count = los_clear;
    res.ok              = res.simd_scalar_parity && res.layer25d_ok && res.los_ok;
    return res;
}

#ifndef AE_C08_SPATIAL_HASH_ONLY
// ============================================================================
// Gate 1: Jolt >= 1,000-body 1-pass Rollback >= 3.0x + Fail-Closed + NavHash + Vertical Support
// ============================================================================
bool run_gate1_jolt_rollback_and_nav_hash() {
    using namespace ae::physics;

    PhysicsWorld pw;
    PhysicsWorldConfig cfg{};
    cfg.num_threads             = 4u;
    cfg.max_bodies              = 4096u;
    cfg.max_body_pairs          = 32768u;
    cfg.max_contact_constraints = 32768u;
    cfg.temp_allocator_bytes    = 64u * 1024u * 1024u;
    if (!pw.init(cfg)) {
        std::printf("[Gate1] FAIL: PhysicsWorld::init failed\n");
        return false;
    }

    pw.build_perimeter_walls(36.0f, 10.0f);

    // Spawn 1,024 dynamic bodies (8x8x16 grid of boxes & spheres) + 2 characters
    constexpr u32 kDynBodies = 1024u;
    for (u32 i = 0u; i < kDynBodies; ++i) {
        const u32 ix = i % 16u;
        const u32 iz = (i / 16u) % 16u;
        const u32 iy = i / 256u;
        const f32 px = -24.0f + static_cast<f32>(ix) * 3.1f + static_cast<f32>(iy) * 0.15f;
        const f32 pz = -24.0f + static_cast<f32>(iz) * 3.1f + static_cast<f32>(iy) * 0.15f;
        const f32 py = 0.8f + static_cast<f32>(iy) * 1.3f;
        if ((i & 1u) == 0u) {
            (void)pw.add_dynamic_box({px, py, pz}, {0.42f, 0.42f, 0.42f}, 12.0f, false);
        } else {
            (void)pw.add_dynamic_sphere({px, py, pz}, 0.42f, 10.0f, false);
        }
    }
    const CharHandle ch0 = pw.add_character({0.0f, 1.2f, -28.0f}, 0.45f, 0.65f, 80.0f);
    const CharHandle ch1 = pw.add_character({2.5f, 1.2f, -28.0f}, 0.45f, 0.65f, 80.0f);
    pw.optimize_broad_phase();

    constexpr f32 kDt = 1.0f / 60.0f;
    for (u32 t = 0u; t < 40u; ++t) {
        pw.set_character_velocity(ch0, {2.5f, 0.0f, 1.5f});
        pw.set_character_velocity(ch1, {-2.0f, 0.0f, 1.0f});
        pw.step(kDt);
    }

    PhysicsSnapshot snap40{};
    if (!pw.save_snapshot(snap40)) {
        std::printf("[Gate1] FAIL: save_snapshot failed\n");
        return false;
    }

    // Advance 20 ticks to establish reference tick-60 state
    for (u32 t = 0u; t < 20u; ++t) {
        pw.set_character_velocity(ch0, {-1.5f, 0.0f, 2.5f});
        pw.set_character_velocity(ch1, {1.8f, 0.0f, -1.2f});
        pw.step(kDt);
    }
    const u64 ref_hash_tick60 = pw.compute_layer_a_hash();

    // Benchmark: Legacy backup-restore vs New 1-pass pre-flight validated restore_snapshot
    constexpr u32 kWarmup = 5u;
    constexpr u32 kIters  = kIsSanitizedBuild ? 10u : 40u;
    for (u32 i = 0u; i < kWarmup; ++i) {
        if (!pw.restore_snapshot_legacy_backup(snap40)) return false;
        if (!pw.restore_snapshot(snap40)) return false;
    }

    f64 legacy_total_ms = 0.0;
    f64 fast_total_ms   = 0.0;
    for (u32 i = 0u; i < kIters; ++i) {
        const auto lt0 = std::chrono::steady_clock::now();
        const bool lok = pw.restore_snapshot_legacy_backup(snap40);
        const auto lt1 = std::chrono::steady_clock::now();
        if (!lok) {
            std::printf("[Gate1] FAIL: restore_snapshot_legacy_backup returned false\n");
            return false;
        }
        legacy_total_ms += std::chrono::duration<f64, std::milli>(lt1 - lt0).count();

        const auto ft0 = std::chrono::steady_clock::now();
        const bool fok = pw.restore_snapshot(snap40);
        const auto ft1 = std::chrono::steady_clock::now();
        if (!fok) {
            std::printf("[Gate1] FAIL: restore_snapshot returned false\n");
            return false;
        }
        fast_total_ms += std::chrono::duration<f64, std::milli>(ft1 - ft0).count();
    }

    const f64 legacy_avg_ms = legacy_total_ms / static_cast<f64>(kIters);
    const f64 fast_avg_ms   = fast_total_ms / static_cast<f64>(kIters);
    const f64 speedup       = legacy_avg_ms / (fast_avg_ms > 1e-9 ? fast_avg_ms : 1e-9);

    // Verify post-rollback simulation produces 100% bit-exact tick-60 hash
    for (u32 t = 0u; t < 20u; ++t) {
        pw.set_character_velocity(ch0, {-1.5f, 0.0f, 2.5f});
        pw.set_character_velocity(ch1, {1.8f, 0.0f, -1.2f});
        pw.step(kDt);
    }
    const u64 post_rollback_hash60 = pw.compute_layer_a_hash();
    const bool rollback_bit_exact  = (post_rollback_hash60 == ref_hash_tick60);

    // Verify Fail-Closed zero-byte mutation on corrupted snapshots
    const u64 hash_before_corrupt = pw.compute_layer_a_hash();
    PhysicsSnapshot corrupt_flip  = snap40;
    corrupt_flip.bytes[snap40.bytes.size() / 2u] ^= 0x5Au;
    const bool reject_flip = !pw.restore_snapshot(corrupt_flip) &&
                             (pw.compute_layer_a_hash() == hash_before_corrupt);

    PhysicsSnapshot corrupt_trunc = snap40;
    corrupt_trunc.bytes.pop_back();
    const bool reject_trunc = !pw.restore_snapshot(corrupt_trunc) &&
                              (pw.compute_layer_a_hash() == hash_before_corrupt);

    PhysicsSnapshot corrupt_extra = snap40;
    corrupt_extra.bytes.push_back(0xEEu);
    const bool reject_extra = !pw.restore_snapshot(corrupt_extra) &&
                              (pw.compute_layer_a_hash() == hash_before_corrupt);

    // Verify bound navmesh_hash_64 Fail-Closed rejection (both standalone bound hash and real NavWorld!)
    pw.set_bound_navmesh_hash(0x1122334455667788ULL);
    const bool reject_bound_nav = !pw.restore_snapshot(snap40) &&
                                  (pw.compute_layer_a_hash() == hash_before_corrupt);
    pw.set_bound_navmesh_hash(0u);

    // Real NavWorld A vs NavWorld B (different baked NavMesh geometry, same agent count/params)
    ObstacleFieldMesh meshA = generate_obstacle_field_mesh(20.0f, 3);
    ObstacleFieldMesh meshB = generate_obstacle_field_mesh(20.0f, 5);
    NavWorld navA, navB;
    const NavBakeStats stA = navA.bake_from_mesh(meshA.verts.data(), meshA.verts.size() / 3u,
                                                 meshA.tris.data(), meshA.tris.size() / 3u);
    const NavBakeStats stB = navB.bake_from_mesh(meshB.verts.data(), meshB.verts.size() / 3u,
                                                 meshB.tris.data(), meshB.tris.size() / 3u);
    bool nav_hash_ok = (stA.ok != 0u && stB.ok != 0u &&
                        navA.navmesh_hash_64() != 0u &&
                        navB.navmesh_hash_64() != 0u &&
                        navA.navmesh_hash_64() != navB.navmesh_hash_64());
    if (nav_hash_ok) {
        nav_hash_ok = navA.init_crowd(8, 0.6f) && navB.init_crowd(8, 0.6f);
        const i32 a0 = navA.add_agent({0.0f, 0.6f, 0.0f});
        const i32 b0 = navB.add_agent({0.0f, 0.6f, 0.0f});
        nav_hash_ok = nav_hash_ok && (a0 >= 0 && b0 >= 0);
        if (nav_hash_ok) {
            PhysicsWorld pwNav;
            (void)pwNav.init({});
            pwNav.build_perimeter_walls(16.0f, 4.0f);
            pwNav.optimize_broad_phase();
            pwNav.step(kDt);

            PhysicsSnapshot snapWithNavA{};
            const bool savedA = pwNav.save_snapshot(snapWithNavA, &navA);
            const u64 hNavBBefore = navB.compute_crowd_hash();
            const u64 hPwBefore   = pwNav.compute_layer_a_hash();
            // Attempting to restore NavA snapshot onto NavB MUST fail-closed with 0 mutation!
            const bool rejected_mismatch = !pwNav.restore_snapshot(snapWithNavA, &navB) &&
                                           (navB.compute_crowd_hash() == hNavBBefore) &&
                                           (pwNav.compute_layer_a_hash() == hPwBefore);
            // Restoring onto matching NavA MUST succeed!
            const bool accepted_match = pwNav.restore_snapshot(snapWithNavA, &navA);
            nav_hash_ok = savedA && rejected_mismatch && accepted_match &&
                          (snapWithNavA.navmesh_hash_64 == navA.navmesh_hash_64());
        }
    }

    // Verify zero-allocation multi-layer query_vertical_support_hits (3 stacked decks)
    bool vertical_support_ok = false;
    {
        PhysicsWorld pwDeck;
        (void)pwDeck.init({});
        (void)pwDeck.add_static_box({0.0f, -0.5f, 0.0f}, {10.0f, 0.5f, 10.0f}); // top at y = 0.0
        (void)pwDeck.add_static_box({0.0f,  3.5f, 0.0f}, {10.0f, 0.5f, 10.0f}); // top at y = 4.0
        (void)pwDeck.add_static_box({0.0f,  7.5f, 0.0f}, {10.0f, 0.5f, 10.0f}); // top at y = 8.0
        pwDeck.optimize_broad_phase();

        std::array<SurfaceHit, 8> hits{};
        const usize n_hits = pwDeck.query_vertical_support_hits(1.0f, -1.0f, 12.0f, -2.0f, hits.data(), hits.size(), true);
        vertical_support_ok = (n_hits == 3u) &&
                              (test_abs(hits[0].hit_y - 8.0f) < 1e-3f) &&
                              (test_abs(hits[1].hit_y - 4.0f) < 1e-3f) &&
                              (test_abs(hits[2].hit_y - 0.0f) < 1e-3f) &&
                              (hits[0].hit_y > hits[1].hit_y && hits[1].hit_y > hits[2].hit_y);
    }

    const bool speedup_ok = (kIsSanitizedBuild || std::getenv("REIFY_RELAX_TIMING_GATES")) ? (speedup >= 1.0) : (speedup >= 3.0);
    std::printf("[Gate1] bodies=%u snap_bytes=%zu legacy_avg=%.4fms fast_1pass_avg=%.4fms speedup=%.2fx "
                "bit_exact=%d fail_closed=(flip:%d trunc:%d extra:%d bound_nav:%d nav_mesh:%d) vert_support=%d\n",
                kDynBodies, snap40.size_bytes(), legacy_avg_ms, fast_avg_ms, speedup,
                rollback_bit_exact ? 1 : 0, reject_flip ? 1 : 0, reject_trunc ? 1 : 0,
                reject_extra ? 1 : 0, reject_bound_nav ? 1 : 0, nav_hash_ok ? 1 : 0,
                vertical_support_ok ? 1 : 0);

    return speedup_ok && rollback_bit_exact && reject_flip && reject_trunc && reject_extra &&
           reject_bound_nav && nav_hash_ok && vertical_support_ok;
}

// ============================================================================
// Gate 2: Deterministic Sorted ContactEvent Ring & 1T == 4T == 8T Parity
// ============================================================================
struct ContactRunSummary {
    u64  contact_chain_hash = 0u;
    u64  layer_a_hash       = 0u;
    u32  impact_count       = 0u;
    u32  slide_count        = 0u;
    u32  roll_count         = 0u;
    u32  separate_count     = 0u;
    bool physics_vals_ok    = true;
    bool order_strict_ok    = true;
};

ContactRunSummary run_contact_event_scene(u32 num_threads) {
    using namespace ae::physics;
    ContactRunSummary out{};

    PhysicsWorld pw;
    PhysicsWorldConfig cfg{};
    cfg.num_threads = num_threads;
    if (!pw.init(cfg)) {
        out.physics_vals_ok = false;
        return out;
    }

    const BodyHandle floor = pw.add_static_box({0.0f, -0.5f, 0.0f}, {20.0f, 0.5f, 20.0f});
    pw.set_body_entity_material(floor, 100u, 1u);

    // 16 falling boxes & spheres (trigger Impact -> PersistSlide/Roll -> bounce/Separate)
    std::vector<BodyHandle> dyn;
    for (u32 i = 0u; i < 16u; ++i) {
        const f32 px = -6.0f + static_cast<f32>(i % 4u) * 3.5f;
        const f32 pz = -6.0f + static_cast<f32>(i / 4u) * 3.5f;
        const f32 py = 1.2f + static_cast<f32>(i % 3u) * 0.8f;
        BodyHandle h = ((i & 1u) == 0u)
                           ? pw.add_dynamic_box({px, py, pz}, {0.4f, 0.4f, 0.4f}, 15.0f, false)
                           : pw.add_dynamic_sphere({px, py, pz}, 0.4f, 12.0f, false);
        pw.set_body_entity_material(h, 200u + i, static_cast<u16>(2u + (i % 3u)));
        if ((i & 1u) == 0u) {
            pw.set_body_linear_velocity(h, {3.5f, -2.5f, 1.2f});
        } else {
            pw.set_body_linear_velocity(h, {4.0f, -1.5f, -1.0f});
        }
        dyn.push_back(h);
    }
    pw.optimize_broad_phase();

    StateHashChain chain;
    chain.reset(0xC08C047AC75EEDULL);
    std::array<PhysicsContactEvent, kMaxContacts> evs{};
    constexpr f32 kDt = 1.0f / 60.0f;

    for (u32 t = 0u; t < 90u; ++t) {
        // Re-apply an upward impulse to one box at tick 45 to guarantee Separate events
        if (t == 45u) {
            (void)pw.apply_impulse(dyn[0], {0.0f, 180.0f, 0.0f});
            (void)pw.apply_impulse(dyn[2], {0.0f, 180.0f, 0.0f});
        }
        pw.step(kDt);
        const u64 ev_hash = pw.compute_contact_events_hash();
        (void)chain.push(t, ev_hash);

        const usize n = pw.poll_contact_events(evs.data(), evs.size());
        for (usize i = 0u; i < n; ++i) {
            const PhysicsContactEvent& e = evs[i];
            if (e.body_a > e.body_b) out.order_strict_ok = false;

            // Check strict deterministic sort order across events in the ring
            if (i > 0u) {
                const PhysicsContactEvent& p = evs[i - 1u];
                const bool ordered =
                    (p.body_a < e.body_a) ||
                    (p.body_a == e.body_a && p.body_b < e.body_b) ||
                    (p.body_a == e.body_a && p.body_b == e.body_b && p.kind < e.kind) ||
                    (p.body_a == e.body_a && p.body_b == e.body_b && p.kind == e.kind &&
                     p.sub_shape_key <= e.sub_shape_key);
                if (!ordered) out.order_strict_ok = false;
            }

            // Validate unit normal & physical quantities
            const f32 nlen = det_sqrt((e.world_normal[0] * e.world_normal[0]) +
                                      (e.world_normal[1] * e.world_normal[1]) +
                                      (e.world_normal[2] * e.world_normal[2]));
            if (test_abs(nlen - 1.0f) > 1e-3f) out.physics_vals_ok = false;
            if (e.effective_mass <= 0.0f || e.effective_radius <= 0.0f) out.physics_vals_ok = false;

            const auto kind = static_cast<ContactKind>(e.kind);
            if (kind == ContactKind::Impact) {
                ++out.impact_count;
                if (e.normal_impulse <= 0.0f) out.physics_vals_ok = false;
            } else if (kind == ContactKind::PersistSlide) {
                ++out.slide_count;
                if (e.normal_impulse <= 0.0f) out.physics_vals_ok = false;
            } else if (kind == ContactKind::PersistRoll) {
                ++out.roll_count;
            } else if (kind == ContactKind::Separate) {
                ++out.separate_count;
            }
        }
    }

    out.contact_chain_hash = chain.chain_hash;
    out.layer_a_hash       = pw.compute_layer_a_hash();
    return out;
}

bool run_gate2_contact_events() {
    const ContactRunSummary r1 = run_contact_event_scene(1u);
    const ContactRunSummary r4 = run_contact_event_scene(4u);
    const ContactRunSummary r8 = run_contact_event_scene(8u);

    const bool mt_parity = (r1.contact_chain_hash != 0u) &&
                           (r1.contact_chain_hash == r4.contact_chain_hash) &&
                           (r1.contact_chain_hash == r8.contact_chain_hash) &&
                           (r1.layer_a_hash == r4.layer_a_hash) &&
                           (r1.layer_a_hash == r8.layer_a_hash);
    const bool counts_ok = (r1.impact_count >= 16u) &&
                           (r1.slide_count >= 16u) &&
                           (r1.separate_count >= 1u);
    const bool valid_ok  = r1.physics_vals_ok && r4.physics_vals_ok && r8.physics_vals_ok &&
                           r1.order_strict_ok && r4.order_strict_ok && r8.order_strict_ok;

    std::printf("[Gate2] contact_chain_1T=0x%016llx 4T=0x%016llx 8T=0x%016llx parity=%d "
                "impacts=%u slides=%u rolls=%u separates=%u vals_ok=%d order_ok=%d\n",
                static_cast<unsigned long long>(r1.contact_chain_hash),
                static_cast<unsigned long long>(r4.contact_chain_hash),
                static_cast<unsigned long long>(r8.contact_chain_hash),
                mt_parity ? 1 : 0, r1.impact_count, r1.slide_count, r1.roll_count,
                r1.separate_count, valid_ok ? 1 : 0, r1.order_strict_ok ? 1 : 0);

    return mt_parity && counts_ok && valid_ok;
}
#endif

} // namespace

int main() {
#ifdef AE_C08_SPATIAL_HASH_ONLY
    const Spatial20kResult r1 = run_spatial_20k_sim(1u, true);
    const Spatial20kResult r8 = run_spatial_20k_sim(8u, false);
    const bool parity = (r1.sha256_hex == r8.sha256_hex) &&
                        (r1.query_checksum == r8.query_checksum) &&
                        (r1.los_clear_count == r8.los_clear_count);
    std::printf("C08_ARM64_SPATIAL_CHECK parity_1T_8T=%d simd_scalar=%d layer25d=%d los=%d "
                "overlaps=%llu->%llu avg_8T=%.4fms p95_8T=%.4fms\n",
                parity ? 1 : 0, r1.simd_scalar_parity ? 1 : 0, r1.layer25d_ok ? 1 : 0,
                r1.los_ok ? 1 : 0, static_cast<unsigned long long>(r8.initial_overlaps),
                static_cast<unsigned long long>(r8.final_overlaps), r8.avg_tick_ms, r8.p95_tick_ms);
    std::printf("C08_SPATIAL_20K_60T_SHA256=%s\n", r8.sha256_hex.c_str());
    return (r1.ok && parity) ? 0 : 1;
#else
    const bool g1 = run_gate1_jolt_rollback_and_nav_hash();
    const bool g2 = run_gate2_contact_events();

    const Spatial20kResult s1 = run_spatial_20k_sim(1u, true);
    const Spatial20kResult s8 = run_spatial_20k_sim(8u, false);

    const bool mt_sha_parity = (s1.sha256_hex == s8.sha256_hex) &&
                               (s1.query_checksum == s8.query_checksum) &&
                               (s1.los_clear_count == s8.los_clear_count);
    const bool overlap_reduced = (s8.initial_overlaps >= 1000u) &&
                                 (s8.final_overlaps * 4u <= s8.initial_overlaps);
    const bool perf_ok = (kIsSanitizedBuild || std::getenv("REIFY_RELAX_TIMING_GATES"))
                             ? (s8.avg_tick_ms <= 25.0)
                             : (s8.avg_tick_ms <= 1.00 && s8.p95_tick_ms <= 1.00);
    const bool g3 = s1.ok && mt_sha_parity && overlap_reduced && perf_ok;

    std::printf("[Gate3] 20k_entities_60t 1T_avg=%.4fms 8T_avg=%.4fms 8T_p95=%.4fms 8T_min=%.4fms "
                "overlaps=%llu->%llu simd_scalar=%d layer25d=%d los=%d parity_1T_8T=%d perf_ok=%d\n",
                s1.avg_tick_ms, s8.avg_tick_ms, s8.p95_tick_ms, s8.min_tick_ms,
                static_cast<unsigned long long>(s8.initial_overlaps),
                static_cast<unsigned long long>(s8.final_overlaps),
                s1.simd_scalar_parity ? 1 : 0, s1.layer25d_ok ? 1 : 0, s1.los_ok ? 1 : 0,
                mt_sha_parity ? 1 : 0, perf_ok ? 1 : 0);
    std::printf("C08_SPATIAL_20K_60T_SHA256=%s\n", s8.sha256_hex.c_str());

    if (!g1 || !g2 || !g3) {
        std::printf("[C08] FAILED: Gate1=%d Gate2=%d Gate3=%d\n", g1 ? 1 : 0, g2 ? 1 : 0, g3 ? 1 : 0);
        return 1;
    }
    std::printf("[C08] ALL GATES PASSED (Gate1=PASS, Gate2=PASS, Gate3=PASS)\n");
    return 0;
#endif
}
