#pragma once
// tests/verify/c24_composite_sim.hpp — Wave 5 C24 High-Density 3,072-Entity Composite CPU Endurance Kernel
// Combines ae::sim::spatial (3,072 entities + DDA LOS/FoW + ORCA), StepperV3, multi-layer Jolt PhysicsWorld,
// ae::motion (32-bone biped gait/strike/hitstop), ae::acoustics (Hertz modal/friction/debris + ER24 + 8ch FDN),
// ae::vfx (SIMD particles + Catmull-Rom ribbons + projected decals), and RealDiskAsyncStreamer in 1 session.

#include "ae/anim/motion.hpp"
#include "ae/anim/physics_contact_bridge.hpp"
#include "ae/audio/acoustics.hpp"
#include "ae/audio/acoustics_sheet.hpp"
#include "ae/audio/physics_contact_bridge.hpp"
#include "ae/core/det_math.hpp"
#include "ae/core/hash.hpp"
#include "ae/core/thread_pool.hpp"
#include "ae/physics/physics_world.hpp"
#include "ae/session/session.hpp"
#include "ae/sha256.hpp"
#include "ae/sim/spatial.hpp"
#include "ae/vfx/vfx_sim.hpp"
#include "ae/world/aepak.hpp"
#include "ae/world/streamer.hpp"
#include "ae/world/world_gen.hpp"

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <sstream>
#include <string>
#include <vector>

#if defined(__linux__)
#  include <malloc.h>
#endif

namespace ae::c24 {

inline constexpr uint32_t kCrowdEntities   = 3072u;
inline constexpr uint32_t kNumThreads      = 8u;
inline constexpr float    kFixedDt         = 1.0f / 60.0f;

struct MemCheckpoint {
    uint64_t tick                 = 0u;
    uint64_t engine_bytes         = 0u; // Streamer resident + latency ring + CompositeWorldState + StepperV3 buffers
    uint64_t engine_fixed_bytes   = 0u; // Non-streamer fixed engine/sim/session buffers (excluding dynamic LRU cache fill)
    uint64_t streamer_res_bytes   = 0u;
    int64_t  anon_rss_bytes       = -1;
    int64_t  total_rss_bytes      = -1;
    int64_t  heap_live_bytes      = -1;
};

inline ae::acoustics::RoomAcousticsParams makeRoomCloset() noexcept {
    ae::acoustics::RoomAcousticsParams r{};
    r.dims_m[0] = 3.2f; r.dims_m[1] = 2.4f; r.dims_m[2] = 3.0f;
    r.absorption_3band[0] = 0.220f; r.absorption_3band[1] = 0.238f; r.absorption_3band[2] = 0.290f;
    r.air_damp = 0.0010f; r.outdoor_openness_01 = 0.0f;
    r.source_pos_m[0] = 1.0f; r.source_pos_m[1] = 1.2f; r.source_pos_m[2] = 0.9f;
    r.listener_pos_m[0] = 2.1f; r.listener_pos_m[1] = 1.4f; r.listener_pos_m[2] = 2.0f;
    return r;
}

inline ae::acoustics::RoomAcousticsParams makeRoomMediumHall() noexcept {
    ae::acoustics::RoomAcousticsParams r{};
    r.dims_m[0] = 12.0f; r.dims_m[1] = 6.0f; r.dims_m[2] = 16.0f;
    r.absorption_3band[0] = 0.185f; r.absorption_3band[1] = 0.207f; r.absorption_3band[2] = 0.255f;
    r.air_damp = 0.0008f; r.outdoor_openness_01 = 0.0f;
    r.source_pos_m[0] = 4.2f; r.source_pos_m[1] = 2.0f; r.source_pos_m[2] = 4.5f;
    r.listener_pos_m[0] = 7.8f; r.listener_pos_m[1] = 1.7f; r.listener_pos_m[2] = 11.2f;
    return r;
}

inline ae::acoustics::RoomAcousticsParams makeRoomCathedral() noexcept {
    ae::acoustics::RoomAcousticsParams r{};
    r.dims_m[0] = 20.0f; r.dims_m[1] = 14.0f; r.dims_m[2] = 30.0f;
    r.absorption_3band[0] = 0.175f; r.absorption_3band[1] = 0.190f; r.absorption_3band[2] = 0.235f;
    r.air_damp = 0.00045f; r.outdoor_openness_01 = 0.0f;
    r.source_pos_m[0] = 7.0f; r.source_pos_m[1] = 3.0f; r.source_pos_m[2] = 8.0f;
    r.listener_pos_m[0] = 13.0f; r.listener_pos_m[1] = 1.7f; r.listener_pos_m[2] = 21.0f;
    return r;
}

inline ae::acoustics::RoomAcousticsParams makeRoomOutdoor() noexcept {
    auto r = makeRoomMediumHall();
    r.outdoor_openness_01 = 1.0f;
    return r;
}

inline thread_local bool     gTrackAudioThreadAlloc = false;
inline thread_local uint64_t gAudioThreadAllocCalls = 0u;

struct EnduranceSummary {
    uint64_t ticks_executed        = 0u;
    uint32_t entity_count          = kCrowdEntities;
    double   tick_mean_ms          = 0.0;
    double   tick_p50_ms           = 0.0;
    double   tick_p95_ms           = 0.0;
    double   tick_p99_ms           = 0.0;
    uint64_t final_state_xxh3      = 0u;
    std::string chain_sha256;
    uint64_t total_physics_contacts = 0u;
    uint64_t total_acoustic_events  = 0u;
    uint64_t total_audio_samples    = 0u;
    float    audio_peak_abs         = 0.0f;
    uint64_t audio_nan_inf_count    = 0u;
    uint64_t audio_clip_count       = 0u;
    uint64_t audio_heap_allocs      = 0u;
    int      world_loads            = 0;
    int      world_evictions        = 0;
    uint64_t world_over_budget       = 0u;
    uint64_t world_peak_res_bytes    = 0u;
    uint64_t invariant_violations        = 0u;
    bool     declares_custom_invariants  = false;
    bool     has_check_invariants_hook   = false;
    uint64_t invariant_checks_executed   = 0u;
    std::string first_invariant_violation;
    double   slope_engine_b_per_tick       = 0.0;
    double   slope_engine_fixed_b_per_tick = 0.0;
    double   slope_rss_b_per_tick          = 0.0;
    double   slope_heap_b_per_tick         = 0.0;
    double   slope_engine_full_b_per_tick  = 0.0;
    double   slope_rss_full_b_per_tick     = 0.0;
    double   slope_heap_full_b_per_tick    = 0.0;
    std::vector<MemCheckpoint> checkpoints;
};

inline void readProcessMem(int64_t& outAnonRss, int64_t& outTotalRss, int64_t& outHeapLive) {
    outAnonRss = -1; outTotalRss = -1; outHeapLive = -1;
#if defined(__linux__)
    std::ifstream sr("/proc/self/smaps_rollup");
    std::string line;
    while (std::getline(sr, line)) {
        if (line.rfind("Rss:", 0) == 0) {
            std::istringstream iss(line.substr(4));
            int64_t kb = 0; if (iss >> kb) outTotalRss = kb * 1024LL;
        } else if (line.rfind("Anonymous:", 0) == 0) {
            std::istringstream iss(line.substr(10));
            int64_t kb = 0; if (iss >> kb) outAnonRss = kb * 1024LL;
        }
    }
    if (outAnonRss < 0) outAnonRss = outTotalRss;
#  if !defined(__SANITIZE_ADDRESS__)
    const struct mallinfo2 mi = ::mallinfo2();
    outHeapLive = static_cast<int64_t>(mi.uordblks);
#  endif
#endif
}

inline double percentileMs(std::vector<double> v, double p) {
    if (v.empty()) return 0.0;
    std::sort(v.begin(), v.end());
    const size_t idx = std::min(v.size() - 1u, static_cast<size_t>(std::floor(p * static_cast<double>(v.size() - 1u))));
    return v[idx];
}

inline double olsSlope(const std::vector<MemCheckpoint>& pts, int mode, uint64_t minTick) {
    auto val = [mode](const MemCheckpoint& c) -> int64_t {
        if (mode == 0) return static_cast<int64_t>(c.engine_bytes);
        if (mode == 1) return c.anon_rss_bytes;
        if (mode == 2) return c.heap_live_bytes;
        return static_cast<int64_t>(c.engine_fixed_bytes);
    };
    double mx = 0.0, my = 0.0;
    size_t n = 0u;
    for (const auto& c : pts) {
        if (c.tick < minTick) continue;
        const int64_t y = val(c);
        if (y < 0) continue;
        mx += static_cast<double>(c.tick);
        my += static_cast<double>(y);
        ++n;
    }
    // Fail closed on insufficient samples (< 3 checkpoints): never silently return 0.0!
    if (n < 3u) return std::numeric_limits<double>::quiet_NaN();
    mx /= static_cast<double>(n);
    my /= static_cast<double>(n);
    double num = 0.0, den = 0.0;
    for (const auto& c : pts) {
        if (c.tick < minTick) continue;
        const int64_t y = val(c);
        if (y < 0) continue;
        const double dx = static_cast<double>(c.tick) - mx;
        const double dy = static_cast<double>(y) - my;
        num += dx * dy;
        den += dx * dx;
    }
    return (den > 0.0) ? (num / den) : std::numeric_limits<double>::quiet_NaN();
}

struct CompositeWorldState {
    // 3,072-entity SoA crowd state
    std::vector<float>    pos_x, pos_z, vel_x, vel_z, pref_vx, pref_vz, radii, max_speed;
    std::vector<float>    out_px, out_pz, out_vx, out_vz;
    std::vector<uint16_t> layers;
    std::vector<uint8_t>  fsm_state;
    std::vector<uint32_t> query_buf;

    ae::sim::spatial::UniformSpatialGrid2D grid;
    ae::sim::spatial::OccluderGrid2D       occluders;
    ae::sim::spatial::FogOfWarScratch      fow_scratch;
    std::vector<uint64_t>                  fow_words;
    std::array<ae::sim::spatial::VisionObserver, 32> observers{};

    // Multi-layer Jolt physics + MotionKernel
    ae::physics::PhysicsWorld              physics;
    ae::motion::PhysicsWorldContactQuery   contact_query;
    ae::motion::MotionKernel               motion;
    ae::motion::WorldPose64                motion_world_pose;
    ae::motion::WorldPose64                prev_motion_world_pose;
    std::array<ae::physics::BodyHandle, 8> dyn_bodies{};
    float                                  actor_x = -6.0f;
    float                                  actor_z = 0.0f;
    float                                  actor_yaw = 0.0f;

    // Physical acoustics + VFX
    ae::acoustics::AcousticEngine          acoustics;
    uint16_t                               mat_steel = 0u, mat_stone = 1u, mat_wood = 2u;
    uint64_t                               next_acoustic_id = 1u;
    ae::vfx::VfxWorld                      vfx{16384u};
    uint32_t                               em_fire = 0u, em_spark = 1u;
    uint32_t                               rib_hand = 0u, rib_blade = 1u;
    uint32_t                               decal_cursor = 0u;
    std::vector<float>                     captured_audio_mono;

    void init(uint64_t seed) {
        pos_x.resize(kCrowdEntities); pos_z.resize(kCrowdEntities);
        vel_x.assign(kCrowdEntities, 0.0f); vel_z.assign(kCrowdEntities, 0.0f);
        pref_vx.resize(kCrowdEntities); pref_vz.resize(kCrowdEntities);
        out_px.resize(kCrowdEntities); out_pz.resize(kCrowdEntities);
        out_vx.resize(kCrowdEntities); out_vz.resize(kCrowdEntities);
        radii.assign(kCrowdEntities, 0.42f);
        max_speed.assign(kCrowdEntities, 4.2f);
        layers.assign(kCrowdEntities, 0u);
        fsm_state.assign(kCrowdEntities, 0u);
        query_buf.resize(256u);

        // Deterministic ring + grid placement for 3,072 entities around central multi-layer landmark
        for (uint32_t i = 0u; i < kCrowdEntities; ++i) {
            const uint32_t ring = i / 64u;
            const uint32_t slot = i % 64u;
            const float ang = (static_cast<float>(slot) / 64.0f) * 6.2831853f + static_cast<float>(ring) * 0.11f;
            const float rad = 9.0f + static_cast<float>(ring) * 1.45f;
            pos_x[i] = ae::core::det_cos(ang) * rad;
            pos_z[i] = ae::core::det_sin(ang) * rad;
            fsm_state[i] = static_cast<uint8_t>(i & 3u);
        }

        ae::sim::spatial::SpatialGridConfig gcfg{};
        gcfg.origin_x = -128.0f; gcfg.origin_z = -128.0f;
        gcfg.cell_size = 4.0f; gcfg.grid_w = 64u; gcfg.grid_h = 64u; gcfg.num_layers = 1u;
        grid.init(gcfg, kCrowdEntities);

        occluders.init(64u, 64u, 4.0f, -128.0f, -128.0f);
        occluders.fill_rect(26u, 26u, 29u, 38u, 3u);
        occluders.fill_rect(35u, 26u, 38u, 38u, 3u);
        fow_words.assign(occluders.word_count(), 0u);
        fow_scratch.prepare(occluders.word_count(), kNumThreads);

        // Multi-layer Jolt PhysicsWorld: floor y=0 + upper bridge deck y=3.0m
        ae::physics::PhysicsWorldConfig pcfg{};
        pcfg.num_threads = 1u;
        (void)physics.init(pcfg);
        auto floorH = physics.add_static_box({0.0f, -0.5f, 0.0f}, {90.0f, 0.5f, 90.0f});
        physics.set_body_entity_material(floorH, 100u, 1u); // stone
        auto bridgeH = physics.add_static_box({0.0f, 2.85f, 0.0f}, {8.0f, 0.15f, 2.6f});
        physics.set_body_entity_material(bridgeH, 101u, 0u); // steel
        physics.build_perimeter_walls(88.0f, 6.0f);
        for (uint32_t b = 0u; b < 8u; ++b) {
            const float bx = -3.5f + static_cast<float>(b) * 1.0f;
            const float by = (b & 1u) ? 4.8f : 1.8f;
            const float bz = (b & 1u) ? 0.4f : 4.2f;
            dyn_bodies[b] = physics.add_dynamic_sphere({bx, by, bz}, 0.22f, 2.5f);
            physics.set_body_entity_material(dyn_bodies[b], 200u + b, static_cast<uint16_t>(b % 3u));
        }
        physics.optimize_broad_phase();
        contact_query.bind(&physics, true);

        // 32-bone MotionKernel on upper bridge deck
        motion.init(ae::motion::RigTopology64::biped32(1.0f), 80.0f, &contact_query);
        motion.addDefaultLimbsForBiped32();
        motion.finalizePose(motion_world_pose);
        prev_motion_world_pose = motion_world_pose;

        // Physical Acoustics Engine (Hertz modal + Stick-Slip + MicroGrain + ER24 + 8ch FDN)
        acoustics.reset(seed);
        mat_steel = acoustics.registerMaterial(ae::acoustics::makeMaterialSteel(0.28f, ae::acoustics::AcousticShape::Plate));
        mat_stone = acoustics.registerMaterial(ae::acoustics::makeMaterialStone(0.45f, ae::acoustics::AcousticShape::Block));
        mat_wood  = acoustics.registerMaterial(ae::acoustics::makeMaterialWood(0.50f, ae::acoustics::AcousticShape::Rod));
        acoustics.setRoom(makeRoomMediumHall(), /*immediate=*/true);
        acoustics.setListener({{0.0f, 2.5f, 9.0f}, {0.0f, -0.15f, -0.988f}, {1.0f, 0.0f, 0.0f}});
        captured_audio_mono.clear();
        captured_audio_mono.reserve(48000u);

        // VFX World: Fire + Spark emitters + 2 Catmull-Rom ribbons + Reversed-Z decals
        vfx.reset(seed ^ 0xC240BEEFULL);
        ae::vfx::ForceFieldDesc ff{};
        ff.gravity[1] = 0.85f; ff.linear_drag = 0.45f; ff.vortex_strength = 2.4f; ff.curl_strength = 1.8f;
        vfx.particles().set_force_field(ff);

        ae::vfx::EmitterDesc e0{};
        e0.entity_id = 9101u; e0.seed_salt = 1u; e0.cause_event_id = 24001ULL;
        e0.shape = ae::vfx::EmitterShape::Sphere; e0.style = ae::vfx::ParticleStyle::Fire;
        e0.position[0] = -4.2f; e0.position[1] = 3.2f; e0.position[2] = 0.0f;
        e0.shape_extents[0] = 0.55f; e0.speed_min = 0.8f; e0.speed_max = 2.6f;
        e0.lifetime_min = 1.2f; e0.lifetime_max = 2.2f; e0.emit_rate_hz = 1800.0f;
        e0.size_scale = 0.85f; e0.soft_radius_m = 0.35f; e0.burst_count = 1536u;
        em_fire = vfx.particles().add_emitter(e0);

        ae::vfx::EmitterDesc e1 = e0;
        e1.entity_id = 9102u; e1.seed_salt = 2u; e1.cause_event_id = 24002ULL;
        e1.style = ae::vfx::ParticleStyle::MagicGlow;
        e1.position[0] = 4.2f; e1.position[1] = 3.2f; e1.position[2] = 0.0f;
        e1.curve.stops[0] = {0.0f, 0.30f, 1.55f, 2.80f, 0.60f, 0.24f};
        e1.curve.stops[1] = {0.4f, 0.45f, 0.90f, 2.40f, 0.52f, 0.30f};
        e1.curve.stops[2] = {0.8f, 1.10f, 0.35f, 1.90f, 0.32f, 0.36f};
        e1.curve.stops[3] = {1.0f, 0.15f, 0.15f, 0.65f, 0.00f, 0.42f};
        em_spark = vfx.particles().add_emitter(e1);

        ae::vfx::RibbonDesc rd{};
        rd.entity_id = 9201u; rd.cause_event_id = 24101ULL;
        rd.base_width = 0.24f; rd.lifetime_sec = 0.65f; rd.subdivisions = 4u; rd.teleport_break_m = 4.0f;
        rd.head_rgba[0] = 1.6f; rd.head_rgba[1] = 0.85f; rd.head_rgba[2] = 0.25f; rd.head_rgba[3] = 0.90f;
        rd.tail_rgba[0] = 0.2f; rd.tail_rgba[1] = 0.55f; rd.tail_rgba[2] = 1.40f; rd.tail_rgba[3] = 0.00f;
        rib_hand = vfx.ribbons().create_ribbon(rd);
        rd.entity_id = 9202u; rd.cause_event_id = 24102ULL;
        rd.head_rgba[0] = 0.35f; rd.head_rgba[1] = 1.55f; rd.head_rgba[2] = 2.10f; rd.head_rgba[3] = 0.85f;
        rib_blade = vfx.ribbons().create_ribbon(rd);

        for (uint32_t d = 0u; d < 24u; ++d) {
            const float da = static_cast<float>(d) * (6.2831853f / 24.0f);
            ae::vfx::DecalDesc dd{};
            dd.entity_id = 9300u + d; dd.cause_event_id = 24200ULL + d;
            dd.center[0] = ae::core::det_cos(da) * 6.5f;
            dd.center[1] = 0.02f;
            dd.center[2] = ae::core::det_sin(da) * 6.5f;
            dd.half_extents[0] = 0.85f; dd.half_extents[1] = 0.40f; dd.half_extents[2] = 0.85f;
            dd.albedo_rgba[0] = (d & 1u) ? 0.14f : 0.72f;
            dd.albedo_rgba[1] = (d & 1u) ? 0.12f : 0.28f;
            dd.albedo_rgba[2] = (d & 1u) ? 0.16f : 0.12f;
            dd.albedo_rgba[3] = 0.82f;
            dd.emissive_rgb[0] = (d & 1u) ? 0.45f : 0.05f;
            dd.emissive_rgb[1] = (d & 1u) ? 0.20f : 0.32f;
            dd.emissive_rgb[2] = (d & 1u) ? 0.05f : 0.65f;
            dd.normal_fade_cos = 0.45f;
            dd.lifetime_sec = 99999.0f;
            vfx.decals().spawn_decal(dd);
        }
    }

    uint64_t stepOneTick(uint64_t tick, ae::core::DeterministicThreadPool& pool,
                         EnduranceSummary& stats, bool recordAudioWaveform) {
        // 1. Preferred crowd velocities & FSM transitions
        const float phase = static_cast<float>(tick & 1023u) * (6.2831853f / 1024.0f);
        const float cph = ae::core::det_cos(phase);
        const float sph = ae::core::det_sin(phase);
        for (uint32_t i = 0u; i < kCrowdEntities; ++i) {
            const float x = pos_x[i];
            const float z = pos_z[i];
            const float r2 = x * x + z * z + 1e-4f;
            const float invR = 1.0f / ae::core::det_sqrt(r2);
            const float tx = -z * invR;
            const float tz =  x * invR;
            const float dir = (fsm_state[i] & 1u) ? 1.0f : -1.0f;
            const float radialGoal = (18.0f + static_cast<float>(i % 48u) * 1.15f) - (1.0f / invR);
            pref_vx[i] = tx * dir * 2.4f + x * invR * (radialGoal * 0.12f) + cph * 0.25f;
            pref_vz[i] = tz * dir * 2.4f + z * invR * (radialGoal * 0.12f) + sph * 0.25f;
            if (((tick + i) & 255u) == 0u) fsm_state[i] = static_cast<uint8_t>((fsm_state[i] + 1u) & 3u);
        }

        // 2. Spatial Grid build + Radius/Cone queries + DDA LOS + Fog-of-War + Planar ORCA
        grid.build(pos_x.data(), pos_z.data(), radii.data(), layers.data(),
                   kCrowdEntities, vel_x.data(), vel_z.data(), kNumThreads, &pool);

        uint64_t queryAccum = 0u;
        for (uint32_t q = 0u; q < 8u; ++q) {
            const uint32_t idx = (q * 383u + static_cast<uint32_t>(tick)) % kCrowdEntities;
            const uint32_t nr = grid.query_radius(pos_x[idx], pos_z[idx], 8.0f, 0u, query_buf.data(), 64u);
            const uint32_t nc = grid.query_cone(pos_x[idx], pos_z[idx], cph, sph, 10.0f, 0.707f, 0u, query_buf.data(), 64u);
            const bool los = ae::sim::spatial::raycast_grid_los(occluders, pos_x[idx], pos_z[idx], 0.0f, 0.0f, 1u);
            queryAccum = (queryAccum * 1315423911ULL) ^ (static_cast<uint64_t>(nr) << 16u) ^ (nc << 1u) ^ (los ? 1u : 0u);
        }
        for (uint32_t o = 0u; o < 32u; ++o) {
            const uint32_t ei = (o * 97u) % kCrowdEntities;
            observers[o] = {pos_x[ei], pos_z[ei], 16.0f, 1u, 0u, 0u};
        }
        ae::sim::spatial::compute_fog_of_war_zero_alloc(
            occluders, observers.data(), 32u, fow_words.data(), fow_scratch, kNumThreads, &pool);

        ae::sim::spatial::CrowdAvoidanceConfig ccfg{};
        ccfg.dt = kFixedDt; ccfg.time_horizon = 1.5f; ccfg.neighbor_dist = 2.4f;
        ccfg.max_neighbors = 10u; ccfg.min_x = -120.0f; ccfg.max_x = 120.0f;
        ccfg.min_z = -120.0f; ccfg.max_z = 120.0f; ccfg.clamp_bounds = 1u;
        ae::sim::spatial::CrowdAvoidanceIO cio{};
        cio.count = kCrowdEntities;
        cio.pos_x = pos_x.data(); cio.pos_z = pos_z.data();
        cio.vel_x = vel_x.data(); cio.vel_z = vel_z.data();
        cio.pref_vx = pref_vx.data(); cio.pref_vz = pref_vz.data();
        cio.radii = radii.data(); cio.max_speed = max_speed.data();
        cio.layers = layers.data();
        cio.out_pos_x = out_px.data(); cio.out_pos_z = out_pz.data();
        cio.out_vx = out_vx.data(); cio.out_vz = out_vz.data();
        ae::sim::spatial::step_crowd_avoidance(grid, cio, ccfg, kNumThreads, &pool);
        pos_x.swap(out_px); pos_z.swap(out_pz);
        vel_x.swap(out_vx); vel_z.swap(out_vz);

        // 3. Multi-layer Jolt Physics + MotionKernel + ContactEvent -> Acoustics
        if ((tick % 120u) == 0u) {
            const uint32_t bi = static_cast<uint32_t>((tick / 120u) & 7u);
            physics.apply_impulse(dyn_bodies[bi], {((bi & 1u) ? 4.5f : -4.5f), 11.5f, 1.5f});
        }
        physics.step(kFixedDt);
        const auto contacts = physics.contact_events();
        stats.total_physics_contacts += contacts.size();

        prev_motion_world_pose = motion_world_pose;
        const float mt = static_cast<float>(tick % 600u) * kFixedDt;
        const float newX = ae::core::det_sin(mt * 1.0471975f) * 5.2f;
        const float vx = (newX - actor_x) * 60.0f;
        actor_x = newX;
        actor_yaw = (vx >= 0.0f) ? 1.5707963f : -1.5707963f;
        ae::motion::LocomotionInput lin{};
        lin.rootPos = {actor_x, 3.0f, actor_z};
        lin.rootVel = {vx, 0.0f, 0.0f};
        lin.commandedVel = lin.rootVel;
        lin.rootYawRad = actor_yaw;
        lin.enableGait = true;
        if ((tick % 90u) == 15u) {
            ae::motion::TrajectoryTaskDesc td{};
            td.boneCount = 4u;
            td.bones = {11, 12, 13, 14, -1, -1};
            td.twistBone0 = 2; td.twistBone1 = 4;
            td.arcLocal[0] = {0.35f, 1.25f, 0.30f};
            td.arcLocal[1] = {0.10f, 1.55f, 0.85f};
            td.arcLocal[2] = {-0.35f, 0.95f, 0.55f};
            motion.launchTask(td);
        }
        if (!contacts.empty() && (tick % 120u) == 20u) {
            motion.injectImpulse(ae::motion::makeContactImpulse(contacts[0], 4, 0.8f, 0.05f));
        }
        (void)motion.stepLocomotion(lin, kFixedDt);
        motion.finalizePose(motion_world_pose);

        // 4. Physical Acoustics (48 kHz = 800 samples/tick; rational 6/7 blocks x 128)
        stats.total_acoustic_events += ae::acoustics::submitPhysicsContacts(acoustics, contacts, tick, next_acoustic_id);
        if ((tick % 25000u) == 12500u) acoustics.setRoom(makeRoomCathedral(), false);
        else if ((tick % 25000u) == 0u && tick > 0u) acoustics.setRoom(makeRoomMediumHall(), false);

        float pcmL[128], pcmR[128];
        uint64_t audioHash = 0x517cc1b727220a95ULL;
        const int blocksThisTick = ((tick % 4u) == 0u) ? 7 : 6; // Exact average 6.25 * 128 = 800 samples/tick = 48kHz @ 60Hz
        for (int b = 0; b < blocksThisTick; ++b) {
            gAudioThreadAllocCalls = 0u;
            gTrackAudioThreadAlloc = true;
            acoustics.renderBlock(pcmL, pcmR);
            gTrackAudioThreadAlloc = false;
            stats.audio_heap_allocs += gAudioThreadAllocCalls;
            for (int s = 0; s < 128; ++s) {
                const float l = pcmL[s], r = pcmR[s];
                if (!std::isfinite(l) || !std::isfinite(r)) ++stats.audio_nan_inf_count;
                const float al = (l < 0.0f) ? -l : l;
                const float ar = (r < 0.0f) ? -r : r;
                if (al > stats.audio_peak_abs) stats.audio_peak_abs = al;
                if (ar > stats.audio_peak_abs) stats.audio_peak_abs = ar;
                if (al > 1.0001f || ar > 1.0001f) ++stats.audio_clip_count;
                if (recordAudioWaveform && captured_audio_mono.size() < 48000u) {
                    captured_audio_mono.push_back(0.5f * (l + r));
                }
            }
            stats.total_audio_samples += 128u;
            audioHash = ae::core::xxh3_64(pcmL, sizeof(pcmL), audioHash);
            audioHash = ae::core::xxh3_64(pcmR, sizeof(pcmR), audioHash);
        }

        // 5. VFX step (particles + Catmull-Rom ribbons attached to motion hands)
        const auto& handR = motion_world_pose.pos[14];
        const auto& handL = motion_world_pose.pos[10];
        const float hrPos[3] = {handR.x, handR.y, handR.z};
        const float hlPos[3] = {handL.x, handL.y, handL.z};
        const float sideA[3] = {0.0f, 1.0f, 0.0f};
        vfx.ribbons().push_sample(rib_hand,  hrPos, sideA, 1.0f);
        vfx.ribbons().push_sample(rib_blade, hlPos, sideA, 0.85f);
        vfx.step(kFixedDt, kNumThreads, &pool);

        // 6. Composite Zone-A XXH3-64 hash
        uint64_t h = 0xC24C0490517E0001ULL ^ tick;
        h = ae::core::xxh3_64(pos_x.data(), pos_x.size() * sizeof(float), h);
        h = ae::core::xxh3_64(pos_z.data(), pos_z.size() * sizeof(float), h);
        h = ae::core::xxh3_64(fow_words.data(), fow_words.size() * sizeof(uint64_t), h);
        h ^= queryAccum ^ physics.compute_contact_events_hash() ^ vfx.compute_state_xxh3() ^ audioHash;
        h = ae::core::xxh3_64(motion_world_pose.skinDQ.data(),
                              motion_world_pose.count * sizeof(ae::motion::DualQuat), h);
        return h;
    }

    uint64_t trackedMemoryBytes() const noexcept {
        uint64_t bytes = sizeof(*this);
        auto vecBytes = [](const auto& v) -> uint64_t {
            using Elem = typename std::decay_t<decltype(v)>::value_type;
            return static_cast<uint64_t>(v.capacity()) * sizeof(Elem);
        };
        bytes += vecBytes(pos_x) + vecBytes(pos_z) + vecBytes(vel_x) + vecBytes(vel_z);
        bytes += vecBytes(pref_vx) + vecBytes(pref_vz) + vecBytes(radii) + vecBytes(max_speed);
        bytes += vecBytes(out_px) + vecBytes(out_pz) + vecBytes(out_vx) + vecBytes(out_vz);
        bytes += vecBytes(layers) + vecBytes(fsm_state) + vecBytes(query_buf);
        bytes += vecBytes(fow_words) + vecBytes(captured_audio_mono);
        // Exact backing allocations for UniformSpatialGrid2D, OccluderGrid2D, FogOfWarScratch, and full VfxWorld
        bytes += static_cast<uint64_t>(grid.allocated_bytes());
        bytes += vecBytes(occluders.occluder_height);
        bytes += vecBytes(fow_scratch.worker_words);
        bytes += static_cast<uint64_t>(vfx.allocated_bytes());
        return bytes;
    }

    bool checkInvariants(char* outViolation, size_t cap) const noexcept {
        auto fail = [&](const char* code) -> bool {
            if (outViolation && cap > 0u) std::snprintf(outViolation, cap, "%s", code);
            return false;
        };
        if (pos_x.size() != kCrowdEntities || pos_z.size() != kCrowdEntities ||
            vel_x.size() != kCrowdEntities || vel_z.size() != kCrowdEntities) {
            return fail("C24_SIM_ENTITY_COUNT_MISMATCH");
        }
        for (uint32_t i = 0u; i < kCrowdEntities; ++i) {
            if (!std::isfinite(pos_x[i]) || !std::isfinite(pos_z[i]) ||
                !std::isfinite(vel_x[i]) || !std::isfinite(vel_z[i])) {
                return fail("C24_SIM_ENTITY_NON_FINITE");
            }
            if (pos_x[i] < -256.0f || pos_x[i] > 256.0f || pos_z[i] < -256.0f || pos_z[i] > 256.0f) {
                return fail("C24_SIM_ENTITY_POS_OOB");
            }
        }
        if (!std::isfinite(actor_x) || !std::isfinite(actor_z) || !std::isfinite(actor_yaw)) {
            return fail("C24_SIM_ACTOR_NON_FINITE");
        }
        for (uint32_t b = 0u; b < motion_world_pose.count && b < 64u; ++b) {
            const auto& p = motion_world_pose.pos[b];
            if (!std::isfinite(p.x) || !std::isfinite(p.y) || !std::isfinite(p.z)) {
                return fail("C24_SIM_MOTION_POSE_NON_FINITE");
            }
        }
        return true;
    }
};

} // namespace ae::c24
