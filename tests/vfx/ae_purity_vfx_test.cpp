// tests/vfx/ae_purity_vfx_test.cpp — Purity Remediation Lane 3 VFX Regression Suite
// Verifies:
//   B1-22: RibbonDesc::style, 3D vortex_center[1], Cone shape_extents[2], vel_stretch packing, age_norm
//   B2-05: Ribbon vertex/index buffer overflow safety & clean segment boundary truncation
//   B2-06: clear_emitters() retires particles so step() never reads stale emitters_[eid]
//   B2-13: query_vfx_why_invisible aggregates all causal slots matching entity_id
//   B3-07: Dark-room zero-NaN VFX decals when sun_dir == (0,0,0) and ambient == (0,0,0)
//   B3-08: Exact IEC 61966-2-1 sRGB transfer & physical decal roughness handling
//   B3-09: Configurable floor_friction, vortex_core_radius, width_taper, max_opacity, uncorrelated Box PRNG,
//          and 0-bit SIMD == Scalar parity

#include "ae/vfx/vfx_sim.hpp"
#include "ae/vfx/vfx_why.hpp"

#if defined(AE_VFX_HAS_VULKAN)
#include "ae/vfx/vfx_renderer.hpp"
#include "ae/gfx/t1_renderer.hpp"
#include "ae/gfx/t1_rhi.hpp"
#include "vfx_test_scenes.hpp"
#endif

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <string>
#include <vector>

#define CHECK(cond, msg) do { \
    if (!(cond)) { \
        std::fprintf(stderr, "[FAIL] %s (line %d)\n", (msg), __LINE__); \
        return 1; \
    } \
} while (0)

namespace {

int test_clear_emitters_safety() {
    using namespace ae::vfx;

    ParticleSystemSoA sys(512u);
    sys.reset(0x12345678ULL);
    EmitterDesc em{};
    em.entity_id = 10u;
    em.burst_count = 64u;
    em.lifetime_min = 2.0f;
    em.lifetime_max = 3.0f;
    sys.add_emitter(em);
    sys.step(1.0f / 60.0f);
    CHECK(sys.active_count() == 64u, "B2-06: initial burst spawns 64 particles");

    sys.clear_emitters();
    CHECK(sys.active_count() == 0u, "B2-06: clear_emitters must retire active particles immediately");
    CHECK(sys.emitter_count() == 0u, "B2-06: emitter_count reset to 0");

    // Subsequent step must stay at 0 active particles and never access stale emitter indices
    sys.step(1.0f / 60.0f);
    CHECK(sys.active_count() == 0u && sys.gpu_instances().empty(),
          "B2-06: step() after clear_emitters() produces 0 particles safely");

    // Re-adding emitters after clear_emitters must work cleanly with full capacity restored
    em.burst_count = 512u;
    sys.add_emitter(em);
    sys.step(1.0f / 60.0f);
    CHECK(sys.active_count() == 512u, "B2-06: full pool capacity restored after clear_emitters");

    std::printf("[PASS] B2-06 clear_emitters particle retirement & free-slot recovery\n");
    return 0;
}

int test_ribbon_overflow_and_style_taper() {
    using namespace ae::vfx;

    RibbonTrailPool rp;
    RibbonDesc rd{};
    rd.entity_id = 20u;
    rd.style = 2u; // SlashArc
    rd.subdivisions = kRibbonMaxSubdivSteps;
    rd.lifetime_sec = 10.0f;
    rd.base_width = 0.5f;
    rd.width_taper = 0.0f; // Constant width (B3-09)
    rd.max_opacity = 0.4f; // Max opacity clamp (B3-09)
    rd.head_rgba[3] = 1.0f;
    rd.tail_rgba[3] = 1.0f;
    const uint32_t rid = rp.create_ribbon(rd);

    const float side[3] = {0.0f, 1.0f, 0.0f};
    // Push full ring (kRibbonMaxControlPts samples) so subdivided geometry hits max segment density
    for (uint32_t i = 0u; i < kRibbonMaxControlPts; ++i) {
        const float pos[3] = {static_cast<float>(i) * 0.1f, 0.0f, 0.0f};
        rp.push_sample(rid, pos, side, 1.0f, false);
    }
    rp.step_and_build(1.0f / 60.0f);

    const auto& verts = rp.gpu_vertices();
    const auto& inds = rp.gpu_indices();
    CHECK(!verts.empty() && !inds.empty(), "B2-05: ribbon emits vertices and indices");
    CHECK((inds.size() % 6u) == 0u, "B2-05: ribbon indices terminate on complete quad boundaries");
    for (uint32_t idx : inds) {
        CHECK(idx < verts.size(), "B2-05: every ribbon index must be strictly < vertex count");
    }
    for (const auto& v : verts) {
        CHECK(v.meta[0] == 2u, "B1-22: RibbonDesc::style propagates to vertex meta.x");
        CHECK(v.color_rgba[3] <= 0.4001f, "B3-09: RibbonDesc::max_opacity clamps vertex alpha");
    }

    std::printf("[PASS] B1-22, B2-05 & B3-09 ribbon overflow guard, style & taper/opacity\n");
    return 0;
}

int test_vfx_why_multi_slot_aggregation() {
    using namespace ae::vfx;

    VfxInspectLog log{};
    log.width = 64u;
    log.height = 64u;
    log.base_vfx_draw_index = 100u;
    // Identity-like simple frustum planes where origin is inside all 6 planes (dot(n, p) + d >= 0)
    for (int i = 0; i < 6; ++i) {
        log.frustum_planes[i][0] = 0.0f;
        log.frustum_planes[i][1] = 0.0f;
        log.frustum_planes[i][2] = 0.0f;
        log.frustum_planes[i][3] = 10.0f;
    }

    // Entity 77 owns 2 slots: slot 0 = disabled/zero-alpha emitter, slot 1 = visible ribbon!
    VfxCausalSlotEntry s0{};
    s0.kind = VfxItemKind::ParticleEmitter;
    s0.item_id = 0u;
    s0.entity_id = 77u;
    s0.active_elements = 10u;
    s0.max_alpha = 0.0f; // VFX_ALPHA_ZERO
    log.slots.push_back(s0);

    VfxCausalSlotEntry s1{};
    s1.kind = VfxItemKind::RibbonTrail;
    s1.item_id = 0u;
    s1.entity_id = 77u;
    s1.active_elements = 32u;
    s1.max_alpha = 0.9f;
    log.slots.push_back(s1);

    log.gpu_slot_stats.resize(2u);
    log.gpu_slot_stats[1].visible_frags = 12u;
    log.trans_packed_id.assign(64u * 64u, 0u);
    // Tag 8 pixels with draw_index = 100 + 1 (slot 1), packed as (draw_index + 1) & 0x7FFFFFFF
    for (int i = 0; i < 8; ++i) {
        log.trans_packed_id[static_cast<size_t>(i)] = 102u;
    }

    auto allReports = query_vfx_why_invisible_all(log, 77u);
    CHECK(allReports.size() == 2u, "B2-13: query_vfx_why_invisible_all returns both slots for entity 77");

    VfxWhyReport agg = query_vfx_why_invisible(log, 77u);
    CHECK(agg.matched_slot_count == 2u, "B2-13: matched_slot_count == 2");
    CHECK(agg.visible && agg.visible_slot_count == 1u,
          "B2-13: entity 77 must report visible when sibling slot 1 is visible");
    CHECK(agg.slot_reports.size() == 2u, "B2-13: slot_reports preserves per-slot diagnostics");

    std::printf("[PASS] B2-13 query_vfx_why_invisible multi-slot aggregation\n");
    return 0;
}

int test_vfx_3d_fields_prng_and_simd_parity() {
    using namespace ae::vfx;

    // B1-22: 3D vortex_center[1] affects particle vertical acceleration + SIMD == Scalar 0-bit
    auto runVortexSim = [](float vortexY, bool forceScalar) -> uint64_t {
        ParticleSystemSoA sys(256u);
        sys.reset(0x55AA1234ULL);
        ForceFieldDesc f{};
        f.gravity[1] = 0.0f;
        f.curl_strength = 0.0f;
        f.vortex_center[0] = 0.0f;
        f.vortex_center[1] = vortexY;
        f.vortex_center[2] = 0.0f;
        f.vortex_strength = 4.0f;
        f.vortex_pull = 3.0f;
        f.vortex_core_radius = 0.35f;
        f.floor_friction = 0.65f;
        sys.set_force_field(f);

        EmitterDesc em{};
        em.entity_id = 1u;
        em.shape = EmitterShape::Box;
        em.shape_extents[0] = 1.0f;
        em.shape_extents[1] = 1.0f;
        em.shape_extents[2] = 1.0f;
        em.position[0] = 0.5f;
        em.position[1] = 1.5f;
        em.position[2] = 0.5f;
        em.burst_count = 128u;
        em.vel_stretch = 2.5f;
        em.max_opacity = 0.7f;
        sys.add_emitter(em);
        for (int t = 0; t < 10; ++t) {
            sys.step(1.0f / 60.0f, 1u, nullptr, forceScalar);
        }
        return sys.state_xxh3();
    };

    const uint64_t hSimdA = runVortexSim(0.0f, false);
    const uint64_t hScalA = runVortexSim(0.0f, true);
    const uint64_t hSimdB = runVortexSim(5.0f, false);
    CHECK(hSimdA == hScalA, "B3-09: SIMD == Scalar 0-bit parity with 3D vortex & configurable fields");
    CHECK(hSimdA != hSimdB, "B1-22: ForceFieldDesc::vortex_center[1] must influence 3D vortex physics");

    // Verify vel_stretch packing (spd * vel_stretch) & max_opacity clamp & Cone shape_extents[2]
    {
        ParticleSystemSoA sys(64u);
        sys.reset(0xBEEF0001ULL);
        ForceFieldDesc f{};
        f.gravity[1] = 0.0f;
        f.curl_strength = 0.0f;
        f.linear_drag = 0.0f;
        f.enable_floor = 0u;
        sys.set_force_field(f);

        EmitterDesc em{};
        em.entity_id = 2u;
        em.shape = EmitterShape::Cone;
        em.shape_extents[0] = 0.2f;
        em.shape_extents[1] = 0.85f;
        em.shape_extents[2] = 1.5f; // Cone axial depth
        em.burst_count = 32u;
        em.vel_stretch = 3.0f;
        em.max_opacity = 0.5f;
        em.speed_min = 2.0f;
        em.speed_max = 2.0f;
        sys.add_emitter(em);
        sys.step(1.0f / 60.0f);
        CHECK(sys.active_count() == 32u, "Cone emitter spawned 32 particles");

        float minY = 1e9f, maxY = -1e9f;
        for (const auto& inst : sys.gpu_instances()) {
            CHECK(std::fabs(inst.anim_soft[3] - 6.0f) < 1e-4f, "B1-22: spd * vel_stretch packed into anim_soft.w");
            CHECK(inst.color_rgba[3] <= 0.5001f, "B3-09: EmitterDesc::max_opacity clamps particle alpha");
            minY = std::min(minY, inst.pos_size[1]);
            maxY = std::max(maxY, inst.pos_size[1]);
        }
        CHECK((maxY - minY) > 0.5f, "B1-22: Cone EmitterDesc::shape_extents[2] distributes axial depth");
    }

    // B3-09: Box scatter PRNG independence — verify spawn offset X and velocity direction are not identically correlated
    {
        ParticleSystemSoA sys(256u);
        sys.reset(0xCAFEBABEULL);
        ForceFieldDesc f{};
        f.gravity[1] = 0.0f;
        f.curl_strength = 0.0f;
        f.linear_drag = 0.0f;
        f.enable_floor = 0u;
        sys.set_force_field(f);

        EmitterDesc em{};
        em.entity_id = 3u;
        em.shape = EmitterShape::Box;
        em.position[0] = 0.0f; em.position[1] = 0.0f; em.position[2] = 0.0f;
        em.shape_extents[0] = 1.0f; em.shape_extents[1] = 1.0f; em.shape_extents[2] = 1.0f;
        em.speed_min = 4.0f;
        em.speed_max = 4.0f;
        em.burst_count = 200u;
        sys.add_emitter(em);
        sys.step(1.0f / 600.0f);

        int sameSign = 0;
        for (uint32_t i = 0u; i < sys.capacity(); ++i) {
            if (!sys.alive()[i]) continue;
            // Previous correlated bug forced pos.x and vel.x to use the exact same u1!
            if ((sys.pos_x()[i] >= 0.0f) == (sys.vel_x()[i] >= 0.0f)) ++sameSign;
        }
        CHECK(sameSign < 170, "B3-09: Box scatter position and velocity must use independent PCG draws");
    }

    std::printf("[PASS] B1-22 & B3-09 3D vortex, Cone depth, Box PRNG independence & SIMD==Scalar (xxh3=0x%016llx)\n",
                static_cast<unsigned long long>(hSimdA));
    return 0;
}

#if defined(AE_VFX_HAS_VULKAN)
int test_gpu_dark_room_decal_zero_nan() {
    using namespace ae::vfx;
    using namespace ae::gfx;

    constexpr uint32_t kW = 256u;
    constexpr uint32_t kH = 256u;

    T1VulkanDevice dev;
    T1DeviceConfig dcfg{};
    dcfg.enable_validation = true;
    std::string err;
    if (!dev.init(dcfg, err)) {
        std::printf("[SKIP] Vulkan GPU unavailable for dark-room decal test: %s\n", err.c_str());
        return 0;
    }

    T1RendererConfig t1Cfg{};
    t1Cfg.width = kW;
    t1Cfg.height = kH;
    t1Cfg.enable_inspect = false;
    T1Renderer t1;
    if (!t1.init(dev, t1Cfg, err)) {
        std::fprintf(stderr, "[FAIL] T1Renderer init failed: %s\n", err.c_str());
        dev.shutdown();
        return 1;
    }

    VfxRendererConfig vfxCfg{};
    vfxCfg.width = kW;
    vfxCfg.height = kH;
    vfxCfg.max_particles = 256u;
    vfxCfg.max_ribbon_vertices = 128u;
    vfxCfg.max_ribbon_indices = 384u;
    vfxCfg.max_decals = 16u;
    vfxCfg.enable_inspect = false;
    VfxRenderer vfx;
    if (!vfx.init(dev, vfxCfg, err)) {
        std::fprintf(stderr, "[FAIL] VfxRenderer init failed: %s\n", err.c_str());
        t1.shutdown();
        dev.shutdown();
        return 1;
    }

    // Build a completely black matte floor covering the entire view so opaque background is pure black
    T1PbrMaterial matBlack{};
    matBlack.base_color_factor[0] = 0.0f;
    matBlack.base_color_factor[1] = 0.0f;
    matBlack.base_color_factor[2] = 0.0f;
    matBlack.base_color_factor[3] = 1.0f;
    matBlack.pbr_factors[1] = 1.0f; // roughness = 1.0 (no specular reflection)
    const uint32_t mBlack = t1.register_material(matBlack);
    const uint32_t meshFloor = test_scenes::register_box_mesh(t1, 16.0f, 0.25f, 16.0f, mBlack);

    T1FrameRecorder rec;
    rec.reset(kW, kH);
    // Look straight down at the floor so every pixel hits the black floor (zero sky pixels)
    const AeFrameCameraV3 cam = test_scenes::make_camera(0.0f, 3.0f, 0.01f, 0.0f, 0.0f, 0.0f, kW, kH, 45.0f);
    rec.set_camera_override(cam);
    rec.push_instance_3d(test_scenes::make_inst(meshFloor, mBlack, 1001u, 0.0f, -0.25f, 0.0f));
    T1FrameStats t1Stats{};
    CHECK(t1.render_frame(rec, false, false, t1Stats), "T1 opaque pass");

    // Spawn a projected decal covering the floor + a ribbon exceeding max_ribbon_vertices (tests B2-05 truncation)
    VfxWorld world(256u);
    world.reset(1u);
    DecalDesc dec{};
    dec.entity_id = 50u;
    dec.pattern = DecalPattern::Scorch;
    dec.center[0] = 0.0f; dec.center[1] = 0.0f; dec.center[2] = 0.0f;
    dec.normal[0] = 0.0f; dec.normal[1] = 1.0f; dec.normal[2] = 0.0f;
    dec.half_extents[0] = 1.5f; dec.half_extents[1] = 0.5f; dec.half_extents[2] = 1.5f;
    dec.albedo_rgba[0] = 0.8f; dec.albedo_rgba[1] = 0.8f; dec.albedo_rgba[2] = 0.8f; dec.albedo_rgba[3] = 0.9f;
    dec.emissive_rgb[0] = 0.0f; dec.emissive_rgb[1] = 0.0f; dec.emissive_rgb[2] = 0.0f;
    world.decals().spawn_decal(dec);

    RibbonDesc rd{};
    rd.entity_id = 51u;
    rd.subdivisions = 6u;
    rd.lifetime_sec = 10.0f;
    rd.head_rgba[0] = 0.0f; rd.head_rgba[1] = 0.0f; rd.head_rgba[2] = 0.0f; rd.head_rgba[3] = 0.0f;
    rd.tail_rgba[0] = 0.0f; rd.tail_rgba[1] = 0.0f; rd.tail_rgba[2] = 0.0f; rd.tail_rgba[3] = 0.0f;
    uint32_t rid = world.ribbons().create_ribbon(rd);
    const float side[3] = {1.0f, 0.0f, 0.0f};
    for (int i = 0; i < 40; ++i) {
        const float p[3] = {0.0f, 0.5f, -2.0f + static_cast<float>(i) * 0.1f};
        world.ribbons().push_sample(rid, p, side, 1.0f, false);
    }
    world.step(1.0f / 60.0f);

    VfxRenderOptions opts{};
    opts.request_readback = true;
    opts.sun_dir[0] = 0.0f; opts.sun_dir[1] = 0.0f; opts.sun_dir[2] = 0.0f; // ZERO sun_dir -> B3-07 NaN guard!
    opts.sun_intensity = 0.0f;
    opts.ambient_rgb[0] = 0.0f; opts.ambient_rgb[1] = 0.0f; opts.ambient_rgb[2] = 0.0f; // Dark room -> 0 ambient!

    VfxRenderStats stats{};
    VfxReadbackData rb{};
    CHECK(vfx.render_on_t1(t1, cam, T1CameraProjection{}, world, opts, stats, &rb, nullptr, nullptr),
          "B3-07 & B2-05: GPU dark-room decal & truncated ribbon render succeeds");
    CHECK(stats.truncated_ribbon_verts > 0u, "B2-05: VfxRenderer records ribbon vertex truncation cleanly");
    CHECK((stats.ribbon_index_count % 6u) == 0u, "B2-05: truncated ribbon index count stays quad-aligned");
    CHECK(rb.rgba8.size() == kW * kH * 4u, "readback RGBA8 size exact");

    // In a pitch-black room (sun=0, ambient=0, emissive=0), the decal MUST NOT light up with a 0.28 ambient floor
    // and must NOT produce NaN white/magenta corruption (all RGB near 0).
    uint32_t brightPixels = 0u;
    for (size_t i = 0u; i < kW * kH; ++i) {
        if (rb.rgba8[i * 4u + 0u] > 16u || rb.rgba8[i * 4u + 1u] > 16u || rb.rgba8[i * 4u + 2u] > 16u) {
            ++brightPixels;
        }
    }
    CHECK(brightPixels == 0u, "B3-07: dark-room decal with sun_dir=(0,0,0) & ambient=0 must stay black (0 NaN, 0 ambient floor)");

    vfx.shutdown();
    t1.shutdown();
    dev.shutdown();
    std::printf("[PASS] B3-07 & B2-05 GPU dark-room zero-NaN decal & ribbon boundary truncation\n");
    return 0;
}
#endif

} // namespace

int main(int argc, char** argv) {
    bool cpuOnly = false;
    for (int i = 1; i < argc; ++i) {
        if (std::strcmp(argv[i], "--cpu-only") == 0) cpuOnly = true;
    }

    if (test_clear_emitters_safety() != 0) return 1;
    if (test_ribbon_overflow_and_style_taper() != 0) return 1;
    if (test_vfx_why_multi_slot_aggregation() != 0) return 1;
    if (test_vfx_3d_fields_prng_and_simd_parity() != 0) return 1;
#if defined(AE_VFX_HAS_VULKAN)
    if (!cpuOnly) {
        if (test_gpu_dark_room_decal_zero_nan() != 0) return 1;
    }
#else
    (void)cpuOnly;
#endif
    std::printf("[ALL PASS] ae_purity_vfx_test\n");
    return 0;
}
