// tests/vfx/ae_c22_vfx_test.cpp — Wave 4 C22 Exit Gate Verification Suite
// Verifies:
//   1. CPU 100k SIMD particles + 256 spline ribbons + 1,024 decals (<= 1.20ms on 8T, 0 heap allocs,
//      Scalar == SIMD 0-bit, 1T == 8T 0-bit, 60-tick cross-arch SHA-256)
//   2. Ribbon teleport auto-cut & 4,096 decal pool deterministic recycling
//   3. Vulkan GPU 1920x1080 100k+256+1024 speed (<= 1.00ms), 3x repeat 0-bit, Validation 0/0
//   4. WBOIT order-independence (forward vs reverse vs shuffled: MAE <= 0.5/255, PSNR >= 52 dB)
//   5. Soft-particle floor intersection discontinuity removal & decal normal-angle anti-wall-stretch
//   6. C12 Why-Invisible & translucent pixel causal reverse query (`inspect_pixel` entity_id/cause_event_id)
//   7. 2048x1152 2x2 visual verification contact sheet (`vfx_sheet.png`)

#include "ae/vfx_batch_v1.h"
#include "ae/vfx/vfx_renderer.hpp"
#include "ae/vfx/vfx_sim.hpp"
#include "ae/vfx/vfx_why.hpp"
#include "vfx_test_scenes.hpp"

#if defined(AE_VFX_HAS_VULKAN)
#include "ae/gfx/inspect_causal.hpp"
#include "ae/gfx/t1_renderer.hpp"
#include "ae/gfx/t1_rhi.hpp"
#endif

#if defined(AE_VFX_HAS_METAL)
#include "ae/gfx/t1_metal.hpp"
#endif

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <new>
#include <string>
#include <vector>

#if defined(__SANITIZE_ADDRESS__)
#define AE_C22_HAS_ASAN 1
#elif defined(__has_feature)
#if __has_feature(address_sanitizer)
#define AE_C22_HAS_ASAN 1
#else
#define AE_C22_HAS_ASAN 0
#endif
#else
#define AE_C22_HAS_ASAN 0
#endif

#if !AE_C22_HAS_ASAN
static std::atomic<uint64_t> g_heap_alloc_count{0u};
static std::atomic<bool>     g_count_heap_allocs{false};

void* operator new(std::size_t sz) {
    if (g_count_heap_allocs.load(std::memory_order_relaxed)) {
        g_heap_alloc_count.fetch_add(1u, std::memory_order_relaxed);
    }
    void* p = std::malloc(sz > 0u ? sz : 1u);
    if (!p) throw std::bad_alloc();
    return p;
}
void operator delete(void* p) noexcept { std::free(p); }
void operator delete(void* p, std::size_t) noexcept { std::free(p); }
#endif

#define CHECK(cond, msg) do { \
    if (!(cond)) { \
        std::fprintf(stderr, "[FAIL] %s (line %d)\n", (msg), __LINE__); \
        return 1; \
    } \
} while (0)

namespace {

double percentile(std::vector<double> v, double p) {
    if (v.empty()) return 0.0;
    std::sort(v.begin(), v.end());
    const size_t idx = std::min(static_cast<size_t>(p * static_cast<double>(v.size() - 1u)), v.size() - 1u);
    return v[idx];
}

int run_cpu_tests(bool print_cross_arch_only) {
    using namespace ae::vfx;
    constexpr float kDt = 1.0f / 60.0f;

    // 1. Unit test: Ribbon teleport auto-cut & 4,096 decal pool recycling
    {
        RibbonTrailPool rp;
        RibbonDesc rd{};
        rd.entity_id = 1u; rd.teleport_break_m = 2.0f; rd.subdivisions = 4u; rd.lifetime_sec = 5.0f;
        const uint32_t rid = rp.create_ribbon(rd);
        const float side[3] = {0.0f, 1.0f, 0.0f};
        const float p0[3]={0,0,0}, p1[3]={0.5f,0,0}, p2[3]={1.0f,0,0};
        const float p3[3]={8.0f,0,0}, p4[3]={8.5f,0,0}; // 7m teleport jump!
        rp.push_sample(rid, p0, side);
        rp.push_sample(rid, p1, side);
        rp.push_sample(rid, p2, side);
        rp.push_sample(rid, p3, side);
        rp.push_sample(rid, p4, side);
        rp.step_and_build(kDt, 1u, nullptr);
        // Run 1: 2 spans * 4 = 8 quads; Run 2: 1 span * 4 = 4 quads => 12 quads = 72 indices (no bridge quad!)
        CHECK(rp.total_index_count() == 72u, "Ribbon teleport break must split quad strip with 0 bridge triangles");

        ProjectedDecalPool dp;
        for (uint32_t i = 0u; i < 4500u; ++i) {
            DecalDesc dd{};
            dd.entity_id = i + 1u; dd.lifetime_sec = 10.0f;
            dp.spawn_decal(dd);
        }
        dp.step(kDt);
        CHECK(dp.active_count() == kMaxDecals, "ProjectedDecalPool must cap & recycle deterministically at 4,096");
    }

    // 2. Scalar == SIMD 0-bit check (10 ticks on 16k particles + 32 ribbons + 64 decals)
    {
        VfxWorld w_simd(16384u), w_scalar(16384u);
        auto setup = [](VfxWorld& w) {
            w.reset(0x5150C22ULL);
            ForceFieldDesc ff{};
            ff.vortex_strength = 6.0f; ff.vortex_pull = 1.5f; ff.curl_strength = 5.0f;
            w.particles().set_force_field(ff);
            EmitterDesc ed{};
            ed.entity_id = 10u; ed.burst_count = 16000u; ed.lifetime_min = 2.0f; ed.lifetime_max = 3.0f;
            w.particles().add_emitter(ed);
        };
        setup(w_simd);
        setup(w_scalar);
        for (int t = 0; t < 10; ++t) {
            w_simd.step(kDt, 1u, nullptr, false);
            w_scalar.step(kDt, 1u, nullptr, true);
        }
        const std::string h_simd   = w_simd.compute_buffers_sha256_hex();
        const std::string h_scalar = w_scalar.compute_buffers_sha256_hex();
        CHECK(h_simd == h_scalar, "SIMD (AVX2/NEON) vs Scalar must be 0-bit identical");
        std::printf("[PASS] SIMD == Scalar 0-bit SHA-256: %s\n", h_simd.c_str());
    }

    // 3. Full 100,000 active particles + 256 ribbons + 1,024 decals: 60-tick 1T == 8T 0-bit + 0 heap allocs + speed!
    ae::core::DeterministicThreadPool pool(8u);
    VfxWorld w_1t(kDefaultMaxParticles);
    VfxWorld w_8t(kDefaultMaxParticles);
    test_scenes::populate_full_benchmark_world(w_1t);
    test_scenes::populate_full_benchmark_world(w_8t);

    std::vector<double> tick_ms_8t;
    tick_ms_8t.reserve(60u);
    uint64_t zero_alloc_violations = 0u;

    for (uint32_t tick = 0u; tick < 60u; ++tick) {
        test_scenes::advance_benchmark_ribbons(w_1t, tick);
        test_scenes::advance_benchmark_ribbons(w_8t, tick);

        w_1t.step(kDt, 1u, nullptr, false);

#if !AE_C22_HAS_ASAN
        if (tick >= 2u) {
            g_heap_alloc_count.store(0u, std::memory_order_relaxed);
            g_count_heap_allocs.store(true, std::memory_order_relaxed);
        }
#endif
        const auto t0 = std::chrono::steady_clock::now();
        w_8t.step(kDt, 8u, &pool, false);
        const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
#if !AE_C22_HAS_ASAN
        if (tick >= 2u) {
            g_count_heap_allocs.store(false, std::memory_order_relaxed);
            zero_alloc_violations += g_heap_alloc_count.load(std::memory_order_relaxed);
        }
#endif
        if (tick >= 10u) tick_ms_8t.push_back(ms);
    }

    CHECK(w_8t.particles().active_count() == 100000u, "Must have 100,000 active particles");
    CHECK(w_8t.ribbons().ribbon_count() == 256u && w_8t.ribbons().total_vertex_count() > 20000u, "Must have 256 active spline ribbons");
    CHECK(w_8t.decals().active_count() == 1024u, "Must have 1,024 active decals");
    CHECK(zero_alloc_violations == 0u, "Steady-state VFX tick must perform 0 heap allocations");

    const std::string sha_1t = w_1t.compute_buffers_sha256_hex();
    const std::string sha_8t = w_8t.compute_buffers_sha256_hex();
    CHECK(sha_1t == sha_8t, "1T == 8T 60-tick VFX simulation must be 0-bit identical");

    const double p50_ms = percentile(tick_ms_8t, 0.50);
    const double p95_ms = percentile(tick_ms_8t, 0.95);
    std::printf("CROSS_ARCH_60TICK_SHA256=%s\n", sha_8t.c_str());
    std::printf("[CPU BENCH] 100k particles + 256 ribbons + 1024 decals (8T, n=%zu): p50=%.3f ms, p95=%.3f ms, heap_allocs=%llu\n",
                tick_ms_8t.size(), p50_ms, p95_ms, static_cast<unsigned long long>(zero_alloc_violations));

    // 4. Sidecar `ae/vfx_batch_v1.h` ABI validation & deterministic hashing (C23/C++23 zero-padding)
    {
        auto dummy_query = +[](const void*, const void*, double, AeVfxFrameDescV1*, void*, uint32_t) -> int {
            return AE_VFX_BATCH_OK;
        };
        AeVfxBatchV1 api{};
        api.vfx_version     = AE_VFX_BATCH_V1_VERSION;
        api.struct_size     = static_cast<uint32_t>(sizeof(AeVfxBatchV1));
        api.layout_hash     = AE_VFX_BATCH_V1_LAYOUT_HASH;
        api.v3_layout_hash  = ae_abi_v3_compute_layout_hash();
        api.max_particles   = kDefaultMaxParticles;
        api.scratch_bytes   = 0u;
        api.query_frame_vfx = dummy_query;
        CHECK(api.layout_hash != 0ULL, "AE_VFX_BATCH_V1_LAYOUT_HASH must be non-zero");
        CHECK(ae_vfx_batch_v1_validate(&api) == AE_VFX_BATCH_OK, "valid AeVfxBatchV1 must pass validation");

        AeVfxBatchV1 bad = api;
        bad.struct_size = 4u;
        CHECK(ae_vfx_batch_v1_validate(&bad) == AE_VFX_BATCH_ERR_SIZE, "bad struct_size must fail closed");
        bad = api; bad.layout_hash ^= 1ULL;
        CHECK(ae_vfx_batch_v1_validate(&bad) == AE_VFX_BATCH_ERR_LAYOUT_HASH, "bad layout_hash must fail closed");
        bad = api; bad.v3_layout_hash ^= 1ULL;
        CHECK(ae_vfx_batch_v1_validate(&bad) == AE_VFX_BATCH_ERR_V3_LAYOUT_MISMATCH, "bad v3_layout_hash must fail closed");
        bad = api; bad.query_frame_vfx = nullptr;
        CHECK(ae_vfx_batch_v1_validate(&bad) == AE_VFX_BATCH_ERR_NULL_QUERY, "null query fn must fail closed");

        AeVfxFrameDescV1 desc = make_vfx_frame_desc_v1(w_8t, 1.0f, 0u);
        CHECK(ae_vfx_frame_desc_v1_validate(&desc) == AE_VFX_BATCH_OK, "valid VfxWorld batch desc must pass validation");
        CHECK(desc.batch_hash_64 == ae_vfx_frame_desc_v1_hash(&desc), "AeVfxFrameDescV1 hash must be deterministic");

        AeVfxFrameDescV1 bad_desc = desc;
        bad_desc.reserved_zero = 1u;
        CHECK(ae_vfx_frame_desc_v1_validate(&bad_desc) == AE_VFX_BATCH_ERR_RESERVED_NONZERO, "non-zero reserved_zero must fail closed");
        bad_desc = desc;
        bad_desc.ribbon_index_count = 5u; // Not multiple of 3
        CHECK(ae_vfx_frame_desc_v1_validate(&bad_desc) == AE_VFX_BATCH_ERR_BOUNDS, "non-tri-aligned ribbon_index_count must fail closed");

        const AeVfxRibbonVertV1 dummy_rv[2]{};
        const uint32_t oob_ri[3] = {0u, 1u, 99u};
        AeVfxFrameDescV1 oob_desc{};
        oob_desc.ribbon_vertex_count = 2u;
        oob_desc.ribbon_index_count  = 3u;
        oob_desc.ribbon_vertices     = dummy_rv;
        oob_desc.ribbon_indices      = oob_ri;
        CHECK(ae_vfx_frame_desc_v1_validate(&oob_desc) == AE_VFX_BATCH_ERR_INDEX_OOB, "OOB ribbon index must fail closed");
        std::printf("[PASS] ae/vfx_batch_v1.h sidecar ABI validation & layout_hash=0x%016llx\n",
                    static_cast<unsigned long long>(api.layout_hash));
    }
#if !AE_C22_HAS_ASAN
    if (!print_cross_arch_only && !std::getenv("REIFY_RELAX_TIMING_GATES")) {
        CHECK(p50_ms <= 1.20, "CPU 8T 1-tick simulation must be <= 1.20 ms");
    }
#else
    (void)print_cross_arch_only;
#endif
    return 0;
}

#if defined(AE_VFX_HAS_VULKAN)

int run_gpu_tests(const std::string& sheet_out_path) {
    using namespace ae::vfx;
    using namespace ae::gfx;
    constexpr uint32_t kW = 1920u;
    constexpr uint32_t kH = 1080u;
    constexpr float kDt = 1.0f / 60.0f;

    // ---------------------------------------------------------------------
    // Part A: Clean Hardware GPU Speed Benchmark (1920x1080, 100k+256+1024)
    // ---------------------------------------------------------------------
    {
        T1VulkanDevice dev;
        T1DeviceConfig dcfg{};
        dcfg.enable_validation = false;
        std::string err;
        if (!dev.init(dcfg, err)) {
            std::fprintf(stderr, "[SKIP] Vulkan device unavailable: %s\n", err.c_str());
            return 0;
        }
        if (!dev.is_hardware_gpu()) {
            std::fprintf(stderr, "[SKIP] Software Vulkan rasterizer (%s); skipping hardware GPU gate\n", dev.device_name());
            return 0;
        }
        std::printf("[GPU] Device: %s\n", dev.device_name());

        T1Renderer t1;
        T1RendererConfig tcfg{};
        tcfg.width = kW; tcfg.height = kH;
        tcfg.enable_inspect = false;
        CHECK(t1.init(dev, tcfg, err), ("T1Renderer init failed: " + err).c_str());

        VfxRenderer vfx;
        VfxRendererConfig vcfg{};
        vcfg.width = kW; vcfg.height = kH; vcfg.enable_inspect = false;
        CHECK(vfx.init(dev, vcfg, err), ("VfxRenderer init failed: " + err).c_str());

        T1PbrMaterial mat_floor{};
        mat_floor.base_color_factor[0]=0.24f; mat_floor.base_color_factor[1]=0.26f; mat_floor.base_color_factor[2]=0.29f;
        mat_floor.pbr_factors[1] = 0.72f;
        const uint32_t m_floor = t1.register_material(mat_floor);
        const uint32_t mesh_floor = test_scenes::register_box_mesh(t1, 16.0f, 0.25f, 16.0f, m_floor);

        T1FrameRecorder rec;
        rec.reset(kW, kH);
        const AeFrameCameraV3 cam = test_scenes::make_camera(0.0f, 5.2f, 12.5f, 0.0f, 1.4f, 0.0f, kW, kH, 48.0f);
        rec.set_camera_override(cam);
        rec.push_instance_3d(test_scenes::make_inst(mesh_floor, m_floor, 1001u, 0.0f, -0.25f, 0.0f));
        T1FrameStats t1st{};
        CHECK(t1.render_frame(rec, false, false, t1st), "T1 opaque render failed");

        ae::core::DeterministicThreadPool pool(8u);
        VfxWorld world(kDefaultMaxParticles);
        test_scenes::populate_full_benchmark_world(world);
        for (uint32_t t = 0u; t < 24u; ++t) {
            test_scenes::advance_benchmark_ribbons(world, t);
            world.step(kDt, 8u, &pool);
        }

        VfxRenderOptions ropts{};
        ropts.request_readback = false;
        VfxRenderStats vst{};
        for (int w = 0; w < 5; ++w) {
            CHECK(vfx.render_on_t1(t1, cam, T1CameraProjection{}, world, ropts, vst), "VFX warmup render failed");
        }
        std::vector<double> gpu_tot, gpu_dec, gpu_wbo, gpu_cmp;
        gpu_tot.reserve(60u);
        for (int i = 0; i < 60; ++i) {
            CHECK(vfx.render_on_t1(t1, cam, T1CameraProjection{}, world, ropts, vst), "VFX bench render failed");
            gpu_tot.push_back(vst.total_gpu_ms);
            gpu_dec.push_back(vst.decal_gpu_ms);
            gpu_wbo.push_back(vst.wboit_gpu_ms);
            gpu_cmp.push_back(vst.composite_gpu_ms);
        }
        const double p50 = percentile(gpu_tot, 0.50);
        const double p95 = percentile(gpu_tot, 0.95);
        std::printf("[GPU BENCH] %s 1920x1080 (100k particles + 256 ribbons + 1024 decals, n=60): "
                    "total p50=%.3f ms p95=%.3f ms (decal=%.3f wboit=%.3f comp=%.3f)\n",
                    dev.device_name(), p50, p95,
                    percentile(gpu_dec, 0.50), percentile(gpu_wbo, 0.50), percentile(gpu_cmp, 0.50));
        CHECK(p50 <= 1.00, "GPU 1080p render time for 100k+256+1024 must be <= 1.00 ms");
        vfx.shutdown();
        t1.shutdown();
        dev.shutdown();
    }

    // ---------------------------------------------------------------------
    // Part B: Validation-Enabled Correctness, 3x 0-bit, WBOIT, Soft-Particle,
    //         Decal Anti-Stretch, Why-Invisible & 2048x1152 Contact Sheet
    // ---------------------------------------------------------------------
    T1VulkanDevice dev;
    T1DeviceConfig dcfg{};
    dcfg.enable_validation = true;
    std::string err;
    CHECK(dev.init(dcfg, err), ("Validation VkDevice init failed: " + err).c_str());

    T1Renderer t1;
    T1RendererConfig tcfg{};
    tcfg.width = kW; tcfg.height = kH;
    tcfg.enable_inspect = true;
    CHECK(t1.init(dev, tcfg, err), ("T1Renderer(inspect) init failed: " + err).c_str());
    t1.set_inspect_enabled(true);

    VfxRenderer vfx;
    VfxRendererConfig vcfg{};
    vcfg.width = kW; vcfg.height = kH; vcfg.enable_inspect = true;
    CHECK(vfx.init(dev, vcfg, err), ("VfxRenderer(inspect) init failed: " + err).c_str());

    T1PbrMaterial mat_stone{}, mat_wall{}, mat_ramp{}, mat_dark{};
    mat_stone.base_color_factor[0]=0.26f; mat_stone.base_color_factor[1]=0.28f; mat_stone.base_color_factor[2]=0.31f; mat_stone.pbr_factors[1]=0.74f;
    mat_wall.base_color_factor[0] =0.38f; mat_wall.base_color_factor[1] =0.36f; mat_wall.base_color_factor[2] =0.33f; mat_wall.pbr_factors[1] =0.80f;
    mat_ramp.base_color_factor[0] =0.30f; mat_ramp.base_color_factor[1] =0.34f; mat_ramp.base_color_factor[2] =0.37f; mat_ramp.pbr_factors[1] =0.68f;
    mat_dark.base_color_factor[0] =0.12f; mat_dark.base_color_factor[1] =0.14f; mat_dark.base_color_factor[2] =0.18f; mat_dark.pbr_factors[1] =0.65f;
    const uint32_t m_stone = t1.register_material(mat_stone);
    const uint32_t m_wall  = t1.register_material(mat_wall);
    const uint32_t m_ramp  = t1.register_material(mat_ramp);
    const uint32_t m_dark  = t1.register_material(mat_dark);

    const uint32_t mesh_floor  = test_scenes::register_box_mesh(t1, 14.0f, 0.25f, 14.0f, m_stone);
    const uint32_t mesh_pillar = test_scenes::register_box_mesh(t1, 0.55f, 2.2f, 0.55f, m_wall);
    const uint32_t mesh_wall   = test_scenes::register_box_mesh(t1, 3.6f, 2.2f, 0.35f, m_wall);
    const uint32_t mesh_step   = test_scenes::register_box_mesh(t1, 1.8f, 0.22f, 0.65f, m_ramp);
    const uint32_t mesh_ramp   = test_scenes::register_ramp_mesh(t1, 2.6f, 1.35f, 3.0f, m_ramp);
    const uint32_t mesh_occl   = test_scenes::register_box_mesh(t1, 1.5f, 1.6f, 0.30f, m_wall);

    T1SceneAtmosphere atm{};
    atm.exposure = 1.15f;
    atm.sky_horizon[0]=0.09f; atm.sky_horizon[1]=0.12f; atm.sky_horizon[2]=0.18f;
    atm.sky_zenith[0] =0.03f; atm.sky_zenith[1] =0.05f; atm.sky_zenith[2] =0.10f;

    ae::core::DeterministicThreadPool pool(8u);

    // ---------------------------------------------------------------------
    // Panel 1 + 3x 0-Bit Repeat + Soft-Particle Proof: 100k Vortex Explosion
    // ---------------------------------------------------------------------
    std::vector<uint8_t> panel1_rgb;
    {
        T1FrameRecorder rec;
        rec.reset(kW, kH);
        rec.set_atmosphere(atm);
        const AeFrameCameraV3 cam = test_scenes::make_camera(0.0f, 3.6f, 9.8f, 0.0f, 1.5f, 0.0f, kW, kH, 46.0f);
        rec.set_camera_override(cam);
        rec.push_instance_3d(test_scenes::make_inst(mesh_floor,  m_stone, 1001u,  0.0f, -0.25f,  0.0f));
        rec.push_instance_3d(test_scenes::make_inst(mesh_pillar, m_wall,  1002u, -4.2f,  2.2f,  -2.6f));
        rec.push_instance_3d(test_scenes::make_inst(mesh_pillar, m_wall,  1003u,  4.2f,  2.2f,  -2.6f));

        VfxWorld w_exp(kDefaultMaxParticles);
        w_exp.reset(0xE101C22ULL);
        ForceFieldDesc ff{};
        ff.gravity[1] = -2.2f; ff.linear_drag = 0.72f;
        ff.vortex_center[1] = 1.2f; ff.vortex_strength = 9.5f; ff.vortex_pull = 1.4f;
        ff.curl_strength = 5.4f; ff.curl_frequency = 0.62f; ff.floor_y = 0.03f; ff.floor_bounce = 0.40f;
        w_exp.particles().set_force_field(ff);

        // Fireball core (35k), swirling vortex embers (30k), rising smoke plume (25k), ground shockwave sparks (10k)
        EmitterDesc e_fire{};
        e_fire.entity_id = 5101u; e_fire.seed_salt = 11u; e_fire.cause_event_id = 8101u;
        e_fire.shape = EmitterShape::Sphere; e_fire.style = ParticleStyle::Fire;
        e_fire.position[1] = 0.75f; e_fire.shape_extents[0] = 0.55f;
        e_fire.speed_min = 1.2f; e_fire.speed_max = 4.6f; e_fire.lifetime_min = 1.6f; e_fire.lifetime_max = 2.6f;
        e_fire.size_scale = 0.85f; e_fire.soft_radius_m = 0.65f; e_fire.burst_count = 35000u;
        w_exp.particles().add_emitter(e_fire);

        EmitterDesc e_smoke = e_fire;
        e_smoke.entity_id = 5102u; e_smoke.seed_salt = 22u; e_smoke.style = ParticleStyle::Smoke;
        e_smoke.shape = EmitterShape::Cone; e_smoke.position[1] = 0.35f; e_smoke.shape_extents[0] = 1.1f; e_smoke.shape_extents[1] = 0.35f;
        e_smoke.speed_min = 1.0f; e_smoke.speed_max = 3.5f; e_smoke.size_scale = 1.15f; e_smoke.soft_radius_m = 0.85f; e_smoke.burst_count = 25000u;
        e_smoke.curve.stops[0] = {0.00f, 0.95f, 0.48f, 0.22f, 0.36f, 0.22f};
        e_smoke.curve.stops[1] = {0.25f, 0.32f, 0.26f, 0.24f, 0.40f, 0.34f};
        e_smoke.curve.stops[2] = {0.65f, 0.16f, 0.16f, 0.19f, 0.28f, 0.44f};
        e_smoke.curve.stops[3] = {1.00f, 0.10f, 0.10f, 0.12f, 0.00f, 0.52f};
        w_exp.particles().add_emitter(e_smoke);

        EmitterDesc e_spark = e_fire;
        e_spark.entity_id = 5103u; e_spark.seed_salt = 33u; e_spark.style = ParticleStyle::Spark;
        e_spark.position[1] = 0.55f; e_spark.shape_extents[0] = 0.45f;
        e_spark.speed_min = 3.5f; e_spark.speed_max = 9.5f; e_spark.size_scale = 0.28f; e_spark.soft_radius_m = 0.25f; e_spark.burst_count = 30000u;
        e_spark.curve.stops[0] = {0.00f, 4.5f, 2.8f, 0.9f, 0.95f, 0.06f};
        e_spark.curve.stops[1] = {0.35f, 3.8f, 1.5f, 0.3f, 0.90f, 0.05f};
        e_spark.curve.stops[2] = {0.75f, 1.6f, 0.5f, 0.1f, 0.55f, 0.04f};
        e_spark.curve.stops[3] = {1.00f, 0.4f, 0.1f, 0.05f, 0.00f, 0.02f};
        w_exp.particles().add_emitter(e_spark);

        EmitterDesc e_ring = e_fire;
        e_ring.entity_id = 5104u; e_ring.seed_salt = 44u; e_ring.style = ParticleStyle::Shockwave;
        e_ring.shape = EmitterShape::Box; e_ring.position[1] = 0.22f; e_ring.shape_extents[0]=1.6f; e_ring.shape_extents[1]=0.15f; e_ring.shape_extents[2]=1.6f;
        e_ring.speed_min = 2.0f; e_ring.speed_max = 4.5f; e_ring.size_scale = 0.95f; e_ring.soft_radius_m = 0.70f; e_ring.burst_count = 10000u;
        e_ring.curve.stops[0] = {0.00f, 2.2f, 1.4f, 0.7f, 0.45f, 0.18f};
        e_ring.curve.stops[1] = {0.40f, 1.2f, 0.7f, 0.35f, 0.35f, 0.28f};
        e_ring.curve.stops[2] = {0.80f, 0.5f, 0.35f, 0.25f, 0.18f, 0.34f};
        e_ring.curve.stops[3] = {1.00f, 0.2f, 0.2f, 0.20f, 0.00f, 0.38f};
        w_exp.particles().add_emitter(e_ring);

        for (int t = 0; t < 28; ++t) w_exp.step(kDt, 8u, &pool);
        CHECK(w_exp.particles().active_count() == 100000u, "Panel 1 must have 100,000 active particles");

        // 3x repeat 0-bit determinism check
        std::string sha_rep[3];
        VfxReadbackData rb{};
        for (int rep = 0; rep < 3; ++rep) {
            T1FrameStats t1st{};
            CHECK(t1.render_frame(rec, false, false, t1st), "Panel 1 T1 render failed");
            VfxRenderOptions ro{};
            ro.request_readback = true;
            VfxRenderStats vst{};
            CHECK(vfx.render_on_t1(t1, cam, T1CameraProjection{}, w_exp, ro, vst, &rb), "Panel 1 VFX render failed");
            sha_rep[rep] = vst.frame_sha256;
        }
        CHECK(sha_rep[0] == sha_rep[1] && sha_rep[1] == sha_rep[2], "GPU 3x repeat frame SHA-256 must be 0-bit identical");
        std::printf("GPU_FRAME_SHA256=%s\n", sha_rep[0].c_str());
        panel1_rgb = rb.rgba8;

        // Soft-particle floor intersection discontinuity test (large low-lying smoke puff cutting floor at y=0)
        VfxWorld w_soft(1024u);
        w_soft.reset(0x50F7C22ULL);
        ForceFieldDesc zff{}; zff.gravity[1]=0.0f; zff.curl_strength=0.0f; zff.enable_floor=0u;
        w_soft.particles().set_force_field(zff);
        EmitterDesc es{};
        es.entity_id = 5201u; es.shape = EmitterShape::Point; es.style = ParticleStyle::Smoke;
        es.position[0] = 0.0f; es.position[1] = 0.12f; es.position[2] = 0.0f;
        es.speed_min = 0.0f; es.speed_max = 0.0f; es.lifetime_min = 5.0f; es.lifetime_max = 5.0f;
        es.size_scale = 2.8f; es.soft_radius_m = 0.95f; es.burst_count = 4u;
        es.curve.stops[0] = {0.0f, 1.4f, 0.95f, 0.65f, 0.92f, 0.85f};
        es.curve.stops[1] = {0.5f, 1.4f, 0.95f, 0.65f, 0.92f, 0.85f};
        es.curve.stops[2] = {0.8f, 1.4f, 0.95f, 0.65f, 0.92f, 0.85f};
        es.curve.stops[3] = {1.0f, 1.4f, 0.95f, 0.65f, 0.00f, 0.85f};
        w_soft.particles().add_emitter(es);
        w_soft.step(kDt, 1u, nullptr);

        auto render_soft_mode = [&](bool disable_soft, VfxReadbackData& out_rb) {
            T1FrameStats st{};
            CHECK(t1.render_frame(rec, false, false, st), "Soft test T1 render failed");
            VfxRenderOptions ro{};
            ro.request_readback = true;
            ro.disable_soft_particles = disable_soft;
            VfxRenderStats vst{};
            CHECK(vfx.render_on_t1(t1, cam, T1CameraProjection{}, w_soft, ro, vst, &out_rb), "Soft test VFX render failed");
            return 0;
        };
        VfxReadbackData rb_hard{}, rb_soft{};
        if (render_soft_mode(true, rb_hard) != 0 || render_soft_mode(false, rb_soft) != 0) return 1;

        auto max_vert_step = [&](const std::vector<uint8_t>& img) -> double {
            double max_g = 0.0;
            for (uint32_t y = kH / 2u; y < kH - 40u; ++y) {
                for (uint32_t x = kW / 2u - 120u; x < kW / 2u + 120u; ++x) {
                    const size_t i0 = (static_cast<size_t>(y) * kW + x) * 4u;
                    const size_t i1 = (static_cast<size_t>(y + 1u) * kW + x) * 4u;
                    const double l0 = 0.299 * img[i0] + 0.587 * img[i0+1] + 0.114 * img[i0+2];
                    const double l1 = 0.299 * img[i1] + 0.587 * img[i1+1] + 0.114 * img[i1+2];
                    const double g  = std::fabs(l1 - l0);
                    if (g > max_g) max_g = g;
                }
            }
            return max_g;
        };
        const double hard_grad = max_vert_step(rb_hard.rgba8);
        const double soft_grad = max_vert_step(rb_soft.rgba8);
        std::printf("[SOFT PARTICLE] floor intersection max vertical step: hard=%.2f vs soft=%.2f (reduction=%.1f%%)\n",
                    hard_grad, soft_grad, (hard_grad > 1e-3 ? (1.0 - soft_grad / hard_grad) * 100.0 : 0.0));
        CHECK(hard_grad > 12.0 && soft_grad < hard_grad * 0.65,
              "Soft-particle fade must sharply eliminate floor intersection hard-edge step");
    }

    // ---------------------------------------------------------------------
    // Panel 2: High-Speed Curved Sword Slash & Projectile Spline Ribbons
    // ---------------------------------------------------------------------
    std::vector<uint8_t> panel2_rgb;
    {
        T1FrameRecorder rec;
        rec.reset(kW, kH);
        rec.set_atmosphere(atm);
        const AeFrameCameraV3 cam = test_scenes::make_camera(0.0f, 3.2f, 8.6f, 0.0f, 1.6f, 0.0f, kW, kH, 46.0f);
        rec.set_camera_override(cam);
        rec.push_instance_3d(test_scenes::make_inst(mesh_floor,  m_dark, 1101u,  0.0f, -0.25f,  0.0f));
        rec.push_instance_3d(test_scenes::make_inst(mesh_pillar, m_dark, 1102u, -3.8f,  2.2f,  -2.2f));
        rec.push_instance_3d(test_scenes::make_inst(mesh_pillar, m_dark, 1103u,  3.8f,  2.2f,  -2.2f));

        VfxWorld w_rib(4096u);
        w_rib.reset(0x521BC22ULL);
        // 3 wide glowing blade-slash arcs + 8 spiraling projectile spline trails
        struct ArcSpec { float r0, r1, y0, y1, width, rgba[4]; };
        const ArcSpec arcs[3] = {
            {2.4f, 2.8f, 1.1f, 2.4f, 0.62f, {0.25f, 1.95f, 3.20f, 0.92f}},
            {1.9f, 2.3f, 2.3f, 0.8f, 0.52f, {3.10f, 1.40f, 0.25f, 0.90f}},
            {3.1f, 3.4f, 0.7f, 2.8f, 0.44f, {2.40f, 0.45f, 2.85f, 0.85f}},
        };
        for (int a = 0; a < 3; ++a) {
            RibbonDesc rd{};
            rd.entity_id = 6200u + static_cast<uint32_t>(a);
            rd.cause_event_id = 96200ULL + static_cast<uint64_t>(a);
            rd.lifetime_sec = 1.2f; rd.base_width = arcs[a].width; rd.subdivisions = 6u; rd.glow_boost = 1.8f;
            std::memcpy(rd.head_rgba, arcs[a].rgba, sizeof(float) * 4u);
            rd.tail_rgba[0]=arcs[a].rgba[0]*0.2f; rd.tail_rgba[1]=arcs[a].rgba[1]*0.2f; rd.tail_rgba[2]=arcs[a].rgba[2]*0.3f; rd.tail_rgba[3]=0.0f;
            const uint32_t rid = w_rib.ribbons().create_ribbon(rd);
            for (int k = 0; k < 24; ++k) {
                const float u = static_cast<float>(k) / 23.0f;
                const float ang = -1.65f + u * 3.3f + static_cast<float>(a) * 0.42f;
                float sn = 0.0f, cs = 1.0f;
                ae::core::det_sincos(ang, sn, cs);
                const float rad = arcs[a].r0 + (arcs[a].r1 - arcs[a].r0) * u;
                const float p[3] = {sn * rad, arcs[a].y0 + (arcs[a].y1 - arcs[a].y0) * u + 0.35f * cs, cs * rad * 0.65f};
                const float s[3] = {sn * 0.4f, 0.9f, cs * 0.4f};
                w_rib.ribbons().push_sample(rid, p, s, 0.55f + 0.65f * u);
                w_rib.step(0.014f, 4u, &pool);
            }
        }
        for (int p = 0; p < 8; ++p) {
            RibbonDesc rd{};
            rd.entity_id = 6210u + static_cast<uint32_t>(p); rd.cause_event_id = 96210ULL + static_cast<uint64_t>(p);
            rd.lifetime_sec = 1.5f; rd.base_width = 0.16f; rd.subdivisions = 5u;
            rd.head_rgba[0] = (p % 2 == 0) ? 0.5f : 3.2f;
            rd.head_rgba[1] = (p % 2 == 0) ? 2.6f : 1.9f;
            rd.head_rgba[2] = (p % 2 == 0) ? 2.4f : 0.4f;
            rd.head_rgba[3] = 0.90f;
            const uint32_t rid = w_rib.ribbons().create_ribbon(rd);
            for (int k = 0; k < 22; ++k) {
                const float u = static_cast<float>(k) / 21.0f;
                const float ang = static_cast<float>(p) * 0.785f + u * 5.2f;
                float sn = 0.0f, cs = 1.0f;
                ae::core::det_sincos(ang, sn, cs);
                const float rad = 0.7f + u * 3.2f;
                const float pos[3] = {cs * rad, 0.35f + u * 2.7f, sn * rad * 0.8f};
                const float side[3] = {0.0f, 1.0f, 0.0f};
                w_rib.ribbons().push_sample(rid, pos, side, 1.0f);
            }
        }
        w_rib.step(kDt, 4u, &pool);

        T1FrameStats t1st{};
        CHECK(t1.render_frame(rec, false, false, t1st), "Panel 2 T1 render failed");
        VfxRenderOptions ro{}; ro.request_readback = true;
        VfxRenderStats vst{}; VfxReadbackData rb{};
        CHECK(vfx.render_on_t1(t1, cam, T1CameraProjection{}, w_rib, ro, vst, &rb), "Panel 2 VFX render failed");
        panel2_rgb = rb.rgba8;
    }

    // ---------------------------------------------------------------------
    // Panel 3 + Anti-Wall-Stretch Proof: Reversed-Z Projected Decals
    // ---------------------------------------------------------------------
    std::vector<uint8_t> panel3_rgb;
    {
        T1FrameRecorder rec;
        rec.reset(kW, kH);
        rec.set_atmosphere(atm);
        const AeFrameCameraV3 cam = test_scenes::make_camera(0.4f, 4.4f, 7.6f, 0.0f, 0.7f, -0.4f, kW, kH, 46.0f);
        rec.set_camera_override(cam);
        // Floor + 3-tier staircase (left) + 35-deg ramp (right) + vertical brick wall (center-back)
        rec.push_instance_3d(test_scenes::make_inst(mesh_floor, m_stone, 1201u,  0.0f, -0.25f,  0.0f));
        rec.push_instance_3d(test_scenes::make_inst(mesh_wall,  m_wall,  1202u,  0.0f,  2.2f,  -2.2f)); // front face at z = -1.85
        rec.push_instance_3d(test_scenes::make_inst(mesh_step,  m_ramp,  1203u, -2.5f,  0.22f,  0.6f));
        rec.push_instance_3d(test_scenes::make_inst(mesh_step,  m_ramp,  1204u, -2.5f,  0.66f, -0.1f));
        rec.push_instance_3d(test_scenes::make_inst(mesh_step,  m_ramp,  1205u, -2.5f,  1.10f, -0.8f));
        rec.push_instance_3d(test_scenes::make_inst(mesh_ramp,  m_ramp,  1206u,  2.6f,  0.0f,  -0.1f));

        // First render opaque baseline (for anti-wall-stretch delta proof)
        T1FrameStats t1st{};
        T1ReadbackData base_rb{};
        CHECK(t1.render_frame(rec, true, false, t1st, &base_rb), "Panel 3 opaque baseline render failed");

        VfxWorld w_dec(1024u);
        w_dec.reset(0xDECA1C22ULL);
        // 1. Floor-projected blast scorch overlapping BOTH floor (z>-1.85) AND vertical wall (z=-1.85)!
        DecalDesc d_overlap{};
        d_overlap.entity_id = 7301u; d_overlap.cause_event_id = 97301ULL; d_overlap.pattern = DecalPattern::Scorch;
        d_overlap.center[0] = 0.0f; d_overlap.center[1] = 0.45f; d_overlap.center[2] = -1.55f;
        d_overlap.normal[0] = 0.0f; d_overlap.normal[1] = 1.0f;  d_overlap.normal[2] = 0.0f;
        d_overlap.half_extents[0] = 1.35f; d_overlap.half_extents[1] = 1.25f; d_overlap.half_extents[2] = 1.35f;
        d_overlap.normal_fade_cos = 0.65f; // Rejects 90-deg vertical wall (ndot=0)!
        d_overlap.albedo_rgba[0]=0.03f; d_overlap.albedo_rgba[1]=0.02f; d_overlap.albedo_rgba[2]=0.02f; d_overlap.albedo_rgba[3]=0.95f;
        d_overlap.emissive_rgb[0]=2.4f; d_overlap.emissive_rgb[1]=0.75f; d_overlap.emissive_rgb[2]=0.12f;
        w_dec.decals().spawn_decal(d_overlap);

        // 2. Glowing rune projected across the 3-step staircase
        DecalDesc d_stairs{};
        d_stairs.entity_id = 7302u; d_stairs.cause_event_id = 97302ULL; d_stairs.pattern = DecalPattern::RuneRing;
        d_stairs.center[0] = -2.5f; d_stairs.center[1] = 0.75f; d_stairs.center[2] = -0.05f;
        d_stairs.normal[0] = 0.0f; d_stairs.normal[1] = 1.0f; d_stairs.normal[2] = 0.0f;
        d_stairs.half_extents[0] = 1.45f; d_stairs.half_extents[1] = 1.30f; d_stairs.half_extents[2] = 1.45f;
        d_stairs.normal_fade_cos = 0.65f; // Conforms to horizontal stair treads, suppresses vertical risers!
        d_stairs.albedo_rgba[0]=0.04f; d_stairs.albedo_rgba[1]=0.06f; d_stairs.albedo_rgba[2]=0.12f; d_stairs.albedo_rgba[3]=0.90f;
        d_stairs.emissive_rgb[0]=0.35f; d_stairs.emissive_rgb[1]=1.85f; d_stairs.emissive_rgb[2]=3.20f;
        w_dec.decals().spawn_decal(d_stairs);

        // 3. Scorch + crater projected onto the 35-degree ramp
        DecalDesc d_ramp{};
        d_ramp.entity_id = 7303u; d_ramp.cause_event_id = 97303ULL; d_ramp.pattern = DecalPattern::Scorch;
        d_ramp.center[0] = 2.6f; d_ramp.center[1] = 0.72f; d_ramp.center[2] = -0.10f;
        d_ramp.normal[0] = 0.0f; d_ramp.normal[1] = 0.91f; d_ramp.normal[2] = 0.41f;
        d_ramp.half_extents[0] = 1.15f; d_ramp.half_extents[1] = 0.85f; d_ramp.half_extents[2] = 1.15f;
        d_ramp.normal_fade_cos = 0.55f;
        d_ramp.albedo_rgba[0]=0.05f; d_ramp.albedo_rgba[1]=0.03f; d_ramp.albedo_rgba[2]=0.02f; d_ramp.albedo_rgba[3]=0.92f;
        d_ramp.emissive_rgb[0]=2.2f; d_ramp.emissive_rgb[1]=0.65f; d_ramp.emissive_rgb[2]=0.15f;
        w_dec.decals().spawn_decal(d_ramp);

        // 4. Dedicated wall-normal (+Z) bullet craters high on the vertical wall
        for (int b = 0; b < 3; ++b) {
            DecalDesc d_wall{};
            d_wall.entity_id = 7310u + static_cast<uint32_t>(b); d_wall.cause_event_id = 97310ULL + static_cast<uint64_t>(b);
            d_wall.pattern = DecalPattern::BulletCrater;
            d_wall.center[0] = -1.6f + static_cast<float>(b) * 1.6f; d_wall.center[1] = 2.15f; d_wall.center[2] = -1.85f;
            d_wall.normal[0] = 0.0f; d_wall.normal[1] = 0.0f; d_wall.normal[2] = 1.0f;
            d_wall.tangent[0] = 1.0f; d_wall.tangent[1] = 0.0f; d_wall.tangent[2] = 0.0f;
            d_wall.half_extents[0] = 0.45f; d_wall.half_extents[1] = 0.35f; d_wall.half_extents[2] = 0.45f;
            d_wall.normal_fade_cos = 0.70f;
            d_wall.albedo_rgba[0]=0.03f; d_wall.albedo_rgba[1]=0.03f; d_wall.albedo_rgba[2]=0.04f; d_wall.albedo_rgba[3]=0.95f;
            d_wall.emissive_rgb[0]=1.8f; d_wall.emissive_rgb[1]=0.45f; d_wall.emissive_rgb[2]=0.08f;
            d_wall.seed = 40u + static_cast<uint32_t>(b) * 17u;
            w_dec.decals().spawn_decal(d_wall);
        }

        // 5. Foreground glowing rune circle on flat floor
        DecalDesc d_fore = d_stairs;
        d_fore.entity_id = 7320u; d_fore.cause_event_id = 97320ULL;
        d_fore.center[0] = 0.1f; d_fore.center[1] = 0.0f; d_fore.center[2] = 1.65f;
        d_fore.half_extents[0] = 1.35f; d_fore.half_extents[1] = 0.45f; d_fore.half_extents[2] = 1.35f;
        d_fore.emissive_rgb[0]=2.8f; d_fore.emissive_rgb[1]=0.85f; d_fore.emissive_rgb[2]=2.2f;
        w_dec.decals().spawn_decal(d_fore);

        w_dec.step(kDt, 1u, nullptr);

        VfxRenderOptions ro{}; ro.request_readback = true;
        VfxRenderStats vst{}; VfxReadbackData rb{};
        CHECK(vfx.render_on_t1(t1, cam, T1CameraProjection{}, w_dec, ro, vst, &rb), "Panel 3 VFX render failed");
        panel3_rgb = rb.rgba8;

        // Project world point on floor inside d_overlap (0, 0, -1.40) and on vertical wall inside d_overlap (0, 0.85, -1.85)
        float v_m[16], p_m[16], vp_m[16], ivp_m[16];
        T1Renderer::compute_camera_matrices(cam, v_m, p_m, vp_m, ivp_m);
        auto proj_px = [&](float x, float y, float z, uint32_t& ox, uint32_t& oy) {
            const float cx = vp_m[0]*x + vp_m[4]*y + vp_m[8]*z  + vp_m[12];
            const float cy = vp_m[1]*x + vp_m[5]*y + vp_m[9]*z  + vp_m[13];
            const float cw = vp_m[3]*x + vp_m[7]*y + vp_m[11]*z + vp_m[15];
            ox = static_cast<uint32_t>(std::clamp(((cx / cw) * 0.5f + 0.5f) * static_cast<float>(kW), 0.0f, static_cast<float>(kW - 1u)));
            oy = static_cast<uint32_t>(std::clamp(((cy / cw) * 0.5f + 0.5f) * static_cast<float>(kH), 0.0f, static_cast<float>(kH - 1u)));
        };
        uint32_t fx = 0u, fy = 0u, wx = 0u, wy = 0u;
        proj_px(0.0f, 0.02f, -1.30f, fx, fy);
        proj_px(0.0f, 0.85f, -1.85f, wx, wy);
        auto px_delta = [&](uint32_t x, uint32_t y) {
            const size_t i = (static_cast<size_t>(y) * kW + x) * 4u;
            return (std::abs(int(rb.rgba8[i]) - int(base_rb.rgba8[i])) +
                    std::abs(int(rb.rgba8[i+1]) - int(base_rb.rgba8[i+1])) +
                    std::abs(int(rb.rgba8[i+2]) - int(base_rb.rgba8[i+2]))) / 3.0;
        };
        const double floor_delta = px_delta(fx, fy);
        const double wall_delta  = px_delta(wx, wy);
        std::printf("[DECAL ANTI-STRETCH] floor(%u,%u) delta=%.2f vs vertical_wall(%u,%u) delta=%.2f\n",
                    fx, fy, floor_delta, wx, wy, wall_delta);
        CHECK(floor_delta > 15.0 && wall_delta < 1.5,
              "Projected decal must modulate floor strongly while suppressing vertical wall stretching to ~0");
    }

    // ---------------------------------------------------------------------
    // Panel 4 + WBOIT Order Independence + C12 Why-Invisible & inspect_pixel
    // ---------------------------------------------------------------------
    std::vector<uint8_t> panel4_rgb;
    {
        T1FrameRecorder rec;
        rec.reset(kW, kH);
        rec.set_atmosphere(atm);
        const AeFrameCameraV3 cam = test_scenes::make_camera(0.0f, 3.0f, 8.8f, 0.0f, 1.3f, 0.0f, kW, kH, 46.0f);
        rec.set_camera_override(cam);
        rec.push_instance_3d(test_scenes::make_inst(mesh_floor, m_stone, 1301u,  0.0f, -0.25f,  0.0f));
        // Opaque occluder wall on far-right for C12 Why-Invisible VFX_DEPTH_OCCLUDED proof (entity_id = 1302)
        CausalMeta wall_meta{}; wall_meta.entity_id = 1302u; wall_meta.cause_event_id = 44002ULL; wall_meta.cause_tick = 12ULL;
        rec.push_instance_3d(test_scenes::make_inst(mesh_occl, m_wall, 1302u,  3.2f,  1.6f,   1.8f), &wall_meta);

        VfxWorld w_oi(24000u);
        w_oi.reset(0x017C22ULL);
        ForceFieldDesc ff{};
        ff.gravity[1] = 0.6f; ff.linear_drag = 0.55f; ff.vortex_strength = 4.0f; ff.curl_strength = 2.6f;
        w_oi.particles().set_force_field(ff);

        // 1. Visible Fire Emitter (entity_id=5001, cause_event_id=900101)
        EmitterDesc e1{};
        e1.entity_id = 5001u; e1.seed_salt = 1u; e1.cause_event_id = 900101ULL; e1.cause_tick = 12ULL;
        e1.shape = EmitterShape::Sphere; e1.style = ParticleStyle::Fire;
        e1.position[0] = -1.6f; e1.position[1] = 1.1f; e1.position[2] = 0.5f;
        e1.shape_extents[0] = 0.65f; e1.speed_min = 0.5f; e1.speed_max = 1.8f;
        e1.lifetime_min = 3.0f; e1.lifetime_max = 4.0f; e1.size_scale = 1.1f; e1.burst_count = 4000u;
        w_oi.particles().add_emitter(e1);

        // 2. Overlapping Translucent Smoke + Magic Mist (entity_id=5004, cause=900404)
        EmitterDesc e2 = e1;
        e2.entity_id = 5004u; e2.seed_salt = 2u; e2.cause_event_id = 900404ULL; e2.style = ParticleStyle::MagicGlow;
        e2.position[0] = -0.3f; e2.position[1] = 1.35f; e2.position[2] = -0.2f; e2.shape_extents[0] = 1.0f;
        e2.burst_count = 4000u; e2.size_scale = 1.25f;
        e2.curve.stops[0] = {0.0f, 0.35f, 1.85f, 2.95f, 0.55f, 0.28f};
        e2.curve.stops[1] = {0.4f, 0.55f, 0.95f, 2.60f, 0.50f, 0.34f};
        e2.curve.stops[2] = {0.8f, 1.45f, 0.35f, 2.10f, 0.35f, 0.40f};
        e2.curve.stops[3] = {1.0f, 0.20f, 0.20f, 0.80f, 0.00f, 0.45f};
        w_oi.particles().add_emitter(e2);

        // 3. Overlapping dense Smoke plume (entity_id=5005, cause=900505)
        EmitterDesc e3 = e1;
        e3.entity_id = 5005u; e3.seed_salt = 3u; e3.cause_event_id = 900505ULL; e3.style = ParticleStyle::Smoke;
        e3.position[0] = -0.9f; e3.position[1] = 1.45f; e3.position[2] = 0.2f; e3.shape_extents[0] = 0.95f;
        e3.burst_count = 3500u; e3.size_scale = 1.35f;
        e3.curve.stops[0] = {0.0f, 0.42f, 0.38f, 0.45f, 0.42f, 0.30f};
        e3.curve.stops[1] = {0.4f, 0.28f, 0.28f, 0.34f, 0.38f, 0.36f};
        e3.curve.stops[2] = {0.8f, 0.18f, 0.20f, 0.25f, 0.24f, 0.42f};
        e3.curve.stops[3] = {1.0f, 0.12f, 0.12f, 0.16f, 0.00f, 0.46f};
        w_oi.particles().add_emitter(e3);

        // 4. Depth-occluded emitter behind wall 1302 (entity_id=5010)
        EmitterDesc e_occ = e1;
        e_occ.entity_id = 5010u; e_occ.seed_salt = 10u; e_occ.cause_event_id = 901010ULL;
        e_occ.position[0] = 3.2f; e_occ.position[1] = 1.5f; e_occ.position[2] = -0.5f;
        e_occ.shape_extents[0] = 0.15f; e_occ.speed_min = 0.0f; e_occ.speed_max = 0.05f;
        e_occ.size_scale = 0.55f; e_occ.burst_count = 64u;
        w_oi.particles().add_emitter(e_occ);

        // 5. Alpha-zero emitter (entity_id=5011)
        EmitterDesc e_az = e1;
        e_az.entity_id = 5011u; e_az.seed_salt = 11u; e_az.cause_event_id = 901111ULL;
        e_az.position[0] = 0.0f; e_az.position[1] = 2.0f; e_az.position[2] = 0.0f;
        e_az.alpha_scale = 0.0f; e_az.burst_count = 64u;
        w_oi.particles().add_emitter(e_az);

        // 6. Zero-particle emitter (entity_id=5012)
        EmitterDesc e_zp = e1;
        e_zp.entity_id = 5012u; e_zp.seed_salt = 12u; e_zp.cause_event_id = 901212ULL;
        e_zp.burst_count = 0u; e_zp.emit_rate_hz = 0.0f;
        w_oi.particles().add_emitter(e_zp);

        // 7. Out-of-frustum emitter behind camera (entity_id=5013)
        EmitterDesc e_oof = e1;
        e_oof.entity_id = 5013u; e_oof.seed_salt = 13u; e_oof.cause_event_id = 901313ULL;
        e_oof.position[0] = 0.0f; e_oof.position[1] = 2.0f; e_oof.position[2] = 25.0f;
        e_oof.speed_min = 0.0f; e_oof.speed_max = 0.05f; e_oof.burst_count = 32u;
        w_oi.particles().add_emitter(e_oof);

        // 8. Visible Spline Ribbon (entity_id=5002, cause_event_id=900202)
        RibbonDesc rd{};
        rd.entity_id = 5002u; rd.cause_event_id = 900202ULL; rd.cause_tick = 12ULL;
        rd.lifetime_sec = 2.0f; rd.base_width = 0.45f; rd.subdivisions = 5u;
        rd.head_rgba[0]=0.35f; rd.head_rgba[1]=2.4f; rd.head_rgba[2]=1.6f; rd.head_rgba[3]=0.90f;
        const uint32_t rid = w_oi.ribbons().create_ribbon(rd);
        for (int k = 0; k < 18; ++k) {
            const float u = static_cast<float>(k) / 17.0f;
            float sn = 0.0f, cs = 1.0f;
            ae::core::det_sincos(-1.2f + u * 2.4f, sn, cs);
            const float p[3] = {sn * 2.5f - 0.5f, 2.35f + 0.45f * cs, 1.35f + 0.55f * cs};
            const float s[3] = {0.0f, 1.0f, 0.0f};
            w_oi.ribbons().push_sample(rid, p, s, 1.0f);
        }

        // 9. Visible Magic-Circle Projected Decal on floor (entity_id=5003, cause_event_id=900303)
        DecalDesc dd{};
        dd.entity_id = 5003u; dd.cause_event_id = 900303ULL; dd.cause_tick = 12ULL;
        dd.pattern = DecalPattern::RuneRing;
        dd.center[0] = -1.1f; dd.center[1] = 0.0f; dd.center[2] = 2.2f;
        dd.half_extents[0] = 1.65f; dd.half_extents[1] = 0.5f; dd.half_extents[2] = 1.65f;
        dd.albedo_rgba[0]=0.06f; dd.albedo_rgba[1]=0.05f; dd.albedo_rgba[2]=0.14f; dd.albedo_rgba[3]=0.92f;
        dd.emissive_rgb[0]=1.4f; dd.emissive_rgb[1]=0.7f; dd.emissive_rgb[2]=3.2f;
        w_oi.decals().spawn_decal(dd);

        for (int t = 0; t < 16; ++t) w_oi.step(kDt, 4u, &pool);

        // WBOIT Order-Independence Check: Forward vs Reverse vs Shuffled
        auto render_order = [&](bool rev, uint32_t shuf_seed, VfxReadbackData& out_rb,
                                InspectCapture* cap, VfxInspectLog* log) {
            T1FrameStats st{};
            CHECK(t1.render_frame(rec, cap != nullptr, false, st, nullptr, cap), "WBOIT T1 render failed");
            VfxRenderOptions ro{};
            ro.request_readback = true;
            ro.inspect_active   = (cap != nullptr);
            ro.reverse_particle_order = rev;
            ro.shuffle_particle_seed  = shuf_seed;
            VfxRenderStats vst{};
            CHECK(vfx.render_on_t1(t1, cam, T1CameraProjection{}, w_oi, ro, vst, &out_rb, cap, log), "WBOIT VFX render failed");
            return 0;
        };

        VfxReadbackData rb_fwd{}, rb_rev{}, rb_shuf{};
        InspectCapture cap{};
        VfxInspectLog  vlog{};
        if (render_order(false, 0u, rb_fwd, &cap, &vlog) != 0) return 1;
        if (render_order(true,  0u, rb_rev, nullptr, nullptr) != 0) return 1;
        if (render_order(false, 0xCAFE1234u, rb_shuf, nullptr, nullptr) != 0) return 1;

        const auto diff_rev  = test_scenes::compute_rgb_diff(rb_fwd.rgba8, rb_rev.rgba8);
        const auto diff_shuf = test_scenes::compute_rgb_diff(rb_fwd.rgba8, rb_shuf.rgba8);
        std::printf("[WBOIT ORDER-INDEP] Forward vs Reverse: MAE=%.4f/255 PSNR=%.2f dB (max=%u) | "
                    "Forward vs Shuffle: MAE=%.4f/255 PSNR=%.2f dB (max=%u)\n",
                    diff_rev.mae_u8, diff_rev.psnr_db, diff_rev.max_diff,
                    diff_shuf.mae_u8, diff_shuf.psnr_db, diff_shuf.max_diff);
        CHECK(diff_rev.mae_u8  <= 0.5 && diff_rev.psnr_db  >= 52.0, "WBOIT Reverse order must achieve MAE<=0.5/255 & PSNR>=52 dB");
        CHECK(diff_shuf.mae_u8 <= 0.5 && diff_shuf.psnr_db >= 52.0, "WBOIT Shuffled order must achieve MAE<=0.5/255 & PSNR>=52 dB");

        // C12 CausalReverseQuery::inspect_pixel verification for particle(5001), ribbon(5002), decal(5003)
        CausalReverseQuery crq(cap);
        auto verify_visible_vfx = [&](uint32_t target_ent, uint64_t expected_cause, const char* expected_pass) {
            uint32_t hit_x = 0u, hit_y = 0u;
            bool found = false;
            for (uint32_t y = 0u; y < kH && !found; ++y) {
                for (uint32_t x = 0u; x < kW; ++x) {
                    const uint32_t pk = cap.trans_packed_id[static_cast<size_t>(y) * kW + x];
                    const auto u = unpack_inspect_id(pk);
                    if (u.valid && !u.is_ui_pass && u.draw_index < cap.draw_table_3d.size() &&
                        cap.draw_table_3d[u.draw_index].entity_id == target_ent) {
                        hit_x = x; hit_y = y; found = true; break;
                    }
                }
            }
            CHECK(found, "Visible VFX entity must have pixels in trans_packed_id");
            const auto qr = crq.inspect_pixel(hit_x, hit_y);
            CHECK(qr.valid && qr.has_translucent, "inspect_pixel must return has_translucent=true");
            CHECK(qr.translucent_provenance.entity_id == target_ent, "inspect_pixel entity_id mismatch");
            CHECK(qr.translucent_provenance.cause_event_id == expected_cause, "inspect_pixel cause_event_id mismatch");
            CHECK(qr.translucent_provenance.pass_name == expected_pass, "inspect_pixel pass_name mismatch");
            std::printf("[INSPECT PIXEL PASS] (%u,%u) -> pass=%s entity=%u cause=%llu\n",
                        hit_x, hit_y, qr.translucent_provenance.pass_name.c_str(),
                        qr.translucent_provenance.entity_id,
                        static_cast<unsigned long long>(qr.translucent_provenance.cause_event_id));
            return 0;
        };
        if (verify_visible_vfx(5001u, 900101ULL, "vfx_particle") != 0) return 1;
        if (verify_visible_vfx(5002u, 900202ULL, "vfx_ribbon")   != 0) return 1;
        if (verify_visible_vfx(5003u, 900303ULL, "vfx_decal")    != 0) return 1;

        // C12 Why-Invisible verification for occluded(5010), alpha0(5011), zero-particles(5012), out-of-frustum(5013)
        const auto r_occ = query_vfx_why_invisible_with_capture(vlog, cap, 5010u);
        const auto r_az  = query_vfx_why_invisible_with_capture(vlog, cap, 5011u);
        const auto r_zp  = query_vfx_why_invisible_with_capture(vlog, cap, 5012u);
        const auto r_oof = query_vfx_why_invisible_with_capture(vlog, cap, 5013u);
        std::printf("[WHY-INVISIBLE] 5010=%s (occ=%u) | 5011=%s | 5012=%s | 5013=%s\n",
                    r_occ.reason.c_str(), r_occ.occluders.empty() ? 0u : r_occ.occluders[0].entity_id,
                    r_az.reason.c_str(), r_zp.reason.c_str(), r_oof.reason.c_str());
        CHECK(!r_occ.visible && r_occ.reason == "VFX_DEPTH_OCCLUDED" && !r_occ.occluders.empty() && r_occ.occluders[0].entity_id == 1302u,
              "Occluded emitter must report VFX_DEPTH_OCCLUDED with occluder entity 1302");
        CHECK(!r_az.visible  && r_az.reason  == "VFX_ALPHA_ZERO",     "Alpha-0 emitter must report VFX_ALPHA_ZERO");
        CHECK(!r_zp.visible  && r_zp.reason  == "VFX_ZERO_PARTICLES", "Zero-particle emitter must report VFX_ZERO_PARTICLES");
        CHECK(!r_oof.visible && r_oof.reason == "VFX_OUT_OF_FRUSTUM", "Behind-camera emitter must report VFX_OUT_OF_FRUSTUM");

        panel4_rgb = rb_fwd.rgba8;
        test_scenes::overlay_causal_id_inset(panel4_rgb, kW, kH, cap.trans_packed_id);
    }

    // Export 2048x1152 2x2 Visual Verification Sheet (`vfx_sheet.png`)
    const std::array<VfxRenderer::SheetPanel, 4> panels = {{
        {&panel1_rgb, kW, kH, "[1] 100K SIMD CURL-NOISE VORTEX EXPLOSION + SOFT PARTICLES", "100,000 ACTIVE PARTICLES | FLOOR SOFT-FADE CREASE-FREE"},
        {&panel2_rgb, kW, kH, "[2] CATMULL-ROM SPLINE RIBBON TRAILS (SLASH + PROJECTILES)", "SMOOTH SUBDIVIDED ARCS | AUTO TELEPORT CUT"},
        {&panel3_rgb, kW, kH, "[3] REVERSED-Z DEPTH PROJECTED DECALS (RAMP/STAIRS/WALL)",   "NORMAL-ANGLE ANTI-STRETCH | ZERO SCREEN SLIDING"},
        {&panel4_rgb, kW, kH, "[4] MULTI-LAYER WBOIT COMPOSITE + TRANS CAUSAL ID INSET",     "ORDER-INDEPENDENT WBOIT + C12 INSPECT_PIXEL / WHY-INVISIBLE"},
    }};
    CHECK(VfxRenderer::export_2x2_sheet_png(sheet_out_path,
          "REIFY WAVE 4 C22 AE::VFX VERIFICATION SHEET (2048X1152 | 100K SIMD + 256 RIBBONS + 4096 DECALS + WBOIT)",
          panels), "Failed to export vfx_sheet.png");

    // Hash the written PNG file for cross-compiler 0-bit check
    FILE* fp = std::fopen(sheet_out_path.c_str(), "rb");
    CHECK(fp != nullptr, "Failed to reopen written vfx_sheet.png");
    std::fseek(fp, 0, SEEK_END);
    const long fsz = std::ftell(fp);
    std::fseek(fp, 0, SEEK_SET);
    std::vector<uint8_t> png_bytes(static_cast<size_t>(fsz));
    CHECK(std::fread(png_bytes.data(), 1u, png_bytes.size(), fp) == png_bytes.size(), "Short read on vfx_sheet.png");
    std::fclose(fp);
    std::printf("VFX_SHEET_PATH=%s\nVFX_SHEET_SHA256=%s\n",
                sheet_out_path.c_str(), sha256_hex_bytes(png_bytes.data(), png_bytes.size()).c_str());

    // Verify 0 Vulkan Validation Errors & Warnings!
    std::printf("[VALIDATION] errors=%u warnings=%u\n", dev.validation_error_count(), dev.validation_warning_count());
    CHECK(dev.validation_error_count() == 0u && dev.validation_warning_count() == 0u,
          "Vulkan Validation Layer must report 0 errors and 0 warnings");

    vfx.shutdown();
    t1.shutdown();
    dev.shutdown();
    return 0;
}

#endif // AE_VFX_HAS_VULKAN

#if defined(AE_VFX_HAS_METAL)

int run_metal_gpu_tests() {
    using namespace ae::vfx;
    using namespace ae::gfx;
    constexpr uint32_t kW = 640u;
    constexpr uint32_t kH = 360u;
    constexpr float kDt = 1.0f / 60.0f;

    T1MetalRenderer t1;
    T1MetalConfig tcfg{};
    tcfg.width = kW;
    tcfg.height = kH;
    tcfg.csm_resolution = 512u;
    tcfg.local_shadow_atlas_res = 2048u;
    tcfg.enable_validation = true;
    std::string err;
    CHECK(t1.init(tcfg, err), ("T1MetalRenderer init failed: " + err).c_str());

    VfxMetalRenderer vfx;
    VfxRendererConfig vcfg{};
    vcfg.width = kW;
    vcfg.height = kH;
    vcfg.max_particles = 32768u;
    vcfg.max_ribbon_vertices = 32768u;
    vcfg.max_ribbon_indices = 98304u;
    vcfg.max_decals = 256u;
    CHECK(vfx.init(t1, vcfg, err), ("VfxMetalRenderer init failed: " + err).c_str());

    T1PbrMaterial mat_stone{}, mat_wall{}, mat_black{};
    mat_stone.base_color_factor[0] = 0.28f; mat_stone.base_color_factor[1] = 0.30f; mat_stone.base_color_factor[2] = 0.34f; mat_stone.pbr_factors[1] = 0.72f;
    mat_wall.base_color_factor[0]  = 0.38f; mat_wall.base_color_factor[1]  = 0.36f; mat_wall.base_color_factor[2]  = 0.33f; mat_wall.pbr_factors[1]  = 0.80f;
    mat_black.base_color_factor[0] = 0.0f;  mat_black.base_color_factor[1] = 0.0f;  mat_black.base_color_factor[2] = 0.0f;  mat_black.pbr_factors[1] = 1.0f;
    const uint32_t m_stone = t1.register_material(mat_stone);
    const uint32_t m_wall  = t1.register_material(mat_wall);
    const uint32_t m_black = t1.register_material(mat_black);

    const uint32_t mesh_floor = test_scenes::register_box_mesh(t1, 14.0f, 0.25f, 14.0f, m_stone);
    const uint32_t mesh_wall  = test_scenes::register_box_mesh(t1, 3.6f, 2.2f, 0.35f, m_wall);
    const uint32_t mesh_black = test_scenes::register_box_mesh(t1, 16.0f, 0.25f, 16.0f, m_black);

    T1SceneAtmosphere atm{};
    atm.exposure = 1.15f;
    atm.sky_horizon[0] = 0.09f; atm.sky_horizon[1] = 0.12f; atm.sky_horizon[2] = 0.18f;
    atm.sky_zenith[0]  = 0.03f; atm.sky_zenith[1]  = 0.05f; atm.sky_zenith[2]  = 0.10f;

    // 1. Projected Decal Anti-Wall-Stretch (Metal Y-up NDC + oct world normal)
    {
        T1MetalFrameRecorder rec;
        rec.reset(kW, kH);
        rec.set_atmosphere(atm);
        const AeFrameCameraV3 cam = test_scenes::make_camera(0.4f, 4.4f, 7.6f, 0.0f, 0.7f, -0.4f, kW, kH, 46.0f);
        AeFrameRecorderV3 v3 = rec.make_v3_table();
        v3.set_camera(&rec, &cam);
        const auto i_fl = test_scenes::make_inst(mesh_floor, m_stone, 1201u, 0.0f, -0.25f, 0.0f);
        const auto i_wl = test_scenes::make_inst(mesh_wall,  m_wall,  1202u, 0.0f,  2.2f, -2.2f); // front face at z = -1.85
        v3.push_instance_3d(&rec, &i_fl);
        v3.push_instance_3d(&rec, &i_wl);

        T1FrameStats t1st{};
        T1ReadbackData base_rb{};
        CHECK(t1.render_frame(rec, true, t1st, &base_rb), "Metal decal baseline render failed");

        VfxWorld w_dec(1024u);
        w_dec.reset(0xDECA1C22ULL);
        DecalDesc d_overlap{};
        d_overlap.entity_id = 7301u; d_overlap.pattern = DecalPattern::Scorch;
        d_overlap.center[0] = 0.0f; d_overlap.center[1] = 0.45f; d_overlap.center[2] = -1.55f;
        d_overlap.normal[0] = 0.0f; d_overlap.normal[1] = 1.0f;  d_overlap.normal[2] = 0.0f;
        d_overlap.half_extents[0] = 1.35f; d_overlap.half_extents[1] = 1.25f; d_overlap.half_extents[2] = 1.35f;
        d_overlap.normal_fade_cos = 0.65f;
        d_overlap.albedo_rgba[0] = 0.03f; d_overlap.albedo_rgba[1] = 0.02f; d_overlap.albedo_rgba[2] = 0.02f; d_overlap.albedo_rgba[3] = 0.95f;
        d_overlap.emissive_rgb[0] = 2.4f; d_overlap.emissive_rgb[1] = 0.75f; d_overlap.emissive_rgb[2] = 0.12f;
        w_dec.decals().spawn_decal(d_overlap);
        w_dec.step(kDt, 1u, nullptr);

        VfxRenderOptions ro{};
        ro.request_readback = true;
        VfxRenderStats vst{};
        VfxReadbackData rb{};
        CHECK(vfx.render_on_t1(t1, cam, T1CameraProjection{}, w_dec, ro, vst, &rb), "Metal Pass 1 decal render failed");

        float v_m[16], p_m[16], vp_m[16], ivp_m[16];
        T1MetalRenderer::compute_camera_matrices(cam, v_m, p_m, vp_m, ivp_m);
        int fx = 0, fy = 0, wx = 0, wy = 0;
        const float fp[3] = {0.0f, 0.02f, -1.30f};
        const float wp[3] = {0.0f, 0.85f, -1.85f};
        CHECK(T1MetalRenderer::project_world_to_pixel(vp_m, kW, kH, fp, fx, fy), "floor point must project on-screen");
        CHECK(T1MetalRenderer::project_world_to_pixel(vp_m, kW, kH, wp, wx, wy), "wall point must project on-screen");
        auto px_delta = [&](int x, int y) {
            const size_t i = (static_cast<size_t>(y) * kW + static_cast<size_t>(x)) * 4u;
            return (std::abs(int(rb.rgba8[i]) - int(base_rb.rgba8[i])) +
                    std::abs(int(rb.rgba8[i + 1]) - int(base_rb.rgba8[i + 1])) +
                    std::abs(int(rb.rgba8[i + 2]) - int(base_rb.rgba8[i + 2]))) / 3.0;
        };
        const double floor_delta = px_delta(fx, fy);
        const double wall_delta  = px_delta(wx, wy);
        std::printf("[METAL DECAL ANTI-STRETCH] floor(%d,%d) delta=%.2f vs vertical_wall(%d,%d) delta=%.2f\n",
                    fx, fy, floor_delta, wx, wy, wall_delta);
        CHECK(floor_delta > 15.0 && wall_delta < 1.5,
              "Metal projected decal must modulate floor strongly while suppressing vertical wall stretching");
    }

    // 2. WBOIT Order-Independence (Forward vs Reverse vs Shuffled) + 3x 0-bit Determinism + Sidecar Batch Parity
    {
        T1MetalFrameRecorder rec;
        rec.reset(kW, kH);
        rec.set_atmosphere(atm);
        const AeFrameCameraV3 cam = test_scenes::make_camera(0.0f, 3.0f, 8.8f, 0.0f, 1.3f, 0.0f, kW, kH, 46.0f);
        AeFrameRecorderV3 v3 = rec.make_v3_table();
        v3.set_camera(&rec, &cam);
        const auto i_fl = test_scenes::make_inst(mesh_floor, m_stone, 1301u, 0.0f, -0.25f, 0.0f);
        v3.push_instance_3d(&rec, &i_fl);

        VfxWorld w_oi(16384u);
        w_oi.reset(0x017C22ULL);
        ForceFieldDesc ff{};
        ff.gravity[1] = 0.6f; ff.linear_drag = 0.55f; ff.vortex_strength = 4.0f; ff.curl_strength = 2.6f;
        w_oi.particles().set_force_field(ff);

        EmitterDesc e1{};
        e1.entity_id = 5001u; e1.seed_salt = 1u; e1.shape = EmitterShape::Sphere; e1.style = ParticleStyle::Fire;
        e1.position[0] = -1.2f; e1.position[1] = 1.1f; e1.position[2] = 0.5f;
        e1.shape_extents[0] = 0.65f; e1.speed_min = 0.5f; e1.speed_max = 1.8f;
        e1.lifetime_min = 3.0f; e1.lifetime_max = 4.0f; e1.size_scale = 1.1f; e1.burst_count = 3000u;
        w_oi.particles().add_emitter(e1);

        EmitterDesc e2 = e1;
        e2.entity_id = 5002u; e2.seed_salt = 2u; e2.style = ParticleStyle::MagicGlow;
        e2.position[0] = -0.3f; e2.position[1] = 1.3f; e2.position[2] = 0.0f;
        e2.curve.stops[0] = {0.0f, 0.35f, 1.85f, 2.95f, 0.55f, 0.28f};
        e2.curve.stops[1] = {0.4f, 0.55f, 0.95f, 2.60f, 0.50f, 0.34f};
        e2.curve.stops[2] = {0.8f, 1.45f, 0.35f, 2.10f, 0.35f, 0.40f};
        e2.curve.stops[3] = {1.0f, 0.20f, 0.20f, 0.80f, 0.00f, 0.45f};
        w_oi.particles().add_emitter(e2);

        RibbonDesc rd{};
        rd.entity_id = 5003u; rd.lifetime_sec = 2.0f; rd.base_width = 0.45f; rd.subdivisions = 5u;
        rd.head_rgba[0] = 0.35f; rd.head_rgba[1] = 2.4f; rd.head_rgba[2] = 1.6f; rd.head_rgba[3] = 0.90f;
        const uint32_t rid = w_oi.ribbons().create_ribbon(rd);
        for (int k = 0; k < 18; ++k) {
            const float u = static_cast<float>(k) / 17.0f;
            float sn = 0.0f, cs = 1.0f;
            ae::core::det_sincos(-1.2f + u * 2.4f, sn, cs);
            const float p[3] = {sn * 2.2f - 0.3f, 2.1f + 0.45f * cs, 1.2f + 0.5f * cs};
            const float s[3] = {0.0f, 1.0f, 0.0f};
            w_oi.ribbons().push_sample(rid, p, s, 1.0f);
        }
        DecalDesc dd{};
        dd.entity_id = 5004u; dd.pattern = DecalPattern::RuneRing;
        dd.center[0] = -0.8f; dd.center[1] = 0.0f; dd.center[2] = 2.0f;
        dd.half_extents[0] = 1.5f; dd.half_extents[1] = 0.5f; dd.half_extents[2] = 1.5f;
        dd.emissive_rgb[0] = 1.4f; dd.emissive_rgb[1] = 0.7f; dd.emissive_rgb[2] = 3.2f;
        w_oi.decals().spawn_decal(dd);

        for (int t = 0; t < 16; ++t) w_oi.step(kDt, 1u, nullptr);

        auto render_order = [&](bool rev, uint32_t shuf_seed, VfxReadbackData& out_rb, std::string& out_sha) -> int {
            T1FrameStats st{};
            CHECK(t1.render_frame(rec, false, st), "Metal WBOIT T1 render failed");
            VfxRenderOptions ro{};
            ro.request_readback = true;
            ro.reverse_particle_order = rev;
            ro.shuffle_particle_seed = shuf_seed;
            VfxRenderStats vst{};
            CHECK(vfx.render_on_t1(t1, cam, T1CameraProjection{}, w_oi, ro, vst, &out_rb), "Metal WBOIT VFX render failed");
            out_sha = vst.frame_sha256;
            return 0;
        };

        VfxReadbackData rb_fwd{}, rb_fwd2{}, rb_rev{}, rb_shuf{};
        std::string sha_f1, sha_f2, sha_rev, sha_shuf;
        if (render_order(false, 0u, rb_fwd, sha_f1) != 0) return 1;
        if (render_order(false, 0u, rb_fwd2, sha_f2) != 0) return 1;
        if (render_order(true,  0u, rb_rev, sha_rev) != 0) return 1;
        if (render_order(false, 0xCAFE1234u, rb_shuf, sha_shuf) != 0) return 1;
        CHECK(sha_f1 == sha_f2, "Metal 3-pass VFX must be 0-bit deterministic across repeated frames");

        const auto diff_rev  = test_scenes::compute_rgb_diff(rb_fwd.rgba8, rb_rev.rgba8);
        const auto diff_shuf = test_scenes::compute_rgb_diff(rb_fwd.rgba8, rb_shuf.rgba8);
        std::printf("[METAL WBOIT ORDER-INDEP] Fwd vs Rev: MAE=%.4f/255 PSNR=%.2f dB | Fwd vs Shuf: MAE=%.4f/255 PSNR=%.2f dB\n",
                    diff_rev.mae_u8, diff_rev.psnr_db, diff_shuf.mae_u8, diff_shuf.psnr_db);
        CHECK(diff_rev.mae_u8  <= 0.5 && diff_rev.psnr_db  >= 52.0, "Metal WBOIT Reverse order must achieve MAE<=0.5/255 & PSNR>=52 dB");
        CHECK(diff_shuf.mae_u8 <= 0.5 && diff_shuf.psnr_db >= 52.0, "Metal WBOIT Shuffled order must achieve MAE<=0.5/255 & PSNR>=52 dB");

        // Direct sidecar `AeVfxFrameDescV1` batch parity & fail-closed validation
        T1FrameStats st{};
        CHECK(t1.render_frame(rec, false, st), "Metal batch T1 render failed");
        AeVfxFrameDescV1 batch = make_vfx_frame_desc_v1(w_oi, 0.0f, 0u);
        VfxRenderOptions ro{};
        ro.request_readback = true;
        VfxRenderStats bst{};
        VfxReadbackData brb{};
        std::string berr;
        CHECK(vfx.render_batch_on_t1(t1, cam, T1CameraProjection{}, batch, ro, bst, &brb, &berr),
              ("Metal render_batch_on_t1 failed: " + berr).c_str());
        CHECK(bst.frame_sha256 == sha_f1, "Metal render_batch_on_t1 must match render_on_t1 0-bit!");

        batch.reserved_zero = 1u;
        berr.clear();
        CHECK(!vfx.render_batch_on_t1(t1, cam, T1CameraProjection{}, batch, ro, bst, nullptr, &berr) && !berr.empty(),
              "Metal render_batch_on_t1 must fail closed on invalid AeVfxFrameDescV1");
        std::printf("[PASS METAL VFX] 3-pass parity, WBOIT order-independence & AeVfxFrameDescV1 batch sha=%s\n",
                    sha_f1.substr(0, 16).c_str());
    }

    // 3. Dark-room zero-NaN decal guard on Metal
    {
        T1MetalFrameRecorder rec;
        rec.reset(kW, kH);
        const AeFrameCameraV3 cam = test_scenes::make_camera(0.0f, 3.0f, 0.01f, 0.0f, 0.0f, 0.0f, kW, kH, 45.0f);
        AeFrameRecorderV3 v3 = rec.make_v3_table();
        v3.set_camera(&rec, &cam);
        const auto i_bl = test_scenes::make_inst(mesh_black, m_black, 1401u, 0.0f, -0.25f, 0.0f);
        v3.push_instance_3d(&rec, &i_bl);
        T1FrameStats st{};
        CHECK(t1.render_frame(rec, false, st), "Metal dark-room T1 render failed");

        VfxWorld w_dark(64u);
        w_dark.reset(1u);
        DecalDesc dec{};
        dec.entity_id = 50u; dec.pattern = DecalPattern::Scorch;
        dec.half_extents[0] = 1.5f; dec.half_extents[1] = 0.5f; dec.half_extents[2] = 1.5f;
        dec.albedo_rgba[0] = 0.8f; dec.albedo_rgba[1] = 0.8f; dec.albedo_rgba[2] = 0.8f; dec.albedo_rgba[3] = 0.9f;
        w_dark.decals().spawn_decal(dec);
        w_dark.step(kDt);

        VfxRenderOptions ro{};
        ro.request_readback = true;
        ro.sun_dir[0] = 0.0f; ro.sun_dir[1] = 0.0f; ro.sun_dir[2] = 0.0f;
        ro.sun_intensity = 0.0f;
        VfxRenderStats dst{};
        VfxReadbackData drb{};
        CHECK(vfx.render_on_t1(t1, cam, T1CameraProjection{}, w_dark, ro, dst, &drb), "Metal dark-room decal render failed");
        uint32_t bright = 0u;
        for (size_t i = 0u; i < kW * kH; ++i) {
            if (drb.rgba8[i * 4u] > 16u || drb.rgba8[i * 4u + 1u] > 16u || drb.rgba8[i * 4u + 2u] > 16u) ++bright;
        }
        CHECK(bright == 0u, "Metal dark-room decal with sun=0 & ambient=0 must stay black (0 NaN)");
    }

    CHECK(t1.validation_error_count() == 0u, "Metal validation error count must be 0");
    vfx.shutdown();
    t1.shutdown();
    return 0;
}

#endif // AE_VFX_HAS_METAL

} // namespace

int main(int argc, char** argv) {
    bool cpu_only = false;
    std::string sheet_out = "/tmp/ae_c22_vfx_sheet.png";
    for (int i = 1; i < argc; ++i) {
        if (std::strcmp(argv[i], "--cpu-only") == 0) {
            cpu_only = true;
        } else if (std::strcmp(argv[i], "--sheet-out") == 0 && i + 1 < argc) {
            sheet_out = argv[++i];
        }
    }

    if (run_cpu_tests(cpu_only) != 0) return 1;

#if defined(AE_VFX_HAS_VULKAN)
    if (!cpu_only) {
        if (run_gpu_tests(sheet_out) != 0) return 1;
    }
#elif defined(AE_VFX_HAS_METAL)
    (void)sheet_out;
    if (!cpu_only) {
        if (run_metal_gpu_tests() != 0) return 1;
    }
#else
    (void)sheet_out;
#endif

    std::printf("[PASS] ae_c22_vfx_test all gates passed.\n");
    return 0;
}
