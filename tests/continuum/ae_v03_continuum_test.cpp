// tests/continuum/ae_v03_continuum_test.cpp
// Exit-gate verification suite for selective module `ae_continuum`:
//   1. Morton 8x8x8 sparse brick substrate: 64-bit Z-order, ActiveBrickCap, 6/26-neighbors, Hibernation/Wake
//   2. `ae::continuum::matter`: Anisotropic cleavage, zero-kerf split, in-place kerf split, double cleave,
//      finite-thickness blade sweep box, crease normals, volume/COM/inertia, nm==0 && open==0 on ALL fragments
//   3. `ae::continuum::field`: Closed-box mass/energy/KCL conservation + 5-stage scriptless emergent chain
//      + dormant brick hibernation & neighbor-stimulus wake
//   4. Zero heap allocations during runtime steps (`ElementalField::step` 1T/8T & `MatterVolume` cleave+DC 1T/8T)
//   5. `1T == 8T` 0-bit hash parity across all kernels + `reify continuum` CLI JSON end-to-end verification

#include "ae/continuum/continuum.hpp"
#include "ae/core/thread_pool.hpp"

#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <new>
#include <sstream>
#include <string>
#include <vector>

#if defined(__SANITIZE_ADDRESS__)
#define AE_TEST_ASAN_ENABLED 1
#elif defined(__has_feature)
#if __has_feature(address_sanitizer)
#define AE_TEST_ASAN_ENABLED 1
#endif
#endif

#if !defined(AE_TEST_ASAN_ENABLED)
// Strict heap allocation counter (active in Release Clang/GCC builds; skipped under ASan runtime)
namespace {
std::atomic<bool>     g_track_allocs{false};
std::atomic<uint64_t> g_alloc_count{0u};

void* alloc_aligned(std::size_t sz, std::size_t align) {
    if (sz == 0u) sz = 1u;
    if (align < sizeof(void*)) align = sizeof(void*);
    void* ptr = nullptr;
    if (posix_memalign(&ptr, align, sz) != 0) {
        return nullptr;
    }
    return ptr;
}
} // namespace

void* operator new(std::size_t sz) {
    if (g_track_allocs.load(std::memory_order_relaxed)) {
        g_alloc_count.fetch_add(1u, std::memory_order_relaxed);
    }
    void* p = std::malloc(sz == 0u ? 1u : sz);
    if (!p) throw std::bad_alloc();
    return p;
}
void* operator new[](std::size_t sz) { return ::operator new(sz); }
void* operator new(std::size_t sz, std::align_val_t al) {
    if (g_track_allocs.load(std::memory_order_relaxed)) {
        g_alloc_count.fetch_add(1u, std::memory_order_relaxed);
    }
    void* p = alloc_aligned(sz, static_cast<std::size_t>(al));
    if (!p) throw std::bad_alloc();
    return p;
}
void* operator new[](std::size_t sz, std::align_val_t al) { return ::operator new(sz, al); }
void operator delete(void* p) noexcept { std::free(p); }
void operator delete[](void* p) noexcept { std::free(p); }
void operator delete(void* p, std::size_t) noexcept { std::free(p); }
void operator delete[](void* p, std::size_t) noexcept { std::free(p); }
void operator delete(void* p, std::align_val_t) noexcept { std::free(p); }
void operator delete[](void* p, std::align_val_t) noexcept { std::free(p); }
void operator delete(void* p, std::size_t, std::align_val_t) noexcept { std::free(p); }
void operator delete[](void* p, std::size_t, std::align_val_t) noexcept { std::free(p); }
#endif

namespace {

using namespace ae::continuum;
using namespace ae::continuum::matter;
using namespace ae::continuum::field;
using Clock = std::chrono::steady_clock;

int g_failures = 0;

#define CHECK(cond, msg)                                                                        \
    do {                                                                                        \
        if (!(cond)) {                                                                          \
            std::fprintf(stderr, "[FAIL] %s:%d: %s\n", __FILE__, __LINE__, (msg));              \
            ++g_failures;                                                                       \
        }                                                                                       \
    } while (0)

std::string hex64(u64 v) {
    char buf[24];
    std::snprintf(buf, sizeof(buf), "0x%016llx", static_cast<unsigned long long>(v));
    return std::string(buf);
}

// =============================================================================
// Test 1: Morton 64-bit Z-order, ActiveBrickCap, 6/26-neighbors & Hibernation
// =============================================================================
void testBrickGridSubstrate() {
    std::printf("[Test 1] Morton 8x8x8 sparse brick substrate & hibernation...\n");

    // 1a. 64-bit signed Morton round-trip across negative, zero, and large coordinates
    const BrickCoord samples[] = {
        {0, 0, 0}, {1, 0, 0}, {0, 1, 0}, {0, 0, 1},
        {-1, -1, -1}, {-1234, 5678, -99999}, {kBrickCoordMax, kBrickCoordMin, 42}
    };
    for (const auto& s : samples) {
        const u64 code = encode_morton64(s.x, s.y, s.z);
        i32 dx = 0, dy = 0, dz = 0;
        decode_morton64(code, dx, dy, dz);
        CHECK(dx == s.x && dy == s.y && dz == s.z, "Morton64 roundtrip mismatch");
    }

    // 1b. Fixed ActiveBrickCap + Morton-sorted order independent of insertion order
    BrickPoolConfig cfg{};
    cfg.max_active_bricks  = 4u;
    cfg.dormant_idle_ticks = 2u;
    cfg.activity_epsilon   = 1e-4f;

    BrickGrid g;
    g.init(cfg);
    const i32 s0 = g.allocate_brick(2, 0, 0);
    const i32 s1 = g.allocate_brick(0, 0, 0);
    const i32 s2 = g.allocate_brick(1, 0, 0);
    const i32 s3 = g.allocate_brick(1, 1, 0);
    const i32 s_over = g.allocate_brick(9, 9, 9);
    CHECK(s0 >= 0 && s1 >= 0 && s2 >= 0 && s3 >= 0, "Allocations within ActiveBrickCap must succeed");
    CHECK(s_over == -1, "Allocation beyond ActiveBrickCap must fail cleanly without growing");
    CHECK(g.count() == 4u, "Brick count must equal ActiveBrickCap");

    // Verify strict ascending 64-bit Morton order
    for (u32 oi = 1u; oi < g.count(); ++oi) {
        CHECK(g.ordered_morton(oi - 1u) < g.ordered_morton(oi), "Ordered table must be strictly ascending Morton");
    }

    // Verify 6-face & 26-neighbor bidirectional links
    CHECK(g.meta(static_cast<u32>(s1)).nbr6[1] == s2, "(0,0,0) +X neighbor must be (1,0,0)");
    CHECK(g.meta(static_cast<u32>(s2)).nbr6[0] == s1, "(1,0,0) -X neighbor must be (0,0,0)");
    CHECK(g.meta(static_cast<u32>(s2)).nbr6[1] == s0, "(1,0,0) +X neighbor must be (2,0,0)");
    CHECK(g.meta(static_cast<u32>(s2)).nbr6[3] == s3, "(1,0,0) +Y neighbor must be (1,1,0)");
    CHECK(g.meta(static_cast<u32>(s1)).nbr26[nbr26_index(1, 1, 0)] == s3, "(0,0,0) (+1,+1,0) 26-nbr must be (1,1,0)");

    // 1c. Hibernation & neighbor-stimulus wake
    f32 deltas[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    u8  bmask[4]  = {0u, 0u, 0u, 0u};
    u32 newly_dormant[4] = {0u, 0u, 0u, 0u};
    u32 newly_cnt = 0u;

    g.reconcile_hibernation(deltas, bmask, false, newly_dormant, newly_cnt);
    CHECK(g.dormant_count() == 0u && newly_cnt == 0u, "Should not hibernate after only 1 idle tick");
    g.reconcile_hibernation(deltas, bmask, false, newly_dormant, newly_cnt);
    CHECK(g.dormant_count() == 4u && g.active_count() == 0u && newly_cnt == 4u,
          "All 4 quiescent bricks should hibernate after dormant_idle_ticks");

    // Wake brick (0,0,0) manually, then stimulate its +X boundary -> must wake (1,0,0)
    g.wake_brick(s1, false, false);
    CHECK(g.active_count() == 1u && g.dormant_count() == 3u, "Only (0,0,0) should wake initially");
    deltas[s1] = 0.05f;
    bmask[s1]  = (1u << 1u); // +X face stimulus
    g.reconcile_hibernation(deltas, bmask, false, newly_dormant, newly_cnt);
    CHECK(g.meta(static_cast<u32>(s2)).state == static_cast<u32>(BrickState::Active),
          "Neighbor stimulus on +X must wake dormant (1,0,0)");
    CHECK(g.meta(static_cast<u32>(s0)).state == static_cast<u32>(BrickState::Dormant),
          "Non-adjacent (2,0,0) must remain dormant");
}

// =============================================================================
// Test 2: Surgical Watertight Cleavage, Dirty-Brick DC, Crease Normals & Inertia
// =============================================================================
struct MatterBenchSummary {
    u64 seal_hash = 0ULL;
    double cleave_ms = 0.0;
    double remesh_ms_1t = 0.0;
    double remesh_ms_8t = 0.0;
};

MatterBenchSummary testMatterSurgicalCleave() {
    std::printf("[Test 2] Matter surgical cleavage, watertight DC (nm==0, open==0), 1T==8T...\n");
    MatterBenchSummary sum{};

    constexpr u32 kGridRes = 64u;
    MatterVolumeConfig cfg{};
    cfg.max_active_bricks = 600u;
    cfg.cell_size_m       = 2.0f / static_cast<f32>(kGridRes - 1u);
    cfg.origin_local      = {-1.0f, -1.0f, -1.0f};
    cfg.density_kg_m3     = 700.0f;

    // 2a. Anisotropic vs isotropic Rankine-Griffith cleavage normal
    StressFractureInput sfi_aniso{};
    sfi_aniso.impact_point          = {0.0f, 0.05f, 0.0f};
    sfi_aniso.principal_tensile_dir = {0.72f, 0.69f, 0.0f};
    sfi_aniso.fiber_axis            = {0.0f, 1.0f, 0.0f};
    sfi_aniso.grain_anisotropy      = 0.85f;
    StressFractureInput sfi_iso = sfi_aniso;
    sfi_iso.grain_anisotropy    = 0.0f;

    const Vec3 n_aniso = solve_anisotropic_cleavage_normal(sfi_aniso);
    const Vec3 n_iso   = solve_anisotropic_cleavage_normal(sfi_iso);
    // Anisotropic vertical fiber resists cutting across Y, so n_aniso leans closer to X (smaller |n.y|)
    CHECK(std::abs(n_aniso.y) < std::abs(n_iso.y),
          "Anisotropic vertical fiber must deflect cleavage plane closer to grain direction");

    // 2b. Initial unbroken chamfered pillar
    MatterVolume base;
    base.init(cfg);
    const u32 active_bricks = base.populate_chamfered_pillar({0.35f, 0.85f, 0.35f}, 0.04f, 3u);
    CHECK(active_bricks > 0u && active_bricks < 512u, "Sparse pillar must allocate fewer bricks than dense 8^3");
    base.extract_dirty_bricks(1u);
    const FragmentAssembly before = base.assemble_fragments();
    CHECK(before.fragments.size() == 1u, "Unbroken pillar must have exactly 1 connected component");
    CHECK(before.all_watertight(), "Unbroken pillar must be strictly watertight (nm==0, open==0)");
    const f64 expected_vol = 0.70 * 1.70 * 0.70; // ~0.833 m^3 minus small bevel
    CHECK(before.fragments[0].mass_props.volume_m3 > 0.72 && before.fragments[0].mass_props.volume_m3 < expected_vol + 0.05,
          "Unbroken pillar volume must match analytical bounds");
    CHECK(before.fragments[0].mass_props.inertia_tensor[0] > 0.0 &&
          before.fragments[0].mass_props.inertia_tensor[1] > 0.0 &&
          before.fragments[0].mass_props.inertia_tensor[2] > 0.0,
          "Inertia tensor diagonal must be strictly positive");

    // 2c. Zero-kerf algebraic half-space split (+1 and -1) — volume conservation & dirty-brick ratio
    CleavePlane plane{};
    plane.point            = {0.0f, 0.05f, 0.0f};
    plane.normal           = n_aniso;
    plane.fiber_axis       = {0.0f, 1.0f, 0.0f};
    plane.grain_anisotropy = 0.65f;
    plane.roughness_amp    = 0.030f;
    plane.kerf_half_width  = 1.15f * cfg.cell_size_m;
    plane.seed             = 20261229u;
    plane.cut_material_id  = 7u;
    plane.cut_channel      = 3u;

    MatterVolume volA, volB;
    volA.init(cfg);
    volB.init(cfg);
    CHECK(volA.copy_from(base) && volB.copy_from(base), "copy_from must succeed within capacity");

    const CleaveStats stA = volA.apply_halfspace_cleave(plane, +1.0f);
    const u32 extA = volA.extract_dirty_bricks(1u);
    const FragmentAssembly asmA = volA.assemble_fragments();

    const CleaveStats stB = volB.apply_halfspace_cleave(plane, -1.0f);
    const u32 extB = volB.extract_dirty_bricks(1u);
    const FragmentAssembly asmB = volB.assemble_fragments();

    CHECK(stA.dirty_bricks > 0u && stA.dirty_bricks < active_bricks &&
          stB.dirty_bricks > 0u && stB.dirty_bricks < active_bricks,
          "Half-space cleaves A and B must touch only dirty bricks");
    CHECK(extA < active_bricks && extB < active_bricks,
          "Dirty-brick DC must re-extract strictly fewer bricks than full volume");
    CHECK(asmA.all_watertight() && asmB.all_watertight(),
          "Both half-space fragments A and B must be watertight (nm==0, open==0)");
    CHECK(asmA.total_exposed_verts > 50u && asmB.total_exposed_verts > 50u,
          "Newly exposed internal fracture vertices must be recorded");

    // Verify exposed cut vertices record 3D object-local coords, cut_exposed==1, mat_id==7, cut_channel==3
    bool saw_valid_exposed_v = false;
    bool saw_crease_split = false;
    for (const auto& v : asmA.fragments[0].verts) {
        if (v.cut_exposed == 1u) {
            CHECK(v.mat_id == 7u && v.cut_channel == 3u, "Exposed vertex must record cut material & channel");
            CHECK(v.orig_sdf < 0.0f, "Exposed interior vertex must have negative orig_sdf");
            saw_valid_exposed_v = true;
        }
    }
    for (const auto& t : asmA.fragments[0].tris) {
        if (t.cut_exposed == 1u) {
            // Check corner normal stays well aligned with cut face normal (crease preserved!)
            const f32 d0 = ae::core::dot(t.corner_normal[0], t.face_normal);
            if (d0 > 0.7f) saw_crease_split = true;
        }
    }
    CHECK(saw_valid_exposed_v, "Must observe valid exposed interior vertex metadata");
    CHECK(saw_crease_split, "Crease-preserved corner normals must align with cut face normals");

    const f64 vol_sum = asmA.fragments[0].mass_props.volume_m3 + asmB.fragments[0].mass_props.volume_m3;
    const f64 vol_err = std::abs(vol_sum - before.fragments[0].mass_props.volume_m3) /
                        before.fragments[0].mass_props.volume_m3;
    CHECK(vol_err < 0.03, "Zero-kerf split volume sum must match original volume within 3% voxel error");

    // 2d. In-place kerf plane cleave: 1T vs 8T 0-bit hash match + >= 2 watertight separated fragments
    MatterVolume vol_kerf_1t, vol_kerf_8t;
    vol_kerf_1t.init(cfg);
    vol_kerf_8t.init(cfg);
    vol_kerf_1t.copy_from(base);
    vol_kerf_8t.copy_from(base);

    // Warm up shared 8T pool before timing/zero-alloc checks
    ae::core::shared_deterministic_pool(8u).ensure_workers(8u);

    const auto tc0 = Clock::now();
    const CleaveStats st_k1 = vol_kerf_1t.apply_kerf_plane_cleave(plane);
    const auto tc1 = Clock::now();
    const u32 ext_k1 = vol_kerf_1t.extract_dirty_bricks(1u);
    const auto tc2 = Clock::now();
    const FragmentAssembly asm_k1 = vol_kerf_1t.assemble_fragments();

    vol_kerf_8t.apply_kerf_plane_cleave(plane);
    const auto tc3 = Clock::now();
    const u32 ext_k8 = vol_kerf_8t.extract_dirty_bricks(8u);
    const auto tc4 = Clock::now();
    const FragmentAssembly asm_k8 = vol_kerf_8t.assemble_fragments();

    sum.cleave_ms    = std::chrono::duration<double, std::milli>(tc1 - tc0).count();
    sum.remesh_ms_1t = std::chrono::duration<double, std::milli>(tc2 - tc1).count();
    sum.remesh_ms_8t = std::chrono::duration<double, std::milli>(tc4 - tc3).count();

    CHECK(st_k1.dirty_bricks < active_bricks && ext_k1 == ext_k8 && ext_k1 < active_bricks,
          "In-place kerf cleave must only re-extract dirty bricks around the cut plane");
    CHECK(asm_k1.fragments.size() >= 2u, "In-place kerf plane cleave must separate into >= 2 fragments");
    CHECK(asm_k1.all_watertight(), "All separated kerf fragments must satisfy nm==0 && open==0");
    CHECK(asm_k1.assembly_hash == asm_k8.assembly_hash,
          "Matter surgical cleave + DC must be 0-bit identical across 1T == 8T");

    // 2e. Double sequential cleave -> >= 3 watertight pieces, all nm==0 && open==0
    CleavePlane plane2{};
    plane2.point            = {0.0f, -0.25f, 0.0f};
    plane2.normal           = {0.20f, 0.96f, 0.19f};
    plane2.roughness_amp    = 0.025f;
    plane2.kerf_half_width  = 1.15f * cfg.cell_size_m;
    plane2.seed             = 20261231u;
    plane2.cut_material_id  = 8u;
    plane2.cut_channel      = 4u;
    vol_kerf_1t.apply_kerf_plane_cleave(plane2);
    vol_kerf_1t.extract_dirty_bricks(8u);
    const FragmentAssembly asm_dbl = vol_kerf_1t.assemble_fragments();
    CHECK(asm_dbl.fragments.size() >= 3u, "Double cleave must separate into >= 3 fragments");
    CHECK(asm_dbl.all_watertight(), "All double-cleave fragments must satisfy nm==0 && open==0");

    // 2f. Finite-thickness oriented blade sweep box cleave
    MatterVolume vol_blade;
    vol_blade.init(cfg);
    vol_blade.copy_from(base);
    CleaveBladeBox blade{};
    blade.center           = {0.0f, 0.10f, 0.0f};
    blade.axis_u           = {1.0f, 0.0f, 0.0f};
    blade.axis_v           = {0.0f, 1.0f, 0.0f};
    blade.axis_w           = {0.0f, 0.0f, 1.0f};
    blade.half_extents     = {0.75f, 1.25f * cfg.cell_size_m, 0.75f};
    blade.roughness_amp    = 0.015f;
    blade.grain_anisotropy = 0.4f;
    blade.cut_material_id  = 9u;
    blade.cut_channel      = 5u;
    vol_blade.apply_blade_box_cleave(blade);
    vol_blade.extract_dirty_bricks(8u);
    const FragmentAssembly asm_blade = vol_blade.assemble_fragments();
    CHECK(asm_blade.fragments.size() == 2u, "Full-width blade sweep box must separate pillar into 2 fragments");
    CHECK(asm_blade.all_watertight(), "Blade-box cleaved fragments must satisfy nm==0 && open==0");

    DetHasher64 sh;
    sh.mix_u64(before.assembly_hash);
    sh.mix_u64(asmA.assembly_hash);
    sh.mix_u64(asmB.assembly_hash);
    sh.mix_u64(asm_k1.assembly_hash);
    sh.mix_u64(asm_dbl.assembly_hash);
    sh.mix_u64(asm_blade.assembly_hash);
    sum.seal_hash = sh.h;

    std::printf("  [Matter] active=%u dirty_kerf=%u frags(kerf=%zu,dbl=%zu,blade=%zu) "
                "cleave=%.3fms dc_1T=%.3fms dc_8T=%.3fms hash=%s\n",
                active_bricks, st_k1.dirty_bricks,
                asm_k1.fragments.size(), asm_dbl.fragments.size(), asm_blade.fragments.size(),
                sum.cleave_ms, sum.remesh_ms_1t, sum.remesh_ms_8t, hex64(sum.seal_hash).c_str());
    return sum;
}

// =============================================================================
// Test 3: Scriptless 5-Stage Conservation Field, Closed-Box Proofs & Hibernation
// =============================================================================
struct FieldBenchSummary {
    u64 chain_hash  = 0ULL;
    u64 closed_hash = 0ULL;
    double step_ms_1t = 0.0;
    double step_ms_8t = 0.0;
};

void configureElectrothermalChannel(ElementalField& world) {
    world.reset_defaults();
    const u32 n = world.grid().count();
    for (u32 oi = 0u; oi < n; ++oi) {
        const u32 slot = world.grid().ordered_slot(oi);
        const BrickMeta& bm = world.grid().meta(slot);
        FieldBrick& br = world.edit_brick(slot);
        bool has_driver = false;

        for (i32 lz = 0; lz < kBrickDim; ++lz) {
            const i32 gz = bm.bz * kBrickDim + lz;
            for (i32 ly = 0; ly < kBrickDim; ++ly) {
                const i32 gy = bm.by * kBrickDim + ly;
                for (i32 lx = 0; lx < kBrickDim; ++lx) {
                    const i32 gx = bm.bx * kBrickDim + lx;
                    const i32 c  = cell_index(lx, ly, lz);

                    if (bm.by == 0 && ly == 0) {
                        br.mat_id[c] = MAT_IMPERMEABLE_SOLID;
                        br.oxygen[c] = 0.0f;
                        continue;
                    }
                    const i32 rx = gx & 31;
                    const i32 ry = gy & 15;
                    const i32 rz = gz & 15;
                    if ((rz == 5 || rz == 10) && ry >= 1 && ry <= 2 && rx >= 5 && rx <= 14) {
                        br.mat_id[c] = MAT_IMPERMEABLE_SOLID;
                        br.oxygen[c] = 0.0f;
                        continue;
                    }
                    if (rx >= 1 && rx <= 4 && ry >= 1 && ry <= 3 && rz >= 6 && rz <= 9) {
                        br.water_mass[c]      = 1.6f;
                        br.potential_v[c]     = 300.0f;
                        br.temperature_k[c]   = 285.0f;
                        br.mat_id[c]          = MAT_RESISTIVE_CONDUCTOR;
                        br.dirichlet_flags[c] = static_cast<u8>(kDirichletFixedPotential | kDirichletWaterSource);
                        has_driver = true;
                    }
                    if (rx >= 5 && rx <= 7 && ry == 1 && rz >= 6 && rz <= 9) {
                        br.water_mass[c] = (rx == 5) ? 1.5f : 0.0f;
                        if (rx == 6 || rx == 7) {
                            br.dirichlet_flags[c] |= kDirichletProbeRegion;
                        }
                    }
                    if (rx >= 8 && rx <= 11 && ry == 1 && rz >= 7 && rz <= 8) {
                        br.mat_id[c] = MAT_RESISTIVE_CONDUCTOR;
                        if (rx == 11) {
                            br.potential_v[c]     = 0.0f;
                            br.dirichlet_flags[c] = kDirichletFixedPotential;
                            has_driver = true;
                        }
                    }
                    if (rx >= 8 && rx <= 11 && ry >= 2 && ry <= 3 && rz >= 6 && rz <= 9) {
                        br.mat_id[c] = MAT_COMBUSTIBLE_SOLID;
                        br.fuel[c]   = 1.4f;
                        br.oxygen[c] = 1.0f;
                    }
                    if (rx >= 12 && rx <= 14 && ry >= 1 && ry <= 4 && rz >= 6 && rz <= 9) {
                        br.ice_mass[c]      = 1.5f;
                        br.temperature_k[c] = 263.15f;
                    }
                    if (bm.nbr6[3] < 0 && ly == 7) {
                        br.dirichlet_flags[c] |= kDirichletAmbientOxygen;
                    }
                }
            }
        }
        world.grid().meta(slot).forced_active = has_driver ? 1u : 0u;
    }
    world.sync_buffers();
}

FieldBenchSummary testElementalConservationField() {
    std::printf("[Test 3] Scriptless 5-stage elemental field, conservation & 1T==8T...\n");
    FieldBenchSummary sum{};

    // 3a. Closed adiabatic multi-phase box: strict H2O mass, thermal+latent energy & KCL conservation
    ElementalFieldConfig ccfg{};
    ccfg.pool.max_active_bricks = 8u;
    ccfg.ambient_cooling_rate   = 0.0f;
    ccfg.joule_scale            = 0.0f;
    ccfg.open_top_vent          = false;
    ccfg.enable_hibernation     = false;

    ElementalField closed_1t, closed_8t;
    closed_1t.init(ccfg);
    closed_8t.init(ccfg);
    closed_1t.allocate_box_bricks(2, 2, 2, false);
    closed_8t.allocate_box_bricks(2, 2, 2, false);
    closed_1t.seed_closed_conservation_box();
    closed_8t.seed_closed_conservation_box();

    const FieldTelemetry c_init = closed_1t.measure();
    for (u32 t = 0u; t < 40u; ++t) {
        closed_1t.step(0.5f, 1u);
        closed_8t.step(0.5f, 8u);
    }
    const FieldTelemetry c_end = closed_1t.measure();
    const f64 mass_rel = std::abs(c_end.total_h2o_mass - c_init.total_h2o_mass) / c_init.total_h2o_mass;
    const f64 ener_rel = std::abs(c_end.total_conserved_energy - c_init.total_conserved_energy) / c_init.total_conserved_energy;
    const f64 o2_rel   = std::abs(c_end.total_oxygen_mass - c_init.total_oxygen_mass) / c_init.total_oxygen_mass;

    CHECK(mass_rel < 1e-5, "Closed-box H2O mass (water+ice+vapor) must be conserved < 1e-5");
    CHECK(ener_rel < 1e-4, "Closed-box thermal+latent energy must be conserved < 1e-4");
    CHECK(o2_rel < 1e-5,   "Closed-box oxygen mass must be conserved < 1e-5");
    CHECK(c_end.kcl_flux_antisymmetry_error < 1e-4, "KCL face-flux antisymmetry sum must be ~0");
    CHECK(closed_1t.state_hash() == closed_8t.state_hash(),
          "Closed-box conservation field must be 0-bit identical across 1T == 8T");
    sum.closed_hash = closed_1t.state_hash();

    // 3b. Five-stage scriptless emergent physical chain (4x2x2 = 16 bricks, 240 ticks, -3 C ambient)
    ElementalFieldConfig ecfg{};
    ecfg.pool.max_active_bricks = 16u;
    ecfg.enable_hibernation     = true;

    ElementalField chain_1t, chain_8t;
    chain_1t.init(ecfg);
    chain_8t.init(ecfg);
    chain_1t.allocate_box_bricks(4, 2, 2, false);
    chain_8t.allocate_box_bricks(4, 2, 2, false);
    configureElectrothermalChannel(chain_1t);
    configureElectrothermalChannel(chain_8t);

    const FieldTelemetry init_tm = chain_1t.measure();
    f32 peak_temp    = init_tm.peak_temp_k;
    u32 peak_burning = init_tm.burning_cells;
    f32 peak_fuel_v  = init_tm.max_potential_in_fuel_v;
    f32 peak_gap_w   = init_tm.max_water_in_gap;

    const auto t0 = Clock::now();
    for (u32 s = 0u; s < 240u; ++s) {
        chain_1t.step(0.5f, 1u);
        const FieldTelemetry tm = chain_1t.measure();
        if (tm.peak_temp_k > peak_temp) peak_temp = tm.peak_temp_k;
        if (tm.burning_cells > peak_burning) peak_burning = tm.burning_cells;
        if (tm.max_potential_in_fuel_v > peak_fuel_v) peak_fuel_v = tm.max_potential_in_fuel_v;
        if (tm.max_water_in_gap > peak_gap_w) peak_gap_w = tm.max_water_in_gap;
    }
    const auto t1 = Clock::now();
    for (u32 s = 0u; s < 240u; ++s) {
        chain_8t.step(0.5f, 8u);
    }
    const auto t2 = Clock::now();

    sum.step_ms_1t = std::chrono::duration<double, std::milli>(t1 - t0).count() / 240.0;
    sum.step_ms_8t = std::chrono::duration<double, std::milli>(t2 - t1).count() / 240.0;

    const FieldTelemetry end_tm = chain_1t.measure();
    const f64 fuel_consumed = init_tm.total_fuel_mass - end_tm.total_fuel_mass;
    const f64 ice_melted    = init_tm.total_ice_mass  - end_tm.total_ice_mass;

    CHECK(peak_gap_w > 0.15f, "Stage 1 FAIL: water must flow across dry insulating gap");
    CHECK(peak_fuel_v > 100.0f, "Stage 2 FAIL: short-circuit current must raise potential at conductor/fuel");
    CHECK(peak_temp > kDefaultMaterials[MAT_COMBUSTIBLE_SOLID].ignition_temp_k,
          "Stage 3 FAIL: Joule heating must surpass ignition temperature");
    CHECK(peak_burning > 0u && fuel_consumed > 0.5,
          "Stage 4 FAIL: combustible solid must ignite and consume fuel");
    CHECK(ice_melted > 10.0 && end_tm.total_vapor_mass > 1.0,
          "Stage 5 FAIL: adjacent sub-zero ice must melt & produce vapor despite -3 C ambient");
    CHECK(chain_1t.state_hash() == chain_8t.state_hash(),
          "5-stage emergent chain must be 0-bit identical across 1T == 8T");
    sum.chain_hash = chain_1t.state_hash();

    // 3c. Equilibrium Hibernation & Stimulus Wake in ElementalField
    ElementalFieldConfig hcfg{};
    hcfg.pool.max_active_bricks  = 6u;
    hcfg.pool.dormant_idle_ticks = 3u;
    hcfg.pool.activity_epsilon   = 1e-4f;
    hcfg.enable_hibernation      = true;

    ElementalField hib;
    hib.init(hcfg);
    hib.allocate_box_bricks(6, 1, 1, false);
    for (u32 t = 0u; t < 6u; ++t) {
        hib.step(0.5f, 1u);
    }
    CHECK(hib.grid().dormant_count() == 6u && hib.grid().active_count() == 0u,
          "Quiescent uniform field bricks must all hibernate to Dormant");

    // Inject thermal + water stimulus into brick (0,0,0) near its +X border -> must wake neighbor (1,0,0)
    const i32 b0 = hib.grid().find_slot(0, 0, 0);
    const i32 b1 = hib.grid().find_slot(1, 0, 0);
    const i32 b5 = hib.grid().find_slot(5, 0, 0);
    {
        FieldBrick& br0 = hib.edit_brick(static_cast<u32>(b0));
        for (i32 y = 2; y <= 5; ++y) {
            for (i32 z = 2; z <= 5; ++z) {
                const i32 c = cell_index(7, y, z);
                br0.temperature_k[c] = 800.0f;
                br0.water_mass[c]    = 1.2f;
            }
        }
    }
    hib.step(0.5f, 1u);
    CHECK(hib.grid().meta(static_cast<u32>(b1)).state == static_cast<u32>(BrickState::Active),
          "Neighbor brick (1,0,0) must wake when (0,0,0) receives boundary stimulus");
    CHECK(hib.grid().meta(static_cast<u32>(b5)).state == static_cast<u32>(BrickState::Dormant),
          "Far brick (5,0,0) must remain dormant until wave reaches it");
    CHECK(hib.curr_brick(static_cast<u32>(b1)).temperature_k[cell_index(0, 3, 3)] > hcfg.ambient_temp_k + 1.0f,
          "Heat must propagate cleanly into newly woken neighbor brick");

    std::printf("  [Field] chain_hash=%s closed_hash=%s gap_w=%.2f fuel_V=%.1f peak_T=%.1fK "
                "burn=%u fuel_used=%.2f ice_melted=%.2f mass_err=%.2e E_err=%.2e step_1T=%.3fms step_8T=%.3fms\n",
                hex64(sum.chain_hash).c_str(), hex64(sum.closed_hash).c_str(),
                peak_gap_w, peak_fuel_v, peak_temp, peak_burning,
                fuel_consumed, ice_melted, mass_rel, ener_rel, sum.step_ms_1t, sum.step_ms_8t);
    return sum;
}

// =============================================================================
// Test 4: Strict ZERO Heap Allocations During Runtime Step (1T & 8T)
// =============================================================================
void testZeroHeapAllocationsDuringStep() {
    std::printf("[Test 4] Strict 0 heap allocations during runtime steps...\n");
    ae::core::shared_deterministic_pool(8u).ensure_workers(8u);

    // Prepare ElementalField
    ElementalFieldConfig fcfg{};
    fcfg.pool.max_active_bricks = 16u;
    fcfg.enable_hibernation     = true;
    ElementalField field;
    field.init(fcfg);
    field.allocate_box_bricks(4, 2, 2, false);
    configureElectrothermalChannel(field);
    field.step(0.5f, 8u); // warmup

    // Prepare MatterVolume
    MatterVolumeConfig mcfg{};
    mcfg.max_active_bricks = 512u;
    mcfg.cell_size_m       = 2.0f / 47.0f;
    mcfg.origin_local      = {-1.0f, -1.0f, -1.0f};
    MatterVolume matter;
    matter.init(mcfg);
    matter.populate_chamfered_pillar({0.35f, 0.85f, 0.35f}, 0.04f, 3u);
    matter.extract_dirty_bricks(8u); // warmup

    CleavePlane plane{};
    plane.point           = {0.0f, 0.0f, 0.0f};
    plane.normal          = {0.8f, 0.6f, 0.0f};
    plane.roughness_amp   = 0.02f;
    plane.kerf_half_width = 1.15f * mcfg.cell_size_m;

#if !defined(AE_TEST_ASAN_ENABLED)
    g_alloc_count.store(0u, std::memory_order_seq_cst);
    g_track_allocs.store(true, std::memory_order_seq_cst);

    for (u32 i = 0u; i < 10u; ++i) {
        field.step(0.5f, 1u);
        field.step(0.5f, 8u);
    }
    const uint64_t field_allocs = g_alloc_count.load(std::memory_order_seq_cst);

    g_alloc_count.store(0u, std::memory_order_seq_cst);
    matter.apply_kerf_plane_cleave(plane);
    matter.extract_dirty_bricks(1u);
    matter.extract_dirty_bricks(8u);
    const uint64_t matter_allocs = g_alloc_count.load(std::memory_order_seq_cst);

    g_track_allocs.store(false, std::memory_order_seq_cst);

    CHECK(field_allocs == 0u, "ElementalField::step(1T & 8T) MUST perform 0 heap allocations");
    CHECK(matter_allocs == 0u, "MatterVolume cleave + extract_dirty_bricks(1T & 8T) MUST perform 0 heap allocations");
    std::printf("  [ZeroAlloc] field_step_allocs=%llu matter_cleave_dc_allocs=%llu\n",
                static_cast<unsigned long long>(field_allocs),
                static_cast<unsigned long long>(matter_allocs));
#else
    // Under ASan, verify slab capacities remain strictly invariant without calling global operator new hook
    const u32 f_cap_before = field.grid().capacity();
    const u32 m_cap_before = matter.grid().capacity();
    for (u32 i = 0u; i < 10u; ++i) {
        field.step(0.5f, 1u);
        field.step(0.5f, 8u);
    }
    matter.apply_kerf_plane_cleave(plane);
    matter.extract_dirty_bricks(8u);
    CHECK(field.grid().capacity() == f_cap_before && field.grid().count() <= f_cap_before,
          "Field slab capacity must remain fixed under ASan");
    CHECK(matter.grid().capacity() == m_cap_before && matter.grid().count() <= m_cap_before,
          "Matter slab capacity must remain fixed under ASan");
    std::printf("  [ZeroAlloc] ASan build: slab capacities invariant (field=%u, matter=%u)\n",
                f_cap_before, m_cap_before);
#endif
}

// =============================================================================
// Test 5: `reify continuum` CLI End-to-End JSON Verification
// =============================================================================
#if defined(AE_CONTINUUM_TEST_HAS_CLI)
std::string readFileText(const std::filesystem::path& p) {
    std::ifstream ifs(p, std::ios::binary);
    std::ostringstream ss;
    ss << ifs.rdbuf();
    return ss.str();
}

std::string extractJsonStringField(const std::string& json, const std::string& key) {
    const std::string needle = "\"" + key + "\"";
    const size_t pos = json.find(needle);
    if (pos == std::string::npos) return {};
    const size_t colon = json.find(':', pos + needle.size());
    if (colon == std::string::npos) return {};
    const size_t q1 = json.find('"', colon + 1u);
    if (q1 == std::string::npos) return {};
    const size_t q2 = json.find('"', q1 + 1u);
    if (q2 == std::string::npos) return {};
    return json.substr(q1 + 1u, q2 - q1 - 1u);
}

void testContinuumCli(const std::string& reify_bin) {
    std::printf("[Test 5] `reify continuum` CLI end-to-end JSON & 1T==8T parity...\n");
    namespace fs = std::filesystem;
    const fs::path tmp_dir = fs::temp_directory_path() / "ae_v03_continuum_cli_test";
    fs::create_directories(tmp_dir);

    const fs::path out_1t   = tmp_dir / "out_1t.json";
    const fs::path out_8t   = tmp_dir / "out_8t.json";
    const fs::path spec_p   = tmp_dir / "spec.json";
    const fs::path out_spec = tmp_dir / "out_spec.json";

    auto run_cmd = [](const std::string& cmd) -> int {
        return std::system(cmd.c_str());
    };

    const int rc1 = run_cmd("\"" + reify_bin + "\" continuum --cleave-check --field-chain --grid-res 40 --ticks 240 --threads 1 --out \"" + out_1t.string() + "\" > /dev/null");
    const int rc8 = run_cmd("\"" + reify_bin + "\" continuum --cleave-check --field-chain --grid-res 40 --ticks 240 --threads 8 --out \"" + out_8t.string() + "\" > /dev/null");
    CHECK(rc1 == 0 && rc8 == 0, "`reify continuum --cleave-check --field-chain` must exit 0");

    const std::string txt1 = readFileText(out_1t);
    const std::string txt8 = readFileText(out_8t);
    CHECK(txt1.find("\"protocol\": \"reify.continuum/1\"") != std::string::npos, "CLI must emit reify.continuum/1 protocol");
    CHECK(txt1.find("\"watertight\": true") != std::string::npos, "CLI cleave report must prove watertight=true");
    CHECK(txt1.find("\"nm\": 0") != std::string::npos && txt1.find("\"open\": 0") != std::string::npos,
          "CLI cleave report must emit nm=0 and open=0");
    CHECK(txt1.find("\"all_5_stages_emerged\": true") != std::string::npos,
          "CLI field report must confirm all 5 emergent stages");

    const std::string h1 = extractJsonStringField(txt1, "state_hash");
    const std::string h8 = extractJsonStringField(txt8, "state_hash");
    CHECK(!h1.empty() && h1 == h8, "CLI 1T == 8T state_hash must match bit-for-bit");

    // Also test --spec JSON execution (blade mode + field)
    {
        std::ofstream ofs(spec_p, std::ios::binary);
        ofs << "{\n"
            << "  \"threads\": 4,\n"
            << "  \"cleave\": {\n"
            << "    \"mode\": \"blade\",\n"
            << "    \"grid_res\": 40,\n"
            << "    \"plane_point\": [0.0, 0.05, 0.0],\n"
            << "    \"grain_anisotropy\": 0.5\n"
            << "  }\n"
            << "}\n";
    }
    const int rcs = run_cmd("\"" + reify_bin + "\" continuum --spec \"" + spec_p.string() + "\" --out \"" + out_spec.string() + "\" > /dev/null");
    CHECK(rcs == 0, "`reify continuum --spec` must exit 0");
    const std::string txts = readFileText(out_spec);
    CHECK(txts.find("\"watertight\": true") != std::string::npos &&
          txts.find("\"mode\": \"blade\"") != std::string::npos,
          "CLI --spec blade mode must succeed with watertight=true");

    std::printf("  [CLI] 1T==8T state_hash=%s\n", h1.c_str());
    std::error_code ec;
    fs::remove_all(tmp_dir, ec);
}
#endif

// =============================================================================
// Test 6: ElementalField Bounds/CFL/Hibernation Conservation & MatterVolume
//         Cap Exhaustion, Far-Origin Inertia, and Vertex-Pinch Regressions
// =============================================================================
void testContinuumHardeningRegressions() {
    std::printf("[Test 6] ElementalField bounds/CFL/conservation & MatterVolume cap/inertia/pinch regressions...\n");

    // 6a. ElementalField mat_id = 200 out-of-range guard (0 UBSan OOB)
    {
        ElementalFieldConfig cfg{};
        cfg.pool.max_active_bricks = 16u;
        ElementalField ef;
        ef.init(cfg);
        ef.allocate_box_bricks(1, 1, 1, false);
        auto& brk = ef.edit_brick(0u);
        brk.mat_id[0]        = 200u; // Intentionally out of range (>= MAT_COUNT)
        brk.temperature_k[0] = 500.0f;
        brk.water_mass[0]    = 0.5f;
        ef.sync_buffers();
        for (u32 t = 0u; t < 4u; ++t) ef.step(0.1f, 1u);
        const auto tel = ef.measure();
        CHECK(std::isfinite(tel.peak_temp_k) && std::isfinite(tel.total_thermal_energy),
              "ElementalField with mat_id=200 must remain finite with zero UBSan OOB");
    }

    // 6b. ElementalField CFL cell_size_m scaling & explicit cfl_clamped status
    {
        ElementalFieldConfig cfg{};
        cfg.pool.max_active_bricks = 16u;
        cfg.pool.cell_size_m       = 0.01f; // Tiny cell -> huge 1/dx^2 diffusivity
        cfg.enable_hibernation     = false;
        ElementalField ef;
        ef.init(cfg);
        ef.allocate_box_bricks(1, 1, 1, false);
        auto& brk = ef.edit_brick(0u);
        for (u32 i = 0u; i < kBrickCells; ++i) {
            brk.mat_id[i]        = MAT_RESISTIVE_CONDUCTOR;
            brk.temperature_k[i] = (i == 0u) ? 450.0f : 293.15f;
        }
        ef.sync_buffers();
        const bool ok_cfl = ef.step_checked(10.0f, 1u);
        CHECK(!ok_cfl && ef.last_step_cfl_clamped() && ef.total_cfl_clamped_steps() >= 1u,
              "ElementalField must incorporate cell_size_m into CFL and report cfl_clamped when capped");
        const auto tel = ef.measure();
        CHECK(std::isfinite(tel.peak_temp_k) && std::isfinite(tel.total_thermal_energy),
              "CFL-clamped ElementalField step must remain finite");
    }

    // 6c. Closed adiabatic box energy + mass conservation WITH hibernation enabled (wakes dormant neighbors!)
    {
        ElementalFieldConfig cfg{};
        cfg.pool.max_active_bricks = 32u;
        cfg.ambient_temp_k         = 293.15f;
        cfg.ambient_cooling_rate   = 0.0f;
        cfg.open_top_vent          = false;
        cfg.enable_hibernation     = true;
        ElementalField ef;
        ef.init(cfg);
        ef.allocate_box_bricks(2, 1, 1, false);
        // Brick 0 hot, Brick 1 cold and initially dormant
        {
            auto& b0 = ef.edit_brick(0u);
            for (u32 i = 0u; i < kBrickCells; ++i) {
                b0.mat_id[i]        = MAT_IMPERMEABLE_SOLID;
                b0.temperature_k[i] = 350.0f;
                b0.water_mass[i]    = 0.25f;
            }
        }
        ef.sync_buffers();
        ef.grid().meta(1u).state = static_cast<u32>(BrickState::Dormant); // Force neighbor brick 1 dormant
        const auto tel0 = ef.measure();
        for (u32 t = 0u; t < 40u; ++t) ef.step(0.1f, 1u);
        const auto tel1 = ef.measure();
        // Neighbor brick 1 must wake and receive heat without leaking total energy or mass
        const auto& b1 = ef.curr_brick(1u);
        f32 b1_max_t = -1e9f;
        for (u32 i = 0u; i < kBrickCells; ++i) {
            if (b1.temperature_k[i] > b1_max_t) b1_max_t = b1.temperature_k[i];
        }
        CHECK(b1_max_t > 294.0f, "Dormant neighbor brick must wake on boundary flux across brick face");
        const f64 e_rel = std::abs(tel1.total_conserved_energy - tel0.total_conserved_energy) /
                          std::max(1.0, std::abs(tel0.total_conserved_energy));
        const f64 m_rel = std::abs(tel1.total_h2o_mass - tel0.total_h2o_mass) /
                          std::max(1.0, std::abs(tel0.total_h2o_mass));
        CHECK(e_rel < 1e-3 && m_rel < 1e-4,
              "Closed adiabatic box with hibernation must conserve thermal energy and water mass");
    }

    // 6d. MatterVolume brick_cap_exhausted MUST force all_watertight() == false
    {
        MatterVolumeConfig mc{};
        mc.max_active_bricks = 1u; // Too small for a multi-brick sphere
        mc.cell_size_m       = 0.1f;
        mc.origin_local      = {-1.0f, -1.0f, -1.0f};
        MatterVolume mv;
        mv.init(mc);
        mv.populate_sphere({0.0f, 0.0f, 0.0f}, 0.6f, 1u);
        CHECK(mv.brick_cap_exhausted(), "Insufficient brick cap must set brick_cap_exhausted()");
        mv.extract_dirty_bricks(1u);
        const auto assembly = mv.assemble_fragments();
        CHECK(assembly.brick_cap_exhausted && !assembly.all_watertight(),
              "Truncated half-allocated MatterVolume must NEVER report all_watertight()==true");
    }

    // 6e. MatterVolume far-origin (1e5) centroid-shifted inertia must yield strictly positive principal moments
    {
        MatterVolumeConfig mc{};
        mc.max_active_bricks = 256u;
        mc.cell_size_m       = 0.1f;
        mc.origin_local      = {100000.0f, 100000.0f, 100000.0f};
        MatterVolume mv;
        mv.init(mc);
        mv.populate_sphere({100000.8f, 100000.8f, 100000.8f}, 0.35f, 1u);
        mv.extract_dirty_bricks(1u);
        const auto assembly = mv.assemble_fragments();
        CHECK(assembly.all_watertight() && !assembly.fragments.empty(),
              "Far-origin sphere must extract watertight");
        const auto& mp = assembly.fragments[0].mass_props;
        CHECK(mp.volume_m3 > 0.0 &&
              std::isfinite(mp.inertia_tensor[0]) && mp.inertia_tensor[0] > 0.0 &&
              std::isfinite(mp.inertia_tensor[1]) && mp.inertia_tensor[1] > 0.0 &&
              std::isfinite(mp.inertia_tensor[2]) && mp.inertia_tensor[2] > 0.0,
              "Far-origin (1e5) fragment inertia tensor must have strictly positive finite principal moments");
    }

    // 6f. 3D vertex-pinch detection in audit_fragment_topology AND automatic 3D saddle resolution in MatterVolume
    {
        // (i) Direct 2-tetrahedron apex-pinch mesh: every edge has degree 2 (nm==0, open==0),
        //     yet apex vertex 0 has 2 disconnected triangle fans -> must report pinch_vertices == 1!
        MatterFragment pinch_frag{};
        pinch_frag.verts.resize(7u);
        pinch_frag.verts[0].local_pos = {0.0f, 0.0f, 0.0f}; // Shared pinch apex
        pinch_frag.verts[1].local_pos = {1.0f, 0.0f, 0.0f};
        pinch_frag.verts[2].local_pos = {0.0f, 1.0f, 0.0f};
        pinch_frag.verts[3].local_pos = {0.0f, 0.0f, 1.0f};
        pinch_frag.verts[4].local_pos = {-1.0f, 0.0f, 0.0f};
        pinch_frag.verts[5].local_pos = {0.0f, -1.0f, 0.0f};
        pinch_frag.verts[6].local_pos = {0.0f, 0.0f, -1.0f};
        auto add_tri = [&](u32 a, u32 b, u32 c) {
            MatterTriangle t{};
            t.v[0] = a; t.v[1] = b; t.v[2] = c;
            pinch_frag.tris.push_back(t);
        };
        // Tet 1 (verts 0,1,2,3)
        add_tri(0, 1, 2); add_tri(0, 2, 3); add_tri(0, 3, 1); add_tri(1, 3, 2);
        // Tet 2 (verts 0,4,5,6) touching Tet 1 ONLY at vertex 0
        add_tri(0, 4, 5); add_tri(0, 5, 6); add_tri(0, 6, 4); add_tri(4, 6, 5);
        audit_fragment_topology(pinch_frag);
        CHECK(pinch_frag.non_manifold_edges == 0u && pinch_frag.open_boundary_edges == 0u &&
              pinch_frag.pinch_vertices == 1u && !pinch_frag.is_watertight(),
              "audit_fragment_topology must flag 3D vertex pinch (nm==0, open==0, pinch_vertices==1)");

        // (ii) Body-diagonal SDF pinch in MatterVolume must be automatically resolved by resolve_checkerboard_saddles()
        MatterVolumeConfig mc{};
        mc.max_active_bricks = 64u;
        mc.cell_size_m       = 0.1f;
        mc.origin_local      = {0.0f, 0.0f, 0.0f};
        MatterVolume mv;
        mv.init(mc);
        mv.populate_from_sdf({0.2f, 0.2f, 0.2f}, {0.7f, 0.7f, 0.7f}, 1u, [](Vec3 p) -> f32 {
            const i32 ix = static_cast<i32>(p.x * 10.0f + 0.5f);
            const i32 iy = static_cast<i32>(p.y * 10.0f + 0.5f);
            const i32 iz = static_cast<i32>(p.z * 10.0f + 0.5f);
            if ((ix == 4 && iy == 4 && iz == 4) || (ix == 5 && iy == 5 && iz == 5)) {
                return -0.05f;
            }
            return 0.05f;
        });
        mv.extract_dirty_bricks(1u);
        const auto assembly = mv.assemble_fragments();
        CHECK(assembly.total_pinch_vertices == 0u && assembly.all_watertight(),
              "MatterVolume resolve_checkerboard_saddles must eliminate 3D body-diagonal vertex pinches");
    }

    // 6g. field_hash_after_sync_buffers: BrickGrid topology_hash purity & sync_buffers counter reconciliation
    {
        ElementalFieldConfig cfg{};
        cfg.pool.max_active_bricks  = 64u;
        cfg.pool.dormant_idle_ticks = 3u;
        cfg.enable_hibernation      = true;

        ElementalField live;
        live.init(cfg);
        (void)live.allocate_box_bricks(8, 2, 2, false);
        {
            FieldBrick& b0 = live.edit_brick(0u);
            for (i32 c = 0; c < kBrickCells; ++c) {
                b0.temperature_k[c] = 700.0f + static_cast<f32>(c % 64);
                b0.water_mass[c]    = 0.2f;
            }
        }
        live.sync_buffers();
        for (u32 t = 0u; t < 30u; ++t) {
            live.step(1.0f / 60.0f, 1u);
        }
        CHECK(live.grid().active_count() > 0u && live.grid().dormant_count() > 0u,
              "Mid-run field must contain both active and dormant bricks");

        // Manually reconstruct all bricks & BrickMeta into a fresh ElementalField and call sync_buffers()
        ElementalField manual;
        manual.init(live.config());
        const u32 n = live.grid().count();
        for (u32 s = 0u; s < n; ++s) {
            const BrickMeta& m = live.grid().meta(s);
            (void)manual.allocate_brick(m.bx, m.by, m.bz);
        }
        for (u32 s = 0u; s < n; ++s) {
            std::memcpy(&manual.edit_brick(s), &live.curr_brick(s), sizeof(FieldBrick));
        }
        for (u32 s = 0u; s < n; ++s) {
            std::memcpy(&manual.grid().meta(s), &live.grid().meta(s), sizeof(BrickMeta));
        }
        // Even before sync_buffers(), topology_hash() must derive counts from canonical BrickMeta::state
        CHECK(manual.state_hash() == live.state_hash(),
              "ElementalField::state_hash() must depend purely on canonical physical state, never stale counters");

        manual.sync_buffers();
        CHECK(manual.grid().active_count() == live.grid().active_count() &&
              manual.grid().dormant_count() == live.grid().dormant_count(),
              "sync_buffers() must reconcile active_count and dormant_count immediately");
        CHECK(manual.state_hash() == live.state_hash(),
              "Manual restore + sync_buffers() must achieve immediate 0-bit state_hash equality");

        for (u32 t = 0u; t < 60u; ++t) {
            live.step(1.0f / 60.0f, 1u);
            manual.step(1.0f / 60.0f, 1u);
        }
        CHECK(manual.state_hash() == live.state_hash(),
              "Manual restore + sync_buffers() must remain 0-bit equal across 60 subsequent ticks");
    }

    // 6h. field_snapshot_roundtrip_60_ticks: binary save_snapshot/load_snapshot 0-bit parity & fail-closed checks
    {
        ElementalFieldConfig cfg{};
        cfg.pool.max_active_bricks  = 64u;
        cfg.pool.dormant_idle_ticks = 3u;
        cfg.enable_hibernation      = true;

        ElementalField live;
        live.init(cfg);
        (void)live.allocate_box_bricks(8, 2, 2, true); // Enable periodic X seam to verify seam preservation
        {
            FieldBrick& b0 = live.edit_brick(0u);
            for (i32 c = 0; c < kBrickCells; ++c) {
                b0.temperature_k[c] = 680.0f + static_cast<f32>(c % 32);
                b0.water_mass[c]    = 0.35f;
                b0.potential_v[c]   = 120.0f;
            }
        }
        live.sync_buffers();
        for (u32 t = 0u; t < 30u; ++t) {
            live.step(1.0f / 60.0f, 1u);
        }
        CHECK(live.grid().active_count() > 0u && live.grid().dormant_count() > 0u,
              "Snapshot test field must have both active and dormant bricks");

        // BrickGrid standalone snapshot roundtrip + fail-closed corruption checks
        std::vector<u8> grid_snap;
        CHECK(live.grid().save_snapshot(grid_snap) && !grid_snap.empty(),
              "BrickGrid::save_snapshot must succeed");
        BrickGrid grid_restored;
        CHECK(grid_restored.load_snapshot(grid_snap), "BrickGrid::load_snapshot must succeed");
        CHECK(grid_restored.topology_hash() == live.grid().topology_hash() &&
              grid_restored.active_count() == live.grid().active_count() &&
              grid_restored.dormant_count() == live.grid().dormant_count(),
              "BrickGrid snapshot restore must match topology_hash and counts 0-bit");
        {
            const u64 pre_hash = grid_restored.topology_hash();
            std::vector<u8> corrupt = grid_snap;
            corrupt[corrupt.size() / 2u] ^= 0x01u;
            CHECK(!grid_restored.load_snapshot(corrupt), "Corrupt BrickGrid snapshot must fail closed");
            CHECK(grid_restored.topology_hash() == pre_hash, "Failed BrickGrid load must leave state unmodified");
            CHECK(!grid_restored.load_snapshot(grid_snap.data(), grid_snap.size() - 1u),
                  "Truncated BrickGrid snapshot must fail closed");
            std::vector<u8> extra = grid_snap;
            extra.push_back(0xAAu);
            CHECK(!grid_restored.load_snapshot(extra), "Trailing garbage in BrickGrid snapshot must fail closed");
        }

        // ElementalField snapshot roundtrip: immediate 0-bit parity + 60 ticks (1T == 8T)
        std::vector<u8> field_snap;
        CHECK(live.save_snapshot(field_snap) && !field_snap.empty(),
              "ElementalField::save_snapshot must succeed");

        ElementalField restored_1t, restored_8t;
        CHECK(restored_1t.load_snapshot(field_snap) && restored_8t.load_snapshot(field_snap),
              "ElementalField::load_snapshot must succeed");
        CHECK(restored_1t.state_hash() == live.state_hash() &&
              restored_8t.state_hash() == live.state_hash(),
              "ElementalField::load_snapshot must yield immediate 0-bit state_hash equality");
        CHECK(restored_1t.grid().active_count() == live.grid().active_count() &&
              restored_1t.grid().dormant_count() == live.grid().dormant_count(),
              "ElementalField::load_snapshot must restore exact active/dormant counts");

        // Fail-closed snapshot rejection on corrupt / truncated / trailing garbage
        {
            const u64 pre_hash = restored_1t.state_hash();
            std::vector<u8> corrupt = field_snap;
            corrupt[corrupt.size() / 2u] ^= 0x80u;
            CHECK(!restored_1t.load_snapshot(corrupt), "Corrupt ElementalField snapshot must fail closed");
            CHECK(restored_1t.state_hash() == pre_hash, "Failed ElementalField load must leave state unmodified");
            CHECK(!restored_1t.load_snapshot(field_snap.data(), field_snap.size() - 1u),
                  "Truncated ElementalField snapshot must fail closed");
            std::vector<u8> extra = field_snap;
            extra.push_back(0x55u);
            CHECK(!restored_1t.load_snapshot(extra), "Trailing garbage in ElementalField snapshot must fail closed");
        }

        for (u32 t = 1u; t <= 60u; ++t) {
            live.step(1.0f / 60.0f, 1u);
            restored_1t.step(1.0f / 60.0f, 1u);
            restored_8t.step(1.0f / 60.0f, 8u);
            if (t == 1u || t == 10u || t == 30u || t == 60u) {
                CHECK(restored_1t.state_hash() == live.state_hash() &&
                      restored_8t.state_hash() == live.state_hash(),
                      "ElementalField snapshot restore must preserve 0-bit hash parity across 60 ticks (1T & 8T)");
            }
        }
    }

    // 6i. ElementalField with cell_size_m == 0.0f normalizes consistently with BrickGrid (0.125f) before & after save/load
    {
        ElementalFieldConfig zero_cell_cfg{};
        zero_cell_cfg.pool.max_active_bricks = 16u;
        zero_cell_cfg.pool.cell_size_m       = 0.0f;
        zero_cell_cfg.enable_hibernation     = false;

        ElementalField live;
        live.init(zero_cell_cfg);
        CHECK(live.config().pool.cell_size_m == live.grid().config().cell_size_m &&
              live.config().pool.cell_size_m == 0.125f,
              "ElementalField::init must normalize cell_size_m <= 0.0f to 0.125f matching BrickGrid");
        (void)live.allocate_box_bricks(2, 2, 2, false);
        live.seed_closed_conservation_box();

        std::vector<u8> snap;
        CHECK(live.save_snapshot(snap), "save_snapshot with normalized cell_size_m failed");

        ElementalField loaded;
        CHECK(loaded.load_snapshot(snap), "load_snapshot with normalized cell_size_m failed");
        CHECK(loaded.config().pool.cell_size_m == 0.125f &&
              loaded.state_hash() == live.state_hash(),
              "Loaded ElementalField must match normalized cell_size_m and initial state_hash");

        for (u32 t = 0u; t < 10u; ++t) {
            const bool r_live = live.step_checked(0.5f, 1u);
            const bool r_load = loaded.step_checked(0.5f, 1u);
            CHECK(r_live && r_load && live.state_hash() == loaded.state_hash(),
                  "ElementalField step_checked must remain 0-bit identical across save/load when initialized with cell_size_m=0");
        }
    }

    // 6j. BrickGrid::topology_hash() and ElementalField::state_hash() distinguish brick idle_ticks
    {
        ElementalFieldConfig cfg{};
        cfg.pool.max_active_bricks  = 16u;
        cfg.pool.dormant_idle_ticks = 8u;
        cfg.enable_hibernation      = true;

        ElementalField fA, fB;
        fA.init(cfg);
        fB.init(cfg);
        (void)fA.allocate_brick(0, 0, 0);
        (void)fB.allocate_brick(0, 0, 0);
        fA.sync_buffers();
        fB.sync_buffers();

        CHECK(fA.state_hash() == fB.state_hash(), "Identical initial fields must share state_hash");
        fB.grid().meta(0u).idle_ticks = 3u;
        CHECK(fA.grid().topology_hash() != fB.grid().topology_hash(),
              "BrickGrid::topology_hash() must distinguish differing brick idle_ticks");
        CHECK(fA.state_hash() != fB.state_hash(),
              "ElementalField::state_hash() must distinguish differing brick idle_ticks");
    }
}

} // namespace

int main(int argc, char** argv) {
    testBrickGridSubstrate();
    const auto msum = testMatterSurgicalCleave();
    const auto fsum = testElementalConservationField();
    testZeroHeapAllocationsDuringStep();
    testContinuumHardeningRegressions();

#if defined(AE_CONTINUUM_TEST_HAS_CLI)
    if (argc >= 2 && argv[1] && argv[1][0] != '\0') {
        testContinuumCli(argv[1]);
    }
#else
    (void)argc;
    (void)argv;
#endif

    DetHasher64 seal;
    seal.mix_u64(msum.seal_hash);
    seal.mix_u64(fsum.chain_hash);
    seal.mix_u64(fsum.closed_hash);

    std::printf("CONTINUUM_SEAL_HASH=%s MATTER_HASH=%s FIELD_CHAIN_HASH=%s FIELD_CLOSED_HASH=%s\n",
                hex64(seal.h).c_str(),
                hex64(msum.seal_hash).c_str(),
                hex64(fsum.chain_hash).c_str(),
                hex64(fsum.closed_hash).c_str());

    if (g_failures > 0) {
        std::fprintf(stderr, "[ae_v03_continuum_test] FAILED (%d assertion failures)\n", g_failures);
        return 1;
    }
    std::printf("[ae_v03_continuum_test] ALL CHECKS PASSED (0 failures)\n");
    return 0;
}
