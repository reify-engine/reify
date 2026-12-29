#pragma once
// tests/verify/c24_composite_gpu.hpp — Wave 5 C24 Realtime GPU + Audio Composite Runner & 2048x1152 Showcase
// Combines:
//   - ae::geo::op 256^3 Dual Contouring procedural landmark
//   - ae::surf 256B bytecode + Fast BC7 KTX2 GPU textures
//   - Skinned GLB actor (exportPbrGlb -> importGltfFile -> 32-bone GPU DQS driven by ae::motion)
//   - 3,072 crowd instances + 1,024 clustered dynamic lights + Hangul UTF-8 2D HUD (strict SubmissionLedger)
//   - ae::vfx VfxRenderer (particles + Catmull-Rom ribbons + Reversed-Z decals + WBOIT)
//   - Physical acoustics spectrogram/ER24/Schroeder EDC panel in c24_composite_showcase.png

#include "c24_composite_sim.hpp"
#include "ae/geo/bc7_encoder.hpp"
#include "ae/geo/geo_op.hpp"
#include "ae/geo/glb_export.hpp"
#include "ae/geo/gltf_importer.hpp"
#include "ae/geo/ktx2_loader.hpp"
#include "ae/geo/surf_program.hpp"
#include "ae/ui/font_atlas.hpp"
#include "ae/ui/frame_bridge.hpp"
#include "ae/ui/utf8.hpp"
#if defined(AE_VFX_HAS_VULKAN)
#include "ae/gfx/t1_renderer.hpp"
#include "ae/vfx/vfx_renderer.hpp"
#endif

#include <algorithm>
#include <array>
#include <bit>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <string>
#include <vector>

namespace ae::c24 {

struct GpuBenchStats {
    uint32_t width               = 0u;
    uint32_t height              = 0u;
    uint32_t frames              = 0u;
    double   cpu_submit_p50_ms   = 0.0;
    double   cpu_submit_p95_ms   = 0.0;
    double   cpu_submit_p99_ms   = 0.0;
    double   gpu_total_p50_ms    = 0.0;
    double   gpu_total_p95_ms    = 0.0;
    double   gpu_total_p99_ms    = 0.0;
    uint64_t ledger_violations   = 0u;
    uint32_t val_errors          = 0u;
    uint32_t val_warnings        = 0u;
    uint32_t dc256_tris          = 0u;
    uint32_t dc256_meshlets      = 0u;
    double   dc256_compile_ms    = 0.0;
    uint32_t glb_skinned_verts   = 0u;
    uint32_t light_count         = 1024u;
    uint64_t gpu_sim_ticks       = 0u;
    uint64_t gpu_audio_samples   = 0u;
    uint64_t gpu_physics_contacts = 0u;
    uint64_t gpu_acoustic_events = 0u;
    std::string gpu_name;
    std::string showcase_path;
    std::string showcase_sha256;
};

#if defined(AE_VFX_HAS_VULKAN)

inline void writeMat4(float m[16], float tx, float ty, float tz, float yaw, float sx, float sy, float sz) noexcept {
    const float c = ae::core::det_cos(yaw);
    const float s = ae::core::det_sin(yaw);
    std::memset(m, 0, sizeof(float) * 16);
    m[0] =  c * sx; m[2]  = -s * sx;
    m[5] =  sy;
    m[8] =  s * sz; m[10] =  c * sz;
    m[12] = tx; m[13] = ty; m[14] = tz; m[15] = 1.0f;
}

inline void appendUnitBox(std::vector<ae::gfx::ReifyVertex>& v, std::vector<uint32_t>& idx,
                          float hx, float hy, float hz, uint32_t matId) {
    struct F { float nx, ny, nz; float p[4][3]; };
    const F faces[6] = {
        { 0, 1, 0, {{-hx, hy,-hz},{-hx, hy, hz},{ hx, hy, hz},{ hx, hy,-hz}}},
        { 0,-1, 0, {{-hx,-hy, hz},{-hx,-hy,-hz},{ hx,-hy,-hz},{ hx,-hy, hz}}},
        { 1, 0, 0, {{ hx,-hy,-hz},{ hx, hy,-hz},{ hx, hy, hz},{ hx,-hy, hz}}},
        {-1, 0, 0, {{-hx,-hy, hz},{-hx, hy, hz},{-hx, hy,-hz},{-hx,-hy,-hz}}},
        { 0, 0, 1, {{-hx,-hy, hz},{ hx,-hy, hz},{ hx, hy, hz},{-hx, hy, hz}}},
        { 0, 0,-1, {{ hx,-hy,-hz},{-hx,-hy,-hz},{-hx, hy,-hz},{ hx, hy,-hz}}},
    };
    const float uv[4][2] = {{0,0},{0,1},{1,1},{1,0}};
    for (const auto& f : faces) {
        const uint32_t base = static_cast<uint32_t>(v.size());
        for (int k = 0; k < 4; ++k) {
            ae::gfx::ReifyVertex rv{};
            rv.pos[0] = f.p[k][0]; rv.pos[1] = f.p[k][1]; rv.pos[2] = f.p[k][2];
            rv.u = uv[k][0]; rv.v = uv[k][1];
            rv.norm[0] = f.nx; rv.norm[1] = f.ny; rv.norm[2] = f.nz;
            rv.tangent[0] = (f.ny != 0.0f) ? 1.0f : 0.0f;
            rv.tangent[1] = (f.ny != 0.0f) ? 0.0f : 1.0f;
            rv.tangent[2] = 0.0f; rv.tangent[3] = 1.0f;
            rv.material_index = matId; rv.rough_scale = 1.0f; rv.metal_scale = 1.0f; rv.ao = 1.0f;
            v.push_back(rv);
        }
        idx.insert(idx.end(), {base, base + 1u, base + 2u, base, base + 2u, base + 3u});
    }
}

// Build & export a real 32-bone skinned GLB via ae::geo::exportPbrGlb, then re-import via importGltfFile.
inline bool buildAndImportSkinnedGlb(const std::filesystem::path& glbPath,
                                     const ae::motion::RigTopology64& rigTop,
                                     uint32_t matId,
                                     std::vector<ae::gfx::T1SkinBindVertex>& outVerts,
                                     std::vector<uint32_t>& outIndices) {
    ae::geo::RiggedCharacter rc{};
    rc.name = "c24_composite_actor";
    rc.heightM = 1.80f;
    rc.bones.resize(rigTop.count);
    for (uint32_t b = 0u; b < rigTop.count; ++b) {
        rc.bones[b].parent = rigTop.parent[b];
        rc.bones[b].name = "bone_" + std::to_string(b);
        rc.bones[b].bindWorldPos = {rigTop.bindWorldPos[b].x, rigTop.bindWorldPos[b].y, rigTop.bindWorldPos[b].z};
        rc.bones[b].localOffset = {rigTop.bindLocalPos[b].x, rigTop.bindLocalPos[b].y, rigTop.bindLocalPos[b].z};
    }

    // Articulated segments per bone (torso, head, limbs) so 32-bone DQS skinning deforms visibly
    ae::geo::UvMesh uv{};
    auto addBoneBox = [&](uint32_t boneIdx, float cx, float cy, float cz, float hx, float hy, float hz) {
        std::vector<ae::gfx::ReifyVertex> bv;
        std::vector<uint32_t> bi;
        appendUnitBox(bv, bi, hx, hy, hz, matId);
        const uint32_t base = static_cast<uint32_t>(uv.positions.size());
        for (const auto& r : bv) {
            uv.positions.push_back({r.pos[0] + cx, r.pos[1] + cy, r.pos[2] + cz});
            uv.normals.push_back({r.norm[0], r.norm[1], r.norm[2]});
            uv.uvs.push_back({r.u, r.v});
            uv.tangents.push_back({r.tangent[0], r.tangent[1], r.tangent[2], r.tangent[3]});
            uv.posIds.push_back(static_cast<uint32_t>(rc.bodyMesh.positions.size()));
            rc.bodyMesh.positions.push_back({r.pos[0] + cx, r.pos[1] + cy, r.pos[2] + cz});
            rc.bodyMesh.normals.push_back({r.norm[0], r.norm[1], r.norm[2]});
            rc.skin.joints.push_back({static_cast<uint8_t>(boneIdx), 0u, 0u, 0u});
            rc.skin.weights.push_back({255u, 0u, 0u, 0u});
        }
        for (uint32_t k : bi) {
            uv.indices.push_back(base + k);
            rc.bodyMesh.indices.push_back(base + k);
        }
    };
    for (uint32_t b = 1u; b < rigTop.count && b < 24u; ++b) {
        const auto& p = rigTop.bindWorldPos[b];
        const float r = (b == 1u || b == 2u || b == 4u) ? 0.16f : (b == 6u ? 0.12f : 0.075f);
        const float h = (b == 1u || b == 2u || b == 4u) ? 0.18f : 0.14f;
        addBoneBox(b, p.x, p.y, p.z, r, h, r);
    }

    ae::geo::PbrTextureSet pbr{};
    pbr.width = 32; pbr.height = 32;
    pbr.albedo.assign(32u * 32u * 3u, 200u);
    pbr.normal.assign(32u * 32u * 3u, 128u);
    pbr.orm.assign(32u * 32u * 3u, 140u);
    for (size_t i = 2; i < pbr.normal.size(); i += 3) pbr.normal[i] = 255u;
    const auto exp = ae::geo::exportPbrGlb(glbPath.string(), "c24_actor", uv, pbr, &rc);
    if (!exp.ok) return false;

    ae::geo::GltfImportOptions iopt{};
    iopt.decodeImagesAndBuildMips = false;
    const auto imp = ae::geo::importGltfFile(glbPath.string(), iopt);
    if (!imp.ok || imp.meshes.empty() || imp.meshes[0].primitives.empty()) return false;
    const auto& prim = imp.meshes[0].primitives[0];
    outVerts.resize(prim.positions.size());
    for (size_t i = 0u; i < prim.positions.size(); ++i) {
        ae::gfx::T1SkinBindVertex sv{};
        sv.pos_u[0] = prim.positions[i].x; sv.pos_u[1] = prim.positions[i].y; sv.pos_u[2] = prim.positions[i].z;
        sv.pos_u[3] = (i < prim.uv0.size()) ? prim.uv0[i].x : 0.0f;
        sv.norm_v[0] = (i < prim.normals.size()) ? prim.normals[i].x : 0.0f;
        sv.norm_v[1] = (i < prim.normals.size()) ? prim.normals[i].y : 1.0f;
        sv.norm_v[2] = (i < prim.normals.size()) ? prim.normals[i].z : 0.0f;
        sv.norm_v[3] = (i < prim.uv0.size()) ? prim.uv0[i].y : 0.0f;
        sv.tangent[0] = 1.0f; sv.tangent[3] = 1.0f;
        if (i < prim.joints.size()) {
            for (int k = 0; k < 4; ++k) sv.joints[k] = prim.joints[i][k];
        }
        if (i < prim.weights.size()) {
            for (int k = 0; k < 4; ++k) sv.weights[k] = prim.weights[i][k];
        } else {
            sv.weights[0] = 1.0f;
        }
        sv.material_index = matId;
        outVerts[i] = sv;
    }
    outIndices = prim.indices;
    return !outVerts.empty() && !outIndices.empty();
}

// Build acoustics diagnostic RGBA8 panel (2048x1152 from renderAudioSheetRgb8 -> RGBA8)
inline void buildAcousticsPanelRgba8(std::vector<uint8_t>& outRgba,
                                     uint32_t& outW, uint32_t& outH) {
    using namespace ae::acoustics;
    using ae::audio::kBlockFrames;
    using ae::audio::kSampleRate;
    AudioSheetData sd{};

    // 1. 4 Material-Pair Hertzian Contact Impacts (real AcousticEngine DSP @ 48 kHz)
    struct PairSpec {
        const char* label;
        AcousticMaterial matA;
        AcousticMaterial matB;
    };
    const std::array<PairSpec, 4> pairs = {{
        {"STEEL-STEEL",   makeMaterialSteel(0.24f, AcousticShape::Plate), makeMaterialSteel(0.27f, AcousticShape::Rod)},
        {"STONE-STONE",   makeMaterialStone(0.45f, AcousticShape::Block), makeMaterialStone(0.52f, AcousticShape::Block)},
        {"GLASS-CERAMIC", makeMaterialGlass(0.19f, AcousticShape::Shell), makeMaterialCeramic(0.22f, AcousticShape::Shell)},
        {"WOOD-SOIL",     makeMaterialWood(0.52f,  AcousticShape::Rod),   makeMaterialSoil(0.70f,  AcousticShape::Block)},
    }};
    constexpr size_t kImpactSamples = 16384u; // 341.3 ms @ 48 kHz
    constexpr size_t kImpactBlocks  = kImpactSamples / kBlockFrames;
    for (size_t i = 0u; i < 4u; ++i) {
        AcousticEngine eng(0xC24A0010ULL + i);
        eng.setMaterial(0u, pairs[i].matA);
        eng.setMaterial(1u, pairs[i].matB);
        eng.setRoom(makeRoomOutdoor(), true);
        eng.setWetMix(0.0f);
        eng.setDebrisEnergyThreshold(1000.0f);

        AcousticContactEvent ev{};
        ev.event_id       = 100u + i;
        ev.tick           = 1u;
        ev.body_a         = 1u;
        ev.body_b         = 2u;
        ev.mat_a          = 0u;
        ev.mat_b          = 1u;
        ev.kind           = AcousticContactKind::Impact;
        ev.world_pos[0]   = 0.0f; ev.world_pos[1] = 1.6f; ev.world_pos[2] = 4.2f;
        ev.rel_vel_normal = 3.5f;
        ev.eff_mass_kg    = 1.0f;
        ev.eff_radius_m   = 0.05f;
        eng.submitContact(ev);

        std::vector<float> L(kImpactSamples), R(kImpactSamples), mono(kImpactSamples);
        for (size_t b = 0u; b < kImpactBlocks; ++b) {
            eng.renderBlock(L.data() + b * kBlockFrames, R.data() + b * kBlockFrames);
        }
        for (size_t s = 0u; s < kImpactSamples; ++s) mono[s] = 0.5f * (L[s] + R[s]);
        sd.impacts[i].label       = pairs[i].label;
        sd.impacts[i].tc_ms       = computeHertzianContactDurationSec(pairs[i].matA, pairs[i].matB,
                                                                      ev.eff_mass_kg, ev.eff_radius_m,
                                                                      ev.rel_vel_normal) * 1000.0f;
        sd.impacts[i].centroid_hz = computeSpectralCentroidHz(mono.data(), mono.size(), kSampleRate);
        sd.impacts[i].mono        = std::move(mono);
    }

    // 2. Real Continuous Stick-Slip Tangential Velocity Sweep (0.2 -> 4.0 m/s over 1.28 s)
    {
        AcousticEngine sweepEng(0xC245FEE9ULL);
        sweepEng.setMaterial(0u, makeMaterialSteel(0.32f, AcousticShape::Plate));
        sweepEng.setMaterial(1u, makeMaterialStone(0.45f, AcousticShape::Block));
        sweepEng.setRoom(makeRoomOutdoor(), true);
        sweepEng.setWetMix(0.0f);

        constexpr size_t kSweepBlocks  = 480u; // 61,440 samples = 1.28 s
        constexpr size_t kSweepSamples = kSweepBlocks * kBlockFrames;
        std::vector<float> sL(kSweepSamples), sR(kSweepSamples);
        sd.friction_sweep_mono.resize(kSweepSamples);
        for (size_t b = 0u; b < kSweepBlocks; ++b) {
            if ((b % 4u) == 0u) {
                const float u = static_cast<float>(b) / static_cast<float>(kSweepBlocks - 1u);
                AcousticContactEvent ev{};
                ev.event_id        = 7000u + b;
                ev.tick            = b;
                ev.body_a          = 20u;
                ev.body_b          = 21u;
                ev.mat_a           = 0u;
                ev.mat_b           = 1u;
                ev.kind            = AcousticContactKind::ScrapePersist;
                ev.world_pos[0]    = 0.0f; ev.world_pos[1] = 1.6f; ev.world_pos[2] = 4.5f;
                ev.rel_vel_tangent = 0.2f + 3.8f * u;
                ev.eff_mass_kg     = 1.5f;
                sweepEng.submitContact(ev);
            }
            sweepEng.renderBlock(sL.data() + b * kBlockFrames, sR.data() + b * kBlockFrames);
        }
        for (size_t s = 0u; s < kSweepSamples; ++s) {
            sd.friction_sweep_mono[s] = 0.5f * (sL[s] + sR[s]);
        }
    }

    // 3. Real High-Energy Fracture / Debris Cascade (MicroGrainPool, actual spawned grain count)
    {
        AcousticEngine debEng(0xC24DEB21ULL);
        debEng.setMaterial(0u, makeMaterialStone(0.38f, AcousticShape::Block));
        debEng.setMaterial(1u, makeMaterialGlass(0.24f, AcousticShape::Shell));
        debEng.setRoom(makeRoomOutdoor(), true);
        debEng.setWetMix(0.0f);
        debEng.setDebrisEnergyThreshold(3.0f);

        AcousticContactEvent ev{};
        ev.event_id       = 9001u;
        ev.tick           = 1u;
        ev.body_a         = 30u;
        ev.body_b         = 31u;
        ev.mat_a          = 0u;
        ev.mat_b          = 1u;
        ev.kind           = AcousticContactKind::Fracture;
        ev.world_pos[0]   = 0.4f; ev.world_pos[1] = 1.6f; ev.world_pos[2] = 4.2f;
        ev.rel_vel_normal = 6.0f;
        ev.eff_mass_kg    = 2.5f;
        ev.eff_radius_m   = 0.06f;
        debEng.submitContact(ev);

        constexpr size_t kDebBlocks  = 220u; // 28,160 samples (~587 ms)
        constexpr size_t kDebSamples = kDebBlocks * kBlockFrames;
        std::vector<float> dL(kDebSamples), dR(kDebSamples);
        sd.debris_cascade_mono.resize(kDebSamples);
        for (size_t b = 0u; b < kDebBlocks; ++b) {
            debEng.renderBlock(dL.data() + b * kBlockFrames, dR.data() + b * kBlockFrames);
        }
        for (size_t s = 0u; s < kDebSamples; ++s) {
            sd.debris_cascade_mono[s] = 0.5f * (dL[s] + dR[s]);
        }
        sd.debris_grain_count = static_cast<uint32_t>(debEng.stats().debrisGrainsSpawned);
    }

    // 4. Real 24-Tap Image-Source + Eyring-Sabine 8ch FDN Impulse Response -> Measured Schroeder RT60 & EDC
    {
        struct RoomCase {
            const char*         label;
            RoomAcousticsParams params;
            double              irSec;
            bool                isOutdoor;
        };
        const std::array<RoomCase, 4> cases = {{
            {"CLOSET",      makeRoomCloset(),     1.0, false},
            {"MEDIUM HALL", makeRoomMediumHall(), 2.6, false},
            {"CATHEDRAL",   makeRoomCathedral(),  3.6, false},
            {"OUTDOOR",     makeRoomOutdoor(),    1.0, true},
        }};

        RoomAcousticsProcessor proc;
        constexpr size_t kEdcBins = 320u;
        for (size_t r = 0u; r < 4u; ++r) {
            proc.reset(cases[r].params);
            if (r == 0u) {
                sd.small_room_label = "SMALL ROOM (3.2 X 2.4 X 3.0 M)";
                sd.small_room_taps  = proc.earlyTaps();
            } else if (r == 2u) {
                sd.large_room_label = "LARGE CATHEDRAL (20.0 X 14.0 X 30.0 M)";
                sd.large_room_taps  = proc.earlyTaps();
            }

            const size_t nSamp = static_cast<size_t>(cases[r].irSec * static_cast<double>(kSampleRate));
            std::vector<float> irL(nSamp, 0.0f), irR(nSamp, 0.0f);
            proc.renderImpulseResponse(irL.data(), irR.data(), nSamp);

            const double theory = computeEyringSabineRt60(cases[r].params, 1);
            const auto sch = measureSchroederRt60(irL.data(), irR.data(), nSamp, kSampleRate);

            std::vector<float> edc(kEdcBins, -90.0f);
            computeSchroederEdcDb(irL.data(), irR.data(), nSamp, edc.data(), kEdcBins);

            sd.rooms[r].label         = cases[r].label;
            sd.rooms[r].edc_db        = std::move(edc);
            sd.rooms[r].duration_sec  = cases[r].irSec;
            sd.rooms[r].theory_rt60   = theory;
            sd.rooms[r].measured_rt60 = sch.rt60_sec;
            sd.rooms[r].is_outdoor    = cases[r].isOutdoor;
            sd.rooms[r].edc_valid     = sch.valid;
        }
    }

    std::vector<uint8_t> rgb;
    std::string sha;
    renderAudioSheetRgb8(sd, rgb, sha);
    outW = static_cast<uint32_t>(kAudioSheetWidth);
    outH = static_cast<uint32_t>(kAudioSheetHeight);
    outRgba.resize(static_cast<size_t>(outW) * outH * 4u);
    for (size_t i = 0u, n = static_cast<size_t>(outW) * outH; i < n; ++i) {
        outRgba[i * 4u + 0u] = rgb[i * 3u + 0u];
        outRgba[i * 4u + 1u] = rgb[i * 3u + 1u];
        outRgba[i * 4u + 2u] = rgb[i * 3u + 2u];
        outRgba[i * 4u + 3u] = 255u;
    }
}

inline bool runCompositeGpuPass(uint64_t masterSeed,
                                ae::core::DeterministicThreadPool& pool,
                                uint32_t width, uint32_t height, uint32_t numFrames,
                                const std::filesystem::path& workDir,
                                const std::string& showcaseOutPath,
                                GpuBenchStats& outStats,
                                std::vector<uint8_t>* outHeroFrame,
                                std::vector<uint8_t>* outCloseupFrame) {
    using namespace ae::gfx;
    outStats = GpuBenchStats{};
    outStats.width  = width;
    outStats.height = height;
    outStats.frames = numFrames;

    // Independent per-resolution simulation timeline (never mutates the 100k-tick CPU endurance counters!)
    CompositeWorldState sim;
    sim.init(masterSeed ^ (static_cast<uint64_t>(width) << 16) ^ static_cast<uint64_t>(height));
    EnduranceSummary gpuSimStats{};

    T1DeviceConfig dcfg{};
    dcfg.enable_validation = true;
    dcfg.enable_swapchain = false;
    dcfg.frames_in_flight = 2u;
    dcfg.app_name = "ae_c24_composite_endurance";
    T1VulkanDevice vkDev;
    std::string err;
    if (!vkDev.init(dcfg, err)) {
        std::fprintf(stderr, "[C24][GPU] T1VulkanDevice::init failed: %s\n", err.c_str());
        return false;
    }
    outStats.gpu_name = vkDev.caps().device_name;

    T1RendererConfig rcfg{};
    rcfg.width = width; rcfg.height = height;
    rcfg.csm_resolution = 2048u;
    rcfg.max_instances = 8192u;
    rcfg.max_vertices = 524288u;
    rcfg.max_indices = 1572864u;
    rcfg.max_skin_bind_verts = 32768u;
    rcfg.max_bones_total = 1024u;
    rcfg.max_ui_cmds = 4096u;
    rcfg.strict_submission = true;
    T1Renderer t1;
    if (!t1.init(vkDev, rcfg, err)) {
        std::fprintf(stderr, "[C24][GPU] T1Renderer::init failed: %s\n", err.c_str());
        return false;
    }

    ae::vfx::VfxRendererConfig vcfg{};
    vcfg.width = width; vcfg.height = height;
    vcfg.max_particles = 16384u;
    ae::vfx::VfxRenderer vfxRen;
    if (!vfxRen.init(vkDev, vcfg, err)) {
        std::fprintf(stderr, "[C24][GPU] VfxRenderer::init failed: %s\n", err.c_str());
        return false;
    }

    // Build Hangul UTF-8 MSDF FontAtlas
    ae::ui::FontAtlas fontAtlas;
    ae::ui::FontAtlasConfig fcfg{};
    fcfg.atlas_width = 1024u; fcfg.atlas_height = 1024u; fcfg.em_size_px = 28.0f;
    const std::string hudTitle = "복합 내구 시험 | 개체 3072 | 광원 1024 | 물리음향 48kHz";
    const std::string hudSub   = "Reify 0.1.0 C24 | 256^3 DC + Surf/BC7 + DQS + VFX WBOIT";
    std::vector<uint32_t> cps;
    for (uint32_t c = 32u; c < 127u; ++c) cps.push_back(c);
    for (uint32_t cp : ae::ui::utf8_decode_all(hudTitle)) cps.push_back(cp);
    for (uint32_t cp : ae::ui::utf8_decode_all(hudSub))   cps.push_back(cp);
    const std::string fontPath = ae::ui::FontAtlas::default_sdk_font_path();
    (void)fontAtlas.build_from_ttf_file(fontPath, cps, fcfg);
    t1.upload_ui_font_atlas_rgb8(0u, fontAtlas.pixels().data(), fontAtlas.width(), fontAtlas.height(), "c24_hangul_msdf");

    // 1. 256^3 Dual Contouring procedural landmark (ae::geo::op)
    ae::geo::op::OpGraph og;
    auto baseCyl = og.cylinder(1.1f, 0.9f, 0.08f, 0);
    auto cutTor  = og.translate(og.torus(0.95f, 0.24f, 0), {0.0f, 0.25f, 0.0f});
    auto topBox  = og.translate(og.box({0.55f, 0.45f, 0.55f}, 0.05f, 0), {0.0f, 0.85f, 0.0f});
    auto rootOp  = og.chamferUnion(og.smoothSub(baseCyl, cutTor, 0.08f), topBox, 0.06f);
    ae::geo::op::GeoCompileConfig dcc{};
    dcc.gridRes = 256; dcc.numThreads = 8; dcc.buildLods = true;
    const auto dcAsset = ae::geo::op::compileGeoAsset("c24_monolith", og, rootOp, dcc);
    outStats.dc256_compile_ms = dcAsset.stats.totalMs;
    outStats.dc256_tris = static_cast<uint32_t>(dcAsset.lods[0].indices.size() / 3u);
    outStats.dc256_meshlets = static_cast<uint32_t>(dcAsset.lods[0].meshlets.size());

    // 2. Materials: ae::surf 256B bytecode + Fast BC7 KTX2 textures
    const auto surfProg = ae::surf::makeSurfPreset(ae::surf::SurfPreset::PorousBasaltConcrete, 2401u);
    const auto surfPatch = ae::surf::bakeSurfProgramPatchRgba8(surfProg, 256, 256, 8);
    const auto ktxAlb = ae::geo::encodeKtx2Bc7(surfPatch.albedoSrgb.data(), 256u, 256u, true, false, 8);
    const auto ktxNrm = ae::geo::encodeKtx2Bc7(surfPatch.normalLin.data(), 256u, 256u, false, false, 8);
    const auto ktxOrm = ae::geo::encodeKtx2Bc7(surfPatch.ormLin.data(), 256u, 256u, false, false, 8);
    const auto lrA = ae::geo::loadKtx2Memory(ktxAlb.data(), ktxAlb.size(), "a.ktx2");
    const auto lrN = ae::geo::loadKtx2Memory(ktxNrm.data(), ktxNrm.size(), "n.ktx2");
    const auto lrO = ae::geo::loadKtx2Memory(ktxOrm.data(), ktxOrm.size(), "o.ktx2");
    const uint32_t texA = t1.upload_material_texture_bc7(lrA.texture.levels[0].bytes.data(), lrA.texture.levels[0].bytes.size(), 256u, 256u, "c24_alb");
    const uint32_t texN = t1.upload_material_texture_bc7(lrN.texture.levels[0].bytes.data(), lrN.texture.levels[0].bytes.size(), 256u, 256u, "c24_nrm");
    const uint32_t texO = t1.upload_material_texture_bc7(lrO.texture.levels[0].bytes.data(), lrO.texture.levels[0].bytes.size(), 256u, 256u, "c24_orm");

    T1PbrMaterial matFloor{};
    matFloor.base_color_factor[0] = 0.24f; matFloor.base_color_factor[1] = 0.26f; matFloor.base_color_factor[2] = 0.30f;
    matFloor.pbr_factors[0] = 0.08f; matFloor.pbr_factors[1] = 0.72f;
    matFloor.tex_indices[0] = texA; matFloor.tex_indices[1] = texN; matFloor.tex_indices[2] = texO;
    const uint32_t mFloor = t1.register_material(matFloor);

    T1PbrMaterial matSurf{};
    matSurf.base_color_factor[0] = 1.0f; matSurf.base_color_factor[1] = 1.0f; matSurf.base_color_factor[2] = 1.0f;
    matSurf.pbr_factors[0] = 0.15f; matSurf.pbr_factors[1] = 0.45f;
    const uint32_t mSurf = t1.register_material(matSurf);
    t1.set_material_surf_program(mSurf, std::bit_cast<AeSurfProgram256>(surfProg), true);

    T1PbrMaterial matCrowd{};
    matCrowd.base_color_factor[0] = 0.22f; matCrowd.base_color_factor[1] = 0.52f; matCrowd.base_color_factor[2] = 0.78f;
    matCrowd.pbr_factors[0] = 0.55f; matCrowd.pbr_factors[1] = 0.34f;
    const uint32_t mCrowd = t1.register_material(matCrowd);

    T1PbrMaterial matActor{};
    matActor.base_color_factor[0] = 0.86f; matActor.base_color_factor[1] = 0.42f; matActor.base_color_factor[2] = 0.18f;
    matActor.pbr_factors[0] = 0.65f; matActor.pbr_factors[1] = 0.28f;
    const uint32_t mActor = t1.register_material(matActor);

    // 3. Upload meshes: floor/bridge, 256^3 DC landmark (LOD1 for fast realtime draw), crowd unit, skinned GLB actor
    std::vector<ReifyVertex> vFloor, vBridge, vCrowd, vDc;
    std::vector<uint32_t> iFloor, iBridge, iCrowd, iDc;
    appendUnitBox(vFloor,  iFloor,  90.0f, 0.25f, 90.0f, mFloor);
    appendUnitBox(vBridge, iBridge,  8.0f, 0.15f,  2.6f, mSurf);
    appendUnitBox(vCrowd,  iCrowd,   0.32f, 0.68f, 0.32f, mCrowd);
    const auto& dcLod = (dcAsset.lods.size() > 1u) ? dcAsset.lods[1] : dcAsset.lods[0];
    vDc.resize(dcLod.vertices.size());
    for (size_t i = 0u; i < dcLod.vertices.size(); ++i) {
        const auto& s = dcLod.vertices[i];
        ReifyVertex rv{};
        rv.pos[0] = s.position.x; rv.pos[1] = s.position.y; rv.pos[2] = s.position.z;
        rv.norm[0] = s.normal.x; rv.norm[1] = s.normal.y; rv.norm[2] = s.normal.z;
        rv.tangent[0] = 1.0f; rv.tangent[3] = 1.0f;
        rv.material_index = mSurf; rv.rough_scale = s.curvature; rv.metal_scale = s.thickness; rv.ao = s.ao;
        rv.u = s.curvature; rv.v = s.thickness;
        vDc[i] = rv;
    }
    iDc = dcLod.indices;
    const uint32_t meshFloor  = t1.register_static_mesh(vFloor.data(), static_cast<uint32_t>(vFloor.size()), iFloor.data(), static_cast<uint32_t>(iFloor.size()));
    const uint32_t meshBridge = t1.register_static_mesh(vBridge.data(), static_cast<uint32_t>(vBridge.size()), iBridge.data(), static_cast<uint32_t>(iBridge.size()));
    const uint32_t meshCrowd  = t1.register_static_mesh(vCrowd.data(), static_cast<uint32_t>(vCrowd.size()), iCrowd.data(), static_cast<uint32_t>(iCrowd.size()));
    const uint32_t meshDc     = t1.register_static_mesh(vDc.data(), static_cast<uint32_t>(vDc.size()), iDc.data(), static_cast<uint32_t>(iDc.size()));

    std::vector<T1SkinBindVertex> skinV;
    std::vector<uint32_t> skinI;
    if (!buildAndImportSkinnedGlb(workDir / "c24_actor.glb", sim.motion.rig, mActor, skinV, skinI)) {
        std::fprintf(stderr, "[C24][GPU] Skinned GLB export/import failed\n");
        return false;
    }
    outStats.glb_skinned_verts = static_cast<uint32_t>(skinV.size());
    const uint32_t meshActor = t1.register_skinned_mesh(skinV.data(), static_cast<uint32_t>(skinV.size()),
                                                        skinI.data(), static_cast<uint32_t>(skinI.size()), 32u);

    T1FrameRecorder rec;
    rec.set_text_expander([&](const AeFrame2DTextV3& desc, const char* utf8, std::vector<T1UiDrawCmdGpu>& outCmds) {
        ae::ui::AeUiDrawList dl;
        dl.clear(width, height, 1.0f);
        const ae::ui::AeUiRect clip{0.0f, 0.0f, static_cast<float>(width), static_cast<float>(height)};
        dl.push_2d_text_utf8(fontAtlas, desc.elem_id, 10, desc.x, desc.y, desc.font_px, clip,
                             desc.color_rgba8, std::string_view(utf8, desc.text_byte_len));
        for (const auto& c : dl.commands) {
            T1UiDrawCmdGpu gc{};
            gc.kind = c.kind;
            gc.flags = (fontAtlas.format() == ae::ui::AtlasFormat::MSDF_RGB8) ? T1_UI_FLAG_MSDF_RGB8 : T1_UI_FLAG_SDF_R8;
            gc.texture_id = 0u; gc.color_rgba8 = c.color_rgba8;
            gc.rect[0] = c.rect.x; gc.rect[1] = c.rect.y; gc.rect[2] = c.rect.w; gc.rect[3] = c.rect.h;
            gc.clip_rect[0] = c.clip_rect.x; gc.clip_rect[1] = c.clip_rect.y;
            gc.clip_rect[2] = c.clip_rect.w; gc.clip_rect[3] = c.clip_rect.h;
            gc.uv_rect[0] = c.uv_rect.x; gc.uv_rect[1] = c.uv_rect.y;
            gc.uv_rect[2] = c.uv_rect.w; gc.uv_rect[3] = c.uv_rect.h;
            gc.sdf_px_range = c.sdf_px_range;
            gc.extra[0] = static_cast<float>(fontAtlas.width());
            gc.extra[1] = static_cast<float>(fontAtlas.height());
            outCmds.push_back(gc);
        }
    });

    T1SceneAtmosphere atm{};
    atm.sky_horizon[0] = 0.28f; atm.sky_horizon[1] = 0.36f; atm.sky_horizon[2] = 0.48f;
    atm.sky_zenith[0]  = 0.06f; atm.sky_zenith[1]  = 0.11f; atm.sky_zenith[2]  = 0.22f;
    atm.ambient_ground[0] = 0.10f; atm.ambient_ground[1] = 0.10f; atm.ambient_ground[2] = 0.12f;
    atm.ambient_sky[0] = 0.22f; atm.ambient_sky[1] = 0.28f; atm.ambient_sky[2] = 0.38f;
    atm.exposure = 1.15f; atm.sscs_strength = 0.85f; atm.fog_density = 0.004f;

    std::vector<double> cpuMs, gpuMs;
    cpuMs.reserve(numFrames); gpuMs.reserve(numFrames);

    auto recordAndRender = [&](uint32_t f, bool closeup, bool readback, std::vector<uint8_t>* dstRgba) -> bool {
        const auto t0 = std::chrono::steady_clock::now();
        rec.reset(width, height);
        rec.set_atmosphere(atm);
        AeFrameCameraV3 cam{};
        if (closeup) {
            cam.position[0] = sim.actor_x + 4.8f; cam.position[1] = 5.4f; cam.position[2] = 6.8f;
            cam.target[0]   = sim.actor_x;        cam.target[1]   = 3.4f; cam.target[2]   = 0.0f;
            cam.fov_y_deg = 44.0f;
        } else {
            const float a = static_cast<float>(f) * 0.005f;
            cam.position[0] = ae::core::det_sin(a) * 28.0f; cam.position[1] = 17.5f; cam.position[2] = ae::core::det_cos(a) * 28.0f;
            cam.target[0] = 0.0f; cam.target[1] = 2.2f; cam.target[2] = 0.0f;
            cam.fov_y_deg = 48.0f;
        }
        cam.up[1] = 1.0f; cam.z_near = 0.15f; cam.z_far = 300.0f;
        cam.width = width; cam.height = height;
        cam.aspect = static_cast<float>(width) / static_cast<float>(height);
        cam.exposure = 1.15f;
        auto v3 = rec.make_v3_table();
        v3.set_camera(&rec, &cam);

        // Directional sun + 1,023 clustered point lights = 1,024 lights
        AeFrameLightV3 sun{};
        sun.direction[0] = -0.5f; sun.direction[1] = -0.75f; sun.direction[2] = -0.43f;
        sun.color[0] = 1.0f; sun.color[1] = 0.95f; sun.color[2] = 0.88f;
        sun.intensity = 2.6f; sun.light_type = 0u;
        v3.push_light(&rec, &sun);
        for (uint32_t li = 0u; li < 1023u; ++li) {
            const float ang = static_cast<float>(li) * 0.193f + static_cast<float>(f) * 0.01f;
            const float rad = 5.0f + static_cast<float>(li % 64u) * 1.15f;
            AeFrameLightV3 pl{};
            pl.position[0] = ae::core::det_cos(ang) * rad;
            pl.position[1] = 1.4f + static_cast<float>(li % 3u) * 1.4f;
            pl.position[2] = ae::core::det_sin(ang) * rad;
            pl.radius = 0.35f; pl.range = 6.5f;
            pl.color[0] = (li % 3u == 0u) ? 1.0f : 0.25f;
            pl.color[1] = (li % 3u == 1u) ? 0.9f : 0.45f;
            pl.color[2] = (li % 3u == 2u) ? 1.0f : 0.30f;
            pl.intensity = 1.8f; pl.light_type = 1u;
            v3.push_light(&rec, &pl);
        }

        // Static terrain, upper bridge, 4 x 256^3 DC procedural landmarks
        auto pushStatic = [&](uint32_t mid, uint32_t mat, uint32_t id, float x, float y, float z, float yaw, float sc) {
            AeFrameInstance3DV3 inst{};
            inst.instance_id = id; inst.mesh_id = mid; inst.material_id = mat;
            writeMat4(inst.transform, x, y, z, yaw, sc, sc, sc);
            std::memcpy(inst.prev_transform, inst.transform, sizeof(inst.transform));
            inst.skin_pose_offset = T1_INVALID_INDEX;
            v3.push_instance_3d(&rec, &inst);
        };
        pushStatic(meshFloor,  mFloor, 100u,  0.0f, -0.25f, 0.0f, 0.0f, 1.0f);
        pushStatic(meshBridge, mSurf,  101u,  0.0f,  2.85f, 0.0f, 0.0f, 1.0f);
        pushStatic(meshDc,     mSurf,  102u, -9.5f,  1.20f, -6.5f, 0.3f, 1.6f);
        pushStatic(meshDc,     mSurf,  103u,  9.5f,  1.20f, -6.5f, 1.2f, 1.6f);
        pushStatic(meshDc,     mSurf,  104u, -9.5f,  1.20f,  6.5f, 2.1f, 1.6f);
        pushStatic(meshDc,     mSurf,  105u,  9.5f,  1.20f,  6.5f, 3.0f, 1.6f);

        // Skinned GLB actor driven by 32-bone MotionKernel DQS pose
        std::array<T1DualQuat, 32> currDq{}, prevDq{};
        for (uint32_t b = 0u; b < 32u; ++b) {
            const auto& c = sim.motion_world_pose.skinDQ[b];
            const auto& p = sim.prev_motion_world_pose.skinDQ[b];
            currDq[b].real[0]=c.real.x; currDq[b].real[1]=c.real.y; currDq[b].real[2]=c.real.z; currDq[b].real[3]=c.real.w;
            currDq[b].dual[0]=c.dual.x; currDq[b].dual[1]=c.dual.y; currDq[b].dual[2]=c.dual.z; currDq[b].dual[3]=c.dual.w;
            prevDq[b].real[0]=p.real.x; prevDq[b].real[1]=p.real.y; prevDq[b].real[2]=p.real.z; prevDq[b].real[3]=p.real.w;
            prevDq[b].dual[0]=p.dual.x; prevDq[b].dual[1]=p.dual.y; prevDq[b].dual[2]=p.dual.z; prevDq[b].dual[3]=p.dual.w;
        }
        const uint32_t skinOff = rec.push_skin_pose(currDq.data(), prevDq.data(), 32u);
        AeFrameInstance3DV3 actorInst{};
        actorInst.instance_id = 500u; actorInst.mesh_id = meshActor; actorInst.material_id = mActor;
        writeMat4(actorInst.transform, 0.0f, 0.0f, 0.0f, 0.0f, 1.0f, 1.0f, 1.0f);
        std::memcpy(actorInst.prev_transform, actorInst.transform, sizeof(actorInst.transform));
        actorInst.skin_pose_offset = skinOff;
        v3.push_instance_3d(&rec, &actorInst);

        // All 3,072 active crowd entities
        for (uint32_t i = 0u; i < kCrowdEntities; ++i) {
            pushStatic(meshCrowd, mCrowd, 1000u + i, sim.pos_x[i], 0.68f, sim.pos_z[i],
                       static_cast<float>(sim.fsm_state[i]) * 0.78f, 1.0f);
        }

        // Hangul UTF-8 2D HUD banner
        AeFrame2DRectV3 bg{};
        bg.elem_id = 1u; bg.x = 24.0f; bg.y = 20.0f; bg.w = 880.0f; bg.h = 78.0f;
        bg.fill_rgba8 = 0xCC101622u; bg.border_rgba8 = 0xFF3A88FFu; bg.border_px = 2.0f; bg.corner_radius_px = 8.0f;
        v3.push_2d_rect(&rec, &bg);
        AeFrame2DTextV3 tTitle{};
        tTitle.elem_id = 2u; tTitle.x = 40.0f; tTitle.y = 32.0f; tTitle.font_px = 24.0f;
        tTitle.color_rgba8 = 0xFFF4F8FFu; tTitle.text_byte_len = static_cast<uint32_t>(hudTitle.size());
        v3.push_2d_text_utf8(&rec, &tTitle, hudTitle.c_str());
        AeFrame2DTextV3 tSub{};
        tSub.elem_id = 3u; tSub.x = 40.0f; tSub.y = 64.0f; tSub.font_px = 18.0f;
        tSub.color_rgba8 = 0xFF9AC8FFu; tSub.text_byte_len = static_cast<uint32_t>(hudSub.size());
        v3.push_2d_text_utf8(&rec, &tSub, hudSub.c_str());

        T1FrameStats t1St{};
        if (!t1.render_frame(rec, false, false, t1St, nullptr, nullptr)) return false;
        const auto& led = t1.last_submission_ledger();
        if (led.has_drops()) ++outStats.ledger_violations;

        ae::vfx::VfxRenderOptions vopt{};
        vopt.request_readback = readback;
        vopt.time_sec = static_cast<float>(f) * kFixedDt;
        ae::vfx::VfxRenderStats vSt{};
        ae::vfx::VfxReadbackData vRb{};
        if (!vfxRen.render_on_t1(t1, cam, T1CameraProjection{}, sim.vfx, vopt, vSt, readback ? &vRb : nullptr)) return false;
        const double submitMs = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
        if (!readback) {
            cpuMs.push_back(submitMs);
            gpuMs.push_back(t1St.total_gpu_ms + vSt.total_gpu_ms);
        }
        if (readback && dstRgba) *dstRgba = std::move(vRb.rgba8);
        return true;
    };

    for (uint32_t f = 0u; f < numFrames; ++f) {
        (void)sim.stepOneTick(static_cast<uint64_t>(f + 1u), pool, gpuSimStats, false);
        if (!recordAndRender(f, false, false, nullptr)) return false;
    }
    if (outHeroFrame)    { if (!recordAndRender(numFrames, false, true, outHeroFrame))    return false; }
    if (outCloseupFrame) { if (!recordAndRender(numFrames, true,  true, outCloseupFrame)) return false; }

    outStats.gpu_sim_ticks        = numFrames;
    outStats.gpu_audio_samples    = gpuSimStats.total_audio_samples;
    outStats.gpu_physics_contacts = gpuSimStats.total_physics_contacts;
    outStats.gpu_acoustic_events  = gpuSimStats.total_acoustic_events;
    outStats.cpu_submit_p50_ms = percentileMs(cpuMs, 0.50);
    outStats.cpu_submit_p95_ms = percentileMs(cpuMs, 0.95);
    outStats.cpu_submit_p99_ms = percentileMs(cpuMs, 0.99);
    outStats.gpu_total_p50_ms  = percentileMs(gpuMs, 0.50);
    outStats.gpu_total_p95_ms  = percentileMs(gpuMs, 0.95);
    outStats.gpu_total_p99_ms  = percentileMs(gpuMs, 0.99);
    outStats.val_errors   = vkDev.validation_error_count();
    outStats.val_warnings = vkDev.validation_warning_count();
    (void)showcaseOutPath;
    vfxRen.shutdown();
    t1.shutdown();
    vkDev.shutdown();
    return true;
}

#endif // AE_VFX_HAS_VULKAN

} // namespace ae::c24
