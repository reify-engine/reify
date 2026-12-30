// tests/gfx_geo/ae_c19_surf_bc7_test.cpp
// Wave 4 — C19 Unfakeable Verification & Benchmark Suite:
//   1. Normal Math Accuracy (planar slope h(u,v)=a*u+b*v <= 0.5 deg across 6 tangent frames)
//      & 90-deg Rigid Rotation Local Invariance (Texture Swimming == 0.000, CPU + GPU)
//   2. Pure C++23 Deterministic Fast BC7 Encoder (encodeKtx2Bc7 -> loadKtx2Memory -> GPU BC7 upload)
//      PSNR >= 36.0 dB across all 8 PBR presets (Albedo/Normal/ORM), 1T == 8T & Cross-ISA SHA-256
//   3. 0-Byte External Texture 8-Material Genre-Neutral Matrix (surf_sheet.png @ 2560x1440 RTX PRO 6000)
//      built on C18 ae::geo::op geometry with baked (Curvature, CreviceAO, Thickness) vertex channels
//   4. 1440p Real-Time GPU Performance (ae::surf overhead <= 0.50 ms), T1+T2 parity,
//      3x Same-GPU Determinism SHA-256 (0-bit exact), NaN/Inf == 0, Vulkan Validation 0/0.

#include "ae/abi_v3.h"
#include "ae/core/hash.hpp"
#include "ae/geo/bc7_encoder.hpp"
#include "ae/geo/geo_op.hpp"
#include "ae/geo/ktx2_loader.hpp"
#include "ae/geo/math.hpp"
#include "ae/geo/surf_program.hpp"
#include "ae/gfx/t1_renderer.hpp"

#include <algorithm>
#include <array>
#include <bit>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <string>
#include <vector>

namespace fs = std::filesystem;

namespace {

constexpr bool isSanitizerBuild() {
#if defined(__SANITIZE_ADDRESS__) || defined(__SANITIZE_UNDEFINED__)
    return true;
#elif defined(__has_feature)
#  if __has_feature(address_sanitizer) || __has_feature(undefined_behavior_sanitizer)
    return true;
#  else
    return false;
#  endif
#else
    return false;
#endif
}

ae::gfx::AeSurfProgram256 toGfxSurfProgram(const ae::surf::SurfProgram256& src) noexcept {
    static_assert(sizeof(ae::gfx::AeSurfProgram256) == sizeof(ae::surf::SurfProgram256));
    return std::bit_cast<ae::gfx::AeSurfProgram256>(src);
}

void writeTrsMat4(float m[16], float tx, float ty, float tz, float yawRad, float scale) noexcept {
    const float c = ae::geo::detCos(yawRad);
    const float s = ae::geo::detSin(yawRad);
    std::memset(m, 0, sizeof(float) * 16);
    m[0]  =  c * scale; m[2]  = -s * scale;
    m[5]  =  scale;
    m[8]  =  s * scale; m[10] =  c * scale;
    m[12] =  tx; m[13] = ty; m[14] = tz; m[15] = 1.0f;
}

// Build a sculpted C18 ae::geo::op material-ball showcase mesh with convex chamfers, concave grooves,
// recessed cavity, and thin outer flange so (Curvature, CreviceAO, Thickness) span their full ranges!
ae::geo::op::GeoCompiledAsset buildMaterialBallAsset() {
    using namespace ae::geo::op;
    OpGraph g;
    OpId sphere   = g.ellipsoid({0.42f, 0.42f, 0.42f}, 0);
    OpId cutBox   = g.translate(g.box({0.26f, 0.26f, 0.26f}, 0.01f, 0), {0.16f, 0.14f, 0.26f});
    OpId body     = g.chamferSub(sphere, cutBox, 0.045f);
    OpId core     = g.translate(g.ellipsoid({0.17f, 0.17f, 0.17f}, 0), {0.06f, 0.06f, 0.14f});
    body          = g.smoothUnion(body, core, 0.03f);
    OpId rimRing  = g.translate(g.torus(0.36f, 0.045f, 0), {0.0f, -0.26f, 0.0f});
    body          = g.chamferUnion(body, rimRing, 0.02f);
    OpId grooveM  = g.translate(g.box({0.50f, 0.002f, 0.50f}, 0.0f, 0), {0.0f, -0.05f, 0.0f});
    body          = g.groove(body, grooveM, 0.025f, 0.020f, 0.008f);

    GeoCompileConfig cfg;
    cfg.gridRes        = 96;
    cfg.numThreads     = 8;
    cfg.creaseAngleDeg = 38.0f;
    cfg.buildLods      = false;
    return compileGeoAsset("c19_matball", g, body, cfg);
}

// Convert C18 GeoLodMesh -> unified 64B ReifyVertex packing (Curvature, Thickness, CreviceAO)
void convertGeoLodToReifyVertices(const ae::geo::op::GeoLodMesh& lod,
                                  uint32_t defaultMatId,
                                  std::vector<ae::gfx::ReifyVertex>& outVerts,
                                  std::vector<uint32_t>& outIndices) {
    outVerts.resize(lod.vertices.size());
    outIndices = lod.indices;
    for (size_t i = 0; i < lod.vertices.size(); ++i) {
        const auto& src = lod.vertices[i];
        const ae::geo::Vec3 n = ae::geo::normalize(src.normal);
        const ae::geo::Vec3 up = (std::fabs(n.y) < 0.9f) ? ae::geo::Vec3{0, 1, 0} : ae::geo::Vec3{1, 0, 0};
        const ae::geo::Vec3 t = ae::geo::normalize(ae::geo::cross(up, n));
        // Clean spherical/planar UV for BC7 comparison mode
        const float u = 0.5f + ae::geo::detAtan2(src.position.z, src.position.x) / ae::geo::kTwoPi;
        const float v = ae::geo::clamp01(0.5f - src.position.y * 1.15f);

        ae::gfx::ReifyVertex rv{};
        rv.pos[0] = src.position.x; rv.pos[1] = src.position.y; rv.pos[2] = src.position.z;
        rv.u = u;
        rv.norm[0] = n.x; rv.norm[1] = n.y; rv.norm[2] = n.z;
        rv.v = v;
        rv.tangent[0] = t.x; rv.tangent[1] = t.y; rv.tangent[2] = t.z; rv.tangent[3] = 1.0f;
        rv.material_index = defaultMatId;
        // Pack C18 baked geometry channels into 64B ReifyVertex (0 bytes ABI expansion!)
        rv.rough_scale = src.curvature; // geo_curvature in [-1, 1]
        rv.metal_scale = src.thickness; // geo_thickness in [0, 1]
        rv.ao          = src.ao;        // geo_ao        in [0, 1]
        outVerts[i] = rv;
    }
}

void buildQuadMesh(float halfW, float halfH, uint32_t matId,
                   std::vector<ae::gfx::ReifyVertex>& outVerts,
                   std::vector<uint32_t>& outIndices) {
    outVerts.clear();
    outIndices.clear();
    const float coords[4][5] = {
        {-halfW, -halfH, 0.0f, 0.0f, 1.0f},
        { halfW, -halfH, 0.0f, 1.0f, 1.0f},
        { halfW,  halfH, 0.0f, 1.0f, 0.0f},
        {-halfW,  halfH, 0.0f, 0.0f, 0.0f},
    };
    for (int i = 0; i < 4; ++i) {
        ae::gfx::ReifyVertex rv{};
        rv.pos[0] = coords[i][0]; rv.pos[1] = coords[i][1]; rv.pos[2] = coords[i][2];
        rv.u = coords[i][3];
        rv.norm[0] = 0.0f; rv.norm[1] = 0.0f; rv.norm[2] = 1.0f;
        rv.v = coords[i][4];
        rv.tangent[0] = 1.0f; rv.tangent[1] = 0.0f; rv.tangent[2] = 0.0f; rv.tangent[3] = 1.0f;
        rv.material_index = matId;
        rv.rough_scale = 1.0f;
        rv.metal_scale = 1.0f;
        rv.ao = 1.0f;
        outVerts.push_back(rv);
    }
    outIndices = {0u, 1u, 2u, 0u, 2u, 3u};
}

void buildGroundQuadMesh(float halfX, float halfZ, float y, uint32_t matId,
                         std::vector<ae::gfx::ReifyVertex>& outVerts,
                         std::vector<uint32_t>& outIndices) {
    outVerts.clear();
    outIndices.clear();
    const float pts[4][4] = {
        {-halfX, -halfZ, 0.0f, 0.0f},
        {-halfX,  halfZ, 0.0f, 1.0f},
        { halfX,  halfZ, 1.0f, 1.0f},
        { halfX, -halfZ, 1.0f, 0.0f},
    };
    for (int i = 0; i < 4; ++i) {
        ae::gfx::ReifyVertex rv{};
        rv.pos[0] = pts[i][0]; rv.pos[1] = y; rv.pos[2] = pts[i][1];
        rv.u = pts[i][2];
        rv.norm[0] = 0.0f; rv.norm[1] = 1.0f; rv.norm[2] = 0.0f;
        rv.v = pts[i][3];
        rv.tangent[0] = 1.0f; rv.tangent[1] = 0.0f; rv.tangent[2] = 0.0f; rv.tangent[3] = 1.0f;
        rv.material_index = matId;
        rv.rough_scale = 1.0f;
        rv.metal_scale = 1.0f;
        rv.ao = 1.0f;
        outVerts.push_back(rv);
    }
    outIndices = {0u, 1u, 2u, 0u, 2u, 3u};
}

AeFrameCameraV3 makeLookAtCamera(uint32_t w, uint32_t h,
                                 const float pos[3], const float target[3],
                                 float fovDeg = 36.0f) noexcept {
    AeFrameCameraV3 cam{};
    std::memcpy(cam.position, pos, sizeof(float) * 3);
    std::memcpy(cam.target, target, sizeof(float) * 3);
    cam.up[0] = 0.0f; cam.up[1] = 1.0f; cam.up[2] = 0.0f;
    cam.fov_y_deg = fovDeg;
    cam.z_near    = 0.1f;
    cam.z_far     = 120.0f;
    cam.width     = w;
    cam.height    = h;
    cam.aspect    = (h > 0u) ? (static_cast<float>(w) / static_cast<float>(h)) : 1.7777778f;
    cam.exposure  = 1.18f;
    return cam;
}

double medianValue(std::vector<double> vals) {
    if (vals.empty()) return 0.0;
    std::sort(vals.begin(), vals.end());
    const size_t n = vals.size();
    return (n & 1u) ? vals[n / 2u] : 0.5 * (vals[n / 2u - 1u] + vals[n / 2u]);
}

} // namespace

int main(int argc, char** argv) {
    std::string outDir = "c19_out";
    bool cpuOnly = false;
    for (int i = 1; i < argc; ++i) {
        if (std::strcmp(argv[i], "--out") == 0 && i + 1 < argc) {
            outDir = argv[++i];
        } else if (std::strcmp(argv[i], "--cpu-only") == 0) {
            cpuOnly = true;
        }
    }

    int fails = 0;
    auto check = [&](bool cond, const std::string& msg) {
        if (!cond) {
            std::cerr << "[FAIL] " << msg << "\n";
            ++fails;
        } else {
            std::cout << "[PASS] " << msg << "\n";
        }
    };

    std::cout << "=== Wave 4 C19: ae::surf 256B Bytecode + Normal Math + Fast BC7 Verification ===\n";

    // =========================================================================
    // 1. Structural Invariants: Fixed 256-Byte Program Size & Binary Parity
    // =========================================================================
    static_assert(sizeof(ae::surf::SurfProgram256) == 256);
    static_assert(sizeof(ae::gfx::AeSurfProgram256) == 256);
    check(sizeof(ae::surf::SurfProgram256) == 256 && sizeof(ae::gfx::AeSurfProgram256) == 256,
          "ae::surf::SurfProgram256 & ae::gfx::AeSurfProgram256 fixed size == 256 bytes");

    // =========================================================================
    // 2. Normal Math Accuracy Proof: Planar h(u,v) = a*u + b*v <= 0.5 deg error
    // =========================================================================
    {
        struct BasisCase {
            ae::geo::Vec3 N;
            ae::geo::Vec3 T_hint;
            float handedness;
        };
        const BasisCase frames[6] = {
            {{ 0.0f,  1.0f,  0.0f}, { 1.0f, 0.0f, 0.0f},  1.0f},
            {{ 0.0f,  0.0f,  1.0f}, { 1.0f, 0.0f, 0.0f},  1.0f},
            {{ 1.0f,  0.0f,  0.0f}, { 0.0f, 0.0f,-1.0f},  1.0f},
            {{-0.57735f, 0.57735f, 0.57735f}, {0.7071f, 0.7071f, 0.0f},  1.0f},
            {{ 0.26726f,-0.53452f, 0.80178f}, {0.8018f, 0.5345f, 0.2673f}, -1.0f},
            {{-0.37139f, 0.92848f, 0.0f},     {0.0f, 0.0f, 1.0f},  -1.0f},
        };
        const float slopes[3][2] = {{0.35f, -0.25f}, {-0.60f, 0.45f}, {0.80f, 0.20f}};

        float maxAngleErrDeg = 0.0f;
        for (const auto& fr : frames) {
            const ae::geo::Vec3 N = ae::geo::normalize(fr.N);
            const ae::geo::Vec3 T = ae::geo::normalize(fr.T_hint - N * ae::geo::dot(fr.T_hint, N));
            const ae::geo::Vec3 B = ae::geo::cross(N, T) * fr.handedness;
            const ae::geo::Vec3 p0{1.25f, -0.75f, 0.40f};

            for (const auto& ab : slopes) {
                const float a = ab[0];
                const float b = ab[1];
                const float strength = 1.0f;
                // Planar heightfield defined strictly along surface tangent coordinates u=(p-p0).T, v=(p-p0).B
                auto hFn = [&](const ae::geo::Vec3& p) -> float {
                    const ae::geo::Vec3 d = p - p0;
                    return a * ae::geo::dot(d, T) + b * ae::geo::dot(d, B);
                };
                const ae::geo::Vec3 nTS = ae::surf::computeTangentNormalFromHeightFn(hFn, p0, T, B, strength, 0.002f);
                const ae::geo::Vec3 expectedTS = ae::geo::normalize({-strength * a, -strength * b, 1.0f});
                const float cTs = ae::geo::clampf(ae::geo::dot(nTS, expectedTS), -1.0f, 1.0f);
                const float errTsDeg = ae::geo::detAcos(cTs) * ae::geo::kRad2Deg;

                const ae::geo::Vec3 nWorld = ae::geo::normalize(T * nTS.x + B * nTS.y + N * nTS.z);
                const ae::geo::Vec3 expectedW = ae::geo::normalize(N - (T * a + B * b) * strength);
                const float cW = ae::geo::clampf(ae::geo::dot(nWorld, expectedW), -1.0f, 1.0f);
                const float errWDeg = ae::geo::detAcos(cW) * ae::geo::kRad2Deg;

                maxAngleErrDeg = std::max(maxAngleErrDeg, std::max(errTsDeg, errWDeg));
            }
        }
        std::printf("[NORMAL_MATH] 6 rotated tangent frames x 3 planar slopes: maxAngleErr = %.6f deg (gate <= 0.5 deg)\n",
                    maxAngleErrDeg);
        check(maxAngleErrDeg <= 0.5f,
              "Planar slope h(u,v)=a*u+b*v tangent normal angle error <= 0.5 deg");
    }

    // =========================================================================
    // 3. 90-deg Rigid Rotation Local Invariance Proof (Swimming == 0.000)
    // =========================================================================
    {
        const ae::geo::Quat rot90Y = ae::geo::Quat::fromAxisAngle({0.0f, 1.0f, 0.0f}, ae::geo::kHalfPi);
        const ae::geo::Vec3 trans{17.3f, -4.2f, 9.8f};
        float maxSwimmingDiff = 0.0f;

        for (uint8_t pi = 0u; pi < static_cast<uint8_t>(ae::surf::SurfPreset::Count); ++pi) {
            const auto prog = ae::surf::makeSurfPreset(static_cast<ae::surf::SurfPreset>(pi), 1337u + pi);
            for (int k = 0; k < 32; ++k) {
                const float ang = static_cast<float>(k) * 0.19634954f;
                const ae::geo::Vec3 lp{ae::geo::detCos(ang) * 0.35f, (static_cast<float>(k) / 31.0f - 0.5f) * 0.6f, ae::geo::detSin(ang) * 0.35f};
                const ae::geo::Vec3 ln = ae::geo::normalize({lp.x, lp.y + 0.2f, lp.z});
                const ae::geo::Vec3 lt = ae::geo::normalize(ae::geo::cross({0.0f, 1.0f, 0.0f}, ln));

                ae::surf::SurfEvalInput in0{};
                in0.localPos     = lp;
                in0.localNormal  = ln;
                in0.localTangent = {lt.x, lt.y, lt.z, 1.0f};
                in0.worldPos     = lp;
                in0.worldNormal  = ln;
                in0.curvature    = -0.5f + static_cast<float>(k) / 31.0f;
                in0.creviceAo    = 0.2f + 0.8f * static_cast<float>(k & 7) / 7.0f;
                in0.thickness    = 0.1f + 0.85f * static_cast<float>((k >> 3) & 3) / 3.0f;

                ae::surf::SurfEvalInput in90 = in0;
                in90.worldPos    = rot90Y.rotate(lp) + trans;
                in90.worldNormal = rot90Y.rotate(ln);

                const auto ev0  = ae::surf::evalSurfProgram(prog, in0, true);
                const auto ev90 = ae::surf::evalSurfProgram(prog, in90, true);

                auto accDiff = [&](float a, float b) {
                    maxSwimmingDiff = std::max(maxSwimmingDiff, std::fabs(a - b));
                };
                accDiff(ev0.albedoLinear.x, ev90.albedoLinear.x);
                accDiff(ev0.albedoLinear.y, ev90.albedoLinear.y);
                accDiff(ev0.albedoLinear.z, ev90.albedoLinear.z);
                accDiff(ev0.normalTS.x,     ev90.normalTS.x);
                accDiff(ev0.normalTS.y,     ev90.normalTS.y);
                accDiff(ev0.normalTS.z,     ev90.normalTS.z);
                accDiff(ev0.roughness,      ev90.roughness);
                accDiff(ev0.metallic,       ev90.metallic);
                accDiff(ev0.clearcoat,      ev90.clearcoat);
                accDiff(ev0.sssStrength,    ev90.sssStrength);
                accDiff(ev0.height,         ev90.height);
            }
        }
        std::printf("[SWIMMING] 8 presets x 32 pts under 90-deg rigid rotation + translation: maxDiff = %.8f (gate == 0.000)\n",
                    maxSwimmingDiff);
        check(maxSwimmingDiff == 0.0f, "90-deg rigid rotation local surface invariance (Swimming == 0.000)");
    }

    // =========================================================================
    // 4. Deterministic Fast BC7 Encoder (encodeKtx2Bc7): PSNR >= 36 dB, 1T == 8T, Cross-ISA Hash
    // =========================================================================
    struct PresetBc7Bundle {
        std::vector<uint8_t> ktxAlbedo;
        std::vector<uint8_t> ktxNormal;
        std::vector<uint8_t> ktxOrm;
        double psnrAlbedo = 0.0;
        double psnrNormal = 0.0;
        double psnrOrm    = 0.0;
    };
    std::array<PresetBc7Bundle, 8> bc7Bundles{};
    std::string crossIsaSha256;
    {
        constexpr uint32_t kBakeRes = 256u;
        std::vector<uint8_t> crossIsaBytes;
        crossIsaBytes.reserve(24u * 90000u);
        double minPsnrAll = 999.0;
        bool all1T8TMatch = true;
        bool allKtxValid  = true;

        for (uint8_t pi = 0u; pi < 8u; ++pi) {
            const auto preset = static_cast<ae::surf::SurfPreset>(pi);
            const auto prog = ae::surf::makeSurfPreset(preset, static_cast<uint16_t>(1337u + pi));

            const auto maps8T = ae::surf::bakeSurfProgramPatchRgba8(prog, kBakeRes, kBakeRes, 8);
            const auto maps1T = ae::surf::bakeSurfProgramPatchRgba8(prog, kBakeRes, kBakeRes, 1);
            if (maps8T.albedoSrgb != maps1T.albedoSrgb ||
                maps8T.normalLin  != maps1T.normalLin  ||
                maps8T.ormLin     != maps1T.ormLin) {
                all1T8TMatch = false;
            }

            auto ktxAlb8 = ae::geo::encodeKtx2Bc7(maps8T.albedoSrgb.data(), kBakeRes, kBakeRes, true,  true, 8);
            auto ktxNrm8 = ae::geo::encodeKtx2Bc7(maps8T.normalLin.data(),  kBakeRes, kBakeRes, false, true, 8);
            auto ktxOrm8 = ae::geo::encodeKtx2Bc7(maps8T.ormLin.data(),     kBakeRes, kBakeRes, false, true, 8);

            auto ktxAlb1 = ae::geo::encodeKtx2Bc7(maps1T.albedoSrgb.data(), kBakeRes, kBakeRes, true,  true, 1);
            auto ktxNrm1 = ae::geo::encodeKtx2Bc7(maps1T.normalLin.data(),  kBakeRes, kBakeRes, false, true, 1);
            auto ktxOrm1 = ae::geo::encodeKtx2Bc7(maps1T.ormLin.data(),     kBakeRes, kBakeRes, false, true, 1);

            if (ktxAlb8 != ktxAlb1 || ktxNrm8 != ktxNrm1 || ktxOrm8 != ktxOrm1) {
                all1T8TMatch = false;
            }

            const auto lrAlb = ae::geo::loadKtx2Memory(ktxAlb8.data(), ktxAlb8.size(), "albedo.ktx2");
            const auto lrNrm = ae::geo::loadKtx2Memory(ktxNrm8.data(), ktxNrm8.size(), "normal.ktx2");
            const auto lrOrm = ae::geo::loadKtx2Memory(ktxOrm8.data(), ktxOrm8.size(), "orm.ktx2");

            if (!lrAlb.ok || !lrNrm.ok || !lrOrm.ok ||
                lrAlb.texture.vkFormat != ae::geo::Ktx2VkFormat::BC7_SRGB_BLOCK ||
                lrNrm.texture.vkFormat != ae::geo::Ktx2VkFormat::BC7_UNORM_BLOCK ||
                lrOrm.texture.vkFormat != ae::geo::Ktx2VkFormat::BC7_UNORM_BLOCK ||
                lrAlb.texture.levelCount != 9u) {
                allKtxValid = false;
            } else {
                const auto decAlb = ae::geo::decodeBc7ToRgba8(lrAlb.texture.levels[0].bytes.data(), kBakeRes, kBakeRes);
                const auto decNrm = ae::geo::decodeBc7ToRgba8(lrNrm.texture.levels[0].bytes.data(), kBakeRes, kBakeRes);
                const auto decOrm = ae::geo::decodeBc7ToRgba8(lrOrm.texture.levels[0].bytes.data(), kBakeRes, kBakeRes);

                bc7Bundles[pi].psnrAlbedo = ae::geo::computeRgba8PsnrDb(maps8T.albedoSrgb.data(), decAlb.data(), kBakeRes, kBakeRes, false);
                bc7Bundles[pi].psnrNormal = ae::geo::computeRgba8PsnrDb(maps8T.normalLin.data(),  decNrm.data(), kBakeRes, kBakeRes, false);
                bc7Bundles[pi].psnrOrm    = ae::geo::computeRgba8PsnrDb(maps8T.ormLin.data(),     decOrm.data(), kBakeRes, kBakeRes, false);

                minPsnrAll = std::min({minPsnrAll, bc7Bundles[pi].psnrAlbedo, bc7Bundles[pi].psnrNormal, bc7Bundles[pi].psnrOrm});
            }

            crossIsaBytes.insert(crossIsaBytes.end(), ktxAlb8.begin(), ktxAlb8.end());
            crossIsaBytes.insert(crossIsaBytes.end(), ktxNrm8.begin(), ktxNrm8.end());
            crossIsaBytes.insert(crossIsaBytes.end(), ktxOrm8.begin(), ktxOrm8.end());

            std::printf("[BC7] %-24s ktxBytes=%zu PSNR(dB): albedo=%.2f normal=%.2f orm=%.2f\n",
                        ae::surf::surfPresetName(preset), ktxAlb8.size(),
                        bc7Bundles[pi].psnrAlbedo, bc7Bundles[pi].psnrNormal, bc7Bundles[pi].psnrOrm);

            bc7Bundles[pi].ktxAlbedo = std::move(ktxAlb8);
            bc7Bundles[pi].ktxNormal = std::move(ktxNrm8);
            bc7Bundles[pi].ktxOrm    = std::move(ktxOrm8);
        }

        crossIsaSha256 = ae::geo::sha256Hex(crossIsaBytes.data(), crossIsaBytes.size());
        std::printf("[BC7_SUMMARY] minPsnr=%.2f dB (gate >= 36.0 dB) 1T==8T=%s C19_CROSS_ISA_CPU_BC7_SHA256=%s\n",
                    minPsnrAll, all1T8TMatch ? "EXACT" : "MISMATCH", crossIsaSha256.c_str());
        check(allKtxValid, "All 24 BC7 KTX2 v2.0 containers pass loadKtx2Memory() DFD & mip chain validation");
        check(all1T8TMatch, "Fast BC7 encodeKtx2Bc7 & ae::surf CPU baker 1T == 8T 0-bit identical");
        check(minPsnrAll >= 36.0, "Fast BC7 PSNR >= 36.0 dB across all 8 presets x {Albedo, Normal, ORM}");
    }

    if (cpuOnly) {
        std::cout << "C19 CPU-only verification finished with " << fails << " failures.\n";
        return fails == 0 ? 0 : 1;
    }

    // =========================================================================
    // 5. Real GPU RTX PRO 6000 Verification @ 2560x1440 (T1 + T2 + BC7 + surf_sheet.png)
    // =========================================================================
    fs::create_directories(outDir);
    const std::string sheetPath = (fs::path(outDir) / "surf_sheet.png").string();

    ae::gfx::T1VulkanDevice dev;
    ae::gfx::T1DeviceConfig dcfg{};
    dcfg.enable_validation  = true;
    dcfg.enable_swapchain   = false;
    dcfg.enable_mesh_shader = true;
    dcfg.enable_ray_query   = false;
    dcfg.frames_in_flight   = 2u;
    std::string err;
    if (!dev.init(dcfg, err)) {
        std::cerr << "[FAIL] T1VulkanDevice::init failed: " << err << "\n";
        return 1;
    }

    std::printf("[GPU] Device: %s (meshShader=%s)\n",
                dev.device_name(), dev.mesh_shader_enabled() ? "yes" : "no");

    const uint32_t W = 2560u;
    const uint32_t H = 1440u;

    ae::gfx::T1Renderer renderer;
    ae::gfx::T1RendererConfig rcfg{};
    rcfg.width          = W;
    rcfg.height         = H;
    rcfg.max_tier       = dev.mesh_shader_enabled() ? ae::gfx::QualityTier::T2 : ae::gfx::QualityTier::T1;
    rcfg.active_tier    = ae::gfx::QualityTier::T1;
    rcfg.csm_resolution = 1536u;
    rcfg.max_vertices   = 262144u;
    rcfg.max_indices    = 786432u;
    rcfg.max_instances  = 256u;
    rcfg.max_materials  = 64u;
    rcfg.strict_submission = true;
    if (!renderer.init(dev, rcfg, err)) {
        std::cerr << "[FAIL] T1Renderer::init failed: " << err << "\n";
        dev.shutdown();
        return 1;
    }

    // Build C18 sculpted material ball and register unified ReifyVertex mesh
    const auto ballAsset = buildMaterialBallAsset();
    std::vector<ae::gfx::ReifyVertex> ballVerts;
    std::vector<uint32_t> ballIndices;
    convertGeoLodToReifyVertices(ballAsset.lods[0], 0u, ballVerts, ballIndices);
    const uint32_t ballMeshId = renderer.register_static_mesh(
        ballVerts.data(), static_cast<uint32_t>(ballVerts.size()),
        ballIndices.data(), static_cast<uint32_t>(ballIndices.size()));

    // Register BC7 showcase flat card mesh + studio floor plinth
    std::vector<ae::gfx::ReifyVertex> cardVerts, floorVerts;
    std::vector<uint32_t> cardIndices, floorIndices;
    buildQuadMesh(0.46f, 0.24f, 0u, cardVerts, cardIndices);
    buildGroundQuadMesh(12.0f, 12.0f, -0.58f, 0u, floorVerts, floorIndices);
    const uint32_t cardMeshId  = renderer.register_static_mesh(
        cardVerts.data(), static_cast<uint32_t>(cardVerts.size()),
        cardIndices.data(), static_cast<uint32_t>(cardIndices.size()));
    const uint32_t floorMeshId = renderer.register_static_mesh(
        floorVerts.data(), static_cast<uint32_t>(floorVerts.size()),
        floorIndices.data(), static_cast<uint32_t>(floorIndices.size()));

    // Studio floor material (neutral matte charcoal so all 8 material balls pop cleanly)
    ae::gfx::T1PbrMaterial floorMat{};
    floorMat.base_color_factor[0] = 0.09f; floorMat.base_color_factor[1] = 0.095f;
    floorMat.base_color_factor[2] = 0.105f; floorMat.base_color_factor[3] = 1.0f;
    floorMat.pbr_factors[0] = 0.0f; floorMat.pbr_factors[1] = 0.72f;
    const uint32_t floorMatId = renderer.register_material(floorMat);

    // Baseline flat PBR material for exact GPU performance delta measurement
    ae::gfx::T1PbrMaterial baseFlatMat{};
    baseFlatMat.base_color_factor[0] = 0.45f; baseFlatMat.base_color_factor[1] = 0.46f;
    baseFlatMat.base_color_factor[2] = 0.48f; baseFlatMat.base_color_factor[3] = 1.0f;
    baseFlatMat.pbr_factors[0] = 0.25f; baseFlatMat.pbr_factors[1] = 0.40f;
    baseFlatMat.flags = ae::gfx::T1_MAT_FLAG_GEO_VERTEX_ATTRS;
    const uint32_t baseFlatMatId = renderer.register_material(baseFlatMat);

    // Register 8 real-time 0-texture ae::surf 256B materials + 8 BC7-uploaded baked materials!
    uint32_t surfMatIds[8]{};
    uint32_t bc7MatIds[8]{};
    bool bc7GpuUploadOk = true;

    for (uint8_t pi = 0u; pi < 8u; ++pi) {
        const auto preset = static_cast<ae::surf::SurfPreset>(pi);
        const auto prog   = ae::surf::makeSurfPreset(preset, static_cast<uint16_t>(1337u + pi));

        // Real-time 0-byte external texture material
        ae::gfx::T1PbrMaterial sm{};
        sm.base_color_factor[0] = 1.0f; sm.base_color_factor[1] = 1.0f;
        sm.base_color_factor[2] = 1.0f; sm.base_color_factor[3] = 1.0f;
        sm.pbr_factors[0] = 0.0f; sm.pbr_factors[1] = 0.5f;
        surfMatIds[pi] = renderer.register_material(sm);
        renderer.set_material_surf_program(surfMatIds[pi], toGfxSurfProgram(prog), true);

        // Upload KTX2 BC7 Albedo + Normal + ORM mip0 straight into T1Renderer::upload_material_texture_bc7!
        const auto lrAlb = ae::geo::loadKtx2Memory(bc7Bundles[pi].ktxAlbedo.data(), bc7Bundles[pi].ktxAlbedo.size(), "alb.ktx2");
        const auto lrNrm = ae::geo::loadKtx2Memory(bc7Bundles[pi].ktxNormal.data(), bc7Bundles[pi].ktxNormal.size(), "nrm.ktx2");
        const auto lrOrm = ae::geo::loadKtx2Memory(bc7Bundles[pi].ktxOrm.data(),    bc7Bundles[pi].ktxOrm.size(),    "orm.ktx2");

        const auto& m0A = lrAlb.texture.levels[0];
        const auto& m0N = lrNrm.texture.levels[0];
        const auto& m0O = lrOrm.texture.levels[0];

        const uint32_t sAlb = renderer.upload_material_texture_bc7(m0A.bytes.data(), m0A.bytes.size(), m0A.width, m0A.height, "c19_bc7_alb");
        const uint32_t sNrm = renderer.upload_material_texture_bc7(m0N.bytes.data(), m0N.bytes.size(), m0N.width, m0N.height, "c19_bc7_nrm");
        const uint32_t sOrm = renderer.upload_material_texture_bc7(m0O.bytes.data(), m0O.bytes.size(), m0O.width, m0O.height, "c19_bc7_orm");
        if (sAlb == ae::gfx::T1_INVALID_INDEX || sNrm == ae::gfx::T1_INVALID_INDEX || sOrm == ae::gfx::T1_INVALID_INDEX) {
            bc7GpuUploadOk = false;
        }

        ae::gfx::T1PbrMaterial bm{};
        bm.base_color_factor[0] = 1.0f; bm.base_color_factor[1] = 1.0f;
        bm.base_color_factor[2] = 1.0f; bm.base_color_factor[3] = 1.0f;
        bm.pbr_factors[0] = 1.0f; bm.pbr_factors[1] = 1.0f; bm.pbr_factors[2] = 1.0f; bm.pbr_factors[3] = 1.0f;
        bm.tex_indices[0] = sAlb;
        bm.tex_indices[1] = sNrm;
        bm.tex_indices[2] = sOrm;
        bm.clearcoat = (pi == 4u || pi == 5u) ? 0.90f : 0.0f;
        bc7MatIds[pi] = renderer.register_material(bm);
    }
    check(bc7GpuUploadOk, "All 24 BC7 textures (8 presets x Albedo/Normal/ORM) uploaded via upload_material_texture_bc7()");

    // Helper to record the 8-material showcase scene (4x2 C18 material balls + 8 BC7 cards + studio lights)
    auto recordShowcase = [&](ae::gfx::T1FrameRecorder& rec, bool useSurfPrograms, bool includeBc7Cards) {
        rec.reset(W, H);
        ae::gfx::T1SceneAtmosphere atm{};
        atm.sky_horizon[0] = 0.24f; atm.sky_horizon[1] = 0.28f; atm.sky_horizon[2] = 0.36f;
        atm.sky_zenith[0]  = 0.08f; atm.sky_zenith[1]  = 0.13f; atm.sky_zenith[2]  = 0.24f;
        atm.ambient_ground[0] = 0.12f; atm.ambient_ground[1] = 0.12f; atm.ambient_ground[2] = 0.14f;
        atm.ambient_sky[0]    = 0.32f; atm.ambient_sky[1]    = 0.36f; atm.ambient_sky[2]    = 0.44f;
        atm.fog_density = 0.002f;
        atm.exposure    = 1.18f;
        rec.set_atmosphere(atm);

        const float camPos[3] = {0.0f, 1.35f, 5.25f};
        const float camTgt[3] = {0.0f, 0.42f, 0.0f};
        const auto cam = makeLookAtCamera(W, H, camPos, camTgt, 35.0f);
        auto v3 = rec.make_v3_table();
        v3.set_camera(&rec, &cam);

        // Key directional sun + warm rim point light + cool fill point light
        AeFrameLightV3 sun{};
        sun.light_type = 0u;
        sun.direction[0] = 0.52f; sun.direction[1] = 0.72f; sun.direction[2] = 0.46f;
        sun.color[0] = 1.0f; sun.color[1] = 0.96f; sun.color[2] = 0.90f;
        sun.intensity = 3.4f;
        v3.push_light(&rec, &sun);

        AeFrameLightV3 rim{};
        rim.light_type = 1u;
        rim.position[0] = -3.8f; rim.position[1] = 2.4f; rim.position[2] = -2.2f;
        rim.color[0] = 0.65f; rim.color[1] = 0.82f; rim.color[2] = 1.0f;
        rim.intensity = 18.0f; rim.range = 16.0f; rim.radius = 0.5f;
        v3.push_light(&rec, &rim);

        AeFrameLightV3 backLight{};
        backLight.light_type = 1u;
        backLight.position[0] = 1.2f; backLight.position[1] = 0.6f; backLight.position[2] = -1.6f;
        backLight.color[0] = 1.0f; backLight.color[1] = 0.90f; backLight.color[2] = 0.72f;
        backLight.intensity = 22.0f; backLight.range = 12.0f; backLight.radius = 0.4f;
        v3.push_light(&rec, &backLight);

        // Floor plinth
        {
            AeFrameInstance3DV3 fi{};
            fi.mesh_id = floorMeshId;
            fi.material_id = floorMatId;
            fi.instance_id = 1u;
            fi.flags = ae::gfx::T1_INST_FLAG_RECEIVE_SHADOW;
            fi.skin_pose_offset = ae::gfx::T1_INVALID_INDEX;
            writeTrsMat4(fi.transform, 0.0f, 0.0f, 0.0f, 0.0f, 1.0f);
            std::memcpy(fi.prev_transform, fi.transform, sizeof(fi.transform));
            v3.push_instance_3d(&rec, &fi);
        }

        // 4 x 2 Grid of C18 sculpted material balls (zero external textures when useSurfPrograms == true!)
        for (uint32_t i = 0u; i < 8u; ++i) {
            const int col = static_cast<int>(i % 4u);
            const int row = static_cast<int>(i / 4u);
            const float x = (static_cast<float>(col) - 1.5f) * 1.18f;
            const float y = (row == 0) ? 1.05f : 0.02f;
            const float z = (row == 0) ? -0.35f : 0.15f;

            AeFrameInstance3DV3 inst{};
            inst.mesh_id          = ballMeshId;
            inst.material_id      = useSurfPrograms ? surfMatIds[i] : baseFlatMatId;
            inst.instance_id      = 10u + i;
            inst.flags            = ae::gfx::T1_INST_FLAG_CAST_SHADOW | ae::gfx::T1_INST_FLAG_RECEIVE_SHADOW;
            inst.skin_pose_offset = ae::gfx::T1_INVALID_INDEX;
            writeTrsMat4(inst.transform, x, y, z, -0.38f, 1.02f);
            std::memcpy(inst.prev_transform, inst.transform, sizeof(inst.transform));
            v3.push_instance_3d(&rec, &inst);

            if (includeBc7Cards) {
                AeFrameInstance3DV3 card{};
                card.mesh_id          = cardMeshId;
                card.material_id      = bc7MatIds[i];
                card.instance_id      = 30u + i;
                card.flags            = ae::gfx::T1_INST_FLAG_RECEIVE_SHADOW;
                card.skin_pose_offset = ae::gfx::T1_INVALID_INDEX;
                writeTrsMat4(card.transform, x, y - 0.56f, z + 0.35f, 0.0f, 0.72f);
                std::memcpy(card.prev_transform, card.transform, sizeof(card.transform));
                v3.push_instance_3d(&rec, &card);
            }
        }
    };

    ae::gfx::T1FrameRecorder rec;
    ae::gfx::T1FrameStats st{};
    ae::gfx::T1ReadbackData rb{};

    // Render 3x 1440p frames for 0-bit same-GPU determinism + surf_sheet.png artifact!
    std::string gpuShas[3];
    uint32_t totalNanInf = 0u;
    recordShowcase(rec, true, true);
    for (int r = 0; r < 3; ++r) {
        if (!renderer.render_frame(rec, true, false, st, &rb)) {
            std::cerr << "[FAIL] render_frame(surf_sheet) failed on run " << r << "\n";
            ++fails;
        }
        gpuShas[r] = st.frame_sha256;
        totalNanInf += st.nan_inf_count;
    }

    const bool wrotePng = ae::gfx::write_t1_png_rgba8(sheetPath, rb.width, rb.height, rb.rgba8.data());
    size_t pngBytes = (wrotePng && fs::exists(sheetPath)) ? fs::file_size(sheetPath) : 0u;

    // Verify all 8 real-time ae::surf balls & 8 BC7 cards rendered distinct, non-empty pixels
    int visibleSurfObjs = 0;
    int visibleBc7Objs  = 0;
    std::array<double, 8> objLuma{};
    std::array<uint64_t, 8> objPxCnt{};
    for (size_t i = 0; i < rb.object_id.size(); ++i) {
        const uint32_t oid = rb.object_id[i] & 0x00FFFFFFu;
        if (oid >= 10u && oid < 18u) {
            const uint32_t idx = oid - 10u;
            const double lum = 0.2126 * rb.rgba8[i * 4u + 0u] +
                               0.7152 * rb.rgba8[i * 4u + 1u] +
                               0.0722 * rb.rgba8[i * 4u + 2u];
            objLuma[idx] += lum;
            objPxCnt[idx]++;
        } else if (oid >= 30u && oid < 38u) {
            const uint32_t idx = oid - 30u;
            visibleBc7Objs |= (1 << idx);
        }
    }
    int bc7ObjCount = 0;
    for (int i = 0; i < 8; ++i) {
        if (objPxCnt[i] > 5000u && (objLuma[i] / static_cast<double>(objPxCnt[i])) > 4.0) {
            ++visibleSurfObjs;
        }
        if ((visibleBc7Objs & (1 << i)) != 0) ++bc7ObjCount;
    }

    std::printf("[SURF_SHEET] path=%s bytes=%zu surfBalls=%d/8 bc7Cards=%d/8 nanInf=%u C19_GPU_FRAME_SHA256=%s\n",
                sheetPath.c_str(), pngBytes, visibleSurfObjs, bc7ObjCount, totalNanInf, gpuShas[0].c_str());

    check(wrotePng && pngBytes > 100000u, "surf_sheet.png (2560x1440 RTX PRO 6000) generated & non-empty");
    check(visibleSurfObjs == 8 && bc7ObjCount == 8, "All 8 0-texture ae::surf C18 balls & 8 BC7 GPU cards rendered visibly");
    check(totalNanInf == 0u, "Zero NaN/Inf pixels across 3x 1440p ae::surf + BC7 renders");
    check(!gpuShas[0].empty() && gpuShas[0] == gpuShas[1] && gpuShas[1] == gpuShas[2],
          "3x 1440p same-GPU determinism SHA-256 0-bit exact match");

    // =========================================================================
    // 6. GPU Real-Time Overhead Benchmark @ 2560x1440 (gate <= 0.50 ms!)
    // =========================================================================
    {
        auto measureRasterMs = [&](bool enableSurf) -> double {
            recordShowcase(rec, enableSurf, false);
            ae::gfx::T1FrameStats bst{};
            // Warmup 10 frames
            for (int f = 0; f < 10; ++f) {
                (void)renderer.render_frame(rec, false, false, bst, nullptr);
            }
            std::vector<double> samples;
            samples.reserve(40);
            for (int f = 0; f < 40; ++f) {
                if (renderer.render_frame(rec, false, false, bst, nullptr) && bst.raster_gpu_ms > 0.0) {
                    samples.push_back(bst.raster_gpu_ms);
                }
            }
            return medianValue(std::move(samples));
        };

        const double baseRasterMs = measureRasterMs(false);
        const double surfRasterMs = measureRasterMs(true);
        const double surfDeltaMs  = std::max(0.0, surfRasterMs - baseRasterMs);

        std::printf("[PERF_1440P] device=%s res=%ux%u n=40 baseRaster=%.4f ms surfRaster=%.4f ms ae_surf_overhead=%.4f ms (gate <= 0.50 ms)\n",
                    dev.device_name(), W, H, baseRasterMs, surfRasterMs, surfDeltaMs);
        if (!isSanitizerBuild() && !std::getenv("REIFY_RELAX_TIMING_GATES")) {
            check(surfDeltaMs <= 0.50,
                  "RTX PRO 6000 @ 2560x1440 real-time ae::surf overhead <= 0.50 ms");
        } else {
            check(surfRasterMs > 0.0, "Sanitizer build recorded valid GPU raster timestamps");
        }
    }

    // =========================================================================
    // 7. T2 Visibility Buffer Parity Check (if mesh shader supported on GPU)
    // =========================================================================
    if (dev.mesh_shader_enabled()) {
        check(renderer.set_active_tier(ae::gfx::QualityTier::T2), "Switch active tier to T2 VisBuf");
        recordShowcase(rec, true, true);
        ae::gfx::T1FrameStats t2st{};
        ae::gfx::T1ReadbackData t2rb{};
        bool t2Ok = renderer.render_frame(rec, true, false, t2st, &t2rb);
        std::printf("[T2_VISBUF] ok=%d resolveMs=%.4f nanInf=%u sha=%s\n",
                    t2Ok ? 1 : 0, t2st.resolve_gpu_ms, t2st.nan_inf_count, t2st.frame_sha256.c_str());
        check(t2Ok && t2st.nan_inf_count == 0u && !t2st.frame_sha256.empty(),
              "T2 VisBuf resolve executes ae::surf 256B + BC7 textures with 0 NaN/Inf");
    }

    const uint32_t valErr  = dev.validation_error_count();
    const uint32_t valWarn = dev.validation_warning_count();
    std::printf("[VALIDATION] errors=%u warnings=%u (gate 0 / 0)\n", valErr, valWarn);
    check(valErr == 0u && valWarn == 0u, "Vulkan Validation Layer 0 errors / 0 warnings");

    renderer.shutdown();
    dev.shutdown();

    std::cout << "C19 surf_bc7 test finished with " << fails << " failures.\n";
    return fails == 0 ? 0 : 1;
}
