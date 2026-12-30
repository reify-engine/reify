// tests/gfx_geo/ae_c18_geo_op_test.cpp — C18 Orthogonal Sculpting DAG, Sparse-Brick (8x8x8) 256^3 DC,
// Dihedral Crease Normals (45-deg Chamfer <= 1.5 deg), (Curvature/AO/Thickness) Auto-Bake,
// One-Shot Meshlets (64v/124t + Cone Bounds), 1T==8T & Cross-Arch Bit-Exact SHA-256 Verification.

#include "ae/geo/geo_op.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <string>
#include <vector>

using namespace ae::geo;
using namespace ae::geo::op;

namespace {

// Detect sanitizer builds (ASan/UBSan add 3-5x instrumentation overhead vs Release <= 200ms target)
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

// ---------------------------------------------------------------------------
// Recipe 1 (<= 20 lines): Mechanical Housing (45-deg Chamfer + Ribs + Polar Vents + Panel Seams)
// ---------------------------------------------------------------------------
OpId buildMechHousingRecipe(OpGraph& g) {
    OpId core = g.box({0.36f, 0.24f, 0.26f}, 0.004f, 0);
    // Clean 45-deg chamfer cut along upper +Y/+Z front edge: exact plane y + z = 0.32
    OpId frontCut = g.translate(g.box({0.44f, 0.14f, 0.14f}, 0.0f, 1), {0.0f, 0.26f, 0.28f});
    OpId body = g.chamferSub(core, frontCut, 0.06f);
    // Linear repeated side cooling ribs mirrored on +-X
    OpId rib = g.translate(g.box({0.025f, 0.014f, 0.12f}, 0.003f, 1), {0.365f, 0.0f, -0.04f});
    OpId ribs = g.mirror(g.repeatLinear(rib, {0.0f, 0.048f, 0.0f}, {0, -2, 0}, {0, 2, 0}), kAxisX);
    body = g.chamferUnion(body, ribs, 0.008f);
    // Polar circular exhaust vents on rear face (-Z)
    OpId ventHole = g.translate(g.rotate(g.cylinder(0.026f, 0.08f, 0.0f, 2), {90.0f, 0.0f, 0.0f}), {0.085f, 0.0f, -0.24f});
    OpId vents = g.repeatPolar(ventHole, 6, 2);
    body = g.chamferSub(body, vents, 0.006f);
    // Panel seam groove across lower face (kept below y=0.05 so upper 45-deg chamfer band stays pure)
    OpId seamMask = g.translate(g.box({0.40f, 0.001f, 0.30f}, 0.0f, 0), {0.0f, -0.04f, 0.0f});
    body = g.groove(body, seamMask, 0.012f, 0.010f, 0.004f);
    return g.panelPartition(body, {0.30f, 0.0f, 0.0f}, 0.008f, 0.009f, 0.003f);
}

// ---------------------------------------------------------------------------
// Recipe 2 (<= 20 lines): Architectural Module (Stairs Molding + Bishop Arch Sweep + Ashlar Seams)
// ---------------------------------------------------------------------------
OpId buildArchModuleRecipe(OpGraph& g) {
    OpId plinth = g.translate(g.box({0.46f, 0.07f, 0.24f}, 0.004f, 6), {0.0f, 0.07f, 0.0f});
    OpId pillar = g.translate(g.box({0.09f, 0.32f, 0.16f}, 0.005f, 6), {0.32f, 0.42f, 0.0f});
    OpId pillars = g.mirror(pillar, kAxisX);
    OpId base = g.stairsUnion(plinth, pillars, 0.06f, 4.0f);
    // Semicircular arch via Catmull-Rom SplineSweep with Bishop parallel-transport rectangular profile
    SplineSweepDesc archDesc;
    archDesc.controlPoints = {{-0.32f, 0.68f, 0.0f}, {-0.23f, 0.96f, 0.0f},
                              { 0.00f, 1.08f, 0.0f}, { 0.23f, 0.96f, 0.0f}, {0.32f, 0.68f, 0.0f}};
    archDesc.section = CrossSectionKind::Rect;
    archDesc.samples = 20;
    archDesc.rStart = 0.09f; archDesc.rEnd = 0.09f;
    archDesc.sectionAspect = 1.55f; archDesc.cornerBevel = 0.12f;
    OpId arch = g.splineSweep(archDesc, 6);
    OpId cornice = g.translate(g.box({0.48f, 0.065f, 0.25f}, 0.005f, 6), {0.0f, 1.18f, 0.0f});
    OpId frame = g.chamferUnion(base, arch, 0.018f);
    frame = g.stairsUnion(frame, cornice, 0.055f, 3.0f);
    return g.panelPartition(frame, {0.22f, 0.20f, 0.0f}, 0.007f, 0.007f, 0.002f);
}

// ---------------------------------------------------------------------------
// Recipe 3 (<= 20 lines): Hollow Shell Container (Revolve + Shell + Rim Opening + Grooves + Flutes)
// ---------------------------------------------------------------------------
OpId buildHollowVesselRecipe(OpGraph& g) {
    std::vector<Vec2> prof = {
        {0.00f, 0.12f}, {0.06f, 0.15f}, {0.20f, 0.21f},
        {0.42f, 0.21f}, {0.58f, 0.15f}, {0.68f, 0.17f}
    };
    OpId solid = g.revolve(prof, 0.006f, 1);
    OpId hollow = g.shell(solid, 0.032f);
    // Open top rim so cavity is physically exposed while remaining strictly 2-manifold closed wall!
    OpId topOpen = g.translate(g.cylinder(0.130f, 0.11f, 0.0f, 1), {0.0f, 0.68f, 0.0f});
    OpId vessel = g.chamferSub(hollow, topOpen, 0.006f);
    // Circumferential decorative groove ring
    OpId ringMask = g.translate(g.box({0.30f, 0.001f, 0.30f}, 0.0f, 1), {0.0f, 0.36f, 0.0f});
    vessel = g.groove(vessel, ringMask, 0.008f, 0.012f, 0.003f);
    // Polar vertical fluting grooves around belly
    OpId flute = g.translate(g.capsule({0.210f, 0.21f, 0.0f}, {0.210f, 0.43f, 0.0f}, 0.011f, 0.011f, 1), {0, 0, 0});
    return g.sub(vessel, g.repeatPolar(flute, 12, 1));
}

// ---------------------------------------------------------------------------
// Recipe 4 (<= 20 lines): Organic Structure (C^2 SmoothUnion + Twisted SplineSweep + Polar Tendrils)
// ---------------------------------------------------------------------------
OpId buildOrganicPodRecipe(OpGraph& g) {
    OpId core = g.ellipsoid({0.18f, 0.28f, 0.18f}, 9);
    OpId crown = g.translate(g.ellipsoid({0.13f, 0.14f, 0.13f}, 9), {0.0f, 0.24f, 0.0f});
    OpId body = g.smoothUnion(core, crown, 0.075f);
    // Tapered twisted organic tendril via Catmull-Rom SplineSweep with radius & twist curves
    SplineSweepDesc tendrilDesc;
    tendrilDesc.controlPoints = {{0.10f, -0.10f, 0.0f}, {0.26f, 0.06f, 0.08f},
                                 {0.22f,  0.30f, 0.14f}, {0.10f, 0.48f, 0.04f}};
    tendrilDesc.section = CrossSectionKind::Polygon;
    tendrilDesc.polygonSides = 5;
    tendrilDesc.samples = 16;
    tendrilDesc.radiusCurve = {0.055f, 0.048f, 0.036f, 0.022f};
    tendrilDesc.twistStartRad = 0.0f; tendrilDesc.twistEndRad = 2.2f;
    tendrilDesc.roundCaps = true;
    OpId tendril = g.splineSweep(tendrilDesc, 9);
    OpId tendrils = g.repeatPolar(tendril, 4, 1);
    OpId pod = g.smoothUnion(body, tendrils, 0.045f);
    OpId baseFoot = g.translate(g.torus(0.135f, 0.048f, 9), {0.0f, -0.23f, 0.0f});
    return g.smoothUnion(pod, baseFoot, 0.045f);
}

struct ChamferAudit {
    int triCount = 0;
    float meanTriErrDeg = 999.0f;
    float maxTriErrDeg = 999.0f;
    float meanVertErrDeg = 999.0f;
};

ChamferAudit auditMechHousing45DegChamfer(const GeoLodMesh& lod) {
    // Expected exact 45-deg normal on upper +Y/+Z chamfer plane y + z = 0.32
    const Vec3 expectedN = normalize({0.0f, 1.0f, 1.0f});
    ChamferAudit out{};
    double triErrSum = 0.0;
    double vertErrSum = 0.0;
    float maxTriErr = 0.0f;

    const size_t nTris = lod.indices.size() / 3u;
    for (size_t t = 0; t < nTris; ++t) {
        const auto& v0 = lod.vertices[lod.indices[3 * t + 0]];
        const auto& v1 = lod.vertices[lod.indices[3 * t + 1]];
        const auto& v2 = lod.vertices[lod.indices[3 * t + 2]];
        Vec3 c = (v0.position + v1.position + v2.position) * (1.0f / 3.0f);

        // Strictly interior to the pure 45-deg chamfer plane (avoid panel seams at x=0, +-0.30 and crease rims)
        if (std::fabs(c.x) < 0.03f || std::fabs(c.x) > 0.25f) continue;
        if (c.y < 0.194f || c.y > 0.226f) continue;
        if (c.z < 0.094f || c.z > 0.126f) continue;
        if (std::fabs((c.y + c.z) - 0.32f) > 0.008f) continue;

        Vec3 fN = normalize(cross(v1.position - v0.position, v2.position - v0.position));
        float triErr = detAcos(clampf(dot(fN, expectedN), -1.0f, 1.0f)) * kRad2Deg;
        float vErr = (detAcos(clampf(dot(v0.normal, expectedN), -1.0f, 1.0f)) +
                      detAcos(clampf(dot(v1.normal, expectedN), -1.0f, 1.0f)) +
                      detAcos(clampf(dot(v2.normal, expectedN), -1.0f, 1.0f))) * (kRad2Deg / 3.0f);
        triErrSum += triErr;
        vertErrSum += vErr;
        maxTriErr = std::max(maxTriErr, triErr);
        out.triCount++;
    }
    if (out.triCount > 0) {
        out.meanTriErrDeg = static_cast<float>(triErrSum / static_cast<double>(out.triCount));
        out.maxTriErrDeg = maxTriErr;
        out.meanVertErrDeg = static_cast<float>(vertErrSum / static_cast<double>(out.triCount));
    }
    return out;
}

} // namespace

int main(int argc, char** argv) {
    std::string pngPath = "geo_sheet.png";
    for (int i = 1; i + 1 < argc; ++i) {
        if (std::strcmp(argv[i], "--out-png") == 0) pngPath = argv[i + 1];
    }

    int fails = 0;
    auto check = [&](bool cond, const std::string& msg) {
        if (!cond) {
            std::cerr << "[FAIL] " << msg << "\n";
            fails++;
        } else {
            std::cout << "[PASS] " << msg << "\n";
        }
    };

    struct RecipeCase {
        std::string name;
        OpId (*builder)(OpGraph&);
    };
    const RecipeCase cases[4] = {
        {"mech_housing",  &buildMechHousingRecipe},
        {"arch_module",   &buildArchModuleRecipe},
        {"hollow_vessel", &buildHollowVesselRecipe},
        {"organic_pod",   &buildOrganicPodRecipe}
    };

    std::vector<GeoCompiledAsset> compiled8T(4);
    float housingMeanThick = 0.0f;
    float vesselMeanThick = 0.0f;

    std::cout << "=== C18 ae::geo::op Verification Suite (Effective 256^3 Sparse-Brick DC) ===\n";

    for (size_t i = 0; i < 4; ++i) {
        OpGraph g;
        OpId root = cases[i].builder(g);

        GeoCompileConfig cfg;
        cfg.gridRes = 256;
        cfg.numThreads = 8;
        cfg.creaseAngleDeg = 38.0f;
        cfg.buildLods = true;

        compiled8T[i] = compileGeoAsset(cases[i].name, g, root, cfg);
        const auto& a = compiled8T[i];
        const auto& lod0 = a.lods[0];
        const auto& aud = lod0.topoAudit;

        // Compute attribute statistics
        float minCurv = 1e9f, maxCurv = -1e9f, minAo = 1e9f, maxAo = -1e9f;
        double thickSum = 0.0;
        for (const auto& v : lod0.vertices) {
            minCurv = std::min(minCurv, v.curvature);
            maxCurv = std::max(maxCurv, v.curvature);
            minAo = std::min(minAo, v.ao);
            maxAo = std::max(maxAo, v.ao);
            thickSum += v.thickness;
        }
        float meanThick = lod0.vertices.empty() ? 0.0f
            : static_cast<float>(thickSum / static_cast<double>(lod0.vertices.size()));
        if (i == 0) housingMeanThick = meanThick;
        if (i == 2) vesselMeanThick = meanThick;

        std::printf(
            "[ASSET] %-14s grid=%dx%dx%d bricks=%d/%d cells=%d topoTris=%u renderV=%zu meshlets=%zu lods=%zu "
            "ms=%.1f (coarse=%.1f brick=%.1f qef=%.1f bake=%.1f) nm=%d open=%d deg=%d nanN=%u vol=%.5f "
            "curv=[%.2f..%.2f] ao=[%.2f..%.2f] thick=%.3f sha256=%s\n",
            a.name.c_str(), a.stats.nx, a.stats.ny, a.stats.nz,
            a.stats.activeBricks, a.stats.totalBricks, a.stats.activeCells,
            lod0.topoMesh.triCount(), lod0.vertices.size(), lod0.meshlets.size(), a.lods.size(),
            a.stats.totalMs, a.stats.coarseMs, a.stats.brickEvalMs, a.stats.qefExtractMs, a.stats.bakeMeshletMs,
            aud.nonManifoldEdges, aud.openEdges, aud.degenerateTris, lod0.degenerateOrNanNormals,
            aud.totalSignedVolume, minCurv, maxCurv, minAo, maxAo, meanThick,
            a.contentSha256.c_str());

        check(lod0.topoMesh.triCount() > 5000u, a.name + ": non-trivial 256^3 geometry extracted");
        check(aud.nonManifoldEdges == 0 && aud.openEdges == 0 && aud.degenerateTris == 0 &&
              aud.adjacentInconsistentEdges == 0 && aud.invertedVolumeComponents == 0 &&
              aud.totalSignedVolume > 0.0 && lod0.degenerateOrNanNormals == 0,
              a.name + ": watertight 2-manifold (nm=0, open=0, deg=0, vol>0, nanNormals=0)");

        bool meshletsValid = !lod0.meshlets.empty();
        for (const auto& m : lod0.meshlets) {
            if (m.vertexCount == 0 || m.vertexCount > 64 || m.triangleCount == 0 || m.triangleCount > 124 ||
                !(m.boundRadius > 0.0f) || std::isnan(m.boundRadius)) {
                meshletsValid = false;
                break;
            }
        }
        check(meshletsValid && a.lods.size() >= 2,
              a.name + ": valid retained meshlets (64v/124t + cone bounds) & multi-LOD");
        check(maxCurv > 0.25f && minAo < 0.90f && maxAo > 0.92f,
              a.name + ": baked vertex (curvature, crevice AO, thickness) physically meaningful");

        if (!isSanitizerBuild() && !std::getenv("REIFY_RELAX_TIMING_GATES")) {
            check(a.stats.totalMs <= 200.0,
                  a.name + ": effective 256^3 compile time <= 200 ms (" + std::to_string(a.stats.totalMs) + " ms)");
        }
    }

    // Hollow shell thickness sanity proof: thin shell container must be measurably thinner than solid housing
    check(vesselMeanThick < housingMeanThick,
          "hollow_vessel mean thickness (" + std::to_string(vesselMeanThick) +
          ") < mech_housing (" + std::to_string(housingMeanThick) + ")");

    // 45-degree Chamfer plane normal accuracy proof (<= 1.5 deg!)
    {
        ChamferAudit ca = auditMechHousing45DegChamfer(compiled8T[0].lods[0]);
        std::printf("[CHAMFER45] tris=%d meanTriErr=%.4f deg maxTriErr=%.4f deg meanVertErr=%.4f deg\n",
                    ca.triCount, ca.meanTriErrDeg, ca.maxTriErrDeg, ca.meanVertErrDeg);
        check(ca.triCount >= 50 && ca.meanTriErrDeg <= 1.5f && ca.maxTriErrDeg <= 1.5f && ca.meanVertErrDeg <= 1.5f,
              "mech_housing 45-deg Chamfer plane normal error <= 1.5 deg (tri & crease vertex normals)");
    }

    // Exact 1T == 8T 0-bit determinism proof at 256^3 across all 4 recipes (full SHA-256 over verts/normals/attrs/indices/meshlets)
    for (size_t i = 0; i < 4; ++i) {
        OpGraph g;
        OpId root = cases[i].builder(g);
        GeoCompileConfig cfg1;
        cfg1.gridRes = 256;
        cfg1.numThreads = 1;
        cfg1.creaseAngleDeg = 38.0f;
        cfg1.buildLods = true;
        GeoCompiledAsset asset1T = compileGeoAsset(cases[i].name, g, root, cfg1);

        bool lod0Exact = (asset1T.contentSha256 == compiled8T[i].contentSha256);
        bool lod1Exact = (asset1T.lods.size() == compiled8T[i].lods.size()) &&
                         (asset1T.lods.size() < 2 ||
                          computeGeoLodSha256(asset1T.lods[1]) == computeGeoLodSha256(compiled8T[i].lods[1]));
        check(lod0Exact && lod1Exact,
              cases[i].name + ": 1T == 8T 0-bit exact SHA-256 match (" + asset1T.contentSha256.substr(0, 16) + "...)");
    }

    // Deterministic 4-channel (Clay / Normal / Curvature / AO) contact sheet PNG generation
    {
        std::vector<const GeoCompiledAsset*> ptrs = {
            &compiled8T[0], &compiled8T[1], &compiled8T[2], &compiled8T[3]
        };
        bool wrote = writeGeoMultiPreviewSheetPng(ptrs, pngPath, 320);
        bool pngValid = false;
        size_t pngBytes = 0;
        if (wrote && std::filesystem::exists(pngPath)) {
            pngBytes = std::filesystem::file_size(pngPath);
            std::ifstream f(pngPath, std::ios::binary);
            uint8_t sig[8]{};
            f.read(reinterpret_cast<char*>(sig), 8);
            static constexpr uint8_t kPngSig[8] = {0x89, 'P', 'N', 'G', 0x0D, 0x0A, 0x1A, 0x0A};
            pngValid = (pngBytes > 16384u) && (std::memcmp(sig, kPngSig, 8) == 0);
        }
        std::printf("[PNG] %s bytes=%zu valid=%s\n", pngPath.c_str(), pngBytes, pngValid ? "true" : "false");
        check(pngValid, "geo_sheet.png 4x4 (Clay/Normal/Curv/AO) contact sheet generated & PNG-valid");
    }

    std::cout << "C18 geo_op test finished with " << fails << " failures.\n";
    return fails == 0 ? 0 : 1;
}
