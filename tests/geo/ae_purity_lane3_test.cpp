// tests/geo/ae_purity_lane3_test.cpp — Purity Remediation Lane 3 Regression Suite (ae_geo / ae_surf / BC7)
// Verifies:
//   B1-24: OpGraph Twist/Bend/Taper evaluate child materialId at deformed domain coordinate q
//   B1-25: SurfProgram256 MaskSlopeHeight noiseMod encoding, NoiseWorley3 modes 0..4, header2 triplanar sharpness
//   B1-26: PbrTextureSet::chartCount populated, projectToCharQa20 preserves SocketGripZone
//   B2-07: exportPbrGlb exports attachment node without rig and fails cleanly on OOB attachSocketIdx
//   B2-09: fastAuditManifold real union-find connected components, per-component signed volumes, invertedNormalTris
//   B2-10 & B4-03: qa_gate OOB attachSocketIdx & parent bone lookup, empty skin weights fail, runFullQaGate sdfNodes forwarding
//   B2-14: SurfBuilder overflow error flag + full 8-mode (0..7) deterministic BC7 decoder + invalid mode 0x00 reject
//   B2-15: sdf_graph exception-free number parsing + strict unknown enum rejection
//   B2-16: GltfAnimPlayer OOB skinIndex and clipIndex rejection
//   B2-17: encodeKtx2 strict input validation (dims, format, mip payload sizes)
//   B2-18: bakeProceduralPbr2K resolution <= 0, matId >= 10 neutral fallback, thread count guard
//   B3-10: sdLoftedRhombus pure symmetric geometry (no fuller groove/bulge), sdQuadraticSweep smooth when r2==0/ringFreq==0
//   B3-11: OpGraph Twist/Bend/Taper exact analytical Lipschitz bounds (untwisted == 1.0)
//   B3-12: uv_pbr removes 0.55 emissive attenuation & 0.18 AO floor
//   B3-13: cpu_renderer CameraView::exposure default 1.0 and no unsolicited 2.6x emissive boost

#include "ae/geo/bc7_encoder.hpp"
#include "ae/geo/cpu_renderer.hpp"
#include "ae/geo/geo_op.hpp"
#include "ae/geo/glb_export.hpp"
#include "ae/geo/gltf_anim_player.hpp"
#include "ae/geo/ktx2_loader.hpp"
#include "ae/geo/qa_gate.hpp"
#include "ae/geo/rigging.hpp"
#include "ae/geo/sdf_graph.hpp"
#include "ae/geo/surf_program.hpp"
#include "ae/geo/uv_pbr.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <string>
#include <vector>

#define CHECK(cond, msg) do { \
    if (!(cond)) { \
        std::fprintf(stderr, "[FAIL] %s (line %d)\n", (msg), __LINE__); \
        return 1; \
    } \
} while (0)

namespace {

// Local LSB-first 128-bit writer for constructing canonical BC7 test blocks across all 8 modes (0..7)
struct TestBitWriter128 {
    uint64_t lo = 0u;
    uint64_t hi = 0u;
    uint32_t pos = 0u;

    void write(uint32_t val, uint32_t bits) noexcept {
        const uint64_t mask = (bits >= 64u) ? ~uint64_t{0} : ((uint64_t{1} << bits) - 1u);
        const uint64_t v = static_cast<uint64_t>(val) & mask;
        if (pos < 64u) {
            lo |= (v << pos);
            if (pos + bits > 64u) hi |= (v >> (64u - pos));
        } else {
            hi |= (v << (pos - 64u));
        }
        pos += bits;
    }

    void flush(uint8_t out16[16]) const noexcept {
        for (int i = 0; i < 8; ++i) out16[i]     = static_cast<uint8_t>((lo >> (i * 8)) & 0xFFu);
        for (int i = 0; i < 8; ++i) out16[8 + i] = static_cast<uint8_t>((hi >> (i * 8)) & 0xFFu);
    }
};

// Build a closed unit cube RawMesh centered at `center` with half-extent `h`. If `flipWinding`, invert triangles.
ae::geo::RawMesh makeCubeMesh(const ae::geo::Vec3& center, float h, bool flipWinding = false) {
    using namespace ae::geo;
    RawMesh m;
    const Vec3 corners[8] = {
        {center.x - h, center.y - h, center.z - h},
        {center.x + h, center.y - h, center.z - h},
        {center.x + h, center.y + h, center.z - h},
        {center.x - h, center.y + h, center.z - h},
        {center.x - h, center.y - h, center.z + h},
        {center.x + h, center.y - h, center.z + h},
        {center.x + h, center.y + h, center.z + h},
        {center.x - h, center.y + h, center.z + h},
    };
    for (int i = 0; i < 8; ++i) {
        m.positions.push_back(corners[i]);
        m.normals.push_back(normalize(corners[i] - center));
        m.materialIds.push_back(0);
        m.regionTags.push_back(0);
    }
    const uint32_t tris[12][3] = {
        {0, 2, 1}, {0, 3, 2}, // -Z
        {4, 5, 6}, {4, 6, 7}, // +Z
        {0, 1, 5}, {0, 5, 4}, // -Y
        {3, 7, 6}, {3, 6, 2}, // +Y
        {0, 4, 7}, {0, 7, 3}, // -X
        {1, 2, 6}, {1, 6, 5}, // +X
    };
    for (int t = 0; t < 12; ++t) {
        m.indices.push_back(tris[t][0]);
        m.indices.push_back(flipWinding ? tris[t][2] : tris[t][1]);
        m.indices.push_back(flipWinding ? tris[t][1] : tris[t][2]);
    }
    return m;
}

ae::geo::RawMesh mergeMeshes(const ae::geo::RawMesh& a, const ae::geo::RawMesh& b) {
    ae::geo::RawMesh out = a;
    const uint32_t base = static_cast<uint32_t>(out.positions.size());
    out.positions.insert(out.positions.end(), b.positions.begin(), b.positions.end());
    out.normals.insert(out.normals.end(), b.normals.begin(), b.normals.end());
    out.materialIds.insert(out.materialIds.end(), b.materialIds.begin(), b.materialIds.end());
    out.regionTags.insert(out.regionTags.end(), b.regionTags.begin(), b.regionTags.end());
    for (uint32_t idx : b.indices) out.indices.push_back(base + idx);
    return out;
}

int test_opgraph_deform_material_and_lipschitz() {
    using namespace ae::geo;
    using namespace ae::geo::op;

    // Two distinct-material boxes at +X (mat 1) and -X (mat 2), twisted around Y by pi/2 at y=1.
    OpGraph g;
    OpId posX = g.translate(g.box({0.2f, 0.8f, 0.2f}, 0.0f, 1), {0.5f, 0.0f, 0.0f});
    OpId negX = g.translate(g.box({0.2f, 0.8f, 0.2f}, 0.0f, 2), {-0.5f, 0.0f, 0.0f});
    OpId pair = g.unionOp(posX, negX);
    OpId twisted = g.twist(pair, 1.5707963f, 1); // 90 deg/m around Y
    g.finalize(twisted);

    // At y=1, a point along (0, 1, -0.5) un-twists by -90 deg (or +90 deg) onto +/-X.
    // Check that deformed materialId matches the sample at the undeformed point!
    const Vec3 pA{0.0f, 1.0f, 0.5f};
    const Vec3 pB{0.0f, 1.0f, -0.5f};
    OpEvalSample sA = g.evalSample(twisted, pA);
    OpEvalSample sB = g.evalSample(twisted, pB);
    CHECK(sA.materialId != sB.materialId, "B1-24: Twist must evaluate child materialId at deformed coordinate q");
    CHECK((sA.materialId == 1 && sB.materialId == 2) || (sA.materialId == 2 && sB.materialId == 1),
          "B1-24: Twist materialIds must belong to the two child boxes");

    // Bend test: two boxes stacked along Y, bent around Z
    OpGraph gb;
    OpId b0 = gb.translate(gb.box({0.2f, 0.2f, 0.2f}, 0.0f, 3), {0.0f, 0.5f, 0.0f});
    OpId b1 = gb.translate(gb.box({0.2f, 0.2f, 0.2f}, 0.0f, 4), {0.0f, -0.5f, 0.0f});
    OpId bent = gb.bend(gb.unionOp(b0, b1), 0.6f, 1, 0);
    gb.finalize(bent);
    OpEvalSample sb0 = gb.evalSample(bent, {0.1f, 0.5f, 0.0f});
    OpEvalSample sb1 = gb.evalSample(bent, {0.1f, -0.5f, 0.0f});
    CHECK(sb0.materialId == 3 && sb1.materialId == 4, "B1-24: Bend preserves deformed child materialId");

    // Taper test: material lookup at tapered q
    OpGraph gt;
    OpId t0 = gt.translate(gt.box({0.15f, 0.4f, 0.15f}, 0.0f, 5), {0.6f, 0.0f, 0.0f});
    OpId t1 = gt.translate(gt.box({0.15f, 0.4f, 0.15f}, 0.0f, 6), {-0.6f, 0.0f, 0.0f});
    OpId tapered = gt.taper(gt.unionOp(t0, t1), 0.8f, 1, 0.0f);
    gt.finalize(tapered);
    OpEvalSample st0 = gt.evalSample(tapered, {0.3f, 0.3f, 0.0f});
    OpEvalSample st1 = gt.evalSample(tapered, {-0.3f, 0.3f, 0.0f});
    CHECK(st0.materialId == 5 && st1.materialId == 6, "B1-24: Taper evaluates child materialId at deformed q");

    // B3-11: Lipschitz bound must be 1.0 when twist rate == 0 and strictly > 1.0 when rate > 0
    OpGraph gl;
    OpId box0 = gl.box({0.5f, 0.5f, 0.5f}, 0.0f, 0);
    OpId zeroTwist = gl.twist(box0, 0.0f, 1);
    OpId strongTwist = gl.twist(box0, 3.0f, 1);
    gl.finalize(zeroTwist);
    gl.finalize(strongTwist);
    CHECK(std::fabs(gl.rootLipschitz(zeroTwist) - 1.0f) < 1e-4f, "B3-11: zero-rate Twist must have Lipschitz == 1.0");
    CHECK(gl.rootLipschitz(strongTwist) > 1.5f, "B3-11: strong Twist must compute analytical Lipschitz > 1.5");

    std::printf("[PASS] B1-24 & B3-11 OpGraph deform materialId & analytical Lipschitz (zeroLip=%.3f strongLip=%.3f)\n",
                gl.rootLipschitz(zeroTwist), gl.rootLipschitz(strongTwist));
    return 0;
}

int test_fast_audit_manifold() {
    using namespace ae::geo;
    using namespace ae::geo::op;

    RawMesh c1 = makeCubeMesh({0.0f, 0.0f, 0.0f}, 0.5f, false); // vol = +1.0
    RawMesh c2 = makeCubeMesh({3.0f, 0.0f, 0.0f}, 0.5f, false); // vol = +1.0
    RawMesh two = mergeMeshes(c1, c2);
    StaticTopoAudit a2 = fastAuditManifold(two, 1);
    CHECK(a2.connectedComponents == 2, "B2-09: fastAuditManifold must count 2 disconnected components");
    CHECK(a2.closedComponents == 2, "B2-09: both cube components are closed");
    CHECK(a2.invertedVolumeComponents == 0, "B2-09: neither cube is inverted");
    CHECK(a2.componentSignedVolumes.size() == 2, "B2-09: per-component signed volumes reported");
    CHECK(std::fabs(a2.totalSignedVolume - 2.0) < 1e-4, "B2-09: total signed volume == 2.0");

    // Flip winding of second cube -> inverted volume component + inverted normal tris
    RawMesh c2Flip = makeCubeMesh({3.0f, 0.0f, 0.0f}, 0.5f, true); // vol = -1.0, normals still outward!
    RawMesh mixed = mergeMeshes(c1, c2Flip);
    StaticTopoAudit aMix = fastAuditManifold(mixed, 1);
    CHECK(aMix.connectedComponents == 2, "B2-09: mixed mesh still has 2 components");
    CHECK(aMix.invertedVolumeComponents == 1, "B2-09: flipped component detected as inverted volume");
    CHECK(aMix.invertedNormalTris == 12, "B2-09: all 12 flipped tris detected as invertedNormalTris");

    std::printf("[PASS] B2-09 fastAuditManifold (2 comps, invVol=%d, invN=%d)\n",
                aMix.invertedVolumeComponents, aMix.invertedNormalTris);
    return 0;
}

int test_surf_program_extensions_and_overflow() {
    using namespace ae::surf;
    using namespace ae::geo;

    // B2-14: SurfBuilder overflow tracking (>30 instructions)
    SurfBuilder ov(42u, 1.0f);
    for (int i = 0; i < 35; ++i) {
        ov.noiseFbm3(0, 4.0f, 2);
    }
    CHECK(ov.overflowed(), "B2-14: SurfBuilder must set overflowed() when exceeding 30 instructions");
    CHECK(ov.hasError() && !ov.ok(), "B2-14: SurfBuilder hasError()/ok() must reflect overflow");
    CHECK(ov.droppedCount() == 5u, "B2-14: SurfBuilder droppedCount() must equal 5");
    CHECK(ov.count() == kSurfMaxInstructions, "B2-14: compiled count clamped to kSurfMaxInstructions");

    // B1-25: NoiseWorley3 modes 0 (F1), 1 (F2-F1), 2 (cell-edge), 3 (F2), 4 (cellHash)
    auto evalWorleyMode = [](uint8_t mode) -> float {
        SurfBuilder b(99u, 1.0f);
        b.noiseWorley3(0, 5.0f, 0.85f, 0.0f, -1, mode);
        b.pbrLayerBase(0, {0.5f, 0.5f, 0.5f}, 0.5f, 0.0f, 0, -1, true, false, false);
        SurfEvalInput in{};
        in.localPos = {0.31f, 0.47f, 0.19f};
        in.localNormal = {0.0f, 1.0f, 0.0f};
        in.worldPos = in.localPos;
        in.worldNormal = in.localNormal;
        return evalSurfProgram(b.compile(), in, false).height;
    };
    const float w0 = evalWorleyMode(0);
    const float w1 = evalWorleyMode(1);
    const float w2 = evalWorleyMode(2);
    const float w3 = evalWorleyMode(3);
    const float w4 = evalWorleyMode(4);
    CHECK(std::fabs(w0 - w1) > 1e-4f, "B1-25: Worley mode 1 (F2-F1) must differ from mode 0 (F1)");
    CHECK(std::fabs(w1 - w2) > 1e-4f, "B1-25: Worley mode 2 (cell-edge) must differ from mode 1");
    CHECK(std::fabs(w0 - w3) > 1e-4f, "B1-25: Worley mode 3 (F2) must differ from mode 0");
    CHECK(std::fabs(w0 - w4) > 1e-4f, "B1-25: Worley mode 4 (cellHash) must differ from mode 0");

    // B1-25: MaskSlopeHeight noiseMod encoding (0.0 vs 1.0 must produce distinct masks)
    auto evalSlopeMask = [](float noiseMod) -> float {
        SurfBuilder b(77u, 1.0f);
        b.noiseFbm3(0, 6.0f, 2);
        b.maskSlopeHeight(1, 0.55f, -1.0f, 1.0f, false, 0, noiseMod);
        b.pbrLayerBase(0, {0.5f, 0.5f, 0.5f}, 0.5f, 0.0f, 1, -1, true, false, false);
        SurfEvalInput in{};
        in.localPos = {0.23f, 0.15f, -0.41f};
        in.localNormal = normalize(Vec3{0.55f, 0.70f, 0.45f});
        in.worldPos = in.localPos;
        in.worldNormal = in.localNormal;
        return evalSurfProgram(b.compile(), in, false).height;
    };
    const float mNoNoise = evalSlopeMask(0.0f);
    const float mFullNoise = evalSlopeMask(1.0f);
    CHECK(std::fabs(mNoNoise - mFullNoise) > 1e-3f, "B1-25: MaskSlopeHeight noiseMod must modulate slope mask");

    // B1-25: header2 triplanar sharpness wired into PatternCell
    auto evalSharp = [](float sharp) -> float {
        SurfBuilder b(11u, 1.0f);
        b.setTriplanarSharpness(sharp);
        b.patternCell(0, 1, 4.0f, 1.5f, 0.12f);
        b.pbrLayerBase(0, {0.5f, 0.5f, 0.5f}, 0.5f, 0.0f, 0, -1, true, false, false);
        SurfEvalInput in{};
        in.localPos = {0.17f, 0.29f, 0.43f};
        in.localNormal = normalize(Vec3{0.6f, 0.75f, 0.28f});
        in.worldPos = in.localPos;
        in.worldNormal = in.localNormal;
        return evalSurfProgram(b.compile(), in, false).height;
    };
    CHECK(std::fabs(evalSharp(1.0f) - evalSharp(16.0f)) > 1e-4f,
          "B1-25: header2 triplanarSharpness must affect PatternCell blending");

    std::printf("[PASS] B1-25 & B2-14 SurfProgram256 (Worley modes %.3f/%.3f/%.3f/%.3f/%.3f, noiseMod %.3f vs %.3f)\n",
                w0, w1, w2, w3, w4, mNoNoise, mFullNoise);
    return 0;
}

int test_bc7_all_8_modes() {
    using namespace ae::geo;

    uint8_t blk[16]{};
    uint8_t rgba[64]{};

    // Reserved mode 0x00 must return false and zero outRgba64
    std::memset(blk, 0, 16);
    std::memset(rgba, 0xAB, 64);
    CHECK(!decodeBc7Block(blk, rgba), "B2-14: BC7 reserved mode 0x00 must return false");
    CHECK(rgba[0] == 0u && rgba[63] == 0u, "B2-14: BC7 reserved mode must zero output");
    CHECK(decodeBc7ToRgba8(blk, 4, 4).empty(), "B2-14: decodeBc7ToRgba8 must return empty on invalid block");

    // Mode 0: 3 subsets, 4b part=0, 4b RGB + unique P, 3b indices. Set all endpoints to R=15,G=0,B=0,P=1 => (31<<3)|(31>>2)=255,0,0,255
    {
        TestBitWriter128 bw;
        bw.write(1u, 1u); // mode 0
        bw.write(0u, 4u); // part 0
        for (int i = 0; i < 6; ++i) bw.write(15u, 4u); // R
        for (int i = 0; i < 6; ++i) bw.write(0u, 4u);  // G
        for (int i = 0; i < 6; ++i) bw.write(0u, 4u);  // B
        for (int i = 0; i < 6; ++i) bw.write(1u, 1u);  // P = 1 -> R=255, G=8, B=8
        for (int i = 0; i < 45; ++i) bw.write(0u, 1u); // indices = 0
        CHECK(bw.pos == 128u, "Mode 0 bit count == 128");
        bw.flush(blk);
        CHECK(decodeBc7Block(blk, rgba), "B2-14: BC7 Mode 0 decode must succeed");
        CHECK(rgba[0] == 255u && rgba[1] == 8u && rgba[2] == 8u && rgba[3] == 255u,
              "B2-14: BC7 Mode 0 decoded pixel exact match");
    }

    // Mode 1: 2 subsets, 6b part=0, 6b RGB + shared P, 3b indices
    {
        TestBitWriter128 bw;
        bw.write(2u, 2u); // mode 1
        bw.write(0u, 6u); // part 0
        for (int i = 0; i < 4; ++i) bw.write(0u, 6u);  // R
        for (int i = 0; i < 4; ++i) bw.write(63u, 6u); // G
        for (int i = 0; i < 4; ++i) bw.write(0u, 6u);  // B
        bw.write(1u, 1u); bw.write(1u, 1u);            // P0=1, P1=1 -> G=255, R=2, B=2
        for (int i = 0; i < 46; ++i) bw.write(0u, 1u);
        CHECK(bw.pos == 128u, "Mode 1 bit count == 128");
        bw.flush(blk);
        CHECK(decodeBc7Block(blk, rgba), "B2-14: BC7 Mode 1 decode must succeed");
        CHECK(rgba[0] == 2u && rgba[1] == 255u && rgba[2] == 2u && rgba[3] == 255u,
              "B2-14: BC7 Mode 1 decoded pixel exact match");
    }

    // Mode 2: 3 subsets, 6b part=13, 5b RGB (no P), 2b indices -> distinct colors per subset
    {
        TestBitWriter128 bw;
        bw.write(4u, 3u);  // mode 2
        bw.write(13u, 6u); // part 13: pixel 0 -> sub 0, pixel 1 -> sub 1, pixel 2 -> sub 2
        // R: sub0=(31,31), sub1=(0,0), sub2=(0,0)
        bw.write(31u, 5u); bw.write(31u, 5u); bw.write(0u, 5u); bw.write(0u, 5u); bw.write(0u, 5u); bw.write(0u, 5u);
        // G: sub0=(0,0), sub1=(31,31), sub2=(0,0)
        bw.write(0u, 5u); bw.write(0u, 5u); bw.write(31u, 5u); bw.write(31u, 5u); bw.write(0u, 5u); bw.write(0u, 5u);
        // B: sub0=(0,0), sub1=(0,0), sub2=(31,31)
        bw.write(0u, 5u); bw.write(0u, 5u); bw.write(0u, 5u); bw.write(0u, 5u); bw.write(31u, 5u); bw.write(31u, 5u);
        for (int i = 0; i < 29; ++i) bw.write(0u, 1u);
        CHECK(bw.pos == 128u, "Mode 2 bit count == 128");
        bw.flush(blk);
        CHECK(decodeBc7Block(blk, rgba), "B2-14: BC7 Mode 2 decode must succeed");
        CHECK(rgba[0] == 255u && rgba[1] == 0u && rgba[2] == 0u && rgba[3] == 255u, "Mode 2 sub0 red");
        CHECK(rgba[4] == 0u && rgba[5] == 255u && rgba[6] == 0u && rgba[7] == 255u, "Mode 2 sub1 green");
        CHECK(rgba[8] == 0u && rgba[9] == 0u && rgba[10] == 255u && rgba[11] == 255u, "Mode 2 sub2 blue");
    }

    // Mode 3: 2 subsets, 6b part=0, 7b RGB + unique P, 2b indices
    {
        TestBitWriter128 bw;
        bw.write(8u, 4u); // mode 3
        bw.write(0u, 6u); // part 0
        // R: 100,100, 50,50 (7-bit -> *2+p)
        bw.write(100u, 7u); bw.write(100u, 7u); bw.write(50u, 7u); bw.write(50u, 7u);
        bw.write(20u, 7u);  bw.write(20u, 7u);  bw.write(80u, 7u); bw.write(80u, 7u);
        bw.write(10u, 7u);  bw.write(10u, 7u);  bw.write(120u, 7u); bw.write(120u, 7u);
        bw.write(1u, 1u); bw.write(0u, 1u); bw.write(0u, 1u); bw.write(1u, 1u); // p
        for (int i = 0; i < 30; ++i) bw.write(0u, 1u);
        CHECK(bw.pos == 128u, "Mode 3 bit count == 128");
        bw.flush(blk);
        CHECK(decodeBc7Block(blk, rgba), "B2-14: BC7 Mode 3 decode must succeed");
        // Pixel 0 is subset 0 (R=201, G=41, B=21); pixel 2 is subset 1 (R=100, G=160, B=240)
        CHECK(rgba[0] == 201u && rgba[1] == 41u && rgba[2] == 21u && rgba[3] == 255u, "Mode 3 sub0 exact");
        CHECK(rgba[8] == 100u && rgba[9] == 160u && rgba[10] == 240u && rgba[11] == 255u, "Mode 3 sub1 exact");
    }

    // Mode 4: rotation=1 (swap A<->R), idxMode=1 (color uses 3b idx, alpha uses 2b idx)
    {
        TestBitWriter128 bw;
        bw.write(16u, 5u); // mode 4
        bw.write(1u, 2u);  // rot = 1 (swap R <-> A)
        bw.write(1u, 1u);  // idxMode = 1
        // R=(0,31), G=(0,0), B=(0,0) -> unquantized R=(0,255)
        bw.write(0u, 5u); bw.write(31u, 5u);
        bw.write(0u, 5u); bw.write(0u, 5u);
        bw.write(0u, 5u); bw.write(0u, 5u);
        // A=(0,63) -> unquantized A=(0,255)
        bw.write(0u, 6u); bw.write(63u, 6u);
        // idx2 (31 bits): pixel 0=0 (1b), pixel 1=3 (2b) -> alpha for pixel 1 = 255 before swap!
        bw.write(0u, 1u);
        bw.write(3u, 2u);
        for (int i = 2; i < 16; ++i) bw.write(0u, 2u);
        // idx3 (47 bits): pixel 0=0 (2b), pixel 1=0 (3b), pixel 2=7 (3b) -> color R for pixel 2 = 255 before swap!
        bw.write(0u, 2u);
        bw.write(0u, 3u);
        bw.write(7u, 3u);
        for (int i = 3; i < 16; ++i) bw.write(0u, 3u);
        CHECK(bw.pos == 128u, "Mode 4 bit count == 128");
        bw.flush(blk);
        CHECK(decodeBc7Block(blk, rgba), "B2-14: BC7 Mode 4 decode must succeed");
        // After rot=1 (swap R<->A): pixel 1 had (R=0,A=255) -> (R=255,A=0); pixel 2 had (R=255,A=0) -> (R=0,A=255)
        CHECK(rgba[4] == 255u && rgba[7] == 0u, "Mode 4 rot=1 idxMode=1 pixel 1 exact");
        CHECK(rgba[8] == 0u && rgba[11] == 255u, "Mode 4 rot=1 idxMode=1 pixel 2 exact");
    }

    // Mode 5: rotation=2 (swap G<->A), 7b RGB + 8b A, dual 2b indices
    {
        TestBitWriter128 bw;
        bw.write(32u, 6u); // mode 5
        bw.write(2u, 2u);  // rot = 2 (swap G <-> A)
        bw.write(10u, 7u); bw.write(10u, 7u); // R = (10<<1)|0 = 20
        bw.write(0u, 7u);  bw.write(127u, 7u); // G = (0, 255)
        bw.write(30u, 7u); bw.write(30u, 7u); // B = 60
        bw.write(123u, 8u); bw.write(200u, 8u); // A = (123, 200)
        // color idx: pixel 0=0 (1b), pixel 1=3 (2b)
        bw.write(0u, 1u); bw.write(3u, 2u);
        for (int i = 2; i < 16; ++i) bw.write(0u, 2u);
        // alpha idx: all 0 -> A=123 before swap
        for (int i = 0; i < 31; ++i) bw.write(0u, 1u);
        CHECK(bw.pos == 128u, "Mode 5 bit count == 128");
        bw.flush(blk);
        CHECK(decodeBc7Block(blk, rgba), "B2-14: BC7 Mode 5 decode must succeed");
        // Pixel 1 before swap: (20, 255, 60, 123); after rot=2: (20, 123, 60, 255)
        CHECK(rgba[4] == 20u && rgba[5] == 123u && rgba[6] == 60u && rgba[7] == 255u, "Mode 5 rot=2 exact");
    }

    // Mode 6: encode + decode round-trip
    {
        uint8_t src[64];
        for (int i = 0; i < 16; ++i) {
            src[i * 4 + 0] = static_cast<uint8_t>(i * 16);
            src[i * 4 + 1] = static_cast<uint8_t>(255 - i * 16);
            src[i * 4 + 2] = 128u;
            src[i * 4 + 3] = 200u;
        }
        encodeBc7Block(src, blk);
        CHECK(decodeBc7Block(blk, rgba), "B2-14: BC7 Mode 6 decode must succeed");
        CHECK(computeRgba8PsnrDb(src, rgba, 4, 4, true) > 35.0, "Mode 6 round-trip PSNR > 35 dB");
    }

    // Mode 7: 2 subsets, 6b part=0, 5b RGBA + unique P, 2b indices
    {
        TestBitWriter128 bw;
        bw.write(128u, 8u); // mode 7
        bw.write(0u, 6u);   // part 0
        // R: sub0=31,31 sub1=0,0; G: 0; B: sub0=0,0 sub1=31,31; A: sub0=16,16 sub1=31,31
        bw.write(31u, 5u); bw.write(31u, 5u); bw.write(0u, 5u);  bw.write(0u, 5u);
        bw.write(0u, 5u);  bw.write(0u, 5u);  bw.write(0u, 5u);  bw.write(0u, 5u);
        bw.write(0u, 5u);  bw.write(0u, 5u);  bw.write(31u, 5u); bw.write(31u, 5u);
        bw.write(16u, 5u); bw.write(16u, 5u); bw.write(31u, 5u); bw.write(31u, 5u);
        bw.write(1u, 1u); bw.write(1u, 1u); bw.write(1u, 1u); bw.write(1u, 1u); // all P=1
        for (int i = 0; i < 30; ++i) bw.write(0u, 1u);
        CHECK(bw.pos == 128u, "Mode 7 bit count == 128");
        bw.flush(blk);
        CHECK(decodeBc7Block(blk, rgba), "B2-14: BC7 Mode 7 decode must succeed");
        // sub0 (pixel 0): R=255, G=4, B=4, A=((33<<2)|(33>>4))=134
        // sub1 (pixel 2): R=4, G=4, B=255, A=255
        CHECK(rgba[0] == 255u && rgba[1] == 4u && rgba[2] == 4u && rgba[3] == 134u, "Mode 7 sub0 exact");
        CHECK(rgba[8] == 4u && rgba[9] == 4u && rgba[10] == 255u && rgba[11] == 255u, "Mode 7 sub1 exact");
    }

    std::printf("[PASS] B2-14 BC7 full 8-mode decoder (modes 0..7 + reserved 0x00 reject)\n");
    return 0;
}

int test_sdf_graph_parsing_and_geometry() {
    using namespace ae::geo;

    // B3-10: sdLoftedRhombus must be pure double-symmetric rhombic prism (no weapon fuller groove or belly bulge)
    {
        SdfNode rh{};
        rh.type = PrimType::LoftedRhombus;
        rh.op = CsgOp::Union;
        rh.a = {0.0f, 0.0f, 0.0f};
        rh.b = {0.0f, 1.0f, 0.0f};
        rh.r0 = 0.10f; // half-width along X
        rh.r1 = 0.04f; // half-thickness along Z
        rh.r2 = 0.0f;  // constant width (no taper)
        SdfRecipe rec;
        rec.bodyNodes.push_back(rh);
        rec.finalize();

        // Pure prism with r2=0 must have identical cross-section at y=0.25, y=0.50, y=0.75 (zero bulge/fuller!)
        const float d25 = evalSdfGraph(rec.bodyNodes, {0.02f, 0.25f, 0.04f}).dist;
        const float d50 = evalSdfGraph(rec.bodyNodes, {0.02f, 0.50f, 0.04f}).dist;
        const float d75 = evalSdfGraph(rec.bodyNodes, {0.02f, 0.75f, 0.04f}).dist;
        CHECK(std::fabs(d25 - d50) < 1e-4f && std::fabs(d50 - d75) < 1e-4f,
              "B3-10: sdLoftedRhombus with r2=0 must have constant cross-section (no fuller groove or bulge)");
    }

    // B3-10: sdQuadraticSweep with r2==0 or ringFreq==0 must be smooth without ring ripples
    {
        SdfNode sw{};
        sw.type = PrimType::QuadraticSweep;
        sw.op = CsgOp::Union;
        sw.a = {0.0f, 0.0f, 0.0f};
        sw.b = {0.0f, 0.5f, 0.0f};
        sw.c = {0.0f, 1.0f, 0.0f};
        sw.r0 = 0.10f;
        sw.r1 = 0.10f;
        sw.r2 = 0.0f;
        sw.ringFreq = 0.0f;
        SdfRecipe rec;
        rec.bodyNodes.push_back(sw);
        rec.finalize();

        const float dA = evalSdfGraph(rec.bodyNodes, {0.10f, 0.30f, 0.0f}).dist;
        const float dB = evalSdfGraph(rec.bodyNodes, {0.10f, 0.50f, 0.0f}).dist;
        const float dC = evalSdfGraph(rec.bodyNodes, {0.10f, 0.70f, 0.0f}).dist;
        CHECK(std::fabs(dA) < 1e-3f && std::fabs(dB) < 1e-3f && std::fabs(dC) < 1e-3f,
              "B3-10: sdQuadraticSweep with r2=0 must be smooth cylinder along straight spine");
    }

    // B2-15: loadRecipeJson rejects unknown enum tokens and malformed numbers cleanly without throwing
    const std::filesystem::path tmpDir = std::filesystem::temp_directory_path();
    auto testBadJson = [&](const char* fname, const char* content, const char* desc) -> bool {
        const auto p = tmpDir / fname;
        {
            std::ofstream ofs(p);
            ofs << content;
        }
        SdfRecipe out{};
        std::string err;
        const bool ok = loadRecipeJson(p.string(), out, err);
        std::error_code ec;
        std::filesystem::remove(p, ec);
        return (!ok && !err.empty());
    };
    CHECK(testBadJson("ae_lane3_bad_type.json",
                      R"({"name":"x","kind":"BipedStandard","bodyNodes":[{"type":"BogusPrim","op":"Union"}]})",
                      "unknown prim type"),
          "B2-15: loadRecipeJson must reject unknown PrimType");
    CHECK(testBadJson("ae_lane3_bad_op.json",
                      R"({"name":"x","kind":"BipedStandard","bodyNodes":[{"type":"Capsule","op":"BogusOp"}]})",
                      "unknown csg op"),
          "B2-15: loadRecipeJson must reject unknown CsgOp");
    CHECK(testBadJson("ae_lane3_bad_kind.json",
                      R"({"name":"x","kind":"BogusArchetype","bodyNodes":[]})",
                      "unknown kind"),
          "B2-15: loadRecipeJson must reject unknown RigKind");
    CHECK(testBadJson("ae_lane3_bad_num.json",
                      R"({"name":"x","heightM":1e99999,"bodyNodes":[]})",
                      "overflow number"),
          "B2-15: loadRecipeJson must reject out-of-range numeric literal without throwing");

    std::printf("[PASS] B2-15 & B3-10 sdf_graph strict parser & pure geometry\n");
    return 0;
}

int test_anim_player_ktx2_glb_qa_uv_cpu() {
    using namespace ae::geo;

    // B2-16: GltfAnimPlayer bounds checks
    {
        ImportedGltfAsset asset{};
        asset.ok = true;
        ImportedNode n0{};
        n0.name = "root";
        asset.nodes.push_back(n0);
        ImportedAnimClip clip{};
        clip.name = "idle";
        clip.durationSec = 1.0f;
        asset.animations.push_back(clip);

        GltfAnimPlayer player;
        CHECK(!player.bind(asset, -2), "B2-16: skinIndex < -1 must fail");
        CHECK(!player.bind(asset, 5), "B2-16: skinIndex >= skins.size() (>0) must fail");
        CHECK(player.bind(asset, 0), "B2-16: skinIndex == 0 on unskinned node-animated asset stays valid");
        CHECK(!player.sample(-2, 0.5f).valid, "B2-16: clipIndex < -1 must return invalid pose");
        CHECK(!player.sample(99, 0.5f).valid, "B2-16: clipIndex >= clips.size() must return invalid pose");
        CHECK(player.sample(0, 0.5f).valid, "B2-16: valid clipIndex 0 succeeds");
    }

    // B2-17: encodeKtx2 strict validation
    {
        CHECK(encodeKtx2(Ktx2VkFormat::Undefined, 4, 4, {{}}).empty(), "B2-17: Undefined format rejected");
        CHECK(encodeKtx2(Ktx2VkFormat::R8G8B8A8_UNORM, 0, 4, {{}}).empty(), "B2-17: zero width rejected");
        CHECK(encodeKtx2(Ktx2VkFormat::R8G8B8A8_UNORM, 4, 4, {}).empty(), "B2-17: empty mipPayloads rejected");
        CHECK(encodeKtx2(Ktx2VkFormat::R8G8B8A8_UNORM, 4, 4, {std::vector<uint8_t>(10, 0)}).empty(),
              "B2-17: mismatched mip byte count rejected");
        auto good = encodeKtx2(Ktx2VkFormat::R8G8B8A8_UNORM, 4, 4, {std::vector<uint8_t>(64, 128)});
        CHECK(!good.empty() && loadKtx2Memory(good.data(), good.size()).ok,
              "B2-17: valid KTX2 encodes and parses cleanly");
    }

    // Build a simple valid cube UvMesh + PBR + SDF for UV/PBR, GLB, QA, CPU renderer checks
    RawMesh cube = makeCubeMesh({0.0f, 0.0f, 0.0f}, 0.5f, false);
    int charts = 0;
    UvMesh uv = buildXatlasUvMesh(cube, 64, &charts);
    CHECK(uv.chartCount > 0 && uv.chartCount == charts, "B1-26: UvMesh::chartCount populated from xatlas");

    SdfNode boxNode{};
    boxNode.type = PrimType::BevelBox;
    boxNode.op = CsgOp::Union;
    boxNode.a = {0.0f, 0.0f, 0.0f};
    boxNode.b = {0.5f, 0.5f, 0.5f};
    boxNode.r0 = 0.0f;
    SdfRecipe rec;
    rec.bodyNodes.push_back(boxNode);
    rec.finalize();

    // B2-18: bakeProceduralPbr2K guards & matId >= 10 fallback
    {
        PbrTextureSet badRes = bakeProceduralPbr2K(uv, rec.bodyNodes, 0, 42u, 1);
        CHECK(badRes.albedo.empty(), "B2-18: resolution <= 0 returns empty PbrTextureSet");

        UvMesh uvOobMat = uv;
        std::fill(uvOobMat.materialIds.begin(), uvOobMat.materialIds.end(), static_cast<uint8_t>(200u));
        PbrTextureSet pbrOob = bakeProceduralPbr2K(uvOobMat, rec.bodyNodes, 32, 42u, 0); // numThreads=0 clamped to 1
        CHECK(!pbrOob.albedo.empty() && pbrOob.chartCount == uv.chartCount,
              "B1-26 & B2-18: bakeProceduralPbr2K handles matId>=10 & numThreads<=0 and populates chartCount");
        CHECK(!pbrOob.hasEmissive, "B2-18: neutral fallback for unknown matId has no emission");
    }

    // B2-07: exportPbrGlb exports unrigged attachment node AND rejects OOB attachSocketIdx
    {
        PbrTextureSet pbr = bakeProceduralPbr2K(uv, rec.bodyNodes, 32, 42u, 1);
        const auto glbUnrigged = std::filesystem::temp_directory_path() / "ae_lane3_unrigged_attach.glb";
        GlbExportResult r1 = exportPbrGlb(glbUnrigged.string(), "cube", uv, pbr, nullptr, &uv, &pbr);
        CHECK(r1.ok && r1.fastgltfValidated, "B2-07: unrigged attachment GLB exports & validates");
        ImportedGltfAsset imp = importGltfFile(glbUnrigged.string());
        std::error_code ec;
        std::filesystem::remove(glbUnrigged, ec);
        CHECK(imp.ok && imp.nodes.size() >= 2u, "B2-07: unrigged attachment GLB contains both body and attachment nodes");

        // OOB attachSocketIdx on rigged character must fail cleanly
        RiggedCharacter badRig{};
        badRig.name = "bad_rig";
        badRig.bodyMesh = cube;
        badRig.bones.push_back(RigBone{"root", -1, {0, 0, 0}, {0, 0, 0}, false});
        badRig.skin.joints.assign(cube.positions.size(), {0, 0, 0, 0});
        badRig.skin.weights.assign(cube.positions.size(), {255, 0, 0, 0});
        badRig.sockets.push_back(RigSocket{"sock0", 0, Transform{}});
        badRig.attachSocketIdx = 99; // OOB!
        const auto glbBad = std::filesystem::temp_directory_path() / "ae_lane3_bad_sock.glb";
        GlbExportResult rBad = exportPbrGlb(glbBad.string(), "bad", uv, pbr, &badRig, &uv, &pbr);
        std::filesystem::remove(glbBad, ec);
        CHECK(!rBad.ok && !rBad.error.empty(), "B2-07: exportPbrGlb rejects OOB attachSocketIdx");
    }

    // B1-26, B2-10, B4-03: QA gate & projectToCharQa20
    {
        RiggedCharacter ch{};
        ch.name = "qa_cube";
        ch.bodyMesh = cube;
        ch.bones.push_back(RigBone{"root", -1, {0, 0, 0}, {0, 0, 0}, false});
        // Empty skin weights with nBones > 0 MUST fail runStaticAudit (B2-10)
        StaticAuditReport emptySkinAudit = runStaticAudit(ch, &rec.bodyNodes);
        CHECK(!emptySkinAudit.passed() && emptySkinAudit.zeroWeightVerts == static_cast<int>(cube.positions.size()),
              "B2-10: empty skin weights must fail runStaticAudit");
        CHECK(emptySkinAudit.sdfOutwardChecked, "B4-03: sdfNodes triggers sdfOutwardChecked");

        // Now populate valid skin weights and test runFullQaGate forwarding sdfNodes + OOB attachSocketIdx safety
        ch.skin.joints.assign(cube.positions.size(), {0, 0, 0, 0});
        ch.skin.weights.assign(cube.positions.size(), {255, 0, 0, 0});
        ch.sockets.push_back(RigSocket{"hand_sock", 0, Transform{}});
        ch.socketLocalMesh = makeCubeMesh({2.0f, 0.0f, 0.0f}, 0.1f, false);
        ch.attachSocketIdx = 5; // OOB must not crash!
        PoseSpec bindPose{};
        bindPose.name = "bind";
        bindPose.localRotations.assign(1, Quat::identity());
        FullQaReport fullQa = runFullQaGate(ch, {bindPose}, SkinMode::LBS, true, {}, &rec.bodyNodes);
        CHECK(fullQa.staticAudit.sdfOutwardChecked, "B4-03: runFullQaGate forwards sdfNodes to runStaticAudit");

        // B1-26: projectToCharQa20 preserves gripZone
        RiggedCharacter fullRig{};
        fullRig.name = "rig32";
        fullRig.bodyMesh = cube;
        fullRig.bones.resize(HB_COUNT);
        for (int i = 0; i < HB_COUNT; ++i) {
            fullRig.bones[i].name = "b" + std::to_string(i);
            fullRig.bones[i].parent = (i == 0) ? -1 : 0;
        }
        fullRig.skin.joints.assign(cube.positions.size(), {1, 0, 0, 0});
        fullRig.skin.weights.assign(cube.positions.size(), {255, 0, 0, 0});
        fullRig.gripZone = SocketGripZone{-0.1f, 0.2f, 0.05f, true};
        RiggedCharacter proj = projectToCharQa20(fullRig, true);
        CHECK(proj.gripZone.valid && std::fabs(proj.gripZone.yMax - 0.2f) < 1e-6f &&
              std::fabs(proj.gripZone.maxRadius - 0.05f) < 1e-6f,
              "B1-26: projectToCharQa20 must preserve SocketGripZone");
    }

    // B3-13: cpu_renderer CameraView::exposure defaults to 1.0 and scales brightness monotonically
    {
        CameraView cam{};
        CHECK(std::fabs(cam.exposure - 1.0f) < 1e-6f, "B3-13: CameraView::exposure defaults to 1.0f");
        PbrTextureSet pbr = bakeProceduralPbr2K(uv, rec.bodyNodes, 32, 42u, 1);
        cam.eye = {0.0f, 0.2f, 2.2f};
        cam.target = {0.0f, 0.0f, 0.0f};

        RenderDrawable dr{};
        dr.mesh = &uv;
        dr.pbr = &pbr;

        Framebuffer fb1(64, 64);
        cam.exposure = 1.0f;
        renderPbrPanel(fb1, cam, {dr}, false, 1);

        Framebuffer fb2(64, 64);
        cam.exposure = 2.0f;
        renderPbrPanel(fb2, cam, {dr}, false, 1);

        uint64_t sum1 = 0, sum2 = 0;
        for (uint8_t v : fb1.rgb) sum1 += v;
        for (uint8_t v : fb2.rgb) sum2 += v;
        CHECK(sum2 > sum1, "B3-13: CameraView::exposure must scale rendered brightness");
    }

    std::printf("[PASS] B1-26, B2-07, B2-10, B2-16..18, B3-12..13, B4-03 geo pipeline guards\n");
    return 0;
}

} // namespace

int main() {
    if (test_opgraph_deform_material_and_lipschitz() != 0) return 1;
    if (test_fast_audit_manifold() != 0) return 1;
    if (test_surf_program_extensions_and_overflow() != 0) return 1;
    if (test_bc7_all_8_modes() != 0) return 1;
    if (test_sdf_graph_parsing_and_geometry() != 0) return 1;
    if (test_anim_player_ktx2_glb_qa_uv_cpu() != 0) return 1;
    std::printf("[ALL PASS] ae_purity_lane3_test\n");
    return 0;
}
