#include "ae/anim/runtime.hpp"
#include "ae/anim/skeleton.hpp"
#include "ae/geo/dual_contour.hpp"
#include "ae/geo/manifold_retopo.hpp"
#include "ae/geo/qa_gate.hpp"
#include "ae/geo/rigging.hpp"
#include "ae/geo/sdf_graph.hpp"
#include "ae/geo/uv_pbr.hpp"

#include <cmath>
#include <cstring>
#include <iostream>

using namespace ae::geo;

namespace {

// Build closed 8-triangle octahedron with z-radius `zr` (reverse=true flips winding -> negative signed volume!)
RawMesh makeOctahedron(float zr, bool reverseWinding) {
    RawMesh m;
    m.positions = {
        { 1.0f,  0.0f,  0.0f}, // 0: +X
        {-1.0f,  0.0f,  0.0f}, // 1: -X
        { 0.0f,  1.0f,  0.0f}, // 2: +Y
        { 0.0f, -1.0f,  0.0f}, // 3: -Y
        { 0.0f,  0.0f,  zr  }, // 4: +Z
        { 0.0f,  0.0f, -zr  }, // 5: -Z
    };
    const uint32_t tris[8][3] = {
        {0, 2, 4}, {2, 1, 4}, {1, 3, 4}, {3, 0, 4},
        {2, 0, 5}, {1, 2, 5}, {3, 1, 5}, {0, 3, 5},
    };
    for (const auto& t : tris) {
        if (!reverseWinding) {
            m.indices.push_back(t[0]); m.indices.push_back(t[1]); m.indices.push_back(t[2]);
        } else {
            m.indices.push_back(t[0]); m.indices.push_back(t[2]); m.indices.push_back(t[1]);
        }
    }
    m.materialIds.assign(m.positions.size(), 0);
    m.regionTags.assign(m.positions.size(), 0);
    recomputeSmoothNormals(m);
    return m;
}

} // namespace

int main() {
    int fails = 0;
    auto check = [&](bool cond, const char* msg) {
        if (!cond) { std::cerr << "FAIL: " << msg << "\n"; fails++; }
        else { std::cout << "PASS: " << msg << "\n"; }
    };

    // 1. Sharp BevelBox CSG Subtract -> Dual Contouring QEF -> Retopo invN=0 + SignedVolume>0 + SDF Outward
    {
        SdfRecipe rec;
        rec.name = "unit_bevel_csg";
        SdfNode box;
        box.type = PrimType::BevelBox; box.op = CsgOp::Union;
        box.a = {0, 0, 0}; box.b = {0.4f, 0.4f, 0.4f}; box.r0 = 0.02f; box.materialId = 6;
        SdfNode hole;
        hole.type = PrimType::BevelBox; hole.op = CsgOp::Subtract;
        hole.a = {0, 0, 0}; hole.b = {0.5f, 0.18f, 0.18f}; hole.r0 = 0.01f; hole.materialId = 6;
        rec.bodyNodes = {box, hole};
        rec.finalize();

        AABB bb = rec.computeWorldBounds(rec.bodyNodes, 0.05f);
        DualContourConfig dc; dc.gridRes = 48; dc.numThreads = 4;
        RawMesh m4 = extractDualContourQEF(rec.bodyNodes, bb, dc);
        dc.numThreads = 1;
        RawMesh m1 = extractDualContourQEF(rec.bodyNodes, bb, dc);

        check(m4.vertCount() > 100 && m4.triCount() > 200, "QEF Dual Contouring produces non-empty CSG hollowed box");
        bool posBitExact = (m4.positions.size() == m1.positions.size()) &&
                           (std::memcmp(m4.positions.data(), m1.positions.data(),
                                        m4.positions.size() * sizeof(Vec3)) == 0);
        check(posBitExact && m4.indices == m1.indices, "Dual Contouring 1T == 4T exact vertex bytes & indices");

        RetopoConfig rc; rc.targetTris = 1200; rc.taubinIters = 0; rc.checkLocalSelfIntersect = true;
        RetopoStats st{};
        RawMesh red = manifoldRetopo(m4, rc, nullptr, &st, &rec.bodyNodes);
        check(st.topoPassed && st.nonManifoldEdges == 0 && st.openEdges == 0 &&
              st.degenerateTris == 0 && st.invertedNormalTris == 0 &&
              st.adjacentInconsistentEdges == 0 && st.invertedVolumeComponents == 0 &&
              st.totalSignedVolume > 0.0 && st.sdfOutwardAgreementRatio >= 0.95f &&
              st.selfIntersectingTriPairs == 0,
              "P1-05 manifold_retopo passes nm=0 open=0 deg=0 invN=0 adj=0 vol>0 sdfOut>=0.95 self=0");
        check(st.meshletCount > 0, "Single unified meshoptimizer meshlets built");
    }

    // 2. P1-05: 6 Octahedra (normal/reversed x z=1, 0.01, 0.0001) Signed Volume + SDF Outward Proof
    {
        const float zVals[3] = {1.0f, 0.01f, 0.0001f};
        bool allNormalPassed = true;
        bool allReversedRejected = true;
        for (float zr : zVals) {
            auto gradFn = [zr](const Vec3& p) -> Vec3 {
                return normalize({p.x >= 0.0f ? 1.0f : -1.0f,
                                  p.y >= 0.0f ? 1.0f : -1.0f,
                                  (p.z >= 0.0f ? 1.0f : -1.0f) / zr});
            };
            RetopoConfig rc; rc.targetTris = 8; rc.taubinIters = 0; rc.optimizeMeshopt = false;
            for (int rev = 0; rev <= 1; ++rev) {
                RawMesh oct = makeOctahedron(zr, rev == 1);
                RetopoStats st{};
                RawMesh out = manifoldRetopo(oct, rc, nullptr, &st);
                StaticTopoAudit aud = auditStaticTopologyWithGrad(out, gradFn, true);
                if (rev == 0) {
                    if (!(aud.passed() && aud.totalSignedVolume > 0.0 && aud.invertedVolumeComponents == 0 &&
                          aud.sdfOutwardAgreementRatio > 0.99f)) {
                        allNormalPassed = false;
                    }
                } else {
                    if (!(!aud.passed() && aud.totalSignedVolume < 0.0 && aud.invertedVolumeComponents == 1 &&
                          aud.sdfOutwardAgreementRatio < 0.01f)) {
                        allReversedRejected = false;
                    }
                }
            }
        }
        check(allNormalPassed, "P1-05: 3 normal closed octahedra (z=1, 0.01, 0.0001) PASS with positive signed volume & SDF outward=1.0");
        check(allReversedRejected, "P1-05: 3 reversed closed octahedra (z=1, 0.01, 0.0001) FAIL with invertedVolumeComponents=1 & SDF outward=0.0");
    }

    // 3. P0-07: First-class 32-bone SkeletonRig (AE-RIG-26+6) + procedural concentric helper drivers
    {
        auto rig32 = ae::anim::SkeletonRig::humanoid32(1.0f);
        check(rig32.boneCount() == 32 && rig32.helperDrivers.size() == 6,
              "P0-07: ae::anim::SkeletonRig supports 32-bone AE-RIG-26+6 with 6 concentric helper drivers");
        auto pose = rig32.bindPose();
        pose.local[ae::anim::B_UPPER_ARM_L].r = ae::anim::Quat::fromAxisAngle({0, 0, 1}, 90.0f * ae::anim::kDeg2Rad);
        ae::anim::Vec3 axR = ae::anim::normalize(rig32.bones[ae::anim::B_HAND_R].bindWorldPos -
                                                 rig32.bones[ae::anim::B_FOREARM_R].bindWorldPos);
        pose.local[ae::anim::B_HAND_R].r = ae::anim::Quat::fromAxisAngle(axR, 140.0f * ae::anim::kDeg2Rad);
        pose.local[ae::anim::B_THIGH_L].r = ae::anim::Quat::fromAxisAngle({1, 0, 0}, -65.0f * ae::anim::kDeg2Rad);
        ae::anim::RigWorldPose wp;
        rig32.computeFK(pose, wp, true, true);
        // Verify helper bones 26..31 moved non-trivially from identity!
        bool pauldronMoved = (std::fabs(wp.skinDQ[ae::anim::B_PAULDRON_L].real.z) > 0.20f);
        bool twistMoved    = (std::fabs(wp.skinDQ[ae::anim::B_FOREARM_TWIST_R].real.w) < 0.90f);
        bool skirtMoved    = (std::fabs(wp.skinDQ[ae::anim::B_SKIRT_F].real.x) > 0.20f);
        check(pauldronMoved && twistMoved && skirtMoved && wp.skinDQ.size() == 32,
              "P0-07: SkeletonRig procedurally drives pauldron, forearm_twist, and skirt helpers in 32-bone DQS palette");
    }

    // 4. Unified ae::anim runtime verification (DQS, C2 Inertializer, Biped+Quadruped IK, XPBD Cloth, 10k 1T==4T)
    {
        auto rep = ae::anim::runUnifiedAnimBenchmark(4);
        check(std::fabs(rep.dqs180BasisLen - 1.0f) < 1e-4f, "DQS 180-deg basis length == 1.0");
        check(rep.inertialPopMm < 0.01f, "C2 Quintic Inertialization cancel pop == 0.000 mm");
        check(rep.bipedFlatSlipMm <= 0.001f && rep.bipedSlopeSlipMm <= 0.001f, "Biped 2-Bone Foot-Lock IK slip <= 0.001 mm");
        check(rep.quadFlatSlipMm <= 0.001f && rep.quadSlopeSlipMm <= 0.001f, "Quadruped 4-Paw Slope IK slip <= 0.001 mm");
        check(rep.xpbdClothPenetrations == 0, "XPBD Cloth capsule penetrations == 0");
        check(rep.crossThreadDeterministic, "10,000-char 1T == 4T bit-determinism exact hash match");
    }

    std::cout << "Unit tests finished with " << fails << " failures.\n";
    return fails == 0 ? 0 : 1;
}
