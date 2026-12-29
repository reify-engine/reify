#pragma once
// Enhanced Strict 2-Manifold Preserving QEM Retopology + meshoptimizer LOD0/1/2 (P1-05 hardened)
// Separately measures and enforces:
//   1. Manifold edge counts (nm=0, open=0, deg=0) + directed half-edge adjacent orientation consistency
//   2. Local face-vs-octahedral-vertex-normal consistency (invN=0)
//   3. Per-closed-component exact double-precision signed volume (signed_volume > 0; rejects inverted closed shells!)
//   4. Original SDF gradient outward agreement (dot(faceN, sdfGrad) > 0)
//   5. Exact triangle-triangle self-intersection audit (selfIntersectingTriPairs == 0)

#include "ae/geo/dual_contour.hpp"
#include "ae/geo/sdf_graph.hpp"
#include <cstdint>
#include <functional>
#include <vector>

namespace ae::geo {

struct RetopoConfig {
    uint32_t targetTris = 15000;
    int taubinIters = 1;            // Gentle feature-preserving smoothing (0 for razor-sharp hard-surface props)
    float minTriQuality = 0.14f;    // Skinning-friendly triangle aspect ratio
    float minNormalDot = 0.42f;     // Reject collapse if old vs new face normal bends too far
    float minDihedralDot = -0.58f;  // Prevent knife-edge folds that trigger inverted vertex normals
    float minInvNDot = 0.05f;       // Guarantee char_qa dot(faceDir, avgOctVN) > -0.25 with huge margin
    bool checkLocalSelfIntersect = true;
    bool optimizeMeshopt = true;
};

struct StaticTopoAudit {
    int nonManifoldEdges = 0;
    int openEdges = 0;
    int degenerateTris = 0;
    int invertedNormalTris = 0;          // Local invN (face normal vs avg octahedral vertex normal)
    int adjacentInconsistentEdges = 0;   // Interior edges traversed in same direction by both faces
    int connectedComponents = 0;
    int closedComponents = 0;
    int invertedVolumeComponents = 0;    // Closed components with signed_volume <= 0 (rejects inside-out shells!)
    double totalSignedVolume = 0.0;
    double minClosedComponentVolume = 0.0;
    std::vector<double> componentSignedVolumes;

    bool sdfOutwardChecked = false;
    int sdfOutwardTris = 0;
    int sdfInwardTris = 0;
    float sdfOutwardAgreementRatio = 1.0f;
    float sdfOutwardMinThreshold = 0.95f;

    bool selfIntersectChecked = false;
    int selfIntersectingTriPairs = 0;

    bool passed() const {
        return nonManifoldEdges == 0 &&
               openEdges == 0 &&
               degenerateTris == 0 &&
               invertedNormalTris == 0 &&
               adjacentInconsistentEdges == 0 &&
               invertedVolumeComponents == 0 &&
               (!selfIntersectChecked || selfIntersectingTriPairs == 0) &&
               (!sdfOutwardChecked || sdfOutwardAgreementRatio >= sdfOutwardMinThreshold);
    }
};

struct RetainedMeshlet {
    uint32_t vertexOffset = 0;
    uint32_t triangleOffset = 0;
    uint32_t vertexCount = 0;
    uint32_t triangleCount = 0;
    Vec3 boundCenter{0, 0, 0};
    float boundRadius = 0.0f;
    Vec3 coneApex{0, 0, 0};
    Vec3 coneAxis{0, 0, 1};
    float coneCutoff = 1.0f;
};

struct RetopoStats {
    uint32_t inVerts = 0, inTris = 0;
    uint32_t outVerts = 0, outTris = 0;
    int nonManifoldEdges = 0;
    int openEdges = 0;
    int degenerateTris = 0;
    int invertedNormalTris = 0;
    int adjacentInconsistentEdges = 0;
    int invertedVolumeComponents = 0;
    double totalSignedVolume = 0.0;
    float sdfOutwardAgreementRatio = 1.0f;
    int selfIntersectingTriPairs = 0;
    bool topoPassed = false;
    int rejectedFold = 0;
    int rejectedSelfHit = 0;
    int rejectedInvN = 0;
    uint32_t meshletCount = 0;      // Measured & retained via meshopt_buildMeshlets (64v/124t)
    std::vector<RetainedMeshlet> meshlets;
    std::vector<uint32_t> meshletVertices;
    std::vector<uint8_t> meshletTriangles;
    double cpuMs = 0.0;
    StaticTopoAudit finalAudit{};
};

RawMesh manifoldRetopo(
    const RawMesh& inMesh,
    const RetopoConfig& cfg,
    const std::vector<float>* vertImportance = nullptr,
    RetopoStats* outStats = nullptr,
    const std::vector<SdfNode>* sdfNodes = nullptr);

// Compute smooth area-weighted vertex normals
void recomputeSmoothNormals(RawMesh& mesh);

// Full topology audit (local invN + half-edge consistency + per-component signed volume + optional SDF gradient + self-intersection)
StaticTopoAudit auditStaticTopology(
    const RawMesh& mesh,
    const std::vector<SdfNode>* sdfNodes = nullptr,
    bool checkSelfIntersect = true);

// Overload accepting an arbitrary analytic SDF gradient callback (e.g., for unit/adversarial geometry tests)
StaticTopoAudit auditStaticTopologyWithGrad(
    const RawMesh& mesh,
    const std::function<Vec3(const Vec3&)>& sdfGradFn,
    bool checkSelfIntersect = true);

} // namespace ae::geo
