#pragma once
// ae::geo::op — Genre-Neutral Orthogonal Sculpting Operator DAG,
// Sparse-Brick (8x8x8) Dual Contouring (effective 256^3, 1T==8T & x86_64==ARM64 0-bit deterministic),
// Dihedral Crease Normal Preservation, Vertex (Curvature, CreviceAO, Thickness) Auto-Bake,
// One-Shot Meshlet (64v/124t) + Cone Culling Bounds Emission, and Software Preview Sheet PNG.

#include "ae/geo/dual_contour.hpp"
#include "ae/geo/manifold_retopo.hpp"
#include "ae/geo/math.hpp"
#include <cstdint>
#include <string>
#include <vector>

namespace ae::geo::op {

using OpId = uint32_t;
inline constexpr OpId kInvalidOp = 0xFFFFFFFFu;

inline constexpr uint8_t kAxisX = 1u << 0;
inline constexpr uint8_t kAxisY = 1u << 1;
inline constexpr uint8_t kAxisZ = 1u << 2;

enum class SplineKind : uint8_t {
    CatmullRom = 0,
    CubicBezier = 1
};

enum class CrossSectionKind : uint8_t {
    Circle = 0,
    Polygon = 1,   // Regular N-gon (sides >= 3)
    Rect = 2,      // Rounded rectangle (aspect = halfW_B / halfW_N, cornerBevel fraction)
    Capsule2D = 3  // 2D stadium/capsule (aspect = halfSpan / radius)
};

struct SplineSweepDesc {
    std::vector<Vec3> controlPoints;
    SplineKind spline = SplineKind::CatmullRom;
    CrossSectionKind section = CrossSectionKind::Circle;
    int samples = 24;
    float rStart = 0.04f;
    float rEnd = 0.04f;
    std::vector<float> radiusCurve;   // Optional override along arc parameter u in [0, 1]
    float twistStartRad = 0.0f;
    float twistEndRad = 0.0f;
    std::vector<float> twistCurve;    // Optional override along arc parameter u in [0, 1]
    int polygonSides = 6;             // For CrossSectionKind::Polygon
    float sectionAspect = 1.0f;       // Width/height ratio for Rect / Capsule2D
    float cornerBevel = 0.15f;        // Corner rounding ratio in [0, 1] for Rect
    bool roundCaps = false;           // False = crisp flat end caps; True = hemispherical caps
};

enum class OpKind : uint8_t {
    // Primitives
    Box = 0,
    Ellipsoid,
    Capsule,
    Cylinder,
    Torus,
    Revolve,
    SplineSweep,

    // Booleans & transitions
    Union,
    Sub,
    Intersect,
    SmoothUnion,
    SmoothSub,
    ChamferUnion,
    ChamferSub,
    StairsUnion,
    StairsSub,
    Round,
    Shell,
    Groove,

    // Domain & deformation
    Translate,
    Rotate,
    Scale,
    Mirror,
    RepeatLinear,
    RepeatPolar,
    Twist,
    Bend,
    Taper,
    PanelPartition
};

struct OpEvalSample {
    float dist = 1e6f;
    uint8_t materialId = 0;
};

struct OpNode {
    OpKind kind = OpKind::Box;
    OpId childA = kInvalidOp;
    OpId childB = kInvalidOp;
    uint8_t materialId = 0;
    uint8_t flags = 0;       // Mirror axis mask / axis index
    int32_t intParam = 0;    // RepeatPolar count / bend toward axis / spline payload index

    Vec3 v0{0, 0, 0};        // Half-extents / radii / capsule a / translate / period / spacing
    Vec3 v1{0, 0, 0};        // Capsule b / repeat loIdx
    Vec3 v2{0, 0, 0};        // Repeat hiIdx
    Quat rot = Quat::identity();
    Quat invRot = Quat::identity();

    float p0 = 0.0f;         // Bevel / r0 / majorR / smoothK / chamferR / thickness / depth / rate / scale
    float p1 = 0.0f;         // r1 / halfH / minorR / stairsN / width / seamDepth / y0
    float p2 = 0.0f;         // lipChamfer

    AABB bound{};
    float lipschitz = 1.0f;  // Conservative upper bound on |grad f|
    uint16_t evalCost = 1;   // Relative evaluation cost for AABB-pruned branch ordering
    bool finalized = false;
};

struct RevolveSeg {
    float y0, r0, dy, dr, invLen2, invDy, yMin, yMax;
};

struct RevolvePayload {
    std::vector<Vec2> pts;
    std::vector<RevolveSeg> segs;
    float yLo = 0.0f, yHi = 0.0f;
    float rLo = 0.0f, rHi = 0.0f;
};

struct SplinePayload {
    SplineSweepDesc desc;
    std::vector<Vec3> pts;       // Sampled polyline points (samples + 1)
    std::vector<Vec3> tangents;  // Unit Bishop tangent T
    std::vector<Vec3> normals;   // Unit Bishop parallel-transport normal N (pre-twisted!)
    std::vector<Vec3> binormals; // Unit Bishop binormal B = T x N (pre-twisted!)
    std::vector<float> arcU;     // Normalized arc-length parameter u in [0, 1]
    std::vector<float> radii;    // Radius at each sample
    std::vector<float> twists;   // Twist radians at each sample
    std::vector<Vec3> segBa;     // Precomputed pts[s+1] - pts[s]
    std::vector<float> segInvBaSq;
    std::vector<float> segMaxR;  // Precomputed max(radii[s], radii[s+1]) * aspectBoundScale
    std::vector<AABB> segBounds; // Per-segment tight AABBs for fast distance pruning
    std::vector<AABB> clusterBounds; // 4-segment cluster AABBs for fast coarse reject
    float aspectBoundScale = 1.0f;
    float polySector = 1.0f;
    float polyApothemScale = 1.0f;
    float polyHalfEdgeScale = 0.5f;
    int polySides = 0;           // Precomputed half-plane polygon normals (zero runtime trig!)
    float polyNx[16]{};
    float polyNy[16]{};
    bool hasTwist = false;
};

class OpGraph {
public:
    // --- Primitives ---
    OpId box(const Vec3& halfExtents, float bevel = 0.0f, uint8_t matId = 0);
    OpId ellipsoid(const Vec3& radii, uint8_t matId = 0);
    OpId capsule(const Vec3& a, const Vec3& b, float r0, float r1, uint8_t matId = 0);
    OpId cylinder(float radius, float halfHeight, float bevel = 0.0f, uint8_t matId = 0);
    OpId torus(float majorR, float minorR, uint8_t matId = 0);
    OpId revolve(std::vector<Vec2> pts2D, float bevel = 0.0f, uint8_t matId = 0);
    OpId splineSweep(SplineSweepDesc desc, uint8_t matId = 0);

    // --- Booleans & Transitions ---
    OpId unionOp(OpId a, OpId b);
    OpId sub(OpId a, OpId b);
    OpId intersect(OpId a, OpId b);
    OpId smoothUnion(OpId a, OpId b, float k);      // C^2 cubic polynomial smooth union
    OpId smoothSub(OpId a, OpId b, float k);        // C^2 cubic polynomial smooth subtract
    OpId chamferUnion(OpId a, OpId b, float r);     // Exact 45-degree chamfer union
    OpId chamferSub(OpId a, OpId b, float r);       // Exact 45-degree chamfer subtract
    OpId stairsUnion(OpId a, OpId b, float r, float steps);
    OpId stairsSub(OpId a, OpId b, float r, float steps);
    OpId roundOp(OpId a, float r);
    OpId shell(OpId a, float thickness);            // Outer-surface-preserving hollow shell
    OpId groove(OpId base, OpId maskOp, float depth, float width, float lipChamfer = 0.0f);

    // --- Domain & Deformation ---
    OpId translate(OpId a, const Vec3& offset);
    OpId rotate(OpId a, const Vec3& eulerDeg);
    OpId rotateQuat(OpId a, const Quat& q);
    OpId scale(OpId a, float uniformScale);
    OpId mirror(OpId a, uint8_t axisMask);
    OpId repeatLinear(OpId a, const Vec3& period, const Vec3& loIdx, const Vec3& hiIdx);
    OpId repeatPolar(OpId a, int count, int axis = 1);
    OpId twist(OpId a, float rateRadPerUnit, int axis = 1);
    OpId bend(OpId a, float rateRadPerUnit, int bendAxis = 1, int towardAxis = 0);
    OpId taper(OpId a, float rate, int axis = 1, float pivot = 0.0f);
    OpId panelPartition(OpId base, const Vec3& spacing, float seamWidth, float seamDepth, float lipChamfer = 0.0f);

    // Precompute tight conservative per-node AABBs, Bishop frames, and Lipschitz bounds.
    void finalize(OpId root);

    [[nodiscard]] AABB rootBound(OpId root) const;
    [[nodiscard]] float rootLipschitz(OpId root) const;
    [[nodiscard]] size_t nodeCount() const { return nodes_.size(); }
    [[nodiscard]] const OpNode& node(OpId id) const { return nodes_[id]; }

    // Deterministic AABB-pruned SDF evaluation (distance-only fast path + full material sample)
    [[nodiscard]] float evalDist(OpId root, const Vec3& p) const;
    [[nodiscard]] OpEvalSample evalSample(OpId root, const Vec3& p) const;
    [[nodiscard]] Vec3 evalNormal(OpId root, const Vec3& p, float eps = 0.001f) const;

    [[nodiscard]] bool hasUniformMaterial() const { return uniformMaterial_; }
    [[nodiscard]] uint8_t uniformMaterialId() const { return uniformMaterialId_; }

private:
    OpId addNode(OpNode n);
    void finalizeNode(OpId id);
    float evalNodeDist(OpId id, const Vec3& p) const;
    OpEvalSample evalNodeSample(OpId id, const Vec3& p) const;

    std::vector<OpNode> nodes_;
    std::vector<RevolvePayload> revolveProfiles_;
    std::vector<SplinePayload> splines_;
    bool uniformMaterial_ = true;
    uint8_t uniformMaterialId_ = 0;
};

// ---------------------------------------------------------------------------
// One-Shot Compiled Asset Output (Manifold Topology + Crease-Split Render + Baked Attrs + Meshlets)
// ---------------------------------------------------------------------------

struct GeoRenderVertex {
    Vec3 position{0, 0, 0};
    Vec3 normal{0, 1, 0};
    float curvature = 0.0f;   // Signed discrete mean curvature in [-1, 1] (+ convex ridge, - concave groove)
    float ao = 1.0f;          // 6-direction multi-scale SDF ambient occlusion in [0, 1]
    float thickness = 0.5f;   // Multi-scale inward SDF thickness in [0, 1]
    uint8_t materialId = 0;
    uint8_t pad[3]{0, 0, 0};
};

struct GeoMeshlet {
    uint32_t vertexOffset = 0;
    uint32_t triangleOffset = 0;
    uint32_t vertexCount = 0;
    uint32_t triangleCount = 0;
    Vec3 boundCenter{0, 0, 0};
    float boundRadius = 0.0f;
    Vec3 coneApex{0, 0, 0};
    Vec3 coneAxis{0, 0, 1};
    float coneCutoff = 1.0f;
    int8_t coneAxisS8[3]{0, 0, 127};
    int8_t coneCutoffS8 = 127;
};

struct GeoLodMesh {
    RawMesh topoMesh;                        // Welded 2-manifold topology (nm=0, open=0)
    std::vector<GeoRenderVertex> vertices;   // Dihedral crease-split render vertices with baked attrs
    std::vector<uint32_t> indices;           // Render triangle indices
    std::vector<GeoMeshlet> meshlets;        // meshopt_buildMeshlets(64, 124) + cone culling bounds
    std::vector<uint32_t> meshletVertices;
    std::vector<uint8_t> meshletTriangles;
    StaticTopoAudit topoAudit{};
    uint32_t degenerateOrNanNormals = 0;
};

struct GeoCompileConfig {
    int gridRes = 256;                // Effective voxel resolution along longest axis
    float padFraction = 0.08f;
    float qefLambda = 0.006f;         // Low regularization so 45-deg chamfers & creases snap accurately
    float cellClamp = 0.04f;
    float creaseAngleDeg = 38.0f;     // Dihedral crease split threshold (38 deg preserves 45 deg chamfers!)
    int numThreads = 8;               // Deterministic parallel sparse-brick eval (1T == 8T bit-exact!)
    bool keepLargestComponentOnly = true;
    bool buildLods = true;            // Also build LOD1 & LOD2 with meshlets via deterministic simplification
    uint32_t lod1TargetTris = 12000;
    uint32_t lod2TargetTris = 4000;
    bool checkSelfIntersect = false;
};

struct GeoCompileStats {
    int nx = 0, ny = 0, nz = 0;
    int totalBricks = 0;
    int activeBricks = 0;
    int saddleFlips = 0;
    int activeCells = 0;
    int crossingEdges = 0;
    double coarseMs = 0.0;
    double brickEvalMs = 0.0;
    double qefExtractMs = 0.0;
    double bakeMeshletMs = 0.0;
    double totalMs = 0.0;
};

struct GeoCompiledAsset {
    std::string name;
    AABB bounds{};
    std::vector<GeoLodMesh> lods;     // lods[0] = LOD0, optional lods[1..2]
    GeoCompileStats stats{};
    std::string contentSha256;        // Bit-exact SHA-256 over LOD0 vertices, indices, and meshlets
};

// Sparse-brick (8x8x8) Dual Contouring + Dihedral Crease Normals + (Curvature, AO, Thickness) + Meshlets
GeoCompiledAsset compileGeoAsset(
    const std::string& name,
    OpGraph& graph,
    OpId root,
    const GeoCompileConfig& cfg = {});

// Compute bit-exact SHA-256 over a compiled LOD mesh (positions, crease normals, curv/ao/thick, indices, meshlets)
std::string computeGeoLodSha256(const GeoLodMesh& lod);

// Build dihedral crease-split render mesh + meshlets from an existing welded manifold RawMesh
void buildCreaseSplitAndMeshlets(
    const RawMesh& topoMesh,
    const std::vector<float>& vertCurvature,
    const std::vector<float>& vertAo,
    const std::vector<float>& vertThickness,
    float creaseAngleDeg,
    GeoLodMesh& outLod);

// Fast parallel bucketed manifold topology audit (connected components, per-component signed volume, invN)
StaticTopoAudit fastAuditManifold(const RawMesh& mesh, int numThreads = 1);

// Deterministic software 4-quadrant (Clay / Normal / Curvature / AO) preview contact sheet PNG
bool writeGeoPreviewSheetPng(
    const GeoCompiledAsset& asset,
    const std::string& pngPath,
    int panelSize = 384);

// Multi-asset deterministic 4-column (Clay / Normal / Curvature / AO) contact sheet PNG (1 row per asset)
bool writeGeoMultiPreviewSheetPng(
    const std::vector<const GeoCompiledAsset*>& assets,
    const std::string& pngPath,
    int panelSize = 320);

} // namespace ae::geo::op
