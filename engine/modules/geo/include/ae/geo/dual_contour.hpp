#pragma once
// Topology-Guaranteed 2-Manifold Dual Contouring with 3x3 QEF Sharp-Feature Snapping
// Guarantees nm=0, open=0 BEFORE retopo via exact digital-topology saddle/pinch elimination,
// while snapping vertices onto sharp bevels, ridges, and carved corners via QEF.

#include "ae/geo/sdf_graph.hpp"
#include <cstdint>
#include <vector>

namespace ae::geo {

struct RawMesh {
    std::vector<Vec3> positions;
    std::vector<Vec3> normals;
    std::vector<uint8_t> materialIds;
    std::vector<uint8_t> regionTags;
    std::vector<uint32_t> indices;

    uint32_t vertCount() const { return static_cast<uint32_t>(positions.size()); }
    uint32_t triCount() const { return static_cast<uint32_t>(indices.size() / 3); }
};

struct DualContourConfig {
    int gridRes = 128;          // Resolution along longest axis
    float padFraction = 0.08f;  // Margin around bounds so boundary is strictly outside
    float qefLambda = 0.025f;   // Regularization toward Hermite mass point
    float cellClamp = 0.06f;    // Clamp QEF vertex within [cellClamp, 1-cellClamp]^3
    int numThreads = 8;         // Deterministic parallel SDF evaluation (order-independent)
    bool keepLargestComponentOnly = true;
};

struct DualContourStats {
    int nx = 0, ny = 0, nz = 0;
    int saddleFlips = 0;
    int activeCells = 0;
    int rawVerts = 0;
    int rawTris = 0;
    double evalMs = 0.0;
    double extractMs = 0.0;
};

RawMesh extractDualContourQEF(
    const std::vector<SdfNode>& nodes,
    const AABB& worldBounds,
    const DualContourConfig& cfg,
    DualContourStats* outStats = nullptr);

} // namespace ae::geo
