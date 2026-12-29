#pragma once
// Declarative Mathematical CSG/SDF 3D Model Compiler (ae::geo)
// Compiles < 4 KB declarative JSON recipes into deterministic SDF fields with exact material IDs.

#include "ae/geo/math.hpp"
#include <cstdint>
#include <string>
#include <vector>

namespace ae::geo {

enum class PrimType : uint8_t {
    Capsule = 0,
    Ellipsoid = 1,
    BevelBox = 2,       // Sharp-beveled architectural/mechanical slab
    Lathe = 3,          // Surface of revolution (radius profile along Y)
    QuadraticSweep = 4, // Quadratic Bezier tapered tube/ribbon sweep
    LoftedRhombus = 5,  // Tapered double-symmetric rhombic prism
    Torus = 6,
    HexPrism = 7,       // Hexagonal structural prism
    Cone = 8
};

enum class CsgOp : uint8_t {
    Union = 0,
    SmoothUnion = 1,
    Subtract = 2,
    SmoothSubtract = 3,
    Intersect = 4,
    SmoothIntersect = 5
};

enum class RigKind : uint8_t {
    BipedStandard = 0,
    BipedHeavy = 1,
    Quadruped = 2,
    StaticMesh = 3,
    // Compatibility enumerators for read-only callers in ae::scene
    HumanoidStandard = BipedStandard,
    HumanoidHeavy = BipedHeavy,
    StaticProp = StaticMesh
};
using ArchetypeKind = RigKind;

struct SdfNode {
    PrimType type = PrimType::Capsule;
    CsgOp op = CsgOp::SmoothUnion;
    float smoothK = 0.02f;
    bool mirrorX = false;
    uint8_t materialId = 0;
    uint8_t regionTag = 0;      // Optional structural region hint (0=auto, 1..7)

    // Transform / geometric parameters
    Vec3 a{0, 0, 0};            // Primary position / segment start / Bezier p0
    Vec3 b{0, 0, 0};            // Segment end / box half-extents / Bezier p1
    Vec3 c{0, 0, 0};            // Bezier p2 / euler deg / secondary params
    Vec3 eulerDeg{0, 0, 0};     // Local orientation (degrees)
    float r0 = 0.05f;           // Radius / bevel radius / base width
    float r1 = 0.05f;           // Tip radius / thickness / height
    float r2 = 0.0f;            // Extra param (shell thickness, taper, ring modulation amp; 0 = smooth)
    float ringFreq = 0.0f;      // Optional QuadraticSweep ring modulation frequency (rad/unit; 0 = smooth sweep)

    // Lathe control profile: pairs of (y_local, radius)
    std::vector<Vec2> latheProfile;

    // Optional deterministic displacement noise on this node
    float noiseAmp = 0.0f;
    float noiseFreq = 8.0f;
    uint8_t noiseType = 0;      // 0=none, 1=perlin, 2=worley_dimple, 3=worley_crack
    uint32_t noiseSeed = 1337u;

    // Precomputed inverse rotation quaternion + bounding box for fast evaluation
    Quat invRot = Quat::identity();
    AABB bound{};
};

struct AttachmentRecipe {
    bool enabled = false;
    float lengthM = 1.25f;
    float gripOffsetY = 0.14f;
    Vec3 socketOffset{0.0f, 0.0f, 0.0f};
    Vec3 socketEulerDeg{18.0f, 0.0f, 24.0f};
    int gridRes = 84;
    uint32_t targetTris = 2600;
    std::vector<SdfNode> nodes;
};

struct SdfRecipe {
    std::string name;
    RigKind kind = RigKind::BipedStandard;
    float heightM = 1.80f;
    int gridRes = 128;
    uint32_t targetTrisLod0 = 16000;
    uint32_t targetTrisLod1 = 7500;
    uint32_t targetTrisLod2 = 3400;
    int pbrResolution = 2048;
    float armDropDeg = 32.0f;       // Bind A-pose angle below horizontal
    uint32_t recipeSeed = 42u;
    size_t sourceJsonBytes = 0;

    std::vector<SdfNode> bodyNodes;
    AttachmentRecipe attachment;

    // Compute exact per-node transforms & conservative AABBs
    void finalize();
    AABB computeWorldBounds(const std::vector<SdfNode>& nodes, float pad = 0.06f) const;
};

struct SdfSample {
    float dist = 1e6f;
    uint8_t materialId = 0;
    uint8_t regionTag = 0;
};

// Parse declarative JSON recipe (< 4 KB) into SdfRecipe
bool loadRecipeJson(const std::string& path, SdfRecipe& outRecipe, std::string& outError);

// Evaluate compiled SDF node list at 3D point p (deterministic)
SdfSample evalSdfGraph(const std::vector<SdfNode>& nodes, const Vec3& p);

// Central-difference unit gradient of SDF
Vec3 evalSdfNormal(const std::vector<SdfNode>& nodes, const Vec3& p, float eps = 0.0015f);

} // namespace ae::geo
