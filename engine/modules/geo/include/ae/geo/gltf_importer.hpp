#pragma once
// First-class Standard glTF 2.0 / GLB Runtime Importer (ae::geo)
// - Full multi-mesh / multi-primitive geometry import (low-poly & open/non-watertight allowed; topology is diagnostic)
// - Complete 4x4 node transform hierarchy (TRS & arbitrary matrix) + full 4x4 inverseBindMatrices
// - Full byteStride & interleaved accessor decoding (U8/U16/U32/S8/S16/F32, normalized integers, sparse)
// - Multiple skins, JOINTS_0 / WEIGHTS_0 deterministic normalization, structured error reporting (zero silent drops)
// - Unified PbrMaterialDesc (100% shared with procedural ae::geo PBR), PNG/JPEG/KTX2/BC7 container handling + PNG decode + mip prep
// - Animation clips (translation/rotation/scale, STEP/LINEAR/CUBICSPLINE)
// - Right-handed +Y up meter normalization, meshoptimizer vertex cache + meshlet optimization, deterministic XXH3-64 hash

#include "ae/geo/math.hpp"
#include "ae/geo/uv_pbr.hpp"

#include <array>
#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

namespace ae::geo {

// Column-major 4x4 matrix matching glTF 2.0 specification (translation in m[12..14]).
struct Mat4 {
    float m[16] = {
        1.0f, 0.0f, 0.0f, 0.0f,
        0.0f, 1.0f, 0.0f, 0.0f,
        0.0f, 0.0f, 1.0f, 0.0f,
        0.0f, 0.0f, 0.0f, 1.0f
    };

    static Mat4 identity() noexcept { return Mat4{}; }

    static Mat4 fromTRS(const Vec3& t, const Quat& r, const Vec3& s) noexcept;

    Mat4 operator*(const Mat4& rhs) const noexcept;

    Vec3 transformPoint(const Vec3& p) const noexcept;
    Vec3 transformDir(const Vec3& d) const noexcept;
    Vec3 transformNormal(const Vec3& n) const noexcept;

    bool inverse(Mat4& outInv) const noexcept;

    void decomposeTRS(Vec3& outT, Quat& outR, Vec3& outS, bool& outHasShearOrNegDet) const noexcept;
};

struct GltfError {
    std::string code;
    std::string message;
    std::string filePath;
    int         nodeIndex      = -1;
    std::string nodeName;
    int         meshIndex      = -1;
    int         primitiveIndex = -1;
    int         skinIndex      = -1;
    int         accessorIndex  = -1;

    std::string format() const;
};

struct GltfImportOptions {
    // Reject non-uniform scale or shear on skinned joints (incompatible with DQS skinning).
    // When true, returns a structured GltfError identifying exact file/node/skin instead of silently degrading.
    bool  rejectNonUniformJointScale = true;
    // Reject non-triangle primitives (POINTS/LINES) with structured GltfError instead of silently skipping.
    bool  rejectNonTrianglePrimitives = true;
    // Run meshoptimizer vertex-cache + vertex-fetch + meshlet builder on every triangle primitive.
    bool  optimizeWithMeshopt = true;
    // Decode embedded/external PNG images to RGBA8 and build full deterministic mipmap pyramid.
    bool  decodeImagesAndBuildMips = true;
    // Optional global unit scale applied to root transforms / meter normalization (default 1.0 = glTF meters).
    float unitScale = 1.0f;
};

struct TopologyDiagnostics {
    uint32_t vertexCount          = 0;
    uint32_t triangleCount        = 0;
    uint32_t openEdgeCount        = 0;
    uint32_t nonManifoldEdgeCount = 0;
    uint32_t degenerateTriCount   = 0;
    bool     isManifold           = false;
    bool     isWatertight         = false;
    bool     isOpenSurface        = false;
    AABB     aabb{};
};

struct MeshletDesc {
    uint32_t vertexOffset   = 0;
    uint32_t triangleOffset = 0;
    uint32_t vertexCount    = 0;
    uint32_t triangleCount  = 0;
    Vec3     boundCenter{};
    float    boundRadius    = 0.0f;
};

struct ImportedMeshletData {
    std::vector<MeshletDesc> meshlets;
    std::vector<uint32_t>    meshletVertices;
    std::vector<uint8_t>     meshletTriangles;
};

struct ImportedMorphTarget {
    std::string       name;
    std::vector<Vec3> deltaPositions;
    std::vector<Vec3> deltaNormals;
    std::vector<Vec3> deltaTangents;
};

struct ImportedPrimitive {
    int         meshIndex      = -1;
    int         primitiveIndex = -1;
    std::string name;
    int         materialIndex  = -1;

    std::vector<Vec3> positions;
    std::vector<Vec3> normals;
    std::vector<Vec4> tangents;
    std::vector<Vec2> uv0;
    std::vector<Vec2> uv1;
    std::vector<Vec4> colors;

    bool                                 hasSkin  = false;
    bool                                 hasSkin8 = false;
    std::vector<std::array<uint16_t, 4>> joints;
    std::vector<std::array<float, 4>>    weights;
    std::vector<std::array<uint16_t, 4>> joints1;  // Optional JOINTS_1 (influences 4..7)
    std::vector<std::array<float, 4>>    weights1; // Optional WEIGHTS_1 (influences 4..7)
    uint32_t                             weightsNormalizedCount = 0;

    std::vector<ImportedMorphTarget>     morphTargets;
    std::vector<float>                   defaultMorphWeights;

    std::vector<uint32_t> indices;
    ImportedMeshletData   meshlets;
    TopologyDiagnostics   topology;
};

struct ImportedMesh {
    int                            meshIndex = -1;
    std::string                    name;
    std::vector<ImportedPrimitive> primitives;
    std::vector<float>             defaultMorphWeights;
};

struct ImportedNode {
    int              nodeIndex   = -1;
    std::string      name;
    int              parentIndex = -1;
    std::vector<int> children;

    Mat4 localMatrix = Mat4::identity();
    Mat4 worldMatrix = Mat4::identity();

    Vec3 localTranslation{0.0f, 0.0f, 0.0f};
    Quat localRotation = Quat::identity();
    Vec3 localScale{1.0f, 1.0f, 1.0f};
    bool hasNonUniformScale    = false;
    bool hasShearOrNegativeDet = false;

    int meshIndex = -1;
    int skinIndex = -1;
};

struct ImportedSkin {
    int               skinIndex        = -1;
    std::string       name;
    int               skeletonRootNode = -1;
    std::vector<int>  jointNodeIndices;
    std::vector<Mat4> inverseBindMatrices;
    bool              hasNonUniformJointScale = false;
};

enum class ImageContainerFormat : uint8_t {
    Unknown = 0,
    Png     = 1,
    Jpeg    = 2,
    Ktx2    = 3,
    Bc7Dds  = 4,
    Dds     = 5,
};

struct MipLevelDesc {
    uint32_t width      = 0;
    uint32_t height     = 0;
    size_t   byteOffset = 0;
    size_t   byteSize   = 0;
};

struct ImportedImage {
    int                  imageIndex = -1;
    std::string          name;
    std::string          mimeType;
    std::string          uri;
    ImageContainerFormat format       = ImageContainerFormat::Unknown;
    uint32_t             width        = 0;
    uint32_t             height       = 0;
    uint32_t             channels     = 0;
    uint32_t             bitDepth     = 0;
    uint32_t             vkOrDxgiFmt  = 0; // KTX2 vkFormat or DDS DXGI_FORMAT when applicable
    bool                 isCompressed = false;
    bool                 decoded      = false;
    std::vector<uint8_t> rawBytes;
    std::vector<uint8_t> mipChainRgba8; // Concatenated RGBA8 mip 0..N when decoded == true
    std::vector<MipLevelDesc> mipLevels;
};

struct ImportedTexture {
    int         textureIndex = -1;
    std::string name;
    int         imageIndex   = -1;
    int         samplerIndex = -1;
};

enum class AnimPath : uint8_t {
    Translation = 0,
    Rotation    = 1,
    Scale       = 2,
    Weights     = 3,
};

enum class AnimInterpolation : uint8_t {
    Step        = 0,
    Linear      = 1,
    CubicSpline = 2,
};

struct ImportedAnimChannel {
    int               targetNode    = -1;
    AnimPath          path          = AnimPath::Translation;
    AnimInterpolation interpolation = AnimInterpolation::Linear;
    uint32_t          components    = 3; // 3 for T/S, 4 for R, N for Weights
    std::vector<float> times;
    std::vector<float> values; // Flat floats; 3x components per keyframe for CubicSpline
};

struct ImportedAnimClip {
    int                              clipIndex   = -1;
    std::string                      name;
    float                            durationSec = 0.0f;
    std::vector<ImportedAnimChannel> channels;
};

struct DrawInstance {
    int  nodeIndex   = -1;
    int  meshIndex   = -1;
    int  skinIndex   = -1;
    Mat4 worldMatrix = Mat4::identity();
};

struct MaterialTexCoordSet {
    uint32_t baseColorTexCoord         = 0u;
    uint32_t normalTexCoord            = 0u;
    uint32_t metallicRoughnessTexCoord = 0u;
    uint32_t occlusionTexCoord         = 0u;
    uint32_t emissiveTexCoord          = 0u;
};

struct ImportedGltfAsset {
    bool        ok = false;
    std::string sourcePath;
    std::string generator;
    std::string coordinateSystem = "RH_Y_UP_METERS";
    float       unitScale        = 1.0f;

    std::vector<int>                 sceneRootNodes;
    std::vector<ImportedNode>        nodes;
    std::vector<ImportedMesh>        meshes;
    std::vector<DrawInstance>        drawInstances;
    std::vector<ImportedSkin>        skins;
    std::vector<PbrMaterialDesc>     materials;
    std::vector<MaterialTexCoordSet> materialTexCoords; // 1:1 with materials (glTF texCoord UV0/UV1)
    std::vector<ImportedTexture>     textures;
    std::vector<ImportedImage>       images;
    std::vector<ImportedAnimClip>    animations;

    AABB     sceneBounds{};
    uint32_t totalPrimitives = 0;
    uint32_t totalVertices   = 0;
    uint32_t totalTriangles  = 0;
    uint32_t totalMeshlets   = 0;
    uint64_t contentHashXxh3 = 0;

    std::vector<GltfError>   errors;
    std::vector<std::string> warnings;
};

// Import a standard glTF 2.0 (.gltf or .glb) asset from disk.
ImportedGltfAsset importGltfFile(const std::string& path, const GltfImportOptions& options = {});

// Import a standard GLB binary asset directly from memory bytes.
ImportedGltfAsset importGlbMemory(const uint8_t* data, size_t size,
                                  const std::string& virtualPath = "<memory.glb>",
                                  const GltfImportOptions& options = {});

// Sample an imported animation clip for a given node at timeSec (supports STEP, LINEAR, CUBICSPLINE).
// Unanimated TRS channels are left untouched in ioT / ioR / ioS.
bool sampleAnimClipForNode(const ImportedAnimClip& clip, int nodeIndex, float timeSec,
                           Vec3& ioT, Quat& ioR, Vec3& ioS) noexcept;

// Extract world-space baked triangle mesh (positions + indices) from all draw instances
// (directly consumable by ae::physics::PhysicsWorld::addStaticTriangleMesh).
void extractWorldCollisionMesh(const ImportedGltfAsset& asset,
                               std::vector<Vec3>& outPositions,
                               std::vector<uint32_t>& outIndices);

// Compute canonical deterministic XXH3-64 hash over an ImportedGltfAsset.
uint64_t computeImportedAssetHash(const ImportedGltfAsset& asset);

} // namespace ae::geo
