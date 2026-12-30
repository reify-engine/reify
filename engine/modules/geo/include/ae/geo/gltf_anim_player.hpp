#pragma once
// ae/geo/gltf_anim_player.hpp — Deterministic Runtime GLB Animation Clip Sampler (`ae::geo::GltfAnimPlayer`).
// Evaluates glTF 2.0 STEP / LINEAR / CUBICSPLINE Translation, normalized Quaternion Rotation, Scale,
// and Morph Target Weights (`AnimPath::Weights`) channels at arbitrary time `t` and computes:
//   - Full node local & global 4x4 matrices (topological parent-before-child)
//   - Skinning matrices (`global[joint] * inverseBindMatrix[joint]`)
//   - Canonical 64-bone (`kMaxRigBones = 64`) local, global, and skinning matrices
//   - Canonical 64-morph (`kMaxRigMorphWeights = 64`) target weight vector
//   - Fail-closed `RIG_LIMIT_EXCEEDED` reporting when skin joints > 64 or morph weights > 64
//   - Canonical bit-exact XXH3-64 pose hash (0-bit GCC 13 == Clang 18 determinism, ZERO libm calls)

#include "ae/geo/gltf_importer.hpp"
#include "ae/geo/rigging.hpp"

#include <array>
#include <cstdint>
#include <string>
#include <vector>

namespace ae::geo {

inline constexpr uint32_t kMaxRigBones        = 64u;
inline constexpr uint32_t kMaxRigMorphWeights = 64u;

enum class GltfAnimErrorCode : int32_t {
    None             = 0,
    InvalidAsset     = -1,
    InvalidSkinIndex = -2,
    InvalidClipIndex = -3,
    NotBound         = -4,
    RigLimitExceeded = -5, // codeStr == "RIG_LIMIT_EXCEEDED"
};

struct GltfAnimError {
    GltfAnimErrorCode code     = GltfAnimErrorCode::None;
    std::string       codeStr;
    std::string       message;
    uint32_t          required = 0u;
    uint32_t          limit    = 0u;

    [[nodiscard]] bool ok() const noexcept { return code == GltfAnimErrorCode::None; }
};

struct AnimSamplePose {
    bool          valid            = false;
    int           clipIndex        = -1;
    float         sampledTimeSec   = 0.0f;
    uint32_t      activeBoneCount  = 0u;
    uint32_t      morphWeightCount = 0u;
    GltfAnimError error{};

    // Full asset hierarchy outputs (supports arbitrary node counts; skin joints fail closed > 64)
    std::vector<Mat4>               nodeLocalMatrices;
    std::vector<Mat4>               nodeGlobalMatrices;
    std::vector<Mat4>               skinMatrices;
    std::vector<std::vector<float>> nodeMorphWeights;

    // Canonical 64-bone fixed-slot outputs (Identity for unused slots)
    std::array<Mat4, kMaxRigBones> rigLocalMatrices{};
    std::array<Mat4, kMaxRigBones> rigGlobalMatrices{};
    std::array<Mat4, kMaxRigBones> rigSkinMatrices{};

    // Canonical 64-morph weight outputs (0.0f for unused slots)
    std::array<float, kMaxRigMorphWeights> morphWeights{};

    // Canonical XXH3-64 over LE-encoded float bits (with -0.0f canonicalized to +0.0f)
    uint64_t poseHashXxh3 = 0u;
};

class GltfAnimPlayer {
public:
    GltfAnimPlayer() = default;

    // Bind to an imported glTF/GLB asset (copies lightweight node/skin/animation/morph metadata).
    // Works for both skinned assets (e.g. CesiumMan.glb) and node-animated unskinned assets.
    // Fails closed with `RIG_LIMIT_EXCEEDED` (`required`, `limit`) if skin joints > 64 or morph weights > 64.
    bool bind(const ImportedGltfAsset& asset, int skinIndex = 0, GltfAnimError* outError = nullptr);

    // Override joint/node -> canonical 64-bone slot mapping (slot in [0, 63], -1 = unmapped).
    void setRigSlotMapping(std::vector<int> slotByJointOrNode);

    // Deterministically sample `clipIndex` at `timeSec` and emit local, global, skinning matrices, and morph weights.
    AnimSamplePose sample(int clipIndex, float timeSec, bool loop = true) const;

    // Deterministically wrap/clamp time without libm fmod (uses ae::core::det_floor).
    static float wrapTimeDeterministic(float timeSec, float durationSec, bool loop) noexcept;

    // Compute canonical bit-exact XXH3-64 hash over an AnimSamplePose.
    static uint64_t computePoseHash(const AnimSamplePose& pose) noexcept;

    bool                 isBound() const noexcept { return bound_; }
    size_t               nodeCount() const noexcept { return nodes_.size(); }
    size_t               clipCount() const noexcept { return clips_.size(); }
    size_t               jointCount() const noexcept { return hasSkin_ ? skin_.jointNodeIndices.size() : 0u; }
    bool                 hasSkin() const noexcept { return hasSkin_; }
    uint32_t             morphWeightCount() const noexcept { return primaryMorphCount_; }
    int                  primaryMorphNode() const noexcept { return primaryMorphNode_; }
    const GltfAnimError& lastError() const noexcept { return lastError_; }
    float                clipDuration(int clipIndex) const noexcept;
    std::string          clipName(int clipIndex) const;

private:
    bool                            bound_ = false;
    bool                            hasSkin_ = false;
    std::vector<ImportedNode>       nodes_;
    std::vector<int>                topoOrder_; // Parent always precedes child
    ImportedSkin                    skin_{};
    std::vector<ImportedAnimClip>   clips_;
    std::vector<int>                rigSlotMapping_; // Maps skin joint (or node if unskinned) -> [0..63]
    std::vector<std::vector<float>> nodeDefaultMorphWeights_;
    int                             primaryMorphNode_  = -1;
    uint32_t                        primaryMorphCount_ = 0u;
    GltfAnimError                   lastError_{};
};

} // namespace ae::geo
