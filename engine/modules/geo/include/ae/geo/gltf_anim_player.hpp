#pragma once
// ae/geo/gltf_anim_player.hpp — Deterministic Runtime GLB Animation Clip Sampler (`ae::geo::GltfAnimPlayer`).
// Evaluates glTF 2.0 STEP / LINEAR / CUBICSPLINE Translation, normalized Quaternion Rotation, and Scale
// channels at arbitrary time `t` and computes:
//   - Full node local & global 4x4 matrices (topological parent-before-child)
//   - Skinning matrices (`global[joint] * inverseBindMatrix[joint]`)
//   - Canonical AE-RIG-26 / 32-bone (`kMaxRigBones = 32`) local, global, and skinning matrices
//   - Canonical bit-exact XXH3-64 pose hash (0-bit GCC 13 == Clang 18 determinism, ZERO libm calls)

#include "ae/geo/gltf_importer.hpp"
#include "ae/geo/rigging.hpp"

#include <array>
#include <cstdint>
#include <string>
#include <vector>

namespace ae::geo {

inline constexpr uint32_t kMaxRigBones = static_cast<uint32_t>(HB_COUNT); // 32 (AE-RIG-26 + 6 helpers)

struct AnimSamplePose {
    bool        valid            = false;
    int         clipIndex        = -1;
    float       sampledTimeSec   = 0.0f;
    uint32_t    activeBoneCount  = 0;

    // Full asset hierarchy outputs (supports arbitrary node & skin joint counts)
    std::vector<Mat4> nodeLocalMatrices;
    std::vector<Mat4> nodeGlobalMatrices;
    std::vector<Mat4> skinMatrices;

    // Canonical AE-RIG-26 / 32-bone fixed-slot outputs (Identity for unused slots)
    std::array<Mat4, kMaxRigBones> rigLocalMatrices{};
    std::array<Mat4, kMaxRigBones> rigGlobalMatrices{};
    std::array<Mat4, kMaxRigBones> rigSkinMatrices{};

    // Canonical XXH3-64 over LE-encoded float bits (with -0.0f canonicalized to +0.0f)
    uint64_t poseHashXxh3 = 0;
};

class GltfAnimPlayer {
public:
    GltfAnimPlayer() = default;

    // Bind to an imported glTF/GLB asset (copies lightweight node/skin/animation metadata).
    // Works for both skinned assets (e.g. CesiumMan.glb) and node-animated unskinned assets (e.g. InterpolationTest.glb).
    bool bind(const ImportedGltfAsset& asset, int skinIndex = 0);

    // Override joint/node -> AE-RIG-26/32 slot mapping (slot in [0, 31], -1 = unmapped).
    void setRigSlotMapping(std::vector<int> slotByJointOrNode);

    // Deterministically sample `clipIndex` at `timeSec` and emit local, global, and skinning matrices.
    AnimSamplePose sample(int clipIndex, float timeSec, bool loop = true) const;

    // Deterministically wrap/clamp time without libm fmod (uses ae::core::det_floor).
    static float wrapTimeDeterministic(float timeSec, float durationSec, bool loop) noexcept;

    // Compute canonical bit-exact XXH3-64 hash over an AnimSamplePose.
    static uint64_t computePoseHash(const AnimSamplePose& pose) noexcept;

    bool     isBound() const noexcept { return bound_; }
    size_t   nodeCount() const noexcept { return nodes_.size(); }
    size_t   clipCount() const noexcept { return clips_.size(); }
    size_t   jointCount() const noexcept { return hasSkin_ ? skin_.jointNodeIndices.size() : 0u; }
    bool     hasSkin() const noexcept { return hasSkin_; }
    float    clipDuration(int clipIndex) const noexcept;
    std::string clipName(int clipIndex) const;

private:
    bool                          bound_ = false;
    bool                          hasSkin_ = false;
    std::vector<ImportedNode>     nodes_;
    std::vector<int>              topoOrder_; // Parent always precedes child
    ImportedSkin                  skin_{};
    std::vector<ImportedAnimClip> clips_;
    std::vector<int>              rigSlotMapping_; // Maps skin joint (or node if unskinned) -> [0..31]
};

} // namespace ae::geo
