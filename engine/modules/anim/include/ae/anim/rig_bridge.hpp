#pragma once
// ae/anim/rig_bridge.hpp — Single Lossless Algebraic Animation Bridge
//
// Connects:
//   ae::geo::ImportedGltfAsset / ae::geo::GltfAnimPlayer / AnimSamplePose
//     <-> ae::motion::Pose64 / RigTopology64 / Inertializer64 / kinematics / viscera
//     <-> AeRigDualQuatV1 / AeRigInstanceOverrideV1 / AeRigFrameDescV1 (`ae/rig_pose_v1.h`)
//
// Hard invariants:
//   1. Pure stateless functions: ZERO globals, ZERO TLS, ZERO hidden caches.
//   2. ZERO heap allocations on hot evaluation, FK, alignment, compression, and packing paths.
//   3. ZERO libm calls (uses ae::anim::detSqrt / ae::core::det_math exclusively).
//   4. Fail-closed: > 64 bones or > 64 morph weights return ErrRigLimitExceeded ("RIG_LIMIT_EXCEEDED")
//      with `required_count` and `limit_count` without touching output buffers.
//   5. Preserves full SE(3) x R_+ inverse-bind transforms (rotation + translation + uniform positive scale).
//   6. Explicitly detects and reports/rejects negative determinant (reflection), shear, and non-uniform
//      joint scale ("RIG_NON_UNIFORM_SCALE" / `has_non_unit_scale`) instead of silently corrupting DQS.
//   7. Topological parent-child + temporal root antipodal hemisphere alignment (`antipodal_flips_remaining == 0`).

#include "ae/rig_pose_v1.h"
#include "ae/anim/anim_math.hpp"
#include "ae/anim/motion.hpp"
#include "ae/geo/gltf_anim_player.hpp"
#include "ae/geo/gltf_importer.hpp"

#include <array>
#include <cstdint>

namespace ae::anim {

inline constexpr uint32_t kRigBridgeMaxBones  = AE_RIG_POSE_MAX_BONES;         // 64u
inline constexpr uint32_t kRigBridgeMaxMorphs = AE_RIG_POSE_MAX_MORPH_WEIGHTS; // 64u
inline constexpr uint32_t kRigBridgePhaseQ32Max = 0xFFFFFFFFu;

enum class RigBridgeStatus : int32_t {
    Ok                      =  0,
    ErrNullArgument         = -1,
    ErrInvalidBoneCount     = -2, // bone_count == 0
    ErrRigLimitExceeded     = -3, // bone_count > 64 or morph_count > 64 ("RIG_LIMIT_EXCEEDED")
    ErrInvalidParentIndex   = -4, // parent < -1 || parent >= bone_count || parent == self
    ErrCycleDetected        = -5, // non-DAG parent graph
    ErrNonUniformScale      = -6, // |s_k - s_avg| > eps * s_avg ("RIG_NON_UNIFORM_SCALE")
    ErrNegativeDeterminant  = -7, // det(R) < 0 (reflection joint)
    ErrShearDetected        = -8, // |dot(u_i, u_j)| > eps
    ErrScratchTooSmall      = -9, // caller scratch_bytes < required
    ErrClipOutOfRange       = -10,
    ErrInvalidAsset         = -11,
    ErrNonFiniteInput       = -12
};

[[nodiscard]] constexpr const char* rigBridgeStatusCode(RigBridgeStatus st) noexcept {
    switch (st) {
        case RigBridgeStatus::Ok:                     return "OK";
        case RigBridgeStatus::ErrNullArgument:        return "RIG_NULL_ARGUMENT";
        case RigBridgeStatus::ErrInvalidBoneCount:    return "RIG_INVALID_BONE_COUNT";
        case RigBridgeStatus::ErrRigLimitExceeded:    return "RIG_LIMIT_EXCEEDED";
        case RigBridgeStatus::ErrInvalidParentIndex:  return "RIG_INVALID_PARENT";
        case RigBridgeStatus::ErrCycleDetected:       return "RIG_CYCLE_DETECTED";
        case RigBridgeStatus::ErrNonUniformScale:     return "RIG_NON_UNIFORM_SCALE";
        case RigBridgeStatus::ErrNegativeDeterminant: return "RIG_NEGATIVE_DETERMINANT";
        case RigBridgeStatus::ErrShearDetected:       return "RIG_SHEAR_DETECTED";
        case RigBridgeStatus::ErrScratchTooSmall:     return "RIG_SCRATCH_TOO_SMALL";
        case RigBridgeStatus::ErrClipOutOfRange:      return "RIG_CLIP_OUT_OF_RANGE";
        case RigBridgeStatus::ErrInvalidAsset:        return "RIG_INVALID_ASSET";
        case RigBridgeStatus::ErrNonFiniteInput:      return "RIG_NON_FINITE_INPUT";
    }
    return "RIG_UNKNOWN_ERROR";
}

enum class NonUniformScalePolicy : uint8_t {
    RejectStrict      = 0, // Default: fail-closed with ErrNonUniformScale + offending_bone
    DecomposeSeparate = 1  // Emit unit DualQuat + separate per-bone Vec3 scale channel & flag has_non_unit_scale
};

// Full SE(3) x R_+ inverse-bind transform (32 bytes, align 16, zero implicit padding)
struct alignas(16) RigBindTransform {
    Quat  inv_bind_rot   = Quat::identity();    // 0..15
    Vec3  inv_bind_pos   = {0.0f, 0.0f, 0.0f};  // 16..27
    float inv_bind_scale = 1.0f;                // 28..31
};
static_assert(sizeof(RigBindTransform) == 32, "RigBindTransform must be 32 bytes");
static_assert(alignof(RigBindTransform) == 16, "RigBindTransform must be 16-byte aligned");

// Result of decomposing a column-major 4x4 affine matrix (zero libm)
struct RigMatrixDecomp {
    RigBridgeStatus status                = RigBridgeStatus::Ok;
    Vec3            translation           {0.0f, 0.0f, 0.0f};
    Quat            rotation              = Quat::identity();
    Vec3            scale                 {1.0f, 1.0f, 1.0f};
    float           uniform_scale         = 1.0f;
    bool            has_non_unit_scale    = false;
    bool            has_non_uniform_scale = false;
};

// Immutable canonical joint table aligning ImportedGltfAsset skin order <-> Pose64 / SkeletonRig
struct RigBindMapping {
    uint32_t bone_count            = 0u; // 1..64
    uint32_t morph_target_count    = 0u; // 0..64
    int32_t  skin_index            = -1;
    int32_t  primary_morph_node    = -1;
    bool     has_non_unit_scale    = false;
    bool     has_non_uniform_scale = false;

    std::array<int16_t,          kRigBridgeMaxBones>  parent{};                // -1 = root in skin hierarchy
    std::array<uint8_t,          kRigBridgeMaxBones>  eval_order{};            // Kahn parent-before-child
    std::array<int32_t,          kRigBridgeMaxBones>  gltf_node_of_bone{};     // bone i -> glTF nodeIndex (-1 if raw)
    std::array<uint8_t,          kRigBridgeMaxBones>  is_direct_child{};       // 1 if direct glTF parent == parent bone node
    std::array<BoneTRS,          kRigBridgeMaxBones>  bind_local{};            // canonical local bind TRS in Pose64 space
    std::array<RigBindTransform, kRigBridgeMaxBones>  inv_bind{};              // full SE(3) x R_+ IBM
    std::array<Vec3,             kRigBridgeMaxBones>  inv_bind_scale3{};       // per-axis IBM scale (DecomposeSeparate)
    std::array<uint64_t,         kRigBridgeMaxBones>  joint_name_hash{};       // FNV-1a 64-bit hash of joint name
    std::array<int16_t,          kRigBridgeMaxBones>  canonical_slot{};        // matched target_skeleton bone index (or i)
    std::array<float,            kRigBridgeMaxMorphs> default_morph_weights{};

    RigBindMapping() noexcept {
        parent.fill(-1);
        for (uint32_t i = 0u; i < kRigBridgeMaxBones; ++i) {
            eval_order[i]        = static_cast<uint8_t>(i);
            gltf_node_of_bone[i] = -1;
            canonical_slot[i]    = static_cast<int16_t>(i);
            inv_bind_scale3[i]   = {1.0f, 1.0f, 1.0f};
        }
        is_direct_child.fill(0u);
        joint_name_hash.fill(0u);
        default_morph_weights.fill(0.0f);
    }
};

struct RigMorphFrame64 {
    uint32_t                               count = 0u; // 0..64
    std::array<float, kRigBridgeMaxMorphs> weights{};
};

// Explicit optional Top-K morph compression output (NEVER invoked implicitly behind the user's back).
struct RigMorphTopKResult {
    uint32_t                                  count         = 0u; // <= k
    uint32_t                                  dropped_count = 0u; // active channels omitted
    std::array<uint16_t, kRigBridgeMaxMorphs> source_channel{};
    std::array<float,    kRigBridgeMaxMorphs> weights{};
    float                                     total_l1      = 0.0f;
    float                                     retained_l1   = 0.0f;
};

struct RigBridgeDiagnostics {
    RigBridgeStatus status                    = RigBridgeStatus::Ok;
    int32_t         offending_bone            = -1;
    uint32_t        required_count            = 0u; // Populated on ErrRigLimitExceeded
    uint32_t        limit_count               = 0u; // Populated on ErrRigLimitExceeded
    uint32_t        antipodal_flips_corrected = 0u;
    uint32_t        antipodal_flips_remaining = 0u; // Strictly 0 on Ok
    bool            has_non_unit_scale        = false;
    bool            has_non_uniform_scale     = false;

    [[nodiscard]] constexpr bool ok() const noexcept { return status == RigBridgeStatus::Ok; }
    [[nodiscard]] constexpr const char* code() const noexcept { return rigBridgeStatusCode(status); }
};

// =============================================================================
// 1. Matrix Decomposition & Bind Mapping Builders
// =============================================================================

// Decompose a column-major 4x4 affine matrix into (translation, unit rotation quat, per-axis scale).
// Detects non-finite entries, negative determinant (reflection), shear, and non-uniform scale (zero libm).
[[nodiscard]] RigMatrixDecomp decomposeRigMatrix4(
    const float mat4_col_major[16],
    float scale_rel_eps = 1e-3f,
    float shear_eps     = 1e-3f) noexcept;

// Build canonical RigBindMapping directly from ImportedGltfAsset skin (locking bone order to skin joints).
// Optionally aligns joint names into `canonical_slot[]` against `target_skeleton`.
// Fail-closed: does not modify `out_mapping` on any error.
[[nodiscard]] RigBridgeDiagnostics buildRigBindMapping(
    const ae::geo::ImportedGltfAsset& asset,
    int32_t skin_index,
    NonUniformScalePolicy scale_policy,
    RigBindMapping& out_mapping,
    const SkeletonRig* target_skeleton = nullptr) noexcept;

// Build canonical RigBindMapping from raw hierarchy arrays + column-major 4x4 inverse-bind matrices.
// Fail-closed: does not modify `out_mapping` on any error.
[[nodiscard]] RigBridgeDiagnostics buildRigBindMapping(
    uint32_t bone_count,
    const int16_t* parent_indices,
    const BoneTRS* bind_local_trs,
    const float* inverse_bind_mat4_col_major, // 16 * bone_count floats
    NonUniformScalePolicy scale_policy,
    RigBindMapping& out_mapping) noexcept;

// Synchronize RigBindMapping -> ae::motion::RigTopology64 so MotionKernel, Inertializer64,
// kinematics (retargetPose / solveTwoBoneIk6Dof), and viscera operate on the exact same bone table.
void syncBindMappingToMotionTopology64(
    const RigBindMapping& src,
    ae::motion::RigTopology64& out_motion_topo) noexcept;

// =============================================================================
// 2. glTF Clip / Sample <-> Pose64 + RigMorphFrame64 (Zero Heap on Hot Path)
// =============================================================================

// Convert an already-sampled ae::geo::AnimSamplePose -> Pose64 + RigMorphFrame64 (0 heap allocs).
// Fail-closed: does not modify outputs on any error.
[[nodiscard]] RigBridgeDiagnostics gltfSampleToPose64(
    const RigBindMapping& mapping,
    const ae::geo::AnimSamplePose& sample,
    NonUniformScalePolicy scale_policy,
    ae::motion::Pose64& out_pose,
    RigMorphFrame64& out_morphs,
    std::array<Vec3, kRigBridgeMaxBones>* out_non_uniform_scales = nullptr) noexcept;

// Directly evaluate ImportedGltfAsset clip `clip_index` (-1 = bind pose) at deterministic fixed-point
// integer phase `phase_q32` in [0..0xFFFFFFFF] -> Pose64 + RigMorphFrame64 with ZERO heap allocations.
// Fail-closed: does not modify outputs on any error.
[[nodiscard]] RigBridgeDiagnostics sampleGltfClipFixedPhaseToPose64(
    const ae::geo::ImportedGltfAsset& asset,
    const RigBindMapping& mapping,
    int32_t clip_index,
    uint32_t phase_q32,
    bool loop,
    NonUniformScalePolicy scale_policy,
    ae::motion::Pose64& out_pose,
    RigMorphFrame64& out_morphs,
    std::array<Vec3, kRigBridgeMaxBones>* out_non_uniform_scales = nullptr) noexcept;

// =============================================================================
// 3. Pose64 <-> Skin-Space AeRigDualQuatV1 Palette + Hemisphere Alignment
// =============================================================================

// Full SE(3) x R_+ IBM forward kinematics + topological & temporal antipodal hemisphere alignment.
// Guarantees `antipodal_flips_remaining == 0` across every parent-child joint pair and root temporal continuity.
// Zero heap allocations; fail-closed without touching `out_palette` on error.
[[nodiscard]] RigBridgeDiagnostics pose64ToDualQuatPalette(
    const RigBindMapping& mapping,
    const ae::motion::Pose64& local_pose,
    const AeRigDualQuatV1* prev_palette_opt, // nullable; enforces temporal root continuity when non-null
    AeRigDualQuatV1* out_palette,            // capacity >= mapping.bone_count
    ae::motion::WorldPose64* out_world_pose_opt = nullptr,
    std::array<float, kRigBridgeMaxBones>* out_skin_scales_opt = nullptr) noexcept;

// Enforce topological parent-child + temporal root antipodal hemisphere alignment on an existing palette.
[[nodiscard]] RigBridgeDiagnostics alignDualQuatPaletteHemisphere(
    const RigBindMapping& mapping,
    const AeRigDualQuatV1* prev_palette_opt,
    AeRigDualQuatV1* io_palette) noexcept;

// Bidirectional inverse: recover canonical local Pose64 from a skin-space AeRigDualQuatV1 palette
// (algebraically lossless for SE(3) x R_+ bind poses and rigid/uniform-bind-scale animations).
[[nodiscard]] RigBridgeDiagnostics dualQuatPaletteToPose64(
    const RigBindMapping& mapping,
    const AeRigDualQuatV1* skin_palette,
    ae::motion::Pose64& out_pose,
    const float* skin_scales_opt = nullptr) noexcept;

// Pure CPU 4-bone Dual-Quaternion vertex skinning matching GPU `t1_skin_dqs.comp` (zero libm).
[[nodiscard]] Vec3 skinPointDualQuat(
    const AeRigDualQuatV1* palette,
    uint32_t bone_count,
    const uint16_t joints[4],
    const float weights[4],
    const Vec3& bind_pos) noexcept;

// =============================================================================
// 4. Explicit Optional Top-K Morph Compression & `rig_pose_v1.h` Frame Packing
// =============================================================================

// Explicit optional Top-K morph weight compressor (sorted deterministically by |w| DESC, channel ASC).
// Reports exact `dropped_count` explicitly; NEVER called implicitly by any bridge conversion.
// Fail-closed: returns ErrRigLimitExceeded if `in_count > kRigBridgeMaxMorphs` without touching `out`.
[[nodiscard]] RigBridgeDiagnostics compressMorphWeightsTopK(
    const float* in_weights,
    uint32_t in_count,
    uint32_t k,
    RigMorphTopKResult& out,
    uint32_t* out_dropped_count = nullptr) noexcept;

// Required scratch bytes for `packRigFrameDescV1` (includes 16-byte alignment headroom).
[[nodiscard]] constexpr uint32_t rigBridgeRequiredScratchBytes(
    uint32_t instance_count,
    uint32_t total_bones,
    uint32_t total_morphs,
    bool has_prev_bones,
    bool has_prev_morphs) noexcept {
    const uint64_t ov_bytes = static_cast<uint64_t>(instance_count) * sizeof(AeRigInstanceOverrideV1);
    const uint64_t bone_sets = has_prev_bones ? 2ull : 1ull;
    const uint64_t bone_bytes = static_cast<uint64_t>(total_bones) * sizeof(AeRigDualQuatV1) * bone_sets;
    const uint64_t morph_sets = has_prev_morphs ? 2ull : 1ull;
    const uint64_t morph_bytes = static_cast<uint64_t>(total_morphs) * sizeof(float) * morph_sets;
    const uint64_t total = 16ull + ov_bytes + bone_bytes + morph_bytes;
    return (total > 0xFFFFFFFFull) ? 0xFFFFFFFFu : static_cast<uint32_t>(total);
}

// One-shot zero-heap packer into caller-supplied scratch buffer for `AeRigPoseV1::query_frame_rig`.
// Validates `bone_count <= 64`, `morph_count <= 64`, scratch capacity, and `ae_rig_frame_desc_v1_validate`.
// Fail-closed: does not touch `scratch_buf` or `out_desc` on any error.
[[nodiscard]] RigBridgeDiagnostics packRigFrameDescV1(
    uint32_t object_id,
    uint32_t instance_index,
    uint32_t mesh_id,
    const AeRigDualQuatV1* curr_bones,
    const AeRigDualQuatV1* prev_bones_opt,
    uint32_t bone_count,
    const float* curr_morphs_opt,
    const float* prev_morphs_opt,
    uint32_t morph_count,
    void* scratch_buf,
    uint32_t scratch_bytes,
    AeRigFrameDescV1& out_desc) noexcept;

} // namespace ae::anim
