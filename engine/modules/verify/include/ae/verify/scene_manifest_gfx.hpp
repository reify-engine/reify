#pragma once
// ae/verify/scene_manifest_gfx.hpp — Binds validated `reify.scene_manifest/1` assets and
// optional `rig_pose_v1` per-instance poses/morphs onto Vulkan `T1Renderer` AND Metal `T1MetalRenderer`.

#include "ae/json.hpp"
#include "ae/rig_pose_v1.h"
#include "ae/verify/scene_manifest.hpp"

#if defined(AE_CLI_HAS_GFX_INSPECT) || (defined(AE_HAS_GFX) && !defined(__APPLE__))
#define AE_VERIFY_HAS_VULKAN_T1 1
#include "ae/gfx/t1_renderer.hpp"
#include "ae/gfx/t1_types.hpp"
#endif

#if defined(AE_CLI_HAS_METAL_GFX) || (defined(AE_HAS_GFX) && defined(__APPLE__))
#define AE_VERIFY_HAS_METAL_T1 1
#include "ae/gfx/t1_metal.hpp"
#include "ae/gfx/t1_types.hpp"
#endif

#if defined(AE_VERIFY_HAS_VULKAN_T1) || defined(AE_VERIFY_HAS_METAL_T1)
#include <array>
#include <cstdint>
#include <memory>
#include <string>
#include <unordered_map>
#include <vector>

namespace ae::ui {
class FontAtlas;
}

namespace ae::verify {

struct SceneManifestMeshBounds {
    uint32_t             mesh_id    = 0u;
    std::array<float, 3> aabb_min   = {-0.5f, -0.5f, -0.5f};
    std::array<float, 3> aabb_max   = { 0.5f,  0.5f,  0.5f};
    bool                 is_skinned = false;
    uint32_t             bone_count = 0u;
};

struct SceneManifestSkinnedPoseSample {
    bool                                 ok = false;
    bool                                 used_bind_pose = false;
    std::string                          error_message;
    int32_t                              clip_index = -1;
    std::string                          clip_name;
    float                                sampled_time_sec = 0.0f;
    float                                normalized_phase = 0.0f;
    std::vector<ae::gfx::T1DualQuat>     bones;
    std::vector<std::array<float, 3>>    joint_positions_local;
    std::vector<uint32_t>                extremity_joint_indices; // Leaf/end-effector joint indices for 3D trajectories
    std::array<float, 3>                 aabb_min = {-0.5f, 0.0f, -0.5f};
    std::array<float, 3>                 aabb_max = { 0.5f, 1.8f,  0.5f};
};

struct SceneManifestSkinnedActor {
    struct Impl;
    uint32_t              mesh_id          = 0u;
    uint32_t              bone_count       = 0u;
    uint32_t              clip_count       = 0u;
    int32_t               default_clip_idx = -1;
    float                 clip_fps         = 60.0f;
    bool                  loop             = true;
    bool                  has_fixed_phase  = false;
    float                 fixed_phase      = 0.0f;
    std::shared_ptr<Impl> impl;
};

struct SceneManifestBindResult {
    bool                                   ok                        = false;
    std::string                            error_code;
    std::string                            error_message;
    uint32_t                               meshes_registered         = 0u;
    uint32_t                               skinned_meshes_registered = 0u;
    uint32_t                               anim_clips_bound          = 0u;
    uint32_t                               textures_uploaded         = 0u;
    uint32_t                               materials_registered      = 0u;
    uint32_t                               ui_textures_uploaded      = 0u;
    bool                                   font_loaded               = false;
    std::string                            resolved_font_path;
    bool                                   atmosphere_applied        = false;
    ae::gfx::T1SceneAtmosphere             atmosphere{};
    std::vector<SceneManifestMeshBounds>   mesh_bounds;
    std::vector<SceneManifestSkinnedActor> skinned_actors;

    [[nodiscard]] const SceneManifestSkinnedActor* find_skinned_actor(uint32_t mesh_id) const noexcept {
        for (const auto& sa : skinned_actors) {
            if (sa.mesh_id == mesh_id) return &sa;
        }
        return nullptr;
    }

    [[nodiscard]] const SceneManifestMeshBounds* find_mesh_bounds(uint32_t mesh_id) const noexcept {
        for (const auto& mb : mesh_bounds) {
            if (mb.mesh_id == mesh_id) return &mb;
        }
        return nullptr;
    }
};

// Optional `ae_rig_pose_v1_entry` sidecar probe result (0 modifications to frozen `abi_v3.h`).
struct ProbedRigPoseV1 {
    bool               present       = false;
    bool               valid         = false;
    int                validation_rc = AE_RIG_POSE_OK;
    const AeRigPoseV1* api           = nullptr;
};

[[nodiscard]] ProbedRigPoseV1 probeRigPoseV1FromSymbol(void* raw_sym) noexcept;

// Persistent pool of cloned skinned mesh slots so multiple instances sharing a base `mesh_id`
// receive independent deformed VBO slices and independent morph target weights across frames.
struct SkinnedMeshSlotPool {
    std::unordered_map<uint32_t, std::vector<uint32_t>> slots_by_base_mesh;
    void clear() noexcept { slots_by_base_mesh.clear(); }
};

struct RigPoseApplyReport {
    bool        ok                   = true;
    std::string error_message;
    uint32_t    instances_posed      = 0u;
    uint32_t    instances_morphed    = 0u;
    uint32_t    cloned_slots_used    = 0u;
    uint32_t    overrides_matched    = 0u;
    uint64_t    resolved_rig_hash_64 = 0ULL;
};

// Deterministically sample a bound skinned GLB actor's bone palette (`T1DualQuat[]`) & local joint positions
// at either simulation `tick` (with `tick_hz` fallback) or explicit normalized phase `phi in [0, 1]`.
SceneManifestSkinnedPoseSample sampleManifestSkinnedActorPose(
    const SceneManifestSkinnedActor& actor,
    uint64_t tick,
    uint32_t tick_hz,
    const std::string& clip_override = "",
    bool has_phase_override = false,
    float phase_override = 0.0f);

// Serialize `ae::gfx::SubmissionLedger` to structured JSON (0 silent drops).
Json submissionLedgerToJson(const ae::gfx::SubmissionLedger& ledger);

// Build standard procedural ReifyVertex meshes ("unit_cube" | "box" | "plane").
bool buildProceduralReifyMesh(const std::string& preset,
                              const std::array<float, 3>& size,
                              float uv_scale,
                              uint32_t mat_id,
                              std::vector<ae::gfx::ReifyVertex>& out_verts,
                              std::vector<uint32_t>& out_indices);

#if defined(AE_VERIFY_HAS_VULKAN_T1)
// Automatically evaluate and submit GPU DQS bone palettes for all skinned manifest instances in `rec`
// that do not already carry an explicit bone palette offset.
uint32_t applyManifestSkinPosesToRecorder(
    const SceneManifestBindResult& bind_res,
    ae::gfx::T1FrameRecorder& rec,
    uint64_t tick,
    uint32_t tick_hz,
    const std::string& clip_override = "",
    bool has_phase_override = false,
    float phase_override = 0.0f,
    std::vector<SceneManifestSkinnedPoseSample>* out_instance_samples = nullptr,
    bool force_override_pose = false,
    std::string* out_error = nullptr);

// Unified rig pose + morph target applicator shared identically by `reify play`, `reify inspect`,
// and `reify vision-sheet`. Evaluates optional `ae_rig_pose_v1_entry` per-instance Dual-Quaternions,
// `(clip_index, phase_q32)` overrides, and morph weights, cloning shared skinned mesh slots on demand.
RigPoseApplyReport applyUnifiedRigPosesToVulkanRecorder(
    const SceneManifestBindResult& bind_res,
    ae::gfx::T1Renderer& renderer,
    SkinnedMeshSlotPool& slot_pool,
    ae::gfx::T1FrameRecorder& rec,
    const ProbedRigPoseV1* rig_pose,
    const void* state_buf,
    const void* prev_state_buf,
    double alpha,
    uint64_t tick,
    uint32_t tick_hz,
    const std::string& clip_override = "",
    bool has_phase_override = false,
    float phase_override = 0.0f,
    std::vector<SceneManifestSkinnedPoseSample>* out_instance_samples = nullptr,
    bool force_override_pose = false);

// Fail-closed bind of all declared GLB/procedural meshes, KTX2/PNG textures, PBR materials,
// UI textures, TTF font atlas, and atmosphere parameters onto Vulkan `T1Renderer`.
SceneManifestBindResult bindSceneManifestToT1Renderer(
    const SceneManifest& manifest,
    ae::gfx::T1Renderer& renderer,
    const std::string& font_override_path,
    const std::vector<std::string>& ui_texts,
    ae::ui::FontAtlas* out_font_atlas = nullptr);

// Apply optional manifest `ui_causal` sidecar entries onto `rec` without modifying ABI v3 structs.
uint32_t applyManifestUiCausalToRecorder(
    const SceneManifest& manifest,
    ae::gfx::T1FrameRecorder& rec);
#endif

#if defined(AE_VERIFY_HAS_METAL_T1)
// Validate that requested tier string ("T1"|"T2"|"T3") is supported on Apple Silicon Metal (`T1` only).
// Returns false and populates `out_error` with `UNSUPPORTED_TIER_ON_BACKEND: ...` for T2/T3.
[[nodiscard]] bool validateMetalRequestedTier(
    const std::string& tier_str,
    ae::gfx::QualityTier& out_tier,
    std::string& out_error);

// Apply optional manifest `ui_causal` sidecar entries onto Metal `rec` without modifying ABI v3 structs.
uint32_t applyManifestUiCausalToMetalRecorder(
    const SceneManifest& manifest,
    ae::gfx::T1MetalFrameRecorder& rec);

// Query a single pixel from a Metal `InspectCapture` using the unified `CausalReverseQuery` schema
// (`reify.inspect_pixel/1`, `hit_kind` including `ui_overlay`, and full `provenance` block).
Json buildMetalInspectPixelJson(
    const ae::gfx::InspectCapture& capture,
    int64_t rx,
    int64_t ry,
    bool* out_oob = nullptr);

// Fail-closed bind of all declared GLB/procedural meshes, KTX2/PNG textures, PBR materials,
// UI textures, TTF font atlas, and atmosphere parameters onto Apple Silicon `T1MetalRenderer`.
SceneManifestBindResult bindSceneManifestToT1MetalRenderer(
    const SceneManifest& manifest,
    ae::gfx::T1MetalRenderer& renderer,
    const std::string& font_override_path,
    const std::vector<std::string>& ui_texts,
    ae::ui::FontAtlas* out_font_atlas = nullptr);

// Unified rig pose + morph target applicator for Apple Silicon Metal (`T1MetalRenderer`).
RigPoseApplyReport applyUnifiedRigPosesToMetalRecorder(
    const SceneManifestBindResult& bind_res,
    ae::gfx::T1MetalRenderer& renderer,
    SkinnedMeshSlotPool& slot_pool,
    ae::gfx::T1MetalFrameRecorder& rec,
    const ProbedRigPoseV1* rig_pose,
    const void* state_buf,
    const void* prev_state_buf,
    double alpha,
    uint64_t tick,
    uint32_t tick_hz,
    const std::string& clip_override = "",
    bool has_phase_override = false,
    float phase_override = 0.0f,
    std::vector<SceneManifestSkinnedPoseSample>* out_instance_samples = nullptr,
    bool force_override_pose = false);
#endif

} // namespace ae::verify
#endif
