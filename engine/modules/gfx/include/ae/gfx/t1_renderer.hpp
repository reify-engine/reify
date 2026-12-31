#pragma once
// ae/gfx/t1_renderer.hpp — First-Class Reify T1 Non-Mesh-Shader Indexed Raster Renderer
// - Single VkDevice + Optional VK_KHR_swapchain + On-Demand Offscreen Readback
// - Direct AeFrameRecorderV3 consumer (build_frame -> GPU scene table -> T1 draw)
// - Unified 64B ReifyVertex buffer (procedural + 32-bone GPU DQS + external glTF 2.0/GLB)
// - 3-Cascade CSM PCF + Real 3D Depth Screen-Space Contact Shadow (SSCS)
// - 2D UTF-8 Hangul MSDF/SDF UI Overlay Compositor

#include "ae/abi_v3.h"
#include "ae/gfx/inspect_causal.hpp"
#include "ae/gfx/why_invisible.hpp"
#include "ae/gfx/t1_rhi.hpp"
#include "ae/gfx/t1_types.hpp"

#if defined(AE_ENABLE_VULKAN) || (defined(__has_include) && __has_include(<vulkan/vulkan.h>))

#include <array>
#include <cstdint>
#include <functional>
#include <memory>
#include <span>
#include <string>
#include <unordered_map>
#include <vector>

namespace ae::shade {
class ShaderHotReloader;
class DeferredPipelineQueue;
} // namespace ae::shade

namespace ae::gfx {

#ifndef AE_GFX_ASSET_HANDLE_DEFINED
#define AE_GFX_ASSET_HANDLE_DEFINED

// 32-bit generational asset handle (20-bit slot index + 12-bit generation in [1..4095], 0 = invalid).
// Shared identically between Vulkan T1Renderer and Apple Metal T1MetalRenderer.
struct T1MeshHandle {
    uint32_t raw = 0u;

    [[nodiscard]] static constexpr T1MeshHandle make(uint32_t slot, uint32_t gen) noexcept {
        if (slot >= 0x00100000u || gen == 0u) return T1MeshHandle{0u};
        const uint32_t g12 = ((gen - 1u) % 4095u) + 1u;
        return T1MeshHandle{(g12 << 20) | (slot & 0x000FFFFFu)};
    }
    [[nodiscard]] constexpr uint32_t slot() const noexcept { return raw & 0x000FFFFFu; }
    [[nodiscard]] constexpr uint32_t generation() const noexcept { return (raw >> 20) & 0x0FFFu; }
    [[nodiscard]] constexpr bool     valid() const noexcept {
        return raw != 0u && raw != T1_INVALID_INDEX && generation() != 0u;
    }
    [[nodiscard]] constexpr explicit operator bool() const noexcept { return valid(); }
    [[nodiscard]] constexpr bool operator==(const T1MeshHandle& o) const noexcept { return raw == o.raw; }
    [[nodiscard]] constexpr bool operator!=(const T1MeshHandle& o) const noexcept { return raw != o.raw; }
};
static_assert(sizeof(T1MeshHandle) == 4u, "T1MeshHandle must be 32 bits");

struct T1TextureHandle {
    uint32_t raw = 0u;

    [[nodiscard]] static constexpr T1TextureHandle make(uint32_t slot, uint32_t gen) noexcept {
        if (slot >= 0x00100000u || gen == 0u) return T1TextureHandle{0u};
        const uint32_t g12 = ((gen - 1u) % 4095u) + 1u;
        return T1TextureHandle{(g12 << 20) | (slot & 0x000FFFFFu)};
    }
    [[nodiscard]] constexpr uint32_t slot() const noexcept { return raw & 0x000FFFFFu; }
    [[nodiscard]] constexpr uint32_t generation() const noexcept { return (raw >> 20) & 0x0FFFu; }
    [[nodiscard]] constexpr bool     valid() const noexcept {
        return raw != 0u && raw != T1_INVALID_INDEX && generation() != 0u;
    }
    [[nodiscard]] constexpr explicit operator bool() const noexcept { return valid(); }
    [[nodiscard]] constexpr bool operator==(const T1TextureHandle& o) const noexcept { return raw == o.raw; }
    [[nodiscard]] constexpr bool operator!=(const T1TextureHandle& o) const noexcept { return raw != o.raw; }
};
static_assert(sizeof(T1TextureHandle) == 4u, "T1TextureHandle must be 32 bits");

struct T1AssetLifecycleStats {
    uint32_t live_static_meshes        = 0u;
    uint32_t live_skinned_meshes       = 0u;
    uint32_t live_material_textures    = 0u;
    uint32_t pending_deferred_reclaims = 0u;
    uint64_t total_deferred_enqueued   = 0u;
    uint64_t total_deferred_reclaimed  = 0u;
    uint64_t stale_handle_rejections   = 0u;
    uint32_t vbo_used_verts            = 0u;
    uint32_t ibo_used_indices          = 0u;
    uint32_t skin_bind_used_verts      = 0u;
    uint32_t skin_prev_used_verts      = 0u;
    uint32_t morph_delta_used_elems    = 0u;
    uint32_t vbo_high_water_verts      = 0u;
    uint32_t ibo_high_water_indices    = 0u;
    uint32_t deferred_frame_window     = 3u;
};

#endif // AE_GFX_ASSET_HANDLE_DEFINED

enum class T1ShaderSlot : uint8_t {
    T1_RASTER_FRAG      = 0,
    T1_SHADE_SSCS_COMP  = 1,
    T1_UI_OVERLAY_COMP  = 2,
    T2_RESOLVE_COMP     = 3,
    T3_SHADE_HDR_COMP   = 4,
};

struct T1ShaderHotSwapResult {
    bool        ok                   = false;
    bool        cache_hit            = false;
    bool        rolled_back          = false;
    double      compile_ms           = 0.0;
    double      pso_create_ms        = 0.0;
    double      total_ms             = 0.0;
    size_t      pending_retired_psos = 0u;
    std::string source_sha256;
    std::string error_message;
};

struct T1RendererConfig {
    uint32_t    width               = 1920u;
    uint32_t    height              = 1080u;
    uint32_t    output_width        = 0u;    // 0 => same as width (for T3 1440p->4K: 3840)
    uint32_t    output_height       = 0u;    // 0 => same as height (for T3 1440p->4K: 2160)
    QualityTier max_tier            = QualityTier::T1; // Allocates ONLY up to max_tier (T1 keeps <250 MiB!)
    QualityTier active_tier            = QualityTier::T1; // Runtime switchable <= max_tier on identical scene table!
    uint32_t    csm_resolution         = 2048u;
    uint32_t    local_shadow_atlas_res = T1_LOCAL_SHADOW_ATLAS_RES; // 4096x4096 D32_SFLOAT (8x8 x 512px tiles)
    uint32_t    local_shadow_tile_res  = T1_LOCAL_SHADOW_TILE_RES;
    uint32_t    max_local_shadow_views = T1_LOCAL_SHADOW_MAX_VIEWS;
    uint32_t    max_vertices           = 262144u;
    uint32_t    max_indices         = 786432u;
    uint32_t    max_skin_bind_verts = 65536u;
    uint32_t    max_skin_out_verts  = 0u;    // 0 => max_skin_bind_verts (set larger for 100 skinned actors!)
    uint32_t    max_bones_total     = 4096u;
    uint32_t    max_instances       = 2048u; // Up to T1_MAX_GPU_INSTANCES (65,536)
    uint32_t    max_meshes          = 4096u; // Up to T1_MAX_GPU_MESHES (8,192)
    uint32_t    max_materials       = 512u;
    uint32_t    max_ui_cmds         = 4096u;
    uint32_t    max_meshlets        = 131072u;
    uint32_t    max_meshlet_verts   = 4194304u;
    uint32_t    max_meshlet_tris    = 4194304u; // uint32 words
    uint32_t    max_global_meshlets = 524288u;  // total instanced meshlets per frame
    uint32_t    gi_rays_per_pixel   = 1u;
    bool        enable_hiz_cull     = true;
    bool        enable_cone_cull    = true;
    bool        enable_froxel_vol   = true;
    bool        enable_translucent  = true;
    bool        enable_gi           = true;
    bool        enable_inspect      = false; // Allocates 6-channel inspect targets/pipelines ONLY when true (0 cost when false!)
    bool        strict_submission   = false; // Fail-closed render_frame() when SubmissionLedger records any drop/OOB/invalid ID
    T1AaMode    aa_mode             = T1AaMode::None; // Anti-aliasing mode across T1/T2/T3 (None, Fxaa, Taa)
#ifdef AE_SHADER_SPV_DIR
    std::string shader_spv_dir      = AE_SHADER_SPV_DIR; // relocatable SDK/build SPIR-V dir via Reify::ae_gfx
#else
    std::string shader_spv_dir; // defaults to AE_SHADER_SPV_DIR if empty
#endif
#ifdef AE_SHADER_SRC_DIR
    std::string shader_src_dir      = AE_SHADER_SRC_DIR; // relocatable GLSL include dir for runtime hot_swap_shader
#else
    std::string shader_src_dir;
#endif
};

struct T1MeshAllocation {
    uint32_t mesh_id         = 0u;
    uint32_t generation      = 1u;
    uint32_t vertex_offset   = 0u;
    uint32_t vertex_count    = 0u;
    uint32_t vertex_capacity = 0u;
    uint32_t index_offset    = 0u;
    uint32_t index_count     = 0u;
    uint32_t index_capacity  = 0u;
    uint32_t meshlet_offset  = 0u;
    uint32_t meshlet_count   = 0u;
    float    bound_sphere[4] = {0.0f, 0.0f, 0.0f, 1.0f}; // local xyz, r
    bool     alive           = true;
    bool     pending_retire  = false;
    bool     is_skinned      = false;
    uint32_t skin_slot       = T1_INVALID_INDEX;
    uint32_t blas_index      = T1_INVALID_INDEX;
    uint32_t default_mat_id  = 0u;
    uint64_t created_frame   = 0u;
};

struct T1SkinMeshAllocation {
    uint32_t skin_slot            = 0u;
    uint32_t mesh_id              = 0u;
    uint32_t bind_offset          = 0u;
    uint32_t bind_capacity        = 0u;
    uint32_t vertex_count         = 0u;
    uint32_t out_vertex_offset    = 0u; // slot in unified ReifyVertex buffer
    uint32_t prev_vertex_offset   = 0u; // slot in unified_prev_vbo_ for exact skinned motion vectors
    uint32_t prev_capacity        = 0u;
    uint32_t bone_count           = 32u;
    uint32_t morph_delta_offset   = 0u; // element offset in morph_delta_buf_ (target_count * vertex_count)
    uint32_t morph_delta_capacity = 0u;
    uint32_t morph_target_count   = 0u; // 0..T1_MAX_MORPH_TARGETS (64)
    uint32_t geom_lease_id        = T1_INVALID_INDEX; // Refcounted shared IBO + bind-pose lease
    uint32_t morph_lease_id       = T1_INVALID_INDEX; // Independent refcounted morph-delta slice lease
    bool     owns_bind_and_ibo    = true;
    bool     alive                = true;
};

// Optional UTF-8 text expander hook so AeFrameRecorderV3::push_2d_text_utf8 can emit MSDF glyph quads
// using ae::ui::FontAtlas without forcing ae_gfx to link ae_ui when UI is not requested.
using T1TextExpandCallback = std::function<void(
    const AeFrame2DTextV3& desc,
    const char* utf8_bytes,
    std::vector<T1UiDrawCmdGpu>& out_cmds)>;

// =========================================================================
// AeFrameRecorderV3 Consumer — Exact C ABI v3 Receiver for build_frame()
// =========================================================================
class T1FrameRecorder {
public:
    T1FrameRecorder();

    void reset(uint32_t default_w, uint32_t default_h);
    void set_text_expander(T1TextExpandCallback cb) { text_expander_ = std::move(cb); }

    // Populate C ABI v3 function table for passing straight into game->build_frame(..., &rec, this)
    [[nodiscard]] AeFrameRecorderV3 make_v3_table() const noexcept;

    // Submit 32-bone dual-quaternion pose palette; returns bone_offset to place in AeFrameInstance3DV3::skin_pose_offset
    uint32_t push_skin_pose(const T1DualQuat* curr_bones, const T1DualQuat* prev_bones, uint32_t bone_count);
    // Look up registered palette bone count at a skin_pose_offset (returns false when using external zero-copy bone span).
    [[nodiscard]] bool lookup_skin_palette_bone_count(uint32_t offset, uint32_t& out_bone_count) const noexcept;

    // Submit per-mesh morph target (blendshape) weights for this frame (evaluated pre-skinning in GPU compute).
    struct MorphWeightPair {
        std::vector<float> curr;
        std::vector<float> prev;
    };
    void set_skinned_morph_weights(uint32_t mesh_id, const float* weights, uint32_t weight_count,
                                   const float* prev_weights = nullptr);
    void set_skinned_morph_weights(uint32_t mesh_id, std::span<const float> weights,
                                   std::span<const float> prev_weights = {}) {
        set_skinned_morph_weights(mesh_id, weights.data(), static_cast<uint32_t>(weights.size()),
                                  prev_weights.empty() ? nullptr : prev_weights.data());
    }
    [[nodiscard]] const std::unordered_map<uint32_t, MorphWeightPair>& morph_weights_map() const noexcept {
        return morph_weights_;
    }

    // Direct append of pre-built 2D UI draw commands (e.g. from ae::ui::AeUiDrawList)
    void push_ui_cmd(const T1UiDrawCmdGpu& cmd);
    void push_ui_cmd(const T1UiDrawCmdGpu& cmd, const CausalMeta& meta);

    // Causal provenance tagging (Track R3-B & C12: attaches draw_index -> entity -> cause_event_id -> cause_tick)
    void set_causal_context(uint64_t cause_event_id, uint64_t cause_tick, uint32_t entity_id_override = 0u);
    void clear_causal_context();
    void set_instance_causal(size_t inst_index, uint32_t entity_id, uint64_t cause_event_id, uint64_t cause_tick);
    void set_ui_cmd_causal(size_t ui_index, uint32_t entity_id, uint64_t cause_event_id, uint64_t cause_tick);

    // C12 2D Rect/Image/Text sidecar causal mapping (ABI v3 0-byte unchanged!)
    struct UiElemCausalBinding {
        uint32_t elem_id        = T1_INVALID_INDEX;
        uint32_t ui_cmd_index   = T1_INVALID_INDEX;
        uint32_t entity_id      = 0u;
        uint64_t cause_event_id = 0u;
        uint64_t cause_tick     = 0u;
    };
    void bind_ui_elem_causal(uint32_t elem_id, uint32_t entity_id, uint64_t cause_event_id, uint64_t cause_tick = 0u);
    void bind_ui_cmd_causal_slot(uint32_t ui_cmd_index, uint32_t entity_id, uint64_t cause_event_id, uint64_t cause_tick = 0u);
    void clear_ui_elem_causal() noexcept { ui_elem_causal_bindings_.clear(); }
    void push_2d_rect_with_causal(const AeFrame2DRectV3& rect, uint32_t entity_id, uint64_t cause_event_id, uint64_t cause_tick = 0u);
    void push_2d_image_with_causal(const AeFrame2DImageV3& img, uint32_t entity_id, uint64_t cause_event_id, uint64_t cause_tick = 0u);
    void set_soa_causal_span(const CausalMeta* ptr, uint32_t count) noexcept {
        ext_soa_causal_       = ptr;
        ext_soa_causal_count_ = count;
    }

    [[nodiscard]] const std::vector<CausalMeta>&          instance_causal()  const noexcept { return inst_causal_; }
    [[nodiscard]] const std::vector<CausalMeta>&          ui_causal()        const noexcept { return ui_causal_; }
    [[nodiscard]] const std::vector<UiElemCausalBinding>& ui_elem_bindings() const noexcept { return ui_elem_causal_bindings_; }
    [[nodiscard]] const CausalMeta*                       ext_soa_causal()       const noexcept { return ext_soa_causal_; }
    [[nodiscard]] uint32_t                                ext_soa_causal_count() const noexcept { return ext_soa_causal_count_; }

    // C10 GPU-Driven Compact SoA Batch (48B AeMat3x4 + 32B AeGpuInstanceMeta, dirty-slot delta upload)
    void set_scene_delta_batch(const AeSceneDeltaBatch& batch) noexcept {
        delta_batch_ = batch;
        has_delta_batch_ = true;
    }
    void clear_scene_delta_batch() noexcept {
        delta_batch_ = AeSceneDeltaBatch{};
        has_delta_batch_ = false;
    }
    [[nodiscard]] bool                     has_scene_delta_batch() const noexcept { return has_delta_batch_; }
    [[nodiscard]] const AeSceneDeltaBatch& scene_delta_batch()     const noexcept { return delta_batch_; }

    // Zero-copy span views for high-throughput C10 frames (avoids per-frame vector copies of 2,048 lights / 4,096 UI / 32,000 bones)
    void set_lights_gpu_span(const T1LightGpu* ptr, uint32_t count) noexcept {
        ext_lights_gpu_ = ptr;
        ext_lights_gpu_count_ = count;
    }
    void set_ui_cmds_span(const T1UiDrawCmdGpu* ptr, uint32_t count) noexcept {
        ext_ui_cmds_ = ptr;
        ext_ui_cmds_count_ = count;
    }
    void set_skin_bones_span(const T1DualQuat* curr_ptr, const T1DualQuat* prev_ptr, uint32_t count) noexcept {
        ext_curr_bones_ = curr_ptr;
        ext_prev_bones_ = prev_ptr ? prev_ptr : curr_ptr;
        ext_bones_count_ = count;
    }
    [[nodiscard]] const T1LightGpu*     ext_lights_gpu()       const noexcept { return ext_lights_gpu_; }
    [[nodiscard]] uint32_t              ext_lights_gpu_count() const noexcept { return ext_lights_gpu_count_; }
    [[nodiscard]] const T1UiDrawCmdGpu* ext_ui_cmds()          const noexcept { return ext_ui_cmds_; }
    [[nodiscard]] uint32_t              ext_ui_cmds_count()    const noexcept { return ext_ui_cmds_count_; }
    [[nodiscard]] const T1DualQuat*     ext_curr_bones()       const noexcept { return ext_curr_bones_; }
    [[nodiscard]] const T1DualQuat*     ext_prev_bones()       const noexcept { return ext_prev_bones_; }
    [[nodiscard]] uint32_t              ext_bones_count()      const noexcept { return ext_bones_count_; }

    // Set caller-supplied scene atmosphere (zero hardcoded look constants in engine/modules/gfx)
    void set_atmosphere(const T1SceneAtmosphere& atm) { atmosphere_ = atm; }
    void set_time_sec(float t) { time_sec_ = t; }
    void set_character_shadows_enabled(bool enabled) { character_shadows_enabled_ = enabled; }
    void set_csm_enabled(bool enabled) { csm_enabled_ = enabled; }
    void set_local_shadows_enabled(bool enabled) { local_shadows_enabled_ = enabled; }
    void set_sscs_enabled(bool enabled) { sscs_enabled_ = enabled; }

    // Push a light with explicit per-light shadow casting and shadow near-plane control (casts shadows by default)
    bool push_light(const AeFrameLightV3& light, bool cast_shadows = true, float shadow_near_m = 0.0f);
    // Push a light with extended area-light shape, dimensions, tangent axis, and shadow near-plane
    bool push_area_light(const AeFrameLightV3& light, const T1LightExtDesc& ext);
    void set_projection(const T1CameraProjection& p) noexcept { projection_ = p; }
    void set_ortho(bool is_ortho, float ortho_half_height = 2.0f) noexcept {
        projection_.is_ortho          = is_ortho;
        projection_.ortho_half_height = ortho_half_height;
    }
    void set_camera_override(const AeFrameCameraV3& cam) noexcept { camera_ = cam; }
    void set_shade_mode(uint32_t mode) noexcept { shade_mode_ = mode; }
    void clear_instances() noexcept { instances_.clear(); inst_causal_.clear(); }
    void clear_ui_cmds() noexcept { ui_cmds_.clear(); ui_causal_.clear(); }
    void push_instance_3d(const AeFrameInstance3DV3& inst, const CausalMeta* meta = nullptr) {
        instances_.push_back(inst);
        if (meta) {
            inst_causal_.push_back(*meta);
        } else {
            CausalMeta cm{};
            cm.entity_id = inst.instance_id;
            inst_causal_.push_back(cm);
        }
    }
    [[nodiscard]] std::vector<AeFrameInstance3DV3>& mutable_instances() noexcept { return instances_; }
    [[nodiscard]] std::vector<AeFrameLightV3>&      mutable_lights() noexcept { return lights_; }

    [[nodiscard]] const AeFrameCameraV3&                  camera() const noexcept { return camera_; }
    [[nodiscard]] const T1CameraProjection&               projection() const noexcept { return projection_; }
    [[nodiscard]] uint32_t                                shade_mode() const noexcept { return shade_mode_; }
    [[nodiscard]] const std::vector<AeFrameInstance3DV3>& instances() const noexcept { return instances_; }
    [[nodiscard]] const std::vector<AeFrameLightV3>&      lights() const noexcept { return lights_; }
    [[nodiscard]] const std::vector<uint8_t>&             light_cast_shadows() const noexcept { return light_cast_shadows_; }
    [[nodiscard]] const std::vector<T1LightExtDesc>&      light_exts() const noexcept { return light_exts_; }
    [[nodiscard]] const std::vector<T1DualQuat>&          curr_bones() const noexcept { return curr_bones_; }
    [[nodiscard]] const std::vector<T1DualQuat>&          prev_bones() const noexcept { return prev_bones_; }
    [[nodiscard]] const std::vector<T1UiDrawCmdGpu>&      ui_cmds() const noexcept { return ui_cmds_; }
    [[nodiscard]] const std::vector<AeAudioEventV3>&      audio_events() const noexcept { return audio_events_; }
    [[nodiscard]] const T1SceneAtmosphere&                atmosphere() const noexcept { return atmosphere_; }
    [[nodiscard]] float                                   time_sec() const noexcept { return time_sec_; }
    [[nodiscard]] bool                                    character_shadows_enabled() const noexcept { return character_shadows_enabled_; }
    [[nodiscard]] bool                                    csm_enabled() const noexcept { return csm_enabled_; }
    [[nodiscard]] bool                                    local_shadows_enabled() const noexcept { return local_shadows_enabled_; }
    [[nodiscard]] bool                                    sscs_enabled() const noexcept { return sscs_enabled_; }
    [[nodiscard]] uint32_t                                dropped_light_count() const noexcept { return dropped_light_count_; }

private:
    static int cb_set_camera(void* ctx, const AeFrameCameraV3* cam);
    static int cb_push_instance_3d(void* ctx, const AeFrameInstance3DV3* inst);
    static int cb_push_light(void* ctx, const AeFrameLightV3* light);
    static int cb_push_2d_rect(void* ctx, const AeFrame2DRectV3* rect);
    static int cb_push_2d_image(void* ctx, const AeFrame2DImageV3* img);
    static int cb_push_2d_text_utf8(void* ctx, const AeFrame2DTextV3* desc, const char* utf8_bytes);
    static int cb_push_audio_event(void* ctx, const AeAudioEventV3* ev);

    AeFrameCameraV3                  camera_{};
    std::vector<AeFrameInstance3DV3> instances_;
    std::vector<CausalMeta>          inst_causal_;
    std::vector<AeFrameLightV3>      lights_;
    std::vector<uint8_t>             light_cast_shadows_;
    std::vector<T1LightExtDesc>      light_exts_;
    std::vector<T1DualQuat>          curr_bones_;
    std::vector<T1DualQuat>          prev_bones_;
    struct SkinPaletteRange {
        uint32_t offset     = 0u;
        uint32_t bone_count = 0u;
    };
    std::vector<SkinPaletteRange>    skin_palette_ranges_;
    std::unordered_map<uint32_t, MorphWeightPair> morph_weights_;
    std::vector<T1UiDrawCmdGpu>      ui_cmds_;
    std::vector<CausalMeta>          ui_causal_;
    std::vector<AeAudioEventV3>      audio_events_;
    T1SceneAtmosphere                atmosphere_{};
    T1CameraProjection               projection_{};
    uint32_t                         shade_mode_                = T1_SHADE_MODE_PBR;
    T1TextExpandCallback             text_expander_;
    uint64_t                         active_cause_event_id_  = 0u;
    uint64_t                         active_cause_tick_      = 0u;
    uint32_t                         active_entity_override_ = 0u;
    float                            time_sec_                  = 0.0f;
    bool                             character_shadows_enabled_ = true;
    bool                             csm_enabled_               = true;
    bool                             local_shadows_enabled_     = true;
    bool                             sscs_enabled_              = true;
    uint32_t                         dropped_light_count_       = 0u;
    AeSceneDeltaBatch                delta_batch_{};
    bool                             has_delta_batch_           = false;
    const T1LightGpu*                ext_lights_gpu_            = nullptr;
    uint32_t                         ext_lights_gpu_count_      = 0u;
    const T1UiDrawCmdGpu*            ext_ui_cmds_               = nullptr;
    uint32_t                         ext_ui_cmds_count_         = 0u;
    const T1DualQuat*                ext_curr_bones_            = nullptr;
    const T1DualQuat*                ext_prev_bones_            = nullptr;
    uint32_t                         ext_bones_count_           = 0u;
    std::vector<UiElemCausalBinding> ui_elem_causal_bindings_;
    const CausalMeta*                ext_soa_causal_            = nullptr;
    uint32_t                         ext_soa_causal_count_      = 0u;
};

// Multi-view single-command-buffer tile specification (C15 Vision Sheet / Contact Sheet batching).
// Uses VK_DYNAMIC_STATE_VIEWPORT + VK_DYNAMIC_STATE_SCISSOR with 0 geometry re-uploads.
struct T1BatchedViewSpec {
    AeFrameCameraV3        camera{};
    T1CameraProjection     projection{};
    uint32_t               vp_x           = 0u;
    uint32_t               vp_y           = 0u;
    uint32_t               vp_w           = 512u;
    uint32_t               vp_h           = 512u;
    uint32_t               shade_mode     = T1_SHADE_MODE_PBR;
    bool                   csm_enabled    = true;
    bool                   sscs_enabled   = true;
    // Optional per-view scene override (instances + skin poses) for multi-tick motion-strip batching.
    const T1FrameRecorder* scene_override = nullptr;
};

// =========================================================================
// Main T1 Indexed Raster Renderer
// =========================================================================
class SweepRenderer;

class T1Renderer {
    friend class SweepRenderer;
public:
    T1Renderer();
    ~T1Renderer();

    T1Renderer(const T1Renderer&) = delete;
    T1Renderer& operator=(const T1Renderer&) = delete;

    [[nodiscard]] bool init(T1VulkanDevice& dev, const T1RendererConfig& cfg, std::string& out_error);
    void shutdown();

    // Scene table registration (all go into SINGLE unified 64B ReifyVertex + index buffer!)
    uint32_t register_static_mesh(const ReifyVertex* verts, uint32_t vert_count,
                                  const uint32_t* indices, uint32_t index_count,
                                  std::string* out_error = nullptr);
    [[nodiscard]] bool update_static_mesh(uint32_t mesh_id,
                                          const ReifyVertex* verts, uint32_t vert_count,
                                          const uint32_t* indices, uint32_t index_count,
                                          std::string* out_error = nullptr);
    [[nodiscard]] bool unregister_static_mesh(uint32_t mesh_id,
                                              std::string* out_error = nullptr);
    [[nodiscard]] bool unregister_skinned_mesh(uint32_t mesh_id,
                                               std::string* out_error = nullptr);
    // Generational 32-bit asset handles (20-bit slot + 12-bit generation) with 3-frame deferred GPU reclaim
    [[nodiscard]] T1MeshHandle mesh_handle(uint32_t mesh_id) const noexcept;
    [[nodiscard]] bool         is_valid_mesh_handle(T1MeshHandle handle) const noexcept;
    [[nodiscard]] bool         unload_mesh(T1MeshHandle handle, std::string* out_error = nullptr);
    [[nodiscard]] bool         update_static_mesh(T1MeshHandle handle,
                                                  const ReifyVertex* verts, uint32_t vert_count,
                                                  const uint32_t* indices, uint32_t index_count,
                                                  std::string* out_error = nullptr);
    [[nodiscard]] bool         unregister_skinned_mesh(T1MeshHandle handle,
                                                       std::string* out_error = nullptr);
    [[nodiscard]] T1TextureHandle texture_handle(uint32_t tex_slot) const noexcept;
    [[nodiscard]] bool            is_valid_texture_handle(T1TextureHandle handle) const noexcept;
    [[nodiscard]] bool            unload_texture(T1TextureHandle handle, std::string* out_error = nullptr);
    [[nodiscard]] bool            unload_material_texture(uint32_t tex_slot, std::string* out_error = nullptr);
    void                          reclaim_deferred_resources(bool force_wait_idle = false);
    [[nodiscard]] T1AssetLifecycleStats asset_lifecycle_stats() const noexcept;
    [[nodiscard]] uint64_t        velocity_cut_count() const noexcept { return velocity_cut_count_; }
    uint32_t register_skinned_mesh(const T1SkinBindVertex* bind_verts, uint32_t vert_count,
                                   const uint32_t* indices, uint32_t index_count,
                                   uint32_t bone_count,
                                   std::string* out_error = nullptr);
    // Register an 8-bone skinned (or morphable) mesh (joints[8], weights[8]); 0-bit compatible with 4-bone DQS.
    uint32_t register_skinned_mesh_8(const T1SkinBindVertex8* bind_verts, uint32_t vert_count,
                                     const uint32_t* indices, uint32_t index_count,
                                     uint32_t bone_count,
                                     std::string* out_error = nullptr);
    // Attach up to T1_MAX_MORPH_TARGETS (64) deterministic morph targets (blendshapes) to a skinned/deformable mesh.
    [[nodiscard]] bool set_mesh_morph_targets(uint32_t mesh_id,
                                              const T1MorphTargetDesc* targets,
                                              uint32_t target_count,
                                              std::string* out_error = nullptr);
    [[nodiscard]] uint32_t mesh_morph_target_count(uint32_t mesh_id) const noexcept;
    // Shares bind pose, index buffer, and meshlet topology with base_skin_mesh_id while allocating
    // a dedicated GPU-skinned ReifyVertex output + prev-frame motion slice + dynamic BLAS (for 100+ skinned actors!)
    uint32_t clone_skinned_mesh_slot(uint32_t base_skin_mesh_id,
                                     std::string* out_error = nullptr);

    // Switch active quality tier (T1 / T2 / T3) on the exact same scene table (must be <= cfg.max_tier)
    bool set_active_tier(QualityTier tier);
    [[nodiscard]] QualityTier active_tier() const noexcept { return active_tier_; }
    [[nodiscard]] QualityTier max_tier() const noexcept { return cfg_.max_tier; }
    void reset_temporal_history();
    void set_compute_sha256_on_readback(bool enabled) { compute_sha256_on_readback_ = enabled; }

    // Layer feature toggles (supports reverse-order ablation: Froxel -> Translucent -> GI)
    void set_froxel_enabled(bool enabled) { cfg_.enable_froxel_vol = enabled; }
    void set_translucent_enabled(bool enabled) { cfg_.enable_translucent = enabled; }
    void set_gi_enabled(bool enabled) { cfg_.enable_gi = enabled; }
    void set_hiz_cull_enabled(bool enabled) { cfg_.enable_hiz_cull = enabled; }
    [[nodiscard]] bool set_aa_mode(T1AaMode mode, std::string* out_error = nullptr);
    [[nodiscard]] T1AaMode aa_mode() const noexcept { return aa_mode_; }

    // Track R3-B: Runtime 6-channel inspect toggle (0 GPU overhead when false; requires cfg.enable_inspect == true)
    void set_inspect_enabled(bool enabled) { inspect_enabled_ = (enabled && inspect_ready_); }
    [[nodiscard]] bool inspect_enabled() const noexcept { return inspect_enabled_; }
    [[nodiscard]] bool inspect_ready()   const noexcept { return inspect_ready_; }

    // Submission ledger strict mode & query (zero silent drops)
    void set_strict_submission(bool enabled) noexcept { cfg_.strict_submission = enabled; }
    [[nodiscard]] bool strict_submission() const noexcept { return cfg_.strict_submission; }
    [[nodiscard]] const SubmissionLedger& last_submission_ledger() const noexcept { return last_ledger_; }
    [[nodiscard]] const SubmissionAuditLog& last_audit_log() const noexcept { return last_audit_log_; }

    // Wave 3 C12: Stage-B hardware raster occlusion probe (T1/T2/T3 shared; requires enable_inspect == true)
    // Runs on-demand AFTER render_frame(..., &capture), never in normal frames.
    [[nodiscard]] bool run_why_invisible_probe(
        const std::vector<uint32_t>& draw_indices,
        std::vector<WhyProbeResultGpu>& out_results);

    // Wave 3 C12: Complete 2-stage (Stage A CPU/UI + Stage B GPU) Why-Invisible diagnosis (`reify.why_missing/1`).
    [[nodiscard]] WhyInvisibleReport query_why_invisible(
        const InspectCapture& capture,
        const WhyInvisibleTarget& target,
        uint64_t tick = 0u,
        const std::vector<WhySimEntitySnapshot>& sim_entities = {});

    uint32_t register_material(const T1PbrMaterial& mat, std::string* out_error = nullptr);
    void     update_material(uint32_t mat_id, const T1PbrMaterial& mat);
    // Attach a 256-byte ae::surf bytecode program to a material slot (0 bytes external textures!)
    void     set_material_surf_program(uint32_t mat_id, const AeSurfProgram256& prog, bool enable_flag = true);

    // Custom GLSL Material Shader Slots (1..16) & Custom Full-Screen Post-Process Pass (Vulkan parity with Metal)
    void               set_material_custom_params(uint32_t mat_id, const void* data, size_t bytes);
    [[nodiscard]] bool set_custom_material_shader(uint32_t slot_id,
                                                  const T1CustomMaterialShaderDesc& desc,
                                                  std::string* out_error = nullptr);
    void               clear_custom_material_shader(uint32_t slot_id);
    [[nodiscard]] bool has_custom_material_shader(uint32_t slot_id) const noexcept;

    [[nodiscard]] bool set_custom_fullscreen_pass(const T1CustomFullscreenPassDesc& desc,
                                                  std::string* out_error = nullptr);
    void               clear_custom_fullscreen_pass();
    [[nodiscard]] bool has_custom_fullscreen_pass() const noexcept;
    void               set_custom_fullscreen_params(const void* data, size_t bytes);

    // Upload RGBA8 / BC7 2D texture into bindless 3D material texture table (returns texture index or T1_INVALID_INDEX)
    uint32_t upload_material_texture_rgba8(const uint8_t* rgba8, uint32_t w, uint32_t h, const char* name = "mat_tex", std::string* out_error = nullptr);
    uint32_t upload_material_texture_bc7(const uint8_t* bc7_bytes, uint64_t byte_len, uint32_t w, uint32_t h, const char* name = "mat_tex_bc7", std::string* out_error = nullptr);

    // Explicit resource registration error diagnostics (populated whenever T1_INVALID_INDEX is returned)
    [[nodiscard]] const std::string& last_error() const noexcept { return last_error_; }
    void                             clear_last_error() noexcept { last_error_.clear(); }
    [[nodiscard]] uint32_t           resource_error_count() const noexcept { return resource_error_count_; }

    // Upload UI texture (slot 0 = Hangul MSDF/SDF font atlas, slots 1..15 = 2D UI images)
    bool upload_ui_texture_rgba8(uint32_t slot, const uint8_t* rgba8, uint32_t w, uint32_t h, const char* name = "ui_tex");
    bool upload_ui_texture_bc7(uint32_t slot, const uint8_t* bc7_bytes, uint64_t byte_len, uint32_t w, uint32_t h, const char* name = "ui_tex_bc7");
    bool upload_ui_font_atlas_rgb8(uint32_t slot, const uint8_t* rgb8, uint32_t w, uint32_t h, const char* name = "ui_msdf");

    // Render one recorded frame through the single T1 path:
    //   Pass 0: t1_skin_dqs.comp (32-bone GPU DQS into unified ReifyVertex buffer)
    //   Pass 1: t1_csm_shadow (3-cascade vkCmdDrawIndexedIndirect)
    //   Pass 2: t1_raster (T1 non-mesh-shader vkCmdDrawIndexedIndirect -> G-Buf + ObjectID + Depth)
    //   Pass 3: t1_shade_sscs.comp (unified shade() + 3-cascade CSM PCF + real Depth SSCS)
    //   Pass 4: t1_ui_overlay.comp (2D UTF-8 Hangul MSDF/SDF UI composite)
    //   Optional: swapchain blit & present, or on-demand offscreen readback
    [[nodiscard]] bool render_frame(
        const T1FrameRecorder& rec,
        bool request_readback,
        bool present_to_swapchain,
        T1FrameStats& out_stats,
        T1ReadbackData* out_readback = nullptr,
        InspectCapture* out_inspect = nullptr);

    // Render multiple camera/tile views into the single output atlas in ONE GPU command buffer submission
    // using VK_DYNAMIC_STATE_VIEWPORT / VK_DYNAMIC_STATE_SCISSOR (0 geometry re-uploads, 1 readback).
    [[nodiscard]] bool render_batched_views(
        const T1FrameRecorder& base_rec,
        const std::vector<T1BatchedViewSpec>& views,
        bool request_readback,
        T1FrameStats& out_stats,
        T1ReadbackData* out_readback = nullptr);

    // Real-time in-process GLSL shader hot-swap (compiles via ShaderHotReloader + VkPipelineCache,
    // retires old VkPipeline into frame-fenced DeferredPipelineQueue, 0-downtime rollback on syntax error).
    [[nodiscard]] T1ShaderHotSwapResult hot_swap_shader(
        T1ShaderSlot slot,
        const std::string& glsl_source,
        bool bypass_cache = false,
        const std::string& include_dir_override = "");

    void set_shader_src_dir(const std::string& dir) { shader_src_dir_ = dir; }
    [[nodiscard]] const std::string& shader_src_dir() const noexcept { return shader_src_dir_; }
    [[nodiscard]] size_t pending_retired_pipelines() const noexcept;

    // Read back GPU-skinned ReifyVertex positions for a registered skinned mesh (on-demand readback)
    [[nodiscard]] bool readback_skinned_vertices(uint32_t mesh_id, std::vector<ReifyVertex>& out_verts);

    [[nodiscard]] const T1MeshAllocation& get_mesh(uint32_t mesh_id) const { return meshes_.at(mesh_id); }
    [[nodiscard]] uint32_t mesh_count() const noexcept { return static_cast<uint32_t>(meshes_.size()); }
    [[nodiscard]] uint32_t material_count() const noexcept { return static_cast<uint32_t>(materials_.size()); }
    [[nodiscard]] uint32_t material_texture_count() const noexcept { return static_cast<uint32_t>(mat_textures_.size()); }
    [[nodiscard]] uint32_t max_bindless_textures() const noexcept { return max_bindless_textures_; }
    [[nodiscard]] uint32_t width() const noexcept { return cfg_.width; }
    [[nodiscard]] uint32_t height() const noexcept { return cfg_.height; }
    [[nodiscard]] uint32_t output_width() const noexcept { return out_w_; }
    [[nodiscard]] uint32_t output_height() const noexcept { return out_h_; }
    [[nodiscard]] uint32_t unique_meshlet_count() const noexcept { return next_meshlet_offset_; }
    [[nodiscard]] VramBreakdown vram_breakdown() const noexcept { return dev_ ? dev_->vram_breakdown() : VramBreakdown{}; }

    // Math helpers exposed for deterministic projection verification
    static void compute_camera_matrices(const AeFrameCameraV3& cam,
                                        float out_view[16], float out_proj[16],
                                        float out_vp[16], float out_inv_vp[16],
                                        float jitter_ndc_x = 0.0f, float jitter_ndc_y = 0.0f);
    static void compute_camera_matrices_ext(const AeFrameCameraV3& cam,
                                            const T1CameraProjection& proj,
                                            float out_view[16], float out_proj[16],
                                            float out_vp[16], float out_inv_vp[16],
                                            float jitter_ndc_x = 0.0f, float jitter_ndc_y = 0.0f);

private:
    struct FrameDynamicBuffers {
        BufferHandle ubo;
        BufferHandle tier_ubo;
        BufferHandle instances;
        BufferHandle t2_instances;
        BufferHandle t2_task_items;
        BufferHandle t2_pass2_cands;
        BufferHandle t2_global_owners;
        BufferHandle t2_indirect_p1;
        BufferHandle t2_indirect_p2;
        BufferHandle t2_cull_stats;
        BufferHandle t3_rt_meta;
        BufferHandle t3_tlas_instances;
        BufferHandle indirect_main;
        BufferHandle indirect_shadow;
        BufferHandle indirect_trans;
        BufferHandle lights;
        BufferHandle curr_bones;
        BufferHandle prev_bones;
        BufferHandle ui_cmds;
        BufferHandle diag_stats;

        // C10 GPU-Driven Per-Frame Dynamic Buffers
        BufferHandle delta_indices;
        BufferHandle delta_xforms;
        BufferHandle delta_prev_xforms;
        BufferHandle delta_metas;
        BufferHandle cull_ubo;
        BufferHandle cull_stats;
        BufferHandle vis_masks;
        BufferHandle mesh_buckets;         // uvec4[max_meshes]: mainCnt, shadowCnt, mainOff, shadowOff
        BufferHandle cull_control;         // 64B: draw_main, draw_shadow, pad0, pad1, sort_main_cmd, sort_shadow_cmd, skin_cmd
        BufferHandle visible_main_indices;
        BufferHandle visible_shadow_indices;
        BufferHandle skin_slot_pose;       // uint[max_meshes]: pose offset per visible skin_slot (0xFFFFFFFF = culled)
        BufferHandle skin_jobs;            // AeGpuSkinJob[max_meshes]
        BufferHandle skin_morph_meta;      // T1SkinMorphMetaGpu[max_meshes] (HostShared)
        BufferHandle morph_weights;        // float[morph_weights_cap_] (HostShared)
        BufferHandle cluster_grid;         // Clustered 16x9x24 light index table (up to 2,048 lights)
        BufferHandle ui_tile_buf;          // 16x16 screen-tile UI command bin table (4,096+ UI cmds)
        BufferHandle t2_wg_summary;        // T2WgSummaryGpu[256] for 2-level GPU expansion scan

        // Local Light Shadow Atlas per-frame GPU-driven buffers (Point + Spot)
        BufferHandle local_shadow_table;   // T1LocalShadowTableGpu (~23 KiB, HostShared)
        BufferHandle local_vis_masks;      // uvec2[max_instances]: 64-bit per-view bitmask
        BufferHandle local_mesh_buckets;   // uvec2[max_meshes]: x=count/cursor, y=offset
        BufferHandle local_indirect;       // VkDrawIndexedIndirectCommand[max_meshes]
        BufferHandle local_control;        // 32B: draw_count, pair_count, pad0, pad1, sort_cmd(uvec4)
        BufferHandle local_shadow_pairs;   // uint32_t[max_local_shadow_pairs]: (view_idx<<24)|slot
        uint32_t     last_ts_end   = 0u;
        QualityTier  last_tier     = QualityTier::T1;
        bool         has_gpu_stats = false;
    };

    struct BlasEntry {
        T1AccelStruct as{};
        uint32_t      vertex_offset = 0u;
        uint32_t      vertex_count  = 0u;
        uint32_t      index_offset  = 0u;
        uint32_t      tri_count     = 0u;
        bool          dynamic_skin  = false;
        uint64_t      build_scratch = 0u;
        uint64_t      update_scratch= 0u;
    };

    bool create_targets_and_renderpasses(std::string& out_error);
    bool create_descriptors_and_pipelines(std::string& out_error);
    bool init_t2_resources(std::string& out_error);
    void shutdown_t2_resources();
    bool init_t3_resources(std::string& out_error);
    void shutdown_t3_resources();
    bool init_inspect_resources(std::string& out_error);
    void shutdown_inspect_resources();

    void build_meshlets_for_mesh(const ReifyVertex* verts, uint32_t vert_count,
                                 const uint32_t* indices, uint32_t index_count,
                                 bool is_skinned,
                                 uint32_t& out_ml_offset, uint32_t& out_ml_count,
                                 float out_sphere[4]);
    uint32_t create_blas_for_mesh(uint32_t vertex_offset, uint32_t vertex_count,
                                  uint32_t index_offset, uint32_t index_count,
                                  bool dynamic_skin);
    void cmd_build_hiz_pyramid(VkCommandBuffer cmd, uint32_t hiz_idx);
    void cmd_record_t2_visbuf(VkCommandBuffer cmd, uint32_t ring_s, uint32_t inst_count,
                              bool inspect_active,
                              T1FrameSyncSlot& slot, uint32_t ts_vis_start, uint32_t ts_vis_end, uint32_t ts_res_end);
    void upload_gpu_mesh_desc(uint32_t mesh_id);
    static void extract_frustum_planes(const float vp[16], float out_planes[6][4]) noexcept;
    void cmd_update_t3_blas_tlas(VkCommandBuffer cmd, uint32_t ring_s,
                                 const std::vector<uint32_t>& active_skin_blas,
                                 const std::vector<VkAccelerationStructureInstanceKHR>& tlas_insts,
                                 uint64_t skin_poses_hash);
    void cmd_record_t3_lighting_and_upscale(VkCommandBuffer cmd, uint32_t ring_s,
                                            uint32_t trans_draw_count,
                                            bool inspect_active,
                                            T1FrameSyncSlot& slot,
                                            uint32_t ts_rq_sh, uint32_t ts_gi, uint32_t ts_froxel,
                                            uint32_t ts_shade, uint32_t ts_trans, uint32_t ts_taa);

    void update_material_texture_descriptor(uint32_t slot, VkImageView view, VkSampler sampler);
    void update_ui_texture_descriptor(uint32_t slot, VkImageView view, VkSampler sampler);
    void apply_material_texture_descriptor_ring(uint32_t ring_s, uint32_t slot, VkImageView view, VkSampler sampler);
    void apply_ui_texture_descriptor_ring(uint32_t ring_s, uint32_t slot, VkImageView view, VkSampler sampler);
    void enqueue_material_descriptor_update(uint32_t slot, VkImageView view, VkSampler sampler);
    void enqueue_ui_descriptor_update(uint32_t slot, VkImageView view, VkSampler sampler);
    void flush_pending_descriptor_updates(uint32_t ring_s);
    void compute_csm_matrices(const AeFrameCameraV3& cam, const T1CameraProjection& proj,
                              const float sun_dir[3], const float splits[3],
                              float out_csm_vp[3][16]) const;
    void build_local_shadow_table(const AeFrameCameraV3& cam, const float cam_frustum[6][4],
                                  const T1LightGpu* lights, uint32_t light_count,
                                  bool local_shadows_enabled,
                                  T1LocalShadowTableGpu& out_table,
                                  uint32_t* out_overflow_count = nullptr) const;

    T1VulkanDevice*  dev_ = nullptr;
    T1RendererConfig cfg_{};
    QualityTier      active_tier_ = QualityTier::T1;
    uint32_t         out_w_ = 1920u;
    uint32_t         out_h_ = 1080u;
    uint32_t         half_w_ = 960u;
    uint32_t         half_h_ = 540u;
    uint32_t         hiz_w_ = 1024u;
    uint32_t         hiz_h_ = 512u;
    uint32_t         hiz_mips_ = 10u;
    uint32_t         max_bindless_textures_ = 64u;
    bool             initialized_ = false;
    std::string      last_error_;
    uint32_t         resource_error_count_ = 0u;
    void             record_resource_error(const std::string& msg, std::string* out_error) noexcept;
    SubmissionLedger last_ledger_{};
    bool             compute_sha256_on_readback_ = true;
    uint64_t         frame_counter_ = 0u;
    uint64_t         temporal_frame_idx_ = 0u;
    bool             temporal_reset_pending_ = true;
    float            prev_view_[16] = {};
    float            prev_proj_[16] = {};
    float            prev_unjittered_vp_[16] = {};
    float            prev_jitter_ndc_[2] = {0.0f, 0.0f};

    // Unified GPU scene buffers
    BufferHandle unified_vbo_;      // ReifyVertex (64B) — static + GPU-skinned output!
    BufferHandle unified_prev_vbo_; // ReifyVertex (64B) — previous-frame GPU-skinned output
    BufferHandle unified_ibo_;      // uint32_t indices
    BufferHandle skin_bind_buf_;    // T1SkinBindVertex8 (128B)
    BufferHandle morph_delta_buf_;  // T1MorphDelta (48B), lazily grown on set_mesh_morph_targets()
    uint32_t     morph_delta_cap_       = 1u;
    uint32_t     next_morph_delta_off_  = 0u;
    uint32_t     morph_weights_cap_     = 65536u;
    bool         has_any_morph_mesh_    = false;
    BufferHandle material_buf_;     // T1PbrMaterial (160B)
    BufferHandle surf_program_buf_; // AeSurfProgram256 (256B per material slot)
    BufferHandle custom_mat_params_buf_; // T1CustomUserParamsGpu (256B per material slot, HostShared)
    BufferHandle custom_fs_params_buf_;  // T1CustomUserParamsGpu (256B, HostShared)

    // C10 Persistent GPU-Driven Scene SoA Buffers (48B AeMat3x4 + 32B AeGpuInstanceMeta + 64B AeGpuMeshDesc)
    BufferHandle scene_xforms_;      // AeMat3x4[max_instances]
    BufferHandle scene_prev_xforms_; // AeMat3x4[max_instances]
    BufferHandle scene_metas_;       // AeGpuInstanceMeta[max_instances]
    BufferHandle gpu_mesh_table_;    // AeGpuMeshDesc[max_meshes]
    BufferHandle skin_slot_mesh_map_;// uint32_t[max_meshes]: skin_slot -> mesh_id
    uint32_t     active_soa_count_   = 0u;
    uint32_t     ui_tiles_x_         = 120u;
    uint32_t     ui_tiles_y_         = 68u;
    std::vector<std::vector<ReifyVertex>> base_skin_seed_verts_; // Cached bind-pose seed for 0-stall clone_skinned_mesh_slot()
    // Pre-allocated per-frame CPU scratch buffers (0 heap allocations in steady-state render_frame!)
    std::vector<AeMat3x4>          scratch_xforms_;
    std::vector<AeMat3x4>          scratch_prev_xforms_;
    std::vector<AeGpuInstanceMeta> scratch_metas_;
    std::vector<T1InstanceGpu>     scratch_t3_insts_;
    std::vector<T1LightGpu>        scratch_lights_;
    std::vector<T1UiDrawCmdGpu>    scratch_ui_cmds_;
    std::vector<T3RtInstanceMetaGpu> scratch_t3_rt_meta_;
    std::vector<VkAccelerationStructureInstanceKHR> scratch_tlas_insts_;
    std::vector<uint32_t>          scratch_active_skin_blas_;
    std::vector<VkDrawIndexedIndirectCommand> scratch_ind_trans_;
    std::vector<CausalDrawRecord>  scratch_draw_table_3d_;
    std::vector<CausalDrawRecord>  scratch_draw_table_ui_;

    // CPU shadow cache for SoA delta frames (keeps T3 TLAS & T1/T2/T3 translucent routing exact on incremental deltas)
    std::vector<AeMat3x4>          soa_xforms_cache_;
    std::vector<AeMat3x4>          soa_prev_xforms_cache_;
    std::vector<AeGpuInstanceMeta> soa_metas_cache_;
    bool                           has_any_translucent_mat_ = false;

    // T1/T2 Forward Translucent (AlphaBlend & WeightedOit) + AA (FXAA / TAA) lazy resources
    struct T1TransDrawItem {
        uint32_t slot_index    = 0u;
        uint32_t index_count   = 0u;
        uint32_t index_offset  = 0u;
        int32_t  vertex_offset = 0;
        float    dist_sq       = 0.0f;
    };
    std::vector<T1TransDrawItem>   scratch_t1_trans_alpha_;
    std::vector<T1TransDrawItem>   scratch_t1_trans_wboit_;
    T1AaMode                       aa_mode_                 = T1AaMode::None;
    bool                           t1_taa_hist_valid_       = false;
    bool                           t1_trans_ready_          = false;
    bool                           t1_wboit_ready_          = false;
    bool                           t1_aa_ready_             = false;
    VkDescriptorPool               t1_aux_desc_pool_        = VK_NULL_HANDLE;
    VkDescriptorSetLayout          dsl_t1_trans_            = VK_NULL_HANDLE;
    VkPipelineLayout               pl_t1_trans_             = VK_NULL_HANDLE;
    std::vector<VkDescriptorSet>   ds_t1_trans_;
    VkRenderPass                   rp_t1_trans_alpha_       = VK_NULL_HANDLE;
    VkFramebuffer                  fb_t1_trans_alpha_       = VK_NULL_HANDLE;
    VkPipeline                     pipe_t1_trans_alpha_     = VK_NULL_HANDLE;
    TextureHandle                  rt_wboit_accum_;
    TextureHandle                  rt_wboit_reveal_;
    VkRenderPass                   rp_t1_trans_wboit_       = VK_NULL_HANDLE;
    VkFramebuffer                  fb_t1_trans_wboit_       = VK_NULL_HANDLE;
    VkPipeline                     pipe_t1_trans_wboit_     = VK_NULL_HANDLE;
    VkDescriptorSetLayout          dsl_wboit_resolve_       = VK_NULL_HANDLE;
    VkPipelineLayout               pl_wboit_resolve_        = VK_NULL_HANDLE;
    VkDescriptorSet                ds_wboit_resolve_        = VK_NULL_HANDLE;
    VkPipeline                     pipe_wboit_resolve_      = VK_NULL_HANDLE;
    TextureHandle                  rt_aa_scratch_;
    TextureHandle                  rt_t1_taa_hist_[2];
    VkDescriptorSetLayout          dsl_fxaa_                = VK_NULL_HANDLE;
    VkPipelineLayout               pl_fxaa_                 = VK_NULL_HANDLE;
    VkDescriptorSet                ds_fxaa_                 = VK_NULL_HANDLE;
    VkPipeline                     pipe_fxaa_               = VK_NULL_HANDLE;
    VkDescriptorSetLayout          dsl_t1_taa_              = VK_NULL_HANDLE;
    VkPipelineLayout               pl_t1_taa_               = VK_NULL_HANDLE;
    VkDescriptorSet                ds_t1_taa_[2]            = {VK_NULL_HANDLE, VK_NULL_HANDLE};
    VkPipeline                     pipe_t1_taa_             = VK_NULL_HANDLE;

    bool ensure_t1_trans_resources(bool need_wboit);
    bool ensure_t1_aa_resources();
    void shutdown_t1_aux_resources();
    void cmd_record_t1_translucent(VkCommandBuffer cmd, uint32_t ring_s);
    void cmd_record_t1_aa(VkCommandBuffer cmd, const float unjit_inv_vp[16]);

    // T2 Meshlet scene buffers (allocated only when max_tier >= T2)
    BufferHandle meshlet_buf_;      // T2MeshletGpu (64B)
    BufferHandle meshlet_vert_buf_; // uint32_t mesh-local vertex indices
    BufferHandle meshlet_tri_buf_;  // uint32_t packed uint8 triangle indices

    // Pre-allocated on-demand readback buffers (copied ONLY when request_readback == true)
    BufferHandle rb_color_;
    BufferHandle rb_object_id_;
    BufferHandle rb_depth_;
    BufferHandle rb_shadow_mask_;

    uint32_t next_vertex_offset_       = 0u;
    uint32_t next_index_offset_        = 0u;
    uint32_t next_skin_bind_off_       = 0u;
    uint32_t next_skin_prev_off_       = 0u;
    uint32_t next_meshlet_offset_      = 0u;
    uint32_t next_meshlet_vert_offset_ = 0u;
    uint32_t next_meshlet_tri_offset_  = 0u;

    struct FreeBufferSlice {
        uint32_t offset = 0u;
        uint32_t count  = 0u;
    };
    static void return_free_slice(std::vector<FreeBufferSlice>& pool, uint32_t& next_bump,
                                  uint32_t offset, uint32_t count);
    static bool alloc_buffer_slice(std::vector<FreeBufferSlice>& pool, uint32_t& next_bump, uint32_t max_cap,
                                   uint32_t need, uint32_t& out_off, uint32_t& out_cap);

    std::vector<uint32_t>             free_mesh_slots_;
    std::vector<uint32_t>             free_skin_slots_;
    std::vector<FreeBufferSlice>      free_vbo_slices_;
    std::vector<FreeBufferSlice>      free_ibo_slices_;
    std::vector<FreeBufferSlice>      free_skin_bind_slices_;
    std::vector<FreeBufferSlice>      free_skin_prev_slices_;
    std::vector<FreeBufferSlice>      free_morph_delta_slices_;
    std::vector<T1MeshAllocation>     meshes_;
    std::vector<T1SkinMeshAllocation> skin_meshes_;
    std::vector<T1PbrMaterial>        materials_;
    std::vector<BlasEntry>            blases_;
    std::vector<uint32_t>             free_blas_slots_;

    struct DeferredAssetReclaim {
        uint64_t      retire_frame      = 0u;
        uint64_t      retire_timeline   = 0u;
        uint32_t      mesh_slot         = T1_INVALID_INDEX;
        uint32_t      skin_slot         = T1_INVALID_INDEX;
        uint32_t      blas_index        = T1_INVALID_INDEX;
        uint32_t      vbo_offset        = 0u;
        uint32_t      vbo_capacity      = 0u;
        uint32_t      ibo_offset        = 0u;
        uint32_t      ibo_capacity      = 0u;
        uint32_t      skin_bind_offset  = 0u;
        uint32_t      skin_bind_cap     = 0u;
        uint32_t      skin_prev_offset  = 0u;
        uint32_t      skin_prev_cap     = 0u;
        uint32_t      morph_delta_off   = 0u;
        uint32_t      morph_delta_cap   = 0u;
        uint32_t      mat_tex_slot      = T1_INVALID_INDEX;
        TextureHandle tex_handle{};
    };
    std::vector<DeferredAssetReclaim> deferred_reclaims_;
    uint64_t                          total_deferred_enqueued_  = 0u;
    uint64_t                          total_deferred_reclaimed_ = 0u;
    mutable uint64_t                  stale_handle_rejections_  = 0u;
    uint32_t                          deferred_frame_window() const noexcept;

    struct SkinnedGeomLease {
        uint32_t ibo_offset    = 0u;
        uint32_t ibo_capacity  = 0u;
        uint32_t bind_offset   = 0u;
        uint32_t bind_capacity = 0u;
        uint32_t refcount      = 0u;
    };
    struct MorphDeltaLease {
        uint32_t offset   = 0u;
        uint32_t capacity = 0u;
        uint32_t refcount = 0u;
    };
    std::vector<SkinnedGeomLease>     skinned_geom_leases_;
    std::vector<uint32_t>             free_skinned_geom_leases_;
    std::vector<MorphDeltaLease>      morph_delta_leases_;
    std::vector<uint32_t>             free_morph_delta_leases_;
    uint32_t alloc_skinned_geom_lease(uint32_t ibo_off, uint32_t ibo_cap, uint32_t bind_off, uint32_t bind_cap);
    void     retain_skinned_geom_lease(uint32_t lease_id) noexcept;
    void     release_skinned_geom_lease(uint32_t& lease_id, DeferredAssetReclaim& out_reclaim);
    uint32_t alloc_morph_delta_lease(uint32_t offset, uint32_t capacity);
    void     retain_morph_delta_lease(uint32_t lease_id) noexcept;
    void     release_morph_delta_lease(uint32_t& lease_id, DeferredAssetReclaim* attach_reclaim);

    struct PendingDescUpdate {
        bool        is_ui   = false;
        uint32_t    slot    = 0u;
        VkImageView view    = VK_NULL_HANDLE;
        VkSampler   sampler = VK_NULL_HANDLE;
    };
    std::vector<std::vector<PendingDescUpdate>> pending_desc_updates_;

    // (instance_id, generation) history for motion-vector velocity cut on slot reuse
    std::unordered_map<uint32_t, uint32_t> instance_prev_generation_;
    std::vector<std::pair<uint32_t, uint32_t>> scratch_inst_gens_;
    uint64_t                               velocity_cut_count_ = 0u;
    T1AccelStruct                     tlas_{};
    uint32_t                          prev_tlas_icnt_       = 0u;
    uint64_t                          prev_tlas_insts_hash_ = 0u;
    uint64_t                          prev_skin_poses_hash_ = 0u;
    bool                              tlas_valid_content_   = false;
    BufferHandle                      as_scratch_buf_{};
    uint64_t                          as_scratch_size_ = 0u;

    // Texture tables (user-uploaded material textures + UI texture slots 0..15)
    std::vector<TextureHandle> mat_textures_;
    std::vector<uint32_t>      mat_texture_gens_;
    std::vector<uint8_t>       mat_texture_alive_;
    std::vector<uint32_t>      free_mat_texture_slots_;
    std::array<TextureHandle, T1_MAX_UI_TEXTURES> ui_textures_{};
    std::array<bool, T1_MAX_UI_TEXTURES>          ui_texture_uploaded_{};
    TextureHandle default_white_tex_;
    TextureHandle default_normal_tex_;
    TextureHandle default_black_tex_;
    TextureHandle dummy_hdr_storage_tex_; // 1x1 RGBA16F bound to ds_shade_ binding 14 until PreTonemapHdr is active

    // Lazy custom fullscreen intermediate targets (0 VRAM when unused)
    TextureHandle rt_custom_fs_ldr_;      // RGBA8_UNORM (out_w_ x out_h_) for PostTonemapBeforeUi
    TextureHandle rt_custom_fs_hdr_;      // RGBA16F     (width x height)  for T1/T2 PreTonemapHdr

    // Render targets (T1 core)
    TextureHandle rt_albedo_metal_;
    TextureHandle rt_normal_rough_;
    TextureHandle rt_emissive_ao_;
    TextureHandle rt_object_id_;
    TextureHandle rt_depth_;
    TextureHandle rt_csm_depth_;           // 3-layer D32_SFLOAT array
    TextureHandle rt_local_shadow_atlas_;  // 2D D32_SFLOAT local light shadow atlas (4096x4096 = 8x8 x 512px)
    TextureHandle rt_color_out_;           // RGBA8_UNORM final output (out_w_ x out_h_)
    TextureHandle rt_shadow_mask_;  // R32_SFLOAT shadow visibility diagnostic

    // T2 render targets (allocated only when max_tier >= T2)
    TextureHandle rt_visbuf_;       // R32_UINT Visibility Buffer
    TextureHandle rt_motion_vec_;   // RG32_SFLOAT Motion Vectors
    TextureHandle rt_hiz_[2];       // R32_SFLOAT Hi-Z pyramids (ping-pong prev/curr)

    // T3 render targets (allocated only when max_tier >= T3)
    TextureHandle rt_hdr_color_;          // RGBA16F internal render HDR (width x height)
    TextureHandle rt_half_norm_depth_[2]; // RGBA32F half-res normal + Reversed-Z depth (ping-pong)
    TextureHandle rt_rq_shadow_raw_;      // RG16F half-res soft + contact shadow
    TextureHandle rt_rq_shadow_filt_;     // RG16F half-res filtered shadow
    TextureHandle rt_gi_raw_;             // RGBA16F half-res 1-bounce GI + RTAO
    TextureHandle rt_gi_hist_[2];         // RGBA16F half-res SVGF temporal history
    TextureHandle rt_gi_moments_[2];      // RG16F half-res history len + luma
    TextureHandle rt_gi_atrous_ping_;     // RGBA16F half-res A-Trous temp
    TextureHandle rt_gi_atrous_pong_;     // RGBA16F half-res A-Trous output
    TextureHandle rt_froxel_scatter_;     // 3D 160x90x64 RGBA16F
    TextureHandle rt_froxel_accum_;       // 3D 160x90x64 RGBA16F
    TextureHandle rt_taa_hist_[2];        // RGBA16F output-res (out_w_ x out_h_) TAA history

    // Render passes & framebuffers (T1)
    VkRenderPass  rp_csm_          = VK_NULL_HANDLE;
    VkRenderPass  rp_local_shadow_ = VK_NULL_HANDLE;
    VkRenderPass  rp_gbuf_         = VK_NULL_HANDLE;
    VkRenderPass  rp_gbuf_load_    = VK_NULL_HANDLE; // Compatible LOAD_OP_LOAD pass for multi-tile single-CmdBuf batching
    VkFramebuffer fb_csm_[T1_MAX_CSM_CASCADES] = {VK_NULL_HANDLE, VK_NULL_HANDLE, VK_NULL_HANDLE};
    VkFramebuffer fb_local_shadow_ = VK_NULL_HANDLE;
    VkFramebuffer fb_gbuf_         = VK_NULL_HANDLE;

    // Render passes & framebuffers (T2/T3)
    VkRenderPass  rp_visbuf_p1_  = VK_NULL_HANDLE;
    VkRenderPass  rp_visbuf_p2_  = VK_NULL_HANDLE;
    VkFramebuffer fb_visbuf_     = VK_NULL_HANDLE;
    VkRenderPass  rp_translucent_= VK_NULL_HANDLE;
    VkFramebuffer fb_translucent_= VK_NULL_HANDLE;

    // Descriptor pools, layouts, sets (T1)
    VkDescriptorPool      desc_pool_    = VK_NULL_HANDLE;
    VkDescriptorSetLayout dsl_skin_     = VK_NULL_HANDLE;
    VkDescriptorSetLayout dsl_raster_   = VK_NULL_HANDLE;
    VkDescriptorSetLayout dsl_shade_    = VK_NULL_HANDLE;
    VkDescriptorSetLayout dsl_ui_       = VK_NULL_HANDLE;
    VkDescriptorSetLayout dsl_delta_    = VK_NULL_HANDLE;
    VkDescriptorSetLayout dsl_cull_     = VK_NULL_HANDLE;
    VkDescriptorSetLayout dsl_sort_     = VK_NULL_HANDLE;
    VkDescriptorSetLayout dsl_cluster_           = VK_NULL_HANDLE;
    VkDescriptorSetLayout dsl_ui_bin_            = VK_NULL_HANDLE;
    VkDescriptorSetLayout dsl_local_shadow_cull_ = VK_NULL_HANDLE;
    VkDescriptorSetLayout dsl_local_shadow_draw_ = VK_NULL_HANDLE;

    VkPipelineLayout pl_skin_              = VK_NULL_HANDLE;
    VkPipelineLayout pl_csm_               = VK_NULL_HANDLE;
    VkPipelineLayout pl_raster_            = VK_NULL_HANDLE;
    VkPipelineLayout pl_shade_             = VK_NULL_HANDLE;
    VkPipelineLayout pl_ui_                = VK_NULL_HANDLE;
    VkPipelineLayout pl_delta_             = VK_NULL_HANDLE;
    VkPipelineLayout pl_cull_              = VK_NULL_HANDLE;
    VkPipelineLayout pl_sort_              = VK_NULL_HANDLE;
    VkPipelineLayout pl_cluster_           = VK_NULL_HANDLE;
    VkPipelineLayout pl_ui_bin_            = VK_NULL_HANDLE;
    VkPipelineLayout pl_local_shadow_cull_ = VK_NULL_HANDLE;
    VkPipelineLayout pl_local_shadow_draw_ = VK_NULL_HANDLE;

    VkPipeline pipe_skin_                 = VK_NULL_HANDLE;
    VkPipeline pipe_csm_                  = VK_NULL_HANDLE;
    VkPipeline pipe_raster_               = VK_NULL_HANDLE;
    VkPipeline pipe_shade_                = VK_NULL_HANDLE;
    VkPipeline pipe_ui_                   = VK_NULL_HANDLE;
    VkPipeline pipe_delta_                = VK_NULL_HANDLE;
    VkPipeline pipe_cull_                 = VK_NULL_HANDLE;
    VkPipeline pipe_cull_prefix_          = VK_NULL_HANDLE;
    VkPipeline pipe_cull_scatter_         = VK_NULL_HANDLE;
    VkPipeline pipe_bucket_sort_          = VK_NULL_HANDLE;
    VkPipeline pipe_cluster_              = VK_NULL_HANDLE;
    VkPipeline pipe_ui_bin_               = VK_NULL_HANDLE;
    VkPipeline pipe_local_shadow_cull_    = VK_NULL_HANDLE;
    VkPipeline pipe_local_shadow_prefix_  = VK_NULL_HANDLE;
    VkPipeline pipe_local_shadow_scatter_ = VK_NULL_HANDLE;
    VkPipeline pipe_local_shadow_draw_    = VK_NULL_HANDLE;
    uint32_t   max_local_shadow_pairs_    = 65536u;

    // C10 T2 GPU Expansion pass (replaces CPU t2_owners / t2_insts loop!)
    VkDescriptorSetLayout dsl_t2_expand_        = VK_NULL_HANDLE;
    VkPipelineLayout      pl_t2_expand_         = VK_NULL_HANDLE;
    VkPipeline            pipe_t2_expand_count_ = VK_NULL_HANDLE;
    VkPipeline            pipe_t2_expand_prefix_= VK_NULL_HANDLE;
    VkPipeline            pipe_t2_expand_write_ = VK_NULL_HANDLE;
    std::vector<VkDescriptorSet> ds_t2_expand_;

    // Descriptor pool, layouts, pipelines (T2)
    VkDescriptorPool      t2_desc_pool_      = VK_NULL_HANDLE;
    VkDescriptorSetLayout dsl_t2_cull_       = VK_NULL_HANDLE;
    VkDescriptorSetLayout dsl_t2_p2prep_     = VK_NULL_HANDLE;
    VkDescriptorSetLayout dsl_t2_visbuf_     = VK_NULL_HANDLE;
    VkDescriptorSetLayout dsl_t2_hiz_        = VK_NULL_HANDLE;
    VkDescriptorSetLayout dsl_t2_resolve_    = VK_NULL_HANDLE;
    VkPipelineLayout      pl_t2_cull_        = VK_NULL_HANDLE;
    VkPipelineLayout      pl_t2_p2prep_      = VK_NULL_HANDLE;
    VkPipelineLayout      pl_t2_visbuf_      = VK_NULL_HANDLE;
    VkPipelineLayout      pl_t2_hiz_         = VK_NULL_HANDLE;
    VkPipelineLayout      pl_t2_resolve_     = VK_NULL_HANDLE;
    VkPipeline            pipe_t2_cull_      = VK_NULL_HANDLE;
    VkPipeline            pipe_t2_p2prep_    = VK_NULL_HANDLE;
    VkPipeline            pipe_t2_visbuf_p1_ = VK_NULL_HANDLE;
    VkPipeline            pipe_t2_visbuf_p2_ = VK_NULL_HANDLE;
    VkPipeline            pipe_t2_hiz_       = VK_NULL_HANDLE;
    VkPipeline            pipe_t2_resolve_   = VK_NULL_HANDLE;

    std::vector<VkDescriptorSet> ds_t2_cull_;
    std::vector<VkDescriptorSet> ds_t2_p2prep_;
    std::vector<VkDescriptorSet> ds_t2_visbuf_[2]; // [0]=reads hiz[0], [1]=reads hiz[1]
    std::vector<VkDescriptorSet> ds_t2_hiz_[2];    // per-mip sets for hiz[0] and hiz[1]
    std::vector<VkDescriptorSet> ds_t2_resolve_;

    // Descriptor pool, layouts, pipelines (T3)
    VkDescriptorPool      t3_desc_pool_       = VK_NULL_HANDLE;
    VkDescriptorSetLayout dsl_t3_rq_shadow_   = VK_NULL_HANDLE;
    VkDescriptorSetLayout dsl_t3_sh_filt_     = VK_NULL_HANDLE;
    VkDescriptorSetLayout dsl_t3_gi_trace_    = VK_NULL_HANDLE;
    VkDescriptorSetLayout dsl_t3_gi_temp_     = VK_NULL_HANDLE;
    VkDescriptorSetLayout dsl_t3_gi_atrous_   = VK_NULL_HANDLE;
    VkDescriptorSetLayout dsl_t3_frox_inj_    = VK_NULL_HANDLE;
    VkDescriptorSetLayout dsl_t3_frox_int_    = VK_NULL_HANDLE;
    VkDescriptorSetLayout dsl_t3_shade_hdr_   = VK_NULL_HANDLE;
    VkDescriptorSetLayout dsl_t3_trans_       = VK_NULL_HANDLE;
    VkDescriptorSetLayout dsl_t3_taa_         = VK_NULL_HANDLE;

    VkPipelineLayout pl_t3_rq_shadow_  = VK_NULL_HANDLE;
    VkPipelineLayout pl_t3_sh_filt_    = VK_NULL_HANDLE;
    VkPipelineLayout pl_t3_gi_trace_   = VK_NULL_HANDLE;
    VkPipelineLayout pl_t3_gi_temp_    = VK_NULL_HANDLE;
    VkPipelineLayout pl_t3_gi_atrous_  = VK_NULL_HANDLE;
    VkPipelineLayout pl_t3_frox_inj_   = VK_NULL_HANDLE;
    VkPipelineLayout pl_t3_frox_int_   = VK_NULL_HANDLE;
    VkPipelineLayout pl_t3_shade_hdr_  = VK_NULL_HANDLE;
    VkPipelineLayout pl_t3_trans_      = VK_NULL_HANDLE;
    VkPipelineLayout pl_t3_taa_        = VK_NULL_HANDLE;

    VkPipeline pipe_t3_rq_shadow_ = VK_NULL_HANDLE;
    VkPipeline pipe_t3_sh_filt_   = VK_NULL_HANDLE;
    VkPipeline pipe_t3_gi_trace_  = VK_NULL_HANDLE;
    VkPipeline pipe_t3_gi_temp_   = VK_NULL_HANDLE;
    VkPipeline pipe_t3_gi_atrous_ = VK_NULL_HANDLE;
    VkPipeline pipe_t3_frox_inj_  = VK_NULL_HANDLE;
    VkPipeline pipe_t3_frox_int_  = VK_NULL_HANDLE;
    VkPipeline pipe_t3_shade_hdr_ = VK_NULL_HANDLE;
    VkPipeline pipe_t3_trans_     = VK_NULL_HANDLE;
    VkPipeline pipe_t3_taa_       = VK_NULL_HANDLE;

    // [phase 0/1] ping-pong sets per ring slot
    std::vector<VkDescriptorSet> ds_t3_rq_shadow_[2];
    std::vector<VkDescriptorSet> ds_t3_sh_filt_[2];
    std::vector<VkDescriptorSet> ds_t3_gi_trace_[2];
    std::vector<VkDescriptorSet> ds_t3_gi_temp_[2];
    std::vector<VkDescriptorSet> ds_t3_gi_atrous_s1_[2]; // reads hist[phase] -> ping
    std::vector<VkDescriptorSet> ds_t3_gi_atrous_s2_[2]; // reads ping -> pong
    std::vector<VkDescriptorSet> ds_t3_gi_atrous_s4_[2]; // reads pong -> ping (final)
    std::vector<VkDescriptorSet> ds_t3_frox_inj_;
    std::vector<VkDescriptorSet> ds_t3_frox_int_;
    std::vector<VkDescriptorSet> ds_t3_shade_hdr_[2];
    std::vector<VkDescriptorSet> ds_t3_trans_;
    std::vector<VkDescriptorSet> ds_t3_taa_[2];

    std::vector<FrameDynamicBuffers> frame_bufs_;
    std::vector<VkDescriptorSet>     ds_skin_;
    std::vector<VkDescriptorSet>     ds_raster_;
    std::vector<VkDescriptorSet>     ds_shade_;
    std::vector<VkDescriptorSet>     ds_ui_;
    std::vector<VkDescriptorSet>     ds_delta_;
    std::vector<VkDescriptorSet>     ds_cull_;
    std::vector<VkDescriptorSet>     ds_sort_;
    std::vector<VkDescriptorSet>     ds_cluster_;
    std::vector<VkDescriptorSet>     ds_ui_bin_;
    std::vector<VkDescriptorSet>     ds_local_shadow_cull_;
    std::vector<VkDescriptorSet>     ds_local_shadow_sort_;
    std::vector<VkDescriptorSet>     ds_local_shadow_draw_;

    // Track R3-B + C12: Real-Render 6-Channel Inspect & Why-Invisible Resources
    // (Allocated ONLY when cfg_.enable_inspect == true; 0 VRAM / 0 GPU cost when false!)
    bool                  inspect_ready_                     = false;
    bool                  inspect_enabled_                   = false;
    uint32_t              last_ring_s_                       = 0u;
    bool                  probe_targets_in_shader_read_      = false;
    SubmissionAuditLog    last_audit_log_{};
    std::vector<CausalDrawRecord> soa_draw_table_3d_;

    TextureHandle         rt_inspect_packed_id_;       // R32_UINT  (width x height)
    TextureHandle         rt_inspect_trans_packed_id_; // R32_UINT  (width x height: T3 top translucent draw ID)
    TextureHandle         rt_inspect_ui_id_;           // R32_UINT  (out_w_ x out_h_)
    TextureHandle         rt_inspect_overdraw_;        // R32_UINT  (width x height, atomic)
    TextureHandle         rt_inspect_shadow_contact_;  // RGBA16F   (width x height: r=shadow, g=contact)
    BufferHandle          rb_inspect_normal_;          // RGBA16F   readback (width x height x 8B)
    BufferHandle          rb_inspect_packed_id_;       // R32_UINT  readback (width x height x 4B)
    BufferHandle          rb_inspect_trans_packed_id_; // R32_UINT  readback (width x height x 4B)
    BufferHandle          rb_inspect_ui_id_;           // R32_UINT  readback (out_w_ x out_h_ x 4B)
    BufferHandle          rb_inspect_shadow_contact_;  // RGBA16F   readback (width x height x 8B)
    BufferHandle          rb_inspect_overdraw_;        // R32_UINT  readback (width x height x 4B)
    BufferHandle          buf_inspect_cull_flags_;     // R32_UINT  HostShared (max_instances x 4B, T2/T3 cull flags)
    BufferHandle          buf_why_probe_;              // HostShared SSBO (kMaxWhyInvisibleProbes x WhyProbeResultGpu)

    VkRenderPass          rp_gbuf_inspect_           = VK_NULL_HANDLE;
    VkRenderPass          rp_gbuf_inspect_load_      = VK_NULL_HANDLE;
    VkFramebuffer         fb_gbuf_inspect_           = VK_NULL_HANDLE;
    VkRenderPass          rp_why_probe_              = VK_NULL_HANDLE;
    VkFramebuffer         fb_why_probe_              = VK_NULL_HANDLE;
    VkDescriptorPool      inspect_desc_pool_         = VK_NULL_HANDLE;
    VkDescriptorSetLayout dsl_inspect_frag_          = VK_NULL_HANDLE; // set 1: binding 0 = overdraw (FRAGMENT)
    VkDescriptorSetLayout dsl_inspect_t2_visbuf_     = VK_NULL_HANDLE; // set 1: binding 0 = overdraw (FRAG), 1 = cull_flags (TASK)
    VkDescriptorSetLayout dsl_inspect_trans_         = VK_NULL_HANDLE; // set 1: binding 0 = overdraw, 1 = trans_packed_id (FRAG)
    VkDescriptorSetLayout dsl_inspect_resolve_       = VK_NULL_HANDLE; // set 1: binding 0 = packed_id (COMPUTE)
    VkDescriptorSetLayout dsl_inspect_shade_         = VK_NULL_HANDLE; // set 1: binding 0 = shadow_contact (COMPUTE)
    VkDescriptorSetLayout dsl_inspect_ui_            = VK_NULL_HANDLE; // set 1: binding 0 = overdraw, 1 = ui_id (COMPUTE)
    VkDescriptorSetLayout dsl_why_probe_             = VK_NULL_HANDLE; // set 1: 0=uSceneDepth, 1=uScenePackedId, 2=WhyProbeResultBuf
    VkDescriptorSet       ds_inspect_frag_           = VK_NULL_HANDLE;
    VkDescriptorSet       ds_inspect_t2_visbuf_      = VK_NULL_HANDLE;
    VkDescriptorSet       ds_inspect_trans_          = VK_NULL_HANDLE;
    VkDescriptorSet       ds_inspect_resolve_        = VK_NULL_HANDLE;
    VkDescriptorSet       ds_inspect_shade_          = VK_NULL_HANDLE;
    VkDescriptorSet       ds_inspect_ui_             = VK_NULL_HANDLE;
    VkDescriptorSet       ds_why_probe_              = VK_NULL_HANDLE;

    VkPipelineLayout      pl_raster_inspect_         = VK_NULL_HANDLE;
    VkPipelineLayout      pl_shade_inspect_          = VK_NULL_HANDLE;
    VkPipelineLayout      pl_ui_inspect_             = VK_NULL_HANDLE;
    VkPipelineLayout      pl_t2_visbuf_inspect_      = VK_NULL_HANDLE;
    VkPipelineLayout      pl_t2_resolve_inspect_     = VK_NULL_HANDLE;
    VkPipelineLayout      pl_t3_shade_hdr_inspect_   = VK_NULL_HANDLE;
    VkPipelineLayout      pl_t3_trans_inspect_       = VK_NULL_HANDLE;
    VkPipelineLayout      pl_why_probe_              = VK_NULL_HANDLE;

    VkPipeline            pipe_raster_inspect_       = VK_NULL_HANDLE;
    VkPipeline            pipe_shade_inspect_        = VK_NULL_HANDLE;
    VkPipeline            pipe_ui_inspect_           = VK_NULL_HANDLE;
    VkPipeline            pipe_t2_visbuf_p1_inspect_ = VK_NULL_HANDLE;
    VkPipeline            pipe_t2_visbuf_p2_inspect_ = VK_NULL_HANDLE;
    VkPipeline            pipe_t2_resolve_inspect_   = VK_NULL_HANDLE;
    VkPipeline            pipe_t3_shade_hdr_inspect_ = VK_NULL_HANDLE;
    VkPipeline            pipe_t3_trans_inspect_     = VK_NULL_HANDLE;
    VkPipeline            pipe_why_probe_            = VK_NULL_HANDLE;

    // C17: In-process GLSL hot-swap state (lazy ShaderHotReloader + frame-fenced DeferredPipelineQueue)
    std::string                                        shader_src_dir_;
    std::unique_ptr<ae::shade::ShaderHotReloader>      hot_reloader_;
    std::unique_ptr<ae::shade::ShaderHotReloader>      inspect_hot_reloader_;
    std::unique_ptr<ae::shade::DeferredPipelineQueue>  retired_pipelines_;
    std::vector<uint32_t>                              cached_raster_vert_spv_;
    std::vector<uint32_t>                              cached_raster_vert_inspect_spv_;

    bool build_t1_raster_pipeline_from_modules(VkShaderModule vs, VkShaderModule fs,
                                               bool inspect_mode, VkPipeline& out_pipe) const;
    std::string resolve_shader_include_dir(const std::string& override_dir) const;

    // Vulkan Custom Material Shader Slots (1..16) & Custom Full-Screen Post-Process Pass state
    struct CustomMaterialSlotState {
        VkPipeline           pipe         = VK_NULL_HANDLE;
        VkPipeline           pipe_inspect = VK_NULL_HANDLE;
        T1CustomMaterialMode mode         = T1CustomMaterialMode::SurfacePbr;
        T1BlendMode          blend_mode   = T1BlendMode::Opaque;
        bool                 alpha_mask   = false;
        bool                 double_sided = false;
    };
    std::array<CustomMaterialSlotState, T1_MAX_CUSTOM_MATERIAL_SLOTS + 1u> custom_mat_slots_{};
    uint32_t                     active_custom_mat_slot_mask_ = 0u;
    VkDescriptorPool             custom_desc_pool_            = VK_NULL_HANDLE;
    VkDescriptorSetLayout        dsl_custom_mat_              = VK_NULL_HANDLE;
    VkPipelineLayout             pl_custom_mat_               = VK_NULL_HANDLE;
    VkPipelineLayout             pl_custom_mat_inspect_       = VK_NULL_HANDLE;
    std::vector<VkDescriptorSet> ds_custom_mat_;

    VkDescriptorSetLayout        dsl_custom_fs_               = VK_NULL_HANDLE;
    VkPipelineLayout             pl_custom_fs_                = VK_NULL_HANDLE;
    VkPipeline                   pipe_custom_fs_              = VK_NULL_HANDLE;
    std::vector<VkDescriptorSet> ds_custom_fs_ldr_;
    std::vector<VkDescriptorSet> ds_custom_fs_hdr_;
    std::vector<VkDescriptorSet> ds_custom_fs_t3_hdr_[2];
    T1CustomFullscreenStage      custom_fs_stage_             = T1CustomFullscreenStage::PostTonemapBeforeUi;
    bool                         custom_fs_extended_          = false;
    bool                         custom_fs_active_            = false;
    bool                         custom_fs_targets_ready_     = false;

    void sync_material_gpu(uint32_t mat_id);
    void upload_frame_morph_weights(uint32_t ring_s, const T1FrameRecorder& rec);
    void upload_batched_view_morph_weights(VkCommandBuffer cmd, uint32_t ring_s,
                                           const T1FrameRecorder& rec, uint32_t& io_weight_cursor);
    bool ensure_custom_shader_resources(std::string* out_error);
    bool ensure_custom_fs_targets(std::string* out_error);
    void shutdown_custom_shader_resources();
    bool build_custom_material_pipeline_from_modules(VkShaderModule vs, VkShaderModule fs,
                                                     bool inspect_mode, VkPipeline& out_pipe) const;
    void cmd_record_custom_material_pass(VkCommandBuffer cmd, uint32_t ring_s,
                                         uint32_t active_n, uint32_t mesh_cnt,
                                         bool inspect_active);
    void cmd_record_custom_fullscreen_pass(VkCommandBuffer cmd, uint32_t ring_s,
                                           bool use_t3, uint32_t t3_phase);

    // Unified strict submission validation shared by render_frame() and render_batched_views()
    bool validate_instance_3d_submission(const AeFrameInstance3DV3& si,
                                         const T1FrameRecorder& rec,
                                         uint32_t sub_idx,
                                         size_t accepted_count,
                                         size_t curr_bone_n,
                                         bool check_meshlet_cap,
                                         bool use_t3,
                                         uint32_t total_meshlets,
                                         SubmissionLedger& ledger,
                                         uint32_t& out_resolved_mat,
                                         const char** out_drop_reason = nullptr,
                                         bool* out_non_finite = nullptr) const;
    void pack_and_validate_lights(const T1FrameRecorder& rec,
                                  SubmissionLedger& ledger,
                                  uint32_t& out_light_count,
                                  const T1LightGpu*& out_lights_ptr,
                                  float sun_dir[3],
                                  float sun_col[3],
                                  float& sun_int,
                                  float& sun_volumetric);

public:
    // Wave 4 C22: Read-only GPU target handles for independent post/VFX modules (0 behavioral impact).
    struct ExternalTargetHandles {
        T1VulkanDevice* device                     = nullptr;
        TextureHandle   color_out{};
        TextureHandle   depth{};
        TextureHandle   normal_rough{};
        TextureHandle   inspect_trans_id{};
        TextureHandle   inspect_overdraw{};
        uint32_t        width                      = 0u;
        uint32_t        height                     = 0u;
        uint32_t        output_width               = 0u;
        uint32_t        output_height              = 0u;
        bool            targets_in_readback_layout = false;
    };
    [[nodiscard]] ExternalTargetHandles external_target_handles() const noexcept {
        return ExternalTargetHandles{
            dev_, rt_color_out_, rt_depth_, rt_normal_rough_,
            rt_inspect_trans_packed_id_, rt_inspect_overdraw_,
            cfg_.width, cfg_.height, out_w_, out_h_,
            !probe_targets_in_shader_read_
        };
    }
};

// PNG helpers (libpng, already linked by ae_gfx)
bool write_t1_png_rgba8(const std::string& path, uint32_t w, uint32_t h, const uint8_t* rgba8);
bool write_t1_png_rgb8(const std::string& path, uint32_t w, uint32_t h, const uint8_t* rgb8);

} // namespace ae::gfx

#endif // defined(AE_ENABLE_VULKAN) || __has_include(<vulkan/vulkan.h>)
