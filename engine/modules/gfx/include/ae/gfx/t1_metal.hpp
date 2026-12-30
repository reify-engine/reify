#pragma once
// ae/gfx/t1_metal.hpp — Native Objective-C++20 Apple Silicon Metal T1 Renderer Backend (C11)
//
// Unified Apple Silicon TBDR GPU-Driven Pipeline:
//   - Async 3-Ring (frames_in_flight = 3, dispatch_semaphore_t + addCompletedHandler, 0 sync waits)
//   - Persistent SoA Instance Table (48B AeMat3x4 + 32B AeGpuInstanceMeta, up to 65,536 slots)
//     with O(dirty_count) GPU delta scatter + 100% backward-compatible AeFrameRecorderV3 path
//   - Pass 0 (Compute): GPU Frustum & 3-Cascade CSM Culling + Prefix Sum + Standard 20B
//     MTLDrawIndexedPrimitivesIndirectArguments Bucket Compaction + Deterministic Bucket Sort +
//     Single-Dispatch Visible-Only 32-Bone GPU DQS Skinning + 16x9x24 Clustered Light Grid
//     (2,048 dynamic lights) + 2-Level 16x16 UI Tile Binning (4,096+ UI commands)
//   - Pass 1 (Raster):  3-cascade 2048px Depth32Float CSM shadow pass (bucketed indirect instancing)
//   - Pass 2 (Single TBDR Pass): Single geometry pass (0 double-rasterization!) writing
//     MTLStorageModeMemoryless G-Buffer (0 DRAM bytes!) + Persistent Depth32Float & R32Uint ObjectID
//     -> On-chip tile-memory programmable-blending Clustered PBR shade() + 9-tap Poisson CSM PCF + ACES
//   - Pass 3 (Compute): Optional 20-step IGN Screen-Space Contact Shadow (SSCS) pass
//   - Pass 4 (Compute): 2-Level 16x16 Tile-Binned ae::ui UTF-8 Hangul MSDF/SDF 2D overlay (4,096+ cmds)
//   - Pass 5 (WSI / Blit): Real CAMetalLayer nextDrawable + presentDrawable (with dynamic resize)
//     or on-demand synchronous InspectCapture readback.

#include "ae/abi_v3.h"
#include "ae/gfx/inspect_causal.hpp"
#include "ae/gfx/scene.hpp"
#include "ae/gfx/t1_types.hpp"

#include <cstddef>
#include <cstdint>
#include <functional>
#include <memory>
#include <span>
#include <string>
#include <unordered_map>
#include <vector>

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

// Opaque ARC-unowned Objective-C/Metal handles for independent post/VFX modules (pure C++ header safe).
struct T1MetalExternalTargets {
    void*    device     = nullptr; // id<MTLDevice>
    void*    queue      = nullptr; // id<MTLCommandQueue>
    void*    color_out  = nullptr; // id<MTLTexture> (RGBA8Unorm)
    void*    depth      = nullptr; // id<MTLTexture> (Depth32Float, Reversed-Z)
    void*    octn_flags = nullptr; // id<MTLTexture> (R32Uint, optional oct-encoded world normal)
    uint32_t width      = 0u;
    uint32_t height     = 0u;
};

struct T1MetalConfig {
    uint32_t width                     = 1920u;
    uint32_t height                    = 1080u;
    uint32_t csm_resolution            = 2048u;
    uint32_t local_shadow_atlas_res    = T1_LOCAL_SHADOW_ATLAS_RES; // 4096x4096 D32F (8x8 x 512px tiles)
    uint32_t local_shadow_tile_res     = T1_LOCAL_SHADOW_TILE_RES;
    uint32_t max_local_shadow_views    = T1_LOCAL_SHADOW_MAX_VIEWS;
    uint32_t max_vertices              = 262144u;
    uint32_t max_indices               = 786432u;
    uint32_t max_skin_bind_verts       = 65536u;
    uint32_t max_bones_total           = 4096u;
    uint32_t max_instances             = 2048u;
    uint32_t max_meshes                = 4096u;
    uint32_t max_materials             = 512u;
    uint32_t max_ui_cmds               = 4096u;
    uint32_t frames_in_flight          = 3u;
    bool        enable_memoryless_gbuffer = true;
    bool        strict_submission         = false;
    QualityTier requested_tier            = QualityTier::T1;
    bool        enable_validation         = false;
    bool        enable_inspect            = false;
    T1AaMode    aa_mode                   = T1AaMode::None;
};

struct T1MetalDeviceInfo {
    std::string device_name;
    uint64_t    recommended_max_working_set_bytes = 0u;
    uint64_t    max_buffer_length                 = 0u;
    bool        has_unified_memory                = false;
    bool        supports_apple_gpu_family4        = false;
    bool        supports_apple_gpu_family9        = false;
    bool        memoryless_gbuffer_active         = false;
    bool        gpu_indirect_instancing_active    = false;
    bool        mtl_debug_layer_env               = false;
    bool        validation_requested              = false;
    bool        validation_active                 = false;
    uint32_t    validation_error_count            = 0u;
};

struct T1MetalAsyncTelemetry {
    uint64_t frames_submitted          = 0u;
    uint64_t frames_completed          = 0u;
    uint64_t sync_wait_count           = 0u; // Count of [cb waitUntilCompleted] inside render/present calls
    uint64_t wsi_frames_presented      = 0u;
    uint64_t wsi_null_drawables        = 0u;
    uint64_t wsi_frames_dropped        = 0u;
    uint64_t total_nan_inf_detected    = 0u;
    uint32_t frames_in_flight_config   = 0u;
    uint32_t max_concurrent_in_flight  = 0u;
    uint32_t last_cpu_draw_calls       = 0u; // CPU ObjC indirect draw calls encoded in main pass on last frame
    bool     gpu_indirect_active       = false;
    bool     single_tbdr_pass_active   = false;
    bool     clustered_lights_active   = false;
    bool     ui_2level_binning_active  = false;
};

struct T1MetalMemoryBreakdown {
    // Exact sum of [resource allocatedSize] across all engine-owned MTLBuffer / MTLTexture / MTLHeap
    uint64_t engine_buffers_bytes                 = 0u;
    uint64_t engine_textures_bytes                = 0u;
    uint64_t engine_heaps_bytes                   = 0u;
    uint64_t engine_total_bytes                   = 0u;

    // Category breakdown (sums to engine_total_bytes)
    uint64_t geometry_bytes                       = 0u;
    uint64_t dynamic_frame_bytes                  = 0u;
    uint64_t csm_shadow_bytes                     = 0u;
    uint64_t targets_bytes                        = 0u;
    uint64_t readback_bytes                       = 0u;
    uint64_t textures_ui_bytes                    = 0u;

    // DRAM saved by MTLStorageModeMemoryless transient attachments (allocatedSize == 0)
    uint64_t memoryless_saved_bytes               = 0u;

    // Separated macOS driver / process footprint (NEVER mixed into engine_total_bytes!)
    uint64_t metal_device_current_allocated_bytes = 0u;
    uint64_t process_rss_bytes                    = 0u;
    uint64_t process_phys_footprint_bytes         = 0u;

    [[nodiscard]] double engine_total_mib() const noexcept {
        return static_cast<double>(engine_total_bytes) / (1024.0 * 1024.0);
    }
    [[nodiscard]] double metal_device_allocated_mib() const noexcept {
        return static_cast<double>(metal_device_current_allocated_bytes) / (1024.0 * 1024.0);
    }
    [[nodiscard]] double memoryless_saved_mib() const noexcept {
        return static_cast<double>(memoryless_saved_bytes) / (1024.0 * 1024.0);
    }
    [[nodiscard]] double process_rss_mib() const noexcept {
        return static_cast<double>(process_rss_bytes) / (1024.0 * 1024.0);
    }
    [[nodiscard]] double process_phys_footprint_mib() const noexcept {
        return static_cast<double>(process_phys_footprint_bytes) / (1024.0 * 1024.0);
    }
};

struct T1MetalMeshAllocation {
    uint32_t mesh_id          = 0u;
    uint32_t generation       = 1u;
    uint32_t vertex_offset    = 0u;
    uint32_t vertex_count     = 0u;
    uint32_t vertex_capacity  = 0u;
    uint32_t index_offset     = 0u;
    uint32_t index_count      = 0u;
    uint32_t index_capacity   = 0u;
    bool     alive            = true;
    bool     pending_retire   = false;
    bool     is_skinned       = false;
    uint32_t skin_slot        = T1_INVALID_INDEX;
    uint32_t default_mat_id   = 0u;
    float    bound_sphere[4]  = {0.0f, 0.0f, 0.0f, 1.0f};
    uint64_t created_frame    = 0u;
};

using T1MetalTextExpandCallback = std::function<void(
    const AeFrame2DTextV3& desc,
    const char* utf8_bytes,
    std::vector<T1UiDrawCmdGpu>& out_cmds)>;

// Direct C ABI v3 AeFrameRecorderV3 receiver + zero-copy SoA Delta/Span fast path
class T1MetalFrameRecorder {
public:
    T1MetalFrameRecorder();

    void reset(uint32_t default_w, uint32_t default_h);
    void set_text_expander(T1MetalTextExpandCallback cb) { text_expander_ = std::move(cb); }

    [[nodiscard]] AeFrameRecorderV3 make_v3_table() const noexcept;

    uint32_t push_skin_pose(const T1DualQuat* curr_bones, const T1DualQuat* prev_bones, uint32_t bone_count);
    [[nodiscard]] bool lookup_skin_palette_bone_count(uint32_t offset, uint32_t& out_bone_count) const noexcept;
    void     set_skinned_morph_weights(uint32_t mesh_id, const float* weights, uint32_t count);
    void     set_skinned_morph_weights(uint32_t mesh_id, const float* weights, uint32_t count, const float* prev_weights);
    void     set_skinned_morph_weights(uint32_t mesh_id, std::span<const float> weights);
    void     push_ui_cmd(const T1UiDrawCmdGpu& cmd);
    void     clear_ui_cmds() noexcept { ui_cmds_.clear(); draw_table_ui_.clear(); }

    // Causal provenance tracking for pixel-to-draw reverse inspection
    void set_causal_context(uint64_t cause_event_id, uint64_t cause_tick, uint32_t default_entity_id = 0u) noexcept {
        active_cause_event_id_ = cause_event_id;
        active_cause_tick_     = cause_tick;
        active_entity_id_      = default_entity_id;
    }
    void bind_ui_elem_causal(uint32_t elem_id, uint32_t entity_id,
                             uint64_t cause_event_id, uint64_t cause_tick) {
        ui_elem_causal_[elem_id] = CausalMeta{entity_id, cause_event_id, cause_tick, "ui_overlay"};
    }
    void bind_ui_cmd_causal_slot(uint32_t ui_cmd_index, uint32_t entity_id,
                                 uint64_t cause_event_id, uint64_t cause_tick) {
        ui_cmd_causal_slot_[ui_cmd_index] = CausalMeta{entity_id, cause_event_id, cause_tick, "ui_overlay"};
    }
    [[nodiscard]] const std::vector<CausalDrawRecord>& draw_table_3d() const noexcept { return draw_table_3d_; }
    [[nodiscard]] const std::vector<CausalDrawRecord>& draw_table_ui() const noexcept { return draw_table_ui_; }

    // Zero-copy high-density submission (50k+ SoA instances, 2k lights, 4k UI cmds, 32k bones)
    void set_scene_delta_batch(const AeSceneDeltaBatch& batch) noexcept {
        scene_delta_     = batch;
        has_scene_delta_ = true;
    }
    void set_lights_gpu_span(const T1LightGpu* lights, uint32_t count) noexcept {
        lights_span_       = lights;
        lights_span_count_ = count;
    }
    void set_ui_cmds_span(const T1UiDrawCmdGpu* cmds, uint32_t count) noexcept {
        ui_span_       = cmds;
        ui_span_count_ = count;
    }
    void set_skin_bones_span(const T1DualQuat* curr_bones, uint32_t bone_count) noexcept {
        bones_span_       = curr_bones;
        bones_span_count_ = bone_count;
    }

    void set_atmosphere(const T1SceneAtmosphere& atm) { atmosphere_ = atm; }
    void set_time_sec(float t) { time_sec_ = t; }
    void set_character_shadows_enabled(bool enabled) { character_shadows_enabled_ = enabled; }
    void set_csm_enabled(bool enabled) { csm_enabled_ = enabled; }
    void set_local_shadows_enabled(bool enabled) { local_shadows_enabled_ = enabled; }
    void set_sscs_enabled(bool enabled) { sscs_enabled_ = enabled; }
    void set_projection(const T1CameraProjection& p) noexcept { projection_ = p; }
    void set_ortho(bool is_ortho, float ortho_half_height = 2.0f) noexcept {
        projection_.is_ortho          = is_ortho;
        projection_.ortho_half_height = ortho_half_height;
    }
    void set_shade_mode(uint32_t mode) noexcept { shade_mode_ = mode; }

    // Push a light with explicit per-light shadow casting and shadow near-plane control (casts shadows by default)
    bool push_light(const AeFrameLightV3& light, bool cast_shadows = true, float shadow_near_m = 0.0f);
    // Push a light with extended area-light shape, dimensions, tangent axis, and shadow near-plane
    bool push_area_light(const AeFrameLightV3& light, const T1LightExtDesc& ext);

    [[nodiscard]] const AeFrameCameraV3&                  camera() const noexcept { return camera_; }
    [[nodiscard]] const std::vector<AeFrameInstance3DV3>& instances() const noexcept { return instances_; }
    [[nodiscard]] std::vector<AeFrameInstance3DV3>&       mutable_instances() noexcept { return instances_; }
    [[nodiscard]] const std::vector<AeFrameLightV3>&      lights() const noexcept { return lights_; }
    [[nodiscard]] const std::vector<uint8_t>&             light_cast_shadows() const noexcept { return light_cast_shadows_; }
    [[nodiscard]] const std::vector<T1LightExtDesc>&      light_exts() const noexcept { return light_exts_; }
    [[nodiscard]] const std::vector<T1DualQuat>&          curr_bones() const noexcept { return curr_bones_; }
    [[nodiscard]] const std::vector<T1DualQuat>&          prev_bones() const noexcept { return prev_bones_; }
    [[nodiscard]] const std::unordered_map<uint32_t, std::vector<float>>& morph_weights_map() const noexcept {
        return morph_weights_by_mesh_;
    }
    [[nodiscard]] const std::unordered_map<uint32_t, std::vector<float>>& prev_morph_weights_map() const noexcept {
        return prev_morph_weights_by_mesh_;
    }
    [[nodiscard]] const std::vector<T1UiDrawCmdGpu>&      ui_cmds() const noexcept { return ui_cmds_; }
    [[nodiscard]] const std::vector<AeAudioEventV3>&      audio_events() const noexcept { return audio_events_; }
    [[nodiscard]] bool                                    has_scene_delta() const noexcept { return has_scene_delta_; }
    [[nodiscard]] const AeSceneDeltaBatch&                scene_delta() const noexcept { return scene_delta_; }
    [[nodiscard]] const T1LightGpu*                       lights_span() const noexcept { return lights_span_; }
    [[nodiscard]] uint32_t                                lights_span_count() const noexcept { return lights_span_count_; }
    [[nodiscard]] const T1UiDrawCmdGpu*                   ui_span() const noexcept { return ui_span_; }
    [[nodiscard]] uint32_t                                ui_span_count() const noexcept { return ui_span_count_; }
    [[nodiscard]] const T1DualQuat*                       bones_span() const noexcept { return bones_span_; }
    [[nodiscard]] uint32_t                                bones_span_count() const noexcept { return bones_span_count_; }
    [[nodiscard]] uint32_t                                dropped_lights_recorded() const noexcept { return dropped_lights_recorded_; }
    [[nodiscard]] const T1SceneAtmosphere&                atmosphere() const noexcept { return atmosphere_; }
    [[nodiscard]] float                                   time_sec() const noexcept { return time_sec_; }
    [[nodiscard]] bool                                    character_shadows_enabled() const noexcept { return character_shadows_enabled_; }
    [[nodiscard]] bool                                    csm_enabled() const noexcept { return csm_enabled_; }
    [[nodiscard]] bool                                    local_shadows_enabled() const noexcept { return local_shadows_enabled_; }
    [[nodiscard]] bool                                    sscs_enabled() const noexcept { return sscs_enabled_; }
    [[nodiscard]] const T1CameraProjection&               projection() const noexcept { return projection_; }
    [[nodiscard]] uint32_t                                shade_mode() const noexcept { return shade_mode_; }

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
    std::unordered_map<uint32_t, std::vector<float>> morph_weights_by_mesh_;
    std::unordered_map<uint32_t, std::vector<float>> prev_morph_weights_by_mesh_;
    std::vector<T1UiDrawCmdGpu>      ui_cmds_;
    std::vector<AeAudioEventV3>      audio_events_;
    AeSceneDeltaBatch                scene_delta_{};
    bool                             has_scene_delta_         = false;
    const T1LightGpu*                lights_span_             = nullptr;
    uint32_t                         lights_span_count_       = 0u;
    const T1UiDrawCmdGpu*            ui_span_                 = nullptr;
    uint32_t                         ui_span_count_           = 0u;
    const T1DualQuat*                bones_span_              = nullptr;
    uint32_t                         bones_span_count_        = 0u;
    uint32_t                         dropped_lights_recorded_ = 0u;
    T1SceneAtmosphere                atmosphere_{};
    T1MetalTextExpandCallback        text_expander_;
    float                            time_sec_                  = 0.0f;
    bool                             character_shadows_enabled_ = true;
    bool                             csm_enabled_               = true;
    bool                             local_shadows_enabled_     = true;
    bool                             sscs_enabled_              = true;
    T1CameraProjection               projection_{};
    uint32_t                         shade_mode_                = T1_SHADE_MODE_PBR;
    uint64_t                         active_cause_event_id_     = 0u;
    uint64_t                         active_cause_tick_         = 0u;
    uint32_t                         active_entity_id_          = 0u;
    std::vector<CausalDrawRecord>    draw_table_3d_;
    std::vector<CausalDrawRecord>    draw_table_ui_;
    std::unordered_map<uint32_t, CausalMeta> ui_elem_causal_;
    std::unordered_map<uint32_t, CausalMeta> ui_cmd_causal_slot_;
};

class T1MetalRenderer {
public:
    T1MetalRenderer();
    ~T1MetalRenderer();

    T1MetalRenderer(const T1MetalRenderer&) = delete;
    T1MetalRenderer& operator=(const T1MetalRenderer&) = delete;

    [[nodiscard]] bool init(const T1MetalConfig& cfg, std::string& out_error);
    void shutdown();

    // Unified 64B ReifyVertex scene registration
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
    [[nodiscard]] T1MeshHandle    mesh_handle(uint32_t mesh_id) const noexcept;
    [[nodiscard]] bool            is_valid_mesh_handle(T1MeshHandle handle) const noexcept;
    [[nodiscard]] bool            unload_mesh(T1MeshHandle handle, std::string* out_error = nullptr);
    [[nodiscard]] bool            update_static_mesh(T1MeshHandle handle,
                                                     const ReifyVertex* verts, uint32_t vert_count,
                                                     const uint32_t* indices, uint32_t index_count,
                                                     std::string* out_error = nullptr);
    [[nodiscard]] bool            unregister_skinned_mesh(T1MeshHandle handle,
                                                          std::string* out_error = nullptr);
    [[nodiscard]] T1TextureHandle texture_handle(uint32_t tex_slot) const noexcept;
    [[nodiscard]] bool            is_valid_texture_handle(T1TextureHandle handle) const noexcept;
    [[nodiscard]] bool            unload_texture(T1TextureHandle handle, std::string* out_error = nullptr);
    [[nodiscard]] bool            unload_material_texture(uint32_t tex_slot, std::string* out_error = nullptr);
    void                          reclaim_deferred_resources(bool force_wait_idle = false);
    [[nodiscard]] T1AssetLifecycleStats asset_lifecycle_stats() const noexcept;
    [[nodiscard]] uint64_t        velocity_cut_count() const noexcept;

    // External target handles for independent post/VFX modules (e.g. VfxMetalRenderer)
    void                                 set_store_world_normal_enabled(bool enabled);
    [[nodiscard]] bool                   store_world_normal_enabled() const noexcept;
    [[nodiscard]] T1MetalExternalTargets external_target_handles() const noexcept;
    uint32_t register_skinned_mesh(const T1SkinBindVertex* bind_verts, uint32_t vert_count,
                                   const uint32_t* indices, uint32_t index_count,
                                   uint32_t bone_count,
                                   std::string* out_error = nullptr);
    uint32_t register_skinned_mesh_8(const T1SkinBindVertex8* bind_verts, uint32_t vert_count,
                                     const uint32_t* indices, uint32_t index_count,
                                     uint32_t bone_count,
                                     std::string* out_error = nullptr);
    [[nodiscard]] bool     set_mesh_morph_targets(uint32_t mesh_id,
                                                  const T1MorphTargetDesc* targets,
                                                  uint32_t target_count,
                                                  std::string* out_error = nullptr);
    [[nodiscard]] uint32_t mesh_morph_target_count(uint32_t mesh_id) const noexcept;
    uint32_t clone_skinned_mesh_slot(uint32_t src_mesh_id,
                                     std::string* out_error = nullptr);

    uint32_t register_material(const T1PbrMaterial& mat, std::string* out_error = nullptr);
    void     update_material(uint32_t mat_id, const T1PbrMaterial& mat);
    void     set_material_surf_program(uint32_t mat_id, const AeSurfProgram256& prog, bool enable_flag = true);
    void     set_material_custom_params(uint32_t mat_id, const void* data, size_t bytes);

    // Custom MSL material shader slots (slot_id in [1..T1_MAX_CUSTOM_MATERIAL_SLOTS]; 0 = built-in PBR).
    // Fail-closed: compilation errors return false, write diagnostics to out_error, and leave existing slots intact.
    [[nodiscard]] bool set_custom_material_shader(uint32_t slot_id,
                                                  const T1CustomMaterialShaderDesc& desc,
                                                  std::string* out_error = nullptr);
    void               clear_custom_material_shader(uint32_t slot_id);
    [[nodiscard]] bool has_custom_material_shader(uint32_t slot_id) const noexcept;

    // Custom full-screen MSL post-process pass executed after 3D lighting and before 2D UI overlay.
    // Fail-closed: compilation errors return false, write diagnostics to out_error, and leave existing pass intact.
    [[nodiscard]] bool set_custom_fullscreen_pass(const T1CustomFullscreenPassDesc& desc,
                                                  std::string* out_error = nullptr);
    void               clear_custom_fullscreen_pass();
    [[nodiscard]] bool has_custom_fullscreen_pass() const noexcept;
    void               set_custom_fullscreen_params(const void* data, size_t bytes);

    uint32_t upload_material_texture_rgba8(const uint8_t* rgba8, uint32_t w, uint32_t h, const char* name = "mat_tex", std::string* out_error = nullptr);
    uint32_t upload_material_texture_bc7(const uint8_t* bc7_bytes, uint64_t byte_len, uint32_t w, uint32_t h, const char* name = "mat_tex_bc7", std::string* out_error = nullptr);
    bool     upload_ui_texture_rgba8(uint32_t slot, const uint8_t* rgba8, uint32_t w, uint32_t h, const char* name = "ui_tex");
    bool     upload_ui_texture_bc7(uint32_t slot, const uint8_t* bc7_bytes, uint64_t byte_len, uint32_t w, uint32_t h, const char* name = "ui_tex_bc7");
    bool     upload_ui_font_atlas_rgb8(uint32_t slot, const uint8_t* rgb8, uint32_t w, uint32_t h, const char* name = "ui_msdf");

    // Explicit resource registration error diagnostics (populated whenever T1_INVALID_INDEX is returned)
    [[nodiscard]] const std::string& last_error() const noexcept;
    void                             clear_last_error() noexcept;
    [[nodiscard]] uint32_t           resource_error_count() const noexcept;
    [[nodiscard]] uint32_t           max_bindless_textures() const noexcept;
    [[nodiscard]] uint32_t           material_texture_count() const noexcept;
    [[nodiscard]] uint32_t           material_count() const noexcept;

    // Anti-aliasing mode (None / Fxaa / Taa) and temporal history control
    void                   set_aa_mode(T1AaMode mode);
    [[nodiscard]] T1AaMode aa_mode() const noexcept;
    void                   reset_taa_history();

    void set_compute_sha256_on_readback(bool enabled);
    void set_strict_submission(bool enabled);
    void set_inspect_enabled(bool enabled);
    [[nodiscard]] bool     inspect_enabled() const noexcept;
    [[nodiscard]] bool     inspect_ready() const noexcept;
    [[nodiscard]] uint32_t validation_error_count() const noexcept;
    [[nodiscard]] bool     validation_active() const noexcept;

    // Real macOS CAMetalLayer WSI binding & live dynamic resize
    [[nodiscard]] bool attach_metal_layer(void* ca_metal_layer, bool display_sync_enabled, std::string& out_error);
    void               detach_metal_layer();
    [[nodiscard]] bool resize(uint32_t new_width, uint32_t new_height, std::string& out_error);

    // Execute one full Metal T1 frame (offscreen).
    // request_readback == false: pure asynchronous 3-Ring (0 waitUntilCompleted calls!); returns recycled
    //                            completed slot GPUStartTime/GPUEndTime telemetry in out_stats.
    // request_readback == true:  synchronous InspectCapture readback (RGBA8, ObjectID, Depth, ShadowMask, SHA-256).
    [[nodiscard]] bool render_frame(
        const T1MetalFrameRecorder& rec,
        bool request_readback,
        T1FrameStats& out_stats,
        T1ReadbackData* out_readback = nullptr,
        InspectCapture* out_inspect = nullptr);

    // Execute one full Metal T1 frame and present asynchronously to attached CAMetalLayer
    // via [layer nextDrawable] + [cb presentDrawable:drawable] (0 waitUntilCompleted calls!).
    [[nodiscard]] bool present_frame(
        const T1MetalFrameRecorder& rec,
        T1FrameStats& out_stats);

    // Read back the most recently rendered rt_color_out texture (after wait_idle()) for WSI pixel proof
    [[nodiscard]] bool readback_last_color_rgba8(std::vector<uint8_t>& out_rgba8, uint32_t& out_w, uint32_t& out_h);

    // Wait for all in-flight Metal command buffers to complete
    void wait_idle();

    // Async 3-Ring telemetry & completed GPU timing harvest
    [[nodiscard]] T1MetalAsyncTelemetry async_telemetry() const;
    void reset_async_telemetry();
    void drain_completed_gpu_times_ms(std::vector<double>& out_gpu_ms);

    // Read back GPU-skinned ReifyVertex positions from unified_vbo for CPU-vs-GPU accuracy proof
    [[nodiscard]] bool readback_skinned_vertices(uint32_t mesh_id, std::vector<ReifyVertex>& out_verts);

    [[nodiscard]] const T1MetalMeshAllocation& get_mesh(uint32_t mesh_id) const;
    [[nodiscard]] uint32_t width() const noexcept;
    [[nodiscard]] uint32_t height() const noexcept;
    [[nodiscard]] T1MetalDeviceInfo device_info() const;
    [[nodiscard]] T1MetalMemoryBreakdown memory_breakdown() const;

    // Metal Y-up Reversed-Z projection helpers (Z in [0,1]: Near=1, Far=0; NDC Y=+1 maps to top pixel y=0)
    static void compute_camera_matrices(const AeFrameCameraV3& cam,
                                        float out_view[16], float out_proj[16],
                                        float out_vp[16], float out_inv_vp[16]);
    static void compute_camera_matrices_ext(const AeFrameCameraV3& cam,
                                            const T1CameraProjection& proj,
                                            float out_view[16], float out_proj[16],
                                            float out_vp[16], float out_inv_vp[16]);

    // Project world point using Metal VP matrix into top-left pixel coordinates [0..w-1, 0..h-1]
    static bool project_world_to_pixel(const float vp[16], uint32_t w, uint32_t h,
                                       const float world_pos[3], int& out_px, int& out_py,
                                       float* out_ndc_z = nullptr);

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

// Deterministic utilities (OpenSSL SHA-256 & libpng RGBA8 writer)
[[nodiscard]] std::string metal_sha256_hex(const void* data, size_t size);
[[nodiscard]] bool write_metal_png_rgba8(const std::string& path, uint32_t w, uint32_t h, const uint8_t* rgba8);

} // namespace ae::gfx
