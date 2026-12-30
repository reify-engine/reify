#pragma once
// ae/vfx/vfx_renderer.hpp — Wave 4 C22 Vulkan GPU VFX Render Pass
// - Pass 1: Reversed-Z Depth-Projected Decals (world pos reconstruction + normal-angle anti-stretch fade)
// - Pass 2: Order-Independent Weighted Blended OIT (McGuire & Bavoil) + Soft Particles (Particles + Spline Ribbons)
// - Pass 3: Single-Pass Fullscreen WBOIT + Decal Composite onto opaque color target + deterministic front-most
//           translucent causal ID (`trans_packed_id`) integration with C12 `InspectCapture` & `Why-Invisible`.

#include "ae/vfx_batch_v1.h"
#include "ae/vfx/vfx_sim.hpp"
#include "ae/vfx/vfx_types.hpp"
#include "ae/vfx/vfx_why.hpp"

#if defined(AE_VFX_HAS_VULKAN)
#include "ae/gfx/inspect_causal.hpp"
#include "ae/gfx/t1_renderer.hpp"
#include "ae/gfx/t1_rhi.hpp"
#include <vulkan/vulkan.h>
#endif

#if defined(AE_VFX_HAS_METAL)
#include "ae/gfx/t1_metal.hpp"
#endif

#include <array>
#include <cstdint>
#include <memory>
#include <string>
#include <vector>

namespace ae::vfx {

// Compile-time 1:1 binary layout parity between C23 sidecar `ae/vfx_batch_v1.h` and GPU VFX structs
static_assert(sizeof(AeVfxParticleV1) == sizeof(VfxParticleInstanceGpu));
static_assert(alignof(AeVfxParticleV1) == alignof(VfxParticleInstanceGpu));
static_assert(offsetof(AeVfxParticleV1, pos_size) == offsetof(VfxParticleInstanceGpu, pos_size));
static_assert(offsetof(AeVfxParticleV1, color_rgba) == offsetof(VfxParticleInstanceGpu, color_rgba));
static_assert(offsetof(AeVfxParticleV1, anim_soft) == offsetof(VfxParticleInstanceGpu, anim_soft));
static_assert(offsetof(AeVfxParticleV1, meta) == offsetof(VfxParticleInstanceGpu, meta));

static_assert(sizeof(AeVfxRibbonVertV1) == sizeof(VfxRibbonVertexGpu));
static_assert(alignof(AeVfxRibbonVertV1) == alignof(VfxRibbonVertexGpu));
static_assert(offsetof(AeVfxRibbonVertV1, pos_u) == offsetof(VfxRibbonVertexGpu, pos_u));
static_assert(offsetof(AeVfxRibbonVertV1, color_rgba) == offsetof(VfxRibbonVertexGpu, color_rgba));
static_assert(offsetof(AeVfxRibbonVertV1, params) == offsetof(VfxRibbonVertexGpu, params));
static_assert(offsetof(AeVfxRibbonVertV1, meta) == offsetof(VfxRibbonVertexGpu, meta));

static_assert(sizeof(AeVfxDecalV1) == sizeof(VfxDecalGpu));
static_assert(alignof(AeVfxDecalV1) == alignof(VfxDecalGpu));
static_assert(offsetof(AeVfxDecalV1, world_from_decal) == offsetof(VfxDecalGpu, world_from_decal));
static_assert(offsetof(AeVfxDecalV1, world_to_decal) == offsetof(VfxDecalGpu, world_to_decal));
static_assert(offsetof(AeVfxDecalV1, decal_normal_fade) == offsetof(VfxDecalGpu, decal_normal_fade));
static_assert(offsetof(AeVfxDecalV1, albedo_rgba) == offsetof(VfxDecalGpu, albedo_rgba));
static_assert(offsetof(AeVfxDecalV1, emissive_rough) == offsetof(VfxDecalGpu, emissive_rough));
static_assert(offsetof(AeVfxDecalV1, meta) == offsetof(VfxDecalGpu, meta));

// Zero-copy view of a `VfxWorld`'s GPU arrays as an `AeVfxFrameDescV1` sidecar descriptor.
inline AeVfxFrameDescV1 make_vfx_frame_desc_v1(const VfxWorld& world,
                                               float time_sec = 0.0f,
                                               uint32_t flags = 0u) noexcept {
    AeVfxFrameDescV1 desc{};
    const auto& p = world.particles().gpu_instances();
    const auto& rv = world.ribbons().gpu_vertices();
    const auto& ri = world.ribbons().gpu_indices();
    const auto& d = world.decals().gpu_decals();
    desc.particle_count      = static_cast<uint32_t>(p.size());
    desc.ribbon_vertex_count = static_cast<uint32_t>(rv.size());
    desc.ribbon_index_count  = static_cast<uint32_t>(ri.size());
    desc.decal_count         = static_cast<uint32_t>(d.size());
    desc.flags               = flags;
    desc.reserved_zero       = 0u;
    desc.time_sec            = time_sec;
    desc.reserved_pad0       = 0u;
    desc.particles           = p.empty()  ? nullptr : reinterpret_cast<const AeVfxParticleV1*>(p.data());
    desc.ribbon_vertices     = rv.empty() ? nullptr : reinterpret_cast<const AeVfxRibbonVertV1*>(rv.data());
    desc.ribbon_indices      = ri.empty() ? nullptr : ri.data();
    desc.decals              = d.empty()  ? nullptr : reinterpret_cast<const AeVfxDecalV1*>(d.data());
    desc.batch_hash_64       = ae_vfx_frame_desc_v1_hash(&desc);
    return desc;
}

struct VfxRendererConfig {
    uint32_t    width               = 1920u;
    uint32_t    height              = 1080u;
    uint32_t    max_particles       = kDefaultMaxParticles;
    uint32_t    max_ribbon_vertices = 131072u;
    uint32_t    max_ribbon_indices  = 393216u;
    uint32_t    max_decals          = kMaxDecals;
    bool        enable_inspect      = false;
#ifdef AE_VFX_SHADER_SPV_DIR
    std::string shader_spv_dir      = AE_VFX_SHADER_SPV_DIR;
#else
    std::string shader_spv_dir;
#endif
};

struct VfxRenderStats {
    double      decal_gpu_ms       = 0.0;
    double      wboit_gpu_ms       = 0.0;
    double      composite_gpu_ms   = 0.0;
    double      total_gpu_ms       = 0.0; // decal + wboit + composite (excludes optional readback)
    double      cpu_upload_ms      = 0.0;
    uint32_t    particle_count     = 0u;
    uint32_t    ribbon_vertex_count = 0u;
    uint32_t    ribbon_index_count = 0u;
    uint32_t    decal_count        = 0u;
    uint32_t    truncated_particles = 0u;
    uint32_t    truncated_ribbon_verts = 0u;
    uint32_t    truncated_ribbon_indices = 0u;
    uint32_t    truncated_decals   = 0u;
    std::string frame_sha256;
};

struct VfxRenderOptions {
    bool     inspect_active         = false;
    bool     disable_soft_particles = false;
    bool     request_readback       = false;
    bool     reverse_particle_order = false; // For WBOIT order-independence verification
    uint32_t shuffle_particle_seed  = 0u;    // Non-zero => deterministic permutation of submission order
    float    sun_dir[3]             = {0.42f, 0.78f, 0.46f};
    float    sun_intensity          = 2.6f;
    float    ambient_rgb[3]         = {0.0f, 0.0f, 0.0f}; // Scene linear ambient for decal shading (0 in dark rooms)
    float    time_sec               = 0.0f;
};

struct VfxReadbackData {
    uint32_t              width  = 0u;
    uint32_t              height = 0u;
    std::vector<uint8_t>  rgba8;
    std::vector<uint32_t> trans_packed_id;
};

#if defined(AE_VFX_HAS_VULKAN)

class VfxRenderer {
public:
    VfxRenderer() = default;
    ~VfxRenderer();

    VfxRenderer(const VfxRenderer&) = delete;
    VfxRenderer& operator=(const VfxRenderer&) = delete;

    [[nodiscard]] bool init(ae::gfx::T1VulkanDevice& dev, const VfxRendererConfig& cfg, std::string& out_error);
    void shutdown();

    // Render VFX directly onto T1Renderer's opaque color + Reversed-Z depth + world normal targets.
    // When `io_inspect != nullptr` and `opts.inspect_active == true`, appends VFX CausalDrawRecords to
    // `io_inspect->draw_table_3d`, updates `io_inspect->trans_packed_id` & `io_inspect->rgb_rgba8`,
    // and fills `out_inspect_log` for `query_vfx_why_invisible_with_capture`.
    [[nodiscard]] bool render_on_t1(
        const ae::gfx::T1Renderer& t1,
        const AeFrameCameraV3& cam,
        const ae::gfx::T1CameraProjection& proj,
        const VfxWorld& world,
        const VfxRenderOptions& opts,
        VfxRenderStats& out_stats,
        VfxReadbackData* out_readback = nullptr,
        ae::gfx::InspectCapture* io_inspect = nullptr,
        VfxInspectLog* out_inspect_log = nullptr);

    // Export a 2048x1152 2x2 visual verification contact sheet PNG (`vfx_sheet.png`) from 4 panel images.
    struct SheetPanel {
        const std::vector<uint8_t>* rgba8 = nullptr;
        uint32_t                    width = 0u;
        uint32_t                    height = 0u;
        std::string                 title;
        std::string                 subtitle;
    };
    [[nodiscard]] static bool export_2x2_sheet_png(
        const std::string& out_path,
        const std::string& header_banner,
        const std::array<SheetPanel, 4>& panels);

private:
    struct RingSlot {
        VkCommandPool   cmd_pool   = VK_NULL_HANDLE;
        VkCommandBuffer cmd        = VK_NULL_HANDLE;
        VkFence         fence      = VK_NULL_HANDLE;
        VkQueryPool     ts_pool    = VK_NULL_HANDLE;
        bool            submitted  = false;

        ae::gfx::BufferHandle ubo;
        ae::gfx::BufferHandle particles;
        ae::gfx::BufferHandle ribbon_verts;
        ae::gfx::BufferHandle ribbon_indices;
        ae::gfx::BufferHandle decals;
        ae::gfx::BufferHandle inspect_stats; // HostShared VfxInspectSlotStatsGpu[kMaxCausalSlots]

        VkDescriptorSet ds_decal   = VK_NULL_HANDLE;
        VkDescriptorSet ds_wboit   = VK_NULL_HANDLE;
        VkDescriptorSet ds_comp    = VK_NULL_HANDLE;
    };

    bool create_targets_and_passes(std::string& out_error);
    bool create_pipelines(std::string& out_error);
    void update_slot_descriptors(RingSlot& s,
                                 VkImageView color_view,
                                 VkImageView depth_view,
                                 VkImageView normal_view,
                                 VkImageView trans_id_view);

    ae::gfx::T1VulkanDevice* dev_ = nullptr;
    VfxRendererConfig        cfg_{};
    bool                     initialized_ = false;
    uint64_t                 frame_index_ = 0u;

    // Static unit OBB cube vertex/index buffers (8 verts, 36 indices)
    ae::gfx::BufferHandle    cube_vbo_;
    ae::gfx::BufferHandle    cube_ibo_;

    // Owned intermediate VFX targets (W x H)
    ae::gfx::TextureHandle   rt_decal_color_;   // RGBA16F (premultiplied albedo+emissive, a=coverage)
    ae::gfx::TextureHandle   rt_decal_rough_;   // R16F    (roughness modulation delta)
    ae::gfx::TextureHandle   rt_wboit_accum_;   // RGBA16F (sum C*a*w, sum a*w)
    ae::gfx::TextureHandle   rt_wboit_reveal_;  // R16F    (prod (1 - a))
    ae::gfx::TextureHandle   rt_vfx_front_id_;  // R32_UINT (atomicMax (revz16<<16)|slot16)
    ae::gfx::TextureHandle   dummy_trans_id_;   // 1x1 R32_UINT fallback when T1 inspect target absent

    // On-demand readback staging buffers
    ae::gfx::BufferHandle    rb_color_;
    ae::gfx::BufferHandle    rb_trans_id_;

    // Render passes & framebuffers (fb_wboit_ is lazily bound to T1 depth view)
    VkRenderPass             rp_decal_          = VK_NULL_HANDLE;
    VkFramebuffer            fb_decal_          = VK_NULL_HANDLE;
    VkRenderPass             rp_wboit_          = VK_NULL_HANDLE;
    VkFramebuffer            fb_wboit_          = VK_NULL_HANDLE;
    VkImageView              fb_wboit_depth_vw_ = VK_NULL_HANDLE;

    VkDescriptorPool         desc_pool_         = VK_NULL_HANDLE;
    VkDescriptorSetLayout    dsl_decal_         = VK_NULL_HANDLE;
    VkDescriptorSetLayout    dsl_wboit_         = VK_NULL_HANDLE;
    VkDescriptorSetLayout    dsl_comp_          = VK_NULL_HANDLE;

    VkPipelineLayout         pl_decal_          = VK_NULL_HANDLE;
    VkPipelineLayout         pl_wboit_          = VK_NULL_HANDLE;
    VkPipelineLayout         pl_comp_           = VK_NULL_HANDLE;

    VkPipeline               pipe_decal_            = VK_NULL_HANDLE;
    VkPipeline               pipe_decal_inspect_    = VK_NULL_HANDLE;
    VkPipeline               pipe_particle_         = VK_NULL_HANDLE;
    VkPipeline               pipe_particle_inspect_ = VK_NULL_HANDLE;
    VkPipeline               pipe_ribbon_           = VK_NULL_HANDLE;
    VkPipeline               pipe_ribbon_inspect_   = VK_NULL_HANDLE;
    VkPipeline               pipe_comp_             = VK_NULL_HANDLE;
    VkPipeline               pipe_comp_inspect_     = VK_NULL_HANDLE;

    std::array<RingSlot, 2>  slots_{};
    std::vector<VfxParticleInstanceGpu> scratch_reordered_particles_;
};

#endif // AE_VFX_HAS_VULKAN

#if defined(AE_VFX_HAS_METAL)

// Apple Metal T1 3-Pass VFX Renderer:
//   - Pass 1: Reversed-Z Depth-Projected Decals (world pos reconstruction + oct world normal / depth-deriv fallback)
//   - Pass 2: Weighted Blended OIT (McGuire & Bavoil) + Soft Particles (Particles + Spline Ribbons)
//   - Pass 3: Fullscreen Compute Composite matching Vulkan `vfx_wboit_comp.comp:50-87` 1:1
class VfxMetalRenderer {
public:
    VfxMetalRenderer();
    ~VfxMetalRenderer();

    VfxMetalRenderer(const VfxMetalRenderer&) = delete;
    VfxMetalRenderer& operator=(const VfxMetalRenderer&) = delete;

    // Initializes Metal VFX targets & 3-pass pipelines bound to `t1`'s device/queue and enables
    // world-normal storage on `t1` for exact decal normal-angle anti-stretch attenuation.
    [[nodiscard]] bool init(ae::gfx::T1MetalRenderer& t1, const VfxRendererConfig& cfg, std::string& out_error);
    void shutdown();

    [[nodiscard]] bool render_on_t1(
        const ae::gfx::T1MetalRenderer& t1,
        const AeFrameCameraV3& cam,
        const ae::gfx::T1CameraProjection& proj,
        const VfxWorld& world,
        const VfxRenderOptions& opts,
        VfxRenderStats& out_stats,
        VfxReadbackData* out_readback = nullptr);

    // Direct zero-copy sidecar ABI batch submission (validates `batch` fail-closed via `ae_vfx_frame_desc_v1_validate`).
    [[nodiscard]] bool render_batch_on_t1(
        const ae::gfx::T1MetalRenderer& t1,
        const AeFrameCameraV3& cam,
        const ae::gfx::T1CameraProjection& proj,
        const AeVfxFrameDescV1& batch,
        const VfxRenderOptions& opts,
        VfxRenderStats& out_stats,
        VfxReadbackData* out_readback = nullptr,
        std::string* out_error = nullptr);

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

#endif // AE_VFX_HAS_METAL

} // namespace ae::vfx
