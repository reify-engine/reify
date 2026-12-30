#pragma once
// ae/gfx/sweep_renderer.hpp — Wave 3 C16: Single-Pass 16..64 Candidate Parallel Variant Explorer
//
// Dual high-speed GPU execution paths over a shared T1Renderer scene table (0 geometry re-uploads):
//   1. Fast-Path (<0.20 s for 64 candidates): fixed camera/geometry/shadow variations (sun color/intensity,
//      exposure, fog, ambient, sky, PBR roughness/metallic/base_color overrides). Rasterizes G-Buffer ONCE,
//      uploads T1SweepCandidateGpu[64], and shades all 64 tiles into a 2048x2048 atlas in ONE compute dispatch.
//   2. Full-Path (<0.50 s for 64 candidates on T1/T2; <=16 on T3): camera angle/FOV/distance, sun direction,
//      pose/tick, or transform variations recorded into ONE VkCommandBuffer with VK_DYNAMIC_STATE_VIEWPORT/SCISSOR,
//      1 vkQueueSubmit, 1 fence wait, and 1 readback.
//
// Guarantees:
//   - 0% aesthetic scoring / value judgment ("visual_quality": "not_measured").
//   - 100% deterministic GPU integer/histogram physical metrics reduction (`sweep_metrics_reduce.comp`).
//   - 64/64 tile Order-Reversal 0-bit Parity (tile-local raster & SSCS jitter, pure unlabeled tile SHA-256).

#include "ae/gfx/t1_renderer.hpp"
#include "ae/gfx/t1_types.hpp"

#if defined(AE_ENABLE_VULKAN) || (defined(__has_include) && __has_include(<vulkan/vulkan.h>))

#include <array>
#include <cstdint>
#include <string>
#include <vector>

namespace ae::gfx {

inline constexpr uint32_t kSweepMaxCandidatesT1T2 = 64u;
inline constexpr uint32_t kSweepMaxCandidatesT3   = 16u;

enum class SweepPathMode : uint8_t {
    Auto      = 0,
    ForceFast = 1,
    ForceFull = 2,
};

enum class SweepResolvedPath : uint8_t {
    FastPath = 0,
    FullPath = 1,
};

// Exact binary parity with `T1SweepCandidateGpu` in `shaders/t1_shade_sweep.comp` (160 bytes).
struct alignas(16) T1SweepCandidateGpu {
    float    sun_color_intensity[4] = {1.0f, 0.96f, 0.90f, 3.0f};
    float    fog_color_density[4]   = {0.14f, 0.18f, 0.24f, 0.008f};
    float    ambient_ground_mode[4] = {0.08f, 0.08f, 0.09f, 0.0f};
    float    ambient_sky_int[4]     = {0.18f, 0.22f, 0.28f, 1.0f};
    float    sky_horizon_cloud[4]   = {0.16f, 0.22f, 0.30f, 0.12f};
    float    sky_zenith_disc[4]     = {0.05f, 0.09f, 0.16f, 0.65f};
    float    post_params[4]         = {1.0f, 0.38f, 0.08f, 0.88f};
    float    mat_albedo_override[4] = {1.0f, 1.0f, 1.0f, 0.0f};     // w=0 multiply tint, w=1 replace
    float    mat_pbr_override[4]    = {-1.0f, -1.0f, 1.0f, 1.0f};   // x=rough (<0 keep), y=metal (<0 keep), z=r_scale, w=m_scale
    uint32_t flags[4]               = {1u, 1u, 1u, 0u};             // x=csm, y=sscs, z=draw_label, w=tile_index
};
static_assert(sizeof(T1SweepCandidateGpu) == 160, "T1SweepCandidateGpu must be 160 bytes");
static_assert(alignof(T1SweepCandidateGpu) == 16);

// Exact binary parity with `T1SweepTileMetricsGpu` in `shaders/sweep_metrics_reduce.comp` (64 bytes).
struct alignas(16) T1SweepTileMetricsGpu {
    uint32_t total_pixels         = 0u;
    uint32_t fg_pixels            = 0u;
    uint32_t shadowed_fg_pixels   = 0u;
    uint32_t clipped_white_pixels = 0u;

    uint32_t crushed_black_pixels = 0u;
    uint32_t nan_inf_count        = 0u;
    uint32_t luma_sum_lo          = 0u;
    uint32_t luma_sum_hi          = 0u;

    uint32_t p05_bin              = 0u;
    uint32_t p50_bin              = 0u;
    uint32_t p95_bin              = 0u;
    uint32_t min_bin              = 0u;

    uint32_t max_bin              = 0u;
    uint32_t pad0                 = 0u;
    uint32_t pad1                 = 0u;
    uint32_t pad2                 = 0u;
};
static_assert(sizeof(T1SweepTileMetricsGpu) == 64, "T1SweepTileMetricsGpu must be 64 bytes");
static_assert(alignof(T1SweepTileMetricsGpu) == 16);

struct SweepCandidateSpec {
    std::string id;

    // Fast-Path overrides (fixed camera, fixed geometry, fixed CSM shadow map)
    bool  has_sun_color          = false;
    float sun_color[3]           = {1.0f, 0.96f, 0.90f};
    bool  has_sun_intensity      = false;
    float sun_intensity          = 3.0f;
    bool  has_exposure           = false;
    float exposure               = 1.0f;
    bool  has_fog_density        = false;
    float fog_density            = 0.008f;
    bool  has_fog_color          = false;
    float fog_color[3]           = {0.14f, 0.18f, 0.24f};
    bool  has_ambient_ground     = false;
    float ambient_ground[3]      = {0.08f, 0.08f, 0.09f};
    bool  has_ambient_sky        = false;
    float ambient_sky[3]         = {0.18f, 0.22f, 0.28f};
    bool  has_ambient_intensity  = false;
    float ambient_intensity      = 1.0f;
    bool  has_sky_horizon        = false;
    float sky_horizon[3]         = {0.16f, 0.22f, 0.30f};
    bool  has_sky_zenith         = false;
    float sky_zenith[3]          = {0.05f, 0.09f, 0.16f};
    bool  has_sscs_strength      = false;
    float sscs_strength          = 0.88f;
    bool  has_csm_enabled        = false;
    bool  csm_enabled            = true;
    bool  has_sscs_enabled       = false;
    bool  sscs_enabled           = true;
    uint32_t shade_mode          = T1_SHADE_MODE_PBR;

    // Material overrides (evaluated in Fast-Path & Full-Path without re-uploading meshes)
    bool  has_roughness_override  = false;
    float roughness_override      = -1.0f; // [0.04, 0.98]
    float roughness_scale         = 1.0f;
    bool  has_metallic_override   = false;
    float metallic_override       = -1.0f; // [0.0, 1.0]
    float metallic_scale          = 1.0f;
    bool  has_base_color_tint     = false;
    float base_color_tint[3]      = {1.0f, 1.0f, 1.0f};
    bool  has_base_color_override = false;
    float base_color_override[3]  = {1.0f, 1.0f, 1.0f};

    // Full-Path triggers (camera, sun direction / CSM shadows, geometry / pose / tick)
    bool               has_camera_override     = false;
    AeFrameCameraV3    camera_override{};
    bool               has_projection_override = false;
    T1CameraProjection projection_override{};
    bool               has_sun_dir             = false;
    float              sun_dir[3]              = {0.42f, 0.80f, 0.42f}; // vector TOWARDS sun
    bool               has_tick                = false;
    uint64_t           tick                    = 0u;
    bool               has_anim_phase          = false;
    float              anim_phase              = 0.0f;
    const T1FrameRecorder* scene_override      = nullptr;

    // Optional verbatim JSON object string of candidate parameters for reporting
    std::string        params_json_raw;
};

struct SweepConfig {
    uint32_t      atlas_width  = 2048u;
    uint32_t      atlas_height = 2048u;
    uint32_t      cols         = 0u; // 0 = auto (4 for <=16, 8 for 17..64)
    uint32_t      rows         = 0u; // 0 = auto (4 for <=16, 8 for 17..64)
    SweepPathMode path_mode    = SweepPathMode::Auto;
    bool          draw_labels  = true;
    std::string   out_png_path; // Optional: writes fast deterministic 2048x2048 contact sheet PNG
};

struct SweepTileResult {
    uint32_t    index               = 0u;
    uint32_t    col                 = 0u;
    uint32_t    row                 = 0u;
    uint32_t    tile_x              = 0u;
    uint32_t    tile_y              = 0u;
    uint32_t    tile_w              = 0u;
    uint32_t    tile_h              = 0u;
    std::string id;
    std::string params_json_raw;

    // Pure physical measurements (0% value judgment)
    double      mean_luma           = 0.0;
    double      p05_luma            = 0.0;
    double      p50_luma            = 0.0;
    double      p95_luma            = 0.0;
    double      clipped_white_pct   = 0.0;
    double      crushed_black_pct   = 0.0;
    double      dynamic_range_stops = 0.0;
    double      shadow_coverage_pct = 0.0;
    double      silhouette_fill_pct = 0.0;
    uint32_t    nan_inf_count       = 0u;
    uint32_t    total_pixels        = 0u;
    uint32_t    fg_pixels           = 0u;

    std::string tile_sha256;         // Pure unlabeled tile RGBA8 SHA-256 (Order-Reversal invariant!)
    std::string labeled_tile_sha256; // Labeled tile RGBA8 SHA-256 (after #00..#63 badge)
};

struct SweepResult {
    bool              ok                 = false;
    std::string       error_code;
    std::string       error_message;
    QualityTier       tier               = QualityTier::T1;
    SweepResolvedPath resolved_path      = SweepResolvedPath::FastPath;
    uint32_t          atlas_width        = 0u;
    uint32_t          atlas_height       = 0u;
    uint32_t          cols               = 0u;
    uint32_t          rows               = 0u;
    uint32_t          tile_width         = 0u;
    uint32_t          tile_height        = 0u;
    uint32_t          candidate_count    = 0u;
    uint32_t          total_nan_inf      = 0u;

    double            gpu_submit_wait_ms = 0.0;
    double            hash_ms            = 0.0;
    double            png_encode_ms      = 0.0;
    double            total_wall_ms      = 0.0;

    std::string       sheet_png_path;
    std::string       sheet_png_sha256;
    std::string       atlas_labeled_sha256;
    std::string       atlas_pure_sha256;

    std::vector<SweepTileResult> tiles;
    std::vector<uint8_t>         atlas_labeled_rgba8; // Optional copy when caller requests pixels
};

class SweepRenderer {
public:
    SweepRenderer() = default;
    ~SweepRenderer();

    SweepRenderer(const SweepRenderer&) = delete;
    SweepRenderer& operator=(const SweepRenderer&) = delete;

    [[nodiscard]] bool init(T1Renderer& renderer, uint32_t atlas_w, uint32_t atlas_h, std::string& out_error);
    void shutdown();

    [[nodiscard]] bool is_initialized() const noexcept { return initialized_; }
    [[nodiscard]] uint32_t atlas_width() const noexcept { return atlas_w_; }
    [[nodiscard]] uint32_t atlas_height() const noexcept { return atlas_h_; }

    // Determines automatically whether candidates can execute on Fast-Path or require Full-Path.
    [[nodiscard]] static SweepResolvedPath classify_candidates(
        const std::vector<SweepCandidateSpec>& candidates) noexcept;

    // Execute a 1..64 candidate sweep (T1/T2 up to 64; T3 up to 16).
    [[nodiscard]] bool execute_sweep(
        const T1FrameRecorder& base_rec,
        const std::vector<SweepCandidateSpec>& candidates,
        const SweepConfig& cfg,
        SweepResult& out_result,
        bool keep_rgba8_copy = false);

    // Deterministic fast RGB24 PNG writer (zlib level 1 + SUB filter) returning PNG SHA-256.
    [[nodiscard]] static bool write_fast_deterministic_png(
        const std::string& path,
        uint32_t w,
        uint32_t h,
        const uint8_t* rgba8,
        std::string& out_png_sha256);

private:
    bool execute_t3_sweep(
        const T1FrameRecorder& base_rec,
        const std::vector<SweepCandidateSpec>& candidates,
        const SweepConfig& cfg,
        uint32_t cols, uint32_t rows, uint32_t tile_w, uint32_t tile_h,
        SweepResult& out_result,
        bool keep_rgba8_copy);

    void finalize_metrics_and_hashes(
        const T1SweepTileMetricsGpu* gpu_metrics,
        const uint8_t* pure_rgba8,
        const uint8_t* labeled_rgba8,
        const std::vector<SweepCandidateSpec>& candidates,
        uint32_t cols, uint32_t rows, uint32_t tile_w, uint32_t tile_h,
        SweepResult& out_result);

    T1Renderer*           renderer_    = nullptr;
    T1VulkanDevice*       dev_         = nullptr;
    uint32_t              atlas_w_     = 0u;
    uint32_t              atlas_h_     = 0u;
    bool                  initialized_ = false;

    TextureHandle         rt_sweep_pure_;
    TextureHandle         rt_sweep_labeled_;
    TextureHandle         rt_sweep_aux_;

    BufferHandle          buf_candidates_;
    BufferHandle          buf_tile_nan_;
    BufferHandle          buf_metrics_;
    BufferHandle          rb_pure_;
    BufferHandle          rb_labeled_;

    VkDescriptorPool      desc_pool_   = VK_NULL_HANDLE;
    VkDescriptorSetLayout dsl_shade_   = VK_NULL_HANDLE;
    VkDescriptorSetLayout dsl_reduce_  = VK_NULL_HANDLE;
    VkPipelineLayout      pl_shade_    = VK_NULL_HANDLE;
    VkPipelineLayout      pl_reduce_   = VK_NULL_HANDLE;
    VkPipeline            pipe_shade_  = VK_NULL_HANDLE;
    VkPipeline            pipe_reduce_ = VK_NULL_HANDLE;

    std::vector<VkDescriptorSet> ds_shade_;
    VkDescriptorSet              ds_reduce_ = VK_NULL_HANDLE;
};

} // namespace ae::gfx

namespace reify::gfx {
using ::ae::gfx::SweepCandidateSpec;
using ::ae::gfx::SweepConfig;
using ::ae::gfx::SweepPathMode;
using ::ae::gfx::SweepRenderer;
using ::ae::gfx::SweepResolvedPath;
using ::ae::gfx::SweepResult;
using ::ae::gfx::SweepTileResult;
using ::ae::gfx::T1SweepCandidateGpu;
using ::ae::gfx::T1SweepTileMetricsGpu;
} // namespace reify::gfx

#endif // defined(AE_ENABLE_VULKAN) || __has_include(<vulkan/vulkan.h>)
