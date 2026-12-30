#pragma once
// ae::shade — Deterministic In-Process GPU Shader Hot-Reload Engine
// - Full transitive #include dependency tree resolution with normalized sorted paths + SHA-256 byte hashes
// - Compiler version + fixed optimization profile + sorted macros embedded in cache key
// - Static SPIR-V analyzer + VkPipelineCache live PSO swapper
// - Frame-fenced deferred PSO retirement queue (never destroys an in-flight VkPipeline immediately)
// - Public header is decoupled from <shaderc/shaderc.hpp> via PIMPL so external SDK consumers can
//   include this header without shaderc installed.

#if defined(__has_include) && __has_include(<vulkan/vulkan.h>)
#  define AE_SHADE_HAS_VULKAN 1
#  include "ae/gfx/rhi_vulkan.hpp"
#else
#  define AE_SHADE_HAS_VULKAN 0
#endif

#if !defined(SHADERC_SHADERC_H_)
typedef enum {
    shaderc_vertex_shader          = 0,
    shaderc_fragment_shader        = 1,
    shaderc_compute_shader         = 2,
    shaderc_geometry_shader        = 3,
    shaderc_tess_control_shader    = 4,
    shaderc_tess_evaluation_shader = 5,
    shaderc_glsl_vertex_shader          = shaderc_vertex_shader,
    shaderc_glsl_fragment_shader        = shaderc_fragment_shader,
    shaderc_glsl_compute_shader         = shaderc_compute_shader,
    shaderc_glsl_geometry_shader        = shaderc_geometry_shader,
    shaderc_glsl_tess_control_shader    = shaderc_tess_control_shader,
    shaderc_glsl_tess_evaluation_shader = shaderc_tess_evaluation_shader
} shaderc_shader_kind;

enum {
    shaderc_env_version_vulkan_1_0 = (1u << 22),
    shaderc_env_version_vulkan_1_1 = ((1u << 22) | (1u << 12)),
    shaderc_env_version_vulkan_1_2 = ((1u << 22) | (2u << 12)),
    shaderc_env_version_vulkan_1_3 = ((1u << 22) | (3u << 12))
};

enum {
    shaderc_spirv_version_1_0 = 0x010000u,
    shaderc_spirv_version_1_1 = 0x010100u,
    shaderc_spirv_version_1_2 = 0x010200u,
    shaderc_spirv_version_1_3 = 0x010300u,
    shaderc_spirv_version_1_4 = 0x010400u,
    shaderc_spirv_version_1_5 = 0x010500u,
    shaderc_spirv_version_1_6 = 0x010600u
};
#endif

#include <cstdint>
#include <deque>
#include <map>
#include <memory>
#include <string>
#include <unordered_map>
#include <vector>

namespace ae::shade {

enum class ShaderStage : uint32_t {
    Vertex         = 0u,
    Fragment       = 1u,
    Compute        = 2u,
    Geometry       = 3u,
    TessControl    = 4u,
    TessEvaluation = 5u,
};

inline constexpr uint32_t kVulkanEnvVersion1_3 = ((1u << 22) | (3u << 12));
inline constexpr uint32_t kSpirvVersion1_6     = 0x010600u;

enum class ShaderOptProfile : uint8_t {
    Performance = 0, // Fixed production & verification default (guarantees preview == live bit-identity)
    Zero        = 1, // Explicit fast-iteration profile (distinct cache key; never mixed silently)
};

inline const char* opt_profile_name(ShaderOptProfile p) noexcept {
    return (p == ShaderOptProfile::Performance) ? "performance" : "zero";
}

struct ShaderCompileConfig {
    ShaderOptProfile opt_profile = ShaderOptProfile::Performance;
    uint32_t vulkan_env_version  = kVulkanEnvVersion1_3;
    uint32_t spirv_version       = kSpirvVersion1_6;
    std::map<std::string, std::string> macros; // Lexicographically sorted macro defs
};

struct TransitiveIncludeEntry {
    std::string canonical_path;
    std::string content_sha256;
    size_t      byte_size = 0;
};

struct SpirvStaticMetrics {
    bool        valid = false;
    uint32_t    version_major = 0;
    uint32_t    version_minor = 0;
    uint32_t    id_bound = 0;
    uint32_t    total_instructions = 0;
    uint32_t    alu_ops = 0;
    uint32_t    tex_sample_ops = 0;
    uint32_t    branch_ops = 0;
    uint32_t    memory_ops = 0;
    uint32_t    register_pressure_tier = 0; // 0=low, 1=med, 2=high
    double      analyze_ms = 0.0;
    std::string error;
};

SpirvStaticMetrics analyze_spirv(const uint32_t* words, size_t word_count);

struct CompileResult {
    bool                                ok = false;
    bool                                cache_hit = false;
    std::string                         source_sha256;       // Full content-addressed cache key SHA-256
    std::string                         compiler_fingerprint;
    std::vector<TransitiveIncludeEntry> transitive_includes; // Normalized, sorted transitive #include deps
    std::vector<uint32_t>               spirv;
    SpirvStaticMetrics                  metrics{};
    double                              compile_ms = 0.0;
    double                              analyze_ms = 0.0;
    std::string                         error_message;
};

struct HotSwapResult {
    bool                                ok = false;
    bool                                cache_hit = false;
    std::string                         source_sha256;
    std::string                         compiler_fingerprint;
    std::vector<TransitiveIncludeEntry> transitive_includes;
    double                              compile_ms = 0.0;
    double                              analyze_ms = 0.0;
    double                              pso_create_ms = 0.0;
    double                              total_swap_ms = 0.0;
    uint64_t                            retired_safe_frame = 0;
    size_t                              pending_retired_psos = 0;
    SpirvStaticMetrics                  metrics{};
    std::string                         error_message;
};

#if AE_SHADE_HAS_VULKAN
// Frame-fenced deferred retirement queue for VkPipeline objects replaced during live hot-reload.
class DeferredPipelineQueue {
public:
    struct Entry {
        VkPipeline pipeline = VK_NULL_HANDLE;
        uint64_t   retire_after_frame = 0;
        VkFence    fence = VK_NULL_HANDLE;
    };

    void retire(VkPipeline pipe, uint64_t current_frame, uint32_t frames_in_flight = 2,
                VkFence fence = VK_NULL_HANDLE) {
        if (pipe == VK_NULL_HANDLE) return;
        uint32_t delay = (frames_in_flight == 0) ? 1u : frames_in_flight;
        queue_.push_back({pipe, current_frame + delay, fence});
        ++total_retired_;
    }

    // Destroy pipelines whose in-flight frame horizon has completed (or whose fence is signaled).
    uint32_t collect(VkDevice dev, uint64_t completed_frame) {
        if (dev == VK_NULL_HANDLE) return 0;
        uint32_t destroyed = 0;
        std::deque<Entry> keep;
        for (const auto& e : queue_) {
            bool fence_done = (e.fence != VK_NULL_HANDLE) &&
                              (vkGetFenceStatus(dev, e.fence) == VK_SUCCESS);
            bool frame_done = (completed_frame >= e.retire_after_frame);
            if (fence_done || frame_done) {
                vkDestroyPipeline(dev, e.pipeline, nullptr);
                ++destroyed;
                ++total_destroyed_;
            } else {
                keep.push_back(e);
            }
        }
        queue_.swap(keep);
        return destroyed;
    }

    // Caller must guarantee GPU is idle (e.g. vkDeviceWaitIdle) before calling flush_all().
    uint32_t flush_all(VkDevice dev) {
        if (dev == VK_NULL_HANDLE) return 0;
        uint32_t destroyed = 0;
        while (!queue_.empty()) {
            vkDestroyPipeline(dev, queue_.front().pipeline, nullptr);
            queue_.pop_front();
            ++destroyed;
            ++total_destroyed_;
        }
        return destroyed;
    }

    size_t   pending_count()   const noexcept { return queue_.size(); }
    uint64_t total_retired()   const noexcept { return total_retired_; }
    uint64_t total_destroyed() const noexcept { return total_destroyed_; }

private:
    std::deque<Entry> queue_;
    uint64_t          total_retired_ = 0;
    uint64_t          total_destroyed_ = 0;
};
#endif // AE_SHADE_HAS_VULKAN

class ShaderHotReloader {
public:
    explicit ShaderHotReloader(std::string include_dir, ShaderCompileConfig cfg = {});
    ~ShaderHotReloader();

    ShaderHotReloader(const ShaderHotReloader&) = delete;
    ShaderHotReloader& operator=(const ShaderHotReloader&) = delete;
    ShaderHotReloader(ShaderHotReloader&&) noexcept;
    ShaderHotReloader& operator=(ShaderHotReloader&&) noexcept;

    // Fixed compile config (changing opt profile / macros changes compiler_fingerprint & cache key)
    const ShaderCompileConfig& config() const noexcept { return config_; }
    void set_config(ShaderCompileConfig cfg) { config_ = std::move(cfg); }

    // Preload or live-update an in-memory include file (canonicalized path key).
    void preload_include(const std::string& filename, const std::string& content);
    void clear_include_override(const std::string& filename);

    // Compile GLSL source in-process to Vulkan SPIR-V with full transitive #include content SHA-256 caching.
    CompileResult compile_glsl(const std::string& virtual_name,
                               const std::string& glsl_source,
                               uint32_t kind,
                               bool bypass_cache = false);

    CompileResult compile_glsl(const std::string& virtual_name,
                               const std::string& glsl_source,
                               ShaderStage stage,
                               bool bypass_cache = false) {
        return compile_glsl(virtual_name, glsl_source, static_cast<uint32_t>(stage), bypass_cache);
    }

#if AE_SHADE_HAS_VULKAN
    // Compile + verify + build VkPipeline using VkPipelineCache + atomic swap into *active_pipe.
    // Old pipeline is queued into DeferredPipelineQueue (NEVER destroyed immediately!).
    // On failure, *active_pipe remains untouched (zero-downtime rollback!).
    HotSwapResult hot_swap_compute_pipeline(
        ae::gfx::VulkanBackend& vk,
        VkPipelineLayout layout,
        const std::string& virtual_name,
        const std::string& glsl_source,
        VkPipeline* active_pipe,
        bool bypass_cache = false,
        uint64_t current_frame = 0,
        uint32_t frames_in_flight = 2,
        VkFence frame_fence = VK_NULL_HANDLE);

    uint32_t collect_retired_pipelines(VkDevice dev, uint64_t completed_frame) {
        return retirement_queue_.collect(dev, completed_frame);
    }
    uint32_t flush_retired_pipelines(VkDevice dev) {
        return retirement_queue_.flush_all(dev);
    }
    const DeferredPipelineQueue& retirement_queue() const noexcept { return retirement_queue_; }
#endif // AE_SHADE_HAS_VULKAN

    size_t cache_size() const noexcept { return spv_cache_.size(); }
    std::string compiler_fingerprint() const;

private:
    bool resolve_include_bytes(const std::string& requesting_canonical,
                               const std::string& requested_raw,
                               std::string& out_canonical,
                               std::string& out_bytes,
                               std::string& out_err) const;

    bool gather_transitive_includes(const std::string& entry_canonical,
                                    const std::string& entry_source,
                                    std::map<std::string, TransitiveIncludeEntry>& out_sorted,
                                    std::string& out_err) const;

    struct Impl;
    std::string include_dir_;
    ShaderCompileConfig config_;
    std::unique_ptr<Impl> impl_;
    std::unordered_map<std::string, std::string> include_cache_;
    std::unordered_map<std::string, std::vector<uint32_t>> spv_cache_;
#if AE_SHADE_HAS_VULKAN
    DeferredPipelineQueue retirement_queue_;
#endif
};

} // namespace ae::shade
