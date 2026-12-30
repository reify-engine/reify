#pragma once
// ae::gfx::VulkanBackend — Vulkan 1.4 concrete backend for Device<VulkanBackend>.
// Zero virtual calls, exact VRAM accounting, VkQueryPool per-pass timestamps,
// VK_EXT_mesh_shader indirect execution, and readback helpers for deterministic SHA-256 verification.

#include "rhi.hpp"

#if defined(AE_ENABLE_VULKAN) || (defined(__has_include) && __has_include(<vulkan/vulkan.h>))

#include <vulkan/vulkan.h>
#include <vector>
#include <string>

namespace ae::gfx {

struct VkBufferRes {
    VkBuffer        buf = VK_NULL_HANDLE;
    VkDeviceMemory  mem = VK_NULL_HANDLE;
    VkDeviceSize    size = 0;
    void*           mapped = nullptr;
    MemoryHint      mem_hint = MemoryHint::DeviceLocal;
    std::string     name;
    uint8_t         vram_bucket = 0; // 0=geom, 1=targets, 2=hiz, 3=staging, 4=misc
};

struct VkTextureRes {
    VkImage         img = VK_NULL_HANDLE;
    VkDeviceMemory  mem = VK_NULL_HANDLE;
    VkImageView     view = VK_NULL_HANDLE;
    std::vector<VkImageView> mip_views;
    VkFormat        vk_fmt = VK_FORMAT_UNDEFINED;
    VkImageAspectFlags aspect = VK_IMAGE_ASPECT_COLOR_BIT;
    uint32_t        w = 0, h = 0, mips = 1;
    VkDeviceSize    alloc_bytes = 0;
    std::string     name;
    uint8_t         vram_bucket = 1;
};

class VulkanBackend {
public:
    VulkanBackend() = default;
    ~VulkanBackend();

    VulkanBackend(const VulkanBackend&) = delete;
    VulkanBackend& operator=(const VulkanBackend&) = delete;

    void init();
    void shutdown();

    [[nodiscard]] const DeviceCapabilities& caps() const noexcept { return caps_; }
    [[nodiscard]] VramBreakdown vram_breakdown() const noexcept;
    [[nodiscard]] const std::string& last_error() const noexcept { return last_error_; }
    void clear_last_error() noexcept { last_error_.clear(); }
    [[nodiscard]] bool is_initialized() const noexcept { return initialized_; }

    BufferHandle  create_buffer(const BufferDesc& d, uint8_t vram_bucket = 0);
    TextureHandle create_texture(const TextureDesc& d, uint8_t vram_bucket = 1);
    void          destroy_buffer(BufferHandle h);
    void          destroy_texture(TextureHandle h);

    [[nodiscard]] VkBufferRes&        get_buffer(BufferHandle h)       { return buffers_[h.id]; }
    [[nodiscard]] const VkBufferRes&  get_buffer(BufferHandle h) const { return buffers_[h.id]; }
    [[nodiscard]] VkTextureRes&       get_texture(TextureHandle h)       { return textures_[h.id]; }
    [[nodiscard]] const VkTextureRes& get_texture(TextureHandle h) const { return textures_[h.id]; }

    void upload_buffer(BufferHandle h, const void* data, uint64_t bytes);
    // P1-03: Renderer-level light upload entry point enforcing validate_light_budget() BEFORE GPU allocation/upload!
    [[nodiscard]] bool create_and_upload_lights(const void* lights_data, uint32_t light_count,
                                                uint64_t light_stride_bytes,
                                                BufferHandle& out_buf, std::string& out_error);
    void readback_buffer(BufferHandle src_buf, void* dst, uint64_t bytes);
    void readback_texture(TextureHandle src_tex, void* dst, uint64_t bytes, VkImageLayout current_layout);

    VkShaderModule create_shader_module(const uint32_t* words, size_t word_count);
    VkShaderModule load_spv_file(const std::string& path);

    VkCommandBuffer begin_one_shot();
    void            end_one_shot(VkCommandBuffer cmd);
    void            wait_idle();

    static void cmd_transition_image(
        VkCommandBuffer cmd, VkImage img,
        VkImageLayout old_l, VkImageLayout new_l,
        VkPipelineStageFlags src_stage, VkPipelineStageFlags dst_stage,
        VkAccessFlags src_access, VkAccessFlags dst_access,
        VkImageAspectFlags aspect = VK_IMAGE_ASPECT_COLOR_BIT,
        uint32_t base_mip = 0, uint32_t mip_count = 1);

    static void cmd_buffer_barrier(
        VkCommandBuffer cmd, VkBuffer buf,
        VkPipelineStageFlags src_stage, VkPipelineStageFlags dst_stage,
        VkAccessFlags src_access, VkAccessFlags dst_access);

    static VkFormat to_vk_format(Format f);

    // Raw Vulkan handles for low-level pipeline builders
    VkInstance       instance() const noexcept { return instance_; }
    VkPhysicalDevice phys()     const noexcept { return phys_; }
    VkDevice         device()   const noexcept { return dev_; }
    VkQueue          queue()    const noexcept { return queue_; }
    uint32_t         qfamily()  const noexcept { return qfamily_; }
    VkCommandPool    cmd_pool() const noexcept { return cmd_pool_; }
    VkPipelineCache  pipe_cache() const noexcept { return pipe_cache_; }
    VkSampler        nearest_sampler() const noexcept { return nearest_sampler_; }
    VkSampler        linear_sampler()  const noexcept { return linear_sampler_; }

    PFN_vkCmdDrawMeshTasksIndirectEXT pfn_draw_mesh_tasks_indirect() const noexcept {
        return pfn_draw_mesh_tasks_indirect_;
    }

private:
    uint32_t find_mem_type(uint32_t type_bits, VkMemoryPropertyFlags req) const noexcept;

    VkInstance       instance_ = VK_NULL_HANDLE;
    VkPhysicalDevice phys_     = VK_NULL_HANDLE;
    VkDevice         dev_      = VK_NULL_HANDLE;
    VkQueue          queue_    = VK_NULL_HANDLE;
    uint32_t         qfamily_  = 0;
    VkCommandPool    cmd_pool_ = VK_NULL_HANDLE;
    VkPipelineCache  pipe_cache_ = VK_NULL_HANDLE;
    VkSampler        nearest_sampler_ = VK_NULL_HANDLE;
    VkSampler        linear_sampler_  = VK_NULL_HANDLE;

    VkPhysicalDeviceProperties              props_{};
    VkPhysicalDeviceMemoryProperties        mem_props_{};
    VkPhysicalDeviceMeshShaderPropertiesEXT mesh_props_{};

    PFN_vkCmdDrawMeshTasksIndirectEXT pfn_draw_mesh_tasks_indirect_ = nullptr;

    DeviceCapabilities caps_{};
    std::vector<VkBufferRes>  buffers_{{}};  // index 0 = null
    std::vector<VkTextureRes> textures_{{}}; // index 0 = null
    bool initialized_ = false;
    mutable std::string last_error_;
};

using VulkanDevice = Device<VulkanBackend>;
static_assert(kZeroVirtualOverhead<VulkanBackend>, "ae::gfx::Device must have zero virtual-call overhead");

// Deterministic cryptographic SHA-256 helper (OpenSSL EVP/SHA256)
std::string compute_sha256_hex(const void* data, size_t bytes);

} // namespace ae::gfx

#endif // defined(AE_ENABLE_VULKAN) || __has_include(<vulkan/vulkan.h>)
