#pragma once
// ae/gfx/t1_rhi.hpp — Single VkDevice (GRAPHICS|COMPUTE|TRANSFER) + Optional VK_KHR_swapchain
// + 64 MiB Slab + O(1) TLSF GPU Memory Suballocator (AeGpuSuballocator)
// + 32-bit Generational Index Slot Pool (20-bit index + 12-bit generation)
// + Async Staging Transfer Ring (Timeline Semaphore + Deferred GPU Reclamation, 0 runtime sync stalls)
// + Bindless Descriptor Indexing up to 16,384 textures (PARTIALLY_BOUND + UPDATE_AFTER_BIND)
// + Per-Frame Fence & Ring Command Buffers (ZERO vkDeviceWaitIdle in render loop!)
// + On-Demand Offscreen Readback + Vulkan Validation Layer Error/Warning Tracking.

#include "ae/gfx/gpu_suballocator.hpp"
#include "ae/gfx/rhi.hpp"
#include "ae/gfx/t1_types.hpp"

#if defined(AE_ENABLE_VULKAN) || (defined(__has_include) && __has_include(<vulkan/vulkan.h>))

#include <vulkan/vulkan.h>

#include <array>
#include <atomic>
#include <cstdint>
#include <deque>
#include <mutex>
#include <string>
#include <vector>

namespace ae::gfx {

// =========================================================================
// 32-bit Generational Handle Encoding (20-bit index + 12-bit generation)
// =========================================================================
inline constexpr uint32_t kHandleIndexBits = 20u;
inline constexpr uint32_t kHandleGenBits   = 12u;
inline constexpr uint32_t kHandleIndexMask = (1u << kHandleIndexBits) - 1u; // 0x000FFFFFu (up to 1,048,575 slots)
inline constexpr uint32_t kHandleGenMask   = (1u << kHandleGenBits) - 1u;   // 0x00000FFFu (1..4095)

[[nodiscard]] inline constexpr uint32_t handle_index(uint32_t id) noexcept {
    return id & kHandleIndexMask;
}
[[nodiscard]] inline constexpr uint32_t handle_generation(uint32_t id) noexcept {
    return (id >> kHandleIndexBits) & kHandleGenMask;
}
[[nodiscard]] inline constexpr uint32_t make_handle_id(uint32_t index, uint32_t generation) noexcept {
    return ((generation & kHandleGenMask) << kHandleIndexBits) | (index & kHandleIndexMask);
}

struct T1DeviceConfig {
    bool        enable_validation       = false;
    bool        enable_swapchain        = false;
    bool        enable_headless_surface = false; // Uses VK_EXT_headless_surface when available for CI swapchain verification
    bool        enable_mesh_shader      = false; // Enables VK_EXT_mesh_shader for T2/T3
    bool        enable_ray_query        = false; // Enables VK_KHR_acceleration_structure + VK_KHR_ray_query for T3
    uint32_t    frames_in_flight        = 2u;    // Ring size (2 or 3)
    uint64_t    gpu_slab_size_bytes     = AeGpuSuballocator::kDefaultSlabSize; // 64 MiB default slab
    uint64_t    async_upload_ring_bytes = 16ull * 1024ull * 1024ull;           // 16 MiB persistent staging ring
    const char* app_name                = "reify_t1_renderer";
    std::vector<const char*> extra_instance_extensions;
};

struct T1RhiMemoryStats {
    // 64 MiB Slab + TLSF suballocator telemetry
    AeGpuSuballocatorStats suballoc{};

    // 32-bit Generational slot pool telemetry
    uint32_t buffer_slot_capacity  = 0u;
    uint32_t buffer_slot_active    = 0u;
    uint32_t buffer_slot_free      = 0u;
    uint32_t texture_slot_capacity = 0u;
    uint32_t texture_slot_active   = 0u;
    uint32_t texture_slot_free     = 0u;
    uint64_t stale_handle_rejects  = 0u;

    // Async staging upload ring & sync stall telemetry
    uint64_t async_ring_capacity_bytes = 0u;
    uint64_t async_ring_used_bytes     = 0u;
    uint64_t async_uploads_enqueued    = 0u;
    uint64_t async_upload_bytes        = 0u;
    uint64_t async_batches_submitted   = 0u;
    uint64_t async_overflow_chunks     = 0u;
    uint64_t deferred_destroys_pending = 0u;
    uint64_t deferred_destroys_reclaimed = 0u;
    uint64_t sync_fence_stall_count    = 0u; // Must stay 0 during runtime streaming!

    // Bindless descriptor indexing limits
    uint32_t max_bindless_textures     = 64u;
    bool     bindless_update_after_bind = false;
};

struct T1BufferRes {
    VkBuffer       buf                  = VK_NULL_HANDLE;
    VkDeviceMemory mem                  = VK_NULL_HANDLE;
    VkDeviceSize   mem_offset           = 0u;
    VkDeviceSize   size                 = 0u;
    uint64_t       device_address       = 0u;
    void*          mapped               = nullptr;
    MemoryHint     mem_hint             = MemoryHint::DeviceLocal;
    uint8_t        vram_bucket          = 0u; // 0=geom, 1=targets, 2=shadow/hiz, 3=staging, 4=misc/rt
    AeGpuSuballoc  suballoc{};
    uint64_t       created_timeline     = 0u;
    uint64_t       last_upload_timeline = 0u;
    bool           in_pending_slot      = false;
    std::string    name;
};

struct T1TextureRes {
    VkImage                  img                  = VK_NULL_HANDLE;
    VkDeviceMemory           mem                  = VK_NULL_HANDLE;
    VkDeviceSize             mem_offset           = 0u;
    VkImageView              view                 = VK_NULL_HANDLE;
    std::vector<VkImageView> layer_views;
    std::vector<VkImageView> mip_views;
    VkFormat                 vk_fmt               = VK_FORMAT_UNDEFINED;
    VkImageAspectFlags       aspect               = VK_IMAGE_ASPECT_COLOR_BIT;
    uint32_t                 w                    = 0u;
    uint32_t                 h                    = 0u;
    uint32_t                 d                    = 1u;
    uint32_t                 layers               = 1u;
    uint32_t                 mips                 = 1u;
    VkDeviceSize             alloc_bytes          = 0u;
    uint8_t                  vram_bucket          = 1u;
    AeGpuSuballoc            suballoc{};
    uint64_t                 created_timeline     = 0u;
    uint64_t                 last_upload_timeline = 0u;
    bool                     in_pending_slot      = false;
    std::string              name;
};

struct T1AccelStruct {
    VkAccelerationStructureKHR handle  = VK_NULL_HANDLE;
    BufferHandle               buffer{};
    uint64_t                   address = 0u;
    bool                       built   = false;
};

struct T1FrameSyncSlot {
    VkCommandPool   cmd_pool          = VK_NULL_HANDLE;
    VkCommandBuffer cmd               = VK_NULL_HANDLE;
    VkFence         in_flight         = VK_NULL_HANDLE;
    VkSemaphore     image_available   = VK_NULL_HANDLE;
    VkSemaphore     render_finished   = VK_NULL_HANDLE;
    VkQueryPool     timestamp_pool    = VK_NULL_HANDLE;
    bool            submitted_once    = false;

    // Async upload ring state attached to this frame's command buffer until submit_frame_slot()
    bool                  has_attached_uploads = false;
    uint64_t              attached_ring_end    = 0u;
    std::vector<uint32_t> attached_buf_slots;
    std::vector<uint32_t> attached_tex_slots;
    struct OverflowRef {
        VkBuffer      buf  = VK_NULL_HANDLE;
        AeGpuSuballoc suballoc{};
        uint64_t      size = 0u;
        uint64_t      used = 0u;
    };
    std::vector<OverflowRef> attached_overflows;
};

struct T1SwapchainState {
    VkSurfaceKHR             surface          = VK_NULL_HANDLE;
    bool                     owns_surface     = false;
    VkSwapchainKHR           swapchain        = VK_NULL_HANDLE;
    VkFormat                 format           = VK_FORMAT_B8G8R8A8_UNORM;
    VkExtent2D               extent           = {0u, 0u};
    std::vector<VkImage>     images;
    std::vector<VkImageView> image_views;
    bool                     active           = false;
};

class T1VulkanDevice {
public:
    static constexpr uint32_t kMaxTimestampQueries = 32u;

    T1VulkanDevice() = default;
    ~T1VulkanDevice();

    T1VulkanDevice(const T1VulkanDevice&) = delete;
    T1VulkanDevice& operator=(const T1VulkanDevice&) = delete;

    [[nodiscard]] bool init(const T1DeviceConfig& cfg, std::string& out_error);
    void shutdown();

    // Attach external VkSurfaceKHR (e.g. from platform window) or create headless surface (if enabled)
    [[nodiscard]] bool init_swapchain(VkSurfaceKHR external_surface, uint32_t width, uint32_t height,
                                      std::string& out_error);
    [[nodiscard]] bool init_headless_swapchain(uint32_t width, uint32_t height, std::string& out_error);
    void destroy_swapchain();

    [[nodiscard]] const DeviceCapabilities& caps() const noexcept { return caps_; }
    [[nodiscard]] VkPhysicalDeviceType device_type() const noexcept { return props_.deviceType; }
    [[nodiscard]] const char* device_name() const noexcept { return props_.deviceName; }
    [[nodiscard]] static const char* device_type_to_string(VkPhysicalDeviceType t) noexcept;
    [[nodiscard]] static bool is_software_vulkan_device(VkPhysicalDeviceType t, const char* dev_name) noexcept;
    [[nodiscard]] const char* device_type_name() const noexcept { return device_type_to_string(props_.deviceType); }
    [[nodiscard]] bool is_software_rasterizer() const noexcept {
        return is_software_vulkan_device(props_.deviceType, props_.deviceName);
    }
    [[nodiscard]] bool is_hardware_gpu() const noexcept { return initialized_ && !is_software_rasterizer(); }
    [[nodiscard]] VramBreakdown vram_breakdown() const noexcept;
    [[nodiscard]] T1RhiMemoryStats memory_stats() const noexcept;
    [[nodiscard]] uint32_t frames_in_flight() const noexcept { return static_cast<uint32_t>(slots_.size()); }
    [[nodiscard]] uint32_t max_bindless_textures() const noexcept { return max_bindless_textures_; }
    [[nodiscard]] bool bindless_update_after_bind_enabled() const noexcept { return bindless_uab_ok_; }
    [[nodiscard]] bool bindless_update_unused_while_pending_enabled() const noexcept { return bindless_update_unused_ok_; }

    // Validation diagnostics
    [[nodiscard]] bool validation_enabled() const noexcept { return validation_active_; }
    [[nodiscard]] uint32_t validation_error_count() const noexcept { return val_errors_.load(); }
    [[nodiscard]] uint32_t validation_warning_count() const noexcept { return val_warnings_.load(); }
    [[nodiscard]] std::vector<std::string> validation_messages() const {
        std::lock_guard<std::mutex> lk(val_messages_mutex_);
        return val_messages_;
    }
    [[nodiscard]] const std::string& last_error() const noexcept { return last_error_; }
    void clear_last_error() noexcept { last_error_.clear(); }

    // Generational Resource Management (20-bit index + 12-bit generation)
    BufferHandle  create_buffer(const BufferDesc& d, uint8_t vram_bucket = 0);
    BufferHandle  create_buffer_ext(const BufferDesc& d, VkBufferUsageFlags extra_vk_usage,
                                    bool need_device_address, uint8_t vram_bucket = 0);
    TextureHandle create_texture(const TextureDesc& d, uint32_t array_layers = 1u, uint8_t vram_bucket = 1);
    TextureHandle create_texture_3d(const char* name, Format fmt, uint32_t w, uint32_t h, uint32_t d,
                                    TextureUsage usage, uint8_t vram_bucket = 1);
    void          destroy_buffer(BufferHandle h);
    void          destroy_texture(TextureHandle h);
    void          destroy_accel_struct(T1AccelStruct& as);

    [[nodiscard]] bool                is_valid_buffer(BufferHandle h) const noexcept;
    [[nodiscard]] bool                is_valid_texture(TextureHandle h) const noexcept;
    [[nodiscard]] T1BufferRes*        try_get_buffer(BufferHandle h) noexcept;
    [[nodiscard]] const T1BufferRes*  try_get_buffer(BufferHandle h) const noexcept;
    [[nodiscard]] T1TextureRes*       try_get_texture(TextureHandle h) noexcept;
    [[nodiscard]] const T1TextureRes* try_get_texture(TextureHandle h) const noexcept;

    [[nodiscard]] T1BufferRes&        get_buffer(BufferHandle h);
    [[nodiscard]] const T1BufferRes&  get_buffer(BufferHandle h) const;
    [[nodiscard]] T1TextureRes&       get_texture(TextureHandle h);
    [[nodiscard]] const T1TextureRes& get_texture(TextureHandle h) const;

    // Async staging ring transfers (ZERO runtime sync fence stalls!)
    [[nodiscard]] bool upload_buffer_async(BufferHandle dst_h, const void* data, uint64_t bytes, uint64_t dst_offset = 0);
    [[nodiscard]] bool upload_texture_bytes_async(TextureHandle dst_h, const uint8_t* data, uint64_t bytes,
                                                  uint32_t width, uint32_t height);
    [[nodiscard]] bool upload_texture_rgba8_async(TextureHandle dst_h, const uint8_t* rgba8, uint32_t width, uint32_t height);
    void               flush_async_uploads();        // Non-blocking submit of queued staging copies
    void               reclaim_completed_uploads();  // Non-blocking poll of timeline semaphore -> free completed ring/deferred items
    void               wait_async_uploads();         // Explicit wait (for test teardown / readback sync)
    void               reset_sync_stall_counter() noexcept { sync_fence_stall_count_ = 0u; }
    [[nodiscard]] uint64_t completed_timeline() const noexcept { return query_completed_timeline(); }
    [[nodiscard]] uint64_t submitted_timeline() const noexcept { return submitted_timeline_; }
    void               wait_idle() const noexcept { if (dev_ != VK_NULL_HANDLE) vkDeviceWaitIdle(dev_); }

    // Legacy synchronous upload helpers (kept for setup-time compatibility; records sync_fence_stall_count)
    bool upload_buffer_sync(BufferHandle dst_h, const void* data, uint64_t bytes, uint64_t dst_offset = 0);
    bool upload_texture_bytes_sync(TextureHandle dst_h, const uint8_t* data, uint64_t bytes,
                                   uint32_t width, uint32_t height);
    bool upload_texture_rgba8_sync(TextureHandle dst_h, const uint8_t* rgba8, uint32_t width, uint32_t height);

    VkShaderModule load_spv_file(const std::string& path);

    // Per-frame ring synchronization (NEVER calls vkDeviceWaitIdle!)
    T1FrameSyncSlot& acquire_frame_slot(uint64_t frame_index);
    void             record_pending_uploads_to_slot(T1FrameSyncSlot& slot);
    void             submit_frame_slot(T1FrameSyncSlot& slot, bool wait_swapchain_sem, bool signal_swapchain_sem);
    void             wait_frame_slot(T1FrameSyncSlot& slot);
    [[nodiscard]] bool read_slot_timestamps_ms(const T1FrameSyncSlot& slot, uint32_t count,
                                               std::vector<double>& out_ms) const;

    // Swapchain frame helpers
    [[nodiscard]] bool swapchain_active() const noexcept { return swapchain_.active; }
    [[nodiscard]] const T1SwapchainState& swapchain() const noexcept { return swapchain_; }
    [[nodiscard]] bool acquire_swapchain_image(T1FrameSyncSlot& slot, uint32_t& out_image_index);
    [[nodiscard]] bool present_swapchain_image(T1FrameSyncSlot& slot, uint32_t image_index);

    // One-shot transfer helper (setup-time ONLY, never in frame loop)
    VkCommandBuffer begin_setup_cmd();
    void            end_setup_cmd(VkCommandBuffer cmd);

    static void cmd_transition_image(
        VkCommandBuffer cmd, VkImage img,
        VkImageLayout old_l, VkImageLayout new_l,
        VkPipelineStageFlags src_stage, VkPipelineStageFlags dst_stage,
        VkAccessFlags src_access, VkAccessFlags dst_access,
        VkImageAspectFlags aspect = VK_IMAGE_ASPECT_COLOR_BIT,
        uint32_t base_mip = 0, uint32_t mip_count = 1,
        uint32_t base_layer = 0, uint32_t layer_count = 1);

    static void cmd_buffer_barrier(
        VkCommandBuffer cmd, VkBuffer buf,
        VkPipelineStageFlags src_stage, VkPipelineStageFlags dst_stage,
        VkAccessFlags src_access, VkAccessFlags dst_access,
        VkDeviceSize offset = 0, VkDeviceSize size = VK_WHOLE_SIZE);

    static void cmd_memory_barrier(
        VkCommandBuffer cmd,
        VkPipelineStageFlags src_stage, VkPipelineStageFlags dst_stage,
        VkAccessFlags src_access, VkAccessFlags dst_access);

    VkInstance       instance()             const noexcept { return instance_; }
    VkPhysicalDevice phys()                 const noexcept { return phys_; }
    VkDevice         device()               const noexcept { return dev_; }
    VkQueue          queue()                const noexcept { return queue_; }
    uint32_t         queue_family()         const noexcept { return qfamily_; }
    VkPipelineCache  pipe_cache()           const noexcept { return pipe_cache_; }
    VkSampler        nearest_sampler()      const noexcept { return nearest_sampler_; }
    VkSampler        linear_sampler()       const noexcept { return linear_sampler_; }
    VkSampler        clamp_linear_sampler() const noexcept { return clamp_linear_sampler_; }
    VkSampler        shadow_sampler()       const noexcept { return shadow_sampler_; }

    // T2 / T3 optional hardware extensions
    [[nodiscard]] bool     mesh_shader_enabled()                 const noexcept { return mesh_shader_ok_; }
    [[nodiscard]] bool     ray_query_enabled()                   const noexcept { return ray_query_ok_; }
    [[nodiscard]] bool     draw_indirect_count_enabled()         const noexcept { return draw_indirect_count_ok_; }
    [[nodiscard]] bool     fragment_stores_and_atomics_enabled() const noexcept { return frag_stores_atomics_ok_; }
    [[nodiscard]] uint32_t min_as_scratch_align()                const noexcept { return min_as_scratch_align_; }

    PFN_vkCmdDrawIndexedIndirectCount              pfn_cmd_draw_indexed_indirect_count() const noexcept { return pfn_cmd_draw_indexed_indirect_count_; }
    PFN_vkCmdDrawMeshTasksIndirectEXT              pfn_cmd_draw_mesh_tasks_indirect() const noexcept { return pfn_cmd_draw_mesh_tasks_indirect_; }
    PFN_vkGetBufferDeviceAddress                   pfn_get_bda()                      const noexcept { return pfn_get_bda_; }
    PFN_vkCreateAccelerationStructureKHR           pfn_create_as()                    const noexcept { return pfn_create_as_; }
    PFN_vkDestroyAccelerationStructureKHR          pfn_destroy_as()                   const noexcept { return pfn_destroy_as_; }
    PFN_vkGetAccelerationStructureBuildSizesKHR    pfn_get_as_build_sizes()           const noexcept { return pfn_get_as_build_sizes_; }
    PFN_vkCmdBuildAccelerationStructuresKHR        pfn_cmd_build_as()                 const noexcept { return pfn_cmd_build_as_; }
    PFN_vkGetAccelerationStructureDeviceAddressKHR pfn_get_as_address()               const noexcept { return pfn_get_as_address_; }

private:
    struct BufferSlot {
        T1BufferRes res{};
        uint32_t    generation = 1u;
        bool        alive      = false;
    };

    struct TextureSlot {
        T1TextureRes res{};
        uint32_t     generation = 1u;
        bool         alive      = false;
    };

    struct PendingUpload {
        bool         is_texture   = false;
        bool         cancelled    = false;
        VkBuffer     src_buf      = VK_NULL_HANDLE;
        VkDeviceSize src_offset   = 0u;
        VkDeviceSize size         = 0u;
        VkBuffer     dst_buf      = VK_NULL_HANDLE;
        VkDeviceSize dst_offset   = 0u;
        VkImage      dst_img      = VK_NULL_HANDLE;
        uint32_t     tex_w        = 0u;
        uint32_t     tex_h        = 0u;
        uint32_t     slot_idx     = 0u;
    };

    struct RingBatch {
        uint64_t timeline_value = 0u;
        uint64_t ring_end_pos   = 0u;
    };

    struct InFlightOverflow {
        VkBuffer      buf            = VK_NULL_HANDLE;
        AeGpuSuballoc suballoc{};
        uint64_t      timeline_value = 0u;
    };

    struct AsyncTransferCmd {
        VkCommandBuffer cmd            = VK_NULL_HANDLE;
        uint64_t        timeline_value = 0u;
    };

    struct DeferredDestroyBuffer {
        VkBuffer      buf             = VK_NULL_HANDLE;
        AeGpuSuballoc suballoc{};
        uint64_t      retire_timeline = 0u;
    };

    struct DeferredDestroyTexture {
        VkImage                  img = VK_NULL_HANDLE;
        VkImageView              view = VK_NULL_HANDLE;
        std::vector<VkImageView> layer_views;
        std::vector<VkImageView> mip_views;
        AeGpuSuballoc            suballoc{};
        uint64_t                 retire_timeline = 0u;
    };

    uint32_t find_mem_type(uint32_t type_bits, VkMemoryPropertyFlags req) const noexcept;
    uint64_t query_completed_timeline() const noexcept;
    bool     ensure_async_upload_ring();
    bool     alloc_staging_slice(uint64_t bytes, uint64_t align,
                                 VkBuffer& out_buf, VkDeviceSize& out_off, void*& out_mapped);
    void     record_pending_uploads_into_cmd(VkCommandBuffer cmd,
                                             std::vector<uint32_t>& out_buf_slots,
                                             std::vector<uint32_t>& out_tex_slots);
    void     destroy_buffer_now(VkBuffer buf, AeGpuSuballoc& suballoc);
    void     destroy_texture_now(VkImage img, VkImageView view,
                                 std::vector<VkImageView>& layer_views,
                                 std::vector<VkImageView>& mip_views,
                                 AeGpuSuballoc& suballoc);

    static VKAPI_ATTR VkBool32 VKAPI_CALL debug_callback(
        VkDebugUtilsMessageSeverityFlagBitsEXT severity,
        VkDebugUtilsMessageTypeFlagsEXT type,
        const VkDebugUtilsMessengerCallbackDataEXT* cb_data,
        void* user_data);

    VkInstance               instance_             = VK_NULL_HANDLE;
    VkDebugUtilsMessengerEXT debug_messenger_      = VK_NULL_HANDLE;
    VkPhysicalDevice         phys_                 = VK_NULL_HANDLE;
    VkDevice                 dev_                  = VK_NULL_HANDLE;
    VkQueue                  queue_                = VK_NULL_HANDLE;
    uint32_t                 qfamily_              = 0u;
    VkCommandPool            setup_pool_           = VK_NULL_HANDLE;
    VkCommandPool            transfer_pool_        = VK_NULL_HANDLE;
    VkSemaphore              timeline_sem_         = VK_NULL_HANDLE;
    VkPipelineCache          pipe_cache_           = VK_NULL_HANDLE;
    std::string              pipe_cache_path_;
    size_t                   pipe_cache_loaded_bytes_ = 0u;
    VkSampler                nearest_sampler_      = VK_NULL_HANDLE;
    VkSampler                linear_sampler_       = VK_NULL_HANDLE;
    VkSampler                clamp_linear_sampler_ = VK_NULL_HANDLE;
    VkSampler                shadow_sampler_       = VK_NULL_HANDLE;

    VkPhysicalDeviceProperties       props_{};
    VkPhysicalDeviceMemoryProperties mem_props_{};
    DeviceCapabilities               caps_{};

    AeGpuSuballocator        suballocator_{};

    std::vector<T1FrameSyncSlot> slots_;
    T1SwapchainState             swapchain_{};

    // 32-bit Generational Slot Pools (slot 0 = null sentinel)
    std::vector<BufferSlot>      buffers_{{}};
    std::vector<uint32_t>        buffer_free_list_;
    uint32_t                     buffer_active_count_  = 0u;

    std::vector<TextureSlot>     textures_{{}};
    std::vector<uint32_t>        texture_free_list_;
    uint32_t                     texture_active_count_ = 0u;
    mutable std::atomic<uint64_t> stale_handle_rejects_{0u};

    // Async Upload Ring state
    uint64_t                                 ring_config_bytes_     = 16ull * 1024ull * 1024ull;
    VkBuffer                                 ring_buf_              = VK_NULL_HANDLE;
    AeGpuSuballoc                            ring_suballoc_{};
    uint64_t                                 ring_size_             = 0u;
    uint64_t                                 ring_write_pos_        = 0u;
    uint64_t                                 ring_flushed_pos_      = 0u;
    uint64_t                                 ring_read_pos_         = 0u;
    std::vector<PendingUpload>               pending_uploads_;
    std::vector<T1FrameSyncSlot::OverflowRef> pending_overflows_;
    std::deque<RingBatch>                    in_flight_batches_;
    std::vector<InFlightOverflow>            in_flight_overflows_;
    std::vector<AsyncTransferCmd>            transfer_cmds_;
    std::vector<DeferredDestroyBuffer>       deferred_buffers_;
    std::vector<DeferredDestroyTexture>      deferred_textures_;

    uint64_t                                 submitted_timeline_        = 0u;
    uint64_t                                 last_frame_timeline_       = 0u;
    uint64_t                                 async_uploads_enqueued_    = 0u;
    uint64_t                                 async_upload_bytes_        = 0u;
    uint64_t                                 async_batches_submitted_   = 0u;
    uint64_t                                 async_overflow_chunks_     = 0u;
    uint64_t                                 deferred_reclaimed_count_  = 0u;
    uint64_t                                 sync_fence_stall_count_    = 0u;

    bool                     initialized_               = false;
    bool                     validation_active_         = false;
    bool                     swapchain_ext_ok_          = false;
    bool                     headless_ext_ok_           = false;
    bool                     mesh_shader_ok_            = false;
    bool                     ray_query_ok_              = false;
    bool                     draw_indirect_count_ok_    = false;
    bool                     frag_stores_atomics_ok_    = false;
    bool                     timeline_sem_ok_           = false;
    bool                     bindless_uab_ok_           = false;
    bool                     bindless_update_unused_ok_ = false;
    uint32_t                 max_bindless_textures_     = 64u;
    uint32_t                 min_as_scratch_align_      = 256u;

    PFN_vkCmdDrawIndexedIndirectCount              pfn_cmd_draw_indexed_indirect_count_ = nullptr;
    PFN_vkCmdDrawMeshTasksIndirectEXT              pfn_cmd_draw_mesh_tasks_indirect_ = nullptr;
    PFN_vkGetBufferDeviceAddress                   pfn_get_bda_                      = nullptr;
    PFN_vkCreateAccelerationStructureKHR           pfn_create_as_                    = nullptr;
    PFN_vkDestroyAccelerationStructureKHR          pfn_destroy_as_                   = nullptr;
    PFN_vkGetAccelerationStructureBuildSizesKHR    pfn_get_as_build_sizes_           = nullptr;
    PFN_vkCmdBuildAccelerationStructuresKHR        pfn_cmd_build_as_                 = nullptr;
    PFN_vkGetAccelerationStructureDeviceAddressKHR pfn_get_as_address_               = nullptr;
    std::atomic<uint32_t>    val_errors_{0u};
    std::atomic<uint32_t>    val_warnings_{0u};
    mutable std::mutex       val_messages_mutex_;
    std::vector<std::string> val_messages_;
    mutable std::string      last_error_;
};

} // namespace ae::gfx

#endif // defined(AE_ENABLE_VULKAN) || __has_include(<vulkan/vulkan.h>)
