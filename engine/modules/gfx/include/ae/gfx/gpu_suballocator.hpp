#pragma once
// ae/gfx/gpu_suballocator.hpp — 64 MiB Slab + O(1) TLSF GPU Memory Suballocator
// - Partitions slabs by (memoryTypeIndex, is_optimal_image) so linear buffers and optimal images
//   never alias inside the same VkDeviceMemory (100% immune to bufferImageGranularity hazards).
// - Persistently maps host-visible slabs once at slab creation (zero per-buffer vkMapMemory).
// - Dedicated VkDeviceMemory fallback for oversized (> 64 MiB) single allocations, freed immediately on free().
// - O(1) Two-Level Segregated Fit (TLSF) alloc/free with O(1) physical neighbor coalescing.

#if defined(AE_ENABLE_VULKAN) || (defined(__has_include) && __has_include(<vulkan/vulkan.h>))

#include <vulkan/vulkan.h>

#include <array>
#include <cstdint>
#include <vector>

namespace ae::gfx {

struct AeGpuSuballoc {
    VkDeviceMemory memory    = VK_NULL_HANDLE;
    VkDeviceSize   offset    = 0u;
    VkDeviceSize   size      = 0u;
    void*          mapped    = nullptr;
    uint32_t       pool_idx  = 0xFFFFFFFFu;
    uint32_t       node_idx  = 0xFFFFFFFFu;
    bool           dedicated = false;

    [[nodiscard]] explicit operator bool() const noexcept { return memory != VK_NULL_HANDLE; }
};

struct AeGpuSuballocatorStats {
    uint64_t slab_size_bytes          = 64ull * 1024ull * 1024ull;
    uint64_t buffer_image_granularity = 1u;
    uint64_t vk_allocate_memory_count = 0u;
    uint64_t vk_free_memory_count     = 0u;
    uint32_t active_slab_count        = 0u;
    uint32_t active_dedicated_count   = 0u;
    uint64_t total_slab_bytes         = 0u;
    uint64_t total_dedicated_bytes    = 0u;
    uint64_t suballocated_bytes       = 0u;
    uint64_t free_bytes               = 0u;
    uint64_t largest_free_block_bytes = 0u;
    uint64_t active_suballoc_count    = 0u;
    uint64_t total_suballoc_requests  = 0u;
    uint64_t total_subfree_requests   = 0u;
    uint64_t coalesce_count           = 0u;
    double   fragmentation_ratio      = 0.0; // 0.0 = perfectly coalesced slabs, ->1.0 = heavily fragmented
};

class AeGpuSuballocator {
public:
    static constexpr uint64_t kDefaultSlabSize = 64ull * 1024ull * 1024ull; // 64 MiB
    static constexpr uint32_t kMinBlockShift   = 8u;                        // 256 B min block
    static constexpr uint64_t kMinBlockSize    = 1ull << kMinBlockShift;
    static constexpr uint32_t kSlShift         = 5u;                        // 32 SL bins per FL
    static constexpr uint32_t kSlCount         = 1u << kSlShift;
    static constexpr uint32_t kFlCount         = 21u;                       // 256 B .. 256 MiB
    static constexpr uint32_t kNullNode        = 0xFFFFFFFFu;

    AeGpuSuballocator() = default;
    ~AeGpuSuballocator();

    AeGpuSuballocator(const AeGpuSuballocator&) = delete;
    AeGpuSuballocator& operator=(const AeGpuSuballocator&) = delete;

    void init(VkDevice dev,
              const VkPhysicalDeviceMemoryProperties& mem_props,
              VkDeviceSize buffer_image_granularity,
              bool enable_bda_for_linear_slabs,
              uint64_t slab_size_bytes = kDefaultSlabSize);

    void shutdown();

    [[nodiscard]] bool allocate(const VkMemoryRequirements& req,
                                uint32_t mem_type_index,
                                bool is_optimal_image,
                                bool host_visible,
                                bool need_bda,
                                AeGpuSuballoc& out_alloc);

    void free(AeGpuSuballoc& alloc);

    [[nodiscard]] AeGpuSuballocatorStats stats() const noexcept;

private:
    struct Node {
        uint64_t offset    = 0u;
        uint64_t size      = 0u;
        uint32_t slab_idx  = kNullNode;
        uint32_t prev_phys = kNullNode;
        uint32_t next_phys = kNullNode;
        uint32_t prev_free = kNullNode;
        uint32_t next_free = kNullNode;
        uint8_t  fl        = 0u;
        uint8_t  sl        = 0u;
        bool     is_free   = false;
        bool     in_use    = false;
    };

    struct Slab {
        VkDeviceMemory memory        = VK_NULL_HANDLE;
        uint64_t       size          = 0u;
        void*          mapped_base   = nullptr;
        uint64_t       used_bytes    = 0u;
        uint32_t       active_allocs = 0u;
        bool           has_bda       = false;
    };

    struct Pool {
        uint32_t mem_type_index   = 0u;
        bool     is_optimal_image = false;
        bool     host_visible     = false;
        bool     use_bda          = false;

        uint32_t fl_bitmap = 0u;
        std::array<uint32_t, kFlCount> sl_bitmap{};
        std::array<std::array<uint32_t, kSlCount>, kFlCount> heads{};

        std::vector<Slab>     slabs;
        std::vector<Node>     nodes;
        std::vector<uint32_t> free_node_indices;

        Pool();
    };

    static uint64_t align_up(uint64_t v, uint64_t a) noexcept {
        return (v + (a - 1u)) & ~(a - 1u);
    }
    static void mapping_insert(uint64_t size, uint32_t& out_fl, uint32_t& out_sl) noexcept;
    static void mapping_search(uint64_t size, uint32_t& out_fl, uint32_t& out_sl) noexcept;

    uint32_t find_or_create_pool(uint32_t mem_type_index, bool is_optimal_image, bool host_visible, bool use_bda);
    bool     grow_pool_with_slab(Pool& pool);

    uint32_t alloc_node(Pool& pool);
    void     release_node(Pool& pool, uint32_t idx);
    void     insert_free(Pool& pool, uint32_t idx);
    void     remove_free(Pool& pool, uint32_t idx);
    uint32_t find_suitable_free(const Pool& pool, uint64_t search_size) const noexcept;

    VkDevice                         dev_                      = VK_NULL_HANDLE;
    VkPhysicalDeviceMemoryProperties mem_props_{};
    VkDeviceSize                     buffer_image_granularity_ = 1u;
    uint64_t                         slab_size_                = kDefaultSlabSize;
    bool                             enable_bda_linear_        = false;
    bool                             initialized_              = false;

    std::vector<Pool> pools_;

    uint64_t vk_alloc_count_      = 0u;
    uint64_t vk_free_count_       = 0u;
    uint32_t active_slabs_        = 0u;
    uint32_t active_dedicated_    = 0u;
    uint64_t total_slab_bytes_    = 0u;
    uint64_t total_ded_bytes_     = 0u;
    uint64_t suballocated_bytes_  = 0u;
    uint64_t active_suballocs_    = 0u;
    uint64_t total_suballoc_reqs_ = 0u;
    uint64_t total_subfree_reqs_  = 0u;
    uint64_t coalesce_count_      = 0u;
};

} // namespace ae::gfx

#endif // defined(AE_ENABLE_VULKAN) || __has_include(<vulkan/vulkan.h>)
