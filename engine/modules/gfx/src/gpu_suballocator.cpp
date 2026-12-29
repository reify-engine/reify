// engine/modules/gfx/src/gpu_suballocator.cpp — 64 MiB Slab + O(1) TLSF GPU Memory Suballocator

#include "ae/gfx/gpu_suballocator.hpp"

#include <algorithm>
#include <bit>
#include <cstdio>

namespace ae::gfx {

AeGpuSuballocator::Pool::Pool() {
    sl_bitmap.fill(0u);
    for (auto& row : heads) {
        row.fill(kNullNode);
    }
}

AeGpuSuballocator::~AeGpuSuballocator() {
    shutdown();
}

void AeGpuSuballocator::init(VkDevice dev,
                             const VkPhysicalDeviceMemoryProperties& mem_props,
                             VkDeviceSize buffer_image_granularity,
                             bool enable_bda_for_linear_slabs,
                             uint64_t slab_size_bytes) {
    shutdown();
    dev_                      = dev;
    mem_props_                = mem_props;
    buffer_image_granularity_ = std::max<VkDeviceSize>(buffer_image_granularity, 1u);
    enable_bda_linear_        = enable_bda_for_linear_slabs;
    slab_size_                = std::clamp<uint64_t>(
        align_up(std::max<uint64_t>(slab_size_bytes, 1024ull * 1024ull), kMinBlockSize),
        1024ull * 1024ull,
        128ull * 1024ull * 1024ull);
    initialized_ = (dev_ != VK_NULL_HANDLE);
}

void AeGpuSuballocator::shutdown() {
    if (dev_ != VK_NULL_HANDLE) {
        for (auto& pool : pools_) {
            for (auto& slab : pool.slabs) {
                if (slab.mapped_base && slab.memory != VK_NULL_HANDLE) {
                    vkUnmapMemory(dev_, slab.memory);
                    slab.mapped_base = nullptr;
                }
                if (slab.memory != VK_NULL_HANDLE) {
                    vkFreeMemory(dev_, slab.memory, nullptr);
                    slab.memory = VK_NULL_HANDLE;
                    ++vk_free_count_;
                }
            }
            pool.slabs.clear();
            pool.nodes.clear();
            pool.free_node_indices.clear();
        }
    }
    pools_.clear();
    active_slabs_        = 0u;
    active_dedicated_    = 0u;
    total_slab_bytes_    = 0u;
    total_ded_bytes_     = 0u;
    suballocated_bytes_  = 0u;
    active_suballocs_    = 0u;
    dev_                 = VK_NULL_HANDLE;
    initialized_         = false;
}

void AeGpuSuballocator::mapping_insert(uint64_t size, uint32_t& out_fl, uint32_t& out_sl) noexcept {
    if (size < kMinBlockSize) {
        out_fl = 0u;
        out_sl = 0u;
        return;
    }
    const uint32_t msb = static_cast<uint32_t>(std::bit_width(size) - 1u);
    if (msb < kMinBlockShift) {
        out_fl = 0u;
        out_sl = 0u;
        return;
    }
    const uint32_t fl = msb - kMinBlockShift;
    if (fl >= kFlCount) {
        out_fl = kFlCount - 1u;
        out_sl = kSlCount - 1u;
        return;
    }
    out_fl = fl;
    out_sl = static_cast<uint32_t>((size >> (msb - kSlShift)) & (kSlCount - 1u));
}

void AeGpuSuballocator::mapping_search(uint64_t size, uint32_t& out_fl, uint32_t& out_sl) noexcept {
    if (size < kMinBlockSize) size = kMinBlockSize;
    const uint32_t msb = static_cast<uint32_t>(std::bit_width(size) - 1u);
    const uint64_t round = (1ull << (msb - kSlShift)) - 1ull;
    mapping_insert(size + round, out_fl, out_sl);
}

uint32_t AeGpuSuballocator::find_or_create_pool(uint32_t mem_type_index,
                                                bool is_optimal_image,
                                                bool host_visible,
                                                bool use_bda) {
    for (uint32_t i = 0u; i < static_cast<uint32_t>(pools_.size()); ++i) {
        const auto& p = pools_[i];
        if (p.mem_type_index == mem_type_index &&
            p.is_optimal_image == is_optimal_image &&
            p.host_visible == host_visible &&
            p.use_bda == use_bda) {
            return i;
        }
    }
    Pool p;
    p.mem_type_index   = mem_type_index;
    p.is_optimal_image = is_optimal_image;
    p.host_visible     = host_visible;
    p.use_bda          = use_bda;
    pools_.push_back(std::move(p));
    return static_cast<uint32_t>(pools_.size() - 1u);
}

uint32_t AeGpuSuballocator::alloc_node(Pool& pool) {
    if (!pool.free_node_indices.empty()) {
        const uint32_t idx = pool.free_node_indices.back();
        pool.free_node_indices.pop_back();
        pool.nodes[idx] = Node{};
        pool.nodes[idx].in_use = true;
        return idx;
    }
    const uint32_t idx = static_cast<uint32_t>(pool.nodes.size());
    Node n{};
    n.in_use = true;
    pool.nodes.push_back(n);
    return idx;
}

void AeGpuSuballocator::release_node(Pool& pool, uint32_t idx) {
    pool.nodes[idx] = Node{};
    pool.nodes[idx].in_use = false;
    pool.free_node_indices.push_back(idx);
}

void AeGpuSuballocator::insert_free(Pool& pool, uint32_t idx) {
    uint32_t fl = 0u, sl = 0u;
    mapping_insert(pool.nodes[idx].size, fl, sl);
    auto& n      = pool.nodes[idx];
    n.fl         = static_cast<uint8_t>(fl);
    n.sl         = static_cast<uint8_t>(sl);
    n.is_free    = true;
    n.prev_free  = kNullNode;
    n.next_free  = pool.heads[fl][sl];
    if (n.next_free != kNullNode) {
        pool.nodes[n.next_free].prev_free = idx;
    }
    pool.heads[fl][sl] = idx;
    pool.fl_bitmap    |= (1u << fl);
    pool.sl_bitmap[fl] |= (1u << sl);
}

void AeGpuSuballocator::remove_free(Pool& pool, uint32_t idx) {
    auto& n = pool.nodes[idx];
    const uint32_t fl   = n.fl;
    const uint32_t sl   = n.sl;
    const uint32_t prev = n.prev_free;
    const uint32_t next = n.next_free;
    if (prev != kNullNode) {
        pool.nodes[prev].next_free = next;
    } else {
        pool.heads[fl][sl] = next;
    }
    if (next != kNullNode) {
        pool.nodes[next].prev_free = prev;
    }
    if (pool.heads[fl][sl] == kNullNode) {
        pool.sl_bitmap[fl] &= ~(1u << sl);
        if (pool.sl_bitmap[fl] == 0u) {
            pool.fl_bitmap &= ~(1u << fl);
        }
    }
    n.prev_free = kNullNode;
    n.next_free = kNullNode;
    n.is_free   = false;
}

uint32_t AeGpuSuballocator::find_suitable_free(const Pool& pool, uint64_t search_size) const noexcept {
    uint32_t fl = 0u, sl = 0u;
    mapping_search(search_size, fl, sl);
    if (fl >= kFlCount) return kNullNode;

    uint32_t sl_map = pool.sl_bitmap[fl] & (~0u << sl);
    if (sl_map == 0u) {
        const uint32_t fl_map = (fl + 1u < kFlCount) ? (pool.fl_bitmap & (~0u << (fl + 1u))) : 0u;
        if (fl_map == 0u) return kNullNode;
        fl     = static_cast<uint32_t>(std::countr_zero(fl_map));
        sl_map = pool.sl_bitmap[fl];
    }
    sl = static_cast<uint32_t>(std::countr_zero(sl_map));
    return pool.heads[fl][sl];
}

bool AeGpuSuballocator::grow_pool_with_slab(Pool& pool) {
    VkMemoryAllocateFlagsInfo mafi{};
    mafi.sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_FLAGS_INFO;
    mafi.flags = pool.use_bda ? static_cast<VkMemoryAllocateFlags>(VK_MEMORY_ALLOCATE_DEVICE_ADDRESS_BIT)
                              : static_cast<VkMemoryAllocateFlags>(0u);

    VkMemoryAllocateInfo mai{};
    mai.sType           = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO;
    mai.pNext           = pool.use_bda ? &mafi : nullptr;
    mai.allocationSize  = slab_size_;
    mai.memoryTypeIndex = pool.mem_type_index;

    VkDeviceMemory mem = VK_NULL_HANDLE;
    if (vkAllocateMemory(dev_, &mai, nullptr, &mem) != VK_SUCCESS) {
        return false;
    }
    ++vk_alloc_count_;

    void* mapped = nullptr;
    if (pool.host_visible) {
        if (vkMapMemory(dev_, mem, 0, slab_size_, 0, &mapped) != VK_SUCCESS) {
            vkFreeMemory(dev_, mem, nullptr);
            ++vk_free_count_;
            return false;
        }
    }

    const uint32_t slab_idx = static_cast<uint32_t>(pool.slabs.size());
    Slab s{};
    s.memory      = mem;
    s.size        = slab_size_;
    s.mapped_base = mapped;
    s.has_bda     = pool.use_bda;
    pool.slabs.push_back(s);

    const uint32_t root_idx = alloc_node(pool);
    auto& root              = pool.nodes[root_idx];
    root.offset             = 0u;
    root.size               = slab_size_;
    root.slab_idx           = slab_idx;
    root.prev_phys          = kNullNode;
    root.next_phys          = kNullNode;
    insert_free(pool, root_idx);

    ++active_slabs_;
    total_slab_bytes_ += slab_size_;
    return true;
}

bool AeGpuSuballocator::allocate(const VkMemoryRequirements& req,
                                 uint32_t mem_type_index,
                                 bool is_optimal_image,
                                 bool host_visible,
                                 bool need_bda,
                                 AeGpuSuballoc& out_alloc) {
    out_alloc = {};
    if (!initialized_ || req.size == 0u) return false;

    const bool type_is_host_visible =
        (mem_type_index < mem_props_.memoryTypeCount) &&
        ((mem_props_.memoryTypes[mem_type_index].propertyFlags & VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT) != 0u);
    const bool map_mem = host_visible && type_is_host_visible;
    const bool use_bda = (!is_optimal_image) && (need_bda || enable_bda_linear_);

    const uint64_t size  = align_up(std::max<uint64_t>(req.size, kMinBlockSize), kMinBlockSize);
    const uint64_t align = std::bit_ceil(std::max<uint64_t>(req.alignment, kMinBlockSize));
    const uint64_t pad   = (align > kMinBlockSize) ? (align - kMinBlockSize) : 0u;
    const uint64_t search_size = size + pad;

    // Dedicated allocation path for oversized (> 64 MiB) single resources
    if (size > slab_size_ || search_size > slab_size_) {
        VkMemoryAllocateFlagsInfo mafi{};
        mafi.sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_FLAGS_INFO;
        mafi.flags = use_bda ? static_cast<VkMemoryAllocateFlags>(VK_MEMORY_ALLOCATE_DEVICE_ADDRESS_BIT)
                             : static_cast<VkMemoryAllocateFlags>(0u);

        VkMemoryAllocateInfo mai{};
        mai.sType           = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO;
        mai.pNext           = use_bda ? &mafi : nullptr;
        mai.allocationSize  = req.size;
        mai.memoryTypeIndex = mem_type_index;

        VkDeviceMemory mem = VK_NULL_HANDLE;
        if (vkAllocateMemory(dev_, &mai, nullptr, &mem) != VK_SUCCESS) {
            return false;
        }
        ++vk_alloc_count_;

        void* mapped = nullptr;
        if (map_mem) {
            if (vkMapMemory(dev_, mem, 0, req.size, 0, &mapped) != VK_SUCCESS) {
                vkFreeMemory(dev_, mem, nullptr);
                ++vk_free_count_;
                return false;
            }
        }

        out_alloc.memory    = mem;
        out_alloc.offset    = 0u;
        out_alloc.size      = req.size;
        out_alloc.mapped    = mapped;
        out_alloc.pool_idx  = kNullNode;
        out_alloc.node_idx  = kNullNode;
        out_alloc.dedicated = true;

        ++active_dedicated_;
        total_ded_bytes_    += req.size;
        suballocated_bytes_ += req.size;
        ++active_suballocs_;
        ++total_suballoc_reqs_;
        return true;
    }

    // 64 MiB Slab + O(1) TLSF path
    const uint32_t pool_idx = find_or_create_pool(mem_type_index, is_optimal_image, map_mem, use_bda);
    Pool& pool              = pools_[pool_idx];

    uint32_t node_idx = find_suitable_free(pool, search_size);
    if (node_idx == kNullNode) {
        if (!grow_pool_with_slab(pool)) {
            return false;
        }
        node_idx = find_suitable_free(pool, search_size);
        if (node_idx == kNullNode) {
            return false;
        }
    }

    remove_free(pool, node_idx);

    const uint64_t orig_off    = pool.nodes[node_idx].offset;
    const uint64_t orig_sz     = pool.nodes[node_idx].size;
    const uint32_t slab_idx    = pool.nodes[node_idx].slab_idx;
    const uint64_t aligned_off = align_up(orig_off, align);
    const uint64_t front_pad   = aligned_off - orig_off;

    // Split front alignment padding back into TLSF free list
    if (front_pad >= kMinBlockSize) {
        const uint32_t front_idx = alloc_node(pool);
        const uint32_t prev      = pool.nodes[node_idx].prev_phys;

        pool.nodes[front_idx].offset    = orig_off;
        pool.nodes[front_idx].size      = front_pad;
        pool.nodes[front_idx].slab_idx  = slab_idx;
        pool.nodes[front_idx].prev_phys = prev;
        pool.nodes[front_idx].next_phys = node_idx;
        if (prev != kNullNode) {
            pool.nodes[prev].next_phys = front_idx;
        }
        pool.nodes[node_idx].prev_phys = front_idx;
        pool.nodes[node_idx].offset    = aligned_off;
        pool.nodes[node_idx].size      = orig_sz - front_pad;
        insert_free(pool, front_idx);
    }

    // Split trailing remainder back into TLSF free list
    const uint64_t back_rem = pool.nodes[node_idx].size - size;
    if (back_rem >= kMinBlockSize) {
        const uint32_t back_idx = alloc_node(pool);
        const uint32_t next     = pool.nodes[node_idx].next_phys;

        pool.nodes[back_idx].offset    = aligned_off + size;
        pool.nodes[back_idx].size      = back_rem;
        pool.nodes[back_idx].slab_idx  = slab_idx;
        pool.nodes[back_idx].prev_phys = node_idx;
        pool.nodes[back_idx].next_phys = next;
        if (next != kNullNode) {
            pool.nodes[next].prev_phys = back_idx;
        }
        pool.nodes[node_idx].next_phys = back_idx;
        pool.nodes[node_idx].size      = size;
        insert_free(pool, back_idx);
    }

    const uint64_t final_off  = pool.nodes[node_idx].offset;
    const uint64_t final_size = pool.nodes[node_idx].size;
    Slab& slab                = pool.slabs[slab_idx];
    slab.used_bytes          += final_size;
    slab.active_allocs       += 1u;

    suballocated_bytes_ += final_size;
    ++active_suballocs_;
    ++total_suballoc_reqs_;

    out_alloc.memory    = slab.memory;
    out_alloc.offset    = final_off;
    out_alloc.size      = final_size;
    out_alloc.mapped    = slab.mapped_base ? (static_cast<uint8_t*>(slab.mapped_base) + final_off) : nullptr;
    out_alloc.pool_idx  = pool_idx;
    out_alloc.node_idx  = node_idx;
    out_alloc.dedicated = false;
    return true;
}

void AeGpuSuballocator::free(AeGpuSuballoc& alloc) {
    if (alloc.memory == VK_NULL_HANDLE) return;

    if (alloc.dedicated) {
        if (dev_ != VK_NULL_HANDLE) {
            if (alloc.mapped) {
                vkUnmapMemory(dev_, alloc.memory);
            }
            vkFreeMemory(dev_, alloc.memory, nullptr);
            ++vk_free_count_;
        }
        if (active_dedicated_ > 0u) --active_dedicated_;
        if (total_ded_bytes_ >= alloc.size) total_ded_bytes_ -= alloc.size;
        if (suballocated_bytes_ >= alloc.size) suballocated_bytes_ -= alloc.size;
        if (active_suballocs_ > 0u) --active_suballocs_;
        ++total_subfree_reqs_;
        alloc = {};
        return;
    }

    if (alloc.pool_idx >= pools_.size()) {
        alloc = {};
        return;
    }

    Pool& pool = pools_[alloc.pool_idx];
    uint32_t idx = alloc.node_idx;
    if (idx >= pool.nodes.size() || !pool.nodes[idx].in_use || pool.nodes[idx].is_free) {
        alloc = {};
        return;
    }

    const uint64_t freed_size = pool.nodes[idx].size;
    const uint32_t slab_idx   = pool.nodes[idx].slab_idx;
    Slab& slab                = pool.slabs[slab_idx];
    if (slab.used_bytes >= freed_size) slab.used_bytes -= freed_size;
    if (slab.active_allocs > 0u) slab.active_allocs -= 1u;

    if (suballocated_bytes_ >= freed_size) suballocated_bytes_ -= freed_size;
    if (active_suballocs_ > 0u) --active_suballocs_;
    ++total_subfree_reqs_;

    // O(1) physical neighbor coalescing (left)
    const uint32_t prev = pool.nodes[idx].prev_phys;
    if (prev != kNullNode && pool.nodes[prev].is_free && pool.nodes[prev].slab_idx == slab_idx) {
        remove_free(pool, prev);
        pool.nodes[prev].size += pool.nodes[idx].size;
        const uint32_t next    = pool.nodes[idx].next_phys;
        pool.nodes[prev].next_phys = next;
        if (next != kNullNode) {
            pool.nodes[next].prev_phys = prev;
        }
        release_node(pool, idx);
        idx = prev;
        ++coalesce_count_;
    }

    // O(1) physical neighbor coalescing (right)
    const uint32_t next = pool.nodes[idx].next_phys;
    if (next != kNullNode && pool.nodes[next].is_free && pool.nodes[next].slab_idx == slab_idx) {
        remove_free(pool, next);
        pool.nodes[idx].size += pool.nodes[next].size;
        const uint32_t next2  = pool.nodes[next].next_phys;
        pool.nodes[idx].next_phys = next2;
        if (next2 != kNullNode) {
            pool.nodes[next2].prev_phys = idx;
        }
        release_node(pool, next);
        ++coalesce_count_;
    }

    insert_free(pool, idx);
    alloc = {};
}

AeGpuSuballocatorStats AeGpuSuballocator::stats() const noexcept {
    AeGpuSuballocatorStats s{};
    s.slab_size_bytes          = slab_size_;
    s.buffer_image_granularity = buffer_image_granularity_;
    s.vk_allocate_memory_count = vk_alloc_count_;
    s.vk_free_memory_count     = vk_free_count_;
    s.active_slab_count        = active_slabs_;
    s.active_dedicated_count   = active_dedicated_;
    s.total_slab_bytes         = total_slab_bytes_;
    s.total_dedicated_bytes    = total_ded_bytes_;
    s.suballocated_bytes       = suballocated_bytes_;
    s.active_suballoc_count    = active_suballocs_;
    s.total_suballoc_requests  = total_suballoc_reqs_;
    s.total_subfree_requests   = total_subfree_reqs_;
    s.coalesce_count           = coalesce_count_;

    uint64_t total_free = 0u;
    uint64_t sum_slab_largest = 0u;
    uint64_t global_largest = 0u;

    for (const auto& pool : pools_) {
        std::vector<uint64_t> slab_largest(pool.slabs.size(), 0u);
        for (const auto& n : pool.nodes) {
            if (n.in_use && n.is_free && n.slab_idx < slab_largest.size()) {
                total_free += n.size;
                if (n.size > slab_largest[n.slab_idx]) slab_largest[n.slab_idx] = n.size;
                if (n.size > global_largest) global_largest = n.size;
            }
        }
        for (uint64_t lf : slab_largest) {
            sum_slab_largest += lf;
        }
    }

    s.free_bytes               = total_free;
    s.largest_free_block_bytes = global_largest;
    s.fragmentation_ratio      = (total_free > 0u)
                                     ? std::clamp(1.0 - (static_cast<double>(sum_slab_largest) /
                                                         static_cast<double>(total_free)),
                                                  0.0, 1.0)
                                     : 0.0;
    return s;
}

} // namespace ae::gfx
