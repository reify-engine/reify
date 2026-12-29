#include "ae/gfx/rhi_vulkan.hpp"
#include "ae/gfx/scene.hpp"
#include <openssl/sha.h>
#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <stdexcept>

namespace ae::gfx {

#define AE_VK_FAIL_RET(expr, ret_val) do { \
    VkResult _res = (expr); \
    if (_res != VK_SUCCESS) { \
        last_error_ = std::string("[ae::gfx] Vulkan call failed (") + std::to_string(static_cast<int>(_res)) + \
                      ") at " + __FILE__ + ":" + std::to_string(__LINE__) + ": " + #expr; \
        return ret_val; \
    } \
} while (0)

#define AE_VK_FAIL_VOID(expr) do { \
    VkResult _res = (expr); \
    if (_res != VK_SUCCESS) { \
        last_error_ = std::string("[ae::gfx] Vulkan call failed (") + std::to_string(static_cast<int>(_res)) + \
                      ") at " + __FILE__ + ":" + std::to_string(__LINE__) + ": " + #expr; \
        return; \
    } \
} while (0)

std::string compute_sha256_hex(const void* data, size_t bytes) {
    unsigned char hash[SHA256_DIGEST_LENGTH];
    SHA256(reinterpret_cast<const unsigned char*>(data), bytes, hash);
    static constexpr char kHex[] = "0123456789abcdef";
    std::string out(SHA256_DIGEST_LENGTH * 2, '0');
    for (size_t i = 0; i < SHA256_DIGEST_LENGTH; ++i) {
        out[i * 2]     = kHex[(hash[i] >> 4) & 0xFu];
        out[i * 2 + 1] = kHex[hash[i] & 0xFu];
    }
    return out;
}

VkFormat VulkanBackend::to_vk_format(Format f) {
    switch (f) {
        case Format::R8Unorm:      return VK_FORMAT_R8_UNORM;
        case Format::RG8Unorm:     return VK_FORMAT_R8G8_UNORM;
        case Format::RGBA8Unorm:   return VK_FORMAT_R8G8B8A8_UNORM;
        case Format::RGBA8Srgb:    return VK_FORMAT_R8G8B8A8_SRGB;
        case Format::R16Float:     return VK_FORMAT_R16_SFLOAT;
        case Format::RG16Float:    return VK_FORMAT_R16G16_SFLOAT;
        case Format::RGBA16Float:  return VK_FORMAT_R16G16B16A16_SFLOAT;
        case Format::RG11B10Float: return VK_FORMAT_B10G11R11_UFLOAT_PACK32;
        case Format::R32Float:     return VK_FORMAT_R32_SFLOAT;
        case Format::R32Uint:      return VK_FORMAT_R32_UINT;
        case Format::RG32Uint:     return VK_FORMAT_R32G32_UINT;
        case Format::RGBA32Float:  return VK_FORMAT_R32G32B32A32_SFLOAT;
        case Format::D32Float:     return VK_FORMAT_D32_SFLOAT;
        case Format::D16Unorm:     return VK_FORMAT_D16_UNORM;
        case Format::BC7Unorm:     return VK_FORMAT_BC7_UNORM_BLOCK;
        case Format::BC7Srgb:      return VK_FORMAT_BC7_SRGB_BLOCK;
        default:                   return VK_FORMAT_UNDEFINED;
    }
}

VulkanBackend::~VulkanBackend() {
    shutdown();
}

void VulkanBackend::init() {
    if (initialized_) return;

    VkApplicationInfo app{};
    app.sType = VK_STRUCTURE_TYPE_APPLICATION_INFO;
    app.pApplicationName = "ae_gfx_det_e2";
    app.applicationVersion = VK_MAKE_VERSION(1, 0, 0);
    app.pEngineName = "agent-engine";
    app.engineVersion = VK_MAKE_VERSION(1, 0, 0);
    app.apiVersion = VK_API_VERSION_1_3;

    VkInstanceCreateInfo ici{};
    ici.sType = VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO;
    ici.pApplicationInfo = &app;
    AE_VK_FAIL_VOID(vkCreateInstance(&ici, nullptr, &instance_));

    uint32_t gpu_count = 0;
    AE_VK_FAIL_VOID(vkEnumeratePhysicalDevices(instance_, &gpu_count, nullptr));
    if (gpu_count == 0) {
        last_error_ = "[ae::gfx] No Vulkan physical devices found";
        vkDestroyInstance(instance_, nullptr);
        instance_ = VK_NULL_HANDLE;
        return;
    }
    std::vector<VkPhysicalDevice> gpus(gpu_count);
    AE_VK_FAIL_VOID(vkEnumeratePhysicalDevices(instance_, &gpu_count, gpus.data()));

    // Prefer discrete GPU (RTX PRO 6000) over software llvmpipe
    phys_ = gpus[0];
    for (auto g : gpus) {
        VkPhysicalDeviceProperties p{};
        vkGetPhysicalDeviceProperties(g, &p);
        if (p.deviceType == VK_PHYSICAL_DEVICE_TYPE_DISCRETE_GPU) {
            phys_ = g;
            break;
        }
    }

    VkPhysicalDeviceVulkan13Properties props13{};
    props13.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_3_PROPERTIES;
    props13.pNext = &mesh_props_;

    VkPhysicalDeviceVulkan11Properties props11{};
    props11.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_1_PROPERTIES;
    props11.pNext = &props13;

    VkPhysicalDeviceProperties2 props2{};
    props2.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2;
    mesh_props_.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_MESH_SHADER_PROPERTIES_EXT;
    props2.pNext = &props11;
    vkGetPhysicalDeviceProperties2(phys_, &props2);
    props_ = props2.properties;
    vkGetPhysicalDeviceMemoryProperties(phys_, &mem_props_);

    uint32_t qf_count = 0;
    vkGetPhysicalDeviceQueueFamilyProperties(phys_, &qf_count, nullptr);
    std::vector<VkQueueFamilyProperties> qfs(qf_count);
    vkGetPhysicalDeviceQueueFamilyProperties(phys_, &qf_count, qfs.data());
    qfamily_ = 0;
    for (uint32_t i = 0; i < qf_count; ++i) {
        if ((qfs[i].queueFlags & VK_QUEUE_GRAPHICS_BIT) &&
            (qfs[i].queueFlags & VK_QUEUE_COMPUTE_BIT)) {
            qfamily_ = i;
            break;
        }
    }

    float qprio = 1.0f;
    VkDeviceQueueCreateInfo qci{};
    qci.sType = VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO;
    qci.queueFamilyIndex = qfamily_;
    qci.queueCount = 1;
    qci.pQueuePriorities = &qprio;

    const char* exts[] = {
        VK_EXT_MESH_SHADER_EXTENSION_NAME,
    };

    VkPhysicalDeviceMeshShaderFeaturesEXT mesh_feat{};
    mesh_feat.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_MESH_SHADER_FEATURES_EXT;
    mesh_feat.taskShader = VK_TRUE;
    mesh_feat.meshShader = VK_TRUE;

    VkPhysicalDeviceVulkan13Features feat13{};
    feat13.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_3_FEATURES;
    feat13.synchronization2 = VK_TRUE;
    feat13.maintenance4 = VK_TRUE;
    feat13.subgroupSizeControl = VK_TRUE;
    feat13.computeFullSubgroups = VK_TRUE;
    feat13.pNext = &mesh_feat;

    VkPhysicalDeviceVulkan12Features feat12{};
    feat12.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_2_FEATURES;
    feat12.scalarBlockLayout = VK_TRUE;
    feat12.shaderSubgroupExtendedTypes = VK_TRUE;
    feat12.storageBuffer8BitAccess = VK_TRUE;
    feat12.shaderInt8 = VK_TRUE;
    feat12.drawIndirectCount = VK_TRUE;
    feat12.pNext = &feat13;

    VkPhysicalDeviceFeatures2 feat2{};
    feat2.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2;
    feat2.features.multiDrawIndirect = VK_TRUE;
    feat2.features.shaderInt64 = VK_TRUE;
    feat2.pNext = &feat12;

    VkDeviceCreateInfo dci{};
    dci.sType = VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO;
    dci.pNext = &feat2;
    dci.queueCreateInfoCount = 1;
    dci.pQueueCreateInfos = &qci;
    dci.enabledExtensionCount = static_cast<uint32_t>(std::size(exts));
    dci.ppEnabledExtensionNames = exts;
    AE_VK_FAIL_VOID(vkCreateDevice(phys_, &dci, nullptr, &dev_));

    vkGetDeviceQueue(dev_, qfamily_, 0, &queue_);

    pfn_draw_mesh_tasks_indirect_ = reinterpret_cast<PFN_vkCmdDrawMeshTasksIndirectEXT>(
        vkGetDeviceProcAddr(dev_, "vkCmdDrawMeshTasksIndirectEXT"));
    if (!pfn_draw_mesh_tasks_indirect_) {
        last_error_ = "[ae::gfx] Failed to load vkCmdDrawMeshTasksIndirectEXT";
        vkDestroyDevice(dev_, nullptr); dev_ = VK_NULL_HANDLE;
        vkDestroyInstance(instance_, nullptr); instance_ = VK_NULL_HANDLE;
        return;
    }

    VkCommandPoolCreateInfo cpci{};
    cpci.sType = VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO;
    cpci.flags = VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT;
    cpci.queueFamilyIndex = qfamily_;
    AE_VK_FAIL_VOID(vkCreateCommandPool(dev_, &cpci, nullptr, &cmd_pool_));

    VkPipelineCacheCreateInfo pcci{};
    pcci.sType = VK_STRUCTURE_TYPE_PIPELINE_CACHE_CREATE_INFO;
    AE_VK_FAIL_VOID(vkCreatePipelineCache(dev_, &pcci, nullptr, &pipe_cache_));

    VkSamplerCreateInfo sci{};
    sci.sType = VK_STRUCTURE_TYPE_SAMPLER_CREATE_INFO;
    sci.magFilter = VK_FILTER_NEAREST;
    sci.minFilter = VK_FILTER_NEAREST;
    sci.mipmapMode = VK_SAMPLER_MIPMAP_MODE_NEAREST;
    sci.addressModeU = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE;
    sci.addressModeV = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE;
    sci.addressModeW = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE;
    sci.minLod = 0.0f;
    sci.maxLod = 16.0f;
    AE_VK_FAIL_VOID(vkCreateSampler(dev_, &sci, nullptr, &nearest_sampler_));

    sci.magFilter = VK_FILTER_LINEAR;
    sci.minFilter = VK_FILTER_LINEAR;
    sci.mipmapMode = VK_SAMPLER_MIPMAP_MODE_LINEAR;
    AE_VK_FAIL_VOID(vkCreateSampler(dev_, &sci, nullptr, &linear_sampler_));

    caps_.device_name = props_.deviceName;
    caps_.backend_name = "Vulkan";
    caps_.api_major = VK_API_VERSION_MAJOR(props_.apiVersion);
    caps_.api_minor = VK_API_VERSION_MINOR(props_.apiVersion);
    caps_.api_patch = VK_API_VERSION_PATCH(props_.apiVersion);
    caps_.mesh_shaders = true;
    caps_.subgroup_ballot = (props11.subgroupSupportedOperations & VK_SUBGROUP_FEATURE_BALLOT_BIT) != 0;
    caps_.subgroup_arithmetic = (props11.subgroupSupportedOperations & VK_SUBGROUP_FEATURE_ARITHMETIC_BIT) != 0;
    caps_.subgroup_size_control = (props13.minSubgroupSize > 0 && props13.maxSubgroupSize >= props13.minSubgroupSize);
    caps_.subgroup_size = props11.subgroupSize;
    caps_.min_subgroup_size = props13.minSubgroupSize;
    caps_.max_subgroup_size = props13.maxSubgroupSize;
    caps_.task_supports_required_subgroup_32 =
        caps_.subgroup_size_control &&
        (props13.minSubgroupSize <= 32u && props13.maxSubgroupSize >= 32u) &&
        ((props13.requiredSubgroupSizeStages & VK_SHADER_STAGE_TASK_BIT_EXT) != 0);
    caps_.max_lights_per_tile = 128u;
    caps_.memoryless_targets = false; // Discrete GPU (Apple Metal TBDR uses MTLStorageModeMemoryless)
    caps_.unified_memory = false;
    caps_.max_mesh_output_vertices = mesh_props_.maxMeshOutputVertices;
    caps_.max_mesh_output_primitives = mesh_props_.maxMeshOutputPrimitives;
    caps_.max_task_workgroup_invocations = mesh_props_.maxTaskWorkGroupInvocations;
    caps_.timestamp_period_ns = props_.limits.timestampPeriod;

    initialized_ = true;
}

void VulkanBackend::shutdown() {
    if (!initialized_) return;
    vkDeviceWaitIdle(dev_);

    for (uint32_t i = 1; i < static_cast<uint32_t>(textures_.size()); ++i) {
        destroy_texture({i});
    }
    for (uint32_t i = 1; i < static_cast<uint32_t>(buffers_.size()); ++i) {
        destroy_buffer({i});
    }
    if (linear_sampler_)  vkDestroySampler(dev_, linear_sampler_, nullptr);
    if (nearest_sampler_) vkDestroySampler(dev_, nearest_sampler_, nullptr);
    if (pipe_cache_)      vkDestroyPipelineCache(dev_, pipe_cache_, nullptr);
    if (cmd_pool_)        vkDestroyCommandPool(dev_, cmd_pool_, nullptr);
    if (dev_)             vkDestroyDevice(dev_, nullptr);
    if (instance_)        vkDestroyInstance(instance_, nullptr);

    linear_sampler_ = VK_NULL_HANDLE;
    nearest_sampler_ = VK_NULL_HANDLE;
    pipe_cache_ = VK_NULL_HANDLE;
    cmd_pool_ = VK_NULL_HANDLE;
    dev_ = VK_NULL_HANDLE;
    instance_ = VK_NULL_HANDLE;
    initialized_ = false;
}

uint32_t VulkanBackend::find_mem_type(uint32_t type_bits, VkMemoryPropertyFlags req) const noexcept {
    for (uint32_t i = 0; i < mem_props_.memoryTypeCount; ++i) {
        if ((type_bits & (1u << i)) && ((mem_props_.memoryTypes[i].propertyFlags & req) == req)) {
            return i;
        }
    }
    // Fallback without cached bit if requested
    VkMemoryPropertyFlags fallback = req & ~VK_MEMORY_PROPERTY_HOST_CACHED_BIT;
    for (uint32_t i = 0; i < mem_props_.memoryTypeCount; ++i) {
        if ((type_bits & (1u << i)) && ((mem_props_.memoryTypes[i].propertyFlags & fallback) == fallback)) {
            return i;
        }
    }
    last_error_ = "[ae::gfx] Could not find suitable Vulkan memory type";
    return UINT32_MAX;
}

BufferHandle VulkanBackend::create_buffer(const BufferDesc& d, uint8_t vram_bucket) {
    if (dev_ == VK_NULL_HANDLE) {
        last_error_ = "[ae::gfx] create_buffer called on uninitialized VulkanBackend";
        return {};
    }
    VkBufferUsageFlags u = 0;
    if (has_usage(d.usage, BufferUsage::Vertex))      u |= VK_BUFFER_USAGE_VERTEX_BUFFER_BIT;
    if (has_usage(d.usage, BufferUsage::Index))       u |= VK_BUFFER_USAGE_INDEX_BUFFER_BIT;
    if (has_usage(d.usage, BufferUsage::Uniform))     u |= VK_BUFFER_USAGE_UNIFORM_BUFFER_BIT;
    if (has_usage(d.usage, BufferUsage::Storage))     u |= VK_BUFFER_USAGE_STORAGE_BUFFER_BIT;
    if (has_usage(d.usage, BufferUsage::Indirect))    u |= VK_BUFFER_USAGE_INDIRECT_BUFFER_BIT;
    if (has_usage(d.usage, BufferUsage::TransferSrc)) u |= VK_BUFFER_USAGE_TRANSFER_SRC_BIT;
    if (has_usage(d.usage, BufferUsage::TransferDst)) u |= VK_BUFFER_USAGE_TRANSFER_DST_BIT;

    VkBufferCreateInfo bci{};
    bci.sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO;
    bci.size = std::max<uint64_t>(d.size, 16);
    bci.usage = u;
    bci.sharingMode = VK_SHARING_MODE_EXCLUSIVE;

    VkBufferRes r{};
    r.name = d.name ? d.name : "";
    r.mem_hint = d.memory;
    r.vram_bucket = vram_bucket;
    AE_VK_FAIL_RET(vkCreateBuffer(dev_, &bci, nullptr, &r.buf), BufferHandle{});

    VkMemoryRequirements req{};
    vkGetBufferMemoryRequirements(dev_, r.buf, &req);

    VkMemoryPropertyFlags mflags = VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT;
    if (d.memory == MemoryHint::HostShared) {
        mflags = VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT;
    } else if (d.memory == MemoryHint::Readback) {
        mflags = VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT | VK_MEMORY_PROPERTY_HOST_CACHED_BIT;
    }

    const uint32_t mem_type = find_mem_type(req.memoryTypeBits, mflags);
    if (mem_type == UINT32_MAX) {
        vkDestroyBuffer(dev_, r.buf, nullptr);
        return {};
    }
    VkMemoryAllocateInfo mai{};
    mai.sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO;
    mai.allocationSize = req.size;
    mai.memoryTypeIndex = mem_type;
    if (vkAllocateMemory(dev_, &mai, nullptr, &r.mem) != VK_SUCCESS) {
        last_error_ = "[ae::gfx] vkAllocateMemory failed for buffer " + r.name;
        vkDestroyBuffer(dev_, r.buf, nullptr);
        return {};
    }
    if (vkBindBufferMemory(dev_, r.buf, r.mem, 0) != VK_SUCCESS) {
        last_error_ = "[ae::gfx] vkBindBufferMemory failed for buffer " + r.name;
        vkFreeMemory(dev_, r.mem, nullptr);
        vkDestroyBuffer(dev_, r.buf, nullptr);
        return {};
    }
    r.size = req.size;

    if (d.memory == MemoryHint::HostShared || d.memory == MemoryHint::Readback) {
        if (vkMapMemory(dev_, r.mem, 0, req.size, 0, &r.mapped) != VK_SUCCESS) {
            last_error_ = "[ae::gfx] vkMapMemory failed for buffer " + r.name;
            vkFreeMemory(dev_, r.mem, nullptr);
            vkDestroyBuffer(dev_, r.buf, nullptr);
            return {};
        }
    }

    buffers_.push_back(std::move(r));
    return {static_cast<uint32_t>(buffers_.size() - 1)};
}

void VulkanBackend::destroy_buffer(BufferHandle h) {
    if (!h || h.id >= buffers_.size()) return;
    auto& r = buffers_[h.id];
    if (r.mapped) { vkUnmapMemory(dev_, r.mem); r.mapped = nullptr; }
    if (r.buf)    { vkDestroyBuffer(dev_, r.buf, nullptr); r.buf = VK_NULL_HANDLE; }
    if (r.mem)    { vkFreeMemory(dev_, r.mem, nullptr); r.mem = VK_NULL_HANDLE; }
    r.size = 0;
}

TextureHandle VulkanBackend::create_texture(const TextureDesc& d, uint8_t vram_bucket) {
    if (dev_ == VK_NULL_HANDLE) {
        last_error_ = "[ae::gfx] create_texture called on uninitialized VulkanBackend";
        return {};
    }
    VkImageUsageFlags u = 0;
    if (has_usage(d.usage, TextureUsage::Sampled))     u |= VK_IMAGE_USAGE_SAMPLED_BIT;
    if (has_usage(d.usage, TextureUsage::Storage))     u |= VK_IMAGE_USAGE_STORAGE_BIT;
    if (has_usage(d.usage, TextureUsage::ColorTarget)) u |= VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT;
    if (has_usage(d.usage, TextureUsage::DepthTarget)) u |= VK_IMAGE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT;
    if (has_usage(d.usage, TextureUsage::TransferSrc)) u |= VK_IMAGE_USAGE_TRANSFER_SRC_BIT;
    if (has_usage(d.usage, TextureUsage::TransferDst)) u |= VK_IMAGE_USAGE_TRANSFER_DST_BIT;

    VkTextureRes r{};
    r.name = d.name ? d.name : "";
    r.vk_fmt = to_vk_format(d.format);
    r.aspect = (d.format == Format::D32Float || d.format == Format::D16Unorm)
                   ? VK_IMAGE_ASPECT_DEPTH_BIT
                   : VK_IMAGE_ASPECT_COLOR_BIT;
    r.w = d.width;
    r.h = d.height;
    r.mips = std::max(1u, d.mip_levels);
    r.vram_bucket = vram_bucket;

    VkImageCreateInfo ici{};
    ici.sType = VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO;
    ici.imageType = VK_IMAGE_TYPE_2D;
    ici.format = r.vk_fmt;
    ici.extent = {r.w, r.h, 1};
    ici.mipLevels = r.mips;
    ici.arrayLayers = 1;
    ici.samples = VK_SAMPLE_COUNT_1_BIT;
    ici.tiling = VK_IMAGE_TILING_OPTIMAL;
    ici.usage = u;
    ici.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
    ici.initialLayout = VK_IMAGE_LAYOUT_UNDEFINED;
    AE_VK_FAIL_RET(vkCreateImage(dev_, &ici, nullptr, &r.img), TextureHandle{});

    VkMemoryRequirements req{};
    vkGetImageMemoryRequirements(dev_, r.img, &req);

    const uint32_t mem_type = find_mem_type(req.memoryTypeBits, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
    if (mem_type == UINT32_MAX) {
        vkDestroyImage(dev_, r.img, nullptr);
        return {};
    }
    VkMemoryAllocateInfo mai{};
    mai.sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO;
    mai.allocationSize = req.size;
    mai.memoryTypeIndex = mem_type;
    if (vkAllocateMemory(dev_, &mai, nullptr, &r.mem) != VK_SUCCESS ||
        vkBindImageMemory(dev_, r.img, r.mem, 0) != VK_SUCCESS) {
        last_error_ = "[ae::gfx] Failed to allocate/bind image memory for " + r.name;
        if (r.mem) vkFreeMemory(dev_, r.mem, nullptr);
        vkDestroyImage(dev_, r.img, nullptr);
        return {};
    }
    r.alloc_bytes = req.size;

    VkImageViewCreateInfo ivci{};
    ivci.sType = VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO;
    ivci.image = r.img;
    ivci.viewType = VK_IMAGE_VIEW_TYPE_2D;
    ivci.format = r.vk_fmt;
    ivci.subresourceRange.aspectMask = r.aspect;
    ivci.subresourceRange.baseMipLevel = 0;
    ivci.subresourceRange.levelCount = r.mips;
    ivci.subresourceRange.baseArrayLayer = 0;
    ivci.subresourceRange.layerCount = 1;
    if (vkCreateImageView(dev_, &ivci, nullptr, &r.view) != VK_SUCCESS) {
        last_error_ = "[ae::gfx] vkCreateImageView failed for " + r.name;
        vkFreeMemory(dev_, r.mem, nullptr);
        vkDestroyImage(dev_, r.img, nullptr);
        return {};
    }

    if (r.mips > 1) {
        r.mip_views.resize(r.mips, VK_NULL_HANDLE);
        for (uint32_t m = 0; m < r.mips; ++m) {
            ivci.subresourceRange.baseMipLevel = m;
            ivci.subresourceRange.levelCount = 1;
            if (vkCreateImageView(dev_, &ivci, nullptr, &r.mip_views[m]) != VK_SUCCESS) {
                last_error_ = "[ae::gfx] vkCreateImageView(mip) failed for " + r.name;
                for (auto v : r.mip_views) if (v) vkDestroyImageView(dev_, v, nullptr);
                vkDestroyImageView(dev_, r.view, nullptr);
                vkFreeMemory(dev_, r.mem, nullptr);
                vkDestroyImage(dev_, r.img, nullptr);
                return {};
            }
        }
    }

    textures_.push_back(std::move(r));
    return {static_cast<uint32_t>(textures_.size() - 1)};
}

void VulkanBackend::destroy_texture(TextureHandle h) {
    if (!h || h.id >= textures_.size()) return;
    auto& r = textures_[h.id];
    for (auto v : r.mip_views) {
        if (v) vkDestroyImageView(dev_, v, nullptr);
    }
    r.mip_views.clear();
    if (r.view) { vkDestroyImageView(dev_, r.view, nullptr); r.view = VK_NULL_HANDLE; }
    if (r.img)  { vkDestroyImage(dev_, r.img, nullptr); r.img = VK_NULL_HANDLE; }
    if (r.mem)  { vkFreeMemory(dev_, r.mem, nullptr); r.mem = VK_NULL_HANDLE; }
    r.alloc_bytes = 0;
}

VramBreakdown VulkanBackend::vram_breakdown() const noexcept {
    VramBreakdown b{};
    auto add = [&](uint8_t bucket, uint64_t bytes) {
        b.total_bytes += bytes;
        switch (bucket) {
            case 0: b.geometry_bytes += bytes; break;
            case 1: b.targets_bytes  += bytes; break;
            case 2: b.hiz_bytes      += bytes; break;
            case 3: b.staging_bytes  += bytes; break;
            default: b.misc_bytes    += bytes; break;
        }
    };
    for (size_t i = 1; i < buffers_.size(); ++i)  add(buffers_[i].vram_bucket, buffers_[i].size);
    for (size_t i = 1; i < textures_.size(); ++i) add(textures_[i].vram_bucket, textures_[i].alloc_bytes);
    return b;
}

void VulkanBackend::upload_buffer(BufferHandle h, const void* data, uint64_t bytes) {
    if (bytes == 0) return;
    auto& dst = get_buffer(h);
    if (dst.mapped) {
        std::memcpy(dst.mapped, data, bytes);
        return;
    }
    auto stg = create_buffer({"upload_stg", bytes, BufferUsage::TransferSrc, MemoryHint::HostShared}, 3);
    std::memcpy(get_buffer(stg).mapped, data, bytes);
    VkCommandBuffer cmd = begin_one_shot();
    VkBufferCopy cpy{0, 0, bytes};
    vkCmdCopyBuffer(cmd, get_buffer(stg).buf, dst.buf, 1, &cpy);
    end_one_shot(cmd);
    destroy_buffer(stg);
}

bool VulkanBackend::create_and_upload_lights(const void* lights_data, uint32_t light_count,
                                             uint64_t light_stride_bytes,
                                             BufferHandle& out_buf, std::string& out_error) {
    out_buf = BufferHandle{};
    out_error.clear();

    // P1-03: Enforce MAX_LIGHTS (128) BEFORE any GPU buffer creation or upload!
    const LightBudgetCheck chk = validate_light_budget(light_count);
    if (!chk.ok) {
        out_error = chk.error;
        return false;
    }
    if (light_count > 0 && (!lights_data || light_stride_bytes == 0)) {
        out_error = "Invalid light buffer data or stride";
        return false;
    }
    if (dev_ == VK_NULL_HANDLE) {
        out_error = "Vulkan device not initialized";
        return false;
    }

    const uint64_t byte_size = std::max<uint64_t>(light_stride_bytes, static_cast<uint64_t>(light_count) * light_stride_bytes);
    out_buf = create_buffer({"lg", byte_size, BufferUsage::Storage | BufferUsage::TransferDst, MemoryHint::DeviceLocal}, 0);
    if (light_count > 0) {
        upload_buffer(out_buf, lights_data, static_cast<uint64_t>(light_count) * light_stride_bytes);
    }
    return true;
}

void VulkanBackend::readback_buffer(BufferHandle src_buf, void* dst, uint64_t bytes) {
    if (bytes == 0) return;
    auto& src = get_buffer(src_buf);
    if (src.mapped) {
        std::memcpy(dst, src.mapped, bytes);
        return;
    }
    auto stg = create_buffer({"readback_stg", bytes, BufferUsage::TransferDst, MemoryHint::Readback}, 3);
    VkCommandBuffer cmd = begin_one_shot();
    VkBufferCopy cpy{0, 0, bytes};
    vkCmdCopyBuffer(cmd, src.buf, get_buffer(stg).buf, 1, &cpy);
    end_one_shot(cmd);
    std::memcpy(dst, get_buffer(stg).mapped, bytes);
    destroy_buffer(stg);
}

void VulkanBackend::readback_texture(TextureHandle src_tex, void* dst, uint64_t bytes, VkImageLayout current_layout) {
    auto& t = get_texture(src_tex);
    auto stg = create_buffer({"tex_readback_stg", bytes, BufferUsage::TransferDst, MemoryHint::Readback}, 3);
    VkCommandBuffer cmd = begin_one_shot();
    cmd_transition_image(cmd, t.img, current_layout, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
                         VK_PIPELINE_STAGE_ALL_COMMANDS_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT,
                         VK_ACCESS_MEMORY_WRITE_BIT, VK_ACCESS_TRANSFER_READ_BIT, t.aspect, 0, 1);
    VkBufferImageCopy region{};
    region.imageSubresource.aspectMask = t.aspect;
    region.imageSubresource.mipLevel = 0;
    region.imageSubresource.baseArrayLayer = 0;
    region.imageSubresource.layerCount = 1;
    region.imageExtent = {t.w, t.h, 1};
    vkCmdCopyImageToBuffer(cmd, t.img, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, get_buffer(stg).buf, 1, &region);
    cmd_transition_image(cmd, t.img, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, current_layout,
                         VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT,
                         VK_ACCESS_TRANSFER_READ_BIT, VK_ACCESS_MEMORY_READ_BIT | VK_ACCESS_MEMORY_WRITE_BIT,
                         t.aspect, 0, 1);
    end_one_shot(cmd);
    std::memcpy(dst, get_buffer(stg).mapped, bytes);
    destroy_buffer(stg);
}

VkShaderModule VulkanBackend::create_shader_module(const uint32_t* words, size_t word_count) {
    if (dev_ == VK_NULL_HANDLE || !words || word_count == 0u) {
        last_error_ = "[ae::gfx] create_shader_module: invalid device or empty SPIR-V";
        return VK_NULL_HANDLE;
    }
    VkShaderModuleCreateInfo smci{};
    smci.sType = VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO;
    smci.codeSize = word_count * sizeof(uint32_t);
    smci.pCode = words;
    VkShaderModule mod = VK_NULL_HANDLE;
    AE_VK_FAIL_RET(vkCreateShaderModule(dev_, &smci, nullptr, &mod), VK_NULL_HANDLE);
    return mod;
}

VkShaderModule VulkanBackend::load_spv_file(const std::string& path) {
    std::ifstream ifs(path, std::ios::binary | std::ios::ate);
    if (!ifs) {
        last_error_ = "[ae::gfx] Failed to open SPIR-V file: " + path;
        return VK_NULL_HANDLE;
    }
    auto sz = static_cast<size_t>(ifs.tellg());
    if (sz == 0u) {
        last_error_ = "[ae::gfx] Empty SPIR-V file: " + path;
        return VK_NULL_HANDLE;
    }
    ifs.seekg(0);
    std::vector<uint32_t> words((sz + 3) / 4, 0);
    ifs.read(reinterpret_cast<char*>(words.data()), static_cast<std::streamsize>(sz));
    return create_shader_module(words.data(), words.size());
}

VkCommandBuffer VulkanBackend::begin_one_shot() {
    VkCommandBufferAllocateInfo ai{};
    ai.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO;
    ai.commandPool = cmd_pool_;
    ai.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
    ai.commandBufferCount = 1;
    VkCommandBuffer cmd = VK_NULL_HANDLE;
    AE_VK_FAIL_RET(vkAllocateCommandBuffers(dev_, &ai, &cmd), VK_NULL_HANDLE);
    VkCommandBufferBeginInfo bi{};
    bi.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO;
    bi.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
    if (vkBeginCommandBuffer(cmd, &bi) != VK_SUCCESS) {
        last_error_ = "[ae::gfx] vkBeginCommandBuffer failed";
        vkFreeCommandBuffers(dev_, cmd_pool_, 1, &cmd);
        return VK_NULL_HANDLE;
    }
    return cmd;
}

void VulkanBackend::end_one_shot(VkCommandBuffer cmd) {
    if (cmd == VK_NULL_HANDLE) return;
    if (vkEndCommandBuffer(cmd) != VK_SUCCESS) {
        last_error_ = "[ae::gfx] vkEndCommandBuffer failed";
        vkFreeCommandBuffers(dev_, cmd_pool_, 1, &cmd);
        return;
    }
    VkSubmitInfo si{};
    si.sType = VK_STRUCTURE_TYPE_SUBMIT_INFO;
    si.commandBufferCount = 1;
    si.pCommandBuffers = &cmd;
    if (vkQueueSubmit(queue_, 1, &si, VK_NULL_HANDLE) != VK_SUCCESS) {
        last_error_ = "[ae::gfx] vkQueueSubmit(one_shot) failed";
    } else if (vkQueueWaitIdle(queue_) != VK_SUCCESS) {
        last_error_ = "[ae::gfx] vkQueueWaitIdle(one_shot) failed";
    }
    vkFreeCommandBuffers(dev_, cmd_pool_, 1, &cmd);
}

void VulkanBackend::wait_idle() {
    if (dev_) vkDeviceWaitIdle(dev_);
}

void VulkanBackend::cmd_transition_image(
    VkCommandBuffer cmd, VkImage img,
    VkImageLayout old_l, VkImageLayout new_l,
    VkPipelineStageFlags src_stage, VkPipelineStageFlags dst_stage,
    VkAccessFlags src_access, VkAccessFlags dst_access,
    VkImageAspectFlags aspect,
    uint32_t base_mip, uint32_t mip_count) {
    VkImageMemoryBarrier b{};
    b.sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER;
    b.oldLayout = old_l;
    b.newLayout = new_l;
    b.srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
    b.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
    b.image = img;
    b.subresourceRange.aspectMask = aspect;
    b.subresourceRange.baseMipLevel = base_mip;
    b.subresourceRange.levelCount = mip_count;
    b.subresourceRange.baseArrayLayer = 0;
    b.subresourceRange.layerCount = 1;
    b.srcAccessMask = src_access;
    b.dstAccessMask = dst_access;
    vkCmdPipelineBarrier(cmd, src_stage, dst_stage, 0, 0, nullptr, 0, nullptr, 1, &b);
}

void VulkanBackend::cmd_buffer_barrier(
    VkCommandBuffer cmd, VkBuffer buf,
    VkPipelineStageFlags src_stage, VkPipelineStageFlags dst_stage,
    VkAccessFlags src_access, VkAccessFlags dst_access) {
    VkBufferMemoryBarrier b{};
    b.sType = VK_STRUCTURE_TYPE_BUFFER_MEMORY_BARRIER;
    b.srcAccessMask = src_access;
    b.dstAccessMask = dst_access;
    b.srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
    b.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
    b.buffer = buf;
    b.offset = 0;
    b.size = VK_WHOLE_SIZE;
    vkCmdPipelineBarrier(cmd, src_stage, dst_stage, 0, 0, nullptr, 1, &b, 0, nullptr);
}

} // namespace ae::gfx
