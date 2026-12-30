// engine/modules/gfx/src/t1_rhi.cpp — Single VkDevice (GRAPHICS|COMPUTE|TRANSFER)
// + 64 MiB Slab + O(1) TLSF GPU Memory Suballocator
// + 32-bit Generational Handle Slot Pool (20-bit index + 12-bit generation)
// + Async Staging Transfer Ring (Timeline Semaphore + Deferred GPU Reclamation)
// + Bindless Descriptor Indexing up to 16,384 textures (PARTIALLY_BOUND + UPDATE_AFTER_BIND)
// + Optional VK_KHR_swapchain + Per-Frame Fence & Ring Command Buffers (0 vkDeviceWaitIdle in loop)
// + On-Demand Offscreen Readback + Vulkan Validation Layer Diagnostics.

#include "ae/gfx/t1_rhi.hpp"
#include "ae/gfx/rhi_vulkan.hpp"

#include <algorithm>
#include <bit>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <sstream>
#include <unordered_set>

#if defined(__linux__) || defined(__APPLE__)
#include <unistd.h>
#endif

namespace ae::gfx {

namespace {

std::string vk_err_str(VkResult r) {
    return "VkResult(" + std::to_string(static_cast<int>(r)) + ")";
}

bool has_instance_ext(const std::vector<VkExtensionProperties>& exts, const char* name) {
    for (const auto& e : exts) {
        if (std::strcmp(e.extensionName, name) == 0) return true;
    }
    return false;
}

bool has_instance_layer(const std::vector<VkLayerProperties>& layers, const char* name) {
    for (const auto& l : layers) {
        if (std::strcmp(l.layerName, name) == 0) return true;
    }
    return false;
}

bool has_device_ext(const std::vector<VkExtensionProperties>& exts, const char* name) {
    for (const auto& e : exts) {
        if (std::strcmp(e.extensionName, name) == 0) return true;
    }
    return false;
}

uint64_t align_up_u64(uint64_t v, uint64_t a) noexcept {
    return (v + (a - 1u)) & ~(a - 1u);
}

} // namespace

const char* T1VulkanDevice::device_type_to_string(VkPhysicalDeviceType t) noexcept {
    switch (t) {
        case VK_PHYSICAL_DEVICE_TYPE_DISCRETE_GPU:   return "DISCRETE_GPU";
        case VK_PHYSICAL_DEVICE_TYPE_INTEGRATED_GPU: return "INTEGRATED_GPU";
        case VK_PHYSICAL_DEVICE_TYPE_VIRTUAL_GPU:    return "VIRTUAL_GPU";
        case VK_PHYSICAL_DEVICE_TYPE_CPU:            return "CPU";
        default:                                     return "OTHER";
    }
}

bool T1VulkanDevice::is_software_vulkan_device(VkPhysicalDeviceType t, const char* dev_name) noexcept {
    if (t == VK_PHYSICAL_DEVICE_TYPE_CPU) return true;
    if (!dev_name || dev_name[0] == '\0') return false;
    std::string lower;
    for (const char* p = dev_name; *p != '\0'; ++p) {
        const unsigned char ch = static_cast<unsigned char>(*p);
        lower.push_back(static_cast<char>((ch >= 'A' && ch <= 'Z') ? (ch - 'A' + 'a') : ch));
    }
    return lower.find("llvmpipe") != std::string::npos ||
           lower.find("lavapipe") != std::string::npos ||
           lower.find("swiftshader") != std::string::npos;
}

VKAPI_ATTR VkBool32 VKAPI_CALL T1VulkanDevice::debug_callback(
    VkDebugUtilsMessageSeverityFlagBitsEXT severity,
    VkDebugUtilsMessageTypeFlagsEXT /*type*/,
    const VkDebugUtilsMessengerCallbackDataEXT* cb_data,
    void* user_data) {
    auto* self = static_cast<T1VulkanDevice*>(user_data);
    const char* msg = (cb_data && cb_data->pMessage) ? cb_data->pMessage : "(null)";
    if (severity & VK_DEBUG_UTILS_MESSAGE_SEVERITY_ERROR_BIT_EXT) {
        self->val_errors_.fetch_add(1u);
        {
            std::lock_guard<std::mutex> lk(self->val_messages_mutex_);
            if (self->val_messages_.size() < 64u) {
                self->val_messages_.push_back(std::string("[ERROR] ") + msg);
            }
        }
        std::fprintf(stderr, "[ae::gfx::T1 Validation ERROR] %s\n", msg);
    } else if (severity & VK_DEBUG_UTILS_MESSAGE_SEVERITY_WARNING_BIT_EXT) {
        self->val_warnings_.fetch_add(1u);
        {
            std::lock_guard<std::mutex> lk(self->val_messages_mutex_);
            if (self->val_messages_.size() < 64u) {
                self->val_messages_.push_back(std::string("[WARNING] ") + msg);
            }
        }
        std::fprintf(stderr, "[ae::gfx::T1 Validation WARNING] %s\n", msg);
    }
    return VK_FALSE;
}

T1VulkanDevice::~T1VulkanDevice() {
    shutdown();
}

bool T1VulkanDevice::init(const T1DeviceConfig& cfg, std::string& out_error) {
    if (initialized_) return true;
    out_error.clear();
    val_errors_.store(0u);
    val_warnings_.store(0u);
    {
        std::lock_guard<std::mutex> lk(val_messages_mutex_);
        val_messages_.clear();
    }
    stale_handle_rejects_.store(0u);

    ring_config_bytes_        = std::max<uint64_t>(cfg.async_upload_ring_bytes, 1024ull * 1024ull);
    submitted_timeline_       = 0u;
    last_frame_timeline_      = 0u;
    async_uploads_enqueued_   = 0u;
    async_upload_bytes_       = 0u;
    async_batches_submitted_  = 0u;
    async_overflow_chunks_    = 0u;
    deferred_reclaimed_count_ = 0u;
    sync_fence_stall_count_   = 0u;

    // Query available instance layers & extensions only when requested (avoids redundant loader scans on headless runs)
    std::vector<VkLayerProperties> avail_layers;
    std::vector<VkExtensionProperties> avail_exts;
    if (cfg.enable_validation) {
        uint32_t layer_cnt = 0;
        vkEnumerateInstanceLayerProperties(&layer_cnt, nullptr);
        avail_layers.resize(layer_cnt);
        if (layer_cnt > 0) vkEnumerateInstanceLayerProperties(&layer_cnt, avail_layers.data());
    }
    if (cfg.enable_validation || cfg.enable_swapchain || cfg.enable_headless_surface) {
        uint32_t ext_cnt = 0;
        vkEnumerateInstanceExtensionProperties(nullptr, &ext_cnt, nullptr);
        avail_exts.resize(ext_cnt);
        if (ext_cnt > 0) vkEnumerateInstanceExtensionProperties(nullptr, &ext_cnt, avail_exts.data());
    }

    std::vector<const char*> inst_layers;
    std::vector<const char*> inst_exts = cfg.extra_instance_extensions;

    validation_active_ = false;
    if (cfg.enable_validation) {
        if (has_instance_layer(avail_layers, "VK_LAYER_KHRONOS_validation")) {
            inst_layers.push_back("VK_LAYER_KHRONOS_validation");
            validation_active_ = true;
            if (has_instance_ext(avail_exts, VK_EXT_DEBUG_UTILS_EXTENSION_NAME)) {
                inst_exts.push_back(VK_EXT_DEBUG_UTILS_EXTENSION_NAME);
            }
        } else {
            std::fprintf(stderr, "[ae::gfx::T1] Warning: VK_LAYER_KHRONOS_validation requested but not installed.\n");
        }
    }

    if (cfg.enable_swapchain || cfg.enable_headless_surface) {
        if (has_instance_ext(avail_exts, VK_KHR_SURFACE_EXTENSION_NAME)) {
            inst_exts.push_back(VK_KHR_SURFACE_EXTENSION_NAME);
        }
        if (cfg.enable_headless_surface && has_instance_ext(avail_exts, VK_EXT_HEADLESS_SURFACE_EXTENSION_NAME)) {
            inst_exts.push_back(VK_EXT_HEADLESS_SURFACE_EXTENSION_NAME);
            headless_ext_ok_ = true;
        }
    }

    // Deduplicate instance extensions
    std::vector<const char*> unique_inst_exts;
    for (const char* e : inst_exts) {
        bool dup = false;
        for (const char* u : unique_inst_exts) {
            if (std::strcmp(u, e) == 0) { dup = true; break; }
        }
        if (!dup) unique_inst_exts.push_back(e);
    }

    VkApplicationInfo app{};
    app.sType              = VK_STRUCTURE_TYPE_APPLICATION_INFO;
    app.pApplicationName   = cfg.app_name ? cfg.app_name : "reify_t1";
    app.applicationVersion = VK_MAKE_VERSION(1, 0, 0);
    app.pEngineName        = "Reify";
    app.engineVersion      = VK_MAKE_VERSION(1, 0, 0);
    app.apiVersion         = VK_API_VERSION_1_3;

    VkInstanceCreateInfo ici{};
    ici.sType                   = VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO;
    ici.pApplicationInfo        = &app;
    ici.enabledLayerCount       = static_cast<uint32_t>(inst_layers.size());
    ici.ppEnabledLayerNames     = inst_layers.empty() ? nullptr : inst_layers.data();
    ici.enabledExtensionCount   = static_cast<uint32_t>(unique_inst_exts.size());
    ici.ppEnabledExtensionNames = unique_inst_exts.empty() ? nullptr : unique_inst_exts.data();

    VkResult res = vkCreateInstance(&ici, nullptr, &instance_);
    if (res != VK_SUCCESS) {
        out_error = "vkCreateInstance failed: " + vk_err_str(res);
        return false;
    }

    if (validation_active_) {
        auto pfn_create = reinterpret_cast<PFN_vkCreateDebugUtilsMessengerEXT>(
            vkGetInstanceProcAddr(instance_, "vkCreateDebugUtilsMessengerEXT"));
        if (pfn_create) {
            VkDebugUtilsMessengerCreateInfoEXT dci{};
            dci.sType = VK_STRUCTURE_TYPE_DEBUG_UTILS_MESSENGER_CREATE_INFO_EXT;
            dci.messageSeverity = VK_DEBUG_UTILS_MESSAGE_SEVERITY_ERROR_BIT_EXT |
                                  VK_DEBUG_UTILS_MESSAGE_SEVERITY_WARNING_BIT_EXT;
            dci.messageType = VK_DEBUG_UTILS_MESSAGE_TYPE_GENERAL_BIT_EXT |
                              VK_DEBUG_UTILS_MESSAGE_TYPE_VALIDATION_BIT_EXT |
                              VK_DEBUG_UTILS_MESSAGE_TYPE_PERFORMANCE_BIT_EXT;
            dci.pfnUserCallback = &T1VulkanDevice::debug_callback;
            dci.pUserData       = this;
            pfn_create(instance_, &dci, nullptr, &debug_messenger_);
        }
    }

    // Pick hardware GPU preferentially (Discrete > Integrated > Virtual > Other > CPU software raster)
    uint32_t gpu_count = 0;
    res = vkEnumeratePhysicalDevices(instance_, &gpu_count, nullptr);
    if (res != VK_SUCCESS || gpu_count == 0) {
        out_error = "No Vulkan physical devices found";
        shutdown();
        return false;
    }
    std::vector<VkPhysicalDevice> gpus(gpu_count);
    vkEnumeratePhysicalDevices(instance_, &gpu_count, gpus.data());

    auto rank_device = [](const VkPhysicalDeviceProperties& p) -> int {
        if (T1VulkanDevice::is_software_vulkan_device(p.deviceType, p.deviceName)) return 0;
        switch (p.deviceType) {
            case VK_PHYSICAL_DEVICE_TYPE_DISCRETE_GPU:   return 4;
            case VK_PHYSICAL_DEVICE_TYPE_INTEGRATED_GPU: return 3;
            case VK_PHYSICAL_DEVICE_TYPE_VIRTUAL_GPU:    return 2;
            default:                                     return 1;
        }
    };
    phys_ = gpus[0];
    int best_rank = -1;
    for (VkPhysicalDevice g : gpus) {
        VkPhysicalDeviceProperties p{};
        vkGetPhysicalDeviceProperties(g, &p);
        const int r = rank_device(p);
        if (r > best_rank) {
            best_rank = r;
            phys_ = g;
        }
    }

    vkGetPhysicalDeviceProperties(phys_, &props_);
    vkGetPhysicalDeviceMemoryProperties(phys_, &mem_props_);

    // Select single unified queue family supporting GRAPHICS | COMPUTE | TRANSFER
    uint32_t qf_count = 0;
    vkGetPhysicalDeviceQueueFamilyProperties(phys_, &qf_count, nullptr);
    std::vector<VkQueueFamilyProperties> qfs(qf_count);
    vkGetPhysicalDeviceQueueFamilyProperties(phys_, &qf_count, qfs.data());

    bool found_qf = false;
    for (uint32_t i = 0; i < qf_count; ++i) {
        const VkQueueFlags req = VK_QUEUE_GRAPHICS_BIT | VK_QUEUE_COMPUTE_BIT | VK_QUEUE_TRANSFER_BIT;
        if ((qfs[i].queueFlags & req) == req) {
            qfamily_ = i;
            found_qf = true;
            break;
        }
    }
    if (!found_qf) {
        for (uint32_t i = 0; i < qf_count; ++i) {
            if ((qfs[i].queueFlags & (VK_QUEUE_GRAPHICS_BIT | VK_QUEUE_COMPUTE_BIT)) ==
                (VK_QUEUE_GRAPHICS_BIT | VK_QUEUE_COMPUTE_BIT)) {
                qfamily_ = i;
                found_qf = true;
                break;
            }
        }
    }
    if (!found_qf) {
        out_error = "No queue family with GRAPHICS|COMPUTE|TRANSFER";
        shutdown();
        return false;
    }

    // Device extensions: T1 requires ZERO mesh/RT extensions; T2/T3 optionally enable them!
    uint32_t dev_ext_cnt = 0;
    vkEnumerateDeviceExtensionProperties(phys_, nullptr, &dev_ext_cnt, nullptr);
    std::vector<VkExtensionProperties> avail_dev_exts(dev_ext_cnt);
    if (dev_ext_cnt > 0) vkEnumerateDeviceExtensionProperties(phys_, nullptr, &dev_ext_cnt, avail_dev_exts.data());

    std::vector<const char*> dev_exts;
    if ((cfg.enable_swapchain || cfg.enable_headless_surface) &&
        has_device_ext(avail_dev_exts, VK_KHR_SWAPCHAIN_EXTENSION_NAME)) {
        dev_exts.push_back(VK_KHR_SWAPCHAIN_EXTENSION_NAME);
        swapchain_ext_ok_ = true;
    }

    mesh_shader_ok_ = false;
    if (cfg.enable_mesh_shader && has_device_ext(avail_dev_exts, VK_EXT_MESH_SHADER_EXTENSION_NAME)) {
        dev_exts.push_back(VK_EXT_MESH_SHADER_EXTENSION_NAME);
        if (has_device_ext(avail_dev_exts, VK_KHR_SPIRV_1_4_EXTENSION_NAME)) {
            dev_exts.push_back(VK_KHR_SPIRV_1_4_EXTENSION_NAME);
        }
        if (has_device_ext(avail_dev_exts, VK_KHR_SHADER_FLOAT_CONTROLS_EXTENSION_NAME)) {
            dev_exts.push_back(VK_KHR_SHADER_FLOAT_CONTROLS_EXTENSION_NAME);
        }
        mesh_shader_ok_ = true;
    }

    ray_query_ok_ = false;
    if (cfg.enable_ray_query &&
        has_device_ext(avail_dev_exts, VK_KHR_ACCELERATION_STRUCTURE_EXTENSION_NAME) &&
        has_device_ext(avail_dev_exts, VK_KHR_RAY_QUERY_EXTENSION_NAME) &&
        has_device_ext(avail_dev_exts, VK_KHR_DEFERRED_HOST_OPERATIONS_EXTENSION_NAME)) {
        dev_exts.push_back(VK_KHR_ACCELERATION_STRUCTURE_EXTENSION_NAME);
        dev_exts.push_back(VK_KHR_RAY_QUERY_EXTENSION_NAME);
        dev_exts.push_back(VK_KHR_DEFERRED_HOST_OPERATIONS_EXTENSION_NAME);
        ray_query_ok_ = true;
    }

    // Query supported features so we only enable supported flags cleanly
    VkPhysicalDeviceMeshShaderFeaturesEXT sup_mesh{};
    sup_mesh.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_MESH_SHADER_FEATURES_EXT;
    VkPhysicalDeviceRayQueryFeaturesKHR sup_rq{};
    sup_rq.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_RAY_QUERY_FEATURES_KHR;
    VkPhysicalDeviceAccelerationStructureFeaturesKHR sup_as{};
    sup_as.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_ACCELERATION_STRUCTURE_FEATURES_KHR;
    VkPhysicalDeviceVulkan13Features sup13{};
    sup13.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_3_FEATURES;
    VkPhysicalDeviceVulkan12Features sup12{};
    sup12.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_2_FEATURES;
    sup12.pNext = &sup13;
    void** tail_sup = &sup13.pNext;
    if (mesh_shader_ok_) { *tail_sup = &sup_mesh; tail_sup = &sup_mesh.pNext; }
    if (ray_query_ok_)   { *tail_sup = &sup_as;   tail_sup = &sup_as.pNext;
                           *tail_sup = &sup_rq;   tail_sup = &sup_rq.pNext; }

    VkPhysicalDeviceFeatures2 sup2{};
    sup2.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2;
    sup2.pNext = &sup12;
    vkGetPhysicalDeviceFeatures2(phys_, &sup2);

    if (mesh_shader_ok_ && (!sup_mesh.taskShader || !sup_mesh.meshShader)) {
        mesh_shader_ok_ = false;
    }
    if (ray_query_ok_ && (!sup_as.accelerationStructure || !sup_rq.rayQuery || !sup12.bufferDeviceAddress)) {
        ray_query_ok_ = false;
    }

    VkPhysicalDeviceMeshShaderFeaturesEXT feat_mesh{};
    feat_mesh.sType      = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_MESH_SHADER_FEATURES_EXT;
    feat_mesh.taskShader = VK_TRUE;
    feat_mesh.meshShader = VK_TRUE;

    VkPhysicalDeviceAccelerationStructureFeaturesKHR feat_as{};
    feat_as.sType                 = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_ACCELERATION_STRUCTURE_FEATURES_KHR;
    feat_as.accelerationStructure = VK_TRUE;

    VkPhysicalDeviceRayQueryFeaturesKHR feat_rq{};
    feat_rq.sType    = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_RAY_QUERY_FEATURES_KHR;
    feat_rq.rayQuery = VK_TRUE;

    VkPhysicalDeviceVulkan13Features feat13{};
    feat13.sType               = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_3_FEATURES;
    feat13.synchronization2    = sup13.synchronization2;
    feat13.subgroupSizeControl = sup13.subgroupSizeControl;
    feat13.maintenance4        = sup13.maintenance4;

    VkPhysicalDeviceVulkan12Features feat12{};
    feat12.sType                                         = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_2_FEATURES;
    feat12.pNext                                         = &feat13;
    feat12.scalarBlockLayout                             = sup12.scalarBlockLayout;
    feat12.descriptorIndexing                            = sup12.descriptorIndexing;
    feat12.shaderSampledImageArrayNonUniformIndexing     = sup12.shaderSampledImageArrayNonUniformIndexing;
    feat12.descriptorBindingPartiallyBound               = sup12.descriptorBindingPartiallyBound;
    feat12.descriptorBindingSampledImageUpdateAfterBind  = sup12.descriptorBindingSampledImageUpdateAfterBind;
    feat12.descriptorBindingUpdateUnusedWhilePending     = sup12.descriptorBindingUpdateUnusedWhilePending;
    feat12.runtimeDescriptorArray                        = sup12.runtimeDescriptorArray;
    feat12.drawIndirectCount                             = sup12.drawIndirectCount;
    feat12.timelineSemaphore                             = sup12.timelineSemaphore;
    feat12.bufferDeviceAddress                           = (ray_query_ok_ && sup12.bufferDeviceAddress) ? VK_TRUE : VK_FALSE;

    timeline_sem_ok_ = (feat12.timelineSemaphore == VK_TRUE);
    draw_indirect_count_ok_ = (feat12.drawIndirectCount == VK_TRUE);
    bindless_uab_ok_ = (feat12.descriptorIndexing == VK_TRUE &&
                        feat12.shaderSampledImageArrayNonUniformIndexing == VK_TRUE &&
                        feat12.descriptorBindingPartiallyBound == VK_TRUE &&
                        feat12.descriptorBindingSampledImageUpdateAfterBind == VK_TRUE &&
                        feat12.runtimeDescriptorArray == VK_TRUE);
    bindless_update_unused_ok_ = (feat12.descriptorBindingUpdateUnusedWhilePending == VK_TRUE);

    void** tail_feat = &feat13.pNext;
    if (mesh_shader_ok_) { *tail_feat = &feat_mesh; tail_feat = &feat_mesh.pNext; }
    if (ray_query_ok_)   { *tail_feat = &feat_as;   tail_feat = &feat_as.pNext;
                           *tail_feat = &feat_rq;   tail_feat = &feat_rq.pNext; }

    VkPhysicalDeviceFeatures2 feat2{};
    feat2.sType                             = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2;
    feat2.features.multiDrawIndirect        = sup2.features.multiDrawIndirect;
    feat2.features.depthBiasClamp           = sup2.features.depthBiasClamp;
    feat2.features.fragmentStoresAndAtomics = sup2.features.fragmentStoresAndAtomics;
    feat2.features.shaderClipDistance       = sup2.features.shaderClipDistance;
    feat2.features.shaderInt64              = (ray_query_ok_ && sup2.features.shaderInt64) ? VK_TRUE : VK_FALSE;
    feat2.pNext                             = &feat12;
    frag_stores_atomics_ok_                 = (feat2.features.fragmentStoresAndAtomics == VK_TRUE);

    // Query descriptor indexing & acceleration structure properties for safe bindless clamping
    VkPhysicalDeviceDescriptorIndexingProperties di_props{};
    di_props.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_DESCRIPTOR_INDEXING_PROPERTIES;
    VkPhysicalDeviceAccelerationStructurePropertiesKHR as_props{};
    as_props.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_ACCELERATION_STRUCTURE_PROPERTIES_KHR;
    if (ray_query_ok_) {
        di_props.pNext = &as_props;
    }
    VkPhysicalDeviceProperties2 p2{};
    p2.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2;
    p2.pNext = &di_props;
    vkGetPhysicalDeviceProperties2(phys_, &p2);

    if (ray_query_ok_) {
        min_as_scratch_align_ = std::max(as_props.minAccelerationStructureScratchOffsetAlignment, 128u);
    }

    // Clamp bindless texture cap safely against hardware maxDescriptorSetSampledImages / UAB limits
    // while reserving 64 descriptors of headroom for non-bindless sampled images in the same set/stage.
    {
        const uint32_t non_uab_lim = std::min(props_.limits.maxDescriptorSetSampledImages,
                                              props_.limits.maxPerStageDescriptorSampledImages);
        const uint32_t uab_lim = std::min(di_props.maxDescriptorSetUpdateAfterBindSampledImages,
                                          di_props.maxPerStageDescriptorUpdateAfterBindSampledImages);
        const uint32_t hw_lim = (bindless_uab_ok_ && uab_lim > 0u) ? uab_lim : non_uab_lim;
        const uint32_t usable = (hw_lim > 64u) ? (hw_lim - 64u) : hw_lim;
        max_bindless_textures_ = std::max(1u, std::min(usable, T1_MAX_BINDLESS_TEXTURES));
    }

    float qprio = 1.0f;
    VkDeviceQueueCreateInfo qci{};
    qci.sType            = VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO;
    qci.queueFamilyIndex = qfamily_;
    qci.queueCount       = 1;
    qci.pQueuePriorities = &qprio;

    VkDeviceCreateInfo dci{};
    dci.sType                   = VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO;
    dci.pNext                   = &feat2;
    dci.queueCreateInfoCount    = 1;
    dci.pQueueCreateInfos       = &qci;
    dci.enabledExtensionCount   = static_cast<uint32_t>(dev_exts.size());
    dci.ppEnabledExtensionNames = dev_exts.empty() ? nullptr : dev_exts.data();

    res = vkCreateDevice(phys_, &dci, nullptr, &dev_);
    if (res != VK_SUCCESS) {
        out_error = "vkCreateDevice failed: " + vk_err_str(res);
        shutdown();
        return false;
    }

    vkGetDeviceQueue(dev_, qfamily_, 0, &queue_);

    // Initialize 64 MiB Slab + O(1) TLSF GPU memory suballocator
    suballocator_.init(dev_, mem_props_, props_.limits.bufferImageGranularity,
                       ray_query_ok_, cfg.gpu_slab_size_bytes);

    if (draw_indirect_count_ok_) {
        pfn_cmd_draw_indexed_indirect_count_ = reinterpret_cast<PFN_vkCmdDrawIndexedIndirectCount>(
            vkGetDeviceProcAddr(dev_, "vkCmdDrawIndexedIndirectCount"));
        if (!pfn_cmd_draw_indexed_indirect_count_) {
            draw_indirect_count_ok_ = false;
        }
    }
    if (mesh_shader_ok_) {
        pfn_cmd_draw_mesh_tasks_indirect_ = reinterpret_cast<PFN_vkCmdDrawMeshTasksIndirectEXT>(
            vkGetDeviceProcAddr(dev_, "vkCmdDrawMeshTasksIndirectEXT"));
        if (!pfn_cmd_draw_mesh_tasks_indirect_) mesh_shader_ok_ = false;
    }
    if (ray_query_ok_) {
        pfn_get_bda_ = reinterpret_cast<PFN_vkGetBufferDeviceAddress>(
            vkGetDeviceProcAddr(dev_, "vkGetBufferDeviceAddress"));
        pfn_create_as_ = reinterpret_cast<PFN_vkCreateAccelerationStructureKHR>(
            vkGetDeviceProcAddr(dev_, "vkCreateAccelerationStructureKHR"));
        pfn_destroy_as_ = reinterpret_cast<PFN_vkDestroyAccelerationStructureKHR>(
            vkGetDeviceProcAddr(dev_, "vkDestroyAccelerationStructureKHR"));
        pfn_get_as_build_sizes_ = reinterpret_cast<PFN_vkGetAccelerationStructureBuildSizesKHR>(
            vkGetDeviceProcAddr(dev_, "vkGetAccelerationStructureBuildSizesKHR"));
        pfn_cmd_build_as_ = reinterpret_cast<PFN_vkCmdBuildAccelerationStructuresKHR>(
            vkGetDeviceProcAddr(dev_, "vkCmdBuildAccelerationStructuresKHR"));
        pfn_get_as_address_ = reinterpret_cast<PFN_vkGetAccelerationStructureDeviceAddressKHR>(
            vkGetDeviceProcAddr(dev_, "vkGetAccelerationStructureDeviceAddressKHR"));
        if (!pfn_get_bda_ || !pfn_create_as_ || !pfn_destroy_as_ ||
            !pfn_get_as_build_sizes_ || !pfn_cmd_build_as_ || !pfn_get_as_address_) {
            ray_query_ok_ = false;
        }
    }

    // Setup-only command pool
    VkCommandPoolCreateInfo spci{};
    spci.sType            = VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO;
    spci.flags            = VK_COMMAND_POOL_CREATE_TRANSIENT_BIT | VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT;
    spci.queueFamilyIndex = qfamily_;
    res = vkCreateCommandPool(dev_, &spci, nullptr, &setup_pool_);
    if (res != VK_SUCCESS) {
        out_error = "vkCreateCommandPool(setup) failed: " + vk_err_str(res);
        shutdown();
        return false;
    }

    // Async transfer ring command pool + Vulkan 1.2 Timeline Semaphore
    res = vkCreateCommandPool(dev_, &spci, nullptr, &transfer_pool_);
    if (res != VK_SUCCESS) {
        out_error = "vkCreateCommandPool(transfer) failed: " + vk_err_str(res);
        shutdown();
        return false;
    }
    if (timeline_sem_ok_) {
        VkSemaphoreTypeCreateInfo stci{};
        stci.sType         = VK_STRUCTURE_TYPE_SEMAPHORE_TYPE_CREATE_INFO;
        stci.semaphoreType = VK_SEMAPHORE_TYPE_TIMELINE;
        stci.initialValue  = 0u;
        VkSemaphoreCreateInfo sci{};
        sci.sType = VK_STRUCTURE_TYPE_SEMAPHORE_CREATE_INFO;
        sci.pNext = &stci;
        res = vkCreateSemaphore(dev_, &sci, nullptr, &timeline_sem_);
        if (res != VK_SUCCESS) {
            out_error = "vkCreateSemaphore(timeline) failed: " + vk_err_str(res);
            shutdown();
            return false;
        }
    }

    // Per-frame ring synchronization slots (command pool + command buffer + fence + semaphores + timestamp pool)
    const uint32_t ring_n = std::clamp(cfg.frames_in_flight, 2u, 4u);
    slots_.resize(ring_n);
    for (uint32_t i = 0; i < ring_n; ++i) {
        auto& s = slots_[i];
        VkCommandPoolCreateInfo cpci{};
        cpci.sType            = VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO;
        cpci.flags            = VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT;
        cpci.queueFamilyIndex = qfamily_;
        if (vkCreateCommandPool(dev_, &cpci, nullptr, &s.cmd_pool) != VK_SUCCESS) {
            out_error = "vkCreateCommandPool(slot) failed";
            shutdown();
            return false;
        }
        VkCommandBufferAllocateInfo cbai{};
        cbai.sType              = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO;
        cbai.commandPool        = s.cmd_pool;
        cbai.level              = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
        cbai.commandBufferCount = 1;
        if (vkAllocateCommandBuffers(dev_, &cbai, &s.cmd) != VK_SUCCESS) {
            out_error = "vkAllocateCommandBuffers(slot) failed";
            shutdown();
            return false;
        }
        VkFenceCreateInfo fci{};
        fci.sType = VK_STRUCTURE_TYPE_FENCE_CREATE_INFO;
        fci.flags = VK_FENCE_CREATE_SIGNALED_BIT;
        if (vkCreateFence(dev_, &fci, nullptr, &s.in_flight) != VK_SUCCESS) {
            out_error = "vkCreateFence(slot) failed";
            shutdown();
            return false;
        }
        VkSemaphoreCreateInfo sci{};
        sci.sType = VK_STRUCTURE_TYPE_SEMAPHORE_CREATE_INFO;
        if (vkCreateSemaphore(dev_, &sci, nullptr, &s.image_available) != VK_SUCCESS ||
            vkCreateSemaphore(dev_, &sci, nullptr, &s.render_finished) != VK_SUCCESS) {
            out_error = "vkCreateSemaphore(slot) failed";
            shutdown();
            return false;
        }
        VkQueryPoolCreateInfo qpci{};
        qpci.sType      = VK_STRUCTURE_TYPE_QUERY_POOL_CREATE_INFO;
        qpci.queryType  = VK_QUERY_TYPE_TIMESTAMP;
        qpci.queryCount = kMaxTimestampQueries;
        if (vkCreateQueryPool(dev_, &qpci, nullptr, &s.timestamp_pool) != VK_SUCCESS) {
            out_error = "vkCreateQueryPool(slot) failed";
            shutdown();
            return false;
        }
    }

    // Ensure persistent VkPipelineCache directory exists (also ensures $HOME/.cache exists
    // for driver shader caches even under isolated clean HOME test environments).
    pipe_cache_path_.clear();
    pipe_cache_loaded_bytes_ = 0u;
    std::vector<uint8_t> cached_pipe_data;
    {
        namespace fs = std::filesystem;
        std::error_code ec;
        fs::path cache_dir;
        if (const char* xdg = std::getenv("XDG_CACHE_HOME"); xdg && xdg[0] != '\0') {
            cache_dir = fs::path(xdg) / "reify";
        } else if (const char* home = std::getenv("HOME"); home && home[0] != '\0') {
            cache_dir = fs::path(home) / ".cache" / "reify";
        }
        if (!cache_dir.empty()) {
            fs::create_directories(cache_dir, ec);
            if (!ec) {
                char fn[128];
                std::snprintf(fn, sizeof(fn), "vk_pipe_cache_%04x_%04x_%08x.bin",
                              props_.vendorID, props_.deviceID, props_.driverVersion);
                const fs::path cp = cache_dir / fn;
                pipe_cache_path_ = cp.string();
                std::ifstream ifs(cp, std::ios::binary | std::ios::ate);
                if (ifs.good()) {
                    const std::streamoff sz = ifs.tellg();
                    if (sz > 0 && sz <= (64 * 1024 * 1024)) {
                        cached_pipe_data.resize(static_cast<size_t>(sz));
                        ifs.seekg(0, std::ios::beg);
                        if (!ifs.read(reinterpret_cast<char*>(cached_pipe_data.data()), sz)) {
                            cached_pipe_data.clear();
                        }
                    }
                }
            }
        }
    }

    VkPipelineCacheCreateInfo pcci{};
    pcci.sType           = VK_STRUCTURE_TYPE_PIPELINE_CACHE_CREATE_INFO;
    pcci.initialDataSize = cached_pipe_data.size();
    pcci.pInitialData    = cached_pipe_data.empty() ? nullptr : cached_pipe_data.data();
    if (vkCreatePipelineCache(dev_, &pcci, nullptr, &pipe_cache_) != VK_SUCCESS) {
        pcci.initialDataSize = 0u;
        pcci.pInitialData    = nullptr;
        vkCreatePipelineCache(dev_, &pcci, nullptr, &pipe_cache_);
    } else {
        pipe_cache_loaded_bytes_ = cached_pipe_data.size();
    }

    VkSamplerCreateInfo sam{};
    sam.sType        = VK_STRUCTURE_TYPE_SAMPLER_CREATE_INFO;
    sam.magFilter    = VK_FILTER_NEAREST;
    sam.minFilter    = VK_FILTER_NEAREST;
    sam.mipmapMode   = VK_SAMPLER_MIPMAP_MODE_NEAREST;
    sam.addressModeU = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE;
    sam.addressModeV = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE;
    sam.addressModeW = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE;
    sam.maxLod       = 16.0f;
    vkCreateSampler(dev_, &sam, nullptr, &nearest_sampler_);

    sam.magFilter    = VK_FILTER_LINEAR;
    sam.minFilter    = VK_FILTER_LINEAR;
    sam.mipmapMode   = VK_SAMPLER_MIPMAP_MODE_LINEAR;
    sam.addressModeU = VK_SAMPLER_ADDRESS_MODE_REPEAT;
    sam.addressModeV = VK_SAMPLER_ADDRESS_MODE_REPEAT;
    vkCreateSampler(dev_, &sam, nullptr, &linear_sampler_);

    sam.addressModeU = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE;
    sam.addressModeV = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE;
    sam.addressModeW = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE;
    vkCreateSampler(dev_, &sam, nullptr, &clamp_linear_sampler_);

    sam.magFilter    = VK_FILTER_NEAREST;
    sam.minFilter    = VK_FILTER_NEAREST;
    sam.mipmapMode   = VK_SAMPLER_MIPMAP_MODE_NEAREST;
    sam.addressModeU = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_BORDER;
    sam.addressModeV = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_BORDER;
    sam.addressModeW = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_BORDER;
    sam.borderColor  = VK_BORDER_COLOR_FLOAT_OPAQUE_WHITE;
    vkCreateSampler(dev_, &sam, nullptr, &shadow_sampler_);

    caps_.device_name         = props_.deviceName;
    caps_.backend_name        = ray_query_ok_ ? "Vulkan-T3-HybridRT"
                                              : (mesh_shader_ok_ ? "Vulkan-T2-MeshletVisBuf"
                                                                 : "Vulkan-T1-IndexedRaster");
    caps_.api_major           = VK_API_VERSION_MAJOR(props_.apiVersion);
    caps_.api_minor           = VK_API_VERSION_MINOR(props_.apiVersion);
    caps_.api_patch           = VK_API_VERSION_PATCH(props_.apiVersion);
    caps_.mesh_shaders        = mesh_shader_ok_;
    caps_.max_lights_per_tile = 128u;
    caps_.timestamp_period_ns = props_.limits.timestampPeriod;

    initialized_ = true;
    return true;
}

void T1VulkanDevice::shutdown() {
    if (dev_) {
        vkDeviceWaitIdle(dev_);
    }
    destroy_swapchain();

    // Discard unsubmitted pending uploads and drain all deferred/in-flight resources
    pending_uploads_.clear();
    for (auto& ov : pending_overflows_) {
        destroy_buffer_now(ov.buf, ov.suballoc);
    }
    pending_overflows_.clear();
    for (auto& ov : in_flight_overflows_) {
        destroy_buffer_now(ov.buf, ov.suballoc);
    }
    in_flight_overflows_.clear();
    in_flight_batches_.clear();

    for (auto& s : slots_) {
        for (auto& ov : s.attached_overflows) {
            destroy_buffer_now(ov.buf, ov.suballoc);
        }
        s.attached_overflows.clear();
        s.attached_buf_slots.clear();
        s.attached_tex_slots.clear();
        s.has_attached_uploads = false;
    }

    for (auto& db : deferred_buffers_) {
        destroy_buffer_now(db.buf, db.suballoc);
    }
    deferred_buffers_.clear();
    for (auto& dt : deferred_textures_) {
        destroy_texture_now(dt.img, dt.view, dt.layer_views, dt.mip_views, dt.suballoc);
    }
    deferred_textures_.clear();

    // Destroy all live generational texture and buffer slots
    for (uint32_t i = 1u; i < static_cast<uint32_t>(textures_.size()); ++i) {
        if (textures_[i].alive) {
            auto& r = textures_[i].res;
            destroy_texture_now(r.img, r.view, r.layer_views, r.mip_views, r.suballoc);
            textures_[i].res   = {};
            textures_[i].alive = false;
        }
    }
    textures_.resize(1);
    texture_free_list_.clear();
    texture_active_count_ = 0u;

    for (uint32_t i = 1u; i < static_cast<uint32_t>(buffers_.size()); ++i) {
        if (buffers_[i].alive) {
            auto& r = buffers_[i].res;
            destroy_buffer_now(r.buf, r.suballoc);
            buffers_[i].res   = {};
            buffers_[i].alive = false;
        }
    }
    buffers_.resize(1);
    buffer_free_list_.clear();
    buffer_active_count_ = 0u;

    // Destroy persistent async upload staging ring
    if (ring_buf_ != VK_NULL_HANDLE) {
        destroy_buffer_now(ring_buf_, ring_suballoc_);
        ring_buf_         = VK_NULL_HANDLE;
        ring_size_        = 0u;
        ring_write_pos_   = 0u;
        ring_flushed_pos_ = 0u;
        ring_read_pos_    = 0u;
    }

    // Free all 64 MiB GPU slabs
    suballocator_.shutdown();

    for (auto& s : slots_) {
        if (s.timestamp_pool)  vkDestroyQueryPool(dev_, s.timestamp_pool, nullptr);
        if (s.render_finished) vkDestroySemaphore(dev_, s.render_finished, nullptr);
        if (s.image_available) vkDestroySemaphore(dev_, s.image_available, nullptr);
        if (s.in_flight)       vkDestroyFence(dev_, s.in_flight, nullptr);
        if (s.cmd_pool)        vkDestroyCommandPool(dev_, s.cmd_pool, nullptr);
    }
    slots_.clear();
    transfer_cmds_.clear();

    if (timeline_sem_)         { vkDestroySemaphore(dev_, timeline_sem_, nullptr);         timeline_sem_         = VK_NULL_HANDLE; }
    if (transfer_pool_)        { vkDestroyCommandPool(dev_, transfer_pool_, nullptr);      transfer_pool_        = VK_NULL_HANDLE; }
    if (shadow_sampler_)       { vkDestroySampler(dev_, shadow_sampler_, nullptr);         shadow_sampler_       = VK_NULL_HANDLE; }
    if (clamp_linear_sampler_) { vkDestroySampler(dev_, clamp_linear_sampler_, nullptr);   clamp_linear_sampler_ = VK_NULL_HANDLE; }
    if (linear_sampler_)       { vkDestroySampler(dev_, linear_sampler_, nullptr);         linear_sampler_       = VK_NULL_HANDLE; }
    if (nearest_sampler_)      { vkDestroySampler(dev_, nearest_sampler_, nullptr);        nearest_sampler_      = VK_NULL_HANDLE; }
    if (pipe_cache_) {
        if (!pipe_cache_path_.empty() && dev_) {
            size_t cache_sz = 0u;
            if (vkGetPipelineCacheData(dev_, pipe_cache_, &cache_sz, nullptr) == VK_SUCCESS &&
                cache_sz > 0u && cache_sz <= (64u * 1024u * 1024u) &&
                (pipe_cache_loaded_bytes_ == 0u || cache_sz > pipe_cache_loaded_bytes_)) {
                std::vector<uint8_t> blob(cache_sz);
                if (vkGetPipelineCacheData(dev_, pipe_cache_, &cache_sz, blob.data()) == VK_SUCCESS && cache_sz > 0u) {
                    namespace fs = std::filesystem;
                    std::error_code ec;
#if defined(__linux__) || defined(__APPLE__)
                    const long pid_v = static_cast<long>(::getpid());
#else
                    const long pid_v = 0L;
#endif
                    const std::string tmp_path = pipe_cache_path_ + ".tmp." + std::to_string(pid_v);
                    std::ofstream ofs(tmp_path, std::ios::binary | std::ios::trunc);
                    if (ofs.good() && ofs.write(reinterpret_cast<const char*>(blob.data()),
                                                static_cast<std::streamsize>(cache_sz)).good()) {
                        ofs.close();
                        fs::rename(tmp_path, pipe_cache_path_, ec);
                        if (ec) fs::remove(tmp_path, ec);
                    } else {
                        ofs.close();
                        fs::remove(tmp_path, ec);
                    }
                }
            }
        }
        vkDestroyPipelineCache(dev_, pipe_cache_, nullptr);
        pipe_cache_ = VK_NULL_HANDLE;
    }
    pipe_cache_path_.clear();
    pipe_cache_loaded_bytes_ = 0u;
    if (setup_pool_)           { vkDestroyCommandPool(dev_, setup_pool_, nullptr);         setup_pool_           = VK_NULL_HANDLE; }
    if (dev_)                  { vkDestroyDevice(dev_, nullptr);                           dev_                  = VK_NULL_HANDLE; }

    if (debug_messenger_ && instance_) {
        auto pfn_destroy = reinterpret_cast<PFN_vkDestroyDebugUtilsMessengerEXT>(
            vkGetInstanceProcAddr(instance_, "vkDestroyDebugUtilsMessengerEXT"));
        if (pfn_destroy) pfn_destroy(instance_, debug_messenger_, nullptr);
        debug_messenger_ = VK_NULL_HANDLE;
    }
    if (instance_) {
        vkDestroyInstance(instance_, nullptr);
        instance_ = VK_NULL_HANDLE;
    }
    initialized_ = false;
}

bool T1VulkanDevice::init_swapchain(VkSurfaceKHR external_surface, uint32_t width, uint32_t height,
                                    std::string& out_error) {
    if (!initialized_ || !swapchain_ext_ok_ || external_surface == VK_NULL_HANDLE) {
        out_error = "Swapchain extension not enabled or surface is null";
        return false;
    }
    vkDeviceWaitIdle(dev_);
    destroy_swapchain();

    VkBool32 present_ok = VK_FALSE;
    vkGetPhysicalDeviceSurfaceSupportKHR(phys_, qfamily_, external_surface, &present_ok);
    if (!present_ok) {
        out_error = "Queue family does not support presentation on surface";
        return false;
    }

    VkSurfaceCapabilitiesKHR scaps{};
    vkGetPhysicalDeviceSurfaceCapabilitiesKHR(phys_, external_surface, &scaps);

    uint32_t fmt_cnt = 0;
    vkGetPhysicalDeviceSurfaceFormatsKHR(phys_, external_surface, &fmt_cnt, nullptr);
    std::vector<VkSurfaceFormatKHR> fmts(fmt_cnt);
    if (fmt_cnt > 0) vkGetPhysicalDeviceSurfaceFormatsKHR(phys_, external_surface, &fmt_cnt, fmts.data());

    VkSurfaceFormatKHR chosen_fmt{VK_FORMAT_B8G8R8A8_UNORM, VK_COLOR_SPACE_SRGB_NONLINEAR_KHR};
    for (const auto& f : fmts) {
        if (f.format == VK_FORMAT_R8G8B8A8_UNORM || f.format == VK_FORMAT_B8G8R8A8_UNORM) {
            chosen_fmt = f;
            break;
        }
    }
    if (fmt_cnt > 0 && chosen_fmt.format == VK_FORMAT_UNDEFINED) {
        chosen_fmt = fmts[0];
    }

    VkExtent2D ext{width, height};
    if (scaps.currentExtent.width != UINT32_MAX && scaps.currentExtent.width > 0) {
        ext = scaps.currentExtent;
    } else {
        ext.width  = std::clamp(width,  scaps.minImageExtent.width,  std::max(scaps.minImageExtent.width,  scaps.maxImageExtent.width));
        ext.height = std::clamp(height, scaps.minImageExtent.height, std::max(scaps.minImageExtent.height, scaps.maxImageExtent.height));
    }

    uint32_t img_count = std::max(scaps.minImageCount, 2u);
    if (scaps.maxImageCount > 0 && img_count > scaps.maxImageCount) {
        img_count = scaps.maxImageCount;
    }

    VkSwapchainCreateInfoKHR swci{};
    swci.sType            = VK_STRUCTURE_TYPE_SWAPCHAIN_CREATE_INFO_KHR;
    swci.surface          = external_surface;
    swci.minImageCount    = img_count;
    swci.imageFormat      = chosen_fmt.format;
    swci.imageColorSpace  = chosen_fmt.colorSpace;
    swci.imageExtent      = ext;
    swci.imageArrayLayers = 1;
    swci.imageUsage       = VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT;
    swci.imageSharingMode = VK_SHARING_MODE_EXCLUSIVE;
    swci.preTransform     = (scaps.supportedTransforms & VK_SURFACE_TRANSFORM_IDENTITY_BIT_KHR)
                                ? VK_SURFACE_TRANSFORM_IDENTITY_BIT_KHR
                                : scaps.currentTransform;
    swci.compositeAlpha   = VK_COMPOSITE_ALPHA_OPAQUE_BIT_KHR;
    swci.presentMode      = VK_PRESENT_MODE_FIFO_KHR;
    swci.clipped          = VK_TRUE;

    VkResult res = vkCreateSwapchainKHR(dev_, &swci, nullptr, &swapchain_.swapchain);
    if (res != VK_SUCCESS) {
        out_error = "vkCreateSwapchainKHR failed: " + vk_err_str(res);
        return false;
    }

    swapchain_.surface      = external_surface;
    swapchain_.owns_surface = false;
    swapchain_.format       = chosen_fmt.format;
    swapchain_.extent       = ext;

    uint32_t actual_cnt = 0;
    vkGetSwapchainImagesKHR(dev_, swapchain_.swapchain, &actual_cnt, nullptr);
    swapchain_.images.resize(actual_cnt);
    vkGetSwapchainImagesKHR(dev_, swapchain_.swapchain, &actual_cnt, swapchain_.images.data());

    swapchain_.image_views.resize(actual_cnt, VK_NULL_HANDLE);
    for (uint32_t i = 0; i < actual_cnt; ++i) {
        VkImageViewCreateInfo ivci{};
        ivci.sType                           = VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO;
        ivci.image                           = swapchain_.images[i];
        ivci.viewType                        = VK_IMAGE_VIEW_TYPE_2D;
        ivci.format                          = swapchain_.format;
        ivci.subresourceRange.aspectMask     = VK_IMAGE_ASPECT_COLOR_BIT;
        ivci.subresourceRange.levelCount     = 1;
        ivci.subresourceRange.layerCount     = 1;
        vkCreateImageView(dev_, &ivci, nullptr, &swapchain_.image_views[i]);
    }
    swapchain_.active = true;
    return true;
}

bool T1VulkanDevice::init_headless_swapchain(uint32_t width, uint32_t height, std::string& out_error) {
    if (!initialized_ || !headless_ext_ok_ || !swapchain_ext_ok_) {
        out_error = "VK_EXT_headless_surface or VK_KHR_swapchain not available";
        return false;
    }
    VkPhysicalDeviceDriverProperties drv_props{};
    drv_props.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_DRIVER_PROPERTIES;
    VkPhysicalDeviceProperties2 props2{};
    props2.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2;
    props2.pNext = &drv_props;
    vkGetPhysicalDeviceProperties2(phys_, &props2);
    if (drv_props.driverID == VK_DRIVER_ID_NVIDIA_PROPRIETARY) {
        out_error = "VK_EXT_headless_surface not implemented by NVIDIA proprietary ICD (VK_KHR_swapchain ready for OS surface)";
        return false;
    }
    auto pfn_create = reinterpret_cast<PFN_vkCreateHeadlessSurfaceEXT>(
        vkGetInstanceProcAddr(instance_, "vkCreateHeadlessSurfaceEXT"));
    if (!pfn_create) {
        out_error = "vkCreateHeadlessSurfaceEXT proc not found";
        return false;
    }
    VkHeadlessSurfaceCreateInfoEXT hci{};
    hci.sType = VK_STRUCTURE_TYPE_HEADLESS_SURFACE_CREATE_INFO_EXT;
    VkSurfaceKHR surf = VK_NULL_HANDLE;
    VkResult res = pfn_create(instance_, &hci, nullptr, &surf);
    if (res != VK_SUCCESS) {
        out_error = "vkCreateHeadlessSurfaceEXT failed: " + vk_err_str(res);
        return false;
    }
    if (!init_swapchain(surf, width, height, out_error)) {
        vkDestroySurfaceKHR(instance_, surf, nullptr);
        return false;
    }
    swapchain_.owns_surface = true;
    return true;
}

void T1VulkanDevice::destroy_swapchain() {
    if (!dev_) return;
    for (auto v : swapchain_.image_views) {
        if (v) vkDestroyImageView(dev_, v, nullptr);
    }
    swapchain_.image_views.clear();
    swapchain_.images.clear();
    if (swapchain_.swapchain) {
        vkDestroySwapchainKHR(dev_, swapchain_.swapchain, nullptr);
        swapchain_.swapchain = VK_NULL_HANDLE;
    }
    if (swapchain_.owns_surface && swapchain_.surface && instance_) {
        vkDestroySurfaceKHR(instance_, swapchain_.surface, nullptr);
    }
    swapchain_.surface      = VK_NULL_HANDLE;
    swapchain_.owns_surface = false;
    swapchain_.active       = false;
}

uint32_t T1VulkanDevice::find_mem_type(uint32_t type_bits, VkMemoryPropertyFlags req) const noexcept {
    for (uint32_t i = 0; i < mem_props_.memoryTypeCount; ++i) {
        if ((type_bits & (1u << i)) && ((mem_props_.memoryTypes[i].propertyFlags & req) == req)) {
            return i;
        }
    }
    VkMemoryPropertyFlags fallback = req & ~VK_MEMORY_PROPERTY_HOST_CACHED_BIT;
    for (uint32_t i = 0; i < mem_props_.memoryTypeCount; ++i) {
        if ((type_bits & (1u << i)) && ((mem_props_.memoryTypes[i].propertyFlags & fallback) == fallback)) {
            return i;
        }
    }
    last_error_ = "[ae::gfx::T1] Failed to find suitable Vulkan memory type";
    return UINT32_MAX;
}

uint64_t T1VulkanDevice::query_completed_timeline() const noexcept {
    if (!timeline_sem_ok_ || timeline_sem_ == VK_NULL_HANDLE || dev_ == VK_NULL_HANDLE) {
        return submitted_timeline_;
    }
    uint64_t val = 0u;
    if (vkGetSemaphoreCounterValue(dev_, timeline_sem_, &val) != VK_SUCCESS) {
        return 0u;
    }
    return val;
}

void T1VulkanDevice::destroy_buffer_now(VkBuffer buf, AeGpuSuballoc& suballoc) {
    if (buf != VK_NULL_HANDLE && dev_ != VK_NULL_HANDLE) {
        vkDestroyBuffer(dev_, buf, nullptr);
    }
    if (suballoc) {
        suballocator_.free(suballoc);
    }
}

void T1VulkanDevice::destroy_texture_now(VkImage img, VkImageView view,
                                         std::vector<VkImageView>& layer_views,
                                         std::vector<VkImageView>& mip_views,
                                         AeGpuSuballoc& suballoc) {
    if (dev_ != VK_NULL_HANDLE) {
        for (auto mv : mip_views) {
            if (mv != VK_NULL_HANDLE) vkDestroyImageView(dev_, mv, nullptr);
        }
        for (auto lv : layer_views) {
            if (lv != VK_NULL_HANDLE) vkDestroyImageView(dev_, lv, nullptr);
        }
        if (view != VK_NULL_HANDLE) vkDestroyImageView(dev_, view, nullptr);
        if (img != VK_NULL_HANDLE)  vkDestroyImage(dev_, img, nullptr);
    }
    mip_views.clear();
    layer_views.clear();
    if (suballoc) {
        suballocator_.free(suballoc);
    }
}

// =========================================================================
// Generational Handle Pool Validation & Accessors
// =========================================================================
bool T1VulkanDevice::is_valid_buffer(BufferHandle h) const noexcept {
    if (!h) return false;
    const uint32_t idx = handle_index(h.id);
    const uint32_t gen = handle_generation(h.id);
    return idx != 0u && idx < buffers_.size() && buffers_[idx].alive && buffers_[idx].generation == gen;
}

bool T1VulkanDevice::is_valid_texture(TextureHandle h) const noexcept {
    if (!h) return false;
    const uint32_t idx = handle_index(h.id);
    const uint32_t gen = handle_generation(h.id);
    return idx != 0u && idx < textures_.size() && textures_[idx].alive && textures_[idx].generation == gen;
}

T1BufferRes* T1VulkanDevice::try_get_buffer(BufferHandle h) noexcept {
    if (!is_valid_buffer(h)) {
        if (h.id != 0u) stale_handle_rejects_.fetch_add(1u, std::memory_order_relaxed);
        return nullptr;
    }
    return &buffers_[handle_index(h.id)].res;
}

const T1BufferRes* T1VulkanDevice::try_get_buffer(BufferHandle h) const noexcept {
    if (!is_valid_buffer(h)) {
        if (h.id != 0u) stale_handle_rejects_.fetch_add(1u, std::memory_order_relaxed);
        return nullptr;
    }
    return &buffers_[handle_index(h.id)].res;
}

T1TextureRes* T1VulkanDevice::try_get_texture(TextureHandle h) noexcept {
    if (!is_valid_texture(h)) {
        if (h.id != 0u) stale_handle_rejects_.fetch_add(1u, std::memory_order_relaxed);
        return nullptr;
    }
    return &textures_[handle_index(h.id)].res;
}

const T1TextureRes* T1VulkanDevice::try_get_texture(TextureHandle h) const noexcept {
    if (!is_valid_texture(h)) {
        if (h.id != 0u) stale_handle_rejects_.fetch_add(1u, std::memory_order_relaxed);
        return nullptr;
    }
    return &textures_[handle_index(h.id)].res;
}

T1BufferRes& T1VulkanDevice::get_buffer(BufferHandle h) {
    if (auto* p = try_get_buffer(h)) return *p;
    return buffers_[0].res;
}

const T1BufferRes& T1VulkanDevice::get_buffer(BufferHandle h) const {
    if (const auto* p = try_get_buffer(h)) return *p;
    return buffers_[0].res;
}

T1TextureRes& T1VulkanDevice::get_texture(TextureHandle h) {
    if (auto* p = try_get_texture(h)) return *p;
    return textures_[0].res;
}

const T1TextureRes& T1VulkanDevice::get_texture(TextureHandle h) const {
    if (const auto* p = try_get_texture(h)) return *p;
    return textures_[0].res;
}

// =========================================================================
// Resource Creation & Destruction (64 MiB Slab + TLSF + Generational Pool)
// =========================================================================
BufferHandle T1VulkanDevice::create_buffer(const BufferDesc& d, uint8_t vram_bucket) {
    return create_buffer_ext(d, 0u, false, vram_bucket);
}

BufferHandle T1VulkanDevice::create_buffer_ext(const BufferDesc& d, VkBufferUsageFlags extra_vk_usage,
                                               bool need_device_address, uint8_t vram_bucket) {
    reclaim_completed_uploads();

    VkBufferUsageFlags u = extra_vk_usage;
    if (has_usage(d.usage, BufferUsage::Vertex))      u |= VK_BUFFER_USAGE_VERTEX_BUFFER_BIT;
    if (has_usage(d.usage, BufferUsage::Index))       u |= VK_BUFFER_USAGE_INDEX_BUFFER_BIT;
    if (has_usage(d.usage, BufferUsage::Uniform))     u |= VK_BUFFER_USAGE_UNIFORM_BUFFER_BIT;
    if (has_usage(d.usage, BufferUsage::Storage))     u |= VK_BUFFER_USAGE_STORAGE_BUFFER_BIT;
    if (has_usage(d.usage, BufferUsage::Indirect))    u |= VK_BUFFER_USAGE_INDIRECT_BUFFER_BIT;
    if (has_usage(d.usage, BufferUsage::TransferSrc)) u |= VK_BUFFER_USAGE_TRANSFER_SRC_BIT;
    if (has_usage(d.usage, BufferUsage::TransferDst)) u |= VK_BUFFER_USAGE_TRANSFER_DST_BIT;
    const bool use_bda = need_device_address && ray_query_ok_;
    if (use_bda) u |= VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT;

    VkBufferCreateInfo bci{};
    bci.sType       = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO;
    bci.size        = std::max<uint64_t>(d.size, 16u);
    bci.usage       = u;
    bci.sharingMode = VK_SHARING_MODE_EXCLUSIVE;

    T1BufferRes r{};
    r.name             = d.name ? d.name : "";
    r.mem_hint         = d.memory;
    r.vram_bucket      = vram_bucket;
    r.created_timeline = submitted_timeline_;
    if (dev_ == VK_NULL_HANDLE) {
        last_error_ = "[ae::gfx::T1] create_buffer_ext called on uninitialized device";
        return {};
    }
    if (vkCreateBuffer(dev_, &bci, nullptr, &r.buf) != VK_SUCCESS) {
        last_error_ = "[ae::gfx::T1] vkCreateBuffer(" + r.name + ") failed";
        return {};
    }

    VkMemoryRequirements req{};
    vkGetBufferMemoryRequirements(dev_, r.buf, &req);

    VkMemoryPropertyFlags mflags = VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT;
    bool host_visible = false;
    if (d.memory == MemoryHint::HostShared) {
        mflags = VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT;
        host_visible = true;
    } else if (d.memory == MemoryHint::Readback) {
        mflags = VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT |
                 VK_MEMORY_PROPERTY_HOST_CACHED_BIT;
        host_visible = true;
    }

    const uint32_t mem_type = find_mem_type(req.memoryTypeBits, mflags);
    if (mem_type == UINT32_MAX ||
        !suballocator_.allocate(req, mem_type, /*is_optimal_image=*/false, host_visible, use_bda, r.suballoc) ||
        vkBindBufferMemory(dev_, r.buf, r.suballoc.memory, r.suballoc.offset) != VK_SUCCESS) {
        last_error_ = "[ae::gfx::T1] Suballocator/BindBuffer(" + r.name + ") failed";
        destroy_buffer_now(r.buf, r.suballoc);
        return {};
    }
    r.mem        = r.suballoc.memory;
    r.mem_offset = r.suballoc.offset;
    r.size       = req.size;
    r.mapped     = r.suballoc.mapped;

    if (use_bda && pfn_get_bda_) {
        VkBufferDeviceAddressInfo bdai{};
        bdai.sType  = VK_STRUCTURE_TYPE_BUFFER_DEVICE_ADDRESS_INFO;
        bdai.buffer = r.buf;
        r.device_address = pfn_get_bda_(dev_, &bdai);
    }

    uint32_t slot_idx = 0u;
    if (!buffer_free_list_.empty()) {
        slot_idx = buffer_free_list_.back();
        buffer_free_list_.pop_back();
    } else {
        if (buffers_.size() > kHandleIndexMask) {
            std::fprintf(stderr, "[ae::gfx::T1] Buffer generational slot pool exhausted (20-bit max).\n");
            destroy_buffer_now(r.buf, r.suballoc);
            return {};
        }
        slot_idx = static_cast<uint32_t>(buffers_.size());
        buffers_.push_back(BufferSlot{});
    }

    auto& slot = buffers_[slot_idx];
    slot.res   = std::move(r);
    slot.alive = true;
    ++buffer_active_count_;
    return {make_handle_id(slot_idx, slot.generation)};
}

void T1VulkanDevice::destroy_buffer(BufferHandle h) {
    if (!h) return;
    const uint32_t idx = handle_index(h.id);
    const uint32_t gen = handle_generation(h.id);
    if (idx == 0u || idx >= buffers_.size() || !buffers_[idx].alive || buffers_[idx].generation != gen) {
        stale_handle_rejects_.fetch_add(1u, std::memory_order_relaxed);
        return;
    }

    T1BufferRes r = std::move(buffers_[idx].res);
    buffers_[idx].res        = {};
    buffers_[idx].alive      = false;
    buffers_[idx].generation = (buffers_[idx].generation >= kHandleGenMask) ? 1u : (buffers_[idx].generation + 1u);
    buffer_free_list_.push_back(idx);
    if (buffer_active_count_ > 0u) --buffer_active_count_;

    // Cancel any unsubmitted pending uploads targeting this destroyed buffer
    for (auto& pu : pending_uploads_) {
        if (!pu.cancelled && !pu.is_texture && pu.dst_buf == r.buf) {
            pu.cancelled = true;
        }
    }

    const uint64_t completed = query_completed_timeline();
    uint64_t retire_tl = r.last_upload_timeline;
    if (r.in_pending_slot) {
        retire_tl = std::max(retire_tl, submitted_timeline_ + 1u);
    }
    if (r.created_timeline <= last_frame_timeline_ && last_frame_timeline_ > completed) {
        retire_tl = std::max(retire_tl, last_frame_timeline_);
    }

    if (retire_tl > completed) {
        deferred_buffers_.push_back(DeferredDestroyBuffer{r.buf, r.suballoc, retire_tl});
    } else {
        destroy_buffer_now(r.buf, r.suballoc);
    }
}

TextureHandle T1VulkanDevice::create_texture(const TextureDesc& d, uint32_t array_layers, uint8_t vram_bucket) {
    reclaim_completed_uploads();

    VkImageUsageFlags u = 0;
    if (has_usage(d.usage, TextureUsage::Sampled))     u |= VK_IMAGE_USAGE_SAMPLED_BIT;
    if (has_usage(d.usage, TextureUsage::Storage))     u |= VK_IMAGE_USAGE_STORAGE_BIT;
    if (has_usage(d.usage, TextureUsage::ColorTarget)) u |= VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT;
    if (has_usage(d.usage, TextureUsage::DepthTarget)) u |= VK_IMAGE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT;
    if (has_usage(d.usage, TextureUsage::TransferSrc)) u |= VK_IMAGE_USAGE_TRANSFER_SRC_BIT;
    if (has_usage(d.usage, TextureUsage::TransferDst)) u |= VK_IMAGE_USAGE_TRANSFER_DST_BIT;

    T1TextureRes r{};
    r.name             = d.name ? d.name : "";
    r.vk_fmt           = VulkanBackend::to_vk_format(d.format);
    r.aspect           = (d.format == Format::D32Float || d.format == Format::D16Unorm)
                             ? VK_IMAGE_ASPECT_DEPTH_BIT
                             : VK_IMAGE_ASPECT_COLOR_BIT;
    r.w                = std::max(1u, d.width);
    r.h                = std::max(1u, d.height);
    r.layers           = std::max(1u, array_layers);
    r.mips             = std::max(1u, d.mip_levels);
    r.vram_bucket      = vram_bucket;
    r.created_timeline = submitted_timeline_;

    VkImageCreateInfo ici{};
    ici.sType         = VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO;
    ici.imageType     = VK_IMAGE_TYPE_2D;
    ici.format        = r.vk_fmt;
    ici.extent        = {r.w, r.h, 1};
    ici.mipLevels     = r.mips;
    ici.arrayLayers   = r.layers;
    ici.samples       = VK_SAMPLE_COUNT_1_BIT;
    ici.tiling        = VK_IMAGE_TILING_OPTIMAL;
    ici.usage         = u;
    ici.sharingMode   = VK_SHARING_MODE_EXCLUSIVE;
    ici.initialLayout = VK_IMAGE_LAYOUT_UNDEFINED;
    if (dev_ == VK_NULL_HANDLE) {
        last_error_ = "[ae::gfx::T1] create_texture called on uninitialized device";
        return {};
    }
    if (vkCreateImage(dev_, &ici, nullptr, &r.img) != VK_SUCCESS) {
        last_error_ = "[ae::gfx::T1] vkCreateImage(" + r.name + ") failed";
        return {};
    }

    VkMemoryRequirements req{};
    vkGetImageMemoryRequirements(dev_, r.img, &req);

    const uint32_t mem_type = find_mem_type(req.memoryTypeBits, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
    if (mem_type == UINT32_MAX ||
        !suballocator_.allocate(req, mem_type, /*is_optimal_image=*/true, /*host_visible=*/false, /*need_bda=*/false, r.suballoc) ||
        vkBindImageMemory(dev_, r.img, r.suballoc.memory, r.suballoc.offset) != VK_SUCCESS) {
        last_error_ = "[ae::gfx::T1] Suballocator/BindImage(" + r.name + ") failed";
        destroy_texture_now(r.img, r.view, r.layer_views, r.mip_views, r.suballoc);
        return {};
    }
    r.mem         = r.suballoc.memory;
    r.mem_offset  = r.suballoc.offset;
    r.alloc_bytes = req.size;

    VkImageViewCreateInfo ivci{};
    ivci.sType                           = VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO;
    ivci.image                           = r.img;
    ivci.viewType                        = (r.layers > 1u) ? VK_IMAGE_VIEW_TYPE_2D_ARRAY : VK_IMAGE_VIEW_TYPE_2D;
    ivci.format                          = r.vk_fmt;
    ivci.subresourceRange.aspectMask     = r.aspect;
    ivci.subresourceRange.baseMipLevel   = 0;
    ivci.subresourceRange.levelCount     = r.mips;
    ivci.subresourceRange.baseArrayLayer = 0;
    ivci.subresourceRange.layerCount     = r.layers;
    vkCreateImageView(dev_, &ivci, nullptr, &r.view);

    if (r.layers > 1u) {
        r.layer_views.resize(r.layers, VK_NULL_HANDLE);
        for (uint32_t l = 0; l < r.layers; ++l) {
            ivci.viewType                        = VK_IMAGE_VIEW_TYPE_2D;
            ivci.subresourceRange.baseMipLevel   = 0;
            ivci.subresourceRange.levelCount     = r.mips;
            ivci.subresourceRange.baseArrayLayer = l;
            ivci.subresourceRange.layerCount     = 1;
            vkCreateImageView(dev_, &ivci, nullptr, &r.layer_views[l]);
        }
    }
    if (r.mips > 1u && r.layers == 1u) {
        r.mip_views.resize(r.mips, VK_NULL_HANDLE);
        for (uint32_t m = 0; m < r.mips; ++m) {
            ivci.viewType                        = VK_IMAGE_VIEW_TYPE_2D;
            ivci.subresourceRange.baseMipLevel   = m;
            ivci.subresourceRange.levelCount     = 1;
            ivci.subresourceRange.baseArrayLayer = 0;
            ivci.subresourceRange.layerCount     = 1;
            vkCreateImageView(dev_, &ivci, nullptr, &r.mip_views[m]);
        }
    }

    uint32_t slot_idx = 0u;
    if (!texture_free_list_.empty()) {
        slot_idx = texture_free_list_.back();
        texture_free_list_.pop_back();
    } else {
        if (textures_.size() > kHandleIndexMask) {
            std::fprintf(stderr, "[ae::gfx::T1] Texture generational slot pool exhausted (20-bit max).\n");
            destroy_texture_now(r.img, r.view, r.layer_views, r.mip_views, r.suballoc);
            return {};
        }
        slot_idx = static_cast<uint32_t>(textures_.size());
        textures_.push_back(TextureSlot{});
    }

    auto& slot = textures_[slot_idx];
    slot.res   = std::move(r);
    slot.alive = true;
    ++texture_active_count_;
    return {make_handle_id(slot_idx, slot.generation)};
}

TextureHandle T1VulkanDevice::create_texture_3d(const char* name, Format fmt, uint32_t w, uint32_t h, uint32_t d,
                                                TextureUsage usage, uint8_t vram_bucket) {
    reclaim_completed_uploads();

    VkImageUsageFlags u = 0;
    if (has_usage(usage, TextureUsage::Sampled))     u |= VK_IMAGE_USAGE_SAMPLED_BIT;
    if (has_usage(usage, TextureUsage::Storage))     u |= VK_IMAGE_USAGE_STORAGE_BIT;
    if (has_usage(usage, TextureUsage::TransferSrc)) u |= VK_IMAGE_USAGE_TRANSFER_SRC_BIT;
    if (has_usage(usage, TextureUsage::TransferDst)) u |= VK_IMAGE_USAGE_TRANSFER_DST_BIT;

    T1TextureRes r{};
    r.name             = name ? name : "";
    r.vk_fmt           = VulkanBackend::to_vk_format(fmt);
    r.aspect           = VK_IMAGE_ASPECT_COLOR_BIT;
    r.w                = std::max(1u, w);
    r.h                = std::max(1u, h);
    r.d                = std::max(1u, d);
    r.layers           = 1u;
    r.mips             = 1u;
    r.vram_bucket      = vram_bucket;
    r.created_timeline = submitted_timeline_;

    VkImageCreateInfo ici{};
    ici.sType         = VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO;
    ici.imageType     = VK_IMAGE_TYPE_3D;
    ici.format        = r.vk_fmt;
    ici.extent        = {r.w, r.h, r.d};
    ici.mipLevels     = 1u;
    ici.arrayLayers   = 1u;
    ici.samples       = VK_SAMPLE_COUNT_1_BIT;
    ici.tiling        = VK_IMAGE_TILING_OPTIMAL;
    ici.usage         = u;
    ici.sharingMode   = VK_SHARING_MODE_EXCLUSIVE;
    ici.initialLayout = VK_IMAGE_LAYOUT_UNDEFINED;
    if (dev_ == VK_NULL_HANDLE) {
        last_error_ = "[ae::gfx::T1] create_texture_3d called on uninitialized device";
        return {};
    }
    if (vkCreateImage(dev_, &ici, nullptr, &r.img) != VK_SUCCESS) {
        last_error_ = "[ae::gfx::T1] vkCreateImage3D(" + r.name + ") failed";
        return {};
    }

    VkMemoryRequirements req{};
    vkGetImageMemoryRequirements(dev_, r.img, &req);

    const uint32_t mem_type = find_mem_type(req.memoryTypeBits, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
    if (mem_type == UINT32_MAX ||
        !suballocator_.allocate(req, mem_type, /*is_optimal_image=*/true, /*host_visible=*/false, /*need_bda=*/false, r.suballoc) ||
        vkBindImageMemory(dev_, r.img, r.suballoc.memory, r.suballoc.offset) != VK_SUCCESS) {
        last_error_ = "[ae::gfx::T1] Suballocator/BindImage3D(" + r.name + ") failed";
        destroy_texture_now(r.img, r.view, r.layer_views, r.mip_views, r.suballoc);
        return {};
    }
    r.mem         = r.suballoc.memory;
    r.mem_offset  = r.suballoc.offset;
    r.alloc_bytes = req.size;

    VkImageViewCreateInfo ivci{};
    ivci.sType                           = VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO;
    ivci.image                           = r.img;
    ivci.viewType                        = VK_IMAGE_VIEW_TYPE_3D;
    ivci.format                          = r.vk_fmt;
    ivci.subresourceRange.aspectMask     = VK_IMAGE_ASPECT_COLOR_BIT;
    ivci.subresourceRange.baseMipLevel   = 0;
    ivci.subresourceRange.levelCount     = 1;
    ivci.subresourceRange.baseArrayLayer = 0;
    ivci.subresourceRange.layerCount     = 1;
    vkCreateImageView(dev_, &ivci, nullptr, &r.view);

    uint32_t slot_idx = 0u;
    if (!texture_free_list_.empty()) {
        slot_idx = texture_free_list_.back();
        texture_free_list_.pop_back();
    } else {
        if (textures_.size() > kHandleIndexMask) {
            std::fprintf(stderr, "[ae::gfx::T1] Texture generational slot pool exhausted (20-bit max).\n");
            destroy_texture_now(r.img, r.view, r.layer_views, r.mip_views, r.suballoc);
            return {};
        }
        slot_idx = static_cast<uint32_t>(textures_.size());
        textures_.push_back(TextureSlot{});
    }

    auto& slot = textures_[slot_idx];
    slot.res   = std::move(r);
    slot.alive = true;
    ++texture_active_count_;
    return {make_handle_id(slot_idx, slot.generation)};
}

void T1VulkanDevice::destroy_texture(TextureHandle h) {
    if (!h) return;
    const uint32_t idx = handle_index(h.id);
    const uint32_t gen = handle_generation(h.id);
    if (idx == 0u || idx >= textures_.size() || !textures_[idx].alive || textures_[idx].generation != gen) {
        stale_handle_rejects_.fetch_add(1u, std::memory_order_relaxed);
        return;
    }

    T1TextureRes r = std::move(textures_[idx].res);
    textures_[idx].res        = {};
    textures_[idx].alive      = false;
    textures_[idx].generation = (textures_[idx].generation >= kHandleGenMask) ? 1u : (textures_[idx].generation + 1u);
    texture_free_list_.push_back(idx);
    if (texture_active_count_ > 0u) --texture_active_count_;

    // Cancel any unsubmitted pending uploads targeting this destroyed texture
    for (auto& pu : pending_uploads_) {
        if (!pu.cancelled && pu.is_texture && pu.dst_img == r.img) {
            pu.cancelled = true;
        }
    }

    const uint64_t completed = query_completed_timeline();
    uint64_t retire_tl = r.last_upload_timeline;
    if (r.in_pending_slot) {
        retire_tl = std::max(retire_tl, submitted_timeline_ + 1u);
    }
    if (r.created_timeline <= last_frame_timeline_ && last_frame_timeline_ > completed) {
        retire_tl = std::max(retire_tl, last_frame_timeline_);
    }

    if (retire_tl > completed) {
        deferred_textures_.push_back(DeferredDestroyTexture{
            r.img, r.view, std::move(r.layer_views), std::move(r.mip_views), r.suballoc, retire_tl
        });
    } else {
        destroy_texture_now(r.img, r.view, r.layer_views, r.mip_views, r.suballoc);
    }
}

void T1VulkanDevice::destroy_accel_struct(T1AccelStruct& as) {
    if (as.handle != VK_NULL_HANDLE && pfn_destroy_as_ && dev_) {
        pfn_destroy_as_(dev_, as.handle, nullptr);
        as.handle = VK_NULL_HANDLE;
    }
    if (as.buffer) {
        destroy_buffer(as.buffer);
        as.buffer = {};
    }
    as.address = 0u;
    as.built   = false;
}

VramBreakdown T1VulkanDevice::vram_breakdown() const noexcept {
    VramBreakdown b{};
    auto add = [&](uint8_t bucket, uint64_t bytes) {
        b.total_bytes += bytes;
        switch (bucket) {
            case 0: b.geometry_bytes += bytes; break;
            case 1: b.targets_bytes  += bytes; break;
            case 2: b.hiz_bytes      += bytes; break; // shadow maps bucket
            case 3: b.staging_bytes  += bytes; break;
            default: b.misc_bytes    += bytes; break;
        }
    };
    for (size_t i = 1; i < buffers_.size(); ++i) {
        if (buffers_[i].alive) add(buffers_[i].res.vram_bucket, buffers_[i].res.size);
    }
    for (size_t i = 1; i < textures_.size(); ++i) {
        if (textures_[i].alive) add(textures_[i].res.vram_bucket, textures_[i].res.alloc_bytes);
    }
    return b;
}

T1RhiMemoryStats T1VulkanDevice::memory_stats() const noexcept {
    T1RhiMemoryStats ms{};
    ms.suballoc                    = suballocator_.stats();
    ms.buffer_slot_capacity        = (buffers_.size() > 1u) ? static_cast<uint32_t>(buffers_.size() - 1u) : 0u;
    ms.buffer_slot_active          = buffer_active_count_;
    ms.buffer_slot_free            = static_cast<uint32_t>(buffer_free_list_.size());
    ms.texture_slot_capacity       = (textures_.size() > 1u) ? static_cast<uint32_t>(textures_.size() - 1u) : 0u;
    ms.texture_slot_active         = texture_active_count_;
    ms.texture_slot_free           = static_cast<uint32_t>(texture_free_list_.size());
    ms.stale_handle_rejects        = stale_handle_rejects_.load(std::memory_order_relaxed);
    ms.async_ring_capacity_bytes   = ring_size_;
    ms.async_ring_used_bytes       = (ring_write_pos_ >= ring_read_pos_) ? (ring_write_pos_ - ring_read_pos_) : 0u;
    ms.async_uploads_enqueued      = async_uploads_enqueued_;
    ms.async_upload_bytes          = async_upload_bytes_;
    ms.async_batches_submitted     = async_batches_submitted_;
    ms.async_overflow_chunks       = async_overflow_chunks_;
    ms.deferred_destroys_pending   = static_cast<uint64_t>(deferred_buffers_.size() + deferred_textures_.size());
    ms.deferred_destroys_reclaimed = deferred_reclaimed_count_;
    ms.sync_fence_stall_count      = sync_fence_stall_count_;
    ms.max_bindless_textures       = max_bindless_textures_;
    ms.bindless_update_after_bind  = bindless_uab_ok_;
    return ms;
}

// =========================================================================
// Async Staging Upload Ring (Monotonic 64-bit Ring + TLSF Overflow + Timeline Reclamation)
// =========================================================================
bool T1VulkanDevice::ensure_async_upload_ring() {
    if (ring_buf_ != VK_NULL_HANDLE) return true;
    if (!initialized_ || dev_ == VK_NULL_HANDLE) {
        last_error_ = "[ae::gfx::T1] AsyncUploadRing requested on uninitialized device";
        return false;
    }

    VkBufferCreateInfo bci{};
    bci.sType       = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO;
    bci.size        = ring_config_bytes_;
    bci.usage       = VK_BUFFER_USAGE_TRANSFER_SRC_BIT;
    bci.sharingMode = VK_SHARING_MODE_EXCLUSIVE;

    if (vkCreateBuffer(dev_, &bci, nullptr, &ring_buf_) != VK_SUCCESS) {
        last_error_ = "[ae::gfx::T1] Failed to create AsyncUploadRing VkBuffer";
        ring_buf_ = VK_NULL_HANDLE;
        return false;
    }

    VkMemoryRequirements req{};
    vkGetBufferMemoryRequirements(dev_, ring_buf_, &req);
    const uint32_t mem_type = find_mem_type(req.memoryTypeBits,
        VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT);

    if (mem_type == UINT32_MAX ||
        !suballocator_.allocate(req, mem_type, /*is_optimal_image=*/false, /*host_visible=*/true, /*need_bda=*/false, ring_suballoc_) ||
        vkBindBufferMemory(dev_, ring_buf_, ring_suballoc_.memory, ring_suballoc_.offset) != VK_SUCCESS) {
        last_error_ = "[ae::gfx::T1] Failed to suballocate AsyncUploadRing";
        destroy_buffer_now(ring_buf_, ring_suballoc_);
        ring_buf_ = VK_NULL_HANDLE;
        ring_suballoc_ = {};
        return false;
    }

    ring_size_        = ring_config_bytes_;
    ring_write_pos_   = 0u;
    ring_flushed_pos_ = 0u;
    ring_read_pos_    = 0u;
    return true;
}

void T1VulkanDevice::reclaim_completed_uploads() {
    if (!initialized_) return;
    const uint64_t completed = query_completed_timeline();

    // 1. Advance ring read watermark for completed batches
    while (!in_flight_batches_.empty() && in_flight_batches_.front().timeline_value <= completed) {
        ring_read_pos_ = std::max(ring_read_pos_, in_flight_batches_.front().ring_end_pos);
        in_flight_batches_.pop_front();
    }

    // 2. Reclaim completed overflow staging chunks back to TLSF
    if (!in_flight_overflows_.empty()) {
        size_t w = 0u;
        for (size_t i = 0u; i < in_flight_overflows_.size(); ++i) {
            if (in_flight_overflows_[i].timeline_value <= completed) {
                destroy_buffer_now(in_flight_overflows_[i].buf, in_flight_overflows_[i].suballoc);
            } else {
                if (w != i) in_flight_overflows_[w] = in_flight_overflows_[i];
                ++w;
            }
        }
        in_flight_overflows_.resize(w);
    }

    // 3. Reclaim deferred buffer destructions back to TLSF
    if (!deferred_buffers_.empty()) {
        size_t w = 0u;
        for (size_t i = 0u; i < deferred_buffers_.size(); ++i) {
            if (deferred_buffers_[i].retire_timeline <= completed) {
                destroy_buffer_now(deferred_buffers_[i].buf, deferred_buffers_[i].suballoc);
                ++deferred_reclaimed_count_;
            } else {
                if (w != i) deferred_buffers_[w] = deferred_buffers_[i];
                ++w;
            }
        }
        deferred_buffers_.resize(w);
    }

    // 4. Reclaim deferred texture destructions back to TLSF
    if (!deferred_textures_.empty()) {
        size_t w = 0u;
        for (size_t i = 0u; i < deferred_textures_.size(); ++i) {
            if (deferred_textures_[i].retire_timeline <= completed) {
                destroy_texture_now(deferred_textures_[i].img, deferred_textures_[i].view,
                                    deferred_textures_[i].layer_views, deferred_textures_[i].mip_views,
                                    deferred_textures_[i].suballoc);
                ++deferred_reclaimed_count_;
            } else {
                if (w != i) deferred_textures_[w] = std::move(deferred_textures_[i]);
                ++w;
            }
        }
        deferred_textures_.resize(w);
    }
}

bool T1VulkanDevice::alloc_staging_slice(uint64_t bytes, uint64_t align,
                                         VkBuffer& out_buf, VkDeviceSize& out_off, void*& out_mapped) {
    if (!ensure_async_upload_ring()) return false;
    reclaim_completed_uploads();

    const uint64_t a = std::bit_ceil(std::max<uint64_t>(align, 16u));

    auto try_ring = [&]() -> bool {
        if (bytes > ring_size_) return false;
        uint64_t pos = align_up_u64(ring_write_pos_, a);
        uint64_t off = pos % ring_size_;
        if (off + bytes > ring_size_) {
            pos = ((pos / ring_size_) + 1u) * ring_size_;
            off = 0u;
        }
        if ((pos + bytes) - ring_read_pos_ <= ring_size_) {
            ring_write_pos_ = pos + bytes;
            out_buf         = ring_buf_;
            out_off         = off;
            out_mapped      = static_cast<uint8_t*>(ring_suballoc_.mapped) + off;
            return true;
        }
        return false;
    };

    if (try_ring()) return true;

    // Non-blocking flush ONLY when unsubmitted uploads currently occupy the ring AND no frame slot
    // is mid-recording with earlier attached ring slices (otherwise an out-of-order flush would
    // advance ring_read_pos_ past the unsubmitted frame slot's staging region!).
    bool any_slot_recording_uploads = false;
    for (const auto& s : slots_) {
        if (s.has_attached_uploads) {
            any_slot_recording_uploads = true;
            break;
        }
    }
    if (!any_slot_recording_uploads && ring_write_pos_ > ring_flushed_pos_ && !pending_uploads_.empty()) {
        flush_async_uploads();
        reclaim_completed_uploads();
        if (try_ring()) return true;
    }

    // Try bump-allocating from the active overflow staging chunk (0 vkCreateBuffer, 0 vkQueueSubmit)
    if (!pending_overflows_.empty()) {
        auto& cur = pending_overflows_.back();
        const uint64_t ov_off = align_up_u64(cur.used, a);
        if (ov_off + bytes <= cur.size) {
            cur.used   = ov_off + bytes;
            out_buf    = cur.buf;
            out_off    = ov_off;
            out_mapped = static_cast<uint8_t*>(cur.suballoc.mapped) + ov_off;
            return true;
        }
    }

    // Allocate a block-sized TLSF overflow staging chunk (>= 4 MiB) to amortize burst transfers
    const uint64_t chunk_bytes = std::max<uint64_t>(bytes, 4ull * 1024ull * 1024ull);
    VkBufferCreateInfo bci{};
    bci.sType       = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO;
    bci.size        = chunk_bytes;
    bci.usage       = VK_BUFFER_USAGE_TRANSFER_SRC_BIT;
    bci.sharingMode = VK_SHARING_MODE_EXCLUSIVE;

    VkBuffer ov_buf = VK_NULL_HANDLE;
    if (vkCreateBuffer(dev_, &bci, nullptr, &ov_buf) != VK_SUCCESS) {
        return false;
    }
    VkMemoryRequirements req{};
    vkGetBufferMemoryRequirements(dev_, ov_buf, &req);
    const uint32_t mem_type = find_mem_type(req.memoryTypeBits,
        VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT);

    AeGpuSuballoc ov_sub{};
    if (mem_type == UINT32_MAX ||
        !suballocator_.allocate(req, mem_type, /*is_optimal_image=*/false, /*host_visible=*/true, /*need_bda=*/false, ov_sub) ||
        vkBindBufferMemory(dev_, ov_buf, ov_sub.memory, ov_sub.offset) != VK_SUCCESS) {
        destroy_buffer_now(ov_buf, ov_sub);
        return false;
    }

    pending_overflows_.push_back({ov_buf, ov_sub, chunk_bytes, bytes});
    ++async_overflow_chunks_;
    out_buf    = ov_buf;
    out_off    = 0u;
    out_mapped = ov_sub.mapped;
    return true;
}

bool T1VulkanDevice::upload_buffer_async(BufferHandle dst_h, const void* data, uint64_t bytes, uint64_t dst_offset) {
    auto* dst = try_get_buffer(dst_h);
    if (!dst) {
        last_error_ = "[ae::gfx::T1] upload_buffer_async: invalid destination buffer handle";
        return false;
    }
    if (bytes == 0u || !data) {
        last_error_ = "[ae::gfx::T1] upload_buffer_async: null data pointer or zero byte count";
        return false;
    }
    if (dst_offset + bytes > dst->size) {
        last_error_ = "[ae::gfx::T1] upload_buffer_async: upload exceeds buffer bounds";
        return false;
    }

    if (dst->mapped) {
        std::memcpy(static_cast<uint8_t*>(dst->mapped) + dst_offset, data, bytes);
        ++async_uploads_enqueued_;
        async_upload_bytes_ += bytes;
        return true;
    }

    const VkBuffer dst_vk   = dst->buf;
    const uint32_t slot_idx = handle_index(dst_h.id);

    VkBuffer     src_buf    = VK_NULL_HANDLE;
    VkDeviceSize src_off    = 0u;
    void*        src_mapped = nullptr;
    if (!alloc_staging_slice(bytes, 16u, src_buf, src_off, src_mapped)) {
        return false;
    }
    std::memcpy(src_mapped, data, bytes);

    PendingUpload pu{};
    pu.is_texture = false;
    pu.src_buf    = src_buf;
    pu.src_offset = src_off;
    pu.size       = bytes;
    pu.dst_buf    = dst_vk;
    pu.dst_offset = dst_offset;
    pu.slot_idx   = slot_idx;
    pending_uploads_.push_back(pu);

    ++async_uploads_enqueued_;
    async_upload_bytes_ += bytes;
    return true;
}

bool T1VulkanDevice::upload_texture_bytes_async(TextureHandle dst_h, const uint8_t* data, uint64_t bytes,
                                                uint32_t width, uint32_t height) {
    auto* dst = try_get_texture(dst_h);
    if (!dst) {
        last_error_ = "[ae::gfx::T1] upload_texture_bytes_async: invalid destination texture handle";
        return false;
    }
    if (bytes == 0u || !data || width == 0u || height == 0u) {
        last_error_ = "[ae::gfx::T1] upload_texture_bytes_async: null data pointer or zero extent/bytes";
        return false;
    }

    const VkImage  dst_vk   = dst->img;
    const uint32_t slot_idx = handle_index(dst_h.id);
    const uint64_t align    = std::max<uint64_t>(props_.limits.optimalBufferCopyOffsetAlignment, 16u);

    VkBuffer     src_buf    = VK_NULL_HANDLE;
    VkDeviceSize src_off    = 0u;
    void*        src_mapped = nullptr;
    if (!alloc_staging_slice(bytes, align, src_buf, src_off, src_mapped)) {
        return false;
    }
    std::memcpy(src_mapped, data, bytes);

    PendingUpload pu{};
    pu.is_texture = true;
    pu.src_buf    = src_buf;
    pu.src_offset = src_off;
    pu.size       = bytes;
    pu.dst_img    = dst_vk;
    pu.tex_w      = width;
    pu.tex_h      = height;
    pu.slot_idx   = slot_idx;
    pending_uploads_.push_back(pu);

    ++async_uploads_enqueued_;
    async_upload_bytes_ += bytes;
    return true;
}

bool T1VulkanDevice::upload_texture_rgba8_async(TextureHandle dst_h, const uint8_t* rgba8, uint32_t width, uint32_t height) {
    return upload_texture_bytes_async(dst_h, rgba8, static_cast<uint64_t>(width) * height * 4u, width, height);
}

void T1VulkanDevice::record_pending_uploads_into_cmd(VkCommandBuffer cmd,
                                                     std::vector<uint32_t>& out_buf_slots,
                                                     std::vector<uint32_t>& out_tex_slots) {
    out_buf_slots.clear();
    out_tex_slots.clear();
    if (pending_uploads_.empty()) return;

    std::vector<VkImageMemoryBarrier> pre_img_barriers;
    std::vector<VkImageMemoryBarrier> post_img_barriers;
    std::unordered_set<VkImage>       seen_imgs;
    bool has_buf_uploads = false;

    for (const auto& pu : pending_uploads_) {
        if (pu.cancelled) continue;
        if (pu.is_texture) {
            out_tex_slots.push_back(pu.slot_idx);
            if (seen_imgs.insert(pu.dst_img).second) {
                VkImageMemoryBarrier b_pre{};
                b_pre.sType                           = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER;
                b_pre.oldLayout                       = VK_IMAGE_LAYOUT_UNDEFINED;
                b_pre.newLayout                       = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL;
                b_pre.srcQueueFamilyIndex             = VK_QUEUE_FAMILY_IGNORED;
                b_pre.dstQueueFamilyIndex             = VK_QUEUE_FAMILY_IGNORED;
                b_pre.image                           = pu.dst_img;
                b_pre.subresourceRange                = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1};
                b_pre.srcAccessMask                   = 0;
                b_pre.dstAccessMask                   = VK_ACCESS_TRANSFER_WRITE_BIT;
                pre_img_barriers.push_back(b_pre);

                VkImageMemoryBarrier b_post = b_pre;
                b_post.oldLayout            = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL;
                b_post.newLayout            = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
                b_post.srcAccessMask        = VK_ACCESS_TRANSFER_WRITE_BIT;
                b_post.dstAccessMask        = VK_ACCESS_SHADER_READ_BIT;
                post_img_barriers.push_back(b_post);
            }
        } else {
            has_buf_uploads = true;
            out_buf_slots.push_back(pu.slot_idx);
        }
    }

    if (!pre_img_barriers.empty()) {
        vkCmdPipelineBarrier(cmd,
                             VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT,
                             VK_PIPELINE_STAGE_TRANSFER_BIT,
                             0, 0, nullptr, 0, nullptr,
                             static_cast<uint32_t>(pre_img_barriers.size()),
                             pre_img_barriers.data());
    }

    for (const auto& pu : pending_uploads_) {
        if (pu.cancelled) continue;
        if (!pu.is_texture) {
            VkBufferCopy cpy{};
            cpy.srcOffset = pu.src_offset;
            cpy.dstOffset = pu.dst_offset;
            cpy.size      = pu.size;
            vkCmdCopyBuffer(cmd, pu.src_buf, pu.dst_buf, 1, &cpy);
        } else {
            VkBufferImageCopy region{};
            region.bufferOffset                    = pu.src_offset;
            region.imageSubresource.aspectMask     = VK_IMAGE_ASPECT_COLOR_BIT;
            region.imageSubresource.mipLevel       = 0;
            region.imageSubresource.baseArrayLayer = 0;
            region.imageSubresource.layerCount     = 1;
            region.imageExtent                     = {pu.tex_w, pu.tex_h, 1};
            vkCmdCopyBufferToImage(cmd, pu.src_buf, pu.dst_img, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, 1, &region);
        }
    }

    if (!post_img_barriers.empty()) {
        vkCmdPipelineBarrier(cmd,
                             VK_PIPELINE_STAGE_TRANSFER_BIT,
                             VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT | VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                             0, 0, nullptr, 0, nullptr,
                             static_cast<uint32_t>(post_img_barriers.size()),
                             post_img_barriers.data());
    }

    if (has_buf_uploads) {
        VkPipelineStageFlags dst_stages =
            VK_PIPELINE_STAGE_VERTEX_INPUT_BIT |
            VK_PIPELINE_STAGE_VERTEX_SHADER_BIT |
            VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT |
            VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT |
            VK_PIPELINE_STAGE_DRAW_INDIRECT_BIT |
            VK_PIPELINE_STAGE_TRANSFER_BIT;
        VkAccessFlags dst_access =
            VK_ACCESS_VERTEX_ATTRIBUTE_READ_BIT |
            VK_ACCESS_INDEX_READ_BIT |
            VK_ACCESS_UNIFORM_READ_BIT |
            VK_ACCESS_SHADER_READ_BIT |
            VK_ACCESS_INDIRECT_COMMAND_READ_BIT |
            VK_ACCESS_TRANSFER_READ_BIT |
            VK_ACCESS_TRANSFER_WRITE_BIT;
        if (mesh_shader_ok_) {
            dst_stages |= VK_PIPELINE_STAGE_TASK_SHADER_BIT_EXT | VK_PIPELINE_STAGE_MESH_SHADER_BIT_EXT;
        }
        if (ray_query_ok_) {
            dst_stages |= VK_PIPELINE_STAGE_ACCELERATION_STRUCTURE_BUILD_BIT_KHR;
            dst_access |= VK_ACCESS_ACCELERATION_STRUCTURE_READ_BIT_KHR;
        }
        cmd_memory_barrier(cmd, VK_PIPELINE_STAGE_TRANSFER_BIT, dst_stages,
                           VK_ACCESS_TRANSFER_WRITE_BIT, dst_access);
    }

    pending_uploads_.clear();
}

void T1VulkanDevice::record_pending_uploads_to_slot(T1FrameSyncSlot& slot) {
    if (pending_uploads_.empty() && pending_overflows_.empty()) return;

    std::vector<uint32_t> buf_slots;
    std::vector<uint32_t> tex_slots;
    record_pending_uploads_into_cmd(slot.cmd, buf_slots, tex_slots);

    for (uint32_t idx : buf_slots) {
        if (idx < buffers_.size() && buffers_[idx].alive) {
            buffers_[idx].res.in_pending_slot = true;
            slot.attached_buf_slots.push_back(idx);
        }
    }
    for (uint32_t idx : tex_slots) {
        if (idx < textures_.size() && textures_[idx].alive) {
            textures_[idx].res.in_pending_slot = true;
            slot.attached_tex_slots.push_back(idx);
        }
    }
    for (auto& ov : pending_overflows_) {
        slot.attached_overflows.push_back(ov);
    }
    pending_overflows_.clear();
    slot.attached_ring_end    = ring_write_pos_;
    ring_flushed_pos_         = ring_write_pos_;
    slot.has_attached_uploads = true;
}

void T1VulkanDevice::flush_async_uploads() {
    if (!initialized_) return;
    if (pending_uploads_.empty() && pending_overflows_.empty()) {
        reclaim_completed_uploads();
        return;
    }

    reclaim_completed_uploads();
    const uint64_t completed = query_completed_timeline();

    // Acquire a free transfer command buffer from transfer_pool_ (0 blocking wait!)
    AsyncTransferCmd* chosen = nullptr;
    for (auto& tc : transfer_cmds_) {
        if (tc.timeline_value <= completed) {
            chosen = &tc;
            vkResetCommandBuffer(tc.cmd, 0);
            break;
        }
    }
    if (!chosen) {
        VkCommandBufferAllocateInfo ai{};
        ai.sType              = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO;
        ai.commandPool        = transfer_pool_;
        ai.level              = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
        ai.commandBufferCount = 1;
        VkCommandBuffer new_cmd = VK_NULL_HANDLE;
        if (vkAllocateCommandBuffers(dev_, &ai, &new_cmd) != VK_SUCCESS) {
            last_error_ = "[ae::gfx::T1] vkAllocateCommandBuffers(async transfer) failed";
            return;
        }
        transfer_cmds_.push_back(AsyncTransferCmd{new_cmd, 0u});
        chosen = &transfer_cmds_.back();
    }

    VkCommandBufferBeginInfo bi{};
    bi.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO;
    bi.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
    vkBeginCommandBuffer(chosen->cmd, &bi);

    std::vector<uint32_t> buf_slots;
    std::vector<uint32_t> tex_slots;
    record_pending_uploads_into_cmd(chosen->cmd, buf_slots, tex_slots);

    vkEndCommandBuffer(chosen->cmd);

    const uint64_t sig_val = ++submitted_timeline_;
    chosen->timeline_value = sig_val;

    if (timeline_sem_ok_ && timeline_sem_ != VK_NULL_HANDLE) {
        VkTimelineSemaphoreSubmitInfo tssi{};
        tssi.sType                     = VK_STRUCTURE_TYPE_TIMELINE_SEMAPHORE_SUBMIT_INFO;
        tssi.signalSemaphoreValueCount = 1u;
        tssi.pSignalSemaphoreValues    = &sig_val;

        VkSubmitInfo si{};
        si.sType                = VK_STRUCTURE_TYPE_SUBMIT_INFO;
        si.pNext                = &tssi;
        si.commandBufferCount   = 1u;
        si.pCommandBuffers      = &chosen->cmd;
        si.signalSemaphoreCount = 1u;
        si.pSignalSemaphores    = &timeline_sem_;
        vkQueueSubmit(queue_, 1u, &si, VK_NULL_HANDLE);
    } else {
        // Fallback when timeline semaphore is unavailable (should never happen on Vulkan 1.2+)
        VkSubmitInfo si{};
        si.sType              = VK_STRUCTURE_TYPE_SUBMIT_INFO;
        si.commandBufferCount = 1u;
        si.pCommandBuffers    = &chosen->cmd;
        vkQueueSubmit(queue_, 1u, &si, VK_NULL_HANDLE);
        vkQueueWaitIdle(queue_);
        ++sync_fence_stall_count_;
    }

    ++async_batches_submitted_;
    ring_flushed_pos_ = ring_write_pos_;
    in_flight_batches_.push_back(RingBatch{sig_val, ring_write_pos_});

    for (uint32_t idx : buf_slots) {
        if (idx < buffers_.size() && buffers_[idx].alive) {
            buffers_[idx].res.last_upload_timeline = std::max(buffers_[idx].res.last_upload_timeline, sig_val);
        }
    }
    for (uint32_t idx : tex_slots) {
        if (idx < textures_.size() && textures_[idx].alive) {
            textures_[idx].res.last_upload_timeline = std::max(textures_[idx].res.last_upload_timeline, sig_val);
        }
    }
    for (auto& ov : pending_overflows_) {
        in_flight_overflows_.push_back(InFlightOverflow{ov.buf, ov.suballoc, sig_val});
    }
    pending_overflows_.clear();
}

void T1VulkanDevice::wait_async_uploads() {
    if (!initialized_) return;
    if (!pending_uploads_.empty() || !pending_overflows_.empty()) {
        flush_async_uploads();
    }
    if (timeline_sem_ok_ && timeline_sem_ != VK_NULL_HANDLE && submitted_timeline_ > 0u) {
        VkSemaphoreWaitInfo wi{};
        wi.sType          = VK_STRUCTURE_TYPE_SEMAPHORE_WAIT_INFO;
        wi.semaphoreCount = 1u;
        wi.pSemaphores    = &timeline_sem_;
        wi.pValues        = &submitted_timeline_;
        vkWaitSemaphores(dev_, &wi, UINT64_MAX);
    } else if (dev_ != VK_NULL_HANDLE) {
        vkQueueWaitIdle(queue_);
    }
    reclaim_completed_uploads();
}

// =========================================================================
// Legacy Synchronous Upload Helpers (Setup-Time Compatibility)
// =========================================================================
bool T1VulkanDevice::upload_buffer_sync(BufferHandle dst_h, const void* data, uint64_t bytes, uint64_t dst_offset) {
    auto* dst = try_get_buffer(dst_h);
    if (!dst) {
        last_error_ = "[ae::gfx::T1] upload_buffer_sync: invalid destination buffer handle";
        return false;
    }
    if (bytes == 0u || !data) {
        last_error_ = "[ae::gfx::T1] upload_buffer_sync: null data pointer or zero byte count";
        return false;
    }
    if (dst_offset + bytes > dst->size) return false;
    if (dst->mapped) {
        std::memcpy(static_cast<uint8_t*>(dst->mapped) + dst_offset, data, bytes);
        return true;
    }
    const VkBuffer dst_buf = dst->buf;
    BufferHandle stg = create_buffer({"t1_stg", bytes, BufferUsage::TransferSrc, MemoryHint::HostShared}, 3);
    auto* stg_res = try_get_buffer(stg);
    if (!stg_res || !stg_res->mapped) {
        destroy_buffer(stg);
        return false;
    }
    const VkBuffer stg_buf = stg_res->buf;
    std::memcpy(stg_res->mapped, data, bytes);
    VkCommandBuffer cmd = begin_setup_cmd();
    VkBufferCopy cpy{0, dst_offset, bytes};
    vkCmdCopyBuffer(cmd, stg_buf, dst_buf, 1, &cpy);
    end_setup_cmd(cmd);
    destroy_buffer(stg);
    return true;
}

bool T1VulkanDevice::upload_texture_bytes_sync(TextureHandle dst_h, const uint8_t* data, uint64_t bytes,
                                               uint32_t width, uint32_t height) {
    auto* dst = try_get_texture(dst_h);
    if (!dst) {
        last_error_ = "[ae::gfx::T1] upload_texture_bytes_sync: invalid destination texture handle";
        return false;
    }
    if (bytes == 0u || !data || width == 0u || height == 0u) {
        last_error_ = "[ae::gfx::T1] upload_texture_bytes_sync: null data pointer or zero extent/bytes";
        return false;
    }
    const VkImage dst_img = dst->img;
    BufferHandle stg = create_buffer({"t1_tex_stg", bytes, BufferUsage::TransferSrc, MemoryHint::HostShared}, 3);
    auto* stg_res = try_get_buffer(stg);
    if (!stg_res || !stg_res->mapped) {
        destroy_buffer(stg);
        return false;
    }
    const VkBuffer stg_buf = stg_res->buf;
    std::memcpy(stg_res->mapped, data, bytes);

    VkCommandBuffer cmd = begin_setup_cmd();
    cmd_transition_image(cmd, dst_img,
                         VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
                         VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT,
                         0, VK_ACCESS_TRANSFER_WRITE_BIT, VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1);

    VkBufferImageCopy region{};
    region.imageSubresource.aspectMask     = VK_IMAGE_ASPECT_COLOR_BIT;
    region.imageSubresource.mipLevel       = 0;
    region.imageSubresource.baseArrayLayer = 0;
    region.imageSubresource.layerCount     = 1;
    region.imageExtent                     = {width, height, 1};
    vkCmdCopyBufferToImage(cmd, stg_buf, dst_img, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, 1, &region);

    cmd_transition_image(cmd, dst_img,
                         VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
                         VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT | VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                         VK_ACCESS_TRANSFER_WRITE_BIT, VK_ACCESS_SHADER_READ_BIT, VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1);
    end_setup_cmd(cmd);
    destroy_buffer(stg);
    return true;
}

bool T1VulkanDevice::upload_texture_rgba8_sync(TextureHandle dst_h, const uint8_t* rgba8, uint32_t width, uint32_t height) {
    return upload_texture_bytes_sync(dst_h, rgba8, static_cast<uint64_t>(width) * height * 4u, width, height);
}

VkShaderModule T1VulkanDevice::load_spv_file(const std::string& path) {
    if (dev_ == VK_NULL_HANDLE) {
        last_error_ = "[ae::gfx::T1] load_spv_file called on uninitialized device";
        return VK_NULL_HANDLE;
    }
    std::ifstream ifs(path, std::ios::binary | std::ios::ate);
    if (!ifs) {
        last_error_ = "[ae::gfx::T1] Failed to open SPIR-V: " + path;
        return VK_NULL_HANDLE;
    }
    const auto sz = static_cast<size_t>(ifs.tellg());
    if (sz == 0u) {
        last_error_ = "[ae::gfx::T1] Empty SPIR-V file: " + path;
        return VK_NULL_HANDLE;
    }
    ifs.seekg(0);
    std::vector<uint32_t> words((sz + 3u) / 4u, 0u);
    ifs.read(reinterpret_cast<char*>(words.data()), static_cast<std::streamsize>(sz));

    VkShaderModuleCreateInfo smci{};
    smci.sType    = VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO;
    smci.codeSize = words.size() * sizeof(uint32_t);
    smci.pCode    = words.data();
    VkShaderModule mod = VK_NULL_HANDLE;
    if (vkCreateShaderModule(dev_, &smci, nullptr, &mod) != VK_SUCCESS) {
        last_error_ = "[ae::gfx::T1] vkCreateShaderModule(" + path + ") failed";
        return VK_NULL_HANDLE;
    }
    return mod;
}

T1FrameSyncSlot& T1VulkanDevice::acquire_frame_slot(uint64_t frame_index) {
    auto& slot = slots_[static_cast<size_t>(frame_index % slots_.size())];
    // Per-frame fence synchronization ONLY — ZERO vkDeviceWaitIdle in render loop!
    const VkResult wres = vkWaitForFences(dev_, 1, &slot.in_flight, VK_TRUE, UINT64_MAX);
    if (wres != VK_SUCCESS) {
        std::fprintf(stderr, "[ae::gfx::T1] vkWaitForFences(acquire frame=%llu) returned %d\n",
                     static_cast<unsigned long long>(frame_index), static_cast<int>(wres));
    }
    vkResetFences(dev_, 1, &slot.in_flight);
    vkResetCommandBuffer(slot.cmd, 0);

    reclaim_completed_uploads();

    VkCommandBufferBeginInfo bi{};
    bi.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO;
    bi.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
    vkBeginCommandBuffer(slot.cmd, &bi);
    vkCmdResetQueryPool(slot.cmd, slot.timestamp_pool, 0, kMaxTimestampQueries);

    // Record all queued async uploads directly at the start of this frame's command buffer (0 sync stall!)
    record_pending_uploads_to_slot(slot);
    return slot;
}

void T1VulkanDevice::submit_frame_slot(T1FrameSyncSlot& slot, bool wait_swapchain_sem, bool signal_swapchain_sem) {
    vkEndCommandBuffer(slot.cmd);

    const uint64_t sig_val = ++submitted_timeline_;
    last_frame_timeline_   = sig_val;

    VkPipelineStageFlags wait_stage = VK_PIPELINE_STAGE_TRANSFER_BIT;
    VkSemaphore signal_sems[2]{};
    uint64_t    signal_vals[2]{};
    uint32_t    signal_cnt = 0u;
    if (timeline_sem_ok_ && timeline_sem_ != VK_NULL_HANDLE) {
        signal_sems[signal_cnt] = timeline_sem_;
        signal_vals[signal_cnt] = sig_val;
        ++signal_cnt;
    }
    if (signal_swapchain_sem) {
        signal_sems[signal_cnt] = slot.render_finished;
        signal_vals[signal_cnt] = 0u;
        ++signal_cnt;
    }

    uint64_t wait_val = 0u;
    VkTimelineSemaphoreSubmitInfo tssi{};
    tssi.sType                     = VK_STRUCTURE_TYPE_TIMELINE_SEMAPHORE_SUBMIT_INFO;
    tssi.waitSemaphoreValueCount   = wait_swapchain_sem ? 1u : 0u;
    tssi.pWaitSemaphoreValues      = wait_swapchain_sem ? &wait_val : nullptr;
    tssi.signalSemaphoreValueCount = signal_cnt;
    tssi.pSignalSemaphoreValues    = (signal_cnt > 0u) ? signal_vals : nullptr;

    VkSubmitInfo si{};
    si.sType                = VK_STRUCTURE_TYPE_SUBMIT_INFO;
    si.pNext                = (timeline_sem_ok_ && timeline_sem_ != VK_NULL_HANDLE) ? &tssi : nullptr;
    si.commandBufferCount   = 1;
    si.pCommandBuffers      = &slot.cmd;
    if (wait_swapchain_sem) {
        si.waitSemaphoreCount = 1;
        si.pWaitSemaphores    = &slot.image_available;
        si.pWaitDstStageMask  = &wait_stage;
    }
    if (signal_cnt > 0u) {
        si.signalSemaphoreCount = signal_cnt;
        si.pSignalSemaphores    = signal_sems;
    }
    const VkResult qres = vkQueueSubmit(queue_, 1, &si, slot.in_flight);
    if (qres != VK_SUCCESS) {
        std::fprintf(stderr, "[ae::gfx::T1] vkQueueSubmit(frame timeline=%llu) returned %d\n",
                     static_cast<unsigned long long>(sig_val), static_cast<int>(qres));
    }
    slot.submitted_once = true;

    // Commit attached async uploads to in-flight reclamation tracking
    if (slot.has_attached_uploads) {
        ++async_batches_submitted_;
        in_flight_batches_.push_back(RingBatch{sig_val, slot.attached_ring_end});
        for (uint32_t idx : slot.attached_buf_slots) {
            if (idx < buffers_.size() && buffers_[idx].alive) {
                buffers_[idx].res.last_upload_timeline = std::max(buffers_[idx].res.last_upload_timeline, sig_val);
                buffers_[idx].res.in_pending_slot      = false;
            }
        }
        for (uint32_t idx : slot.attached_tex_slots) {
            if (idx < textures_.size() && textures_[idx].alive) {
                textures_[idx].res.last_upload_timeline = std::max(textures_[idx].res.last_upload_timeline, sig_val);
                textures_[idx].res.in_pending_slot      = false;
            }
        }
        for (auto& ov : slot.attached_overflows) {
            in_flight_overflows_.push_back(InFlightOverflow{ov.buf, ov.suballoc, sig_val});
        }
        slot.attached_buf_slots.clear();
        slot.attached_tex_slots.clear();
        slot.attached_overflows.clear();
        slot.has_attached_uploads = false;
    }
}

void T1VulkanDevice::wait_frame_slot(T1FrameSyncSlot& slot) {
    const VkResult wres = vkWaitForFences(dev_, 1, &slot.in_flight, VK_TRUE, UINT64_MAX);
    if (wres != VK_SUCCESS) {
        std::fprintf(stderr, "[ae::gfx::T1] vkWaitForFences(wait_frame_slot) returned %d\n",
                     static_cast<int>(wres));
    }
    reclaim_completed_uploads();
}

bool T1VulkanDevice::read_slot_timestamps_ms(const T1FrameSyncSlot& slot, uint32_t count,
                                             std::vector<double>& out_ms) const {
    out_ms.clear();
    if (!slot.submitted_once || count == 0 || count > kMaxTimestampQueries) return false;
    std::vector<uint64_t> ticks(count, 0u);
    VkResult res = vkGetQueryPoolResults(
        dev_, slot.timestamp_pool, 0, count,
        ticks.size() * sizeof(uint64_t), ticks.data(), sizeof(uint64_t),
        VK_QUERY_RESULT_64_BIT | VK_QUERY_RESULT_WAIT_BIT);
    if (res != VK_SUCCESS) return false;

    const double ns_to_ms = static_cast<double>(props_.limits.timestampPeriod) * 1e-6;
    out_ms.resize(count);
    for (uint32_t i = 0; i < count; ++i) {
        out_ms[i] = static_cast<double>(ticks[i]) * ns_to_ms;
    }
    return true;
}

bool T1VulkanDevice::acquire_swapchain_image(T1FrameSyncSlot& slot, uint32_t& out_image_index) {
    if (!swapchain_.active) return false;
    VkResult res = vkAcquireNextImageKHR(dev_, swapchain_.swapchain, UINT64_MAX,
                                         slot.image_available, VK_NULL_HANDLE, &out_image_index);
    return (res == VK_SUCCESS || res == VK_SUBOPTIMAL_KHR);
}

bool T1VulkanDevice::present_swapchain_image(T1FrameSyncSlot& slot, uint32_t image_index) {
    if (!swapchain_.active) return false;
    VkPresentInfoKHR pi{};
    pi.sType              = VK_STRUCTURE_TYPE_PRESENT_INFO_KHR;
    pi.waitSemaphoreCount = 1;
    pi.pWaitSemaphores    = &slot.render_finished;
    pi.swapchainCount     = 1;
    pi.pSwapchains        = &swapchain_.swapchain;
    pi.pImageIndices      = &image_index;
    VkResult res = vkQueuePresentKHR(queue_, &pi);
    return (res == VK_SUCCESS || res == VK_SUBOPTIMAL_KHR);
}

VkCommandBuffer T1VulkanDevice::begin_setup_cmd() {
    // Ensure any pending async uploads are submitted before setup commands (e.g., BLAS build / VBO clone)
    if (!pending_uploads_.empty() || !pending_overflows_.empty()) {
        flush_async_uploads();
    }
    VkCommandBufferAllocateInfo ai{};
    ai.sType              = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO;
    ai.commandPool        = setup_pool_;
    ai.level              = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
    ai.commandBufferCount = 1;
    VkCommandBuffer cmd = VK_NULL_HANDLE;
    vkAllocateCommandBuffers(dev_, &ai, &cmd);
    VkCommandBufferBeginInfo bi{};
    bi.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO;
    bi.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
    vkBeginCommandBuffer(cmd, &bi);
    return cmd;
}

void T1VulkanDevice::end_setup_cmd(VkCommandBuffer cmd) {
    vkEndCommandBuffer(cmd);
    VkFenceCreateInfo fci{};
    fci.sType = VK_STRUCTURE_TYPE_FENCE_CREATE_INFO;
    VkFence f = VK_NULL_HANDLE;
    vkCreateFence(dev_, &fci, nullptr, &f);

    VkSubmitInfo si{};
    si.sType              = VK_STRUCTURE_TYPE_SUBMIT_INFO;
    si.commandBufferCount = 1;
    si.pCommandBuffers    = &cmd;
    vkQueueSubmit(queue_, 1, &si, f);
    vkWaitForFences(dev_, 1, &f, VK_TRUE, UINT64_MAX);
    ++sync_fence_stall_count_;
    vkDestroyFence(dev_, f, nullptr);
    vkFreeCommandBuffers(dev_, setup_pool_, 1, &cmd);
    reclaim_completed_uploads();
}

void T1VulkanDevice::cmd_transition_image(
    VkCommandBuffer cmd, VkImage img,
    VkImageLayout old_l, VkImageLayout new_l,
    VkPipelineStageFlags src_stage, VkPipelineStageFlags dst_stage,
    VkAccessFlags src_access, VkAccessFlags dst_access,
    VkImageAspectFlags aspect,
    uint32_t base_mip, uint32_t mip_count,
    uint32_t base_layer, uint32_t layer_count) {
    VkImageMemoryBarrier b{};
    b.sType                           = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER;
    b.oldLayout                       = old_l;
    b.newLayout                       = new_l;
    b.srcQueueFamilyIndex             = VK_QUEUE_FAMILY_IGNORED;
    b.dstQueueFamilyIndex             = VK_QUEUE_FAMILY_IGNORED;
    b.image                           = img;
    b.subresourceRange.aspectMask     = aspect;
    b.subresourceRange.baseMipLevel   = base_mip;
    b.subresourceRange.levelCount     = mip_count;
    b.subresourceRange.baseArrayLayer = base_layer;
    b.subresourceRange.layerCount     = layer_count;
    b.srcAccessMask                   = src_access;
    b.dstAccessMask                   = dst_access;
    vkCmdPipelineBarrier(cmd, src_stage, dst_stage, 0, 0, nullptr, 0, nullptr, 1, &b);
}

void T1VulkanDevice::cmd_buffer_barrier(
    VkCommandBuffer cmd, VkBuffer buf,
    VkPipelineStageFlags src_stage, VkPipelineStageFlags dst_stage,
    VkAccessFlags src_access, VkAccessFlags dst_access,
    VkDeviceSize offset, VkDeviceSize size) {
    VkBufferMemoryBarrier b{};
    b.sType               = VK_STRUCTURE_TYPE_BUFFER_MEMORY_BARRIER;
    b.srcAccessMask       = src_access;
    b.dstAccessMask       = dst_access;
    b.srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
    b.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
    b.buffer              = buf;
    b.offset              = offset;
    b.size                = size;
    vkCmdPipelineBarrier(cmd, src_stage, dst_stage, 0, 0, nullptr, 1, &b, 0, nullptr);
}

void T1VulkanDevice::cmd_memory_barrier(
    VkCommandBuffer cmd,
    VkPipelineStageFlags src_stage, VkPipelineStageFlags dst_stage,
    VkAccessFlags src_access, VkAccessFlags dst_access) {
    VkMemoryBarrier mb{};
    mb.sType         = VK_STRUCTURE_TYPE_MEMORY_BARRIER;
    mb.srcAccessMask = src_access;
    mb.dstAccessMask = dst_access;
    vkCmdPipelineBarrier(cmd, src_stage, dst_stage, 0, 1, &mb, 0, nullptr, 0, nullptr);
}

} // namespace ae::gfx
