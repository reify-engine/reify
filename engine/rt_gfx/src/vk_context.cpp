#include "vk_context.hpp"
#include <cstdio>
#include <cstring>
#include <fstream>
#include <stdexcept>

namespace ae::rt_gfx {

namespace {
void vkCheck(VkResult res, const char* expr) {
    if (res != VK_SUCCESS) {
        throw std::runtime_error(std::string("Vulkan error ") + std::to_string(res) + " at " + expr);
    }
}
#define AE_VK_CHECK(x) vkCheck((x), #x)
} // namespace

void VkContext::init() {
    VkApplicationInfo appInfo{};
    appInfo.sType = VK_STRUCTURE_TYPE_APPLICATION_INFO;
    appInfo.pApplicationName = "ae_rt_gfx";
    appInfo.applicationVersion = VK_MAKE_VERSION(1, 0, 0);
    appInfo.pEngineName = "AgentEngineRT";
    appInfo.engineVersion = VK_MAKE_VERSION(1, 0, 0);
    appInfo.apiVersion = VK_API_VERSION_1_3;

    VkInstanceCreateInfo ici{};
    ici.sType = VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO;
    ici.pApplicationInfo = &appInfo;
    AE_VK_CHECK(vkCreateInstance(&ici, nullptr, &instance));

    uint32_t devCount = 0;
    AE_VK_CHECK(vkEnumeratePhysicalDevices(instance, &devCount, nullptr));
    if (devCount == 0) throw std::runtime_error("No Vulkan physical devices found");
    std::vector<VkPhysicalDevice> devs(devCount);
    AE_VK_CHECK(vkEnumeratePhysicalDevices(instance, &devCount, devs.data()));

    for (VkPhysicalDevice pd : devs) {
        VkPhysicalDeviceProperties props{};
        vkGetPhysicalDeviceProperties(pd, &props);
        std::string name(props.deviceName);
        if (props.deviceType == VK_PHYSICAL_DEVICE_TYPE_DISCRETE_GPU &&
            name.find("llvmpipe") == std::string::npos) {
            physDev = pd;
            deviceName = name;
            apiMajor = VK_API_VERSION_MAJOR(props.apiVersion);
            apiMinor = VK_API_VERSION_MINOR(props.apiVersion);
            apiPatch = VK_API_VERSION_PATCH(props.apiVersion);
            timestampPeriodNs = props.limits.timestampPeriod;
            break;
        }
    }
    if (physDev == VK_NULL_HANDLE) {
        throw std::runtime_error("No discrete hardware GPU available for RTGI renderer");
    }

    VkPhysicalDeviceMemoryProperties memProps{};
    vkGetPhysicalDeviceMemoryProperties(physDev, &memProps);
    totalVramBytes = 0;
    for (uint32_t i = 0; i < memProps.memoryHeapCount; ++i) {
        if (memProps.memoryHeaps[i].flags & VK_MEMORY_HEAP_DEVICE_LOCAL_BIT) {
            totalVramBytes += memProps.memoryHeaps[i].size;
        }
    }

    uint32_t qfCount = 0;
    vkGetPhysicalDeviceQueueFamilyProperties(physDev, &qfCount, nullptr);
    std::vector<VkQueueFamilyProperties> qfs(qfCount);
    vkGetPhysicalDeviceQueueFamilyProperties(physDev, &qfCount, qfs.data());
    bool foundQF = false;
    for (uint32_t i = 0; i < qfCount; ++i) {
        VkQueueFlags req = VK_QUEUE_COMPUTE_BIT | VK_QUEUE_TRANSFER_BIT;
        if ((qfs[i].queueFlags & req) == req) {
            queueFamily = i;
            foundQF = true;
            break;
        }
    }
    if (!foundQF) throw std::runtime_error("No compute+transfer queue family found");

    const std::vector<const char*> extensions = {
        VK_KHR_ACCELERATION_STRUCTURE_EXTENSION_NAME,
        VK_KHR_RAY_QUERY_EXTENSION_NAME,
        VK_KHR_DEFERRED_HOST_OPERATIONS_EXTENSION_NAME
    };

    VkPhysicalDeviceRayQueryFeaturesKHR rqFeat{};
    rqFeat.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_RAY_QUERY_FEATURES_KHR;
    rqFeat.rayQuery = VK_TRUE;

    VkPhysicalDeviceAccelerationStructureFeaturesKHR asFeat{};
    asFeat.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_ACCELERATION_STRUCTURE_FEATURES_KHR;
    asFeat.pNext = &rqFeat;
    asFeat.accelerationStructure = VK_TRUE;

    VkPhysicalDeviceVulkan13Features v13Feat{};
    v13Feat.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_3_FEATURES;
    v13Feat.pNext = &asFeat;
    v13Feat.synchronization2 = VK_TRUE;

    VkPhysicalDeviceVulkan12Features v12Feat{};
    v12Feat.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_2_FEATURES;
    v12Feat.pNext = &v13Feat;
    v12Feat.bufferDeviceAddress = VK_TRUE;
    v12Feat.scalarBlockLayout = VK_TRUE;

    VkPhysicalDeviceFeatures2 feat2{};
    feat2.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2;
    feat2.pNext = &v12Feat;
    feat2.features.shaderInt64 = VK_TRUE;

    float qPrio = 1.0f;
    VkDeviceQueueCreateInfo qci{};
    qci.sType = VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO;
    qci.queueFamilyIndex = queueFamily;
    qci.queueCount = 1;
    qci.pQueuePriorities = &qPrio;

    VkDeviceCreateInfo dci{};
    dci.sType = VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO;
    dci.pNext = &feat2;
    dci.queueCreateInfoCount = 1;
    dci.pQueueCreateInfos = &qci;
    dci.enabledExtensionCount = static_cast<uint32_t>(extensions.size());
    dci.ppEnabledExtensionNames = extensions.data();
    AE_VK_CHECK(vkCreateDevice(physDev, &dci, nullptr, &device));
    vkGetDeviceQueue(device, queueFamily, 0, &queue);
    hasRayQuery = true;

    pfnGetBufferDeviceAddress = reinterpret_cast<PFN_vkGetBufferDeviceAddress>(
        vkGetDeviceProcAddr(device, "vkGetBufferDeviceAddress"));
    pfnCreateAccelerationStructureKHR = reinterpret_cast<PFN_vkCreateAccelerationStructureKHR>(
        vkGetDeviceProcAddr(device, "vkCreateAccelerationStructureKHR"));
    pfnDestroyAccelerationStructureKHR = reinterpret_cast<PFN_vkDestroyAccelerationStructureKHR>(
        vkGetDeviceProcAddr(device, "vkDestroyAccelerationStructureKHR"));
    pfnGetAccelerationStructureBuildSizesKHR = reinterpret_cast<PFN_vkGetAccelerationStructureBuildSizesKHR>(
        vkGetDeviceProcAddr(device, "vkGetAccelerationStructureBuildSizesKHR"));
    pfnCmdBuildAccelerationStructuresKHR = reinterpret_cast<PFN_vkCmdBuildAccelerationStructuresKHR>(
        vkGetDeviceProcAddr(device, "vkCmdBuildAccelerationStructuresKHR"));
    pfnGetAccelerationStructureDeviceAddressKHR = reinterpret_cast<PFN_vkGetAccelerationStructureDeviceAddressKHR>(
        vkGetDeviceProcAddr(device, "vkGetAccelerationStructureDeviceAddressKHR"));

    VkCommandPoolCreateInfo cpci{};
    cpci.sType = VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO;
    cpci.queueFamilyIndex = queueFamily;
    cpci.flags = VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT;
    AE_VK_CHECK(vkCreateCommandPool(device, &cpci, nullptr, &cmdPool));

    VkQueryPoolCreateInfo qpci{};
    qpci.sType = VK_STRUCTURE_TYPE_QUERY_POOL_CREATE_INFO;
    qpci.queryType = VK_QUERY_TYPE_TIMESTAMP;
    qpci.queryCount = 32;
    AE_VK_CHECK(vkCreateQueryPool(device, &qpci, nullptr, &queryPool));

    VkSamplerCreateInfo sci{};
    sci.sType = VK_STRUCTURE_TYPE_SAMPLER_CREATE_INFO;
    sci.magFilter = VK_FILTER_LINEAR;
    sci.minFilter = VK_FILTER_LINEAR;
    sci.addressModeU = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE;
    sci.addressModeV = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE;
    sci.addressModeW = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE;
    AE_VK_CHECK(vkCreateSampler(device, &sci, nullptr, &linearSampler));
}

void VkContext::shutdown() {
    if (device != VK_NULL_HANDLE) {
        vkDeviceWaitIdle(device);
        if (linearSampler != VK_NULL_HANDLE) vkDestroySampler(device, linearSampler, nullptr);
        if (queryPool != VK_NULL_HANDLE) vkDestroyQueryPool(device, queryPool, nullptr);
        if (cmdPool != VK_NULL_HANDLE) vkDestroyCommandPool(device, cmdPool, nullptr);
        vkDestroyDevice(device, nullptr);
        device = VK_NULL_HANDLE;
    }
    if (instance != VK_NULL_HANDLE) {
        vkDestroyInstance(instance, nullptr);
        instance = VK_NULL_HANDLE;
    }
}

uint32_t VkContext::findMemoryType(uint32_t typeFilter, VkMemoryPropertyFlags props) const {
    VkPhysicalDeviceMemoryProperties mp{};
    vkGetPhysicalDeviceMemoryProperties(physDev, &mp);
    for (uint32_t i = 0; i < mp.memoryTypeCount; ++i) {
        if ((typeFilter & (1u << i)) && (mp.memoryTypes[i].propertyFlags & props) == props) {
            return i;
        }
    }
    throw std::runtime_error("Failed to find matching Vulkan memory type");
}

GpuBuffer VkContext::createBuffer(VkDeviceSize size, VkBufferUsageFlags usage,
                                  VkMemoryPropertyFlags memProps, bool deviceAddr) {
    GpuBuffer buf{};
    buf.size = size;
    VkBufferCreateInfo bci{};
    bci.sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO;
    bci.size = size;
    bci.usage = usage | (deviceAddr ? VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT : 0);
    bci.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
    AE_VK_CHECK(vkCreateBuffer(device, &bci, nullptr, &buf.handle));

    VkMemoryRequirements mr{};
    vkGetBufferMemoryRequirements(device, buf.handle, &mr);

    VkMemoryAllocateFlagsInfo mafi{};
    mafi.sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_FLAGS_INFO;
    mafi.flags = deviceAddr ? VK_MEMORY_ALLOCATE_DEVICE_ADDRESS_BIT : 0;

    VkMemoryAllocateInfo mai{};
    mai.sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO;
    mai.pNext = deviceAddr ? &mafi : nullptr;
    mai.allocationSize = mr.size;
    mai.memoryTypeIndex = findMemoryType(mr.memoryTypeBits, memProps);
    AE_VK_CHECK(vkAllocateMemory(device, &mai, nullptr, &buf.memory));
    AE_VK_CHECK(vkBindBufferMemory(device, buf.handle, buf.memory, 0));
    buf.allocSize = mr.size;
    allocatedBytes += mr.size;

    if (memProps & VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT) {
        AE_VK_CHECK(vkMapMemory(device, buf.memory, 0, size, 0, &buf.mapped));
    }
    if (deviceAddr) {
        VkBufferDeviceAddressInfo bdai{};
        bdai.sType = VK_STRUCTURE_TYPE_BUFFER_DEVICE_ADDRESS_INFO;
        bdai.buffer = buf.handle;
        buf.address = pfnGetBufferDeviceAddress(device, &bdai);
    }
    return buf;
}

void VkContext::destroyBuffer(GpuBuffer& buf) {
    if (buf.handle != VK_NULL_HANDLE) {
        if (buf.mapped) {
            vkUnmapMemory(device, buf.memory);
            buf.mapped = nullptr;
        }
        vkDestroyBuffer(device, buf.handle, nullptr);
        vkFreeMemory(device, buf.memory, nullptr);
        allocatedBytes = (allocatedBytes >= buf.allocSize) ? (allocatedBytes - buf.allocSize) : 0;
        buf = {};
    }
}

GpuImage VkContext::createImage(uint32_t w, uint32_t h, VkFormat fmt, VkImageUsageFlags usage) {
    GpuImage img{};
    img.width = w;
    img.height = h;
    img.format = fmt;
    VkImageCreateInfo ici{};
    ici.sType = VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO;
    ici.imageType = VK_IMAGE_TYPE_2D;
    ici.format = fmt;
    ici.extent = {w, h, 1};
    ici.mipLevels = 1;
    ici.arrayLayers = 1;
    ici.samples = VK_SAMPLE_COUNT_1_BIT;
    ici.tiling = VK_IMAGE_TILING_OPTIMAL;
    ici.usage = usage;
    ici.initialLayout = VK_IMAGE_LAYOUT_UNDEFINED;
    AE_VK_CHECK(vkCreateImage(device, &ici, nullptr, &img.handle));

    VkMemoryRequirements mr{};
    vkGetImageMemoryRequirements(device, img.handle, &mr);
    VkMemoryAllocateInfo mai{};
    mai.sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO;
    mai.allocationSize = mr.size;
    mai.memoryTypeIndex = findMemoryType(mr.memoryTypeBits, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
    AE_VK_CHECK(vkAllocateMemory(device, &mai, nullptr, &img.memory));
    AE_VK_CHECK(vkBindImageMemory(device, img.handle, img.memory, 0));
    img.allocSize = mr.size;
    allocatedBytes += mr.size;

    VkImageViewCreateInfo ivci{};
    ivci.sType = VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO;
    ivci.image = img.handle;
    ivci.viewType = VK_IMAGE_VIEW_TYPE_2D;
    ivci.format = fmt;
    ivci.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1};
    AE_VK_CHECK(vkCreateImageView(device, &ivci, nullptr, &img.view));
    return img;
}

void VkContext::destroyImage(GpuImage& img) {
    if (img.view != VK_NULL_HANDLE) vkDestroyImageView(device, img.view, nullptr);
    if (img.handle != VK_NULL_HANDLE) vkDestroyImage(device, img.handle, nullptr);
    if (img.memory != VK_NULL_HANDLE) {
        vkFreeMemory(device, img.memory, nullptr);
        allocatedBytes = (allocatedBytes >= img.allocSize) ? (allocatedBytes - img.allocSize) : 0;
    }
    img = {};
}

VkShaderModule VkContext::loadShaderModule(const std::string& spvPath) {
    std::ifstream f(spvPath, std::ios::binary | std::ios::ate);
    if (!f) throw std::runtime_error("Failed to open SPIR-V shader: " + spvPath);
    size_t sz = static_cast<size_t>(f.tellg());
    std::vector<uint32_t> code((sz + 3) / 4);
    f.seekg(0);
    f.read(reinterpret_cast<char*>(code.data()), static_cast<std::streamsize>(sz));

    VkShaderModuleCreateInfo smci{};
    smci.sType = VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO;
    smci.codeSize = sz;
    smci.pCode = code.data();
    VkShaderModule mod = VK_NULL_HANDLE;
    AE_VK_CHECK(vkCreateShaderModule(device, &smci, nullptr, &mod));
    return mod;
}

VkCommandBuffer VkContext::beginSingleTime() {
    VkCommandBufferAllocateInfo ai{};
    ai.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO;
    ai.commandPool = cmdPool;
    ai.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
    ai.commandBufferCount = 1;
    VkCommandBuffer cmd = VK_NULL_HANDLE;
    AE_VK_CHECK(vkAllocateCommandBuffers(device, &ai, &cmd));

    VkCommandBufferBeginInfo bi{};
    bi.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO;
    bi.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
    AE_VK_CHECK(vkBeginCommandBuffer(cmd, &bi));
    return cmd;
}

void VkContext::endSingleTime(VkCommandBuffer cmd) {
    AE_VK_CHECK(vkEndCommandBuffer(cmd));
    VkSubmitInfo si{};
    si.sType = VK_STRUCTURE_TYPE_SUBMIT_INFO;
    si.commandBufferCount = 1;
    si.pCommandBuffers = &cmd;
    AE_VK_CHECK(vkQueueSubmit(queue, 1, &si, VK_NULL_HANDLE));
    AE_VK_CHECK(vkQueueWaitIdle(queue));
    vkFreeCommandBuffers(device, cmdPool, 1, &cmd);
}

void VkContext::transitionImage(VkCommandBuffer cmd, VkImage img,
                                VkImageLayout oldLayout, VkImageLayout newLayout,
                                VkAccessFlags srcAccess, VkAccessFlags dstAccess,
                                VkPipelineStageFlags srcStage, VkPipelineStageFlags dstStage) {
    VkImageMemoryBarrier b{};
    b.sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER;
    b.oldLayout = oldLayout;
    b.newLayout = newLayout;
    b.srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
    b.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
    b.image = img;
    b.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1};
    b.srcAccessMask = srcAccess;
    b.dstAccessMask = dstAccess;
    vkCmdPipelineBarrier(cmd, srcStage, dstStage, 0, 0, nullptr, 0, nullptr, 1, &b);
}

void VkContext::destroyAccelStruct(AccelStruct& as) {
    if (as.handle != VK_NULL_HANDLE) {
        pfnDestroyAccelerationStructureKHR(device, as.handle, nullptr);
        as.handle = VK_NULL_HANDLE;
    }
    destroyBuffer(as.buffer);
    as.address = 0;
}

void VkContext::buildBlasAndTlas(const GpuBuffer& vtxBuf, uint32_t vtxCount,
                                 const GpuBuffer& idxBuf, uint32_t triCount,
                                 AccelStruct& outBlas, AccelStruct& outTlas) {
    destroyAccelStruct(outTlas);
    destroyAccelStruct(outBlas);

    // 1. Build BLAS
    VkAccelerationStructureGeometryTrianglesDataKHR tris{};
    tris.sType = VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_GEOMETRY_TRIANGLES_DATA_KHR;
    tris.vertexFormat = VK_FORMAT_R32G32B32_SFLOAT;
    tris.vertexData.deviceAddress = vtxBuf.address;
    tris.vertexStride = sizeof(Vertex);
    tris.maxVertex = vtxCount - 1;
    tris.indexType = VK_INDEX_TYPE_UINT32;
    tris.indexData.deviceAddress = idxBuf.address;

    VkAccelerationStructureGeometryKHR geom{};
    geom.sType = VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_GEOMETRY_KHR;
    geom.flags = VK_GEOMETRY_OPAQUE_BIT_KHR;
    geom.geometryType = VK_GEOMETRY_TYPE_TRIANGLES_KHR;
    geom.geometry.triangles = tris;

    VkAccelerationStructureBuildGeometryInfoKHR bgi{};
    bgi.sType = VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_BUILD_GEOMETRY_INFO_KHR;
    bgi.type = VK_ACCELERATION_STRUCTURE_TYPE_BOTTOM_LEVEL_KHR;
    bgi.flags = VK_BUILD_ACCELERATION_STRUCTURE_PREFER_FAST_TRACE_BIT_KHR;
    bgi.geometryCount = 1;
    bgi.pGeometries = &geom;

    VkAccelerationStructureBuildSizesInfoKHR bsi{};
    bsi.sType = VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_BUILD_SIZES_INFO_KHR;
    pfnGetAccelerationStructureBuildSizesKHR(device, VK_ACCELERATION_STRUCTURE_BUILD_TYPE_DEVICE_KHR,
                                             &bgi, &triCount, &bsi);

    outBlas.buffer = createBuffer(bsi.accelerationStructureSize,
                                  VK_BUFFER_USAGE_ACCELERATION_STRUCTURE_STORAGE_BIT_KHR,
                                  VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT, true);

    VkAccelerationStructureCreateInfoKHR asci{};
    asci.sType = VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_CREATE_INFO_KHR;
    asci.buffer = outBlas.buffer.handle;
    asci.size = bsi.accelerationStructureSize;
    asci.type = VK_ACCELERATION_STRUCTURE_TYPE_BOTTOM_LEVEL_KHR;
    AE_VK_CHECK(pfnCreateAccelerationStructureKHR(device, &asci, nullptr, &outBlas.handle));

    GpuBuffer scratchBlas = createBuffer(bsi.buildScratchSize + 256,
                                         VK_BUFFER_USAGE_STORAGE_BUFFER_BIT,
                                         VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT, true);
    bgi.dstAccelerationStructure = outBlas.handle;
    bgi.scratchData.deviceAddress = (scratchBlas.address + 255u) & ~255ull;

    VkAccelerationStructureBuildRangeInfoKHR br{};
    br.primitiveCount = triCount;
    const VkAccelerationStructureBuildRangeInfoKHR* pBr = &br;

    VkCommandBuffer cmd = beginSingleTime();
    pfnCmdBuildAccelerationStructuresKHR(cmd, 1, &bgi, &pBr);
    VkMemoryBarrier mb{};
    mb.sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER;
    mb.srcAccessMask = VK_ACCESS_ACCELERATION_STRUCTURE_WRITE_BIT_KHR;
    mb.dstAccessMask = VK_ACCESS_ACCELERATION_STRUCTURE_READ_BIT_KHR;
    vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_ACCELERATION_STRUCTURE_BUILD_BIT_KHR,
                         VK_PIPELINE_STAGE_ACCELERATION_STRUCTURE_BUILD_BIT_KHR,
                         0, 1, &mb, 0, nullptr, 0, nullptr);
    endSingleTime(cmd);
    destroyBuffer(scratchBlas);

    VkAccelerationStructureDeviceAddressInfoKHR adai{};
    adai.sType = VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_DEVICE_ADDRESS_INFO_KHR;
    adai.accelerationStructure = outBlas.handle;
    outBlas.address = pfnGetAccelerationStructureDeviceAddressKHR(device, &adai);

    // 2. Build TLAS (single identity instance pointing to BLAS)
    VkAccelerationStructureInstanceKHR inst{};
    inst.transform.matrix[0][0] = 1.0f;
    inst.transform.matrix[1][1] = 1.0f;
    inst.transform.matrix[2][2] = 1.0f;
    inst.instanceCustomIndex = 0;
    inst.mask = 0xFF;
    inst.instanceShaderBindingTableRecordOffset = 0;
    inst.flags = VK_GEOMETRY_INSTANCE_TRIANGLE_FACING_CULL_DISABLE_BIT_KHR;
    inst.accelerationStructureReference = outBlas.address;

    GpuBuffer instBuf = createBuffer(sizeof(inst),
                                     VK_BUFFER_USAGE_ACCELERATION_STRUCTURE_BUILD_INPUT_READ_ONLY_BIT_KHR,
                                     VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT,
                                     true);
    std::memcpy(instBuf.mapped, &inst, sizeof(inst));

    VkAccelerationStructureGeometryInstancesDataKHR instData{};
    instData.sType = VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_GEOMETRY_INSTANCES_DATA_KHR;
    instData.arrayOfPointers = VK_FALSE;
    instData.data.deviceAddress = instBuf.address;

    VkAccelerationStructureGeometryKHR tGeom{};
    tGeom.sType = VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_GEOMETRY_KHR;
    tGeom.geometryType = VK_GEOMETRY_TYPE_INSTANCES_KHR;
    tGeom.geometry.instances = instData;

    VkAccelerationStructureBuildGeometryInfoKHR tBgi{};
    tBgi.sType = VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_BUILD_GEOMETRY_INFO_KHR;
    tBgi.type = VK_ACCELERATION_STRUCTURE_TYPE_TOP_LEVEL_KHR;
    tBgi.flags = VK_BUILD_ACCELERATION_STRUCTURE_PREFER_FAST_TRACE_BIT_KHR;
    tBgi.geometryCount = 1;
    tBgi.pGeometries = &tGeom;

    uint32_t instCount = 1;
    VkAccelerationStructureBuildSizesInfoKHR tBsi{};
    tBsi.sType = VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_BUILD_SIZES_INFO_KHR;
    pfnGetAccelerationStructureBuildSizesKHR(device, VK_ACCELERATION_STRUCTURE_BUILD_TYPE_DEVICE_KHR,
                                             &tBgi, &instCount, &tBsi);

    outTlas.buffer = createBuffer(tBsi.accelerationStructureSize,
                                  VK_BUFFER_USAGE_ACCELERATION_STRUCTURE_STORAGE_BIT_KHR,
                                  VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT, true);

    VkAccelerationStructureCreateInfoKHR tAsci{};
    tAsci.sType = VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_CREATE_INFO_KHR;
    tAsci.buffer = outTlas.buffer.handle;
    tAsci.size = tBsi.accelerationStructureSize;
    tAsci.type = VK_ACCELERATION_STRUCTURE_TYPE_TOP_LEVEL_KHR;
    AE_VK_CHECK(pfnCreateAccelerationStructureKHR(device, &tAsci, nullptr, &outTlas.handle));

    GpuBuffer scratchTlas = createBuffer(tBsi.buildScratchSize + 256,
                                         VK_BUFFER_USAGE_STORAGE_BUFFER_BIT,
                                         VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT, true);
    tBgi.dstAccelerationStructure = outTlas.handle;
    tBgi.scratchData.deviceAddress = (scratchTlas.address + 255u) & ~255ull;

    VkAccelerationStructureBuildRangeInfoKHR tBr{};
    tBr.primitiveCount = 1;
    const VkAccelerationStructureBuildRangeInfoKHR* pTBr = &tBr;

    cmd = beginSingleTime();
    pfnCmdBuildAccelerationStructuresKHR(cmd, 1, &tBgi, &pTBr);
    endSingleTime(cmd);

    destroyBuffer(scratchTlas);
    destroyBuffer(instBuf);
}

} // namespace ae::rt_gfx
