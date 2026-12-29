#pragma once

#include "ae/rt_gfx/types.hpp"
#include <vulkan/vulkan.h>
#include <cstdint>
#include <string>
#include <vector>

namespace ae::rt_gfx {

struct GpuBuffer {
    VkBuffer handle = VK_NULL_HANDLE;
    VkDeviceMemory memory = VK_NULL_HANDLE;
    VkDeviceSize size = 0;
    VkDeviceSize allocSize = 0;
    VkDeviceAddress address = 0;
    void* mapped = nullptr;
};

struct GpuImage {
    VkImage handle = VK_NULL_HANDLE;
    VkDeviceMemory memory = VK_NULL_HANDLE;
    VkImageView view = VK_NULL_HANDLE;
    VkFormat format = VK_FORMAT_UNDEFINED;
    VkDeviceSize allocSize = 0;
    uint32_t width = 0;
    uint32_t height = 0;
};

struct AccelStruct {
    VkAccelerationStructureKHR handle = VK_NULL_HANDLE;
    GpuBuffer buffer;
    VkDeviceAddress address = 0;
};

class VkContext {
public:
    VkInstance instance = VK_NULL_HANDLE;
    VkPhysicalDevice physDev = VK_NULL_HANDLE;
    VkDevice device = VK_NULL_HANDLE;
    VkQueue queue = VK_NULL_HANDLE;
    uint32_t queueFamily = 0;
    VkCommandPool cmdPool = VK_NULL_HANDLE;
    VkQueryPool queryPool = VK_NULL_HANDLE;
    VkSampler linearSampler = VK_NULL_HANDLE;

    std::string deviceName;
    uint32_t apiMajor = 0, apiMinor = 0, apiPatch = 0;
    uint64_t totalVramBytes = 0;
    uint64_t allocatedBytes = 0;
    float timestampPeriodNs = 1.0f;
    bool hasRayQuery = false;

    PFN_vkGetBufferDeviceAddress pfnGetBufferDeviceAddress = nullptr;
    PFN_vkCreateAccelerationStructureKHR pfnCreateAccelerationStructureKHR = nullptr;
    PFN_vkDestroyAccelerationStructureKHR pfnDestroyAccelerationStructureKHR = nullptr;
    PFN_vkGetAccelerationStructureBuildSizesKHR pfnGetAccelerationStructureBuildSizesKHR = nullptr;
    PFN_vkCmdBuildAccelerationStructuresKHR pfnCmdBuildAccelerationStructuresKHR = nullptr;
    PFN_vkGetAccelerationStructureDeviceAddressKHR pfnGetAccelerationStructureDeviceAddressKHR = nullptr;

    void init();
    void shutdown();

    uint32_t findMemoryType(uint32_t typeFilter, VkMemoryPropertyFlags props) const;
    GpuBuffer createBuffer(VkDeviceSize size, VkBufferUsageFlags usage,
                           VkMemoryPropertyFlags memProps, bool deviceAddr = false);
    void destroyBuffer(GpuBuffer& buf);

    GpuImage createImage(uint32_t w, uint32_t h, VkFormat fmt, VkImageUsageFlags usage);
    void destroyImage(GpuImage& img);

    VkShaderModule loadShaderModule(const std::string& spvPath);

    VkCommandBuffer beginSingleTime();
    void endSingleTime(VkCommandBuffer cmd);

    void transitionImage(VkCommandBuffer cmd, VkImage img,
                         VkImageLayout oldLayout, VkImageLayout newLayout,
                         VkAccessFlags srcAccess, VkAccessFlags dstAccess,
                         VkPipelineStageFlags srcStage, VkPipelineStageFlags dstStage);

    void buildBlasAndTlas(const GpuBuffer& vtxBuf, uint32_t vtxCount,
                          const GpuBuffer& idxBuf, uint32_t triCount,
                          AccelStruct& outBlas, AccelStruct& outTlas);
    void destroyAccelStruct(AccelStruct& as);
};

} // namespace ae::rt_gfx
