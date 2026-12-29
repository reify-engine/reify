#include "ae/rt_gfx/renderer.hpp"
#include "vk_context.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstring>
#include <stdexcept>

namespace ae::rt_gfx {

namespace {

float haltonRadicalInverse(uint32_t index, uint32_t base) {
    float f = 1.0f;
    float r = 0.0f;
    while (index > 0u) {
        f /= static_cast<float>(base);
        r += f * static_cast<float>(index % base);
        index /= base;
    }
    return r;
}

struct alignas(16) FrameUBOData {
    float camPos[4];
    float camForward[4];
    float camRight[4];
    float camUp[4];
    float skyZenith[4];
    float skyHorizon[4];
    float ambientColor[4];
    float fogColor[4];
    float clipPlane[4];
    float vpRect[4];
    float miscParams[4];       // x=creaseStrength, y=particleIntensity, z=vignette, w=liquidRefHeight
    uint32_t counts[4];        // x=width, y=height, z=lightCount, w=zoneCount
    uint32_t quality[4];       // x=giRays, y=shadowSamples, z=volSteps, w=frameIndex
    float temporalParams[4];   // x=jitterX, y=jitterY, z=giAlpha, w=taaAlpha
    uint32_t viewFlags[4];     // x=scissorOnly, y=enableTemporal, z=resetHistory, w=materialCount
    float prevCamPos[4];       // xyz, prevFovRad
    float prevCamFwd[4];       // xyz, prevOrthoSize
    float prevCamRight[4];     // xyz, prevAspect
    float prevCamUp[4];        // xyz, prevScissorOnly
    float prevVpRect[4];       // prev viewport minX, minY, maxX, maxY
    float liquidAbsorb[4];     // rgb absorption, w=zNear
    float liquidScatter[4];    // rgb in-scatter, w=zFar
    float liquidCaustic[4];    // rgb caustic color, w=aaSamples
    float particleColor[4];    // rgb atmospheric streak color, w=pad
};

struct PrevCamState {
    float camPos[4]{};
    float camFwd[4]{};
    float camRight[4]{};
    float camUp[4]{};
    float vpRect[4]{};
    bool valid = false;
};

void vkCheck(VkResult res, const char* expr) {
    if (res != VK_SUCCESS) {
        throw std::runtime_error(std::string("Vulkan error ") + std::to_string(res) + " at " + expr);
    }
}
#define AE_VK_CHECK(x) vkCheck((x), #x)

} // namespace

struct Renderer::Impl {
    VkContext vk;
    RenderQuality quality{};
    std::string shaderDir;
    bool initialized = false;
    uint32_t triCount = 0;
    uint32_t materialCount = 0;
    Renderer::ErrorCallback errorCallback;
    std::string lastError;

    void reportAndThrow(const std::string& msg) {
        lastError = msg;
        if (errorCallback) errorCallback(msg);
        throw std::runtime_error(msg);
    }

    // Scene geometry + RT acceleration structures
    GpuBuffer vtxBuf, idxBuf;
    AccelStruct blas, tlas;

    // Dynamic uniform & storage buffers
    GpuBuffer frameUbo, lightsBuf, zonesBuf, materialsBuf, statsBuf, readbackBuf;

    // Images (all in VK_IMAGE_LAYOUT_GENERAL for clean single-set compute pipeline)
    GpuImage gPosDepth, gNormRough, gAlbedoMetal, gEmitMat;
    GpuImage giPing, giPong, hdrColor;
    GpuImage prevPosDepth, prevNormRough, giHistPrev, giHistOut, hdrHistPrev, hdrHistOut;
    GpuImage bloomMip[4];
    GpuImage outRgba8;

    // Temporal SVGF + TAA state (supports up to 2 simultaneous views)
    std::array<PrevCamState, 2> prevCam{};
    bool historyValid = false;

    // Unified compute pipeline resources
    VkDescriptorSetLayout dsl = VK_NULL_HANDLE;
    VkDescriptorPool dpool = VK_NULL_HANDLE;
    VkDescriptorSet dset = VK_NULL_HANDLE;
    VkPipelineLayout pipeLayout = VK_NULL_HANDLE;

    VkPipeline pipeGBuffer = VK_NULL_HANDLE;
    VkPipeline pipeGiTrace = VK_NULL_HANDLE;
    VkPipeline pipeTemporalGi = VK_NULL_HANDLE;
    VkPipeline pipeAtrous = VK_NULL_HANDLE;
    VkPipeline pipeShadeVol = VK_NULL_HANDLE;
    VkPipeline pipeTaaResolve = VK_NULL_HANDLE;
    VkPipeline pipeBloomExt = VK_NULL_HANDLE;
    VkPipeline pipeBloomKaw = VK_NULL_HANDLE;
    VkPipeline pipeTonemap = VK_NULL_HANDLE;

    VkPipeline createComputePipeline(const std::string& spvName) {
        VkShaderModule mod = vk.loadShaderModule(shaderDir + "/" + spvName);
        VkPipelineShaderStageCreateInfo stage{};
        stage.sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
        stage.stage = VK_SHADER_STAGE_COMPUTE_BIT;
        stage.module = mod;
        stage.pName = "main";

        VkComputePipelineCreateInfo ci{};
        ci.sType = VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO;
        ci.stage = stage;
        ci.layout = pipeLayout;
        VkPipeline pipe = VK_NULL_HANDLE;
        AE_VK_CHECK(vkCreateComputePipelines(vk.device, VK_NULL_HANDLE, 1, &ci, nullptr, &pipe));
        vkDestroyShaderModule(vk.device, mod, nullptr);
        return pipe;
    }

    void createImages() {
        uint32_t w = quality.width;
        uint32_t h = quality.height;
        VkImageUsageFlags rw = VK_IMAGE_USAGE_STORAGE_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT;

        gPosDepth     = vk.createImage(w, h, VK_FORMAT_R32G32B32A32_SFLOAT, rw);
        gNormRough    = vk.createImage(w, h, VK_FORMAT_R16G16B16A16_SFLOAT, rw);
        gAlbedoMetal  = vk.createImage(w, h, VK_FORMAT_R16G16B16A16_SFLOAT, rw);
        gEmitMat      = vk.createImage(w, h, VK_FORMAT_R16G16B16A16_SFLOAT, rw);
        giPing        = vk.createImage(w, h, VK_FORMAT_R16G16B16A16_SFLOAT, rw);
        giPong        = vk.createImage(w, h, VK_FORMAT_R16G16B16A16_SFLOAT, rw);
        hdrColor      = vk.createImage(w, h, VK_FORMAT_R16G16B16A16_SFLOAT, rw);
        prevPosDepth  = vk.createImage(w, h, VK_FORMAT_R32G32B32A32_SFLOAT, rw);
        prevNormRough = vk.createImage(w, h, VK_FORMAT_R16G16B16A16_SFLOAT, rw);
        giHistPrev    = vk.createImage(w, h, VK_FORMAT_R16G16B16A16_SFLOAT, rw);
        giHistOut     = vk.createImage(w, h, VK_FORMAT_R16G16B16A16_SFLOAT, rw);
        hdrHistPrev   = vk.createImage(w, h, VK_FORMAT_R16G16B16A16_SFLOAT, rw);
        hdrHistOut    = vk.createImage(w, h, VK_FORMAT_R16G16B16A16_SFLOAT, rw);
        outRgba8      = vk.createImage(w, h, VK_FORMAT_R8G8B8A8_UNORM, rw);

        uint32_t bw = std::max(1u, w / 2), bh = std::max(1u, h / 2);
        for (int i = 0; i < 4; ++i) {
            bloomMip[i] = vk.createImage(bw, bh, VK_FORMAT_R16G16B16A16_SFLOAT, rw);
            bw = std::max(1u, bw / 2);
            bh = std::max(1u, bh / 2);
        }

        VkCommandBuffer cmd = vk.beginSingleTime();
        GpuImage* allImgs[] = {&gPosDepth, &gNormRough, &gAlbedoMetal, &gEmitMat,
                               &giPing, &giPong, &hdrColor,
                               &prevPosDepth, &prevNormRough, &giHistPrev, &giHistOut,
                               &hdrHistPrev, &hdrHistOut, &outRgba8,
                               &bloomMip[0], &bloomMip[1], &bloomMip[2], &bloomMip[3]};
        for (GpuImage* im : allImgs) {
            vk.transitionImage(cmd, im->handle,
                               VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_GENERAL,
                               0, VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT,
                               VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT);
        }
        vk.endSingleTime(cmd);
        historyValid = false;
        prevCam = {};

        VkDeviceSize rbBytes = static_cast<VkDeviceSize>(w) * h * 4u;
        readbackBuf = vk.createBuffer(rbBytes, VK_BUFFER_USAGE_TRANSFER_DST_BIT,
                                      VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT);
    }

    void destroyImages() {
        vk.destroyBuffer(readbackBuf);
        vk.destroyImage(gPosDepth);
        vk.destroyImage(gNormRough);
        vk.destroyImage(gAlbedoMetal);
        vk.destroyImage(gEmitMat);
        vk.destroyImage(giPing);
        vk.destroyImage(giPong);
        vk.destroyImage(hdrColor);
        vk.destroyImage(prevPosDepth);
        vk.destroyImage(prevNormRough);
        vk.destroyImage(giHistPrev);
        vk.destroyImage(giHistOut);
        vk.destroyImage(hdrHistPrev);
        vk.destroyImage(hdrHistOut);
        vk.destroyImage(outRgba8);
        for (int i = 0; i < 4; ++i) vk.destroyImage(bloomMip[i]);
    }

    void updateDescriptors() {
        if (tlas.handle == VK_NULL_HANDLE || vtxBuf.handle == VK_NULL_HANDLE) return;

        std::vector<VkWriteDescriptorSet> writes;
        VkWriteDescriptorSetAccelerationStructureKHR asInfo{};
        asInfo.sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET_ACCELERATION_STRUCTURE_KHR;
        asInfo.accelerationStructureCount = 1;
        asInfo.pAccelerationStructures = &tlas.handle;

        auto addBuf = [&](uint32_t b, VkDescriptorType t, const GpuBuffer& buf, VkDescriptorBufferInfo& bi) {
            bi = {buf.handle, 0, VK_WHOLE_SIZE};
            VkWriteDescriptorSet w{};
            w.sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
            w.dstSet = dset;
            w.dstBinding = b;
            w.descriptorCount = 1;
            w.descriptorType = t;
            w.pBufferInfo = &bi;
            writes.push_back(w);
        };
        auto addImg = [&](uint32_t b, const GpuImage& img, VkDescriptorImageInfo& ii) {
            ii = {VK_NULL_HANDLE, img.view, VK_IMAGE_LAYOUT_GENERAL};
            VkWriteDescriptorSet w{};
            w.sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
            w.dstSet = dset;
            w.dstBinding = b;
            w.descriptorCount = 1;
            w.descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_IMAGE;
            w.pImageInfo = &ii;
            writes.push_back(w);
        };

        VkWriteDescriptorSet wAs{};
        wAs.sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
        wAs.pNext = &asInfo;
        wAs.dstSet = dset;
        wAs.dstBinding = 0;
        wAs.descriptorCount = 1;
        wAs.descriptorType = VK_DESCRIPTOR_TYPE_ACCELERATION_STRUCTURE_KHR;
        writes.push_back(wAs);

        VkDescriptorBufferInfo bi[7];
        addBuf(1, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, vtxBuf, bi[0]);
        addBuf(2, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, idxBuf, bi[1]);
        addBuf(3, VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, frameUbo, bi[2]);
        addBuf(4, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, lightsBuf, bi[3]);
        addBuf(5, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, zonesBuf, bi[4]);
        addBuf(6, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, materialsBuf, bi[5]);
        addBuf(19, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, statsBuf, bi[6]);

        VkDescriptorImageInfo ii[18];
        addImg(7, gPosDepth, ii[0]);
        addImg(8, gNormRough, ii[1]);
        addImg(9, gAlbedoMetal, ii[2]);
        addImg(10, gEmitMat, ii[3]);
        addImg(11, giPing, ii[4]);
        addImg(12, giPong, ii[5]);
        addImg(13, hdrColor, ii[6]);
        addImg(14, bloomMip[0], ii[7]);
        addImg(15, bloomMip[1], ii[8]);
        addImg(16, bloomMip[2], ii[9]);
        addImg(17, bloomMip[3], ii[10]);
        addImg(18, outRgba8, ii[11]);
        addImg(20, prevPosDepth, ii[12]);
        addImg(21, prevNormRough, ii[13]);
        addImg(22, giHistPrev, ii[14]);
        addImg(23, giHistOut, ii[15]);
        addImg(24, hdrHistPrev, ii[16]);
        addImg(25, hdrHistOut, ii[17]);

        vkUpdateDescriptorSets(vk.device, static_cast<uint32_t>(writes.size()), writes.data(), 0, nullptr);
    }

    static void computeBarrier(VkCommandBuffer cmd) {
        VkMemoryBarrier mb{};
        mb.sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER;
        mb.srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT;
        mb.dstAccessMask = VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT;
        vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                             VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                             0, 1, &mb, 0, nullptr, 0, nullptr);
    }

    static void copyImageGeneral(VkCommandBuffer cmd, VkImage src, VkImage dst,
                                 int32_t x, int32_t y, uint32_t w, uint32_t h) {
        if (w == 0 || h == 0) return;
        VkMemoryBarrier mbPre{};
        mbPre.sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER;
        mbPre.srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT;
        mbPre.dstAccessMask = VK_ACCESS_TRANSFER_READ_BIT | VK_ACCESS_TRANSFER_WRITE_BIT;
        vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT,
                             0, 1, &mbPre, 0, nullptr, 0, nullptr);

        VkImageCopy copy{};
        copy.srcSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1};
        copy.srcOffset = {x, y, 0};
        copy.dstSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1};
        copy.dstOffset = {x, y, 0};
        copy.extent = {w, h, 1};
        vkCmdCopyImage(cmd, src, VK_IMAGE_LAYOUT_GENERAL, dst, VK_IMAGE_LAYOUT_GENERAL, 1, &copy);

        VkMemoryBarrier mbPost{};
        mbPost.sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER;
        mbPost.srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
        mbPost.dstAccessMask = VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT;
        vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                             0, 1, &mbPost, 0, nullptr, 0, nullptr);
    }
};

Renderer::Renderer() : impl_(std::make_unique<Impl>()) {}
Renderer::~Renderer() { shutdown(); }

void Renderer::initialize(const RenderQuality& quality, const std::string& shaderDir) {
    impl_->quality = quality;
    impl_->shaderDir = shaderDir;
    impl_->vk.init();

    auto hostFlags = VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT;
    impl_->frameUbo     = impl_->vk.createBuffer(sizeof(FrameUBOData), VK_BUFFER_USAGE_UNIFORM_BUFFER_BIT, hostFlags);
    impl_->materialsBuf = impl_->vk.createBuffer(sizeof(PbrMaterialDesc) * kMaxMaterials, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, hostFlags);
    impl_->lightsBuf    = impl_->vk.createBuffer(sizeof(Light) * kMaxLights, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, hostFlags);
    impl_->zonesBuf     = impl_->vk.createBuffer(sizeof(VolumeZone) * kMaxZones, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, hostFlags);
    impl_->statsBuf     = impl_->vk.createBuffer(sizeof(uint32_t) * 4, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, hostFlags);

    // Seed neutral default PBR material table
    uploadMaterialTable(defaultMaterialTable());

    // Unified Descriptor Set Layout (bindings 0..25)
    std::vector<VkDescriptorSetLayoutBinding> bindings;
    auto bind = [&](uint32_t b, VkDescriptorType t) {
        VkDescriptorSetLayoutBinding d{};
        d.binding = b;
        d.descriptorType = t;
        d.descriptorCount = 1;
        d.stageFlags = VK_SHADER_STAGE_COMPUTE_BIT;
        bindings.push_back(d);
    };
    bind(0, VK_DESCRIPTOR_TYPE_ACCELERATION_STRUCTURE_KHR);
    bind(1, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER);
    bind(2, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER);
    bind(3, VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER);
    bind(4, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER);
    bind(5, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER);
    bind(6, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER);
    for (uint32_t b = 7; b <= 18; ++b) bind(b, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE);
    bind(19, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER);
    for (uint32_t b = 20; b <= 25; ++b) bind(b, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE);

    VkDescriptorSetLayoutCreateInfo dslci{};
    dslci.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO;
    dslci.bindingCount = static_cast<uint32_t>(bindings.size());
    dslci.pBindings = bindings.data();
    AE_VK_CHECK(vkCreateDescriptorSetLayout(impl_->vk.device, &dslci, nullptr, &impl_->dsl));

    std::array<VkDescriptorPoolSize, 4> poolSizes{{
        {VK_DESCRIPTOR_TYPE_ACCELERATION_STRUCTURE_KHR, 2},
        {VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 10},
        {VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, 4},
        {VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, 24}
    }};
    VkDescriptorPoolCreateInfo dpci{};
    dpci.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO;
    dpci.maxSets = 2;
    dpci.poolSizeCount = static_cast<uint32_t>(poolSizes.size());
    dpci.pPoolSizes = poolSizes.data();
    AE_VK_CHECK(vkCreateDescriptorPool(impl_->vk.device, &dpci, nullptr, &impl_->dpool));

    VkDescriptorSetAllocateInfo dsai{};
    dsai.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO;
    dsai.descriptorPool = impl_->dpool;
    dsai.descriptorSetCount = 1;
    dsai.pSetLayouts = &impl_->dsl;
    AE_VK_CHECK(vkAllocateDescriptorSets(impl_->vk.device, &dsai, &impl_->dset));

    VkPushConstantRange pcr{};
    pcr.stageFlags = VK_SHADER_STAGE_COMPUTE_BIT;
    pcr.offset = 0;
    pcr.size = 16;

    VkPipelineLayoutCreateInfo plci{};
    plci.sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO;
    plci.setLayoutCount = 1;
    plci.pSetLayouts = &impl_->dsl;
    plci.pushConstantRangeCount = 1;
    plci.pPushConstantRanges = &pcr;
    AE_VK_CHECK(vkCreatePipelineLayout(impl_->vk.device, &plci, nullptr, &impl_->pipeLayout));

    impl_->pipeGBuffer    = impl_->createComputePipeline("rt_gbuffer.comp.spv");
    impl_->pipeGiTrace    = impl_->createComputePipeline("rt_gi_trace.comp.spv");
    impl_->pipeTemporalGi = impl_->createComputePipeline("temporal_gi.comp.spv");
    impl_->pipeAtrous     = impl_->createComputePipeline("atrous_denoise.comp.spv");
    impl_->pipeShadeVol   = impl_->createComputePipeline("rt_shade_vol.comp.spv");
    impl_->pipeTaaResolve = impl_->createComputePipeline("taa_resolve.comp.spv");
    impl_->pipeBloomExt   = impl_->createComputePipeline("bloom_extract.comp.spv");
    impl_->pipeBloomKaw   = impl_->createComputePipeline("bloom_kawase.comp.spv");
    impl_->pipeTonemap    = impl_->createComputePipeline("tonemap_post.comp.spv");

    impl_->createImages();
    impl_->initialized = true;
}

void Renderer::resize(const RenderQuality& quality) {
    if (!impl_->initialized) return;
    vkDeviceWaitIdle(impl_->vk.device);
    impl_->destroyImages();
    impl_->quality = quality;
    impl_->createImages();
    impl_->updateDescriptors();
}

void Renderer::shutdown() {
    if (!impl_ || !impl_->initialized) return;
    vkDeviceWaitIdle(impl_->vk.device);

    impl_->destroyImages();
    impl_->vk.destroyAccelStruct(impl_->tlas);
    impl_->vk.destroyAccelStruct(impl_->blas);
    impl_->vk.destroyBuffer(impl_->vtxBuf);
    impl_->vk.destroyBuffer(impl_->idxBuf);
    impl_->vk.destroyBuffer(impl_->frameUbo);
    impl_->vk.destroyBuffer(impl_->materialsBuf);
    impl_->vk.destroyBuffer(impl_->lightsBuf);
    impl_->vk.destroyBuffer(impl_->zonesBuf);
    impl_->vk.destroyBuffer(impl_->statsBuf);

    auto killPipe = [&](VkPipeline& p) {
        if (p != VK_NULL_HANDLE) { vkDestroyPipeline(impl_->vk.device, p, nullptr); p = VK_NULL_HANDLE; }
    };
    killPipe(impl_->pipeGBuffer);
    killPipe(impl_->pipeGiTrace);
    killPipe(impl_->pipeTemporalGi);
    killPipe(impl_->pipeAtrous);
    killPipe(impl_->pipeShadeVol);
    killPipe(impl_->pipeTaaResolve);
    killPipe(impl_->pipeBloomExt);
    killPipe(impl_->pipeBloomKaw);
    killPipe(impl_->pipeTonemap);

    if (impl_->pipeLayout != VK_NULL_HANDLE) vkDestroyPipelineLayout(impl_->vk.device, impl_->pipeLayout, nullptr);
    if (impl_->dpool != VK_NULL_HANDLE) vkDestroyDescriptorPool(impl_->vk.device, impl_->dpool, nullptr);
    if (impl_->dsl != VK_NULL_HANDLE) vkDestroyDescriptorSetLayout(impl_->vk.device, impl_->dsl, nullptr);

    impl_->vk.shutdown();
    impl_->initialized = false;
}

void Renderer::uploadMaterialTable(const std::vector<PbrMaterialDesc>& materials) {
    if (!impl_->materialsBuf.mapped) return;
    if (materials.size() > kMaxMaterials) {
        impl_->reportAndThrow("rt_gfx material count " + std::to_string(materials.size()) +
                              " exceeds kMaxMaterials (" + std::to_string(kMaxMaterials) + ")");
    }
    std::array<PbrMaterialDesc, kMaxMaterials> padded{};
    uint32_t count = static_cast<uint32_t>(materials.size());
    if (count == 0) {
        padded[0] = PbrMaterialDesc{};
        count = 1;
    } else {
        for (uint32_t i = 0; i < count; ++i) padded[i] = materials[i];
    }
    std::memcpy(impl_->materialsBuf.mapped, padded.data(), sizeof(padded));
    impl_->materialCount = count;
}

void Renderer::uploadSceneMesh(const MeshData& mesh) {
    if (mesh.vertices.empty() || mesh.indices.empty()) {
        throw std::runtime_error("Cannot upload empty mesh to RTGI renderer");
    }
    vkDeviceWaitIdle(impl_->vk.device);
    impl_->vk.destroyAccelStruct(impl_->tlas);
    impl_->vk.destroyAccelStruct(impl_->blas);
    impl_->vk.destroyBuffer(impl_->vtxBuf);
    impl_->vk.destroyBuffer(impl_->idxBuf);

    VkDeviceSize vBytes = mesh.vertices.size() * sizeof(Vertex);
    VkDeviceSize iBytes = mesh.indices.size() * sizeof(uint32_t);

    auto stageFlags = VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT;
    GpuBuffer vStage = impl_->vk.createBuffer(vBytes, VK_BUFFER_USAGE_TRANSFER_SRC_BIT, stageFlags);
    GpuBuffer iStage = impl_->vk.createBuffer(iBytes, VK_BUFFER_USAGE_TRANSFER_SRC_BIT, stageFlags);
    std::memcpy(vStage.mapped, mesh.vertices.data(), vBytes);
    std::memcpy(iStage.mapped, mesh.indices.data(), iBytes);

    VkBufferUsageFlags rtUsage = VK_BUFFER_USAGE_TRANSFER_DST_BIT | VK_BUFFER_USAGE_STORAGE_BUFFER_BIT |
                                 VK_BUFFER_USAGE_ACCELERATION_STRUCTURE_BUILD_INPUT_READ_ONLY_BIT_KHR;
    impl_->vtxBuf = impl_->vk.createBuffer(vBytes, rtUsage, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT, true);
    impl_->idxBuf = impl_->vk.createBuffer(iBytes, rtUsage, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT, true);

    VkCommandBuffer cmd = impl_->vk.beginSingleTime();
    VkBufferCopy vc{0, 0, vBytes};
    VkBufferCopy ic{0, 0, iBytes};
    vkCmdCopyBuffer(cmd, vStage.handle, impl_->vtxBuf.handle, 1, &vc);
    vkCmdCopyBuffer(cmd, iStage.handle, impl_->idxBuf.handle, 1, &ic);
    impl_->vk.endSingleTime(cmd);

    impl_->vk.destroyBuffer(vStage);
    impl_->vk.destroyBuffer(iStage);

    impl_->triCount = mesh.triCount();
    impl_->vk.buildBlasAndTlas(impl_->vtxBuf, static_cast<uint32_t>(mesh.vertices.size()),
                               impl_->idxBuf, impl_->triCount, impl_->blas, impl_->tlas);
    impl_->updateDescriptors();
}

void Renderer::resetTemporalHistory() {
    if (!impl_) return;
    impl_->historyValid = false;
    impl_->prevCam = {};
}

void Renderer::renderFrame(const std::vector<SceneView>& views,
                           std::vector<uint8_t>& outRgba,
                           FrameTiming& outTiming) {
    if (views.empty()) {
        impl_->reportAndThrow("renderFrame requires at least 1 SceneView");
    }
    if (views.size() > kMaxViews) {
        impl_->reportAndThrow("rt_gfx view count " + std::to_string(views.size()) +
                              " exceeds kMaxViews (" + std::to_string(kMaxViews) + ")");
    }
    for (size_t vi = 0; vi < views.size(); ++vi) {
        if (views[vi].lights.size() > kMaxLights) {
            impl_->reportAndThrow("rt_gfx view[" + std::to_string(vi) + "] light count " +
                                  std::to_string(views[vi].lights.size()) +
                                  " exceeds kMaxLights (" + std::to_string(kMaxLights) + ")");
        }
        if (views[vi].volumes.size() > kMaxZones) {
            impl_->reportAndThrow("rt_gfx view[" + std::to_string(vi) + "] volume count " +
                                  std::to_string(views[vi].volumes.size()) +
                                  " exceeds kMaxZones (" + std::to_string(kMaxZones) + ")");
        }
    }
    impl_->lastError.clear();
    outTiming = {};

    uint32_t W = impl_->quality.width;
    uint32_t H = impl_->quality.height;
    uint32_t gx = (W + 7u) / 8u;
    uint32_t gy = (H + 7u) / 8u;

    uint32_t zeroStats[4] = {0, 0, 0, 0};
    std::memcpy(impl_->statsBuf.mapped, zeroStats, sizeof(zeroStats));

    bool anyTemporal = false;
    std::array<PrevCamState, kMaxViews> nextCam{};
    std::vector<FrameUBOData> viewUbos(views.size());

    for (size_t vi = 0; vi < views.size(); ++vi) {
        const SceneView& view = views[vi];
        size_t slotIdx = vi;

        FrameUBOData ubo{};
        Vec3 fwd = normalize(view.camera.target - view.camera.position);
        Vec3 right = normalize(cross(fwd, view.camera.up));
        Vec3 up = cross(right, fwd);
        float vpMinX = std::clamp(std::floor(view.vpMinX * static_cast<float>(W)), 0.0f, static_cast<float>(W));
        float vpMinY = std::clamp(std::floor(view.vpMinY * static_cast<float>(H)), 0.0f, static_cast<float>(H));
        float vpMaxX = std::clamp(std::ceil(view.vpMaxX * static_cast<float>(W)), vpMinX, static_cast<float>(W));
        float vpMaxY = std::clamp(std::ceil(view.vpMaxY * static_cast<float>(H)), vpMinY, static_cast<float>(H));
        float projW = view.scissorOnly ? static_cast<float>(W) : std::max(1.0f, vpMaxX - vpMinX);
        float projH = view.scissorOnly ? static_cast<float>(H) : std::max(1.0f, vpMaxY - vpMinY);
        float aspect = projW / projH;

        ubo.camPos[0] = view.camera.position.x; ubo.camPos[1] = view.camera.position.y;
        ubo.camPos[2] = view.camera.position.z; ubo.camPos[3] = view.camera.fovDeg * 3.14159265f / 180.0f;
        ubo.camForward[0] = fwd.x; ubo.camForward[1] = fwd.y; ubo.camForward[2] = fwd.z; ubo.camForward[3] = view.camera.orthoSize;
        ubo.camRight[0] = right.x; ubo.camRight[1] = right.y; ubo.camRight[2] = right.z; ubo.camRight[3] = aspect;
        ubo.camUp[0] = up.x; ubo.camUp[1] = up.y; ubo.camUp[2] = up.z; ubo.camUp[3] = view.timeSec;

        ubo.skyZenith[0] = view.env.skyZenith.x; ubo.skyZenith[1] = view.env.skyZenith.y;
        ubo.skyZenith[2] = view.env.skyZenith.z; ubo.skyZenith[3] = view.env.fogDensity;
        ubo.skyHorizon[0] = view.env.skyHorizon.x; ubo.skyHorizon[1] = view.env.skyHorizon.y;
        ubo.skyHorizon[2] = view.env.skyHorizon.z; ubo.skyHorizon[3] = view.env.exposure;
        ubo.ambientColor[0] = view.env.ambientColor.x; ubo.ambientColor[1] = view.env.ambientColor.y;
        ubo.ambientColor[2] = view.env.ambientColor.z; ubo.ambientColor[3] = view.env.bloomStrength;
        ubo.fogColor[0] = view.env.fogColor.x; ubo.fogColor[1] = view.env.fogColor.y;
        ubo.fogColor[2] = view.env.fogColor.z; ubo.fogColor[3] = view.env.bloomThreshold;

        ubo.clipPlane[0] = view.clipPlane.x; ubo.clipPlane[1] = view.clipPlane.y;
        ubo.clipPlane[2] = view.clipPlane.z; ubo.clipPlane[3] = view.clipPlane.w;
        ubo.vpRect[0] = vpMinX; ubo.vpRect[1] = vpMinY; ubo.vpRect[2] = vpMaxX; ubo.vpRect[3] = vpMaxY;
        ubo.miscParams[0] = view.env.creaseStrength;
        ubo.miscParams[1] = view.env.particleIntensity;
        ubo.miscParams[2] = view.env.vignetteStrength;
        ubo.miscParams[3] = view.env.liquidRefHeight;

        const float zNear = std::max(view.camera.zNear, 1e-4f);
        const float zFar  = std::max(view.camera.zFar, zNear + 1.0f);
        const uint32_t aaSamples = std::clamp<uint32_t>(impl_->quality.aaSamples, 1u, 4u);

        ubo.liquidAbsorb[0]  = view.env.liquidAbsorbColor.x;
        ubo.liquidAbsorb[1]  = view.env.liquidAbsorbColor.y;
        ubo.liquidAbsorb[2]  = view.env.liquidAbsorbColor.z;
        ubo.liquidAbsorb[3]  = zNear;
        ubo.liquidScatter[0] = view.env.liquidScatterColor.x;
        ubo.liquidScatter[1] = view.env.liquidScatterColor.y;
        ubo.liquidScatter[2] = view.env.liquidScatterColor.z;
        ubo.liquidScatter[3] = zFar;
        ubo.liquidCaustic[0] = view.env.liquidCausticColor.x;
        ubo.liquidCaustic[1] = view.env.liquidCausticColor.y;
        ubo.liquidCaustic[2] = view.env.liquidCausticColor.z;
        ubo.liquidCaustic[3] = static_cast<float>(aaSamples);
        ubo.particleColor[0] = view.env.particleColor.x;
        ubo.particleColor[1] = view.env.particleColor.y;
        ubo.particleColor[2] = view.env.particleColor.z;
        ubo.particleColor[3] = 0.0f;

        uint32_t lCount = static_cast<uint32_t>(view.lights.size());
        uint32_t zCount = static_cast<uint32_t>(view.volumes.size());
        ubo.counts[0] = W; ubo.counts[1] = H; ubo.counts[2] = lCount; ubo.counts[3] = zCount;
        ubo.quality[0] = impl_->quality.giRaysPerPixel;
        ubo.quality[1] = impl_->quality.shadowSamples;
        ubo.quality[2] = impl_->quality.volSteps;
        ubo.quality[3] = view.frameIndex;

        bool useTemp = view.enableTemporal;
        bool doReset = (!useTemp) || view.resetHistory || (!impl_->historyValid) || (!impl_->prevCam[slotIdx].valid);
        if (useTemp) anyTemporal = true;

        if (useTemp) {
            uint32_t hIdx = (view.frameIndex % 16u) + 1u;
            ubo.temporalParams[0] = haltonRadicalInverse(hIdx, 2u) - 0.5f;
            ubo.temporalParams[1] = haltonRadicalInverse(hIdx, 3u) - 0.5f;
        } else {
            ubo.temporalParams[0] = 0.0f;
            ubo.temporalParams[1] = 0.0f;
        }
        ubo.temporalParams[2] = 0.12f;
        ubo.temporalParams[3] = 0.09f;

        ubo.viewFlags[0] = view.scissorOnly ? 1u : 0u;
        ubo.viewFlags[1] = useTemp ? 1u : 0u;
        ubo.viewFlags[2] = doReset ? 1u : 0u;
        ubo.viewFlags[3] = std::max(1u, impl_->materialCount);

        const PrevCamState& pcPrev = (!doReset) ? impl_->prevCam[slotIdx] : PrevCamState{};
        if (!doReset) {
            std::memcpy(ubo.prevCamPos, pcPrev.camPos, sizeof(ubo.prevCamPos));
            std::memcpy(ubo.prevCamFwd, pcPrev.camFwd, sizeof(ubo.prevCamFwd));
            std::memcpy(ubo.prevCamRight, pcPrev.camRight, sizeof(ubo.prevCamRight));
            std::memcpy(ubo.prevCamUp, pcPrev.camUp, sizeof(ubo.prevCamUp));
            std::memcpy(ubo.prevVpRect, pcPrev.vpRect, sizeof(ubo.prevVpRect));
        } else {
            std::memcpy(ubo.prevCamPos, ubo.camPos, sizeof(ubo.prevCamPos));
            std::memcpy(ubo.prevCamFwd, ubo.camForward, sizeof(ubo.prevCamFwd));
            std::memcpy(ubo.prevCamRight, ubo.camRight, sizeof(ubo.prevCamRight));
            std::memcpy(ubo.prevCamUp, ubo.camUp, sizeof(ubo.prevCamUp));
            ubo.prevCamUp[3] = view.scissorOnly ? 1.0f : 0.0f;
            std::memcpy(ubo.prevVpRect, ubo.vpRect, sizeof(ubo.prevVpRect));
        }

        std::memcpy(nextCam[slotIdx].camPos, ubo.camPos, sizeof(ubo.camPos));
        std::memcpy(nextCam[slotIdx].camFwd, ubo.camForward, sizeof(ubo.camForward));
        std::memcpy(nextCam[slotIdx].camRight, ubo.camRight, sizeof(ubo.camRight));
        std::memcpy(nextCam[slotIdx].camUp, ubo.camUp, sizeof(ubo.camUp));
        nextCam[slotIdx].camUp[3] = view.scissorOnly ? 1.0f : 0.0f;
        std::memcpy(nextCam[slotIdx].vpRect, ubo.vpRect, sizeof(ubo.vpRect));
        nextCam[slotIdx].valid = useTemp;

        viewUbos[vi] = ubo;

        std::memcpy(impl_->frameUbo.mapped, &ubo, sizeof(ubo));
        if (lCount > 0) std::memcpy(impl_->lightsBuf.mapped, view.lights.data(), lCount * sizeof(Light));
        if (zCount > 0) std::memcpy(impl_->zonesBuf.mapped, view.volumes.data(), zCount * sizeof(VolumeZone));

        int32_t cpX = static_cast<int32_t>(vpMinX);
        int32_t cpY = static_cast<int32_t>(vpMinY);
        uint32_t cpW = static_cast<uint32_t>(std::max(0.0f, vpMaxX - vpMinX));
        uint32_t cpH = static_cast<uint32_t>(std::max(0.0f, vpMaxY - vpMinY));

        VkCommandBuffer cmd = impl_->vk.beginSingleTime();
        vkCmdResetQueryPool(cmd, impl_->vk.queryPool, 0, 12);
        vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, impl_->pipeLayout, 0, 1, &impl_->dset, 0, nullptr);

        // Pass 1: Primary RT G-Buffer
        vkCmdWriteTimestamp(cmd, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, impl_->vk.queryPool, 0);
        vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, impl_->pipeGBuffer);
        vkCmdDispatch(cmd, gx, gy, 1);
        Impl::computeBarrier(cmd);
        vkCmdWriteTimestamp(cmd, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, impl_->vk.queryPool, 1);

        // Pass 2: Multi-bounce HW RTGI + RTAO
        vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, impl_->pipeGiTrace);
        vkCmdDispatch(cmd, gx, gy, 1);
        Impl::computeBarrier(cmd);
        vkCmdWriteTimestamp(cmd, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, impl_->vk.queryPool, 2);

        // Pass 2.5: Temporal SVGF GI Accumulation
        if (useTemp) {
            vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, impl_->pipeTemporalGi);
            vkCmdDispatch(cmd, gx, gy, 1);
            Impl::copyImageGeneral(cmd, impl_->giHistOut.handle, impl_->giPing.handle, cpX, cpY, cpW, cpH);
        }

        // Pass 3: Edge-preserving A-Trous SVGF Spatial Denoiser
        vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, impl_->pipeAtrous);
        int passes = std::clamp<int>(static_cast<int>(impl_->quality.denoisePasses), 0, 5);
        int readPing = 1;
        for (int p = 0; p < passes; ++p) {
            int pc[2] = {1 << p, readPing};
            vkCmdPushConstants(cmd, impl_->pipeLayout, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(pc), pc);
            vkCmdDispatch(cmd, gx, gy, 1);
            Impl::computeBarrier(cmd);
            readPing = 1 - readPing;
        }
        vkCmdWriteTimestamp(cmd, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, impl_->vk.queryPool, 3);

        // Pass 4: Direct soft RT shadows + RT specular/transmissive/liquid + 3D RT volumetrics
        vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, impl_->pipeShadeVol);
        int shadePc[1] = {readPing};
        vkCmdPushConstants(cmd, impl_->pipeLayout, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(shadePc), shadePc);
        vkCmdDispatch(cmd, gx, gy, 1);
        Impl::computeBarrier(cmd);

        // Pass 4.5: Reprojection HDR TAA Resolve
        if (useTemp) {
            vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, impl_->pipeTaaResolve);
            vkCmdDispatch(cmd, gx, gy, 1);
            Impl::copyImageGeneral(cmd, impl_->hdrHistOut.handle, impl_->hdrColor.handle, cpX, cpY, cpW, cpH);
        }
        vkCmdWriteTimestamp(cmd, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, impl_->vk.queryPool, 4);

        impl_->vk.endSingleTime(cmd);

        uint64_t ts[5]{};
        vkGetQueryPoolResults(impl_->vk.device, impl_->vk.queryPool, 0, 5, sizeof(ts), ts, sizeof(uint64_t),
                              VK_QUERY_RESULT_64_BIT | VK_QUERY_RESULT_WAIT_BIT);
        double nsToMs = static_cast<double>(impl_->vk.timestampPeriodNs) * 1e-6;
        outTiming.gbufferMs  += (ts[1] - ts[0]) * nsToMs;
        outTiming.giTraceMs  += (ts[2] - ts[1]) * nsToMs;
        outTiming.denoiseMs  += (ts[3] - ts[2]) * nsToMs;
        outTiming.shadeVolMs += (ts[4] - ts[3]) * nsToMs;
    }

    if (anyTemporal) {
        VkCommandBuffer hCmd = impl_->vk.beginSingleTime();
        Impl::copyImageGeneral(hCmd, impl_->gPosDepth.handle, impl_->prevPosDepth.handle, 0, 0, W, H);
        Impl::copyImageGeneral(hCmd, impl_->gNormRough.handle, impl_->prevNormRough.handle, 0, 0, W, H);
        Impl::copyImageGeneral(hCmd, impl_->giHistOut.handle, impl_->giHistPrev.handle, 0, 0, W, H);
        Impl::copyImageGeneral(hCmd, impl_->hdrHistOut.handle, impl_->hdrHistPrev.handle, 0, 0, W, H);
        impl_->vk.endSingleTime(hCmd);
        impl_->prevCam = nextCam;
        impl_->historyValid = true;
    } else {
        impl_->historyValid = false;
        impl_->prevCam = {};
    }

    // Pass 5 (Per-View Bloom) + Pass 6 (Per-View ACES Filmic Post) so each view honors its own Environment
    for (size_t vi = 0; vi < views.size(); ++vi) {
        std::memcpy(impl_->frameUbo.mapped, &viewUbos[vi], sizeof(FrameUBOData));
        VkCommandBuffer pCmd = impl_->vk.beginSingleTime();
        vkCmdResetQueryPool(pCmd, impl_->vk.queryPool, 0, 4);
        vkCmdBindDescriptorSets(pCmd, VK_PIPELINE_BIND_POINT_COMPUTE, impl_->pipeLayout, 0, 1, &impl_->dset, 0, nullptr);
        vkCmdWriteTimestamp(pCmd, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, impl_->vk.queryPool, 0);

        if (views[vi].env.bloomStrength > 0.0f) {
            vkCmdBindPipeline(pCmd, VK_PIPELINE_BIND_POINT_COMPUTE, impl_->pipeBloomExt);
            vkCmdDispatch(pCmd, (impl_->bloomMip[0].width + 7u) / 8u, (impl_->bloomMip[0].height + 7u) / 8u, 1);
            Impl::computeBarrier(pCmd);

            vkCmdBindPipeline(pCmd, VK_PIPELINE_BIND_POINT_COMPUTE, impl_->pipeBloomKaw);
            int dstMipIdx[6] = {1, 2, 3, 2, 1, 0};
            for (int st = 0; st < 6; ++st) {
                int m = dstMipIdx[st];
                vkCmdPushConstants(pCmd, impl_->pipeLayout, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(int), &st);
                vkCmdDispatch(pCmd, (impl_->bloomMip[m].width + 7u) / 8u, (impl_->bloomMip[m].height + 7u) / 8u, 1);
                Impl::computeBarrier(pCmd);
            }
        }

        vkCmdBindPipeline(pCmd, VK_PIPELINE_BIND_POINT_COMPUTE, impl_->pipeTonemap);
        vkCmdDispatch(pCmd, gx, gy, 1);
        vkCmdWriteTimestamp(pCmd, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, impl_->vk.queryPool, 1);
        impl_->vk.endSingleTime(pCmd);

        uint64_t postTs[2]{};
        vkGetQueryPoolResults(impl_->vk.device, impl_->vk.queryPool, 0, 2, sizeof(postTs), postTs, sizeof(uint64_t),
                              VK_QUERY_RESULT_64_BIT | VK_QUERY_RESULT_WAIT_BIT);
        outTiming.postMs += (postTs[1] - postTs[0]) * static_cast<double>(impl_->vk.timestampPeriodNs) * 1e-6;
    }

    // Readback final composited RGBA8 frame
    VkCommandBuffer rCmd = impl_->vk.beginSingleTime();
    impl_->vk.transitionImage(rCmd, impl_->outRgba8.handle,
                              VK_IMAGE_LAYOUT_GENERAL, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
                              VK_ACCESS_SHADER_WRITE_BIT, VK_ACCESS_TRANSFER_READ_BIT,
                              VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT);
    VkBufferImageCopy region{};
    region.imageSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1};
    region.imageExtent = {W, H, 1};
    vkCmdCopyImageToBuffer(rCmd, impl_->outRgba8.handle, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
                           impl_->readbackBuf.handle, 1, &region);
    impl_->vk.transitionImage(rCmd, impl_->outRgba8.handle,
                              VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, VK_IMAGE_LAYOUT_GENERAL,
                              VK_ACCESS_TRANSFER_READ_BIT, VK_ACCESS_SHADER_WRITE_BIT,
                              VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT);
    impl_->vk.endSingleTime(rCmd);

    outTiming.gpuTotalMs = outTiming.gbufferMs + outTiming.giTraceMs + outTiming.denoiseMs +
                           outTiming.shadeVolMs + outTiming.postMs;
    outTiming.vramAllocatedBytes = impl_->vk.allocatedBytes;
    uint32_t outStats[4]{};
    std::memcpy(outStats, impl_->statsBuf.mapped, sizeof(outStats));
    outTiming.nanInfCount = outStats[0];

    outRgba.resize(static_cast<size_t>(W) * H * 4u);
    std::memcpy(outRgba.data(), impl_->readbackBuf.mapped, outRgba.size());
}

void Renderer::setErrorCallback(ErrorCallback cb) {
    impl_->errorCallback = std::move(cb);
}

const std::string& Renderer::lastError() const {
    return impl_->lastError;
}

GpuInfo Renderer::gpuInfo() const {
    GpuInfo info{};
    info.deviceName = impl_->vk.deviceName;
    info.apiMajor = impl_->vk.apiMajor;
    info.apiMinor = impl_->vk.apiMinor;
    info.apiPatch = impl_->vk.apiPatch;
    info.hardwareRayQuery = impl_->vk.hasRayQuery;
    info.totalVramBytes = impl_->vk.totalVramBytes;
    return info;
}

uint32_t Renderer::uploadedTriCount() const {
    return impl_->triCount;
}

} // namespace ae::rt_gfx
