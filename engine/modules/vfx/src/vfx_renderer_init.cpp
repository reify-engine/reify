// engine/modules/vfx/src/vfx_renderer_init.cpp — Vulkan Targets, Render Passes & Pipelines for ae::vfx
#include "ae/vfx/vfx_renderer.hpp"

#include <cstring>

namespace ae::vfx {

using namespace ae::gfx;

namespace {

constexpr float kUnitCubeVerts[24] = {
    -0.5f, -0.5f, -0.5f,   0.5f, -0.5f, -0.5f,   0.5f,  0.5f, -0.5f,  -0.5f,  0.5f, -0.5f,
    -0.5f, -0.5f,  0.5f,   0.5f, -0.5f,  0.5f,   0.5f,  0.5f,  0.5f,  -0.5f,  0.5f,  0.5f,
};
constexpr uint32_t kUnitCubeIndices[36] = {
    0, 2, 1, 0, 3, 2,  // -Z
    4, 5, 6, 4, 6, 7,  // +Z
    0, 1, 5, 0, 5, 4,  // -Y
    2, 3, 7, 2, 7, 6,  // +Y
    0, 4, 7, 0, 7, 3,  // -X
    1, 2, 6, 1, 6, 5,  // +X
};

VkDescriptorSetLayoutBinding make_binding(uint32_t b, VkDescriptorType t, VkShaderStageFlags s) noexcept {
    VkDescriptorSetLayoutBinding out{};
    out.binding         = b;
    out.descriptorType  = t;
    out.descriptorCount = 1u;
    out.stageFlags      = s;
    return out;
}

} // namespace

VfxRenderer::~VfxRenderer() {
    shutdown();
}

bool VfxRenderer::init(T1VulkanDevice& dev, const VfxRendererConfig& cfg, std::string& out_error) {
    shutdown();
    dev_ = &dev;
    cfg_ = cfg;
    if (cfg_.shader_spv_dir.empty()) {
#ifdef AE_VFX_SHADER_SPV_DIR
        cfg_.shader_spv_dir = AE_VFX_SHADER_SPV_DIR;
#endif
    }

    // Static unit OBB cube VBO/IBO
    cube_vbo_ = dev_->create_buffer({"vfx_cube_vbo", sizeof(kUnitCubeVerts),
        BufferUsage::Vertex | BufferUsage::TransferDst, MemoryHint::DeviceLocal}, 0);
    cube_ibo_ = dev_->create_buffer({"vfx_cube_ibo", sizeof(kUnitCubeIndices),
        BufferUsage::Index | BufferUsage::TransferDst, MemoryHint::DeviceLocal}, 0);
    if (!dev_->upload_buffer_sync(cube_vbo_, kUnitCubeVerts, sizeof(kUnitCubeVerts)) ||
        !dev_->upload_buffer_sync(cube_ibo_, kUnitCubeIndices, sizeof(kUnitCubeIndices))) {
        out_error = "Failed to upload VFX unit cube buffers";
        shutdown();
        return false;
    }

    if (!create_targets_and_passes(out_error) || !create_pipelines(out_error)) {
        shutdown();
        return false;
    }

    VkDevice vkdev = dev_->device();
    for (uint32_t i = 0u; i < 2u; ++i) {
        RingSlot& s = slots_[i];
        VkCommandPoolCreateInfo cpci{VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO};
        cpci.flags            = VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT;
        cpci.queueFamilyIndex = dev_->queue_family();
        if (vkCreateCommandPool(vkdev, &cpci, nullptr, &s.cmd_pool) != VK_SUCCESS) {
            out_error = "vkCreateCommandPool failed for VfxRenderer";
            shutdown();
            return false;
        }
        VkCommandBufferAllocateInfo cbai{VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO};
        cbai.commandPool        = s.cmd_pool;
        cbai.level              = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
        cbai.commandBufferCount = 1u;
        vkAllocateCommandBuffers(vkdev, &cbai, &s.cmd);

        VkFenceCreateInfo fci{VK_STRUCTURE_TYPE_FENCE_CREATE_INFO};
        fci.flags = VK_FENCE_CREATE_SIGNALED_BIT;
        vkCreateFence(vkdev, &fci, nullptr, &s.fence);

        VkQueryPoolCreateInfo qpci{VK_STRUCTURE_TYPE_QUERY_POOL_CREATE_INFO};
        qpci.queryType  = VK_QUERY_TYPE_TIMESTAMP;
        qpci.queryCount = 8u;
        vkCreateQueryPool(vkdev, &qpci, nullptr, &s.ts_pool);

        s.ubo = dev_->create_buffer({"vfx_ubo", sizeof(VfxFrameUboGpu),
            BufferUsage::Uniform, MemoryHint::HostShared}, 3);
        s.particles = dev_->create_buffer({"vfx_particles",
            static_cast<uint64_t>(cfg_.max_particles) * sizeof(VfxParticleInstanceGpu),
            BufferUsage::Storage, MemoryHint::HostShared}, 3);
        s.ribbon_verts = dev_->create_buffer({"vfx_ribbon_vb",
            static_cast<uint64_t>(cfg_.max_ribbon_vertices) * sizeof(VfxRibbonVertexGpu),
            BufferUsage::Vertex, MemoryHint::HostShared}, 3);
        s.ribbon_indices = dev_->create_buffer({"vfx_ribbon_ib",
            static_cast<uint64_t>(cfg_.max_ribbon_indices) * sizeof(uint32_t),
            BufferUsage::Index, MemoryHint::HostShared}, 3);
        s.decals = dev_->create_buffer({"vfx_decals",
            static_cast<uint64_t>(cfg_.max_decals) * sizeof(VfxDecalGpu),
            BufferUsage::Storage, MemoryHint::HostShared}, 3);
        s.inspect_stats = dev_->create_buffer({"vfx_inspect_stats",
            static_cast<uint64_t>(kMaxCausalSlots) * sizeof(VfxInspectSlotStatsGpu),
            BufferUsage::Storage | BufferUsage::TransferDst, MemoryHint::HostShared}, 3);

        VkDescriptorSetLayout dsls[3] = {dsl_decal_, dsl_wboit_, dsl_comp_};
        VkDescriptorSet sets[3]{};
        VkDescriptorSetAllocateInfo dsai{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO};
        dsai.descriptorPool     = desc_pool_;
        dsai.descriptorSetCount = 3u;
        dsai.pSetLayouts        = dsls;
        if (vkAllocateDescriptorSets(vkdev, &dsai, sets) != VK_SUCCESS) {
            out_error = "vkAllocateDescriptorSets failed for VfxRenderer";
            shutdown();
            return false;
        }
        s.ds_decal = sets[0];
        s.ds_wboit = sets[1];
        s.ds_comp  = sets[2];
    }

    initialized_ = true;
    return true;
}

bool VfxRenderer::create_targets_and_passes(std::string& out_error) {
    VkDevice vkdev = dev_->device();
    const uint32_t W = cfg_.width;
    const uint32_t H = cfg_.height;

    rt_decal_color_ = dev_->create_texture({"vfx_decal_col", Format::RGBA16Float, W, H, 1, 1,
        TextureUsage::ColorTarget | TextureUsage::Sampled, MemoryHint::DeviceLocal}, 1, 1);
    rt_decal_rough_ = dev_->create_texture({"vfx_decal_rough", Format::R16Float, W, H, 1, 1,
        TextureUsage::ColorTarget | TextureUsage::Sampled, MemoryHint::DeviceLocal}, 1, 1);
    rt_wboit_accum_ = dev_->create_texture({"vfx_wboit_accum", Format::RGBA16Float, W, H, 1, 1,
        TextureUsage::ColorTarget | TextureUsage::Sampled, MemoryHint::DeviceLocal}, 1, 1);
    rt_wboit_reveal_ = dev_->create_texture({"vfx_wboit_reveal", Format::R16Float, W, H, 1, 1,
        TextureUsage::ColorTarget | TextureUsage::Sampled, MemoryHint::DeviceLocal}, 1, 1);
    rt_vfx_front_id_ = dev_->create_texture({"vfx_front_id", Format::R32Uint, W, H, 1, 1,
        TextureUsage::Storage | TextureUsage::TransferDst | TextureUsage::Sampled, MemoryHint::DeviceLocal}, 1, 1);
    dummy_trans_id_ = dev_->create_texture({"vfx_dummy_tid", Format::R32Uint, 1, 1, 1, 1,
        TextureUsage::Storage | TextureUsage::TransferDst, MemoryHint::DeviceLocal}, 1, 1);

    rb_color_ = dev_->create_buffer({"vfx_rb_color", static_cast<uint64_t>(W) * H * 4u,
        BufferUsage::TransferDst, MemoryHint::Readback}, 3);
    rb_trans_id_ = dev_->create_buffer({"vfx_rb_trans_id", static_cast<uint64_t>(W) * H * 4u,
        BufferUsage::TransferDst, MemoryHint::Readback}, 3);

    // Transition dummy_trans_id_ once to GENERAL
    VkCommandBuffer scmd = dev_->begin_setup_cmd();
    T1VulkanDevice::cmd_transition_image(scmd, dev_->get_texture(dummy_trans_id_).img,
        VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_GENERAL,
        VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
        0, VK_ACCESS_SHADER_WRITE_BIT);
    dev_->end_setup_cmd(scmd);

    // Render Pass 1: Decals (2 color attachments: decal_color RGBA16F + decal_rough R16F)
    {
        VkAttachmentDescription atts[2]{};
        atts[0].format        = VK_FORMAT_R16G16B16A16_SFLOAT;
        atts[0].samples       = VK_SAMPLE_COUNT_1_BIT;
        atts[0].loadOp        = VK_ATTACHMENT_LOAD_OP_CLEAR;
        atts[0].storeOp       = VK_ATTACHMENT_STORE_OP_STORE;
        atts[0].initialLayout = VK_IMAGE_LAYOUT_UNDEFINED;
        atts[0].finalLayout   = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;

        atts[1].format        = VK_FORMAT_R16_SFLOAT;
        atts[1].samples       = VK_SAMPLE_COUNT_1_BIT;
        atts[1].loadOp        = VK_ATTACHMENT_LOAD_OP_CLEAR;
        atts[1].storeOp       = VK_ATTACHMENT_STORE_OP_STORE;
        atts[1].initialLayout = VK_IMAGE_LAYOUT_UNDEFINED;
        atts[1].finalLayout   = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;

        VkAttachmentReference crefs[2] = {
            {0, VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL},
            {1, VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL}
        };
        VkSubpassDescription sp{};
        sp.pipelineBindPoint    = VK_PIPELINE_BIND_POINT_GRAPHICS;
        sp.colorAttachmentCount = 2u;
        sp.pColorAttachments    = crefs;

        VkSubpassDependency dep{};
        dep.srcSubpass    = 0u;
        dep.dstSubpass    = VK_SUBPASS_EXTERNAL;
        dep.srcStageMask  = VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT;
        dep.dstStageMask  = VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT;
        dep.srcAccessMask = VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT;
        dep.dstAccessMask = VK_ACCESS_SHADER_READ_BIT;

        VkRenderPassCreateInfo rpci{VK_STRUCTURE_TYPE_RENDER_PASS_CREATE_INFO};
        rpci.attachmentCount = 2u;
        rpci.pAttachments    = atts;
        rpci.subpassCount    = 1u;
        rpci.pSubpasses      = &sp;
        rpci.dependencyCount = 1u;
        rpci.pDependencies   = &dep;
        if (vkCreateRenderPass(vkdev, &rpci, nullptr, &rp_decal_) != VK_SUCCESS) {
            out_error = "vkCreateRenderPass failed for rp_decal_";
            return false;
        }

        VkImageView views[2] = {
            dev_->get_texture(rt_decal_color_).view,
            dev_->get_texture(rt_decal_rough_).view
        };
        VkFramebufferCreateInfo fbci{VK_STRUCTURE_TYPE_FRAMEBUFFER_CREATE_INFO};
        fbci.renderPass      = rp_decal_;
        fbci.attachmentCount = 2u;
        fbci.pAttachments    = views;
        fbci.width           = W;
        fbci.height          = H;
        fbci.layers          = 1u;
        if (vkCreateFramebuffer(vkdev, &fbci, nullptr, &fb_decal_) != VK_SUCCESS) {
            out_error = "vkCreateFramebuffer failed for fb_decal_";
            return false;
        }
    }

    // Render Pass 2: WBOIT (accum RGBA16F + reveal R16F + read-only D32F scene depth!)
    {
        VkAttachmentDescription atts[3]{};
        atts[0].format        = VK_FORMAT_R16G16B16A16_SFLOAT;
        atts[0].samples       = VK_SAMPLE_COUNT_1_BIT;
        atts[0].loadOp        = VK_ATTACHMENT_LOAD_OP_CLEAR;
        atts[0].storeOp       = VK_ATTACHMENT_STORE_OP_STORE;
        atts[0].initialLayout = VK_IMAGE_LAYOUT_UNDEFINED;
        atts[0].finalLayout   = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;

        atts[1].format        = VK_FORMAT_R16_SFLOAT;
        atts[1].samples       = VK_SAMPLE_COUNT_1_BIT;
        atts[1].loadOp        = VK_ATTACHMENT_LOAD_OP_CLEAR;
        atts[1].storeOp       = VK_ATTACHMENT_STORE_OP_STORE;
        atts[1].initialLayout = VK_IMAGE_LAYOUT_UNDEFINED;
        atts[1].finalLayout   = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;

        atts[2].format        = VK_FORMAT_D32_SFLOAT;
        atts[2].samples       = VK_SAMPLE_COUNT_1_BIT;
        atts[2].loadOp        = VK_ATTACHMENT_LOAD_OP_LOAD;
        atts[2].storeOp       = VK_ATTACHMENT_STORE_OP_NONE;
        atts[2].stencilLoadOp = VK_ATTACHMENT_LOAD_OP_DONT_CARE;
        atts[2].stencilStoreOp= VK_ATTACHMENT_STORE_OP_DONT_CARE;
        atts[2].initialLayout = VK_IMAGE_LAYOUT_DEPTH_STENCIL_READ_ONLY_OPTIMAL;
        atts[2].finalLayout   = VK_IMAGE_LAYOUT_DEPTH_STENCIL_READ_ONLY_OPTIMAL;

        VkAttachmentReference crefs[2] = {
            {0, VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL},
            {1, VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL}
        };
        VkAttachmentReference dref{2, VK_IMAGE_LAYOUT_DEPTH_STENCIL_READ_ONLY_OPTIMAL};

        VkSubpassDescription sp{};
        sp.pipelineBindPoint       = VK_PIPELINE_BIND_POINT_GRAPHICS;
        sp.colorAttachmentCount    = 2u;
        sp.pColorAttachments       = crefs;
        sp.pDepthStencilAttachment = &dref;

        VkSubpassDependency dep{};
        dep.srcSubpass    = 0u;
        dep.dstSubpass    = VK_SUBPASS_EXTERNAL;
        dep.srcStageMask  = VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT;
        dep.dstStageMask  = VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT;
        dep.srcAccessMask = VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT;
        dep.dstAccessMask = VK_ACCESS_SHADER_READ_BIT;

        VkRenderPassCreateInfo rpci{VK_STRUCTURE_TYPE_RENDER_PASS_CREATE_INFO};
        rpci.attachmentCount = 3u;
        rpci.pAttachments    = atts;
        rpci.subpassCount    = 1u;
        rpci.pSubpasses      = &sp;
        rpci.dependencyCount = 1u;
        rpci.pDependencies   = &dep;
        if (vkCreateRenderPass(vkdev, &rpci, nullptr, &rp_wboit_) != VK_SUCCESS) {
            out_error = "vkCreateRenderPass failed for rp_wboit_";
            return false;
        }
    }
    return true;
}

bool VfxRenderer::create_pipelines(std::string& out_error) {
    VkDevice vkdev = dev_->device();

    VkDescriptorPoolSize psizes[4] = {
        {VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER,         16u},
        {VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,         32u},
        {VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 32u},
        {VK_DESCRIPTOR_TYPE_STORAGE_IMAGE,          32u},
    };
    VkDescriptorPoolCreateInfo dpci{VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO};
    dpci.maxSets       = 16u;
    dpci.poolSizeCount = 4u;
    dpci.pPoolSizes    = psizes;
    if (vkCreateDescriptorPool(vkdev, &dpci, nullptr, &desc_pool_) != VK_SUCCESS) {
        out_error = "vkCreateDescriptorPool failed";
        return false;
    }

    auto make_dsl = [&](const std::vector<VkDescriptorSetLayoutBinding>& bs, VkDescriptorSetLayout& out) -> bool {
        VkDescriptorSetLayoutCreateInfo ci{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO};
        ci.bindingCount = static_cast<uint32_t>(bs.size());
        ci.pBindings    = bs.data();
        return vkCreateDescriptorSetLayout(vkdev, &ci, nullptr, &out) == VK_SUCCESS;
    };
    auto make_pl = [&](VkDescriptorSetLayout dsl, VkPipelineLayout& out) -> bool {
        VkPipelineLayoutCreateInfo ci{VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO};
        ci.setLayoutCount = 1u;
        ci.pSetLayouts    = &dsl;
        return vkCreatePipelineLayout(vkdev, &ci, nullptr, &out) == VK_SUCCESS;
    };

    if (!make_dsl({
            make_binding(0, VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, VK_SHADER_STAGE_VERTEX_BIT | VK_SHADER_STAGE_FRAGMENT_BIT),
            make_binding(1, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, VK_SHADER_STAGE_VERTEX_BIT | VK_SHADER_STAGE_FRAGMENT_BIT),
            make_binding(2, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, VK_SHADER_STAGE_FRAGMENT_BIT),
            make_binding(3, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, VK_SHADER_STAGE_FRAGMENT_BIT),
            make_binding(4, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, VK_SHADER_STAGE_FRAGMENT_BIT),
            make_binding(5, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, VK_SHADER_STAGE_FRAGMENT_BIT),
        }, dsl_decal_) ||
        !make_dsl({
            make_binding(0, VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, VK_SHADER_STAGE_VERTEX_BIT | VK_SHADER_STAGE_FRAGMENT_BIT),
            make_binding(1, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, VK_SHADER_STAGE_VERTEX_BIT),
            make_binding(2, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, VK_SHADER_STAGE_FRAGMENT_BIT),
            make_binding(3, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, VK_SHADER_STAGE_FRAGMENT_BIT),
            make_binding(4, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, VK_SHADER_STAGE_FRAGMENT_BIT),
        }, dsl_wboit_) ||
        !make_dsl({
            make_binding(0, VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, VK_SHADER_STAGE_COMPUTE_BIT),
            make_binding(1, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, VK_SHADER_STAGE_COMPUTE_BIT),
            make_binding(2, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, VK_SHADER_STAGE_COMPUTE_BIT),
            make_binding(3, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, VK_SHADER_STAGE_COMPUTE_BIT),
            make_binding(4, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, VK_SHADER_STAGE_COMPUTE_BIT),
            make_binding(5, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, VK_SHADER_STAGE_COMPUTE_BIT),
            make_binding(6, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, VK_SHADER_STAGE_COMPUTE_BIT),
            make_binding(7, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, VK_SHADER_STAGE_COMPUTE_BIT),
        }, dsl_comp_) ||
        !make_pl(dsl_decal_, pl_decal_) ||
        !make_pl(dsl_wboit_, pl_wboit_) ||
        !make_pl(dsl_comp_,  pl_comp_)) {
        out_error = "Failed to create VFX descriptor/pipeline layouts";
        return false;
    }

    auto load_mod = [&](const std::string& fn) -> VkShaderModule {
        return dev_->load_spv_file(cfg_.shader_spv_dir + "/" + fn);
    };

    VkShaderModule sm_dec_v  = load_mod("vfx_decal.vert.spv");
    VkShaderModule sm_dec_f  = load_mod("vfx_decal.frag.spv");
    VkShaderModule sm_dec_fi = load_mod("vfx_decal_inspect.frag.spv");
    VkShaderModule sm_prt_v  = load_mod("vfx_particle.vert.spv");
    VkShaderModule sm_prt_f  = load_mod("vfx_particle.frag.spv");
    VkShaderModule sm_prt_fi = load_mod("vfx_particle_inspect.frag.spv");
    VkShaderModule sm_rib_v  = load_mod("vfx_ribbon.vert.spv");
    VkShaderModule sm_rib_f  = load_mod("vfx_ribbon.frag.spv");
    VkShaderModule sm_rib_fi = load_mod("vfx_ribbon_inspect.frag.spv");
    VkShaderModule sm_cmp    = load_mod("vfx_wboit_comp.comp.spv");
    VkShaderModule sm_cmp_i  = load_mod("vfx_wboit_comp_inspect.comp.spv");

    auto destroy_mods = [&]() {
        VkShaderModule all[] = {sm_dec_v, sm_dec_f, sm_dec_fi, sm_prt_v, sm_prt_f, sm_prt_fi,
                                sm_rib_v, sm_rib_f, sm_rib_fi, sm_cmp, sm_cmp_i};
        for (auto m : all) if (m) vkDestroyShaderModule(vkdev, m, nullptr);
    };

    if (!sm_dec_v || !sm_dec_f || !sm_dec_fi || !sm_prt_v || !sm_prt_f || !sm_prt_fi ||
        !sm_rib_v || !sm_rib_f || !sm_rib_fi || !sm_cmp || !sm_cmp_i) {
        destroy_mods();
        out_error = "Failed to load VFX SPIR-V shaders from " + cfg_.shader_spv_dir;
        return false;
    }

    VkViewport vp{0.0f, 0.0f, static_cast<float>(cfg_.width), static_cast<float>(cfg_.height), 0.0f, 1.0f};
    VkRect2D   sc{{0, 0}, {cfg_.width, cfg_.height}};
    VkPipelineViewportStateCreateInfo vpci{VK_STRUCTURE_TYPE_PIPELINE_VIEWPORT_STATE_CREATE_INFO};
    vpci.viewportCount = 1u; vpci.pViewports = &vp;
    vpci.scissorCount  = 1u; vpci.pScissors  = &sc;

    VkPipelineInputAssemblyStateCreateInfo iaci{VK_STRUCTURE_TYPE_PIPELINE_INPUT_ASSEMBLY_STATE_CREATE_INFO};
    iaci.topology = VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST;

    VkPipelineMultisampleStateCreateInfo msci{VK_STRUCTURE_TYPE_PIPELINE_MULTISAMPLE_STATE_CREATE_INFO};
    msci.rasterizationSamples = VK_SAMPLE_COUNT_1_BIT;

    auto build_decal_pipe = [&](VkShaderModule fs, VkPipeline& out_p) -> bool {
        VkPipelineShaderStageCreateInfo stages[2]{};
        stages[0].sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
        stages[0].stage = VK_SHADER_STAGE_VERTEX_BIT;   stages[0].module = sm_dec_v; stages[0].pName = "main";
        stages[1].sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
        stages[1].stage = VK_SHADER_STAGE_FRAGMENT_BIT; stages[1].module = fs;       stages[1].pName = "main";

        VkVertexInputBindingDescription vbd{0, sizeof(float) * 3u, VK_VERTEX_INPUT_RATE_VERTEX};
        VkVertexInputAttributeDescription vad{0, 0, VK_FORMAT_R32G32B32_SFLOAT, 0};
        VkPipelineVertexInputStateCreateInfo vici{VK_STRUCTURE_TYPE_PIPELINE_VERTEX_INPUT_STATE_CREATE_INFO};
        vici.vertexBindingDescriptionCount   = 1u; vici.pVertexBindingDescriptions   = &vbd;
        vici.vertexAttributeDescriptionCount = 1u; vici.pVertexAttributeDescriptions = &vad;

        // Cull front faces of OBB cube so decals still render when camera is inside the OBB!
        VkPipelineRasterizationStateCreateInfo rsci{VK_STRUCTURE_TYPE_PIPELINE_RASTERIZATION_STATE_CREATE_INFO};
        rsci.polygonMode = VK_POLYGON_MODE_FILL;
        rsci.cullMode    = VK_CULL_MODE_FRONT_BIT;
        rsci.frontFace   = VK_FRONT_FACE_COUNTER_CLOCKWISE;
        rsci.lineWidth   = 1.0f;

        VkPipelineDepthStencilStateCreateInfo dsci{VK_STRUCTURE_TYPE_PIPELINE_DEPTH_STENCIL_STATE_CREATE_INFO};
        dsci.depthTestEnable  = VK_FALSE;
        dsci.depthWriteEnable = VK_FALSE;

        // Premultiplied alpha-over blend identically on both attachments (0 independentBlend required)
        VkPipelineColorBlendAttachmentState cba[2]{};
        cba[0].blendEnable         = VK_TRUE;
        cba[0].srcColorBlendFactor = VK_BLEND_FACTOR_ONE;
        cba[0].dstColorBlendFactor = VK_BLEND_FACTOR_ONE_MINUS_SRC_ALPHA;
        cba[0].colorBlendOp        = VK_BLEND_OP_ADD;
        cba[0].srcAlphaBlendFactor = VK_BLEND_FACTOR_ONE;
        cba[0].dstAlphaBlendFactor = VK_BLEND_FACTOR_ONE_MINUS_SRC_ALPHA;
        cba[0].alphaBlendOp        = VK_BLEND_OP_ADD;
        cba[0].colorWriteMask      = 0xFu;
        cba[1]                     = cba[0];

        VkPipelineColorBlendStateCreateInfo cbci{VK_STRUCTURE_TYPE_PIPELINE_COLOR_BLEND_STATE_CREATE_INFO};
        cbci.attachmentCount = 2u; cbci.pAttachments = cba;

        VkGraphicsPipelineCreateInfo gpci{VK_STRUCTURE_TYPE_GRAPHICS_PIPELINE_CREATE_INFO};
        gpci.stageCount          = 2u; gpci.pStages = stages;
        gpci.pVertexInputState   = &vici;
        gpci.pInputAssemblyState = &iaci;
        gpci.pViewportState      = &vpci;
        gpci.pRasterizationState = &rsci;
        gpci.pMultisampleState   = &msci;
        gpci.pDepthStencilState  = &dsci;
        gpci.pColorBlendState    = &cbci;
        gpci.layout              = pl_decal_;
        gpci.renderPass          = rp_decal_;
        return vkCreateGraphicsPipelines(vkdev, dev_->pipe_cache(), 1u, &gpci, nullptr, &out_p) == VK_SUCCESS;
    };

    auto build_wboit_pipe = [&](VkShaderModule vs, VkShaderModule fs, bool is_ribbon, bool inspect_mode, VkPipeline& out_p) -> bool {
        VkPipelineShaderStageCreateInfo stages[2]{};
        stages[0].sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
        stages[0].stage = VK_SHADER_STAGE_VERTEX_BIT;   stages[0].module = vs; stages[0].pName = "main";
        stages[1].sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
        stages[1].stage = VK_SHADER_STAGE_FRAGMENT_BIT; stages[1].module = fs; stages[1].pName = "main";

        VkVertexInputBindingDescription vbd{0, sizeof(VfxRibbonVertexGpu), VK_VERTEX_INPUT_RATE_VERTEX};
        VkVertexInputAttributeDescription vads[4] = {
            {0, 0, VK_FORMAT_R32G32B32A32_SFLOAT, offsetof(VfxRibbonVertexGpu, pos_u)},
            {1, 0, VK_FORMAT_R32G32B32A32_SFLOAT, offsetof(VfxRibbonVertexGpu, color_rgba)},
            {2, 0, VK_FORMAT_R32G32B32A32_SFLOAT, offsetof(VfxRibbonVertexGpu, params)},
            {3, 0, VK_FORMAT_R32G32B32A32_UINT,   offsetof(VfxRibbonVertexGpu, meta)},
        };
        VkPipelineVertexInputStateCreateInfo vici{VK_STRUCTURE_TYPE_PIPELINE_VERTEX_INPUT_STATE_CREATE_INFO};
        if (is_ribbon) {
            vici.vertexBindingDescriptionCount   = 1u; vici.pVertexBindingDescriptions   = &vbd;
            vici.vertexAttributeDescriptionCount = 4u; vici.pVertexAttributeDescriptions = vads;
        }

        VkPipelineRasterizationStateCreateInfo rsci{VK_STRUCTURE_TYPE_PIPELINE_RASTERIZATION_STATE_CREATE_INFO};
        rsci.polygonMode = VK_POLYGON_MODE_FILL;
        rsci.cullMode    = VK_CULL_MODE_NONE; // Double-sided particles & ribbons
        rsci.frontFace   = VK_FRONT_FACE_COUNTER_CLOCKWISE;
        rsci.lineWidth   = 1.0f;

        // Fast path: hardware Reversed-Z early depth rejection (GREATER, write=OFF).
        // Inspect path: depthTest=OFF so fragment shader counts depth_failed_frags for Why-Invisible!
        VkPipelineDepthStencilStateCreateInfo dsci{VK_STRUCTURE_TYPE_PIPELINE_DEPTH_STENCIL_STATE_CREATE_INFO};
        dsci.depthTestEnable  = inspect_mode ? VK_FALSE : VK_TRUE;
        dsci.depthWriteEnable = VK_FALSE;
        dsci.depthCompareOp   = VK_COMPARE_OP_GREATER;

        // McGuire & Bavoil WBOIT with additive log-revealage (identical blend state -> 0 independentBlend):
        // Attachment 0 (accum):      ONE + ONE -> sum(C_i * a_i * w_i, a_i * w_i)
        // Attachment 1 (log_reveal): ONE + ONE -> sum(-ln(1 - a_i)), composite evaluates exp(-sum) == prod(1 - a_i)
        VkPipelineColorBlendAttachmentState cba[2]{};
        cba[0].blendEnable         = VK_TRUE;
        cba[0].srcColorBlendFactor = VK_BLEND_FACTOR_ONE;
        cba[0].dstColorBlendFactor = VK_BLEND_FACTOR_ONE;
        cba[0].colorBlendOp        = VK_BLEND_OP_ADD;
        cba[0].srcAlphaBlendFactor = VK_BLEND_FACTOR_ONE;
        cba[0].dstAlphaBlendFactor = VK_BLEND_FACTOR_ONE;
        cba[0].alphaBlendOp        = VK_BLEND_OP_ADD;
        cba[0].colorWriteMask      = 0xFu;
        cba[1]                     = cba[0];

        VkPipelineColorBlendStateCreateInfo cbci{VK_STRUCTURE_TYPE_PIPELINE_COLOR_BLEND_STATE_CREATE_INFO};
        cbci.attachmentCount = 2u; cbci.pAttachments = cba;

        VkGraphicsPipelineCreateInfo gpci{VK_STRUCTURE_TYPE_GRAPHICS_PIPELINE_CREATE_INFO};
        gpci.stageCount          = 2u; gpci.pStages = stages;
        gpci.pVertexInputState   = &vici;
        gpci.pInputAssemblyState = &iaci;
        gpci.pViewportState      = &vpci;
        gpci.pRasterizationState = &rsci;
        gpci.pMultisampleState   = &msci;
        gpci.pDepthStencilState  = &dsci;
        gpci.pColorBlendState    = &cbci;
        gpci.layout              = pl_wboit_;
        gpci.renderPass          = rp_wboit_;
        return vkCreateGraphicsPipelines(vkdev, dev_->pipe_cache(), 1u, &gpci, nullptr, &out_p) == VK_SUCCESS;
    };

    auto build_comp_pipe = [&](VkShaderModule cs, VkPipeline& out_p) -> bool {
        VkComputePipelineCreateInfo cpci{VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO};
        cpci.stage.sType  = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
        cpci.stage.stage  = VK_SHADER_STAGE_COMPUTE_BIT;
        cpci.stage.module = cs;
        cpci.stage.pName  = "main";
        cpci.layout       = pl_comp_;
        return vkCreateComputePipelines(vkdev, dev_->pipe_cache(), 1u, &cpci, nullptr, &out_p) == VK_SUCCESS;
    };

    const bool ok =
        build_decal_pipe(sm_dec_f,  pipe_decal_) &&
        build_decal_pipe(sm_dec_fi, pipe_decal_inspect_) &&
        build_wboit_pipe(sm_prt_v, sm_prt_f,  false, false, pipe_particle_) &&
        build_wboit_pipe(sm_prt_v, sm_prt_fi, false, true,  pipe_particle_inspect_) &&
        build_wboit_pipe(sm_rib_v, sm_rib_f,  true,  false, pipe_ribbon_) &&
        build_wboit_pipe(sm_rib_v, sm_rib_fi, true,  true,  pipe_ribbon_inspect_) &&
        build_comp_pipe(sm_cmp,   pipe_comp_) &&
        build_comp_pipe(sm_cmp_i, pipe_comp_inspect_);

    destroy_mods();
    if (!ok) {
        out_error = "Failed to build one or more VFX Vulkan pipelines";
        return false;
    }
    return true;
}

void VfxRenderer::update_slot_descriptors(RingSlot& s,
                                          VkImageView color_view,
                                          VkImageView depth_view,
                                          VkImageView normal_view,
                                          VkImageView trans_id_view) {
    VkDevice vkdev = dev_->device();
    VkSampler nearest = dev_->nearest_sampler();

    VkDescriptorBufferInfo bi_ubo{dev_->get_buffer(s.ubo).buf, 0, VK_WHOLE_SIZE};
    VkDescriptorBufferInfo bi_dec{dev_->get_buffer(s.decals).buf, 0, VK_WHOLE_SIZE};
    VkDescriptorBufferInfo bi_prt{dev_->get_buffer(s.particles).buf, 0, VK_WHOLE_SIZE};
    VkDescriptorBufferInfo bi_ist{dev_->get_buffer(s.inspect_stats).buf, 0, VK_WHOLE_SIZE};

    VkDescriptorImageInfo ii_dep{nearest, depth_view, VK_IMAGE_LAYOUT_DEPTH_STENCIL_READ_ONLY_OPTIMAL};
    VkDescriptorImageInfo ii_nrm{nearest, normal_view, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL};
    VkDescriptorImageInfo ii_fid{VK_NULL_HANDLE, dev_->get_texture(rt_vfx_front_id_).view, VK_IMAGE_LAYOUT_GENERAL};
    VkDescriptorImageInfo ii_dcol{nearest, dev_->get_texture(rt_decal_color_).view, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL};
    VkDescriptorImageInfo ii_drgh{nearest, dev_->get_texture(rt_decal_rough_).view, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL};
    VkDescriptorImageInfo ii_acc{nearest, dev_->get_texture(rt_wboit_accum_).view, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL};
    VkDescriptorImageInfo ii_rev{nearest, dev_->get_texture(rt_wboit_reveal_).view, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL};
    VkDescriptorImageInfo ii_col{VK_NULL_HANDLE, color_view, VK_IMAGE_LAYOUT_GENERAL};
    VkDescriptorImageInfo ii_tid{VK_NULL_HANDLE, trans_id_view ? trans_id_view : dev_->get_texture(dummy_trans_id_).view,
                                 VK_IMAGE_LAYOUT_GENERAL};

    auto wb = [](VkDescriptorSet ds, uint32_t b, VkDescriptorType t, const VkDescriptorBufferInfo* bi) {
        VkWriteDescriptorSet w{VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET};
        w.dstSet = ds; w.dstBinding = b; w.descriptorCount = 1u; w.descriptorType = t; w.pBufferInfo = bi;
        return w;
    };
    auto wi = [](VkDescriptorSet ds, uint32_t b, VkDescriptorType t, const VkDescriptorImageInfo* ii) {
        VkWriteDescriptorSet w{VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET};
        w.dstSet = ds; w.dstBinding = b; w.descriptorCount = 1u; w.descriptorType = t; w.pImageInfo = ii;
        return w;
    };

    VkWriteDescriptorSet writes[19] = {
        wb(s.ds_decal, 0, VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, &bi_ubo),
        wb(s.ds_decal, 1, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, &bi_dec),
        wi(s.ds_decal, 2, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, &ii_dep),
        wi(s.ds_decal, 3, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, &ii_nrm),
        wi(s.ds_decal, 4, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, &ii_fid),
        wb(s.ds_decal, 5, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, &bi_ist),

        wb(s.ds_wboit, 0, VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, &bi_ubo),
        wb(s.ds_wboit, 1, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, &bi_prt),
        wi(s.ds_wboit, 2, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, &ii_dep),
        wi(s.ds_wboit, 3, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, &ii_fid),
        wb(s.ds_wboit, 4, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, &bi_ist),

        wb(s.ds_comp,  0, VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, &bi_ubo),
        wi(s.ds_comp,  1, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, &ii_dcol),
        wi(s.ds_comp,  2, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, &ii_drgh),
        wi(s.ds_comp,  3, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, &ii_acc),
        wi(s.ds_comp,  4, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, &ii_rev),
        wi(s.ds_comp,  5, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, &ii_col),
        wi(s.ds_comp,  6, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, &ii_fid),
        wi(s.ds_comp,  7, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, &ii_tid),
    };
    vkUpdateDescriptorSets(vkdev, 19u, writes, 0u, nullptr);
}

void VfxRenderer::shutdown() {
    if (!dev_) return;
    VkDevice vkdev = dev_->device();
    if (vkdev) {
        vkDeviceWaitIdle(vkdev);
        auto dp = [&](VkPipeline& p) { if (p) { vkDestroyPipeline(vkdev, p, nullptr); p = VK_NULL_HANDLE; } };
        dp(pipe_decal_); dp(pipe_decal_inspect_);
        dp(pipe_particle_); dp(pipe_particle_inspect_);
        dp(pipe_ribbon_); dp(pipe_ribbon_inspect_);
        dp(pipe_comp_); dp(pipe_comp_inspect_);

        auto dpl = [&](VkPipelineLayout& l) { if (l) { vkDestroyPipelineLayout(vkdev, l, nullptr); l = VK_NULL_HANDLE; } };
        dpl(pl_decal_); dpl(pl_wboit_); dpl(pl_comp_);

        auto ddsl = [&](VkDescriptorSetLayout& l) { if (l) { vkDestroyDescriptorSetLayout(vkdev, l, nullptr); l = VK_NULL_HANDLE; } };
        ddsl(dsl_decal_); ddsl(dsl_wboit_); ddsl(dsl_comp_);

        if (desc_pool_) { vkDestroyDescriptorPool(vkdev, desc_pool_, nullptr); desc_pool_ = VK_NULL_HANDLE; }
        if (fb_decal_)  { vkDestroyFramebuffer(vkdev, fb_decal_, nullptr); fb_decal_ = VK_NULL_HANDLE; }
        if (fb_wboit_)  { vkDestroyFramebuffer(vkdev, fb_wboit_, nullptr); fb_wboit_ = VK_NULL_HANDLE; fb_wboit_depth_vw_ = VK_NULL_HANDLE; }
        if (rp_decal_)  { vkDestroyRenderPass(vkdev, rp_decal_, nullptr); rp_decal_ = VK_NULL_HANDLE; }
        if (rp_wboit_)  { vkDestroyRenderPass(vkdev, rp_wboit_, nullptr); rp_wboit_ = VK_NULL_HANDLE; }

        for (auto& s : slots_) {
            if (s.ts_pool)  { vkDestroyQueryPool(vkdev, s.ts_pool, nullptr); s.ts_pool = VK_NULL_HANDLE; }
            if (s.fence)    { vkDestroyFence(vkdev, s.fence, nullptr); s.fence = VK_NULL_HANDLE; }
            if (s.cmd_pool) { vkDestroyCommandPool(vkdev, s.cmd_pool, nullptr); s.cmd_pool = VK_NULL_HANDLE; s.cmd = VK_NULL_HANDLE; }
            if (s.ubo)           { dev_->destroy_buffer(s.ubo); s.ubo = {}; }
            if (s.particles)     { dev_->destroy_buffer(s.particles); s.particles = {}; }
            if (s.ribbon_verts)  { dev_->destroy_buffer(s.ribbon_verts); s.ribbon_verts = {}; }
            if (s.ribbon_indices){ dev_->destroy_buffer(s.ribbon_indices); s.ribbon_indices = {}; }
            if (s.decals)        { dev_->destroy_buffer(s.decals); s.decals = {}; }
            if (s.inspect_stats) { dev_->destroy_buffer(s.inspect_stats); s.inspect_stats = {}; }
            s.submitted = false;
        }
        auto db = [&](BufferHandle& h) { if (h) { dev_->destroy_buffer(h); h = {}; } };
        auto dt = [&](TextureHandle& h) { if (h) { dev_->destroy_texture(h); h = {}; } };
        db(cube_vbo_); db(cube_ibo_); db(rb_color_); db(rb_trans_id_);
        dt(rt_decal_color_); dt(rt_decal_rough_); dt(rt_wboit_accum_);
        dt(rt_wboit_reveal_); dt(rt_vfx_front_id_); dt(dummy_trans_id_);
    }
    initialized_ = false;
    dev_ = nullptr;
}

} // namespace ae::vfx
