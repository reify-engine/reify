// engine/modules/gfx/src/t3_hybrid_rt.cpp
// Track R2-B Layers 2..6 (QualityTier::T3):
//   - Layer 2 (T3-a): Dynamic BLAS/TLAS update + Half-Res Hardware VK_KHR_ray_query Shadows + Joint Bilateral Filter
//   - Layer 3 (T3-b): Half-Res 1-Bounce Ray-Query GI + SVGF Temporal Accumulation + 3-Pass A-Trous Denoise
//   - Layer 4 (T3-c): Motion Vector + Halton Jitter Temporal Upscale (1080p->1080p TAA & 1440p->4K Upscale)
//   - Layer 5 (T3-d): Forward Translucent / Water Pass (Hardware RQ Reflections + Beer-Lambert Depth Attenuation)
//   - Layer 6 (T3-e): 160x90x64 Froxel Volumetric Fog & Ray-Queried Light Shafts (100% Data-Driven)

#include "ae/gfx/t1_renderer.hpp"
#include "ae/core/hash.hpp"

#include <algorithm>
#include <cstdio>
#include <cstring>

namespace ae::gfx {

namespace {

uint64_t align_up_u64(uint64_t v, uint64_t a) {
    return (a > 1u) ? ((v + a - 1u) & ~(a - 1u)) : v;
}

} // namespace

uint32_t T1Renderer::create_blas_for_mesh(uint32_t vertex_offset, uint32_t vertex_count,
                                          uint32_t index_offset, uint32_t index_count,
                                          bool dynamic_skin) {
    if (cfg_.max_tier < QualityTier::T3 || !dev_->ray_query_enabled() ||
        vertex_count == 0u || index_count < 3u) {
        return T1_INVALID_INDEX;
    }

    const uint32_t tri_count = index_count / 3u;
    const uint64_t v_addr = dev_->get_buffer(unified_vbo_).device_address +
                            static_cast<uint64_t>(vertex_offset) * sizeof(ReifyVertex);
    const uint64_t i_addr = dev_->get_buffer(unified_ibo_).device_address +
                            static_cast<uint64_t>(index_offset) * sizeof(uint32_t);

    VkAccelerationStructureGeometryTrianglesDataKHR tris{};
    tris.sType                    = VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_GEOMETRY_TRIANGLES_DATA_KHR;
    tris.vertexFormat             = VK_FORMAT_R32G32B32_SFLOAT;
    tris.vertexData.deviceAddress = v_addr;
    tris.vertexStride             = sizeof(ReifyVertex);
    tris.maxVertex                = vertex_count - 1u;
    tris.indexType                = VK_INDEX_TYPE_UINT32;
    tris.indexData.deviceAddress  = i_addr;

    VkAccelerationStructureGeometryKHR geom{};
    geom.sType              = VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_GEOMETRY_KHR;
    geom.flags              = 0u; // Per-instance FORCE_OPAQUE controls opaque vs alpha-mask candidate testing
    geom.geometryType       = VK_GEOMETRY_TYPE_TRIANGLES_KHR;
    geom.geometry.triangles = tris;

    VkBuildAccelerationStructureFlagsKHR bflags = dynamic_skin
        ? (VK_BUILD_ACCELERATION_STRUCTURE_PREFER_FAST_BUILD_BIT_KHR |
           VK_BUILD_ACCELERATION_STRUCTURE_ALLOW_UPDATE_BIT_KHR)
        : VK_BUILD_ACCELERATION_STRUCTURE_PREFER_FAST_TRACE_BIT_KHR;

    VkAccelerationStructureBuildGeometryInfoKHR bgi{};
    bgi.sType         = VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_BUILD_GEOMETRY_INFO_KHR;
    bgi.type          = VK_ACCELERATION_STRUCTURE_TYPE_BOTTOM_LEVEL_KHR;
    bgi.flags         = bflags;
    bgi.mode          = VK_BUILD_ACCELERATION_STRUCTURE_MODE_BUILD_KHR;
    bgi.geometryCount = 1u;
    bgi.pGeometries   = &geom;

    VkAccelerationStructureBuildSizesInfoKHR bsi{};
    bsi.sType = VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_BUILD_SIZES_INFO_KHR;
    dev_->pfn_get_as_build_sizes()(dev_->device(), VK_ACCELERATION_STRUCTURE_BUILD_TYPE_DEVICE_KHR,
                                   &bgi, &tri_count, &bsi);

    BlasEntry entry{};
    entry.vertex_offset  = vertex_offset;
    entry.vertex_count   = vertex_count;
    entry.index_offset   = index_offset;
    entry.tri_count      = tri_count;
    entry.dynamic_skin   = dynamic_skin;
    entry.build_scratch  = bsi.buildScratchSize;
    entry.update_scratch = bsi.updateScratchSize;

    entry.as.buffer = dev_->create_buffer_ext(
        {"t3_blas", bsi.accelerationStructureSize, BufferUsage::Storage, MemoryHint::DeviceLocal},
        VK_BUFFER_USAGE_ACCELERATION_STRUCTURE_STORAGE_BIT_KHR, true, 4);

    VkAccelerationStructureCreateInfoKHR asci{};
    asci.sType  = VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_CREATE_INFO_KHR;
    asci.buffer = dev_->get_buffer(entry.as.buffer).buf;
    asci.size   = bsi.accelerationStructureSize;
    asci.type   = VK_ACCELERATION_STRUCTURE_TYPE_BOTTOM_LEVEL_KHR;
    if (dev_->pfn_create_as()(dev_->device(), &asci, nullptr, &entry.as.handle) != VK_SUCCESS) {
        std::fprintf(stderr, "[ae::gfx::T3] vkCreateAccelerationStructureKHR(BLAS) failed.\n");
        return T1_INVALID_INDEX;
    }

    VkAccelerationStructureDeviceAddressInfoKHR dai{};
    dai.sType                 = VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_DEVICE_ADDRESS_INFO_KHR;
    dai.accelerationStructure = entry.as.handle;
    entry.as.address = dev_->pfn_get_as_address()(dev_->device(), &dai);

    // Build initial BLAS synchronously at mesh registration time (static meshes stay built forever;
    // dynamic skinned meshes are refit/updated on GPU every frame after t1_skin_dqs.comp!)
    const uint64_t align = dev_->min_as_scratch_align();
    const uint64_t sc_sz = std::max<uint64_t>(bsi.buildScratchSize, 256uLL) + align;
    BufferHandle tmp_scratch = dev_->create_buffer_ext(
        {"t3_blas_init_scratch", sc_sz, BufferUsage::Storage, MemoryHint::DeviceLocal},
        0u, true, 3);
    const uint64_t sc_addr = align_up_u64(dev_->get_buffer(tmp_scratch).device_address, align);

    bgi.dstAccelerationStructure  = entry.as.handle;
    bgi.scratchData.deviceAddress = sc_addr;

    VkAccelerationStructureBuildRangeInfoKHR bri{};
    bri.primitiveCount = tri_count;
    const VkAccelerationStructureBuildRangeInfoKHR* p_bri = &bri;

    VkCommandBuffer cmd = dev_->begin_setup_cmd();
    dev_->pfn_cmd_build_as()(cmd, 1u, &bgi, &p_bri);
    dev_->end_setup_cmd(cmd);
    dev_->destroy_buffer(tmp_scratch);

    entry.as.built = true;
    const uint32_t idx = static_cast<uint32_t>(blases_.size());
    blases_.push_back(entry);
    return idx;
}

bool T1Renderer::init_t3_resources(std::string& out_error) {
    if (!dev_->ray_query_enabled()) {
        out_error = "QualityTier::T3 requires VK_KHR_ray_query & VK_KHR_acceleration_structure enabled";
        return false;
    }
    VkDevice vkdev = dev_->device();
    const uint32_t W      = cfg_.width;
    const uint32_t H      = cfg_.height;
    const uint32_t ring_n = dev_->frames_in_flight();

    // 1. Per-frame T3 dynamic buffers (allocated BEFORE initial 0-instance TLAS build so deviceAddress is valid!)
    for (uint32_t s = 0; s < ring_n; ++s) {
        auto& fb = frame_bufs_[s];
        fb.t3_rt_meta = dev_->create_buffer({
            "t3_rt_meta", static_cast<uint64_t>(cfg_.max_instances) * sizeof(T3RtInstanceMetaGpu),
            BufferUsage::Storage, MemoryHint::HostShared
        }, 3);
        fb.t3_tlas_instances = dev_->create_buffer_ext({
            "t3_tlas_insts", static_cast<uint64_t>(cfg_.max_instances) * sizeof(VkAccelerationStructureInstanceKHR),
            BufferUsage::Storage, MemoryHint::HostShared
        }, VK_BUFFER_USAGE_ACCELERATION_STRUCTURE_BUILD_INPUT_READ_ONLY_BIT_KHR, true, 3);
        fb.indirect_trans = dev_->create_buffer({
            "t3_ind_trans", static_cast<uint64_t>(cfg_.max_instances) * sizeof(VkDrawIndexedIndirectCommand),
            BufferUsage::Indirect | BufferUsage::Storage, MemoryHint::HostShared
        }, 3);
    }

    // 2. Pre-allocate persistent TLAS handle + reusable GPU scratch buffer (zero descriptor churn!)
    {
        const uint32_t max_inst = std::max(cfg_.max_instances, 64u);
        VkAccelerationStructureGeometryInstancesDataKHR inst_data{};
        inst_data.sType              = VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_GEOMETRY_INSTANCES_DATA_KHR;
        inst_data.arrayOfPointers    = VK_FALSE;
        inst_data.data.deviceAddress = dev_->get_buffer(frame_bufs_[0].t3_tlas_instances).device_address;

        VkAccelerationStructureGeometryKHR tgeom{};
        tgeom.sType              = VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_GEOMETRY_KHR;
        tgeom.geometryType       = VK_GEOMETRY_TYPE_INSTANCES_KHR;
        tgeom.flags              = 0u;
        tgeom.geometry.instances = inst_data;

        VkAccelerationStructureBuildGeometryInfoKHR tbgi{};
        tbgi.sType         = VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_BUILD_GEOMETRY_INFO_KHR;
        tbgi.type          = VK_ACCELERATION_STRUCTURE_TYPE_TOP_LEVEL_KHR;
        tbgi.flags         = VK_BUILD_ACCELERATION_STRUCTURE_PREFER_FAST_TRACE_BIT_KHR |
                             VK_BUILD_ACCELERATION_STRUCTURE_ALLOW_UPDATE_BIT_KHR;
        tbgi.mode          = VK_BUILD_ACCELERATION_STRUCTURE_MODE_BUILD_KHR;
        tbgi.geometryCount = 1u;
        tbgi.pGeometries   = &tgeom;

        VkAccelerationStructureBuildSizesInfoKHR tbsi{};
        tbsi.sType = VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_BUILD_SIZES_INFO_KHR;
        dev_->pfn_get_as_build_sizes()(vkdev, VK_ACCELERATION_STRUCTURE_BUILD_TYPE_DEVICE_KHR,
                                       &tbgi, &max_inst, &tbsi);

        tlas_.buffer = dev_->create_buffer_ext(
            {"t3_tlas", tbsi.accelerationStructureSize, BufferUsage::Storage, MemoryHint::DeviceLocal},
            VK_BUFFER_USAGE_ACCELERATION_STRUCTURE_STORAGE_BIT_KHR, true, 4);

        VkAccelerationStructureCreateInfoKHR asci{};
        asci.sType  = VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_CREATE_INFO_KHR;
        asci.buffer = dev_->get_buffer(tlas_.buffer).buf;
        asci.size   = tbsi.accelerationStructureSize;
        asci.type   = VK_ACCELERATION_STRUCTURE_TYPE_TOP_LEVEL_KHR;
        if (dev_->pfn_create_as()(vkdev, &asci, nullptr, &tlas_.handle) != VK_SUCCESS) {
            out_error = "vkCreateAccelerationStructureKHR(TLAS) failed";
            return false;
        }
        VkAccelerationStructureDeviceAddressInfoKHR dai{};
        dai.sType                 = VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_DEVICE_ADDRESS_INFO_KHR;
        dai.accelerationStructure = tlas_.handle;
        tlas_.address = dev_->pfn_get_as_address()(vkdev, &dai);

        // Allocate generous reusable scratch buffer for batched 100-actor BLAS refits + TLAS build (32 MiB)
        as_scratch_size_ = std::max<uint64_t>(tbsi.buildScratchSize, 32uLL * 1024uLL * 1024uLL);
        as_scratch_buf_ = dev_->create_buffer_ext(
            {"t3_as_scratch", as_scratch_size_, BufferUsage::Storage, MemoryHint::DeviceLocal},
            0u, true, 4);

        // Build empty 0-instance initial TLAS so handle is immediately valid for descriptors
        VkCommandBuffer cmd = dev_->begin_setup_cmd();
        tbgi.dstAccelerationStructure  = tlas_.handle;
        tbgi.scratchData.deviceAddress = align_up_u64(dev_->get_buffer(as_scratch_buf_).device_address, dev_->min_as_scratch_align());
        VkAccelerationStructureBuildRangeInfoKHR bri{};
        bri.primitiveCount = 0u;
        const VkAccelerationStructureBuildRangeInfoKHR* p_bri = &bri;
        dev_->pfn_cmd_build_as()(cmd, 1u, &tbgi, &p_bri);
        dev_->end_setup_cmd(cmd);
        tlas_.built           = true;
        prev_tlas_icnt_       = 0u;
        prev_tlas_insts_hash_ = 0u;
        prev_skin_poses_hash_ = 0u;
        tlas_valid_content_   = false;
    }

    // 3. T3 Render Targets
    rt_hdr_color_ = dev_->create_texture({"t3_hdr_color", Format::RGBA16Float, W, H, 1, 1,
        TextureUsage::Storage | TextureUsage::Sampled | TextureUsage::ColorTarget, MemoryHint::DeviceLocal}, 1, 1);

    for (int i = 0; i < 2; ++i) {
        rt_half_norm_depth_[i] = dev_->create_texture({i == 0 ? "t3_hnd_0" : "t3_hnd_1",
            Format::RGBA32Float, half_w_, half_h_, 1, 1,
            TextureUsage::Storage | TextureUsage::Sampled | TextureUsage::TransferDst, MemoryHint::DeviceLocal}, 1, 1);
        rt_gi_hist_[i] = dev_->create_texture({i == 0 ? "t3_gi_hist_0" : "t3_gi_hist_1",
            Format::RGBA16Float, half_w_, half_h_, 1, 1,
            TextureUsage::Storage | TextureUsage::Sampled | TextureUsage::TransferDst, MemoryHint::DeviceLocal}, 1, 1);
        rt_gi_moments_[i] = dev_->create_texture({i == 0 ? "t3_gi_mom_0" : "t3_gi_mom_1",
            Format::RG16Float, half_w_, half_h_, 1, 1,
            TextureUsage::Storage | TextureUsage::Sampled | TextureUsage::TransferDst, MemoryHint::DeviceLocal}, 1, 1);
        rt_taa_hist_[i] = dev_->create_texture({i == 0 ? "t3_taa_hist_0" : "t3_taa_hist_1",
            Format::RGBA16Float, out_w_, out_h_, 1, 1,
            TextureUsage::Storage | TextureUsage::Sampled | TextureUsage::TransferDst, MemoryHint::DeviceLocal}, 1, 1);
    }

    rt_rq_shadow_raw_  = dev_->create_texture({"t3_sh_raw",  Format::RG16Float,   half_w_, half_h_, 1, 1,
        TextureUsage::Storage | TextureUsage::Sampled, MemoryHint::DeviceLocal}, 1, 1);
    rt_rq_shadow_filt_ = dev_->create_texture({"t3_sh_filt", Format::RG16Float,   half_w_, half_h_, 1, 1,
        TextureUsage::Storage | TextureUsage::Sampled, MemoryHint::DeviceLocal}, 1, 1);
    rt_gi_raw_         = dev_->create_texture({"t3_gi_raw",  Format::RGBA16Float, half_w_, half_h_, 1, 1,
        TextureUsage::Storage | TextureUsage::Sampled, MemoryHint::DeviceLocal}, 1, 1);
    rt_gi_atrous_ping_ = dev_->create_texture({"t3_gi_ping", Format::RGBA16Float, half_w_, half_h_, 1, 1,
        TextureUsage::Storage | TextureUsage::Sampled | TextureUsage::TransferDst, MemoryHint::DeviceLocal}, 1, 1);
    rt_gi_atrous_pong_ = dev_->create_texture({"t3_gi_pong", Format::RGBA16Float, half_w_, half_h_, 1, 1,
        TextureUsage::Storage | TextureUsage::Sampled, MemoryHint::DeviceLocal}, 1, 1);

    rt_froxel_scatter_ = dev_->create_texture_3d("t3_froxel_scatter", Format::RGBA16Float,
        T3_FROXEL_W, T3_FROXEL_H, T3_FROXEL_D,
        TextureUsage::Storage | TextureUsage::Sampled, 2);
    rt_froxel_accum_   = dev_->create_texture_3d("t3_froxel_accum",   Format::RGBA16Float,
        T3_FROXEL_W, T3_FROXEL_H, T3_FROXEL_D,
        TextureUsage::Storage | TextureUsage::Sampled | TextureUsage::TransferDst, 2);

    // Initialize all ping-pong history targets + Froxel accum to SHADER_READ_ONLY_OPTIMAL (cleared to 0 / transmittance=1)
    {
        VkCommandBuffer cmd = dev_->begin_setup_cmd();
        VkClearColorValue zero{};
        VkClearColorValue vol_id{{0.0f, 0.0f, 0.0f, 1.0f}};
        VkImageSubresourceRange rng{VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1};
        const TextureHandle hist_ths[8] = {
            rt_half_norm_depth_[0], rt_half_norm_depth_[1],
            rt_gi_hist_[0], rt_gi_hist_[1],
            rt_gi_moments_[0], rt_gi_moments_[1],
            rt_taa_hist_[0], rt_taa_hist_[1]
        };
        for (TextureHandle th : hist_ths) {
            VkImage img = dev_->get_texture(th).img;
            T1VulkanDevice::cmd_transition_image(cmd, img,
                VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
                VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT,
                0, VK_ACCESS_TRANSFER_WRITE_BIT);
            vkCmdClearColorImage(cmd, img, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, &zero, 1, &rng);
            T1VulkanDevice::cmd_transition_image(cmd, img,
                VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
                VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                VK_ACCESS_TRANSFER_WRITE_BIT, VK_ACCESS_SHADER_READ_BIT);
        }
        VkImage fimg = dev_->get_texture(rt_froxel_accum_).img;
        T1VulkanDevice::cmd_transition_image(cmd, fimg,
            VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
            VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT,
            0, VK_ACCESS_TRANSFER_WRITE_BIT);
        vkCmdClearColorImage(cmd, fimg, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, &vol_id, 1, &rng);
        T1VulkanDevice::cmd_transition_image(cmd, fimg,
            VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
            VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT,
            VK_ACCESS_TRANSFER_WRITE_BIT, VK_ACCESS_SHADER_READ_BIT);
        dev_->end_setup_cmd(cmd);
    }

    // 4. Translucent / Water Forward Render Pass (LOADs HDR + Read-Only Opaque Depth!)
    {
        VkAttachmentDescription atts[2]{};
        atts[0].format         = VK_FORMAT_R16G16B16A16_SFLOAT;
        atts[0].samples        = VK_SAMPLE_COUNT_1_BIT;
        atts[0].loadOp         = VK_ATTACHMENT_LOAD_OP_LOAD;
        atts[0].storeOp        = VK_ATTACHMENT_STORE_OP_STORE;
        atts[0].stencilLoadOp  = VK_ATTACHMENT_LOAD_OP_DONT_CARE;
        atts[0].stencilStoreOp = VK_ATTACHMENT_STORE_OP_DONT_CARE;
        atts[0].initialLayout  = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL;
        atts[0].finalLayout    = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;

        atts[1].format         = VK_FORMAT_D32_SFLOAT;
        atts[1].samples        = VK_SAMPLE_COUNT_1_BIT;
        atts[1].loadOp         = VK_ATTACHMENT_LOAD_OP_LOAD;
        atts[1].storeOp        = VK_ATTACHMENT_STORE_OP_STORE;
        atts[1].stencilLoadOp  = VK_ATTACHMENT_LOAD_OP_DONT_CARE;
        atts[1].stencilStoreOp = VK_ATTACHMENT_STORE_OP_DONT_CARE;
        atts[1].initialLayout  = VK_IMAGE_LAYOUT_DEPTH_STENCIL_READ_ONLY_OPTIMAL;
        atts[1].finalLayout    = VK_IMAGE_LAYOUT_DEPTH_STENCIL_READ_ONLY_OPTIMAL;

        VkAttachmentReference cref{0, VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL};
        VkAttachmentReference dref{1, VK_IMAGE_LAYOUT_DEPTH_STENCIL_READ_ONLY_OPTIMAL};
        VkSubpassDescription sp{};
        sp.pipelineBindPoint       = VK_PIPELINE_BIND_POINT_GRAPHICS;
        sp.colorAttachmentCount    = 1;
        sp.pColorAttachments       = &cref;
        sp.pDepthStencilAttachment = &dref;

        VkSubpassDependency deps[2]{};
        deps[0].srcSubpass    = VK_SUBPASS_EXTERNAL;
        deps[0].dstSubpass    = 0;
        deps[0].srcStageMask  = VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT;
        deps[0].dstStageMask  = VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT | VK_PIPELINE_STAGE_EARLY_FRAGMENT_TESTS_BIT;
        deps[0].srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT;
        deps[0].dstAccessMask = VK_ACCESS_COLOR_ATTACHMENT_READ_BIT | VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT |
                                VK_ACCESS_DEPTH_STENCIL_ATTACHMENT_READ_BIT;

        deps[1].srcSubpass    = 0;
        deps[1].dstSubpass    = VK_SUBPASS_EXTERNAL;
        deps[1].srcStageMask  = VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT;
        deps[1].dstStageMask  = VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT;
        deps[1].srcAccessMask = VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT;
        deps[1].dstAccessMask = VK_ACCESS_SHADER_READ_BIT;

        VkRenderPassCreateInfo rpci{};
        rpci.sType           = VK_STRUCTURE_TYPE_RENDER_PASS_CREATE_INFO;
        rpci.attachmentCount = 2;
        rpci.pAttachments    = atts;
        rpci.subpassCount    = 1;
        rpci.pSubpasses      = &sp;
        rpci.dependencyCount = 2;
        rpci.pDependencies   = deps;
        if (vkCreateRenderPass(vkdev, &rpci, nullptr, &rp_translucent_) != VK_SUCCESS) {
            out_error = "vkCreateRenderPass(T3 Translucent) failed";
            return false;
        }

        VkImageView views[2] = {dev_->get_texture(rt_hdr_color_).view, dev_->get_texture(rt_depth_).view};
        VkFramebufferCreateInfo fbci{};
        fbci.sType           = VK_STRUCTURE_TYPE_FRAMEBUFFER_CREATE_INFO;
        fbci.renderPass      = rp_translucent_;
        fbci.attachmentCount = 2;
        fbci.pAttachments    = views;
        fbci.width           = W;
        fbci.height          = H;
        fbci.layers          = 1;
        if (vkCreateFramebuffer(vkdev, &fbci, nullptr, &fb_translucent_) != VK_SUCCESS) {
            out_error = "vkCreateFramebuffer(T3 Translucent) failed";
            return false;
        }
    }

    // 5. T3 Descriptor Pool & Layouts (bindless up to 16,384 textures)
    const bool use_uab = dev_->bindless_update_after_bind_enabled();
    VkDescriptorPoolSize pool_sizes[] = {
        {VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER,              ring_n * 48u},
        {VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,              ring_n * 96u},
        {VK_DESCRIPTOR_TYPE_ACCELERATION_STRUCTURE_KHR,  ring_n * 16u},
        {VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER,      ring_n * (max_bindless_textures_ * 6u + 64u)},
        {VK_DESCRIPTOR_TYPE_STORAGE_IMAGE,               ring_n * 40u},
    };
    VkDescriptorPoolCreateInfo dpci{};
    dpci.sType         = VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO;
    dpci.flags         = use_uab ? VkDescriptorPoolCreateFlags(VK_DESCRIPTOR_POOL_CREATE_UPDATE_AFTER_BIND_BIT) : VkDescriptorPoolCreateFlags(0);
    dpci.maxSets       = ring_n * 32u;
    dpci.poolSizeCount = static_cast<uint32_t>(std::size(pool_sizes));
    dpci.pPoolSizes    = pool_sizes;
    if (vkCreateDescriptorPool(vkdev, &dpci, nullptr, &t3_desc_pool_) != VK_SUCCESS) {
        out_error = "vkCreateDescriptorPool(T3) failed";
        return false;
    }

    auto make_dsl = [&](const std::vector<VkDescriptorSetLayoutBinding>& b, VkDescriptorSetLayout& out,
                        int bindless_binding_idx = -1) -> bool {
        VkDescriptorSetLayoutCreateInfo ci{};
        ci.sType        = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO;
        ci.bindingCount = static_cast<uint32_t>(b.size());
        ci.pBindings    = b.data();

        std::vector<VkDescriptorBindingFlags> bflags;
        VkDescriptorSetLayoutBindingFlagsCreateInfo bfci{};
        if (bindless_binding_idx >= 0 && use_uab) {
            ci.flags = VK_DESCRIPTOR_SET_LAYOUT_CREATE_UPDATE_AFTER_BIND_POOL_BIT;
            bflags.assign(b.size(), 0u);
            VkDescriptorBindingFlags f = VK_DESCRIPTOR_BINDING_PARTIALLY_BOUND_BIT |
                                         VK_DESCRIPTOR_BINDING_UPDATE_AFTER_BIND_BIT;
            if (dev_->bindless_update_unused_while_pending_enabled()) {
                f |= VK_DESCRIPTOR_BINDING_UPDATE_UNUSED_WHILE_PENDING_BIT;
            }
            bflags[static_cast<size_t>(bindless_binding_idx)] = f;
            bfci.sType         = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_BINDING_FLAGS_CREATE_INFO;
            bfci.bindingCount  = static_cast<uint32_t>(bflags.size());
            bfci.pBindingFlags = bflags.data();
            ci.pNext           = &bfci;
        }
        return vkCreateDescriptorSetLayout(vkdev, &ci, nullptr, &out) == VK_SUCCESS;
    };

    if (!make_dsl({
            {0,  VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER,             1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
            {1,  VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER,             1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
            {2,  VK_DESCRIPTOR_TYPE_ACCELERATION_STRUCTURE_KHR, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
            {3,  VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER,     1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
            {4,  VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER,     1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
            {5,  VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER,     1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
            {6,  VK_DESCRIPTOR_TYPE_STORAGE_IMAGE,              1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
            {7,  VK_DESCRIPTOR_TYPE_STORAGE_IMAGE,              1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
            {8,  VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,             1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
            {9,  VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,             1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
            {10, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,             1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
            {11, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,             1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
            {12, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER,     max_bindless_textures_, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
        }, dsl_t3_rq_shadow_, 12) ||
        !make_dsl({
            {0, VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER,         1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
            {1, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
            {2, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
            {3, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE,          1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
        }, dsl_t3_sh_filt_) ||
        !make_dsl({
            {0,  VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER,             1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
            {1,  VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER,             1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
            {2,  VK_DESCRIPTOR_TYPE_ACCELERATION_STRUCTURE_KHR, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
            {3,  VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,             1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
            {4,  VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,             1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
            {5,  VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,             1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
            {6,  VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,             1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
            {7,  VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,             1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
            {8,  VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER,     max_bindless_textures_, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
            {9,  VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER,     1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
            {10, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE,              1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
        }, dsl_t3_gi_trace_, 8) ||
        !make_dsl({
            {0, VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER,         1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
            {1, VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER,         1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
            {2, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
            {3, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
            {4, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
            {5, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
            {6, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
            {7, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
            {8, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE,          1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
            {9, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE,          1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
        }, dsl_t3_gi_temp_) ||
        !make_dsl({
            {0, VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER,         1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
            {1, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
            {2, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
            {3, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE,          1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
        }, dsl_t3_gi_atrous_) ||
        !make_dsl({
            {0, VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER,             1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
            {1, VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER,             1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
            {2, VK_DESCRIPTOR_TYPE_ACCELERATION_STRUCTURE_KHR, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
            {3, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,             1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
            {4, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE,              1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
        }, dsl_t3_frox_inj_) ||
        !make_dsl({
            {0, VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER,         1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
            {1, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
            {2, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE,          1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
        }, dsl_t3_frox_int_) ||
        !make_dsl({
            {0,  VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER,         1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
            {1,  VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER,         1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
            {2,  VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,         1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
            {3,  VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,         1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
            {4,  VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
            {5,  VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
            {6,  VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
            {7,  VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
            {8,  VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
            {9,  VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
            {10, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
            {11, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
            {12, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
            {13, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE,          1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
            {14, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE,          1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
            {15, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,         1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
            {16, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,         1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
            {17, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
        }, dsl_t3_shade_hdr_) ||
        !make_dsl({
            {0,  VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER,             1, VK_SHADER_STAGE_VERTEX_BIT | VK_SHADER_STAGE_FRAGMENT_BIT, nullptr},
            {1,  VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER,             1, VK_SHADER_STAGE_FRAGMENT_BIT, nullptr},
            {2,  VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,             1, VK_SHADER_STAGE_VERTEX_BIT,   nullptr},
            {3,  VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,             1, VK_SHADER_STAGE_FRAGMENT_BIT, nullptr},
            {4,  VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,             1, VK_SHADER_STAGE_FRAGMENT_BIT, nullptr},
            {5,  VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,             1, VK_SHADER_STAGE_FRAGMENT_BIT, nullptr},
            {6,  VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,             1, VK_SHADER_STAGE_FRAGMENT_BIT, nullptr},
            {7,  VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,             1, VK_SHADER_STAGE_FRAGMENT_BIT, nullptr},
            {8,  VK_DESCRIPTOR_TYPE_ACCELERATION_STRUCTURE_KHR, 1, VK_SHADER_STAGE_FRAGMENT_BIT, nullptr},
            {9,  VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER,     max_bindless_textures_, VK_SHADER_STAGE_FRAGMENT_BIT, nullptr},
            {10, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER,     1, VK_SHADER_STAGE_FRAGMENT_BIT, nullptr},
            {11, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER,     1, VK_SHADER_STAGE_FRAGMENT_BIT, nullptr},
        }, dsl_t3_trans_, 9) ||
        !make_dsl({
            {0, VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER,         1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
            {1, VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER,         1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
            {2, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,         1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
            {3, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
            {4, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
            {5, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
            {6, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
            {7, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE,          1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
            {8, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE,          1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
        }, dsl_t3_taa_)) {
        out_error = "T3 descriptor set layout creation failed";
        return false;
    }

    auto alloc_sets = [&](VkDescriptorSetLayout dsl, std::vector<VkDescriptorSet>& out) {
        out.resize(ring_n, VK_NULL_HANDLE);
        std::vector<VkDescriptorSetLayout> layouts(ring_n, dsl);
        VkDescriptorSetAllocateInfo ai{};
        ai.sType              = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO;
        ai.descriptorPool     = t3_desc_pool_;
        ai.descriptorSetCount = ring_n;
        ai.pSetLayouts        = layouts.data();
        vkAllocateDescriptorSets(vkdev, &ai, out.data());
    };

    for (int p = 0; p < 2; ++p) {
        alloc_sets(dsl_t3_rq_shadow_, ds_t3_rq_shadow_[p]);
        alloc_sets(dsl_t3_sh_filt_,   ds_t3_sh_filt_[p]);
        alloc_sets(dsl_t3_gi_trace_,  ds_t3_gi_trace_[p]);
        alloc_sets(dsl_t3_gi_temp_,   ds_t3_gi_temp_[p]);
        alloc_sets(dsl_t3_gi_atrous_, ds_t3_gi_atrous_s1_[p]);
        alloc_sets(dsl_t3_gi_atrous_, ds_t3_gi_atrous_s2_[p]);
        alloc_sets(dsl_t3_gi_atrous_, ds_t3_gi_atrous_s4_[p]);
        alloc_sets(dsl_t3_shade_hdr_, ds_t3_shade_hdr_[p]);
        alloc_sets(dsl_t3_taa_,       ds_t3_taa_[p]);
    }
    alloc_sets(dsl_t3_frox_inj_, ds_t3_frox_inj_);
    alloc_sets(dsl_t3_frox_int_, ds_t3_frox_int_);
    alloc_sets(dsl_t3_trans_,    ds_t3_trans_);

    // Populate all T3 descriptor sets once!
    const auto& def_white = dev_->get_texture(default_white_tex_);
    const uint32_t init_mat_desc_count = use_uab ? 1u : max_bindless_textures_;
    std::vector<VkDescriptorImageInfo> mat_imgs(init_mat_desc_count);
    for (auto& ii : mat_imgs) {
        ii.sampler     = dev_->linear_sampler();
        ii.imageView   = def_white.view;
        ii.imageLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
    }

    VkWriteDescriptorSetAccelerationStructureKHR as_w{};
    as_w.sType                      = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET_ACCELERATION_STRUCTURE_KHR;
    as_w.accelerationStructureCount = 1u;
    as_w.pAccelerationStructures    = &tlas_.handle;

    VkDescriptorBufferInfo b_vbo{dev_->get_buffer(unified_vbo_).buf, 0, VK_WHOLE_SIZE};
    VkDescriptorBufferInfo b_ibo{dev_->get_buffer(unified_ibo_).buf, 0, VK_WHOLE_SIZE};
    VkDescriptorBufferInfo b_mat{dev_->get_buffer(material_buf_).buf, 0, VK_WHOLE_SIZE};

    VkDescriptorImageInfo im_dep{dev_->nearest_sampler(),      dev_->get_texture(rt_depth_).view,          VK_IMAGE_LAYOUT_DEPTH_STENCIL_READ_ONLY_OPTIMAL};
    VkDescriptorImageInfo im_alb{dev_->nearest_sampler(),      dev_->get_texture(rt_albedo_metal_).view,   VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL};
    VkDescriptorImageInfo im_nrm{dev_->nearest_sampler(),      dev_->get_texture(rt_normal_rough_).view,   VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL};
    VkDescriptorImageInfo im_emi{dev_->nearest_sampler(),      dev_->get_texture(rt_emissive_ao_).view,    VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL};
    VkDescriptorImageInfo im_oid{dev_->nearest_sampler(),      dev_->get_texture(rt_object_id_).view,      VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL};
    VkDescriptorImageInfo im_mot{dev_->nearest_sampler(),      dev_->get_texture(rt_motion_vec_).view,     VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL};
    VkDescriptorImageInfo im_sh_raw_w{VK_NULL_HANDLE,          dev_->get_texture(rt_rq_shadow_raw_).view,  VK_IMAGE_LAYOUT_GENERAL};
    VkDescriptorImageInfo im_sh_raw_r{dev_->nearest_sampler(), dev_->get_texture(rt_rq_shadow_raw_).view,  VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL};
    VkDescriptorImageInfo im_sh_flt_w{VK_NULL_HANDLE,          dev_->get_texture(rt_rq_shadow_filt_).view, VK_IMAGE_LAYOUT_GENERAL};
    VkDescriptorImageInfo im_sh_flt_r{dev_->nearest_sampler(), dev_->get_texture(rt_rq_shadow_filt_).view, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL};
    VkDescriptorImageInfo im_gi_raw_w{VK_NULL_HANDLE,          dev_->get_texture(rt_gi_raw_).view,         VK_IMAGE_LAYOUT_GENERAL};
    VkDescriptorImageInfo im_gi_raw_r{dev_->nearest_sampler(), dev_->get_texture(rt_gi_raw_).view,         VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL};
    VkDescriptorImageInfo im_gi_png_w{VK_NULL_HANDLE,          dev_->get_texture(rt_gi_atrous_ping_).view, VK_IMAGE_LAYOUT_GENERAL};
    VkDescriptorImageInfo im_gi_png_r{dev_->nearest_sampler(), dev_->get_texture(rt_gi_atrous_ping_).view, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL};
    VkDescriptorImageInfo im_gi_pon_w{VK_NULL_HANDLE,          dev_->get_texture(rt_gi_atrous_pong_).view, VK_IMAGE_LAYOUT_GENERAL};
    VkDescriptorImageInfo im_gi_pon_r{dev_->nearest_sampler(), dev_->get_texture(rt_gi_atrous_pong_).view, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL};
    VkDescriptorImageInfo im_fr_sc_w{VK_NULL_HANDLE,           dev_->get_texture(rt_froxel_scatter_).view, VK_IMAGE_LAYOUT_GENERAL};
    VkDescriptorImageInfo im_fr_sc_r{dev_->nearest_sampler(),  dev_->get_texture(rt_froxel_scatter_).view, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL};
    VkDescriptorImageInfo im_fr_ac_w{VK_NULL_HANDLE,           dev_->get_texture(rt_froxel_accum_).view,   VK_IMAGE_LAYOUT_GENERAL};
    VkDescriptorImageInfo im_fr_ac_r{dev_->clamp_linear_sampler(), dev_->get_texture(rt_froxel_accum_).view, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL};
    VkDescriptorImageInfo im_hdr_w{VK_NULL_HANDLE,             dev_->get_texture(rt_hdr_color_).view,      VK_IMAGE_LAYOUT_GENERAL};
    VkDescriptorImageInfo im_hdr_r{dev_->clamp_linear_sampler(), dev_->get_texture(rt_hdr_color_).view,    VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL};
    VkDescriptorImageInfo im_smk_w{VK_NULL_HANDLE,             dev_->get_texture(rt_shadow_mask_).view,    VK_IMAGE_LAYOUT_GENERAL};
    VkDescriptorImageInfo im_col_w{VK_NULL_HANDLE,             dev_->get_texture(rt_color_out_).view,      VK_IMAGE_LAYOUT_GENERAL};

    for (uint32_t s = 0; s < ring_n; ++s) {
        const auto& fb = frame_bufs_[s];
        VkDescriptorBufferInfo b_ubo{dev_->get_buffer(fb.ubo).buf, 0, sizeof(T1FrameUbo)};
        VkDescriptorBufferInfo b_tubo{dev_->get_buffer(fb.tier_ubo).buf, 0, sizeof(T2TierFrameUbo)};
        VkDescriptorBufferInfo b_lgt{dev_->get_buffer(fb.lights).buf, 0, VK_WHOLE_SIZE};
        VkDescriptorBufferInfo b_diag{dev_->get_buffer(fb.diag_stats).buf, 0, VK_WHOLE_SIZE};
        VkDescriptorBufferInfo b_clust{dev_->get_buffer(fb.cluster_grid).buf, 0, VK_WHOLE_SIZE};
        VkDescriptorBufferInfo b_inst{dev_->get_buffer(fb.instances).buf, 0, VK_WHOLE_SIZE};
        VkDescriptorBufferInfo b_meta{dev_->get_buffer(fb.t3_rt_meta).buf, 0, VK_WHOLE_SIZE};

        // Froxel inject
        {
            VkWriteDescriptorSet w[5]{};
            w[0] = {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, ds_t3_frox_inj_[s], 0, 0, 1, VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, nullptr, &b_ubo, nullptr};
            w[1] = {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, ds_t3_frox_inj_[s], 1, 0, 1, VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, nullptr, &b_tubo, nullptr};
            w[2] = {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, &as_w,   ds_t3_frox_inj_[s], 2, 0, 1, VK_DESCRIPTOR_TYPE_ACCELERATION_STRUCTURE_KHR, nullptr, nullptr, nullptr};
            w[3] = {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, ds_t3_frox_inj_[s], 3, 0, 1, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, nullptr, &b_lgt, nullptr};
            w[4] = {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, ds_t3_frox_inj_[s], 4, 0, 1, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, &im_fr_sc_w, nullptr, nullptr};
            vkUpdateDescriptorSets(vkdev, 5, w, 0, nullptr);
        }
        // Froxel integrate
        {
            VkWriteDescriptorSet w[3]{};
            w[0] = {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, ds_t3_frox_int_[s], 0, 0, 1, VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, nullptr, &b_tubo, nullptr};
            w[1] = {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, ds_t3_frox_int_[s], 1, 0, 1, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, &im_fr_sc_r, nullptr, nullptr};
            w[2] = {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, ds_t3_frox_int_[s], 2, 0, 1, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, &im_fr_ac_w, nullptr, nullptr};
            vkUpdateDescriptorSets(vkdev, 3, w, 0, nullptr);
        }
        // Translucent / Water
        {
            VkWriteDescriptorSet w[12]{};
            w[0]  = {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, ds_t3_trans_[s], 0,  0, 1, VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, nullptr, &b_ubo, nullptr};
            w[1]  = {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, ds_t3_trans_[s], 1,  0, 1, VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, nullptr, &b_tubo, nullptr};
            w[2]  = {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, ds_t3_trans_[s], 2,  0, 1, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, nullptr, &b_inst, nullptr};
            w[3]  = {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, ds_t3_trans_[s], 3,  0, 1, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, nullptr, &b_mat, nullptr};
            w[4]  = {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, ds_t3_trans_[s], 4,  0, 1, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, nullptr, &b_vbo, nullptr};
            w[5]  = {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, ds_t3_trans_[s], 5,  0, 1, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, nullptr, &b_ibo, nullptr};
            w[6]  = {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, ds_t3_trans_[s], 6,  0, 1, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, nullptr, &b_meta, nullptr};
            w[7]  = {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, ds_t3_trans_[s], 7,  0, 1, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, nullptr, &b_lgt, nullptr};
            w[8]  = {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, &as_w,   ds_t3_trans_[s], 8,  0, 1, VK_DESCRIPTOR_TYPE_ACCELERATION_STRUCTURE_KHR, nullptr, nullptr, nullptr};
            w[9]  = {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, ds_t3_trans_[s], 9,  0, init_mat_desc_count, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, mat_imgs.data(), nullptr, nullptr};
            w[10] = {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, ds_t3_trans_[s], 10, 0, 1, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, &im_dep, nullptr, nullptr};
            w[11] = {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, ds_t3_trans_[s], 11, 0, 1, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, &im_fr_ac_r, nullptr, nullptr};
            vkUpdateDescriptorSets(vkdev, 12, w, 0, nullptr);
        }

        for (int p = 0; p < 2; ++p) {
            const int prev_p = 1 - p;
            VkDescriptorImageInfo im_hnd_cur_w{VK_NULL_HANDLE,          dev_->get_texture(rt_half_norm_depth_[p]).view,      VK_IMAGE_LAYOUT_GENERAL};
            VkDescriptorImageInfo im_hnd_cur_r{dev_->nearest_sampler(), dev_->get_texture(rt_half_norm_depth_[p]).view,      VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL};
            VkDescriptorImageInfo im_hnd_prv_r{dev_->nearest_sampler(), dev_->get_texture(rt_half_norm_depth_[prev_p]).view, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL};
            VkDescriptorImageInfo im_gih_cur_w{VK_NULL_HANDLE,          dev_->get_texture(rt_gi_hist_[p]).view,              VK_IMAGE_LAYOUT_GENERAL};
            VkDescriptorImageInfo im_gih_cur_r{dev_->nearest_sampler(), dev_->get_texture(rt_gi_hist_[p]).view,              VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL};
            VkDescriptorImageInfo im_gih_prv_r{dev_->nearest_sampler(), dev_->get_texture(rt_gi_hist_[prev_p]).view,         VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL};
            VkDescriptorImageInfo im_mom_cur_w{VK_NULL_HANDLE,          dev_->get_texture(rt_gi_moments_[p]).view,           VK_IMAGE_LAYOUT_GENERAL};
            VkDescriptorImageInfo im_mom_prv_r{dev_->nearest_sampler(), dev_->get_texture(rt_gi_moments_[prev_p]).view,      VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL};
            VkDescriptorImageInfo im_taa_cur_w{VK_NULL_HANDLE,          dev_->get_texture(rt_taa_hist_[p]).view,             VK_IMAGE_LAYOUT_GENERAL};
            VkDescriptorImageInfo im_taa_prv_r{dev_->clamp_linear_sampler(), dev_->get_texture(rt_taa_hist_[prev_p]).view,   VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL};

            // RQ shadow (with candidate-triangle alpha-mask testing bindings 8..12)
            {
                VkWriteDescriptorSet w[13]{};
                w[0]  = {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, ds_t3_rq_shadow_[p][s], 0,  0, 1, VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, nullptr, &b_ubo, nullptr};
                w[1]  = {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, ds_t3_rq_shadow_[p][s], 1,  0, 1, VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, nullptr, &b_tubo, nullptr};
                w[2]  = {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, &as_w,   ds_t3_rq_shadow_[p][s], 2,  0, 1, VK_DESCRIPTOR_TYPE_ACCELERATION_STRUCTURE_KHR, nullptr, nullptr, nullptr};
                w[3]  = {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, ds_t3_rq_shadow_[p][s], 3,  0, 1, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, &im_dep, nullptr, nullptr};
                w[4]  = {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, ds_t3_rq_shadow_[p][s], 4,  0, 1, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, &im_nrm, nullptr, nullptr};
                w[5]  = {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, ds_t3_rq_shadow_[p][s], 5,  0, 1, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, &im_oid, nullptr, nullptr};
                w[6]  = {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, ds_t3_rq_shadow_[p][s], 6,  0, 1, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, &im_sh_raw_w, nullptr, nullptr};
                w[7]  = {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, ds_t3_rq_shadow_[p][s], 7,  0, 1, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, &im_hnd_cur_w, nullptr, nullptr};
                w[8]  = {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, ds_t3_rq_shadow_[p][s], 8,  0, 1, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, nullptr, &b_vbo, nullptr};
                w[9]  = {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, ds_t3_rq_shadow_[p][s], 9,  0, 1, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, nullptr, &b_ibo, nullptr};
                w[10] = {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, ds_t3_rq_shadow_[p][s], 10, 0, 1, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, nullptr, &b_meta, nullptr};
                w[11] = {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, ds_t3_rq_shadow_[p][s], 11, 0, 1, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, nullptr, &b_mat, nullptr};
                w[12] = {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, ds_t3_rq_shadow_[p][s], 12, 0, init_mat_desc_count, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, mat_imgs.data(), nullptr, nullptr};
                vkUpdateDescriptorSets(vkdev, 13, w, 0, nullptr);
            }
            // Shadow filter
            {
                VkWriteDescriptorSet w[4]{};
                w[0] = {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, ds_t3_sh_filt_[p][s], 0, 0, 1, VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, nullptr, &b_tubo, nullptr};
                w[1] = {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, ds_t3_sh_filt_[p][s], 1, 0, 1, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, &im_sh_raw_r, nullptr, nullptr};
                w[2] = {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, ds_t3_sh_filt_[p][s], 2, 0, 1, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, &im_hnd_cur_r, nullptr, nullptr};
                w[3] = {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, ds_t3_sh_filt_[p][s], 3, 0, 1, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, &im_sh_flt_w, nullptr, nullptr};
                vkUpdateDescriptorSets(vkdev, 4, w, 0, nullptr);
            }
            // GI trace
            {
                VkWriteDescriptorSet w[11]{};
                w[0]  = {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, ds_t3_gi_trace_[p][s], 0,  0, 1, VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, nullptr, &b_ubo, nullptr};
                w[1]  = {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, ds_t3_gi_trace_[p][s], 1,  0, 1, VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, nullptr, &b_tubo, nullptr};
                w[2]  = {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, &as_w,   ds_t3_gi_trace_[p][s], 2,  0, 1, VK_DESCRIPTOR_TYPE_ACCELERATION_STRUCTURE_KHR, nullptr, nullptr, nullptr};
                w[3]  = {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, ds_t3_gi_trace_[p][s], 3,  0, 1, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, nullptr, &b_vbo, nullptr};
                w[4]  = {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, ds_t3_gi_trace_[p][s], 4,  0, 1, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, nullptr, &b_ibo, nullptr};
                w[5]  = {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, ds_t3_gi_trace_[p][s], 5,  0, 1, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, nullptr, &b_meta, nullptr};
                w[6]  = {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, ds_t3_gi_trace_[p][s], 6,  0, 1, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, nullptr, &b_mat, nullptr};
                w[7]  = {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, ds_t3_gi_trace_[p][s], 7,  0, 1, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, nullptr, &b_lgt, nullptr};
                w[8]  = {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, ds_t3_gi_trace_[p][s], 8,  0, init_mat_desc_count, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, mat_imgs.data(), nullptr, nullptr};
                w[9]  = {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, ds_t3_gi_trace_[p][s], 9,  0, 1, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, &im_hnd_cur_r, nullptr, nullptr};
                w[10] = {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, ds_t3_gi_trace_[p][s], 10, 0, 1, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, &im_gi_raw_w, nullptr, nullptr};
                vkUpdateDescriptorSets(vkdev, 11, w, 0, nullptr);
            }
            // GI temporal
            {
                VkWriteDescriptorSet w[10]{};
                w[0] = {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, ds_t3_gi_temp_[p][s], 0, 0, 1, VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, nullptr, &b_ubo, nullptr};
                w[1] = {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, ds_t3_gi_temp_[p][s], 1, 0, 1, VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, nullptr, &b_tubo, nullptr};
                w[2] = {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, ds_t3_gi_temp_[p][s], 2, 0, 1, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, &im_gi_raw_r, nullptr, nullptr};
                w[3] = {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, ds_t3_gi_temp_[p][s], 3, 0, 1, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, &im_gih_prv_r, nullptr, nullptr};
                w[4] = {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, ds_t3_gi_temp_[p][s], 4, 0, 1, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, &im_hnd_cur_r, nullptr, nullptr};
                w[5] = {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, ds_t3_gi_temp_[p][s], 5, 0, 1, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, &im_hnd_prv_r, nullptr, nullptr};
                w[6] = {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, ds_t3_gi_temp_[p][s], 6, 0, 1, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, &im_mot, nullptr, nullptr};
                w[7] = {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, ds_t3_gi_temp_[p][s], 7, 0, 1, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, &im_mom_prv_r, nullptr, nullptr};
                w[8] = {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, ds_t3_gi_temp_[p][s], 8, 0, 1, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, &im_gih_cur_w, nullptr, nullptr};
                w[9] = {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, ds_t3_gi_temp_[p][s], 9, 0, 1, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, &im_mom_cur_w, nullptr, nullptr};
                vkUpdateDescriptorSets(vkdev, 10, w, 0, nullptr);
            }
            // GI A-Trous s1 (hist[p] -> ping), s2 (ping -> pong), s4 (pong -> ping)
            auto bind_atrous = [&](VkDescriptorSet ds, const VkDescriptorImageInfo* in_im, const VkDescriptorImageInfo* out_im) {
                VkWriteDescriptorSet w[4]{};
                w[0] = {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, ds, 0, 0, 1, VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, nullptr, &b_tubo, nullptr};
                w[1] = {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, ds, 1, 0, 1, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, in_im, nullptr, nullptr};
                w[2] = {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, ds, 2, 0, 1, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, &im_hnd_cur_r, nullptr, nullptr};
                w[3] = {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, ds, 3, 0, 1, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, out_im, nullptr, nullptr};
                vkUpdateDescriptorSets(vkdev, 4, w, 0, nullptr);
            };
            bind_atrous(ds_t3_gi_atrous_s1_[p][s], &im_gih_cur_r, &im_gi_png_w);
            bind_atrous(ds_t3_gi_atrous_s2_[p][s], &im_gi_png_r,  &im_gi_pon_w);
            bind_atrous(ds_t3_gi_atrous_s4_[p][s], &im_gi_pon_r,  &im_gi_png_w);

            // Shade HDR (reads denoised GI from rt_gi_atrous_ping_ + C10 clustered lights + local shadow atlas)
            {
                VkDescriptorBufferInfo b_lstbl{dev_->get_buffer(fb.local_shadow_table).buf, 0, VK_WHOLE_SIZE};
                VkDescriptorImageInfo  im_ls_atlas{dev_->shadow_sampler(), dev_->get_texture(rt_local_shadow_atlas_).view, VK_IMAGE_LAYOUT_DEPTH_STENCIL_READ_ONLY_OPTIMAL};
                VkWriteDescriptorSet w[18]{};
                w[0]  = {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, ds_t3_shade_hdr_[p][s], 0,  0, 1, VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, nullptr, &b_ubo, nullptr};
                w[1]  = {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, ds_t3_shade_hdr_[p][s], 1,  0, 1, VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, nullptr, &b_tubo, nullptr};
                w[2]  = {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, ds_t3_shade_hdr_[p][s], 2,  0, 1, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, nullptr, &b_lgt, nullptr};
                w[3]  = {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, ds_t3_shade_hdr_[p][s], 3,  0, 1, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, nullptr, &b_diag, nullptr};
                w[4]  = {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, ds_t3_shade_hdr_[p][s], 4,  0, 1, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, &im_alb, nullptr, nullptr};
                w[5]  = {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, ds_t3_shade_hdr_[p][s], 5,  0, 1, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, &im_nrm, nullptr, nullptr};
                w[6]  = {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, ds_t3_shade_hdr_[p][s], 6,  0, 1, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, &im_emi, nullptr, nullptr};
                w[7]  = {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, ds_t3_shade_hdr_[p][s], 7,  0, 1, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, &im_oid, nullptr, nullptr};
                w[8]  = {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, ds_t3_shade_hdr_[p][s], 8,  0, 1, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, &im_dep, nullptr, nullptr};
                w[9]  = {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, ds_t3_shade_hdr_[p][s], 9,  0, 1, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, &im_sh_flt_r, nullptr, nullptr};
                w[10] = {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, ds_t3_shade_hdr_[p][s], 10, 0, 1, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, &im_gi_png_r, nullptr, nullptr};
                w[11] = {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, ds_t3_shade_hdr_[p][s], 11, 0, 1, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, &im_hnd_cur_r, nullptr, nullptr};
                w[12] = {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, ds_t3_shade_hdr_[p][s], 12, 0, 1, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, &im_fr_ac_r, nullptr, nullptr};
                w[13] = {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, ds_t3_shade_hdr_[p][s], 13, 0, 1, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, &im_hdr_w, nullptr, nullptr};
                w[14] = {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, ds_t3_shade_hdr_[p][s], 14, 0, 1, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, &im_smk_w, nullptr, nullptr};
                w[15] = {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, ds_t3_shade_hdr_[p][s], 15, 0, 1, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, nullptr, &b_clust, nullptr};
                w[16] = {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, ds_t3_shade_hdr_[p][s], 16, 0, 1, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, nullptr, &b_lstbl, nullptr};
                w[17] = {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, ds_t3_shade_hdr_[p][s], 17, 0, 1, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, &im_ls_atlas, nullptr, nullptr};
                vkUpdateDescriptorSets(vkdev, 18, w, 0, nullptr);
            }
            // TAA / Temporal Upscale
            {
                VkWriteDescriptorSet w[9]{};
                w[0] = {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, ds_t3_taa_[p][s], 0, 0, 1, VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, nullptr, &b_ubo, nullptr};
                w[1] = {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, ds_t3_taa_[p][s], 1, 0, 1, VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, nullptr, &b_tubo, nullptr};
                w[2] = {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, ds_t3_taa_[p][s], 2, 0, 1, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, nullptr, &b_diag, nullptr};
                w[3] = {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, ds_t3_taa_[p][s], 3, 0, 1, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, &im_hdr_r, nullptr, nullptr};
                w[4] = {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, ds_t3_taa_[p][s], 4, 0, 1, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, &im_taa_prv_r, nullptr, nullptr};
                w[5] = {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, ds_t3_taa_[p][s], 5, 0, 1, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, &im_mot, nullptr, nullptr};
                w[6] = {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, ds_t3_taa_[p][s], 6, 0, 1, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, &im_dep, nullptr, nullptr};
                w[7] = {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, ds_t3_taa_[p][s], 7, 0, 1, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, &im_taa_cur_w, nullptr, nullptr};
                w[8] = {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, ds_t3_taa_[p][s], 8, 0, 1, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, &im_col_w, nullptr, nullptr};
                vkUpdateDescriptorSets(vkdev, 9, w, 0, nullptr);
            }
        }
    }

    // 6. T3 Pipeline Layouts & Pipelines
    auto make_pl = [&](VkDescriptorSetLayout dsl, VkShaderStageFlags pc_stage, uint32_t pc_size, VkPipelineLayout& out) -> bool {
        VkPushConstantRange pcr{pc_stage, 0, pc_size};
        VkPipelineLayoutCreateInfo plci{};
        plci.sType                  = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO;
        plci.setLayoutCount         = 1;
        plci.pSetLayouts            = &dsl;
        plci.pushConstantRangeCount = (pc_size > 0u) ? 1u : 0u;
        plci.pPushConstantRanges    = (pc_size > 0u) ? &pcr : nullptr;
        return vkCreatePipelineLayout(vkdev, &plci, nullptr, &out) == VK_SUCCESS;
    };

    if (!make_pl(dsl_t3_rq_shadow_, 0,                           0u,             pl_t3_rq_shadow_) ||
        !make_pl(dsl_t3_sh_filt_,   0,                           0u,             pl_t3_sh_filt_)   ||
        !make_pl(dsl_t3_gi_trace_,  0,                           0u,             pl_t3_gi_trace_)  ||
        !make_pl(dsl_t3_gi_temp_,   0,                           0u,             pl_t3_gi_temp_)   ||
        !make_pl(dsl_t3_gi_atrous_, VK_SHADER_STAGE_COMPUTE_BIT, sizeof(int),    pl_t3_gi_atrous_) ||
        !make_pl(dsl_t3_frox_inj_,  0,                           0u,             pl_t3_frox_inj_)  ||
        !make_pl(dsl_t3_frox_int_,  0,                           0u,             pl_t3_frox_int_)  ||
        !make_pl(dsl_t3_shade_hdr_, 0,                           0u,             pl_t3_shade_hdr_) ||
        !make_pl(dsl_t3_trans_,     0,                           0u,             pl_t3_trans_)     ||
        !make_pl(dsl_t3_taa_,       0,                           0u,             pl_t3_taa_)) {
        out_error = "T3 pipeline layout creation failed";
        return false;
    }

    auto spv = [&](const char* name) { return cfg_.shader_spv_dir + "/" + name + ".spv"; };
    auto make_compute = [&](const char* name, VkPipelineLayout pl, VkPipeline& out_pipe) -> bool {
        VkShaderModule sm = dev_->load_spv_file(spv(name));
        VkComputePipelineCreateInfo ci{};
        ci.sType        = VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO;
        ci.stage.sType  = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
        ci.stage.stage  = VK_SHADER_STAGE_COMPUTE_BIT;
        ci.stage.module = sm;
        ci.stage.pName  = "main";
        ci.layout       = pl;
        VkResult r = vkCreateComputePipelines(vkdev, dev_->pipe_cache(), 1, &ci, nullptr, &out_pipe);
        vkDestroyShaderModule(vkdev, sm, nullptr);
        return r == VK_SUCCESS;
    };

    if (!make_compute("t3_rq_shadow.comp",        pl_t3_rq_shadow_, pipe_t3_rq_shadow_) ||
        !make_compute("t3_shadow_filter.comp",    pl_t3_sh_filt_,   pipe_t3_sh_filt_)   ||
        !make_compute("t3_gi_trace.comp",         pl_t3_gi_trace_,  pipe_t3_gi_trace_)  ||
        !make_compute("t3_gi_temporal.comp",      pl_t3_gi_temp_,   pipe_t3_gi_temp_)   ||
        !make_compute("t3_gi_atrous.comp",        pl_t3_gi_atrous_, pipe_t3_gi_atrous_) ||
        !make_compute("t3_froxel_inject.comp",    pl_t3_frox_inj_,  pipe_t3_frox_inj_)  ||
        !make_compute("t3_froxel_integrate.comp", pl_t3_frox_int_,  pipe_t3_frox_int_)  ||
        !make_compute("t3_shade_hdr.comp",        pl_t3_shade_hdr_, pipe_t3_shade_hdr_) ||
        !make_compute("t3_taa_upscale.comp",      pl_t3_taa_,       pipe_t3_taa_)) {
        out_error = "T3 compute pipeline creation failed";
        return false;
    }

    // Translucent / Water Graphics Pipeline (reads unified 64B ReifyVertex!)
    {
        VkShaderModule vs = dev_->load_spv_file(spv("t3_translucent.vert"));
        VkShaderModule fs = dev_->load_spv_file(spv("t3_translucent.frag"));
        VkPipelineShaderStageCreateInfo stages[2]{};
        stages[0] = {VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO, nullptr, 0, VK_SHADER_STAGE_VERTEX_BIT,   vs, "main", nullptr};
        stages[1] = {VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO, nullptr, 0, VK_SHADER_STAGE_FRAGMENT_BIT, fs, "main", nullptr};

        VkVertexInputBindingDescription vbind{0, sizeof(ReifyVertex), VK_VERTEX_INPUT_RATE_VERTEX};
        VkVertexInputAttributeDescription vattrs[7] = {
            {0, 0, VK_FORMAT_R32G32B32A32_SFLOAT, offsetof(ReifyVertex, pos)},
            {1, 0, VK_FORMAT_R32G32B32A32_SFLOAT, offsetof(ReifyVertex, norm)},
            {2, 0, VK_FORMAT_R32G32B32A32_SFLOAT, offsetof(ReifyVertex, tangent)},
            {3, 0, VK_FORMAT_R32_UINT,            offsetof(ReifyVertex, material_index)},
            {4, 0, VK_FORMAT_R32_SFLOAT,          offsetof(ReifyVertex, rough_scale)},
            {5, 0, VK_FORMAT_R32_SFLOAT,          offsetof(ReifyVertex, metal_scale)},
            {6, 0, VK_FORMAT_R32_SFLOAT,          offsetof(ReifyVertex, ao)},
        };
        VkPipelineVertexInputStateCreateInfo vi{};
        vi.sType                           = VK_STRUCTURE_TYPE_PIPELINE_VERTEX_INPUT_STATE_CREATE_INFO;
        vi.vertexBindingDescriptionCount   = 1;
        vi.pVertexBindingDescriptions      = &vbind;
        vi.vertexAttributeDescriptionCount = 7;
        vi.pVertexAttributeDescriptions    = vattrs;

        VkPipelineInputAssemblyStateCreateInfo ia{};
        ia.sType    = VK_STRUCTURE_TYPE_PIPELINE_INPUT_ASSEMBLY_STATE_CREATE_INFO;
        ia.topology = VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST;

        VkViewport vp{0.0f, 0.0f, static_cast<float>(W), static_cast<float>(H), 0.0f, 1.0f};
        VkRect2D   sc{{0, 0}, {W, H}};
        VkPipelineViewportStateCreateInfo vps{VK_STRUCTURE_TYPE_PIPELINE_VIEWPORT_STATE_CREATE_INFO, nullptr, 0, 1, &vp, 1, &sc};

        VkPipelineRasterizationStateCreateInfo rs{};
        rs.sType       = VK_STRUCTURE_TYPE_PIPELINE_RASTERIZATION_STATE_CREATE_INFO;
        rs.polygonMode = VK_POLYGON_MODE_FILL;
        rs.cullMode    = VK_CULL_MODE_NONE;
        rs.frontFace   = VK_FRONT_FACE_COUNTER_CLOCKWISE;
        rs.lineWidth   = 1.0f;

        VkPipelineMultisampleStateCreateInfo ms{};
        ms.sType                = VK_STRUCTURE_TYPE_PIPELINE_MULTISAMPLE_STATE_CREATE_INFO;
        ms.rasterizationSamples = VK_SAMPLE_COUNT_1_BIT;

        VkPipelineDepthStencilStateCreateInfo ds{};
        ds.sType            = VK_STRUCTURE_TYPE_PIPELINE_DEPTH_STENCIL_STATE_CREATE_INFO;
        ds.depthTestEnable  = VK_TRUE;
        ds.depthWriteEnable = VK_FALSE; // Read-only opaque depth!
        ds.depthCompareOp   = VK_COMPARE_OP_GREATER_OR_EQUAL;

        VkPipelineColorBlendAttachmentState cba{};
        cba.blendEnable         = VK_TRUE;
        cba.srcColorBlendFactor = VK_BLEND_FACTOR_SRC_ALPHA;
        cba.dstColorBlendFactor = VK_BLEND_FACTOR_ONE_MINUS_SRC_ALPHA;
        cba.colorBlendOp        = VK_BLEND_OP_ADD;
        cba.srcAlphaBlendFactor = VK_BLEND_FACTOR_ONE;
        cba.dstAlphaBlendFactor = VK_BLEND_FACTOR_ONE_MINUS_SRC_ALPHA;
        cba.alphaBlendOp        = VK_BLEND_OP_ADD;
        cba.colorWriteMask      = VK_COLOR_COMPONENT_R_BIT | VK_COLOR_COMPONENT_G_BIT |
                                  VK_COLOR_COMPONENT_B_BIT | VK_COLOR_COMPONENT_A_BIT;
        VkPipelineColorBlendStateCreateInfo cb{};
        cb.sType           = VK_STRUCTURE_TYPE_PIPELINE_COLOR_BLEND_STATE_CREATE_INFO;
        cb.attachmentCount = 1;
        cb.pAttachments    = &cba;

        VkGraphicsPipelineCreateInfo gpci{};
        gpci.sType               = VK_STRUCTURE_TYPE_GRAPHICS_PIPELINE_CREATE_INFO;
        gpci.stageCount          = 2;
        gpci.pStages             = stages;
        gpci.pVertexInputState   = &vi;
        gpci.pInputAssemblyState = &ia;
        gpci.pViewportState      = &vps;
        gpci.pRasterizationState = &rs;
        gpci.pMultisampleState   = &ms;
        gpci.pDepthStencilState  = &ds;
        gpci.pColorBlendState    = &cb;
        gpci.layout              = pl_t3_trans_;
        gpci.renderPass          = rp_translucent_;
        gpci.subpass             = 0;

        VkResult r = vkCreateGraphicsPipelines(vkdev, dev_->pipe_cache(), 1, &gpci, nullptr, &pipe_t3_trans_);
        vkDestroyShaderModule(vkdev, vs, nullptr);
        vkDestroyShaderModule(vkdev, fs, nullptr);
        if (r != VK_SUCCESS) {
            out_error = "T3 Translucent graphics pipeline failed";
            return false;
        }
    }

    return true;
}

void T1Renderer::shutdown_t3_resources() {
    if (!dev_ || !dev_->device()) return;
    VkDevice vkdev = dev_->device();

    auto dp  = [&](VkPipeline& p) { if (p) { vkDestroyPipeline(vkdev, p, nullptr); p = VK_NULL_HANDLE; } };
    auto dpl = [&](VkPipelineLayout& l) { if (l) { vkDestroyPipelineLayout(vkdev, l, nullptr); l = VK_NULL_HANDLE; } };
    auto dd  = [&](VkDescriptorSetLayout& d) { if (d) { vkDestroyDescriptorSetLayout(vkdev, d, nullptr); d = VK_NULL_HANDLE; } };

    dp(pipe_t3_taa_);
    dp(pipe_t3_trans_);
    dp(pipe_t3_shade_hdr_);
    dp(pipe_t3_frox_int_);
    dp(pipe_t3_frox_inj_);
    dp(pipe_t3_gi_atrous_);
    dp(pipe_t3_gi_temp_);
    dp(pipe_t3_gi_trace_);
    dp(pipe_t3_sh_filt_);
    dp(pipe_t3_rq_shadow_);

    dpl(pl_t3_taa_);
    dpl(pl_t3_trans_);
    dpl(pl_t3_shade_hdr_);
    dpl(pl_t3_frox_int_);
    dpl(pl_t3_frox_inj_);
    dpl(pl_t3_gi_atrous_);
    dpl(pl_t3_gi_temp_);
    dpl(pl_t3_gi_trace_);
    dpl(pl_t3_sh_filt_);
    dpl(pl_t3_rq_shadow_);

    dd(dsl_t3_taa_);
    dd(dsl_t3_trans_);
    dd(dsl_t3_shade_hdr_);
    dd(dsl_t3_frox_int_);
    dd(dsl_t3_frox_inj_);
    dd(dsl_t3_gi_atrous_);
    dd(dsl_t3_gi_temp_);
    dd(dsl_t3_gi_trace_);
    dd(dsl_t3_sh_filt_);
    dd(dsl_t3_rq_shadow_);

    if (t3_desc_pool_)   { vkDestroyDescriptorPool(vkdev, t3_desc_pool_, nullptr); t3_desc_pool_   = VK_NULL_HANDLE; }
    if (fb_translucent_) { vkDestroyFramebuffer(vkdev, fb_translucent_, nullptr);  fb_translucent_ = VK_NULL_HANDLE; }
    if (rp_translucent_) { vkDestroyRenderPass(vkdev, rp_translucent_, nullptr);   rp_translucent_ = VK_NULL_HANDLE; }

    dev_->destroy_accel_struct(tlas_);
    for (auto& b : blases_) {
        dev_->destroy_accel_struct(b.as);
    }
    blases_.clear();

    auto db = [&](BufferHandle& h) { if (h) { dev_->destroy_buffer(h); h = {}; } };
    auto dt = [&](TextureHandle& h) { if (h) { dev_->destroy_texture(h); h = {}; } };

    db(as_scratch_buf_);
    as_scratch_size_ = 0u;
    for (auto& fb : frame_bufs_) {
        db(fb.t3_rt_meta);
        db(fb.t3_tlas_instances);
        db(fb.indirect_trans);
    }

    dt(rt_hdr_color_);
    for (int i = 0; i < 2; ++i) {
        dt(rt_half_norm_depth_[i]);
        dt(rt_gi_hist_[i]);
        dt(rt_gi_moments_[i]);
        dt(rt_taa_hist_[i]);
    }
    dt(rt_rq_shadow_raw_);
    dt(rt_rq_shadow_filt_);
    dt(rt_gi_raw_);
    dt(rt_gi_atrous_ping_);
    dt(rt_gi_atrous_pong_);
    dt(rt_froxel_scatter_);
    dt(rt_froxel_accum_);

    prev_tlas_icnt_       = 0u;
    prev_tlas_insts_hash_ = 0u;
    prev_skin_poses_hash_ = 0u;
    tlas_valid_content_   = false;

    for (int p = 0; p < 2; ++p) {
        ds_t3_rq_shadow_[p].clear();
        ds_t3_sh_filt_[p].clear();
        ds_t3_gi_trace_[p].clear();
        ds_t3_gi_temp_[p].clear();
        ds_t3_gi_atrous_s1_[p].clear();
        ds_t3_gi_atrous_s2_[p].clear();
        ds_t3_gi_atrous_s4_[p].clear();
        ds_t3_shade_hdr_[p].clear();
        ds_t3_taa_[p].clear();
    }
    ds_t3_frox_inj_.clear();
    ds_t3_frox_int_.clear();
    ds_t3_trans_.clear();
}

void T1Renderer::cmd_update_t3_blas_tlas(
    VkCommandBuffer cmd, uint32_t ring_s,
    const std::vector<uint32_t>& active_skin_blas,
    const std::vector<VkAccelerationStructureInstanceKHR>& tlas_insts,
    uint64_t skin_poses_hash) {

    const uint32_t icnt = std::min<uint32_t>(static_cast<uint32_t>(tlas_insts.size()), cfg_.max_instances);
    const uint64_t tlas_insts_hash = (icnt > 0u)
        ? ae::core::xxh3_64(tlas_insts.data(),
                            static_cast<size_t>(icnt) * sizeof(VkAccelerationStructureInstanceKHR),
                            static_cast<uint64_t>(icnt) ^ 0x544C4153494E5354ULL)
        : 0ULL;

    // Skip redundant parallel GPU BVH refits when neither skinned bone poses nor TLAS instances changed:
    // eliminates NVIDIA parallel MODE_UPDATE_KHR 1-ULP BVH drift on static repeats and saves AS build time.
    const bool skin_changed = (!tlas_valid_content_) || (skin_poses_hash != prev_skin_poses_hash_);
    const bool tlas_changed = (!tlas_valid_content_) || (icnt != prev_tlas_icnt_) ||
                              (tlas_insts_hash != prev_tlas_insts_hash_) || skin_changed;
    if (!tlas_changed) {
        return;
    }

    // Ensure any prior-frame rayQueryEXT reads of persistent BLAS/TLAS finish before rebuilding/refitting!
    T1VulkanDevice::cmd_memory_barrier(cmd,
        VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT |
        VK_PIPELINE_STAGE_ACCELERATION_STRUCTURE_BUILD_BIT_KHR,
        VK_PIPELINE_STAGE_ACCELERATION_STRUCTURE_BUILD_BIT_KHR,
        VK_ACCESS_ACCELERATION_STRUCTURE_READ_BIT_KHR | VK_ACCESS_ACCELERATION_STRUCTURE_WRITE_BIT_KHR,
        VK_ACCESS_ACCELERATION_STRUCTURE_WRITE_BIT_KHR | VK_ACCESS_ACCELERATION_STRUCTURE_READ_BIT_KHR);

    const uint64_t align = dev_->min_as_scratch_align();
    const uint64_t scratch_base = dev_->get_buffer(as_scratch_buf_).device_address;
    const uint64_t vbo_base     = dev_->get_buffer(unified_vbo_).device_address;
    const uint64_t ibo_base     = dev_->get_buffer(unified_ibo_).device_address;

    // 1. Batched GPU refit (MODE_UPDATE_KHR) of all active 32-bone GPU-skinned actor BLASes!
    // Keeps initial BVH topology immutable so ray-triangle tie-breaking is 100% 0-bit deterministic across runs!
    if (skin_changed && !active_skin_blas.empty()) {
        std::vector<VkAccelerationStructureGeometryKHR>        geoms;
        std::vector<VkAccelerationStructureBuildGeometryInfoKHR> bgis;
        std::vector<VkAccelerationStructureBuildRangeInfoKHR>  bris;
        std::vector<const VkAccelerationStructureBuildRangeInfoKHR*> p_bris;

        geoms.reserve(active_skin_blas.size());
        bgis.reserve(active_skin_blas.size());
        bris.reserve(active_skin_blas.size());
        p_bris.reserve(active_skin_blas.size());

        uint64_t scratch_cursor = 0u;
        auto flush_batch = [&]() {
            if (bgis.empty()) return;
            p_bris.resize(bris.size());
            for (size_t k = 0; k < bris.size(); ++k) {
                bgis[k].pGeometries = &geoms[k];
                p_bris[k] = &bris[k];
            }
            dev_->pfn_cmd_build_as()(cmd, static_cast<uint32_t>(bgis.size()), bgis.data(), p_bris.data());
            geoms.clear(); bgis.clear(); bris.clear(); p_bris.clear();
            scratch_cursor = 0u;
        };

        for (uint32_t bi : active_skin_blas) {
            if (bi >= blases_.size()) continue;
            auto& b = blases_[bi];
            const bool do_update = b.as.built && b.dynamic_skin;
            const uint64_t need  = std::max<uint64_t>(do_update ? b.update_scratch : b.build_scratch, 256uLL);
            const uint64_t off   = align_up_u64(scratch_cursor, align);
            if (off + need > as_scratch_size_) {
                flush_batch();
                T1VulkanDevice::cmd_memory_barrier(cmd,
                    VK_PIPELINE_STAGE_ACCELERATION_STRUCTURE_BUILD_BIT_KHR,
                    VK_PIPELINE_STAGE_ACCELERATION_STRUCTURE_BUILD_BIT_KHR,
                    VK_ACCESS_ACCELERATION_STRUCTURE_WRITE_BIT_KHR,
                    VK_ACCESS_ACCELERATION_STRUCTURE_WRITE_BIT_KHR | VK_ACCESS_ACCELERATION_STRUCTURE_READ_BIT_KHR);
            }
            const uint64_t cur_off = align_up_u64(scratch_cursor, align);
            scratch_cursor = cur_off + need;

            VkAccelerationStructureGeometryTrianglesDataKHR tris{};
            tris.sType                    = VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_GEOMETRY_TRIANGLES_DATA_KHR;
            tris.vertexFormat             = VK_FORMAT_R32G32B32_SFLOAT;
            tris.vertexData.deviceAddress = vbo_base + static_cast<uint64_t>(b.vertex_offset) * sizeof(ReifyVertex);
            tris.vertexStride             = sizeof(ReifyVertex);
            tris.maxVertex                = b.vertex_count - 1u;
            tris.indexType                = VK_INDEX_TYPE_UINT32;
            tris.indexData.deviceAddress  = ibo_base + static_cast<uint64_t>(b.index_offset) * sizeof(uint32_t);

            VkAccelerationStructureGeometryKHR g{};
            g.sType              = VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_GEOMETRY_KHR;
            g.flags              = 0u;
            g.geometryType       = VK_GEOMETRY_TYPE_TRIANGLES_KHR;
            g.geometry.triangles = tris;
            geoms.push_back(g);

            VkAccelerationStructureBuildGeometryInfoKHR bgi{};
            bgi.sType                    = VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_BUILD_GEOMETRY_INFO_KHR;
            bgi.type                     = VK_ACCELERATION_STRUCTURE_TYPE_BOTTOM_LEVEL_KHR;
            bgi.flags                    = VK_BUILD_ACCELERATION_STRUCTURE_PREFER_FAST_BUILD_BIT_KHR |
                                           VK_BUILD_ACCELERATION_STRUCTURE_ALLOW_UPDATE_BIT_KHR;
            bgi.mode                     = do_update ? VK_BUILD_ACCELERATION_STRUCTURE_MODE_UPDATE_KHR
                                                     : VK_BUILD_ACCELERATION_STRUCTURE_MODE_BUILD_KHR;
            bgi.srcAccelerationStructure = do_update ? b.as.handle : VK_NULL_HANDLE;
            bgi.dstAccelerationStructure = b.as.handle;
            bgi.geometryCount            = 1u;
            bgi.scratchData.deviceAddress = scratch_base + cur_off;
            bgis.push_back(bgi);

            VkAccelerationStructureBuildRangeInfoKHR bri{};
            bri.primitiveCount = b.tri_count;
            bris.push_back(bri);
            b.as.built = true;
        }
        flush_batch();

        T1VulkanDevice::cmd_memory_barrier(cmd,
            VK_PIPELINE_STAGE_ACCELERATION_STRUCTURE_BUILD_BIT_KHR,
            VK_PIPELINE_STAGE_ACCELERATION_STRUCTURE_BUILD_BIT_KHR,
            VK_ACCESS_ACCELERATION_STRUCTURE_WRITE_BIT_KHR,
            VK_ACCESS_ACCELERATION_STRUCTURE_READ_BIT_KHR | VK_ACCESS_ACCELERATION_STRUCTURE_WRITE_BIT_KHR);
    }

    // 2. Upload TLAS instances & rebuild TLAS into persistent tlas_.handle
    const auto& fb = frame_bufs_[ring_s];
    if (icnt > 0u) {
        std::memcpy(dev_->get_buffer(fb.t3_tlas_instances).mapped, tlas_insts.data(),
                    icnt * sizeof(VkAccelerationStructureInstanceKHR));
    }

    VkAccelerationStructureGeometryInstancesDataKHR idata{};
    idata.sType              = VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_GEOMETRY_INSTANCES_DATA_KHR;
    idata.arrayOfPointers    = VK_FALSE;
    idata.data.deviceAddress = dev_->get_buffer(fb.t3_tlas_instances).device_address;

    VkAccelerationStructureGeometryKHR tgeom{};
    tgeom.sType              = VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_GEOMETRY_KHR;
    tgeom.flags              = 0u;
    tgeom.geometryType       = VK_GEOMETRY_TYPE_INSTANCES_KHR;
    tgeom.geometry.instances = idata;

    const bool tlas_can_update = tlas_.built && icnt > 0u && (icnt == prev_tlas_icnt_);
    VkAccelerationStructureBuildGeometryInfoKHR tbgi{};
    tbgi.sType                     = VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_BUILD_GEOMETRY_INFO_KHR;
    tbgi.type                      = VK_ACCELERATION_STRUCTURE_TYPE_TOP_LEVEL_KHR;
    tbgi.flags                     = VK_BUILD_ACCELERATION_STRUCTURE_PREFER_FAST_TRACE_BIT_KHR |
                                     VK_BUILD_ACCELERATION_STRUCTURE_ALLOW_UPDATE_BIT_KHR;
    tbgi.mode                      = tlas_can_update ? VK_BUILD_ACCELERATION_STRUCTURE_MODE_UPDATE_KHR
                                                     : VK_BUILD_ACCELERATION_STRUCTURE_MODE_BUILD_KHR;
    tbgi.srcAccelerationStructure  = tlas_can_update ? tlas_.handle : VK_NULL_HANDLE;
    tbgi.dstAccelerationStructure  = tlas_.handle;
    tbgi.geometryCount             = 1u;
    tbgi.pGeometries               = &tgeom;
    tbgi.scratchData.deviceAddress = align_up_u64(scratch_base, align);

    VkAccelerationStructureBuildRangeInfoKHR tbri{};
    tbri.primitiveCount = icnt;
    const VkAccelerationStructureBuildRangeInfoKHR* p_tbri = &tbri;
    dev_->pfn_cmd_build_as()(cmd, 1u, &tbgi, &p_tbri);
    if (!tlas_can_update && icnt > 0u) {
        // Normalize newly-built TLAS via a 1-time MODE_UPDATE_KHR refit so frame 0 matches all
        // subsequent refitted frames bit-for-bit on parallel GPU BVH builders!
        T1VulkanDevice::cmd_memory_barrier(cmd,
            VK_PIPELINE_STAGE_ACCELERATION_STRUCTURE_BUILD_BIT_KHR,
            VK_PIPELINE_STAGE_ACCELERATION_STRUCTURE_BUILD_BIT_KHR,
            VK_ACCESS_ACCELERATION_STRUCTURE_WRITE_BIT_KHR,
            VK_ACCESS_ACCELERATION_STRUCTURE_READ_BIT_KHR | VK_ACCESS_ACCELERATION_STRUCTURE_WRITE_BIT_KHR);
        tbgi.mode                     = VK_BUILD_ACCELERATION_STRUCTURE_MODE_UPDATE_KHR;
        tbgi.srcAccelerationStructure = tlas_.handle;
        dev_->pfn_cmd_build_as()(cmd, 1u, &tbgi, &p_tbri);
    }
    prev_tlas_icnt_       = icnt;
    prev_tlas_insts_hash_ = tlas_insts_hash;
    prev_skin_poses_hash_ = skin_poses_hash;
    tlas_valid_content_   = true;

    T1VulkanDevice::cmd_memory_barrier(cmd,
        VK_PIPELINE_STAGE_ACCELERATION_STRUCTURE_BUILD_BIT_KHR,
        VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT,
        VK_ACCESS_ACCELERATION_STRUCTURE_WRITE_BIT_KHR,
        VK_ACCESS_ACCELERATION_STRUCTURE_READ_BIT_KHR);
}

void T1Renderer::cmd_record_t3_lighting_and_upscale(
    VkCommandBuffer cmd, uint32_t ring_s, uint32_t trans_draw_count,
    bool inspect_active,
    T1FrameSyncSlot& slot,
    uint32_t ts_rq_sh, uint32_t ts_gi, uint32_t ts_froxel,
    uint32_t ts_shade, uint32_t ts_trans, uint32_t ts_taa) {

    const uint32_t p = static_cast<uint32_t>(temporal_frame_idx_ & 1u);
    const uint32_t hgx = (half_w_ + 7u) / 8u;
    const uint32_t hgy = (half_h_ + 7u) / 8u;
    const uint32_t rgx = (cfg_.width  + 7u) / 8u;
    const uint32_t rgy = (cfg_.height + 7u) / 8u;
    const uint32_t ogx = (out_w_ + 7u) / 8u;
    const uint32_t ogy = (out_h_ + 7u) / 8u;

    auto to_gen = [&](TextureHandle th) {
        T1VulkanDevice::cmd_transition_image(cmd, dev_->get_texture(th).img,
            VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_GENERAL,
            VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT |
            VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT | VK_PIPELINE_STAGE_TRANSFER_BIT,
            VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
            VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT |
            VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT | VK_ACCESS_TRANSFER_READ_BIT | VK_ACCESS_TRANSFER_WRITE_BIT,
            VK_ACCESS_SHADER_WRITE_BIT);
    };
    auto to_sro = [&](TextureHandle th, VkPipelineStageFlags dst_stage = VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT) {
        T1VulkanDevice::cmd_transition_image(cmd, dev_->get_texture(th).img,
            VK_IMAGE_LAYOUT_GENERAL, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
            VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, dst_stage,
            VK_ACCESS_SHADER_WRITE_BIT, VK_ACCESS_SHADER_READ_BIT);
    };

    // =====================================================================
    // Layer 2 (T3-a): Half-Res Hardware RQ Shadows + 5x5 Joint Bilateral Filter
    // =====================================================================
    to_gen(rt_rq_shadow_raw_);
    to_gen(rt_half_norm_depth_[p]);
    vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pipe_t3_rq_shadow_);
    vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pl_t3_rq_shadow_, 0, 1, &ds_t3_rq_shadow_[p][ring_s], 0, nullptr);
    vkCmdDispatch(cmd, hgx, hgy, 1u);

    to_sro(rt_rq_shadow_raw_);
    to_sro(rt_half_norm_depth_[p]);
    to_gen(rt_rq_shadow_filt_);
    vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pipe_t3_sh_filt_);
    vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pl_t3_sh_filt_, 0, 1, &ds_t3_sh_filt_[p][ring_s], 0, nullptr);
    vkCmdDispatch(cmd, hgx, hgy, 1u);
    to_sro(rt_rq_shadow_filt_);
    vkCmdWriteTimestamp(cmd, VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT, slot.timestamp_pool, ts_rq_sh);

    // =====================================================================
    // Layer 3 (T3-b): Half-Res 1-Bounce GI + SVGF Temporal + 3-Pass A-Trous
    // =====================================================================
    if (cfg_.enable_gi) {
        to_gen(rt_gi_raw_);
        vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pipe_t3_gi_trace_);
        vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pl_t3_gi_trace_, 0, 1, &ds_t3_gi_trace_[p][ring_s], 0, nullptr);
        vkCmdDispatch(cmd, hgx, hgy, 1u);
        to_sro(rt_gi_raw_);

        to_gen(rt_gi_hist_[p]);
        to_gen(rt_gi_moments_[p]);
        vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pipe_t3_gi_temp_);
        vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pl_t3_gi_temp_, 0, 1, &ds_t3_gi_temp_[p][ring_s], 0, nullptr);
        vkCmdDispatch(cmd, hgx, hgy, 1u);
        to_sro(rt_gi_hist_[p]);
        to_sro(rt_gi_moments_[p]);

        // 3-pass A-Trous wavelet denoise (step = 1, 2, 4) -> final denoised GI lands in rt_gi_atrous_ping_
        vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pipe_t3_gi_atrous_);
        const int steps[3] = {1, 2, 4};
        VkDescriptorSet atrous_ds[3] = {
            ds_t3_gi_atrous_s1_[p][ring_s],
            ds_t3_gi_atrous_s2_[p][ring_s],
            ds_t3_gi_atrous_s4_[p][ring_s]
        };
        const TextureHandle atrous_dst[3] = {rt_gi_atrous_ping_, rt_gi_atrous_pong_, rt_gi_atrous_ping_};
        for (int k = 0; k < 3; ++k) {
            to_gen(atrous_dst[k]);
            vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pl_t3_gi_atrous_, 0, 1, &atrous_ds[k], 0, nullptr);
            vkCmdPushConstants(cmd, pl_t3_gi_atrous_, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(int), &steps[k]);
            vkCmdDispatch(cmd, hgx, hgy, 1u);
            to_sro(atrous_dst[k]);
        }
    } else {
        // Cleanly clear rt_gi_atrous_ping_ to (0,0,0,1) if GI is toggled off via reverse-order ablation
        VkImage img = dev_->get_texture(rt_gi_atrous_ping_).img;
        VkClearColorValue cv{{0.0f, 0.0f, 0.0f, 1.0f}};
        VkImageSubresourceRange rng{VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1};
        T1VulkanDevice::cmd_transition_image(cmd, img, VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
            VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT, 0, VK_ACCESS_TRANSFER_WRITE_BIT);
        vkCmdClearColorImage(cmd, img, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, &cv, 1, &rng);
        T1VulkanDevice::cmd_transition_image(cmd, img, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
            VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_ACCESS_TRANSFER_WRITE_BIT, VK_ACCESS_SHADER_READ_BIT);
    }
    vkCmdWriteTimestamp(cmd, VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT, slot.timestamp_pool, ts_gi);

    // =====================================================================
    // Layer 6 (T3-e): 160x90x64 Froxel Volumetric Fog & Light Shafts
    // =====================================================================
    if (cfg_.enable_froxel_vol) {
        to_gen(rt_froxel_scatter_);
        vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pipe_t3_frox_inj_);
        vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pl_t3_frox_inj_, 0, 1, &ds_t3_frox_inj_[ring_s], 0, nullptr);
        vkCmdDispatch(cmd, (T3_FROXEL_W + 7u) / 8u, (T3_FROXEL_H + 7u) / 8u, T3_FROXEL_D);
        to_sro(rt_froxel_scatter_);

        to_gen(rt_froxel_accum_);
        vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pipe_t3_frox_int_);
        vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pl_t3_frox_int_, 0, 1, &ds_t3_frox_int_[ring_s], 0, nullptr);
        vkCmdDispatch(cmd, (T3_FROXEL_W + 7u) / 8u, (T3_FROXEL_H + 7u) / 8u, 1u);
        to_sro(rt_froxel_accum_, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT);
    } else {
        VkImage fimg = dev_->get_texture(rt_froxel_accum_).img;
        VkClearColorValue cv{{0.0f, 0.0f, 0.0f, 1.0f}};
        VkImageSubresourceRange rng{VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1};
        T1VulkanDevice::cmd_transition_image(cmd, fimg, VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
            VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT, 0, VK_ACCESS_TRANSFER_WRITE_BIT);
        vkCmdClearColorImage(cmd, fimg, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, &cv, 1, &rng);
        T1VulkanDevice::cmd_transition_image(cmd, fimg, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
            VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT,
            VK_ACCESS_TRANSFER_WRITE_BIT, VK_ACCESS_SHADER_READ_BIT);
    }
    vkCmdWriteTimestamp(cmd, VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT, slot.timestamp_pool, ts_froxel);

    // =====================================================================
    // Unified PBR Shading (t3_shade_hdr.comp using exact t1_shade_brdf())
    // =====================================================================
    to_gen(rt_hdr_color_);
    to_gen(rt_shadow_mask_);
    if (inspect_active) {
        to_gen(rt_inspect_shadow_contact_);
        vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pipe_t3_shade_hdr_inspect_);
        VkDescriptorSet sets[2] = {ds_t3_shade_hdr_[p][ring_s], ds_inspect_shade_};
        vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pl_t3_shade_hdr_inspect_, 0, 2, sets, 0, nullptr);
    } else {
        vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pipe_t3_shade_hdr_);
        vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pl_t3_shade_hdr_, 0, 1, &ds_t3_shade_hdr_[p][ring_s], 0, nullptr);
    }
    vkCmdDispatch(cmd, rgx, rgy, 1u);
    vkCmdWriteTimestamp(cmd, VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT, slot.timestamp_pool, ts_shade);

    // =====================================================================
    // Layer 5 (T3-d): Forward Translucent Glass & Reflective Water Pass
    // =====================================================================
    if (cfg_.enable_translucent && trans_draw_count > 0u) {
        T1VulkanDevice::cmd_transition_image(cmd, dev_->get_texture(rt_hdr_color_).img,
            VK_IMAGE_LAYOUT_GENERAL, VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
            VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT,
            VK_ACCESS_SHADER_WRITE_BIT, VK_ACCESS_COLOR_ATTACHMENT_READ_BIT | VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT);
        if (inspect_active) {
            // Ensure atomic overdraw writes from VisBuf fragment pass complete before translucent fragment atomics.
            T1VulkanDevice::cmd_transition_image(cmd, dev_->get_texture(rt_inspect_overdraw_).img,
                VK_IMAGE_LAYOUT_GENERAL, VK_IMAGE_LAYOUT_GENERAL,
                VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT, VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT,
                VK_ACCESS_SHADER_WRITE_BIT, VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT);
        }

        VkRenderPassBeginInfo rpbi{};
        rpbi.sType             = VK_STRUCTURE_TYPE_RENDER_PASS_BEGIN_INFO;
        rpbi.renderPass        = rp_translucent_;
        rpbi.framebuffer       = fb_translucent_;
        rpbi.renderArea.extent = {cfg_.width, cfg_.height};
        vkCmdBeginRenderPass(cmd, &rpbi, VK_SUBPASS_CONTENTS_INLINE);

        VkBuffer vbo_h = dev_->get_buffer(unified_vbo_).buf;
        VkBuffer ibo_h = dev_->get_buffer(unified_ibo_).buf;
        VkDeviceSize zoff = 0;
        if (inspect_active) {
            vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, pipe_t3_trans_inspect_);
            VkDescriptorSet sets[2] = {ds_t3_trans_[ring_s], ds_inspect_trans_};
            vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, pl_t3_trans_inspect_, 0, 2, sets, 0, nullptr);
        } else {
            vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, pipe_t3_trans_);
            vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, pl_t3_trans_, 0, 1, &ds_t3_trans_[ring_s], 0, nullptr);
        }
        vkCmdBindVertexBuffers(cmd, 0, 1, &vbo_h, &zoff);
        vkCmdBindIndexBuffer(cmd, ibo_h, 0, VK_INDEX_TYPE_UINT32);
        vkCmdDrawIndexedIndirect(cmd, dev_->get_buffer(frame_bufs_[ring_s].indirect_trans).buf, 0,
                                 trans_draw_count, sizeof(VkDrawIndexedIndirectCommand));
        vkCmdEndRenderPass(cmd);
    } else {
        to_sro(rt_hdr_color_);
    }
    vkCmdWriteTimestamp(cmd, VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT, slot.timestamp_pool, ts_trans);

    // =====================================================================
    // Layer 4 (T3-c): Motion-Vector + Halton-Jitter Temporal Upscale (1080p->1080p & 1440p->4K)
    // =====================================================================
    to_gen(rt_taa_hist_[p]);
    to_gen(rt_color_out_);
    vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pipe_t3_taa_);
    vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pl_t3_taa_, 0, 1, &ds_t3_taa_[p][ring_s], 0, nullptr);
    vkCmdDispatch(cmd, ogx, ogy, 1u);
    to_sro(rt_taa_hist_[p]);
    vkCmdWriteTimestamp(cmd, VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT, slot.timestamp_pool, ts_taa);
}

} // namespace ae::gfx
