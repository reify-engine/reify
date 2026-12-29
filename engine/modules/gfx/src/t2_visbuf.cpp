// engine/modules/gfx/src/t2_visbuf.cpp
// Track R2-B Layer 1 (QualityTier::T2):
//   - meshoptimizer meshlet builder directly over unified 64B ReifyVertex
//   - 2-Pass Hi-Z Occlusion Culling (Prev-Frame Hi-Z Pass 1 -> Build Hi-Z -> Pass 2 Disocclusion -> Final Hi-Z)
//   - VK_EXT_mesh_shader R32_UINT Visibility Buffer
//   - Unified VisBuf Resolve -> identical G-Buffer + ObjectID + exact Skinned/Rigid Motion Vectors

#include "ae/gfx/t1_renderer.hpp"
#include "ae/gfx/scene.hpp"

#include <meshoptimizer.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>

namespace ae::gfx {

namespace {

uint32_t prev_pow2(uint32_t v) {
    uint32_t p = 1u;
    while ((p << 1u) <= v) p <<= 1u;
    return p;
}

uint32_t count_mips(uint32_t w, uint32_t h) {
    uint32_t m = 1u;
    while (w > 1u || h > 1u) {
        w = std::max(1u, w >> 1u);
        h = std::max(1u, h >> 1u);
        ++m;
    }
    return m;
}

struct HiZPushConst {
    uint32_t dst_w;
    uint32_t dst_h;
    uint32_t src_w;
    uint32_t src_h;
    uint32_t is_mip0;
};

} // namespace

void T1Renderer::build_meshlets_for_mesh(const ReifyVertex* verts, uint32_t vert_count,
                                         const uint32_t* indices, uint32_t index_count,
                                         bool is_skinned,
                                         uint32_t& out_ml_offset, uint32_t& out_ml_count,
                                         float out_sphere[4]) {
    // Always compute tight local bounding sphere (used by instance frustum culling)
    Vec3 mn{1e30f, 1e30f, 1e30f}, mx{-1e30f, -1e30f, -1e30f};
    for (uint32_t i = 0; i < vert_count; ++i) {
        mn.x = std::min(mn.x, verts[i].pos[0]);
        mn.y = std::min(mn.y, verts[i].pos[1]);
        mn.z = std::min(mn.z, verts[i].pos[2]);
        mx.x = std::max(mx.x, verts[i].pos[0]);
        mx.y = std::max(mx.y, verts[i].pos[1]);
        mx.z = std::max(mx.z, verts[i].pos[2]);
    }
    Vec3 c = (mn + mx) * 0.5f;
    float r2 = 0.0f;
    for (uint32_t i = 0; i < vert_count; ++i) {
        Vec3 d{verts[i].pos[0] - c.x, verts[i].pos[1] - c.y, verts[i].pos[2] - c.z};
        r2 = std::max(r2, dot3(d, d));
    }
    out_sphere[0] = c.x;
    out_sphere[1] = c.y;
    out_sphere[2] = c.z;
    out_sphere[3] = std::sqrt(r2) * (is_skinned ? 1.55f : 1.0f) + (is_skinned ? 0.55f : 0.0f);

    out_ml_offset = 0u;
    out_ml_count  = 0u;
    if (cfg_.max_tier < QualityTier::T2 || !meshlet_buf_) return;

    const size_t max_mls = meshopt_buildMeshletsBound(index_count, T2_MAX_MESHLET_VERTS, T2_MAX_MESHLET_TRIS);
    std::vector<meshopt_Meshlet> mls(max_mls);
    std::vector<unsigned int>    ml_verts(max_mls * T2_MAX_MESHLET_VERTS);
    std::vector<unsigned char>   ml_tris(max_mls * T2_MAX_MESHLET_TRIS * 3u);

    const size_t ml_count = meshopt_buildMeshlets(
        mls.data(), ml_verts.data(), ml_tris.data(),
        indices, index_count,
        &verts[0].pos[0], vert_count, sizeof(ReifyVertex),
        T2_MAX_MESHLET_VERTS, T2_MAX_MESHLET_TRIS, 0.15f);
    mls.resize(ml_count);

    std::vector<T2MeshletGpu> gpu_mls;
    std::vector<uint32_t>     gpu_ml_verts;
    std::vector<uint32_t>     gpu_ml_tris;
    gpu_mls.reserve(ml_count);

    for (size_t i = 0; i < ml_count; ++i) {
        const auto& m = mls[i];
        meshopt_Bounds bounds = meshopt_computeMeshletBounds(
            &ml_verts[m.vertex_offset],
            &ml_tris[m.triangle_offset],
            m.triangle_count,
            &verts[0].pos[0], vert_count, sizeof(ReifyVertex));

        T2MeshletGpu gm{};
        gm.vertex_offset   = next_meshlet_vert_offset_ + static_cast<uint32_t>(gpu_ml_verts.size());
        gm.tri_word_offset = next_meshlet_tri_offset_  + static_cast<uint32_t>(gpu_ml_tris.size());
        gm.vertex_count    = m.vertex_count;
        gm.tri_count       = m.triangle_count;

        for (uint32_t v = 0; v < m.vertex_count; ++v) {
            // Store MESH-LOCAL vertex index so 100 skinned actors share meshlet topology via inst.vertex_offset!
            gpu_ml_verts.push_back(ml_verts[m.vertex_offset + v]);
        }

        const uint32_t byte_cnt = m.triangle_count * 3u;
        const uint32_t word_cnt = (byte_cnt + 3u) / 4u;
        const size_t   base_w   = gpu_ml_tris.size();
        gpu_ml_tris.resize(base_w + word_cnt, 0u);
        const unsigned char* tsrc = &ml_tris[m.triangle_offset];
        for (uint32_t b = 0; b < byte_cnt; ++b) {
            gpu_ml_tris[base_w + (b >> 2u)] |= static_cast<uint32_t>(tsrc[b]) << ((b & 3u) * 8u);
        }

        if (is_skinned) {
            // Conservative actor-envelope bounds for deforming 32-bone limbs (zero false frustum/Hi-Z/cone culling!)
            gm.bound_sphere[0]  = bounds.center[0];
            gm.bound_sphere[1]  = bounds.center[1];
            gm.bound_sphere[2]  = bounds.center[2];
            gm.bound_sphere[3]  = bounds.radius * 1.45f + 0.45f;
            gm.cone_apex[0]     = 0.0f; gm.cone_apex[1] = 0.0f; gm.cone_apex[2] = 0.0f; gm.cone_apex[3] = 0.0f;
            gm.cone_axis_cut[0] = 0.0f; gm.cone_axis_cut[1] = 1.0f; gm.cone_axis_cut[2] = 0.0f;
            gm.cone_axis_cut[3] = 1.0f; // >= 0.99 disables backface cone cull for skinned meshlets
        } else {
            gm.bound_sphere[0]  = bounds.center[0];
            gm.bound_sphere[1]  = bounds.center[1];
            gm.bound_sphere[2]  = bounds.center[2];
            gm.bound_sphere[3]  = bounds.radius;
            gm.cone_apex[0]     = bounds.cone_apex[0];
            gm.cone_apex[1]     = bounds.cone_apex[1];
            gm.cone_apex[2]     = bounds.cone_apex[2];
            gm.cone_apex[3]     = 0.0f;
            gm.cone_axis_cut[0] = bounds.cone_axis[0];
            gm.cone_axis_cut[1] = bounds.cone_axis[1];
            gm.cone_axis_cut[2] = bounds.cone_axis[2];
            gm.cone_axis_cut[3] = bounds.cone_cutoff;
        }
        gpu_mls.push_back(gm);
    }

    if (next_meshlet_offset_ + gpu_mls.size() > cfg_.max_meshlets ||
        next_meshlet_vert_offset_ + gpu_ml_verts.size() > cfg_.max_meshlet_verts ||
        next_meshlet_tri_offset_ + gpu_ml_tris.size() > cfg_.max_meshlet_tris) {
        const std::string msg =
            "T2 meshlet capacity exceeded (mls=" +
            std::to_string(next_meshlet_offset_ + static_cast<uint32_t>(gpu_mls.size())) + "/" +
            std::to_string(cfg_.max_meshlets) + ", verts=" +
            std::to_string(next_meshlet_vert_offset_ + static_cast<uint32_t>(gpu_ml_verts.size())) + "/" +
            std::to_string(cfg_.max_meshlet_verts) + ", tris=" +
            std::to_string(next_meshlet_tri_offset_ + static_cast<uint32_t>(gpu_ml_tris.size())) + "/" +
            std::to_string(cfg_.max_meshlet_tris) + ")";
        record_resource_error(msg, nullptr);
        std::fprintf(stderr, "[ae::gfx::T2] %s\n", msg.c_str());
        return;
    }

    (void)dev_->upload_buffer_async(meshlet_buf_, gpu_mls.data(),
                                    gpu_mls.size() * sizeof(T2MeshletGpu),
                                    static_cast<uint64_t>(next_meshlet_offset_) * sizeof(T2MeshletGpu));
    (void)dev_->upload_buffer_async(meshlet_vert_buf_, gpu_ml_verts.data(),
                                    gpu_ml_verts.size() * sizeof(uint32_t),
                                    static_cast<uint64_t>(next_meshlet_vert_offset_) * sizeof(uint32_t));
    (void)dev_->upload_buffer_async(meshlet_tri_buf_, gpu_ml_tris.data(),
                                    gpu_ml_tris.size() * sizeof(uint32_t),
                                    static_cast<uint64_t>(next_meshlet_tri_offset_) * sizeof(uint32_t));

    out_ml_offset = next_meshlet_offset_;
    out_ml_count  = static_cast<uint32_t>(gpu_mls.size());
    next_meshlet_offset_      += out_ml_count;
    next_meshlet_vert_offset_ += static_cast<uint32_t>(gpu_ml_verts.size());
    next_meshlet_tri_offset_  += static_cast<uint32_t>(gpu_ml_tris.size());
}

bool T1Renderer::init_t2_resources(std::string& out_error) {
    if (!dev_->mesh_shader_enabled()) {
        out_error = "QualityTier::T2 requires VK_EXT_mesh_shader enabled on T1VulkanDevice";
        return false;
    }
    VkDevice vkdev = dev_->device();
    const uint32_t W = cfg_.width;
    const uint32_t H = cfg_.height;
    const uint32_t ring_n = dev_->frames_in_flight();

    hiz_w_    = std::max(64u, prev_pow2(W));
    hiz_h_    = std::max(64u, prev_pow2(H));
    hiz_mips_ = count_mips(hiz_w_, hiz_h_);

    // 1. Meshlet static scene buffers
    meshlet_buf_ = dev_->create_buffer({
        "t2_meshlets", static_cast<uint64_t>(cfg_.max_meshlets) * sizeof(T2MeshletGpu),
        BufferUsage::Storage | BufferUsage::TransferDst, MemoryHint::DeviceLocal
    }, 0);
    meshlet_vert_buf_ = dev_->create_buffer({
        "t2_meshlet_verts", static_cast<uint64_t>(cfg_.max_meshlet_verts) * sizeof(uint32_t),
        BufferUsage::Storage | BufferUsage::TransferDst, MemoryHint::DeviceLocal
    }, 0);
    meshlet_tri_buf_ = dev_->create_buffer({
        "t2_meshlet_tris", static_cast<uint64_t>(cfg_.max_meshlet_tris) * sizeof(uint32_t),
        BufferUsage::Storage | BufferUsage::TransferDst, MemoryHint::DeviceLocal
    }, 0);

    // 2. Per-frame dynamic T2 buffers
    const uint32_t max_task_items = std::max({cfg_.max_global_meshlets / 8u, cfg_.max_instances, 16384u});
    for (uint32_t s = 0; s < ring_n; ++s) {
        auto& fb = frame_bufs_[s];
        fb.tier_ubo = dev_->create_buffer({"t2_tier_ubo", sizeof(T2TierFrameUbo),
            BufferUsage::Uniform | BufferUsage::TransferDst, MemoryHint::HostShared}, 3);
        fb.t2_instances = dev_->create_buffer({"t2_instances",
            static_cast<uint64_t>(cfg_.max_instances) * sizeof(T2InstanceGpu),
            BufferUsage::Storage, MemoryHint::DeviceLocal}, 2);
        fb.t2_task_items = dev_->create_buffer({"t2_task_items",
            static_cast<uint64_t>(max_task_items) * sizeof(T2TaskWorkItemGpu),
            BufferUsage::Storage, MemoryHint::DeviceLocal}, 2);
        fb.t2_pass2_cands = dev_->create_buffer({"t2_p2_cands",
            static_cast<uint64_t>(cfg_.max_global_meshlets) * sizeof(T2Pass2CandidateGpu),
            BufferUsage::Storage, MemoryHint::DeviceLocal}, 2);
        fb.t2_global_owners = dev_->create_buffer({"t2_global_owners",
            static_cast<uint64_t>(cfg_.max_global_meshlets) * sizeof(uint32_t) * 2u,
            BufferUsage::Storage, MemoryHint::DeviceLocal}, 2);
        fb.t2_wg_summary = dev_->create_buffer({"t2_wg_summary",
            256ull * sizeof(T2WgSummaryGpu),
            BufferUsage::Storage | BufferUsage::TransferDst, MemoryHint::DeviceLocal}, 2);
        fb.t2_indirect_p1 = dev_->create_buffer({"t2_ind_p1", 16u,
            BufferUsage::Indirect | BufferUsage::Storage | BufferUsage::TransferDst, MemoryHint::DeviceLocal}, 2);
        fb.t2_indirect_p2 = dev_->create_buffer({"t2_ind_p2", 16u,
            BufferUsage::Indirect | BufferUsage::Storage | BufferUsage::TransferDst, MemoryHint::DeviceLocal}, 2);
        fb.t2_cull_stats = dev_->create_buffer({"t2_cull_stats", sizeof(T2CullStatsGpu),
            BufferUsage::Storage | BufferUsage::TransferDst, MemoryHint::HostShared}, 3);
    }

    // 3. T2 Render Targets: R32_UINT VisBuf + RG32_SFLOAT Motion Vectors + 2x R32_SFLOAT Hi-Z pyramids
    rt_visbuf_ = dev_->create_texture({"t2_rt_visbuf", Format::R32Uint, W, H, 1, 1,
        TextureUsage::ColorTarget | TextureUsage::Sampled, MemoryHint::DeviceLocal}, 1, 1);
    rt_motion_vec_ = dev_->create_texture({"t2_rt_motion", Format::RG16Float, W, H, 1, 1,
        TextureUsage::Storage | TextureUsage::Sampled, MemoryHint::DeviceLocal}, 1, 1);
    for (int i = 0; i < 2; ++i) {
        rt_hiz_[i] = dev_->create_texture({i == 0 ? "t2_hiz_0" : "t2_hiz_1", Format::R32Float,
            hiz_w_, hiz_h_, hiz_mips_, 1,
            TextureUsage::Storage | TextureUsage::Sampled | TextureUsage::TransferDst,
            MemoryHint::DeviceLocal}, 1, 2);
    }

    // Clear and transition both Hi-Z pyramids to SHADER_READ_ONLY_OPTIMAL once on init
    {
        VkCommandBuffer cmd = dev_->begin_setup_cmd();
        VkClearColorValue zero{};
        for (int i = 0; i < 2; ++i) {
            VkImage img = dev_->get_texture(rt_hiz_[i]).img;
            T1VulkanDevice::cmd_transition_image(cmd, img,
                VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
                VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT,
                0, VK_ACCESS_TRANSFER_WRITE_BIT, VK_IMAGE_ASPECT_COLOR_BIT, 0, hiz_mips_, 0, 1);
            VkImageSubresourceRange rng{VK_IMAGE_ASPECT_COLOR_BIT, 0, hiz_mips_, 0, 1};
            vkCmdClearColorImage(cmd, img, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, &zero, 1, &rng);
            T1VulkanDevice::cmd_transition_image(cmd, img,
                VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
                VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_TASK_SHADER_BIT_EXT | VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                VK_ACCESS_TRANSFER_WRITE_BIT, VK_ACCESS_SHADER_READ_BIT, VK_IMAGE_ASPECT_COLOR_BIT, 0, hiz_mips_, 0, 1);
        }
        dev_->end_setup_cmd(cmd);
    }

    // 4. VisBuf Pass-1 (CLEAR) & Pass-2 (LOAD) Render Passes + shared Framebuffer
    auto make_vis_rp = [&](bool clear_pass, VkRenderPass& out_rp) -> bool {
        VkAttachmentDescription atts[2]{};
        atts[0].format         = VK_FORMAT_R32_UINT;
        atts[0].samples        = VK_SAMPLE_COUNT_1_BIT;
        atts[0].loadOp         = clear_pass ? VK_ATTACHMENT_LOAD_OP_CLEAR : VK_ATTACHMENT_LOAD_OP_LOAD;
        atts[0].storeOp        = VK_ATTACHMENT_STORE_OP_STORE;
        atts[0].stencilLoadOp  = VK_ATTACHMENT_LOAD_OP_DONT_CARE;
        atts[0].stencilStoreOp = VK_ATTACHMENT_STORE_OP_DONT_CARE;
        atts[0].initialLayout  = clear_pass ? VK_IMAGE_LAYOUT_UNDEFINED : VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
        atts[0].finalLayout    = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;

        atts[1].format         = VK_FORMAT_D32_SFLOAT;
        atts[1].samples        = VK_SAMPLE_COUNT_1_BIT;
        atts[1].loadOp         = clear_pass ? VK_ATTACHMENT_LOAD_OP_CLEAR : VK_ATTACHMENT_LOAD_OP_LOAD;
        atts[1].storeOp        = VK_ATTACHMENT_STORE_OP_STORE;
        atts[1].stencilLoadOp  = VK_ATTACHMENT_LOAD_OP_DONT_CARE;
        atts[1].stencilStoreOp = VK_ATTACHMENT_STORE_OP_DONT_CARE;
        atts[1].initialLayout  = clear_pass ? VK_IMAGE_LAYOUT_UNDEFINED : VK_IMAGE_LAYOUT_DEPTH_STENCIL_READ_ONLY_OPTIMAL;
        atts[1].finalLayout    = VK_IMAGE_LAYOUT_DEPTH_STENCIL_READ_ONLY_OPTIMAL;

        VkAttachmentReference cref{0, VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL};
        VkAttachmentReference dref{1, VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL};
        VkSubpassDescription sp{};
        sp.pipelineBindPoint       = VK_PIPELINE_BIND_POINT_GRAPHICS;
        sp.colorAttachmentCount    = 1;
        sp.pColorAttachments       = &cref;
        sp.pDepthStencilAttachment = &dref;

        VkSubpassDependency deps[2]{};
        deps[0].srcSubpass    = VK_SUBPASS_EXTERNAL;
        deps[0].dstSubpass    = 0;
        deps[0].srcStageMask  = VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT |
                                VK_PIPELINE_STAGE_EARLY_FRAGMENT_TESTS_BIT | VK_PIPELINE_STAGE_LATE_FRAGMENT_TESTS_BIT |
                                VK_PIPELINE_STAGE_TRANSFER_BIT;
        deps[0].dstStageMask  = VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT | VK_PIPELINE_STAGE_EARLY_FRAGMENT_TESTS_BIT;
        deps[0].srcAccessMask = VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT |
                                VK_ACCESS_DEPTH_STENCIL_ATTACHMENT_READ_BIT | VK_ACCESS_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT |
                                VK_ACCESS_TRANSFER_READ_BIT;
        deps[0].dstAccessMask = VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT | VK_ACCESS_COLOR_ATTACHMENT_READ_BIT |
                                VK_ACCESS_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT | VK_ACCESS_DEPTH_STENCIL_ATTACHMENT_READ_BIT;

        deps[1].srcSubpass    = 0;
        deps[1].dstSubpass    = VK_SUBPASS_EXTERNAL;
        deps[1].srcStageMask  = VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT | VK_PIPELINE_STAGE_LATE_FRAGMENT_TESTS_BIT;
        deps[1].dstStageMask  = VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_EARLY_FRAGMENT_TESTS_BIT | VK_PIPELINE_STAGE_TRANSFER_BIT;
        deps[1].srcAccessMask = VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT | VK_ACCESS_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT;
        deps[1].dstAccessMask = VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_DEPTH_STENCIL_ATTACHMENT_READ_BIT | VK_ACCESS_TRANSFER_READ_BIT;

        VkRenderPassCreateInfo rpci{};
        rpci.sType           = VK_STRUCTURE_TYPE_RENDER_PASS_CREATE_INFO;
        rpci.attachmentCount = 2;
        rpci.pAttachments    = atts;
        rpci.subpassCount    = 1;
        rpci.pSubpasses      = &sp;
        rpci.dependencyCount = 2;
        rpci.pDependencies   = deps;
        return vkCreateRenderPass(vkdev, &rpci, nullptr, &out_rp) == VK_SUCCESS;
    };

    if (!make_vis_rp(true, rp_visbuf_p1_) || !make_vis_rp(false, rp_visbuf_p2_)) {
        out_error = "vkCreateRenderPass(T2 VisBuf) failed";
        return false;
    }

    VkImageView vviews[2] = {dev_->get_texture(rt_visbuf_).view, dev_->get_texture(rt_depth_).view};
    VkFramebufferCreateInfo fbci{};
    fbci.sType           = VK_STRUCTURE_TYPE_FRAMEBUFFER_CREATE_INFO;
    fbci.renderPass      = rp_visbuf_p1_;
    fbci.attachmentCount = 2;
    fbci.pAttachments    = vviews;
    fbci.width           = W;
    fbci.height          = H;
    fbci.layers          = 1;
    if (vkCreateFramebuffer(vkdev, &fbci, nullptr, &fb_visbuf_) != VK_SUCCESS) {
        out_error = "vkCreateFramebuffer(T2 VisBuf) failed";
        return false;
    }

    // 5. T2 Descriptor Pool & Layouts (bindless up to 16,384 textures)
    const bool use_uab = dev_->bindless_update_after_bind_enabled();
    const uint32_t total_sets = ring_n * 8u + hiz_mips_ * 2u + 8u;
    VkDescriptorPoolSize pool_sizes[] = {
        {VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER,         ring_n * 24u},
        {VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,         ring_n * 80u},
        {VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, ring_n * (max_bindless_textures_ * 3u + 16u) + hiz_mips_ * 2u},
        {VK_DESCRIPTOR_TYPE_STORAGE_IMAGE,          ring_n * 8u + hiz_mips_ * 2u},
    };
    VkDescriptorPoolCreateInfo dpci{};
    dpci.sType         = VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO;
    dpci.flags         = use_uab ? VkDescriptorPoolCreateFlags(VK_DESCRIPTOR_POOL_CREATE_UPDATE_AFTER_BIND_BIT) : VkDescriptorPoolCreateFlags(0);
    dpci.maxSets       = total_sets;
    dpci.poolSizeCount = static_cast<uint32_t>(std::size(pool_sizes));
    dpci.pPoolSizes    = pool_sizes;
    if (vkCreateDescriptorPool(vkdev, &dpci, nullptr, &t2_desc_pool_) != VK_SUCCESS) {
        out_error = "vkCreateDescriptorPool(T2) failed";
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
            {0, VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
            {1, VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
            {2, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
            {3, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
            {4, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
            {5, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
        }, dsl_t2_cull_) ||
        !make_dsl({
            {0, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
            {1, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
            {2, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
        }, dsl_t2_p2prep_) ||
        !make_dsl({
            {0,  VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER,         1, VK_SHADER_STAGE_TASK_BIT_EXT | VK_SHADER_STAGE_MESH_BIT_EXT, nullptr},
            {1,  VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER,         1, VK_SHADER_STAGE_TASK_BIT_EXT, nullptr},
            {2,  VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,         1, VK_SHADER_STAGE_TASK_BIT_EXT | VK_SHADER_STAGE_MESH_BIT_EXT, nullptr},
            {3,  VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,         1, VK_SHADER_STAGE_TASK_BIT_EXT, nullptr},
            {4,  VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,         1, VK_SHADER_STAGE_TASK_BIT_EXT | VK_SHADER_STAGE_MESH_BIT_EXT, nullptr},
            {5,  VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,         1, VK_SHADER_STAGE_MESH_BIT_EXT, nullptr},
            {6,  VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,         1, VK_SHADER_STAGE_MESH_BIT_EXT, nullptr},
            {7,  VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,         1, VK_SHADER_STAGE_MESH_BIT_EXT, nullptr},
            {8,  VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,         1, VK_SHADER_STAGE_TASK_BIT_EXT, nullptr},
            {9,  VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,         1, VK_SHADER_STAGE_TASK_BIT_EXT, nullptr},
            {10, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 1, VK_SHADER_STAGE_TASK_BIT_EXT, nullptr},
            {11, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,         1, VK_SHADER_STAGE_FRAGMENT_BIT, nullptr},
            {12, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, max_bindless_textures_, VK_SHADER_STAGE_FRAGMENT_BIT, nullptr},
        }, dsl_t2_visbuf_, 12) ||
        !make_dsl({
            {0, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
            {1, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE,          1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
        }, dsl_t2_hiz_) ||
        !make_dsl({
            {0,  VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER,         1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
            {1,  VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER,         1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
            {2,  VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,         1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
            {3,  VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,         1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
            {4,  VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,         1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
            {5,  VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,         1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
            {6,  VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,         1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
            {7,  VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,         1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
            {8,  VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,         1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
            {9,  VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,         1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
            {10, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, max_bindless_textures_, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
            {11, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
            {12, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE,          1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
            {13, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE,          1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
            {14, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE,          1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
            {15, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE,          1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
            {16, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE,          1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
            {17, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,         1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
        }, dsl_t2_resolve_, 10) ||
        !make_dsl({
            {0,  VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
            {1,  VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
            {2,  VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
            {3,  VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
            {4,  VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
            {5,  VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
            {6,  VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
            {7,  VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
            {8,  VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
            {9,  VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
            {10, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
            {11, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
        }, dsl_t2_expand_)) {
        out_error = "T2 descriptor set layout creation failed";
        return false;
    }

    auto alloc_sets = [&](VkDescriptorSetLayout dsl, uint32_t count, std::vector<VkDescriptorSet>& out) {
        out.resize(count, VK_NULL_HANDLE);
        std::vector<VkDescriptorSetLayout> layouts(count, dsl);
        VkDescriptorSetAllocateInfo ai{};
        ai.sType              = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO;
        ai.descriptorPool     = t2_desc_pool_;
        ai.descriptorSetCount = count;
        ai.pSetLayouts        = layouts.data();
        vkAllocateDescriptorSets(vkdev, &ai, out.data());
    };

    alloc_sets(dsl_t2_cull_,    ring_n,    ds_t2_cull_);
    alloc_sets(dsl_t2_p2prep_,  ring_n,    ds_t2_p2prep_);
    alloc_sets(dsl_t2_visbuf_,  ring_n,    ds_t2_visbuf_[0]);
    alloc_sets(dsl_t2_visbuf_,  ring_n,    ds_t2_visbuf_[1]);
    alloc_sets(dsl_t2_hiz_,     hiz_mips_, ds_t2_hiz_[0]);
    alloc_sets(dsl_t2_hiz_,     hiz_mips_, ds_t2_hiz_[1]);
    alloc_sets(dsl_t2_resolve_, ring_n,    ds_t2_resolve_);
    alloc_sets(dsl_t2_expand_,  ring_n,    ds_t2_expand_);

    // Populate Hi-Z descriptor sets
    for (int hi = 0; hi < 2; ++hi) {
        const auto& htex = dev_->get_texture(rt_hiz_[hi]);
        for (uint32_t m = 0; m < hiz_mips_; ++m) {
            VkDescriptorImageInfo src_ii{};
            src_ii.sampler = dev_->nearest_sampler();
            if (m == 0u) {
                src_ii.imageView   = dev_->get_texture(rt_depth_).view;
                src_ii.imageLayout = VK_IMAGE_LAYOUT_DEPTH_STENCIL_READ_ONLY_OPTIMAL;
            } else {
                src_ii.imageView   = htex.mip_views[m - 1u];
                src_ii.imageLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
            }
            VkDescriptorImageInfo dst_ii{VK_NULL_HANDLE, htex.mip_views[m], VK_IMAGE_LAYOUT_GENERAL};
            VkWriteDescriptorSet w[2]{};
            w[0] = {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, ds_t2_hiz_[hi][m], 0, 0, 1, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, &src_ii, nullptr, nullptr};
            w[1] = {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, ds_t2_hiz_[hi][m], 1, 0, 1, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, &dst_ii, nullptr, nullptr};
            vkUpdateDescriptorSets(vkdev, 2, w, 0, nullptr);
        }
    }

    // Default material image infos
    const auto& def_white = dev_->get_texture(default_white_tex_);
    const uint32_t init_mat_desc_count = use_uab ? 1u : max_bindless_textures_;
    std::vector<VkDescriptorImageInfo> mat_imgs(init_mat_desc_count);
    for (auto& ii : mat_imgs) {
        ii.sampler     = dev_->linear_sampler();
        ii.imageView   = def_white.view;
        ii.imageLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
    }

    VkDescriptorBufferInfo b_ml{dev_->get_buffer(meshlet_buf_).buf, 0, VK_WHOLE_SIZE};
    VkDescriptorBufferInfo b_vbo{dev_->get_buffer(unified_vbo_).buf, 0, VK_WHOLE_SIZE};
    VkDescriptorBufferInfo b_pvbo{dev_->get_buffer(unified_prev_vbo_).buf, 0, VK_WHOLE_SIZE};
    VkDescriptorBufferInfo b_mlv{dev_->get_buffer(meshlet_vert_buf_).buf, 0, VK_WHOLE_SIZE};
    VkDescriptorBufferInfo b_mlt{dev_->get_buffer(meshlet_tri_buf_).buf, 0, VK_WHOLE_SIZE};
    VkDescriptorBufferInfo b_mat{dev_->get_buffer(material_buf_).buf, 0, VK_WHOLE_SIZE};
    VkDescriptorBufferInfo b_surf{dev_->get_buffer(surf_program_buf_).buf, 0, VK_WHOLE_SIZE};

    VkDescriptorImageInfo im_vis{dev_->nearest_sampler(), dev_->get_texture(rt_visbuf_).view, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL};
    VkDescriptorImageInfo im_alb{VK_NULL_HANDLE, dev_->get_texture(rt_albedo_metal_).view, VK_IMAGE_LAYOUT_GENERAL};
    VkDescriptorImageInfo im_nrm{VK_NULL_HANDLE, dev_->get_texture(rt_normal_rough_).view, VK_IMAGE_LAYOUT_GENERAL};
    VkDescriptorImageInfo im_emi{VK_NULL_HANDLE, dev_->get_texture(rt_emissive_ao_).view,  VK_IMAGE_LAYOUT_GENERAL};
    VkDescriptorImageInfo im_oid{VK_NULL_HANDLE, dev_->get_texture(rt_object_id_).view,    VK_IMAGE_LAYOUT_GENERAL};
    VkDescriptorImageInfo im_mot{VK_NULL_HANDLE, dev_->get_texture(rt_motion_vec_).view,   VK_IMAGE_LAYOUT_GENERAL};

    for (uint32_t s = 0; s < ring_n; ++s) {
        const auto& fb = frame_bufs_[s];
        VkDescriptorBufferInfo b_ubo{dev_->get_buffer(fb.ubo).buf, 0, sizeof(T1FrameUbo)};
        VkDescriptorBufferInfo b_tubo{dev_->get_buffer(fb.tier_ubo).buf, 0, sizeof(T2TierFrameUbo)};
        VkDescriptorBufferInfo b_inst{dev_->get_buffer(fb.t2_instances).buf, 0, VK_WHOLE_SIZE};
        VkDescriptorBufferInfo b_ti{dev_->get_buffer(fb.t2_task_items).buf, 0, VK_WHOLE_SIZE};
        VkDescriptorBufferInfo b_ind1{dev_->get_buffer(fb.t2_indirect_p1).buf, 0, VK_WHOLE_SIZE};
        VkDescriptorBufferInfo b_ind2{dev_->get_buffer(fb.t2_indirect_p2).buf, 0, VK_WHOLE_SIZE};
        VkDescriptorBufferInfo b_stat{dev_->get_buffer(fb.t2_cull_stats).buf, 0, VK_WHOLE_SIZE};
        VkDescriptorBufferInfo b_p2c{dev_->get_buffer(fb.t2_pass2_cands).buf, 0, VK_WHOLE_SIZE};
        VkDescriptorBufferInfo b_own{dev_->get_buffer(fb.t2_global_owners).buf, 0, VK_WHOLE_SIZE};

        // ds_t2_cull_
        VkWriteDescriptorSet wc[6]{};
        wc[0] = {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, ds_t2_cull_[s], 0, 0, 1, VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, nullptr, &b_ubo, nullptr};
        wc[1] = {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, ds_t2_cull_[s], 1, 0, 1, VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, nullptr, &b_tubo, nullptr};
        wc[2] = {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, ds_t2_cull_[s], 2, 0, 1, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, nullptr, &b_inst, nullptr};
        wc[3] = {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, ds_t2_cull_[s], 3, 0, 1, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, nullptr, &b_ti, nullptr};
        wc[4] = {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, ds_t2_cull_[s], 4, 0, 1, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, nullptr, &b_ind1, nullptr};
        wc[5] = {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, ds_t2_cull_[s], 5, 0, 1, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, nullptr, &b_stat, nullptr};
        vkUpdateDescriptorSets(vkdev, 6, wc, 0, nullptr);

        // ds_t2_p2prep_
        VkWriteDescriptorSet wp[3]{};
        wp[0] = {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, ds_t2_p2prep_[s], 0, 0, 1, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, nullptr, &b_stat, nullptr};
        wp[1] = {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, ds_t2_p2prep_[s], 1, 0, 1, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, nullptr, &b_ind2, nullptr};
        wp[2] = {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, ds_t2_p2prep_[s], 2, 0, 1, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, nullptr, &b_p2c,  nullptr};
        vkUpdateDescriptorSets(vkdev, 3, wp, 0, nullptr);

        // ds_t2_visbuf_[0..1] (with bindings 11=MaterialBuf, 12=uTextures[] for AlphaMask & DoubleSided)
        for (int hi = 0; hi < 2; ++hi) {
            VkDescriptorImageInfo im_hiz{dev_->nearest_sampler(), dev_->get_texture(rt_hiz_[hi]).view, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL};
            VkWriteDescriptorSet wv[13]{};
            wv[0]  = {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, ds_t2_visbuf_[hi][s], 0,  0, 1, VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, nullptr, &b_ubo, nullptr};
            wv[1]  = {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, ds_t2_visbuf_[hi][s], 1,  0, 1, VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, nullptr, &b_tubo, nullptr};
            wv[2]  = {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, ds_t2_visbuf_[hi][s], 2,  0, 1, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, nullptr, &b_inst, nullptr};
            wv[3]  = {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, ds_t2_visbuf_[hi][s], 3,  0, 1, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, nullptr, &b_ti, nullptr};
            wv[4]  = {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, ds_t2_visbuf_[hi][s], 4,  0, 1, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, nullptr, &b_ml, nullptr};
            wv[5]  = {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, ds_t2_visbuf_[hi][s], 5,  0, 1, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, nullptr, &b_vbo, nullptr};
            wv[6]  = {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, ds_t2_visbuf_[hi][s], 6,  0, 1, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, nullptr, &b_mlv, nullptr};
            wv[7]  = {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, ds_t2_visbuf_[hi][s], 7,  0, 1, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, nullptr, &b_mlt, nullptr};
            wv[8]  = {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, ds_t2_visbuf_[hi][s], 8,  0, 1, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, nullptr, &b_stat, nullptr};
            wv[9]  = {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, ds_t2_visbuf_[hi][s], 9,  0, 1, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, nullptr, &b_p2c, nullptr};
            wv[10] = {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, ds_t2_visbuf_[hi][s], 10, 0, 1, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, &im_hiz, nullptr, nullptr};
            wv[11] = {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, ds_t2_visbuf_[hi][s], 11, 0, 1, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, nullptr, &b_mat, nullptr};
            wv[12] = {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, ds_t2_visbuf_[hi][s], 12, 0, init_mat_desc_count, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, mat_imgs.data(), nullptr, nullptr};
            vkUpdateDescriptorSets(vkdev, 13, wv, 0, nullptr);
        }

        // ds_t2_resolve_
        VkWriteDescriptorSet wr[18]{};
        wr[0]  = {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, ds_t2_resolve_[s], 0,  0, 1, VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, nullptr, &b_ubo, nullptr};
        wr[1]  = {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, ds_t2_resolve_[s], 1,  0, 1, VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, nullptr, &b_tubo, nullptr};
        wr[2]  = {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, ds_t2_resolve_[s], 2,  0, 1, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, nullptr, &b_inst, nullptr};
        wr[3]  = {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, ds_t2_resolve_[s], 3,  0, 1, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, nullptr, &b_ml, nullptr};
        wr[4]  = {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, ds_t2_resolve_[s], 4,  0, 1, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, nullptr, &b_vbo, nullptr};
        wr[5]  = {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, ds_t2_resolve_[s], 5,  0, 1, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, nullptr, &b_pvbo, nullptr};
        wr[6]  = {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, ds_t2_resolve_[s], 6,  0, 1, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, nullptr, &b_mlv, nullptr};
        wr[7]  = {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, ds_t2_resolve_[s], 7,  0, 1, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, nullptr, &b_mlt, nullptr};
        wr[8]  = {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, ds_t2_resolve_[s], 8,  0, 1, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, nullptr, &b_own, nullptr};
        wr[9]  = {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, ds_t2_resolve_[s], 9,  0, 1, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, nullptr, &b_mat, nullptr};
        wr[10] = {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, ds_t2_resolve_[s], 10, 0, init_mat_desc_count, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, mat_imgs.data(), nullptr, nullptr};
        wr[11] = {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, ds_t2_resolve_[s], 11, 0, 1, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, &im_vis, nullptr, nullptr};
        wr[12] = {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, ds_t2_resolve_[s], 12, 0, 1, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, &im_alb, nullptr, nullptr};
        wr[13] = {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, ds_t2_resolve_[s], 13, 0, 1, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, &im_nrm, nullptr, nullptr};
        wr[14] = {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, ds_t2_resolve_[s], 14, 0, 1, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, &im_emi, nullptr, nullptr};
        wr[15] = {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, ds_t2_resolve_[s], 15, 0, 1, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, &im_oid, nullptr, nullptr};
        wr[16] = {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, ds_t2_resolve_[s], 16, 0, 1, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, &im_mot, nullptr, nullptr};
        wr[17] = {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, ds_t2_resolve_[s], 17, 0, 1, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, nullptr, &b_surf, nullptr};
        vkUpdateDescriptorSets(vkdev, 18, wr, 0, nullptr);

        // ds_t2_expand_ (C10 GPU-Driven deterministic T2 expansion replacing CPU t2_owners / t2_insts loop!)
        VkDescriptorBufferInfo b_cubo{dev_->get_buffer(fb.cull_ubo).buf, 0, sizeof(AeGpuCullUbo)};
        VkDescriptorBufferInfo b_sxf{dev_->get_buffer(scene_xforms_).buf, 0, VK_WHOLE_SIZE};
        VkDescriptorBufferInfo b_spxf{dev_->get_buffer(scene_prev_xforms_).buf, 0, VK_WHOLE_SIZE};
        VkDescriptorBufferInfo b_smet{dev_->get_buffer(scene_metas_).buf, 0, VK_WHOLE_SIZE};
        VkDescriptorBufferInfo b_mtab{dev_->get_buffer(gpu_mesh_table_).buf, 0, VK_WHOLE_SIZE};
        VkDescriptorBufferInfo b_wgs{dev_->get_buffer(fb.t2_wg_summary).buf, 0, VK_WHOLE_SIZE};
        VkWriteDescriptorSet we[12]{};
        we[0]  = {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, ds_t2_expand_[s], 0,  0, 1, VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, nullptr, &b_tubo, nullptr};
        we[1]  = {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, ds_t2_expand_[s], 1,  0, 1, VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, nullptr, &b_cubo, nullptr};
        we[2]  = {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, ds_t2_expand_[s], 2,  0, 1, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, nullptr, &b_sxf,  nullptr};
        we[3]  = {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, ds_t2_expand_[s], 3,  0, 1, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, nullptr, &b_spxf, nullptr};
        we[4]  = {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, ds_t2_expand_[s], 4,  0, 1, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, nullptr, &b_smet, nullptr};
        we[5]  = {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, ds_t2_expand_[s], 5,  0, 1, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, nullptr, &b_mtab, nullptr};
        we[6]  = {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, ds_t2_expand_[s], 6,  0, 1, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, nullptr, &b_wgs,  nullptr};
        we[7]  = {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, ds_t2_expand_[s], 7,  0, 1, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, nullptr, &b_inst, nullptr};
        we[8]  = {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, ds_t2_expand_[s], 8,  0, 1, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, nullptr, &b_ti,   nullptr};
        we[9]  = {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, ds_t2_expand_[s], 9,  0, 1, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, nullptr, &b_own,  nullptr};
        we[10] = {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, ds_t2_expand_[s], 10, 0, 1, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, nullptr, &b_ind1, nullptr};
        we[11] = {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, ds_t2_expand_[s], 11, 0, 1, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, nullptr, &b_stat, nullptr};
        vkUpdateDescriptorSets(vkdev, 12, we, 0, nullptr);
    }

    // 6. T2 Pipeline Layouts & Pipelines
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

    if (!make_pl(dsl_t2_cull_,    0,                            0u,                   pl_t2_cull_)   ||
        !make_pl(dsl_t2_p2prep_,  0,                            0u,                   pl_t2_p2prep_) ||
        !make_pl(dsl_t2_visbuf_,  VK_SHADER_STAGE_TASK_BIT_EXT, sizeof(uint32_t),     pl_t2_visbuf_) ||
        !make_pl(dsl_t2_hiz_,     VK_SHADER_STAGE_COMPUTE_BIT,  sizeof(HiZPushConst), pl_t2_hiz_)    ||
        !make_pl(dsl_t2_resolve_, 0,                            0u,                   pl_t2_resolve_)||
        !make_pl(dsl_t2_expand_,  0,                            0u,                   pl_t2_expand_)) {
        out_error = "T2 pipeline layout creation failed";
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

    if (!make_compute("t2_cull_instances.comp",     pl_t2_cull_,    pipe_t2_cull_)   ||
        !make_compute("t2_cull_pass2_prepare.comp", pl_t2_p2prep_,  pipe_t2_p2prep_) ||
        !make_compute("hiz_build.comp",             pl_t2_hiz_,     pipe_t2_hiz_)    ||
        !make_compute("t2_visbuf_resolve.comp",     pl_t2_resolve_, pipe_t2_resolve_) ||
        !make_compute("t2_gpu_expand_count.comp",   pl_t2_expand_,  pipe_t2_expand_count_)  ||
        !make_compute("t2_gpu_expand_prefix.comp",  pl_t2_expand_,  pipe_t2_expand_prefix_) ||
        !make_compute("t2_gpu_expand_write.comp",   pl_t2_expand_,  pipe_t2_expand_write_)) {
        out_error = "T2 compute pipeline creation failed";
        return false;
    }

    // Mesh-Shader VisBuf Graphics Pipelines (Pass 1 & Pass 2)
    {
        VkShaderModule ts = dev_->load_spv_file(spv("t2_visbuf.task"));
        VkShaderModule ms = dev_->load_spv_file(spv("t2_visbuf.mesh"));
        VkShaderModule fs = dev_->load_spv_file(spv("t2_visbuf.frag"));

        VkPipelineShaderStageCreateInfo stages[3]{};
        stages[0] = {VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO, nullptr, 0, VK_SHADER_STAGE_TASK_BIT_EXT,     ts, "main", nullptr};
        stages[1] = {VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO, nullptr, 0, VK_SHADER_STAGE_MESH_BIT_EXT,     ms, "main", nullptr};
        stages[2] = {VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO, nullptr, 0, VK_SHADER_STAGE_FRAGMENT_BIT,     fs, "main", nullptr};

        VkViewport vp{0.0f, 0.0f, static_cast<float>(W), static_cast<float>(H), 0.0f, 1.0f};
        VkRect2D   sc{{0, 0}, {W, H}};
        VkPipelineViewportStateCreateInfo vps{VK_STRUCTURE_TYPE_PIPELINE_VIEWPORT_STATE_CREATE_INFO, nullptr, 0, 1, &vp, 1, &sc};

        VkPipelineRasterizationStateCreateInfo rs{};
        rs.sType       = VK_STRUCTURE_TYPE_PIPELINE_RASTERIZATION_STATE_CREATE_INFO;
        rs.polygonMode = VK_POLYGON_MODE_FILL;
        rs.cullMode    = VK_CULL_MODE_NONE; // Matches T1 double-sided glTF safety!
        rs.frontFace   = VK_FRONT_FACE_COUNTER_CLOCKWISE;
        rs.lineWidth   = 1.0f;

        VkPipelineMultisampleStateCreateInfo msi{};
        msi.sType                = VK_STRUCTURE_TYPE_PIPELINE_MULTISAMPLE_STATE_CREATE_INFO;
        msi.rasterizationSamples = VK_SAMPLE_COUNT_1_BIT;

        VkPipelineDepthStencilStateCreateInfo ds{};
        ds.sType            = VK_STRUCTURE_TYPE_PIPELINE_DEPTH_STENCIL_STATE_CREATE_INFO;
        ds.depthTestEnable  = VK_TRUE;
        ds.depthWriteEnable = VK_TRUE;
        ds.depthCompareOp   = VK_COMPARE_OP_GREATER; // Strict Reversed-Z for 0-bit determinism!

        VkPipelineColorBlendAttachmentState cba{};
        cba.colorWriteMask = VK_COLOR_COMPONENT_R_BIT;
        VkPipelineColorBlendStateCreateInfo cb{};
        cb.sType           = VK_STRUCTURE_TYPE_PIPELINE_COLOR_BLEND_STATE_CREATE_INFO;
        cb.attachmentCount = 1;
        cb.pAttachments    = &cba;

        VkGraphicsPipelineCreateInfo gpci{};
        gpci.sType               = VK_STRUCTURE_TYPE_GRAPHICS_PIPELINE_CREATE_INFO;
        gpci.stageCount          = 3;
        gpci.pStages             = stages;
        gpci.pViewportState      = &vps;
        gpci.pRasterizationState = &rs;
        gpci.pMultisampleState   = &msi;
        gpci.pDepthStencilState  = &ds;
        gpci.pColorBlendState    = &cb;
        gpci.layout              = pl_t2_visbuf_;
        gpci.renderPass          = rp_visbuf_p1_;
        gpci.subpass             = 0;

        VkResult r1 = vkCreateGraphicsPipelines(vkdev, dev_->pipe_cache(), 1, &gpci, nullptr, &pipe_t2_visbuf_p1_);
        gpci.renderPass = rp_visbuf_p2_;
        VkResult r2 = vkCreateGraphicsPipelines(vkdev, dev_->pipe_cache(), 1, &gpci, nullptr, &pipe_t2_visbuf_p2_);
        vkDestroyShaderModule(vkdev, ts, nullptr);
        vkDestroyShaderModule(vkdev, ms, nullptr);
        vkDestroyShaderModule(vkdev, fs, nullptr);
        if (r1 != VK_SUCCESS || r2 != VK_SUCCESS) {
            out_error = "T2 Mesh-Shader VisBuf graphics pipeline creation failed";
            return false;
        }
    }

    return true;
}

void T1Renderer::shutdown_t2_resources() {
    if (!dev_ || !dev_->device()) return;
    VkDevice vkdev = dev_->device();
    auto dp  = [&](VkPipeline& p) { if (p) { vkDestroyPipeline(vkdev, p, nullptr); p = VK_NULL_HANDLE; } };
    auto dpl = [&](VkPipelineLayout& l) { if (l) { vkDestroyPipelineLayout(vkdev, l, nullptr); l = VK_NULL_HANDLE; } };
    auto dd  = [&](VkDescriptorSetLayout& d) { if (d) { vkDestroyDescriptorSetLayout(vkdev, d, nullptr); d = VK_NULL_HANDLE; } };

    dp(pipe_t2_expand_write_);
    dp(pipe_t2_expand_prefix_);
    dp(pipe_t2_expand_count_);
    dp(pipe_t2_resolve_);
    dp(pipe_t2_hiz_);
    dp(pipe_t2_visbuf_p2_);
    dp(pipe_t2_visbuf_p1_);
    dp(pipe_t2_p2prep_);
    dp(pipe_t2_cull_);

    dpl(pl_t2_expand_);
    dpl(pl_t2_resolve_);
    dpl(pl_t2_hiz_);
    dpl(pl_t2_visbuf_);
    dpl(pl_t2_p2prep_);
    dpl(pl_t2_cull_);

    dd(dsl_t2_expand_);
    dd(dsl_t2_resolve_);
    dd(dsl_t2_hiz_);
    dd(dsl_t2_visbuf_);
    dd(dsl_t2_p2prep_);
    dd(dsl_t2_cull_);

    if (t2_desc_pool_) { vkDestroyDescriptorPool(vkdev, t2_desc_pool_, nullptr); t2_desc_pool_ = VK_NULL_HANDLE; }
    if (fb_visbuf_)    { vkDestroyFramebuffer(vkdev, fb_visbuf_, nullptr);       fb_visbuf_    = VK_NULL_HANDLE; }
    if (rp_visbuf_p2_) { vkDestroyRenderPass(vkdev, rp_visbuf_p2_, nullptr);     rp_visbuf_p2_ = VK_NULL_HANDLE; }
    if (rp_visbuf_p1_) { vkDestroyRenderPass(vkdev, rp_visbuf_p1_, nullptr);     rp_visbuf_p1_ = VK_NULL_HANDLE; }

    for (auto& fb : frame_bufs_) {
        if (fb.tier_ubo)         { dev_->destroy_buffer(fb.tier_ubo);         fb.tier_ubo = {}; }
        if (fb.t2_instances)     { dev_->destroy_buffer(fb.t2_instances);     fb.t2_instances = {}; }
        if (fb.t2_task_items)    { dev_->destroy_buffer(fb.t2_task_items);    fb.t2_task_items = {}; }
        if (fb.t2_pass2_cands)   { dev_->destroy_buffer(fb.t2_pass2_cands);   fb.t2_pass2_cands = {}; }
        if (fb.t2_global_owners) { dev_->destroy_buffer(fb.t2_global_owners); fb.t2_global_owners = {}; }
        if (fb.t2_wg_summary)    { dev_->destroy_buffer(fb.t2_wg_summary);    fb.t2_wg_summary = {}; }
        if (fb.t2_indirect_p1)   { dev_->destroy_buffer(fb.t2_indirect_p1);   fb.t2_indirect_p1 = {}; }
        if (fb.t2_indirect_p2)   { dev_->destroy_buffer(fb.t2_indirect_p2);   fb.t2_indirect_p2 = {}; }
        if (fb.t2_cull_stats)    { dev_->destroy_buffer(fb.t2_cull_stats);    fb.t2_cull_stats = {}; }
    }
    if (meshlet_buf_)      { dev_->destroy_buffer(meshlet_buf_);      meshlet_buf_ = {}; }
    if (meshlet_vert_buf_) { dev_->destroy_buffer(meshlet_vert_buf_); meshlet_vert_buf_ = {}; }
    if (meshlet_tri_buf_)  { dev_->destroy_buffer(meshlet_tri_buf_);  meshlet_tri_buf_ = {}; }
    if (rt_visbuf_)        { dev_->destroy_texture(rt_visbuf_);       rt_visbuf_ = {}; }
    if (rt_motion_vec_)    { dev_->destroy_texture(rt_motion_vec_);   rt_motion_vec_ = {}; }
    for (int i = 0; i < 2; ++i) {
        if (rt_hiz_[i]) { dev_->destroy_texture(rt_hiz_[i]); rt_hiz_[i] = {}; }
    }

    ds_t2_expand_.clear();
    ds_t2_cull_.clear();
    ds_t2_p2prep_.clear();
    ds_t2_visbuf_[0].clear();
    ds_t2_visbuf_[1].clear();
    ds_t2_hiz_[0].clear();
    ds_t2_hiz_[1].clear();
    ds_t2_resolve_.clear();
}

void T1Renderer::cmd_build_hiz_pyramid(VkCommandBuffer cmd, uint32_t hiz_idx) {
    VkImage hiz_img = dev_->get_texture(rt_hiz_[hiz_idx]).img;
    vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pipe_t2_hiz_);

    uint32_t sw = cfg_.width;
    uint32_t sh = cfg_.height;
    uint32_t dw = hiz_w_;
    uint32_t dh = hiz_h_;

    for (uint32_t m = 0; m < hiz_mips_; ++m) {
        T1VulkanDevice::cmd_transition_image(cmd, hiz_img,
            VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_GENERAL,
            VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_TASK_SHADER_BIT_EXT,
            VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
            VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT, VK_ACCESS_SHADER_WRITE_BIT,
            VK_IMAGE_ASPECT_COLOR_BIT, m, 1, 0, 1);

        vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pl_t2_hiz_,
                                0, 1, &ds_t2_hiz_[hiz_idx][m], 0, nullptr);
        HiZPushConst pc{dw, dh, sw, sh, (m == 0u) ? 1u : 0u};
        vkCmdPushConstants(cmd, pl_t2_hiz_, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(pc), &pc);
        vkCmdDispatch(cmd, (dw + 15u) / 16u, (dh + 15u) / 16u, 1u);

        T1VulkanDevice::cmd_transition_image(cmd, hiz_img,
            VK_IMAGE_LAYOUT_GENERAL, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
            VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
            VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_TASK_SHADER_BIT_EXT,
            VK_ACCESS_SHADER_WRITE_BIT, VK_ACCESS_SHADER_READ_BIT,
            VK_IMAGE_ASPECT_COLOR_BIT, m, 1, 0, 1);

        sw = dw;
        sh = dh;
        dw = std::max(1u, dw >> 1u);
        dh = std::max(1u, dh >> 1u);
    }
}

void T1Renderer::cmd_record_t2_visbuf(VkCommandBuffer cmd, uint32_t ring_s, uint32_t inst_count,
                                      bool inspect_active,
                                      T1FrameSyncSlot& slot,
                                      uint32_t ts_vis_start, uint32_t ts_vis_end, uint32_t ts_res_end) {
    const auto& fb = frame_bufs_[ring_s];
    const uint32_t prev_hiz = static_cast<uint32_t>((temporal_frame_idx_ + 1u) & 1u);
    const uint32_t curr_hiz = static_cast<uint32_t>(temporal_frame_idx_ & 1u);

    // Zero indirect dispatch counts & cull stats on GPU
    vkCmdFillBuffer(cmd, dev_->get_buffer(fb.t2_indirect_p1).buf, 0, 16u, 0u);
    vkCmdFillBuffer(cmd, dev_->get_buffer(fb.t2_indirect_p2).buf, 0, 16u, 0u);
    const uint32_t one = 1u;
    vkCmdUpdateBuffer(cmd, dev_->get_buffer(fb.t2_indirect_p1).buf, 4u, 4u, &one);
    vkCmdUpdateBuffer(cmd, dev_->get_buffer(fb.t2_indirect_p1).buf, 8u, 4u, &one);
    vkCmdFillBuffer(cmd, dev_->get_buffer(fb.t2_cull_stats).buf, 0, sizeof(T2CullStatsGpu), 0u);
    if (inspect_active && buf_inspect_cull_flags_) {
        vkCmdFillBuffer(cmd, dev_->get_buffer(buf_inspect_cull_flags_).buf, 0,
                        static_cast<uint64_t>(cfg_.max_instances) * sizeof(uint32_t), 0u);
    }

    T1VulkanDevice::cmd_memory_barrier(cmd,
        VK_PIPELINE_STAGE_TRANSFER_BIT,
        VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_TASK_SHADER_BIT_EXT,
        VK_ACCESS_TRANSFER_WRITE_BIT,
        VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT);

    vkCmdWriteTimestamp(cmd, VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT, slot.timestamp_pool, ts_vis_start);

    // Step 1: C10 3-Pass Deterministic GPU Expansion over up to 65,536 SoA instances
    //         (replaces CPU t2_owners/t2_insts loop and single-WG cull with 0 CPU work & 0 atomic order races!)
    if (inst_count > 0u) {
        const uint32_t num_wg = (inst_count + 255u) >> 8u;
        vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pl_t2_expand_, 0, 1, &ds_t2_expand_[ring_s], 0, nullptr);
        vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pipe_t2_expand_count_);
        vkCmdDispatch(cmd, num_wg, 1u, 1u);
        T1VulkanDevice::cmd_memory_barrier(cmd,
            VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
            VK_ACCESS_SHADER_WRITE_BIT, VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT);

        vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pipe_t2_expand_prefix_);
        vkCmdDispatch(cmd, 1u, 1u, 1u);
        T1VulkanDevice::cmd_memory_barrier(cmd,
            VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
            VK_ACCESS_SHADER_WRITE_BIT, VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT);

        vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pipe_t2_expand_write_);
        vkCmdDispatch(cmd, num_wg, 1u, 1u);
    }

    T1VulkanDevice::cmd_memory_barrier(cmd,
        VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
        VK_PIPELINE_STAGE_DRAW_INDIRECT_BIT | VK_PIPELINE_STAGE_TASK_SHADER_BIT_EXT |
        VK_PIPELINE_STAGE_MESH_SHADER_BIT_EXT | VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
        VK_ACCESS_SHADER_WRITE_BIT,
        VK_ACCESS_INDIRECT_COMMAND_READ_BIT | VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT);

    // Step 2: Pass 1 VisBuf (Frustum + Cone + Prev-Frame Hi-Z Occlusion)
    {
        VkClearValue cvs[2]{};
        cvs[0].color.uint32[0] = 0u;
        cvs[1].depthStencil    = {0.0f, 0u}; // Reversed-Z far = 0.0
        VkRenderPassBeginInfo rpbi{};
        rpbi.sType             = VK_STRUCTURE_TYPE_RENDER_PASS_BEGIN_INFO;
        rpbi.renderPass        = rp_visbuf_p1_;
        rpbi.framebuffer       = fb_visbuf_;
        rpbi.renderArea.extent = {cfg_.width, cfg_.height};
        rpbi.clearValueCount   = 2;
        rpbi.pClearValues      = cvs;
        vkCmdBeginRenderPass(cmd, &rpbi, VK_SUBPASS_CONTENTS_INLINE);

        if (inst_count > 0u) {
            uint32_t pass_idx = 0u;
            if (inspect_active) {
                vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, pipe_t2_visbuf_p1_inspect_);
                VkDescriptorSet sets[2] = {ds_t2_visbuf_[prev_hiz][ring_s], ds_inspect_t2_visbuf_};
                vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, pl_t2_visbuf_inspect_,
                                        0, 2, sets, 0, nullptr);
                vkCmdPushConstants(cmd, pl_t2_visbuf_inspect_, VK_SHADER_STAGE_TASK_BIT_EXT, 0, sizeof(uint32_t), &pass_idx);
            } else {
                vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, pipe_t2_visbuf_p1_);
                vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, pl_t2_visbuf_,
                                        0, 1, &ds_t2_visbuf_[prev_hiz][ring_s], 0, nullptr);
                vkCmdPushConstants(cmd, pl_t2_visbuf_, VK_SHADER_STAGE_TASK_BIT_EXT, 0, sizeof(uint32_t), &pass_idx);
            }
            dev_->pfn_cmd_draw_mesh_tasks_indirect()(cmd, dev_->get_buffer(fb.t2_indirect_p1).buf, 0, 1u, 16u);
        }
        vkCmdEndRenderPass(cmd);
    }

    // Make Pass-1 Task Shader SSBO writes (pass2Candidates[], stats.pass2_candidate_count) visible to Pass-2 prepare & Task!
    T1VulkanDevice::cmd_memory_barrier(cmd,
        VK_PIPELINE_STAGE_TASK_SHADER_BIT_EXT,
        VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_TASK_SHADER_BIT_EXT,
        VK_ACCESS_SHADER_WRITE_BIT,
        VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT);

    // Step 3: Build Current-Frame Pass-1 Hi-Z Pyramid into curr_hiz
    cmd_build_hiz_pyramid(cmd, curr_hiz);

    // Step 4: Prepare Pass-2 Indirect Mesh-Task Dispatch from Pass-1 Occluded Candidates
    vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pipe_t2_p2prep_);
    vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pl_t2_p2prep_, 0, 1, &ds_t2_p2prep_[ring_s], 0, nullptr);
    vkCmdDispatch(cmd, 1u, 1u, 1u);

    T1VulkanDevice::cmd_memory_barrier(cmd,
        VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
        VK_PIPELINE_STAGE_DRAW_INDIRECT_BIT | VK_PIPELINE_STAGE_TASK_SHADER_BIT_EXT,
        VK_ACCESS_SHADER_WRITE_BIT,
        VK_ACCESS_INDIRECT_COMMAND_READ_BIT | VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT);

    // Step 5: Pass 2 VisBuf (Disocclusion Verification against Current-Frame Hi-Z!)
    {
        VkRenderPassBeginInfo rpbi{};
        rpbi.sType             = VK_STRUCTURE_TYPE_RENDER_PASS_BEGIN_INFO;
        rpbi.renderPass        = rp_visbuf_p2_;
        rpbi.framebuffer       = fb_visbuf_;
        rpbi.renderArea.extent = {cfg_.width, cfg_.height};
        vkCmdBeginRenderPass(cmd, &rpbi, VK_SUBPASS_CONTENTS_INLINE);

        if (inst_count > 0u) {
            uint32_t pass_idx = 1u;
            if (inspect_active) {
                vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, pipe_t2_visbuf_p2_inspect_);
                VkDescriptorSet sets[2] = {ds_t2_visbuf_[curr_hiz][ring_s], ds_inspect_t2_visbuf_};
                vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, pl_t2_visbuf_inspect_,
                                        0, 2, sets, 0, nullptr);
                vkCmdPushConstants(cmd, pl_t2_visbuf_inspect_, VK_SHADER_STAGE_TASK_BIT_EXT, 0, sizeof(uint32_t), &pass_idx);
            } else {
                vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, pipe_t2_visbuf_p2_);
                vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, pl_t2_visbuf_,
                                        0, 1, &ds_t2_visbuf_[curr_hiz][ring_s], 0, nullptr);
                vkCmdPushConstants(cmd, pl_t2_visbuf_, VK_SHADER_STAGE_TASK_BIT_EXT, 0, sizeof(uint32_t), &pass_idx);
            }
            dev_->pfn_cmd_draw_mesh_tasks_indirect()(cmd, dev_->get_buffer(fb.t2_indirect_p2).buf, 0, 1u, 16u);
        }
        vkCmdEndRenderPass(cmd);
    }

    // Make Pass-2 Task Shader stats writes visible to host readback & subsequent compute
    T1VulkanDevice::cmd_memory_barrier(cmd,
        VK_PIPELINE_STAGE_TASK_SHADER_BIT_EXT,
        VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_HOST_BIT,
        VK_ACCESS_SHADER_WRITE_BIT,
        VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_HOST_READ_BIT);

    // Step 6: Rebuild Final Complete Hi-Z Pyramid into curr_hiz for Next Frame's Pass 1!
    cmd_build_hiz_pyramid(cmd, curr_hiz);
    vkCmdWriteTimestamp(cmd, VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT, slot.timestamp_pool, ts_vis_end);

    // Step 7: VisBuf Resolve -> Exact same G-Buffer + ObjectID + Motion Vectors!
    const TextureHandle gbuf_imgs[5] = {
        rt_albedo_metal_, rt_normal_rough_, rt_emissive_ao_, rt_object_id_, rt_motion_vec_
    };
    for (TextureHandle th : gbuf_imgs) {
        T1VulkanDevice::cmd_transition_image(cmd, dev_->get_texture(th).img,
            VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_GENERAL,
            VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT | VK_PIPELINE_STAGE_TRANSFER_BIT,
            VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
            VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT | VK_ACCESS_TRANSFER_READ_BIT,
            VK_ACCESS_SHADER_WRITE_BIT);
    }

    if (inspect_active) {
        T1VulkanDevice::cmd_transition_image(cmd, dev_->get_texture(rt_inspect_packed_id_).img,
            VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_GENERAL,
            VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_TRANSFER_BIT,
            VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
            VK_ACCESS_TRANSFER_READ_BIT, VK_ACCESS_SHADER_WRITE_BIT);
        vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pipe_t2_resolve_inspect_);
        VkDescriptorSet sets[2] = {ds_t2_resolve_[ring_s], ds_inspect_resolve_};
        vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pl_t2_resolve_inspect_, 0, 2, sets, 0, nullptr);
    } else {
        vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pipe_t2_resolve_);
        vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pl_t2_resolve_, 0, 1, &ds_t2_resolve_[ring_s], 0, nullptr);
    }
    vkCmdDispatch(cmd, (cfg_.width + 7u) / 8u, (cfg_.height + 7u) / 8u, 1u);

    if (inspect_active) {
        T1VulkanDevice::cmd_transition_image(cmd, dev_->get_texture(rt_inspect_packed_id_).img,
            VK_IMAGE_LAYOUT_GENERAL, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
            VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
            VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_TRANSFER_BIT,
            VK_ACCESS_SHADER_WRITE_BIT,
            VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_TRANSFER_READ_BIT);
    }

    for (TextureHandle th : gbuf_imgs) {
        T1VulkanDevice::cmd_transition_image(cmd, dev_->get_texture(th).img,
            VK_IMAGE_LAYOUT_GENERAL, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
            VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
            VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_TRANSFER_BIT,
            VK_ACCESS_SHADER_WRITE_BIT,
            VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_TRANSFER_READ_BIT);
    }
    vkCmdWriteTimestamp(cmd, VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT, slot.timestamp_pool, ts_res_end);
}

} // namespace ae::gfx
