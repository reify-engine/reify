// engine/modules/vfx/src/vfx_renderer.cpp — Wave 4 C22 Vulkan VFX Execution + 2048x1152 Contact Sheet Exporter
// Zero libm transcendental calls (lint_det_math.sh clean).

#include "ae/vfx/vfx_renderer.hpp"
#include "ae/core/det_math.hpp"
#include "ae/core/prng.hpp"

#include <algorithm>
#include <chrono>
#include <cstring>

namespace ae::vfx {

using namespace ae::gfx;

namespace {

const uint8_t* vfx_glyph_5x7(char c) noexcept {
    static constexpr uint8_t kBlank[7] = {0, 0, 0, 0, 0, 0, 0};
    struct Entry { char ch; uint8_t rows[7]; };
    static constexpr Entry kTable[] = {
        {'0', {0x0E,0x11,0x13,0x15,0x19,0x11,0x0E}}, {'1', {0x04,0x0C,0x04,0x04,0x04,0x04,0x0E}},
        {'2', {0x0E,0x11,0x01,0x06,0x08,0x10,0x1F}}, {'3', {0x1E,0x01,0x01,0x0E,0x01,0x01,0x1E}},
        {'4', {0x02,0x06,0x0A,0x12,0x1F,0x02,0x02}}, {'5', {0x1F,0x10,0x1E,0x01,0x01,0x11,0x0E}},
        {'6', {0x06,0x08,0x10,0x1E,0x11,0x11,0x0E}}, {'7', {0x1F,0x01,0x02,0x04,0x08,0x08,0x08}},
        {'8', {0x0E,0x11,0x11,0x0E,0x11,0x11,0x0E}}, {'9', {0x0E,0x11,0x11,0x0F,0x01,0x02,0x0C}},
        {'A', {0x0E,0x11,0x11,0x1F,0x11,0x11,0x11}}, {'B', {0x1E,0x11,0x11,0x1E,0x11,0x11,0x1E}},
        {'C', {0x0E,0x11,0x10,0x10,0x10,0x11,0x0E}}, {'D', {0x1C,0x12,0x11,0x11,0x11,0x12,0x1C}},
        {'E', {0x1F,0x10,0x10,0x1E,0x10,0x10,0x1F}}, {'F', {0x1F,0x10,0x10,0x1E,0x10,0x10,0x10}},
        {'G', {0x0E,0x11,0x10,0x17,0x11,0x11,0x0F}}, {'H', {0x11,0x11,0x11,0x1F,0x11,0x11,0x11}},
        {'I', {0x0E,0x04,0x04,0x04,0x04,0x04,0x0E}}, {'J', {0x07,0x02,0x02,0x02,0x12,0x12,0x0C}},
        {'K', {0x11,0x12,0x14,0x18,0x14,0x12,0x11}}, {'L', {0x10,0x10,0x10,0x10,0x10,0x10,0x1F}},
        {'M', {0x11,0x1B,0x15,0x15,0x11,0x11,0x11}}, {'N', {0x11,0x19,0x15,0x13,0x11,0x11,0x11}},
        {'O', {0x0E,0x11,0x11,0x11,0x11,0x11,0x0E}}, {'P', {0x1E,0x11,0x11,0x1E,0x10,0x10,0x10}},
        {'Q', {0x0E,0x11,0x11,0x11,0x15,0x12,0x0D}}, {'R', {0x1E,0x11,0x11,0x1E,0x14,0x12,0x11}},
        {'S', {0x0F,0x10,0x10,0x0E,0x01,0x01,0x1E}}, {'T', {0x1F,0x04,0x04,0x04,0x04,0x04,0x04}},
        {'U', {0x11,0x11,0x11,0x11,0x11,0x11,0x0E}}, {'V', {0x11,0x11,0x11,0x11,0x11,0x0A,0x04}},
        {'W', {0x11,0x11,0x11,0x15,0x15,0x1B,0x11}}, {'X', {0x11,0x11,0x0A,0x04,0x0A,0x11,0x11}},
        {'Y', {0x11,0x11,0x0A,0x04,0x04,0x04,0x04}}, {'Z', {0x1F,0x01,0x02,0x04,0x08,0x10,0x1F}},
        {'.', {0x00,0x00,0x00,0x00,0x00,0x0C,0x0C}}, {':', {0x00,0x0C,0x0C,0x00,0x0C,0x0C,0x00}},
        {'-', {0x00,0x00,0x00,0x1F,0x00,0x00,0x00}}, {'+', {0x00,0x04,0x04,0x1F,0x04,0x04,0x00}},
        {'/', {0x01,0x02,0x02,0x04,0x08,0x08,0x10}}, {'(', {0x02,0x04,0x08,0x08,0x08,0x04,0x02}},
        {')', {0x08,0x04,0x02,0x02,0x02,0x04,0x08}}, {'[', {0x0E,0x08,0x08,0x08,0x08,0x08,0x0E}},
        {']', {0x0E,0x02,0x02,0x02,0x02,0x02,0x0E}}, {'=', {0x00,0x00,0x1F,0x00,0x1F,0x00,0x00}},
        {',', {0x00,0x00,0x00,0x00,0x04,0x04,0x08}}, {'|', {0x04,0x04,0x04,0x04,0x04,0x04,0x04}},
        {'%', {0x19,0x1A,0x02,0x04,0x08,0x0B,0x13}}, {'#', {0x0A,0x1F,0x0A,0x0A,0x1F,0x0A,0x00}},
    };
    if (c >= 'a' && c <= 'z') c = static_cast<char>(c - 'a' + 'A');
    for (const auto& e : kTable) if (e.ch == c) return e.rows;
    return kBlank;
}

void draw_rect_rgba8(std::vector<uint8_t>& img, uint32_t iw, uint32_t ih,
                     int x0, int y0, int rw, int rh, uint8_t r, uint8_t g, uint8_t b) {
    const int x1 = std::min(x0 + rw, static_cast<int>(iw));
    const int y1 = std::min(y0 + rh, static_cast<int>(ih));
    x0 = std::max(x0, 0); y0 = std::max(y0, 0);
    for (int y = y0; y < y1; ++y) {
        for (int x = x0; x < x1; ++x) {
            const size_t i = (static_cast<size_t>(y) * iw + static_cast<size_t>(x)) * 4u;
            img[i+0] = r; img[i+1] = g; img[i+2] = b; img[i+3] = 255u;
        }
    }
}

void draw_text_rgba8(std::vector<uint8_t>& img, uint32_t iw, uint32_t ih,
                     int x0, int y0, int scale, const std::string& text,
                     uint8_t r, uint8_t g, uint8_t b) {
    int cx = x0;
    for (char ch : text) {
        const uint8_t* rows = vfx_glyph_5x7(ch);
        for (int ry = 0; ry < 7; ++ry) {
            for (int rx = 0; rx < 5; ++rx) {
                if ((rows[ry] & (1u << (4 - rx))) == 0u) continue;
                for (int sy = 0; sy < scale; ++sy) {
                    for (int sx = 0; sx < scale; ++sx) {
                        const int px = cx + rx * scale + sx;
                        const int py = y0 + ry * scale + sy;
                        if (px >= 0 && px < static_cast<int>(iw) && py >= 0 && py < static_cast<int>(ih)) {
                            const size_t i = (static_cast<size_t>(py) * iw + static_cast<size_t>(px)) * 4u;
                            img[i+0] = r; img[i+1] = g; img[i+2] = b; img[i+3] = 255u;
                        }
                    }
                }
            }
        }
        cx += 6 * scale;
    }
}

void blit_bilinear_rgba8(const std::vector<uint8_t>& src, uint32_t sw, uint32_t sh,
                         std::vector<uint8_t>& dst, uint32_t dw, uint32_t dh,
                         uint32_t dx0, uint32_t dy0, uint32_t pw, uint32_t ph) {
    if (src.empty() || sw == 0u || sh == 0u || pw == 0u || ph == 0u) return;
    for (uint32_t py = 0u; py < ph; ++py) {
        const uint32_t dy = dy0 + py;
        if (dy >= dh) continue;
        const float fy = (static_cast<float>(py) + 0.5f) * static_cast<float>(sh) / static_cast<float>(ph) - 0.5f;
        const int y0 = std::clamp(static_cast<int>(ae::core::det_floor(fy)), 0, static_cast<int>(sh) - 1);
        const int y1 = std::min(y0 + 1, static_cast<int>(sh) - 1);
        const float ty = std::clamp(fy - static_cast<float>(y0), 0.0f, 1.0f);
        for (uint32_t px = 0u; px < pw; ++px) {
            const uint32_t dx = dx0 + px;
            if (dx >= dw) continue;
            const float fx = (static_cast<float>(px) + 0.5f) * static_cast<float>(sw) / static_cast<float>(pw) - 0.5f;
            const int x0 = std::clamp(static_cast<int>(ae::core::det_floor(fx)), 0, static_cast<int>(sw) - 1);
            const int x1 = std::min(x0 + 1, static_cast<int>(sw) - 1);
            const float tx = std::clamp(fx - static_cast<float>(x0), 0.0f, 1.0f);

            const size_t i00 = (static_cast<size_t>(y0) * sw + static_cast<size_t>(x0)) * 4u;
            const size_t i10 = (static_cast<size_t>(y0) * sw + static_cast<size_t>(x1)) * 4u;
            const size_t i01 = (static_cast<size_t>(y1) * sw + static_cast<size_t>(x0)) * 4u;
            const size_t i11 = (static_cast<size_t>(y1) * sw + static_cast<size_t>(x1)) * 4u;
            const size_t di  = (static_cast<size_t>(dy) * dw + static_cast<size_t>(dx)) * 4u;
            for (int c = 0; c < 3; ++c) {
                const float c0 = static_cast<float>(src[i00+c]) * (1.0f - tx) + static_cast<float>(src[i10+c]) * tx;
                const float c1 = static_cast<float>(src[i01+c]) * (1.0f - tx) + static_cast<float>(src[i11+c]) * tx;
                const float v  = c0 * (1.0f - ty) + c1 * ty;
                dst[di + c] = static_cast<uint8_t>(std::clamp(static_cast<int>(v + 0.5f), 0, 255));
            }
            dst[di + 3] = 255u;
        }
    }
}

const char* vfx_pass_name(VfxItemKind k) noexcept {
    switch (k) {
        case VfxItemKind::ParticleEmitter: return "vfx_particle";
        case VfxItemKind::RibbonTrail:     return "vfx_ribbon";
        case VfxItemKind::ProjectedDecal:  return "vfx_decal";
    }
    return "vfx";
}

} // namespace

bool VfxRenderer::render_on_t1(
    const T1Renderer& t1,
    const AeFrameCameraV3& cam,
    const T1CameraProjection& proj,
    const VfxWorld& world,
    const VfxRenderOptions& opts,
    VfxRenderStats& out_stats,
    VfxReadbackData* out_readback,
    InspectCapture* io_inspect,
    VfxInspectLog* out_inspect_log) {

    out_stats = VfxRenderStats{};
    if (!initialized_ || !dev_) return false;

    const auto h = t1.external_target_handles();
    if (!h.color_out || !h.depth || !h.normal_rough) return false;
    if (h.width != cfg_.width || h.height != cfg_.height) return false;

    VkDevice vkdev = dev_->device();
    RingSlot& s = slots_[frame_index_ & 1u];
    ++frame_index_;

    vkWaitForFences(vkdev, 1u, &s.fence, VK_TRUE, UINT64_MAX);
    vkResetFences(vkdev, 1u, &s.fence);

    const auto t_up0 = std::chrono::steady_clock::now();

    // Ensure WBOIT framebuffer matches T1 depth image view
    VkImageView depth_view  = dev_->get_texture(h.depth).view;
    VkImageView color_view  = dev_->get_texture(h.color_out).view;
    VkImageView normal_view = dev_->get_texture(h.normal_rough).view;
    const bool  has_tid     = static_cast<bool>(h.inspect_trans_id) && t1.inspect_ready();
    VkImageView tid_view    = has_tid ? dev_->get_texture(h.inspect_trans_id).view : VK_NULL_HANDLE;

    if (fb_wboit_ == VK_NULL_HANDLE || fb_wboit_depth_vw_ != depth_view) {
        if (fb_wboit_) vkDestroyFramebuffer(vkdev, fb_wboit_, nullptr);
        VkImageView views[3] = {
            dev_->get_texture(rt_wboit_accum_).view,
            dev_->get_texture(rt_wboit_reveal_).view,
            depth_view
        };
        VkFramebufferCreateInfo fbci{VK_STRUCTURE_TYPE_FRAMEBUFFER_CREATE_INFO};
        fbci.renderPass      = rp_wboit_;
        fbci.attachmentCount = 3u;
        fbci.pAttachments    = views;
        fbci.width           = cfg_.width;
        fbci.height          = cfg_.height;
        fbci.layers          = 1u;
        if (vkCreateFramebuffer(vkdev, &fbci, nullptr, &fb_wboit_) != VK_SUCCESS) return false;
        fb_wboit_depth_vw_ = depth_view;
    }

    update_slot_descriptors(s, color_view, depth_view, normal_view, tid_view);

    // Prepare UBO
    const bool inspect_active = opts.inspect_active && cfg_.enable_inspect && dev_->fragment_stores_and_atomics_enabled();
    const uint32_t base_vfx_draw_idx = (io_inspect != nullptr)
        ? static_cast<uint32_t>(io_inspect->draw_table_3d.size()) : 0u;

    VfxFrameUboGpu ubo{};
    T1Renderer::compute_camera_matrices_ext(cam, proj, ubo.view, ubo.proj, ubo.view_proj, ubo.inv_view_proj);
    // Extract camera right & up axes directly from view matrix rows 0 and 1 (column-major!)
    ubo.cam_pos_near[0]  = cam.position[0];
    ubo.cam_pos_near[1]  = cam.position[1];
    ubo.cam_pos_near[2]  = cam.position[2];
    ubo.cam_pos_near[3]  = (cam.z_near > 0.01f) ? cam.z_near : 0.01f;
    ubo.cam_right_far[0] = ubo.view[0];
    ubo.cam_right_far[1] = ubo.view[4];
    ubo.cam_right_far[2] = ubo.view[8];
    ubo.cam_right_far[3] = (cam.z_far > ubo.cam_pos_near[3] + 1.0f) ? cam.z_far : (ubo.cam_pos_near[3] + 1.0f);
    ubo.cam_up_time[0]   = ubo.view[1];
    ubo.cam_up_time[1]   = ubo.view[5];
    ubo.cam_up_time[2]   = ubo.view[9];
    ubo.cam_up_time[3]   = opts.time_sec;

    const float slen = ae::core::det_sqrt((opts.sun_dir[0]*opts.sun_dir[0] + opts.sun_dir[1]*opts.sun_dir[1]) + opts.sun_dir[2]*opts.sun_dir[2]);
    if (slen > 1e-6f) {
        const float islen = 1.0f / slen;
        ubo.sun_dir_int[0] = opts.sun_dir[0] * islen;
        ubo.sun_dir_int[1] = opts.sun_dir[1] * islen;
        ubo.sun_dir_int[2] = opts.sun_dir[2] * islen;
    } else {
        ubo.sun_dir_int[0] = 0.0f;
        ubo.sun_dir_int[1] = 0.0f;
        ubo.sun_dir_int[2] = 0.0f;
    }
    ubo.sun_dir_int[3] = opts.sun_intensity;
    ubo.ambient_rgb_pad[0] = opts.ambient_rgb[0];
    ubo.ambient_rgb_pad[1] = opts.ambient_rgb[1];
    ubo.ambient_rgb_pad[2] = opts.ambient_rgb[2];
    ubo.ambient_rgb_pad[3] = 0.0f;

    uint32_t flags = 0u;
    if (proj.is_ortho)               flags |= kVfxFlagIsOrtho;
    if (inspect_active)              flags |= kVfxFlagInspectActive;
    if (opts.disable_soft_particles) flags |= kVfxFlagDisableSoft;
    ubo.dims_flags[0] = cfg_.width;
    ubo.dims_flags[1] = cfg_.height;
    ubo.dims_flags[2] = base_vfx_draw_idx;
    ubo.dims_flags[3] = flags;
    std::memcpy(dev_->get_buffer(s.ubo).mapped, &ubo, sizeof(ubo));

    // Upload particles (with optional reverse/shuffle for WBOIT order-independence test)
    const auto& p_src = world.particles().gpu_instances();
    const uint32_t p_total = static_cast<uint32_t>(p_src.size());
    const uint32_t p_cnt = std::min(p_total, cfg_.max_particles);
    out_stats.truncated_particles = (p_total > p_cnt) ? (p_total - p_cnt) : 0u;
    if (p_cnt > 0u) {
        if (!opts.reverse_particle_order && opts.shuffle_particle_seed == 0u) {
            std::memcpy(dev_->get_buffer(s.particles).mapped, p_src.data(),
                        static_cast<size_t>(p_cnt) * sizeof(VfxParticleInstanceGpu));
        } else {
            scratch_reordered_particles_.assign(p_src.begin(), p_src.begin() + p_cnt);
            if (opts.reverse_particle_order) {
                std::reverse(scratch_reordered_particles_.begin(), scratch_reordered_particles_.end());
            } else {
                ae::core::SplitMix64 sm(opts.shuffle_particle_seed);
                for (uint32_t i = p_cnt - 1u; i > 0u; --i) {
                    const uint32_t j = static_cast<uint32_t>(sm.next_u64() % static_cast<uint64_t>(i + 1u));
                    std::swap(scratch_reordered_particles_[i], scratch_reordered_particles_[j]);
                }
            }
            std::memcpy(dev_->get_buffer(s.particles).mapped, scratch_reordered_particles_.data(),
                        static_cast<size_t>(p_cnt) * sizeof(VfxParticleInstanceGpu));
        }
    }

    // Upload ribbons: truncate indices at complete quad/triangle boundaries so no index >= rv_cnt ever reaches Vulkan
    const uint32_t rv_total = world.ribbons().total_vertex_count();
    const uint32_t ri_total = world.ribbons().total_index_count();
    const uint32_t rv_cnt = std::min(rv_total, cfg_.max_ribbon_vertices);
    const uint32_t ri_cap = std::min(ri_total, cfg_.max_ribbon_indices);
    uint32_t ri_cnt = 0u;
    if (rv_cnt > 0u && ri_cap >= 3u) {
        const auto& r_verts = world.ribbons().gpu_vertices();
        const auto& r_inds  = world.ribbons().gpu_indices();
        std::memcpy(dev_->get_buffer(s.ribbon_verts).mapped, r_verts.data(),
                    static_cast<size_t>(rv_cnt) * sizeof(VfxRibbonVertexGpu));
        if (rv_cnt == rv_total && ri_cap == ri_total) {
            ri_cnt = ri_cap - (ri_cap % 3u);
            std::memcpy(dev_->get_buffer(s.ribbon_indices).mapped, r_inds.data(),
                        static_cast<size_t>(ri_cnt) * sizeof(uint32_t));
        } else {
            auto* dst_ind = static_cast<uint32_t*>(dev_->get_buffer(s.ribbon_indices).mapped);
            const uint32_t max_seg_cap = ri_cap - (ri_cap % 6u);
            const uint32_t max_tri_cap = (max_seg_cap > 0u) ? max_seg_cap : (ri_cap - (ri_cap % 3u));
            for (uint32_t k = 0u; k + 2u < ri_total && ri_cnt + 3u <= max_tri_cap; k += 3u) {
                const uint32_t i0 = r_inds[k + 0u];
                const uint32_t i1 = r_inds[k + 1u];
                const uint32_t i2 = r_inds[k + 2u];
                if (i0 < rv_cnt && i1 < rv_cnt && i2 < rv_cnt) {
                    dst_ind[ri_cnt++] = i0;
                    dst_ind[ri_cnt++] = i1;
                    dst_ind[ri_cnt++] = i2;
                } else {
                    break; // Ribbon vertices are monotonically ordered; stop at complete segment boundary
                }
            }
            ri_cnt -= (ri_cnt % 6u);
        }
    }
    out_stats.truncated_ribbon_verts   = (rv_total > rv_cnt) ? (rv_total - rv_cnt) : 0u;
    out_stats.truncated_ribbon_indices = (ri_total > ri_cnt) ? (ri_total - ri_cnt) : 0u;

    // Upload decals
    const auto& d_src = world.decals().gpu_decals();
    const uint32_t d_total = static_cast<uint32_t>(d_src.size());
    const uint32_t d_cnt = std::min(d_total, cfg_.max_decals);
    out_stats.truncated_decals = (d_total > d_cnt) ? (d_total - d_cnt) : 0u;
    if (d_cnt > 0u) {
        std::memcpy(dev_->get_buffer(s.decals).mapped, d_src.data(),
                    static_cast<size_t>(d_cnt) * sizeof(VfxDecalGpu));
    }

    if (inspect_active) {
        const size_t nslots = std::min(world.causal_slots().size(), static_cast<size_t>(kMaxCausalSlots));
        if (nslots > 0u) {
            std::memset(dev_->get_buffer(s.inspect_stats).mapped, 0, nslots * sizeof(VfxInspectSlotStatsGpu));
        }
    }

    out_stats.cpu_upload_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_up0).count();
    out_stats.particle_count      = p_cnt;
    out_stats.ribbon_vertex_count = rv_cnt;
    out_stats.ribbon_index_count  = ri_cnt;
    out_stats.decal_count         = d_cnt;

    // Record Vulkan command buffer
    VkCommandBuffer cmd = s.cmd;
    vkResetCommandBuffer(cmd, 0u);
    VkCommandBufferBeginInfo bi{VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO};
    bi.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
    vkBeginCommandBuffer(cmd, &bi);

    vkCmdResetQueryPool(cmd, s.ts_pool, 0u, 8u);

    VkImage col_img = dev_->get_texture(h.color_out).img;
    VkImage dep_img = dev_->get_texture(h.depth).img;
    VkImage nrm_img = dev_->get_texture(h.normal_rough).img;
    VkImage tid_img = has_tid ? dev_->get_texture(h.inspect_trans_id).img : VK_NULL_HANDLE;
    VkImage fid_img = dev_->get_texture(rt_vfx_front_id_).img;

    const VkImageLayout col_entry = h.targets_in_readback_layout ? VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL : VK_IMAGE_LAYOUT_GENERAL;
    const VkImageLayout dep_entry = h.targets_in_readback_layout ? VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL : VK_IMAGE_LAYOUT_DEPTH_STENCIL_READ_ONLY_OPTIMAL;
    const VkImageLayout nrm_entry = (h.targets_in_readback_layout && t1.inspect_enabled()) ? VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL : VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
    const VkImageLayout tid_entry = (h.targets_in_readback_layout && t1.inspect_enabled()) ? VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL : VK_IMAGE_LAYOUT_GENERAL;

    if (col_entry != VK_IMAGE_LAYOUT_GENERAL) {
        T1VulkanDevice::cmd_transition_image(cmd, col_img, col_entry, VK_IMAGE_LAYOUT_GENERAL,
            VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
            VK_ACCESS_TRANSFER_READ_BIT, VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT);
    }
    if (dep_entry != VK_IMAGE_LAYOUT_DEPTH_STENCIL_READ_ONLY_OPTIMAL) {
        T1VulkanDevice::cmd_transition_image(cmd, dep_img, dep_entry, VK_IMAGE_LAYOUT_DEPTH_STENCIL_READ_ONLY_OPTIMAL,
            VK_PIPELINE_STAGE_TRANSFER_BIT,
            VK_PIPELINE_STAGE_EARLY_FRAGMENT_TESTS_BIT | VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT,
            VK_ACCESS_TRANSFER_READ_BIT,
            VK_ACCESS_DEPTH_STENCIL_ATTACHMENT_READ_BIT | VK_ACCESS_SHADER_READ_BIT,
            VK_IMAGE_ASPECT_DEPTH_BIT);
    }
    if (nrm_entry != VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL) {
        T1VulkanDevice::cmd_transition_image(cmd, nrm_img, nrm_entry, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
            VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT,
            VK_ACCESS_TRANSFER_READ_BIT, VK_ACCESS_SHADER_READ_BIT);
    }
    if (has_tid && tid_entry != VK_IMAGE_LAYOUT_GENERAL) {
        T1VulkanDevice::cmd_transition_image(cmd, tid_img, tid_entry, VK_IMAGE_LAYOUT_GENERAL,
            VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
            VK_ACCESS_TRANSFER_READ_BIT, VK_ACCESS_SHADER_WRITE_BIT);
    }

    if (inspect_active) {
        VkClearColorValue zero_u{};
        VkImageSubresourceRange rng{VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1};
        T1VulkanDevice::cmd_transition_image(cmd, fid_img,
            VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
            VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT,
            0, VK_ACCESS_TRANSFER_WRITE_BIT);
        vkCmdClearColorImage(cmd, fid_img, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, &zero_u, 1u, &rng);
        T1VulkanDevice::cmd_transition_image(cmd, fid_img,
            VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, VK_IMAGE_LAYOUT_GENERAL,
            VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT,
            VK_ACCESS_TRANSFER_WRITE_BIT, VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT);
    }

    vkCmdWriteTimestamp(cmd, VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT, s.ts_pool, 0u);

    // Pass 1: Reversed-Z Depth-Projected Decals
    {
        VkClearValue clears[2]{};
        clears[0].color = {{0.0f, 0.0f, 0.0f, 0.0f}};
        clears[1].color = {{0.0f, 0.0f, 0.0f, 0.0f}};
        VkRenderPassBeginInfo rpbi{VK_STRUCTURE_TYPE_RENDER_PASS_BEGIN_INFO};
        rpbi.renderPass      = rp_decal_;
        rpbi.framebuffer     = fb_decal_;
        rpbi.renderArea      = {{0, 0}, {cfg_.width, cfg_.height}};
        rpbi.clearValueCount = 2u;
        rpbi.pClearValues    = clears;
        vkCmdBeginRenderPass(cmd, &rpbi, VK_SUBPASS_CONTENTS_INLINE);
        if (d_cnt > 0u) {
            vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, inspect_active ? pipe_decal_inspect_ : pipe_decal_);
            vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, pl_decal_, 0u, 1u, &s.ds_decal, 0u, nullptr);
            VkBuffer vbo = dev_->get_buffer(cube_vbo_).buf;
            VkDeviceSize off = 0u;
            vkCmdBindVertexBuffers(cmd, 0u, 1u, &vbo, &off);
            vkCmdBindIndexBuffer(cmd, dev_->get_buffer(cube_ibo_).buf, 0u, VK_INDEX_TYPE_UINT32);
            vkCmdDrawIndexed(cmd, 36u, d_cnt, 0u, 0, 0u);
        }
        vkCmdEndRenderPass(cmd);
    }
    vkCmdWriteTimestamp(cmd, VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT, s.ts_pool, 1u);

    // Pass 2: WBOIT + Soft Particles (100,000 Particles + 256 Spline Ribbons)
    {
        VkClearValue clears[3]{};
        clears[0].color = {{0.0f, 0.0f, 0.0f, 0.0f}}; // accum = 0
        clears[1].color = {{0.0f, 0.0f, 0.0f, 0.0f}}; // log_reveal_sum = 0 -> exp(0) = 1
        VkRenderPassBeginInfo rpbi{VK_STRUCTURE_TYPE_RENDER_PASS_BEGIN_INFO};
        rpbi.renderPass      = rp_wboit_;
        rpbi.framebuffer     = fb_wboit_;
        rpbi.renderArea      = {{0, 0}, {cfg_.width, cfg_.height}};
        rpbi.clearValueCount = 3u;
        rpbi.pClearValues    = clears;
        vkCmdBeginRenderPass(cmd, &rpbi, VK_SUBPASS_CONTENTS_INLINE);

        if (p_cnt > 0u) {
            vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, inspect_active ? pipe_particle_inspect_ : pipe_particle_);
            vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, pl_wboit_, 0u, 1u, &s.ds_wboit, 0u, nullptr);
            vkCmdDraw(cmd, 6u, p_cnt, 0u, 0u);
        }
        if (rv_cnt > 0u && ri_cnt > 0u) {
            vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, inspect_active ? pipe_ribbon_inspect_ : pipe_ribbon_);
            vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, pl_wboit_, 0u, 1u, &s.ds_wboit, 0u, nullptr);
            VkBuffer rvb = dev_->get_buffer(s.ribbon_verts).buf;
            VkDeviceSize off = 0u;
            vkCmdBindVertexBuffers(cmd, 0u, 1u, &rvb, &off);
            vkCmdBindIndexBuffer(cmd, dev_->get_buffer(s.ribbon_indices).buf, 0u, VK_INDEX_TYPE_UINT32);
            vkCmdDrawIndexed(cmd, ri_cnt, 1u, 0u, 0, 0u);
        }
        vkCmdEndRenderPass(cmd);
    }
    vkCmdWriteTimestamp(cmd, VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT, s.ts_pool, 2u);

    if (inspect_active) {
        T1VulkanDevice::cmd_transition_image(cmd, fid_img,
            VK_IMAGE_LAYOUT_GENERAL, VK_IMAGE_LAYOUT_GENERAL,
            VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
            VK_ACCESS_SHADER_WRITE_BIT, VK_ACCESS_SHADER_READ_BIT);
    }

    // Pass 3: Single-Pass Fullscreen WBOIT + Decal Composite (+ deterministic trans_packed_id write)
    {
        vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, inspect_active ? pipe_comp_inspect_ : pipe_comp_);
        vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pl_comp_, 0u, 1u, &s.ds_comp, 0u, nullptr);
        vkCmdDispatch(cmd, (cfg_.width + 7u) / 8u, (cfg_.height + 7u) / 8u, 1u);
    }
    vkCmdWriteTimestamp(cmd, VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT, s.ts_pool, 3u);

    // Optional Readback + Layout Restoration
    const bool do_rb = opts.request_readback || out_readback != nullptr || io_inspect != nullptr || out_inspect_log != nullptr;
    if (do_rb) {
        T1VulkanDevice::cmd_transition_image(cmd, col_img,
            VK_IMAGE_LAYOUT_GENERAL, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
            VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT,
            VK_ACCESS_SHADER_WRITE_BIT, VK_ACCESS_TRANSFER_READ_BIT);

        VkBufferImageCopy reg{};
        reg.imageSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0u, 0u, 1u};
        reg.imageExtent      = {cfg_.width, cfg_.height, 1u};
        vkCmdCopyImageToBuffer(cmd, col_img, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
                               dev_->get_buffer(rb_color_).buf, 1u, &reg);

        if (inspect_active && has_tid) {
            T1VulkanDevice::cmd_transition_image(cmd, tid_img,
                VK_IMAGE_LAYOUT_GENERAL, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
                VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT,
                VK_ACCESS_SHADER_WRITE_BIT, VK_ACCESS_TRANSFER_READ_BIT);
            vkCmdCopyImageToBuffer(cmd, tid_img, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
                                   dev_->get_buffer(rb_trans_id_).buf, 1u, &reg);
            if (tid_entry != VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL) {
                T1VulkanDevice::cmd_transition_image(cmd, tid_img,
                    VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, tid_entry,
                    VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                    VK_ACCESS_TRANSFER_READ_BIT, VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT);
            }
        } else if (has_tid && tid_entry != VK_IMAGE_LAYOUT_GENERAL) {
            T1VulkanDevice::cmd_transition_image(cmd, tid_img, VK_IMAGE_LAYOUT_GENERAL, tid_entry,
                VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT,
                VK_ACCESS_SHADER_WRITE_BIT, VK_ACCESS_TRANSFER_READ_BIT);
        }

        if (col_entry != VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL) {
            T1VulkanDevice::cmd_transition_image(cmd, col_img,
                VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, col_entry,
                VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                VK_ACCESS_TRANSFER_READ_BIT, VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT);
        }
    } else {
        if (col_entry != VK_IMAGE_LAYOUT_GENERAL) {
            T1VulkanDevice::cmd_transition_image(cmd, col_img, VK_IMAGE_LAYOUT_GENERAL, col_entry,
                VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT,
                VK_ACCESS_SHADER_WRITE_BIT, VK_ACCESS_TRANSFER_READ_BIT);
        }
        if (has_tid && tid_entry != VK_IMAGE_LAYOUT_GENERAL) {
            T1VulkanDevice::cmd_transition_image(cmd, tid_img, VK_IMAGE_LAYOUT_GENERAL, tid_entry,
                VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT,
                VK_ACCESS_SHADER_WRITE_BIT, VK_ACCESS_TRANSFER_READ_BIT);
        }
    }
    if (dep_entry != VK_IMAGE_LAYOUT_DEPTH_STENCIL_READ_ONLY_OPTIMAL) {
        T1VulkanDevice::cmd_transition_image(cmd, dep_img,
            VK_IMAGE_LAYOUT_DEPTH_STENCIL_READ_ONLY_OPTIMAL, dep_entry,
            VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT,
            VK_ACCESS_SHADER_READ_BIT, VK_ACCESS_TRANSFER_READ_BIT, VK_IMAGE_ASPECT_DEPTH_BIT);
    }
    if (nrm_entry != VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL) {
        T1VulkanDevice::cmd_transition_image(cmd, nrm_img,
            VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL, nrm_entry,
            VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT,
            VK_ACCESS_SHADER_READ_BIT, VK_ACCESS_TRANSFER_READ_BIT);
    }
    if (inspect_active) {
        T1VulkanDevice::cmd_buffer_barrier(cmd, dev_->get_buffer(s.inspect_stats).buf,
            VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT, VK_PIPELINE_STAGE_HOST_BIT,
            VK_ACCESS_SHADER_WRITE_BIT, VK_ACCESS_HOST_READ_BIT);
    }

    vkEndCommandBuffer(cmd);

    VkSubmitInfo si{VK_STRUCTURE_TYPE_SUBMIT_INFO};
    si.commandBufferCount = 1u;
    si.pCommandBuffers    = &cmd;
    if (vkQueueSubmit(dev_->queue(), 1u, &si, s.fence) != VK_SUCCESS) return false;
    s.submitted = true;
    vkWaitForFences(vkdev, 1u, &s.fence, VK_TRUE, UINT64_MAX);

    // Read GPU timestamps
    uint64_t ts[4]{};
    if (vkGetQueryPoolResults(vkdev, s.ts_pool, 0u, 4u, sizeof(ts), ts, sizeof(uint64_t),
                              VK_QUERY_RESULT_64_BIT | VK_QUERY_RESULT_WAIT_BIT) == VK_SUCCESS) {
        const double ns_to_ms = static_cast<double>(dev_->caps().timestamp_period_ns) * 1e-6;
        out_stats.decal_gpu_ms     = static_cast<double>(ts[1] - ts[0]) * ns_to_ms;
        out_stats.wboit_gpu_ms     = static_cast<double>(ts[2] - ts[1]) * ns_to_ms;
        out_stats.composite_gpu_ms = static_cast<double>(ts[3] - ts[2]) * ns_to_ms;
        out_stats.total_gpu_ms     = static_cast<double>(ts[3] - ts[0]) * ns_to_ms;
    }

    // Copy readback & populate C12 InspectCapture + VfxInspectLog
    if (do_rb) {
        const size_t px_count = static_cast<size_t>(cfg_.width) * cfg_.height;
        const auto* col_ptr = static_cast<const uint8_t*>(dev_->get_buffer(rb_color_).mapped);
        out_stats.frame_sha256 = sha256_hex_bytes(col_ptr, px_count * 4u);

        if (out_readback) {
            out_readback->width  = cfg_.width;
            out_readback->height = cfg_.height;
            out_readback->rgba8.assign(col_ptr, col_ptr + px_count * 4u);
            if (inspect_active && has_tid) {
                const auto* tid_ptr = static_cast<const uint32_t*>(dev_->get_buffer(rb_trans_id_).mapped);
                out_readback->trans_packed_id.assign(tid_ptr, tid_ptr + px_count);
            }
        }
        if (io_inspect) {
            if (io_inspect->output_width == cfg_.width && io_inspect->output_height == cfg_.height) {
                io_inspect->rgb_rgba8.assign(col_ptr, col_ptr + px_count * 4u);
                io_inspect->hashes.rgb_sha256 = out_stats.frame_sha256;
            }
            if (inspect_active && has_tid) {
                const auto* tid_ptr = static_cast<const uint32_t*>(dev_->get_buffer(rb_trans_id_).mapped);
                io_inspect->trans_packed_id.assign(tid_ptr, tid_ptr + px_count);
                for (uint32_t slot = 0u; slot < static_cast<uint32_t>(world.causal_slots().size()); ++slot) {
                    const auto& cs = world.causal_slots()[slot];
                    CausalDrawRecord rec{};
                    rec.pass_name      = vfx_pass_name(cs.kind);
                    rec.draw_index     = base_vfx_draw_idx + slot;
                    rec.mesh_id        = cs.item_id;
                    rec.material_id    = static_cast<uint32_t>(cs.kind);
                    rec.entity_id      = cs.entity_id;
                    rec.object_id      = cs.entity_id;
                    rec.cause_event_id = cs.cause_event_id;
                    rec.cause_tick     = cs.cause_tick;
                    io_inspect->draw_table_3d.push_back(std::move(rec));
                }
            }
        }
        if (out_inspect_log) {
            out_inspect_log->width               = cfg_.width;
            out_inspect_log->height              = cfg_.height;
            out_inspect_log->base_vfx_draw_index = base_vfx_draw_idx;
            std::memcpy(out_inspect_log->cam_pos, cam.position, sizeof(float) * 3u);
            std::memcpy(out_inspect_log->view_proj, ubo.view_proj, sizeof(float) * 16u);
            extract_vfx_frustum_planes(ubo.view_proj, out_inspect_log->frustum_planes);
            out_inspect_log->slots = world.causal_slots();
            const size_t nslots = std::min(world.causal_slots().size(), static_cast<size_t>(kMaxCausalSlots));
            if (inspect_active && nslots > 0u) {
                const auto* gs_ptr = static_cast<const VfxInspectSlotStatsGpu*>(dev_->get_buffer(s.inspect_stats).mapped);
                out_inspect_log->gpu_slot_stats.assign(gs_ptr, gs_ptr + nslots);
            } else {
                out_inspect_log->gpu_slot_stats.clear();
            }
            if (inspect_active && has_tid) {
                const auto* tid_ptr = static_cast<const uint32_t*>(dev_->get_buffer(rb_trans_id_).mapped);
                out_inspect_log->trans_packed_id.assign(tid_ptr, tid_ptr + px_count);
            } else {
                out_inspect_log->trans_packed_id.clear();
            }
        }
    }
    return true;
}

bool VfxRenderer::export_2x2_sheet_png(
    const std::string& out_path,
    const std::string& header_banner,
    const std::array<SheetPanel, 4>& panels) {

    constexpr uint32_t kSheetW = 2048u;
    constexpr uint32_t kSheetH = 1152u;
    constexpr uint32_t kHdrH   = 44u;
    constexpr uint32_t kPad    = 12u;
    constexpr uint32_t kBarH   = 28u;
    constexpr uint32_t kPanelW = (kSheetW - 3u * kPad) / 2u;                   // 1006
    constexpr uint32_t kPanelH = (kSheetH - kHdrH - 3u * kPad) / 2u - kBarH;   // 508

    std::vector<uint8_t> canvas(static_cast<size_t>(kSheetW) * kSheetH * 4u, 255u);
    draw_rect_rgba8(canvas, kSheetW, kSheetH, 0, 0, static_cast<int>(kSheetW), static_cast<int>(kSheetH), 14u, 17u, 24u);
    draw_rect_rgba8(canvas, kSheetW, kSheetH, 0, 0, static_cast<int>(kSheetW), static_cast<int>(kHdrH), 22u, 28u, 40u);
    draw_text_rgba8(canvas, kSheetW, kSheetH, 16, 15, 2, header_banner, 230u, 242u, 255u);

    for (uint32_t i = 0u; i < 4u; ++i) {
        const uint32_t r = i / 2u;
        const uint32_t c = i % 2u;
        const uint32_t x0 = kPad + c * (kPanelW + kPad);
        const uint32_t y0 = kHdrH + kPad + r * (kBarH + kPanelH + kPad);

        draw_rect_rgba8(canvas, kSheetW, kSheetH, static_cast<int>(x0) - 2, static_cast<int>(y0) - 2,
                        static_cast<int>(kPanelW) + 4, static_cast<int>(kBarH + kPanelH) + 4, 52u, 64u, 86u);
        draw_rect_rgba8(canvas, kSheetW, kSheetH, static_cast<int>(x0), static_cast<int>(y0),
                        static_cast<int>(kPanelW), static_cast<int>(kBarH), 28u, 36u, 50u);
        draw_text_rgba8(canvas, kSheetW, kSheetH, static_cast<int>(x0) + 10, static_cast<int>(y0) + 7,
                        2, panels[i].title, 220u, 238u, 255u);

        if (panels[i].rgba8 && !panels[i].rgba8->empty()) {
            blit_bilinear_rgba8(*panels[i].rgba8, panels[i].width, panels[i].height,
                                canvas, kSheetW, kSheetH, x0, y0 + kBarH, kPanelW, kPanelH);
        }
        if (!panels[i].subtitle.empty()) {
            const int sub_y = static_cast<int>(y0 + kBarH + kPanelH) - 22;
            draw_rect_rgba8(canvas, kSheetW, kSheetH, static_cast<int>(x0) + 8, sub_y - 3,
                            static_cast<int>(panels[i].subtitle.size()) * 6 + 12, 16, 10u, 14u, 22u);
            draw_text_rgba8(canvas, kSheetW, kSheetH, static_cast<int>(x0) + 14, sub_y,
                            1, panels[i].subtitle, 240u, 224u, 150u);
        }
    }

    return write_t1_png_rgba8(out_path, kSheetW, kSheetH, canvas.data());
}

} // namespace ae::vfx
