// engine/modules/gfx/src/t1_renderer.cpp — First-Class Reify T1 Non-Mesh-Shader Indexed Raster Renderer
// Implements:
//   - AeFrameRecorderV3 consumer (build_frame -> unified GPU scene table)
//   - Single unified 64B ReifyVertex buffer (procedural + 32-bone GPU DQS + glTF 2.0/GLB)
//   - 32-bone GPU DQS skinning compute pass (t1_skin_dqs.comp)
//   - 3-Cascade CSM PCF shadow pass (vkCmdDrawIndexedIndirect)
//   - T1 Non-mesh-shader indexed indirect raster G-Buffer + ObjectID + Depth pass
//   - Unified shade() + CSM PCF + real Depth SSCS compute pass
//   - 2D UTF-8 Hangul MSDF/SDF UI overlay compositor pass
//   - Optional VK_KHR_swapchain present blit & on-demand offscreen readback

#include "ae/gfx/t1_renderer.hpp"
#include "ae/core/hash.hpp"
#include "ae/gfx/rhi_vulkan.hpp"
#include "ae/gfx/scene.hpp"
#include "ae/shade/hot_reload.hpp"

#include <png.h>

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <future>
#include <unordered_map>

namespace ae::gfx {

namespace {

constexpr float kPi = 3.14159265358979323846f;

bool invert_mat4_f64(const float in_m[16], float out_m[16]) {
    double m[16];
    for (int i = 0; i < 16; ++i) m[i] = static_cast<double>(in_m[i]);
    double inv[16];

    inv[0]  =  m[5]*m[10]*m[15] - m[5]*m[11]*m[14] - m[9]*m[6]*m[15] + m[9]*m[7]*m[14] + m[13]*m[6]*m[11] - m[13]*m[7]*m[10];
    inv[4]  = -m[4]*m[10]*m[15] + m[4]*m[11]*m[14] + m[8]*m[6]*m[15] - m[8]*m[7]*m[14] - m[12]*m[6]*m[11] + m[12]*m[7]*m[10];
    inv[8]  =  m[4]*m[9]*m[15]  - m[4]*m[11]*m[13] - m[8]*m[5]*m[15] + m[8]*m[7]*m[13] + m[12]*m[5]*m[11] - m[12]*m[7]*m[9];
    inv[12] = -m[4]*m[9]*m[14]  + m[4]*m[10]*m[13] + m[8]*m[5]*m[14] - m[8]*m[6]*m[13] - m[12]*m[5]*m[10] + m[12]*m[6]*m[9];

    inv[1]  = -m[1]*m[10]*m[15] + m[1]*m[11]*m[14] + m[9]*m[2]*m[15] - m[9]*m[3]*m[14] - m[13]*m[2]*m[11] + m[13]*m[3]*m[10];
    inv[5]  =  m[0]*m[10]*m[15] - m[0]*m[11]*m[14] - m[8]*m[2]*m[15] + m[8]*m[3]*m[14] + m[12]*m[2]*m[11] - m[12]*m[3]*m[10];
    inv[9]  = -m[0]*m[9]*m[15]  + m[0]*m[11]*m[13] + m[8]*m[1]*m[15] - m[8]*m[3]*m[13] - m[12]*m[1]*m[11] + m[12]*m[3]*m[9];
    inv[13] =  m[0]*m[9]*m[14]  - m[0]*m[10]*m[13] - m[8]*m[1]*m[14] + m[8]*m[2]*m[13] + m[12]*m[1]*m[10] - m[12]*m[2]*m[9];

    inv[2]  =  m[1]*m[6]*m[15]  - m[1]*m[7]*m[14]  - m[5]*m[2]*m[15] + m[5]*m[3]*m[14] + m[13]*m[2]*m[7]  - m[13]*m[3]*m[6];
    inv[6]  = -m[0]*m[6]*m[15]  + m[0]*m[7]*m[14]  + m[4]*m[2]*m[15] - m[4]*m[3]*m[14] - m[12]*m[2]*m[7]  + m[12]*m[3]*m[6];
    inv[10] =  m[0]*m[5]*m[15]  - m[0]*m[7]*m[13]  - m[4]*m[1]*m[15] + m[4]*m[3]*m[13] + m[12]*m[1]*m[7]  - m[12]*m[3]*m[5];
    inv[14] = -m[0]*m[5]*m[14]  + m[0]*m[6]*m[13]  + m[4]*m[1]*m[14] - m[4]*m[2]*m[13] - m[12]*m[1]*m[6]  + m[12]*m[2]*m[5];

    inv[3]  = -m[1]*m[6]*m[11]  + m[1]*m[7]*m[10]  + m[5]*m[2]*m[11] - m[5]*m[3]*m[10] - m[9]*m[2]*m[7]   + m[9]*m[3]*m[6];
    inv[7]  =  m[0]*m[6]*m[11]  - m[0]*m[7]*m[10]  - m[4]*m[2]*m[11] + m[4]*m[3]*m[10] + m[8]*m[2]*m[7]   - m[8]*m[3]*m[6];
    inv[11] = -m[0]*m[5]*m[11]  + m[0]*m[7]*m[9]   + m[4]*m[1]*m[11] - m[4]*m[3]*m[9]  - m[8]*m[1]*m[7]   + m[8]*m[3]*m[5];
    inv[15] =  m[0]*m[5]*m[10]  - m[0]*m[6]*m[9]   - m[4]*m[1]*m[10] + m[4]*m[2]*m[9]  + m[8]*m[1]*m[6]   - m[8]*m[2]*m[5];

    const double det = m[0]*inv[0] + m[1]*inv[4] + m[2]*inv[8] + m[3]*inv[12];
    if (std::fabs(det) < 1e-18) {
        std::memset(out_m, 0, sizeof(float) * 16);
        out_m[0] = out_m[5] = out_m[10] = out_m[15] = 1.0f;
        return false;
    }
    const double inv_det = 1.0 / det;
    for (int i = 0; i < 16; ++i) out_m[i] = static_cast<float>(inv[i] * inv_det);
    return true;
}

Mat4 mat4_ortho_vk(float l, float r, float b, float t, float zn, float zf) {
    Mat4 m{};
    m.m[0]  =  2.0f / (r - l);
    m.m[5]  = -2.0f / (t - b); // Vulkan Y-down clip space
    m.m[10] = -1.0f / (zf - zn);
    m.m[12] = -(r + l) / (r - l);
    m.m[13] =  (t + b) / (t - b);
    m.m[14] = -zn / (zf - zn);
    m.m[15] =  1.0f;
    return m;
}

// True Vulkan Reversed-Z orthographic projection (0.000 perspective foreshortening;
// near view.z=-zn maps to clip.z=1.0, far view.z=-zf maps to clip.z=0.0, proj[3][3]==1.0).
Mat4 mat4_ortho_vk_revz(float l, float r, float b, float t, float zn, float zf) {
    Mat4 m{};
    const float inv_w = 1.0f / std::max(r - l, 1e-5f);
    const float inv_h = 1.0f / std::max(t - b, 1e-5f);
    const float inv_d = 1.0f / std::max(zf - zn, 1e-4f);
    m.m[0]  =  2.0f * inv_w;
    m.m[5]  = -2.0f * inv_h; // Vulkan Y-down clip space
    m.m[10] =  inv_d;
    m.m[12] = -(r + l) * inv_w;
    m.m[13] =  (t + b) * inv_h;
    m.m[14] =  zf * inv_d;
    m.m[15] =  1.0f;
    return m;
}

struct ShadeTilePushConst {
    uint32_t ox;
    uint32_t oy;
    uint32_t tw;
    uint32_t th;
    uint32_t write_hdr;
};
static_assert(sizeof(ShadeTilePushConst) == 20u, "ShadeTilePushConst must match GLSL ShadeTilePC");

void cmd_update_buffer_chunked(VkCommandBuffer cmd, VkBuffer dst, VkDeviceSize base_off,
                               const void* src, VkDeviceSize total_bytes) {
    const auto* p = static_cast<const uint8_t*>(src);
    VkDeviceSize done = 0u;
    constexpr VkDeviceSize kMaxChunk = 65536u;
    while (done < total_bytes) {
        const VkDeviceSize chunk = std::min(kMaxChunk, total_bytes - done);
        vkCmdUpdateBuffer(cmd, dst, base_off + done, chunk, p + done);
        done += chunk;
    }
}

Vec3 mat4_transform_pt(const Mat4& m, Vec3 p) {
    const float x = m.m[0]*p.x + m.m[4]*p.y + m.m[8]*p.z  + m.m[12];
    const float y = m.m[1]*p.x + m.m[5]*p.y + m.m[9]*p.z  + m.m[13];
    const float z = m.m[2]*p.x + m.m[6]*p.y + m.m[10]*p.z + m.m[14];
    const float w = m.m[3]*p.x + m.m[7]*p.y + m.m[11]*p.z + m.m[15];
    const float inv_w = (std::fabs(w) > 1e-8f) ? (1.0f / w) : 1.0f;
    return {x * inv_w, y * inv_w, z * inv_w};
}

struct alignas(8) T1SkinPushConst {
    uint32_t prev_bone_stride;
    uint32_t write_prev;
};

struct alignas(16) SceneDeltaPushConst {
    uint32_t mode;
    uint32_t count;
    uint32_t has_metas;
    uint32_t has_explicit_prev;
    uint32_t reset_prev;
    uint32_t total_instances;
};

struct alignas(16) ClusterPushConst {
    float    z_near;
    float    z_far;
    uint32_t light_count;
    uint32_t enabled;
};

struct alignas(16) UiBinPushConst {
    uint32_t tiles_x;
    uint32_t tiles_y;
    uint32_t ui_cmd_count;
    uint32_t pad0;
};

float halton_seq(uint32_t index, uint32_t base) {
    float f = 1.0f;
    float r = 0.0f;
    uint32_t i = index;
    while (i > 0u) {
        f /= static_cast<float>(base);
        r += f * static_cast<float>(i % base);
        i /= base;
    }
    return r;
}

void extract_frustum_planes_revz(const float vp[16], float out_planes[6][4]) {
    // Column-major matrix rows: row[r] = (vp[r], vp[4+r], vp[8+r], vp[12+r])
    auto set_plane = [&](int idx, float a, float b, float c, float d) {
        const float len = std::sqrt(a * a + b * b + c * c);
        const float inv = (len > 1e-8f) ? (1.0f / len) : 1.0f;
        out_planes[idx][0] = a * inv;
        out_planes[idx][1] = b * inv;
        out_planes[idx][2] = c * inv;
        out_planes[idx][3] = d * inv;
    };
    const float r0x = vp[0], r0y = vp[4], r0z = vp[8],  r0w = vp[12];
    const float r1x = vp[1], r1y = vp[5], r1z = vp[9],  r1w = vp[13];
    const float r2x = vp[2], r2y = vp[6], r2z = vp[10], r2w = vp[14];
    const float r3x = vp[3], r3y = vp[7], r3z = vp[11], r3w = vp[15];

    set_plane(0, r3x + r0x, r3y + r0y, r3z + r0z, r3w + r0w); // Left
    set_plane(1, r3x - r0x, r3y - r0y, r3z - r0z, r3w - r0w); // Right
    set_plane(2, r3x + r1x, r3y + r1y, r3z + r1z, r3w + r1w); // Bottom
    set_plane(3, r3x - r1x, r3y - r1y, r3z - r1z, r3w - r1w); // Top
    set_plane(4, r2x,       r2y,       r2z,       r2w);       // Far  (Reversed-Z: z >= 0)
    set_plane(5, r3x - r2x, r3y - r2y, r3z - r2z, r3w - r2w); // Near (Reversed-Z: z <= w)
}

Mat4 mat4_perspective_vk_stdz(float fov_y_rad, float aspect, float zn, float zf) {
    Mat4 m{};
    const float f = 1.0f / std::tan(fov_y_rad * 0.5f);
    const float inv_d = 1.0f / std::max(zf - zn, 1e-4f);
    m.m[0]  =  f / std::max(aspect, 1e-4f);
    m.m[5]  = -f; // Vulkan Y-down clip space
    m.m[10] = -zf * inv_d;
    m.m[11] = -1.0f;
    m.m[14] = -(zf * zn) * inv_d;
    m.m[15] =  0.0f;
    return m;
}

void extract_frustum_planes_stdz(const float vp[16], float out_planes[6][4]) {
    auto set_plane = [&](int idx, float a, float b, float c, float d) {
        const float len = std::sqrt(a * a + b * b + c * c);
        const float inv = (len > 1e-8f) ? (1.0f / len) : 1.0f;
        out_planes[idx][0] = a * inv;
        out_planes[idx][1] = b * inv;
        out_planes[idx][2] = c * inv;
        out_planes[idx][3] = d * inv;
    };
    const float r0x = vp[0], r0y = vp[4], r0z = vp[8],  r0w = vp[12];
    const float r1x = vp[1], r1y = vp[5], r1z = vp[9],  r1w = vp[13];
    const float r2x = vp[2], r2y = vp[6], r2z = vp[10], r2w = vp[14];
    const float r3x = vp[3], r3y = vp[7], r3z = vp[11], r3w = vp[15];

    set_plane(0, r3x + r0x, r3y + r0y, r3z + r0z, r3w + r0w); // Left
    set_plane(1, r3x - r0x, r3y - r0y, r3z - r0z, r3w - r0w); // Right
    set_plane(2, r3x + r1x, r3y + r1y, r3z + r1z, r3w + r1w); // Bottom
    set_plane(3, r3x - r1x, r3y - r1y, r3z - r1z, r3w - r1w); // Top
    set_plane(4, r2x,       r2y,       r2z,       r2w);       // Near (Standard-Z: z >= 0)
    set_plane(5, r3x - r2x, r3y - r2y, r3z - r2z, r3w - r2w); // Far  (Standard-Z: z <= w)
}

bool sphere_in_frustum_cpu(const float planes[6][4], const Vec3& c, float r) noexcept {
    for (int i = 0; i < 6; ++i) {
        const float d = planes[i][0] * c.x + planes[i][1] * c.y + planes[i][2] * c.z + planes[i][3];
        if (d < -r) return false;
    }
    return true;
}

} // namespace

// =========================================================================
// T1FrameRecorder — Direct AeFrameRecorderV3 Consumer
// =========================================================================
T1FrameRecorder::T1FrameRecorder() {
    reset(1920u, 1080u);
}

void T1FrameRecorder::reset(uint32_t default_w, uint32_t default_h) {
    camera_ = {};
    camera_.position[0] = 0.0f; camera_.position[1] = 2.0f; camera_.position[2] = 5.0f;
    camera_.target[0]   = 0.0f; camera_.target[1]   = 0.8f; camera_.target[2]   = 0.0f;
    camera_.up[0]       = 0.0f; camera_.up[1]       = 1.0f; camera_.up[2]       = 0.0f;
    camera_.fov_y_deg   = 40.0f;
    camera_.z_near      = 0.1f;
    camera_.z_far       = 200.0f;
    camera_.width       = default_w;
    camera_.height      = default_h;
    camera_.aspect      = (default_h > 0u) ? (static_cast<float>(default_w) / static_cast<float>(default_h)) : 1.7777f;
    camera_.exposure    = 0.0f; // 0 = inherit atmosphere_.exposure (neutral 1.0 default)

    instances_.clear();
    inst_causal_.clear();
    lights_.clear();
    light_cast_shadows_.clear();
    light_exts_.clear();
    curr_bones_.clear();
    prev_bones_.clear();
    skin_palette_ranges_.clear();
    morph_weights_.clear();
    ui_cmds_.clear();
    ui_causal_.clear();
    audio_events_.clear();
    active_cause_event_id_  = 0u;
    active_cause_tick_      = 0u;
    active_entity_override_ = 0u;
    dropped_light_count_    = 0u;
    delta_batch_            = AeSceneDeltaBatch{};
    has_delta_batch_        = false;
    ext_lights_gpu_         = nullptr;
    ext_lights_gpu_count_   = 0u;
    ext_ui_cmds_            = nullptr;
    ext_ui_cmds_count_      = 0u;
    ext_curr_bones_         = nullptr;
    ext_prev_bones_         = nullptr;
    ext_bones_count_        = 0u;
    ui_elem_causal_bindings_.clear();
    ext_soa_causal_         = nullptr;
    ext_soa_causal_count_   = 0u;
    projection_             = T1CameraProjection{};
    shade_mode_             = T1_SHADE_MODE_PBR;
}

AeFrameRecorderV3 T1FrameRecorder::make_v3_table() const noexcept {
    AeFrameRecorderV3 rec{};
    rec.recorder_version  = AE_FRAME_RECORDER_V3_VER;
    rec.struct_size       = static_cast<uint32_t>(sizeof(AeFrameRecorderV3));
    rec.layout_hash       = ae_abi_v3_compute_layout_hash();
    rec.set_camera        = &T1FrameRecorder::cb_set_camera;
    rec.push_instance_3d  = &T1FrameRecorder::cb_push_instance_3d;
    rec.push_light        = &T1FrameRecorder::cb_push_light;
    rec.push_2d_rect      = &T1FrameRecorder::cb_push_2d_rect;
    rec.push_2d_image     = &T1FrameRecorder::cb_push_2d_image;
    rec.push_2d_text_utf8 = &T1FrameRecorder::cb_push_2d_text_utf8;
    rec.push_audio_event  = &T1FrameRecorder::cb_push_audio_event;
    return rec;
}

uint32_t T1FrameRecorder::push_skin_pose(const T1DualQuat* curr_bones, const T1DualQuat* prev_bones, uint32_t bone_count) {
    const uint32_t offset = static_cast<uint32_t>(curr_bones_.size());
    if (!curr_bones || bone_count == 0u) return T1_INVALID_INDEX;
    curr_bones_.insert(curr_bones_.end(), curr_bones, curr_bones + bone_count);
    if (prev_bones) {
        prev_bones_.insert(prev_bones_.end(), prev_bones, prev_bones + bone_count);
    } else {
        prev_bones_.insert(prev_bones_.end(), curr_bones, curr_bones + bone_count);
    }
    skin_palette_ranges_.push_back(SkinPaletteRange{offset, bone_count});
    return offset;
}

bool T1FrameRecorder::lookup_skin_palette_bone_count(uint32_t offset, uint32_t& out_bone_count) const noexcept {
    if (ext_curr_bones_ != nullptr || skin_palette_ranges_.empty()) {
        return false;
    }
    auto it = std::upper_bound(
        skin_palette_ranges_.begin(), skin_palette_ranges_.end(), offset,
        [](uint32_t off, const SkinPaletteRange& r) { return off < r.offset; });
    if (it != skin_palette_ranges_.begin()) {
        --it;
        if (offset < it->offset + it->bone_count) {
            out_bone_count = (it->offset + it->bone_count) - offset;
            return true;
        }
    }
    // Offset does not lie inside any registered palette range: fail closed with 0 bones.
    out_bone_count = 0u;
    return true;
}

void T1FrameRecorder::set_skinned_morph_weights(uint32_t mesh_id, const float* weights, uint32_t weight_count,
                                                const float* prev_weights) {
    if (!weights || weight_count == 0u) {
        morph_weights_.erase(mesh_id);
        return;
    }
    const uint32_t n = std::min(weight_count, T1_MAX_MORPH_TARGETS);
    auto& entry = morph_weights_[mesh_id];
    entry.curr.assign(weights, weights + n);
    if (prev_weights) {
        entry.prev.assign(prev_weights, prev_weights + n);
    } else {
        entry.prev = entry.curr;
    }
}

int T1FrameRecorder::cb_set_camera(void* ctx, const AeFrameCameraV3* cam) {
    if (!ctx || !cam) return AE_V3_ERR_INVALID_ARG;
    auto* self = static_cast<T1FrameRecorder*>(ctx);
    self->camera_ = *cam;
    return AE_V3_OK;
}

int T1FrameRecorder::cb_push_instance_3d(void* ctx, const AeFrameInstance3DV3* inst) {
    if (!ctx || !inst) return AE_V3_ERR_INVALID_ARG;
    auto* self = static_cast<T1FrameRecorder*>(ctx);
    self->instances_.push_back(*inst);
    const uint32_t eid = (self->active_entity_override_ != 0u) ? self->active_entity_override_ : inst->instance_id;
    const uint64_t per_draw_cause = ae_frame_instance_3d_get_cause(inst);
    const uint64_t cause_ev = (per_draw_cause != 0u) ? per_draw_cause : self->active_cause_event_id_;
    const uint64_t cause_tk = (per_draw_cause != 0u)
        ? ((per_draw_cause >> 32) != 0u ? (per_draw_cause >> 32) : self->active_cause_tick_)
        : (cause_ev != 0u ? self->active_cause_tick_ : 0u);
    self->inst_causal_.push_back(CausalMeta{eid, cause_ev, cause_tk, ""});
    return AE_V3_OK;
}

bool T1FrameRecorder::push_light(const AeFrameLightV3& light, bool cast_shadows, float shadow_near_m) {
    if (lights_.size() >= T1_MAX_LIGHTS) {
        ++dropped_light_count_;
        return false;
    }
    T1LightExtDesc ext{};
    ext.cast_shadows  = cast_shadows;
    ext.shadow_near_m = shadow_near_m;
    lights_.push_back(light);
    light_cast_shadows_.push_back(cast_shadows ? 1u : 0u);
    light_exts_.push_back(ext);
    return true;
}

bool T1FrameRecorder::push_area_light(const AeFrameLightV3& light, const T1LightExtDesc& ext) {
    if (lights_.size() >= T1_MAX_LIGHTS) {
        ++dropped_light_count_;
        return false;
    }
    lights_.push_back(light);
    light_cast_shadows_.push_back(ext.cast_shadows ? 1u : 0u);
    light_exts_.push_back(ext);
    return true;
}

int T1FrameRecorder::cb_push_light(void* ctx, const AeFrameLightV3* light) {
    if (!ctx || !light) return AE_V3_ERR_INVALID_ARG;
    auto* self = static_cast<T1FrameRecorder*>(ctx);
    if (self->lights_.size() >= T1_MAX_LIGHTS) {
        ++self->dropped_light_count_;
        return AE_V3_ERR_TRUNCATION;
    }
    self->lights_.push_back(*light);
    self->light_cast_shadows_.push_back(1u);
    self->light_exts_.push_back(T1LightExtDesc{});
    return AE_V3_OK;
}

int T1FrameRecorder::cb_push_2d_rect(void* ctx, const AeFrame2DRectV3* rect) {
    if (!ctx || !rect) return AE_V3_ERR_INVALID_ARG;
    auto* self = static_cast<T1FrameRecorder*>(ctx);
    T1UiDrawCmdGpu cmd{};
    cmd.kind             = T1_UI_CMD_RECT;
    cmd.flags            = rect->flags;
    cmd.texture_id       = 0u;
    cmd.color_rgba8      = rect->fill_rgba8;
    cmd.rect[0]          = rect->x;
    cmd.rect[1]          = rect->y;
    cmd.rect[2]          = rect->w;
    cmd.rect[3]          = rect->h;
    cmd.clip_rect[0]     = 0.0f;
    cmd.clip_rect[1]     = 0.0f;
    cmd.clip_rect[2]     = static_cast<float>(self->camera_.width > 0 ? self->camera_.width : 1920u);
    cmd.clip_rect[3]     = static_cast<float>(self->camera_.height > 0 ? self->camera_.height : 1080u);
    cmd.border_rgba8     = rect->border_rgba8;
    cmd.border_width_px  = rect->border_px;
    cmd.corner_radius_px = rect->corner_radius_px;
    const uint32_t eid = (self->active_entity_override_ != 0u) ? self->active_entity_override_ : rect->elem_id;
    std::memcpy(&cmd.extra[2], &eid, sizeof(uint32_t));
    self->ui_cmds_.push_back(cmd);
    const uint64_t cause_ev = self->active_cause_event_id_;
    const uint64_t cause_tk = (cause_ev != 0u) ? self->active_cause_tick_ : 0u;
    self->ui_causal_.push_back(CausalMeta{eid, cause_ev, cause_tk, "ui_overlay"});
    return AE_V3_OK;
}

int T1FrameRecorder::cb_push_2d_image(void* ctx, const AeFrame2DImageV3* img) {
    if (!ctx || !img) return AE_V3_ERR_INVALID_ARG;
    auto* self = static_cast<T1FrameRecorder*>(ctx);
    T1UiDrawCmdGpu cmd{};
    cmd.kind         = T1_UI_CMD_IMAGE;
    cmd.flags        = img->flags;
    cmd.texture_id   = img->image_id;
    cmd.color_rgba8  = img->tint_rgba8;
    cmd.rect[0]      = img->x;
    cmd.rect[1]      = img->y;
    cmd.rect[2]      = img->w;
    cmd.rect[3]      = img->h;
    cmd.clip_rect[0] = 0.0f;
    cmd.clip_rect[1] = 0.0f;
    cmd.clip_rect[2] = static_cast<float>(self->camera_.width > 0 ? self->camera_.width : 1920u);
    cmd.clip_rect[3] = static_cast<float>(self->camera_.height > 0 ? self->camera_.height : 1080u);
    cmd.uv_rect[0]   = img->uv_min[0];
    cmd.uv_rect[1]   = img->uv_min[1];
    cmd.uv_rect[2]   = img->uv_max[0] - img->uv_min[0];
    cmd.uv_rect[3]   = img->uv_max[1] - img->uv_min[1];
    const uint32_t eid = (self->active_entity_override_ != 0u) ? self->active_entity_override_ : img->elem_id;
    std::memcpy(&cmd.extra[2], &eid, sizeof(uint32_t));
    self->ui_cmds_.push_back(cmd);
    const uint64_t per_draw_cause = ae_frame_2d_image_get_cause(img);
    const uint64_t cause_ev = (per_draw_cause != 0u) ? per_draw_cause : self->active_cause_event_id_;
    const uint64_t cause_tk = (per_draw_cause != 0u)
        ? ((per_draw_cause >> 32) != 0u ? (per_draw_cause >> 32) : self->active_cause_tick_)
        : (cause_ev != 0u ? self->active_cause_tick_ : 0u);
    self->ui_causal_.push_back(CausalMeta{eid, cause_ev, cause_tk, "ui_overlay"});
    return AE_V3_OK;
}

int T1FrameRecorder::cb_push_2d_text_utf8(void* ctx, const AeFrame2DTextV3* desc, const char* utf8_bytes) {
    if (!ctx || !desc || !utf8_bytes) return AE_V3_ERR_INVALID_ARG;
    auto* self = static_cast<T1FrameRecorder*>(ctx);
    const size_t before = self->ui_cmds_.size();
    if (self->text_expander_) {
        self->text_expander_(*desc, utf8_bytes, self->ui_cmds_);
    }
    const uint32_t eid = (self->active_entity_override_ != 0u) ? self->active_entity_override_ : desc->elem_id;
    const uint64_t per_draw_cause = ae_frame_2d_text_get_cause(desc);
    const uint64_t cause_ev = (per_draw_cause != 0u) ? per_draw_cause : self->active_cause_event_id_;
    const uint64_t cause_tk = (per_draw_cause != 0u)
        ? ((per_draw_cause >> 32) != 0u ? (per_draw_cause >> 32) : self->active_cause_tick_)
        : (cause_ev != 0u ? self->active_cause_tick_ : 0u);
    for (size_t i = before; i < self->ui_cmds_.size(); ++i) {
        std::memcpy(&self->ui_cmds_[i].extra[2], &eid, sizeof(uint32_t));
        self->ui_causal_.push_back(CausalMeta{eid, cause_ev, cause_tk, "ui_overlay"});
    }
    return AE_V3_OK;
}

void T1FrameRecorder::push_ui_cmd(const T1UiDrawCmdGpu& cmd) {
    T1UiDrawCmdGpu copy = cmd;
    uint32_t eid = active_entity_override_;
    if (eid == 0u) {
        std::memcpy(&eid, &copy.extra[2], sizeof(uint32_t));
    } else {
        std::memcpy(&copy.extra[2], &eid, sizeof(uint32_t));
    }
    ui_cmds_.push_back(copy);
    ui_causal_.push_back(CausalMeta{eid, active_cause_event_id_, active_cause_tick_, "ui_overlay"});
}

void T1FrameRecorder::push_ui_cmd(const T1UiDrawCmdGpu& cmd, const CausalMeta& meta) {
    T1UiDrawCmdGpu copy = cmd;
    const uint32_t eid = meta.entity_id;
    std::memcpy(&copy.extra[2], &eid, sizeof(uint32_t));
    ui_cmds_.push_back(copy);
    CausalMeta m = meta;
    if (m.pass_name.empty()) m.pass_name = "ui_overlay";
    ui_causal_.push_back(std::move(m));
}

void T1FrameRecorder::set_causal_context(uint64_t cause_event_id, uint64_t cause_tick, uint32_t entity_id_override) {
    active_cause_event_id_  = cause_event_id;
    active_cause_tick_      = cause_tick;
    active_entity_override_ = entity_id_override;
}

void T1FrameRecorder::clear_causal_context() {
    active_cause_event_id_  = 0u;
    active_cause_tick_      = 0u;
    active_entity_override_ = 0u;
}

void T1FrameRecorder::set_instance_causal(size_t inst_index, uint32_t entity_id, uint64_t cause_event_id, uint64_t cause_tick) {
    if (inst_index >= inst_causal_.size()) return;
    inst_causal_[inst_index].entity_id      = entity_id;
    inst_causal_[inst_index].cause_event_id = cause_event_id;
    inst_causal_[inst_index].cause_tick     = cause_tick;
}

void T1FrameRecorder::set_ui_cmd_causal(size_t ui_index, uint32_t entity_id, uint64_t cause_event_id, uint64_t cause_tick) {
    if (ui_index >= ui_causal_.size()) return;
    ui_causal_[ui_index].entity_id      = entity_id;
    ui_causal_[ui_index].cause_event_id = cause_event_id;
    ui_causal_[ui_index].cause_tick     = cause_tick;
    if (ui_index < ui_cmds_.size()) {
        std::memcpy(&ui_cmds_[ui_index].extra[2], &entity_id, sizeof(uint32_t));
    }
}

void T1FrameRecorder::bind_ui_elem_causal(uint32_t elem_id, uint32_t entity_id, uint64_t cause_event_id, uint64_t cause_tick) {
    for (auto& b : ui_elem_causal_bindings_) {
        if (b.elem_id == elem_id && b.ui_cmd_index == T1_INVALID_INDEX) {
            b.entity_id      = entity_id;
            b.cause_event_id = cause_event_id;
            b.cause_tick     = cause_tick;
            return;
        }
    }
    UiElemCausalBinding b{};
    b.elem_id        = elem_id;
    b.ui_cmd_index   = T1_INVALID_INDEX;
    b.entity_id      = entity_id;
    b.cause_event_id = cause_event_id;
    b.cause_tick     = cause_tick;
    ui_elem_causal_bindings_.push_back(b);
}

void T1FrameRecorder::bind_ui_cmd_causal_slot(uint32_t ui_cmd_index, uint32_t entity_id, uint64_t cause_event_id, uint64_t cause_tick) {
    for (auto& b : ui_elem_causal_bindings_) {
        if (b.ui_cmd_index == ui_cmd_index) {
            b.entity_id      = entity_id;
            b.cause_event_id = cause_event_id;
            b.cause_tick     = cause_tick;
            return;
        }
    }
    UiElemCausalBinding b{};
    b.elem_id        = T1_INVALID_INDEX;
    b.ui_cmd_index   = ui_cmd_index;
    b.entity_id      = entity_id;
    b.cause_event_id = cause_event_id;
    b.cause_tick     = cause_tick;
    ui_elem_causal_bindings_.push_back(b);
}

void T1FrameRecorder::push_2d_rect_with_causal(const AeFrame2DRectV3& rect, uint32_t entity_id,
                                               uint64_t cause_event_id, uint64_t cause_tick) {
    const size_t idx = ui_cmds_.size();
    (void)cb_push_2d_rect(this, &rect);
    if (idx < ui_causal_.size()) {
        set_ui_cmd_causal(idx, entity_id, cause_event_id, cause_tick);
    }
}

void T1FrameRecorder::push_2d_image_with_causal(const AeFrame2DImageV3& img, uint32_t entity_id,
                                                uint64_t cause_event_id, uint64_t cause_tick) {
    const size_t idx = ui_cmds_.size();
    (void)cb_push_2d_image(this, &img);
    if (idx < ui_causal_.size()) {
        set_ui_cmd_causal(idx, entity_id, cause_event_id, cause_tick);
    }
}

int T1FrameRecorder::cb_push_audio_event(void* ctx, const AeAudioEventV3* ev) {
    if (!ctx || !ev) return AE_V3_ERR_INVALID_ARG;
    auto* self = static_cast<T1FrameRecorder*>(ctx);
    self->audio_events_.push_back(*ev);
    return AE_V3_OK;
}

// =========================================================================
// T1Renderer
// =========================================================================
T1Renderer::T1Renderer() = default;
T1Renderer::~T1Renderer() {
    shutdown();
}

void T1Renderer::compute_camera_matrices_ext(const AeFrameCameraV3& cam,
                                             const T1CameraProjection& proj,
                                             float out_view[16], float out_proj[16],
                                             float out_vp[16], float out_inv_vp[16],
                                             float jitter_ndc_x, float jitter_ndc_y) {
    const Vec3 eye{cam.position[0], cam.position[1], cam.position[2]};
    const Vec3 tgt{cam.target[0], cam.target[1], cam.target[2]};
    const Vec3 up{cam.up[0], cam.up[1], cam.up[2]};
    const float fov_rad = cam.fov_y_deg * (kPi / 180.0f);
    const float aspect  = (cam.aspect > 1e-4f) ? cam.aspect : (16.0f / 9.0f);
    const float zn      = std::max(cam.z_near, 0.01f);
    const float zf      = std::max(cam.z_far, zn + 1.0f);

    const Mat4 V = mat4_look_at(eye, tgt, up);
    Mat4 P{};
    if (proj.is_ortho) {
        const float half_h = std::max(proj.ortho_half_height, 0.05f);
        const float half_w = half_h * aspect;
        P = mat4_ortho_vk_revz(-half_w, half_w, -half_h, half_h, zn, zf);
        P.m[12] += jitter_ndc_x;
        P.m[13] += jitter_ndc_y;
    } else {
        P = mat4_perspective_vk_revz(fov_rad, aspect, zn, zf);
        // In Vulkan right-handed clip space, clip.w = -view.z, so subtracting jitter from column 2 shifts NDC by +jitter
        P.m[8] -= jitter_ndc_x;
        P.m[9] -= jitter_ndc_y;
    }
    const Mat4 VP = mat4_mul(P, V);

    std::memcpy(out_view, V.m, sizeof(float) * 16);
    std::memcpy(out_proj, P.m, sizeof(float) * 16);
    std::memcpy(out_vp,   VP.m, sizeof(float) * 16);
    invert_mat4_f64(VP.m, out_inv_vp);
}

void T1Renderer::compute_camera_matrices(const AeFrameCameraV3& cam,
                                         float out_view[16], float out_proj[16],
                                         float out_vp[16], float out_inv_vp[16],
                                         float jitter_ndc_x, float jitter_ndc_y) {
    compute_camera_matrices_ext(cam, T1CameraProjection{}, out_view, out_proj, out_vp, out_inv_vp,
                                jitter_ndc_x, jitter_ndc_y);
}

void T1Renderer::compute_csm_matrices(const AeFrameCameraV3& cam, const T1CameraProjection& proj,
                                      const float sun_dir[3],
                                      const float splits[3], float out_csm_vp[3][16]) const {
    const Vec3 eye{cam.position[0], cam.position[1], cam.position[2]};
    const Vec3 tgt{cam.target[0], cam.target[1], cam.target[2]};
    const Vec3 up{cam.up[0], cam.up[1], cam.up[2]};
    const Vec3 L = norm3({sun_dir[0], sun_dir[1], sun_dir[2]});
    const Vec3 light_up = (std::fabs(L.y) > 0.95f) ? Vec3{0.0f, 0.0f, 1.0f} : Vec3{0.0f, 1.0f, 0.0f};

    const Mat4 cam_view = mat4_look_at(eye, tgt, up);
    const float fov_rad = cam.fov_y_deg * (kPi / 180.0f);
    const float aspect  = (cam.aspect > 1e-4f) ? cam.aspect : (16.0f / 9.0f);
    const float zn0     = std::max(cam.z_near, 0.05f);

    const float c_near[3] = {zn0, splits[0], splits[1]};
    const float c_far[3]  = {splits[0], splits[1], splits[2]};

    for (uint32_t c = 0; c < T1_MAX_CSM_CASCADES; ++c) {
        // Compute 8 world-space frustum corners of cascade slice [c_near[c], c_far[c]]
        const float cf = std::max(c_far[c], c_near[c] + 1.0f);
        Mat4 slice_p{};
        if (proj.is_ortho) {
            const float half_h = std::max(proj.ortho_half_height, 0.05f);
            const float half_w = half_h * aspect;
            slice_p = mat4_ortho_vk_revz(-half_w, half_w, -half_h, half_h, c_near[c], cf);
        } else {
            slice_p = mat4_perspective_vk_revz(fov_rad, aspect, c_near[c], cf);
        }
        const Mat4 slice_vp = mat4_mul(slice_p, cam_view);
        Mat4 inv_slice_vp{};
        invert_mat4_f64(slice_vp.m, inv_slice_vp.m);

        Vec3 corners[8];
        Vec3 center{0.0f, 0.0f, 0.0f};
        int idx = 0;
        for (int iz = 0; iz < 2; ++iz) {
            const float nz = (iz == 0) ? 1.0f : 0.0f; // Reversed-Z: 1=near, 0=far
            for (int iy = 0; iy < 2; ++iy) {
                const float ny = (iy == 0) ? -1.0f : 1.0f;
                for (int ix = 0; ix < 2; ++ix) {
                    const float nx = (ix == 0) ? -1.0f : 1.0f;
                    corners[idx] = mat4_transform_pt(inv_slice_vp, {nx, ny, nz});
                    center = center + corners[idx];
                    ++idx;
                }
            }
        }
        center = center * (1.0f / 8.0f);

        float radius = 0.0f;
        for (int i = 0; i < 8; ++i) {
            radius = std::max(radius, len3(corners[i] - center));
        }
        radius = std::ceil(radius * 16.0f) / 16.0f;
        radius = std::max(radius, 2.0f);

        // Snap light-space center to shadow texel grid for deterministic stability
        const float back_dist = radius + 28.0f;
        const Mat4 raw_lv = mat4_look_at(center + L * back_dist, center, light_up);
        const float texel_world = (2.0f * radius) / static_cast<float>(std::max(cfg_.csm_resolution, 256u));
        Vec3 c_ls = mat4_transform_pt(raw_lv, center);
        c_ls.x = std::floor(c_ls.x / texel_world) * texel_world;
        c_ls.y = std::floor(c_ls.y / texel_world) * texel_world;
        Mat4 inv_lv{};
        invert_mat4_f64(raw_lv.m, inv_lv.m);
        const Vec3 snapped_center = mat4_transform_pt(inv_lv, c_ls);

        const Mat4 lv = mat4_look_at(snapped_center + L * back_dist, snapped_center, light_up);
        const Mat4 lp = mat4_ortho_vk(-radius, radius, -radius, radius, 0.1f, back_dist + radius + 20.0f);
        const Mat4 lvp = mat4_mul(lp, lv);
        std::memcpy(out_csm_vp[c], lvp.m, sizeof(float) * 16);
    }
}

void T1Renderer::build_local_shadow_table(
    const AeFrameCameraV3& cam,
    const float cam_frustum[6][4],
    const T1LightGpu* lights,
    uint32_t light_count,
    bool local_shadows_enabled,
    T1LocalShadowTableGpu& out_table,
    uint32_t* out_overflow_count) const {

    if (out_overflow_count) *out_overflow_count = 0u;
    const uint32_t atlas_res     = std::max(cfg_.local_shadow_atlas_res, 512u);
    const uint32_t base_tile_res = std::clamp(cfg_.local_shadow_tile_res, 128u, atlas_res);
    const uint32_t base_grid     = std::max(1u, atlas_res / base_tile_res);
    const uint32_t max_views     = std::min({cfg_.max_local_shadow_views, base_grid * base_grid, T1_LOCAL_SHADOW_MAX_VIEWS});

    out_table.header[0] = 0u;
    out_table.header[1] = 0u;
    out_table.header[2] = base_tile_res;
    out_table.header[3] = atlas_res;
    for (uint32_t i = 0u; i < T1_MAX_LIGHTS; ++i) {
        out_table.light_shadow_map[i] = 0x0000FFFFu;
    }
    if (!local_shadows_enabled || !lights || light_count == 0u || max_views == 0u) {
        return;
    }

    struct Candidate {
        uint32_t light_idx;
        uint32_t view_need;
        float    score;
    };
    std::vector<Candidate> cands;
    cands.reserve(std::min(light_count, 256u));

    const Vec3 cam_p{cam.position[0], cam.position[1], cam.position[2]};
    const uint32_t lc = std::min(light_count, T1_MAX_LIGHTS);
    for (uint32_t i = 0u; i < lc; ++i) {
        const T1LightGpu& L = lights[i];
        if (L.light_type != 1u && L.light_type != 2u) continue;
        if ((L.flags & T1_LIGHT_FLAG_NO_SHADOW) != 0u) continue;
        const float intensity = L.color_intensity[3];
        const float range     = L.dir_range[3];
        if (!(intensity > 1e-4f) || !(range > 0.05f)) continue;

        const Vec3 lp{L.pos_radius[0], L.pos_radius[1], L.pos_radius[2]};
        const uint32_t shape = (L.flags & T1_LIGHT_FLAG_AREA_SHAPE_MASK) >> T1_LIGHT_FLAG_AREA_SHAPE_SHIFT;
        float cull_r = range;
        if (shape == 2u || shape == 3u) {
            const float w = std::max(L.area_tangent_len[3], 0.0f);
            const float h = (shape == 3u) ? std::max(L.area_dims[0], 0.0f) : 0.0f;
            cull_r += 0.5f * std::sqrt(w * w + h * h);
        }
        if (!sphere_in_frustum_cpu(cam_frustum, lp, cull_r)) continue;

        const float luma = std::max(0.01f,
            0.2126f * std::max(L.color_intensity[0], 0.0f) +
            0.7152f * std::max(L.color_intensity[1], 0.0f) +
            0.0722f * std::max(L.color_intensity[2], 0.0f));
        const Vec3 d = lp - cam_p;
        const float dist_sq = d.x * d.x + d.y * d.y + d.z * d.z;
        const float score = (luma * intensity * range) / (1.0f + dist_sq * 0.02f);
        const uint32_t vneed = (L.light_type == 1u) ? 6u : 1u;
        cands.push_back(Candidate{i, vneed, score});
    }

    std::sort(cands.begin(), cands.end(), [](const Candidate& a, const Candidate& b) {
        if (a.score != b.score) return a.score > b.score;
        return a.light_idx < b.light_idx;
    });

    // Adaptive shadow atlas tile sizing: promote to 1024x1024 (4x4 grid) when <= 16 views are active
    // inside a 4096x4096 atlas (4x higher texel density with zero extra VRAM), seamlessly falling back
    // to 512x512 (8x8 grid) for 17..64 active views.
    uint32_t planned_views = 0u;
    uint32_t planned_lights = 0u;
    for (const auto& c : cands) {
        if (planned_lights >= T1_LOCAL_SHADOW_MAX_LIGHTS) break;
        if (planned_views + c.view_need > max_views) continue;
        planned_views += c.view_need;
        ++planned_lights;
    }
    uint32_t grid = base_grid;
    uint32_t eff_tile_res = base_tile_res;
    if (planned_views > 0u && planned_views <= 16u && base_grid >= 8u && (atlas_res % 4u) == 0u) {
        grid = 4u;
        eff_tile_res = atlas_res / 4u;
    }
    const uint32_t eff_max_views = std::min({max_views, grid * grid, T1_LOCAL_SHADOW_MAX_VIEWS});
    out_table.header[2] = eff_tile_res;

    static constexpr Vec3 kCubeDir[6] = {
        { 1.0f,  0.0f,  0.0f},
        {-1.0f,  0.0f,  0.0f},
        { 0.0f,  1.0f,  0.0f},
        { 0.0f, -1.0f,  0.0f},
        { 0.0f,  0.0f,  1.0f},
        { 0.0f,  0.0f, -1.0f},
    };
    static constexpr Vec3 kCubeUp[6] = {
        {0.0f, 1.0f,  0.0f},
        {0.0f, 1.0f,  0.0f},
        {0.0f, 0.0f, -1.0f},
        {0.0f, 0.0f,  1.0f},
        {0.0f, 1.0f,  0.0f},
        {0.0f, 1.0f,  0.0f},
    };

    const float inv_g = 1.0f / static_cast<float>(grid);
    const float inv_atlas = 1.0f / static_cast<float>(atlas_res);
    uint32_t used_views     = 0u;
    uint32_t used_lights    = 0u;
    uint32_t overflow_cands = 0u;

    for (const auto& c : cands) {
        if (used_lights >= T1_LOCAL_SHADOW_MAX_LIGHTS) {
            ++overflow_cands;
            continue;
        }
        if (used_views + c.view_need > eff_max_views) {
            ++overflow_cands;
            continue;
        }

        const T1LightGpu& L = lights[c.light_idx];
        const Vec3 lp{L.pos_radius[0], L.pos_radius[1], L.pos_radius[2]};
        const float range       = std::max(L.dir_range[3], 0.1f);
        const float custom_near = L.area_dims[1];
        const float max_def_near = std::max(0.002f, range * 0.05f);
        const float z_near = (custom_near > 0.0f)
            ? std::clamp(custom_near, 0.001f, std::max(0.002f, range * 0.5f))
            : std::clamp(0.01f, 0.002f, max_def_near);
        const float z_far  = std::max(range, z_near + 0.5f);

        const uint32_t first_view = used_views;
        out_table.light_shadow_map[c.light_idx] = (c.view_need << 16u) | (first_view & 0xFFFFu);

        T1LocalShadowLightGpu& sl = out_table.shadow_lights[used_lights++];
        sl.pos_range[0] = lp.x;
        sl.pos_range[1] = lp.y;
        sl.pos_range[2] = lp.z;
        sl.pos_range[3] = range;
        sl.first_view   = first_view;
        sl.view_count   = c.view_need;
        sl.light_index  = c.light_idx;
        sl.pad0         = L.light_type;

        if (L.light_type == 1u) {
            const float fov = kPi * 0.5f;
            const Mat4 P = mat4_perspective_vk_stdz(fov, 1.0f, z_near, z_far);
            for (uint32_t f = 0u; f < 6u; ++f) {
                const uint32_t v = used_views++;
                const uint32_t col = v % grid;
                const uint32_t row = v / grid;
                const Mat4 V  = mat4_look_at(lp, lp + kCubeDir[f], kCubeUp[f]);
                const Mat4 VP = mat4_mul(P, V);

                T1LocalShadowViewGpu& sv = out_table.views[v];
                std::memcpy(sv.view_proj, VP.m, sizeof(float) * 16);
                extract_frustum_planes_stdz(sv.view_proj, sv.frustum);
                sv.atlas_uv_rect[0] = static_cast<float>(col) * inv_g;
                sv.atlas_uv_rect[1] = static_cast<float>(row) * inv_g;
                sv.atlas_uv_rect[2] = inv_g;
                sv.atlas_uv_rect[3] = inv_g;
                sv.ndc_scale_bias[0] = inv_g;
                sv.ndc_scale_bias[1] = inv_g;
                sv.ndc_scale_bias[2] = (2.0f * static_cast<float>(col) + 1.0f) * inv_g - 1.0f;
                sv.ndc_scale_bias[3] = (2.0f * static_cast<float>(row) + 1.0f) * inv_g - 1.0f;
                sv.depth_params[0]   = z_near;
                sv.depth_params[1]   = z_far;
                sv.depth_params[2]   = inv_atlas;
                sv.depth_params[3]   = 1.0f; // tan(45 deg)
            }
        } else {
            Vec3 sdir{L.dir_range[0], L.dir_range[1], L.dir_range[2]};
            if (len3(sdir) < 1e-5f) sdir = {0.0f, -1.0f, 0.0f};
            else sdir = norm3(sdir);
            const Vec3 up = (std::fabs(sdir.y) > 0.95f) ? Vec3{0.0f, 0.0f, 1.0f} : Vec3{0.0f, 1.0f, 0.0f};
            const float cos_outer  = std::clamp(L.cos_outer, -0.98f, 0.995f);
            const float half_angle = std::acos(cos_outer);
            const float fov        = std::clamp(2.0f * half_angle + 0.04f, 0.10f, kPi * 0.88f);
            const float tan_hf     = std::tan(fov * 0.5f);

            const Mat4 V  = mat4_look_at(lp, lp + sdir, up);
            const Mat4 P  = mat4_perspective_vk_stdz(fov, 1.0f, z_near, z_far);
            const Mat4 VP = mat4_mul(P, V);

            const uint32_t v = used_views++;
            const uint32_t col = v % grid;
            const uint32_t row = v / grid;
            T1LocalShadowViewGpu& sv = out_table.views[v];
            std::memcpy(sv.view_proj, VP.m, sizeof(float) * 16);
            extract_frustum_planes_stdz(sv.view_proj, sv.frustum);
            sv.atlas_uv_rect[0] = static_cast<float>(col) * inv_g;
            sv.atlas_uv_rect[1] = static_cast<float>(row) * inv_g;
            sv.atlas_uv_rect[2] = inv_g;
            sv.atlas_uv_rect[3] = inv_g;
            sv.ndc_scale_bias[0] = inv_g;
            sv.ndc_scale_bias[1] = inv_g;
            sv.ndc_scale_bias[2] = (2.0f * static_cast<float>(col) + 1.0f) * inv_g - 1.0f;
            sv.ndc_scale_bias[3] = (2.0f * static_cast<float>(row) + 1.0f) * inv_g - 1.0f;
            sv.depth_params[0]   = z_near;
            sv.depth_params[1]   = z_far;
            sv.depth_params[2]   = inv_atlas;
            sv.depth_params[3]   = tan_hf;
        }
    }

    out_table.header[0] = used_views;
    out_table.header[1] = used_lights;
    if (out_overflow_count) *out_overflow_count = overflow_cands;
}

bool T1Renderer::init(T1VulkanDevice& dev, const T1RendererConfig& cfg, std::string& out_error) {
    if (initialized_) return true;
    dev_ = &dev;
    cfg_ = cfg;
    aa_mode_ = cfg.aa_mode;
    t1_taa_hist_valid_ = false;
    if (cfg_.shader_spv_dir.empty()) {
#ifdef AE_SHADER_SPV_DIR
        cfg_.shader_spv_dir = AE_SHADER_SPV_DIR;
#else
        cfg_.shader_spv_dir = "spv";
#endif
    }

    cfg_.max_instances      = std::clamp(cfg_.max_instances, 1u, T1_MAX_GPU_INSTANCES);
    cfg_.max_meshes         = std::clamp(cfg_.max_meshes, 1u, T1_MAX_GPU_MESHES);
    out_w_                  = (cfg_.output_width > 0u)  ? cfg_.output_width  : cfg_.width;
    out_h_                  = (cfg_.output_height > 0u) ? cfg_.output_height : cfg_.height;
    half_w_                 = (cfg_.width + 1u) / 2u;
    half_h_                 = (cfg_.height + 1u) / 2u;
    ui_tiles_x_             = (out_w_ + T1_UI_TILE_SIZE - 1u) / T1_UI_TILE_SIZE;
    ui_tiles_y_             = (out_h_ + T1_UI_TILE_SIZE - 1u) / T1_UI_TILE_SIZE;
    active_tier_            = (cfg_.active_tier <= cfg_.max_tier) ? cfg_.active_tier : cfg_.max_tier;
    max_bindless_textures_  = dev_->max_bindless_textures();
    temporal_frame_idx_     = 0u;
    temporal_reset_pending_ = true;
    active_soa_count_       = 0u;

    const bool need_rt = (cfg_.max_tier >= QualityTier::T3);
    const VkBufferUsageFlags rt_extra = need_rt
        ? static_cast<VkBufferUsageFlags>(VK_BUFFER_USAGE_ACCELERATION_STRUCTURE_BUILD_INPUT_READ_ONLY_BIT_KHR)
        : static_cast<VkBufferUsageFlags>(0u);
    const uint32_t prev_skin_cap = std::max(cfg_.max_skin_out_verts, cfg_.max_skin_bind_verts);

    // 1. Allocate unified scene buffers (SINGLE 64B ReifyVertex buffer shared across T1/T2/T3!)
    unified_vbo_ = dev_->create_buffer_ext({
        "t1_unified_vbo",
        static_cast<uint64_t>(cfg_.max_vertices) * sizeof(ReifyVertex),
        BufferUsage::Vertex | BufferUsage::Storage | BufferUsage::TransferDst | BufferUsage::TransferSrc,
        MemoryHint::DeviceLocal
    }, rt_extra, need_rt, 0);
    unified_prev_vbo_ = dev_->create_buffer({
        "t1_unified_prev_vbo",
        static_cast<uint64_t>(prev_skin_cap) * sizeof(ReifyVertex),
        BufferUsage::Storage | BufferUsage::TransferDst | BufferUsage::TransferSrc,
        MemoryHint::DeviceLocal
    }, 0);
    unified_ibo_ = dev_->create_buffer_ext({
        "t1_unified_ibo",
        static_cast<uint64_t>(cfg_.max_indices) * sizeof(uint32_t),
        BufferUsage::Index | BufferUsage::Storage | BufferUsage::TransferDst,
        MemoryHint::DeviceLocal
    }, rt_extra, need_rt, 0);
    skin_bind_buf_ = dev_->create_buffer({
        "t1_skin_bind_verts",
        static_cast<uint64_t>(cfg_.max_skin_bind_verts) * sizeof(T1SkinBindVertex8),
        BufferUsage::Storage | BufferUsage::TransferDst,
        MemoryHint::DeviceLocal
    }, 0);
    morph_delta_cap_      = 1u;
    next_morph_delta_off_ = 0u;
    has_any_morph_mesh_   = false;
    morph_delta_buf_ = dev_->create_buffer({
        "t1_morph_deltas",
        static_cast<uint64_t>(morph_delta_cap_) * sizeof(T1MorphDelta),
        BufferUsage::Storage | BufferUsage::TransferDst | BufferUsage::TransferSrc,
        MemoryHint::DeviceLocal
    }, 0);
    {
        const T1MorphDelta zero_delta{};
        (void)dev_->upload_buffer_async(morph_delta_buf_, &zero_delta, sizeof(zero_delta), 0u);
    }
    material_buf_ = dev_->create_buffer({
        "t1_materials",
        static_cast<uint64_t>(cfg_.max_materials) * sizeof(T1PbrMaterial),
        BufferUsage::Storage | BufferUsage::TransferDst,
        MemoryHint::DeviceLocal
    }, 0);
    surf_program_buf_ = dev_->create_buffer({
        "t1_surf_programs",
        static_cast<uint64_t>(cfg_.max_materials) * sizeof(AeSurfProgram256),
        BufferUsage::Storage | BufferUsage::TransferDst,
        MemoryHint::DeviceLocal
    }, 0);
    custom_mat_params_buf_ = dev_->create_buffer({
        "t1_custom_mat_params",
        static_cast<uint64_t>(cfg_.max_materials) * sizeof(T1CustomUserParamsGpu),
        BufferUsage::Storage,
        MemoryHint::HostShared
    }, 3);
    std::memset(dev_->get_buffer(custom_mat_params_buf_).mapped, 0,
                static_cast<size_t>(cfg_.max_materials) * sizeof(T1CustomUserParamsGpu));
    custom_fs_params_buf_ = dev_->create_buffer({
        "t1_custom_fs_params",
        sizeof(T1CustomUserParamsGpu),
        BufferUsage::Storage,
        MemoryHint::HostShared
    }, 3);
    std::memset(dev_->get_buffer(custom_fs_params_buf_).mapped, 0, sizeof(T1CustomUserParamsGpu));

    // 1B. C10 Persistent GPU-Driven Scene SoA Buffers (48B AeMat3x4 + 32B AeGpuInstanceMeta + 64B AeGpuMeshDesc)
    scene_xforms_ = dev_->create_buffer({
        "c10_scene_xforms",
        static_cast<uint64_t>(cfg_.max_instances) * sizeof(AeMat3x4),
        BufferUsage::Storage | BufferUsage::TransferDst,
        MemoryHint::DeviceLocal
    }, 0);
    scene_prev_xforms_ = dev_->create_buffer({
        "c10_scene_prev_xforms",
        static_cast<uint64_t>(cfg_.max_instances) * sizeof(AeMat3x4),
        BufferUsage::Storage | BufferUsage::TransferDst,
        MemoryHint::DeviceLocal
    }, 0);
    scene_metas_ = dev_->create_buffer({
        "c10_scene_metas",
        static_cast<uint64_t>(cfg_.max_instances) * sizeof(AeGpuInstanceMeta),
        BufferUsage::Storage | BufferUsage::TransferDst,
        MemoryHint::DeviceLocal
    }, 0);
    gpu_mesh_table_ = dev_->create_buffer({
        "c10_gpu_mesh_table",
        static_cast<uint64_t>(cfg_.max_meshes) * sizeof(AeGpuMeshDesc),
        BufferUsage::Storage | BufferUsage::TransferDst,
        MemoryHint::DeviceLocal
    }, 0);
    skin_slot_mesh_map_ = dev_->create_buffer({
        "c10_skin_slot_mesh_map",
        static_cast<uint64_t>(cfg_.max_meshes) * sizeof(uint32_t),
        BufferUsage::Storage | BufferUsage::TransferDst,
        MemoryHint::DeviceLocal
    }, 0);

    // 2. Per-frame dynamic buffers (HostShared + DeviceLocal ring — zero vkDeviceWaitIdle!)
    // curr_bones holds [curr_bones | prev_bones] contiguously so t1_skin_dqs.comp computes exact prev-frame vertices!
    const uint32_t ring_n = dev_->frames_in_flight();
    const uint64_t cluster_bytes =
        static_cast<uint64_t>(8u + T1_CLUSTER_COUNT + T1_CLUSTER_COUNT * T1_CLUSTER_MAX_LIGHTS) * sizeof(uint32_t);
    const uint64_t ui_tile_bytes =
        static_cast<uint64_t>(4u + static_cast<uint64_t>(ui_tiles_x_) * ui_tiles_y_ * (2u + T1_UI_TILE_MAX_CMDS)) * sizeof(uint32_t);
    const uint64_t t3_inst_cap = need_rt ? static_cast<uint64_t>(cfg_.max_instances) : 64ull;
    max_local_shadow_pairs_ = std::max(cfg_.max_instances * 2u, 65536u);

    frame_bufs_.resize(ring_n);
    for (uint32_t i = 0; i < ring_n; ++i) {
        auto& fb = frame_bufs_[i];
        fb.ubo = dev_->create_buffer({"t1_ubo", sizeof(T1FrameUbo), BufferUsage::Uniform | BufferUsage::TransferDst, MemoryHint::HostShared}, 3);
        fb.instances = dev_->create_buffer({
            "t1_instances", t3_inst_cap * sizeof(T1InstanceGpu),
            BufferUsage::Storage, MemoryHint::HostShared
        }, 3);
        fb.indirect_main = dev_->create_buffer({
            "t1_indirect_main", static_cast<uint64_t>(cfg_.max_meshes) * sizeof(VkDrawIndexedIndirectCommand),
            BufferUsage::Indirect | BufferUsage::Storage | BufferUsage::TransferDst, MemoryHint::DeviceLocal
        }, 2);
        fb.indirect_shadow = dev_->create_buffer({
            "t1_indirect_shadow", static_cast<uint64_t>(cfg_.max_meshes) * sizeof(VkDrawIndexedIndirectCommand),
            BufferUsage::Indirect | BufferUsage::Storage | BufferUsage::TransferDst, MemoryHint::DeviceLocal
        }, 2);
        fb.lights = dev_->create_buffer({
            "t1_lights", static_cast<uint64_t>(T1_MAX_LIGHTS) * sizeof(T1LightGpu),
            BufferUsage::Storage | BufferUsage::TransferDst, MemoryHint::DeviceLocal
        }, 2);
        fb.curr_bones = dev_->create_buffer({
            "t1_curr_bones", static_cast<uint64_t>(cfg_.max_bones_total) * 2u * sizeof(T1DualQuat),
            BufferUsage::Storage | BufferUsage::TransferDst, MemoryHint::HostShared
        }, 3);
        fb.prev_bones = dev_->create_buffer({
            "t1_prev_bones", static_cast<uint64_t>(cfg_.max_bones_total) * sizeof(T1DualQuat),
            BufferUsage::Storage, MemoryHint::HostShared
        }, 3);
        fb.ui_cmds = dev_->create_buffer({
            "t1_ui_cmds", static_cast<uint64_t>(cfg_.max_ui_cmds) * sizeof(T1UiDrawCmdGpu),
            BufferUsage::Storage | BufferUsage::TransferDst, MemoryHint::DeviceLocal
        }, 2);
        fb.diag_stats = dev_->create_buffer({
            "t1_diag_stats", sizeof(T1DiagStatsGpu),
            BufferUsage::Storage, MemoryHint::HostShared
        }, 3);

        // C10 Per-Frame GPU-Driven Buffers
        fb.delta_indices = dev_->create_buffer({
            "c10_delta_indices", static_cast<uint64_t>(cfg_.max_instances) * sizeof(uint32_t),
            BufferUsage::Storage | BufferUsage::TransferDst, MemoryHint::DeviceLocal
        }, 2);
        fb.delta_xforms = dev_->create_buffer({
            "c10_delta_xforms", static_cast<uint64_t>(cfg_.max_instances) * sizeof(AeMat3x4),
            BufferUsage::Storage | BufferUsage::TransferDst, MemoryHint::DeviceLocal
        }, 2);
        fb.delta_prev_xforms = dev_->create_buffer({
            "c10_delta_prev_xforms", static_cast<uint64_t>(cfg_.max_instances) * sizeof(AeMat3x4),
            BufferUsage::Storage | BufferUsage::TransferDst, MemoryHint::DeviceLocal
        }, 2);
        fb.delta_metas = dev_->create_buffer({
            "c10_delta_metas", static_cast<uint64_t>(cfg_.max_instances) * sizeof(AeGpuInstanceMeta),
            BufferUsage::Storage | BufferUsage::TransferDst, MemoryHint::DeviceLocal
        }, 2);
        fb.cull_ubo = dev_->create_buffer({
            "c10_cull_ubo", sizeof(AeGpuCullUbo),
            BufferUsage::Uniform | BufferUsage::TransferDst, MemoryHint::HostShared
        }, 3);
        fb.cull_stats = dev_->create_buffer({
            "c10_cull_stats", sizeof(AeGpuCullStats),
            BufferUsage::Storage | BufferUsage::TransferDst, MemoryHint::HostShared
        }, 3);
        fb.vis_masks = dev_->create_buffer({
            "c10_vis_masks", static_cast<uint64_t>(cfg_.max_instances) * sizeof(uint32_t),
            BufferUsage::Storage, MemoryHint::DeviceLocal
        }, 2);
        fb.mesh_buckets = dev_->create_buffer({
            "c10_mesh_buckets", static_cast<uint64_t>(cfg_.max_meshes) * 4u * sizeof(uint32_t),
            BufferUsage::Storage | BufferUsage::TransferDst, MemoryHint::DeviceLocal
        }, 2);
        fb.cull_control = dev_->create_buffer({
            "c10_cull_control", 64u,
            BufferUsage::Indirect | BufferUsage::Storage | BufferUsage::TransferDst, MemoryHint::DeviceLocal
        }, 2);
        fb.visible_main_indices = dev_->create_buffer({
            "c10_vis_main_idx", static_cast<uint64_t>(cfg_.max_instances) * sizeof(uint32_t),
            BufferUsage::Storage, MemoryHint::DeviceLocal
        }, 2);
        fb.visible_shadow_indices = dev_->create_buffer({
            "c10_vis_shadow_idx", static_cast<uint64_t>(cfg_.max_instances) * sizeof(uint32_t),
            BufferUsage::Storage, MemoryHint::DeviceLocal
        }, 2);
        fb.skin_slot_pose = dev_->create_buffer({
            "c10_skin_slot_pose", static_cast<uint64_t>(cfg_.max_meshes) * sizeof(uint32_t),
            BufferUsage::Storage | BufferUsage::TransferDst, MemoryHint::DeviceLocal
        }, 2);
        fb.skin_jobs = dev_->create_buffer({
            "c10_skin_jobs", static_cast<uint64_t>(cfg_.max_meshes) * sizeof(AeGpuSkinJob),
            BufferUsage::Storage, MemoryHint::DeviceLocal
        }, 2);
        fb.skin_morph_meta = dev_->create_buffer({
            "c10_skin_morph_meta", static_cast<uint64_t>(cfg_.max_meshes) * sizeof(T1SkinMorphMetaGpu),
            BufferUsage::Storage | BufferUsage::TransferDst, MemoryHint::HostShared
        }, 3);
        std::memset(dev_->get_buffer(fb.skin_morph_meta).mapped, 0,
                    static_cast<size_t>(cfg_.max_meshes) * sizeof(T1SkinMorphMetaGpu));
        fb.morph_weights = dev_->create_buffer({
            "c10_morph_weights", static_cast<uint64_t>(morph_weights_cap_) * sizeof(float),
            BufferUsage::Storage | BufferUsage::TransferDst, MemoryHint::HostShared
        }, 3);
        std::memset(dev_->get_buffer(fb.morph_weights).mapped, 0,
                    static_cast<size_t>(morph_weights_cap_) * sizeof(float));
        fb.cluster_grid = dev_->create_buffer({
            "c10_cluster_grid", cluster_bytes,
            BufferUsage::Storage, MemoryHint::DeviceLocal
        }, 2);
        fb.ui_tile_buf = dev_->create_buffer({
            "c10_ui_tile_buf", ui_tile_bytes,
            BufferUsage::Storage, MemoryHint::DeviceLocal
        }, 2);

        // Local Light Shadow Atlas (Point + Spot) per-frame GPU buffers
        fb.local_shadow_table = dev_->create_buffer({
            "t1_local_shadow_table", sizeof(T1LocalShadowTableGpu),
            BufferUsage::Storage | BufferUsage::TransferDst, MemoryHint::HostShared
        }, 3);
        fb.local_vis_masks = dev_->create_buffer({
            "t1_local_vis_masks", static_cast<uint64_t>(cfg_.max_instances) * 8u,
            BufferUsage::Storage, MemoryHint::DeviceLocal
        }, 2);
        fb.local_mesh_buckets = dev_->create_buffer({
            "t1_local_mesh_buckets", static_cast<uint64_t>(cfg_.max_meshes) * 8u,
            BufferUsage::Storage | BufferUsage::TransferDst, MemoryHint::DeviceLocal
        }, 2);
        fb.local_indirect = dev_->create_buffer({
            "t1_local_indirect", static_cast<uint64_t>(cfg_.max_meshes) * sizeof(VkDrawIndexedIndirectCommand),
            BufferUsage::Indirect | BufferUsage::Storage | BufferUsage::TransferDst, MemoryHint::DeviceLocal
        }, 2);
        fb.local_control = dev_->create_buffer({
            "t1_local_control", 32u,
            BufferUsage::Indirect | BufferUsage::Storage | BufferUsage::TransferDst, MemoryHint::DeviceLocal
        }, 2);
        fb.local_shadow_pairs = dev_->create_buffer({
            "t1_local_shadow_pairs", static_cast<uint64_t>(max_local_shadow_pairs_) * sizeof(uint32_t),
            BufferUsage::Storage, MemoryHint::DeviceLocal
        }, 2);
    }

    // 3. Pre-allocated on-demand readback buffers (copied ONLY when request_readback == true)
    const uint64_t out_px_count = static_cast<uint64_t>(out_w_) * out_h_;
    const uint64_t ren_px_count = static_cast<uint64_t>(cfg_.width) * cfg_.height;
    rb_color_       = dev_->create_buffer({"t1_rb_color",  out_px_count * 4u, BufferUsage::TransferDst, MemoryHint::Readback}, 3);
    rb_object_id_   = dev_->create_buffer({"t1_rb_objid",  ren_px_count * 4u, BufferUsage::TransferDst, MemoryHint::Readback}, 3);
    rb_depth_       = dev_->create_buffer({"t1_rb_depth",  ren_px_count * 4u, BufferUsage::TransferDst, MemoryHint::Readback}, 3);
    rb_shadow_mask_ = dev_->create_buffer({"t1_rb_shadow", ren_px_count * 4u, BufferUsage::TransferDst, MemoryHint::Readback}, 3);

    // 4. Default 1x1 fallback textures
    const uint8_t white_px[4]  = {255u, 255u, 255u, 255u};
    const uint8_t normal_px[4] = {128u, 128u, 255u, 255u};
    const uint8_t black_px[4]  = {0u, 0u, 0u, 255u};
    default_white_tex_ = dev_->create_texture({"t1_def_white", Format::RGBA8Unorm, 1, 1, 1, 1,
        TextureUsage::Sampled | TextureUsage::TransferDst, MemoryHint::DeviceLocal}, 1, 4);
    (void)dev_->upload_texture_rgba8_async(default_white_tex_, white_px, 1, 1);

    default_normal_tex_ = dev_->create_texture({"t1_def_normal", Format::RGBA8Unorm, 1, 1, 1, 1,
        TextureUsage::Sampled | TextureUsage::TransferDst, MemoryHint::DeviceLocal}, 1, 4);
    (void)dev_->upload_texture_rgba8_async(default_normal_tex_, normal_px, 1, 1);

    default_black_tex_ = dev_->create_texture({"t1_def_black", Format::RGBA8Unorm, 1, 1, 1, 1,
        TextureUsage::Sampled | TextureUsage::TransferDst, MemoryHint::DeviceLocal}, 1, 4);
    (void)dev_->upload_texture_rgba8_async(default_black_tex_, black_px, 1, 1);

    dummy_hdr_storage_tex_ = dev_->create_texture({"t1_dummy_hdr_storage", Format::RGBA16Float, 1, 1, 1, 1,
        TextureUsage::Storage | TextureUsage::Sampled | TextureUsage::TransferDst, MemoryHint::DeviceLocal}, 1, 4);
    {
        VkCommandBuffer scmd = dev_->begin_setup_cmd();
        T1VulkanDevice::cmd_transition_image(
            scmd, dev_->get_texture(dummy_hdr_storage_tex_).img,
            VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_GENERAL,
            VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
            0, VK_ACCESS_SHADER_WRITE_BIT);
        dev_->end_setup_cmd(scmd);
    }

    // Default neutral material at index 0 so empty scenes never read garbage
    T1PbrMaterial neutral_mat{};
    materials_.push_back(neutral_mat);
    (void)dev_->upload_buffer_async(material_buf_, materials_.data(), sizeof(T1PbrMaterial), 0);

    if (!create_targets_and_renderpasses(out_error)) {
        shutdown();
        return false;
    }
    if (!create_descriptors_and_pipelines(out_error)) {
        shutdown();
        return false;
    }
    if (cfg_.max_tier >= QualityTier::T2) {
        if (!init_t2_resources(out_error)) {
            shutdown();
            return false;
        }
    }
    if (cfg_.max_tier >= QualityTier::T3) {
        if (!init_t3_resources(out_error)) {
            shutdown();
            return false;
        }
    }
    if (cfg_.enable_inspect) {
        if (!init_inspect_resources(out_error)) {
            shutdown();
            return false;
        }
    }

    if (!cfg_.shader_src_dir.empty()) {
        shader_src_dir_ = cfg_.shader_src_dir;
    }
    retired_pipelines_ = std::make_unique<ae::shade::DeferredPipelineQueue>();

    // Cache vertex SPIR-V words in memory for sub-15ms T1_RASTER_FRAG hot-swap without disk reads.
    auto read_spv_words = [](const std::string& p, std::vector<uint32_t>& out) {
        out.clear();
        std::ifstream ifs(p, std::ios::binary | std::ios::ate);
        if (!ifs) return;
        const std::streamsize sz = ifs.tellg();
        if (sz <= 0 || (sz % 4) != 0) return;
        out.resize(static_cast<size_t>(sz / 4));
        ifs.seekg(0, std::ios::beg);
        if (!ifs.read(reinterpret_cast<char*>(out.data()), sz)) out.clear();
    };
    read_spv_words(cfg_.shader_spv_dir + "/t1_raster.vert.spv", cached_raster_vert_spv_);
    if (inspect_ready_) {
        read_spv_words(cfg_.shader_spv_dir + "/t1_raster_inspect.vert.spv", cached_raster_vert_inspect_spv_);
    }

    pending_desc_updates_.assign(dev_->frames_in_flight(), {});
    skinned_geom_leases_.clear();
    free_skinned_geom_leases_.clear();
    morph_delta_leases_.clear();
    free_morph_delta_leases_.clear();
    velocity_cut_count_ = 0u;
    instance_prev_generation_.clear();
    initialized_ = true;
    return true;
}

bool T1Renderer::create_targets_and_renderpasses(std::string& out_error) {
    VkDevice vkdev = dev_->device();
    const uint32_t W = cfg_.width;
    const uint32_t H = cfg_.height;
    const uint32_t S = cfg_.csm_resolution;

    const TextureUsage gbuf_extra = (cfg_.max_tier >= QualityTier::T2) ? TextureUsage::Storage : TextureUsage::None;
    rt_albedo_metal_ = dev_->create_texture({"t1_rt_albedo", Format::RGBA8Unorm, W, H, 1, 1,
        TextureUsage::ColorTarget | TextureUsage::Sampled | gbuf_extra, MemoryHint::DeviceLocal}, 1, 1);
    rt_normal_rough_ = dev_->create_texture({"t1_rt_normal", Format::RGBA16Float, W, H, 1, 1,
        TextureUsage::ColorTarget | TextureUsage::Sampled | TextureUsage::TransferSrc | gbuf_extra, MemoryHint::DeviceLocal}, 1, 1);
    rt_emissive_ao_  = dev_->create_texture({"t1_rt_emissive", Format::RGBA16Float, W, H, 1, 1,
        TextureUsage::ColorTarget | TextureUsage::Sampled | gbuf_extra, MemoryHint::DeviceLocal}, 1, 1);
    rt_object_id_    = dev_->create_texture({"t1_rt_objid", Format::R32Uint, W, H, 1, 1,
        TextureUsage::ColorTarget | TextureUsage::Sampled | TextureUsage::TransferSrc | gbuf_extra, MemoryHint::DeviceLocal}, 1, 1);
    rt_depth_        = dev_->create_texture({"t1_rt_depth", Format::D32Float, W, H, 1, 1,
        TextureUsage::DepthTarget | TextureUsage::Sampled | TextureUsage::TransferSrc, MemoryHint::DeviceLocal}, 1, 1);
    rt_csm_depth_    = dev_->create_texture({"t1_rt_csm", Format::D32Float, S, S, 1, 1,
        TextureUsage::DepthTarget | TextureUsage::Sampled, MemoryHint::DeviceLocal}, T1_MAX_CSM_CASCADES, 2);
    const uint32_t LS_ATLAS = std::max(cfg_.local_shadow_atlas_res, 512u);
    rt_local_shadow_atlas_ = dev_->create_texture({"t1_rt_local_shadow_atlas", Format::D32Float, LS_ATLAS, LS_ATLAS, 1, 1,
        TextureUsage::DepthTarget | TextureUsage::Sampled, MemoryHint::DeviceLocal}, 1, 2);
    rt_color_out_    = dev_->create_texture({"t1_rt_color_out", Format::RGBA8Unorm, out_w_, out_h_, 1, 1,
        TextureUsage::ColorTarget | TextureUsage::Storage | TextureUsage::Sampled | TextureUsage::TransferSrc | TextureUsage::TransferDst,
        MemoryHint::DeviceLocal}, 1, 1);
    rt_shadow_mask_  = dev_->create_texture({"t1_rt_shadow_mask", Format::R32Float, W, H, 1, 1,
        TextureUsage::Storage | TextureUsage::TransferSrc | TextureUsage::TransferDst, MemoryHint::DeviceLocal}, 1, 1);

    // 1. CSM depth-only render pass
    {
        VkAttachmentDescription att{};
        att.format         = VK_FORMAT_D32_SFLOAT;
        att.samples        = VK_SAMPLE_COUNT_1_BIT;
        att.loadOp         = VK_ATTACHMENT_LOAD_OP_CLEAR;
        att.storeOp        = VK_ATTACHMENT_STORE_OP_STORE;
        att.stencilLoadOp  = VK_ATTACHMENT_LOAD_OP_DONT_CARE;
        att.stencilStoreOp = VK_ATTACHMENT_STORE_OP_DONT_CARE;
        att.initialLayout  = VK_IMAGE_LAYOUT_UNDEFINED;
        att.finalLayout    = VK_IMAGE_LAYOUT_DEPTH_STENCIL_READ_ONLY_OPTIMAL;

        VkAttachmentReference dref{0, VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL};
        VkSubpassDescription sp{};
        sp.pipelineBindPoint       = VK_PIPELINE_BIND_POINT_GRAPHICS;
        sp.pDepthStencilAttachment = &dref;

        VkSubpassDependency deps[2]{};
        deps[0].srcSubpass      = VK_SUBPASS_EXTERNAL;
        deps[0].dstSubpass      = 0;
        deps[0].srcStageMask    = VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT;
        deps[0].dstStageMask    = VK_PIPELINE_STAGE_EARLY_FRAGMENT_TESTS_BIT;
        deps[0].srcAccessMask   = VK_ACCESS_SHADER_READ_BIT;
        deps[0].dstAccessMask   = VK_ACCESS_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT;
        deps[0].dependencyFlags = VK_DEPENDENCY_BY_REGION_BIT;

        deps[1].srcSubpass      = 0;
        deps[1].dstSubpass      = VK_SUBPASS_EXTERNAL;
        deps[1].srcStageMask    = VK_PIPELINE_STAGE_LATE_FRAGMENT_TESTS_BIT;
        deps[1].dstStageMask    = VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT;
        deps[1].srcAccessMask   = VK_ACCESS_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT;
        deps[1].dstAccessMask   = VK_ACCESS_SHADER_READ_BIT;
        deps[1].dependencyFlags = VK_DEPENDENCY_BY_REGION_BIT;

        VkRenderPassCreateInfo rpci{};
        rpci.sType           = VK_STRUCTURE_TYPE_RENDER_PASS_CREATE_INFO;
        rpci.attachmentCount = 1;
        rpci.pAttachments    = &att;
        rpci.subpassCount    = 1;
        rpci.pSubpasses      = &sp;
        rpci.dependencyCount = 2;
        rpci.pDependencies   = deps;
        if (vkCreateRenderPass(vkdev, &rpci, nullptr, &rp_csm_) != VK_SUCCESS) {
            out_error = "vkCreateRenderPass(CSM) failed";
            return false;
        }

        const auto& csm_tex = dev_->get_texture(rt_csm_depth_);
        for (uint32_t c = 0; c < T1_MAX_CSM_CASCADES; ++c) {
            VkFramebufferCreateInfo fbci{};
            fbci.sType           = VK_STRUCTURE_TYPE_FRAMEBUFFER_CREATE_INFO;
            fbci.renderPass      = rp_csm_;
            fbci.attachmentCount = 1;
            fbci.pAttachments    = &csm_tex.layer_views[c];
            fbci.width           = S;
            fbci.height          = S;
            fbci.layers          = 1;
            if (vkCreateFramebuffer(vkdev, &fbci, nullptr, &fb_csm_[c]) != VK_SUCCESS) {
                out_error = "vkCreateFramebuffer(CSM) failed";
                return false;
            }
        }
    }

    // 1B. Local Light Shadow Atlas depth-only render pass (single pass for all active Point/Spot tiles)
    {
        VkAttachmentDescription att{};
        att.format         = VK_FORMAT_D32_SFLOAT;
        att.samples        = VK_SAMPLE_COUNT_1_BIT;
        att.loadOp         = VK_ATTACHMENT_LOAD_OP_CLEAR;
        att.storeOp        = VK_ATTACHMENT_STORE_OP_STORE;
        att.stencilLoadOp  = VK_ATTACHMENT_LOAD_OP_DONT_CARE;
        att.stencilStoreOp = VK_ATTACHMENT_STORE_OP_DONT_CARE;
        att.initialLayout  = VK_IMAGE_LAYOUT_UNDEFINED;
        att.finalLayout    = VK_IMAGE_LAYOUT_DEPTH_STENCIL_READ_ONLY_OPTIMAL;

        VkAttachmentReference dref{0, VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL};
        VkSubpassDescription sp{};
        sp.pipelineBindPoint       = VK_PIPELINE_BIND_POINT_GRAPHICS;
        sp.pDepthStencilAttachment = &dref;

        VkSubpassDependency deps[2]{};
        deps[0].srcSubpass      = VK_SUBPASS_EXTERNAL;
        deps[0].dstSubpass      = 0;
        deps[0].srcStageMask    = VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT;
        deps[0].dstStageMask    = VK_PIPELINE_STAGE_EARLY_FRAGMENT_TESTS_BIT;
        deps[0].srcAccessMask   = VK_ACCESS_SHADER_READ_BIT;
        deps[0].dstAccessMask   = VK_ACCESS_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT;
        deps[0].dependencyFlags = VK_DEPENDENCY_BY_REGION_BIT;

        deps[1].srcSubpass      = 0;
        deps[1].dstSubpass      = VK_SUBPASS_EXTERNAL;
        deps[1].srcStageMask    = VK_PIPELINE_STAGE_LATE_FRAGMENT_TESTS_BIT;
        deps[1].dstStageMask    = VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT;
        deps[1].srcAccessMask   = VK_ACCESS_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT;
        deps[1].dstAccessMask   = VK_ACCESS_SHADER_READ_BIT;
        deps[1].dependencyFlags = VK_DEPENDENCY_BY_REGION_BIT;

        VkRenderPassCreateInfo rpci{};
        rpci.sType           = VK_STRUCTURE_TYPE_RENDER_PASS_CREATE_INFO;
        rpci.attachmentCount = 1;
        rpci.pAttachments    = &att;
        rpci.subpassCount    = 1;
        rpci.pSubpasses      = &sp;
        rpci.dependencyCount = 2;
        rpci.pDependencies   = deps;
        if (vkCreateRenderPass(vkdev, &rpci, nullptr, &rp_local_shadow_) != VK_SUCCESS) {
            out_error = "vkCreateRenderPass(LocalShadow) failed";
            return false;
        }

        const auto& ls_tex = dev_->get_texture(rt_local_shadow_atlas_);
        VkFramebufferCreateInfo fbci{};
        fbci.sType           = VK_STRUCTURE_TYPE_FRAMEBUFFER_CREATE_INFO;
        fbci.renderPass      = rp_local_shadow_;
        fbci.attachmentCount = 1;
        fbci.pAttachments    = &ls_tex.view;
        fbci.width           = LS_ATLAS;
        fbci.height          = LS_ATLAS;
        fbci.layers          = 1;
        if (vkCreateFramebuffer(vkdev, &fbci, nullptr, &fb_local_shadow_) != VK_SUCCESS) {
            out_error = "vkCreateFramebuffer(LocalShadow) failed";
            return false;
        }
    }

    // 2. Main G-Buffer + ObjectID + Reversed-Z Depth render pass
    {
        VkAttachmentDescription atts[5]{};
        const VkFormat fmts[5] = {
            VK_FORMAT_R8G8B8A8_UNORM,
            VK_FORMAT_R16G16B16A16_SFLOAT,
            VK_FORMAT_R16G16B16A16_SFLOAT,
            VK_FORMAT_R32_UINT,
            VK_FORMAT_D32_SFLOAT
        };
        for (int i = 0; i < 5; ++i) {
            atts[i].format         = fmts[i];
            atts[i].samples        = VK_SAMPLE_COUNT_1_BIT;
            atts[i].loadOp         = VK_ATTACHMENT_LOAD_OP_CLEAR;
            atts[i].storeOp        = VK_ATTACHMENT_STORE_OP_STORE;
            atts[i].stencilLoadOp  = VK_ATTACHMENT_LOAD_OP_DONT_CARE;
            atts[i].stencilStoreOp = VK_ATTACHMENT_STORE_OP_DONT_CARE;
            atts[i].initialLayout  = VK_IMAGE_LAYOUT_UNDEFINED;
            atts[i].finalLayout    = (i == 4) ? VK_IMAGE_LAYOUT_DEPTH_STENCIL_READ_ONLY_OPTIMAL
                                              : VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
        }

        VkAttachmentReference crefs[4] = {
            {0, VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL},
            {1, VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL},
            {2, VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL},
            {3, VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL},
        };
        VkAttachmentReference dref{4, VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL};

        VkSubpassDescription sp{};
        sp.pipelineBindPoint       = VK_PIPELINE_BIND_POINT_GRAPHICS;
        sp.colorAttachmentCount    = 4;
        sp.pColorAttachments       = crefs;
        sp.pDepthStencilAttachment = &dref;

        VkSubpassDependency deps[2]{};
        deps[0].srcSubpass    = VK_SUBPASS_EXTERNAL;
        deps[0].dstSubpass    = 0;
        deps[0].srcStageMask  = VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_TRANSFER_BIT;
        deps[0].dstStageMask  = VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT | VK_PIPELINE_STAGE_EARLY_FRAGMENT_TESTS_BIT;
        deps[0].srcAccessMask = VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_TRANSFER_READ_BIT;
        deps[0].dstAccessMask = VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT | VK_ACCESS_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT;

        deps[1].srcSubpass    = 0;
        deps[1].dstSubpass    = VK_SUBPASS_EXTERNAL;
        deps[1].srcStageMask  = VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT | VK_PIPELINE_STAGE_LATE_FRAGMENT_TESTS_BIT;
        deps[1].dstStageMask  = VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_TRANSFER_BIT;
        deps[1].srcAccessMask = VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT | VK_ACCESS_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT;
        deps[1].dstAccessMask = VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_TRANSFER_READ_BIT;

        VkRenderPassCreateInfo rpci{};
        rpci.sType           = VK_STRUCTURE_TYPE_RENDER_PASS_CREATE_INFO;
        rpci.attachmentCount = 5;
        rpci.pAttachments    = atts;
        rpci.subpassCount    = 1;
        rpci.pSubpasses      = &sp;
        rpci.dependencyCount = 2;
        rpci.pDependencies   = deps;
        if (vkCreateRenderPass(vkdev, &rpci, nullptr, &rp_gbuf_) != VK_SUCCESS) {
            out_error = "vkCreateRenderPass(GBuf) failed";
            return false;
        }

        // Compatible LOAD_OP_LOAD variant for single-command-buffer multi-tile batched rendering
        for (int i = 0; i < 5; ++i) {
            atts[i].loadOp        = VK_ATTACHMENT_LOAD_OP_LOAD;
            atts[i].initialLayout = (i == 4) ? VK_IMAGE_LAYOUT_DEPTH_STENCIL_READ_ONLY_OPTIMAL
                                             : VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
        }
        if (vkCreateRenderPass(vkdev, &rpci, nullptr, &rp_gbuf_load_) != VK_SUCCESS) {
            out_error = "vkCreateRenderPass(GBufLoad) failed";
            return false;
        }

        VkImageView views[5] = {
            dev_->get_texture(rt_albedo_metal_).view,
            dev_->get_texture(rt_normal_rough_).view,
            dev_->get_texture(rt_emissive_ao_).view,
            dev_->get_texture(rt_object_id_).view,
            dev_->get_texture(rt_depth_).view
        };
        VkFramebufferCreateInfo fbci{};
        fbci.sType           = VK_STRUCTURE_TYPE_FRAMEBUFFER_CREATE_INFO;
        fbci.renderPass      = rp_gbuf_;
        fbci.attachmentCount = 5;
        fbci.pAttachments    = views;
        fbci.width           = W;
        fbci.height          = H;
        fbci.layers          = 1;
        if (vkCreateFramebuffer(vkdev, &fbci, nullptr, &fb_gbuf_) != VK_SUCCESS) {
            out_error = "vkCreateFramebuffer(GBuf) failed";
            return false;
        }
    }
    return true;
}

bool T1Renderer::create_descriptors_and_pipelines(std::string& out_error) {
    VkDevice vkdev = dev_->device();
    const uint32_t ring_n = dev_->frames_in_flight();

    // Descriptor pool sized generously for all ring slots + C10 GPU-driven passes (bindless up to 16,384 textures)
    const bool use_uab = dev_->bindless_update_after_bind_enabled();
    VkDescriptorPoolSize pool_sizes[] = {
        {VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER,         ring_n * 32u},
        {VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,         ring_n * 192u},
        {VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, ring_n * (2u * max_bindless_textures_ + T1_MAX_UI_TEXTURES + 32u)},
        {VK_DESCRIPTOR_TYPE_STORAGE_IMAGE,          ring_n * 24u},
    };
    VkDescriptorPoolCreateInfo dpci{};
    dpci.sType         = VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO;
    dpci.flags         = use_uab ? VkDescriptorPoolCreateFlags(VK_DESCRIPTOR_POOL_CREATE_UPDATE_AFTER_BIND_BIT) : VkDescriptorPoolCreateFlags(0);
    dpci.maxSets       = ring_n * 28u;
    dpci.poolSizeCount = static_cast<uint32_t>(std::size(pool_sizes));
    dpci.pPoolSizes    = pool_sizes;
    if (vkCreateDescriptorPool(vkdev, &dpci, nullptr, &desc_pool_) != VK_SUCCESS) {
        out_error = "vkCreateDescriptorPool failed";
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

    // DSL 0: skin_dqs.comp (Single-Dispatch Visible-Only Pre-Skinning Morph + 8-Bone GPU DQS)
    if (!make_dsl({
            {0, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
            {1, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
            {2, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
            {3, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
            {4, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
            {5, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
            {6, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
            {7, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
            {8, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
        }, dsl_skin_)) { out_error = "dsl_skin failed"; return false; }

    // DSL 1: csm + raster (shared set 0: SoA xforms/metas + visible index buffers + bindless material textures + 256B surf programs)
    if (!make_dsl({
            {0, VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER,         1,                      VK_SHADER_STAGE_VERTEX_BIT | VK_SHADER_STAGE_FRAGMENT_BIT, nullptr},
            {1, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,         1,                      VK_SHADER_STAGE_VERTEX_BIT, nullptr},
            {2, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,         1,                      VK_SHADER_STAGE_FRAGMENT_BIT, nullptr},
            {3, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, max_bindless_textures_, VK_SHADER_STAGE_FRAGMENT_BIT, nullptr},
            {4, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,         1,                      VK_SHADER_STAGE_VERTEX_BIT, nullptr},
            {5, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,         1,                      VK_SHADER_STAGE_VERTEX_BIT, nullptr},
            {6, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,         1,                      VK_SHADER_STAGE_VERTEX_BIT, nullptr},
            {7, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,         1,                      VK_SHADER_STAGE_FRAGMENT_BIT, nullptr},
        }, dsl_raster_, 3)) { out_error = "dsl_raster failed"; return false; }

    // DSL 2: shade_sscs.comp (binding 11 = Clustered Light Grid, 12 = Local Shadow Table, 13 = Local Shadow Atlas, 14 = uOutHdr)
    if (!make_dsl({
            {0,  VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER,         1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
            {1,  VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,         1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
            {2,  VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,         1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
            {3,  VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
            {4,  VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
            {5,  VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
            {6,  VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
            {7,  VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
            {8,  VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
            {9,  VK_DESCRIPTOR_TYPE_STORAGE_IMAGE,          1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
            {10, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE,          1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
            {11, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,         1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
            {12, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,         1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
            {13, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
            {14, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE,          1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
        }, dsl_shade_)) { out_error = "dsl_shade failed"; return false; }

    // DSL 3: ui_overlay.comp (with binding 4 = C10 16x16 Screen-Tile UI Bin Table)
    if (!make_dsl({
            {0, VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER,         1,                  VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
            {1, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,         1,                  VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
            {2, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, T1_MAX_UI_TEXTURES, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
            {3, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE,          1,                  VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
            {4, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,         1,                  VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
        }, dsl_ui_)) { out_error = "dsl_ui failed"; return false; }

    // DSL 4: t1_scene_delta.comp
    if (!make_dsl({
            {0, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
            {1, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
            {2, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
            {3, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
            {4, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
            {5, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
            {6, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
        }, dsl_delta_)) { out_error = "dsl_delta failed"; return false; }

    // DSL 5: t1_gpu_cull / prefix / scatter (1 UBO + 14 SSBOs)
    if (!make_dsl({
            {0,  VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
            {1,  VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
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
            {12, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
            {13, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
            {14, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
        }, dsl_cull_)) { out_error = "dsl_cull failed"; return false; }

    // DSL 6: t1_gpu_bucket_sort.comp
    if (!make_dsl({
            {0, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
            {1, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
            {2, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
            {3, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
        }, dsl_sort_)) { out_error = "dsl_sort failed"; return false; }

    // DSL 7: t1_light_cluster.comp
    if (!make_dsl({
            {0, VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
            {1, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
            {2, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
        }, dsl_cluster_)) { out_error = "dsl_cluster failed"; return false; }

    // DSL 8: t1_ui_bin.comp
    if (!make_dsl({
            {0, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
            {1, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
        }, dsl_ui_bin_)) { out_error = "dsl_ui_bin failed"; return false; }

    // DSL 9: t1_local_shadow_cull / prefix / scatter (1 UBO + 10 SSBOs)
    if (!make_dsl({
            {0,  VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
            {1,  VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
            {2,  VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
            {3,  VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
            {4,  VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
            {5,  VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
            {6,  VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
            {7,  VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
            {8,  VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
            {9,  VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
            {10, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
        }, dsl_local_shadow_cull_)) { out_error = "dsl_local_shadow_cull failed"; return false; }

    // DSL 10: t1_local_shadow.vert + t1_csm_shadow.frag (supports AlphaMask cutout testing)
    if (!make_dsl({
            {0, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,         1,                      VK_SHADER_STAGE_VERTEX_BIT,   nullptr},
            {1, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,         1,                      VK_SHADER_STAGE_VERTEX_BIT,   nullptr},
            {2, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,         1,                      VK_SHADER_STAGE_FRAGMENT_BIT, nullptr},
            {3, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, max_bindless_textures_, VK_SHADER_STAGE_FRAGMENT_BIT, nullptr},
            {4, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,         1,                      VK_SHADER_STAGE_VERTEX_BIT,   nullptr},
            {5, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,         1,                      VK_SHADER_STAGE_VERTEX_BIT,   nullptr},
        }, dsl_local_shadow_draw_, 3)) { out_error = "dsl_local_shadow_draw failed"; return false; }

    // Allocate & initialize per-slot descriptor sets
    auto alloc_sets = [&](VkDescriptorSetLayout dsl, std::vector<VkDescriptorSet>& out_sets) {
        out_sets.resize(ring_n, VK_NULL_HANDLE);
        std::vector<VkDescriptorSetLayout> layouts(ring_n, dsl);
        VkDescriptorSetAllocateInfo ai{};
        ai.sType              = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO;
        ai.descriptorPool     = desc_pool_;
        ai.descriptorSetCount = ring_n;
        ai.pSetLayouts        = layouts.data();
        vkAllocateDescriptorSets(vkdev, &ai, out_sets.data());
    };
    alloc_sets(dsl_skin_,              ds_skin_);
    alloc_sets(dsl_raster_,            ds_raster_);
    alloc_sets(dsl_shade_,             ds_shade_);
    alloc_sets(dsl_ui_,                ds_ui_);
    alloc_sets(dsl_delta_,             ds_delta_);
    alloc_sets(dsl_cull_,              ds_cull_);
    alloc_sets(dsl_sort_,              ds_sort_);
    alloc_sets(dsl_cluster_,           ds_cluster_);
    alloc_sets(dsl_ui_bin_,            ds_ui_bin_);
    alloc_sets(dsl_local_shadow_cull_, ds_local_shadow_cull_);
    alloc_sets(dsl_sort_,              ds_local_shadow_sort_);
    alloc_sets(dsl_local_shadow_draw_, ds_local_shadow_draw_);

    const auto& def_white = dev_->get_texture(default_white_tex_);
    const uint32_t init_mat_desc_count = use_uab ? 1u : max_bindless_textures_;
    std::vector<VkDescriptorImageInfo> mat_imgs(init_mat_desc_count);
    for (auto& ii : mat_imgs) {
        ii.sampler     = dev_->linear_sampler();
        ii.imageView   = def_white.view;
        ii.imageLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
    }
    std::vector<VkDescriptorImageInfo> ui_imgs(T1_MAX_UI_TEXTURES);
    for (auto& ii : ui_imgs) {
        ii.sampler     = dev_->linear_sampler();
        ii.imageView   = def_white.view;
        ii.imageLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
    }

    VkDescriptorBufferInfo b_sxf{dev_->get_buffer(scene_xforms_).buf, 0, VK_WHOLE_SIZE};
    VkDescriptorBufferInfo b_spxf{dev_->get_buffer(scene_prev_xforms_).buf, 0, VK_WHOLE_SIZE};
    VkDescriptorBufferInfo b_smet{dev_->get_buffer(scene_metas_).buf, 0, VK_WHOLE_SIZE};
    VkDescriptorBufferInfo b_mtab{dev_->get_buffer(gpu_mesh_table_).buf, 0, VK_WHOLE_SIZE};
    VkDescriptorBufferInfo b_skmap{dev_->get_buffer(skin_slot_mesh_map_).buf, 0, VK_WHOLE_SIZE};

    for (uint32_t s = 0; s < ring_n; ++s) {
        const auto& fb = frame_bufs_[s];

        // ds_skin_
        VkDescriptorBufferInfo sb_bind{dev_->get_buffer(skin_bind_buf_).buf, 0, VK_WHOLE_SIZE};
        VkDescriptorBufferInfo sb_bone{dev_->get_buffer(fb.curr_bones).buf, 0, VK_WHOLE_SIZE};
        VkDescriptorBufferInfo sb_vout{dev_->get_buffer(unified_vbo_).buf, 0, VK_WHOLE_SIZE};
        VkDescriptorBufferInfo sb_prev{dev_->get_buffer(unified_prev_vbo_).buf, 0, VK_WHOLE_SIZE};
        VkDescriptorBufferInfo sb_sjob{dev_->get_buffer(fb.skin_jobs).buf, 0, VK_WHOLE_SIZE};
        VkDescriptorBufferInfo sb_stat{dev_->get_buffer(fb.cull_stats).buf, 0, VK_WHOLE_SIZE};
        VkDescriptorBufferInfo sb_mdel{dev_->get_buffer(morph_delta_buf_).buf, 0, VK_WHOLE_SIZE};
        VkDescriptorBufferInfo sb_mmet{dev_->get_buffer(fb.skin_morph_meta).buf, 0, VK_WHOLE_SIZE};
        VkDescriptorBufferInfo sb_mwgt{dev_->get_buffer(fb.morph_weights).buf, 0, VK_WHOLE_SIZE};
        VkWriteDescriptorSet w_skin[9]{};
        const VkDescriptorBufferInfo* skin_infos[9] = {
            &sb_bind, &sb_bone, &sb_vout, &sb_prev, &sb_sjob, &sb_stat, &sb_mdel, &sb_mmet, &sb_mwgt
        };
        for (int i = 0; i < 9; ++i) {
            w_skin[i].sType           = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
            w_skin[i].dstSet          = ds_skin_[s];
            w_skin[i].dstBinding      = static_cast<uint32_t>(i);
            w_skin[i].descriptorCount = 1;
            w_skin[i].descriptorType  = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
            w_skin[i].pBufferInfo     = skin_infos[i];
        }
        vkUpdateDescriptorSets(vkdev, 9, w_skin, 0, nullptr);

        // ds_raster_
        VkDescriptorBufferInfo rb_ubo{dev_->get_buffer(fb.ubo).buf, 0, sizeof(T1FrameUbo)};
        VkDescriptorBufferInfo rb_mat{dev_->get_buffer(material_buf_).buf, 0, VK_WHOLE_SIZE};
        VkDescriptorBufferInfo rb_vm{dev_->get_buffer(fb.visible_main_indices).buf, 0, VK_WHOLE_SIZE};
        VkDescriptorBufferInfo rb_vs{dev_->get_buffer(fb.visible_shadow_indices).buf, 0, VK_WHOLE_SIZE};
        VkDescriptorBufferInfo rb_surf{dev_->get_buffer(surf_program_buf_).buf, 0, VK_WHOLE_SIZE};
        VkWriteDescriptorSet w_ras[8]{};
        w_ras[0] = {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, ds_raster_[s], 0, 0, 1, VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, nullptr, &rb_ubo, nullptr};
        w_ras[1] = {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, ds_raster_[s], 1, 0, 1, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, nullptr, &b_sxf, nullptr};
        w_ras[2] = {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, ds_raster_[s], 2, 0, 1, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, nullptr, &rb_mat, nullptr};
        w_ras[3] = {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, ds_raster_[s], 3, 0, init_mat_desc_count, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, mat_imgs.data(), nullptr, nullptr};
        w_ras[4] = {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, ds_raster_[s], 4, 0, 1, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, nullptr, &b_smet, nullptr};
        w_ras[5] = {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, ds_raster_[s], 5, 0, 1, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, nullptr, &rb_vm, nullptr};
        w_ras[6] = {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, ds_raster_[s], 6, 0, 1, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, nullptr, &rb_vs, nullptr};
        w_ras[7] = {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, ds_raster_[s], 7, 0, 1, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, nullptr, &rb_surf, nullptr};
        vkUpdateDescriptorSets(vkdev, 8, w_ras, 0, nullptr);

        // ds_shade_
        VkDescriptorBufferInfo sh_lgt{dev_->get_buffer(fb.lights).buf, 0, VK_WHOLE_SIZE};
        VkDescriptorBufferInfo sh_diag{dev_->get_buffer(fb.diag_stats).buf, 0, VK_WHOLE_SIZE};
        VkDescriptorBufferInfo sh_clust{dev_->get_buffer(fb.cluster_grid).buf, 0, VK_WHOLE_SIZE};
        VkDescriptorBufferInfo sh_lstbl{dev_->get_buffer(fb.local_shadow_table).buf, 0, VK_WHOLE_SIZE};
        VkDescriptorImageInfo  im_alb{dev_->nearest_sampler(), dev_->get_texture(rt_albedo_metal_).view, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL};
        VkDescriptorImageInfo  im_nrm{dev_->nearest_sampler(), dev_->get_texture(rt_normal_rough_).view, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL};
        VkDescriptorImageInfo  im_emi{dev_->nearest_sampler(), dev_->get_texture(rt_emissive_ao_).view,  VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL};
        VkDescriptorImageInfo  im_oid{dev_->nearest_sampler(), dev_->get_texture(rt_object_id_).view,    VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL};
        VkDescriptorImageInfo  im_dep{dev_->nearest_sampler(), dev_->get_texture(rt_depth_).view,        VK_IMAGE_LAYOUT_DEPTH_STENCIL_READ_ONLY_OPTIMAL};
        VkDescriptorImageInfo  im_csm{dev_->shadow_sampler(),  dev_->get_texture(rt_csm_depth_).view,    VK_IMAGE_LAYOUT_DEPTH_STENCIL_READ_ONLY_OPTIMAL};
        VkDescriptorImageInfo  im_ls_atlas{dev_->shadow_sampler(), dev_->get_texture(rt_local_shadow_atlas_).view, VK_IMAGE_LAYOUT_DEPTH_STENCIL_READ_ONLY_OPTIMAL};
        VkDescriptorImageInfo  im_col{VK_NULL_HANDLE,          dev_->get_texture(rt_color_out_).view,    VK_IMAGE_LAYOUT_GENERAL};
        VkDescriptorImageInfo  im_smk{VK_NULL_HANDLE,          dev_->get_texture(rt_shadow_mask_).view,  VK_IMAGE_LAYOUT_GENERAL};
        VkDescriptorImageInfo  im_hdr{VK_NULL_HANDLE,          dev_->get_texture(dummy_hdr_storage_tex_).view, VK_IMAGE_LAYOUT_GENERAL};
        VkWriteDescriptorSet w_sh[15]{};
        w_sh[0]  = {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, ds_shade_[s], 0,  0, 1, VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, nullptr, &rb_ubo, nullptr};
        w_sh[1]  = {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, ds_shade_[s], 1,  0, 1, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, nullptr, &sh_lgt, nullptr};
        w_sh[2]  = {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, ds_shade_[s], 2,  0, 1, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, nullptr, &sh_diag, nullptr};
        w_sh[3]  = {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, ds_shade_[s], 3,  0, 1, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, &im_alb, nullptr, nullptr};
        w_sh[4]  = {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, ds_shade_[s], 4,  0, 1, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, &im_nrm, nullptr, nullptr};
        w_sh[5]  = {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, ds_shade_[s], 5,  0, 1, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, &im_emi, nullptr, nullptr};
        w_sh[6]  = {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, ds_shade_[s], 6,  0, 1, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, &im_oid, nullptr, nullptr};
        w_sh[7]  = {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, ds_shade_[s], 7,  0, 1, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, &im_dep, nullptr, nullptr};
        w_sh[8]  = {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, ds_shade_[s], 8,  0, 1, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, &im_csm, nullptr, nullptr};
        w_sh[9]  = {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, ds_shade_[s], 9,  0, 1, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, &im_col, nullptr, nullptr};
        w_sh[10] = {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, ds_shade_[s], 10, 0, 1, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, &im_smk, nullptr, nullptr};
        w_sh[11] = {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, ds_shade_[s], 11, 0, 1, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, nullptr, &sh_clust, nullptr};
        w_sh[12] = {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, ds_shade_[s], 12, 0, 1, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, nullptr, &sh_lstbl, nullptr};
        w_sh[13] = {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, ds_shade_[s], 13, 0, 1, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, &im_ls_atlas, nullptr, nullptr};
        w_sh[14] = {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, ds_shade_[s], 14, 0, 1, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, &im_hdr, nullptr, nullptr};
        vkUpdateDescriptorSets(vkdev, 15, w_sh, 0, nullptr);

        // ds_ui_
        VkDescriptorBufferInfo ui_buf{dev_->get_buffer(fb.ui_cmds).buf, 0, VK_WHOLE_SIZE};
        VkDescriptorBufferInfo ui_tile{dev_->get_buffer(fb.ui_tile_buf).buf, 0, VK_WHOLE_SIZE};
        VkWriteDescriptorSet w_ui[5]{};
        w_ui[0] = {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, ds_ui_[s], 0, 0, 1, VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, nullptr, &rb_ubo, nullptr};
        w_ui[1] = {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, ds_ui_[s], 1, 0, 1, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, nullptr, &ui_buf, nullptr};
        w_ui[2] = {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, ds_ui_[s], 2, 0, T1_MAX_UI_TEXTURES, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, ui_imgs.data(), nullptr, nullptr};
        w_ui[3] = {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, ds_ui_[s], 3, 0, 1, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, &im_col, nullptr, nullptr};
        w_ui[4] = {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, ds_ui_[s], 4, 0, 1, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, nullptr, &ui_tile, nullptr};
        vkUpdateDescriptorSets(vkdev, 5, w_ui, 0, nullptr);

        // ds_delta_
        VkDescriptorBufferInfo d_idx{dev_->get_buffer(fb.delta_indices).buf, 0, VK_WHOLE_SIZE};
        VkDescriptorBufferInfo d_xf{dev_->get_buffer(fb.delta_xforms).buf, 0, VK_WHOLE_SIZE};
        VkDescriptorBufferInfo d_pxf{dev_->get_buffer(fb.delta_prev_xforms).buf, 0, VK_WHOLE_SIZE};
        VkDescriptorBufferInfo d_met{dev_->get_buffer(fb.delta_metas).buf, 0, VK_WHOLE_SIZE};
        VkWriteDescriptorSet w_del[7]{};
        w_del[0] = {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, ds_delta_[s], 0, 0, 1, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, nullptr, &b_sxf,  nullptr};
        w_del[1] = {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, ds_delta_[s], 1, 0, 1, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, nullptr, &b_spxf, nullptr};
        w_del[2] = {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, ds_delta_[s], 2, 0, 1, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, nullptr, &b_smet, nullptr};
        w_del[3] = {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, ds_delta_[s], 3, 0, 1, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, nullptr, &d_idx,  nullptr};
        w_del[4] = {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, ds_delta_[s], 4, 0, 1, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, nullptr, &d_xf,   nullptr};
        w_del[5] = {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, ds_delta_[s], 5, 0, 1, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, nullptr, &d_pxf,  nullptr};
        w_del[6] = {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, ds_delta_[s], 6, 0, 1, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, nullptr, &d_met,  nullptr};
        vkUpdateDescriptorSets(vkdev, 7, w_del, 0, nullptr);

        // ds_cull_
        VkDescriptorBufferInfo c_ubo{dev_->get_buffer(fb.cull_ubo).buf, 0, sizeof(AeGpuCullUbo)};
        VkDescriptorBufferInfo c_vmask{dev_->get_buffer(fb.vis_masks).buf, 0, VK_WHOLE_SIZE};
        VkDescriptorBufferInfo c_bkt{dev_->get_buffer(fb.mesh_buckets).buf, 0, VK_WHOLE_SIZE};
        VkDescriptorBufferInfo c_im{dev_->get_buffer(fb.indirect_main).buf, 0, VK_WHOLE_SIZE};
        VkDescriptorBufferInfo c_is{dev_->get_buffer(fb.indirect_shadow).buf, 0, VK_WHOLE_SIZE};
        VkDescriptorBufferInfo c_ctrl{dev_->get_buffer(fb.cull_control).buf, 0, VK_WHOLE_SIZE};
        VkDescriptorBufferInfo c_skp{dev_->get_buffer(fb.skin_slot_pose).buf, 0, VK_WHOLE_SIZE};
        VkWriteDescriptorSet w_cull[15]{};
        w_cull[0]  = {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, ds_cull_[s], 0,  0, 1, VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, nullptr, &c_ubo,   nullptr};
        w_cull[1]  = {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, ds_cull_[s], 1,  0, 1, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, nullptr, &b_sxf,   nullptr};
        w_cull[2]  = {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, ds_cull_[s], 2,  0, 1, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, nullptr, &b_smet,  nullptr};
        w_cull[3]  = {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, ds_cull_[s], 3,  0, 1, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, nullptr, &b_mtab,  nullptr};
        w_cull[4]  = {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, ds_cull_[s], 4,  0, 1, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, nullptr, &c_vmask, nullptr};
        w_cull[5]  = {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, ds_cull_[s], 5,  0, 1, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, nullptr, &c_bkt,   nullptr};
        w_cull[6]  = {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, ds_cull_[s], 6,  0, 1, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, nullptr, &c_im,    nullptr};
        w_cull[7]  = {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, ds_cull_[s], 7,  0, 1, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, nullptr, &c_is,    nullptr};
        w_cull[8]  = {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, ds_cull_[s], 8,  0, 1, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, nullptr, &c_ctrl,  nullptr};
        w_cull[9]  = {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, ds_cull_[s], 9,  0, 1, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, nullptr, &rb_vm,   nullptr};
        w_cull[10] = {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, ds_cull_[s], 10, 0, 1, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, nullptr, &rb_vs,   nullptr};
        w_cull[11] = {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, ds_cull_[s], 11, 0, 1, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, nullptr, &b_skmap, nullptr};
        w_cull[12] = {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, ds_cull_[s], 12, 0, 1, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, nullptr, &c_skp,   nullptr};
        w_cull[13] = {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, ds_cull_[s], 13, 0, 1, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, nullptr, &sb_sjob, nullptr};
        w_cull[14] = {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, ds_cull_[s], 14, 0, 1, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, nullptr, &sb_stat, nullptr};
        vkUpdateDescriptorSets(vkdev, 15, w_cull, 0, nullptr);

        // ds_sort_
        VkWriteDescriptorSet w_sort[4]{};
        w_sort[0] = {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, ds_sort_[s], 0, 0, 1, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, nullptr, &c_im,  nullptr};
        w_sort[1] = {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, ds_sort_[s], 1, 0, 1, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, nullptr, &c_is,  nullptr};
        w_sort[2] = {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, ds_sort_[s], 2, 0, 1, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, nullptr, &rb_vm, nullptr};
        w_sort[3] = {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, ds_sort_[s], 3, 0, 1, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, nullptr, &rb_vs, nullptr};
        vkUpdateDescriptorSets(vkdev, 4, w_sort, 0, nullptr);

        // ds_cluster_
        VkWriteDescriptorSet w_cl[3]{};
        w_cl[0] = {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, ds_cluster_[s], 0, 0, 1, VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, nullptr, &rb_ubo,   nullptr};
        w_cl[1] = {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, ds_cluster_[s], 1, 0, 1, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, nullptr, &sh_lgt,   nullptr};
        w_cl[2] = {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, ds_cluster_[s], 2, 0, 1, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, nullptr, &sh_clust, nullptr};
        vkUpdateDescriptorSets(vkdev, 3, w_cl, 0, nullptr);

        // ds_ui_bin_
        VkWriteDescriptorSet w_ub[2]{};
        w_ub[0] = {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, ds_ui_bin_[s], 0, 0, 1, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, nullptr, &ui_buf,  nullptr};
        w_ub[1] = {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, ds_ui_bin_[s], 1, 0, 1, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, nullptr, &ui_tile, nullptr};
        vkUpdateDescriptorSets(vkdev, 2, w_ub, 0, nullptr);

        // ds_local_shadow_cull_
        VkDescriptorBufferInfo ls_vm{dev_->get_buffer(fb.local_vis_masks).buf, 0, VK_WHOLE_SIZE};
        VkDescriptorBufferInfo ls_bkt{dev_->get_buffer(fb.local_mesh_buckets).buf, 0, VK_WHOLE_SIZE};
        VkDescriptorBufferInfo ls_ind{dev_->get_buffer(fb.local_indirect).buf, 0, VK_WHOLE_SIZE};
        VkDescriptorBufferInfo ls_ctrl{dev_->get_buffer(fb.local_control).buf, 0, VK_WHOLE_SIZE};
        VkDescriptorBufferInfo ls_pairs{dev_->get_buffer(fb.local_shadow_pairs).buf, 0, VK_WHOLE_SIZE};
        VkWriteDescriptorSet w_lsc[11]{};
        w_lsc[0]  = {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, ds_local_shadow_cull_[s], 0,  0, 1, VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, nullptr, &c_ubo,    nullptr};
        w_lsc[1]  = {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, ds_local_shadow_cull_[s], 1,  0, 1, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, nullptr, &b_sxf,    nullptr};
        w_lsc[2]  = {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, ds_local_shadow_cull_[s], 2,  0, 1, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, nullptr, &b_smet,   nullptr};
        w_lsc[3]  = {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, ds_local_shadow_cull_[s], 3,  0, 1, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, nullptr, &b_mtab,   nullptr};
        w_lsc[4]  = {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, ds_local_shadow_cull_[s], 4,  0, 1, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, nullptr, &sh_lstbl, nullptr};
        w_lsc[5]  = {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, ds_local_shadow_cull_[s], 5,  0, 1, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, nullptr, &ls_vm,    nullptr};
        w_lsc[6]  = {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, ds_local_shadow_cull_[s], 6,  0, 1, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, nullptr, &ls_bkt,   nullptr};
        w_lsc[7]  = {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, ds_local_shadow_cull_[s], 7,  0, 1, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, nullptr, &ls_ind,   nullptr};
        w_lsc[8]  = {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, ds_local_shadow_cull_[s], 8,  0, 1, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, nullptr, &ls_ctrl,  nullptr};
        w_lsc[9]  = {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, ds_local_shadow_cull_[s], 9,  0, 1, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, nullptr, &ls_pairs, nullptr};
        w_lsc[10] = {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, ds_local_shadow_cull_[s], 10, 0, 1, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, nullptr, &c_skp,    nullptr};
        vkUpdateDescriptorSets(vkdev, 11, w_lsc, 0, nullptr);

        // ds_local_shadow_sort_ (reuses pipe_bucket_sort_ with is_shadow == 0)
        VkWriteDescriptorSet w_lss[4]{};
        w_lss[0] = {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, ds_local_shadow_sort_[s], 0, 0, 1, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, nullptr, &ls_ind,   nullptr};
        w_lss[1] = {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, ds_local_shadow_sort_[s], 1, 0, 1, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, nullptr, &ls_ind,   nullptr};
        w_lss[2] = {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, ds_local_shadow_sort_[s], 2, 0, 1, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, nullptr, &ls_pairs, nullptr};
        w_lss[3] = {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, ds_local_shadow_sort_[s], 3, 0, 1, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, nullptr, &ls_pairs, nullptr};
        vkUpdateDescriptorSets(vkdev, 4, w_lss, 0, nullptr);

        // ds_local_shadow_draw_ (bindings 0,1,4,5 VERT + bindings 2,3 FRAG for AlphaMask cutouts)
        VkWriteDescriptorSet w_lsd[6]{};
        w_lsd[0] = {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, ds_local_shadow_draw_[s], 0, 0, 1, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, nullptr, &b_sxf,    nullptr};
        w_lsd[1] = {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, ds_local_shadow_draw_[s], 1, 0, 1, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, nullptr, &sh_lstbl, nullptr};
        w_lsd[2] = {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, ds_local_shadow_draw_[s], 2, 0, 1, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, nullptr, &rb_mat,   nullptr};
        w_lsd[3] = {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, ds_local_shadow_draw_[s], 3, 0, init_mat_desc_count, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, mat_imgs.data(), nullptr, nullptr};
        w_lsd[4] = {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, ds_local_shadow_draw_[s], 4, 0, 1, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, nullptr, &b_smet,   nullptr};
        w_lsd[5] = {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, ds_local_shadow_draw_[s], 5, 0, 1, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, nullptr, &ls_pairs, nullptr};
        vkUpdateDescriptorSets(vkdev, 6, w_lsd, 0, nullptr);
    }

    // Pipeline layouts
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

    if (!make_pl(dsl_skin_,    VK_SHADER_STAGE_COMPUTE_BIT, sizeof(T1SkinPushConst),     pl_skin_)    ||
        !make_pl(dsl_raster_,  VK_SHADER_STAGE_VERTEX_BIT,  sizeof(uint32_t),            pl_csm_)     ||
        !make_pl(dsl_raster_,  0,                           0u,                          pl_raster_)  ||
        !make_pl(dsl_shade_,   VK_SHADER_STAGE_COMPUTE_BIT, sizeof(ShadeTilePushConst),  pl_shade_)   ||
        !make_pl(dsl_ui_,      0,                           0u,                          pl_ui_)      ||
        !make_pl(dsl_delta_,   VK_SHADER_STAGE_COMPUTE_BIT, sizeof(SceneDeltaPushConst), pl_delta_)   ||
        !make_pl(dsl_cull_,    0,                           0u,                          pl_cull_)    ||
        !make_pl(dsl_sort_,    VK_SHADER_STAGE_COMPUTE_BIT, sizeof(uint32_t),            pl_sort_)    ||
        !make_pl(dsl_cluster_,           VK_SHADER_STAGE_COMPUTE_BIT, sizeof(ClusterPushConst),    pl_cluster_)           ||
        !make_pl(dsl_ui_bin_,            VK_SHADER_STAGE_COMPUTE_BIT, sizeof(UiBinPushConst),      pl_ui_bin_)            ||
        !make_pl(dsl_local_shadow_cull_, 0,                           0u,                          pl_local_shadow_cull_) ||
        !make_pl(dsl_local_shadow_draw_, 0,                           0u,                          pl_local_shadow_draw_)) {
        out_error = "vkCreatePipelineLayout failed";
        return false;
    }

    auto spv = [&](const char* name) { return cfg_.shader_spv_dir + "/" + name + ".spv"; };

    auto make_compute = [&](const char* name, VkPipelineLayout pl, VkPipeline& out_pipe) -> bool {
        VkShaderModule sm = dev_->load_spv_file(spv(name));
        if (sm == VK_NULL_HANDLE) {
            out_error = "Missing or invalid SPIR-V compute shader: " + spv(name);
            return false;
        }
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

    if (!make_compute("t1_skin_dqs.comp",        pl_skin_,    pipe_skin_)         ||
        !make_compute("t1_shade_sscs.comp",      pl_shade_,   pipe_shade_)        ||
        !make_compute("t1_ui_overlay.comp",      pl_ui_,      pipe_ui_)           ||
        !make_compute("t1_scene_delta.comp",     pl_delta_,   pipe_delta_)        ||
        !make_compute("t1_gpu_cull.comp",        pl_cull_,    pipe_cull_)         ||
        !make_compute("t1_gpu_cull_prefix.comp", pl_cull_,    pipe_cull_prefix_)  ||
        !make_compute("t1_gpu_cull_scatter.comp",pl_cull_,    pipe_cull_scatter_) ||
        !make_compute("t1_gpu_bucket_sort.comp", pl_sort_,    pipe_bucket_sort_)  ||
        !make_compute("t1_light_cluster.comp",         pl_cluster_,           pipe_cluster_)              ||
        !make_compute("t1_ui_bin.comp",                pl_ui_bin_,            pipe_ui_bin_)               ||
        !make_compute("t1_local_shadow_cull.comp",     pl_local_shadow_cull_, pipe_local_shadow_cull_)    ||
        !make_compute("t1_local_shadow_prefix.comp",   pl_local_shadow_cull_, pipe_local_shadow_prefix_)  ||
        !make_compute("t1_local_shadow_scatter.comp",  pl_local_shadow_cull_, pipe_local_shadow_scatter_)) {
        out_error = "Compute pipeline creation failed";
        return false;
    }

    // Shared ReifyVertex (64B) vertex input state for BOTH CSM and Main Raster!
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

    VkPipelineMultisampleStateCreateInfo ms{};
    ms.sType                = VK_STRUCTURE_TYPE_PIPELINE_MULTISAMPLE_STATE_CREATE_INFO;
    ms.rasterizationSamples = VK_SAMPLE_COUNT_1_BIT;

    // 1. CSM Graphics Pipeline
    {
        VkShaderModule vs = dev_->load_spv_file(spv("t1_csm_shadow.vert"));
        VkShaderModule fs = dev_->load_spv_file(spv("t1_csm_shadow.frag"));
        VkPipelineShaderStageCreateInfo stages[2]{};
        stages[0] = {VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO, nullptr, 0, VK_SHADER_STAGE_VERTEX_BIT, vs, "main", nullptr};
        stages[1] = {VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO, nullptr, 0, VK_SHADER_STAGE_FRAGMENT_BIT, fs, "main", nullptr};

        VkViewport vp{0.0f, 0.0f, static_cast<float>(cfg_.csm_resolution), static_cast<float>(cfg_.csm_resolution), 0.0f, 1.0f};
        VkRect2D   sc{{0, 0}, {cfg_.csm_resolution, cfg_.csm_resolution}};
        VkPipelineViewportStateCreateInfo vps{VK_STRUCTURE_TYPE_PIPELINE_VIEWPORT_STATE_CREATE_INFO, nullptr, 0, 1, &vp, 1, &sc};

        VkPipelineRasterizationStateCreateInfo rs{};
        rs.sType                   = VK_STRUCTURE_TYPE_PIPELINE_RASTERIZATION_STATE_CREATE_INFO;
        rs.polygonMode             = VK_POLYGON_MODE_FILL;
        rs.cullMode                = VK_CULL_MODE_NONE; // double-sided safe for open cloth / thin geometry
        rs.frontFace               = VK_FRONT_FACE_COUNTER_CLOCKWISE;
        rs.depthBiasEnable         = VK_TRUE;
        rs.depthBiasConstantFactor = 1.25f;
        rs.depthBiasSlopeFactor    = 1.75f;
        rs.lineWidth               = 1.0f;

        VkPipelineDepthStencilStateCreateInfo ds{};
        ds.sType            = VK_STRUCTURE_TYPE_PIPELINE_DEPTH_STENCIL_STATE_CREATE_INFO;
        ds.depthTestEnable  = VK_TRUE;
        ds.depthWriteEnable = VK_TRUE;
        ds.depthCompareOp   = VK_COMPARE_OP_LESS_OR_EQUAL;

        VkPipelineColorBlendStateCreateInfo cb{};
        cb.sType           = VK_STRUCTURE_TYPE_PIPELINE_COLOR_BLEND_STATE_CREATE_INFO;
        cb.attachmentCount = 0;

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
        gpci.layout              = pl_csm_;
        gpci.renderPass          = rp_csm_;
        gpci.subpass             = 0;
        VkResult r = vkCreateGraphicsPipelines(vkdev, dev_->pipe_cache(), 1, &gpci, nullptr, &pipe_csm_);
        vkDestroyShaderModule(vkdev, vs, nullptr);
        vkDestroyShaderModule(vkdev, fs, nullptr);
        if (r != VK_SUCCESS) { out_error = "CSM graphics pipeline failed"; return false; }
    }

    // 1B. Local Light Shadow Atlas Graphics Pipeline (single-pass clipped 2D atlas)
    {
        const uint32_t ls_atlas = std::max(cfg_.local_shadow_atlas_res, 512u);
        VkShaderModule vs = dev_->load_spv_file(spv("t1_local_shadow.vert"));
        VkShaderModule fs = dev_->load_spv_file(spv("t1_csm_shadow.frag"));
        VkPipelineShaderStageCreateInfo stages[2]{};
        stages[0] = {VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO, nullptr, 0, VK_SHADER_STAGE_VERTEX_BIT, vs, "main", nullptr};
        stages[1] = {VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO, nullptr, 0, VK_SHADER_STAGE_FRAGMENT_BIT, fs, "main", nullptr};

        VkViewport vp{0.0f, 0.0f, static_cast<float>(ls_atlas), static_cast<float>(ls_atlas), 0.0f, 1.0f};
        VkRect2D   sc{{0, 0}, {ls_atlas, ls_atlas}};
        VkPipelineViewportStateCreateInfo vps{VK_STRUCTURE_TYPE_PIPELINE_VIEWPORT_STATE_CREATE_INFO, nullptr, 0, 1, &vp, 1, &sc};

        VkPipelineRasterizationStateCreateInfo rs{};
        rs.sType                   = VK_STRUCTURE_TYPE_PIPELINE_RASTERIZATION_STATE_CREATE_INFO;
        rs.polygonMode             = VK_POLYGON_MODE_FILL;
        rs.cullMode                = VK_CULL_MODE_NONE;
        rs.frontFace               = VK_FRONT_FACE_COUNTER_CLOCKWISE;
        rs.depthBiasEnable         = VK_TRUE;
        rs.depthBiasConstantFactor = 1.25f;
        rs.depthBiasSlopeFactor    = 1.75f;
        rs.lineWidth               = 1.0f;

        VkPipelineDepthStencilStateCreateInfo ds{};
        ds.sType            = VK_STRUCTURE_TYPE_PIPELINE_DEPTH_STENCIL_STATE_CREATE_INFO;
        ds.depthTestEnable  = VK_TRUE;
        ds.depthWriteEnable = VK_TRUE;
        ds.depthCompareOp   = VK_COMPARE_OP_LESS_OR_EQUAL;

        VkPipelineColorBlendStateCreateInfo cb{};
        cb.sType           = VK_STRUCTURE_TYPE_PIPELINE_COLOR_BLEND_STATE_CREATE_INFO;
        cb.attachmentCount = 0;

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
        gpci.layout              = pl_local_shadow_draw_;
        gpci.renderPass          = rp_local_shadow_;
        gpci.subpass             = 0;
        VkResult r = vkCreateGraphicsPipelines(vkdev, dev_->pipe_cache(), 1, &gpci, nullptr, &pipe_local_shadow_draw_);
        vkDestroyShaderModule(vkdev, vs, nullptr);
        vkDestroyShaderModule(vkdev, fs, nullptr);
        if (r != VK_SUCCESS) { out_error = "Local shadow atlas graphics pipeline failed"; return false; }
    }

    // 2. Main T1 Indexed Raster G-Buffer Pipeline (Reversed-Z!)
    {
        VkShaderModule vs = dev_->load_spv_file(spv("t1_raster.vert"));
        VkShaderModule fs = dev_->load_spv_file(spv("t1_raster.frag"));
        VkPipelineShaderStageCreateInfo stages[2]{};
        stages[0] = {VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO, nullptr, 0, VK_SHADER_STAGE_VERTEX_BIT, vs, "main", nullptr};
        stages[1] = {VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO, nullptr, 0, VK_SHADER_STAGE_FRAGMENT_BIT, fs, "main", nullptr};

        VkViewport vp{0.0f, 0.0f, static_cast<float>(cfg_.width), static_cast<float>(cfg_.height), 0.0f, 1.0f};
        VkRect2D   sc{{0, 0}, {cfg_.width, cfg_.height}};
        VkPipelineViewportStateCreateInfo vps{VK_STRUCTURE_TYPE_PIPELINE_VIEWPORT_STATE_CREATE_INFO, nullptr, 0, 1, &vp, 1, &sc};

        VkPipelineRasterizationStateCreateInfo rs{};
        rs.sType       = VK_STRUCTURE_TYPE_PIPELINE_RASTERIZATION_STATE_CREATE_INFO;
        rs.polygonMode = VK_POLYGON_MODE_FILL;
        rs.cullMode    = VK_CULL_MODE_NONE; // Supports doubleSided glTF & thin open geometry cleanly
        rs.frontFace   = VK_FRONT_FACE_COUNTER_CLOCKWISE;
        rs.lineWidth   = 1.0f;

        VkPipelineDepthStencilStateCreateInfo ds{};
        ds.sType            = VK_STRUCTURE_TYPE_PIPELINE_DEPTH_STENCIL_STATE_CREATE_INFO;
        ds.depthTestEnable  = VK_TRUE;
        ds.depthWriteEnable = VK_TRUE;
        ds.depthCompareOp   = VK_COMPARE_OP_GREATER_OR_EQUAL; // Reversed-Z!

        VkPipelineColorBlendAttachmentState cba[4]{};
        for (int i = 0; i < 4; ++i) {
            cba[i].colorWriteMask = VK_COLOR_COMPONENT_R_BIT | VK_COLOR_COMPONENT_G_BIT |
                                    VK_COLOR_COMPONENT_B_BIT | VK_COLOR_COMPONENT_A_BIT;
        }
        VkPipelineColorBlendStateCreateInfo cb{};
        cb.sType           = VK_STRUCTURE_TYPE_PIPELINE_COLOR_BLEND_STATE_CREATE_INFO;
        cb.attachmentCount = 4;
        cb.pAttachments    = cba;

        VkDynamicState dyn_states[2] = {VK_DYNAMIC_STATE_VIEWPORT, VK_DYNAMIC_STATE_SCISSOR};
        VkPipelineDynamicStateCreateInfo dyn_ci{};
        dyn_ci.sType             = VK_STRUCTURE_TYPE_PIPELINE_DYNAMIC_STATE_CREATE_INFO;
        dyn_ci.dynamicStateCount = 2u;
        dyn_ci.pDynamicStates    = dyn_states;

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
        gpci.pDynamicState       = &dyn_ci;
        gpci.layout              = pl_raster_;
        gpci.renderPass          = rp_gbuf_;
        gpci.subpass             = 0;
        VkResult r = vkCreateGraphicsPipelines(vkdev, dev_->pipe_cache(), 1, &gpci, nullptr, &pipe_raster_);
        vkDestroyShaderModule(vkdev, vs, nullptr);
        vkDestroyShaderModule(vkdev, fs, nullptr);
        if (r != VK_SUCCESS) { out_error = "Main T1 raster pipeline failed"; return false; }
    }

    return true;
}

void T1Renderer::shutdown() {
    if (!dev_ || !dev_->device()) return;
    VkDevice vkdev = dev_->device();
    vkDeviceWaitIdle(vkdev);

    if (retired_pipelines_) {
        retired_pipelines_->flush_all(vkdev);
        retired_pipelines_.reset();
    }
    hot_reloader_.reset();
    inspect_hot_reloader_.reset();
    cached_raster_vert_spv_.clear();
    cached_raster_vert_inspect_spv_.clear();

    shutdown_t1_aux_resources();
    shutdown_custom_shader_resources();
    shutdown_inspect_resources();
    shutdown_t3_resources();
    shutdown_t2_resources();

    auto destroy_pipe = [&](VkPipeline& p) { if (p) { vkDestroyPipeline(vkdev, p, nullptr); p = VK_NULL_HANDLE; } };
    auto destroy_pl   = [&](VkPipelineLayout& l) { if (l) { vkDestroyPipelineLayout(vkdev, l, nullptr); l = VK_NULL_HANDLE; } };
    auto destroy_dsl  = [&](VkDescriptorSetLayout& d) { if (d) { vkDestroyDescriptorSetLayout(vkdev, d, nullptr); d = VK_NULL_HANDLE; } };

    destroy_pipe(pipe_local_shadow_draw_);
    destroy_pipe(pipe_local_shadow_scatter_);
    destroy_pipe(pipe_local_shadow_prefix_);
    destroy_pipe(pipe_local_shadow_cull_);
    destroy_pipe(pipe_ui_bin_);
    destroy_pipe(pipe_cluster_);
    destroy_pipe(pipe_bucket_sort_);
    destroy_pipe(pipe_cull_scatter_);
    destroy_pipe(pipe_cull_prefix_);
    destroy_pipe(pipe_cull_);
    destroy_pipe(pipe_delta_);
    destroy_pipe(pipe_ui_);
    destroy_pipe(pipe_shade_);
    destroy_pipe(pipe_raster_);
    destroy_pipe(pipe_csm_);
    destroy_pipe(pipe_skin_);

    destroy_pl(pl_local_shadow_draw_);
    destroy_pl(pl_local_shadow_cull_);
    destroy_pl(pl_ui_bin_);
    destroy_pl(pl_cluster_);
    destroy_pl(pl_sort_);
    destroy_pl(pl_cull_);
    destroy_pl(pl_delta_);
    destroy_pl(pl_ui_);
    destroy_pl(pl_shade_);
    destroy_pl(pl_raster_);
    destroy_pl(pl_csm_);
    destroy_pl(pl_skin_);

    destroy_dsl(dsl_local_shadow_draw_);
    destroy_dsl(dsl_local_shadow_cull_);
    destroy_dsl(dsl_ui_bin_);
    destroy_dsl(dsl_cluster_);
    destroy_dsl(dsl_sort_);
    destroy_dsl(dsl_cull_);
    destroy_dsl(dsl_delta_);
    destroy_dsl(dsl_ui_);
    destroy_dsl(dsl_shade_);
    destroy_dsl(dsl_raster_);
    destroy_dsl(dsl_skin_);

    if (desc_pool_) { vkDestroyDescriptorPool(vkdev, desc_pool_, nullptr); desc_pool_ = VK_NULL_HANDLE; }
    if (fb_gbuf_)   { vkDestroyFramebuffer(vkdev, fb_gbuf_, nullptr); fb_gbuf_ = VK_NULL_HANDLE; }
    if (fb_local_shadow_) { vkDestroyFramebuffer(vkdev, fb_local_shadow_, nullptr); fb_local_shadow_ = VK_NULL_HANDLE; }
    for (uint32_t c = 0; c < T1_MAX_CSM_CASCADES; ++c) {
        if (fb_csm_[c]) { vkDestroyFramebuffer(vkdev, fb_csm_[c], nullptr); fb_csm_[c] = VK_NULL_HANDLE; }
    }
    if (rp_gbuf_load_)    { vkDestroyRenderPass(vkdev, rp_gbuf_load_, nullptr);    rp_gbuf_load_    = VK_NULL_HANDLE; }
    if (rp_gbuf_)         { vkDestroyRenderPass(vkdev, rp_gbuf_, nullptr);         rp_gbuf_         = VK_NULL_HANDLE; }
    if (rp_local_shadow_) { vkDestroyRenderPass(vkdev, rp_local_shadow_, nullptr); rp_local_shadow_ = VK_NULL_HANDLE; }
    if (rp_csm_)          { vkDestroyRenderPass(vkdev, rp_csm_, nullptr);          rp_csm_          = VK_NULL_HANDLE; }

    auto destroy_tex = [&](TextureHandle& h) { if (h) { dev_->destroy_texture(h); h = {}; } };
    auto destroy_buf = [&](BufferHandle& h)  { if (h) { dev_->destroy_buffer(h);  h = {}; } };

    for (auto& item : deferred_reclaims_) {
        destroy_tex(item.tex_handle);
        if (item.blas_index < blases_.size() && blases_[item.blas_index].as.handle != VK_NULL_HANDLE) {
            dev_->destroy_accel_struct(blases_[item.blas_index].as);
            blases_[item.blas_index] = BlasEntry{};
        }
    }
    deferred_reclaims_.clear();
    pending_desc_updates_.clear();

    for (auto& th : mat_textures_) destroy_tex(th);
    for (auto& th : ui_textures_)  destroy_tex(th);
    destroy_tex(default_white_tex_);
    destroy_tex(default_normal_tex_);
    destroy_tex(default_black_tex_);
    destroy_tex(dummy_hdr_storage_tex_);

    destroy_tex(rt_albedo_metal_);
    destroy_tex(rt_normal_rough_);
    destroy_tex(rt_emissive_ao_);
    destroy_tex(rt_object_id_);
    destroy_tex(rt_depth_);
    destroy_tex(rt_csm_depth_);
    destroy_tex(rt_local_shadow_atlas_);
    destroy_tex(rt_color_out_);
    destroy_tex(rt_shadow_mask_);

    for (auto& fb : frame_bufs_) {
        destroy_buf(fb.ubo);
        destroy_buf(fb.instances);
        destroy_buf(fb.indirect_main);
        destroy_buf(fb.indirect_shadow);
        destroy_buf(fb.lights);
        destroy_buf(fb.curr_bones);
        destroy_buf(fb.prev_bones);
        destroy_buf(fb.ui_cmds);
        destroy_buf(fb.diag_stats);
        destroy_buf(fb.delta_indices);
        destroy_buf(fb.delta_xforms);
        destroy_buf(fb.delta_prev_xforms);
        destroy_buf(fb.delta_metas);
        destroy_buf(fb.cull_ubo);
        destroy_buf(fb.cull_stats);
        destroy_buf(fb.vis_masks);
        destroy_buf(fb.mesh_buckets);
        destroy_buf(fb.cull_control);
        destroy_buf(fb.visible_main_indices);
        destroy_buf(fb.visible_shadow_indices);
        destroy_buf(fb.skin_slot_pose);
        destroy_buf(fb.skin_jobs);
        destroy_buf(fb.skin_morph_meta);
        destroy_buf(fb.morph_weights);
        destroy_buf(fb.cluster_grid);
        destroy_buf(fb.ui_tile_buf);
        destroy_buf(fb.local_shadow_table);
        destroy_buf(fb.local_vis_masks);
        destroy_buf(fb.local_mesh_buckets);
        destroy_buf(fb.local_indirect);
        destroy_buf(fb.local_control);
        destroy_buf(fb.local_shadow_pairs);
    }
    destroy_buf(rb_color_);
    destroy_buf(rb_object_id_);
    destroy_buf(rb_depth_);
    destroy_buf(rb_shadow_mask_);
    destroy_buf(scene_xforms_);
    destroy_buf(scene_prev_xforms_);
    destroy_buf(scene_metas_);
    destroy_buf(gpu_mesh_table_);
    destroy_buf(skin_slot_mesh_map_);
    destroy_buf(unified_vbo_);
    destroy_buf(unified_prev_vbo_);
    destroy_buf(unified_ibo_);
    destroy_buf(skin_bind_buf_);
    destroy_buf(morph_delta_buf_);
    destroy_buf(material_buf_);
    destroy_buf(surf_program_buf_);
    destroy_buf(custom_mat_params_buf_);
    destroy_buf(custom_fs_params_buf_);
    morph_delta_cap_      = 1u;
    next_morph_delta_off_ = 0u;
    has_any_morph_mesh_   = false;

    ds_skin_.clear();
    ds_raster_.clear();
    ds_shade_.clear();
    ds_ui_.clear();
    ds_delta_.clear();
    ds_cull_.clear();
    ds_sort_.clear();
    ds_cluster_.clear();
    ds_ui_bin_.clear();
    ds_local_shadow_cull_.clear();
    ds_local_shadow_sort_.clear();
    ds_local_shadow_draw_.clear();
    frame_bufs_.clear();
    meshes_.clear();
    free_mesh_slots_.clear();
    free_skin_slots_.clear();
    free_vbo_slices_.clear();
    free_ibo_slices_.clear();
    free_skin_bind_slices_.clear();
    free_skin_prev_slices_.clear();
    free_morph_delta_slices_.clear();
    free_blas_slots_.clear();
    skinned_geom_leases_.clear();
    free_skinned_geom_leases_.clear();
    morph_delta_leases_.clear();
    free_morph_delta_leases_.clear();
    skin_meshes_.clear();
    base_skin_seed_verts_.clear();
    materials_.clear();
    mat_textures_.clear();
    mat_texture_gens_.clear();
    mat_texture_alive_.clear();
    free_mat_texture_slots_.clear();
    instance_prev_generation_.clear();
    scratch_inst_gens_.clear();
    total_deferred_enqueued_  = 0u;
    total_deferred_reclaimed_ = 0u;
    stale_handle_rejections_  = 0u;
    velocity_cut_count_       = 0u;
    soa_xforms_cache_.clear();
    soa_prev_xforms_cache_.clear();
    soa_metas_cache_.clear();
    has_any_translucent_mat_  = false;
    active_soa_count_         = 0u;
    next_vertex_offset_       = 0u;
    next_index_offset_        = 0u;
    next_skin_bind_off_       = 0u;
    next_skin_prev_off_       = 0u;
    next_meshlet_offset_      = 0u;
    next_meshlet_vert_offset_ = 0u;
    next_meshlet_tri_offset_  = 0u;
    ui_texture_uploaded_.fill(false);
    initialized_ = false;
}

void T1Renderer::extract_frustum_planes(const float vp[16], float out_planes[6][4]) noexcept {
    extract_frustum_planes_revz(vp, out_planes);
}

void T1Renderer::upload_gpu_mesh_desc(uint32_t mesh_id) {
    if (mesh_id >= meshes_.size() || mesh_id >= cfg_.max_meshes) return;
    const auto& m = meshes_[mesh_id];
    AeGpuMeshDesc desc{};
    std::memcpy(desc.bound_sphere, m.bound_sphere, sizeof(float) * 4);
    desc.vertex_offset  = m.vertex_offset;
    desc.vertex_count   = m.vertex_count;
    desc.index_offset   = m.index_offset;
    desc.index_count    = m.index_count;
    desc.meshlet_offset = m.meshlet_offset;
    desc.meshlet_count  = m.meshlet_count;
    desc.is_skinned     = m.is_skinned ? 1u : 0u;
    desc.skin_slot      = m.skin_slot;
    if (m.is_skinned && m.skin_slot < skin_meshes_.size()) {
        const auto& sk = skin_meshes_[m.skin_slot];
        desc.bind_offset        = sk.bind_offset;
        desc.prev_vertex_offset = sk.prev_vertex_offset;
        desc.bone_count         = sk.bone_count;
        desc.pad0               = sk.morph_target_count;
        if (m.skin_slot < cfg_.max_meshes) {
            (void)dev_->upload_buffer_async(skin_slot_mesh_map_, &mesh_id, sizeof(uint32_t),
                                            static_cast<uint64_t>(m.skin_slot) * sizeof(uint32_t));
        }
    }
    (void)dev_->upload_buffer_async(gpu_mesh_table_, &desc, sizeof(AeGpuMeshDesc),
                                    static_cast<uint64_t>(mesh_id) * sizeof(AeGpuMeshDesc));
}

void T1Renderer::record_resource_error(const std::string& msg, std::string* out_error) noexcept {
    last_error_ = msg;
    ++resource_error_count_;
    if (out_error) {
        *out_error = msg;
    }
    std::fprintf(stderr, "[ae::gfx::T1] %s\n", msg.c_str());
}

void T1Renderer::return_free_slice(std::vector<FreeBufferSlice>& pool, uint32_t& next_bump,
                                   uint32_t offset, uint32_t count) {
    if (count == 0u) return;
    auto it = std::lower_bound(pool.begin(), pool.end(), offset,
                               [](const FreeBufferSlice& a, uint32_t off) { return a.offset < off; });
    it = pool.insert(it, FreeBufferSlice{offset, count});
    if (it != pool.begin()) {
        auto prev = std::prev(it);
        if (prev->offset + prev->count == it->offset) {
            prev->count += it->count;
            it = pool.erase(it);
            it = prev;
        }
    }
    auto next = std::next(it);
    if (next != pool.end() && it->offset + it->count == next->offset) {
        it->count += next->count;
        pool.erase(next);
    }
    while (!pool.empty() && pool.back().offset + pool.back().count == next_bump) {
        next_bump = pool.back().offset;
        pool.pop_back();
    }
}

bool T1Renderer::alloc_buffer_slice(std::vector<FreeBufferSlice>& pool, uint32_t& next_bump, uint32_t max_cap,
                                    uint32_t need, uint32_t& out_off, uint32_t& out_cap) {
    for (auto it = pool.begin(); it != pool.end(); ++it) {
        if (it->count >= need) {
            out_off = it->offset;
            if (it->count - need >= 64u) {
                out_cap = need;
                it->offset += need;
                it->count  -= need;
            } else {
                out_cap = it->count;
                pool.erase(it);
            }
            return true;
        }
    }
    if (next_bump + need <= max_cap) {
        out_off = next_bump;
        out_cap = need;
        next_bump += need;
        return true;
    }
    return false;
}

namespace {
[[nodiscard]] constexpr uint32_t t1_next_asset_gen(uint32_t g) noexcept {
    return (g == 0u || g >= 0x0FFFu) ? 1u : (g + 1u);
}
} // namespace

uint32_t T1Renderer::deferred_frame_window() const noexcept {
    const uint32_t fif = dev_ ? dev_->frames_in_flight() : 3u;
    return std::max<uint32_t>(fif, 3u);
}

T1MeshHandle T1Renderer::mesh_handle(uint32_t mesh_id) const noexcept {
    if (mesh_id >= meshes_.size() || !meshes_[mesh_id].alive) return T1MeshHandle{};
    return T1MeshHandle::make(mesh_id, meshes_[mesh_id].generation);
}

bool T1Renderer::is_valid_mesh_handle(T1MeshHandle handle) const noexcept {
    if (!handle.valid()) return false;
    const uint32_t s = handle.slot();
    return s < meshes_.size() && meshes_[s].alive && meshes_[s].generation == handle.generation();
}

T1TextureHandle T1Renderer::texture_handle(uint32_t tex_slot) const noexcept {
    if (tex_slot >= mat_textures_.size() || tex_slot >= mat_texture_alive_.size() ||
        !mat_texture_alive_[tex_slot] || !mat_textures_[tex_slot]) {
        return T1TextureHandle{};
    }
    return T1TextureHandle::make(tex_slot, mat_texture_gens_[tex_slot]);
}

bool T1Renderer::is_valid_texture_handle(T1TextureHandle handle) const noexcept {
    if (!handle.valid()) return false;
    const uint32_t s = handle.slot();
    return s < mat_textures_.size() && s < mat_texture_alive_.size() &&
           mat_texture_alive_[s] != 0u && mat_textures_[s] &&
           mat_texture_gens_[s] == handle.generation();
}

void T1Renderer::reclaim_deferred_resources(bool force_wait_idle) {
    if (!initialized_ || !dev_) return;
    if (force_wait_idle) {
        dev_->wait_idle();
        dev_->reclaim_completed_uploads();
        for (uint32_t s = 0u; s < pending_desc_updates_.size(); ++s) {
            flush_pending_descriptor_updates(s);
        }
    } else {
        dev_->reclaim_completed_uploads();
    }

    const uint64_t completed_tl = force_wait_idle ? UINT64_MAX : dev_->completed_timeline();
    const uint64_t cur_frame    = force_wait_idle ? UINT64_MAX : frame_counter_;

    size_t write_idx = 0u;
    bool reclaimed_any_mesh = false;
    for (size_t i = 0u; i < deferred_reclaims_.size(); ++i) {
        auto& item = deferred_reclaims_[i];
        const bool ready = force_wait_idle ||
                           (cur_frame >= item.retire_frame && completed_tl >= item.retire_timeline);
        if (!ready) {
            if (write_idx != i) deferred_reclaims_[write_idx] = std::move(item);
            ++write_idx;
            continue;
        }

        if (item.vbo_capacity > 0u) {
            return_free_slice(free_vbo_slices_, next_vertex_offset_, item.vbo_offset, item.vbo_capacity);
        }
        if (item.ibo_capacity > 0u) {
            return_free_slice(free_ibo_slices_, next_index_offset_, item.ibo_offset, item.ibo_capacity);
        }
        if (item.skin_bind_cap > 0u) {
            return_free_slice(free_skin_bind_slices_, next_skin_bind_off_, item.skin_bind_offset, item.skin_bind_cap);
        }
        if (item.skin_prev_cap > 0u) {
            return_free_slice(free_skin_prev_slices_, next_skin_prev_off_, item.skin_prev_offset, item.skin_prev_cap);
        }
        if (item.morph_delta_cap > 0u) {
            return_free_slice(free_morph_delta_slices_, next_morph_delta_off_, item.morph_delta_off, item.morph_delta_cap);
        }
        if (item.blas_index < blases_.size()) {
            if (blases_[item.blas_index].as.handle != VK_NULL_HANDLE) {
                dev_->destroy_accel_struct(blases_[item.blas_index].as);
            }
            blases_[item.blas_index] = BlasEntry{};
            while (!blases_.empty() && blases_.back().as.handle == VK_NULL_HANDLE) {
                blases_.pop_back();
            }
        }
        if (item.skin_slot != T1_INVALID_INDEX && item.skin_slot < skin_meshes_.size()) {
            auto it = std::lower_bound(free_skin_slots_.begin(), free_skin_slots_.end(), item.skin_slot);
            if (it == free_skin_slots_.end() || *it != item.skin_slot) {
                free_skin_slots_.insert(it, item.skin_slot);
            }
        }
        if (item.mesh_slot != T1_INVALID_INDEX && item.mesh_slot < meshes_.size()) {
            meshes_[item.mesh_slot].pending_retire = false;
            auto it = std::lower_bound(free_mesh_slots_.begin(), free_mesh_slots_.end(), item.mesh_slot);
            if (it == free_mesh_slots_.end() || *it != item.mesh_slot) {
                free_mesh_slots_.insert(it, item.mesh_slot);
            }
            reclaimed_any_mesh = true;
        }
        if (item.tex_handle) {
            dev_->destroy_texture(item.tex_handle);
            item.tex_handle = {};
        }
        if (item.mat_tex_slot != T1_INVALID_INDEX && item.mat_tex_slot < mat_textures_.size()) {
            auto it = std::lower_bound(free_mat_texture_slots_.begin(), free_mat_texture_slots_.end(), item.mat_tex_slot);
            if (it == free_mat_texture_slots_.end() || *it != item.mat_tex_slot) {
                free_mat_texture_slots_.insert(it, item.mat_tex_slot);
            }
        }
        ++total_deferred_reclaimed_;
    }
    deferred_reclaims_.resize(write_idx);

    if (reclaimed_any_mesh && next_meshlet_offset_ > 0u) {
        bool any_meshlet_live = false;
        for (const auto& m : meshes_) {
            if ((m.alive || m.pending_retire) && m.meshlet_count > 0u) {
                any_meshlet_live = true;
                break;
            }
        }
        if (!any_meshlet_live) {
            next_meshlet_offset_      = 0u;
            next_meshlet_vert_offset_ = 0u;
            next_meshlet_tri_offset_  = 0u;
        }
    }
}

T1AssetLifecycleStats T1Renderer::asset_lifecycle_stats() const noexcept {
    T1AssetLifecycleStats st{};
    st.pending_deferred_reclaims = static_cast<uint32_t>(deferred_reclaims_.size());
    st.total_deferred_enqueued   = total_deferred_enqueued_;
    st.total_deferred_reclaimed  = total_deferred_reclaimed_;
    st.stale_handle_rejections   = stale_handle_rejections_;
    st.vbo_high_water_verts      = next_vertex_offset_;
    st.ibo_high_water_indices    = next_index_offset_;
    st.deferred_frame_window     = deferred_frame_window();

    for (const auto& m : meshes_) {
        if (!m.alive) continue;
        if (m.is_skinned) ++st.live_skinned_meshes;
        else              ++st.live_static_meshes;
    }
    for (size_t i = 0u; i < mat_texture_alive_.size(); ++i) {
        if (mat_texture_alive_[i]) ++st.live_material_textures;
    }
    auto free_sum = [](const std::vector<FreeBufferSlice>& pool) -> uint32_t {
        uint32_t sum = 0u;
        for (const auto& s : pool) sum += s.count;
        return sum;
    };
    const uint32_t vbo_free   = free_sum(free_vbo_slices_);
    const uint32_t ibo_free   = free_sum(free_ibo_slices_);
    const uint32_t sbind_free = free_sum(free_skin_bind_slices_);
    const uint32_t sprev_free = free_sum(free_skin_prev_slices_);
    const uint32_t md_free    = free_sum(free_morph_delta_slices_);
    st.vbo_used_verts         = (next_vertex_offset_ > vbo_free) ? (next_vertex_offset_ - vbo_free) : 0u;
    st.ibo_used_indices       = (next_index_offset_ > ibo_free) ? (next_index_offset_ - ibo_free) : 0u;
    st.skin_bind_used_verts   = (next_skin_bind_off_ > sbind_free) ? (next_skin_bind_off_ - sbind_free) : 0u;
    st.skin_prev_used_verts   = (next_skin_prev_off_ > sprev_free) ? (next_skin_prev_off_ - sprev_free) : 0u;
    st.morph_delta_used_elems = (next_morph_delta_off_ > md_free) ? (next_morph_delta_off_ - md_free) : 0u;
    return st;
}

uint32_t T1Renderer::register_static_mesh(const ReifyVertex* verts, uint32_t vert_count,
                                          const uint32_t* indices, uint32_t index_count,
                                          std::string* out_error) {
    if (!initialized_) {
        record_resource_error("register_static_mesh failed: renderer is not initialized", out_error);
        return T1_INVALID_INDEX;
    }
    if (!verts || !indices || vert_count == 0u || index_count == 0u) {
        record_resource_error("register_static_mesh failed: null data or zero vertex/index count", out_error);
        return T1_INVALID_INDEX;
    }
    const bool reuse_slot = !free_mesh_slots_.empty();
    if (!reuse_slot && meshes_.size() >= cfg_.max_meshes) {
        record_resource_error("register_static_mesh failed: unified mesh capacity exceeded", out_error);
        return T1_INVALID_INDEX;
    }

    const auto saved_vbo_pool   = free_vbo_slices_;
    const auto saved_ibo_pool   = free_ibo_slices_;
    const uint32_t saved_next_v = next_vertex_offset_;
    const uint32_t saved_next_i = next_index_offset_;
    uint32_t voff = 0u, vcap = 0u, ioff = 0u, icap = 0u;
    if (!alloc_buffer_slice(free_vbo_slices_, next_vertex_offset_, cfg_.max_vertices, vert_count, voff, vcap) ||
        !alloc_buffer_slice(free_ibo_slices_, next_index_offset_, cfg_.max_indices, index_count, ioff, icap)) {
        free_vbo_slices_    = saved_vbo_pool;
        free_ibo_slices_    = saved_ibo_pool;
        next_vertex_offset_ = saved_next_v;
        next_index_offset_  = saved_next_i;
        record_resource_error("register_static_mesh failed: unified vertex/index capacity exceeded", out_error);
        return T1_INVALID_INDEX;
    }

    uint32_t mesh_id = 0u;
    uint32_t gen     = 1u;
    if (reuse_slot) {
        mesh_id = free_mesh_slots_.front();
        free_mesh_slots_.erase(free_mesh_slots_.begin());
        gen = (meshes_[mesh_id].generation == 0u) ? 1u : meshes_[mesh_id].generation;
    } else {
        mesh_id = static_cast<uint32_t>(meshes_.size());
    }

    T1MeshAllocation alloc{};
    alloc.mesh_id         = mesh_id;
    alloc.generation      = gen;
    alloc.vertex_offset   = voff;
    alloc.vertex_count    = vert_count;
    alloc.vertex_capacity = vcap;
    alloc.index_offset    = ioff;
    alloc.index_count     = index_count;
    alloc.index_capacity  = icap;
    alloc.alive           = true;
    alloc.pending_retire  = false;
    alloc.is_skinned      = false;
    alloc.skin_slot       = T1_INVALID_INDEX;
    alloc.default_mat_id  = verts[0].material_index;
    alloc.created_frame   = frame_counter_;

    (void)dev_->upload_buffer_async(unified_vbo_, verts,
                                    static_cast<uint64_t>(vert_count) * sizeof(ReifyVertex),
                                    static_cast<uint64_t>(alloc.vertex_offset) * sizeof(ReifyVertex));
    (void)dev_->upload_buffer_async(unified_ibo_, indices,
                                    static_cast<uint64_t>(index_count) * sizeof(uint32_t),
                                    static_cast<uint64_t>(alloc.index_offset) * sizeof(uint32_t));

    build_meshlets_for_mesh(verts, vert_count, indices, index_count, false,
                            alloc.meshlet_offset, alloc.meshlet_count, alloc.bound_sphere);
    if (cfg_.max_tier >= QualityTier::T3) {
        alloc.blas_index = create_blas_for_mesh(alloc.vertex_offset, vert_count,
                                                alloc.index_offset, index_count, false);
    }

    if (reuse_slot) {
        meshes_[mesh_id] = alloc;
    } else {
        meshes_.push_back(alloc);
    }
    upload_gpu_mesh_desc(alloc.mesh_id);
    return alloc.mesh_id;
}

bool T1Renderer::update_static_mesh(uint32_t mesh_id,
                                    const ReifyVertex* verts, uint32_t vert_count,
                                    const uint32_t* indices, uint32_t index_count,
                                    std::string* out_error) {
    if (!initialized_) {
        record_resource_error("update_static_mesh failed: renderer is not initialized", out_error);
        return false;
    }
    if (mesh_id >= meshes_.size() || !meshes_[mesh_id].alive || meshes_[mesh_id].is_skinned) {
        record_resource_error("update_static_mesh failed: invalid, unregistered, or skinned mesh_id", out_error);
        return false;
    }
    if (!verts || !indices || vert_count == 0u || index_count == 0u) {
        record_resource_error("update_static_mesh failed: null data or zero vertex/index count", out_error);
        return false;
    }

    auto& alloc = meshes_[mesh_id];
    const uint32_t old_voff          = alloc.vertex_offset;
    const uint32_t old_vcap          = (alloc.vertex_capacity > 0u) ? alloc.vertex_capacity : alloc.vertex_count;
    const uint32_t old_ioff          = alloc.index_offset;
    const uint32_t old_icap          = (alloc.index_capacity > 0u) ? alloc.index_capacity : alloc.index_count;
    const uint32_t old_blas          = alloc.blas_index;
    const uint64_t old_created_frame = alloc.created_frame;
    const bool     never_rendered    = (old_created_frame == frame_counter_);

    // Copy-On-Write (COW): allocate NEW slices FIRST without disturbing the live allocation.
    // On failure, the existing mesh stays completely intact; on success, old slices & BLAS enter
    // the 3-frame deferred reclaim queue so in-flight GPU frames never see overwritten geometry.
    // When this mesh has never been referenced by any GPU frame (`never_rendered`) and tight capacity
    // prevents simultaneous old+new slices, coalesce the unreferenced old slices first.
    const auto saved_vbo_pool   = free_vbo_slices_;
    const auto saved_ibo_pool   = free_ibo_slices_;
    const uint32_t saved_next_v = next_vertex_offset_;
    const uint32_t saved_next_i = next_index_offset_;
    uint32_t new_voff = 0u, new_vcap = 0u, new_ioff = 0u, new_icap = 0u;
    bool old_already_reclaimed = false;
    if (!alloc_buffer_slice(free_vbo_slices_, next_vertex_offset_, cfg_.max_vertices, vert_count, new_voff, new_vcap) ||
        !alloc_buffer_slice(free_ibo_slices_, next_index_offset_, cfg_.max_indices, index_count, new_ioff, new_icap)) {
        free_vbo_slices_    = saved_vbo_pool;
        free_ibo_slices_    = saved_ibo_pool;
        next_vertex_offset_ = saved_next_v;
        next_index_offset_  = saved_next_i;
        bool coalesced_ok = false;
        if (never_rendered && vert_count <= cfg_.max_vertices && index_count <= cfg_.max_indices) {
            return_free_slice(free_vbo_slices_, next_vertex_offset_, old_voff, old_vcap);
            return_free_slice(free_ibo_slices_, next_index_offset_, old_ioff, old_icap);
            if (alloc_buffer_slice(free_vbo_slices_, next_vertex_offset_, cfg_.max_vertices, vert_count, new_voff, new_vcap) &&
                alloc_buffer_slice(free_ibo_slices_, next_index_offset_, cfg_.max_indices, index_count, new_ioff, new_icap)) {
                coalesced_ok          = true;
                old_already_reclaimed = true;
            } else {
                free_vbo_slices_    = saved_vbo_pool;
                free_ibo_slices_    = saved_ibo_pool;
                next_vertex_offset_ = saved_next_v;
                next_index_offset_  = saved_next_i;
            }
        }
        if (!coalesced_ok) {
            record_resource_error("update_static_mesh failed: unified vertex/index capacity exceeded", out_error);
            return false;
        }
    }

    if (!dev_->upload_buffer_async(unified_vbo_, verts,
                                   static_cast<uint64_t>(vert_count) * sizeof(ReifyVertex),
                                   static_cast<uint64_t>(new_voff) * sizeof(ReifyVertex)) ||
        !dev_->upload_buffer_async(unified_ibo_, indices,
                                   static_cast<uint64_t>(index_count) * sizeof(uint32_t),
                                   static_cast<uint64_t>(new_ioff) * sizeof(uint32_t))) {
        free_vbo_slices_    = saved_vbo_pool;
        free_ibo_slices_    = saved_ibo_pool;
        next_vertex_offset_ = saved_next_v;
        next_index_offset_  = saved_next_i;
        record_resource_error("update_static_mesh failed: GPU staging upload failed (existing mesh preserved)", out_error);
        return false;
    }

    uint32_t new_ml_off = 0u, new_ml_cnt = 0u;
    float new_sphere[4] = {0.0f, 0.0f, 0.0f, 1.0f};
    build_meshlets_for_mesh(verts, vert_count, indices, index_count, false,
                            new_ml_off, new_ml_cnt, new_sphere);
    uint32_t new_blas = T1_INVALID_INDEX;
    if (cfg_.max_tier >= QualityTier::T3) {
        new_blas = create_blas_for_mesh(new_voff, vert_count, new_ioff, index_count, false);
    }

    alloc.vertex_offset   = new_voff;
    alloc.vertex_count    = vert_count;
    alloc.vertex_capacity = new_vcap;
    alloc.index_offset    = new_ioff;
    alloc.index_count     = index_count;
    alloc.index_capacity  = new_icap;
    alloc.meshlet_offset  = new_ml_off;
    alloc.meshlet_count   = new_ml_cnt;
    alloc.blas_index      = new_blas;
    std::memcpy(alloc.bound_sphere, new_sphere, sizeof(new_sphere));
    alloc.default_mat_id  = verts[0].material_index;
    alloc.created_frame   = frame_counter_;
    upload_gpu_mesh_desc(mesh_id);

    if (never_rendered) {
        if (!old_already_reclaimed) {
            return_free_slice(free_vbo_slices_, next_vertex_offset_, old_voff, old_vcap);
            return_free_slice(free_ibo_slices_, next_index_offset_, old_ioff, old_icap);
        }
        if (old_blas != T1_INVALID_INDEX && old_blas < blases_.size()) {
            if (blases_[old_blas].as.handle != VK_NULL_HANDLE) {
                dev_->destroy_accel_struct(blases_[old_blas].as);
            }
            blases_[old_blas] = BlasEntry{};
            while (!blases_.empty() && blases_.back().as.handle == VK_NULL_HANDLE) {
                blases_.pop_back();
            }
            tlas_valid_content_ = false;
        }
    } else {
        DeferredAssetReclaim d{};
        d.retire_frame    = frame_counter_ + deferred_frame_window();
        d.retire_timeline = dev_->submitted_timeline();
        d.vbo_offset      = old_voff;
        d.vbo_capacity    = old_vcap;
        d.ibo_offset      = old_ioff;
        d.ibo_capacity    = old_icap;
        d.blas_index      = old_blas;
        deferred_reclaims_.push_back(d);
        ++total_deferred_enqueued_;
    }
    return true;
}

bool T1Renderer::update_static_mesh(T1MeshHandle handle,
                                    const ReifyVertex* verts, uint32_t vert_count,
                                    const uint32_t* indices, uint32_t index_count,
                                    std::string* out_error) {
    if (!is_valid_mesh_handle(handle)) {
        ++stale_handle_rejections_;
        record_resource_error("STALE_ASSET_HANDLE: update_static_mesh rejected stale or invalid handle", out_error);
        return false;
    }
    return update_static_mesh(handle.slot(), verts, vert_count, indices, index_count, out_error);
}

bool T1Renderer::unregister_static_mesh(uint32_t mesh_id, std::string* out_error) {
    if (!initialized_) {
        record_resource_error("unregister_static_mesh failed: renderer is not initialized", out_error);
        return false;
    }
    if (mesh_id >= meshes_.size() || !meshes_[mesh_id].alive || meshes_[mesh_id].is_skinned) {
        ++stale_handle_rejections_;
        record_resource_error("STALE_ASSET_HANDLE: unregister_static_mesh failed: invalid, already unregistered, or skinned mesh_id", out_error);
        return false;
    }
    auto& alloc = meshes_[mesh_id];
    const uint32_t voff           = alloc.vertex_offset;
    const uint32_t vcap           = (alloc.vertex_capacity > 0u) ? alloc.vertex_capacity : alloc.vertex_count;
    const uint32_t ioff           = alloc.index_offset;
    const uint32_t icap           = (alloc.index_capacity > 0u) ? alloc.index_capacity : alloc.index_count;
    const uint32_t blas           = alloc.blas_index;
    const bool     never_rendered = (alloc.created_frame == frame_counter_);

    alloc.alive           = false;
    alloc.pending_retire  = !never_rendered;
    alloc.generation      = t1_next_asset_gen(alloc.generation);
    alloc.vertex_offset   = 0u;
    alloc.vertex_count    = 0u;
    alloc.vertex_capacity = 0u;
    alloc.index_offset    = 0u;
    alloc.index_count     = 0u;
    alloc.index_capacity  = 0u;
    alloc.meshlet_offset  = 0u;
    alloc.meshlet_count   = 0u;
    alloc.blas_index      = T1_INVALID_INDEX;
    alloc.bound_sphere[0] = 0.0f; alloc.bound_sphere[1] = 0.0f;
    alloc.bound_sphere[2] = 0.0f; alloc.bound_sphere[3] = 0.0f;
    upload_gpu_mesh_desc(mesh_id);

    if (never_rendered) {
        return_free_slice(free_vbo_slices_, next_vertex_offset_, voff, vcap);
        return_free_slice(free_ibo_slices_, next_index_offset_, ioff, icap);
        if (blas != T1_INVALID_INDEX && blas < blases_.size()) {
            if (blases_[blas].as.handle != VK_NULL_HANDLE) {
                dev_->destroy_accel_struct(blases_[blas].as);
            }
            blases_[blas] = BlasEntry{};
            while (!blases_.empty() && blases_.back().as.handle == VK_NULL_HANDLE) {
                blases_.pop_back();
            }
            tlas_valid_content_ = false;
        }
        free_mesh_slots_.push_back(mesh_id);
    } else {
        DeferredAssetReclaim d{};
        d.retire_frame    = frame_counter_ + deferred_frame_window();
        d.retire_timeline = dev_->submitted_timeline();
        d.mesh_slot       = mesh_id;
        d.vbo_offset      = voff;
        d.vbo_capacity    = vcap;
        d.ibo_offset      = ioff;
        d.ibo_capacity    = icap;
        d.blas_index      = blas;
        deferred_reclaims_.push_back(d);
        ++total_deferred_enqueued_;
    }
    return true;
}

uint32_t T1Renderer::alloc_skinned_geom_lease(uint32_t ibo_off, uint32_t ibo_cap,
                                              uint32_t bind_off, uint32_t bind_cap) {
    SkinnedGeomLease lease{};
    lease.ibo_offset    = ibo_off;
    lease.ibo_capacity  = ibo_cap;
    lease.bind_offset   = bind_off;
    lease.bind_capacity = bind_cap;
    lease.refcount      = 1u;
    if (!free_skinned_geom_leases_.empty()) {
        const uint32_t id = free_skinned_geom_leases_.back();
        free_skinned_geom_leases_.pop_back();
        skinned_geom_leases_[id] = lease;
        return id;
    }
    const uint32_t id = static_cast<uint32_t>(skinned_geom_leases_.size());
    skinned_geom_leases_.push_back(lease);
    return id;
}

void T1Renderer::retain_skinned_geom_lease(uint32_t lease_id) noexcept {
    if (lease_id < skinned_geom_leases_.size() && skinned_geom_leases_[lease_id].refcount > 0u) {
        ++skinned_geom_leases_[lease_id].refcount;
    }
}

void T1Renderer::release_skinned_geom_lease(uint32_t& lease_id, DeferredAssetReclaim& out_reclaim) {
    if (lease_id == T1_INVALID_INDEX || lease_id >= skinned_geom_leases_.size()) {
        lease_id = T1_INVALID_INDEX;
        return;
    }
    auto& lease = skinned_geom_leases_[lease_id];
    if (lease.refcount > 0u) {
        --lease.refcount;
    }
    if (lease.refcount == 0u) {
        out_reclaim.ibo_offset       = lease.ibo_offset;
        out_reclaim.ibo_capacity     = lease.ibo_capacity;
        out_reclaim.skin_bind_offset = lease.bind_offset;
        out_reclaim.skin_bind_cap    = lease.bind_capacity;
        lease = SkinnedGeomLease{};
        free_skinned_geom_leases_.push_back(lease_id);
    }
    lease_id = T1_INVALID_INDEX;
}

uint32_t T1Renderer::alloc_morph_delta_lease(uint32_t offset, uint32_t capacity) {
    MorphDeltaLease lease{};
    lease.offset   = offset;
    lease.capacity = capacity;
    lease.refcount = 1u;
    if (!free_morph_delta_leases_.empty()) {
        const uint32_t id = free_morph_delta_leases_.back();
        free_morph_delta_leases_.pop_back();
        morph_delta_leases_[id] = lease;
        return id;
    }
    const uint32_t id = static_cast<uint32_t>(morph_delta_leases_.size());
    morph_delta_leases_.push_back(lease);
    return id;
}

void T1Renderer::retain_morph_delta_lease(uint32_t lease_id) noexcept {
    if (lease_id < morph_delta_leases_.size() && morph_delta_leases_[lease_id].refcount > 0u) {
        ++morph_delta_leases_[lease_id].refcount;
    }
}

void T1Renderer::release_morph_delta_lease(uint32_t& lease_id, DeferredAssetReclaim* attach_reclaim) {
    if (lease_id == T1_INVALID_INDEX || lease_id >= morph_delta_leases_.size()) {
        lease_id = T1_INVALID_INDEX;
        return;
    }
    auto& lease = morph_delta_leases_[lease_id];
    if (lease.refcount > 0u) {
        --lease.refcount;
    }
    if (lease.refcount == 0u) {
        if (lease.capacity > 0u) {
            if (attach_reclaim) {
                attach_reclaim->morph_delta_off = lease.offset;
                attach_reclaim->morph_delta_cap = lease.capacity;
            } else {
                DeferredAssetReclaim d{};
                d.retire_frame    = frame_counter_ + deferred_frame_window();
                d.retire_timeline = dev_->submitted_timeline();
                d.morph_delta_off = lease.offset;
                d.morph_delta_cap = lease.capacity;
                deferred_reclaims_.push_back(d);
                ++total_deferred_enqueued_;
            }
        }
        lease = MorphDeltaLease{};
        free_morph_delta_leases_.push_back(lease_id);
    }
    lease_id = T1_INVALID_INDEX;
}

bool T1Renderer::unregister_skinned_mesh(uint32_t mesh_id, std::string* out_error) {
    if (!initialized_) {
        record_resource_error("unregister_skinned_mesh failed: renderer is not initialized", out_error);
        return false;
    }
    if (mesh_id >= meshes_.size() || !meshes_[mesh_id].alive || !meshes_[mesh_id].is_skinned) {
        ++stale_handle_rejections_;
        record_resource_error("STALE_ASSET_HANDLE: unregister_skinned_mesh failed: invalid, already unregistered, or non-skinned mesh_id", out_error);
        return false;
    }
    auto& alloc = meshes_[mesh_id];
    const uint32_t skin_slot = alloc.skin_slot;
    const uint32_t voff = alloc.vertex_offset;
    const uint32_t vcap = (alloc.vertex_capacity > 0u) ? alloc.vertex_capacity : alloc.vertex_count;
    const uint32_t blas = alloc.blas_index;

    DeferredAssetReclaim d{};
    d.retire_frame    = frame_counter_ + deferred_frame_window();
    d.retire_timeline = dev_->submitted_timeline();
    d.mesh_slot       = mesh_id;
    d.skin_slot       = skin_slot;
    d.vbo_offset      = voff;
    d.vbo_capacity    = vcap;
    d.blas_index      = blas;

    if (skin_slot < skin_meshes_.size()) {
        auto& sk = skin_meshes_[skin_slot];
        d.skin_prev_offset = sk.prev_vertex_offset;
        d.skin_prev_cap    = (sk.prev_capacity > 0u) ? sk.prev_capacity : sk.vertex_count;
        release_skinned_geom_lease(sk.geom_lease_id, d);
        release_morph_delta_lease(sk.morph_lease_id, &d);
        sk.alive                = false;
        sk.morph_target_count   = 0u;
        sk.morph_delta_offset   = 0u;
        sk.morph_delta_capacity = 0u;
    }

    if (mesh_id < base_skin_seed_verts_.size()) {
        base_skin_seed_verts_[mesh_id].clear();
    }

    alloc.alive           = false;
    alloc.pending_retire  = true;
    alloc.is_skinned      = false;
    alloc.skin_slot       = T1_INVALID_INDEX;
    alloc.generation      = t1_next_asset_gen(alloc.generation);
    alloc.vertex_offset   = 0u;
    alloc.vertex_count    = 0u;
    alloc.vertex_capacity = 0u;
    alloc.index_offset    = 0u;
    alloc.index_count     = 0u;
    alloc.index_capacity  = 0u;
    alloc.meshlet_offset  = 0u;
    alloc.meshlet_count   = 0u;
    alloc.blas_index      = T1_INVALID_INDEX;
    alloc.bound_sphere[0] = 0.0f; alloc.bound_sphere[1] = 0.0f;
    alloc.bound_sphere[2] = 0.0f; alloc.bound_sphere[3] = 0.0f;
    upload_gpu_mesh_desc(mesh_id);

    deferred_reclaims_.push_back(d);
    ++total_deferred_enqueued_;
    return true;
}

bool T1Renderer::unregister_skinned_mesh(T1MeshHandle handle, std::string* out_error) {
    if (!is_valid_mesh_handle(handle)) {
        ++stale_handle_rejections_;
        record_resource_error("STALE_ASSET_HANDLE: unregister_skinned_mesh rejected stale or invalid handle", out_error);
        return false;
    }
    return unregister_skinned_mesh(handle.slot(), out_error);
}

bool T1Renderer::unload_mesh(T1MeshHandle handle, std::string* out_error) {
    if (!is_valid_mesh_handle(handle)) {
        ++stale_handle_rejections_;
        record_resource_error("STALE_ASSET_HANDLE: unload_mesh rejected stale or invalid handle", out_error);
        return false;
    }
    const uint32_t s = handle.slot();
    if (meshes_[s].is_skinned) {
        return unregister_skinned_mesh(s, out_error);
    }
    return unregister_static_mesh(s, out_error);
}

uint32_t T1Renderer::register_skinned_mesh(const T1SkinBindVertex* bind_verts, uint32_t vert_count,
                                           const uint32_t* indices, uint32_t index_count,
                                           uint32_t bone_count,
                                           std::string* out_error) {
    if (!bind_verts || vert_count == 0u) {
        record_resource_error("register_skinned_mesh failed: null data or zero vertex count", out_error);
        return T1_INVALID_INDEX;
    }
    std::vector<T1SkinBindVertex8> bind8(vert_count);
    for (uint32_t i = 0; i < vert_count; ++i) {
        bind8[i] = T1SkinBindVertex8::from_4bone(bind_verts[i]);
    }
    return register_skinned_mesh_8(bind8.data(), vert_count, indices, index_count, bone_count, out_error);
}

uint32_t T1Renderer::register_skinned_mesh_8(const T1SkinBindVertex8* bind_verts, uint32_t vert_count,
                                             const uint32_t* indices, uint32_t index_count,
                                             uint32_t bone_count,
                                             std::string* out_error) {
    const uint32_t prev_skin_cap = std::max(cfg_.max_skin_out_verts, cfg_.max_skin_bind_verts);
    if (!initialized_) {
        record_resource_error("register_skinned_mesh_8 failed: renderer is not initialized", out_error);
        return T1_INVALID_INDEX;
    }
    if (!bind_verts || !indices || vert_count == 0u || index_count == 0u) {
        record_resource_error("register_skinned_mesh_8 failed: null data or zero vertex/index count", out_error);
        return T1_INVALID_INDEX;
    }
    const bool reuse_mesh = !free_mesh_slots_.empty();
    const bool reuse_skin = !free_skin_slots_.empty();
    if ((!reuse_mesh && meshes_.size() >= cfg_.max_meshes) ||
        (!reuse_skin && skin_meshes_.size() >= cfg_.max_meshes)) {
        record_resource_error("register_skinned_mesh_8 failed: unified skinned mesh slot capacity exceeded", out_error);
        return T1_INVALID_INDEX;
    }

    const auto saved_vbo   = free_vbo_slices_;
    const auto saved_ibo   = free_ibo_slices_;
    const auto saved_sbind = free_skin_bind_slices_;
    const auto saved_sprev = free_skin_prev_slices_;
    const uint32_t saved_nv = next_vertex_offset_;
    const uint32_t saved_ni = next_index_offset_;
    const uint32_t saved_nb = next_skin_bind_off_;
    const uint32_t saved_np = next_skin_prev_off_;

    uint32_t voff = 0u, vcap = 0u, ioff = 0u, icap = 0u;
    uint32_t boff = 0u, bcap = 0u, poff = 0u, pcap = 0u;
    if (!alloc_buffer_slice(free_vbo_slices_, next_vertex_offset_, cfg_.max_vertices, vert_count, voff, vcap) ||
        !alloc_buffer_slice(free_ibo_slices_, next_index_offset_, cfg_.max_indices, index_count, ioff, icap) ||
        !alloc_buffer_slice(free_skin_bind_slices_, next_skin_bind_off_, cfg_.max_skin_bind_verts, vert_count, boff, bcap) ||
        !alloc_buffer_slice(free_skin_prev_slices_, next_skin_prev_off_, prev_skin_cap, vert_count, poff, pcap)) {
        free_vbo_slices_       = saved_vbo;
        free_ibo_slices_       = saved_ibo;
        free_skin_bind_slices_ = saved_sbind;
        free_skin_prev_slices_ = saved_sprev;
        next_vertex_offset_    = saved_nv;
        next_index_offset_     = saved_ni;
        next_skin_bind_off_    = saved_nb;
        next_skin_prev_off_    = saved_np;
        record_resource_error("register_skinned_mesh_8 failed: unified skinned mesh capacity exceeded", out_error);
        return T1_INVALID_INDEX;
    }

    uint32_t mesh_id = 0u;
    uint32_t gen     = 1u;
    if (reuse_mesh) {
        mesh_id = free_mesh_slots_.front();
        free_mesh_slots_.erase(free_mesh_slots_.begin());
        gen = (meshes_[mesh_id].generation == 0u) ? 1u : meshes_[mesh_id].generation;
    } else {
        mesh_id = static_cast<uint32_t>(meshes_.size());
    }
    uint32_t skin_slot = 0u;
    if (reuse_skin) {
        skin_slot = free_skin_slots_.front();
        free_skin_slots_.erase(free_skin_slots_.begin());
    } else {
        skin_slot = static_cast<uint32_t>(skin_meshes_.size());
    }

    // Reserve output slice in the EXACT SAME unified 64B ReifyVertex buffer!
    T1SkinMeshAllocation sk{};
    sk.skin_slot            = skin_slot;
    sk.mesh_id              = mesh_id;
    sk.bind_offset          = boff;
    sk.bind_capacity        = bcap;
    sk.vertex_count         = vert_count;
    sk.out_vertex_offset    = voff;
    sk.prev_vertex_offset   = poff;
    sk.prev_capacity        = pcap;
    sk.bone_count           = bone_count;
    sk.geom_lease_id        = alloc_skinned_geom_lease(ioff, icap, boff, bcap);
    sk.morph_lease_id       = T1_INVALID_INDEX;
    sk.owns_bind_and_ibo    = true;
    sk.alive                = true;

    T1MeshAllocation alloc{};
    alloc.mesh_id         = mesh_id;
    alloc.generation      = gen;
    alloc.vertex_offset   = voff;
    alloc.vertex_count    = vert_count;
    alloc.vertex_capacity = vcap;
    alloc.index_offset    = ioff;
    alloc.index_count     = index_count;
    alloc.index_capacity  = icap;
    alloc.alive           = true;
    alloc.pending_retire  = false;
    alloc.is_skinned      = true;
    alloc.skin_slot       = sk.skin_slot;
    alloc.default_mat_id  = bind_verts[0].material_index;

    (void)dev_->upload_buffer_async(skin_bind_buf_, bind_verts,
                                    static_cast<uint64_t>(vert_count) * sizeof(T1SkinBindVertex8),
                                    static_cast<uint64_t>(sk.bind_offset) * sizeof(T1SkinBindVertex8));

    // Seed unified VBO & prev VBO with bind pose vertices so BLAS & first-frame motion vectors are immediately valid
    std::vector<ReifyVertex> seed(vert_count);
    for (uint32_t i = 0; i < vert_count; ++i) {
        seed[i].pos[0]         = bind_verts[i].pos_u[0];
        seed[i].pos[1]         = bind_verts[i].pos_u[1];
        seed[i].pos[2]         = bind_verts[i].pos_u[2];
        seed[i].u              = bind_verts[i].pos_u[3];
        seed[i].norm[0]        = bind_verts[i].norm_v[0];
        seed[i].norm[1]        = bind_verts[i].norm_v[1];
        seed[i].norm[2]        = bind_verts[i].norm_v[2];
        seed[i].v              = bind_verts[i].norm_v[3];
        std::memcpy(seed[i].tangent, bind_verts[i].tangent, sizeof(float) * 4);
        seed[i].material_index = bind_verts[i].material_index;
        seed[i].rough_scale    = bind_verts[i].rough_scale;
        seed[i].metal_scale    = bind_verts[i].metal_scale;
        seed[i].ao             = bind_verts[i].ao;
    }
    (void)dev_->upload_buffer_async(unified_vbo_, seed.data(),
                                    static_cast<uint64_t>(vert_count) * sizeof(ReifyVertex),
                                    static_cast<uint64_t>(alloc.vertex_offset) * sizeof(ReifyVertex));
    (void)dev_->upload_buffer_async(unified_prev_vbo_, seed.data(),
                                    static_cast<uint64_t>(vert_count) * sizeof(ReifyVertex),
                                    static_cast<uint64_t>(sk.prev_vertex_offset) * sizeof(ReifyVertex));
    (void)dev_->upload_buffer_async(unified_ibo_, indices,
                                    static_cast<uint64_t>(index_count) * sizeof(uint32_t),
                                    static_cast<uint64_t>(alloc.index_offset) * sizeof(uint32_t));

    build_meshlets_for_mesh(seed.data(), vert_count, indices, index_count, true,
                            alloc.meshlet_offset, alloc.meshlet_count, alloc.bound_sphere);
    if (cfg_.max_tier >= QualityTier::T3) {
        alloc.blas_index = create_blas_for_mesh(alloc.vertex_offset, vert_count,
                                                alloc.index_offset, index_count, true);
    }

    if (base_skin_seed_verts_.size() <= alloc.mesh_id) {
        base_skin_seed_verts_.resize(alloc.mesh_id + 1u);
    }
    base_skin_seed_verts_[alloc.mesh_id] = std::move(seed);

    if (reuse_skin) {
        skin_meshes_[skin_slot] = sk;
    } else {
        skin_meshes_.push_back(sk);
    }
    if (reuse_mesh) {
        meshes_[mesh_id] = alloc;
    } else {
        meshes_.push_back(alloc);
    }
    upload_gpu_mesh_desc(alloc.mesh_id);
    return alloc.mesh_id;
}

bool T1Renderer::set_mesh_morph_targets(uint32_t mesh_id,
                                        const T1MorphTargetDesc* targets,
                                        uint32_t target_count,
                                        std::string* out_error) {
    if (!initialized_) {
        record_resource_error("set_mesh_morph_targets failed: renderer is not initialized", out_error);
        return false;
    }
    if (mesh_id >= meshes_.size() || !meshes_[mesh_id].alive || !meshes_[mesh_id].is_skinned) {
        record_resource_error("set_mesh_morph_targets failed: mesh_id is invalid or not a skinned/deformable mesh", out_error);
        return false;
    }
    if (target_count > T1_MAX_MORPH_TARGETS) {
        record_resource_error("set_mesh_morph_targets failed: target_count exceeds T1_MAX_MORPH_TARGETS (64)", out_error);
        return false;
    }
    auto& sk = skin_meshes_[meshes_[mesh_id].skin_slot];
    if (target_count == 0u || !targets) {
        release_morph_delta_lease(sk.morph_lease_id, nullptr);
        sk.morph_target_count   = 0u;
        sk.morph_delta_offset   = 0u;
        sk.morph_delta_capacity = 0u;
        upload_gpu_mesh_desc(mesh_id);
        return true;
    }
    const uint32_t vcnt = sk.vertex_count;
    const uint64_t total_elems_u64 = static_cast<uint64_t>(target_count) * static_cast<uint64_t>(vcnt);
    if (total_elems_u64 == 0u || total_elems_u64 > 0x0FFFFFFFull) {
        record_resource_error("set_mesh_morph_targets failed: invalid vertex/target element count", out_error);
        return false;
    }
    for (uint32_t t = 0u; t < target_count; ++t) {
        if (targets[t].deltas.size() != vcnt) {
            record_resource_error("set_mesh_morph_targets failed: target delta count does not match mesh vertex_count", out_error);
            return false;
        }
    }

    const uint32_t total_elems = static_cast<uint32_t>(total_elems_u64);
    uint32_t base_off = 0u;
    uint32_t base_cap = 0u;
    if (!alloc_buffer_slice(free_morph_delta_slices_, next_morph_delta_off_, morph_delta_cap_,
                            total_elems, base_off, base_cap)) {
        const uint64_t needed_cap_u64 = static_cast<uint64_t>(next_morph_delta_off_) + total_elems;
        const uint32_t new_cap = static_cast<uint32_t>(
            std::max<uint64_t>(needed_cap_u64, static_cast<uint64_t>(morph_delta_cap_) * 2ull));
        vkDeviceWaitIdle(dev_->device());
        BufferHandle new_buf = dev_->create_buffer({
            "t1_morph_deltas",
            static_cast<uint64_t>(new_cap) * sizeof(T1MorphDelta),
            BufferUsage::Storage | BufferUsage::TransferDst | BufferUsage::TransferSrc,
            MemoryHint::DeviceLocal
        }, 0);
        if (!new_buf) {
            record_resource_error("set_mesh_morph_targets failed: GPU morph delta buffer allocation failed", out_error);
            return false;
        }
        if (next_morph_delta_off_ > 0u) {
            VkCommandBuffer scmd = dev_->begin_setup_cmd();
            VkBufferCopy cpy{0u, 0u, static_cast<uint64_t>(next_morph_delta_off_) * sizeof(T1MorphDelta)};
            vkCmdCopyBuffer(scmd, dev_->get_buffer(morph_delta_buf_).buf, dev_->get_buffer(new_buf).buf, 1u, &cpy);
            dev_->end_setup_cmd(scmd);
        }
        dev_->destroy_buffer(morph_delta_buf_);
        morph_delta_buf_ = new_buf;
        morph_delta_cap_ = new_cap;

        VkDescriptorBufferInfo sb_mdel{dev_->get_buffer(morph_delta_buf_).buf, 0, VK_WHOLE_SIZE};
        for (VkDescriptorSet ds : ds_skin_) {
            if (!ds) continue;
            VkWriteDescriptorSet w{
                VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, ds, 6u, 0u, 1u,
                VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, nullptr, &sb_mdel, nullptr
            };
            vkUpdateDescriptorSets(dev_->device(), 1u, &w, 0u, nullptr);
        }
        base_off = next_morph_delta_off_;
        base_cap = total_elems;
        next_morph_delta_off_ += total_elems;
    }

    for (uint32_t t = 0u; t < target_count; ++t) {
        const uint64_t dst_off = static_cast<uint64_t>(base_off + t * vcnt) * sizeof(T1MorphDelta);
        (void)dev_->upload_buffer_async(morph_delta_buf_, targets[t].deltas.data(),
                                        static_cast<uint64_t>(vcnt) * sizeof(T1MorphDelta), dst_off);
    }
    release_morph_delta_lease(sk.morph_lease_id, nullptr);
    sk.morph_lease_id       = alloc_morph_delta_lease(base_off, base_cap);
    sk.morph_delta_offset   = base_off;
    sk.morph_delta_capacity = base_cap;
    sk.morph_target_count   = target_count;
    has_any_morph_mesh_     = true;

    // Expand bounding sphere slightly to avoid false frustum culling when morphs displace silhouette
    float max_disp = 0.0f;
    for (uint32_t t = 0u; t < target_count; ++t) {
        for (uint32_t v = 0u; v < vcnt; ++v) {
            const auto& d = targets[t].deltas[v];
            const float l = std::sqrt(d.delta_pos[0]*d.delta_pos[0] +
                                      d.delta_pos[1]*d.delta_pos[1] +
                                      d.delta_pos[2]*d.delta_pos[2]);
            if (l > max_disp) max_disp = l;
        }
    }
    meshes_[mesh_id].bound_sphere[3] += max_disp * 1.25f;
    upload_gpu_mesh_desc(mesh_id);
    return true;
}

uint32_t T1Renderer::mesh_morph_target_count(uint32_t mesh_id) const noexcept {
    if (mesh_id >= meshes_.size() || !meshes_[mesh_id].alive || !meshes_[mesh_id].is_skinned) return 0u;
    const uint32_t s = meshes_[mesh_id].skin_slot;
    if (s >= skin_meshes_.size() || !skin_meshes_[s].alive) return 0u;
    return skin_meshes_[s].morph_target_count;
}

uint32_t T1Renderer::clone_skinned_mesh_slot(uint32_t base_skin_mesh_id,
                                             std::string* out_error) {
    if (!initialized_) {
        record_resource_error("clone_skinned_mesh_slot failed: renderer is not initialized", out_error);
        return T1_INVALID_INDEX;
    }
    if (base_skin_mesh_id >= meshes_.size() || !meshes_[base_skin_mesh_id].alive || !meshes_[base_skin_mesh_id].is_skinned) {
        record_resource_error("clone_skinned_mesh_slot failed: invalid or non-skinned base mesh id", out_error);
        return T1_INVALID_INDEX;
    }
    const T1MeshAllocation     base_m  = meshes_[base_skin_mesh_id];
    const T1SkinMeshAllocation base_sk = skin_meshes_[base_m.skin_slot];
    const uint32_t prev_skin_cap = std::max(cfg_.max_skin_out_verts, cfg_.max_skin_bind_verts);
    const bool reuse_mesh = !free_mesh_slots_.empty();
    const bool reuse_skin = !free_skin_slots_.empty();
    if ((!reuse_mesh && meshes_.size() >= cfg_.max_meshes) ||
        (!reuse_skin && skin_meshes_.size() >= cfg_.max_meshes)) {
        record_resource_error("clone_skinned_mesh_slot failed: unified mesh/skin slot capacity exceeded", out_error);
        return T1_INVALID_INDEX;
    }

    const auto saved_vbo   = free_vbo_slices_;
    const auto saved_sprev = free_skin_prev_slices_;
    const uint32_t saved_nv = next_vertex_offset_;
    const uint32_t saved_np = next_skin_prev_off_;
    uint32_t voff = 0u, vcap = 0u, poff = 0u, pcap = 0u;
    if (!alloc_buffer_slice(free_vbo_slices_, next_vertex_offset_, cfg_.max_vertices, base_m.vertex_count, voff, vcap) ||
        !alloc_buffer_slice(free_skin_prev_slices_, next_skin_prev_off_, prev_skin_cap, base_m.vertex_count, poff, pcap)) {
        free_vbo_slices_       = saved_vbo;
        free_skin_prev_slices_ = saved_sprev;
        next_vertex_offset_    = saved_nv;
        next_skin_prev_off_    = saved_np;
        record_resource_error("clone_skinned_mesh_slot failed: unified mesh/skin capacity exceeded", out_error);
        return T1_INVALID_INDEX;
    }

    uint32_t mesh_id = 0u;
    uint32_t gen     = 1u;
    if (reuse_mesh) {
        mesh_id = free_mesh_slots_.front();
        free_mesh_slots_.erase(free_mesh_slots_.begin());
        gen = (meshes_[mesh_id].generation == 0u) ? 1u : meshes_[mesh_id].generation;
    } else {
        mesh_id = static_cast<uint32_t>(meshes_.size());
    }
    uint32_t skin_slot = 0u;
    if (reuse_skin) {
        skin_slot = free_skin_slots_.front();
        free_skin_slots_.erase(free_skin_slots_.begin());
    } else {
        skin_slot = static_cast<uint32_t>(skin_meshes_.size());
    }

    T1SkinMeshAllocation sk = base_sk;
    sk.skin_slot            = skin_slot;
    sk.mesh_id              = mesh_id;
    sk.out_vertex_offset    = voff;
    sk.prev_vertex_offset   = poff;
    sk.prev_capacity        = pcap;
    sk.owns_bind_and_ibo    = false;
    sk.alive                = true;
    retain_skinned_geom_lease(sk.geom_lease_id);
    retain_morph_delta_lease(sk.morph_lease_id);

    T1MeshAllocation alloc = base_m;
    alloc.mesh_id          = mesh_id;
    alloc.generation       = gen;
    alloc.vertex_offset    = voff;
    alloc.vertex_capacity  = vcap;
    alloc.alive            = true;
    alloc.pending_retire   = false;
    alloc.skin_slot        = sk.skin_slot;
    alloc.blas_index       = T1_INVALID_INDEX;

    // Seed bind-pose vertices via AsyncUploadRing (0 sync fence stalls even when cloning 1,000+ actors!)
    const uint64_t bytes   = static_cast<uint64_t>(base_m.vertex_count) * sizeof(ReifyVertex);
    const uint64_t dst_off = static_cast<uint64_t>(alloc.vertex_offset) * sizeof(ReifyVertex);
    const uint64_t prv_off = static_cast<uint64_t>(sk.prev_vertex_offset) * sizeof(ReifyVertex);
    if (base_skin_mesh_id < base_skin_seed_verts_.size() &&
        base_skin_seed_verts_[base_skin_mesh_id].size() == base_m.vertex_count) {
        const auto* seed_ptr = base_skin_seed_verts_[base_skin_mesh_id].data();
        (void)dev_->upload_buffer_async(unified_vbo_, seed_ptr, bytes, dst_off);
        (void)dev_->upload_buffer_async(unified_prev_vbo_, seed_ptr, bytes, prv_off);
    } else {
        const uint64_t src_off = static_cast<uint64_t>(base_m.vertex_offset) * sizeof(ReifyVertex);
        VkCommandBuffer cmd = dev_->begin_setup_cmd();
        VkBufferCopy cpy_v{src_off, dst_off, bytes};
        VkBufferCopy cpy_p{src_off, prv_off, bytes};
        vkCmdCopyBuffer(cmd, dev_->get_buffer(unified_vbo_).buf, dev_->get_buffer(unified_vbo_).buf, 1, &cpy_v);
        vkCmdCopyBuffer(cmd, dev_->get_buffer(unified_vbo_).buf, dev_->get_buffer(unified_prev_vbo_).buf, 1, &cpy_p);
        dev_->end_setup_cmd(cmd);
    }

    if (cfg_.max_tier >= QualityTier::T3) {
        alloc.blas_index = create_blas_for_mesh(alloc.vertex_offset, alloc.vertex_count,
                                                alloc.index_offset, alloc.index_count, true);
    }

    if (reuse_skin) {
        skin_meshes_[skin_slot] = sk;
    } else {
        skin_meshes_.push_back(sk);
    }
    if (reuse_mesh) {
        meshes_[mesh_id] = alloc;
    } else {
        meshes_.push_back(alloc);
    }
    upload_gpu_mesh_desc(alloc.mesh_id);
    return alloc.mesh_id;
}

bool T1Renderer::set_active_tier(QualityTier tier) {
    if (tier > cfg_.max_tier) return false;
    if (active_tier_ != tier) {
        active_tier_ = tier;
        reset_temporal_history();
    }
    return true;
}

void T1Renderer::reset_temporal_history() {
    temporal_frame_idx_     = 0u;
    temporal_reset_pending_ = true;
    t1_taa_hist_valid_      = false;
    prev_jitter_ndc_[0]     = 0.0f;
    prev_jitter_ndc_[1]     = 0.0f;
    instance_prev_generation_.clear();
}

bool T1Renderer::set_aa_mode(T1AaMode mode, std::string* out_error) {
    (void)out_error;
    if (aa_mode_ != mode) {
        aa_mode_ = mode;
        t1_taa_hist_valid_ = false;
        reset_temporal_history();
    }
    return true;
}

void T1Renderer::sync_material_gpu(uint32_t mat_id) {
    if (!initialized_ || mat_id >= materials_.size()) return;
    T1PbrMaterial gpu_mat = materials_[mat_id];
    const uint32_t slot = gpu_mat.custom_shader_slot;
    gpu_mat.custom_pad = (slot >= 1u && slot <= T1_MAX_CUSTOM_MATERIAL_SLOTS &&
                          (active_custom_mat_slot_mask_ & (1u << slot)) != 0u) ? 1u : 0u;
    (void)dev_->upload_buffer_async(material_buf_, &gpu_mat, sizeof(T1PbrMaterial),
                                    static_cast<uint64_t>(mat_id) * sizeof(T1PbrMaterial));
}

uint32_t T1Renderer::register_material(const T1PbrMaterial& mat, std::string* out_error) {
    if (!initialized_) {
        record_resource_error("register_material failed: renderer is not initialized", out_error);
        return T1_INVALID_INDEX;
    }
    if (materials_.size() >= cfg_.max_materials) {
        record_resource_error("register_material failed: material table capacity (" +
                              std::to_string(cfg_.max_materials) + ") exceeded", out_error);
        return T1_INVALID_INDEX;
    }
    const uint32_t id = static_cast<uint32_t>(materials_.size());
    T1PbrMaterial norm_mat = t1_normalize_material(mat);
    if (t1_mat_is_translucent(norm_mat)) has_any_translucent_mat_ = true;
    materials_.push_back(norm_mat);
    sync_material_gpu(id);
    return id;
}

void T1Renderer::update_material(uint32_t mat_id, const T1PbrMaterial& mat) {
    if (mat_id >= materials_.size()) {
        record_resource_error("update_material failed: mat_id " + std::to_string(mat_id) +
                              " out of range (" + std::to_string(materials_.size()) + ")", nullptr);
        return;
    }
    T1PbrMaterial norm_mat = t1_normalize_material(mat);
    materials_[mat_id] = norm_mat;
    has_any_translucent_mat_ = false;
    for (const auto& m : materials_) {
        if (t1_mat_is_translucent(m)) {
            has_any_translucent_mat_ = true;
            break;
        }
    }
    sync_material_gpu(mat_id);
}

void T1Renderer::set_material_surf_program(uint32_t mat_id, const AeSurfProgram256& prog, bool enable_flag) {
    if (mat_id >= materials_.size() || mat_id >= cfg_.max_materials) return;
    (void)dev_->upload_buffer_async(surf_program_buf_, &prog, sizeof(AeSurfProgram256),
                                    static_cast<uint64_t>(mat_id) * sizeof(AeSurfProgram256));
    if (enable_flag) {
        materials_[mat_id].flags |= (T1_MAT_FLAG_SURF_PROGRAM | T1_MAT_FLAG_GEO_VERTEX_ATTRS);
        sync_material_gpu(mat_id);
    }
}

void T1Renderer::upload_frame_morph_weights(uint32_t ring_s, const T1FrameRecorder& rec) {
    if (!has_any_morph_mesh_ || skin_meshes_.empty()) return;
    auto& fb = frame_bufs_[ring_s];
    auto* meta_dst = static_cast<T1SkinMorphMetaGpu*>(dev_->get_buffer(fb.skin_morph_meta).mapped);
    auto* wgt_dst  = static_cast<float*>(dev_->get_buffer(fb.morph_weights).mapped);
    if (!meta_dst || !wgt_dst) return;

    const auto& wmap = rec.morph_weights_map();
    uint32_t cursor = 0u;
    const size_t scnt = std::min<size_t>(skin_meshes_.size(), cfg_.max_meshes);
    for (size_t s = 0u; s < scnt; ++s) {
        const auto& sk = skin_meshes_[s];
        T1SkinMorphMetaGpu m{};
        if (!sk.alive) {
            meta_dst[s] = m;
            continue;
        }
        m.morph_delta_offset = sk.morph_delta_offset;
        if (sk.morph_target_count > 0u) {
            auto it = wmap.find(sk.mesh_id);
            if (it != wmap.end() && !it->second.curr.empty()) {
                const uint32_t n = std::min<uint32_t>(
                    sk.morph_target_count,
                    static_cast<uint32_t>(it->second.curr.size()));
                if (cursor + n * 2u <= morph_weights_cap_) {
                    m.morph_target_count = n;
                    m.weight_offset      = cursor;
                    std::memcpy(wgt_dst + cursor, it->second.curr.data(), n * sizeof(float));
                    cursor += n;
                    m.prev_weight_offset = cursor;
                    if (it->second.prev.size() >= n) {
                        std::memcpy(wgt_dst + cursor, it->second.prev.data(), n * sizeof(float));
                    } else {
                        std::memcpy(wgt_dst + cursor, it->second.curr.data(), n * sizeof(float));
                    }
                    cursor += n;
                }
            }
        }
        meta_dst[s] = m;
    }
}

void T1Renderer::upload_batched_view_morph_weights(VkCommandBuffer cmd, uint32_t ring_s,
                                                   const T1FrameRecorder& rec, uint32_t& io_weight_cursor) {
    if (!has_any_morph_mesh_ || skin_meshes_.empty()) return;
    auto& fb = frame_bufs_[ring_s];
    auto* wgt_dst = static_cast<float*>(dev_->get_buffer(fb.morph_weights).mapped);
    if (!wgt_dst) return;

    const auto& wmap = rec.morph_weights_map();
    const size_t scnt = std::min<size_t>(skin_meshes_.size(), cfg_.max_meshes);
    std::vector<T1SkinMorphMetaGpu> view_meta(scnt);
    std::vector<float> view_weights;

    for (size_t s = 0u; s < scnt; ++s) {
        const auto& sk = skin_meshes_[s];
        T1SkinMorphMetaGpu m{};
        if (!sk.alive) {
            view_meta[s] = m;
            continue;
        }
        m.morph_delta_offset = sk.morph_delta_offset;
        if (sk.morph_target_count > 0u) {
            auto it = wmap.find(sk.mesh_id);
            if (it != wmap.end() && !it->second.curr.empty()) {
                const uint32_t n = std::min<uint32_t>(
                    sk.morph_target_count,
                    static_cast<uint32_t>(it->second.curr.size()));
                if (view_weights.size() + static_cast<size_t>(n) * 2u <= morph_weights_cap_) {
                    m.morph_target_count = n;
                    m.weight_offset      = static_cast<uint32_t>(view_weights.size());
                    view_weights.insert(view_weights.end(), it->second.curr.begin(), it->second.curr.begin() + n);
                    m.prev_weight_offset = static_cast<uint32_t>(view_weights.size());
                    if (it->second.prev.size() >= n) {
                        view_weights.insert(view_weights.end(), it->second.prev.begin(), it->second.prev.begin() + n);
                    } else {
                        view_weights.insert(view_weights.end(), it->second.curr.begin(), it->second.curr.begin() + n);
                    }
                }
            }
        }
        view_meta[s] = m;
    }

    if (!view_weights.empty()) {
        const uint32_t need = static_cast<uint32_t>(view_weights.size());
        if (io_weight_cursor + need <= morph_weights_cap_) {
            const uint32_t base_off = io_weight_cursor;
            std::memcpy(wgt_dst + base_off, view_weights.data(), view_weights.size() * sizeof(float));
            for (auto& m : view_meta) {
                if (m.morph_target_count > 0u) {
                    m.weight_offset      += base_off;
                    m.prev_weight_offset += base_off;
                }
            }
            io_weight_cursor += need;
        } else {
            // Extreme multi-view batch exceeding single-buffer slice budget: stream in-order at offset 0.
            cmd_update_buffer_chunked(cmd, dev_->get_buffer(fb.morph_weights).buf, 0,
                                      view_weights.data(),
                                      static_cast<VkDeviceSize>(view_weights.size()) * sizeof(float));
        }
    }

    if (!view_meta.empty()) {
        cmd_update_buffer_chunked(cmd, dev_->get_buffer(fb.skin_morph_meta).buf, 0,
                                  view_meta.data(),
                                  static_cast<VkDeviceSize>(view_meta.size()) * sizeof(T1SkinMorphMetaGpu));
    }
}

void T1Renderer::apply_material_texture_descriptor_ring(uint32_t ring_s, uint32_t slot, VkImageView view, VkSampler sampler) {
    if (slot >= max_bindless_textures_ || !dev_) return;
    VkDescriptorImageInfo ii{sampler, view, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL};
    auto upd = [&](const std::vector<VkDescriptorSet>& sets, uint32_t binding) {
        if (ring_s >= sets.size() || !sets[ring_s]) return;
        VkWriteDescriptorSet w{};
        w.sType           = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
        w.dstSet          = sets[ring_s];
        w.dstBinding      = binding;
        w.dstArrayElement = slot;
        w.descriptorCount = 1;
        w.descriptorType  = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER;
        w.pImageInfo      = &ii;
        vkUpdateDescriptorSets(dev_->device(), 1, &w, 0, nullptr);
    };
    upd(ds_raster_, 3u);
    upd(ds_local_shadow_draw_, 3u);
    if (t1_trans_ready_) {
        upd(ds_t1_trans_, 3u);
    }
    if (cfg_.max_tier >= QualityTier::T2) {
        upd(ds_t2_visbuf_[0], 12u);
        upd(ds_t2_visbuf_[1], 12u);
        upd(ds_t2_resolve_, 10u);
    }
    if (cfg_.max_tier >= QualityTier::T3) {
        upd(ds_t3_rq_shadow_[0], 12u);
        upd(ds_t3_rq_shadow_[1], 12u);
        upd(ds_t3_gi_trace_[0], 8u);
        upd(ds_t3_gi_trace_[1], 8u);
        upd(ds_t3_trans_, 9u);
    }
}

void T1Renderer::apply_ui_texture_descriptor_ring(uint32_t ring_s, uint32_t slot, VkImageView view, VkSampler sampler) {
    if (slot >= T1_MAX_UI_TEXTURES || !dev_ || ring_s >= ds_ui_.size() || !ds_ui_[ring_s]) return;
    VkDescriptorImageInfo ii{sampler, view, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL};
    VkWriteDescriptorSet w{};
    w.sType           = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
    w.dstSet          = ds_ui_[ring_s];
    w.dstBinding      = 2;
    w.dstArrayElement = slot;
    w.descriptorCount = 1;
    w.descriptorType  = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER;
    w.pImageInfo      = &ii;
    vkUpdateDescriptorSets(dev_->device(), 1, &w, 0, nullptr);
}

void T1Renderer::enqueue_material_descriptor_update(uint32_t slot, VkImageView view, VkSampler sampler) {
    if (frame_counter_ == 0u || pending_desc_updates_.empty()) {
        update_material_texture_descriptor(slot, view, sampler);
        return;
    }
    for (auto& q : pending_desc_updates_) {
        bool replaced = false;
        for (auto& entry : q) {
            if (!entry.is_ui && entry.slot == slot) {
                entry.view    = view;
                entry.sampler = sampler;
                replaced      = true;
                break;
            }
        }
        if (!replaced) {
            q.push_back(PendingDescUpdate{false, slot, view, sampler});
        }
    }
}

void T1Renderer::enqueue_ui_descriptor_update(uint32_t slot, VkImageView view, VkSampler sampler) {
    if (frame_counter_ == 0u || pending_desc_updates_.empty()) {
        update_ui_texture_descriptor(slot, view, sampler);
        return;
    }
    for (auto& q : pending_desc_updates_) {
        bool replaced = false;
        for (auto& entry : q) {
            if (entry.is_ui && entry.slot == slot) {
                entry.view    = view;
                entry.sampler = sampler;
                replaced      = true;
                break;
            }
        }
        if (!replaced) {
            q.push_back(PendingDescUpdate{true, slot, view, sampler});
        }
    }
}

void T1Renderer::flush_pending_descriptor_updates(uint32_t ring_s) {
    if (ring_s >= pending_desc_updates_.size() || pending_desc_updates_[ring_s].empty()) return;
    for (const auto& u : pending_desc_updates_[ring_s]) {
        if (u.is_ui) {
            apply_ui_texture_descriptor_ring(ring_s, u.slot, u.view, u.sampler);
        } else {
            apply_material_texture_descriptor_ring(ring_s, u.slot, u.view, u.sampler);
        }
    }
    pending_desc_updates_[ring_s].clear();
}

void T1Renderer::update_material_texture_descriptor(uint32_t slot, VkImageView view, VkSampler sampler) {
    if (slot >= max_bindless_textures_ || !dev_) return;
    const uint32_t ring_n = dev_->frames_in_flight();
    for (uint32_t s = 0u; s < ring_n; ++s) {
        apply_material_texture_descriptor_ring(s, slot, view, sampler);
    }
}

void T1Renderer::update_ui_texture_descriptor(uint32_t slot, VkImageView view, VkSampler sampler) {
    if (slot >= T1_MAX_UI_TEXTURES || !dev_) return;
    const uint32_t ring_n = dev_->frames_in_flight();
    for (uint32_t s = 0u; s < ring_n; ++s) {
        apply_ui_texture_descriptor_ring(s, slot, view, sampler);
    }
}

bool T1Renderer::unload_material_texture(uint32_t tex_slot, std::string* out_error) {
    if (!initialized_) {
        record_resource_error("unload_material_texture failed: renderer is not initialized", out_error);
        return false;
    }
    if (tex_slot >= mat_textures_.size() || tex_slot >= mat_texture_alive_.size() ||
        !mat_texture_alive_[tex_slot] || !mat_textures_[tex_slot]) {
        ++stale_handle_rejections_;
        record_resource_error("STALE_ASSET_HANDLE: unload_material_texture rejected invalid or already unloaded slot", out_error);
        return false;
    }
    TextureHandle old_th = mat_textures_[tex_slot];
    mat_textures_[tex_slot]      = {};
    mat_texture_alive_[tex_slot] = 0u;
    mat_texture_gens_[tex_slot]  = t1_next_asset_gen(mat_texture_gens_[tex_slot]);

    const auto& def_white = dev_->get_texture(default_white_tex_);
    enqueue_material_descriptor_update(tex_slot, def_white.view, dev_->linear_sampler());

    DeferredAssetReclaim d{};
    d.retire_frame    = frame_counter_ + deferred_frame_window();
    d.retire_timeline = dev_->submitted_timeline();
    d.mat_tex_slot    = tex_slot;
    d.tex_handle      = old_th;
    deferred_reclaims_.push_back(d);
    ++total_deferred_enqueued_;
    return true;
}

bool T1Renderer::unload_texture(T1TextureHandle handle, std::string* out_error) {
    if (!is_valid_texture_handle(handle)) {
        ++stale_handle_rejections_;
        record_resource_error("STALE_ASSET_HANDLE: unload_texture rejected stale or invalid handle", out_error);
        return false;
    }
    return unload_material_texture(handle.slot(), out_error);
}

uint32_t T1Renderer::upload_material_texture_rgba8(const uint8_t* rgba8, uint32_t w, uint32_t h, const char* name, std::string* out_error) {
    if (!initialized_) {
        record_resource_error("upload_material_texture_rgba8 failed: renderer is not initialized", out_error);
        return T1_INVALID_INDEX;
    }
    if (!rgba8 || w == 0u || h == 0u) {
        record_resource_error("upload_material_texture_rgba8 failed: null pixel data or zero dimensions (" +
                              std::to_string(w) + "x" + std::to_string(h) + ")", out_error);
        return T1_INVALID_INDEX;
    }
    const bool reuse_slot = !free_mat_texture_slots_.empty();
    if (!reuse_slot && mat_textures_.size() >= max_bindless_textures_) {
        record_resource_error("upload_material_texture_rgba8 failed: bindless texture capacity (" +
                              std::to_string(max_bindless_textures_) + ") exceeded", out_error);
        return T1_INVALID_INDEX;
    }
    TextureHandle th = dev_->create_texture({name, Format::RGBA8Unorm, w, h, 1, 1,
        TextureUsage::Sampled | TextureUsage::TransferDst, MemoryHint::DeviceLocal}, 1, 4);
    if (!th || !dev_->upload_texture_rgba8_async(th, rgba8, w, h)) {
        if (th) dev_->destroy_texture(th);
        record_resource_error("upload_material_texture_rgba8 failed: GPU upload failed for '" +
                              std::string(name ? name : "mat_tex") + "'", out_error);
        return T1_INVALID_INDEX;
    }
    uint32_t slot = 0u;
    if (reuse_slot) {
        slot = free_mat_texture_slots_.front();
        free_mat_texture_slots_.erase(free_mat_texture_slots_.begin());
        mat_textures_[slot]      = th;
        mat_texture_alive_[slot] = 1u;
    } else {
        slot = static_cast<uint32_t>(mat_textures_.size());
        mat_textures_.push_back(th);
        mat_texture_gens_.push_back(1u);
        mat_texture_alive_.push_back(1u);
    }
    enqueue_material_descriptor_update(slot, dev_->get_texture(th).view, dev_->linear_sampler());
    return slot;
}

uint32_t T1Renderer::upload_material_texture_bc7(const uint8_t* bc7_bytes, uint64_t byte_len, uint32_t w, uint32_t h, const char* name, std::string* out_error) {
    if (!initialized_) {
        record_resource_error("upload_material_texture_bc7 failed: renderer is not initialized", out_error);
        return T1_INVALID_INDEX;
    }
    if (!bc7_bytes || byte_len == 0u || w == 0u || h == 0u) {
        record_resource_error("upload_material_texture_bc7 failed: null BC7 data or zero dimensions (" +
                              std::to_string(w) + "x" + std::to_string(h) + ")", out_error);
        return T1_INVALID_INDEX;
    }
    const bool reuse_slot = !free_mat_texture_slots_.empty();
    if (!reuse_slot && mat_textures_.size() >= max_bindless_textures_) {
        record_resource_error("upload_material_texture_bc7 failed: bindless texture capacity (" +
                              std::to_string(max_bindless_textures_) + ") exceeded", out_error);
        return T1_INVALID_INDEX;
    }
    TextureHandle th = dev_->create_texture({name, Format::BC7Unorm, w, h, 1, 1,
        TextureUsage::Sampled | TextureUsage::TransferDst, MemoryHint::DeviceLocal}, 1, 4);
    if (!th || !dev_->upload_texture_bytes_async(th, bc7_bytes, byte_len, w, h)) {
        if (th) dev_->destroy_texture(th);
        record_resource_error("upload_material_texture_bc7 failed: GPU upload failed for '" +
                              std::string(name ? name : "mat_tex_bc7") + "'", out_error);
        return T1_INVALID_INDEX;
    }
    uint32_t slot = 0u;
    if (reuse_slot) {
        slot = free_mat_texture_slots_.front();
        free_mat_texture_slots_.erase(free_mat_texture_slots_.begin());
        mat_textures_[slot]      = th;
        mat_texture_alive_[slot] = 1u;
    } else {
        slot = static_cast<uint32_t>(mat_textures_.size());
        mat_textures_.push_back(th);
        mat_texture_gens_.push_back(1u);
        mat_texture_alive_.push_back(1u);
    }
    enqueue_material_descriptor_update(slot, dev_->get_texture(th).view, dev_->linear_sampler());
    return slot;
}

bool T1Renderer::upload_ui_texture_rgba8(uint32_t slot, const uint8_t* rgba8, uint32_t w, uint32_t h, const char* name) {
    if (!initialized_ || slot >= T1_MAX_UI_TEXTURES || !rgba8 || w == 0u || h == 0u) {
        record_resource_error("upload_ui_texture_rgba8 failed: invalid slot (" + std::to_string(slot) +
                              "/" + std::to_string(T1_MAX_UI_TEXTURES) + ") or null/zero image", nullptr);
        return false;
    }
    // Atomic COW replacement: create & upload NEW texture FIRST so failure leaves existing ui_textures_[slot] intact!
    TextureHandle th = dev_->create_texture({name, Format::RGBA8Unorm, w, h, 1, 1,
        TextureUsage::Sampled | TextureUsage::TransferDst, MemoryHint::DeviceLocal}, 1, 4);
    if (!th || !dev_->upload_texture_rgba8_async(th, rgba8, w, h)) {
        if (th) dev_->destroy_texture(th);
        record_resource_error("upload_ui_texture_rgba8 failed: GPU upload failed (existing UI texture preserved)", nullptr);
        return false;
    }
    TextureHandle old_th = ui_textures_[slot];
    ui_textures_[slot]          = th;
    ui_texture_uploaded_[slot]  = true;
    enqueue_ui_descriptor_update(slot, dev_->get_texture(th).view, dev_->linear_sampler());
    if (old_th) {
        DeferredAssetReclaim d{};
        d.retire_frame    = frame_counter_ + deferred_frame_window();
        d.retire_timeline = dev_->submitted_timeline();
        d.tex_handle      = old_th;
        deferred_reclaims_.push_back(d);
        ++total_deferred_enqueued_;
    }
    return true;
}

bool T1Renderer::upload_ui_texture_bc7(uint32_t slot, const uint8_t* bc7_bytes, uint64_t byte_len, uint32_t w, uint32_t h, const char* name) {
    if (!initialized_ || slot >= T1_MAX_UI_TEXTURES || !bc7_bytes || byte_len == 0u || w == 0u || h == 0u) {
        record_resource_error("upload_ui_texture_bc7 failed: invalid slot (" + std::to_string(slot) +
                              "/" + std::to_string(T1_MAX_UI_TEXTURES) + ") or null/zero BC7 data", nullptr);
        return false;
    }
    // Atomic COW replacement: create & upload NEW texture FIRST so failure leaves existing ui_textures_[slot] intact!
    TextureHandle th = dev_->create_texture({name, Format::BC7Unorm, w, h, 1, 1,
        TextureUsage::Sampled | TextureUsage::TransferDst, MemoryHint::DeviceLocal}, 1, 4);
    if (!th || !dev_->upload_texture_bytes_async(th, bc7_bytes, byte_len, w, h)) {
        if (th) dev_->destroy_texture(th);
        record_resource_error("upload_ui_texture_bc7 failed: GPU upload failed (existing UI texture preserved)", nullptr);
        return false;
    }
    TextureHandle old_th = ui_textures_[slot];
    ui_textures_[slot]          = th;
    ui_texture_uploaded_[slot]  = true;
    enqueue_ui_descriptor_update(slot, dev_->get_texture(th).view, dev_->linear_sampler());
    if (old_th) {
        DeferredAssetReclaim d{};
        d.retire_frame    = frame_counter_ + deferred_frame_window();
        d.retire_timeline = dev_->submitted_timeline();
        d.tex_handle      = old_th;
        deferred_reclaims_.push_back(d);
        ++total_deferred_enqueued_;
    }
    return true;
}

bool T1Renderer::upload_ui_font_atlas_rgb8(uint32_t slot, const uint8_t* rgb8, uint32_t w, uint32_t h, const char* name) {
    if (slot >= T1_MAX_UI_TEXTURES || !rgb8 || w == 0u || h == 0u) return false;
    const size_t n = static_cast<size_t>(w) * h;
    std::vector<uint8_t> rgba(n * 4u, 255u);
    for (size_t i = 0; i < n; ++i) {
        rgba[i * 4u + 0u] = rgb8[i * 3u + 0u];
        rgba[i * 4u + 1u] = rgb8[i * 3u + 1u];
        rgba[i * 4u + 2u] = rgb8[i * 3u + 2u];
        rgba[i * 4u + 3u] = 255u;
    }
    return upload_ui_texture_rgba8(slot, rgba.data(), w, h, name);
}

bool T1Renderer::render_frame(
    const T1FrameRecorder& rec,
    bool request_readback,
    bool present_to_swapchain,
    T1FrameStats& out_stats,
    T1ReadbackData* out_readback,
    InspectCapture* out_inspect) {

    using Clock = std::chrono::steady_clock;
    const auto t_wall0 = Clock::now();
    out_stats = {};
    last_ledger_ = {};
    if (!initialized_) return false;

    const bool use_t2         = (active_tier_ >= QualityTier::T2 && cfg_.max_tier >= QualityTier::T2);
    const bool use_t3         = (active_tier_ >= QualityTier::T3 && cfg_.max_tier >= QualityTier::T3);
    const bool inspect_active = (inspect_enabled_ || out_inspect != nullptr) && inspect_ready_;
    const bool do_readback    = request_readback || (out_readback != nullptr) || (out_inspect != nullptr && inspect_active);

    // 1. Validate & stage per-frame CPU inputs BEFORE acquiring Vulkan frame slot
    //    so strict_submission failures return cleanly with 0 leaked/unsubmitted command buffers.
    const T1DualQuat* cbones_ptr = rec.ext_curr_bones() ? rec.ext_curr_bones() : rec.curr_bones().data();
    const T1DualQuat* pbones_ptr = rec.ext_curr_bones()
        ? rec.ext_prev_bones()
        : (rec.prev_bones().empty() ? rec.curr_bones().data() : rec.prev_bones().data());
    const size_t raw_cbone_n = rec.ext_curr_bones() ? rec.ext_bones_count() : rec.curr_bones().size();
    const size_t raw_pbone_n = rec.ext_curr_bones()
        ? rec.ext_bones_count()
        : (rec.prev_bones().empty() ? rec.curr_bones().size() : rec.prev_bones().size());
    const size_t curr_bone_n = std::min<size_t>(raw_cbone_n, cfg_.max_bones_total);
    const size_t prev_bone_n = std::min<size_t>(raw_pbone_n, cfg_.max_bones_total);

    SubmissionLedger ledger{};
    if (inspect_active) {
        last_audit_log_.clear();
        last_audit_log_.width                     = cfg_.width;
        last_audit_log_.height                    = cfg_.height;
        last_audit_log_.output_width              = out_w_;
        last_audit_log_.output_height             = out_h_;
        last_audit_log_.max_instances             = cfg_.max_instances;
        last_audit_log_.max_ui_cmds               = cfg_.max_ui_cmds;
        last_audit_log_.max_global_meshlets       = cfg_.max_global_meshlets;
        last_audit_log_.registered_mesh_count     = static_cast<uint32_t>(meshes_.size());
        last_audit_log_.registered_material_count = static_cast<uint32_t>(materials_.size());
        last_audit_log_.submitted_bones           = static_cast<uint32_t>(curr_bone_n);
    }

    auto fill_xform_audit_col = [](const float m[16], const T1MeshAllocation* mesh, SubmissionAuditEntry3D& ae) {
        const double sx = std::sqrt(static_cast<double>(m[0]) * m[0] + static_cast<double>(m[1]) * m[1] + static_cast<double>(m[2]) * m[2]);
        const double sy = std::sqrt(static_cast<double>(m[4]) * m[4] + static_cast<double>(m[5]) * m[5] + static_cast<double>(m[6]) * m[6]);
        const double sz = std::sqrt(static_cast<double>(m[8]) * m[8] + static_cast<double>(m[9]) * m[9] + static_cast<double>(m[10]) * m[10]);
        const double det =
            static_cast<double>(m[0]) * (static_cast<double>(m[5]) * m[10] - static_cast<double>(m[9]) * m[6]) -
            static_cast<double>(m[4]) * (static_cast<double>(m[1]) * m[10] - static_cast<double>(m[9]) * m[2]) +
            static_cast<double>(m[8]) * (static_cast<double>(m[1]) * m[6]  - static_cast<double>(m[5]) * m[2]);
        ae.axis_scales[0] = static_cast<float>(sx);
        ae.axis_scales[1] = static_cast<float>(sy);
        ae.axis_scales[2] = static_cast<float>(sz);
        ae.det_3x3        = det;
        ae.world_pos[0]   = m[12];
        ae.world_pos[1]   = m[13];
        ae.world_pos[2]   = m[14];
        std::memcpy(ae.model_mat, m, sizeof(float) * 16);
        ae.zero_or_degenerate_xform = (!std::isfinite(det) || std::fabs(det) < 1e-12 ||
                                       sx < 1e-6 || sy < 1e-6 || sz < 1e-6);
        if (mesh) {
            const float lx = mesh->bound_sphere[0];
            const float ly = mesh->bound_sphere[1];
            const float lz = mesh->bound_sphere[2];
            ae.world_bound_center[0] = m[0] * lx + m[4] * ly + m[8]  * lz + m[12];
            ae.world_bound_center[1] = m[1] * lx + m[5] * ly + m[9]  * lz + m[13];
            ae.world_bound_center[2] = m[2] * lx + m[6] * ly + m[10] * lz + m[14];
            const double max_s = std::max({sx, sy, sz});
            ae.world_bound_radius = static_cast<float>(static_cast<double>(mesh->bound_sphere[3]) * max_s);
        }
    };

    auto fill_xform_audit_3x4 = [&](const AeMat3x4& r, const T1MeshAllocation* mesh, SubmissionAuditEntry3D& ae) {
        const float col[16] = {
            r.r0[0], r.r1[0], r.r2[0], 0.0f,
            r.r0[1], r.r1[1], r.r2[1], 0.0f,
            r.r0[2], r.r1[2], r.r2[2], 0.0f,
            r.r0[3], r.r1[3], r.r2[3], 1.0f,
        };
        fill_xform_audit_col(col, mesh, ae);
    };

    auto fill_material_audit = [&](uint32_t resolved_mat, float tint_a, SubmissionAuditEntry3D& ae) {
        if (resolved_mat >= materials_.size()) return;
        const auto& mat = materials_[resolved_mat];
        ae.resolved_material_id = resolved_mat;
        ae.mat_flags            = mat.flags;
        ae.albedo_tex_id        = mat.tex_indices[0];
        ae.is_translucent       = ((mat.flags & (T1_MAT_FLAG_TRANSLUCENT | T1_MAT_FLAG_WATER)) != 0u);
        ae.effective_alpha      = mat.base_color_factor[3] * tint_a;
        ae.alpha_cutoff         = mat.emissive_alpha[3];
        const bool alpha_zero_direct = (ae.effective_alpha <= 0.001f);
        const bool alpha_mask_const_dead = ((mat.flags & T1_MAT_FLAG_ALPHA_MASK) != 0u &&
                                            mat.tex_indices[0] == T1_INVALID_INDEX &&
                                            ae.effective_alpha < ae.alpha_cutoff);
        ae.material_alpha_zero = alpha_zero_direct || alpha_mask_const_dead;
    };

    scratch_xforms_.clear();
    scratch_prev_xforms_.clear();
    scratch_metas_.clear();
    scratch_t3_insts_.clear();
    scratch_t3_rt_meta_.clear();
    scratch_tlas_insts_.clear();
    scratch_active_skin_blas_.clear();
    scratch_ind_trans_.clear();
    scratch_draw_table_3d_.clear();
    scratch_draw_table_ui_.clear();
    scratch_t1_trans_alpha_.clear();
    scratch_t1_trans_wboit_.clear();

    const Vec3 frame_cam_pos{rec.camera().position[0], rec.camera().position[1], rec.camera().position[2]};
    auto push_t1_trans_item = [&](uint32_t slot_idx, const AeMat3x4& xf, const T1MeshAllocation& mesh, const T1PbrMaterial& mat_ref) {
        T1TransDrawItem item{};
        item.slot_index    = slot_idx;
        item.index_count   = mesh.index_count;
        item.index_offset  = mesh.index_offset;
        item.vertex_offset = static_cast<int32_t>(mesh.vertex_offset);
        const float dx = xf.r0[3] - frame_cam_pos.x;
        const float dy = xf.r1[3] - frame_cam_pos.y;
        const float dz = xf.r2[3] - frame_cam_pos.z;
        item.dist_sq = dx * dx + dy * dy + dz * dz;
        if (t1_mat_is_wboit(mat_ref)) {
            scratch_t1_trans_wboit_.push_back(item);
        } else {
            scratch_t1_trans_alpha_.push_back(item);
        }
    };

    uint32_t active_n         = 0u;
    uint32_t total_tris       = 0u;
    uint32_t total_meshlets   = 0u;
    uint32_t skinned_actors   = 0u;
    uint32_t delta_upload_n   = 0u;
    uint32_t delta_mode       = 0u; // 0 = reuse persistent SoA, 1 = dirty scatter, 2 = full overwrite
    bool     delta_has_metas  = false;
    bool     delta_has_prev   = false;
    bool     delta_reset_prev = false;

    const uint32_t*          delta_idx_ptr   = nullptr;
    const AeMat3x4*          delta_xf_ptr    = nullptr;
    const AeMat3x4*          delta_pxf_ptr   = nullptr;
    const AeGpuInstanceMeta* delta_meta_ptr  = nullptr;

    auto validate_mat3x4 = [](const AeMat3x4& m) noexcept -> bool {
        for (int k = 0; k < 4; ++k) {
            if (!std::isfinite(m.r0[k]) || !std::isfinite(m.r1[k]) || !std::isfinite(m.r2[k])) return false;
        }
        return true;
    };

    uint64_t frame_velocity_cuts = 0u;
    scratch_inst_gens_.clear();

    if (rec.has_scene_delta_batch()) {
        // Fast C10 GPU-Driven Compact SoA Path (O(dirty_count) CPU validation & upload!)
        const auto& batch = rec.scene_delta_batch();
        ledger.submitted_3d = batch.total_instances;
        if (batch.total_instances > cfg_.max_instances) {
            ledger.dropped_instance_cap = batch.total_instances - cfg_.max_instances;
            ledger.record_first_error(SubmissionDropReason::InstanceCap, cfg_.max_instances, 0u,
                                      batch.total_instances, cfg_.max_instances);
        }
        active_n = std::min(batch.total_instances, cfg_.max_instances);
        delta_reset_prev = batch.reset_prev_xforms;

        auto validate_meta = [&](uint32_t sub_idx, const AeGpuInstanceMeta& meta) -> bool {
            if (meta.mesh_id >= meshes_.size() || !meshes_[meta.mesh_id].alive || meshes_[meta.mesh_id].index_count == 0u) {
                ++ledger.dropped_invalid_mesh;
                ledger.record_first_error(SubmissionDropReason::InvalidMesh, sub_idx, meta.object_id,
                                          meta.mesh_id, static_cast<uint32_t>(meshes_.size()));
                return false;
            }
            const auto& mesh = meshes_[meta.mesh_id];
            const uint32_t resolved_mat = (meta.material_override != T1_INVALID_INDEX)
                ? meta.material_override : mesh.default_mat_id;
            if ((meta.material_override != T1_INVALID_INDEX && meta.material_override >= materials_.size()) ||
                resolved_mat >= materials_.size()) {
                ++ledger.dropped_invalid_material;
                ledger.record_first_error(SubmissionDropReason::InvalidMaterial, sub_idx, meta.object_id,
                                          resolved_mat, static_cast<uint32_t>(materials_.size()));
                return false;
            }
            if (mesh.is_skinned && meta.skin_pose_offset != T1_INVALID_INDEX) {
                if (mesh.skin_slot >= skin_meshes_.size()) {
                    ++ledger.dropped_skin_oob;
                    ledger.record_first_error(SubmissionDropReason::SkinOob, sub_idx, meta.object_id,
                                              mesh.skin_slot, static_cast<uint32_t>(skin_meshes_.size()));
                    return false;
                }
                const auto& sk = skin_meshes_[mesh.skin_slot];
                uint32_t pal_bones = 0u;
                const bool pal_short = rec.lookup_skin_palette_bone_count(meta.skin_pose_offset, pal_bones) &&
                                       (pal_bones < sk.bone_count);
                if (!sk.alive ||
                    static_cast<uint64_t>(meta.skin_pose_offset) + static_cast<uint64_t>(sk.bone_count) > curr_bone_n ||
                    pal_short) {
                    ++ledger.dropped_skin_oob;
                    ledger.record_first_error(SubmissionDropReason::SkinOob, sub_idx, meta.object_id,
                                              pal_short ? pal_bones : meta.skin_pose_offset,
                                              pal_short ? sk.bone_count : static_cast<uint32_t>(curr_bone_n));
                    return false;
                }
            }
            return true;
        };

        if (batch.full_count > 0u && batch.full_xforms != nullptr) {
            const uint32_t fc = std::min(batch.full_count, active_n);
            for (uint32_t i = 0u; i < fc; ++i) {
                if (!validate_mat3x4(batch.full_xforms[i]) ||
                    (batch.full_prev_xforms != nullptr && !validate_mat3x4(batch.full_prev_xforms[i]))) {
                    ++ledger.dropped_non_finite_transform;
                    ledger.record_first_error(SubmissionDropReason::NonFiniteTransform, i,
                                              batch.full_metas ? batch.full_metas[i].object_id : i, 0u, 0u);
                }
                if (batch.full_metas != nullptr) {
                    (void)validate_meta(i, batch.full_metas[i]);
                }
            }
            delta_mode      = 2u;
            delta_upload_n  = fc;
            delta_xf_ptr    = batch.full_xforms;
            delta_pxf_ptr   = batch.full_prev_xforms;
            delta_meta_ptr  = batch.full_metas;
            delta_has_prev  = (batch.full_prev_xforms != nullptr);
            delta_has_metas = (batch.full_metas != nullptr);
        } else if (batch.dirty_count > 0u && batch.dirty_indices != nullptr && batch.dirty_xforms != nullptr) {
            const uint32_t dc = std::min(batch.dirty_count, cfg_.max_instances);
            for (uint32_t i = 0u; i < dc; ++i) {
                const uint32_t sl = batch.dirty_indices[i];
                if (sl >= active_n) {
                    ++ledger.dropped_instance_cap;
                    ledger.record_first_error(SubmissionDropReason::InstanceCap, i, sl, sl, active_n);
                }
                if (!validate_mat3x4(batch.dirty_xforms[i])) {
                    ++ledger.dropped_non_finite_transform;
                    ledger.record_first_error(SubmissionDropReason::NonFiniteTransform, i, sl, 0u, 0u);
                }
                if (batch.dirty_metas != nullptr) {
                    (void)validate_meta(i, batch.dirty_metas[i]);
                }
            }
            delta_mode      = 1u;
            delta_upload_n  = dc;
            delta_idx_ptr   = batch.dirty_indices;
            delta_xf_ptr    = batch.dirty_xforms;
            delta_meta_ptr  = batch.dirty_metas;
            delta_has_metas = (batch.dirty_metas != nullptr);
        } else {
            delta_mode     = 0u;
            delta_upload_n = 0u;
        }
        const uint32_t other_drops = ledger.dropped_non_finite_transform + ledger.dropped_invalid_mesh +
                                     ledger.dropped_invalid_material + ledger.dropped_skin_oob;
        ledger.accepted_3d = (active_n > other_drops) ? (active_n - other_drops) : 0u;
        active_soa_count_  = active_n;

        // Keep CPU shadow cache synced for SoA full & incremental delta frames so T3 TLAS and
        // T1/T2/T3 translucent routing remain bit-identical to the legacy submission path (B1-11).
        if (use_t3 || (cfg_.enable_translucent && has_any_translucent_mat_)) {
            const size_t prev_sz = soa_xforms_cache_.size();
            soa_xforms_cache_.resize(active_n);
            soa_prev_xforms_cache_.resize(active_n);
            soa_metas_cache_.resize(active_n);
            if (delta_mode == 2u) {
                for (uint32_t i = 0u; i < delta_upload_n; ++i) {
                    soa_xforms_cache_[i] = delta_xf_ptr[i];
                    soa_prev_xforms_cache_[i] = delta_has_prev ? delta_pxf_ptr[i] : delta_xf_ptr[i];
                }
                if (delta_has_metas) {
                    scratch_metas_.resize(delta_upload_n);
                    for (uint32_t i = 0u; i < delta_upload_n; ++i) {
                        AeGpuInstanceMeta m = delta_meta_ptr[i];
                        if (m.mesh_id < meshes_.size()) {
                            const uint32_t rmat = (m.material_override != T1_INVALID_INDEX)
                                ? m.material_override : meshes_[m.mesh_id].default_mat_id;
                            if (rmat < materials_.size() && cfg_.enable_translucent &&
                                t1_mat_is_translucent(materials_[rmat])) {
                                m.flags |= T1_INST_FLAG_TRANSLUCENT_SKIP;
                            }
                        }
                        scratch_metas_[i] = m;
                        soa_metas_cache_[i] = m;
                    }
                    delta_meta_ptr = scratch_metas_.data();
                }
            } else if (delta_mode == 1u) {
                if (delta_reset_prev) {
                    for (uint32_t i = 0u; i < active_n; ++i) {
                        soa_prev_xforms_cache_[i] = soa_xforms_cache_[i];
                    }
                }
                if (delta_has_metas) {
                    scratch_metas_.resize(delta_upload_n);
                }
                for (uint32_t i = 0u; i < delta_upload_n; ++i) {
                    const uint32_t sl = delta_idx_ptr[i];
                    if (sl < active_n) {
                        if (!delta_reset_prev && sl < prev_sz) {
                            soa_prev_xforms_cache_[sl] = soa_xforms_cache_[sl];
                        }
                        soa_xforms_cache_[sl] = delta_xf_ptr[i];
                        if (delta_reset_prev) {
                            soa_prev_xforms_cache_[sl] = delta_xf_ptr[i];
                        }
                        if (delta_has_metas) {
                            AeGpuInstanceMeta m = delta_meta_ptr[i];
                            if (m.mesh_id < meshes_.size()) {
                                const uint32_t rmat = (m.material_override != T1_INVALID_INDEX)
                                    ? m.material_override : meshes_[m.mesh_id].default_mat_id;
                                if (rmat < materials_.size() && cfg_.enable_translucent &&
                                    t1_mat_is_translucent(materials_[rmat])) {
                                    m.flags |= T1_INST_FLAG_TRANSLUCENT_SKIP;
                                }
                            }
                            scratch_metas_[i] = m;
                            soa_metas_cache_[sl] = m;
                        }
                    } else if (delta_has_metas) {
                        scratch_metas_[i] = delta_meta_ptr[i];
                    }
                }
                if (delta_has_metas) {
                    delta_meta_ptr = scratch_metas_.data();
                }
            }

            if (use_t3) {
                scratch_t3_insts_.reserve(active_n);
                scratch_t3_rt_meta_.reserve(active_n);
                scratch_tlas_insts_.reserve(active_n);
            }
            for (uint32_t sl = 0u; sl < active_n; ++sl) {
                const auto& m = soa_metas_cache_[sl];
                if (m.mesh_id >= meshes_.size()) continue;
                const auto& mesh = meshes_[m.mesh_id];
                const uint32_t rmat = (m.material_override != T1_INVALID_INDEX)
                    ? m.material_override : mesh.default_mat_id;
                if (rmat >= materials_.size()) continue;
                const auto& mat_ref = materials_[rmat];
                const bool is_trans = t1_mat_is_translucent(mat_ref);
                const AeMat3x4& xf  = soa_xforms_cache_[sl];
                const AeMat3x4& pxf = soa_prev_xforms_cache_[sl];

                if (!use_t3) {
                    if (cfg_.enable_translucent && is_trans) {
                        push_t1_trans_item(sl, xf, mesh, mat_ref);
                    }
                    continue;
                }

                if (mesh.is_skinned && mesh.skin_slot < skin_meshes_.size() &&
                    m.skin_pose_offset != T1_INVALID_INDEX && mesh.blas_index != T1_INVALID_INDEX) {
                    scratch_active_skin_blas_.push_back(mesh.blas_index);
                }

                T1InstanceGpu gi{};
                auto fill_col_major = [](const AeMat3x4& src, float dst[16]) {
                    dst[0]  = src.r0[0]; dst[4]  = src.r0[1]; dst[8]  = src.r0[2]; dst[12] = src.r0[3];
                    dst[1]  = src.r1[0]; dst[5]  = src.r1[1]; dst[9]  = src.r1[2]; dst[13] = src.r1[3];
                    dst[2]  = src.r2[0]; dst[6]  = src.r2[1]; dst[10] = src.r2[2]; dst[14] = src.r2[3];
                    dst[3]  = 0.0f;      dst[7]  = 0.0f;      dst[11] = 0.0f;      dst[15] = 1.0f;
                };
                fill_col_major(xf, gi.model);
                fill_col_major(pxf, gi.prev_model);
                gi.object_id         = (m.object_id != 0u) ? m.object_id : (sl + 1u);
                gi.material_override = m.material_override;
                gi.flags             = m.flags;
                gi.skin_slot         = mesh.skin_slot;
                gi.color_tint[0]     = 1.0f; gi.color_tint[1] = 1.0f; gi.color_tint[2] = 1.0f; gi.color_tint[3] = 1.0f;
                const uint32_t t3_inst_idx = static_cast<uint32_t>(scratch_t3_insts_.size());
                scratch_t3_insts_.push_back(gi);

                if (is_trans) {
                    VkDrawIndexedIndirectCommand dc{};
                    dc.indexCount    = mesh.index_count;
                    dc.instanceCount = 1u;
                    dc.firstIndex    = mesh.index_offset;
                    dc.vertexOffset  = static_cast<int32_t>(mesh.vertex_offset);
                    dc.firstInstance = t3_inst_idx;
                    scratch_ind_trans_.push_back(dc);
                } else if (mesh.blas_index < blases_.size()) {
                    const uint32_t rt_idx = static_cast<uint32_t>(scratch_t3_rt_meta_.size());
                    T3RtInstanceMetaGpu rm{};
                    rm.vertex_offset     = mesh.vertex_offset;
                    rm.index_offset      = mesh.index_offset;
                    rm.material_override = m.material_override;
                    rm.flags             = m.flags;
                    rm.color_tint[0]     = 1.0f; rm.color_tint[1] = 1.0f; rm.color_tint[2] = 1.0f; rm.color_tint[3] = 1.0f;
                    scratch_t3_rt_meta_.push_back(rm);

                    VkAccelerationStructureInstanceKHR asi{};
                    std::memcpy(asi.transform.matrix[0], xf.r0, sizeof(float) * 4);
                    std::memcpy(asi.transform.matrix[1], xf.r1, sizeof(float) * 4);
                    std::memcpy(asi.transform.matrix[2], xf.r2, sizeof(float) * 4);
                    asi.instanceCustomIndex                    = rt_idx & 0x00FFFFFFu;
                    asi.mask                                   = (((m.flags & T1_INST_FLAG_CAST_SHADOW) != 0u) ? 0x01u : 0x00u) | 0x02u;
                    asi.instanceShaderBindingTableRecordOffset = 0u;
                    asi.flags                                  = static_cast<uint32_t>(VK_GEOMETRY_INSTANCE_TRIANGLE_FACING_CULL_DISABLE_BIT_KHR) |
                                                                 (!t1_mat_is_alpha_mask(mat_ref) ? static_cast<uint32_t>(VK_GEOMETRY_INSTANCE_FORCE_OPAQUE_BIT_KHR) : 0u);
                    asi.accelerationStructureReference         = blases_[mesh.blas_index].as.address;
                    scratch_tlas_insts_.push_back(asi);
                }
            }
        }

        if (inspect_active) {
            soa_draw_table_3d_.resize(active_n);
            const auto* soa_causal = rec.ext_soa_causal();
            const uint32_t soa_causal_n = rec.ext_soa_causal_count();
            auto fill_soa_record = [&](uint32_t slot_idx, const AeGpuInstanceMeta& meta, const AeMat3x4* xf_ptr) {
                CausalDrawRecord cdr{};
                cdr.draw_index = slot_idx;
                cdr.mesh_id    = meta.mesh_id;
                const uint32_t resolved_mat = (meta.material_override != T1_INVALID_INDEX)
                    ? meta.material_override
                    : ((meta.mesh_id < meshes_.size()) ? meshes_[meta.mesh_id].default_mat_id : 0u);
                cdr.material_id = resolved_mat;
                cdr.object_id   = (meta.object_id != 0u) ? meta.object_id : (slot_idx + 1u);
                cdr.entity_id   = cdr.object_id;
                if (soa_causal && slot_idx < soa_causal_n) {
                    if (soa_causal[slot_idx].entity_id != 0u) cdr.entity_id = soa_causal[slot_idx].entity_id;
                    cdr.cause_event_id = soa_causal[slot_idx].cause_event_id;
                    cdr.cause_tick     = soa_causal[slot_idx].cause_tick;
                    cdr.pass_name      = soa_causal[slot_idx].pass_name;
                }
                if (cdr.pass_name.empty()) {
                    cdr.pass_name = use_t3 ? "t3_visbuf" : (use_t2 ? "t2_visbuf" : "t1_gbuffer");
                }
                soa_draw_table_3d_[slot_idx] = cdr;

                SubmissionAuditEntry3D ae{};
                ae.submitted_index           = slot_idx;
                ae.accepted_draw_index       = slot_idx;
                ae.entity_id                 = cdr.entity_id;
                ae.object_id                 = cdr.object_id;
                ae.mesh_id                   = meta.mesh_id;
                ae.material_id               = meta.material_override;
                ae.skin_pose_offset          = meta.skin_pose_offset;
                ae.submitted_bones           = static_cast<uint32_t>(curr_bone_n);
                ae.max_instances             = cfg_.max_instances;
                ae.max_global_meshlets       = cfg_.max_global_meshlets;
                ae.registered_mesh_count     = static_cast<uint32_t>(meshes_.size());
                ae.registered_material_count = static_cast<uint32_t>(materials_.size());
                const T1MeshAllocation* mptr = (meta.mesh_id < meshes_.size()) ? &meshes_[meta.mesh_id] : nullptr;
                if (mptr) {
                    ae.mesh_index_count = mptr->index_count;
                    ae.meshlet_count    = mptr->meshlet_count;
                    ae.is_skinned       = mptr->is_skinned;
                    if (mptr->is_skinned && mptr->skin_slot < skin_meshes_.size()) {
                        ae.bone_count = skin_meshes_[mptr->skin_slot].bone_count;
                    }
                }
                if (xf_ptr) {
                    ae.has_nan_inf = !validate_mat3x4(*xf_ptr);
                    if (!ae.has_nan_inf) fill_xform_audit_3x4(*xf_ptr, mptr, ae);
                }
                const uint16_t a_h = static_cast<uint16_t>((meta.tint_ba_f16 >> 16) & 0xFFFFu);
                float tint_a = 1.0f;
                if (a_h != 0x3C00u) {
                    const uint32_t sign = (static_cast<uint32_t>(a_h) & 0x8000u) << 16;
                    const uint32_t exp  = (a_h >> 10) & 0x1Fu;
                    const uint32_t mant = a_h & 0x03FFu;
                    uint32_t f32 = sign;
                    if (exp == 0u) {
                        if (mant != 0u) {
                            f32 = 0u;
                            tint_a = std::ldexp(static_cast<float>(mant), -24) * (sign ? -1.0f : 1.0f);
                        } else {
                            tint_a = 0.0f;
                        }
                    } else if (exp == 31u) {
                        tint_a = 1.0f;
                    } else {
                        f32 = sign | ((exp + 112u) << 23) | (mant << 13);
                        std::memcpy(&tint_a, &f32, sizeof(float));
                    }
                }
                fill_material_audit(resolved_mat, tint_a, ae);
                last_audit_log_.entries_3d.push_back(std::move(ae));
            };

            if (batch.full_count > 0u && batch.full_metas != nullptr) {
                const uint32_t fc = std::min(batch.full_count, active_n);
                last_audit_log_.entries_3d.reserve(fc);
                for (uint32_t i = 0u; i < fc; ++i) {
                    fill_soa_record(i, batch.full_metas[i], batch.full_xforms ? &batch.full_xforms[i] : nullptr);
                }
            } else if (batch.dirty_count > 0u && batch.dirty_indices != nullptr && batch.dirty_metas != nullptr) {
                const uint32_t dc = std::min(batch.dirty_count, cfg_.max_instances);
                for (uint32_t i = 0u; i < dc; ++i) {
                    const uint32_t sl = batch.dirty_indices[i];
                    if (sl < active_n) {
                        fill_soa_record(sl, batch.dirty_metas[i], batch.dirty_xforms ? &batch.dirty_xforms[i] : nullptr);
                    }
                }
            }
            if (batch.total_instances > cfg_.max_instances) {
                const uint32_t extra_n = std::min<uint32_t>(batch.total_instances - cfg_.max_instances, 64u);
                for (uint32_t k = 0u; k < extra_n; ++k) {
                    SubmissionAuditEntry3D ae{};
                    ae.submitted_index = cfg_.max_instances + k;
                    ae.max_instances   = cfg_.max_instances;
                    ae.entity_id       = (batch.full_metas && (cfg_.max_instances + k) < batch.full_count)
                        ? batch.full_metas[cfg_.max_instances + k].object_id : (cfg_.max_instances + k + 1u);
                    ae.object_id       = ae.entity_id;
                    ae.drop_stage      = "SUBMISSION";
                    ae.drop_reason     = "INSTANCE_CAP_TRUNCATED";
                    last_audit_log_.entries_3d.push_back(std::move(ae));
                }
            }
        }
    } else {
        // Legacy AeFrameRecorderV3::instances() path -> funnels into the IDENTICAL GPU-Driven SoA pipeline!
        const auto& src_insts = rec.instances();
        ledger.submitted_3d = static_cast<uint32_t>(src_insts.size());

        const uint32_t reserve_n = std::min<uint32_t>(static_cast<uint32_t>(src_insts.size()), cfg_.max_instances);
        scratch_xforms_.reserve(reserve_n);
        scratch_prev_xforms_.reserve(reserve_n);
        scratch_inst_gens_.clear();
        scratch_inst_gens_.reserve(reserve_n);
        scratch_metas_.reserve(reserve_n);
        if (inspect_active) scratch_draw_table_3d_.reserve(reserve_n);
        if (use_t3) {
            scratch_t3_insts_.reserve(reserve_n);
            scratch_t3_rt_meta_.reserve(reserve_n);
            scratch_tlas_insts_.reserve(reserve_n);
        }

        for (uint32_t i = 0; i < static_cast<uint32_t>(src_insts.size()); ++i) {
            const auto& si = src_insts[i];
            const uint32_t raw_eid = (i < rec.instance_causal().size() && rec.instance_causal()[i].entity_id != 0u)
                ? rec.instance_causal()[i].entity_id
                : si.instance_id;

            auto record_drop_3d = [&](const char* stage, const char* reason, bool non_finite = false) {
                if (!inspect_active) return;
                SubmissionAuditEntry3D ae{};
                ae.submitted_index           = i;
                ae.accepted_draw_index       = T1_INVALID_INDEX;
                ae.entity_id                 = raw_eid;
                ae.object_id                 = si.instance_id;
                ae.mesh_id                   = si.mesh_id;
                ae.material_id               = si.material_id;
                ae.skin_pose_offset          = si.skin_pose_offset;
                ae.submitted_bones           = static_cast<uint32_t>(curr_bone_n);
                ae.max_instances             = cfg_.max_instances;
                ae.max_global_meshlets       = cfg_.max_global_meshlets;
                ae.meshlet_budget_used       = total_meshlets;
                ae.registered_mesh_count     = static_cast<uint32_t>(meshes_.size());
                ae.registered_material_count = static_cast<uint32_t>(materials_.size());
                ae.has_nan_inf               = non_finite;
                if (si.mesh_id < meshes_.size()) {
                    const auto& mm = meshes_[si.mesh_id];
                    ae.mesh_index_count = mm.index_count;
                    ae.meshlet_count    = mm.meshlet_count;
                    ae.is_skinned       = mm.is_skinned;
                    if (mm.is_skinned && mm.skin_slot < skin_meshes_.size()) {
                        ae.bone_count = skin_meshes_[mm.skin_slot].bone_count;
                    }
                    if (!non_finite) fill_xform_audit_col(si.transform, &mm, ae);
                } else if (!non_finite) {
                    fill_xform_audit_col(si.transform, nullptr, ae);
                }
                ae.drop_stage  = stage;
                ae.drop_reason = reason;
                last_audit_log_.entries_3d.push_back(std::move(ae));
            };

            uint32_t resolved_mat = T1_INVALID_INDEX;
            const char* drop_reason = nullptr;
            bool non_finite = false;
            if (!validate_instance_3d_submission(si, rec, i, scratch_xforms_.size(), curr_bone_n,
                                                 use_t2, use_t3, total_meshlets, ledger,
                                                 resolved_mat, &drop_reason, &non_finite)) {
                record_drop_3d("SUBMISSION", drop_reason ? drop_reason : "SUBMISSION_DROPPED", non_finite);
                continue;
            }
            const auto& mesh    = meshes_[si.mesh_id];
            const auto& mat_ref = materials_[resolved_mat];
            const bool is_trans = t1_mat_is_translucent(mat_ref);

            uint32_t flags = si.flags;
            if (!rec.character_shadows_enabled() && ((flags & T1_INST_FLAG_IS_ACTOR) != 0u)) {
                flags &= ~T1_INST_FLAG_CAST_SHADOW;
            }
            if ((use_t3 || cfg_.enable_translucent) && is_trans) {
                flags |= T1_INST_FLAG_TRANSLUCENT_SKIP;
            }

            const uint32_t draw_idx = static_cast<uint32_t>(scratch_xforms_.size());
            const uint32_t obj_id   = (si.instance_id == 0u) ? (draw_idx + 1u) : si.instance_id;

            // (instance_id, generation) motion-vector velocity cut: snap prev_transform = curr_transform on slot reuse
            bool velocity_cut = false;
            if (si.instance_id != 0u) {
                auto git = instance_prev_generation_.find(si.instance_id);
                if (git != instance_prev_generation_.end() && git->second != si.generation) {
                    velocity_cut = true;
                    ++frame_velocity_cuts;
                }
                scratch_inst_gens_.emplace_back(si.instance_id, si.generation);
            }
            const float* eff_prev_xform = velocity_cut ? si.transform : si.prev_transform;

            const AeMat3x4 xf34 = ae_mat3x4_from_col_major(si.transform);
            scratch_xforms_.push_back(xf34);
            scratch_prev_xforms_.push_back(ae_mat3x4_from_col_major(eff_prev_xform));
            if (!use_t3 && cfg_.enable_translucent && is_trans) {
                push_t1_trans_item(draw_idx, xf34, mesh, mat_ref);
            }

            AeGpuInstanceMeta meta{};
            meta.mesh_id           = si.mesh_id;
            meta.material_override = si.material_id;
            meta.object_id         = obj_id;
            meta.flags             = flags;
            meta.skin_pose_offset  = si.skin_pose_offset;
            meta.draw_index        = draw_idx;
            meta.set_tint(1.0f, 1.0f, 1.0f, 1.0f);
            scratch_metas_.push_back(meta);
            ++ledger.accepted_3d;

            total_tris += mesh.index_count / 3u;
            if (use_t2 && !(use_t3 && is_trans)) {
                total_meshlets += mesh.meshlet_count;
            }

            if (inspect_active) {
                CausalDrawRecord cdr{};
                cdr.draw_index  = draw_idx;
                cdr.mesh_id     = si.mesh_id;
                cdr.material_id = resolved_mat;
                cdr.object_id   = obj_id;
                cdr.entity_id   = obj_id;
                if (i < rec.instance_causal().size()) {
                    const auto& cm = rec.instance_causal()[i];
                    if (cm.entity_id != 0u) cdr.entity_id = cm.entity_id;
                    cdr.cause_event_id = cm.cause_event_id;
                    cdr.cause_tick     = cm.cause_tick;
                    if (!cm.pass_name.empty()) cdr.pass_name = cm.pass_name;
                }
                if (cdr.pass_name.empty()) {
                    if (use_t3 && is_trans)      cdr.pass_name = "t3_translucent";
                    else if (use_t3)             cdr.pass_name = "t3_visbuf";
                    else if (use_t2)             cdr.pass_name = "t2_visbuf";
                    else                         cdr.pass_name = "t1_gbuffer";
                }
                SubmissionAuditEntry3D ae{};
                ae.submitted_index           = i;
                ae.accepted_draw_index       = draw_idx;
                ae.entity_id                 = cdr.entity_id;
                ae.object_id                 = obj_id;
                ae.mesh_id                   = si.mesh_id;
                ae.material_id               = si.material_id;
                ae.skin_pose_offset          = si.skin_pose_offset;
                ae.is_skinned                = mesh.is_skinned;
                ae.bone_count                = (mesh.is_skinned && mesh.skin_slot < skin_meshes_.size())
                    ? skin_meshes_[mesh.skin_slot].bone_count : 0u;
                ae.submitted_bones           = static_cast<uint32_t>(curr_bone_n);
                ae.mesh_index_count          = mesh.index_count;
                ae.meshlet_count             = mesh.meshlet_count;
                ae.meshlet_budget_used       = total_meshlets;
                ae.max_global_meshlets       = cfg_.max_global_meshlets;
                ae.max_instances             = cfg_.max_instances;
                ae.registered_mesh_count     = static_cast<uint32_t>(meshes_.size());
                ae.registered_material_count = static_cast<uint32_t>(materials_.size());
                fill_xform_audit_col(si.transform, &mesh, ae);
                fill_material_audit(resolved_mat, 1.0f, ae);
                last_audit_log_.entries_3d.push_back(std::move(ae));
                scratch_draw_table_3d_.push_back(std::move(cdr));
            }

            if (mesh.is_skinned && mesh.skin_slot < skin_meshes_.size() && si.skin_pose_offset != T1_INVALID_INDEX) {
                ++skinned_actors;
                if (use_t3 && mesh.blas_index != T1_INVALID_INDEX) {
                    scratch_active_skin_blas_.push_back(mesh.blas_index);
                }
            }

            if (use_t3) {
                T1InstanceGpu gi{};
                std::memcpy(gi.model,      si.transform,    sizeof(float) * 16);
                std::memcpy(gi.prev_model, eff_prev_xform,  sizeof(float) * 16);
                gi.object_id         = obj_id;
                gi.material_override = si.material_id;
                gi.flags             = flags;
                gi.skin_slot         = mesh.skin_slot;
                gi.color_tint[0]     = 1.0f; gi.color_tint[1] = 1.0f; gi.color_tint[2] = 1.0f; gi.color_tint[3] = 1.0f;
                scratch_t3_insts_.push_back(gi);

                if (is_trans) {
                    VkDrawIndexedIndirectCommand dc{};
                    dc.indexCount    = mesh.index_count;
                    dc.instanceCount = 1u;
                    dc.firstIndex    = mesh.index_offset;
                    dc.vertexOffset  = static_cast<int32_t>(mesh.vertex_offset);
                    dc.firstInstance = draw_idx;
                    scratch_ind_trans_.push_back(dc);
                } else if (mesh.blas_index < blases_.size()) {
                    const uint32_t rt_idx = static_cast<uint32_t>(scratch_t3_rt_meta_.size());
                    T3RtInstanceMetaGpu rm{};
                    rm.vertex_offset     = mesh.vertex_offset;
                    rm.index_offset      = mesh.index_offset;
                    rm.material_override = si.material_id;
                    rm.flags             = flags;
                    rm.color_tint[0]     = 1.0f; rm.color_tint[1] = 1.0f; rm.color_tint[2] = 1.0f; rm.color_tint[3] = 1.0f;
                    scratch_t3_rt_meta_.push_back(rm);

                    VkAccelerationStructureInstanceKHR asi{};
                    for (int r = 0; r < 3; ++r) {
                        for (int c = 0; c < 4; ++c) {
                            asi.transform.matrix[r][c] = si.transform[c * 4 + r];
                        }
                    }
                    asi.instanceCustomIndex                    = rt_idx & 0x00FFFFFFu;
                    asi.mask                                   = (((flags & T1_INST_FLAG_CAST_SHADOW) != 0u) ? 0x01u : 0x00u) | 0x02u;
                    asi.instanceShaderBindingTableRecordOffset = 0u;
                    asi.flags                                  = static_cast<uint32_t>(VK_GEOMETRY_INSTANCE_TRIANGLE_FACING_CULL_DISABLE_BIT_KHR) |
                                                                 (!t1_mat_is_alpha_mask(mat_ref) ? static_cast<uint32_t>(VK_GEOMETRY_INSTANCE_FORCE_OPAQUE_BIT_KHR) : 0u);
                    asi.accelerationStructureReference         = blases_[mesh.blas_index].as.address;
                    scratch_tlas_insts_.push_back(asi);
                }
            }
        }

        active_n          = static_cast<uint32_t>(scratch_xforms_.size());
        active_soa_count_ = active_n;
        if (active_n > 0u) {
            delta_mode      = 2u;
            delta_upload_n  = active_n;
            delta_xf_ptr    = scratch_xforms_.data();
            delta_pxf_ptr   = scratch_prev_xforms_.data();
            delta_meta_ptr  = scratch_metas_.data();
            delta_has_prev  = true;
            delta_has_metas = true;
        }
    }

    if (scratch_t1_trans_alpha_.size() > 1u) {
        std::stable_sort(scratch_t1_trans_alpha_.begin(), scratch_t1_trans_alpha_.end(),
                         [](const T1TransDrawItem& a, const T1TransDrawItem& b) {
                             if (a.dist_sq != b.dist_sq) return a.dist_sq > b.dist_sq;
                             return a.slot_index < b.slot_index;
                         });
    }

    // Validate lights (zero-copy span OR legacy AeFrameLightV3 vector)
    float sun_dir[3] = {0.42f, 0.80f, 0.42f};
    float sun_col[3] = {1.0f, 0.96f, 0.90f};
    float sun_int    = 0.0f;
    float sun_vol    = 1.0f;
    uint32_t light_count = 0u;
    const T1LightGpu* lights_src_ptr = nullptr;
    pack_and_validate_lights(rec, ledger, light_count, lights_src_ptr, sun_dir, sun_col, sun_int, sun_vol);

    // Validate 2D UI draw commands (NEVER silently clamp OOB UI texture slots!)
    const T1UiDrawCmdGpu* raw_ui_ptr = rec.ext_ui_cmds() ? rec.ext_ui_cmds() : rec.ui_cmds().data();
    const uint32_t raw_ui_cnt = rec.ext_ui_cmds() ? rec.ext_ui_cmds_count() : static_cast<uint32_t>(rec.ui_cmds().size());
    ledger.submitted_2d = raw_ui_cnt;

    const T1UiDrawCmdGpu* ui_upload_ptr = nullptr;
    uint32_t ui_count = 0u;
    if (rec.ext_ui_cmds() != nullptr && !inspect_active) {
        bool any_ui_drop = false;
        const uint32_t cap = std::min(raw_ui_cnt, cfg_.max_ui_cmds);
        for (uint32_t u = 0u; u < raw_ui_cnt; ++u) {
            const auto& uc = raw_ui_ptr[u];
            if ((uc.kind == T1_UI_CMD_IMAGE || uc.kind == T1_UI_CMD_TEXT_GLYPH) &&
                uc.texture_id >= T1_MAX_UI_TEXTURES) {
                any_ui_drop = true;
                break;
            }
            if (u >= cfg_.max_ui_cmds) {
                any_ui_drop = true;
                break;
            }
        }
        if (!any_ui_drop) {
            ui_upload_ptr      = raw_ui_ptr;
            ui_count           = cap;
            ledger.accepted_2d = cap;
        } else {
            scratch_ui_cmds_.clear();
            scratch_ui_cmds_.reserve(cap);
            for (uint32_t u = 0u; u < raw_ui_cnt; ++u) {
                const auto& uc = raw_ui_ptr[u];
                uint32_t packed_eid = 0u;
                std::memcpy(&packed_eid, &uc.extra[2], sizeof(uint32_t));
                if ((uc.kind == T1_UI_CMD_IMAGE || uc.kind == T1_UI_CMD_TEXT_GLYPH) &&
                    uc.texture_id >= T1_MAX_UI_TEXTURES) {
                    ++ledger.dropped_ui_tex_oob;
                    ledger.record_first_error(SubmissionDropReason::UiTexOob, u, packed_eid,
                                              uc.texture_id, T1_MAX_UI_TEXTURES);
                    continue;
                }
                if (scratch_ui_cmds_.size() >= cfg_.max_ui_cmds) {
                    ++ledger.dropped_ui_cap;
                    ledger.record_first_error(SubmissionDropReason::UiCap, u, packed_eid, u, cfg_.max_ui_cmds);
                    continue;
                }
                scratch_ui_cmds_.push_back(uc);
                ++ledger.accepted_2d;
            }
            ui_upload_ptr = scratch_ui_cmds_.data();
            ui_count      = static_cast<uint32_t>(scratch_ui_cmds_.size());
        }
    } else {
        scratch_ui_cmds_.clear();
        scratch_ui_cmds_.reserve(std::min(raw_ui_cnt, cfg_.max_ui_cmds));
        if (inspect_active) scratch_draw_table_ui_.reserve(std::min(raw_ui_cnt, cfg_.max_ui_cmds));
        for (uint32_t u = 0u; u < raw_ui_cnt; ++u) {
            const auto& uc = raw_ui_ptr[u];
            uint32_t packed_eid = 0u;
            std::memcpy(&packed_eid, &uc.extra[2], sizeof(uint32_t));
            uint32_t eff_eid    = packed_eid;
            uint64_t eff_cause  = 0u;
            uint64_t eff_tick   = 0u;
            std::string eff_pass = "ui_overlay";
            if (u < rec.ui_causal().size()) {
                const auto& cm = rec.ui_causal()[u];
                if (cm.entity_id != 0u) eff_eid = cm.entity_id;
                eff_cause = cm.cause_event_id;
                eff_tick  = cm.cause_tick;
                if (!cm.pass_name.empty()) eff_pass = cm.pass_name;
            }
            for (const auto& b : rec.ui_elem_bindings()) {
                const bool match_slot = (b.ui_cmd_index != T1_INVALID_INDEX && b.ui_cmd_index == u);
                const bool match_elem = (b.ui_cmd_index == T1_INVALID_INDEX && b.elem_id != T1_INVALID_INDEX && b.elem_id == packed_eid);
                if (match_slot || match_elem) {
                    if (b.entity_id != 0u) eff_eid = b.entity_id;
                    if (b.cause_event_id != 0u) eff_cause = b.cause_event_id;
                    if (b.cause_tick != 0u) eff_tick = b.cause_tick;
                }
            }
            auto make_ui_audit = [&](uint32_t accepted_idx, const char* stage, const char* reason) {
                if (!inspect_active) return;
                SubmissionAuditEntry2D ua{};
                ua.submitted_index   = u;
                ua.accepted_ui_index = accepted_idx;
                ua.kind              = uc.kind;
                ua.entity_id         = eff_eid;
                ua.cause_event_id    = eff_cause;
                ua.cause_tick        = eff_tick;
                ua.texture_id        = uc.texture_id;
                ua.slot_uploaded     = (uc.texture_id < T1_MAX_UI_TEXTURES) ? ui_texture_uploaded_[uc.texture_id] : false;
                ua.fill_rgba8        = uc.color_rgba8;
                ua.border_rgba8      = uc.border_rgba8;
                ua.border_width_px   = uc.border_width_px;
                std::memcpy(ua.rect_px,      uc.rect,      sizeof(float) * 4);
                std::memcpy(ua.clip_rect_px, uc.clip_rect, sizeof(float) * 4);
                ua.viewport_px[0]    = out_w_;
                ua.viewport_px[1]    = out_h_;
                ua.max_ui_cmds       = cfg_.max_ui_cmds;
                ua.drop_stage        = stage;
                ua.drop_reason       = reason;
                last_audit_log_.entries_2d.push_back(std::move(ua));
            };

            if ((uc.kind == T1_UI_CMD_IMAGE || uc.kind == T1_UI_CMD_TEXT_GLYPH) &&
                uc.texture_id >= T1_MAX_UI_TEXTURES) {
                ++ledger.dropped_ui_tex_oob;
                ledger.record_first_error(SubmissionDropReason::UiTexOob, u, packed_eid,
                                          uc.texture_id, T1_MAX_UI_TEXTURES);
                make_ui_audit(T1_INVALID_INDEX, "UI_SUBMISSION", "UI_TEXTURE_SLOT_OOB");
                continue;
            }
            if (scratch_ui_cmds_.size() >= cfg_.max_ui_cmds) {
                ++ledger.dropped_ui_cap;
                ledger.record_first_error(SubmissionDropReason::UiCap, u, packed_eid, u, cfg_.max_ui_cmds);
                make_ui_audit(T1_INVALID_INDEX, "UI_SUBMISSION", "UI_CMD_CAP_TRUNCATED");
                continue;
            }
            const uint32_t accepted_idx = static_cast<uint32_t>(scratch_ui_cmds_.size());
            scratch_ui_cmds_.push_back(uc);
            ++ledger.accepted_2d;
            if (inspect_active) {
                make_ui_audit(accepted_idx, "", "");
                CausalDrawRecord udr{};
                udr.pass_name      = eff_pass;
                udr.draw_index     = accepted_idx;
                udr.mesh_id        = T1_INVALID_INDEX;
                udr.material_id    = uc.texture_id;
                udr.object_id      = packed_eid;
                udr.entity_id      = eff_eid;
                udr.cause_event_id = eff_cause;
                udr.cause_tick     = eff_tick;
                scratch_draw_table_ui_.push_back(std::move(udr));
            }
        }
        ui_upload_ptr = scratch_ui_cmds_.data();
        ui_count      = static_cast<uint32_t>(scratch_ui_cmds_.size());
    }

    last_ledger_     = ledger;
    out_stats.ledger = ledger;
    if (ledger.dropped_skin_oob > 0u) {
        last_error_ = "RIG_POSE_APPLY_FAILED: skin palette bone count insufficient for skinned mesh";
    }
    if (cfg_.strict_submission && ledger.has_drops()) {
        out_stats.wall_ms = std::chrono::duration<double, std::milli>(Clock::now() - t_wall0).count();
        return false;
    }

    velocity_cut_count_ += frame_velocity_cuts;
    for (const auto& kv : scratch_inst_gens_) {
        instance_prev_generation_[kv.first] = kv.second;
    }

    // Build Frame UBO + Cull UBO + Tier UBO on CPU BEFORE acquiring Vulkan slot
    const auto& atm = rec.atmosphere();
    AeFrameCameraV3 cam = rec.camera();
    cam.width  = cfg_.width;
    cam.height = cfg_.height;
    if (!(cam.aspect > 1e-4f && std::isfinite(cam.aspect))) {
        cam.aspect = static_cast<float>(cfg_.width) / static_cast<float>(cfg_.height);
    }

    const T1CameraProjection cam_proj = rec.projection();
    float unjit_view[16], unjit_proj[16], unjit_vp[16], unjit_inv_vp[16];
    compute_camera_matrices_ext(cam, cam_proj, unjit_view, unjit_proj, unjit_vp, unjit_inv_vp, 0.0f, 0.0f);

    const bool use_taa_jitter = use_t3 || (aa_mode_ == T1AaMode::Taa);
    float jx_ndc = 0.0f;
    float jy_ndc = 0.0f;
    if (use_taa_jitter) {
        const uint32_t h_idx = static_cast<uint32_t>((temporal_frame_idx_ % 16u) + 1u);
        jx_ndc = (2.0f * (halton_seq(h_idx, 2u) - 0.5f)) / static_cast<float>(cfg_.width);
        jy_ndc = (2.0f * (halton_seq(h_idx, 3u) - 0.5f)) / static_cast<float>(cfg_.height);
    }

    T1FrameUbo ubo{};
    if (use_taa_jitter) {
        compute_camera_matrices_ext(cam, cam_proj, ubo.view, ubo.proj, ubo.view_proj, ubo.inv_view_proj, jx_ndc, jy_ndc);
    } else {
        std::memcpy(ubo.view,          unjit_view,   sizeof(float) * 16);
        std::memcpy(ubo.proj,          unjit_proj,   sizeof(float) * 16);
        std::memcpy(ubo.view_proj,     unjit_vp,     sizeof(float) * 16);
        std::memcpy(ubo.inv_view_proj, unjit_inv_vp, sizeof(float) * 16);
    }

    if (!use_t3) {
        compute_csm_matrices(cam, cam_proj, sun_dir, atm.csm_splits, ubo.csm_vp);
    }
    ubo.csm_splits[0]        = atm.csm_splits[0];
    ubo.csm_splits[1]        = atm.csm_splits[1];
    ubo.csm_splits[2]        = atm.csm_splits[2];
    ubo.csm_splits[3]        = atm.csm_bias;
    ubo.cam_pos[0]           = cam.position[0]; ubo.cam_pos[1] = cam.position[1]; ubo.cam_pos[2] = cam.position[2]; ubo.cam_pos[3] = rec.time_sec();
    ubo.sun_dir[0]           = sun_dir[0];      ubo.sun_dir[1] = sun_dir[1];      ubo.sun_dir[2] = sun_dir[2];      ubo.sun_dir[3] = sun_int;
    ubo.sun_color[0]         = sun_col[0];      ubo.sun_color[1] = sun_col[1];    ubo.sun_color[2] = sun_col[2];    ubo.sun_color[3] = atm.ambient_intensity;
    ubo.sky_horizon[0]       = atm.sky_horizon[0]; ubo.sky_horizon[1] = atm.sky_horizon[1]; ubo.sky_horizon[2] = atm.sky_horizon[2]; ubo.sky_horizon[3] = atm.cloud_strength;
    ubo.sky_zenith[0]        = atm.sky_zenith[0];  ubo.sky_zenith[1]  = atm.sky_zenith[1];  ubo.sky_zenith[2]  = atm.sky_zenith[2];  ubo.sky_zenith[3]  = atm.sun_disc_strength;
    ubo.fog_color_density[0] = atm.fog_color[0];   ubo.fog_color_density[1] = atm.fog_color[1]; ubo.fog_color_density[2] = atm.fog_color[2]; ubo.fog_color_density[3] = atm.fog_density;
    ubo.ambient_ground[0]    = atm.ambient_ground[0]; ubo.ambient_ground[1] = atm.ambient_ground[1]; ubo.ambient_ground[2] = atm.ambient_ground[2];
    ubo.ambient_ground[3]    = static_cast<float>(rec.shade_mode());
    ubo.ambient_sky[0]       = atm.ambient_sky[0];    ubo.ambient_sky[1]    = atm.ambient_sky[1];    ubo.ambient_sky[2]    = atm.ambient_sky[2];    ubo.ambient_sky[3]    = atm.sun_angular_rad;
    ubo.post_params[0]       = (cam.exposure > 1e-4f) ? cam.exposure : atm.exposure;
    ubo.post_params[1]       = atm.sscs_length_m;
    ubo.post_params[2]       = atm.sscs_thickness;
    ubo.post_params[3]       = atm.sscs_strength;
    ubo.dims_counts[0]       = cfg_.width;
    ubo.dims_counts[1]       = cfg_.height;
    ubo.dims_counts[2]       = light_count;
    ubo.dims_counts[3]       = active_n;
    ubo.flags_pad[0]         = rec.csm_enabled() ? 1u : 0u;
    ubo.flags_pad[1]         = rec.sscs_enabled() ? 1u : 0u;
    ubo.flags_pad[2]         = cfg_.csm_resolution;
    ubo.flags_pad[3]         = ui_count;

    AeGpuCullUbo cubo{};
    extract_frustum_planes_revz(unjit_vp, cubo.frustum);
    if (inspect_active) {
        last_audit_log_.cam_pos[0] = cam.position[0];
        last_audit_log_.cam_pos[1] = cam.position[1];
        last_audit_log_.cam_pos[2] = cam.position[2];
        const Vec3 cfwd = norm3({cam.target[0] - cam.position[0], cam.target[1] - cam.position[1], cam.target[2] - cam.position[2]});
        last_audit_log_.cam_fwd[0] = cfwd.x;
        last_audit_log_.cam_fwd[1] = cfwd.y;
        last_audit_log_.cam_fwd[2] = cfwd.z;
        std::memcpy(last_audit_log_.view,           unjit_view,   sizeof(float) * 16);
        std::memcpy(last_audit_log_.proj,           unjit_proj,   sizeof(float) * 16);
        std::memcpy(last_audit_log_.view_proj,      unjit_vp,     sizeof(float) * 16);
        std::memcpy(last_audit_log_.frustum_planes, cubo.frustum, sizeof(float) * 24);
        last_audit_log_.z_near = std::max(cam.z_near, 0.01f);
        last_audit_log_.z_far  = std::max(cam.z_far, last_audit_log_.z_near + 1.0f);
    }
    if (!use_t3) {
        for (uint32_t c = 0u; c < T1_MAX_CSM_CASCADES; ++c) {
            extract_frustum_planes_revz(ubo.csm_vp[c], cubo.csm_frustum[c]);
        }
    }
    cubo.instance_count       = active_n;
    cubo.mesh_count           = static_cast<uint32_t>(meshes_.size());
    cubo.skin_mesh_count      = static_cast<uint32_t>(skin_meshes_.size());
    cubo.max_global_meshlets  = cfg_.max_global_meshlets;
    const bool need_csm_pass = (!use_t3 || active_custom_mat_slot_mask_ != 0u || (custom_fs_active_ && custom_fs_extended_));
    cubo.enable_csm           = (need_csm_pass && rec.csm_enabled() && sun_int > 1e-6f) ? 1u : 0u;
    cubo.enable_char_shadows  = rec.character_shadows_enabled() ? 1u : 0u;
    cubo.total_bones_capacity = static_cast<uint32_t>(curr_bone_n);

    T1LocalShadowTableGpu local_shadow_tbl{};
    uint32_t local_shadow_overflow = 0u;
    build_local_shadow_table(cam, cubo.frustum, lights_src_ptr, light_count,
                             rec.local_shadows_enabled(), local_shadow_tbl, &local_shadow_overflow);
    const uint32_t active_local_views = local_shadow_tbl.header[0];

    T2TierFrameUbo tubo{};
    if (use_t2) {
        if (temporal_reset_pending_ || temporal_frame_idx_ == 0u) {
            std::memcpy(prev_view_,          unjit_view, sizeof(float) * 16);
            std::memcpy(prev_proj_,          unjit_proj, sizeof(float) * 16);
            std::memcpy(prev_unjittered_vp_, unjit_vp,   sizeof(float) * 16);
        }
        std::memcpy(tubo.prev_view,          prev_view_,          sizeof(float) * 16);
        std::memcpy(tubo.prev_proj,          prev_proj_,          sizeof(float) * 16);
        std::memcpy(tubo.unjittered_vp,      unjit_vp,            sizeof(float) * 16);
        std::memcpy(tubo.prev_unjittered_vp, prev_unjittered_vp_, sizeof(float) * 16);
        extract_frustum_planes_revz(unjit_vp, tubo.frustum);
        tubo.jitter_ndc[0]   = jx_ndc;
        tubo.jitter_ndc[1]   = jy_ndc;
        tubo.jitter_ndc[2]   = prev_jitter_ndc_[0];
        tubo.jitter_ndc[3]   = prev_jitter_ndc_[1];
        tubo.proj_params[0]  = std::max(cam.z_near, 0.01f);
        tubo.proj_params[1]  = std::max(cam.z_far, tubo.proj_params[0] + 1.0f);
        tubo.proj_params[2]  = std::fabs(unjit_proj[0]);
        tubo.proj_params[3]  = std::fabs(unjit_proj[5]);
        tubo.vol_params[0]   = atm.vol_scattering;
        tubo.vol_params[1]   = atm.vol_anisotropy;
        tubo.vol_params[2]   = atm.vol_max_dist;
        tubo.vol_params[3]   = atm.gi_strength;
        tubo.water_params[0] = atm.water_ior;
        tubo.water_params[1] = atm.water_wave_scale;
        tubo.water_params[2] = atm.water_wave_strength;
        tubo.water_params[3] = atm.sun_angular_rad;
        tubo.water_absorb[0] = atm.water_absorption[0];
        tubo.water_absorb[1] = atm.water_absorption[1];
        tubo.water_absorb[2] = atm.water_absorption[2];
        tubo.water_absorb[3] = atm.sharpen_strength;
        tubo.hiz_dims[0]     = hiz_w_;
        tubo.hiz_dims[1]     = hiz_h_;
        tubo.hiz_dims[2]     = hiz_mips_;
        tubo.hiz_dims[3]     = static_cast<uint32_t>(temporal_frame_idx_);
        tubo.tier_flags[0]   = static_cast<uint32_t>(active_tier_);
        tubo.tier_flags[1]   = (cfg_.enable_hiz_cull && !temporal_reset_pending_) ? 1u : 0u;
        tubo.tier_flags[2]   = cfg_.enable_cone_cull ? 1u : 0u;
        tubo.tier_flags[3]   = temporal_reset_pending_ ? 1u : 0u;
        tubo.out_dims[0]     = out_w_;
        tubo.out_dims[1]     = out_h_;
        tubo.out_dims[2]     = half_w_;
        tubo.out_dims[3]     = half_h_;
        tubo.froxel_dims[0]  = T3_FROXEL_W;
        tubo.froxel_dims[1]  = T3_FROXEL_H;
        tubo.froxel_dims[2]  = T3_FROXEL_D;
        tubo.froxel_dims[3]  = std::max(cfg_.gi_rays_per_pixel, 1u);
        tubo.vol_extra[0]    = std::max(atm.vol_height_falloff, 0.0f);
        tubo.vol_extra[1]    = std::max(atm.vol_turbulence, 0.0f);
        tubo.vol_extra[2]    = atm.vol_base_height;
        tubo.vol_extra[3]    = std::max(sun_vol, 0.0f);
    }

    const double pre_cpu_ms = std::chrono::duration<double, std::milli>(Clock::now() - t_wall0).count();

    const uint64_t fidx   = frame_counter_++;
    const uint32_t ring_s = static_cast<uint32_t>(fidx % dev_->frames_in_flight());
    T1FrameSyncSlot& slot = dev_->acquire_frame_slot(fidx);
    flush_pending_descriptor_updates(ring_s);
    reclaim_deferred_resources(false);
    if (retired_pipelines_ && fidx >= dev_->frames_in_flight()) {
        retired_pipelines_->collect(dev_->device(), fidx);
    }
    auto& fb              = frame_bufs_[ring_s];
    VkCommandBuffer cmd   = slot.cmd;

    const auto t_rec0 = Clock::now();

    auto parse_gpu_ts = [](QualityTier tier, const std::vector<double>& ts, T1FrameStats& st) {
        if (ts.size() < 10u) return;
        st.cull_gpu_ms    = std::max(0.0, ts[1] - ts[0]);
        st.skin_gpu_ms    = std::max(0.0, ts[2] - ts[1]);
        st.cluster_gpu_ms = std::max(0.0, ts[3] - ts[2]);
        if (tier == QualityTier::T1) {
            st.csm_gpu_ms    = std::max(0.0, ts[4] - ts[3]);
            st.raster_gpu_ms = std::max(0.0, ts[5] - ts[4]);
            st.shade_gpu_ms  = std::max(0.0, ts[6] - ts[5]);
            st.ui_bin_gpu_ms = std::max(0.0, ts[7] - ts[6]);
            st.ui_gpu_ms     = std::max(0.0, ts[8] - ts[7]);
            st.copy_gpu_ms   = std::max(0.0, ts[9] - ts[8]);
            st.total_gpu_ms  = std::max(0.0, ts[9] - ts[0]);
        } else if (tier == QualityTier::T2 && ts.size() >= 12u) {
            st.csm_gpu_ms        = std::max(0.0, ts[4]  - ts[3]);
            st.hiz_visbuf_gpu_ms = std::max(0.0, ts[6]  - ts[5]);
            st.resolve_gpu_ms    = std::max(0.0, ts[7]  - ts[6]);
            st.shade_gpu_ms      = std::max(0.0, ts[8]  - ts[7]);
            st.ui_bin_gpu_ms     = std::max(0.0, ts[9]  - ts[8]);
            st.ui_gpu_ms         = std::max(0.0, ts[10] - ts[9]);
            st.copy_gpu_ms       = std::max(0.0, ts[11] - ts[10]);
            st.total_gpu_ms      = std::max(0.0, ts[11] - ts[0]);
        } else if (tier == QualityTier::T3 && ts.size() >= 17u) {
            st.blas_tlas_gpu_ms   = std::max(0.0, ts[4]  - ts[3]);
            st.hiz_visbuf_gpu_ms  = std::max(0.0, ts[6]  - ts[5]);
            st.resolve_gpu_ms     = std::max(0.0, ts[7]  - ts[6]);
            st.rq_shadow_gpu_ms   = std::max(0.0, ts[8]  - ts[7]);
            st.rq_gi_gpu_ms       = std::max(0.0, ts[9]  - ts[8]);
            st.froxel_gpu_ms      = std::max(0.0, ts[10] - ts[9]);
            st.shade_gpu_ms       = std::max(0.0, ts[11] - ts[10]);
            st.translucent_gpu_ms = std::max(0.0, ts[12] - ts[11]);
            st.taa_upscale_gpu_ms = std::max(0.0, ts[13] - ts[12]);
            st.ui_bin_gpu_ms      = std::max(0.0, ts[14] - ts[13]);
            st.ui_gpu_ms          = std::max(0.0, ts[15] - ts[14]);
            st.copy_gpu_ms        = std::max(0.0, ts[16] - ts[15]);
            st.total_gpu_ms       = std::max(0.0, ts[16] - ts[0]);
        }
    };

    // Harvest completed pipelined GPU timestamps & cull stats from the previous frame on this ring slot
    // (0 extra GPU fence stalls when do_readback == false!)
    if (!do_readback && fb.has_gpu_stats && fb.last_ts_end > 0u) {
        std::vector<double> prev_ts;
        if (dev_->read_slot_timestamps_ms(slot, fb.last_ts_end + 1u, prev_ts)) {
            parse_gpu_ts(fb.last_tier, prev_ts, out_stats);
        }
        AeGpuCullStats pcs{};
        std::memcpy(&pcs, dev_->get_buffer(fb.cull_stats).mapped, sizeof(pcs));
        out_stats.visible_main_instances   = pcs.visible_main;
        out_stats.visible_shadow_instances = pcs.visible_shadow;
        out_stats.total_skinned_actors     = pcs.total_skinned;
        out_stats.visible_skinned_actors   = pcs.visible_skinned;
        out_stats.draw_bucket_count        = pcs.main_buckets;

        T1DiagStatsGpu pdiag{};
        std::memcpy(&pdiag, dev_->get_buffer(fb.diag_stats).mapped, sizeof(pdiag));
        out_stats.nan_inf_count = pdiag.nan_inf_count;
    }

    // Optional swapchain image acquisition
    uint32_t sw_img_idx = 0u;
    const bool do_present = present_to_swapchain && dev_->swapchain_active() &&
                            dev_->acquire_swapchain_image(slot, sw_img_idx);

    // Stage C10 compact SoA delta/full uploads + DeviceLocal lights & UI cmds through AsyncUploadRing (0 runtime sync stalls!)
    bool any_async_uploads = false;
    if (delta_upload_n > 0u) {
        if (delta_mode == 1u && delta_idx_ptr) {
            (void)dev_->upload_buffer_async(fb.delta_indices, delta_idx_ptr,
                                            static_cast<uint64_t>(delta_upload_n) * sizeof(uint32_t), 0u);
            any_async_uploads = true;
        }
        if (delta_xf_ptr) {
            (void)dev_->upload_buffer_async(fb.delta_xforms, delta_xf_ptr,
                                            static_cast<uint64_t>(delta_upload_n) * sizeof(AeMat3x4), 0u);
            any_async_uploads = true;
        }
        if (delta_has_prev && delta_pxf_ptr) {
            (void)dev_->upload_buffer_async(fb.delta_prev_xforms, delta_pxf_ptr,
                                            static_cast<uint64_t>(delta_upload_n) * sizeof(AeMat3x4), 0u);
            any_async_uploads = true;
        }
        if (delta_has_metas && delta_meta_ptr) {
            (void)dev_->upload_buffer_async(fb.delta_metas, delta_meta_ptr,
                                            static_cast<uint64_t>(delta_upload_n) * sizeof(AeGpuInstanceMeta), 0u);
            any_async_uploads = true;
        }
    }
    if (light_count > 0u && lights_src_ptr != nullptr) {
        (void)dev_->upload_buffer_async(fb.lights, lights_src_ptr,
                                        static_cast<uint64_t>(light_count) * sizeof(T1LightGpu), 0u);
        any_async_uploads = true;
    }
    if (ui_count > 0u && ui_upload_ptr != nullptr) {
        (void)dev_->upload_buffer_async(fb.ui_cmds, ui_upload_ptr,
                                        static_cast<uint64_t>(ui_count) * sizeof(T1UiDrawCmdGpu), 0u);
        any_async_uploads = true;
    }
    if (any_async_uploads) {
        // Record staged copies + TRANSFER->SHADER barrier directly into this frame's command buffer!
        dev_->record_pending_uploads_to_slot(slot);
    }

    // Upload bone palettes (curr at [0..max_bones_total), prev at [max_bones_total..2*max_bones_total))
    if (curr_bone_n > 0u && cbones_ptr != nullptr) {
        auto* dst = static_cast<T1DualQuat*>(dev_->get_buffer(fb.curr_bones).mapped);
        std::memcpy(dst, cbones_ptr, curr_bone_n * sizeof(T1DualQuat));
        if (use_t2) {
            if (prev_bone_n > 0u && pbones_ptr != nullptr) {
                std::memcpy(dst + cfg_.max_bones_total, pbones_ptr, prev_bone_n * sizeof(T1DualQuat));
            } else {
                std::memcpy(dst + cfg_.max_bones_total, cbones_ptr, curr_bone_n * sizeof(T1DualQuat));
            }
        }
    }
    upload_frame_morph_weights(ring_s, rec);

    if (use_t3) {
        if (!scratch_t3_insts_.empty()) {
            std::memcpy(dev_->get_buffer(fb.instances).mapped, scratch_t3_insts_.data(),
                        scratch_t3_insts_.size() * sizeof(T1InstanceGpu));
        }
        if (!scratch_t3_rt_meta_.empty()) {
            std::memcpy(dev_->get_buffer(fb.t3_rt_meta).mapped, scratch_t3_rt_meta_.data(),
                        scratch_t3_rt_meta_.size() * sizeof(T3RtInstanceMetaGpu));
        }
        if (!scratch_ind_trans_.empty()) {
            std::memcpy(dev_->get_buffer(fb.indirect_trans).mapped, scratch_ind_trans_.data(),
                        scratch_ind_trans_.size() * sizeof(VkDrawIndexedIndirectCommand));
        }
    }

    // Upload UBOs and zero per-frame GPU diagnostic counters (lights & UI cmds already staged to DeviceLocal via AsyncUploadRing)
    T1DiagStatsGpu zero_diag{};
    std::memcpy(dev_->get_buffer(fb.diag_stats).mapped, &zero_diag, sizeof(zero_diag));
    std::memcpy(dev_->get_buffer(fb.ubo).mapped, &ubo, sizeof(ubo));
    std::memcpy(dev_->get_buffer(fb.cull_ubo).mapped, &cubo, sizeof(cubo));
    std::memcpy(dev_->get_buffer(fb.local_shadow_table).mapped, &local_shadow_tbl, sizeof(local_shadow_tbl));
    if (use_t2) {
        std::memcpy(dev_->get_buffer(fb.tier_ubo).mapped, &tubo, sizeof(tubo));
    }

    // =====================================================================
    // Pass 0A: C10 Compact SoA Delta Patch + GPU Frustum/CSM Cull + Bucket Prefix/Scatter/Sort
    // =====================================================================
    if (use_t3) {
        T1VulkanDevice::cmd_memory_barrier(cmd,
            VK_PIPELINE_STAGE_ALL_COMMANDS_BIT, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT,
            VK_ACCESS_MEMORY_READ_BIT | VK_ACCESS_MEMORY_WRITE_BIT,
            VK_ACCESS_MEMORY_READ_BIT | VK_ACCESS_MEMORY_WRITE_BIT);
    }
    vkCmdWriteTimestamp(cmd, VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT, slot.timestamp_pool, 0);

    // Prevent cross-frame WAR hazard on persistent DeviceLocal scene_xforms_/prev_xforms_/metas_
    {
        VkPipelineStageFlags prev_rd = VK_PIPELINE_STAGE_VERTEX_SHADER_BIT | VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT;
        if (use_t2) prev_rd |= VK_PIPELINE_STAGE_TASK_SHADER_BIT_EXT | VK_PIPELINE_STAGE_MESH_SHADER_BIT_EXT;
        T1VulkanDevice::cmd_memory_barrier(cmd, prev_rd, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                                           VK_ACCESS_SHADER_READ_BIT, VK_ACCESS_SHADER_WRITE_BIT);
    }

    if (active_n > 0u) {
        vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pipe_delta_);
        vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pl_delta_, 0, 1, &ds_delta_[ring_s], 0, nullptr);
        if (delta_mode == 2u) {
            SceneDeltaPushConst dpc{2u, delta_upload_n, delta_has_metas ? 1u : 0u, delta_has_prev ? 1u : 0u,
                                    delta_reset_prev ? 1u : 0u, active_n};
            vkCmdPushConstants(cmd, pl_delta_, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(dpc), &dpc);
            vkCmdDispatch(cmd, (delta_upload_n + 255u) >> 8u, 1u, 1u);
        } else {
            // Snapshot previous frame transforms for motion vectors before scattering dirty slots
            SceneDeltaPushConst ppc{0u, active_n, 0u, 0u, 0u, active_n};
            vkCmdPushConstants(cmd, pl_delta_, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(ppc), &ppc);
            vkCmdDispatch(cmd, (active_n + 255u) >> 8u, 1u, 1u);
            if (delta_mode == 1u && delta_upload_n > 0u) {
                T1VulkanDevice::cmd_memory_barrier(cmd,
                    VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                    VK_ACCESS_SHADER_WRITE_BIT, VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT);
                SceneDeltaPushConst dpc{1u, delta_upload_n, delta_has_metas ? 1u : 0u, 0u,
                                        delta_reset_prev ? 1u : 0u, active_n};
                vkCmdPushConstants(cmd, pl_delta_, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(dpc), &dpc);
                vkCmdDispatch(cmd, (delta_upload_n + 255u) >> 8u, 1u, 1u);
            }
        }
    }

    // Clear per-frame cull counters & skin active map on GPU
    const uint32_t mesh_cnt = static_cast<uint32_t>(meshes_.size());
    const uint32_t skin_cnt = static_cast<uint32_t>(skin_meshes_.size());
    vkCmdFillBuffer(cmd, dev_->get_buffer(fb.cull_control).buf, 0, 64u, 0u);
    vkCmdFillBuffer(cmd, dev_->get_buffer(fb.cull_stats).buf,   0, sizeof(AeGpuCullStats), 0u);
    if (mesh_cnt > 0u) {
        vkCmdFillBuffer(cmd, dev_->get_buffer(fb.mesh_buckets).buf, 0,
                        static_cast<VkDeviceSize>(mesh_cnt) * 16u, 0u);
        if (!dev_->draw_indirect_count_enabled()) {
            vkCmdFillBuffer(cmd, dev_->get_buffer(fb.indirect_main).buf, 0,
                            static_cast<VkDeviceSize>(mesh_cnt) * sizeof(VkDrawIndexedIndirectCommand), 0u);
            vkCmdFillBuffer(cmd, dev_->get_buffer(fb.indirect_shadow).buf, 0,
                            static_cast<VkDeviceSize>(mesh_cnt) * sizeof(VkDrawIndexedIndirectCommand), 0u);
        }
    }
    if (skin_cnt > 0u) {
        vkCmdFillBuffer(cmd, dev_->get_buffer(fb.skin_slot_pose).buf, 0,
                        static_cast<VkDeviceSize>(skin_cnt) * sizeof(uint32_t), T1_INVALID_INDEX);
    }
    if (active_local_views > 0u) {
        const uint32_t ls_init_ctrl[8] = {0u, 0u, max_local_shadow_pairs_, 0u, 0u, 1u, 1u, 0u};
        vkCmdUpdateBuffer(cmd, dev_->get_buffer(fb.local_control).buf, 0, sizeof(ls_init_ctrl), ls_init_ctrl);
        if (mesh_cnt > 0u) {
            vkCmdFillBuffer(cmd, dev_->get_buffer(fb.local_mesh_buckets).buf, 0,
                            static_cast<VkDeviceSize>(mesh_cnt) * 8u, 0u);
            if (!dev_->draw_indirect_count_enabled()) {
                vkCmdFillBuffer(cmd, dev_->get_buffer(fb.local_indirect).buf, 0,
                                static_cast<VkDeviceSize>(mesh_cnt) * sizeof(VkDrawIndexedIndirectCommand), 0u);
            }
        }
    }

    T1VulkanDevice::cmd_memory_barrier(cmd,
        VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_TRANSFER_BIT,
        VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
        VK_ACCESS_SHADER_WRITE_BIT | VK_ACCESS_TRANSFER_WRITE_BIT,
        VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT);

    if (active_n > 0u && mesh_cnt > 0u) {
        const uint32_t inst_wg = (active_n + 255u) >> 8u;
        vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pl_cull_, 0, 1, &ds_cull_[ring_s], 0, nullptr);

        // 1. Frustum + 3-Cascade CSM Culling + Bucket Histogram + Visible Skin Marking
        vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pipe_cull_);
        vkCmdDispatch(cmd, inst_wg, 1u, 1u);

        // 1B. Local Light Shadow Atlas Culling (also marks off-camera shadow-casting skinned actors!)
        if (active_local_views > 0u) {
            vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pl_local_shadow_cull_, 0, 1, &ds_local_shadow_cull_[ring_s], 0, nullptr);
            vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pipe_local_shadow_cull_);
            vkCmdDispatch(cmd, inst_wg, 1u, 1u);
            vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pl_cull_, 0, 1, &ds_cull_[ring_s], 0, nullptr);
        }
        T1VulkanDevice::cmd_memory_barrier(cmd,
            VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
            VK_ACCESS_SHADER_WRITE_BIT, VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT);

        // 2. Deterministic Prefix Sum -> Compacted Indirect Draw Commands + Visible Skin Jobs
        vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pipe_cull_prefix_);
        vkCmdDispatch(cmd, 1u, 1u, 1u);
        if (active_local_views > 0u) {
            vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pl_local_shadow_cull_, 0, 1, &ds_local_shadow_cull_[ring_s], 0, nullptr);
            vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pipe_local_shadow_prefix_);
            vkCmdDispatch(cmd, 1u, 1u, 1u);
            vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pl_cull_, 0, 1, &ds_cull_[ring_s], 0, nullptr);
        }
        T1VulkanDevice::cmd_memory_barrier(cmd,
            VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
            VK_ACCESS_SHADER_WRITE_BIT, VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT);

        // 3. Scatter Visible Slot Indices into Mesh Buckets
        vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pipe_cull_scatter_);
        vkCmdDispatch(cmd, inst_wg, 1u, 1u);
        if (active_local_views > 0u) {
            vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pl_local_shadow_cull_, 0, 1, &ds_local_shadow_cull_[ring_s], 0, nullptr);
            vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pipe_local_shadow_scatter_);
            vkCmdDispatch(cmd, inst_wg, 1u, 1u);
        }
        T1VulkanDevice::cmd_memory_barrier(cmd,
            VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
            VK_PIPELINE_STAGE_DRAW_INDIRECT_BIT | VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
            VK_ACCESS_SHADER_WRITE_BIT,
            VK_ACCESS_INDIRECT_COMMAND_READ_BIT | VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT);

        // 4. Canonical Per-Bucket Sort (Batcher Merge Exchange) for 0-bit Deterministic Raster Tie-Breaking
        vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pipe_bucket_sort_);
        vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pl_sort_, 0, 1, &ds_sort_[ring_s], 0, nullptr);
        const uint32_t sort_main_flag = 0u;
        const uint32_t sort_shad_flag = 1u;
        if (!use_t2 || active_custom_mat_slot_mask_ != 0u) {
            vkCmdPushConstants(cmd, pl_sort_, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(uint32_t), &sort_main_flag);
            vkCmdDispatchIndirect(cmd, dev_->get_buffer(fb.cull_control).buf, 16u);
        }
        if (need_csm_pass && rec.csm_enabled() && sun_int > 1e-6f) {
            vkCmdPushConstants(cmd, pl_sort_, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(uint32_t), &sort_shad_flag);
            vkCmdDispatchIndirect(cmd, dev_->get_buffer(fb.cull_control).buf, 32u);
        }
        if (active_local_views > 0u) {
            vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pl_sort_, 0, 1, &ds_local_shadow_sort_[ring_s], 0, nullptr);
            vkCmdPushConstants(cmd, pl_sort_, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(uint32_t), &sort_main_flag);
            vkCmdDispatchIndirect(cmd, dev_->get_buffer(fb.local_control).buf, 16u);
        }

        T1VulkanDevice::cmd_memory_barrier(cmd,
            VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
            VK_PIPELINE_STAGE_DRAW_INDIRECT_BIT | VK_PIPELINE_STAGE_VERTEX_SHADER_BIT |
            VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_HOST_BIT,
            VK_ACCESS_SHADER_WRITE_BIT,
            VK_ACCESS_INDIRECT_COMMAND_READ_BIT | VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_HOST_READ_BIT);
    }
    vkCmdWriteTimestamp(cmd, VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT, slot.timestamp_pool, 1);

    // =====================================================================
    // Pass 0B: Visible-Only Single-Dispatch Pre-Skinning Morph + 8-Bone GPU DQS Skinning
    // =====================================================================
    if (skin_cnt > 0u && (curr_bone_n > 0u || has_any_morph_mesh_) && active_n > 0u) {
        VkPipelineStageFlags prior_stage = VK_PIPELINE_STAGE_VERTEX_INPUT_BIT | VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT |
                                           VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT;
        VkAccessFlags        prior_acc   = VK_ACCESS_VERTEX_ATTRIBUTE_READ_BIT | VK_ACCESS_SHADER_READ_BIT;
        if (use_t2) prior_stage |= VK_PIPELINE_STAGE_MESH_SHADER_BIT_EXT;
        if (use_t3) {
            prior_stage |= VK_PIPELINE_STAGE_ACCELERATION_STRUCTURE_BUILD_BIT_KHR;
            prior_acc   |= VK_ACCESS_ACCELERATION_STRUCTURE_READ_BIT_KHR;
        }
        T1VulkanDevice::cmd_buffer_barrier(
            cmd, dev_->get_buffer(unified_vbo_).buf,
            prior_stage, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
            prior_acc, VK_ACCESS_SHADER_WRITE_BIT);
        if (use_t2) {
            T1VulkanDevice::cmd_buffer_barrier(
                cmd, dev_->get_buffer(unified_prev_vbo_).buf,
                VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                VK_ACCESS_SHADER_READ_BIT, VK_ACCESS_SHADER_WRITE_BIT);
        }

        vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pipe_skin_);
        vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pl_skin_, 0, 1, &ds_skin_[ring_s], 0, nullptr);
        const T1SkinPushConst spc{cfg_.max_bones_total, use_t2 ? 1u : 0u};
        vkCmdPushConstants(cmd, pl_skin_, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(spc), &spc);
        vkCmdDispatchIndirect(cmd, dev_->get_buffer(fb.cull_control).buf, 48u);

        VkPipelineStageFlags dst_stage = VK_PIPELINE_STAGE_VERTEX_INPUT_BIT;
        VkAccessFlags        dst_acc   = VK_ACCESS_VERTEX_ATTRIBUTE_READ_BIT;
        if (use_t2) {
            dst_stage |= VK_PIPELINE_STAGE_MESH_SHADER_BIT_EXT | VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT;
            dst_acc   |= VK_ACCESS_SHADER_READ_BIT;
        }
        if (use_t3) {
            dst_stage |= VK_PIPELINE_STAGE_ACCELERATION_STRUCTURE_BUILD_BIT_KHR | VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT;
            dst_acc   |= VK_ACCESS_ACCELERATION_STRUCTURE_READ_BIT_KHR | VK_ACCESS_SHADER_READ_BIT;
        }
        T1VulkanDevice::cmd_buffer_barrier(
            cmd, dev_->get_buffer(unified_vbo_).buf,
            VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, dst_stage,
            VK_ACCESS_SHADER_WRITE_BIT, dst_acc);
        if (use_t2) {
            T1VulkanDevice::cmd_buffer_barrier(
                cmd, dev_->get_buffer(unified_prev_vbo_).buf,
                VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                VK_ACCESS_SHADER_WRITE_BIT, VK_ACCESS_SHADER_READ_BIT);
        }
    }
    vkCmdWriteTimestamp(cmd, VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT, slot.timestamp_pool, 2);

    // =====================================================================
    // Pass 0C: Deterministic 16 x 9 x 24 Clustered Light Assignment (up to 2,048 dynamic lights)
    // =====================================================================
    {
        vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pipe_cluster_);
        vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pl_cluster_, 0, 1, &ds_cluster_[ring_s], 0, nullptr);
        ClusterPushConst cpc{};
        cpc.z_near      = std::max(cam.z_near, 0.05f);
        cpc.z_far       = std::max(cam.z_far, cpc.z_near + 1.0f);
        cpc.light_count = light_count;
        cpc.enabled     = (light_count > 0u) ? 1u : 0u;
        vkCmdPushConstants(cmd, pl_cluster_, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(cpc), &cpc);
        vkCmdDispatch(cmd, T1_CLUSTER_X, T1_CLUSTER_Y, T1_CLUSTER_Z);

        T1VulkanDevice::cmd_buffer_barrier(
            cmd, dev_->get_buffer(fb.cluster_grid).buf,
            VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
            VK_ACCESS_SHADER_WRITE_BIT, VK_ACCESS_SHADER_READ_BIT);
    }
    vkCmdWriteTimestamp(cmd, VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT, slot.timestamp_pool, 3);

    VkBuffer vbo_handle = dev_->get_buffer(unified_vbo_).buf;
    VkBuffer ibo_handle = dev_->get_buffer(unified_ibo_).buf;
    VkDeviceSize zero_off = 0;

    auto cmd_draw_buckets = [&](VkBuffer ind_buf, VkDeviceSize count_off) {
        if (mesh_cnt == 0u || active_n == 0u) return;
        if (dev_->draw_indirect_count_enabled()) {
            dev_->pfn_cmd_draw_indexed_indirect_count()(
                cmd, ind_buf, 0, dev_->get_buffer(fb.cull_control).buf, count_off,
                mesh_cnt, sizeof(VkDrawIndexedIndirectCommand));
        } else {
            vkCmdDrawIndexedIndirect(cmd, ind_buf, 0, mesh_cnt, sizeof(VkDrawIndexedIndirectCommand));
        }
    };

    if (inspect_active) {
        VkImage od_img = dev_->get_texture(rt_inspect_overdraw_).img;
        VkImage tr_img = dev_->get_texture(rt_inspect_trans_packed_id_).img;
        VkClearColorValue zero_u{};
        VkImageSubresourceRange rng{VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1};
        T1VulkanDevice::cmd_transition_image(cmd, od_img,
            VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
            VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT,
            0, VK_ACCESS_TRANSFER_WRITE_BIT);
        vkCmdClearColorImage(cmd, od_img, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, &zero_u, 1, &rng);
        T1VulkanDevice::cmd_transition_image(cmd, od_img,
            VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, VK_IMAGE_LAYOUT_GENERAL,
            VK_PIPELINE_STAGE_TRANSFER_BIT,
            VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT | VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
            VK_ACCESS_TRANSFER_WRITE_BIT, VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT);

        T1VulkanDevice::cmd_transition_image(cmd, tr_img,
            VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
            VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT,
            0, VK_ACCESS_TRANSFER_WRITE_BIT);
        vkCmdClearColorImage(cmd, tr_img, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, &zero_u, 1, &rng);
        T1VulkanDevice::cmd_transition_image(cmd, tr_img,
            VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, VK_IMAGE_LAYOUT_GENERAL,
            VK_PIPELINE_STAGE_TRANSFER_BIT,
            VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT | VK_PIPELINE_STAGE_TRANSFER_BIT,
            VK_ACCESS_TRANSFER_WRITE_BIT, VK_ACCESS_SHADER_WRITE_BIT | VK_ACCESS_TRANSFER_READ_BIT);
    }

    uint32_t ts_uibin_idx = 7u;
    uint32_t ts_ui_idx    = 8u;
    uint32_t ts_end_idx   = 9u;

    // =====================================================================
    // Pass 0D: Unified Local Light Shadow Atlas (Point 6-face + Spot 1-tile, Shared T1/T2/T3!)
    // Always runs render pass to guarantee DEPTH_STENCIL_READ_ONLY_OPTIMAL layout for shading.
    // =====================================================================
    {
        const uint32_t ls_atlas = std::max(cfg_.local_shadow_atlas_res, 512u);
        VkClearValue cv{};
        cv.depthStencil = {1.0f, 0u};
        VkRenderPassBeginInfo rpbi{};
        rpbi.sType             = VK_STRUCTURE_TYPE_RENDER_PASS_BEGIN_INFO;
        rpbi.renderPass        = rp_local_shadow_;
        rpbi.framebuffer       = fb_local_shadow_;
        rpbi.renderArea.extent = {ls_atlas, ls_atlas};
        rpbi.clearValueCount   = 1;
        rpbi.pClearValues      = &cv;
        vkCmdBeginRenderPass(cmd, &rpbi, VK_SUBPASS_CONTENTS_INLINE);

        if (active_local_views > 0u && active_n > 0u && mesh_cnt > 0u) {
            vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, pipe_local_shadow_draw_);
            vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, pl_local_shadow_draw_, 0, 1, &ds_local_shadow_draw_[ring_s], 0, nullptr);
            vkCmdBindVertexBuffers(cmd, 0, 1, &vbo_handle, &zero_off);
            vkCmdBindIndexBuffer(cmd, ibo_handle, 0, VK_INDEX_TYPE_UINT32);
            if (dev_->draw_indirect_count_enabled()) {
                dev_->pfn_cmd_draw_indexed_indirect_count()(
                    cmd, dev_->get_buffer(fb.local_indirect).buf, 0,
                    dev_->get_buffer(fb.local_control).buf, 0,
                    mesh_cnt, sizeof(VkDrawIndexedIndirectCommand));
            } else {
                vkCmdDrawIndexedIndirect(cmd, dev_->get_buffer(fb.local_indirect).buf, 0,
                                         mesh_cnt, sizeof(VkDrawIndexedIndirectCommand));
            }
        }
        vkCmdEndRenderPass(cmd);
    }

    if (!use_t2) {
        // =================================================================
        // QualityTier::T1 — GPU-Driven Indirect Instanced Raster + 3-Cascade CSM + Clustered Shade + SSCS
        // =================================================================
        for (uint32_t c = 0; c < T1_MAX_CSM_CASCADES; ++c) {
            VkClearValue cv{};
            cv.depthStencil = {1.0f, 0u};
            VkRenderPassBeginInfo rpbi{};
            rpbi.sType             = VK_STRUCTURE_TYPE_RENDER_PASS_BEGIN_INFO;
            rpbi.renderPass        = rp_csm_;
            rpbi.framebuffer       = fb_csm_[c];
            rpbi.renderArea.extent = {cfg_.csm_resolution, cfg_.csm_resolution};
            rpbi.clearValueCount   = 1;
            rpbi.pClearValues      = &cv;
            vkCmdBeginRenderPass(cmd, &rpbi, VK_SUBPASS_CONTENTS_INLINE);

            if (rec.csm_enabled() && sun_int > 1e-6f && active_n > 0u && mesh_cnt > 0u) {
                vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, pipe_csm_);
                vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, pl_csm_, 0, 1, &ds_raster_[ring_s], 0, nullptr);
                vkCmdBindVertexBuffers(cmd, 0, 1, &vbo_handle, &zero_off);
                vkCmdBindIndexBuffer(cmd, ibo_handle, 0, VK_INDEX_TYPE_UINT32);
                vkCmdPushConstants(cmd, pl_csm_, VK_SHADER_STAGE_VERTEX_BIT, 0, sizeof(uint32_t), &c);
                cmd_draw_buckets(dev_->get_buffer(fb.indirect_shadow).buf, 4u);
            }
            vkCmdEndRenderPass(cmd);
        }
        vkCmdWriteTimestamp(cmd, VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT, slot.timestamp_pool, 4);

        if (inspect_active) {
            VkClearValue cvs[6]{};
            cvs[0].color = {{0.0f, 0.0f, 0.0f, 0.0f}};
            cvs[1].color = {{0.0f, 1.0f, 0.0f, 0.5f}};
            cvs[2].color = {{0.0f, 0.0f, 0.0f, 1.0f}};
            cvs[3].color.uint32[0] = 0u;
            cvs[4].color.uint32[0] = 0u;
            cvs[5].depthStencil    = {0.0f, 0u};

            VkRenderPassBeginInfo rpbi{};
            rpbi.sType             = VK_STRUCTURE_TYPE_RENDER_PASS_BEGIN_INFO;
            rpbi.renderPass        = rp_gbuf_inspect_;
            rpbi.framebuffer       = fb_gbuf_inspect_;
            rpbi.renderArea.extent = {cfg_.width, cfg_.height};
            rpbi.clearValueCount   = 6;
            rpbi.pClearValues      = cvs;
            vkCmdBeginRenderPass(cmd, &rpbi, VK_SUBPASS_CONTENTS_INLINE);

            if (active_n > 0u && mesh_cnt > 0u) {
                const VkViewport full_vp{0.0f, 0.0f, static_cast<float>(cfg_.width), static_cast<float>(cfg_.height), 0.0f, 1.0f};
                const VkRect2D   full_sc{{0, 0}, {cfg_.width, cfg_.height}};
                vkCmdSetViewport(cmd, 0, 1, &full_vp);
                vkCmdSetScissor(cmd, 0, 1, &full_sc);
                vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, pipe_raster_inspect_);
                VkDescriptorSet sets[2] = {ds_raster_[ring_s], ds_inspect_frag_};
                vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, pl_raster_inspect_, 0, 2, sets, 0, nullptr);
                vkCmdBindVertexBuffers(cmd, 0, 1, &vbo_handle, &zero_off);
                vkCmdBindIndexBuffer(cmd, ibo_handle, 0, VK_INDEX_TYPE_UINT32);
                cmd_draw_buckets(dev_->get_buffer(fb.indirect_main).buf, 0u);
            }
            vkCmdEndRenderPass(cmd);
        } else {
            VkClearValue cvs[5]{};
            cvs[0].color = {{0.0f, 0.0f, 0.0f, 0.0f}};
            cvs[1].color = {{0.0f, 1.0f, 0.0f, 0.5f}};
            cvs[2].color = {{0.0f, 0.0f, 0.0f, 1.0f}};
            cvs[3].color.uint32[0] = 0u;
            cvs[4].depthStencil    = {0.0f, 0u};

            VkRenderPassBeginInfo rpbi{};
            rpbi.sType             = VK_STRUCTURE_TYPE_RENDER_PASS_BEGIN_INFO;
            rpbi.renderPass        = rp_gbuf_;
            rpbi.framebuffer       = fb_gbuf_;
            rpbi.renderArea.extent = {cfg_.width, cfg_.height};
            rpbi.clearValueCount   = 5;
            rpbi.pClearValues      = cvs;
            vkCmdBeginRenderPass(cmd, &rpbi, VK_SUBPASS_CONTENTS_INLINE);

            if (active_n > 0u && mesh_cnt > 0u) {
                const VkViewport full_vp{0.0f, 0.0f, static_cast<float>(cfg_.width), static_cast<float>(cfg_.height), 0.0f, 1.0f};
                const VkRect2D   full_sc{{0, 0}, {cfg_.width, cfg_.height}};
                vkCmdSetViewport(cmd, 0, 1, &full_vp);
                vkCmdSetScissor(cmd, 0, 1, &full_sc);
                vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, pipe_raster_);
                vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, pl_raster_, 0, 1, &ds_raster_[ring_s], 0, nullptr);
                vkCmdBindVertexBuffers(cmd, 0, 1, &vbo_handle, &zero_off);
                vkCmdBindIndexBuffer(cmd, ibo_handle, 0, VK_INDEX_TYPE_UINT32);
                cmd_draw_buckets(dev_->get_buffer(fb.indirect_main).buf, 0u);
            }
            vkCmdEndRenderPass(cmd);
        }
        if (active_custom_mat_slot_mask_ != 0u && active_n > 0u && mesh_cnt > 0u) {
            cmd_record_custom_material_pass(cmd, ring_s, active_n, mesh_cnt, inspect_active);
        }
        vkCmdWriteTimestamp(cmd, VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT, slot.timestamp_pool, 5);

        T1VulkanDevice::cmd_transition_image(
            cmd, dev_->get_texture(rt_color_out_).img,
            VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_GENERAL,
            VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
            0, VK_ACCESS_SHADER_WRITE_BIT);
        T1VulkanDevice::cmd_transition_image(
            cmd, dev_->get_texture(rt_shadow_mask_).img,
            VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_GENERAL,
            VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
            0, VK_ACCESS_SHADER_WRITE_BIT);

        const uint32_t write_hdr_flag =
            (custom_fs_active_ && custom_fs_stage_ == T1CustomFullscreenStage::PreTonemapHdr && rt_custom_fs_hdr_) ? 1u : 0u;
        if (write_hdr_flag != 0u) {
            T1VulkanDevice::cmd_transition_image(
                cmd, dev_->get_texture(rt_custom_fs_hdr_).img,
                VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_GENERAL,
                VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                0, VK_ACCESS_SHADER_WRITE_BIT);
        }

        const ShadeTilePushConst full_tile{0u, 0u, cfg_.width, cfg_.height, write_hdr_flag};
        if (inspect_active) {
            T1VulkanDevice::cmd_transition_image(
                cmd, dev_->get_texture(rt_inspect_shadow_contact_).img,
                VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_GENERAL,
                VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                0, VK_ACCESS_SHADER_WRITE_BIT);
            vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pipe_shade_inspect_);
            VkDescriptorSet sets[2] = {ds_shade_[ring_s], ds_inspect_shade_};
            vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pl_shade_inspect_, 0, 2, sets, 0, nullptr);
            vkCmdPushConstants(cmd, pl_shade_inspect_, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(full_tile), &full_tile);
        } else {
            vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pipe_shade_);
            vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pl_shade_, 0, 1, &ds_shade_[ring_s], 0, nullptr);
            vkCmdPushConstants(cmd, pl_shade_, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(full_tile), &full_tile);
        }
        vkCmdDispatch(cmd, (cfg_.width + 7u) / 8u, (cfg_.height + 7u) / 8u, 1u);
        if (!scratch_t1_trans_alpha_.empty() || !scratch_t1_trans_wboit_.empty()) {
            cmd_record_t1_translucent(cmd, ring_s);
        }
        if (aa_mode_ != T1AaMode::None) {
            cmd_record_t1_aa(cmd, unjit_inv_vp);
        }
        vkCmdWriteTimestamp(cmd, VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT, slot.timestamp_pool, 6);
        ts_uibin_idx = 7u;
        ts_ui_idx    = 8u;
        ts_end_idx   = 9u;
    } else if (!use_t3) {
        // =================================================================
        // QualityTier::T2 — GPU-Expanded Meshlet + 2-Pass Hi-Z VisBuf + Identical Clustered shade()
        // =================================================================
        for (uint32_t c = 0; c < T1_MAX_CSM_CASCADES; ++c) {
            VkClearValue cv{};
            cv.depthStencil = {1.0f, 0u};
            VkRenderPassBeginInfo rpbi{};
            rpbi.sType             = VK_STRUCTURE_TYPE_RENDER_PASS_BEGIN_INFO;
            rpbi.renderPass        = rp_csm_;
            rpbi.framebuffer       = fb_csm_[c];
            rpbi.renderArea.extent = {cfg_.csm_resolution, cfg_.csm_resolution};
            rpbi.clearValueCount   = 1;
            rpbi.pClearValues      = &cv;
            vkCmdBeginRenderPass(cmd, &rpbi, VK_SUBPASS_CONTENTS_INLINE);

            if (rec.csm_enabled() && sun_int > 1e-6f && active_n > 0u && mesh_cnt > 0u) {
                vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, pipe_csm_);
                vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, pl_csm_, 0, 1, &ds_raster_[ring_s], 0, nullptr);
                vkCmdBindVertexBuffers(cmd, 0, 1, &vbo_handle, &zero_off);
                vkCmdBindIndexBuffer(cmd, ibo_handle, 0, VK_INDEX_TYPE_UINT32);
                vkCmdPushConstants(cmd, pl_csm_, VK_SHADER_STAGE_VERTEX_BIT, 0, sizeof(uint32_t), &c);
                cmd_draw_buckets(dev_->get_buffer(fb.indirect_shadow).buf, 4u);
            }
            vkCmdEndRenderPass(cmd);
        }
        vkCmdWriteTimestamp(cmd, VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT, slot.timestamp_pool, 4);

        cmd_record_t2_visbuf(cmd, ring_s, active_n, inspect_active, slot, 5u, 6u, 7u);
        if (active_custom_mat_slot_mask_ != 0u && active_n > 0u && mesh_cnt > 0u) {
            cmd_record_custom_material_pass(cmd, ring_s, active_n, mesh_cnt, inspect_active);
        }

        T1VulkanDevice::cmd_transition_image(
            cmd, dev_->get_texture(rt_color_out_).img,
            VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_GENERAL,
            VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
            0, VK_ACCESS_SHADER_WRITE_BIT);
        T1VulkanDevice::cmd_transition_image(
            cmd, dev_->get_texture(rt_shadow_mask_).img,
            VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_GENERAL,
            VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
            0, VK_ACCESS_SHADER_WRITE_BIT);

        const uint32_t write_hdr_flag =
            (custom_fs_active_ && custom_fs_stage_ == T1CustomFullscreenStage::PreTonemapHdr && rt_custom_fs_hdr_) ? 1u : 0u;
        if (write_hdr_flag != 0u) {
            T1VulkanDevice::cmd_transition_image(
                cmd, dev_->get_texture(rt_custom_fs_hdr_).img,
                VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_GENERAL,
                VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                0, VK_ACCESS_SHADER_WRITE_BIT);
        }

        const ShadeTilePushConst full_tile{0u, 0u, cfg_.width, cfg_.height, write_hdr_flag};
        if (inspect_active) {
            T1VulkanDevice::cmd_transition_image(
                cmd, dev_->get_texture(rt_inspect_shadow_contact_).img,
                VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_GENERAL,
                VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                0, VK_ACCESS_SHADER_WRITE_BIT);
            vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pipe_shade_inspect_);
            VkDescriptorSet sets[2] = {ds_shade_[ring_s], ds_inspect_shade_};
            vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pl_shade_inspect_, 0, 2, sets, 0, nullptr);
            vkCmdPushConstants(cmd, pl_shade_inspect_, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(full_tile), &full_tile);
        } else {
            vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pipe_shade_);
            vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pl_shade_, 0, 1, &ds_shade_[ring_s], 0, nullptr);
            vkCmdPushConstants(cmd, pl_shade_, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(full_tile), &full_tile);
        }
        vkCmdDispatch(cmd, (cfg_.width + 7u) / 8u, (cfg_.height + 7u) / 8u, 1u);
        if (!scratch_t1_trans_alpha_.empty() || !scratch_t1_trans_wboit_.empty()) {
            cmd_record_t1_translucent(cmd, ring_s);
        }
        if (aa_mode_ != T1AaMode::None) {
            cmd_record_t1_aa(cmd, unjit_inv_vp);
        }
        vkCmdWriteTimestamp(cmd, VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT, slot.timestamp_pool, 8);
        ts_uibin_idx = 9u;
        ts_ui_idx    = 10u;
        ts_end_idx   = 11u;
    } else {
        // =================================================================
        // QualityTier::T3 — GPU-Expanded T2 VisBuf + Dynamic BLAS/TLAS + RQ Shadow + SVGF GI + Froxel + Clustered HDR
        // =================================================================
        uint64_t skin_poses_hash = ae::core::xxh3_64(
            scratch_active_skin_blas_.data(),
            scratch_active_skin_blas_.size() * sizeof(uint32_t),
            0x534B494E504F5345ULL);
        if (curr_bone_n > 0u && cbones_ptr != nullptr) {
            skin_poses_hash = ae::core::xxh3_64(
                cbones_ptr,
                curr_bone_n * sizeof(T1DualQuat),
                skin_poses_hash);
        }
        cmd_update_t3_blas_tlas(cmd, ring_s, scratch_active_skin_blas_, scratch_tlas_insts_, skin_poses_hash);
        vkCmdWriteTimestamp(cmd, VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT, slot.timestamp_pool, 4);

        cmd_record_t2_visbuf(cmd, ring_s, active_n, inspect_active, slot, 5u, 6u, 7u);
        if (active_custom_mat_slot_mask_ != 0u || (custom_fs_active_ && custom_fs_extended_)) {
            // Ensure rt_csm_depth_ is in DEPTH_STENCIL_READ_ONLY_OPTIMAL on T3 before custom passes sample uCsmDepth.
            for (uint32_t c = 0; c < T1_MAX_CSM_CASCADES; ++c) {
                VkClearValue cv{};
                cv.depthStencil = {1.0f, 0u};
                VkRenderPassBeginInfo rpbi{};
                rpbi.sType             = VK_STRUCTURE_TYPE_RENDER_PASS_BEGIN_INFO;
                rpbi.renderPass        = rp_csm_;
                rpbi.framebuffer       = fb_csm_[c];
                rpbi.renderArea.extent = {cfg_.csm_resolution, cfg_.csm_resolution};
                rpbi.clearValueCount   = 1;
                rpbi.pClearValues      = &cv;
                vkCmdBeginRenderPass(cmd, &rpbi, VK_SUBPASS_CONTENTS_INLINE);
                if (rec.csm_enabled() && sun_int > 1e-6f && active_n > 0u && mesh_cnt > 0u) {
                    vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, pipe_csm_);
                    vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, pl_csm_, 0, 1, &ds_raster_[ring_s], 0, nullptr);
                    vkCmdBindVertexBuffers(cmd, 0, 1, &vbo_handle, &zero_off);
                    vkCmdBindIndexBuffer(cmd, ibo_handle, 0, VK_INDEX_TYPE_UINT32);
                    vkCmdPushConstants(cmd, pl_csm_, VK_SHADER_STAGE_VERTEX_BIT, 0, sizeof(uint32_t), &c);
                    cmd_draw_buckets(dev_->get_buffer(fb.indirect_shadow).buf, 4u);
                }
                vkCmdEndRenderPass(cmd);
            }
        }
        if (active_custom_mat_slot_mask_ != 0u && active_n > 0u && mesh_cnt > 0u) {
            cmd_record_custom_material_pass(cmd, ring_s, active_n, mesh_cnt, inspect_active);
        }

        cmd_record_t3_lighting_and_upscale(
            cmd, ring_s, static_cast<uint32_t>(scratch_ind_trans_.size()), inspect_active, slot,
            8u, 9u, 10u, 11u, 12u, 13u);
        ts_uibin_idx = 14u;
        ts_ui_idx    = 15u;
        ts_end_idx   = 16u;
    }

    // =====================================================================
    // Optional Custom Full-Screen Post-Process Pass (Before 2D UI Overlay — Shared T1/T2/T3!)
    // =====================================================================
    if (custom_fs_active_ && pipe_custom_fs_ != VK_NULL_HANDLE) {
        cmd_record_custom_fullscreen_pass(cmd, ring_s, use_t3, static_cast<uint32_t>(temporal_frame_idx_ & 1u));
    }

    // =====================================================================
    // Final UI Pass (2-Level 16x16 Screen-Tile Binning + Overlay, Shared T1/T2/T3!)
    // =====================================================================
    if (inspect_active) {
        VkImage ui_id_img = dev_->get_texture(rt_inspect_ui_id_).img;
        VkClearColorValue zero_u{};
        VkImageSubresourceRange rng{VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1};
        T1VulkanDevice::cmd_transition_image(cmd, ui_id_img,
            VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
            VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT,
            0, VK_ACCESS_TRANSFER_WRITE_BIT);
        vkCmdClearColorImage(cmd, ui_id_img, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, &zero_u, 1, &rng);
        T1VulkanDevice::cmd_transition_image(cmd, ui_id_img,
            VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, VK_IMAGE_LAYOUT_GENERAL,
            VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
            VK_ACCESS_TRANSFER_WRITE_BIT, VK_ACCESS_SHADER_WRITE_BIT);
    }
    if (ui_count > 0u) {
        vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pipe_ui_bin_);
        vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pl_ui_bin_, 0, 1, &ds_ui_bin_[ring_s], 0, nullptr);
        UiBinPushConst upc{ui_tiles_x_, ui_tiles_y_, ui_count, 0u};
        vkCmdPushConstants(cmd, pl_ui_bin_, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(upc), &upc);
        vkCmdDispatch(cmd, (ui_tiles_x_ + 3u) / 4u, (ui_tiles_y_ + 3u) / 4u, 1u);

        T1VulkanDevice::cmd_buffer_barrier(
            cmd, dev_->get_buffer(fb.ui_tile_buf).buf,
            VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
            VK_ACCESS_SHADER_WRITE_BIT, VK_ACCESS_SHADER_READ_BIT);
    }
    vkCmdWriteTimestamp(cmd, VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT, slot.timestamp_pool, ts_uibin_idx);

    if (ui_count > 0u) {
        T1VulkanDevice::cmd_transition_image(
            cmd, dev_->get_texture(rt_color_out_).img,
            VK_IMAGE_LAYOUT_GENERAL, VK_IMAGE_LAYOUT_GENERAL,
            VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
            VK_ACCESS_SHADER_WRITE_BIT, VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT);
        if (inspect_active) {
            T1VulkanDevice::cmd_transition_image(
                cmd, dev_->get_texture(rt_inspect_overdraw_).img,
                VK_IMAGE_LAYOUT_GENERAL, VK_IMAGE_LAYOUT_GENERAL,
                VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                VK_ACCESS_SHADER_WRITE_BIT, VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT);
            vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pipe_ui_inspect_);
            VkDescriptorSet sets[2] = {ds_ui_[ring_s], ds_inspect_ui_};
            vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pl_ui_inspect_, 0, 2, sets, 0, nullptr);
        } else {
            vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pipe_ui_);
            vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pl_ui_, 0, 1, &ds_ui_[ring_s], 0, nullptr);
        }
        vkCmdDispatch(cmd, (out_w_ + 7u) / 8u, (out_h_ + 7u) / 8u, 1u);
    }
    vkCmdWriteTimestamp(cmd, VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT, slot.timestamp_pool, ts_ui_idx);

    // =====================================================================
    // Optional On-Demand Offscreen Readback
    // =====================================================================
    VkImageLayout color_layout = VK_IMAGE_LAYOUT_GENERAL;
    if (do_readback) {
        T1VulkanDevice::cmd_transition_image(
            cmd, dev_->get_texture(rt_color_out_).img,
            VK_IMAGE_LAYOUT_GENERAL, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
            VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT,
            VK_ACCESS_SHADER_WRITE_BIT, VK_ACCESS_TRANSFER_READ_BIT);
        color_layout = VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL;

        T1VulkanDevice::cmd_transition_image(
            cmd, dev_->get_texture(rt_shadow_mask_).img,
            VK_IMAGE_LAYOUT_GENERAL, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
            VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT,
            VK_ACCESS_SHADER_WRITE_BIT, VK_ACCESS_TRANSFER_READ_BIT);

        T1VulkanDevice::cmd_transition_image(
            cmd, dev_->get_texture(rt_object_id_).img,
            VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
            VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT,
            VK_ACCESS_SHADER_READ_BIT, VK_ACCESS_TRANSFER_READ_BIT);

        T1VulkanDevice::cmd_transition_image(
            cmd, dev_->get_texture(rt_depth_).img,
            VK_IMAGE_LAYOUT_DEPTH_STENCIL_READ_ONLY_OPTIMAL, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
            VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT,
            VK_PIPELINE_STAGE_TRANSFER_BIT,
            VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_DEPTH_STENCIL_ATTACHMENT_READ_BIT,
            VK_ACCESS_TRANSFER_READ_BIT,
            VK_IMAGE_ASPECT_DEPTH_BIT);

        VkBufferImageCopy color_reg{};
        color_reg.imageSubresource.aspectMask = VK_IMAGE_ASPECT_COLOR_BIT;
        color_reg.imageSubresource.layerCount = 1;
        color_reg.imageExtent                 = {out_w_, out_h_, 1};
        vkCmdCopyImageToBuffer(cmd, dev_->get_texture(rt_color_out_).img, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
                               dev_->get_buffer(rb_color_).buf, 1, &color_reg);

        VkBufferImageCopy ren_reg{};
        ren_reg.imageSubresource.aspectMask = VK_IMAGE_ASPECT_COLOR_BIT;
        ren_reg.imageSubresource.layerCount = 1;
        ren_reg.imageExtent                 = {cfg_.width, cfg_.height, 1};
        vkCmdCopyImageToBuffer(cmd, dev_->get_texture(rt_shadow_mask_).img, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
                               dev_->get_buffer(rb_shadow_mask_).buf, 1, &ren_reg);
        vkCmdCopyImageToBuffer(cmd, dev_->get_texture(rt_object_id_).img, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
                               dev_->get_buffer(rb_object_id_).buf, 1, &ren_reg);

        ren_reg.imageSubresource.aspectMask = VK_IMAGE_ASPECT_DEPTH_BIT;
        vkCmdCopyImageToBuffer(cmd, dev_->get_texture(rt_depth_).img, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
                               dev_->get_buffer(rb_depth_).buf, 1, &ren_reg);

        if (inspect_active) {
            T1VulkanDevice::cmd_transition_image(
                cmd, dev_->get_texture(rt_normal_rough_).img,
                VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
                VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT,
                VK_ACCESS_SHADER_READ_BIT, VK_ACCESS_TRANSFER_READ_BIT);
            T1VulkanDevice::cmd_transition_image(
                cmd, dev_->get_texture(rt_inspect_packed_id_).img,
                VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
                VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT | VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                VK_PIPELINE_STAGE_TRANSFER_BIT,
                VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT | VK_ACCESS_SHADER_WRITE_BIT,
                VK_ACCESS_TRANSFER_READ_BIT);
            T1VulkanDevice::cmd_transition_image(
                cmd, dev_->get_texture(rt_inspect_ui_id_).img,
                VK_IMAGE_LAYOUT_GENERAL, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
                VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT,
                VK_ACCESS_SHADER_WRITE_BIT, VK_ACCESS_TRANSFER_READ_BIT);
            T1VulkanDevice::cmd_transition_image(
                cmd, dev_->get_texture(rt_inspect_shadow_contact_).img,
                VK_IMAGE_LAYOUT_GENERAL, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
                VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT,
                VK_ACCESS_SHADER_WRITE_BIT, VK_ACCESS_TRANSFER_READ_BIT);
            T1VulkanDevice::cmd_transition_image(
                cmd, dev_->get_texture(rt_inspect_overdraw_).img,
                VK_IMAGE_LAYOUT_GENERAL, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
                VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT | VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                VK_PIPELINE_STAGE_TRANSFER_BIT,
                VK_ACCESS_SHADER_WRITE_BIT, VK_ACCESS_TRANSFER_READ_BIT);
            T1VulkanDevice::cmd_transition_image(
                cmd, dev_->get_texture(rt_inspect_trans_packed_id_).img,
                VK_IMAGE_LAYOUT_GENERAL, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
                VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT | VK_PIPELINE_STAGE_TRANSFER_BIT,
                VK_PIPELINE_STAGE_TRANSFER_BIT,
                VK_ACCESS_SHADER_WRITE_BIT | VK_ACCESS_TRANSFER_WRITE_BIT, VK_ACCESS_TRANSFER_READ_BIT);

            ren_reg.imageSubresource.aspectMask = VK_IMAGE_ASPECT_COLOR_BIT;
            vkCmdCopyImageToBuffer(cmd, dev_->get_texture(rt_normal_rough_).img, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
                                   dev_->get_buffer(rb_inspect_normal_).buf, 1, &ren_reg);
            vkCmdCopyImageToBuffer(cmd, dev_->get_texture(rt_inspect_packed_id_).img, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
                                   dev_->get_buffer(rb_inspect_packed_id_).buf, 1, &ren_reg);
            vkCmdCopyImageToBuffer(cmd, dev_->get_texture(rt_inspect_trans_packed_id_).img, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
                                   dev_->get_buffer(rb_inspect_trans_packed_id_).buf, 1, &ren_reg);
            vkCmdCopyImageToBuffer(cmd, dev_->get_texture(rt_inspect_shadow_contact_).img, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
                                   dev_->get_buffer(rb_inspect_shadow_contact_).buf, 1, &ren_reg);
            vkCmdCopyImageToBuffer(cmd, dev_->get_texture(rt_inspect_overdraw_).img, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
                                   dev_->get_buffer(rb_inspect_overdraw_).buf, 1, &ren_reg);
            vkCmdCopyImageToBuffer(cmd, dev_->get_texture(rt_inspect_ui_id_).img, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
                                   dev_->get_buffer(rb_inspect_ui_id_).buf, 1, &color_reg);
            if (use_t2 && buf_inspect_cull_flags_) {
                T1VulkanDevice::cmd_buffer_barrier(
                    cmd, dev_->get_buffer(buf_inspect_cull_flags_).buf,
                    VK_PIPELINE_STAGE_TASK_SHADER_BIT_EXT | VK_PIPELINE_STAGE_TRANSFER_BIT,
                    VK_PIPELINE_STAGE_HOST_BIT,
                    VK_ACCESS_SHADER_WRITE_BIT | VK_ACCESS_TRANSFER_WRITE_BIT,
                    VK_ACCESS_HOST_READ_BIT);
            }
        }
    }

    // =====================================================================
    // Optional VK_KHR_swapchain Blit & Present
    // =====================================================================
    if (do_present) {
        if (color_layout != VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL) {
            T1VulkanDevice::cmd_transition_image(
                cmd, dev_->get_texture(rt_color_out_).img,
                color_layout, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
                VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT,
                VK_ACCESS_SHADER_WRITE_BIT, VK_ACCESS_TRANSFER_READ_BIT);
        }
        VkImage sw_img = dev_->swapchain().images[sw_img_idx];
        T1VulkanDevice::cmd_transition_image(
            cmd, sw_img,
            VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
            VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT,
            0, VK_ACCESS_TRANSFER_WRITE_BIT);

        VkImageBlit blit{};
        blit.srcSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1};
        blit.srcOffsets[1]  = {static_cast<int32_t>(out_w_), static_cast<int32_t>(out_h_), 1};
        blit.dstSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1};
        blit.dstOffsets[1]  = {static_cast<int32_t>(dev_->swapchain().extent.width),
                               static_cast<int32_t>(dev_->swapchain().extent.height), 1};
        vkCmdBlitImage(cmd,
                       dev_->get_texture(rt_color_out_).img, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
                       sw_img, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
                       1, &blit, VK_FILTER_LINEAR);

        T1VulkanDevice::cmd_transition_image(
            cmd, sw_img,
            VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, VK_IMAGE_LAYOUT_PRESENT_SRC_KHR,
            VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT,
            VK_ACCESS_TRANSFER_WRITE_BIT, 0);
    }

    vkCmdWriteTimestamp(cmd, VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT, slot.timestamp_pool, ts_end_idx);

    // Submit with per-frame fence (NEVER vkDeviceWaitIdle!)
    dev_->submit_frame_slot(slot, do_present, do_present);
    fb.last_ts_end                = ts_end_idx;
    fb.last_tier                  = active_tier_;
    fb.has_gpu_stats              = true;
    last_ring_s_                  = ring_s;
    probe_targets_in_shader_read_ = !do_readback;

    const double rec_cpu_ms = std::chrono::duration<double, std::milli>(Clock::now() - t_rec0).count();
    out_stats.cpu_submit_ms = pre_cpu_ms + rec_cpu_ms;

    if (do_present) {
        out_stats.presented = dev_->present_swapchain_image(slot, sw_img_idx);
    }

    out_stats.active_tier          = active_tier_;
    out_stats.total_instances      = active_n;
    out_stats.dirty_instance_count = delta_upload_n;
    out_stats.draw_count           = active_n;
    out_stats.triangle_count       = total_tris;
    out_stats.total_meshlets       = total_meshlets;
    out_stats.skinned_actor_count  = skinned_actors;
    out_stats.active_light_count   = light_count;
    out_stats.ui_cmd_count         = ui_count;
    out_stats.output_width         = out_w_;
    out_stats.output_height        = out_h_;
    out_stats.resource_error_count = resource_error_count_;
    out_stats.overflow_count       = local_shadow_overflow + ledger.dropped_light_cap +
                                     ledger.dropped_instance_cap + ledger.dropped_ui_cap;

    // Update temporal history tracking for next frame
    std::memcpy(prev_view_,          unjit_view, sizeof(float) * 16);
    std::memcpy(prev_proj_,          unjit_proj, sizeof(float) * 16);
    std::memcpy(prev_unjittered_vp_, unjit_vp,   sizeof(float) * 16);
    prev_jitter_ndc_[0]     = jx_ndc;
    prev_jitter_ndc_[1]     = jy_ndc;
    temporal_frame_idx_    += 1u;
    temporal_reset_pending_ = false;

    // Wait on this slot's fence only when readback/exact current-frame capture is requested
    if (do_readback) {
        dev_->wait_frame_slot(slot);
        reclaim_deferred_resources(false);
        std::vector<double> ts;
        if (dev_->read_slot_timestamps_ms(slot, ts_end_idx + 1u, ts)) {
            parse_gpu_ts(active_tier_, ts, out_stats);
        }

        AeGpuCullStats gcs{};
        std::memcpy(&gcs, dev_->get_buffer(fb.cull_stats).mapped, sizeof(gcs));
        out_stats.visible_main_instances   = gcs.visible_main;
        out_stats.visible_shadow_instances = gcs.visible_shadow;
        out_stats.total_skinned_actors     = gcs.total_skinned;
        out_stats.visible_skinned_actors   = gcs.visible_skinned;
        out_stats.draw_bucket_count        = gcs.main_buckets;
        if (out_stats.skinned_actor_count == 0u) {
            out_stats.skinned_actor_count = gcs.total_skinned;
        }

        T1DiagStatsGpu diag{};
        std::memcpy(&diag, dev_->get_buffer(fb.diag_stats).mapped, sizeof(diag));
        out_stats.nan_inf_count     = diag.nan_inf_count;
        out_stats.overflow_count   += diag.overflow_count;
        out_stats.readback_executed = true;

        if (use_t2) {
            T2CullStatsGpu cs{};
            std::memcpy(&cs, dev_->get_buffer(fb.t2_cull_stats).mapped, sizeof(cs));
            out_stats.visible_meshlets         = cs.visible_meshlets;
            out_stats.frustum_culled_meshlets  = cs.frustum_culled_meshlets;
            out_stats.cone_culled_meshlets     = cs.cone_culled_meshlets;
            out_stats.hiz_culled_meshlets      = cs.hiz_final_culled;
            out_stats.hiz_disoccluded_meshlets = cs.hiz_pass2_disoccluded;
            out_stats.visible_triangles        = cs.visible_triangles;
            out_stats.nan_inf_count           += cs.nan_inf_count;
            out_stats.overflow_count          += cs.overflow_count;
        }

        const size_t out_px_count = static_cast<size_t>(out_w_) * out_h_;
        const size_t ren_px_count = static_cast<size_t>(cfg_.width) * cfg_.height;
        const auto* c_ptr = static_cast<const uint8_t*>(dev_->get_buffer(rb_color_).mapped);
        const auto* o_ptr = static_cast<const uint32_t*>(dev_->get_buffer(rb_object_id_).mapped);
        const auto* d_ptr = static_cast<const float*>(dev_->get_buffer(rb_depth_).mapped);
        const auto* s_ptr = static_cast<const float*>(dev_->get_buffer(rb_shadow_mask_).mapped);

        if (compute_sha256_on_readback_) {
            out_stats.frame_sha256     = compute_sha256_hex(c_ptr, out_px_count * 4u);
            out_stats.object_id_sha256 = compute_sha256_hex(o_ptr, ren_px_count * 4u);
            out_stats.depth_sha256     = compute_sha256_hex(d_ptr, ren_px_count * 4u);
        }

        if (out_readback) {
            out_readback->width  = out_w_;
            out_readback->height = out_h_;
            out_readback->rgba8.assign(c_ptr, c_ptr + out_px_count * 4u);
            out_readback->object_id.assign(o_ptr, o_ptr + ren_px_count);
            out_readback->depth.assign(d_ptr, d_ptr + ren_px_count);
            out_readback->shadow_mask.assign(s_ptr, s_ptr + ren_px_count);
        }

        if (out_inspect && inspect_active) {
            const auto* n_ptr  = static_cast<const uint16_t*>(dev_->get_buffer(rb_inspect_normal_).mapped);
            const auto* pk_ptr = static_cast<const uint32_t*>(dev_->get_buffer(rb_inspect_packed_id_).mapped);
            const auto* tr_ptr = static_cast<const uint32_t*>(dev_->get_buffer(rb_inspect_trans_packed_id_).mapped);
            const auto* ui_ptr = static_cast<const uint32_t*>(dev_->get_buffer(rb_inspect_ui_id_).mapped);
            const auto* sc_ptr = static_cast<const uint16_t*>(dev_->get_buffer(rb_inspect_shadow_contact_).mapped);
            const auto* od_ptr = static_cast<const uint32_t*>(dev_->get_buffer(rb_inspect_overdraw_).mapped);

            out_inspect->active_tier   = active_tier_;
            out_inspect->width         = cfg_.width;
            out_inspect->height        = cfg_.height;
            out_inspect->output_width  = out_w_;
            out_inspect->output_height = out_h_;
            std::memcpy(out_inspect->inv_view_proj, ubo.inv_view_proj, sizeof(float) * 16);
            out_inspect->cam_pos[0] = cam.position[0];
            out_inspect->cam_pos[1] = cam.position[1];
            out_inspect->cam_pos[2] = cam.position[2];
            out_inspect->z_near     = std::max(cam.z_near, 0.01f);
            out_inspect->z_far      = std::max(cam.z_far, out_inspect->z_near + 1.0f);

            out_inspect->rgb_rgba8.assign(c_ptr, c_ptr + out_px_count * 4u);
            out_inspect->depth_revz.assign(d_ptr, d_ptr + ren_px_count);
            out_inspect->normal_rough_rgba16f.assign(n_ptr, n_ptr + ren_px_count * 4u);
            out_inspect->scene_packed_id.assign(pk_ptr, pk_ptr + ren_px_count);
            out_inspect->trans_packed_id.assign(tr_ptr, tr_ptr + ren_px_count);
            out_inspect->ui_packed_id.assign(ui_ptr, ui_ptr + out_px_count);
            out_inspect->shadow_contact_rgba16f.assign(sc_ptr, sc_ptr + ren_px_count * 4u);
            out_inspect->overdraw_count.assign(od_ptr, od_ptr + ren_px_count);
            if (use_t2 && buf_inspect_cull_flags_ && active_n > 0u) {
                const auto* cf_ptr = static_cast<const uint32_t*>(dev_->get_buffer(buf_inspect_cull_flags_).mapped);
                out_inspect->t2_cull_flags.assign(cf_ptr, cf_ptr + active_n);
            } else {
                out_inspect->t2_cull_flags.clear();
            }
            out_inspect->draw_table_3d = rec.has_scene_delta_batch() ? soa_draw_table_3d_ : scratch_draw_table_3d_;
            out_inspect->draw_table_ui = scratch_draw_table_ui_;
            out_inspect->finalize_from_gpu_buffers();
            out_inspect->nan_inf_count += out_stats.nan_inf_count;
        }
    }

    out_stats.wall_ms = std::chrono::duration<double, std::milli>(Clock::now() - t_wall0).count();
    return true;
}

bool T1Renderer::validate_instance_3d_submission(
    const AeFrameInstance3DV3& si,
    const T1FrameRecorder& rec,
    uint32_t sub_idx,
    size_t accepted_count,
    size_t curr_bone_n,
    bool check_meshlet_cap,
    bool use_t3,
    uint32_t total_meshlets,
    SubmissionLedger& ledger,
    uint32_t& out_resolved_mat,
    const char** out_drop_reason,
    bool* out_non_finite) const {
    if (out_drop_reason) *out_drop_reason = nullptr;
    if (out_non_finite)  *out_non_finite  = false;
    out_resolved_mat = T1_INVALID_INDEX;

    bool finite_xform = true;
    for (int k = 0; k < 16; ++k) {
        if (!std::isfinite(si.transform[k]) || !std::isfinite(si.prev_transform[k])) {
            finite_xform = false;
            break;
        }
    }
    if (!finite_xform) {
        ++ledger.dropped_non_finite_transform;
        ledger.record_first_error(SubmissionDropReason::NonFiniteTransform, sub_idx, si.instance_id, si.mesh_id, 0u);
        if (out_drop_reason) *out_drop_reason = "NON_FINITE_OR_ZERO_TRANSFORM";
        if (out_non_finite)  *out_non_finite  = true;
        return false;
    }

    if (si.mesh_id >= meshes_.size() || !meshes_[si.mesh_id].alive || meshes_[si.mesh_id].index_count == 0u) {
        ++ledger.dropped_invalid_mesh;
        ledger.record_first_error(SubmissionDropReason::InvalidMesh, sub_idx, si.instance_id, si.mesh_id,
                                  static_cast<uint32_t>(meshes_.size()));
        if (out_drop_reason) *out_drop_reason = "INVALID_MESH_ID";
        return false;
    }
    const auto& mesh = meshes_[si.mesh_id];

    const uint32_t resolved_mat = (si.material_id != T1_INVALID_INDEX) ? si.material_id : mesh.default_mat_id;
    if ((si.material_id != T1_INVALID_INDEX && si.material_id >= materials_.size()) ||
        resolved_mat >= materials_.size()) {
        ++ledger.dropped_invalid_material;
        ledger.record_first_error(SubmissionDropReason::InvalidMaterial, sub_idx, si.instance_id, resolved_mat,
                                  static_cast<uint32_t>(materials_.size()));
        if (out_drop_reason) *out_drop_reason = "INVALID_MATERIAL_ID";
        return false;
    }

    const auto& mat_ref = materials_[resolved_mat];
    uint32_t bad_mat_tex = T1_INVALID_INDEX;
    for (int ti = 0; ti < 4; ++ti) {
        const uint32_t tid = mat_ref.tex_indices[ti];
        if (tid != T1_INVALID_INDEX &&
            (tid >= mat_textures_.size() || tid >= max_bindless_textures_ ||
             tid >= mat_texture_alive_.size() || !mat_texture_alive_[tid])) {
            bad_mat_tex = tid;
            break;
        }
    }
    if (bad_mat_tex != T1_INVALID_INDEX) {
        ++ledger.dropped_material_tex_oob;
        ledger.record_first_error(SubmissionDropReason::MaterialTexOob, sub_idx, si.instance_id, bad_mat_tex,
                                  static_cast<uint32_t>(std::min<size_t>(mat_textures_.size(), max_bindless_textures_)));
        if (out_drop_reason) *out_drop_reason = "INVALID_MATERIAL_ID";
        return false;
    }

    if (mesh.is_skinned) {
        if (mesh.skin_slot >= skin_meshes_.size() || !skin_meshes_[mesh.skin_slot].alive) {
            ++ledger.dropped_skin_oob;
            ledger.record_first_error(SubmissionDropReason::SkinOob, sub_idx, si.instance_id, mesh.skin_slot,
                                      static_cast<uint32_t>(skin_meshes_.size()));
            if (out_drop_reason) *out_drop_reason = "SKIN_POSE_MISSING_OR_OOB";
            return false;
        }
        if (si.skin_pose_offset != T1_INVALID_INDEX) {
            const auto& sk = skin_meshes_[mesh.skin_slot];
            uint32_t pal_bones = 0u;
            const bool pal_short = rec.lookup_skin_palette_bone_count(si.skin_pose_offset, pal_bones) &&
                                   (pal_bones < sk.bone_count);
            if (static_cast<uint64_t>(si.skin_pose_offset) + static_cast<uint64_t>(sk.bone_count) > curr_bone_n ||
                pal_short) {
                ++ledger.dropped_skin_oob;
                ledger.record_first_error(SubmissionDropReason::SkinOob, sub_idx, si.instance_id,
                                          pal_short ? pal_bones : si.skin_pose_offset,
                                          pal_short ? sk.bone_count : static_cast<uint32_t>(curr_bone_n));
                if (out_drop_reason) *out_drop_reason = "SKIN_POSE_MISSING_OR_OOB";
                return false;
            }
        }
    }

    if (accepted_count >= cfg_.max_instances) {
        ++ledger.dropped_instance_cap;
        ledger.record_first_error(SubmissionDropReason::InstanceCap, sub_idx, si.instance_id, sub_idx, cfg_.max_instances);
        if (out_drop_reason) *out_drop_reason = "INSTANCE_CAP_TRUNCATED";
        return false;
    }

    const bool is_trans = t1_mat_is_translucent(mat_ref);
    if (check_meshlet_cap && !(use_t3 && is_trans) && mesh.meshlet_count > 0u &&
        (static_cast<uint64_t>(total_meshlets) + static_cast<uint64_t>(mesh.meshlet_count)) > cfg_.max_global_meshlets) {
        ++ledger.dropped_meshlet_cap;
        ledger.record_first_error(SubmissionDropReason::MeshletCap, sub_idx, si.instance_id,
                                  total_meshlets + mesh.meshlet_count, cfg_.max_global_meshlets);
        if (out_drop_reason) *out_drop_reason = "T2_MESHLET_BUDGET_EXCEEDED";
        return false;
    }

    out_resolved_mat = resolved_mat;
    return true;
}

void T1Renderer::pack_and_validate_lights(
    const T1FrameRecorder& rec,
    SubmissionLedger& ledger,
    uint32_t& out_light_count,
    const T1LightGpu*& out_lights_ptr,
    float sun_dir[3],
    float sun_col[3],
    float& sun_int,
    float& sun_volumetric) {
    sun_volumetric = 1.0f;
    if (rec.ext_lights_gpu() != nullptr) {
        const uint32_t raw_lc = rec.ext_lights_gpu_count();
        const uint32_t extra  = (raw_lc > T1_MAX_LIGHTS) ? (raw_lc - T1_MAX_LIGHTS) : 0u;
        const uint32_t submitted = raw_lc + rec.dropped_light_count();
        const uint32_t dropped   = rec.dropped_light_count() + extra;
        ledger.submitted_lights  += submitted;
        ledger.dropped_light_cap += dropped;
        if (dropped > 0u) {
            ledger.record_first_error(SubmissionDropReason::LightCap, T1_MAX_LIGHTS, 0u,
                                      submitted, T1_MAX_LIGHTS);
        }
        out_light_count = std::min(raw_lc, T1_MAX_LIGHTS);
        out_lights_ptr  = rec.ext_lights_gpu();
        for (uint32_t i = 0u; i < out_light_count; ++i) {
            if (out_lights_ptr[i].light_type == 0u) {
                Vec3 d = norm3({-out_lights_ptr[i].dir_range[0], -out_lights_ptr[i].dir_range[1], -out_lights_ptr[i].dir_range[2]});
                sun_dir[0] = d.x; sun_dir[1] = d.y; sun_dir[2] = d.z;
                sun_col[0] = out_lights_ptr[i].color_intensity[0];
                sun_col[1] = out_lights_ptr[i].color_intensity[1];
                sun_col[2] = out_lights_ptr[i].color_intensity[2];
                sun_int    = out_lights_ptr[i].color_intensity[3];
                sun_volumetric = std::max(out_lights_ptr[i].area_dims[2], 0.0f);
                break;
            }
        }
    } else {
        const auto& src_lights = rec.lights();
        const uint32_t extra = (src_lights.size() > T1_MAX_LIGHTS)
            ? static_cast<uint32_t>(src_lights.size() - T1_MAX_LIGHTS) : 0u;
        const uint32_t submitted = static_cast<uint32_t>(src_lights.size()) + rec.dropped_light_count();
        const uint32_t dropped   = rec.dropped_light_count() + extra;
        ledger.submitted_lights  += submitted;
        ledger.dropped_light_cap += dropped;
        if (dropped > 0u) {
            ledger.record_first_error(SubmissionDropReason::LightCap, T1_MAX_LIGHTS, 0u,
                                      submitted, T1_MAX_LIGHTS);
        }
        out_light_count = std::min<uint32_t>(static_cast<uint32_t>(src_lights.size()), T1_MAX_LIGHTS);
        scratch_lights_.resize(std::max(1u, out_light_count));
        bool found_dir = false;
        for (uint32_t i = 0u; i < out_light_count; ++i) {
            const auto& sl = src_lights[i];
            T1LightGpu gl{};
            gl.pos_radius[0]      = sl.position[0];  gl.pos_radius[1] = sl.position[1];  gl.pos_radius[2] = sl.position[2];  gl.pos_radius[3] = sl.radius;
            gl.dir_range[0]       = sl.direction[0]; gl.dir_range[1]  = sl.direction[1]; gl.dir_range[2]  = sl.direction[2]; gl.dir_range[3]  = sl.range;
            gl.color_intensity[0] = sl.color[0];     gl.color_intensity[1] = sl.color[1]; gl.color_intensity[2] = sl.color[2]; gl.color_intensity[3] = sl.intensity;
            gl.light_type         = sl.light_type;
            gl.cos_inner          = sl.cos_inner;
            gl.cos_outer          = sl.cos_outer;
            const bool cast_sh    = (i < rec.light_cast_shadows().size()) ? (rec.light_cast_shadows()[i] != 0u) : true;
            uint32_t lflags       = cast_sh ? 0u : T1_LIGHT_FLAG_NO_SHADOW;
            if (i < rec.light_exts().size()) {
                const T1LightExtDesc& ext = rec.light_exts()[i];
                const uint32_t shape_bits = (static_cast<uint32_t>(ext.shape) & 0x3u) << T1_LIGHT_FLAG_AREA_SHAPE_SHIFT;
                lflags |= shape_bits;
                Vec3 tax{ext.tangent_axis[0], ext.tangent_axis[1], ext.tangent_axis[2]};
                if (len3(tax) > 1e-5f) tax = norm3(tax);
                else tax = {1.0f, 0.0f, 0.0f};
                if (ext.radius_m >= 0.0f) {
                    gl.pos_radius[3] = ext.radius_m;
                }
                gl.area_tangent_len[0] = tax.x;
                gl.area_tangent_len[1] = tax.y;
                gl.area_tangent_len[2] = tax.z;
                gl.area_tangent_len[3] = std::max(ext.width_m, 0.0f);
                gl.area_dims[0]        = std::max(ext.height_m, 0.0f);
                gl.area_dims[1]        = std::max(ext.shadow_near_m, 0.0f);
            } else {
                gl.area_tangent_len[0] = 1.0f;
            }
            gl.area_dims[2]       = std::max(sl.volumetric, 0.0f);
            gl.flags              = lflags;
            scratch_lights_[i]    = gl;
            if (sl.light_type == 0u && !found_dir) {
                Vec3 d = norm3({-sl.direction[0], -sl.direction[1], -sl.direction[2]});
                sun_dir[0] = d.x; sun_dir[1] = d.y; sun_dir[2] = d.z;
                sun_col[0] = sl.color[0]; sun_col[1] = sl.color[1]; sun_col[2] = sl.color[2];
                sun_int    = sl.intensity;
                sun_volumetric = std::max(sl.volumetric, 0.0f);
                found_dir  = true;
            }
        }
        out_lights_ptr = scratch_lights_.data();
    }
}

bool T1Renderer::render_batched_views(
    const T1FrameRecorder& base_rec,
    const std::vector<T1BatchedViewSpec>& views,
    bool request_readback,
    T1FrameStats& out_stats,
    T1ReadbackData* out_readback) {

    using Clock = std::chrono::steady_clock;
    const auto t_wall0 = Clock::now();
    out_stats    = {};
    last_ledger_ = {};
    if (!initialized_ || views.empty()) return false;

    const bool do_readback = request_readback || (out_readback != nullptr);
    const uint32_t mesh_cnt = static_cast<uint32_t>(meshes_.size());
    const uint32_t skin_cnt = static_cast<uint32_t>(skin_meshes_.size());

    // Pack scene helper (validates instances against unified mesh/material/skin tables)
    struct PackedScene {
        std::vector<AeMat3x4>          xforms;
        std::vector<AeMat3x4>          prev_xforms;
        std::vector<AeGpuInstanceMeta> metas;
        const T1DualQuat*              bones_ptr  = nullptr;
        uint32_t                       bone_count = 0u;
        uint32_t                       tris       = 0u;
        uint32_t                       skinned_n  = 0u;
    };

    SubmissionLedger ledger{};
    auto pack_scene = [&](const T1FrameRecorder& rec, PackedScene& out) -> bool {
        out = {};
        const auto& src_insts = rec.instances();
        const auto& src_bones = rec.curr_bones();
        out.bones_ptr  = src_bones.empty() ? nullptr : src_bones.data();
        out.bone_count = static_cast<uint32_t>(std::min<size_t>(src_bones.size(), cfg_.max_bones_total));
        out.xforms.reserve(std::min<size_t>(src_insts.size(), cfg_.max_instances));
        out.prev_xforms.reserve(std::min<size_t>(src_insts.size(), cfg_.max_instances));
        out.metas.reserve(std::min<size_t>(src_insts.size(), cfg_.max_instances));

        for (size_t i = 0; i < src_insts.size(); ++i) {
            const auto& si = src_insts[i];
            ++ledger.submitted_3d;
            uint32_t resolved_mat = T1_INVALID_INDEX;
            if (!validate_instance_3d_submission(si, rec, static_cast<uint32_t>(i), out.xforms.size(),
                                                 out.bone_count, false, false, 0u, ledger, resolved_mat)) {
                continue;
            }
            const auto& mesh = meshes_[si.mesh_id];
            if (mesh.is_skinned && si.skin_pose_offset != T1_INVALID_INDEX) {
                ++out.skinned_n;
            }

            const uint32_t draw_idx = static_cast<uint32_t>(out.xforms.size());
            const uint32_t obj_id   = (si.instance_id != 0u) ? si.instance_id : (draw_idx + 1u);
            uint32_t flags = si.flags;
            if (mesh.is_skinned && !rec.character_shadows_enabled()) {
                flags &= ~T1_INST_FLAG_CAST_SHADOW;
            }

            AeGpuInstanceMeta meta{};
            meta.mesh_id           = si.mesh_id;
            meta.material_override = si.material_id;
            meta.object_id         = obj_id;
            meta.flags             = flags;
            meta.skin_pose_offset  = si.skin_pose_offset;
            meta.draw_index        = draw_idx;
            meta.set_tint(1.0f, 1.0f, 1.0f, 1.0f);

            out.xforms.push_back(ae_mat3x4_from_col_major(si.transform));
            out.prev_xforms.push_back(ae_mat3x4_from_col_major(si.prev_transform));
            out.metas.push_back(meta);
            out.tris += mesh.index_count / 3u;
            ++ledger.accepted_3d;
        }
        return true;
    };

    // Pack each DISTINCT T1FrameRecorder* exactly ONCE so shared base_rec / scene_override pointers
    // (e.g., vision-sheet motion-strip passing sampleRecs[0] as both base_rec and views[0].scene_override)
    // are NEVER double-counted in SubmissionLedger!
    std::unordered_map<const T1FrameRecorder*, size_t> unique_rec_idx;
    std::vector<PackedScene> unique_scenes;
    unique_scenes.reserve(views.size() + 1u);
    unique_rec_idx.emplace(&base_rec, 0u);
    unique_scenes.emplace_back();
    pack_scene(base_rec, unique_scenes[0]);

    std::vector<size_t> view_scene_idx(views.size(), 0u);
    for (size_t vi = 0; vi < views.size(); ++vi) {
        const T1FrameRecorder* rptr = (views[vi].scene_override != nullptr) ? views[vi].scene_override : &base_rec;
        auto [it, inserted] = unique_rec_idx.emplace(rptr, unique_scenes.size());
        if (inserted) {
            unique_scenes.emplace_back();
            pack_scene(*rptr, unique_scenes.back());
            if (rptr->dropped_light_count() > 0u) {
                const uint32_t ov_sub = static_cast<uint32_t>(rptr->lights().size()) + rptr->dropped_light_count();
                ledger.submitted_lights  += rptr->dropped_light_count();
                ledger.dropped_light_cap += rptr->dropped_light_count();
                ledger.record_first_error(SubmissionDropReason::LightCap, T1_MAX_LIGHTS, 0u, ov_sub, T1_MAX_LIGHTS);
            }
        }
        view_scene_idx[vi] = it->second;
    }

    // Validate 2D UI commands from base_rec (same strict contract as single-frame render)
    {
        const T1UiDrawCmdGpu* raw_ui_ptr = base_rec.ext_ui_cmds() ? base_rec.ext_ui_cmds() : base_rec.ui_cmds().data();
        const uint32_t raw_ui_cnt = base_rec.ext_ui_cmds() ? base_rec.ext_ui_cmds_count()
                                                           : static_cast<uint32_t>(base_rec.ui_cmds().size());
        ledger.submitted_2d += raw_ui_cnt;
        uint32_t ui_acc = 0u;
        for (uint32_t u = 0u; u < raw_ui_cnt; ++u) {
            const auto& uc = raw_ui_ptr[u];
            uint32_t packed_eid = 0u;
            std::memcpy(&packed_eid, &uc.extra[2], sizeof(uint32_t));
            if ((uc.kind == T1_UI_CMD_IMAGE || uc.kind == T1_UI_CMD_TEXT_GLYPH) &&
                uc.texture_id >= T1_MAX_UI_TEXTURES) {
                ++ledger.dropped_ui_tex_oob;
                ledger.record_first_error(SubmissionDropReason::UiTexOob, u, packed_eid,
                                          uc.texture_id, T1_MAX_UI_TEXTURES);
                continue;
            }
            if (ui_acc >= cfg_.max_ui_cmds) {
                ++ledger.dropped_ui_cap;
                ledger.record_first_error(SubmissionDropReason::UiCap, u, packed_eid, u, cfg_.max_ui_cmds);
                continue;
            }
            ++ui_acc;
        }
        ledger.accepted_2d += ui_acc;
    }

    // Lights from base_rec (shared strict validation with render_frame)
    float sun_dir[3] = {0.42f, 0.80f, 0.42f};
    float sun_col[3] = {1.0f, 0.96f, 0.90f};
    float sun_int    = 0.0f;
    float sun_vol    = 1.0f;
    uint32_t light_count = 0u;
    const T1LightGpu* lights_src_ptr = nullptr;
    pack_and_validate_lights(base_rec, ledger, light_count, lights_src_ptr, sun_dir, sun_col, sun_int, sun_vol);

    last_ledger_     = ledger;
    out_stats.ledger = ledger;
    if (ledger.dropped_skin_oob > 0u) {
        last_error_ = "RIG_POSE_APPLY_FAILED: skin palette bone count insufficient for skinned mesh";
    }
    if (cfg_.strict_submission && ledger.has_drops()) {
        out_stats.wall_ms = std::chrono::duration<double, std::milli>(Clock::now() - t_wall0).count();
        return false;
    }

    const uint64_t fidx   = frame_counter_++;
    const uint32_t ring_s = static_cast<uint32_t>(fidx % dev_->frames_in_flight());
    T1FrameSyncSlot& slot = dev_->acquire_frame_slot(fidx);
    flush_pending_descriptor_updates(ring_s);
    reclaim_deferred_resources(false);
    if (retired_pipelines_ && fidx >= dev_->frames_in_flight()) {
        retired_pipelines_->collect(dev_->device(), fidx);
    }
    auto& fb              = frame_bufs_[ring_s];
    VkCommandBuffer cmd   = slot.cmd;

    if (light_count > 0u) {
        (void)dev_->upload_buffer_async(fb.lights, lights_src_ptr,
                                        static_cast<uint64_t>(light_count) * sizeof(T1LightGpu), 0u);
    }
    dev_->record_pending_uploads_to_slot(slot);

    T1DiagStatsGpu zero_diag{};
    std::memcpy(dev_->get_buffer(fb.diag_stats).mapped, &zero_diag, sizeof(zero_diag));

    // Clear color & shadow mask images ONCE before the tile loop
    {
        VkClearColorValue zero_col{{0.0f, 0.0f, 0.0f, 1.0f}};
        VkClearColorValue one_sh{{1.0f, 0.0f, 0.0f, 0.0f}};
        VkImageSubresourceRange rng{VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1};
        T1VulkanDevice::cmd_transition_image(cmd, dev_->get_texture(rt_color_out_).img,
            VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
            VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT,
            0, VK_ACCESS_TRANSFER_WRITE_BIT);
        T1VulkanDevice::cmd_transition_image(cmd, dev_->get_texture(rt_shadow_mask_).img,
            VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
            VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT,
            0, VK_ACCESS_TRANSFER_WRITE_BIT);
        vkCmdClearColorImage(cmd, dev_->get_texture(rt_color_out_).img,
                             VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, &zero_col, 1, &rng);
        vkCmdClearColorImage(cmd, dev_->get_texture(rt_shadow_mask_).img,
                             VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, &one_sh, 1, &rng);
        T1VulkanDevice::cmd_transition_image(cmd, dev_->get_texture(rt_color_out_).img,
            VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, VK_IMAGE_LAYOUT_GENERAL,
            VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
            VK_ACCESS_TRANSFER_WRITE_BIT, VK_ACCESS_SHADER_WRITE_BIT);
        T1VulkanDevice::cmd_transition_image(cmd, dev_->get_texture(rt_shadow_mask_).img,
            VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, VK_IMAGE_LAYOUT_GENERAL,
            VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
            VK_ACCESS_TRANSFER_WRITE_BIT, VK_ACCESS_SHADER_WRITE_BIT);
    }

    VkBuffer vbo_handle = dev_->get_buffer(unified_vbo_).buf;
    VkBuffer ibo_handle = dev_->get_buffer(unified_ibo_).buf;
    VkDeviceSize zero_off = 0;

    auto cmd_draw_buckets = [&](VkBuffer ind_buf, VkDeviceSize count_off, uint32_t act_n) {
        if (mesh_cnt == 0u || act_n == 0u) return;
        if (dev_->draw_indirect_count_enabled()) {
            dev_->pfn_cmd_draw_indexed_indirect_count()(
                cmd, ind_buf, 0, dev_->get_buffer(fb.cull_control).buf, count_off,
                mesh_cnt, sizeof(VkDrawIndexedIndirectCommand));
        } else {
            vkCmdDrawIndexedIndirect(cmd, ind_buf, 0, mesh_cnt, sizeof(VkDrawIndexedIndirectCommand));
        }
    };

    const auto& atm = base_rec.atmosphere();
    const T1FrameRecorder* loaded_scene_ptr = nullptr;
    uint32_t loaded_active_n   = 0u;
    uint32_t loaded_bone_count = 0u;
    uint32_t batch_morph_cursor = 0u;
    uint32_t total_tris_drawn  = 0u;

    for (size_t vi = 0; vi < views.size(); ++vi) {
        const auto& vspec = views[vi];
        const uint32_t vx = std::min(vspec.vp_x, cfg_.width);
        const uint32_t vy = std::min(vspec.vp_y, cfg_.height);
        const uint32_t vw = std::min(vspec.vp_w, cfg_.width - vx);
        const uint32_t vh = std::min(vspec.vp_h, cfg_.height - vy);
        if (vw == 0u || vh == 0u) continue;

        const T1FrameRecorder* cur_rec_ptr = vspec.scene_override ? vspec.scene_override : &base_rec;
        const PackedScene&     cur_scene   = unique_scenes[view_scene_idx[vi]];
        const bool need_scene_upload = (loaded_scene_ptr != cur_rec_ptr);

        if (vi > 0u) {
            T1VulkanDevice::cmd_memory_barrier(cmd,
                VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT |
                VK_PIPELINE_STAGE_LATE_FRAGMENT_TESTS_BIT | VK_PIPELINE_STAGE_VERTEX_SHADER_BIT,
                VK_PIPELINE_STAGE_TRANSFER_BIT | VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT |
                VK_PIPELINE_STAGE_VERTEX_SHADER_BIT | VK_PIPELINE_STAGE_EARLY_FRAGMENT_TESTS_BIT |
                VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT,
                VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT |
                VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT | VK_ACCESS_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT,
                VK_ACCESS_TRANSFER_WRITE_BIT | VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT |
                VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT | VK_ACCESS_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT);
        }

        if (need_scene_upload) {
            loaded_scene_ptr  = cur_rec_ptr;
            loaded_active_n   = static_cast<uint32_t>(cur_scene.xforms.size());
            loaded_bone_count = cur_scene.bone_count;
            active_soa_count_ = loaded_active_n;

            if (loaded_active_n > 0u) {
                cmd_update_buffer_chunked(cmd, dev_->get_buffer(fb.delta_xforms).buf, 0,
                                          cur_scene.xforms.data(),
                                          static_cast<VkDeviceSize>(loaded_active_n) * sizeof(AeMat3x4));
                cmd_update_buffer_chunked(cmd, dev_->get_buffer(fb.delta_prev_xforms).buf, 0,
                                          cur_scene.prev_xforms.data(),
                                          static_cast<VkDeviceSize>(loaded_active_n) * sizeof(AeMat3x4));
                cmd_update_buffer_chunked(cmd, dev_->get_buffer(fb.delta_metas).buf, 0,
                                          cur_scene.metas.data(),
                                          static_cast<VkDeviceSize>(loaded_active_n) * sizeof(AeGpuInstanceMeta));
            }
            if (loaded_bone_count > 0u && cur_scene.bones_ptr != nullptr) {
                cmd_update_buffer_chunked(cmd, dev_->get_buffer(fb.curr_bones).buf, 0,
                                          cur_scene.bones_ptr,
                                          static_cast<VkDeviceSize>(loaded_bone_count) * sizeof(T1DualQuat));
            }
            upload_batched_view_morph_weights(cmd, ring_s, *cur_rec_ptr, batch_morph_cursor);
            T1VulkanDevice::cmd_memory_barrier(cmd,
                VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                VK_ACCESS_TRANSFER_WRITE_BIT, VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT);

            if (loaded_active_n > 0u) {
                vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pipe_delta_);
                vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pl_delta_, 0, 1, &ds_delta_[ring_s], 0, nullptr);
                SceneDeltaPushConst dpc{2u, loaded_active_n, 1u, 1u, 1u, loaded_active_n};
                vkCmdPushConstants(cmd, pl_delta_, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(dpc), &dpc);
                vkCmdDispatch(cmd, (loaded_active_n + 255u) >> 8u, 1u, 1u);
            }
        }

        // Build per-view UBO & Cull UBO
        AeFrameCameraV3 cam = vspec.camera;
        cam.width  = vw;
        cam.height = vh;
        if (!(cam.aspect > 1e-4f && std::isfinite(cam.aspect))) {
            cam.aspect = static_cast<float>(vw) / static_cast<float>(vh);
        }

        T1FrameUbo ubo{};
        compute_camera_matrices_ext(cam, vspec.projection, ubo.view, ubo.proj, ubo.view_proj, ubo.inv_view_proj, 0.0f, 0.0f);
        compute_csm_matrices(cam, vspec.projection, sun_dir, atm.csm_splits, ubo.csm_vp);
        ubo.csm_splits[0]        = atm.csm_splits[0];
        ubo.csm_splits[1]        = atm.csm_splits[1];
        ubo.csm_splits[2]        = atm.csm_splits[2];
        ubo.csm_splits[3]        = atm.csm_bias;
        ubo.cam_pos[0]           = cam.position[0]; ubo.cam_pos[1] = cam.position[1]; ubo.cam_pos[2] = cam.position[2]; ubo.cam_pos[3] = cur_rec_ptr->time_sec();
        ubo.sun_dir[0]           = sun_dir[0];      ubo.sun_dir[1] = sun_dir[1];      ubo.sun_dir[2] = sun_dir[2];      ubo.sun_dir[3] = sun_int;
        ubo.sun_color[0]         = sun_col[0];      ubo.sun_color[1] = sun_col[1];    ubo.sun_color[2] = sun_col[2];    ubo.sun_color[3] = atm.ambient_intensity;
        ubo.sky_horizon[0]       = atm.sky_horizon[0]; ubo.sky_horizon[1] = atm.sky_horizon[1]; ubo.sky_horizon[2] = atm.sky_horizon[2]; ubo.sky_horizon[3] = atm.cloud_strength;
        ubo.sky_zenith[0]        = atm.sky_zenith[0];  ubo.sky_zenith[1]  = atm.sky_zenith[1];  ubo.sky_zenith[2]  = atm.sky_zenith[2];  ubo.sky_zenith[3]  = atm.sun_disc_strength;
        ubo.fog_color_density[0] = atm.fog_color[0];   ubo.fog_color_density[1] = atm.fog_color[1]; ubo.fog_color_density[2] = atm.fog_color[2]; ubo.fog_color_density[3] = atm.fog_density;
        ubo.ambient_ground[0]    = atm.ambient_ground[0]; ubo.ambient_ground[1] = atm.ambient_ground[1]; ubo.ambient_ground[2] = atm.ambient_ground[2];
        ubo.ambient_ground[3]    = static_cast<float>(vspec.shade_mode);
        ubo.ambient_sky[0]       = atm.ambient_sky[0];    ubo.ambient_sky[1]    = atm.ambient_sky[1];    ubo.ambient_sky[2]    = atm.ambient_sky[2];    ubo.ambient_sky[3]    = atm.sun_angular_rad;
        ubo.post_params[0]       = (cam.exposure > 1e-4f) ? cam.exposure : atm.exposure;
        ubo.post_params[1]       = atm.sscs_length_m;
        ubo.post_params[2]       = atm.sscs_thickness;
        ubo.post_params[3]       = atm.sscs_strength;
        ubo.dims_counts[0]       = vw;
        ubo.dims_counts[1]       = vh;
        ubo.dims_counts[2]       = light_count;
        ubo.dims_counts[3]       = loaded_active_n;
        ubo.flags_pad[0]         = vspec.csm_enabled ? 1u : 0u;
        ubo.flags_pad[1]         = vspec.sscs_enabled ? 1u : 0u;
        ubo.flags_pad[2]         = cfg_.csm_resolution;
        ubo.flags_pad[3]         = 0u;

        AeGpuCullUbo cubo{};
        extract_frustum_planes_revz(ubo.view_proj, cubo.frustum);
        for (uint32_t c = 0u; c < T1_MAX_CSM_CASCADES; ++c) {
            extract_frustum_planes_revz(ubo.csm_vp[c], cubo.csm_frustum[c]);
        }
        cubo.instance_count       = loaded_active_n;
        cubo.mesh_count           = mesh_cnt;
        cubo.skin_mesh_count      = skin_cnt;
        cubo.max_global_meshlets  = cfg_.max_global_meshlets;
        cubo.enable_csm           = (vspec.csm_enabled && sun_int > 1e-6f) ? 1u : 0u;
        cubo.enable_char_shadows  = cur_rec_ptr->character_shadows_enabled() ? 1u : 0u;
        cubo.total_bones_capacity = loaded_bone_count;

        T1LocalShadowTableGpu ls_tbl{};
        build_local_shadow_table(cam, cubo.frustum, lights_src_ptr, light_count,
                                 cur_rec_ptr->local_shadows_enabled(), ls_tbl);
        const uint32_t active_local_views = ls_tbl.header[0];

        vkCmdUpdateBuffer(cmd, dev_->get_buffer(fb.ubo).buf, 0, sizeof(ubo), &ubo);
        vkCmdUpdateBuffer(cmd, dev_->get_buffer(fb.cull_ubo).buf, 0, sizeof(cubo), &cubo);
        cmd_update_buffer_chunked(cmd, dev_->get_buffer(fb.local_shadow_table).buf, 0, &ls_tbl, sizeof(ls_tbl));

        if (active_local_views > 0u) {
            const uint32_t ls_init_ctrl[8] = {0u, 0u, max_local_shadow_pairs_, 0u, 0u, 1u, 1u, 0u};
            vkCmdUpdateBuffer(cmd, dev_->get_buffer(fb.local_control).buf, 0, sizeof(ls_init_ctrl), ls_init_ctrl);
            if (mesh_cnt > 0u) {
                vkCmdFillBuffer(cmd, dev_->get_buffer(fb.local_mesh_buckets).buf, 0,
                                static_cast<VkDeviceSize>(mesh_cnt) * 8u, 0u);
                if (!dev_->draw_indirect_count_enabled()) {
                    vkCmdFillBuffer(cmd, dev_->get_buffer(fb.local_indirect).buf, 0,
                                    static_cast<VkDeviceSize>(mesh_cnt) * sizeof(VkDrawIndexedIndirectCommand), 0u);
                }
            }
        }

        vkCmdFillBuffer(cmd, dev_->get_buffer(fb.cull_control).buf, 0, 64u, 0u);
        vkCmdFillBuffer(cmd, dev_->get_buffer(fb.cull_stats).buf,   0, sizeof(AeGpuCullStats), 0u);
        if (mesh_cnt > 0u) {
            vkCmdFillBuffer(cmd, dev_->get_buffer(fb.mesh_buckets).buf, 0,
                            static_cast<VkDeviceSize>(mesh_cnt) * 16u, 0u);
            if (!dev_->draw_indirect_count_enabled()) {
                vkCmdFillBuffer(cmd, dev_->get_buffer(fb.indirect_main).buf, 0,
                                static_cast<VkDeviceSize>(mesh_cnt) * sizeof(VkDrawIndexedIndirectCommand), 0u);
                vkCmdFillBuffer(cmd, dev_->get_buffer(fb.indirect_shadow).buf, 0,
                                static_cast<VkDeviceSize>(mesh_cnt) * sizeof(VkDrawIndexedIndirectCommand), 0u);
            }
        }
        if (skin_cnt > 0u) {
            vkCmdFillBuffer(cmd, dev_->get_buffer(fb.skin_slot_pose).buf, 0,
                            static_cast<VkDeviceSize>(skin_cnt) * sizeof(uint32_t), T1_INVALID_INDEX);
        }

        T1VulkanDevice::cmd_memory_barrier(cmd,
            VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_TRANSFER_BIT,
            VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_VERTEX_SHADER_BIT | VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT,
            VK_ACCESS_SHADER_WRITE_BIT | VK_ACCESS_TRANSFER_WRITE_BIT,
            VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT | VK_ACCESS_UNIFORM_READ_BIT);

        // Pass 0A: Frustum/CSM Cull + Prefix + Scatter + Canonical Sort
        if (loaded_active_n > 0u && mesh_cnt > 0u) {
            const uint32_t inst_wg = (loaded_active_n + 255u) >> 8u;
            vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pl_cull_, 0, 1, &ds_cull_[ring_s], 0, nullptr);

            vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pipe_cull_);
            vkCmdDispatch(cmd, inst_wg, 1u, 1u);
            if (active_local_views > 0u) {
                vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pl_local_shadow_cull_, 0, 1, &ds_local_shadow_cull_[ring_s], 0, nullptr);
                vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pipe_local_shadow_cull_);
                vkCmdDispatch(cmd, inst_wg, 1u, 1u);
                vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pl_cull_, 0, 1, &ds_cull_[ring_s], 0, nullptr);
            }
            T1VulkanDevice::cmd_memory_barrier(cmd,
                VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                VK_ACCESS_SHADER_WRITE_BIT, VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT);

            vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pipe_cull_prefix_);
            vkCmdDispatch(cmd, 1u, 1u, 1u);
            if (active_local_views > 0u) {
                vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pl_local_shadow_cull_, 0, 1, &ds_local_shadow_cull_[ring_s], 0, nullptr);
                vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pipe_local_shadow_prefix_);
                vkCmdDispatch(cmd, 1u, 1u, 1u);
                vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pl_cull_, 0, 1, &ds_cull_[ring_s], 0, nullptr);
            }
            T1VulkanDevice::cmd_memory_barrier(cmd,
                VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                VK_ACCESS_SHADER_WRITE_BIT, VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT);

            vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pipe_cull_scatter_);
            vkCmdDispatch(cmd, inst_wg, 1u, 1u);
            if (active_local_views > 0u) {
                vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pl_local_shadow_cull_, 0, 1, &ds_local_shadow_cull_[ring_s], 0, nullptr);
                vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pipe_local_shadow_scatter_);
                vkCmdDispatch(cmd, inst_wg, 1u, 1u);
            }
            T1VulkanDevice::cmd_memory_barrier(cmd,
                VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                VK_PIPELINE_STAGE_DRAW_INDIRECT_BIT | VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                VK_ACCESS_SHADER_WRITE_BIT,
                VK_ACCESS_INDIRECT_COMMAND_READ_BIT | VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT);

            vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pipe_bucket_sort_);
            vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pl_sort_, 0, 1, &ds_sort_[ring_s], 0, nullptr);
            const uint32_t sort_main_flag = 0u;
            const uint32_t sort_shad_flag = 1u;
            vkCmdPushConstants(cmd, pl_sort_, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(uint32_t), &sort_main_flag);
            vkCmdDispatchIndirect(cmd, dev_->get_buffer(fb.cull_control).buf, 16u);
            if (vspec.csm_enabled && sun_int > 1e-6f) {
                vkCmdPushConstants(cmd, pl_sort_, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(uint32_t), &sort_shad_flag);
                vkCmdDispatchIndirect(cmd, dev_->get_buffer(fb.cull_control).buf, 32u);
            }
            if (active_local_views > 0u) {
                vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pl_sort_, 0, 1, &ds_local_shadow_sort_[ring_s], 0, nullptr);
                vkCmdPushConstants(cmd, pl_sort_, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(uint32_t), &sort_main_flag);
                vkCmdDispatchIndirect(cmd, dev_->get_buffer(fb.local_control).buf, 16u);
            }
            T1VulkanDevice::cmd_memory_barrier(cmd,
                VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                VK_PIPELINE_STAGE_DRAW_INDIRECT_BIT | VK_PIPELINE_STAGE_VERTEX_SHADER_BIT | VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                VK_ACCESS_SHADER_WRITE_BIT,
                VK_ACCESS_INDIRECT_COMMAND_READ_BIT | VK_ACCESS_SHADER_READ_BIT);
        }

        // Pass 0B: Pre-Skinning Morph + 8-Bone GPU DQS Skinning for visible skinned actors
        if (skin_cnt > 0u && (loaded_bone_count > 0u || has_any_morph_mesh_) && loaded_active_n > 0u) {
            T1VulkanDevice::cmd_buffer_barrier(
                cmd, dev_->get_buffer(unified_vbo_).buf,
                VK_PIPELINE_STAGE_VERTEX_INPUT_BIT | VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                VK_ACCESS_VERTEX_ATTRIBUTE_READ_BIT | VK_ACCESS_SHADER_READ_BIT,
                VK_ACCESS_SHADER_WRITE_BIT);

            vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pipe_skin_);
            vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pl_skin_, 0, 1, &ds_skin_[ring_s], 0, nullptr);
            const T1SkinPushConst spc{cfg_.max_bones_total, 0u};
            vkCmdPushConstants(cmd, pl_skin_, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(spc), &spc);
            vkCmdDispatchIndirect(cmd, dev_->get_buffer(fb.cull_control).buf, 48u);

            T1VulkanDevice::cmd_buffer_barrier(
                cmd, dev_->get_buffer(unified_vbo_).buf,
                VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_PIPELINE_STAGE_VERTEX_INPUT_BIT,
                VK_ACCESS_SHADER_WRITE_BIT, VK_ACCESS_VERTEX_ATTRIBUTE_READ_BIT);
        }

        // Pass 0C: Clustered light assignment for this view
        {
            vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pipe_cluster_);
            vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pl_cluster_, 0, 1, &ds_cluster_[ring_s], 0, nullptr);
            ClusterPushConst cpc{};
            cpc.z_near      = std::max(cam.z_near, 0.05f);
            cpc.z_far       = std::max(cam.z_far, cpc.z_near + 1.0f);
            cpc.light_count = light_count;
            cpc.enabled     = (light_count > 0u) ? 1u : 0u;
            vkCmdPushConstants(cmd, pl_cluster_, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(cpc), &cpc);
            vkCmdDispatch(cmd, T1_CLUSTER_X, T1_CLUSTER_Y, T1_CLUSTER_Z);

            T1VulkanDevice::cmd_buffer_barrier(
                cmd, dev_->get_buffer(fb.cluster_grid).buf,
                VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                VK_ACCESS_SHADER_WRITE_BIT, VK_ACCESS_SHADER_READ_BIT);
        }

        // Pass 1: 3-Cascade CSM (always transition rt_csm_depth_ on view 0 even if csm_enabled==false)
        if (vi == 0u || (vspec.csm_enabled && sun_int > 1e-6f && loaded_active_n > 0u && mesh_cnt > 0u)) {
            for (uint32_t c = 0; c < T1_MAX_CSM_CASCADES; ++c) {
                VkClearValue cv{};
                cv.depthStencil = {1.0f, 0u};
                VkRenderPassBeginInfo rpbi{};
                rpbi.sType             = VK_STRUCTURE_TYPE_RENDER_PASS_BEGIN_INFO;
                rpbi.renderPass        = rp_csm_;
                rpbi.framebuffer       = fb_csm_[c];
                rpbi.renderArea.extent = {cfg_.csm_resolution, cfg_.csm_resolution};
                rpbi.clearValueCount   = 1;
                rpbi.pClearValues      = &cv;
                vkCmdBeginRenderPass(cmd, &rpbi, VK_SUBPASS_CONTENTS_INLINE);

                if (vspec.csm_enabled && sun_int > 1e-6f && loaded_active_n > 0u && mesh_cnt > 0u) {
                    vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, pipe_csm_);
                    vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, pl_csm_, 0, 1, &ds_raster_[ring_s], 0, nullptr);
                    vkCmdBindVertexBuffers(cmd, 0, 1, &vbo_handle, &zero_off);
                    vkCmdBindIndexBuffer(cmd, ibo_handle, 0, VK_INDEX_TYPE_UINT32);
                    vkCmdPushConstants(cmd, pl_csm_, VK_SHADER_STAGE_VERTEX_BIT, 0, sizeof(uint32_t), &c);
                    cmd_draw_buckets(dev_->get_buffer(fb.indirect_shadow).buf, 4u, loaded_active_n);
                }
                vkCmdEndRenderPass(cmd);
            }
        }

        // Pass 1B: Local Light Shadow Atlas (always transition on view 0)
        if (vi == 0u || (active_local_views > 0u && loaded_active_n > 0u && mesh_cnt > 0u)) {
            const uint32_t ls_atlas = std::max(cfg_.local_shadow_atlas_res, 512u);
            VkClearValue cv{};
            cv.depthStencil = {1.0f, 0u};
            VkRenderPassBeginInfo rpbi{};
            rpbi.sType             = VK_STRUCTURE_TYPE_RENDER_PASS_BEGIN_INFO;
            rpbi.renderPass        = rp_local_shadow_;
            rpbi.framebuffer       = fb_local_shadow_;
            rpbi.renderArea.extent = {ls_atlas, ls_atlas};
            rpbi.clearValueCount   = 1;
            rpbi.pClearValues      = &cv;
            vkCmdBeginRenderPass(cmd, &rpbi, VK_SUBPASS_CONTENTS_INLINE);

            if (active_local_views > 0u && loaded_active_n > 0u && mesh_cnt > 0u) {
                vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, pipe_local_shadow_draw_);
                vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, pl_local_shadow_draw_, 0, 1, &ds_local_shadow_draw_[ring_s], 0, nullptr);
                vkCmdBindVertexBuffers(cmd, 0, 1, &vbo_handle, &zero_off);
                vkCmdBindIndexBuffer(cmd, ibo_handle, 0, VK_INDEX_TYPE_UINT32);
                if (dev_->draw_indirect_count_enabled()) {
                    dev_->pfn_cmd_draw_indexed_indirect_count()(
                        cmd, dev_->get_buffer(fb.local_indirect).buf, 0,
                        dev_->get_buffer(fb.local_control).buf, 0,
                        mesh_cnt, sizeof(VkDrawIndexedIndirectCommand));
                } else {
                    vkCmdDrawIndexedIndirect(cmd, dev_->get_buffer(fb.local_indirect).buf, 0,
                                             mesh_cnt, sizeof(VkDrawIndexedIndirectCommand));
                }
            }
            vkCmdEndRenderPass(cmd);
        }

        // Pass 2: Tile-Restricted G-Buffer Raster via Dynamic Viewport & Scissor
        {
            VkClearValue cvs[5]{};
            cvs[0].color = {{0.0f, 0.0f, 0.0f, 0.0f}};
            cvs[1].color = {{0.0f, 1.0f, 0.0f, 0.5f}};
            cvs[2].color = {{0.0f, 0.0f, 0.0f, 1.0f}};
            cvs[3].color.uint32[0] = 0u;
            cvs[4].depthStencil    = {0.0f, 0u};

            VkRenderPassBeginInfo rpbi{};
            rpbi.sType             = VK_STRUCTURE_TYPE_RENDER_PASS_BEGIN_INFO;
            rpbi.renderPass        = (vi == 0u) ? rp_gbuf_ : rp_gbuf_load_;
            rpbi.framebuffer       = fb_gbuf_;
            rpbi.renderArea.extent = {cfg_.width, cfg_.height};
            rpbi.clearValueCount   = (vi == 0u) ? 5u : 0u;
            rpbi.pClearValues      = (vi == 0u) ? cvs : nullptr;
            vkCmdBeginRenderPass(cmd, &rpbi, VK_SUBPASS_CONTENTS_INLINE);

            if (vi > 0u) {
                VkClearAttachment ca[5]{};
                ca[0].aspectMask = VK_IMAGE_ASPECT_COLOR_BIT; ca[0].colorAttachment = 0u; ca[0].clearValue = cvs[0];
                ca[1].aspectMask = VK_IMAGE_ASPECT_COLOR_BIT; ca[1].colorAttachment = 1u; ca[1].clearValue = cvs[1];
                ca[2].aspectMask = VK_IMAGE_ASPECT_COLOR_BIT; ca[2].colorAttachment = 2u; ca[2].clearValue = cvs[2];
                ca[3].aspectMask = VK_IMAGE_ASPECT_COLOR_BIT; ca[3].colorAttachment = 3u; ca[3].clearValue = cvs[3];
                ca[4].aspectMask = VK_IMAGE_ASPECT_DEPTH_BIT; ca[4].clearValue = cvs[4];
                VkClearRect cr{};
                cr.rect           = {{static_cast<int32_t>(vx), static_cast<int32_t>(vy)}, {vw, vh}};
                cr.baseArrayLayer = 0u;
                cr.layerCount     = 1u;
                vkCmdClearAttachments(cmd, 5u, ca, 1u, &cr);
            }

            if (loaded_active_n > 0u && mesh_cnt > 0u) {
                const VkViewport tvp{static_cast<float>(vx), static_cast<float>(vy),
                                     static_cast<float>(vw), static_cast<float>(vh), 0.0f, 1.0f};
                const VkRect2D   tsc{{static_cast<int32_t>(vx), static_cast<int32_t>(vy)}, {vw, vh}};
                vkCmdSetViewport(cmd, 0, 1, &tvp);
                vkCmdSetScissor(cmd, 0, 1, &tsc);
                vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, pipe_raster_);
                vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, pl_raster_, 0, 1, &ds_raster_[ring_s], 0, nullptr);
                vkCmdBindVertexBuffers(cmd, 0, 1, &vbo_handle, &zero_off);
                vkCmdBindIndexBuffer(cmd, ibo_handle, 0, VK_INDEX_TYPE_UINT32);
                cmd_draw_buckets(dev_->get_buffer(fb.indirect_main).buf, 0u, loaded_active_n);
            }
            vkCmdEndRenderPass(cmd);
        }

        // Pass 3: Tile-Restricted Unified PBR / Clay / Silhouette / Split Shading
        {
            const ShadeTilePushConst tpc{vx, vy, vw, vh, 0u};
            vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pipe_shade_);
            vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pl_shade_, 0, 1, &ds_shade_[ring_s], 0, nullptr);
            vkCmdPushConstants(cmd, pl_shade_, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(tpc), &tpc);
            vkCmdDispatch(cmd, (vw + 7u) / 8u, (vh + 7u) / 8u, 1u);
        }

        total_tris_drawn += cur_scene.tris;
    }

    if (do_readback) {
        T1VulkanDevice::cmd_transition_image(cmd, dev_->get_texture(rt_color_out_).img,
            VK_IMAGE_LAYOUT_GENERAL, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
            VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT,
            VK_ACCESS_SHADER_WRITE_BIT, VK_ACCESS_TRANSFER_READ_BIT);
        T1VulkanDevice::cmd_transition_image(cmd, dev_->get_texture(rt_object_id_).img,
            VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
            VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT,
            VK_ACCESS_SHADER_READ_BIT, VK_ACCESS_TRANSFER_READ_BIT);
        T1VulkanDevice::cmd_transition_image(cmd, dev_->get_texture(rt_depth_).img,
            VK_IMAGE_LAYOUT_DEPTH_STENCIL_READ_ONLY_OPTIMAL, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
            VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT,
            VK_PIPELINE_STAGE_TRANSFER_BIT,
            VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_DEPTH_STENCIL_ATTACHMENT_READ_BIT,
            VK_ACCESS_TRANSFER_READ_BIT,
            VK_IMAGE_ASPECT_DEPTH_BIT);
        T1VulkanDevice::cmd_transition_image(cmd, dev_->get_texture(rt_shadow_mask_).img,
            VK_IMAGE_LAYOUT_GENERAL, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
            VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT,
            VK_ACCESS_SHADER_WRITE_BIT, VK_ACCESS_TRANSFER_READ_BIT);

        VkBufferImageCopy reg{};
        reg.imageSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1};
        reg.imageExtent      = {cfg_.width, cfg_.height, 1};
        vkCmdCopyImageToBuffer(cmd, dev_->get_texture(rt_color_out_).img, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
                               dev_->get_buffer(rb_color_).buf, 1, &reg);
        vkCmdCopyImageToBuffer(cmd, dev_->get_texture(rt_object_id_).img, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
                               dev_->get_buffer(rb_object_id_).buf, 1, &reg);
        vkCmdCopyImageToBuffer(cmd, dev_->get_texture(rt_shadow_mask_).img, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
                               dev_->get_buffer(rb_shadow_mask_).buf, 1, &reg);
        reg.imageSubresource.aspectMask = VK_IMAGE_ASPECT_DEPTH_BIT;
        vkCmdCopyImageToBuffer(cmd, dev_->get_texture(rt_depth_).img, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
                               dev_->get_buffer(rb_depth_).buf, 1, &reg);
    }

    dev_->submit_frame_slot(slot, false, false);

    out_stats.active_tier        = QualityTier::T1;
    out_stats.total_instances    = loaded_active_n;
    out_stats.draw_count         = static_cast<uint32_t>(views.size());
    out_stats.triangle_count     = total_tris_drawn;
    out_stats.active_light_count = light_count;
    out_stats.output_width         = cfg_.width;
    out_stats.output_height        = cfg_.height;
    out_stats.resource_error_count = resource_error_count_;

    if (do_readback) {
        dev_->wait_frame_slot(slot);
        T1DiagStatsGpu diag{};
        std::memcpy(&diag, dev_->get_buffer(fb.diag_stats).mapped, sizeof(diag));
        out_stats.nan_inf_count     = diag.nan_inf_count;
        out_stats.overflow_count   += diag.overflow_count;
        out_stats.readback_executed = true;

        const size_t px_count = static_cast<size_t>(cfg_.width) * cfg_.height;
        const auto* c_ptr = static_cast<const uint8_t*>(dev_->get_buffer(rb_color_).mapped);
        const auto* o_ptr = static_cast<const uint32_t*>(dev_->get_buffer(rb_object_id_).mapped);
        const auto* d_ptr = static_cast<const float*>(dev_->get_buffer(rb_depth_).mapped);
        const auto* s_ptr = static_cast<const float*>(dev_->get_buffer(rb_shadow_mask_).mapped);

        if (compute_sha256_on_readback_) {
            out_stats.frame_sha256     = compute_sha256_hex(c_ptr, px_count * 4u);
            out_stats.object_id_sha256 = compute_sha256_hex(o_ptr, px_count * 4u);
            out_stats.depth_sha256     = compute_sha256_hex(d_ptr, px_count * 4u);
        }
        if (out_readback) {
            out_readback->width  = cfg_.width;
            out_readback->height = cfg_.height;
            out_readback->rgba8.assign(c_ptr, c_ptr + px_count * 4u);
            out_readback->object_id.assign(o_ptr, o_ptr + px_count);
            out_readback->depth.assign(d_ptr, d_ptr + px_count);
            out_readback->shadow_mask.assign(s_ptr, s_ptr + px_count);
        }
    }

    out_stats.wall_ms = std::chrono::duration<double, std::milli>(Clock::now() - t_wall0).count();
    return true;
}
bool T1Renderer::readback_skinned_vertices(uint32_t mesh_id, std::vector<ReifyVertex>& out_verts) {
    out_verts.clear();
    if (!initialized_ || mesh_id >= meshes_.size()) return false;
    const auto& m = meshes_[mesh_id];
    const uint64_t bytes = static_cast<uint64_t>(m.vertex_count) * sizeof(ReifyVertex);
    const uint64_t off   = static_cast<uint64_t>(m.vertex_offset) * sizeof(ReifyVertex);

    BufferHandle stg = dev_->create_buffer({"t1_vbo_rb", bytes, BufferUsage::TransferDst, MemoryHint::Readback}, 3);
    VkCommandBuffer cmd = dev_->begin_setup_cmd();
    VkBufferCopy cpy{off, 0, bytes};
    vkCmdCopyBuffer(cmd, dev_->get_buffer(unified_vbo_).buf, dev_->get_buffer(stg).buf, 1, &cpy);
    dev_->end_setup_cmd(cmd);

    out_verts.resize(m.vertex_count);
    std::memcpy(out_verts.data(), dev_->get_buffer(stg).mapped, bytes);
    dev_->destroy_buffer(stg);
    return true;
}

bool write_t1_png_rgba8(const std::string& path, uint32_t w, uint32_t h, const uint8_t* rgba8) {
    if (!rgba8 || w == 0u || h == 0u) return false;
    FILE* fp = std::fopen(path.c_str(), "wb");
    if (!fp) return false;

    png_structp png = png_create_write_struct(PNG_LIBPNG_VER_STRING, nullptr, nullptr, nullptr);
    if (!png) { std::fclose(fp); return false; }
    png_infop info = png_create_info_struct(png);
    if (!info) { png_destroy_write_struct(&png, nullptr); std::fclose(fp); return false; }
    if (setjmp(png_jmpbuf(png))) {
        png_destroy_write_struct(&png, &info);
        std::fclose(fp);
        return false;
    }

    png_init_io(png, fp);
    png_set_IHDR(png, info, w, h, 8, PNG_COLOR_TYPE_RGBA,
                 PNG_INTERLACE_NONE, PNG_COMPRESSION_TYPE_DEFAULT, PNG_FILTER_TYPE_DEFAULT);
    png_write_info(png, info);

    std::vector<png_const_bytep> rows(h);
    for (uint32_t y = 0; y < h; ++y) {
        rows[y] = rgba8 + static_cast<size_t>(y) * w * 4u;
    }
    png_write_image(png, const_cast<png_bytepp>(rows.data()));
    png_write_end(png, nullptr);
    png_destroy_write_struct(&png, &info);
    std::fclose(fp);
    return true;
}

bool write_t1_png_rgb8(const std::string& path, uint32_t w, uint32_t h, const uint8_t* rgb8) {
    if (!rgb8 || w == 0u || h == 0u) return false;
    FILE* fp = std::fopen(path.c_str(), "wb");
    if (!fp) return false;

    png_structp png = png_create_write_struct(PNG_LIBPNG_VER_STRING, nullptr, nullptr, nullptr);
    if (!png) { std::fclose(fp); return false; }
    png_infop info = png_create_info_struct(png);
    if (!info) { png_destroy_write_struct(&png, nullptr); std::fclose(fp); return false; }
    if (setjmp(png_jmpbuf(png))) {
        png_destroy_write_struct(&png, &info);
        std::fclose(fp);
        return false;
    }

    png_init_io(png, fp);
    png_set_IHDR(png, info, w, h, 8, PNG_COLOR_TYPE_RGB,
                 PNG_INTERLACE_NONE, PNG_COMPRESSION_TYPE_DEFAULT, PNG_FILTER_TYPE_DEFAULT);
    png_write_info(png, info);

    std::vector<png_const_bytep> rows(h);
    for (uint32_t y = 0; y < h; ++y) {
        rows[y] = rgb8 + static_cast<size_t>(y) * w * 3u;
    }
    png_write_image(png, const_cast<png_bytepp>(rows.data()));
    png_write_end(png, nullptr);
    png_destroy_write_struct(&png, &info);
    std::fclose(fp);
    return true;
}

// =========================================================================
// C17: Real-Time In-Process GLSL Shader Hot-Swap on T1Renderer
// =========================================================================
size_t T1Renderer::pending_retired_pipelines() const noexcept {
    return retired_pipelines_ ? retired_pipelines_->pending_count() : 0u;
}

std::string T1Renderer::resolve_shader_include_dir(const std::string& override_dir) const {
    namespace fs = std::filesystem;
    std::error_code ec;
    auto has_common = [&](const fs::path& d) -> bool {
        return !d.empty() && fs::exists(d / "t1_common.glsl", ec);
    };
    if (!override_dir.empty() && has_common(override_dir)) {
        return override_dir;
    }
    if (!shader_src_dir_.empty() && has_common(shader_src_dir_)) {
        return shader_src_dir_;
    }
    if (!cfg_.shader_src_dir.empty() && has_common(cfg_.shader_src_dir)) {
        return cfg_.shader_src_dir;
    }
    if (const char* env_dir = std::getenv("REIFY_SHADER_SRC_DIR"); env_dir && env_dir[0] != '\0') {
        if (has_common(env_dir)) return std::string(env_dir);
    }
    if (!cfg_.shader_spv_dir.empty()) {
        const fs::path spv_p(cfg_.shader_spv_dir);
        const std::array<fs::path, 4> cands = {
            spv_p / ".." / "src",
            spv_p / ".." / "shaders",
            spv_p / ".." / ".." / "shaders",
            spv_p / ".." / ".." / ".." / "engine" / "modules" / "gfx" / "shaders",
        };
        for (const auto& c : cands) {
            if (has_common(c)) {
                fs::path norm = fs::weakly_canonical(c, ec);
                return (ec ? c : norm).string();
            }
        }
    }
    return !override_dir.empty() ? override_dir : shader_src_dir_;
}

bool T1Renderer::build_t1_raster_pipeline_from_modules(VkShaderModule vs, VkShaderModule fs,
                                                       bool inspect_mode, VkPipeline& out_pipe) const {
    if (!dev_ || !dev_->device() || vs == VK_NULL_HANDLE || fs == VK_NULL_HANDLE) return false;
    VkDevice vkdev = dev_->device();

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

    VkPipelineMultisampleStateCreateInfo ms{};
    ms.sType                = VK_STRUCTURE_TYPE_PIPELINE_MULTISAMPLE_STATE_CREATE_INFO;
    ms.rasterizationSamples = VK_SAMPLE_COUNT_1_BIT;

    VkPipelineShaderStageCreateInfo stages[2]{};
    stages[0] = {VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO, nullptr, 0,
                 VK_SHADER_STAGE_VERTEX_BIT, vs, "main", nullptr};
    stages[1] = {VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO, nullptr, 0,
                 VK_SHADER_STAGE_FRAGMENT_BIT, fs, "main", nullptr};

    VkViewport vp{0.0f, 0.0f, static_cast<float>(cfg_.width), static_cast<float>(cfg_.height), 0.0f, 1.0f};
    VkRect2D   sc{{0, 0}, {cfg_.width, cfg_.height}};
    VkPipelineViewportStateCreateInfo vps{
        VK_STRUCTURE_TYPE_PIPELINE_VIEWPORT_STATE_CREATE_INFO, nullptr, 0, 1, &vp, 1, &sc};

    VkPipelineRasterizationStateCreateInfo rs{};
    rs.sType       = VK_STRUCTURE_TYPE_PIPELINE_RASTERIZATION_STATE_CREATE_INFO;
    rs.polygonMode = VK_POLYGON_MODE_FILL;
    rs.cullMode    = VK_CULL_MODE_NONE;
    rs.frontFace   = VK_FRONT_FACE_COUNTER_CLOCKWISE;
    rs.lineWidth   = 1.0f;

    VkPipelineDepthStencilStateCreateInfo ds{};
    ds.sType            = VK_STRUCTURE_TYPE_PIPELINE_DEPTH_STENCIL_STATE_CREATE_INFO;
    ds.depthTestEnable  = VK_TRUE;
    ds.depthWriteEnable = VK_TRUE;
    ds.depthCompareOp   = VK_COMPARE_OP_GREATER_OR_EQUAL; // Reversed-Z!

    const uint32_t color_cnt = inspect_mode ? 5u : 4u;
    VkPipelineColorBlendAttachmentState cba[5]{};
    for (uint32_t i = 0; i < color_cnt; ++i) {
        cba[i].colorWriteMask = VK_COLOR_COMPONENT_R_BIT | VK_COLOR_COMPONENT_G_BIT |
                                VK_COLOR_COMPONENT_B_BIT | VK_COLOR_COMPONENT_A_BIT;
    }
    VkPipelineColorBlendStateCreateInfo cb{};
    cb.sType           = VK_STRUCTURE_TYPE_PIPELINE_COLOR_BLEND_STATE_CREATE_INFO;
    cb.attachmentCount = color_cnt;
    cb.pAttachments    = cba;

    VkDynamicState dyn_states[2] = {VK_DYNAMIC_STATE_VIEWPORT, VK_DYNAMIC_STATE_SCISSOR};
    VkPipelineDynamicStateCreateInfo dyn_ci{};
    dyn_ci.sType             = VK_STRUCTURE_TYPE_PIPELINE_DYNAMIC_STATE_CREATE_INFO;
    dyn_ci.dynamicStateCount = 2u;
    dyn_ci.pDynamicStates    = dyn_states;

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
    gpci.pDynamicState       = &dyn_ci;
    gpci.layout              = inspect_mode ? pl_raster_inspect_ : pl_raster_;
    gpci.renderPass          = inspect_mode ? rp_gbuf_inspect_ : rp_gbuf_;
    gpci.subpass             = 0;

    VkPipeline created = VK_NULL_HANDLE;
    const VkResult vr = vkCreateGraphicsPipelines(vkdev, dev_->pipe_cache(), 1, &gpci, nullptr, &created);
    if (vr != VK_SUCCESS || created == VK_NULL_HANDLE) return false;
    out_pipe = created;
    return true;
}

T1ShaderHotSwapResult T1Renderer::hot_swap_shader(T1ShaderSlot slot,
                                                  const std::string& glsl_source,
                                                  bool bypass_cache,
                                                  const std::string& include_dir_override) {
    using Clock = std::chrono::steady_clock;
    const auto t0 = Clock::now();
    T1ShaderHotSwapResult res{};
    if (!initialized_ || !dev_ || !dev_->device()) {
        res.rolled_back   = true;
        res.error_message = "T1Renderer is not initialized";
        res.total_ms      = std::chrono::duration<double, std::milli>(Clock::now() - t0).count();
        return res;
    }

    const std::string inc_dir = resolve_shader_include_dir(include_dir_override);
    if (!hot_reloader_ || (!include_dir_override.empty() && include_dir_override != shader_src_dir_)) {
        if (!inc_dir.empty()) shader_src_dir_ = inc_dir;
        ae::shade::ShaderCompileConfig cfg{};
        cfg.opt_profile        = ae::shade::ShaderOptProfile::Performance;
        cfg.vulkan_env_version = shaderc_env_version_vulkan_1_3;
        cfg.spirv_version      = shaderc_spirv_version_1_6;
        hot_reloader_ = std::make_unique<ae::shade::ShaderHotReloader>(inc_dir, cfg);
        if (inspect_ready_) {
            cfg.macros["AE_INSPECT"] = "1";
            inspect_hot_reloader_ = std::make_unique<ae::shade::ShaderHotReloader>(inc_dir, cfg);
        }
    }
    if (!retired_pipelines_) {
        retired_pipelines_ = std::make_unique<ae::shade::DeferredPipelineQueue>();
    }

    const char*         vname       = nullptr;
    shaderc_shader_kind skind       = shaderc_compute_shader;
    VkPipelineLayout    target_pl   = VK_NULL_HANDLE;
    VkPipeline*         target_pipe = nullptr;
    VkPipelineLayout    insp_pl     = VK_NULL_HANDLE;
    VkPipeline*         insp_pipe   = nullptr;
    bool                is_graphics = false;

    switch (slot) {
        case T1ShaderSlot::T1_RASTER_FRAG:
            vname       = "t1_raster.frag";
            skind       = shaderc_fragment_shader;
            target_pl   = pl_raster_;
            target_pipe = &pipe_raster_;
            insp_pl     = pl_raster_inspect_;
            insp_pipe   = &pipe_raster_inspect_;
            is_graphics = true;
            break;
        case T1ShaderSlot::T1_SHADE_SSCS_COMP:
            vname       = "t1_shade_sscs.comp";
            skind       = shaderc_compute_shader;
            target_pl   = pl_shade_;
            target_pipe = &pipe_shade_;
            insp_pl     = pl_shade_inspect_;
            insp_pipe   = &pipe_shade_inspect_;
            break;
        case T1ShaderSlot::T1_UI_OVERLAY_COMP:
            vname       = "t1_ui_overlay.comp";
            skind       = shaderc_compute_shader;
            target_pl   = pl_ui_;
            target_pipe = &pipe_ui_;
            insp_pl     = pl_ui_inspect_;
            insp_pipe   = &pipe_ui_inspect_;
            break;
        case T1ShaderSlot::T2_RESOLVE_COMP:
            vname       = "t2_visbuf_resolve.comp";
            skind       = shaderc_compute_shader;
            target_pl   = pl_t2_resolve_;
            target_pipe = &pipe_t2_resolve_;
            insp_pl     = pl_t2_resolve_inspect_;
            insp_pipe   = &pipe_t2_resolve_inspect_;
            break;
        case T1ShaderSlot::T3_SHADE_HDR_COMP:
            vname       = "t3_shade_hdr.comp";
            skind       = shaderc_compute_shader;
            target_pl   = pl_t3_shade_hdr_;
            target_pipe = &pipe_t3_shade_hdr_;
            insp_pl     = pl_t3_shade_hdr_inspect_;
            insp_pipe   = &pipe_t3_shade_hdr_inspect_;
            break;
    }

    if (!target_pipe || target_pl == VK_NULL_HANDLE || *target_pipe == VK_NULL_HANDLE) {
        res.rolled_back   = true;
        res.error_message = "Requested shader slot is inactive for current renderer max_tier";
        res.total_ms      = std::chrono::duration<double, std::milli>(Clock::now() - t0).count();
        return res;
    }

    const bool do_inspect = inspect_ready_ && inspect_hot_reloader_ &&
                            insp_pipe != nullptr && insp_pl != VK_NULL_HANDLE &&
                            *insp_pipe != VK_NULL_HANDLE;

    // Compile the AE_INSPECT variant concurrently with the main shader on a second core
    // (both ShaderHotReloader instances are completely independent with zero shared mutable state).
    std::future<ae::shade::CompileResult> insp_fut;
    if (do_inspect) {
        insp_fut = std::async(std::launch::async, [this, vname, &glsl_source, skind, bypass_cache]() {
            return inspect_hot_reloader_->compile_glsl(vname, glsl_source, skind, bypass_cache);
        });
    }

    const ae::shade::CompileResult cr = hot_reloader_->compile_glsl(vname, glsl_source, skind, bypass_cache);
    ae::shade::CompileResult cr_insp{};
    if (do_inspect) {
        cr_insp = insp_fut.get();
    }

    res.compile_ms    = do_inspect ? std::max(cr.compile_ms, cr_insp.compile_ms) : cr.compile_ms;
    res.cache_hit     = cr.cache_hit;
    res.source_sha256 = cr.source_sha256;
    if (!cr.ok) {
        res.rolled_back          = true;
        res.error_message        = cr.error_message;
        res.pending_retired_psos = retired_pipelines_->pending_count();
        res.total_ms             = std::chrono::duration<double, std::milli>(Clock::now() - t0).count();
        return res;
    }
    if (do_inspect && !cr_insp.ok) {
        res.rolled_back          = true;
        res.error_message        = "AE_INSPECT variant compile failed: " + cr_insp.error_message;
        res.pending_retired_psos = retired_pipelines_->pending_count();
        res.total_ms             = std::chrono::duration<double, std::milli>(Clock::now() - t0).count();
        return res;
    }

    VkDevice vkdev = dev_->device();
    const auto t_pso0 = Clock::now();
    auto make_shader_module = [&](const std::vector<uint32_t>& words) -> VkShaderModule {
        if (words.empty()) return VK_NULL_HANDLE;
        VkShaderModuleCreateInfo smci{};
        smci.sType    = VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO;
        smci.codeSize = words.size() * sizeof(uint32_t);
        smci.pCode    = words.data();
        VkShaderModule sm = VK_NULL_HANDLE;
        if (vkCreateShaderModule(vkdev, &smci, nullptr, &sm) != VK_SUCCESS) return VK_NULL_HANDLE;
        return sm;
    };

    VkPipeline new_pipe      = VK_NULL_HANDLE;
    VkPipeline new_insp_pipe = VK_NULL_HANDLE;

    if (is_graphics) {
        VkShaderModule vs = cached_raster_vert_spv_.empty()
            ? dev_->load_spv_file(cfg_.shader_spv_dir + "/t1_raster.vert.spv")
            : make_shader_module(cached_raster_vert_spv_);
        VkShaderModule fs = make_shader_module(cr.spirv);
        const bool ok_main = build_t1_raster_pipeline_from_modules(vs, fs, false, new_pipe);
        if (vs != VK_NULL_HANDLE) vkDestroyShaderModule(vkdev, vs, nullptr);
        if (fs != VK_NULL_HANDLE) vkDestroyShaderModule(vkdev, fs, nullptr);
        if (!ok_main) {
            res.rolled_back          = true;
            res.error_message        = "vkCreateGraphicsPipelines failed for T1_RASTER_FRAG";
            res.pending_retired_psos = retired_pipelines_->pending_count();
            res.total_ms             = std::chrono::duration<double, std::milli>(Clock::now() - t0).count();
            return res;
        }
        if (do_inspect) {
            VkShaderModule vs_i = cached_raster_vert_inspect_spv_.empty()
                ? dev_->load_spv_file(cfg_.shader_spv_dir + "/t1_raster_inspect.vert.spv")
                : make_shader_module(cached_raster_vert_inspect_spv_);
            VkShaderModule fs_i = make_shader_module(cr_insp.spirv);
            const bool ok_i = build_t1_raster_pipeline_from_modules(vs_i, fs_i, true, new_insp_pipe);
            if (vs_i != VK_NULL_HANDLE) vkDestroyShaderModule(vkdev, vs_i, nullptr);
            if (fs_i != VK_NULL_HANDLE) vkDestroyShaderModule(vkdev, fs_i, nullptr);
            if (!ok_i) {
                vkDestroyPipeline(vkdev, new_pipe, nullptr);
                res.rolled_back          = true;
                res.error_message        = "vkCreateGraphicsPipelines failed for T1_RASTER_FRAG (AE_INSPECT)";
                res.pending_retired_psos = retired_pipelines_->pending_count();
                res.total_ms             = std::chrono::duration<double, std::milli>(Clock::now() - t0).count();
                return res;
            }
        }
    } else {
        auto build_comp = [&](const std::vector<uint32_t>& words, VkPipelineLayout pl, VkPipeline& out_p) -> bool {
            VkShaderModule sm = make_shader_module(words);
            if (sm == VK_NULL_HANDLE) return false;
            VkComputePipelineCreateInfo ci{};
            ci.sType        = VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO;
            ci.stage.sType  = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
            ci.stage.stage  = VK_SHADER_STAGE_COMPUTE_BIT;
            ci.stage.module = sm;
            ci.stage.pName  = "main";
            ci.layout       = pl;
            VkPipeline created = VK_NULL_HANDLE;
            const VkResult vr = vkCreateComputePipelines(vkdev, dev_->pipe_cache(), 1, &ci, nullptr, &created);
            vkDestroyShaderModule(vkdev, sm, nullptr);
            if (vr != VK_SUCCESS || created == VK_NULL_HANDLE) return false;
            out_p = created;
            return true;
        };
        if (!build_comp(cr.spirv, target_pl, new_pipe)) {
            res.rolled_back          = true;
            res.error_message        = std::string("vkCreateComputePipelines failed for ") + vname;
            res.pending_retired_psos = retired_pipelines_->pending_count();
            res.total_ms             = std::chrono::duration<double, std::milli>(Clock::now() - t0).count();
            return res;
        }
        if (do_inspect && !build_comp(cr_insp.spirv, insp_pl, new_insp_pipe)) {
            vkDestroyPipeline(vkdev, new_pipe, nullptr);
            res.rolled_back          = true;
            res.error_message        = std::string("vkCreateComputePipelines failed for ") + vname + " (AE_INSPECT)";
            res.pending_retired_psos = retired_pipelines_->pending_count();
            res.total_ms             = std::chrono::duration<double, std::milli>(Clock::now() - t0).count();
            return res;
        }
    }

    res.pso_create_ms = std::chrono::duration<double, std::milli>(Clock::now() - t_pso0).count();

    // Atomic swap + frame-fenced deferred retirement (NEVER destroys in-flight VkPipeline immediately!)
    const uint32_t fif = dev_->frames_in_flight();
    VkPipeline old_pipe = *target_pipe;
    *target_pipe = new_pipe;
    retired_pipelines_->retire(old_pipe, frame_counter_, fif);

    if (do_inspect && new_insp_pipe != VK_NULL_HANDLE) {
        VkPipeline old_insp = *insp_pipe;
        *insp_pipe = new_insp_pipe;
        retired_pipelines_->retire(old_insp, frame_counter_, fif);
    }

    res.ok                   = true;
    res.rolled_back          = false;
    res.pending_retired_psos = retired_pipelines_->pending_count();
    res.total_ms             = std::chrono::duration<double, std::milli>(Clock::now() - t0).count();
    return res;
}

// =========================================================================
// Feature #5: Linux Vulkan Custom Material Shaders (Slots 1..16) &
// Custom Full-Screen Post-Process Pass (Full Parity with T1MetalRenderer)
// =========================================================================

void T1Renderer::set_material_custom_params(uint32_t mat_id, const void* data, size_t bytes) {
    if (!initialized_ || mat_id >= cfg_.max_materials || !custom_mat_params_buf_) return;
    auto* base = static_cast<T1CustomUserParamsGpu*>(dev_->get_buffer(custom_mat_params_buf_).mapped);
    if (!base) return;
    T1CustomUserParamsGpu params{};
    if (data && bytes > 0u) {
        std::memcpy(&params, data, std::min<size_t>(bytes, sizeof(T1CustomUserParamsGpu)));
    }
    base[mat_id] = params;
}

void T1Renderer::set_custom_fullscreen_params(const void* data, size_t bytes) {
    if (!initialized_ || !custom_fs_params_buf_) return;
    auto* dst = static_cast<T1CustomUserParamsGpu*>(dev_->get_buffer(custom_fs_params_buf_).mapped);
    if (!dst) return;
    T1CustomUserParamsGpu params{};
    if (data && bytes > 0u) {
        std::memcpy(&params, data, std::min<size_t>(bytes, sizeof(T1CustomUserParamsGpu)));
    }
    *dst = params;
}

bool T1Renderer::ensure_custom_shader_resources(std::string* out_error) {
    if (custom_desc_pool_ != VK_NULL_HANDLE) return true;
    if (!dev_ || !dev_->device()) {
        record_resource_error("Custom shader resources failed: renderer device unavailable", out_error);
        return false;
    }
    VkDevice vkdev = dev_->device();
    const uint32_t ring_n = dev_->frames_in_flight();

    VkDescriptorPoolSize pool_sizes[] = {
        {VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER,         ring_n * 8u},
        {VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,         ring_n * 24u},
        {VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, ring_n * 24u},
        {VK_DESCRIPTOR_TYPE_STORAGE_IMAGE,          ring_n * 8u},
    };
    VkDescriptorPoolCreateInfo dpci{};
    dpci.sType         = VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO;
    dpci.maxSets       = ring_n * 6u;
    dpci.poolSizeCount = static_cast<uint32_t>(std::size(pool_sizes));
    dpci.pPoolSizes    = pool_sizes;
    if (vkCreateDescriptorPool(vkdev, &dpci, nullptr, &custom_desc_pool_) != VK_SUCCESS) {
        record_resource_error("vkCreateDescriptorPool(custom shaders) failed", out_error);
        return false;
    }

    auto make_dsl = [&](const std::vector<VkDescriptorSetLayoutBinding>& b, VkDescriptorSetLayout& out) -> bool {
        VkDescriptorSetLayoutCreateInfo ci{};
        ci.sType        = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO;
        ci.bindingCount = static_cast<uint32_t>(b.size());
        ci.pBindings    = b.data();
        return vkCreateDescriptorSetLayout(vkdev, &ci, nullptr, &out) == VK_SUCCESS;
    };

    // Set 1 for custom material fragment shader (Set 0 is ds_raster_, Set 2 is ds_inspect_frag_ when AE_INSPECT)
    if (!make_dsl({
            {0, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,         1, VK_SHADER_STAGE_FRAGMENT_BIT, nullptr},
            {1, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,         1, VK_SHADER_STAGE_FRAGMENT_BIT, nullptr},
            {2, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,         1, VK_SHADER_STAGE_FRAGMENT_BIT, nullptr},
            {3, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,         1, VK_SHADER_STAGE_FRAGMENT_BIT, nullptr},
            {4, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 1, VK_SHADER_STAGE_FRAGMENT_BIT, nullptr},
            {5, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 1, VK_SHADER_STAGE_FRAGMENT_BIT, nullptr},
        }, dsl_custom_mat_)) {
        record_resource_error("dsl_custom_mat creation failed", out_error);
        return false;
    }

    // Set 0 for custom fullscreen compute pass
    if (!make_dsl({
            {0, VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER,         1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
            {1, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,         1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
            {2, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,         1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
            {3, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,         1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
            {4, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
            {5, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
            {6, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
            {7, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
            {8, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE,          1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
        }, dsl_custom_fs_)) {
        record_resource_error("dsl_custom_fs creation failed", out_error);
        return false;
    }

    // Pipeline layouts
    {
        VkDescriptorSetLayout sets[2] = {dsl_raster_, dsl_custom_mat_};
        VkPipelineLayoutCreateInfo plci{};
        plci.sType          = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO;
        plci.setLayoutCount = 2u;
        plci.pSetLayouts    = sets;
        if (vkCreatePipelineLayout(vkdev, &plci, nullptr, &pl_custom_mat_) != VK_SUCCESS) {
            record_resource_error("pl_custom_mat creation failed", out_error);
            return false;
        }
    }
    if (inspect_ready_ && dsl_inspect_frag_ != VK_NULL_HANDLE) {
        VkDescriptorSetLayout sets[3] = {dsl_raster_, dsl_custom_mat_, dsl_inspect_frag_};
        VkPipelineLayoutCreateInfo plci{};
        plci.sType          = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO;
        plci.setLayoutCount = 3u;
        plci.pSetLayouts    = sets;
        if (vkCreatePipelineLayout(vkdev, &plci, nullptr, &pl_custom_mat_inspect_) != VK_SUCCESS) {
            record_resource_error("pl_custom_mat_inspect creation failed", out_error);
            return false;
        }
    }
    {
        VkPipelineLayoutCreateInfo plci{};
        plci.sType          = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO;
        plci.setLayoutCount = 1u;
        plci.pSetLayouts    = &dsl_custom_fs_;
        if (vkCreatePipelineLayout(vkdev, &plci, nullptr, &pl_custom_fs_) != VK_SUCCESS) {
            record_resource_error("pl_custom_fs creation failed", out_error);
            return false;
        }
    }

    auto alloc_sets = [&](VkDescriptorSetLayout dsl, std::vector<VkDescriptorSet>& out_sets) -> bool {
        out_sets.resize(ring_n, VK_NULL_HANDLE);
        std::vector<VkDescriptorSetLayout> layouts(ring_n, dsl);
        VkDescriptorSetAllocateInfo ai{};
        ai.sType              = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO;
        ai.descriptorPool     = custom_desc_pool_;
        ai.descriptorSetCount = ring_n;
        ai.pSetLayouts        = layouts.data();
        return vkAllocateDescriptorSets(vkdev, &ai, out_sets.data()) == VK_SUCCESS;
    };
    if (!alloc_sets(dsl_custom_mat_, ds_custom_mat_) ||
        !alloc_sets(dsl_custom_fs_, ds_custom_fs_ldr_) ||
        !alloc_sets(dsl_custom_fs_, ds_custom_fs_hdr_)) {
        record_resource_error("Custom shader descriptor set allocation failed", out_error);
        return false;
    }
    if (cfg_.max_tier >= QualityTier::T3) {
        if (!alloc_sets(dsl_custom_fs_, ds_custom_fs_t3_hdr_[0]) ||
            !alloc_sets(dsl_custom_fs_, ds_custom_fs_t3_hdr_[1])) {
            record_resource_error("T3 custom fullscreen descriptor set allocation failed", out_error);
            return false;
        }
    }

    VkDescriptorBufferInfo b_cmat{dev_->get_buffer(custom_mat_params_buf_).buf, 0, VK_WHOLE_SIZE};
    VkDescriptorImageInfo  im_csm{dev_->shadow_sampler(), dev_->get_texture(rt_csm_depth_).view, VK_IMAGE_LAYOUT_DEPTH_STENCIL_READ_ONLY_OPTIMAL};
    VkDescriptorImageInfo  im_lsa{dev_->shadow_sampler(), dev_->get_texture(rt_local_shadow_atlas_).view, VK_IMAGE_LAYOUT_DEPTH_STENCIL_READ_ONLY_OPTIMAL};

    for (uint32_t s = 0u; s < ring_n; ++s) {
        const auto& fb = frame_bufs_[s];
        VkDescriptorBufferInfo b_lgt{dev_->get_buffer(fb.lights).buf, 0, VK_WHOLE_SIZE};
        VkDescriptorBufferInfo b_cl{dev_->get_buffer(fb.cluster_grid).buf, 0, VK_WHOLE_SIZE};
        VkDescriptorBufferInfo b_lst{dev_->get_buffer(fb.local_shadow_table).buf, 0, VK_WHOLE_SIZE};
        VkWriteDescriptorSet w[6]{};
        w[0] = {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, ds_custom_mat_[s], 0, 0, 1, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,         nullptr, &b_cmat, nullptr};
        w[1] = {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, ds_custom_mat_[s], 1, 0, 1, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,         nullptr, &b_lgt,  nullptr};
        w[2] = {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, ds_custom_mat_[s], 2, 0, 1, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,         nullptr, &b_cl,   nullptr};
        w[3] = {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, ds_custom_mat_[s], 3, 0, 1, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,         nullptr, &b_lst,  nullptr};
        w[4] = {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, ds_custom_mat_[s], 4, 0, 1, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, &im_csm, nullptr, nullptr};
        w[5] = {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, ds_custom_mat_[s], 5, 0, 1, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, &im_lsa, nullptr, nullptr};
        vkUpdateDescriptorSets(vkdev, 6u, w, 0u, nullptr);
    }

    return true;
}

bool T1Renderer::ensure_custom_fs_targets(std::string* out_error) {
    if (!ensure_custom_shader_resources(out_error)) return false;
    if (custom_fs_targets_ready_) return true;

    VkDevice vkdev = dev_->device();
    const uint32_t ring_n = dev_->frames_in_flight();

    rt_custom_fs_ldr_ = dev_->create_texture({
        "t1_rt_custom_fs_ldr", Format::RGBA8Unorm, out_w_, out_h_, 1, 1,
        TextureUsage::Sampled | TextureUsage::TransferDst, MemoryHint::DeviceLocal
    }, 1, 1);
    rt_custom_fs_hdr_ = dev_->create_texture({
        "t1_rt_custom_fs_hdr", Format::RGBA16Float, cfg_.width, cfg_.height, 1, 1,
        TextureUsage::Storage | TextureUsage::Sampled, MemoryHint::DeviceLocal
    }, 1, 1);
    if (!rt_custom_fs_ldr_ || !rt_custom_fs_hdr_) {
        record_resource_error("Failed to allocate custom fullscreen intermediate targets", out_error);
        return false;
    }

    // Leave rt_custom_fs_hdr_ in VK_IMAGE_LAYOUT_GENERAL so ds_shade_ binding 14 is always valid
    // even on frames where PreTonemapHdr is inactive or cleared.
    {
        VkCommandBuffer scmd = dev_->begin_setup_cmd();
        T1VulkanDevice::cmd_transition_image(
            scmd, dev_->get_texture(rt_custom_fs_hdr_).img,
            VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_GENERAL,
            VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
            0, VK_ACCESS_SHADER_WRITE_BIT);
        dev_->end_setup_cmd(scmd);
    }

    // Rebind ds_shade_ binding 14 (uOutHdr) from 1x1 dummy to rt_custom_fs_hdr_
    VkDescriptorImageInfo im_hdr_w{VK_NULL_HANDLE, dev_->get_texture(rt_custom_fs_hdr_).view, VK_IMAGE_LAYOUT_GENERAL};
    for (uint32_t s = 0u; s < ring_n; ++s) {
        VkWriteDescriptorSet w{
            VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, ds_shade_[s], 14u, 0u, 1u,
            VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, &im_hdr_w, nullptr, nullptr
        };
        vkUpdateDescriptorSets(vkdev, 1u, &w, 0u, nullptr);
    }

    VkDescriptorBufferInfo b_fsp{dev_->get_buffer(custom_fs_params_buf_).buf, 0, VK_WHOLE_SIZE};
    VkDescriptorImageInfo  im_dep{dev_->nearest_sampler(),      dev_->get_texture(rt_depth_).view,              VK_IMAGE_LAYOUT_DEPTH_STENCIL_READ_ONLY_OPTIMAL};
    VkDescriptorImageInfo  im_lsa{dev_->shadow_sampler(),       dev_->get_texture(rt_local_shadow_atlas_).view, VK_IMAGE_LAYOUT_DEPTH_STENCIL_READ_ONLY_OPTIMAL};
    VkDescriptorImageInfo  im_csm{dev_->shadow_sampler(),       dev_->get_texture(rt_csm_depth_).view,          VK_IMAGE_LAYOUT_DEPTH_STENCIL_READ_ONLY_OPTIMAL};
    VkDescriptorImageInfo  im_out{VK_NULL_HANDLE,               dev_->get_texture(rt_color_out_).view,          VK_IMAGE_LAYOUT_GENERAL};
    VkDescriptorImageInfo  im_ldr{dev_->clamp_linear_sampler(), dev_->get_texture(rt_custom_fs_ldr_).view,      VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL};
    VkDescriptorImageInfo  im_hdr{dev_->clamp_linear_sampler(), dev_->get_texture(rt_custom_fs_hdr_).view,      VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL};

    auto write_fs_set = [&](VkDescriptorSet ds, uint32_t s, const VkDescriptorImageInfo& src_img) {
        const auto& fb = frame_bufs_[s];
        VkDescriptorBufferInfo b_ubo{dev_->get_buffer(fb.ubo).buf, 0, sizeof(T1FrameUbo)};
        VkDescriptorBufferInfo b_lst{dev_->get_buffer(fb.local_shadow_table).buf, 0, VK_WHOLE_SIZE};
        VkDescriptorBufferInfo b_lgt{dev_->get_buffer(fb.lights).buf, 0, VK_WHOLE_SIZE};
        VkWriteDescriptorSet w[9]{};
        w[0] = {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, ds, 0, 0, 1, VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER,         nullptr,  &b_ubo, nullptr};
        w[1] = {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, ds, 1, 0, 1, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,         nullptr,  &b_fsp, nullptr};
        w[2] = {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, ds, 2, 0, 1, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,         nullptr,  &b_lst, nullptr};
        w[3] = {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, ds, 3, 0, 1, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,         nullptr,  &b_lgt, nullptr};
        w[4] = {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, ds, 4, 0, 1, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, &src_img, nullptr, nullptr};
        w[5] = {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, ds, 5, 0, 1, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, &im_dep,  nullptr, nullptr};
        w[6] = {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, ds, 6, 0, 1, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, &im_lsa,  nullptr, nullptr};
        w[7] = {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, ds, 7, 0, 1, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, &im_csm,  nullptr, nullptr};
        w[8] = {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, ds, 8, 0, 1, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE,          &im_out,  nullptr, nullptr};
        vkUpdateDescriptorSets(vkdev, 9u, w, 0u, nullptr);
    };

    for (uint32_t s = 0u; s < ring_n; ++s) {
        write_fs_set(ds_custom_fs_ldr_[s], s, im_ldr);
        write_fs_set(ds_custom_fs_hdr_[s], s, im_hdr);
        if (cfg_.max_tier >= QualityTier::T3) {
            for (uint32_t p = 0u; p < 2u; ++p) {
                VkDescriptorImageInfo im_t3{dev_->clamp_linear_sampler(), dev_->get_texture(rt_taa_hist_[p]).view,
                                            VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL};
                write_fs_set(ds_custom_fs_t3_hdr_[p][s], s, im_t3);
            }
        }
    }

    custom_fs_targets_ready_ = true;
    return true;
}

void T1Renderer::shutdown_custom_shader_resources() {
    if (!dev_ || !dev_->device()) return;
    VkDevice vkdev = dev_->device();

    for (auto& sl : custom_mat_slots_) {
        if (sl.pipe)         { vkDestroyPipeline(vkdev, sl.pipe, nullptr);         sl.pipe = VK_NULL_HANDLE; }
        if (sl.pipe_inspect) { vkDestroyPipeline(vkdev, sl.pipe_inspect, nullptr); sl.pipe_inspect = VK_NULL_HANDLE; }
        sl.blend_mode = T1BlendMode::Opaque;
    }
    active_custom_mat_slot_mask_ = 0u;

    if (pipe_custom_fs_)        { vkDestroyPipeline(vkdev, pipe_custom_fs_, nullptr);              pipe_custom_fs_ = VK_NULL_HANDLE; }
    if (pl_custom_fs_)          { vkDestroyPipelineLayout(vkdev, pl_custom_fs_, nullptr);          pl_custom_fs_ = VK_NULL_HANDLE; }
    if (pl_custom_mat_inspect_) { vkDestroyPipelineLayout(vkdev, pl_custom_mat_inspect_, nullptr); pl_custom_mat_inspect_ = VK_NULL_HANDLE; }
    if (pl_custom_mat_)         { vkDestroyPipelineLayout(vkdev, pl_custom_mat_, nullptr);         pl_custom_mat_ = VK_NULL_HANDLE; }
    if (dsl_custom_fs_)         { vkDestroyDescriptorSetLayout(vkdev, dsl_custom_fs_, nullptr);    dsl_custom_fs_ = VK_NULL_HANDLE; }
    if (dsl_custom_mat_)        { vkDestroyDescriptorSetLayout(vkdev, dsl_custom_mat_, nullptr);   dsl_custom_mat_ = VK_NULL_HANDLE; }
    if (custom_desc_pool_)      { vkDestroyDescriptorPool(vkdev, custom_desc_pool_, nullptr);      custom_desc_pool_ = VK_NULL_HANDLE; }

    ds_custom_mat_.clear();
    ds_custom_fs_ldr_.clear();
    ds_custom_fs_hdr_.clear();
    ds_custom_fs_t3_hdr_[0].clear();
    ds_custom_fs_t3_hdr_[1].clear();

    if (rt_custom_fs_ldr_) { dev_->destroy_texture(rt_custom_fs_ldr_); rt_custom_fs_ldr_ = {}; }
    if (rt_custom_fs_hdr_) { dev_->destroy_texture(rt_custom_fs_hdr_); rt_custom_fs_hdr_ = {}; }
    custom_fs_active_        = false;
    custom_fs_targets_ready_ = false;
}

bool T1Renderer::build_custom_material_pipeline_from_modules(VkShaderModule vs, VkShaderModule fs,
                                                             bool inspect_mode, VkPipeline& out_pipe) const {
    if (!dev_ || !dev_->device() || vs == VK_NULL_HANDLE || fs == VK_NULL_HANDLE) return false;
    VkDevice vkdev = dev_->device();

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

    VkPipelineMultisampleStateCreateInfo ms{};
    ms.sType                = VK_STRUCTURE_TYPE_PIPELINE_MULTISAMPLE_STATE_CREATE_INFO;
    ms.rasterizationSamples = VK_SAMPLE_COUNT_1_BIT;

    VkPipelineShaderStageCreateInfo stages[2]{};
    stages[0] = {VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO, nullptr, 0,
                 VK_SHADER_STAGE_VERTEX_BIT, vs, "main", nullptr};
    stages[1] = {VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO, nullptr, 0,
                 VK_SHADER_STAGE_FRAGMENT_BIT, fs, "main", nullptr};

    VkViewport vp{0.0f, 0.0f, static_cast<float>(cfg_.width), static_cast<float>(cfg_.height), 0.0f, 1.0f};
    VkRect2D   sc{{0, 0}, {cfg_.width, cfg_.height}};
    VkPipelineViewportStateCreateInfo vps{
        VK_STRUCTURE_TYPE_PIPELINE_VIEWPORT_STATE_CREATE_INFO, nullptr, 0, 1, &vp, 1, &sc};

    VkPipelineRasterizationStateCreateInfo rs{};
    rs.sType       = VK_STRUCTURE_TYPE_PIPELINE_RASTERIZATION_STATE_CREATE_INFO;
    rs.polygonMode = VK_POLYGON_MODE_FILL;
    rs.cullMode    = VK_CULL_MODE_NONE;
    rs.frontFace   = VK_FRONT_FACE_COUNTER_CLOCKWISE;
    rs.lineWidth   = 1.0f;

    VkPipelineDepthStencilStateCreateInfo ds{};
    ds.sType            = VK_STRUCTURE_TYPE_PIPELINE_DEPTH_STENCIL_STATE_CREATE_INFO;
    ds.depthTestEnable  = VK_TRUE;
    ds.depthWriteEnable = VK_TRUE;
    ds.depthCompareOp   = VK_COMPARE_OP_GREATER_OR_EQUAL; // Reversed-Z!

    const uint32_t color_cnt = inspect_mode ? 5u : 4u;
    VkPipelineColorBlendAttachmentState cba[5]{};
    for (uint32_t i = 0u; i < color_cnt; ++i) {
        cba[i].colorWriteMask = VK_COLOR_COMPONENT_R_BIT | VK_COLOR_COMPONENT_G_BIT |
                                VK_COLOR_COMPONENT_B_BIT | VK_COLOR_COMPONENT_A_BIT;
    }
    VkPipelineColorBlendStateCreateInfo cb{};
    cb.sType           = VK_STRUCTURE_TYPE_PIPELINE_COLOR_BLEND_STATE_CREATE_INFO;
    cb.attachmentCount = color_cnt;
    cb.pAttachments    = cba;

    VkDynamicState dyn_states[2] = {VK_DYNAMIC_STATE_VIEWPORT, VK_DYNAMIC_STATE_SCISSOR};
    VkPipelineDynamicStateCreateInfo dyn_ci{};
    dyn_ci.sType             = VK_STRUCTURE_TYPE_PIPELINE_DYNAMIC_STATE_CREATE_INFO;
    dyn_ci.dynamicStateCount = 2u;
    dyn_ci.pDynamicStates    = dyn_states;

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
    gpci.pDynamicState       = &dyn_ci;
    gpci.layout              = inspect_mode ? pl_custom_mat_inspect_ : pl_custom_mat_;
    gpci.renderPass          = inspect_mode ? rp_gbuf_inspect_load_ : rp_gbuf_load_;
    gpci.subpass             = 0;

    VkPipeline created = VK_NULL_HANDLE;
    const VkResult vr = vkCreateGraphicsPipelines(vkdev, dev_->pipe_cache(), 1, &gpci, nullptr, &created);
    if (vr != VK_SUCCESS || created == VK_NULL_HANDLE) return false;
    out_pipe = created;
    return true;
}

bool T1Renderer::set_custom_material_shader(uint32_t slot_id,
                                            const T1CustomMaterialShaderDesc& desc,
                                            std::string* out_error) {
    if (!initialized_ || !dev_ || !dev_->device()) {
        record_resource_error("set_custom_material_shader: renderer not initialized", out_error);
        return false;
    }
    if (slot_id == 0u || slot_id > T1_MAX_CUSTOM_MATERIAL_SLOTS) {
        record_resource_error("set_custom_material_shader: slot_id must be in [1..16]", out_error);
        return false;
    }
    if (desc.glsl_source.empty()) {
        record_resource_error("set_custom_material_shader: empty glsl_source", out_error);
        return false;
    }
    if (!ensure_custom_shader_resources(out_error)) {
        return false;
    }

    const std::string inc_dir = resolve_shader_include_dir("");
    if (!hot_reloader_) {
        if (!inc_dir.empty()) shader_src_dir_ = inc_dir;
        ae::shade::ShaderCompileConfig scfg{};
        scfg.opt_profile        = ae::shade::ShaderOptProfile::Performance;
        scfg.vulkan_env_version = shaderc_env_version_vulkan_1_3;
        scfg.spirv_version      = shaderc_spirv_version_1_6;
        hot_reloader_ = std::make_unique<ae::shade::ShaderHotReloader>(inc_dir, scfg);
        if (inspect_ready_) {
            scfg.macros["AE_INSPECT"] = "1";
            inspect_hot_reloader_ = std::make_unique<ae::shade::ShaderHotReloader>(inc_dir, scfg);
        }
    }

    const bool is_bsdf  = (desc.mode == T1CustomMaterialMode::CustomBsdf);
    const bool is_unlit = (desc.mode == T1CustomMaterialMode::UnlitColor);

    std::ostringstream oss;
    oss << "#version 460\n";
    oss << "#extension GL_GOOGLE_include_directive : require\n";
    oss << "#extension GL_EXT_nonuniform_qualifier : require\n";
    oss << "#include \"t1_common.glsl\"\n";
    oss << "#define T1_CUSTOM_MODE_BSDF " << (is_bsdf ? 1 : 0) << "\n";
    oss << "#define T1CustomSurfaceOut T1CustomSurface\n";
    oss << "#define T1GpuLight T1LightGpu\n";
    oss << R"GLSL(
struct T1CustomUserParams {
    vec4 user_params[16];
};

struct T1CustomVertexIn {
    vec3 world_pos;
    vec3 world_normal;
    vec4 world_tangent;
    vec3 tangent_ws;
    vec2 uv;
    vec4 color;
    uint instance_id;
    uint material_id;
    bool front_facing;
};

struct T1CustomSurface {
    vec3  albedo;
    vec3  normal;
    float roughness;
    float metallic;
    vec3  emissive;
    float ao;
    float alpha;
    vec3  subsurface_color;
    vec3  tangent_ws;
    vec4  custom_aux;
};

T1CustomSurface t1_default_custom_surface() {
    T1CustomSurface s;
    s.albedo           = vec3(1.0);
    s.normal           = vec3(0.0, 1.0, 0.0);
    s.roughness        = 0.5;
    s.metallic         = 0.0;
    s.emissive         = vec3(0.0);
    s.ao               = 1.0;
    s.alpha            = 1.0;
    s.subsurface_color = vec3(0.0);
    s.tangent_ws       = vec3(0.0);
    s.custom_aux       = vec4(0.0);
    return s;
}

struct T1LightSample {
    vec3  L;
    vec3  L_spec;
    vec3  radiance;
    float shadow_vis;
    float thickness_m;
    float source_radius_m;
    float dist_m;
    uint  is_directional;
};

layout(set = 0, binding = 0) uniform FrameBlock {
    T1FrameUbo ubo;
};
layout(std430, set = 0, binding = 2) readonly buffer MaterialBuf {
    T1PbrMaterial materials[];
};
layout(set = 0, binding = 3) uniform sampler2D uTextures[];

layout(std430, set = 1, binding = 0) readonly buffer CustomParamBuf {
    T1CustomUserParams customParams[];
};
layout(std430, set = 1, binding = 1) readonly buffer LightBuf {
    T1LightGpu lights[];
};
layout(std430, set = 1, binding = 2) readonly buffer ClusterGridBuf {
    vec4  cluster_z_params;
    uvec4 cluster_dims;
    uint  cluster_counts[T1_CLUSTER_COUNT];
    uint  cluster_indices[T1_CLUSTER_COUNT * T1_CLUSTER_MAX_LIGHTS];
};
layout(std430, set = 1, binding = 3) readonly buffer LocalShadowTableBuf {
    uvec4                 ls_header;
    uint                  ls_light_map[T1_MAX_LIGHTS];
    T1LocalShadowLightGpu ls_lights[T1_LOCAL_SHADOW_MAX_LIGHTS];
    T1LocalShadowViewGpu  ls_views[T1_LOCAL_SHADOW_MAX_VIEWS];
};
layout(set = 1, binding = 4) uniform sampler2DArray uCsmDepth;
layout(set = 1, binding = 5) uniform sampler2D      uLocalShadowAtlas;

layout(location = 0) in vec3 inWorldPos;
layout(location = 1) in vec3 inWorldNrm;
layout(location = 2) in vec4 inWorldTan;
layout(location = 3) in vec2 inUv;
layout(location = 4) flat in uint inMatIdx;
layout(location = 5) flat in uint inObjectId;
layout(location = 6) in vec3 inScaleAo;
layout(location = 7) flat in vec4 inInstTint;
layout(location = 8) flat in uint inInstFlags;
#ifdef AE_INSPECT
layout(location = 9) flat in uint inDrawIdx;
layout(r32ui, set = 2, binding = 0) uniform uimage2D uInspectOverdraw;
#endif
layout(location = 10) in vec3 inLocalPos;
layout(location = 11) in vec3 inLocalNrm;

layout(location = 0) out vec4 outAlbedoMetal;
layout(location = 1) out vec4 outNormalRough;
layout(location = 2) out vec4 outEmissiveAo;
layout(location = 3) out uint outObjectId;
#ifdef AE_INSPECT
layout(location = 4) out uint outInspectPackedId;
#endif

const vec2 T1_CM_POISSON9[9] = vec2[9](
    vec2( 0.0000,  0.0000),
    vec2(-0.7071, -0.7071),
    vec2( 0.7071, -0.7071),
    vec2(-0.7071,  0.7071),
    vec2( 0.7071,  0.7071),
    vec2( 0.0000, -1.0000),
    vec2( 0.0000,  1.0000),
    vec2(-1.0000,  0.0000),
    vec2( 1.0000,  0.0000)
);

float t1_cm_eval_csm_pcss(vec3 wp, vec3 N, vec3 Lsun, float view_dist, float rot_rad, out float out_thickness_m) {
    out_thickness_m = 0.0;
    if (ubo.flags_pad.x == 0u) return 1.0;

    int cascade = 2;
    if (view_dist < ubo.csm_splits.x) cascade = 0;
    else if (view_dist < ubo.csm_splits.y) cascade = 1;

    float normal_bias = (cascade == 0) ? 0.012 : ((cascade == 1) ? 0.025 : 0.055);
    vec3 biased_wp = wp + N * normal_bias + Lsun * 0.006;
    vec4 lc = ubo.csm_vp[cascade] * vec4(biased_wp, 1.0);
    vec3 proj = lc.xyz / max(abs(lc.w), 1e-6);
    vec2 suv = proj.xy * 0.5 + 0.5;
    float cur_z = proj.z;
    if (suv.x <= 0.002 || suv.x >= 0.998 || suv.y <= 0.002 || suv.y >= 0.998 || cur_z <= 0.0 || cur_z >= 1.0) {
        return 1.0;
    }

    float texel = 1.0 / max(float(ubo.flags_pad.z), 256.0);
    float NoL = max(dot(N, Lsun), 0.0);
    float bias = ubo.csm_splits.w * (1.0 + (1.0 - NoL) * 2.2) * (1.0 + float(cascade) * 0.5);
    float sun_ang = max(ubo.ambient_sky.w, 0.0);
    float depth_span_m = t1_csm_depth_span_m(ubo.csm_vp[cascade]);
    float sd0 = texture(uCsmDepth, vec3(suv, float(cascade))).r;
    if (sd0 < cur_z - bias) {
        out_thickness_m = max(cur_z - sd0, 0.0) * depth_span_m;
    }

    if (sun_ang > 1e-4) {
        mat2 rot = t1_rot2(rot_rad);
        float cascade_span = (cascade == 0) ? max(ubo.csm_splits.x * 2.0, 8.0)
                                            : ((cascade == 1) ? max(ubo.csm_splits.y * 2.0, 24.0)
                                                              : max(ubo.csm_splits.z * 2.0, 80.0));
        float search_uv = clamp((sun_ang * 14.0) / cascade_span, 2.0 * texel, 12.0 * texel);
        float blocker_sum = 0.0;
        int blocker_cnt = 0;
        if (sd0 < cur_z - bias) {
            blocker_sum += sd0;
            blocker_cnt += 1;
        }
        for (int i = 0; i < 16; ++i) {
            vec2 off = (rot * T1_VOGEL16[i]) * search_uv;
            vec2 q = clamp(suv + off, vec2(0.001), vec2(0.999));
            float sd = texture(uCsmDepth, vec3(q, float(cascade))).r;
            if (sd < cur_z - bias) {
                blocker_sum += sd;
                blocker_cnt += 1;
            }
        }
        if (blocker_cnt == 0) {
            out_thickness_m = 0.0;
            return 1.0;
        }
        float avg_b = blocker_sum / float(blocker_cnt);
        float z_diff_m = max(cur_z - avg_b, 0.0) * depth_span_m;
        out_thickness_m = z_diff_m;
        float pen_uv = clamp((sun_ang * z_diff_m) / cascade_span, 1.15 * texel, 12.0 * texel);
        float lit = 0.0;
        for (int i = 0; i < 16; ++i) {
            vec2 off = (rot * T1_VOGEL16[i]) * pen_uv;
            vec2 q = clamp(suv + off, vec2(0.001), vec2(0.999));
            float sd = texture(uCsmDepth, vec3(q, float(cascade))).r;
            lit += ((cur_z - bias) <= sd) ? 1.0 : 0.0;
        }
        return lit / 16.0;
    }

    float radius = (cascade == 0) ? 1.35 : ((cascade == 1) ? 1.50 : 1.75);
    float lit = 0.0;
    for (int i = 0; i < 9; ++i) {
        vec2 off = T1_CM_POISSON9[i] * texel * radius;
        float sd = texture(uCsmDepth, vec3(suv + off, float(cascade))).r;
        lit += ((cur_z - bias) <= sd) ? 1.0 : 0.0;
    }
    return lit / 9.0;
}

float t1_cm_eval_local_shadow_pcss(uint light_idx, vec3 wp, vec3 N, vec3 L, float d,
                                   vec3 light_pos, float light_radius, float rot_rad,
                                   out float out_thickness_m) {
    out_thickness_m = 0.0;
    if (ls_header.x == 0u || light_idx >= T1_MAX_LIGHTS) return 1.0;
    uint entry      = ls_light_map[light_idx];
    uint first_view = entry & 0xFFFFu;
    uint view_count = (entry >> 16u) & 0xFFu;
    if (first_view >= T1_LOCAL_SHADOW_MAX_VIEWS || view_count == 0u) return 1.0;

    float tile_res    = max(float(ls_header.z), 64.0);
    float tan_half    = ls_views[first_view].depth_params.w;
    float texel_world = (2.0 * d * tan_half) / tile_res;
    float NoL         = max(dot(N, L), 0.0);
    float slope       = clamp(1.0 - NoL, 0.0, 1.0);
    vec3 biased_wp    = wp + N * (texel_world * (1.25 + 2.25 * slope) + 0.0015)
                           + L * (texel_world * 0.35 + 0.0005);

    uint view_idx = first_view;
    if (view_count == 6u) {
        view_idx += t1_select_cube_face(biased_wp - light_pos);
    }
    if (view_idx >= T1_LOCAL_SHADOW_MAX_VIEWS) return 1.0;

    T1LocalShadowViewGpu sv = ls_views[view_idx];
    vec4 lc = sv.view_proj * vec4(biased_wp, 1.0);
    if (lc.w <= 1e-5) return 1.0;
    vec3 proj     = lc.xyz / lc.w;
    vec2 local_uv = proj.xy * 0.5 + 0.5;
    float cur_z   = proj.z;
    if (local_uv.x < 0.0 || local_uv.x > 1.0 || local_uv.y < 0.0 || local_uv.y > 1.0 ||
        cur_z <= 0.0 || cur_z >= 1.0) {
        return 1.0;
    }

    float z_near     = max(sv.depth_params.x, 1e-4);
    float z_far      = max(sv.depth_params.y, z_near + 0.1);
    float inv_atlas  = sv.depth_params.z;
    float half_texel = 0.5 * inv_atlas;
    vec2  tile_min   = sv.atlas_uv_rect.xy + vec2(half_texel);
    vec2  tile_max   = sv.atlas_uv_rect.xy + sv.atlas_uv_rect.zw - vec2(half_texel);
    vec2  base_uv    = clamp(sv.atlas_uv_rect.xy + local_uv * sv.atlas_uv_rect.zw, tile_min, tile_max);
    float z_bias     = 3e-6;
    float z_recv_m   = t1_linearize_stdz(cur_z, z_near, z_far);
    float sd_c       = texture(uLocalShadowAtlas, base_uv).r;
    if (sd_c < cur_z - z_bias) {
        out_thickness_m = max(0.0, z_recv_m - t1_linearize_stdz(sd_c, z_near, z_far));
    }

    if (light_radius > 1e-4) {
        mat2 rot = t1_rot2(rot_rad);
        float z_min_b      = max(z_near, 0.20 * z_recv_m);
        float search_local = (0.5 * light_radius / max(tan_half, 0.1)) *
                             max(z_recv_m - z_near, 0.0) / max(z_recv_m * z_min_b, 1e-4);
        search_local       = clamp(search_local, 2.0 / tile_res, 0.08);
        float search_uv    = search_local * sv.atlas_uv_rect.z;

        float blocker_m_sum = 0.0;
        int   blocker_cnt   = 0;
        if (sd_c < cur_z - z_bias) {
            blocker_m_sum += t1_linearize_stdz(sd_c, z_near, z_far);
            blocker_cnt   += 1;
        }
        for (int i = 0; i < 16; ++i) {
            vec2 suv = clamp(base_uv + (rot * T1_VOGEL16[i]) * search_uv, tile_min, tile_max);
            float sd = texture(uLocalShadowAtlas, suv).r;
            if (sd < cur_z - z_bias) {
                blocker_m_sum += t1_linearize_stdz(sd, z_near, z_far);
                blocker_cnt   += 1;
            }
        }
        if (blocker_cnt == 0) {
            out_thickness_m = 0.0;
            return 1.0;
        }
        float avg_blocker_m = blocker_m_sum / float(blocker_cnt);
        out_thickness_m     = max(0.0, z_recv_m - avg_blocker_m);
        float pen_local     = (0.5 * light_radius / max(tan_half, 0.1)) *
                              out_thickness_m / max(z_recv_m * max(avg_blocker_m, z_near), 1e-4);
        pen_local           = clamp(pen_local, 1.0 / tile_res, 0.08);
        float pen_uv        = pen_local * sv.atlas_uv_rect.z;

        float lit = 0.0;
        for (int i = 0; i < 16; ++i) {
            vec2 suv = clamp(base_uv + (rot * T1_VOGEL16[i]) * pen_uv, tile_min, tile_max);
            float sd = texture(uLocalShadowAtlas, suv).r;
            lit += ((cur_z - z_bias) <= sd) ? 1.0 : 0.0;
        }
        return lit / 16.0;
    }

    float radius = 1.15 * inv_atlas;
    float lit = 0.0;
    for (int i = 0; i < 9; ++i) {
        vec2 suv = clamp(base_uv + T1_CM_POISSON9[i] * radius, tile_min, tile_max);
        float sd = texture(uLocalShadowAtlas, suv).r;
        lit += ((cur_z - z_bias) <= sd) ? 1.0 : 0.0;
    }
    return lit / 9.0;
}

// --- User custom material GLSL source ---
)GLSL";
    oss << desc.glsl_source << "\n\n";
    oss << "const uint kCustomSlotId    = " << slot_id << "u;\n";
    oss << "const bool kCustomUnlit     = " << (is_unlit ? "true" : "false") << ";\n";
    oss << "const bool kCustomAlphaMask = " << (desc.alpha_mask ? "true" : "false") << ";\n";
    oss << "const bool kCustomDoubleSided = " << (desc.double_sided ? "true" : "false") << ";\n";
    oss << R"GLSL(
void main() {
    T1PbrMaterial mat = materials[inMatIdx];
    if (mat.custom_shader_slot != kCustomSlotId) {
        discard;
    }

    if (!gl_FrontFacing && !kCustomDoubleSided && (mat.flags & T1_MAT_FLAG_DOUBLE_SIDED) == 0u) {
        discard;
    }
    vec3 N = normalize(inWorldNrm);
    if (!gl_FrontFacing && (kCustomDoubleSided || (mat.flags & T1_MAT_FLAG_DOUBLE_SIDED) != 0u)) {
        N = -N;
    }

    T1CustomVertexIn vin;
    vin.world_pos     = inWorldPos;
    vin.world_normal  = N;
    vin.world_tangent = inWorldTan;
    float tl = length(inWorldTan.xyz);
    vin.tangent_ws    = (tl > 1e-5) ? (inWorldTan.xyz / tl) : vec3(1.0, 0.0, 0.0);
    vin.uv            = inUv;
    vin.color         = mat.base_color_factor * inInstTint;
    vin.instance_id   = inObjectId;
    vin.material_id   = inMatIdx;
    vin.front_facing  = gl_FrontFacing;

    uint tex_idx = (mat.custom_tex_index != T1_INVALID_INDEX && mat.custom_tex_index < T1_MAX_TEXTURES)
                   ? mat.custom_tex_index : 0u;
    T1CustomUserParams cparams = customParams[inMatIdx];
    T1CustomSurface s = eval_custom_surface(vin, ubo, cparams, uTextures[nonuniformEXT(tex_idx)]);

    if (kCustomAlphaMask && s.alpha < mat.emissive_alpha.a) {
        discard;
    }

    vec3 sn = (length(s.normal) > 1e-5) ? normalize(s.normal) : N;
    bool cast_sh    = ((inInstFlags & T1_INST_FLAG_CAST_SHADOW) != 0u);
    bool recv_sh    = t1_inst_receives_shadow(inInstFlags);
    bool is_terrain = ((inInstFlags & T1_INST_FLAG_IS_TERRAIN) != 0u);

#if T1_CUSTOM_MODE_BSDF
    s.normal = sn;
    s.tangent_ws = (length(s.tangent_ws) > 1e-5) ? normalize(s.tangent_ws) : vin.tangent_ws;
    float rough = clamp(s.roughness, 0.04, 0.98);
    float metal = clamp(s.metallic, 0.0, 1.0);
    float ao    = clamp(s.ao, 0.05, 1.0);

    ivec2 px   = ivec2(gl_FragCoord.xy);
    ivec2 dims = max(ivec2(ubo.dims_counts.xy), ivec2(1));
    vec2  uv   = (vec2(px) + 0.5) / vec2(dims);
    vec3  to_cam    = ubo.cam_pos.xyz - inWorldPos;
    float view_dist = length(to_cam);
    vec3  V         = to_cam / max(view_dist, 1e-5);
    float pcss_rot  = 6.2831853 * fract(52.9829189 * fract(dot(vec2(px), vec2(0.06711056, 0.00583715))));

    vec3 hdr = vec3(0.0);
    if (ubo.sun_dir.w > 1e-6) {
        vec3 Lsun = normalize(ubo.sun_dir.xyz);
        float sun_thick = 0.0;
        float csm_vis = recv_sh ? t1_cm_eval_csm_pcss(inWorldPos, sn, Lsun, view_dist, pcss_rot, sun_thick) : 1.0;
        T1LightSample ls;
        ls.L               = Lsun;
        ls.L_spec          = Lsun;
        ls.radiance        = ubo.sun_color.rgb * ubo.sun_dir.w;
        ls.shadow_vis      = csm_vis;
        ls.thickness_m     = sun_thick;
        ls.source_radius_m = ubo.ambient_sky.w;
        ls.dist_m          = 1000.0;
        ls.is_directional  = 1u;
        hdr += max(eval_custom_bsdf(vin, s, ls, V, ubo, cparams), vec3(0.0));
    }

    if (cluster_dims.w != 0u && ubo.dims_counts.z > 0u) {
        float view_z = -(ubo.view * vec4(inWorldPos, 1.0)).z;
        uint cid  = t1_cluster_index(uv, view_z, cluster_z_params);
        uint lcnt = cluster_counts[cid] & 0x7FFFFFFFu;
        uint base = cid * T1_CLUSTER_MAX_LIGHTS;
        for (uint k = 0u; k < lcnt; ++k) {
            uint li = cluster_indices[base + k];
            T1LightGpu lg = lights[li];
            if (lg.light_type == 0u) {
                vec3 Ld = normalize(-lg.dir_range.xyz);
                T1LightSample ls;
                ls.L               = Ld;
                ls.L_spec          = Ld;
                ls.radiance        = lg.color_intensity.rgb * lg.color_intensity.w;
                ls.shadow_vis      = 1.0;
                ls.thickness_m     = 0.0;
                ls.source_radius_m = 0.0;
                ls.dist_m          = 1000.0;
                ls.is_directional  = 1u;
                hdr += max(eval_custom_bsdf(vin, s, ls, V, ubo, cparams), vec3(0.0));
                continue;
            }
            T1AreaEval ae = t1_eval_area_light(lg, inWorldPos, sn, V, rough);
            if (!ae.valid || ae.att <= 1e-6) continue;
            float thick_m = 0.0;
            float lvis = recv_sh ? t1_cm_eval_local_shadow_pcss(li, inWorldPos, sn, ae.L_diff, ae.d_center,
                                                                 lg.pos_radius.xyz, ae.source_radius, pcss_rot, thick_m) : 1.0;
            T1LightSample ls;
            ls.L               = ae.L_diff;
            ls.L_spec          = ae.L_spec;
            ls.radiance        = lg.color_intensity.rgb * (lg.color_intensity.w * ae.att);
            ls.shadow_vis      = lvis;
            ls.thickness_m     = thick_m;
            ls.source_radius_m = ae.source_radius;
            ls.dist_m          = ae.d_center;
            ls.is_directional  = 0u;
            hdr += max(eval_custom_bsdf(vin, s, ls, V, ubo, cparams), vec3(0.0));
        }
    }

#ifdef T1_HAS_CUSTOM_AMBIENT
    hdr += max(eval_custom_ambient(vin, s, V, ubo, cparams), vec3(0.0));
#else
    float hemi = sn.y * 0.5 + 0.5;
    vec3 amb = mix(ubo.ambient_ground.rgb, ubo.ambient_sky.rgb, hemi) * ubo.sun_color.w * ao;
    hdr += max(s.albedo, vec3(0.0)) * amb * (1.0 - metal);
#endif
    hdr += max(s.emissive, vec3(0.0));

    outAlbedoMetal = vec4(0.0, 0.0, 0.0, 0.0);
    outNormalRough = vec4(sn, rough);
    outEmissiveAo  = vec4(max(hdr, vec3(0.0)),
                          t1_pack_emissive_ao_aux_ex(ao, 0.0, 0.0, 0.0, cast_sh, recv_sh, is_terrain, true));
    outObjectId    = inObjectId;
#else
    if (kCustomUnlit) {
        outAlbedoMetal = vec4(0.0, 0.0, 0.0, 0.0);
        outNormalRough = vec4(sn, 0.5);
        outEmissiveAo  = vec4(max(s.albedo + s.emissive, vec3(0.0)),
                              t1_pack_emissive_ao_aux_ex(1.0, 0.0, 0.0, 0.0, cast_sh, recv_sh, is_terrain, true));
        outObjectId    = inObjectId;
    } else {
        outAlbedoMetal = vec4(max(s.albedo, vec3(0.0)), clamp(s.metallic, 0.0, 1.0));
        outNormalRough = vec4(sn, clamp(s.roughness, 0.04, 0.98));
        outEmissiveAo  = vec4(max(s.emissive, vec3(0.0)),
                              t1_pack_emissive_ao_aux_ex(clamp(s.ao, 0.05, 1.0), clamp(mat.clearcoat, 0.0, 1.0),
                                                         0.0, 0.0, cast_sh, recv_sh, is_terrain, false));
        outObjectId    = inObjectId;
    }
#endif

#ifdef AE_INSPECT
    outInspectPackedId = inDrawIdx + 1u;
    imageAtomicAdd(uInspectOverdraw, ivec2(gl_FragCoord.xy), 1u);
#endif
}
)GLSL";

    const std::string vname = "t1_custom_mat_slot_" + std::to_string(slot_id) + ".frag";
    const ae::shade::CompileResult cr = hot_reloader_->compile_glsl(
        vname, oss.str(), shaderc_fragment_shader, true);
    if (!cr.ok) {
        record_resource_error("Custom material shader GLSL compilation failed: " + cr.error_message, out_error);
        return false;
    }

    const bool do_inspect = inspect_ready_ && inspect_hot_reloader_ && (pl_custom_mat_inspect_ != VK_NULL_HANDLE);
    ae::shade::CompileResult cr_insp{};
    if (do_inspect) {
        cr_insp = inspect_hot_reloader_->compile_glsl(vname, oss.str(), shaderc_fragment_shader, true);
        if (!cr_insp.ok) {
            record_resource_error("Custom material shader GLSL (AE_INSPECT) compilation failed: " + cr_insp.error_message, out_error);
            return false;
        }
    }

    VkDevice vkdev = dev_->device();
    auto make_shader_module = [&](const std::vector<uint32_t>& words) -> VkShaderModule {
        if (words.empty()) return VK_NULL_HANDLE;
        VkShaderModuleCreateInfo ci{};
        ci.sType    = VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO;
        ci.codeSize = words.size() * sizeof(uint32_t);
        ci.pCode    = words.data();
        VkShaderModule sm = VK_NULL_HANDLE;
        if (vkCreateShaderModule(vkdev, &ci, nullptr, &sm) != VK_SUCCESS) return VK_NULL_HANDLE;
        return sm;
    };

    VkShaderModule vs = !cached_raster_vert_spv_.empty()
        ? make_shader_module(cached_raster_vert_spv_)
        : dev_->load_spv_file(cfg_.shader_spv_dir + "/t1_raster.vert.spv");
    VkShaderModule fs = make_shader_module(cr.spirv);
    VkPipeline new_pipe = VK_NULL_HANDLE;
    const bool built_main = build_custom_material_pipeline_from_modules(vs, fs, false, new_pipe);
    if (vs) vkDestroyShaderModule(vkdev, vs, nullptr);
    if (fs) vkDestroyShaderModule(vkdev, fs, nullptr);
    if (!built_main) {
        record_resource_error("Custom material VkPipeline creation failed", out_error);
        return false;
    }

    VkPipeline new_pipe_insp = VK_NULL_HANDLE;
    if (do_inspect) {
        VkShaderModule ivs = !cached_raster_vert_inspect_spv_.empty()
            ? make_shader_module(cached_raster_vert_inspect_spv_)
            : dev_->load_spv_file(cfg_.shader_spv_dir + "/t1_raster_inspect.vert.spv");
        VkShaderModule ifs = make_shader_module(cr_insp.spirv);
        const bool built_insp = build_custom_material_pipeline_from_modules(ivs, ifs, true, new_pipe_insp);
        if (ivs) vkDestroyShaderModule(vkdev, ivs, nullptr);
        if (ifs) vkDestroyShaderModule(vkdev, ifs, nullptr);
        if (!built_insp) {
            vkDestroyPipeline(vkdev, new_pipe, nullptr);
            record_resource_error("Custom material VkPipeline (AE_INSPECT) creation failed", out_error);
            return false;
        }
    }

    vkDeviceWaitIdle(vkdev);
    auto& sl = custom_mat_slots_[slot_id];
    if (sl.pipe)         vkDestroyPipeline(vkdev, sl.pipe, nullptr);
    if (sl.pipe_inspect) vkDestroyPipeline(vkdev, sl.pipe_inspect, nullptr);
    sl.pipe         = new_pipe;
    sl.pipe_inspect = new_pipe_insp;
    sl.mode         = desc.mode;
    sl.blend_mode   = desc.blend_mode;
    sl.alpha_mask   = desc.alpha_mask;
    sl.double_sided = desc.double_sided;
    active_custom_mat_slot_mask_ |= (1u << slot_id);

    for (uint32_t mid = 0u; mid < static_cast<uint32_t>(materials_.size()); ++mid) {
        if (materials_[mid].custom_shader_slot == slot_id) {
            sync_material_gpu(mid);
        }
    }
    return true;
}

void T1Renderer::clear_custom_material_shader(uint32_t slot_id) {
    if (!initialized_ || slot_id == 0u || slot_id > T1_MAX_CUSTOM_MATERIAL_SLOTS) return;
    VkDevice vkdev = dev_->device();
    vkDeviceWaitIdle(vkdev);
    auto& sl = custom_mat_slots_[slot_id];
    if (sl.pipe)         { vkDestroyPipeline(vkdev, sl.pipe, nullptr);         sl.pipe = VK_NULL_HANDLE; }
    if (sl.pipe_inspect) { vkDestroyPipeline(vkdev, sl.pipe_inspect, nullptr); sl.pipe_inspect = VK_NULL_HANDLE; }
    sl.blend_mode = T1BlendMode::Opaque;
    active_custom_mat_slot_mask_ &= ~(1u << slot_id);

    for (uint32_t mid = 0u; mid < static_cast<uint32_t>(materials_.size()); ++mid) {
        if (materials_[mid].custom_shader_slot == slot_id) {
            sync_material_gpu(mid);
        }
    }
}

bool T1Renderer::has_custom_material_shader(uint32_t slot_id) const noexcept {
    if (!initialized_ || slot_id == 0u || slot_id > T1_MAX_CUSTOM_MATERIAL_SLOTS) return false;
    return (active_custom_mat_slot_mask_ & (1u << slot_id)) != 0u;
}

bool T1Renderer::set_custom_fullscreen_pass(const T1CustomFullscreenPassDesc& desc,
                                            std::string* out_error) {
    if (!initialized_ || !dev_ || !dev_->device()) {
        record_resource_error("set_custom_fullscreen_pass: renderer not initialized", out_error);
        return false;
    }
    if (desc.glsl_source.empty()) {
        record_resource_error("set_custom_fullscreen_pass: empty glsl_source", out_error);
        return false;
    }

    const std::string inc_dir = resolve_shader_include_dir("");
    if (!hot_reloader_) {
        if (!inc_dir.empty()) shader_src_dir_ = inc_dir;
        ae::shade::ShaderCompileConfig scfg{};
        scfg.opt_profile        = ae::shade::ShaderOptProfile::Performance;
        scfg.vulkan_env_version = shaderc_env_version_vulkan_1_3;
        scfg.spirv_version      = shaderc_spirv_version_1_6;
        hot_reloader_ = std::make_unique<ae::shade::ShaderHotReloader>(inc_dir, scfg);
        if (inspect_ready_) {
            scfg.macros["AE_INSPECT"] = "1";
            inspect_hot_reloader_ = std::make_unique<ae::shade::ShaderHotReloader>(inc_dir, scfg);
        }
    }

    std::ostringstream oss;
    oss << "#version 460\n";
    oss << "#extension GL_GOOGLE_include_directive : require\n";
    oss << "#include \"t1_common.glsl\"\n";
    oss << "#define T1GpuLight T1LightGpu\n";
    oss << R"GLSL(
layout(local_size_x = 8, local_size_y = 8) in;

struct T1CustomUserParams {
    vec4 user_params[16];
};

struct T1FullscreenContext {
    vec2  uv;
    uvec2 pixel;
    uvec2 dims;
    uint  local_shadow_view_count;
    uint  light_count;
};

layout(set = 0, binding = 0) uniform FrameBlock {
    T1FrameUbo ubo;
};
layout(std430, set = 0, binding = 1) readonly buffer CustomFsParamBuf {
    T1CustomUserParams user_params;
};
layout(std430, set = 0, binding = 2) readonly buffer LocalShadowTableBuf {
    uvec4                 ls_header;
    uint                  ls_light_map[T1_MAX_LIGHTS];
    T1LocalShadowLightGpu ls_lights[T1_LOCAL_SHADOW_MAX_LIGHTS];
    T1LocalShadowViewGpu  local_shadow_views[T1_LOCAL_SHADOW_MAX_VIEWS];
};
layout(std430, set = 0, binding = 3) readonly buffer LightBuf {
    T1LightGpu lights[];
};
layout(set = 0, binding = 4) uniform sampler2D      source_color;
layout(set = 0, binding = 5) uniform sampler2D      depth_tex;
layout(set = 0, binding = 6) uniform sampler2D      local_shadow_atlas;
layout(set = 0, binding = 7) uniform sampler2DArray sun_shadow_tex;
layout(rgba8, set = 0, binding = 8) writeonly uniform image2D uOutColor;

// --- User custom full-screen pass GLSL source ---
)GLSL";
    oss << desc.glsl_source << "\n\n";
    oss << "const bool kCustomFsPreTonemapHdr = "
        << (desc.stage == T1CustomFullscreenStage::PreTonemapHdr ? "true" : "false") << ";\n";
    if (desc.use_extended_context) {
        oss << R"GLSL(
void main() {
    ivec2 px   = ivec2(gl_GlobalInvocationID.xy);
    ivec2 dims = imageSize(uOutColor);
    if (px.x >= dims.x || px.y >= dims.y) return;
    vec2 uv = (vec2(px) + 0.5) / vec2(dims);
    T1FullscreenContext ctx;
    ctx.uv                      = uv;
    ctx.pixel                   = uvec2(px);
    ctx.dims                    = uvec2(dims);
    ctx.local_shadow_view_count = ls_header.x;
    ctx.light_count             = ubo.dims_counts.z;
    vec4 res = eval_custom_fullscreen_ex(ctx, ubo, user_params);
    if (kCustomFsPreTonemapHdr) {
        float exposure = max(ubo.post_params.x, 0.01);
        vec3 ldr = t1_linear_to_srgb(t1_aces_tonemap(max(res.rgb, vec3(0.0)) * exposure));
        imageStore(uOutColor, px, vec4(ldr, 1.0));
    } else {
        imageStore(uOutColor, px, vec4(clamp(res.rgb, vec3(0.0), vec3(1.0)), 1.0));
    }
}
)GLSL";
    } else {
        oss << R"GLSL(
void main() {
    ivec2 px   = ivec2(gl_GlobalInvocationID.xy);
    ivec2 dims = imageSize(uOutColor);
    if (px.x >= dims.x || px.y >= dims.y) return;
    vec2 uv = (vec2(px) + 0.5) / vec2(dims);
    vec4 res = eval_custom_fullscreen(uv, source_color, depth_tex, ubo, user_params);
    if (kCustomFsPreTonemapHdr) {
        float exposure = max(ubo.post_params.x, 0.01);
        vec3 ldr = t1_linear_to_srgb(t1_aces_tonemap(max(res.rgb, vec3(0.0)) * exposure));
        imageStore(uOutColor, px, vec4(ldr, 1.0));
    } else {
        imageStore(uOutColor, px, vec4(clamp(res.rgb, vec3(0.0), vec3(1.0)), 1.0));
    }
}
)GLSL";
    }

    const ae::shade::CompileResult cr = hot_reloader_->compile_glsl(
        "t1_custom_fullscreen.comp", oss.str(), shaderc_compute_shader, true);
    if (!cr.ok) {
        record_resource_error("Custom fullscreen pass GLSL compilation failed: " + cr.error_message, out_error);
        return false;
    }
    if (!ensure_custom_fs_targets(out_error)) {
        return false;
    }

    VkDevice vkdev = dev_->device();
    VkShaderModuleCreateInfo smci{};
    smci.sType    = VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO;
    smci.codeSize = cr.spirv.size() * sizeof(uint32_t);
    smci.pCode    = cr.spirv.data();
    VkShaderModule sm = VK_NULL_HANDLE;
    if (vkCreateShaderModule(vkdev, &smci, nullptr, &sm) != VK_SUCCESS) {
        record_resource_error("Custom fullscreen vkCreateShaderModule failed", out_error);
        return false;
    }

    VkComputePipelineCreateInfo ci{};
    ci.sType        = VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO;
    ci.stage.sType  = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
    ci.stage.stage  = VK_SHADER_STAGE_COMPUTE_BIT;
    ci.stage.module = sm;
    ci.stage.pName  = "main";
    ci.layout       = pl_custom_fs_;
    VkPipeline new_pipe = VK_NULL_HANDLE;
    const VkResult vr = vkCreateComputePipelines(vkdev, dev_->pipe_cache(), 1, &ci, nullptr, &new_pipe);
    vkDestroyShaderModule(vkdev, sm, nullptr);
    if (vr != VK_SUCCESS || new_pipe == VK_NULL_HANDLE) {
        record_resource_error("Custom fullscreen vkCreateComputePipelines failed", out_error);
        return false;
    }

    vkDeviceWaitIdle(vkdev);
    if (pipe_custom_fs_) vkDestroyPipeline(vkdev, pipe_custom_fs_, nullptr);
    pipe_custom_fs_     = new_pipe;
    custom_fs_stage_    = desc.stage;
    custom_fs_extended_ = desc.use_extended_context;
    custom_fs_active_   = true;
    return true;
}

void T1Renderer::clear_custom_fullscreen_pass() {
    if (!initialized_) return;
    VkDevice vkdev = dev_->device();
    vkDeviceWaitIdle(vkdev);
    if (pipe_custom_fs_) {
        vkDestroyPipeline(vkdev, pipe_custom_fs_, nullptr);
        pipe_custom_fs_ = VK_NULL_HANDLE;
    }
    custom_fs_active_   = false;
    custom_fs_extended_ = false;
}

bool T1Renderer::has_custom_fullscreen_pass() const noexcept {
    return initialized_ && custom_fs_active_ && (pipe_custom_fs_ != VK_NULL_HANDLE);
}

void T1Renderer::cmd_record_custom_material_pass(VkCommandBuffer cmd, uint32_t ring_s,
                                                 uint32_t active_n, uint32_t mesh_cnt,
                                                 bool inspect_active) {
    if (active_custom_mat_slot_mask_ == 0u || active_n == 0u || mesh_cnt == 0u) return;
    const auto& fb = frame_bufs_[ring_s];
    VkBuffer vbo_handle = dev_->get_buffer(unified_vbo_).buf;
    VkBuffer ibo_handle = dev_->get_buffer(unified_ibo_).buf;
    VkDeviceSize zero_off = 0;

    VkRenderPassBeginInfo rpbi{};
    rpbi.sType             = VK_STRUCTURE_TYPE_RENDER_PASS_BEGIN_INFO;
    rpbi.renderPass        = inspect_active ? rp_gbuf_inspect_load_ : rp_gbuf_load_;
    rpbi.framebuffer       = inspect_active ? fb_gbuf_inspect_      : fb_gbuf_;
    rpbi.renderArea.extent = {cfg_.width, cfg_.height};
    vkCmdBeginRenderPass(cmd, &rpbi, VK_SUBPASS_CONTENTS_INLINE);

    const VkViewport full_vp{0.0f, 0.0f, static_cast<float>(cfg_.width), static_cast<float>(cfg_.height), 0.0f, 1.0f};
    const VkRect2D   full_sc{{0, 0}, {cfg_.width, cfg_.height}};
    vkCmdSetViewport(cmd, 0, 1, &full_vp);
    vkCmdSetScissor(cmd, 0, 1, &full_sc);
    vkCmdBindVertexBuffers(cmd, 0, 1, &vbo_handle, &zero_off);
    vkCmdBindIndexBuffer(cmd, ibo_handle, 0, VK_INDEX_TYPE_UINT32);

    if (inspect_active) {
        VkDescriptorSet sets[3] = {ds_raster_[ring_s], ds_custom_mat_[ring_s], ds_inspect_frag_};
        vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, pl_custom_mat_inspect_, 0, 3, sets, 0, nullptr);
    } else {
        VkDescriptorSet sets[2] = {ds_raster_[ring_s], ds_custom_mat_[ring_s]};
        vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, pl_custom_mat_, 0, 2, sets, 0, nullptr);
    }

    for (uint32_t s = 1u; s <= T1_MAX_CUSTOM_MATERIAL_SLOTS; ++s) {
        if ((active_custom_mat_slot_mask_ & (1u << s)) == 0u) continue;
        const auto& sl = custom_mat_slots_[s];
        VkPipeline p = inspect_active ? sl.pipe_inspect : sl.pipe;
        if (p == VK_NULL_HANDLE) continue;
        vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, p);
        if (dev_->draw_indirect_count_enabled()) {
            dev_->pfn_cmd_draw_indexed_indirect_count()(
                cmd, dev_->get_buffer(fb.indirect_main).buf, 0,
                dev_->get_buffer(fb.cull_control).buf, 0,
                mesh_cnt, sizeof(VkDrawIndexedIndirectCommand));
        } else {
            vkCmdDrawIndexedIndirect(cmd, dev_->get_buffer(fb.indirect_main).buf, 0,
                                     mesh_cnt, sizeof(VkDrawIndexedIndirectCommand));
        }
    }

    vkCmdEndRenderPass(cmd);
}

void T1Renderer::cmd_record_custom_fullscreen_pass(VkCommandBuffer cmd, uint32_t ring_s,
                                                   bool use_t3, uint32_t t3_phase) {
    if (!custom_fs_active_ || pipe_custom_fs_ == VK_NULL_HANDLE) return;

    VkDescriptorSet fs_set = VK_NULL_HANDLE;
    if (custom_fs_stage_ == T1CustomFullscreenStage::PostTonemapBeforeUi) {
        // Copy rt_color_out_ (GENERAL) -> rt_custom_fs_ldr_ (SHADER_READ_ONLY_OPTIMAL)
        T1VulkanDevice::cmd_transition_image(
            cmd, dev_->get_texture(rt_color_out_).img,
            VK_IMAGE_LAYOUT_GENERAL, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
            VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT,
            VK_ACCESS_SHADER_WRITE_BIT, VK_ACCESS_TRANSFER_READ_BIT);
        T1VulkanDevice::cmd_transition_image(
            cmd, dev_->get_texture(rt_custom_fs_ldr_).img,
            VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
            VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT,
            0, VK_ACCESS_TRANSFER_WRITE_BIT);

        VkImageCopy cpy{};
        cpy.srcSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1};
        cpy.dstSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1};
        cpy.extent         = {out_w_, out_h_, 1};
        vkCmdCopyImage(cmd,
                       dev_->get_texture(rt_color_out_).img, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
                       dev_->get_texture(rt_custom_fs_ldr_).img, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
                       1, &cpy);

        T1VulkanDevice::cmd_transition_image(
            cmd, dev_->get_texture(rt_custom_fs_ldr_).img,
            VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
            VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
            VK_ACCESS_TRANSFER_WRITE_BIT, VK_ACCESS_SHADER_READ_BIT);
        T1VulkanDevice::cmd_transition_image(
            cmd, dev_->get_texture(rt_color_out_).img,
            VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, VK_IMAGE_LAYOUT_GENERAL,
            VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
            VK_ACCESS_TRANSFER_READ_BIT, VK_ACCESS_SHADER_WRITE_BIT);
        fs_set = ds_custom_fs_ldr_[ring_s];
    } else {
        // PreTonemapHdr: T1/T2 reads rt_custom_fs_hdr_, T3 reads rt_taa_hist_[t3_phase] (already SHADER_READ_ONLY_OPTIMAL)
        if (!use_t3) {
            T1VulkanDevice::cmd_transition_image(
                cmd, dev_->get_texture(rt_custom_fs_hdr_).img,
                VK_IMAGE_LAYOUT_GENERAL, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
                VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                VK_ACCESS_SHADER_WRITE_BIT, VK_ACCESS_SHADER_READ_BIT);
            fs_set = ds_custom_fs_hdr_[ring_s];
        } else {
            fs_set = ds_custom_fs_t3_hdr_[t3_phase & 1u][ring_s];
        }
        T1VulkanDevice::cmd_transition_image(
            cmd, dev_->get_texture(rt_color_out_).img,
            VK_IMAGE_LAYOUT_GENERAL, VK_IMAGE_LAYOUT_GENERAL,
            VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
            VK_ACCESS_SHADER_WRITE_BIT, VK_ACCESS_SHADER_WRITE_BIT);
    }

    vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pipe_custom_fs_);
    vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pl_custom_fs_, 0, 1, &fs_set, 0, nullptr);
    vkCmdDispatch(cmd, (out_w_ + 7u) / 8u, (out_h_ + 7u) / 8u, 1u);

    if (custom_fs_stage_ == T1CustomFullscreenStage::PreTonemapHdr && !use_t3 && rt_custom_fs_hdr_) {
        T1VulkanDevice::cmd_transition_image(
            cmd, dev_->get_texture(rt_custom_fs_hdr_).img,
            VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL, VK_IMAGE_LAYOUT_GENERAL,
            VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
            VK_ACCESS_SHADER_READ_BIT, VK_ACCESS_SHADER_WRITE_BIT);
    }
}

// =========================================================================
// Lazy T1/T2 Forward Translucent (AlphaBlend & WeightedOit) + AA (FXAA/TAA)
// =========================================================================
bool T1Renderer::ensure_t1_trans_resources(bool need_wboit) {
    if (!dev_ || !dev_->device()) return false;
    VkDevice vkdev = dev_->device();
    const uint32_t ring_n = dev_->frames_in_flight();
    const bool use_uab = dev_->bindless_update_after_bind_enabled();

    if (t1_aux_desc_pool_ == VK_NULL_HANDLE) {
        VkDescriptorPoolSize sizes[] = {
            {VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER,         ring_n * 4u},
            {VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,         ring_n * 8u},
            {VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, ring_n * (max_bindless_textures_ + 8u) + 16u},
            {VK_DESCRIPTOR_TYPE_STORAGE_IMAGE,          16u},
        };
        VkDescriptorPoolCreateInfo dpci{};
        dpci.sType         = VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO;
        dpci.flags         = use_uab ? VkDescriptorPoolCreateFlags(VK_DESCRIPTOR_POOL_CREATE_UPDATE_AFTER_BIND_BIT) : 0u;
        dpci.maxSets       = ring_n + 8u;
        dpci.poolSizeCount = static_cast<uint32_t>(std::size(sizes));
        dpci.pPoolSizes    = sizes;
        if (vkCreateDescriptorPool(vkdev, &dpci, nullptr, &t1_aux_desc_pool_) != VK_SUCCESS) {
            return false;
        }
    }

    auto spv = [&](const char* name) { return cfg_.shader_spv_dir + "/" + name + ".spv"; };

    if (!t1_trans_ready_) {
        std::vector<VkDescriptorSetLayoutBinding> b = {
            {0, VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER,         1,                      VK_SHADER_STAGE_VERTEX_BIT | VK_SHADER_STAGE_FRAGMENT_BIT, nullptr},
            {1, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,         1,                      VK_SHADER_STAGE_VERTEX_BIT,   nullptr},
            {2, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,         1,                      VK_SHADER_STAGE_FRAGMENT_BIT, nullptr},
            {3, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, max_bindless_textures_, VK_SHADER_STAGE_FRAGMENT_BIT, nullptr},
            {4, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,         1,                      VK_SHADER_STAGE_VERTEX_BIT,   nullptr},
            {5, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,         1,                      VK_SHADER_STAGE_FRAGMENT_BIT, nullptr},
            {6, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,         1,                      VK_SHADER_STAGE_FRAGMENT_BIT, nullptr},
            {7, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 1,                      VK_SHADER_STAGE_FRAGMENT_BIT, nullptr},
            {8, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,         1,                      VK_SHADER_STAGE_FRAGMENT_BIT, nullptr},
            {9, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 1,                      VK_SHADER_STAGE_FRAGMENT_BIT, nullptr},
        };
        VkDescriptorSetLayoutCreateInfo dci{};
        dci.sType        = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO;
        dci.bindingCount = static_cast<uint32_t>(b.size());
        dci.pBindings    = b.data();
        std::vector<VkDescriptorBindingFlags> bflags;
        VkDescriptorSetLayoutBindingFlagsCreateInfo bfci{};
        if (use_uab) {
            dci.flags = VK_DESCRIPTOR_SET_LAYOUT_CREATE_UPDATE_AFTER_BIND_POOL_BIT;
            bflags.assign(b.size(), 0u);
            VkDescriptorBindingFlags f = VK_DESCRIPTOR_BINDING_PARTIALLY_BOUND_BIT |
                                         VK_DESCRIPTOR_BINDING_UPDATE_AFTER_BIND_BIT;
            if (dev_->bindless_update_unused_while_pending_enabled()) {
                f |= VK_DESCRIPTOR_BINDING_UPDATE_UNUSED_WHILE_PENDING_BIT;
            }
            bflags[3] = f;
            bfci.sType         = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_BINDING_FLAGS_CREATE_INFO;
            bfci.bindingCount  = static_cast<uint32_t>(bflags.size());
            bfci.pBindingFlags = bflags.data();
            dci.pNext          = &bfci;
        }
        if (vkCreateDescriptorSetLayout(vkdev, &dci, nullptr, &dsl_t1_trans_) != VK_SUCCESS) return false;

        VkPipelineLayoutCreateInfo plci{};
        plci.sType          = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO;
        plci.setLayoutCount = 1u;
        plci.pSetLayouts    = &dsl_t1_trans_;
        if (vkCreatePipelineLayout(vkdev, &plci, nullptr, &pl_t1_trans_) != VK_SUCCESS) return false;

        ds_t1_trans_.resize(ring_n, VK_NULL_HANDLE);
        std::vector<VkDescriptorSetLayout> layouts(ring_n, dsl_t1_trans_);
        VkDescriptorSetAllocateInfo ai{};
        ai.sType              = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO;
        ai.descriptorPool     = t1_aux_desc_pool_;
        ai.descriptorSetCount = ring_n;
        ai.pSetLayouts        = layouts.data();
        if (vkAllocateDescriptorSets(vkdev, &ai, ds_t1_trans_.data()) != VK_SUCCESS) return false;

        const auto& def_white = dev_->get_texture(default_white_tex_);
        const uint32_t desc_cnt = use_uab ? std::max<uint32_t>(1u, static_cast<uint32_t>(mat_textures_.size()))
                                          : max_bindless_textures_;
        std::vector<VkDescriptorImageInfo> mat_imgs(desc_cnt);
        for (uint32_t ti = 0u; ti < desc_cnt; ++ti) {
            mat_imgs[ti].sampler     = dev_->linear_sampler();
            mat_imgs[ti].imageView   = (ti < mat_textures_.size() && ti < mat_texture_alive_.size() &&
                                        mat_texture_alive_[ti] && mat_textures_[ti])
                ? dev_->get_texture(mat_textures_[ti]).view : def_white.view;
            mat_imgs[ti].imageLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
        }
        VkDescriptorBufferInfo b_sxf{dev_->get_buffer(scene_xforms_).buf, 0, VK_WHOLE_SIZE};
        VkDescriptorBufferInfo b_smet{dev_->get_buffer(scene_metas_).buf, 0, VK_WHOLE_SIZE};
        VkDescriptorBufferInfo b_mat{dev_->get_buffer(material_buf_).buf, 0, VK_WHOLE_SIZE};
        VkDescriptorImageInfo  im_csm{dev_->shadow_sampler(), dev_->get_texture(rt_csm_depth_).view, VK_IMAGE_LAYOUT_DEPTH_STENCIL_READ_ONLY_OPTIMAL};
        VkDescriptorImageInfo  im_lsa{dev_->shadow_sampler(), dev_->get_texture(rt_local_shadow_atlas_).view, VK_IMAGE_LAYOUT_DEPTH_STENCIL_READ_ONLY_OPTIMAL};

        for (uint32_t s = 0u; s < ring_n; ++s) {
            const auto& fb = frame_bufs_[s];
            VkDescriptorBufferInfo b_ubo{dev_->get_buffer(fb.ubo).buf, 0, sizeof(T1FrameUbo)};
            VkDescriptorBufferInfo b_lgt{dev_->get_buffer(fb.lights).buf, 0, VK_WHOLE_SIZE};
            VkDescriptorBufferInfo b_cl{dev_->get_buffer(fb.cluster_grid).buf, 0, VK_WHOLE_SIZE};
            VkDescriptorBufferInfo b_ls{dev_->get_buffer(fb.local_shadow_table).buf, 0, VK_WHOLE_SIZE};
            VkWriteDescriptorSet w[10]{};
            w[0] = {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, ds_t1_trans_[s], 0, 0, 1, VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, nullptr, &b_ubo, nullptr};
            w[1] = {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, ds_t1_trans_[s], 1, 0, 1, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, nullptr, &b_sxf, nullptr};
            w[2] = {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, ds_t1_trans_[s], 2, 0, 1, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, nullptr, &b_mat, nullptr};
            w[3] = {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, ds_t1_trans_[s], 3, 0, desc_cnt, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, mat_imgs.data(), nullptr, nullptr};
            w[4] = {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, ds_t1_trans_[s], 4, 0, 1, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, nullptr, &b_smet, nullptr};
            w[5] = {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, ds_t1_trans_[s], 5, 0, 1, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, nullptr, &b_lgt, nullptr};
            w[6] = {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, ds_t1_trans_[s], 6, 0, 1, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, nullptr, &b_cl, nullptr};
            w[7] = {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, ds_t1_trans_[s], 7, 0, 1, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, &im_csm, nullptr, nullptr};
            w[8] = {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, ds_t1_trans_[s], 8, 0, 1, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, nullptr, &b_ls, nullptr};
            w[9] = {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, ds_t1_trans_[s], 9, 0, 1, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, &im_lsa, nullptr, nullptr};
            vkUpdateDescriptorSets(vkdev, 10u, w, 0u, nullptr);
        }

        // AlphaBlend render pass: LOAD rt_color_out_ + read-only rt_depth_
        VkAttachmentDescription atts[2]{};
        atts[0].format         = VK_FORMAT_R8G8B8A8_UNORM;
        atts[0].samples        = VK_SAMPLE_COUNT_1_BIT;
        atts[0].loadOp         = VK_ATTACHMENT_LOAD_OP_LOAD;
        atts[0].storeOp        = VK_ATTACHMENT_STORE_OP_STORE;
        atts[0].stencilLoadOp  = VK_ATTACHMENT_LOAD_OP_DONT_CARE;
        atts[0].stencilStoreOp = VK_ATTACHMENT_STORE_OP_DONT_CARE;
        atts[0].initialLayout  = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL;
        atts[0].finalLayout    = VK_IMAGE_LAYOUT_GENERAL;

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
        sp.colorAttachmentCount    = 1u;
        sp.pColorAttachments       = &cref;
        sp.pDepthStencilAttachment = &dref;

        VkRenderPassCreateInfo rpci{};
        rpci.sType           = VK_STRUCTURE_TYPE_RENDER_PASS_CREATE_INFO;
        rpci.attachmentCount = 2u;
        rpci.pAttachments    = atts;
        rpci.subpassCount    = 1u;
        rpci.pSubpasses      = &sp;
        if (vkCreateRenderPass(vkdev, &rpci, nullptr, &rp_t1_trans_alpha_) != VK_SUCCESS) return false;

        VkImageView views[2] = {dev_->get_texture(rt_color_out_).view, dev_->get_texture(rt_depth_).view};
        VkFramebufferCreateInfo fbci{};
        fbci.sType           = VK_STRUCTURE_TYPE_FRAMEBUFFER_CREATE_INFO;
        fbci.renderPass      = rp_t1_trans_alpha_;
        fbci.attachmentCount = 2u;
        fbci.pAttachments    = views;
        fbci.width           = cfg_.width;
        fbci.height          = cfg_.height;
        fbci.layers          = 1u;
        if (vkCreateFramebuffer(vkdev, &fbci, nullptr, &fb_t1_trans_alpha_) != VK_SUCCESS) return false;

        VkShaderModule vs = dev_->load_spv_file(spv("t1_translucent.vert"));
        VkShaderModule fs = dev_->load_spv_file(spv("t1_translucent.frag"));
        if (!vs || !fs) {
            if (vs) vkDestroyShaderModule(vkdev, vs, nullptr);
            if (fs) vkDestroyShaderModule(vkdev, fs, nullptr);
            return false;
        }
        VkPipelineShaderStageCreateInfo stages[2]{};
        stages[0] = {VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO, nullptr, 0, VK_SHADER_STAGE_VERTEX_BIT, vs, "main", nullptr};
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
        VkPipelineVertexInputStateCreateInfo vi{VK_STRUCTURE_TYPE_PIPELINE_VERTEX_INPUT_STATE_CREATE_INFO, nullptr, 0, 1, &vbind, 7, vattrs};
        VkPipelineInputAssemblyStateCreateInfo ia{VK_STRUCTURE_TYPE_PIPELINE_INPUT_ASSEMBLY_STATE_CREATE_INFO, nullptr, 0, VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST, VK_FALSE};
        VkViewport vp{0.0f, 0.0f, static_cast<float>(cfg_.width), static_cast<float>(cfg_.height), 0.0f, 1.0f};
        VkRect2D   sc{{0, 0}, {cfg_.width, cfg_.height}};
        VkPipelineViewportStateCreateInfo vps{VK_STRUCTURE_TYPE_PIPELINE_VIEWPORT_STATE_CREATE_INFO, nullptr, 0, 1, &vp, 1, &sc};
        VkPipelineRasterizationStateCreateInfo rs{};
        rs.sType       = VK_STRUCTURE_TYPE_PIPELINE_RASTERIZATION_STATE_CREATE_INFO;
        rs.polygonMode = VK_POLYGON_MODE_FILL;
        rs.cullMode    = VK_CULL_MODE_NONE;
        rs.frontFace   = VK_FRONT_FACE_COUNTER_CLOCKWISE;
        rs.lineWidth   = 1.0f;
        VkPipelineMultisampleStateCreateInfo ms{VK_STRUCTURE_TYPE_PIPELINE_MULTISAMPLE_STATE_CREATE_INFO, nullptr, 0, VK_SAMPLE_COUNT_1_BIT, VK_FALSE, 0.0f, nullptr, VK_FALSE, VK_FALSE};
        VkPipelineDepthStencilStateCreateInfo ds{};
        ds.sType            = VK_STRUCTURE_TYPE_PIPELINE_DEPTH_STENCIL_STATE_CREATE_INFO;
        ds.depthTestEnable  = VK_TRUE;
        ds.depthWriteEnable = VK_FALSE;
        ds.depthCompareOp   = VK_COMPARE_OP_GREATER_OR_EQUAL;
        VkPipelineColorBlendAttachmentState cba{};
        cba.blendEnable         = VK_TRUE;
        cba.srcColorBlendFactor = VK_BLEND_FACTOR_SRC_ALPHA;
        cba.dstColorBlendFactor = VK_BLEND_FACTOR_ONE_MINUS_SRC_ALPHA;
        cba.colorBlendOp        = VK_BLEND_OP_ADD;
        cba.srcAlphaBlendFactor = VK_BLEND_FACTOR_ONE;
        cba.dstAlphaBlendFactor = VK_BLEND_FACTOR_ONE_MINUS_SRC_ALPHA;
        cba.alphaBlendOp        = VK_BLEND_OP_ADD;
        cba.colorWriteMask      = VK_COLOR_COMPONENT_R_BIT | VK_COLOR_COMPONENT_G_BIT | VK_COLOR_COMPONENT_B_BIT | VK_COLOR_COMPONENT_A_BIT;
        VkPipelineColorBlendStateCreateInfo cb{VK_STRUCTURE_TYPE_PIPELINE_COLOR_BLEND_STATE_CREATE_INFO, nullptr, 0, VK_FALSE, VK_LOGIC_OP_COPY, 1, &cba, {0,0,0,0}};

        VkGraphicsPipelineCreateInfo gpci{};
        gpci.sType               = VK_STRUCTURE_TYPE_GRAPHICS_PIPELINE_CREATE_INFO;
        gpci.stageCount          = 2u;
        gpci.pStages             = stages;
        gpci.pVertexInputState   = &vi;
        gpci.pInputAssemblyState = &ia;
        gpci.pViewportState      = &vps;
        gpci.pRasterizationState = &rs;
        gpci.pMultisampleState   = &ms;
        gpci.pDepthStencilState  = &ds;
        gpci.pColorBlendState    = &cb;
        gpci.layout              = pl_t1_trans_;
        gpci.renderPass          = rp_t1_trans_alpha_;
        const VkResult r = vkCreateGraphicsPipelines(vkdev, dev_->pipe_cache(), 1u, &gpci, nullptr, &pipe_t1_trans_alpha_);
        vkDestroyShaderModule(vkdev, vs, nullptr);
        vkDestroyShaderModule(vkdev, fs, nullptr);
        if (r != VK_SUCCESS) return false;
        t1_trans_ready_ = true;
    }

    if (need_wboit && !t1_wboit_ready_) {
        rt_wboit_accum_ = dev_->create_texture({"t1_wboit_accum", Format::RGBA16Float, cfg_.width, cfg_.height, 1, 1,
            TextureUsage::ColorTarget | TextureUsage::Sampled, MemoryHint::DeviceLocal}, 1, 1);
        rt_wboit_reveal_ = dev_->create_texture({"t1_wboit_reveal", Format::R16Float, cfg_.width, cfg_.height, 1, 1,
            TextureUsage::ColorTarget | TextureUsage::Sampled, MemoryHint::DeviceLocal}, 1, 1);

        VkAttachmentDescription atts[3]{};
        atts[0].format         = VK_FORMAT_R16G16B16A16_SFLOAT;
        atts[0].samples        = VK_SAMPLE_COUNT_1_BIT;
        atts[0].loadOp         = VK_ATTACHMENT_LOAD_OP_CLEAR;
        atts[0].storeOp        = VK_ATTACHMENT_STORE_OP_STORE;
        atts[0].initialLayout  = VK_IMAGE_LAYOUT_UNDEFINED;
        atts[0].finalLayout    = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;

        atts[1].format         = VK_FORMAT_R16_SFLOAT;
        atts[1].samples        = VK_SAMPLE_COUNT_1_BIT;
        atts[1].loadOp         = VK_ATTACHMENT_LOAD_OP_CLEAR;
        atts[1].storeOp        = VK_ATTACHMENT_STORE_OP_STORE;
        atts[1].initialLayout  = VK_IMAGE_LAYOUT_UNDEFINED;
        atts[1].finalLayout    = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;

        atts[2].format         = VK_FORMAT_D32_SFLOAT;
        atts[2].samples        = VK_SAMPLE_COUNT_1_BIT;
        atts[2].loadOp         = VK_ATTACHMENT_LOAD_OP_LOAD;
        atts[2].storeOp        = VK_ATTACHMENT_STORE_OP_STORE;
        atts[2].initialLayout  = VK_IMAGE_LAYOUT_DEPTH_STENCIL_READ_ONLY_OPTIMAL;
        atts[2].finalLayout    = VK_IMAGE_LAYOUT_DEPTH_STENCIL_READ_ONLY_OPTIMAL;

        VkAttachmentReference crefs[2] = {
            {0, VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL},
            {1, VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL},
        };
        VkAttachmentReference dref{2, VK_IMAGE_LAYOUT_DEPTH_STENCIL_READ_ONLY_OPTIMAL};
        VkSubpassDescription sp{};
        sp.pipelineBindPoint       = VK_PIPELINE_BIND_POINT_GRAPHICS;
        sp.colorAttachmentCount    = 2u;
        sp.pColorAttachments       = crefs;
        sp.pDepthStencilAttachment = &dref;

        VkRenderPassCreateInfo rpci{};
        rpci.sType           = VK_STRUCTURE_TYPE_RENDER_PASS_CREATE_INFO;
        rpci.attachmentCount = 3u;
        rpci.pAttachments    = atts;
        rpci.subpassCount    = 1u;
        rpci.pSubpasses      = &sp;
        if (vkCreateRenderPass(vkdev, &rpci, nullptr, &rp_t1_trans_wboit_) != VK_SUCCESS) return false;

        VkImageView views[3] = {
            dev_->get_texture(rt_wboit_accum_).view,
            dev_->get_texture(rt_wboit_reveal_).view,
            dev_->get_texture(rt_depth_).view
        };
        VkFramebufferCreateInfo fbci{};
        fbci.sType           = VK_STRUCTURE_TYPE_FRAMEBUFFER_CREATE_INFO;
        fbci.renderPass      = rp_t1_trans_wboit_;
        fbci.attachmentCount = 3u;
        fbci.pAttachments    = views;
        fbci.width           = cfg_.width;
        fbci.height          = cfg_.height;
        fbci.layers          = 1u;
        if (vkCreateFramebuffer(vkdev, &fbci, nullptr, &fb_t1_trans_wboit_) != VK_SUCCESS) return false;

        VkShaderModule vs = dev_->load_spv_file(spv("t1_translucent.vert"));
        VkShaderModule fs = dev_->load_spv_file(spv("t1_translucent_wboit.frag"));
        if (!vs || !fs) {
            if (vs) vkDestroyShaderModule(vkdev, vs, nullptr);
            if (fs) vkDestroyShaderModule(vkdev, fs, nullptr);
            return false;
        }
        VkPipelineShaderStageCreateInfo stages[2]{};
        stages[0] = {VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO, nullptr, 0, VK_SHADER_STAGE_VERTEX_BIT, vs, "main", nullptr};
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
        VkPipelineVertexInputStateCreateInfo vi{VK_STRUCTURE_TYPE_PIPELINE_VERTEX_INPUT_STATE_CREATE_INFO, nullptr, 0, 1, &vbind, 7, vattrs};
        VkPipelineInputAssemblyStateCreateInfo ia{VK_STRUCTURE_TYPE_PIPELINE_INPUT_ASSEMBLY_STATE_CREATE_INFO, nullptr, 0, VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST, VK_FALSE};
        VkViewport vp{0.0f, 0.0f, static_cast<float>(cfg_.width), static_cast<float>(cfg_.height), 0.0f, 1.0f};
        VkRect2D   sc{{0, 0}, {cfg_.width, cfg_.height}};
        VkPipelineViewportStateCreateInfo vps{VK_STRUCTURE_TYPE_PIPELINE_VIEWPORT_STATE_CREATE_INFO, nullptr, 0, 1, &vp, 1, &sc};
        VkPipelineRasterizationStateCreateInfo rs{};
        rs.sType       = VK_STRUCTURE_TYPE_PIPELINE_RASTERIZATION_STATE_CREATE_INFO;
        rs.polygonMode = VK_POLYGON_MODE_FILL;
        rs.cullMode    = VK_CULL_MODE_NONE;
        rs.frontFace   = VK_FRONT_FACE_COUNTER_CLOCKWISE;
        rs.lineWidth   = 1.0f;
        VkPipelineMultisampleStateCreateInfo ms{VK_STRUCTURE_TYPE_PIPELINE_MULTISAMPLE_STATE_CREATE_INFO, nullptr, 0, VK_SAMPLE_COUNT_1_BIT, VK_FALSE, 0.0f, nullptr, VK_FALSE, VK_FALSE};
        VkPipelineDepthStencilStateCreateInfo ds{};
        ds.sType            = VK_STRUCTURE_TYPE_PIPELINE_DEPTH_STENCIL_STATE_CREATE_INFO;
        ds.depthTestEnable  = VK_TRUE;
        ds.depthWriteEnable = VK_FALSE;
        ds.depthCompareOp   = VK_COMPARE_OP_GREATER_OR_EQUAL;

        VkPipelineColorBlendAttachmentState cbas[2]{};
        // accum: additive ONE + ONE
        cbas[0].blendEnable         = VK_TRUE;
        cbas[0].srcColorBlendFactor = VK_BLEND_FACTOR_ONE;
        cbas[0].dstColorBlendFactor = VK_BLEND_FACTOR_ONE;
        cbas[0].colorBlendOp        = VK_BLEND_OP_ADD;
        cbas[0].srcAlphaBlendFactor = VK_BLEND_FACTOR_ONE;
        cbas[0].dstAlphaBlendFactor = VK_BLEND_FACTOR_ONE;
        cbas[0].alphaBlendOp        = VK_BLEND_OP_ADD;
        cbas[0].colorWriteMask      = VK_COLOR_COMPONENT_R_BIT | VK_COLOR_COMPONENT_G_BIT | VK_COLOR_COMPONENT_B_BIT | VK_COLOR_COMPONENT_A_BIT;
        // reveal: multiplicative ZERO + ONE_MINUS_SRC_COLOR (starts cleared to 1.0)
        cbas[1].blendEnable         = VK_TRUE;
        cbas[1].srcColorBlendFactor = VK_BLEND_FACTOR_ZERO;
        cbas[1].dstColorBlendFactor = VK_BLEND_FACTOR_ONE_MINUS_SRC_COLOR;
        cbas[1].colorBlendOp        = VK_BLEND_OP_ADD;
        cbas[1].srcAlphaBlendFactor = VK_BLEND_FACTOR_ZERO;
        cbas[1].dstAlphaBlendFactor = VK_BLEND_FACTOR_ONE_MINUS_SRC_ALPHA;
        cbas[1].alphaBlendOp        = VK_BLEND_OP_ADD;
        cbas[1].colorWriteMask      = VK_COLOR_COMPONENT_R_BIT;

        VkPipelineColorBlendStateCreateInfo cb{VK_STRUCTURE_TYPE_PIPELINE_COLOR_BLEND_STATE_CREATE_INFO, nullptr, 0, VK_FALSE, VK_LOGIC_OP_COPY, 2, cbas, {0,0,0,0}};

        VkGraphicsPipelineCreateInfo gpci{};
        gpci.sType               = VK_STRUCTURE_TYPE_GRAPHICS_PIPELINE_CREATE_INFO;
        gpci.stageCount          = 2u;
        gpci.pStages             = stages;
        gpci.pVertexInputState   = &vi;
        gpci.pInputAssemblyState = &ia;
        gpci.pViewportState      = &vps;
        gpci.pRasterizationState = &rs;
        gpci.pMultisampleState   = &ms;
        gpci.pDepthStencilState  = &ds;
        gpci.pColorBlendState    = &cb;
        gpci.layout              = pl_t1_trans_;
        gpci.renderPass          = rp_t1_trans_wboit_;
        const VkResult r = vkCreateGraphicsPipelines(vkdev, dev_->pipe_cache(), 1u, &gpci, nullptr, &pipe_t1_trans_wboit_);
        vkDestroyShaderModule(vkdev, vs, nullptr);
        vkDestroyShaderModule(vkdev, fs, nullptr);
        if (r != VK_SUCCESS) return false;

        // WBOIT resolve compute pass
        VkDescriptorSetLayoutBinding rb[3] = {
            {0, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
            {1, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
            {2, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE,          1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
        };
        VkDescriptorSetLayoutCreateInfo rdci{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO, nullptr, 0, 3, rb};
        if (vkCreateDescriptorSetLayout(vkdev, &rdci, nullptr, &dsl_wboit_resolve_) != VK_SUCCESS) return false;
        VkPipelineLayoutCreateInfo rplci{VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO, nullptr, 0, 1, &dsl_wboit_resolve_, 0, nullptr};
        if (vkCreatePipelineLayout(vkdev, &rplci, nullptr, &pl_wboit_resolve_) != VK_SUCCESS) return false;
        VkDescriptorSetAllocateInfo rai{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO, nullptr, t1_aux_desc_pool_, 1, &dsl_wboit_resolve_};
        if (vkAllocateDescriptorSets(vkdev, &rai, &ds_wboit_resolve_) != VK_SUCCESS) return false;

        VkDescriptorImageInfo i_acc{dev_->nearest_sampler(), dev_->get_texture(rt_wboit_accum_).view, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL};
        VkDescriptorImageInfo i_rev{dev_->nearest_sampler(), dev_->get_texture(rt_wboit_reveal_).view, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL};
        VkDescriptorImageInfo i_col{VK_NULL_HANDLE, dev_->get_texture(rt_color_out_).view, VK_IMAGE_LAYOUT_GENERAL};
        VkWriteDescriptorSet rw[3]{};
        rw[0] = {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, ds_wboit_resolve_, 0, 0, 1, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, &i_acc, nullptr, nullptr};
        rw[1] = {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, ds_wboit_resolve_, 1, 0, 1, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, &i_rev, nullptr, nullptr};
        rw[2] = {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, ds_wboit_resolve_, 2, 0, 1, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE,          &i_col, nullptr, nullptr};
        vkUpdateDescriptorSets(vkdev, 3u, rw, 0u, nullptr);

        VkShaderModule cs = dev_->load_spv_file(spv("t1_wboit_resolve.comp"));
        if (!cs) return false;
        VkComputePipelineCreateInfo cci{};
        cci.sType        = VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO;
        cci.stage        = {VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO, nullptr, 0, VK_SHADER_STAGE_COMPUTE_BIT, cs, "main", nullptr};
        cci.layout       = pl_wboit_resolve_;
        const VkResult cr = vkCreateComputePipelines(vkdev, dev_->pipe_cache(), 1u, &cci, nullptr, &pipe_wboit_resolve_);
        vkDestroyShaderModule(vkdev, cs, nullptr);
        if (cr != VK_SUCCESS) return false;
        t1_wboit_ready_ = true;
    }

    return true;
}

bool T1Renderer::ensure_t1_aa_resources() {
    if (t1_aa_ready_) return true;
    if (!dev_ || !dev_->device()) return false;
    VkDevice vkdev = dev_->device();
    const uint32_t ring_n = dev_->frames_in_flight();
    const bool use_uab = dev_->bindless_update_after_bind_enabled();

    if (t1_aux_desc_pool_ == VK_NULL_HANDLE) {
        VkDescriptorPoolSize sizes[] = {
            {VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER,         ring_n * 4u},
            {VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,         ring_n * 8u},
            {VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, ring_n * (max_bindless_textures_ + 8u) + 16u},
            {VK_DESCRIPTOR_TYPE_STORAGE_IMAGE,          16u},
        };
        VkDescriptorPoolCreateInfo dpci{};
        dpci.sType         = VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO;
        dpci.flags         = use_uab ? VkDescriptorPoolCreateFlags(VK_DESCRIPTOR_POOL_CREATE_UPDATE_AFTER_BIND_BIT) : 0u;
        dpci.maxSets       = ring_n + 8u;
        dpci.poolSizeCount = static_cast<uint32_t>(std::size(sizes));
        dpci.pPoolSizes    = sizes;
        if (vkCreateDescriptorPool(vkdev, &dpci, nullptr, &t1_aux_desc_pool_) != VK_SUCCESS) return false;
    }

    rt_aa_scratch_ = dev_->create_texture({"t1_aa_scratch", Format::RGBA8Unorm, out_w_, out_h_, 1, 1,
        TextureUsage::Sampled | TextureUsage::TransferDst, MemoryHint::DeviceLocal}, 1, 1);
    for (int i = 0; i < 2; ++i) {
        rt_t1_taa_hist_[i] = dev_->create_texture({i == 0 ? "t1_taa_hist_0" : "t1_taa_hist_1",
            Format::RGBA8Unorm, out_w_, out_h_, 1, 1,
            TextureUsage::Storage | TextureUsage::Sampled | TextureUsage::TransferDst, MemoryHint::DeviceLocal}, 1, 1);
    }
    {
        VkCommandBuffer scmd = dev_->begin_setup_cmd();
        VkClearColorValue zero{};
        VkImageSubresourceRange rng{VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1};
        for (int i = 0; i < 2; ++i) {
            VkImage img = dev_->get_texture(rt_t1_taa_hist_[i]).img;
            T1VulkanDevice::cmd_transition_image(scmd, img,
                VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
                VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT,
                0, VK_ACCESS_TRANSFER_WRITE_BIT);
            vkCmdClearColorImage(scmd, img, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, &zero, 1u, &rng);
            T1VulkanDevice::cmd_transition_image(scmd, img,
                VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
                VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                VK_ACCESS_TRANSFER_WRITE_BIT, VK_ACCESS_SHADER_READ_BIT);
        }
        dev_->end_setup_cmd(scmd);
    }

    auto spv = [&](const char* name) { return cfg_.shader_spv_dir + "/" + name + ".spv"; };

    // FXAA
    {
        VkDescriptorSetLayoutBinding fb[2] = {
            {0, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
            {1, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE,          1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
        };
        VkDescriptorSetLayoutCreateInfo dci{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO, nullptr, 0, 2, fb};
        if (vkCreateDescriptorSetLayout(vkdev, &dci, nullptr, &dsl_fxaa_) != VK_SUCCESS) return false;
        VkPipelineLayoutCreateInfo plci{VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO, nullptr, 0, 1, &dsl_fxaa_, 0, nullptr};
        if (vkCreatePipelineLayout(vkdev, &plci, nullptr, &pl_fxaa_) != VK_SUCCESS) return false;
        VkDescriptorSetAllocateInfo ai{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO, nullptr, t1_aux_desc_pool_, 1, &dsl_fxaa_};
        if (vkAllocateDescriptorSets(vkdev, &ai, &ds_fxaa_) != VK_SUCCESS) return false;

        VkDescriptorImageInfo i_in {dev_->clamp_linear_sampler(), dev_->get_texture(rt_aa_scratch_).view, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL};
        VkDescriptorImageInfo i_out{VK_NULL_HANDLE, dev_->get_texture(rt_color_out_).view, VK_IMAGE_LAYOUT_GENERAL};
        VkWriteDescriptorSet w[2]{};
        w[0] = {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, ds_fxaa_, 0, 0, 1, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, &i_in, nullptr, nullptr};
        w[1] = {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, ds_fxaa_, 1, 0, 1, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE,          &i_out, nullptr, nullptr};
        vkUpdateDescriptorSets(vkdev, 2u, w, 0u, nullptr);

        VkShaderModule cs = dev_->load_spv_file(spv("t1_fxaa.comp"));
        if (!cs) return false;
        VkComputePipelineCreateInfo cci{};
        cci.sType  = VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO;
        cci.stage  = {VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO, nullptr, 0, VK_SHADER_STAGE_COMPUTE_BIT, cs, "main", nullptr};
        cci.layout = pl_fxaa_;
        const VkResult r = vkCreateComputePipelines(vkdev, dev_->pipe_cache(), 1u, &cci, nullptr, &pipe_fxaa_);
        vkDestroyShaderModule(vkdev, cs, nullptr);
        if (r != VK_SUCCESS) return false;
    }

    // T1/T2 TAA resolve
    {
        VkDescriptorSetLayoutBinding tb[5] = {
            {0, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
            {1, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
            {2, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
            {3, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE,          1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
            {4, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE,          1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
        };
        VkDescriptorSetLayoutCreateInfo dci{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO, nullptr, 0, 5, tb};
        if (vkCreateDescriptorSetLayout(vkdev, &dci, nullptr, &dsl_t1_taa_) != VK_SUCCESS) return false;
        VkPushConstantRange pcr{VK_SHADER_STAGE_COMPUTE_BIT, 0u, 80u};
        VkPipelineLayoutCreateInfo plci{VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO, nullptr, 0, 1, &dsl_t1_taa_, 1, &pcr};
        if (vkCreatePipelineLayout(vkdev, &plci, nullptr, &pl_t1_taa_) != VK_SUCCESS) return false;
        VkDescriptorSetLayout layouts[2] = {dsl_t1_taa_, dsl_t1_taa_};
        VkDescriptorSetAllocateInfo ai{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO, nullptr, t1_aux_desc_pool_, 2, layouts};
        if (vkAllocateDescriptorSets(vkdev, &ai, ds_t1_taa_) != VK_SUCCESS) return false;

        VkDescriptorImageInfo i_cur{dev_->nearest_sampler(), dev_->get_texture(rt_aa_scratch_).view, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL};
        VkDescriptorImageInfo i_dep{dev_->nearest_sampler(), dev_->get_texture(rt_depth_).view,      VK_IMAGE_LAYOUT_DEPTH_STENCIL_READ_ONLY_OPTIMAL};
        VkDescriptorImageInfo i_out{VK_NULL_HANDLE,          dev_->get_texture(rt_color_out_).view,  VK_IMAGE_LAYOUT_GENERAL};
        for (int p = 0; p < 2; ++p) {
            VkDescriptorImageInfo i_prv{dev_->clamp_linear_sampler(), dev_->get_texture(rt_t1_taa_hist_[1 - p]).view, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL};
            VkDescriptorImageInfo i_dst{VK_NULL_HANDLE,               dev_->get_texture(rt_t1_taa_hist_[p]).view,     VK_IMAGE_LAYOUT_GENERAL};
            VkWriteDescriptorSet w[5]{};
            w[0] = {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, ds_t1_taa_[p], 0, 0, 1, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, &i_cur, nullptr, nullptr};
            w[1] = {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, ds_t1_taa_[p], 1, 0, 1, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, &i_prv, nullptr, nullptr};
            w[2] = {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, ds_t1_taa_[p], 2, 0, 1, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, &i_dep, nullptr, nullptr};
            w[3] = {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, ds_t1_taa_[p], 3, 0, 1, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE,          &i_dst, nullptr, nullptr};
            w[4] = {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, ds_t1_taa_[p], 4, 0, 1, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE,          &i_out, nullptr, nullptr};
            vkUpdateDescriptorSets(vkdev, 5u, w, 0u, nullptr);
        }

        VkShaderModule cs = dev_->load_spv_file(spv("t1_taa_resolve.comp"));
        if (!cs) return false;
        VkComputePipelineCreateInfo cci{};
        cci.sType  = VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO;
        cci.stage  = {VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO, nullptr, 0, VK_SHADER_STAGE_COMPUTE_BIT, cs, "main", nullptr};
        cci.layout = pl_t1_taa_;
        const VkResult r = vkCreateComputePipelines(vkdev, dev_->pipe_cache(), 1u, &cci, nullptr, &pipe_t1_taa_);
        vkDestroyShaderModule(vkdev, cs, nullptr);
        if (r != VK_SUCCESS) return false;
    }

    t1_aa_ready_ = true;
    return true;
}

void T1Renderer::shutdown_t1_aux_resources() {
    if (!dev_ || !dev_->device()) return;
    VkDevice vkdev = dev_->device();
    auto dp  = [&](VkPipeline& p) { if (p) { vkDestroyPipeline(vkdev, p, nullptr); p = VK_NULL_HANDLE; } };
    auto dpl = [&](VkPipelineLayout& l) { if (l) { vkDestroyPipelineLayout(vkdev, l, nullptr); l = VK_NULL_HANDLE; } };
    auto dd  = [&](VkDescriptorSetLayout& d) { if (d) { vkDestroyDescriptorSetLayout(vkdev, d, nullptr); d = VK_NULL_HANDLE; } };
    auto dt  = [&](TextureHandle& h) { if (h) { dev_->destroy_texture(h); h = {}; } };

    dp(pipe_t1_taa_);
    dp(pipe_fxaa_);
    dp(pipe_wboit_resolve_);
    dp(pipe_t1_trans_wboit_);
    dp(pipe_t1_trans_alpha_);

    dpl(pl_t1_taa_);
    dpl(pl_fxaa_);
    dpl(pl_wboit_resolve_);
    dpl(pl_t1_trans_);

    dd(dsl_t1_taa_);
    dd(dsl_fxaa_);
    dd(dsl_wboit_resolve_);
    dd(dsl_t1_trans_);

    if (fb_t1_trans_wboit_) { vkDestroyFramebuffer(vkdev, fb_t1_trans_wboit_, nullptr); fb_t1_trans_wboit_ = VK_NULL_HANDLE; }
    if (rp_t1_trans_wboit_) { vkDestroyRenderPass(vkdev, rp_t1_trans_wboit_, nullptr);  rp_t1_trans_wboit_ = VK_NULL_HANDLE; }
    if (fb_t1_trans_alpha_) { vkDestroyFramebuffer(vkdev, fb_t1_trans_alpha_, nullptr); fb_t1_trans_alpha_ = VK_NULL_HANDLE; }
    if (rp_t1_trans_alpha_) { vkDestroyRenderPass(vkdev, rp_t1_trans_alpha_, nullptr);  rp_t1_trans_alpha_ = VK_NULL_HANDLE; }
    if (t1_aux_desc_pool_)  { vkDestroyDescriptorPool(vkdev, t1_aux_desc_pool_, nullptr); t1_aux_desc_pool_ = VK_NULL_HANDLE; }

    dt(rt_wboit_accum_);
    dt(rt_wboit_reveal_);
    dt(rt_aa_scratch_);
    dt(rt_t1_taa_hist_[0]);
    dt(rt_t1_taa_hist_[1]);

    ds_t1_trans_.clear();
    ds_wboit_resolve_ = VK_NULL_HANDLE;
    ds_fxaa_          = VK_NULL_HANDLE;
    ds_t1_taa_[0]     = VK_NULL_HANDLE;
    ds_t1_taa_[1]     = VK_NULL_HANDLE;
    t1_trans_ready_   = false;
    t1_wboit_ready_   = false;
    t1_aa_ready_      = false;
    t1_taa_hist_valid_ = false;
}

void T1Renderer::cmd_record_t1_translucent(VkCommandBuffer cmd, uint32_t ring_s) {
    const bool has_alpha = !scratch_t1_trans_alpha_.empty();
    const bool has_wboit = !scratch_t1_trans_wboit_.empty();
    if (!has_alpha && !has_wboit) return;
    if (!ensure_t1_trans_resources(has_wboit)) return;

    VkBuffer vbo_handle = dev_->get_buffer(unified_vbo_).buf;
    VkBuffer ibo_handle = dev_->get_buffer(unified_ibo_).buf;
    VkDeviceSize zero_off = 0u;

    if (has_alpha) {
        T1VulkanDevice::cmd_transition_image(
            cmd, dev_->get_texture(rt_color_out_).img,
            VK_IMAGE_LAYOUT_GENERAL, VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
            VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT,
            VK_ACCESS_SHADER_WRITE_BIT, VK_ACCESS_COLOR_ATTACHMENT_READ_BIT | VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT);

        VkRenderPassBeginInfo rpbi{};
        rpbi.sType             = VK_STRUCTURE_TYPE_RENDER_PASS_BEGIN_INFO;
        rpbi.renderPass        = rp_t1_trans_alpha_;
        rpbi.framebuffer       = fb_t1_trans_alpha_;
        rpbi.renderArea.extent = {cfg_.width, cfg_.height};
        vkCmdBeginRenderPass(cmd, &rpbi, VK_SUBPASS_CONTENTS_INLINE);
        vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, pipe_t1_trans_alpha_);
        vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, pl_t1_trans_, 0, 1, &ds_t1_trans_[ring_s], 0, nullptr);
        vkCmdBindVertexBuffers(cmd, 0, 1, &vbo_handle, &zero_off);
        vkCmdBindIndexBuffer(cmd, ibo_handle, 0, VK_INDEX_TYPE_UINT32);
        for (const auto& item : scratch_t1_trans_alpha_) {
            vkCmdDrawIndexed(cmd, item.index_count, 1u, item.index_offset, item.vertex_offset, item.slot_index);
        }
        vkCmdEndRenderPass(cmd);
    }

    if (has_wboit) {
        VkClearValue cvs[3]{};
        cvs[0].color = {{0.0f, 0.0f, 0.0f, 0.0f}};
        cvs[1].color = {{1.0f, 0.0f, 0.0f, 0.0f}};
        VkRenderPassBeginInfo rpbi{};
        rpbi.sType             = VK_STRUCTURE_TYPE_RENDER_PASS_BEGIN_INFO;
        rpbi.renderPass        = rp_t1_trans_wboit_;
        rpbi.framebuffer       = fb_t1_trans_wboit_;
        rpbi.renderArea.extent = {cfg_.width, cfg_.height};
        rpbi.clearValueCount   = 2u;
        rpbi.pClearValues      = cvs;
        vkCmdBeginRenderPass(cmd, &rpbi, VK_SUBPASS_CONTENTS_INLINE);
        vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, pipe_t1_trans_wboit_);
        vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, pl_t1_trans_, 0, 1, &ds_t1_trans_[ring_s], 0, nullptr);
        vkCmdBindVertexBuffers(cmd, 0, 1, &vbo_handle, &zero_off);
        vkCmdBindIndexBuffer(cmd, ibo_handle, 0, VK_INDEX_TYPE_UINT32);
        for (const auto& item : scratch_t1_trans_wboit_) {
            vkCmdDrawIndexed(cmd, item.index_count, 1u, item.index_offset, item.vertex_offset, item.slot_index);
        }
        vkCmdEndRenderPass(cmd);

        T1VulkanDevice::cmd_memory_barrier(
            cmd,
            VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT | VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
            VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
            VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT | VK_ACCESS_SHADER_WRITE_BIT,
            VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT);
        vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pipe_wboit_resolve_);
        vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pl_wboit_resolve_, 0, 1, &ds_wboit_resolve_, 0, nullptr);
        vkCmdDispatch(cmd, (cfg_.width + 7u) / 8u, (cfg_.height + 7u) / 8u, 1u);
    }
}

void T1Renderer::cmd_record_t1_aa(VkCommandBuffer cmd, const float unjit_inv_vp[16]) {
    if (aa_mode_ == T1AaMode::None) return;
    if (!ensure_t1_aa_resources()) return;

    // Copy rt_color_out_ (GENERAL) -> rt_aa_scratch_ (SHADER_READ_ONLY_OPTIMAL)
    T1VulkanDevice::cmd_transition_image(
        cmd, dev_->get_texture(rt_color_out_).img,
        VK_IMAGE_LAYOUT_GENERAL, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
        VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT,
        VK_PIPELINE_STAGE_TRANSFER_BIT,
        VK_ACCESS_SHADER_WRITE_BIT | VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT,
        VK_ACCESS_TRANSFER_READ_BIT);
    T1VulkanDevice::cmd_transition_image(
        cmd, dev_->get_texture(rt_aa_scratch_).img,
        VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
        VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT,
        0, VK_ACCESS_TRANSFER_WRITE_BIT);
    VkImageCopy cpy{};
    cpy.srcSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1};
    cpy.dstSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1};
    cpy.extent         = {out_w_, out_h_, 1};
    vkCmdCopyImage(cmd,
                   dev_->get_texture(rt_color_out_).img, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
                   dev_->get_texture(rt_aa_scratch_).img, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
                   1u, &cpy);
    T1VulkanDevice::cmd_transition_image(
        cmd, dev_->get_texture(rt_aa_scratch_).img,
        VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
        VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
        VK_ACCESS_TRANSFER_WRITE_BIT, VK_ACCESS_SHADER_READ_BIT);
    T1VulkanDevice::cmd_transition_image(
        cmd, dev_->get_texture(rt_color_out_).img,
        VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, VK_IMAGE_LAYOUT_GENERAL,
        VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
        VK_ACCESS_TRANSFER_READ_BIT, VK_ACCESS_SHADER_WRITE_BIT);

    if (aa_mode_ == T1AaMode::Fxaa) {
        vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pipe_fxaa_);
        vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pl_fxaa_, 0, 1, &ds_fxaa_, 0, nullptr);
        vkCmdDispatch(cmd, (out_w_ + 7u) / 8u, (out_h_ + 7u) / 8u, 1u);
    } else if (aa_mode_ == T1AaMode::Taa) {
        const uint32_t p = static_cast<uint32_t>(temporal_frame_idx_ & 1u);
        T1VulkanDevice::cmd_transition_image(
            cmd, dev_->get_texture(rt_t1_taa_hist_[p]).img,
            VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL, VK_IMAGE_LAYOUT_GENERAL,
            VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
            VK_ACCESS_SHADER_READ_BIT, VK_ACCESS_SHADER_WRITE_BIT);

        struct TaaPc {
            float reproj[16];
            float params[4];
        } pc{};
        Mat4 prev_vp_m{};
        Mat4 curr_inv_m{};
        std::memcpy(prev_vp_m.m,  prev_unjittered_vp_, sizeof(float) * 16);
        std::memcpy(curr_inv_m.m, unjit_inv_vp,        sizeof(float) * 16);
        const Mat4 reproj = mat4_mul(prev_vp_m, curr_inv_m);
        std::memcpy(pc.reproj, reproj.m, sizeof(float) * 16);
        pc.params[0] = 0.12f;
        pc.params[1] = (t1_taa_hist_valid_ && !temporal_reset_pending_) ? 1.0f : 0.0f;
        pc.params[2] = static_cast<float>(out_w_);
        pc.params[3] = static_cast<float>(out_h_);

        vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pipe_t1_taa_);
        vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pl_t1_taa_, 0, 1, &ds_t1_taa_[p], 0, nullptr);
        vkCmdPushConstants(cmd, pl_t1_taa_, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(pc), &pc);
        vkCmdDispatch(cmd, (out_w_ + 7u) / 8u, (out_h_ + 7u) / 8u, 1u);

        T1VulkanDevice::cmd_transition_image(
            cmd, dev_->get_texture(rt_t1_taa_hist_[p]).img,
            VK_IMAGE_LAYOUT_GENERAL, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
            VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
            VK_ACCESS_SHADER_WRITE_BIT, VK_ACCESS_SHADER_READ_BIT);
        t1_taa_hist_valid_ = true;
    }
}

} // namespace ae::gfx
