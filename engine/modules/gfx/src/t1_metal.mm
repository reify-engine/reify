// engine/modules/gfx/src/t1_metal.mm — Native Objective-C++20 Apple Silicon Metal T1 Renderer
// Zero ray tracing, zero mesh shaders, pure indexed raster + Metal compute + TBDR Memoryless G-Buffer.

#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#import <QuartzCore/QuartzCore.h>

#include "ae/gfx/t1_metal.hpp"

#include <mach/mach.h>
#include <mach/task_info.h>
#include <openssl/evp.h>
#include <png.h>
#include <time.h>

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <iomanip>
#include <mutex>
#include <sstream>
#include <stdexcept>
#include <utility>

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

// Metal Y-up Reversed-Z perspective (NDC Y=+1 -> top row py=0, Z in [0,1]: Near=1, Far=0)
Mat4 mat4_perspective_mtl_revz(float fov_y_rad, float aspect, float zn, float zf,
                               float jitter_ndc_x = 0.0f, float jitter_ndc_y = 0.0f) {
    const float f = 1.0f / std::tan(fov_y_rad * 0.5f);
    Mat4 r{};
    r.m[0]  = f / aspect;
    r.m[5]  = f;
    // Column 2 multiplies z_view; since w_clip = -z_view, setting m[8] = -jx shifts x_ndc by +jx
    r.m[8]  = -jitter_ndc_x;
    r.m[9]  = -jitter_ndc_y;
    r.m[10] = zn / (zf - zn);
    r.m[11] = -1.0f;
    r.m[14] = (zn * zf) / (zf - zn);
    return r;
}

// Metal Y-up Reversed-Z orthographic (NDC Y=+1 -> top row py=0, Z in [0,1]: Near=1, Far=0)
Mat4 mat4_ortho_mtl_revz(float l, float r, float b, float t, float zn, float zf,
                         float jitter_ndc_x = 0.0f, float jitter_ndc_y = 0.0f) {
    Mat4 m{};
    m.m[0]  = 2.0f / (r - l);
    m.m[5]  = 2.0f / (t - b);
    m.m[10] = 1.0f / (zf - zn);
    m.m[12] = -(r + l) / (r - l) + jitter_ndc_x;
    m.m[13] = -(t + b) / (t - b) + jitter_ndc_y;
    m.m[14] = zf / (zf - zn);
    m.m[15] = 1.0f;
    return m;
}

float halton_seq_mtl(uint32_t idx, uint32_t base) noexcept {
    float f = 1.0f;
    float r = 0.0f;
    while (idx > 0u) {
        f /= static_cast<float>(base);
        r += f * static_cast<float>(idx % base);
        idx /= base;
    }
    return r;
}

void compute_camera_matrices_mtl_jittered(const AeFrameCameraV3& cam,
                                          const T1CameraProjection& proj,
                                          float jitter_ndc_x, float jitter_ndc_y,
                                          float out_view[16], float out_proj[16],
                                          float out_vp[16], float out_inv_vp[16]) {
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
        P = mat4_ortho_mtl_revz(-half_w, half_w, -half_h, half_h, zn, zf, jitter_ndc_x, jitter_ndc_y);
    } else {
        P = mat4_perspective_mtl_revz(fov_rad, aspect, zn, zf, jitter_ndc_x, jitter_ndc_y);
    }
    const Mat4 VP = mat4_mul(P, V);

    std::memcpy(out_view, V.m,  sizeof(float) * 16);
    std::memcpy(out_proj, P.m,  sizeof(float) * 16);
    std::memcpy(out_vp,   VP.m, sizeof(float) * 16);
    invert_mat4_f64(VP.m, out_inv_vp);
}

struct alignas(16) T1TaaUboHost {
    float curr_unjit_vp[16];
    float curr_unjit_inv_vp[16];
    float prev_unjit_vp[16];
    float params[4];
};
static_assert(sizeof(T1TaaUboHost) == 208);

struct T1MetalPassTimings {
    double cull_ms        = 0.0;
    double skin_ms        = 0.0;
    double cluster_ms     = 0.0;
    double ui_bin_ms      = 0.0;
    double csm_ms         = 0.0;
    double raster_ms      = 0.0;
    double shade_ms       = 0.0;
    double translucent_ms = 0.0;
    double post_aa_ms     = 0.0;
    double ui_ms          = 0.0;
    double copy_ms        = 0.0;
};

// Metal Y-up standard [0,1] perspective matrix for Local Light Shadow Atlas (Near=0, Far=1)
Mat4 mat4_perspective_mtl_stdz(float fov_y_rad, float aspect, float zn, float zf) {
    const float f = 1.0f / std::tan(fov_y_rad * 0.5f);
    const float inv_d = 1.0f / std::max(zf - zn, 1e-4f);
    Mat4 r{};
    r.m[0]  = f / std::max(aspect, 1e-4f);
    r.m[5]  = f; // Metal Y-up clip space
    r.m[10] = -zf * inv_d;
    r.m[11] = -1.0f;
    r.m[14] = -(zf * zn) * inv_d;
    r.m[15] = 0.0f;
    return r;
}

bool sphere_in_frustum_cpu(const float planes[6][4], const Vec3& c, float r) noexcept {
    for (int i = 0; i < 6; ++i) {
        const float d = planes[i][0] * c.x + planes[i][1] * c.y + planes[i][2] * c.z + planes[i][3];
        if (d < -r) return false;
    }
    return true;
}

// Metal Y-up standard [0,1] orthographic matrix for CSM shadow maps (Near=0, Far=1)
Mat4 mat4_ortho_mtl(float l, float r, float b, float t, float zn, float zf) {
    Mat4 m{};
    m.m[0]  =  2.0f / (r - l);
    m.m[5]  =  2.0f / (t - b);
    m.m[10] = -1.0f / (zf - zn);
    m.m[12] = -(r + l) / (r - l);
    m.m[13] = -(t + b) / (t - b);
    m.m[14] = -zn / (zf - zn);
    m.m[15] =  1.0f;
    return m;
}

Vec3 mat4_transform_pt(const Mat4& m, Vec3 p) {
    const float x = m.m[0]*p.x + m.m[4]*p.y + m.m[8]*p.z  + m.m[12];
    const float y = m.m[1]*p.x + m.m[5]*p.y + m.m[9]*p.z  + m.m[13];
    const float z = m.m[2]*p.x + m.m[6]*p.y + m.m[10]*p.z + m.m[14];
    const float w = m.m[3]*p.x + m.m[7]*p.y + m.m[11]*p.z + m.m[15];
    const float inv_w = (std::fabs(w) > 1e-8f) ? (1.0f / w) : 1.0f;
    return {x * inv_w, y * inv_w, z * inv_w};
}

struct alignas(16) T1SkinPushConst {
    uint32_t vertex_count;
    uint32_t bone_count;
    uint32_t bind_offset;
    uint32_t bone_offset;
    uint32_t out_vertex_offset;
    uint32_t pad0;
    uint32_t pad1;
    uint32_t pad2;
};
static_assert(sizeof(T1SkinPushConst) == 32);

struct alignas(16) MtlIndirectDrawSlotHost {
    uint32_t indexCount;
    uint32_t instanceCount;
    uint32_t indexStart;
    int32_t  baseVertex;
    uint32_t baseInstance;
    uint32_t pad0;
    uint32_t pad1;
    uint32_t pad2;
};
static_assert(sizeof(MtlIndirectDrawSlotHost) == 32);

struct alignas(16) SceneDeltaPcHost {
    uint32_t mode;
    uint32_t count;
    uint32_t has_metas;
    uint32_t total_instances;
    uint32_t has_prev_xforms;
    uint32_t pad0;
    uint32_t pad1;
    uint32_t pad2;
};

struct alignas(16) ClusterPcHost {
    float    z_near;
    float    z_far;
    uint32_t light_count;
    uint32_t enabled;
};

struct alignas(16) UiBinPcHost {
    uint32_t tiles_x;
    uint32_t tiles_y;
    uint32_t ui_cmd_count;
    uint32_t pad0;
};

struct ClusterGridHostHeader {
    float    cluster_z_params[4];
    uint32_t cluster_dims[4];
    uint32_t cluster_counts[T1_CLUSTER_COUNT];
    uint32_t cluster_indices[T1_CLUSTER_COUNT * T1_CLUSTER_MAX_LIGHTS];
};

static inline uint16_t f32_to_f16_bits(float f) noexcept {
    uint32_t u = 0u;
    std::memcpy(&u, &f, sizeof(u));
    const uint32_t sign = (u >> 16u) & 0x8000u;
    const int32_t  exp  = static_cast<int32_t>((u >> 23u) & 0xFFu) - 127;
    const uint32_t mant = u & 0x007FFFFFu;
    if (exp == 128) {
        return static_cast<uint16_t>(sign | 0x7C00u | (mant ? 0x0200u : 0u));
    }
    if (exp > 15) return static_cast<uint16_t>(sign | 0x7C00u);
    if (exp < -14) return static_cast<uint16_t>(sign);
    return static_cast<uint16_t>(sign | (static_cast<uint32_t>(exp + 15) << 10u) | (mant >> 13u));
}

static inline void unpack_octn_cpu(uint32_t packed, float out_n[3]) noexcept {
    const float ox = (static_cast<float>(packed & 0xFFFu) / 4095.0f) * 2.0f - 1.0f;
    const float oy = (static_cast<float>((packed >> 12u) & 0xFFFu) / 4095.0f) * 2.0f - 1.0f;
    float vx = ox;
    float vy = oy;
    float vz = 1.0f - std::fabs(vx) - std::fabs(vy);
    if (vz < 0.0f) {
        const float sx = (vx >= 0.0f) ? 1.0f : -1.0f;
        const float sy = (vy >= 0.0f) ? 1.0f : -1.0f;
        const float nx = (1.0f - std::fabs(vy)) * sx;
        const float ny = (1.0f - std::fabs(vx)) * sy;
        vx = nx;
        vy = ny;
    }
    const float len = std::sqrt(vx * vx + vy * vy + vz * vz);
    const float inv = (len > 1e-8f) ? (1.0f / len) : 1.0f;
    out_n[0] = vx * inv;
    out_n[1] = vy * inv;
    out_n[2] = vz * inv;
}

void extract_frustum_planes_mtl(const float vp[16], bool is_revz, float out_planes[6][4]) {
    auto row = [&](int r, float out[4]) {
        out[0] = vp[0 + r]; out[1] = vp[4 + r]; out[2] = vp[8 + r]; out[3] = vp[12 + r];
    };
    float r0[4], r1[4], r2[4], r3[4];
    row(0, r0); row(1, r1); row(2, r2); row(3, r3);
    auto set_plane = [&](int idx, float a, float b, float c, float d) {
        const float l = std::sqrt(a*a + b*b + c*c);
        const float inv = (l > 1e-8f) ? (1.0f / l) : 1.0f;
        out_planes[idx][0] = a * inv; out_planes[idx][1] = b * inv;
        out_planes[idx][2] = c * inv; out_planes[idx][3] = d * inv;
    };
    set_plane(0, r3[0] + r0[0], r3[1] + r0[1], r3[2] + r0[2], r3[3] + r0[3]); // left
    set_plane(1, r3[0] - r0[0], r3[1] - r0[1], r3[2] - r0[2], r3[3] - r0[3]); // right
    set_plane(2, r3[0] + r1[0], r3[1] + r1[1], r3[2] + r1[2], r3[3] + r1[3]); // bottom
    set_plane(3, r3[0] - r1[0], r3[1] - r1[1], r3[2] - r1[2], r3[3] - r1[3]); // top
    if (is_revz) {
        // Metal Reversed-Z: z in [0, w] (Near: z <= w => w - z >= 0; Far: z >= 0)
        set_plane(4, r3[0] - r2[0], r3[1] - r2[1], r3[2] - r2[2], r3[3] - r2[3]);
        set_plane(5, r2[0],         r2[1],         r2[2],         r2[3]);
    } else {
        // Standard [0, w] ortho CSM: z >= 0 and z <= w
        set_plane(4, r2[0],         r2[1],         r2[2],         r2[3]);
        set_plane(5, r3[0] - r2[0], r3[1] - r2[1], r3[2] - r2[2], r3[3] - r2[3]);
    }
}

void compute_bound_sphere_static(const ReifyVertex* verts, uint32_t count, float out_bs[4]) {
    if (!verts || count == 0u) { out_bs[0]=out_bs[1]=out_bs[2]=0.0f; out_bs[3]=1.0f; return; }
    float mn[3] = {verts[0].pos[0], verts[0].pos[1], verts[0].pos[2]};
    float mx[3] = {mn[0], mn[1], mn[2]};
    for (uint32_t i = 1u; i < count; ++i) {
        for (int k = 0; k < 3; ++k) {
            mn[k] = std::min(mn[k], verts[i].pos[k]);
            mx[k] = std::max(mx[k], verts[i].pos[k]);
        }
    }
    const float cx = 0.5f * (mn[0] + mx[0]), cy = 0.5f * (mn[1] + mx[1]), cz = 0.5f * (mn[2] + mx[2]);
    float r2 = 0.0f;
    for (uint32_t i = 0u; i < count; ++i) {
        const float dx = verts[i].pos[0] - cx, dy = verts[i].pos[1] - cy, dz = verts[i].pos[2] - cz;
        r2 = std::max(r2, dx*dx + dy*dy + dz*dz);
    }
    out_bs[0] = cx; out_bs[1] = cy; out_bs[2] = cz; out_bs[3] = std::max(std::sqrt(r2), 0.05f);
}

void compute_bound_sphere_skinned8(const T1SkinBindVertex8* verts, uint32_t count, float out_bs[4]) {
    if (!verts || count == 0u) { out_bs[0]=out_bs[1]=out_bs[2]=0.0f; out_bs[3]=1.0f; return; }
    float mn[3] = {verts[0].pos_u[0], verts[0].pos_u[1], verts[0].pos_u[2]};
    float mx[3] = {mn[0], mn[1], mn[2]};
    for (uint32_t i = 1u; i < count; ++i) {
        for (int k = 0; k < 3; ++k) {
            mn[k] = std::min(mn[k], verts[i].pos_u[k]);
            mx[k] = std::max(mx[k], verts[i].pos_u[k]);
        }
    }
    const float cx = 0.5f * (mn[0] + mx[0]), cy = 0.5f * (mn[1] + mx[1]), cz = 0.5f * (mn[2] + mx[2]);
    float r2 = 0.0f;
    for (uint32_t i = 0u; i < count; ++i) {
        const float dx = verts[i].pos_u[0] - cx, dy = verts[i].pos_u[1] - cy, dz = verts[i].pos_u[2] - cz;
        r2 = std::max(r2, dx*dx + dy*dy + dz*dz);
    }
    out_bs[0] = cx; out_bs[1] = cy; out_bs[2] = cz; out_bs[3] = std::max(std::sqrt(r2), 0.25f);
}

struct T1SkinMeshSlot {
    uint32_t           skin_slot            = 0u;
    uint32_t           mesh_id              = 0u;
    uint32_t           bind_offset          = 0u;
    uint32_t           bind_capacity        = 0u;
    uint32_t           vertex_count         = 0u;
    uint32_t           out_vertex_offset    = 0u;
    uint32_t           bone_count           = 32u;
    uint32_t           morph_delta_offset   = 0u;
    uint32_t           morph_delta_capacity = 0u;
    uint32_t           morph_target_count   = 0u;
    uint32_t           geom_lease_id        = T1_INVALID_INDEX;
    uint32_t           morph_lease_id       = T1_INVALID_INDEX;
    bool               owns_bind_and_ibo    = true;
    bool               alive                = true;
    std::vector<float> default_morph_weights;
};

struct DrawCallItem {
    uint32_t mesh_id       = 0u;
    uint32_t instance_idx  = 0u;
    bool     cast_shadow   = true;
};

void query_process_memory(uint64_t& out_rss, uint64_t& out_phys_footprint) {
    out_rss = 0u;
    out_phys_footprint = 0u;

    mach_task_basic_info_data_t basic_info{};
    mach_msg_type_number_t basic_count = MACH_TASK_BASIC_INFO_COUNT;
    if (task_info(mach_task_self(), MACH_TASK_BASIC_INFO,
                  reinterpret_cast<task_info_t>(&basic_info), &basic_count) == KERN_SUCCESS) {
        out_rss = static_cast<uint64_t>(basic_info.resident_size);
    }

    task_vm_info_data_t vm_info{};
    mach_msg_type_number_t vm_count = TASK_VM_INFO_COUNT;
    if (task_info(mach_task_self(), TASK_VM_INFO,
                  reinterpret_cast<task_info_t>(&vm_info), &vm_count) == KERN_SUCCESS) {
        out_phys_footprint = static_cast<uint64_t>(vm_info.phys_footprint);
    }
}

// =========================================================================
// Embedded Native Metal Shading Language (MSL) T1 Shaders
// Exact mathematical & ABI parity with Vulkan T1:
//   - t1_skin_dqs.comp
//   - t1_csm_shadow.vert
//   - t1_raster.vert / t1_raster.frag (with Depth+ObjectID prepass & Early-Z Memoryless G-Buffer)
//   - t1_shade_sscs.comp (executed as TBDR tile-memory programmable-blending fragment pass)
//   - t1_ui_overlay.comp (8x8 512-bit shared-memory tile-culled UTF-8 Hangul MSDF compositor)
// =========================================================================
const char* const kMetalT1ShaderSource = R"MSL(
#include <metal_stdlib>
using namespace metal;

constant float T1_PI = 3.14159265359f;
constant uint  T1_INVALID_INDEX = 0xFFFFFFFFu;
constant uint  T1_MORPH_ONLY_POSE = 0xFFFFFFFEu;
constant uint  T1_MAX_MORPH_TARGETS = 64u;
constant uint  T1_MAX_LIGHTS = 2048u;
constant uint  T1_MAX_TEXTURES = 16384u;
constant uint  T1_MAX_UI_TEXTURES = 16u;

constant uint T1_MAT_FLAG_DOUBLE_SIDED     = 1u << 0;
constant uint T1_MAT_FLAG_ALPHA_MASK       = 1u << 1;
constant uint T1_MAT_FLAG_MICRO_DETAIL     = 1u << 2;
constant uint T1_MAT_FLAG_SURF_PROGRAM     = 1u << 5;
constant uint T1_MAT_FLAG_GEO_VERTEX_ATTRS = 1u << 6;

constant uint T1_INST_FLAG_CAST_SHADOW    = 1u << 0;
constant uint T1_INST_FLAG_RECEIVE_SHADOW = 1u << 1;
constant uint T1_INST_FLAG_IS_ACTOR       = 1u << 2;
constant uint T1_INST_FLAG_IS_TERRAIN     = 1u << 3;

constant uint T1_UI_CMD_RECT              = 0u;
constant uint T1_UI_CMD_IMAGE             = 1u;
constant uint T1_UI_CMD_TEXT_GLYPH        = 2u;
constant uint T1_UI_FLAG_SDF_R8           = 1u << 0;
constant uint T1_UI_FLAG_MSDF_RGB8        = 1u << 1;
constant uint T1_LOCAL_SHADOW_MAX_VIEWS   = 64u;
constant uint T1_LOCAL_SHADOW_MAX_LIGHTS  = 64u;
constant uint T1_LIGHT_FLAG_NO_SHADOW        = 1u << 0;
constant uint T1_LIGHT_FLAG_AREA_SHAPE_SHIFT = 1u;
constant uint T1_LIGHT_FLAG_AREA_SHAPE_MASK  = 3u << 1u;

struct T1BindlessTexSlot {
    texture2d<float> tex;
};
static_assert(sizeof(T1BindlessTexSlot) == 8, "T1BindlessTexSlot size");

struct ReifyVertexGpu {
    float4 pos_u;
    float4 norm_v;
    float4 tangent;
    uint   material_index;
    float  rough_scale;
    float  metal_scale;
    float  ao;
};
static_assert(sizeof(ReifyVertexGpu) == 64, "ReifyVertexGpu size");

struct T1SkinBindVertex8 {
    float4 pos_u;
    float4 norm_v;
    float4 tangent;
    uint4  joints;
    float4 weights;
    uint4  joints_hi;
    float4 weights_hi;
    uint   material_index;
    float  rough_scale;
    float  metal_scale;
    float  ao;
};
static_assert(sizeof(T1SkinBindVertex8) == 128, "T1SkinBindVertex8 size");

struct T1MorphDeltaGpu {
    float4 delta_pos;
    float4 delta_normal;
    float4 delta_tangent;
};
static_assert(sizeof(T1MorphDeltaGpu) == 48, "T1MorphDeltaGpu size");

struct T1SkinMorphMetaGpu {
    uint morph_delta_offset;
    uint morph_target_count;
    uint weight_offset;
    uint prev_weight_offset;
};
static_assert(sizeof(T1SkinMorphMetaGpu) == 16, "T1SkinMorphMetaGpu size");

struct T1DualQuat {
    float4 real;
    float4 dual;
};
static_assert(sizeof(T1DualQuat) == 32, "T1DualQuat size");

struct T1SkinPushConst {
    uint vertex_count;
    uint bone_count;
    uint bind_offset;
    uint bone_offset;
    uint out_vertex_offset;
    uint pad0;
    uint pad1;
    uint pad2;
};

struct T1PbrMaterial {
    float4 base_color_factor;
    float4 emissive_alpha;
    float4 pbr_factors;
    uint4  tex_indices;
    uint   flags;
    float  detail_scale;
    float  detail_strength;
    float  clearcoat;
    uint   custom_shader_slot;
    uint   custom_tex_index;
    uint   blend_mode;
    uint   custom_pad0;
    float4 custom_params[4];
};
static_assert(sizeof(T1PbrMaterial) == 160, "T1PbrMaterial size");

struct T1InstanceGpu {
    float4x4 model;
    float4x4 prev_model;
    uint     object_id;
    uint     material_override;
    uint     flags;
    uint     skin_slot;
    float4   color_tint;
};
static_assert(sizeof(T1InstanceGpu) == 160, "T1InstanceGpu size");

struct T1LightGpu {
    float4 pos_radius;
    float4 dir_range;
    float4 color_intensity;
    uint   light_type;
    float  cos_inner;
    float  cos_outer;
    uint   flags;
    float4 area_tangent_len;
    float4 area_dims;
};
static_assert(sizeof(T1LightGpu) == 96, "T1LightGpu size");

struct T1LocalShadowViewGpu {
    float4x4 view_proj;
    float4   frustum[6];
    float4   atlas_uv_rect;
    float4   ndc_scale_bias;
    float4   depth_params;
};
static_assert(sizeof(T1LocalShadowViewGpu) == 208, "T1LocalShadowViewGpu size");

struct T1LocalShadowLightGpu {
    float4 pos_range;
    uint   first_view;
    uint   view_count;
    uint   light_index;
    uint   light_type;
};
static_assert(sizeof(T1LocalShadowLightGpu) == 32, "T1LocalShadowLightGpu size");

struct T1LocalShadowTableGpu {
    uint4                 header;
    uint                  light_shadow_map[2048];
    T1LocalShadowLightGpu lights[64];
    T1LocalShadowViewGpu  views[64];
};
static_assert(sizeof(T1LocalShadowTableGpu) == 23568, "T1LocalShadowTableGpu size");

struct T1FrameUbo {
    float4x4 view;
    float4x4 proj;
    float4x4 view_proj;
    float4x4 inv_view_proj;
    float4x4 csm_vp[3];
    float4   csm_splits;
    float4   cam_pos;
    float4   sun_dir;
    float4   sun_color;
    float4   sky_horizon;
    float4   sky_zenith;
    float4   fog_color_density;
    float4   ambient_ground;
    float4   ambient_sky;
    float4   post_params;
    uint4    dims_counts;
    uint4    flags_pad;
};
static_assert(sizeof(T1FrameUbo) == 640, "T1FrameUbo size");

struct T1DiagStatsGpu {
    atomic_uint nan_inf_count;
    atomic_uint csm_shadowed_pixels;
    atomic_uint sscs_shadowed_pixels;
    atomic_uint overflow_count;
};

struct T1UiDrawCmdGpu {
    uint   kind;
    uint   flags;
    uint   texture_id;
    uint   color_rgba8;
    float4 rect;
    float4 clip_rect;
    float4 uv_rect;
    uint   border_rgba8;
    float  border_width_px;
    float  corner_radius_px;
    float  sdf_px_range;
    float4 extra;
};
static_assert(sizeof(T1UiDrawCmdGpu) == 96, "T1UiDrawCmdGpu size");

// =========================================================================
// Shared Procedural Noise, Color Space & PBR shade() (1:1 with t1_common.glsl)
// =========================================================================
static inline float t1_hash31(float3 p) {
    p = fract(p * 0.1031f);
    p += dot(p, p.yzx + 33.33f);
    return fract((p.x + p.y) * p.z);
}

static inline float t1_vnoise(float3 p) {
    float3 i = floor(p);
    float3 f = fract(p);
    f = f * f * (3.0f - 2.0f * f);
    float n000 = t1_hash31(i + float3(0, 0, 0));
    float n100 = t1_hash31(i + float3(1, 0, 0));
    float n010 = t1_hash31(i + float3(0, 1, 0));
    float n110 = t1_hash31(i + float3(1, 1, 0));
    float n001 = t1_hash31(i + float3(0, 0, 1));
    float n101 = t1_hash31(i + float3(1, 0, 1));
    float n011 = t1_hash31(i + float3(0, 1, 1));
    float n111 = t1_hash31(i + float3(1, 1, 1));
    return mix(
        mix(mix(n000, n100, f.x), mix(n010, n110, f.x), f.y),
        mix(mix(n001, n101, f.x), mix(n011, n111, f.x), f.y),
        f.z);
}

static inline float t1_fbm3(float3 p) {
    float v = 0.0f;
    float a = 0.5f;
    for (int i = 0; i < 3; ++i) {
        v += a * t1_vnoise(p);
        p = p * 2.03f + float3(11.3f, 7.1f, 17.7f);
        a *= 0.5f;
    }
    return v;
}

static inline float3 t1_srgb_to_linear(float3 c) {
    float3 lo = c / 12.92f;
    float3 hi = pow(max((c + 0.055f) / 1.055f, float3(0.0f)), float3(2.4f));
    return mix(lo, hi, step(float3(0.04045f), c));
}

static inline float3 t1_linear_to_srgb(float3 c) {
    float3 lo = c * 12.92f;
    float3 hi = 1.055f * pow(max(c, float3(0.0f)), float3(1.0f / 2.4f)) - 0.055f;
    return mix(lo, hi, step(float3(0.0031308f), c));
}

static inline float3 t1_aces_tonemap(float3 x) {
    const float a = 2.51f, b = 0.03f, c = 2.43f, d = 0.59f, e = 0.14f;
    return clamp((x * (a * x + b)) / (x * (c * x + d) + e), 0.0f, 1.0f);
}

static inline float t1_D_GGX(float NoH, float a) {
    float a2 = a * a;
    float d = (NoH * NoH) * (a2 - 1.0f) + 1.0f;
    return a2 / (T1_PI * d * d + 1e-6f);
}

static inline float t1_G_Smith(float NoV, float NoL, float rough) {
    float k = (rough + 1.0f);
    k = (k * k) * 0.125f;
    float g1 = NoV / (NoV * (1.0f - k) + k + 1e-5f);
    float g2 = NoL / (NoL * (1.0f - k) + k + 1e-5f);
    return g1 * g2;
}

static inline float3 t1_F_Schlick(float VoH, float3 F0) {
    float f = clamp(1.0f - VoH, 0.0f, 1.0f);
    float f2 = f * f;
    return F0 + (1.0f - F0) * (f2 * f2 * f);
}

static inline float3x3 t1_normal_mat3(float3x3 m) {
    float3 c0 = cross(m[1], m[2]);
    float3 c1 = cross(m[2], m[0]);
    float3 c2 = cross(m[0], m[1]);
    float det = dot(m[0], c0);
    if (abs(det) < 1e-12f) return m;
    float s = (det < 0.0f) ? -1.0f : 1.0f;
    return float3x3(c0 * s, c1 * s, c2 * s);
}

static inline float t1_csm_depth_span_m(float4x4 csm_vp) {
    float z_scale = length(float3(csm_vp[0][2], csm_vp[1][2], csm_vp[2][2]));
    return (z_scale > 1e-6f) ? (1.0f / z_scale) : 160.0f;
}

static inline bool t1_inst_receives_shadow(uint inst_flags) {
    return (inst_flags == 0u) || ((inst_flags & T1_INST_FLAG_RECEIVE_SHADOW) != 0u);
}

static inline float2 t1_oct_encode(float3 n) {
    float3 p = n / max(abs(n.x) + abs(n.y) + abs(n.z), 1e-6f);
    if (p.z < 0.0f) {
        float2 s = float2(p.x >= 0.0f ? 1.0f : -1.0f, p.y >= 0.0f ? 1.0f : -1.0f);
        p.xy = (1.0f - abs(p.yx)) * s;
    }
    return p.xy;
}

static inline float3 t1_oct_decode(float2 e) {
    float3 v = float3(e.x, e.y, 1.0f - abs(e.x) - abs(e.y));
    if (v.z < 0.0f) {
        float2 s = float2(v.x >= 0.0f ? 1.0f : -1.0f, v.y >= 0.0f ? 1.0f : -1.0f);
        v.xy = (1.0f - abs(v.yx)) * s;
    }
    return normalize(v);
}

static inline uint t1_pack_octn_flags(float3 n, uint flags8) {
    float2 o = clamp(t1_oct_encode(n), float2(-1.0f), float2(1.0f));
    uint qx = uint(clamp(round((o.x * 0.5f + 0.5f) * 4095.0f), 0.0f, 4095.0f));
    uint qy = uint(clamp(round((o.y * 0.5f + 0.5f) * 4095.0f), 0.0f, 4095.0f));
    return (qx & 0xFFFu) | ((qy & 0xFFFu) << 12u) | ((flags8 & 0xFFu) << 24u);
}

static inline float3 t1_unpack_octn_from_u32(uint packed) {
    float ox = (float(packed & 0xFFFu) / 4095.0f) * 2.0f - 1.0f;
    float oy = (float((packed >> 12u) & 0xFFFu) / 4095.0f) * 2.0f - 1.0f;
    return t1_oct_decode(float2(ox, oy));
}

static inline uint t1_unpack_flags_from_u32(uint packed) {
    return (packed >> 24u) & 0xFFu;
}

static inline float t1_pack_emissive_ao_aux_ex(float ao, float clearcoat, float sss, float sheen,
                                               bool cast_shadow, bool receive_shadow, bool is_terrain,
                                               bool is_preshaded) {
    ushort h;
    if (is_preshaded) {
        uint m = (cast_shadow ? 1u : 0u) | (receive_shadow ? 2u : 0u) | (is_terrain ? 4u : 0u);
        h = ushort((1u << 15u) | (25u << 10u) | m);
    } else {
        uint ao4    = uint(clamp(round(clamp((ao - 0.05f) / 0.95f, 0.0f, 1.0f) * 15.0f), 0.0f, 15.0f));
        uint cc3    = uint(clamp(round(clamp(clearcoat, 0.0f, 1.0f) * 7.0f), 0.0f, 7.0f));
        uint sss3   = uint(clamp(round(clamp(sss, 0.0f, 1.0f) * 7.0f), 0.0f, 7.0f));
        uint sheen2 = uint(clamp(round(clamp(sheen, 0.0f, 1.0f) * 3.0f), 0.0f, 3.0f));
        uint e4     = (cast_shadow ? 8u : 0u) | (is_terrain ? 4u : 0u) | sheen2;
        uint exp5   = e4 + 5u;
        uint mant10 = (ao4 << 6u) | (cc3 << 3u) | sss3;
        h = ushort(((receive_shadow ? 1u : 0u) << 15u) | (exp5 << 10u) | mant10);
    }
    return float(as_type<half>(h));
}

static inline void t1_unpack_emissive_ao_aux_ex(float rawA,
                                                thread float& ao, thread float& clearcoat,
                                                thread float& sss, thread float& sheen,
                                                thread bool& cast_shadow, thread bool& receive_shadow,
                                                thread bool& is_terrain, thread bool& is_preshaded) {
    uint h    = uint(as_type<ushort>(half(rawA)));
    uint sign = (h >> 15u) & 1u;
    uint exp5 = (h >> 10u) & 0x1Fu;
    uint mant = h & 0x3FFu;
    if (sign == 1u && exp5 == 25u) {
        is_preshaded   = true;
        cast_shadow    = (mant & 1u) != 0u;
        receive_shadow = (mant & 2u) != 0u;
        is_terrain     = (mant & 4u) != 0u;
        ao             = 1.0f;
        clearcoat      = 0.0f;
        sss            = 0.0f;
        sheen          = 0.0f;
    } else if (exp5 >= 5u && exp5 <= 20u) {
        is_preshaded   = false;
        receive_shadow = (sign != 0u);
        uint e4        = exp5 - 5u;
        cast_shadow    = (e4 & 8u) != 0u;
        is_terrain     = (e4 & 4u) != 0u;
        sheen          = float(e4 & 3u) / 3.0f;
        ao             = mix(0.05f, 1.0f, float((mant >> 6u) & 0xFu) / 15.0f);
        clearcoat      = float((mant >> 3u) & 0x7u) / 7.0f;
        sss            = float(mant & 0x7u) / 7.0f;
    } else {
        is_preshaded   = false;
        cast_shadow    = false;
        receive_shadow = true;
        is_terrain     = false;
        ao             = clamp(rawA, 0.05f, 1.0f);
        clearcoat      = 0.0f;
        sss            = 0.0f;
        sheen          = 0.0f;
    }
}

static inline float3 t1_shade_brdf(float3 N, float3 V, float3 L, float3 albedo,
                                   float rough, float metal, float clearcoat) {
    float NoL = max(dot(N, L), 0.0f);
    if (NoL <= 0.0f) return float3(0.0f);
    float NoV = max(dot(N, V), 1e-4f);
    float3 H = normalize(V + L);
    float NoH = max(dot(N, H), 0.0f);
    float VoH = max(dot(V, H), 0.0f);

    float3 F0 = mix(float3(0.04f), albedo, metal);
    float a = max(rough * rough, 0.002f);
    float D = t1_D_GGX(NoH, a);
    float G = t1_G_Smith(NoV, NoL, rough);
    float3 F = t1_F_Schlick(VoH, F0);

    float3 spec = (D * G * F) / (4.0f * NoV * NoL + 1e-4f);
    float3 kD = (1.0f - F) * (1.0f - metal);
    float3 diff = kD * albedo / T1_PI;

    if (clearcoat > 0.01f) {
        float Dc = t1_D_GGX(NoH, 0.004f);
        float Gc = t1_G_Smith(NoV, NoL, 0.06f);
        float3 Fc = t1_F_Schlick(VoH, float3(0.04f));
        spec += clearcoat * (Dc * Gc * Fc) / (4.0f * NoV * NoL + 1e-4f);
    }
    return (diff + spec) * NoL;
}

static inline float3 t1_shade_brdf_sss(float3 N, float3 V, float3 L, float3 albedo,
                                       float rough, float metal, float clearcoat, float sss) {
    float3 direct = t1_shade_brdf(N, V, L, albedo, rough, metal, clearcoat);
    if (sss > 0.01f) {
        float wrap = 0.55f * sss;
        float NoL_wrap = clamp((dot(N, L) + wrap) / ((1.0f + wrap) * (1.0f + wrap)), 0.0f, 1.0f);
        float3 H_back = normalize(L + N * 0.45f);
        float VoH_back = pow(clamp(dot(V, -H_back), 0.0f, 1.0f), 3.0f);
        direct += albedo * (NoL_wrap * 0.55f + VoH_back * 0.95f) * sss * (1.0f - metal) / T1_PI;
    }
    return direct;
}

static inline float3 t1_eval_sheen(float3 N, float3 V, float3 L, float3 albedo, float sheen) {
    if (sheen <= 0.01f) return float3(0.0f);
    float NoL = max(dot(N, L), 0.0f);
    if (NoL <= 0.0f) return float3(0.0f);
    float3 H = normalize(V + L);
    float NoH = clamp(dot(N, H), 0.0f, 1.0f);
    float sin2 = max(1.0f - NoH * NoH, 0.0f);
    const float inv_r = 2.2f;
    float D_sheen = (2.0f + inv_r) * pow(sin2, inv_r * 0.5f) / (2.0f * T1_PI);
    float NoV = max(dot(N, V), 1e-4f);
    float V_sheen = 1.0f / (4.0f * (NoL + NoV - NoL * NoV) + 1e-3f);
    float3 sheen_col = mix(float3(1.0f), albedo, 0.35f);
    return sheen_col * (sheen * D_sheen * V_sheen * NoL);
}

static inline float3 t1_eval_sky(float3 dir, constant T1FrameUbo& ubo) {
    float h = clamp(dir.y, -0.2f, 1.0f);
    float3 col = mix(ubo.sky_horizon.rgb, ubo.sky_zenith.rgb, pow(clamp(h, 0.0f, 1.0f), 0.55f));
    if (dir.y > 0.01f && ubo.sky_horizon.a > 0.001f) {
        float2 cuv = dir.xz / (dir.y + 0.25f) * 1.3f;
        float cl = t1_fbm3(float3(cuv, ubo.cam_pos.w * 0.03f));
        col += ubo.sky_horizon.rgb * ubo.sky_horizon.a *
               smoothstep(0.45f, 0.85f, cl) * smoothstep(0.01f, 0.35f, dir.y);
    }
    if (ubo.sun_dir.w > 1e-6f && ubo.sky_zenith.a > 0.001f) {
        float3 key_dir = normalize(ubo.sun_dir.xyz);
        float md = dot(dir, key_dir);
        col += ubo.sun_color.rgb * ubo.sky_zenith.a * smoothstep(0.9965f, 0.9990f, md);
        col += ubo.sun_color.rgb * (0.15f * ubo.sky_zenith.a) * pow(max(md, 0.0f), 32.0f);
    }
    return col;
}

static inline uint t1_select_cube_face(float3 d) {
    float3 a = abs(d);
    if (a.x >= a.y && a.x >= a.z) return (d.x >= 0.0f) ? 0u : 1u;
    if (a.y >= a.z)               return (d.y >= 0.0f) ? 2u : 3u;
    return (d.z >= 0.0f) ? 4u : 5u;
}

static inline float2 t1_vogel_disk(int idx, int count, float rot_rad) {
    float r = sqrt((float(idx) + 0.5f) / float(count));
    float theta = float(idx) * 2.39996322972865332f + rot_rad;
    return float2(cos(theta), sin(theta)) * r;
}

static inline float t1_linearize_stdz(float z_ndc, float z_near, float z_far) {
    float denom = max(z_far - z_ndc * (z_far - z_near), 1e-6f);
    return (z_near * z_far) / denom;
}

static inline float t1_range_window(float d, float range) {
    float q = d / max(range, 1e-4f);
    float q2 = q * q;
    float w = clamp(1.0f - q2 * q2, 0.0f, 1.0f);
    return w * w;
}

struct T1AreaEval {
    float3 L;
    float3 L_spec;
    float  dist_m;
    float  att;
    float  ndotl_diff;
    float  alpha_spec;
    float  spec_norm;
    float  source_radius;
};

static inline T1AreaEval t1_eval_area_light(T1LightGpu lg, float3 wp, float3 N, float3 V, float rough) {
    T1AreaEval ev;
    ev.L = float3(0.0f, 1.0f, 0.0f);
    ev.L_spec = float3(0.0f, 1.0f, 0.0f);
    ev.dist_m = 1e6f;
    ev.att = 0.0f;
    ev.ndotl_diff = 0.0f;
    ev.alpha_spec = max(rough * rough, 0.002f);
    ev.spec_norm = 1.0f;
    ev.source_radius = max(lg.pos_radius.w, 0.0f);

    float3 to_center = lg.pos_radius.xyz - wp;
    float  range     = max(lg.dir_range.w, 0.05f);
    float  d2_center = dot(to_center, to_center);
    float  sr        = ev.source_radius;
    uint   shape     = (lg.flags & T1_LIGHT_FLAG_AREA_SHAPE_MASK) >> T1_LIGHT_FLAG_AREA_SHAPE_SHIFT;
    float  half_len  = max(lg.area_tangent_len.w * 0.5f, 0.0f);
    float  half_wid  = max(lg.area_dims.x * 0.5f, 0.0f);
    float  max_ext   = range + sr + half_len + half_wid;
    if (d2_center >= max_ext * max_ext) return ev;

    float3 R = reflect(-V, N);
    float3 eff_pos = lg.pos_radius.xyz;
    float3 spec_pt = lg.pos_radius.xyz;
    float  sr_eff  = sr;

    if (shape == 0u) {
        if (sr > 1e-4f) {
            float3 center_to_ray = dot(to_center, R) * R - to_center;
            float  len_c2r       = length(center_to_ray);
            spec_pt = lg.pos_radius.xyz + center_to_ray * clamp(sr / max(len_c2r, 1e-5f), 0.0f, 1.0f);
        }
    } else if (shape == 1u) {
        float3 Ln = normalize(lg.dir_range.xyz);
        if (length(lg.dir_range.xyz) < 1e-5f) Ln = float3(0.0f, -1.0f, 0.0f);
        float denom = dot(R, Ln);
        if (sr > 1e-4f && abs(denom) > 1e-4f) {
            float t = dot(to_center, Ln) / denom;
            float3 hit_p = wp + R * max(t, 0.0f);
            float3 off   = hit_p - lg.pos_radius.xyz;
            off -= Ln * dot(off, Ln);
            float lo = length(off);
            spec_pt = lg.pos_radius.xyz + off * clamp(sr / max(lo, 1e-5f), 0.0f, 1.0f);
        }
    } else if (shape == 2u && half_len > 1e-4f) {
        float3 T = lg.area_tangent_len.xyz;
        float tl = length(T);
        T = (tl > 1e-5f) ? (T / tl) : float3(1.0f, 0.0f, 0.0f);
        float proj_c = clamp(dot(wp - lg.pos_radius.xyz, T), -half_len, half_len);
        eff_pos = lg.pos_radius.xyz + T * proj_c;
        float3 L0 = (lg.pos_radius.xyz - T * half_len) - wp;
        float3 Ld = T * (2.0f * half_len);
        float  RoL0 = dot(R, L0), RoLd = dot(R, Ld), L0oLd = dot(L0, Ld), Ld2 = dot(Ld, Ld);
        float  t_num = RoL0 * RoLd - L0oLd;
        float  t_den = max(Ld2 - RoLd * RoLd, 1e-5f);
        float  t_seg = clamp(t_num / t_den, 0.0f, 1.0f);
        float3 seg_pt = lg.pos_radius.xyz + T * ((t_seg * 2.0f - 1.0f) * half_len);
        if (sr > 1e-4f) {
            float3 to_seg = seg_pt - wp;
            float3 c2r    = dot(to_seg, R) * R - to_seg;
            spec_pt       = seg_pt + c2r * clamp(sr / max(length(c2r), 1e-5f), 0.0f, 1.0f);
        } else {
            spec_pt = seg_pt;
        }
        sr_eff = max(sr, min(half_len * 0.35f, range * 0.25f));
    } else if (shape == 3u && (half_len > 1e-4f || half_wid > 1e-4f)) {
        float3 Ln = (length(lg.dir_range.xyz) > 1e-5f) ? normalize(lg.dir_range.xyz) : float3(0.0f, -1.0f, 0.0f);
        float3 T  = lg.area_tangent_len.xyz;
        T -= Ln * dot(T, Ln);
        float tl = length(T);
        T = (tl > 1e-5f) ? (T / tl) : normalize(cross(abs(Ln.y) < 0.9f ? float3(0.0f, 1.0f, 0.0f) : float3(1.0f, 0.0f, 0.0f), Ln));
        float3 B = cross(Ln, T);
        float3 rel = wp - lg.pos_radius.xyz;
        eff_pos = lg.pos_radius.xyz + T * clamp(dot(rel, T), -half_len, half_len)
                                    + B * clamp(dot(rel, B), -half_wid, half_wid);
        float denom = dot(R, Ln);
        if (abs(denom) > 1e-4f) {
            float t = max(dot(to_center, Ln) / denom, 0.0f);
            float3 hit_off = (wp + R * t) - lg.pos_radius.xyz;
            spec_pt = lg.pos_radius.xyz + T * clamp(dot(hit_off, T), -half_len, half_len)
                                        + B * clamp(dot(hit_off, B), -half_wid, half_wid);
        } else {
            spec_pt = eff_pos;
        }
        sr_eff = max(sr, 0.5f * sqrt(half_len * half_len + half_wid * half_wid));
    }

    float3 to_l = eff_pos - wp;
    float  d2   = dot(to_l, to_l);
    float  d    = sqrt(max(d2, 1e-6f));
    if (d >= range) return ev;

    float3 L = to_l / d;
    float  win = t1_range_window(d, range);
    float  att = win / max(d2, max(sr * sr, 1e-4f));

    if (lg.light_type == 2u) {
        float3 sdir = (length(lg.dir_range.xyz) > 1e-5f) ? normalize(lg.dir_range.xyz) : float3(0.0f, -1.0f, 0.0f);
        float cd   = dot(-L, sdir);
        float spot = clamp((cd - lg.cos_outer) / max(lg.cos_inner - lg.cos_outer, 1e-4f), 0.0f, 1.0f);
        att *= spot * spot;
    } else if (shape == 1u || shape == 3u) {
        float3 sdir = (length(lg.dir_range.xyz) > 1e-5f) ? normalize(lg.dir_range.xyz) : float3(0.0f, -1.0f, 0.0f);
        att *= max(dot(-L, sdir), 0.0f);
    }

    float NoL_c = dot(N, L);
    float ndotl_diff = max(NoL_c, 0.0f);
    if (sr_eff > 1e-4f) {
        float sin_sigma = clamp(sr_eff / max(d, sr_eff), 0.0f, 0.999f);
        if (NoL_c < sin_sigma) {
            float x = clamp((NoL_c + sin_sigma) / max(2.0f * sin_sigma, 1e-4f), 0.0f, 1.0f);
            ndotl_diff = sin_sigma * x * x;
        }
    }

    float3 to_spec = spec_pt - wp;
    float  d_spec  = length(to_spec);
    float3 L_spec  = (d_spec > 1e-5f) ? (to_spec / d_spec) : L;
    float  a       = max(rough * rough, 0.002f);
    float  a_prime = clamp(a + sr_eff / max(2.0f * d, 1e-4f), a, 1.0f);
    float  ratio   = a / max(a_prime, 1e-4f);

    ev.L             = L;
    ev.L_spec        = L_spec;
    ev.dist_m        = d;
    ev.att           = att;
    ev.ndotl_diff    = ndotl_diff;
    ev.alpha_spec    = a_prime;
    ev.spec_norm     = ratio * ratio;
    ev.source_radius = sr_eff;
    return ev;
}

static inline float3 t1_shade_area_brdf(float3 N, float3 V, T1AreaEval ae, float3 albedo,
                                        float rough, float metal, float clearcoat) {
    float NoL_s = max(dot(N, ae.L_spec), 0.0f);
    if (ae.ndotl_diff <= 1e-5f && NoL_s <= 1e-5f) return float3(0.0f);
    float  NoV   = max(dot(N, V), 1e-4f);
    float3 F0    = mix(float3(0.04f), albedo, metal);
    float3 diff  = float3(0.0f);
    if (ae.ndotl_diff > 1e-5f) {
        float3 H_d   = normalize(V + ae.L);
        float  VoH_d = max(dot(V, H_d), 0.0f);
        float3 F_d   = t1_F_Schlick(VoH_d, F0);
        diff         = (1.0f - F_d) * (1.0f - metal) * (albedo / T1_PI) * ae.ndotl_diff;
    }

    float3 spec = float3(0.0f);
    if (NoL_s > 1e-5f) {
        float3 H_s   = normalize(V + ae.L_spec);
        float  NoH_s = max(dot(N, H_s), 0.0f);
        float  VoH_s = max(dot(V, H_s), 0.0f);
        float  D     = t1_D_GGX(NoH_s, ae.alpha_spec) * ae.spec_norm;
        float  G     = t1_G_Smith(NoV, NoL_s, rough);
        float3 F_s   = t1_F_Schlick(VoH_s, F0);
        spec         = ((D * G * F_s) / (4.0f * NoV * NoL_s + 1e-4f)) * NoL_s;
        if (clearcoat > 0.01f) {
            float ac = clamp(0.004f + ae.source_radius / max(2.0f * ae.dist_m, 1e-4f), 0.004f, 1.0f);
            float cn = (0.004f / ac) * (0.004f / ac);
            float Dc = t1_D_GGX(NoH_s, ac) * cn;
            float Gc = t1_G_Smith(NoV, NoL_s, 0.06f);
            float3 Fc = t1_F_Schlick(VoH_s, float3(0.04f));
            spec += clearcoat * ((Dc * Gc * Fc) / (4.0f * NoV * NoL_s + 1e-4f)) * NoL_s;
        }
    }
    return diff + spec;
}

static inline float3 t1_shade_area_brdf_sss(float3 N, float3 V, T1AreaEval ae, float3 albedo,
                                            float rough, float metal, float clearcoat, float sss) {
    float3 direct = t1_shade_area_brdf(N, V, ae, albedo, rough, metal, clearcoat);
    if (sss > 0.01f) {
        float wrap = 0.55f * sss;
        float NoL_wrap = clamp((dot(N, ae.L) + wrap) / ((1.0f + wrap) * (1.0f + wrap)), 0.0f, 1.0f);
        float3 H_back = normalize(ae.L + N * 0.45f);
        float VoH_back = pow(clamp(dot(V, -H_back), 0.0f, 1.0f), 3.0f);
        direct += albedo * (NoL_wrap * 0.55f + VoH_back * 0.95f) * sss * (1.0f - metal) / T1_PI;
    }
    return direct;
}

// =========================================================================
// Pass 0: 32-Bone GPU Dual Quaternion Skinning Compute Kernel (t1_skin_dqs.comp)
// =========================================================================
static inline float4 qmul(float4 a, float4 b) {
    return float4(
        a.w * b.x + a.x * b.w + a.y * b.z - a.z * b.y,
        a.w * b.y - a.x * b.z + a.y * b.w + a.z * b.x,
        a.w * b.z + a.x * b.y - a.y * b.x + a.z * b.w,
        a.w * b.w - a.x * b.x - a.y * b.y - a.z * b.z
    );
}

static inline float3 qrot(float4 q, float3 v) {
    float3 t = 2.0f * cross(q.xyz, v);
    return v + q.w * t + cross(q.xyz, t);
}

static inline float3 dq_transform_point(float4 qr, float4 qd, float3 p) {
    float3 r = qrot(qr, p);
    float4 qconj = float4(-qr.xyz, qr.w);
    float4 tq = qmul(2.0f * qd, qconj);
    return r + tq.xyz;
}

kernel void t1_skin_dqs_main(
    device const T1SkinBindVertex8* bindVerts [[buffer(0)]],
    device const T1DualQuat*        boneDQ    [[buffer(1)]],
    device ReifyVertexGpu*          outVerts  [[buffer(2)]],
    constant T1SkinPushConst&       pc        [[buffer(3)]],
    uint vid [[thread_position_in_grid]]
) {
    if (vid >= pc.vertex_count) return;
    T1SkinBindVertex8 v = bindVerts[pc.bind_offset + vid];

    float wsum = 0.0f, max_w = -1.0f;
    uint ref_bi = 0u;
    bool hasRef = false;
    for (int k = 0; k < 8; ++k) {
        float w  = (k < 4) ? v.weights[k] : v.weights_hi[k - 4];
        uint  bi = (k < 4) ? v.joints[k]  : v.joints_hi[k - 4];
        if (w > 0.0f && bi < pc.bone_count) {
            wsum += w;
            if (w > max_w) { max_w = w; ref_bi = bi; hasRef = true; }
        }
    }

    float3 outP = v.pos_u.xyz;
    float3 outN = v.norm_v.xyz;
    float3 outT = v.tangent.xyz;

    if (hasRef && wsum > 1e-8f) {
        float inv_wsum = (abs(wsum - 1.0f) > 1e-6f) ? (1.0f / wsum) : 1.0f;
        float4 refQ = boneDQ[pc.bone_offset + ref_bi].real;
        float4 bl_real = float4(0.0f);
        float4 bl_dual = float4(0.0f);
        for (int k = 0; k < 8; ++k) {
            float w  = (k < 4) ? v.weights[k] : v.weights_hi[k - 4];
            uint  bi = (k < 4) ? v.joints[k]  : v.joints_hi[k - 4];
            if (w <= 0.0f || bi >= pc.bone_count) continue;
            T1DualQuat dq = boneDQ[pc.bone_offset + bi];
            float sgn = (dot(refQ, dq.real) < 0.0f) ? -1.0f : 1.0f;
            float wn = w * inv_wsum * sgn;
            bl_real += dq.real * wn;
            bl_dual += dq.dual * wn;
        }
        float lenR = length(bl_real);
        if (lenR > 1e-12f) {
            float invL = 1.0f / lenR;
            bl_real *= invL;
            bl_dual *= invL;
            bl_dual -= bl_real * dot(bl_real, bl_dual);
            outP = dq_transform_point(bl_real, bl_dual, v.pos_u.xyz);
            outN = normalize(qrot(bl_real, v.norm_v.xyz));
            outT = normalize(qrot(bl_real, v.tangent.xyz));
        }
    }

    ReifyVertexGpu rv;
    rv.pos_u          = float4(outP, v.pos_u.w);
    rv.norm_v         = float4(outN, v.norm_v.w);
    rv.tangent        = float4(outT, v.tangent.w);
    rv.material_index = v.material_index;
    rv.rough_scale    = v.rough_scale;
    rv.metal_scale    = v.metal_scale;
    rv.ao             = v.ao;
    outVerts[pc.out_vertex_offset + vid] = rv;
}

// =========================================================================
// Pass 1: 3-Cascade 2048px CSM Depth-Only Shadow Pass (t1_csm_shadow.vert)
// =========================================================================
struct CsmOut {
    float4 position [[position]];
};

vertex CsmOut t1_csm_shadow_vert(
    device const ReifyVertexGpu* verts     [[buffer(0)]],
    constant T1FrameUbo&         ubo       [[buffer(1)]],
    device const T1InstanceGpu*  instances [[buffer(2)]],
    constant uint&               cascade   [[buffer(3)]],
    uint vid [[vertex_id]],
    uint iid [[instance_id]]
) {
    ReifyVertexGpu v = verts[vid];
    T1InstanceGpu inst = instances[iid];
    float4 wp = inst.model * float4(v.pos_u.xyz, 1.0f);
    CsmOut out;
    out.position = ubo.csm_vp[cascade] * wp;
    return out;
}

// =========================================================================
// Pass 2: Depth + ObjectID Prepass (Reversed-Z GreaterEqual)
// =========================================================================
struct DepthIdOut {
    float4 position [[position]];
    float2 uv;
    uint   mat_idx    [[flat]];
    uint   object_id  [[flat]];
    uint   inst_flags [[flat]];
    float4 inst_tint  [[flat]];
};

vertex DepthIdOut t1_depth_id_vert(
    device const ReifyVertexGpu* verts     [[buffer(0)]],
    constant T1FrameUbo&         ubo       [[buffer(1)]],
    device const T1InstanceGpu*  instances [[buffer(2)]],
    uint vid [[vertex_id]],
    uint iid [[instance_id]]
) {
    ReifyVertexGpu v = verts[vid];
    T1InstanceGpu inst = instances[iid];
    float4 wp = inst.model * float4(v.pos_u.xyz, 1.0f);
    DepthIdOut out;
    out.position   = ubo.view_proj * wp;
    out.uv         = float2(v.pos_u.w, v.norm_v.w);
    out.mat_idx    = (inst.material_override != T1_INVALID_INDEX) ? inst.material_override : v.material_index;
    out.object_id  = inst.object_id;
    out.inst_flags = inst.flags;
    out.inst_tint  = inst.color_tint;
    return out;
}

fragment uint t1_depth_id_frag(
    DepthIdOut                        in           [[stage_in]],
    device const T1PbrMaterial*       materials    [[buffer(2)]],
    device const T1BindlessTexSlot*   uBindlessTex [[buffer(4)]]
) {
    T1PbrMaterial mat = materials[in.mat_idx];
    if ((mat.flags & T1_MAT_FLAG_ALPHA_MASK) != 0u) {
        constexpr sampler mat_samp(mag_filter::linear, min_filter::linear, address::repeat);
        float a = mat.base_color_factor.a * in.inst_tint.a;
        if (mat.tex_indices.x != T1_INVALID_INDEX && mat.tex_indices.x < T1_MAX_TEXTURES) {
            a *= uBindlessTex[mat.tex_indices.x].tex.sample(mat_samp, in.uv).a;
        }
        if (a < mat.emissive_alpha.a) discard_fragment();
    }
    return in.object_id;
}

// =========================================================================
// Pass 3a: Fullscreen Vertex + Memoryless Tile Depth Seed (from Prepass Depth)
// =========================================================================
struct FullscreenOut {
    float4 position [[position]];
};

vertex FullscreenOut t1_fullscreen_vert(uint vid [[vertex_id]]) {
    float2 pos = float2((vid == 1u) ? 3.0f : -1.0f, (vid == 2u) ? 3.0f : -1.0f);
    FullscreenOut out;
    out.position = float4(pos, 0.0f, 1.0f);
    return out;
}

struct DepthSeedOut {
    float depth [[depth(any)]];
};

fragment DepthSeedOut t1_depth_seed_frag(
    FullscreenOut    in     [[stage_in]],
    texture2d<float> uDepth [[texture(0)]]
) {
    uint2 px = uint2(in.position.xy);
    DepthSeedOut out;
    out.depth = uDepth.read(px).r;
    return out;
}

// =========================================================================
// Pass 3b: Early-Z Equal G-Buffer Raster into MTLStorageModeMemoryless Tiles
// =========================================================================
struct T1RasterOut {
    float4 position   [[position]];
    float3 world_pos;
    float3 world_nrm;
    float4 world_tan;
    float2 uv;
    float3 scale_ao;
    uint   mat_idx    [[flat]];
    float4 inst_tint  [[flat]];
};

vertex T1RasterOut t1_raster_vert(
    device const ReifyVertexGpu* verts     [[buffer(0)]],
    constant T1FrameUbo&         ubo       [[buffer(1)]],
    device const T1InstanceGpu*  instances [[buffer(2)]],
    uint vid [[vertex_id]],
    uint iid [[instance_id]]
) {
    ReifyVertexGpu v = verts[vid];
    T1InstanceGpu inst = instances[iid];
    float4 wp = inst.model * float4(v.pos_u.xyz, 1.0f);
    float3x3 m3 = float3x3(inst.model[0].xyz, inst.model[1].xyz, inst.model[2].xyz);
    float3x3 nmat = t1_normal_mat3(m3);

    float3 wn = nmat * v.norm_v.xyz;
    float nl = length(wn);
    wn = (nl > 1e-6f) ? (wn / nl) : float3(0.0f, 1.0f, 0.0f);

    float3 wt = m3 * v.tangent.xyz;
    float tl = length(wt);
    wt = (tl > 1e-6f) ? (wt / tl) : float3(1.0f, 0.0f, 0.0f);

    T1RasterOut out;
    out.position  = ubo.view_proj * wp;
    out.world_pos = wp.xyz;
    out.world_nrm = wn;
    out.world_tan = float4(wt, v.tangent.w);
    out.uv        = float2(v.pos_u.w, v.norm_v.w);
    out.scale_ao  = float3(v.rough_scale, v.metal_scale, v.ao);
    out.mat_idx   = (inst.material_override != T1_INVALID_INDEX) ? inst.material_override : v.material_index;
    out.inst_tint = inst.color_tint;
    return out;
}

struct T1GbufOut {
    float4 albedo_metal [[color(0)]];
    float4 normal_rough [[color(1)]];
    float4 emissive_ao  [[color(2)]];
};

fragment T1GbufOut t1_raster_frag(
    T1RasterOut                     in           [[stage_in]],
    bool                            front_facing [[front_facing]],
    device const T1PbrMaterial*     materials    [[buffer(2)]],
    device const T1BindlessTexSlot* uBindlessTex [[buffer(4)]]
) {
    constexpr sampler mat_samp(mag_filter::linear, min_filter::linear, address::repeat);
    T1PbrMaterial mat = materials[in.mat_idx];

    float4 baseSample = float4(1.0f);
    if (mat.tex_indices.x != T1_INVALID_INDEX && mat.tex_indices.x < T1_MAX_TEXTURES) {
        float4 s = uBindlessTex[mat.tex_indices.x].tex.sample(mat_samp, in.uv);
        baseSample = float4(t1_srgb_to_linear(s.rgb), s.a);
    }

    float4 rgba = baseSample * mat.base_color_factor * in.inst_tint;
    if ((mat.flags & T1_MAT_FLAG_ALPHA_MASK) != 0u && rgba.a < mat.emissive_alpha.a) {
        discard_fragment();
    }

    float3 N = normalize(in.world_nrm);
    const bool is_double_sided = ((mat.flags & T1_MAT_FLAG_DOUBLE_SIDED) != 0u);
    if (!front_facing && !is_double_sided) {
        discard_fragment();
    }
    if (!front_facing && is_double_sided) {
        N = -N;
    }
    float3 T_raw = in.world_tan.xyz - N * dot(in.world_tan.xyz, N);
    float tl = length(T_raw);
    float3 T = (tl > 1e-5f) ? (T_raw / tl) : normalize(cross(abs(N.y) < 0.9f ? float3(0, 1, 0) : float3(1, 0, 0), N));
    float3 B = cross(N, T) * (in.world_tan.w < 0.0f ? -1.0f : 1.0f);

    if (mat.tex_indices.y != T1_INVALID_INDEX && mat.tex_indices.y < T1_MAX_TEXTURES) {
        float3 nTS = uBindlessTex[mat.tex_indices.y].tex.sample(mat_samp, in.uv).rgb * 2.0f - 1.0f;
        nTS.xy *= mat.pbr_factors.z;
        nTS.z = max(nTS.z, 0.1f);
        N = normalize(T * nTS.x + B * nTS.y + N * nTS.z);
    }

    float rough = clamp(mat.pbr_factors.y * in.scale_ao.x, 0.04f, 0.98f);
    float metal = clamp(mat.pbr_factors.x * in.scale_ao.y, 0.0f, 1.0f);
    float ao    = clamp(in.scale_ao.z, 0.05f, 1.0f);

    if (mat.tex_indices.z != T1_INVALID_INDEX && mat.tex_indices.z < T1_MAX_TEXTURES) {
        float3 orm = uBindlessTex[mat.tex_indices.z].tex.sample(mat_samp, in.uv).rgb;
        ao    = clamp(mix(1.0f, orm.r, mat.pbr_factors.w) * in.scale_ao.z, 0.05f, 1.0f);
        rough = clamp(orm.g * mat.pbr_factors.y * in.scale_ao.x, 0.04f, 0.98f);
        metal = clamp(orm.b * mat.pbr_factors.x * in.scale_ao.y, 0.0f, 1.0f);
    }

    float3 albedo = rgba.rgb;
    if ((mat.flags & T1_MAT_FLAG_MICRO_DETAIL) != 0u && mat.detail_strength > 0.001f) {
        float sc = max(mat.detail_scale, 0.1f);
        float n1 = t1_fbm3(in.world_pos * (0.85f * sc));
        float n2 = t1_vnoise(in.world_pos * (5.5f * sc));
        float d  = (n1 * 0.65f + n2 * 0.35f - 0.5f) * mat.detail_strength;
        albedo = max(albedo * (1.0f + d * 0.45f), float3(0.005f));
        rough  = clamp(rough + d * 0.18f, 0.04f, 0.98f);
        float eps = 0.004f / max(sc, 0.25f);
        float hT = (t1_fbm3((in.world_pos + T * eps) * (0.85f * sc)) * 0.65f + t1_vnoise((in.world_pos + T * eps) * (5.5f * sc)) * 0.35f - 0.5f);
        float hB = (t1_fbm3((in.world_pos + B * eps) * (0.85f * sc)) * 0.65f + t1_vnoise((in.world_pos + B * eps) * (5.5f * sc)) * 0.35f - 0.5f);
        float h0 = (n1 * 0.65f + n2 * 0.35f - 0.5f);
        float s  = mat.detail_strength * 0.025f;
        float3 nTS = normalize(float3(clamp(-s * (hT - h0) / eps, -0.65f, 0.65f),
                                      clamp(-s * (hB - h0) / eps, -0.65f, 0.65f), 1.0f));
        N = normalize(T * nTS.x + B * nTS.y + N * nTS.z);
    }

    float3 emissive = mat.emissive_alpha.rgb;
    if (mat.tex_indices.w != T1_INVALID_INDEX && mat.tex_indices.w < T1_MAX_TEXTURES) {
        float3 es = t1_srgb_to_linear(uBindlessTex[mat.tex_indices.w].tex.sample(mat_samp, in.uv).rgb);
        emissive *= es;
    }

    T1GbufOut out;
    out.albedo_metal = float4(albedo, metal);
    out.normal_rough = float4(N, rough);
    out.emissive_ao  = float4(emissive, t1_pack_emissive_ao_aux_ex(ao, clamp(mat.clearcoat, 0.0f, 1.0f), 0.0f, 0.0f, true, true, false, false));
    return out;
}

// =========================================================================
// Pass 3c: Tile-Memory Deferred PBR shade() + 3-Cascade CSM PCF + 20-Step SSCS
// Reads G-Buffer directly from Apple Silicon on-chip tile memory ([[color(0..2)]])!
// =========================================================================
constant float2 POISSON9[9] = {
    float2( 0.0000f,  0.0000f),
    float2(-0.7071f, -0.7071f),
    float2( 0.7071f, -0.7071f),
    float2(-0.7071f,  0.7071f),
    float2( 0.7071f,  0.7071f),
    float2( 0.0000f, -1.0000f),
    float2( 0.0000f,  1.0000f),
    float2(-1.0000f,  0.0000f),
    float2( 1.0000f,  0.0000f)
};

static inline float3 reconstruct_world_pos(float2 uv, float depth, constant T1FrameUbo& ubo) {
    // Metal clip space: X in [-1, 1], Y=+1 at top (uv.y=0) and Y=-1 at bottom (uv.y=1), Z in [0, 1]
    float4 clip = float4(uv.x * 2.0f - 1.0f, 1.0f - uv.y * 2.0f, depth, 1.0f);
    float4 wp = ubo.inv_view_proj * clip;
    return wp.xyz / max(abs(wp.w), 1e-6f) * sign(wp.w);
}

static inline float eval_csm_pcss(float3 wp, float3 N, float3 Lsun, float view_dist,
                                  float rot_rad,
                                  constant T1FrameUbo& ubo,
                                  texture2d_array<float> uCsmDepth,
                                  thread float& out_thickness_m,
                                  bool is_terrain = false) {
    out_thickness_m = 0.0f;
    if (ubo.flags_pad.x == 0u) return 1.0f;

    uint cascade = 2u;
    if (view_dist < ubo.csm_splits.x) cascade = 0u;
    else if (view_dist < ubo.csm_splits.y) cascade = 1u;

    float NoL_raw = dot(N, Lsun);
    float terrain_scale = is_terrain ? 0.65f : 1.0f;
    float normal_bias = ((cascade == 0u) ? 0.012f : ((cascade == 1u) ? 0.025f : 0.055f)) * terrain_scale;
    float3 biased_wp = (NoL_raw > 0.0f) ? (wp + N * normal_bias + Lsun * (0.006f * terrain_scale)) : (wp + Lsun * 0.003f);

    float4 lc = ubo.csm_vp[cascade] * float4(biased_wp, 1.0f);
    float3 proj = lc.xyz / max(abs(lc.w), 1e-6f);
    float2 suv = float2(proj.x * 0.5f + 0.5f, 0.5f - proj.y * 0.5f);
    float cur_z = proj.z;

    if (suv.x <= 0.002f || suv.x >= 0.998f || suv.y <= 0.002f || suv.y >= 0.998f || cur_z <= 0.0f || cur_z >= 1.0f) {
        return 1.0f;
    }

    float texel = 1.0f / max(float(ubo.flags_pad.z), 256.0f);
    float NoL = max(NoL_raw, 0.0f);
    float bias = ubo.csm_splits.w * terrain_scale * (1.0f + (1.0f - NoL) * 2.2f) * (1.0f + float(cascade) * 0.5f);
    float sun_ang = max(ubo.ambient_sky.w, 0.0f);
    float depth_span_m = t1_csm_depth_span_m(ubo.csm_vp[cascade]);

    constexpr sampler csm_samp(mag_filter::nearest, min_filter::nearest, address::clamp_to_edge);
    if (sun_ang > 1e-4f) {
        float cascade_span = (cascade == 0u) ? max(ubo.csm_splits.x * 2.0f, 8.0f)
                                             : ((cascade == 1u) ? max(ubo.csm_splits.y * 2.0f, 24.0f)
                                                                : max(ubo.csm_splits.z * 2.0f, 80.0f));
        float search_uv = clamp((sun_ang * 14.0f) / cascade_span, 2.0f * texel, 12.0f * texel);
        float blocker_sum = 0.0f;
        int blocker_cnt = 0;
        float sd0 = uCsmDepth.sample(csm_samp, suv, cascade).r;
        if (sd0 < cur_z - bias) {
            blocker_sum += sd0;
            blocker_cnt += 1;
        }
        for (int i = 0; i < 16; ++i) {
            float2 q = clamp(suv + t1_vogel_disk(i, 16, rot_rad) * search_uv, float2(0.001f), float2(0.999f));
            float sd = uCsmDepth.sample(csm_samp, q, cascade).r;
            if (sd < cur_z - bias) {
                blocker_sum += sd;
                blocker_cnt += 1;
            }
        }
        if (blocker_cnt == 0) return 1.0f;
        float avg_b = blocker_sum / float(blocker_cnt);
        float z_diff_m = max(cur_z - avg_b, 0.0f) * depth_span_m;
        out_thickness_m = z_diff_m;
        float pen_uv = clamp((sun_ang * z_diff_m) / cascade_span, 1.15f * texel, 12.0f * texel);
        float lit = 0.0f;
        for (int i = 0; i < 16; ++i) {
            float2 q = clamp(suv + t1_vogel_disk(i, 16, rot_rad) * pen_uv, float2(0.001f), float2(0.999f));
            float sd = uCsmDepth.sample(csm_samp, q, cascade).r;
            lit += ((cur_z - bias) <= sd) ? 1.0f : 0.0f;
        }
        return lit * (1.0f / 16.0f);
    }

    float radius = (cascade == 0u) ? 1.35f : ((cascade == 1u) ? 1.50f : 1.75f);
    float lit = 0.0f;
    float b_sum = 0.0f;
    int b_cnt = 0;
    for (int i = 0; i < 9; ++i) {
        float2 off = POISSON9[i] * texel * radius;
        float sd = uCsmDepth.sample(csm_samp, suv + off, cascade).r;
        if ((cur_z - bias) <= sd) {
            lit += 1.0f;
        } else {
            b_sum += sd;
            b_cnt += 1;
        }
    }
    if (b_cnt > 0) {
        out_thickness_m = max(cur_z - (b_sum / float(b_cnt)), 0.0f) * depth_span_m;
    }
    return lit * (1.0f / 9.0f);
}

static inline float eval_local_shadow_pcss(
    uint light_idx, float3 wp, float3 N, float3 L, float d,
    float3 light_pos, float light_radius, float rot_rad,
    device const T1LocalShadowTableGpu* ls_tbl,
    depth2d<float> uLocalShadowAtlas,
    thread float& out_thickness_m
) {
    out_thickness_m = 0.0f;
    if (ls_tbl->header.x == 0u || light_idx >= T1_MAX_LIGHTS) return 1.0f;
    uint entry      = ls_tbl->light_shadow_map[light_idx];
    uint first_view = entry & 0xFFFFu;
    uint view_count = (entry >> 16u) & 0xFFu;
    if (first_view >= T1_LOCAL_SHADOW_MAX_VIEWS || view_count == 0u) return 1.0f;

    float tile_res    = max(float(ls_tbl->header.z), 64.0f);
    float tan_half    = ls_tbl->views[first_view].depth_params.w;
    float texel_world = (2.0f * d * tan_half) / tile_res;
    float NoL_raw     = dot(N, L);
    float3 biased_wp;
    if (NoL_raw > 0.0f) {
        float slope = clamp(1.0f - NoL_raw, 0.0f, 1.0f);
        biased_wp = wp + N * (texel_world * (1.25f + 2.25f * slope) + 0.0015f)
                       + L * (texel_world * 0.35f + 0.0005f);
    } else {
        // Backlit surface (e.g. subsurface ear/nose transmission): bias slightly toward light
        biased_wp = wp + L * 0.002f;
    }

    uint view_idx = first_view;
    if (view_count == 6u) {
        view_idx += t1_select_cube_face(biased_wp - light_pos);
    }
    if (view_idx >= T1_LOCAL_SHADOW_MAX_VIEWS) return 1.0f;

    T1LocalShadowViewGpu sv = ls_tbl->views[view_idx];
    float4 lc = sv.view_proj * float4(biased_wp, 1.0f);
    if (lc.w <= 1e-5f) return 1.0f;
    float3 proj     = lc.xyz / lc.w;
    float2 local_uv = float2(proj.x * 0.5f + 0.5f, 0.5f - proj.y * 0.5f);
    float  cur_z    = proj.z;
    if (local_uv.x < 0.0f || local_uv.x > 1.0f || local_uv.y < 0.0f || local_uv.y > 1.0f ||
        cur_z <= 0.0f || cur_z >= 1.0f) {
        return 1.0f;
    }

    float z_near     = max(sv.depth_params.x, 1e-4f);
    float z_far      = max(sv.depth_params.y, z_near + 0.1f);
    float inv_atlas  = sv.depth_params.z;
    float half_texel = 0.5f * inv_atlas;
    float2 tile_min  = sv.atlas_uv_rect.xy + float2(half_texel);
    float2 tile_max  = sv.atlas_uv_rect.xy + sv.atlas_uv_rect.zw - float2(half_texel);
    float2 base_uv   = clamp(sv.atlas_uv_rect.xy + local_uv * sv.atlas_uv_rect.zw, tile_min, tile_max);
    float  z_bias    = 3e-6f;
    float  z_recv_m  = t1_linearize_stdz(cur_z, z_near, z_far);

    constexpr sampler near_samp(coord::normalized, address::clamp_to_edge, filter::nearest);
    if (light_radius > 1e-4f) {
        float z_min_b      = max(z_near, 0.20f * z_recv_m);
        float search_local = (0.5f * light_radius / max(tan_half, 0.1f)) *
                             max(z_recv_m - z_near, 0.0f) / max(z_recv_m * z_min_b, 1e-4f);
        search_local       = clamp(search_local, 2.0f / tile_res, 0.08f);
        float search_uv    = search_local * sv.atlas_uv_rect.z;

        float blocker_m_sum = 0.0f;
        int   blocker_cnt   = 0;
        float sd_c = uLocalShadowAtlas.sample(near_samp, base_uv);
        if (sd_c < cur_z - z_bias) {
            blocker_m_sum += t1_linearize_stdz(sd_c, z_near, z_far);
            blocker_cnt   += 1;
        }
        for (int i = 0; i < 16; ++i) {
            float2 suv = clamp(base_uv + t1_vogel_disk(i, 16, rot_rad) * search_uv, tile_min, tile_max);
            float sd = uLocalShadowAtlas.sample(near_samp, suv);
            if (sd < cur_z - z_bias) {
                blocker_m_sum += t1_linearize_stdz(sd, z_near, z_far);
                blocker_cnt   += 1;
            }
        }
        if (blocker_cnt == 0) return 1.0f;
        float avg_blocker_m = blocker_m_sum / float(blocker_cnt);
        out_thickness_m     = max(0.0f, z_recv_m - avg_blocker_m);
        float pen_local     = (0.5f * light_radius / max(tan_half, 0.1f)) *
                              out_thickness_m / max(z_recv_m * max(avg_blocker_m, z_near), 1e-4f);
        pen_local           = clamp(pen_local, 1.0f / tile_res, 0.08f);
        float pen_uv        = pen_local * sv.atlas_uv_rect.z;

        float lit = 0.0f;
        for (int i = 0; i < 16; ++i) {
            float2 suv = clamp(base_uv + t1_vogel_disk(i, 16, rot_rad) * pen_uv, tile_min, tile_max);
            float sd = uLocalShadowAtlas.sample(near_samp, suv);
            lit += ((cur_z - z_bias) <= sd) ? 1.0f : 0.0f;
        }
        return lit * (1.0f / 16.0f);
    }

    float radius = 1.15f * inv_atlas;
    float lit = 0.0f;
    float b_sum = 0.0f;
    int   b_cnt = 0;
    for (int i = 0; i < 16; ++i) {
        float2 suv = clamp(base_uv + t1_vogel_disk(i, 16, rot_rad) * radius, tile_min, tile_max);
        float sd = uLocalShadowAtlas.sample(near_samp, suv);
        if ((cur_z - z_bias) <= sd) {
            lit += 1.0f;
        } else {
            b_sum += t1_linearize_stdz(sd, z_near, z_far);
            b_cnt += 1;
        }
    }
    if (b_cnt > 0) {
        out_thickness_m = max(0.0f, z_recv_m - (b_sum / float(b_cnt)));
    }
    return lit * (1.0f / 16.0f);
}

static inline float eval_screen_space_contact_shadow_ex(
    float3 wp, float3 N, float3 Lsun, float3 V_dir, bool is_ortho, int2 cur_px,
    constant T1FrameUbo& ubo,
    texture2d<uint>  uObjectId,
    texture2d<uint>  uOctNFlags,
    texture2d<float> uDepth
) {
    if (ubo.flags_pad.y == 0u) return 1.0f;

    float ray_len   = max(ubo.post_params.y, 0.05f);
    float thickness = max(ubo.post_params.z, 0.01f);
    float strength  = clamp(ubo.post_params.w, 0.0f, 1.0f);
    if (strength <= 0.001f) return 1.0f;

    const int STEPS = 20;
    float step_len = ray_len / float(STEPS);
    float jitter = fract(52.9829189f * fract(dot(float2(cur_px), float2(0.06711056f, 0.00583715f))));
    float3 ray_origin = wp + N * 0.005f + Lsun * (0.004f + step_len * jitter * 0.75f);

    int2 dims = int2(ubo.dims_counts.xy);
    float occ = 0.0f;

    for (int i = 1; i <= STEPS; ++i) {
        float3 sp = ray_origin + Lsun * (step_len * float(i));
        float4 clip = ubo.view_proj * float4(sp, 1.0f);
        if (clip.w <= 1e-5f) break;
        float3 ndc = clip.xyz / clip.w;
        float2 uv = float2(ndc.x * 0.5f + 0.5f, 0.5f - ndc.y * 0.5f);
        if (uv.x < 0.0f || uv.x > 1.0f || uv.y < 0.0f || uv.y > 1.0f) break;

        int2 px = clamp(int2(uv * float2(dims)), int2(0), dims - int2(1));
        uint hit_obj = uObjectId.read(uint2(px)).r;
        if (hit_obj == 0u) continue;
        if ((t1_unpack_flags_from_u32(uOctNFlags.read(uint2(px)).r) & 1u) == 0u) continue;

        float scene_d = uDepth.read(uint2(px)).r;
        float ray_d   = ndc.z;

        if (scene_d > ray_d + 1e-5f) {
            float3 scene_wp = reconstruct_world_pos((float2(px) + 0.5f) / float2(dims), scene_d, ubo);
            float delta_m = is_ortho
                ? dot(scene_wp - sp, V_dir)
                : (length(sp - ubo.cam_pos.xyz) - length(scene_wp - ubo.cam_pos.xyz));
            if (delta_m > 0.004f && delta_m < thickness) {
                float dist_fade  = 1.0f - float(i - 1) / float(STEPS);
                float thick_fade = smoothstep(thickness, thickness * 0.25f, delta_m);
                float sample_occ = dist_fade * thick_fade;
                occ = max(occ, sample_occ);
                if (occ > 0.96f) break;
            }
        }
    }
    return 1.0f - occ * strength;
}

static inline float eval_screen_space_contact_shadow(
    float3 wp, float3 N, float3 Lsun, int2 cur_px,
    constant T1FrameUbo& ubo,
    texture2d<uint>  uObjectId,
    texture2d<float> uDepth
) {
    if (ubo.flags_pad.y == 0u) return 1.0f;

    float ray_len   = max(ubo.post_params.y, 0.05f);
    float thickness = max(ubo.post_params.z, 0.01f);
    float strength  = clamp(ubo.post_params.w, 0.0f, 1.0f);
    if (strength <= 0.001f) return 1.0f;

    const int STEPS = 20;
    float step_len = ray_len / float(STEPS);
    float jitter = fract(52.9829189f * fract(dot(float2(cur_px), float2(0.06711056f, 0.00583715f))));
    float3 ray_origin = wp + N * 0.005f + Lsun * (0.004f + step_len * jitter * 0.75f);

    int2 dims = int2(ubo.dims_counts.xy);
    float occ = 0.0f;

    for (int i = 1; i <= STEPS; ++i) {
        float3 sp = ray_origin + Lsun * (step_len * float(i));
        float4 clip = ubo.view_proj * float4(sp, 1.0f);
        if (clip.w <= 1e-5f) break;
        float3 ndc = clip.xyz / clip.w;
        float2 uv = float2(ndc.x * 0.5f + 0.5f, 0.5f - ndc.y * 0.5f);
        if (uv.x < 0.0f || uv.x > 1.0f || uv.y < 0.0f || uv.y > 1.0f) break;

        int2 px = clamp(int2(uv * float2(dims)), int2(0), dims - int2(1));
        uint hit_raw = uObjectId.read(uint2(px)).r;
        if (hit_raw == 0u) continue;

        float scene_d = uDepth.read(uint2(px)).r;
        float ray_d   = ndc.z;

        if (scene_d > ray_d + 1e-5f) {
            float3 scene_wp = reconstruct_world_pos((float2(px) + 0.5f) / float2(dims), scene_d, ubo);
            float dist_to_cam_ray   = length(sp - ubo.cam_pos.xyz);
            float dist_to_cam_scene = length(scene_wp - ubo.cam_pos.xyz);
            float delta_m = dist_to_cam_ray - dist_to_cam_scene;
            if (delta_m > 0.004f && delta_m < thickness) {
                float dist_fade  = 1.0f - float(i - 1) / float(STEPS);
                float thick_fade = smoothstep(thickness, thickness * 0.25f, delta_m);
                float sample_occ = dist_fade * thick_fade;
                occ = max(occ, sample_occ);
                if (occ > 0.96f) break;
            }
        }
    }
    return 1.0f - occ * strength;
}

struct T1ShadeOut {
    float4 color_out   [[color(3)]];
    float  shadow_mask [[color(4)]];
};

fragment T1ShadeOut t1_shade_sscs_frag(
    FullscreenOut            in        [[stage_in]],
    float4                   am        [[color(0)]],
    float4                   nr        [[color(1)]],
    float4                   ea        [[color(2)]],
    constant T1FrameUbo&     ubo       [[buffer(0)]],
    device const T1LightGpu* lights    [[buffer(1)]],
    device T1DiagStatsGpu*   diag      [[buffer(2)]],
    texture2d<uint>          uObjectId [[texture(0)]],
    texture2d<float>         uDepth    [[texture(1)]],
    texture2d_array<float>   uCsmDepth [[texture(2)]]
) {
    int2 px = int2(in.position.xy);
    int2 dims = int2(ubo.dims_counts.xy);
    float2 uv = (float2(px) + 0.5f) / float2(dims);

    uint obj_id = uObjectId.read(uint2(px)).r;
    float depth = uDepth.read(uint2(px)).r;

    T1ShadeOut out;
    if (obj_id == 0u || depth <= 1e-7f) {
        float3 far_wp = reconstruct_world_pos(uv, 0.0001f, ubo);
        float3 dir = normalize(far_wp - ubo.cam_pos.xyz);
        float3 sky = t1_eval_sky(dir, ubo);
        float exposure = max(ubo.post_params.x, 0.01f);
        float3 ldr = t1_linear_to_srgb(t1_aces_tonemap(sky * exposure));
        out.color_out   = float4(ldr, 1.0f);
        out.shadow_mask = 1.0f;
        return out;
    }

    float3 albedo = am.rgb;
    float  metal  = clamp(am.a, 0.0f, 1.0f);
    float3 N      = normalize(nr.xyz);
    float  rough  = clamp(nr.a, 0.04f, 0.98f);
    float3 emiss  = ea.rgb;
    float  ao, clearcoat, sss, sheen;
    bool   cast_sh, recv_sh, is_terrain, is_preshaded;
    t1_unpack_emissive_ao_aux_ex(ea.a, ao, clearcoat, sss, sheen, cast_sh, recv_sh, is_terrain, is_preshaded);

    float3 wp = reconstruct_world_pos(uv, depth, ubo);
    float3 to_cam = ubo.cam_pos.xyz - wp;
    float view_dist = length(to_cam);
    float3 V = to_cam / max(view_dist, 1e-5f);

    float3 Lsun = normalize(ubo.sun_dir.xyz);
    float pcss_rot = 6.2831853f * fract(52.9829189f * fract(dot(float2(px), float2(0.06711056f, 0.00583715f))));
    float sun_thick = 0.0f;
    float csm_vis  = recv_sh ? eval_csm_pcss(wp, N, Lsun, view_dist, pcss_rot, ubo, uCsmDepth, sun_thick, is_terrain) : 1.0f;
    float sscs_vis = recv_sh ? eval_screen_space_contact_shadow(wp, N, Lsun, px, ubo, uObjectId, uDepth) : 1.0f;
    float sun_vis  = min(csm_vis, sscs_vis);

    float3 hdr = (t1_shade_brdf_sss(N, V, Lsun, albedo, rough, metal, clearcoat, sss) +
                  t1_eval_sheen(N, V, Lsun, albedo, sheen)) *
                 ubo.sun_color.rgb * ubo.sun_dir.w * sun_vis;

    float hemi = N.y * 0.5f + 0.5f;
    float3 amb = mix(ubo.ambient_ground.rgb, ubo.ambient_sky.rgb, hemi) * ubo.sun_color.w * ao;
    float amb_contact = mix(0.62f, 1.0f, sscs_vis);
    hdr += albedo * amb * (1.0f - metal) * amb_contact;

    uint safe_lc = min(ubo.dims_counts.z, T1_MAX_LIGHTS);
    bool seen_primary_dir = false;
    for (uint li = 0u; li < safe_lc; ++li) {
        T1LightGpu lg = lights[li];
        if (lg.light_type == 0u) {
            if (!seen_primary_dir) { seen_primary_dir = true; continue; }
            float dl = length(lg.dir_range.xyz);
            float3 Ldir = (dl > 1e-5f) ? (-lg.dir_range.xyz / dl) : float3(0.0f, 1.0f, 0.0f);
            hdr += (t1_shade_brdf_sss(N, V, Ldir, albedo, rough, metal, clearcoat, sss) +
                    t1_eval_sheen(N, V, Ldir, albedo, sheen)) *
                   lg.color_intensity.rgb * lg.color_intensity.w;
            continue;
        }
        T1AreaEval ae = t1_eval_area_light(lg, wp, N, V, rough);
        if (ae.att > 1e-6f && (ae.ndotl_diff > 1e-5f || max(dot(N, ae.L_spec), 0.0f) > 1e-5f || sss > 0.01f)) {
            hdr += (t1_shade_area_brdf_sss(N, V, ae, albedo, rough, metal, clearcoat, sss) +
                    t1_eval_sheen(N, V, ae.L, albedo, sheen)) *
                   lg.color_intensity.rgb * (lg.color_intensity.w * ae.att);
        }
    }

    hdr += emiss;

    float fog = 1.0f - exp(-view_dist * max(ubo.fog_color_density.a, 0.0f));
    hdr = mix(hdr, ubo.fog_color_density.rgb, clamp(fog, 0.0f, 1.0f));

    if (any(isnan(hdr)) || any(isinf(hdr))) {
        atomic_fetch_add_explicit(&diag->nan_inf_count, 1u, memory_order_relaxed);
        hdr = float3(0.0f);
    }

    float exposure = max(ubo.post_params.x, 0.01f);
    float3 ldr = t1_linear_to_srgb(t1_aces_tonemap(hdr * exposure));
    out.color_out   = float4(ldr, 1.0f);
    out.shadow_mask = sun_vis;
    return out;
}

// =========================================================================
// Pass 4: ae::ui UTF-8 Hangul MSDF/SDF + Rounded Rect + Image Overlay Compute
// 1:1 parity with engine/modules/gfx/shaders/t1_ui_overlay.comp
// =========================================================================
static inline float4 unpack_rgba8(uint c) {
    return float4(
        float((c >>  0u) & 0xFFu) / 255.0f,
        float((c >>  8u) & 0xFFu) / 255.0f,
        float((c >> 16u) & 0xFFu) / 255.0f,
        float((c >> 24u) & 0xFFu) / 255.0f
    );
}

static inline float rounded_box_sdf(float2 p, float2 half_ext, float r) {
    float2 q = abs(p) - half_ext + float2(r);
    return min(max(q.x, q.y), 0.0f) + length(max(q, float2(0.0f))) - r;
}

static inline float t1_median3(float r, float g, float b) {
    return max(min(r, g), min(max(r, g), b));
}

static inline bool apply_ui_cmd(
    T1UiDrawCmdGpu cmd, float2 fp, thread float4& dst,
    array<texture2d<float>, 16> uUiTextures
) {
    if (fp.x < cmd.clip_rect.x || fp.x >= cmd.clip_rect.x + cmd.clip_rect.z ||
        fp.y < cmd.clip_rect.y || fp.y >= cmd.clip_rect.y + cmd.clip_rect.w) {
        return false;
    }
    if (fp.x < cmd.rect.x || fp.x >= cmd.rect.x + cmd.rect.z ||
        fp.y < cmd.rect.y || fp.y >= cmd.rect.y + cmd.rect.w) {
        return false;
    }

    constexpr sampler ui_samp(mag_filter::linear, min_filter::linear, address::clamp_to_edge);
    float2 local = fp - cmd.rect.xy;
    float2 half_ext = cmd.rect.zw * 0.5f;
    float rad = min(cmd.corner_radius_px, min(half_ext.x, half_ext.y));

    if (cmd.kind == T1_UI_CMD_RECT) {
        float sd = rounded_box_sdf(local - half_ext, half_ext, rad);
        float cov = clamp(0.5f - sd, 0.0f, 1.0f);
        if (cov <= 0.001f) return false;

        float4 fill = unpack_rgba8(cmd.color_rgba8);
        float4 col = fill;
        if (cmd.border_width_px > 0.01f && cmd.border_rgba8 != 0u) {
            float4 bcol = unpack_rgba8(cmd.border_rgba8);
            float inner_sd = sd + cmd.border_width_px;
            float border_t = clamp(inner_sd + 0.5f, 0.0f, 1.0f);
            col = mix(fill, bcol, border_t);
        }
        float a = col.a * cov;
        if (a <= 0.001f) return false;
        dst.rgb = mix(dst.rgb, col.rgb, a);
        return true;
    } else if (cmd.kind == T1_UI_CMD_IMAGE) {
        float sd = rounded_box_sdf(local - half_ext, half_ext, rad);
        float cov = clamp(0.5f - sd, 0.0f, 1.0f);
        if (cov <= 0.001f) return false;

        float2 t = local / max(cmd.rect.zw, float2(1e-4f));
        float2 uv = cmd.uv_rect.xy + t * cmd.uv_rect.zw;
        if (cmd.texture_id >= T1_MAX_UI_TEXTURES) return false;
        uint tid = cmd.texture_id;
        float4 tex = uUiTextures[tid].sample(ui_samp, uv);
        float4 tint = unpack_rgba8(cmd.color_rgba8);
        float4 col = tex * tint;
        float a = col.a * cov;
        if (a <= 0.001f) return false;
        dst.rgb = mix(dst.rgb, col.rgb, a);
        return true;
    } else if (cmd.kind == T1_UI_CMD_TEXT_GLYPH) {
        float2 t = local / max(cmd.rect.zw, float2(1e-4f));
        float2 uv = cmd.uv_rect.xy + t * cmd.uv_rect.zw;
        if (cmd.texture_id >= T1_MAX_UI_TEXTURES) return false;
        uint tid = cmd.texture_id;
        float4 msdf = uUiTextures[tid].sample(ui_samp, uv);

        float sd_norm;
        if ((cmd.flags & T1_UI_FLAG_MSDF_RGB8) != 0u) {
            sd_norm = t1_median3(msdf.r, msdf.g, msdf.b) - 0.5f;
        } else {
            sd_norm = msdf.r - 0.5f;
        }

        float atlas_glyph_px = max(abs(cmd.uv_rect.w) * max(cmd.extra.y, 64.0f), 1.0f);
        float screen_px_range = max(cmd.sdf_px_range * (cmd.rect.w / atlas_glyph_px) * 1.15f, 1.25f);
        float cov = clamp(sd_norm * screen_px_range + 0.5f, 0.0f, 1.0f);
        if (cov <= 0.001f) return false;

        float4 col = unpack_rgba8(cmd.color_rgba8);
        float a = col.a * cov;
        if (a <= 0.001f) return false;
        dst.rgb = mix(dst.rgb, col.rgb, a);
        return true;
    }
    return false;
}

kernel void t1_ui_overlay_main(
    constant T1FrameUbo&                 ubo         [[buffer(0)]],
    device const T1UiDrawCmdGpu*         cmds        [[buffer(1)]],
    array<texture2d<float>, 16>          uUiTextures [[texture(0)]],
    texture2d<float, access::read_write> uColorImage [[texture(16)]],
    uint2 gid   [[thread_position_in_grid]],
    uint2 wgid  [[threadgroup_position_in_grid]],
    uint  lidx  [[thread_index_in_threadgroup]]
) {
    uint count = ubo.flags_pad.w;
    if (count == 0u) return;

    threadgroup atomic_uint s_mask[16];
    threadgroup atomic_uint s_any_hit;

    if (lidx < 16u) atomic_store_explicit(&s_mask[lidx], 0u, memory_order_relaxed);
    if (lidx == 0u) atomic_store_explicit(&s_any_hit, 0u, memory_order_relaxed);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float2 tile_min = float2(wgid * 8u);
    float2 tile_max = tile_min + float2(8.0f);
    uint fast_count = min(count, 512u);

    for (uint i = lidx; i < fast_count; i += 64u) {
        float4 r = cmds[i].rect;
        float4 c = cmds[i].clip_rect;
        float2 bmin = max(r.xy, c.xy);
        float2 bmax = min(r.xy + r.zw, c.xy + c.zw);
        if (bmin.x < tile_max.x && bmax.x > tile_min.x &&
            bmin.y < tile_max.y && bmax.y > tile_min.y) {
            atomic_fetch_or_explicit(&s_mask[i >> 5u], 1u << (i & 31u), memory_order_relaxed);
            atomic_fetch_or_explicit(&s_any_hit, 1u, memory_order_relaxed);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint2 dims = uint2(uColorImage.get_width(), uColorImage.get_height());
    if (gid.x >= dims.x || gid.y >= dims.y) return;

    if (atomic_load_explicit(&s_any_hit, memory_order_relaxed) == 0u && count <= 512u) return;

    float2 fp = float2(gid) + 0.5f;
    float4 dst = uColorImage.read(gid);

    uint words = (fast_count + 31u) >> 5u;
    for (uint w = 0u; w < words; ++w) {
        uint bits = atomic_load_explicit(&s_mask[w], memory_order_relaxed);
        while (bits != 0u) {
            uint bit = ctz(bits);
            bits &= bits - 1u;
            uint idx = (w << 5u) + bit;
            apply_ui_cmd(cmds[idx], fp, dst, uUiTextures);
        }
    }
    for (uint i = fast_count; i < count; ++i) {
        apply_ui_cmd(cmds[i], fp, dst, uUiTextures);
    }

    dst.a = 1.0f;
    uColorImage.write(dst, gid);
}
)MSL";

#include "t1_metal_surf_eval.inc"
#include "t1_metal_c11_cull.inc"
#include "t1_metal_c11_comp.inc"
#include "t1_metal_c11_tbdr.inc"

} // namespace

// =========================================================================
// Utilities: SHA-256 & PNG RGBA8 Writer
// =========================================================================
std::string metal_sha256_hex(const void* data, size_t size) {
    unsigned char digest[EVP_MAX_MD_SIZE];
    unsigned int dlen = 0;
    EVP_MD_CTX* ctx = EVP_MD_CTX_new();
    if (!ctx) return {};
    EVP_DigestInit_ex(ctx, EVP_sha256(), nullptr);
    if (data && size > 0) {
        EVP_DigestUpdate(ctx, data, size);
    }
    EVP_DigestFinal_ex(ctx, digest, &dlen);
    EVP_MD_CTX_free(ctx);

    std::ostringstream oss;
    oss << std::hex << std::setfill('0');
    for (unsigned int i = 0; i < dlen; ++i) {
        oss << std::setw(2) << static_cast<unsigned int>(digest[i]);
    }
    return oss.str();
}

bool write_metal_png_rgba8(const std::string& path, uint32_t w, uint32_t h, const uint8_t* rgba8) {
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

// =========================================================================
// T1MetalFrameRecorder — Direct AeFrameRecorderV3 Consumer
// =========================================================================
T1MetalFrameRecorder::T1MetalFrameRecorder() {
    reset(1920u, 1080u);
}

void T1MetalFrameRecorder::reset(uint32_t default_w, uint32_t default_h) {
    camera_ = {};
    camera_.position[0] = 0.0f; camera_.position[1] = 2.0f; camera_.position[2] = 5.0f;
    camera_.target[0]   = 0.0f; camera_.target[1]   = 0.8f; camera_.target[2]   = 0.0f;
    camera_.up[0]       = 0.0f; camera_.up[1]       = 1.0f; camera_.up[2]       = 0.0f;
    camera_.fov_y_deg   = 40.0f;
    camera_.z_near      = 0.1f;
    camera_.z_far       = 200.0f;
    camera_.width       = default_w;
    camera_.height      = default_h;
    camera_.aspect      = 0.0f; // 0.0 = derive from width/height; explicit > 0 honored
    camera_.exposure    = 0.0f; // 0.0 = inherit atmosphere.exposure (default 1.0)
    projection_         = T1CameraProjection{};
    shade_mode_         = T1_SHADE_MODE_PBR;

    instances_.clear();
    lights_.clear();
    light_cast_shadows_.clear();
    light_exts_.clear();
    curr_bones_.clear();
    prev_bones_.clear();
    skin_palette_ranges_.clear();
    morph_weights_by_mesh_.clear();
    prev_morph_weights_by_mesh_.clear();
    ui_cmds_.clear();
    audio_events_.clear();
    scene_delta_             = {};
    has_scene_delta_         = false;
    lights_span_             = nullptr;
    lights_span_count_       = 0u;
    ui_span_                 = nullptr;
    ui_span_count_           = 0u;
    bones_span_              = nullptr;
    bones_span_count_        = 0u;
    dropped_lights_recorded_ = 0u;
    active_cause_event_id_   = 0u;
    active_cause_tick_       = 0u;
    active_entity_id_        = 0u;
    draw_table_3d_.clear();
    draw_table_ui_.clear();
    ui_elem_causal_.clear();
    ui_cmd_causal_slot_.clear();
}

AeFrameRecorderV3 T1MetalFrameRecorder::make_v3_table() const noexcept {
    AeFrameRecorderV3 rec{};
    rec.recorder_version  = AE_FRAME_RECORDER_V3_VER;
    rec.struct_size       = static_cast<uint32_t>(sizeof(AeFrameRecorderV3));
    rec.layout_hash       = ae_abi_v3_compute_layout_hash();
    rec.set_camera        = &T1MetalFrameRecorder::cb_set_camera;
    rec.push_instance_3d  = &T1MetalFrameRecorder::cb_push_instance_3d;
    rec.push_light        = &T1MetalFrameRecorder::cb_push_light;
    rec.push_2d_rect      = &T1MetalFrameRecorder::cb_push_2d_rect;
    rec.push_2d_image     = &T1MetalFrameRecorder::cb_push_2d_image;
    rec.push_2d_text_utf8 = &T1MetalFrameRecorder::cb_push_2d_text_utf8;
    rec.push_audio_event  = &T1MetalFrameRecorder::cb_push_audio_event;
    return rec;
}

uint32_t T1MetalFrameRecorder::push_skin_pose(const T1DualQuat* curr_bones, const T1DualQuat* prev_bones, uint32_t bone_count) {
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

bool T1MetalFrameRecorder::lookup_skin_palette_bone_count(uint32_t offset, uint32_t& out_bone_count) const noexcept {
    if (bones_span_ != nullptr || skin_palette_ranges_.empty()) {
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
    out_bone_count = 0u;
    return true;
}

void T1MetalFrameRecorder::set_skinned_morph_weights(uint32_t mesh_id, const float* weights, uint32_t count) {
    if (!weights || count == 0u) {
        morph_weights_by_mesh_.erase(mesh_id);
        prev_morph_weights_by_mesh_.erase(mesh_id);
        return;
    }
    const uint32_t clamped = std::min(count, T1_MAX_MORPH_TARGETS);
    auto& dst = morph_weights_by_mesh_[mesh_id];
    dst.assign(weights, weights + clamped);
    prev_morph_weights_by_mesh_.erase(mesh_id);
}

void T1MetalFrameRecorder::set_skinned_morph_weights(uint32_t mesh_id, const float* weights, uint32_t count,
                                                     const float* prev_weights) {
    set_skinned_morph_weights(mesh_id, weights, count);
    if (!weights || count == 0u || !prev_weights) return;
    const uint32_t clamped = std::min(count, T1_MAX_MORPH_TARGETS);
    auto& pdst = prev_morph_weights_by_mesh_[mesh_id];
    pdst.assign(prev_weights, prev_weights + clamped);
}

void T1MetalFrameRecorder::set_skinned_morph_weights(uint32_t mesh_id, std::span<const float> weights) {
    set_skinned_morph_weights(mesh_id, weights.data(), static_cast<uint32_t>(weights.size()));
}

void T1MetalFrameRecorder::push_ui_cmd(const T1UiDrawCmdGpu& cmd) {
    const uint32_t u_idx = static_cast<uint32_t>(ui_cmds_.size());
    ui_cmds_.push_back(cmd);
    CausalDrawRecord rec{};
    rec.pass_name      = "ui_overlay";
    rec.draw_index     = u_idx;
    rec.mesh_id        = T1_INVALID_INDEX;
    rec.material_id    = cmd.texture_id;
    rec.object_id      = u_idx + 1u;
    rec.entity_id      = active_entity_id_;
    rec.cause_event_id = active_cause_event_id_;
    rec.cause_tick     = active_cause_tick_;
    auto slot_it = ui_cmd_causal_slot_.find(u_idx);
    if (slot_it != ui_cmd_causal_slot_.end()) {
        rec.entity_id      = slot_it->second.entity_id;
        rec.cause_event_id = slot_it->second.cause_event_id;
        rec.cause_tick     = slot_it->second.cause_tick;
    }
    draw_table_ui_.push_back(std::move(rec));
}

int T1MetalFrameRecorder::cb_set_camera(void* ctx, const AeFrameCameraV3* cam) {
    if (!ctx || !cam) return AE_V3_ERR_INVALID_ARG;
    static_cast<T1MetalFrameRecorder*>(ctx)->camera_ = *cam;
    return AE_V3_OK;
}

int T1MetalFrameRecorder::cb_push_instance_3d(void* ctx, const AeFrameInstance3DV3* inst) {
    if (!ctx || !inst) return AE_V3_ERR_INVALID_ARG;
    auto* self = static_cast<T1MetalFrameRecorder*>(ctx);
    const uint32_t d_idx = static_cast<uint32_t>(self->instances_.size());
    self->instances_.push_back(*inst);
    CausalDrawRecord rec{};
    rec.pass_name      = "gbuffer_3d";
    rec.draw_index     = d_idx;
    rec.mesh_id        = inst->mesh_id;
    rec.material_id    = inst->material_id;
    rec.object_id      = (inst->instance_id != 0u) ? inst->instance_id : (d_idx + 1u);
    rec.entity_id      = (inst->instance_id != 0u) ? inst->instance_id : self->active_entity_id_;
    rec.cause_event_id = self->active_cause_event_id_;
    rec.cause_tick     = self->active_cause_tick_;
    self->draw_table_3d_.push_back(std::move(rec));
    return AE_V3_OK;
}

bool T1MetalFrameRecorder::push_light(const AeFrameLightV3& light, bool cast_shadows, float shadow_near_m) {
    if (lights_.size() >= T1_MAX_LIGHTS) {
        ++dropped_lights_recorded_;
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

bool T1MetalFrameRecorder::push_area_light(const AeFrameLightV3& light, const T1LightExtDesc& ext) {
    if (lights_.size() >= T1_MAX_LIGHTS) {
        ++dropped_lights_recorded_;
        return false;
    }
    lights_.push_back(light);
    light_cast_shadows_.push_back(ext.cast_shadows ? 1u : 0u);
    light_exts_.push_back(ext);
    return true;
}

int T1MetalFrameRecorder::cb_push_light(void* ctx, const AeFrameLightV3* light) {
    if (!ctx || !light) return AE_V3_ERR_INVALID_ARG;
    auto* self = static_cast<T1MetalFrameRecorder*>(ctx);
    if (self->lights_.size() >= T1_MAX_LIGHTS) {
        ++self->dropped_lights_recorded_;
        return AE_V3_ERR_TRUNCATION;
    }
    self->lights_.push_back(*light);
    self->light_cast_shadows_.push_back(1u);
    self->light_exts_.push_back(T1LightExtDesc{});
    return AE_V3_OK;
}

int T1MetalFrameRecorder::cb_push_2d_rect(void* ctx, const AeFrame2DRectV3* rect) {
    if (!ctx || !rect) return AE_V3_ERR_INVALID_ARG;
    auto* self = static_cast<T1MetalFrameRecorder*>(ctx);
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
    const uint32_t u_idx = static_cast<uint32_t>(self->ui_cmds_.size());
    self->ui_cmds_.push_back(cmd);
    CausalDrawRecord rec{};
    rec.pass_name      = "ui_overlay";
    rec.draw_index     = u_idx;
    rec.mesh_id        = T1_INVALID_INDEX;
    rec.material_id    = 0u;
    rec.object_id      = (rect->elem_id != 0u) ? rect->elem_id : (u_idx + 1u);
    rec.entity_id      = self->active_entity_id_;
    rec.cause_event_id = self->active_cause_event_id_;
    rec.cause_tick     = self->active_cause_tick_;
    auto elem_it = self->ui_elem_causal_.find(rect->elem_id);
    if (elem_it != self->ui_elem_causal_.end()) {
        rec.entity_id      = elem_it->second.entity_id;
        rec.cause_event_id = elem_it->second.cause_event_id;
        rec.cause_tick     = elem_it->second.cause_tick;
    } else {
        auto slot_it = self->ui_cmd_causal_slot_.find(u_idx);
        if (slot_it != self->ui_cmd_causal_slot_.end()) {
            rec.entity_id      = slot_it->second.entity_id;
            rec.cause_event_id = slot_it->second.cause_event_id;
            rec.cause_tick     = slot_it->second.cause_tick;
        }
    }
    self->draw_table_ui_.push_back(std::move(rec));
    return AE_V3_OK;
}

int T1MetalFrameRecorder::cb_push_2d_image(void* ctx, const AeFrame2DImageV3* img) {
    if (!ctx || !img) return AE_V3_ERR_INVALID_ARG;
    auto* self = static_cast<T1MetalFrameRecorder*>(ctx);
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
    const uint32_t u_idx = static_cast<uint32_t>(self->ui_cmds_.size());
    self->ui_cmds_.push_back(cmd);
    CausalDrawRecord rec{};
    rec.pass_name      = "ui_overlay";
    rec.draw_index     = u_idx;
    rec.mesh_id        = T1_INVALID_INDEX;
    rec.material_id    = img->image_id;
    rec.object_id      = (img->elem_id != 0u) ? img->elem_id : (u_idx + 1u);
    rec.entity_id      = self->active_entity_id_;
    rec.cause_event_id = self->active_cause_event_id_;
    rec.cause_tick     = self->active_cause_tick_;
    auto elem_it = self->ui_elem_causal_.find(img->elem_id);
    if (elem_it != self->ui_elem_causal_.end()) {
        rec.entity_id      = elem_it->second.entity_id;
        rec.cause_event_id = elem_it->second.cause_event_id;
        rec.cause_tick     = elem_it->second.cause_tick;
    } else {
        auto slot_it = self->ui_cmd_causal_slot_.find(u_idx);
        if (slot_it != self->ui_cmd_causal_slot_.end()) {
            rec.entity_id      = slot_it->second.entity_id;
            rec.cause_event_id = slot_it->second.cause_event_id;
            rec.cause_tick     = slot_it->second.cause_tick;
        }
    }
    self->draw_table_ui_.push_back(std::move(rec));
    return AE_V3_OK;
}

int T1MetalFrameRecorder::cb_push_2d_text_utf8(void* ctx, const AeFrame2DTextV3* desc, const char* utf8_bytes) {
    if (!ctx || !desc || !utf8_bytes) return AE_V3_ERR_INVALID_ARG;
    auto* self = static_cast<T1MetalFrameRecorder*>(ctx);
    if (self->text_expander_) {
        const size_t before = self->ui_cmds_.size();
        self->text_expander_(*desc, utf8_bytes, self->ui_cmds_);
        const size_t after  = self->ui_cmds_.size();
        for (size_t i = before; i < after; ++i) {
            const uint32_t u_idx = static_cast<uint32_t>(i);
            CausalDrawRecord rec{};
            rec.pass_name      = "ui_overlay";
            rec.draw_index     = u_idx;
            rec.mesh_id        = T1_INVALID_INDEX;
            rec.material_id    = self->ui_cmds_[i].texture_id;
            rec.object_id      = (desc->elem_id != 0u) ? desc->elem_id : (u_idx + 1u);
            rec.entity_id      = self->active_entity_id_;
            rec.cause_event_id = self->active_cause_event_id_;
            rec.cause_tick     = self->active_cause_tick_;
            auto elem_it = self->ui_elem_causal_.find(desc->elem_id);
            if (elem_it != self->ui_elem_causal_.end()) {
                rec.entity_id      = elem_it->second.entity_id;
                rec.cause_event_id = elem_it->second.cause_event_id;
                rec.cause_tick     = elem_it->second.cause_tick;
            } else {
                auto slot_it = self->ui_cmd_causal_slot_.find(u_idx);
                if (slot_it != self->ui_cmd_causal_slot_.end()) {
                    rec.entity_id      = slot_it->second.entity_id;
                    rec.cause_event_id = slot_it->second.cause_event_id;
                    rec.cause_tick     = slot_it->second.cause_tick;
                }
            }
            self->draw_table_ui_.push_back(std::move(rec));
        }
    }
    return AE_V3_OK;
}

int T1MetalFrameRecorder::cb_push_audio_event(void* ctx, const AeAudioEventV3* ev) {
    if (!ctx || !ev) return AE_V3_ERR_INVALID_ARG;
    static_cast<T1MetalFrameRecorder*>(ctx)->audio_events_.push_back(*ev);
    return AE_V3_OK;
}

// =========================================================================
// T1MetalRenderer::Impl
// =========================================================================
struct T1MetalRenderer::Impl {
    struct AsyncShared {
        std::atomic<uint64_t> frames_submitted{0u};
        std::atomic<uint64_t> frames_completed{0u};
        std::atomic<uint64_t> lifetime_frames_submitted{0u};
        std::atomic<uint64_t> lifetime_frames_completed{0u};
        std::atomic<uint64_t> sync_wait_count{0u};
        std::atomic<uint64_t> wsi_frames_presented{0u};
        std::atomic<uint32_t> validation_errors{0u};
        std::atomic<uint64_t> wsi_null_drawables{0u};
        std::atomic<uint64_t> wsi_frames_dropped{0u};
        std::atomic<uint64_t> total_nan_inf_detected{0u};
        std::atomic<uint32_t> active_in_flight{0u};
        std::atomic<uint32_t> max_concurrent_in_flight{0u};
        std::atomic<uint32_t> last_cpu_draw_calls{0u};
        std::mutex            timing_mtx;
        std::vector<double>   completed_gpu_ms;
    };

    struct FrameRingSlot {
        id<MTLBuffer> ubo                = nil;
        id<MTLBuffer> cull_ubo           = nil;
        id<MTLBuffer> lights             = nil;
        id<MTLBuffer> curr_bones         = nil;
        id<MTLBuffer> prev_bones         = nil;
        id<MTLBuffer> ui_cmds            = nil;
        id<MTLBuffer> diag_stats         = nil;
        id<MTLBuffer> delta_indices      = nil;
        id<MTLBuffer> delta_xforms       = nil;
        id<MTLBuffer> delta_prev_xforms  = nil;
        id<MTLBuffer> delta_metas        = nil;
        id<MTLBuffer> local_shadow_table = nil;
        id<MTLBuffer> taa_ubo              = nil;
        id<MTLBuffer> skin_morph_meta      = nil;
        id<MTLBuffer> morph_weights        = nil;
        id<MTLBuffer> mesh_table           = nil;
        id<MTLBuffer> bindless_tex_arg_buf = nil;
        id<MTLCounterSampleBuffer> ts_buf  = nil;
        uint64_t              ts_active_mask = 0u;
        std::atomic<double>   last_completed_gpu_ms{0.0};
        std::atomic<uint32_t> last_completed_nan_inf{0u};
        std::atomic<bool>     has_completed{false};
        std::mutex            pass_timings_mtx;
        T1MetalPassTimings    last_pass_timings{};
    };

    struct CustomMatSlot {
        id<MTLLibrary>             lib             = nil;
        id<MTLRenderPipelineState> pso_ldr         = nil;
        id<MTLRenderPipelineState> pso_hdr         = nil;
        id<MTLRenderPipelineState> pso_trans_alpha = nil;
        id<MTLRenderPipelineState> pso_trans_wboit = nil;
        T1CustomMaterialMode       mode            = T1CustomMaterialMode::SurfacePbr;
        T1BlendMode                blend_mode      = T1BlendMode::Opaque;
        bool                       alpha_mask      = false;
        bool                       double_sided    = false;
    };

    T1MetalConfig cfg{};
    bool          initialized                = false;
    bool          memoryless_active          = false;
    bool          compute_sha256_on_readback = true;
    uint64_t      frame_counter              = 0u;
    uint32_t      active_scene_instances     = 0u;

    // Resource registration diagnostics
    std::string   last_error;
    uint32_t      resource_error_count       = 0u;

    // GPU timestamp counter calibration
    bool               ts_counters_supported = false;
    double             gpu_ms_per_tick       = 0.0;
    id<MTLCounterSet>  ts_counter_set        = nil;

    // Anti-aliasing state (None / Fxaa / Taa)
    T1AaMode      aa_mode           = T1AaMode::None;
    uint64_t      taa_frame_idx     = 0u;
    bool          taa_history_valid = false;
    float         prev_unjit_vp[16] = {};

    std::shared_ptr<AsyncShared> async = std::make_shared<AsyncShared>();
    dispatch_semaphore_t         in_flight_sem = nullptr;

    id<MTLDevice>       device          = nil;
    id<MTLCommandQueue> queue           = nil;
    id<MTLLibrary>      lib             = nil;
    id<MTLEvent>        gpu_frame_event = nil;
    uint64_t            gpu_frame_seq   = 0u;
    CAMetalLayer*       metal_layer     = nil;

    // C11 Compute Pipelines
    id<MTLComputePipelineState> pipe_scene_delta          = nil;
    id<MTLComputePipelineState> pipe_cull_clear           = nil;
    id<MTLComputePipelineState> pipe_gpu_cull             = nil;
    id<MTLComputePipelineState> pipe_cull_prefix          = nil;
    id<MTLComputePipelineState> pipe_cull_scatter         = nil;
    id<MTLComputePipelineState> pipe_bucket_sort          = nil;
    id<MTLComputePipelineState> pipe_local_shadow_clear   = nil;
    id<MTLComputePipelineState> pipe_local_shadow_cull    = nil;
    id<MTLComputePipelineState> pipe_local_shadow_prefix  = nil;
    id<MTLComputePipelineState> pipe_local_shadow_scatter = nil;
    id<MTLComputePipelineState> pipe_local_shadow_sort    = nil;
    id<MTLComputePipelineState> pipe_skin_batched         = nil;
    id<MTLComputePipelineState> pipe_light_prexform       = nil;
    id<MTLComputePipelineState> pipe_light_cluster        = nil;
    id<MTLComputePipelineState> pipe_ui_bin               = nil;
    id<MTLComputePipelineState> pipe_sscs_compute           = nil;
    id<MTLComputePipelineState> pipe_ui_overlay_c11         = nil;
    id<MTLComputePipelineState> pipe_ui_overlay_inspect_c11 = nil;

    // C11 Graphics Pipelines (Single TBDR Pass + CSM + Local Shadow Atlas + WSI Present)
    id<MTLRenderPipelineState>  pipe_csm_c11                     = nil;
    id<MTLRenderPipelineState>  pipe_csm_c11_alphamask           = nil;
    id<MTLRenderPipelineState>  pipe_local_shadow_c11            = nil;
    id<MTLRenderPipelineState>  pipe_local_shadow_c11_alphamask  = nil;
    // 128-entry cache keyed by (alpha_mask | filter_custom<<1 | hdr_c5<<2 | has_double_sided<<3 | has_surf_program<<4 | has_micro_detail<<5 | inspect_mode<<6)
    std::array<id<MTLRenderPipelineState>, 128u> pipe_raster_c11_cache{};
    id<MTLRenderPipelineState>  pipe_shade_c11                   = nil;
    id<MTLRenderPipelineState>  pipe_shade_c11_hdr               = nil;
    id<MTLRenderPipelineState>  pipe_shade_c11_aux               = nil;
    id<MTLRenderPipelineState>  pipe_shade_c11_hdr_aux           = nil;
    id<MTLRenderPipelineState>  pipe_trans_alpha_pbr             = nil;
    id<MTLRenderPipelineState>  pipe_trans_wboit_pbr             = nil;
    id<MTLRenderPipelineState>  pipe_wboit_resolve               = nil;
    id<MTLRenderPipelineState>  pipe_hdr_tonemap                 = nil;
    id<MTLRenderPipelineState>  pipe_fxaa                        = nil;
    id<MTLRenderPipelineState>  pipe_taa                         = nil;
    id<MTLRenderPipelineState>  pipe_ui_tbdr                     = nil;
    id<MTLRenderPipelineState>  pipe_present                     = nil;
    bool                        has_alpha_mask_mat               = false;
    bool                        has_translucent_mat              = false;
    bool                        has_double_sided_mat             = false;
    bool                        has_surf_program_mat             = false;
    bool                        has_micro_detail_mat             = false;
    bool                        has_aux_brdf_mat                 = false;

    // Custom material shader slots (1..16) and custom full-screen pass
    std::array<CustomMatSlot, T1_MAX_CUSTOM_MATERIAL_SLOTS + 1u> custom_mat_slots{};
    uint32_t                    active_custom_mat_slot_mask = 0u;
    id<MTLBuffer>               custom_mat_params_buf       = nil;

    id<MTLLibrary>              custom_fs_lib          = nil;
    id<MTLRenderPipelineState>  custom_fs_pso          = nil;
    T1CustomFullscreenStage     custom_fs_stage        = T1CustomFullscreenStage::PostTonemapBeforeUi;
    bool                        custom_fs_use_extended = false;
    id<MTLBuffer>               custom_fs_params_buf   = nil;
    id<MTLTexture>              rt_post_scratch        = nil; // Lazy RGBA8Unorm scratch for PostTonemapBeforeUi / FXAA
    id<MTLTexture>              rt_hdr_color           = nil; // Lazy RGBA16Float HDR target for Translucent / TAA / PreTonemapHdr
    id<MTLTexture>              rt_wboit_accum         = nil; // Lazy RGBA16Float WBOIT accum
    id<MTLTexture>              rt_wboit_reveal        = nil; // Lazy R16Float WBOIT revealage
    id<MTLTexture>              rt_taa_hist[2]         = {nil, nil}; // Lazy RGBA16Float TAA ping-pong history
    id<MTLTexture>              rt_prev_depth          = nil; // Lazy Depth32Float previous-frame depth for TAA

    // Depth-stencil states
    id<MTLDepthStencilState> dss_csm           = nil;
    id<MTLDepthStencilState> dss_revz_write    = nil;
    id<MTLDepthStencilState> dss_revz_readonly = nil;
    id<MTLDepthStencilState> dss_none          = nil;

    // Unified scene buffers
    id<MTLBuffer> unified_vbo                 = nil;
    id<MTLBuffer> unified_prev_pos_buf        = nil; // Private: float4[max_vertices] prev-frame skinned positions
    id<MTLBuffer> unified_ibo                 = nil;
    id<MTLBuffer> skin_bind_buf               = nil;
    id<MTLBuffer> morph_delta_buf             = nil;
    uint32_t      morph_delta_cap             = 0u;
    uint32_t      next_morph_delta_off        = 0u;
    uint32_t      max_morph_weights_per_frame = 65536u;
    bool          has_any_morph_mesh          = false;
    id<MTLBuffer> material_buf                = nil;
    id<MTLBuffer> surf_program_buf            = nil; // Shared: AeSurfProgram256[max_materials]

    // C11 Persistent GPU-Driven SoA & Culling Buffers
    id<MTLBuffer> mesh_table_buf         = nil; // Shared: AeGpuMeshDesc[max_meshes]
    id<MTLBuffer> skin_slot_mesh_buf     = nil; // Shared: uint32[max_meshes]
    id<MTLBuffer> scene_xforms_buf       = nil; // Private: AeMat3x4[max_instances]
    id<MTLBuffer> scene_prev_xforms_buf  = nil; // Private: AeMat3x4[max_instances]
    id<MTLBuffer> scene_metas_buf        = nil; // Private: AeGpuInstanceMeta[max_instances]
    id<MTLBuffer> vis_masks_buf          = nil; // Private: uint32[max_instances]
    id<MTLBuffer> mesh_buckets_buf       = nil; // Private: uint32[max_meshes * 4]
    id<MTLBuffer> bucket_cursors_buf     = nil; // Private: uint32[max_meshes * 2]
    id<MTLBuffer> indirect_main_buf      = nil; // Private: MtlIndirectDrawSlot[max_meshes]
    id<MTLBuffer> indirect_shadow_buf    = nil; // Private: MtlIndirectDrawSlot[max_meshes]
    id<MTLBuffer> vis_main_indices_buf   = nil; // Private: uint32[max_instances]
    id<MTLBuffer> vis_shadow_indices_buf = nil; // Private: uint32[max_instances]
    id<MTLBuffer> skin_slot_pose_buf     = nil; // Private: uint32[max_meshes]
    id<MTLBuffer> skin_jobs_buf          = nil; // Private: AeGpuSkinJob[max_meshes]
    id<MTLBuffer> cull_stats_buf         = nil; // Shared: AeGpuCullStats
    id<MTLBuffer> skin_dispatch_buf      = nil; // Private: MtlDispatchArgs
    id<MTLBuffer> light_view_buf         = nil; // Private: float4[T1_MAX_LIGHTS] (32 KiB L2-hot)
    id<MTLBuffer> cluster_grid_buf       = nil; // Private: ClusterGridHostHeader
    id<MTLBuffer> ui_tile_buf            = nil; // Private: 2-level UI tile buffer (size-dependent)
    // Local Light Shadow Atlas GPU Culling & Indirect Buffers
    id<MTLBuffer> local_vis_masks_buf    = nil; // Private: uint2[max_instances]
    id<MTLBuffer> local_mesh_buckets_buf = nil; // Private: uint2[max_meshes]
    id<MTLBuffer> local_cursors_buf      = nil; // Private: uint32[max_meshes]
    id<MTLBuffer> local_indirect_buf     = nil; // Private: MtlIndirectDrawSlot[max_meshes]
    id<MTLBuffer> local_shadow_pairs_buf = nil; // Private: uint32[max_local_shadow_pairs]
    uint32_t      max_local_shadow_pairs = 65536u;

    // On-demand readback buffers (MTLStorageModeShared, lazily allocated)
    id<MTLBuffer> rb_color           = nil;
    id<MTLBuffer> rb_object_id       = nil;
    id<MTLBuffer> rb_depth           = nil;
    id<MTLBuffer> rb_shadow_mask     = nil;
    id<MTLBuffer> rb_octn_flags      = nil;
    id<MTLBuffer> rb_inspect_ui_id   = nil;
    id<MTLBuffer> rb_inspect_ui_hits = nil;

    // Dynamic per-frame 3-Ring buffers
    std::vector<std::unique_ptr<FrameRingSlot>> ring;

    // Render targets
    id<MTLTexture> rt_csm_depth          = nil; // 2048x2048x3 Depth32Float (Private)
    id<MTLTexture> rt_local_shadow_atlas = nil; // 4096x4096 2D Depth32Float (Private, 8x8 x 512px)
    id<MTLTexture> rt_depth        = nil; // WxH Depth32Float (Private, stored for SSCS & readback)
    id<MTLTexture> rt_object_id    = nil; // WxH R32Uint (Private, stored for SSCS & readback)
    id<MTLTexture> rt_albedo_metal = nil; // WxH RGBA16Float (Memoryless -> 0 DRAM!)
    id<MTLTexture> rt_normal_rough = nil; // WxH RGBA16Float (Memoryless -> 0 DRAM!)
    id<MTLTexture> rt_emissive_ao  = nil; // WxH RGBA16Float (Memoryless -> 0 DRAM!)
    id<MTLTexture> rt_color_out      = nil; // WxH RGBA8Unorm (Private, RT + read_write compute + present)
    id<MTLTexture> rt_shadow_mask    = nil; // WxH R32Float (Private, RT + read_write SSCS compute)
    id<MTLTexture> rt_octn_flags_memless = nil; // WxH R32Uint (Memoryless -> 0 DRAM when SSCS/inspect off!)
    id<MTLTexture> rt_octn_flags         = nil; // WxH R32Uint (Lazy Private, allocated for SSCS or inspect)
    id<MTLTexture> rt_inspect_ui_id      = nil; // WxH R32Uint (Lazy Private, UI inspect packed ID)
    id<MTLTexture> rt_inspect_ui_hits    = nil; // WxH R32Uint (Lazy Private, UI inspect hit count)
    id<MTLTexture> rt_motion_memless     = nil; // WxH RG16Float (Memoryless -> 0 DRAM when TAA off!)
    id<MTLTexture> rt_motion_taa         = nil; // WxH RG16Float (Lazy Private, allocated only when TAA enabled)
    bool           taa_motion_bufs_allocated = false;
    bool           inspect_enabled_flag      = false;
    bool           store_world_normal_flag   = false;
    bool           validation_requested_flag = false;
    bool           validation_active_flag    = false;

    // Material (16,384 bindless argument buffer) & UI texture tables
    id<MTLTexture>                                default_white_tex    = nil;
    id<MTLBuffer>                                 bindless_tex_arg_buf = nil; // MTLResourceID[16384] (128 KiB Shared)
    std::vector<MTLResourceID>                    cpu_bindless_rids;
    std::vector<id<MTLTexture>>                   mat_textures;
    std::vector<uint32_t>                         mat_texture_gens;
    std::vector<uint8_t>                          mat_texture_alive;
    std::vector<uint32_t>                         free_mat_texture_slots;
    std::vector<__unsafe_unretained id<MTLResource>> mat_tex_res_list;
    std::array<id<MTLTexture>, T1_MAX_UI_TEXTURES> ui_textures{};
    std::vector<id<MTLHeap>>                      heaps;

    void rebuild_mat_tex_res_list() {
        mat_tex_res_list.clear();
        if (default_white_tex != nil) {
            mat_tex_res_list.push_back(default_white_tex);
        }
        for (size_t i = 0u; i < mat_textures.size(); ++i) {
            if (i < mat_texture_alive.size() && mat_texture_alive[i] && mat_textures[i] != nil) {
                mat_tex_res_list.push_back(mat_textures[i]);
            }
        }
    }

    // Scene bookkeeping
    struct FreeBufferSlice {
        uint32_t offset = 0u;
        uint32_t count  = 0u;
    };
    static void return_free_slice(std::vector<FreeBufferSlice>& pool, uint32_t& next_bump,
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
    static bool alloc_buffer_slice(std::vector<FreeBufferSlice>& pool, uint32_t& next_bump, uint32_t max_cap,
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

    uint32_t next_vertex_offset = 0u;
    uint32_t next_index_offset  = 0u;
    uint32_t next_skin_bind_off = 0u;

    std::vector<uint32_t>              free_mesh_slots;
    std::vector<uint32_t>              free_skin_slots;
    std::vector<FreeBufferSlice>       free_vbo_slices;
    std::vector<FreeBufferSlice>       free_ibo_slices;
    std::vector<FreeBufferSlice>       free_skin_bind_slices;
    std::vector<FreeBufferSlice>       free_morph_delta_slices;
    std::vector<AeGpuMeshDesc>         cpu_mesh_table;
    std::vector<T1MetalMeshAllocation> meshes;
    std::vector<T1SkinMeshSlot>        skin_meshes;
    std::vector<T1PbrMaterial>         materials;
    std::vector<AeMat3x4>              soa_xforms_cache;
    std::vector<AeGpuInstanceMeta>     soa_metas_cache;
    std::unordered_map<uint32_t, std::vector<float>> prev_morph_weights_by_mesh;

    // (instance_id, generation) history for motion-vector velocity cut on slot reuse
    std::unordered_map<uint32_t, uint32_t>     instance_prev_generation;
    std::vector<std::pair<uint32_t, uint32_t>> scratch_inst_gens;
    uint64_t                                   velocity_cut_count = 0u;

    // 3-Frames-In-Flight deferred GPU asset reclaim queue
    struct DeferredAssetReclaim {
        uint64_t       retire_frame     = 0u;
        uint64_t       retire_gpu_seq   = 0u;
        uint32_t       mesh_slot        = T1_INVALID_INDEX;
        uint32_t       skin_slot        = T1_INVALID_INDEX;
        uint32_t       vbo_offset       = 0u;
        uint32_t       vbo_capacity     = 0u;
        uint32_t       ibo_offset       = 0u;
        uint32_t       ibo_capacity     = 0u;
        uint32_t       skin_bind_offset = 0u;
        uint32_t       skin_bind_cap    = 0u;
        uint32_t       morph_delta_off  = 0u;
        uint32_t       morph_delta_cap  = 0u;
        uint32_t       mat_tex_slot     = T1_INVALID_INDEX;
        id<MTLTexture> retired_tex      = nil;
    };
    struct SkinnedGeomLease {
        uint32_t ibo_offset    = 0u;
        uint32_t ibo_capacity  = 0u;
        uint32_t bind_offset   = 0u;
        uint32_t bind_capacity = 0u;
        uint32_t refcount      = 0u;
    };
    struct MorphDeltaLease {
        uint32_t offset   = 0u;
        uint32_t capacity = 0u;
        uint32_t refcount = 0u;
    };
    std::vector<SkinnedGeomLease> skinned_geom_leases;
    std::vector<uint32_t>         free_skinned_geom_leases;
    std::vector<MorphDeltaLease>  morph_delta_leases;
    std::vector<uint32_t>         free_morph_delta_leases;

    uint32_t alloc_skinned_geom_lease(uint32_t ibo_off, uint32_t ibo_cap, uint32_t bind_off, uint32_t bind_cap) {
        SkinnedGeomLease lease{};
        lease.ibo_offset    = ibo_off;
        lease.ibo_capacity  = ibo_cap;
        lease.bind_offset   = bind_off;
        lease.bind_capacity = bind_cap;
        lease.refcount      = 1u;
        if (!free_skinned_geom_leases.empty()) {
            const uint32_t id = free_skinned_geom_leases.back();
            free_skinned_geom_leases.pop_back();
            skinned_geom_leases[id] = lease;
            return id;
        }
        const uint32_t id = static_cast<uint32_t>(skinned_geom_leases.size());
        skinned_geom_leases.push_back(lease);
        return id;
    }
    void retain_skinned_geom_lease(uint32_t lease_id) {
        if (lease_id < skinned_geom_leases.size() && skinned_geom_leases[lease_id].refcount > 0u) {
            ++skinned_geom_leases[lease_id].refcount;
        }
    }
    void release_skinned_geom_lease(uint32_t& lease_id, DeferredAssetReclaim& out_reclaim) {
        if (lease_id >= skinned_geom_leases.size()) {
            lease_id = T1_INVALID_INDEX;
            return;
        }
        auto& lease = skinned_geom_leases[lease_id];
        if (lease.refcount > 0u) {
            --lease.refcount;
            if (lease.refcount == 0u) {
                out_reclaim.ibo_offset       = lease.ibo_offset;
                out_reclaim.ibo_capacity     = lease.ibo_capacity;
                out_reclaim.skin_bind_offset = lease.bind_offset;
                out_reclaim.skin_bind_cap    = lease.bind_capacity;
                lease = SkinnedGeomLease{};
                free_skinned_geom_leases.push_back(lease_id);
            }
        }
        lease_id = T1_INVALID_INDEX;
    }
    uint32_t alloc_morph_delta_lease(uint32_t offset, uint32_t capacity) {
        if (capacity == 0u) return T1_INVALID_INDEX;
        MorphDeltaLease lease{};
        lease.offset   = offset;
        lease.capacity = capacity;
        lease.refcount = 1u;
        if (!free_morph_delta_leases.empty()) {
            const uint32_t id = free_morph_delta_leases.back();
            free_morph_delta_leases.pop_back();
            morph_delta_leases[id] = lease;
            return id;
        }
        const uint32_t id = static_cast<uint32_t>(morph_delta_leases.size());
        morph_delta_leases.push_back(lease);
        return id;
    }
    void retain_morph_delta_lease(uint32_t lease_id) {
        if (lease_id < morph_delta_leases.size() && morph_delta_leases[lease_id].refcount > 0u) {
            ++morph_delta_leases[lease_id].refcount;
        }
    }
    void release_morph_delta_lease(uint32_t& lease_id, DeferredAssetReclaim* out_reclaim) {
        if (lease_id >= morph_delta_leases.size()) {
            lease_id = T1_INVALID_INDEX;
            return;
        }
        auto& lease = morph_delta_leases[lease_id];
        if (lease.refcount > 0u) {
            --lease.refcount;
            if (lease.refcount == 0u) {
                if (lease.capacity > 0u) {
                    if (out_reclaim != nullptr) {
                        out_reclaim->morph_delta_off = lease.offset;
                        out_reclaim->morph_delta_cap = lease.capacity;
                    } else {
                        DeferredAssetReclaim d{};
                        d.retire_frame    = frame_counter + deferred_frame_window();
                        d.retire_gpu_seq  = async->lifetime_frames_submitted.load(std::memory_order_acquire);
                        d.morph_delta_off = lease.offset;
                        d.morph_delta_cap = lease.capacity;
                        deferred_reclaims.push_back(std::move(d));
                        ++total_deferred_enqueued;
                    }
                }
                lease = MorphDeltaLease{};
                free_morph_delta_leases.push_back(lease_id);
            }
        }
        lease_id = T1_INVALID_INDEX;
    }

    std::vector<DeferredAssetReclaim> deferred_reclaims;
    uint64_t                          total_deferred_enqueued  = 0u;
    uint64_t                          total_deferred_reclaimed = 0u;
    uint64_t                          stale_handle_rejections  = 0u;

    static constexpr uint32_t next_asset_gen(uint32_t g) noexcept {
        return (g == 0u || g >= 0x0FFFu) ? 1u : (g + 1u);
    }
    uint32_t deferred_frame_window() const noexcept {
        return std::max<uint32_t>(cfg.frames_in_flight, 3u);
    }
    void reclaim_deferred_resources_internal(bool force_all) {
        const uint64_t completed_seq = force_all ? UINT64_MAX : async->lifetime_frames_completed.load(std::memory_order_acquire);
        const uint64_t cur_frame     = force_all ? UINT64_MAX : frame_counter;
        size_t write_idx = 0u;
        for (size_t i = 0u; i < deferred_reclaims.size(); ++i) {
            auto& item = deferred_reclaims[i];
            const bool ready = force_all || (cur_frame >= item.retire_frame && completed_seq >= item.retire_gpu_seq);
            if (!ready) {
                if (write_idx != i) deferred_reclaims[write_idx] = std::move(item);
                ++write_idx;
                continue;
            }
            if (item.vbo_capacity > 0u) {
                return_free_slice(free_vbo_slices, next_vertex_offset, item.vbo_offset, item.vbo_capacity);
            }
            if (item.ibo_capacity > 0u) {
                return_free_slice(free_ibo_slices, next_index_offset, item.ibo_offset, item.ibo_capacity);
            }
            if (item.skin_bind_cap > 0u) {
                return_free_slice(free_skin_bind_slices, next_skin_bind_off, item.skin_bind_offset, item.skin_bind_cap);
            }
            if (item.morph_delta_cap > 0u) {
                return_free_slice(free_morph_delta_slices, next_morph_delta_off, item.morph_delta_off, item.morph_delta_cap);
            }
            if (item.skin_slot != T1_INVALID_INDEX && item.skin_slot < skin_meshes.size()) {
                auto it = std::lower_bound(free_skin_slots.begin(), free_skin_slots.end(), item.skin_slot);
                if (it == free_skin_slots.end() || *it != item.skin_slot) {
                    free_skin_slots.insert(it, item.skin_slot);
                }
            }
            if (item.mesh_slot != T1_INVALID_INDEX && item.mesh_slot < meshes.size()) {
                meshes[item.mesh_slot].pending_retire = false;
                auto it = std::lower_bound(free_mesh_slots.begin(), free_mesh_slots.end(), item.mesh_slot);
                if (it == free_mesh_slots.end() || *it != item.mesh_slot) {
                    free_mesh_slots.insert(it, item.mesh_slot);
                }
            }
            item.retired_tex = nil;
            if (item.mat_tex_slot != T1_INVALID_INDEX && item.mat_tex_slot < mat_textures.size()) {
                auto it = std::lower_bound(free_mat_texture_slots.begin(), free_mat_texture_slots.end(), item.mat_tex_slot);
                if (it == free_mat_texture_slots.end() || *it != item.mat_tex_slot) {
                    free_mat_texture_slots.insert(it, item.mat_tex_slot);
                }
            }
            ++total_deferred_reclaimed;
        }
        deferred_reclaims.resize(write_idx);
    }

    void record_resource_error(const std::string& msg, std::string* out_error = nullptr) {
        last_error = msg;
        ++resource_error_count;
        if (out_error) *out_error = msg;
    }

    T1BlendMode resolve_effective_blend_mode(uint32_t mat_id) const noexcept {
        if (mat_id >= materials.size()) return T1BlendMode::Opaque;
        const T1PbrMaterial& mat = materials[mat_id];
        if (mat.custom_shader_slot >= 1u && mat.custom_shader_slot <= T1_MAX_CUSTOM_MATERIAL_SLOTS &&
            (active_custom_mat_slot_mask & (1u << mat.custom_shader_slot)) != 0u) {
            const T1BlendMode cbm = custom_mat_slots[mat.custom_shader_slot].blend_mode;
            if (cbm != T1BlendMode::Opaque) return cbm;
        }
        if (static_cast<uint32_t>(mat.blend_mode) <= static_cast<uint32_t>(T1BlendMode::WeightedOit)) {
            return mat.blend_mode;
        }
        return T1BlendMode::Opaque;
    }

    // Timestamp pair indices in MTLCounterSampleBuffer (40 samples = 20 pairs)
    enum TsPair : uint32_t {
        kTsCull        = 0u,
        kTsSkin        = 1u,
        kTsCluster     = 2u,
        kTsUiBin       = 3u,
        kTsCsm0        = 4u,
        kTsCsm1        = 5u,
        kTsCsm2        = 6u,
        kTsLocalShadow = 7u,
        kTsRaster      = 8u,
        kTsShade       = 9u,
        kTsTransAlpha  = 10u,
        kTsTransWboit  = 11u,
        kTsWboitRes    = 12u,
        kTsTaa         = 13u,
        kTsTonemapFs   = 14u,
        kTsSscs        = 15u,
        kTsPostFsFxaa  = 16u,
        kTsUi          = 17u,
        kTsCopy        = 18u,
        kTsPairCount   = 19u,
    };

    T1MetalPassTimings resolve_counter_timings(id<MTLCounterSampleBuffer> ts_buf,
                                               uint64_t active_mask,
                                               double total_gpu_ms) const {
        T1MetalPassTimings pt{};
        if (!ts_buf || !ts_counters_supported || active_mask == 0u || !(gpu_ms_per_tick > 0.0)) {
            return pt;
        }
        NSData* resolved = [ts_buf resolveCounterRange:NSMakeRange(0, kTsPairCount * 2u)];
        if (!resolved || [resolved length] < sizeof(MTLCounterResultTimestamp) * kTsPairCount * 2u) {
            return pt;
        }
        const auto* samples = static_cast<const MTLCounterResultTimestamp*>([resolved bytes]);
        auto pair_ms = [&](TsPair p) -> double {
            if ((active_mask & (1ULL << static_cast<uint32_t>(p))) == 0u) return 0.0;
            const uint64_t t0 = samples[static_cast<uint32_t>(p) * 2u + 0u].timestamp;
            const uint64_t t1 = samples[static_cast<uint32_t>(p) * 2u + 1u].timestamp;
            if (t0 == MTLCounterErrorValue || t1 == MTLCounterErrorValue || t1 <= t0) return 0.0;
            return static_cast<double>(t1 - t0) * gpu_ms_per_tick;
        };
        pt.cull_ms        = pair_ms(kTsCull);
        pt.skin_ms        = pair_ms(kTsSkin);
        pt.cluster_ms     = pair_ms(kTsCluster);
        pt.ui_bin_ms      = pair_ms(kTsUiBin);
        pt.csm_ms         = pair_ms(kTsCsm0) + pair_ms(kTsCsm1) + pair_ms(kTsCsm2) + pair_ms(kTsLocalShadow);
        pt.raster_ms      = pair_ms(kTsRaster);
        pt.shade_ms       = pair_ms(kTsShade) + pair_ms(kTsSscs);
        pt.translucent_ms = pair_ms(kTsTransAlpha) + pair_ms(kTsTransWboit) + pair_ms(kTsWboitRes);
        pt.post_aa_ms     = pair_ms(kTsTaa) + pair_ms(kTsTonemapFs) + pair_ms(kTsPostFsFxaa);
        pt.ui_ms          = pair_ms(kTsUi);
        pt.copy_ms        = pair_ms(kTsCopy);

        // Sanity guard against anomalous tick jumps (>10x command buffer GPU duration)
        if (total_gpu_ms > 0.0) {
            const double sum = pt.cull_ms + pt.skin_ms + pt.cluster_ms + pt.ui_bin_ms +
                               pt.csm_ms + pt.raster_ms + pt.shade_ms + pt.translucent_ms +
                               pt.post_aa_ms + pt.ui_ms + pt.copy_ms;
            if (sum > total_gpu_ms * 10.0) {
                const double scale = total_gpu_ms / sum;
                pt.cull_ms *= scale; pt.skin_ms *= scale; pt.cluster_ms *= scale;
                pt.ui_bin_ms *= scale; pt.csm_ms *= scale; pt.raster_ms *= scale;
                pt.shade_ms *= scale; pt.translucent_ms *= scale; pt.post_aa_ms *= scale;
                pt.ui_ms *= scale; pt.copy_ms *= scale;
            }
        }
        return pt;
    }

    static void apply_pass_timings(T1FrameStats& st, const T1MetalPassTimings& pt) noexcept {
        st.cull_gpu_ms        = pt.cull_ms;
        st.skin_gpu_ms        = pt.skin_ms;
        st.cluster_gpu_ms     = pt.cluster_ms;
        st.ui_bin_gpu_ms      = pt.ui_bin_ms;
        st.csm_gpu_ms         = pt.csm_ms;
        st.raster_gpu_ms      = pt.raster_ms;
        st.shade_gpu_ms       = pt.shade_ms;
        st.translucent_gpu_ms = pt.translucent_ms;
        st.taa_upscale_gpu_ms = pt.post_aa_ms;
        st.ui_gpu_ms          = pt.ui_ms;
        st.copy_gpu_ms        = pt.copy_ms;
    }

    bool create_size_dependent_targets(uint32_t w, uint32_t h, std::string& out_error) {
        if (w == 0u || h == 0u) {
            out_error = "Invalid render target dimensions (0)";
            return false;
        }
        auto make_rt = [&](MTLPixelFormat fmt, MTLStorageMode smode, MTLTextureUsage usage, NSString* label) -> id<MTLTexture> {
            MTLTextureDescriptor* td = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:fmt width:w height:h mipmapped:NO];
            td.storageMode = smode;
            td.usage       = usage;
            id<MTLTexture> t = [device newTextureWithDescriptor:td];
            t.label = label;
            return t;
        };
        const MTLStorageMode transient_mode = memoryless_active ? MTLStorageModeMemoryless : MTLStorageModePrivate;
        rt_depth        = make_rt(MTLPixelFormatDepth32Float, MTLStorageModePrivate, MTLTextureUsageRenderTarget | MTLTextureUsageShaderRead, @"t1_rt_depth");
        rt_object_id    = make_rt(MTLPixelFormatR32Uint,      MTLStorageModePrivate, MTLTextureUsageRenderTarget | MTLTextureUsageShaderRead, @"t1_rt_object_id");
        rt_albedo_metal = make_rt(MTLPixelFormatRGBA16Float,  transient_mode,        MTLTextureUsageRenderTarget, @"t1_rt_albedo_metal_memoryless");
        rt_normal_rough = make_rt(MTLPixelFormatRGBA16Float,  transient_mode,        MTLTextureUsageRenderTarget, @"t1_rt_normal_rough_memoryless");
        rt_emissive_ao  = make_rt(MTLPixelFormatRGBA16Float,  transient_mode,        MTLTextureUsageRenderTarget, @"t1_rt_emissive_ao_memoryless");
        rt_color_out          = make_rt(MTLPixelFormatRGBA8Unorm,   MTLStorageModePrivate, MTLTextureUsageRenderTarget | MTLTextureUsageShaderRead | MTLTextureUsageShaderWrite, @"t1_rt_color_out");
        rt_shadow_mask        = make_rt(MTLPixelFormatR32Float,     MTLStorageModePrivate, MTLTextureUsageRenderTarget | MTLTextureUsageShaderRead | MTLTextureUsageShaderWrite, @"t1_rt_shadow_mask");
        rt_octn_flags_memless = make_rt(MTLPixelFormatR32Uint,      transient_mode,        MTLTextureUsageRenderTarget, @"t1_rt_octn_flags_memoryless");
        rt_motion_memless     = make_rt(MTLPixelFormatRG16Float,    transient_mode,        MTLTextureUsageRenderTarget, @"t1_rt_motion_memoryless");

        const uint32_t tiles_x = (w + T1_UI_TILE_SIZE - 1u) / T1_UI_TILE_SIZE;
        const uint32_t tiles_y = (h + T1_UI_TILE_SIZE - 1u) / T1_UI_TILE_SIZE;
        const uint64_t ui_tile_u32s = 4u + static_cast<uint64_t>(tiles_x) * tiles_y * (2u + T1_UI_TILE_MAX_CMDS);
        ui_tile_buf = [device newBufferWithLength:ui_tile_u32s * sizeof(uint32_t) options:MTLResourceStorageModePrivate];
        ui_tile_buf.label = @"t1_ui_tile_buf";

        if (rb_color != nil) {
            rb_color = nil; rb_object_id = nil; rb_depth = nil; rb_shadow_mask = nil;
            ensure_readback_buffers(w, h);
        }
        if (rb_octn_flags != nil || rb_inspect_ui_id != nil || rb_inspect_ui_hits != nil) {
            rb_octn_flags = nil; rb_inspect_ui_id = nil; rb_inspect_ui_hits = nil;
        }
        if (rt_inspect_ui_id != nil || rt_inspect_ui_hits != nil) {
            rt_inspect_ui_id = nil; rt_inspect_ui_hits = nil;
            ensure_inspect_targets();
        }
        if (rt_post_scratch != nil) {
            rt_post_scratch = make_rt(MTLPixelFormatRGBA8Unorm, MTLStorageModePrivate,
                                      MTLTextureUsageRenderTarget | MTLTextureUsageShaderRead | MTLTextureUsageShaderWrite,
                                      @"t1_rt_post_scratch");
        }
        if (rt_octn_flags != nil) {
            rt_octn_flags = make_rt(MTLPixelFormatR32Uint, MTLStorageModePrivate,
                                    MTLTextureUsageRenderTarget | MTLTextureUsageShaderRead,
                                    @"t1_rt_octn_flags");
        }
        if (rt_hdr_color != nil) {
            rt_hdr_color = make_rt(MTLPixelFormatRGBA16Float, MTLStorageModePrivate,
                                   MTLTextureUsageRenderTarget | MTLTextureUsageShaderRead | MTLTextureUsageShaderWrite,
                                   @"t1_rt_hdr_color");
        }
        if (rt_wboit_accum != nil) {
            rt_wboit_accum  = make_rt(MTLPixelFormatRGBA16Float, MTLStorageModePrivate,
                                      MTLTextureUsageRenderTarget | MTLTextureUsageShaderRead, @"t1_rt_wboit_accum");
            rt_wboit_reveal = make_rt(MTLPixelFormatR16Float, MTLStorageModePrivate,
                                      MTLTextureUsageRenderTarget | MTLTextureUsageShaderRead, @"t1_rt_wboit_reveal");
        }
        if (rt_taa_hist[0] != nil) {
            rt_taa_hist[0] = make_rt(MTLPixelFormatRGBA16Float, MTLStorageModePrivate,
                                     MTLTextureUsageRenderTarget | MTLTextureUsageShaderRead, @"t1_rt_taa_hist0");
            rt_taa_hist[1] = make_rt(MTLPixelFormatRGBA16Float, MTLStorageModePrivate,
                                     MTLTextureUsageRenderTarget | MTLTextureUsageShaderRead, @"t1_rt_taa_hist1");
            rt_prev_depth  = make_rt(MTLPixelFormatDepth32Float, MTLStorageModePrivate,
                                     MTLTextureUsageShaderRead, @"t1_rt_prev_depth");
            rt_motion_taa  = make_rt(MTLPixelFormatRG16Float, MTLStorageModePrivate,
                                     MTLTextureUsageRenderTarget | MTLTextureUsageShaderRead, @"t1_rt_motion_taa");
        }
        taa_history_valid = false;
        if (!rt_depth || !rt_object_id || !rt_albedo_metal || !rt_normal_rough ||
            !rt_emissive_ao || !rt_color_out || !rt_shadow_mask || !rt_octn_flags_memless ||
            !rt_motion_memless || !ui_tile_buf) {
            out_error = "Failed to allocate size-dependent Metal render targets";
            return false;
        }
        return true;
    }

    id<MTLRenderPipelineState> get_or_create_raster_c11_pso(bool alpha_mask,
                                                            bool filter_custom,
                                                            bool hdr_c5,
                                                            bool has_double_sided,
                                                            bool has_surf_program,
                                                            bool has_micro_detail,
                                                            bool inspect_mode = false,
                                                            std::string* out_error = nullptr) {
        const uint32_t key = (alpha_mask ? 1u : 0u) |
                             (filter_custom ? 2u : 0u) |
                             (hdr_c5 ? 4u : 0u) |
                             (has_double_sided ? 8u : 0u) |
                             (has_surf_program ? 16u : 0u) |
                             (has_micro_detail ? 32u : 0u) |
                             (inspect_mode ? 64u : 0u);
        if (pipe_raster_c11_cache[key] != nil) return pipe_raster_c11_cache[key];

        MTLFunctionConstantValues* fc = [[MTLFunctionConstantValues alloc] init];
        [fc setConstantValue:&alpha_mask type:MTLDataTypeBool atIndex:0];
        [fc setConstantValue:&filter_custom type:MTLDataTypeBool atIndex:1];
        [fc setConstantValue:&has_double_sided type:MTLDataTypeBool atIndex:3];
        [fc setConstantValue:&has_surf_program type:MTLDataTypeBool atIndex:4];
        [fc setConstantValue:&has_micro_detail type:MTLDataTypeBool atIndex:6];
        [fc setConstantValue:&inspect_mode type:MTLDataTypeBool atIndex:7];
        NSError* ferr = nil;
        id<MTLFunction> ffn = [lib newFunctionWithName:@"t1_c11_raster_frag" constantValues:fc error:&ferr];
        if (!ffn) {
            record_resource_error(std::string("TBDR Raster frag fn failed: ") +
                                      (ferr ? [[ferr localizedDescription] UTF8String] : ""),
                                  out_error);
            return nil;
        }
        MTLRenderPipelineDescriptor* rpd = [[MTLRenderPipelineDescriptor alloc] init];
        rpd.label            = [NSString stringWithFormat:@"t1_c11_tbdr_raster_k%u", key];
        rpd.vertexFunction   = [lib newFunctionWithName:@"t1_c11_raster_vert"];
        rpd.fragmentFunction = ffn;
        rpd.colorAttachments[0].pixelFormat = MTLPixelFormatRGBA16Float; // Memoryless Albedo+Metal
        rpd.colorAttachments[1].pixelFormat = MTLPixelFormatRGBA16Float; // Memoryless Normal+Rough
        rpd.colorAttachments[2].pixelFormat = MTLPixelFormatRGBA16Float; // Memoryless Emissive+AO
        rpd.colorAttachments[3].pixelFormat = MTLPixelFormatR32Uint;     // Persistent ObjectID
        rpd.colorAttachments[4].pixelFormat = MTLPixelFormatR32Float;    // Depth copy -> ShadowMask
        rpd.colorAttachments[5].pixelFormat = hdr_c5 ? MTLPixelFormatRGBA16Float : MTLPixelFormatRGBA8Unorm;
        rpd.colorAttachments[5].writeMask   = MTLColorWriteMaskNone;
        rpd.colorAttachments[6].pixelFormat = MTLPixelFormatR32Uint;   // Packed Oct(N) + instance flags
        rpd.colorAttachments[7].pixelFormat = MTLPixelFormatRG16Float; // Motion UV (Memoryless unless TAA)
        rpd.depthAttachmentPixelFormat      = MTLPixelFormatDepth32Float;
        NSError* perr = nil;
        id<MTLRenderPipelineState> pso = [device newRenderPipelineStateWithDescriptor:rpd error:&perr];
        if (!pso) {
            record_resource_error(std::string("TBDR Raster PSO failed: ") +
                                      (perr ? [[perr localizedDescription] UTF8String] : ""),
                                  out_error);
            return nil;
        }
        pipe_raster_c11_cache[key] = pso;
        return pso;
    }

    MTLCompileOptions* make_compile_options() const {
        MTLCompileOptions* compile_opts = [[MTLCompileOptions alloc] init];
        if (@available(macOS 15.0, *)) {
            compile_opts.mathMode = MTLMathModeSafe;
            compile_opts.mathFloatingPointFunctions = MTLMathFloatingPointFunctionsFast;
        } else {
#pragma clang diagnostic push
#pragma clang diagnostic ignored "-Wdeprecated-declarations"
            compile_opts.fastMathEnabled = NO;
#pragma clang diagnostic pop
        }
        return compile_opts;
    }

    void ensure_post_scratch_target() {
        const uint32_t w = cfg.width, h = cfg.height;
        if (rt_post_scratch == nil || rt_post_scratch.width != w || rt_post_scratch.height != h) {
            MTLTextureDescriptor* td = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatRGBA8Unorm width:w height:h mipmapped:NO];
            td.storageMode = MTLStorageModePrivate;
            td.usage       = MTLTextureUsageRenderTarget | MTLTextureUsageShaderRead | MTLTextureUsageShaderWrite;
            rt_post_scratch = [device newTextureWithDescriptor:td];
            rt_post_scratch.label = @"t1_rt_post_scratch";
        }
    }

    void ensure_octn_flags_target() {
        const uint32_t w = cfg.width, h = cfg.height;
        if (rt_octn_flags == nil || rt_octn_flags.width != w || rt_octn_flags.height != h) {
            MTLTextureDescriptor* td = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatR32Uint width:w height:h mipmapped:NO];
            td.storageMode = MTLStorageModePrivate;
            td.usage       = MTLTextureUsageRenderTarget | MTLTextureUsageShaderRead;
            rt_octn_flags = [device newTextureWithDescriptor:td];
            rt_octn_flags.label = @"t1_rt_octn_flags";
        }
    }

    void ensure_inspect_targets() {
        const uint32_t w = cfg.width, h = cfg.height;
        ensure_octn_flags_target();
        if (rt_inspect_ui_id == nil || rt_inspect_ui_id.width != w || rt_inspect_ui_id.height != h) {
            MTLTextureDescriptor* td = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatR32Uint width:w height:h mipmapped:NO];
            td.storageMode = MTLStorageModePrivate;
            td.usage       = MTLTextureUsageShaderWrite | MTLTextureUsageShaderRead;
            rt_inspect_ui_id = [device newTextureWithDescriptor:td];
            rt_inspect_ui_id.label = @"t1_rt_inspect_ui_id";
        }
        if (rt_inspect_ui_hits == nil || rt_inspect_ui_hits.width != w || rt_inspect_ui_hits.height != h) {
            MTLTextureDescriptor* td = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatR32Uint width:w height:h mipmapped:NO];
            td.storageMode = MTLStorageModePrivate;
            td.usage       = MTLTextureUsageShaderWrite | MTLTextureUsageShaderRead;
            rt_inspect_ui_hits = [device newTextureWithDescriptor:td];
            rt_inspect_ui_hits.label = @"t1_rt_inspect_ui_hits";
        }
    }

    void ensure_inspect_readback_buffers(uint32_t w, uint32_t h) {
        const uint64_t px_bytes = static_cast<uint64_t>(w) * h * 4u;
        if (rb_octn_flags != nil && [rb_octn_flags length] >= px_bytes &&
            rb_inspect_ui_id != nil && [rb_inspect_ui_id length] >= px_bytes &&
            rb_inspect_ui_hits != nil && [rb_inspect_ui_hits length] >= px_bytes) {
            return;
        }
        rb_octn_flags      = [device newBufferWithLength:px_bytes options:MTLResourceStorageModeShared];
        rb_inspect_ui_id   = [device newBufferWithLength:px_bytes options:MTLResourceStorageModeShared];
        rb_inspect_ui_hits = [device newBufferWithLength:px_bytes options:MTLResourceStorageModeShared];
        rb_octn_flags.label      = @"t1_rb_octn_flags";
        rb_inspect_ui_id.label   = @"t1_rb_inspect_ui_id";
        rb_inspect_ui_hits.label = @"t1_rb_inspect_ui_hits";
    }

    void ensure_hdr_target() {
        const uint32_t w = cfg.width, h = cfg.height;
        if (rt_hdr_color == nil || rt_hdr_color.width != w || rt_hdr_color.height != h) {
            MTLTextureDescriptor* td = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatRGBA16Float width:w height:h mipmapped:NO];
            td.storageMode = MTLStorageModePrivate;
            td.usage       = MTLTextureUsageRenderTarget | MTLTextureUsageShaderRead | MTLTextureUsageShaderWrite;
            rt_hdr_color = [device newTextureWithDescriptor:td];
            rt_hdr_color.label = @"t1_rt_hdr_color";
        }
    }

    void ensure_wboit_targets() {
        const uint32_t w = cfg.width, h = cfg.height;
        if (rt_wboit_accum == nil || rt_wboit_accum.width != w || rt_wboit_accum.height != h) {
            MTLTextureDescriptor* td0 = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatRGBA16Float width:w height:h mipmapped:NO];
            td0.storageMode = MTLStorageModePrivate;
            td0.usage       = MTLTextureUsageRenderTarget | MTLTextureUsageShaderRead;
            rt_wboit_accum = [device newTextureWithDescriptor:td0];
            rt_wboit_accum.label = @"t1_rt_wboit_accum";

            MTLTextureDescriptor* td1 = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatR16Float width:w height:h mipmapped:NO];
            td1.storageMode = MTLStorageModePrivate;
            td1.usage       = MTLTextureUsageRenderTarget | MTLTextureUsageShaderRead;
            rt_wboit_reveal = [device newTextureWithDescriptor:td1];
            rt_wboit_reveal.label = @"t1_rt_wboit_reveal";
        }
    }

    void ensure_taa_targets() {
        const uint32_t w = cfg.width, h = cfg.height;
        if (rt_taa_hist[0] == nil || rt_taa_hist[0].width != w || rt_taa_hist[0].height != h) {
            for (int i = 0; i < 2; ++i) {
                MTLTextureDescriptor* td = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatRGBA16Float width:w height:h mipmapped:NO];
                td.storageMode = MTLStorageModePrivate;
                td.usage       = MTLTextureUsageRenderTarget | MTLTextureUsageShaderRead;
                rt_taa_hist[i] = [device newTextureWithDescriptor:td];
                rt_taa_hist[i].label = (i == 0) ? @"t1_rt_taa_hist0" : @"t1_rt_taa_hist1";
            }
            MTLTextureDescriptor* dp = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatDepth32Float width:w height:h mipmapped:NO];
            dp.storageMode = MTLStorageModePrivate;
            dp.usage       = MTLTextureUsageShaderRead;
            rt_prev_depth = [device newTextureWithDescriptor:dp];
            rt_prev_depth.label = @"t1_rt_prev_depth";

            MTLTextureDescriptor* md = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatRG16Float width:w height:h mipmapped:NO];
            md.storageMode = MTLStorageModePrivate;
            md.usage       = MTLTextureUsageRenderTarget | MTLTextureUsageShaderRead;
            rt_motion_taa = [device newTextureWithDescriptor:md];
            rt_motion_taa.label = @"t1_rt_motion_taa";
            taa_history_valid = false;
        }
        if (!taa_motion_bufs_allocated) {
            const uint64_t mi_cnt = cfg.max_instances;
            unified_prev_pos_buf  = [device newBufferWithLength:static_cast<uint64_t>(cfg.max_vertices) * sizeof(float) * 4u options:MTLResourceStorageModePrivate];
            scene_prev_xforms_buf = [device newBufferWithLength:mi_cnt * sizeof(AeMat3x4) options:MTLResourceStorageModePrivate];
            for (auto& r : ring) {
                r->prev_bones        = [device newBufferWithLength:static_cast<uint64_t>(cfg.max_bones_total) * sizeof(T1DualQuat) options:MTLResourceStorageModeShared];
                r->delta_prev_xforms = [device newBufferWithLength:mi_cnt * sizeof(AeMat3x4) options:MTLResourceStorageModeShared];
            }
            if (active_scene_instances > 0u) {
                id<MTLCommandBuffer> cb = [queue commandBuffer];
                id<MTLBlitCommandEncoder> blit = [cb blitCommandEncoder];
                [blit copyFromBuffer:scene_xforms_buf sourceOffset:0
                            toBuffer:scene_prev_xforms_buf destinationOffset:0
                                size:static_cast<NSUInteger>(active_scene_instances) * sizeof(AeMat3x4)];
                [blit endEncoding];
                [cb commit];
                [cb waitUntilCompleted];
            }
            taa_motion_bufs_allocated = true;
        }
    }

    void ensure_custom_fullscreen_targets(T1CustomFullscreenStage stage) {
        if (stage == T1CustomFullscreenStage::PostTonemapBeforeUi) {
            ensure_post_scratch_target();
        } else {
            ensure_hdr_target();
        }
    }

    void ensure_readback_buffers(uint32_t w, uint32_t h) {
        const uint64_t px_bytes = static_cast<uint64_t>(w) * h * 4u;
        if (rb_color != nil && [rb_color length] >= px_bytes) return;
        rb_color       = [device newBufferWithLength:px_bytes options:MTLResourceStorageModeShared];
        rb_object_id   = [device newBufferWithLength:px_bytes options:MTLResourceStorageModeShared];
        rb_depth       = [device newBufferWithLength:px_bytes options:MTLResourceStorageModeShared];
        rb_shadow_mask = [device newBufferWithLength:px_bytes options:MTLResourceStorageModeShared];
        rb_color.label       = @"t1_rb_color";
        rb_object_id.label   = @"t1_rb_object_id";
        rb_depth.label       = @"t1_rb_depth";
        rb_shadow_mask.label = @"t1_rb_shadow_mask";
    }

    id<MTLTexture> create_rgba8_texture(const uint8_t* rgba8, uint32_t w, uint32_t h, NSString* label) {
        MTLTextureDescriptor* td = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatRGBA8Unorm
                                                                                      width:w
                                                                                     height:h
                                                                                  mipmapped:NO];
        td.storageMode = MTLStorageModePrivate;
        td.usage       = MTLTextureUsageShaderRead;
        id<MTLTexture> tex = [device newTextureWithDescriptor:td];
        tex.label = label;

        const size_t row_bytes = static_cast<size_t>(w) * 4u;
        const size_t total_bytes = row_bytes * h;
        id<MTLBuffer> staging = [device newBufferWithBytes:rgba8 length:total_bytes options:MTLResourceStorageModeShared];
        id<MTLCommandBuffer> cb = [queue commandBuffer];
        id<MTLBlitCommandEncoder> blit = [cb blitCommandEncoder];
        [blit copyFromBuffer:staging
                sourceOffset:0
           sourceBytesPerRow:row_bytes
         sourceBytesPerImage:total_bytes
                  sourceSize:MTLSizeMake(w, h, 1)
                   toTexture:tex
            destinationSlice:0
            destinationLevel:0
           destinationOrigin:MTLOriginMake(0, 0, 0)];
        [blit endEncoding];
        [cb commit];
        [cb waitUntilCompleted];
        return tex;
    }

    id<MTLTexture> create_bc7_texture(const uint8_t* bc7_bytes, uint64_t byte_len,
                                      uint32_t w, uint32_t h, NSString* label,
                                      std::string* out_error = nullptr) {
        if (!bc7_bytes || w == 0u || h == 0u) {
            record_resource_error("create_bc7_texture: null data or zero dimensions", out_error);
            return nil;
        }
        const uint64_t blocks_x  = (static_cast<uint64_t>(w) + 3u) / 4u;
        const uint64_t blocks_y  = (static_cast<uint64_t>(h) + 3u) / 4u;
        const uint64_t row_bytes = blocks_x * 16u;
        const uint64_t req_bytes = row_bytes * blocks_y;
        if (byte_len < req_bytes) {
            record_resource_error("create_bc7_texture: buffer too small for BC7 dimensions (" +
                                  std::to_string(byte_len) + " < " + std::to_string(req_bytes) + ")", out_error);
            return nil;
        }
        MTLTextureDescriptor* td = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatBC7_RGBAUnorm
                                                                                      width:w
                                                                                     height:h
                                                                                  mipmapped:NO];
        td.storageMode = MTLStorageModePrivate;
        td.usage       = MTLTextureUsageShaderRead;
        id<MTLTexture> tex = [device newTextureWithDescriptor:td];
        if (!tex) {
            record_resource_error("create_bc7_texture: failed to allocate BC7 MTLTexture", out_error);
            return nil;
        }
        tex.label = label;

        id<MTLBuffer> staging = [device newBufferWithBytes:bc7_bytes length:static_cast<NSUInteger>(req_bytes) options:MTLResourceStorageModeShared];
        id<MTLCommandBuffer> cb = [queue commandBuffer];
        id<MTLBlitCommandEncoder> blit = [cb blitCommandEncoder];
        [blit copyFromBuffer:staging
                sourceOffset:0
           sourceBytesPerRow:static_cast<NSUInteger>(row_bytes)
         sourceBytesPerImage:static_cast<NSUInteger>(req_bytes)
                  sourceSize:MTLSizeMake(w, h, 1)
                   toTexture:tex
            destinationSlice:0
            destinationLevel:0
           destinationOrigin:MTLOriginMake(0, 0, 0)];
        [blit endEncoding];
        [cb commit];
        [cb waitUntilCompleted];
        return tex;
    }

    void upload_buffer_slice(id<MTLBuffer> dst, uint64_t dst_offset, const void* src, uint64_t bytes) {
        if (!dst || !src || bytes == 0u) return;
        id<MTLBuffer> staging = [device newBufferWithBytes:src length:bytes options:MTLResourceStorageModeShared];
        id<MTLCommandBuffer> cb = [queue commandBuffer];
        id<MTLBlitCommandEncoder> blit = [cb blitCommandEncoder];
        [blit copyFromBuffer:staging sourceOffset:0 toBuffer:dst destinationOffset:dst_offset size:bytes];
        [blit endEncoding];
        [cb commit];
        [cb waitUntilCompleted];
    }

    void compute_csm_matrices(const AeFrameCameraV3& cam, const T1CameraProjection& proj,
                              const float sun_dir[3], const float splits[3],
                              float out_csm_vp[3][16]) const {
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

        const float hh = std::max(proj.ortho_half_height, 0.01f);
        const float hw = hh * aspect;
        for (uint32_t c = 0; c < T1_MAX_CSM_CASCADES; ++c) {
            const Mat4 slice_p = proj.is_ortho
                ? mat4_ortho_mtl_revz(-hw, hw, -hh, hh, c_near[c], c_far[c])
                : mat4_perspective_mtl_revz(fov_rad, aspect, c_near[c], c_far[c]);
            const Mat4 slice_vp = mat4_mul(slice_p, cam_view);
            Mat4 inv_slice_vp{};
            invert_mat4_f64(slice_vp.m, inv_slice_vp.m);

            Vec3 corners[8];
            Vec3 center{0.0f, 0.0f, 0.0f};
            int idx = 0;
            for (int iz = 0; iz < 2; ++iz) {
                const float nz = (iz == 0) ? 1.0f : 0.0f;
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

            const float back_dist = radius + 28.0f;
            const Mat4 raw_lv = mat4_look_at(center + L * back_dist, center, light_up);
            const float texel_world = (2.0f * radius) / static_cast<float>(std::max(cfg.csm_resolution, 256u));
            Vec3 c_ls = mat4_transform_pt(raw_lv, center);
            c_ls.x = std::floor(c_ls.x / texel_world) * texel_world;
            c_ls.y = std::floor(c_ls.y / texel_world) * texel_world;
            Mat4 inv_lv{};
            invert_mat4_f64(raw_lv.m, inv_lv.m);
            const Vec3 snapped_center = mat4_transform_pt(inv_lv, c_ls);

            const Mat4 lv = mat4_look_at(snapped_center + L * back_dist, snapped_center, light_up);
            const Mat4 lp = mat4_ortho_mtl(-radius, radius, -radius, radius, 0.1f, back_dist + radius + 20.0f);
            const Mat4 lvp = mat4_mul(lp, lv);
            std::memcpy(out_csm_vp[c], lvp.m, sizeof(float) * 16);
        }
    }

    void build_local_shadow_table(const AeFrameCameraV3& cam,
                                  const float cam_frustum[6][4],
                                  const T1LightGpu* lights,
                                  uint32_t light_count,
                                  bool local_shadows_enabled,
                                  T1LocalShadowTableGpu& out_table,
                                  uint32_t& out_overflow_count) const {
        out_overflow_count = 0u;
        const uint32_t atlas_res = std::max(cfg.local_shadow_atlas_res, 512u);
        const uint32_t tile_res  = std::clamp(cfg.local_shadow_tile_res, 128u, atlas_res);
        const uint32_t grid      = std::max(1u, atlas_res / tile_res);
        const uint32_t max_views = std::min({cfg.max_local_shadow_views, grid * grid, T1_LOCAL_SHADOW_MAX_VIEWS});

        out_table.header[0] = 0u;
        out_table.header[1] = 0u;
        out_table.header[2] = tile_res;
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

            const uint32_t shape = (L.flags & T1_LIGHT_FLAG_AREA_SHAPE_MASK) >> T1_LIGHT_FLAG_AREA_SHAPE_SHIFT;
            float area_ext = 0.0f;
            if (shape == 2u) {
                area_ext = 0.5f * std::max(L.area_tangent_len[3], 0.0f) + std::max(L.pos_radius[3], 0.0f);
            } else if (shape == 3u) {
                const float hw = 0.5f * std::max(L.area_tangent_len[3], 0.0f);
                const float hh = 0.5f * std::max(L.area_dims[0], 0.0f);
                area_ext = std::sqrt(hw * hw + hh * hh);
            }
            const float eff_range = range + area_ext;

            const Vec3 lp{L.pos_radius[0], L.pos_radius[1], L.pos_radius[2]};
            if (!sphere_in_frustum_cpu(cam_frustum, lp, eff_range)) continue;

            const float luma = std::max(0.01f,
                0.2126f * std::max(L.color_intensity[0], 0.0f) +
                0.7152f * std::max(L.color_intensity[1], 0.0f) +
                0.0722f * std::max(L.color_intensity[2], 0.0f));
            const Vec3 d = lp - cam_p;
            const float dist_sq = d.x * d.x + d.y * d.y + d.z * d.z;
            const float score = (luma * intensity * eff_range) / (1.0f + dist_sq * 0.02f);
            const uint32_t vneed = (L.light_type == 1u) ? 6u : 1u;
            cands.push_back(Candidate{i, vneed, score});
        }

        const size_t keep_n = std::min<size_t>(cands.size(), T1_LOCAL_SHADOW_MAX_LIGHTS);
        std::partial_sort(cands.begin(), cands.begin() + static_cast<std::ptrdiff_t>(keep_n), cands.end(),
            [](const Candidate& a, const Candidate& b) {
                if (a.score != b.score) return a.score > b.score;
                return a.light_idx < b.light_idx;
            });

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

        const float inv_atlas = 1.0f / static_cast<float>(atlas_res);

        // Adaptive high-res shadow tiles: when total active views <= 16 inside a 4096^2 atlas,
        // promote tile resolution from 512px (8x8) to 1024px (4x4) for 4x sharper close-up shadows at 0 extra VRAM.
        uint32_t planned_views = 0u;
        uint32_t planned_lights = 0u;
        for (size_t ci = 0u; ci < keep_n; ++ci) {
            if (planned_lights >= T1_LOCAL_SHADOW_MAX_LIGHTS) break;
            if (planned_views + cands[ci].view_need > max_views) continue;
            planned_views += cands[ci].view_need;
            ++planned_lights;
        }
        uint32_t eff_grid = grid;
        uint32_t eff_tile_res = tile_res;
        if (planned_views > 0u && planned_views <= 16u && atlas_res >= 2048u && grid >= 8u) {
            eff_grid = 4u;
            eff_tile_res = atlas_res / 4u;
        }
        out_table.header[2] = eff_tile_res;
        const float inv_g = 1.0f / static_cast<float>(eff_grid);
        const uint32_t eff_max_views = std::min(max_views, eff_grid * eff_grid);

        uint32_t used_views  = 0u;
        uint32_t used_lights = 0u;

        for (size_t ci = 0u; ci < keep_n; ++ci) {
            const auto& c = cands[ci];
            if (used_lights >= T1_LOCAL_SHADOW_MAX_LIGHTS) break;
            if (used_views + c.view_need > eff_max_views) continue;

            const T1LightGpu& L = lights[c.light_idx];
            const Vec3 lp{L.pos_radius[0], L.pos_radius[1], L.pos_radius[2]};
            const uint32_t shape = (L.flags & T1_LIGHT_FLAG_AREA_SHAPE_MASK) >> T1_LIGHT_FLAG_AREA_SHAPE_SHIFT;
            float area_ext = 0.0f;
            if (shape == 2u) {
                area_ext = 0.5f * std::max(L.area_tangent_len[3], 0.0f) + std::max(L.pos_radius[3], 0.0f);
            } else if (shape == 3u) {
                const float hw = 0.5f * std::max(L.area_tangent_len[3], 0.0f);
                const float hh = 0.5f * std::max(L.area_dims[0], 0.0f);
                area_ext = std::sqrt(hw * hw + hh * hh);
            }
            const float range  = std::max(L.dir_range[3] + area_ext, 0.1f);
            // Close-range local shadow z_near (1 cm default with D32_FLOAT precision, or per-light override via area_dims[1])
            const float custom_near = L.area_dims[1];
            const float default_near = std::clamp(0.01f, 0.002f, std::max(0.002f, 0.05f * range));
            const float z_near = (custom_near > 1e-4f)
                ? std::clamp(custom_near, 0.001f, std::max(0.002f, 0.5f * range))
                : default_near;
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
                const Mat4 P = mat4_perspective_mtl_stdz(fov, 1.0f, z_near, z_far);
                for (uint32_t f = 0u; f < 6u; ++f) {
                    const uint32_t v = used_views++;
                    const uint32_t col = v % eff_grid;
                    const uint32_t row = v / eff_grid;
                    const Mat4 V  = mat4_look_at(lp, lp + kCubeDir[f], kCubeUp[f]);
                    const Mat4 VP = mat4_mul(P, V);

                    T1LocalShadowViewGpu& sv = out_table.views[v];
                    std::memcpy(sv.view_proj, VP.m, sizeof(float) * 16);
                    extract_frustum_planes_mtl(sv.view_proj, false, sv.frustum);
                    sv.atlas_uv_rect[0] = static_cast<float>(col) * inv_g;
                    sv.atlas_uv_rect[1] = static_cast<float>(row) * inv_g;
                    sv.atlas_uv_rect[2] = inv_g;
                    sv.atlas_uv_rect[3] = inv_g;
                    sv.ndc_scale_bias[0] = inv_g;
                    sv.ndc_scale_bias[1] = inv_g;
                    sv.ndc_scale_bias[2] = (2.0f * static_cast<float>(col) + 1.0f) * inv_g - 1.0f;
                    sv.ndc_scale_bias[3] = 1.0f - (2.0f * static_cast<float>(row) + 1.0f) * inv_g; // Metal Y-up
                    sv.depth_params[0]   = z_near;
                    sv.depth_params[1]   = z_far;
                    sv.depth_params[2]   = inv_atlas;
                    sv.depth_params[3]   = 1.0f;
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
                const Mat4 P  = mat4_perspective_mtl_stdz(fov, 1.0f, z_near, z_far);
                const Mat4 VP = mat4_mul(P, V);

                const uint32_t v = used_views++;
                const uint32_t col = v % eff_grid;
                const uint32_t row = v / eff_grid;
                T1LocalShadowViewGpu& sv = out_table.views[v];
                std::memcpy(sv.view_proj, VP.m, sizeof(float) * 16);
                extract_frustum_planes_mtl(sv.view_proj, false, sv.frustum);
                sv.atlas_uv_rect[0] = static_cast<float>(col) * inv_g;
                sv.atlas_uv_rect[1] = static_cast<float>(row) * inv_g;
                sv.atlas_uv_rect[2] = inv_g;
                sv.atlas_uv_rect[3] = inv_g;
                sv.ndc_scale_bias[0] = inv_g;
                sv.ndc_scale_bias[1] = inv_g;
                sv.ndc_scale_bias[2] = (2.0f * static_cast<float>(col) + 1.0f) * inv_g - 1.0f;
                sv.ndc_scale_bias[3] = 1.0f - (2.0f * static_cast<float>(row) + 1.0f) * inv_g; // Metal Y-up
                sv.depth_params[0]   = z_near;
                sv.depth_params[1]   = z_far;
                sv.depth_params[2]   = inv_atlas;
                sv.depth_params[3]   = tan_hf;
            }
        }

        out_table.header[0] = used_views;
        out_table.header[1] = used_lights;
        if (cands.size() > used_lights) {
            out_overflow_count = static_cast<uint32_t>(cands.size() - used_lights);
        }
    }

    bool run_c11_frame(const T1MetalFrameRecorder& rec,
                       bool request_readback,
                       bool present_wsi,
                       T1FrameStats& out_stats,
                       T1ReadbackData* out_readback,
                       InspectCapture* out_inspect = nullptr);
};

// =========================================================================
// T1MetalRenderer Public API
// =========================================================================
T1MetalRenderer::T1MetalRenderer() : impl_(std::make_unique<Impl>()) {}
T1MetalRenderer::~T1MetalRenderer() { shutdown(); }

void T1MetalRenderer::compute_camera_matrices(const AeFrameCameraV3& cam,
                                              float out_view[16], float out_proj[16],
                                              float out_vp[16], float out_inv_vp[16]) {
    compute_camera_matrices_mtl_jittered(cam, T1CameraProjection{}, 0.0f, 0.0f,
                                         out_view, out_proj, out_vp, out_inv_vp);
}

void T1MetalRenderer::compute_camera_matrices_ext(const AeFrameCameraV3& cam,
                                                  const T1CameraProjection& proj,
                                                  float out_view[16], float out_proj[16],
                                                  float out_vp[16], float out_inv_vp[16]) {
    compute_camera_matrices_mtl_jittered(cam, proj, 0.0f, 0.0f,
                                         out_view, out_proj, out_vp, out_inv_vp);
}

bool T1MetalRenderer::project_world_to_pixel(const float vp[16], uint32_t w, uint32_t h,
                                             const float world_pos[3], int& out_px, int& out_py,
                                             float* out_ndc_z) {
    const float cx = vp[0]*world_pos[0] + vp[4]*world_pos[1] + vp[8]*world_pos[2]  + vp[12];
    const float cy = vp[1]*world_pos[0] + vp[5]*world_pos[1] + vp[9]*world_pos[2]  + vp[13];
    const float cz = vp[2]*world_pos[0] + vp[6]*world_pos[1] + vp[10]*world_pos[2] + vp[14];
    const float cw = vp[3]*world_pos[0] + vp[7]*world_pos[1] + vp[11]*world_pos[2] + vp[15];
    if (cw <= 1e-5f) return false;
    const float ndc_x = cx / cw;
    const float ndc_y = cy / cw;
    if (out_ndc_z) *out_ndc_z = cz / cw;
    const float u = ndc_x * 0.5f + 0.5f;
    const float v = 0.5f - ndc_y * 0.5f; // Metal Y-up NDC -> top-left texture pixel
    out_px = static_cast<int>(std::lround(u * static_cast<float>(w)));
    out_py = static_cast<int>(std::lround(v * static_cast<float>(h)));
    return (out_px >= 0 && out_px < static_cast<int>(w) &&
            out_py >= 0 && out_py < static_cast<int>(h));
}

bool T1MetalRenderer::init(const T1MetalConfig& cfg, std::string& out_error) {
    @autoreleasepool {
        if (impl_->initialized) return true;
        if (cfg.requested_tier != QualityTier::T1) {
            const char* tname = (cfg.requested_tier == QualityTier::T2) ? "T2"
                              : (cfg.requested_tier == QualityTier::T3) ? "T3"
                                                                        : "unknown";
            out_error = std::string("UNSUPPORTED_TIER_ON_BACKEND: Metal renderer supports T1 only (requested ") +
                        tname + ")";
            return false;
        }
        impl_->cfg = cfg;
        impl_->inspect_enabled_flag      = cfg.enable_inspect;
        impl_->validation_requested_flag = cfg.enable_validation;
        {
            const char* dbg = std::getenv("MTL_DEBUG_LAYER");
            const char* sbv = std::getenv("MTL_SHADER_VALIDATION");
            const bool env_val = (dbg && dbg[0] == '1') || (sbv && sbv[0] == '1');
            impl_->validation_active_flag = env_val || cfg.enable_validation;
        }
        impl_->async->validation_errors.store(0u, std::memory_order_relaxed);
        if (impl_->cfg.frames_in_flight == 0u) impl_->cfg.frames_in_flight = 3u;
        if (impl_->cfg.max_meshes == 0u)       impl_->cfg.max_meshes = 4096u;
        impl_->cfg.max_instances = std::min(std::max(impl_->cfg.max_instances, 1u), T1_MAX_GPU_INSTANCES);

        impl_->device = MTLCreateSystemDefaultDevice();
        if (!impl_->device) {
            out_error = "MTLCreateSystemDefaultDevice() returned nil (no Metal GPU available)";
            return false;
        }
        impl_->queue = [impl_->device newCommandQueue];
        if (!impl_->queue) {
            out_error = "Failed to create MTLCommandQueue";
            return false;
        }
        impl_->in_flight_sem   = dispatch_semaphore_create(static_cast<long>(impl_->cfg.frames_in_flight));
        impl_->gpu_frame_event = [impl_->device newEvent];
        impl_->gpu_frame_seq   = 0u;

        const bool supports_tbdr = [impl_->device supportsFamily:MTLGPUFamilyApple4];
        impl_->memoryless_active = cfg.enable_memoryless_gbuffer && supports_tbdr;

        // 1. Compile unified native MSL library with deterministic IEEE-754 math (MTLMathModeSafe + native SFU)
        MTLCompileOptions* compile_opts = [[MTLCompileOptions alloc] init];
        if (@available(macOS 15.0, *)) {
            compile_opts.mathMode = MTLMathModeSafe;
            compile_opts.mathFloatingPointFunctions = MTLMathFloatingPointFunctionsFast;
        } else {
#pragma clang diagnostic push
#pragma clang diagnostic ignored "-Wdeprecated-declarations"
            compile_opts.fastMathEnabled = NO;
#pragma clang diagnostic pop
        }

        std::string full_msl;
        full_msl.reserve(std::strlen(kMetalT1ShaderSource) + std::strlen(kMetalT1SurfEvalSource) +
                         std::strlen(kMetalT1C11CullShaderSource) +
                         std::strlen(kMetalT1C11CompShaderSource) + std::strlen(kMetalT1C11TbdrShaderSource) + 32u);
        full_msl += kMetalT1ShaderSource;
        full_msl += "\n";
        full_msl += kMetalT1SurfEvalSource;
        full_msl += "\n";
        full_msl += kMetalT1C11CullShaderSource;
        full_msl += "\n";
        full_msl += kMetalT1C11CompShaderSource;
        full_msl += "\n";
        full_msl += kMetalT1C11TbdrShaderSource;

        NSError* err = nil;
        NSString* src = [NSString stringWithUTF8String:full_msl.c_str()];
        impl_->lib = [impl_->device newLibraryWithSource:src options:compile_opts error:&err];
        if (!impl_->lib) {
            out_error = std::string("MSL compilation failed: ") +
                        (err ? [[err localizedDescription] UTF8String] : "unknown error");
            return false;
        }

        auto make_compute = [&](NSString* fn_name) -> id<MTLComputePipelineState> {
            id<MTLFunction> fn = [impl_->lib newFunctionWithName:fn_name];
            if (!fn) {
                out_error = std::string("Missing MSL compute function: ") + [fn_name UTF8String];
                return nil;
            }
            NSError* perr = nil;
            id<MTLComputePipelineState> pso = [impl_->device newComputePipelineStateWithFunction:fn error:&perr];
            if (!pso) {
                out_error = std::string("Compute PSO failed for ") + [fn_name UTF8String] + ": " +
                            (perr ? [[perr localizedDescription] UTF8String] : "unknown");
            }
            return pso;
        };

        if (!(impl_->pipe_scene_delta          = make_compute(@"t1_scene_delta_main")))          return false;
        if (!(impl_->pipe_cull_clear           = make_compute(@"t1_cull_clear_main")))           return false;
        if (!(impl_->pipe_gpu_cull             = make_compute(@"t1_gpu_cull_main")))             return false;
        if (!(impl_->pipe_cull_prefix          = make_compute(@"t1_gpu_cull_prefix_main")))      return false;
        if (!(impl_->pipe_cull_scatter         = make_compute(@"t1_gpu_cull_scatter_main")))     return false;
        if (!(impl_->pipe_bucket_sort          = make_compute(@"t1_gpu_bucket_sort_main")))      return false;
        if (!(impl_->pipe_local_shadow_clear   = make_compute(@"t1_local_shadow_clear_main")))   return false;
        if (!(impl_->pipe_local_shadow_cull    = make_compute(@"t1_local_shadow_cull_main")))    return false;
        if (!(impl_->pipe_local_shadow_prefix  = make_compute(@"t1_local_shadow_prefix_main")))  return false;
        if (!(impl_->pipe_local_shadow_scatter = make_compute(@"t1_local_shadow_scatter_main"))) return false;
        if (!(impl_->pipe_local_shadow_sort    = make_compute(@"t1_local_shadow_sort_main")))    return false;
        if (!(impl_->pipe_skin_batched         = make_compute(@"t1_skin_dqs_batched_main")))     return false;
        if (!(impl_->pipe_light_prexform       = make_compute(@"t1_light_prexform_main")))       return false;
        if (!(impl_->pipe_light_cluster        = make_compute(@"t1_light_cluster_main")))        return false;
        if (!(impl_->pipe_ui_bin               = make_compute(@"t1_ui_bin_main")))               return false;
        if (!(impl_->pipe_sscs_compute           = make_compute(@"t1_c11_sscs_main")))               return false;
        if (!(impl_->pipe_ui_overlay_c11         = make_compute(@"t1_c11_ui_overlay_main")))         return false;
        if (!(impl_->pipe_ui_overlay_inspect_c11 = make_compute(@"t1_c11_ui_overlay_inspect_main"))) return false;

        // 2. Graphics Pipelines: CSM + Local Shadow Atlas + Single-Pass TBDR (Raster + Tile Shade) + WSI Present
        {
            MTLRenderPipelineDescriptor* rpd = [[MTLRenderPipelineDescriptor alloc] init];
            rpd.label                      = @"t1_c11_csm_shadow";
            rpd.vertexFunction             = [impl_->lib newFunctionWithName:@"t1_c11_csm_vert"];
            rpd.fragmentFunction           = nil;
            rpd.depthAttachmentPixelFormat = MTLPixelFormatDepth32Float;
            impl_->pipe_csm_c11 = [impl_->device newRenderPipelineStateWithDescriptor:rpd error:&err];
            if (!impl_->pipe_csm_c11) {
                out_error = std::string("CSM PSO failed: ") + (err ? [[err localizedDescription] UTF8String] : "");
                return false;
            }
            rpd.label          = @"t1_c11_csm_shadow_alphamask";
            rpd.vertexFunction   = [impl_->lib newFunctionWithName:@"t1_c11_csm_alphamask_vert"];
            rpd.fragmentFunction = [impl_->lib newFunctionWithName:@"t1_c11_csm_alphamask_frag"];
            impl_->pipe_csm_c11_alphamask = [impl_->device newRenderPipelineStateWithDescriptor:rpd error:&err];
            if (!impl_->pipe_csm_c11_alphamask) {
                out_error = std::string("CSM AlphaMask PSO failed: ") + (err ? [[err localizedDescription] UTF8String] : "");
                return false;
            }
            rpd.label            = @"t1_c11_local_shadow_atlas";
            rpd.vertexFunction   = [impl_->lib newFunctionWithName:@"t1_c11_local_shadow_vert"];
            rpd.fragmentFunction = nil;
            impl_->pipe_local_shadow_c11 = [impl_->device newRenderPipelineStateWithDescriptor:rpd error:&err];
            if (!impl_->pipe_local_shadow_c11) {
                out_error = std::string("Local Shadow Atlas PSO failed: ") + (err ? [[err localizedDescription] UTF8String] : "");
                return false;
            }
            rpd.label            = @"t1_c11_local_shadow_atlas_alphamask";
            rpd.vertexFunction   = [impl_->lib newFunctionWithName:@"t1_c11_local_shadow_alphamask_vert"];
            rpd.fragmentFunction = [impl_->lib newFunctionWithName:@"t1_c11_local_shadow_alphamask_frag"];
            impl_->pipe_local_shadow_c11_alphamask = [impl_->device newRenderPipelineStateWithDescriptor:rpd error:&err];
            if (!impl_->pipe_local_shadow_c11_alphamask) {
                out_error = std::string("Local Shadow Atlas AlphaMask PSO failed: ") + (err ? [[err localizedDescription] UTF8String] : "");
                return false;
            }
        }
        {
            // Pre-warm the 8 base HSR PSOs (has_double_sided=false, has_surf_program=false);
            // double-sided or surf-program variants are lazily compiled & cached on demand.
            for (uint32_t k = 0u; k < 8u; ++k) {
                if (!impl_->get_or_create_raster_c11_pso(
                        (k & 1u) != 0u, (k & 2u) != 0u, (k & 4u) != 0u, false, false, false, false, &out_error)) {
                    return false;
                }
            }
        }
        {
            auto make_shade_pso = [&](bool linear_hdr, bool has_aux_brdf, NSString* lbl) -> id<MTLRenderPipelineState> {
                MTLFunctionConstantValues* fc = [[MTLFunctionConstantValues alloc] init];
                [fc setConstantValue:&linear_hdr type:MTLDataTypeBool atIndex:2];
                [fc setConstantValue:&has_aux_brdf type:MTLDataTypeBool atIndex:5];
                NSError* ferr = nil;
                id<MTLFunction> ffn = [impl_->lib newFunctionWithName:@"t1_c11_shade_frag" constantValues:fc error:&ferr];
                if (!ffn) {
                    out_error = std::string("TBDR Shade frag fn failed: ") + (ferr ? [[ferr localizedDescription] UTF8String] : "");
                    return nil;
                }
                MTLRenderPipelineDescriptor* rpd = [[MTLRenderPipelineDescriptor alloc] init];
                rpd.label            = lbl;
                rpd.vertexFunction   = [impl_->lib newFunctionWithName:@"t1_fullscreen_vert"];
                rpd.fragmentFunction = ffn;
                rpd.colorAttachments[0].pixelFormat = MTLPixelFormatRGBA16Float;
                rpd.colorAttachments[1].pixelFormat = MTLPixelFormatRGBA16Float;
                rpd.colorAttachments[2].pixelFormat = MTLPixelFormatRGBA16Float;
                rpd.colorAttachments[3].pixelFormat = MTLPixelFormatR32Uint;
                rpd.colorAttachments[4].pixelFormat = MTLPixelFormatR32Float;
                rpd.colorAttachments[5].pixelFormat = linear_hdr ? MTLPixelFormatRGBA16Float : MTLPixelFormatRGBA8Unorm;
                rpd.colorAttachments[6].pixelFormat = MTLPixelFormatR32Uint;
                rpd.colorAttachments[7].pixelFormat = MTLPixelFormatRG16Float;
                rpd.colorAttachments[0].writeMask   = MTLColorWriteMaskNone;
                rpd.colorAttachments[1].writeMask   = MTLColorWriteMaskNone;
                rpd.colorAttachments[2].writeMask   = MTLColorWriteMaskNone;
                rpd.colorAttachments[3].writeMask   = MTLColorWriteMaskNone;
                rpd.colorAttachments[6].writeMask   = MTLColorWriteMaskNone;
                rpd.colorAttachments[7].writeMask   = MTLColorWriteMaskNone;
                rpd.depthAttachmentPixelFormat      = MTLPixelFormatDepth32Float;
                id<MTLRenderPipelineState> pso = [impl_->device newRenderPipelineStateWithDescriptor:rpd error:&err];
                if (!pso) {
                    out_error = std::string("TBDR Shade PSO failed: ") + (err ? [[err localizedDescription] UTF8String] : "");
                }
                return pso;
            };
            impl_->pipe_shade_c11         = make_shade_pso(false, false, @"t1_c11_tbdr_shade");
            impl_->pipe_shade_c11_hdr     = make_shade_pso(true,  false, @"t1_c11_tbdr_shade_hdr");
            impl_->pipe_shade_c11_aux     = make_shade_pso(false, true,  @"t1_c11_tbdr_shade_aux");
            impl_->pipe_shade_c11_hdr_aux = make_shade_pso(true,  true,  @"t1_c11_tbdr_shade_hdr_aux");
            if (!impl_->pipe_shade_c11 || !impl_->pipe_shade_c11_hdr ||
                !impl_->pipe_shade_c11_aux || !impl_->pipe_shade_c11_hdr_aux) return false;

            MTLRenderPipelineDescriptor* rpd = [[MTLRenderPipelineDescriptor alloc] init];
            rpd.label                         = @"t1_c11_tbdr_ui";
            rpd.vertexFunction                = [impl_->lib newFunctionWithName:@"t1_fullscreen_vert"];
            rpd.fragmentFunction              = [impl_->lib newFunctionWithName:@"t1_c11_ui_tbdr_frag"];
            rpd.colorAttachments[0].pixelFormat = MTLPixelFormatRGBA16Float;
            rpd.colorAttachments[1].pixelFormat = MTLPixelFormatRGBA16Float;
            rpd.colorAttachments[2].pixelFormat = MTLPixelFormatRGBA16Float;
            rpd.colorAttachments[3].pixelFormat = MTLPixelFormatR32Uint;
            rpd.colorAttachments[4].pixelFormat = MTLPixelFormatR32Float;
            rpd.colorAttachments[5].pixelFormat = MTLPixelFormatRGBA8Unorm;
            rpd.colorAttachments[6].pixelFormat = MTLPixelFormatR32Uint;
            rpd.colorAttachments[7].pixelFormat = MTLPixelFormatRG16Float;
            rpd.colorAttachments[0].writeMask   = MTLColorWriteMaskNone;
            rpd.colorAttachments[1].writeMask   = MTLColorWriteMaskNone;
            rpd.colorAttachments[2].writeMask   = MTLColorWriteMaskNone;
            rpd.colorAttachments[3].writeMask   = MTLColorWriteMaskNone;
            rpd.colorAttachments[4].writeMask   = MTLColorWriteMaskNone;
            rpd.colorAttachments[6].writeMask   = MTLColorWriteMaskNone;
            rpd.colorAttachments[7].writeMask   = MTLColorWriteMaskNone;
            rpd.depthAttachmentPixelFormat      = MTLPixelFormatDepth32Float;
            impl_->pipe_ui_tbdr = [impl_->device newRenderPipelineStateWithDescriptor:rpd error:&err];
            if (!impl_->pipe_ui_tbdr) {
                out_error = std::string("TBDR UI PSO failed: ") + (err ? [[err localizedDescription] UTF8String] : "");
                return false;
            }
        }
        {
            MTLRenderPipelineDescriptor* rpd = [[MTLRenderPipelineDescriptor alloc] init];
            rpd.label                           = @"t1_c11_wsi_present";
            rpd.vertexFunction                  = [impl_->lib newFunctionWithName:@"t1_c11_present_vert"];
            rpd.fragmentFunction                = [impl_->lib newFunctionWithName:@"t1_c11_present_frag"];
            rpd.colorAttachments[0].pixelFormat = MTLPixelFormatBGRA8Unorm;
            impl_->pipe_present = [impl_->device newRenderPipelineStateWithDescriptor:rpd error:&err];
            if (!impl_->pipe_present) {
                out_error = std::string("Present PSO failed: ") + (err ? [[err localizedDescription] UTF8String] : "");
                return false;
            }
        }
        // Translucent AlphaBlend + WBOIT + WBOIT Resolve + HDR Tonemap + FXAA + TAA Pipelines
        {
            MTLRenderPipelineDescriptor* rpd = [[MTLRenderPipelineDescriptor alloc] init];
            rpd.label                      = @"t1_c11_trans_alpha_pbr";
            rpd.vertexFunction             = [impl_->lib newFunctionWithName:@"t1_c11_trans_vert"];
            rpd.fragmentFunction           = [impl_->lib newFunctionWithName:@"t1_c11_trans_alpha_frag"];
            rpd.depthAttachmentPixelFormat = MTLPixelFormatDepth32Float;
            rpd.colorAttachments[0].pixelFormat                 = MTLPixelFormatRGBA16Float;
            rpd.colorAttachments[0].blendingEnabled             = YES;
            rpd.colorAttachments[0].rgbBlendOperation           = MTLBlendOperationAdd;
            rpd.colorAttachments[0].alphaBlendOperation         = MTLBlendOperationAdd;
            rpd.colorAttachments[0].sourceRGBBlendFactor        = MTLBlendFactorSourceAlpha;
            rpd.colorAttachments[0].destinationRGBBlendFactor   = MTLBlendFactorOneMinusSourceAlpha;
            rpd.colorAttachments[0].sourceAlphaBlendFactor      = MTLBlendFactorOne;
            rpd.colorAttachments[0].destinationAlphaBlendFactor = MTLBlendFactorOneMinusSourceAlpha;
            impl_->pipe_trans_alpha_pbr = [impl_->device newRenderPipelineStateWithDescriptor:rpd error:&err];
            if (!impl_->pipe_trans_alpha_pbr) {
                out_error = std::string("Translucent AlphaBlend PSO failed: ") + (err ? [[err localizedDescription] UTF8String] : "");
                return false;
            }
        }
        {
            MTLRenderPipelineDescriptor* rpd = [[MTLRenderPipelineDescriptor alloc] init];
            rpd.label                      = @"t1_c11_trans_wboit_pbr";
            rpd.vertexFunction             = [impl_->lib newFunctionWithName:@"t1_c11_trans_vert"];
            rpd.fragmentFunction           = [impl_->lib newFunctionWithName:@"t1_c11_trans_wboit_frag"];
            rpd.depthAttachmentPixelFormat = MTLPixelFormatDepth32Float;
            rpd.colorAttachments[0].pixelFormat                 = MTLPixelFormatRGBA16Float;
            rpd.colorAttachments[0].blendingEnabled             = YES;
            rpd.colorAttachments[0].sourceRGBBlendFactor        = MTLBlendFactorOne;
            rpd.colorAttachments[0].destinationRGBBlendFactor   = MTLBlendFactorOne;
            rpd.colorAttachments[0].sourceAlphaBlendFactor      = MTLBlendFactorOne;
            rpd.colorAttachments[0].destinationAlphaBlendFactor = MTLBlendFactorOne;
            rpd.colorAttachments[1].pixelFormat                 = MTLPixelFormatR16Float;
            rpd.colorAttachments[1].blendingEnabled             = YES;
            rpd.colorAttachments[1].sourceRGBBlendFactor        = MTLBlendFactorZero;
            rpd.colorAttachments[1].destinationRGBBlendFactor   = MTLBlendFactorOneMinusSourceColor;
            rpd.colorAttachments[1].sourceAlphaBlendFactor      = MTLBlendFactorZero;
            rpd.colorAttachments[1].destinationAlphaBlendFactor = MTLBlendFactorOneMinusSourceAlpha;
            impl_->pipe_trans_wboit_pbr = [impl_->device newRenderPipelineStateWithDescriptor:rpd error:&err];
            if (!impl_->pipe_trans_wboit_pbr) {
                out_error = std::string("Translucent WBOIT PSO failed: ") + (err ? [[err localizedDescription] UTF8String] : "");
                return false;
            }
        }
        {
            MTLRenderPipelineDescriptor* rpd = [[MTLRenderPipelineDescriptor alloc] init];
            rpd.label                      = @"t1_c11_wboit_resolve";
            rpd.vertexFunction             = [impl_->lib newFunctionWithName:@"t1_fullscreen_vert"];
            rpd.fragmentFunction           = [impl_->lib newFunctionWithName:@"t1_c11_wboit_resolve_frag"];
            rpd.colorAttachments[0].pixelFormat                 = MTLPixelFormatRGBA16Float;
            rpd.colorAttachments[0].blendingEnabled             = YES;
            rpd.colorAttachments[0].sourceRGBBlendFactor        = MTLBlendFactorOneMinusSourceAlpha;
            rpd.colorAttachments[0].destinationRGBBlendFactor   = MTLBlendFactorSourceAlpha;
            rpd.colorAttachments[0].sourceAlphaBlendFactor      = MTLBlendFactorZero;
            rpd.colorAttachments[0].destinationAlphaBlendFactor = MTLBlendFactorOne;
            impl_->pipe_wboit_resolve = [impl_->device newRenderPipelineStateWithDescriptor:rpd error:&err];
            if (!impl_->pipe_wboit_resolve) {
                out_error = std::string("WBOIT Resolve PSO failed: ") + (err ? [[err localizedDescription] UTF8String] : "");
                return false;
            }
        }
        {
            auto make_fs_pso = [&](NSString* fn_name, MTLPixelFormat fmt, NSString* lbl) -> id<MTLRenderPipelineState> {
                MTLRenderPipelineDescriptor* rpd = [[MTLRenderPipelineDescriptor alloc] init];
                rpd.label                           = lbl;
                rpd.vertexFunction                  = [impl_->lib newFunctionWithName:@"t1_fullscreen_vert"];
                rpd.fragmentFunction                = [impl_->lib newFunctionWithName:fn_name];
                rpd.colorAttachments[0].pixelFormat = fmt;
                id<MTLRenderPipelineState> pso = [impl_->device newRenderPipelineStateWithDescriptor:rpd error:&err];
                if (!pso) {
                    out_error = std::string("Fullscreen PSO failed for ") + [fn_name UTF8String] + ": " +
                                (err ? [[err localizedDescription] UTF8String] : "");
                }
                return pso;
            };
            impl_->pipe_hdr_tonemap = make_fs_pso(@"t1_c11_hdr_tonemap_frag", MTLPixelFormatRGBA8Unorm,  @"t1_c11_hdr_tonemap");
            impl_->pipe_fxaa        = make_fs_pso(@"t1_c11_fxaa_frag",        MTLPixelFormatRGBA8Unorm,  @"t1_c11_fxaa");
            impl_->pipe_taa         = make_fs_pso(@"t1_c11_taa_frag",         MTLPixelFormatRGBA16Float, @"t1_c11_taa");
            if (!impl_->pipe_hdr_tonemap || !impl_->pipe_fxaa || !impl_->pipe_taa) return false;
        }

        // 3. Depth-stencil states
        auto make_dss = [&](MTLCompareFunction cmp, BOOL write) -> id<MTLDepthStencilState> {
            MTLDepthStencilDescriptor* dsd = [[MTLDepthStencilDescriptor alloc] init];
            dsd.depthCompareFunction = cmp;
            dsd.depthWriteEnabled    = write;
            return [impl_->device newDepthStencilStateWithDescriptor:dsd];
        };
        impl_->dss_csm           = make_dss(MTLCompareFunctionLessEqual, YES);
        impl_->dss_revz_write    = make_dss(MTLCompareFunctionGreaterEqual, YES);
        impl_->dss_revz_readonly = make_dss(MTLCompareFunctionGreaterEqual, NO);
        impl_->dss_none          = make_dss(MTLCompareFunctionAlways, NO);

        // 4. Unified Scene Buffers + Persistent GPU-Driven SoA & Culling Buffers
        const uint64_t vbo_bytes = static_cast<uint64_t>(impl_->cfg.max_vertices) * sizeof(ReifyVertex);
        const uint64_t ibo_bytes = static_cast<uint64_t>(impl_->cfg.max_indices) * sizeof(uint32_t);
        const uint64_t skn_bytes = static_cast<uint64_t>(impl_->cfg.max_skin_bind_verts) * sizeof(T1SkinBindVertex8);
        const uint64_t mat_bytes = static_cast<uint64_t>(impl_->cfg.max_materials) * sizeof(T1PbrMaterial);
        const uint64_t mi_cnt    = impl_->cfg.max_instances;
        const uint64_t mm_cnt    = impl_->cfg.max_meshes;

        impl_->unified_vbo            = [impl_->device newBufferWithLength:vbo_bytes options:MTLResourceStorageModePrivate];
        impl_->unified_prev_pos_buf   = [impl_->device newBufferWithLength:64u options:MTLResourceStorageModePrivate];
        impl_->unified_ibo            = [impl_->device newBufferWithLength:ibo_bytes options:MTLResourceStorageModePrivate];
        impl_->skin_bind_buf          = [impl_->device newBufferWithLength:skn_bytes options:MTLResourceStorageModePrivate];
        impl_->morph_delta_cap        = 1u;
        impl_->next_morph_delta_off   = 0u;
        impl_->has_any_morph_mesh     = false;
        impl_->morph_delta_buf        = [impl_->device newBufferWithLength:sizeof(T1MorphDelta) options:MTLResourceStorageModePrivate];
        impl_->material_buf           = [impl_->device newBufferWithLength:mat_bytes options:MTLResourceStorageModeShared];
        const uint64_t sp_bytes       = static_cast<uint64_t>(impl_->cfg.max_materials) * sizeof(AeSurfProgram256);
        impl_->surf_program_buf       = [impl_->device newBufferWithLength:sp_bytes options:MTLResourceStorageModeShared];
        impl_->mesh_table_buf         = [impl_->device newBufferWithLength:mm_cnt * sizeof(AeGpuMeshDesc) options:MTLResourceStorageModeShared];
        impl_->skin_slot_mesh_buf     = [impl_->device newBufferWithLength:mm_cnt * sizeof(uint32_t) options:MTLResourceStorageModeShared];
        impl_->scene_xforms_buf       = [impl_->device newBufferWithLength:mi_cnt * sizeof(AeMat3x4) options:MTLResourceStorageModePrivate];
        impl_->scene_prev_xforms_buf  = [impl_->device newBufferWithLength:64u options:MTLResourceStorageModePrivate];
        impl_->taa_motion_bufs_allocated = false;
        impl_->scene_metas_buf        = [impl_->device newBufferWithLength:mi_cnt * sizeof(AeGpuInstanceMeta) options:MTLResourceStorageModePrivate];
        impl_->vis_masks_buf          = [impl_->device newBufferWithLength:mi_cnt * sizeof(uint32_t) options:MTLResourceStorageModePrivate];
        impl_->mesh_buckets_buf       = [impl_->device newBufferWithLength:mm_cnt * 4u * sizeof(uint32_t) options:MTLResourceStorageModePrivate];
        impl_->bucket_cursors_buf     = [impl_->device newBufferWithLength:mm_cnt * 2u * sizeof(uint32_t) options:MTLResourceStorageModePrivate];
        impl_->indirect_main_buf      = [impl_->device newBufferWithLength:mm_cnt * sizeof(MtlIndirectDrawSlotHost) options:MTLResourceStorageModePrivate];
        impl_->indirect_shadow_buf    = [impl_->device newBufferWithLength:mm_cnt * sizeof(MtlIndirectDrawSlotHost) options:MTLResourceStorageModePrivate];
        impl_->vis_main_indices_buf   = [impl_->device newBufferWithLength:mi_cnt * sizeof(uint32_t) options:MTLResourceStorageModePrivate];
        impl_->vis_shadow_indices_buf = [impl_->device newBufferWithLength:mi_cnt * sizeof(uint32_t) options:MTLResourceStorageModePrivate];
        impl_->skin_slot_pose_buf     = [impl_->device newBufferWithLength:mm_cnt * sizeof(uint32_t) options:MTLResourceStorageModePrivate];
        impl_->skin_jobs_buf          = [impl_->device newBufferWithLength:mm_cnt * sizeof(AeGpuSkinJob) options:MTLResourceStorageModePrivate];
        impl_->cull_stats_buf         = [impl_->device newBufferWithLength:sizeof(AeGpuCullStats) options:MTLResourceStorageModeShared];
        impl_->skin_dispatch_buf      = [impl_->device newBufferWithLength:16u options:MTLResourceStorageModePrivate];
        impl_->light_view_buf         = [impl_->device newBufferWithLength:static_cast<uint64_t>(T1_MAX_LIGHTS) * 16u options:MTLResourceStorageModePrivate];
        impl_->cluster_grid_buf       = [impl_->device newBufferWithLength:sizeof(ClusterGridHostHeader) options:MTLResourceStorageModePrivate];
        impl_->max_local_shadow_pairs = std::max(impl_->cfg.max_instances * 2u, 65536u);
        impl_->local_vis_masks_buf    = [impl_->device newBufferWithLength:mi_cnt * 8u options:MTLResourceStorageModePrivate];
        impl_->local_mesh_buckets_buf = [impl_->device newBufferWithLength:mm_cnt * 8u options:MTLResourceStorageModePrivate];
        impl_->local_cursors_buf      = [impl_->device newBufferWithLength:mm_cnt * sizeof(uint32_t) options:MTLResourceStorageModePrivate];
        impl_->local_indirect_buf     = [impl_->device newBufferWithLength:mm_cnt * sizeof(MtlIndirectDrawSlotHost) options:MTLResourceStorageModePrivate];
        impl_->local_shadow_pairs_buf = [impl_->device newBufferWithLength:static_cast<uint64_t>(impl_->max_local_shadow_pairs) * sizeof(uint32_t) options:MTLResourceStorageModePrivate];
        const uint64_t cmat_param_bytes = static_cast<uint64_t>(impl_->cfg.max_materials) * sizeof(T1CustomUserParamsGpu);
        impl_->custom_mat_params_buf  = [impl_->device newBufferWithLength:cmat_param_bytes options:MTLResourceStorageModeShared];
        impl_->custom_fs_params_buf   = [impl_->device newBufferWithLength:sizeof(T1CustomUserParamsGpu) options:MTLResourceStorageModeShared];
        std::memset([impl_->custom_mat_params_buf contents], 0, cmat_param_bytes);
        std::memset([impl_->custom_fs_params_buf contents], 0, sizeof(T1CustomUserParamsGpu));
        std::memset([impl_->material_buf contents], 0, mat_bytes);
        std::memset([impl_->surf_program_buf contents], 0, sp_bytes);
        std::memset([impl_->mesh_table_buf contents], 0, mm_cnt * sizeof(AeGpuMeshDesc));
        impl_->cpu_mesh_table.assign(mm_cnt, AeGpuMeshDesc{});
        for (auto& d : impl_->cpu_mesh_table) {
            d.skin_slot          = T1_INVALID_INDEX;
            d.prev_vertex_offset = T1_INVALID_INDEX;
        }
        std::memset([impl_->skin_slot_mesh_buf contents], 0xFF, mm_cnt * sizeof(uint32_t));
        std::memset([impl_->cull_stats_buf contents], 0, sizeof(AeGpuCullStats));

        // 4B. Detect Metal GPU timestamp counter set & calibrate GPU tick -> ms
        impl_->ts_counter_set = nil;
        impl_->ts_counters_supported = false;
        impl_->gpu_ms_per_tick = 0.0;
        if (@available(macOS 11.0, *)) {
            for (id<MTLCounterSet> cs in impl_->device.counterSets) {
                if ([cs.name isEqualToString:MTLCommonCounterSetTimestamp]) {
                    impl_->ts_counter_set = cs;
                    break;
                }
            }
            if (impl_->ts_counter_set != nil &&
                [impl_->device supportsCounterSampling:MTLCounterSamplingPointAtStageBoundary]) {
                MTLTimestamp cpu0 = 0, gpu0 = 0, cpu1 = 0, gpu1 = 0;
                const auto clk0 = std::chrono::steady_clock::now();
                [impl_->device sampleTimestamps:&cpu0 gpuTimestamp:&gpu0];
                struct timespec ts_sleep{0, 5000000L}; // 5 ms calibration interval
                nanosleep(&ts_sleep, nullptr);
                [impl_->device sampleTimestamps:&cpu1 gpuTimestamp:&gpu1];
                const auto clk1 = std::chrono::steady_clock::now();
                const double dt_ms = std::chrono::duration<double, std::milli>(clk1 - clk0).count();
                if (gpu1 > gpu0 && dt_ms > 0.5) {
                    impl_->gpu_ms_per_tick = dt_ms / static_cast<double>(gpu1 - gpu0);
                    impl_->ts_counters_supported = true;
                }
            }
        }

        // 5. Dynamic per-frame 3-Ring buffers (MTLStorageModeShared — zero-copy on Unified Memory)
        impl_->ring.clear();
        impl_->ring.reserve(impl_->cfg.frames_in_flight);
        for (uint32_t i = 0; i < impl_->cfg.frames_in_flight; ++i) {
            auto r = std::make_unique<Impl::FrameRingSlot>();
            r->ubo           = [impl_->device newBufferWithLength:sizeof(T1FrameUbo) options:MTLResourceStorageModeShared];
            r->cull_ubo      = [impl_->device newBufferWithLength:sizeof(AeGpuCullUbo) options:MTLResourceStorageModeShared];
            r->lights        = [impl_->device newBufferWithLength:static_cast<uint64_t>(T1_MAX_LIGHTS) * sizeof(T1LightGpu) options:MTLResourceStorageModeShared];
            r->curr_bones    = [impl_->device newBufferWithLength:static_cast<uint64_t>(impl_->cfg.max_bones_total) * sizeof(T1DualQuat) options:MTLResourceStorageModeShared];
            r->prev_bones    = [impl_->device newBufferWithLength:64u options:MTLResourceStorageModeShared];
            r->ui_cmds       = [impl_->device newBufferWithLength:static_cast<uint64_t>(impl_->cfg.max_ui_cmds) * sizeof(T1UiDrawCmdGpu) options:MTLResourceStorageModeShared];
            r->diag_stats    = [impl_->device newBufferWithLength:sizeof(T1DiagStatsGpu) options:MTLResourceStorageModeShared];
            r->delta_indices      = [impl_->device newBufferWithLength:mi_cnt * sizeof(uint32_t) options:MTLResourceStorageModeShared];
            r->delta_xforms       = [impl_->device newBufferWithLength:mi_cnt * sizeof(AeMat3x4) options:MTLResourceStorageModeShared];
            r->delta_prev_xforms  = [impl_->device newBufferWithLength:64u options:MTLResourceStorageModeShared];
            r->delta_metas        = [impl_->device newBufferWithLength:mi_cnt * sizeof(AeGpuInstanceMeta) options:MTLResourceStorageModeShared];
            r->local_shadow_table = [impl_->device newBufferWithLength:sizeof(T1LocalShadowTableGpu) options:MTLResourceStorageModeShared];
            r->taa_ubo            = [impl_->device newBufferWithLength:sizeof(T1TaaUboHost) options:MTLResourceStorageModeShared];
            r->skin_morph_meta    = [impl_->device newBufferWithLength:mm_cnt * sizeof(T1SkinMorphMetaGpu) options:MTLResourceStorageModeShared];
            r->morph_weights      = [impl_->device newBufferWithLength:static_cast<uint64_t>(impl_->max_morph_weights_per_frame) * sizeof(float) options:MTLResourceStorageModeShared];
            r->mesh_table         = [impl_->device newBufferWithLength:mm_cnt * sizeof(AeGpuMeshDesc) options:MTLResourceStorageModeShared];
            r->bindless_tex_arg_buf = [impl_->device newBufferWithLength:static_cast<NSUInteger>(T1_METAL_MAX_BINDLESS_TEXTURES + 1u) * sizeof(MTLResourceID)
                                                                 options:MTLResourceStorageModeShared];
            std::memset([r->diag_stats contents], 0, sizeof(T1DiagStatsGpu));
            std::memset([r->local_shadow_table contents], 0, sizeof(T1LocalShadowTableGpu));
            std::memset([r->taa_ubo contents], 0, sizeof(T1TaaUboHost));
            std::memset([r->skin_morph_meta contents], 0, mm_cnt * sizeof(T1SkinMorphMetaGpu));
            std::memset([r->morph_weights contents], 0, static_cast<uint64_t>(impl_->max_morph_weights_per_frame) * sizeof(float));
            std::memset([r->mesh_table contents], 0, mm_cnt * sizeof(AeGpuMeshDesc));
            if (impl_->ts_counters_supported && impl_->ts_counter_set != nil) {
                MTLCounterSampleBufferDescriptor* csd = [[MTLCounterSampleBufferDescriptor alloc] init];
                csd.counterSet  = impl_->ts_counter_set;
                csd.label       = @"t1_frame_timestamps";
                csd.storageMode = MTLStorageModeShared;
                csd.sampleCount = Impl::kTsPairCount * 2u;
                NSError* tserr = nil;
                r->ts_buf = [impl_->device newCounterSampleBufferWithDescriptor:csd error:&tserr];
                if (!r->ts_buf) {
                    impl_->ts_counters_supported = false;
                }
            }
            impl_->ring.push_back(std::move(r));
        }

        // 6. CSM Shadow Map + Local Light Shadow Atlas + Size-Dependent Render Targets (Memoryless G-Buffer!)
        {
            MTLTextureDescriptor* td = [[MTLTextureDescriptor alloc] init];
            td.textureType      = MTLTextureType2DArray;
            td.pixelFormat      = MTLPixelFormatDepth32Float;
            td.width            = impl_->cfg.csm_resolution;
            td.height           = impl_->cfg.csm_resolution;
            td.arrayLength      = T1_MAX_CSM_CASCADES;
            td.mipmapLevelCount = 1;
            td.storageMode      = MTLStorageModePrivate;
            td.usage            = MTLTextureUsageRenderTarget | MTLTextureUsageShaderRead;
            impl_->rt_csm_depth = [impl_->device newTextureWithDescriptor:td];
            impl_->rt_csm_depth.label = @"t1_rt_csm_depth";
        }
        {
            const uint32_t ls_res = std::max(impl_->cfg.local_shadow_atlas_res, 512u);
            MTLTextureDescriptor* td = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatDepth32Float width:ls_res height:ls_res mipmapped:NO];
            td.storageMode = MTLStorageModePrivate;
            td.usage       = MTLTextureUsageRenderTarget | MTLTextureUsageShaderRead;
            impl_->rt_local_shadow_atlas = [impl_->device newTextureWithDescriptor:td];
            impl_->rt_local_shadow_atlas.label = @"t1_rt_local_shadow_atlas";
        }
        if (!impl_->create_size_dependent_targets(impl_->cfg.width, impl_->cfg.height, out_error)) {
            return false;
        }

        // 7. Default 1x1 white texture + 16,384-slot Metal 3 Bindless Argument Buffer (0-based user texture slots, dedicated white fallback at index T1_METAL_MAX_BINDLESS_TEXTURES)
        const uint8_t white_px[4] = {255u, 255u, 255u, 255u};
        impl_->default_white_tex = impl_->create_rgba8_texture(white_px, 1u, 1u, @"t1_default_white");
        static_assert(sizeof(MTLResourceID) == 8u, "MTLResourceID must be 8 bytes to match T1BindlessTexSlot");
        impl_->bindless_tex_arg_buf = [impl_->device newBufferWithLength:static_cast<NSUInteger>(T1_METAL_MAX_BINDLESS_TEXTURES + 1u) * sizeof(MTLResourceID)
                                                                 options:MTLResourceStorageModeShared];
        impl_->bindless_tex_arg_buf.label = @"t1_bindless_tex_arg_buf_16k";
        if (!impl_->bindless_tex_arg_buf) {
            out_error = "Failed to allocate 16,384-slot Metal bindless texture argument buffer";
            return false;
        }
        const MTLResourceID white_rid = impl_->default_white_tex.gpuResourceID;
        impl_->cpu_bindless_rids.assign(static_cast<size_t>(T1_METAL_MAX_BINDLESS_TEXTURES) + 1u, white_rid);
        auto* rid_table = static_cast<MTLResourceID*>([impl_->bindless_tex_arg_buf contents]);
        for (uint32_t i = 0u; i <= T1_METAL_MAX_BINDLESS_TEXTURES; ++i) {
            rid_table[i] = white_rid;
        }
        for (auto& r : impl_->ring) {
            if (r && r->bindless_tex_arg_buf) {
                std::memcpy([r->bindless_tex_arg_buf contents], impl_->cpu_bindless_rids.data(),
                            impl_->cpu_bindless_rids.size() * sizeof(MTLResourceID));
            }
        }
        impl_->mat_textures.clear();
        impl_->mat_texture_gens.clear();
        impl_->mat_texture_alive.clear();
        impl_->free_mat_texture_slots.clear();
        impl_->mat_tex_res_list.clear();
        impl_->mat_tex_res_list.push_back(impl_->default_white_tex);
        for (uint32_t i = 0; i < T1_MAX_UI_TEXTURES; ++i) impl_->ui_textures[i] = impl_->default_white_tex;
        impl_->instance_prev_generation.clear();
        impl_->velocity_cut_count = 0u;
        impl_->deferred_reclaims.clear();
        impl_->skinned_geom_leases.clear();
        impl_->free_skinned_geom_leases.clear();
        impl_->morph_delta_leases.clear();
        impl_->free_morph_delta_leases.clear();
        impl_->total_deferred_enqueued  = 0u;
        impl_->total_deferred_reclaimed = 0u;
        impl_->stale_handle_rejections  = 0u;

        T1PbrMaterial def_mat{};
        impl_->materials.clear();
        impl_->materials.push_back(def_mat);
        std::memcpy([impl_->material_buf contents], &def_mat, sizeof(def_mat));

        impl_->aa_mode           = cfg.aa_mode;
        impl_->taa_frame_idx     = 0u;
        impl_->taa_history_valid = false;
        impl_->last_error.clear();
        impl_->resource_error_count = 0u;
        impl_->initialized = true;
        return true;
    }
}

void T1MetalRenderer::shutdown() {
    if (!impl_ || !impl_->initialized) return;
    @autoreleasepool {
        wait_idle();
        impl_->metal_layer = nil;
        impl_->deferred_reclaims.clear();
        impl_->skinned_geom_leases.clear();
        impl_->free_skinned_geom_leases.clear();
        impl_->morph_delta_leases.clear();
        impl_->free_morph_delta_leases.clear();
        impl_->meshes.clear();
        impl_->cpu_mesh_table.clear();
        impl_->free_mesh_slots.clear();
        impl_->free_skin_slots.clear();
        impl_->free_vbo_slices.clear();
        impl_->free_ibo_slices.clear();
        impl_->free_skin_bind_slices.clear();
        impl_->free_morph_delta_slices.clear();
        impl_->skin_meshes.clear();
        impl_->materials.clear();
        impl_->soa_xforms_cache.clear();
        impl_->soa_metas_cache.clear();
        impl_->prev_morph_weights_by_mesh.clear();
        impl_->instance_prev_generation.clear();
        impl_->scratch_inst_gens.clear();
        impl_->mat_tex_res_list.clear();
        impl_->mat_textures.clear();
        impl_->mat_texture_gens.clear();
        impl_->mat_texture_alive.clear();
        impl_->free_mat_texture_slots.clear();
        impl_->cpu_bindless_rids.clear();
        impl_->total_deferred_enqueued  = 0u;
        impl_->total_deferred_reclaimed = 0u;
        impl_->stale_handle_rejections  = 0u;
        impl_->velocity_cut_count       = 0u;
        impl_->next_vertex_offset       = 0u;
        impl_->next_index_offset        = 0u;
        impl_->next_skin_bind_off       = 0u;
        impl_->store_world_normal_flag  = false;
        impl_->bindless_tex_arg_buf = nil;
        for (auto& t : impl_->ui_textures) t = nil;
        impl_->default_white_tex = nil;
        impl_->heaps.clear();
        impl_->ring.clear();
        impl_->rt_csm_depth = nil; impl_->rt_local_shadow_atlas = nil;
        impl_->rt_depth = nil; impl_->rt_object_id = nil;
        impl_->rt_albedo_metal = nil; impl_->rt_normal_rough = nil; impl_->rt_emissive_ao = nil;
        impl_->rt_color_out = nil; impl_->rt_shadow_mask = nil;
        impl_->rt_octn_flags_memless = nil; impl_->rt_octn_flags = nil;
        impl_->rt_inspect_ui_id = nil; impl_->rt_inspect_ui_hits = nil;
        impl_->rt_motion_memless = nil; impl_->rt_motion_taa = nil;
        impl_->taa_motion_bufs_allocated = false;
        impl_->rt_post_scratch = nil; impl_->rt_hdr_color = nil;
        impl_->rt_wboit_accum = nil; impl_->rt_wboit_reveal = nil;
        impl_->rt_taa_hist[0] = nil; impl_->rt_taa_hist[1] = nil; impl_->rt_prev_depth = nil;
        impl_->rb_color = nil; impl_->rb_object_id = nil; impl_->rb_depth = nil; impl_->rb_shadow_mask = nil;
        impl_->rb_octn_flags = nil; impl_->rb_inspect_ui_id = nil; impl_->rb_inspect_ui_hits = nil;
        impl_->unified_vbo = nil; impl_->unified_prev_pos_buf = nil; impl_->unified_ibo = nil; impl_->skin_bind_buf = nil;
        impl_->morph_delta_buf = nil; impl_->morph_delta_cap = 0u; impl_->next_morph_delta_off = 0u; impl_->has_any_morph_mesh = false;
        impl_->material_buf = nil; impl_->surf_program_buf = nil;
        impl_->mesh_table_buf = nil; impl_->skin_slot_mesh_buf = nil;
        impl_->scene_xforms_buf = nil; impl_->scene_prev_xforms_buf = nil;
        impl_->scene_metas_buf = nil; impl_->vis_masks_buf = nil; impl_->mesh_buckets_buf = nil;
        impl_->bucket_cursors_buf = nil; impl_->indirect_main_buf = nil; impl_->indirect_shadow_buf = nil;
        impl_->vis_main_indices_buf = nil; impl_->vis_shadow_indices_buf = nil; impl_->skin_slot_pose_buf = nil;
        impl_->skin_jobs_buf = nil; impl_->cull_stats_buf = nil; impl_->skin_dispatch_buf = nil;
        impl_->light_view_buf = nil; impl_->cluster_grid_buf = nil; impl_->ui_tile_buf = nil;
        impl_->local_vis_masks_buf = nil; impl_->local_mesh_buckets_buf = nil; impl_->local_cursors_buf = nil;
        impl_->local_indirect_buf = nil; impl_->local_shadow_pairs_buf = nil;
        impl_->custom_mat_params_buf = nil; impl_->custom_fs_params_buf = nil;
        for (auto& s : impl_->custom_mat_slots) {
            s.lib = nil; s.pso_ldr = nil; s.pso_hdr = nil;
            s.pso_trans_alpha = nil; s.pso_trans_wboit = nil;
        }
        impl_->active_custom_mat_slot_mask = 0u;
        impl_->custom_fs_lib = nil; impl_->custom_fs_pso = nil; impl_->custom_fs_use_extended = false;
        impl_->pipe_scene_delta = nil; impl_->pipe_cull_clear = nil; impl_->pipe_gpu_cull = nil;
        impl_->pipe_cull_prefix = nil; impl_->pipe_cull_scatter = nil; impl_->pipe_bucket_sort = nil;
        impl_->pipe_local_shadow_clear = nil; impl_->pipe_local_shadow_cull = nil;
        impl_->pipe_local_shadow_prefix = nil; impl_->pipe_local_shadow_scatter = nil; impl_->pipe_local_shadow_sort = nil;
        impl_->pipe_skin_batched = nil; impl_->pipe_light_prexform = nil; impl_->pipe_light_cluster = nil; impl_->pipe_ui_bin = nil;
        impl_->pipe_sscs_compute = nil; impl_->pipe_ui_overlay_c11 = nil; impl_->pipe_ui_overlay_inspect_c11 = nil;
        impl_->pipe_csm_c11 = nil; impl_->pipe_csm_c11_alphamask = nil;
        impl_->pipe_local_shadow_c11 = nil; impl_->pipe_local_shadow_c11_alphamask = nil;
        for (auto& p : impl_->pipe_raster_c11_cache) p = nil;
        impl_->pipe_shade_c11 = nil; impl_->pipe_shade_c11_hdr = nil;
        impl_->pipe_shade_c11_aux = nil; impl_->pipe_shade_c11_hdr_aux = nil;
        impl_->pipe_trans_alpha_pbr = nil; impl_->pipe_trans_wboit_pbr = nil; impl_->pipe_wboit_resolve = nil;
        impl_->pipe_hdr_tonemap = nil; impl_->pipe_fxaa = nil; impl_->pipe_taa = nil;
        impl_->pipe_ui_tbdr = nil; impl_->pipe_present = nil;
        impl_->has_alpha_mask_mat = false; impl_->has_translucent_mat = false;
        impl_->has_double_sided_mat = false; impl_->has_surf_program_mat = false;
        impl_->has_micro_detail_mat = false; impl_->has_aux_brdf_mat = false;
        impl_->dss_csm = nil; impl_->dss_revz_write = nil; impl_->dss_revz_readonly = nil; impl_->dss_none = nil;
        impl_->ts_counter_set = nil; impl_->ts_counters_supported = false; impl_->gpu_ms_per_tick = 0.0;
        impl_->lib = nil; impl_->gpu_frame_event = nil; impl_->gpu_frame_seq = 0u;
        impl_->queue = nil; impl_->device = nil;
        impl_->in_flight_sem = nullptr;
        impl_->initialized = false;
    }
}

T1MeshHandle T1MetalRenderer::mesh_handle(uint32_t mesh_id) const noexcept {
    if (!impl_ || mesh_id >= impl_->meshes.size() || !impl_->meshes[mesh_id].alive) return T1MeshHandle{};
    return T1MeshHandle::make(mesh_id, impl_->meshes[mesh_id].generation);
}

bool T1MetalRenderer::is_valid_mesh_handle(T1MeshHandle handle) const noexcept {
    if (!impl_ || !handle.valid()) return false;
    const uint32_t s = handle.slot();
    return s < impl_->meshes.size() && impl_->meshes[s].alive && impl_->meshes[s].generation == handle.generation();
}

T1TextureHandle T1MetalRenderer::texture_handle(uint32_t tex_slot) const noexcept {
    if (!impl_ || tex_slot >= impl_->mat_textures.size() || tex_slot >= impl_->mat_texture_alive.size() ||
        !impl_->mat_texture_alive[tex_slot] || impl_->mat_textures[tex_slot] == nil) {
        return T1TextureHandle{};
    }
    return T1TextureHandle::make(tex_slot, impl_->mat_texture_gens[tex_slot]);
}

bool T1MetalRenderer::is_valid_texture_handle(T1TextureHandle handle) const noexcept {
    if (!impl_ || !handle.valid()) return false;
    const uint32_t s = handle.slot();
    return s < impl_->mat_textures.size() && s < impl_->mat_texture_alive.size() &&
           impl_->mat_texture_alive[s] != 0u && impl_->mat_textures[s] != nil &&
           impl_->mat_texture_gens[s] == handle.generation();
}

void T1MetalRenderer::reclaim_deferred_resources(bool force_wait_idle) {
    if (!impl_ || !impl_->initialized) return;
    if (force_wait_idle) {
        wait_idle();
    }
    impl_->reclaim_deferred_resources_internal(force_wait_idle);
}

T1AssetLifecycleStats T1MetalRenderer::asset_lifecycle_stats() const noexcept {
    T1AssetLifecycleStats st{};
    if (!impl_) return st;
    st.pending_deferred_reclaims = static_cast<uint32_t>(impl_->deferred_reclaims.size());
    st.total_deferred_enqueued   = impl_->total_deferred_enqueued;
    st.total_deferred_reclaimed  = impl_->total_deferred_reclaimed;
    st.stale_handle_rejections   = impl_->stale_handle_rejections;
    st.vbo_high_water_verts      = impl_->next_vertex_offset;
    st.ibo_high_water_indices    = impl_->next_index_offset;
    st.deferred_frame_window     = impl_->deferred_frame_window();
    for (const auto& m : impl_->meshes) {
        if (!m.alive) continue;
        if (m.is_skinned) ++st.live_skinned_meshes;
        else              ++st.live_static_meshes;
    }
    for (size_t i = 0u; i < impl_->mat_texture_alive.size(); ++i) {
        if (impl_->mat_texture_alive[i]) ++st.live_material_textures;
    }
    auto free_sum = [](const std::vector<Impl::FreeBufferSlice>& pool) -> uint32_t {
        uint32_t sum = 0u;
        for (const auto& s : pool) sum += s.count;
        return sum;
    };
    const uint32_t vbo_free   = free_sum(impl_->free_vbo_slices);
    const uint32_t ibo_free   = free_sum(impl_->free_ibo_slices);
    const uint32_t sbind_free = free_sum(impl_->free_skin_bind_slices);
    const uint32_t md_free    = free_sum(impl_->free_morph_delta_slices);
    st.vbo_used_verts         = (impl_->next_vertex_offset > vbo_free) ? (impl_->next_vertex_offset - vbo_free) : 0u;
    st.ibo_used_indices       = (impl_->next_index_offset > ibo_free) ? (impl_->next_index_offset - ibo_free) : 0u;
    st.skin_bind_used_verts   = (impl_->next_skin_bind_off > sbind_free) ? (impl_->next_skin_bind_off - sbind_free) : 0u;
    st.skin_prev_used_verts   = st.vbo_used_verts;
    st.morph_delta_used_elems = (impl_->next_morph_delta_off > md_free) ? (impl_->next_morph_delta_off - md_free) : 0u;
    return st;
}

uint64_t T1MetalRenderer::velocity_cut_count() const noexcept {
    return impl_ ? impl_->velocity_cut_count : 0u;
}

void T1MetalRenderer::set_store_world_normal_enabled(bool enabled) {
    if (!impl_) return;
    impl_->store_world_normal_flag = enabled;
    if (enabled && impl_->initialized) {
        impl_->ensure_octn_flags_target();
    }
}

bool T1MetalRenderer::store_world_normal_enabled() const noexcept {
    return impl_ ? impl_->store_world_normal_flag : false;
}

T1MetalExternalTargets T1MetalRenderer::external_target_handles() const noexcept {
    T1MetalExternalTargets out{};
    if (!impl_ || !impl_->initialized) return out;
    out.device     = (__bridge void*)impl_->device;
    out.queue      = (__bridge void*)impl_->queue;
    out.color_out  = (__bridge void*)impl_->rt_color_out;
    out.depth      = (__bridge void*)impl_->rt_depth;
    out.octn_flags = (__bridge void*)impl_->rt_octn_flags;
    out.width      = impl_->cfg.width;
    out.height     = impl_->cfg.height;
    return out;
}

uint32_t T1MetalRenderer::register_static_mesh(const ReifyVertex* verts, uint32_t vert_count,
                                               const uint32_t* indices, uint32_t index_count,
                                               std::string* out_error) {
    @autoreleasepool {
        if (!impl_->initialized) {
            impl_->record_resource_error("register_static_mesh: renderer not initialized", out_error);
            return T1_INVALID_INDEX;
        }
        if (!verts || !indices || vert_count == 0u || index_count == 0u) {
            impl_->record_resource_error("register_static_mesh: null pointers or zero vertex/index count", out_error);
            return T1_INVALID_INDEX;
        }
        const bool reuse_slot = !impl_->free_mesh_slots.empty();
        if (!reuse_slot && impl_->meshes.size() >= impl_->cfg.max_meshes) {
            impl_->record_resource_error("register_static_mesh: max_meshes capacity exceeded (" +
                                         std::to_string(impl_->cfg.max_meshes) + ")", out_error);
            return T1_INVALID_INDEX;
        }
        const auto saved_vbo_pool = impl_->free_vbo_slices;
        const auto saved_ibo_pool = impl_->free_ibo_slices;
        const uint32_t saved_nv   = impl_->next_vertex_offset;
        const uint32_t saved_ni   = impl_->next_index_offset;
        uint32_t voff = 0u, vcap = 0u, ioff = 0u, icap = 0u;
        if (!Impl::alloc_buffer_slice(impl_->free_vbo_slices, impl_->next_vertex_offset, impl_->cfg.max_vertices, vert_count, voff, vcap) ||
            !Impl::alloc_buffer_slice(impl_->free_ibo_slices, impl_->next_index_offset, impl_->cfg.max_indices, index_count, ioff, icap)) {
            impl_->free_vbo_slices    = saved_vbo_pool;
            impl_->free_ibo_slices    = saved_ibo_pool;
            impl_->next_vertex_offset = saved_nv;
            impl_->next_index_offset  = saved_ni;
            impl_->record_resource_error("register_static_mesh: unified VBO/IBO capacity exceeded (verts=" +
                                         std::to_string(impl_->next_vertex_offset + vert_count) + "/" +
                                         std::to_string(impl_->cfg.max_vertices) + ", indices=" +
                                         std::to_string(impl_->next_index_offset + index_count) + "/" +
                                         std::to_string(impl_->cfg.max_indices) + ")", out_error);
            return T1_INVALID_INDEX;
        }

        uint32_t mesh_id = 0u;
        uint32_t gen     = 1u;
        if (reuse_slot) {
            mesh_id = impl_->free_mesh_slots.front();
            impl_->free_mesh_slots.erase(impl_->free_mesh_slots.begin());
            gen = (impl_->meshes[mesh_id].generation == 0u) ? 1u : impl_->meshes[mesh_id].generation;
        } else {
            mesh_id = static_cast<uint32_t>(impl_->meshes.size());
        }

        impl_->upload_buffer_slice(impl_->unified_vbo,
                                   static_cast<uint64_t>(voff) * sizeof(ReifyVertex),
                                   verts,
                                   static_cast<uint64_t>(vert_count) * sizeof(ReifyVertex));
        impl_->upload_buffer_slice(impl_->unified_ibo,
                                   static_cast<uint64_t>(ioff) * sizeof(uint32_t),
                                   indices,
                                   static_cast<uint64_t>(index_count) * sizeof(uint32_t));

        T1MetalMeshAllocation alloc{};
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
        alloc.created_frame   = impl_->frame_counter;
        alloc.is_skinned      = false;
        alloc.skin_slot       = T1_INVALID_INDEX;
        alloc.default_mat_id  = verts[0].material_index;
        compute_bound_sphere_static(verts, vert_count, alloc.bound_sphere);
        if (reuse_slot) {
            impl_->meshes[mesh_id] = alloc;
        } else {
            impl_->meshes.push_back(alloc);
        }

        if (alloc.mesh_id < impl_->cpu_mesh_table.size()) {
            AeGpuMeshDesc desc{};
            std::memcpy(desc.bound_sphere, alloc.bound_sphere, sizeof(float) * 4);
            desc.vertex_offset      = voff;
            desc.vertex_count       = vert_count;
            desc.index_offset       = ioff;
            desc.index_count        = index_count;
            desc.is_skinned         = 0u;
            desc.skin_slot          = T1_INVALID_INDEX;
            desc.prev_vertex_offset = T1_INVALID_INDEX;
            impl_->cpu_mesh_table[alloc.mesh_id] = desc;
        }
        return alloc.mesh_id;
    }
}

bool T1MetalRenderer::update_static_mesh(uint32_t mesh_id,
                                         const ReifyVertex* verts, uint32_t vert_count,
                                         const uint32_t* indices, uint32_t index_count,
                                         std::string* out_error) {
    @autoreleasepool {
        if (!impl_->initialized) {
            impl_->record_resource_error("update_static_mesh: renderer not initialized", out_error);
            return false;
        }
        if (mesh_id >= impl_->meshes.size() || !impl_->meshes[mesh_id].alive || impl_->meshes[mesh_id].is_skinned) {
            impl_->record_resource_error("update_static_mesh: invalid, unregistered, or skinned mesh_id", out_error);
            return false;
        }
        if (!verts || !indices || vert_count == 0u || index_count == 0u) {
            impl_->record_resource_error("update_static_mesh: null pointers or zero vertex/index count", out_error);
            return false;
        }

        auto& alloc = impl_->meshes[mesh_id];
        const uint32_t old_voff          = alloc.vertex_offset;
        const uint32_t old_vcap          = (alloc.vertex_capacity > 0u) ? alloc.vertex_capacity : alloc.vertex_count;
        const uint32_t old_ioff          = alloc.index_offset;
        const uint32_t old_icap          = (alloc.index_capacity > 0u) ? alloc.index_capacity : alloc.index_count;
        const uint64_t old_created_frame = alloc.created_frame;
        const bool     never_rendered    = (old_created_frame == impl_->frame_counter);

        // True Copy-On-Write (COW): allocate NEW VBO/IBO slices first; on failure keep existing mesh intact,
        // and on success defer-reclaim the old slices for 3 frames-in-flight (or reclaim immediately if this
        // mesh has never been referenced by any submitted GPU frame).
        const auto saved_vbo    = impl_->free_vbo_slices;
        const auto saved_ibo    = impl_->free_ibo_slices;
        const uint32_t saved_nv = impl_->next_vertex_offset;
        const uint32_t saved_ni = impl_->next_index_offset;
        uint32_t new_voff = 0u, new_vcap = 0u, new_ioff = 0u, new_icap = 0u;
        bool old_already_reclaimed = false;
        if (!Impl::alloc_buffer_slice(impl_->free_vbo_slices, impl_->next_vertex_offset, impl_->cfg.max_vertices, vert_count, new_voff, new_vcap) ||
            !Impl::alloc_buffer_slice(impl_->free_ibo_slices, impl_->next_index_offset, impl_->cfg.max_indices, index_count, new_ioff, new_icap)) {
            impl_->free_vbo_slices    = saved_vbo;
            impl_->free_ibo_slices    = saved_ibo;
            impl_->next_vertex_offset = saved_nv;
            impl_->next_index_offset  = saved_ni;
            bool coalesced_ok = false;
            if (never_rendered && vert_count <= impl_->cfg.max_vertices && index_count <= impl_->cfg.max_indices) {
                Impl::return_free_slice(impl_->free_vbo_slices, impl_->next_vertex_offset, old_voff, old_vcap);
                Impl::return_free_slice(impl_->free_ibo_slices, impl_->next_index_offset, old_ioff, old_icap);
                if (Impl::alloc_buffer_slice(impl_->free_vbo_slices, impl_->next_vertex_offset, impl_->cfg.max_vertices, vert_count, new_voff, new_vcap) &&
                    Impl::alloc_buffer_slice(impl_->free_ibo_slices, impl_->next_index_offset, impl_->cfg.max_indices, index_count, new_ioff, new_icap)) {
                    coalesced_ok          = true;
                    old_already_reclaimed = true;
                } else {
                    impl_->free_vbo_slices    = saved_vbo;
                    impl_->free_ibo_slices    = saved_ibo;
                    impl_->next_vertex_offset = saved_nv;
                    impl_->next_index_offset  = saved_ni;
                }
            }
            if (!coalesced_ok) {
                impl_->record_resource_error("update_static_mesh: unified VBO/IBO capacity exceeded", out_error);
                return false;
            }
        }

        impl_->upload_buffer_slice(impl_->unified_vbo,
                                   static_cast<uint64_t>(new_voff) * sizeof(ReifyVertex),
                                   verts,
                                   static_cast<uint64_t>(vert_count) * sizeof(ReifyVertex));
        impl_->upload_buffer_slice(impl_->unified_ibo,
                                   static_cast<uint64_t>(new_ioff) * sizeof(uint32_t),
                                   indices,
                                   static_cast<uint64_t>(index_count) * sizeof(uint32_t));

        alloc.vertex_offset   = new_voff;
        alloc.vertex_count    = vert_count;
        alloc.vertex_capacity = new_vcap;
        alloc.index_offset    = new_ioff;
        alloc.index_count     = index_count;
        alloc.index_capacity  = new_icap;
        alloc.default_mat_id  = verts[0].material_index;
        alloc.created_frame   = impl_->frame_counter;
        compute_bound_sphere_static(verts, vert_count, alloc.bound_sphere);

        if (mesh_id < impl_->cpu_mesh_table.size()) {
            AeGpuMeshDesc desc{};
            std::memcpy(desc.bound_sphere, alloc.bound_sphere, sizeof(float) * 4);
            desc.vertex_offset      = new_voff;
            desc.vertex_count       = vert_count;
            desc.index_offset       = new_ioff;
            desc.index_count        = index_count;
            desc.is_skinned         = 0u;
            desc.skin_slot          = T1_INVALID_INDEX;
            desc.prev_vertex_offset = T1_INVALID_INDEX;
            impl_->cpu_mesh_table[mesh_id] = desc;
        }

        if (never_rendered) {
            if (!old_already_reclaimed) {
                Impl::return_free_slice(impl_->free_vbo_slices, impl_->next_vertex_offset, old_voff, old_vcap);
                Impl::return_free_slice(impl_->free_ibo_slices, impl_->next_index_offset, old_ioff, old_icap);
            }
        } else {
            Impl::DeferredAssetReclaim d{};
            d.retire_frame   = impl_->frame_counter + impl_->deferred_frame_window();
            d.retire_gpu_seq = impl_->async->lifetime_frames_submitted.load(std::memory_order_acquire);
            d.vbo_offset     = old_voff;
            d.vbo_capacity   = old_vcap;
            d.ibo_offset     = old_ioff;
            d.ibo_capacity   = old_icap;
            impl_->deferred_reclaims.push_back(std::move(d));
            ++impl_->total_deferred_enqueued;
        }
        return true;
    }
}

bool T1MetalRenderer::update_static_mesh(T1MeshHandle handle,
                                         const ReifyVertex* verts, uint32_t vert_count,
                                         const uint32_t* indices, uint32_t index_count,
                                         std::string* out_error) {
    if (!is_valid_mesh_handle(handle)) {
        if (impl_) {
            ++impl_->stale_handle_rejections;
            impl_->record_resource_error("STALE_ASSET_HANDLE: update_static_mesh rejected stale or invalid handle", out_error);
        }
        return false;
    }
    return update_static_mesh(handle.slot(), verts, vert_count, indices, index_count, out_error);
}

bool T1MetalRenderer::unregister_static_mesh(uint32_t mesh_id, std::string* out_error) {
    @autoreleasepool {
        if (!impl_->initialized) {
            impl_->record_resource_error("unregister_static_mesh: renderer not initialized", out_error);
            return false;
        }
        if (mesh_id >= impl_->meshes.size() || !impl_->meshes[mesh_id].alive || impl_->meshes[mesh_id].is_skinned) {
            ++impl_->stale_handle_rejections;
            impl_->record_resource_error("STALE_ASSET_HANDLE: unregister_static_mesh: invalid, already unregistered, or skinned mesh_id", out_error);
            return false;
        }
        auto& alloc = impl_->meshes[mesh_id];
        const uint32_t voff           = alloc.vertex_offset;
        const uint32_t vcap           = (alloc.vertex_capacity > 0u) ? alloc.vertex_capacity : alloc.vertex_count;
        const uint32_t ioff           = alloc.index_offset;
        const uint32_t icap           = (alloc.index_capacity > 0u) ? alloc.index_capacity : alloc.index_count;
        const bool     never_rendered = (alloc.created_frame == impl_->frame_counter);

        alloc.alive           = false;
        alloc.pending_retire  = !never_rendered;
        alloc.generation      = Impl::next_asset_gen(alloc.generation);
        alloc.vertex_offset   = 0u;
        alloc.vertex_count    = 0u;
        alloc.vertex_capacity = 0u;
        alloc.index_offset    = 0u;
        alloc.index_count     = 0u;
        alloc.index_capacity  = 0u;
        alloc.bound_sphere[0] = 0.0f; alloc.bound_sphere[1] = 0.0f;
        alloc.bound_sphere[2] = 0.0f; alloc.bound_sphere[3] = 0.0f;

        if (mesh_id < impl_->cpu_mesh_table.size()) {
            AeGpuMeshDesc desc{};
            desc.skin_slot          = T1_INVALID_INDEX;
            desc.prev_vertex_offset = T1_INVALID_INDEX;
            impl_->cpu_mesh_table[mesh_id] = desc;
        }

        if (never_rendered) {
            Impl::return_free_slice(impl_->free_vbo_slices, impl_->next_vertex_offset, voff, vcap);
            Impl::return_free_slice(impl_->free_ibo_slices, impl_->next_index_offset, ioff, icap);
            impl_->free_mesh_slots.push_back(mesh_id);
        } else {
            Impl::DeferredAssetReclaim d{};
            d.retire_frame   = impl_->frame_counter + impl_->deferred_frame_window();
            d.retire_gpu_seq = impl_->async->lifetime_frames_submitted.load(std::memory_order_acquire);
            d.mesh_slot      = mesh_id;
            d.vbo_offset     = voff;
            d.vbo_capacity   = vcap;
            d.ibo_offset     = ioff;
            d.ibo_capacity   = icap;
            impl_->deferred_reclaims.push_back(std::move(d));
            ++impl_->total_deferred_enqueued;
        }
        return true;
    }
}

bool T1MetalRenderer::unregister_skinned_mesh(uint32_t mesh_id, std::string* out_error) {
    @autoreleasepool {
        if (!impl_->initialized) {
            impl_->record_resource_error("unregister_skinned_mesh: renderer not initialized", out_error);
            return false;
        }
        if (mesh_id >= impl_->meshes.size() || !impl_->meshes[mesh_id].alive || !impl_->meshes[mesh_id].is_skinned) {
            ++impl_->stale_handle_rejections;
            impl_->record_resource_error("STALE_ASSET_HANDLE: unregister_skinned_mesh: invalid, already unregistered, or non-skinned mesh_id", out_error);
            return false;
        }
        auto& alloc = impl_->meshes[mesh_id];
        const uint32_t skin_slot = alloc.skin_slot;
        const uint32_t voff = alloc.vertex_offset;
        const uint32_t vcap = (alloc.vertex_capacity > 0u) ? alloc.vertex_capacity : alloc.vertex_count;

        Impl::DeferredAssetReclaim d{};
        d.retire_frame   = impl_->frame_counter + impl_->deferred_frame_window();
        d.retire_gpu_seq = impl_->async->lifetime_frames_submitted.load(std::memory_order_acquire);
        d.mesh_slot      = mesh_id;
        d.skin_slot      = skin_slot;
        d.vbo_offset     = voff;
        d.vbo_capacity   = vcap;

        if (skin_slot < impl_->skin_meshes.size()) {
            auto& sms = impl_->skin_meshes[skin_slot];
            impl_->release_skinned_geom_lease(sms.geom_lease_id, d);
            impl_->release_morph_delta_lease(sms.morph_lease_id, &d);
            sms.alive                = false;
            sms.morph_target_count   = 0u;
            sms.morph_delta_offset   = 0u;
            sms.morph_delta_capacity = 0u;
            sms.default_morph_weights.clear();
        }
        impl_->prev_morph_weights_by_mesh.erase(mesh_id);

        alloc.alive           = false;
        alloc.pending_retire  = true;
        alloc.is_skinned      = false;
        alloc.skin_slot       = T1_INVALID_INDEX;
        alloc.generation      = Impl::next_asset_gen(alloc.generation);
        alloc.vertex_offset   = 0u;
        alloc.vertex_count    = 0u;
        alloc.vertex_capacity = 0u;
        alloc.index_offset    = 0u;
        alloc.index_count     = 0u;
        alloc.index_capacity  = 0u;
        alloc.bound_sphere[0] = 0.0f; alloc.bound_sphere[1] = 0.0f;
        alloc.bound_sphere[2] = 0.0f; alloc.bound_sphere[3] = 0.0f;

        if (mesh_id < impl_->cpu_mesh_table.size()) {
            AeGpuMeshDesc desc{};
            desc.skin_slot          = T1_INVALID_INDEX;
            desc.prev_vertex_offset = T1_INVALID_INDEX;
            impl_->cpu_mesh_table[mesh_id] = desc;
        }

        impl_->deferred_reclaims.push_back(std::move(d));
        ++impl_->total_deferred_enqueued;
        return true;
    }
}

bool T1MetalRenderer::unregister_skinned_mesh(T1MeshHandle handle, std::string* out_error) {
    if (!is_valid_mesh_handle(handle)) {
        if (impl_) {
            ++impl_->stale_handle_rejections;
            impl_->record_resource_error("STALE_ASSET_HANDLE: unregister_skinned_mesh rejected stale or invalid handle", out_error);
        }
        return false;
    }
    return unregister_skinned_mesh(handle.slot(), out_error);
}

bool T1MetalRenderer::unload_mesh(T1MeshHandle handle, std::string* out_error) {
    if (!is_valid_mesh_handle(handle)) {
        if (impl_) {
            ++impl_->stale_handle_rejections;
            impl_->record_resource_error("STALE_ASSET_HANDLE: unload_mesh rejected stale or invalid handle", out_error);
        }
        return false;
    }
    const uint32_t s = handle.slot();
    if (impl_->meshes[s].is_skinned) {
        return unregister_skinned_mesh(s, out_error);
    }
    return unregister_static_mesh(s, out_error);
}

uint32_t T1MetalRenderer::register_skinned_mesh(const T1SkinBindVertex* bind_verts, uint32_t vert_count,
                                                const uint32_t* indices, uint32_t index_count,
                                                uint32_t bone_count,
                                                std::string* out_error) {
    if (!bind_verts || vert_count == 0u) {
        if (!impl_->initialized) {
            impl_->record_resource_error("register_skinned_mesh: renderer not initialized", out_error);
        } else {
            impl_->record_resource_error("register_skinned_mesh: null pointers or zero vertex/index count", out_error);
        }
        return T1_INVALID_INDEX;
    }
    std::vector<T1SkinBindVertex8> promoted(vert_count);
    for (uint32_t i = 0u; i < vert_count; ++i) {
        promoted[i] = T1SkinBindVertex8::from_4bone(bind_verts[i]);
    }
    return register_skinned_mesh_8(promoted.data(), vert_count, indices, index_count, bone_count, out_error);
}

uint32_t T1MetalRenderer::register_skinned_mesh_8(const T1SkinBindVertex8* bind_verts, uint32_t vert_count,
                                                  const uint32_t* indices, uint32_t index_count,
                                                  uint32_t bone_count,
                                                  std::string* out_error) {
    @autoreleasepool {
        if (!impl_->initialized) {
            impl_->record_resource_error("register_skinned_mesh_8: renderer not initialized", out_error);
            return T1_INVALID_INDEX;
        }
        if (!bind_verts || !indices || vert_count == 0u || index_count == 0u) {
            impl_->record_resource_error("register_skinned_mesh_8: null pointers or zero vertex/index count", out_error);
            return T1_INVALID_INDEX;
        }
        const bool reuse_mesh = !impl_->free_mesh_slots.empty();
        const bool reuse_skin = !impl_->free_skin_slots.empty();
        if ((!reuse_mesh && impl_->meshes.size() >= impl_->cfg.max_meshes) ||
            (!reuse_skin && impl_->skin_meshes.size() >= impl_->cfg.max_meshes)) {
            impl_->record_resource_error("register_skinned_mesh_8: max_meshes capacity exceeded (" +
                                         std::to_string(impl_->cfg.max_meshes) + ")", out_error);
            return T1_INVALID_INDEX;
        }

        const auto saved_vbo   = impl_->free_vbo_slices;
        const auto saved_ibo   = impl_->free_ibo_slices;
        const auto saved_sbind = impl_->free_skin_bind_slices;
        const uint32_t saved_nv = impl_->next_vertex_offset;
        const uint32_t saved_ni = impl_->next_index_offset;
        const uint32_t saved_nb = impl_->next_skin_bind_off;

        uint32_t voff = 0u, vcap = 0u, ioff = 0u, icap = 0u, boff = 0u, bcap = 0u;
        if (!Impl::alloc_buffer_slice(impl_->free_vbo_slices, impl_->next_vertex_offset, impl_->cfg.max_vertices, vert_count, voff, vcap) ||
            !Impl::alloc_buffer_slice(impl_->free_ibo_slices, impl_->next_index_offset, impl_->cfg.max_indices, index_count, ioff, icap) ||
            !Impl::alloc_buffer_slice(impl_->free_skin_bind_slices, impl_->next_skin_bind_off, impl_->cfg.max_skin_bind_verts, vert_count, boff, bcap)) {
            impl_->free_vbo_slices       = saved_vbo;
            impl_->free_ibo_slices       = saved_ibo;
            impl_->free_skin_bind_slices = saved_sbind;
            impl_->next_vertex_offset    = saved_nv;
            impl_->next_index_offset     = saved_ni;
            impl_->next_skin_bind_off    = saved_nb;
            impl_->record_resource_error("register_skinned_mesh_8: VBO/IBO/skin_bind capacity exceeded", out_error);
            return T1_INVALID_INDEX;
        }

        uint32_t mesh_id = 0u;
        uint32_t gen     = 1u;
        if (reuse_mesh) {
            mesh_id = impl_->free_mesh_slots.front();
            impl_->free_mesh_slots.erase(impl_->free_mesh_slots.begin());
            gen = (impl_->meshes[mesh_id].generation == 0u) ? 1u : impl_->meshes[mesh_id].generation;
        } else {
            mesh_id = static_cast<uint32_t>(impl_->meshes.size());
        }
        uint32_t skin_slot = 0u;
        if (reuse_skin) {
            skin_slot = impl_->free_skin_slots.front();
            impl_->free_skin_slots.erase(impl_->free_skin_slots.begin());
        } else {
            skin_slot = static_cast<uint32_t>(impl_->skin_meshes.size());
        }

        impl_->upload_buffer_slice(impl_->skin_bind_buf,
                                   static_cast<uint64_t>(boff) * sizeof(T1SkinBindVertex8),
                                   bind_verts,
                                   static_cast<uint64_t>(vert_count) * sizeof(T1SkinBindVertex8));
        std::vector<ReifyVertex> init_v(vert_count);
        std::vector<float> init_prev_pos(static_cast<size_t>(vert_count) * 4u);
        for (uint32_t i = 0; i < vert_count; ++i) {
            init_v[i].pos[0]         = bind_verts[i].pos_u[0];
            init_v[i].pos[1]         = bind_verts[i].pos_u[1];
            init_v[i].pos[2]         = bind_verts[i].pos_u[2];
            init_v[i].u              = bind_verts[i].pos_u[3];
            init_v[i].norm[0]        = bind_verts[i].norm_v[0];
            init_v[i].norm[1]        = bind_verts[i].norm_v[1];
            init_v[i].norm[2]        = bind_verts[i].norm_v[2];
            init_v[i].v              = bind_verts[i].norm_v[3];
            std::memcpy(init_v[i].tangent, bind_verts[i].tangent, sizeof(float) * 4);
            init_v[i].material_index = bind_verts[i].material_index;
            init_v[i].rough_scale    = bind_verts[i].rough_scale;
            init_v[i].metal_scale    = bind_verts[i].metal_scale;
            init_v[i].ao             = bind_verts[i].ao;
            init_prev_pos[i * 4u + 0u] = bind_verts[i].pos_u[0];
            init_prev_pos[i * 4u + 1u] = bind_verts[i].pos_u[1];
            init_prev_pos[i * 4u + 2u] = bind_verts[i].pos_u[2];
            init_prev_pos[i * 4u + 3u] = 1.0f;
        }
        impl_->upload_buffer_slice(impl_->unified_vbo,
                                   static_cast<uint64_t>(voff) * sizeof(ReifyVertex),
                                   init_v.data(),
                                   static_cast<uint64_t>(vert_count) * sizeof(ReifyVertex));
        if (impl_->taa_motion_bufs_allocated) {
            impl_->upload_buffer_slice(impl_->unified_prev_pos_buf,
                                       static_cast<uint64_t>(voff) * sizeof(float) * 4u,
                                       init_prev_pos.data(),
                                       static_cast<uint64_t>(vert_count) * sizeof(float) * 4u);
        }
        impl_->upload_buffer_slice(impl_->unified_ibo,
                                   static_cast<uint64_t>(ioff) * sizeof(uint32_t),
                                   indices,
                                   static_cast<uint64_t>(index_count) * sizeof(uint32_t));

        T1SkinMeshSlot sms{};
        sms.skin_slot         = skin_slot;
        sms.mesh_id           = mesh_id;
        sms.bind_offset       = boff;
        sms.bind_capacity     = bcap;
        sms.vertex_count      = vert_count;
        sms.out_vertex_offset = voff;
        sms.bone_count        = bone_count;
        sms.geom_lease_id     = impl_->alloc_skinned_geom_lease(ioff, icap, boff, bcap);
        sms.morph_lease_id    = T1_INVALID_INDEX;
        sms.owns_bind_and_ibo = true;
        sms.alive             = true;
        if (reuse_skin) impl_->skin_meshes[skin_slot] = sms;
        else            impl_->skin_meshes.push_back(sms);

        T1MetalMeshAllocation alloc{};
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
        alloc.skin_slot       = skin_slot;
        alloc.default_mat_id  = bind_verts[0].material_index;
        compute_bound_sphere_skinned8(bind_verts, vert_count, alloc.bound_sphere);
        if (reuse_mesh) impl_->meshes[mesh_id] = alloc;
        else            impl_->meshes.push_back(alloc);

        if (mesh_id < impl_->cpu_mesh_table.size()) {
            AeGpuMeshDesc desc{};
            std::memcpy(desc.bound_sphere, alloc.bound_sphere, sizeof(float) * 4);
            desc.vertex_offset      = voff;
            desc.vertex_count       = vert_count;
            desc.index_offset       = ioff;
            desc.index_count        = index_count;
            desc.is_skinned         = 1u;
            desc.skin_slot          = skin_slot;
            desc.bind_offset        = boff;
            desc.prev_vertex_offset = T1_INVALID_INDEX;
            desc.bone_count         = bone_count;
            desc.pad0               = 0u;
            impl_->cpu_mesh_table[mesh_id] = desc;
            if (skin_slot < impl_->cfg.max_meshes) {
                static_cast<uint32_t*>([impl_->skin_slot_mesh_buf contents])[skin_slot] = mesh_id;
            }
        }
        return mesh_id;
    }
}

bool T1MetalRenderer::set_mesh_morph_targets(uint32_t mesh_id,
                                             const T1MorphTargetDesc* targets,
                                             uint32_t target_count,
                                             std::string* out_error) {
    @autoreleasepool {
        if (!impl_->initialized) {
            impl_->record_resource_error("set_mesh_morph_targets: renderer not initialized", out_error);
            return false;
        }
        if (mesh_id >= impl_->meshes.size() || !impl_->meshes[mesh_id].alive || !impl_->meshes[mesh_id].is_skinned ||
            impl_->meshes[mesh_id].skin_slot >= impl_->skin_meshes.size()) {
            impl_->record_resource_error("set_mesh_morph_targets: mesh_id is not a registered skinned/deformable mesh", out_error);
            return false;
        }
        if (target_count > T1_MAX_MORPH_TARGETS) {
            impl_->record_resource_error("set_mesh_morph_targets: target_count exceeds T1_MAX_MORPH_TARGETS (64)", out_error);
            return false;
        }
        auto& sms = impl_->skin_meshes[impl_->meshes[mesh_id].skin_slot];
        if (target_count == 0u || !targets) {
            impl_->release_morph_delta_lease(sms.morph_lease_id, nullptr);
            sms.morph_target_count   = 0u;
            sms.morph_delta_offset   = 0u;
            sms.morph_delta_capacity = 0u;
            sms.default_morph_weights.clear();
            if (mesh_id < impl_->cpu_mesh_table.size()) impl_->cpu_mesh_table[mesh_id].pad0 = 0u;
            return true;
        }

        const uint32_t vc = sms.vertex_count;
        for (uint32_t m = 0u; m < target_count; ++m) {
            if (targets[m].deltas.size() != vc) {
                impl_->record_resource_error("set_mesh_morph_targets: target " + std::to_string(m) +
                                             " delta count (" + std::to_string(targets[m].deltas.size()) +
                                             ") does not match mesh vertex_count (" + std::to_string(vc) + ")", out_error);
                return false;
            }
        }

        const uint32_t total_elems = target_count * vc;
        uint32_t base_off = 0u;
        uint32_t base_cap = 0u;
        if (!Impl::alloc_buffer_slice(impl_->free_morph_delta_slices, impl_->next_morph_delta_off, impl_->morph_delta_cap,
                                      total_elems, base_off, base_cap)) {
            wait_idle();
            const uint32_t needed = impl_->next_morph_delta_off + total_elems;
            uint32_t new_cap = std::max(impl_->morph_delta_cap * 2u, needed);
            id<MTLBuffer> new_buf = [impl_->device newBufferWithLength:static_cast<uint64_t>(new_cap) * sizeof(T1MorphDelta)
                                                               options:MTLResourceStorageModePrivate];
            if (!new_buf) {
                impl_->record_resource_error("set_mesh_morph_targets: failed to allocate morph_delta_buf", out_error);
                return false;
            }
            if (impl_->next_morph_delta_off > 0u && impl_->morph_delta_buf != nil) {
                id<MTLCommandBuffer> cb = [impl_->queue commandBuffer];
                id<MTLBlitCommandEncoder> blit = [cb blitCommandEncoder];
                [blit copyFromBuffer:impl_->morph_delta_buf sourceOffset:0
                            toBuffer:new_buf destinationOffset:0
                                size:static_cast<uint64_t>(impl_->next_morph_delta_off) * sizeof(T1MorphDelta)];
                [blit endEncoding];
                [cb commit];
                [cb waitUntilCompleted];
            }
            impl_->morph_delta_buf = new_buf;
            impl_->morph_delta_cap = new_cap;
            base_off = impl_->next_morph_delta_off;
            base_cap = total_elems;
            impl_->next_morph_delta_off += total_elems;
        }

        std::vector<T1MorphDelta> packed;
        packed.reserve(static_cast<size_t>(target_count) * vc);
        std::vector<float> def_w(target_count, 0.0f);
        for (uint32_t m = 0u; m < target_count; ++m) {
            packed.insert(packed.end(), targets[m].deltas.begin(), targets[m].deltas.end());
            def_w[m] = std::isfinite(targets[m].default_weight) ? targets[m].default_weight : 0.0f;
        }
        impl_->upload_buffer_slice(impl_->morph_delta_buf,
                                   static_cast<uint64_t>(base_off) * sizeof(T1MorphDelta),
                                   packed.data(),
                                   static_cast<uint64_t>(packed.size()) * sizeof(T1MorphDelta));

        impl_->release_morph_delta_lease(sms.morph_lease_id, nullptr);
        sms.morph_lease_id        = impl_->alloc_morph_delta_lease(base_off, base_cap);
        sms.morph_delta_offset    = base_off;
        sms.morph_delta_capacity  = base_cap;
        sms.morph_target_count    = target_count;
        sms.default_morph_weights = std::move(def_w);
        impl_->has_any_morph_mesh = true;

        if (mesh_id < impl_->cpu_mesh_table.size()) {
            impl_->cpu_mesh_table[mesh_id].pad0 = target_count;
        }
        return true;
    }
}

uint32_t T1MetalRenderer::mesh_morph_target_count(uint32_t mesh_id) const noexcept {
    if (!impl_ || !impl_->initialized || mesh_id >= impl_->meshes.size()) return 0u;
    const auto& m = impl_->meshes[mesh_id];
    if (!m.alive || !m.is_skinned || m.skin_slot >= impl_->skin_meshes.size() || !impl_->skin_meshes[m.skin_slot].alive) return 0u;
    return impl_->skin_meshes[m.skin_slot].morph_target_count;
}

uint32_t T1MetalRenderer::clone_skinned_mesh_slot(uint32_t src_mesh_id, std::string* out_error) {
    @autoreleasepool {
        if (!impl_->initialized) {
            impl_->record_resource_error("clone_skinned_mesh_slot: renderer not initialized", out_error);
            return T1_INVALID_INDEX;
        }
        if (src_mesh_id >= impl_->meshes.size() || !impl_->meshes[src_mesh_id].alive) {
            impl_->record_resource_error("clone_skinned_mesh_slot: invalid src_mesh_id", out_error);
            return T1_INVALID_INDEX;
        }
        const auto src = impl_->meshes[src_mesh_id];
        if (!src.is_skinned || src.skin_slot >= impl_->skin_meshes.size() || !impl_->skin_meshes[src.skin_slot].alive) {
            impl_->record_resource_error("clone_skinned_mesh_slot: source mesh is not skinned", out_error);
            return T1_INVALID_INDEX;
        }
        const bool reuse_mesh = !impl_->free_mesh_slots.empty();
        const bool reuse_skin = !impl_->free_skin_slots.empty();
        if ((!reuse_mesh && impl_->meshes.size() >= impl_->cfg.max_meshes) ||
            (!reuse_skin && impl_->skin_meshes.size() >= impl_->cfg.max_meshes)) {
            impl_->record_resource_error("clone_skinned_mesh_slot: max_meshes capacity exceeded", out_error);
            return T1_INVALID_INDEX;
        }
        uint32_t voff = 0u, vcap = 0u;
        if (!Impl::alloc_buffer_slice(impl_->free_vbo_slices, impl_->next_vertex_offset, impl_->cfg.max_vertices, src.vertex_count, voff, vcap)) {
            impl_->record_resource_error("clone_skinned_mesh_slot: VBO capacity exceeded", out_error);
            return T1_INVALID_INDEX;
        }
        const auto src_sm = impl_->skin_meshes[src.skin_slot];

        // Copy initial bind-pose vertices from source VBO slice so unskinned frames stay valid
        id<MTLCommandBuffer> cb = [impl_->queue commandBuffer];
        id<MTLBlitCommandEncoder> blit = [cb blitCommandEncoder];
        [blit copyFromBuffer:impl_->unified_vbo
                sourceOffset:static_cast<uint64_t>(src.vertex_offset) * sizeof(ReifyVertex)
                    toBuffer:impl_->unified_vbo
           destinationOffset:static_cast<uint64_t>(voff) * sizeof(ReifyVertex)
                        size:static_cast<uint64_t>(src.vertex_count) * sizeof(ReifyVertex)];
        if (impl_->taa_motion_bufs_allocated) {
            [blit copyFromBuffer:impl_->unified_prev_pos_buf
                    sourceOffset:static_cast<uint64_t>(src.vertex_offset) * sizeof(float) * 4u
                        toBuffer:impl_->unified_prev_pos_buf
               destinationOffset:static_cast<uint64_t>(voff) * sizeof(float) * 4u
                            size:static_cast<uint64_t>(src.vertex_count) * sizeof(float) * 4u];
        }
        [blit endEncoding];
        [cb commit];
        [cb waitUntilCompleted];

        uint32_t mesh_id = 0u;
        uint32_t gen     = 1u;
        if (reuse_mesh) {
            mesh_id = impl_->free_mesh_slots.front();
            impl_->free_mesh_slots.erase(impl_->free_mesh_slots.begin());
            gen = (impl_->meshes[mesh_id].generation == 0u) ? 1u : impl_->meshes[mesh_id].generation;
        } else {
            mesh_id = static_cast<uint32_t>(impl_->meshes.size());
        }
        uint32_t skin_slot = 0u;
        if (reuse_skin) {
            skin_slot = impl_->free_skin_slots.front();
            impl_->free_skin_slots.erase(impl_->free_skin_slots.begin());
        } else {
            skin_slot = static_cast<uint32_t>(impl_->skin_meshes.size());
        }

        T1SkinMeshSlot sms = src_sm;
        sms.skin_slot         = skin_slot;
        sms.mesh_id           = mesh_id;
        sms.out_vertex_offset = voff;
        sms.owns_bind_and_ibo = false;
        sms.alive             = true;
        impl_->retain_skinned_geom_lease(sms.geom_lease_id);
        impl_->retain_morph_delta_lease(sms.morph_lease_id);
        if (reuse_skin) impl_->skin_meshes[skin_slot] = sms;
        else            impl_->skin_meshes.push_back(sms);

        T1MetalMeshAllocation alloc = src;
        alloc.mesh_id         = mesh_id;
        alloc.generation      = gen;
        alloc.vertex_offset   = voff;
        alloc.vertex_capacity = vcap;
        alloc.alive           = true;
        alloc.pending_retire  = false;
        alloc.skin_slot       = skin_slot;
        if (reuse_mesh) impl_->meshes[mesh_id] = alloc;
        else            impl_->meshes.push_back(alloc);

        if (mesh_id < impl_->cpu_mesh_table.size() && src_mesh_id < impl_->cpu_mesh_table.size()) {
            AeGpuMeshDesc desc = impl_->cpu_mesh_table[src_mesh_id];
            desc.vertex_offset = voff;
            desc.skin_slot     = skin_slot;
            impl_->cpu_mesh_table[mesh_id] = desc;
        }
        if (skin_slot < impl_->cfg.max_meshes) {
            static_cast<uint32_t*>([impl_->skin_slot_mesh_buf contents])[skin_slot] = mesh_id;
        }
        return mesh_id;
    }
}

uint32_t T1MetalRenderer::register_material(const T1PbrMaterial& mat_in, std::string* out_error) {
    if (!impl_->initialized) {
        impl_->record_resource_error("register_material: renderer not initialized", out_error);
        return T1_INVALID_INDEX;
    }
    if (impl_->materials.size() >= impl_->cfg.max_materials) {
        impl_->record_resource_error("register_material: max_materials capacity exceeded (" +
                                     std::to_string(impl_->cfg.max_materials) + ")", out_error);
        return T1_INVALID_INDEX;
    }
    const T1PbrMaterial mat = t1_normalize_material(mat_in);
    if ((mat.flags & T1_MAT_FLAG_ALPHA_MASK) != 0u ||
        mat.blend_mode == T1BlendMode::AlphaMask) {
        impl_->has_alpha_mask_mat = true;
    }
    if (mat.blend_mode == T1BlendMode::AlphaBlend ||
        mat.blend_mode == T1BlendMode::WeightedOit) {
        impl_->has_translucent_mat = true;
    }
    if ((mat.flags & T1_MAT_FLAG_DOUBLE_SIDED) != 0u) {
        impl_->has_double_sided_mat = true;
    }
    if ((mat.flags & T1_MAT_FLAG_SURF_PROGRAM) != 0u) {
        impl_->has_surf_program_mat = true;
        impl_->has_aux_brdf_mat = true;
    }
    if ((mat.flags & T1_MAT_FLAG_MICRO_DETAIL) != 0u && mat.detail_strength > 0.001f) {
        impl_->has_micro_detail_mat = true;
    }
    if (mat.clearcoat > 0.01f) {
        impl_->has_aux_brdf_mat = true;
    }
    const uint32_t id = static_cast<uint32_t>(impl_->materials.size());
    impl_->materials.push_back(mat);
    auto* dst = static_cast<T1PbrMaterial*>([impl_->material_buf contents]);
    dst[id] = mat;
    auto* pdst = static_cast<T1CustomUserParamsGpu*>([impl_->custom_mat_params_buf contents]);
    std::memset(&pdst[id], 0, sizeof(T1CustomUserParamsGpu));
    std::memcpy(pdst[id].user_params, mat.custom_params, sizeof(mat.custom_params));
    return id;
}

uint32_t T1MetalRenderer::material_count() const noexcept {
    return impl_ ? static_cast<uint32_t>(impl_->materials.size()) : 0u;
}

void T1MetalRenderer::update_material(uint32_t mat_id, const T1PbrMaterial& mat_in) {
    if (!impl_->initialized || mat_id >= impl_->materials.size()) {
        if (impl_->initialized) {
            impl_->record_resource_error("update_material: invalid mat_id (" + std::to_string(mat_id) + ")");
        }
        return;
    }
    const T1PbrMaterial mat = t1_normalize_material(mat_in);
    if ((mat.flags & T1_MAT_FLAG_ALPHA_MASK) != 0u ||
        mat.blend_mode == T1BlendMode::AlphaMask) {
        impl_->has_alpha_mask_mat = true;
    }
    if (mat.blend_mode == T1BlendMode::AlphaBlend ||
        mat.blend_mode == T1BlendMode::WeightedOit) {
        impl_->has_translucent_mat = true;
    }
    if ((mat.flags & T1_MAT_FLAG_DOUBLE_SIDED) != 0u) {
        impl_->has_double_sided_mat = true;
    }
    if ((mat.flags & T1_MAT_FLAG_SURF_PROGRAM) != 0u) {
        impl_->has_surf_program_mat = true;
        impl_->has_aux_brdf_mat = true;
    }
    if ((mat.flags & T1_MAT_FLAG_MICRO_DETAIL) != 0u && mat.detail_strength > 0.001f) {
        impl_->has_micro_detail_mat = true;
    }
    if (mat.clearcoat > 0.01f) {
        impl_->has_aux_brdf_mat = true;
    }
    impl_->materials[mat_id] = mat;
    auto* dst = static_cast<T1PbrMaterial*>([impl_->material_buf contents]);
    dst[mat_id] = mat;
    auto* pdst = static_cast<T1CustomUserParamsGpu*>([impl_->custom_mat_params_buf contents]);
    std::memcpy(pdst[mat_id].user_params, mat.custom_params, sizeof(mat.custom_params));
}

void T1MetalRenderer::set_material_surf_program(uint32_t mat_id, const AeSurfProgram256& prog, bool enable_flag) {
    if (!impl_->initialized || mat_id >= impl_->materials.size()) {
        if (impl_->initialized) {
            impl_->record_resource_error("set_material_surf_program: invalid mat_id (" + std::to_string(mat_id) + ")");
        }
        return;
    }
    auto* sdst = static_cast<AeSurfProgram256*>([impl_->surf_program_buf contents]);
    sdst[mat_id] = prog;
    if (enable_flag) {
        impl_->materials[mat_id].flags |= T1_MAT_FLAG_SURF_PROGRAM;
        impl_->has_surf_program_mat = true;
        impl_->has_aux_brdf_mat = true;
        auto* mdst = static_cast<T1PbrMaterial*>([impl_->material_buf contents]);
        mdst[mat_id].flags = impl_->materials[mat_id].flags;
    }
}

void T1MetalRenderer::set_material_custom_params(uint32_t mat_id, const void* data, size_t bytes) {
    if (!impl_->initialized || mat_id >= impl_->materials.size() || !data || bytes == 0u) return;
    const size_t n = std::min<size_t>(bytes, sizeof(T1CustomUserParamsGpu));
    auto* pdst = static_cast<T1CustomUserParamsGpu*>([impl_->custom_mat_params_buf contents]);
    std::memset(&pdst[mat_id], 0, sizeof(T1CustomUserParamsGpu));
    std::memcpy(&pdst[mat_id], data, n);
    const size_t inline_n = std::min<size_t>(n, sizeof(impl_->materials[mat_id].custom_params));
    std::memcpy(impl_->materials[mat_id].custom_params, data, inline_n);
    auto* mdst = static_cast<T1PbrMaterial*>([impl_->material_buf contents]);
    std::memcpy(mdst[mat_id].custom_params, data, inline_n);
}

bool T1MetalRenderer::set_custom_material_shader(uint32_t slot_id,
                                                 const T1CustomMaterialShaderDesc& desc,
                                                 std::string* out_error) {
    @autoreleasepool {
        if (!impl_->initialized) {
            if (out_error) *out_error = "set_custom_material_shader: renderer not initialized";
            return false;
        }
        if (slot_id == 0u || slot_id > T1_MAX_CUSTOM_MATERIAL_SLOTS) {
            if (out_error) *out_error = "set_custom_material_shader: slot_id must be in [1..16]";
            return false;
        }
        if (desc.msl_source.empty()) {
            if (out_error) *out_error = "set_custom_material_shader: empty MSL source";
            return false;
        }

        const bool is_bsdf  = (desc.mode == T1CustomMaterialMode::CustomBsdf);
        const bool is_unlit = (desc.mode == T1CustomMaterialMode::UnlitColor);

        std::ostringstream oss;
        oss << kMetalT1ShaderSource << "\n";
        oss << "#define T1_CUSTOM_MODE_BSDF " << (is_bsdf ? 1 : 0) << "\n";
        oss << "constant uint T1_CLUSTER_X          = " << T1_CLUSTER_X << "u;\n";
        oss << "constant uint T1_CLUSTER_Y          = " << T1_CLUSTER_Y << "u;\n";
        oss << "constant uint T1_CLUSTER_Z          = " << T1_CLUSTER_Z << "u;\n";
        oss << "constant uint T1_CLUSTER_COUNT      = " << T1_CLUSTER_COUNT << "u;\n";
        oss << "constant uint T1_CLUSTER_MAX_LIGHTS = " << T1_CLUSTER_MAX_LIGHTS << "u;\n";
        oss << R"MSL(
using T1GpuLight = T1LightGpu;

struct ClusterGridGpu {
    float4 cluster_z_params;
    uint4  cluster_dims;
    uint   cluster_counts[T1_CLUSTER_COUNT];
    uint   cluster_indices[T1_CLUSTER_COUNT * T1_CLUSTER_MAX_LIGHTS];
};
)MSL";
        oss << "static_assert(sizeof(ClusterGridGpu) == " << sizeof(ClusterGridHostHeader)
            << "u, \"ClusterGridGpu size mismatch with host ClusterGridHostHeader\");\n";
        oss << R"MSL(
struct AeMat3x4Gpu {
    float4 r0;
    float4 r1;
    float4 r2;
};

struct AeGpuInstanceMetaGpu {
    uint mesh_id;
    uint material_override;
    uint object_id;
    uint flags;
    uint skin_pose_offset;
    uint draw_index;
    uint tint_rg_f16;
    uint tint_ba_f16;
};

struct AeGpuMeshDescGpu {
    float4 bound_sphere;
    uint   vertex_offset;
    uint   vertex_count;
    uint   index_offset;
    uint   index_count;
    uint   meshlet_offset;
    uint   meshlet_count;
    uint   is_skinned;
    uint   skin_slot;
    uint   bind_offset;
    uint   prev_vertex_offset;
    uint   bone_count;
    uint   pad0;
};

struct T1TaaUbo {
    float4x4 curr_unjit_vp;
    float4x4 curr_unjit_inv_vp;
    float4x4 prev_unjit_vp;
    float4   params;
};

struct T1CustomUserParams {
    float4 user_params[16];
};

struct T1CustomVertexIn {
    float3 world_pos;
    float3 world_normal;
    float4 world_tangent;
    float3 tangent_ws;
    float2 uv;
    float4 color;
    uint   instance_id;
    uint   material_id;
    bool   front_facing;
};

struct T1CustomSurface {
    float3 albedo           = float3(1.0f);
    float3 normal           = float3(0.0f, 1.0f, 0.0f);
    float  roughness        = 0.5f;
    float  metallic         = 0.0f;
    float3 emissive         = float3(0.0f);
    float  ao               = 1.0f;
    float  alpha            = 1.0f;
    float3 subsurface_color = float3(0.0f);
    float3 tangent_ws       = float3(0.0f);
    float4 custom_aux       = float4(0.0f);
};
using T1CustomSurfaceOut = T1CustomSurface;

struct T1LightSample {
    float3 L;
    float3 L_spec;
    float3 radiance;
    float  shadow_vis;
    float  thickness_m;
    float  source_radius_m;
    float  dist_m;
    uint   is_directional;
};

static inline float4x4 ae_mat3x4_to_mat4(AeMat3x4Gpu m) {
    return float4x4(
        float4(m.r0.x, m.r1.x, m.r2.x, 0.0f),
        float4(m.r0.y, m.r1.y, m.r2.y, 0.0f),
        float4(m.r0.z, m.r1.z, m.r2.z, 0.0f),
        float4(m.r0.w, m.r1.w, m.r2.w, 1.0f));
}

static inline float4 ae_unpack_tint(uint rg, uint ba) {
    half2 h0 = as_type<half2>(rg);
    half2 h1 = as_type<half2>(ba);
    return float4(float(h0.x), float(h0.y), float(h1.x), float(h1.y));
}

struct T1C11RasterOut {
    float4 position        [[position]];
    float3 world_pos;
    float3 world_nrm;
    float4 world_tan;
    float2 uv;
    float3 scale_ao;
    float4 curr_unjit_clip;
    float4 prev_unjit_clip;
    uint   mat_idx         [[flat]];
    uint   object_id       [[flat]];
    uint   inst_flags      [[flat]];
    float4 inst_tint       [[flat]];
};

struct T1C11GbufOut {
    float4 albedo_metal [[color(0)]];
    float4 normal_rough [[color(1)]];
    float4 emissive_ao  [[color(2)]];
    uint   object_id    [[color(3)]];
    float  depth_copy   [[color(4)]];
    uint   octn_flags   [[color(6)]];
    float2 motion_uv    [[color(7)]];
};

struct T1WboitOut {
    float4 accum  [[color(0)]];
    float4 reveal [[color(1)]];
};

static inline float t1_wboit_weight_cm(float alpha, float view_z) {
    float d = clamp(view_z / 50.0f, 0.0f, 0.99f);
    float w = alpha * max(1e-2f, 3e3f * pow(1.0f - d, 3.0f));
    return clamp(w, 1e-2f, 3e3f);
}

static inline T1C11RasterOut t1_custom_build_vout(
    device const ReifyVertexGpu*       verts,
    constant T1FrameUbo&               ubo,
    device const AeMat3x4Gpu*          sceneXforms,
    device const AeGpuInstanceMetaGpu* sceneMetas,
    uint vid,
    uint slot
) {
    ReifyVertexGpu v = verts[vid];
    float4x4 model = ae_mat3x4_to_mat4(sceneXforms[slot]);
    AeGpuInstanceMetaGpu meta = sceneMetas[slot];

    float4 wp = model * float4(v.pos_u.xyz, 1.0f);
    float3x3 m3   = float3x3(model[0].xyz, model[1].xyz, model[2].xyz);
    float3x3 nmat = t1_normal_mat3(m3);
    float3 wn = nmat * v.norm_v.xyz;
    float nl = length(wn);
    wn = (nl > 1e-6f) ? (wn / nl) : float3(0.0f, 1.0f, 0.0f);
    float3 wt = m3 * v.tangent.xyz;
    float tl = length(wt);
    wt = (tl > 1e-6f) ? (wt / tl) : float3(1.0f, 0.0f, 0.0f);

    T1C11RasterOut out;
    out.position        = ubo.view_proj * wp;
    out.world_pos       = wp.xyz;
    out.world_nrm       = wn;
    out.world_tan       = float4(wt, v.tangent.w);
    out.uv              = float2(v.pos_u.w, v.norm_v.w);
    out.scale_ao        = float3(v.rough_scale, v.metal_scale, v.ao);
    out.curr_unjit_clip = float4(0.0f);
    out.prev_unjit_clip = float4(0.0f);
    out.mat_idx         = (meta.material_override != T1_INVALID_INDEX) ? meta.material_override : v.material_index;
    out.object_id       = meta.object_id;
    out.inst_flags      = meta.flags;
    out.inst_tint       = ae_unpack_tint(meta.tint_rg_f16, meta.tint_ba_f16);
    return out;
}

vertex T1C11RasterOut t1_custom_mat_vert(
    device const ReifyVertexGpu*       verts           [[buffer(0)]],
    constant T1FrameUbo&               ubo             [[buffer(1)]],
    device const AeMat3x4Gpu*          sceneXforms     [[buffer(2)]],
    device const AeGpuInstanceMetaGpu* sceneMetas      [[buffer(3)]],
    device const uint*                 visMainIdx      [[buffer(4)]],
    device const AeMat3x4Gpu*          scenePrevXforms [[buffer(5)]],
    device const float4*               unifiedPrevPos  [[buffer(6)]],
    device const AeGpuMeshDescGpu*     meshTable       [[buffer(7)]],
    constant T1TaaUbo&                 taa             [[buffer(8)]],
    uint vid [[vertex_id]],
    uint iid [[instance_id]]
) {
    uint slot = visMainIdx[iid];
    T1C11RasterOut out = t1_custom_build_vout(verts, ubo, sceneXforms, sceneMetas, vid, slot);
    if (taa.params.y > 0.5f) {
        ReifyVertexGpu v = verts[vid];
        AeGpuInstanceMetaGpu meta = sceneMetas[slot];
        float4x4 prev_model = ae_mat3x4_to_mat4(scenePrevXforms[slot]);
        float3 prev_local = (meshTable[meta.mesh_id].is_skinned != 0u) ? unifiedPrevPos[vid].xyz : v.pos_u.xyz;
        float4 prev_wp = prev_model * float4(prev_local, 1.0f);
        out.curr_unjit_clip = taa.curr_unjit_vp * float4(out.world_pos, 1.0f);
        out.prev_unjit_clip = taa.prev_unjit_vp * prev_wp;
    }
    return out;
}

vertex T1C11RasterOut t1_custom_mat_trans_vert(
    device const ReifyVertexGpu*       verts       [[buffer(0)]],
    constant T1FrameUbo&               ubo         [[buffer(1)]],
    device const AeMat3x4Gpu*          sceneXforms [[buffer(2)]],
    device const AeGpuInstanceMetaGpu* sceneMetas  [[buffer(3)]],
    constant uint&                     slotIndex   [[buffer(4)]],
    uint vid [[vertex_id]]
) {
    return t1_custom_build_vout(verts, ubo, sceneXforms, sceneMetas, vid, slotIndex);
}

// --- User custom material shader source ---
)MSL";
        oss << desc.msl_source << "\n\n";
        oss << "constant uint kCustomSlotId = " << slot_id << "u;\n";
        oss << "constant bool kCustomUnlit = " << (is_unlit ? "true" : "false") << ";\n";
        oss << "constant bool kCustomAlphaMask = " << (desc.alpha_mask ? "true" : "false") << ";\n";
        oss << "constant bool kCustomDoubleSided = " << (desc.double_sided ? "true" : "false") << ";\n";
        oss << R"MSL(
static inline float3 t1_custom_eval_shaded_hdr(
    T1C11RasterOut                      in,
    T1CustomVertexIn                    vin,
    T1CustomSurface                     s,
    float3                              sn,
    float                               mat_clearcoat,
    constant T1FrameUbo&                ubo,
    device const T1LightGpu*            lights,
    constant T1CustomUserParams&        params,
    device const ClusterGridGpu*        cgrid,
    device const T1LocalShadowTableGpu* lsTbl,
    texture2d_array<float>              uCsmDepth,
    depth2d<float>                      uLocalShadowAtlas
) {
    if (kCustomUnlit) {
        return max(s.albedo + s.emissive, float3(0.0f));
    }
    int2 px = int2(in.position.xy);
    int2 dims = int2(max(ubo.dims_counts.xy, uint2(1u)));
    float2 uv = (float2(px) + 0.5f) / float2(dims);
    float3 to_cam = ubo.cam_pos.xyz - in.world_pos;
    float view_dist = length(to_cam);
    float3 V = to_cam / max(view_dist, 1e-5f);
    float pcss_rot = 6.2831853f * fract(52.9829189f * fract(dot(float2(px), float2(0.06711056f, 0.00583715f))));
    const bool recv_sh    = t1_inst_receives_shadow(in.inst_flags);
    const bool is_terrain = ((in.inst_flags & T1_INST_FLAG_IS_TERRAIN) != 0u);

    s.normal = sn;
    if (length(s.tangent_ws) < 1e-5f) s.tangent_ws = vin.tangent_ws;
    else s.tangent_ws = normalize(s.tangent_ws);
    float rough = clamp(s.roughness, 0.04f, 0.98f);
    float metal = clamp(s.metallic, 0.0f, 1.0f);
    float ao    = clamp(s.ao, 0.05f, 1.0f);
    float cc    = clamp(mat_clearcoat, 0.0f, 1.0f);
    float3 hdr  = float3(0.0f);

#if T1_CUSTOM_MODE_BSDF
    // Directional sun sample
    if (ubo.sun_dir.w > 1e-6f) {
        float3 Lsun = normalize(ubo.sun_dir.xyz);
        float sun_thick = 0.0f;
        float csm_vis = recv_sh
            ? eval_csm_pcss(in.world_pos, sn, Lsun, view_dist, pcss_rot, ubo, uCsmDepth, sun_thick, is_terrain)
            : 1.0f;
        T1LightSample ls;
        ls.L               = Lsun;
        ls.L_spec          = Lsun;
        ls.radiance        = ubo.sun_color.rgb * ubo.sun_dir.w;
        ls.shadow_vis      = csm_vis;
        ls.thickness_m     = sun_thick;
        ls.source_radius_m = ubo.ambient_sky.w;
        ls.dist_m          = 1000.0f;
        ls.is_directional  = 1u;
        hdr += max(eval_custom_bsdf(vin, s, ls, V, ubo, params), float3(0.0f));
    }

    // Clustered local, area & secondary directional lights (do NOT cull dot(N, L) <= 0 so backlit SSS receives thickness_m!)
    if (cgrid->cluster_dims.w != 0u && ubo.dims_counts.z > 0u) {
        float view_z = -(ubo.view * float4(in.world_pos, 1.0f)).z;
        uint cx = min(uint(uv.x * float(T1_CLUSTER_X)), T1_CLUSTER_X - 1u);
        uint cy = min(uint(uv.y * float(T1_CLUSTER_Y)), T1_CLUSTER_Y - 1u);
        float zn = max(cgrid->cluster_z_params.x, 0.05f);
        int cz = clamp(int(floor(log(max(view_z, zn)) * cgrid->cluster_z_params.z + cgrid->cluster_z_params.w)), 0, int(T1_CLUSTER_Z) - 1);
        uint cid = (uint(cz) * T1_CLUSTER_Y + cy) * T1_CLUSTER_X + cx;
        uint lcnt = min(cgrid->cluster_counts[cid] & 0x7FFFFFFFu, T1_CLUSTER_MAX_LIGHTS);
        uint base = cid * T1_CLUSTER_MAX_LIGHTS;
        for (uint k = 0u; k < lcnt; ++k) {
            uint li = cgrid->cluster_indices[base + k];
            T1LightGpu lg = lights[li];
            if (lg.light_type == 0u) {
                float dl = length(lg.dir_range.xyz);
                float3 Ldir = (dl > 1e-5f) ? (-lg.dir_range.xyz / dl) : float3(0.0f, 1.0f, 0.0f);
                T1LightSample ls;
                ls.L               = Ldir;
                ls.L_spec          = Ldir;
                ls.radiance        = lg.color_intensity.rgb * lg.color_intensity.w;
                ls.shadow_vis      = 1.0f;
                ls.thickness_m     = 0.0f;
                ls.source_radius_m = 0.0f;
                ls.dist_m          = 1000.0f;
                ls.is_directional  = 1u;
                hdr += max(eval_custom_bsdf(vin, s, ls, V, ubo, params), float3(0.0f));
                continue;
            }
            T1AreaEval ae = t1_eval_area_light(lg, in.world_pos, sn, V, rough);
            if (ae.att <= 1e-6f) continue;
            float thick_m = 0.0f;
            float lvis = recv_sh
                ? eval_local_shadow_pcss(li, in.world_pos, sn, ae.L, ae.dist_m,
                                         lg.pos_radius.xyz, ae.source_radius, pcss_rot,
                                         lsTbl, uLocalShadowAtlas, thick_m)
                : 1.0f;
            T1LightSample ls;
            ls.L               = ae.L;
            ls.L_spec          = ae.L_spec;
            ls.radiance        = lg.color_intensity.rgb * (lg.color_intensity.w * ae.att);
            ls.shadow_vis      = lvis;
            ls.thickness_m     = thick_m;
            ls.source_radius_m = ae.source_radius;
            ls.dist_m          = ae.dist_m;
            ls.is_directional  = 0u;
            hdr += max(eval_custom_bsdf(vin, s, ls, V, ubo, params), float3(0.0f));
        }
    }

#ifdef T1_HAS_CUSTOM_AMBIENT
    hdr += max(eval_custom_ambient(vin, s, V, ubo, params), float3(0.0f));
#else
    float hemi = sn.y * 0.5f + 0.5f;
    float3 amb = mix(ubo.ambient_ground.rgb, ubo.ambient_sky.rgb, hemi) * ubo.sun_color.w * ao;
    hdr += s.albedo * amb * (1.0f - metal);
#endif
    hdr += max(s.emissive, float3(0.0f));
#else
    float3 Lsun = normalize(ubo.sun_dir.xyz);
    bool has_sun = (ubo.sun_dir.w > 1e-6f);
    float sun_thick = 0.0f;
    float csm_vis = (has_sun && recv_sh && dot(sn, Lsun) > 0.0f)
        ? eval_csm_pcss(in.world_pos, sn, Lsun, view_dist, pcss_rot, ubo, uCsmDepth, sun_thick, is_terrain)
        : ((has_sun && recv_sh) ? 0.0f : 1.0f);
    hdr = has_sun ? (t1_shade_brdf(sn, V, Lsun, max(s.albedo, float3(0.0f)), rough, metal, cc) * ubo.sun_color.rgb * ubo.sun_dir.w * csm_vis) : float3(0.0f);
    float hemi = sn.y * 0.5f + 0.5f;
    float3 amb = mix(ubo.ambient_ground.rgb, ubo.ambient_sky.rgb, hemi) * ubo.sun_color.w * ao;
    hdr += max(s.albedo, float3(0.0f)) * amb * (1.0f - metal);
    if (cgrid->cluster_dims.w != 0u && ubo.dims_counts.z > 0u) {
        float view_z = -(ubo.view * float4(in.world_pos, 1.0f)).z;
        uint cx = min(uint(uv.x * float(T1_CLUSTER_X)), T1_CLUSTER_X - 1u);
        uint cy = min(uint(uv.y * float(T1_CLUSTER_Y)), T1_CLUSTER_Y - 1u);
        float zn = max(cgrid->cluster_z_params.x, 0.05f);
        int cz = clamp(int(floor(log(max(view_z, zn)) * cgrid->cluster_z_params.z + cgrid->cluster_z_params.w)), 0, int(T1_CLUSTER_Z) - 1);
        uint cid = (uint(cz) * T1_CLUSTER_Y + cy) * T1_CLUSTER_X + cx;
        uint lcnt = min(cgrid->cluster_counts[cid] & 0x7FFFFFFFu, T1_CLUSTER_MAX_LIGHTS);
        uint base = cid * T1_CLUSTER_MAX_LIGHTS;
        for (uint k = 0u; k < lcnt; ++k) {
            uint li = cgrid->cluster_indices[base + k];
            T1LightGpu lg = lights[li];
            if (lg.light_type == 0u) {
                float dl = length(lg.dir_range.xyz);
                float3 Ldir = (dl > 1e-5f) ? (-lg.dir_range.xyz / dl) : float3(0.0f, 1.0f, 0.0f);
                hdr += t1_shade_brdf(sn, V, Ldir, max(s.albedo, float3(0.0f)), rough, metal, cc) *
                       lg.color_intensity.rgb * lg.color_intensity.w;
                continue;
            }
            T1AreaEval ae = t1_eval_area_light(lg, in.world_pos, sn, V, rough);
            if (ae.att <= 1e-6f) continue;
            if (ae.ndotl_diff <= 1e-5f && max(dot(sn, ae.L_spec), 0.0f) <= 1e-5f) continue;
            float thick_m = 0.0f;
            float lvis = recv_sh
                ? eval_local_shadow_pcss(li, in.world_pos, sn, ae.L, ae.dist_m,
                                         lg.pos_radius.xyz, ae.source_radius, pcss_rot,
                                         lsTbl, uLocalShadowAtlas, thick_m)
                : 1.0f;
            if (lvis <= 1e-4f) continue;
            hdr += t1_shade_area_brdf(sn, V, ae, max(s.albedo, float3(0.0f)), rough, metal, cc) *
                   lg.color_intensity.rgb * (lg.color_intensity.w * ae.att * lvis);
        }
    }
    hdr += max(s.emissive, float3(0.0f));
#endif
    return max(hdr, float3(0.0f));
}

fragment T1C11GbufOut t1_custom_mat_frag(
    T1C11RasterOut                      in                [[stage_in]],
    bool                                front_facing      [[front_facing]],
    constant T1FrameUbo&                ubo               [[buffer(0)]],
    device const T1LightGpu*            lights            [[buffer(1)]],
    device const T1PbrMaterial*         materials         [[buffer(2)]],
    constant T1CustomUserParams*        customParams      [[buffer(3)]],
    device const T1BindlessTexSlot*     uBindlessTex      [[buffer(4)]],
    device const ClusterGridGpu*        cgrid             [[buffer(5)]],
    device const T1LocalShadowTableGpu* lsTbl             [[buffer(6)]],
    texture2d_array<float>              uCsmDepth         [[texture(0)]],
    depth2d<float>                      uLocalShadowAtlas [[texture(1)]]
) {
    T1PbrMaterial mat = materials[in.mat_idx];
    if (mat.custom_shader_slot != kCustomSlotId) {
        discard_fragment();
    }
    const bool is_double_sided = kCustomDoubleSided || ((mat.flags & T1_MAT_FLAG_DOUBLE_SIDED) != 0u);
    if (!front_facing && !is_double_sided) {
        discard_fragment();
    }
    constexpr sampler custom_samp(mag_filter::linear, min_filter::linear, address::repeat);
    float3 N = normalize(in.world_nrm);
    if (!front_facing && is_double_sided) N = -N;

    T1CustomVertexIn vin;
    vin.world_pos     = in.world_pos;
    vin.world_normal  = N;
    vin.world_tangent = in.world_tan;
    vin.tangent_ws    = normalize(in.world_tan.xyz);
    vin.uv            = in.uv;
    vin.color         = mat.base_color_factor * in.inst_tint;
    vin.instance_id   = in.object_id;
    vin.material_id   = in.mat_idx;
    vin.front_facing  = front_facing;

    uint tex_idx = (mat.custom_tex_index != T1_INVALID_INDEX && mat.custom_tex_index < T1_MAX_TEXTURES)
                   ? mat.custom_tex_index : T1_MAX_TEXTURES;
    T1CustomSurface s = eval_custom_surface(vin, ubo, customParams[in.mat_idx], uBindlessTex[tex_idx].tex, custom_samp);

    if (kCustomAlphaMask && s.alpha < mat.emissive_alpha.a) {
        discard_fragment();
    }
    float3 sn = (length(s.normal) > 1e-5f) ? normalize(s.normal) : N;
    const bool cast_sh    = ((in.inst_flags & T1_INST_FLAG_CAST_SHADOW) != 0u);
    const bool recv_sh    = t1_inst_receives_shadow(in.inst_flags);
    const bool is_terrain = ((in.inst_flags & T1_INST_FLAG_IS_TERRAIN) != 0u);
    float2 motion_uv = float2(0.0f);
    if (in.curr_unjit_clip.w > 1e-5f && in.prev_unjit_clip.w > 1e-5f) {
        float2 cndc = in.curr_unjit_clip.xy / in.curr_unjit_clip.w;
        float2 pndc = in.prev_unjit_clip.xy / in.prev_unjit_clip.w;
        float2 cuv  = float2(cndc.x * 0.5f + 0.5f, 0.5f - cndc.y * 0.5f);
        float2 puv  = float2(pndc.x * 0.5f + 0.5f, 0.5f - pndc.y * 0.5f);
        motion_uv   = puv - cuv;
    }

    uint fl8 = (cast_sh ? 1u : 0u) | (recv_sh ? 2u : 0u) | (is_terrain ? 4u : 0u);
    T1C11GbufOut out;
#if T1_CUSTOM_MODE_BSDF
    float3 bsdf_hdr = t1_custom_eval_shaded_hdr(in, vin, s, sn, mat.clearcoat, ubo, lights, customParams[in.mat_idx],
                                                cgrid, lsTbl, uCsmDepth, uLocalShadowAtlas);
    out.albedo_metal = float4(0.0f, 0.0f, 0.0f, 0.0f);
    out.normal_rough = float4(sn, clamp(s.roughness, 0.04f, 0.98f));
    out.emissive_ao  = float4(bsdf_hdr, t1_pack_emissive_ao_aux_ex(clamp(s.ao, 0.05f, 1.0f), 0.0f, 0.0f, 0.0f, cast_sh, recv_sh, is_terrain, true));
    out.object_id    = in.object_id;
    fl8 |= 8u;
#else
    if (kCustomUnlit) {
        out.albedo_metal = float4(0.0f, 0.0f, 0.0f, 0.0f);
        out.normal_rough = float4(sn, 0.5f);
        out.emissive_ao  = float4(max(s.albedo + s.emissive, float3(0.0f)), t1_pack_emissive_ao_aux_ex(1.0f, 0.0f, 0.0f, 0.0f, cast_sh, recv_sh, is_terrain, true));
        out.object_id    = in.object_id;
        fl8 |= 8u;
    } else {
        out.albedo_metal = float4(max(s.albedo, float3(0.0f)), clamp(s.metallic, 0.0f, 1.0f));
        out.normal_rough = float4(sn, clamp(s.roughness, 0.04f, 0.98f));
        out.emissive_ao  = float4(max(s.emissive, float3(0.0f)), t1_pack_emissive_ao_aux_ex(clamp(s.ao, 0.05f, 1.0f), clamp(mat.clearcoat, 0.0f, 1.0f), 0.0f, 0.0f, cast_sh, recv_sh, is_terrain, false));
        out.object_id    = in.object_id;
    }
#endif
    out.depth_copy = in.position.z;
    out.octn_flags = t1_pack_octn_flags(sn, fl8);
    out.motion_uv  = motion_uv;
    return out;
}

fragment float4 t1_custom_mat_trans_alpha_frag(
    T1C11RasterOut                      in                [[stage_in]],
    bool                                front_facing      [[front_facing]],
    constant T1FrameUbo&                ubo               [[buffer(0)]],
    device const T1LightGpu*            lights            [[buffer(1)]],
    device const T1PbrMaterial*         materials         [[buffer(2)]],
    constant T1CustomUserParams*        customParams      [[buffer(3)]],
    device const T1BindlessTexSlot*     uBindlessTex      [[buffer(4)]],
    device const ClusterGridGpu*        cgrid             [[buffer(5)]],
    device const T1LocalShadowTableGpu* lsTbl             [[buffer(6)]],
    texture2d_array<float>              uCsmDepth         [[texture(0)]],
    depth2d<float>                      uLocalShadowAtlas [[texture(1)]]
) {
    T1PbrMaterial mat = materials[in.mat_idx];
    const bool is_double_sided = kCustomDoubleSided || ((mat.flags & T1_MAT_FLAG_DOUBLE_SIDED) != 0u);
    if (!front_facing && !is_double_sided) discard_fragment();
    constexpr sampler custom_samp(mag_filter::linear, min_filter::linear, address::repeat);
    float3 N = normalize(in.world_nrm);
    if (!front_facing && is_double_sided) N = -N;

    T1CustomVertexIn vin;
    vin.world_pos     = in.world_pos;
    vin.world_normal  = N;
    vin.world_tangent = in.world_tan;
    vin.tangent_ws    = normalize(in.world_tan.xyz);
    vin.uv            = in.uv;
    vin.color         = mat.base_color_factor * in.inst_tint;
    vin.instance_id   = in.object_id;
    vin.material_id   = in.mat_idx;
    vin.front_facing  = front_facing;

    uint tex_idx = (mat.custom_tex_index != T1_INVALID_INDEX && mat.custom_tex_index < T1_MAX_TEXTURES)
                   ? mat.custom_tex_index : T1_MAX_TEXTURES;
    T1CustomSurface s = eval_custom_surface(vin, ubo, customParams[in.mat_idx], uBindlessTex[tex_idx].tex, custom_samp);
    float alpha = clamp(s.alpha, 0.0f, 1.0f);
    if (alpha <= 1e-4f) discard_fragment();

    float3 sn = (length(s.normal) > 1e-5f) ? normalize(s.normal) : N;
    float3 hdr = t1_custom_eval_shaded_hdr(in, vin, s, sn, mat.clearcoat, ubo, lights, customParams[in.mat_idx],
                                           cgrid, lsTbl, uCsmDepth, uLocalShadowAtlas);
    float view_dist = length(ubo.cam_pos.xyz - in.world_pos);
    float fog = 1.0f - exp(-view_dist * max(ubo.fog_color_density.a, 0.0f));
    hdr = mix(hdr, ubo.fog_color_density.rgb, clamp(fog, 0.0f, 1.0f));
    return float4(max(hdr, float3(0.0f)), alpha);
}

fragment T1WboitOut t1_custom_mat_trans_wboit_frag(
    T1C11RasterOut                      in                [[stage_in]],
    bool                                front_facing      [[front_facing]],
    constant T1FrameUbo&                ubo               [[buffer(0)]],
    device const T1LightGpu*            lights            [[buffer(1)]],
    device const T1PbrMaterial*         materials         [[buffer(2)]],
    constant T1CustomUserParams*        customParams      [[buffer(3)]],
    device const T1BindlessTexSlot*     uBindlessTex      [[buffer(4)]],
    device const ClusterGridGpu*        cgrid             [[buffer(5)]],
    device const T1LocalShadowTableGpu* lsTbl             [[buffer(6)]],
    texture2d_array<float>              uCsmDepth         [[texture(0)]],
    depth2d<float>                      uLocalShadowAtlas [[texture(1)]]
) {
    T1PbrMaterial mat = materials[in.mat_idx];
    const bool is_double_sided = kCustomDoubleSided || ((mat.flags & T1_MAT_FLAG_DOUBLE_SIDED) != 0u);
    if (!front_facing && !is_double_sided) discard_fragment();
    constexpr sampler custom_samp(mag_filter::linear, min_filter::linear, address::repeat);
    float3 N = normalize(in.world_nrm);
    if (!front_facing && is_double_sided) N = -N;

    T1CustomVertexIn vin;
    vin.world_pos     = in.world_pos;
    vin.world_normal  = N;
    vin.world_tangent = in.world_tan;
    vin.tangent_ws    = normalize(in.world_tan.xyz);
    vin.uv            = in.uv;
    vin.color         = mat.base_color_factor * in.inst_tint;
    vin.instance_id   = in.object_id;
    vin.material_id   = in.mat_idx;
    vin.front_facing  = front_facing;

    uint tex_idx = (mat.custom_tex_index != T1_INVALID_INDEX && mat.custom_tex_index < T1_MAX_TEXTURES)
                   ? mat.custom_tex_index : T1_MAX_TEXTURES;
    T1CustomSurface s = eval_custom_surface(vin, ubo, customParams[in.mat_idx], uBindlessTex[tex_idx].tex, custom_samp);
    float alpha = clamp(s.alpha, 0.0f, 1.0f);
    if (alpha <= 1e-4f) discard_fragment();

    float3 sn = (length(s.normal) > 1e-5f) ? normalize(s.normal) : N;
    float3 hdr = t1_custom_eval_shaded_hdr(in, vin, s, sn, mat.clearcoat, ubo, lights, customParams[in.mat_idx],
                                           cgrid, lsTbl, uCsmDepth, uLocalShadowAtlas);
    float view_dist = length(ubo.cam_pos.xyz - in.world_pos);
    float fog = 1.0f - exp(-view_dist * max(ubo.fog_color_density.a, 0.0f));
    hdr = mix(hdr, ubo.fog_color_density.rgb, clamp(fog, 0.0f, 1.0f));

    float view_z = max(-(ubo.view * float4(in.world_pos, 1.0f)).z, 0.05f);
    float w = t1_wboit_weight_cm(alpha, view_z);
    T1WboitOut out;
    out.accum  = float4(max(hdr, float3(0.0f)) * alpha * w, alpha * w);
    out.reveal = float4(alpha, 0.0f, 0.0f, 0.0f);
    return out;
}
)MSL";

        const std::string src_str = oss.str();
        NSError* err = nil;
        NSString* ns_src = [NSString stringWithUTF8String:src_str.c_str()];
        id<MTLLibrary> new_lib = [impl_->device newLibraryWithSource:ns_src options:impl_->make_compile_options() error:&err];
        if (!new_lib) {
            if (out_error) {
                *out_error = std::string("Custom material shader MSL compilation failed: ") +
                             (err ? [[err localizedDescription] UTF8String] : "unknown error");
            }
            return false;
        }
        id<MTLFunction> vfn        = [new_lib newFunctionWithName:@"t1_custom_mat_vert"];
        id<MTLFunction> tvfn       = [new_lib newFunctionWithName:@"t1_custom_mat_trans_vert"];
        id<MTLFunction> ffn        = [new_lib newFunctionWithName:@"t1_custom_mat_frag"];
        id<MTLFunction> t_alpha_fn = [new_lib newFunctionWithName:@"t1_custom_mat_trans_alpha_frag"];
        id<MTLFunction> t_wboit_fn = [new_lib newFunctionWithName:@"t1_custom_mat_trans_wboit_frag"];
        if (!vfn || !tvfn || !ffn || !t_alpha_fn || !t_wboit_fn) {
            if (out_error) *out_error = "Custom material shader missing entry functions";
            return false;
        }

        NSString* ns_lbl = [NSString stringWithUTF8String:(desc.label.empty() ? "t1_custom_mat" : desc.label.c_str())];
        auto build_pso = [&](bool hdr_c5) -> id<MTLRenderPipelineState> {
            MTLRenderPipelineDescriptor* rpd = [[MTLRenderPipelineDescriptor alloc] init];
            rpd.label = ns_lbl;
            rpd.vertexFunction   = vfn;
            rpd.fragmentFunction = ffn;
            rpd.colorAttachments[0].pixelFormat = MTLPixelFormatRGBA16Float;
            rpd.colorAttachments[1].pixelFormat = MTLPixelFormatRGBA16Float;
            rpd.colorAttachments[2].pixelFormat = MTLPixelFormatRGBA16Float;
            rpd.colorAttachments[3].pixelFormat = MTLPixelFormatR32Uint;
            rpd.colorAttachments[4].pixelFormat = MTLPixelFormatR32Float;
            rpd.colorAttachments[5].pixelFormat = hdr_c5 ? MTLPixelFormatRGBA16Float : MTLPixelFormatRGBA8Unorm;
            rpd.colorAttachments[5].writeMask   = MTLColorWriteMaskNone;
            rpd.colorAttachments[6].pixelFormat = MTLPixelFormatR32Uint;
            rpd.colorAttachments[7].pixelFormat = MTLPixelFormatRG16Float;
            rpd.depthAttachmentPixelFormat      = MTLPixelFormatDepth32Float;
            NSError* perr = nil;
            id<MTLRenderPipelineState> pso = [impl_->device newRenderPipelineStateWithDescriptor:rpd error:&perr];
            if (!pso && out_error) {
                *out_error = std::string("Custom material PSO creation failed: ") +
                             (perr ? [[perr localizedDescription] UTF8String] : "unknown error");
            }
            return pso;
        };

        id<MTLRenderPipelineState> new_pso_ldr = build_pso(false);
        if (!new_pso_ldr) return false;
        id<MTLRenderPipelineState> new_pso_hdr = build_pso(true);
        if (!new_pso_hdr) return false;

        id<MTLRenderPipelineState> new_pso_trans_alpha = nil;
        {
            MTLRenderPipelineDescriptor* rpd = [[MTLRenderPipelineDescriptor alloc] init];
            rpd.label                      = ns_lbl;
            rpd.vertexFunction             = tvfn;
            rpd.fragmentFunction           = t_alpha_fn;
            rpd.depthAttachmentPixelFormat = MTLPixelFormatDepth32Float;
            rpd.colorAttachments[0].pixelFormat                 = MTLPixelFormatRGBA16Float;
            rpd.colorAttachments[0].blendingEnabled             = YES;
            rpd.colorAttachments[0].sourceRGBBlendFactor        = MTLBlendFactorSourceAlpha;
            rpd.colorAttachments[0].destinationRGBBlendFactor   = MTLBlendFactorOneMinusSourceAlpha;
            rpd.colorAttachments[0].sourceAlphaBlendFactor      = MTLBlendFactorOne;
            rpd.colorAttachments[0].destinationAlphaBlendFactor = MTLBlendFactorOneMinusSourceAlpha;
            NSError* perr = nil;
            new_pso_trans_alpha = [impl_->device newRenderPipelineStateWithDescriptor:rpd error:&perr];
            if (!new_pso_trans_alpha) {
                if (out_error) *out_error = std::string("Custom material AlphaBlend PSO failed: ") +
                                            (perr ? [[perr localizedDescription] UTF8String] : "unknown");
                return false;
            }
        }
        id<MTLRenderPipelineState> new_pso_trans_wboit = nil;
        {
            MTLRenderPipelineDescriptor* rpd = [[MTLRenderPipelineDescriptor alloc] init];
            rpd.label                      = ns_lbl;
            rpd.vertexFunction             = tvfn;
            rpd.fragmentFunction           = t_wboit_fn;
            rpd.depthAttachmentPixelFormat = MTLPixelFormatDepth32Float;
            rpd.colorAttachments[0].pixelFormat                 = MTLPixelFormatRGBA16Float;
            rpd.colorAttachments[0].blendingEnabled             = YES;
            rpd.colorAttachments[0].sourceRGBBlendFactor        = MTLBlendFactorOne;
            rpd.colorAttachments[0].destinationRGBBlendFactor   = MTLBlendFactorOne;
            rpd.colorAttachments[0].sourceAlphaBlendFactor      = MTLBlendFactorOne;
            rpd.colorAttachments[0].destinationAlphaBlendFactor = MTLBlendFactorOne;
            rpd.colorAttachments[1].pixelFormat                 = MTLPixelFormatR16Float;
            rpd.colorAttachments[1].blendingEnabled             = YES;
            rpd.colorAttachments[1].sourceRGBBlendFactor        = MTLBlendFactorZero;
            rpd.colorAttachments[1].destinationRGBBlendFactor   = MTLBlendFactorOneMinusSourceColor;
            rpd.colorAttachments[1].sourceAlphaBlendFactor      = MTLBlendFactorZero;
            rpd.colorAttachments[1].destinationAlphaBlendFactor = MTLBlendFactorOneMinusSourceAlpha;
            NSError* perr = nil;
            new_pso_trans_wboit = [impl_->device newRenderPipelineStateWithDescriptor:rpd error:&perr];
            if (!new_pso_trans_wboit) {
                if (out_error) *out_error = std::string("Custom material WBOIT PSO failed: ") +
                                            (perr ? [[perr localizedDescription] UTF8String] : "unknown");
                return false;
            }
        }

        wait_idle();
        auto& slot = impl_->custom_mat_slots[slot_id];
        slot.lib             = new_lib;
        slot.pso_ldr         = new_pso_ldr;
        slot.pso_hdr         = new_pso_hdr;
        slot.pso_trans_alpha = new_pso_trans_alpha;
        slot.pso_trans_wboit = new_pso_trans_wboit;
        slot.mode            = desc.mode;
        slot.blend_mode      = desc.blend_mode;
        slot.alpha_mask      = desc.alpha_mask;
        slot.double_sided    = desc.double_sided;
        if (desc.blend_mode == T1BlendMode::AlphaBlend || desc.blend_mode == T1BlendMode::WeightedOit) {
            impl_->has_translucent_mat = true;
        }
        impl_->active_custom_mat_slot_mask |= (1u << slot_id);
        return true;
    }
}

void T1MetalRenderer::clear_custom_material_shader(uint32_t slot_id) {
    if (!impl_->initialized || slot_id == 0u || slot_id > T1_MAX_CUSTOM_MATERIAL_SLOTS) return;
    wait_idle();
    auto& slot = impl_->custom_mat_slots[slot_id];
    slot.lib = nil; slot.pso_ldr = nil; slot.pso_hdr = nil;
    slot.pso_trans_alpha = nil; slot.pso_trans_wboit = nil;
    slot.blend_mode = T1BlendMode::Opaque;
    impl_->active_custom_mat_slot_mask &= ~(1u << slot_id);
}

bool T1MetalRenderer::has_custom_material_shader(uint32_t slot_id) const noexcept {
    if (!impl_ || !impl_->initialized || slot_id == 0u || slot_id > T1_MAX_CUSTOM_MATERIAL_SLOTS) return false;
    return (impl_->active_custom_mat_slot_mask & (1u << slot_id)) != 0u;
}

bool T1MetalRenderer::set_custom_fullscreen_pass(const T1CustomFullscreenPassDesc& desc,
                                                 std::string* out_error) {
    @autoreleasepool {
        if (!impl_->initialized) {
            if (out_error) *out_error = "set_custom_fullscreen_pass: renderer not initialized";
            return false;
        }
        if (desc.msl_source.empty()) {
            if (out_error) *out_error = "set_custom_fullscreen_pass: empty MSL source";
            return false;
        }

        std::ostringstream oss;
        oss << "#include <metal_stdlib>\nusing namespace metal;\n\n";
        oss << "constant uint T1_MAX_LIGHTS              = " << T1_MAX_LIGHTS << "u;\n";
        oss << "constant uint T1_LOCAL_SHADOW_MAX_VIEWS  = " << T1_LOCAL_SHADOW_MAX_VIEWS << "u;\n";
        oss << "constant uint T1_LOCAL_SHADOW_MAX_LIGHTS = " << T1_LOCAL_SHADOW_MAX_LIGHTS << "u;\n";
        oss << R"MSL(

struct T1FrameUbo {
    float4x4 view;
    float4x4 proj;
    float4x4 view_proj;
    float4x4 inv_view_proj;
    float4x4 csm_vp[3];
    float4   csm_splits;
    float4   cam_pos;
    float4   sun_dir;
    float4   sun_color;
    float4   sky_horizon;
    float4   sky_zenith;
    float4   fog_color_density;
    float4   ambient_ground;
    float4   ambient_sky;
    float4   post_params;
    uint4    dims_counts;
    uint4    flags_pad;
};

struct T1GpuLight {
    float4 pos_radius;
    float4 dir_range;
    float4 color_intensity;
    uint   light_type;
    float  cos_inner;
    float  cos_outer;
    uint   flags;
    float4 area_tangent;
    float4 area_dims;
};
using T1LightGpu = T1GpuLight;

struct T1LocalShadowViewGpu {
    float4x4 view_proj;
    float4   frustum[6];
    float4   atlas_uv_rect;
    float4   ndc_scale_bias;
    float4   depth_params;
};

struct T1LocalShadowLightGpu {
    float4 pos_range;
    uint   first_view;
    uint   view_count;
    uint   light_index;
    uint   pad0;
};

struct T1LocalShadowTableGpu {
    uint4                 header;
    uint                  light_shadow_map[T1_MAX_LIGHTS];
    T1LocalShadowLightGpu lights[T1_LOCAL_SHADOW_MAX_LIGHTS];
    T1LocalShadowViewGpu  views[T1_LOCAL_SHADOW_MAX_VIEWS];
};
)MSL";
        oss << "static_assert(sizeof(T1LocalShadowTableGpu) == " << sizeof(T1LocalShadowTableGpu)
            << "u, \"T1LocalShadowTableGpu size mismatch with host struct\");\n";
        oss << R"MSL(

struct T1CustomUserParams {
    float4 user_params[16];
};

struct T1FullscreenContext {
    float2                              uv;
    texture2d<float, access::sample>    source_color;
    texture2d<float, access::sample>    depth_tex;
    depth2d<float>                      local_shadow_atlas;
    texture2d_array<float>              sun_shadow_tex;
    device const T1LocalShadowViewGpu*  local_shadow_views;
    uint                                local_shadow_view_count;
    device const T1LocalShadowTableGpu* local_shadow_table;
    device const T1GpuLight*            lights;
    uint                                light_count;
    sampler                             linear_samp;
    sampler                             nearest_samp;
};

static inline float3 t1_linear_to_srgb(float3 c) {
    float3 lo = c * 12.92f;
    float3 hi = 1.055f * pow(max(c, float3(0.0f)), float3(1.0f / 2.4f)) - 0.055f;
    return mix(lo, hi, step(float3(0.0031308f), c));
}

static inline float3 t1_aces_tonemap(float3 x) {
    const float a = 2.51f, b = 0.03f, c = 2.43f, d = 0.59f, e = 0.14f;
    return clamp((x * (a * x + b)) / (x * (c * x + d) + e), 0.0f, 1.0f);
}

struct T1CustomFsOut {
    float4 position [[position]];
};

vertex T1CustomFsOut t1_custom_fs_vert(uint vid [[vertex_id]]) {
    float2 pos = float2((vid == 1u) ? 3.0f : -1.0f, (vid == 2u) ? 3.0f : -1.0f);
    T1CustomFsOut out;
    out.position = float4(pos, 0.0f, 1.0f);
    return out;
}

// --- User custom full-screen pass source ---
)MSL";
        oss << desc.msl_source << "\n\n";
        oss << "constant bool kCustomFsPreTonemapHdr = "
            << (desc.stage == T1CustomFullscreenStage::PreTonemapHdr ? "true" : "false") << ";\n";
        if (desc.use_extended_context) {
            oss << R"MSL(
fragment float4 t1_custom_fs_frag(
    T1CustomFsOut                       in                 [[stage_in]],
    constant T1FrameUbo&                ubo                [[buffer(0)]],
    constant T1CustomUserParams&        params             [[buffer(1)]],
    device const T1LocalShadowTableGpu* lsTbl              [[buffer(2)]],
    device const T1GpuLight*            lights             [[buffer(3)]],
    texture2d<float, access::sample>    source_color       [[texture(0)]],
    texture2d<float, access::sample>    depth_tex          [[texture(1)]],
    depth2d<float>                      local_shadow_atlas [[texture(2)]],
    texture2d_array<float>              sun_shadow_tex     [[texture(3)]]
) {
    constexpr sampler linear_samp(coord::normalized, address::clamp_to_edge, filter::linear);
    constexpr sampler nearest_samp(coord::normalized, address::clamp_to_edge, filter::nearest);
    float2 dims = float2(max(ubo.dims_counts.xy, uint2(1u)));
    float2 uv = in.position.xy / dims;
    T1FullscreenContext ctx {
        uv,
        source_color,
        depth_tex,
        local_shadow_atlas,
        sun_shadow_tex,
        lsTbl->views,
        lsTbl->header.x,
        lsTbl,
        lights,
        ubo.dims_counts.z,
        linear_samp,
        nearest_samp
    };
    float4 res = eval_custom_fullscreen_ex(ctx, ubo, params);
    if (kCustomFsPreTonemapHdr) {
        float exposure = max(ubo.post_params.x, 0.01f);
        return float4(t1_linear_to_srgb(t1_aces_tonemap(max(res.rgb, float3(0.0f)) * exposure)), 1.0f);
    }
    return float4(clamp(res.rgb, float3(0.0f), float3(1.0f)), 1.0f);
}
)MSL";
        } else {
            oss << R"MSL(
fragment float4 t1_custom_fs_frag(
    T1CustomFsOut                    in           [[stage_in]],
    constant T1FrameUbo&             ubo          [[buffer(0)]],
    constant T1CustomUserParams&     params       [[buffer(1)]],
    texture2d<float, access::sample> source_color [[texture(0)]],
    texture2d<float, access::sample> depth_tex    [[texture(1)]]
) {
    constexpr sampler linear_samp(coord::normalized, address::clamp_to_edge, filter::linear);
    float2 dims = float2(max(ubo.dims_counts.xy, uint2(1u)));
    float2 uv = in.position.xy / dims;
    float4 res = eval_custom_fullscreen(uv, source_color, depth_tex, linear_samp, ubo, params);
    if (kCustomFsPreTonemapHdr) {
        float exposure = max(ubo.post_params.x, 0.01f);
        return float4(t1_linear_to_srgb(t1_aces_tonemap(max(res.rgb, float3(0.0f)) * exposure)), 1.0f);
    }
    return float4(clamp(res.rgb, float3(0.0f), float3(1.0f)), 1.0f);
}
)MSL";
        }

        const std::string src_str = oss.str();
        NSError* err = nil;
        NSString* ns_src = [NSString stringWithUTF8String:src_str.c_str()];
        id<MTLLibrary> new_lib = [impl_->device newLibraryWithSource:ns_src options:impl_->make_compile_options() error:&err];
        if (!new_lib) {
            if (out_error) {
                *out_error = std::string("Custom fullscreen pass MSL compilation failed: ") +
                             (err ? [[err localizedDescription] UTF8String] : "unknown error");
            }
            return false;
        }
        id<MTLFunction> vfn = [new_lib newFunctionWithName:@"t1_custom_fs_vert"];
        id<MTLFunction> ffn = [new_lib newFunctionWithName:@"t1_custom_fs_frag"];
        if (!vfn || !ffn) {
            if (out_error) *out_error = "Custom fullscreen pass missing entry functions";
            return false;
        }
        MTLRenderPipelineDescriptor* rpd = [[MTLRenderPipelineDescriptor alloc] init];
        rpd.label = [NSString stringWithUTF8String:(desc.label.empty() ? "t1_custom_fs_pass" : desc.label.c_str())];
        rpd.vertexFunction   = vfn;
        rpd.fragmentFunction = ffn;
        rpd.colorAttachments[0].pixelFormat = MTLPixelFormatRGBA8Unorm;
        NSError* perr = nil;
        id<MTLRenderPipelineState> new_pso = [impl_->device newRenderPipelineStateWithDescriptor:rpd error:&perr];
        if (!new_pso) {
            if (out_error) {
                *out_error = std::string("Custom fullscreen PSO creation failed: ") +
                             (perr ? [[perr localizedDescription] UTF8String] : "unknown error");
            }
            return false;
        }

        wait_idle();
        impl_->ensure_custom_fullscreen_targets(desc.stage);
        impl_->custom_fs_lib          = new_lib;
        impl_->custom_fs_pso          = new_pso;
        impl_->custom_fs_stage        = desc.stage;
        impl_->custom_fs_use_extended = desc.use_extended_context;
        return true;
    }
}

void T1MetalRenderer::clear_custom_fullscreen_pass() {
    if (!impl_->initialized) return;
    wait_idle();
    impl_->custom_fs_lib          = nil;
    impl_->custom_fs_pso          = nil;
    impl_->custom_fs_use_extended = false;
}

bool T1MetalRenderer::has_custom_fullscreen_pass() const noexcept {
    return impl_ && impl_->initialized && impl_->custom_fs_pso != nil;
}

void T1MetalRenderer::set_custom_fullscreen_params(const void* data, size_t bytes) {
    if (!impl_->initialized || !data || bytes == 0u) return;
    const size_t n = std::min<size_t>(bytes, sizeof(T1CustomUserParamsGpu));
    std::memset([impl_->custom_fs_params_buf contents], 0, sizeof(T1CustomUserParamsGpu));
    std::memcpy([impl_->custom_fs_params_buf contents], data, n);
}

bool T1MetalRenderer::unload_material_texture(uint32_t tex_slot, std::string* out_error) {
    @autoreleasepool {
        if (!impl_->initialized) {
            impl_->record_resource_error("unload_material_texture: renderer not initialized", out_error);
            return false;
        }
        if (tex_slot >= impl_->mat_textures.size() || tex_slot >= impl_->mat_texture_alive.size() ||
            !impl_->mat_texture_alive[tex_slot] || impl_->mat_textures[tex_slot] == nil) {
            ++impl_->stale_handle_rejections;
            impl_->record_resource_error("STALE_ASSET_HANDLE: unload_material_texture rejected invalid or already unloaded slot", out_error);
            return false;
        }
        id<MTLTexture> old_tex = impl_->mat_textures[tex_slot];
        impl_->mat_textures[tex_slot]      = nil;
        impl_->mat_texture_alive[tex_slot] = 0u;
        impl_->mat_texture_gens[tex_slot]  = Impl::next_asset_gen(impl_->mat_texture_gens[tex_slot]);
        if (tex_slot < impl_->cpu_bindless_rids.size()) {
            impl_->cpu_bindless_rids[tex_slot] = impl_->default_white_tex.gpuResourceID;
        }
        impl_->rebuild_mat_tex_res_list();

        Impl::DeferredAssetReclaim d{};
        d.retire_frame   = impl_->frame_counter + impl_->deferred_frame_window();
        d.retire_gpu_seq = impl_->async->lifetime_frames_submitted.load(std::memory_order_acquire);
        d.mat_tex_slot   = tex_slot;
        d.retired_tex    = old_tex;
        impl_->deferred_reclaims.push_back(std::move(d));
        ++impl_->total_deferred_enqueued;
        return true;
    }
}

bool T1MetalRenderer::unload_texture(T1TextureHandle handle, std::string* out_error) {
    if (!is_valid_texture_handle(handle)) {
        if (impl_) {
            ++impl_->stale_handle_rejections;
            impl_->record_resource_error("STALE_ASSET_HANDLE: unload_texture rejected stale or invalid handle", out_error);
        }
        return false;
    }
    return unload_material_texture(handle.slot(), out_error);
}

uint32_t T1MetalRenderer::upload_material_texture_rgba8(const uint8_t* rgba8, uint32_t w, uint32_t h,
                                                        const char* name, std::string* out_error) {
    @autoreleasepool {
        if (!impl_->initialized) {
            impl_->record_resource_error("upload_material_texture_rgba8: renderer not initialized", out_error);
            return T1_INVALID_INDEX;
        }
        if (!rgba8 || w == 0u || h == 0u) {
            impl_->record_resource_error("upload_material_texture_rgba8: null pixel data or zero dimensions (" +
                                         std::to_string(w) + "x" + std::to_string(h) + ")", out_error);
            return T1_INVALID_INDEX;
        }
        if (w > 16384u || h > 16384u) {
            impl_->record_resource_error("upload_material_texture_rgba8: texture dimensions exceed Metal 16384 limit (" +
                                         std::to_string(w) + "x" + std::to_string(h) + ")", out_error);
            return T1_INVALID_INDEX;
        }
        const bool reuse_slot = !impl_->free_mat_texture_slots.empty();
        if (!reuse_slot && impl_->mat_textures.size() >= T1_METAL_MAX_BINDLESS_TEXTURES) {
            impl_->record_resource_error("upload_material_texture_rgba8: bindless material texture capacity exceeded (" +
                                         std::to_string(T1_METAL_MAX_BINDLESS_TEXTURES) + ")", out_error);
            return T1_INVALID_INDEX;
        }
        NSString* lbl = [NSString stringWithUTF8String:(name ? name : "mat_tex")];
        id<MTLTexture> tex = impl_->create_rgba8_texture(rgba8, w, h, lbl);
        if (!tex) {
            impl_->record_resource_error("upload_material_texture_rgba8: failed to allocate MTLTexture", out_error);
            return T1_INVALID_INDEX;
        }
        uint32_t idx = 0u;
        if (reuse_slot) {
            idx = impl_->free_mat_texture_slots.front();
            impl_->free_mat_texture_slots.erase(impl_->free_mat_texture_slots.begin());
            impl_->mat_textures[idx]      = tex;
            impl_->mat_texture_alive[idx] = 1u;
        } else {
            idx = static_cast<uint32_t>(impl_->mat_textures.size());
            impl_->mat_textures.push_back(tex);
            impl_->mat_texture_gens.push_back(1u);
            impl_->mat_texture_alive.push_back(1u);
        }
        if (idx < impl_->cpu_bindless_rids.size()) {
            impl_->cpu_bindless_rids[idx] = tex.gpuResourceID;
        }
        impl_->rebuild_mat_tex_res_list();
        return idx;
    }
}

uint32_t T1MetalRenderer::upload_material_texture_bc7(const uint8_t* bc7_bytes, uint64_t byte_len,
                                                      uint32_t w, uint32_t h,
                                                      const char* name, std::string* out_error) {
    @autoreleasepool {
        if (!impl_->initialized) {
            impl_->record_resource_error("upload_material_texture_bc7: renderer not initialized", out_error);
            return T1_INVALID_INDEX;
        }
        if (!bc7_bytes || w == 0u || h == 0u) {
            impl_->record_resource_error("upload_material_texture_bc7: null data or zero dimensions", out_error);
            return T1_INVALID_INDEX;
        }
        if (w > 16384u || h > 16384u) {
            impl_->record_resource_error("upload_material_texture_bc7: texture dimensions exceed Metal 16384 limit", out_error);
            return T1_INVALID_INDEX;
        }
        const bool reuse_slot = !impl_->free_mat_texture_slots.empty();
        if (!reuse_slot && impl_->mat_textures.size() >= T1_METAL_MAX_BINDLESS_TEXTURES) {
            impl_->record_resource_error("upload_material_texture_bc7: bindless material texture capacity exceeded", out_error);
            return T1_INVALID_INDEX;
        }
        NSString* lbl = [NSString stringWithUTF8String:(name ? name : "mat_tex_bc7")];
        id<MTLTexture> tex = impl_->create_bc7_texture(bc7_bytes, byte_len, w, h, lbl, out_error);
        if (!tex) return T1_INVALID_INDEX;
        uint32_t idx = 0u;
        if (reuse_slot) {
            idx = impl_->free_mat_texture_slots.front();
            impl_->free_mat_texture_slots.erase(impl_->free_mat_texture_slots.begin());
            impl_->mat_textures[idx]      = tex;
            impl_->mat_texture_alive[idx] = 1u;
        } else {
            idx = static_cast<uint32_t>(impl_->mat_textures.size());
            impl_->mat_textures.push_back(tex);
            impl_->mat_texture_gens.push_back(1u);
            impl_->mat_texture_alive.push_back(1u);
        }
        if (idx < impl_->cpu_bindless_rids.size()) {
            impl_->cpu_bindless_rids[idx] = tex.gpuResourceID;
        }
        impl_->rebuild_mat_tex_res_list();
        return idx;
    }
}

const std::string& T1MetalRenderer::last_error() const noexcept {
    static const std::string kEmpty;
    return impl_ ? impl_->last_error : kEmpty;
}

void T1MetalRenderer::clear_last_error() noexcept {
    if (impl_) impl_->last_error.clear();
}

uint32_t T1MetalRenderer::resource_error_count() const noexcept {
    return impl_ ? impl_->resource_error_count : 0u;
}

uint32_t T1MetalRenderer::max_bindless_textures() const noexcept {
    return T1_METAL_MAX_BINDLESS_TEXTURES;
}

uint32_t T1MetalRenderer::material_texture_count() const noexcept {
    return impl_ ? static_cast<uint32_t>(impl_->mat_textures.size()) : 0u;
}

void T1MetalRenderer::set_aa_mode(T1AaMode mode) {
    if (!impl_) return;
    if (impl_->aa_mode != mode) {
        impl_->aa_mode = mode;
        impl_->taa_history_valid = false;
    }
}

T1AaMode T1MetalRenderer::aa_mode() const noexcept {
    return impl_ ? impl_->aa_mode : T1AaMode::None;
}

void T1MetalRenderer::reset_taa_history() {
    if (impl_) {
        impl_->taa_history_valid = false;
        impl_->instance_prev_generation.clear();
    }
}

bool T1MetalRenderer::upload_ui_texture_rgba8(uint32_t slot, const uint8_t* rgba8, uint32_t w, uint32_t h, const char* name) {
    @autoreleasepool {
        if (!impl_->initialized || !rgba8 || w == 0u || h == 0u || slot >= T1_MAX_UI_TEXTURES) {
            if (impl_ && impl_->initialized) {
                impl_->record_resource_error("upload_ui_texture_rgba8: invalid slot, null data, or zero dimensions");
            }
            return false;
        }
        NSString* lbl = [NSString stringWithUTF8String:(name ? name : "ui_tex")];
        id<MTLTexture> tex = impl_->create_rgba8_texture(rgba8, w, h, lbl);
        if (!tex) {
            impl_->record_resource_error("upload_ui_texture_rgba8: failed to allocate UI texture");
            return false;
        }
        id<MTLTexture> old_tex = impl_->ui_textures[slot];
        impl_->ui_textures[slot] = tex;
        if (old_tex != nil && old_tex != impl_->default_white_tex) {
            Impl::DeferredAssetReclaim d{};
            d.retire_frame   = impl_->frame_counter + impl_->deferred_frame_window();
            d.retire_gpu_seq = impl_->async->lifetime_frames_submitted.load(std::memory_order_acquire);
            d.retired_tex    = old_tex;
            impl_->deferred_reclaims.push_back(std::move(d));
            ++impl_->total_deferred_enqueued;
        }
        return true;
    }
}

bool T1MetalRenderer::upload_ui_texture_bc7(uint32_t slot, const uint8_t* bc7_bytes, uint64_t byte_len,
                                            uint32_t w, uint32_t h, const char* name) {
    @autoreleasepool {
        if (!impl_->initialized || !bc7_bytes || w == 0u || h == 0u || slot >= T1_MAX_UI_TEXTURES) {
            if (impl_ && impl_->initialized) {
                impl_->record_resource_error("upload_ui_texture_bc7: invalid slot, null data, or zero dimensions");
            }
            return false;
        }
        NSString* lbl = [NSString stringWithUTF8String:(name ? name : "ui_tex_bc7")];
        id<MTLTexture> tex = impl_->create_bc7_texture(bc7_bytes, byte_len, w, h, lbl);
        if (!tex) return false;
        id<MTLTexture> old_tex = impl_->ui_textures[slot];
        impl_->ui_textures[slot] = tex;
        if (old_tex != nil && old_tex != impl_->default_white_tex) {
            Impl::DeferredAssetReclaim d{};
            d.retire_frame   = impl_->frame_counter + impl_->deferred_frame_window();
            d.retire_gpu_seq = impl_->async->lifetime_frames_submitted.load(std::memory_order_acquire);
            d.retired_tex    = old_tex;
            impl_->deferred_reclaims.push_back(std::move(d));
            ++impl_->total_deferred_enqueued;
        }
        return true;
    }
}

bool T1MetalRenderer::upload_ui_font_atlas_rgb8(uint32_t slot, const uint8_t* rgb8, uint32_t w, uint32_t h, const char* name) {
    if (!impl_->initialized || !rgb8 || w == 0u || h == 0u || slot >= T1_MAX_UI_TEXTURES) {
        if (impl_ && impl_->initialized) {
            impl_->record_resource_error("upload_ui_font_atlas_rgb8: invalid slot, null data, or zero dimensions");
        }
        return false;
    }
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

void T1MetalRenderer::set_compute_sha256_on_readback(bool enabled) {
    impl_->compute_sha256_on_readback = enabled;
}

void T1MetalRenderer::set_strict_submission(bool enabled) {
    impl_->cfg.strict_submission = enabled;
}

void T1MetalRenderer::set_inspect_enabled(bool enabled) {
    if (impl_) impl_->inspect_enabled_flag = enabled;
}

bool T1MetalRenderer::inspect_enabled() const noexcept {
    return impl_ ? impl_->inspect_enabled_flag : false;
}

bool T1MetalRenderer::inspect_ready() const noexcept {
    return impl_ && impl_->initialized && impl_->pipe_ui_overlay_inspect_c11 != nil;
}

uint32_t T1MetalRenderer::validation_error_count() const noexcept {
    if (!impl_) return 0u;
    return impl_->async->validation_errors.load(std::memory_order_relaxed);
}

bool T1MetalRenderer::validation_active() const noexcept {
    return impl_ ? impl_->validation_active_flag : false;
}

bool T1MetalRenderer::attach_metal_layer(void* ca_metal_layer, bool display_sync_enabled, std::string& out_error) {
    @autoreleasepool {
        if (!impl_->initialized || !ca_metal_layer) {
            out_error = "attach_metal_layer: renderer not initialized or null CAMetalLayer";
            return false;
        }
        CAMetalLayer* layer = (__bridge CAMetalLayer*)ca_metal_layer;
        layer.device               = impl_->device;
        layer.pixelFormat          = MTLPixelFormatBGRA8Unorm;
        layer.framebufferOnly      = YES;
        layer.maximumDrawableCount = std::min<NSUInteger>(std::max<NSUInteger>(impl_->cfg.frames_in_flight, 2u), 3u);
        layer.displaySyncEnabled   = display_sync_enabled ? YES : NO;
        layer.drawableSize         = CGSizeMake(impl_->cfg.width, impl_->cfg.height);
        impl_->metal_layer         = layer;
        return true;
    }
}

void T1MetalRenderer::detach_metal_layer() {
    wait_idle();
    impl_->metal_layer = nil;
}

bool T1MetalRenderer::resize(uint32_t new_width, uint32_t new_height, std::string& out_error) {
    @autoreleasepool {
        if (!impl_->initialized) {
            out_error = "resize: renderer not initialized";
            return false;
        }
        if (new_width == 0u || new_height == 0u) {
            out_error = "resize: invalid dimensions";
            return false;
        }
        if (new_width == impl_->cfg.width && new_height == impl_->cfg.height) {
            if (impl_->metal_layer != nil) {
                impl_->metal_layer.drawableSize = CGSizeMake(new_width, new_height);
            }
            return true;
        }
        wait_idle();
        impl_->cfg.width  = new_width;
        impl_->cfg.height = new_height;
        if (!impl_->create_size_dependent_targets(new_width, new_height, out_error)) {
            return false;
        }
        if (impl_->metal_layer != nil) {
            impl_->metal_layer.drawableSize = CGSizeMake(new_width, new_height);
        }
        return true;
    }
}

bool T1MetalRenderer::render_frame(const T1MetalFrameRecorder& rec,
                                   bool request_readback,
                                   T1FrameStats& out_stats,
                                   T1ReadbackData* out_readback,
                                   InspectCapture* out_inspect) {
    return impl_->run_c11_frame(rec, request_readback, false, out_stats, out_readback, out_inspect);
}

bool T1MetalRenderer::present_frame(const T1MetalFrameRecorder& rec,
                                    T1FrameStats& out_stats) {
    return impl_->run_c11_frame(rec, false, true, out_stats, nullptr, nullptr);
}

bool T1MetalRenderer::Impl::run_c11_frame(const T1MetalFrameRecorder& rec,
                                          bool request_readback,
                                          bool present_wsi,
                                          T1FrameStats& out_stats,
                                          T1ReadbackData* out_readback,
                                          InspectCapture* out_inspect) {
    auto& impl = *this;
    @autoreleasepool {
        if (!impl.initialized) return false;
        if (present_wsi && impl.metal_layer == nil) return false;
        const auto t_wall0 = std::chrono::steady_clock::now();

        out_stats = {};
        out_stats.active_tier   = QualityTier::T1;
        out_stats.output_width  = impl.cfg.width;
        out_stats.output_height = impl.cfg.height;
        auto& ledger = out_stats.ledger;

        uint32_t instance_count = 0u, delta_mode = 0u, delta_count = 0u;
        bool delta_has_meta = false;
        if (rec.has_scene_delta()) {
            const auto& b = rec.scene_delta();
            ledger.submitted_3d = b.total_instances;
            if (b.total_instances > impl.cfg.max_instances) {
                ledger.dropped_instance_cap = b.total_instances - impl.cfg.max_instances;
                ledger.record_first_error(SubmissionDropReason::InstanceCap, 0u, 0u, b.total_instances, impl.cfg.max_instances);
            }
            instance_count = std::min(b.total_instances, impl.cfg.max_instances);
            ledger.accepted_3d = instance_count;
            if (b.full_count > 0u && b.full_xforms && b.full_metas) {
                delta_mode = 2u; delta_count = std::min(b.full_count, instance_count); delta_has_meta = true;
            } else if (b.dirty_count > 0u && b.dirty_indices && b.dirty_xforms) {
                delta_mode = 1u; delta_count = std::min(b.dirty_count, instance_count); delta_has_meta = (b.dirty_metas != nullptr);
            }
            impl.active_scene_instances = instance_count;
            out_stats.dirty_instance_count = (delta_mode == 1u) ? delta_count : instance_count;
        } else {
            const auto& ri_list = rec.instances();
            ledger.submitted_3d = static_cast<uint32_t>(ri_list.size());
            if (ri_list.size() > impl.cfg.max_instances) {
                ledger.dropped_instance_cap = static_cast<uint32_t>(ri_list.size()) - impl.cfg.max_instances;
                ledger.record_first_error(SubmissionDropReason::InstanceCap, impl.cfg.max_instances, 0u,
                                          static_cast<uint32_t>(ri_list.size()), impl.cfg.max_instances);
            }
            delta_mode = 2u; delta_has_meta = true;
        }

        const uint32_t raw_lights = rec.lights_span() ? rec.lights_span_count() : static_cast<uint32_t>(rec.lights().size());
        ledger.submitted_lights = raw_lights + rec.dropped_lights_recorded();
        if (ledger.submitted_lights > T1_MAX_LIGHTS) {
            ledger.dropped_light_cap = ledger.submitted_lights - T1_MAX_LIGHTS;
            ledger.record_first_error(SubmissionDropReason::LightCap, T1_MAX_LIGHTS, 0u, ledger.submitted_lights, T1_MAX_LIGHTS);
        }
        const uint32_t light_count = std::min(raw_lights, T1_MAX_LIGHTS);

        const uint32_t raw_ui = rec.ui_span() ? rec.ui_span_count() : static_cast<uint32_t>(rec.ui_cmds().size());
        ledger.submitted_2d = raw_ui;
        if (raw_ui > impl.cfg.max_ui_cmds) {
            ledger.dropped_ui_cap = raw_ui - impl.cfg.max_ui_cmds;
            ledger.record_first_error(SubmissionDropReason::UiCap, impl.cfg.max_ui_cmds, 0u, raw_ui, impl.cfg.max_ui_cmds);
        }
        const uint32_t ui_count = std::min(raw_ui, impl.cfg.max_ui_cmds);
        ledger.accepted_2d = ui_count;

        if (impl.cfg.strict_submission && ledger.has_drops()) return false;

        const auto t_sem0 = std::chrono::steady_clock::now();
        dispatch_semaphore_wait(impl.in_flight_sem, DISPATCH_TIME_FOREVER);
        const auto t_encode0 = std::chrono::steady_clock::now();
        const double pre_sem_ms = std::chrono::duration<double, std::milli>(t_sem0 - t_wall0).count();
        const uint32_t ring_s = static_cast<uint32_t>(impl.frame_counter % impl.cfg.frames_in_flight);
        ++impl.frame_counter;
        auto& fb = *impl.ring[ring_s];
        impl.reclaim_deferred_resources_internal(false);

        // Snapshot CPU mesh table & bindless RID table into this ring slot (0 race with in-flight GPU frames!)
        const uint32_t snapshot_mesh_n = static_cast<uint32_t>(std::min<size_t>(impl.meshes.size(), impl.cpu_mesh_table.size()));
        if (snapshot_mesh_n > 0u) {
            std::memcpy([fb.mesh_table contents], impl.cpu_mesh_table.data(),
                        static_cast<size_t>(snapshot_mesh_n) * sizeof(AeGpuMeshDesc));
        }
        const size_t rid_copy_n = std::min<size_t>(impl.mat_textures.size(), impl.cpu_bindless_rids.size());
        if (rid_copy_n > 0u) {
            std::memcpy([fb.bindless_tex_arg_buf contents], impl.cpu_bindless_rids.data(),
                        rid_copy_n * sizeof(MTLResourceID));
        }

        // Compute bone_count BEFORE instance validation so short skin palettes fail closed identically to Vulkan!
        uint32_t bone_count = 0u;
        if (rec.bones_span() && rec.bones_span_count() > 0u) {
            bone_count = std::min(rec.bones_span_count(), impl.cfg.max_bones_total);
            std::memcpy([fb.curr_bones contents], rec.bones_span(), bone_count * sizeof(T1DualQuat));
            if (impl.taa_motion_bufs_allocated) {
                std::memcpy([fb.prev_bones contents], rec.bones_span(), bone_count * sizeof(T1DualQuat));
            }
        } else if (!rec.curr_bones().empty()) {
            bone_count = std::min(static_cast<uint32_t>(rec.curr_bones().size()), impl.cfg.max_bones_total);
            std::memcpy([fb.curr_bones contents], rec.curr_bones().data(), bone_count * sizeof(T1DualQuat));
            if (impl.taa_motion_bufs_allocated) {
                const auto& pb = rec.prev_bones();
                if (pb.size() >= bone_count) {
                    std::memcpy([fb.prev_bones contents], pb.data(), bone_count * sizeof(T1DualQuat));
                } else {
                    std::memcpy([fb.prev_bones contents], rec.curr_bones().data(), bone_count * sizeof(T1DualQuat));
                }
            }
        }

        if (fb.has_completed.load(std::memory_order_acquire)) {
            out_stats.total_gpu_ms  = fb.last_completed_gpu_ms.load(std::memory_order_relaxed);
            out_stats.nan_inf_count = fb.last_completed_nan_inf.load(std::memory_order_relaxed);
            std::lock_guard<std::mutex> lk(fb.pass_timings_mtx);
            apply_pass_timings(out_stats, fb.last_pass_timings);
        }
        out_stats.resource_error_count = impl.resource_error_count;

        const bool inspect_active = (out_inspect != nullptr) && request_readback && !present_wsi;
        const bool run_taa = (impl.aa_mode == T1AaMode::Taa);
        if (run_taa) impl.ensure_taa_targets();
        if (inspect_active) impl.ensure_inspect_targets();
        std::vector<CausalDrawRecord> accepted_draw_table_3d;

        struct TranslucentItem {
            uint32_t slot    = 0u;
            uint32_t mesh_id = 0u;
            uint32_t mat_id  = 0u;
            uint32_t cslot   = 0u;
            float    dist_sq = 0.0f;
        };
        std::vector<TranslucentItem> alpha_blend_items;
        std::vector<TranslucentItem> wboit_items;
        const AeFrameCameraV3& raw_cam = rec.camera();
        auto maybe_route_translucent = [&](uint32_t slot, uint32_t mesh_id, uint32_t mat_override,
                                           const AeMat3x4& xm, AeGpuInstanceMeta& gm) {
            if (!impl.has_translucent_mat) return;
            const uint32_t eff_mat = (mat_override != T1_INVALID_INDEX)
                ? mat_override
                : ((mesh_id < impl.meshes.size()) ? impl.meshes[mesh_id].default_mat_id : 0u);
            const T1BlendMode bm = impl.resolve_effective_blend_mode(eff_mat);
            if (bm != T1BlendMode::AlphaBlend && bm != T1BlendMode::WeightedOit) return;
            gm.flags |= (1u << 9); // Skip opaque G-Buffer rasterization; keep DQS skinning active
            float wx = xm.r0[3], wy = xm.r1[3], wz = xm.r2[3];
            if (mesh_id < impl.meshes.size()) {
                const float* bs = impl.meshes[mesh_id].bound_sphere;
                wx += xm.r0[0] * bs[0] + xm.r0[1] * bs[1] + xm.r0[2] * bs[2];
                wy += xm.r1[0] * bs[0] + xm.r1[1] * bs[1] + xm.r1[2] * bs[2];
                wz += xm.r2[0] * bs[0] + xm.r2[1] * bs[1] + xm.r2[2] * bs[2];
            }
            const float dx = wx - raw_cam.position[0];
            const float dy = wy - raw_cam.position[1];
            const float dz = wz - raw_cam.position[2];
            const uint32_t cslot = (eff_mat < impl.materials.size()) ? impl.materials[eff_mat].custom_shader_slot : 0u;
            TranslucentItem ti{slot, mesh_id, eff_mat, cslot, dx * dx + dy * dy + dz * dz};
            if (bm == T1BlendMode::AlphaBlend) alpha_blend_items.push_back(ti);
            else                               wboit_items.push_back(ti);
        };

        uint32_t total_tris = 0u;
        bool delta_has_prev_xforms = false;
        auto validate_skin_and_mat = [&](uint32_t sub_idx, uint32_t inst_id, uint32_t mesh_id,
                                         uint32_t mat_override, uint32_t skin_pose_offset) -> bool {
            if (mesh_id >= impl.meshes.size() || !impl.meshes[mesh_id].alive || impl.meshes[mesh_id].index_count == 0u) {
                ++ledger.dropped_invalid_mesh;
                ledger.record_first_error(SubmissionDropReason::InvalidMesh, sub_idx, inst_id, mesh_id, static_cast<uint32_t>(impl.meshes.size()));
                return false;
            }
            const auto& mesh = impl.meshes[mesh_id];
            const uint32_t resolved_mat = (mat_override != T1_INVALID_INDEX) ? mat_override : mesh.default_mat_id;
            if ((mat_override != T1_INVALID_INDEX && mat_override >= impl.materials.size()) ||
                resolved_mat >= impl.materials.size()) {
                ++ledger.dropped_invalid_material;
                ledger.record_first_error(SubmissionDropReason::InvalidMaterial, sub_idx, inst_id, resolved_mat, static_cast<uint32_t>(impl.materials.size()));
                return false;
            }
            const auto& mat_ref = impl.materials[resolved_mat];
            for (int ti = 0; ti < 4; ++ti) {
                const uint32_t tid = mat_ref.tex_indices[ti];
                if (tid != T1_INVALID_INDEX &&
                    (tid >= impl.mat_textures.size() || tid >= impl.mat_texture_alive.size() || !impl.mat_texture_alive[tid])) {
                    ++ledger.dropped_material_tex_oob;
                    ledger.record_first_error(SubmissionDropReason::MaterialTexOob, sub_idx, inst_id, tid,
                                              static_cast<uint32_t>(impl.mat_textures.size()));
                    return false;
                }
            }
            if (mesh.is_skinned) {
                if (mesh.skin_slot >= impl.skin_meshes.size() || !impl.skin_meshes[mesh.skin_slot].alive) {
                    ++ledger.dropped_skin_oob;
                    ledger.record_first_error(SubmissionDropReason::SkinOob, sub_idx, inst_id, mesh.skin_slot,
                                              static_cast<uint32_t>(impl.skin_meshes.size()));
                    impl.last_error = "RIG_POSE_APPLY_FAILED: skin slot invalid";
                    return false;
                }
                if (skin_pose_offset != T1_INVALID_INDEX) {
                    const auto& sk = impl.skin_meshes[mesh.skin_slot];
                    uint32_t pal_bones = 0u;
                    const bool pal_short = rec.lookup_skin_palette_bone_count(skin_pose_offset, pal_bones) &&
                                           (pal_bones < sk.bone_count);
                    if (static_cast<uint64_t>(skin_pose_offset) + static_cast<uint64_t>(sk.bone_count) > bone_count ||
                        pal_short) {
                        ++ledger.dropped_skin_oob;
                        ledger.record_first_error(SubmissionDropReason::SkinOob, sub_idx, inst_id,
                                                  pal_short ? pal_bones : skin_pose_offset,
                                                  pal_short ? sk.bone_count : bone_count);
                        impl.last_error = "RIG_POSE_APPLY_FAILED: skin palette bone count insufficient for skinned mesh";
                        return false;
                    }
                }
            }
            return true;
        };

        if (rec.has_scene_delta()) {
            const auto& b = rec.scene_delta();
            if (impl.soa_xforms_cache.size() < instance_count) impl.soa_xforms_cache.resize(instance_count);
            if (impl.soa_metas_cache.size() < instance_count)  impl.soa_metas_cache.resize(instance_count);
            if (delta_mode == 2u && delta_count > 0u) {
                auto* dst_x = static_cast<AeMat3x4*>([fb.delta_xforms contents]);
                auto* dst_m = static_cast<AeGpuInstanceMeta*>([fb.delta_metas contents]);
                std::memcpy(dst_x, b.full_xforms, delta_count * sizeof(AeMat3x4));
                std::memcpy(dst_m, b.full_metas,  delta_count * sizeof(AeGpuInstanceMeta));
                std::memcpy(impl.soa_xforms_cache.data(), b.full_xforms, delta_count * sizeof(AeMat3x4));
                std::memcpy(impl.soa_metas_cache.data(),  b.full_metas,  delta_count * sizeof(AeGpuInstanceMeta));
                for (uint32_t i = 0u; i < delta_count; ++i) {
                    (void)validate_skin_and_mat(i, dst_m[i].object_id, dst_m[i].mesh_id,
                                                dst_m[i].material_override, dst_m[i].skin_pose_offset);
                }
                if (impl.has_translucent_mat) {
                    for (uint32_t i = 0u; i < delta_count; ++i) {
                        maybe_route_translucent(i, dst_m[i].mesh_id, dst_m[i].material_override, dst_x[i], dst_m[i]);
                        impl.soa_metas_cache[i] = dst_m[i];
                    }
                }
            } else if (delta_mode == 1u && delta_count > 0u) {
                std::memcpy([fb.delta_indices contents], b.dirty_indices, delta_count * sizeof(uint32_t));
                std::memcpy([fb.delta_xforms contents],  b.dirty_xforms,  delta_count * sizeof(AeMat3x4));
                auto* dst_m = static_cast<AeGpuInstanceMeta*>([fb.delta_metas contents]);
                if (delta_has_meta) {
                    std::memcpy(dst_m, b.dirty_metas, delta_count * sizeof(AeGpuInstanceMeta));
                    for (uint32_t i = 0u; i < delta_count; ++i) {
                        (void)validate_skin_and_mat(i, dst_m[i].object_id, dst_m[i].mesh_id,
                                                    dst_m[i].material_override, dst_m[i].skin_pose_offset);
                    }
                }
                for (uint32_t i = 0u; i < delta_count; ++i) {
                    const uint32_t slot = b.dirty_indices[i];
                    if (slot >= instance_count) continue;
                    impl.soa_xforms_cache[slot] = b.dirty_xforms[i];
                    if (delta_has_meta) {
                        if (impl.has_translucent_mat) {
                            const uint32_t mid = dst_m[i].mesh_id;
                            const uint32_t eff_mat = (dst_m[i].material_override != T1_INVALID_INDEX)
                                ? dst_m[i].material_override
                                : ((mid < impl.meshes.size()) ? impl.meshes[mid].default_mat_id : 0u);
                            const T1BlendMode bm = impl.resolve_effective_blend_mode(eff_mat);
                            if (bm == T1BlendMode::AlphaBlend || bm == T1BlendMode::WeightedOit) {
                                dst_m[i].flags |= (1u << 9);
                            }
                        }
                        impl.soa_metas_cache[slot] = dst_m[i];
                    }
                }
                if (impl.has_translucent_mat) {
                    for (uint32_t i = 0u; i < instance_count; ++i) {
                        AeGpuInstanceMeta gm = impl.soa_metas_cache[i];
                        maybe_route_translucent(i, gm.mesh_id, gm.material_override, impl.soa_xforms_cache[i], gm);
                    }
                }
            } else if (impl.has_translucent_mat) {
                for (uint32_t i = 0u; i < instance_count; ++i) {
                    AeGpuInstanceMeta gm = impl.soa_metas_cache[i];
                    maybe_route_translucent(i, gm.mesh_id, gm.material_override, impl.soa_xforms_cache[i], gm);
                }
            }
            if (impl.cfg.strict_submission && ledger.has_drops()) {
                dispatch_semaphore_signal(impl.in_flight_sem);
                return false;
            }
        } else {
            auto* dst_x      = static_cast<AeMat3x4*>([fb.delta_xforms contents]);
            auto* dst_prev_x = impl.taa_motion_bufs_allocated ? static_cast<AeMat3x4*>([fb.delta_prev_xforms contents]) : nullptr;
            auto* dst_m      = static_cast<AeGpuInstanceMeta*>([fb.delta_metas contents]);
            delta_has_prev_xforms = impl.taa_motion_bufs_allocated;
            const auto& ri_list = rec.instances();
            impl.scratch_inst_gens.clear();
            impl.scratch_inst_gens.reserve(ri_list.size());
            uint64_t frame_velocity_cuts = 0u;
            uint32_t accepted = 0u;
            for (uint32_t i = 0u; i < ri_list.size() && accepted < impl.cfg.max_instances; ++i) {
                const auto& ri = ri_list[i];
                bool fin = true;
                for (int k = 0; k < 16; ++k) if (!std::isfinite(ri.transform[k]) || !std::isfinite(ri.prev_transform[k])) { fin = false; break; }
                if (!fin) {
                    ++ledger.dropped_non_finite_transform;
                    ledger.record_first_error(SubmissionDropReason::NonFiniteTransform, i, ri.instance_id, 0u, 0u);
                    continue;
                }
                if (!validate_skin_and_mat(i, ri.instance_id, ri.mesh_id, ri.material_id, ri.skin_pose_offset)) {
                    continue;
                }
                // (instance_id, generation) motion-vector velocity cut on slot reuse
                bool velocity_cut = false;
                if (ri.instance_id != 0u) {
                    auto git = impl.instance_prev_generation.find(ri.instance_id);
                    if (git != impl.instance_prev_generation.end() && git->second != ri.generation) {
                        velocity_cut = true;
                        ++frame_velocity_cuts;
                    }
                    impl.scratch_inst_gens.emplace_back(ri.instance_id, ri.generation);
                }
                const float* eff_prev_xform = velocity_cut ? ri.transform : ri.prev_transform;

                dst_x[accepted] = ae_mat3x4_from_col_major(ri.transform);
                if (dst_prev_x) dst_prev_x[accepted] = ae_mat3x4_from_col_major(eff_prev_xform);
                AeGpuInstanceMeta gm{};
                gm.mesh_id = ri.mesh_id; gm.material_override = ri.material_id;
                gm.object_id = (ri.instance_id != 0u) ? ri.instance_id : (accepted + 1u);
                gm.flags = ri.flags; gm.skin_pose_offset = ri.skin_pose_offset; gm.draw_index = accepted;
                gm.set_tint(1.0f, 1.0f, 1.0f, 1.0f);
                maybe_route_translucent(accepted, ri.mesh_id, ri.material_id, dst_x[accepted], gm);
                dst_m[accepted] = gm;
                if (inspect_active) {
                    CausalDrawRecord cre{};
                    if (i < rec.draw_table_3d().size()) {
                        cre = rec.draw_table_3d()[i];
                    } else {
                        cre.pass_name   = "gbuffer_3d";
                        cre.entity_id   = ri.instance_id;
                        cre.mesh_id     = ri.mesh_id;
                        cre.material_id = ri.material_id;
                    }
                    cre.draw_index = accepted;
                    cre.object_id  = gm.object_id;
                    if (cre.material_id == T1_INVALID_INDEX && ri.mesh_id < impl.meshes.size()) {
                        cre.material_id = impl.meshes[ri.mesh_id].default_mat_id;
                    }
                    accepted_draw_table_3d.push_back(std::move(cre));
                }
                total_tris += impl.meshes[ri.mesh_id].index_count / 3u;
                ++accepted;
            }
            ledger.accepted_3d = accepted; instance_count = accepted; delta_count = accepted;
            if (impl.cfg.strict_submission && ledger.has_drops()) {
                dispatch_semaphore_signal(impl.in_flight_sem);
                return false;
            }
            impl.active_scene_instances = accepted;
            impl.velocity_cut_count += frame_velocity_cuts;
            for (const auto& kv : impl.scratch_inst_gens) {
                impl.instance_prev_generation[kv.first] = kv.second;
            }
        }
        if (alpha_blend_items.size() > 1u) {
            std::sort(alpha_blend_items.begin(), alpha_blend_items.end(),
                      [](const TranslucentItem& a, const TranslucentItem& b) {
                          if (a.dist_sq != b.dist_sq) return a.dist_sq > b.dist_sq;
                          return a.slot < b.slot;
                      });
        }

        float sun_dir[3] = {0.42f, 0.80f, 0.42f}, sun_col[3] = {1.0f, 0.96f, 0.90f}, sun_int = 0.0f;
        auto* dst_lights = static_cast<T1LightGpu*>([fb.lights contents]);
        bool found_dir = false;
        uint32_t primary_dir_idx = T1_INVALID_INDEX;
        if (rec.lights_span() && light_count > 0u) {
            std::memcpy(dst_lights, rec.lights_span(), light_count * sizeof(T1LightGpu));
            for (uint32_t i = 0u; i < light_count; ++i) {
                if (dst_lights[i].light_type == 0u) {
                    primary_dir_idx = i;
                    const Vec3 s = norm3({-dst_lights[i].dir_range[0], -dst_lights[i].dir_range[1], -dst_lights[i].dir_range[2]});
                    sun_dir[0]=s.x; sun_dir[1]=s.y; sun_dir[2]=s.z;
                    sun_col[0]=dst_lights[i].color_intensity[0]; sun_col[1]=dst_lights[i].color_intensity[1]; sun_col[2]=dst_lights[i].color_intensity[2];
                    sun_int = dst_lights[i].color_intensity[3]; found_dir = true; break;
                }
            }
        } else {
            const auto& rl_list  = rec.lights();
            const auto& cs_list  = rec.light_cast_shadows();
            const auto& ext_list = rec.light_exts();
            for (uint32_t i = 0u; i < light_count; ++i) {
                const auto& rl = rl_list[i];
                T1LightGpu lg{};
                lg.pos_radius[0]=rl.position[0]; lg.pos_radius[1]=rl.position[1]; lg.pos_radius[2]=rl.position[2]; lg.pos_radius[3]=std::max(rl.radius, 0.0f);
                lg.dir_range[0]=rl.direction[0]; lg.dir_range[1]=rl.direction[1]; lg.dir_range[2]=rl.direction[2]; lg.dir_range[3]=rl.range;
                lg.color_intensity[0]=rl.color[0]; lg.color_intensity[1]=rl.color[1]; lg.color_intensity[2]=rl.color[2]; lg.color_intensity[3]=rl.intensity;
                lg.light_type = rl.light_type; lg.cos_inner = rl.cos_inner; lg.cos_outer = rl.cos_outer;
                T1LightExtDesc ext{};
                if (i < ext_list.size()) {
                    ext = ext_list[i];
                } else {
                    ext.cast_shadows = (i < cs_list.size()) ? (cs_list[i] != 0u) : true;
                }
                if (ext.radius_m >= 0.0f) {
                    lg.pos_radius[3] = ext.radius_m;
                }
                uint32_t fl = ext.cast_shadows ? 0u : T1_LIGHT_FLAG_NO_SHADOW;
                fl |= (static_cast<uint32_t>(ext.shape) & 0x3u) << T1_LIGHT_FLAG_AREA_SHAPE_SHIFT;
                lg.flags = fl;
                const Vec3 t_axis = norm3({ext.tangent_axis[0], ext.tangent_axis[1], ext.tangent_axis[2]});
                lg.area_tangent_len[0] = t_axis.x;
                lg.area_tangent_len[1] = t_axis.y;
                lg.area_tangent_len[2] = t_axis.z;
                lg.area_tangent_len[3] = std::max(ext.width_m, 0.0f);
                lg.area_dims[0]        = std::max(ext.height_m, 0.0f);
                lg.area_dims[1]        = std::max(ext.shadow_near_m, 0.0f);
                lg.area_dims[2]        = std::max(rl.volumetric, 0.0f);
                lg.area_dims[3]        = 0.0f;
                dst_lights[i] = lg;
                if (!found_dir && rl.light_type == 0u) {
                    found_dir = true;
                    primary_dir_idx = i;
                    const Vec3 s = norm3({-rl.direction[0], -rl.direction[1], -rl.direction[2]});
                    sun_dir[0]=s.x; sun_dir[1]=s.y; sun_dir[2]=s.z;
                    sun_col[0]=rl.color[0]; sun_col[1]=rl.color[1]; sun_col[2]=rl.color[2]; sun_int=rl.intensity;
                }
            }
        }
        if (ui_count > 0u) {
            std::memcpy([fb.ui_cmds contents], rec.ui_span() ? rec.ui_span() : rec.ui_cmds().data(), ui_count * sizeof(T1UiDrawCmdGpu));
        }
        T1DiagStatsGpu zero_diag{};
        std::memcpy([fb.diag_stats contents], &zero_diag, sizeof(zero_diag));

        const bool has_custom_fs     = (impl.custom_fs_pso != nil);
        const bool has_custom_fs_hdr = has_custom_fs && (impl.custom_fs_stage == T1CustomFullscreenStage::PreTonemapHdr);
        const bool has_custom_fs_ldr = has_custom_fs && (impl.custom_fs_stage == T1CustomFullscreenStage::PostTonemapBeforeUi);
        const bool has_translucent   = !alpha_blend_items.empty() || !wboit_items.empty();
        const bool run_fxaa          = (impl.aa_mode == T1AaMode::Fxaa);
        const auto& atm = rec.atmosphere();
        const bool run_sscs          = rec.sscs_enabled() && (sun_int > 1e-6f) && (atm.sscs_strength > 0.001f);
        const bool sscs_direct_tm    = run_sscs && !has_translucent && !run_taa && !has_custom_fs_hdr;
        const bool use_hdr_pipeline  = has_custom_fs_hdr || has_translucent || run_taa || run_sscs;
        const bool has_post_pass     = run_sscs || has_custom_fs || has_translucent || run_taa || run_fxaa;

        if (use_hdr_pipeline) impl.ensure_hdr_target();
        if (run_sscs || impl.store_world_normal_flag) impl.ensure_octn_flags_target();
        if (!wboit_items.empty()) impl.ensure_wboit_targets();
        if (has_custom_fs_ldr || run_fxaa) impl.ensure_post_scratch_target();

        AeFrameCameraV3 cam = rec.camera();
        cam.width = impl.cfg.width; cam.height = impl.cfg.height;
        if (!(cam.aspect > 1e-4f && std::isfinite(cam.aspect))) {
            cam.aspect = static_cast<float>(impl.cfg.width) / static_cast<float>(impl.cfg.height);
        }
        const T1CameraProjection& proj = rec.projection();

        T1FrameUbo ubo{};
        float unjit_view[16], unjit_proj[16], unjit_vp[16], unjit_inv_vp[16];
        compute_camera_matrices_mtl_jittered(cam, proj, 0.0f, 0.0f, unjit_view, unjit_proj, unjit_vp, unjit_inv_vp);
        if (run_taa) {
            const uint32_t phase = static_cast<uint32_t>(impl.taa_frame_idx % 8u) + 1u;
            const float jx_px  = halton_seq_mtl(phase, 2u) - 0.5f;
            const float jy_px  = halton_seq_mtl(phase, 3u) - 0.5f;
            const float jx_ndc = (2.0f * jx_px) / static_cast<float>(std::max(impl.cfg.width, 1u));
            const float jy_ndc = (2.0f * jy_px) / static_cast<float>(std::max(impl.cfg.height, 1u));
            compute_camera_matrices_mtl_jittered(cam, proj, jx_ndc, jy_ndc, ubo.view, ubo.proj, ubo.view_proj, ubo.inv_view_proj);
        } else {
            std::memcpy(ubo.view,          unjit_view,   sizeof(float) * 16);
            std::memcpy(ubo.proj,          unjit_proj,   sizeof(float) * 16);
            std::memcpy(ubo.view_proj,     unjit_vp,     sizeof(float) * 16);
            std::memcpy(ubo.inv_view_proj, unjit_inv_vp, sizeof(float) * 16);
            impl.taa_history_valid = false;
        }
        {
            T1TaaUboHost taa_u{};
            std::memcpy(taa_u.curr_unjit_vp,     unjit_vp,     sizeof(float) * 16);
            std::memcpy(taa_u.curr_unjit_inv_vp, unjit_inv_vp, sizeof(float) * 16);
            std::memcpy(taa_u.prev_unjit_vp,     impl.taa_history_valid ? impl.prev_unjit_vp : unjit_vp, sizeof(float) * 16);
            taa_u.params[0] = 0.10f;
            taa_u.params[1] = (run_taa && impl.taa_history_valid) ? 1.0f : 0.0f;
            taa_u.params[2] = static_cast<float>(impl.cfg.width);
            taa_u.params[3] = static_cast<float>(impl.cfg.height);
            std::memcpy([fb.taa_ubo contents], &taa_u, sizeof(taa_u));
        }

        impl.compute_csm_matrices(cam, proj, sun_dir, atm.csm_splits, ubo.csm_vp);
        ubo.csm_splits[0]=atm.csm_splits[0]; ubo.csm_splits[1]=atm.csm_splits[1]; ubo.csm_splits[2]=atm.csm_splits[2]; ubo.csm_splits[3]=atm.csm_bias;
        ubo.cam_pos[0]=cam.position[0]; ubo.cam_pos[1]=cam.position[1]; ubo.cam_pos[2]=cam.position[2]; ubo.cam_pos[3]=rec.time_sec();
        ubo.sun_dir[0]=sun_dir[0]; ubo.sun_dir[1]=sun_dir[1]; ubo.sun_dir[2]=sun_dir[2]; ubo.sun_dir[3]=sun_int;
        ubo.sun_color[0]=sun_col[0]; ubo.sun_color[1]=sun_col[1]; ubo.sun_color[2]=sun_col[2]; ubo.sun_color[3]=std::max(atm.ambient_intensity, 0.0f);
        ubo.sky_horizon[0]=atm.sky_horizon[0]; ubo.sky_horizon[1]=atm.sky_horizon[1]; ubo.sky_horizon[2]=atm.sky_horizon[2]; ubo.sky_horizon[3]=atm.cloud_strength;
        ubo.sky_zenith[0]=atm.sky_zenith[0]; ubo.sky_zenith[1]=atm.sky_zenith[1]; ubo.sky_zenith[2]=atm.sky_zenith[2]; ubo.sky_zenith[3]=atm.sun_disc_strength;
        ubo.fog_color_density[0]=atm.fog_color[0]; ubo.fog_color_density[1]=atm.fog_color[1]; ubo.fog_color_density[2]=atm.fog_color[2]; ubo.fog_color_density[3]=atm.fog_density;
        ubo.ambient_ground[0]=atm.ambient_ground[0]; ubo.ambient_ground[1]=atm.ambient_ground[1]; ubo.ambient_ground[2]=atm.ambient_ground[2]; ubo.ambient_ground[3]=static_cast<float>(rec.shade_mode());
        ubo.ambient_sky[0]=atm.ambient_sky[0]; ubo.ambient_sky[1]=atm.ambient_sky[1]; ubo.ambient_sky[2]=atm.ambient_sky[2]; ubo.ambient_sky[3]=std::max(atm.sun_angular_rad, 0.0f);
        ubo.post_params[0]=(cam.exposure > 0.01f) ? cam.exposure : ((atm.exposure > 0.01f) ? atm.exposure : 1.0f);
        ubo.post_params[1]=atm.sscs_length_m; ubo.post_params[2]=atm.sscs_thickness; ubo.post_params[3]=atm.sscs_strength;
        ubo.dims_counts[0]=impl.cfg.width; ubo.dims_counts[1]=impl.cfg.height; ubo.dims_counts[2]=light_count; ubo.dims_counts[3]=instance_count;
        ubo.flags_pad[0]=rec.csm_enabled()?1u:0u; ubo.flags_pad[1]=rec.sscs_enabled()?1u:0u; ubo.flags_pad[2]=impl.cfg.csm_resolution; ubo.flags_pad[3]=ui_count;
        std::memcpy([fb.ubo contents], &ubo, sizeof(ubo));

        const uint32_t mesh_count = static_cast<uint32_t>(impl.meshes.size());
        const uint32_t skin_count = static_cast<uint32_t>(impl.skin_meshes.size());
        AeGpuCullUbo cubo{};
        extract_frustum_planes_mtl(unjit_vp, true, cubo.frustum);
        for (uint32_t c = 0u; c < T1_MAX_CSM_CASCADES; ++c) extract_frustum_planes_mtl(ubo.csm_vp[c], false, cubo.csm_frustum[c]);
        cubo.instance_count = instance_count; cubo.mesh_count = mesh_count; cubo.skin_mesh_count = skin_count;
        cubo.enable_csm = (rec.csm_enabled() && sun_int > 1e-6f) ? 1u : 0u;
        cubo.enable_char_shadows = rec.character_shadows_enabled() ? 1u : 0u;
        cubo.total_bones_capacity = bone_count;
        std::memcpy([fb.cull_ubo contents], &cubo, sizeof(cubo));

        uint32_t local_shadow_overflow = 0u;
        auto* ls_tbl_dst = static_cast<T1LocalShadowTableGpu*>([fb.local_shadow_table contents]);
        impl.build_local_shadow_table(cam, cubo.frustum, dst_lights, light_count,
                                      rec.local_shadows_enabled(), *ls_tbl_dst, local_shadow_overflow);
        const uint32_t active_local_views = ls_tbl_dst->header[0];

        id<MTLCommandBuffer> cb = nil;
        if (impl.cfg.enable_validation) {
            MTLCommandBufferDescriptor* cbd = [[MTLCommandBufferDescriptor alloc] init];
            cbd.errorOptions = MTLCommandBufferErrorOptionEncoderExecutionStatus;
            cb = [impl.queue commandBufferWithDescriptor:cbd];
        } else {
            cb = [impl.queue commandBuffer];
        }
        cb.label = present_wsi ? @"Reify_Metal_C11_WSI" : @"Reify_Metal_C11_Offscreen";

        const bool ts_ok = impl.ts_counters_supported && (fb.ts_buf != nil);
        uint64_t ts_mask = 0u;
        auto make_timed_ce = [&](TsPair p, NSString* lbl) -> id<MTLComputeCommandEncoder> {
            MTLComputePassDescriptor* cpd = [MTLComputePassDescriptor computePassDescriptor];
            cpd.dispatchType = MTLDispatchTypeSerial;
            if (ts_ok) {
                cpd.sampleBufferAttachments[0].sampleBuffer              = fb.ts_buf;
                cpd.sampleBufferAttachments[0].startOfEncoderSampleIndex = static_cast<NSUInteger>(p) * 2u;
                cpd.sampleBufferAttachments[0].endOfEncoderSampleIndex   = static_cast<NSUInteger>(p) * 2u + 1u;
                ts_mask |= (1ULL << static_cast<uint32_t>(p));
            }
            id<MTLComputeCommandEncoder> ce = [cb computeCommandEncoderWithDescriptor:cpd];
            ce.label = lbl;
            return ce;
        };
        auto attach_rpd_vtx_ts = [&](MTLRenderPassDescriptor* rpd, TsPair p) {
            if (!ts_ok) return;
            rpd.sampleBufferAttachments[0].sampleBuffer               = fb.ts_buf;
            rpd.sampleBufferAttachments[0].startOfVertexSampleIndex   = static_cast<NSUInteger>(p) * 2u;
            rpd.sampleBufferAttachments[0].endOfVertexSampleIndex     = static_cast<NSUInteger>(p) * 2u + 1u;
            rpd.sampleBufferAttachments[0].startOfFragmentSampleIndex = MTLCounterDontSample;
            rpd.sampleBufferAttachments[0].endOfFragmentSampleIndex   = MTLCounterDontSample;
            ts_mask |= (1ULL << static_cast<uint32_t>(p));
        };
        auto attach_rpd_frag_ts = [&](MTLRenderPassDescriptor* rpd, TsPair p) {
            if (!ts_ok) return;
            rpd.sampleBufferAttachments[0].sampleBuffer               = fb.ts_buf;
            rpd.sampleBufferAttachments[0].startOfVertexSampleIndex   = MTLCounterDontSample;
            rpd.sampleBufferAttachments[0].endOfVertexSampleIndex     = MTLCounterDontSample;
            rpd.sampleBufferAttachments[0].startOfFragmentSampleIndex = static_cast<NSUInteger>(p) * 2u;
            rpd.sampleBufferAttachments[0].endOfFragmentSampleIndex   = static_cast<NSUInteger>(p) * 2u + 1u;
            ts_mask |= (1ULL << static_cast<uint32_t>(p));
        };
        auto attach_rpd_both_ts = [&](MTLRenderPassDescriptor* rpd, TsPair pv, TsPair pf) {
            if (!ts_ok) return;
            rpd.sampleBufferAttachments[0].sampleBuffer               = fb.ts_buf;
            rpd.sampleBufferAttachments[0].startOfVertexSampleIndex   = static_cast<NSUInteger>(pv) * 2u;
            rpd.sampleBufferAttachments[0].endOfVertexSampleIndex     = static_cast<NSUInteger>(pv) * 2u + 1u;
            rpd.sampleBufferAttachments[0].startOfFragmentSampleIndex = static_cast<NSUInteger>(pf) * 2u;
            rpd.sampleBufferAttachments[0].endOfFragmentSampleIndex   = static_cast<NSUInteger>(pf) * 2u + 1u;
            ts_mask |= (1ULL << static_cast<uint32_t>(pv));
            ts_mask |= (1ULL << static_cast<uint32_t>(pf));
        };

        // Snapshot previous-frame transforms for SoA incremental/idle frames before Pass 0A updates scene_xforms_buf
        if (impl.taa_motion_bufs_allocated && rec.has_scene_delta() && delta_mode != 2u && instance_count > 0u) {
            id<MTLBlitCommandEncoder> pblit = [cb blitCommandEncoder];
            pblit.label = @"Pass0A_SnapshotPrevSceneXforms";
            [pblit copyFromBuffer:impl.scene_xforms_buf sourceOffset:0
                         toBuffer:impl.scene_prev_xforms_buf destinationOffset:0
                             size:static_cast<NSUInteger>(instance_count) * sizeof(AeMat3x4)];
            [pblit endEncoding];
        }

        // Pass 0A: GPU Compute Culling + Bucket Compaction + Deterministic Sort (Timed: kTsCull)
        if ((delta_mode != 0u && delta_count > 0u) || mesh_count > 0u) {
            id<MTLComputeCommandEncoder> ce = make_timed_ce(kTsCull, @"Pass0A_GpuDrivenCull");
            if (delta_mode != 0u && delta_count > 0u) {
                SceneDeltaPcHost spc{delta_mode, delta_count, delta_has_meta ? 1u : 0u, instance_count,
                                     (impl.taa_motion_bufs_allocated && delta_has_prev_xforms) ? 1u : 0u,
                                     impl.taa_motion_bufs_allocated ? 1u : 0u, 0u, 0u};
                [ce setComputePipelineState:impl.pipe_scene_delta];
                [ce setBuffer:impl.scene_xforms_buf offset:0 atIndex:0]; [ce setBuffer:impl.scene_metas_buf offset:0 atIndex:1];
                [ce setBuffer:fb.delta_indices offset:0 atIndex:2]; [ce setBuffer:fb.delta_xforms offset:0 atIndex:3];
                [ce setBuffer:fb.delta_metas offset:0 atIndex:4]; [ce setBytes:&spc length:sizeof(spc) atIndex:5];
                [ce setBuffer:impl.scene_prev_xforms_buf offset:0 atIndex:6];
                [ce setBuffer:fb.delta_prev_xforms offset:0 atIndex:7];
                [ce dispatchThreads:MTLSizeMake(delta_count, 1, 1) threadsPerThreadgroup:MTLSizeMake(std::min<NSUInteger>(256u, delta_count), 1, 1)];
            }
            if (mesh_count > 0u) {
                const uint32_t clear_n = std::max(std::max(mesh_count, skin_count), 1u);
                [ce setComputePipelineState:impl.pipe_cull_clear];
                [ce setBuffer:fb.cull_ubo offset:0 atIndex:0]; [ce setBuffer:fb.mesh_table offset:0 atIndex:1];
                [ce setBuffer:impl.mesh_buckets_buf offset:0 atIndex:2]; [ce setBuffer:impl.indirect_main_buf offset:0 atIndex:3];
                [ce setBuffer:impl.indirect_shadow_buf offset:0 atIndex:4]; [ce setBuffer:impl.skin_slot_pose_buf offset:0 atIndex:5];
                [ce setBuffer:impl.cull_stats_buf offset:0 atIndex:6]; [ce setBuffer:impl.skin_dispatch_buf offset:0 atIndex:7];
                [ce dispatchThreads:MTLSizeMake(clear_n, 1, 1) threadsPerThreadgroup:MTLSizeMake(std::min<NSUInteger>(64u, clear_n), 1, 1)];

                if (active_local_views > 0u) {
                    [ce setComputePipelineState:impl.pipe_local_shadow_clear];
                    [ce setBuffer:fb.cull_ubo offset:0 atIndex:0]; [ce setBuffer:fb.mesh_table offset:0 atIndex:1];
                    [ce setBuffer:impl.local_mesh_buckets_buf offset:0 atIndex:2]; [ce setBuffer:impl.local_indirect_buf offset:0 atIndex:3];
                    [ce dispatchThreads:MTLSizeMake(mesh_count, 1, 1) threadsPerThreadgroup:MTLSizeMake(std::min<NSUInteger>(64u, mesh_count), 1, 1)];
                }
            }
            if (instance_count > 0u && mesh_count > 0u) {
                [ce setComputePipelineState:impl.pipe_gpu_cull];
                [ce setBuffer:fb.cull_ubo offset:0 atIndex:0]; [ce setBuffer:impl.scene_xforms_buf offset:0 atIndex:1];
                [ce setBuffer:impl.scene_metas_buf offset:0 atIndex:2]; [ce setBuffer:fb.mesh_table offset:0 atIndex:3];
                [ce setBuffer:impl.vis_masks_buf offset:0 atIndex:4]; [ce setBuffer:impl.mesh_buckets_buf offset:0 atIndex:5];
                [ce setBuffer:impl.skin_slot_pose_buf offset:0 atIndex:6]; [ce setBuffer:impl.cull_stats_buf offset:0 atIndex:7];
                [ce dispatchThreads:MTLSizeMake(instance_count, 1, 1) threadsPerThreadgroup:MTLSizeMake(std::min<NSUInteger>(256u, instance_count), 1, 1)];

                if (active_local_views > 0u) {
                    [ce setComputePipelineState:impl.pipe_local_shadow_cull];
                    [ce setBuffer:fb.cull_ubo offset:0 atIndex:0]; [ce setBuffer:impl.scene_xforms_buf offset:0 atIndex:1];
                    [ce setBuffer:impl.scene_metas_buf offset:0 atIndex:2]; [ce setBuffer:fb.mesh_table offset:0 atIndex:3];
                    [ce setBuffer:fb.local_shadow_table offset:0 atIndex:4]; [ce setBuffer:impl.local_vis_masks_buf offset:0 atIndex:5];
                    [ce setBuffer:impl.local_mesh_buckets_buf offset:0 atIndex:6]; [ce setBuffer:impl.skin_slot_pose_buf offset:0 atIndex:7];
                    [ce dispatchThreads:MTLSizeMake(instance_count, 1, 1) threadsPerThreadgroup:MTLSizeMake(std::min<NSUInteger>(256u, instance_count), 1, 1)];
                }

                [ce setComputePipelineState:impl.pipe_cull_prefix];
                [ce setBuffer:fb.cull_ubo offset:0 atIndex:0]; [ce setBuffer:fb.mesh_table offset:0 atIndex:1];
                [ce setBuffer:impl.mesh_buckets_buf offset:0 atIndex:2]; [ce setBuffer:impl.bucket_cursors_buf offset:0 atIndex:3];
                [ce setBuffer:impl.indirect_main_buf offset:0 atIndex:4]; [ce setBuffer:impl.indirect_shadow_buf offset:0 atIndex:5];
                [ce setBuffer:impl.skin_slot_mesh_buf offset:0 atIndex:6]; [ce setBuffer:impl.skin_slot_pose_buf offset:0 atIndex:7];
                [ce setBuffer:impl.skin_jobs_buf offset:0 atIndex:8]; [ce setBuffer:impl.cull_stats_buf offset:0 atIndex:9];
                [ce setBuffer:impl.skin_dispatch_buf offset:0 atIndex:10];
                [ce dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(1, 1, 1)];

                [ce setComputePipelineState:impl.pipe_cull_scatter];
                [ce setBuffer:fb.cull_ubo offset:0 atIndex:0]; [ce setBuffer:impl.scene_metas_buf offset:0 atIndex:1];
                [ce setBuffer:impl.vis_masks_buf offset:0 atIndex:2]; [ce setBuffer:impl.mesh_buckets_buf offset:0 atIndex:3];
                [ce setBuffer:impl.bucket_cursors_buf offset:0 atIndex:4]; [ce setBuffer:impl.vis_main_indices_buf offset:0 atIndex:5];
                [ce setBuffer:impl.vis_shadow_indices_buf offset:0 atIndex:6];
                [ce dispatchThreads:MTLSizeMake(instance_count, 1, 1) threadsPerThreadgroup:MTLSizeMake(std::min<NSUInteger>(256u, instance_count), 1, 1)];

                [ce setComputePipelineState:impl.pipe_bucket_sort];
                [ce setBuffer:impl.mesh_buckets_buf offset:0 atIndex:0];
                const uint32_t kMain = 0u;
                [ce setBuffer:impl.vis_main_indices_buf offset:0 atIndex:1];
                [ce setBytes:&kMain length:sizeof(uint32_t) atIndex:2];
                [ce dispatchThreadgroups:MTLSizeMake(mesh_count, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

                if (active_local_views > 0u) {
                    const uint32_t max_pairs = impl.max_local_shadow_pairs;
                    [ce setComputePipelineState:impl.pipe_local_shadow_prefix];
                    [ce setBuffer:fb.cull_ubo offset:0 atIndex:0]; [ce setBuffer:fb.mesh_table offset:0 atIndex:1];
                    [ce setBuffer:impl.local_mesh_buckets_buf offset:0 atIndex:2]; [ce setBuffer:impl.local_cursors_buf offset:0 atIndex:3];
                    [ce setBuffer:impl.local_indirect_buf offset:0 atIndex:4]; [ce setBytes:&max_pairs length:sizeof(uint32_t) atIndex:5];
                    [ce dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(1, 1, 1)];

                    [ce setComputePipelineState:impl.pipe_local_shadow_scatter];
                    [ce setBuffer:fb.cull_ubo offset:0 atIndex:0]; [ce setBuffer:impl.scene_metas_buf offset:0 atIndex:1];
                    [ce setBuffer:impl.local_vis_masks_buf offset:0 atIndex:2]; [ce setBuffer:impl.local_mesh_buckets_buf offset:0 atIndex:3];
                    [ce setBuffer:impl.local_cursors_buf offset:0 atIndex:4]; [ce setBuffer:impl.local_shadow_pairs_buf offset:0 atIndex:5];
                    [ce setBytes:&max_pairs length:sizeof(uint32_t) atIndex:6];
                    [ce dispatchThreads:MTLSizeMake(instance_count, 1, 1) threadsPerThreadgroup:MTLSizeMake(std::min<NSUInteger>(256u, instance_count), 1, 1)];

                    [ce setComputePipelineState:impl.pipe_local_shadow_sort];
                    [ce setBuffer:impl.local_mesh_buckets_buf offset:0 atIndex:0];
                    [ce setBuffer:impl.local_shadow_pairs_buf offset:0 atIndex:1];
                    [ce dispatchThreadgroups:MTLSizeMake(mesh_count, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                }
            }
            [ce endEncoding];
        }

        // Pack per-skin-slot morph metadata & frame morph weights
        if (skin_count > 0u) {
            auto* meta_dst = static_cast<T1SkinMorphMetaGpu*>([fb.skin_morph_meta contents]);
            auto* w_dst    = static_cast<float*>([fb.morph_weights contents]);
            uint32_t w_cursor = 0u;
            const auto& mw_map  = rec.morph_weights_map();
            const auto& pmw_map = rec.prev_morph_weights_map();
            for (uint32_t s = 0u; s < skin_count && s < impl.cfg.max_meshes; ++s) {
                const auto& sms = impl.skin_meshes[s];
                T1SkinMorphMetaGpu mm{};
                mm.weight_offset      = T1_INVALID_INDEX;
                mm.prev_weight_offset = T1_INVALID_INDEX;
                if (!sms.alive) {
                    meta_dst[s] = mm;
                    continue;
                }
                mm.morph_delta_offset = sms.morph_delta_offset;
                mm.morph_target_count = sms.morph_target_count;
                if (sms.morph_target_count > 0u && w_cursor + sms.morph_target_count <= impl.max_morph_weights_per_frame) {
                    mm.weight_offset = w_cursor;
                    auto it = mw_map.find(sms.mesh_id);
                    std::vector<float> cur_w(sms.morph_target_count, 0.0f);
                    for (uint32_t m = 0u; m < sms.morph_target_count; ++m) {
                        float wv = (m < sms.default_morph_weights.size()) ? sms.default_morph_weights[m] : 0.0f;
                        if (it != mw_map.end() && m < it->second.size()) {
                            wv = std::isfinite(it->second[m]) ? it->second[m] : 0.0f;
                        }
                        w_dst[w_cursor + m] = wv;
                        cur_w[m] = wv;
                    }
                    w_cursor += sms.morph_target_count;
                    auto ep_it = pmw_map.find(sms.mesh_id);
                    if (ep_it != pmw_map.end() && !ep_it->second.empty() &&
                        w_cursor + sms.morph_target_count <= impl.max_morph_weights_per_frame) {
                        mm.prev_weight_offset = w_cursor;
                        for (uint32_t m = 0u; m < sms.morph_target_count; ++m) {
                            float pwv = (m < sms.default_morph_weights.size()) ? sms.default_morph_weights[m] : 0.0f;
                            if (m < ep_it->second.size()) {
                                pwv = std::isfinite(ep_it->second[m]) ? ep_it->second[m] : 0.0f;
                            }
                            w_dst[w_cursor + m] = pwv;
                        }
                        w_cursor += sms.morph_target_count;
                    } else {
                        auto pit = impl.prev_morph_weights_by_mesh.find(sms.mesh_id);
                        if (pit != impl.prev_morph_weights_by_mesh.end() &&
                            pit->second.size() == sms.morph_target_count &&
                            w_cursor + sms.morph_target_count <= impl.max_morph_weights_per_frame) {
                            mm.prev_weight_offset = w_cursor;
                            std::memcpy(w_dst + w_cursor, pit->second.data(), sms.morph_target_count * sizeof(float));
                            w_cursor += sms.morph_target_count;
                        }
                    }
                    impl.prev_morph_weights_by_mesh[sms.mesh_id] = std::move(cur_w);
                }
                meta_dst[s] = mm;
            }
        }

        // Pass 0B: Visible-Only Batched Morph + 8-Bone DQS Skinning (Timed: kTsSkin)
        if (instance_count > 0u && mesh_count > 0u && skin_count > 0u && (bone_count > 0u || impl.has_any_morph_mesh)) {
            id<MTLComputeCommandEncoder> ce = make_timed_ce(kTsSkin, @"Pass0B_DqsSkinBatched");
            [ce setComputePipelineState:impl.pipe_skin_batched];
            [ce setBuffer:impl.skin_bind_buf offset:0 atIndex:0]; [ce setBuffer:fb.curr_bones offset:0 atIndex:1];
            [ce setBuffer:impl.unified_vbo offset:0 atIndex:2]; [ce setBuffer:impl.skin_jobs_buf offset:0 atIndex:3];
            [ce setBuffer:impl.cull_stats_buf offset:0 atIndex:4];
            [ce setBuffer:impl.morph_delta_buf offset:0 atIndex:5];
            [ce setBuffer:fb.skin_morph_meta offset:0 atIndex:6];
            [ce setBuffer:fb.morph_weights offset:0 atIndex:7];
            const uint32_t enable_prev_pos = impl.taa_motion_bufs_allocated ? 1u : 0u;
            [ce setBuffer:fb.prev_bones offset:0 atIndex:8];
            [ce setBuffer:impl.unified_prev_pos_buf offset:0 atIndex:9];
            [ce setBytes:&enable_prev_pos length:sizeof(uint32_t) atIndex:10];
            [ce dispatchThreadgroupsWithIndirectBuffer:impl.skin_dispatch_buf indirectBufferOffset:0 threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
            [ce endEncoding];
        }

        // Pass 0C: Clustered Light Grid (Timed: kTsCluster)
        {
            id<MTLComputeCommandEncoder> ce = make_timed_ce(kTsCluster, @"Pass0C_ClusteredLights");
            if (light_count > 0u) {
                uint32_t cnt_prim[2] = {light_count, primary_dir_idx};
                [ce setComputePipelineState:impl.pipe_light_prexform];
                [ce setBuffer:fb.ubo offset:0 atIndex:0];
                [ce setBuffer:fb.lights offset:0 atIndex:1];
                [ce setBuffer:impl.light_view_buf offset:0 atIndex:2];
                [ce setBytes:cnt_prim length:sizeof(cnt_prim) atIndex:3];
                [ce dispatchThreads:MTLSizeMake(light_count, 1, 1) threadsPerThreadgroup:MTLSizeMake(std::min<NSUInteger>(64u, light_count), 1, 1)];
            }
            ClusterPcHost cpc{std::max(cam.z_near, 0.05f), std::max(cam.z_far, 1.0f), light_count, light_count > 0u ? 1u : 0u};
            [ce setComputePipelineState:impl.pipe_light_cluster];
            [ce setBuffer:fb.ubo offset:0 atIndex:0]; [ce setBuffer:impl.light_view_buf offset:0 atIndex:1];
            [ce setBuffer:impl.cluster_grid_buf offset:0 atIndex:2]; [ce setBytes:&cpc length:sizeof(cpc) atIndex:3];
            [ce dispatchThreadgroups:MTLSizeMake(T1_CLUSTER_X, T1_CLUSTER_Y, T1_CLUSTER_Z) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
            [ce endEncoding];
        }

        // Pass 0D: 2-Level UI Tile Binning (Timed: kTsUiBin)
        if (ui_count > 0u) {
            id<MTLComputeCommandEncoder> ce = make_timed_ce(kTsUiBin, @"Pass0D_UiTileBin");
            const uint32_t tx = (impl.cfg.width + T1_UI_TILE_SIZE - 1u) / T1_UI_TILE_SIZE;
            const uint32_t ty = (impl.cfg.height + T1_UI_TILE_SIZE - 1u) / T1_UI_TILE_SIZE;
            UiBinPcHost upc{tx, ty, ui_count, 0u};
            [ce setComputePipelineState:impl.pipe_ui_bin];
            [ce setBuffer:fb.ui_cmds offset:0 atIndex:0]; [ce setBuffer:impl.ui_tile_buf offset:0 atIndex:1];
            [ce setBytes:&upc length:sizeof(upc) atIndex:2];
            [ce dispatchThreadgroups:MTLSizeMake((tx + 3u) / 4u, (ty + 3u) / 4u, 1) threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
            [ce endEncoding];
        }

        // Pass 1: 3-Cascade CSM Depth-Only Shadow Map (Standard Indirect Hardware Instancing)
        for (uint32_t c = 0u; c < T1_MAX_CSM_CASCADES; ++c) {
            const bool do_csm = rec.csm_enabled() && sun_int > 1e-6f && instance_count > 0u && mesh_count > 0u;
            MTLRenderPassDescriptor* rpd = [MTLRenderPassDescriptor renderPassDescriptor];
            rpd.depthAttachment.texture = impl.rt_csm_depth; rpd.depthAttachment.slice = c;
            rpd.depthAttachment.loadAction = MTLLoadActionClear; rpd.depthAttachment.clearDepth = 1.0; rpd.depthAttachment.storeAction = MTLStoreActionStore;
            if (do_csm) attach_rpd_vtx_ts(rpd, static_cast<TsPair>(static_cast<uint32_t>(kTsCsm0) + c));
            id<MTLRenderCommandEncoder> re = [cb renderCommandEncoderWithDescriptor:rpd];
            re.label = @"Pass1_CSMShadowIndirect";
            if (do_csm) {
                MTLViewport vp{0.0, 0.0, static_cast<double>(impl.cfg.csm_resolution), static_cast<double>(impl.cfg.csm_resolution), 0.0, 1.0};
                [re setViewport:vp];
                [re setRenderPipelineState:(impl.has_alpha_mask_mat ? impl.pipe_csm_c11_alphamask : impl.pipe_csm_c11)];
                [re setDepthStencilState:impl.dss_csm];
                [re setCullMode:MTLCullModeNone]; [re setFrontFacingWinding:MTLWindingCounterClockwise]; [re setDepthBias:1.25f slopeScale:1.75f clamp:0.0f];
                [re setVertexBuffer:impl.unified_vbo offset:0 atIndex:0]; [re setVertexBuffer:fb.ubo offset:0 atIndex:1];
                [re setVertexBuffer:impl.scene_xforms_buf offset:0 atIndex:2]; [re setVertexBuffer:impl.vis_shadow_indices_buf offset:0 atIndex:3];
                [re setVertexBytes:&c length:sizeof(uint32_t) atIndex:4];
                if (impl.has_alpha_mask_mat) {
                    if (!impl.mat_tex_res_list.empty()) {
                        [re useResources:impl.mat_tex_res_list.data() count:impl.mat_tex_res_list.size()
                                   usage:MTLResourceUsageRead stages:MTLRenderStageFragment];
                    }
                    [re setVertexBuffer:impl.scene_metas_buf offset:0 atIndex:5];
                    [re setFragmentBuffer:impl.material_buf offset:0 atIndex:2];
                    [re setFragmentBuffer:fb.bindless_tex_arg_buf offset:0 atIndex:4];
                }
                for (uint32_t m = 0u; m < mesh_count; ++m) {
                    [re drawIndexedPrimitives:MTLPrimitiveTypeTriangle indexType:MTLIndexTypeUInt32 indexBuffer:impl.unified_ibo
                            indexBufferOffset:0 indirectBuffer:impl.indirect_shadow_buf
                         indirectBufferOffset:static_cast<NSUInteger>(m) * sizeof(MtlIndirectDrawSlotHost)];
                }
            }
            [re endEncoding];
        }

        // Pass 1B: Unified Local Light Shadow Atlas (Single-Pass 2D Atlas for Point + Spot)
        if (active_local_views > 0u) {
            const uint32_t ls_res = std::max(impl.cfg.local_shadow_atlas_res, 512u);
            MTLRenderPassDescriptor* rpd = [MTLRenderPassDescriptor renderPassDescriptor];
            rpd.depthAttachment.texture     = impl.rt_local_shadow_atlas;
            rpd.depthAttachment.loadAction  = MTLLoadActionClear;
            rpd.depthAttachment.clearDepth  = 1.0;
            rpd.depthAttachment.storeAction = MTLStoreActionStore;
            if (instance_count > 0u && mesh_count > 0u) attach_rpd_vtx_ts(rpd, kTsLocalShadow);
            id<MTLRenderCommandEncoder> re = [cb renderCommandEncoderWithDescriptor:rpd];
            re.label = @"Pass1B_LocalShadowAtlas";
            if (instance_count > 0u && mesh_count > 0u) {
                MTLViewport vp{0.0, 0.0, static_cast<double>(ls_res), static_cast<double>(ls_res), 0.0, 1.0};
                [re setViewport:vp];
                [re setRenderPipelineState:(impl.has_alpha_mask_mat ? impl.pipe_local_shadow_c11_alphamask : impl.pipe_local_shadow_c11)];
                [re setDepthStencilState:impl.dss_csm];
                [re setCullMode:MTLCullModeNone]; [re setFrontFacingWinding:MTLWindingCounterClockwise]; [re setDepthBias:1.25f slopeScale:1.75f clamp:0.0f];
                [re setVertexBuffer:impl.unified_vbo offset:0 atIndex:0];
                [re setVertexBuffer:impl.scene_xforms_buf offset:0 atIndex:1];
                [re setVertexBuffer:fb.local_shadow_table offset:0 atIndex:2];
                [re setVertexBuffer:impl.local_shadow_pairs_buf offset:0 atIndex:3];
                if (impl.has_alpha_mask_mat) {
                    if (!impl.mat_tex_res_list.empty()) {
                        [re useResources:impl.mat_tex_res_list.data() count:impl.mat_tex_res_list.size()
                                   usage:MTLResourceUsageRead stages:MTLRenderStageFragment];
                    }
                    [re setVertexBuffer:impl.scene_metas_buf offset:0 atIndex:4];
                    [re setFragmentBuffer:impl.material_buf offset:0 atIndex:2];
                    [re setFragmentBuffer:fb.bindless_tex_arg_buf offset:0 atIndex:4];
                }
                for (uint32_t m = 0u; m < mesh_count; ++m) {
                    [re drawIndexedPrimitives:MTLPrimitiveTypeTriangle indexType:MTLIndexTypeUInt32 indexBuffer:impl.unified_ibo
                            indexBufferOffset:0 indirectBuffer:impl.local_indirect_buf
                         indirectBufferOffset:static_cast<NSUInteger>(m) * sizeof(MtlIndirectDrawSlotHost)];
                }
            }
            [re endEncoding];
        }

        // Pass 2: SINGLE TBDR Pass (Memoryless G-Buffer + Persistent Depth/ObjectID/Motion/Flags -> Tile-Memory Clustered Shade)
        uint32_t cpu_main_draws = 0u;
        {
            MTLRenderPassDescriptor* rpd = [MTLRenderPassDescriptor renderPassDescriptor];
            rpd.colorAttachments[0].texture = impl.rt_albedo_metal; rpd.colorAttachments[0].loadAction = MTLLoadActionClear; rpd.colorAttachments[0].clearColor = MTLClearColorMake(0,0,0,0); rpd.colorAttachments[0].storeAction = MTLStoreActionDontCare;
            rpd.colorAttachments[1].texture = impl.rt_normal_rough; rpd.colorAttachments[1].loadAction = MTLLoadActionClear; rpd.colorAttachments[1].clearColor = MTLClearColorMake(0,1,0,0.5); rpd.colorAttachments[1].storeAction = MTLStoreActionDontCare;
            rpd.colorAttachments[2].texture = impl.rt_emissive_ao;  rpd.colorAttachments[2].loadAction = MTLLoadActionClear; rpd.colorAttachments[2].clearColor = MTLClearColorMake(0,0,0,1); rpd.colorAttachments[2].storeAction = MTLStoreActionDontCare;
            rpd.colorAttachments[3].texture = impl.rt_object_id;    rpd.colorAttachments[3].loadAction = MTLLoadActionClear; rpd.colorAttachments[3].clearColor = MTLClearColorMake(0,0,0,0); rpd.colorAttachments[3].storeAction = MTLStoreActionStore;
            rpd.colorAttachments[4].texture = impl.rt_shadow_mask;  rpd.colorAttachments[4].loadAction = MTLLoadActionClear; rpd.colorAttachments[4].clearColor = MTLClearColorMake(0,0,0,0); rpd.colorAttachments[4].storeAction = MTLStoreActionStore;
            rpd.colorAttachments[5].texture = use_hdr_pipeline ? impl.rt_hdr_color : impl.rt_color_out;
            rpd.colorAttachments[5].loadAction = MTLLoadActionDontCare; rpd.colorAttachments[5].storeAction = MTLStoreActionStore;
            const bool store_octn = run_sscs || inspect_active || impl.store_world_normal_flag;
            rpd.colorAttachments[6].texture = store_octn ? impl.rt_octn_flags : impl.rt_octn_flags_memless;
            rpd.colorAttachments[6].loadAction = MTLLoadActionClear; rpd.colorAttachments[6].clearColor = MTLClearColorMake(0,0,0,0);
            rpd.colorAttachments[6].storeAction = store_octn ? MTLStoreActionStore : MTLStoreActionDontCare;
            rpd.colorAttachments[7].texture = run_taa ? impl.rt_motion_taa : impl.rt_motion_memless;
            rpd.colorAttachments[7].loadAction = MTLLoadActionClear; rpd.colorAttachments[7].clearColor = MTLClearColorMake(0,0,0,0);
            rpd.colorAttachments[7].storeAction = run_taa ? MTLStoreActionStore : MTLStoreActionDontCare;
            rpd.depthAttachment.texture = impl.rt_depth; rpd.depthAttachment.loadAction = MTLLoadActionClear; rpd.depthAttachment.clearDepth = 0.0; rpd.depthAttachment.storeAction = MTLStoreActionStore;
            attach_rpd_both_ts(rpd, kTsRaster, kTsShade);

            id<MTLRenderCommandEncoder> re = [cb renderCommandEncoderWithDescriptor:rpd];
            re.label = @"Pass2_SingleTBDR_MemorylessGBuf_ClusteredShade";
            MTLViewport vp{0.0, 0.0, static_cast<double>(impl.cfg.width), static_cast<double>(impl.cfg.height), 0.0, 1.0};
            [re setViewport:vp];
            [re setCullMode:(impl.has_double_sided_mat ? MTLCullModeNone : MTLCullModeBack)];
            [re setFrontFacingWinding:MTLWindingCounterClockwise];
            if (instance_count > 0u && mesh_count > 0u) {
                if (!impl.mat_tex_res_list.empty()) {
                    [re useResources:impl.mat_tex_res_list.data()
                               count:impl.mat_tex_res_list.size()
                               usage:MTLResourceUsageRead
                              stages:MTLRenderStageFragment];
                }
                const uint32_t cslot_mask = impl.active_custom_mat_slot_mask;
                id<MTLRenderPipelineState> base_pso = impl.get_or_create_raster_c11_pso(
                    impl.has_alpha_mask_mat, cslot_mask != 0u, use_hdr_pipeline,
                    impl.has_double_sided_mat, impl.has_surf_program_mat, impl.has_micro_detail_mat,
                    inspect_active);
                if (!base_pso) {
                    [re endEncoding];
                    return false;
                }
                [re setRenderPipelineState:base_pso];
                [re setDepthStencilState:impl.dss_revz_write];
                [re setVertexBuffer:impl.unified_vbo offset:0 atIndex:0]; [re setVertexBuffer:fb.ubo offset:0 atIndex:1];
                [re setVertexBuffer:impl.scene_xforms_buf offset:0 atIndex:2]; [re setVertexBuffer:impl.scene_metas_buf offset:0 atIndex:3];
                [re setVertexBuffer:impl.vis_main_indices_buf offset:0 atIndex:4];
                [re setVertexBuffer:impl.scene_prev_xforms_buf offset:0 atIndex:5];
                [re setVertexBuffer:impl.unified_prev_pos_buf offset:0 atIndex:6];
                [re setVertexBuffer:fb.mesh_table offset:0 atIndex:7];
                [re setVertexBuffer:fb.taa_ubo offset:0 atIndex:8];
                [re setFragmentBuffer:impl.material_buf offset:0 atIndex:2];
                if (cslot_mask != 0u) {
                    [re setFragmentBytes:&cslot_mask length:sizeof(uint32_t) atIndex:3];
                }
                [re setFragmentBuffer:fb.bindless_tex_arg_buf offset:0 atIndex:4];
                if (impl.has_surf_program_mat) {
                    [re setFragmentBuffer:impl.surf_program_buf offset:0 atIndex:5];
                }
                for (uint32_t m = 0u; m < mesh_count; ++m) {
                    [re drawIndexedPrimitives:MTLPrimitiveTypeTriangle indexType:MTLIndexTypeUInt32 indexBuffer:impl.unified_ibo
                            indexBufferOffset:0 indirectBuffer:impl.indirect_main_buf
                         indirectBufferOffset:static_cast<NSUInteger>(m) * sizeof(MtlIndirectDrawSlotHost)];
                    ++cpu_main_draws;
                }

                // Render registered opaque custom material shader slots (SurfacePbr / UnlitColor / CustomBsdf)
                if (cslot_mask != 0u) {
                    [re setFragmentBuffer:fb.ubo offset:0 atIndex:0];
                    [re setFragmentBuffer:fb.lights offset:0 atIndex:1];
                    [re setFragmentBuffer:impl.material_buf offset:0 atIndex:2];
                    [re setFragmentBuffer:impl.custom_mat_params_buf offset:0 atIndex:3];
                    [re setFragmentBuffer:fb.bindless_tex_arg_buf offset:0 atIndex:4];
                    [re setFragmentBuffer:impl.cluster_grid_buf offset:0 atIndex:5];
                    [re setFragmentBuffer:fb.local_shadow_table offset:0 atIndex:6];
                    [re setFragmentTexture:impl.rt_csm_depth atIndex:0];
                    [re setFragmentTexture:impl.rt_local_shadow_atlas atIndex:1];
                    for (uint32_t s = 1u; s <= T1_MAX_CUSTOM_MATERIAL_SLOTS; ++s) {
                        if ((cslot_mask & (1u << s)) == 0u) continue;
                        const auto& slot = impl.custom_mat_slots[s];
                        if (slot.blend_mode == T1BlendMode::AlphaBlend || slot.blend_mode == T1BlendMode::WeightedOit) continue;
                        id<MTLRenderPipelineState> cpso = use_hdr_pipeline ? slot.pso_hdr : slot.pso_ldr;
                        if (!cpso) continue;
                        [re setCullMode:(slot.double_sided ? MTLCullModeNone : MTLCullModeBack)];
                        [re setRenderPipelineState:cpso];
                        for (uint32_t m = 0u; m < mesh_count; ++m) {
                            [re drawIndexedPrimitives:MTLPrimitiveTypeTriangle indexType:MTLIndexTypeUInt32 indexBuffer:impl.unified_ibo
                                    indexBufferOffset:0 indirectBuffer:impl.indirect_main_buf
                                 indirectBufferOffset:static_cast<NSUInteger>(m) * sizeof(MtlIndirectDrawSlotHost)];
                        }
                    }
                }
            }
            [re setCullMode:MTLCullModeNone];
            id<MTLRenderPipelineState> shade_pso = use_hdr_pipeline
                ? (impl.has_aux_brdf_mat ? impl.pipe_shade_c11_hdr_aux : impl.pipe_shade_c11_hdr)
                : (impl.has_aux_brdf_mat ? impl.pipe_shade_c11_aux     : impl.pipe_shade_c11);
            [re setRenderPipelineState:shade_pso];
            [re setDepthStencilState:impl.dss_none];
            [re setFragmentBuffer:fb.ubo offset:0 atIndex:0]; [re setFragmentBuffer:fb.lights offset:0 atIndex:1];
            [re setFragmentBuffer:fb.diag_stats offset:0 atIndex:2]; [re setFragmentBuffer:impl.cluster_grid_buf offset:0 atIndex:3];
            [re setFragmentBuffer:fb.local_shadow_table offset:0 atIndex:4];
            [re setFragmentTexture:impl.rt_csm_depth atIndex:0];
            [re setFragmentTexture:impl.rt_local_shadow_atlas atIndex:1];
            [re drawPrimitives:MTLPrimitiveTypeTriangle vertexStart:0 vertexCount:3];

            if (!has_post_pass && !inspect_active && ui_count > 0u) {
                [re setRenderPipelineState:impl.pipe_ui_tbdr];
                [re setFragmentBuffer:fb.ubo offset:0 atIndex:0];
                [re setFragmentBuffer:fb.ui_cmds offset:0 atIndex:1];
                [re setFragmentBuffer:impl.ui_tile_buf offset:0 atIndex:2];
                [re setFragmentTextures:impl.ui_textures.data() withRange:NSMakeRange(0, T1_MAX_UI_TEXTURES)];
                [re drawPrimitives:MTLPrimitiveTypeTriangle vertexStart:0 vertexCount:3];
            }
            [re endEncoding];
        }

        // Pass 2A: Pre-Tonemap Linear-HDR Screen-Space Contact Shadows (uses G-Buffer world N & instance flags)
        if (run_sscs) {
            const uint32_t direct_tm = sscs_direct_tm ? 1u : 0u;
            id<MTLComputeCommandEncoder> ce = make_timed_ce(kTsSscs, @"Pass2A_LinearHDR_SSCS");
            [ce setComputePipelineState:impl.pipe_sscs_compute];
            [ce setBuffer:fb.ubo offset:0 atIndex:0];
            [ce setBytes:&direct_tm length:sizeof(uint32_t) atIndex:1];
            [ce setTexture:impl.rt_object_id atIndex:0];
            [ce setTexture:impl.rt_depth atIndex:1];
            [ce setTexture:impl.rt_hdr_color atIndex:2];
            [ce setTexture:impl.rt_shadow_mask atIndex:3];
            [ce setTexture:impl.rt_octn_flags atIndex:4];
            [ce setTexture:impl.rt_color_out atIndex:5];
            [ce dispatchThreadgroups:MTLSizeMake((impl.cfg.width + 7u) / 8u, (impl.cfg.height + 7u) / 8u, 1) threadsPerThreadgroup:MTLSizeMake(8, 8, 1)];
            [ce endEncoding];
        }

        // Pass 2B: Forward Translucent Pass (AlphaBlend back-to-front + WeightedOit order-independent)
        if (!alpha_blend_items.empty()) {
            MTLRenderPassDescriptor* rpd = [MTLRenderPassDescriptor renderPassDescriptor];
            rpd.colorAttachments[0].texture     = impl.rt_hdr_color;
            rpd.colorAttachments[0].loadAction  = MTLLoadActionLoad;
            rpd.colorAttachments[0].storeAction = MTLStoreActionStore;
            rpd.depthAttachment.texture         = impl.rt_depth;
            rpd.depthAttachment.loadAction      = MTLLoadActionLoad;
            rpd.depthAttachment.storeAction     = MTLStoreActionStore;
            attach_rpd_frag_ts(rpd, kTsTransAlpha);
            id<MTLRenderCommandEncoder> re = [cb renderCommandEncoderWithDescriptor:rpd];
            re.label = @"Pass2B_Translucent_AlphaBlend";
            MTLViewport vp{0.0, 0.0, static_cast<double>(impl.cfg.width), static_cast<double>(impl.cfg.height), 0.0, 1.0};
            [re setViewport:vp]; [re setCullMode:MTLCullModeNone]; [re setFrontFacingWinding:MTLWindingCounterClockwise];
            [re setDepthStencilState:impl.dss_revz_readonly];
            if (!impl.mat_tex_res_list.empty()) {
                [re useResources:impl.mat_tex_res_list.data() count:impl.mat_tex_res_list.size()
                           usage:MTLResourceUsageRead stages:MTLRenderStageFragment];
            }
            [re setVertexBuffer:impl.unified_vbo offset:0 atIndex:0];
            [re setVertexBuffer:fb.ubo offset:0 atIndex:1];
            [re setVertexBuffer:impl.scene_xforms_buf offset:0 atIndex:2];
            [re setVertexBuffer:impl.scene_metas_buf offset:0 atIndex:3];
            [re setFragmentBuffer:fb.ubo offset:0 atIndex:0];
            [re setFragmentBuffer:fb.lights offset:0 atIndex:1];
            [re setFragmentBuffer:impl.material_buf offset:0 atIndex:2];
            [re setFragmentBuffer:impl.custom_mat_params_buf offset:0 atIndex:3];
            [re setFragmentBuffer:fb.bindless_tex_arg_buf offset:0 atIndex:4];
            [re setFragmentBuffer:impl.cluster_grid_buf offset:0 atIndex:5];
            [re setFragmentBuffer:fb.local_shadow_table offset:0 atIndex:6];
            [re setFragmentBuffer:impl.surf_program_buf offset:0 atIndex:7];
            [re setFragmentTexture:impl.rt_csm_depth atIndex:0];
            [re setFragmentTexture:impl.rt_local_shadow_atlas atIndex:1];
            for (const auto& it : alpha_blend_items) {
                if (it.mesh_id >= impl.meshes.size()) continue;
                id<MTLRenderPipelineState> pso = impl.pipe_trans_alpha_pbr;
                if (it.cslot >= 1u && it.cslot <= T1_MAX_CUSTOM_MATERIAL_SLOTS &&
                    (impl.active_custom_mat_slot_mask & (1u << it.cslot)) != 0u &&
                    impl.custom_mat_slots[it.cslot].pso_trans_alpha != nil) {
                    pso = impl.custom_mat_slots[it.cslot].pso_trans_alpha;
                }
                const auto& ma = impl.meshes[it.mesh_id];
                [re setRenderPipelineState:pso];
                [re setVertexBytes:&it.slot length:sizeof(uint32_t) atIndex:4];
                [re drawIndexedPrimitives:MTLPrimitiveTypeTriangle
                               indexCount:ma.index_count
                                indexType:MTLIndexTypeUInt32
                              indexBuffer:impl.unified_ibo
                        indexBufferOffset:static_cast<NSUInteger>(ma.index_offset) * sizeof(uint32_t)
                            instanceCount:1
                               baseVertex:static_cast<NSInteger>(ma.vertex_offset)
                             baseInstance:0];
                ++cpu_main_draws;
            }
            [re endEncoding];
        }
        if (!wboit_items.empty()) {
            // 2B-ii: Accumulate into WBOIT accum (RGBA16F) + revealage (R16F)
            MTLRenderPassDescriptor* rpd = [MTLRenderPassDescriptor renderPassDescriptor];
            rpd.colorAttachments[0].texture     = impl.rt_wboit_accum;
            rpd.colorAttachments[0].loadAction  = MTLLoadActionClear;
            rpd.colorAttachments[0].clearColor  = MTLClearColorMake(0.0, 0.0, 0.0, 0.0);
            rpd.colorAttachments[0].storeAction = MTLStoreActionStore;
            rpd.colorAttachments[1].texture     = impl.rt_wboit_reveal;
            rpd.colorAttachments[1].loadAction  = MTLLoadActionClear;
            rpd.colorAttachments[1].clearColor  = MTLClearColorMake(1.0, 1.0, 1.0, 1.0);
            rpd.colorAttachments[1].storeAction = MTLStoreActionStore;
            rpd.depthAttachment.texture         = impl.rt_depth;
            rpd.depthAttachment.loadAction      = MTLLoadActionLoad;
            rpd.depthAttachment.storeAction     = MTLStoreActionStore;
            attach_rpd_frag_ts(rpd, kTsTransWboit);
            id<MTLRenderCommandEncoder> re = [cb renderCommandEncoderWithDescriptor:rpd];
            re.label = @"Pass2B_Translucent_WBOIT_Accum";
            MTLViewport vp{0.0, 0.0, static_cast<double>(impl.cfg.width), static_cast<double>(impl.cfg.height), 0.0, 1.0};
            [re setViewport:vp]; [re setCullMode:MTLCullModeNone]; [re setFrontFacingWinding:MTLWindingCounterClockwise];
            [re setDepthStencilState:impl.dss_revz_readonly];
            if (!impl.mat_tex_res_list.empty()) {
                [re useResources:impl.mat_tex_res_list.data() count:impl.mat_tex_res_list.size()
                           usage:MTLResourceUsageRead stages:MTLRenderStageFragment];
            }
            [re setVertexBuffer:impl.unified_vbo offset:0 atIndex:0];
            [re setVertexBuffer:fb.ubo offset:0 atIndex:1];
            [re setVertexBuffer:impl.scene_xforms_buf offset:0 atIndex:2];
            [re setVertexBuffer:impl.scene_metas_buf offset:0 atIndex:3];
            [re setFragmentBuffer:fb.ubo offset:0 atIndex:0];
            [re setFragmentBuffer:fb.lights offset:0 atIndex:1];
            [re setFragmentBuffer:impl.material_buf offset:0 atIndex:2];
            [re setFragmentBuffer:impl.custom_mat_params_buf offset:0 atIndex:3];
            [re setFragmentBuffer:fb.bindless_tex_arg_buf offset:0 atIndex:4];
            [re setFragmentBuffer:impl.cluster_grid_buf offset:0 atIndex:5];
            [re setFragmentBuffer:fb.local_shadow_table offset:0 atIndex:6];
            [re setFragmentBuffer:impl.surf_program_buf offset:0 atIndex:7];
            [re setFragmentTexture:impl.rt_csm_depth atIndex:0];
            [re setFragmentTexture:impl.rt_local_shadow_atlas atIndex:1];
            for (const auto& it : wboit_items) {
                if (it.mesh_id >= impl.meshes.size()) continue;
                id<MTLRenderPipelineState> pso = impl.pipe_trans_wboit_pbr;
                if (it.cslot >= 1u && it.cslot <= T1_MAX_CUSTOM_MATERIAL_SLOTS &&
                    (impl.active_custom_mat_slot_mask & (1u << it.cslot)) != 0u &&
                    impl.custom_mat_slots[it.cslot].pso_trans_wboit != nil) {
                    pso = impl.custom_mat_slots[it.cslot].pso_trans_wboit;
                }
                const auto& ma = impl.meshes[it.mesh_id];
                [re setRenderPipelineState:pso];
                [re setVertexBytes:&it.slot length:sizeof(uint32_t) atIndex:4];
                [re drawIndexedPrimitives:MTLPrimitiveTypeTriangle
                               indexCount:ma.index_count
                                indexType:MTLIndexTypeUInt32
                              indexBuffer:impl.unified_ibo
                        indexBufferOffset:static_cast<NSUInteger>(ma.index_offset) * sizeof(uint32_t)
                            instanceCount:1
                               baseVertex:static_cast<NSInteger>(ma.vertex_offset)
                             baseInstance:0];
                ++cpu_main_draws;
            }
            [re endEncoding];

            // 2B-iii: Composite WBOIT over HDR color
            MTLRenderPassDescriptor* rrpd = [MTLRenderPassDescriptor renderPassDescriptor];
            rrpd.colorAttachments[0].texture     = impl.rt_hdr_color;
            rrpd.colorAttachments[0].loadAction  = MTLLoadActionLoad;
            rrpd.colorAttachments[0].storeAction = MTLStoreActionStore;
            attach_rpd_frag_ts(rrpd, kTsWboitRes);
            id<MTLRenderCommandEncoder> rre = [cb renderCommandEncoderWithDescriptor:rrpd];
            rre.label = @"Pass2B_Translucent_WBOIT_Resolve";
            [rre setViewport:vp];
            [rre setRenderPipelineState:impl.pipe_wboit_resolve];
            [rre setFragmentTexture:impl.rt_wboit_accum atIndex:0];
            [rre setFragmentTexture:impl.rt_wboit_reveal atIndex:1];
            [rre drawPrimitives:MTLPrimitiveTypeTriangle vertexStart:0 vertexCount:3];
            [rre endEncoding];
        }

        // Pass 3A: TAA Resolve (Pre-Tonemap HDR, 8-phase Halton jitter + YCoCg clamp)
        id<MTLTexture> hdr_source = impl.rt_hdr_color;
        if (run_taa) {
            const uint32_t curr_idx = static_cast<uint32_t>(impl.taa_frame_idx & 1u);
            const uint32_t prev_idx = curr_idx ^ 1u;
            id<MTLTexture> curr_hist = impl.rt_taa_hist[curr_idx];
            id<MTLTexture> prev_hist = impl.rt_taa_hist[prev_idx];

            MTLRenderPassDescriptor* trpd = [MTLRenderPassDescriptor renderPassDescriptor];
            trpd.colorAttachments[0].texture     = curr_hist;
            trpd.colorAttachments[0].loadAction  = MTLLoadActionDontCare;
            trpd.colorAttachments[0].storeAction = MTLStoreActionStore;
            attach_rpd_frag_ts(trpd, kTsTaa);
            id<MTLRenderCommandEncoder> tre = [cb renderCommandEncoderWithDescriptor:trpd];
            tre.label = @"Pass3A_TAA_Resolve";
            MTLViewport vp{0.0, 0.0, static_cast<double>(impl.cfg.width), static_cast<double>(impl.cfg.height), 0.0, 1.0};
            [tre setViewport:vp];
            [tre setRenderPipelineState:impl.pipe_taa];
            [tre setFragmentBuffer:fb.taa_ubo offset:0 atIndex:0];
            [tre setFragmentTexture:impl.rt_hdr_color atIndex:0];
            [tre setFragmentTexture:prev_hist atIndex:1];
            [tre setFragmentTexture:impl.rt_depth atIndex:2];
            [tre setFragmentTexture:impl.rt_prev_depth atIndex:3];
            [tre setFragmentTexture:impl.rt_motion_taa atIndex:4];
            [tre drawPrimitives:MTLPrimitiveTypeTriangle vertexStart:0 vertexCount:3];
            [tre endEncoding];

            id<MTLBlitCommandEncoder> dblit = [cb blitCommandEncoder];
            dblit.label = @"Pass3A_CopyDepthToPrevDepth";
            [dblit copyFromTexture:impl.rt_depth sourceSlice:0 sourceLevel:0 sourceOrigin:MTLOriginMake(0, 0, 0)
                        sourceSize:MTLSizeMake(impl.cfg.width, impl.cfg.height, 1)
                         toTexture:impl.rt_prev_depth destinationSlice:0 destinationLevel:0 destinationOrigin:MTLOriginMake(0, 0, 0)];
            [dblit endEncoding];

            hdr_source = curr_hist;
            std::memcpy(impl.prev_unjit_vp, unjit_vp, sizeof(float) * 16);
            impl.taa_history_valid = true;
            ++impl.taa_frame_idx;
        } else {
            std::memcpy(impl.prev_unjit_vp, unjit_vp, sizeof(float) * 16);
        }

        auto encode_custom_fs_pass = [&](id<MTLTexture> src_color, TsPair ts_p) {
            MTLRenderPassDescriptor* frpd = [MTLRenderPassDescriptor renderPassDescriptor];
            frpd.colorAttachments[0].texture     = impl.rt_color_out;
            frpd.colorAttachments[0].loadAction  = MTLLoadActionDontCare;
            frpd.colorAttachments[0].storeAction = MTLStoreActionStore;
            attach_rpd_frag_ts(frpd, ts_p);
            id<MTLRenderCommandEncoder> fre = [cb renderCommandEncoderWithDescriptor:frpd];
            fre.label = @"Pass3_CustomFullscreenPost";
            MTLViewport vp{0.0, 0.0, static_cast<double>(impl.cfg.width), static_cast<double>(impl.cfg.height), 0.0, 1.0};
            [fre setViewport:vp];
            [fre setRenderPipelineState:impl.custom_fs_pso];
            [fre setFragmentBuffer:fb.ubo offset:0 atIndex:0];
            [fre setFragmentBuffer:impl.custom_fs_params_buf offset:0 atIndex:1];
            [fre setFragmentTexture:src_color atIndex:0];
            [fre setFragmentTexture:impl.rt_depth atIndex:1];
            if (impl.custom_fs_use_extended) {
                [fre setFragmentBuffer:fb.local_shadow_table offset:0 atIndex:2];
                [fre setFragmentBuffer:fb.lights offset:0 atIndex:3];
                [fre setFragmentTexture:impl.rt_local_shadow_atlas atIndex:2];
                [fre setFragmentTexture:impl.rt_csm_depth atIndex:3];
            }
            [fre drawPrimitives:MTLPrimitiveTypeTriangle vertexStart:0 vertexCount:3];
            [fre endEncoding];
        };

        // Pass 3B: HDR -> LDR Tonemap or PreTonemapHdr Custom Fullscreen
        if (has_custom_fs_hdr) {
            encode_custom_fs_pass(hdr_source, kTsTonemapFs);
        } else if (use_hdr_pipeline && !sscs_direct_tm) {
            MTLRenderPassDescriptor* mrpd = [MTLRenderPassDescriptor renderPassDescriptor];
            mrpd.colorAttachments[0].texture     = impl.rt_color_out;
            mrpd.colorAttachments[0].loadAction  = MTLLoadActionDontCare;
            mrpd.colorAttachments[0].storeAction = MTLStoreActionStore;
            attach_rpd_frag_ts(mrpd, kTsTonemapFs);
            id<MTLRenderCommandEncoder> mre = [cb renderCommandEncoderWithDescriptor:mrpd];
            mre.label = @"Pass3B_HdrTonemap";
            MTLViewport vp{0.0, 0.0, static_cast<double>(impl.cfg.width), static_cast<double>(impl.cfg.height), 0.0, 1.0};
            [mre setViewport:vp];
            [mre setRenderPipelineState:impl.pipe_hdr_tonemap];
            [mre setFragmentBuffer:fb.ubo offset:0 atIndex:0];
            [mre setFragmentTexture:hdr_source atIndex:0];
            [mre drawPrimitives:MTLPrimitiveTypeTriangle vertexStart:0 vertexCount:3];
            [mre endEncoding];
        }

        // Pass 3D: PostTonemapBeforeUi Custom Fullscreen
        if (has_custom_fs_ldr) {
            id<MTLBlitCommandEncoder> blit = [cb blitCommandEncoder];
            blit.label = @"Pass3D_CopyColorToPostScratch";
            [blit copyFromTexture:impl.rt_color_out sourceSlice:0 sourceLevel:0 sourceOrigin:MTLOriginMake(0, 0, 0)
                       sourceSize:MTLSizeMake(impl.cfg.width, impl.cfg.height, 1)
                        toTexture:impl.rt_post_scratch destinationSlice:0 destinationLevel:0 destinationOrigin:MTLOriginMake(0, 0, 0)];
            [blit endEncoding];
            encode_custom_fs_pass(impl.rt_post_scratch, kTsPostFsFxaa);
        }

        // Pass 3E: FXAA (Runs BEFORE 2D UI so text & HUD stay razor-sharp!)
        if (run_fxaa) {
            id<MTLBlitCommandEncoder> blit = [cb blitCommandEncoder];
            blit.label = @"Pass3E_CopyColorToFxaaScratch";
            [blit copyFromTexture:impl.rt_color_out sourceSlice:0 sourceLevel:0 sourceOrigin:MTLOriginMake(0, 0, 0)
                       sourceSize:MTLSizeMake(impl.cfg.width, impl.cfg.height, 1)
                        toTexture:impl.rt_post_scratch destinationSlice:0 destinationLevel:0 destinationOrigin:MTLOriginMake(0, 0, 0)];
            [blit endEncoding];

            MTLRenderPassDescriptor* xrpd = [MTLRenderPassDescriptor renderPassDescriptor];
            xrpd.colorAttachments[0].texture     = impl.rt_color_out;
            xrpd.colorAttachments[0].loadAction  = MTLLoadActionDontCare;
            xrpd.colorAttachments[0].storeAction = MTLStoreActionStore;
            if (!has_custom_fs_ldr) attach_rpd_frag_ts(xrpd, kTsPostFsFxaa);
            id<MTLRenderCommandEncoder> xre = [cb renderCommandEncoderWithDescriptor:xrpd];
            xre.label = @"Pass3E_FXAA";
            MTLViewport vp{0.0, 0.0, static_cast<double>(impl.cfg.width), static_cast<double>(impl.cfg.height), 0.0, 1.0};
            [xre setViewport:vp];
            [xre setRenderPipelineState:impl.pipe_fxaa];
            [xre setFragmentBuffer:fb.ubo offset:0 atIndex:0];
            [xre setFragmentTexture:impl.rt_post_scratch atIndex:0];
            [xre drawPrimitives:MTLPrimitiveTypeTriangle vertexStart:0 vertexCount:3];
            [xre endEncoding];
        }

        // Pass 4 (When any post/translucent/AA pass ran, or when InspectCapture is active): 2-Level 16x16 Tile-Binned UI Overlay Compute
        if ((has_post_pass || inspect_active) && ui_count > 0u) {
            id<MTLComputeCommandEncoder> ce = make_timed_ce(kTsUi, inspect_active ? @"Pass4_2LevelTiled_UI_Inspect" : @"Pass4_2LevelTiled_UI");
            [ce setComputePipelineState:(inspect_active ? impl.pipe_ui_overlay_inspect_c11 : impl.pipe_ui_overlay_c11)];
            [ce setBuffer:fb.ubo offset:0 atIndex:0]; [ce setBuffer:fb.ui_cmds offset:0 atIndex:1]; [ce setBuffer:impl.ui_tile_buf offset:0 atIndex:2];
            [ce setTextures:impl.ui_textures.data() withRange:NSMakeRange(0, T1_MAX_UI_TEXTURES)];
            [ce setTexture:impl.rt_color_out atIndex:16];
            if (inspect_active) {
                [ce setTexture:impl.rt_inspect_ui_id atIndex:17];
                [ce setTexture:impl.rt_inspect_ui_hits atIndex:18];
            }
            [ce dispatchThreadgroups:MTLSizeMake((impl.cfg.width + 7u) / 8u, (impl.cfg.height + 7u) / 8u, 1) threadsPerThreadgroup:MTLSizeMake(8, 8, 1)];
            [ce endEncoding];
        }

        // Pass 5A (WSI): Real CAMetalLayer nextDrawable + Present
        id<CAMetalDrawable> drawable = nil;
        if (present_wsi) {
            drawable = [impl.metal_layer nextDrawable];
            if (drawable == nil) {
                impl.async->wsi_null_drawables.fetch_add(1u, std::memory_order_relaxed);
                impl.async->wsi_frames_dropped.fetch_add(1u, std::memory_order_relaxed);
                dispatch_semaphore_signal(impl.in_flight_sem);
                return false;
            }
            MTLRenderPassDescriptor* prpd = [MTLRenderPassDescriptor renderPassDescriptor];
            prpd.colorAttachments[0].texture = drawable.texture;
            prpd.colorAttachments[0].loadAction = MTLLoadActionDontCare;
            prpd.colorAttachments[0].storeAction = MTLStoreActionStore;
            attach_rpd_frag_ts(prpd, kTsCopy);
            id<MTLRenderCommandEncoder> pre = [cb renderCommandEncoderWithDescriptor:prpd];
            pre.label = @"Pass5_PresentCAMetalLayer";
            [pre setRenderPipelineState:impl.pipe_present];
            [pre setFragmentTexture:impl.rt_color_out atIndex:0];
            [pre drawPrimitives:MTLPrimitiveTypeTriangle vertexStart:0 vertexCount:3];
            [pre endEncoding];
            [cb presentDrawable:drawable];
        } else if (request_readback) {
            impl.ensure_readback_buffers(impl.cfg.width, impl.cfg.height);
            if (inspect_active) impl.ensure_inspect_readback_buffers(impl.cfg.width, impl.cfg.height);
            const NSUInteger row_b = static_cast<NSUInteger>(impl.cfg.width) * 4u, img_b = row_b * impl.cfg.height;
            MTLBlitPassDescriptor* bpd = [MTLBlitPassDescriptor blitPassDescriptor];
            if (ts_ok) {
                bpd.sampleBufferAttachments[0].sampleBuffer              = fb.ts_buf;
                bpd.sampleBufferAttachments[0].startOfEncoderSampleIndex = static_cast<NSUInteger>(kTsCopy) * 2u;
                bpd.sampleBufferAttachments[0].endOfEncoderSampleIndex   = static_cast<NSUInteger>(kTsCopy) * 2u + 1u;
                ts_mask |= (1ULL << static_cast<uint32_t>(kTsCopy));
            }
            id<MTLBlitCommandEncoder> blit = [cb blitCommandEncoderWithDescriptor:bpd];
            blit.label = @"Pass5_ReadbackBlit";
            const MTLSize sz = MTLSizeMake(impl.cfg.width, impl.cfg.height, 1);
            const MTLOrigin org = MTLOriginMake(0, 0, 0);
            [blit copyFromTexture:impl.rt_color_out   sourceSlice:0 sourceLevel:0 sourceOrigin:org sourceSize:sz toBuffer:impl.rb_color       destinationOffset:0 destinationBytesPerRow:row_b destinationBytesPerImage:img_b];
            [blit copyFromTexture:impl.rt_object_id   sourceSlice:0 sourceLevel:0 sourceOrigin:org sourceSize:sz toBuffer:impl.rb_object_id   destinationOffset:0 destinationBytesPerRow:row_b destinationBytesPerImage:img_b];
            [blit copyFromTexture:impl.rt_depth       sourceSlice:0 sourceLevel:0 sourceOrigin:org sourceSize:sz toBuffer:impl.rb_depth       destinationOffset:0 destinationBytesPerRow:row_b destinationBytesPerImage:img_b];
            [blit copyFromTexture:impl.rt_shadow_mask sourceSlice:0 sourceLevel:0 sourceOrigin:org sourceSize:sz toBuffer:impl.rb_shadow_mask destinationOffset:0 destinationBytesPerRow:row_b destinationBytesPerImage:img_b];
            if (inspect_active) {
                [blit copyFromTexture:impl.rt_octn_flags sourceSlice:0 sourceLevel:0 sourceOrigin:org sourceSize:sz toBuffer:impl.rb_octn_flags destinationOffset:0 destinationBytesPerRow:row_b destinationBytesPerImage:img_b];
                if (ui_count > 0u) {
                    [blit copyFromTexture:impl.rt_inspect_ui_id   sourceSlice:0 sourceLevel:0 sourceOrigin:org sourceSize:sz toBuffer:impl.rb_inspect_ui_id   destinationOffset:0 destinationBytesPerRow:row_b destinationBytesPerImage:img_b];
                    [blit copyFromTexture:impl.rt_inspect_ui_hits sourceSlice:0 sourceLevel:0 sourceOrigin:org sourceSize:sz toBuffer:impl.rb_inspect_ui_hits destinationOffset:0 destinationBytesPerRow:row_b destinationBytesPerImage:img_b];
                }
            }
            [blit endEncoding];
        }

        fb.ts_active_mask = ts_mask;
        impl.async->frames_submitted.fetch_add(1u, std::memory_order_relaxed);
        impl.async->lifetime_frames_submitted.fetch_add(1u, std::memory_order_release);
        impl.async->last_cpu_draw_calls.store(cpu_main_draws, std::memory_order_relaxed);
        const uint32_t cur_if = impl.async->active_in_flight.fetch_add(1u, std::memory_order_relaxed) + 1u;
        uint32_t prev_max = impl.async->max_concurrent_in_flight.load(std::memory_order_relaxed);
        while (cur_if > prev_max && !impl.async->max_concurrent_in_flight.compare_exchange_weak(prev_max, cur_if, std::memory_order_relaxed)) {}

        auto async_ref = impl.async;
        auto* slot_ptr = impl.ring[ring_s].get();
        id<MTLBuffer> diag_buf = fb.diag_stats;
        id<MTLCounterSampleBuffer> cb_ts_buf = fb.ts_buf;
        const uint64_t cb_ts_mask = ts_mask;
        const bool cb_ts_ok = ts_ok;
        const double cb_ms_per_tick = impl.gpu_ms_per_tick;
        dispatch_semaphore_t sem = impl.in_flight_sem;
        const bool is_wsi = present_wsi;
        [cb addCompletedHandler:^(id<MTLCommandBuffer> completedCb) {
            const double gs = completedCb.GPUStartTime, ge = completedCb.GPUEndTime;
            const double gms = (ge > gs) ? ((ge - gs) * 1000.0) : 0.0;
            T1DiagStatsGpu d{};
            if (diag_buf) std::memcpy(&d, [diag_buf contents], sizeof(d));
            if (cb_ts_ok && cb_ts_buf != nil && cb_ts_mask != 0u && cb_ms_per_tick > 0.0) {
                NSData* resolved = [cb_ts_buf resolveCounterRange:NSMakeRange(0, kTsPairCount * 2u)];
                if (resolved && [resolved length] >= sizeof(MTLCounterResultTimestamp) * kTsPairCount * 2u) {
                    const auto* sm = static_cast<const MTLCounterResultTimestamp*>([resolved bytes]);
                    auto pms = [&](TsPair p) -> double {
                        if ((cb_ts_mask & (1ULL << static_cast<uint32_t>(p))) == 0u) return 0.0;
                        const uint64_t t0 = sm[static_cast<uint32_t>(p) * 2u + 0u].timestamp;
                        const uint64_t t1 = sm[static_cast<uint32_t>(p) * 2u + 1u].timestamp;
                        if (t0 == MTLCounterErrorValue || t1 == MTLCounterErrorValue || t1 <= t0) return 0.0;
                        return static_cast<double>(t1 - t0) * cb_ms_per_tick;
                    };
                    T1MetalPassTimings pt{};
                    pt.cull_ms        = pms(kTsCull);
                    pt.skin_ms        = pms(kTsSkin);
                    pt.cluster_ms     = pms(kTsCluster);
                    pt.ui_bin_ms      = pms(kTsUiBin);
                    pt.csm_ms         = pms(kTsCsm0) + pms(kTsCsm1) + pms(kTsCsm2) + pms(kTsLocalShadow);
                    pt.raster_ms      = pms(kTsRaster);
                    pt.shade_ms       = pms(kTsShade) + pms(kTsSscs);
                    pt.translucent_ms = pms(kTsTransAlpha) + pms(kTsTransWboit) + pms(kTsWboitRes);
                    pt.post_aa_ms     = pms(kTsTaa) + pms(kTsTonemapFs) + pms(kTsPostFsFxaa);
                    pt.ui_ms          = pms(kTsUi);
                    pt.copy_ms        = pms(kTsCopy);
                    if (gms > 0.0) {
                        const double sum = pt.cull_ms + pt.skin_ms + pt.cluster_ms + pt.ui_bin_ms +
                                           pt.csm_ms + pt.raster_ms + pt.shade_ms + pt.translucent_ms +
                                           pt.post_aa_ms + pt.ui_ms + pt.copy_ms;
                        if (sum > gms * 10.0) {
                            const double sc = gms / sum;
                            pt.cull_ms *= sc; pt.skin_ms *= sc; pt.cluster_ms *= sc; pt.ui_bin_ms *= sc;
                            pt.csm_ms *= sc; pt.raster_ms *= sc; pt.shade_ms *= sc; pt.translucent_ms *= sc;
                            pt.post_aa_ms *= sc; pt.ui_ms *= sc; pt.copy_ms *= sc;
                        }
                    }
                    std::lock_guard<std::mutex> lk(slot_ptr->pass_timings_mtx);
                    slot_ptr->last_pass_timings = pt;
                }
            }
            slot_ptr->last_completed_gpu_ms.store(gms, std::memory_order_relaxed);
            slot_ptr->last_completed_nan_inf.store(d.nan_inf_count, std::memory_order_relaxed);
            slot_ptr->has_completed.store(true, std::memory_order_release);
            if (d.nan_inf_count > 0u) async_ref->total_nan_inf_detected.fetch_add(d.nan_inf_count, std::memory_order_relaxed);
            {
                std::lock_guard<std::mutex> lk(async_ref->timing_mtx);
                async_ref->completed_gpu_ms.push_back(gms);
            }
            if (completedCb.status == MTLCommandBufferStatusError || completedCb.error != nil) {
                async_ref->validation_errors.fetch_add(1u, std::memory_order_relaxed);
            }
            if (is_wsi) {
                if (completedCb.status == MTLCommandBufferStatusCompleted) async_ref->wsi_frames_presented.fetch_add(1u, std::memory_order_relaxed);
                else async_ref->wsi_frames_dropped.fetch_add(1u, std::memory_order_relaxed);
            }
            async_ref->frames_completed.fetch_add(1u, std::memory_order_relaxed);
            async_ref->lifetime_frames_completed.fetch_add(1u, std::memory_order_release);
            async_ref->active_in_flight.fetch_sub(1u, std::memory_order_relaxed);
            dispatch_semaphore_signal(sem);
        }];

        [cb commit];
        const auto t_submit = std::chrono::steady_clock::now();
        out_stats.cpu_submit_ms      = pre_sem_ms + std::chrono::duration<double, std::milli>(t_submit - t_encode0).count();
        out_stats.draw_count         = cpu_main_draws;
        out_stats.draw_bucket_count  = cpu_main_draws;
        out_stats.triangle_count     = total_tris;
        out_stats.total_instances    = instance_count;
        out_stats.active_light_count = light_count;
        out_stats.ui_cmd_count       = ui_count;
        out_stats.readback_executed  = request_readback;
        out_stats.presented          = present_wsi;

        if (!request_readback) {
            out_stats.overflow_count = local_shadow_overflow +
                                       ledger.dropped_instance_cap +
                                       ledger.dropped_light_cap +
                                       ledger.dropped_ui_cap;
            out_stats.wall_ms = std::chrono::duration<double, std::milli>(t_submit - t_wall0).count();
            return true;
        }

        impl.async->sync_wait_count.fetch_add(1u, std::memory_order_relaxed);
        [cb waitUntilCompleted];
        impl.reclaim_deferred_resources_internal(false);
        const auto t_wall1 = std::chrono::steady_clock::now();
        if (cb.status != MTLCommandBufferStatusCompleted) return false;
        out_stats.total_gpu_ms = (cb.GPUEndTime > cb.GPUStartTime) ? ((cb.GPUEndTime - cb.GPUStartTime) * 1000.0) : 0.0;
        out_stats.wall_ms      = std::chrono::duration<double, std::milli>(t_wall1 - t_wall0).count();
        if (ts_ok) {
            const T1MetalPassTimings pt = impl.resolve_counter_timings(fb.ts_buf, ts_mask, out_stats.total_gpu_ms);
            apply_pass_timings(out_stats, pt);
        }

        T1DiagStatsGpu diag_res{};
        std::memcpy(&diag_res, [fb.diag_stats contents], sizeof(diag_res));
        out_stats.nan_inf_count  = diag_res.nan_inf_count;
        out_stats.overflow_count = diag_res.overflow_count + local_shadow_overflow +
                                   ledger.dropped_instance_cap +
                                   ledger.dropped_light_cap +
                                   ledger.dropped_ui_cap;

        AeGpuCullStats cs{};
        std::memcpy(&cs, [impl.cull_stats_buf contents], sizeof(cs));
        out_stats.visible_main_instances = cs.visible_main; out_stats.visible_shadow_instances = cs.visible_shadow;
        out_stats.total_skinned_actors = cs.total_skinned; out_stats.visible_skinned_actors = cs.visible_skinned;
        out_stats.skinned_actor_count = cs.visible_skinned;

        const size_t n_px = static_cast<size_t>(impl.cfg.width) * impl.cfg.height;
        const auto* c_ptr = static_cast<const uint8_t*>([impl.rb_color contents]);
        const auto* o_ptr = static_cast<const uint32_t*>([impl.rb_object_id contents]);
        const auto* d_ptr = static_cast<const float*>([impl.rb_depth contents]);
        const auto* s_ptr = static_cast<const float*>([impl.rb_shadow_mask contents]);
        std::vector<uint32_t> clean_oid(n_px, 0u);
        if (inspect_active) {
            if (rec.has_scene_delta() && accepted_draw_table_3d.empty()) {
                accepted_draw_table_3d.reserve(instance_count);
                for (uint32_t i = 0u; i < instance_count && i < impl.soa_metas_cache.size(); ++i) {
                    const auto& gm = impl.soa_metas_cache[i];
                    CausalDrawRecord cre{};
                    cre.pass_name   = "gbuffer_3d";
                    cre.draw_index  = i;
                    cre.object_id   = gm.object_id;
                    cre.entity_id   = gm.object_id;
                    cre.mesh_id     = gm.mesh_id;
                    cre.material_id = (gm.material_override != T1_INVALID_INDEX)
                        ? gm.material_override
                        : ((gm.mesh_id < impl.meshes.size()) ? impl.meshes[gm.mesh_id].default_mat_id : 0u);
                    accepted_draw_table_3d.push_back(std::move(cre));
                }
            }
            for (size_t p = 0u; p < n_px; ++p) {
                const uint32_t raw = o_ptr[p];
                if (raw != 0u) {
                    const uint32_t di = (raw & 0x7FFFFFFFu) - 1u;
                    clean_oid[p] = (di < accepted_draw_table_3d.size()) ? accepted_draw_table_3d[di].object_id : raw;
                }
            }
            out_inspect->active_tier   = QualityTier::T1;
            out_inspect->width         = impl.cfg.width;
            out_inspect->height        = impl.cfg.height;
            out_inspect->output_width  = impl.cfg.width;
            out_inspect->output_height = impl.cfg.height;
            out_inspect->ndc_y_up      = true;
            std::memcpy(out_inspect->inv_view_proj, unjit_inv_vp, sizeof(float) * 16);
            std::memcpy(out_inspect->cam_pos,       cam.position, sizeof(float) * 3);
            out_inspect->z_near = cam.z_near;
            out_inspect->z_far  = cam.z_far;
            out_inspect->rgb_rgba8.assign(c_ptr, c_ptr + n_px * 4u);
            out_inspect->scene_packed_id.assign(o_ptr, o_ptr + n_px);
            out_inspect->trans_packed_id.clear();
            out_inspect->depth_revz.assign(d_ptr, d_ptr + n_px);

            out_inspect->shadow_contact_rgba16f.resize(n_px * 4u);
            const uint16_t zero_f16 = f32_to_f16_bits(0.0f);
            const uint16_t one_f16  = f32_to_f16_bits(1.0f);
            for (size_t p = 0u; p < n_px; ++p) {
                const uint16_t sh_f16 = f32_to_f16_bits(s_ptr[p]);
                out_inspect->shadow_contact_rgba16f[p * 4u + 0u] = sh_f16;
                out_inspect->shadow_contact_rgba16f[p * 4u + 1u] = zero_f16;
                out_inspect->shadow_contact_rgba16f[p * 4u + 2u] = sh_f16;
                out_inspect->shadow_contact_rgba16f[p * 4u + 3u] = (o_ptr[p] != 0u) ? one_f16 : zero_f16;
            }

            const auto* oct_ptr = static_cast<const uint32_t*>([impl.rb_octn_flags contents]);
            out_inspect->normal_rough_rgba16f.resize(n_px * 4u);
            const uint16_t rough_half = f32_to_f16_bits(0.5f);
            for (size_t p = 0u; p < n_px; ++p) {
                float nrm[3] = {0.0f, 1.0f, 0.0f};
                if (o_ptr[p] != 0u) {
                    unpack_octn_cpu(oct_ptr[p], nrm);
                }
                out_inspect->normal_rough_rgba16f[p * 4u + 0u] = f32_to_f16_bits(nrm[0]);
                out_inspect->normal_rough_rgba16f[p * 4u + 1u] = f32_to_f16_bits(nrm[1]);
                out_inspect->normal_rough_rgba16f[p * 4u + 2u] = f32_to_f16_bits(nrm[2]);
                out_inspect->normal_rough_rgba16f[p * 4u + 3u] = rough_half;
            }

            out_inspect->overdraw_count.resize(n_px, 0u);
            if (ui_count > 0u) {
                const auto* ui_id_ptr   = static_cast<const uint32_t*>([impl.rb_inspect_ui_id contents]);
                const auto* ui_hits_ptr = static_cast<const uint32_t*>([impl.rb_inspect_ui_hits contents]);
                out_inspect->ui_packed_id.assign(ui_id_ptr, ui_id_ptr + n_px);
                for (size_t p = 0u; p < n_px; ++p) {
                    out_inspect->overdraw_count[p] = ((o_ptr[p] != 0u) ? 1u : 0u) + ui_hits_ptr[p];
                }
            } else {
                out_inspect->ui_packed_id.assign(n_px, 0u);
                for (size_t p = 0u; p < n_px; ++p) {
                    out_inspect->overdraw_count[p] = (o_ptr[p] != 0u) ? 1u : 0u;
                }
            }

            out_inspect->draw_table_3d = std::move(accepted_draw_table_3d);
            if (rec.ui_span() && rec.ui_span_count() > 0u) {
                out_inspect->draw_table_ui.clear();
                out_inspect->draw_table_ui.reserve(ui_count);
                for (uint32_t u = 0u; u < ui_count; ++u) {
                    CausalDrawRecord urec{};
                    urec.pass_name   = "ui_overlay";
                    urec.draw_index  = u;
                    urec.mesh_id     = T1_INVALID_INDEX;
                    urec.material_id = rec.ui_span()[u].texture_id;
                    urec.object_id   = u + 1u;
                    out_inspect->draw_table_ui.push_back(std::move(urec));
                }
            } else {
                out_inspect->draw_table_ui = rec.draw_table_ui();
                if (out_inspect->draw_table_ui.size() > ui_count) {
                    out_inspect->draw_table_ui.resize(ui_count);
                }
            }
            out_inspect->finalize_from_gpu_buffers();
        } else {
            clean_oid.assign(o_ptr, o_ptr + n_px);
        }
        if (impl.compute_sha256_on_readback) {
            out_stats.frame_sha256     = metal_sha256_hex(c_ptr, n_px * 4u);
            out_stats.object_id_sha256 = metal_sha256_hex(clean_oid.data(), n_px * sizeof(uint32_t));
            out_stats.depth_sha256     = metal_sha256_hex(d_ptr, n_px * sizeof(float));
        }
        if (out_readback) {
            out_readback->width = impl.cfg.width; out_readback->height = impl.cfg.height;
            out_readback->rgba8.assign(c_ptr, c_ptr + n_px * 4u);
            out_readback->object_id = std::move(clean_oid);
            out_readback->depth.assign(d_ptr, d_ptr + n_px);
            out_readback->shadow_mask.assign(s_ptr, s_ptr + n_px);
        }
        return true;
    }
}

bool T1MetalRenderer::readback_last_color_rgba8(std::vector<uint8_t>& out_rgba8, uint32_t& out_w, uint32_t& out_h) {
    @autoreleasepool {
        if (!impl_->initialized || !impl_->rt_color_out) return false;
        wait_idle();
        out_w = impl_->cfg.width;
        out_h = impl_->cfg.height;
        const NSUInteger row_b = static_cast<NSUInteger>(out_w) * 4u;
        const NSUInteger img_b = row_b * out_h;
        impl_->ensure_readback_buffers(out_w, out_h);
        id<MTLCommandBuffer> cb = [impl_->queue commandBuffer];
        id<MTLBlitCommandEncoder> blit = [cb blitCommandEncoder];
        [blit copyFromTexture:impl_->rt_color_out sourceSlice:0 sourceLevel:0
                 sourceOrigin:MTLOriginMake(0, 0, 0) sourceSize:MTLSizeMake(out_w, out_h, 1)
                     toBuffer:impl_->rb_color destinationOffset:0
         destinationBytesPerRow:row_b destinationBytesPerImage:img_b];
        [blit endEncoding];
        [cb commit];
        [cb waitUntilCompleted];
        if (cb.status != MTLCommandBufferStatusCompleted) return false;
        const auto* ptr = static_cast<const uint8_t*>([impl_->rb_color contents]);
        out_rgba8.assign(ptr, ptr + img_b);
        return true;
    }
}

void T1MetalRenderer::wait_idle() {
    if (!impl_ || !impl_->initialized || !impl_->queue) return;
    @autoreleasepool {
        if (impl_->in_flight_sem) {
            const uint32_t n = impl_->cfg.frames_in_flight;
            for (uint32_t i = 0u; i < n; ++i) dispatch_semaphore_wait(impl_->in_flight_sem, DISPATCH_TIME_FOREVER);
            for (uint32_t i = 0u; i < n; ++i) dispatch_semaphore_signal(impl_->in_flight_sem);
        }
        id<MTLCommandBuffer> cb = [impl_->queue commandBuffer];
        [cb commit];
        [cb waitUntilCompleted];
    }
}

T1MetalAsyncTelemetry T1MetalRenderer::async_telemetry() const {
    T1MetalAsyncTelemetry t{};
    if (!impl_) return t;
    t.frames_submitted         = impl_->async->frames_submitted.load(std::memory_order_relaxed);
    t.frames_completed         = impl_->async->frames_completed.load(std::memory_order_relaxed);
    t.sync_wait_count          = impl_->async->sync_wait_count.load(std::memory_order_relaxed);
    t.wsi_frames_presented     = impl_->async->wsi_frames_presented.load(std::memory_order_relaxed);
    t.wsi_null_drawables       = impl_->async->wsi_null_drawables.load(std::memory_order_relaxed);
    t.wsi_frames_dropped       = impl_->async->wsi_frames_dropped.load(std::memory_order_relaxed);
    t.total_nan_inf_detected   = impl_->async->total_nan_inf_detected.load(std::memory_order_relaxed);
    t.frames_in_flight_config  = impl_->cfg.frames_in_flight;
    t.max_concurrent_in_flight = impl_->async->max_concurrent_in_flight.load(std::memory_order_relaxed);
    t.last_cpu_draw_calls      = impl_->async->last_cpu_draw_calls.load(std::memory_order_relaxed);
    t.gpu_indirect_active      = impl_->initialized;
    t.single_tbdr_pass_active  = impl_->initialized && impl_->memoryless_active;
    t.clustered_lights_active  = impl_->initialized;
    t.ui_2level_binning_active = impl_->initialized;
    return t;
}

void T1MetalRenderer::reset_async_telemetry() {
    if (!impl_) return;
    impl_->async->frames_submitted.store(0u, std::memory_order_relaxed);
    impl_->async->frames_completed.store(0u, std::memory_order_relaxed);
    impl_->async->sync_wait_count.store(0u, std::memory_order_relaxed);
    impl_->async->wsi_frames_presented.store(0u, std::memory_order_relaxed);
    impl_->async->wsi_null_drawables.store(0u, std::memory_order_relaxed);
    impl_->async->wsi_frames_dropped.store(0u, std::memory_order_relaxed);
    impl_->async->total_nan_inf_detected.store(0u, std::memory_order_relaxed);
    impl_->async->max_concurrent_in_flight.store(0u, std::memory_order_relaxed);
    std::lock_guard<std::mutex> lk(impl_->async->timing_mtx);
    impl_->async->completed_gpu_ms.clear();
}

void T1MetalRenderer::drain_completed_gpu_times_ms(std::vector<double>& out_gpu_ms) {
    out_gpu_ms.clear();
    if (!impl_) return;
    std::lock_guard<std::mutex> lk(impl_->async->timing_mtx);
    out_gpu_ms.swap(impl_->async->completed_gpu_ms);
}

bool T1MetalRenderer::readback_skinned_vertices(uint32_t mesh_id, std::vector<ReifyVertex>& out_verts) {
    @autoreleasepool {
        if (!impl_->initialized || mesh_id >= impl_->meshes.size()) return false;
        const auto& ma = impl_->meshes[mesh_id];
        const uint64_t bytes = static_cast<uint64_t>(ma.vertex_count) * sizeof(ReifyVertex);
        id<MTLBuffer> tmp = [impl_->device newBufferWithLength:bytes options:MTLResourceStorageModeShared];
        id<MTLCommandBuffer> cb = [impl_->queue commandBuffer];
        id<MTLBlitCommandEncoder> blit = [cb blitCommandEncoder];
        [blit copyFromBuffer:impl_->unified_vbo
                sourceOffset:static_cast<uint64_t>(ma.vertex_offset) * sizeof(ReifyVertex)
                    toBuffer:tmp
           destinationOffset:0
                        size:bytes];
        [blit endEncoding];
        [cb commit];
        [cb waitUntilCompleted];
        if (cb.status != MTLCommandBufferStatusCompleted) return false;
        out_verts.resize(ma.vertex_count);
        std::memcpy(out_verts.data(), [tmp contents], bytes);
        return true;
    }
}

const T1MetalMeshAllocation& T1MetalRenderer::get_mesh(uint32_t mesh_id) const {
    return impl_->meshes.at(mesh_id);
}

uint32_t T1MetalRenderer::width() const noexcept { return impl_->cfg.width; }
uint32_t T1MetalRenderer::height() const noexcept { return impl_->cfg.height; }

T1MetalDeviceInfo T1MetalRenderer::device_info() const {
    T1MetalDeviceInfo info{};
    if (!impl_->initialized || !impl_->device) return info;
    info.device_name                       = [[impl_->device name] UTF8String];
    info.recommended_max_working_set_bytes = static_cast<uint64_t>([impl_->device recommendedMaxWorkingSetSize]);
    info.max_buffer_length                 = static_cast<uint64_t>([impl_->device maxBufferLength]);
    info.has_unified_memory                = ([impl_->device hasUnifiedMemory] == YES);
    info.supports_apple_gpu_family4        = ([impl_->device supportsFamily:MTLGPUFamilyApple4] == YES);
    if (@available(macOS 14.0, *)) {
        info.supports_apple_gpu_family9    = ([impl_->device supportsFamily:MTLGPUFamilyApple9] == YES);
    }
    info.memoryless_gbuffer_active         = impl_->memoryless_active;
    info.gpu_indirect_instancing_active    = impl_->initialized;
    const char* dbg = std::getenv("MTL_DEBUG_LAYER");
    info.mtl_debug_layer_env               = (dbg && dbg[0] == '1');
    info.validation_requested              = impl_->validation_requested_flag;
    info.validation_active                 = impl_->validation_active_flag;
    info.validation_error_count            = impl_->async->validation_errors.load(std::memory_order_relaxed);
    return info;
}

T1MetalMemoryBreakdown T1MetalRenderer::memory_breakdown() const {
    T1MetalMemoryBreakdown mb{};
    if (!impl_->initialized || !impl_->device) return mb;

    auto buf_sz = [](id<MTLBuffer> b) -> uint64_t { return b ? static_cast<uint64_t>([b allocatedSize]) : 0u; };
    auto tex_sz = [](id<MTLTexture> t) -> uint64_t { return t ? static_cast<uint64_t>([t allocatedSize]) : 0u; };

    mb.geometry_bytes = buf_sz(impl_->unified_vbo) + buf_sz(impl_->unified_prev_pos_buf) +
                        buf_sz(impl_->unified_ibo) + buf_sz(impl_->skin_bind_buf) +
                        buf_sz(impl_->morph_delta_buf) + buf_sz(impl_->material_buf) +
                        buf_sz(impl_->surf_program_buf) +
                        buf_sz(impl_->mesh_table_buf) + buf_sz(impl_->skin_slot_mesh_buf);

    mb.dynamic_frame_bytes = buf_sz(impl_->scene_xforms_buf) + buf_sz(impl_->scene_prev_xforms_buf) +
                             buf_sz(impl_->scene_metas_buf) +
                             buf_sz(impl_->vis_masks_buf) + buf_sz(impl_->mesh_buckets_buf) +
                             buf_sz(impl_->bucket_cursors_buf) + buf_sz(impl_->indirect_main_buf) +
                             buf_sz(impl_->indirect_shadow_buf) + buf_sz(impl_->vis_main_indices_buf) +
                             buf_sz(impl_->vis_shadow_indices_buf) + buf_sz(impl_->skin_slot_pose_buf) +
                             buf_sz(impl_->skin_jobs_buf) + buf_sz(impl_->cull_stats_buf) +
                             buf_sz(impl_->skin_dispatch_buf) + buf_sz(impl_->cluster_grid_buf) +
                             buf_sz(impl_->ui_tile_buf) + buf_sz(impl_->local_vis_masks_buf) +
                             buf_sz(impl_->local_mesh_buckets_buf) + buf_sz(impl_->local_cursors_buf) +
                             buf_sz(impl_->local_indirect_buf) + buf_sz(impl_->local_shadow_pairs_buf) +
                             buf_sz(impl_->custom_mat_params_buf) + buf_sz(impl_->custom_fs_params_buf) +
                             buf_sz(impl_->bindless_tex_arg_buf);
    for (const auto& r : impl_->ring) {
        mb.dynamic_frame_bytes += buf_sz(r->ubo) + buf_sz(r->cull_ubo) + buf_sz(r->lights) +
                                  buf_sz(r->curr_bones) + buf_sz(r->prev_bones) +
                                  buf_sz(r->ui_cmds) + buf_sz(r->diag_stats) +
                                  buf_sz(r->delta_indices) + buf_sz(r->delta_xforms) +
                                  buf_sz(r->delta_prev_xforms) + buf_sz(r->delta_metas) +
                                  buf_sz(r->local_shadow_table) + buf_sz(r->taa_ubo) +
                                  buf_sz(r->skin_morph_meta) + buf_sz(r->morph_weights) +
                                  buf_sz(r->mesh_table) + buf_sz(r->bindless_tex_arg_buf);
    }

    mb.readback_bytes = buf_sz(impl_->rb_color) + buf_sz(impl_->rb_object_id) +
                        buf_sz(impl_->rb_depth) + buf_sz(impl_->rb_shadow_mask) +
                        buf_sz(impl_->rb_octn_flags) + buf_sz(impl_->rb_inspect_ui_id) +
                        buf_sz(impl_->rb_inspect_ui_hits);
    mb.engine_buffers_bytes = mb.geometry_bytes + mb.dynamic_frame_bytes + mb.readback_bytes;

    mb.csm_shadow_bytes = tex_sz(impl_->rt_csm_depth) + tex_sz(impl_->rt_local_shadow_atlas);
    mb.targets_bytes    = tex_sz(impl_->rt_depth) + tex_sz(impl_->rt_object_id) +
                          tex_sz(impl_->rt_albedo_metal) + tex_sz(impl_->rt_normal_rough) +
                          tex_sz(impl_->rt_emissive_ao) + tex_sz(impl_->rt_color_out) +
                          tex_sz(impl_->rt_shadow_mask) + tex_sz(impl_->rt_octn_flags_memless) + tex_sz(impl_->rt_octn_flags) +
                          tex_sz(impl_->rt_inspect_ui_id) + tex_sz(impl_->rt_inspect_ui_hits) +
                          tex_sz(impl_->rt_motion_memless) + tex_sz(impl_->rt_motion_taa) +
                          tex_sz(impl_->rt_post_scratch) +
                          tex_sz(impl_->rt_hdr_color) + tex_sz(impl_->rt_wboit_accum) +
                          tex_sz(impl_->rt_wboit_reveal) + tex_sz(impl_->rt_taa_hist[0]) +
                          tex_sz(impl_->rt_taa_hist[1]) + tex_sz(impl_->rt_prev_depth);

    mb.textures_ui_bytes = tex_sz(impl_->default_white_tex);
    for (id<MTLTexture> t : impl_->mat_textures) if (t && t != impl_->default_white_tex) mb.textures_ui_bytes += tex_sz(t);
    for (id<MTLTexture> t : impl_->ui_textures)  if (t && t != impl_->default_white_tex) mb.textures_ui_bytes += tex_sz(t);
    mb.engine_textures_bytes = mb.csm_shadow_bytes + mb.targets_bytes + mb.textures_ui_bytes;

    for (id<MTLHeap> h : impl_->heaps) if (h) mb.engine_heaps_bytes += static_cast<uint64_t>([h allocatedSize]);
    mb.engine_total_bytes = mb.engine_buffers_bytes + mb.engine_textures_bytes + mb.engine_heaps_bytes;

    // 3x RGBA16F Memoryless G-Buffer saved DRAM = 24 bytes/pixel (allocatedSize == 0!)
    if (impl_->memoryless_active) {
        mb.memoryless_saved_bytes = static_cast<uint64_t>(impl_->cfg.width) * impl_->cfg.height * 24u;
    }

    mb.metal_device_current_allocated_bytes = static_cast<uint64_t>([impl_->device currentAllocatedSize]);
    query_process_memory(mb.process_rss_bytes, mb.process_phys_footprint_bytes);
    return mb;
}

} // namespace ae::gfx
