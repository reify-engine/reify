#pragma once
// ae::gfx — Engine-neutral 15M+ triangle multi-material complex-occlusion scene
// with both meshoptimizer high-density meshlets (110~124 tris/meshlet) and
// legacy W1B-style Morton meshlets (~62 tris/meshlet) for direct head-to-head benchmarking.

#include <cmath>
#include <cstdint>
#include <cstring>
#include <string>
#include <vector>

namespace ae::gfx {

struct Vec3 { float x = 0, y = 0, z = 0; };
struct Vec4 { float x = 0, y = 0, z = 0, w = 0; };
struct Mat4 { float m[16] = {}; };

inline Vec3 operator+(Vec3 a, Vec3 b) { return {a.x + b.x, a.y + b.y, a.z + b.z}; }
inline Vec3 operator-(Vec3 a, Vec3 b) { return {a.x - b.x, a.y - b.y, a.z - b.z}; }
inline Vec3 operator*(Vec3 a, float s) { return {a.x * s, a.y * s, a.z * s}; }
inline float dot3(Vec3 a, Vec3 b) { return a.x * b.x + a.y * b.y + a.z * b.z; }
inline Vec3 cross3(Vec3 a, Vec3 b) {
    return {a.y * b.z - a.z * b.y, a.z * b.x - a.x * b.z, a.x * b.y - a.y * b.x};
}
inline float len3(Vec3 a) { return std::sqrt(dot3(a, a)); }
inline Vec3 norm3(Vec3 a) {
    float l = len3(a);
    return l > 1e-8f ? a * (1.0f / l) : Vec3{0, 1, 0};
}

inline Mat4 mat4_identity() {
    Mat4 r{};
    r.m[0] = r.m[5] = r.m[10] = r.m[15] = 1.0f;
    return r;
}

inline Mat4 mat4_mul(const Mat4& a, const Mat4& b) {
    Mat4 r{};
    for (int c = 0; c < 4; ++c) {
        for (int row = 0; row < 4; ++row) {
            r.m[c * 4 + row] =
                a.m[0 * 4 + row] * b.m[c * 4 + 0] +
                a.m[1 * 4 + row] * b.m[c * 4 + 1] +
                a.m[2 * 4 + row] * b.m[c * 4 + 2] +
                a.m[3 * 4 + row] * b.m[c * 4 + 3];
        }
    }
    return r;
}

inline Mat4 mat4_trs(Vec3 pos, float yaw, float pitch, float scale) {
    float cy = std::cos(yaw), sy = std::sin(yaw);
    float cp = std::cos(pitch), sp = std::sin(pitch);
    Mat4 r{};
    r.m[0]  = cy * scale;       r.m[1]  = 0.0f;        r.m[2]  = -sy * scale;      r.m[3]  = 0.0f;
    r.m[4]  = sy * sp * scale;  r.m[5]  = cp * scale;  r.m[6]  = cy * sp * scale;  r.m[7]  = 0.0f;
    r.m[8]  = sy * cp * scale;  r.m[9]  = -sp * scale; r.m[10] = cy * cp * scale;  r.m[11] = 0.0f;
    r.m[12] = pos.x;            r.m[13] = pos.y;       r.m[14] = pos.z;            r.m[15] = 1.0f;
    return r;
}

inline Mat4 mat4_look_at(Vec3 eye, Vec3 target, Vec3 up) {
    Vec3 f = norm3(target - eye);
    Vec3 s = norm3(cross3(f, up));
    Vec3 u = cross3(s, f);
    Mat4 r = mat4_identity();
    r.m[0] = s.x;  r.m[4] = s.y;  r.m[8]  = s.z;  r.m[12] = -dot3(s, eye);
    r.m[1] = u.x;  r.m[5] = u.y;  r.m[9]  = u.z;  r.m[13] = -dot3(u, eye);
    r.m[2] = -f.x; r.m[6] = -f.y; r.m[10] = -f.z; r.m[14] =  dot3(f, eye);
    r.m[15] = 1.0f;
    return r;
}

// Reversed-Z Vulkan perspective: Y flipped, Z in [0, 1] with Near=1.0, Far=0.0
inline Mat4 mat4_perspective_vk_revz(float fov_y_rad, float aspect, float zn, float zf) {
    float f = 1.0f / std::tan(fov_y_rad * 0.5f);
    Mat4 r{};
    r.m[0]  = f / aspect;
    r.m[5]  = -f;
    r.m[10] = zn / (zf - zn);
    r.m[11] = -1.0f;
    r.m[14] = (zn * zf) / (zf - zn);
    return r;
}

// Extract 6 frustum planes for Reversed-Z Vulkan clip space (0 <= z <= w, near = z<=w, far = z>=0)
inline void extract_frustum_planes_revz(const Mat4& vp, float planes[6][4]) {
    auto row = [&](int r, float out[4]) {
        out[0] = vp.m[0 * 4 + r];
        out[1] = vp.m[1 * 4 + r];
        out[2] = vp.m[2 * 4 + r];
        out[3] = vp.m[3 * 4 + r];
    };
    float r0[4], r1[4], r2[4], r3[4];
    row(0, r0); row(1, r1); row(2, r2); row(3, r3);
    auto set_plane = [&](int idx, float a, float b, float c, float d) {
        float l = std::sqrt(a * a + b * b + c * c);
        float inv = l > 1e-8f ? (1.0f / l) : 1.0f;
        planes[idx][0] = a * inv;
        planes[idx][1] = b * inv;
        planes[idx][2] = c * inv;
        planes[idx][3] = d * inv;
    };
    set_plane(0, r3[0] + r0[0], r3[1] + r0[1], r3[2] + r0[2], r3[3] + r0[3]); // Left
    set_plane(1, r3[0] - r0[0], r3[1] - r0[1], r3[2] - r0[2], r3[3] - r0[3]); // Right
    set_plane(2, r3[0] + r1[0], r3[1] + r1[1], r3[2] + r1[2], r3[3] + r1[3]); // Bottom
    set_plane(3, r3[0] - r1[0], r3[1] - r1[1], r3[2] - r1[2], r3[3] - r1[3]); // Top
    set_plane(4, r3[0] - r2[0], r3[1] - r2[1], r3[2] - r2[2], r3[3] - r2[3]); // Near
    set_plane(5, r2[0],         r2[1],         r2[2],         r2[3]);         // Far
}

// =========================================================================
// Shared GPU structures (exact std140/std430 & Metal ABI parity)
// =========================================================================
static constexpr uint32_t MAX_MESHLET_VERTS_OPT = 128;
static constexpr uint32_t MAX_MESHLET_TRIS_OPT  = 124;
static constexpr uint32_t MAX_LIGHTS            = 128;
static constexpr uint32_t MAX_MATERIALS         = 16;

// Engine-neutral data-driven PBR material entry (std140/std430: 64 bytes)
struct alignas(16) GpuPbrMaterial {
    float base_color_roughness[4] = {0.22f, 0.23f, 0.25f, 0.55f}; // rgb base albedo, a = roughness
    float secondary_color_mix[4]  = {0.14f, 0.15f, 0.17f, 0.30f}; // rgb secondary albedo, a = procedural mix
    float pbr_params[4]           = {0.0f, 0.0f, 0.10f, 0.0f};    // x=metallic, y=clearcoat, z=bump_strength, w=pulse_hz
    float emissive_color[4]       = {0.0f, 0.0f, 0.0f, 1.0f};     // rgb emissive radiance, a = noise_scale
};
static_assert(sizeof(GpuPbrMaterial) == 64);

struct alignas(16) GpuVertex {
    float px, py, pz, u;
    float nx, ny, nz, v;
    float tx, ty, tz, mat_id;
};
static_assert(sizeof(GpuVertex) == 48);

struct alignas(16) GpuMeshlet {
    uint32_t vertex_offset;
    uint32_t tri_word_offset;
    uint32_t vertex_count;
    uint32_t tri_count;
    float    bound_sphere[4]; // local xyz, radius
    float    cone_apex[4];    // local xyz, pad
    float    cone_axis_cut[4];// local axis xyz, cutoff
};
static_assert(sizeof(GpuMeshlet) == 64);

struct alignas(16) GpuInstance {
    float    model[16];
    float    bound_sphere[4]; // world xyz, radius
    uint32_t meshlet_offset;
    uint32_t meshlet_count;
    uint32_t global_meshlet_base; // deterministic base ID for R32_UINT VisBuf (zero atomics!)
    uint32_t material_override;
    uint32_t archetype_id;
    float    uniform_scale;
    uint32_t flags;
    uint32_t pad0;
};
static_assert(sizeof(GpuInstance) == 112);

struct alignas(16) GpuLight {
    float pos_radius[4];      // xyz, radius
    float color_intensity[4]; // rgb, intensity
};
static_assert(sizeof(GpuLight) == 32);

struct alignas(16) GpuFrameUbo {
    float    view[16]          = {};
    float    proj[16]          = {};
    float    view_proj[16]     = {};
    float    prev_view[16]     = {};
    float    prev_proj[16]     = {};
    float    inv_view_proj[16] = {};
    float    frustum[6][4]     = {};
    float    cam_pos[4]        = {};  // xyz, time
    float    sun_dir[4]        = {};  // xyz, intensity
    float    sun_color[4]      = {};  // rgb, ambient
    uint32_t width             = 0;
    uint32_t height            = 0;
    uint32_t instance_count    = 0;
    uint32_t light_count       = 0;
    uint32_t hiz_width         = 0;
    uint32_t hiz_height        = 0;
    uint32_t hiz_mips          = 0;
    uint32_t frame_index       = 0;
    uint32_t enable_cone_cull  = 0;
    uint32_t enable_hiz_cull   = 0;
    uint32_t pass_index        = 0;   // 0 = Pass 1 (vs prev_hiz), 1 = Pass 2 (vs curr_hiz)
    uint32_t debug_mode        = 0;   // 0 = shaded, 1 = meshlet/hiz debug
    float    z_near            = 0.1f;
    float    z_far             = 1000.0f;
    float    p00               = 1.0f;
    float    p11               = 1.0f;
    // Data-driven scene atmosphere & post parameters
    float    sky_horizon[4]              = {0.10f, 0.12f, 0.16f, 0.10f}; // rgb, cloud_strength
    float    sky_zenith[4]               = {0.02f, 0.03f, 0.05f, 1.00f}; // rgb, disc_strength
    float    fog_color_density[4]        = {0.06f, 0.07f, 0.09f, 0.01f}; // rgb, fog_density
    float    rim_color_power[4]          = {0.18f, 0.18f, 0.20f, 4.00f}; // rgb, fresnel_power
    float    ambient_ground[4]           = {0.05f, 0.05f, 0.06f, 0.00f}; // rgb, pad
    float    ambient_sky[4]              = {0.12f, 0.14f, 0.18f, 0.00f}; // rgb, pad
    float    atmosphere_tint_exposure[4] = {1.00f, 1.00f, 1.00f, 1.15f}; // rgb tint, exposure
    GpuPbrMaterial materials[MAX_MATERIALS] = {
        // Slot 0: Glossy dielectric floor (clearcoat enabled)
        {{0.10f, 0.11f, 0.13f, 0.35f}, {0.06f, 0.07f, 0.09f, 0.40f}, {0.08f, 0.65f, 0.12f, 0.0f}, {0.00f, 0.00f, 0.00f, 1.0f}},
        // Slot 1: Matte architectural masonry
        {{0.19f, 0.20f, 0.22f, 0.62f}, {0.09f, 0.10f, 0.11f, 0.45f}, {0.04f, 0.00f, 0.18f, 0.0f}, {0.00f, 0.00f, 0.00f, 1.0f}},
        // Slot 2: Brushed dark metal
        {{0.18f, 0.20f, 0.24f, 0.26f}, {0.07f, 0.08f, 0.10f, 0.35f}, {0.92f, 0.00f, 0.08f, 0.0f}, {0.00f, 0.00f, 0.00f, 2.0f}},
        // Slot 3: Satin warm alloy
        {{0.64f, 0.50f, 0.24f, 0.30f}, {0.22f, 0.24f, 0.20f, 0.30f}, {0.88f, 0.00f, 0.09f, 0.0f}, {0.00f, 0.00f, 0.00f, 1.0f}},
        // Slot 4: Semi-matte organic wrap
        {{0.24f, 0.16f, 0.12f, 0.54f}, {0.10f, 0.06f, 0.05f, 0.40f}, {0.02f, 0.00f, 0.12f, 0.0f}, {0.00f, 0.00f, 0.00f, 1.5f}},
        // Slot 5: Rough matte woven textile
        {{0.28f, 0.10f, 0.10f, 0.82f}, {0.14f, 0.05f, 0.05f, 0.40f}, {0.00f, 0.00f, 0.14f, 0.0f}, {0.00f, 0.00f, 0.00f, 3.0f}},
        // Slot 6: Warm emissive beacon
        {{0.14f, 0.04f, 0.03f, 0.22f}, {0.14f, 0.04f, 0.03f, 0.00f}, {0.00f, 0.00f, 0.04f, 3.8f}, {4.20f, 0.50f, 0.12f, 1.0f}},
        // Slot 7: Cool emissive prism
        {{0.06f, 0.22f, 0.24f, 0.12f}, {0.04f, 0.16f, 0.18f, 0.35f}, {0.15f, 0.00f, 0.04f, 2.9f}, {0.20f, 2.20f, 2.10f, 1.0f}},
        // Slots 8..15: Neutral default PBR slots available for caller overrides
        {}, {}, {}, {}, {}, {}, {}, {}
    };
};

struct alignas(16) GpuCullStats {
    uint32_t visible_instances;
    uint32_t task_workgroups;
    uint32_t frustum_culled_meshlets;
    uint32_t cone_culled_meshlets;
    uint32_t hiz_pass1_occluded;
    uint32_t hiz_pass2_disoccluded;
    uint32_t hiz_final_culled;
    uint32_t visible_meshlets;
    uint32_t visible_triangles;
    uint32_t nan_inf_count;
    uint32_t pass2_candidate_count;
    uint32_t pad0;
};
static_assert(sizeof(GpuCullStats) == 48);

struct GpuTaskWorkItem {
    uint32_t instance_id;
    uint32_t first_meshlet;
    uint32_t meshlet_count;
    uint32_t pad0;
};
static_assert(sizeof(GpuTaskWorkItem) == 16);

struct GpuPass2Candidate {
    uint32_t instance_id;
    uint32_t local_meshlet;
};
static_assert(sizeof(GpuPass2Candidate) == 8);

struct GpuMeshletOwner {
    uint32_t instance_id;
    uint32_t meshlet_id;
};
static_assert(sizeof(GpuMeshletOwner) == 8);

struct ArchetypeInfo {
    uint32_t vertex_offset = 0;
    uint32_t vertex_count = 0;
    uint32_t index_offset = 0;
    uint32_t index_count = 0;
    uint32_t meshlet_offset_opt = 0;
    uint32_t meshlet_count_opt = 0;
    uint32_t meshlet_offset_w1b = 0;
    uint32_t meshlet_count_w1b = 0;
    float    local_sphere[4] = {};
};

struct MeshletBuildPack {
    std::vector<GpuMeshlet>      meshlets;
    std::vector<uint32_t>        meshlet_verts;
    std::vector<uint32_t>        meshlet_tris_packed;
    std::vector<GpuInstance>     instances;
    std::vector<GpuMeshletOwner> global_owners;
    uint64_t                     total_instanced_meshlets = 0;
    double                       avg_tris_per_meshlet = 0.0;
    double                       avg_verts_per_meshlet = 0.0;
    double                       build_ms = 0.0;
};

struct SceneData {
    std::vector<GpuVertex>     vertices;
    std::vector<uint32_t>      indices;
    std::vector<ArchetypeInfo> archetypes;

    // Two meshlet representations of the EXACT SAME 15M+ triangle scene:
    MeshletBuildPack pack_meshopt; // meshoptimizer high-density (115~124 tris/meshlet)
    MeshletBuildPack pack_w1b;     // W1B-style Morton packing (~62 tris/meshlet) for apples-to-apples comparison

    uint64_t unique_triangles = 0;
    uint64_t total_instanced_triangles = 0;
    uint32_t instance_count = 0;
};

struct LightBudgetCheck {
    bool        ok = true;
    uint32_t    requested = 0;
    uint32_t    max_allowed = MAX_LIGHTS;
    std::string error;
};

inline LightBudgetCheck validate_light_budget(uint32_t requested_lights) {
    if (requested_lights > MAX_LIGHTS) {
        return {false, requested_lights, MAX_LIGHTS,
                "Light count (" + std::to_string(requested_lights) +
                ") exceeds tiled 128-bit mask upper bound MAX_LIGHTS=" + std::to_string(MAX_LIGHTS)};
    }
    return {true, requested_lights, MAX_LIGHTS, ""};
}

SceneData build_deterministic_scene();
void      build_scene_lights(float t, std::vector<GpuLight>& lights);

} // namespace ae::gfx
