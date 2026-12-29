// engine/modules/gfx/shaders/t2_t3_common.glsl
// Shared GPU ABI & mathematical helpers for T2 (Meshlet + 2-Pass Hi-Z VisBuf) and
// T3 (Half-Res RQ Shadows + 1-Bounce SVGF GI + Halton Temporal Upscale + Translucent/Water + Froxel Volumetrics).
// Shares 100% of ReifyVertexGpu, T1PbrMaterial, T1FrameUbo, and t1_shade_brdf() from t1_common.glsl!

#include "t1_common.glsl"

const uint T1_MAT_FLAG_TRANSLUCENT = 1u << 3;
const uint T1_MAT_FLAG_WATER       = 1u << 4;

struct T2MeshletGpu {
    uint vertex_offset;
    uint tri_word_offset;
    uint vertex_count;
    uint tri_count;
    vec4 bound_sphere;   // local xyz, r
    vec4 cone_apex;      // local xyz, pad
    vec4 cone_axis_cut;  // local axis xyz, cutoff (>= 0.99 disables cone cull)
};

struct T2InstanceGpu {
    mat4  model;
    mat4  prev_model;
    vec4  bound_sphere;        // world xyz, r
    uint  object_id;
    uint  material_override;
    uint  flags;
    uint  vertex_offset;       // slice in unified_vbo_
    uint  prev_vertex_offset;  // slice in unified_prev_vbo_ (T1_INVALID_INDEX for static)
    uint  meshlet_offset;
    uint  meshlet_count;
    uint  global_meshlet_base;
    vec4  color_tint;
    float uniform_scale;
    uint  index_offset;
    uint  draw_index;
    uint  pad1;
};

struct T2TaskWorkItemGpu {
    uint instance_id;
    uint first_meshlet;
    uint meshlet_count;
    uint pad0;
};

struct T2Pass2CandidateGpu {
    uint instance_id;
    uint local_meshlet;
};

struct T2CullStatsGpu {
    uint visible_instances;
    uint task_workgroups;
    uint frustum_culled_meshlets;
    uint cone_culled_meshlets;
    uint hiz_pass1_occluded;
    uint hiz_pass2_disoccluded;
    uint hiz_final_culled;
    uint visible_meshlets;
    uint visible_triangles;
    uint pass2_candidate_count;
    uint nan_inf_count;
    uint overflow_count;
};

struct T2TierFrameUbo {
    mat4  prev_view;
    mat4  prev_proj;
    mat4  unjittered_vp;
    mat4  prev_unjittered_vp;
    vec4  frustum[6];
    vec4  jitter_ndc;    // xy = curr jitter ndc, zw = prev jitter ndc
    vec4  proj_params;   // x = z_near, y = z_far, z = p00, w = p11
    vec4  vol_params;    // x = vol_scattering, y = vol_anisotropy, z = vol_max_dist, w = gi_strength
    vec4  water_params;  // x = ior, y = wave_scale, z = wave_strength, w = sun_angular_rad
    vec4  water_absorb;  // rgb = absorption, w = sharpen_strength
    uvec4 hiz_dims;      // x = hiz_w, y = hiz_h, z = hiz_mips, w = frame_index
    uvec4 tier_flags;    // x = tier(1/2/3), y = enable_hiz, z = enable_cone, w = reset_temporal
    uvec4 out_dims;      // x = out_w, y = out_h, z = half_w, w = half_h
    uvec4 froxel_dims;   // x = 160, y = 90, z = 64, w = gi_rays
    vec4  vol_extra;     // x = height_falloff, y = turbulence, z = base_height, w = sun_volumetric
};

struct T3RtInstanceMetaGpu {
    uint vertex_offset;
    uint index_offset;
    uint material_override;
    uint flags;
    vec4 color_tint;
};

// =========================================================================
// Hi-Z & Frustum Culling Helpers (Reversed-Z Vulkan Y-down clip space)
// =========================================================================
bool t2_sphere_in_frustum(vec4 planes[6], vec3 center, float radius) {
    for (int i = 0; i < 6; ++i) {
        if (dot(planes[i].xyz, center) + planes[i].w < -radius) return false;
    }
    return true;
}

bool t2_project_sphere_revz(vec3 ws_center, float ws_radius, mat4 view_m, mat4 proj_m,
                            float zn, float p00, float p11,
                            out vec4 aabb_uv, out float z_sphere_near) {
    vec3 c = (view_m * vec4(ws_center, 1.0)).xyz;
    float cz = -c.z;
    if (cz - ws_radius <= zn) return false;

    vec2 cx = vec2(c.x, cz);
    float vx = sqrt(max(dot(cx, cx) - ws_radius * ws_radius, 0.0));
    vec2 minx = mat2(vx, ws_radius, -ws_radius, vx) * cx;
    vec2 maxx = mat2(vx, -ws_radius, ws_radius, vx) * cx;

    vec2 cy = vec2(-c.y, cz);
    float vy = sqrt(max(dot(cy, cy) - ws_radius * ws_radius, 0.0));
    vec2 miny = mat2(vy, ws_radius, -ws_radius, vy) * cy;
    vec2 maxy = mat2(vy, -ws_radius, ws_radius, vy) * cy;

    float ndc_minx = (minx.x / max(minx.y, 1e-6)) * p00;
    float ndc_maxx = (maxx.x / max(maxx.y, 1e-6)) * p00;
    float ndc_miny = (miny.x / max(miny.y, 1e-6)) * p11;
    float ndc_maxy = (maxy.x / max(maxy.y, 1e-6)) * p11;

    aabb_uv = clamp(vec4(ndc_minx, ndc_miny, ndc_maxx, ndc_maxy) * 0.5 + 0.5, 0.0, 1.0);

    float z_near_pt = cz - ws_radius;
    z_sphere_near = (proj_m[2][2] * (-z_near_pt) + proj_m[3][2]) / z_near_pt;
    return true;
}

bool t2_hiz_is_occluded(sampler2D hiz_tex, vec4 aabb_uv, float z_sphere_near,
                        uint hiz_w, uint hiz_h, uint hiz_mips) {
    float bw = (aabb_uv.z - aabb_uv.x) * float(hiz_w);
    float bh = (aabb_uv.w - aabb_uv.y) * float(hiz_h);
    int level = int(ceil(log2(max(max(bw, bh), 1.0))));
    level = clamp(level, 0, int(hiz_mips) - 1);

    ivec2 msz = max(ivec2(int(hiz_w) >> level, int(hiz_h) >> level), ivec2(1));
    ivec2 p0 = clamp(ivec2(floor(aabb_uv.xy * vec2(msz))), ivec2(0), msz - ivec2(1));
    ivec2 p1 = clamp(ivec2(floor(aabb_uv.zw * vec2(msz))), ivec2(0), msz - ivec2(1));

    float d00 = texelFetch(hiz_tex, ivec2(p0.x, p0.y), level).r;
    float d10 = texelFetch(hiz_tex, ivec2(p1.x, p0.y), level).r;
    float d01 = texelFetch(hiz_tex, ivec2(p0.x, p1.y), level).r;
    float d11 = texelFetch(hiz_tex, ivec2(p1.x, p1.y), level).r;
    float hiz_min = min(min(d00, d10), min(d01, d11));

    return (z_sphere_near < hiz_min - 1e-6);
}

// =========================================================================
// Deterministic Sampling & Reconstruction Helpers (Zero Non-Determinism)
// =========================================================================
uint t3_pcg(uint v) {
    uint state = v * 747796405u + 2891336453u;
    uint word  = ((state >> ((state >> 28u) + 4u)) ^ state) * 277803737u;
    return (word >> 22u) ^ word;
}

vec2 t3_pixel_shift(uvec2 px, uint salt) {
    uint h0 = t3_pcg(px.x * 1973u + px.y * 9277u + salt * 26699u);
    uint h1 = t3_pcg(h0 ^ 0x9E3779B9u);
    return vec2(float(h0 & 0x00FFFFFFu), float(h1 & 0x00FFFFFFu)) / 16777216.0;
}

vec2 t3_r2_sample(uint idx, vec2 shift) {
    // Low-discrepancy R2 quasirandom sequence (plastic constant)
    const vec2 alpha = vec2(0.7548776662466927, 0.5698402909980532);
    return fract(shift + alpha * float(idx + 1u));
}

void t3_build_onb(vec3 N, out vec3 T, out vec3 B) {
    vec3 up = (abs(N.y) < 0.92) ? vec3(0.0, 1.0, 0.0) : vec3(1.0, 0.0, 0.0);
    T = normalize(cross(up, N));
    B = cross(N, T);
}

vec3 t3_sample_cosine_hemisphere(vec3 N, float u1, float u2) {
    float r   = sqrt(clamp(u1, 0.0, 1.0));
    float phi = 2.0 * T1_PI * u2;
    float x   = r * cos(phi);
    float y   = r * sin(phi);
    float z   = sqrt(max(1.0 - u1, 0.0));
    vec3 T, B;
    t3_build_onb(N, T, B);
    return normalize(T * x + B * y + N * z);
}

vec3 t3_sample_cone(vec3 dir, float half_angle_rad, float u1, float u2) {
    float cos_max = cos(clamp(half_angle_rad, 0.001, 0.35));
    float cos_t   = mix(cos_max, 1.0, clamp(u1, 0.0, 1.0));
    float sin_t   = sqrt(max(1.0 - cos_t * cos_t, 0.0));
    float phi     = 2.0 * T1_PI * u2;
    vec3 T, B;
    t3_build_onb(dir, T, B);
    return normalize(T * (cos(phi) * sin_t) + B * (sin(phi) * sin_t) + dir * cos_t);
}

vec3 t3_reconstruct_world_pos(vec2 uv, float depth, mat4 inv_vp) {
    vec4 clip = vec4(uv * 2.0 - 1.0, depth, 1.0);
    vec4 wp   = inv_vp * clip;
    return wp.xyz / max(abs(wp.w), 1e-6) * sign(wp.w);
}

// =========================================================================
// Froxel Volumetric Depth Mapping & Henyey-Greenstein Phase
// =========================================================================
float t3_slice_to_z(float slice_f, float z_near, float z_max, float num_slices) {
    float t = clamp(slice_f / num_slices, 0.0, 1.0);
    return z_near * pow(max(z_max / max(z_near, 0.01), 1.01), t);
}

float t3_z_to_slice(float view_z, float z_near, float z_max) {
    float ratio = max(z_max / max(z_near, 0.01), 1.01);
    float zc    = clamp(view_z, z_near, z_max);
    return clamp(log(zc / max(z_near, 0.01)) / log(ratio), 0.0, 1.0);
}

float t3_hg_phase(float cos_theta, float g) {
    float g2 = g * g;
    float denom = max(1.0 + g2 - 2.0 * g * cos_theta, 1e-3);
    return (1.0 - g2) / (4.0 * T1_PI * pow(denom, 1.5));
}

// =========================================================================
// YCoCg & Perceptual Reinhard Tone Compression for Temporal Upscaling
// =========================================================================
vec3 t3_rgb_to_ycocg(vec3 c) {
    return vec3(
         0.25 * c.r + 0.5 * c.g + 0.25 * c.b,
         0.5  * c.r             - 0.5  * c.b,
        -0.25 * c.r + 0.5 * c.g - 0.25 * c.b
    );
}

vec3 t3_ycocg_to_rgb(vec3 c) {
    return max(vec3(
        c.x + c.y - c.z,
        c.x       + c.z,
        c.x - c.y - c.z
    ), vec3(0.0));
}

vec3 t3_tonemap_taa(vec3 c) {
    vec3 cc = max(c, vec3(0.0));
    float l = max(cc.r, max(cc.g, cc.b));
    return sqrt(cc / (1.0 + l));
}

vec3 t3_untonemap_taa(vec3 c) {
    vec3 sq = max(c, vec3(0.0)) * max(c, vec3(0.0));
    float l = max(sq.r, max(sq.g, sq.b));
    return sq / max(1.0 - l, 0.008);
}
