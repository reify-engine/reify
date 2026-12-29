// Shared GPU structs, Hi-Z sphere culling, data-driven PBR table, and ACES tonemap
// Exact ABI parity with include/ae/gfx/scene.hpp and include/ae/gfx/rhi_metal_abi.hpp

const float PI = 3.14159265359;
const uint  MAX_LIGHTS = 128u;
const uint  MAX_MATERIALS = 16u;

struct GpuPbrMaterial {
    vec4 base_color_roughness; // rgb base albedo, a = roughness
    vec4 secondary_color_mix;  // rgb secondary albedo, a = procedural mix
    vec4 pbr_params;           // x=metallic, y=clearcoat, z=bump_strength, w=pulse_hz
    vec4 emissive_color;       // rgb emissive radiance, a = noise_scale
};

struct GpuVertex {
    vec4 pos_u;   // xyz, u
    vec4 nrm_v;   // xyz, v
    vec4 tan_mat; // xyz, mat_id
};

struct GpuMeshlet {
    uint vertex_offset;
    uint tri_word_offset;
    uint vertex_count;
    uint tri_count;
    vec4 bound_sphere;  // local xyz, r
    vec4 cone_apex;     // local xyz, pad
    vec4 cone_axis_cut; // local axis xyz, cutoff
};

struct GpuInstance {
    mat4 model;
    vec4 bound_sphere; // world xyz, r
    uint meshlet_offset;
    uint meshlet_count;
    uint global_meshlet_base;
    uint material_override;
    uint archetype_id;
    float uniform_scale;
    uint flags;
    uint pad0;
};

struct GpuLight {
    vec4 pos_radius;
    vec4 color_intensity;
};

struct GpuFrameUbo {
    mat4 view;
    mat4 proj;
    mat4 view_proj;
    mat4 prev_view;
    mat4 prev_proj;
    mat4 inv_view_proj;
    vec4 frustum[6];
    vec4 cam_pos;   // xyz, time
    vec4 sun_dir;   // xyz, intensity
    vec4 sun_color; // rgb, ambient
    uint width;
    uint height;
    uint instance_count;
    uint light_count;
    uint hiz_width;
    uint hiz_height;
    uint hiz_mips;
    uint frame_index;
    uint enable_cone_cull;
    uint enable_hiz_cull;
    uint pass_index;
    uint debug_mode;
    float z_near;
    float z_far;
    float p00;
    float p11;
    vec4 sky_horizon;              // rgb, cloud_strength
    vec4 sky_zenith;               // rgb, disc_strength
    vec4 fog_color_density;        // rgb, fog_density
    vec4 rim_color_power;          // rgb, fresnel_power
    vec4 ambient_ground;           // rgb, pad
    vec4 ambient_sky;              // rgb, pad
    vec4 atmosphere_tint_exposure; // rgb tint, exposure
    GpuPbrMaterial materials[MAX_MATERIALS];
};

struct GpuCullStats {
    uint visible_instances;
    uint task_workgroups;
    uint frustum_culled_meshlets;
    uint cone_culled_meshlets;
    uint hiz_pass1_occluded;
    uint hiz_pass2_disoccluded;
    uint hiz_final_culled;
    uint visible_meshlets;
    uint visible_triangles;
    uint nan_inf_count;
    uint pass2_candidate_count;
    uint pad0;
};

struct GpuTaskWorkItem {
    uint instance_id;
    uint first_meshlet;
    uint meshlet_count;
    uint pad0;
};

struct GpuPass2Candidate {
    uint instance_id;
    uint local_meshlet;
};

bool sphere_in_frustum(vec4 planes[6], vec3 center, float radius) {
    for (int i = 0; i < 6; ++i) {
        if (dot(planes[i].xyz, center) + planes[i].w < -radius) return false;
    }
    return true;
}

bool project_sphere_revz(vec3 ws_center, float ws_radius, mat4 view_m, mat4 proj_m,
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

bool hiz_is_occluded(sampler2D hiz_tex, vec4 aabb_uv, float z_sphere_near,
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
// Procedural noise & data-driven PBR evaluator
// =========================================================================
float hash31(vec3 p) {
    p = fract(p * 0.1031);
    p += dot(p, p.yzx + 33.33);
    return fract((p.x + p.y) * p.z);
}

float vnoise(vec3 p) {
    vec3 i = floor(p);
    vec3 f = fract(p);
    f = f * f * (3.0 - 2.0 * f);
    float n000 = hash31(i + vec3(0,0,0));
    float n100 = hash31(i + vec3(1,0,0));
    float n010 = hash31(i + vec3(0,1,0));
    float n110 = hash31(i + vec3(1,1,0));
    float n001 = hash31(i + vec3(0,0,1));
    float n101 = hash31(i + vec3(1,0,1));
    float n011 = hash31(i + vec3(0,1,1));
    float n111 = hash31(i + vec3(1,1,1));
    return mix(
        mix(mix(n000, n100, f.x), mix(n010, n110, f.x), f.y),
        mix(mix(n001, n101, f.x), mix(n011, n111, f.x), f.y),
        f.z);
}

float fbm3(vec3 p) {
    float v = 0.0;
    float a = 0.5;
    for (int i = 0; i < 3; ++i) {
        v += a * vnoise(p);
        p = p * 2.03 + vec3(11.3, 7.1, 17.7);
        a *= 0.5;
    }
    return v;
}

struct SurfaceMaterial {
    vec3  albedo;
    float rough;
    float metal;
    float clearcoat;
    vec3  emissive;
    vec3  N;
};

SurfaceMaterial eval_material(vec3 wp, vec3 N_in, vec3 T_in, uint mat_id, GpuFrameUbo ubo) {
    vec3 N = normalize(N_in);
    vec3 T = normalize(T_in - N * dot(T_in, N));
    vec3 B = cross(N, T);

    GpuPbrMaterial pm = ubo.materials[min(mat_id, MAX_MATERIALS - 1u)];
    float nscale = max(pm.emissive_color.a, 0.25);
    float n1 = fbm3(wp * (0.45 * nscale));
    float n2 = fbm3(wp * (2.10 * nscale) + vec3(4.2, 1.7, 8.9));
    float micro = vnoise(wp * (9.5 * nscale));
    float blend = clamp(pm.secondary_color_mix.a, 0.0, 1.0);
    float detail = clamp(n1 * 0.55 + n2 * 0.45, 0.0, 1.0);

    SurfaceMaterial s;
    s.albedo = mix(pm.base_color_roughness.rgb, pm.secondary_color_mix.rgb, detail * blend);
    s.rough = clamp(pm.base_color_roughness.a + (micro - 0.5) * 0.14 * blend, 0.03, 0.98);
    s.metal = clamp(pm.pbr_params.x, 0.0, 1.0);
    s.clearcoat = clamp(pm.pbr_params.y, 0.0, 1.0);

    float pulse = (pm.pbr_params.w > 0.01)
        ? (0.84 + 0.16 * sin(ubo.cam_pos.w * pm.pbr_params.w + wp.y * 1.4))
        : 1.0;
    s.emissive = pm.emissive_color.rgb * pulse;

    float bump = pm.pbr_params.z * ((n2 - 0.5) * 0.65 + (micro - 0.5) * 0.35);
    s.N = normalize(N + T * bump + B * (bump * 0.75));
    return s;
}

float D_GGX(float NoH, float a) {
    float a2 = a * a;
    float d = (NoH * NoH) * (a2 - 1.0) + 1.0;
    return a2 / (PI * d * d + 1e-6);
}
float G_Smith(float NoV, float NoL, float rough) {
    float k = (rough + 1.0);
    k = (k * k) * 0.125;
    float g1 = NoV / (NoV * (1.0 - k) + k + 1e-5);
    float g2 = NoL / (NoL * (1.0 - k) + k + 1e-5);
    return g1 * g2;
}
vec3 F_Schlick(float VoH, vec3 F0) {
    return F0 + (1.0 - F0) * pow(clamp(1.0 - VoH, 0.0, 1.0), 5.0);
}

vec3 eval_brdf(vec3 N, vec3 V, vec3 L, vec3 albedo, float rough, float metal, float clearcoat) {
    float NoL = max(dot(N, L), 0.0);
    float NoV = max(dot(N, V), 1e-4);
    vec3 H = normalize(V + L);
    float NoH = max(dot(N, H), 0.0);
    float VoH = max(dot(V, H), 0.0);

    vec3 F0 = mix(vec3(0.04), albedo, metal);
    float a = max(rough * rough, 0.002);
    float D = D_GGX(NoH, a);
    float G = G_Smith(NoV, NoL, rough);
    vec3  F = F_Schlick(VoH, F0);

    vec3 spec = (D * G * F) / (4.0 * NoV * NoL + 1e-4);
    vec3 kD = (1.0 - F) * (1.0 - metal);
    vec3 diff = kD * albedo / PI;

    if (clearcoat > 0.01) {
        float Dc = D_GGX(NoH, 0.004);
        float Gc = G_Smith(NoV, NoL, 0.06);
        vec3  Fc = F_Schlick(VoH, vec3(0.02));
        spec += clearcoat * (Dc * Gc * Fc) / (4.0 * NoV * NoL + 1e-4);
    }
    return (diff + spec) * NoL;
}

vec3 eval_sky(vec3 dir, GpuFrameUbo ubo) {
    float h = clamp(dir.y, -0.2, 1.0);
    vec3 col = mix(ubo.sky_horizon.rgb, ubo.sky_zenith.rgb, pow(clamp(h, 0.0, 1.0), 0.55));
    if (dir.y > 0.01 && ubo.sky_horizon.a > 0.001) {
        vec2 cuv = dir.xz / (dir.y + 0.22) * 1.4;
        float cl = fbm3(vec3(cuv, ubo.cam_pos.w * 0.04));
        col += ubo.sky_horizon.rgb * ubo.sky_horizon.a * smoothstep(0.45, 0.85, cl) * smoothstep(0.01, 0.35, dir.y);
    }
    if (ubo.sky_zenith.a > 0.001) {
        vec3 key_dir = normalize(ubo.sun_dir.xyz);
        float md = dot(dir, key_dir);
        col += ubo.sun_color.rgb * ubo.sky_zenith.a * smoothstep(0.9965, 0.9990, md);
        col += ubo.sun_color.rgb * (0.18 * ubo.sky_zenith.a) * pow(max(md, 0.0), 32.0);
    }
    return col;
}

vec3 aces_tonemap(vec3 x) {
    const float a = 2.51, b = 0.03, c = 2.43, d = 0.59, e = 0.14;
    return clamp((x * (a * x + b)) / (x * (c * x + d) + e), 0.0, 1.0);
}

vec3 linear_to_srgb(vec3 c) {
    vec3 lo = c * 12.92;
    vec3 hi = 1.055 * pow(max(c, vec3(0.0)), vec3(1.0 / 2.4)) - 0.055;
    return mix(lo, hi, step(vec3(0.0031308), c));
}
