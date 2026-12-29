// engine/modules/gfx/shaders/t1_common.glsl
// Shared canonical T1 Non-Mesh-Shader Indexed Raster structs, data-driven PBR shade(),
// 3-Cascade CSM PCF, Screen-Space Contact Shadow, and ACES tonemap.
// Zero hardcoded game materials, zero game vocabulary.

const float T1_PI = 3.14159265359;
const uint  T1_INVALID_INDEX = 0xFFFFFFFFu;
const uint  T1_MORPH_ONLY_POSE = 0xFFFFFFFEu;
const uint  T1_MAX_SKIN_INFLUENCES = 8u;
const uint  T1_MAX_MORPH_TARGETS = 64u;
const uint  T1_MAX_LIGHTS = 2048u;
const uint  T1_LOCAL_SHADOW_MAX_VIEWS = 64u;
const uint  T1_LOCAL_SHADOW_MAX_LIGHTS = 64u;
const uint  T1_LIGHT_FLAG_NO_SHADOW = 1u << 0;
const uint  T1_LIGHT_FLAG_AREA_SHAPE_SHIFT = 1u;
const uint  T1_LIGHT_FLAG_AREA_SHAPE_MASK  = 3u << 1;
const uint  T1_MAX_TEXTURES = 16384u;
const uint  T1_MAX_UI_TEXTURES = 16u;
const uint  T1_CLUSTER_X = 16u;
const uint  T1_CLUSTER_Y = 9u;
const uint  T1_CLUSTER_Z = 24u;
const uint  T1_CLUSTER_COUNT = 3456u;
const uint  T1_CLUSTER_MAX_LIGHTS = 128u;
const uint  T1_UI_TILE_SIZE = 16u;
const uint  T1_UI_TILE_MAX_CMDS = 128u;

const uint T1_MAT_FLAG_DOUBLE_SIDED     = 1u << 0;
const uint T1_MAT_FLAG_ALPHA_MASK       = 1u << 1;
const uint T1_MAT_FLAG_MICRO_DETAIL     = 1u << 2;
const uint T1_MAT_FLAG_SURF_PROGRAM     = 1u << 5;
const uint T1_MAT_FLAG_GEO_VERTEX_ATTRS = 1u << 6;

const uint T1_INST_FLAG_CAST_SHADOW       = 1u << 0;
const uint T1_INST_FLAG_RECEIVE_SHADOW    = 1u << 1;
const uint T1_INST_FLAG_IS_ACTOR          = 1u << 2;
const uint T1_INST_FLAG_IS_TERRAIN        = 1u << 3;
const uint T1_INST_FLAG_TRANSLUCENT_SKIP  = 1u << 7;
const uint T1_INST_FLAG_EXACT_SKIN_BOUNDS = 1u << 8;

struct AeMat3x4Gpu {
    vec4 r0; // (m00, m01, m02, tx)
    vec4 r1; // (m10, m11, m12, ty)
    vec4 r2; // (m20, m21, m22, tz)
};

mat4 ae_mat3x4_to_mat4(AeMat3x4Gpu m) {
    return mat4(
        vec4(m.r0.x, m.r1.x, m.r2.x, 0.0),
        vec4(m.r0.y, m.r1.y, m.r2.y, 0.0),
        vec4(m.r0.z, m.r1.z, m.r2.z, 0.0),
        vec4(m.r0.w, m.r1.w, m.r2.w, 1.0)
    );
}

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

vec4 ae_unpack_tint(AeGpuInstanceMetaGpu meta) {
    return vec4(unpackHalf2x16(meta.tint_rg_f16), unpackHalf2x16(meta.tint_ba_f16));
}

struct AeGpuMeshDescGpu {
    vec4 bound_sphere;
    uint vertex_offset;
    uint vertex_count;
    uint index_offset;
    uint index_count;
    uint meshlet_offset;
    uint meshlet_count;
    uint is_skinned;
    uint skin_slot;
    uint bind_offset;
    uint prev_vertex_offset;
    uint bone_count;
    uint pad0;
};

struct AeGpuSkinJobGpu {
    uint bind_offset;
    uint out_vertex_offset;
    uint prev_vertex_offset;
    uint vertex_count;
    uint bone_offset;
    uint bone_count;
    uint global_vert_base;
    uint pad0;
};

struct AeGpuCullUboGpu {
    vec4 frustum[6];
    vec4 csm_frustum[3][6];
    uint instance_count;
    uint mesh_count;
    uint skin_mesh_count;
    uint max_global_meshlets;
    uint enable_csm;
    uint enable_char_shadows;
    uint total_bones_capacity;
    uint pad0;
};

struct AeGpuCullStatsGpu {
    uint visible_main;
    uint visible_shadow;
    uint total_skinned;
    uint visible_skinned;
    uint main_buckets;
    uint shadow_buckets;
    uint skin_job_count;
    uint skin_total_verts;
};

struct T2WgSummaryGpu {
    uint inst_count;
    uint item_count;
    uint ml_count;
    uint pad0;
};

bool ae_sphere_in_frustum(vec4 planes[6], vec3 center, float radius) {
    for (int i = 0; i < 6; ++i) {
        if (dot(planes[i].xyz, center) + planes[i].w < -radius) {
            return false;
        }
    }
    return true;
}

uint t1_cluster_slice_z(float view_z, vec4 z_params) {
    float z = clamp(view_z, z_params.x, z_params.y);
    float s = floor(log(z) * z_params.z + z_params.w);
    return uint(clamp(int(s), 0, int(T1_CLUSTER_Z) - 1));
}

uint t1_cluster_index(vec2 uv, float view_z, vec4 z_params) {
    uint cx = min(uint(max(uv.x, 0.0) * float(T1_CLUSTER_X)), T1_CLUSTER_X - 1u);
    uint cy = min(uint(max(uv.y, 0.0) * float(T1_CLUSTER_Y)), T1_CLUSTER_Y - 1u);
    uint cz = t1_cluster_slice_z(view_z, z_params);
    return (cz * T1_CLUSTER_Y + cy) * T1_CLUSTER_X + cx;
}

struct ReifyVertexGpu {
    vec4  pos_u;
    vec4  norm_v;
    vec4  tangent;
    uint  material_index;
    float rough_scale;
    float metal_scale;
    float ao;
};

struct T1PbrMaterial {
    vec4  base_color_factor;
    vec4  emissive_alpha;
    vec4  pbr_factors;     // x=metallic, y=roughness, z=normal_scale, w=occlusion_strength
    uvec4 tex_indices;     // x=albedo, y=normal, z=orm, w=emissive
    uint  flags;
    float detail_scale;
    float detail_strength;
    float clearcoat;
    uint  custom_shader_slot;
    uint  custom_tex_index;
    uint  blend_mode;
    uint  custom_pad;
    vec4  custom_params[4];
};

struct T1InstanceGpu {
    mat4 model;
    mat4 prev_model;
    uint object_id;
    uint material_override;
    uint flags;
    uint skin_slot;
    vec4 color_tint;
};

struct T1LightGpu {
    vec4  pos_radius;       // xyz = world pos, w = physical source radius (m)
    vec4  dir_range;        // xyz = direction, w = range (m)
    vec4  color_intensity;
    uint  light_type;
    float cos_inner;
    float cos_outer;
    uint  flags;            // bit 0 = no_shadow, bits 1..2 = area shape (0=Sphere,1=Disk,2=Tube,3=Rect)
    vec4  area_tangent_len; // xyz = unit tangent axis, w = tube length or rect width (m)
    vec4  area_dims;        // x = rect height (m), y = shadow_near_m, z = volumetric multiplier, w = reserved
};

struct T1LocalShadowViewGpu {
    mat4 view_proj;
    vec4 frustum[6];
    vec4 atlas_uv_rect;
    vec4 ndc_scale_bias;
    vec4 depth_params; // x=z_near, y=z_far, z=inv_atlas_res, w=tan_half_fov
};

struct T1LocalShadowLightGpu {
    vec4 pos_range;
    uint first_view;
    uint view_count;
    uint light_index;
    uint pad0;
};

uint t1_select_cube_face(vec3 d) {
    vec3 ad = abs(d);
    if (ad.x >= ad.y && ad.x >= ad.z) {
        return (d.x >= 0.0) ? 0u : 1u;
    } else if (ad.y >= ad.x && ad.y >= ad.z) {
        return (d.y >= 0.0) ? 2u : 3u;
    } else {
        return (d.z >= 0.0) ? 4u : 5u;
    }
}

struct T1FrameUbo {
    mat4  view;
    mat4  proj;
    mat4  view_proj;
    mat4  inv_view_proj;
    mat4  csm_vp[3];
    vec4  csm_splits;        // x=s0, y=s1, z=s2, w=bias
    vec4  cam_pos;           // xyz, time
    vec4  sun_dir;           // xyz (towards sun), intensity
    vec4  sun_color;         // rgb, ambient_intensity
    vec4  sky_horizon;       // rgb, cloud_strength
    vec4  sky_zenith;        // rgb, disc_strength
    vec4  fog_color_density; // rgb, fog_density
    vec4  ambient_ground;    // rgb, pad
    vec4  ambient_sky;       // rgb, pad
    vec4  post_params;       // x=exposure, y=sscs_len, z=sscs_thickness, w=sscs_strength
    uvec4 dims_counts;       // x=w, y=h, z=light_count, w=instance_count
    uvec4 flags_pad;         // x=enable_csm, y=enable_sscs, z=csm_res, w=ui_cmd_count
};

struct T1DiagStatsGpu {
    uint nan_inf_count;
    uint csm_shadowed_pixels;
    uint sscs_shadowed_pixels;
    uint overflow_count;
};

// Exact cofactor/adjugate-transpose 3x3 normal matrix for non-uniformly scaled & mirrored transforms.
mat3 t1_normal_mat3(mat3 m) {
    vec3 c0 = cross(m[1], m[2]);
    vec3 c1 = cross(m[2], m[0]);
    vec3 c2 = cross(m[0], m[1]);
    float det = dot(m[0], c0);
    if (abs(det) < 1e-12) return m;
    float s = (det < 0.0) ? -1.0 : 1.0;
    return mat3(c0 * s, c1 * s, c2 * s);
}

// Derive physical orthographic depth span (z_far - z_near in meters) directly from csm_vp.
float t1_csm_depth_span_m(mat4 csm_vp) {
    float z_scale = length(vec3(csm_vp[0][2], csm_vp[1][2], csm_vp[2][2]));
    return (z_scale > 1e-6) ? (1.0 / z_scale) : 160.0;
}

// Preserve default shadow receiving when flags == 0u; honor explicit T1_INST_FLAG_RECEIVE_SHADOW when flags != 0u.
bool t1_inst_receives_shadow(uint inst_flags) {
    return (inst_flags == 0u) || ((inst_flags & T1_INST_FLAG_RECEIVE_SHADOW) != 0u);
}

float t1_hash31(vec3 p) {
    p = fract(p * 0.1031);
    p += dot(p, p.yzx + 33.33);
    return fract((p.x + p.y) * p.z);
}

float t1_vnoise(vec3 p) {
    vec3 i = floor(p);
    vec3 f = fract(p);
    f = f * f * (3.0 - 2.0 * f);
    float n000 = t1_hash31(i + vec3(0, 0, 0));
    float n100 = t1_hash31(i + vec3(1, 0, 0));
    float n010 = t1_hash31(i + vec3(0, 1, 0));
    float n110 = t1_hash31(i + vec3(1, 1, 0));
    float n001 = t1_hash31(i + vec3(0, 0, 1));
    float n101 = t1_hash31(i + vec3(1, 0, 1));
    float n011 = t1_hash31(i + vec3(0, 1, 1));
    float n111 = t1_hash31(i + vec3(1, 1, 1));
    return mix(
        mix(mix(n000, n100, f.x), mix(n010, n110, f.x), f.y),
        mix(mix(n001, n101, f.x), mix(n011, n111, f.x), f.y),
        f.z);
}

float t1_fbm3(vec3 p) {
    float v = 0.0;
    float a = 0.5;
    for (int i = 0; i < 3; ++i) {
        v += a * t1_vnoise(p);
        p = p * 2.03 + vec3(11.3, 7.1, 17.7);
        a *= 0.5;
    }
    return v;
}

vec3 t1_srgb_to_linear(vec3 c) {
    vec3 lo = c / 12.92;
    vec3 hi = pow(max((c + 0.055) / 1.055, vec3(0.0)), vec3(2.4));
    return mix(lo, hi, step(vec3(0.04045), c));
}

vec3 t1_linear_to_srgb(vec3 c) {
    vec3 lo = c * 12.92;
    vec3 hi = 1.055 * pow(max(c, vec3(0.0)), vec3(1.0 / 2.4)) - 0.055;
    return mix(lo, hi, step(vec3(0.0031308), c));
}

vec3 t1_aces_tonemap(vec3 x) {
    const float a = 2.51, b = 0.03, c = 2.43, d = 0.59, e = 0.14;
    return clamp((x * (a * x + b)) / (x * (c * x + d) + e), 0.0, 1.0);
}

float t1_D_GGX(float NoH, float a) {
    float a2 = a * a;
    float d = (NoH * NoH) * (a2 - 1.0) + 1.0;
    return a2 / (T1_PI * d * d + 1e-6);
}

float t1_G_Smith(float NoV, float NoL, float rough) {
    float k = (rough + 1.0);
    k = (k * k) * 0.125;
    float g1 = NoV / (NoV * (1.0 - k) + k + 1e-5);
    float g2 = NoL / (NoL * (1.0 - k) + k + 1e-5);
    return g1 * g2;
}

vec3 t1_F_Schlick(float VoH, vec3 F0) {
    return F0 + (1.0 - F0) * pow(clamp(1.0 - VoH, 0.0, 1.0), 5.0);
}

// Unified data-driven PBR shade() equation shared identically by procedural meshes,
// 32-bone GPU-skinned characters, and external glTF 2.0 / GLB assets.
vec3 t1_shade_brdf(vec3 N, vec3 V, vec3 L, vec3 albedo, float rough, float metal, float clearcoat) {
    float NoL = max(dot(N, L), 0.0);
    if (NoL <= 0.0) return vec3(0.0);
    float NoV = max(dot(N, V), 1e-4);
    vec3 H = normalize(V + L);
    float NoH = max(dot(N, H), 0.0);
    float VoH = max(dot(V, H), 0.0);

    vec3 F0 = mix(vec3(0.04), albedo, metal);
    float a = max(rough * rough, 0.002);
    float D = t1_D_GGX(NoH, a);
    float G = t1_G_Smith(NoV, NoL, rough);
    vec3  F = t1_F_Schlick(VoH, F0);

    vec3 spec = (D * G * F) / (4.0 * NoV * NoL + 1e-4);
    vec3 kD = (1.0 - F) * (1.0 - metal);
    vec3 diff = kD * albedo / T1_PI;

    if (clearcoat > 0.01) {
        float Dc = t1_D_GGX(NoH, 0.004);
        float Gc = t1_G_Smith(NoV, NoL, 0.06);
        vec3  Fc = t1_F_Schlick(VoH, vec3(0.04));
        spec += clearcoat * (Dc * Gc * Fc) / (4.0 * NoV * NoL + 1e-4);
    }
    return (diff + spec) * NoL;
}

// Extended BRDF with Wrap-Diffuse + Backlit Thin-Translucency Subsurface Scattering (SSS)
vec3 t1_shade_brdf_sss(vec3 N, vec3 V, vec3 L, vec3 albedo, float rough, float metal,
                       float clearcoat, float sss) {
    vec3 direct = t1_shade_brdf(N, V, L, albedo, rough, metal, clearcoat);
    if (sss > 0.01) {
        float wrap = 0.55 * sss;
        float NoL_wrap = clamp((dot(N, L) + wrap) / ((1.0 + wrap) * (1.0 + wrap)), 0.0, 1.0);
        vec3  H_back   = normalize(L + N * 0.45);
        float VoH_back = pow(clamp(dot(V, -H_back), 0.0, 1.0), 3.0);
        direct += albedo * (NoL_wrap * 0.55 + VoH_back * 0.95) * sss * (1.0 - metal) / T1_PI;
    }
    return direct;
}

// Estevez & Kulla 2017 Charlie microfiber grazing sheen lobe (zero cost when sheen <= 0.01)
vec3 t1_eval_sheen(vec3 N, vec3 V, vec3 L, vec3 albedo, float sheen) {
    if (sheen <= 0.01) return vec3(0.0);
    float NoL = max(dot(N, L), 0.0);
    if (NoL <= 0.0) return vec3(0.0);
    vec3  H    = normalize(V + L);
    float NoH  = clamp(dot(N, H), 0.0, 1.0);
    float sin2 = max(1.0 - NoH * NoH, 0.0);
    const float inv_r = 2.2;
    float D_sheen = (2.0 + inv_r) * pow(sin2, inv_r * 0.5) / (2.0 * T1_PI);
    float NoV     = max(dot(N, V), 1e-4);
    float V_sheen = 1.0 / (4.0 * (NoL + NoV - NoL * NoV) + 1e-3);
    vec3 sheen_col = mix(vec3(1.0), albedo, 0.35);
    return sheen_col * (sheen * D_sheen * V_sheen * NoL);
}

// Bit-exact IEEE-754 float16 packing of (ao, clearcoat, sss, sheen, cast_shadow, receive_shadow, is_terrain, is_preshaded)
// into outEmissiveAo.a, freeing outObjectId to store the full lossless 32-bit object_id!
float t1_pack_emissive_ao_aux_ex(float ao, float clearcoat, float sss, float sheen,
                                 bool cast_shadow, bool receive_shadow, bool is_terrain,
                                 bool is_preshaded) {
    uint h;
    if (is_preshaded) {
        uint m = (cast_shadow ? 1u : 0u) | (receive_shadow ? 2u : 0u) | (is_terrain ? 4u : 0u);
        h = (1u << 15u) | (25u << 10u) | m;
    } else {
        uint ao4    = uint(clamp(round(clamp((ao - 0.05) / 0.95, 0.0, 1.0) * 15.0), 0.0, 15.0));
        uint cc3    = uint(clamp(round(clamp(clearcoat, 0.0, 1.0) * 7.0), 0.0, 7.0));
        uint sss3   = uint(clamp(round(clamp(sss, 0.0, 1.0) * 7.0), 0.0, 7.0));
        uint sheen2 = uint(clamp(round(clamp(sheen, 0.0, 1.0) * 3.0), 0.0, 3.0));
        uint e4     = (cast_shadow ? 8u : 0u) | (is_terrain ? 4u : 0u) | sheen2;
        uint exp5   = e4 + 5u; // [5..20], strictly normal finite IEEE-754 f16
        uint mant10 = (ao4 << 6u) | (cc3 << 3u) | sss3;
        h = ((receive_shadow ? 1u : 0u) << 15u) | (exp5 << 10u) | mant10;
    }
    return unpackHalf2x16(h).x;
}

void t1_unpack_emissive_ao_aux_ex(float rawA,
                                  out float ao, out float clearcoat, out float sss, out float sheen,
                                  out bool cast_shadow, out bool receive_shadow, out bool is_terrain,
                                  out bool is_preshaded) {
    uint h    = packHalf2x16(vec2(rawA, 0.0)) & 0xFFFFu;
    uint sign = (h >> 15u) & 1u;
    uint exp5 = (h >> 10u) & 0x1Fu;
    uint mant = h & 0x3FFu;
    if (sign == 1u && exp5 == 25u) {
        is_preshaded   = true;
        cast_shadow    = (mant & 1u) != 0u;
        receive_shadow = (mant & 2u) != 0u;
        is_terrain     = (mant & 4u) != 0u;
        ao             = 1.0;
        clearcoat      = 0.0;
        sss            = 0.0;
        sheen          = 0.0;
    } else if (exp5 >= 5u && exp5 <= 20u) {
        is_preshaded   = false;
        receive_shadow = (sign != 0u);
        uint e4        = exp5 - 5u;
        cast_shadow    = (e4 & 8u) != 0u;
        is_terrain     = (e4 & 4u) != 0u;
        sheen          = float(e4 & 3u) / 3.0;
        ao             = mix(0.05, 1.0, float((mant >> 6u) & 0xFu) / 15.0);
        clearcoat      = float((mant >> 3u) & 0x7u) / 7.0;
        sss            = float(mant & 0x7u) / 7.0;
    } else {
        is_preshaded   = false;
        cast_shadow    = false;
        receive_shadow = true;
        is_terrain     = false;
        ao             = clamp(rawA, 0.05, 1.0);
        clearcoat      = 0.0;
        sss            = 0.0;
        sheen          = 0.0;
    }
}

bool t1_unpack_cast_shadow(float rawA) {
    uint h    = packHalf2x16(vec2(rawA, 0.0)) & 0xFFFFu;
    uint sign = (h >> 15u) & 1u;
    uint exp5 = (h >> 10u) & 0x1Fu;
    uint mant = h & 0x3FFu;
    if (sign == 1u && exp5 == 25u) return (mant & 1u) != 0u;
    if (exp5 >= 5u && exp5 <= 20u) return (((exp5 - 5u) & 8u) != 0u);
    return false;
}

// Bit-exact float16 packing of (ao, clearcoat, sss) into outEmissiveAo.a:
//   - When clearcoat <= 0.001 && sss <= 0.001: stores raw ao in [0.05, 1.0] (100% legacy compatible!)
//   - Otherwise: packs 11-bit exact integer (ao4<<7 | cc4<<3 | sss3) into [-(2048.0) .. -1.0] (exact in IEEE-754 f16!)
float t1_pack_emissive_ao_aux(float ao, float clearcoat, float sss) {
    if (clearcoat <= 0.001 && sss <= 0.001) {
        return clamp(ao, 0.05, 1.0);
    }
    uint ao4  = uint(clamp(round(clamp((ao - 0.05) / 0.95, 0.0, 1.0) * 15.0), 0.0, 15.0));
    uint cc4  = uint(clamp(round(clamp(clearcoat, 0.0, 1.0) * 15.0), 0.0, 15.0));
    uint sss3 = uint(clamp(round(clamp(sss, 0.0, 1.0) * 7.0), 0.0, 7.0));
    uint packed = (ao4 << 7u) | (cc4 << 3u) | sss3;
    return -(float(packed) + 1.0);
}

void t1_unpack_emissive_ao_aux(float rawA, out float ao, out float clearcoat, out float sss) {
    if (rawA < 0.0) {
        uint packed = uint(clamp(round(-rawA - 1.0), 0.0, 2047.0));
        uint ao4  = (packed >> 7u) & 0xFu;
        uint cc4  = (packed >> 3u) & 0xFu;
        uint sss3 = packed & 0x7u;
        ao        = mix(0.05, 1.0, float(ao4) / 15.0);
        clearcoat = float(cc4) / 15.0;
        sss       = float(sss3) / 7.0;
    } else {
        ao        = clamp(rawA, 0.05, 1.0);
        clearcoat = 0.0;
        sss       = 0.0;
    }
}

// Deterministic golden-angle 16-tap Vogel disk LUT for PCSS blocker search & variable-penumbra PCF
const vec2 T1_VOGEL16[16] = vec2[16](
    vec2( 0.17677670,  0.00000000),
    vec2(-0.22577219,  0.20682582),
    vec2( 0.03455805, -0.39377118),
    vec2( 0.28457122,  0.37117276),
    vec2(-0.52222319, -0.09237393),
    vec2( 0.49469539, -0.31468471),
    vec2(-0.16546593,  0.61552500),
    vec2(-0.31556147, -0.60759440),
    vec2( 0.68464216,  0.25003022),
    vec2(-0.71225609,  0.29400896),
    vec2( 0.34335450, -0.73372862),
    vec2( 0.25373024,  0.80893199),
    vec2(-0.76474589, -0.44318588),
    vec2( 0.89713398, -0.19723239),
    vec2(-0.54750690,  0.77877223),
    vec2(-0.12648677, -0.97608970)
);

mat2 t1_rot2(float phi) {
    float c = cos(phi);
    float s = sin(phi);
    return mat2(c, s, -s, c);
}

vec2 t1_vogel_disk(uint i, uint count, float phi) {
    if (count == 16u) {
        return t1_rot2(phi) * T1_VOGEL16[i & 15u];
    }
    float r = sqrt((float(i) + 0.5) / float(count));
    float theta = float(i) * 2.39996323 + phi;
    return vec2(r * cos(theta), r * sin(theta));
}

// Convert standard [0,1] perspective depth (Near=0, Far=1) to physical view-space distance in meters
float t1_linearize_stdz(float z_ndc, float z_near, float z_far) {
    return (z_near * z_far) / max(z_far - z_ndc * (z_far - z_near), 1e-5);
}

// Smooth C1 physical range window: pow2(saturate(1 - pow4(d / range)))
float t1_range_window(float d, float range) {
    float ratio = d / max(range, 0.1);
    float r2    = ratio * ratio;
    float win   = clamp(1.0 - r2 * r2, 0.0, 1.0);
    return win * win;
}

// Physical local/area light geometric evaluation (Sphere / Disk / Tube / Rect):
// - Punctual (radius <= 0): true inverse-square 1 / max(d^2, 1e-4) * range_window
// - Finite sphere/area: Frostbite exact sphere irradiance 1 / max(d^2, max(r^2, 1e-4)) with C1 horizon wrap
// - Specular: Karis 2013 Most-Representative-Point (MRP) direction + energy-conserving roughness broadening
struct T1AreaEval {
    vec3  L_diff;
    vec3  L_spec;
    float d_center;
    float source_radius;
    float att;
    float NoL_diff;
    float spec_rough_a_prime;
    float spec_norm;
    bool  valid;
};

T1AreaEval t1_eval_area_light(T1LightGpu lg, vec3 wp, vec3 N, vec3 V, float rough) {
    T1AreaEval ev;
    ev.L_diff = vec3(0.0, 1.0, 0.0);
    ev.L_spec = vec3(0.0, 1.0, 0.0);
    ev.d_center = 1.0;
    ev.source_radius = 0.0;
    ev.att = 0.0;
    ev.NoL_diff = 0.0;
    ev.spec_rough_a_prime = max(rough * rough, 0.002);
    ev.spec_norm = 1.0;
    ev.valid = false;

    float range = max(lg.dir_range.w, 0.1);
    uint  shape = (lg.flags >> T1_LIGHT_FLAG_AREA_SHAPE_SHIFT) & 3u;
    float sr    = clamp(lg.pos_radius.w, 0.0, range * 0.45);
    vec3  R     = reflect(-V, N);

    vec3  to_l  = lg.pos_radius.xyz - wp;
    float d2    = dot(to_l, to_l);
    if (shape != 2u && shape != 3u && d2 >= range * range) {
        return ev;
    }
    float d = sqrt(max(d2, 1e-6));
    vec3  L = to_l / d;
    vec3  L_spec = L;
    float d_eff  = d;
    float sr_eff = sr;
    float emit_cos = 1.0;

    if (shape == 0u) {
        // Sphere area light (or punctual when sr <= 1e-4)
        if (sr > 1e-4) {
            vec3 c2r = dot(to_l, R) * R - to_l;
            float c2r_l = length(c2r);
            vec3 cp = to_l + c2r * clamp(sr / max(c2r_l, 1e-5), 0.0, 1.0);
            L_spec = normalize(cp);
        }
    } else if (shape == 1u) {
        // One-sided Disk area light
        vec3 ln = normalize(lg.dir_range.xyz);
        emit_cos = max(dot(-L, ln), 0.0);
        if (emit_cos <= 1e-5) return ev;
        if (sr > 1e-4) {
            float denom = dot(R, ln);
            vec3 cp = to_l;
            if (abs(denom) > 1e-4) {
                float t = dot(to_l, ln) / denom;
                if (t > 0.0) {
                    vec3 hit_off = (R * t) - to_l;
                    float hl = length(hit_off);
                    cp = to_l + hit_off * clamp(sr / max(hl, 1e-5), 0.0, 1.0);
                }
            }
            L_spec = normalize(cp);
        }
    } else if (shape == 2u) {
        // Tube (capsule segment) area light
        float half_len = 0.5 * max(lg.area_tangent_len.w, 0.0);
        vec3  axis     = normalize(lg.area_tangent_len.xyz);
        vec3  L0       = (lg.pos_radius.xyz - axis * half_len) - wp;
        vec3  L1       = (lg.pos_radius.xyz + axis * half_len) - wp;
        vec3  Ld       = L1 - L0;
        float ld2      = dot(Ld, Ld);
        float t_diff   = (ld2 > 1e-6) ? clamp(-dot(L0, Ld) / ld2, 0.0, 1.0) : 0.5;
        vec3  p_diff   = L0 + Ld * t_diff;
        d2             = dot(p_diff, p_diff);
        if (d2 >= range * range) return ev;
        d_eff          = sqrt(max(d2, 1e-6));
        L              = p_diff / d_eff;
        float rl0      = dot(R, L0);
        float rld      = dot(R, Ld);
        float t_spec   = clamp((rl0 * rld - dot(L0, Ld)) / max(ld2 - rld * rld, 1e-5), 0.0, 1.0);
        vec3  p_spec   = L0 + Ld * t_spec;
        if (sr > 1e-4) {
            vec3 c2r = dot(p_spec, R) * R - p_spec;
            p_spec += c2r * clamp(sr / max(length(c2r), 1e-5), 0.0, 1.0);
        }
        L_spec = normalize(p_spec);
        sr_eff = max(sr, min(half_len * 0.35, range * 0.25));
    } else {
        // One-sided Rectangular panel area light
        vec3  ln = normalize(lg.dir_range.xyz);
        vec3  rt_raw = lg.area_tangent_len.xyz - ln * dot(lg.area_tangent_len.xyz, ln);
        float rt_l = length(rt_raw);
        vec3  lt = (rt_l > 1e-5) ? (rt_raw / rt_l) : normalize(cross(abs(ln.y) < 0.9 ? vec3(0, 1, 0) : vec3(1, 0, 0), ln));
        vec3  lb = cross(ln, lt);
        float hw = 0.5 * max(lg.area_tangent_len.w, 0.0);
        float hh = 0.5 * max(lg.area_dims.x, 0.0);
        // Closest point on rectangle to wp for diffuse
        vec3  rel_d = wp - lg.pos_radius.xyz;
        vec3  cp_d  = lg.pos_radius.xyz + lt * clamp(dot(rel_d, lt), -hw, hw) + lb * clamp(dot(rel_d, lb), -hh, hh);
        vec3  to_d  = cp_d - wp;
        d2          = dot(to_d, to_d);
        if (d2 >= range * range) return ev;
        d_eff       = sqrt(max(d2, 1e-6));
        L           = to_d / d_eff;
        emit_cos    = max(dot(-L, ln), 0.0);
        if (emit_cos <= 1e-5) return ev;
        // Reflection ray intersection with rect plane for MRP specular
        float denom = dot(R, ln);
        vec3  cp_s  = to_d;
        if (abs(denom) > 1e-4) {
            float t = dot(to_l, ln) / denom;
            if (t > 0.0) {
                vec3 hit_rel = (wp + R * t) - lg.pos_radius.xyz;
                vec3 clamped = lg.pos_radius.xyz + lt * clamp(dot(hit_rel, lt), -hw, hw) + lb * clamp(dot(hit_rel, lb), -hh, hh);
                cp_s = clamped - wp;
            }
        }
        L_spec = normalize(cp_s);
        sr_eff = max(sr, 0.5 * sqrt(hw * hw + hh * hh));
    }

    float win = t1_range_window(d_eff, range);
    if (win <= 1e-6) return ev;
    float att = (win * emit_cos) / max(d_eff * d_eff, max(sr * sr, 1e-4));

    if (lg.light_type == 2u) {
        vec3 L_spot = (shape == 0u) ? L : normalize(to_l);
        float cd = dot(-L_spot, normalize(lg.dir_range.xyz));
        float spot = clamp((cd - lg.cos_outer) / max(lg.cos_inner - lg.cos_outer, 1e-4), 0.0, 1.0);
        att *= spot * spot;
    }
    if (att <= 1e-6) return ev;

    // Horizon-wrapped area diffuse (exact Frostbite sphere illuminance above horizon, C1 wrap across terminator)
    float NoL_raw = dot(N, L);
    float NoL_diff = max(NoL_raw, 0.0);
    if (sr_eff > 1e-4) {
        float sin_sigma = clamp(sr_eff / max(d_eff, sr_eff), 0.0, 0.999);
        if (NoL_raw < sin_sigma) {
            float wt = clamp((NoL_raw + sin_sigma) / (2.0 * sin_sigma), 0.0, 1.0);
            NoL_diff = sin_sigma * wt * wt;
        }
    }

    float a_orig  = max(rough * rough, 0.002);
    float a_prime = (sr_eff > 1e-4) ? clamp(a_orig + sr_eff / (2.0 * max(d_eff, sr_eff + 1e-3)), a_orig, 1.0) : a_orig;
    float snorm   = a_orig / a_prime;
    snorm         = snorm * snorm;

    ev.L_diff = L;
    ev.L_spec = L_spec;
    ev.d_center = d;
    ev.source_radius = sr_eff;
    ev.att = att;
    ev.NoL_diff = NoL_diff;
    ev.spec_rough_a_prime = a_prime;
    ev.spec_norm = snorm;
    ev.valid = true;
    return ev;
}

vec3 t1_shade_area_brdf_sss(vec3 N, vec3 V, T1AreaEval ev, vec3 albedo, float rough, float metal,
                            float clearcoat, float sss) {
    float NoV = max(dot(N, V), 1e-4);
    float NoL_spec = max(dot(N, ev.L_spec), 0.0);
    vec3  out_col  = vec3(0.0);
    if (ev.NoL_diff > 0.0 || NoL_spec > 0.0) {
        vec3  F0 = mix(vec3(0.04), albedo, metal);
        vec3  H  = normalize(V + ev.L_spec);
        float NoH = max(dot(N, H), 0.0);
        float VoH = max(dot(V, H), 0.0);
        vec3  F   = t1_F_Schlick(VoH, F0);
        vec3  diff = ((1.0 - F) * (1.0 - metal) * albedo / T1_PI) * ev.NoL_diff;
        vec3  spec = vec3(0.0);
        if (NoL_spec > 0.0) {
            float D = t1_D_GGX(NoH, ev.spec_rough_a_prime) * ev.spec_norm;
            float G = t1_G_Smith(NoV, NoL_spec, rough);
            spec = ((D * G * F) / (4.0 * NoV * NoL_spec + 1e-4)) * NoL_spec;
            if (clearcoat > 0.01) {
                float Dc = t1_D_GGX(NoH, max(0.004, ev.spec_rough_a_prime * 0.25));
                float Gc = t1_G_Smith(NoV, NoL_spec, 0.06);
                vec3  Fc = t1_F_Schlick(VoH, vec3(0.04));
                spec += clearcoat * ((Dc * Gc * Fc) / (4.0 * NoV * NoL_spec + 1e-4)) * NoL_spec;
            }
        }
        out_col = diff + spec;
    }
    if (sss > 0.01) {
        float wrap = 0.55 * sss;
        float NoL_wrap = clamp((dot(N, ev.L_diff) + wrap) / ((1.0 + wrap) * (1.0 + wrap)), 0.0, 1.0);
        vec3  H_back   = normalize(ev.L_diff + N * 0.45);
        float VoH_back = pow(clamp(dot(V, -H_back), 0.0, 1.0), 3.0);
        out_col += albedo * (NoL_wrap * 0.55 + VoH_back * 0.95) * sss * (1.0 - metal) / T1_PI;
    }
    return out_col;
}

vec3 t1_eval_sky(vec3 dir, T1FrameUbo ubo) {
    float h = clamp(dir.y, -0.2, 1.0);
    vec3 col = mix(ubo.sky_horizon.rgb, ubo.sky_zenith.rgb, pow(clamp(h, 0.0, 1.0), 0.55));
    if (dir.y > 0.01 && ubo.sky_horizon.a > 0.001) {
        vec2 cuv = dir.xz / (dir.y + 0.25) * 1.3;
        float cl = t1_fbm3(vec3(cuv, ubo.cam_pos.w * 0.03));
        col += ubo.sky_horizon.rgb * ubo.sky_horizon.a * smoothstep(0.45, 0.85, cl) * smoothstep(0.01, 0.35, dir.y);
    }
    if (ubo.sky_zenith.a > 0.001 && ubo.sun_dir.w > 1e-6) {
        vec3 key_dir = normalize(ubo.sun_dir.xyz);
        float md = dot(dir, key_dir);
        col += ubo.sun_color.rgb * ubo.sky_zenith.a * smoothstep(0.9965, 0.9990, md);
        col += ubo.sun_color.rgb * (0.15 * ubo.sky_zenith.a) * pow(max(md, 0.0), 32.0);
    }
    return col;
}
