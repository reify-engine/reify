#version 460
#extension GL_GOOGLE_include_directive : require
#extension GL_EXT_nonuniform_qualifier : require
#include "t1_common.glsl"

// engine/modules/gfx/shaders/t1_translucent.frag
// Forward translucent PBR pass for Vulkan T1/T2 (AlphaBlend & McGuire-Bavoil WeightedOit).

layout(set = 0, binding = 0) uniform FrameBlock {
    T1FrameUbo ubo;
};
layout(std430, set = 0, binding = 2) readonly buffer MaterialBuf {
    T1PbrMaterial materials[];
};
layout(set = 0, binding = 3) uniform sampler2D uTextures[];
layout(std430, set = 0, binding = 5) readonly buffer LightBuf {
    T1LightGpu lights[];
};
layout(std430, set = 0, binding = 6) readonly buffer ClusterGridBuf {
    uvec4 cluster_dims;
    vec4  cluster_z_params;
    uint  cluster_counts[T1_CLUSTER_COUNT];
    uint  cluster_indices[T1_CLUSTER_COUNT * T1_CLUSTER_MAX_LIGHTS];
};
layout(set = 0, binding = 7) uniform sampler2DArray uCsmDepth;
layout(std430, set = 0, binding = 8) readonly buffer LocalShadowTableBuf {
    uvec4                ls_header;
    uint                 ls_light_map[T1_MAX_LIGHTS];
    T1LocalShadowLightGpu ls_lights[T1_LOCAL_SHADOW_MAX_LIGHTS];
    T1LocalShadowViewGpu  ls_views[T1_LOCAL_SHADOW_MAX_VIEWS];
};
layout(set = 0, binding = 9) uniform sampler2D uLocalShadowAtlas;

layout(location = 0) in vec3 inWorldPos;
layout(location = 1) in vec3 inWorldNrm;
layout(location = 2) in vec4 inWorldTan;
layout(location = 3) in vec2 inUv;
layout(location = 4) flat in uint inMatIdx;
layout(location = 5) flat in uint inObjectId;
layout(location = 6) in vec3 inScaleAo;
layout(location = 7) flat in vec4 inInstTint;
layout(location = 8) flat in uint inInstFlags;

#ifdef T1_WBOIT
layout(location = 0) out vec4 outAccum;
layout(location = 1) out vec4 outReveal;
#else
layout(location = 0) out vec4 outColor;
#endif

float eval_csm_vis(vec3 wp, vec3 N, vec3 Lsun, float view_dist) {
    if (ubo.flags_pad.x == 0u || !t1_inst_receives_shadow(inInstFlags)) return 1.0;
    int cascade = (view_dist < ubo.csm_splits.x) ? 0 : ((view_dist < ubo.csm_splits.y) ? 1 : 2);
    float NoL = max(dot(N, Lsun), 0.0);
    float slope = clamp(1.0 - NoL, 0.0, 1.0);
    float normal_off = 0.015 * (1.0 + float(cascade) * 0.65) * (0.4 + 0.6 * slope);
    vec4 lc = ubo.csm_vp[cascade] * vec4(wp + N * normal_off, 1.0);
    vec3 proj = lc.xyz / max(abs(lc.w), 1e-6);
    vec2 suv = proj.xy * 0.5 + 0.5;
    float cur_z = proj.z;
    if (suv.x <= 0.002 || suv.x >= 0.998 || suv.y <= 0.002 || suv.y >= 0.998 || cur_z <= 0.0 || cur_z >= 1.0) {
        return 1.0;
    }
    float bias = ubo.csm_splits.w * (1.0 + (1.0 - NoL) * 2.2) * (1.0 + float(cascade) * 0.5);
    float sd = texture(uCsmDepth, vec3(suv, float(cascade))).r;
    return ((cur_z - bias) <= sd) ? 1.0 : 0.0;
}

float eval_local_vis(uint light_idx, vec3 wp, vec3 N, vec3 L, float d, vec3 light_pos) {
    if (ls_header.x == 0u || light_idx >= T1_MAX_LIGHTS || !t1_inst_receives_shadow(inInstFlags)) return 1.0;
    uint entry = ls_light_map[light_idx];
    uint first_view = entry & 0xFFFFu;
    uint view_count = (entry >> 16u) & 0xFFu;
    if (first_view >= T1_LOCAL_SHADOW_MAX_VIEWS || view_count == 0u) return 1.0;
    uint view_idx = first_view + ((view_count == 6u) ? t1_select_cube_face(wp - light_pos) : 0u);
    if (view_idx >= T1_LOCAL_SHADOW_MAX_VIEWS) return 1.0;
    T1LocalShadowViewGpu sv = ls_views[view_idx];
    vec4 lc = sv.view_proj * vec4(wp + N * 0.012, 1.0);
    if (lc.w <= 1e-5) return 1.0;
    vec3 proj = lc.xyz / lc.w;
    vec2 luv = proj.xy * 0.5 + 0.5;
    if (luv.x < 0.0 || luv.x > 1.0 || luv.y < 0.0 || luv.y > 1.0 || proj.z <= 0.0 || proj.z >= 1.0) return 1.0;
    vec2 auv = sv.atlas_uv_rect.xy + luv * sv.atlas_uv_rect.zw;
    float sd = texture(uLocalShadowAtlas, auv).r;
    return ((proj.z - 5e-5) <= sd) ? 1.0 : 0.0;
}

void main() {
    T1PbrMaterial mat = materials[inMatIdx];
    if (!gl_FrontFacing && (mat.flags & T1_MAT_FLAG_DOUBLE_SIDED) == 0u) {
        discard;
    }

    vec4 baseSample = vec4(1.0);
    if (mat.tex_indices.x != T1_INVALID_INDEX && mat.tex_indices.x < T1_MAX_TEXTURES) {
        vec4 s = texture(uTextures[nonuniformEXT(mat.tex_indices.x)], inUv);
        baseSample = vec4(t1_srgb_to_linear(s.rgb), s.a);
    }
    vec4 rgba = baseSample * mat.base_color_factor * inInstTint;
    float alpha = clamp(rgba.a, 0.0, 1.0);
    if (alpha <= 1e-4) discard;
    vec3 albedo = max(rgba.rgb, vec3(0.0));

    vec3 N = normalize(inWorldNrm);
    if (!gl_FrontFacing) N = -N;
    vec3 T_raw = inWorldTan.xyz - N * dot(inWorldTan.xyz, N);
    float tl = length(T_raw);
    vec3 T = (tl > 1e-5) ? (T_raw / tl) : normalize(cross(abs(N.y) < 0.9 ? vec3(0, 1, 0) : vec3(1, 0, 0), N));
    vec3 B = cross(N, T) * (inWorldTan.w < 0.0 ? -1.0 : 1.0);

    if (mat.tex_indices.y != T1_INVALID_INDEX && mat.tex_indices.y < T1_MAX_TEXTURES) {
        vec3 nTS = texture(uTextures[nonuniformEXT(mat.tex_indices.y)], inUv).rgb * 2.0 - 1.0;
        nTS.xy *= mat.pbr_factors.z;
        nTS.z = max(nTS.z, 0.1);
        N = normalize(T * nTS.x + B * nTS.y + N * nTS.z);
    }

    float rough = clamp(mat.pbr_factors.y * inScaleAo.x, 0.04, 0.98);
    float metal = clamp(mat.pbr_factors.x * inScaleAo.y, 0.0, 1.0);
    float ao    = clamp(inScaleAo.z, 0.05, 1.0);
    if (mat.tex_indices.z != T1_INVALID_INDEX && mat.tex_indices.z < T1_MAX_TEXTURES) {
        vec3 orm = texture(uTextures[nonuniformEXT(mat.tex_indices.z)], inUv).rgb;
        ao    = clamp(ao * orm.r, 0.05, 1.0);
        rough = clamp(rough * orm.g, 0.04, 0.98);
        metal = clamp(metal * orm.b, 0.0, 1.0);
    }
    vec3 emiss = max(mat.emissive_alpha.rgb, vec3(0.0));
    if (mat.tex_indices.w != T1_INVALID_INDEX && mat.tex_indices.w < T1_MAX_TEXTURES) {
        emiss *= t1_srgb_to_linear(texture(uTextures[nonuniformEXT(mat.tex_indices.w)], inUv).rgb);
    }

    vec3 to_cam = ubo.cam_pos.xyz - inWorldPos;
    float view_dist = length(to_cam);
    vec3 V = to_cam / max(view_dist, 1e-5);
    vec3 Lsun = normalize(ubo.sun_dir.xyz);
    bool has_sun = (ubo.sun_dir.w > 1e-6);

    vec3 hdr = vec3(0.0);
    if (has_sun) {
        float csm_vis = eval_csm_vis(inWorldPos, N, Lsun, view_dist);
        hdr += t1_shade_brdf_sss(N, V, Lsun, albedo, rough, metal, mat.clearcoat, 0.0) *
               ubo.sun_color.rgb * (ubo.sun_dir.w * csm_vis);
    }

    float hemi = N.y * 0.5 + 0.5;
    vec3 amb = mix(ubo.ambient_ground.rgb, ubo.ambient_sky.rgb, hemi) * ubo.sun_color.w * ao;
    hdr += albedo * amb * (1.0 - metal);

    if (cluster_dims.w != 0u && ubo.dims_counts.z > 0u) {
        vec2 uv = gl_FragCoord.xy / max(vec2(ubo.dims_counts.xy), vec2(1.0));
        float view_z = -(ubo.view * vec4(inWorldPos, 1.0)).z;
        uint cid = t1_cluster_index(uv, view_z, cluster_z_params);
        uint lcnt = cluster_counts[cid] & 0x7FFFFFFFu;
        uint base = cid * T1_CLUSTER_MAX_LIGHTS;
        for (uint k = 0u; k < lcnt; ++k) {
            uint li = cluster_indices[base + k];
            T1LightGpu lg = lights[li];
            if (lg.light_type == 0u) {
                vec3 Ld = normalize(-lg.dir_range.xyz);
                hdr += t1_shade_brdf_sss(N, V, Ld, albedo, rough, metal, mat.clearcoat, 0.0) *
                       lg.color_intensity.rgb * lg.color_intensity.w;
                continue;
            }
            T1AreaEval ae = t1_eval_area_light(lg, inWorldPos, N, V, rough);
            if (!ae.valid || ae.att <= 1e-6) continue;
            if (ae.NoL_diff <= 1e-5 && max(dot(N, ae.L_spec), 0.0) <= 1e-5) continue;
            float lvis = eval_local_vis(li, inWorldPos, N, ae.L_diff, ae.d_center, lg.pos_radius.xyz);
            hdr += t1_shade_area_brdf_sss(N, V, ae, albedo, rough, metal, mat.clearcoat, 0.0) *
                   lg.color_intensity.rgb * (lg.color_intensity.w * ae.att * lvis);
        }
    }

    hdr += emiss;
    float fog = clamp(1.0 - exp(-view_dist * max(ubo.fog_color_density.a, 0.0)), 0.0, 1.0);
    hdr = mix(hdr, ubo.fog_color_density.rgb, fog);

    float exposure = max(ubo.post_params.x, 0.01);
    vec3 srgb = t1_linear_to_srgb(t1_aces_tonemap(max(hdr, vec3(0.0)) * exposure));

#ifdef T1_WBOIT
    float view_z = max(-(ubo.view * vec4(inWorldPos, 1.0)).z, 0.05);
    float d = clamp(view_z / 50.0, 0.0, 0.99);
    float w = clamp(alpha * max(1e-2, 3e3 * pow(1.0 - d, 3.0)), 1e-2, 3e3);
    outAccum  = vec4(srgb * alpha * w, alpha * w);
    outReveal = vec4(alpha, 0.0, 0.0, 0.0);
#else
    outColor = vec4(srgb, alpha);
#endif
}
