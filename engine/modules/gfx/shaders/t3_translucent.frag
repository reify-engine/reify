#version 460
#extension GL_GOOGLE_include_directive : require
#extension GL_EXT_ray_query : require
#extension GL_EXT_nonuniform_qualifier : require
#include "t2_t3_common.glsl"

// engine/modules/gfx/shaders/t3_translucent.frag
// Forward Translucent Glass & Reflective Water Pass (Data-Driven T1PbrMaterial + Hardware Ray-Query Reflections
// + Beer-Lambert Opaque-Depth Attenuation + Froxel Volumetrics).

layout(set = 0, binding = 0) uniform FrameBlock {
    T1FrameUbo ubo;
};
layout(set = 0, binding = 1) uniform TierBlock {
    T2TierFrameUbo tier;
};
layout(std430, set = 0, binding = 3) readonly buffer MaterialBuf {
    T1PbrMaterial materials[];
};
layout(std430, set = 0, binding = 4) readonly buffer UnifiedVertsBuf {
    ReifyVertexGpu vertices[];
};
layout(std430, set = 0, binding = 5) readonly buffer UnifiedIdxBuf {
    uint indices[];
};
layout(std430, set = 0, binding = 6) readonly buffer RtMetaBuf {
    T3RtInstanceMetaGpu rtMeta[];
};
layout(std430, set = 0, binding = 7) readonly buffer LightBuf {
    T1LightGpu lights[];
};
layout(set = 0, binding = 8)  uniform accelerationStructureEXT uTlas;
layout(set = 0, binding = 9)  uniform sampler2D uTextures[];
layout(set = 0, binding = 10) uniform sampler2D uOpaqueDepth;
layout(set = 0, binding = 11) uniform sampler3D uFroxelAccum;

layout(location = 0) in vec3 inWorldPos;
layout(location = 1) in vec3 inWorldNrm;
layout(location = 2) in vec4 inWorldTan;
layout(location = 3) in vec2 inUv;
layout(location = 4) flat in uint inMatIdx;
layout(location = 5) flat in vec4 inInstTint;
#ifdef AE_INSPECT
layout(location = 6) flat in uint inDrawIdx;
#endif

layout(location = 0) out vec4 outHdrAlpha;

#ifdef AE_INSPECT
layout(r32ui, set = 1, binding = 0) uniform uimage2D uInspectOverdraw;
layout(r32ui, set = 1, binding = 1) writeonly uniform uimage2D uInspectTransPackedId;
#endif

// Luminance-preserving proportional firefly clamp (strictly preserves CIE 1931 xy chromaticity & RGB hue).
vec3 t3_clamp_radiance_preserve_chroma(vec3 rad, float max_luma, float max_peak) {
    bvec3 bad = bvec3(isnan(rad.r) || isinf(rad.r),
                      isnan(rad.g) || isinf(rad.g),
                      isnan(rad.b) || isinf(rad.b));
    vec3 c = mix(max(rad, vec3(0.0)), vec3(0.0), bad);
    float luma = dot(c, vec3(0.2126, 0.7152, 0.0722)); // Rec.709 / sRGB linear luminance
    float peak = max(c.r, max(c.g, c.b));
    float scale = 1.0;
    if (luma > max_luma) {
        scale = min(scale, max_luma / luma);
    }
    if (peak > max_peak) {
        scale = min(scale, max_peak / peak);
    }
    return c * scale;
}

bool trace_shadow_ray(vec3 origin, vec3 dir, float max_dist) {
    if (max_dist <= 0.055) return true;
    rayQueryEXT sq;
    rayQueryInitializeEXT(sq, uTlas,
        gl_RayFlagsOpaqueEXT | gl_RayFlagsTerminateOnFirstHitEXT,
        0x03u, origin, 0.025, dir, max_dist - 0.03);
    while (rayQueryProceedEXT(sq)) {}
    return (rayQueryGetIntersectionTypeEXT(sq, true) == gl_RayQueryCommittedIntersectionNoneEXT);
}

vec3 trace_reflection(vec3 origin, vec3 refl_dir) {
    rayQueryEXT rq;
    rayQueryInitializeEXT(rq, uTlas, gl_RayFlagsOpaqueEXT, 0x03u, origin, 0.02, refl_dir, 45.0);
    while (rayQueryProceedEXT(rq)) {}

    if (rayQueryGetIntersectionTypeEXT(rq, true) == gl_RayQueryCommittedIntersectionNoneEXT) {
        return t1_eval_sky(refl_dir, ubo);
    }

    float hit_t   = rayQueryGetIntersectionTEXT(rq, true);
    uint inst_idx = rayQueryGetIntersectionInstanceCustomIndexEXT(rq, true);
    uint prim_id  = rayQueryGetIntersectionPrimitiveIndexEXT(rq, true);
    vec2 bary2    = rayQueryGetIntersectionBarycentricsEXT(rq, true);
    vec3 bary     = vec3(1.0 - bary2.x - bary2.y, bary2.x, bary2.y);

    T3RtInstanceMetaGpu meta = rtMeta[inst_idx];
    uint i0 = indices[meta.index_offset + prim_id * 3u + 0u];
    uint i1 = indices[meta.index_offset + prim_id * 3u + 1u];
    uint i2 = indices[meta.index_offset + prim_id * 3u + 2u];

    ReifyVertexGpu v0 = vertices[meta.vertex_offset + i0];
    ReifyVertexGpu v1 = vertices[meta.vertex_offset + i1];
    ReifyVertexGpu v2 = vertices[meta.vertex_offset + i2];

    mat4x3 o2w = rayQueryGetIntersectionObjectToWorldEXT(rq, true);
    vec3 hit_n = normalize(t1_normal_mat3(mat3(o2w)) * (v0.norm_v.xyz * bary.x + v1.norm_v.xyz * bary.y + v2.norm_v.xyz * bary.z));
    if (dot(hit_n, refl_dir) > 0.0) hit_n = -hit_n;

    uint mat_idx = (meta.material_override != T1_INVALID_INDEX) ? meta.material_override : v0.material_index;
    T1PbrMaterial hm = materials[mat_idx];
    vec3 hit_alb = hm.base_color_factor.rgb * meta.color_tint.rgb;
    vec3 hit_pos = origin + refl_dir * hit_t;

    vec3 Lsun = normalize(ubo.sun_dir.xyz);
    float nol_sun = max(dot(hit_n, Lsun), 0.0);
    float hemi = hit_n.y * 0.5 + 0.5;
    vec3 amb = mix(ubo.ambient_ground.rgb, ubo.ambient_sky.rgb, hemi) * ubo.sun_color.w;

    vec3 rad = hm.emissive_alpha.rgb + hit_alb * (amb * 0.75);
    vec3 sh_origin = hit_pos + hit_n * 0.025;
    uint lc = min(ubo.dims_counts.z, 24u);
    bool primary_sun_no_shadow = false;
    for (uint li = 0u; li < lc; ++li) {
        if (lights[li].light_type == 0u) {
            primary_sun_no_shadow = (lights[li].flags & T1_LIGHT_FLAG_NO_SHADOW) != 0u;
            break;
        }
    }
    if (ubo.sun_dir.w > 1e-6 && nol_sun > 0.002) {
        bool sun_lit = primary_sun_no_shadow || trace_shadow_ray(sh_origin, Lsun, 80.0);
        if (sun_lit) {
            rad += (hit_alb / T1_PI) * ubo.sun_color.rgb * (ubo.sun_dir.w * nol_sun);
        }
    }

    // Secondary directional + local point/spot/area lights with spot-cone attenuation & shadow rays
    bool seen_primary_dir = false;
    for (uint li = 0u; li < lc; ++li) {
        T1LightGpu lg = lights[li];
        if (lg.light_type == 0u) {
            if (!seen_primary_dir) { seen_primary_dir = true; continue; }
            float dl = length(lg.dir_range.xyz);
            vec3 Ldir = (dl > 1e-5) ? (-lg.dir_range.xyz / dl) : vec3(0.0, 1.0, 0.0);
            float nol = max(dot(hit_n, Ldir), 0.0);
            if (nol > 0.002) {
                bool lit = ((lg.flags & T1_LIGHT_FLAG_NO_SHADOW) != 0u) || trace_shadow_ray(sh_origin, Ldir, 80.0);
                if (lit) {
                    rad += (hit_alb / T1_PI) * lg.color_intensity.rgb * (lg.color_intensity.w * nol);
                }
            }
            continue;
        }
        vec3 to_l = lg.pos_radius.xyz - hit_pos;
        float d2 = dot(to_l, to_l);
        float r  = max(lg.dir_range.w, 0.1);
        if (d2 < r * r) {
            float d   = sqrt(max(d2, 1e-4));
            vec3  L   = to_l / d;
            float nol = max(dot(hit_n, L), 0.0);
            if (nol <= 0.002) continue;
            float sr  = max(lg.pos_radius.w, 0.0);
            float att = t1_range_window(d, r) / max(d2, max(sr * sr, 1e-4));
            if (lg.light_type == 2u) {
                float dl = length(lg.dir_range.xyz);
                vec3 sdir = (dl > 1e-5) ? (lg.dir_range.xyz / dl) : vec3(0.0, -1.0, 0.0);
                float cd = dot(-L, sdir);
                float sp = clamp((cd - lg.cos_outer) / max(lg.cos_inner - lg.cos_outer, 1e-4), 0.0, 1.0);
                att *= sp * sp;
            }
            if (att <= 1e-6) continue;
            bool lit = ((lg.flags & T1_LIGHT_FLAG_NO_SHADOW) != 0u) || trace_shadow_ray(sh_origin, L, d);
            if (lit) {
                rad += (hit_alb / T1_PI) * lg.color_intensity.rgb * (lg.color_intensity.w * att * nol);
            }
        }
    }
    return t3_clamp_radiance_preserve_chroma(rad, 8.0, 24.0);
}

void main() {
    T1PbrMaterial mat = materials[inMatIdx];
    if (!gl_FrontFacing && (mat.flags & T1_MAT_FLAG_DOUBLE_SIDED) == 0u) {
        discard;
    }
    bool is_water = (mat.flags & T1_MAT_FLAG_WATER) != 0u;

    vec3 N = normalize(inWorldNrm);
    if (!gl_FrontFacing) N = -N;
    vec3 T_raw = inWorldTan.xyz - N * dot(inWorldTan.xyz, N);
    float tl   = length(T_raw);
    vec3 T     = (tl > 1e-5) ? (T_raw / tl) : normalize(cross(abs(N.y) < 0.9 ? vec3(0,1,0) : vec3(1,0,0), N));
    vec3 B     = cross(N, T) * (inWorldTan.w < 0.0 ? -1.0 : 1.0);

    // Sample PBR texture maps (albedo, normal, ORM, emissive)
    vec4 base_sample = vec4(1.0);
    if (mat.tex_indices.x != T1_INVALID_INDEX && mat.tex_indices.x < T1_MAX_TEXTURES) {
        vec4 s = texture(uTextures[nonuniformEXT(mat.tex_indices.x)], inUv);
        base_sample = vec4(t1_srgb_to_linear(s.rgb), s.a);
    }
    if (mat.tex_indices.y != T1_INVALID_INDEX && mat.tex_indices.y < T1_MAX_TEXTURES) {
        vec3 nTS = texture(uTextures[nonuniformEXT(mat.tex_indices.y)], inUv).rgb * 2.0 - 1.0;
        nTS.xy *= mat.pbr_factors.z;
        nTS.z = max(nTS.z, 0.1);
        N = normalize(T * nTS.x + B * nTS.y + N * nTS.z);
    }
    float rough = clamp(mat.pbr_factors.y, 0.02, 0.92);
    float metal = clamp(mat.pbr_factors.x, 0.0, 1.0);
    if (mat.tex_indices.z != T1_INVALID_INDEX && mat.tex_indices.z < T1_MAX_TEXTURES) {
        vec3 orm = texture(uTextures[nonuniformEXT(mat.tex_indices.z)], inUv).rgb;
        rough = clamp(orm.g * mat.pbr_factors.y, 0.02, 0.92);
        metal = clamp(orm.b * mat.pbr_factors.x, 0.0, 1.0);
    }
    vec3 emiss = mat.emissive_alpha.rgb;
    if (mat.tex_indices.w != T1_INVALID_INDEX && mat.tex_indices.w < T1_MAX_TEXTURES) {
        emiss *= t1_srgb_to_linear(texture(uTextures[nonuniformEXT(mat.tex_indices.w)], inUv).rgb);
    }

    vec3 to_cam = ubo.cam_pos.xyz - inWorldPos;
    float view_dist = length(to_cam);
    vec3 V = to_cam / max(view_dist, 1e-5);
    vec3 Lsun = normalize(ubo.sun_dir.xyz);

    // Read opaque background depth for physical depth-based attenuation
    ivec2 px   = ivec2(gl_FragCoord.xy);
    ivec2 dims = ivec2(ubo.dims_counts.xy);
    vec2  uv   = clamp((vec2(px) + 0.5) / vec2(dims), vec2(0.0), vec2(1.0));
    float bg_d = texelFetch(uOpaqueDepth, clamp(px, ivec2(0), dims - ivec2(1)), 0).r;
    float thickness = 1.2;
    if (bg_d > 1e-7) {
        vec3 bg_wp = t3_reconstruct_world_pos(uv, bg_d, ubo.inv_view_proj);
        thickness = max(length(bg_wp - inWorldPos), 0.02);
    }

    float ior   = max(tier.water_params.x, 1.05);
    float f0_s  = ((ior - 1.0) / (ior + 1.0));
    f0_s = f0_s * f0_s;

    if (is_water) {
        float wscale = max(tier.water_params.y, 0.25);
        float wstr   = max(tier.water_params.z, 0.0);
        float t      = ubo.cam_pos.w * 0.65;
        float e      = 0.06;
        float h0 = t1_fbm3(vec3(inWorldPos.xz * wscale, t)) + 0.35 * t1_vnoise(vec3(inWorldPos.xz * (wscale * 3.1), -t * 1.4));
        float hx = t1_fbm3(vec3((inWorldPos.xz + vec2(e, 0.0)) * wscale, t));
        float hz = t1_fbm3(vec3((inWorldPos.xz + vec2(0.0, e)) * wscale, t));
        vec2  grad = vec2(hx - h0, hz - h0) / e;
        N = normalize(N + T * (-grad.x * wstr) + B * (-grad.y * wstr));
    }

    float NoV     = max(dot(N, V), 0.001);
    float fresnel = f0_s + (1.0 - f0_s) * pow(1.0 - NoV, 5.0);
    fresnel = clamp(fresnel * (0.85 + 0.55 * mat.clearcoat), 0.04, 0.96);

    vec3 refl_dir = reflect(-V, N);
    vec3 refl_col = trace_reflection(inWorldPos + N * 0.02, refl_dir);

    vec4 rgba_base = base_sample * mat.base_color_factor * inInstTint;
    vec3 base_tint = rgba_base.rgb;
    vec3 spec_sun  = t1_shade_brdf(N, V, Lsun, base_tint, rough, metal, mat.clearcoat) *
                     ubo.sun_color.rgb * ubo.sun_dir.w;

    // Dynamic lights highlights on water/glass (all active lights, secondary directional + local area)
    vec3 spec_dyn = vec3(0.0);
    uint lc = min(ubo.dims_counts.z, T1_MAX_LIGHTS);
    bool seen_primary_dir = false;
    for (uint li = 0u; li < lc; ++li) {
        T1LightGpu lg = lights[li];
        if (lg.light_type == 0u) {
            if (!seen_primary_dir) { seen_primary_dir = true; continue; }
            float dl = length(lg.dir_range.xyz);
            vec3 Ldir = (dl > 1e-5) ? (-lg.dir_range.xyz / dl) : vec3(0.0, 1.0, 0.0);
            spec_dyn += t1_shade_brdf(N, V, Ldir, base_tint, rough, metal, mat.clearcoat) *
                        lg.color_intensity.rgb * lg.color_intensity.w;
            continue;
        }
        T1AreaEval ae = t1_eval_area_light(lg, inWorldPos, N, V, rough);
        if (ae.att > 1e-6 && (ae.NoL_diff > 1e-5 || max(dot(N, ae.L_spec), 0.0) > 1e-5)) {
            spec_dyn += t1_shade_area_brdf_sss(N, V, ae, base_tint, rough, metal, mat.clearcoat, 0.0) *
                        lg.color_intensity.rgb * (lg.color_intensity.w * ae.att);
        }
    }

    vec3 hdr;
    float alpha;
    if (is_water) {
        vec3 absorb = exp(-thickness * max(tier.water_absorb.rgb, vec3(0.02)));
        float depth_opacity = clamp(1.0 - (absorb.r * 0.33 + absorb.g * 0.34 + absorb.b * 0.33), 0.18, 0.92);
        vec3 deep_body = base_tint * (0.28 + 0.35 * absorb);
        hdr   = mix(deep_body, refl_col, fresnel) + spec_sun + spec_dyn + emiss;
        alpha = clamp(max(fresnel * 0.95, depth_opacity * rgba_base.a), 0.20, 0.96);
    } else {
        // Translucent architectural glass / crystal
        float edge_fres = clamp(fresnel * 1.35 + 0.10, 0.08, 0.95);
        vec3 body_col   = base_tint * (0.35 + 0.25 * ubo.sun_color.rgb) + emiss;
        hdr   = mix(body_col, refl_col, edge_fres) + spec_sun * 1.2 + spec_dyn;
        alpha = clamp(mix(rgba_base.a, 0.92, edge_fres), 0.02, 0.98);
    }

    // Apply Froxel volumetric fog cleanly onto translucent surface
    float z_near  = max(tier.proj_params.x, 0.1);
    float z_max   = max(tier.vol_params.z, z_near + 5.0);
    float view_z  = max(-(ubo.view * vec4(inWorldPos, 1.0)).z, z_near);
    vec4  vol     = texture(uFroxelAccum, vec3(uv, t3_z_to_slice(view_z, z_near, z_max)));
    hdr = hdr * vol.a + vol.rgb * alpha;

    outHdrAlpha = vec4(max(hdr, vec3(0.0)), alpha);
#ifdef AE_INSPECT
    ivec2 ipx = ivec2(gl_FragCoord.xy);
    imageAtomicAdd(uInspectOverdraw, ipx, 1u);
    uint trans_packed = (inDrawIdx + 1u) & 0x7FFFFFFFu;
    imageStore(uInspectTransPackedId, ipx, uvec4(trans_packed, 0u, 0u, 0u));
#endif
}
