#version 460
#extension GL_GOOGLE_include_directive : require
#include "common.glsl"

// Vulkan 1.4 Skinned Mesh PBR Fragment Shader (data-driven scene & material parameters)

layout(set = 0, binding = 0) uniform FrameBlock {
    GpuFrameUbo ubo;
};
layout(std430, set = 0, binding = 2) readonly buffer LightsBuf {
    GpuLight lights[];
};
layout(std430, set = 0, binding = 3) buffer StatsBuf {
    GpuCullStats stats;
};
layout(set = 0, binding = 4) uniform sampler2D uAlbedo;
layout(set = 0, binding = 5) uniform sampler2D uNormal;
layout(set = 0, binding = 6) uniform sampler2D uOrm;
layout(set = 0, binding = 7) uniform sampler2D uEmissive;

layout(push_constant) uniform DrawPC {
    mat4 model;
    uint use_textures;
    uint has_emissive;
    uint mat_id;
    uint pad0;
};

layout(location = 0) in vec3 inWorldPos;
layout(location = 1) in vec3 inWorldNrm;
layout(location = 2) in vec4 inWorldTan;
layout(location = 3) in vec2 inUv;

layout(location = 0) out vec4 outColor;

vec3 srgb_to_linear(vec3 c) {
    vec3 lo = c / 12.92;
    vec3 hi = pow(max((c + 0.055) / 1.055, vec3(0.0)), vec3(2.4));
    return mix(lo, hi, step(vec3(0.04045), c));
}

void main() {
    vec3 wp = inWorldPos;
    vec3 N_geom = normalize(inWorldNrm);
    vec3 T_geom = normalize(inWorldTan.xyz - N_geom * dot(inWorldTan.xyz, N_geom));
    vec3 B_geom = cross(N_geom, T_geom) * (inWorldTan.w < 0.0 ? -1.0 : 1.0);

    vec3 albedo;
    float ao = 1.0;
    float rough;
    float metal;
    float clearcoat = 0.0;
    vec3 emissive = vec3(0.0);
    vec3 N = N_geom;

    if (use_textures != 0u) {
        albedo = srgb_to_linear(texture(uAlbedo, inUv).rgb);
        vec3 orm = texture(uOrm, inUv).rgb;
        ao    = clamp(orm.r, 0.15, 1.0);
        rough = clamp(orm.g, 0.05, 0.96);
        metal = clamp(orm.b, 0.0, 1.0);
        vec3 nTS = texture(uNormal, inUv).rgb * 2.0 - 1.0;
        N = normalize(T_geom * nTS.x + B_geom * nTS.y + N_geom * max(nTS.z, 0.1));
        if (has_emissive != 0u) {
            emissive = srgb_to_linear(texture(uEmissive, inUv).rgb) * 3.8;
        }
    } else {
        SurfaceMaterial sm = eval_material(wp, N_geom, T_geom, mat_id, ubo);
        albedo    = sm.albedo;
        rough     = sm.rough;
        metal     = sm.metal;
        clearcoat = sm.clearcoat;
        emissive  = sm.emissive;
        N         = sm.N;
    }

    vec3 V = normalize(ubo.cam_pos.xyz - wp);
    float dist = length(wp - ubo.cam_pos.xyz);

    vec3 hdr = vec3(0.0);
    vec3 Lsun = normalize(ubo.sun_dir.xyz);
    hdr += eval_brdf(N, V, Lsun, albedo, rough, metal, clearcoat) * ubo.sun_color.rgb * ubo.sun_dir.w;

    float hemi = N.y * 0.5 + 0.5;
    vec3 amb = mix(ubo.ambient_ground.rgb, ubo.ambient_sky.rgb, hemi) * ubo.sun_color.w * ao;
    hdr += albedo * amb * (1.0 - metal);

    float fres = pow(1.0 - max(dot(N, V), 0.0), max(ubo.rim_color_power.a, 1.0));
    hdr += ubo.rim_color_power.rgb * fres * (0.45 + 0.55 * (1.0 - rough));

    uint safe_lc = min(ubo.light_count, MAX_LIGHTS);
    for (uint li = 0u; li < safe_lc; ++li) {
        GpuLight lg = lights[li];
        vec3 to_l = lg.pos_radius.xyz - wp;
        float d2 = dot(to_l, to_l);
        float r = lg.pos_radius.w;
        if (d2 < r * r) {
            float d = sqrt(max(d2, 1e-5));
            float att = clamp(1.0 - (d / r), 0.0, 1.0);
            att = (att * att) / (d2 + 0.65);
            hdr += eval_brdf(N, V, to_l / d, albedo, rough, metal, clearcoat) *
                   lg.color_intensity.rgb * (lg.color_intensity.w * att);
        }
    }

    hdr += emissive;
    float fog = 1.0 - exp(-dist * max(ubo.fog_color_density.a, 0.0));
    hdr = mix(hdr, ubo.fog_color_density.rgb * ubo.atmosphere_tint_exposure.rgb, clamp(fog, 0.0, 1.0));

    if (any(isnan(hdr)) || any(isinf(hdr))) {
        atomicAdd(stats.nan_inf_count, 1u);
        hdr = vec3(0.0);
    }

    float exposure = max(ubo.atmosphere_tint_exposure.a, 0.01);
    vec3 ldr = linear_to_srgb(aces_tonemap(hdr * exposure));
    outColor = vec4(ldr, 1.0);
}
