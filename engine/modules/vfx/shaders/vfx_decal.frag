#version 460
#extension GL_GOOGLE_include_directive : require
#include "vfx_common.glsl"

layout(set = 0, binding = 0) uniform FrameBlock {
    VfxFrameUboGpu ubo;
};
layout(std430, set = 0, binding = 1) readonly buffer DecalBuf {
    VfxDecalGpu decals[];
};
layout(set = 0, binding = 2) uniform sampler2D uSceneDepth;
layout(set = 0, binding = 3) uniform sampler2D uSceneNormal;
#ifdef AE_INSPECT
layout(r32ui, set = 0, binding = 4) uniform uimage2D uVfxFrontId;
layout(std430, set = 0, binding = 5) buffer InspectStatsBuf {
    VfxInspectSlotStatsGpu vfxStats[];
};
#endif

layout(location = 0) flat in uint inDecalIdx;

layout(location = 0) out vec4 outDecalColor; // Premultiplied linear color, a=coverage
layout(location = 1) out vec4 outDecalRough; // Premultiplied roughness delta in .r, a=coverage

void main() {
    ivec2 px = ivec2(gl_FragCoord.xy);
    ivec2 dims = ivec2(ubo.dims_flags.xy);
    if (px.x < 0 || px.y < 0 || px.x >= dims.x || px.y >= dims.y) discard;

    float revz = texelFetch(uSceneDepth, px, 0).r;
    if (revz <= 1e-7) discard; // Sky pixel

    VfxDecalGpu d = decals[inDecalIdx];
    vec2 uv = (vec2(px) + 0.5) / vec2(dims);
    vec3 wp = vfx_reconstruct_world(uv, revz, ubo.inv_view_proj);
    vec3 lp = (d.world_to_decal * vec4(wp, 1.0)).xyz;

    // Outside OBB volume [-0.5, +0.5]^3
    if (abs(lp.x) > 0.5 || abs(lp.y) > 0.5 || abs(lp.z) > 0.5) {
#ifdef AE_INSPECT
        uint slot = d.meta.y;
        if (slot < VFX_MAX_CAUSAL_SLOTS && revz > gl_FragCoord.z) {
            atomicAdd(vfxStats[slot].depth_failed_frags, 1u);
        }
#endif
        discard;
    }

    // Normal-angle attenuation: eliminates vertical wall stretching!
    vec3 scene_nrm = texelFetch(uSceneNormal, px, 0).xyz;
    float nlen = length(scene_nrm);
    if (nlen > 1e-4) scene_nrm /= nlen;
    else scene_nrm = vec3(0.0, 1.0, 0.0);

    float ndot = dot(scene_nrm, normalize(d.decal_normal_fade.xyz));
    float thresh = d.decal_normal_fade.w;
    float normal_fade = smoothstep(thresh - 0.10, thresh + 0.10, ndot);
    if (normal_fade <= 1e-4) {
#ifdef AE_INSPECT
        uint slot = d.meta.y;
        if (slot < VFX_MAX_CAUSAL_SLOTS) atomicAdd(vfxStats[slot].soft_faded_frags, 1u);
#endif
        discard;
    }

    // Smooth Y-axis depth falloff near top/bottom of OBB projection box
    float y_fade = 1.0 - smoothstep(0.32, 0.50, abs(lp.y));
    vec2 duv = lp.xz * 2.0; // [-1, +1]^2
    float r = length(duv);
    if (r >= 1.0) discard;

    uint pattern = d.meta.x;
    uint seed    = d.meta.w;
    float n1 = vfx_fbm2(duv * 4.5 + vec2(3.7, 1.9), seed);
    float n2 = vfx_fbm2(duv * 9.0 + vec2(9.2, 4.1), seed + 31u);

    float mask = 0.0;
    vec3  albedo = d.albedo_rgba.rgb;
    vec3  emissive = d.emissive_rough.rgb;

    if (pattern == 0u) {
        // Scorch / soot blast crater
        float noisy_r = r + (n1 - 0.5) * 0.32;
        mask = 1.0 - smoothstep(0.28, 0.96, noisy_r);
        float core = 1.0 - smoothstep(0.0, 0.42, noisy_r);
        albedo = mix(albedo * 1.6, albedo * 0.35, core);
        float ember = smoothstep(0.45, 0.72, n2) * core;
        emissive *= ember * 1.8;
    } else if (pattern == 1u) {
        // Bullet impact crater with bright rim & dark pit
        float pit = 1.0 - smoothstep(0.15, 0.45, r + (n2 - 0.5) * 0.14);
        float rim = smoothstep(0.30, 0.50, r) * (1.0 - smoothstep(0.50, 0.85, r + (n1 - 0.5) * 0.18));
        mask = clamp(pit * 0.98 + rim * 0.65, 0.0, 1.0);
        albedo = mix(albedo * 2.2, albedo * 0.2, pit);
        emissive *= pit * 1.4;
    } else if (pattern == 2u) {
        // Glowing cracked rune ring
        float outer_ring = 1.0 - smoothstep(0.0, 0.09, abs(r - 0.78));
        float inner_ring = 1.0 - smoothstep(0.0, 0.07, abs(r - 0.45));
        float angle = atan(duv.y, duv.x);
        float spokes = smoothstep(0.84, 0.96, abs(sin(angle * 4.0))) * step(0.44, r) * step(r, 0.80);
        float rune_core = (1.0 - smoothstep(0.0, 0.22, r)) * 0.65;
        float energy = clamp(outer_ring + inner_ring + spokes + rune_core, 0.0, 1.0);
        float scorch = (1.0 - smoothstep(0.45, 0.98, r + (n1 - 0.5) * 0.18)) * 0.55;
        mask = clamp(max(energy, scorch), 0.0, 1.0);
        emissive *= energy * (1.1 + 0.35 * n2);
    } else {
        // Splatter / oil stain
        float lobes = sin(atan(duv.y, duv.x) * 5.0 + float(seed)) * 0.14 + (n1 - 0.5) * 0.38;
        mask = 1.0 - smoothstep(0.45, 0.88, r + lobes);
    }

    float alpha = clamp(d.albedo_rgba.a * mask * normal_fade * y_fade, 0.0, 1.0);
    if (alpha <= 1e-3) discard;

    // Physical linear diffuse + GGX roughness_mod specular lighting (zero NaN when sun_dir == 0, zero fake ambient floor)
    float sun_len = length(ubo.sun_dir_int.xyz);
    float sun_int = max(ubo.sun_dir_int.w, 0.0);
    vec3 direct_lit = vec3(0.0);
    if (sun_len > 1e-6 && sun_int > 0.0) {
        vec3 L = ubo.sun_dir_int.xyz / sun_len;
        float ndl = max(dot(scene_nrm, L), 0.0);
        if (ndl > 0.0) {
            vec3 V = normalize(ubo.cam_pos_near.xyz - wp);
            vec3 H = normalize(V + L);
            float ndv = max(dot(scene_nrm, V), 1e-4);
            float ndh = max(dot(scene_nrm, H), 0.0);
            float vdh = max(dot(V, H), 0.0);
            float rough = clamp(0.5 + d.emissive_rough.w, 0.04, 1.0);
            float a = rough * rough;
            float a2 = a * a;
            float denom = ndh * ndh * (a2 - 1.0) + 1.0;
            float D = a2 / (3.14159265 * denom * denom + 1e-6);
            float k = (rough + 1.0);
            k = (k * k) * 0.125;
            float G = (ndv / (ndv * (1.0 - k) + k)) * (ndl / (ndl * (1.0 - k) + k));
            float F = 0.04 + 0.96 * pow(clamp(1.0 - vdh, 0.0, 1.0), 5.0);
            float spec = (D * G * F) / max(4.0 * ndv * ndl, 1e-4);
            direct_lit = (albedo * (1.0 - F) + vec3(spec)) * ndl * sun_int;
        }
    }
    vec3 lit = albedo * max(ubo.ambient_rgb_pad.rgb, vec3(0.0)) + direct_lit + emissive;

    outDecalColor = vec4(lit * alpha, alpha);
    outDecalRough = vec4(d.emissive_rough.w * alpha, 0.0, 0.0, alpha);

#ifdef AE_INSPECT
    uint slot = d.meta.y;
    if (slot < VFX_MAX_CAUSAL_SLOTS) {
        atomicAdd(vfxStats[slot].depth_passed_frags, 1u);
        atomicAdd(vfxStats[slot].visible_frags, 1u);
        imageAtomicMax(uVfxFrontId, px, vfx_pack_front_key(revz, slot));
    }
#endif
}
