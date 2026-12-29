#version 460
#extension GL_GOOGLE_include_directive : require
#include "vfx_common.glsl"

layout(set = 0, binding = 0) uniform FrameBlock {
    VfxFrameUboGpu ubo;
};
layout(set = 0, binding = 2) uniform sampler2D uSceneDepth;
#ifdef AE_INSPECT
layout(r32ui, set = 0, binding = 3) uniform uimage2D uVfxFrontId;
layout(std430, set = 0, binding = 4) buffer InspectStatsBuf {
    VfxInspectSlotStatsGpu vfxStats[];
};
#endif

layout(location = 0) in vec2 inQuadUv;
layout(location = 1) flat in vec4 inColor;
layout(location = 2) flat in vec4 inAnimSoft;
layout(location = 3) flat in uvec4 inMeta;

layout(location = 0) out vec4  outAccum;
layout(location = 1) out float outReveal;

void main() {
    float r2 = dot(inQuadUv, inQuadUv);
    if (r2 >= 1.0) discard;
    float r = sqrt(r2);

    ivec2 px = ivec2(gl_FragCoord.xy);
    ivec2 dims = ivec2(ubo.dims_flags.xy);
    float scene_revz = texelFetch(uSceneDepth, clamp(px, ivec2(0), dims - ivec2(1)), 0).r;

    bool is_ortho     = (ubo.dims_flags.w & VFX_FLAG_IS_ORTHO) != 0u;
    bool disable_soft = (ubo.dims_flags.w & VFX_FLAG_DISABLE_SOFT) != 0u;
    float z_near = ubo.cam_pos_near.w;
    float z_far  = ubo.cam_right_far.w;

    // In Reversed-Z, closer fragments have LARGER z.
    if (scene_revz > 1e-7 && gl_FragCoord.z <= scene_revz) {
#ifdef AE_INSPECT
        uint slot = inMeta.y;
        if (slot < VFX_MAX_CAUSAL_SLOTS) atomicAdd(vfxStats[slot].depth_failed_frags, 1u);
#endif
        discard;
    }

    float d_part  = vfx_linear_depth(gl_FragCoord.z, z_near, z_far, is_ortho);
    float d_scene = (scene_revz > 1e-7) ? vfx_linear_depth(scene_revz, z_near, z_far, is_ortho) : z_far;
    float soft    = vfx_soft_particle_fade(d_scene, d_part, inAnimSoft.y, disable_soft);

    uint style = inMeta.x;
    float age_n = clamp(inAnimSoft.z, 0.0, 1.0);
    float shape = 0.0;
    vec3 col = inColor.rgb;

    if (style == 0u) {
        // Incandescent Fire: hot bright core cooling with age + turbulent flame wisp
        float core = exp(-r2 * (4.5 + 2.0 * age_n));
        float wisp = (1.0 - smoothstep(0.25, 1.0, r)) * (0.75 + 0.25 * sin(inQuadUv.x * 5.0 + inQuadUv.y * 4.0 + age_n * 3.0));
        shape = clamp(core * 0.75 + wisp * 0.55, 0.0, 1.0);
        col *= (0.75 + (1.15 - 0.35 * age_n) * core);
    } else if (style == 1u) {
        // Volumetric Smoke puff: soft billowy falloff dissolving gradually with age
        float puff = max(1.0 - r2, 0.0);
        shape = puff * puff * mix(1.0, 0.85, age_n);
        float top_lit = clamp(0.65 - 0.35 * inQuadUv.y, 0.35, 1.05);
        col *= top_lit;
    } else if (style == 2u) {
        // Bright Spark: tight hot core
        shape = exp(-r2 * 10.0);
        col *= mix(1.8, 1.1, age_n);
    } else if (style == 3u) {
        // Shockwave Ring expanding radially across lifetime
        float ring_r = 0.58 + 0.26 * age_n;
        float ring = 1.0 - smoothstep(0.0, 0.22, abs(r - ring_r));
        shape = ring * (1.0 - smoothstep(0.78, 1.0, r));
        col *= 1.4;
    } else {
        // Magic Glow orb / rune mist
        float halo = pow(max(1.0 - r, 0.0), 1.8);
        float ring = (1.0 - smoothstep(0.0, 0.14, abs(r - (0.54 + 0.10 * age_n)))) * 0.65;
        shape = clamp(halo + ring, 0.0, 1.0);
    }

    float raw_alpha = inColor.a * shape;
    float alpha = clamp(raw_alpha * soft, 0.0, 1.0);
    if (alpha <= 1e-4) {
#ifdef AE_INSPECT
        uint slot = inMeta.y;
        if (slot < VFX_MAX_CAUSAL_SLOTS) {
            atomicAdd(vfxStats[slot].depth_passed_frags, 1u);
            atomicAdd(vfxStats[slot].soft_faded_frags, 1u);
        }
#endif
        discard;
    }

    float w = vfx_wboit_weight(d_part, alpha);
    outAccum  = vec4(col * alpha, alpha) * w;
    outReveal = min(-log(max(1.0 - alpha, 1e-4)), 12.0);

#ifdef AE_INSPECT
    uint slot = inMeta.y;
    if (slot < VFX_MAX_CAUSAL_SLOTS) {
        atomicAdd(vfxStats[slot].depth_passed_frags, 1u);
        atomicAdd(vfxStats[slot].visible_frags, 1u);
        imageAtomicMax(uVfxFrontId, px, vfx_pack_front_key(gl_FragCoord.z, slot));
    }
#endif
}
