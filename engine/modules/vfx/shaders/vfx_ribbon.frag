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

layout(location = 0) in vec2  inUv;
layout(location = 1) in vec4  inColor;
layout(location = 2) in vec4  inParams;
layout(location = 3) flat in uvec4 inMeta;

layout(location = 0) out vec4  outAccum;
layout(location = 1) out float outReveal;

void main() {
    ivec2 px = ivec2(gl_FragCoord.xy);
    ivec2 dims = ivec2(ubo.dims_flags.xy);
    float scene_revz = texelFetch(uSceneDepth, clamp(px, ivec2(0), dims - ivec2(1)), 0).r;

    bool is_ortho     = (ubo.dims_flags.w & VFX_FLAG_IS_ORTHO) != 0u;
    bool disable_soft = (ubo.dims_flags.w & VFX_FLAG_DISABLE_SOFT) != 0u;
    float z_near = ubo.cam_pos_near.w;
    float z_far  = ubo.cam_right_far.w;

    if (scene_revz > 1e-7 && gl_FragCoord.z <= scene_revz) {
#ifdef AE_INSPECT
        uint slot = inMeta.y;
        if (slot < VFX_MAX_CAUSAL_SLOTS) atomicAdd(vfxStats[slot].depth_failed_frags, 1u);
#endif
        discard;
    }

    float d_part  = vfx_linear_depth(gl_FragCoord.z, z_near, z_far, is_ortho);
    float d_scene = (scene_revz > 1e-7) ? vfx_linear_depth(scene_revz, z_near, z_far, is_ortho) : z_far;
    float soft    = vfx_soft_particle_fade(d_scene, d_part, inParams.y, disable_soft);

    // Ribbon style profile (0=Trail/energy slash, 1=Beam/projectile plasma, 2=SlashArc/smoke ribbon)
    uint  style  = inMeta.x;
    float age_n  = clamp(inParams.z, 0.0, 1.0);
    float v_dist = abs(inUv.y * 2.0 - 1.0); // 0 at center, 1 at edge
    vec3  col    = inColor.rgb;
    float profile = 1.0;

    if (style == 1u) {
        // Beam / Projectile Plasma: concentrated incandescent core + traveling harmonic pulse
        float edge_fade = 1.0 - smoothstep(0.08, 1.0, v_dist);
        float core_line = exp(-v_dist * v_dist * 24.0);
        float pulse     = 0.80 + 0.20 * sin(inUv.x * 42.0 - ubo.cam_up_time.w * 12.0);
        float tip_fade  = smoothstep(0.0, 0.06, inUv.x) * (1.0 - smoothstep(0.95, 1.0, inUv.x) * 0.15);
        col     = inColor.rgb * (0.65 + inParams.w * 1.35 * core_line) * pulse;
        profile = edge_fade * tip_fade * mix(1.0, 0.75, age_n);
    } else if (style == 2u) {
        // SlashArc / Smoke Ribbon: soft billowy FBM-eroded ribbon with age dissipation
        float n = vfx_fbm2(vec2(inUv.x * 6.0 - ubo.cam_up_time.w * 1.4, inUv.y * 2.4), inMeta.z + 17u);
        float soft_v   = pow(max(1.0 - v_dist * v_dist, 0.0), 1.4);
        float len_fade = smoothstep(0.0, 0.18, inUv.x) * (1.0 - smoothstep(0.85, 1.0, inUv.x));
        float erode    = smoothstep(0.18 + 0.35 * age_n, 0.88, n + soft_v * 0.45);
        col     = inColor.rgb * (0.70 + 0.45 * n);
        profile = soft_v * len_fade * erode * (1.0 - 0.35 * age_n);
    } else {
        // Style 0: Trail / Energy Slash blade profile + along-length taper
        float edge_fade = 1.0 - smoothstep(0.15, 1.0, v_dist);
        float core_line = exp(-v_dist * v_dist * 14.0);
        float len_fade  = smoothstep(0.0, 0.14, inUv.x) * (1.0 - smoothstep(0.92, 1.0, inUv.x) * 0.25);
        float streak    = 0.85 + 0.15 * sin(inUv.x * 28.0 - ubo.cam_up_time.w * 6.0);
        col     = inColor.rgb * (0.75 + inParams.w * core_line) * streak;
        profile = edge_fade * len_fade * mix(1.0, 0.85, age_n);
    }

    float alpha = clamp(inColor.a * profile * soft, 0.0, 1.0);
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
