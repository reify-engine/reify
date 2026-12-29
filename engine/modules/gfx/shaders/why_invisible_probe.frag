#version 460
#extension GL_GOOGLE_include_directive : require
#extension GL_EXT_nonuniform_qualifier : require
#include "t1_common.glsl"

// engine/modules/gfx/shaders/why_invisible_probe.frag
// Stage-B Hardware Raster Occlusion Probe Fragment Shader (T1 / T2 / T3 shared).
// Color write OFF, depth write OFF, depthTestEnable = VK_FALSE, cullMode = VK_CULL_MODE_NONE.
// Reads completed frame's uSceneDepth (Reversed-Z D32F) & uScenePackedId (R32_UINT) read-only and
// atomically accumulates fragment counts, winding, alpha-mask discards, Reversed-Z depth outcomes,
// rasterized pixel bbox, and per-occluder fragment/depth-gap statistics into WhyProbeResultGpu SSBO.

layout(push_constant) uniform WhyProbePC {
    uint pc_draw_index;
    uint pc_probe_slot;
};

layout(set = 0, binding = 0) uniform FrameBlock {
    T1FrameUbo ubo;
};
layout(std430, set = 0, binding = 2) readonly buffer MaterialBuf {
    T1PbrMaterial materials[];
};
layout(set = 0, binding = 3) uniform sampler2D uTextures[];

struct WhyProbeResultGpu {
    uint  rasterized_frags;
    uint  front_facing_frags;
    uint  back_facing_frags;
    uint  alpha_discarded_frags;

    uint  surviving_alpha_frags;
    uint  depth_passed_frags;
    uint  depth_failed_frags;
    uint  overflow_frags;

    uint  bbox_min_x;
    uint  bbox_min_y;
    uint  bbox_max_x;
    uint  bbox_max_y;

    uint  pad0;
    uint  pad1;
    uint  pad2;
    uint  pad3;

    // 64 open-addressed occluder entries: x=scene_packed_id, y=occluded_frags, z=gap_mm_sum_lo, w=gap_mm_sum_hi
    uvec4 occ[64];
};

layout(set = 1, binding = 0) uniform sampler2D  uSceneDepth;
layout(set = 1, binding = 1) uniform usampler2D uScenePackedId;
layout(std430, set = 1, binding = 2) buffer WhyProbeResultBuf {
    WhyProbeResultGpu probes[];
};

layout(location = 0) in vec3 inWorldPos;
layout(location = 1) in vec2 inUv;
layout(location = 2) flat in uint inMatIdx;
layout(location = 3) flat in vec4 inInstTint;

void main() {
    uint s = pc_probe_slot;
    ivec2 dims = ivec2(ubo.dims_counts.xy);
    ivec2 px = ivec2(gl_FragCoord.xy);
    if (px.x < 0 || px.y < 0 || px.x >= dims.x || px.y >= dims.y) {
        return;
    }

    atomicAdd(probes[s].rasterized_frags, 1u);
    atomicMin(probes[s].bbox_min_x, uint(px.x));
    atomicMin(probes[s].bbox_min_y, uint(px.y));
    atomicMax(probes[s].bbox_max_x, uint(px.x));
    atomicMax(probes[s].bbox_max_y, uint(px.y));

    if (gl_FrontFacing) {
        atomicAdd(probes[s].front_facing_frags, 1u);
    } else {
        atomicAdd(probes[s].back_facing_frags, 1u);
    }

    T1PbrMaterial mat = materials[inMatIdx];
    float baseAlpha = 1.0;
    if (mat.tex_indices.x != T1_INVALID_INDEX && mat.tex_indices.x < T1_MAX_TEXTURES) {
        baseAlpha = texture(uTextures[nonuniformEXT(mat.tex_indices.x)], inUv).a;
    }
    float effAlpha = baseAlpha * mat.base_color_factor.a * inInstTint.a;
    if ((mat.flags & T1_MAT_FLAG_ALPHA_MASK) != 0u && effAlpha < mat.emissive_alpha.a) {
        atomicAdd(probes[s].alpha_discarded_frags, 1u);
        return;
    }

    atomicAdd(probes[s].surviving_alpha_frags, 1u);

    float scene_d      = texelFetch(uSceneDepth, px, 0).r;
    uint  scene_packed = texelFetch(uScenePackedId, px, 0).r;
    float frag_d       = gl_FragCoord.z;

    // Reversed-Z: Near=1.0, Far=0.0; fragment passes if frag_d >= scene_d - eps
    if (frag_d >= scene_d - 1e-6) {
        atomicAdd(probes[s].depth_passed_frags, 1u);
        return;
    }

    atomicAdd(probes[s].depth_failed_frags, 1u);
    if (scene_packed == 0u) {
        return;
    }

    vec2 uv = (vec2(px) + 0.5) / vec2(dims);
    vec4 oc_clip = ubo.inv_view_proj * vec4(uv * 2.0 - 1.0, scene_d, 1.0);
    vec3 oc_wp = oc_clip.xyz / max(abs(oc_clip.w), 1e-6) * sign(oc_clip.w);
    float probe_dist = length(inWorldPos - ubo.cam_pos.xyz);
    float occ_dist   = length(oc_wp - ubo.cam_pos.xyz);
    float gap_m      = max(probe_dist - occ_dist, 0.0);
    uint  gap_mm     = uint(clamp(round(gap_m * 1000.0), 0.0, 10000000.0));

    uint h = (scene_packed * 2654435761u) & 63u;
    bool inserted = false;
    for (uint step = 0u; step < 64u; ++step) {
        uint idx = (h + step) & 63u;
        uint prev = atomicCompSwap(probes[s].occ[idx].x, 0u, scene_packed);
        if (prev == 0u || prev == scene_packed) {
            atomicAdd(probes[s].occ[idx].y, 1u);
            uint old_lo = atomicAdd(probes[s].occ[idx].z, gap_mm);
            if (old_lo + gap_mm < old_lo) {
                atomicAdd(probes[s].occ[idx].w, 1u);
            }
            inserted = true;
            break;
        }
    }
    if (!inserted) {
        atomicAdd(probes[s].overflow_frags, 1u);
    }
}
