#version 460
#extension GL_GOOGLE_include_directive : require
#include "t1_common.glsl"

// engine/modules/gfx/shaders/t1_local_shadow.vert
// Single-pass 2D Local Light Shadow Atlas vertex shader (Point 6-face + Spot 1-tile).
// Uses hardware gl_ClipDistance[4] to clip triangles strictly against each tile's view frustum
// before remapping homogeneous XY into the tile's atlas NDC sub-rect.

layout(std430, set = 0, binding = 0) readonly buffer SceneXformBuf {
    AeMat3x4Gpu sceneXforms[];
};
layout(std430, set = 0, binding = 1) readonly buffer LocalShadowTableBuf {
    uvec4                 ls_header;
    uint                  ls_light_map[T1_MAX_LIGHTS];
    T1LocalShadowLightGpu ls_lights[T1_LOCAL_SHADOW_MAX_LIGHTS];
    T1LocalShadowViewGpu  ls_views[T1_LOCAL_SHADOW_MAX_VIEWS];
};
layout(std430, set = 0, binding = 4) readonly buffer SceneMetaBuf {
    AeGpuInstanceMetaGpu sceneMetas[];
};
layout(std430, set = 0, binding = 5) readonly buffer LocalShadowPairsBuf {
    uint localShadowPairs[];
};

layout(location = 0) in vec4  inPosU;
layout(location = 1) in vec4  inNormV;
layout(location = 2) in vec4  inTangent;
layout(location = 3) in uint  inMatIdx;
layout(location = 4) in float inRoughScale;
layout(location = 5) in float inMetalScale;
layout(location = 6) in float inAo;

layout(location = 0) out vec2 outUv;
layout(location = 1) flat out uint outMatIdx;
layout(location = 2) flat out vec4 outInstTint;

out gl_PerVertex {
    vec4  gl_Position;
    float gl_ClipDistance[4];
};

void main() {
    uint pair     = localShadowPairs[gl_InstanceIndex];
    uint view_idx = min(pair >> 24u, T1_LOCAL_SHADOW_MAX_VIEWS - 1u);
    uint slot     = pair & 0x00FFFFFFu;

    mat4 model = ae_mat3x4_to_mat4(sceneXforms[slot]);
    AeGpuInstanceMetaGpu meta = sceneMetas[slot];
    vec4 wp    = model * vec4(inPosU.xyz, 1.0);

    outUv       = vec2(inPosU.w, inNormV.w);
    outMatIdx   = (meta.material_override != T1_INVALID_INDEX) ? meta.material_override : inMatIdx;
    outInstTint = ae_unpack_tint(meta);

    T1LocalShadowViewGpu sv = ls_views[view_idx];
    vec4 clip = sv.view_proj * wp;

    // Exact homogeneous frustum clip against the tile boundaries [-w, +w] x [-w, +w]
    gl_ClipDistance[0] = clip.w + clip.x;
    gl_ClipDistance[1] = clip.w - clip.x;
    gl_ClipDistance[2] = clip.w + clip.y;
    gl_ClipDistance[3] = clip.w - clip.y;

    gl_Position = vec4(
        clip.x * sv.ndc_scale_bias.x + clip.w * sv.ndc_scale_bias.z,
        clip.y * sv.ndc_scale_bias.y + clip.w * sv.ndc_scale_bias.w,
        clip.z,
        clip.w);
}
