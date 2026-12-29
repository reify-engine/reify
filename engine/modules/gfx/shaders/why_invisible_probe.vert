#version 460
#extension GL_GOOGLE_include_directive : require
#include "t1_common.glsl"

// engine/modules/gfx/shaders/why_invisible_probe.vert
// Stage-B Hardware Raster Occlusion Probe Vertex Shader (T1 / T2 / T3 shared).
// Re-submits ONLY the queried draw_index against the completed frame's Reversed-Z depth & PackedID targets.

layout(push_constant) uniform WhyProbePC {
    uint pc_draw_index;
    uint pc_probe_slot;
};

layout(set = 0, binding = 0) uniform FrameBlock {
    T1FrameUbo ubo;
};
layout(std430, set = 0, binding = 1) readonly buffer SceneXformBuf {
    AeMat3x4Gpu sceneXforms[];
};
layout(std430, set = 0, binding = 4) readonly buffer SceneMetaBuf {
    AeGpuInstanceMetaGpu sceneMetas[];
};

layout(location = 0) in vec4  inPosU;
layout(location = 1) in vec4  inNormV;
layout(location = 2) in vec4  inTangent;
layout(location = 3) in uint  inMatIdx;
layout(location = 4) in float inRoughScale;
layout(location = 5) in float inMetalScale;
layout(location = 6) in float inAo;

layout(location = 0) out vec3 outWorldPos;
layout(location = 1) out vec2 outUv;
layout(location = 2) flat out uint outMatIdx;
layout(location = 3) flat out vec4 outInstTint;

void main() {
    uint slot = pc_draw_index;
    mat4 model = ae_mat3x4_to_mat4(sceneXforms[slot]);
    AeGpuInstanceMetaGpu meta = sceneMetas[slot];
    vec4 wp = model * vec4(inPosU.xyz, 1.0);

    outWorldPos = wp.xyz;
    outUv       = vec2(inPosU.w, inNormV.w);
    outMatIdx   = (meta.material_override != T1_INVALID_INDEX) ? meta.material_override : inMatIdx;
    outInstTint = ae_unpack_tint(meta);

    gl_Position = ubo.view_proj * wp;
}
