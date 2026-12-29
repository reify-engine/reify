#version 460
#extension GL_GOOGLE_include_directive : require
#include "t2_t3_common.glsl"

// engine/modules/gfx/shaders/t3_translucent.vert
// Forward Translucent / Water Vertex Shader consuming unified 64B ReifyVertex.

layout(set = 0, binding = 0) uniform FrameBlock {
    T1FrameUbo ubo;
};
layout(std430, set = 0, binding = 2) readonly buffer InstanceBuf {
    T1InstanceGpu instances[];
};

layout(location = 0) in vec4  inPosU;
layout(location = 1) in vec4  inNormV;
layout(location = 2) in vec4  inTangent;
layout(location = 3) in uint  inMatIdx;
layout(location = 4) in float inRoughScale;
layout(location = 5) in float inMetalScale;
layout(location = 6) in float inAo;

layout(location = 0) out vec3 outWorldPos;
layout(location = 1) out vec3 outWorldNrm;
layout(location = 2) out vec4 outWorldTan;
layout(location = 3) out vec2 outUv;
layout(location = 4) flat out uint outMatIdx;
layout(location = 5) flat out vec4 outInstTint;
#ifdef AE_INSPECT
layout(location = 6) flat out uint outDrawIdx;
#endif

void main() {
    T1InstanceGpu inst = instances[gl_InstanceIndex];
    vec4 wp = inst.model * vec4(inPosU.xyz, 1.0);
    mat3 m3   = mat3(inst.model);
    mat3 nmat = t1_normal_mat3(m3);

    vec3 wn = nmat * inNormV.xyz;
    wn = (length(wn) > 1e-6) ? normalize(wn) : vec3(0.0, 1.0, 0.0);
    vec3 wt = m3 * inTangent.xyz;
    wt = (length(wt) > 1e-6) ? normalize(wt) : vec3(1.0, 0.0, 0.0);

    outWorldPos = wp.xyz;
    outWorldNrm = wn;
    outWorldTan = vec4(wt, inTangent.w);
    outUv       = vec2(inPosU.w, inNormV.w);
    outMatIdx   = (inst.material_override != T1_INVALID_INDEX) ? inst.material_override : inMatIdx;
    outInstTint = inst.color_tint;
#ifdef AE_INSPECT
    outDrawIdx  = uint(gl_InstanceIndex);
#endif

    gl_Position = ubo.view_proj * wp;
}
