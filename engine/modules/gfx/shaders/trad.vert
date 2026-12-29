#version 460
#extension GL_GOOGLE_include_directive : require
#include "common.glsl"

layout(push_constant) uniform TradPC {
    uint pc_instance_id;
};

layout(set = 0, binding = 0) uniform FrameBlock {
    GpuFrameUbo ubo;
};
layout(std430, set = 0, binding = 1) readonly buffer InstancesBuf {
    GpuInstance instances[];
};

layout(location = 0) in vec4 inPosU;
layout(location = 1) in vec4 inNrmV;
layout(location = 2) in vec4 inTanMat;

layout(location = 0) out vec3 outWorldPos;
layout(location = 1) out vec3 outWorldNrm;
layout(location = 2) out vec3 outWorldTan;
layout(location = 3) out vec2 outUV;
layout(location = 4) flat out uint outMatId;
layout(location = 5) flat out uint outObjectId;

void main() {
    GpuInstance inst = instances[pc_instance_id];
    vec4 wp = inst.model * vec4(inPosU.xyz, 1.0);
    gl_Position = ubo.view_proj * wp;

    mat3 nrm_mat = mat3(inst.model);
    outWorldPos = wp.xyz;
    outWorldNrm = normalize(nrm_mat * inNrmV.xyz);
    outWorldTan = normalize(nrm_mat * inTanMat.xyz);
    outUV       = vec2(inPosU.w, inNrmV.w);
    outMatId    = (inst.material_override != 0xFFFFFFFFu) ? inst.material_override : uint(inTanMat.w + 0.5);
    outObjectId = pc_instance_id;
}
