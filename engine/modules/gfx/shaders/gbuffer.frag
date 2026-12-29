#version 460
#extension GL_GOOGLE_include_directive : require
#include "common.glsl"

layout(set = 0, binding = 0) uniform FrameBlock {
    GpuFrameUbo ubo;
};

layout(location = 0) in vec3 inWorldPos;
layout(location = 1) in vec3 inWorldNrm;
layout(location = 2) in vec3 inWorldTan;
layout(location = 3) in vec2 inUV;
layout(location = 4) flat in uint inMatId;
layout(location = 5) flat in uint inObjectId;

layout(location = 0) out vec4 rtWorldPosDepth; // RGBA32F
layout(location = 1) out vec4 rtNormalRough;   // RGBA16F
layout(location = 2) out vec4 rtAlbedoMetal;   // RGBA16F
layout(location = 3) out vec4 rtEmissiveMat;   // RGBA16F
layout(location = 4) out uint rtObjectId;      // R32_UINT

void main() {
    SurfaceMaterial sm = eval_material(inWorldPos, inWorldNrm, inWorldTan, inMatId, ubo);
    float dist = length(inWorldPos - ubo.cam_pos.xyz);
    rtWorldPosDepth = vec4(inWorldPos, dist);
    rtNormalRough   = vec4(sm.N, sm.rough);
    rtAlbedoMetal   = vec4(sm.albedo, sm.metal);
    rtEmissiveMat   = vec4(sm.emissive, float(inMatId));
    rtObjectId      = inObjectId;
}
