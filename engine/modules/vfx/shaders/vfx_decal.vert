#version 460
#extension GL_GOOGLE_include_directive : require
#include "vfx_common.glsl"

layout(set = 0, binding = 0) uniform FrameBlock {
    VfxFrameUboGpu ubo;
};
layout(std430, set = 0, binding = 1) readonly buffer DecalBuf {
    VfxDecalGpu decals[];
};

layout(location = 0) in vec3 inUnitCubePos; // [-0.5, +0.5]^3

layout(location = 0) flat out uint outDecalIdx;

void main() {
    uint didx = uint(gl_InstanceIndex);
    VfxDecalGpu d = decals[didx];
    vec4 wp = d.world_from_decal * vec4(inUnitCubePos, 1.0);
    gl_Position = ubo.view_proj * wp;
    outDecalIdx = didx;
}
