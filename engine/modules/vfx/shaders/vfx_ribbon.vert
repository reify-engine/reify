#version 460
#extension GL_GOOGLE_include_directive : require
#include "vfx_common.glsl"

layout(set = 0, binding = 0) uniform FrameBlock {
    VfxFrameUboGpu ubo;
};

layout(location = 0) in vec4  inPosU;
layout(location = 1) in vec4  inColor;
layout(location = 2) in vec4  inParams; // x=v [0..1], y=soft_radius_m, z=age_norm, w=glow_boost
layout(location = 3) in uvec4 inMeta;   // x=style, y=causal_slot, z=ribbon_id, w=flags

layout(location = 0) out vec2  outUv;
layout(location = 1) out vec4  outColor;
layout(location = 2) out vec4  outParams;
layout(location = 3) flat out uvec4 outMeta;

void main() {
    gl_Position = ubo.view_proj * vec4(inPosU.xyz, 1.0);
    outUv       = vec2(inPosU.w, inParams.x);
    outColor    = inColor;
    outParams   = inParams;
    outMeta     = inMeta;
}
