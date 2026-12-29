#version 460
#extension GL_GOOGLE_include_directive : require
#include "common.glsl"

// P0-07 Vulkan 1.4 Skinned Character + Weapon + Arena Floor PBR Vertex Shader
// Reads GPU-skinned output vertices directly from skin_dqs.comp SSBO (0 CPU readback/upload!)

layout(set = 0, binding = 0) uniform FrameBlock {
    GpuFrameUbo ubo;
};

struct SkinnedVertex {
    vec4 pos_u;
    vec4 nrm_v;
    vec4 tan_sign;
};

layout(std430, set = 0, binding = 1) readonly buffer SkinnedVertsBuf {
    SkinnedVertex verts[];
};

layout(push_constant) uniform DrawPC {
    mat4 model;
    uint use_textures; // 1 = GLB 2K PBR textures, 0 = procedural basalt floor from common.glsl
    uint has_emissive;
    uint mat_id;
    uint pad0;
};

layout(location = 0) out vec3 outWorldPos;
layout(location = 1) out vec3 outWorldNrm;
layout(location = 2) out vec4 outWorldTan;
layout(location = 3) out vec2 outUv;

void main() {
    SkinnedVertex v = verts[gl_VertexIndex];
    vec4 wp = model * vec4(v.pos_u.xyz, 1.0);
    mat3 nmat = mat3(model);
    outWorldPos = wp.xyz;
    outWorldNrm = normalize(nmat * v.nrm_v.xyz);
    outWorldTan = vec4(normalize(nmat * v.tan_sign.xyz), v.tan_sign.w);
    outUv       = vec2(v.pos_u.w, v.nrm_v.w);
    gl_Position = ubo.view_proj * wp;
}
