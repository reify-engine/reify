#version 460
#extension GL_GOOGLE_include_directive : require
#include "t1_common.glsl"

// engine/modules/gfx/shaders/t1_translucent.vert
// Forward translucent vertex shader for Vulkan T1/T2 (AlphaBlend & WeightedOit).
// Uses gl_InstanceIndex = SoA instance slot index (passed via firstInstance).

layout(set = 0, binding = 0) uniform FrameBlock {
    T1FrameUbo ubo;
};
layout(std430, set = 0, binding = 1) readonly buffer SceneXformsBuf {
    AeMat3x4Gpu sceneXforms[];
};
layout(std430, set = 0, binding = 4) readonly buffer SceneMetasBuf {
    AeGpuInstanceMetaGpu sceneMetas[];
};

layout(location = 0) in vec4 inPosU;
layout(location = 1) in vec4 inNormV;
layout(location = 2) in vec4 inTangent;
layout(location = 3) in uint inMatIdx;
layout(location = 4) in float inRoughScale;
layout(location = 5) in float inMetalScale;
layout(location = 6) in float inAo;

layout(location = 0) out vec3 outWorldPos;
layout(location = 1) out vec3 outWorldNrm;
layout(location = 2) out vec4 outWorldTan;
layout(location = 3) out vec2 outUv;
layout(location = 4) flat out uint outMatIdx;
layout(location = 5) flat out uint outObjectId;
layout(location = 6) out vec3 outScaleAo;
layout(location = 7) flat out vec4 outInstTint;
layout(location = 8) flat out uint outInstFlags;

void main() {
    uint slot = uint(gl_InstanceIndex);
    mat4 model = ae_mat3x4_to_mat4(sceneXforms[slot]);
    AeGpuInstanceMetaGpu meta = sceneMetas[slot];

    vec4 wp = model * vec4(inPosU.xyz, 1.0);
    mat3 m3 = mat3(model);
    mat3 nmat = t1_normal_mat3(m3);
    vec3 wn = nmat * inNormV.xyz;
    float nl = length(wn);
    wn = (nl > 1e-6) ? (wn / nl) : vec3(0.0, 1.0, 0.0);

    vec3 wt = m3 * inTangent.xyz;
    float tl = length(wt);
    wt = (tl > 1e-6) ? (wt / tl) : vec3(1.0, 0.0, 0.0);

    gl_Position  = ubo.view_proj * wp;
    outWorldPos  = wp.xyz;
    outWorldNrm  = wn;
    outWorldTan  = vec4(wt, inTangent.w);
    outUv        = vec2(inPosU.w, inNormV.w);
    outMatIdx    = (meta.material_override != T1_INVALID_INDEX) ? meta.material_override : inMatIdx;
    outObjectId  = meta.object_id;
    outScaleAo   = vec3(inRoughScale, inMetalScale, inAo);
    outInstTint  = ae_unpack_tint(meta);
    outInstFlags = meta.flags;
}
