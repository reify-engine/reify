#version 460
#extension GL_GOOGLE_include_directive : require
#include "t1_common.glsl"

// engine/modules/gfx/shaders/t1_raster.vert
// T1 First-Class Non-Mesh-Shader Indexed Indirect Raster Vertex Shader.
// Reads unified 64-byte ReifyVertex directly (identical for procedural, GPU-skinned, and glTF 2.0/GLB meshes).

layout(set = 0, binding = 0) uniform FrameBlock {
    T1FrameUbo ubo;
};
layout(std430, set = 0, binding = 1) readonly buffer SceneXformBuf {
    AeMat3x4Gpu sceneXforms[];
};
layout(std430, set = 0, binding = 4) readonly buffer SceneMetaBuf {
    AeGpuInstanceMetaGpu sceneMetas[];
};
layout(std430, set = 0, binding = 5) readonly buffer VisibleMainBuf {
    uint visibleMainIndices[];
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
layout(location = 5) flat out uint outObjectId;
layout(location = 6) out vec3 outScaleAo;      // x=rough_scale, y=metal_scale, z=ao
layout(location = 7) flat out vec4 outInstTint;
layout(location = 8) flat out uint outInstFlags;
#ifdef AE_INSPECT
layout(location = 9) flat out uint outDrawIdx;
#endif
layout(location = 10) out vec3 outLocalPos;
layout(location = 11) out vec3 outLocalNrm;

void main() {
    uint slot = visibleMainIndices[gl_InstanceIndex];
    mat4 model = ae_mat3x4_to_mat4(sceneXforms[slot]);
    AeGpuInstanceMetaGpu meta = sceneMetas[slot];
    vec4 wp = model * vec4(inPosU.xyz, 1.0);
    mat3 m3   = mat3(model);
    mat3 nmat = t1_normal_mat3(m3);

    vec3 wn = nmat * inNormV.xyz;
    float nl = length(wn);
    wn = (nl > 1e-6) ? (wn / nl) : vec3(0.0, 1.0, 0.0);

    vec3 wt = m3 * inTangent.xyz;
    float tl = length(wt);
    wt = (tl > 1e-6) ? (wt / tl) : vec3(1.0, 0.0, 0.0);

    outWorldPos  = wp.xyz;
    outWorldNrm  = wn;
    outWorldTan  = vec4(wt, inTangent.w);
    outUv        = vec2(inPosU.w, inNormV.w);
    outMatIdx    = (meta.material_override != T1_INVALID_INDEX) ? meta.material_override : inMatIdx;
    outObjectId  = meta.object_id;
    outScaleAo   = vec3(inRoughScale, inMetalScale, inAo);
    outInstTint  = ae_unpack_tint(meta);
    outInstFlags = meta.flags;
#ifdef AE_INSPECT
    outDrawIdx   = meta.draw_index;
#endif
    outLocalPos  = inPosU.xyz;
    float lnl    = length(inNormV.xyz);
    outLocalNrm  = (lnl > 1e-6) ? (inNormV.xyz / lnl) : vec3(0.0, 1.0, 0.0);

    gl_Position = ubo.view_proj * wp;
}
