#version 460
#extension GL_GOOGLE_include_directive : require
#extension GL_EXT_nonuniform_qualifier : require
#include "t2_t3_common.glsl"

// engine/modules/gfx/shaders/t2_visbuf.frag
// Writes compact 32-bit Visibility Buffer ID (25-bit global instance-meshlet + 7-bit primitive)
// with consistent single-sided backface culling and AlphaMask cutout discard!

layout(std430, set = 0, binding = 11) readonly buffer MaterialBuf {
    T1PbrMaterial materials[];
};
layout(set = 0, binding = 12) uniform sampler2D uTextures[];

layout(location = 0) flat in uint inVisId;
layout(location = 1) in vec2 inUv;
layout(location = 2) flat in uint inMatIdx;
layout(location = 3) flat in vec4 inInstTint;

layout(location = 0) out uint outVisId;

#ifdef AE_INSPECT
layout(r32ui, set = 1, binding = 0) uniform uimage2D uInspectOverdraw;
#endif

void main() {
    T1PbrMaterial mat = materials[inMatIdx];
    if (mat.custom_pad != 0u) {
        discard;
    }
    if (!gl_FrontFacing && (mat.flags & T1_MAT_FLAG_DOUBLE_SIDED) == 0u) {
        discard;
    }
    const bool is_alpha_mask = (mat.blend_mode == 1u) || ((mat.flags & T1_MAT_FLAG_ALPHA_MASK) != 0u);
    if (is_alpha_mask) {
        float tex_a = 1.0;
        if (mat.tex_indices.x != T1_INVALID_INDEX && mat.tex_indices.x < T1_MAX_TEXTURES) {
            tex_a = texture(uTextures[nonuniformEXT(mat.tex_indices.x)], inUv).a;
        }
        float alpha = tex_a * mat.base_color_factor.a * inInstTint.a;
        if (alpha < mat.emissive_alpha.a) {
            discard;
        }
    }

    outVisId = inVisId;
#ifdef AE_INSPECT
    imageAtomicAdd(uInspectOverdraw, ivec2(gl_FragCoord.xy), 1u);
#endif
}
