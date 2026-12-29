#version 460
#extension GL_GOOGLE_include_directive : require
#extension GL_EXT_nonuniform_qualifier : require
#include "t1_common.glsl"

// engine/modules/gfx/shaders/t1_csm_shadow.frag
// Depth-only shadow pass fragment shader (shared by CSM and Local Shadow Atlas) with AlphaMask cutout testing.

layout(std430, set = 0, binding = 2) readonly buffer MaterialBuf {
    T1PbrMaterial materials[];
};
layout(set = 0, binding = 3) uniform sampler2D uTextures[];

layout(location = 0) in vec2 inUv;
layout(location = 1) flat in uint inMatIdx;
layout(location = 2) flat in vec4 inInstTint;

void main() {
    T1PbrMaterial mat = materials[inMatIdx];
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
}
