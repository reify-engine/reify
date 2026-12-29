#version 460
#extension GL_GOOGLE_include_directive : require
#include "vfx_common.glsl"

layout(set = 0, binding = 0) uniform FrameBlock {
    VfxFrameUboGpu ubo;
};
layout(std430, set = 0, binding = 1) readonly buffer ParticleBuf {
    VfxParticleInstanceGpu particles[];
};

layout(location = 0) out vec2 outQuadUv;
layout(location = 1) flat out vec4 outColor;
layout(location = 2) flat out vec4 outAnimSoft;
layout(location = 3) flat out uvec4 outMeta;

const vec2 kQuadOffsets[6] = vec2[6](
    vec2(-1.0, -1.0),
    vec2( 1.0, -1.0),
    vec2( 1.0,  1.0),
    vec2(-1.0, -1.0),
    vec2( 1.0,  1.0),
    vec2(-1.0,  1.0)
);

void main() {
    uint pidx = uint(gl_InstanceIndex);
    VfxParticleInstanceGpu p = particles[pidx];
    vec2 corner = kQuadOffsets[gl_VertexIndex % 6];

    float size = p.pos_size.w;
    if (size <= 1e-5 || p.color_rgba.a <= 1e-4) {
        gl_Position = vec4(2.0, 2.0, 0.0, 1.0); // Degenerate cull
        outQuadUv = vec2(0.0);
        outColor = vec4(0.0);
        outAnimSoft = vec4(0.0);
        outMeta = p.meta;
        return;
    }

    // Velocity-aligned billboard elongation when vel_stretch (anim_soft.w) > 0, else rotated square billboard
    vec2 rcorner;
    float stretch = p.anim_soft.w;
    if (stretch > 1e-4 && p.meta.w != 0u) {
        vec3 vdir = vfx_unpack_oct_dir(p.meta.w);
        vec2 proj_v = vec2(dot(vdir, ubo.cam_right_far.xyz), dot(vdir, ubo.cam_up_time.xyz));
        float plen = length(proj_v);
        if (plen > 1e-4) {
            vec2 axis_along = proj_v / plen;
            vec2 axis_perp  = vec2(-axis_along.y, axis_along.x);
            float elong = 1.0 + min(stretch, 16.0);
            rcorner = axis_perp * corner.x + axis_along * (corner.y * elong);
        } else {
            float ang = p.anim_soft.x;
            float cs = cos(ang);
            float sn = sin(ang);
            rcorner = vec2(corner.x * cs - corner.y * sn, corner.x * sn + corner.y * cs);
        }
    } else {
        float ang = p.anim_soft.x;
        float cs = cos(ang);
        float sn = sin(ang);
        rcorner = vec2(corner.x * cs - corner.y * sn, corner.x * sn + corner.y * cs);
    }

    vec3 wp = p.pos_size.xyz
            + ubo.cam_right_far.xyz * (rcorner.x * size)
            + ubo.cam_up_time.xyz   * (rcorner.y * size);

    gl_Position = ubo.view_proj * vec4(wp, 1.0);
    outQuadUv   = corner; // [-1, +1]^2
    outColor    = p.color_rgba;
    outAnimSoft = p.anim_soft;
    outMeta     = p.meta;
}
