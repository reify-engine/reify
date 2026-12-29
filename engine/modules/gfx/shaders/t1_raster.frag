#version 460
#extension GL_GOOGLE_include_directive : require
#extension GL_EXT_nonuniform_qualifier : require
#include "t1_common.glsl"
#define AE_SURF_SSBO_BINDING 7
#include "t1_surf_eval.glsl"

// engine/modules/gfx/shaders/t1_raster.frag
// Thin G-Buffer + exact per-pixel ObjectID rasterizer for T1 Indexed Indirect path.
// Supports 256B ae::surf real-time object-local procedural surface evaluation +
// exact Mikkelsen surface-gradient normal perturbation (0.000 texture swimming, 0 diagonal normal bias).

layout(set = 0, binding = 0) uniform FrameBlock {
    T1FrameUbo ubo;
};
layout(std430, set = 0, binding = 2) readonly buffer MaterialBuf {
    T1PbrMaterial materials[];
};
layout(set = 0, binding = 3) uniform sampler2D uTextures[];

layout(location = 0) in vec3 inWorldPos;
layout(location = 1) in vec3 inWorldNrm;
layout(location = 2) in vec4 inWorldTan;
layout(location = 3) in vec2 inUv;
layout(location = 4) flat in uint inMatIdx;
layout(location = 5) flat in uint inObjectId;
layout(location = 6) in vec3 inScaleAo;
layout(location = 7) flat in vec4 inInstTint;
layout(location = 8) flat in uint inInstFlags;
#ifdef AE_INSPECT
layout(location = 9) flat in uint inDrawIdx;
layout(r32ui, set = 1, binding = 0) uniform uimage2D uInspectOverdraw;
#endif
layout(location = 10) in vec3 inLocalPos;
layout(location = 11) in vec3 inLocalNrm;

layout(location = 0) out vec4 outAlbedoMetal; // rgb=linear albedo, a=metallic
layout(location = 1) out vec4 outNormalRough; // xyz=world normal, a=roughness
layout(location = 2) out vec4 outEmissiveAo;  // rgb=emissive, a=packed(ao,clearcoat,sss,sheen,flags)
layout(location = 3) out uint outObjectId;    // R32_UINT full lossless 32-bit instance object_id (0=sky)
#ifdef AE_INSPECT
layout(location = 4) out uint outInspectPackedId; // 32-bit lossless (bit31=0 3D | bits0..30=draw_idx+1)
#endif

void main() {
    T1PbrMaterial mat = materials[inMatIdx];

    // Custom material shader slots (1..16 when active) are rendered in the dedicated custom material pass.
    if (mat.custom_pad != 0u) {
        discard;
    }

    // Honor T1_MAT_FLAG_DOUBLE_SIDED consistently across all opaque single-sided materials.
    if (!gl_FrontFacing && (mat.flags & T1_MAT_FLAG_DOUBLE_SIDED) == 0u) {
        discard;
    }

    vec4 baseSample = vec4(1.0);
    if (mat.tex_indices.x != T1_INVALID_INDEX && mat.tex_indices.x < T1_MAX_TEXTURES) {
        vec4 s = texture(uTextures[nonuniformEXT(mat.tex_indices.x)], inUv);
        baseSample = vec4(t1_srgb_to_linear(s.rgb), s.a);
    }

    vec4 rgba = baseSample * mat.base_color_factor * inInstTint;
    const bool is_alpha_mask = (mat.blend_mode == 1u) || ((mat.flags & T1_MAT_FLAG_ALPHA_MASK) != 0u);
    if (is_alpha_mask && rgba.a < mat.emissive_alpha.a) {
        discard;
    }

    vec3 N = normalize(inWorldNrm);
    vec3 localN = normalize(inLocalNrm);
    if (!gl_FrontFacing && (mat.flags & T1_MAT_FLAG_DOUBLE_SIDED) != 0u) {
        N = -N;
        localN = -localN;
    }
    vec3 T_raw = inWorldTan.xyz - N * dot(inWorldTan.xyz, N);
    float tl = length(T_raw);
    vec3 T = (tl > 1e-5) ? (T_raw / tl) : normalize(cross(abs(N.y) < 0.9 ? vec3(0,1,0) : vec3(1,0,0), N));
    vec3 B = cross(N, T) * (inWorldTan.w < 0.0 ? -1.0 : 1.0);

    if (mat.tex_indices.y != T1_INVALID_INDEX && mat.tex_indices.y < T1_MAX_TEXTURES) {
        vec3 nTS = texture(uTextures[nonuniformEXT(mat.tex_indices.y)], inUv).rgb * 2.0 - 1.0;
        nTS.xy *= mat.pbr_factors.z;
        nTS.z = max(nTS.z, 0.1);
        N = normalize(T * nTS.x + B * nTS.y + N * nTS.z);
    }

    bool useGeoAttrs = (mat.flags & (T1_MAT_FLAG_SURF_PROGRAM | T1_MAT_FLAG_GEO_VERTEX_ATTRS)) != 0u;
    float roughScale = useGeoAttrs ? 1.0 : inScaleAo.x;
    float metalScale = useGeoAttrs ? 1.0 : inScaleAo.y;
    float ao         = clamp(inScaleAo.z, 0.05, 1.0);

    float rough     = clamp(mat.pbr_factors.y * roughScale, 0.04, 0.98);
    float metal     = clamp(mat.pbr_factors.x * metalScale, 0.0, 1.0);
    float clearcoat = clamp(mat.clearcoat, 0.0, 1.0);
    float sss       = 0.0;
    float sheen     = 0.0;

    if (mat.tex_indices.z != T1_INVALID_INDEX && mat.tex_indices.z < T1_MAX_TEXTURES) {
        vec3 orm = texture(uTextures[nonuniformEXT(mat.tex_indices.z)], inUv).rgb;
        ao    = clamp(mix(1.0, orm.r, mat.pbr_factors.w) * inScaleAo.z, 0.05, 1.0);
        rough = clamp(orm.g * mat.pbr_factors.y * roughScale, 0.04, 0.98);
        metal = clamp(orm.b * mat.pbr_factors.x * metalScale, 0.0, 1.0);
    }

    vec3 albedo   = rgba.rgb;
    vec3 emissive = mat.emissive_alpha.rgb;
    if (mat.tex_indices.w != T1_INVALID_INDEX && mat.tex_indices.w < T1_MAX_TEXTURES) {
        vec3 es = t1_srgb_to_linear(texture(uTextures[nonuniformEXT(mat.tex_indices.w)], inUv).rgb);
        emissive *= es;
    }

    // Track surface height & strength for uniform-control-flow Mikkelsen surface-gradient normal mapping!
    float bumpHeight   = 0.0;
    float bumpStrength = 0.0;

    if ((mat.flags & T1_MAT_FLAG_SURF_PROGRAM) != 0u) {
        float geoCurv  = inScaleAo.x;
        float geoThick = clamp(inScaleAo.y, 0.0, 1.0);
        float geoAo    = clamp(inScaleAo.z, 0.05, 1.0);
        AeSurfOutGpu sv = ae_eval_surf_program_idx(
            inMatIdx,
            inLocalPos, localN, inWorldPos, N,
            geoCurv, geoAo, geoThick);
        albedo       = sv.albedo * inInstTint.rgb;
        rough        = clamp(sv.roughness, 0.04, 0.98);
        metal        = clamp(sv.metallic, 0.0, 1.0);
        clearcoat    = clamp(max(clearcoat, sv.clearcoat), 0.0, 1.0);
        sss          = clamp(sv.sss_strength, 0.0, 1.0);
        sheen        = clamp(sv.sheen, 0.0, 1.0);
        emissive    += sv.emissive;
        bumpHeight   = sv.height * sv.height_scale;
        bumpStrength = sv.normal_strength;
    } else if ((mat.flags & T1_MAT_FLAG_MICRO_DETAIL) != 0u && mat.detail_strength > 0.001) {
        // Object-local micro-detail (eliminates world-space texture swimming & scalar-height normal bias!)
        float sc = max(mat.detail_scale, 0.1);
        float d  = ae_micro_detail_height(inLocalPos, sc) * mat.detail_strength;
        albedo       = max(albedo * (1.0 + d * 0.45), vec3(0.005));
        rough        = clamp(rough + d * 0.18, 0.04, 0.98);
        bumpHeight   = d * 0.025;
        bumpStrength = 1.0;
    }

    // Uniform-control-flow Mikkelsen Surface-Gradient Bump Mapping (zero extra noise taps, exact -grad(h) projection!)
    vec3 dPosX = dFdx(inWorldPos);
    vec3 dPosY = dFdy(inWorldPos);
    float dHx  = dFdx(bumpHeight);
    float dHy  = dFdy(bumpHeight);
    if (bumpStrength > 1e-4) {
        vec3 r1 = cross(dPosY, N);
        vec3 r2 = cross(N, dPosX);
        float det = dot(dPosX, r1);
        if (abs(det) > 1e-10) {
            vec3 surfGrad = (r1 * dHx + r2 * dHy) / det;
            surfGrad -= N * dot(surfGrad, N);
            float gLen = length(surfGrad);
            if (gLen > 3.5) surfGrad *= (3.5 / gLen);
            N = normalize(N - bumpStrength * surfGrad);
        }
    }

    const bool cast_sh    = (inInstFlags & T1_INST_FLAG_CAST_SHADOW) != 0u;
    const bool recv_sh    = t1_inst_receives_shadow(inInstFlags);
    const bool is_terrain = (inInstFlags & T1_INST_FLAG_IS_TERRAIN) != 0u;

    outAlbedoMetal = vec4(albedo, metal);
    outNormalRough = vec4(N, rough);
    outEmissiveAo  = vec4(emissive, t1_pack_emissive_ao_aux_ex(ao, clearcoat, sss, sheen, cast_sh, recv_sh, is_terrain, false));
    outObjectId    = inObjectId;
#ifdef AE_INSPECT
    outInspectPackedId = (inDrawIdx + 1u) & 0x7FFFFFFFu;
    imageAtomicAdd(uInspectOverdraw, ivec2(gl_FragCoord.xy), 1u);
#endif
}
