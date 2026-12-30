// engine/modules/vfx/src/vfx_renderer_metal.mm — Apple Metal T1 3-Pass VFX Renderer
// Exact 3-pass parity with Vulkan `VfxRenderer` (`vfx_decal`, `vfx_particle`, `vfx_ribbon`, `vfx_wboit_comp.comp:50-87`):
//   - Pass 1: Reversed-Z Depth-Projected Decals (Metal Y-up NDC world reconstruction + oct world normal / depth fallback)
//   - Pass 2: Weighted Blended Order-Independent Transparency (McGuire & Bavoil) + Soft Particles (Particles + Ribbons)
//   - Pass 3: Fullscreen Compute Composite (`reveal = exp(-min(log_reveal, 32.0))`, ACES shoulder `smoothstep(0.65, 1.8, max_c)`, NaN/Inf guard)
// Zero host libm transcendental calls (`lint_det_math.sh` clean).

#include "ae/vfx/vfx_renderer.hpp"
#include "ae/core/det_math.hpp"
#include "ae/core/prng.hpp"

#import <Foundation/Foundation.h>
#import <Metal/Metal.h>

#include <algorithm>
#include <array>
#include <chrono>
#include <cstring>
#include <string>
#include <vector>

namespace ae::vfx {

using namespace ae::gfx;

namespace {

constexpr uint32_t kVfxMetalFlagHasOctnNormal = 1u << 3;

constexpr float kUnitCubeVerts[24] = {
    -0.5f, -0.5f, -0.5f,   0.5f, -0.5f, -0.5f,   0.5f,  0.5f, -0.5f,  -0.5f,  0.5f, -0.5f,
    -0.5f, -0.5f,  0.5f,   0.5f, -0.5f,  0.5f,   0.5f,  0.5f,  0.5f,  -0.5f,  0.5f,  0.5f,
};
constexpr uint32_t kUnitCubeIndices[36] = {
    0, 2, 1, 0, 3, 2,  // -Z
    4, 5, 6, 4, 6, 7,  // +Z
    0, 1, 5, 0, 5, 4,  // -Y
    2, 3, 7, 2, 7, 6,  // +Y
    0, 4, 7, 0, 7, 3,  // -X
    1, 2, 6, 1, 6, 5,  // +X
};

static const char* const kVfxMetalShaderSource = R"MSL(
#include <metal_stdlib>
using namespace metal;

constant uint VFX_FLAG_IS_ORTHO         = 1u << 0;
constant uint VFX_FLAG_INSPECT_ACTIVE   = 1u << 1;
constant uint VFX_FLAG_DISABLE_SOFT     = 1u << 2;
constant uint VFX_FLAG_HAS_OCTN_NORMAL  = 1u << 3;

struct VfxFrameUboGpu {
    float4x4 view;
    float4x4 proj;
    float4x4 view_proj;
    float4x4 inv_view_proj;
    float4   cam_pos_near;    // xyz=cam_pos, w=z_near
    float4   cam_right_far;   // xyz=cam_right, w=z_far
    float4   cam_up_time;     // xyz=cam_up, w=time_sec
    float4   sun_dir_int;     // xyz=sun_dir, w=sun_intensity
    float4   ambient_rgb_pad; // rgb=linear scene ambient, w=pad
    uint4    dims_flags;      // x=w, y=h, z=base_vfx_draw_index, w=flags
};

struct VfxParticleInstanceGpu {
    float4 pos_size;    // xyz=world pos, w=half-size
    float4 color_rgba;  // linear HDR rgb, alpha
    float4 anim_soft;   // x=rot_rad, y=soft_radius_m, z=age_norm, w=vel_stretch
    uint4  meta;        // x=style, y=causal_slot, z=emitter_id, w=flags/oct_dir
};

struct VfxRibbonVertexGpu {
    float4 pos_u;       // xyz=world pos, w=u along trail
    float4 color_rgba;  // linear HDR rgb, alpha
    float4 params;      // x=v [0..1], y=soft_radius_m, z=age_norm, w=glow_boost
    uint4  meta;        // x=style, y=causal_slot, z=ribbon_id, w=flags
};

struct VfxDecalGpu {
    float4x4 world_from_decal;
    float4x4 world_to_decal;
    float4   decal_normal_fade; // xyz=unit proj normal, w=normal_fade_cos
    float4   albedo_rgba;       // rgb=albedo, a=effective opacity
    float4   emissive_rough;    // rgb=emissive, w=roughness_mod
    uint4    meta;              // x=pattern, y=causal_slot, z=decal_id, w=seed
};

static inline float vfx_linear_depth(float revz, float z_near, float z_far, bool is_ortho) {
    if (is_ortho) {
        return mix(z_far, z_near, clamp(revz, 0.0f, 1.0f));
    }
    return (z_near * z_far) / max(z_near + revz * (z_far - z_near), 1e-6f);
}

// Metal Y-up NDC: uv=(0,0) top-left maps to ndc=(-1,+1), uv=(1,1) bottom-right maps to ndc=(+1,-1).
static inline float3 vfx_reconstruct_world_mtl(float2 uv, float revz, float4x4 inv_vp) {
    float4 clip = float4(uv.x * 2.0f - 1.0f, 1.0f - uv.y * 2.0f, revz, 1.0f);
    float4 w = inv_vp * clip;
    float sgn = (w.w < 0.0f) ? -1.0f : 1.0f;
    return (w.xyz / max(abs(w.w), 1e-6f)) * sgn;
}

static inline float vfx_soft_particle_fade(float d_scene, float d_part, float soft_radius, bool disable_soft) {
    if (disable_soft || soft_radius <= 1e-4f) return 1.0f;
    float t = clamp((d_scene - d_part) / soft_radius, 0.0f, 1.0f);
    return t * t * (3.0f - 2.0f * t);
}

static inline float vfx_wboit_weight(float lin_z, float alpha) {
    float z_scaled = clamp(lin_z * 0.12f, 0.05f, 8.0f);
    float w = alpha * (16.0f / (1.0f + z_scaled * z_scaled * z_scaled));
    return clamp(w, 0.005f, 16.0f);
}

static inline float3 vfx_unpack_oct_dir(uint packed) {
    float2 f = float2(float(packed & 0xFFFFu), float((packed >> 16u) & 0xFFFFu)) * (2.0f / 65535.0f) - 1.0f;
    float3 v = float3(f.x, f.y, 1.0f - abs(f.x) - abs(f.y));
    if (v.z < 0.0f) {
        float2 sgn = float2(v.x >= 0.0f ? 1.0f : -1.0f, v.y >= 0.0f ? 1.0f : -1.0f);
        v.xy = (1.0f - abs(v.yx)) * sgn;
    }
    float l = length(v);
    return (l > 1e-6f) ? (v / l) : float3(0.0f, 1.0f, 0.0f);
}

// Matches t1_metal.mm `t1_unpack_octn_from_u32` (12-bit + 12-bit octahedral world normal)
static inline float3 vfx_unpack_octn_from_u32(uint packed) {
    float ox = (float(packed & 0xFFFu) / 4095.0f) * 2.0f - 1.0f;
    float oy = (float((packed >> 12u) & 0xFFFu) / 4095.0f) * 2.0f - 1.0f;
    float3 v = float3(ox, oy, 1.0f - abs(ox) - abs(oy));
    if (v.z < 0.0f) {
        float2 s = float2(v.x >= 0.0f ? 1.0f : -1.0f, v.y >= 0.0f ? 1.0f : -1.0f);
        v.xy = (1.0f - abs(v.yx)) * s;
    }
    float l = length(v);
    return (l > 1e-6f) ? (v / l) : float3(0.0f, 1.0f, 0.0f);
}

static inline float vfx_hash21(float2 p, uint seed) {
    uint2 q = uint2(int2(floor(p))) + uint2(seed * 747796405u, seed * 2891336453u);
    uint h = (q.x * 0x27d4eb2du) ^ (q.y * 0x165667b1u) ^ (seed * 0x9e3779b9u);
    h ^= h >> 16u;
    h *= 0x7feb352du;
    h ^= h >> 15u;
    h *= 0x846ca68bu;
    h ^= h >> 16u;
    return float(h & 0xFFFFu) * (1.0f / 65535.0f);
}

static inline float vfx_vnoise2(float2 p, uint seed) {
    float2 i = floor(p);
    float2 f = fract(p);
    float2 u = f * f * (3.0f - 2.0f * f);
    float a = vfx_hash21(i + float2(0.0f, 0.0f), seed);
    float b = vfx_hash21(i + float2(1.0f, 0.0f), seed);
    float c = vfx_hash21(i + float2(0.0f, 1.0f), seed);
    float d = vfx_hash21(i + float2(1.0f, 1.0f), seed);
    return mix(mix(a, b, u.x), mix(c, d, u.x), u.y);
}

static inline float vfx_fbm2(float2 p, uint seed) {
    float v = 0.0f;
    float a = 0.5f;
    for (int i = 0; i < 3; ++i) {
        v += a * vfx_vnoise2(p, seed + uint(i) * 17u);
        p = p * 2.07f + float2(13.1f, 7.7f);
        a *= 0.5f;
    }
    return v;
}

static inline float3 srgb_to_linear(float3 c) {
    c = max(c, float3(0.0f));
    float3 lo = c / 12.92f;
    float3 hi = pow((c + float3(0.055f)) / 1.055f, float3(2.4f));
    return mix(lo, hi, step(float3(0.04045f), c));
}

static inline float3 linear_to_srgb(float3 c) {
    c = clamp(c, float3(0.0f), float3(1.0f));
    float3 lo = c * 12.92f;
    float3 hi = 1.055f * pow(c, float3(1.0f / 2.4f)) - float3(0.055f);
    return mix(lo, hi, step(float3(0.0031308f), c));
}

static inline float3 vfx_aces_tonemap(float3 x) {
    const float a = 2.51f;
    const float b = 0.03f;
    const float c = 2.43f;
    const float d = 0.59f;
    const float e = 0.14f;
    return clamp((x * (a * x + b)) / (x * (c * x + d) + e), float3(0.0f), float3(1.0f));
}

// =========================================================================
// Pass 1: Reversed-Z Depth-Projected Decals
// =========================================================================
struct DecalVsOut {
    float4 pos       [[position]];
    uint   decal_idx [[flat]];
};

struct DecalFsOut {
    float4 decal_color [[color(0)]];
    float4 decal_rough [[color(1)]];
};

vertex DecalVsOut vfx_decal_vert(
    uint                        vid        [[vertex_id]],
    uint                        iid        [[instance_id]],
    constant VfxFrameUboGpu&    ubo        [[buffer(0)]],
    device const VfxDecalGpu*   decals     [[buffer(1)]],
    device const packed_float3* cube_verts [[buffer(2)]]) {
    DecalVsOut out;
    VfxDecalGpu d = decals[iid];
    float3 cp = float3(cube_verts[vid]);
    float4 wp = d.world_from_decal * float4(cp, 1.0f);
    out.pos       = ubo.view_proj * wp;
    out.decal_idx = iid;
    return out;
}

fragment DecalFsOut vfx_decal_frag(
    DecalVsOut                in          [[stage_in]],
    constant VfxFrameUboGpu&  ubo         [[buffer(0)]],
    device const VfxDecalGpu* decals      [[buffer(1)]],
    texture2d<float>          uSceneDepth [[texture(0)]],
    texture2d<uint>           uSceneOctn  [[texture(1)]]) {
    int2 px   = int2(in.pos.xy);
    int2 dims = int2(ubo.dims_flags.xy);
    if (px.x < 0 || px.y < 0 || px.x >= dims.x || px.y >= dims.y) discard_fragment();

    float revz = uSceneDepth.read(uint2(px)).r;
    if (revz <= 1e-7f) discard_fragment();

    VfxDecalGpu d = decals[in.decal_idx];
    float2 uv = (float2(px) + 0.5f) / float2(dims);
    float3 wp = vfx_reconstruct_world_mtl(uv, revz, ubo.inv_view_proj);
    float3 lp = (d.world_to_decal * float4(wp, 1.0f)).xyz;

    if (abs(lp.x) > 0.5f || abs(lp.y) > 0.5f || abs(lp.z) > 0.5f) discard_fragment();

    float3 scene_nrm;
    if ((ubo.dims_flags.w & VFX_FLAG_HAS_OCTN_NORMAL) != 0u) {
        uint packed_n = uSceneOctn.read(uint2(px)).r;
        scene_nrm = vfx_unpack_octn_from_u32(packed_n);
    } else {
        int2 px_r = int2(min(px.x + 1, dims.x - 1), px.y);
        int2 px_d = int2(px.x, min(px.y + 1, dims.y - 1));
        float zr = uSceneDepth.read(uint2(px_r)).r;
        float zd = uSceneDepth.read(uint2(px_d)).r;
        float3 wr = (zr > 1e-7f) ? vfx_reconstruct_world_mtl((float2(px_r) + 0.5f) / float2(dims), zr, ubo.inv_view_proj) : wp;
        float3 wd = (zd > 1e-7f) ? vfx_reconstruct_world_mtl((float2(px_d) + 0.5f) / float2(dims), zd, ubo.inv_view_proj) : wp;
        float3 cr = cross(wd - wp, wr - wp);
        float clen = length(cr);
        scene_nrm = (clen > 1e-6f) ? (cr / clen) : float3(0.0f, 1.0f, 0.0f);
        if (dot(scene_nrm, ubo.cam_pos_near.xyz - wp) < 0.0f) scene_nrm = -scene_nrm;
    }

    float nlen = length(scene_nrm);
    scene_nrm = (nlen > 1e-4f) ? (scene_nrm / nlen) : float3(0.0f, 1.0f, 0.0f);

    float ndot = dot(scene_nrm, normalize(d.decal_normal_fade.xyz));
    float thresh = d.decal_normal_fade.w;
    float normal_fade = smoothstep(thresh - 0.10f, thresh + 0.10f, ndot);
    if (normal_fade <= 1e-4f) discard_fragment();

    float y_fade = 1.0f - smoothstep(0.32f, 0.50f, abs(lp.y));
    float2 duv = lp.xz * 2.0f;
    float r = length(duv);
    if (r >= 1.0f) discard_fragment();

    uint pattern = d.meta.x;
    uint seed    = d.meta.w;
    float n1 = vfx_fbm2(duv * 4.5f + float2(3.7f, 1.9f), seed);
    float n2 = vfx_fbm2(duv * 9.0f + float2(9.2f, 4.1f), seed + 31u);

    float mask = 0.0f;
    float3 albedo = d.albedo_rgba.rgb;
    float3 emissive = d.emissive_rough.rgb;

    if (pattern == 0u) {
        float noisy_r = r + (n1 - 0.5f) * 0.32f;
        mask = 1.0f - smoothstep(0.28f, 0.96f, noisy_r);
        float core = 1.0f - smoothstep(0.0f, 0.42f, noisy_r);
        albedo = mix(albedo * 1.6f, albedo * 0.35f, core);
        float ember = smoothstep(0.45f, 0.72f, n2) * core;
        emissive *= ember * 1.8f;
    } else if (pattern == 1u) {
        float pit = 1.0f - smoothstep(0.15f, 0.45f, r + (n2 - 0.5f) * 0.14f);
        float rim = smoothstep(0.30f, 0.50f, r) * (1.0f - smoothstep(0.50f, 0.85f, r + (n1 - 0.5f) * 0.18f));
        mask = clamp(pit * 0.98f + rim * 0.65f, 0.0f, 1.0f);
        albedo = mix(albedo * 2.2f, albedo * 0.2f, pit);
        emissive *= pit * 1.4f;
    } else if (pattern == 2u) {
        float outer_ring = 1.0f - smoothstep(0.0f, 0.09f, abs(r - 0.78f));
        float inner_ring = 1.0f - smoothstep(0.0f, 0.07f, abs(r - 0.45f));
        float angle = atan2(duv.y, duv.x);
        float spokes = smoothstep(0.84f, 0.96f, abs(sin(angle * 4.0f))) * step(0.44f, r) * step(r, 0.80f);
        float rune_core = (1.0f - smoothstep(0.0f, 0.22f, r)) * 0.65f;
        float energy = clamp(outer_ring + inner_ring + spokes + rune_core, 0.0f, 1.0f);
        float scorch = (1.0f - smoothstep(0.45f, 0.98f, r + (n1 - 0.5f) * 0.18f)) * 0.55f;
        mask = clamp(max(energy, scorch), 0.0f, 1.0f);
        emissive *= energy * (1.1f + 0.35f * n2);
    } else {
        float lobes = sin(atan2(duv.y, duv.x) * 5.0f + float(seed)) * 0.14f + (n1 - 0.5f) * 0.38f;
        mask = 1.0f - smoothstep(0.45f, 0.88f, r + lobes);
    }

    float alpha = clamp(d.albedo_rgba.a * mask * normal_fade * y_fade, 0.0f, 1.0f);
    if (alpha <= 1e-3f) discard_fragment();

    float sun_len = length(ubo.sun_dir_int.xyz);
    float sun_int = max(ubo.sun_dir_int.w, 0.0f);
    float3 direct_lit = float3(0.0f);
    if (sun_len > 1e-6f && sun_int > 0.0f) {
        float3 L = ubo.sun_dir_int.xyz / sun_len;
        float ndl = max(dot(scene_nrm, L), 0.0f);
        if (ndl > 0.0f) {
            float3 V = normalize(ubo.cam_pos_near.xyz - wp);
            float3 H = normalize(V + L);
            float ndv = max(dot(scene_nrm, V), 1e-4f);
            float ndh = max(dot(scene_nrm, H), 0.0f);
            float vdh = max(dot(V, H), 0.0f);
            float rough = clamp(0.5f + d.emissive_rough.w, 0.04f, 1.0f);
            float a = rough * rough;
            float a2 = a * a;
            float denom = ndh * ndh * (a2 - 1.0f) + 1.0f;
            float D = a2 / (3.14159265f * denom * denom + 1e-6f);
            float k = (rough + 1.0f);
            k = (k * k) * 0.125f;
            float G = (ndv / (ndv * (1.0f - k) + k)) * (ndl / (ndl * (1.0f - k) + k));
            float F = 0.04f + 0.96f * pow(clamp(1.0f - vdh, 0.0f, 1.0f), 5.0f);
            float spec = (D * G * F) / max(4.0f * ndv * ndl, 1e-4f);
            direct_lit = (albedo * (1.0f - F) + float3(spec)) * ndl * sun_int;
        }
    }
    float3 lit = albedo * max(ubo.ambient_rgb_pad.rgb, float3(0.0f)) + direct_lit + emissive;

    DecalFsOut out;
    out.decal_color = float4(lit * alpha, alpha);
    out.decal_rough = float4(d.emissive_rough.w * alpha, 0.0f, 0.0f, alpha);
    return out;
}

// =========================================================================
// Pass 2A: WBOIT + Soft Particles
// =========================================================================
struct ParticleVsOut {
    float4 pos       [[position]];
    float2 quad_uv;
    float4 color     [[flat]];
    float4 anim_soft [[flat]];
    uint4  meta      [[flat]];
};

struct WboitFsOut {
    float4 accum  [[color(0)]];
    float  reveal [[color(1)]];
};

constant float2 kQuadOffsets[6] = {
    float2(-1.0f, -1.0f),
    float2( 1.0f, -1.0f),
    float2( 1.0f,  1.0f),
    float2(-1.0f, -1.0f),
    float2( 1.0f,  1.0f),
    float2(-1.0f,  1.0f)
};

vertex ParticleVsOut vfx_particle_vert(
    uint                                vid       [[vertex_id]],
    uint                                iid       [[instance_id]],
    constant VfxFrameUboGpu&            ubo       [[buffer(0)]],
    device const VfxParticleInstanceGpu* particles [[buffer(1)]]) {
    ParticleVsOut out;
    VfxParticleInstanceGpu p = particles[iid];
    float2 corner = kQuadOffsets[vid % 6u];

    float size = p.pos_size.w;
    if (size <= 1e-5f || p.color_rgba.a <= 1e-4f) {
        out.pos       = float4(2.0f, 2.0f, 0.0f, 1.0f);
        out.quad_uv   = float2(0.0f);
        out.color     = float4(0.0f);
        out.anim_soft = float4(0.0f);
        out.meta      = p.meta;
        return out;
    }

    float2 rcorner;
    float stretch = p.anim_soft.w;
    if (stretch > 1e-4f && p.meta.w != 0u) {
        float3 vdir = vfx_unpack_oct_dir(p.meta.w);
        float2 proj_v = float2(dot(vdir, ubo.cam_right_far.xyz), dot(vdir, ubo.cam_up_time.xyz));
        float plen = length(proj_v);
        if (plen > 1e-4f) {
            float2 axis_along = proj_v / plen;
            float2 axis_perp  = float2(-axis_along.y, axis_along.x);
            float elong = 1.0f + min(stretch, 16.0f);
            rcorner = axis_perp * corner.x + axis_along * (corner.y * elong);
        } else {
            float ang = p.anim_soft.x;
            float cs = cos(ang);
            float sn = sin(ang);
            rcorner = float2(corner.x * cs - corner.y * sn, corner.x * sn + corner.y * cs);
        }
    } else {
        float ang = p.anim_soft.x;
        float cs = cos(ang);
        float sn = sin(ang);
        rcorner = float2(corner.x * cs - corner.y * sn, corner.x * sn + corner.y * cs);
    }

    float3 wp = p.pos_size.xyz
              + ubo.cam_right_far.xyz * (rcorner.x * size)
              + ubo.cam_up_time.xyz   * (rcorner.y * size);

    out.pos       = ubo.view_proj * float4(wp, 1.0f);
    out.quad_uv   = corner;
    out.color     = p.color_rgba;
    out.anim_soft = p.anim_soft;
    out.meta      = p.meta;
    return out;
}

fragment WboitFsOut vfx_particle_frag(
    ParticleVsOut            in          [[stage_in]],
    constant VfxFrameUboGpu& ubo         [[buffer(0)]],
    texture2d<float>         uSceneDepth [[texture(0)]]) {
    float r2 = dot(in.quad_uv, in.quad_uv);
    if (r2 >= 1.0f) discard_fragment();
    float r = sqrt(r2);

    int2 px   = int2(in.pos.xy);
    int2 dims = int2(ubo.dims_flags.xy);
    int2 cpx  = clamp(px, int2(0), dims - int2(1));
    float scene_revz = uSceneDepth.read(uint2(cpx)).r;

    bool is_ortho     = (ubo.dims_flags.w & VFX_FLAG_IS_ORTHO) != 0u;
    bool disable_soft = (ubo.dims_flags.w & VFX_FLAG_DISABLE_SOFT) != 0u;
    float z_near = ubo.cam_pos_near.w;
    float z_far  = ubo.cam_right_far.w;

    if (scene_revz > 1e-7f && in.pos.z <= scene_revz) discard_fragment();

    float d_part  = vfx_linear_depth(in.pos.z, z_near, z_far, is_ortho);
    float d_scene = (scene_revz > 1e-7f) ? vfx_linear_depth(scene_revz, z_near, z_far, is_ortho) : z_far;
    float soft    = vfx_soft_particle_fade(d_scene, d_part, in.anim_soft.y, disable_soft);

    uint style = in.meta.x;
    float age_n = clamp(in.anim_soft.z, 0.0f, 1.0f);
    float shape = 0.0f;
    float3 col = in.color.rgb;

    if (style == 0u) {
        float core = exp(-r2 * (4.5f + 2.0f * age_n));
        float wisp = (1.0f - smoothstep(0.25f, 1.0f, r)) * (0.75f + 0.25f * sin(in.quad_uv.x * 5.0f + in.quad_uv.y * 4.0f + age_n * 3.0f));
        shape = clamp(core * 0.75f + wisp * 0.55f, 0.0f, 1.0f);
        col *= (0.75f + (1.15f - 0.35f * age_n) * core);
    } else if (style == 1u) {
        float puff = max(1.0f - r2, 0.0f);
        shape = puff * puff * mix(1.0f, 0.85f, age_n);
        float top_lit = clamp(0.65f - 0.35f * in.quad_uv.y, 0.35f, 1.05f);
        col *= top_lit;
    } else if (style == 2u) {
        shape = exp(-r2 * 10.0f);
        col *= mix(1.8f, 1.1f, age_n);
    } else if (style == 3u) {
        float ring_r = 0.58f + 0.26f * age_n;
        float ring = 1.0f - smoothstep(0.0f, 0.22f, abs(r - ring_r));
        shape = ring * (1.0f - smoothstep(0.78f, 1.0f, r));
        col *= 1.4f;
    } else {
        float halo = pow(max(1.0f - r, 0.0f), 1.8f);
        float ring = (1.0f - smoothstep(0.0f, 0.14f, abs(r - (0.54f + 0.10f * age_n)))) * 0.65f;
        shape = clamp(halo + ring, 0.0f, 1.0f);
    }

    float raw_alpha = in.color.a * shape;
    float alpha = clamp(raw_alpha * soft, 0.0f, 1.0f);
    if (alpha <= 1e-4f) discard_fragment();

    float w = vfx_wboit_weight(d_part, alpha);
    WboitFsOut out;
    out.accum  = float4(col * alpha, alpha) * w;
    out.reveal = min(-log(max(1.0f - alpha, 1e-4f)), 12.0f);
    return out;
}

// =========================================================================
// Pass 2B: WBOIT + Soft Spline Ribbons
// =========================================================================
struct RibbonVsOut {
    float4 pos    [[position]];
    float2 uv;
    float4 color;
    float4 params;
    uint4  meta   [[flat]];
};

vertex RibbonVsOut vfx_ribbon_vert(
    uint                            vid          [[vertex_id]],
    constant VfxFrameUboGpu&        ubo          [[buffer(0)]],
    device const VfxRibbonVertexGpu* ribbon_verts [[buffer(1)]]) {
    VfxRibbonVertexGpu rv = ribbon_verts[vid];
    RibbonVsOut out;
    out.pos    = ubo.view_proj * float4(rv.pos_u.xyz, 1.0f);
    out.uv     = float2(rv.pos_u.w, rv.params.x);
    out.color  = rv.color_rgba;
    out.params = rv.params;
    out.meta   = rv.meta;
    return out;
}

fragment WboitFsOut vfx_ribbon_frag(
    RibbonVsOut              in          [[stage_in]],
    constant VfxFrameUboGpu& ubo         [[buffer(0)]],
    texture2d<float>         uSceneDepth [[texture(0)]]) {
    int2 px   = int2(in.pos.xy);
    int2 dims = int2(ubo.dims_flags.xy);
    int2 cpx  = clamp(px, int2(0), dims - int2(1));
    float scene_revz = uSceneDepth.read(uint2(cpx)).r;

    bool is_ortho     = (ubo.dims_flags.w & VFX_FLAG_IS_ORTHO) != 0u;
    bool disable_soft = (ubo.dims_flags.w & VFX_FLAG_DISABLE_SOFT) != 0u;
    float z_near = ubo.cam_pos_near.w;
    float z_far  = ubo.cam_right_far.w;

    if (scene_revz > 1e-7f && in.pos.z <= scene_revz) discard_fragment();

    float d_part  = vfx_linear_depth(in.pos.z, z_near, z_far, is_ortho);
    float d_scene = (scene_revz > 1e-7f) ? vfx_linear_depth(scene_revz, z_near, z_far, is_ortho) : z_far;
    float soft    = vfx_soft_particle_fade(d_scene, d_part, in.params.y, disable_soft);

    uint  style  = in.meta.x;
    float age_n  = clamp(in.params.z, 0.0f, 1.0f);
    float v_dist = abs(in.uv.y * 2.0f - 1.0f);
    float3 col   = in.color.rgb;
    float profile = 1.0f;

    if (style == 1u) {
        float edge_fade = 1.0f - smoothstep(0.08f, 1.0f, v_dist);
        float core_line = exp(-v_dist * v_dist * 24.0f);
        float pulse     = 0.80f + 0.20f * sin(in.uv.x * 42.0f - ubo.cam_up_time.w * 12.0f);
        float tip_fade  = smoothstep(0.0f, 0.06f, in.uv.x) * (1.0f - smoothstep(0.95f, 1.0f, in.uv.x) * 0.15f);
        col     = in.color.rgb * (0.65f + in.params.w * 1.35f * core_line) * pulse;
        profile = edge_fade * tip_fade * mix(1.0f, 0.75f, age_n);
    } else if (style == 2u) {
        float n = vfx_fbm2(float2(in.uv.x * 6.0f - ubo.cam_up_time.w * 1.4f, in.uv.y * 2.4f), in.meta.z + 17u);
        float soft_v   = pow(max(1.0f - v_dist * v_dist, 0.0f), 1.4f);
        float len_fade = smoothstep(0.0f, 0.18f, in.uv.x) * (1.0f - smoothstep(0.85f, 1.0f, in.uv.x));
        float erode    = smoothstep(0.18f + 0.35f * age_n, 0.88f, n + soft_v * 0.45f);
        col     = in.color.rgb * (0.70f + 0.45f * n);
        profile = soft_v * len_fade * erode * (1.0f - 0.35f * age_n);
    } else {
        float edge_fade = 1.0f - smoothstep(0.15f, 1.0f, v_dist);
        float core_line = exp(-v_dist * v_dist * 14.0f);
        float len_fade  = smoothstep(0.0f, 0.14f, in.uv.x) * (1.0f - smoothstep(0.92f, 1.0f, in.uv.x) * 0.25f);
        float streak    = 0.85f + 0.15f * sin(in.uv.x * 28.0f - ubo.cam_up_time.w * 6.0f);
        col     = in.color.rgb * (0.75f + in.params.w * core_line) * streak;
        profile = edge_fade * len_fade * mix(1.0f, 0.85f, age_n);
    }

    float alpha = clamp(in.color.a * profile * soft, 0.0f, 1.0f);
    if (alpha <= 1e-4f) discard_fragment();

    float w = vfx_wboit_weight(d_part, alpha);
    WboitFsOut out;
    out.accum  = float4(col * alpha, alpha) * w;
    out.reveal = min(-log(max(1.0f - alpha, 1e-4f)), 12.0f);
    return out;
}

// =========================================================================
// Pass 3: Fullscreen WBOIT + Decal Composite (1:1 parity with vfx_wboit_comp.comp:50-87)
// =========================================================================
kernel void vfx_wboit_comp(
    uint2                                gid          [[thread_position_in_grid]],
    constant VfxFrameUboGpu&             ubo          [[buffer(0)]],
    texture2d<float>                     uDecalColor  [[texture(0)]],
    texture2d<float>                     uDecalRough  [[texture(1)]],
    texture2d<float>                     uWboitAccum  [[texture(2)]],
    texture2d<float>                     uWboitReveal [[texture(3)]],
    texture2d<float, access::read_write> uColorOut    [[texture(4)]]) {
    if (gid.x >= ubo.dims_flags.x || gid.y >= ubo.dims_flags.y) return;
    (void)uDecalRough;

    float4 base_srgb = uColorOut.read(gid);
    float3 base_lin  = srgb_to_linear(base_srgb.rgb);

    // 1. Apply Reversed-Z Projected Decal composite in linear HDR
    float4 decal = uDecalColor.read(gid);
    if (decal.a > 1e-4f) {
        float cov = clamp(decal.a, 0.0f, 1.0f);
        base_lin = base_lin * (1.0f - cov) + decal.rgb;
    }

    // 2. Order-Independent Weighted Blended OIT Composite (McGuire & Bavoil)
    float4 accum      = uWboitAccum.read(gid);
    float  log_reveal = max(uWboitReveal.read(gid).r, 0.0f);
    float  reveal     = clamp(exp(-min(log_reveal, 32.0f)), 0.0f, 1.0f);
    float  total_a    = clamp(1.0f - reveal, 0.0f, 1.0f);

    float3 out_lin = base_lin;
    if (total_a > 1e-4f && accum.a > 1e-5f) {
        float3 avg_hdr    = accum.rgb / max(accum.a, 1e-4f);
        float  max_c      = max(avg_hdr.r, max(avg_hdr.g, avg_hdr.b));
        float3 avg_mapped = mix(avg_hdr, vfx_aces_tonemap(avg_hdr), smoothstep(0.65f, 1.8f, max_c));
        out_lin = base_lin * reveal + avg_mapped * total_a;
    }

    // Guard against any non-finite arithmetic
    if (any(isnan(out_lin)) || any(isinf(out_lin))) out_lin = base_lin;

    uColorOut.write(float4(linear_to_srgb(out_lin), 1.0f), gid);
}
)MSL";

} // namespace

struct VfxMetalRenderer::Impl {
    struct RingSlot {
        id<MTLBuffer>        ubo            = nil;
        id<MTLBuffer>        particles      = nil;
        id<MTLBuffer>        ribbon_verts   = nil;
        id<MTLBuffer>        ribbon_indices = nil;
        id<MTLBuffer>        decals         = nil;
        id<MTLCommandBuffer> last_cb        = nil;
    };

    id<MTLDevice>               device          = nil;
    id<MTLCommandQueue>         queue           = nil;
    VfxRendererConfig           cfg{};
    bool                        initialized     = false;
    uint64_t                    frame_index     = 0u;

    id<MTLBuffer>               cube_vbo        = nil;
    id<MTLBuffer>               cube_ibo        = nil;

    id<MTLTexture>              rt_decal_color  = nil;
    id<MTLTexture>              rt_decal_rough  = nil;
    id<MTLTexture>              rt_wboit_accum  = nil;
    id<MTLTexture>              rt_wboit_reveal = nil;
    id<MTLTexture>              rt_depth_copy   = nil;
    id<MTLTexture>              dummy_octn      = nil;

    id<MTLBuffer>               rb_color        = nil;

    id<MTLRenderPipelineState>  pipe_decal      = nil;
    id<MTLRenderPipelineState>  pipe_particle   = nil;
    id<MTLRenderPipelineState>  pipe_ribbon     = nil;
    id<MTLComputePipelineState> pipe_comp       = nil;
    id<MTLDepthStencilState>    dss_wboit       = nil;
    id<MTLDepthStencilState>    dss_none        = nil;

    std::array<RingSlot, 2>     slots{};
    std::vector<AeVfxParticleV1> scratch_reordered_particles;
};

VfxMetalRenderer::VfxMetalRenderer() : impl_(std::make_unique<Impl>()) {}

VfxMetalRenderer::~VfxMetalRenderer() {
    shutdown();
}

void VfxMetalRenderer::shutdown() {
    @autoreleasepool {
        if (!impl_) return;
        for (auto& s : impl_->slots) {
            if (s.last_cb) {
                [s.last_cb waitUntilCompleted];
                s.last_cb = nil;
            }
            s.ubo            = nil;
            s.particles      = nil;
            s.ribbon_verts   = nil;
            s.ribbon_indices = nil;
            s.decals         = nil;
        }
        impl_->pipe_decal      = nil;
        impl_->pipe_particle   = nil;
        impl_->pipe_ribbon     = nil;
        impl_->pipe_comp       = nil;
        impl_->dss_wboit       = nil;
        impl_->dss_none        = nil;
        impl_->rb_color        = nil;
        impl_->rt_decal_color  = nil;
        impl_->rt_decal_rough  = nil;
        impl_->rt_wboit_accum  = nil;
        impl_->rt_wboit_reveal = nil;
        impl_->rt_depth_copy   = nil;
        impl_->dummy_octn      = nil;
        impl_->cube_vbo        = nil;
        impl_->cube_ibo        = nil;
        impl_->queue           = nil;
        impl_->device          = nil;
        impl_->scratch_reordered_particles.clear();
        impl_->initialized     = false;
        impl_->frame_index     = 0u;
    }
}

bool VfxMetalRenderer::init(T1MetalRenderer& t1, const VfxRendererConfig& cfg, std::string& out_error) {
    @autoreleasepool {
        shutdown();
        t1.set_store_world_normal_enabled(true);
        const T1MetalExternalTargets ext = t1.external_target_handles();
        if (!ext.device || !ext.queue || !ext.color_out || !ext.depth) {
            out_error = "VfxMetalRenderer::init: T1MetalRenderer is not initialized or missing external targets";
            return false;
        }
        if (cfg.width == 0u || cfg.height == 0u) {
            out_error = "VfxMetalRenderer::init: invalid zero dimensions";
            return false;
        }

        impl_->device = (__bridge id<MTLDevice>)ext.device;
        impl_->queue  = (__bridge id<MTLCommandQueue>)ext.queue;
        impl_->cfg    = cfg;

        // 1. Unit OBB cube VBO/IBO
        impl_->cube_vbo = [impl_->device newBufferWithBytes:kUnitCubeVerts
                                                     length:sizeof(kUnitCubeVerts)
                                                    options:MTLResourceStorageModeShared];
        impl_->cube_ibo = [impl_->device newBufferWithBytes:kUnitCubeIndices
                                                     length:sizeof(kUnitCubeIndices)
                                                    options:MTLResourceStorageModeShared];
        if (!impl_->cube_vbo || !impl_->cube_ibo) {
            out_error = "VfxMetalRenderer::init: failed to allocate unit cube buffers";
            shutdown();
            return false;
        }
        impl_->cube_vbo.label = @"vfx_cube_vbo";
        impl_->cube_ibo.label = @"vfx_cube_ibo";

        // 2. Owned intermediate targets
        auto make_rt = [&](MTLPixelFormat fmt, uint32_t w, uint32_t h,
                           MTLStorageMode storage, MTLTextureUsage usage, NSString* label) -> id<MTLTexture> {
            MTLTextureDescriptor* td = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:fmt
                                                                                          width:w
                                                                                         height:h
                                                                                      mipmapped:NO];
            td.storageMode = storage;
            td.usage       = usage;
            id<MTLTexture> tex = [impl_->device newTextureWithDescriptor:td];
            if (tex) tex.label = label;
            return tex;
        };

        const uint32_t W = cfg.width;
        const uint32_t H = cfg.height;
        impl_->rt_decal_color  = make_rt(MTLPixelFormatRGBA16Float, W, H, MTLStorageModePrivate,
                                         MTLTextureUsageRenderTarget | MTLTextureUsageShaderRead, @"vfx_decal_col");
        impl_->rt_decal_rough  = make_rt(MTLPixelFormatR16Float,    W, H, MTLStorageModePrivate,
                                         MTLTextureUsageRenderTarget | MTLTextureUsageShaderRead, @"vfx_decal_rough");
        impl_->rt_wboit_accum  = make_rt(MTLPixelFormatRGBA16Float, W, H, MTLStorageModePrivate,
                                         MTLTextureUsageRenderTarget | MTLTextureUsageShaderRead, @"vfx_wboit_accum");
        impl_->rt_wboit_reveal = make_rt(MTLPixelFormatR16Float,    W, H, MTLStorageModePrivate,
                                         MTLTextureUsageRenderTarget | MTLTextureUsageShaderRead, @"vfx_wboit_reveal");
        impl_->rt_depth_copy   = make_rt(MTLPixelFormatDepth32Float, W, H, MTLStorageModePrivate,
                                         MTLTextureUsageRenderTarget | MTLTextureUsageShaderRead, @"vfx_depth_copy");
        impl_->dummy_octn      = make_rt(MTLPixelFormatR32Uint,     1, 1, MTLStorageModeShared,
                                         MTLTextureUsageShaderRead, @"vfx_dummy_octn");
        if (impl_->dummy_octn) {
            const uint32_t zero_u = 0u;
            [impl_->dummy_octn replaceRegion:MTLRegionMake2D(0, 0, 1, 1)
                                 mipmapLevel:0
                                   withBytes:&zero_u
                                 bytesPerRow:sizeof(uint32_t)];
        }
        impl_->rb_color = [impl_->device newBufferWithLength:static_cast<NSUInteger>(W) * H * 4u
                                                     options:MTLResourceStorageModeShared];
        if (impl_->rb_color) impl_->rb_color.label = @"vfx_rb_color";

        if (!impl_->rt_decal_color || !impl_->rt_decal_rough || !impl_->rt_wboit_accum ||
            !impl_->rt_wboit_reveal || !impl_->rt_depth_copy || !impl_->dummy_octn || !impl_->rb_color) {
            out_error = "VfxMetalRenderer::init: failed to create intermediate Metal textures or readback buffer";
            shutdown();
            return false;
        }

        // 3. Compile MSL library & build 3-pass pipelines
        NSError* nserr = nil;
        NSString* src = [NSString stringWithUTF8String:kVfxMetalShaderSource];
        MTLCompileOptions* copts = [[MTLCompileOptions alloc] init];
        id<MTLLibrary> lib = [impl_->device newLibraryWithSource:src options:copts error:&nserr];
        if (!lib) {
            out_error = std::string("VfxMetalRenderer::init: MSL compile failed: ") +
                        (nserr ? [[nserr localizedDescription] UTF8String] : "unknown");
            shutdown();
            return false;
        }

        id<MTLFunction> fn_dec_v = [lib newFunctionWithName:@"vfx_decal_vert"];
        id<MTLFunction> fn_dec_f = [lib newFunctionWithName:@"vfx_decal_frag"];
        id<MTLFunction> fn_prt_v = [lib newFunctionWithName:@"vfx_particle_vert"];
        id<MTLFunction> fn_prt_f = [lib newFunctionWithName:@"vfx_particle_frag"];
        id<MTLFunction> fn_rib_v = [lib newFunctionWithName:@"vfx_ribbon_vert"];
        id<MTLFunction> fn_rib_f = [lib newFunctionWithName:@"vfx_ribbon_frag"];
        id<MTLFunction> fn_cmp   = [lib newFunctionWithName:@"vfx_wboit_comp"];
        if (!fn_dec_v || !fn_dec_f || !fn_prt_v || !fn_prt_f || !fn_rib_v || !fn_rib_f || !fn_cmp) {
            out_error = "VfxMetalRenderer::init: missing MSL shader entry point";
            shutdown();
            return false;
        }

        // Pass 1: Decal PSO (premultiplied alpha-over on RGBA16F + R16F)
        {
            MTLRenderPipelineDescriptor* pd = [[MTLRenderPipelineDescriptor alloc] init];
            pd.label = @"vfx_pipe_decal";
            pd.vertexFunction   = fn_dec_v;
            pd.fragmentFunction = fn_dec_f;
            const MTLPixelFormat fmts[2] = {MTLPixelFormatRGBA16Float, MTLPixelFormatR16Float};
            for (int i = 0; i < 2; ++i) {
                pd.colorAttachments[i].pixelFormat                 = fmts[i];
                pd.colorAttachments[i].blendingEnabled             = YES;
                pd.colorAttachments[i].sourceRGBBlendFactor        = MTLBlendFactorOne;
                pd.colorAttachments[i].destinationRGBBlendFactor   = MTLBlendFactorOneMinusSourceAlpha;
                pd.colorAttachments[i].rgbBlendOperation           = MTLBlendOperationAdd;
                pd.colorAttachments[i].sourceAlphaBlendFactor      = MTLBlendFactorOne;
                pd.colorAttachments[i].destinationAlphaBlendFactor = MTLBlendFactorOneMinusSourceAlpha;
                pd.colorAttachments[i].alphaBlendOperation         = MTLBlendOperationAdd;
            }
            impl_->pipe_decal = [impl_->device newRenderPipelineStateWithDescriptor:pd error:&nserr];
            if (!impl_->pipe_decal) {
                out_error = std::string("VfxMetalRenderer::init: decal PSO failed: ") +
                            (nserr ? [[nserr localizedDescription] UTF8String] : "unknown");
                shutdown();
                return false;
            }
        }

        // Pass 2: WBOIT Particle & Ribbon PSOs (additive ONE + ONE on RGBA16F + R16F, read-only D32F depth)
        auto make_wboit_pso = [&](id<MTLFunction> vs, id<MTLFunction> fs, NSString* label) -> id<MTLRenderPipelineState> {
            MTLRenderPipelineDescriptor* pd = [[MTLRenderPipelineDescriptor alloc] init];
            pd.label = label;
            pd.vertexFunction              = vs;
            pd.fragmentFunction            = fs;
            pd.depthAttachmentPixelFormat  = MTLPixelFormatDepth32Float;
            const MTLPixelFormat fmts[2] = {MTLPixelFormatRGBA16Float, MTLPixelFormatR16Float};
            for (int i = 0; i < 2; ++i) {
                pd.colorAttachments[i].pixelFormat                 = fmts[i];
                pd.colorAttachments[i].blendingEnabled             = YES;
                pd.colorAttachments[i].sourceRGBBlendFactor        = MTLBlendFactorOne;
                pd.colorAttachments[i].destinationRGBBlendFactor   = MTLBlendFactorOne;
                pd.colorAttachments[i].rgbBlendOperation           = MTLBlendOperationAdd;
                pd.colorAttachments[i].sourceAlphaBlendFactor      = MTLBlendFactorOne;
                pd.colorAttachments[i].destinationAlphaBlendFactor = MTLBlendFactorOne;
                pd.colorAttachments[i].alphaBlendOperation         = MTLBlendOperationAdd;
            }
            return [impl_->device newRenderPipelineStateWithDescriptor:pd error:&nserr];
        };

        impl_->pipe_particle = make_wboit_pso(fn_prt_v, fn_prt_f, @"vfx_pipe_particle");
        impl_->pipe_ribbon   = make_wboit_pso(fn_rib_v, fn_rib_f, @"vfx_pipe_ribbon");
        if (!impl_->pipe_particle || !impl_->pipe_ribbon) {
            out_error = std::string("VfxMetalRenderer::init: WBOIT PSO failed: ") +
                        (nserr ? [[nserr localizedDescription] UTF8String] : "unknown");
            shutdown();
            return false;
        }

        // Pass 3: Compute composite PSO
        impl_->pipe_comp = [impl_->device newComputePipelineStateWithFunction:fn_cmp error:&nserr];
        if (!impl_->pipe_comp) {
            out_error = std::string("VfxMetalRenderer::init: composite compute PSO failed: ") +
                        (nserr ? [[nserr localizedDescription] UTF8String] : "unknown");
            shutdown();
            return false;
        }

        // Depth-stencil states
        {
            MTLDepthStencilDescriptor* dsd = [[MTLDepthStencilDescriptor alloc] init];
            dsd.depthCompareFunction = MTLCompareFunctionGreater; // Reversed-Z (Near=1, Far=0)
            dsd.depthWriteEnabled    = NO;
            impl_->dss_wboit = [impl_->device newDepthStencilStateWithDescriptor:dsd];

            MTLDepthStencilDescriptor* dsd_none = [[MTLDepthStencilDescriptor alloc] init];
            dsd_none.depthCompareFunction = MTLCompareFunctionAlways;
            dsd_none.depthWriteEnabled    = NO;
            impl_->dss_none = [impl_->device newDepthStencilStateWithDescriptor:dsd_none];
        }

        // 4. Double-buffered ring upload buffers
        const NSUInteger ubo_bytes = sizeof(VfxFrameUboGpu);
        const NSUInteger prt_bytes = std::max<NSUInteger>(
            static_cast<NSUInteger>(cfg.max_particles) * sizeof(VfxParticleInstanceGpu), 64u);
        const NSUInteger rv_bytes  = std::max<NSUInteger>(
            static_cast<NSUInteger>(cfg.max_ribbon_vertices) * sizeof(VfxRibbonVertexGpu), 64u);
        const NSUInteger ri_bytes  = std::max<NSUInteger>(
            static_cast<NSUInteger>(cfg.max_ribbon_indices) * sizeof(uint32_t), 64u);
        const NSUInteger dec_bytes = std::max<NSUInteger>(
            static_cast<NSUInteger>(cfg.max_decals) * sizeof(VfxDecalGpu), 192u);

        for (uint32_t i = 0u; i < 2u; ++i) {
            auto& s = impl_->slots[i];
            s.ubo            = [impl_->device newBufferWithLength:ubo_bytes options:MTLResourceStorageModeShared];
            s.particles      = [impl_->device newBufferWithLength:prt_bytes options:MTLResourceStorageModeShared];
            s.ribbon_verts   = [impl_->device newBufferWithLength:rv_bytes  options:MTLResourceStorageModeShared];
            s.ribbon_indices = [impl_->device newBufferWithLength:ri_bytes  options:MTLResourceStorageModeShared];
            s.decals         = [impl_->device newBufferWithLength:dec_bytes options:MTLResourceStorageModeShared];
            if (!s.ubo || !s.particles || !s.ribbon_verts || !s.ribbon_indices || !s.decals) {
                out_error = "VfxMetalRenderer::init: failed to allocate ring upload buffers";
                shutdown();
                return false;
            }
        }

        impl_->initialized = true;
        return true;
    }
}

bool VfxMetalRenderer::render_on_t1(
    const T1MetalRenderer& t1,
    const AeFrameCameraV3& cam,
    const T1CameraProjection& proj,
    const VfxWorld& world,
    const VfxRenderOptions& opts,
    VfxRenderStats& out_stats,
    VfxReadbackData* out_readback) {
    const uint32_t flags = opts.disable_soft_particles ? AE_VFX_FRAME_DISABLE_SOFT_PARTICLES : 0u;
    const AeVfxFrameDescV1 batch = make_vfx_frame_desc_v1(world, opts.time_sec, flags);
    return render_batch_on_t1(t1, cam, proj, batch, opts, out_stats, out_readback, nullptr);
}

bool VfxMetalRenderer::render_batch_on_t1(
    const T1MetalRenderer& t1,
    const AeFrameCameraV3& cam,
    const T1CameraProjection& proj,
    const AeVfxFrameDescV1& batch,
    const VfxRenderOptions& opts,
    VfxRenderStats& out_stats,
    VfxReadbackData* out_readback,
    std::string* out_error) {
    @autoreleasepool {
        out_stats = VfxRenderStats{};
        if (!impl_ || !impl_->initialized) {
            if (out_error) *out_error = "VfxMetalRenderer not initialized";
            return false;
        }

        const int vrc = ae_vfx_frame_desc_v1_validate(&batch);
        if (vrc != AE_VFX_BATCH_OK) {
            if (out_error) *out_error = "VFX_BATCH_V1_INVALID: validation error code " + std::to_string(vrc);
            return false;
        }

        const T1MetalExternalTargets ext = t1.external_target_handles();
        if (!ext.color_out || !ext.depth || ext.width != impl_->cfg.width || ext.height != impl_->cfg.height) {
            if (out_error) *out_error = "VfxMetalRenderer: T1MetalRenderer external targets missing or size mismatch";
            return false;
        }

        id<MTLTexture> t1_color = (__bridge id<MTLTexture>)ext.color_out;
        id<MTLTexture> t1_depth = (__bridge id<MTLTexture>)ext.depth;
        const bool has_octn = (ext.octn_flags != nullptr) &&
                              (t1.store_world_normal_enabled() || t1.inspect_enabled());
        id<MTLTexture> t1_octn = has_octn ? (__bridge id<MTLTexture>)ext.octn_flags : impl_->dummy_octn;

        auto& s = impl_->slots[impl_->frame_index & 1u];
        ++impl_->frame_index;
        double prev_slot_gpu_ms = 0.0;
        if (s.last_cb) {
            [s.last_cb waitUntilCompleted];
            const double gs = [s.last_cb GPUStartTime];
            const double ge = [s.last_cb GPUEndTime];
            if (ge > gs) prev_slot_gpu_ms = (ge - gs) * 1000.0;
            s.last_cb = nil;
        }

        const auto t_up0 = std::chrono::steady_clock::now();

        // Prepare UBO using Metal Y-up Reversed-Z camera matrices
        VfxFrameUboGpu ubo{};
        T1MetalRenderer::compute_camera_matrices_ext(cam, proj, ubo.view, ubo.proj, ubo.view_proj, ubo.inv_view_proj);
        ubo.cam_pos_near[0]  = cam.position[0];
        ubo.cam_pos_near[1]  = cam.position[1];
        ubo.cam_pos_near[2]  = cam.position[2];
        ubo.cam_pos_near[3]  = (cam.z_near > 0.01f) ? cam.z_near : 0.01f;
        ubo.cam_right_far[0] = ubo.view[0];
        ubo.cam_right_far[1] = ubo.view[4];
        ubo.cam_right_far[2] = ubo.view[8];
        ubo.cam_right_far[3] = (cam.z_far > ubo.cam_pos_near[3] + 1.0f) ? cam.z_far : (ubo.cam_pos_near[3] + 1.0f);
        ubo.cam_up_time[0]   = ubo.view[1];
        ubo.cam_up_time[1]   = ubo.view[5];
        ubo.cam_up_time[2]   = ubo.view[9];
        ubo.cam_up_time[3]   = (batch.time_sec != 0.0f) ? batch.time_sec : opts.time_sec;

        const float slen = ae::core::det_sqrt((opts.sun_dir[0] * opts.sun_dir[0] + opts.sun_dir[1] * opts.sun_dir[1]) +
                                              opts.sun_dir[2] * opts.sun_dir[2]);
        if (slen > 1e-6f) {
            const float islen = 1.0f / slen;
            ubo.sun_dir_int[0] = opts.sun_dir[0] * islen;
            ubo.sun_dir_int[1] = opts.sun_dir[1] * islen;
            ubo.sun_dir_int[2] = opts.sun_dir[2] * islen;
        } else {
            ubo.sun_dir_int[0] = 0.0f;
            ubo.sun_dir_int[1] = 0.0f;
            ubo.sun_dir_int[2] = 0.0f;
        }
        ubo.sun_dir_int[3]     = opts.sun_intensity;
        ubo.ambient_rgb_pad[0] = opts.ambient_rgb[0];
        ubo.ambient_rgb_pad[1] = opts.ambient_rgb[1];
        ubo.ambient_rgb_pad[2] = opts.ambient_rgb[2];
        ubo.ambient_rgb_pad[3] = 0.0f;

        uint32_t flags = 0u;
        if (proj.is_ortho) flags |= kVfxFlagIsOrtho;
        if (opts.disable_soft_particles || (batch.flags & AE_VFX_FRAME_DISABLE_SOFT_PARTICLES) != 0u) {
            flags |= kVfxFlagDisableSoft;
        }
        if (has_octn) flags |= kVfxMetalFlagHasOctnNormal;
        ubo.dims_flags[0] = impl_->cfg.width;
        ubo.dims_flags[1] = impl_->cfg.height;
        ubo.dims_flags[2] = 0u;
        ubo.dims_flags[3] = flags;
        std::memcpy([s.ubo contents], &ubo, sizeof(ubo));

        // Upload particles (with optional reverse/shuffle for WBOIT order-independence verification)
        const uint32_t p_total = batch.particle_count;
        const uint32_t p_cnt   = std::min(p_total, impl_->cfg.max_particles);
        out_stats.truncated_particles = (p_total > p_cnt) ? (p_total - p_cnt) : 0u;
        if (p_cnt > 0u) {
            if (!opts.reverse_particle_order && opts.shuffle_particle_seed == 0u) {
                std::memcpy([s.particles contents], batch.particles,
                            static_cast<size_t>(p_cnt) * sizeof(AeVfxParticleV1));
            } else {
                impl_->scratch_reordered_particles.assign(batch.particles, batch.particles + p_cnt);
                if (opts.reverse_particle_order) {
                    std::reverse(impl_->scratch_reordered_particles.begin(),
                                 impl_->scratch_reordered_particles.end());
                } else {
                    ae::core::SplitMix64 sm(opts.shuffle_particle_seed);
                    for (uint32_t i = p_cnt - 1u; i > 0u; --i) {
                        const uint32_t j = static_cast<uint32_t>(sm.next_u64() % static_cast<uint64_t>(i + 1u));
                        std::swap(impl_->scratch_reordered_particles[i], impl_->scratch_reordered_particles[j]);
                    }
                }
                std::memcpy([s.particles contents], impl_->scratch_reordered_particles.data(),
                            static_cast<size_t>(p_cnt) * sizeof(AeVfxParticleV1));
            }
        }

        // Upload ribbons (truncating indices at complete quad/triangle boundaries so no index >= rv_cnt)
        const uint32_t rv_total = batch.ribbon_vertex_count;
        const uint32_t ri_total = batch.ribbon_index_count;
        const uint32_t rv_cnt   = std::min(rv_total, impl_->cfg.max_ribbon_vertices);
        const uint32_t ri_cap   = std::min(ri_total, impl_->cfg.max_ribbon_indices);
        uint32_t ri_cnt = 0u;
        if (rv_cnt > 0u && ri_cap >= 3u) {
            std::memcpy([s.ribbon_verts contents], batch.ribbon_vertices,
                        static_cast<size_t>(rv_cnt) * sizeof(AeVfxRibbonVertV1));
            if (rv_cnt == rv_total && ri_cap == ri_total) {
                ri_cnt = ri_cap - (ri_cap % 3u);
                std::memcpy([s.ribbon_indices contents], batch.ribbon_indices,
                            static_cast<size_t>(ri_cnt) * sizeof(uint32_t));
            } else {
                auto* dst_ind = static_cast<uint32_t*>([s.ribbon_indices contents]);
                const uint32_t max_seg_cap = ri_cap - (ri_cap % 6u);
                const uint32_t max_tri_cap = (max_seg_cap > 0u) ? max_seg_cap : (ri_cap - (ri_cap % 3u));
                for (uint32_t k = 0u; k + 2u < ri_total && ri_cnt + 3u <= max_tri_cap; k += 3u) {
                    const uint32_t i0 = batch.ribbon_indices[k + 0u];
                    const uint32_t i1 = batch.ribbon_indices[k + 1u];
                    const uint32_t i2 = batch.ribbon_indices[k + 2u];
                    if (i0 < rv_cnt && i1 < rv_cnt && i2 < rv_cnt) {
                        dst_ind[ri_cnt++] = i0;
                        dst_ind[ri_cnt++] = i1;
                        dst_ind[ri_cnt++] = i2;
                    } else {
                        break;
                    }
                }
                ri_cnt -= (ri_cnt % 6u);
            }
        }
        out_stats.truncated_ribbon_verts   = (rv_total > rv_cnt) ? (rv_total - rv_cnt) : 0u;
        out_stats.truncated_ribbon_indices = (ri_total > ri_cnt) ? (ri_total - ri_cnt) : 0u;

        // Upload decals
        const uint32_t d_total = batch.decal_count;
        const uint32_t d_cnt   = std::min(d_total, impl_->cfg.max_decals);
        out_stats.truncated_decals = (d_total > d_cnt) ? (d_total - d_cnt) : 0u;
        if (d_cnt > 0u) {
            std::memcpy([s.decals contents], batch.decals,
                        static_cast<size_t>(d_cnt) * sizeof(AeVfxDecalV1));
        }

        out_stats.cpu_upload_ms = std::chrono::duration<double, std::milli>(
            std::chrono::steady_clock::now() - t_up0).count();
        out_stats.particle_count      = p_cnt;
        out_stats.ribbon_vertex_count = rv_cnt;
        out_stats.ribbon_index_count  = ri_cnt;
        out_stats.decal_count         = d_cnt;

        // Encode 3-pass Metal command buffer on T1's command queue (strict FIFO after opaque T1 frame)
        id<MTLCommandBuffer> cb = [impl_->queue commandBuffer];
        if (!cb) {
            if (out_error) *out_error = "VfxMetalRenderer: failed to create MTLCommandBuffer";
            return false;
        }
        cb.label = @"VfxMetal_3Pass";

        const uint32_t W = impl_->cfg.width;
        const uint32_t H = impl_->cfg.height;
        const MTLViewport vp{0.0, 0.0, static_cast<double>(W), static_cast<double>(H), 0.0, 1.0};

        // Pass 1: Reversed-Z Depth-Projected Decals
        {
            MTLRenderPassDescriptor* rpd = [MTLRenderPassDescriptor renderPassDescriptor];
            rpd.colorAttachments[0].texture     = impl_->rt_decal_color;
            rpd.colorAttachments[0].loadAction  = MTLLoadActionClear;
            rpd.colorAttachments[0].storeAction = MTLStoreActionStore;
            rpd.colorAttachments[0].clearColor  = MTLClearColorMake(0.0, 0.0, 0.0, 0.0);
            rpd.colorAttachments[1].texture     = impl_->rt_decal_rough;
            rpd.colorAttachments[1].loadAction  = MTLLoadActionClear;
            rpd.colorAttachments[1].storeAction = MTLStoreActionStore;
            rpd.colorAttachments[1].clearColor  = MTLClearColorMake(0.0, 0.0, 0.0, 0.0);

            id<MTLRenderCommandEncoder> re = [cb renderCommandEncoderWithDescriptor:rpd];
            re.label = @"VfxMetal_Pass1_Decals";
            [re setViewport:vp];
            if (d_cnt > 0u) {
                [re setRenderPipelineState:impl_->pipe_decal];
                [re setDepthStencilState:impl_->dss_none];
                [re setFrontFacingWinding:MTLWindingCounterClockwise];
                [re setCullMode:MTLCullModeFront]; // Render OBB back-faces so camera inside OBB still works
                [re setVertexBuffer:s.ubo offset:0 atIndex:0];
                [re setVertexBuffer:s.decals offset:0 atIndex:1];
                [re setVertexBuffer:impl_->cube_vbo offset:0 atIndex:2];
                [re setFragmentBuffer:s.ubo offset:0 atIndex:0];
                [re setFragmentBuffer:s.decals offset:0 atIndex:1];
                [re setFragmentTexture:t1_depth atIndex:0];
                [re setFragmentTexture:t1_octn atIndex:1];
                [re drawIndexedPrimitives:MTLPrimitiveTypeTriangle
                               indexCount:36u
                                indexType:MTLIndexTypeUInt32
                              indexBuffer:impl_->cube_ibo
                        indexBufferOffset:0
                            instanceCount:d_cnt];
            }
            [re endEncoding];
        }

        // Copy T1 scene depth to private rt_depth_copy so Pass 2 gets hardware Early-Z rejection
        // without aliasing `t1_depth` as both depth attachment and fragment shader texture.
        {
            id<MTLBlitCommandEncoder> blit = [cb blitCommandEncoder];
            blit.label = @"VfxMetal_CopySceneDepth";
            [blit copyFromTexture:t1_depth
                      sourceSlice:0
                      sourceLevel:0
                     sourceOrigin:MTLOriginMake(0, 0, 0)
                       sourceSize:MTLSizeMake(W, H, 1)
                        toTexture:impl_->rt_depth_copy
                 destinationSlice:0
                 destinationLevel:0
                destinationOrigin:MTLOriginMake(0, 0, 0)];
            [blit endEncoding];
        }

        // Pass 2: WBOIT + Soft Particles (Particles + Spline Ribbons)
        {
            MTLRenderPassDescriptor* rpd = [MTLRenderPassDescriptor renderPassDescriptor];
            rpd.colorAttachments[0].texture     = impl_->rt_wboit_accum;
            rpd.colorAttachments[0].loadAction  = MTLLoadActionClear;
            rpd.colorAttachments[0].storeAction = MTLStoreActionStore;
            rpd.colorAttachments[0].clearColor  = MTLClearColorMake(0.0, 0.0, 0.0, 0.0);
            rpd.colorAttachments[1].texture     = impl_->rt_wboit_reveal;
            rpd.colorAttachments[1].loadAction  = MTLLoadActionClear;
            rpd.colorAttachments[1].storeAction = MTLStoreActionStore;
            rpd.colorAttachments[1].clearColor  = MTLClearColorMake(0.0, 0.0, 0.0, 0.0);
            rpd.depthAttachment.texture         = impl_->rt_depth_copy;
            rpd.depthAttachment.loadAction      = MTLLoadActionLoad;
            rpd.depthAttachment.storeAction     = MTLStoreActionDontCare;

            id<MTLRenderCommandEncoder> re = [cb renderCommandEncoderWithDescriptor:rpd];
            re.label = @"VfxMetal_Pass2_WBOIT";
            [re setViewport:vp];
            [re setDepthStencilState:impl_->dss_wboit];
            [re setCullMode:MTLCullModeNone];
            [re setFrontFacingWinding:MTLWindingCounterClockwise];

            if (p_cnt > 0u) {
                [re setRenderPipelineState:impl_->pipe_particle];
                [re setVertexBuffer:s.ubo offset:0 atIndex:0];
                [re setVertexBuffer:s.particles offset:0 atIndex:1];
                [re setFragmentBuffer:s.ubo offset:0 atIndex:0];
                [re setFragmentTexture:t1_depth atIndex:0];
                [re drawPrimitives:MTLPrimitiveTypeTriangle
                       vertexStart:0
                       vertexCount:6u
                     instanceCount:p_cnt];
            }
            if (rv_cnt > 0u && ri_cnt > 0u) {
                [re setRenderPipelineState:impl_->pipe_ribbon];
                [re setVertexBuffer:s.ubo offset:0 atIndex:0];
                [re setVertexBuffer:s.ribbon_verts offset:0 atIndex:1];
                [re setFragmentBuffer:s.ubo offset:0 atIndex:0];
                [re setFragmentTexture:t1_depth atIndex:0];
                [re drawIndexedPrimitives:MTLPrimitiveTypeTriangle
                               indexCount:ri_cnt
                                indexType:MTLIndexTypeUInt32
                              indexBuffer:s.ribbon_indices
                        indexBufferOffset:0];
            }
            [re endEncoding];
        }

        // Pass 3: Single-Pass Fullscreen WBOIT + Decal Composite onto T1 color_out
        {
            id<MTLComputeCommandEncoder> ce = [cb computeCommandEncoder];
            ce.label = @"VfxMetal_Pass3_Composite";
            [ce setComputePipelineState:impl_->pipe_comp];
            [ce setBuffer:s.ubo offset:0 atIndex:0];
            [ce setTexture:impl_->rt_decal_color  atIndex:0];
            [ce setTexture:impl_->rt_decal_rough  atIndex:1];
            [ce setTexture:impl_->rt_wboit_accum  atIndex:2];
            [ce setTexture:impl_->rt_wboit_reveal atIndex:3];
            [ce setTexture:t1_color               atIndex:4];
            const MTLSize tg = MTLSizeMake(8u, 8u, 1u);
            const MTLSize groups = MTLSizeMake((W + 7u) / 8u, (H + 7u) / 8u, 1u);
            [ce dispatchThreadgroups:groups threadsPerThreadgroup:tg];
            [ce endEncoding];
        }

        const bool do_rb = opts.request_readback || (out_readback != nullptr);
        if (do_rb) {
            id<MTLBlitCommandEncoder> blit = [cb blitCommandEncoder];
            blit.label = @"VfxMetal_ReadbackColor";
            const NSUInteger row_b = static_cast<NSUInteger>(W) * 4u;
            const NSUInteger img_b = row_b * static_cast<NSUInteger>(H);
            [blit copyFromTexture:t1_color
                      sourceSlice:0
                      sourceLevel:0
                     sourceOrigin:MTLOriginMake(0, 0, 0)
                       sourceSize:MTLSizeMake(W, H, 1)
                         toBuffer:impl_->rb_color
                destinationOffset:0
           destinationBytesPerRow:row_b
         destinationBytesPerImage:img_b];
            [blit endEncoding];
        }

        [cb commit];
        if (do_rb) {
            [cb waitUntilCompleted];
            if ([cb status] == MTLCommandBufferStatusError) {
                if (out_error) {
                    NSError* cberr = [cb error];
                    *out_error = std::string("VfxMetalRenderer: GPU execution error: ") +
                                 (cberr ? [[cberr localizedDescription] UTF8String] : "unknown");
                }
                return false;
            }
            const double gpu_start = [cb GPUStartTime];
            const double gpu_end   = [cb GPUEndTime];
            if (gpu_end > gpu_start) {
                out_stats.total_gpu_ms = (gpu_end - gpu_start) * 1000.0;
            }
            const size_t nbytes = static_cast<size_t>(W) * H * 4u;
            const auto* col_ptr = static_cast<const uint8_t*>([impl_->rb_color contents]);
            out_stats.frame_sha256 = metal_sha256_hex(col_ptr, nbytes);
            if (out_readback) {
                out_readback->width  = W;
                out_readback->height = H;
                out_readback->rgba8.assign(col_ptr, col_ptr + nbytes);
            }
        } else {
            out_stats.total_gpu_ms = prev_slot_gpu_ms;
            s.last_cb = cb;
        }
        return true;
    }
}

} // namespace ae::vfx
