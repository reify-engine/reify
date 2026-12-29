// engine/modules/vfx/shaders/vfx_common.glsl
// Shared Wave 4 C22 VFX binary structs, Reversed-Z linear depth & world reconstruction,
// McGuire-Bavoil WBOIT weight function, soft particle fade, and procedural noise helpers.

const uint VFX_FLAG_IS_ORTHO       = 1u << 0;
const uint VFX_FLAG_INSPECT_ACTIVE = 1u << 1;
const uint VFX_FLAG_DISABLE_SOFT   = 1u << 2;
const uint VFX_MAX_CAUSAL_SLOTS    = 8192u;

struct VfxFrameUboGpu {
    mat4  view;
    mat4  proj;
    mat4  view_proj;
    mat4  inv_view_proj;
    vec4  cam_pos_near;   // xyz=cam_pos, w=z_near
    vec4  cam_right_far;  // xyz=cam_right, w=z_far
    vec4  cam_up_time;     // xyz=cam_up, w=time_sec
    vec4  sun_dir_int;     // xyz=sun_dir, w=sun_intensity
    vec4  ambient_rgb_pad; // rgb=linear scene ambient, w=pad
    uvec4 dims_flags;      // x=w, y=h, z=base_vfx_draw_index, w=flags
};

struct VfxParticleInstanceGpu {
    vec4  pos_size;   // xyz=world pos, w=half-size
    vec4  color_rgba; // linear HDR rgb, alpha
    vec4  anim_soft;  // x=rot_rad, y=soft_radius_m, z=age_norm, w=vel_stretch
    uvec4 meta;       // x=style, y=causal_slot, z=emitter_id, w=flags
};

struct VfxDecalGpu {
    mat4  world_from_decal;
    mat4  world_to_decal;
    vec4  decal_normal_fade; // xyz=unit proj normal, w=normal_fade_cos
    vec4  albedo_rgba;       // rgb=albedo, a=effective opacity
    vec4  emissive_rough;    // rgb=emissive, w=roughness_mod
    uvec4 meta;              // x=pattern, y=causal_slot, z=decal_id, w=seed
};

struct VfxInspectSlotStatsGpu {
    uint depth_passed_frags;
    uint depth_failed_frags;
    uint visible_frags;
    uint soft_faded_frags;
};

// Exact Reversed-Z (Near=1, Far=0) linear view depth in meters
float vfx_linear_depth(float revz, float z_near, float z_far, bool is_ortho) {
    if (is_ortho) {
        return mix(z_far, z_near, clamp(revz, 0.0, 1.0));
    }
    return (z_near * z_far) / max(z_near + revz * (z_far - z_near), 1e-6);
}

// Reconstruct world position from screen UV [0..1]^2 and Reversed-Z depth
vec3 vfx_reconstruct_world(vec2 uv, float revz, mat4 inv_vp) {
    vec4 clip = vec4(uv * 2.0 - 1.0, revz, 1.0);
    vec4 w = inv_vp * clip;
    return w.xyz / max(abs(w.w), 1e-6) * sign(w.w == 0.0 ? 1.0 : w.w);
}

// Smooth C1 soft particle boundary fade (eliminates floor/wall intersection crease)
float vfx_soft_particle_fade(float d_scene, float d_part, float soft_radius, bool disable_soft) {
    if (disable_soft || soft_radius <= 1e-4) return 1.0;
    float t = clamp((d_scene - d_part) / soft_radius, 0.0, 1.0);
    return t * t * (3.0 - 2.0 * t);
}

// McGuire & Bavoil (2013) bounded FP16-safe WBOIT depth weight
float vfx_wboit_weight(float lin_z, float alpha) {
    float z_scaled = clamp(lin_z * 0.12, 0.05, 8.0);
    float w = alpha * (16.0 / (1.0 + z_scaled * z_scaled * z_scaled));
    return clamp(w, 0.005, 16.0);
}

// Deterministic 32-bit front-most key for imageAtomicMax: (revz16 << 16) | (slot + 1)
uint vfx_pack_front_key(float revz, uint causal_slot) {
    uint z16 = max(uint(clamp(revz, 0.0, 1.0) * 65535.0), 1u);
    uint tag = (causal_slot + 1u) & 0xFFFFu;
    return (z16 << 16u) | tag;
}

// Decode octahedral unit velocity direction packed in VfxParticleInstanceGpu::meta.w
vec3 vfx_unpack_oct_dir(uint packed) {
    vec2 f = vec2(float(packed & 0xFFFFu), float((packed >> 16u) & 0xFFFFu)) * (2.0 / 65535.0) - 1.0;
    vec3 v = vec3(f.x, f.y, 1.0 - abs(f.x) - abs(f.y));
    if (v.z < 0.0) {
        vec2 sgn = vec2(v.x >= 0.0 ? 1.0 : -1.0, v.y >= 0.0 ? 1.0 : -1.0);
        v.xy = (1.0 - abs(v.yx)) * sgn;
    }
    float l = length(v);
    return (l > 1e-6) ? (v / l) : vec3(0.0, 1.0, 0.0);
}

// Fast deterministic 2D procedural hash & value noise for particles/decals
float vfx_hash21(vec2 p, uint seed) {
    uvec2 q = uvec2(ivec2(floor(p))) + uvec2(seed * 747796405u, seed * 2891336453u);
    uint h = (q.x * 0x27d4eb2du) ^ (q.y * 0x165667b1u) ^ (seed * 0x9e3779b9u);
    h ^= h >> 16u;
    h *= 0x7feb352du;
    h ^= h >> 15u;
    h *= 0x846ca68bu;
    h ^= h >> 16u;
    return float(h & 0xFFFFu) * (1.0 / 65535.0);
}

float vfx_vnoise2(vec2 p, uint seed) {
    vec2 i = floor(p);
    vec2 f = fract(p);
    vec2 u = f * f * (3.0 - 2.0 * f);
    float a = vfx_hash21(i + vec2(0.0, 0.0), seed);
    float b = vfx_hash21(i + vec2(1.0, 0.0), seed);
    float c = vfx_hash21(i + vec2(0.0, 1.0), seed);
    float d = vfx_hash21(i + vec2(1.0, 1.0), seed);
    return mix(mix(a, b, u.x), mix(c, d, u.x), u.y);
}

float vfx_fbm2(vec2 p, uint seed) {
    float v = 0.0;
    float a = 0.5;
    for (int i = 0; i < 3; ++i) {
        v += a * vfx_vnoise2(p, seed + uint(i) * 17u);
        p = p * 2.07 + vec2(13.1, 7.7);
        a *= 0.5;
    }
    return v;
}
