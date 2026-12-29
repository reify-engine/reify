#pragma once
// ae/vfx/vfx_types.hpp — Wave 4 C22 Deterministic VFX Core Types & GPU Binary Layouts
// Zero libm dependencies, zero game-specific vocabulary, exact binary parity with shaders/vfx_common.glsl.

#include "ae/core/det_math.hpp"
#include "ae/core/types.hpp"

#include <cstddef>
#include <cstdint>
#include <type_traits>

namespace ae::vfx {

// =========================================================================
// Capacity & Sim Constants
// =========================================================================
inline constexpr uint32_t kDefaultMaxParticles  = 100000u;
inline constexpr uint32_t kMaxRibbons           = 256u;
inline constexpr uint32_t kRibbonMaxControlPts  = 64u;
inline constexpr uint32_t kRibbonMaxSubdivSteps = 6u;
inline constexpr uint32_t kMaxDecals            = 4096u;
inline constexpr uint32_t kParticleChunkSize    = 1024u; // Fixed chunk width for 1T == 8T 0-bit parity
inline constexpr uint32_t kMaxEmitters          = 256u;
inline constexpr uint32_t kMaxCausalSlots       = 8192u; // Emitters + ribbons + decals causal slots

// =========================================================================
// Particle Emitter & Curve Descriptors (Deterministic POD)
// =========================================================================
enum class EmitterShape : uint32_t {
    Point  = 0u,
    Sphere = 1u,
    Cone   = 2u,
    Box    = 3u,
};

enum class ParticleStyle : uint32_t {
    Fire      = 0u,
    Smoke     = 1u,
    Spark     = 2u,
    Shockwave = 3u,
    MagicGlow = 4u,
};

enum class DecalPattern : uint32_t {
    Scorch       = 0u,
    BulletCrater = 1u,
    RuneRing     = 2u,
    Splatter     = 3u,
};

enum class VfxItemKind : uint32_t {
    ParticleEmitter = 0u,
    RibbonTrail     = 1u,
    ProjectedDecal  = 2u,
};

struct LifeCurveStop {
    float t        = 0.0f; // Normalized age [0..1]
    float r        = 1.0f;
    float g        = 1.0f;
    float b        = 1.0f;
    float a        = 1.0f;
    float size     = 0.2f;
};
AE_ASSERT_DETERMINISTIC_POD(LifeCurveStop);

struct ParticleLifeCurve {
    LifeCurveStop stops[4] = {
        {0.00f, 3.0f, 1.8f, 0.5f, 0.90f, 0.08f},
        {0.25f, 2.2f, 0.8f, 0.2f, 0.85f, 0.20f},
        {0.65f, 0.4f, 0.3f, 0.25f, 0.55f, 0.30f},
        {1.00f, 0.1f, 0.1f, 0.12f, 0.00f, 0.38f},
    };
};
AE_ASSERT_DETERMINISTIC_POD(ParticleLifeCurve);

struct ForceFieldDesc {
    float gravity[3]          = {0.0f, -9.81f, 0.0f};
    float linear_drag         = 0.85f;
    float vortex_center[3]    = {0.0f, 0.5f, 0.0f};
    float vortex_strength     = 0.0f;  // Tangential swirl acceleration
    float vortex_pull         = 0.0f;  // Inward centripetal acceleration
    float curl_strength       = 2.5f;  // Divergence-free 3D curl-noise acceleration
    float curl_frequency      = 0.45f;
    float curl_scroll_y       = 0.35f;
    float floor_y             = 0.0f;
    float floor_bounce        = 0.35f;
    uint32_t enable_floor     = 1u;
    float floor_friction      = 0.82f; // Tangential velocity retention on floor bounce [0..1]
    float vortex_core_radius  = 0.5f;  // Softening core radius (m); core_r^2 = 0.25 at default 0.5
    float pad0                = 0.0f;
};
AE_ASSERT_DETERMINISTIC_POD(ForceFieldDesc);

struct EmitterDesc {
    uint32_t          entity_id         = 0u;
    uint32_t          seed_salt         = 1u;
    uint64_t          cause_event_id    = 0u;
    uint64_t          cause_tick        = 0u;
    EmitterShape      shape             = EmitterShape::Sphere;
    ParticleStyle     style             = ParticleStyle::Fire;
    float             position[3]       = {0.0f, 0.5f, 0.0f};
    float             direction[3]      = {0.0f, 1.0f, 0.0f};
    float             shape_extents[3]  = {0.25f, 0.25f, 0.25f}; // radius for Sphere, half-extents for Box, (radius, cone_cos, height) for Cone
    float             speed_min         = 2.0f;
    float             speed_max         = 6.0f;
    float             lifetime_min      = 0.8f;
    float             lifetime_max      = 1.8f;
    float             size_scale        = 1.0f;
    float             soft_radius_m     = 0.45f;
    float             spin_min          = -2.0f;
    float             spin_max          = 2.0f;
    float             emit_rate_hz      = 0.0f; // Continuous emission rate (particles/sec)
    uint32_t          burst_count       = 0u;   // Immediate burst on next step
    float             alpha_scale       = 1.0f; // Multiplier (0.0 => triggers VFX_ALPHA_ZERO Why-Invisible!)
    uint32_t          enabled           = 1u;
    float             vel_stretch       = 0.0f; // Velocity-aligned billboard elongation factor (0 = square)
    float             max_opacity       = 1.0f; // Maximum clamped particle opacity [0..1]
    ParticleLifeCurve curve{};
};
AE_ASSERT_DETERMINISTIC_POD(EmitterDesc);

// =========================================================================
// Spline Ribbon Trail Descriptor
// =========================================================================
struct RibbonDesc {
    uint32_t entity_id          = 0u;
    uint32_t style              = 0u; // 0=Trail (energy slash), 1=Beam (projectile plasma), 2=SlashArc (smoke ribbon)
    uint64_t cause_event_id     = 0u;
    uint64_t cause_tick         = 0u;
    float    lifetime_sec       = 0.45f;
    float    base_width         = 0.35f;
    float    soft_radius_m      = 0.25f;
    float    teleport_break_m   = 2.5f;  // Auto-cut spline when consecutive samples jump > threshold
    float    head_rgba[4]       = {0.35f, 1.6f, 2.8f, 0.92f};
    float    tail_rgba[4]       = {0.10f, 0.35f, 1.2f, 0.00f};
    float    alpha_scale        = 1.0f;
    float    glow_boost         = 1.4f;
    uint32_t subdivisions       = 4u;    // Catmull-Rom subdivisions per span [1..6]
    uint32_t enabled            = 1u;
    float    width_taper        = 0.55f; // Age-driven width taper [0..1] (0 = constant width)
    float    max_opacity        = 1.0f;  // Maximum clamped ribbon opacity [0..1]
};
AE_ASSERT_DETERMINISTIC_POD(RibbonDesc);

// =========================================================================
// Projected Decal Descriptor
// =========================================================================
struct DecalDesc {
    uint32_t     entity_id       = 0u;
    DecalPattern pattern         = DecalPattern::Scorch;
    uint64_t     cause_event_id  = 0u;
    uint64_t     cause_tick      = 0u;
    float        center[3]       = {0.0f, 0.0f, 0.0f};
    float        normal[3]       = {0.0f, 1.0f, 0.0f}; // World projection axis (+Y for floor, +Z for wall, etc.)
    float        tangent[3]      = {1.0f, 0.0f, 0.0f}; // Orientation reference in tangent plane
    float        half_extents[3] = {0.75f, 0.50f, 0.75f}; // OBB half-extents (x=width, y=projection depth, z=length)
    float        normal_fade_cos = 0.55f; // Suppresses stretching on walls perpendicular to projection axis
    float        albedo_rgba[4]  = {0.05f, 0.04f, 0.04f, 0.88f};
    float        emissive_rgb[3] = {0.0f, 0.0f, 0.0f};
    float        roughness_mod   = 0.25f;
    float        lifetime_sec    = 12.0f;
    float        fade_out_sec    = 2.0f;
    uint32_t     seed            = 1u;
    uint32_t     enabled         = 1u;
};
AE_ASSERT_DETERMINISTIC_POD(DecalDesc);

// =========================================================================
// GPU Binary Layouts (100% Exact Parity with shaders/vfx_common.glsl)
// =========================================================================
struct alignas(16) VfxParticleInstanceGpu {
    float    pos_size[4]   = {0.0f, 0.0f, 0.0f, 0.1f};  // xyz=world pos, w=half-size (m)
    float    color_rgba[4] = {1.0f, 1.0f, 1.0f, 1.0f};  // linear HDR rgb, alpha
    float    anim_soft[4]  = {0.0f, 0.35f, 0.0f, 0.0f}; // x=rot_rad, y=soft_radius_m, z=age_norm, w=vel_stretch
    uint32_t meta[4]       = {0u, 0u, 0u, 0u};          // x=style, y=causal_slot, z=emitter_id, w=flags
};
static_assert(sizeof(VfxParticleInstanceGpu) == 64, "VfxParticleInstanceGpu must be 64B");
static_assert(alignof(VfxParticleInstanceGpu) == 16);
static_assert(std::is_trivially_copyable_v<VfxParticleInstanceGpu>);

struct alignas(16) VfxRibbonVertexGpu {
    float    pos_u[4]      = {0.0f, 0.0f, 0.0f, 0.0f};  // xyz=world pos, w=u along trail
    float    color_rgba[4] = {1.0f, 1.0f, 1.0f, 1.0f};  // linear HDR rgb, alpha
    float    params[4]     = {0.0f, 0.25f, 0.0f, 1.0f}; // x=v across [0..1], y=soft_radius_m, z=age_norm, w=glow_boost
    uint32_t meta[4]       = {0u, 0u, 0u, 0u};          // x=style, y=causal_slot, z=ribbon_id, w=flags
};
static_assert(sizeof(VfxRibbonVertexGpu) == 64, "VfxRibbonVertexGpu must be 64B");
static_assert(alignof(VfxRibbonVertexGpu) == 16);
static_assert(std::is_trivially_copyable_v<VfxRibbonVertexGpu>);

struct alignas(16) VfxDecalGpu {
    float    world_from_decal[16]  = {}; // col-major mat4: unit cube [-0.5, 0.5]^3 -> world OBB
    float    world_to_decal[16]    = {}; // col-major mat4: world -> OBB local [-0.5, 0.5]^3
    float    decal_normal_fade[4]  = {0.0f, 1.0f, 0.0f, 0.55f}; // xyz=proj normal, w=normal_fade_cos
    float    albedo_rgba[4]        = {0.05f, 0.04f, 0.04f, 0.85f};
    float    emissive_rough[4]     = {0.0f, 0.0f, 0.0f, 0.25f}; // rgb=emissive, w=roughness_mod
    uint32_t meta[4]               = {0u, 0u, 0u, 0u};          // x=pattern, y=causal_slot, z=decal_id, w=seed
};
static_assert(sizeof(VfxDecalGpu) == 192, "VfxDecalGpu must be 192B");
static_assert(alignof(VfxDecalGpu) == 16);
static_assert(std::is_trivially_copyable_v<VfxDecalGpu>);

inline constexpr uint32_t kVfxFlagIsOrtho         = 1u << 0;
inline constexpr uint32_t kVfxFlagInspectActive   = 1u << 1;
inline constexpr uint32_t kVfxFlagDisableSoft     = 1u << 2;

struct alignas(16) VfxFrameUboGpu {
    float    view[16]           = {};
    float    proj[16]           = {};
    float    view_proj[16]      = {};
    float    inv_view_proj[16]  = {};
    float    cam_pos_near[4]    = {0.0f, 0.0f, 0.0f, 0.1f};
    float    cam_right_far[4]   = {1.0f, 0.0f, 0.0f, 200.0f};
    float    cam_up_time[4]     = {0.0f, 1.0f, 0.0f, 0.0f};
    float    sun_dir_int[4]     = {0.4f, 0.8f, 0.4f, 2.5f};
    float    ambient_rgb_pad[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    uint32_t dims_flags[4]      = {1920u, 1080u, 0u, 0u}; // w, h, base_vfx_draw_index, flags
};
static_assert(sizeof(VfxFrameUboGpu) == 352, "VfxFrameUboGpu must be 352B");
static_assert(alignof(VfxFrameUboGpu) == 16);
static_assert(std::is_trivially_copyable_v<VfxFrameUboGpu>);

struct alignas(16) VfxInspectSlotStatsGpu {
    uint32_t depth_passed_frags = 0u;
    uint32_t depth_failed_frags = 0u;
    uint32_t visible_frags      = 0u;
    uint32_t soft_faded_frags   = 0u;
};
static_assert(sizeof(VfxInspectSlotStatsGpu) == 16, "VfxInspectSlotStatsGpu must be 16B");
static_assert(alignof(VfxInspectSlotStatsGpu) == 16);
static_assert(std::is_trivially_copyable_v<VfxInspectSlotStatsGpu>);

} // namespace ae::vfx
