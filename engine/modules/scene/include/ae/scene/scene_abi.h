/*
 * ae/scene/scene_abi.h — Explicit C23/C++23 Binary Layout Contract for ae::scene
 *
 * Zero implicit compiler padding (-Wpadded -Werror clean under Clang 18 & GCC 13).
 * Shared by ae::scene, ae::gfx bridge, and engine/rt_gfx bridge.
 */
#ifndef AE_SCENE_ABI_H
#define AE_SCENE_ABI_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#define AE_SCENE_PACKET_VERSION 1u
#define AE_SCENE_PACKET_MAGIC   "AESFP001"
#define AE_SCENE_HASH_XXH3_64   1u

/* Neutral data-driven material IDs (0 is strictly INVALID to prevent ground/actor collision) */
typedef uint32_t AeMaterialId;
#define AE_MATERIAL_ID_INVALID        0u
#define AE_MATERIAL_ID_DEFAULT_ACTOR  1u
#define AE_MATERIAL_ID_DEFAULT_GROUND 2u

/* Ground surface material kinds */
typedef enum AeGroundSurfaceKind {
    AE_SURFACE_FLAT   = 0u,
    AE_SURFACE_SLOPE  = 1u,
    AE_SURFACE_STAIRS = 2u,
    AE_SURFACE_GRATE  = 3u,
    AE_SURFACE_SNOW   = 4u,
    AE_SURFACE_MUD    = 5u
} AeGroundSurfaceKind;

/* Foot stance mask bits */
#define AE_STANCE_LEFT  (1u << 0)
#define AE_STANCE_RIGHT (1u << 1)

/* Support contact flags (general N-point effector contract) */
#define AE_SUPPORT_CONTACT_ACTIVE   (1u << 0)
#define AE_SUPPORT_CONTACT_LOCKED   (1u << 1)
#define AE_SUPPORT_CONTACT_SLIPPING (1u << 2)

/* Actor topology & pipeline provenance flags */
#define AE_ACTOR_FLAG_WATERTIGHT     (1u << 0)
#define AE_ACTOR_FLAG_DQS_SKINNED    (1u << 1)
#define AE_ACTOR_FLAG_FOOT_LOCK_IK   (1u << 2)
#define AE_ACTOR_FLAG_CONTACT_SHADOW (1u << 3)
#define AE_ACTOR_FLAG_GLB_SOURCE     (1u << 4)
#define AE_ACTOR_FLAG_GEO_SOURCE     (1u << 5)

/* Light types (aligned with ae::rt_gfx::LightType) */
#define AE_SCENE_LIGHT_POINT       0u
#define AE_SCENE_LIGHT_SPOT        1u
#define AE_SCENE_LIGHT_AREA_RECT   2u
#define AE_SCENE_LIGHT_DIRECTIONAL 3u

/* =========================================================================
 * 1. AeGroundSample (32 bytes, align 16)
 * ========================================================================= */
typedef struct AeGroundSample {
    alignas(16) float height;
    float    normal[3];
    uint32_t surface_kind;
    float    snow_or_mud_sink_m;
    float    friction;
    uint32_t flags;
} AeGroundSample;

static_assert(sizeof(AeGroundSample) == 32, "AeGroundSample must be 32 bytes");
static_assert(alignof(AeGroundSample) == 16, "AeGroundSample align must be 16");
static_assert(offsetof(AeGroundSample, height) == 0, "AeGroundSample.height");
static_assert(offsetof(AeGroundSample, normal) == 4, "AeGroundSample.normal");
static_assert(offsetof(AeGroundSample, surface_kind) == 16, "AeGroundSample.surface_kind");
static_assert(offsetof(AeGroundSample, snow_or_mud_sink_m) == 20, "AeGroundSample.snow_or_mud_sink_m");
static_assert(offsetof(AeGroundSample, friction) == 24, "AeGroundSample.friction");
static_assert(offsetof(AeGroundSample, flags) == 28, "AeGroundSample.flags");

/* =========================================================================
 * 1b. AeSurfaceHit (48 bytes, align 16) — Multi-layer surface query result
 * ========================================================================= */
typedef struct AeSurfaceHit {
    alignas(16) float hit_pos[3];
    float    distance;
    float    normal[3];
    uint32_t support_id;
    uint32_t surface_kind;
    float    sink_m;
    float    friction;
    uint32_t layer_index;
} AeSurfaceHit;

static_assert(sizeof(AeSurfaceHit) == 48, "AeSurfaceHit must be 48 bytes");
static_assert(alignof(AeSurfaceHit) == 16, "AeSurfaceHit align must be 16");
static_assert(offsetof(AeSurfaceHit, hit_pos) == 0, "AeSurfaceHit.hit_pos");
static_assert(offsetof(AeSurfaceHit, distance) == 12, "AeSurfaceHit.distance");
static_assert(offsetof(AeSurfaceHit, normal) == 16, "AeSurfaceHit.normal");
static_assert(offsetof(AeSurfaceHit, support_id) == 28, "AeSurfaceHit.support_id");
static_assert(offsetof(AeSurfaceHit, surface_kind) == 32, "AeSurfaceHit.surface_kind");
static_assert(offsetof(AeSurfaceHit, sink_m) == 36, "AeSurfaceHit.sink_m");
static_assert(offsetof(AeSurfaceHit, friction) == 40, "AeSurfaceHit.friction");
static_assert(offsetof(AeSurfaceHit, layer_index) == 44, "AeSurfaceHit.layer_index");

/* =========================================================================
 * 1c. AeSupportContact (48 bytes, align 16) — General N-point effector support
 * ========================================================================= */
typedef struct AeSupportContact {
    alignas(16) uint32_t entity_id;
    uint32_t effector_id;
    uint32_t support_id;
    uint32_t flags;
    float    contact_pos[3];
    float    vertical_err_mm;
    float    normal[3];
    float    expected_interval_s;
} AeSupportContact;

static_assert(sizeof(AeSupportContact) == 48, "AeSupportContact must be 48 bytes");
static_assert(alignof(AeSupportContact) == 16, "AeSupportContact align must be 16");
static_assert(offsetof(AeSupportContact, entity_id) == 0, "AeSupportContact.entity_id");
static_assert(offsetof(AeSupportContact, effector_id) == 4, "AeSupportContact.effector_id");
static_assert(offsetof(AeSupportContact, support_id) == 8, "AeSupportContact.support_id");
static_assert(offsetof(AeSupportContact, flags) == 12, "AeSupportContact.flags");
static_assert(offsetof(AeSupportContact, contact_pos) == 16, "AeSupportContact.contact_pos");
static_assert(offsetof(AeSupportContact, vertical_err_mm) == 28, "AeSupportContact.vertical_err_mm");
static_assert(offsetof(AeSupportContact, normal) == 32, "AeSupportContact.normal");
static_assert(offsetof(AeSupportContact, expected_interval_s) == 44, "AeSupportContact.expected_interval_s");

/* =========================================================================
 * 1d. AeMaterialDesc (48 bytes, align 16) — Data-driven neutral PBR descriptor
 * ========================================================================= */
typedef struct AeMaterialDesc {
    alignas(16) AeMaterialId material_id;
    uint32_t flags;
    float    roughness;
    float    metallic;
    float    base_color[4];
    float    emissive[3];
    float    ao_strength;
} AeMaterialDesc;

static_assert(sizeof(AeMaterialDesc) == 48, "AeMaterialDesc must be 48 bytes");
static_assert(alignof(AeMaterialDesc) == 16, "AeMaterialDesc align must be 16");
static_assert(offsetof(AeMaterialDesc, material_id) == 0, "AeMaterialDesc.material_id");
static_assert(offsetof(AeMaterialDesc, flags) == 4, "AeMaterialDesc.flags");
static_assert(offsetof(AeMaterialDesc, roughness) == 8, "AeMaterialDesc.roughness");
static_assert(offsetof(AeMaterialDesc, metallic) == 12, "AeMaterialDesc.metallic");
static_assert(offsetof(AeMaterialDesc, base_color) == 16, "AeMaterialDesc.base_color");
static_assert(offsetof(AeMaterialDesc, emissive) == 32, "AeMaterialDesc.emissive");
static_assert(offsetof(AeMaterialDesc, ao_strength) == 44, "AeMaterialDesc.ao_strength");

/* =========================================================================
 * 2. AeDualQuat32 (32 bytes, align 16 — 1:1 with ae::anim::DualQuat & skin_dqs.comp)
 * ========================================================================= */
typedef struct AeDualQuat32 {
    alignas(16) float real[4];
    float dual[4];
} AeDualQuat32;

static_assert(sizeof(AeDualQuat32) == 32, "AeDualQuat32 must be 32 bytes");
static_assert(alignof(AeDualQuat32) == 16, "AeDualQuat32 align must be 16");
static_assert(offsetof(AeDualQuat32, real) == 0, "AeDualQuat32.real");
static_assert(offsetof(AeDualQuat32, dual) == 16, "AeDualQuat32.dual");

/* =========================================================================
 * 3. AeSceneCamera (64 bytes, align 16)
 * ========================================================================= */
typedef struct AeSceneCamera {
    alignas(16) float position[3];
    float    fov_y_deg;
    float    target[3];
    float    z_near;
    float    up[3];
    float    z_far;
    uint32_t width;
    uint32_t height;
    float    aspect;
    float    exposure;
} AeSceneCamera;

static_assert(sizeof(AeSceneCamera) == 64, "AeSceneCamera must be 64 bytes");
static_assert(alignof(AeSceneCamera) == 16, "AeSceneCamera align must be 16");
static_assert(offsetof(AeSceneCamera, position) == 0, "AeSceneCamera.position");
static_assert(offsetof(AeSceneCamera, fov_y_deg) == 12, "AeSceneCamera.fov_y_deg");
static_assert(offsetof(AeSceneCamera, target) == 16, "AeSceneCamera.target");
static_assert(offsetof(AeSceneCamera, z_near) == 28, "AeSceneCamera.z_near");
static_assert(offsetof(AeSceneCamera, up) == 32, "AeSceneCamera.up");
static_assert(offsetof(AeSceneCamera, z_far) == 44, "AeSceneCamera.z_far");
static_assert(offsetof(AeSceneCamera, width) == 48, "AeSceneCamera.width");
static_assert(offsetof(AeSceneCamera, height) == 52, "AeSceneCamera.height");
static_assert(offsetof(AeSceneCamera, aspect) == 56, "AeSceneCamera.aspect");
static_assert(offsetof(AeSceneCamera, exposure) == 60, "AeSceneCamera.exposure");

/* =========================================================================
 * 4. AeSceneLight (64 bytes, align 16)
 * ========================================================================= */
typedef struct AeSceneLight {
    alignas(16) float position[3];
    float    radius;
    float    direction[3];
    float    range;
    float    color[3];
    float    intensity;
    uint32_t light_type;
    float    cos_inner;
    float    cos_outer;
    float    volumetric;
} AeSceneLight;

static_assert(sizeof(AeSceneLight) == 64, "AeSceneLight must be 64 bytes");
static_assert(alignof(AeSceneLight) == 16, "AeSceneLight align must be 16");
static_assert(offsetof(AeSceneLight, position) == 0, "AeSceneLight.position");
static_assert(offsetof(AeSceneLight, radius) == 12, "AeSceneLight.radius");
static_assert(offsetof(AeSceneLight, direction) == 16, "AeSceneLight.direction");
static_assert(offsetof(AeSceneLight, range) == 28, "AeSceneLight.range");
static_assert(offsetof(AeSceneLight, color) == 32, "AeSceneLight.color");
static_assert(offsetof(AeSceneLight, intensity) == 44, "AeSceneLight.intensity");
static_assert(offsetof(AeSceneLight, light_type) == 48, "AeSceneLight.light_type");
static_assert(offsetof(AeSceneLight, cos_inner) == 52, "AeSceneLight.cos_inner");
static_assert(offsetof(AeSceneLight, cos_outer) == 56, "AeSceneLight.cos_outer");
static_assert(offsetof(AeSceneLight, volumetric) == 60, "AeSceneLight.volumetric");

/* =========================================================================
 * 5. AeSceneVertex (64 bytes, align 16)
 * ========================================================================= */
typedef struct AeSceneVertex {
    alignas(16) float pos[3];
    float    u;
    float    norm[3];
    float    v;
    float    tangent[4];
    AeMaterialId material_id;
    float    roughness;
    float    metallic;
    float    contact_ao;
} AeSceneVertex;

static_assert(sizeof(AeSceneVertex) == 64, "AeSceneVertex must be 64 bytes");
static_assert(alignof(AeSceneVertex) == 16, "AeSceneVertex align must be 16");
static_assert(offsetof(AeSceneVertex, pos) == 0, "AeSceneVertex.pos");
static_assert(offsetof(AeSceneVertex, u) == 12, "AeSceneVertex.u");
static_assert(offsetof(AeSceneVertex, norm) == 16, "AeSceneVertex.norm");
static_assert(offsetof(AeSceneVertex, v) == 28, "AeSceneVertex.v");
static_assert(offsetof(AeSceneVertex, tangent) == 32, "AeSceneVertex.tangent");
static_assert(offsetof(AeSceneVertex, material_id) == 48, "AeSceneVertex.material_id");
static_assert(offsetof(AeSceneVertex, roughness) == 52, "AeSceneVertex.roughness");
static_assert(offsetof(AeSceneVertex, metallic) == 56, "AeSceneVertex.metallic");
static_assert(offsetof(AeSceneVertex, contact_ao) == 60, "AeSceneVertex.contact_ao");

/* =========================================================================
 * 6. AeSceneActorHeader (64 bytes, align 16)
 * ========================================================================= */
typedef struct AeSceneActorHeader {
    alignas(16) uint32_t actor_id;
    uint32_t vertex_offset;
    uint32_t vertex_count;
    uint32_t index_offset;
    uint32_t index_count;
    uint32_t bone_offset;
    uint32_t bone_count;
    uint32_t mesh_flags;
    float    root_pos[3];
    float    root_yaw_rad;
    float    bound_sphere[4];
} AeSceneActorHeader;

static_assert(sizeof(AeSceneActorHeader) == 64, "AeSceneActorHeader must be 64 bytes");
static_assert(alignof(AeSceneActorHeader) == 16, "AeSceneActorHeader align must be 16");
static_assert(offsetof(AeSceneActorHeader, actor_id) == 0, "AeSceneActorHeader.actor_id");
static_assert(offsetof(AeSceneActorHeader, vertex_offset) == 4, "AeSceneActorHeader.vertex_offset");
static_assert(offsetof(AeSceneActorHeader, vertex_count) == 8, "AeSceneActorHeader.vertex_count");
static_assert(offsetof(AeSceneActorHeader, index_offset) == 12, "AeSceneActorHeader.index_offset");
static_assert(offsetof(AeSceneActorHeader, index_count) == 16, "AeSceneActorHeader.index_count");
static_assert(offsetof(AeSceneActorHeader, bone_offset) == 20, "AeSceneActorHeader.bone_offset");
static_assert(offsetof(AeSceneActorHeader, bone_count) == 24, "AeSceneActorHeader.bone_count");
static_assert(offsetof(AeSceneActorHeader, mesh_flags) == 28, "AeSceneActorHeader.mesh_flags");
static_assert(offsetof(AeSceneActorHeader, root_pos) == 32, "AeSceneActorHeader.root_pos");
static_assert(offsetof(AeSceneActorHeader, root_yaw_rad) == 44, "AeSceneActorHeader.root_yaw_rad");
static_assert(offsetof(AeSceneActorHeader, bound_sphere) == 48, "AeSceneActorHeader.bound_sphere");

/* =========================================================================
 * 7. AeFootContactTelemetry (128 bytes, align 16)
 * ========================================================================= */
typedef struct AeFootContactTelemetry {
    alignas(16) uint32_t frame_index;
    uint32_t actor_id;
    uint32_t stance_mask;
    uint32_t surface_kind_l;
    uint32_t surface_kind_r;
    uint32_t triangle_count;
    uint32_t active_bone_count;
    uint32_t topology_flags;
    float    foot_l_lowest_world[3];
    float    foot_l_ground_y;
    float    foot_r_lowest_world[3];
    float    foot_r_ground_y;
    float    foot_l_vertical_err_mm;
    float    foot_r_vertical_err_mm;
    float    foot_l_effective_err_mm;
    float    foot_r_effective_err_mm;
    float    foot_l_stance_slip_mm;
    float    foot_r_stance_slip_mm;
    float    foot_l_contact_attenuation;
    float    foot_r_contact_attenuation;
    float    foot_l_sink_m;
    float    foot_r_sink_m;
    float    foot_l_obs_lum_under;
    float    foot_l_obs_lum_ring;
    float    foot_r_obs_lum_under;
    float    foot_r_obs_lum_ring;
    uint32_t _pad0;
    uint32_t _pad1;
} AeFootContactTelemetry;

static_assert(sizeof(AeFootContactTelemetry) == 128, "AeFootContactTelemetry must be 128 bytes");
static_assert(alignof(AeFootContactTelemetry) == 16, "AeFootContactTelemetry align must be 16");
static_assert(offsetof(AeFootContactTelemetry, frame_index) == 0, "AeFootContactTelemetry.frame_index");
static_assert(offsetof(AeFootContactTelemetry, actor_id) == 4, "AeFootContactTelemetry.actor_id");
static_assert(offsetof(AeFootContactTelemetry, stance_mask) == 8, "AeFootContactTelemetry.stance_mask");
static_assert(offsetof(AeFootContactTelemetry, surface_kind_l) == 12, "AeFootContactTelemetry.surface_kind_l");
static_assert(offsetof(AeFootContactTelemetry, surface_kind_r) == 16, "AeFootContactTelemetry.surface_kind_r");
static_assert(offsetof(AeFootContactTelemetry, triangle_count) == 20, "AeFootContactTelemetry.triangle_count");
static_assert(offsetof(AeFootContactTelemetry, active_bone_count) == 24, "AeFootContactTelemetry.active_bone_count");
static_assert(offsetof(AeFootContactTelemetry, topology_flags) == 28, "AeFootContactTelemetry.topology_flags");
static_assert(offsetof(AeFootContactTelemetry, foot_l_lowest_world) == 32, "AeFootContactTelemetry.foot_l_lowest_world");
static_assert(offsetof(AeFootContactTelemetry, foot_l_ground_y) == 44, "AeFootContactTelemetry.foot_l_ground_y");
static_assert(offsetof(AeFootContactTelemetry, foot_r_lowest_world) == 48, "AeFootContactTelemetry.foot_r_lowest_world");
static_assert(offsetof(AeFootContactTelemetry, foot_r_ground_y) == 60, "AeFootContactTelemetry.foot_r_ground_y");
static_assert(offsetof(AeFootContactTelemetry, foot_l_vertical_err_mm) == 64, "AeFootContactTelemetry.foot_l_vertical_err_mm");
static_assert(offsetof(AeFootContactTelemetry, foot_r_vertical_err_mm) == 68, "AeFootContactTelemetry.foot_r_vertical_err_mm");
static_assert(offsetof(AeFootContactTelemetry, foot_l_effective_err_mm) == 72, "AeFootContactTelemetry.foot_l_effective_err_mm");
static_assert(offsetof(AeFootContactTelemetry, foot_r_effective_err_mm) == 76, "AeFootContactTelemetry.foot_r_effective_err_mm");
static_assert(offsetof(AeFootContactTelemetry, foot_l_stance_slip_mm) == 80, "AeFootContactTelemetry.foot_l_stance_slip_mm");
static_assert(offsetof(AeFootContactTelemetry, foot_r_stance_slip_mm) == 84, "AeFootContactTelemetry.foot_r_stance_slip_mm");
static_assert(offsetof(AeFootContactTelemetry, foot_l_contact_attenuation) == 88, "AeFootContactTelemetry.foot_l_contact_attenuation");
static_assert(offsetof(AeFootContactTelemetry, foot_r_contact_attenuation) == 92, "AeFootContactTelemetry.foot_r_contact_attenuation");
static_assert(offsetof(AeFootContactTelemetry, foot_l_sink_m) == 96, "AeFootContactTelemetry.foot_l_sink_m");
static_assert(offsetof(AeFootContactTelemetry, foot_r_sink_m) == 100, "AeFootContactTelemetry.foot_r_sink_m");
static_assert(offsetof(AeFootContactTelemetry, foot_l_obs_lum_under) == 104, "AeFootContactTelemetry.foot_l_obs_lum_under");
static_assert(offsetof(AeFootContactTelemetry, foot_l_obs_lum_ring) == 108, "AeFootContactTelemetry.foot_l_obs_lum_ring");
static_assert(offsetof(AeFootContactTelemetry, foot_r_obs_lum_under) == 112, "AeFootContactTelemetry.foot_r_obs_lum_under");
static_assert(offsetof(AeFootContactTelemetry, foot_r_obs_lum_ring) == 116, "AeFootContactTelemetry.foot_r_obs_lum_ring");
static_assert(offsetof(AeFootContactTelemetry, _pad0) == 120, "AeFootContactTelemetry._pad0");
static_assert(offsetof(AeFootContactTelemetry, _pad1) == 124, "AeFootContactTelemetry._pad1");

/* =========================================================================
 * 8. AeSceneFramePacketHeader (96 bytes, align 16)
 * ========================================================================= */
typedef struct AeSceneFramePacketHeader {
    alignas(16) char magic[8];
    uint32_t version;
    uint32_t frame_index;
    uint64_t sim_tick;
    uint64_t layout_hash;
    uint64_t payload_xxh3_64;
    uint64_t header_xxh3_64;
    uint32_t actor_count;
    uint32_t light_count;
    uint32_t vertex_count;
    uint32_t index_count;
    uint32_t bone_dq_count;
    uint32_t foot_telemetry_count;
    uint32_t flags;
    uint32_t hash_algo;
    float    sim_time_sec;
    float    dt_sec;
    uint32_t support_contact_count;
    uint32_t material_count;
} AeSceneFramePacketHeader;

static_assert(sizeof(AeSceneFramePacketHeader) == 96, "AeSceneFramePacketHeader must be 96 bytes");
static_assert(alignof(AeSceneFramePacketHeader) == 16, "AeSceneFramePacketHeader align must be 16");
static_assert(offsetof(AeSceneFramePacketHeader, magic) == 0, "AeSceneFramePacketHeader.magic");
static_assert(offsetof(AeSceneFramePacketHeader, version) == 8, "AeSceneFramePacketHeader.version");
static_assert(offsetof(AeSceneFramePacketHeader, frame_index) == 12, "AeSceneFramePacketHeader.frame_index");
static_assert(offsetof(AeSceneFramePacketHeader, sim_tick) == 16, "AeSceneFramePacketHeader.sim_tick");
static_assert(offsetof(AeSceneFramePacketHeader, layout_hash) == 24, "AeSceneFramePacketHeader.layout_hash");
static_assert(offsetof(AeSceneFramePacketHeader, payload_xxh3_64) == 32, "AeSceneFramePacketHeader.payload_xxh3_64");
static_assert(offsetof(AeSceneFramePacketHeader, header_xxh3_64) == 40, "AeSceneFramePacketHeader.header_xxh3_64");
static_assert(offsetof(AeSceneFramePacketHeader, actor_count) == 48, "AeSceneFramePacketHeader.actor_count");
static_assert(offsetof(AeSceneFramePacketHeader, light_count) == 52, "AeSceneFramePacketHeader.light_count");
static_assert(offsetof(AeSceneFramePacketHeader, vertex_count) == 56, "AeSceneFramePacketHeader.vertex_count");
static_assert(offsetof(AeSceneFramePacketHeader, index_count) == 60, "AeSceneFramePacketHeader.index_count");
static_assert(offsetof(AeSceneFramePacketHeader, bone_dq_count) == 64, "AeSceneFramePacketHeader.bone_dq_count");
static_assert(offsetof(AeSceneFramePacketHeader, foot_telemetry_count) == 68, "AeSceneFramePacketHeader.foot_telemetry_count");
static_assert(offsetof(AeSceneFramePacketHeader, flags) == 72, "AeSceneFramePacketHeader.flags");
static_assert(offsetof(AeSceneFramePacketHeader, hash_algo) == 76, "AeSceneFramePacketHeader.hash_algo");
static_assert(offsetof(AeSceneFramePacketHeader, sim_time_sec) == 80, "AeSceneFramePacketHeader.sim_time_sec");
static_assert(offsetof(AeSceneFramePacketHeader, dt_sec) == 84, "AeSceneFramePacketHeader.dt_sec");
static_assert(offsetof(AeSceneFramePacketHeader, support_contact_count) == 88, "AeSceneFramePacketHeader.support_contact_count");
static_assert(offsetof(AeSceneFramePacketHeader, material_count) == 92, "AeSceneFramePacketHeader.material_count");

/* =========================================================================
 * 9. Compile-Time/Runtime Layout Fingerprint (FNV-1a-64)
 * ========================================================================= */
static inline uint64_t ae_scene_fnv_mix(uint64_t h, uint64_t v) {
    h ^= v;
    h *= 1099511628211ULL;
    return h;
}

static inline uint64_t ae_scene_compute_layout_hash(void) {
    const uint64_t sig[] = {
        AE_SCENE_PACKET_VERSION,
        sizeof(AeGroundSample), alignof(AeGroundSample),
        offsetof(AeGroundSample, normal), offsetof(AeGroundSample, surface_kind),
        offsetof(AeGroundSample, snow_or_mud_sink_m),

        sizeof(AeSurfaceHit), alignof(AeSurfaceHit),
        offsetof(AeSurfaceHit, hit_pos), offsetof(AeSurfaceHit, distance),
        offsetof(AeSurfaceHit, normal), offsetof(AeSurfaceHit, support_id),
        offsetof(AeSurfaceHit, layer_index),

        sizeof(AeSupportContact), alignof(AeSupportContact),
        offsetof(AeSupportContact, entity_id), offsetof(AeSupportContact, effector_id),
        offsetof(AeSupportContact, support_id), offsetof(AeSupportContact, contact_pos),
        offsetof(AeSupportContact, normal), offsetof(AeSupportContact, expected_interval_s),

        sizeof(AeMaterialDesc), alignof(AeMaterialDesc),
        offsetof(AeMaterialDesc, material_id), offsetof(AeMaterialDesc, roughness),
        offsetof(AeMaterialDesc, base_color), offsetof(AeMaterialDesc, emissive),

        sizeof(AeDualQuat32), alignof(AeDualQuat32),
        offsetof(AeDualQuat32, real), offsetof(AeDualQuat32, dual),

        sizeof(AeSceneCamera), alignof(AeSceneCamera),
        offsetof(AeSceneCamera, fov_y_deg), offsetof(AeSceneCamera, width),

        sizeof(AeSceneLight), alignof(AeSceneLight),
        offsetof(AeSceneLight, color), offsetof(AeSceneLight, light_type),

        sizeof(AeSceneVertex), alignof(AeSceneVertex),
        offsetof(AeSceneVertex, tangent), offsetof(AeSceneVertex, material_id),
        offsetof(AeSceneVertex, contact_ao),

        sizeof(AeSceneActorHeader), alignof(AeSceneActorHeader),
        offsetof(AeSceneActorHeader, bone_count), offsetof(AeSceneActorHeader, bound_sphere),

        sizeof(AeFootContactTelemetry), alignof(AeFootContactTelemetry),
        offsetof(AeFootContactTelemetry, stance_mask),
        offsetof(AeFootContactTelemetry, foot_l_lowest_world),
        offsetof(AeFootContactTelemetry, foot_l_vertical_err_mm),
        offsetof(AeFootContactTelemetry, foot_l_stance_slip_mm),
        offsetof(AeFootContactTelemetry, foot_l_contact_attenuation),

        sizeof(AeSceneFramePacketHeader), alignof(AeSceneFramePacketHeader),
        offsetof(AeSceneFramePacketHeader, payload_xxh3_64),
        offsetof(AeSceneFramePacketHeader, foot_telemetry_count),
        offsetof(AeSceneFramePacketHeader, support_contact_count),
        offsetof(AeSceneFramePacketHeader, material_count)
    };
    uint64_t h = 14695981039346656037ULL;
    for (size_t i = 0; i < sizeof(sig) / sizeof(sig[0]); ++i) {
        h = ae_scene_fnv_mix(h, sig[i]);
    }
    return h;
}

#ifdef __cplusplus
} /* extern "C" */
#endif

#endif /* AE_SCENE_ABI_H */
