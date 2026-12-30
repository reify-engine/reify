// tests/verify/plugins/game_v03_practical.cpp
// Unified v0.3 Practical Real-Game ABI v3 Consumer Plugin:
//   - Exports `ae_game_v3_entry` (frozen ABI v3, 0-byte unchanged)
//   - Exports `ae_cut_v1_entry`  (2-page public/secret CutDescV1 for obligations + consensus ObserverViewFilter)
//   - Exports `ae_rig_pose_v1_entry` (2 rigged actors sharing mesh_id=0 with distinct 8-bone DQ palettes + 3 morph weights)
//   - Zero libm calls (uses ae::core::det_sin / det_cos / det_sqrt exclusively)

#include "ae/abi_v3.h"
#include "ae/core/det_math.hpp"
#include "ae/core/hash.hpp"
#include "ae/cut_desc_v1.h"
#include "ae/rig_pose_v1.h"

#include <cstdint>
#include <cstring>

namespace {

constexpr uint64_t kMagic             = 0xAE03030350524143ULL;
constexpr uint32_t kSchemaVersion     = 1u;
constexpr uint32_t kActionCleaveFire   = 1u;
constexpr uint32_t kActionTriggerTrap  = 2u;
constexpr uint32_t kActionSetSecretSeed= 3u;
constexpr uint32_t kInvalidSkin       = 0xFFFFFFFFu;
constexpr uint32_t kInstCastRecv      = 3u;
constexpr uint32_t kActorBoneCount    = 8u;
constexpr uint32_t kActorMorphCount   = 3u;

// 2-page deterministic state (8192 bytes, 64-byte aligned):
//   Page 0 [0..4095]:    PUBLIC_VIEW gameplay state (actors, wall breach, projectile, public trap damage)
//   Page 1 [4096..8191]: SECRET_STATE Room B hidden trap seed (must NEVER leak before trap_triggered)
struct PracticalPage0Fields {
    uint64_t magic;
    uint32_t schema_version;
    uint32_t wall_cleaved;
    uint64_t seed;
    uint64_t tick;
    uint64_t breach_tick;
    float    actor1_pos[3];
    float    actor1_phase;
    float    actor2_pos[3];
    float    actor2_phase;
    uint32_t proj_active;
    uint32_t proj_passed_breach;
    float    proj_pos[3];
    float    proj_vx;
    uint32_t trap_triggered;
    uint32_t trap_damage_public;
    uint64_t public_hash_64;
    uint64_t full_state_hash_64;
    AeRationalClock clock;
    char     last_error[128];
};

struct alignas(64) PracticalGameState {
    // --- Page 0: Public View [0..4095] ---
    uint64_t magic;
    uint32_t schema_version;
    uint32_t wall_cleaved;
    uint64_t seed;
    uint64_t tick;
    uint64_t breach_tick;
    float    actor1_pos[3];
    float    actor1_phase;
    float    actor2_pos[3];
    float    actor2_phase;
    uint32_t proj_active;
    uint32_t proj_passed_breach;
    float    proj_pos[3];
    float    proj_vx;
    uint32_t trap_triggered;
    uint32_t trap_damage_public;
    uint64_t public_hash_64;
    uint64_t full_state_hash_64;
    AeRationalClock clock;
    char     last_error[128];
    uint8_t  page0_pad[4096u - sizeof(PracticalPage0Fields)];

    // --- Page 1: Secret State [4096..8191] ---
    uint64_t room_b_secret_trap_seed;
    uint8_t  page1_pad[4096u - 8u];
};

static_assert(sizeof(PracticalGameState) == 8192u, "PracticalGameState must be 2 x 4KiB pages");
static_assert(offsetof(PracticalGameState, room_b_secret_trap_seed) == 4096u, "Secret seed must start at page 1");
static_assert(alignof(PracticalGameState) >= 64u);

uint64_t computePublicHash(const PracticalGameState& s) noexcept {
    return ae::core::xxh3_64(&s, offsetof(PracticalGameState, public_hash_64), 0xAE030001ULL);
}

uint64_t computeFullHash(const PracticalGameState& s) noexcept {
    const uint64_t h0 = computePublicHash(s);
    const uint64_t h1 = ae::core::xxh3_64(&s.room_b_secret_trap_seed, sizeof(s.room_b_secret_trap_seed), h0 ^ 0xAE030002ULL);
    return h1;
}

void setTransformCol4x4(float m[16], float sx, float sy, float sz, float tx, float ty, float tz) noexcept {
    std::memset(m, 0, sizeof(float) * 16u);
    m[0]  = sx;
    m[5]  = sy;
    m[10] = sz;
    m[15] = 1.0f;
    m[12] = tx;
    m[13] = ty;
    m[14] = tz;
}

AeRigDualQuatV1 makeDetDualQuat(float axis_x, float axis_y, float axis_z, float angle_rad,
                                float tx, float ty, float tz) noexcept {
    const float al = ae::core::det_sqrt(axis_x * axis_x + axis_y * axis_y + axis_z * axis_z);
    const float nx = (al > 1e-6f) ? (axis_x / al) : 0.0f;
    const float ny = (al > 1e-6f) ? (axis_y / al) : 1.0f;
    const float nz = (al > 1e-6f) ? (axis_z / al) : 0.0f;
    const float hs = ae::core::det_sin(0.5f * angle_rad);
    const float hc = ae::core::det_cos(0.5f * angle_rad);
    const float rx = nx * hs;
    const float ry = ny * hs;
    const float rz = nz * hs;
    const float rw = hc;
    const float dx = 0.5f * ( tx * rw + ty * rz - tz * ry);
    const float dy = 0.5f * (-tx * rz + ty * rw + tz * rx);
    const float dz = 0.5f * ( tx * ry - ty * rx + tz * rw);
    const float dw = 0.5f * (-tx * rx - ty * ry - tz * rz);
    AeRigDualQuatV1 dq{};
    dq.real[0] = (rx == 0.0f) ? 0.0f : rx;
    dq.real[1] = (ry == 0.0f) ? 0.0f : ry;
    dq.real[2] = (rz == 0.0f) ? 0.0f : rz;
    dq.real[3] = (rw == 0.0f) ? 0.0f : rw;
    dq.dual[0] = (dx == 0.0f) ? 0.0f : dx;
    dq.dual[1] = (dy == 0.0f) ? 0.0f : dy;
    dq.dual[2] = (dz == 0.0f) ? 0.0f : dz;
    dq.dual[3] = (dw == 0.0f) ? 0.0f : dw;
    return dq;
}

void pg_get_spec(AeGameSpecV3* out) {
    if (!out) return;
    std::memset(out, 0, sizeof(*out));
    out->abi_version          = AE_ABI_VERSION_3;
    out->struct_size          = static_cast<uint32_t>(sizeof(AeGameSpecV3));
    out->layout_hash          = ae_abi_v3_compute_layout_hash();
    out->default_seed         = 20261229ULL;
    out->state_bytes          = static_cast<uint32_t>(sizeof(PracticalGameState));
    out->state_align          = static_cast<uint32_t>(alignof(PracticalGameState));
    out->state_schema_version = kSchemaVersion;
    out->max_entities         = 32u;
    out->max_hud_slots        = 4u;
    out->max_events_per_tick  = 32u;
    out->render_width         = 320u;
    out->render_height        = 180u;
    out->l3_required_cells    = 1u;
    out->hash_algorithm       = AE_HASH_ALGO_XXH3_64;
    out->endianness           = AE_ENDIAN_LITTLE;
    out->capability_flags     = AE_CAP_BIT_3D_SCENE | AE_CAP_BIT_TEXT_UI;
    out->coords               = ae_coord_contract_default();
    out->clock                = ae_clock_init_60hz_48khz(0ULL);
    std::memcpy(out->game_id, "v03_practical_game", 19u);
    std::memcpy(out->version, "0.3.0", 6u);
}

int pg_create(uint64_t seed,
              const uint8_t* config_bytes, uint32_t config_len,
              const uint8_t* /*data_pack_bytes*/, uint32_t /*data_pack_len*/,
              void* state_buf) {
    if (!state_buf) return AE_V3_ERR_INVALID_ARG;
    auto* s = static_cast<PracticalGameState*>(state_buf);
    std::memset(s, 0, sizeof(*s));
    s->magic              = kMagic;
    s->schema_version     = kSchemaVersion;
    s->seed               = seed;
    s->wall_cleaved       = 0u;
    s->tick               = 0u;
    s->breach_tick        = 0u;
    s->actor1_pos[0]      = -2.1f; s->actor1_pos[1] = 1.0f; s->actor1_pos[2] = 0.6f;
    s->actor1_phase       = 0.10f;
    s->actor2_pos[0]      =  2.1f; s->actor2_pos[1] = 1.0f; s->actor2_pos[2] = 0.6f;
    s->actor2_phase       = 0.65f;
    s->proj_active        = 0u;
    s->proj_passed_breach = 0u;
    s->proj_pos[0]        = -2.0f; s->proj_pos[1] = 1.15f; s->proj_pos[2] = 0.0f;
    s->proj_vx            = 0.0f;
    s->trap_triggered     = 0u;
    s->trap_damage_public = 0u;
    s->clock              = ae_clock_init_60hz_48khz(0ULL);

    // Allow deterministic secret trap seed override via 8-byte config_bytes (for fog-of-war proof)
    if (config_bytes && config_len >= 8u) {
        uint64_t secret = 0ULL;
        std::memcpy(&secret, config_bytes, 8u);
        s->room_b_secret_trap_seed = secret;
    } else {
        s->room_b_secret_trap_seed = (seed ^ 0x5EC4E7BEEF000001ULL);
    }

    s->public_hash_64     = computePublicHash(*s);
    s->full_state_hash_64 = computeFullHash(*s);
    return AE_V3_OK;
}

void pg_destroy(void* state_buf) {
    if (state_buf) std::memset(state_buf, 0, sizeof(PracticalGameState));
}

int pg_step(void* state_buf,
            const AeInputEventV3* events, uint32_t event_count,
            const uint8_t* /*payload_bytes*/, uint32_t /*payload_len*/,
            const AeHostSpeedV3* /*host_speed*/,
            AeStepSummaryV3* out_summary,
            AeCommandResultV3* out_cmd_results,
            uint32_t* io_cmd_result_count) {
    if (!state_buf || !out_summary) return AE_V3_ERR_INVALID_ARG;
    auto* s = static_cast<PracticalGameState*>(state_buf);
    if (s->magic != kMagic) return AE_V3_ERR_CORRUPT_STATE;

    uint32_t written = 0u;
    const uint32_t cap = io_cmd_result_count ? *io_cmd_result_count : 0u;
    for (uint32_t i = 0u; i < event_count; ++i) {
        const auto& ev = events[i];
        AeCommandResultV3 cr{};
        cr.command_id = ev.command_id;
        cr.status     = AE_CMD_ACCEPTED;
        if (ev.action == kActionCleaveFire) {
            if (s->wall_cleaved == 0u) {
                s->wall_cleaved = 1u;
                s->breach_tick  = s->tick;
            }
            s->proj_active = 1u;
            s->proj_pos[0] = -2.0f;
            s->proj_pos[1] = 1.15f;
            s->proj_pos[2] = 0.0f;
            s->proj_vx     = 0.55f;
        } else if (ev.action == kActionTriggerTrap) {
            s->trap_triggered     = 1u;
            s->trap_damage_public = static_cast<uint32_t>(10ULL + (s->room_b_secret_trap_seed % 90ULL));
        } else if (ev.action == kActionSetSecretSeed) {
            s->room_b_secret_trap_seed = static_cast<uint64_t>(ev.v[0]);
        } else if (ev.action == 99u) {
            // Deliberately writes an unhashed field (outside computeFullHash) to verify U11 raw save_state diffing.
            const uint64_t uv = static_cast<uint64_t>(ev.v[0]);
            std::memcpy(s->page0_pad, &uv, sizeof(uv));
        }
        if (out_cmd_results && written < cap) {
            out_cmd_results[written++] = cr;
        }
    }
    if (io_cmd_result_count) *io_cmd_result_count = written;

    // Deterministic scheduled wall cleave at tick 5 if not already triggered via input
    if (s->tick == 5u && s->wall_cleaved == 0u) {
        s->wall_cleaved = 1u;
        s->breach_tick  = s->tick;
        s->proj_active  = 1u;
        s->proj_pos[0]  = -2.0f;
        s->proj_pos[1]  = 1.15f;
        s->proj_pos[2]  = 0.0f;
        s->proj_vx      = 0.55f;
    }

    // Independent animation phases & subtle motion for Actor 1 & Actor 2
    s->actor1_phase += 0.045f;
    if (s->actor1_phase >= 1.0f) s->actor1_phase -= 1.0f;
    s->actor2_phase += 0.075f;
    if (s->actor2_phase >= 1.0f) s->actor2_phase -= 1.0f;

    s->actor1_pos[0] = -2.1f + 0.18f * ae::core::det_sin(s->actor1_phase * 6.2831853f);
    s->actor2_pos[0] =  2.1f + 0.18f * ae::core::det_cos(s->actor2_phase * 6.2831853f);

    // Advance projectile; crosses cleaved breach at x=0 into Room B and triggers trap at x >= 1.5
    if (s->proj_active != 0u) {
        const float next_x = s->proj_pos[0] + s->proj_vx;
        if (s->wall_cleaved == 0u && s->proj_pos[0] < -0.25f && next_x >= -0.25f) {
            s->proj_pos[0] = -0.30f;
            s->proj_vx     = -0.20f; // Bounce off intact wall
        } else {
            s->proj_pos[0] = next_x;
            if (s->wall_cleaved != 0u && s->proj_pos[0] > 0.35f) {
                s->proj_passed_breach = 1u;
            }
            if (s->proj_pos[0] >= 1.5f && s->trap_triggered == 0u) {
                s->trap_triggered     = 1u;
                s->trap_damage_public = static_cast<uint32_t>(10ULL + (s->room_b_secret_trap_seed % 90ULL));
            }
        }
    }

    uint32_t ab = 0u;
    bool sub = false;
    (void)ae_clock_advance_tick(&s->clock, &ab, &sub);
    ++s->tick;

    s->public_hash_64     = computePublicHash(*s);
    s->full_state_hash_64 = computeFullHash(*s);

    std::memset(out_summary, 0, sizeof(*out_summary));
    out_summary->tick                 = s->tick;
    out_summary->state_hash_64        = s->full_state_hash_64;
    out_summary->exec_state           = AE_EXEC_RUNNING;
    out_summary->entity_count         = 4u + (s->proj_active ? 1u : 0u);
    out_summary->command_result_count = written;
    out_summary->status_flags         = (s->wall_cleaved ? 1u : 0u) | (s->trap_triggered ? 2u : 0u);
    return AE_V3_OK;
}

int pg_build_frame(const void* state_buf,
                   const void* prev_state_buf,
                   double /*alpha*/,
                   const AeFrameRecorderV3* rec,
                   void* rec_ctx) {
    if (!state_buf || !rec) return AE_V3_ERR_INVALID_ARG;
    const auto* s = static_cast<const PracticalGameState*>(state_buf);
    const auto* p = prev_state_buf ? static_cast<const PracticalGameState*>(prev_state_buf) : s;

    if (rec->set_camera) {
        AeFrameCameraV3 cam{};
        cam.position[0] = 0.0f; cam.position[1] = 2.3f; cam.position[2] = 6.8f;
        cam.target[0]   = 0.0f; cam.target[1]   = 1.1f; cam.target[2]   = 0.0f;
        cam.up[0]       = 0.0f; cam.up[1]       = 1.0f; cam.up[2]       = 0.0f;
        cam.fov_y_deg   = 44.0f;
        cam.z_near      = 0.05f;
        cam.z_far       = 60.0f;
        cam.width       = 320u;
        cam.height      = 180u;
        cam.aspect      = 320.0f / 180.0f;
        cam.exposure    = 1.15f;
        rec->set_camera(rec_ctx, &cam);
    }

    if (rec->push_light) {
        AeFrameLightV3 sun{};
        sun.light_type   = 0u;
        sun.direction[0] = -0.35f; sun.direction[1] = -0.82f; sun.direction[2] = -0.45f;
        sun.color[0]     = 1.0f;   sun.color[1]     = 0.96f;  sun.color[2]     = 0.90f;
        sun.intensity    = 3.0f;
        rec->push_light(rec_ctx, &sun);
    }

    if (rec->push_instance_3d) {
        // 0: Floor (mesh_id=1, mat_id=1)
        AeFrameInstance3DV3 floorInst{};
        floorInst.instance_id      = 1u;
        floorInst.mesh_id          = 1u;
        floorInst.material_id      = 1u;
        floorInst.skin_pose_offset = kInvalidSkin;
        floorInst.flags            = kInstCastRecv;
        setTransformCol4x4(floorInst.transform,      1.0f, 1.0f, 1.0f, 0.0f, 0.0f, 0.0f);
        setTransformCol4x4(floorInst.prev_transform, 1.0f, 1.0f, 1.0f, 0.0f, 0.0f, 0.0f);
        rec->push_instance_3d(rec_ctx, &floorInst);

        // 1: Destructible Wall (mesh_id=2, mat_id=2): solid slab before cleave -> split pillars after cleave!
        if (s->wall_cleaved == 0u) {
            AeFrameInstance3DV3 wallInst{};
            wallInst.instance_id      = 20u;
            wallInst.mesh_id          = 2u;
            wallInst.material_id      = 2u;
            wallInst.skin_pose_offset = kInvalidSkin;
            wallInst.flags            = kInstCastRecv;
            setTransformCol4x4(wallInst.transform,      2.8f, 2.4f, 0.45f, 0.0f, 1.2f, 0.2f);
            setTransformCol4x4(wallInst.prev_transform, 2.8f, 2.4f, 0.45f, 0.0f, 1.2f, 0.2f);
            rec->push_instance_3d(rec_ctx, &wallInst);
        } else {
            AeFrameInstance3DV3 jambL{};
            jambL.instance_id      = 21u;
            jambL.mesh_id          = 2u;
            jambL.material_id      = 2u;
            jambL.skin_pose_offset = kInvalidSkin;
            jambL.flags            = kInstCastRecv;
            setTransformCol4x4(jambL.transform,      0.65f, 2.4f, 0.45f, -1.35f, 1.2f, 0.2f);
            setTransformCol4x4(jambL.prev_transform, 0.65f, 2.4f, 0.45f, -1.35f, 1.2f, 0.2f);
            rec->push_instance_3d(rec_ctx, &jambL);

            AeFrameInstance3DV3 jambR{};
            jambR.instance_id      = 22u;
            jambR.mesh_id          = 2u;
            jambR.material_id      = 2u;
            jambR.skin_pose_offset = kInvalidSkin;
            jambR.flags            = kInstCastRecv;
            setTransformCol4x4(jambR.transform,      0.65f, 2.4f, 0.45f, 1.35f, 1.2f, 0.2f);
            setTransformCol4x4(jambR.prev_transform, 0.65f, 2.4f, 0.45f, 1.35f, 1.2f, 0.2f);
            rec->push_instance_3d(rec_ctx, &jambR);
        }

        // 2 & 3: Actor 1 (object_id=101) & Actor 2 (object_id=102) BOTH sharing mesh_id=0!
        AeFrameInstance3DV3 a1{};
        a1.instance_id      = 101u;
        a1.mesh_id          = 0u;
        a1.material_id      = 0u;
        a1.skin_pose_offset = kInvalidSkin;
        a1.flags            = kInstCastRecv;
        setTransformCol4x4(a1.transform,      1.3f, 1.3f, 1.3f, s->actor1_pos[0], s->actor1_pos[1], s->actor1_pos[2]);
        setTransformCol4x4(a1.prev_transform, 1.3f, 1.3f, 1.3f, p->actor1_pos[0], p->actor1_pos[1], p->actor1_pos[2]);
        rec->push_instance_3d(rec_ctx, &a1);

        AeFrameInstance3DV3 a2{};
        a2.instance_id      = 102u;
        a2.mesh_id          = 0u;
        a2.material_id      = 0u;
        a2.skin_pose_offset = kInvalidSkin;
        a2.flags            = kInstCastRecv;
        setTransformCol4x4(a2.transform,      1.3f, 1.3f, 1.3f, s->actor2_pos[0], s->actor2_pos[1], s->actor2_pos[2]);
        setTransformCol4x4(a2.prev_transform, 1.3f, 1.3f, 1.3f, p->actor2_pos[0], p->actor2_pos[1], p->actor2_pos[2]);
        rec->push_instance_3d(rec_ctx, &a2);

        // 4: Dynamic Projectile (mesh_id=3, mat_id=3)
        if (s->proj_active != 0u) {
            AeFrameInstance3DV3 pr{};
            pr.instance_id      = 201u;
            pr.mesh_id          = 3u;
            pr.material_id      = 3u;
            pr.skin_pose_offset = kInvalidSkin;
            pr.flags            = kInstCastRecv;
            setTransformCol4x4(pr.transform,      0.65f, 0.65f, 0.65f, s->proj_pos[0], s->proj_pos[1], s->proj_pos[2]);
            setTransformCol4x4(pr.prev_transform, 0.65f, 0.65f, 0.65f, p->proj_pos[0], p->proj_pos[1], p->proj_pos[2]);
            rec->push_instance_3d(rec_ctx, &pr);
        }
    }
    return AE_V3_OK;
}

int pg_extract_entities(const void* state_buf,
                        AeEntityObsHeader* out_header,
                        AeEntityObsRecord* out_records,
                        uint32_t record_capacity) {
    if (!state_buf || !out_header) return AE_V3_ERR_INVALID_ARG;
    const auto* s = static_cast<const PracticalGameState*>(state_buf);

    const AeCoordContract cc = ae_coord_contract_default();
    std::memset(out_header, 0, sizeof(*out_header));
    out_header->magic            = AE_ENTITY_OBS_MAGIC;
    out_header->version          = AE_ENTITY_OBS_VERSION;
    out_header->record_stride    = static_cast<uint32_t>(sizeof(AeEntityObsRecord));
    out_header->entity_count     = 3u;
    out_header->entity_capacity  = record_capacity;
    out_header->coord_handedness = cc.handedness;
    out_header->coord_up_axis    = cc.up_axis;
    out_header->coord_cam_fwd    = cc.camera_forward;
    out_header->tick             = s->tick;
    out_header->total_byte_len   = sizeof(AeEntityObsHeader) + 3u * sizeof(AeEntityObsRecord);
    out_header->state_hash_64    = s->full_state_hash_64; // Full hash includes secret seed (tests U5!)

    if (!out_records || record_capacity < 3u) return AE_V3_ERR_BUFFER_TOO_SMALL;
    std::memset(out_records, 0, sizeof(AeEntityObsRecord) * 3u);

    // Entity 101: Actor 1 (takes trap_damage_public ONLY after trap_triggered == 1)
    out_records[0].entity_id  = 101u;
    out_records[0].group_id   = 1u;
    out_records[0].pos_um[0]  = static_cast<int64_t>(s->actor1_pos[0] * 1000000.0f);
    out_records[0].pos_um[1]  = static_cast<int64_t>(s->actor1_pos[1] * 1000000.0f);
    out_records[0].pos_um[2]  = static_cast<int64_t>(s->actor1_pos[2] * 1000000.0f);
    out_records[0].rot_xyzw[3]= 1.0f;
    out_records[0].health     = 100 - static_cast<int32_t>(s->trap_damage_public);
    out_records[0].max_health = 100;

    // Entity 102: Actor 2
    out_records[1].entity_id  = 102u;
    out_records[1].group_id   = 1u;
    out_records[1].pos_um[0]  = static_cast<int64_t>(s->actor2_pos[0] * 1000000.0f);
    out_records[1].pos_um[1]  = static_cast<int64_t>(s->actor2_pos[1] * 1000000.0f);
    out_records[1].pos_um[2]  = static_cast<int64_t>(s->actor2_pos[2] * 1000000.0f);
    out_records[1].rot_xyzw[3]= 1.0f;
    out_records[1].health     = 100;
    out_records[1].max_health = 100;

    // Entity 201: Projectile / Wall status
    out_records[2].entity_id  = 201u;
    out_records[2].group_id   = 2u;
    out_records[2].pos_um[0]  = static_cast<int64_t>(s->proj_pos[0] * 1000000.0f);
    out_records[2].pos_um[1]  = static_cast<int64_t>(s->proj_pos[1] * 1000000.0f);
    out_records[2].pos_um[2]  = static_cast<int64_t>(s->proj_pos[2] * 1000000.0f);
    out_records[2].rot_xyzw[3]= 1.0f;
    out_records[2].flags      = s->wall_cleaved | (s->proj_passed_breach << 1u) | (s->trap_triggered << 2u);
    return AE_V3_OK;
}

int pg_save_state(const void* state_buf, uint8_t* dst, uint32_t cap, uint32_t* out_len) {
    if (!state_buf || !out_len) return AE_V3_ERR_INVALID_ARG;
    *out_len = static_cast<uint32_t>(sizeof(PracticalGameState));
    if (!dst || cap < sizeof(PracticalGameState)) return AE_V3_ERR_BUFFER_TOO_SMALL;
    std::memcpy(dst, state_buf, sizeof(PracticalGameState));
    return AE_V3_OK;
}

int pg_load_state(void* state_buf, const uint8_t* src, uint32_t src_len) {
    if (!state_buf || !src || src_len != sizeof(PracticalGameState)) return AE_V3_ERR_INVALID_ARG;
    std::memcpy(state_buf, src, sizeof(PracticalGameState));
    return AE_V3_OK;
}

const char* pg_get_last_error(const void* state_buf) {
    if (!state_buf) return "";
    return static_cast<const PracticalGameState*>(state_buf)->last_error;
}

// =========================================================================
// Optional Sidecar 1: `ae_rig_pose_v1_entry` (Per-Instance Bone DQ & Morph)
// =========================================================================
struct RigScratchLayout {
    AeRigInstanceOverrideV1 overrides[2];
    AeRigDualQuatV1         curr_bones[2 * kActorBoneCount];
    AeRigDualQuatV1         prev_bones[2 * kActorBoneCount];
    float                   curr_morph[2 * kActorMorphCount];
    float                   prev_morph[2 * kActorMorphCount];
};

int pg_query_frame_rig(const void* state_buf,
                       const void* prev_state_buf,
                       double /*alpha*/,
                       AeRigFrameDescV1* out_desc,
                       void* scratch_buf,
                       uint32_t scratch_bytes) {
    if (!state_buf || !out_desc || !scratch_buf) return AE_RIG_POSE_ERR_NULL;
    if (scratch_bytes < static_cast<uint32_t>(sizeof(RigScratchLayout))) {
        return AE_RIG_POSE_ERR_BUFFER_TOO_SMALL;
    }
    const auto* s = static_cast<const PracticalGameState*>(state_buf);
    const auto* p = prev_state_buf ? static_cast<const PracticalGameState*>(prev_state_buf) : s;

    // Aligned placement inside caller scratch buffer
    auto* lay = reinterpret_cast<RigScratchLayout*>(scratch_buf);
    std::memset(lay, 0, sizeof(*lay));

    // Actor 1 (object_id=101, mesh_id=0): Attack swing (+angle) + distinct morph weights
    const float a1CurrAng =  0.40f + 0.35f * ae::core::det_sin(s->actor1_phase * 6.2831853f);
    const float a1PrevAng =  0.40f + 0.35f * ae::core::det_sin(p->actor1_phase * 6.2831853f);
    // Actor 2 (object_id=102, mesh_id=0): Hit-react recoil (-angle) + distinct morph weights
    const float a2CurrAng = -0.55f + 0.30f * ae::core::det_cos(s->actor2_phase * 6.2831853f);
    const float a2PrevAng = -0.55f + 0.30f * ae::core::det_cos(p->actor2_phase * 6.2831853f);

    for (uint32_t b = 0u; b < kActorBoneCount; ++b) {
        const float w = 0.25f + 0.12f * static_cast<float>(b);
        lay->curr_bones[b] = makeDetDualQuat(0.0f, 0.0f, 1.0f, a1CurrAng * w, 0.05f * w, 0.02f * w, 0.0f);
        lay->prev_bones[b] = makeDetDualQuat(0.0f, 0.0f, 1.0f, a1PrevAng * w, 0.05f * w, 0.02f * w, 0.0f);

        lay->curr_bones[kActorBoneCount + b] = makeDetDualQuat(0.0f, 1.0f, 0.0f, a2CurrAng * w, -0.04f * w, 0.06f * w, 0.0f);
        lay->prev_bones[kActorBoneCount + b] = makeDetDualQuat(0.0f, 1.0f, 0.0f, a2PrevAng * w, -0.04f * w, 0.06f * w, 0.0f);
    }

    lay->curr_morph[0] = 0.85f; lay->curr_morph[1] = 0.20f; lay->curr_morph[2] = 0.10f;
    lay->prev_morph[0] = 0.80f; lay->prev_morph[1] = 0.18f; lay->prev_morph[2] = 0.10f;

    lay->curr_morph[3] = 0.10f; lay->curr_morph[4] = 0.90f; lay->curr_morph[5] = 0.65f;
    lay->prev_morph[3] = 0.12f; lay->prev_morph[4] = 0.84f; lay->prev_morph[5] = 0.60f;

    // Override 0 -> Actor 1 (object_id = 101, mesh_id = 0)
    lay->overrides[0].object_id                = 101u;
    lay->overrides[0].instance_index           = AE_RIG_POSE_INVALID_INDEX;
    lay->overrides[0].mesh_id                  = 0u;
    lay->overrides[0].flags                    = AE_RIG_OVERRIDE_HAS_EXPLICIT_PALETTE |
                                                 AE_RIG_OVERRIDE_HAS_PREV_PALETTE |
                                                 AE_RIG_OVERRIDE_HAS_MORPH_WEIGHTS |
                                                 AE_RIG_OVERRIDE_HAS_PREV_MORPH;
    lay->overrides[0].bone_palette_offset      = 0u;
    lay->overrides[0].prev_bone_palette_offset = 0u;
    lay->overrides[0].bone_count               = kActorBoneCount;
    lay->overrides[0].clip_index               = -1;
    lay->overrides[0].morph_offset             = 0u;
    lay->overrides[0].prev_morph_offset        = 0u;
    lay->overrides[0].morph_count              = kActorMorphCount;

    // Override 1 -> Actor 2 (object_id = 102, mesh_id = 0)
    lay->overrides[1].object_id                = 102u;
    lay->overrides[1].instance_index           = AE_RIG_POSE_INVALID_INDEX;
    lay->overrides[1].mesh_id                  = 0u;
    lay->overrides[1].flags                    = AE_RIG_OVERRIDE_HAS_EXPLICIT_PALETTE |
                                                 AE_RIG_OVERRIDE_HAS_PREV_PALETTE |
                                                 AE_RIG_OVERRIDE_HAS_MORPH_WEIGHTS |
                                                 AE_RIG_OVERRIDE_HAS_PREV_MORPH;
    lay->overrides[1].bone_palette_offset      = kActorBoneCount;
    lay->overrides[1].prev_bone_palette_offset = kActorBoneCount;
    lay->overrides[1].bone_count               = kActorBoneCount;
    lay->overrides[1].clip_index               = -1;
    lay->overrides[1].morph_offset             = kActorMorphCount;
    lay->overrides[1].prev_morph_offset        = kActorMorphCount;
    lay->overrides[1].morph_count              = kActorMorphCount;

    std::memset(out_desc, 0, sizeof(*out_desc));
    out_desc->override_count     = 2u;
    out_desc->curr_bone_count    = 2u * kActorBoneCount;
    out_desc->prev_bone_count    = 2u * kActorBoneCount;
    out_desc->morph_weight_count = 2u * kActorMorphCount;
    out_desc->prev_morph_count   = 2u * kActorMorphCount;
    out_desc->overrides          = lay->overrides;
    out_desc->curr_bones         = lay->curr_bones;
    out_desc->prev_bones         = lay->prev_bones;
    out_desc->morph_weights      = lay->curr_morph;
    out_desc->prev_morph_weights = lay->prev_morph;
    out_desc->pose_hash_64       = ae_rig_frame_desc_v1_hash(out_desc);
    return AE_RIG_POSE_OK;
}

// =========================================================================
// Optional Sidecar 2: `ae_cut_v1_entry` (Public Page 0 + Secret Page 1)
// =========================================================================
const AeStateFieldDescV1 kCutFields[2] = {
    {
        /*field_id=*/1u,
        /*byte_offset=*/0u,
        /*element_count=*/static_cast<uint32_t>(offsetof(PracticalGameState, full_state_hash_64)),
        /*stride_bytes=*/1u,
        /*scalar_type=*/AE_SCALAR_U8,
        /*quant_shift=*/0u,
        /*flags=*/AE_FIELD_FLAG_PUBLIC_VIEW | AE_FIELD_FLAG_DIFF_SENSITIVE,
        /*inv_min=*/0.0f,
        /*inv_max=*/255.0f
    },
    {
        /*field_id=*/2u,
        /*byte_offset=*/static_cast<uint32_t>(offsetof(PracticalGameState, room_b_secret_trap_seed)),
        /*element_count=*/1u,
        /*stride_bytes=*/8u,
        /*scalar_type=*/AE_SCALAR_U64,
        /*quant_shift=*/0u,
        /*flags=*/AE_FIELD_FLAG_SECRET_STATE,
        /*inv_min=*/0.0f,
        /*inv_max=*/0.0f
    }
};

const AeCutPortDescV1 kCutPorts[1] = {
    {
        /*port_id=*/1u,
        /*channel_kind=*/AE_CUT_CHANNEL_FRAME_DRAW,
        /*zone=*/AE_CUT_ZONE_A,
        /*flags=*/AE_CUT_PORT_FLAG_PUBLIC_OBSERVABLE,
        /*deadline_ns=*/16666666ULL,
        /*wcet_min_ns=*/100000ULL,
        /*wcet_max_ns=*/800000ULL
    }
};

} // namespace

extern "C" {

#if defined(_WIN32)
#define AE_TEST_EXPORT __declspec(dllexport)
#else
#define AE_TEST_EXPORT __attribute__((visibility("default")))
#endif

const char* pg_get_outcome_name(uint32_t outcome_code) {
    switch (outcome_code) {
        case 0:  return "running";
        case 1:  return "wall_breached";
        case 2:  return "trap_triggered";
        default: return "unknown";
    }
}

AE_TEST_EXPORT const AeGameV3* ae_game_v3_entry(void) {
    static AeGameV3 table{};
    static bool inited = false;
    if (!inited) {
        std::memset(&table, 0, sizeof(table));
        table.abi_version          = AE_ABI_VERSION_3;
        table.struct_size          = static_cast<uint32_t>(sizeof(AeGameV3));
        table.layout_hash          = ae_abi_v3_compute_layout_hash();
        table.state_schema_version = kSchemaVersion;
        table.state_bytes          = static_cast<uint32_t>(sizeof(PracticalGameState));
        table.state_align          = static_cast<uint32_t>(alignof(PracticalGameState));
        table.max_entities         = 32u;
        table.max_events_per_tick  = 32u;
        table.l3_cell_count        = 0u;
        table.get_spec             = &pg_get_spec;
        table.create_v3            = &pg_create;
        table.destroy              = &pg_destroy;
        table.step_v3              = &pg_step;
        table.build_frame          = &pg_build_frame;
        table.extract_entities     = &pg_extract_entities;
        table.save_state           = &pg_save_state;
        table.load_state           = &pg_load_state;
        table.get_outcome_name     = &pg_get_outcome_name;
        table.get_last_error       = &pg_get_last_error;
        inited = true;
    }
    return &table;
}

AE_TEST_EXPORT const AeRigPoseV1* ae_rig_pose_v1_entry(void) {
    static AeRigPoseV1 rig{};
    static bool inited = false;
    if (!inited) {
        std::memset(&rig, 0, sizeof(rig));
        rig.rig_version     = AE_RIG_POSE_V1_VERSION;
        rig.struct_size     = static_cast<uint32_t>(sizeof(AeRigPoseV1));
        rig.layout_hash     = ae_rig_pose_v1_compute_layout_hash();
        rig.v3_layout_hash  = ae_abi_v3_compute_layout_hash();
        rig.max_bones       = 2u * kActorBoneCount;
        rig.scratch_bytes   = static_cast<uint32_t>(sizeof(RigScratchLayout));
        rig.query_frame_rig = &pg_query_frame_rig;
        inited = true;
    }
    return &rig;
}

AE_TEST_EXPORT const AeCutDescV1* ae_cut_v1_entry(void) {
    static AeCutDescV1 cut{};
    static bool inited = false;
    if (!inited) {
        std::memset(&cut, 0, sizeof(cut));
        cut.cut_version           = AE_CUT_DESC_VERSION_1;
        cut.struct_size           = static_cast<uint32_t>(sizeof(AeCutDescV1));
        cut.layout_hash           = ae_cut_v1_compute_layout_hash();
        cut.v3_layout_hash        = ae_abi_v3_compute_layout_hash();
        cut.rules_identity_hash   = 0xAE03000100020003ULL;
        cut.compiler_profile_hash = 0xC0300001ULL;
        cut.state_schema_version  = kSchemaVersion;
        cut.state_bytes           = static_cast<uint32_t>(sizeof(PracticalGameState));
        cut.field_count           = 2u;
        cut.port_count            = 1u;
        cut.kernel_count          = 0u;
        cut.default_confidence    = AE_CUT_CONF_OBSERVED;
        cut.fields                = kCutFields;
        cut.ports                 = kCutPorts;
        cut.kernels               = nullptr;
        inited = true;
    }
    return &cut;
}

} // extern "C"
