// tests/e5_verify/plugins/game_v3_full.cpp — Comprehensive Native ABI v3 Test Plugin.
// Exercises EVERY ABI v3 contract:
//   - create_v3(seed, config_bytes, data_pack_bytes) with XXH3-64 pinning
//   - exec_state (RUNNING/PAUSED/FINISHED/ERROR) separated from 9 outcome_ids (5 win + 4 loss)
//   - 1,024 entities with 64-bit coordinates > 3 km (±2.14 km exceeded!)
//   - Multi-event per tick (ACCEPTED + REJECTED with reject_code/diag_field/diag_msg + payload_bytes)
//   - Silent truncation hard error (AE_V3_ERR_TRUNCATION)
//   - PAUSED command handling (direct callback OR nullptr when -DTEST_V3_NO_PAUSED_CALLBACK=1)
//   - Unified build_frame (3D camera/instances/lights + 2D rect/image/UTF-8 text + cause_event_id audio)
//   - Versioned save_state / load_state / migrate (v1 -> v2) with checksum verification
//   - Clean non-flat procedural CPU frame + deterministic 48kHz audio + WCAG-compliant HUD

#include "ae/abi_v3.h"
#include "ae/core/det_math.hpp"
#include "ae/core/hash.hpp"

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstring>

namespace {

constexpr uint32_t kSchemaV1           = 1u;
constexpr uint32_t kSchemaV2           = 2u;
constexpr uint32_t kMagicV1            = 0x56335331u; // "V3S1"
constexpr uint32_t kMagicV2            = 0x56335332u; // "V3S2"
constexpr uint32_t kMaxEntities        = 1024u;
constexpr uint32_t kMaxEventsPerTick   = 32u;
constexpr uint64_t kHashSeed           = 0x5245494659563346ULL;

struct alignas(8) LegacyStateV1 {
    uint32_t magic;
    uint32_t schema_version;
    uint64_t seed;
    uint64_t tick;
    int64_t  counter;
    uint64_t checksum;
};

struct alignas(64) FullStateV3 {
    uint32_t magic;
    uint32_t schema_version;
    uint32_t exec_state;
    uint32_t outcome_id;
    uint32_t active_entities;
    uint32_t paused_cmds_applied;
    uint64_t seed;
    uint64_t rng;
    uint64_t config_xxh3_64;
    uint64_t data_pack_xxh3_64;
    uint64_t tick;
    uint64_t l3_mask;
    int64_t  counter;
    uint64_t payload_digest;
    uint64_t accepted_count;
    uint64_t rejected_count;
    uint32_t last_speed_num;
    uint32_t last_speed_den;
    uint32_t finish_after_ticks;
    uint32_t forced_outcome_id;
    AeRationalClock clock;
    char last_err[64];
    uint64_t checksum;
};

static_assert(alignof(FullStateV3) == 64, "FullStateV3 must be 64B aligned");

uint64_t computeStateHash(const FullStateV3* s) {
    const uint64_t words[14] = {
        static_cast<uint64_t>(s->schema_version),
        static_cast<uint64_t>(s->exec_state),
        static_cast<uint64_t>(s->outcome_id),
        static_cast<uint64_t>(s->paused_cmds_applied),
        s->seed,
        s->rng,
        s->config_xxh3_64,
        s->data_pack_xxh3_64,
        s->tick,
        s->l3_mask,
        static_cast<uint64_t>(s->counter),
        s->payload_digest,
        s->accepted_count,
        s->rejected_count
    };
    return ae::core::xxh3_64(words, sizeof(words), kHashSeed);
}

uint64_t computeSaveChecksum(const FullStateV3* s) {
    return ae::core::xxh3_64(s, offsetof(FullStateV3, checksum), kHashSeed ^ 0x13579BDFULL);
}

uint64_t computeV1Checksum(const LegacyStateV1* v1) {
    return ae::core::xxh3_64(v1, offsetof(LegacyStateV1, checksum), kHashSeed ^ 0x2468ACE0ULL);
}

const char* v3_outcome_name(uint32_t outcome_id) {
    switch (outcome_id) {
        case 0u: return "none";
        case 1u: return "win_economic";
        case 2u: return "win_diplomatic";
        case 3u: return "win_science";
        case 4u: return "win_cultural";
        case 5u: return "win_domination";
        case 6u: return "loss_bankrupt";
        case 7u: return "loss_revolt";
        case 8u: return "loss_timeout";
        case 9u: return "loss_collapse";
        default: return "unknown";
    }
}

void v3_get_spec(AeGameSpecV3* out) {
    std::memset(out, 0, sizeof(*out));
    out->abi_version          = AE_ABI_VERSION_3;
    out->struct_size          = sizeof(AeGameSpecV3);
    out->layout_hash          = ae_abi_v3_compute_layout_hash();
    out->default_seed         = 20261227ULL;
    out->state_bytes          = sizeof(FullStateV3);
    out->state_align          = alignof(FullStateV3);
    out->state_schema_version = kSchemaV2;
    out->max_entities         = kMaxEntities;
    out->max_hud_slots        = 2u;
    out->max_events_per_tick  = kMaxEventsPerTick;
    out->render_width         = 320u;
    out->render_height        = 180u;
    out->l3_required_cells    = 2u;
    out->hash_algorithm       = AE_HASH_ALGO_XXH3_64;
    out->endianness           = AE_ENDIAN_LITTLE;
    // Deliberately NOT versus_balance so multi-outcome IDs 1..9 are never misread as P0/P1/DRAW
    out->capability_flags     = AE_CAP_BIT_3D_SCENE | AE_CAP_BIT_TEXT_UI |
                                AE_CAP_BIT_AUDIO | AE_CAP_BIT_CUSTOM_INVARIANTS;
    out->coords               = ae_coord_contract_default();
    out->clock                = ae_clock_init_60hz_48khz(0ULL);
#ifdef TEST_V3_NO_PAUSED_CALLBACK
    std::snprintf(out->game_id, sizeof(out->game_id), "v3_paused_queue");
#else
    std::snprintf(out->game_id, sizeof(out->game_id), "v3_full_contract");
#endif
    std::snprintf(out->version, sizeof(out->version), "3.0.0");
}

int v3_create(uint64_t seed,
              const uint8_t* config_bytes, uint32_t config_len,
              const uint8_t* data_pack_bytes, uint32_t data_pack_len,
              void* out_state) {
    if (!out_state) return AE_V3_ERR_INVALID_ARG;
    if ((reinterpret_cast<uintptr_t>(out_state) % alignof(FullStateV3)) != 0u) {
        return AE_V3_ERR_STATE_ALIGN;
    }
    auto* s = static_cast<FullStateV3*>(out_state);
    std::memset(s, 0, sizeof(*s));
    s->magic              = kMagicV2;
    s->schema_version     = kSchemaV2;
    s->exec_state         = AE_EXEC_RUNNING;
    s->outcome_id         = 0u;
    s->active_entities    = kMaxEntities;
    s->seed               = seed;
    s->rng                = seed ? seed : 1ULL;
    s->config_xxh3_64     = (config_bytes && config_len > 0)
        ? ae::core::xxh3_64(config_bytes, config_len, 0ULL) : 0ULL;
    s->data_pack_xxh3_64  = (data_pack_bytes && data_pack_len > 0)
        ? ae::core::xxh3_64(data_pack_bytes, data_pack_len, 0ULL) : 0ULL;
    s->last_speed_num     = 1u;
    s->last_speed_den     = 1u;
    s->finish_after_ticks = 0u;
    s->forced_outcome_id  = 0u;
    if (config_bytes && config_len >= 2u && config_bytes[0] == 0xAAu) {
        s->finish_after_ticks = static_cast<uint32_t>(config_bytes[1]);
    }
    if (data_pack_bytes && data_pack_len >= 2u && data_pack_bytes[0] == 0xBBu) {
        s->forced_outcome_id = static_cast<uint32_t>(data_pack_bytes[1]);
    }
    s->clock = ae_clock_init_60hz_48khz(0ULL);
    s->checksum = computeSaveChecksum(s);
    return AE_V3_OK;
}

void v3_destroy(void* /*state_buf*/) {}

void applySingleEvent(FullStateV3* s,
                      const AeInputEventV3& ev,
                      const uint8_t* payload_bytes,
                      uint32_t payload_len,
                      bool while_paused,
                      AeCommandResultV3& out_r) {
    std::memset(&out_r, 0, sizeof(out_r));
    out_r.command_id = ev.command_id;

    if (ev.payload_len > 0u) {
        if (!payload_bytes || ev.payload_offset + ev.payload_len > payload_len) {
            out_r.status = AE_CMD_REJECTED;
            out_r.reject_code = 400u;
            std::snprintf(out_r.diag_field, sizeof(out_r.diag_field), "payload");
            std::snprintf(out_r.diag_msg, sizeof(out_r.diag_msg), "payload slice out of range");
            ++s->rejected_count;
            return;
        }
        const uint64_t ph = ae::core::xxh3_64(payload_bytes + ev.payload_offset, ev.payload_len, kHashSeed);
        s->payload_digest ^= ph + 0x9E3779B97F4A7C15ULL + (s->payload_digest << 6) + (s->payload_digest >> 2);
    }

    if (ev.action == 99u) {
        out_r.status = AE_CMD_REJECTED;
        out_r.reject_code = 403u;
        std::snprintf(out_r.diag_field, sizeof(out_r.diag_field), "action");
        std::snprintf(out_r.diag_msg, sizeof(out_r.diag_msg), "forbidden_action_code");
        ++s->rejected_count;
        return;
    }

    out_r.status = AE_CMD_ACCEPTED;
    ++s->accepted_count;
    if (while_paused) ++s->paused_cmds_applied;

    switch (ev.action) {
        case 0u:
            s->l3_mask |= (1ULL << 0);
            break;
        case 1u:
            s->counter += (ev.v[0] != 0) ? ev.v[0] : 1;
            s->l3_mask |= (1ULL << 0);
            break;
        case 2u:
            s->exec_state = AE_EXEC_PAUSED;
            s->l3_mask |= (1ULL << 1);
            break;
        case 3u:
            if (s->exec_state == AE_EXEC_PAUSED) s->exec_state = AE_EXEC_RUNNING;
            s->l3_mask |= (1ULL << 1);
            break;
        case 4u: {
            const uint32_t oid = static_cast<uint32_t>(ev.v[0]);
            if (oid >= 1u && oid <= 9u) {
                s->exec_state = AE_EXEC_FINISHED;
                s->outcome_id = oid;
                s->l3_mask |= (1ULL << 1);
            } else {
                out_r.status = AE_CMD_REJECTED;
                out_r.reject_code = 422u;
                std::snprintf(out_r.diag_field, sizeof(out_r.diag_field), "v[0]");
                std::snprintf(out_r.diag_msg, sizeof(out_r.diag_msg), "outcome_id must be in 1..9");
                --s->accepted_count;
                ++s->rejected_count;
            }
            break;
        }
        case 5u:
            s->counter += ev.v[0] + ev.v[1] * 10;
            s->l3_mask |= (1ULL << 1);
            break;
        case 6u:
            s->exec_state = AE_EXEC_ERROR;
            std::snprintf(s->last_err, sizeof(s->last_err), "explicit_error_state");
            break;
        default:
            s->counter += 1;
            s->l3_mask |= (1ULL << 0);
            break;
    }
}

int v3_step(void* state_buf,
            const AeInputEventV3* events, uint32_t event_count,
            const uint8_t* payload_bytes, uint32_t payload_len,
            const AeHostSpeedV3* host_speed,
            AeStepSummaryV3* out_sum,
            AeCommandResultV3* out_results,
            uint32_t* io_result_count) {
    auto* s = static_cast<FullStateV3*>(state_buf);
    if (!s || !out_sum) return AE_V3_ERR_INVALID_ARG;
    const uint32_t result_cap = io_result_count ? *io_result_count : 0u;
    // Silent truncation MUST be rejected as hard error!
    if (event_count > kMaxEventsPerTick || (event_count > 0 && (!out_results || result_cap < event_count))) {
        return AE_V3_ERR_TRUNCATION;
    }

    uint32_t blocks_due = 0;
    bool sub_sim = false;
    ae_clock_advance_tick(&s->clock, &blocks_due, &sub_sim);

    if (host_speed) {
        s->last_speed_num = host_speed->speed_num;
        s->last_speed_den = (host_speed->speed_den > 0u) ? host_speed->speed_den : 1u;
    }

    for (uint32_t i = 0; i < event_count; ++i) {
        AeCommandResultV3 res{};
        applySingleEvent(s, events[i], payload_bytes, payload_len, false, res);
        out_results[i] = res;
    }
    if (io_result_count) *io_result_count = event_count;

    ++s->tick;
    if (s->exec_state == AE_EXEC_RUNNING && s->finish_after_ticks > 0u && s->tick >= s->finish_after_ticks) {
        s->exec_state = AE_EXEC_FINISHED;
        s->outcome_id = (s->forced_outcome_id >= 1u && s->forced_outcome_id <= 9u)
            ? s->forced_outcome_id
            : static_cast<uint32_t>((s->seed % 9ULL) + 1ULL);
        s->l3_mask |= (1ULL << 1);
    }

    s->checksum = computeSaveChecksum(s);

    std::memset(out_sum, 0, sizeof(*out_sum));
    out_sum->tick                 = s->tick;
    out_sum->state_hash_64        = computeStateHash(s);
    out_sum->audio_sample_cursor  = ae_clock_event_sample(&s->clock, static_cast<uint32_t>(s->tick), 0u);
    out_sum->l3_event_mask        = s->l3_mask;
    out_sum->config_xxh3_64       = s->config_xxh3_64;
    out_sum->data_pack_xxh3_64    = s->data_pack_xxh3_64;
    out_sum->exec_state           = s->exec_state;
    out_sum->outcome_id           = s->outcome_id;
    out_sum->entity_count         = s->active_entities;
    out_sum->audio_blocks_due     = blocks_due;
    out_sum->sub_sim_stepped      = sub_sim ? 1u : 0u;
    out_sum->command_result_count = event_count;
    out_sum->speed_num            = s->last_speed_num;
    out_sum->speed_den            = s->last_speed_den;
    out_sum->elapsed_ms           = static_cast<int32_t>((s->tick * 1000ULL) / 60ULL);
    out_sum->state_schema_version = s->schema_version;
    return AE_V3_OK;
}

#ifndef TEST_V3_NO_PAUSED_CALLBACK
int v3_apply_paused_command(void* state_buf,
                            const AeInputEventV3* ev,
                            const uint8_t* payload,
                            AeCommandResultV3* out_res) {
    auto* s = static_cast<FullStateV3*>(state_buf);
    if (!s || !ev || !out_res) return AE_V3_ERR_INVALID_ARG;
    const uint32_t plen = ev->payload_offset + ev->payload_len;
    applySingleEvent(s, *ev, payload, plen, true, *out_res);
    s->checksum = computeSaveChecksum(s);
    return AE_V3_OK;
}
#endif

int v3_build_frame(const void* state_buf, const void* /*prev_state*/, double alpha,
                   const AeFrameRecorderV3* rec, void* rec_ctx) {
    const auto* s = static_cast<const FullStateV3*>(state_buf);
    if (!s || !rec) return AE_V3_ERR_INVALID_ARG;

    if (rec->set_camera) {
        AeFrameCameraV3 cam{};
        cam.position[0] = 0.0f; cam.position[1] = 4.0f; cam.position[2] = 8.0f;
        cam.fov_y_deg = 45.0f;
        cam.target[0] = 0.0f; cam.target[1] = 0.5f; cam.target[2] = 0.0f;
        cam.z_near = 0.1f; cam.z_far = 1000.0f;
        cam.up[1] = 1.0f;
        cam.width = 320u; cam.height = 180u;
        cam.aspect = 320.0f / 180.0f; cam.exposure = 1.0f;
        rec->set_camera(rec_ctx, &cam);
    }
    if (rec->push_instance_3d) {
        for (uint32_t i = 0; i < 2u; ++i) {
            AeFrameInstance3DV3 inst{};
            inst.instance_id = i + 1u;
            inst.generation = 1u;
            inst.mesh_id = 100u + i;
            inst.material_id = 1u + i;
            inst.transform[0] = 1.0f; inst.transform[5] = 1.0f; inst.transform[10] = 1.0f; inst.transform[15] = 1.0f;
            inst.transform[12] = static_cast<float>(i) * 2.5f + static_cast<float>(alpha) * 0.25f;
            inst.prev_transform[0] = 1.0f; inst.prev_transform[5] = 1.0f; inst.prev_transform[10] = 1.0f; inst.prev_transform[15] = 1.0f;
            inst.prev_transform[12] = static_cast<float>(i) * 2.5f;
            inst.skin_pose_offset = i * 32u;
            rec->push_instance_3d(rec_ctx, &inst);
        }
    }
    if (rec->push_light) {
        AeFrameLightV3 light{};
        light.position[0] = 10.0f; light.position[1] = 20.0f; light.position[2] = 10.0f;
        light.radius = 1.0f;
        light.direction[1] = -1.0f;
        light.range = 100.0f;
        light.color[0] = 1.0f; light.color[1] = 0.98f; light.color[2] = 0.95f;
        light.intensity = 2.5f;
        rec->push_light(rec_ctx, &light);
    }
    if (rec->push_2d_rect) {
        AeFrame2DRectV3 rect{};
        rect.elem_id = 10u; rect.focus_id = 1u; rect.clip_id = 2u;
        rect.x = 16.0f; rect.y = 16.0f; rect.w = 140.0f; rect.h = 24.0f;
        rect.fill_rgba8 = 0x101820FFu; rect.border_rgba8 = 0xFFFFFFFFu;
        rec->push_2d_rect(rec_ctx, &rect);
    }
    if (rec->push_2d_image) {
        AeFrame2DImageV3 img{};
        img.elem_id = 11u; img.focus_id = 1u; img.clip_id = 2u; img.image_id = 77u;
        img.x = 20.0f; img.y = 20.0f; img.w = 16.0f; img.h = 16.0f;
        img.uv_max[0] = 1.0f; img.uv_max[1] = 1.0f;
        img.tint_rgba8 = 0xFFFFFFFFu;
        rec->push_2d_image(rec_ctx, &img);
    }
    if (rec->push_2d_text_utf8) {
        const char* utf8 = "Reify V3 \xE2\x9C\x93"; // "Reify V3 ✓"
        AeFrame2DTextV3 txt{};
        txt.elem_id = 12u; txt.focus_id = 3u; txt.clip_id = 2u; txt.font_id = 1u;
        txt.x = 42.0f; txt.y = 20.0f; txt.max_w = 110.0f; txt.max_h = 18.0f;
        txt.font_px = 14.0f; txt.color_rgba8 = 0xFFFFFFFFu; txt.bg_rgba8 = 0x101820FFu;
        txt.text_byte_len = static_cast<uint32_t>(std::strlen(utf8));
        rec->push_2d_text_utf8(rec_ctx, &txt, utf8);
    }
    if (rec->push_audio_event) {
        AeAudioEventV3 aev{};
        aev.sample_time = s->tick * 800ULL;
        aev.cause_event_id = 0xCAFE0000ULL + s->tick;
        aev.cue_id = 7u;
        aev.bus_id = 1u;
        aev.gain = 0.75f;
        aev.pitch = 1.0f;
        aev.world_pos[0] = 5000.0f;
        rec->push_audio_event(rec_ctx, &aev);
    }
    return AE_V3_OK;
}

int v3_extract_entities(const void* state_buf,
                        AeEntityObsHeader* out_hdr,
                        AeEntityObsRecord* out_recs,
                        uint32_t cap) {
    const auto* s = static_cast<const FullStateV3*>(state_buf);
    if (!s || !out_hdr) return AE_V3_ERR_INVALID_ARG;
    const uint32_t cnt = std::min(s->active_entities, cap);
    std::memset(out_hdr, 0, sizeof(*out_hdr));
    out_hdr->magic            = AE_ENTITY_OBS_MAGIC;
    out_hdr->version          = AE_ENTITY_OBS_VERSION;
    out_hdr->record_stride    = sizeof(AeEntityObsRecord);
    out_hdr->entity_count     = cnt;
    out_hdr->entity_capacity  = cap;
    out_hdr->coord_handedness = AE_HANDEDNESS_RIGHT;
    out_hdr->coord_up_axis    = AE_AXIS_POS_Y;
    out_hdr->coord_cam_fwd    = AE_AXIS_NEG_Z;
    out_hdr->tick             = s->tick;
    out_hdr->total_byte_len   = sizeof(AeEntityObsHeader) + static_cast<uint64_t>(cnt) * sizeof(AeEntityObsRecord);
    out_hdr->state_hash_64    = computeStateHash(s);

    if (out_recs && cnt > 0) {
        for (uint32_t i = 0; i < cnt; ++i) {
            AeEntityObsRecord& r = out_recs[i];
            std::memset(&r, 0, sizeof(r));
            r.entity_id   = i + 1u;
            r.generation  = 1u;
            r.group_id    = i % 8u;
            r.state_code  = s->exec_state;
            // 64-bit world coordinates > 3 km (exceeds 32-bit ±2.147 km limit!)
            r.pos_um[0]   = 5000000000LL + static_cast<int64_t>(i) * 1000000LL + s->counter;
            r.pos_um[1]   = -3500000000LL;
            r.pos_um[2]   = 4200000000LL - static_cast<int64_t>(i) * 500000LL;
            r.rot_xyzw[3] = 1.0f;
            r.health      = 100;
            r.max_health  = 100;
        }
    }
    return AE_V3_OK;
}

int v3_save_state(const void* state_buf, uint8_t* dst, uint32_t cap, uint32_t* out_len) {
    const auto* s = static_cast<const FullStateV3*>(state_buf);
    if (!s || !out_len) return AE_V3_ERR_INVALID_ARG;
    *out_len = sizeof(FullStateV3);
    if (!dst || cap < sizeof(FullStateV3)) return AE_V3_ERR_BUFFER_TOO_SMALL;
    FullStateV3 copy = *s;
    copy.checksum = computeSaveChecksum(&copy);
    std::memcpy(dst, &copy, sizeof(copy));
    return AE_V3_OK;
}

int v3_load_state(void* state_buf, const uint8_t* src, uint32_t len) {
    if (!state_buf || !src || len != sizeof(FullStateV3)) return AE_V3_ERR_CORRUPT_STATE;
    FullStateV3 tmp{};
    std::memcpy(&tmp, src, sizeof(tmp));
    if (tmp.magic != kMagicV2 || tmp.schema_version != kSchemaV2) return AE_V3_ERR_UNSUPPORTED_VER;
    if (tmp.checksum != computeSaveChecksum(&tmp)) return AE_V3_ERR_CORRUPT_STATE;
    std::memcpy(state_buf, &tmp, sizeof(tmp));
    return AE_V3_OK;
}

int v3_migrate(uint32_t from_version, const uint8_t* src, uint32_t src_len, void* dst_state) {
    if (!src || !dst_state) return AE_V3_ERR_INVALID_ARG;
    if (from_version == kSchemaV2) {
        return v3_load_state(dst_state, src, src_len);
    }
    if (from_version == kSchemaV1) {
        if (src_len != sizeof(LegacyStateV1)) return AE_V3_ERR_CORRUPT_STATE;
        LegacyStateV1 v1{};
        std::memcpy(&v1, src, sizeof(v1));
        if (v1.magic != kMagicV1 || v1.schema_version != kSchemaV1) return AE_V3_ERR_CORRUPT_STATE;
        if (v1.checksum != computeV1Checksum(&v1)) return AE_V3_ERR_CORRUPT_STATE;

        FullStateV3 upgraded{};
        std::memset(&upgraded, 0, sizeof(upgraded));
        upgraded.magic           = kMagicV2;
        upgraded.schema_version  = kSchemaV2;
        upgraded.exec_state      = AE_EXEC_RUNNING;
        upgraded.outcome_id      = 0u;
        upgraded.active_entities = kMaxEntities;
        upgraded.seed            = v1.seed;
        upgraded.rng             = v1.seed ? v1.seed : 1ULL;
        upgraded.tick            = v1.tick;
        upgraded.counter         = v1.counter;
        upgraded.last_speed_num  = 1u;
        upgraded.last_speed_den  = 1u;
        upgraded.clock           = ae_clock_init_60hz_48khz(v1.tick);
        upgraded.checksum        = computeSaveChecksum(&upgraded);
        std::memcpy(dst_state, &upgraded, sizeof(upgraded));
        return AE_V3_OK;
    }
    return AE_V3_ERR_UNSUPPORTED_VER;
}

int v3_check_invariants(const void* state_buf, const AeStepSummaryV3* prev,
                        const AeStepSummaryV3* curr, char* out_viol, uint32_t cap) {
    const auto* s = static_cast<const FullStateV3*>(state_buf);
    if (!s || !curr) return AE_V3_ERR_INVALID_ARG;
    if (prev && curr->tick != prev->tick + 1ULL) {
        if (out_viol && cap > 0) std::snprintf(out_viol, cap, "tick_non_monotonic");
        return 1;
    }
    return 0;
}

const char* v3_l3_name(uint32_t idx) {
    static const char* kNames[2] = {"step_tick", "state_transition"};
    return (idx < 2u) ? kNames[idx] : "";
}

uint64_t v3_l3_mask(void) { return 0x03ULL; }

void v3_bot_policy(const void* state_buf, uint32_t /*side*/, AeInputEventV3* out_ev) {
    const auto* s = static_cast<const FullStateV3*>(state_buf);
    if (!out_ev) return;
    std::memset(out_ev, 0, sizeof(*out_ev));
    if (!s) return;
    out_ev->tick = s->tick;
    out_ev->source = 0u;
    out_ev->command_id = static_cast<uint32_t>(s->tick + 1ULL);
    // Finish deterministically on tick 10 + (seed % 9) with outcome 1..9 (5 win + 4 loss types)
    const uint64_t target_tick = 10ULL + (s->seed % 9ULL);
    if (s->tick == target_tick) {
        out_ev->action = 4u;
        out_ev->v[0] = static_cast<int64_t>((s->seed % 9ULL) + 1ULL);
    } else if (s->tick == 3ULL) {
        out_ev->action = 5u;
        out_ev->v[0] = 7;
    } else {
        out_ev->action = 1u;
        out_ev->v[0] = 1;
    }
}

void v3_fuzz_event(const void* state_buf, uint64_t rng_val, uint32_t /*style*/, AeInputEventV3* out_ev) {
    const auto* s = static_cast<const FullStateV3*>(state_buf);
    std::memset(out_ev, 0, sizeof(*out_ev));
    out_ev->tick = s ? s->tick : 0ULL;
    out_ev->source = 3u;
    out_ev->command_id = static_cast<uint32_t>((rng_val & 0xFFFFu) + 1u);
    const uint32_t pick = static_cast<uint32_t>(rng_val % 5ULL);
    if (pick == 0u) { out_ev->action = 1u; out_ev->v[0] = 1; }
    else if (pick == 1u) { out_ev->action = 5u; out_ev->v[0] = 3; }
    else if (pick == 2u) { out_ev->action = 99u; }
    else if (pick == 3u) { out_ev->action = 3u; }
    else { out_ev->action = 0u; }
}

int v3_step_events(const void* /*state_buf*/,
                   AeHudSlotV2* out_hud, uint32_t* io_hud_count,
                   AeContactEventV2* /*out_contacts*/, uint32_t* io_contact_count,
                   AeAudioEventV3* /*out_audio*/, uint32_t* io_audio_count) {
    if (out_hud && io_hud_count && *io_hud_count >= 2u) {
        std::memset(out_hud, 0, 2u * sizeof(AeHudSlotV2));
        out_hud[0] = {0u, 1u, 16, 16, 120, 18, 0xFFFFFFFFu, 0x101820FFu, 100u, 100u, 100u, 100u, 0, 0, 0, 0};
        out_hud[1] = {1u, 1u, 180, 16, 120, 18, 0xFFFFFFFFu, 0x101820FFu, 100u, 100u, 100u, 100u, 0, 0, 0, 0};
        *io_hud_count = 2u;
    } else if (io_hud_count) {
        *io_hud_count = 0u;
    }
    if (io_contact_count) *io_contact_count = 0u;
    if (io_audio_count) *io_audio_count = 0u;
    return AE_V3_OK;
}

int v3_synth_audio(const void* state_buf, uint64_t start_sample,
                   uint32_t frames, uint32_t sample_hz, float* stereo_f32) {
    const auto* s = static_cast<const FullStateV3*>(state_buf);
    if (!s || !stereo_f32 || sample_hz == 0) return AE_V3_ERR_INVALID_ARG;
    const float inv_sr = 1.0f / static_cast<float>(sample_hz);
    for (uint32_t i = 0; i < frames; ++i) {
        const float t = static_cast<float>(start_sample + i) * inv_sr;
        const float ph_l = ae::core::kTwoPi * 240.0f * t;
        const float ph_r = ae::core::kTwoPi * 241.5f * t + 0.2f;
        stereo_f32[i * 2 + 0] = 0.20f * ae::core::det_sin(ph_l);
        stereo_f32[i * 2 + 1] = 0.20f * ae::core::det_sin(ph_r);
    }
    return AE_V3_OK;
}

#ifndef TEST_V3_NO_PAUSED_CALLBACK
// Non-flat rich procedural checkerboard + geometric blocks (plane_residual_rms >> 1.5)
int v3_render_cpu(const void* state_buf, uint32_t w, uint32_t h, uint8_t* rgba8) {
    const auto* s = static_cast<const FullStateV3*>(state_buf);
    if (!s || !rgba8) return AE_V3_ERR_INVALID_ARG;
    for (uint32_t y = 0; y < h; ++y) {
        for (uint32_t x = 0; x < w; ++x) {
            const uint32_t cx = x / 16u;
            const uint32_t cy = y / 16u;
            const bool chk = ((cx + cy) & 1u) != 0u;
            uint8_t r = chk ? 38u : 112u;
            uint8_t g = chk ? 54u : 138u;
            uint8_t b = chk ? 78u : 172u;
            if (x > 90u && x < 230u && y > 40u && y < 140u) {
                r = static_cast<uint8_t>(180u - ((x - 90u) % 60u));
                g = static_cast<uint8_t>(92u + ((y - 40u) % 50u));
                b = 64u;
            }
            const size_t o = (static_cast<size_t>(y) * w + x) * 4u;
            rgba8[o + 0] = r;
            rgba8[o + 1] = g;
            rgba8[o + 2] = b;
            rgba8[o + 3] = 255u;
        }
    }
    return AE_V3_OK;
}
#endif

int v3_probe_geo(const void* state_buf, double* min_clear_m, uint32_t* interpen) {
    const auto* s = static_cast<const FullStateV3*>(state_buf);
    if (!s) return AE_V3_ERR_INVALID_ARG;
    if (min_clear_m) *min_clear_m = 0.05;
    if (interpen) *interpen = 0u;
    return AE_V3_OK;
}

const char* v3_last_err(const void* state_buf) {
    const auto* s = static_cast<const FullStateV3*>(state_buf);
    return s ? s->last_err : "";
}

AeGameV3 g_v3{};
bool     g_init = false;

} // namespace

extern "C" const AeGameV3* ae_game_v3_entry(void) {
    if (!g_init) {
        g_v3.abi_version          = AE_ABI_VERSION_3;
        g_v3.struct_size          = sizeof(AeGameV3);
        g_v3.layout_hash          = ae_abi_v3_compute_layout_hash();
        g_v3.state_bytes          = sizeof(FullStateV3);
        g_v3.state_align          = alignof(FullStateV3);
        g_v3.state_schema_version = kSchemaV2;
        g_v3.max_entities         = kMaxEntities;
        g_v3.max_events_per_tick  = kMaxEventsPerTick;
        g_v3.l3_cell_count        = 2u;
        g_v3.get_spec             = v3_get_spec;
        g_v3.create_v3            = v3_create;
        g_v3.destroy              = v3_destroy;
        g_v3.step_v3              = v3_step;
#ifdef TEST_V3_NO_PAUSED_CALLBACK
        g_v3.apply_paused_command = nullptr;
        g_v3.render_cpu_frame     = nullptr; // Also exercises UNOBSERVED render path!
#else
        g_v3.apply_paused_command = v3_apply_paused_command;
        g_v3.render_cpu_frame     = v3_render_cpu;
#endif
        g_v3.build_frame          = v3_build_frame;
        g_v3.extract_entities     = v3_extract_entities;
        g_v3.save_state           = v3_save_state;
        g_v3.load_state           = v3_load_state;
        g_v3.migrate              = v3_migrate;
        g_v3.check_invariants     = v3_check_invariants;
        g_v3.get_outcome_name     = v3_outcome_name;
        g_v3.get_l3_cell_name     = v3_l3_name;
        g_v3.get_l3_required_mask = v3_l3_mask;
        g_v3.bot_policy           = v3_bot_policy;
        g_v3.generate_fuzz_event  = v3_fuzz_event;
        g_v3.extract_step_events  = v3_step_events;
        g_v3.synth_audio_block    = v3_synth_audio;
        g_v3.probe_geometry       = v3_probe_geo;
        g_v3.get_last_error       = v3_last_err;
        g_init = true;
    }
    return &g_v3;
}
