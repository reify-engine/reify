// tests/verify/plugins/r5_hardening_plugin.cpp — Multi-variant ABI v3 test plugin for Wave R5 hardening suite.
// Compile variants:
//   - default               : Honest 2D+text+audio+save_migrate ABI v3 plugin (schema v2, migrates v1->v2 cleanly)
//   - R5_MUTANT_TICK_LOSS=1 : Mutant whose migrate() silently loses 7 ticks (tests G_SAVE_MIGRATE anti-forgery)
//   - R5_STRICT_DATAPACK=1  : Requires data_pack starting with "R5DP"; populates get_last_error() on failure
//   - R5_BUG_INVARIANT=1    : Triggers deterministic invariant violation when action==1 occurs >= 3 times (tests ddmin)

#include "ae/abi_v3.h"
#include "ae/core/det_math.hpp"
#include "ae/core/hash.hpp"

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstring>

namespace {

constexpr uint32_t kMagicV1   = 0x52355631u; // "R5V1"
constexpr uint32_t kMagicV2   = 0x52355632u; // "R5V2"
constexpr uint32_t kSchemaV1  = 1u;
constexpr uint32_t kSchemaV2  = 2u;
constexpr uint64_t kHashSeed  = 0x523548415244454EULL;
constexpr uint32_t kMaxEvents = 16u;

struct alignas(8) R5SaveV1 {
    uint32_t magic;
    uint32_t schema_version;
    uint64_t seed;
    uint64_t tick;
    int64_t  score;
    int64_t  pos_x_um;
    uint64_t checksum;
};

struct alignas(64) R5StateV2 {
    uint32_t magic;
    uint32_t schema_version;
    uint32_t exec_state;
    uint32_t outcome_id;
    uint64_t seed;
    uint64_t config_xxh3_64;
    uint64_t data_pack_xxh3_64;
    uint64_t tick;
    int64_t  score;
    int64_t  pos_x_um;
    int64_t  vel_x_um;
    uint32_t action1_hits;
    uint32_t contact_this_tick;
    uint64_t last_cause_event_id;
    uint64_t l3_mask;
    AeRationalClock clock;
    char     last_error[128];
    uint64_t checksum;
};

static_assert(alignof(R5StateV2) >= 64);

uint64_t computeV1Checksum(const R5SaveV1* s) {
    return ae::core::xxh3_64(s, offsetof(R5SaveV1, checksum), kHashSeed ^ 0x1111ULL);
}

uint64_t computeV2Checksum(const R5StateV2* s) {
    return ae::core::xxh3_64(s, offsetof(R5StateV2, last_error), kHashSeed ^ 0x2222ULL);
}

uint64_t computeStateHash(const R5StateV2* s) {
    struct HashTuple {
        uint64_t seed;
        uint64_t cfg;
        uint64_t dp;
        uint64_t tick;
        int64_t  score;
        int64_t  pos_x;
        int64_t  vel_x;
        uint64_t l3;
    } t{s->seed, s->config_xxh3_64, s->data_pack_xxh3_64,
        s->tick, s->score, s->pos_x_um, s->vel_x_um, s->l3_mask};
    return ae::core::xxh3_64(&t, sizeof(t), kHashSeed ^ 0x3333ULL);
}

const char* r5_l3_name(uint32_t idx) {
    switch (idx) {
        case 0u: return "move_step";
        case 1u: return "action_pulse";
        default: return "";
    }
}

uint64_t r5_l3_required_mask(void) {
    return 0x3ULL;
}

const char* r5_outcome_name(uint32_t oid) {
    switch (oid) {
        case 0u: return "none";
        case 1u: return "completed";
        default: return "unknown";
    }
}

void r5_get_spec(AeGameSpecV3* out) {
    std::memset(out, 0, sizeof(*out));
    out->abi_version          = AE_ABI_VERSION_3;
    out->struct_size          = sizeof(AeGameSpecV3);
    out->layout_hash          = ae_abi_v3_compute_layout_hash();
    out->default_seed         = 20261227ULL;
    out->state_bytes          = sizeof(R5StateV2);
    out->state_align          = alignof(R5StateV2);
    out->state_schema_version = kSchemaV2;
    out->max_entities         = 4u;
    out->max_hud_slots        = 2u;
    out->max_events_per_tick  = kMaxEvents;
    out->render_width         = 320u;
    out->render_height        = 180u;
    out->l3_required_cells    = 2u;
    out->hash_algorithm       = AE_HASH_ALGO_XXH3_64;
    out->endianness           = AE_ENDIAN_LITTLE;
    out->capability_flags     = AE_CAP_BIT_CUSTOM_INVARIANTS | AE_CAP_BIT_TEXT_UI | AE_CAP_BIT_AUDIO;
    out->coords               = ae_coord_contract_default();
    out->clock                = ae_clock_init_60hz_48khz(0ULL);
    std::snprintf(out->game_id, sizeof(out->game_id), "r5_hardening_game");
    std::snprintf(out->version, sizeof(out->version), "0.1.0");
}

int r5_create(uint64_t seed,
              const uint8_t* cfg, uint32_t cfg_len,
              const uint8_t* dp, uint32_t dp_len,
              void* out_state) {
    if (!out_state) return AE_V3_ERR_INVALID_ARG;
    if ((reinterpret_cast<uintptr_t>(out_state) % alignof(R5StateV2)) != 0u) {
        return AE_V3_ERR_STATE_ALIGN;
    }
    auto* s = static_cast<R5StateV2*>(out_state);
    std::memset(s, 0, sizeof(*s));
#if defined(R5_STRICT_DATAPACK)
    if (!dp || dp_len < 4u || std::memcmp(dp, "R5DP", 4) != 0) {
        std::snprintf(s->last_error, sizeof(s->last_error),
                      "missing_required_R5DP_data_pack (got %u bytes)", dp_len);
        return AE_V3_ERR_INVALID_ARG;
    }
#endif
    s->magic             = kMagicV2;
    s->schema_version    = kSchemaV2;
    s->exec_state        = AE_EXEC_RUNNING;
    s->outcome_id        = 0u;
    s->seed              = seed;
    s->config_xxh3_64    = (cfg && cfg_len > 0u) ? ae::core::xxh3_64(cfg, cfg_len, 0ULL) : 0ULL;
    s->data_pack_xxh3_64 = (dp && dp_len > 0u) ? ae::core::xxh3_64(dp, dp_len, 0ULL) : 0ULL;
    s->tick              = 0ULL;
    s->score             = 0;
    s->pos_x_um          = 0;
    s->vel_x_um          = 1000;
    s->action1_hits      = 0u;
    s->contact_this_tick = 0u;
    s->last_cause_event_id = 0ULL;
    s->l3_mask           = 0ULL;
    s->clock             = ae_clock_init_60hz_48khz(0ULL);
    s->checksum          = computeV2Checksum(s);
    return AE_V3_OK;
}

void r5_destroy(void*) {}

int r5_step(void* state_buf,
            const AeInputEventV3* events, uint32_t event_count,
            const uint8_t* /*payload*/, uint32_t /*payload_len*/,
            const AeHostSpeedV3* host_speed,
            AeStepSummaryV3* out_sum,
            AeCommandResultV3* out_res,
            uint32_t* io_res_count) {
    auto* s = static_cast<R5StateV2*>(state_buf);
    if (!s || !out_sum) return AE_V3_ERR_INVALID_ARG;
    const uint32_t cap = io_res_count ? *io_res_count : 0u;
    if (event_count > kMaxEvents || (event_count > 0u && (!out_res || cap < event_count))) {
        return AE_V3_ERR_TRUNCATION;
    }

    s->contact_this_tick = 0u;
    uint32_t blocks_due = 0u;
    bool sub_sim = false;
    ae_clock_advance_tick(&s->clock, &blocks_due, &sub_sim);

    for (uint32_t i = 0; i < event_count; ++i) {
        AeCommandResultV3 cr{};
        cr.command_id = events[i].command_id;
        cr.status     = AE_CMD_ACCEPTED;
        s->last_cause_event_id = ((s->tick + 1ULL) << 32u) | static_cast<uint64_t>(events[i].command_id);
        if (events[i].action == 1u) {
            const int64_t delta = (events[i].v[0] != 0) ? events[i].v[0] : 1;
            s->score    += delta;
            s->pos_x_um += s->vel_x_um + delta * 250;
            s->l3_mask  |= (1ULL << 0);
            ++s->action1_hits;
        } else if (events[i].action == 2u) {
            const int64_t boost = (events[i].v[0] != 0) ? events[i].v[0] : 2;
            s->score    += boost * 3;
            s->vel_x_um += boost * 100;
            s->pos_x_um += s->vel_x_um;
            s->l3_mask  |= (1ULL << 1);
            s->contact_this_tick = 1u;
        } else {
            s->pos_x_um += s->vel_x_um;
            s->l3_mask  |= (1ULL << 0);
        }
        out_res[i] = cr;
    }
    if (event_count == 0u) {
        s->pos_x_um += s->vel_x_um;
        s->l3_mask  |= (1ULL << 0);
    }
    if (io_res_count) *io_res_count = event_count;

    ++s->tick;
    if (s->tick >= 3u) s->l3_mask |= (1ULL << 1);
    s->checksum = computeV2Checksum(s);

    std::memset(out_sum, 0, sizeof(*out_sum));
    out_sum->tick                 = s->tick;
    out_sum->state_hash_64        = computeStateHash(s);
    out_sum->audio_sample_cursor  = ae_clock_event_sample(&s->clock, static_cast<uint32_t>(s->tick), 0u);
    out_sum->l3_event_mask        = s->l3_mask;
    out_sum->config_xxh3_64       = s->config_xxh3_64;
    out_sum->data_pack_xxh3_64    = s->data_pack_xxh3_64;
    out_sum->exec_state           = s->exec_state;
    out_sum->outcome_id           = s->outcome_id;
    out_sum->entity_count         = 1u;
    out_sum->audio_blocks_due     = blocks_due;
    out_sum->sub_sim_stepped      = sub_sim ? 1u : 0u;
    out_sum->command_result_count = event_count;
    out_sum->speed_num            = host_speed ? host_speed->speed_num : 1u;
    out_sum->speed_den            = (host_speed && host_speed->speed_den > 0u) ? host_speed->speed_den : 1u;
    out_sum->elapsed_ms           = static_cast<int32_t>((s->tick * 1000ULL) / 60ULL);
    out_sum->state_schema_version = s->schema_version;
    return AE_V3_OK;
}

int r5_build_frame(const void* state_buf,
                   const void* /*prev_state*/,
                   double /*alpha*/,
                   const AeFrameRecorderV3* rec,
                   void* rec_ctx) {
    const auto* s = static_cast<const R5StateV2*>(state_buf);
    if (!s || !rec) return AE_V3_ERR_INVALID_ARG;

    if (rec->set_camera) {
        AeFrameCameraV3 cam{};
        cam.position[0] = 0.0f; cam.position[1] = 2.0f; cam.position[2] = 6.0f;
        cam.target[0] = 0.0f; cam.target[1] = 0.5f; cam.target[2] = 0.0f;
        cam.up[1] = 1.0f;
        cam.fov_y_deg = 50.0f;
        cam.z_near = 0.1f;
        cam.z_far = 100.0f;
        rec->set_camera(rec_ctx, &cam);
    }

    // Instance 1: explicitly attributed cause_event_id; Instance 2: unattributed (cause = 0)
    if (rec->push_instance_3d) {
        AeFrameInstance3DV3 i1{};
        i1.instance_id = 1u;
        i1.mesh_id = 0u;
        i1.material_id = 0u;
        i1.transform[0] = 1.0f; i1.transform[5] = 1.0f; i1.transform[10] = 1.0f; i1.transform[15] = 1.0f;
        i1.transform[12] = -1.2f + static_cast<float>(s->pos_x_um) * 1e-7f;
        ae_frame_instance_3d_set_cause(&i1, 0xCAFE0001ULL);
        rec->push_instance_3d(rec_ctx, &i1);

        AeFrameInstance3DV3 i2{};
        i2.instance_id = 2u;
        i2.mesh_id = 0u;
        i2.material_id = 0u;
        i2.transform[0] = 1.0f; i2.transform[5] = 1.0f; i2.transform[10] = 1.0f; i2.transform[15] = 1.0f;
        i2.transform[12] = 1.2f;
        // Intentionally leave cause = 0 (unattributed!)
        rec->push_instance_3d(rec_ctx, &i2);
    }

    // Dynamic UI rect/text count: 1 rect & 1 text at tick 0; 3 rects & 2 texts at tick >= 1
    // (exposes any mismatch if replay/record builds frame at tick 0 instead of final committed tick!)
    const uint32_t rect_count = (s->tick == 0u) ? 1u : 3u;
    if (rec->push_2d_rect) {
        for (uint32_t i = 0; i < rect_count; ++i) {
            AeFrame2DRectV3 r{};
            r.elem_id = 100u + i;
            r.x = 16.0f + static_cast<float>(i) * 48.0f;
            r.y = 16.0f;
            r.w = 36.0f;
            r.h = 20.0f;
            r.fill_rgba8 = 0xFF304050u;
            rec->push_2d_rect(rec_ctx, &r);
        }
    }
    if (rec->push_2d_text_utf8) {
        char buf[64]{};
        const int n = std::snprintf(buf, sizeof(buf), "TICK:%llu SCORE:%lld",
                                    static_cast<unsigned long long>(s->tick),
                                    static_cast<long long>(s->score));
        AeFrame2DTextV3 t1{};
        t1.elem_id = 200u;
        t1.x = 16.0f; t1.y = 48.0f; t1.max_w = 240.0f; t1.max_h = 24.0f;
        t1.font_px = 16.0f;
        t1.color_rgba8 = 0xFFFFFFFFu;
        t1.text_byte_len = static_cast<uint32_t>(std::max(0, n));
        ae_frame_2d_text_set_cause(&t1, 0xBEEF0002ULL);
        rec->push_2d_text_utf8(rec_ctx, &t1, buf);

        if (s->tick > 0u) {
            const char* sub = "ACTIVE";
            AeFrame2DTextV3 t2{};
            t2.elem_id = 201u;
            t2.x = 16.0f; t2.y = 76.0f; t2.max_w = 120.0f; t2.max_h = 24.0f;
            t2.font_px = 14.0f;
            t2.color_rgba8 = 0xFF90EE90u;
            t2.text_byte_len = 6u;
            rec->push_2d_text_utf8(rec_ctx, &t2, sub);
        }
    }
    return AE_V3_OK;
}

int r5_extract_entities(const void* state_buf,
                        AeEntityObsHeader* out_hdr,
                        AeEntityObsRecord* out_recs,
                        uint32_t cap) {
    const auto* s = static_cast<const R5StateV2*>(state_buf);
    if (!s || !out_hdr) return AE_V3_ERR_INVALID_ARG;
    std::memset(out_hdr, 0, sizeof(*out_hdr));
    out_hdr->magic            = AE_ENTITY_OBS_MAGIC;
    out_hdr->version          = AE_ENTITY_OBS_VERSION;
    out_hdr->record_stride    = sizeof(AeEntityObsRecord);
    out_hdr->entity_count     = (cap >= 1u) ? 1u : 0u;
    out_hdr->entity_capacity  = cap;
    out_hdr->coord_handedness = AE_HANDEDNESS_RIGHT;
    out_hdr->coord_up_axis    = AE_AXIS_POS_Y;
    out_hdr->coord_cam_fwd    = AE_AXIS_NEG_Z;
    out_hdr->tick             = s->tick;
    out_hdr->total_byte_len   = sizeof(AeEntityObsHeader) + static_cast<uint64_t>(out_hdr->entity_count) * sizeof(AeEntityObsRecord);
    out_hdr->state_hash_64    = computeStateHash(s);

    if (out_recs && cap >= 1u) {
        std::memset(&out_recs[0], 0, sizeof(AeEntityObsRecord));
        out_recs[0].entity_id   = 1u;
        out_recs[0].generation  = 1u;
        out_recs[0].pos_um[0]   = s->pos_x_um;
        out_recs[0].rot_xyzw[3] = 1.0f;
        out_recs[0].vel_mm_s[0] = static_cast<int32_t>(s->vel_x_um / 1000);
        out_recs[0].health      = static_cast<int32_t>(100 + s->score);
        out_recs[0].max_health  = 1000;
    }
    return AE_V3_OK;
}

int r5_save_state(const void* state_buf, uint8_t* dst, uint32_t cap, uint32_t* out_len) {
    const auto* s = static_cast<const R5StateV2*>(state_buf);
    if (!s || !out_len) return AE_V3_ERR_INVALID_ARG;
    *out_len = sizeof(R5StateV2);
    if (!dst || cap < sizeof(R5StateV2)) return AE_V3_ERR_BUFFER_TOO_SMALL;
    std::memcpy(dst, s, sizeof(R5StateV2));
    return AE_V3_OK;
}

int r5_load_state(void* state_buf, const uint8_t* src, uint32_t len) {
    if (!state_buf || !src || len != sizeof(R5StateV2)) return AE_V3_ERR_INVALID_ARG;
    R5StateV2 tmp{};
    std::memcpy(&tmp, src, sizeof(R5StateV2));
    if (tmp.magic != kMagicV2 || tmp.schema_version != kSchemaV2) return AE_V3_ERR_UNSUPPORTED_VER;
    if (tmp.checksum != computeV2Checksum(&tmp)) return AE_V3_ERR_INVALID_ARG;
    std::memcpy(state_buf, &tmp, sizeof(R5StateV2));
    return AE_V3_OK;
}

int r5_migrate(uint32_t from_version,
               const uint8_t* src, uint32_t src_len,
               void* dst_state) {
    if (!src || !dst_state) return AE_V3_ERR_INVALID_ARG;
    if (from_version != kSchemaV1 || src_len != sizeof(R5SaveV1)) return AE_V3_ERR_UNSUPPORTED_VER;

    R5SaveV1 v1{};
    std::memcpy(&v1, src, sizeof(R5SaveV1));
    if (v1.magic != kMagicV1 || v1.schema_version != kSchemaV1) return AE_V3_ERR_INVALID_ARG;
    if (v1.checksum != computeV1Checksum(&v1)) return AE_V3_ERR_INVALID_ARG;

    auto* dst = static_cast<R5StateV2*>(dst_state);
    const uint64_t keep_cfg = dst->config_xxh3_64;
    const uint64_t keep_dp  = dst->data_pack_xxh3_64;

    std::memset(dst, 0, sizeof(*dst));
    dst->magic             = kMagicV2;
    dst->schema_version    = kSchemaV2;
    dst->exec_state        = AE_EXEC_RUNNING;
    dst->outcome_id        = 0u;
    dst->seed              = v1.seed;
    dst->config_xxh3_64    = keep_cfg;
    dst->data_pack_xxh3_64 = keep_dp;
#if defined(R5_MUTANT_TICK_LOSS)
    // Deliberate defect: silently drops 7 ticks during migration!
    dst->tick              = (v1.tick >= 7ULL) ? (v1.tick - 7ULL) : 0ULL;
#else
    dst->tick              = v1.tick;
#endif
    dst->score             = v1.score;
    dst->pos_x_um          = v1.pos_x_um;
    dst->vel_x_um          = 1000;
    dst->l3_mask           = (dst->tick >= 3u) ? 0x3ULL : 0x1ULL;
    dst->clock             = ae_clock_init_60hz_48khz(0ULL);
    for (uint64_t ct = 0; ct < dst->tick; ++ct) {
        uint32_t dummy_blocks = 0u;
        bool dummy_sub = false;
        ae_clock_advance_tick(&dst->clock, &dummy_blocks, &dummy_sub);
    }
    dst->checksum          = computeV2Checksum(dst);
    return AE_V3_OK;
}

int r5_check_invariants(const void* state_buf,
                        const AeStepSummaryV3* /*prev*/,
                        const AeStepSummaryV3* /*curr*/,
                        char* out_viol, uint32_t cap) {
    const auto* s = static_cast<const R5StateV2*>(state_buf);
    if (!s || s->magic != kMagicV2 || s->checksum != computeV2Checksum(s)) {
        if (out_viol && cap > 0u) std::snprintf(out_viol, cap, "CORRUPT_R5_STATE");
        return 1;
    }
#if defined(R5_BUG_INVARIANT)
    if (s->action1_hits >= 3u) {
        if (out_viol && cap > 0u) std::snprintf(out_viol, cap, "R5_SYNTHETIC_INVARIANT_BUG");
        return 1;
    }
#endif
    return 0;
}

void r5_bot_policy(const void* state_buf, uint32_t /*side*/, AeInputEventV3* out_ev) {
    if (!out_ev) return;
    std::memset(out_ev, 0, sizeof(*out_ev));
    const auto* s = static_cast<const R5StateV2*>(state_buf);
    const uint64_t t = s ? s->tick : 0u;
    out_ev->action = (t % 4u == 2u) ? 2u : 1u;
    out_ev->v[0]   = 2;
}

void r5_fuzz_event(const void* /*state_buf*/, uint64_t rng_val, uint32_t /*style*/, AeInputEventV3* out_ev) {
    if (!out_ev) return;
    std::memset(out_ev, 0, sizeof(*out_ev));
    out_ev->action = static_cast<uint32_t>((rng_val % 3ULL) + 1ULL);
    out_ev->v[0]   = static_cast<int64_t>((rng_val >> 4) % 5ULL) + 1;
}

int r5_extract_step_events(const void* state_buf,
                           AeHudSlotV2* out_hud, uint32_t* io_hud_count,
                           AeContactEventV2* out_contacts, uint32_t* io_contact_count,
                           AeAudioEventV3* out_audio, uint32_t* io_audio_count) {
    const auto* s = static_cast<const R5StateV2*>(state_buf);
    if (!s) return AE_V3_ERR_INVALID_ARG;
    if (out_hud && io_hud_count && *io_hud_count >= 1u) {
        std::memset(&out_hud[0], 0, sizeof(AeHudSlotV2));
        out_hud[0].slot_id = 0u;
        out_hud[0].flags   = 1u; // active
        out_hud[0].x_px    = 32;
        out_hud[0].y_px    = 20;
        out_hud[0].w_px    = 120;
        out_hud[0].h_px    = 24;
        // High-contrast white on dark navy (AeHudSlotV2 format 0xRRGGBBAA)
        out_hud[0].fg_rgba8 = ae_hud_rgba8_pack(255, 255, 255, 255);
        out_hud[0].bg_rgba8 = ae_hud_rgba8_pack(16, 24, 48, 255);
        out_hud[0].hp       = 100;
        out_hud[0].max_hp   = 100;
        *io_hud_count = 1u;
    } else if (io_hud_count) {
        *io_hud_count = 0u;
    }

    if (s->contact_this_tick && out_contacts && io_contact_count && *io_contact_count >= 1u) {
        std::memset(&out_contacts[0], 0, sizeof(AeContactEventV2));
        out_contacts[0].tick        = (s->tick > 0u) ? (s->tick - 1u) : 0u;
        out_contacts[0].attacker_id = 1u;
        out_contacts[0].defender_id = 2u;
        out_contacts[0].damage      = 10;
        *io_contact_count = 1u;
    } else if (io_contact_count) {
        *io_contact_count = 0u;
    }

    if (s->contact_this_tick && out_audio && io_audio_count && *io_audio_count >= 1u) {
        const uint64_t t0 = (s->tick > 0u) ? (s->tick - 1u) : 0u;
        std::memset(&out_audio[0], 0, sizeof(AeAudioEventV3));
        out_audio[0].sample_time    = t0 * 800ULL;
        out_audio[0].cause_event_id = s->last_cause_event_id;
        out_audio[0].cue_id         = 0u; /* AE_CUE_CONTACT */
        out_audio[0].bus_id         = 0u;
        out_audio[0].gain           = 0.5f;
        out_audio[0].pitch          = 1.0f;
        *io_audio_count = 1u;
    } else if (io_audio_count) {
        *io_audio_count = 0u;
    }
    return AE_V3_OK;
}

int r5_synth_audio(const void* state_buf, uint64_t start_sample,
                   uint32_t frames, uint32_t sample_hz, float* stereo_f32_out) {
    const auto* s = static_cast<const R5StateV2*>(state_buf);
    if (!s || !stereo_f32_out || sample_hz == 0u) return AE_V3_ERR_INVALID_ARG;
    // Pure deterministic bounded tone (~ -18 LUFS, < -6 dBTP, 0 clips) using ae::core::det_sin
    const double base_freq = s->contact_this_tick ? 440.0 : 220.0;
    const float  amp       = s->contact_this_tick ? 0.16f : 0.08f;
    const double two_pi    = 6.28318530717958647692;
    const double inv_hz    = 1.0 / static_cast<double>(sample_hz);
    for (uint32_t i = 0; i < frames; ++i) {
        const double cycles = base_freq * static_cast<double>(start_sample + i) * inv_hz;
        const double frac   = cycles - static_cast<double>(static_cast<uint64_t>(cycles));
        const float  phase  = static_cast<float>(two_pi * frac);
        const float  val    = amp * ae::core::det_sin(phase);
        stereo_f32_out[i * 2u + 0u] = val;
        stereo_f32_out[i * 2u + 1u] = val;
    }
    return AE_V3_OK;
}

const char* r5_last_error(const void* state_buf) {
    const auto* s = static_cast<const R5StateV2*>(state_buf);
    return s ? s->last_error : "";
}

const AeGameV3 kTable = {
    AE_ABI_VERSION_3,
    static_cast<uint32_t>(sizeof(AeGameV3)),
    ae_abi_v3_compute_layout_hash(),
    static_cast<uint32_t>(sizeof(R5StateV2)),
    static_cast<uint32_t>(alignof(R5StateV2)),
    kSchemaV2,
    4u,
    kMaxEvents,
    2u,
    &r5_get_spec,
    &r5_create,
    &r5_destroy,
    &r5_step,
    nullptr,
    &r5_build_frame,
    &r5_extract_entities,
    &r5_save_state,
    &r5_load_state,
    &r5_migrate,
    &r5_check_invariants,
    &r5_outcome_name,
    &r5_l3_name,
    &r5_l3_required_mask,
    &r5_bot_policy,
    &r5_fuzz_event,
    &r5_extract_step_events,
    &r5_synth_audio,
    nullptr,
    nullptr,
    &r5_last_error,
};

} // namespace

extern "C" const AeGameV3* ae_game_v3_entry(void) {
    return &kTable;
}
