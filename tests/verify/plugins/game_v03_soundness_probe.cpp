// tests/verify/plugins/game_v03_soundness_probe.cpp
// Configurable ABI v3 probe plugin for v0.3.0 soundness root-cause remediation CTest:
//   config bytes:
//     "" / "normal"   : clean deterministic baseline
//     "trunc"         : extract_step_events returns AE_V3_ERR_TRUNCATION (#23)
//     "badframe"      : build_frame returns AE_V3_ERR_INVALID_ARG when tick >= 1 (#27)
//     "ui_occluded"   : build_frame draws two identical opaque 10x10 rects at (0,0,10,10) (#36)
//     "backface_3d"   : build_frame draws mesh 0 (single-sided backface culled) at center + mesh 1 cube offset 3px right (#37)
//     "hangul_two"    : build_frame emits U+D55C then U+AC00 in two separate push_2d_text_utf8 calls (#30)

#include "ae/abi_v3.h"
#include "ae/core/hash.hpp"

#include <cstdint>
#include <cstdio>
#include <cstring>

namespace {

constexpr uint32_t kModeNormal     = 0u;
constexpr uint32_t kModeTrunc      = 1u;
constexpr uint32_t kModeBadFrame   = 2u;
constexpr uint32_t kModeUiOccluded = 3u;
constexpr uint32_t kModeBackface3D = 4u;
constexpr uint32_t kModeHangulTwo  = 5u;

struct alignas(64) ProbeState {
    uint64_t seed;
    uint64_t tick;
    uint32_t mode;
    uint32_t cmd_acc;
    uint64_t secret_rng;
    uint64_t state_hash;
    AeRationalClock clock;
    char     last_error[64];
};

static uint64_t hashState(const ProbeState& s) noexcept {
    return ae::core::xxh3_64(&s, offsetof(ProbeState, state_hash), 0xA57A3701ULL);
}

static uint32_t parseMode(const uint8_t* cfg, uint32_t len) noexcept {
    if (!cfg || len == 0u) return kModeNormal;
    auto eq = [&](const char* name) {
        const size_t n = std::strlen(name);
        return len == n && std::memcmp(cfg, name, n) == 0;
    };
    if (eq("trunc"))       return kModeTrunc;
    if (eq("badframe"))    return kModeBadFrame;
    if (eq("ui_occluded")) return kModeUiOccluded;
    if (eq("backface_3d")) return kModeBackface3D;
    if (eq("hangul_two"))  return kModeHangulTwo;
    return kModeNormal;
}

static void pr_get_spec(AeGameSpecV3* out_spec) {
    std::memset(out_spec, 0, sizeof(*out_spec));
    out_spec->abi_version          = AE_ABI_VERSION_3;
    out_spec->struct_size          = static_cast<uint32_t>(sizeof(AeGameSpecV3));
    out_spec->layout_hash          = ae_abi_v3_compute_layout_hash();
    out_spec->state_schema_version = 1u;
    out_spec->state_bytes          = static_cast<uint32_t>(sizeof(ProbeState));
    out_spec->state_align          = static_cast<uint32_t>(alignof(ProbeState));
    out_spec->default_seed         = 7ULL;
    out_spec->max_entities         = 16u;
    out_spec->max_hud_slots        = 8u;
    out_spec->max_events_per_tick  = 16u;
    out_spec->render_width         = 100u;
    out_spec->render_height        = 100u;
    out_spec->l3_required_cells    = 1u;
    out_spec->hash_algorithm       = AE_HASH_ALGO_XXH3_64;
    out_spec->endianness           = AE_ENDIAN_LITTLE;
    out_spec->capability_flags     = AE_CAP_BIT_3D_SCENE | AE_CAP_BIT_TEXT_UI;
    out_spec->coords               = ae_coord_contract_default();
    out_spec->clock                = ae_clock_init_60hz_48khz(0ULL);
    std::snprintf(out_spec->game_id, sizeof(out_spec->game_id), "game_v03_soundness_probe");
    std::snprintf(out_spec->version, sizeof(out_spec->version), "0.3.0");
}

static int pr_create(uint64_t seed,
                     const uint8_t* cfg, uint32_t cfg_len,
                     const uint8_t*, uint32_t,
                     void* out_state) {
    if (!out_state) return AE_V3_ERR_INVALID_ARG;
    auto* s = static_cast<ProbeState*>(out_state);
    std::memset(s, 0, sizeof(*s));
    s->seed       = seed;
    s->tick       = 0ULL;
    s->mode       = parseMode(cfg, cfg_len);
    s->cmd_acc    = 0u;
    s->secret_rng = seed ^ 0x9E3779B97F4A7C15ULL;
    s->clock      = ae_clock_init_60hz_48khz(0ULL);
    s->state_hash = hashState(*s);
    return AE_V3_OK;
}

static void pr_destroy(void*) {}

static int pr_step(void* state,
                   const AeInputEventV3* events, uint32_t event_count,
                   const uint8_t*, uint32_t,
                   const AeHostSpeedV3* host_speed,
                   AeStepSummaryV3* out_summary,
                   AeCommandResultV3* out_cmd_results,
                   uint32_t* io_cmd_result_count) {
    if (!state || !out_summary) return AE_V3_ERR_INVALID_ARG;
    auto* s = static_cast<ProbeState*>(state);
    uint32_t out_n = 0u;
    const uint32_t cap = io_cmd_result_count ? *io_cmd_result_count : 0u;
    for (uint32_t i = 0u; i < event_count; ++i) {
        const AeInputEventV3& ev = events[i];
        s->cmd_acc += static_cast<uint32_t>(ev.action) + static_cast<uint32_t>(ev.v[0]);
        s->secret_rng = s->secret_rng * 6364136223846793005ULL + static_cast<uint64_t>(ev.v[0] + 1);
        if (out_cmd_results && out_n < cap) {
            AeCommandResultV3 cr{};
            cr.command_id = ev.command_id;
            cr.status     = AE_CMD_ACCEPTED;
            out_cmd_results[out_n++] = cr;
        }
    }
    if (io_cmd_result_count) *io_cmd_result_count = out_n;
    if (!host_speed || host_speed->speed_num > 0u) {
        ++s->tick;
    }
    s->state_hash = hashState(*s);

    std::memset(out_summary, 0, sizeof(*out_summary));
    out_summary->tick          = s->tick;
    out_summary->elapsed_ms    = static_cast<int32_t>((s->tick * 1000ULL) / 60ULL);
    out_summary->state_hash_64 = s->state_hash;
    out_summary->exec_state    = 1u;
    out_summary->outcome_id    = 0u;
    out_summary->entity_count  = 1u;
    return AE_V3_OK;
}

static int pr_build_frame(const void* state, const void*, double,
                          const AeFrameRecorderV3* rec, void* ctx) {
    if (!state || !rec || !ctx) return AE_V3_ERR_INVALID_ARG;
    const auto* s = static_cast<const ProbeState*>(state);
    if (s->mode == kModeBadFrame && s->tick >= 1ULL) {
        return AE_V3_ERR_INVALID_ARG;
    }

    AeFrameCameraV3 cam{};
    cam.position[0] = 0.0f; cam.position[1] = 0.0f; cam.position[2] = 5.0f;
    cam.target[0]   = 0.0f; cam.target[1]   = 0.0f; cam.target[2]   = 0.0f;
    cam.up[0]       = 0.0f; cam.up[1]       = 1.0f; cam.up[2]       = 0.0f;
    cam.fov_y_deg   = 45.0f;
    cam.z_near      = 0.1f;
    cam.z_far       = 100.0f;
    cam.width       = 100u;
    cam.height      = 100u;
    cam.aspect      = 1.0f;
    cam.exposure    = 1.0f;
    if (rec->set_camera) rec->set_camera(ctx, &cam);

    if (s->mode == kModeUiOccluded && rec->push_2d_rect) {
        AeFrame2DRectV3 r0{};
        r0.elem_id    = 1u;
        r0.x = 0.0f; r0.y = 0.0f; r0.w = 10.0f; r0.h = 10.0f;
        r0.fill_rgba8 = 0xFF0000FFu;
        rec->push_2d_rect(ctx, &r0);

        AeFrame2DRectV3 r1{};
        r1.elem_id    = 2u;
        r1.x = 0.0f; r1.y = 0.0f; r1.w = 10.0f; r1.h = 10.0f;
        r1.fill_rgba8 = 0xFF00FF00u;
        rec->push_2d_rect(ctx, &r1);
    } else if (s->mode == kModeBackface3D && rec->push_instance_3d) {
        // Entity 10: mesh 0 (single-sided quad facing +Z in GLB, rotated 180 deg around Y -> backface culled!)
        AeFrameInstance3DV3 t{};
        t.instance_id      = 10u;
        t.mesh_id          = 0u;
        t.material_id      = 0u;
        t.skin_pose_offset = 0xFFFFFFFFu;
        t.flags            = 3u;
        // Scale 0.2, rotated 180 deg around Y -> diag(-0.2, 0.2, -0.2), center (0,0,0)
        t.transform[0] = -0.2f; t.transform[5] = 0.2f; t.transform[10] = -0.2f; t.transform[15] = 1.0f;
        std::memcpy(t.prev_transform, t.transform, sizeof(t.transform));
        rec->push_instance_3d(ctx, &t);

        // Entity 20: mesh 1 (unit cube) positioned slightly to the right (3-6 pixels offset at 100x100, non-overlapping!)
        AeFrameInstance3DV3 n{};
        n.instance_id      = 20u;
        n.mesh_id          = 1u;
        n.material_id      = 0u;
        n.skin_pose_offset = 0xFFFFFFFFu;
        n.flags            = 3u;
        n.transform[0] = 0.08f; n.transform[5] = 0.08f; n.transform[10] = 0.08f; n.transform[15] = 1.0f;
        n.transform[12] = 0.22f; // ~5 px right of center (0,0,0), outside entity 10's zero-coverage area
        std::memcpy(n.prev_transform, n.transform, sizeof(n.transform));
        rec->push_instance_3d(ctx, &n);
    } else if (s->mode == kModeHangulTwo && rec->push_2d_text_utf8) {
        const char* han = "\xED\x95\x9C"; // U+D55C
        const char* ga  = "\xEA\xB0\x80"; // U+AC00
        AeFrame2DTextV3 t0{};
        t0.elem_id = 1u; t0.x = 8.0f; t0.y = 8.0f; t0.font_px = 20.0f;
        t0.color_rgba8 = 0xFFFFFFFFu; t0.text_byte_len = 3u;
        rec->push_2d_text_utf8(ctx, &t0, han);
        AeFrame2DTextV3 t1{};
        t1.elem_id = 2u; t1.x = 40.0f; t1.y = 8.0f; t1.font_px = 20.0f;
        t1.color_rgba8 = 0xFFFFFFFFu; t1.text_byte_len = 3u;
        rec->push_2d_text_utf8(ctx, &t1, ga);
    }
    return AE_V3_OK;
}

static int pr_extract_entities(const void* state,
                               AeEntityObsHeader* out_header,
                               AeEntityObsRecord* out_records,
                               uint32_t max_records) {
    if (!state || !out_header) return AE_V3_ERR_INVALID_ARG;
    const auto* s = static_cast<const ProbeState*>(state);
    std::memset(out_header, 0, sizeof(*out_header));
    out_header->tick          = s->tick;
    out_header->entity_count  = 1u;
    out_header->state_hash_64 = s->state_hash;
    if (out_records && max_records >= 1u) {
        std::memset(&out_records[0], 0, sizeof(out_records[0]));
        out_records[0].entity_id = 10u;
    }
    return AE_V3_OK;
}

static int pr_extract_step_events(const void* state,
                                  AeHudSlotV2*, uint32_t* io_hud_count,
                                  AeContactEventV2*, uint32_t* io_contact_count,
                                  AeAudioEventV3*, uint32_t* io_audio_count) {
    if (!state) return AE_V3_ERR_INVALID_ARG;
    const auto* s = static_cast<const ProbeState*>(state);
    if (s->mode == kModeTrunc && io_contact_count && *io_contact_count <= 64u) {
        if (io_hud_count) *io_hud_count = 0u;
        if (io_audio_count) *io_audio_count = 0u;
        return AE_V3_ERR_TRUNCATION;
    }
    if (io_hud_count) *io_hud_count = 0u;
    if (io_contact_count) *io_contact_count = 0u;
    if (io_audio_count) *io_audio_count = 0u;
    return AE_V3_OK;
}

static int pr_save_state(const void* state, uint8_t* dst, uint32_t cap, uint32_t* out_len) {
    if (!state || !out_len) return AE_V3_ERR_INVALID_ARG;
    *out_len = static_cast<uint32_t>(sizeof(ProbeState));
    if (!dst || cap < sizeof(ProbeState)) return AE_V3_ERR_BUFFER_TOO_SMALL;
    std::memcpy(dst, state, sizeof(ProbeState));
    return AE_V3_OK;
}

static int pr_load_state(void* out_state, const uint8_t* src, uint32_t len) {
    if (!src || !out_state || len != sizeof(ProbeState)) return AE_V3_ERR_INVALID_ARG;
    std::memcpy(out_state, src, sizeof(ProbeState));
    return AE_V3_OK;
}

static const char* pr_outcome_name(uint32_t) { return "running"; }

static const char* pr_last_error(const void* state) {
    if (!state) return "";
    return static_cast<const ProbeState*>(state)->last_error;
}

} // namespace

extern "C" {
#if defined(_WIN32)
#define AE_PROBE_EXPORT __declspec(dllexport)
#else
#define AE_PROBE_EXPORT __attribute__((visibility("default")))
#endif

AE_PROBE_EXPORT const AeGameV3* ae_game_v3_entry(void) {
    static AeGameV3 tbl{};
    static bool inited = false;
    if (!inited) {
        std::memset(&tbl, 0, sizeof(tbl));
        tbl.abi_version          = AE_ABI_VERSION_3;
        tbl.struct_size          = static_cast<uint32_t>(sizeof(AeGameV3));
        tbl.layout_hash          = ae_abi_v3_compute_layout_hash();
        tbl.state_schema_version = 1u;
        tbl.state_bytes          = static_cast<uint32_t>(sizeof(ProbeState));
        tbl.state_align          = static_cast<uint32_t>(alignof(ProbeState));
        tbl.max_entities         = 16u;
        tbl.max_events_per_tick  = 16u;
        tbl.get_spec             = &pr_get_spec;
        tbl.create_v3            = &pr_create;
        tbl.destroy              = &pr_destroy;
        tbl.step_v3              = &pr_step;
        tbl.build_frame          = &pr_build_frame;
        tbl.extract_entities     = &pr_extract_entities;
        tbl.extract_step_events  = &pr_extract_step_events;
        tbl.save_state           = &pr_save_state;
        tbl.load_state           = &pr_load_state;
        tbl.get_outcome_name     = &pr_outcome_name;
        tbl.get_last_error       = &pr_last_error;
        inited = true;
    }
    return &tbl;
}

} // extern "C"
