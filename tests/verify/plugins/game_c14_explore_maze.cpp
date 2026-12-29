// tests/verify/plugins/game_c14_explore_maze.cpp
// Wave 3 C14 Unforgeable State-Space Deduplication Maze & Softlock Plugin.
// Designed so a random fuzzer (10,000 episodes x 40 ticks) finds 0 traps/violations,
// while `reify explore` (CoW + Merkle BFS deduplication) explores tens of thousands
// of unique states in <= 5.0 s and proves exact shortest `.aei3` counterexamples for:
//   1. SOFTLOCK_DEAD_END   : Key0@(3,0) -> Key1@(3,4) -> (5,1) + [SPECIAL,INTERACT,EAST] ->
//                            sealed 3-cell oubliette {(6,1),(7,1),(7,2)} with 0 escape (depth 17)
//   2. INVARIANT_VIOLATION : Key0 -> Key1 -> VaultLock@(5,4) [SPECIAL,INTERACT,SPECIAL] -> Key2 ->
//                            Shrine@(7,4) + SPECIAL -> LOCK_COUNTER_OVERFLOW (depth 17)
//   3. TARGET_REACHABILITY : Key0 -> Key1 -> Key2 -> Exit@(8,4) -> AE_EXEC_FINISHED outcome_id=1 (depth 17)

#include "ae/abi_v3.h"
#include "ae/core/hash.hpp"

#include <cstdint>
#include <cstdio>
#include <cstring>

namespace {

constexpr uint32_t kSchemaVer = 1u;
constexpr int32_t  kGridW     = 10;
constexpr int32_t  kGridH     = 10;

// Actions: 1=East(+x), 2=West(-x), 3=North(+y), 4=South(-y), 5=Interact, 6=Special
// `tick` is placed at offset 0 (8 bytes) so `--ignore-bytes 0:8` deduplicates
// identical logical states across all BFS depths while keeping full state in CowRadixArena.
struct alignas(64) MazeExploreStateV3 {
    uint64_t tick;
    uint64_t seed;
    uint64_t config_hash;
    uint64_t data_pack_hash;
    int32_t  px;
    int32_t  py;
    uint32_t keys_mask;      // bit0=Key0@(3,0), bit1=Key1@(3,4), bit2=Key2@(5,4)
    uint32_t plates_mask;    // 7-bit floor pressure plates (128 combos -> >20k unique states)
    uint32_t combo_step;     // 0..2 vault combination progress at (5,4)
    uint32_t trap_latch;     // 0..2 trap latch progress at (5,1)
    uint32_t trap_sealed;    // 1 = trapped in sealed 3-cell chamber {(6,1),(7,1),(7,2)}
    uint32_t overflow_bug;   // 1 = LOCK_COUNTER_OVERFLOW invariant violation
    uint32_t exec_state;
    uint32_t outcome_id;
    uint32_t schema_version;
    uint32_t _pad0;
    uint8_t  pad_page[3840]; // 4 KiB state footprint to exercise real 4 KiB CoW pages
    char     last_error[64];
};

static uint64_t hashLogicalState(const MazeExploreStateV3* s) {
    return ae::core::xxh3_64(reinterpret_cast<const uint8_t*>(s) + sizeof(uint64_t),
                             offsetof(MazeExploreStateV3, pad_page) - sizeof(uint64_t),
                             0xC14E8901ULL);
}

static uint32_t plateBitAt(int32_t x, int32_t y) {
    if (x == 1 && y == 0) return (1u << 0);
    if (x == 0 && y == 1) return (1u << 1);
    if (x == 2 && y == 0) return (1u << 2);
    if (x == 1 && y == 1) return (1u << 3);
    if (x == 0 && y == 2) return (1u << 4);
    if (x == 2 && y == 1) return (1u << 5);
    if (x == 2 && y == 2) return (1u << 6);
    return 0u;
}

static bool isWall(int32_t x, int32_t y, uint32_t keys, uint32_t trap_latch, uint32_t trap_sealed) {
    if (x < 0 || x >= kGridW || y < 0 || y >= kGridH) return true;
    // Once portcullis slams shut, ONLY the 3 sealed oubliette cells are walkable.
    if (trap_sealed != 0u) {
        return !((x == 6 && y == 1) || (x == 7 && y == 1) || (x == 7 && y == 2));
    }
    // Gate 0: y >= 3 requires Key 0 (collected at (3,0) via INTERACT)
    if (y >= 3 && (keys & 1u) == 0u) return true;
    // Gate 1: x >= 4 requires Key 1 (collected at (3,4) via INTERACT)
    if (x >= 4 && (keys & 2u) == 0u) return true;
    // Oubliette entrance (6,1) is blocked unless trap_latch == 2 (or Key 2 already held)
    if (x == 6 && y == 1 && (keys & 4u) == 0u && trap_latch < 2u) return true;
    // Gate 2: x >= 6 && y >= 3 requires Key 2 (earned at (5,4) via combo [6,5,6])
    if (x >= 6 && y >= 3 && (keys & 4u) == 0u) return true;
    // Internal walls creating corridors without blocking shortest paths
    if (x == 4 && (y == 0 || y == 1 || y == 2)) return true;
    if (x == 6 && y == 0) return true;
    return false;
}

static void v3_get_spec(AeGameSpecV3* out) {
    std::memset(out, 0, sizeof(*out));
    out->abi_version          = AE_ABI_VERSION_3;
    out->struct_size          = sizeof(AeGameSpecV3);
    out->layout_hash          = ae_abi_v3_compute_layout_hash();
    out->default_seed         = 20261228ULL;
    out->state_bytes          = sizeof(MazeExploreStateV3);
    out->state_align          = alignof(MazeExploreStateV3);
    out->state_schema_version = kSchemaVer;
    out->max_entities         = 4u;
    out->max_hud_slots        = 2u;
    out->max_events_per_tick  = 8u;
    out->render_width         = 320u;
    out->render_height        = 180u;
    out->l3_required_cells    = 4u;
    out->hash_algorithm       = AE_HASH_ALGO_XXH3_64;
    out->endianness           = AE_ENDIAN_LITTLE;
    out->capability_flags     = AE_CAP_BIT_CUSTOM_INVARIANTS;
    out->coords               = ae_coord_contract_default();
    out->clock                = ae_clock_init_60hz_48khz(0ULL);
    std::snprintf(out->game_id, sizeof(out->game_id), "%s", "c14_explore_maze");
    std::snprintf(out->version, sizeof(out->version), "%s", "1.0.0");
}

static int v3_create(uint64_t seed,
                     const uint8_t* cfg, uint32_t cfg_len,
                     const uint8_t* dp, uint32_t dp_len,
                     void* out_state) {
    if (!out_state) return AE_V3_ERR_INVALID_ARG;
    auto* s = static_cast<MazeExploreStateV3*>(out_state);
    std::memset(s, 0, sizeof(*s));
    s->tick           = 0u;
    s->seed           = seed;
    s->config_hash    = (cfg && cfg_len > 0u) ? ae::core::xxh3_64(cfg, cfg_len, 0ULL) : 0ULL;
    s->data_pack_hash = (dp && dp_len > 0u) ? ae::core::xxh3_64(dp, dp_len, 0ULL) : 0ULL;
    s->px             = 0;
    s->py             = 0;
    s->exec_state     = AE_EXEC_RUNNING;
    s->schema_version = kSchemaVer;
    return AE_V3_OK;
}

static void v3_destroy(void*) {}

static int v3_step(void* state,
                   const AeInputEventV3* events, uint32_t event_count,
                   const uint8_t*, uint32_t,
                   const AeHostSpeedV3* host_speed,
                   AeStepSummaryV3* out_summary,
                   AeCommandResultV3* out_cmd_results,
                   uint32_t* io_cmd_result_count) {
    if (!state || !out_summary) return AE_V3_ERR_INVALID_ARG;
    auto* s = static_cast<MazeExploreStateV3*>(state);
    ++s->tick;

    const uint32_t action = (events && event_count > 0u) ? events[0].action : 0u;
    if (s->exec_state == AE_EXEC_RUNNING) {
        int32_t nx = s->px;
        int32_t ny = s->py;
        if (action == 1u) ++nx;
        else if (action == 2u) --nx;
        else if (action == 3u) ++ny;
        else if (action == 4u) --ny;

        if (action >= 1u && action <= 4u) {
            if (!isWall(nx, ny, s->keys_mask, s->trap_latch, s->trap_sealed)) {
                const bool entering_trap =
                    (s->px == 5 && s->py == 1 && nx == 6 && ny == 1 &&
                     s->trap_latch == 2u && (s->keys_mask & 4u) == 0u);
                s->px = nx;
                s->py = ny;
                s->combo_step = 0u;
                s->trap_latch = 0u;
                if (entering_trap) {
                    s->trap_sealed = 1u;
                } else if (s->trap_sealed == 0u) {
                    s->plates_mask ^= plateBitAt(s->px, s->py);
                }
            } else {
                s->combo_step = 0u;
                s->trap_latch = 0u;
            }
        } else if (action == 5u) {
            // INTERACT
            if (s->px == 3 && s->py == 0) {
                s->keys_mask |= 1u;
                s->combo_step = 0u;
                s->trap_latch = 0u;
            } else if (s->px == 3 && s->py == 4 && (s->keys_mask & 1u) != 0u) {
                s->keys_mask |= 2u;
                s->combo_step = 0u;
                s->trap_latch = 0u;
            } else if (s->px == 5 && s->py == 4 && (s->keys_mask & 3u) == 3u && (s->keys_mask & 4u) == 0u) {
                s->combo_step = (s->combo_step == 1u) ? 2u : 0u;
                s->trap_latch = 0u;
            } else if (s->px == 5 && s->py == 1 && (s->keys_mask & 3u) == 3u && (s->keys_mask & 4u) == 0u) {
                s->trap_latch = (s->trap_latch == 1u) ? 2u : 0u;
                s->combo_step = 0u;
            } else {
                s->combo_step = 0u;
                s->trap_latch = 0u;
            }
        } else if (action == 6u) {
            // SPECIAL
            if (s->px == 5 && s->py == 4 && (s->keys_mask & 3u) == 3u && (s->keys_mask & 4u) == 0u) {
                if (s->combo_step == 0u) {
                    s->combo_step = 1u;
                } else if (s->combo_step == 2u) {
                    s->keys_mask |= 4u;
                    s->combo_step = 0u;
                } else {
                    s->combo_step = 0u;
                }
                s->trap_latch = 0u;
            } else if (s->px == 5 && s->py == 1 && (s->keys_mask & 3u) == 3u && (s->keys_mask & 4u) == 0u) {
                s->trap_latch = (s->trap_latch == 0u) ? 1u : 0u;
                s->combo_step = 0u;
            } else if (s->px == 7 && s->py == 4 && (s->keys_mask & 7u) == 7u) {
                s->overflow_bug = 1u;
                s->combo_step   = 0u;
                s->trap_latch   = 0u;
            } else {
                s->combo_step = 0u;
                s->trap_latch = 0u;
            }
        } else {
            s->combo_step = 0u;
            s->trap_latch = 0u;
        }

        // Goal exit: reaching (8,4) with all 3 keys clears the maze
        if (s->px == 8 && s->py == 4 && (s->keys_mask & 7u) == 7u) {
            s->exec_state = AE_EXEC_FINISHED;
            s->outcome_id = 1u;
        }
    }

    if (out_cmd_results && io_cmd_result_count) {
        const uint32_t cap = *io_cmd_result_count;
        const uint32_t n   = (event_count < cap) ? event_count : cap;
        for (uint32_t i = 0u; i < n; ++i) {
            std::memset(&out_cmd_results[i], 0, sizeof(AeCommandResultV3));
            out_cmd_results[i].command_id = events ? events[i].command_id : (i + 1u);
            out_cmd_results[i].status     = AE_CMD_ACCEPTED;
        }
        *io_cmd_result_count = n;
    }

    std::memset(out_summary, 0, sizeof(*out_summary));
    out_summary->tick                 = s->tick;
    out_summary->state_hash_64        = hashLogicalState(s);
    out_summary->audio_sample_cursor  = s->tick * 800ULL;
    out_summary->l3_event_mask        = static_cast<uint64_t>(s->keys_mask) |
                                        (static_cast<uint64_t>(s->trap_sealed) << 3);
    out_summary->config_xxh3_64       = s->config_hash;
    out_summary->data_pack_xxh3_64    = s->data_pack_hash;
    out_summary->exec_state           = s->exec_state;
    out_summary->outcome_id           = s->outcome_id;
    out_summary->entity_count         = 1u;
    out_summary->audio_blocks_due     = 6u;
    out_summary->speed_num            = host_speed ? host_speed->speed_num : 1u;
    out_summary->speed_den            = host_speed ? host_speed->speed_den : 1u;
    out_summary->state_schema_version = s->schema_version;
    return AE_V3_OK;
}

static int v3_extract_entities(const void* state,
                               AeEntityObsHeader* out_header,
                               AeEntityObsRecord* out_records,
                               uint32_t cap) {
    if (!state || !out_header || !out_records || cap < 1u) return AE_V3_ERR_BUFFER_TOO_SMALL;
    const auto* s = static_cast<const MazeExploreStateV3*>(state);
    std::memset(out_header, 0, sizeof(*out_header));
    out_header->magic           = AE_ENTITY_OBS_MAGIC;
    out_header->version         = 1u;
    out_header->record_stride   = sizeof(AeEntityObsRecord);
    out_header->entity_count    = 1u;
    out_header->entity_capacity = cap;
    out_header->tick            = s->tick;
    out_header->state_hash_64   = hashLogicalState(s);

    std::memset(&out_records[0], 0, sizeof(AeEntityObsRecord));
    out_records[0].entity_id   = 1u;
    out_records[0].pos_um[0]   = static_cast<int64_t>(s->px) * 1000000LL;
    out_records[0].pos_um[1]   = static_cast<int64_t>(s->py) * 1000000LL;
    out_records[0].rot_xyzw[3] = 1.0f;
    out_records[0].status_bits = s->keys_mask | (s->trap_sealed << 8) | (s->overflow_bug << 9);
    return AE_V3_OK;
}

static int v3_save(const void* state, uint8_t* dst, uint32_t cap, uint32_t* out_len) {
    if (!state || !dst || !out_len || cap < sizeof(MazeExploreStateV3)) return AE_V3_ERR_BUFFER_TOO_SMALL;
    std::memcpy(dst, state, sizeof(MazeExploreStateV3));
    *out_len = sizeof(MazeExploreStateV3);
    return AE_V3_OK;
}

static int v3_load(void* state, const uint8_t* src, uint32_t len) {
    if (!state || !src || len != sizeof(MazeExploreStateV3)) return AE_V3_ERR_CORRUPT_STATE;
    std::memcpy(state, src, sizeof(MazeExploreStateV3));
    return AE_V3_OK;
}

static int v3_invariants(const void* state, const AeStepSummaryV3*, const AeStepSummaryV3*,
                         char* out_id, uint32_t cap) {
    const auto* s = static_cast<const MazeExploreStateV3*>(state);
    if (s && s->overflow_bug != 0u) {
        if (out_id && cap > 0u) std::snprintf(out_id, cap, "%s", "LOCK_COUNTER_OVERFLOW");
        return 1;
    }
    return 0;
}

static const char* v3_outcome_name(uint32_t id) { return (id == 1u) ? "CLEAR" : "none"; }
static const char* v3_l3_name(uint32_t i) {
    static const char* kNames[4] = {"key0", "key1", "key2", "trap_sealed"};
    return (i < 4u) ? kNames[i] : "other";
}
static uint64_t v3_l3_req(void) { return 0x7ULL; }
static void v3_bot(const void*, uint32_t, AeInputEventV3* out) { if (out) std::memset(out, 0, sizeof(*out)); }
static void v3_fuzz(const void*, uint64_t rng, uint32_t, AeInputEventV3* out) {
    if (!out) return;
    std::memset(out, 0, sizeof(*out));
    out->source = 1u;
    out->action = static_cast<uint32_t>((rng % 6ULL) + 1ULL);
}
static const char* v3_last_err(const void* s) { return s ? static_cast<const MazeExploreStateV3*>(s)->last_error : ""; }

static AeGameV3 makeTable() {
    AeGameV3 t{};
    t.abi_version          = AE_ABI_VERSION_3;
    t.struct_size          = sizeof(AeGameV3);
    t.layout_hash          = ae_abi_v3_compute_layout_hash();
    t.state_bytes          = sizeof(MazeExploreStateV3);
    t.state_align          = alignof(MazeExploreStateV3);
    t.state_schema_version = kSchemaVer;
    t.max_entities         = 4u;
    t.max_events_per_tick  = 8u;
    t.l3_cell_count        = 4u;
    t.get_spec             = v3_get_spec;
    t.create_v3            = v3_create;
    t.destroy              = v3_destroy;
    t.step_v3              = v3_step;
    t.extract_entities     = v3_extract_entities;
    t.save_state           = v3_save;
    t.load_state           = v3_load;
    t.check_invariants     = v3_invariants;
    t.get_outcome_name     = v3_outcome_name;
    t.get_l3_cell_name     = v3_l3_name;
    t.get_l3_required_mask = v3_l3_req;
    t.bot_policy           = v3_bot;
    t.generate_fuzz_event  = v3_fuzz;
    t.get_last_error       = v3_last_err;
    return t;
}

} // namespace

extern "C" const AeGameV3* ae_game_v3_entry(void) {
    static const AeGameV3 kTable = makeTable();
    return &kTable;
}
