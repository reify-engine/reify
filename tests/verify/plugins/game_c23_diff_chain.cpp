// tests/verify/plugins/game_c23_diff_chain.cpp
// Minimal ABI v3 plugin for C23 Gate 4 `reify diff` counterexamples:
//   - Default build (`TEST_C23_MODE == 0`): baseline
//   - `TEST_C23_MODE == 1`: differs ONLY in initial state created by `create_v3` (tick 0)
//   - `TEST_C23_MODE == 2`: differs ONLY at intermediate tick 2 (`state_hash_64`), then
//     converges back to IDENTICAL state & `final_state_hash_64` at ticks 3..N
//     (so `final_state_hash` matches, ONLY `state_chain_sha256` differs!)

#include "ae/abi_v3.h"
#include "ae/core/hash.hpp"

#include <cstdint>
#include <cstdio>
#include <cstring>

#ifndef TEST_C23_MODE
#define TEST_C23_MODE 0
#endif

namespace {

struct alignas(64) DiffChainState {
    uint64_t tick;
    uint64_t value;
    uint64_t init_tag;
};

int create_v3(uint64_t seed,
              const uint8_t* /*cfg*/, uint32_t /*cfg_len*/,
              const uint8_t* /*dp*/,  uint32_t /*dp_len*/,
              void* out_state) {
    if (!out_state) return AE_V3_ERR_INVALID_ARG;
    auto* st = static_cast<DiffChainState*>(out_state);
    st->tick     = 0ULL;
    st->value    = seed ^ 0x12345678ULL;
    st->init_tag = (TEST_C23_MODE == 1) ? 0xBEEF0001ULL : 0xCAFE0000ULL;
    return AE_V3_OK;
}

void destroy_v3(void*) {}

int step_v3(void* state,
            const AeInputEventV3* /*evs*/, uint32_t /*ev_cnt*/,
            const uint8_t* /*pl*/, uint32_t /*pl_len*/,
            const AeHostSpeedV3* speed,
            AeStepSummaryV3* out_sum,
            AeCommandResultV3* /*out_res*/, uint32_t* out_res_cnt) {
    if (!state || !out_sum) return AE_V3_ERR_INVALID_ARG;
    auto* st = static_cast<DiffChainState*>(state);
    if (out_res_cnt) *out_res_cnt = 0u;
    const uint64_t pre_tick = st->tick;
    st->tick += 1ULL;
    if (TEST_C23_MODE == 2 && pre_tick == 2ULL) {
        st->value = 0xDEADBEEF0002ULL;
    } else {
        st->value = (st->tick * 1000003ULL) ^ 0x99887766ULL;
    }
    const uint64_t hashed_tag = (TEST_C23_MODE == 1 && st->tick > 0ULL) ? 0xCAFE0000ULL : st->init_tag;
    const uint64_t buf[3] = {st->tick, st->value, hashed_tag};
    std::memset(out_sum, 0, sizeof(*out_sum));
    out_sum->tick                 = st->tick;
    out_sum->exec_state           = AE_EXEC_RUNNING;
    out_sum->state_hash_64        = ae::core::xxh3_64(buf, sizeof(buf), 0xC23D1FFULL);
    out_sum->state_schema_version = 1u;
    out_sum->speed_num            = speed ? speed->speed_num : 1u;
    out_sum->speed_den            = (speed && speed->speed_den) ? speed->speed_den : 1u;
    return AE_V3_OK;
}

int extract_entities(const void* state,
                     AeEntityObsHeader* out_header,
                     AeEntityObsRecord* /*out_records*/,
                     uint32_t record_capacity) {
    if (!state || !out_header) return AE_V3_ERR_INVALID_ARG;
    const auto* st = static_cast<const DiffChainState*>(state);
    std::memset(out_header, 0, sizeof(*out_header));
    out_header->magic           = AE_ENTITY_OBS_MAGIC;
    out_header->version         = AE_ENTITY_OBS_VERSION;
    out_header->record_stride   = static_cast<uint32_t>(sizeof(AeEntityObsRecord));
    out_header->entity_count    = 0u;
    out_header->entity_capacity = record_capacity;
    out_header->tick            = st->tick;
    out_header->total_byte_len  = static_cast<uint64_t>(sizeof(AeEntityObsHeader));
    return AE_V3_OK;
}

int save_state(const void* state, uint8_t* dst, uint32_t cap, uint32_t* out_len) {
    if (!state || !out_len) return AE_V3_ERR_INVALID_ARG;
    const uint32_t need = static_cast<uint32_t>(sizeof(DiffChainState));
    *out_len = need;
    if (!dst || cap == 0u) return AE_V3_OK;
    if (cap < need) return AE_V3_ERR_BUFFER_TOO_SMALL;
    std::memcpy(dst, state, need);
    return AE_V3_OK;
}

int load_state(void* state, const uint8_t* src, uint32_t len) {
    if (!state || !src || len != sizeof(DiffChainState)) return AE_V3_ERR_INVALID_ARG;
    std::memcpy(state, src, sizeof(DiffChainState));
    return AE_V3_OK;
}

const char* get_outcome_name(uint32_t outcome_id) {
    return outcome_id == 0u ? "ongoing" : "finished";
}

void get_spec_v3(AeGameSpecV3* out) {
    if (!out) return;
    std::memset(out, 0, sizeof(*out));
    out->abi_version              = AE_ABI_VERSION_3;
    out->struct_size              = sizeof(AeGameSpecV3);
    out->layout_hash              = ae_abi_v3_compute_layout_hash();
    out->default_seed             = 42ULL;
    out->state_bytes              = sizeof(DiffChainState);
    out->state_align              = alignof(DiffChainState);
    out->state_schema_version     = 1u;
    out->max_entities             = 16u;
    out->max_events_per_tick      = 16u;
    out->render_width             = 64u;
    out->render_height            = 64u;
    out->hash_algorithm           = AE_HASH_ALGO_XXH3_64;
    out->endianness               = AE_ENDIAN_LITTLE;
    out->coords                   = ae_coord_contract_default();
    out->clock                    = ae_clock_init_60hz_48khz(0ULL);
    std::snprintf(out->game_id, sizeof(out->game_id), "c23_diff_chain");
    std::snprintf(out->version, sizeof(out->version), "1.0.0");
}

static AeGameV3 g_api = []() {
    AeGameV3 a{};
    a.abi_version          = AE_ABI_VERSION_3;
    a.struct_size          = sizeof(AeGameV3);
    a.layout_hash          = ae_abi_v3_compute_layout_hash();
    a.state_bytes          = sizeof(DiffChainState);
    a.state_align          = alignof(DiffChainState);
    a.state_schema_version = 1u;
    a.max_entities         = 16u;
    a.max_events_per_tick  = 16u;
    a.get_spec             = &get_spec_v3;
    a.create_v3            = &create_v3;
    a.destroy              = &destroy_v3;
    a.step_v3              = &step_v3;
    a.extract_entities     = &extract_entities;
    a.save_state           = &save_state;
    a.load_state           = &load_state;
    a.get_outcome_name     = &get_outcome_name;
    return a;
}();

} // namespace

extern "C" const AeGameV3* ae_game_v3_entry(void) { return &g_api; }
