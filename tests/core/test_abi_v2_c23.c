/* Pure C23 verification of include/ae/abi_v2.h under -std=c2x -Wall -Wextra -Werror -Wpadded */
#include "ae/abi_v2.h"
#include "ae/rig_pose_v1.h"
#include <stdio.h>
#include <math.h>

int main(void) {
    bool ok = true;
    const uint64_t lhash = ae_abi_v2_compute_layout_hash();
    const uint64_t rig_hash = ae_rig_pose_v1_compute_layout_hash();
    if (rig_hash == 0ULL) ok = false;

    /* 1. Coordinate contract & row3x4 -> col4x4 translation remap */
    const AeCoordContract cc = ae_coord_contract_default();
    if (cc.handedness != AE_HANDEDNESS_RIGHT ||
        cc.up_axis != AE_AXIS_POS_Y ||
        cc.camera_forward != AE_AXIS_NEG_Z ||
        cc.quat_order != AE_QUAT_ORDER_XYZW) {
        ok = false;
    }

    const float r34[12] = {
        1.0f, 0.0f, 0.0f, 10.0f,
        0.0f, 1.0f, 0.0f, 20.0f,
        0.0f, 0.0f, 1.0f, 30.0f
    };
    float c44[16];
    ae_mat3x4_to_col4x4(r34, c44);
    if (c44[12] != 10.0f || c44[13] != 20.0f || c44[14] != 30.0f || c44[15] != 1.0f) {
        ok = false;
    }

    /* 2. 64-bit range-checked unit converters */
    int32_t um32 = 0;
    int64_t um64 = 0, mm64 = 0;
    if (ae_mm_to_um_i32(1500, &um32) != AE_UNIT_OK || um32 != 1500000) ok = false;
    if (ae_mm_to_um_i32(3000000, &um32) != AE_UNIT_ERR_OVERFLOW) ok = false;
    if (ae_mm_to_um_i64(3000000LL, &um64) != AE_UNIT_OK || um64 != 3000000000LL) ok = false;
    if (ae_um_to_mm_i64(1500499LL, &mm64) != AE_UNIT_OK || mm64 != 1500LL) ok = false;
    if (ae_um_to_mm_i64(1500500LL, &mm64) != AE_UNIT_OK || mm64 != 1501LL) ok = false;
    if (ae_meters_to_um_i64(NAN, &um64) != AE_UNIT_ERR_NONFINITE) ok = false;
    if (ae_meters_to_um_i64(INFINITY, &um64) != AE_UNIT_ERR_NONFINITE) ok = false;
    if (ae_meters_to_um_i32(5000.0, &um32) != AE_UNIT_ERR_OVERFLOW) ok = false;
    if (ae_meters_to_um_i64(5000.0, &um64) != AE_UNIT_OK || um64 != 5000000000LL) ok = false;

    /* 3. AeRationalClock: 60Hz, 20Hz=every 3 ticks, 48kHz=800 samples/tick, 4 ticks = 25 blocks */
    AeRationalClock clk = ae_clock_init_60hz_48khz(0ULL);
    uint64_t spt = 0;
    if (!ae_clock_samples_per_tick(&clk, &spt) || spt != 800ULL) ok = false;

    uint32_t total_blocks_4 = 0;
    uint32_t sub_sim_count_12 = 0;
    uint32_t blocks_seq[4] = {0, 0, 0, 0};
    for (uint32_t t = 0; t < 12; ++t) {
        uint32_t b = 0;
        bool sub = false;
        if (!ae_clock_advance_tick(&clk, &b, &sub)) ok = false;
        if (t < 4) {
            blocks_seq[t] = b;
            total_blocks_4 += b;
        }
        if (sub) ++sub_sim_count_12;
    }
    if (total_blocks_4 != 25u || clk.audio_samples_remainder != 0u || sub_sim_count_12 != 4u) ok = false;
    if (blocks_seq[0] != 6u || blocks_seq[1] != 6u || blocks_seq[2] != 6u || blocks_seq[3] != 7u) ok = false;
    if (ae_clock_event_sample(&clk, 10ULL, 5u) != 8005ULL) ok = false;
    if (ae_clock_output_sample(&clk, 10ULL, 5u) != 8149ULL) ok = false;

    /* 4. 64-byte aligned state allocation proof */
    void* st64 = ae_v2_alloc_state(3904u, 64u);
    if (!st64 || (((uintptr_t)st64 % 64u) != 0u)) ok = false;
    ae_v2_free_state(st64);

    printf("{\"test\":\"test_abi_v2_c23\",\"lang\":\"c23\",\"layout_hash\":\"0x%016llx\","
           "\"rig_pose_v1_layout_hash\":\"0x%016llx\","
           "\"spec_bytes\":%zu,\"obs_hdr_bytes\":%zu,\"obs_rec_bytes\":%zu,\"game_v2_bytes\":%zu,"
           "\"blocks_4ticks\":%u,\"sub_sim_12ticks\":%u,\"ok\":%s}\n",
           (unsigned long long)lhash, (unsigned long long)rig_hash,
           sizeof(AeGameSpecV2), sizeof(AeEntityObsHeader), sizeof(AeEntityObsRecord), sizeof(AeGameV2),
           total_blocks_4, sub_sim_count_12, ok ? "true" : "false");
    return ok ? 0 : 1;
}
