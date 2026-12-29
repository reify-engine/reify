/* tests/plugins/bad_abi_plugin.c — Deliberately drifted ABI layout hash for T4 tamper test. */
#include "ae/abi.h"

static AeGameV1 g_bad_api = {0};

const AeGameV1* ae_game_v1_entry(void) {
    g_bad_api.abi_version = AE_ABI_VERSION_1;
    g_bad_api.struct_size = sizeof(AeGameV1);
    g_bad_api.layout_hash = ae_abi_compute_layout_hash() ^ 0x0000DEAD0000BEEFULL;
    g_bad_api.state_bytes = 64;
    g_bad_api.l3_cell_count = 0;
    return &g_bad_api;
}
