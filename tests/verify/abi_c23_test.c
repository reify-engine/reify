/* tests/abi_c23_test.c — Compiled with -std=c23 -Wall -Wextra -Werror -Wpadded
 * Proves zero implicit compiler padding and identical layout hash in pure C23.
 */
#include "ae/abi.h"
#include "ae/abi_v2.h"
#include <inttypes.h>
#include <stdio.h>

int main(void) {
    uint64_t hash_v1 = ae_abi_compute_layout_hash();
    uint64_t hash_v2 = ae_abi_v2_compute_layout_hash();
    if (sizeof(AePipeObservation) != 656) {
        fprintf(stderr, "FAIL: AePipeObservation != 656\n");
        return 1;
    }
    if (sizeof(AeStateFrame) + AE_ABI_HUD_SLOTS * sizeof(AeHudSlot) != sizeof(AePipeObservation)) {
        fprintf(stderr, "FAIL: implicit padding between AeStateFrame and AeHudSlot[6]\n");
        return 1;
    }
    printf("{\"lang\":\"c23\",\"abi_version\":%u,\"layout_hash\":\"0x%016" PRIx64 "\",\"v2_layout_hash\":\"0x%016" PRIx64 "\",\"pipe_obs_bytes\":%zu,\"status\":\"ok\"}\n",
           AE_ABI_VERSION_1, hash_v1, hash_v2, sizeof(AePipeObservation));
    return 0;
}
