// tests/core/test_abi_v2_cpp23_layout.cpp
// Compiled with -std=c++23 -Wall -Wextra -Werror -Wpadded to prove zero implicit padding
// and bit-exact layout_hash parity against C23 across both Clang 18 and GCC 13.
#include "ae/abi_v2.h"
#include "ae/rig_pose_v1.h"

#include <cinttypes>
#include <cstdio>

int main() {
    const uint64_t lh = ae_abi_v2_compute_layout_hash();
    const uint64_t rig_lh = ae_rig_pose_v1_compute_layout_hash();
    std::printf("{\"lang\":\"cpp23\",\"abi_version\":%u,\"v2_layout_hash\":\"0x%016" PRIx64
                "\",\"rig_pose_v1_layout_hash\":\"0x%016" PRIx64
                "\",\"header_bytes\":%zu,\"record_bytes\":%zu,\"status\":\"ok\"}\n",
                AE_ABI_VERSION_2, lh, rig_lh, sizeof(AeEntityObsHeader), sizeof(AeEntityObsRecord));
    return 0;
}
