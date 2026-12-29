// C++23 strict zero-padding layout verification for ae/abi_v3.h (-Wall -Wextra -Werror -Wpadded)
#include "ae/abi_v3.h"
#include <cstdio>

int main() {
    static_assert(sizeof(AeHostSpeedV3) == 16);
    static_assert(sizeof(AeInputEventV3) == 64);
    static_assert(sizeof(AeCommandResultV3) == 144);
    static_assert(sizeof(AeStepSummaryV3) == 96);
    static_assert(sizeof(AeFrameCameraV3) == 64);
    static_assert(sizeof(AeFrameInstance3DV3) == 160);
    static_assert(sizeof(AeFrameLightV3) == 64);
    static_assert(sizeof(AeFrame2DRectV3) == 48);
    static_assert(sizeof(AeFrame2DImageV3) == 64);
    static_assert(sizeof(AeFrame2DTextV3) == 64);
    static_assert(sizeof(AeAudioEventV3) == 64);
    static_assert(sizeof(AeGameSpecV3) == 208);
    static_assert(sizeof(AeInputTapeHeaderV3) == 128);

    const uint64_t h3 = ae_abi_v3_compute_layout_hash();
    const uint64_t h2 = ae_abi_v2_compute_layout_hash();
    if (h3 == 0ULL || h2 == 0ULL) return 1;
    std::printf(
        "{\"lang\":\"cpp23\",\"abi_v3_layout_hash\":\"0x%016llx\",\"abi_v2_layout_hash\":\"0x%016llx\","
        "\"sizeof_AeInputEventV3\":%zu,\"sizeof_AeCommandResultV3\":%zu,\"sizeof_AeStepSummaryV3\":%zu,"
        "\"sizeof_AeGameSpecV3\":%zu,\"sizeof_AeGameV3\":%zu,\"sizeof_AeFrameRecorderV3\":%zu,"
        "\"sizeof_AeAudioEventV3\":%zu,\"sizeof_AeInputTapeHeaderV3\":%zu}\n",
        static_cast<unsigned long long>(h3), static_cast<unsigned long long>(h2),
        sizeof(AeInputEventV3), sizeof(AeCommandResultV3), sizeof(AeStepSummaryV3),
        sizeof(AeGameSpecV3), sizeof(AeGameV3), sizeof(AeFrameRecorderV3),
        sizeof(AeAudioEventV3), sizeof(AeInputTapeHeaderV3));
    return 0;
}
