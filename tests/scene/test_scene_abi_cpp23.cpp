// C++23 strict zero-padding layout verification for ae/scene/scene_abi.h (-Wpadded -Werror)
#include "ae/scene/scene_abi.h"
#include <cstdio>

int main() {
    static_assert(sizeof(AeGroundSample) == 32);
    static_assert(sizeof(AeSurfaceHit) == 48);
    static_assert(sizeof(AeSupportContact) == 48);
    static_assert(sizeof(AeMaterialDesc) == 48);
    static_assert(sizeof(AeDualQuat32) == 32);
    static_assert(sizeof(AeSceneCamera) == 64);
    static_assert(sizeof(AeSceneLight) == 64);
    static_assert(sizeof(AeSceneVertex) == 64);
    static_assert(sizeof(AeSceneActorHeader) == 64);
    static_assert(sizeof(AeFootContactTelemetry) == 128);
    static_assert(sizeof(AeSceneFramePacketHeader) == 96);

    const uint64_t h = ae_scene_compute_layout_hash();
    if (h == 0ULL) return 1;
    std::printf("scene_abi_cpp23_ok layout_hash=0x%016llx\n", static_cast<unsigned long long>(h));
    return 0;
}
