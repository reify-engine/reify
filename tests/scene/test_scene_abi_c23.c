/* C23 strict zero-padding layout verification for ae/scene/scene_abi.h (-std=c2x -Wpadded -Werror) */
#include "ae/scene/scene_abi.h"
#include <stdio.h>

int main(void) {
    const uint64_t h = ae_scene_compute_layout_hash();
    if (h == 0ULL) return 1;
    printf("scene_abi_c23_ok layout_hash=0x%016llx\n", (unsigned long long)h);
    return 0;
}
