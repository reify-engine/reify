// Strict cross-header compile verification (P0-03):
// Includes EVERY core, sim, physics, and ABI v2 header together in ONE translation unit.
// Must compile with 0 warnings / 0 errors under BOTH clang++ and g++ with:
//   -std=c++23 -Wall -Wextra -Werror -Wpadded

#include "ae/abi_v2.h"
#include "ae/core/arena.hpp"
#include "ae/core/det_math.hpp"
#include "ae/core/fixed_math.hpp"
#include "ae/core/hash.hpp"
#include "ae/core/le_codec.hpp"
#include "ae/core/prng.hpp"
#include "ae/core/types.hpp"
#include "ae/physics/nav_world.hpp"
#include "ae/physics/physics_world.hpp"
#include "ae/physics/state_recorder.hpp"
#include "ae/rules_v2_adapter.hpp"
#include "ae/sim/parallel_worlds.hpp"
#include "ae/sim/snapshot.hpp"
#include "ae/sim/world_view.hpp"

int main() {
    ae::sim::LayerAWorld w{};
    w.reset(1ULL, 16.0f);
    const ae::sim::WorldView view(w);
    const uint64_t h = ae_abi_v2_compute_layout_hash();
    return (view.tick() == 0ULL && h != 0ULL) ? 0 : 1;
}
