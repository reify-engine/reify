#pragma once
// include/ae/scaffolder.hpp — Pure deterministic out-of-tree Reify game project scaffolder (`reify new-game`).

#include "ae/json.hpp"

#include <string>
#include <vector>

namespace ae {

struct ScaffoldOptions {
    std::string game_id;
    std::string out_dir;
    std::string modules_spec;      // semicolon- or comma-separated list (e.g. "core;sim;verify")
};

// Generates a deterministic out-of-tree Reify game scaffold in < 0.1s:
//   - CMakeLists.txt (selective-link via reify_game_plugin; zero unrequested modules)
//   - src/game_v3.cpp (C23/C++23 ABI v3 `ae_game_v3_entry` skeleton)
//   - policy.json (capability-declared ae.policy/2)
//   - game.spec.json (ae.spec/1 compatible with `reify plan`)
//   - verify.py (end-to-end `reify` + `reify gate` verification driver)
Json scaffoldNewGameProject(const ScaffoldOptions& opts);

} // namespace ae
