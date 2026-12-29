#pragma once
// ae/verify/sweep_cli.hpp — Wave 3 C16: `reify sweep` CLI Subcommand (`reify.sweep/1`)
// Self-registers into CliCommandRegistry with 0 edits to main.cpp.

#include <cstdint>
#include <string>
#include <vector>

namespace ae::verify {

struct SweepCliOptions {
    std::string              argv0;
    std::string              game_so;
    std::string              assets_path;
    std::string              spec_path;
    std::string              tape_path;
    std::string              config_path;
    std::string              data_pack_path;
    std::string              tier           = "T1";   // T1 | T2 | T3
    std::string              path_mode      = "auto"; // auto | fast | full
    uint64_t                 tick           = 0u;
    uint64_t                 seed           = 1337u;
    uint32_t                 atlas_width    = 2048u;
    uint32_t                 atlas_height   = 2048u;
    uint32_t                 cols           = 0u;
    uint32_t                 rows           = 0u;
    uint32_t                 csm_resolution = 1024u;
    std::string              out_json_path;
    std::string              sheet_png_path;
    std::string              timing_out_path;
    std::string              shader_dir;
    std::string              font_path;
    std::vector<std::string> grid_specs;   // e.g. "exposure=0.6:2.0:8" or "fog_density=0.0,0.01,0.03"
    bool                     draw_labels              = true;
    bool                     has_explicit_draw_labels = false;
    bool                     has_explicit_path_mode   = false;
    bool                     has_explicit_atlas_w     = false;
    bool                     has_explicit_atlas_h     = false;
    bool                     has_explicit_cols        = false;
    bool                     has_explicit_rows        = false;
    bool                     reverse_order            = false;
    bool                     validate                 = false;
};

int runSweepCli(const SweepCliOptions& opts);

} // namespace ae::verify
