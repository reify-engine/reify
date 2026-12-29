#pragma once
// ae/verify/fork_patch.hpp — Wave 3 C17: `reify fork-patch` Parallel Mid-Tick Surgical Diff
// & Side-by-Side 2x2 Visual Diff Sheet (`reify.fork_patch/1`).
//
// Supports 3 surgical patch modes from an arbitrary mid-tick snapshot (LSS2 `.ses` or `V3SnapshotBlob`):
//   1. Precompiled `.so`/`.dylib` pair (`--before` + `--after`)
//   2. Single C++ TU incremental compile patch (`--before` + `--patch-cpp`) -> content-addressed `fork_<sha12>.so`
//   3. Real-time in-process GLSL shader hot-swap (`--game`/`--before` + `--patch-shader` + `--shader-slot`)

#include "ae/diff.hpp"
#include "ae/json.hpp"

#include <cstdint>
#include <string>
#include <vector>

namespace ae::verify {

struct ForkPatchOptions {
    std::string argv0;
    std::string before_plugin_path;
    std::string after_plugin_path;
    std::string patch_cpp_path;
    std::string patch_shader_path;
    std::string shader_slot = "T1_SHADE_SSCS_COMP"; // T1_RASTER_FRAG | T1_SHADE_SSCS_COMP | T1_UI_OVERLAY_COMP | T2_RESOLVE_COMP | T3_SHADE_HDR_COMP
    std::string snapshot_path;
    std::string tape_path;
    std::string config_path;
    std::string data_pack_path;
    std::string assets_manifest_path;
    std::string font_path;
    std::string shader_spv_dir;
    std::string shader_src_dir;
    std::string out_dir;
    std::string sheet_out_path;
    std::string json_out_path;
    std::string cache_dir;
    std::string compiler_path;
    std::vector<std::string> include_dirs;
    std::vector<std::string> extra_cxx_flags;

    uint64_t seed               = 20261227ULL;
    bool     has_explicit_seed  = false;
    uint32_t window_ticks       = 60u;
    int64_t  render_tick        = -1;   // -1 = auto (first_divergent_tick or T + W - 1)
    uint32_t speed_num          = 1u;
    uint32_t speed_den          = 1u;
    uint32_t panel_width        = 1024u; // 2x2 sheet => 2048x1024
    uint32_t panel_height       = 512u;
    bool     validate_vulkan       = false;
    bool     no_gpu                = false;
    bool     no_cache              = false;
    bool     fail_on_diff          = false;
    bool     parallel_fork         = true;
    bool     studio_light_override = false;
};

struct ForkPatchResult {
    bool        ok                         = false;
    bool        identical                  = true;
    int         exit_code                  = 0;
    std::string mode; // "so_pair", "cpp_patch", "shader_patch"
    std::string error_code;
    std::string error_message;
    std::string sheet_path;
    std::string sheet_sha256;
    Json        report;
};

// Execute `reify fork-patch` end-to-end and return structured `reify.fork_patch/1` result.
ForkPatchResult runForkPatch(const ForkPatchOptions& opts);

} // namespace ae::verify
