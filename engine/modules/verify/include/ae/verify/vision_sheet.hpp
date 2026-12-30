#pragma once

#include <cstdint>
#include <string>

namespace ae::verify {

struct VisionSheetCliOptions {
    std::string sheet_mode;         // "turntable" | "motion-strip"
    std::string game_so;
    std::string assets_path;
    std::string out_dir;
    std::string shader_dir;
    std::string font_path;
    std::string tape_path;
    std::string config_path;
    std::string data_pack_path;
    std::string argv0;
    std::string clip_override;
    uint64_t    seed               = 20261227ULL;
    uint64_t    tick               = 0ULL;
    uint64_t    ticks_start        = 0ULL;
    uint64_t    ticks_end          = 60ULL;
    bool        has_ticks_range    = false;
    uint32_t    samples            = 8u;
    uint32_t    entity_id          = 0u;
    uint32_t    max_instances      = 2048u;
    bool        has_phase_override    = false;
    float       phase_override        = 0.0f;
    bool        studio_light_override = false;
    bool        validate              = false;
    bool        no_gpu                = false;
};

// Parse "--ticks <t0..t1>" (also accepts "<t0-t1>" or "<t0,t1>"). Throws std::runtime_error on invalid syntax.
void parseVisionTicksRange(const std::string& spec, uint64_t& out_start, uint64_t& out_end);

// Execute `reify inspect --sheet turntable|motion-strip ...`.
// Writes `turntable_sheet.png` or `motion_strip_sheet.png` and deterministic `vision_sheet.json`
// (`reify.vision_sheet/1`, `"visual_quality": "not_measured"`, 0% GUI buttons/chrome).
int runVisionSheetCli(const VisionSheetCliOptions& opts);

} // namespace ae::verify
