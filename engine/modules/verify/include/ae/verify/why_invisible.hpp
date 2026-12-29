#pragma once
// ae/verify/why_invisible.hpp — Wave 3 C12: `reify why-invisible` and `reify inspect --why-invisible` CLI entry.

#include <cstdint>
#include <string>

namespace ae::verify {

struct WhyInvisibleCliOptions {
    std::string game_so;
    std::string target_spec; // "entity:<id>", "draw:<idx>", "ui:<idx>", or bare "<id>"
    std::string assets_path;
    std::string tape_path;
    std::string config_path;
    std::string data_pack_path;
    std::string tier        = "T1";
    std::string out_path;
    std::string shader_dir;
    std::string font_path;
    std::string argv0;
    uint64_t    tick        = 1u;
    bool        has_tick    = false;
    uint64_t    seed        = 20261227ULL;
    uint32_t    width       = 0u; // 0 => plugin spec default (or 640)
    uint32_t    height      = 0u; // 0 => plugin spec default (or 360)
    uint32_t    max_instances = 2048u;
    bool        validate    = false;
};

int runWhyInvisibleCli(const WhyInvisibleCliOptions& opts);

} // namespace ae::verify
