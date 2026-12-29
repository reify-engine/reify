#pragma once
// ae/verify/why_causal_cli.hpp — Modular CLI handlers for `Why-Silent` & `Why-Ignored` causal tracing.
// Registers `reify why-silent` and `reify why-ignored` via CliCommandRegistry, and exposes
// shared entry points for `reify inspect --why-silent` and `reify inspect --why-ignored`.

#include <cstdint>
#include <string>

namespace ae::verify {

struct WhySilentCliOptions {
    std::string game_so;
    std::string tape_path;
    std::string config_path;
    std::string data_pack_path;
    uint64_t    seed             = 20261227ULL;
    bool        has_tick         = false;
    uint64_t    tick             = 0;
    bool        has_cause_id     = false;
    uint64_t    cause_event_id   = 0;
    bool        has_cue_id       = false;
    uint32_t    cue_id           = 0;
    bool        has_sfx_gain     = false;
    float       sfx_gain_lin     = 0.95f;
    bool        has_master_gain  = false;
    float       master_gain_lin  = 1.0f;
    float       cull_radius_m    = 0.0f;
    bool        has_listener     = false;
    float       listener_pos[3]  = {0.0f, 1.6f, 6.0f};
    uint32_t    ring_capacity    = 16384u;
    bool        drain_ring       = true;
};

struct WhyIgnoredCliOptions {
    std::string game_so;
    std::string tape_path;
    std::string config_path;
    std::string data_pack_path;
    uint64_t    seed           = 20261227ULL;
    bool        has_tick       = false;
    uint64_t    tick           = 0;
    bool        has_command_id = false;
    uint32_t    command_id     = 0;
    std::string key_name;      // Optional physical key probe (e.g. "Space", "K")
    bool        has_mouse      = false;
    float       mouse_x        = 0.0f;
    float       mouse_y        = 0.0f;
    std::string mouse_button   = "MouseLeft";
    uint32_t    speed_num          = 1u;
    uint32_t    speed_den          = 1u;
    bool        has_explicit_speed = false;
    bool        unfocused      = false;
    bool        ime_active     = false;
    bool        has_ui_rect    = false;
    uint32_t    ui_widget_id   = 0u;
    float       ui_rect[4]     = {0.0f, 0.0f, 0.0f, 0.0f}; // x, y, w, h
    bool        ui_focused     = false;
};

// Executes deterministic Why-Silent diagnosis and emits single-line `reify.why_silent/1` JSON on stdout.
int runWhySilentCli(const WhySilentCliOptions& opts);

// Executes deterministic Why-Ignored diagnosis and emits single-line `reify.why_ignored/1` JSON on stdout.
int runWhyIgnoredCli(const WhyIgnoredCliOptions& opts);

// Parses `reify inspect --why-silent <spec>` shorthand: "<tick>", "<tick>:<cause_id>", "cause:<id>", "cue:<id>".
void parseWhySilentSpec(const std::string& spec, WhySilentCliOptions& opts);

// Parses `reify inspect --why-ignored <spec>` shorthand: "<tick>", "<tick>:<command_id>", "<tick>:<key_name>".
void parseWhyIgnoredSpec(const std::string& spec, WhyIgnoredCliOptions& opts);

// Parses "<num>/<den>" speed string into speed_num/speed_den.
bool parseSpeedPair(const std::string& s, uint32_t& outNum, uint32_t& outDen);

// Parses "<x>,<y>,<z>" float triple.
bool parseVec3Arg(const std::string& s, float out[3]);

// Parses "<widget_id>,<x>,<y>,<w>,<h>" UI hitbox rect.
bool parseUiRectArg(const std::string& s, uint32_t& outId, float outRect[4]);

} // namespace ae::verify
