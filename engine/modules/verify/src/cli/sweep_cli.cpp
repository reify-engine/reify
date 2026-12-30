// engine/modules/verify/src/cli/sweep_cli.cpp
// Wave 3 C16: Self-registering `reify sweep` CLI subcommand (`reify.sweep/1`).
// Supports `reify.sweep_spec/1` JSON (explicit candidates or declarative Cartesian grid) and CLI `--grid` options.
// Guarantees 0% aesthetic scoring ("visual_quality": "not_measured") and 0-bit deterministic JSON + PNG output.

#include "ae/verify/sweep_cli.hpp"
#include "ae/verify/cli_registry.hpp"
#include "ae/verify/scene_manifest.hpp"
#include "ae/verify/scene_manifest_gfx.hpp"
#include "ae/abi_v3.h"
#include "ae/core/canonical_timeline.hpp"
#include "ae/core/det_math.hpp"
#include "ae/json.hpp"
#include "ae/plugin_loader.hpp"
#include "ae/verify.hpp"

#if defined(AE_CLI_HAS_GFX_INSPECT)
#include "ae/gfx/sweep_renderer.hpp"
#include "ae/gfx/t1_renderer.hpp"
#include "ae/gfx/t1_rhi.hpp"
#endif

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <map>
#include <set>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

#if defined(__linux__)
#include <unistd.h>
#endif

namespace ae::verify {

namespace {
namespace fs = std::filesystem;

#if defined(AE_CLI_HAS_GFX_INSPECT)
constexpr float kDegToRadF = 3.14159265358979323846f / 180.0f;

std::vector<uint8_t> readOptionalBytes(const std::string& path) {
    if (path.empty()) return {};
    std::ifstream f(path, std::ios::binary | std::ios::ate);
    if (!f) throw std::runtime_error("sweep: cannot open file: " + path);
    const std::streamsize sz = f.tellg();
    if (sz < 0) throw std::runtime_error("sweep: cannot stat file: " + path);
    std::vector<uint8_t> out(static_cast<size_t>(sz));
    f.seekg(0, std::ios::beg);
    if (sz > 0 && !f.read(reinterpret_cast<char*>(out.data()), sz)) {
        throw std::runtime_error("sweep: failed reading file: " + path);
    }
    return out;
}
#endif

uint64_t parseU64(const std::string& s, const char* label) {
    if (s.empty()) throw std::runtime_error(std::string("sweep: empty integer for ") + label);
    char* end = nullptr;
    const unsigned long long v = std::strtoull(s.c_str(), &end, 0);
    if (!end || *end != '\0') throw std::runtime_error(std::string("sweep: invalid integer for ") + label + ": " + s);
    return static_cast<uint64_t>(v);
}

#if defined(AE_CLI_HAS_GFX_INSPECT)
fs::path resolveExePath(const std::string& argv0) {
    std::error_code ec;
#if defined(__linux__)
    char buf[4096];
    const ssize_t n = ::readlink("/proc/self/exe", buf, sizeof(buf) - 1u);
    if (n > 0) {
        buf[n] = '\0';
        return fs::path(buf);
    }
#endif
    if (!argv0.empty()) {
        fs::path p = fs::weakly_canonical(fs::path(argv0), ec);
        if (!ec && !p.empty()) return p;
    }
    return fs::current_path(ec) / "reify";
}

std::string resolveSpvDir(const std::string& explicitDir, const std::string& argv0) {
    std::error_code ec;
    if (!explicitDir.empty() && fs::exists(fs::path(explicitDir) / "t1_shade_sweep.comp.spv", ec)) {
        return explicitDir;
    }
    if (const char* envDir = std::getenv("REIFY_SHADER_SPV_DIR");
        envDir && envDir[0] != '\0' && fs::exists(fs::path(envDir) / "t1_shade_sweep.comp.spv", ec)) {
        return std::string(envDir);
    }
    const fs::path exeDir = resolveExePath(argv0).parent_path();
    const std::vector<fs::path> candidates = {
        exeDir / ".." / "share" / "reify" / "shaders" / "gfx" / "spv",
        exeDir / ".." / "_ae_modules" / "gfx" / "spv",
        exeDir / ".." / "engine" / "modules" / "gfx" / "spv",
        exeDir / "share" / "reify" / "shaders" / "gfx" / "spv",
        exeDir / "spv"
    };
    for (const auto& c : candidates) {
        if (fs::exists(c / "t1_shade_sweep.comp.spv", ec)) {
            return fs::weakly_canonical(c, ec).string();
        }
    }
#ifdef AE_SHADER_SPV_DIR
    return std::string(AE_SHADER_SPV_DIR);
#else
    return explicitDir;
#endif
}

bool readVec3Json(const Json& obj, const char* key, float out[3]) {
    if (!obj.has(key)) return false;
    if (!obj.at(key).isArray()) {
        throw std::runtime_error(std::string("sweep: candidate field '") + key + "' must be a 3-element array");
    }
    const auto& arr = obj.at(key).asArray();
    if (arr.size() != 3u) {
        throw std::runtime_error(std::string("sweep: candidate field '") + key +
                                 "' must have exactly 3 elements, got " + std::to_string(arr.size()));
    }
    for (size_t i = 0u; i < 3u; ++i) {
        if (!arr[i].isNumber()) {
            throw std::runtime_error(std::string("sweep: candidate field '") + key + "' elements must be numeric");
        }
        const double d = arr[i].asDouble();
        if (!std::isfinite(d)) {
            throw std::runtime_error(std::string("sweep: candidate field '") + key + "' elements must be finite");
        }
        out[i] = static_cast<float>(d);
    }
    return true;
}

double readFiniteDouble(const Json& obj, const char* key) {
    if (!obj.at(key).isNumber()) {
        throw std::runtime_error(std::string("sweep: candidate field '") + key + "' must be numeric");
    }
    const double d = obj.at(key).asDouble();
    if (!std::isfinite(d)) {
        throw std::runtime_error(std::string("sweep: candidate field '") + key + "' must be finite");
    }
    return d;
}

double round4(double v) noexcept {
    if (!std::isfinite(v)) return 0.0;
    const double s = v * 10000.0;
    const double r = (s >= 0.0) ? std::floor(s + 0.5) : std::ceil(s - 0.5);
    const double o = r / 10000.0;
    return (o == 0.0) ? 0.0 : o;
}

// Parse `--grid key=min:max:steps` or `--grid key=v0,v1,v2,...` into (key, values)
void parseGridArg(const std::string& expr, std::string& out_key, std::vector<Json>& out_vals) {
    const size_t eq = expr.find('=');
    if (eq == std::string::npos || eq == 0u || eq + 1u >= expr.size()) {
        throw std::runtime_error("sweep: invalid --grid expression (expected key=min:max:steps or key=v1,v2,...): " + expr);
    }
    out_key = expr.substr(0u, eq);
    const std::string rhs = expr.substr(eq + 1u);
    out_vals.clear();
    if (rhs.find(',') != std::string::npos) {
        size_t pos = 0u;
        while (pos <= rhs.size()) {
            size_t comma = rhs.find(',', pos);
            const std::string tok = (comma == std::string::npos) ? rhs.substr(pos) : rhs.substr(pos, comma - pos);
            if (!tok.empty()) {
                out_vals.push_back(Json(round4(std::stod(tok))));
            }
            if (comma == std::string::npos) break;
            pos = comma + 1u;
        }
    } else {
        const size_t c1 = rhs.find(':');
        const size_t c2 = (c1 == std::string::npos) ? std::string::npos : rhs.find(':', c1 + 1u);
        if (c1 == std::string::npos || c2 == std::string::npos) {
            out_vals.push_back(Json(round4(std::stod(rhs))));
        } else {
            const double vmin  = std::stod(rhs.substr(0u, c1));
            const double vmax  = std::stod(rhs.substr(c1 + 1u, c2 - c1 - 1u));
            const uint32_t cnt = static_cast<uint32_t>(std::stoul(rhs.substr(c2 + 1u)));
            if (cnt == 0u) throw std::runtime_error("sweep: --grid steps must be >= 1");
            for (uint32_t i = 0u; i < cnt; ++i) {
                const double t = (cnt == 1u) ? 0.0 : (static_cast<double>(i) / static_cast<double>(cnt - 1u));
                out_vals.push_back(Json(round4(vmin + (vmax - vmin) * t)));
            }
        }
    }
    if (out_vals.empty()) throw std::runtime_error("sweep: empty --grid values for " + out_key);
}

std::vector<Json> expandCartesianGrid(const std::vector<std::pair<std::string, std::vector<Json>>>& axes) {
    std::vector<Json> combos;
    combos.push_back(Json::object());
    for (const auto& [key, vals] : axes) {
        std::vector<Json> next;
        next.reserve(combos.size() * vals.size());
        for (const auto& base : combos) {
            for (const auto& v : vals) {
                Json c = base;
                c[key] = v;
                next.push_back(std::move(c));
            }
        }
        combos = std::move(next);
    }
    return combos;
}

ae::gfx::SweepCandidateSpec buildCandidateFromJson(const Json& obj,
                                                   const AeFrameCameraV3& base_cam,
                                                   uint32_t idx) {
    if (!obj.isObject()) {
        throw std::runtime_error("sweep: candidate[" + std::to_string(idx) + "] must be a JSON object");
    }
    static const std::set<std::string> kAllowedKeys = {
        "id",
        "sun_color", "sun_intensity", "exposure", "fog_density", "fog_color",
        "ambient_ground", "ambient_sky", "ambient_intensity",
        "sky_horizon", "sky_zenith", "sscs_strength", "csm_enabled", "sscs_enabled",
        "roughness_override", "roughness", "roughness_scale",
        "metallic_override", "metallic", "metallic_scale",
        "base_color_tint", "base_color_override", "shade_mode",
        "camera_yaw_deg", "camera_pitch_deg", "camera_distance_scale", "camera_fov_deg",
        "camera_position", "camera_target", "ortho_half_height",
        "sun_dir", "sun_azimuth_deg", "sun_elevation_deg",
        "tick", "anim_phase"
    };
    for (const auto& [k, _] : obj.asObject()) {
        if (kAllowedKeys.count(k) == 0u) {
            throw std::runtime_error("sweep: unknown candidate key '" + k + "' at candidate[" + std::to_string(idx) + "]");
        }
    }

    ae::gfx::SweepCandidateSpec cs{};
    if (obj.has("id")) {
        if (!obj.at("id").isString()) {
            throw std::runtime_error("sweep: candidate 'id' must be a string");
        }
        cs.id = obj.at("id").asString();
    } else {
        char buf[16];
        std::snprintf(buf, sizeof(buf), "#%02u", idx);
        cs.id = buf;
    }

    // Fast-Path lighting / exposure / fog / ambient / PBR material overrides
    if (readVec3Json(obj, "sun_color", cs.sun_color)) cs.has_sun_color = true;
    if (obj.has("sun_intensity")) { cs.has_sun_intensity = true; cs.sun_intensity = static_cast<float>(readFiniteDouble(obj, "sun_intensity")); }
    if (obj.has("exposure"))      { cs.has_exposure      = true; cs.exposure      = static_cast<float>(readFiniteDouble(obj, "exposure")); }
    if (obj.has("fog_density"))   { cs.has_fog_density   = true; cs.fog_density   = static_cast<float>(readFiniteDouble(obj, "fog_density")); }
    if (readVec3Json(obj, "fog_color", cs.fog_color)) cs.has_fog_color = true;
    if (readVec3Json(obj, "ambient_ground", cs.ambient_ground)) cs.has_ambient_ground = true;
    if (readVec3Json(obj, "ambient_sky", cs.ambient_sky)) cs.has_ambient_sky = true;
    if (obj.has("ambient_intensity")) { cs.has_ambient_intensity = true; cs.ambient_intensity = static_cast<float>(readFiniteDouble(obj, "ambient_intensity")); }
    if (readVec3Json(obj, "sky_horizon", cs.sky_horizon)) cs.has_sky_horizon = true;
    if (readVec3Json(obj, "sky_zenith", cs.sky_zenith)) cs.has_sky_zenith = true;
    if (obj.has("sscs_strength")) { cs.has_sscs_strength = true; cs.sscs_strength = static_cast<float>(readFiniteDouble(obj, "sscs_strength")); }
    if (obj.has("csm_enabled"))   {
        if (!obj.at("csm_enabled").isBool()) throw std::runtime_error("sweep: csm_enabled must be boolean");
        cs.has_csm_enabled = true; cs.csm_enabled = obj.at("csm_enabled").asBool();
    }
    if (obj.has("sscs_enabled"))  {
        if (!obj.at("sscs_enabled").isBool()) throw std::runtime_error("sweep: sscs_enabled must be boolean");
        cs.has_sscs_enabled = true; cs.sscs_enabled = obj.at("sscs_enabled").asBool();
    }

    if (obj.has("roughness_override") || obj.has("roughness")) {
        const char* k = obj.has("roughness_override") ? "roughness_override" : "roughness";
        cs.has_roughness_override = true;
        cs.roughness_override = static_cast<float>(readFiniteDouble(obj, k));
    }
    if (obj.has("roughness_scale")) cs.roughness_scale = static_cast<float>(readFiniteDouble(obj, "roughness_scale"));
    if (obj.has("metallic_override") || obj.has("metallic")) {
        const char* k = obj.has("metallic_override") ? "metallic_override" : "metallic";
        cs.has_metallic_override = true;
        cs.metallic_override = static_cast<float>(readFiniteDouble(obj, k));
    }
    if (obj.has("metallic_scale")) cs.metallic_scale = static_cast<float>(readFiniteDouble(obj, "metallic_scale"));
    if (readVec3Json(obj, "base_color_tint", cs.base_color_tint)) cs.has_base_color_tint = true;
    if (readVec3Json(obj, "base_color_override", cs.base_color_override)) cs.has_base_color_override = true;

    if (obj.has("shade_mode")) {
        if (obj.at("shade_mode").isString()) {
            const std::string sm = obj.at("shade_mode").asString();
            if (sm == "pbr")             cs.shade_mode = ae::gfx::T1_SHADE_MODE_PBR;
            else if (sm == "clay")       cs.shade_mode = ae::gfx::T1_SHADE_MODE_CLAY;
            else if (sm == "silhouette") cs.shade_mode = ae::gfx::T1_SHADE_MODE_SILHOUETTE;
            else if (sm == "split")      cs.shade_mode = ae::gfx::T1_SHADE_MODE_SILHOUETTE_CLAY_SPLIT;
            else throw std::runtime_error("sweep: invalid shade_mode '" + sm +
                                          "' (expected pbr|clay|silhouette|split)");
        } else if (obj.at("shade_mode").isInt()) {
            const int64_t smi = obj.at("shade_mode").asInt();
            if (smi < 0 || smi > 3) {
                throw std::runtime_error("sweep: shade_mode integer out of range [0..3]: " + std::to_string(smi));
            }
            cs.shade_mode = static_cast<uint32_t>(smi);
        } else {
            throw std::runtime_error("sweep: shade_mode must be string or integer in [0..3]");
        }
    }

    // Full-Path triggers: camera orbit / position / target / FOV / ortho / sun_dir / tick / anim_phase
    const bool has_cam_orbit = obj.has("camera_yaw_deg") || obj.has("camera_pitch_deg") ||
                               obj.has("camera_distance_scale") || obj.has("camera_fov_deg") ||
                               obj.has("camera_position") || obj.has("camera_target");
    if (has_cam_orbit) {
        AeFrameCameraV3 cam = base_cam;
        float pos[3] = {cam.position[0], cam.position[1], cam.position[2]};
        float tgt[3] = {cam.target[0],   cam.target[1],   cam.target[2]};
        (void)readVec3Json(obj, "camera_target", tgt);
        if (!readVec3Json(obj, "camera_position", pos)) {
            const float dx = pos[0] - tgt[0];
            const float dy = pos[1] - tgt[1];
            const float dz = pos[2] - tgt[2];
            const float base_dist = std::max(ae::core::det_sqrt(dx * dx + dy * dy + dz * dz), 0.1f);
            const float base_yaw  = ae::core::det_atan2(dx, dz);
            const float horiz     = std::max(ae::core::det_sqrt(dx * dx + dz * dz), 1e-4f);
            const float base_pit  = ae::core::det_atan2(dy, horiz);

            const float dyaw = obj.has("camera_yaw_deg")   ? (static_cast<float>(readFiniteDouble(obj, "camera_yaw_deg")) * kDegToRadF) : 0.0f;
            const float dpit = obj.has("camera_pitch_deg") ? (static_cast<float>(readFiniteDouble(obj, "camera_pitch_deg")) * kDegToRadF) : 0.0f;
            float dsc = 1.0f;
            if (obj.has("camera_distance_scale")) {
                dsc = static_cast<float>(readFiniteDouble(obj, "camera_distance_scale"));
                if (dsc < 0.15f) {
                    throw std::runtime_error("sweep: camera_distance_scale must be >= 0.15, got " +
                                             std::to_string(dsc));
                }
            }
            const float dist = base_dist * dsc;
            const float yaw  = base_yaw + dyaw;
            const float pit  = base_pit + dpit;
            if (pit < -1.42f || pit > 1.42f) {
                throw std::runtime_error("sweep: effective camera pitch (" + std::to_string(pit) +
                                         " rad) outside supported range [-1.42, 1.42] rad");
            }
            const float cp   = ae::core::det_cos(pit);
            pos[0] = tgt[0] + dist * cp * ae::core::det_sin(yaw);
            pos[1] = tgt[1] + dist * ae::core::det_sin(pit);
            pos[2] = tgt[2] + dist * cp * ae::core::det_cos(yaw);
        }
        cam.position[0] = pos[0]; cam.position[1] = pos[1]; cam.position[2] = pos[2];
        cam.target[0]   = tgt[0]; cam.target[1]   = tgt[1]; cam.target[2]   = tgt[2];
        if (obj.has("camera_fov_deg")) {
            const float fov = static_cast<float>(readFiniteDouble(obj, "camera_fov_deg"));
            if (fov < 10.0f || fov > 130.0f) {
                throw std::runtime_error("sweep: camera_fov_deg must be in [10, 130], got " +
                                         std::to_string(fov));
            }
            cam.fov_y_deg = fov;
        }
        cs.has_camera_override = true;
        cs.camera_override     = cam;
    }

    if (obj.has("ortho_half_height")) {
        const float oh = static_cast<float>(readFiniteDouble(obj, "ortho_half_height"));
        if (oh < 0.1f) {
            throw std::runtime_error("sweep: ortho_half_height must be >= 0.1, got " + std::to_string(oh));
        }
        cs.has_projection_override = true;
        cs.projection_override.is_ortho = true;
        cs.projection_override.ortho_half_height = oh;
    }

    if (readVec3Json(obj, "sun_dir", cs.sun_dir)) {
        cs.has_sun_dir = true;
    } else if (obj.has("sun_azimuth_deg") || obj.has("sun_elevation_deg")) {
        const float az = (obj.has("sun_azimuth_deg")   ? static_cast<float>(readFiniteDouble(obj, "sun_azimuth_deg"))   : 45.0f) * kDegToRadF;
        const float el = (obj.has("sun_elevation_deg") ? static_cast<float>(readFiniteDouble(obj, "sun_elevation_deg")) : 42.0f) * kDegToRadF;
        const float ce = ae::core::det_cos(el);
        cs.sun_dir[0]  = ce * ae::core::det_sin(az);
        cs.sun_dir[1]  = ae::core::det_sin(el);
        cs.sun_dir[2]  = ce * ae::core::det_cos(az);
        cs.has_sun_dir = true;
    }

    if (obj.has("tick")) {
        if (!obj.at("tick").isInt() || obj.at("tick").asInt() < 0) {
            throw std::runtime_error("sweep: candidate 'tick' must be a non-negative integer");
        }
        cs.has_tick = true;
        cs.tick     = static_cast<uint64_t>(obj.at("tick").asInt());
    }
    if (obj.has("anim_phase")) {
        cs.has_anim_phase = true;
        cs.anim_phase     = static_cast<float>(readFiniteDouble(obj, "anim_phase"));
    }

    Json cleanParams = obj;
    cleanParams.asObject().erase("id");
    cs.params_json_raw = cleanParams.dump(0);
    return cs;
}
#endif // AE_CLI_HAS_GFX_INSPECT

int handleSweepCommand(const CliCommandContext& ctx) {
    std::vector<std::string> args;
    for (int i = 2; i < ctx.argc; ++i) {
        if (ctx.argv && ctx.argv[i]) args.emplace_back(ctx.argv[i]);
    }
    SweepCliOptions opts{};
    opts.argv0 = ctx.argv0;
    for (size_t i = 0u; i < args.size(); ++i) {
        const std::string& a = args[i];
        auto needVal = [&](const char* flag) -> std::string {
            if (i + 1u >= args.size()) {
                throw std::runtime_error(std::string("sweep: missing value for ") + flag);
            }
            return args[++i];
        };
        if (a == "--game")           opts.game_so        = needVal("--game");
        else if (a == "--assets")    opts.assets_path    = needVal("--assets");
        else if (a == "--spec")      opts.spec_path      = needVal("--spec");
        else if (a == "--grid")      opts.grid_specs.push_back(needVal("--grid"));
        else if (a == "--tape")      opts.tape_path      = needVal("--tape");
        else if (a == "--config")    opts.config_path    = needVal("--config");
        else if (a == "--data-pack") opts.data_pack_path = needVal("--data-pack");
        else if (a == "--tier")      opts.tier           = needVal("--tier");
        else if (a == "--path")      { opts.path_mode = needVal("--path"); opts.has_explicit_path_mode = true; }
        else if (a == "--tick")      opts.tick           = parseU64(needVal("--tick"), "--tick");
        else if (a == "--seed")      opts.seed           = parseU64(needVal("--seed"), "--seed");
        else if (a == "--atlas-size") {
            const uint32_t s = static_cast<uint32_t>(parseU64(needVal("--atlas-size"), "--atlas-size"));
            opts.atlas_width = s; opts.atlas_height = s;
            opts.has_explicit_atlas_w = true; opts.has_explicit_atlas_h = true;
        }
        else if (a == "--atlas-width")  { opts.atlas_width  = static_cast<uint32_t>(parseU64(needVal("--atlas-width"), "--atlas-width")); opts.has_explicit_atlas_w = true; }
        else if (a == "--atlas-height") { opts.atlas_height = static_cast<uint32_t>(parseU64(needVal("--atlas-height"), "--atlas-height")); opts.has_explicit_atlas_h = true; }
        else if (a == "--cols")         { opts.cols         = static_cast<uint32_t>(parseU64(needVal("--cols"), "--cols")); opts.has_explicit_cols = true; }
        else if (a == "--rows")         { opts.rows         = static_cast<uint32_t>(parseU64(needVal("--rows"), "--rows")); opts.has_explicit_rows = true; }
        else if (a == "--csm-res")      opts.csm_resolution = static_cast<uint32_t>(parseU64(needVal("--csm-res"), "--csm-res"));
        else if (a == "--out")          opts.out_json_path  = needVal("--out");
        else if (a == "--sheet-out")    opts.sheet_png_path = needVal("--sheet-out");
        else if (a == "--timing-out")   opts.timing_out_path= needVal("--timing-out");
        else if (a == "--shader-dir")   opts.shader_dir     = needVal("--shader-dir");
        else if (a == "--font")         opts.font_path      = needVal("--font");
        else if (a == "--no-labels")    { opts.draw_labels = false; opts.has_explicit_draw_labels = true; }
        else if (a == "--reverse")      opts.reverse_order  = true;
        else if (a == "--validate")     opts.validate       = true;
        else if (a == "-h" || a == "--help") {
            std::cout << "Usage: reify sweep [--game <lib.so>] [--assets <scene_manifest.json>] "
                         "[--spec <sweep_spec.json> | --grid key=min:max:steps ...] "
                         "[--tier T1|T2|T3] [--path auto|fast|full] [--tick N] [--seed S] "
                         "[--atlas-size 2048] [--sheet-out <sheet.png>] [--out <report.json>] "
                         "[--timing-out <timing.json>] [--reverse] [--no-labels] [--validate]\n";
            return 0;
        } else {
            throw std::runtime_error("sweep: unknown argument: " + a);
        }
    }
    return runSweepCli(opts);
}

const CliCommandRegistrar kRegSweep(
    "sweep",
    "Single-pass 16..64 candidate parallel GPU variant explorer (reify.sweep/1)",
    "reify sweep [--game <lib.so>] --assets <manifest.json> --spec <spec.json> --sheet-out <sheet.png>",
    handleSweepCommand);

#if defined(AE_CLI_HAS_GFX_INSPECT)
void registerFallbackUnitCube(ae::gfx::T1Renderer& renderer, uint32_t max_mesh_id) {
    struct F { float n[3]; float p[4][3]; };
    static constexpr F kFaces[6] = {
        {{ 0, 0, 1}, {{-0.5f,-0.5f, 0.5f},{ 0.5f,-0.5f, 0.5f},{ 0.5f, 0.5f, 0.5f},{-0.5f, 0.5f, 0.5f}}},
        {{ 0, 0,-1}, {{ 0.5f,-0.5f,-0.5f},{-0.5f,-0.5f,-0.5f},{-0.5f, 0.5f,-0.5f},{ 0.5f, 0.5f,-0.5f}}},
        {{ 1, 0, 0}, {{ 0.5f,-0.5f, 0.5f},{ 0.5f,-0.5f,-0.5f},{ 0.5f, 0.5f,-0.5f},{ 0.5f, 0.5f, 0.5f}}},
        {{-1, 0, 0}, {{-0.5f,-0.5f,-0.5f},{-0.5f,-0.5f, 0.5f},{-0.5f, 0.5f, 0.5f},{-0.5f, 0.5f,-0.5f}}},
        {{ 0, 1, 0}, {{-0.5f, 0.5f, 0.5f},{ 0.5f, 0.5f, 0.5f},{ 0.5f, 0.5f,-0.5f},{-0.5f, 0.5f,-0.5f}}},
        {{ 0,-1, 0}, {{-0.5f,-0.5f,-0.5f},{ 0.5f,-0.5f,-0.5f},{ 0.5f,-0.5f, 0.5f},{-0.5f,-0.5f, 0.5f}}},
    };
    std::vector<ae::gfx::ReifyVertex> verts;
    std::vector<uint32_t> idxs;
    for (int f = 0; f < 6; ++f) {
        const uint32_t base = static_cast<uint32_t>(verts.size());
        for (int k = 0; k < 4; ++k) {
            ae::gfx::ReifyVertex v{};
            v.pos[0] = kFaces[f].p[k][0]; v.pos[1] = kFaces[f].p[k][1]; v.pos[2] = kFaces[f].p[k][2];
            v.norm[0] = kFaces[f].n[0];   v.norm[1] = kFaces[f].n[1];   v.norm[2] = kFaces[f].n[2];
            v.u = (k == 1 || k == 2) ? 1.0f : 0.0f;
            v.v = (k >= 2) ? 1.0f : 0.0f;
            verts.push_back(v);
        }
        idxs.insert(idxs.end(), {base, base + 1u, base + 2u, base, base + 2u, base + 3u});
    }
    ae::gfx::T1PbrMaterial mat{};
    mat.base_color_factor[0] = 0.65f; mat.base_color_factor[1] = 0.65f; mat.base_color_factor[2] = 0.68f;
    mat.pbr_factors[0] = 0.05f; mat.pbr_factors[1] = 0.55f;
    (void)renderer.register_material(mat);
    for (uint32_t mid = 0u; mid <= max_mesh_id; ++mid) {
        (void)renderer.register_static_mesh(verts.data(), static_cast<uint32_t>(verts.size()),
                                            idxs.data(), static_cast<uint32_t>(idxs.size()));
    }
}
#endif // AE_CLI_HAS_GFX_INSPECT

} // namespace

int runSweepCli(const SweepCliOptions& opts) {
#if !defined(AE_CLI_HAS_GFX_INSPECT)
    (void)opts;
    Json err = Json::object();
    err["schema"]         = "reify.sweep/1";
    err["protocol"]       = "reify.sweep/1";
    err["ok"]             = false;
    err["visual_quality"] = "not_measured";
    err["error_code"]     = "GFX_SWEEP_UNAVAILABLE";
    std::cout << err.dump(2) << "\n";
    return 2;
#else
    if (opts.game_so.empty() && opts.assets_path.empty()) {
        throw std::runtime_error("sweep requires --game <lib.so> and/or --assets <scene_manifest.json>");
    }
    if (!opts.tape_path.empty() && opts.game_so.empty()) {
        throw std::runtime_error("sweep: --tape requires --game <lib.so>");
    }
    if (opts.tier != "T1" && opts.tier != "T2" && opts.tier != "T3") {
        throw std::runtime_error("sweep: invalid --tier (expected T1|T2|T3): " + opts.tier);
    }

    // 1. Parse candidate JSON array from --spec and/or --grid
    uint32_t atlas_w    = opts.atlas_width;
    uint32_t atlas_h    = opts.atlas_height;
    uint32_t cols       = opts.cols;
    uint32_t rows       = opts.rows;
    bool draw_labels    = opts.draw_labels;
    std::string pmode_s = opts.path_mode;
    std::vector<Json> cand_jsons;
    bool explicit_experiment = false;

    if (!opts.spec_path.empty()) {
        const Json spec = Json::parseFile(opts.spec_path);
        if (!spec.isObject()) throw std::runtime_error("sweep: --spec root must be a JSON object");
        if (spec.has("schema") && spec.at("schema").asString() != "reify.sweep_spec/1") {
            throw std::runtime_error("sweep: unsupported spec schema: " + spec.at("schema").asString());
        }
        if (spec.has("atlas_width")  && !opts.has_explicit_atlas_w) atlas_w = static_cast<uint32_t>(spec.at("atlas_width").asInt());
        if (spec.has("atlas_height") && !opts.has_explicit_atlas_h) atlas_h = static_cast<uint32_t>(spec.at("atlas_height").asInt());
        if (spec.has("cols")         && !opts.has_explicit_cols)    cols    = static_cast<uint32_t>(spec.at("cols").asInt());
        if (spec.has("rows")         && !opts.has_explicit_rows)    rows    = static_cast<uint32_t>(spec.at("rows").asInt());
        if (spec.has("draw_labels")  && !opts.has_explicit_draw_labels && opts.draw_labels) {
            draw_labels = spec.at("draw_labels").asBool();
        }
        if (spec.has("path") && !opts.has_explicit_path_mode && opts.path_mode == "auto") {
            if (!spec.at("path").isString()) throw std::runtime_error("sweep: spec 'path' must be a string");
            pmode_s = spec.at("path").asString();
        }

        if (spec.has("candidates")) {
            if (!spec.at("candidates").isArray()) {
                throw std::runtime_error("sweep: spec 'candidates' must be an array");
            }
            explicit_experiment = true;
            for (const auto& item : spec.at("candidates").asArray()) {
                cand_jsons.push_back(item);
            }
        } else if (spec.has("grid")) {
            if (!spec.at("grid").isObject()) {
                throw std::runtime_error("sweep: spec 'grid' must be an object");
            }
            explicit_experiment = true;
            std::vector<std::pair<std::string, std::vector<Json>>> axes;
            for (const auto& [k, v] : spec.at("grid").asObject()) {
                if (!v.isArray() || v.asArray().empty()) {
                    throw std::runtime_error("sweep: spec grid axis must be non-empty array: " + k);
                }
                axes.emplace_back(k, v.asArray());
            }
            if (!axes.empty()) {
                cand_jsons = expandCartesianGrid(axes);
            }
        }
    }

    if (!opts.grid_specs.empty()) {
        explicit_experiment = true;
        std::vector<std::pair<std::string, std::vector<Json>>> axes;
        for (const auto& g : opts.grid_specs) {
            std::string k;
            std::vector<Json> vals;
            parseGridArg(g, k, vals);
            axes.emplace_back(std::move(k), std::move(vals));
        }
        cand_jsons = expandCartesianGrid(axes);
    }

    if (pmode_s != "auto" && pmode_s != "fast" && pmode_s != "full") {
        throw std::runtime_error("sweep: invalid path mode '" + pmode_s + "' (expected auto|fast|full)");
    }

    if (cand_jsons.empty()) {
        if (explicit_experiment) {
            throw std::runtime_error("sweep: supplied experiment produced 0 candidates");
        }
        // Default 16-candidate exposure x sun_intensity grid only when no experiment was supplied
        std::vector<std::pair<std::string, std::vector<Json>>> axes = {
            {"exposure",      {Json(0.75), Json(1.0), Json(1.25), Json(1.55)}},
            {"sun_intensity", {Json(1.8),  Json(2.6), Json(3.4),  Json(4.2)}}
        };
        cand_jsons = expandCartesianGrid(axes);
    }
    if (opts.reverse_order) {
        std::reverse(cand_jsons.begin(), cand_jsons.end());
    }

    const ae::gfx::QualityTier qtier =
        (opts.tier == "T3") ? ae::gfx::QualityTier::T3 :
        (opts.tier == "T2") ? ae::gfx::QualityTier::T2 : ae::gfx::QualityTier::T1;
    const uint32_t max_cands = (qtier == ae::gfx::QualityTier::T3) ? ae::gfx::kSweepMaxCandidatesT3 : ae::gfx::kSweepMaxCandidatesT1T2;
    if (cand_jsons.size() > max_cands) {
        throw std::runtime_error("sweep: candidate count " + std::to_string(cand_jsons.size()) +
                                 " exceeds tier limit " + std::to_string(max_cands));
    }

    if (cols == 0u && rows == 0u) {
        if (cand_jsons.size() <= 16u) { cols = 4u; rows = 4u; }
        else                          { cols = 8u; rows = 8u; }
    } else if (cols == 0u) {
        cols = std::max<uint32_t>(1u, static_cast<uint32_t>((cand_jsons.size() + rows - 1u) / rows));
    } else if (rows == 0u) {
        rows = std::max<uint32_t>(1u, static_cast<uint32_t>((cand_jsons.size() + cols - 1u) / cols));
    }
    if (static_cast<uint64_t>(cols) * static_cast<uint64_t>(rows) < cand_jsons.size()) {
        throw std::runtime_error("sweep: grid capacity (" + std::to_string(cols) + "x" +
                                 std::to_string(rows) + ") is smaller than candidate count (" +
                                 std::to_string(cand_jsons.size()) + ")");
    }
    if (atlas_w < cols || atlas_h < rows) {
        throw std::runtime_error("sweep: atlas dimensions too small for requested grid");
    }
    const uint32_t tile_w = atlas_w / cols;
    const uint32_t tile_h = atlas_h / rows;

    // 2. Init Vulkan device & tile-sized T1Renderer + atlas-sized SweepRenderer
    ae::gfx::T1VulkanDevice vkDev;
    ae::gfx::T1DeviceConfig dcfg{};
    dcfg.enable_validation  = opts.validate;
    dcfg.enable_swapchain   = false;
    dcfg.enable_mesh_shader = (qtier >= ae::gfx::QualityTier::T2);
    dcfg.enable_ray_query   = (qtier >= ae::gfx::QualityTier::T3);
    std::string errStr;
    if (!vkDev.init(dcfg, errStr)) {
        throw std::runtime_error("sweep: Vulkan device init failed: " + errStr);
    }

    ae::gfx::T1Renderer renderer;
    ae::gfx::T1RendererConfig rcfg{};
    rcfg.width          = tile_w;
    rcfg.height         = tile_h;
    rcfg.max_tier       = qtier;
    rcfg.active_tier    = qtier;
    rcfg.csm_resolution = opts.csm_resolution;
    rcfg.enable_inspect = false;
    rcfg.shader_spv_dir = resolveSpvDir(opts.shader_dir, opts.argv0);
    if (!renderer.init(vkDev, rcfg, errStr)) {
        throw std::runtime_error("sweep: T1Renderer init failed: " + errStr);
    }

    // 3. Bind scene manifest or prepare fallback
    std::string asset_binding = "FALLBACK_UNIT_CUBE";
    SceneManifest manifest{};
    SceneManifestBindResult bindRes{};
    bool hasManifest = false;
    if (!opts.assets_path.empty()) {
        auto loadRes = loadSceneManifestFile(opts.assets_path);
        if (!loadRes.ok) {
            throw std::runtime_error("sweep: failed loading --assets manifest (" + loadRes.error_code + "): " + loadRes.error_message);
        }
        manifest = std::move(loadRes.manifest);
        bindRes = bindSceneManifestToT1Renderer(manifest, renderer, opts.font_path, {}, nullptr);
        if (!bindRes.ok) {
            throw std::runtime_error("sweep: manifest bind failed (" + bindRes.error_code + "): " + bindRes.error_message);
        }
        hasManifest   = true;
        asset_binding = "SCENE_MANIFEST";
    }

    // 4. Build base T1FrameRecorder (and optional per-tick raw & posed overrides if plugin + tick variation)
    ae::gfx::T1FrameRecorder baseRecRaw;
    baseRecRaw.reset(tile_w, tile_h);
    if (hasManifest && bindRes.atmosphere_applied) {
        baseRecRaw.set_atmosphere(bindRes.atmosphere);
    }
    ae::gfx::T1FrameRecorder baseRec;

    std::map<uint64_t, ae::gfx::T1FrameRecorder> tickRecordersRaw;
    std::map<uint64_t, ae::gfx::T1FrameRecorder> tickRecorders;
    std::map<uint64_t, std::vector<uint8_t>>     tickStates;
    std::map<uint64_t, std::vector<uint8_t>>     tickPrevStates;
    uint32_t tick_hz = 60u;
    SkinnedMeshSlotPool slotPool;
    ProbedRigPoseV1 probedRig{};
    GamePlugin plugin;
    bool hasPlugin = false;

    if (!opts.game_so.empty()) {
        const auto cfgBytes = readOptionalBytes(opts.config_path);
        const auto dpBytes  = readOptionalBytes(opts.data_pack_path);
        plugin.load(opts.game_so);
        hasPlugin = true;
        probedRig = probeRigPoseV1FromSymbol(plugin.lookupSymbol(AE_RIG_POSE_V1_SYMBOL));
        const AeGameV3* api     = plugin.v3Api();
        const AeGameSpecV3& spc = plugin.v3Spec();
        tick_hz = (spc.clock.tick_num > 0u && spc.clock.tick_den >= spc.clock.tick_num)
            ? (spc.clock.tick_den / spc.clock.tick_num)
            : 60u;

        std::set<uint64_t> neededTicks;
        neededTicks.insert(opts.tick);
        for (const auto& cj : cand_jsons) {
            if (cj.isObject() && cj.has("tick") && cj.at("tick").isInt() && cj.at("tick").asInt() >= 0) {
                neededTicks.insert(static_cast<uint64_t>(cj.at("tick").asInt()));
            }
        }
        const uint64_t maxTick = *neededTicks.rbegin();

        AlignedStateBuffer stateBuf(plugin.stateBytes(), plugin.stateAlign());
        AlignedStateBuffer prevBuf(plugin.stateBytes(), plugin.stateAlign());

        auto captureTick = [&](uint64_t t, const void* curState, const void* prvState) {
            ae::gfx::T1FrameRecorder r;
            r.reset(tile_w, tile_h);
            if (hasManifest && bindRes.atmosphere_applied) r.set_atmosphere(bindRes.atmosphere);
            AeFrameRecorderV3 tbl = r.make_v3_table();
            if (api->build_frame) {
                const int bfrc = api->build_frame(curState, prvState, 1.0, &tbl, &r);
                if (bfrc != AE_V3_OK) {
                    throw std::runtime_error("sweep: build_frame() failed at tick " + std::to_string(t) +
                                             " (rc=" + std::to_string(bfrc) + ")");
                }
            }
            tickRecordersRaw[t] = r;
            if (probedRig.present && curState && prvState && plugin.stateBytes() > 0u) {
                tickStates[t].assign(
                    static_cast<const uint8_t*>(curState),
                    static_cast<const uint8_t*>(curState) + plugin.stateBytes());
                tickPrevStates[t].assign(
                    static_cast<const uint8_t*>(prvState),
                    static_cast<const uint8_t*>(prvState) + plugin.stateBytes());
            }
            if (hasManifest || probedRig.present) {
                const auto rrep = applyUnifiedRigPosesToVulkanRecorder(
                    bindRes, renderer, slotPool, r,
                    probedRig.present ? &probedRig : nullptr,
                    curState, prvState, 1.0, t, tick_hz,
                    "", false, 0.0f, nullptr, false);
                if (!rrep.ok) {
                    throw std::runtime_error("sweep: rig pose apply failed at tick " +
                                             std::to_string(t) + ": " + rrep.error_message);
                }
            }
            tickRecorders[t] = std::move(r);
        };

        if (!opts.tape_path.empty()) {
            InputTapeV3Data tapeData{};
            readAnyInputTape(opts.tape_path, tapeData);
            if (maxTick > static_cast<uint64_t>(tapeData.header.tick_count)) {
                throw std::runtime_error("sweep: requested tick " + std::to_string(maxTick) +
                                         " exceeds tape tick_count " +
                                         std::to_string(tapeData.header.tick_count));
            }
            ae::core::CanonicalTapeViewV3 tv{};
            tv.header        = tapeData.header;
            tv.events        = tapeData.events.empty() ? nullptr : tapeData.events.data();
            tv.event_count   = tapeData.events.size();
            tv.payload_bytes = tapeData.payload_bytes.empty() ? nullptr : tapeData.payload_bytes.data();
            tv.payload_size  = tapeData.payload_bytes.size();
            tv.is_legacy_v1  = tapeData.is_legacy_v1;

            ae::core::CanonicalStepperOptionsV3 ro{};
            ro.header_opts.is_legacy_v1 = tapeData.is_legacy_v1;
            ro.header_opts.tape_label   = "sweep_tape";
            ro.validate_header          = true;
            ro.extract_step_events      = false;
            ro.synth_audio              = false;
            ro.has_tick_limit           = true;
            ro.tick_limit               = static_cast<uint32_t>(maxTick);
            ro.external_state           = stateBuf.data();
            ro.external_prev_state      = prevBuf.data();

            ae::core::CanonicalTapeStepperV3 stepper;
            if (const auto ierr = stepper.init(
                    api, spc, tv,
                    cfgBytes.empty() ? nullptr : cfgBytes.data(), cfgBytes.size(),
                    dpBytes.empty()  ? nullptr : dpBytes.data(),  dpBytes.size(),
                    ro); !ierr.ok) {
                throw std::runtime_error("sweep: " + ierr.formatted());
            }
            try {
                if (neededTicks.count(0u)) captureTick(0u, stepper.state(), stepper.prevState());
                for (uint64_t t = 0u; t < maxTick; ++t) {
                    ae::core::CanonicalStepOutputV3 stepOut{};
                    if (const auto serr = stepper.stepNextTick(stepOut); !serr.ok) {
                        throw std::runtime_error("sweep: " + serr.formatted());
                    }
                    if (!stepOut.advanced) {
                        throw std::runtime_error("sweep: tape halted while paused at tick " +
                                                 std::to_string(t) + " before requested tick " +
                                                 std::to_string(maxTick));
                    }
                    if (neededTicks.count(t + 1u)) captureTick(t + 1u, stepper.state(), stepper.prevState());
                }
                if (maxTick == static_cast<uint64_t>(tapeData.header.tick_count)) {
                    ae::core::CanonicalTrailingOutputV3 trailing{};
                    if (const auto terr = stepper.applyTrailingBoundary(&trailing); !terr.ok) {
                        throw std::runtime_error("sweep: " + terr.formatted());
                    }
                    if (!trailing.paused_cmd_results.empty() && neededTicks.count(maxTick)) {
                        captureTick(maxTick, stepper.state(), stepper.prevState());
                    }
                }
            } catch (...) {
                plugin.destroyV3(stateBuf.data());
                throw;
            }
            plugin.destroyV3(stateBuf.data());
        } else {
            uint64_t cfgH = 0, dpH = 0;
            const int rc = plugin.createV3(
                opts.seed,
                cfgBytes.empty() ? nullptr : cfgBytes.data(), static_cast<uint32_t>(cfgBytes.size()),
                dpBytes.empty()  ? nullptr : dpBytes.data(),  static_cast<uint32_t>(dpBytes.size()),
                stateBuf.data(), &cfgH, &dpH);
            if (rc != AE_V3_OK) {
                throw std::runtime_error("sweep: create_v3 failed: " + plugin.formatLastError(rc, stateBuf.data()));
            }
            std::memcpy(prevBuf.data(), stateBuf.data(), plugin.stateBytes());

            try {
                if (neededTicks.count(0u)) captureTick(0u, stateBuf.data(), prevBuf.data());
                AeHostSpeedV3 spd = ae_host_speed_v3_make(1u, 1u);
                AeStepSummaryV3 lastSum{};
                std::vector<AeCommandResultV3> cmdRes;
                for (uint64_t t = 0u; t < maxTick; ++t) {
                    std::memcpy(prevBuf.data(), stateBuf.data(), plugin.stateBytes());
                    std::vector<AeInputEventV3> evs;
                    if (api->bot_policy) {
                        AeInputEventV3 ev{};
                        api->bot_policy(stateBuf.data(), 0u, &ev);
                        ev.tick       = t;
                        ev.command_id = static_cast<uint32_t>(t + 1u);
                        evs.push_back(ev);
                    }
                    const uint32_t ec = static_cast<uint32_t>(evs.size());
                    cmdRes.resize(std::max<uint32_t>(1u, ec));
                    uint32_t rcOut = ec;
                    if (plugin.stepV3(stateBuf.data(), ec ? evs.data() : nullptr, ec, nullptr, 0u,
                                      &spd, &lastSum, ec ? cmdRes.data() : nullptr, &rcOut) != AE_V3_OK) {
                        throw std::runtime_error("sweep: step_v3 failed at tick " + std::to_string(t));
                    }
                    if (neededTicks.count(t + 1u)) captureTick(t + 1u, stateBuf.data(), prevBuf.data());
                }
            } catch (...) {
                plugin.destroyV3(stateBuf.data());
                throw;
            }
            plugin.destroyV3(stateBuf.data());
        }

        baseRecRaw = tickRecordersRaw.at(opts.tick);
        baseRec    = tickRecorders.at(opts.tick);
        if (!hasManifest) {
            uint32_t maxMid = 0u;
            for (const auto& inst : baseRec.instances()) maxMid = std::max(maxMid, inst.mesh_id);
            registerFallbackUnitCube(renderer, maxMid);
        }
    } else {
        // Standalone manifest scene (no plugin required!)
        float mn[3] = { 1e30f,  1e30f,  1e30f};
        float mx[3] = {-1e30f, -1e30f, -1e30f};
        const size_t nMeshes = bindRes.mesh_bounds.size();
        for (size_t i = 0u; i < nMeshes; ++i) {
            const auto& mb = bindRes.mesh_bounds[i];
            AeFrameInstance3DV3 inst{};
            inst.instance_id      = static_cast<uint32_t>(i + 1u);
            inst.mesh_id          = mb.mesh_id;
            inst.material_id      = (i < renderer.material_count()) ? static_cast<uint32_t>(i) : 0u;
            inst.flags            = ae::gfx::T1_INST_FLAG_CAST_SHADOW | ae::gfx::T1_INST_FLAG_RECEIVE_SHADOW;
            inst.skin_pose_offset = ae::gfx::T1_INVALID_INDEX;
            const float xOff = (nMeshes > 1u) ? (static_cast<float>(i) - 0.5f * static_cast<float>(nMeshes - 1u)) * 2.2f : 0.0f;
            float m[16] = {1,0,0,0, 0,1,0,0, 0,0,1,0, xOff,0,0,1};
            std::memcpy(inst.transform, m, sizeof(m));
            std::memcpy(inst.prev_transform, m, sizeof(m));
            baseRecRaw.push_instance_3d(inst);
            mn[0] = std::min(mn[0], mb.aabb_min[0] + xOff); mx[0] = std::max(mx[0], mb.aabb_max[0] + xOff);
            mn[1] = std::min(mn[1], mb.aabb_min[1]);        mx[1] = std::max(mx[1], mb.aabb_max[1]);
            mn[2] = std::min(mn[2], mb.aabb_min[2]);        mx[2] = std::max(mx[2], mb.aabb_max[2]);
        }
        if (mn[0] > mx[0]) { mn[0] = mn[1] = mn[2] = -1.0f; mx[0] = mx[1] = mx[2] = 1.0f; }
        const float cx = 0.5f * (mn[0] + mx[0]);
        const float cy = 0.5f * (mn[1] + mx[1]);
        const float cz = 0.5f * (mn[2] + mx[2]);
        const float rx = 0.5f * (mx[0] - mn[0]);
        const float ry = 0.5f * (mx[1] - mn[1]);
        const float rz = 0.5f * (mx[2] - mn[2]);
        const float rad = std::max(ae::core::det_sqrt(rx * rx + ry * ry + rz * rz), 0.75f);

        AeFrameCameraV3 cam{};
        cam.width = tile_w; cam.height = tile_h; cam.aspect = static_cast<float>(tile_w) / static_cast<float>(tile_h);
        cam.fov_y_deg = 45.0f; cam.z_near = 0.1f; cam.z_far = 160.0f; cam.exposure = baseRecRaw.atmosphere().exposure;
        cam.target[0] = cx; cam.target[1] = cy; cam.target[2] = cz;
        cam.position[0] = cx + rad * 1.9f; cam.position[1] = cy + rad * 1.25f; cam.position[2] = cz + rad * 2.3f;
        cam.up[0] = 0.0f; cam.up[1] = 1.0f; cam.up[2] = 0.0f;
        baseRecRaw.set_camera_override(cam);

        AeFrameLightV3 sun{};
        sun.light_type = 0u;
        sun.direction[0] = -0.45f; sun.direction[1] = -0.78f; sun.direction[2] = -0.43f;
        sun.color[0] = 1.0f; sun.color[1] = 0.96f; sun.color[2] = 0.90f;
        sun.intensity = 3.2f;
        AeFrameRecorderV3 tbl = baseRecRaw.make_v3_table();
        tbl.push_light(&baseRecRaw, &sun);

        baseRec = baseRecRaw;
        const auto rrep = applyUnifiedRigPosesToVulkanRecorder(
            bindRes, renderer, slotPool, baseRec,
            nullptr, nullptr, nullptr, 1.0, opts.tick, tick_hz,
            "", false, 0.0f, nullptr, false);
        if (!rrep.ok) {
            throw std::runtime_error("sweep: skinned pose sampling failed: " + rrep.error_message);
        }
    }

    // 5. Materialize SweepCandidateSpec list (select tick first, then apply anim_phase to unposed recorder!)
    std::vector<ae::gfx::SweepCandidateSpec> specs;
    specs.reserve(cand_jsons.size());
    std::vector<ae::gfx::T1FrameRecorder> phaseRecorders;
    phaseRecorders.reserve(cand_jsons.size());

    for (uint32_t k = 0u; k < cand_jsons.size(); ++k) {
        auto cs = buildCandidateFromJson(cand_jsons[k], baseRec.camera(), k);
        if (cs.has_anim_phase && (hasManifest || probedRig.present)) {
            const uint64_t ct = cs.has_tick ? cs.tick : opts.tick;
            const ae::gfx::T1FrameRecorder& srcRaw =
                (cs.has_tick && tickRecordersRaw.count(cs.tick)) ? tickRecordersRaw.at(cs.tick) : baseRecRaw;
            phaseRecorders.push_back(srcRaw);
            AlignedStateBuffer curAligned(hasPlugin ? plugin.stateBytes() : 16u, hasPlugin ? plugin.stateAlign() : 16u);
            AlignedStateBuffer prvAligned(hasPlugin ? plugin.stateBytes() : 16u, hasPlugin ? plugin.stateAlign() : 16u);
            const void* curPtr = nullptr;
            const void* prvPtr = nullptr;
            if (probedRig.present && tickStates.count(ct) && tickPrevStates.count(ct) &&
                tickStates[ct].size() == plugin.stateBytes()) {
                std::memcpy(curAligned.data(), tickStates[ct].data(), plugin.stateBytes());
                std::memcpy(prvAligned.data(), tickPrevStates[ct].data(), plugin.stateBytes());
                curPtr = curAligned.data();
                prvPtr = prvAligned.data();
            }
            const auto rrep = applyUnifiedRigPosesToVulkanRecorder(
                bindRes, renderer, slotPool, phaseRecorders.back(),
                (probedRig.present && curPtr) ? &probedRig : nullptr,
                curPtr, prvPtr, 1.0, ct, tick_hz,
                "", true, cs.anim_phase, nullptr, true);
            if (!rrep.ok) {
                throw std::runtime_error("sweep: anim_phase pose sampling failed for candidate '" +
                                         cs.id + "': " + rrep.error_message);
            }
            cs.scene_override = &phaseRecorders.back();
        } else if (cs.has_tick && tickRecorders.count(cs.tick)) {
            cs.scene_override = &tickRecorders.at(cs.tick);
        }
        specs.push_back(std::move(cs));
    }

    // 6. Execute SweepRenderer
    ae::gfx::SweepRenderer sweeper;
    if (!sweeper.init(renderer, atlas_w, atlas_h, errStr)) {
        throw std::runtime_error("sweep: SweepRenderer init failed: " + errStr);
    }

    ae::gfx::SweepConfig scfg{};
    scfg.atlas_width  = atlas_w;
    scfg.atlas_height = atlas_h;
    scfg.cols         = cols;
    scfg.rows         = rows;
    scfg.draw_labels  = draw_labels;
    if (pmode_s == "fast")      scfg.path_mode = ae::gfx::SweepPathMode::ForceFast;
    else if (pmode_s == "full") scfg.path_mode = ae::gfx::SweepPathMode::ForceFull;
    else                        scfg.path_mode = ae::gfx::SweepPathMode::Auto;

    const std::string pngOutPath = opts.sheet_png_path.empty() ? "sweep_sheet.png" : opts.sheet_png_path;
    scfg.out_png_path = pngOutPath;

    ae::gfx::SweepResult sres{};
    if (!sweeper.execute_sweep(baseRec, specs, scfg, sres, false)) {
        throw std::runtime_error("sweep: execution failed (" + sres.error_code + "): " + sres.error_message);
    }
    if (opts.validate && (vkDev.validation_error_count() != 0u || vkDev.validation_warning_count() != 0u)) {
        throw std::runtime_error("sweep: Vulkan validation reported " +
                                 std::to_string(vkDev.validation_error_count()) + " errors / " +
                                 std::to_string(vkDev.validation_warning_count()) + " warnings");
    }

    // 7. Build canonical 0-bit deterministic `reify.sweep/1` JSON (Zone A/C; no wall-clock timing fields)
    Json rep = Json::object();
    rep["schema"]               = "reify.sweep/1";
    rep["protocol"]             = "reify.sweep/1";
    rep["ok"]                   = true;
    rep["visual_quality"]       = "not_measured";
    rep["tier"]                 = opts.tier;
    rep["path"]                 = (sres.resolved_path == ae::gfx::SweepResolvedPath::FastPath) ? "fast" : "full";
    rep["asset_binding"]        = asset_binding;
    rep["atlas_width"]          = static_cast<int64_t>(sres.atlas_width);
    rep["atlas_height"]         = static_cast<int64_t>(sres.atlas_height);
    rep["cols"]                 = static_cast<int64_t>(sres.cols);
    rep["rows"]                 = static_cast<int64_t>(sres.rows);
    rep["tile_width"]           = static_cast<int64_t>(sres.tile_width);
    rep["tile_height"]          = static_cast<int64_t>(sres.tile_height);
    rep["candidate_count"]      = static_cast<int64_t>(sres.candidate_count);
    rep["total_nan_inf"]        = static_cast<int64_t>(sres.total_nan_inf);
    rep["sheet_png"]            = fs::path(pngOutPath).filename().string();
    rep["sheet_png_sha256"]     = sres.sheet_png_sha256;
    rep["atlas_pure_sha256"]    = sres.atlas_pure_sha256;
    rep["atlas_labeled_sha256"] = sres.atlas_labeled_sha256;

    Json tilesArr = Json::array();
    for (const auto& t : sres.tiles) {
        Json tj = Json::object();
        tj["index"]               = static_cast<int64_t>(t.index);
        tj["id"]                  = t.id;
        tj["col"]                 = static_cast<int64_t>(t.col);
        tj["row"]                 = static_cast<int64_t>(t.row);
        tj["tile_x"]              = static_cast<int64_t>(t.tile_x);
        tj["tile_y"]              = static_cast<int64_t>(t.tile_y);
        tj["tile_w"]              = static_cast<int64_t>(t.tile_w);
        tj["tile_h"]              = static_cast<int64_t>(t.tile_h);
        tj["params"]              = t.params_json_raw.empty() ? Json::object() : Json::parse(t.params_json_raw);
        tj["mean_luma"]           = t.mean_luma;
        tj["p05_luma"]            = t.p05_luma;
        tj["p50_luma"]            = t.p50_luma;
        tj["p95_luma"]            = t.p95_luma;
        tj["clipped_white_pct"]   = t.clipped_white_pct;
        tj["crushed_black_pct"]   = t.crushed_black_pct;
        tj["dynamic_range_stops"] = t.dynamic_range_stops;
        tj["shadow_coverage_pct"] = t.shadow_coverage_pct;
        tj["silhouette_fill_pct"] = t.silhouette_fill_pct;
        tj["nan_inf_count"]       = static_cast<int64_t>(t.nan_inf_count);
        tj["total_pixels"]        = static_cast<int64_t>(t.total_pixels);
        tj["fg_pixels"]           = static_cast<int64_t>(t.fg_pixels);
        tj["tile_sha256"]         = t.tile_sha256;
        tj["labeled_tile_sha256"] = t.labeled_tile_sha256;
        tilesArr.push(std::move(tj));
    }
    rep["tiles"] = std::move(tilesArr);

    const std::string dumped = rep.dump(2) + "\n";
    if (!opts.out_json_path.empty()) {
        std::ofstream of(opts.out_json_path, std::ios::binary | std::ios::trunc);
        if (!of) throw std::runtime_error("sweep: cannot write --out file: " + opts.out_json_path);
        of.write(dumped.data(), static_cast<std::streamsize>(dumped.size()));
        of.flush();
        of.close();
        if (!of) throw std::runtime_error("sweep: failed flushing --out file: " + opts.out_json_path);
    }
    if (!opts.timing_out_path.empty()) {
        Json tm = Json::object();
        tm["gpu_submit_wait_ms"] = sres.gpu_submit_wait_ms;
        tm["hash_ms"]            = sres.hash_ms;
        tm["png_encode_ms"]      = sres.png_encode_ms;
        tm["total_wall_ms"]      = sres.total_wall_ms;
        tm["device"]             = std::string(vkDev.device_name());
        std::ofstream tf(opts.timing_out_path, std::ios::binary | std::ios::trunc);
        if (tf) tf << tm.dump(2) << "\n";
    }

    sweeper.shutdown();
    renderer.shutdown();
    vkDev.shutdown();

    std::cout << dumped;
    return 0;
#endif
}

} // namespace ae::verify
