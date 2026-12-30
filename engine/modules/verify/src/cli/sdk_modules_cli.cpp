// engine/modules/verify/src/cli/sdk_modules_cli.cpp — `reify modules` CLI subcommand.
// Self-registers via CliCommandRegistrar (0 edits to main.cpp) and emits JSON strictly
// compliant with `modules.schema.json` plus installed SDK module support & capabilities.

#include "ae/verify/cli_registry.hpp"
#include "ae/verify/sdk_build_fingerprint.hpp"
#include "ae/json.hpp"
#include "ae/verify.hpp"

#include <algorithm>
#include <filesystem>
#include <iostream>
#include <map>
#include <set>
#include <stdexcept>
#include <string>
#include <vector>

namespace ae::verify {

namespace fs = std::filesystem;

namespace {

const char* hostPlatformName() noexcept {
#if defined(_WIN32)
    return "Windows";
#elif defined(__APPLE__)
    return "Darwin";
#elif defined(__linux__)
    return "Linux";
#else
    return "Unknown";
#endif
}

const char* hostArchName() noexcept {
#if defined(__x86_64__) || defined(_M_X64)
    return "x86_64";
#elif defined(__aarch64__) || defined(_M_ARM64)
    return "arm64";
#else
    return "unknown";
#endif
}

struct ModuleMeta {
    const char*              name;
    const char*              tier;
    std::vector<const char*> deps;
    std::vector<const char*> default_system_deps;
    std::vector<const char*> capabilities;
};

const std::vector<ModuleMeta>& canonicalModuleTable() {
    static const std::vector<ModuleMeta> kTable = {
        {"core",         "canonical", {},                      {"Threads"}, {"abi_v3", "cut_desc_v1", "rig_pose_v1", "det_math", "xxh3_64", "lss2_save", "canonical_timeline", "thread_pool", "cow_arena"}},
        {"sim",          "canonical", {"core"},                {"Threads"}, {"branch_worlds", "spatial_grid", "los", "orca_crowd", "chrono_reversible", "eikonal_crowd"}},
        {"physics",      "canonical", {"core"},                {"Threads"}, {"jolt_rigid_body", "mesh_collider", "recast_detour_navmesh", "contact_events"}},
        {"gfx",          "canonical", {"core"},                {"Threads", "PNG", "OpenSSL"}, {"t1_raster", "t2_visbuf", "t3_rtgi", "inspect_6ch", "vision_sheet", "shader_hot_swap"}},
        {"geo",          "canonical", {"core"},                {"Threads"}, {"geo_op_sdf", "dual_contour", "surf_program", "bc7_encoder", "gltf_importer", "ktx2_loader", "png_rgba8_loader", "atomic_asset_cache"}},
        {"anim",         "canonical", {"core", "geo"},         {"Threads"}, {"dqs_skinning", "motion_64bone", "critical_spring", "fabrik_gait", "kinematics", "viscera"}},
        {"scene",        "canonical", {"core", "geo", "anim"}, {"Threads"}, {"scene_abi_v1", "ground_field"}},
        {"audio",        "canonical", {"core"},                {"Threads"}, {"dsp_synth", "acoustics_fdn", "room_er24", "realtime_mixer"}},
        {"world",        "canonical", {"core"},                {"Threads"}, {"aepak_v5", "chunk_streamer"}},
        {"verify",       "canonical", {"core"},                {"Threads", "PNG"}, {"reify_cli", "schema_validator", "diff", "fuzzer", "gate", "fork_patch", "deadline", "obligations", "multiverse", "prove", "query_causal", "continuum", "chrono_crowd", "consensus"}},
        {"ui",           "canonical", {"core"},                {"Threads"}, {"hangul_msdf", "ui_tree", "layout", "input_ui"}},
        {"platform",     "canonical", {"core"},                {"Threads"}, {"sdl3_window", "action_map", "ime"}},
        {"session",      "canonical", {"core"},                {"Threads"}, {"stepper_v3", "wal", "tape_v3", "input_fate", "hot_swap"}},
        {"audio_device", "optional",  {"core", "audio"},       {"Threads"}, {"miniaudio_48khz", "fake_sound", "audio_trace"}},
        {"rt_gfx",       "optional",  {},                      {"Threads", "Vulkan"}, {"vulkan_rt_pipeline"}},
        {"vfx",          "optional",  {"core"},                {"Threads"}, {"simd_particles_100k", "catmull_rom_ribbons", "reversed_z_decals", "wboit_translucency", "why_invisible_vfx"}},
        {"jit",          "optional",  {"core"},                {"Threads"}, {"reify_ir_v1", "wavefront_simd", "slack_budget", "x86_64_avx2", "arm64_neon_map_jit"}},
        {"continuum",    "optional",  {"core"},                {"Threads"}, {"morton_brick_grid_8x8x8", "matter_cleave_watertight", "kcl_elemental_field_5stage"}},
        {"consensus",    "optional",  {"core"},                {"Threads"}, {"sha256_fips180_4_hw", "sparse_merkle_depth16", "stateless_witness_arbiter", "rollback_timeline", "cut_desc_observer_filter"}}
    };
    return kTable;
}

Json buildModulesJson(const std::string& sdk_prefix, bool explicit_sdk_requested) {
    Json out = Json::object();
    out["protocol"]           = "reify.modules/1";
    out["engine"]             = "Reify";
    out["version"]            = ae::kReifyVersionString;
    out["optional_rt_module"] = "rt_gfx";
    out["platform"]           = hostPlatformName();
    out["arch"]               = hostArchName();

    Json canonical = Json::array();
    Json optional  = Json::array();
    Json deps      = Json::object();
    for (const auto& m : canonicalModuleTable()) {
        if (std::string(m.tier) == "canonical") canonical.push(m.name);
        else optional.push(m.name);
        Json darr = Json::array();
        for (const char* d : m.deps) darr.push(d);
        deps[m.name] = std::move(darr);
    }
    out["canonical_modules"] = std::move(canonical);
    out["optional_modules"]  = std::move(optional);
    out["dependencies"]      = std::move(deps);

    // Discover installed modules from <sdk>/share/reify/SUPPORTED_MODULES.json or lib/libae_*.a
    std::set<std::string> installed;
    Json fileManifest;
    bool loadedManifest = false;
    bool scannedArchives = false;
    std::error_code ec;
    if (!sdk_prefix.empty()) {
        if (explicit_sdk_requested && !fs::is_directory(sdk_prefix, ec)) {
            throw std::runtime_error("Explicit --sdk prefix does not exist or is not a directory: " + sdk_prefix);
        }
        const fs::path smPath = fs::path(sdk_prefix) / "share" / "reify" / "SUPPORTED_MODULES.json";
        if (fs::exists(smPath, ec)) {
            if (!fs::is_regular_file(smPath, ec)) {
                throw std::runtime_error("SUPPORTED_MODULES.json is not a regular file: " + smPath.string());
            }
            try {
                fileManifest = Json::parseFile(smPath.string());
            } catch (const std::exception& exc) {
                throw std::runtime_error("Corrupt SUPPORTED_MODULES.json (" + smPath.string() + "): " + exc.what());
            }
            if (!fileManifest.isObject() || !fileManifest.has("installed_modules") ||
                !fileManifest.at("installed_modules").isArray()) {
                throw std::runtime_error("Invalid SUPPORTED_MODULES.json (missing array 'installed_modules'): " +
                                         smPath.string());
            }
            for (const auto& item : fileManifest.at("installed_modules").asArray()) {
                if (!item.isString()) {
                    throw std::runtime_error("Invalid SUPPORTED_MODULES.json (non-string entry in 'installed_modules'): " +
                                             smPath.string());
                }
                installed.insert(item.asString());
            }
            loadedManifest = true;
        }
        if (!loadedManifest) {
            for (const char* sub : {"lib", "lib64"}) {
                const fs::path ldir = fs::path(sdk_prefix) / sub;
                if (!fs::is_directory(ldir, ec)) continue;
                scannedArchives = true;
                for (const auto& m : canonicalModuleTable()) {
                    const fs::path libA = ldir / (std::string("libae_") + m.name + ".a");
                    if (fs::is_regular_file(libA, ec)) installed.insert(m.name);
                }
            }
        }
    }

    const std::string discoverySource = loadedManifest
        ? "manifest"
        : (scannedArchives ? "archive_scan" : (sdk_prefix.empty() ? "unverified_in_tree" : "empty_prefix"));

    if (loadedManifest && fileManifest.has("gfx_backend") && fileManifest.at("gfx_backend").isString()) {
        out["gfx_backend"] = fileManifest.at("gfx_backend").asString();
    } else {
#if defined(__APPLE__)
        out["gfx_backend"] = installed.count("gfx") ? "Metal-T1" : "none";
#else
        out["gfx_backend"] = installed.count("gfx") ? "Vulkan-1.4" : "none";
#endif
    }

    Json instArr = Json::array();
    Json supObj  = Json::object();
    for (const auto& m : canonicalModuleTable()) {
        const bool isInst = (installed.count(m.name) > 0u);
        if (isInst) instArr.push(m.name);

        Json info = Json::object();
        info["target"]    = std::string("Reify::ae_") + m.name;
        info["alias"]     = std::string("Reify::") + m.name;
        info["tier"]      = m.tier;
        info["installed"] = isInst;

        Json sdeps = Json::array();
        if (loadedManifest && fileManifest.has("modules") && fileManifest.at("modules").isObject() &&
            fileManifest.at("modules").has(m.name) &&
            fileManifest.at("modules").at(m.name).has("system_deps")) {
            sdeps = fileManifest.at("modules").at(m.name).at("system_deps");
        } else {
            for (const char* sd : m.default_system_deps) sdeps.push(sd);
            if (std::string(m.name) == "gfx") {
#if defined(__APPLE__)
                sdeps.push("Metal");
#else
                sdeps.push("Vulkan");
#endif
            }
        }
        info["system_deps"] = std::move(sdeps);

        Json caps = Json::array();
        const std::string gfxBackend = out.at("gfx_backend").asString();
        if (std::string(m.name) == "gfx" && gfxBackend == "Metal-T1") {
            caps.push("t1_metal_3ring_tbdr");
            caps.push("wsi_cametallayer");
        } else if (std::string(m.name) == "vfx" && gfxBackend != "Vulkan-1.4") {
            caps.push("simd_particles_100k");
            caps.push("catmull_rom_ribbons");
            caps.push("projected_decals_cpu");
            caps.push("why_invisible_vfx");
        } else {
            for (const char* c : m.capabilities) caps.push(c);
        }
        info["capabilities"] = std::move(caps);
        supObj[m.name] = std::move(info);
    }

    out["sdk_manifest_loaded"]      = loadedManifest;
    out["installation_discovery"]   = discoverySource;
    out["installed_modules"]        = std::move(instArr);
    out["supported_modules"]        = std::move(supObj);
    return out;
}

int handleModulesCommand(const CliCommandContext& ctx) {
    std::string sdk_arg;
    for (int i = 2; i < ctx.argc; ++i) {
        const std::string a = ctx.argv[i];
        if (a == "--help" || a == "-h") {
            std::cout << "Usage: reify modules [--sdk <prefix>]\n"
                      << "Emit Reify module registry, dependency DAG, and installed SDK capabilities "
                         "(conforms to modules.schema.json).\n";
            return 0;
        }
        if (a == "--sdk") {
            if (i + 1 >= ctx.argc) throw std::runtime_error("Missing value for --sdk");
            sdk_arg = ctx.argv[++i];
        } else {
            throw std::runtime_error("Unknown option for modules: " + a);
        }
    }

    const bool explicit_sdk = !sdk_arg.empty();
    const std::string sdk_prefix = locateReifySdkPrefix(sdk_arg, ctx.argv0);
    Json doc = buildModulesJson(sdk_prefix, explicit_sdk);
    std::cout << doc.dump(2) << "\n";
    return 0;
}

const CliCommandRegistrar kRegModules(
    "modules",
    "Emit Reify module support, dependency DAG, and capabilities JSON (modules.schema.json)",
    "reify modules [--sdk <prefix>]",
    handleModulesCommand);

} // namespace

} // namespace ae::verify
