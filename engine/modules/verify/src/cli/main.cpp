// src/cli/main.cpp — Unified Deterministic Engine CLI (`reify` / `ae`) — Native ABI v3.
//   - Zero V2->V1 downgrade: drives all plugins through AeGameV3 (native V3 + lossless V2/V1 up-adapters).
//   - Renamed deceptive `--mode live` -> `--mode bot` and ALWAYS emits `input_source` in run JSON.
//   - Reports explicit `render_source: UNOBSERVED` when no renderer exists (zero fake Depth=1.0/ID=1).
//   - Emits `"visual_quality": "not_measured"` truthfully across run & gate outputs.

#include "ae/abi.h"
#include "ae/abi_v2.h"
#include "ae/abi_v3.h"
#include "ae/core/hash.hpp"
#include "ae/diff.hpp"
#include "ae/fd_io.hpp"
#include "ae/fuzzer_v3_mt.hpp"
#include "ae/json.hpp"
#include "ae/plugin_loader.hpp"
#include "ae/sandbox.hpp"
#include "ae/scaffolder.hpp"
#include "ae/scene/scene_abi.h"
#include "ae/sha256.hpp"
#include "ae/verify.hpp"
#include "ae/verify/cli_registry.hpp"
#include "ae/verify/sdk_build_fingerprint.hpp"
#include "ae/verify/scene_manifest.hpp"
#include "ae/verify/vision_sheet.hpp"
#include "ae/verify/why_causal_cli.hpp"
#include "ae/verify/why_invisible.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <functional>
#include <iostream>
#include <map>
#include <regex>
#include <set>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

#if defined(__APPLE__)
#include <mach-o/dyld.h>
#endif
#if !defined(_WIN32)
#include <sys/wait.h>
#include <unistd.h>
#endif

#if defined(AE_CLI_HAS_RUNTIME)
#include "ae/audio/device.hpp"
#include "ae/platform/action_map.hpp"
#include "ae/platform/ui_bridge.hpp"
#include "ae/platform/window.hpp"
#include "ae/session/session.hpp"
#include "ae/ui/font_atlas.hpp"
#include "ae/ui/frame_bridge.hpp"
#include "ae/ui/utf8.hpp"
#endif

#if defined(AE_CLI_HAS_GFX_INSPECT)
#include "ae/gfx/inspect_causal.hpp"
#include "ae/gfx/t1_renderer.hpp"
#include "ae/verify/scene_manifest_gfx.hpp"
#endif

#ifndef REIFY_GIT_COMMIT
#define REIFY_GIT_COMMIT "unknown"
#endif
#ifndef REIFY_GIT_COMMIT_FULL
#define REIFY_GIT_COMMIT_FULL "unknown"
#endif

namespace fs = std::filesystem;
using namespace ae;

namespace {

void printUsage() {
    std::cout << "reify — Reify v" << ae::kReifyVersionString << " Deterministic Engine CLI (ABI v3, compatible alias: ae)\n" <<
R"(
Usage:
  reify --version
  reify abi
  reify schema [--out <dir>] [--validate <file.json> --schema <name>]
  reify new-game --name <id> --out <dir> [--modules <list>]
  reify build --project <dir> [--sdk <prefix>] [--build-dir <dir>] [--config <Release|Debug>] [--jobs <n>]
  reify play --game <plugin.so> [--record <tape.aei3>] [--replay <tape.aei3>]
             [--resume-save <save.lss2>] [--save-out <save.lss2>]
             [--headless-window] [--assets <scene_manifest.json>] [--tier <T1|T2|T3>]
             [--inject-key '<tick>:<key>[:<action>]']...
             [--inject-mouse '<tick>:<x>,<y>,<button>[,down|up|click|move]']...
             [--inject-cmd '<tick>:<action>[:<hex_or_int_payload>]']...
             [--ticks <n>] [--seed <u64>] [--speed <num/den>]
             [--config <file>] [--data-pack <file>] [--out <dir>] [--width <w>] [--height <h>] [--late-ms <ms>]
             [--shader-dir <dir>] [--font <ttf>] [--max-instances <n>] [--validate] [--no-gpu]
  reify plan --spec <game.spec.json> [--prev-hashes <file.json>]
  reify run --game <plugin.so> --mode bot|replay|pipe --seed <u64> --ticks <n>
            [--config <file>] [--data-pack <file>] [--speed <num/den>]
            [--sandbox] [--timeout-ms <ms>] [--mem-limit-mb <mb>]
            [--record <tape.aei3|aei1>] [--input <tape.aei3|aei1>] [--out <dir>]
            [--pipe-format bin|jsonl] [--render-tick <t>] [--write-wav <wav>] [--write-prewrite <f32>]
  reify fuzz --game <plugin.so> --ticks <n> [--seed <u64>] [--max-ticks-per-run <k>]
             [--config <file>] [--data-pack <file>]
             [--threads <n>] [--sandbox] [--in-process] [--timeout-ms <ms>] [--mem-limit-mb <mb>]
             [--require-l3] [--no-shrink] [--golden <file.json>] [--out <dir>]
  reify diff (--before <plugin_a.so> --after <plugin_b.so> | --game <plugin.so>)
             [--tape <file.aei3> | --tape-a <a.aei3> --tape-b <b.aei3>]
             [--ticks <n>] [--seed <u64>] [--speed <num/den>] [--config <file>] [--data-pack <file>]
             [--before-frame <png|aeraw>] [--after-frame <png|aeraw>] [--render-tick <t>]
             [--out <diff.json>] [--fail-on-diff]
  reify selfplay --game <plugin.so> --seed <u64> --games <n> [--max-ticks <t>]
                 [--config <file>] [--data-pack <file>]
  reify inspect [--frame <raw|png>] [--ref-frame <raw|png>] [--wav <wav>]
                [--prewrite-f32 <f32>] [--mesh <aemesh|glb|gltf>]
                [--game <plugin.so>] [--assets <scene_manifest.json>] [--max-instances <n>]
                [--sheet <turntable|motion-strip>] [--entity <id>] [--ticks <t0..t1>] [--samples <n>]
                [--clip <name>] [--phase <0..1>]
                [--tier <T1|T2|T3>] [--tick <n>] [--seed <u64>]
                [--tape <file.aei3>] [--config <file>] [--data-pack <file>]
                [--width <w>] [--height <h>] [--pixel <x,y>]... [--out <dir>]
                [--shader-dir <dir>] [--font <ttf>] [--validate] [--no-gpu]
  reify gate --policy <policy.json> --policy-sha <sha256> --bundle <bundle.json>
             --out <fresh_dir> [--gates <G1,G2,...>] [--config <file>] [--data-pack <file>]
             [--timeout-ms <ms>] [--mem-limit-mb <mb>]
)";
}

uint64_t parseStrictU64(const std::string& raw, const std::string& label) {
    if (raw.empty()) {
        throw std::runtime_error("INVALID_INT: Empty unsigned integer for " + label);
    }
    for (char c : raw) {
        if (c < '0' || c > '9') {
            throw std::runtime_error("INVALID_INT: Invalid unsigned integer '" + raw + "' for " + label);
        }
    }
    size_t pos = 0u;
    uint64_t val = 0ULL;
    try {
        val = std::stoull(raw, &pos, 10);
    } catch (const std::exception&) {
        throw std::runtime_error("INVALID_INT: Unsigned 64-bit integer out of range '" + raw + "' for " + label);
    }
    if (pos != raw.size()) {
        throw std::runtime_error("INVALID_INT: Trailing characters in integer '" + raw + "' for " + label);
    }
    return val;
}

uint32_t parseStrictU32(const std::string& raw, const std::string& label,
                        uint32_t minVal = 0u, uint32_t maxVal = std::numeric_limits<uint32_t>::max()) {
    const uint64_t v = parseStrictU64(raw, label);
    if (v < static_cast<uint64_t>(minVal) || v > static_cast<uint64_t>(maxVal)) {
        throw std::runtime_error("INVALID_INT: Value '" + raw + "' out of range [" +
                                 std::to_string(minVal) + ", " + std::to_string(maxVal) + "] for " + label);
    }
    return static_cast<uint32_t>(v);
}

void writeTextFileChecked(const fs::path& path, const std::string& content) {
    if (path.has_parent_path() && !path.parent_path().empty()) {
        fs::create_directories(path.parent_path());
    }
    std::ofstream f(path, std::ios::binary | std::ios::trunc);
    if (!f) {
        throw std::runtime_error("IO_WRITE_FAILED: Cannot open file for write: " + path.string());
    }
    f.write(content.data(), static_cast<std::streamsize>(content.size()));
    f.flush();
    f.close();
    if (!f) {
        throw std::runtime_error("IO_WRITE_FAILED: Failed flushing/closing file: " + path.string());
    }
}

enum class ParsedRenderTier { T1, T2, T3 };

ParsedRenderTier parseRenderTierStrict(const std::string& tierStr) {
    if (tierStr == "T1") return ParsedRenderTier::T1;
    if (tierStr == "T2") return ParsedRenderTier::T2;
    if (tierStr == "T3") return ParsedRenderTier::T3;
    throw std::runtime_error("INVALID_TIER: Invalid --tier (expected T1|T2|T3): " + tierStr);
}

struct ArgMap {
    std::map<std::string, std::string> kv;
    std::map<std::string, std::vector<std::string>> multi_kv;
    std::map<std::string, bool> flags;
    std::map<std::string, size_t> flag_counts;
    std::vector<std::string> positionals;

    static ArgMap parse(int argc, char** argv, int start_idx) {
        ArgMap m;
        for (int i = start_idx; i < argc; ++i) {
            std::string a = argv[i];
            if (a.rfind("--", 0) == 0) {
                if (i + 1 < argc && std::string(argv[i + 1]).rfind("--", 0) != 0) {
                    std::string val = argv[++i];
                    m.kv[a] = val;
                    m.multi_kv[a].push_back(std::move(val));
                } else {
                    m.flags[a] = true;
                    ++m.flag_counts[a];
                }
            } else {
                m.positionals.push_back(a);
            }
        }
        return m;
    }

    std::vector<std::string> getAll(const std::string& k) const {
        auto it = multi_kv.find(k);
        return (it != multi_kv.end()) ? it->second : std::vector<std::string>{};
    }

    void validateAllowed(std::initializer_list<const char*> allowed_kv,
                         std::initializer_list<const char*> allowed_bool = {},
                         std::initializer_list<const char*> repeatable_kv = {}) const {
        if (!positionals.empty()) {
            throw std::runtime_error("Unexpected positional argument: " + positionals[0]);
        }
        std::set<std::string> kv_set(allowed_kv.begin(), allowed_kv.end());
        std::set<std::string> bool_set(allowed_bool.begin(), allowed_bool.end());
        std::set<std::string> rep_set(repeatable_kv.begin(), repeatable_kv.end());
        for (const auto& [k, _] : kv) {
            if (kv_set.count(k) == 0) {
                if (bool_set.count(k) > 0) {
                    throw std::runtime_error("Flag does not accept a value: " + k);
                }
                throw std::runtime_error("Unknown option: " + k);
            }
        }
        for (const auto& [k, vals] : multi_kv) {
            if (vals.size() > 1u && rep_set.count(k) == 0) {
                throw std::runtime_error("DUPLICATE_OPTION: Option '" + k + "' may not be specified more than once");
            }
        }
        for (const auto& [k, _] : flags) {
            if (bool_set.count(k) == 0) {
                if (kv_set.count(k) > 0) {
                    throw std::runtime_error("Missing value for option: " + k);
                }
                throw std::runtime_error("Unknown option: " + k);
            }
            if (flag_counts.at(k) > 1u) {
                throw std::runtime_error("DUPLICATE_OPTION: Flag '" + k + "' may not be specified more than once");
            }
        }
    }

    bool has(const std::string& k) const { return kv.count(k) > 0 || flags.count(k) > 0; }
    std::string get(const std::string& k, const std::string& def = "") const {
        auto it = kv.find(k);
        return (it != kv.end()) ? it->second : def;
    }
    std::string req(const std::string& k) const {
        auto it = kv.find(k);
        if (it == kv.end() || it->second.empty()) {
            throw std::runtime_error("Missing required flag: " + k);
        }
        return it->second;
    }
    uint64_t getU64(const std::string& k, uint64_t def) const {
        auto it = kv.find(k);
        return (it != kv.end()) ? parseStrictU64(it->second, k) : def;
    }
    uint32_t getU32(const std::string& k, uint32_t def,
                    uint32_t minVal = 0u, uint32_t maxVal = std::numeric_limits<uint32_t>::max()) const {
        auto it = kv.find(k);
        return (it != kv.end()) ? parseStrictU32(it->second, k, minVal, maxVal) : def;
    }
};

AeHostSpeedV3 parseSpeedArg(const std::string& spec) {
    if (spec.empty()) return ae_host_speed_v3_make(1u, 1u);
    auto slash = spec.find('/');
    if (slash == std::string::npos) {
        return ae_host_speed_v3_make(parseStrictU32(spec, "--speed"), 1u);
    }
    if (spec.find('/', slash + 1u) != std::string::npos) {
        throw std::runtime_error("Invalid --speed format (expected <num> or <num>/<den>): " + spec);
    }
    uint32_t num = parseStrictU32(spec.substr(0, slash), "--speed numerator");
    uint32_t den = parseStrictU32(spec.substr(slash + 1), "--speed denominator", 1u);
    return ae_host_speed_v3_make(num, den);
}

struct CanonicalBuildFrameHasher {
    Sha256 sha;

    static int cbCam(void* ctx, const AeFrameCameraV3* c) {
        if (!ctx || !c) return AE_V3_OK;
        const uint8_t tag = 1u;
        auto* h = static_cast<CanonicalBuildFrameHasher*>(ctx);
        h->sha.update(&tag, 1u);
        h->sha.update(c, sizeof(*c));
        return AE_V3_OK;
    }
    static int cbInst(void* ctx, const AeFrameInstance3DV3* x) {
        if (!ctx || !x) return AE_V3_OK;
        const uint8_t tag = 2u;
        auto* h = static_cast<CanonicalBuildFrameHasher*>(ctx);
        h->sha.update(&tag, 1u);
        h->sha.update(x, sizeof(*x));
        return AE_V3_OK;
    }
    static int cbLight(void* ctx, const AeFrameLightV3* l) {
        if (!ctx || !l) return AE_V3_OK;
        const uint8_t tag = 3u;
        auto* h = static_cast<CanonicalBuildFrameHasher*>(ctx);
        h->sha.update(&tag, 1u);
        h->sha.update(l, sizeof(*l));
        return AE_V3_OK;
    }
    static int cbRect(void* ctx, const AeFrame2DRectV3* r) {
        if (!ctx || !r) return AE_V3_OK;
        const uint8_t tag = 4u;
        auto* h = static_cast<CanonicalBuildFrameHasher*>(ctx);
        h->sha.update(&tag, 1u);
        h->sha.update(r, sizeof(*r));
        return AE_V3_OK;
    }
    static int cbImg(void* ctx, const AeFrame2DImageV3* im) {
        if (!ctx || !im) return AE_V3_OK;
        const uint8_t tag = 5u;
        auto* h = static_cast<CanonicalBuildFrameHasher*>(ctx);
        h->sha.update(&tag, 1u);
        h->sha.update(im, sizeof(*im));
        return AE_V3_OK;
    }
    static int cbText(void* ctx, const AeFrame2DTextV3* t, const char* utf8) {
        if (!ctx || !t) return AE_V3_OK;
        const uint8_t tag = 6u;
        auto* h = static_cast<CanonicalBuildFrameHasher*>(ctx);
        h->sha.update(&tag, 1u);
        h->sha.update(t, sizeof(*t));
        if (utf8 && t->text_byte_len > 0u) {
            h->sha.update(utf8, t->text_byte_len);
        }
        return AE_V3_OK;
    }
    static int cbAudio(void* ctx, const AeAudioEventV3* a) {
        if (!ctx || !a) return AE_V3_OK;
        const uint8_t tag = 7u;
        auto* h = static_cast<CanonicalBuildFrameHasher*>(ctx);
        h->sha.update(&tag, 1u);
        h->sha.update(a, sizeof(*a));
        return AE_V3_OK;
    }

    AeFrameRecorderV3 table() const noexcept {
        AeFrameRecorderV3 r{};
        r.recorder_version  = AE_FRAME_RECORDER_V3_VER;
        r.struct_size       = sizeof(AeFrameRecorderV3);
        r.layout_hash       = ae_abi_v3_compute_layout_hash();
        r.set_camera        = cbCam;
        r.push_instance_3d  = cbInst;
        r.push_light        = cbLight;
        r.push_2d_rect      = cbRect;
        r.push_2d_image     = cbImg;
        r.push_2d_text_utf8 = cbText;
        r.push_audio_event  = cbAudio;
        return r;
    }

    std::string hex() {
        auto b = sha.finalBytes();
        return Sha256::toHex(b.data());
    }
};

struct CanonicalBuildFrameResult {
    bool        ok       = false;
    bool        has_hook = false;
    int         rc       = AE_V3_OK;
    std::string sha256;
};

CanonicalBuildFrameResult computeCanonicalBuildFrameChecked(const AeGameV3* api,
                                                            const void* currState,
                                                            const void* prevState,
                                                            double alpha = 1.0) {
    CanonicalBuildFrameResult res{};
    if (!api || !api->build_frame || !currState || !prevState) {
        res.ok       = true;
        res.has_hook = false;
        return res;
    }
    res.has_hook = true;
    CanonicalBuildFrameHasher h;
    AeFrameRecorderV3 tbl = h.table();
    res.rc = api->build_frame(currState, prevState, alpha, &tbl, &h);
    if (res.rc != AE_V3_OK) {
        res.ok = false;
        return res;
    }
    res.ok     = true;
    res.sha256 = h.hex();
    return res;
}

std::string computeCanonicalBuildFrameSha256(const AeGameV3* api,
                                             const void* currState,
                                             const void* prevState,
                                             double alpha = 1.0) {
    const CanonicalBuildFrameResult r = computeCanonicalBuildFrameChecked(api, currState, prevState, alpha);
    if (!r.ok) {
        throw std::runtime_error("BUILD_FRAME_FAILED: build_frame() returned rc=" + std::to_string(r.rc));
    }
    return r.sha256;
}

void convertHudV2ToSlots(const AeHudSlotV2* h2, uint32_t hc, uint32_t tick,
                         uint32_t render_w, uint32_t render_h,
                         AeHudSlot* out_slots) {
    std::memset(out_slots, 0, sizeof(AeHudSlot) * AE_ABI_HUD_SLOTS);
    const float rw = render_w ? static_cast<float>(render_w) : 320.0f;
    const float rh = render_h ? static_cast<float>(render_h) : 180.0f;
    const uint32_t n = std::min<uint32_t>(hc, AE_ABI_HUD_SLOTS);
    for (uint32_t i = 0; i < n; ++i) {
        out_slots[i].tick         = tick;
        out_slots[i].slot_id      = h2[i].slot_id;
        out_slots[i].flags        = h2[i].flags;
        out_slots[i].rect_xywh[0] = static_cast<float>(h2[i].x_px) / rw;
        out_slots[i].rect_xywh[1] = static_cast<float>(h2[i].y_px) / rh;
        out_slots[i].rect_xywh[2] = static_cast<float>(h2[i].w_px) / rw;
        out_slots[i].rect_xywh[3] = static_cast<float>(h2[i].h_px) / rh;
        out_slots[i].fg_rgba8     = h2[i].fg_rgba8;
        out_slots[i].bg_rgba8     = h2[i].bg_rgba8;
        out_slots[i].hp           = h2[i].hp;
        out_slots[i].max_hp       = h2[i].max_hp;
        out_slots[i].stamina      = h2[i].stamina;
        out_slots[i].max_stamina  = h2[i].max_stamina;
    }
}

int cmdVersion() {
    Json v = Json::object();
    v["engine"] = "Reify";
    v["version"] = ae::kReifyVersionString;
    v["git_commit"] = REIFY_GIT_COMMIT;
    v["git_commit_full"] = REIFY_GIT_COMMIT_FULL;
    v["cli"] = "reify";
    v["compat_alias"] = "ae";
    v["abi_v3_version"] = static_cast<int64_t>(AE_ABI_VERSION_3);
    v["abi_v3_layout_hash"] = hexU64(ae_abi_v3_compute_layout_hash());
    v["abi_v2_version"] = static_cast<int64_t>(AE_ABI_VERSION_2);
    v["abi_v2_layout_hash"] = hexU64(ae_abi_v2_compute_layout_hash());
    v["abi_v1_version"] = static_cast<int64_t>(AE_ABI_VERSION_1);
    v["abi_v1_layout_hash"] = hexU64(ae_abi_compute_layout_hash());
    v["scene_abi_version"] = static_cast<int64_t>(AE_SCENE_PACKET_VERSION);
    v["scene_abi_layout_hash"] = hexU64(ae_scene_compute_layout_hash());
    v["implicit_padding_bytes"] = 0;
    std::cout << v.dump(2) << "\n";
    return 0;
}

int cmdNewGame(const ArgMap& args) {
    args.validateAllowed({"--name", "--out", "--modules", "--engine-root"});
    if (args.has("--engine-root")) {
        throw std::runtime_error(
            "UNSUPPORTED_OPTION: --engine-root was removed; pass --sdk <prefix> to `reify build` "
            "or set CMAKE_PREFIX_PATH=<sdk_prefix> for find_package(Reify)");
    }
    ScaffoldOptions opts;
    opts.game_id = args.req("--name");
    opts.out_dir = args.req("--out");
    opts.modules_spec = args.get("--modules", "core;sim;verify");
    Json res = scaffoldNewGameProject(opts);
    std::cout << res.dump(2) << "\n";
    return 0;
}

int cmdAbi(const ArgMap& args) {
    args.validateAllowed({});
    std::cout << buildAbiIntrospectionJson().dump(2) << "\n";
    return 0;
}

int cmdSchema(const ArgMap& args) {
    args.validateAllowed({"--out", "--validate", "--schema"});
    const bool has_validate = args.has("--validate");
    const bool has_schema   = args.has("--schema");
    const bool has_out      = args.has("--out");
    if (has_validate) {
        if (has_out) {
            throw std::runtime_error("INVALID_ARG: --validate cannot be combined with --out");
        }
        const std::string validate_path = args.req("--validate");
        const std::string schema_name = args.req("--schema");
        Json doc;
        try {
            doc = Json::parseFile(validate_path);
        } catch (const std::exception& exc) {
            Json out = Json::object();
            out["protocol"]   = "reify.schema_validate/1";
            out["status"]     = "reject";
            out["valid"]      = false;
            out["schema"]     = schema_name;
            out["file"]       = validate_path;
            out["error_code"] = "SCHEMA_VIOLATION";
            out["reason"]     = Json::sanitizeUtf8(exc.what());
            out["issues"]     = Json::array();
            std::cout << out.dump(2) << "\n";
            return 1;
        }
        const SchemaValidationResult sv = validateDocumentBySchemaName(doc, schema_name);
        Json out = sv.toJson();
        out["protocol"] = "reify.schema_validate/1";
        out["status"]   = sv.ok ? "pass" : "reject";
        out["file"]     = validate_path;
        std::cout << out.dump(2) << "\n";
        return sv.ok ? 0 : 1;
    }
    if (has_schema) {
        throw std::runtime_error("INVALID_ARG: --schema requires --validate <file.json>");
    }

    Json all = buildAllSchemas();
    std::string out_dir = args.get("--out");
    if (out_dir.empty()) {
        std::cout << all.dump(2) << "\n";
        return 0;
    }
    fs::create_directories(out_dir);
    Json manifest = Json::object();
    manifest["out_dir"] = out_dir;
    Json files = Json::array();
    for (const auto& [name, schema] : all.asObject()) {
        fs::path p = fs::path(out_dir) / name;
        writeTextFileChecked(p, schema.dump(2) + "\n");
        files.push(name);
    }
    manifest["files"] = files;
    std::cout << manifest.dump(2) << "\n";
    return 0;
}

int cmdPlan(const ArgMap& args, const std::string& argv0) {
    args.validateAllowed({"--spec", "--prev-hashes", "--sdk", "--config",
                          "--c-compiler", "--cxx-compiler", "--cflags", "--cxxflags", "--ldflags"});
    const std::string spec_path = args.req("--spec");
    Json spec = Json::parseFile(spec_path);
    Json prev;
    const Json* prev_ptr = nullptr;
    if (args.has("--prev-hashes")) {
        prev = Json::parseFile(args.get("--prev-hashes"));
        prev_ptr = &prev;
    }
    const std::string spec_dir = fs::path(spec_path).parent_path().string();
    ae::verify::SdkFingerprintOptions fopt{};
    fopt.sdk_prefix   = args.get("--sdk");
    fopt.argv0        = argv0;
    fopt.config       = args.get("--config", "Release");
    fopt.c_compiler   = args.get("--c-compiler");
    fopt.cxx_compiler = args.get("--cxx-compiler");
    fopt.cflags       = args.get("--cflags");
    fopt.cxxflags     = args.get("--cxxflags");
    fopt.ldflags      = args.get("--ldflags");
    Json plan = ae::verify::computeAccurateBuildPlan(spec, prev_ptr, spec_dir, fopt);
    std::cout << plan.dump(2) << "\n";
    return 0;
}

Json obsV3ToJson(const AeStepSummaryV3& sum, const AeHudSlot* hud, uint32_t hc) {
    Json j = Json::object();
    j["type"] = "obs";
    j["tick"] = static_cast<int64_t>(sum.tick);
    j["exec_state"] = static_cast<int64_t>(sum.exec_state);
    j["outcome_id"] = static_cast<int64_t>(sum.outcome_id);
    j["entity_count"] = static_cast<int64_t>(sum.entity_count);
    j["state_hash_64"] = hexU64(sum.state_hash_64);
    j["summary_sha256"] = Sha256::hex(&sum, sizeof(sum));
    Json hj = Json::array();
    for (uint32_t i = 0; i < std::min<uint32_t>(hc, AE_ABI_HUD_SLOTS); ++i) {
        if ((hud[i].flags & 1u) == 0u) continue;
        Json h = Json::object();
        h["slot_id"] = static_cast<int64_t>(hud[i].slot_id);
        h["hp"] = static_cast<int64_t>(hud[i].hp);
        h["max_hp"] = static_cast<int64_t>(hud[i].max_hp);
        hj.push(h);
    }
    j["hud"] = hj;
    return j;
}

int cmdRun(const ArgMap& args) {
    args.validateAllowed(
        {"--game", "--mode", "--seed", "--ticks", "--out", "--record", "--input",
         "--config", "--data-pack", "--speed",
         "--pipe-format", "--render-tick", "--write-wav", "--write-prewrite",
         "--timeout-ms", "--mem-limit-mb"},
        {"--sandbox"}
    );
    std::string game_so = args.req("--game");
    std::string mode = args.req("--mode");
    if (mode == "live") {
        throw std::runtime_error(
            "--mode live was removed in ABI v3 (deceptive label); use --mode bot for bot_policy, --mode replay, or --mode pipe");
    }
    uint64_t seed = args.getU64("--seed", 20261227ULL);
    const bool has_explicit_ticks = args.has("--ticks");
    const bool has_explicit_speed = args.has("--speed");
    uint32_t ticks = args.getU32("--ticks", 180u);
    std::string out_dir = args.get("--out");
    std::string record_path = args.get("--record");
    std::string input_path = args.get("--input");
    std::string config_path = args.get("--config");
    std::string data_pack_path = args.get("--data-pack");
    std::string speed_str = args.get("--speed", "1/1");
    std::string pipe_fmt = args.get("--pipe-format", "bin");
    int64_t render_tick = args.has("--render-tick") ? static_cast<int64_t>(args.getU32("--render-tick", 60u)) : -1;
    std::string wav_path = args.get("--write-wav");
    std::string prewrite_path = args.get("--write-prewrite");

    if (args.has("--sandbox")) {
        if (mode == "pipe") {
            throw std::runtime_error("--sandbox is supported for --mode bot|replay");
        }
        std::vector<std::string> wargs = {
            "--op", "run",
            "--plugin", game_so,
            "--mode", mode
        };
        if (mode != "replay" || has_explicit_ticks) {
            wargs.push_back("--ticks");
            wargs.push_back(std::to_string(ticks));
        }
        if (mode != "replay" || has_explicit_speed) {
            wargs.push_back("--speed");
            wargs.push_back(speed_str);
        }
        if (args.has("--seed")) { wargs.push_back("--seed"); wargs.push_back(std::to_string(seed)); }
        if (!out_dir.empty()) { wargs.push_back("--out"); wargs.push_back(out_dir); }
        if (!record_path.empty()) { wargs.push_back("--record"); wargs.push_back(record_path); }
        if (!input_path.empty()) { wargs.push_back("--input"); wargs.push_back(input_path); }
        if (!config_path.empty()) { wargs.push_back("--config"); wargs.push_back(config_path); }
        if (!data_pack_path.empty()) { wargs.push_back("--data-pack"); wargs.push_back(data_pack_path); }
        if (render_tick >= 0) { wargs.push_back("--render-tick"); wargs.push_back(std::to_string(render_tick)); }
        if (!wav_path.empty()) { wargs.push_back("--write-wav"); wargs.push_back(wav_path); }
        if (!prewrite_path.empty()) { wargs.push_back("--write-prewrite"); wargs.push_back(prewrite_path); }

        SandboxLimits slimits;
        slimits.timeout_ms = args.getU32("--timeout-ms", 10000u, 1u);
        slimits.memory_limit_bytes = args.getU64("--mem-limit-mb", 512) * 1024ULL * 1024ULL;
        slimits.cpu_limit_seconds = std::max<uint64_t>(2ULL, (slimits.timeout_ms + 999u) / 1000u);

        SandboxResult wres = runPluginWorker(wargs, {}, slimits);
        if (!wres.ok) {
            Json err = Json::object();
            err["status"] = "error";
            err["subcommand"] = "run";
            err["sandbox_isolated"] = true;
            err["timed_out"] = wres.timed_out;
            if (wres.crashed) {
                err["signal"] = wres.signal;
                err["signal_name"] = wres.signal_name;
            }
            err["reason"] = wres.reason;
            if (wres.payload.isObject() && wres.payload.has("error_code")) {
                err["error_code"] = wres.payload.at("error_code");
            } else {
                const size_t colon = wres.reason.find(':');
                if (colon != std::string::npos && colon > 0u && colon <= 48u) {
                    bool all_code = true;
                    for (size_t i = 0; i < colon; ++i) {
                        const char c = wres.reason[i];
                        if (!((c >= 'A' && c <= 'Z') || (c >= '0' && c <= '9') || c == '_')) {
                            all_code = false;
                            break;
                        }
                    }
                    if (all_code) err["error_code"] = wres.reason.substr(0, colon);
                }
            }
            std::cout << err.dump() << "\n";
            return 2;
        }
        std::cout << wres.payload.dump(2) << "\n";
        return 0;
    }

    std::vector<uint8_t> cfg_bytes, dp_bytes;
    if (!config_path.empty()) cfg_bytes = readRegularFileOnce(config_path, false).bytes;
    if (!data_pack_path.empty()) dp_bytes = readRegularFileOnce(data_pack_path, false).bytes;
    AeHostSpeedV3 host_speed = parseSpeedArg(speed_str);

    InputTapeV3Data replay_tape;
    if (mode == "replay") {
        if (input_path.empty()) {
            throw std::runtime_error("replay mode requires --input <tape.aei3|aei1>");
        }
        readAnyInputTape(input_path, replay_tape);
        if (args.has("--seed") && seed != replay_tape.header.seed) {
            throw std::runtime_error(
                "SEED_MISMATCH_IN_REPLAY: explicit --seed (" + std::to_string(seed) +
                ") does not match tape header seed (" + std::to_string(replay_tape.header.seed) + ")");
        }
        seed  = replay_tape.header.seed;
        if (!has_explicit_ticks) {
            ticks = replay_tape.header.tick_count;
        }
        if (!has_explicit_speed && replay_tape.header.speed_den > 0u) {
            host_speed = ae_host_speed_v3_make(replay_tape.header.speed_num, replay_tape.header.speed_den);
        }
    } else if (mode != "bot" && mode != "pipe") {
        throw std::runtime_error("Unknown --mode (expected bot|replay|pipe): " + mode);
    }

    GamePlugin plugin;
    plugin.load(game_so);
    const AeGameV3* api = plugin.v3Api();
    const AeGameSpecV3& spec = plugin.v3Spec();
    const uint32_t tick_hz = plugin.tickHz();
    const uint32_t sample_hz = plugin.sampleHz();

    if (mode == "bot" && !api->bot_policy) {
        throw std::runtime_error(
            "MISSING_BOT_POLICY: plugin '" + std::string(spec.game_id) +
            "' does not expose bot_policy required for --mode bot");
    }

    if (!out_dir.empty()) fs::create_directories(out_dir);

    if (mode == "pipe") {
        if (!wav_path.empty() || !prewrite_path.empty() || render_tick >= 0) {
            throw std::runtime_error(
                "UNSUPPORTED_PIPE_OPTION: --write-wav, --write-prewrite, and --render-tick are not supported in --mode pipe");
        }
        if (pipe_fmt != "bin" && pipe_fmt != "jsonl") {
            throw std::runtime_error("Unsupported --pipe-format (expected bin|jsonl): " + pipe_fmt);
        }
        if (pipe_fmt == "bin" && plugin.abiKind() != PluginAbiKind::V1) {
            throw std::runtime_error(
                "UNSUPPORTED_LEGACY_PIPE: --pipe-format bin requires an ABI v1 plugin supporting legacy AeStateFrame projection; "
                "use --pipe-format jsonl for ABI v2/v3 plugins");
        }
        AlignedStateBuffer state_buf(plugin.stateBytes(), plugin.stateAlign());
        uint64_t cfg_xxh3 = 0, dp_xxh3 = 0;
        const int init_rc = plugin.createV3(seed,
                                            cfg_bytes.empty() ? nullptr : cfg_bytes.data(),
                                            static_cast<uint32_t>(cfg_bytes.size()),
                                            dp_bytes.empty() ? nullptr : dp_bytes.data(),
                                            static_cast<uint32_t>(dp_bytes.size()),
                                            state_buf.data(), &cfg_xxh3, &dp_xxh3);
        if (init_rc != AE_V3_OK) {
            throw std::runtime_error("Plugin create_v3() failed (" + plugin.formatLastError(init_rc, state_buf.data()) + ")");
        }
        Sha256 state_chain, hud_chain, contact_chain, audio_chain;

        if (pipe_fmt == "bin") {
            AePipeHeader hdr{};
            std::memcpy(hdr.magic, "AEPIPE01", 8);
            hdr.abi_version = AE_ABI_VERSION_1;
            hdr.obs_bytes = sizeof(AePipeObservation);
            hdr.layout_hash = ae_abi_compute_layout_hash();
            hdr.seed = seed;
            hdr.tick_hz = tick_hz;
            hdr.input_bytes = sizeof(AeInputFrame);
            hdr.hud_slots = AE_ABI_HUD_SLOTS;
            std::cout.write(reinterpret_cast<const char*>(&hdr), sizeof(hdr));
            std::cout.flush();
            if (!std::cout) {
                plugin.destroyV3(state_buf.data());
                throw std::runtime_error("PIPE_WRITE_ERROR: failed writing binary pipe header");
            }
        } else {
            Json h = Json::object();
            h["type"] = "header";
            h["abi_version"] = static_cast<int64_t>(AE_ABI_VERSION_3);
            h["input_source"] = "external_pipe";
            h["abi_v3_layout_hash"] = hexU64(ae_abi_v3_compute_layout_hash());
            h["seed"] = seed;
            h["tick_hz"] = static_cast<int64_t>(tick_hz);
            std::cout << h.dump() << "\n" << std::flush;
            if (!std::cout) {
                plugin.destroyV3(state_buf.data());
                throw std::runtime_error("PIPE_WRITE_ERROR: failed writing JSONL pipe header");
            }
        }

        std::vector<AeInputFrame> recorded_v1;
        std::vector<AeInputEventV3> recorded_v3;
        recorded_v3.reserve(ticks);
        AeHudSlotV2 hud_v2[AE_ABI_HUD_SLOTS]{};
        AeContactEventV2 contacts[AE_ABI_MAX_CONTACTS]{};
        AeAudioEventV3 audio[AE_ABI_MAX_AUDIO_EVENTS]{};
        uint32_t executed = 0;

        const bool is_paused_speed = (host_speed.paused_flag != 0u);
        const uint32_t effective_ticks = is_paused_speed ? 0u : ticks;

        for (uint32_t t = 0; t < effective_ticks; ++t) {
            AeInputFrame in1{};
            AeInputEventV3 ev{};
            if (pipe_fmt == "bin") {
                std::cin.read(reinterpret_cast<char*>(&in1), sizeof(in1));
                const std::streamsize got = std::cin.gcount();
                if (got == 0 && std::cin.eof()) break;
                if (got != static_cast<std::streamsize>(sizeof(in1))) {
                    plugin.destroyV3(state_buf.data());
                    throw std::runtime_error(
                        "TRUNCATED_PIPE_FRAME: partial binary AeInputFrame on stdin (" +
                        std::to_string(got) + " of " + std::to_string(sizeof(in1)) + " bytes)");
                }
                ev.tick       = t;
                ev.command_id = t + 1u;
                ev.action     = in1.action_arg;
                ev.flags      = in1.buttons;
                ev.v[0]       = in1.move_x;
                ev.v[1]       = in1.move_z;
                ev.v[2]       = in1.cursor_x;
                ev.v[3]       = in1.cursor_y;
            } else {
                std::string line;
                if (!std::getline(std::cin, line)) {
                    if (std::cin.eof() && line.empty()) break;
                    plugin.destroyV3(state_buf.data());
                    throw std::runtime_error("PIPE_READ_ERROR: failed reading JSONL input at tick " + std::to_string(t));
                }
                if (line.empty()) {
                    plugin.destroyV3(state_buf.data());
                    throw std::runtime_error("MALFORMED_PIPE_JSONL: empty JSON line at tick " + std::to_string(t));
                }
                Json j = Json::parse(line);
                ev.tick       = t;
                ev.command_id = static_cast<uint32_t>(j.has("command_id") ? j.at("command_id").asU64() : (t + 1u));
                ev.action     = static_cast<uint32_t>(j.has("action") ? j.at("action").asInt()
                                    : (j.has("action_arg") ? j.at("action_arg").asInt() : 0));
                ev.flags      = static_cast<uint32_t>(j.has("flags") ? j.at("flags").asInt()
                                    : (j.has("buttons") ? j.at("buttons").asInt() : 0));
                ev.v[0]       = j.has("move_x") ? j.at("move_x").asInt() : 0;
                ev.v[1]       = j.has("move_z") ? j.at("move_z").asInt() : 0;
                ev.v[2]       = j.has("cursor_x") ? j.at("cursor_x").asInt() : 0;
                ev.v[3]       = j.has("cursor_y") ? j.at("cursor_y").asInt() : 0;
                in1.tick = t;
                in1.move_x = static_cast<int8_t>(ev.v[0]);
                in1.move_z = static_cast<int8_t>(ev.v[1]);
                in1.buttons = static_cast<uint16_t>(ev.flags);
                in1.cursor_x = static_cast<int16_t>(ev.v[2]);
                in1.cursor_y = static_cast<int16_t>(ev.v[3]);
                in1.action_arg = static_cast<uint16_t>(ev.action);
            }
            in1.tick = t;
            recorded_v1.push_back(in1);
            recorded_v3.push_back(ev);

            AeStepSummaryV3 sum{};
            AeCommandResultV3 cr{};
            uint32_t rcc = 1u;
            if (plugin.stepV3(state_buf.data(), &ev, 1u, nullptr, 0u, &host_speed, &sum, &cr, &rcc) != AE_V3_OK) {
                plugin.destroyV3(state_buf.data());
                throw std::runtime_error("Plugin step_v3() failed in pipe mode at tick " + std::to_string(t));
            }
            uint32_t hc = AE_ABI_HUD_SLOTS, cc = AE_ABI_MAX_CONTACTS, ac = AE_ABI_MAX_AUDIO_EVENTS;
            std::memset(hud_v2, 0, sizeof(hud_v2));
            if (api->extract_step_events) {
                const int ex_rc = api->extract_step_events(state_buf.data(), hud_v2, &hc, contacts, &cc, audio, &ac);
                if (ex_rc != AE_V3_OK || hc > AE_ABI_HUD_SLOTS ||
                    cc > AE_ABI_MAX_CONTACTS || ac > AE_ABI_MAX_AUDIO_EVENTS) {
                    plugin.destroyV3(state_buf.data());
                    throw std::runtime_error("Plugin extract_step_events() failed in pipe mode at tick " + std::to_string(t));
                }
            } else {
                hc = cc = ac = 0u;
            }
            AePipeObservation obs{};
            std::memset(&obs, 0, sizeof(obs));
            if (pipe_fmt == "bin") {
                if (!plugin.extractLegacyV1StateFrame(state_buf.data(), &obs.state)) {
                    plugin.destroyV3(state_buf.data());
                    throw std::runtime_error(
                        "UNSUPPORTED_LEGACY_PIPE: plugin did not provide legacy AeStateFrame at tick " + std::to_string(t));
                }
            }
            convertHudV2ToSlots(hud_v2, hc, t, spec.render_width, spec.render_height, obs.hud);

            state_chain.update(&sum, sizeof(sum));
            hud_chain.update(obs.hud, sizeof(obs.hud));
            if (cc > 0u) contact_chain.update(contacts, cc * sizeof(AeContactEventV2));
            if (ac > 0u) audio_chain.update(audio, ac * sizeof(AeAudioEventV3));
            ++executed;

            if (pipe_fmt == "bin") {
                std::cout.write(reinterpret_cast<const char*>(&obs), sizeof(obs));
                std::cout.flush();
            } else {
                std::cout << obsV3ToJson(sum, obs.hud, hc).dump() << "\n" << std::flush;
            }
            if (!std::cout) {
                plugin.destroyV3(state_buf.data());
                throw std::runtime_error("PIPE_WRITE_ERROR: failed writing observation at tick " + std::to_string(t));
            }
        }

        if (!record_path.empty()) {
            if (record_path.size() >= 5 && record_path.substr(record_path.size() - 5) == ".aei1") {
                writeInputTape(record_path, seed, tick_hz, spec.game_id, recorded_v1);
            } else {
                writeInputTapeV3(record_path, seed, tick_hz, spec.game_id,
                                 cfg_xxh3, dp_xxh3, host_speed.speed_num, host_speed.speed_den,
                                 executed, recorded_v3, {});
            }
        }
        if (!out_dir.empty()) {
            Json rep = Json::object();
            rep["mode"] = "pipe";
            rep["input_source"] = "external_pipe";
            rep["visual_quality"] = "not_measured";
            rep["pipe_format"] = pipe_fmt;
            rep["obs_bytes"] = static_cast<int64_t>(sizeof(AePipeObservation));
            rep["ticks_executed"] = static_cast<int64_t>(executed);
            auto sb = state_chain.finalBytes();
            auto hb = hud_chain.finalBytes();
            auto cb = contact_chain.finalBytes();
            auto ab = audio_chain.finalBytes();
            rep["state_chain_sha256"] = Sha256::toHex(sb.data());
            rep["hud_chain_sha256"] = Sha256::toHex(hb.data());
            rep["contact_chain_sha256"] = Sha256::toHex(cb.data());
            rep["audio_chain_sha256"] = Sha256::toHex(ab.data());
            writeTextFileChecked(fs::path(out_dir) / "pipe_report.json", rep.dump(2) + "\n");
        }
        plugin.destroyV3(state_buf.data());
        return 0;
    }

    // bot or replay mode (in-process)

    using Clock = std::chrono::steady_clock;
    auto t0 = Clock::now();

    Sha256 state_chain, hud_chain, contact_chain, audio_chain;
    std::vector<AeInputEventV3> recorded_v3;
    std::vector<AeInputFrame> recorded_v1;
    recorded_v3.reserve(ticks);

    const uint32_t samples_per_tick = static_cast<uint32_t>(plugin.samplesPerTick());
    const bool collect_audio = (!wav_path.empty() || !prewrite_path.empty());
    std::vector<float> master_f32;
    if (collect_audio) master_f32.reserve(size_t(ticks) * samples_per_tick * 2);

    uint64_t total_contacts = 0;
    uint64_t total_audio_events = 0;
    uint64_t contact_sample_offset_max = 0;
    uint64_t contact_without_sound = 0;
    uint32_t hud_overlaps_total = 0;
    uint32_t hud_oob_total = 0;
    double hud_min_contrast = 21.0;
    uint64_t l3_mask_acc = 0;

    AeStepSummaryV3 last_sum{};
    AeRenderTelemetry render_tel{};
    AeRenderSourceKind render_src = AE_RENDER_SOURCE_UNOBSERVED;
    bool did_render = false;
    std::string rendered_frame_path;

    AeHudSlotV2 hud_v2[AE_ABI_HUD_SLOTS]{};
    AeHudSlot hud_insp[AE_ABI_HUD_SLOTS]{};
    AeContactEventV2 contacts[AE_ABI_MAX_CONTACTS]{};
    AeAudioEventV3 audio[AE_ABI_MAX_AUDIO_EVENTS]{};
    std::vector<AeCommandResultV3> cmd_results;

    uint64_t cfg_xxh3 = 0, dp_xxh3 = 0;
    uint64_t final_state_hash = 0;
    std::string state_chain_hex;
    std::string cmd_results_sha256;
    std::string reference_pcm_sha256;
    std::string final_frame_sha256;
    uint64_t accepted_cmds = 0;
    uint64_t rejected_cmds = 0;
    uint32_t ticks_advanced = 0u;
    bool is_paused_speed = (host_speed.paused_flag != 0u);

    if (mode == "replay") {
        ae::core::CanonicalTapeViewV3 tapeView{};
        tapeView.header        = replay_tape.header;
        if (has_explicit_speed) {
            tapeView.header.speed_num = host_speed.speed_num;
            tapeView.header.speed_den = host_speed.speed_den ? host_speed.speed_den : 1u;
        }
        tapeView.events        = replay_tape.events.empty() ? nullptr : replay_tape.events.data();
        tapeView.event_count   = replay_tape.events.size();
        tapeView.payload_bytes = replay_tape.payload_bytes.empty() ? nullptr : replay_tape.payload_bytes.data();
        tapeView.payload_size  = replay_tape.payload_bytes.size();
        tapeView.is_legacy_v1  = replay_tape.is_legacy_v1;

        ae::core::CanonicalStepperOptionsV3 runOpts{};
        runOpts.header_opts.is_legacy_v1 = replay_tape.is_legacy_v1;
        runOpts.header_opts.tape_label   = "replay_tape";
        runOpts.has_tick_limit           = has_explicit_ticks;
        runOpts.tick_limit               = ticks;
        runOpts.extract_step_events      = true;
        runOpts.synth_audio              = true;
        runOpts.validate_header          = true;

        ae::core::CanonicalTapeResultV3 canonicalRes{};
        ae::core::CanonicalTapeStepperV3 canonicalStepper;
        const auto ierr = canonicalStepper.init(
            api, spec, tapeView,
            cfg_bytes.empty() ? nullptr : cfg_bytes.data(), cfg_bytes.size(),
            dp_bytes.empty() ? nullptr : dp_bytes.data(), dp_bytes.size(),
            runOpts);
        if (!ierr.ok) {
            throw std::runtime_error(ierr.formatted());
        }
        const uint32_t plannedTicks = canonicalStepper.plannedTicks();
        for (uint32_t stepIdx = 0u; stepIdx < plannedTicks; ++stepIdx) {
            ae::core::CanonicalStepOutputV3 step{};
            const auto serr = canonicalStepper.stepNextTick(step);
            if (!serr.ok) {
                throw std::runtime_error(serr.formatted());
            }
            if (!step.advanced) {
                break;
            }
            const void* statePtr = canonicalStepper.state();
            const uint32_t t = step.tick_index;
            l3_mask_acc |= step.summary.l3_event_mask;

            const uint32_t hc = static_cast<uint32_t>(std::min<size_t>(step.hud_slots.size(), AE_ABI_HUD_SLOTS));
            const uint32_t cc = static_cast<uint32_t>(step.contacts.size());
            const uint32_t ac = static_cast<uint32_t>(step.audio_events.size());
            convertHudV2ToSlots(step.hud_slots.data(), hc, t, spec.render_width, spec.render_height, hud_insp);

            hud_chain.update(hud_insp, sizeof(hud_insp));
            if (cc > 0u) contact_chain.update(step.contacts.data(), cc * sizeof(AeContactEventV2));
            if (ac > 0u) audio_chain.update(step.audio_events.data(), ac * sizeof(AeAudioEventV3));
            total_contacts += cc;
            total_audio_events += ac;

            // Genre-neutral audio sample-time sync measurement (no combat-genre "damage > 0 requires contact SFX" rule).
            const uint64_t expected_sample = static_cast<uint64_t>(t) * samples_per_tick;
            for (uint32_t ai = 0; ai < ac; ++ai) {
                if (step.audio_events[ai].cue_id != AE_CUE_CONTACT &&
                    step.audio_events[ai].sample_time == 0u) {
                    continue;
                }
                const uint64_t diff = (step.audio_events[ai].sample_time >= expected_sample)
                    ? (step.audio_events[ai].sample_time - expected_sample)
                    : (expected_sample - step.audio_events[ai].sample_time);
                if (diff > contact_sample_offset_max) contact_sample_offset_max = diff;
            }

            HudInspectResult hr = inspectHudSlots(hud_insp, hc);
            hud_overlaps_total += hr.overlap_pairs;
            hud_oob_total += hr.out_of_safe_area;
            if (hr.active_slots > 0 && hr.min_wcag_contrast < hud_min_contrast) {
                hud_min_contrast = hr.min_wcag_contrast;
            }

            if (collect_audio && !step.audio_pcm.empty()) {
                master_f32.insert(master_f32.end(), step.audio_pcm.begin(), step.audio_pcm.end());
            }

            if (render_tick >= 0 && static_cast<int64_t>(t) == render_tick) {
                FrameImage img;
                img.width = spec.render_width ? spec.render_width : 64u;
                img.height = spec.render_height ? spec.render_height : 64u;
                render_src = plugin.renderCpuFrameV3(statePtr, img.width, img.height,
                                                     img.rgb, &img.depth, &img.ids, &render_tel);
                img.nan_pixels = render_tel.nan_pixels;
                img.inf_pixels = render_tel.inf_pixels;
                did_render = true;
                if (render_src != AE_RENDER_SOURCE_UNOBSERVED && !out_dir.empty()) {
                    rendered_frame_path = (fs::path(out_dir) / (mode + "_frame.aeraw")).string();
                    writeAeraw(rendered_frame_path, img);
                    writePngRgb24((fs::path(out_dir) / (mode + "_frame.png")).string(),
                                  img.width, img.height, img.rgb.data());
                }
            }
        }
        ae::core::CanonicalTrailingOutputV3 trailing{};
        const auto terr = canonicalStepper.applyTrailingBoundary(&trailing);
        if (!terr.ok) {
            throw std::runtime_error(terr.formatted());
        }
        final_frame_sha256 = computeCanonicalBuildFrameSha256(
            api, canonicalStepper.state(), canonicalStepper.prevState(), 1.0);
        canonicalRes = canonicalStepper.finishResult();

        cfg_xxh3             = canonicalRes.config_hash;
        dp_xxh3              = canonicalRes.data_pack_hash;
        ticks_advanced       = static_cast<uint32_t>(canonicalRes.ticks_executed);
        last_sum             = canonicalRes.last_summary;
        final_state_hash     = canonicalRes.final_state_hash;
        host_speed           = canonicalRes.final_speed;
        is_paused_speed      = (host_speed.paused_flag != 0u);
        state_chain_hex      = canonicalRes.state_chain_sha256;
        cmd_results_sha256   = canonicalRes.command_results_sha256;
        reference_pcm_sha256 = canonicalRes.reference_pcm_sha256;
        accepted_cmds        = canonicalRes.accepted_commands;
        rejected_cmds        = canonicalRes.rejected_commands;
        if (ticks_advanced == 0u && is_paused_speed) {
            last_sum.exec_state = AE_EXEC_PAUSED;
            last_sum.speed_num  = host_speed.speed_num;
            last_sum.speed_den  = host_speed.speed_den;
        }
        recorded_v3 = replay_tape.events;
        for (const auto& ev : recorded_v3) {
            AeInputFrame f1{};
            f1.tick       = static_cast<uint32_t>(ev.tick);
            f1.move_x     = static_cast<int8_t>(std::clamp<int64_t>(ev.v[0], -127, 127));
            f1.move_z     = static_cast<int8_t>(std::clamp<int64_t>(ev.v[1], -127, 127));
            f1.buttons    = static_cast<uint16_t>(ev.flags & 0xFFFFu);
            f1.cursor_x   = static_cast<int16_t>(std::clamp<int64_t>(ev.v[2], -32768, 32767));
            f1.cursor_y   = static_cast<int16_t>(std::clamp<int64_t>(ev.v[3], -32768, 32767));
            f1.action_arg = static_cast<uint16_t>(ev.action & 0xFFFFu);
            recorded_v1.push_back(f1);
        }
    } else {
        AlignedStateBuffer state_buf(plugin.stateBytes(), plugin.stateAlign());
        const int init_rc = plugin.createV3(seed,
                                            cfg_bytes.empty() ? nullptr : cfg_bytes.data(),
                                            static_cast<uint32_t>(cfg_bytes.size()),
                                            dp_bytes.empty() ? nullptr : dp_bytes.data(),
                                            static_cast<uint32_t>(dp_bytes.size()),
                                            state_buf.data(), &cfg_xxh3, &dp_xxh3);
        if (init_rc != AE_V3_OK) {
            throw std::runtime_error("Plugin create_v3() failed (" + plugin.formatLastError(init_rc, state_buf.data()) + ")");
        }

        const uint32_t effective_ticks = is_paused_speed ? 0u : ticks;
        for (uint32_t t = 0; t < effective_ticks; ++t) {
            AeInputEventV3 ev{};
            if (api->bot_policy) api->bot_policy(state_buf.data(), 0u, &ev);
            ev.tick = t;
            ev.command_id = t + 1u;
            recorded_v3.push_back(ev);
            AeInputFrame f1{};
            f1.tick       = static_cast<uint32_t>(ev.tick);
            f1.move_x     = static_cast<int8_t>(std::clamp<int64_t>(ev.v[0], -127, 127));
            f1.move_z     = static_cast<int8_t>(std::clamp<int64_t>(ev.v[1], -127, 127));
            f1.buttons    = static_cast<uint16_t>(ev.flags & 0xFFFFu);
            f1.cursor_x   = static_cast<int16_t>(std::clamp<int64_t>(ev.v[2], -32768, 32767));
            f1.cursor_y   = static_cast<int16_t>(std::clamp<int64_t>(ev.v[3], -32768, 32767));
            f1.action_arg = static_cast<uint16_t>(ev.action & 0xFFFFu);
            recorded_v1.push_back(f1);

            cmd_results.resize(1u);
            uint32_t res_cnt = 1u;
            AeStepSummaryV3 st{};
            if (plugin.stepV3(state_buf.data(), &ev, 1u, nullptr, 0u,
                              &host_speed, &st, cmd_results.data(), &res_cnt) != AE_V3_OK) {
                plugin.destroyV3(state_buf.data());
                throw std::runtime_error("Plugin step_v3() failed at tick " + std::to_string(t));
            }
            last_sum = st;
            final_state_hash = st.state_hash_64;
            ++ticks_advanced;
            l3_mask_acc |= st.l3_event_mask;

            uint32_t hc = AE_ABI_HUD_SLOTS, cc = AE_ABI_MAX_CONTACTS, ac = AE_ABI_MAX_AUDIO_EVENTS;
            std::memset(hud_v2, 0, sizeof(hud_v2));
            if (api->extract_step_events) {
                if (api->extract_step_events(state_buf.data(), hud_v2, &hc, contacts, &cc, audio, &ac) != AE_V3_OK ||
                    hc > AE_ABI_HUD_SLOTS || cc > AE_ABI_MAX_CONTACTS || ac > AE_ABI_MAX_AUDIO_EVENTS) {
                    plugin.destroyV3(state_buf.data());
                    throw std::runtime_error("Plugin extract_step_events failed");
                }
            } else {
                hc = cc = ac = 0u;
            }
            convertHudV2ToSlots(hud_v2, hc, t, spec.render_width, spec.render_height, hud_insp);

            state_chain.update(&st, sizeof(st));
            hud_chain.update(hud_insp, sizeof(hud_insp));
            if (cc > 0u) contact_chain.update(contacts, cc * sizeof(AeContactEventV2));
            if (ac > 0u) audio_chain.update(audio, ac * sizeof(AeAudioEventV3));
            total_contacts += cc;
            total_audio_events += ac;

            // Genre-neutral audio sample-time sync measurement (no combat-genre "damage > 0 requires contact SFX" rule).
            const uint64_t expected_sample = static_cast<uint64_t>(t) * samples_per_tick;
            for (uint32_t ai = 0; ai < ac; ++ai) {
                if (audio[ai].cue_id != AE_CUE_CONTACT && audio[ai].sample_time == 0u) {
                    continue;
                }
                const uint64_t diff = (audio[ai].sample_time >= expected_sample)
                    ? (audio[ai].sample_time - expected_sample)
                    : (expected_sample - audio[ai].sample_time);
                if (diff > contact_sample_offset_max) contact_sample_offset_max = diff;
            }

            HudInspectResult hr = inspectHudSlots(hud_insp, hc);
            hud_overlaps_total += hr.overlap_pairs;
            hud_oob_total += hr.out_of_safe_area;
            if (hr.active_slots > 0 && hr.min_wcag_contrast < hud_min_contrast) {
                hud_min_contrast = hr.min_wcag_contrast;
            }

            if (collect_audio) {
                std::vector<float> blk(size_t(samples_per_tick) * 2, 0.0f);
                if (api->synth_audio_block) {
                    if (api->synth_audio_block(state_buf.data(), expected_sample, samples_per_tick,
                                               sample_hz, blk.data()) != AE_V3_OK) {
                        plugin.destroyV3(state_buf.data());
                        throw std::runtime_error("Plugin synth_audio_block() failed");
                    }
                }
                master_f32.insert(master_f32.end(), blk.begin(), blk.end());
            }

            if (render_tick >= 0 && static_cast<int64_t>(t) == render_tick) {
                FrameImage img;
                img.width = spec.render_width ? spec.render_width : 64u;
                img.height = spec.render_height ? spec.render_height : 64u;
                render_src = plugin.renderCpuFrameV3(state_buf.data(), img.width, img.height,
                                                     img.rgb, &img.depth, &img.ids, &render_tel);
                img.nan_pixels = render_tel.nan_pixels;
                img.inf_pixels = render_tel.inf_pixels;
                did_render = true;
                if (render_src != AE_RENDER_SOURCE_UNOBSERVED && !out_dir.empty()) {
                    rendered_frame_path = (fs::path(out_dir) / (mode + "_frame.aeraw")).string();
                    writeAeraw(rendered_frame_path, img);
                    writePngRgb24((fs::path(out_dir) / (mode + "_frame.png")).string(),
                                  img.width, img.height, img.rgb.data());
                }
            }
        }

        if (is_paused_speed) {
            last_sum.exec_state = AE_EXEC_PAUSED;
            last_sum.speed_num  = host_speed.speed_num;
            last_sum.speed_den  = host_speed.speed_den;
        }
        auto sb = state_chain.finalBytes();
        state_chain_hex = Sha256::toHex(sb.data());
        plugin.destroyV3(state_buf.data());
    }

    if (!record_path.empty()) {
        if (record_path.size() >= 5 && record_path.substr(record_path.size() - 5) == ".aei1") {
            writeInputTape(record_path, seed, tick_hz, spec.game_id, recorded_v1);
        } else {
            writeInputTapeV3(record_path, seed, tick_hz, spec.game_id,
                             cfg_xxh3, dp_xxh3,
                             (mode == "replay") ? replay_tape.header.speed_num : host_speed.speed_num,
                             (mode == "replay") ? replay_tape.header.speed_den : host_speed.speed_den,
                             ticks_advanced, recorded_v3, replay_tape.payload_bytes);
        }
    }
    if (!prewrite_path.empty()) writePrewriteF32(prewrite_path, sample_hz, master_f32);
    if (!wav_path.empty()) writeWavPcm24(wav_path, sample_hz, master_f32);

    auto t1 = Clock::now();
    double elapsed_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
    auto hb = hud_chain.finalBytes();
    auto cb = contact_chain.finalBytes();
    auto ab = audio_chain.finalBytes();
    const char* out_nm = api->get_outcome_name ? api->get_outcome_name(last_sum.outcome_id) : "none";

    Json rep = Json::object();
    rep["protocol"] = "ae-run/v3";
    rep["mode"] = mode;
    rep["input_source"] = (mode == "bot") ? "bot_policy" : "recorded_tape";
    rep["visual_quality"] = "not_measured";
    rep["game_id"] = std::string(spec.game_id);
    rep["abi_version"] = static_cast<int64_t>(plugin.abiVersion());
    rep["abi_entry"] = std::string(pluginAbiKindName(plugin.abiKind()));
    rep["abi_v3_layout_hash"] = hexU64(ae_abi_v3_compute_layout_hash());
    rep["config_xxh3_64"] = hexU64(cfg_xxh3);
    rep["data_pack_xxh3_64"] = hexU64(dp_xxh3);
    rep["speed_num"] = static_cast<int64_t>(host_speed.speed_num);
    rep["speed_den"] = static_cast<int64_t>(host_speed.speed_den);
    rep["paused"] = is_paused_speed;
    rep["seed"] = seed;
    rep["ticks_requested"] = static_cast<int64_t>(ticks);
    rep["ticks_advanced"] = static_cast<int64_t>(ticks_advanced);
    rep["ticks"] = static_cast<int64_t>(ticks_advanced);
    rep["elapsed_ms"] = elapsed_ms;
    rep["exec_state"] = static_cast<int64_t>(last_sum.exec_state);
    rep["outcome_id"] = static_cast<int64_t>(last_sum.outcome_id);
    rep["outcome_name"] = std::string(out_nm ? out_nm : "");
    rep["entity_count"] = static_cast<int64_t>(last_sum.entity_count);
    rep["contacts"] = static_cast<int64_t>(total_contacts);
    rep["audio_events"] = static_cast<int64_t>(total_audio_events);
    rep["contact_sample_offset_max"] = static_cast<int64_t>(contact_sample_offset_max);
    rep["contact_without_sound"] = static_cast<int64_t>(contact_without_sound);
    rep["hud_overlap_pairs"] = static_cast<int64_t>(hud_overlaps_total);
    rep["hud_out_of_safe_area"] = static_cast<int64_t>(hud_oob_total);
    rep["hud_min_wcag_contrast"] = hud_min_contrast;
    rep["l3_event_mask"] = hexU64(l3_mask_acc);
    rep["final_state_hash_64"] = hexU64(final_state_hash);
    rep["state_chain_sha256"] = state_chain_hex;
    if (mode == "replay") {
        rep["command_results_sha256"] = cmd_results_sha256;
        rep["reference_pcm_sha256"] = reference_pcm_sha256;
        rep["final_frame_sha256"] = final_frame_sha256;
        rep["command_accepted"] = static_cast<int64_t>(accepted_cmds);
        rep["command_rejected"] = static_cast<int64_t>(rejected_cmds);
    }
    rep["hud_chain_sha256"] = Sha256::toHex(hb.data());
    rep["contact_chain_sha256"] = Sha256::toHex(cb.data());
    rep["audio_chain_sha256"] = Sha256::toHex(ab.data());
    if (did_render) {
        Json rt = Json::object();
        rt["tick"] = render_tick;
        rt["render_source"] = std::string(renderSourceKindName(render_src));
        rt["width"] = static_cast<int64_t>(render_tel.width);
        rt["height"] = static_cast<int64_t>(render_tel.height);
        rt["nan_pixels"] = static_cast<int64_t>(render_tel.nan_pixels);
        rt["inf_pixels"] = static_cast<int64_t>(render_tel.inf_pixels);
        rt["frame_sha256"] = Sha256::toHex(render_tel.frame_sha256);
        if (!rendered_frame_path.empty()) rt["frame_path"] = rendered_frame_path;
        rep["render"] = rt;
    }

    if (!out_dir.empty()) {
        writeTextFileChecked(fs::path(out_dir) / (mode + "_report.json"), rep.dump(2) + "\n");
    }

    std::cout << rep.dump(2) << "\n";
    return 0;
}

int cmdFuzz(const ArgMap& args) {
    args.validateAllowed(
        {"--game", "--ticks", "--seed", "--max-ticks-per-run", "--threads", "--timeout-ms",
         "--mem-limit-mb", "--out", "--golden", "--config", "--data-pack"},
        {"--sandbox", "--in-process", "--require-l3", "--no-shrink"}
    );
    const std::string config_path = args.get("--config");
    const std::string dp_path     = args.get("--data-pack");
    const bool has_threads_flag   = args.has("--threads");
    const bool has_golden         = args.has("--golden") && !args.get("--golden").empty();
    const uint32_t req_threads    = args.getU32("--threads", 1u, 1u);
    const uint32_t max_ticks_run  = args.getU32("--max-ticks-per-run", 240u, 1u);

    if (has_threads_flag && !args.has("--sandbox")) {
        GamePlugin plugin;
        plugin.load(args.req("--game"));

        ParallelFuzzOptions popts;
        popts.num_threads       = req_threads;
        popts.target_ticks      = args.getU64("--ticks", 200000);
        popts.seed              = args.getU64("--seed", 20261227ULL);
        popts.max_ticks_per_run = max_ticks_run;
        popts.require_l3        = args.has("--require-l3");
        popts.enable_shrink     = !args.has("--no-shrink");
        popts.out_dir           = args.get("--out");
        if (!config_path.empty()) popts.config_bytes = readRegularFileOnce(config_path, false).bytes;
        if (!dp_path.empty())     popts.data_pack_bytes = readRegularFileOnce(dp_path, false).bytes;

        ParallelFuzzSummary ps = runFuzzerV3Parallel(plugin, popts);
        Json rep = parallelFuzzV3ToJson(ps);
        rep["game_id"] = std::string(plugin.v3Spec().game_id);
        rep["abi_version"] = static_cast<int64_t>(plugin.abiVersion());
        rep["seed"] = popts.seed;
        bool golden_ok = true;
        if (has_golden) {
            FuzzOptions gopts;
            gopts.target_ticks      = 0u;
            gopts.seed              = popts.seed;
            gopts.max_ticks_per_run = max_ticks_run;
            gopts.golden_path       = args.get("--golden");
            gopts.config_bytes      = popts.config_bytes;
            gopts.data_pack_bytes   = popts.data_pack_bytes;
            FuzzSummary gs = runFuzzer(plugin, gopts);
            Json g = Json::object();
            g["match"] = gs.golden_match;
            if (!gs.golden_match) g["first_diff_tick"] = static_cast<int64_t>(gs.golden_first_diff_tick);
            rep["l4_golden"] = g;
            golden_ok = gs.golden_match;
        }
        const bool ok = !ps.found_violation && ps.snapshot_mismatches == 0u &&
                        (!popts.require_l3 || ps.l3_uncovered_required == 0u) && golden_ok;
        rep["status"] = ok ? "pass" : "reject";
        if (!popts.out_dir.empty()) {
            writeTextFileChecked(fs::path(popts.out_dir) / "fuzz_report.json", rep.dump(2) + "\n");
        }
        std::cout << rep.dump(2) << "\n";
        return ok ? 0 : 1;
    }

    const bool use_sandbox = !args.has("--in-process");
    if (use_sandbox) {
        std::vector<std::string> wargs = {
            "--op", "fuzz",
            "--plugin", args.req("--game"),
            "--ticks", std::to_string(args.getU64("--ticks", 200000)),
            "--seed", std::to_string(args.getU64("--seed", 20261227ULL)),
            "--max-ticks-per-run", std::to_string(max_ticks_run)
        };
        if (has_threads_flag) { wargs.push_back("--threads"); wargs.push_back(std::to_string(req_threads)); }
        if (!config_path.empty()) { wargs.push_back("--config"); wargs.push_back(config_path); }
        if (!dp_path.empty()) { wargs.push_back("--data-pack"); wargs.push_back(dp_path); }
        if (args.has("--require-l3")) wargs.push_back("--require-l3");
        if (args.has("--no-shrink")) wargs.push_back("--no-shrink");
        if (args.has("--out")) { wargs.push_back("--out"); wargs.push_back(args.get("--out")); }
        if (args.has("--golden")) { wargs.push_back("--golden"); wargs.push_back(args.get("--golden")); }

        SandboxLimits slimits;
        slimits.timeout_ms = args.getU32("--timeout-ms", 10000u, 1u);
        slimits.memory_limit_bytes = args.getU64("--mem-limit-mb", 512) * 1024ULL * 1024ULL;
        slimits.cpu_limit_seconds = std::max<uint64_t>(2ULL, (slimits.timeout_ms + 999u) / 1000u);

        SandboxResult wres = runPluginWorker(wargs, {}, slimits);
        if (!wres.ok) {
            Json err = Json::object();
            err["status"] = "error";
            err["subcommand"] = "fuzz";
            err["sandbox_isolated"] = true;
            err["timed_out"] = wres.timed_out;
            if (wres.crashed) {
                err["signal"] = wres.signal;
                err["signal_name"] = wres.signal_name;
            }
            err["reason"] = wres.reason;
            std::cout << err.dump() << "\n";
            return 2;
        }
        Json rep = wres.payload;
        bool ok = (rep.has("fuzz_status") && rep.at("fuzz_status").asString() == "pass");
        rep["status"] = ok ? "pass" : "reject";
        rep["sandbox_isolated"] = true;
        std::cout << rep.dump(2) << "\n";
        return ok ? 0 : 1;
    }

    GamePlugin plugin;
    plugin.load(args.req("--game"));

    FuzzOptions opts;
    opts.target_ticks = args.getU64("--ticks", 200000);
    opts.seed = args.getU64("--seed", 20261227ULL);
    opts.max_ticks_per_run = max_ticks_run;
    opts.require_l3 = args.has("--require-l3");
    opts.enable_shrink = !args.has("--no-shrink");
    opts.out_dir = args.get("--out");
    opts.golden_path = args.get("--golden");
    if (!config_path.empty()) opts.config_bytes = readRegularFileOnce(config_path, false).bytes;
    if (!dp_path.empty())     opts.data_pack_bytes = readRegularFileOnce(dp_path, false).bytes;

    FuzzSummary s = runFuzzer(plugin, opts);

    Json rep = Json::object();
    rep["protocol"] = "ae-fuzz/v3";
    rep["game_id"] = std::string(plugin.v3Spec().game_id);
    rep["abi_version"] = static_cast<int64_t>(plugin.abiVersion());
    rep["seed"] = opts.seed;
    rep["ticks_executed"] = static_cast<int64_t>(s.ticks_executed);
    rep["runs_executed"] = static_cast<int64_t>(s.runs_executed);
    rep["elapsed_ms"] = s.elapsed_ms;
    rep["ticks_per_sec"] = s.ticks_per_sec;
    rep["snapshot_checks"] = static_cast<int64_t>(s.snapshot_checks);
    rep["snapshot_mismatches"] = static_cast<int64_t>(s.snapshot_mismatches);
    rep["has_check_invariants_hook"] = s.has_check_invariants_hook;
    rep["declares_custom_invariants"] = s.declares_custom_invariants;
    rep["missing_custom_invariants_hook"] = s.missing_custom_invariants_hook;
    rep["invariant_checks_executed"] = static_cast<int64_t>(s.invariant_checks_executed);
    if (s.missing_custom_invariants_hook) {
        rep["error_code"] = "MISSING_CUSTOM_INVARIANTS_HOOK";
    }
    rep["found_violation"] = s.found_violation;
    if (s.found_violation) {
        Json ce = Json::object();
        ce["violation_id"] = s.violation_id;
        ce["failing_seed"] = s.failing_seed;
        ce["failing_tick"] = static_cast<int64_t>(s.failing_tick);
        ce["original_len"] = static_cast<int64_t>(s.original_len);
        ce["minimal_len"] = static_cast<int64_t>(s.minimal_len);
        ce["shrink_ms"] = s.shrink_ms;
        ce["shrink_ticks"] = static_cast<int64_t>(s.shrink_ticks);
        if (!s.minimal_tape_sha256.empty()) ce["minimal_tape_sha256"] = s.minimal_tape_sha256;
        if (!s.minimal_tape_path.empty()) ce["minimal_tape"] = s.minimal_tape_path;
        rep["counterexample"] = ce;
    }

    Json l3 = Json::object();
    l3["total_cells"] = static_cast<int64_t>(s.l3_total_cells);
    l3["covered_cells"] = static_cast<int64_t>(s.l3_covered_cells);
    l3["required_cells"] = static_cast<int64_t>(s.l3_required_cells);
    l3["uncovered_required"] = static_cast<int64_t>(s.l3_uncovered_required);
    Json hits = Json::object();
    for (const auto& [name, cnt] : s.l3_hits) hits[name] = static_cast<int64_t>(cnt);
    l3["hits"] = hits;
    Json missing = Json::array();
    for (const auto& name : s.l3_missing_required) missing.push(name);
    l3["missing_required"] = missing;
    rep["l3_matrix"] = l3;

    if (s.golden_checked) {
        Json g = Json::object();
        g["match"] = s.golden_match;
        if (!s.golden_match) g["first_diff_tick"] = static_cast<int64_t>(s.golden_first_diff_tick);
        rep["l4_golden"] = g;
    }

    bool ok = !s.found_violation && s.snapshot_mismatches == 0 && (!opts.require_l3 || s.l3_uncovered_required == 0) &&
              (!s.golden_checked || s.golden_match);
    rep["status"] = ok ? "pass" : "reject";

    if (!opts.out_dir.empty()) {
        writeTextFileChecked(fs::path(opts.out_dir) / "fuzz_report.json", rep.dump(2) + "\n");
    }
    std::cout << rep.dump(2) << "\n";
    return ok ? 0 : 1;
}

int cmdSelfPlay(const ArgMap& args) {
    args.validateAllowed({"--game", "--seed", "--games", "--max-ticks", "--config", "--data-pack"});
    GamePlugin plugin;
    plugin.load(args.req("--game"));
    uint64_t seed = args.getU64("--seed", 20261227ULL);
    uint32_t games = args.getU32("--games", 1000u);
    uint32_t max_ticks = args.getU32("--max-ticks", 600u, 1u);
    std::vector<uint8_t> cfg_bytes, dp_bytes;
    if (args.has("--config")) cfg_bytes = readRegularFileOnce(args.get("--config"), false).bytes;
    if (args.has("--data-pack")) dp_bytes = readRegularFileOnce(args.get("--data-pack"), false).bytes;

    SelfPlaySummary s = runSelfPlay(plugin, seed, games, max_ticks, cfg_bytes, dp_bytes);
    Json rep = Json::object();
    rep["protocol"] = "ae-selfplay/v3";
    rep["game_id"] = std::string(plugin.v3Spec().game_id);
    rep["abi_version"] = static_cast<int64_t>(plugin.abiVersion());
    rep["games"] = static_cast<int64_t>(s.games);
    rep["exec_finished"] = static_cast<int64_t>(s.exec_finished);
    rep["exec_paused"] = static_cast<int64_t>(s.exec_paused);
    rep["exec_error"] = static_cast<int64_t>(s.exec_error);
    rep["p0_wins"] = static_cast<int64_t>(s.p0_wins);
    rep["p1_wins"] = static_cast<int64_t>(s.p1_wins);
    rep["draws"] = static_cast<int64_t>(s.draws);
    rep["unfinished"] = static_cast<int64_t>(s.unfinished);
    rep["deadlocks"] = static_cast<int64_t>(s.deadlocks);
    rep["p0_win_rate"] = s.p0_win_rate;
    rep["median_ticks"] = static_cast<int64_t>(s.median_ticks);
    rep["max_ticks"] = static_cast<int64_t>(s.max_ticks);
    rep["first_unfinished_seed"] = s.first_unfinished_seed;
    rep["elapsed_ms"] = s.elapsed_ms;
    Json oc = Json::object();
    for (const auto& [oid, cnt] : s.outcome_counts) {
        auto it = s.outcome_names.find(oid);
        const std::string key = (it != s.outcome_names.end()) ? it->second : std::to_string(oid);
        oc[key] = static_cast<int64_t>(cnt);
    }
    rep["outcome_counts"] = oc;
    std::cout << rep.dump(2) << "\n";
    return 0;
}

#if defined(AE_CLI_HAS_GFX_INSPECT)
fs::path resolveSelfExePath(const std::string& argv0);

std::string resolveGfxShaderSpvDir(const std::string& explicitDir, const std::string& argv0) {
    if (!explicitDir.empty() && fs::exists(fs::path(explicitDir) / "t1_raster.vert.spv")) {
        return explicitDir;
    }
    if (const char* envDir = std::getenv("REIFY_SHADER_SPV_DIR");
        envDir && envDir[0] != '\0' && fs::exists(fs::path(envDir) / "t1_raster.vert.spv")) {
        return std::string(envDir);
    }
    const fs::path exeDir = resolveSelfExePath(argv0).parent_path();
    const std::vector<fs::path> candidates = {
        exeDir / ".." / "share" / "reify" / "shaders" / "gfx" / "spv",
        exeDir / ".." / "_ae_modules" / "gfx" / "spv",
        exeDir / ".." / "engine" / "modules" / "gfx" / "spv",
        exeDir / "share" / "reify" / "shaders" / "gfx" / "spv",
        exeDir / "spv"
    };
    std::error_code ec;
    for (const auto& c : candidates) {
        if (fs::exists(c / "t1_raster.vert.spv", ec)) {
            fs::path canon = fs::weakly_canonical(c, ec);
            return (ec ? c : canon).string();
        }
    }
    return explicitDir;
}

void buildUnitCubeReifyMesh(std::vector<ae::gfx::ReifyVertex>& verts, std::vector<uint32_t>& idx) {
    verts.clear();
    idx.clear();
    struct Face { float n[3]; float t[4]; float p[4][3]; };
    const Face faces[6] = {
        {{ 0, 0, 1}, { 1, 0, 0, 1}, {{-0.5f, 0.0f,  0.5f}, { 0.5f, 0.0f,  0.5f}, { 0.5f, 1.0f,  0.5f}, {-0.5f, 1.0f,  0.5f}}},
        {{ 0, 0,-1}, {-1, 0, 0, 1}, {{ 0.5f, 0.0f, -0.5f}, {-0.5f, 0.0f, -0.5f}, {-0.5f, 1.0f, -0.5f}, { 0.5f, 1.0f, -0.5f}}},
        {{ 1, 0, 0}, { 0, 0,-1, 1}, {{ 0.5f, 0.0f,  0.5f}, { 0.5f, 0.0f, -0.5f}, { 0.5f, 1.0f, -0.5f}, { 0.5f, 1.0f,  0.5f}}},
        {{-1, 0, 0}, { 0, 0, 1, 1}, {{-0.5f, 0.0f, -0.5f}, {-0.5f, 0.0f,  0.5f}, {-0.5f, 1.0f,  0.5f}, {-0.5f, 1.0f, -0.5f}}},
        {{ 0, 1, 0}, { 1, 0, 0, 1}, {{-0.5f, 1.0f,  0.5f}, { 0.5f, 1.0f,  0.5f}, { 0.5f, 1.0f, -0.5f}, {-0.5f, 1.0f, -0.5f}}},
        {{ 0,-1, 0}, { 1, 0, 0, 1}, {{-0.5f, 0.0f, -0.5f}, { 0.5f, 0.0f, -0.5f}, { 0.5f, 0.0f,  0.5f}, {-0.5f, 0.0f,  0.5f}}},
    };
    const float uvs[4][2] = {{0.0f, 0.0f}, {1.0f, 0.0f}, {1.0f, 1.0f}, {0.0f, 1.0f}};
    for (int f = 0; f < 6; ++f) {
        const uint32_t base = static_cast<uint32_t>(verts.size());
        for (int k = 0; k < 4; ++k) {
            ae::gfx::ReifyVertex v{};
            v.pos[0] = faces[f].p[k][0]; v.pos[1] = faces[f].p[k][1]; v.pos[2] = faces[f].p[k][2];
            v.u = uvs[k][0]; v.v = uvs[k][1];
            v.norm[0] = faces[f].n[0]; v.norm[1] = faces[f].n[1]; v.norm[2] = faces[f].n[2];
            v.tangent[0] = faces[f].t[0]; v.tangent[1] = faces[f].t[1];
            v.tangent[2] = faces[f].t[2]; v.tangent[3] = faces[f].t[3];
            verts.push_back(v);
        }
        idx.push_back(base + 0u); idx.push_back(base + 1u); idx.push_back(base + 2u);
        idx.push_back(base + 0u); idx.push_back(base + 2u); idx.push_back(base + 3u);
    }
}
#endif

std::pair<int64_t, int64_t> parsePixelArg(const std::string& spec) {
    const auto sep = spec.find_first_of(",:");
    if (sep == std::string::npos || sep == 0u || sep + 1u >= spec.size()) {
        throw std::runtime_error("Invalid --pixel format (expected x,y): " + spec);
    }
    const std::string sx = spec.substr(0u, sep);
    const std::string sy = spec.substr(sep + 1u);
    size_t pos_x = 0u, pos_y = 0u;
    const long long x = std::stoll(sx, &pos_x, 10);
    const long long y = std::stoll(sy, &pos_y, 10);
    if (pos_x != sx.size() || pos_y != sy.size()) {
        throw std::runtime_error("Invalid --pixel integer coordinates: " + spec);
    }
    return {static_cast<int64_t>(x), static_cast<int64_t>(y)};
}

int cmdInspect(const ArgMap& args, const std::string& argv0) {
    args.validateAllowed(
        {"--frame", "--ref-frame", "--wav", "--prewrite-f32", "--mesh",
         "--game", "--assets", "--max-instances", "--tier", "--tick", "--seed", "--tape",
         "--config", "--data-pack",
         "--sheet", "--entity", "--ticks", "--samples", "--clip", "--phase",
         "--width", "--height", "--pixel", "--out", "--shader-dir", "--font",
         "--why-silent", "--why-ignored", "--why-invisible",
         "--sfx-gain", "--master-gain", "--cull-radius", "--listener", "--ring-capacity",
         "--key", "--mouse", "--speed", "--ui-rect"},
        {"--validate", "--no-gpu", "--no-drain-ring", "--unfocused", "--ime-active", "--ui-focused"},
        {"--pixel"}
    );

    if (args.has("--sheet")) {
        ae::verify::VisionSheetCliOptions vopts{};
        vopts.sheet_mode     = args.get("--sheet");
        vopts.game_so        = args.req("--game");
        vopts.assets_path    = args.get("--assets");
        vopts.out_dir        = args.get("--out");
        vopts.shader_dir     = args.get("--shader-dir");
        vopts.font_path      = args.get("--font");
        vopts.tape_path      = args.get("--tape");
        vopts.config_path    = args.get("--config");
        vopts.data_pack_path = args.get("--data-pack");
        vopts.argv0          = argv0;
        vopts.clip_override  = args.get("--clip");
        vopts.seed           = args.getU64("--seed", 20261227ULL);
        vopts.tick           = args.getU64("--tick", 0ULL);
        vopts.samples        = static_cast<uint32_t>(args.getU64("--samples", 8ULL));
        vopts.entity_id      = static_cast<uint32_t>(args.getU64("--entity", 0ULL));
        vopts.max_instances  = static_cast<uint32_t>(args.getU64("--max-instances", 2048ULL));
        vopts.validate       = args.has("--validate");
        if (args.has("--ticks")) {
            ae::verify::parseVisionTicksRange(args.get("--ticks"), vopts.ticks_start, vopts.ticks_end);
            vopts.has_ticks_range = true;
        }
        if (args.has("--phase")) {
            vopts.has_phase_override = true;
            vopts.phase_override     = std::stof(args.get("--phase"));
        }
        return ae::verify::runVisionSheetCli(vopts);
    }

    if (args.has("--why-silent")) {
        ae::verify::WhySilentCliOptions wopts{};
        wopts.game_so        = args.req("--game");
        wopts.tape_path      = args.get("--tape");
        wopts.config_path    = args.get("--config");
        wopts.data_pack_path = args.get("--data-pack");
        wopts.seed           = args.getU64("--seed", 20261227ULL);
        ae::verify::parseWhySilentSpec(args.get("--why-silent"), wopts);
        if (args.has("--tick")) {
            wopts.has_tick = true;
            wopts.tick     = args.getU64("--tick", 0ULL);
        }
        if (args.has("--sfx-gain")) {
            wopts.has_sfx_gain = true;
            wopts.sfx_gain_lin = std::stof(args.get("--sfx-gain"));
        }
        if (args.has("--master-gain")) {
            wopts.has_master_gain = true;
            wopts.master_gain_lin = std::stof(args.get("--master-gain"));
        }
        if (args.has("--cull-radius")) {
            wopts.cull_radius_m = std::stof(args.get("--cull-radius"));
        }
        if (args.has("--listener")) {
            if (!ae::verify::parseVec3Arg(args.get("--listener"), wopts.listener_pos)) {
                throw std::runtime_error("Invalid --listener x,y,z: " + args.get("--listener"));
            }
            wopts.has_listener = true;
        }
        if (args.has("--ring-capacity")) {
            wopts.ring_capacity = static_cast<uint32_t>(args.getU64("--ring-capacity", 16384ULL));
        }
        if (args.has("--no-drain-ring")) {
            wopts.drain_ring = false;
        }
        return ae::verify::runWhySilentCli(wopts);
    }

    if (args.has("--why-ignored")) {
        ae::verify::WhyIgnoredCliOptions wopts{};
        wopts.game_so        = args.req("--game");
        wopts.tape_path      = args.get("--tape");
        wopts.config_path    = args.get("--config");
        wopts.data_pack_path = args.get("--data-pack");
        wopts.seed           = args.getU64("--seed", 20261227ULL);
        ae::verify::parseWhyIgnoredSpec(args.get("--why-ignored"), wopts);
        if (args.has("--tick")) {
            wopts.has_tick = true;
            wopts.tick     = args.getU64("--tick", 0ULL);
        }
        if (args.has("--key")) wopts.key_name = args.get("--key");
        if (args.has("--mouse")) {
            const std::string mv = args.get("--mouse");
            const size_t c1 = mv.find(',');
            if (c1 == std::string::npos) throw std::runtime_error("Invalid --mouse x,y[,button]: " + mv);
            const size_t c2 = mv.find(',', c1 + 1u);
            wopts.mouse_x = std::stof(mv.substr(0u, c1));
            if (c2 == std::string::npos) {
                wopts.mouse_y      = std::stof(mv.substr(c1 + 1u));
                wopts.mouse_button = "MouseLeft";
            } else {
                wopts.mouse_y      = std::stof(mv.substr(c1 + 1u, c2 - c1 - 1u));
                wopts.mouse_button = mv.substr(c2 + 1u);
            }
            wopts.has_mouse = true;
        }
        if (args.has("--speed")) {
            if (!ae::verify::parseSpeedPair(args.get("--speed"), wopts.speed_num, wopts.speed_den)) {
                throw std::runtime_error("Invalid --speed num/den: " + args.get("--speed"));
            }
        }
        wopts.unfocused  = args.has("--unfocused");
        wopts.ime_active = args.has("--ime-active");
        wopts.ui_focused = args.has("--ui-focused");
        if (args.has("--ui-rect")) {
            if (!ae::verify::parseUiRectArg(args.get("--ui-rect"), wopts.ui_widget_id, wopts.ui_rect)) {
                throw std::runtime_error("Invalid --ui-rect id,x,y,w,h: " + args.get("--ui-rect"));
            }
            wopts.has_ui_rect = true;
        }
        return ae::verify::runWhyIgnoredCli(wopts);
    }

    if (args.has("--why-invisible")) {
        ae::verify::WhyInvisibleCliOptions wopts{};
        wopts.game_so        = args.req("--game");
        wopts.target_spec    = args.get("--why-invisible");
        wopts.assets_path    = args.get("--assets");
        wopts.tape_path      = args.get("--tape");
        wopts.config_path    = args.get("--config");
        wopts.data_pack_path = args.get("--data-pack");
        wopts.tier           = args.get("--tier", "T1");
        wopts.out_path       = args.get("--out");
        wopts.shader_dir     = args.get("--shader-dir");
        wopts.font_path      = args.get("--font");
        wopts.argv0          = argv0;
        wopts.has_tick       = args.has("--tick");
        wopts.tick           = args.getU64("--tick", 1ULL);
        wopts.seed           = args.getU64("--seed", 20261227ULL);
        wopts.width          = args.has("--width")  ? static_cast<uint32_t>(args.getU64("--width",  640ULL)) : 0u;
        wopts.height         = args.has("--height") ? static_cast<uint32_t>(args.getU64("--height", 360ULL)) : 0u;
        wopts.max_instances  = static_cast<uint32_t>(std::max<uint64_t>(1ULL, args.getU64("--max-instances", 2048ULL)));
        wopts.validate       = args.has("--validate");
        return ae::verify::runWhyInvisibleCli(wopts);
    }

    if (!args.has("--frame") && !args.has("--wav") && !args.has("--prewrite-f32") &&
        !args.has("--mesh") && !args.has("--game")) {
        throw std::runtime_error(
            "inspect requires at least one of --frame, --wav, --prewrite-f32, --mesh, --game");
    }
    Json rep = Json::object();
    rep["protocol"] = "ae-inspect/v1";
    rep["visual_quality"] = "not_measured";

    if (args.has("--frame")) {
        FrameImage img = loadAnyFrame(args.get("--frame"));
        FrameImage ref;
        const FrameImage* ref_ptr = nullptr;
        if (args.has("--ref-frame")) {
            ref = loadAnyFrame(args.get("--ref-frame"));
            ref_ptr = &ref;
        }
        FrameInspectResult fr = inspectFrame(img, ref_ptr);
        Json fj = Json::object();
        fj["format"] = fr.format;
        fj["color_type"] = fr.color_type;
        fj["color_space"] = fr.color_space;
        fj["width"] = static_cast<int64_t>(fr.width);
        fj["height"] = static_cast<int64_t>(fr.height);
        fj["channels"] = static_cast<int64_t>(fr.channels);
        fj["bit_depth"] = static_cast<int64_t>(fr.bit_depth);
        fj["has_alpha"] = fr.has_alpha;
        if (fr.has_alpha) {
            fj["alpha_min"] = static_cast<int64_t>(fr.alpha_min);
            fj["alpha_max"] = static_cast<int64_t>(fr.alpha_max);
            fj["transparent_pixels"] = static_cast<int64_t>(fr.transparent_pixels);
            fj["rgba_sha256"] = fr.rgba_sha256;
        }
        fj["nan_pixels"] = static_cast<int64_t>(fr.nan_pixels);
        fj["inf_pixels"] = static_cast<int64_t>(fr.inf_pixels);
        fj["is_black"] = fr.is_black;
        fj["is_white"] = fr.is_white;
        fj["white_ratio"] = fr.white_ratio;
        fj["unique_colors"] = static_cast<int64_t>(fr.unique_colors);
        fj["laplacian_energy"] = fr.laplacian_energy;
        fj["is_flat_or_gradient"] = fr.is_flat_or_gradient;
        fj["mean_rgb"] = Json(Json::Array{fr.mean_rgb[0], fr.mean_rgb[1], fr.mean_rgb[2]});
        fj["min_depth"] = fr.min_depth;
        fj["max_depth"] = fr.max_depth;
        fj["unique_ids"] = static_cast<int64_t>(fr.unique_ids);
        fj["rgb_sha256"] = fr.rgb_sha256;
        if (fr.has_ref) {
            fj["rgb_mae8"] = fr.rgb_mae8;
            fj["max_pixel_err"] = static_cast<int64_t>(fr.max_pixel_err);
            fj["worst_xy"] = Json(Json::Array{static_cast<int64_t>(fr.worst_x), static_cast<int64_t>(fr.worst_y)});
            fj["bit_exact"] = fr.bit_exact;
        }
        rep["frame"] = fj;
    }

    if (args.has("--wav") || args.has("--prewrite-f32")) {
        AudioInspectResult ar = inspectAudio(args.get("--wav"), args.get("--prewrite-f32"));
        Json aj = Json::object();
        aj["sample_hz"] = static_cast<int64_t>(ar.sample_hz);
        aj["channels"] = static_cast<int64_t>(ar.channels);
        aj["bits_per_sample"] = static_cast<int64_t>(ar.bits_per_sample);
        aj["total_frames"] = static_cast<int64_t>(ar.total_frames);
        aj["duration_s"] = ar.duration_s;
        aj["lufs_i"] = ar.lufs_i;
        aj["dbtp"] = ar.dbtp;
        aj["dc_offset"] = Json(Json::Array{ar.dc_offset[0], ar.dc_offset[1]});
        aj["post_write_near_fullscale"] = static_cast<int64_t>(ar.post_write_near_fullscale);
        aj["first_near_fullscale_frame"] = ar.first_near_fullscale_frame;
        aj["first_near_fullscale_channel"] = ar.first_near_fullscale_channel;
        aj["first_nonzero_frame"] = ar.first_nonzero_frame;
        aj["pcm_sha256"] = ar.pcm_sha256;
        if (ar.has_prewrite) {
            aj["pre_write_sample_hz"] = static_cast<int64_t>(ar.pre_write_sample_hz);
            aj["pre_write_channels"] = static_cast<int64_t>(ar.pre_write_channels);
            aj["pre_write_frames"] = static_cast<int64_t>(ar.pre_write_frames);
            aj["pre_write_clips"] = static_cast<int64_t>(ar.pre_write_clips);
            aj["first_pre_write_clip_frame"] = ar.first_pre_write_clip_frame;
            aj["first_pre_write_clip_channel"] = ar.first_pre_write_clip_channel;
            aj["pre_write_peak_abs"] = ar.pre_write_peak_abs;
            aj["pre_write_dbtp"] = ar.pre_write_dbtp;
            if (ar.signal_correlation_checked) {
                aj["provenance_format_match"] = ar.provenance_format_match;
                aj["signal_correlation_ok"] = ar.signal_correlation_ok;
                aj["max_signal_diff"] = std::isfinite(ar.max_signal_diff) ? ar.max_signal_diff : 1e9;
                aj["rms_signal_diff"] = ar.rms_signal_diff;
                aj["first_signal_mismatch_frame"] = ar.first_signal_mismatch_frame;
            }
        }
        rep["audio"] = aj;
    }

    if (args.has("--mesh")) {
        MeshInspectResult mr = inspectMesh(args.get("--mesh"));
        Json mj = Json::object();
        mj["format"] = mr.format;
        mj["mesh_count"] = static_cast<int64_t>(mr.mesh_count);
        mj["primitive_count"] = static_cast<int64_t>(mr.primitive_count);
        mj["vertex_count"] = static_cast<int64_t>(mr.vertex_count);
        mj["unique_position_count"] = static_cast<int64_t>(mr.unique_position_count);
        mj["triangle_count"] = static_cast<int64_t>(mr.triangle_count);
        mj["non_manifold_edges"] = static_cast<int64_t>(mr.non_manifold_edges);
        mj["open_boundary_edges"] = static_cast<int64_t>(mr.open_boundary_edges);
        mj["degenerate_triangles"] = static_cast<int64_t>(mr.degenerate_triangles);
        mj["inverted_triangles"] = static_cast<int64_t>(mr.inverted_triangles);
        mj["signed_volume"] = mr.signed_volume;
        mj["min_area_ratio"] = mr.min_area_ratio;
        mj["max_area_ratio"] = mr.max_area_ratio;
        mj["min_edge_ratio"] = mr.min_edge_ratio;
        mj["max_edge_ratio"] = mr.max_edge_ratio;
        mj["bbox_min"] = Json(Json::Array{mr.bbox_min[0], mr.bbox_min[1], mr.bbox_min[2]});
        mj["bbox_max"] = Json(Json::Array{mr.bbox_max[0], mr.bbox_max[1], mr.bbox_max[2]});
        mj["has_skin"] = mr.has_skin;
        mj["skin_count"] = static_cast<int64_t>(mr.skin_count);
        mj["skin_joint_count"] = static_cast<int64_t>(mr.skin_joint_count);
        mj["max_joint_index"] = static_cast<int64_t>(mr.max_joint_index);
        mj["joint_index_oob_count"] = static_cast<int64_t>(mr.joint_index_oob_count);
        mj["helper_joint_vertex_count"] = static_cast<int64_t>(mr.helper_joint_vertex_count);
        mj["weight_sum_bad_count"] = static_cast<int64_t>(mr.weight_sum_bad_count);
        mj["file_sha256"] = mr.file_sha256;
        rep["mesh"] = mj;
    }

    if (args.has("--game")) {
        const std::string gameSo     = args.req("--game");
        const std::string tierStr    = args.get("--tier", "T1");
        const uint64_t    reqTick    = args.getU64("--tick", 1ULL);
        uint64_t          seed       = args.getU64("--seed", 20261227ULL);
        const std::string tapePath   = args.get("--tape");
        const std::string cfgPath    = args.get("--config");
        const std::string dpPath     = args.get("--data-pack");
        const std::string outDir     = args.get("--out");
        const std::string shaderArg  = args.get("--shader-dir");
        const std::string fontArg    = args.get("--font");
        const bool        forceNoGpu = args.has("--no-gpu");
        const bool        wantVal    = args.has("--validate");

        const ParsedRenderTier parsedTier = parseRenderTierStrict(tierStr);
        (void)parsedTier;

        std::vector<std::pair<int64_t, int64_t>> reqPixels;
        for (const auto& pspec : args.getAll("--pixel")) {
            reqPixels.push_back(parsePixelArg(pspec));
        }

        std::vector<uint8_t> cfgBytes, dpBytes;
        if (!cfgPath.empty()) cfgBytes = readRegularFileOnce(cfgPath, false).bytes;
        if (!dpPath.empty())  dpBytes  = readRegularFileOnce(dpPath, false).bytes;

        InputTapeV3Data tapeData;
        AeHostSpeedV3 hostSpeed = ae_host_speed_v3_make(1u, 1u);
        uint64_t stepTarget = reqTick;
        if (!tapePath.empty()) {
            readAnyInputTape(tapePath, tapeData);
            seed = tapeData.header.seed;
            if (!args.has("--tick")) stepTarget = tapeData.header.tick_count;
            if (tapeData.header.speed_den > 0u) {
                hostSpeed = ae_host_speed_v3_make(tapeData.header.speed_num, tapeData.header.speed_den);
            }
        }

        GamePlugin plugin;
        plugin.load(gameSo);
        const AeGameV3* api = plugin.v3Api();
        const AeGameSpecV3& spec = plugin.v3Spec();
        const uint32_t renderW = static_cast<uint32_t>(
            args.has("--width") ? args.getU64("--width", 640ULL)
                                : (spec.render_width ? spec.render_width : 640u));
        const uint32_t renderH = static_cast<uint32_t>(
            args.has("--height") ? args.getU64("--height", 360ULL)
                                 : (spec.render_height ? spec.render_height : 360u));

        AlignedStateBuffer stateBuf(plugin.stateBytes(), plugin.stateAlign());
        AlignedStateBuffer prevBuf(plugin.stateBytes(), plugin.stateAlign());
        AeStepSummaryV3 lastSum{};

        if (!tapePath.empty()) {
            ae::core::CanonicalTapeViewV3 tapeView{};
            tapeView.header        = tapeData.header;
            tapeView.events        = tapeData.events.empty() ? nullptr : tapeData.events.data();
            tapeView.event_count   = tapeData.events.size();
            tapeView.payload_bytes = tapeData.payload_bytes.empty() ? nullptr : tapeData.payload_bytes.data();
            tapeView.payload_size  = tapeData.payload_bytes.size();
            tapeView.is_legacy_v1  = tapeData.is_legacy_v1;

            ae::core::CanonicalStepperOptionsV3 runOpts{};
            runOpts.header_opts.is_legacy_v1 = tapeData.is_legacy_v1;
            runOpts.header_opts.tape_label   = "inspect_tape";
            runOpts.has_tick_limit           = args.has("--tick");
            runOpts.tick_limit               = static_cast<uint32_t>(stepTarget);
            runOpts.extract_step_events      = false;
            runOpts.synth_audio              = false;
            runOpts.validate_header          = true;
            runOpts.external_state           = stateBuf.data();
            runOpts.external_prev_state      = prevBuf.data();

            ae::core::CanonicalTapeResultV3 canonicalRes{};
            const auto rerr = ae::core::runCanonicalTapeV3(
                api, spec, tapeView,
                cfgBytes.empty() ? nullptr : cfgBytes.data(), cfgBytes.size(),
                dpBytes.empty() ? nullptr : dpBytes.data(), dpBytes.size(),
                runOpts, canonicalRes);
            if (!rerr.ok) {
                throw std::runtime_error(rerr.formatted());
            }
            lastSum = canonicalRes.last_summary;
            rep["ticks_advanced"]         = static_cast<int64_t>(canonicalRes.ticks_executed);
            rep["paused"]                 = canonicalRes.paused;
            rep["final_state_hash_64"]    = hexU64(canonicalRes.final_state_hash);
            rep["state_chain_sha256"]     = canonicalRes.state_chain_sha256;
            rep["command_results_sha256"] = canonicalRes.command_results_sha256;
            rep["command_accepted"]       = static_cast<int64_t>(canonicalRes.accepted_commands);
            rep["command_rejected"]       = static_cast<int64_t>(canonicalRes.rejected_commands);
        } else {
            uint64_t cfgHash = 0, dpHash = 0;
            const int ins_rc = plugin.createV3(seed,
                                               cfgBytes.empty() ? nullptr : cfgBytes.data(),
                                               static_cast<uint32_t>(cfgBytes.size()),
                                               dpBytes.empty() ? nullptr : dpBytes.data(),
                                               static_cast<uint32_t>(dpBytes.size()),
                                               stateBuf.data(), &cfgHash, &dpHash);
            if (ins_rc != AE_V3_OK) {
                throw std::runtime_error("reify inspect: plugin create_v3() failed (" +
                                         plugin.formatLastError(ins_rc, stateBuf.data()) + ")");
            }
            std::memcpy(prevBuf.data(), stateBuf.data(), plugin.stateBytes());

            std::vector<AeCommandResultV3> cmdRes;
            for (uint64_t t = 0u; t < stepTarget; ++t) {
                std::memcpy(prevBuf.data(), stateBuf.data(), plugin.stateBytes());
                std::vector<AeInputEventV3> evs;
                if (api->bot_policy) {
                    AeInputEventV3 ev{};
                    api->bot_policy(stateBuf.data(), 0u, &ev);
                    ev.tick = t;
                    ev.command_id = static_cast<uint32_t>(t + 1u);
                    evs.push_back(ev);
                }
                const uint32_t ec = static_cast<uint32_t>(evs.size());
                cmdRes.resize(std::max<uint32_t>(1u, ec));
                uint32_t rc = ec;
                if (plugin.stepV3(stateBuf.data(),
                                  ec > 0u ? evs.data() : nullptr, ec,
                                  nullptr, 0u,
                                  &hostSpeed, &lastSum,
                                  ec > 0u ? cmdRes.data() : nullptr, &rc) != AE_V3_OK) {
                    plugin.destroyV3(stateBuf.data());
                    throw std::runtime_error("reify inspect: plugin step_v3() failed at tick " + std::to_string(t));
                }
            }
            rep["ticks_advanced"]      = static_cast<int64_t>(stepTarget);
            rep["final_state_hash_64"] = hexU64(lastSum.state_hash_64);
        }

        if (reqPixels.empty()) {
            reqPixels.push_back({static_cast<int64_t>(renderW / 2u), static_cast<int64_t>(renderH / 2u)});
        }

        int inspect_exit_code = 0;
        auto makeOobPixelJson = [](int64_t px, int64_t py, int64_t fw, int64_t fh) {
            Json pj = Json::object();
            pj["protocol"]        = "reify.inspect_pixel/1";
            pj["valid"]           = false;
            pj["error_code"]      = "INSPECT_PIXEL_OUT_OF_BOUNDS";
            pj["requested_pixel"] = Json(Json::Array{px, py});
            pj["frame_dims"]      = Json(Json::Array{fw, fh});
            pj["clamped"]         = false;
            return pj;
        };

        const std::string assetsArg     = args.get("--assets");
        const uint32_t    maxInstArg    = static_cast<uint32_t>(std::max<uint64_t>(1ULL, args.getU64("--max-instances", 2048ULL)));
        const bool        hasManifest   = !assetsArg.empty();
        ae::verify::SceneManifestLoadResult manifestLoad{};
        if (hasManifest) {
            manifestLoad = ae::verify::loadSceneManifestFile(assetsArg);
            if (!manifestLoad.ok) {
                rep["valid"]         = false;
                rep["asset_binding"] = "MANIFEST_ERROR";
                rep["error_code"]    = manifestLoad.error_code;
                rep["error_field"]   = manifestLoad.error_field;
                rep["error_message"] = Json::sanitizeUtf8(manifestLoad.error_message);

                Json rr = Json::object();
                rr["protocol"]      = "reify.inspect_render/1";
                rr["status"]        = "error";
                rr["valid"]         = false;
                rr["asset_binding"] = "MANIFEST_ERROR";
                rr["error_code"]    = manifestLoad.error_code;
                rr["error_field"]   = manifestLoad.error_field;
                rr["error_message"] = Json::sanitizeUtf8(manifestLoad.error_message);
                rep["real_render_inspect"] = rr;

                if (!outDir.empty()) {
                    fs::create_directories(outDir);
                    std::ofstream f(fs::path(outDir) / "inspect_report.json", std::ios::binary | std::ios::trunc);
                    f << rr.dump(2) << "\n";
                }
                plugin.destroyV3(stateBuf.data());
                std::cout << rep.dump(2) << "\n";
                return 1;
            }
            rep["asset_binding"]   = "MANIFEST_VERIFIED";
            rep["manifest_sha256"] = manifestLoad.manifest.manifest_sha256;
        } else {
            rep["asset_binding"] = "FALLBACK_UNIT_CUBE";
        }

        auto emitCpuFallback = [&](const std::string& reason,
                                   uint64_t inst3dCnt, uint64_t lightCnt,
                                   uint64_t rect2dCnt, uint64_t text2dCnt, uint64_t audioCnt) {
            Json rr = Json::object();
            rr["protocol"]      = "reify.inspect_render/1";
            rr["status"]        = "gpu_unavailable";
            rr["gpu_available"] = false;
            rr["render_source"] = "UNOBSERVED";
            rr["asset_binding"] = hasManifest ? "MANIFEST_VERIFIED" : "FALLBACK_UNIT_CUBE";
            if (hasManifest) rr["manifest_sha256"] = manifestLoad.manifest.manifest_sha256;
            rr["game_id"]       = std::string(spec.game_id);
            rr["tier"]          = tierStr;
            rr["tick"]          = static_cast<int64_t>(lastSum.tick);
            rr["width"]         = static_cast<int64_t>(renderW);
            rr["height"]        = static_cast<int64_t>(renderH);
            rr["channels_requested"] = Json(Json::Array{
                Json("Depth"), Json("Normal"), Json("ObjectID"),
                Json("Shadow"), Json("Contact"), Json("Overdraw")
            });
            Json sub = Json::object();
            sub["instances_3d"] = static_cast<int64_t>(inst3dCnt);
            sub["lights_3d"]    = static_cast<int64_t>(lightCnt);
            sub["rects_2d"]     = static_cast<int64_t>(rect2dCnt);
            sub["texts_2d"]     = static_cast<int64_t>(text2dCnt);
            sub["audio_events"] = static_cast<int64_t>(audioCnt);
            rr["frame_submission"] = sub;

            Json qp = Json::array();
            Json oobPixels = Json::array();
            bool anyOob = false;
            int64_t firstOobX = 0, firstOobY = 0;
            for (const auto& [px, py] : reqPixels) {
                qp.push(Json(Json::Array{px, py}));
                if (px < 0 || py < 0 || px >= static_cast<int64_t>(renderW) || py >= static_cast<int64_t>(renderH)) {
                    if (!anyOob) { firstOobX = px; firstOobY = py; }
                    anyOob = true;
                    oobPixels.push(makeOobPixelJson(px, py, static_cast<int64_t>(renderW), static_cast<int64_t>(renderH)));
                }
            }
            rr["requested_pixels"] = qp;

            Json diag = Json::object();
            diag["schema"]   = "reify.diagnostics/1";
            diag["severity"] = anyOob ? "error" : "info";
            diag["code"]     = anyOob ? "INSPECT_PIXEL_OUT_OF_BOUNDS" : "GFX_INSPECT_GPU_UNAVAILABLE";
            diag["message"]  = anyOob
                ? "Requested --pixel coordinate is outside [0, width) x [0, height); clamping is forbidden."
                : "Real-render 6-channel GPU inspect requires an active Vulkan GPU device; no synthetic Depth/Normal/ObjectID pixels were fabricated.";
            diag["reason"]   = Json::sanitizeUtf8(reason);
            rr["diagnostic"] = diag;

            if (anyOob) {
                inspect_exit_code = 1;
                rr["status"]          = "error";
                rr["valid"]           = false;
                rr["error_code"]      = "INSPECT_PIXEL_OUT_OF_BOUNDS";
                rr["requested_pixel"] = Json(Json::Array{firstOobX, firstOobY});
                rr["frame_dims"]      = Json(Json::Array{static_cast<int64_t>(renderW), static_cast<int64_t>(renderH)});
                rr["clamped"]         = false;
                rr["pixels"]          = oobPixels;
                rr["inspect_pixel"]   = oobPixels.asArray()[0];

                rep["valid"]           = false;
                rep["error_code"]      = "INSPECT_PIXEL_OUT_OF_BOUNDS";
                rep["requested_pixel"] = Json(Json::Array{firstOobX, firstOobY});
                rep["frame_dims"]      = Json(Json::Array{static_cast<int64_t>(renderW), static_cast<int64_t>(renderH)});
                rep["clamped"]         = false;
            }

            if (!outDir.empty()) {
                fs::create_directories(outDir);
                std::ofstream f(fs::path(outDir) / "inspect_report.json", std::ios::binary | std::ios::trunc);
                f << rr.dump(2) << "\n";
            }
            rep["real_render_inspect"] = rr;
        };

#if defined(AE_CLI_HAS_GFX_INSPECT)
        // Collect submitted frame commands via T1FrameRecorder (NEVER overwrite per-draw causal provenance!)
        std::vector<std::string> collectedTexts;
        ae::gfx::T1FrameRecorder probeRec;
        probeRec.reset(renderW, renderH);
        probeRec.set_causal_context(0ULL, lastSum.tick, 0u);
        probeRec.set_text_expander([&collectedTexts](const AeFrame2DTextV3& desc, const char* utf8,
                                                     std::vector<ae::gfx::T1UiDrawCmdGpu>&) {
            if (utf8 && desc.text_byte_len > 0u) {
                collectedTexts.emplace_back(utf8, desc.text_byte_len);
            }
        });
        AeFrameRecorderV3 probeTbl = probeRec.make_v3_table();
        if (api->build_frame) {
            const int pbf_rc = api->build_frame(stateBuf.data(), prevBuf.data(), 1.0, &probeTbl, &probeRec);
            if (pbf_rc != AE_V3_OK) {
                plugin.destroyV3(stateBuf.data());
                throw std::runtime_error("BUILD_FRAME_FAILED: inspect probe build_frame() failed (rc=" +
                                         std::to_string(pbf_rc) + ")");
            }
        }

        if (forceNoGpu) {
            emitCpuFallback("CPU-only mode requested via --no-gpu",
                            probeRec.instances().size(), probeRec.lights().size(),
                            probeRec.ui_cmds().size(), collectedTexts.size(), probeRec.audio_events().size());
        } else {
            const ae::gfx::QualityTier qtier =
                (tierStr == "T3") ? ae::gfx::QualityTier::T3 :
                (tierStr == "T2") ? ae::gfx::QualityTier::T2 : ae::gfx::QualityTier::T1;

            ae::gfx::T1VulkanDevice vkDev;
            ae::gfx::T1DeviceConfig dcfg{};
            dcfg.enable_validation  = wantVal;
            dcfg.enable_swapchain   = false;
            dcfg.enable_mesh_shader = (qtier >= ae::gfx::QualityTier::T2);
            dcfg.enable_ray_query   = (qtier >= ae::gfx::QualityTier::T3);
            std::string vkErr;
            if (!vkDev.init(dcfg, vkErr)) {
                emitCpuFallback(vkErr.empty() ? "Vulkan device initialization unavailable" : vkErr,
                                probeRec.instances().size(), probeRec.lights().size(),
                                probeRec.ui_cmds().size(), collectedTexts.size(), probeRec.audio_events().size());
            } else {
                const std::string spvDir = resolveGfxShaderSpvDir(shaderArg, argv0);
                ae::gfx::T1Renderer renderer;
                ae::gfx::T1RendererConfig rcfg{};
                rcfg.width             = renderW;
                rcfg.height            = renderH;
                rcfg.max_tier          = qtier;
                rcfg.active_tier       = qtier;
                rcfg.max_instances     = maxInstArg;
                rcfg.enable_inspect    = true;
                rcfg.strict_submission = true;
                rcfg.shader_spv_dir    = spvDir;
                std::string renErr;
                if (!renderer.init(vkDev, rcfg, renErr)) {
                    vkDev.shutdown();
                    emitCpuFallback(renErr.empty() ? "T1Renderer inspect init failed" : renErr,
                                    probeRec.instances().size(), probeRec.lights().size(),
                                    probeRec.ui_cmds().size(), collectedTexts.size(), probeRec.audio_events().size());
                } else {
                    auto emitStrictError = [&](const std::string& bindingTag,
                                               const std::string& errCode,
                                               const std::string& errMsg,
                                               const ae::gfx::SubmissionLedger* optLedger) {
                        inspect_exit_code      = 1;
                        rep["valid"]           = false;
                        rep["asset_binding"]   = bindingTag;
                        rep["error_code"]      = errCode;
                        rep["error_message"]   = Json::sanitizeUtf8(errMsg);

                        Json rr = Json::object();
                        rr["protocol"]      = "reify.inspect_render/1";
                        rr["status"]        = "error";
                        rr["valid"]         = false;
                        rr["asset_binding"] = bindingTag;
                        if (hasManifest) rr["manifest_sha256"] = manifestLoad.manifest.manifest_sha256;
                        rr["error_code"]    = errCode;
                        rr["error_message"] = Json::sanitizeUtf8(errMsg);
                        rr["game_id"]       = std::string(spec.game_id);
                        rr["tier"]          = tierStr;
                        rr["tick"]          = static_cast<int64_t>(lastSum.tick);
                        rr["width"]         = static_cast<int64_t>(renderW);
                        rr["height"]        = static_cast<int64_t>(renderH);
                        rr["validation_errors"]   = static_cast<int64_t>(vkDev.validation_error_count());
                        rr["validation_warnings"] = static_cast<int64_t>(vkDev.validation_warning_count());
                        if (optLedger) {
                            rr["submission_ledger"]  = ae::verify::submissionLedgerToJson(*optLedger);
                            rep["submission_ledger"] = ae::verify::submissionLedgerToJson(*optLedger);
                        }
                        if (!outDir.empty()) {
                            fs::create_directories(outDir);
                            std::ofstream f(fs::path(outDir) / "inspect_report.json", std::ios::binary | std::ios::trunc);
                            f << rr.dump(2) << "\n";
                        }
                        rep["real_render_inspect"] = rr;
                    };

#if defined(AE_CLI_HAS_RUNTIME)
                    ae::ui::FontAtlas uiAtlas;
                    bool hasUiAtlas = false;
#endif
                    ae::verify::SceneManifestBindResult bindRes{};
                    bool assetsReady = true;

                    if (hasManifest) {
#if defined(AE_CLI_HAS_RUNTIME)
                        bindRes = ae::verify::bindSceneManifestToT1Renderer(
                            manifestLoad.manifest, renderer, fontArg, collectedTexts, &uiAtlas);
                        hasUiAtlas = bindRes.font_loaded;
#else
                        bindRes = ae::verify::bindSceneManifestToT1Renderer(
                            manifestLoad.manifest, renderer, fontArg, collectedTexts, nullptr);
#endif
                        if (!bindRes.ok) {
                            assetsReady = false;
                            emitStrictError("MANIFEST_ERROR", bindRes.error_code, bindRes.error_message, nullptr);
                            renderer.shutdown();
                            vkDev.shutdown();
                        }
                    } else {
                        // Explicit backward-compatible unit-cube fallback (tagged FALLBACK_UNIT_CUBE in output JSON)
                        uint32_t maxMeshId = 0u;
                        uint32_t maxMatId  = 0u;
                        for (const auto& inst : probeRec.instances()) {
                            if (inst.mesh_id != ae::gfx::T1_INVALID_INDEX && inst.mesh_id > maxMeshId) {
                                maxMeshId = inst.mesh_id;
                            }
                            if (inst.material_id != ae::gfx::T1_INVALID_INDEX && inst.material_id > maxMatId) {
                                maxMatId = inst.material_id;
                            }
                        }
                        std::vector<ae::gfx::ReifyVertex> cubeVerts;
                        std::vector<uint32_t> cubeIdx;
                        buildUnitCubeReifyMesh(cubeVerts, cubeIdx);
                        for (uint32_t mid = 0u; mid <= std::min<uint32_t>(maxMeshId, 64u); ++mid) {
                            (void)renderer.register_static_mesh(
                                cubeVerts.data(), static_cast<uint32_t>(cubeVerts.size()),
                                cubeIdx.data(), static_cast<uint32_t>(cubeIdx.size()));
                        }
                        for (uint32_t mt = 0u; mt <= std::min<uint32_t>(maxMatId, 64u); ++mt) {
                            ae::gfx::T1PbrMaterial m{};
                            m.base_color_factor[0] = 0.72f;
                            m.base_color_factor[1] = 0.76f;
                            m.base_color_factor[2] = 0.82f;
                            m.base_color_factor[3] = 1.0f;
                            m.pbr_factors[0] = 0.05f;
                            m.pbr_factors[1] = 0.55f;
                            (void)renderer.register_material(m);
                        }

#if defined(AE_CLI_HAS_RUNTIME)
                        if (!collectedTexts.empty()) {
                            std::vector<uint32_t> cps;
                            for (uint32_t c = 0x20u; c <= 0x7Eu; ++c) cps.push_back(c);
                            for (const auto& s : collectedTexts) {
                                for (uint32_t cp : ae::ui::utf8_decode_all(s)) cps.push_back(cp);
                            }
                            std::sort(cps.begin(), cps.end());
                            cps.erase(std::unique(cps.begin(), cps.end()), cps.end());
                            ae::ui::FontAtlasConfig fcfg{};
                            fcfg.atlas_width  = 512u;
                            fcfg.atlas_height = 512u;
                            fcfg.em_size_px   = 28.0f;
                            fcfg.sdf_px_range = 3.0f;
                            fcfg.gutter_px    = 1u;
                            fcfg.format       = ae::ui::AtlasFormat::MSDF_RGB8;
                            const std::string fpath = fontArg.empty() ? ae::ui::FontAtlas::default_sdk_font_path() : fontArg;
                            if (!fpath.empty()) {
                                (void)uiAtlas.build_from_ttf_file(fpath, cps, fcfg);
                            } else {
                                uiAtlas.build_fallback_only(cps, fcfg);
                            }
                            renderer.upload_ui_font_atlas_rgb8(
                                0u, uiAtlas.pixels().data(), uiAtlas.width(), uiAtlas.height(), "cli_inspect_font");
                            hasUiAtlas = true;
                        }
#else
                        (void)fontArg;
#endif
                    }

                    if (assetsReady) {
                    // Record final frame preserving per-draw cause_event_id (0 / cause_attributed=false if unset)
                    ae::gfx::T1FrameRecorder frec;
                    frec.reset(renderW, renderH);
                    frec.set_causal_context(0ULL, lastSum.tick, 0u);
                    if (hasManifest && bindRes.atmosphere_applied) {
                        frec.set_atmosphere(bindRes.atmosphere);
                    }
                    if (hasManifest) {
                        (void)ae::verify::applyManifestUiCausalToRecorder(manifestLoad.manifest, frec);
                    }
#if defined(AE_CLI_HAS_RUNTIME)
                    if (hasUiAtlas) {
                        frec.set_text_expander([&uiAtlas, renderW, renderH](
                            const AeFrame2DTextV3& desc, const char* utf8,
                            std::vector<ae::gfx::T1UiDrawCmdGpu>& outCmds) {
                            ae::ui::AeUiDrawList dl;
                            dl.clear(renderW, renderH, 1.0f);
                            const ae::ui::AeUiRect clip{0.0f, 0.0f,
                                static_cast<float>(renderW), static_cast<float>(renderH)};
                            const float fontPx = (desc.font_px > 0.0f) ? desc.font_px : 16.0f;
                            dl.push_2d_text_utf8(uiAtlas, desc.elem_id, 10,
                                                 desc.x, desc.y + fontPx, fontPx, clip, desc.color_rgba8,
                                                 std::string_view(utf8 ? utf8 : "", desc.text_byte_len));
                            for (const auto& c : dl.commands) {
                                ae::gfx::T1UiDrawCmdGpu gc{};
                                gc.kind         = c.kind;
                                gc.flags        = ae::gfx::T1_UI_FLAG_MSDF_RGB8;
                                gc.texture_id   = 0u;
                                gc.color_rgba8  = c.color_rgba8;
                                gc.rect[0]      = c.rect.x; gc.rect[1] = c.rect.y;
                                gc.rect[2]      = c.rect.w; gc.rect[3] = c.rect.h;
                                gc.clip_rect[0] = c.clip_rect.x; gc.clip_rect[1] = c.clip_rect.y;
                                gc.clip_rect[2] = c.clip_rect.w; gc.clip_rect[3] = c.clip_rect.h;
                                gc.uv_rect[0]   = c.uv_rect.x; gc.uv_rect[1] = c.uv_rect.y;
                                gc.uv_rect[2]   = c.uv_rect.w; gc.uv_rect[3] = c.uv_rect.h;
                                gc.sdf_px_range = c.sdf_px_range;
                                gc.extra[0]     = static_cast<float>(uiAtlas.width());
                                gc.extra[1]     = static_cast<float>(uiAtlas.height());
                                outCmds.push_back(gc);
                            }
                        });
                    }
#endif
                    AeFrameRecorderV3 v3tbl = frec.make_v3_table();
                    if (api->build_frame) {
                        const int bf_rc = api->build_frame(stateBuf.data(), prevBuf.data(), 1.0, &v3tbl, &frec);
                        if (bf_rc != AE_V3_OK) {
                            renderer.shutdown();
                            vkDev.shutdown();
                            plugin.destroyV3(stateBuf.data());
                            throw std::runtime_error("BUILD_FRAME_FAILED: inspect build_frame() failed (rc=" +
                                                     std::to_string(bf_rc) + ")");
                        }
                    }
                    if (hasManifest && !bindRes.skinned_actors.empty()) {
                        const uint32_t tickHz = (plugin.tickHz() > 0u) ? plugin.tickHz() : 60u;
                        const bool hasPh = args.has("--phase");
                        const float ph   = hasPh ? std::stof(args.get("--phase")) : 0.0f;
                        (void)ae::verify::applyManifestSkinPosesToRecorder(
                            bindRes, frec, lastSum.tick, tickHz, args.get("--clip"), hasPh, ph, nullptr);
                    }

                    renderer.set_inspect_enabled(true);
                    ae::gfx::T1FrameStats fstats{};
                    ae::gfx::T1ReadbackData rb{};
                    ae::gfx::InspectCapture capture{};
                    const bool ok = renderer.render_frame(frec, true, false, fstats, &rb, &capture);

                    if (!ok && fstats.ledger.has_drops()) {
                        const std::string dropMsg =
                            std::string("Strict submission rejected frame with ") +
                            std::to_string(fstats.ledger.total_dropped()) + " dropped item(s); first_error=" +
                            ae::gfx::submission_drop_reason_name(fstats.ledger.first_error.reason);
                        emitStrictError(hasManifest ? "MANIFEST_VERIFIED" : "FALLBACK_UNIT_CUBE",
                                        "SUBMISSION_LEDGER_DROPPED", dropMsg, &fstats.ledger);
                        renderer.shutdown();
                        vkDev.shutdown();
                    } else if (!ok) {
                        renderer.shutdown();
                        vkDev.shutdown();
                        emitCpuFallback("T1Renderer::render_frame inspect execution failed",
                                        frec.instances().size(), frec.lights().size(),
                                        frec.ui_cmds().size(), collectedTexts.size(), frec.audio_events().size());
                    } else {
                        ae::gfx::CausalReverseQuery rq(capture);
                        Json pixelsJson = Json::array();
                        std::vector<ae::gfx::InspectProbeOverlay> probes;
                        const int64_t outW = static_cast<int64_t>(capture.output_width);
                        const int64_t outH = static_cast<int64_t>(capture.output_height);
                        bool anyPixelOob = false;
                        int64_t firstOobX = 0, firstOobY = 0;
                        for (size_t i = 0u; i < reqPixels.size(); ++i) {
                            const int64_t rx = reqPixels[i].first;
                            const int64_t ry = reqPixels[i].second;
                            if (rx < 0 || ry < 0 || rx >= outW || ry >= outH) {
                                if (!anyPixelOob) { firstOobX = rx; firstOobY = ry; }
                                anyPixelOob = true;
                                pixelsJson.push(makeOobPixelJson(rx, ry, outW, outH));
                                continue;
                            }
                            const uint32_t px = static_cast<uint32_t>(rx);
                            const uint32_t py = static_cast<uint32_t>(ry);
                            const auto qres = rq.inspect_pixel(px, py);
                            pixelsJson.push(Json::parse(qres.to_json(false)));
                            ae::gfx::InspectProbeOverlay ov{};
                            ov.x = px;
                            ov.y = py;
                            ov.label = "P" + std::to_string(i + 1u);
                            probes.push_back(std::move(ov));
                        }

                        const bool isSwRaster = vkDev.is_software_rasterizer();
                        Json rr = Json::object();
                        rr["protocol"]               = "reify.inspect_render/1";
                        rr["status"]                 = anyPixelOob ? "error" : "ok";
                        rr["valid"]                  = !anyPixelOob;
                        rr["clamped"]                = false;
                        if (anyPixelOob) {
                            inspect_exit_code     = 1;
                            rr["error_code"]      = "INSPECT_PIXEL_OUT_OF_BOUNDS";
                            rr["requested_pixel"] = Json(Json::Array{firstOobX, firstOobY});
                            rr["frame_dims"]      = Json(Json::Array{outW, outH});

                            rep["valid"]           = false;
                            rep["error_code"]      = "INSPECT_PIXEL_OUT_OF_BOUNDS";
                            rep["requested_pixel"] = Json(Json::Array{firstOobX, firstOobY});
                            rep["frame_dims"]      = Json(Json::Array{outW, outH});
                            rep["clamped"]         = false;
                        }
                        rr["gpu_available"]          = !isSwRaster;
                        rr["render_source"]          = isSwRaster ? "SOFTWARE_RASTER_CPU" : "GPU_REAL";
                        rr["asset_binding"]          = hasManifest ? "MANIFEST_VERIFIED" : "FALLBACK_UNIT_CUBE";
                        if (hasManifest) {
                            rr["manifest_sha256"] = manifestLoad.manifest.manifest_sha256;
                            Json ms = Json::object();
                            ms["meshes_registered"]    = static_cast<int64_t>(bindRes.meshes_registered);
                            ms["textures_uploaded"]    = static_cast<int64_t>(bindRes.textures_uploaded);
                            ms["materials_registered"] = static_cast<int64_t>(bindRes.materials_registered);
                            ms["ui_textures_uploaded"] = static_cast<int64_t>(bindRes.ui_textures_uploaded);
                            ms["font_loaded"]          = bindRes.font_loaded;
                            ms["atmosphere_applied"]   = bindRes.atmosphere_applied;
                            rr["manifest_summary"]     = std::move(ms);
                        }
                        rr["submission_ledger"]      = ae::verify::submissionLedgerToJson(fstats.ledger);
                        rr["device_type"]            = std::string(vkDev.device_type_name());
                        rr["device_name"]            = vkDev.device_name();
                        rr["game_id"]                = std::string(spec.game_id);
                        rr["tier"]                   = tierStr;
                        rr["tick"]                   = static_cast<int64_t>(lastSum.tick);
                        rr["width"]                  = static_cast<int64_t>(capture.width);
                        rr["height"]                 = static_cast<int64_t>(capture.height);
                        rr["output_width"]           = static_cast<int64_t>(capture.output_width);
                        rr["output_height"]          = static_cast<int64_t>(capture.output_height);
                        rr["nan_inf_count"]          = static_cast<int64_t>(capture.nan_inf_count);
                        rr["max_overdraw"]           = static_cast<int64_t>(capture.max_overdraw);
                        rr["avg_overdraw"]           = capture.avg_overdraw;
                        rr["draw_table_3d_count"]    = static_cast<int64_t>(capture.draw_table_3d.size());
                        rr["draw_table_ui_count"]    = static_cast<int64_t>(capture.draw_table_ui.size());
                        rr["validation_errors"]      = static_cast<int64_t>(vkDev.validation_error_count());
                        rr["validation_warnings"]    = static_cast<int64_t>(vkDev.validation_warning_count());

                        Json ch = Json::object();
                        ch["rgb_sha256"]       = capture.hashes.rgb_sha256;
                        ch["depth_sha256"]     = capture.hashes.depth_sha256;
                        ch["normal_sha256"]    = capture.hashes.normal_sha256;
                        ch["packed_id_sha256"] = capture.hashes.packed_id_sha256;
                        ch["shadow_sha256"]    = capture.hashes.shadow_sha256;
                        ch["contact_sha256"]   = capture.hashes.contact_sha256;
                        ch["overdraw_sha256"]  = capture.hashes.overdraw_sha256;
                        rr["channels"] = ch;

                        if (!pixelsJson.asArray().empty()) {
                            rr["inspect_pixel"] = pixelsJson.asArray()[0];
                        }
                        rr["pixels"] = pixelsJson;

                        if (!outDir.empty()) {
                            fs::create_directories(outDir);
                            const bool expCh = capture.export_channel_pngs(outDir);
                            const std::string sheetPath = (fs::path(outDir) / "inspect_6ch_sheet.png").string();
                            const bool expSh = capture.export_6ch_sheet_png(sheetPath, probes);
                            rr["exported_channels_ok"] = expCh;
                            rr["exported_sheet_ok"]    = expSh;
                            rr["exported_sheet_path"]  = sheetPath;
                            std::ofstream f(fs::path(outDir) / "inspect_report.json", std::ios::binary | std::ios::trunc);
                            f << rr.dump(2) << "\n";
                        }

                        rep["real_render_inspect"] = rr;
                        renderer.shutdown();
                        vkDev.shutdown();
                    }
                    } // if (assetsReady)
                }
            }
        }
#else
        (void)shaderArg;
        (void)fontArg;
        (void)forceNoGpu;
        (void)wantVal;
        (void)maxInstArg;
        emitCpuFallback("reify binary was built in CPU-only mode without ae_gfx", 0, 0, 0, 0, 0);
#endif
        plugin.destroyV3(stateBuf.data());
        std::cout << rep.dump(2) << "\n";
        return inspect_exit_code;
    }

    std::cout << rep.dump(2) << "\n";
    return 0;
}

int cmdDiff(const ArgMap& args) {
    args.validateAllowed(
        {"--before", "--after", "--game", "--tape", "--tape-a", "--tape-b",
         "--snapshot", "--window",
         "--ticks", "--seed", "--speed",
         "--config", "--data-pack", "--before-frame", "--after-frame",
         "--render-tick", "--out"},
        {"--fail-on-diff"}
    );
    DiffOptions dopts;
    dopts.snapshot_path = args.get("--snapshot");
    if (args.has("--window")) {
        dopts.fork_window_ticks = args.getU32("--window", 60u);
    }
    const std::string game_so = args.get("--game");
    dopts.before_plugin_path = args.has("--before") ? args.get("--before") : game_so;
    dopts.after_plugin_path  = args.has("--after")  ? args.get("--after")  : game_so;
    if (dopts.before_plugin_path.empty() || dopts.after_plugin_path.empty()) {
        throw std::runtime_error("reify diff requires --before & --after, or --game <plugin.so>");
    }
    if (args.has("--tape") && args.has("--tape-a")) {
        throw std::runtime_error("reify diff: specify either --tape or --tape-a, not both");
    }
    dopts.tape_path   = args.has("--tape-a") ? args.get("--tape-a") : args.get("--tape");
    dopts.tape_b_path = args.get("--tape-b");
    if (!dopts.tape_b_path.empty() && dopts.tape_path.empty()) {
        throw std::runtime_error("reify diff: --tape-b requires --tape-a (or --tape)");
    }
    dopts.config_path        = args.get("--config");
    dopts.data_pack_path     = args.get("--data-pack");
    dopts.before_frame_path  = args.get("--before-frame");
    dopts.after_frame_path   = args.get("--after-frame");
    if (args.has("--seed")) {
        dopts.seed = args.getU64("--seed", 20261227ULL);
        dopts.has_explicit_seed = true;
    }
    if (args.has("--ticks")) {
        dopts.ticks = args.getU32("--ticks", 60u);
        dopts.has_explicit_ticks = true;
    }
    if (args.has("--speed")) {
        AeHostSpeedV3 spd = parseSpeedArg(args.get("--speed"));
        dopts.speed_num = spd.speed_num;
        dopts.speed_den = spd.speed_den;
        dopts.has_explicit_speed = true;
    }
    if (args.has("--render-tick")) {
        dopts.render_tick = static_cast<int64_t>(args.getU32("--render-tick", 0u));
    }
    dopts.fail_on_diff = args.has("--fail-on-diff");

    DiffResult res = runCausalDiffFromPaths(dopts);
    Json rep = diffResultToJson(res);
    const std::string out_path = args.get("--out");
    if (!out_path.empty()) {
        writeTextFileChecked(fs::path(out_path), rep.dump(2) + "\n");
    }
    std::cout << rep.dump(2) << "\n";
    if (!res.identical && dopts.fail_on_diff) return 1;
    return 0;
}

int cmdGate(const ArgMap& args) {
    args.validateAllowed({"--policy", "--policy-sha", "--bundle", "--out", "--gates",
                          "--config", "--data-pack", "--timeout-ms", "--mem-limit-mb"});
    GateRunOptions opts;
    opts.policy_path = args.get("--policy");
    opts.policy_sha256 = args.get("--policy-sha");
    opts.bundle_path = args.get("--bundle");
    opts.out_dir = args.get("--out");
    opts.config_path = args.get("--config");
    opts.data_pack_path = args.get("--data-pack");
    opts.worker_timeout_ms = args.getU32("--timeout-ms", 5000u, 1u);
    opts.worker_mem_limit_mb = args.getU64("--mem-limit-mb", 512);
    if (args.has("--gates")) {
        const std::string raw = args.get("--gates");
        if (raw.empty()) {
            opts.requested_gates.push_back("");
        } else {
            size_t pos = 0;
            while (pos <= raw.size()) {
                const size_t comma = raw.find(',', pos);
                std::string tok = (comma == std::string::npos) ? raw.substr(pos) : raw.substr(pos, comma - pos);
                size_t s = 0;
                while (s < tok.size() && std::isspace(static_cast<unsigned char>(tok[s]))) ++s;
                size_t e = tok.size();
                while (e > s && std::isspace(static_cast<unsigned char>(tok[e - 1]))) --e;
                opts.requested_gates.push_back(tok.substr(s, e - s));
                if (comma == std::string::npos) break;
                pos = comma + 1u;
            }
        }
    }

    Json summary;
    int rc = runAeGateV1(opts, summary, nullptr);
    std::cout << summary.dump() << "\n";
    return rc;
}

#if !defined(_WIN32)
struct SubprocOutput {
    int         exit_code = -1;
    std::string combined;
};

SubprocOutput runSubprocessCapture(const std::vector<std::string>& argv_vec) {
    SubprocOutput res;
    int pipefd[2]{-1, -1};
    if (::pipe(pipefd) != 0) {
        res.combined = "pipe() failed";
        return res;
    }
    pid_t pid = ::fork();
    if (pid < 0) {
        ::close(pipefd[0]);
        ::close(pipefd[1]);
        res.combined = "fork() failed";
        return res;
    }
    if (pid == 0) {
        ::close(pipefd[0]);
        ::dup2(pipefd[1], STDOUT_FILENO);
        ::dup2(pipefd[1], STDERR_FILENO);
        ::close(pipefd[1]);
        std::vector<char*> cargs;
        cargs.reserve(argv_vec.size() + 1u);
        for (const auto& s : argv_vec) cargs.push_back(const_cast<char*>(s.c_str()));
        cargs.push_back(nullptr);
        ::execvp(cargs[0], cargs.data());
        _exit(127);
    }
    ::close(pipefd[1]);
    char buf[4096];
    for (;;) {
        ssize_t n = ::read(pipefd[0], buf, sizeof(buf));
        if (n <= 0) break;
        res.combined.append(buf, static_cast<size_t>(n));
    }
    ::close(pipefd[0]);
    int status = 0;
    ::waitpid(pid, &status, 0);
    if (WIFEXITED(status)) res.exit_code = WEXITSTATUS(status);
    else if (WIFSIGNALED(status)) res.exit_code = 128 + WTERMSIG(status);
    return res;
}

bool programExistsInPath(const std::string& name) {
    const char* pathEnv = std::getenv("PATH");
    if (!pathEnv) return false;
    std::stringstream ss(pathEnv);
    std::string dir;
    while (std::getline(ss, dir, ':')) {
        if (dir.empty()) continue;
        fs::path cand = fs::path(dir) / name;
        if (::access(cand.c_str(), X_OK) == 0) return true;
    }
    return false;
}
#endif

#if defined(AE_CLI_HAS_GFX_INSPECT)
fs::path resolveSelfExePath(const std::string& argv0) {
#if defined(__APPLE__)
    char buf[4096]{};
    uint32_t sz = static_cast<uint32_t>(sizeof(buf));
    if (_NSGetExecutablePath(buf, &sz) == 0) {
        std::error_code ec;
        fs::path p = fs::weakly_canonical(fs::path(buf), ec);
        return ec ? fs::path(buf) : p;
    }
#elif defined(__linux__)
    char buf[4096];
    ssize_t n = ::readlink("/proc/self/exe", buf, sizeof(buf) - 1);
    if (n > 0) {
        buf[n] = '\0';
        return fs::path(buf);
    }
#endif
    std::error_code ec;
    fs::path p = fs::weakly_canonical(fs::path(argv0), ec);
    return ec ? fs::path(argv0) : p;
}
#endif

struct ParsedDiag {
    std::string code;
    std::string file;
    int64_t     line = 0;
    std::string expected;
    std::string observed;
};

std::vector<ParsedDiag> parseBuildDiagnostics(const std::string& log, const std::string& defaultCode) {
    std::vector<ParsedDiag> out;
    std::istringstream iss(log);
    std::string lineStr;
    const std::regex compRe(R"(^([^:\n]+):([0-9]+):(?:[0-9]+:)?\s*(?:fatal\s+)?error:\s*(.+)$)");
    const std::regex cmakeRe(R"(^CMake Error at ([^:\n]+):([0-9]+)\s*\([^)]*\):?)");

    while (std::getline(iss, lineStr)) {
        std::smatch m;
        if (std::regex_search(lineStr, m, compRe)) {
            ParsedDiag d;
            d.code     = "COMPILE_ERROR";
            d.file     = m[1].str();
            d.line     = std::stoll(m[2].str());
            d.expected = "valid C/C++23 translation unit";
            d.observed = Json::sanitizeUtf8(m[3].str());
            out.push_back(std::move(d));
            if (out.size() >= 16u) break;
        } else if (std::regex_search(lineStr, m, cmakeRe)) {
            ParsedDiag d;
            d.code     = "CMAKE_CONFIGURE_ERROR";
            d.file     = m[1].str();
            d.line     = std::stoll(m[2].str());
            d.expected = "valid CMake configuration with Reify SDK";
            std::string nextLine;
            if (std::getline(iss, nextLine)) {
                size_t s = 0;
                while (s < nextLine.size() && std::isspace(static_cast<unsigned char>(nextLine[s]))) ++s;
                d.observed = Json::sanitizeUtf8(nextLine.substr(s));
            } else {
                d.observed = Json::sanitizeUtf8(lineStr);
            }
            out.push_back(std::move(d));
            if (out.size() >= 16u) break;
        }
    }
    if (out.empty()) {
        ParsedDiag d;
        d.code     = defaultCode;
        d.file     = "";
        d.line     = 0;
        d.expected = "exit code 0";
        d.observed = Json::sanitizeUtf8(log.size() > 512u ? log.substr(log.size() - 512u) : log);
        out.push_back(std::move(d));
    }
    return out;
}

int emitBuildError(const std::string& code,
                   const std::string& file,
                   int64_t line,
                   const std::string& expected,
                   const std::string& observed,
                   const std::vector<ParsedDiag>& diags = {}) {
    Json err = Json::object();
    err["protocol"]   = "reify-build/v1";
    err["status"]     = "error";
    err["subcommand"] = "build";
    err["code"]       = code;
    err["file"]       = file;
    err["line"]       = line;
    err["expected"]   = expected;
    err["observed"]   = Json::sanitizeUtf8(observed);
    Json dj = Json::array();
    for (const auto& d : diags) {
        Json item = Json::object();
        item["code"]     = d.code;
        item["file"]     = d.file;
        item["line"]     = d.line;
        item["expected"] = d.expected;
        item["observed"] = d.observed;
        dj.push(item);
    }
    err["diagnostics"] = dj;
    std::cout << err.dump(2) << "\n";
    return 1;
}

int cmdBuild(const ArgMap& args, const std::string& argv0) {
    args.validateAllowed(
        {"--project", "--sdk", "--build-dir", "--config", "--jobs",
         "--c-compiler", "--cxx-compiler", "--cflags", "--cxxflags", "--ldflags"},
        {"--force"}
    );
#if defined(_WIN32)
    return emitBuildError("UNSUPPORTED_PLATFORM", "", 0, "POSIX host", "reify build POSIX subprocess not implemented on Win32");
#else
    const fs::path projectDir = fs::absolute(fs::path(args.req("--project")));
    const fs::path cmakeFile  = projectDir / "CMakeLists.txt";
    if (!fs::exists(cmakeFile)) {
        return emitBuildError("PROJECT_NOT_FOUND", cmakeFile.string(), 0,
                              "existing CMakeLists.txt", "file not found");
    }

    const std::string sdkStr = ae::verify::locateReifySdkPrefix(args.get("--sdk"), argv0);
    if (sdkStr.empty()) {
        return emitBuildError("SDK_NOT_FOUND", "", 0,
                              "--sdk <prefix> or installed ReifyConfig.cmake",
                              "unable to locate precompiled Reify SDK");
    }
    const fs::path sdkPath = fs::absolute(fs::path(sdkStr));
    const bool hasConfig = fs::exists(sdkPath / "lib" / "cmake" / "Reify" / "ReifyConfig.cmake") ||
                           fs::exists(sdkPath / "lib64" / "cmake" / "Reify" / "ReifyConfig.cmake");
    if (!hasConfig) {
        return emitBuildError("SDK_NOT_FOUND",
                              (sdkPath / "lib" / "cmake" / "Reify" / "ReifyConfig.cmake").string(),
                              0, "installed ReifyConfig.cmake", "ReifyConfig.cmake not found in --sdk prefix");
    }

    const fs::path buildDir = args.has("--build-dir")
        ? fs::absolute(fs::path(args.get("--build-dir")))
        : (projectDir / "build");
    const std::string config = args.get("--config", "Release");
    const uint64_t jobs      = args.getU64("--jobs", 4ULL);
    const bool forceBuild    = args.has("--force");

    using Clock = std::chrono::steady_clock;
    const auto tStart = Clock::now();

    // Compute accurate content-based incremental build fingerprint
    ae::verify::SdkFingerprintOptions fopt{};
    fopt.project_dir     = projectDir.string();
    fopt.sdk_prefix      = sdkPath.string();
    fopt.argv0           = argv0;
    fopt.config          = config;
    fopt.c_compiler      = args.get("--c-compiler");
    fopt.cxx_compiler    = args.get("--cxx-compiler");
    fopt.cflags          = args.get("--cflags");
    fopt.cxxflags        = args.get("--cxxflags");
    fopt.ldflags         = args.get("--ldflags");
    fopt.scan_cmake_file = true;

    const fs::path specPath = projectDir / "game.spec.json";
    if (fs::exists(specPath)) {
        try {
            Json spec = Json::parseFile(specPath.string());
            if (!spec.isObject()) {
                return emitBuildError("INVALID_GAME_SPEC", specPath.string(), 0,
                                      "JSON object in game.spec.json", "root value is not an object");
            }
            if (spec.has("plugin_source") && spec.at("plugin_source").isString()) {
                fopt.entry_sources.push_back(spec.at("plugin_source").asString());
            }
            if (spec.has("scene_source") && spec.at("scene_source").isString()) {
                const std::string ss = spec.at("scene_source").asString();
                if (!ss.empty()) fopt.entry_sources.push_back(ss);
            }
            if (spec.has("modules") && spec.at("modules").isArray()) {
                for (const auto& m : spec.at("modules").asArray()) {
                    if (m.isString()) fopt.modules.push_back(m.asString());
                }
            }
        } catch (const std::exception& exc) {
            return emitBuildError("INVALID_GAME_SPEC", specPath.string(), 0,
                                  "valid game.spec.json", exc.what());
        }
    }

    const ae::verify::SdkBuildFingerprint fp = ae::verify::computeSdkBuildFingerprint(fopt);
    const fs::path fpCachePath = buildDir / ".reify_build_fingerprint.json";

    Json prevCache;
    bool hasPrevCache = false;
    if (fs::exists(fpCachePath)) {
        try {
            prevCache = Json::parseFile(fpCachePath.string());
            hasPrevCache = prevCache.isObject() && prevCache.has("fingerprint") && prevCache.at("fingerprint").isObject();
        } catch (...) {
            hasPrevCache = false;
        }
    }

    bool artifactsIntact = false;
    std::vector<std::string> cachedArtifactPaths;
    if (hasPrevCache && prevCache.has("artifact_hashes") && prevCache.at("artifact_hashes").isObject()) {
        artifactsIntact = true;
        const auto& ah = prevCache.at("artifact_hashes").asObject();
        if (ah.empty()) artifactsIntact = false;
        for (const auto& [apath, expectedSha] : ah) {
            if (!fs::exists(apath) || ae::verify::sha256FileStreaming(apath) != expectedSha.asString()) {
                artifactsIntact = false;
                break;
            }
            cachedArtifactPaths.push_back(apath);
        }
        std::sort(cachedArtifactPaths.begin(), cachedArtifactPaths.end());
    }

    const std::string prevCombined = hasPrevCache && prevCache.at("fingerprint").has("combined_sha256")
        ? prevCache.at("fingerprint").at("combined_sha256").asString() : "";
    const std::string prevSdk = (hasPrevCache && prevCache.has("sdk") && prevCache.at("sdk").isString())
        ? prevCache.at("sdk").asString() : "";

    if (!forceBuild && hasPrevCache && artifactsIntact && prevCombined == fp.combined_sha256 &&
        prevSdk == sdkPath.string()) {
        const auto tHit = Clock::now();
        Json artifacts = Json::array();
        for (const auto& n : cachedArtifactPaths) artifacts.push(n);
        Json rep = Json::object();
        rep["protocol"]           = "reify-build/v1";
        rep["status"]             = "ok";
        rep["project"]            = projectDir.string();
        rep["sdk"]                = sdkPath.string();
        rep["build_dir"]          = buildDir.string();
        rep["config"]             = config;
        rep["cache_hit"]          = true;
        rep["recompiled_count"]   = 0;
        rep["rebuild_reason"]     = "cache_hit";
        rep["fingerprint_sha256"] = fp.combined_sha256;
        rep["fingerprint"]        = fp.toJson();
        rep["configure_ms"]       = 0.0;
        rep["build_ms"]           = 0.0;
        rep["total_ms"]           = std::chrono::duration<double, std::milli>(tHit - tStart).count();
        rep["artifacts"]          = artifacts;
        std::cout << rep.dump(2) << "\n";
        return 0;
    }

    std::string rebuildReason = forceBuild ? "forced" : "initial_build";
    if (!forceBuild && hasPrevCache) {
        if (prevCombined == fp.combined_sha256 && !artifactsIntact) {
            rebuildReason = "artifact_missing";
        } else {
            rebuildReason = ae::verify::classifyFingerprintChange(
                prevCache.at("fingerprint"), fp, prevSdk, sdkPath.string());
        }
    }

    const bool needConfigure =
        forceBuild || !fs::exists(buildDir / "CMakeCache.txt") ||
        rebuildReason == "initial_build" || rebuildReason == "cmake_changed" ||
        rebuildReason == "compiler_or_flags_changed" || rebuildReason == "sdk_path_changed";

    auto tAfterCfg = Clock::now();
    if (needConfigure) {
        std::vector<std::string> cfgCmd = {"cmake", "-S", projectDir.string(), "-B", buildDir.string()};
        if (programExistsInPath("ninja")) {
            cfgCmd.push_back("-G");
            cfgCmd.push_back("Ninja");
        }
        cfgCmd.push_back("-DCMAKE_BUILD_TYPE=" + config);
        cfgCmd.push_back("-DCMAKE_PREFIX_PATH=" + sdkPath.string());
        cfgCmd.push_back("-DREIFY_SDK_PREFIX=" + sdkPath.string());
        cfgCmd.push_back("-DAE_FETCH_THIRD_PARTY=OFF");
        if (!fopt.c_compiler.empty())   cfgCmd.push_back("-DCMAKE_C_COMPILER=" + fopt.c_compiler);
        if (!fopt.cxx_compiler.empty()) cfgCmd.push_back("-DCMAKE_CXX_COMPILER=" + fopt.cxx_compiler);
        cfgCmd.push_back("-DCMAKE_C_FLAGS=" + fp.effective_cflags);
        cfgCmd.push_back("-DCMAKE_CXX_FLAGS=" + fp.effective_cxxflags);
        cfgCmd.push_back("-DCMAKE_EXE_LINKER_FLAGS=" + fp.effective_ldflags);
        cfgCmd.push_back("-DCMAKE_SHARED_LINKER_FLAGS=" + fp.effective_ldflags);
        cfgCmd.push_back("-DCMAKE_MODULE_LINKER_FLAGS=" + fp.effective_ldflags);

        const SubprocOutput cfgOut = runSubprocessCapture(cfgCmd);
        tAfterCfg = Clock::now();
        if (cfgOut.exit_code != 0) {
            auto diags = parseBuildDiagnostics(cfgOut.combined, "CONFIGURE_FAILED");
            const auto& first = diags.front();
            return emitBuildError(first.code, first.file, first.line, first.expected, first.observed, diags);
        }
    }

    std::vector<std::string> bldCmd = {
        "cmake", "--build", buildDir.string(), "-j", std::to_string(std::max<uint64_t>(1ULL, jobs))
    };
    SubprocOutput bldOut = runSubprocessCapture(bldCmd);
    int64_t recompiledCount = ae::verify::countCompiledActionsFromBuildLog(bldOut.combined);

    // Content-hash immunity against coarse mtime granularity / external SDK header or lib edits
    if (bldOut.exit_code == 0 && recompiledCount == 0 &&
        (forceBuild || rebuildReason == "local_header_changed" || rebuildReason == "source_changed" ||
         rebuildReason == "sdk_header_changed" || rebuildReason == "engine_lib_changed" ||
         rebuildReason == "compiler_or_flags_changed")) {
        std::vector<std::string> cleanBldCmd = {
            "cmake", "--build", buildDir.string(), "--clean-first", "-j", std::to_string(std::max<uint64_t>(1ULL, jobs))
        };
        bldOut = runSubprocessCapture(cleanBldCmd);
        recompiledCount = ae::verify::countCompiledActionsFromBuildLog(bldOut.combined);
    }

    const auto tAfterBld = Clock::now();
    if (bldOut.exit_code != 0) {
        auto diags = parseBuildDiagnostics(bldOut.combined, "BUILD_FAILED");
        const auto& first = diags.front();
        return emitBuildError(first.code, first.file, first.line, first.expected, first.observed, diags);
    }

    Json artifacts = Json::array();
    Json artifactHashes = Json::object();
    const fs::path binDir = buildDir / "bin";
    if (fs::exists(binDir) && fs::is_directory(binDir)) {
        std::vector<std::string> names;
        for (const auto& entry : fs::directory_iterator(binDir)) {
            if (entry.is_regular_file()) names.push_back(entry.path().string());
        }
        std::sort(names.begin(), names.end());
        for (const auto& n : names) {
            artifacts.push(n);
            artifactHashes[n] = ae::verify::sha256FileStreaming(n);
        }
    }

    // Persist build fingerprint cache atomically
    {
        Json cacheDoc = Json::object();
        cacheDoc["sdk"]             = sdkPath.string();
        cacheDoc["config"]          = config;
        cacheDoc["fingerprint"]     = fp.toJson();
        cacheDoc["artifact_hashes"] = artifactHashes;
        const fs::path tmpFp = buildDir / (".reify_build_fingerprint.tmp." + std::to_string(::getpid()));
        std::ofstream cf(tmpFp, std::ios::binary | std::ios::trunc);
        if (cf) {
            cf << cacheDoc.dump(2) << "\n";
            cf.flush();
            cf.close();
            std::error_code rec;
            fs::rename(tmpFp, fpCachePath, rec);
            if (rec) fs::remove(tmpFp, rec);
        }
    }

    Json rep = Json::object();
    rep["protocol"]           = "reify-build/v1";
    rep["status"]             = "ok";
    rep["project"]            = projectDir.string();
    rep["sdk"]                = sdkPath.string();
    rep["build_dir"]          = buildDir.string();
    rep["config"]             = config;
    rep["cache_hit"]          = false;
    rep["recompiled_count"]   = recompiledCount;
    rep["rebuild_reason"]     = rebuildReason;
    rep["fingerprint_sha256"] = fp.combined_sha256;
    rep["fingerprint"]        = fp.toJson();
    rep["configure_ms"]       = needConfigure
        ? std::chrono::duration<double, std::milli>(tAfterCfg - tStart).count() : 0.0;
    rep["build_ms"]           = std::chrono::duration<double, std::milli>(tAfterBld - tAfterCfg).count();
    rep["total_ms"]           = std::chrono::duration<double, std::milli>(tAfterBld - tStart).count();
    rep["artifacts"]          = artifacts;
    std::cout << rep.dump(2) << "\n";
    return 0;
#endif
}

int cmdPlay(const ArgMap& args, const std::string& argv0) {
    (void)argv0;
    args.validateAllowed(
        {"--game", "--record", "--replay", "--resume-save", "--save-out",
         "--inject-key", "--inject-mouse", "--inject-cmd",
         "--assets", "--tier", "--shader-dir", "--font", "--max-instances",
         "--ticks", "--seed", "--speed",
         "--config", "--data-pack", "--out", "--width", "--height", "--late-ms"},
        {"--headless-window", "--no-gpu", "--validate"},
        {"--inject-key", "--inject-mouse", "--inject-cmd"}
    );
#if !defined(AE_CLI_HAS_RUNTIME)
    Json err = Json::object();
    err["protocol"]   = "reify-play/v1";
    err["status"]     = "error";
    err["subcommand"] = "play";
    err["error_code"] = "RUNTIME_MODULES_NOT_LINKED";
    err["reason"]     = "reify was built without platform/session/audio_device/ui modules";
    std::cerr << "[reify play] error [RUNTIME_MODULES_NOT_LINKED]: "
              << err["reason"].asString() << "\n";
    std::cout << err.dump(2) << "\n";
    return 2;
#else
    auto emitPlayError = [](const std::string& code, const std::string& reason,
                            int exitCode, const std::string& assetBinding = {}) -> int {
        Json err = Json::object();
        err["protocol"]   = "reify-play/v1";
        err["status"]     = "error";
        err["subcommand"] = "play";
        err["error_code"] = code;
        err["reason"]     = Json::sanitizeUtf8(reason);
        if (!assetBinding.empty()) err["asset_binding"] = assetBinding;
        std::cerr << "[reify play] error [" << code << "]: " << err["reason"].asString() << "\n";
        std::cout << err.dump(2) << "\n";
        return exitCode;
    };

    try {
    struct InjectedKeySpec {
        uint64_t    tick = 0u;
        std::string key;
        bool        is_mouse = false;
        bool        has_action_override = false;
        uint32_t    action_override     = 0u;
    };
    struct InjectedMouseSpec {
        uint64_t    tick = 0u;
        float       x = 0.0f;
        float       y = 0.0f;
        std::string button; // "MouseLeft" | "MouseRight" | "MouseMiddle" | "move"
        std::string action; // "click" | "down" | "up" | "move"
    };
    struct InjectedCmdSpec {
        uint64_t             tick = 0u;
        uint32_t             action = 0u;
        int64_t              v[4] = {0, 0, 0, 0};
        std::vector<uint8_t> payload;
    };

    auto normalizeMouseButtonName = [](const std::string& raw, std::string& outBtn) -> bool {
        std::string lo;
        lo.reserve(raw.size());
        for (char c : raw) lo.push_back(static_cast<char>(std::tolower(static_cast<unsigned char>(c))));
        if (lo == "left" || lo == "mouseleft" || lo == "mouse_left" || lo == "lmb") {
            outBtn = "MouseLeft";
            return true;
        }
        if (lo == "right" || lo == "mouseright" || lo == "mouse_right" || lo == "rmb") {
            outBtn = "MouseRight";
            return true;
        }
        if (lo == "middle" || lo == "mousemiddle" || lo == "mouse_middle" || lo == "mmb") {
            outBtn = "MouseMiddle";
            return true;
        }
        if (lo == "move" || lo == "none" || lo == "motion") {
            outBtn = "move";
            return true;
        }
        return false;
    };

    auto decodeHexBytes = [](const std::string& hexStr, std::vector<uint8_t>& outBytes) -> bool {
        if (hexStr.empty() || (hexStr.size() % 2u) != 0u) return false;
        outBytes.clear();
        outBytes.reserve(hexStr.size() / 2u);
        auto nib = [](char c) -> int {
            if (c >= '0' && c <= '9') return c - '0';
            if (c >= 'a' && c <= 'f') return 10 + (c - 'a');
            if (c >= 'A' && c <= 'F') return 10 + (c - 'A');
            return -1;
        };
        for (size_t i = 0; i < hexStr.size(); i += 2u) {
            const int hi = nib(hexStr[i]);
            const int lo = nib(hexStr[i + 1u]);
            if (hi < 0 || lo < 0) return false;
            outBytes.push_back(static_cast<uint8_t>((hi << 4) | lo));
        }
        return true;
    };

    std::vector<InjectedKeySpec> injectedKeys;
    for (const auto& raw : args.getAll("--inject-key")) {
        const auto c1 = raw.find(':');
        if (c1 == std::string::npos || c1 == 0u || c1 + 1u >= raw.size()) {
            throw std::runtime_error("INVALID_INJECT_KEY: Invalid --inject-key format (expected '<tick>:<key>' or '<tick>:<key>:<action>'): " + raw);
        }
        InjectedKeySpec ks{};
        ks.tick = std::stoull(raw.substr(0u, c1));
        const auto c2 = raw.find(':', c1 + 1u);
        if (c2 == std::string::npos) {
            ks.key = raw.substr(c1 + 1u);
        } else {
            ks.key = raw.substr(c1 + 1u, c2 - (c1 + 1u));
            ks.has_action_override = true;
            ks.action_override = static_cast<uint32_t>(std::stoul(raw.substr(c2 + 1u)));
        }
        if (ks.key.empty()) {
            throw std::runtime_error("INVALID_INJECT_KEY: Empty key name in --inject-key: " + raw);
        }
        std::string normMouse;
        if (normalizeMouseButtonName(ks.key, normMouse) && normMouse != "move") {
            ks.key      = normMouse;
            ks.is_mouse = true;
        }
        injectedKeys.push_back(std::move(ks));
    }

    std::vector<InjectedMouseSpec> injectedMice;
    for (const auto& raw : args.getAll("--inject-mouse")) {
        const auto c1 = raw.find(':');
        if (c1 == std::string::npos || c1 == 0u || c1 + 1u >= raw.size()) {
            throw std::runtime_error("INVALID_INJECT_MOUSE: Expected '<tick>:<x>,<y>,<button>[,down|up|click|move]': " + raw);
        }
        InjectedMouseSpec ms{};
        ms.tick = std::stoull(raw.substr(0u, c1));
        const std::string body = raw.substr(c1 + 1u);
        std::vector<std::string> parts;
        size_t start = 0u;
        while (start <= body.size()) {
            const auto comma = body.find(',', start);
            if (comma == std::string::npos) {
                parts.push_back(body.substr(start));
                break;
            }
            parts.push_back(body.substr(start, comma - start));
            start = comma + 1u;
        }
        if (parts.size() < 3u || parts.size() > 4u) {
            throw std::runtime_error("INVALID_INJECT_MOUSE: Expected 3 or 4 comma-separated fields '<x>,<y>,<button>[,down|up|click|move]': " + raw);
        }
        ms.x = std::stof(parts[0]);
        ms.y = std::stof(parts[1]);
        if (!std::isfinite(ms.x) || !std::isfinite(ms.y)) {
            throw std::runtime_error("INVALID_INJECT_MOUSE: Non-finite mouse coordinates in: " + raw);
        }
        if (!normalizeMouseButtonName(parts[2], ms.button)) {
            throw std::runtime_error("INVALID_INJECT_MOUSE: Unknown mouse button '" + parts[2] + "' in: " + raw);
        }
        if (parts.size() == 4u) {
            std::string act;
            for (char c : parts[3]) act.push_back(static_cast<char>(std::tolower(static_cast<unsigned char>(c))));
            if (act != "down" && act != "up" && act != "click" && act != "move") {
                throw std::runtime_error("INVALID_INJECT_MOUSE: Unknown mouse action '" + parts[3] + "' (expected down|up|click|move)");
            }
            ms.action = act;
        } else {
            ms.action = (ms.button == "move") ? "move" : "click";
        }
        if (ms.button == "move" && ms.action != "move") {
            throw std::runtime_error("INVALID_INJECT_MOUSE: Button 'move'/'none' only supports action 'move': " + raw);
        }
        injectedMice.push_back(std::move(ms));
    }

    std::vector<InjectedCmdSpec> injectedCmds;
    for (const auto& raw : args.getAll("--inject-cmd")) {
        const auto c1 = raw.find(':');
        if (c1 == std::string::npos || c1 == 0u || c1 + 1u >= raw.size()) {
            throw std::runtime_error("INVALID_INJECT_CMD: Expected '<tick>:<action>[:<hex_or_int_payload>]': " + raw);
        }
        InjectedCmdSpec cs{};
        cs.tick = std::stoull(raw.substr(0u, c1));
        const auto c2 = raw.find(':', c1 + 1u);
        const std::string actStr = (c2 == std::string::npos) ? raw.substr(c1 + 1u) : raw.substr(c1 + 1u, c2 - (c1 + 1u));
        if (actStr.empty()) {
            throw std::runtime_error("INVALID_INJECT_CMD: Empty action id in: " + raw);
        }
        cs.action = static_cast<uint32_t>(std::stoul(actStr, nullptr, 0));
        if (c2 != std::string::npos) {
            const std::string payStr = raw.substr(c2 + 1u);
            if (payStr.empty()) {
                throw std::runtime_error("INVALID_INJECT_CMD: Empty payload after ':' in: " + raw);
            }
            if (payStr.rfind("hex:", 0u) == 0u) {
                const std::string hs = payStr.substr(4u);
                if (!decodeHexBytes(hs, cs.payload)) {
                    throw std::runtime_error("INVALID_INJECT_CMD: Invalid hex payload (expected even-length hex digits): " + raw);
                }
                if (cs.payload.size() <= 8u) {
                    uint64_t uv = 0ULL;
                    for (uint8_t b : cs.payload) uv = (uv << 8u) | static_cast<uint64_t>(b);
                    cs.v[0] = static_cast<int64_t>(uv);
                }
            } else if ((payStr.rfind("0x", 0u) == 0u || payStr.rfind("0X", 0u) == 0u) &&
                       payStr.find(',') == std::string::npos) {
                const std::string hs = payStr.substr(2u);
                if (hs.size() >= 2u && (hs.size() % 2u) == 0u && decodeHexBytes(hs, cs.payload)) {
                    if (cs.payload.size() <= 8u) {
                        uint64_t uv = 0ULL;
                        for (uint8_t b : cs.payload) uv = (uv << 8u) | static_cast<uint64_t>(b);
                        cs.v[0] = static_cast<int64_t>(uv);
                    }
                } else {
                    size_t endPos = 0u;
                    cs.v[0] = std::stoll(payStr, &endPos, 0);
                    if (endPos != payStr.size()) {
                        throw std::runtime_error("INVALID_INJECT_CMD: Invalid hex/integer payload in: " + raw);
                    }
                }
            } else {
                std::vector<std::string> nums;
                size_t pos = 0u;
                while (pos <= payStr.size()) {
                    const auto comma = payStr.find(',', pos);
                    if (comma == std::string::npos) {
                        nums.push_back(payStr.substr(pos));
                        break;
                    }
                    nums.push_back(payStr.substr(pos, comma - pos));
                    pos = comma + 1u;
                }
                if (nums.empty() || nums.size() > 4u) {
                    throw std::runtime_error("INVALID_INJECT_CMD: Expected 1..4 integer arguments in: " + raw);
                }
                for (size_t i = 0u; i < nums.size(); ++i) {
                    size_t endPos = 0u;
                    cs.v[i] = std::stoll(nums[i], &endPos, 0);
                    if (endPos != nums[i].size()) {
                        throw std::runtime_error("INVALID_INJECT_CMD: Invalid integer payload token '" + nums[i] + "' in: " + raw);
                    }
                }
            }
        }
        injectedCmds.push_back(std::move(cs));
    }

    const std::string gameSo         = args.req("--game");
    const std::string recordPath     = args.get("--record");
    const std::string replayPath     = args.get("--replay");
    const std::string resumeSavePath = args.get("--resume-save");
    const std::string saveOutPath    = args.get("--save-out");
    const std::string assetsPath     = args.get("--assets");
    const std::string tierStr    = args.get("--tier", "T1");
    const ParsedRenderTier parsedTier = parseRenderTierStrict(tierStr);
    const std::string shaderArg  = args.get("--shader-dir");
    const std::string fontArg    = args.get("--font");
    const std::string configPath = args.get("--config");
    const std::string dpPath     = args.get("--data-pack");
    const std::string outDir     = args.get("--out");
    const bool        headless   = args.has("--headless-window");
    const bool        forceNoGpu = args.has("--no-gpu");
    const bool        wantVal    = args.has("--validate");
    const uint64_t    seed       = args.getU64("--seed", 20261227ULL);
    const uint64_t    maxTicks   = args.getU64("--ticks", headless ? 30ULL : 0ULL);
    const int         width      = static_cast<int>(args.getU32("--width", 1280u, 1u, 16384u));
    const int         height     = static_cast<int>(args.getU32("--height", 720u, 1u, 16384u));
    const uint32_t    maxInstArg = args.getU32("--max-instances", 2048u, 1u);
    const int         lateMs     = args.has("--late-ms") ? static_cast<int>(args.getU32("--late-ms", 8u, 0u, 60000u)) : -1;
    const AeHostSpeedV3 speed    = parseSpeedArg(args.get("--speed", "1/1"));
    const bool        hasManifest = !assetsPath.empty();
    const bool        hasAnyInjection = !injectedKeys.empty() || !injectedMice.empty() || !injectedCmds.empty();
    (void)parsedTier;

    if (!replayPath.empty() && hasAnyInjection) {
        throw std::runtime_error("INVALID_ARG: --inject-key/--inject-mouse/--inject-cmd cannot be combined with --replay (use --record to capture injected inputs)");
    }
    if (!replayPath.empty() && !recordPath.empty()) {
        throw std::runtime_error("INVALID_ARG: --record cannot be combined with --replay");
    }
    if (hasAnyInjection && (!outDir.empty() || lateMs >= 0)) {
        throw std::runtime_error(
            "UNSUPPORTED_OPTION: --out (WAL directory) and --late-ms are not supported with deterministic --inject-* playback");
    }

    ae::verify::SceneManifestLoadResult manifestLoad{};
    if (hasManifest) {
        manifestLoad = ae::verify::loadSceneManifestFile(assetsPath);
        if (!manifestLoad.ok) {
            return emitPlayError(manifestLoad.error_code, manifestLoad.error_message, 1, "MANIFEST_ERROR");
        }
    }

    std::vector<uint8_t> cfgBytes, dpBytes;
    if (!configPath.empty()) cfgBytes = readRegularFileOnce(configPath, false).bytes;
    if (!dpPath.empty())     dpBytes  = readRegularFileOnce(dpPath, false).bytes;

    auto plugin = ae::session::PluginV3::load(gameSo);

    // Real SDL3 window (dummy video driver when --headless-window, ZERO SDL_GPUDevice).
    ae::platform::WindowRequest wreq;
    wreq.title         = std::string("Reify Play — ") + plugin->gameId();
    wreq.width         = width;
    wreq.height        = height;
    wreq.headless      = headless;
    wreq.vulkanSurface = !headless;
    ae::platform::Window window(wreq);

    int ptW = width, ptH = height, pxW = width, pxH = height;
    window.size(ptW, ptH, pxW, pxH);
    const float dpi = window.dpiScale();

    // Unified per-frame render sink: binds `--assets` onto T1Renderer when GPU is available,
    // otherwise executes explicit CPU/UI path on every frame (ZERO post-stop single-dump stub).
    struct PlayRenderSink {
        ae::ui::UiFrameRecorderBridge frameBridge;
        uint32_t    renderW          = 1280u;
        uint32_t    renderH          = 720u;
        float       dpiScale         = 1.0f;
        uint64_t    framesRendered   = 0u;
        uint64_t    framesPresented  = 0u;
        std::string assetBinding     = "UI_ONLY";
        std::string renderSource     = "UI_ONLY";
        std::string manifestSha256;
        std::string gpuDeviceName;
        std::string gpuDeviceType;
        std::string finalFrameSha256;
        bool        gpuActive        = false;
        bool        gpuHardware      = false;
        bool        swapchainActive  = false;
        bool        hasManifestData  = false;
#if defined(AE_CLI_HAS_GFX_INSPECT)
        ae::gfx::T1VulkanDevice    vkDev;
        ae::gfx::T1Renderer        renderer;
        ae::ui::FontAtlas          uiAtlas;
        bool                       hasUiAtlas       = false;
        bool                       hasAtmosphere    = false;
        ae::gfx::T1SceneAtmosphere atmosphere{};
        ae::gfx::SubmissionLedger  lastLedger{};
        uint32_t                   validationErrors   = 0u;
        uint32_t                   validationWarnings = 0u;
#endif
        ~PlayRenderSink() { shutdown(); }

        void shutdown() {
#if defined(AE_CLI_HAS_GFX_INSPECT)
            if (gpuActive) {
                validationErrors   = vkDev.validation_error_count();
                validationWarnings = vkDev.validation_warning_count();
                renderer.shutdown();
                vkDev.shutdown();
                gpuActive       = false;
                swapchainActive = false;
            }
#endif
        }

        bool initGpuIfRequested(bool hasManifestFlag,
                                const ae::verify::SceneManifestLoadResult& mLoad,
                                bool noGpu,
                                bool isHeadless,
                                bool wantValidation,
                                const std::string& tier,
                                const std::string& shaderDirArg,
                                const std::string& fontPathArg,
                                uint32_t maxInstances,
                                const std::string& exeArgv0,
                                ae::platform::Window& win,
                                const std::vector<std::string>& initialTexts,
                                std::string& outErrCode,
                                std::string& outErrMsg) {
            hasManifestData = hasManifestFlag;
            if (hasManifestFlag) manifestSha256 = mLoad.manifest.manifest_sha256;
#if defined(AE_CLI_HAS_GFX_INSPECT)
            if (!hasManifestFlag || noGpu) {
                assetBinding = "UI_ONLY";
                renderSource = "UI_ONLY";
                return true;
            }
            const ParsedRenderTier pt = parseRenderTierStrict(tier);
            const ae::gfx::QualityTier qtier =
                (pt == ParsedRenderTier::T3) ? ae::gfx::QualityTier::T3 :
                (pt == ParsedRenderTier::T2) ? ae::gfx::QualityTier::T2 : ae::gfx::QualityTier::T1;

            ae::gfx::T1DeviceConfig dcfg{};
            dcfg.enable_validation  = wantValidation;
            dcfg.enable_swapchain   = !isHeadless;
            dcfg.enable_mesh_shader = (qtier >= ae::gfx::QualityTier::T2);
            dcfg.enable_ray_query   = (qtier >= ae::gfx::QualityTier::T3);
            std::vector<std::string> sdlExts;
            if (!isHeadless) {
                sdlExts = win.requiredVulkanInstanceExtensions();
                for (const auto& s : sdlExts) dcfg.extra_instance_extensions.push_back(s.c_str());
            }

            std::string vkErr;
            if (!vkDev.init(dcfg, vkErr)) {
                assetBinding = "UI_ONLY";
                renderSource = "UI_ONLY";
                return true;
            }

            if (!isHeadless) {
                VkSurfaceKHR surface = VK_NULL_HANDLE;
                std::string surfErr;
                if (win.createVulkanSurface(vkDev.instance(), nullptr, &surface, &surfErr) &&
                    surface != VK_NULL_HANDLE) {
                    std::string scErr;
                    if (vkDev.init_swapchain(surface, renderW, renderH, scErr)) {
                        swapchainActive = true;
                    }
                }
            }

            const std::string spvDir = resolveGfxShaderSpvDir(shaderDirArg, exeArgv0);
            ae::gfx::T1RendererConfig rcfg{};
            rcfg.width             = renderW;
            rcfg.height            = renderH;
            rcfg.max_tier          = qtier;
            rcfg.active_tier       = qtier;
            rcfg.max_instances     = maxInstances;
            rcfg.enable_inspect    = false;
            rcfg.strict_submission = true;
            rcfg.shader_spv_dir    = spvDir;

            std::string renErr;
            if (!renderer.init(vkDev, rcfg, renErr)) {
                vkDev.shutdown();
                assetBinding = "UI_ONLY";
                renderSource = "UI_ONLY";
                return true;
            }

            auto bindRes = ae::verify::bindSceneManifestToT1Renderer(
                mLoad.manifest, renderer, fontPathArg, initialTexts, &uiAtlas);
            if (!bindRes.ok) {
                renderer.shutdown();
                vkDev.shutdown();
                outErrCode = bindRes.error_code.empty() ? "SCENE_MANIFEST_BIND_FAILED" : bindRes.error_code;
                outErrMsg  = bindRes.error_message;
                return false;
            }

            gpuActive     = true;
            gpuHardware   = vkDev.is_hardware_gpu();
            hasUiAtlas    = bindRes.font_loaded;
            hasAtmosphere = bindRes.atmosphere_applied;
            atmosphere    = bindRes.atmosphere;
            assetBinding  = "MANIFEST_VERIFIED";
            renderSource  = gpuHardware ? "GPU_REAL" : "SOFTWARE_RASTER_CPU";
            gpuDeviceName = vkDev.device_name();
            gpuDeviceType = vkDev.device_type_name();
            return true;
#else
            (void)mLoad; (void)noGpu; (void)isHeadless; (void)wantValidation;
            (void)tier; (void)shaderDirArg; (void)fontPathArg; (void)maxInstances;
            (void)exeArgv0; (void)win; (void)initialTexts; (void)outErrCode; (void)outErrMsg;
            assetBinding = "UI_ONLY";
            renderSource = "UI_ONLY";
            return true;
#endif
        }

        void renderFrame(const std::function<int(double, const AeFrameRecorderV3*, void*)>& invokeBuildFrame,
                         double alpha, uint64_t tick, bool captureFinalHash) {
            if (gpuActive) {
#if defined(AE_CLI_HAS_GFX_INSPECT)
                ae::gfx::T1FrameRecorder frec;
                frec.reset(renderW, renderH);
                frec.set_causal_context(0ULL, tick, 0u);
                if (hasAtmosphere) frec.set_atmosphere(atmosphere);
                if (hasUiAtlas) {
                    frec.set_text_expander([this](const AeFrame2DTextV3& desc, const char* utf8,
                                                  std::vector<ae::gfx::T1UiDrawCmdGpu>& outCmds) {
                        ae::ui::AeUiDrawList dl;
                        dl.clear(renderW, renderH, 1.0f);
                        const ae::ui::AeUiRect clip{0.0f, 0.0f,
                            static_cast<float>(renderW), static_cast<float>(renderH)};
                        const float fontPx = (desc.font_px > 0.0f) ? desc.font_px : 16.0f;
                        dl.push_2d_text_utf8(uiAtlas, desc.elem_id, 10,
                                             desc.x, desc.y + fontPx, fontPx, clip, desc.color_rgba8,
                                             std::string_view(utf8 ? utf8 : "", desc.text_byte_len));
                        for (const auto& c : dl.commands) {
                            ae::gfx::T1UiDrawCmdGpu gc{};
                            gc.kind         = c.kind;
                            gc.flags        = ae::gfx::T1_UI_FLAG_MSDF_RGB8;
                            gc.texture_id   = 0u;
                            gc.color_rgba8  = c.color_rgba8;
                            gc.rect[0]      = c.rect.x; gc.rect[1] = c.rect.y;
                            gc.rect[2]      = c.rect.w; gc.rect[3] = c.rect.h;
                            gc.clip_rect[0] = c.clip_rect.x; gc.clip_rect[1] = c.clip_rect.y;
                            gc.clip_rect[2] = c.clip_rect.w; gc.clip_rect[3] = c.clip_rect.h;
                            gc.uv_rect[0]   = c.uv_rect.x; gc.uv_rect[1] = c.uv_rect.y;
                            gc.uv_rect[2]   = c.uv_rect.w; gc.uv_rect[3] = c.uv_rect.h;
                            gc.sdf_px_range = c.sdf_px_range;
                            gc.extra[0]     = static_cast<float>(uiAtlas.width());
                            gc.extra[1]     = static_cast<float>(uiAtlas.height());
                            outCmds.push_back(gc);
                        }
                    });
                }
                AeFrameRecorderV3 v3tbl = frec.make_v3_table();
                const int brc = invokeBuildFrame(alpha, &v3tbl, &frec);
                if (brc != AE_V3_OK) {
                    throw std::runtime_error("BUILD_FRAME_FAILED: build_frame() returned rc=" + std::to_string(brc));
                }

                ae::gfx::T1FrameStats fstats{};
                const bool ok = renderer.render_frame(frec, false, swapchainActive, fstats, nullptr, nullptr);
                lastLedger = fstats.ledger;
                if (!ok) {
                    if (fstats.ledger.has_drops()) {
                        throw std::runtime_error(
                            std::string("SUBMISSION_LEDGER_DROPPED: Strict submission rejected frame with ") +
                            std::to_string(fstats.ledger.total_dropped()) + " dropped item(s); first_error=" +
                            ae::gfx::submission_drop_reason_name(fstats.ledger.first_error.reason));
                    }
                    throw std::runtime_error("RENDER_FRAME_FAILED: T1Renderer::render_frame() returned false");
                }
                ++framesRendered;
                if (swapchainActive) ++framesPresented;
                if (captureFinalHash) {
                    frameBridge.reset(renderW, renderH, dpiScale, nullptr);
                    AeFrameRecorderV3 uiTbl = frameBridge.makeV3Recorder();
                    const int urc = invokeBuildFrame(alpha, &uiTbl, &frameBridge);
                    if (urc != AE_V3_OK) {
                        throw std::runtime_error("BUILD_FRAME_FAILED: build_frame() returned rc=" + std::to_string(urc));
                    }
                    CanonicalBuildFrameHasher h;
                    AeFrameRecorderV3 hTbl = h.table();
                    const int hrc = invokeBuildFrame(alpha, &hTbl, &h);
                    if (hrc != AE_V3_OK) {
                        throw std::runtime_error("BUILD_FRAME_FAILED: build_frame() returned rc=" + std::to_string(hrc));
                    }
                    finalFrameSha256 = h.hex();
                }
#endif
                return;
            }

            (void)tick;
            frameBridge.reset(renderW, renderH, dpiScale, nullptr);
            AeFrameRecorderV3 v3rec = frameBridge.makeV3Recorder();
            const int brc = invokeBuildFrame(alpha, &v3rec, &frameBridge);
            if (brc != AE_V3_OK) {
                throw std::runtime_error("BUILD_FRAME_FAILED: build_frame() returned rc=" + std::to_string(brc));
            }
            ++framesRendered;
            if (captureFinalHash) {
                CanonicalBuildFrameHasher h;
                AeFrameRecorderV3 hTbl = h.table();
                const int hrc = invokeBuildFrame(alpha, &hTbl, &h);
                if (hrc != AE_V3_OK) {
                    throw std::runtime_error("BUILD_FRAME_FAILED: build_frame() returned rc=" + std::to_string(hrc));
                }
                finalFrameSha256 = h.hex();
            }
        }

        void appendReportFields(Json& rep) const {
            rep["asset_binding"]    = assetBinding;
            if (hasManifestData && !manifestSha256.empty()) {
                rep["manifest_sha256"] = manifestSha256;
            }
            rep["render_source"]    = renderSource;
            rep["gpu_available"]    = gpuHardware;
            rep["frames_rendered"]  = static_cast<int64_t>(framesRendered);
            rep["frames_presented"] = static_cast<int64_t>(framesPresented);
            rep["frame_2d_rects"]   = static_cast<int64_t>(frameBridge.frame().rects_2d.size());
            rep["frame_2d_texts"]   = static_cast<int64_t>(frameBridge.frame().texts_2d.size());
            if (!finalFrameSha256.empty()) {
                rep["final_frame_sha256"] = finalFrameSha256;
            }
#if defined(AE_CLI_HAS_GFX_INSPECT)
            if (gpuActive || !gpuDeviceName.empty()) {
                rep["gpu_device_name"]     = gpuDeviceName;
                rep["gpu_device_type"]     = gpuDeviceType;
                rep["submission_ledger"]   = ae::verify::submissionLedgerToJson(lastLedger);
                rep["validation_errors"]   = static_cast<int64_t>(gpuActive ? vkDev.validation_error_count() : validationErrors);
                rep["validation_warnings"] = static_cast<int64_t>(gpuActive ? vkDev.validation_warning_count() : validationWarnings);
            }
#endif
        }
    };

    PlayRenderSink renderSink;
    renderSink.renderW  = static_cast<uint32_t>(std::max(1, pxW));
    renderSink.renderH  = static_cast<uint32_t>(std::max(1, pxH));
    renderSink.dpiScale = dpi;

    auto collectInitialTexts = [&](auto&& buildInitial) -> std::vector<std::string> {
        ae::ui::UiFrameRecorderBridge probe;
        probe.reset(renderSink.renderW, renderSink.renderH, dpi, nullptr);
        AeFrameRecorderV3 rec = probe.makeV3Recorder();
        buildInitial(1.0, &rec, &probe);
        std::vector<std::string> out;
        for (const auto& t : probe.frame().texts_2d) {
            if (!t.utf8.empty()) out.push_back(t.utf8);
        }
        return out;
    };

    ae::audio::TickAudioPipeline audioPipe(seed, 16384u, false);

    if (!replayPath.empty() && !resumeSavePath.empty()) {
        // Explicit ATOMIC SAVE + WAL REPLAY mode (LSS2 baseline snapshot + .aei3 WAL tape tail).
        ae::session::SaveWalReplayOptions walOpts{};
        const auto wres = ae::session::replaySaveWithWalFilesV3(
            plugin, resumeSavePath, replayPath, cfgBytes, dpBytes, walOpts, nullptr);
        if (!wres.ok) {
            return emitPlayError(wres.error_code.empty() ? "WAL_REPLAY_FAILED" : wres.error_code,
                                 wres.message, 1);
        }
        if (!saveOutPath.empty()) {
            wres.final_save.write(saveOutPath);
        }
        Json rep = Json::object();
        rep["protocol"]               = "reify-play/v1";
        rep["status"]                 = "ok";
        rep["mode"]                   = "save_wal_replay";
        rep["input_source"]           = "save_plus_wal_tape";
        rep["window_mode"]            = headless ? "headless_dummy" : "os_window";
        rep["visual_quality"]         = "not_measured";
        rep["game_id"]                = plugin->gameId();
        rep["resume_save_path"]       = resumeSavePath;
        rep["replay_path"]            = replayPath;
        if (!saveOutPath.empty()) rep["save_out_path"] = saveOutPath;
        rep["migrated"]               = wres.migrated;
        rep["from_schema_version"]    = static_cast<int64_t>(wres.from_schema_version);
        rep["to_schema_version"]      = static_cast<int64_t>(wres.to_schema_version);
        rep["base_tick"]              = static_cast<int64_t>(wres.base_tick);
        rep["replayed_ticks"]         = static_cast<int64_t>(wres.replayed_ticks);
        rep["ticks_committed"]        = static_cast<int64_t>(wres.replayed_ticks);
        rep["advanced_ticks"]         = static_cast<int64_t>(wres.replayed_ticks);
        rep["final_tick"]             = static_cast<int64_t>(wres.final_tick);
        rep["paused"]                 = wres.paused;
        rep["final_state_hash_64"]    = hexU64(wres.final_state_hash);
        rep["state_chain_sha256"]     = wres.state_chain_sha256;
        rep["command_results_sha256"] = wres.command_results_sha256;
        rep["audio_events_sha256"]    = wres.audio_events_sha256;
        rep["reference_pcm_sha256"]   = wres.reference_pcm_sha256;
        rep["command_accepted"]       = static_cast<int64_t>(wres.accepted_commands);
        rep["command_rejected"]       = static_cast<int64_t>(wres.rejected_commands);
        std::cout << rep.dump(2) << "\n";
        return 0;
    }

    if (!replayPath.empty()) {
        // Explicit REPLAY mode (distinct from realtime and from `reify run --mode bot`).
        ae::session::TapeV3 tape = ae::session::TapeV3::read(replayPath);
        ae::core::CanonicalTapeViewV3 view{};
        view.header        = tape.header;
        view.events        = tape.events.empty() ? nullptr : tape.events.data();
        view.event_count   = tape.events.size();
        view.payload_bytes = tape.payload_bytes.empty() ? nullptr : tape.payload_bytes.data();
        view.payload_size  = tape.payload_bytes.size();
        view.is_legacy_v1  = false;

        ae::core::CanonicalStepperOptionsV3 copts{};
        copts.has_tick_limit      = args.has("--ticks");
        copts.tick_limit          = static_cast<uint32_t>(std::min<uint64_t>(maxTicks, std::numeric_limits<uint32_t>::max()));
        copts.extract_step_events = true;
        copts.synth_audio         = true;
        copts.validate_header     = true;

        ae::core::CanonicalTapeStepperV3 cstep;
        const auto ierr = cstep.init(
            plugin->api(), plugin->spec(), view,
            cfgBytes.empty() ? nullptr : cfgBytes.data(), cfgBytes.size(),
            dpBytes.empty() ? nullptr : dpBytes.data(), dpBytes.size(),
            copts);
        if (!ierr.ok) {
            return emitPlayError(ierr.code, ierr.message, 2);
        }

        const auto initTexts = collectInitialTexts([&](double alpha, const AeFrameRecorderV3* rec, void* ctx) {
            if (plugin->api()->build_frame) {
                const int brc = plugin->api()->build_frame(cstep.state(), cstep.prevState(), alpha, rec, ctx);
                if (brc != AE_V3_OK) {
                    throw std::runtime_error("BUILD_FRAME_FAILED: build_frame() returned rc=" + std::to_string(brc));
                }
            }
        });
        std::string gErrCode, gErrMsg;
        if (!renderSink.initGpuIfRequested(hasManifest, manifestLoad, forceNoGpu, headless, wantVal,
                                           tierStr, shaderArg, fontArg, maxInstArg, argv0, window,
                                           initTexts, gErrCode, gErrMsg)) {
            return emitPlayError(gErrCode, gErrMsg, 1, "MANIFEST_ERROR");
        }

        audioPipe.reset(tape.header.seed, false);
        ae::audio::FakeSound fakeDev(0.0, false);
        std::string why;
        const bool ringOpened = fakeDev.open([](void* ctx, float* out, int frames) {
            static_cast<ae::audio::AudioRingBuffer*>(ctx)->pullFrames(out, static_cast<uint32_t>(frames));
        }, &audioPipe.ring(), 256, 2, why);

        const uint32_t plannedTicks = cstep.plannedTicks();
        uint64_t ticksRun = 0u;
        for (uint32_t t = 0u; t < plannedTicks; ++t) {
            ae::core::CanonicalStepOutputV3 step{};
            const auto serr = cstep.stepNextTick(step);
            if (!serr.ok) {
                fakeDev.close();
                return emitPlayError(serr.code, serr.message, 2);
            }
            if (!step.advanced) break;
            ++ticksRun;
            for (const auto& aev : step.audio_events) {
                audioPipe.submitCueEvent(aev, tape.header.seed, 0.7f);
            }
            const uint32_t blocks = audioPipe.advanceTick();
            if (ringOpened) {
                fakeDev.pumpDirect(static_cast<int>(blocks * ae::audio::kDeviceBlockFrames));
            }
            renderSink.renderFrame([&](double alpha, const AeFrameRecorderV3* rec, void* ctx) -> int {
                return plugin->api()->build_frame
                    ? plugin->api()->build_frame(cstep.state(), cstep.prevState(), alpha, rec, ctx)
                    : AE_V3_OK;
            }, 1.0, step.summary.tick, false);
        }
        ae::core::CanonicalTrailingOutputV3 trailing{};
        const auto terr = cstep.applyTrailingBoundary(&trailing);
        if (!terr.ok) {
            fakeDev.close();
            return emitPlayError(terr.code, terr.message, 2);
        }
        fakeDev.close();

        // Capture final frame hash & UI draw counts at the exact final committed state
        if (renderSink.framesRendered == 0u) {
            renderSink.renderFrame([&](double alpha, const AeFrameRecorderV3* rec, void* ctx) -> int {
                return plugin->api()->build_frame
                    ? plugin->api()->build_frame(cstep.state(), cstep.prevState(), alpha, rec, ctx)
                    : AE_V3_OK;
            }, 1.0, ticksRun, true);
        } else {
            renderSink.frameBridge.reset(renderSink.renderW, renderSink.renderH, dpi, nullptr);
            AeFrameRecorderV3 uiTbl = renderSink.frameBridge.makeV3Recorder();
            if (plugin->api()->build_frame) {
                const int urc = plugin->api()->build_frame(cstep.state(), cstep.prevState(), 1.0, &uiTbl, &renderSink.frameBridge);
                if (urc != AE_V3_OK) {
                    throw std::runtime_error("BUILD_FRAME_FAILED: build_frame() returned rc=" + std::to_string(urc));
                }
            }
            renderSink.finalFrameSha256 = computeCanonicalBuildFrameSha256(
                plugin->api(), cstep.state(), cstep.prevState(), 1.0);
        }

        const ae::core::CanonicalTapeResultV3 cr = cstep.finishResult();
        if (!saveOutPath.empty()) {
            uint32_t saveSz = 0u;
            const int qrc = plugin->api()->save_state(cstep.state(), nullptr, 0u, &saveSz);
            if ((qrc != AE_V3_OK && qrc != AE_V3_ERR_BUFFER_TOO_SMALL) || saveSz == 0u) {
                return emitPlayError("SAVE_STATE_FAILED", "replay save_state() size query failed", 2);
            }
            std::vector<uint8_t> savePayload(saveSz);
            uint32_t outSz = 0u;
            const int src = plugin->api()->save_state(cstep.state(), savePayload.data(), saveSz, &outSz);
            if (src != AE_V3_OK || outSz > saveSz) {
                return emitPlayError("SAVE_STATE_FAILED", "replay save_state() failed", 2);
            }
            savePayload.resize(outSz);
            ae::session::SaveV3 outSave{};
            outSave.game_identity     = plugin->gameId();
            outSave.schema_version    = plugin->spec().state_schema_version;
            outSave.seed              = tape.header.seed;
            outSave.tick              = cr.ticks_executed;
            outSave.state_hash_64     = cr.final_state_hash;
            outSave.config_xxh3_64    = cr.config_hash;
            outSave.data_pack_xxh3_64 = cr.data_pack_hash;
            outSave.payload           = std::move(savePayload);
            outSave.write(saveOutPath);
        }
        renderSink.shutdown();

        Json rep = Json::object();
        rep["protocol"]               = "reify-play/v1";
        rep["mode"]                   = "replay";
        rep["input_source"]           = "recorded_tape_aei3";
        rep["window_mode"]            = headless ? "headless_dummy" : "os_window";
        rep["audio_backend"]          = ringOpened ? "headless_ring" : "none";
        rep["audio_device_mode"]      = ringOpened ? "headless_ring" : "none";
        rep["audio_frames_queued"]    = static_cast<int64_t>(audioPipe.ring().producedFrames());
        rep["audio_frames_consumed"]  = static_cast<int64_t>(audioPipe.ring().consumedFrames());
        rep["visual_quality"]         = "not_measured";
        rep["game_id"]                = plugin->gameId();
        rep["replay_path"]            = replayPath;
        if (!saveOutPath.empty()) rep["save_out_path"] = saveOutPath;
        rep["ticks_committed"]        = static_cast<int64_t>(cr.ticks_executed);
        rep["advanced_ticks"]         = static_cast<int64_t>(cr.ticks_executed);
        rep["paused"]                 = cr.paused;
        rep["amended_frames"]         = static_cast<int64_t>(0);
        rep["final_state_hash_64"]    = hexU64(cr.final_state_hash);
        rep["state_chain_sha256"]     = cr.state_chain_sha256;
        rep["command_results_sha256"] = cr.command_results_sha256;
        rep["audio_events_sha256"]    = cr.audio_events_sha256;
        rep["reference_pcm_sha256"]   = cr.reference_pcm_sha256;
        rep["command_accepted"]       = static_cast<int64_t>(cr.accepted_commands);
        rep["command_rejected"]       = static_cast<int64_t>(cr.rejected_commands);
        renderSink.appendReportFields(rep);
        rep["audio_blocks_rendered"]  = static_cast<int64_t>(audioPipe.totalBlocks());
        rep["audio_samples_rendered"] = static_cast<int64_t>(audioPipe.totalSamplesProduced());
        rep["audio_underruns"]        = static_cast<int64_t>(audioPipe.ring().underrunCount());
        rep["audio_clips"]            = static_cast<int64_t>(audioPipe.clippedSamples());
        rep["audio_ring_pcm_sha256"]  = audioPipe.referencePcmSha256();
        std::cout << rep.dump(2) << "\n";
        return 0;
    }

    // Unified ActionMap shared by BOTH realtime loop and deterministic injected loop (zero implicit action 1!).
    ae::platform::AeActionMap actionMap;
    actionMap.bindButton({"A",           1u, 0u, {-1, 0, 0, 0}, {0, 0, 0, 0}, false, false});
    actionMap.bindButton({"D",           2u, 0u, { 1, 0, 0, 0}, {0, 0, 0, 0}, false, false});
    actionMap.bindButton({"W",           1u, 0u, { 0, 1, 0, 0}, {0, 0, 0, 0}, false, false});
    actionMap.bindButton({"S",           2u, 0u, { 0,-1, 0, 0}, {0, 0, 0, 0}, false, false});
    actionMap.bindButton({"Left",        1u, 0u, {-1, 0, 0, 0}, {0, 0, 0, 0}, false, false});
    actionMap.bindButton({"Right",       2u, 0u, { 1, 0, 0, 0}, {0, 0, 0, 0}, false, false});
    actionMap.bindButton({"Up",          1u, 0u, { 0, 1, 0, 0}, {0, 0, 0, 0}, false, false});
    actionMap.bindButton({"Down",        2u, 0u, { 0,-1, 0, 0}, {0, 0, 0, 0}, false, false});
    actionMap.bindButton({"Space",       1u, 0u, { 1, 0, 0, 0}, {0, 0, 0, 0}, false, false});
    actionMap.bindButton({"Enter",       3u, 0u, { 3, 0, 0, 0}, {0, 0, 0, 0}, false, false});
    actionMap.bindButton({"E",           4u, 0u, { 1, 0, 0, 0}, {0, 0, 0, 0}, false, false});
    actionMap.bindButton({"Q",           6u, 0u, { 1, 0, 0, 0}, {0, 0, 0, 0}, false, false});
    actionMap.bindButton({"1",           1u, 0u, { 1, 0, 0, 0}, {0, 0, 0, 0}, false, false});
    actionMap.bindButton({"2",           2u, 0u, { 2, 0, 0, 0}, {0, 0, 0, 0}, false, false});
    actionMap.bindButton({"3",           3u, 0u, { 3, 0, 0, 0}, {0, 0, 0, 0}, false, false});
    actionMap.bindButton({"MouseLeft",   10u, 1u, {1, 0, 0, 0}, {0, 0, 0, 0}, true, false});
    actionMap.bindButton({"MouseRight",  11u, 1u, {2, 0, 0, 0}, {0, 0, 0, 0}, true, false});
    actionMap.bindButton({"MouseMiddle", 12u, 1u, {3, 0, 0, 0}, {0, 0, 0, 0}, true, false});
    actionMap.bindTextCommit(5u, 0u);
    actionMap.bindPointerMotion(13u, 1u);

    // Deterministic exact-tick injected path (`--inject-key` / `--inject-mouse` / `--inject-cmd`):
    // Routes window inputs through the EXACT same Window::next -> AeActionMap::translate path as realtime,
    // renders EVERY committed frame via PlayRenderSink, and seals .aei3 for 0-bit replay parity.
    if (hasAnyInjection) {
        const uint64_t totalTicks = (maxTicks > 0u) ? maxTicks : 30ULL;
        const bool     isPaused   = (speed.speed_num == 0u);
        ae::session::SaveV3 loadedInjSave;
        bool hasLoadedInjSave = false;
        if (!resumeSavePath.empty()) {
            loadedInjSave = ae::session::SaveV3::read(resumeSavePath);
            hasLoadedInjSave = true;
        }
        const uint64_t effectiveSeed = hasLoadedInjSave ? loadedInjSave.seed : seed;
        ae::session::StepperV3 stepper(plugin, effectiveSeed, cfgBytes, dpBytes,
                                       hasLoadedInjSave ? &loadedInjSave : nullptr);

        const auto initTexts = collectInitialTexts([&](double alpha, const AeFrameRecorderV3* rec, void* ctx) {
            stepper.buildFrame(alpha, rec, ctx);
        });
        std::string gErrCode, gErrMsg;
        if (!renderSink.initGpuIfRequested(hasManifest, manifestLoad, forceNoGpu, headless, wantVal,
                                           tierStr, shaderArg, fontArg, maxInstArg, argv0, window,
                                           initTexts, gErrCode, gErrMsg)) {
            return emitPlayError(gErrCode, gErrMsg, 1, "MANIFEST_ERROR");
        }

        ae::audio::FakeSound fakeDev(0.0, false);
        std::string audioWhy;
        const bool ringOpened = fakeDev.open([](void* ctx, float* out, int frames) {
            static_cast<ae::audio::AudioRingBuffer*>(ctx)->pullFrames(out, static_cast<uint32_t>(frames));
        }, &audioPipe.ring(), 256, 2, audioWhy);

        Sha256 stateChain, cmdResultsChain, audioEventsChain, refPcmChain;
        uint64_t finalStateHash   = stepper.lastCommitted().state_hash_64;
        uint64_t acceptedCommands = 0ULL;
        uint64_t rejectedCommands = 0ULL;
        uint32_t nextCmdId        = 1u;
        uint64_t ticksCommitted   = 0ULL;
        std::vector<AeInputEventV3> tapeEvents;
        std::vector<uint8_t>        tapePayload;
        Json injectedLog = Json::array();

        auto collectTickInjections = [&](uint64_t t,
                                         std::vector<AeInputEventV3>& tickEvs,
                                         std::vector<uint8_t>& tickPl) {
            // Drain any unrelated pre-existing window events before synthetic injection so key overrides
            // apply strictly to the injected synthetic event (A141).
            {
                ae::platform::Happen pre{};
                while (window.next(pre)) {
                    actionMap.translate(pre, t, nextCmdId, tickEvs, tickPl);
                }
            }
            for (const auto& ks : injectedKeys) {
                if (ks.tick != t) continue;
                if (ks.is_mouse) {
                    const float cx = static_cast<float>(ptW) * 0.5f;
                    const float cy = static_cast<float>(ptH) * 0.5f;
                    if (!window.injectMouseButton(ks.key, true, cx, cy) ||
                        !window.injectMouseButton(ks.key, false, cx, cy)) {
                        throw std::runtime_error("INVALID_INJECT_KEY: Unknown mouse button token or release failed: " + ks.key);
                    }
                } else {
                    if (!window.injectKey(ks.key, true) ||
                        !window.injectKey(ks.key, false)) {
                        throw std::runtime_error("INVALID_INJECT_KEY: Unknown --inject-key button name or release failed: " + ks.key);
                    }
                }

                const size_t beforeKey = tickEvs.size();
                ae::platform::Happen h{};
                while (window.next(h)) {
                    const size_t beforeEv = tickEvs.size();
                    actionMap.translate(h, t, nextCmdId, tickEvs, tickPl);
                    if (ks.has_action_override && tickEvs.size() > beforeEv) {
                        for (size_t k = beforeEv; k < tickEvs.size(); ++k) {
                            tickEvs[k].action = ks.action_override;
                        }
                    }
                }
                if (ks.has_action_override && tickEvs.size() == beforeKey) {
                    throw std::runtime_error(
                        "UNMAPPED_KEY_OVERRIDE: Key '" + ks.key +
                        "' is not bound in ActionMap; use --inject-cmd for direct action commands");
                }
                Json item = Json::object();
                item["tick"]   = static_cast<int64_t>(t);
                item["kind"]   = ks.is_mouse ? "mouse_key" : "key";
                item["key"]    = ks.key;
                item["mapped"] = (tickEvs.size() > beforeKey);
                if (tickEvs.size() > beforeKey) {
                    item["action"]     = static_cast<int64_t>(tickEvs[beforeKey].action);
                    item["command_id"] = static_cast<int64_t>(tickEvs[beforeKey].command_id);
                }
                injectedLog.push(item);
            }

            for (const auto& ms : injectedMice) {
                if (ms.tick != t) continue;
                if (ms.action == "move") {
                    if (!window.injectMouseMotion(ms.x, ms.y)) {
                        throw std::runtime_error("INVALID_INJECT_MOUSE: injectMouseMotion failed");
                    }
                } else if (ms.action == "down") {
                    if (!window.injectMouseButton(ms.button, true, ms.x, ms.y)) {
                        throw std::runtime_error("INVALID_INJECT_MOUSE: injectMouseButton(down) failed for " + ms.button);
                    }
                } else if (ms.action == "up") {
                    if (!window.injectMouseButton(ms.button, false, ms.x, ms.y)) {
                        throw std::runtime_error("INVALID_INJECT_MOUSE: injectMouseButton(up) failed for " + ms.button);
                    }
                } else {
                    if (!window.injectMouseButton(ms.button, true, ms.x, ms.y) ||
                        !window.injectMouseButton(ms.button, false, ms.x, ms.y)) {
                        throw std::runtime_error("INVALID_INJECT_MOUSE: injectMouseButton(click) failed for " + ms.button);
                    }
                }

                const size_t beforeMouse = tickEvs.size();
                ae::platform::Happen h{};
                while (window.next(h)) {
                    actionMap.translate(h, t, nextCmdId, tickEvs, tickPl);
                }
                Json item = Json::object();
                item["tick"]   = static_cast<int64_t>(t);
                item["kind"]   = "mouse";
                item["button"] = ms.button;
                item["action"] = ms.action;
                item["x"]      = static_cast<double>(ms.x);
                item["y"]      = static_cast<double>(ms.y);
                item["events_emitted"] = static_cast<int64_t>(tickEvs.size() - beforeMouse);
                injectedLog.push(item);
            }

            for (const auto& cs : injectedCmds) {
                if (cs.tick != t) continue;
                AeInputEventV3 ev{};
                ev.tick       = t;
                ev.source     = 0u;
                ev.command_id = nextCmdId++;
                ev.action     = cs.action;
                ev.flags      = cs.payload.empty() ? 1u : 4u;
                for (int i = 0; i < 4; ++i) ev.v[i] = cs.v[i];
                if (!cs.payload.empty()) {
                    ev.payload_offset = static_cast<uint32_t>(tickPl.size());
                    ev.payload_len    = static_cast<uint32_t>(cs.payload.size());
                    tickPl.insert(tickPl.end(), cs.payload.begin(), cs.payload.end());
                }
                tickEvs.push_back(ev);

                Json item = Json::object();
                item["tick"]          = static_cast<int64_t>(t);
                item["kind"]          = "cmd";
                item["action"]        = static_cast<int64_t>(cs.action);
                item["command_id"]    = static_cast<int64_t>(ev.command_id);
                item["payload_bytes"] = static_cast<int64_t>(cs.payload.size());
                injectedLog.push(item);
            }
        };

        if (isPaused) {
            // 0/1 PAUSED with injected inputs: apply tick-0 paused commands without advancing ticks.
            std::vector<AeInputEventV3> tickEvs;
            std::vector<uint8_t>        tickPl;
            collectTickInjections(0u, tickEvs, tickPl);
            for (const auto& ev : tickEvs) {
                AeInputEventV3 pev = ev;
                pev.tick  = 0u;
                pev.flags |= ae::session::kFlagWhilePaused;
                const uint8_t* plPtr = (ev.payload_len > 0u && ev.payload_offset + ev.payload_len <= tickPl.size())
                    ? (tickPl.data() + ev.payload_offset) : nullptr;
                AeCommandResultV3 cr{};
                if (stepper.applyPausedCommand(pev, plPtr, ev.payload_len, cr)) {
                    cmdResultsChain.update(&cr, sizeof(cr));
                    if (cr.status == AE_CMD_ACCEPTED) ++acceptedCommands;
                    else ++rejectedCommands;
                }
                if (plPtr && ev.payload_len > 0u) {
                    pev.payload_offset = static_cast<uint32_t>(tapePayload.size());
                    pev.payload_len    = ev.payload_len;
                    tapePayload.insert(tapePayload.end(), plPtr, plPtr + ev.payload_len);
                } else {
                    pev.payload_offset = 0u;
                    pev.payload_len    = 0u;
                }
                tapeEvents.push_back(pev);
            }
            finalStateHash = stepper.lastCommitted().state_hash_64;
            renderSink.renderFrame([&](double alpha, const AeFrameRecorderV3* rec, void* ctx) -> int {
                stepper.buildFrame(alpha, rec, ctx);
                return AE_V3_OK;
            }, 1.0, 0u, true);
        } else {
            for (uint64_t t = 0u; t < totalTicks; ++t) {
                std::vector<AeInputEventV3> tickEvs;
                std::vector<uint8_t>        tickPl;
                collectTickInjections(t, tickEvs, tickPl);

                stepper.begin(tickEvs, tickPl, speed);
                ae::session::CommittedStepV3 cs = stepper.commit();
                ++ticksCommitted;

                for (const auto& ev : cs.events) {
                    AeInputEventV3 te = ev;
                    te.tick = cs.tick;
                    if (ev.payload_len > 0u && ev.payload_offset + ev.payload_len <= cs.payload.size()) {
                        te.payload_offset = static_cast<uint32_t>(tapePayload.size());
                        tapePayload.insert(tapePayload.end(),
                                           cs.payload.begin() + ev.payload_offset,
                                           cs.payload.begin() + ev.payload_offset + ev.payload_len);
                    } else {
                        te.payload_offset = 0u;
                        te.payload_len    = 0u;
                    }
                    tapeEvents.push_back(te);
                }

                stateChain.update(&cs.summary, sizeof(cs.summary));
                finalStateHash = cs.summary.state_hash_64;
                for (const auto& cr : cs.commandResults) {
                    cmdResultsChain.update(&cr, sizeof(cr));
                    if (cr.status == AE_CMD_ACCEPTED) ++acceptedCommands;
                    else ++rejectedCommands;
                }
                if (!cs.audioEvents.empty()) {
                    audioEventsChain.update(cs.audioEvents.data(), cs.audioEvents.size() * sizeof(AeAudioEventV3));
                    for (const auto& aev : cs.audioEvents) {
                        audioPipe.submitCueEvent(aev, effectiveSeed, 0.7f);
                    }
                }
                if (!cs.audioPcm.empty()) {
                    refPcmChain.update(cs.audioPcm.data(), cs.audioPcm.size() * sizeof(float));
                }
                const uint32_t blocks = audioPipe.advanceTick();
                if (ringOpened) {
                    fakeDev.pumpDirect(static_cast<int>(blocks * ae::audio::kDeviceBlockFrames));
                }

                const bool isLast = (t + 1u == totalTicks);
                renderSink.renderFrame([&](double alpha, const AeFrameRecorderV3* rec, void* ctx) -> int {
                    stepper.buildFrame(alpha, rec, ctx);
                    return AE_V3_OK;
                }, 1.0, cs.summary.tick, isLast);
            }
        }
        fakeDev.close();

        if (!recordPath.empty()) {
            ae::session::TapeV3 tape{};
            std::memcpy(tape.header.magic, AE_INPUT_TAPE_V3_MAGIC, 8);
            tape.header.version           = AE_INPUT_TAPE_V3_VERSION;
            tape.header.tick_hz           = plugin->tickHz();
            tape.header.seed              = effectiveSeed;
            tape.header.layout_hash       = ae_abi_v3_compute_layout_hash();
            tape.header.config_xxh3_64    = stepper.configHash();
            tape.header.data_pack_xxh3_64 = stepper.dataPackHash();
            tape.header.tick_count        = static_cast<uint32_t>(ticksCommitted);
            tape.header.event_count       = static_cast<uint32_t>(tapeEvents.size());
            tape.header.payload_bytes     = static_cast<uint32_t>(tapePayload.size());
            tape.header.speed_num         = speed.speed_num;
            tape.header.speed_den         = speed.speed_den;
            std::snprintf(tape.header.game_id, sizeof(tape.header.game_id), "%.*s",
                          static_cast<int>(sizeof(tape.header.game_id) - 1), plugin->spec().game_id);
            tape.events        = tapeEvents;
            tape.payload_bytes = tapePayload;
            tape.write(recordPath);
        }

        if (!saveOutPath.empty()) {
            stepper.save().write(saveOutPath);
        }

        renderSink.shutdown();

        auto scb = stateChain.finalBytes();
        auto crb = cmdResultsChain.finalBytes();
        auto aeb = audioEventsChain.finalBytes();
        auto rpb = refPcmChain.finalBytes();

        Json rep = Json::object();
        rep["protocol"]               = "reify-play/v1";
        rep["mode"]                   = headless ? "headless_realtime" : "realtime";
        rep["input_source"]           = "platform_window_injected";
        rep["window_mode"]            = headless ? "headless_dummy" : "os_window";
        rep["audio_backend"]          = ringOpened ? "headless_ring" : "none";
        rep["audio_device_mode"]      = ringOpened ? "headless_ring" : "none";
        rep["audio_frames_queued"]    = static_cast<int64_t>(audioPipe.ring().producedFrames());
        rep["audio_frames_consumed"]  = static_cast<int64_t>(audioPipe.ring().consumedFrames());
        rep["visual_quality"]         = "not_measured";
        rep["game_id"]                = plugin->gameId();
        if (!recordPath.empty()) rep["record_path"] = recordPath;
        rep["injected_keys"]          = injectedLog;
        rep["ticks_committed"]        = static_cast<int64_t>(ticksCommitted);
        rep["advanced_ticks"]         = static_cast<int64_t>(ticksCommitted);
        rep["paused"]                 = isPaused;
        rep["amended_frames"]         = static_cast<int64_t>(0);
        rep["final_state_hash_64"]    = hexU64(finalStateHash);
        rep["state_chain_sha256"]     = Sha256::toHex(scb.data());
        rep["command_results_sha256"] = Sha256::toHex(crb.data());
        rep["audio_events_sha256"]    = Sha256::toHex(aeb.data());
        rep["reference_pcm_sha256"]   = Sha256::toHex(rpb.data());
        rep["command_accepted"]       = static_cast<int64_t>(acceptedCommands);
        rep["command_rejected"]       = static_cast<int64_t>(rejectedCommands);
        renderSink.appendReportFields(rep);
        rep["audio_blocks_rendered"]  = static_cast<int64_t>(audioPipe.totalBlocks());
        rep["audio_samples_rendered"] = static_cast<int64_t>(audioPipe.totalSamplesProduced());
        rep["audio_underruns"]        = static_cast<int64_t>(audioPipe.ring().underrunCount());
        rep["audio_clips"]            = static_cast<int64_t>(audioPipe.clippedSamples());
        rep["audio_ring_pcm_sha256"]  = audioPipe.referencePcmSha256();
        std::cout << rep.dump(2) << "\n";
        return 0;
    }

    // Explicit REALTIME mode: Window input -> AeActionMap -> SessionV3 -> concurrent immutable snapshot buildFrame
    // -> per-frame PlayRenderSink (T1Renderer when --assets + GPU, else explicit CPU/UI) -> AudioRingBuffer/Speaker.
    ae::session::SaveV3 loadedResumeSave;
    bool hasLoadedResumeSave = false;
    if (!resumeSavePath.empty()) {
        loadedResumeSave = ae::session::SaveV3::read(resumeSavePath);
        hasLoadedResumeSave = true;
    }

    ae::session::SessionRequestV3 sreq;
    sreq.plugin        = plugin;
    sreq.seed          = hasLoadedResumeSave ? loadedResumeSave.seed : seed;
    sreq.configBytes   = cfgBytes;
    sreq.dataPackBytes = dpBytes;
    sreq.resumeSave    = hasLoadedResumeSave ? &loadedResumeSave : nullptr;
    sreq.recordDir     = outDir;
    sreq.lateMs        = lateMs;
    sreq.maxSteps      = maxTicks;
    sreq.initialSpeed  = speed;

    auto session = ae::session::SessionV3::open(std::move(sreq));

    const auto initTexts = collectInitialTexts([&](double alpha, const AeFrameRecorderV3* rec, void* ctx) {
        session->buildFrame(alpha, rec, ctx);
    });
    std::string gErrCode, gErrMsg;
    if (!renderSink.initGpuIfRequested(hasManifest, manifestLoad, forceNoGpu, headless, wantVal,
                                       tierStr, shaderArg, fontArg, maxInstArg, argv0, window,
                                       initTexts, gErrCode, gErrMsg)) {
        return emitPlayError(gErrCode, gErrMsg, 1, "MANIFEST_ERROR");
    }

    std::unique_ptr<ae::audio::FakeSound> fakeDev;
    std::unique_ptr<ae::audio::Speaker>   sysSpeaker;
    std::string audioBackend = "none";
    if (headless) {
        fakeDev = std::make_unique<ae::audio::FakeSound>(0.0, false);
        std::string audioWhy;
        if (fakeDev->open([](void* ctx, float* out, int frames) {
                static_cast<ae::audio::AudioRingBuffer*>(ctx)->pullFrames(out, static_cast<uint32_t>(frames));
            }, &audioPipe.ring(), 256, 2, audioWhy)) {
            audioBackend = "headless_ring";
        }
    } else {
        auto sysDev = ae::audio::systemSound();
        if (sysDev) {
            ae::audio::SpeakerRequest spReq{};
            spReq.frames  = 256;
            spReq.periods = 2;
            sysSpeaker = std::make_unique<ae::audio::Speaker>(audioPipe.ring(), std::move(sysDev), spReq);
            audioBackend = "system_speaker";
        }
    }

    const bool headlessPausedNoResume = (headless && speed.speed_num == 0u);
    uint64_t lastRenderedGen = 0u;

    if (headlessPausedNoResume) {
        // Bounded immediate deterministic exit for `--headless-window --speed 0/1` without resume event:
        // renders 1 frame from the initial committed snapshot and terminates immediately (no infinite wait!).
        uint64_t gen = 0u;
        renderSink.renderFrame([&](double alpha, const AeFrameRecorderV3* rec, void* ctx) -> int {
            session->buildFrame(alpha, rec, ctx, &gen);
            return AE_V3_OK;
        }, 1.0, 0u, true);
        lastRenderedGen = gen;
    } else {
        session->start();
        uint32_t nextCmdId = 1u;
        uint64_t lastAudioTick = 0;
        bool quitRequested = false;

        while (!quitRequested) {
            ae::platform::Happen h{};
            while (window.next(h)) {
                if (h.kind == ae::platform::Happen::Close) {
                    quitRequested = true;
                    break;
                }
                if (h.kind == ae::platform::Happen::Resized) {
                    pxW = h.pixelWidth;
                    pxH = h.pixelHeight;
                }
                std::vector<AeInputEventV3> evs;
                std::vector<uint8_t> pl;
                actionMap.translate(h, session->stats().ticksCommitted, nextCmdId, evs, pl);
                for (const auto& ev : evs) {
                    std::vector<uint8_t> slice;
                    if (ev.payload_len > 0u && ev.payload_offset + ev.payload_len <= pl.size()) {
                        slice.assign(pl.begin() + ev.payload_offset,
                                     pl.begin() + ev.payload_offset + ev.payload_len);
                    }
                    session->pushInput(ev, std::move(slice));
                }
            }

            const auto committedSteps = session->committed(lastAudioTick);
            for (const auto& cs : committedSteps) {
                for (const auto& aev : cs.audioEvents) {
                    audioPipe.submitCueEvent(aev, seed, 0.7f);
                }
                const uint32_t blocks = audioPipe.advanceTick();
                if (fakeDev) {
                    fakeDev->pumpDirect(static_cast<int>(blocks * ae::audio::kDeviceBlockFrames));
                }
                lastAudioTick = cs.tick + 1u;
            }

            // Per-frame live render from generation-tagged immutable committed snapshot pair
            const uint64_t curGen = session->committedSnapshotGeneration();
            if (curGen != lastRenderedGen || renderSink.framesRendered == 0u) {
                uint64_t renderedGen = 0u;
                renderSink.renderFrame([&](double alpha, const AeFrameRecorderV3* rec, void* ctx) -> int {
                    session->buildFrame(alpha, rec, ctx, &renderedGen);
                    return AE_V3_OK;
                }, 1.0, lastAudioTick, false);
                lastRenderedGen = renderedGen;
            }

            const auto ph = session->phase();
            if (ph == ae::session::Phase::Ended || ph == ae::session::Phase::Stopped || ph == ae::session::Phase::Failed) {
                break;
            }
            window.wait(1.0);
        }

        session->stop();
        // Drain any final committed steps into audio pipeline
        for (const auto& cs : session->committed(lastAudioTick)) {
            for (const auto& aev : cs.audioEvents) {
                audioPipe.submitCueEvent(aev, seed, 0.7f);
            }
            const uint32_t blocks = audioPipe.advanceTick();
            if (fakeDev) {
                fakeDev->pumpDirect(static_cast<int>(blocks * ae::audio::kDeviceBlockFrames));
            }
            lastAudioTick = cs.tick + 1u;
        }

        // Ensure final committed snapshot is rendered and hashed deterministically
        const uint64_t finalGen = session->committedSnapshotGeneration();
        if (finalGen != lastRenderedGen || renderSink.framesRendered == 0u) {
            uint64_t renderedGen = 0u;
            renderSink.renderFrame([&](double alpha, const AeFrameRecorderV3* rec, void* ctx) -> int {
                session->buildFrame(alpha, rec, ctx, &renderedGen);
                return AE_V3_OK;
            }, 1.0, lastAudioTick, true);
            lastRenderedGen = renderedGen;
        } else {
            renderSink.frameBridge.reset(renderSink.renderW, renderSink.renderH, dpi, nullptr);
            AeFrameRecorderV3 uiTbl = renderSink.frameBridge.makeV3Recorder();
            session->buildFrame(1.0, &uiTbl, &renderSink.frameBridge);
            CanonicalBuildFrameHasher h;
            AeFrameRecorderV3 hTbl = h.table();
            session->buildFrame(1.0, &hTbl, &h);
            renderSink.finalFrameSha256 = h.hex();
        }
    }

    if (fakeDev) fakeDev->close();
    if (sysSpeaker) {
        if (sysSpeaker->stats().opened == 0) {
            audioBackend = "none";
        }
        sysSpeaker.reset();
    }

    if (!recordPath.empty()) {
        session->writeTape(recordPath);
    }
    if (!saveOutPath.empty()) {
        session->save(saveOutPath);
    }

    const ae::session::SessionDigestV3 dig = session->digest();
    const bool finalPaused = headlessPausedNoResume || (session->currentSpeed().speed_num == 0u) ||
                             (session->phase() == ae::session::Phase::Paused);
    renderSink.shutdown();

    Json rep = Json::object();
    rep["protocol"]               = "reify-play/v1";
    rep["mode"]                   = headless ? "headless_realtime" : "realtime";
    rep["input_source"]           = "platform_window";
    rep["window_mode"]            = headless ? "headless_dummy" : "os_window";
    rep["audio_backend"]          = audioBackend;
    rep["audio_device_mode"]      = audioBackend;
    rep["audio_frames_queued"]    = static_cast<int64_t>(audioPipe.ring().producedFrames());
    rep["audio_frames_consumed"]  = static_cast<int64_t>(audioPipe.ring().consumedFrames());
    rep["visual_quality"]         = "not_measured";
    rep["game_id"]                = plugin->gameId();
    if (!recordPath.empty()) rep["record_path"] = recordPath;
    rep["ticks_committed"]        = static_cast<int64_t>(dig.ticksCommitted);
    rep["advanced_ticks"]         = static_cast<int64_t>(dig.ticksCommitted);
    rep["paused"]                 = finalPaused;
    rep["amended_frames"]         = static_cast<int64_t>(dig.amendedFrames);
    rep["final_state_hash_64"]    = hexU64(dig.finalStateHash);
    rep["state_chain_sha256"]     = dig.stateChainSha256;
    rep["command_results_sha256"] = dig.commandResultsSha256;
    rep["audio_events_sha256"]    = dig.audioEventsSha256;
    rep["reference_pcm_sha256"]   = dig.referencePcmSha256;
    rep["command_accepted"]       = static_cast<int64_t>(dig.acceptedCommands);
    rep["command_rejected"]       = static_cast<int64_t>(dig.rejectedCommands);
    renderSink.appendReportFields(rep);
    rep["audio_blocks_rendered"]  = static_cast<int64_t>(audioPipe.totalBlocks());
    rep["audio_samples_rendered"] = static_cast<int64_t>(audioPipe.totalSamplesProduced());
    rep["audio_underruns"]        = static_cast<int64_t>(audioPipe.ring().underrunCount());
    rep["audio_clips"]            = static_cast<int64_t>(audioPipe.clippedSamples());
    rep["audio_ring_pcm_sha256"]  = audioPipe.referencePcmSha256();
    if (session->phase() == ae::session::Phase::Failed) {
        rep["status"] = "error";
        rep["reason"] = Json::sanitizeUtf8(session->failureReason());
        std::cerr << "[reify play] error [SESSION_FAILED]: " << rep["reason"].asString() << "\n";
    }
    std::cout << rep.dump(2) << "\n";
    return (session->phase() == ae::session::Phase::Failed) ? 1 : 0;
    } catch (const ae::session::SessionError& se) {
        return emitPlayError(se.code.empty() ? "SESSION_ERROR" : se.code, se.what(), 2);
    } catch (const std::exception& exc) {
        const std::string reason = exc.what();
        std::string code = "PLAY_ERROR";
        const size_t colon = reason.find(':');
        if (colon != std::string::npos && colon > 0u && colon <= 48u) {
            bool allCode = true;
            for (size_t i = 0; i < colon; ++i) {
                const char c = reason[i];
                if (!((c >= 'A' && c <= 'Z') || (c >= '0' && c <= '9') || c == '_')) {
                    allCode = false;
                    break;
                }
            }
            if (allCode) code = reason.substr(0u, colon);
        }
        const int rc = (code == "SUBMISSION_LEDGER_DROPPED") ? 1 : 2;
        return emitPlayError(code, reason, rc);
    }
#endif
}

} // namespace

int main(int argc, char** argv) {
    if (argc < 2) {
        printUsage();
        return 2;
    }
    std::string sub = argv[1];
    if (sub == "--help" || sub == "-h") {
        printUsage();
        return 0;
    }
    if (sub == "--version" || sub == "-v" || sub == "version") {
        if (argc > 2) {
            Json err = Json::object();
            err["status"] = "error";
            err["subcommand"] = sub;
            err["reason"] = "Unexpected argument for " + sub + ": " + std::string(argv[2]);
            std::cout << err.dump() << "\n";
            return 2;
        }
        return cmdVersion();
    }

    if (sub == "--list-commands") {
        return ae::verify::printCliCommandsJson();
    }

    ArgMap args = ArgMap::parse(argc, argv, 2);
    if (!ae::verify::CliCommandRegistry::instance().find(sub) &&
        (args.has("--help") || args.has("-h"))) {
        printUsage();
        return 0;
    }

    try {
        {
            int reg_rc = 0;
            if (ae::verify::CliCommandRegistry::instance().try_dispatch(
                    {argc, argv, argv[0] ? argv[0] : "", sub}, reg_rc)) {
                return reg_rc;
            }
        }
        if (sub == "abi")      return cmdAbi(args);
        if (sub == "schema")   return cmdSchema(args);
        if (sub == "new-game") return cmdNewGame(args);
        if (sub == "build")    return cmdBuild(args, argv[0]);
        if (sub == "play")     return cmdPlay(args, argv[0]);
        if (sub == "plan")     return cmdPlan(args, argv[0]);
        if (sub == "run")      return cmdRun(args);
        if (sub == "fuzz")     return cmdFuzz(args);
        if (sub == "diff")     return cmdDiff(args);
        if (sub == "selfplay") return cmdSelfPlay(args);
        if (sub == "inspect")  return cmdInspect(args, argv[0]);
        if (sub == "gate")     return cmdGate(args);
        throw std::runtime_error("Unknown subcommand: " + sub);
    } catch (const std::exception& exc) {
        Json err = Json::object();
        err["status"] = "error";
        err["subcommand"] = sub;
        const std::string reason = Json::sanitizeUtf8(exc.what());
        err["reason"] = reason;
        const size_t colon = reason.find(':');
        if (colon != std::string::npos && colon > 0u && colon <= 48u) {
            bool all_code = true;
            for (size_t i = 0; i < colon; ++i) {
                const char c = reason[i];
                if (!((c >= 'A' && c <= 'Z') || (c >= '0' && c <= '9') || c == '_')) {
                    all_code = false;
                    break;
                }
            }
            if (all_code) err["error_code"] = reason.substr(0, colon);
        }
        std::cout << err.dump() << "\n";
        return 2;
    }
}
