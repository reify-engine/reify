// engine/modules/verify/src/cli/why_invisible.cpp
// Wave 3 C12: Self-registering `reify why-invisible` CLI command (`reify.why_missing/1`, domain="visual").

#include "ae/verify/why_invisible.hpp"
#include "ae/verify/cli_registry.hpp"
#include "ae/verify/scene_manifest.hpp"
#include "ae/verify/scene_manifest_gfx.hpp"
#include "ae/abi_v3.h"
#include "ae/core/canonical_timeline.hpp"
#include "ae/json.hpp"
#include "ae/plugin_loader.hpp"
#include "ae/verify.hpp"

#if defined(AE_CLI_HAS_GFX_INSPECT)
#include "ae/gfx/inspect_causal.hpp"
#include "ae/gfx/t1_renderer.hpp"
#include "ae/gfx/t1_rhi.hpp"
#include "ae/gfx/why_invisible.hpp"
#endif

#if defined(AE_CLI_HAS_RUNTIME)
#include "ae/ui/font_atlas.hpp"
#include "ae/ui/draw_cmd.hpp"
#include "ae/ui/utf8.hpp"
#endif

#include <algorithm>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iostream>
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
std::vector<uint8_t> readOptionalBytes(const std::string& path) {
    if (path.empty()) return {};
    std::ifstream f(path, std::ios::binary | std::ios::ate);
    if (!f) throw std::runtime_error("why-invisible: cannot open file: " + path);
    const std::streamsize sz = f.tellg();
    if (sz < 0) throw std::runtime_error("why-invisible: cannot stat file: " + path);
    std::vector<uint8_t> out(static_cast<size_t>(sz));
    f.seekg(0, std::ios::beg);
    if (sz > 0 && !f.read(reinterpret_cast<char*>(out.data()), sz)) {
        throw std::runtime_error("why-invisible: failed reading file: " + path);
    }
    return out;
}
#endif

uint64_t parseU64Arg(const std::string& s, const char* label) {
    if (s.empty()) throw std::runtime_error(std::string("Empty integer for ") + label);
    char* end = nullptr;
    const unsigned long long v = std::strtoull(s.c_str(), &end, 0);
    if (!end || *end != '\0') {
        throw std::runtime_error(std::string("Invalid integer for ") + label + ": " + s);
    }
    return static_cast<uint64_t>(v);
}

#if defined(AE_CLI_HAS_GFX_INSPECT)
fs::path resolveExePath(const std::string& argv0) {
    std::error_code ec;
#if defined(__linux__)
    char buf[4096];
    const ssize_t n = ::readlink("/proc/self/exe", buf, sizeof(buf) - 1);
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
    if (!explicitDir.empty() && fs::exists(fs::path(explicitDir) / "t1_raster.vert.spv", ec)) {
        return explicitDir;
    }
    if (const char* envDir = std::getenv("REIFY_SHADER_SPV_DIR");
        envDir && envDir[0] != '\0' && fs::exists(fs::path(envDir) / "t1_raster.vert.spv", ec)) {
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
        if (fs::exists(c / "t1_raster.vert.spv", ec)) {
            return fs::weakly_canonical(c, ec).string();
        }
    }
#ifdef AE_SHADER_SPV_DIR
    return std::string(AE_SHADER_SPV_DIR);
#else
    return explicitDir;
#endif
}
#endif // AE_CLI_HAS_GFX_INSPECT

int handleWhyInvisibleCommand(const CliCommandContext& ctx) {
    std::vector<std::string> args;
    for (int i = 2; i < ctx.argc; ++i) {
        if (ctx.argv && ctx.argv[i]) args.emplace_back(ctx.argv[i]);
    }
    WhyInvisibleCliOptions opts{};
    opts.argv0 = ctx.argv0;
    for (size_t i = 0u; i < args.size(); ++i) {
        const std::string& a = args[i];
        auto needVal = [&](const char* flag) -> std::string {
            if (i + 1u >= args.size()) {
                throw std::runtime_error(std::string("why-invisible: missing value for ") + flag);
            }
            return args[++i];
        };
        if (a == "--game")           opts.game_so        = needVal("--game");
        else if (a == "--target")    opts.target_spec    = needVal("--target");
        else if (a == "--entity")    opts.target_spec    = "entity:" + needVal("--entity");
        else if (a == "--draw")      opts.target_spec    = "draw:" + needVal("--draw");
        else if (a == "--ui")        opts.target_spec    = "ui:" + needVal("--ui");
        else if (a == "--assets")    opts.assets_path    = needVal("--assets");
        else if (a == "--tape")      opts.tape_path      = needVal("--tape");
        else if (a == "--config")    opts.config_path    = needVal("--config");
        else if (a == "--data-pack") opts.data_pack_path = needVal("--data-pack");
        else if (a == "--tier")      opts.tier           = needVal("--tier");
        else if (a == "--tick")    { opts.tick           = parseU64Arg(needVal("--tick"), "--tick"); opts.has_tick = true; }
        else if (a == "--seed")      opts.seed           = parseU64Arg(needVal("--seed"), "--seed");
        else if (a == "--width")     opts.width          = static_cast<uint32_t>(parseU64Arg(needVal("--width"), "--width"));
        else if (a == "--height")    opts.height         = static_cast<uint32_t>(parseU64Arg(needVal("--height"), "--height"));
        else if (a == "--max-instances") opts.max_instances = static_cast<uint32_t>(parseU64Arg(needVal("--max-instances"), "--max-instances"));
        else if (a == "--out")       opts.out_path       = needVal("--out");
        else if (a == "--shader-dir") opts.shader_dir    = needVal("--shader-dir");
        else if (a == "--font")      opts.font_path      = needVal("--font");
        else if (a == "--validate")  opts.validate       = true;
        else if (a == "-h" || a == "--help") {
            std::cout << "Usage: reify why-invisible --game <lib.so> --target <entity:ID|draw:IDX|ui:IDX> "
                         "[--assets <manifest.json>] [--tier T1|T2|T3] [--tick N] [--seed S] "
                         "[--tape <.aei3>] [--width W] [--height H] [--max-instances N] [--out <file.json>] [--validate]\n";
            return 0;
        } else {
            throw std::runtime_error("why-invisible: unknown argument: " + a);
        }
    }
    return runWhyInvisibleCli(opts);
}

const CliCommandRegistrar kRegWhyInvisible(
    "why-invisible",
    "2-stage reverse causal visual non-visibility tracker (reify.why_missing/1)",
    "reify why-invisible --game <lib.so> --target <entity:ID|draw:IDX|ui:IDX> [--assets <manifest.json>] [--tape <.aei3>] [--tier T1|T2|T3] [--tick N] [--out <file.json>]",
    handleWhyInvisibleCommand);

} // namespace

int runWhyInvisibleCli(const WhyInvisibleCliOptions& opts) {
#if !defined(AE_CLI_HAS_GFX_INSPECT)
    (void)opts;
    Json err = Json::object();
    err["schema"] = "reify.why_missing/1";
    err["domain"] = "visual";
    err["status"] = "error";
    err["reason"] = "GFX_INSPECT_UNAVAILABLE";
    std::cout << err.dump(2) << "\n";
    return 2;
#else
    if (opts.game_so.empty()) {
        throw std::runtime_error("why-invisible requires --game <plugin.so>");
    }
    if (opts.target_spec.empty()) {
        throw std::runtime_error("why-invisible requires --target <entity:ID|draw:IDX|ui:IDX>");
    }
    if (opts.tier != "T1" && opts.tier != "T2" && opts.tier != "T3") {
        throw std::runtime_error("why-invisible: invalid --tier (expected T1|T2|T3): " + opts.tier);
    }

    ae::gfx::WhyInvisibleTarget target{};
    if (!ae::gfx::parse_why_invisible_target(opts.target_spec, target)) {
        throw std::runtime_error("why-invisible: invalid target spec (expected entity:<id>|draw:<idx>|ui:<idx>): " + opts.target_spec);
    }

    const auto cfgBytes = readOptionalBytes(opts.config_path);
    const auto dpBytes  = readOptionalBytes(opts.data_pack_path);

    GamePlugin plugin;
    plugin.load(opts.game_so);
    const AeGameV3* api     = plugin.v3Api();
    const AeGameSpecV3& spc = plugin.v3Spec();
    const uint32_t renderW  = opts.width  ? opts.width  : (spc.render_width  ? spc.render_width  : 640u);
    const uint32_t renderH  = opts.height ? opts.height : (spc.render_height ? spc.render_height : 360u);

    AlignedStateBuffer stateBuf(plugin.stateBytes(), plugin.stateAlign());
    AlignedStateBuffer prevBuf(plugin.stateBytes(), plugin.stateAlign());
    AeStepSummaryV3 lastSum{};

    if (!opts.tape_path.empty()) {
        InputTapeV3Data tapeData;
        readAnyInputTape(opts.tape_path, tapeData);
        ae::core::CanonicalTapeViewV3 tv{};
        tv.header        = tapeData.header;
        tv.events        = tapeData.events.empty() ? nullptr : tapeData.events.data();
        tv.event_count   = tapeData.events.size();
        tv.payload_bytes = tapeData.payload_bytes.empty() ? nullptr : tapeData.payload_bytes.data();
        tv.payload_size  = tapeData.payload_bytes.size();
        tv.is_legacy_v1  = tapeData.is_legacy_v1;

        ae::core::CanonicalStepperOptionsV3 ro{};
        ro.header_opts.is_legacy_v1 = tapeData.is_legacy_v1;
        ro.header_opts.tape_label   = "why_invisible_tape";
        ro.has_tick_limit           = opts.has_tick;
        ro.tick_limit               = static_cast<uint32_t>(opts.tick);
        ro.external_state           = stateBuf.data();
        ro.external_prev_state      = prevBuf.data();

        ae::core::CanonicalTapeResultV3 cres{};
        const auto rerr = ae::core::runCanonicalTapeV3(
            api, spc, tv,
            cfgBytes.empty() ? nullptr : cfgBytes.data(), cfgBytes.size(),
            dpBytes.empty()  ? nullptr : dpBytes.data(),  dpBytes.size(),
            ro, cres);
        if (!rerr.ok) throw std::runtime_error(rerr.formatted());
        lastSum = cres.last_summary;
    } else {
        uint64_t cfgH = 0, dpH = 0;
        const int rc = plugin.createV3(
            opts.seed,
            cfgBytes.empty() ? nullptr : cfgBytes.data(), static_cast<uint32_t>(cfgBytes.size()),
            dpBytes.empty()  ? nullptr : dpBytes.data(),  static_cast<uint32_t>(dpBytes.size()),
            stateBuf.data(), &cfgH, &dpH);
        if (rc != AE_V3_OK) {
            throw std::runtime_error("why-invisible: create_v3 failed: " + plugin.formatLastError(rc, stateBuf.data()));
        }
        std::memcpy(prevBuf.data(), stateBuf.data(), plugin.stateBytes());
        AeHostSpeedV3 spd = ae_host_speed_v3_make(1u, 1u);
        std::vector<AeCommandResultV3> cmdRes;
        for (uint64_t t = 0u; t < opts.tick; ++t) {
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
                plugin.destroyV3(stateBuf.data());
                throw std::runtime_error("why-invisible: step_v3 failed at tick " + std::to_string(t));
            }
        }
    }

    // Extract simulation entities for ground-truth sim presence & position (independent of --tape or 3D submission)
    std::vector<ae::gfx::WhySimEntitySnapshot> simEntities;
    if (api->extract_entities) {
        AeEntityObsHeader hdr{};
        const uint32_t initCap = std::max<uint32_t>(1u, spc.max_entities ? spc.max_entities : 4096u);
        std::vector<AeEntityObsRecord> recs(initCap);
        int erc = api->extract_entities(stateBuf.data(), &hdr, recs.data(), static_cast<uint32_t>(recs.size()));
        if ((erc == AE_V3_ERR_BUFFER_TOO_SMALL || erc == AE_V3_ERR_TRUNCATION) &&
            hdr.entity_count > recs.size()) {
            constexpr uint32_t kMaxSupportedEntities = 16u * 1024u * 1024u;
            if (hdr.entity_count > kMaxSupportedEntities) {
                plugin.destroyV3(stateBuf.data());
                throw std::runtime_error("why-invisible: entity_count " + std::to_string(hdr.entity_count) +
                                         " exceeds supported observation limit");
            }
            recs.resize(hdr.entity_count);
            erc = api->extract_entities(stateBuf.data(), &hdr, recs.data(), static_cast<uint32_t>(recs.size()));
        }
        if (erc != AE_V3_OK) {
            plugin.destroyV3(stateBuf.data());
            throw std::runtime_error("why-invisible: extract_entities failed (rc=" +
                                     std::to_string(erc) + ", entity_count=" +
                                     std::to_string(hdr.entity_count) + ")");
        }
        if (hdr.entity_count > recs.size()) {
            plugin.destroyV3(stateBuf.data());
            throw std::runtime_error("why-invisible: extract_entities returned entity_count (" +
                                     std::to_string(hdr.entity_count) + ") > capacity (" +
                                     std::to_string(recs.size()) + ")");
        }
        simEntities.reserve(hdr.entity_count);
        for (uint32_t i = 0u; i < hdr.entity_count; ++i) {
            ae::gfx::WhySimEntitySnapshot s{};
            s.entity_id = recs[i].entity_id;
            s.pos[0]    = static_cast<float>(static_cast<double>(recs[i].pos_um[0]) * 1e-6);
            s.pos[1]    = static_cast<float>(static_cast<double>(recs[i].pos_um[1]) * 1e-6);
            s.pos[2]    = static_cast<float>(static_cast<double>(recs[i].pos_um[2]) * 1e-6);
            simEntities.push_back(s);
        }
    }

    std::vector<std::string> collectedTexts;
    ae::gfx::T1FrameRecorder probeRec;
    probeRec.reset(renderW, renderH);
    probeRec.set_text_expander([&collectedTexts](const AeFrame2DTextV3& desc, const char* utf8,
                                                 std::vector<ae::gfx::T1UiDrawCmdGpu>&) {
        if (utf8 && desc.text_byte_len > 0u) collectedTexts.emplace_back(utf8, desc.text_byte_len);
    });
    AeFrameRecorderV3 probeTbl = probeRec.make_v3_table();
    if (api->build_frame) {
        const int bfrc = api->build_frame(stateBuf.data(), prevBuf.data(), 1.0, &probeTbl, &probeRec);
        if (bfrc != AE_V3_OK) {
            plugin.destroyV3(stateBuf.data());
            throw std::runtime_error("why-invisible: probe build_frame() failed (rc=" +
                                     std::to_string(bfrc) + ")");
        }
    }

    const ae::gfx::QualityTier qtier =
        (opts.tier == "T3") ? ae::gfx::QualityTier::T3 :
        (opts.tier == "T2") ? ae::gfx::QualityTier::T2 : ae::gfx::QualityTier::T1;

    ae::gfx::T1VulkanDevice vkDev;
    ae::gfx::T1DeviceConfig dcfg{};
    dcfg.enable_validation  = opts.validate;
    dcfg.enable_swapchain   = false;
    dcfg.enable_mesh_shader = (qtier >= ae::gfx::QualityTier::T2);
    dcfg.enable_ray_query   = (qtier >= ae::gfx::QualityTier::T3);
    std::string vkErr;
    if (!vkDev.init(dcfg, vkErr)) {
        plugin.destroyV3(stateBuf.data());
        throw std::runtime_error("why-invisible: Vulkan init failed: " + vkErr);
    }

    ae::gfx::T1Renderer renderer;
    ae::gfx::T1RendererConfig rcfg{};
    rcfg.width             = renderW;
    rcfg.height            = renderH;
    rcfg.max_tier          = qtier;
    rcfg.active_tier       = qtier;
    rcfg.max_instances     = std::max(1u, opts.max_instances);
    rcfg.enable_inspect    = true;
    rcfg.strict_submission = false; // Must allow Stage A drops to be audited & reported!
    rcfg.shader_spv_dir    = resolveSpvDir(opts.shader_dir, opts.argv0);
    std::string renErr;
    if (!renderer.init(vkDev, rcfg, renErr)) {
        vkDev.shutdown();
        plugin.destroyV3(stateBuf.data());
        throw std::runtime_error("why-invisible: T1Renderer init failed: " + renErr);
    }

    const bool hasManifest = !opts.assets_path.empty();
    std::string assetBinding = hasManifest ? "MANIFEST_VERIFIED" : "NO_3D_DRAWS";
    SceneManifestLoadResult manifestLoad{};
    SceneManifestBindResult bindRes{};
#if defined(AE_CLI_HAS_RUNTIME)
    ae::ui::FontAtlas uiAtlas;
    bool hasUiAtlas = false;
#endif
    if (hasManifest) {
        manifestLoad = loadSceneManifestFile(opts.assets_path);
        if (!manifestLoad.ok) {
            renderer.shutdown();
            vkDev.shutdown();
            plugin.destroyV3(stateBuf.data());
            throw std::runtime_error("why-invisible: manifest load failed: " + manifestLoad.error_message);
        }
#if defined(AE_CLI_HAS_RUNTIME)
        bindRes = bindSceneManifestToT1Renderer(manifestLoad.manifest, renderer, opts.font_path, collectedTexts, &uiAtlas);
        hasUiAtlas = bindRes.font_loaded;
#else
        bindRes = bindSceneManifestToT1Renderer(manifestLoad.manifest, renderer, opts.font_path, collectedTexts, nullptr);
#endif
        if (!bindRes.ok) {
            renderer.shutdown();
            vkDev.shutdown();
            plugin.destroyV3(stateBuf.data());
            throw std::runtime_error("why-invisible: manifest bind failed: " + bindRes.error_message);
        }
    } else if (!probeRec.instances().empty()) {
        // Explicit synthetic unit-cube fallback when --assets is omitted on a 3D frame:
        // always tagged "SYNTHETIC_UNIT_CUBE_NO_MANIFEST" in output JSON (never masquerades as MANIFEST_VERIFIED).
        assetBinding = "SYNTHETIC_UNIT_CUBE_NO_MANIFEST";
        uint32_t maxMeshId = 0u, maxMatId = 0u;
        for (const auto& inst : probeRec.instances()) {
            if (inst.mesh_id != ae::gfx::T1_INVALID_INDEX && inst.mesh_id < 64u) maxMeshId = std::max(maxMeshId, inst.mesh_id);
            if (inst.material_id != ae::gfx::T1_INVALID_INDEX && inst.material_id < 64u) maxMatId = std::max(maxMatId, inst.material_id);
        }
        std::vector<ae::gfx::ReifyVertex> cubeVerts;
        std::vector<uint32_t> cubeIdx;
        buildProceduralReifyMesh("unit_cube", {1.0f, 1.0f, 1.0f}, 1.0f, 0u, cubeVerts, cubeIdx);
        for (uint32_t mid = 0u; mid <= maxMeshId; ++mid) {
            (void)renderer.register_static_mesh(cubeVerts.data(), static_cast<uint32_t>(cubeVerts.size()),
                                                cubeIdx.data(), static_cast<uint32_t>(cubeIdx.size()));
        }
        for (uint32_t mt = 0u; mt <= maxMatId; ++mt) {
            ae::gfx::T1PbrMaterial m{};
            m.base_color_factor[0] = 0.72f; m.base_color_factor[1] = 0.76f;
            m.base_color_factor[2] = 0.82f; m.base_color_factor[3] = 1.0f;
            m.pbr_factors[0] = 0.05f; m.pbr_factors[1] = 0.55f;
            (void)renderer.register_material(m);
        }
    }

    ae::gfx::T1FrameRecorder frec;
    frec.reset(renderW, renderH);
    frec.set_causal_context(0ULL, lastSum.tick, 0u);
    if (hasManifest && bindRes.atmosphere_applied) frec.set_atmosphere(bindRes.atmosphere);
    if (hasManifest) (void)applyManifestUiCausalToRecorder(manifestLoad.manifest, frec);
#if defined(AE_CLI_HAS_RUNTIME)
    if (hasUiAtlas) {
        frec.set_text_expander([&uiAtlas, renderW, renderH](
            const AeFrame2DTextV3& desc, const char* utf8,
            std::vector<ae::gfx::T1UiDrawCmdGpu>& outCmds) {
            ae::ui::AeUiDrawList dl;
            dl.clear(renderW, renderH, 1.0f);
            const ae::ui::AeUiRect clip{0.0f, 0.0f, static_cast<float>(renderW), static_cast<float>(renderH)};
            const float fontPx = (desc.font_px > 0.0f) ? desc.font_px : 16.0f;
            dl.push_2d_text_utf8(uiAtlas, desc.elem_id, 10, desc.x, desc.y + fontPx, fontPx, clip, desc.color_rgba8,
                                 std::string_view(utf8 ? utf8 : "", desc.text_byte_len));
            for (const auto& c : dl.commands) {
                ae::gfx::T1UiDrawCmdGpu gc{};
                gc.kind = c.kind; gc.flags = ae::gfx::T1_UI_FLAG_MSDF_RGB8; gc.texture_id = 0u;
                gc.color_rgba8 = c.color_rgba8;
                gc.rect[0] = c.rect.x; gc.rect[1] = c.rect.y; gc.rect[2] = c.rect.w; gc.rect[3] = c.rect.h;
                gc.clip_rect[0] = c.clip_rect.x; gc.clip_rect[1] = c.clip_rect.y;
                gc.clip_rect[2] = c.clip_rect.w; gc.clip_rect[3] = c.clip_rect.h;
                gc.uv_rect[0] = c.uv_rect.x; gc.uv_rect[1] = c.uv_rect.y;
                gc.uv_rect[2] = c.uv_rect.w; gc.uv_rect[3] = c.uv_rect.h;
                gc.sdf_px_range = c.sdf_px_range;
                gc.extra[0] = static_cast<float>(uiAtlas.width());
                gc.extra[1] = static_cast<float>(uiAtlas.height());
                outCmds.push_back(gc);
            }
        });
    }
#endif
    AeFrameRecorderV3 recTbl = frec.make_v3_table();
    if (api->build_frame) {
        const int bfrc = api->build_frame(stateBuf.data(), prevBuf.data(), 1.0, &recTbl, &frec);
        if (bfrc != AE_V3_OK) {
            renderer.shutdown();
            vkDev.shutdown();
            plugin.destroyV3(stateBuf.data());
            throw std::runtime_error("why-invisible: build_frame() failed (rc=" +
                                     std::to_string(bfrc) + ")");
        }
    }
    if (hasManifest && bindRes.skinned_meshes_registered > 0u) {
        std::string poseErr;
        (void)applyManifestSkinPosesToRecorder(
            bindRes, frec, lastSum.tick, plugin.tickHz() ? plugin.tickHz() : 60u,
            "", false, 0.0f, nullptr, false, &poseErr);
        if (!poseErr.empty()) {
            renderer.shutdown();
            vkDev.shutdown();
            plugin.destroyV3(stateBuf.data());
            throw std::runtime_error("why-invisible: skinned pose sampling failed: " + poseErr);
        }
    }

    renderer.set_inspect_enabled(true);
    ae::gfx::T1FrameStats fstats{};
    ae::gfx::InspectCapture cap{};
    if (!renderer.render_frame(frec, true, false, fstats, nullptr, &cap)) {
        renderer.shutdown();
        vkDev.shutdown();
        plugin.destroyV3(stateBuf.data());
        throw std::runtime_error("why-invisible: render_frame() failed");
    }

    ae::gfx::WhyInvisibleReport report = renderer.query_why_invisible(cap, target, lastSum.tick, simEntities);
    report.asset_binding = assetBinding;
    const std::string outJson = report.to_json(true);
    if (!opts.out_path.empty()) {
        fs::path op(opts.out_path);
        if (op.has_parent_path()) fs::create_directories(op.parent_path());
        std::ofstream f(op, std::ios::binary | std::ios::trunc);
        f << outJson << "\n";
        f.flush();
        f.close();
        if (!f) {
            renderer.shutdown();
            vkDev.shutdown();
            plugin.destroyV3(stateBuf.data());
            throw std::runtime_error("why-invisible: failed writing --out file: " + opts.out_path);
        }
    }
    std::cout << outJson << "\n";

    renderer.shutdown();
    vkDev.shutdown();
    plugin.destroyV3(stateBuf.data());
    return 0;
#endif
}

} // namespace ae::verify
