// engine/modules/verify/src/cli/why_invisible.cpp
// Wave 3 C12: Self-registering `reify why-invisible` CLI command (`reify.why_missing/1`, domain="visual").

#include "ae/verify/why_invisible.hpp"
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
#include "ae/gfx/inspect_causal.hpp"
#include "ae/gfx/t1_renderer.hpp"
#include "ae/gfx/t1_rhi.hpp"
#include "ae/gfx/why_invisible.hpp"
#elif defined(AE_CLI_HAS_METAL_GFX)
#include "ae/gfx/t1_metal.hpp"
#include "ae/gfx/why_invisible.hpp"
#endif

#if defined(AE_CLI_HAS_RUNTIME)
#include "ae/ui/font_atlas.hpp"
#include "ae/ui/draw_cmd.hpp"
#include "ae/ui/utf8.hpp"
#endif

#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <map>
#include <stdexcept>
#include <string>
#include <vector>

#if defined(__linux__)
#include <unistd.h>
#endif

namespace ae::verify {

namespace {
namespace fs = std::filesystem;

#if defined(AE_CLI_HAS_GFX_INSPECT) || defined(AE_CLI_HAS_METAL_GFX)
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
#if !defined(AE_CLI_HAS_GFX_INSPECT) && !defined(AE_CLI_HAS_METAL_GFX)
    (void)opts;
    Json err = Json::object();
    err["schema"] = "reify.why_missing/1";
    err["domain"] = "visual";
    err["status"] = "error";
    err["reason"] = "GFX_INSPECT_UNAVAILABLE";
    std::cout << err.dump(2) << "\n";
    return 2;
#elif defined(AE_CLI_HAS_METAL_GFX)
    if (opts.game_so.empty()) {
        throw std::runtime_error("why-invisible requires --game <plugin.so>");
    }
    if (opts.target_spec.empty()) {
        throw std::runtime_error("why-invisible requires --target <entity:ID|draw:IDX|ui:IDX>");
    }
    ae::gfx::QualityTier requestedTier = ae::gfx::QualityTier::T1;
    std::string tierErr;
    if (!validateMetalRequestedTier(opts.tier, requestedTier, tierErr)) {
        throw std::runtime_error("why-invisible: " + tierErr);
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
                throw std::runtime_error("why-invisible: entity_count exceeds supported observation limit");
            }
            recs.resize(hdr.entity_count);
            erc = api->extract_entities(stateBuf.data(), &hdr, recs.data(), static_cast<uint32_t>(recs.size()));
        }
        if (erc != AE_V3_OK || hdr.entity_count > recs.size()) {
            plugin.destroyV3(stateBuf.data());
            throw std::runtime_error("why-invisible: extract_entities failed (rc=" + std::to_string(erc) + ")");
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
    ae::gfx::T1MetalFrameRecorder probeRec;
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
            throw std::runtime_error("why-invisible: probe build_frame() failed (rc=" + std::to_string(bfrc) + ")");
        }
    }

    ae::gfx::T1MetalRenderer metalRenderer;
    ae::gfx::T1MetalConfig mcfg{};
    mcfg.width             = renderW;
    mcfg.height            = renderH;
    mcfg.requested_tier    = requestedTier;
    mcfg.max_instances     = std::max(1u, opts.max_instances);
    mcfg.strict_submission = false; // Allow Stage A drops to be audited & reported!
    std::string mErr;
    if (!metalRenderer.init(mcfg, mErr)) {
        plugin.destroyV3(stateBuf.data());
        throw std::runtime_error("why-invisible: T1MetalRenderer init failed: " + mErr);
    }

    const bool hasManifest = !opts.assets_path.empty();
    std::string assetBinding = hasManifest ? "MANIFEST_VERIFIED" : "NO_3D_DRAWS";
    SceneManifestLoadResult manifestLoad{};
    SceneManifestBindResult bindRes{};
    uint32_t registeredMeshes = 0u;
#if defined(AE_CLI_HAS_RUNTIME)
    ae::ui::FontAtlas uiAtlas;
    bool hasUiAtlas = false;
#endif
    if (hasManifest) {
        manifestLoad = loadSceneManifestFile(opts.assets_path);
        if (!manifestLoad.ok) {
            metalRenderer.shutdown();
            plugin.destroyV3(stateBuf.data());
            throw std::runtime_error("why-invisible: manifest load failed: " + manifestLoad.error_message);
        }
#if defined(AE_CLI_HAS_RUNTIME)
        bindRes = bindSceneManifestToT1MetalRenderer(manifestLoad.manifest, metalRenderer, opts.font_path, collectedTexts, &uiAtlas);
        hasUiAtlas = bindRes.font_loaded;
#else
        bindRes = bindSceneManifestToT1MetalRenderer(manifestLoad.manifest, metalRenderer, opts.font_path, collectedTexts, nullptr);
#endif
        if (!bindRes.ok) {
            metalRenderer.shutdown();
            plugin.destroyV3(stateBuf.data());
            throw std::runtime_error("why-invisible: manifest bind failed: " + bindRes.error_message);
        }
        registeredMeshes = bindRes.meshes_registered;
    } else if (!probeRec.instances().empty()) {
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
            (void)metalRenderer.register_static_mesh(cubeVerts.data(), static_cast<uint32_t>(cubeVerts.size()),
                                                     cubeIdx.data(), static_cast<uint32_t>(cubeIdx.size()));
            ++registeredMeshes;
        }
        for (uint32_t mt = 0u; mt <= maxMatId; ++mt) {
            ae::gfx::T1PbrMaterial m{};
            m.base_color_factor[0] = 0.72f; m.base_color_factor[1] = 0.76f;
            m.base_color_factor[2] = 0.82f; m.base_color_factor[3] = 1.0f;
            m.pbr_factors[0] = 0.05f; m.pbr_factors[1] = 0.55f;
            (void)metalRenderer.register_material(m);
        }
    }
#if defined(AE_CLI_HAS_RUNTIME)
    if (!hasManifest && !collectedTexts.empty()) {
        const char* envFontC = std::getenv("REIFY_FONT_PATH");
        const std::string effFont = !opts.font_path.empty()
            ? opts.font_path
            : ((envFontC && envFontC[0] != '\0') ? std::string(envFontC) : std::string{});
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
        fcfg.auto_expand  = true;
        if (!effFont.empty()) {
            if (!uiAtlas.build_from_ttf_file(effFont, cps, fcfg)) {
                metalRenderer.shutdown();
                plugin.destroyV3(stateBuf.data());
                throw std::runtime_error("why-invisible: failed loading explicit font file: " + effFont);
            }
        } else {
            uiAtlas.build_fallback_only(cps, fcfg);
        }
        hasUiAtlas = metalRenderer.upload_ui_font_atlas_rgb8(
            0u, uiAtlas.pixels().data(), uiAtlas.width(), uiAtlas.height(),
            effFont.empty() ? "why_invisible_builtin_fallback_sdf" : "why_invisible_font_msdf");
    }
#endif

    ae::gfx::T1MetalFrameRecorder frec;
    frec.reset(renderW, renderH);
    if (hasManifest && bindRes.atmosphere_applied) frec.set_atmosphere(bindRes.atmosphere);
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
            metalRenderer.shutdown();
            plugin.destroyV3(stateBuf.data());
            throw std::runtime_error("why-invisible: build_frame() failed (rc=" + std::to_string(bfrc) + ")");
        }
    }

    const ProbedRigPoseV1 probedRig = probeRigPoseV1FromSymbol(plugin.lookupSymbol(AE_RIG_POSE_V1_SYMBOL));
    SkinnedMeshSlotPool slotPool;
    if (probedRig.present || !bindRes.skinned_actors.empty()) {
        const auto rrep = applyUnifiedRigPosesToMetalRecorder(
            bindRes, metalRenderer, slotPool, frec,
            probedRig.present ? &probedRig : nullptr,
            stateBuf.data(), prevBuf.data(), 1.0, lastSum.tick,
            plugin.tickHz() ? plugin.tickHz() : 60u,
            "", false, 0.0f, nullptr, false);
        if (!rrep.ok) {
            metalRenderer.shutdown();
            plugin.destroyV3(stateBuf.data());
            throw std::runtime_error("why-invisible: rig pose apply failed: " + rrep.error_message);
        }
        registeredMeshes += rrep.cloned_slots_used;
    }

    ae::gfx::T1FrameStats fstats{};
    ae::gfx::T1ReadbackData rb{};
    if (!metalRenderer.render_frame(frec, true, fstats, &rb)) {
        metalRenderer.shutdown();
        plugin.destroyV3(stateBuf.data());
        throw std::runtime_error("why-invisible: T1MetalRenderer::render_frame() failed");
    }

    // Build canonical `reify.why_missing/1` report from Metal submission + readback object_id buffer.
    ae::gfx::WhyInvisibleReport report{};
    report.tier                      = ae::gfx::QualityTier::T1;
    report.tick                      = lastSum.tick;
    report.query                     = target;
    report.asset_binding             = assetBinding;
    report.max_instances             = mcfg.max_instances;
    report.registered_mesh_count     = registeredMeshes;
    report.registered_material_count = metalRenderer.material_count();
    report.viewport_px[0]            = renderW;
    report.viewport_px[1]            = renderH;

    const AeFrameCameraV3& cam = frec.camera();
    std::memcpy(report.cam_pos_m, cam.position, sizeof(float) * 3);
    {
        const float fx = cam.target[0] - cam.position[0];
        const float fy = cam.target[1] - cam.position[1];
        const float fz = cam.target[2] - cam.position[2];
        const float flen = ae::core::det_sqrt(fx * fx + fy * fy + fz * fz);
        if (flen > 1e-6f && std::isfinite(flen)) {
            report.cam_fwd[0] = fx / flen;
            report.cam_fwd[1] = fy / flen;
            report.cam_fwd[2] = fz / flen;
        }
    }

    float viewM[16]{}, projM[16]{}, vpM[16]{}, invVpM[16]{};
    ae::gfx::T1MetalRenderer::compute_camera_matrices_ext(cam, frec.projection(), viewM, projM, vpM, invVpM);

    const auto& insts = frec.instances();
    report.submitted_draws = static_cast<uint32_t>(insts.size());

    auto populateSimEntity = [&](uint32_t eid) {
        for (const auto& se : simEntities) {
            if (se.entity_id == eid) {
                report.entity_present_in_sim = true;
                std::memcpy(report.sim_pos_m, se.pos, sizeof(float) * 3);
                break;
            }
        }
    };

    if (target.kind == ae::gfx::WhyTargetKind::Ui) {
        report.is_ui_target = true;
        report.resolved_ui_index = target.id;
        const auto& ucmds = frec.ui_cmds();
        if (target.id >= ucmds.size()) {
            report.stage   = "STAGE_A_SUBMISSION";
            report.reason  = "NOT_SUBMITTED";
            report.summary = "UI draw index " + std::to_string(target.id) + " was not submitted (count=" +
                             std::to_string(ucmds.size()) + ").";
        } else {
            const auto& u = ucmds[target.id];
            std::memcpy(report.rect_px, u.rect, sizeof(float) * 4);
            std::memcpy(report.clip_rect_px, u.clip_rect, sizeof(float) * 4);
            report.fill_rgba8 = u.color_rgba8;
            const uint32_t alphaByte = (u.color_rgba8 >> 24u) & 0xFFu;
            const float x0 = std::max(u.rect[0], u.clip_rect[0]);
            const float y0 = std::max(u.rect[1], u.clip_rect[1]);
            const float x1 = std::min(u.rect[0] + u.rect[2], u.clip_rect[0] + u.clip_rect[2]);
            const float y1 = std::min(u.rect[1] + u.rect[3], u.clip_rect[1] + u.clip_rect[3]);
            if (u.rect[2] <= 0.0f || u.rect[3] <= 0.0f) {
                report.stage = "STAGE_A_UI"; report.reason = "UI_ZERO_SIZE";
                report.summary = "UI rect has non-positive dimensions.";
            } else if (x1 <= x0 || y1 <= y0 || x1 <= 0.0f || y1 <= 0.0f ||
                       x0 >= static_cast<float>(renderW) || y0 >= static_cast<float>(renderH)) {
                report.stage = "STAGE_A_UI"; report.reason = "UI_CLIPPED_OUT";
                report.summary = "UI rect is completely outside clip rect or viewport.";
            } else if (alphaByte == 0u) {
                report.stage = "STAGE_A_UI"; report.reason = "UI_ALPHA_ZERO";
                report.summary = "UI command alpha channel is 0.";
            } else {
                // Rasterize draw-order + clip + actual alpha contribution across all subsequent UI commands
                // so a UI rect completely occluded by a later opaque rect reports visible=false (visible_pixels=0).
                const int ix0 = std::clamp(static_cast<int>(std::floor(std::max(0.0f, x0))), 0, static_cast<int>(renderW));
                const int iy0 = std::clamp(static_cast<int>(std::floor(std::max(0.0f, y0))), 0, static_cast<int>(renderH));
                const int ix1 = std::clamp(static_cast<int>(std::ceil(std::min(static_cast<float>(renderW), x1))), 0, static_cast<int>(renderW));
                const int iy1 = std::clamp(static_cast<int>(std::ceil(std::min(static_cast<float>(renderH), y1))), 0, static_cast<int>(renderH));
                uint32_t visPx = 0u;
                uint32_t totalTargetPx = 0u;
                uint32_t occludedPx = 0u;
                std::map<uint32_t, uint32_t> uiOccCounts;
                for (int py = iy0; py < iy1; ++py) {
                    const float cy = static_cast<float>(py) + 0.5f;
                    if (cy < y0 || cy >= y1) continue;
                    for (int px = ix0; px < ix1; ++px) {
                        const float cx = static_cast<float>(px) + 0.5f;
                        if (cx < x0 || cx >= x1) continue;
                        ++totalTargetPx;
                        float transmittance = 1.0f;
                        uint32_t topOccluder = ae::gfx::T1_INVALID_INDEX;
                        for (uint32_t j = target.id + 1u; j < ucmds.size(); ++j) {
                            const auto& ov = ucmds[j];
                            // Only full-quad filled rects (kind == 0) deterministically occlude every pixel inside their rect.
                            if (ov.kind != 0u) continue;
                            const uint32_t oAlpha = (ov.color_rgba8 >> 24u) & 0xFFu;
                            if (oAlpha == 0u) continue;
                            const float ox0 = std::max(ov.rect[0], ov.clip_rect[0]);
                            const float oy0 = std::max(ov.rect[1], ov.clip_rect[1]);
                            const float ox1 = std::min(ov.rect[0] + ov.rect[2], ov.clip_rect[0] + ov.clip_rect[2]);
                            const float oy1 = std::min(ov.rect[1] + ov.rect[3], ov.clip_rect[1] + ov.clip_rect[3]);
                            if (cx >= ox0 && cx < ox1 && cy >= oy0 && cy < oy1) {
                                const float af = static_cast<float>(oAlpha) / 255.0f;
                                transmittance *= (1.0f - af);
                                topOccluder = j;
                                if (oAlpha == 255u) {
                                    transmittance = 0.0f;
                                    break;
                                }
                            }
                        }
                        if (transmittance > 1e-3f) {
                            ++visPx;
                        } else {
                            ++occludedPx;
                            if (topOccluder != ae::gfx::T1_INVALID_INDEX) {
                                ++uiOccCounts[topOccluder];
                            }
                        }
                    }
                }
                report.visible_pixels = visPx;
                if (visPx > 0u) {
                    report.visible = true;
                    report.stage   = "VISIBLE";
                    report.reason  = "VISIBLE";
                    report.summary = "UI element contributes " + std::to_string(visPx) + " visible pixel(s) after draw-order occlusion.";
                } else if (occludedPx > 0u) {
                    report.visible        = false;
                    report.stage          = "UI_OVERLAY";
                    report.reason         = "UI_OCCLUDED_BY_UI";
                    report.occluded_ratio = (totalTargetPx > 0u)
                        ? (static_cast<double>(occludedPx) / static_cast<double>(totalTargetPx))
                        : 1.0;
                    for (const auto& [occIdx, cnt] : uiOccCounts) {
                        ae::gfx::WhyOccluderEntry oe{};
                        oe.entity_id      = occIdx;
                        oe.occluded_frags = cnt;
                        oe.share          = static_cast<double>(cnt) / static_cast<double>(occludedPx);
                        report.occluders.push_back(oe);
                    }
                    std::sort(report.occluders.begin(), report.occluders.end(),
                              [](const auto& a, const auto& b) { return a.occluded_frags > b.occluded_frags; });
                    report.summary = "UI element is completely occluded by subsequent UI draw command " +
                                     std::to_string(report.occluders.empty() ? 0u : report.occluders.front().entity_id) + ".";
                } else {
                    report.visible = false;
                    report.stage   = "STAGE_A_UI";
                    report.reason  = "UI_SUBPIXEL_ZERO_COVERAGE";
                    report.summary = "UI element covers 0 pixel centers inside viewport.";
                }
            }
        }
    } else {
        int32_t matchIdx = -1;
        uint32_t acceptedIdx = 0u;
        uint32_t matchedAcceptedIdx = ae::gfx::T1_INVALID_INDEX;
        uint32_t matchedObjectId = 0u;
        for (uint32_t i = 0u; i < insts.size(); ++i) {
            const auto& ri = insts[i];
            const bool validMesh = (ri.mesh_id < registeredMeshes);
            const bool validMat  = (ri.material_id == ae::gfx::T1_INVALID_INDEX || ri.material_id < report.registered_material_count);
            bool fin = true;
            for (int k = 0; k < 16; ++k) {
                if (!std::isfinite(ri.transform[k]) || !std::isfinite(ri.prev_transform[k])) { fin = false; break; }
            }
            const bool accepted = (acceptedIdx < mcfg.max_instances) && validMesh && validMat && fin;
            const uint32_t objId = (ri.instance_id != 0u) ? ri.instance_id : (acceptedIdx + 1u);
            const bool isTarget =
                (target.kind == ae::gfx::WhyTargetKind::Entity && ri.instance_id == target.id) ||
                (target.kind == ae::gfx::WhyTargetKind::Draw   && i == target.id);
            if (isTarget && matchIdx < 0) {
                matchIdx = static_cast<int32_t>(i);
                if (accepted) {
                    matchedAcceptedIdx = acceptedIdx;
                    matchedObjectId    = objId;
                }
            }
            if (accepted) ++acceptedIdx;
        }

        if (target.kind == ae::gfx::WhyTargetKind::Entity) {
            report.resolved_entity_id = target.id;
            populateSimEntity(target.id);
        }

        if (matchIdx < 0) {
            report.stage   = "STAGE_A_SUBMISSION";
            report.reason  = "NOT_SUBMITTED";
            report.summary = "Target " + opts.target_spec + " was not submitted in build_frame().";
        } else {
            const auto& ri = insts[static_cast<size_t>(matchIdx)];
            report.submitted_index     = static_cast<uint32_t>(matchIdx);
            report.resolved_entity_id  = ri.instance_id;
            report.resolved_draw_index = matchedAcceptedIdx;
            report.mesh_id             = ri.mesh_id;
            report.material_id         = ri.material_id;
            report.skin_pose_offset    = ri.skin_pose_offset;
            populateSimEntity(ri.instance_id);

            // World pos & 3x3 determinant from col-major 4x4 transform
            report.world_pos_m[0] = ri.transform[12];
            report.world_pos_m[1] = ri.transform[13];
            report.world_pos_m[2] = ri.transform[14];
            bool fin = true;
            for (int k = 0; k < 16; ++k) {
                if (!std::isfinite(ri.transform[k]) || !std::isfinite(ri.prev_transform[k])) { fin = false; break; }
            }
            report.has_nan_inf = !fin;
            const double m00 = ri.transform[0], m10 = ri.transform[1], m20 = ri.transform[2];
            const double m01 = ri.transform[4], m11 = ri.transform[5], m21 = ri.transform[6];
            const double m02 = ri.transform[8], m12 = ri.transform[9], m22 = ri.transform[10];
            report.det_3x3 = m00 * (m11 * m22 - m12 * m21)
                           - m01 * (m10 * m22 - m12 * m20)
                           + m02 * (m10 * m21 - m11 * m20);
            report.axis_scales[0] = ae::core::det_sqrt(static_cast<float>(m00 * m00 + m10 * m10 + m20 * m20));
            report.axis_scales[1] = ae::core::det_sqrt(static_cast<float>(m01 * m01 + m11 * m11 + m21 * m21));
            report.axis_scales[2] = ae::core::det_sqrt(static_cast<float>(m02 * m02 + m12 * m12 + m22 * m22));

            if (!fin) {
                report.stage = "STAGE_A_SUBMISSION"; report.reason = "NON_FINITE_TRANSFORM";
                report.summary = "Submitted instance transform contains NaN/Inf.";
            } else if (ri.mesh_id >= registeredMeshes) {
                report.stage = "STAGE_A_SUBMISSION"; report.reason = "INVALID_MESH_ID";
                report.summary = "mesh_id " + std::to_string(ri.mesh_id) + " is not registered.";
            } else if (ri.material_id != ae::gfx::T1_INVALID_INDEX && ri.material_id >= report.registered_material_count) {
                report.stage = "STAGE_A_SUBMISSION"; report.reason = "INVALID_MATERIAL_ID";
                report.summary = "material_id " + std::to_string(ri.material_id) + " is out of range.";
            } else if (matchedAcceptedIdx == ae::gfx::T1_INVALID_INDEX) {
                report.stage = "STAGE_A_SUBMISSION"; report.reason = "INSTANCE_CAPACITY_EXCEEDED";
                report.summary = "Instance exceeded max_instances capacity (" + std::to_string(mcfg.max_instances) + ").";
            } else if (std::fabs(report.det_3x3) < 1e-12) {
                report.stage = "STAGE_A_TRANSFORM"; report.reason = "DEGENERATE_TRANSFORM";
                report.summary = "Instance 3x3 transform determinant is zero/degenerate.";
            } else {
                const auto& ma = metalRenderer.get_mesh(ri.mesh_id);
                report.mesh_index_count = ma.index_count;

                // Count exact visible pixels in Metal R32Uint ObjectID readback!
                uint32_t visPx = 0u;
                uint32_t minX = renderW, minY = renderH, maxX = 0u, maxY = 0u;
                for (uint32_t py = 0u; py < renderH; ++py) {
                    for (uint32_t px = 0u; px < renderW; ++px) {
                        const uint32_t oid = rb.object_id[static_cast<size_t>(py) * renderW + px];
                        if (oid == matchedObjectId) {
                            ++visPx;
                            if (px < minX) minX = px;
                            if (py < minY) minY = py;
                            if (px > maxX) maxX = px;
                            if (py > maxY) maxY = py;
                        }
                    }
                }
                report.visible_pixels = visPx;
                report.gpu_probe_executed = true;

                if (visPx > 0u) {
                    report.visible = true;
                    report.stage   = "VISIBLE";
                    report.reason  = "VISIBLE";
                    report.projected_bbox_px[0] = minX;
                    report.projected_bbox_px[1] = minY;
                    report.projected_bbox_px[2] = (maxX >= minX) ? (maxX - minX + 1u) : 0u;
                    report.projected_bbox_px[3] = (maxY >= minY) ? (maxY - minY + 1u) : 0u;
                    report.summary = "Target is visible on Apple Silicon Metal with " + std::to_string(visPx) + " pixel(s).";
                } else {
                    // Check projected center & frustum on Metal VP matrix
                    int cpx = 0, cpy = 0;
                    float ndcZ = 0.0f;
                    const float wc[3] = {
                        ri.transform[12] + ri.transform[0] * ma.bound_sphere[0] + ri.transform[4] * ma.bound_sphere[1] + ri.transform[8]  * ma.bound_sphere[2],
                        ri.transform[13] + ri.transform[1] * ma.bound_sphere[0] + ri.transform[5] * ma.bound_sphere[1] + ri.transform[9]  * ma.bound_sphere[2],
                        ri.transform[14] + ri.transform[2] * ma.bound_sphere[0] + ri.transform[6] * ma.bound_sphere[1] + ri.transform[10] * ma.bound_sphere[2]
                    };
                    const bool projOk = ae::gfx::T1MetalRenderer::project_world_to_pixel(vpM, renderW, renderH, wc, cpx, cpy, &ndcZ);
                    const bool onScreen = projOk &&
                        cpx >= -static_cast<int>(renderW) && cpx < static_cast<int>(renderW * 2u) &&
                        cpy >= -static_cast<int>(renderH) && cpy < static_cast<int>(renderH * 2u) &&
                        ndcZ >= 0.0f && ndcZ <= 1.0f;
                    if (!onScreen) {
                        report.in_frustum = false;
                        report.stage      = "STAGE_A_FRUSTUM";
                        report.reason     = "OUTSIDE_FRUSTUM";
                        report.summary    = "Projected world bound center is outside Metal Reversed-Z view frustum.";
                    } else {
                        // Render target-only solo pass to measure exact solo raster coverage & solo depth per pixel.
                        // Never blame neighboring objects for OCCLUDED_BY_DEPTH when solo coverage is 0 (e.g. backface culled).
                        ae::gfx::T1MetalFrameRecorder soloRec;
                        soloRec.reset(renderW, renderH);
                        soloRec.set_atmosphere(frec.atmosphere());
                        soloRec.set_time_sec(frec.time_sec());
                        soloRec.set_projection(frec.projection());
                        soloRec.set_shade_mode(frec.shade_mode());
                        AeFrameRecorderV3 soloTbl = soloRec.make_v3_table();
                        soloTbl.set_camera(&soloRec, &cam);
                        for (const auto& l : frec.lights()) soloTbl.push_light(&soloRec, &l);
                        if (!frec.curr_bones().empty()) {
                            soloRec.push_skin_pose(
                                frec.curr_bones().data(),
                                frec.prev_bones().empty() ? nullptr : frec.prev_bones().data(),
                                static_cast<uint32_t>(frec.curr_bones().size()));
                        }
                        for (const auto& kv : frec.morph_weights_map()) {
                            if (!kv.second.empty()) {
                                const auto pit = frec.prev_morph_weights_map().find(kv.first);
                                const float* pPtr = (pit != frec.prev_morph_weights_map().end() &&
                                                     pit->second.size() == kv.second.size())
                                    ? pit->second.data() : nullptr;
                                soloRec.set_skinned_morph_weights(kv.first, kv.second.data(),
                                                                  static_cast<uint32_t>(kv.second.size()), pPtr);
                            }
                        }
                        AeFrameInstance3DV3 soloInst = ri;
                        soloInst.instance_id = matchedObjectId;
                        soloTbl.push_instance_3d(&soloRec, &soloInst);

                        ae::gfx::T1FrameStats soloStats{};
                        ae::gfx::T1ReadbackData soloRb{};
                        const bool soloOk = metalRenderer.render_frame(soloRec, true, soloStats, &soloRb);

                        uint32_t soloPx = 0u;
                        uint32_t totalOcc = 0u;
                        std::map<uint32_t, uint32_t> occCounts;
                        if (soloOk && soloRb.object_id.size() == rb.object_id.size() &&
                            soloRb.depth.size() == rb.depth.size()) {
                            for (size_t idx = 0u; idx < soloRb.object_id.size(); ++idx) {
                                if (soloRb.object_id[idx] != matchedObjectId) continue;
                                ++soloPx;
                                const uint32_t sceneOid = rb.object_id[idx];
                                // Metal Reversed-Z: larger depth is closer to camera.
                                if (sceneOid != 0u && sceneOid != matchedObjectId &&
                                    rb.depth[idx] >= soloRb.depth[idx] - 1e-6f) {
                                    ++occCounts[sceneOid];
                                    ++totalOcc;
                                }
                            }
                        }

                        if (soloPx > 0u && totalOcc > 0u) {
                            report.stage  = "STAGE_B_OCCLUSION";
                            report.reason = "OCCLUDED_BY_DEPTH";
                            report.occluded_ratio = static_cast<double>(totalOcc) / static_cast<double>(soloPx);
                            for (const auto& [oid, cnt] : occCounts) {
                                ae::gfx::WhyOccluderEntry oe{};
                                oe.entity_id      = oid;
                                oe.occluded_frags = cnt;
                                oe.share          = static_cast<double>(cnt) / static_cast<double>(totalOcc);
                                report.occluders.push_back(oe);
                            }
                            std::sort(report.occluders.begin(), report.occluders.end(),
                                      [](const auto& a, const auto& b) { return a.occluded_frags > b.occluded_frags; });
                            report.summary = "Target rasterized " + std::to_string(soloPx) +
                                             " solo pixel(s) on Metal and was depth-occluded by foreground entity " +
                                             std::to_string(report.occluders.front().entity_id) + ".";
                        } else {
                            report.stage   = "STAGE_B_RASTER";
                            report.reason  = "SUBPIXEL_OR_CULLED";
                            report.occluded_ratio = 0.0;
                            report.summary = "Target produced 0 solo rasterized pixels in Metal ObjectID buffer (subpixel, backface-culled, or alpha-discarded).";
                        }
                    }
                }
            }
        }
    }

    const std::string outJson = report.to_json(true);
    if (!opts.out_path.empty()) {
        fs::path op(opts.out_path);
        if (op.has_parent_path()) fs::create_directories(op.parent_path());
        std::ofstream f(op, std::ios::binary | std::ios::trunc);
        f << outJson << "\n";
        f.flush();
        f.close();
        if (!f) {
            metalRenderer.shutdown();
            plugin.destroyV3(stateBuf.data());
            throw std::runtime_error("why-invisible: failed writing --out file: " + opts.out_path);
        }
    }
    std::cout << outJson << "\n";

    metalRenderer.shutdown();
    plugin.destroyV3(stateBuf.data());
    return 0;
#else
    if (opts.game_so.empty()) {
        throw std::runtime_error("why-invisible requires --game <plugin.so>");
    }
    if (opts.target_spec.empty()) {
        throw std::runtime_error("why-invisible requires --target <entity:ID|draw:IDX|ui:IDX>");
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
#if defined(AE_CLI_HAS_RUNTIME)
    if (!hasManifest && !collectedTexts.empty()) {
        const char* envFontC = std::getenv("REIFY_FONT_PATH");
        const std::string effFont = !opts.font_path.empty()
            ? opts.font_path
            : ((envFontC && envFontC[0] != '\0') ? std::string(envFontC) : std::string{});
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
        fcfg.auto_expand  = true;
        if (!effFont.empty()) {
            if (!uiAtlas.build_from_ttf_file(effFont, cps, fcfg)) {
                renderer.shutdown();
                vkDev.shutdown();
                plugin.destroyV3(stateBuf.data());
                throw std::runtime_error("why-invisible: failed loading explicit font file: " + effFont);
            }
        } else {
            uiAtlas.build_fallback_only(cps, fcfg);
        }
        hasUiAtlas = renderer.upload_ui_font_atlas_rgb8(
            0u, uiAtlas.pixels().data(), uiAtlas.width(), uiAtlas.height(),
            effFont.empty() ? "why_invisible_builtin_fallback_sdf" : "why_invisible_font_msdf");
    }
#endif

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
    const ProbedRigPoseV1 probedRig = probeRigPoseV1FromSymbol(plugin.lookupSymbol(AE_RIG_POSE_V1_SYMBOL));
    SkinnedMeshSlotPool slotPool;
    if (probedRig.present || (hasManifest && bindRes.skinned_meshes_registered > 0u)) {
        const auto rrep = applyUnifiedRigPosesToVulkanRecorder(
            bindRes, renderer, slotPool, frec,
            probedRig.present ? &probedRig : nullptr,
            stateBuf.data(), prevBuf.data(), 1.0, lastSum.tick,
            plugin.tickHz() ? plugin.tickHz() : 60u,
            "", false, 0.0f, nullptr, false);
        if (!rrep.ok) {
            renderer.shutdown();
            vkDev.shutdown();
            plugin.destroyV3(stateBuf.data());
            throw std::runtime_error("why-invisible: rig pose apply failed: " + rrep.error_message);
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
