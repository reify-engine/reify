// tests/gfx_geo/ae_metal_parity_test.cpp
// Apple Silicon Metal T1 backend parity verification suite:
//   1. 0-based material texture handle allocation & textured reify.scene_manifest/1 bind + readback verification
//   2. Unified InspectCapture pixel query schema (reify.inspect_pixel/1, provenance, ui_overlay, 3d_geometry, sky_background)
//   3. Strict tier honesty (T2/T3 rejected with UNSUPPORTED_TIER_ON_BACKEND) and validation telemetry

#include "ae/gfx/inspect_causal.hpp"
#include "ae/gfx/t1_metal.hpp"
#include "ae/json.hpp"
#include "ae/ui/font_atlas.hpp"
#include "ae/ui/ui_qa.hpp"
#include "ae/verify/scene_manifest.hpp"
#include "ae/verify/scene_manifest_gfx.hpp"

#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <string>
#include <vector>

namespace {

using namespace ae::gfx;
namespace fs = std::filesystem;

int g_failures = 0;

#define CHECK(cond, msg)                                                                   \
    do {                                                                                   \
        if (!(cond)) {                                                                     \
            std::fprintf(stderr, "[METAL PARITY FAIL] line %d: %s\n", __LINE__, (msg));    \
            ++g_failures;                                                                  \
        }                                                                                  \
    } while (0)

static void make_trs(float tx, float ty, float tz, float sx, float sy, float sz, float out[16]) {
    std::memset(out, 0, sizeof(float) * 16u);
    out[0] = sx; out[5] = sy; out[10] = sz; out[15] = 1.0f;
    out[12] = tx; out[13] = ty; out[14] = tz;
}

static void test_tier_honesty_and_validation() {
    QualityTier tier = QualityTier::T1;
    std::string err;

    CHECK(ae::verify::validateMetalRequestedTier("T1", tier, err) && tier == QualityTier::T1,
          "validateMetalRequestedTier accepts T1");

    err.clear();
    CHECK(!ae::verify::validateMetalRequestedTier("T2", tier, err) &&
          err.find("UNSUPPORTED_TIER_ON_BACKEND") != std::string::npos,
          "validateMetalRequestedTier rejects T2 with UNSUPPORTED_TIER_ON_BACKEND");

    err.clear();
    CHECK(!ae::verify::validateMetalRequestedTier("T3", tier, err) &&
          err.find("UNSUPPORTED_TIER_ON_BACKEND") != std::string::npos,
          "validateMetalRequestedTier rejects T3 with UNSUPPORTED_TIER_ON_BACKEND");

    // Renderer init itself must also fail closed on unsupported tiers.
    {
        T1MetalRenderer r;
        T1MetalConfig cfg{};
        cfg.width = 64u;
        cfg.height = 64u;
        cfg.requested_tier = QualityTier::T3;
        std::string init_err;
        CHECK(!r.init(cfg, init_err) &&
              init_err.find("UNSUPPORTED_TIER_ON_BACKEND") != std::string::npos,
              "T1MetalRenderer::init rejects requested_tier=T3 with UNSUPPORTED_TIER_ON_BACKEND");
    }

    // Validation option must be honestly tracked in device_info().
    {
        T1MetalRenderer r;
        T1MetalConfig cfg{};
        cfg.width = 64u;
        cfg.height = 64u;
        cfg.requested_tier = QualityTier::T1;
        cfg.enable_validation = true;
        std::string init_err;
        CHECK(r.init(cfg, init_err), ("T1MetalRenderer::init with validation: " + init_err).c_str());
        if (g_failures == 0) {
            const auto info = r.device_info();
            CHECK(info.validation_requested == true, "validation_requested reported true");
            CHECK(info.validation_active == true, "validation_active reported true");
            CHECK(info.validation_error_count == 0u, "validation_error_count starts at 0");
            r.shutdown();
        }
    }
}

static void test_zero_based_texture_manifest_and_inspect_parity() {
    const fs::path tmp_dir = fs::temp_directory_path() / "ae_metal_parity_scene";
    std::error_code ec;
    fs::remove_all(tmp_dir, ec);
    fs::create_directories(tmp_dir, ec);

    // Create a solid vivid green 16x16 PNG texture so sampling it is unmistakable vs default white.
    const fs::path tex_path = tmp_dir / "green_albedo.png";
    {
        ae::ui::CpuImage img;
        img.allocate(16u, 16u, ae::ui::rgba8_pack(12u, 224u, 24u, 255u));
        CHECK(ae::ui::write_png_rgba8_file(tex_path.string(), img, nullptr), "write green_albedo.png");
    }

    const fs::path manifest_path = tmp_dir / "scene.json";
    {
        std::ofstream mf(manifest_path);
        mf << "{\n"
           << "  \"schema\": \"reify.scene_manifest/1\",\n"
           << "  \"textures\": [\n"
           << "    { \"id\": 0, \"name\": \"green_tex\", \"path\": \"green_albedo.png\" }\n"
           << "  ],\n"
           << "  \"materials\": [\n"
           << "    { \"id\": 0, \"name\": \"green_mat\", \"base_color_factor\": [1.0, 1.0, 1.0, 1.0], "
              "\"albedo_texture\": 0, \"metallic\": 0.0, \"roughness\": 0.8 }\n"
           << "  ],\n"
           << "  \"meshes\": [\n"
           << "    { \"id\": 0, \"source\": \"procedural\", \"preset\": \"box\", \"size\": [2.0, 2.0, 0.2], \"default_material_id\": 0 }\n"
           << "  ],\n"
           << "  \"ui_causal\": [\n"
           << "    { \"elem_id\": 77, \"entity_id\": 9001, \"cause_event_id\": 4242, \"cause_tick\": 7 }\n"
           << "  ]\n"
           << "}\n";
    }

    const auto load_res = ae::verify::loadSceneManifestFile(manifest_path.string());
    CHECK(load_res.ok, ("loadSceneManifestFile: " + load_res.error_code + " " + load_res.error_message).c_str());
    const ae::verify::SceneManifest& manifest = load_res.manifest;

    T1MetalRenderer renderer;
    T1MetalConfig cfg{};
    cfg.width             = 320u;
    cfg.height            = 180u;
    cfg.requested_tier    = QualityTier::T1;
    cfg.enable_validation = true;
    cfg.enable_inspect    = true;
    std::string init_err;
    CHECK(renderer.init(cfg, init_err), ("Metal init: " + init_err).c_str());
    if (g_failures > 0) {
        fs::remove_all(tmp_dir, ec);
        return;
    }

    // Bind textured manifest — previously failed with SCENE_MANIFEST_ID_MISMATCH due to off-by-1 mat_textures!
    ae::ui::FontAtlas font_atlas;
    const auto bind_res = ae::verify::bindSceneManifestToT1MetalRenderer(
        manifest, renderer, "", {}, &font_atlas);
    CHECK(bind_res.ok, ("bindSceneManifestToT1MetalRenderer: " + bind_res.error_code + " " + bind_res.error_message).c_str());
    CHECK(bind_res.textures_uploaded == 1u, "manifest uploaded 1 texture at 0-based slot 0");
    CHECK(renderer.material_texture_count() == 1u, "material_texture_count() == 1 (default white excluded)");

    T1MetalFrameRecorder rec;
    rec.reset(320u, 180u);
    rec.set_causal_context(888u, 7u, 505u);
    CHECK(ae::verify::applyManifestUiCausalToMetalRecorder(manifest, rec) == 1u,
          "applyManifestUiCausalToMetalRecorder bound 1 ui_causal entry");

    AeFrameRecorderV3 tbl = rec.make_v3_table();
    AeFrameCameraV3 cam{};
    cam.position[0] = 0.0f; cam.position[1] = 0.0f; cam.position[2] = 4.2f;
    cam.target[0]   = 0.0f; cam.target[1]   = 0.0f; cam.target[2]   = 0.0f;
    cam.up[0]       = 0.0f; cam.up[1]       = 1.0f; cam.up[2]       = 0.0f;
    cam.fov_y_deg   = 50.0f; cam.z_near = 0.1f; cam.z_far = 50.0f;
    cam.width       = 320u; cam.height = 180u; cam.aspect = 320.0f / 180.0f; cam.exposure = 1.0f;
    tbl.set_camera(&rec, &cam);

    AeFrameLightV3 sun{};
    sun.direction[0] = 0.0f; sun.direction[1] = -0.25f; sun.direction[2] = -0.96f;
    sun.color[0] = 1.0f; sun.color[1] = 1.0f; sun.color[2] = 1.0f;
    sun.intensity = 3.0f; sun.light_type = 0u;
    tbl.push_light(&rec, &sun);

    AeFrameInstance3DV3 inst{};
    inst.instance_id      = 505u;
    inst.mesh_id          = 0u;
    inst.material_id      = 0u;
    inst.skin_pose_offset = T1_INVALID_INDEX;
    inst.flags            = T1_INST_FLAG_CAST_SHADOW | T1_INST_FLAG_RECEIVE_SHADOW;
    make_trs(0.0f, 0.0f, 0.0f, 1.0f, 1.0f, 1.0f, inst.transform);
    make_trs(0.0f, 0.0f, 0.0f, 1.0f, 1.0f, 1.0f, inst.prev_transform);
    tbl.push_instance_3d(&rec, &inst);

    // 2D UI bar in top-right (220..300, 12..44) over sky background so ui_overlay attribution is unambiguous!
    AeFrame2DRectV3 hud{};
    hud.elem_id      = 77u;
    hud.x            = 220.0f;
    hud.y            = 12.0f;
    hud.w            = 80.0f;
    hud.h            = 32.0f;
    hud.fill_rgba8   = 0xFF3040E0u;
    hud.border_rgba8 = 0xFFFFFFFFu;
    hud.border_px    = 1.0f;
    tbl.push_2d_rect(&rec, &hud);

    T1FrameStats stats{};
    T1ReadbackData rb{};
    InspectCapture capture{};
    CHECK(renderer.render_frame(rec, true, stats, &rb, &capture), "Metal render_frame with InspectCapture succeeds");
    CHECK(renderer.device_info().validation_error_count == 0u, "Zero Metal validation errors");

    // Verify center pixel (160, 90) sampled the uploaded green texture (G >> R and G >> B, NOT default white!).
    const size_t center_idx = (static_cast<size_t>(90u) * 320u + 160u) * 4u;
    const uint32_t cr = rb.rgba8[center_idx + 0u];
    const uint32_t cg = rb.rgba8[center_idx + 1u];
    const uint32_t cb = rb.rgba8[center_idx + 2u];
    std::printf("[METAL PARITY] textured center RGB=(%u,%u,%u)\n", cr, cg, cb);
    CHECK(cg > cr + 40u && cg > cb + 40u, "Center pixel samples uploaded green texture at slot 0");

    // Verify unified inspect_pixel JSON schema on 2D UI overlay, 3D geometry, and sky background.
    bool oob = false;
    const ae::Json j_ui = ae::verify::buildMetalInspectPixelJson(capture, 260, 28, &oob);
    std::printf("[METAL PARITY] UI inspect json=%s\n", j_ui.dump().c_str());
    CHECK(!oob, "UI pixel in bounds");
    CHECK(j_ui.at("schema").asString() == "reify.inspect_pixel/1", "UI query schema == reify.inspect_pixel/1");
    CHECK(j_ui.at("valid").asBool() == true, "UI query valid == true");
    CHECK(j_ui.at("tier").asString() == "T1", "UI query tier == T1");
    CHECK(j_ui.has("provenance") && j_ui.at("provenance").isObject(), "UI query includes provenance block");
    CHECK(j_ui.at("provenance").at("pass_name").asString() == "ui_overlay", "HUD bar attributed as ui_overlay");
    CHECK(!j_ui.at("provenance").at("ui_cmd_index").isNull() && j_ui.at("provenance").at("ui_cmd_index").asInt() == 0,
          "UI provenance ui_cmd_index == 0");
    CHECK(j_ui.at("provenance").at("entity_id").asInt() == 9001, "UI provenance entity_id == 9001");
    CHECK(j_ui.at("provenance").at("cause_event_id").asInt() == 4242, "UI provenance cause_event_id == 4242");
    CHECK(j_ui.at("provenance").at("cause_tick").asInt() == 7, "UI provenance cause_tick == 7");
    CHECK(j_ui.at("provenance").at("cause_attributed").asBool() == true, "UI provenance cause_attributed == true");

    const ae::Json j_3d = ae::verify::buildMetalInspectPixelJson(capture, 160, 90, &oob);
    std::printf("[METAL PARITY] 3D inspect json=%s\n", j_3d.dump().c_str());
    CHECK(!oob, "3D pixel in bounds");
    CHECK(j_3d.at("schema").asString() == "reify.inspect_pixel/1", "3D query schema == reify.inspect_pixel/1");
    CHECK(j_3d.at("provenance").at("pass_name").asString() != "ui_overlay" &&
          j_3d.at("provenance").at("pass_name").asString() != "sky_background",
          "Center box attributed as 3D geometry pass");
    CHECK(!j_3d.at("provenance").at("mesh_id").isNull() && j_3d.at("provenance").at("mesh_id").asInt() == 0,
          "3D provenance mesh_id == 0");
    CHECK(!j_3d.at("provenance").at("material_id").isNull() && j_3d.at("provenance").at("material_id").asInt() == 0,
          "3D provenance material_id == 0");
    CHECK(j_3d.at("provenance").at("entity_id").asInt() == 505, "3D provenance entity_id == 505");
    CHECK(j_3d.at("provenance").at("cause_event_id").asInt() == 888, "3D provenance cause_event_id == 888");
    CHECK(j_3d.at("pixel").at("depth_m").asDouble() > 0.5 && j_3d.at("pixel").at("depth_m").asDouble() < 10.0,
          "3D pixel reconstructs finite positive depth_m");

    const ae::Json j_sky = ae::verify::buildMetalInspectPixelJson(capture, 10, 10, &oob);
    std::printf("[METAL PARITY] Sky inspect json=%s\n", j_sky.dump().c_str());
    CHECK(!oob, "Sky pixel in bounds");
    CHECK(j_sky.at("provenance").at("pass_name").asString() == "sky",
          "Corner pixel attributed as sky");
    CHECK(j_sky.at("provenance").at("mesh_id").isNull(), "Sky provenance mesh_id == null");

    renderer.shutdown();
    fs::remove_all(tmp_dir, ec);
}

} // namespace

int main() {
    test_tier_honesty_and_validation();
    test_zero_based_texture_manifest_and_inspect_parity();

    if (g_failures == 0) {
        std::printf("=== ALL ae_metal_parity_test PASSED (0 failures) ===\n");
        return 0;
    }
    std::fprintf(stderr, "=== ae_metal_parity_test FAILED (%d failures) ===\n", g_failures);
    return 1;
}
