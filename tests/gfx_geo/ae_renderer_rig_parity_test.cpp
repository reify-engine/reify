// tests/gfx_geo/ae_renderer_rig_parity_test.cpp
// Vulkan renderer & visual diagnostic parity verification suite:
//   1. render_batched_views per-view morph weight slicing (no cross-tile overwrite)
//   2. t1_translucent.frag ClusterGridBuf layout parity (local point light illuminates translucent quad)
//   3. Unified ae_rig_pose_v1 evaluation in why-invisible (off-screen rig translation -> OUT_OF_FRUSTUM)
//   4. Unified ae_rig_pose_v1 evaluation in fork-patch:
//      - --no-gpu --fail-on-diff catches rig/morph divergence deterministically & emits null visual metrics
//      - GPU fork-patch catches rig translation & 2D UI text overlay diffs

#include "ae/gfx/t1_renderer.hpp"
#include "ae/gfx/t1_rhi.hpp"
#include "ae/json.hpp"

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <sstream>
#include <string>
#include <sys/wait.h>
#include <vector>

namespace {

using namespace ae::gfx;
namespace fs = std::filesystem;

int g_failures = 0;

#define CHECK(cond, msg)                                                                   \
    do {                                                                                   \
        if (!(cond)) {                                                                     \
            std::fprintf(stderr, "[PARITY FAIL] line %d: %s\n", __LINE__, (msg));          \
            ++g_failures;                                                                  \
        }                                                                                  \
    } while (0)

static void make_trs(float tx, float ty, float tz, float sx, float sy, float sz, float out[16]) {
    std::memset(out, 0, sizeof(float) * 16u);
    out[0] = sx; out[5] = sy; out[10] = sz; out[15] = 1.0f;
    out[12] = tx; out[13] = ty; out[14] = tz;
}

static void make_quad(float hx, float hy, uint32_t mat_id,
                      std::vector<ReifyVertex>& out_v, std::vector<uint32_t>& out_i) {
    out_v.clear();
    out_i.clear();
    const float pts[4][3] = {{-hx, -hy, 0.0f}, {hx, -hy, 0.0f}, {hx, hy, 0.0f}, {-hx, hy, 0.0f}};
    const float uvs[4][2] = {{0.0f, 0.0f}, {1.0f, 0.0f}, {1.0f, 1.0f}, {0.0f, 1.0f}};
    for (int k = 0; k < 4; ++k) {
        ReifyVertex v{};
        v.pos[0] = pts[k][0]; v.pos[1] = pts[k][1]; v.pos[2] = pts[k][2];
        v.u = uvs[k][0]; v.v = uvs[k][1];
        v.norm[0] = 0.0f; v.norm[1] = 0.0f; v.norm[2] = 1.0f;
        v.tangent[0] = 1.0f; v.tangent[1] = 0.0f; v.tangent[2] = 0.0f; v.tangent[3] = 1.0f;
        v.material_index = mat_id;
        v.rough_scale = 1.0f; v.metal_scale = 1.0f; v.ao = 1.0f;
        out_v.push_back(v);
    }
    out_i = {0u, 1u, 2u, 0u, 2u, 3u};
}

static int run_shell_capture(const std::string& cmd, std::string& out_stdout) {
    out_stdout.clear();
    FILE* pipe = ::popen(cmd.c_str(), "r");
    if (!pipe) return -1;
    char buf[4096];
    while (std::fgets(buf, sizeof(buf), pipe) != nullptr) {
        out_stdout.append(buf);
    }
    const int st = ::pclose(pipe);
    if (WIFEXITED(st)) return WEXITSTATUS(st);
    return -1;
}

static std::string read_text_file(const fs::path& p) {
    std::ifstream f(p);
    std::ostringstream ss;
    ss << f.rdbuf();
    return ss.str();
}

static void test_batched_views_morph_slicing(T1VulkanDevice& dev) {
    T1Renderer renderer;
    T1RendererConfig cfg{};
    cfg.width            = 256u;
    cfg.height           = 128u;
    cfg.max_tier         = QualityTier::T1;
    cfg.max_vertices     = 4096u;
    cfg.max_indices      = 8192u;
    cfg.max_instances    = 64u;
    cfg.max_meshes       = 32u;
    cfg.max_materials    = 16u;
    cfg.enable_translucent = false;

    std::string err;
    CHECK(renderer.init(dev, cfg, err), ("batched morph init: " + err).c_str());
    if (g_failures > 0) return;

    T1PbrMaterial mat{};
    mat.base_color_factor[0] = 0.92f;
    mat.base_color_factor[1] = 0.25f;
    mat.base_color_factor[2] = 0.18f;
    mat.base_color_factor[3] = 1.0f;
    mat.pbr_factors[0] = 0.0f;
    mat.pbr_factors[1] = 0.55f;
    const uint32_t mat_id = renderer.register_material(mat);

    // 1-bone skinned quad positioned near the bottom half of the viewport; morph target 0 shifts it +1.8m in Y.
    std::vector<T1SkinBindVertex> bverts(4u);
    const float pts[4][3] = {{-0.55f, -0.95f, 0.0f}, {0.55f, -0.95f, 0.0f},
                             { 0.55f, -0.15f, 0.0f}, {-0.55f, -0.15f, 0.0f}};
    for (uint32_t k = 0u; k < 4u; ++k) {
        bverts[k].pos_u[0] = pts[k][0]; bverts[k].pos_u[1] = pts[k][1]; bverts[k].pos_u[2] = pts[k][2];
        bverts[k].norm_v[0] = 0.0f; bverts[k].norm_v[1] = 0.0f; bverts[k].norm_v[2] = 1.0f;
        bverts[k].tangent[0] = 1.0f; bverts[k].tangent[3] = 1.0f;
        bverts[k].joints[0] = 0u; bverts[k].weights[0] = 1.0f;
        bverts[k].material_index = mat_id;
    }
    const std::vector<uint32_t> indices = {0u, 1u, 2u, 0u, 2u, 3u};
    const uint32_t skin_mesh = renderer.register_skinned_mesh(
        bverts.data(), static_cast<uint32_t>(bverts.size()),
        indices.data(), static_cast<uint32_t>(indices.size()), 1u, &err);
    CHECK(skin_mesh != T1_INVALID_INDEX, ("register_skinned_mesh: " + err).c_str());

    T1MorphTargetDesc mt{};
    mt.name = "shift_up";
    mt.deltas.resize(4u);
    for (auto& d : mt.deltas) {
        d.delta_pos[0] = 0.0f;
        d.delta_pos[1] = 1.35f;
        d.delta_pos[2] = 0.0f;
    }
    CHECK(renderer.set_mesh_morph_targets(skin_mesh, &mt, 1u, &err), ("set_mesh_morph_targets: " + err).c_str());

    AeFrameCameraV3 cam{};
    cam.position[0] = 0.0f; cam.position[1] = 0.0f; cam.position[2] = 3.2f;
    cam.target[0]   = 0.0f; cam.target[1]   = 0.0f; cam.target[2]   = 0.0f;
    cam.up[0]       = 0.0f; cam.up[1]       = 1.0f; cam.up[2]       = 0.0f;
    cam.fov_y_deg   = 50.0f; cam.z_near = 0.1f; cam.z_far = 50.0f;
    cam.width       = 128u; cam.height = 128u; cam.aspect = 1.0f; cam.exposure = 1.0f;

    AeFrameLightV3 sun{};
    sun.direction[0] = 0.0f; sun.direction[1] = -0.25f; sun.direction[2] = -0.96f;
    sun.color[0] = 1.0f; sun.color[1] = 1.0f; sun.color[2] = 1.0f;
    sun.intensity = 3.0f; sun.light_type = 0u;

    auto make_view_rec = [&](float morph_w) {
        T1FrameRecorder rec;
        rec.reset(128u, 128u);
        AeFrameRecorderV3 tbl = rec.make_v3_table();
        tbl.set_camera(&rec, &cam);
        tbl.push_light(&rec, &sun);
        T1DualQuat id_bone{};
        const uint32_t pose_off = rec.push_skin_pose(&id_bone, &id_bone, 1u);
        rec.set_skinned_morph_weights(skin_mesh, &morph_w, 1u, &morph_w);
        AeFrameInstance3DV3 inst{};
        inst.instance_id      = 10u;
        inst.mesh_id          = skin_mesh;
        inst.material_id      = mat_id;
        inst.skin_pose_offset = pose_off;
        inst.flags            = T1_INST_FLAG_CAST_SHADOW | T1_INST_FLAG_RECEIVE_SHADOW;
        make_trs(0.0f, 0.0f, 0.0f, 1.0f, 1.0f, 1.0f, inst.transform);
        make_trs(0.0f, 0.0f, 0.0f, 1.0f, 1.0f, 1.0f, inst.prev_transform);
        tbl.push_instance_3d(&rec, &inst);
        return rec;
    };

    T1FrameRecorder rec_w0 = make_view_rec(0.0f);
    T1FrameRecorder rec_w1 = make_view_rec(1.0f);

    std::vector<T1BatchedViewSpec> views(2u);
    views[0].camera         = cam;
    views[0].vp_x           = 0u;   views[0].vp_y = 0u; views[0].vp_w = 128u; views[0].vp_h = 128u;
    views[0].scene_override = &rec_w0;
    views[1].camera         = cam;
    views[1].vp_x           = 128u; views[1].vp_y = 0u; views[1].vp_w = 128u; views[1].vp_h = 128u;
    views[1].scene_override = &rec_w1;

    T1FrameStats stats{};
    T1ReadbackData rb{};
    CHECK(renderer.render_batched_views(rec_w0, views, true, stats, &rb), "render_batched_views succeeds");
    CHECK(rb.width == 256u && rb.height == 128u, "batched readback dimensions 256x128");

    // Measure vertical centroid of object_id == 10 in left tile (morph=0) vs right tile (morph=1)
    double sum_y_left = 0.0, sum_y_right = 0.0;
    uint32_t cnt_left = 0u, cnt_right = 0u;
    for (uint32_t y = 0u; y < rb.height; ++y) {
        for (uint32_t x = 0u; x < 128u; ++x) {
            if (rb.object_id[static_cast<size_t>(y) * rb.width + x] == 10u) {
                sum_y_left += static_cast<double>(y);
                ++cnt_left;
            }
            if (rb.object_id[static_cast<size_t>(y) * rb.width + (x + 128u)] == 10u) {
                sum_y_right += static_cast<double>(y);
                ++cnt_right;
            }
        }
    }
    CHECK(cnt_left > 50u && cnt_right > 50u, "both batched tiles rendered skinned quad");
    if (cnt_left > 0u && cnt_right > 0u) {
        const double cy_left  = sum_y_left / static_cast<double>(cnt_left);
        const double cy_right = sum_y_right / static_cast<double>(cnt_right);
        std::printf("[PARITY] batched morph centroid Y: tile0(w=0)=%.2f tile1(w=1)=%.2f\n", cy_left, cy_right);
        // Morph +1.35m in +Y shifts screen Y upward (smaller pixel row index).
        CHECK(std::fabs(cy_left - cy_right) > 18.0,
              "tile 0 morph weight (0.0) must not be overwritten by tile 1 morph weight (1.0)");
    }

    renderer.shutdown();
}

static void test_translucent_cluster_lighting(T1VulkanDevice& dev) {
    T1Renderer renderer;
    T1RendererConfig cfg{};
    cfg.width              = 160u;
    cfg.height             = 120u;
    cfg.max_tier           = QualityTier::T1;
    cfg.enable_translucent = true;
    cfg.max_vertices       = 4096u;
    cfg.max_indices        = 8192u;
    cfg.max_instances      = 64u;
    cfg.max_meshes         = 32u;
    cfg.max_materials      = 16u;

    std::string err;
    CHECK(renderer.init(dev, cfg, err), ("translucent cluster init: " + err).c_str());
    if (g_failures > 0) return;

    // Dark opaque backdrop + bright white-tinted translucent glass quad lit ONLY by a red local point light.
    T1PbrMaterial mat_bg{};
    mat_bg.base_color_factor[0] = 0.01f; mat_bg.base_color_factor[1] = 0.01f;
    mat_bg.base_color_factor[2] = 0.01f; mat_bg.base_color_factor[3] = 1.0f;
    mat_bg.pbr_factors[1] = 0.9f;
    const uint32_t bg_mat_id = renderer.register_material(mat_bg);

    T1PbrMaterial mat_glass{};
    mat_glass.base_color_factor[0] = 1.0f; mat_glass.base_color_factor[1] = 1.0f;
    mat_glass.base_color_factor[2] = 1.0f; mat_glass.base_color_factor[3] = 0.65f;
    mat_glass.pbr_factors[0] = 0.0f;
    mat_glass.pbr_factors[1] = 0.35f;
    mat_glass.blend_mode     = T1BlendMode::AlphaBlend;
    mat_glass.flags          = T1_MAT_FLAG_TRANSLUCENT | T1_MAT_FLAG_DOUBLE_SIDED;
    const uint32_t glass_mat_id = renderer.register_material(mat_glass);

    std::vector<ReifyVertex> qv;
    std::vector<uint32_t> qi;
    make_quad(3.0f, 3.0f, bg_mat_id, qv, qi);
    const uint32_t bg_mesh = renderer.register_static_mesh(
        qv.data(), static_cast<uint32_t>(qv.size()), qi.data(), static_cast<uint32_t>(qi.size()), &err);
    make_quad(1.4f, 1.4f, glass_mat_id, qv, qi);
    const uint32_t glass_mesh = renderer.register_static_mesh(
        qv.data(), static_cast<uint32_t>(qv.size()), qi.data(), static_cast<uint32_t>(qi.size()), &err);
    CHECK(bg_mesh != T1_INVALID_INDEX && glass_mesh != T1_INVALID_INDEX, "registered backdrop and translucent quad");

    AeFrameCameraV3 cam{};
    cam.position[0] = 0.0f; cam.position[1] = 0.0f; cam.position[2] = 4.0f;
    cam.target[0]   = 0.0f; cam.target[1]   = 0.0f; cam.target[2]   = 0.0f;
    cam.up[0]       = 0.0f; cam.up[1]       = 1.0f; cam.up[2]       = 0.0f;
    cam.fov_y_deg   = 50.0f; cam.z_near = 0.1f; cam.z_far = 50.0f;
    cam.width       = 160u; cam.height = 120u; cam.aspect = 160.0f / 120.0f; cam.exposure = 1.0f;

    T1SceneAtmosphere dark_atmo{};
    for (int k = 0; k < 3; ++k) {
        dark_atmo.sky_zenith[k]     = 0.0f;
        dark_atmo.sky_horizon[k]    = 0.0f;
        dark_atmo.ambient_sky[k]    = 0.0f;
        dark_atmo.ambient_ground[k] = 0.0f;
        dark_atmo.fog_color[k]      = 0.0f;
    }
    dark_atmo.fog_density = 0.0f;
    dark_atmo.exposure    = 1.0f;

    auto render_scene = [&](bool with_point_light, T1ReadbackData& out_rb) {
        T1FrameRecorder rec;
        rec.reset(160u, 120u);
        rec.set_atmosphere(dark_atmo);
        AeFrameRecorderV3 tbl = rec.make_v3_table();
        tbl.set_camera(&rec, &cam);

        // Zero-intensity directional sun so ONLY the clustered local point light illuminates the quad.
        AeFrameLightV3 sun{};
        sun.direction[0] = 0.0f; sun.direction[1] = -1.0f; sun.direction[2] = 0.0f;
        sun.color[0] = 1.0f; sun.color[1] = 1.0f; sun.color[2] = 1.0f;
        sun.intensity = 0.0f; sun.light_type = 0u;
        tbl.push_light(&rec, &sun);

        if (with_point_light) {
            AeFrameLightV3 pt{};
            pt.position[0] = 0.0f; pt.position[1] = 0.0f; pt.position[2] = 1.5f;
            pt.radius      = 0.1f;
            pt.range       = 10.0f;
            pt.color[0]    = 1.0f; pt.color[1] = 0.25f; pt.color[2] = 0.05f;
            pt.intensity   = 45.0f;
            pt.light_type  = 1u; // point light
            tbl.push_light(&rec, &pt);
        }

        AeFrameInstance3DV3 bg_inst{};
        bg_inst.instance_id = 1u; bg_inst.mesh_id = bg_mesh; bg_inst.material_id = bg_mat_id;
        bg_inst.skin_pose_offset = T1_INVALID_INDEX;
        make_trs(0.0f, 0.0f, -1.0f, 1.0f, 1.0f, 1.0f, bg_inst.transform);
        make_trs(0.0f, 0.0f, -1.0f, 1.0f, 1.0f, 1.0f, bg_inst.prev_transform);
        tbl.push_instance_3d(&rec, &bg_inst);

        AeFrameInstance3DV3 g_inst{};
        g_inst.instance_id = 2u; g_inst.mesh_id = glass_mesh; g_inst.material_id = glass_mat_id;
        g_inst.skin_pose_offset = T1_INVALID_INDEX;
        make_trs(0.0f, 0.0f, 0.0f, 1.0f, 1.0f, 1.0f, g_inst.transform);
        make_trs(0.0f, 0.0f, 0.0f, 1.0f, 1.0f, 1.0f, g_inst.prev_transform);
        tbl.push_instance_3d(&rec, &g_inst);

        T1FrameStats st{};
        CHECK(renderer.render_frame(rec, true, false, st, &out_rb), "translucent render_frame succeeds");
    };

    T1ReadbackData rb_dark{}, rb_lit{};
    render_scene(false, rb_dark);
    render_scene(true, rb_lit);

    const size_t center = (static_cast<size_t>(60u) * 160u + 80u) * 4u;
    const uint32_t dark_r = rb_dark.rgba8[center + 0u];
    const uint32_t lit_r  = rb_lit.rgba8[center + 0u];
    const uint32_t lit_b  = rb_lit.rgba8[center + 2u];
    std::printf("[PARITY] translucent center pixel: dark_r=%u lit_rgb=(%u,%u,%u)\n",
                dark_r, lit_r, uint32_t(rb_lit.rgba8[center + 1u]), lit_b);
    CHECK(lit_r > dark_r + 40u, "clustered local point light must illuminate translucent surface");
    CHECK(lit_r > lit_b + 30u,  "red-orange point light tint preserved on translucent surface");

    renderer.shutdown();
}

static void test_cli_rig_and_fork_patch_parity(const std::string& reify_bin,
                                               const std::string& plugin_base,
                                               const std::string& plugin_rig_moved,
                                               const std::string& plugin_ui_changed,
                                               const std::string& repo_dir) {
    const fs::path tmp_dir = fs::temp_directory_path() / "ae_renderer_rig_parity_cli";
    std::error_code ec;
    fs::remove_all(tmp_dir, ec);
    fs::create_directories(tmp_dir, ec);

    const fs::path glb_src = fs::path(repo_dir) / "examples/v3_playable_3d/actor_rig8.glb";
    CHECK(fs::exists(glb_src), "actor_rig8.glb fixture exists");
    if (!fs::exists(glb_src)) return;

    const fs::path manifest_path = tmp_dir / "scene.json";
    {
        std::ofstream mf(manifest_path);
        mf << "{\n"
           << "  \"schema\": \"reify.scene_manifest/1\",\n"
           << "  \"materials\": [\n"
           << "    { \"id\": 0, \"name\": \"actor\", \"base_color_factor\": [0.2, 0.6, 0.95, 1.0], \"metallic\": 0.1, \"roughness\": 0.4 },\n"
           << "    { \"id\": 1, \"name\": \"floor\", \"base_color_factor\": [0.3, 0.32, 0.35, 1.0], \"metallic\": 0.0, \"roughness\": 0.8 }\n"
           << "  ],\n"
           << "  \"meshes\": [\n"
           << "    { \"id\": 0, \"source\": \"glb\", \"path\": \"" << glb_src.string()
           << "\", \"skinned\": true, \"import_embedded_materials\": false, \"default_material_id\": 0 },\n"
           << "    { \"id\": 1, \"source\": \"procedural\", \"preset\": \"plane\", \"size\": [12.0, 0.1, 12.0], \"default_material_id\": 1 }\n"
           << "  ]\n"
           << "}\n";
    }

    // 1. why-invisible on baseline plugin -> entity 101 is VISIBLE
    {
        const fs::path out_json = tmp_dir / "why_base.json";
        std::string stdout_s;
        const std::string cmd = "\"" + reify_bin + "\" why-invisible --game \"" + plugin_base +
                                "\" --assets \"" + manifest_path.string() +
                                "\" --entity 101 --tick 1 --width 320 --height 180 --out \"" +
                                out_json.string() + "\" 2>&1";
        const int rc = run_shell_capture(cmd, stdout_s);
        CHECK(rc == 0, ("why-invisible baseline rc==0: " + stdout_s).c_str());
        if (fs::exists(out_json)) {
            ae::Json doc = ae::Json::parse(read_text_file(out_json));
            CHECK(doc.isObject() && doc.has("visible") && doc["visible"].asBool() == true,
                  "baseline actor 101 reported visible=true");
        }
    }

    // 2. why-invisible on rig-moved plugin -> entity 101 moved +50m off-screen via ae_rig_pose_v1 => NOT VISIBLE / OUT_OF_FRUSTUM
    {
        const fs::path out_json = tmp_dir / "why_moved.json";
        std::string stdout_s;
        const std::string cmd = "\"" + reify_bin + "\" why-invisible --game \"" + plugin_rig_moved +
                                "\" --assets \"" + manifest_path.string() +
                                "\" --entity 101 --tick 1 --width 320 --height 180 --out \"" +
                                out_json.string() + "\" 2>&1";
        const int rc = run_shell_capture(cmd, stdout_s);
        CHECK(rc == 0, ("why-invisible rig-moved rc==0: " + stdout_s).c_str());
        if (fs::exists(out_json)) {
            const std::string raw = read_text_file(out_json);
            ae::Json doc = ae::Json::parse(raw);
            CHECK(doc.isObject() && doc.has("visible") && doc["visible"].asBool() == false,
                  ("rig-moved actor 101 reported visible=false: " + raw).c_str());
            if (doc.has("reason") && doc["reason"].isString()) {
                const std::string cause = doc["reason"].asString();
                std::printf("[PARITY] why-invisible rig-moved reason=%s\n", cause.c_str());
                CHECK(cause == "OUT_OF_FRUSTUM" || cause == "FRUSTUM_CULLED",
                      ("rig-moved actor 101 reason is frustum cull, got: " + cause).c_str());
            } else if (doc.has("primary_cause") && doc["primary_cause"].isString()) {
                const std::string cause = doc["primary_cause"].asString();
                std::printf("[PARITY] why-invisible rig-moved primary_cause=%s\n", cause.c_str());
                CHECK(cause == "OUT_OF_FRUSTUM" || cause == "FRUSTUM_CULLED",
                      ("rig-moved actor 101 primary_cause is frustum cull, got: " + cause).c_str());
            } else {
                CHECK(false, ("why-invisible output contains reason/primary_cause: " + raw).c_str());
            }
        }
    }

    // 3. fork-patch --no-gpu --fail-on-diff on baseline vs rig-moved:
    //    - Must return non-zero (caught rig/morph divergence even with identical state_hash!)
    //    - Must report identical=false, rig_pose in first_divergent_channels, rig_pose_diff != null
    //    - Must emit JSON null (not fake 0/99) for visual metrics when UNOBSERVED
    {
        const fs::path out_dir = tmp_dir / "fp_nogpu";
        std::string stdout_s;
        const std::string cmd = "\"" + reify_bin + "\" fork-patch --before \"" + plugin_base +
                                "\" --after \"" + plugin_rig_moved +
                                "\" --assets \"" + manifest_path.string() +
                                "\" --window 4 --no-gpu --fail-on-diff --out \"" +
                                out_dir.string() + "\" 2>&1";
        const int rc = run_shell_capture(cmd, stdout_s);
        CHECK(rc != 0, "fork-patch --no-gpu --fail-on-diff exits non-zero on rig_pose divergence");
        const fs::path fp_json = out_dir / "fork_patch.json";
        CHECK(fs::exists(fp_json), "fork_patch.json emitted in --no-gpu mode");
        if (fs::exists(fp_json)) {
            const std::string raw = read_text_file(fp_json);
            ae::Json doc = ae::Json::parse(raw);
            CHECK(doc.isObject() && doc.has("identical") && doc["identical"].asBool() == false,
                  "fork-patch --no-gpu reports identical=false for rig_pose diff");
            CHECK(doc.has("diff") && doc["diff"].has("rig_pose_diff") && !doc["diff"]["rig_pose_diff"].isNull(),
                  "fork-patch --no-gpu populates diff.rig_pose_diff");
            CHECK(doc.has("render_source") && doc["render_source"].asString() == "UNOBSERVED",
                  "fork-patch --no-gpu reports render_source=UNOBSERVED");
            CHECK(doc.has("mae_rgb8") && doc["mae_rgb8"].isNull() &&
                  doc.has("psnr_db") && doc["psnr_db"].isNull() &&
                  doc.has("changed_object_id_pixels") && doc["changed_object_id_pixels"].isNull() &&
                  doc.has("pixel_diff_bbox") && doc["pixel_diff_bbox"].isNull(),
                  "unobserved visual metrics are JSON null, not fake 0/99");
        }
    }

    // 4. GPU fork-patch on baseline vs rig-moved: must observe real pixel & object_id differences!
    {
        const fs::path out_dir = tmp_dir / "fp_gpu_rig";
        std::string stdout_s;
        const std::string cmd = "\"" + reify_bin + "\" fork-patch --before \"" + plugin_base +
                                "\" --after \"" + plugin_rig_moved +
                                "\" --assets \"" + manifest_path.string() +
                                "\" --window 2 --width 320 --height 180 --out \"" +
                                out_dir.string() + "\" 2>&1";
        const int rc = run_shell_capture(cmd, stdout_s);
        CHECK(rc == 0, ("fork-patch GPU rig rc==0: " + stdout_s).c_str());
        const fs::path fp_json = out_dir / "fork_patch.json";
        if (fs::exists(fp_json)) {
            ae::Json doc = ae::Json::parse(read_text_file(fp_json));
            CHECK(doc["identical"].asBool() == false, "GPU fork-patch reports identical=false on rig translation");
            CHECK(doc["render_source"].asString() == "GPU_REAL", "GPU fork-patch reports GPU_REAL");
            const int64_t changed_oid = doc["changed_object_id_pixels"].asInt();
            std::printf("[PARITY] GPU fork-patch rig changed_object_id_pixels=%lld\n",
                        static_cast<long long>(changed_oid));
            CHECK(changed_oid > 50, "GPU fork-patch sees actor disappearing when rig translates off-screen");
        }
    }

    // 5. GPU fork-patch on baseline vs UI-text-changed: must render 2D UI text and observe color-only pixel diff!
    {
        const fs::path out_dir = tmp_dir / "fp_gpu_ui";
        std::string stdout_s;
        const std::string cmd = "\"" + reify_bin + "\" fork-patch --before \"" + plugin_base +
                                "\" --after \"" + plugin_ui_changed +
                                "\" --assets \"" + manifest_path.string() +
                                "\" --window 2 --width 640 --height 360 --out \"" +
                                out_dir.string() + "\" 2>&1";
        const int rc = run_shell_capture(cmd, stdout_s);
        CHECK(rc == 0, ("fork-patch GPU UI text rc==0: " + stdout_s).c_str());
        const fs::path fp_json = out_dir / "fork_patch.json";
        if (fs::exists(fp_json)) {
            ae::Json doc = ae::Json::parse(read_text_file(fp_json));
            const int64_t color_changed = doc["color_only_changed_pixels"].asInt();
            const double mae = doc["mae_rgb8"].asDouble();
            std::printf("[PARITY] GPU fork-patch UI text color_only_changed_pixels=%lld mae=%.4f\n",
                        static_cast<long long>(color_changed), mae);
            CHECK(color_changed > 20 && mae > 0.0,
                  "GPU fork-patch renders 2D UI text overlay and detects text change");
        }
    }

    fs::remove_all(tmp_dir, ec);
}

} // namespace

int main(int argc, char** argv) {
    std::string reify_bin;
    std::string plugin_base;
    std::string plugin_rig_moved;
    std::string plugin_ui_changed;
    std::string repo_dir;

    for (int i = 1; i < argc; ++i) {
        if (std::strcmp(argv[i], "--reify") == 0 && i + 1 < argc) reify_bin = argv[++i];
        else if (std::strcmp(argv[i], "--plugin-base") == 0 && i + 1 < argc) plugin_base = argv[++i];
        else if (std::strcmp(argv[i], "--plugin-rig-moved") == 0 && i + 1 < argc) plugin_rig_moved = argv[++i];
        else if (std::strcmp(argv[i], "--plugin-ui-changed") == 0 && i + 1 < argc) plugin_ui_changed = argv[++i];
        else if (std::strcmp(argv[i], "--repo") == 0 && i + 1 < argc) repo_dir = argv[++i];
    }

    T1VulkanDevice dev;
    T1DeviceConfig dcfg{};
    dcfg.enable_validation = false;
    std::string err;
    CHECK(dev.init(dcfg, err), ("Vulkan init: " + err).c_str());
    if (g_failures == 0) {
        test_batched_views_morph_slicing(dev);
        test_translucent_cluster_lighting(dev);
        dev.shutdown();
    }

    if (!reify_bin.empty() && !plugin_base.empty() && !plugin_rig_moved.empty() &&
        !plugin_ui_changed.empty() && !repo_dir.empty()) {
        test_cli_rig_and_fork_patch_parity(reify_bin, plugin_base, plugin_rig_moved, plugin_ui_changed, repo_dir);
    }

    if (g_failures == 0) {
        std::printf("=== ALL ae_renderer_rig_parity_test PASSED (0 failures) ===\n");
        return 0;
    }
    std::fprintf(stderr, "=== ae_renderer_rig_parity_test FAILED (%d failures) ===\n", g_failures);
    return 1;
}
