// tests/gfx/ae_v011_gfx_light_shader_test.cpp
// Reify graphics lighting & custom shader synthetic verification suite:
//   Case A: Zero-implicit-sun dark room (0 directional, 0 local, 0 ambient -> floor luma <= 1)
//   Case B: Point light local shadow atlas occlusion + opt-out + 2-run 0-bit SHA-256 determinism
//   Case C: Spot light local shadow atlas occlusion + cone cutoff + 2-run 0-bit SHA-256 determinism
//   Case D (macOS Metal): Custom MSL material shader slots (SurfacePbr + UnlitColor + param hot-update
//           + fail-closed diagnostics) and custom full-screen post-process pass (PostTonemapBeforeUi
//           + PreTonemapHdr + 2D UI overlay isolation)

#include "ae/abi_v3.h"
#include "ae/gfx/t1_types.hpp"

#if defined(__APPLE__)
#include "ae/gfx/t1_metal.hpp"
#else
#include "ae/gfx/t1_renderer.hpp"
#include "ae/gfx/t1_rhi.hpp"
#endif

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

namespace {

using namespace ae::gfx;

constexpr uint32_t kTestW = 640u;
constexpr uint32_t kTestH = 360u;

struct SimpleMesh {
    std::vector<ReifyVertex> verts;
    std::vector<uint32_t>    indices;
};

SimpleMesh make_box_mesh(float half_x, float half_y, float half_z) {
    SimpleMesh m;
    struct Face {
        float n[3];
        float t[3];
        float v[4][3];
    };
    const Face faces[6] = {
        // +Y (top)
        {{ 0,  1,  0}, { 1, 0,  0}, {{-half_x,  half_y,  half_z}, { half_x,  half_y,  half_z}, { half_x,  half_y, -half_z}, {-half_x,  half_y, -half_z}}},
        // -Y (bottom)
        {{ 0, -1,  0}, { 1, 0,  0}, {{-half_x, -half_y, -half_z}, { half_x, -half_y, -half_z}, { half_x, -half_y,  half_z}, {-half_x, -half_y,  half_z}}},
        // +Z (front)
        {{ 0,  0,  1}, { 1, 0,  0}, {{-half_x, -half_y,  half_z}, { half_x, -half_y,  half_z}, { half_x,  half_y,  half_z}, {-half_x,  half_y,  half_z}}},
        // -Z (back)
        {{ 0,  0, -1}, {-1, 0,  0}, {{ half_x, -half_y, -half_z}, {-half_x, -half_y, -half_z}, {-half_x,  half_y, -half_z}, { half_x,  half_y, -half_z}}},
        // +X (right)
        {{ 1,  0,  0}, { 0, 0, -1}, {{ half_x, -half_y,  half_z}, { half_x, -half_y, -half_z}, { half_x,  half_y, -half_z}, { half_x,  half_y,  half_z}}},
        // -X (left)
        {{-1,  0,  0}, { 0, 0,  1}, {{-half_x, -half_y, -half_z}, {-half_x, -half_y,  half_z}, {-half_x,  half_y,  half_z}, {-half_x,  half_y, -half_z}}},
    };
    const float uvs[4][2] = {{0.0f, 0.0f}, {1.0f, 0.0f}, {1.0f, 1.0f}, {0.0f, 1.0f}};
    for (int f = 0; f < 6; ++f) {
        const uint32_t base = static_cast<uint32_t>(m.verts.size());
        for (int i = 0; i < 4; ++i) {
            ReifyVertex rv{};
            rv.pos[0] = faces[f].v[i][0];
            rv.pos[1] = faces[f].v[i][1];
            rv.pos[2] = faces[f].v[i][2];
            rv.u      = uvs[i][0];
            rv.norm[0] = faces[f].n[0];
            rv.norm[1] = faces[f].n[1];
            rv.norm[2] = faces[f].n[2];
            rv.v       = uvs[i][1];
            rv.tangent[0] = faces[f].t[0];
            rv.tangent[1] = faces[f].t[1];
            rv.tangent[2] = faces[f].t[2];
            rv.tangent[3] = 1.0f;
            rv.material_index = 0u;
            rv.rough_scale    = 1.0f;
            rv.metal_scale    = 1.0f;
            rv.ao             = 1.0f;
            m.verts.push_back(rv);
        }
        m.indices.push_back(base + 0u);
        m.indices.push_back(base + 1u);
        m.indices.push_back(base + 2u);
        m.indices.push_back(base + 0u);
        m.indices.push_back(base + 2u);
        m.indices.push_back(base + 3u);
    }
    return m;
}

void set_translation_mat4(float out[16], float tx, float ty, float tz) {
    std::memset(out, 0, sizeof(float) * 16u);
    out[0] = 1.0f;
    out[5] = 1.0f;
    out[10] = 1.0f;
    out[15] = 1.0f;
    out[12] = tx;
    out[13] = ty;
    out[14] = tz;
}

AeFrameCameraV3 make_test_camera() {
    AeFrameCameraV3 cam{};
    cam.position[0] = 0.0f;
    cam.position[1] = 8.0f;
    cam.position[2] = 10.5f;
    cam.fov_y_deg   = 45.0f;
    cam.target[0]   = 0.0f;
    cam.target[1]   = 0.5f;
    cam.target[2]   = 0.0f;
    cam.z_near      = 0.1f;
    cam.up[0]       = 0.0f;
    cam.up[1]       = 1.0f;
    cam.up[2]       = 0.0f;
    cam.z_far       = 100.0f;
    cam.width       = kTestW;
    cam.height      = kTestH;
    cam.aspect      = static_cast<float>(kTestW) / static_cast<float>(kTestH);
    cam.exposure    = 1.0f;
    return cam;
}

T1SceneAtmosphere make_dark_atmosphere() {
    T1SceneAtmosphere atm{};
    atm.sky_horizon[0] = atm.sky_horizon[1] = atm.sky_horizon[2] = 0.0f;
    atm.sky_zenith[0]  = atm.sky_zenith[1]  = atm.sky_zenith[2]  = 0.0f;
    atm.fog_color[0]   = atm.fog_color[1]   = atm.fog_color[2]   = 0.0f;
    atm.fog_density    = 0.0f;
    atm.ambient_ground[0] = atm.ambient_ground[1] = atm.ambient_ground[2] = 0.0f;
    atm.ambient_sky[0]    = atm.ambient_sky[1]    = atm.ambient_sky[2]    = 0.0f;
    atm.exposure          = 1.0f;
    atm.cloud_strength    = 0.0f;
    atm.sun_disc_strength = 0.0f;
    atm.sharpen_strength  = 0.0f;
    atm.gi_strength       = 0.0f;
    atm.vol_scattering    = 0.0f;
    return atm;
}

AeFrameInstance3DV3 make_instance(uint32_t id, uint32_t mesh_id, uint32_t mat_id,
                                  float tx, float ty, float tz, bool cast_shadow = true) {
    AeFrameInstance3DV3 inst{};
    inst.instance_id      = id;
    inst.generation       = 1u;
    inst.mesh_id          = mesh_id;
    inst.material_id      = mat_id;
    set_translation_mat4(inst.transform, tx, ty, tz);
    set_translation_mat4(inst.prev_transform, tx, ty, tz);
    inst.skin_pose_offset = T1_INVALID_INDEX;
    inst.flags            = (cast_shadow ? T1_INST_FLAG_CAST_SHADOW : 0u) | T1_INST_FLAG_RECEIVE_SHADOW;
    return inst;
}

AeFrameLightV3 make_point_light() {
    AeFrameLightV3 l{};
    l.position[0]  = -2.5f;
    l.position[1]  = 3.0f;
    l.position[2]  = 0.0f;
    l.radius       = 0.25f;
    l.direction[0] = 0.0f;
    l.direction[1] = -1.0f;
    l.direction[2] = 0.0f;
    l.range        = 20.0f;
    l.color[0]     = 1.0f;
    l.color[1]     = 1.0f;
    l.color[2]     = 1.0f;
    l.intensity    = 55.0f;
    l.light_type   = 1u; // point
    l.cos_inner    = 0.9f;
    l.cos_outer    = 0.8f;
    l.volumetric   = 0.0f;
    return l;
}

AeFrameLightV3 make_spot_light() {
    AeFrameLightV3 l{};
    l.position[0]  = -2.5f;
    l.position[1]  = 4.0f;
    l.position[2]  = 0.0f;
    l.radius       = 0.20f;
    // Aim from (-2.5, 4.0, 0.0) toward (0.0, 0.0, 0.0)
    const float dx = 2.5f, dy = -4.0f, dz = 0.0f;
    const float inv_len = 1.0f / std::sqrt(dx * dx + dy * dy + dz * dz);
    l.direction[0] = dx * inv_len;
    l.direction[1] = dy * inv_len;
    l.direction[2] = dz * inv_len;
    l.range        = 20.0f;
    l.color[0]     = 1.0f;
    l.color[1]     = 1.0f;
    l.color[2]     = 1.0f;
    l.intensity    = 75.0f;
    l.light_type   = 2u; // spot
    l.cos_inner    = std::cos(32.0f * 3.14159265f / 180.0f);
    l.cos_outer    = std::cos(42.0f * 3.14159265f / 180.0f);
    l.volumetric   = 0.0f;
    return l;
}

struct RgbSample {
    double r    = 0.0;
    double g    = 0.0;
    double b    = 0.0;
    double luma = 0.0;
};

RgbSample sample_box_3x3(const T1ReadbackData& rb, int cx, int cy) {
    RgbSample s{};
    int count = 0;
    for (int dy = -1; dy <= 1; ++dy) {
        for (int dx = -1; dx <= 1; ++dx) {
            const int px = cx + dx;
            const int py = cy + dy;
            if (px < 0 || py < 0 || px >= static_cast<int>(rb.width) || py >= static_cast<int>(rb.height)) {
                continue;
            }
            const size_t idx = (static_cast<size_t>(py) * rb.width + static_cast<size_t>(px)) * 4u;
            const double r = static_cast<double>(rb.rgba8[idx + 0u]);
            const double g = static_cast<double>(rb.rgba8[idx + 1u]);
            const double b = static_cast<double>(rb.rgba8[idx + 2u]);
            s.r += r;
            s.g += g;
            s.b += b;
            s.luma += 0.2126 * r + 0.7152 * g + 0.0722 * b;
            ++count;
        }
    }
    if (count > 0) {
        s.r /= count;
        s.g /= count;
        s.b /= count;
        s.luma /= count;
    }
    return s;
}

#if !defined(__APPLE__)
bool project_world_to_pixel_vk(const float vp[16], uint32_t w, uint32_t h,
                               const float world_pos[3], int& out_px, int& out_py) {
    const float cx = vp[0] * world_pos[0] + vp[4] * world_pos[1] + vp[8]  * world_pos[2] + vp[12];
    const float cy = vp[1] * world_pos[0] + vp[5] * world_pos[1] + vp[9]  * world_pos[2] + vp[13];
    const float cw = vp[3] * world_pos[0] + vp[7] * world_pos[1] + vp[11] * world_pos[2] + vp[15];
    if (cw <= 1e-5f) return false;
    const float ndc_x = cx / cw;
    const float ndc_y = cy / cw;
    if (ndc_x < -1.0f || ndc_x > 1.0f || ndc_y < -1.0f || ndc_y > 1.0f) return false;
    // Vulkan projection flips Y (proj[5] < 0), so NDC y = -1 maps to top pixel y = 0.
    out_px = static_cast<int>(std::floor((ndc_x * 0.5f + 0.5f) * static_cast<float>(w)));
    out_py = static_cast<int>(std::floor((ndc_y * 0.5f + 0.5f) * static_cast<float>(h)));
    return out_px >= 0 && out_py >= 0 && out_px < static_cast<int>(w) && out_py < static_cast<int>(h);
}
#endif

bool check_true(bool cond, const char* msg) {
    if (!cond) {
        std::fprintf(stderr, "[FAIL] %s\n", msg);
        return false;
    }
    return true;
}

// =========================================================================
// macOS Metal Verification Suite (Cases A, B, C, D)
// =========================================================================
#if defined(__APPLE__)

int run_metal_tests() {
    bool ok = true;

    // Static default check on T1FrameUbo
    {
        T1FrameUbo default_ubo{};
        ok &= check_true(default_ubo.sun_dir[3] == 0.0f, "T1FrameUbo default sun_dir.w must be 0.0f");
    }

    T1MetalRenderer renderer;
    T1MetalConfig cfg{};
    cfg.width                   = kTestW;
    cfg.height                  = kTestH;
    cfg.csm_resolution          = 1024u;
    cfg.local_shadow_atlas_res  = 4096u;
    cfg.local_shadow_tile_res   = 512u;
    cfg.max_local_shadow_views  = 64u;
    cfg.max_instances           = 256u;
    cfg.max_meshes              = 64u;
    cfg.max_materials           = 64u;
    cfg.max_ui_cmds             = 256u;
    cfg.frames_in_flight        = 3u;
    cfg.enable_memoryless_gbuffer = true;

    std::string err;
    if (!renderer.init(cfg, err)) {
        std::fprintf(stderr, "[FAIL] T1MetalRenderer::init failed: %s\n", err.c_str());
        return 1;
    }
    renderer.set_compute_sha256_on_readback(true);

    const SimpleMesh floor_geo = make_box_mesh(12.0f, 0.05f, 12.0f);
    const SimpleMesh box_geo   = make_box_mesh(1.0f, 1.0f, 1.0f);
    const uint32_t floor_mesh  = renderer.register_static_mesh(
        floor_geo.verts.data(), static_cast<uint32_t>(floor_geo.verts.size()),
        floor_geo.indices.data(), static_cast<uint32_t>(floor_geo.indices.size()));
    const uint32_t box_mesh = renderer.register_static_mesh(
        box_geo.verts.data(), static_cast<uint32_t>(box_geo.verts.size()),
        box_geo.indices.data(), static_cast<uint32_t>(box_geo.indices.size()));

    T1PbrMaterial matte_white{};
    matte_white.base_color_factor[0] = 0.85f;
    matte_white.base_color_factor[1] = 0.85f;
    matte_white.base_color_factor[2] = 0.85f;
    matte_white.base_color_factor[3] = 1.0f;
    matte_white.pbr_factors[0]       = 0.0f;  // metallic
    matte_white.pbr_factors[1]       = 0.85f; // roughness
    const uint32_t floor_mat         = renderer.register_material(matte_white);

    T1PbrMaterial box_mat = matte_white;
    box_mat.base_color_factor[0] = 0.65f;
    box_mat.base_color_factor[1] = 0.65f;
    box_mat.base_color_factor[2] = 0.65f;
    const uint32_t occluder_mat  = renderer.register_material(box_mat);

    const AeFrameCameraV3 cam = make_test_camera();
    float view[16], proj[16], vp[16], inv_vp[16];
    T1MetalRenderer::compute_camera_matrices(cam, view, proj, vp, inv_vp);

    auto project = [&](float wx, float wy, float wz, int& px, int& py) -> bool {
        const float p[3] = {wx, wy, wz};
        return T1MetalRenderer::project_world_to_pixel(vp, kTestW, kTestH, p, px, py);
    };

    const auto build_base_scene = [&](T1MetalFrameRecorder& rec) {
        rec.reset(kTestW, kTestH);
        rec.set_atmosphere(make_dark_atmosphere());
        rec.set_csm_enabled(true);
        rec.set_local_shadows_enabled(true);
        rec.set_sscs_enabled(false);
        const AeFrameRecorderV3 v3 = rec.make_v3_table();
        v3.set_camera(&rec, &cam);
        const AeFrameInstance3DV3 floor_inst = make_instance(1u, floor_mesh, floor_mat, 0.0f, -0.05f, 0.0f, false);
        const AeFrameInstance3DV3 box_inst   = make_instance(2u, box_mesh, occluder_mat, 0.0f, 1.0f, 0.0f, true);
        v3.push_instance_3d(&rec, &floor_inst);
        v3.push_instance_3d(&rec, &box_inst);
    };

    // ---------------------------------------------------------------------
    // Case A: Zero-Implicit-Sun Dark Room
    // ---------------------------------------------------------------------
    {
        T1MetalFrameRecorder rec;
        build_base_scene(rec);
        T1FrameStats st{};
        T1ReadbackData rb{};
        ok &= check_true(renderer.render_frame(rec, true, st, &rb), "Metal Case A render_frame");
        ok &= check_true(st.nan_inf_count == 0u, "Metal Case A nan_inf_count == 0");

        int lit_px = 0, lit_py = 0, corner_px = 0, corner_py = 0;
        ok &= check_true(project(-2.5f, 0.0f, 0.0f, lit_px, lit_py), "Metal Case A project center");
        ok &= check_true(project(3.5f, 0.0f, 3.0f, corner_px, corner_py), "Metal Case A project corner");
        const RgbSample s_center = sample_box_3x3(rb, lit_px, lit_py);
        const RgbSample s_corner = sample_box_3x3(rb, corner_px, corner_py);
        std::printf("[Metal Case A] Dark room luma: center=%.2f corner=%.2f\n", s_center.luma, s_corner.luma);
        ok &= check_true(s_center.luma <= 1.0 && s_corner.luma <= 1.0,
                         "Metal Case A dark room floor must have luma <= 1.0");
    }

    // ---------------------------------------------------------------------
    // Case B: Point Light Shadow Occlusion + Opt-Out + 2-Run Determinism
    // ---------------------------------------------------------------------
    {
        T1MetalFrameRecorder rec;
        build_base_scene(rec);
        const AeFrameLightV3 pt = make_point_light();
        const AeFrameRecorderV3 v3 = rec.make_v3_table();
        v3.push_light(&rec, &pt); // Default C ABI path: casts shadows by default!

        T1FrameStats st1{}, st2{};
        T1ReadbackData rb1{}, rb2{};
        ok &= check_true(renderer.render_frame(rec, true, st1, &rb1), "Metal Case B run1 render_frame");
        ok &= check_true(renderer.render_frame(rec, true, st2, &rb2), "Metal Case B run2 render_frame");
        ok &= check_true(st1.nan_inf_count == 0u && st2.nan_inf_count == 0u, "Metal Case B nan_inf_count == 0");
        ok &= check_true(!st1.frame_sha256.empty() && st1.frame_sha256 == st2.frame_sha256,
                         "Metal Case B 2-run 0-bit frame_sha256 match");

        int lit_px = 0, lit_py = 0, occ_px = 0, occ_py = 0;
        ok &= check_true(project(-2.5f, 0.0f, 0.0f, lit_px, lit_py), "Metal Case B project lit");
        ok &= check_true(project(2.0f, 0.0f, 0.0f, occ_px, occ_py), "Metal Case B project occ");
        const RgbSample s_lit = sample_box_3x3(rb1, lit_px, lit_py);
        const RgbSample s_occ = sample_box_3x3(rb1, occ_px, occ_py);

        // Opt-out check: push_light(pt, false) restores brightness on occluded floor
        T1MetalFrameRecorder rec_noshadow;
        build_base_scene(rec_noshadow);
        rec_noshadow.push_light(pt, false);
        T1FrameStats st_ns{};
        T1ReadbackData rb_ns{};
        ok &= check_true(renderer.render_frame(rec_noshadow, true, st_ns, &rb_ns), "Metal Case B opt-out render");
        const RgbSample s_occ_noshadow = sample_box_3x3(rb_ns, occ_px, occ_py);

        std::printf("[Metal Case B] Point shadow: lit=%.2f occ=%.2f occ_optout=%.2f sha=%s\n",
                    s_lit.luma, s_occ.luma, s_occ_noshadow.luma, st1.frame_sha256.substr(0, 16).c_str());
        ok &= check_true(s_lit.luma > 100.0, "Metal Case B lit floor luma > 100");
        ok &= check_true(s_occ.luma < 25.0 && s_occ.luma < 0.20 * s_lit.luma,
                         "Metal Case B occluded floor luma < 25 and < 20% of lit");
        ok &= check_true(s_occ_noshadow.luma > 80.0,
                         "Metal Case B opt-out cast_shadows=false restores bright occluded floor");
    }

    // ---------------------------------------------------------------------
    // Case C: Spot Light Shadow Occlusion + Cone Cutoff + 2-Run Determinism
    // ---------------------------------------------------------------------
    {
        T1MetalFrameRecorder rec;
        build_base_scene(rec);
        const AeFrameLightV3 sp = make_spot_light();
        const AeFrameRecorderV3 v3 = rec.make_v3_table();
        v3.push_light(&rec, &sp);

        T1FrameStats st1{}, st2{};
        T1ReadbackData rb1{}, rb2{};
        ok &= check_true(renderer.render_frame(rec, true, st1, &rb1), "Metal Case C run1 render_frame");
        ok &= check_true(renderer.render_frame(rec, true, st2, &rb2), "Metal Case C run2 render_frame");
        ok &= check_true(st1.nan_inf_count == 0u && st2.nan_inf_count == 0u, "Metal Case C nan_inf_count == 0");
        ok &= check_true(!st1.frame_sha256.empty() && st1.frame_sha256 == st2.frame_sha256,
                         "Metal Case C 2-run 0-bit frame_sha256 match");

        int lit_px = 0, lit_py = 0, occ_px = 0, occ_py = 0, out_px = 0, out_py = 0;
        ok &= check_true(project(-2.0f, 0.0f, 0.0f, lit_px, lit_py), "Metal Case C project lit");
        ok &= check_true(project(1.8f, 0.0f, 0.0f, occ_px, occ_py), "Metal Case C project occ");
        ok &= check_true(project(-5.5f, 0.0f, 0.0f, out_px, out_py), "Metal Case C project outside");
        const RgbSample s_lit = sample_box_3x3(rb1, lit_px, lit_py);
        const RgbSample s_occ = sample_box_3x3(rb1, occ_px, occ_py);
        const RgbSample s_out = sample_box_3x3(rb1, out_px, out_py);

        std::printf("[Metal Case C] Spot shadow: lit=%.2f occ=%.2f outside=%.2f sha=%s\n",
                    s_lit.luma, s_occ.luma, s_out.luma, st1.frame_sha256.substr(0, 16).c_str());
        ok &= check_true(s_lit.luma > 100.0, "Metal Case C lit in-cone floor luma > 100");
        ok &= check_true(s_occ.luma < 25.0 && s_occ.luma < 0.20 * s_lit.luma,
                         "Metal Case C occluded in-cone floor luma < 25 and < 20% of lit");
        ok &= check_true(s_out.luma <= 2.0, "Metal Case C out-of-cone floor luma <= 2");
    }

    // ---------------------------------------------------------------------
    // Case D: Custom Material Shader Slots + Custom Full-Screen Post Pass + 2D UI Isolation
    // ---------------------------------------------------------------------
    {
        // D1: Fail-closed diagnostics on invalid MSL / invalid slot IDs
        std::string diag;
        T1CustomMaterialShaderDesc bad_mat{};
        bad_mat.msl_source = "T1CustomSurface eval_custom_surface(BROKEN_SYNTAX { return ; }";
        ok &= check_true(!renderer.set_custom_material_shader(1u, bad_mat, &diag),
                         "Metal Case D1 invalid custom material MSL returns false");
        ok &= check_true(!diag.empty(), "Metal Case D1 invalid custom material populates out_error");
        ok &= check_true(!renderer.has_custom_material_shader(1u),
                         "Metal Case D1 failed slot remains inactive");

        diag.clear();
        ok &= check_true(!renderer.set_custom_material_shader(0u, bad_mat, &diag) && !diag.empty(),
                         "Metal Case D1 slot 0 rejected");
        diag.clear();
        ok &= check_true(!renderer.set_custom_material_shader(T1_MAX_CUSTOM_MATERIAL_SLOTS + 1u, bad_mat, &diag) &&
                         !diag.empty(),
                         "Metal Case D1 out-of-range slot rejected");

        diag.clear();
        T1CustomFullscreenPassDesc bad_fs{};
        bad_fs.msl_source = "float4 eval_custom_fullscreen(INVALID SYNTAX";
        ok &= check_true(!renderer.set_custom_fullscreen_pass(bad_fs, &diag),
                         "Metal Case D1 invalid fullscreen pass MSL returns false");
        ok &= check_true(!diag.empty(), "Metal Case D1 invalid fullscreen pass populates out_error");
        ok &= check_true(!renderer.has_custom_fullscreen_pass(),
                         "Metal Case D1 failed fullscreen pass remains inactive");

        // D2: Register SurfacePbr custom material shader slot 1 + verify color, hot-param update, and shadow casting
        T1CustomMaterialShaderDesc custom_pbr{};
        custom_pbr.mode = T1CustomMaterialMode::SurfacePbr;
        custom_pbr.label = "test_procedural_surface";
        custom_pbr.msl_source = R"MSL(
T1CustomSurface eval_custom_surface(
    T1CustomVertexIn in,
    constant T1FrameUbo& frame_ubo,
    constant T1CustomUserParams& params,
    texture2d<float> custom_tex,
    sampler custom_samp)
{
    (void)frame_ubo;
    (void)custom_tex;
    (void)custom_samp;
    T1CustomSurface s;
    s.albedo    = params.user_params[0].rgb;
    s.normal    = normalize(in.world_normal);
    s.roughness = clamp(params.user_params[0].a, 0.05f, 1.0f);
    s.metallic  = 0.0f;
    s.emissive  = float3(0.0f);
    s.ao        = 1.0f;
    s.alpha     = 1.0f;
    return s;
}
)MSL";
        diag.clear();
        ok &= check_true(renderer.set_custom_material_shader(1u, custom_pbr, &diag),
                         "Metal Case D2 set_custom_material_shader(1) succeeds");
        if (!diag.empty()) {
            std::fprintf(stderr, "Metal Case D2 compile diag: %s\n", diag.c_str());
        }
        ok &= check_true(renderer.has_custom_material_shader(1u), "Metal Case D2 slot 1 active");

        T1PbrMaterial green_custom_mat{};
        green_custom_mat.custom_shader_slot = 1u;
        green_custom_mat.custom_params[0]   = 0.08f; // R
        green_custom_mat.custom_params[1]   = 0.90f; // G
        green_custom_mat.custom_params[2]   = 0.12f; // B
        green_custom_mat.custom_params[3]   = 0.80f; // roughness
        const uint32_t custom_mat_id        = renderer.register_material(green_custom_mat);

        T1PbrMaterial red_pbr_mat{};
        red_pbr_mat.base_color_factor[0] = 0.90f;
        red_pbr_mat.base_color_factor[1] = 0.08f;
        red_pbr_mat.base_color_factor[2] = 0.08f;
        red_pbr_mat.base_color_factor[3] = 1.0f;
        red_pbr_mat.pbr_factors[0]       = 0.0f;
        red_pbr_mat.pbr_factors[1]       = 0.80f;
        const uint32_t red_mat_id        = renderer.register_material(red_pbr_mat);

        auto build_custom_scene = [&](T1MetalFrameRecorder& rec, bool include_ui) {
            rec.reset(kTestW, kTestH);
            rec.set_atmosphere(make_dark_atmosphere());
            rec.set_csm_enabled(true);
            rec.set_local_shadows_enabled(true);
            rec.set_sscs_enabled(false);
            const AeFrameRecorderV3 v3 = rec.make_v3_table();
            v3.set_camera(&rec, &cam);
            const AeFrameInstance3DV3 floor_inst = make_instance(1u, floor_mesh, floor_mat, 0.0f, -0.05f, 0.0f, false);
            const AeFrameInstance3DV3 cust_inst  = make_instance(2u, box_mesh, custom_mat_id, 0.0f, 1.0f, 0.0f, true);
            const AeFrameInstance3DV3 pbr_inst   = make_instance(3u, box_mesh, red_mat_id, -3.5f, 1.0f, 2.0f, true);
            v3.push_instance_3d(&rec, &floor_inst);
            v3.push_instance_3d(&rec, &cust_inst);
            v3.push_instance_3d(&rec, &pbr_inst);

            AeFrameLightV3 pt = make_point_light();
            pt.position[0] = -2.2f;
            pt.position[1] = 4.2f;
            pt.position[2] = 1.0f;
            pt.intensity   = 65.0f;
            v3.push_light(&rec, &pt);

            if (include_ui) {
                AeFrame2DRectV3 rect{};
                rect.elem_id      = 100u;
                rect.x            = 20.0f;
                rect.y            = 20.0f;
                rect.w            = 120.0f;
                rect.h            = 80.0f;
                rect.fill_rgba8   = 0xFF0020E0u; // R=224, G=32, B=0, A=255
                rect.border_rgba8 = 0u;
                rect.border_px    = 0.0f;
                v3.push_2d_rect(&rec, &rect);
            }
        };

        int cust_px = 0, cust_py = 0, pbr_px = 0, pbr_py = 0, shad_px = 0, shad_py = 0, floor_px = 0, floor_py = 0;
        ok &= check_true(project(0.0f, 2.0f, 0.0f, cust_px, cust_py), "Metal Case D2 project custom box top");
        ok &= check_true(project(-3.5f, 2.0f, 2.0f, pbr_px, pbr_py), "Metal Case D2 project pbr box top");
        ok &= check_true(project(1.6f, 0.0f, -0.7f, shad_px, shad_py), "Metal Case D2 project shadow behind custom box");
        ok &= check_true(project(-1.5f, 0.0f, 2.5f, floor_px, floor_py), "Metal Case D2 project lit floor");

        {
            T1MetalFrameRecorder rec;
            build_custom_scene(rec, false);
            T1FrameStats st{};
            T1ReadbackData rb{};
            ok &= check_true(renderer.render_frame(rec, true, st, &rb), "Metal Case D2 green custom render");
            ok &= check_true(st.nan_inf_count == 0u, "Metal Case D2 green custom nan_inf == 0");

            const RgbSample s_cust = sample_box_3x3(rb, cust_px, cust_py);
            const RgbSample s_pbr  = sample_box_3x3(rb, pbr_px, pbr_py);
            const RgbSample s_shad = sample_box_3x3(rb, shad_px, shad_py);
            std::printf("[Metal Case D2] Custom green=(%.1f,%.1f,%.1f) Neighbor red=(%.1f,%.1f,%.1f) CastShadow=%.1f\n",
                        s_cust.r, s_cust.g, s_cust.b, s_pbr.r, s_pbr.g, s_pbr.b, s_shad.luma);
            ok &= check_true(s_cust.g > s_cust.r + 60.0 && s_cust.g > s_cust.b + 60.0,
                             "Metal Case D2 custom shader box is vivid green");
            ok &= check_true(s_pbr.r > s_pbr.g + 60.0 && s_pbr.r > s_pbr.b + 60.0,
                             "Metal Case D2 neighbor standard PBR box is vivid red");
            ok &= check_true(s_shad.luma < 25.0,
                             "Metal Case D2 custom material box still casts local shadow onto floor");
        }

        // Hot-update custom params to vivid blue via set_material_custom_params (no shader recompile)
        {
            T1CustomUserParamsGpu blue_params{};
            blue_params.user_params[0][0] = 0.08f;
            blue_params.user_params[0][1] = 0.14f;
            blue_params.user_params[0][2] = 0.92f;
            blue_params.user_params[0][3] = 0.80f;
            renderer.set_material_custom_params(custom_mat_id, &blue_params, sizeof(blue_params));

            T1MetalFrameRecorder rec;
            build_custom_scene(rec, false);
            T1FrameStats st{};
            T1ReadbackData rb{};
            ok &= check_true(renderer.render_frame(rec, true, st, &rb), "Metal Case D2 blue param hot-update render");
            const RgbSample s_cust = sample_box_3x3(rb, cust_px, cust_py);
            std::printf("[Metal Case D2] Hot-updated custom blue=(%.1f,%.1f,%.1f)\n", s_cust.r, s_cust.g, s_cust.b);
            ok &= check_true(s_cust.b > s_cust.r + 60.0 && s_cust.b > s_cust.g + 60.0,
                             "Metal Case D2 hot-updated custom params flipped box to vivid blue");
        }

        // UnlitColor mode verification (0 lights, direct output)
        {
            T1CustomMaterialShaderDesc unlit_desc{};
            unlit_desc.mode = T1CustomMaterialMode::UnlitColor;
            unlit_desc.label = "test_unlit_surface";
            unlit_desc.msl_source = R"MSL(
T1CustomSurface eval_custom_surface(
    T1CustomVertexIn in,
    constant T1FrameUbo& frame_ubo,
    constant T1CustomUserParams& params,
    texture2d<float> custom_tex,
    sampler custom_samp)
{
    (void)in; (void)frame_ubo; (void)custom_tex; (void)custom_samp;
    T1CustomSurface s;
    s.albedo    = float3(0.0f);
    s.normal    = float3(0.0f, 1.0f, 0.0f);
    s.roughness = 1.0f;
    s.metallic  = 0.0f;
    s.emissive  = params.user_params[0].rgb;
    s.ao        = 1.0f;
    s.alpha     = 1.0f;
    return s;
}
)MSL";
            diag.clear();
            ok &= check_true(renderer.set_custom_material_shader(2u, unlit_desc, &diag),
                             "Metal Case D2 set_custom_material_shader(2, UnlitColor) succeeds");
            T1PbrMaterial unlit_mat{};
            unlit_mat.custom_shader_slot = 2u;
            unlit_mat.custom_params[0]   = 0.85f;
            unlit_mat.custom_params[1]   = 0.85f;
            unlit_mat.custom_params[2]   = 0.01f;
            const uint32_t unlit_mat_id  = renderer.register_material(unlit_mat);

            T1MetalFrameRecorder rec;
            rec.reset(kTestW, kTestH);
            rec.set_atmosphere(make_dark_atmosphere());
            rec.set_sscs_enabled(false);
            const AeFrameRecorderV3 v3 = rec.make_v3_table();
            v3.set_camera(&rec, &cam);
            const AeFrameInstance3DV3 unlit_inst = make_instance(4u, box_mesh, unlit_mat_id, 0.0f, 1.0f, 0.0f, false);
            v3.push_instance_3d(&rec, &unlit_inst);

            T1FrameStats st{};
            T1ReadbackData rb{};
            ok &= check_true(renderer.render_frame(rec, true, st, &rb), "Metal Case D2 unlit dark-room render");
            const RgbSample s_unlit = sample_box_3x3(rb, cust_px, cust_py);
            std::printf("[Metal Case D2] UnlitColor (0 lights) yellow=(%.1f,%.1f,%.1f)\n",
                        s_unlit.r, s_unlit.g, s_unlit.b);
            ok &= check_true(s_unlit.r > 120.0 && s_unlit.g > 120.0 && s_unlit.b < 40.0,
                             "Metal Case D2 UnlitColor emits vivid yellow with 0 lights");
            renderer.clear_custom_material_shader(2u);
        }

        // D3: Custom Full-Screen Post-Process Pass (PostTonemapBeforeUi) + 2D UI Overlay Isolation
        T1CustomFullscreenPassDesc fs_desc{};
        fs_desc.stage = T1CustomFullscreenStage::PostTonemapBeforeUi;
        fs_desc.label = "test_depth_tint_post";
        fs_desc.msl_source = R"MSL(
float4 eval_custom_fullscreen(
    float2 uv,
    texture2d<float, access::sample> source_color,
    texture2d<float, access::sample> depth_tex,
    sampler linear_samp,
    constant T1FrameUbo& frame_ubo,
    constant T1CustomUserParams& params)
{
    (void)frame_ubo;
    float4 src = source_color.sample(linear_samp, uv);
    float  d   = depth_tex.sample(linear_samp, uv).r;
    float3 tint = (d > 0.0f) ? params.user_params[0].rgb : float3(1.0f);
    return float4(clamp(src.rgb * tint, float3(0.0f), float3(1.0f)), src.a);
}
)MSL";
        diag.clear();
        ok &= check_true(renderer.set_custom_fullscreen_pass(fs_desc, &diag),
                         "Metal Case D3 set_custom_fullscreen_pass(PostTonemapBeforeUi) succeeds");
        ok &= check_true(renderer.has_custom_fullscreen_pass(), "Metal Case D3 fullscreen pass active");

        T1CustomUserParamsGpu fs_params{};
        fs_params.user_params[0][0] = 0.15f; // R
        fs_params.user_params[0][1] = 0.25f; // G
        fs_params.user_params[0][2] = 1.00f; // B
        fs_params.user_params[0][3] = 1.00f;
        renderer.set_custom_fullscreen_params(&fs_params, sizeof(fs_params));

        {
            T1MetalFrameRecorder rec;
            build_custom_scene(rec, true);
            T1FrameStats st{};
            T1ReadbackData rb{};
            ok &= check_true(renderer.render_frame(rec, true, st, &rb), "Metal Case D3 PostTonemapBeforeUi render");
            ok &= check_true(st.nan_inf_count == 0u, "Metal Case D3 PostTonemapBeforeUi nan_inf == 0");

            const RgbSample s_floor = sample_box_3x3(rb, floor_px, floor_py);
            const RgbSample s_ui    = sample_box_3x3(rb, 80, 60);
            std::printf("[Metal Case D3] PostTonemapBeforeUi: 3D floor=(%.1f,%.1f,%.1f) 2D UI=(%.1f,%.1f,%.1f)\n",
                        s_floor.r, s_floor.g, s_floor.b, s_ui.r, s_ui.g, s_ui.b);
            ok &= check_true(s_floor.b > s_floor.r + 40.0 && s_floor.b > 80.0,
                             "Metal Case D3 3D floor reflects custom fullscreen blue tint");
            ok &= check_true(std::fabs(s_ui.r - 224.0) <= 1.0 &&
                             std::fabs(s_ui.g - 32.0) <= 1.0 &&
                             std::fabs(s_ui.b - 0.0) <= 1.0,
                             "Metal Case D3 2D UI rect stays exact unmodified (224, 32, 0)");
        }

        // PreTonemapHdr stage smoke & UI isolation
        {
            T1CustomFullscreenPassDesc hdr_desc = fs_desc;
            hdr_desc.stage = T1CustomFullscreenStage::PreTonemapHdr;
            hdr_desc.label = "test_hdr_tint_post";
            diag.clear();
            ok &= check_true(renderer.set_custom_fullscreen_pass(hdr_desc, &diag),
                             "Metal Case D3 set_custom_fullscreen_pass(PreTonemapHdr) succeeds");

            T1MetalFrameRecorder rec;
            build_custom_scene(rec, true);
            T1FrameStats st{};
            T1ReadbackData rb{};
            ok &= check_true(renderer.render_frame(rec, true, st, &rb), "Metal Case D3 PreTonemapHdr render");
            ok &= check_true(st.nan_inf_count == 0u, "Metal Case D3 PreTonemapHdr nan_inf == 0");

            const RgbSample s_floor = sample_box_3x3(rb, floor_px, floor_py);
            const RgbSample s_ui    = sample_box_3x3(rb, 80, 60);
            std::printf("[Metal Case D3] PreTonemapHdr: 3D floor=(%.1f,%.1f,%.1f) 2D UI=(%.1f,%.1f,%.1f)\n",
                        s_floor.r, s_floor.g, s_floor.b, s_ui.r, s_ui.g, s_ui.b);
            ok &= check_true(s_floor.b > s_floor.r + 30.0 && s_floor.b > 80.0,
                             "Metal Case D3 PreTonemapHdr 3D floor reflects custom tint");
            ok &= check_true(std::fabs(s_ui.r - 224.0) <= 1.0 &&
                             std::fabs(s_ui.g - 32.0) <= 1.0 &&
                             std::fabs(s_ui.b - 0.0) <= 1.0,
                             "Metal Case D3 PreTonemapHdr 2D UI rect stays exact unmodified (224, 32, 0)");
        }

        // Clear both custom hooks and confirm clean revert
        renderer.clear_custom_fullscreen_pass();
        renderer.clear_custom_material_shader(1u);
        ok &= check_true(!renderer.has_custom_fullscreen_pass(), "Metal Case D3 cleared fullscreen pass");
        ok &= check_true(!renderer.has_custom_material_shader(1u), "Metal Case D3 cleared material slot 1");
        {
            T1MetalFrameRecorder rec;
            build_custom_scene(rec, false);
            T1FrameStats st{};
            T1ReadbackData rb{};
            ok &= check_true(renderer.render_frame(rec, true, st, &rb), "Metal Case D3 post-clear render");
            const RgbSample s_floor = sample_box_3x3(rb, floor_px, floor_py);
            ok &= check_true(std::fabs(s_floor.r - s_floor.b) < 5.0 && s_floor.luma > 80.0,
                             "Metal Case D3 floor reverts to neutral white after clearing fullscreen pass");
        }
    }

    renderer.shutdown();
    return ok ? 0 : 1;
}

#else // Linux Vulkan Verification Suite (T1, T2, T3 — Cases A, B, C)

const char* tier_name(QualityTier t) {
    switch (t) {
        case QualityTier::T1: return "T1";
        case QualityTier::T2: return "T2";
        case QualityTier::T3: return "T3";
    }
    return "?";
}

int run_vulkan_tests() {
    bool ok = true;

    // Static default check on T1FrameUbo
    {
        T1FrameUbo default_ubo{};
        ok &= check_true(default_ubo.sun_dir[3] == 0.0f, "T1FrameUbo default sun_dir.w must be 0.0f");
    }

    const bool req_val = (std::getenv("AE_VK_VALIDATION") != nullptr);
    T1VulkanDevice dev;
    T1DeviceConfig dcfg{};
    dcfg.enable_validation   = req_val;
    dcfg.enable_mesh_shader  = true;
    dcfg.enable_ray_query    = true;
    dcfg.frames_in_flight    = 2u;
    dcfg.app_name            = "ae_v011_gfx_light_shader_test";

    std::string err;
    if (!dev.init(dcfg, err)) {
        std::fprintf(stderr, "[FAIL] T1VulkanDevice::init failed: %s\n", err.c_str());
        return 1;
    }

    QualityTier max_tier = QualityTier::T1;
    if (dev.mesh_shader_enabled()) {
        max_tier = QualityTier::T2;
        if (dev.ray_query_enabled()) {
            max_tier = QualityTier::T3;
        }
    }
    std::printf("[Vulkan] Device=%s max_tier=%s validation=%s\n",
                dev.device_name(), tier_name(max_tier), dev.validation_enabled() ? "ON" : "OFF");

    T1Renderer renderer;
    T1RendererConfig cfg{};
    cfg.width                  = kTestW;
    cfg.height                 = kTestH;
    cfg.max_tier               = max_tier;
    cfg.active_tier            = QualityTier::T1;
    cfg.csm_resolution         = 1024u;
    cfg.local_shadow_atlas_res = 4096u;
    cfg.local_shadow_tile_res  = 512u;
    cfg.max_local_shadow_views = 64u;
    cfg.max_instances          = 256u;
    cfg.max_meshes             = 64u;
    cfg.max_materials          = 64u;
    cfg.max_ui_cmds            = 256u;
    cfg.enable_froxel_vol      = false;
    cfg.enable_translucent     = false;
    cfg.enable_gi              = false;

    if (!renderer.init(dev, cfg, err)) {
        std::fprintf(stderr, "[FAIL] T1Renderer::init failed: %s\n", err.c_str());
        dev.shutdown();
        return 1;
    }
    renderer.set_compute_sha256_on_readback(true);

    const SimpleMesh floor_geo = make_box_mesh(12.0f, 0.05f, 12.0f);
    const SimpleMesh box_geo   = make_box_mesh(1.0f, 1.0f, 1.0f);
    const uint32_t floor_mesh  = renderer.register_static_mesh(
        floor_geo.verts.data(), static_cast<uint32_t>(floor_geo.verts.size()),
        floor_geo.indices.data(), static_cast<uint32_t>(floor_geo.indices.size()));
    const uint32_t box_mesh = renderer.register_static_mesh(
        box_geo.verts.data(), static_cast<uint32_t>(box_geo.verts.size()),
        box_geo.indices.data(), static_cast<uint32_t>(box_geo.indices.size()));

    T1PbrMaterial matte_white{};
    matte_white.base_color_factor[0] = 0.85f;
    matte_white.base_color_factor[1] = 0.85f;
    matte_white.base_color_factor[2] = 0.85f;
    matte_white.base_color_factor[3] = 1.0f;
    matte_white.pbr_factors[0]       = 0.0f;
    matte_white.pbr_factors[1]       = 0.85f;
    const uint32_t floor_mat         = renderer.register_material(matte_white);

    T1PbrMaterial box_mat = matte_white;
    box_mat.base_color_factor[0] = 0.65f;
    box_mat.base_color_factor[1] = 0.65f;
    box_mat.base_color_factor[2] = 0.65f;
    const uint32_t occluder_mat  = renderer.register_material(box_mat);

    const AeFrameCameraV3 cam = make_test_camera();
    float view[16], proj[16], vp[16], inv_vp[16];
    T1Renderer::compute_camera_matrices(cam, view, proj, vp, inv_vp);

    auto project = [&](float wx, float wy, float wz, int& px, int& py) -> bool {
        const float p[3] = {wx, wy, wz};
        return project_world_to_pixel_vk(vp, kTestW, kTestH, p, px, py);
    };

    auto build_base_scene = [&](T1FrameRecorder& rec) {
        rec.reset(kTestW, kTestH);
        rec.set_atmosphere(make_dark_atmosphere());
        rec.set_csm_enabled(true);
        rec.set_local_shadows_enabled(true);
        rec.set_sscs_enabled(false);
        const AeFrameRecorderV3 v3 = rec.make_v3_table();
        v3.set_camera(&rec, &cam);
        const AeFrameInstance3DV3 floor_inst = make_instance(1u, floor_mesh, floor_mat, 0.0f, -0.05f, 0.0f, false);
        const AeFrameInstance3DV3 box_inst   = make_instance(2u, box_mesh, occluder_mat, 0.0f, 1.0f, 0.0f, true);
        v3.push_instance_3d(&rec, &floor_inst);
        v3.push_instance_3d(&rec, &box_inst);
    };

    std::vector<QualityTier> tiers = {QualityTier::T1};
    if (max_tier >= QualityTier::T2) tiers.push_back(QualityTier::T2);
    if (max_tier >= QualityTier::T3) tiers.push_back(QualityTier::T3);

    for (QualityTier tier : tiers) {
        ok &= check_true(renderer.set_active_tier(tier), "set_active_tier");
        const char* tname = tier_name(tier);

        // Case A: Zero-Implicit-Sun Dark Room
        {
            renderer.reset_temporal_history();
            T1FrameRecorder rec;
            build_base_scene(rec);
            T1FrameStats st{};
            T1ReadbackData rb{};
            ok &= check_true(renderer.render_frame(rec, true, false, st, &rb), "Vulkan Case A render");
            ok &= check_true(st.nan_inf_count == 0u, "Vulkan Case A nan_inf == 0");

            int c_px = 0, c_py = 0, k_px = 0, k_py = 0;
            ok &= check_true(project(-2.5f, 0.0f, 0.0f, c_px, c_py), "Vulkan Case A project center");
            ok &= check_true(project(3.5f, 0.0f, 3.0f, k_px, k_py), "Vulkan Case A project corner");
            const RgbSample sc = sample_box_3x3(rb, c_px, c_py);
            const RgbSample sk = sample_box_3x3(rb, k_px, k_py);
            std::printf("[Vulkan %s Case A] Dark room luma: center=%.2f corner=%.2f\n", tname, sc.luma, sk.luma);
            ok &= check_true(sc.luma <= 1.0 && sk.luma <= 1.0, "Vulkan Case A dark room floor luma <= 1.0");
        }

        // Case B: Point Light Shadow Occlusion + Opt-Out + 2-Run Determinism
        {
            T1FrameRecorder rec;
            build_base_scene(rec);
            const AeFrameLightV3 pt = make_point_light();
            const AeFrameRecorderV3 v3 = rec.make_v3_table();
            v3.push_light(&rec, &pt);

            T1FrameStats st1{}, st2{};
            T1ReadbackData rb1{}, rb2{};
            renderer.reset_temporal_history();
            ok &= check_true(renderer.render_frame(rec, true, false, st1, &rb1), "Vulkan Case B run1");
            renderer.reset_temporal_history();
            ok &= check_true(renderer.render_frame(rec, true, false, st2, &rb2), "Vulkan Case B run2");
            ok &= check_true(st1.nan_inf_count == 0u && st2.nan_inf_count == 0u, "Vulkan Case B nan_inf == 0");
            ok &= check_true(!st1.frame_sha256.empty() && st1.frame_sha256 == st2.frame_sha256,
                             "Vulkan Case B 2-run 0-bit frame_sha256 match");

            int lit_px = 0, lit_py = 0, occ_px = 0, occ_py = 0;
            ok &= check_true(project(-2.5f, 0.0f, 0.0f, lit_px, lit_py), "Vulkan Case B project lit");
            ok &= check_true(project(2.0f, 0.0f, 0.0f, occ_px, occ_py), "Vulkan Case B project occ");
            const RgbSample s_lit = sample_box_3x3(rb1, lit_px, lit_py);
            const RgbSample s_occ = sample_box_3x3(rb1, occ_px, occ_py);

            T1FrameRecorder rec_ns;
            build_base_scene(rec_ns);
            rec_ns.push_light(pt, false);
            T1FrameStats st_ns{};
            T1ReadbackData rb_ns{};
            renderer.reset_temporal_history();
            ok &= check_true(renderer.render_frame(rec_ns, true, false, st_ns, &rb_ns), "Vulkan Case B opt-out");
            const RgbSample s_ns = sample_box_3x3(rb_ns, occ_px, occ_py);

            std::printf("[Vulkan %s Case B] Point shadow: lit=%.2f occ=%.2f occ_optout=%.2f sha=%s\n",
                        tname, s_lit.luma, s_occ.luma, s_ns.luma, st1.frame_sha256.substr(0, 16).c_str());
            ok &= check_true(s_lit.luma > 100.0, "Vulkan Case B lit floor luma > 100");
            ok &= check_true(s_occ.luma < 25.0 && s_occ.luma < 0.20 * s_lit.luma,
                             "Vulkan Case B occluded floor luma < 25 and < 20% of lit");
            ok &= check_true(s_ns.luma > 80.0, "Vulkan Case B opt-out cast_shadows=false restores bright floor");
        }

        // Case C: Spot Light Shadow Occlusion + Cone Cutoff + 2-Run Determinism
        {
            T1FrameRecorder rec;
            build_base_scene(rec);
            const AeFrameLightV3 sp = make_spot_light();
            const AeFrameRecorderV3 v3 = rec.make_v3_table();
            v3.push_light(&rec, &sp);

            T1FrameStats st1{}, st2{};
            T1ReadbackData rb1{}, rb2{};
            renderer.reset_temporal_history();
            ok &= check_true(renderer.render_frame(rec, true, false, st1, &rb1), "Vulkan Case C run1");
            renderer.reset_temporal_history();
            ok &= check_true(renderer.render_frame(rec, true, false, st2, &rb2), "Vulkan Case C run2");
            ok &= check_true(st1.nan_inf_count == 0u && st2.nan_inf_count == 0u, "Vulkan Case C nan_inf == 0");
            ok &= check_true(!st1.frame_sha256.empty() && st1.frame_sha256 == st2.frame_sha256,
                             "Vulkan Case C 2-run 0-bit frame_sha256 match");

            int lit_px = 0, lit_py = 0, occ_px = 0, occ_py = 0, out_px = 0, out_py = 0;
            ok &= check_true(project(-2.0f, 0.0f, 0.0f, lit_px, lit_py), "Vulkan Case C project lit");
            ok &= check_true(project(1.8f, 0.0f, 0.0f, occ_px, occ_py), "Vulkan Case C project occ");
            ok &= check_true(project(-5.5f, 0.0f, 0.0f, out_px, out_py), "Vulkan Case C project outside");
            const RgbSample s_lit = sample_box_3x3(rb1, lit_px, lit_py);
            const RgbSample s_occ = sample_box_3x3(rb1, occ_px, occ_py);
            const RgbSample s_out = sample_box_3x3(rb1, out_px, out_py);

            std::printf("[Vulkan %s Case C] Spot shadow: lit=%.2f occ=%.2f outside=%.2f sha=%s\n",
                        tname, s_lit.luma, s_occ.luma, s_out.luma, st1.frame_sha256.substr(0, 16).c_str());
            ok &= check_true(s_lit.luma > 100.0, "Vulkan Case C lit in-cone floor luma > 100");
            ok &= check_true(s_occ.luma < 25.0 && s_occ.luma < 0.20 * s_lit.luma,
                             "Vulkan Case C occluded in-cone floor luma < 25 and < 20% of lit");
            ok &= check_true(s_out.luma <= 2.0, "Vulkan Case C out-of-cone floor luma <= 2");
        }
    }

    if (dev.validation_enabled()) {
        std::printf("[Vulkan] Validation errors=%u warnings=%u\n",
                    dev.validation_error_count(), dev.validation_warning_count());
        ok &= check_true(dev.validation_error_count() == 0u, "Vulkan validation_error_count == 0");
    }

    renderer.shutdown();
    dev.shutdown();
    return ok ? 0 : 1;
}

#endif

} // namespace

int main() {
#if defined(__APPLE__)
    const int rc = run_metal_tests();
#else
    const int rc = run_vulkan_tests();
#endif
    if (rc == 0) {
        std::printf("ae_v011_gfx_light_shader_test: PASS\n");
    } else {
        std::fprintf(stderr, "ae_v011_gfx_light_shader_test: FAIL\n");
    }
    return rc;
}
