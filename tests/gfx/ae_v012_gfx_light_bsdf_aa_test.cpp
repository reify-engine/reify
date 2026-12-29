// tests/gfx/ae_v012_gfx_light_bsdf_aa_test.cpp
// Reify graphics lighting, BSDF & anti-aliasing synthetic verification suite:
//   Vulkan (T1 / T2 / T3):
//     V1: >64 bindless textures (128 distinct colored textures) + explicit last_error() diagnostics
//     V2: Close-range 1.5 cm local shadow caster (default z_near=1cm) + per-light shadow_near_m
//     V3: Physical inverse-square falloff (radius==0 at 10cm/50cm) + area light (radius=0.20m) & PCSS penumbra widening
//     V4: Zero unsolicited default ambient in T1SceneAtmosphere{} vs outdoor_preset()
//   macOS Metal (T1MetalRenderer):
//     M1: 1,024 distinct bindless textures via Metal 3 argument buffer (16,384 cap) + explicit last_error() diagnostics
//     M2: Close-range 1.5 cm local shadow caster (default z_near=1cm) + per-light shadow_near_m
//     M3: Physical inverse-square falloff (10cm & 50cm) + area light MRP specular + PCSS contact-sharp vs far-soft + 0-bit determinism
//     M4: Non-zero per-pass GPU timestamps (sync readback + async 3-ring)
//     M5: Zero unsolicited default ambient in T1SceneAtmosphere{} vs outdoor_preset()
//     M6: CustomBsdf per-light reflectance hook (anisotropic Kajiya-Kay hair + backlit subsurface skin thickness_m)
//     M7: Extended fullscreen post-process (eval_custom_fullscreen_ex sampling local_shadow_atlas + lights)
//     M8: Translucent pass (AlphaBlend back-to-front + WeightedOit order-independent over opaque depth)
//     M9: Anti-aliasing (Fxaa + 8-frame Halton Taa diagonal edge smoothing with razor-sharp 2D UI isolation)

#include "ae/abi_v3.h"
#include "ae/gfx/t1_types.hpp"

#if defined(__APPLE__)
#include "ae/gfx/t1_metal.hpp"
#else
#include "ae/gfx/t1_renderer.hpp"
#include "ae/gfx/t1_rhi.hpp"
#endif

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

namespace {

using namespace ae::gfx;

constexpr uint32_t kW = 640u;
constexpr uint32_t kH = 360u;

struct SimpleMesh {
    std::vector<ReifyVertex> verts;
    std::vector<uint32_t>    indices;
};

SimpleMesh make_box_mesh(float hx, float hy, float hz) {
    SimpleMesh m;
    struct Face {
        float n[3];
        float t[3];
        float v[4][3];
    };
    const Face faces[6] = {
        {{ 0,  1,  0}, { 1, 0,  0}, {{-hx,  hy,  hz}, { hx,  hy,  hz}, { hx,  hy, -hz}, {-hx,  hy, -hz}}},
        {{ 0, -1,  0}, { 1, 0,  0}, {{-hx, -hy, -hz}, { hx, -hy, -hz}, { hx, -hy,  hz}, {-hx, -hy,  hz}}},
        {{ 0,  0,  1}, { 1, 0,  0}, {{-hx, -hy,  hz}, { hx, -hy,  hz}, { hx,  hy,  hz}, {-hx,  hy,  hz}}},
        {{ 0,  0, -1}, {-1, 0,  0}, {{ hx, -hy, -hz}, {-hx, -hy, -hz}, {-hx,  hy, -hz}, { hx,  hy, -hz}}},
        {{ 1,  0,  0}, { 0, 0, -1}, {{ hx, -hy,  hz}, { hx, -hy, -hz}, { hx,  hy, -hz}, { hx,  hy,  hz}}},
        {{-1,  0,  0}, { 0, 0,  1}, {{-hx, -hy, -hz}, {-hx, -hy,  hz}, {-hx,  hy,  hz}, {-hx,  hy, -hz}}},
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

void set_trs_mat4(float out[16], float tx, float ty, float tz, float rot_z_rad = 0.0f) {
    std::memset(out, 0, sizeof(float) * 16u);
    const float c = std::cos(rot_z_rad);
    const float s = std::sin(rot_z_rad);
    out[0]  =  c; out[1]  = s;
    out[4]  = -s; out[5]  = c;
    out[10] =  1.0f;
    out[15] =  1.0f;
    out[12] =  tx;
    out[13] =  ty;
    out[14] =  tz;
}

AeFrameInstance3DV3 make_inst(uint32_t id, uint32_t mesh_id, uint32_t mat_id,
                              float tx, float ty, float tz,
                              bool cast_shadow = true, float rot_z_rad = 0.0f) {
    AeFrameInstance3DV3 inst{};
    inst.instance_id      = id;
    inst.generation       = 1u;
    inst.mesh_id          = mesh_id;
    inst.material_id      = mat_id;
    set_trs_mat4(inst.transform, tx, ty, tz, rot_z_rad);
    set_trs_mat4(inst.prev_transform, tx, ty, tz, rot_z_rad);
    inst.skin_pose_offset = T1_INVALID_INDEX;
    inst.flags            = (cast_shadow ? T1_INST_FLAG_CAST_SHADOW : 0u) | T1_INST_FLAG_RECEIVE_SHADOW;
    return inst;
}

AeFrameCameraV3 make_cam(float ex, float ey, float ez, float tx, float ty, float tz, float fov_deg = 45.0f) {
    AeFrameCameraV3 cam{};
    cam.position[0] = ex; cam.position[1] = ey; cam.position[2] = ez;
    cam.target[0]   = tx; cam.target[1]   = ty; cam.target[2]   = tz;
    cam.up[0] = 0.0f; cam.up[1] = 1.0f; cam.up[2] = 0.0f;
    cam.fov_y_deg = fov_deg;
    cam.z_near    = 0.05f;
    cam.z_far     = 100.0f;
    cam.width     = kW;
    cam.height    = kH;
    cam.aspect    = static_cast<float>(kW) / static_cast<float>(kH);
    cam.exposure  = 1.0f;
    return cam;
}

struct RgbSample {
    double r = 0.0, g = 0.0, b = 0.0, luma = 0.0;
};

RgbSample sample_box(const T1ReadbackData& rb, int cx, int cy, int half_r = 1) {
    RgbSample s{};
    int cnt = 0;
    for (int dy = -half_r; dy <= half_r; ++dy) {
        for (int dx = -half_r; dx <= half_r; ++dx) {
            const int px = cx + dx;
            const int py = cy + dy;
            if (px < 0 || py < 0 || px >= static_cast<int>(rb.width) || py >= static_cast<int>(rb.height)) continue;
            const size_t i = (static_cast<size_t>(py) * rb.width + static_cast<size_t>(px)) * 4u;
            const double r = static_cast<double>(rb.rgba8[i + 0u]);
            const double g = static_cast<double>(rb.rgba8[i + 1u]);
            const double b = static_cast<double>(rb.rgba8[i + 2u]);
            s.r += r; s.g += g; s.b += b;
            s.luma += 0.2126 * r + 0.7152 * g + 0.0722 * b;
            ++cnt;
        }
    }
    if (cnt > 0) { s.r /= cnt; s.g /= cnt; s.b /= cnt; s.luma /= cnt; }
    return s;
}

double srgb_to_lin_approx(double v8) {
    const double c = std::clamp(v8 / 255.0, 0.0, 1.0);
    return (c <= 0.04045) ? (c / 12.92) : std::pow((c + 0.055) / 1.055, 2.4);
}

// Invert ACES filmic approximation y = (x(2.51x + 0.03)) / (x(2.43x + 0.59) + 0.14) for monotonic x >= 0
double inv_aces(double y) {
    y = std::clamp(y, 0.0, 0.995);
    const double A = 2.51 - 2.43 * y;
    const double B = 0.03 - 0.59 * y;
    const double C = -0.14 * y;
    const double disc = std::max(B * B - 4.0 * A * C, 0.0);
    return (-B + std::sqrt(disc)) / (2.0 * A);
}

bool check(bool cond, const char* msg) {
    if (!cond) {
        std::fprintf(stderr, "[FAIL] %s\n", msg);
        return false;
    }
    return true;
}

#if !defined(__APPLE__)
bool project_world_to_pixel_vk(const float vp[16], uint32_t w, uint32_t h,
                               const float world_pos[3], int& out_px, int& out_py) {
    const float cx = vp[0] * world_pos[0] + vp[4] * world_pos[1] + vp[8]  * world_pos[2] + vp[12];
    const float cy = vp[1] * world_pos[0] + vp[5] * world_pos[1] + vp[9]  * world_pos[2] + vp[13];
    const float cw = vp[3] * world_pos[0] + vp[7] * world_pos[1] + vp[11] * world_pos[2] + vp[15];
    if (cw <= 1e-5f) return false;
    const float nx = cx / cw;
    const float ny = cy / cw;
    if (nx < -1.0f || nx > 1.0f || ny < -1.0f || ny > 1.0f) return false;
    out_px = static_cast<int>(std::floor((nx * 0.5f + 0.5f) * static_cast<float>(w)));
    out_py = static_cast<int>(std::floor((ny * 0.5f + 0.5f) * static_cast<float>(h)));
    return out_px >= 0 && out_py >= 0 && out_px < static_cast<int>(w) && out_py < static_cast<int>(h);
}
#endif

// =========================================================================
// macOS Metal Verification Suite (M1..M9)
// =========================================================================
#if defined(__APPLE__)

int run_metal_v012_suite() {
    bool ok = true;

    T1MetalRenderer renderer;
    T1MetalConfig cfg{};
    cfg.width                     = kW;
    cfg.height                    = kH;
    cfg.csm_resolution            = 1024u;
    cfg.local_shadow_atlas_res    = 4096u;
    cfg.local_shadow_tile_res     = 512u;
    cfg.max_local_shadow_views    = 64u;
    cfg.max_instances             = 512u;
    cfg.max_meshes                = 64u;
    cfg.max_materials             = 2048u;
    cfg.max_ui_cmds               = 256u;
    cfg.frames_in_flight          = 3u;
    cfg.enable_memoryless_gbuffer = true;

    std::string err;
    if (!renderer.init(cfg, err)) {
        std::fprintf(stderr, "[FAIL] T1MetalRenderer::init failed: %s\n", err.c_str());
        return 1;
    }
    renderer.set_compute_sha256_on_readback(true);

    const SimpleMesh floor_geo  = make_box_mesh(12.0f, 0.05f, 12.0f);
    const SimpleMesh wall_geo   = make_box_mesh(4.0f, 2.5f, 0.05f);
    const SimpleMesh unit_geo   = make_box_mesh(0.5f, 0.5f, 0.5f);
    const SimpleMesh small_geo  = make_box_mesh(0.012f, 0.012f, 0.012f);
    const SimpleMesh thin_slab  = make_box_mesh(0.6f, 0.6f, 0.01f); // 2 cm thick
    const SimpleMesh thick_slab = make_box_mesh(0.6f, 0.6f, 0.175f); // 35 cm thick
    const SimpleMesh quad_geo   = make_box_mesh(0.9f, 0.9f, 0.01f);

    const uint32_t floor_mesh = renderer.register_static_mesh(
        floor_geo.verts.data(), static_cast<uint32_t>(floor_geo.verts.size()),
        floor_geo.indices.data(), static_cast<uint32_t>(floor_geo.indices.size()));
    const uint32_t wall_mesh = renderer.register_static_mesh(
        wall_geo.verts.data(), static_cast<uint32_t>(wall_geo.verts.size()),
        wall_geo.indices.data(), static_cast<uint32_t>(wall_geo.indices.size()));
    const uint32_t unit_mesh = renderer.register_static_mesh(
        unit_geo.verts.data(), static_cast<uint32_t>(unit_geo.verts.size()),
        unit_geo.indices.data(), static_cast<uint32_t>(unit_geo.indices.size()));
    const uint32_t small_mesh = renderer.register_static_mesh(
        small_geo.verts.data(), static_cast<uint32_t>(small_geo.verts.size()),
        small_geo.indices.data(), static_cast<uint32_t>(small_geo.indices.size()));
    const uint32_t thin_mesh = renderer.register_static_mesh(
        thin_slab.verts.data(), static_cast<uint32_t>(thin_slab.verts.size()),
        thin_slab.indices.data(), static_cast<uint32_t>(thin_slab.indices.size()));
    const uint32_t thick_mesh = renderer.register_static_mesh(
        thick_slab.verts.data(), static_cast<uint32_t>(thick_slab.verts.size()),
        thick_slab.indices.data(), static_cast<uint32_t>(thick_slab.indices.size()));
    const uint32_t quad_mesh = renderer.register_static_mesh(
        quad_geo.verts.data(), static_cast<uint32_t>(quad_geo.verts.size()),
        quad_geo.indices.data(), static_cast<uint32_t>(quad_geo.indices.size()));

    T1PbrMaterial matte{};
    matte.base_color_factor[0] = 0.85f; matte.base_color_factor[1] = 0.85f;
    matte.base_color_factor[2] = 0.85f; matte.base_color_factor[3] = 1.0f;
    matte.pbr_factors[0] = 0.0f; matte.pbr_factors[1] = 0.90f;
    const uint32_t matte_mat = renderer.register_material(matte);

    auto project = [&](const AeFrameCameraV3& cam, float wx, float wy, float wz, int& px, int& py) -> bool {
        float v[16], p[16], vp[16], ivp[16];
        T1MetalRenderer::compute_camera_matrices(cam, v, p, vp, ivp);
        const float pt[3] = {wx, wy, wz};
        return T1MetalRenderer::project_world_to_pixel(vp, kW, kH, pt, px, py);
    };

    // ---------------------------------------------------------------------
    // M1: 1,024 Distinct Bindless Textures + Explicit Error Diagnostics
    // ---------------------------------------------------------------------
    {
        ok &= check(renderer.max_bindless_textures() == 16384u, "M1 max_bindless_textures == 16384");

        // Trigger explicit error diagnostic on invalid texture upload
        std::string reg_err;
        const uint32_t bad_tex = renderer.upload_material_texture_rgba8(nullptr, 0u, 0u, "bad_tex", &reg_err);
        ok &= check(bad_tex == T1_INVALID_INDEX, "M1 invalid texture returns T1_INVALID_INDEX");
        ok &= check(!reg_err.empty() && !renderer.last_error().empty(), "M1 invalid texture sets explicit last_error()");
        ok &= check(renderer.resource_error_count() == 1u, "M1 resource_error_count incremented to 1");
        renderer.clear_last_error();
        ok &= check(renderer.last_error().empty(), "M1 clear_last_error() clears last_error");

        // Upload 1,024 distinct colored textures and verify slots > 64 render accurately
        std::vector<uint32_t> tex_ids;
        tex_ids.reserve(1024u);
        for (uint32_t i = 0u; i < 1024u; ++i) {
            uint8_t px[16];
            uint8_t r = static_cast<uint8_t>((i * 73u + 31u) & 255u);
            uint8_t g = static_cast<uint8_t>((i * 151u + 67u) & 255u);
            uint8_t b = static_cast<uint8_t>((i * 211u + 19u) & 255u);
            if (i == 0u)   { r = 240u; g = 20u;  b = 20u;  } // Red
            if (i == 64u)  { r = 20u;  g = 240u; b = 20u;  } // Green (beyond old 64 limit!)
            if (i == 256u) { r = 20u;  g = 30u;  b = 240u; } // Blue
            if (i == 512u) { r = 240u; g = 220u; b = 20u;  } // Yellow
            if (i == 1023u){ r = 230u; g = 20u;  b = 230u; } // Magenta
            for (int k = 0; k < 4; ++k) {
                px[k * 4 + 0] = r; px[k * 4 + 1] = g; px[k * 4 + 2] = b; px[k * 4 + 3] = 255u;
            }
            const uint32_t tid = renderer.upload_material_texture_rgba8(px, 2u, 2u, "bindless_tile");
            if (tid == T1_INVALID_INDEX) {
                ok &= check(false, "M1 failed to upload 1,024 bindless textures");
                break;
            }
            tex_ids.push_back(tid);
        }
        ok &= check(tex_ids.size() == 1024u, "M1 registered all 1,024 bindless textures");

        const uint32_t sample_slots[5] = {0u, 64u, 256u, 512u, 1023u};
        uint32_t tile_mats[5] = {};
        for (int s = 0; s < 5; ++s) {
            T1PbrMaterial tm{};
            tm.base_color_factor[0] = 1.0f; tm.base_color_factor[1] = 1.0f;
            tm.base_color_factor[2] = 1.0f; tm.base_color_factor[3] = 1.0f;
            tm.pbr_factors[0] = 0.0f; tm.pbr_factors[1] = 0.85f;
            tm.tex_indices[0] = tex_ids[sample_slots[s]];
            tile_mats[s] = renderer.register_material(tm);
        }

        const AeFrameCameraV3 cam = make_cam(0.0f, 0.0f, 8.0f, 0.0f, 0.0f, 0.0f, 45.0f);
        T1MetalFrameRecorder rec;
        rec.reset(kW, kH);
        rec.set_sscs_enabled(false);
        const AeFrameRecorderV3 v3 = rec.make_v3_table();
        v3.set_camera(&rec, &cam);
        const float xs[5] = {-3.0f, -1.5f, 0.0f, 1.5f, 3.0f};
        for (int s = 0; s < 5; ++s) {
            const AeFrameInstance3DV3 inst = make_inst(10u + static_cast<uint32_t>(s), unit_mesh, tile_mats[s], xs[s], 0.0f, 0.0f, false);
            v3.push_instance_3d(&rec, &inst);
        }
        AeFrameLightV3 sun{};
        sun.light_type = 0u; sun.direction[0] = 0.0f; sun.direction[1] = 0.0f; sun.direction[2] = -1.0f;
        sun.color[0] = 1.0f; sun.color[1] = 1.0f; sun.color[2] = 1.0f; sun.intensity = 2.8f;
        rec.push_light(sun, false);

        T1FrameStats st{};
        T1ReadbackData rb{};
        ok &= check(renderer.render_frame(rec, true, st, &rb), "M1 render 1024-bindless scene");
        ok &= check(st.nan_inf_count == 0u, "M1 nan_inf_count == 0");
        ok &= check(st.resource_error_count == 1u, "M1 stats.resource_error_count == 1");

        RgbSample cols[5]{};
        for (int s = 0; s < 5; ++s) {
            int px = 0, py = 0;
            ok &= check(project(cam, xs[s], 0.0f, 0.5f, px, py), "M1 project bindless tile");
            cols[s] = sample_box(rb, px, py, 2);
        }
        std::printf("[M1 Bindless 1024] #0=(%.0f,%.0f,%.0f) #64=(%.0f,%.0f,%.0f) #256=(%.0f,%.0f,%.0f) #512=(%.0f,%.0f,%.0f) #1023=(%.0f,%.0f,%.0f)\n",
                    cols[0].r, cols[0].g, cols[0].b,
                    cols[1].r, cols[1].g, cols[1].b,
                    cols[2].r, cols[2].g, cols[2].b,
                    cols[3].r, cols[3].g, cols[3].b,
                    cols[4].r, cols[4].g, cols[4].b);
        ok &= check(cols[0].r > cols[0].g + 80.0 && cols[0].r > cols[0].b + 80.0, "M1 slot 0 is red");
        ok &= check(cols[1].g > cols[1].r + 80.0 && cols[1].g > cols[1].b + 80.0, "M1 slot 64 (>64 cap) is green");
        ok &= check(cols[2].b > cols[2].r + 80.0 && cols[2].b > cols[2].g + 80.0, "M1 slot 256 is blue");
        ok &= check(cols[3].r > 120.0 && cols[3].g > 110.0 && cols[3].b < 50.0,  "M1 slot 512 is yellow");
        ok &= check(cols[4].r > 110.0 && cols[4].b > 110.0 && cols[4].g < 50.0,  "M1 slot 1023 is magenta");
    }

    // ---------------------------------------------------------------------
    // M5: Zero Unsolicited Default Ambient vs outdoor_preset()
    // ---------------------------------------------------------------------
    {
        const AeFrameCameraV3 cam = make_cam(0.0f, 3.0f, 4.0f, 0.0f, 0.0f, 0.0f);
        T1MetalFrameRecorder rec_def;
        rec_def.reset(kW, kH); // Uses default T1SceneAtmosphere{} with 0 lights!
        rec_def.set_sscs_enabled(false);
        const AeFrameRecorderV3 v3 = rec_def.make_v3_table();
        v3.set_camera(&rec_def, &cam);
        const AeFrameInstance3DV3 fl = make_inst(1u, floor_mesh, matte_mat, 0.0f, -0.05f, 0.0f, false);
        v3.push_instance_3d(&rec_def, &fl);

        T1FrameStats st_d{}, st_o{};
        T1ReadbackData rb_d{}, rb_o{};
        ok &= check(renderer.render_frame(rec_def, true, st_d, &rb_d), "M5 default dark room render");
        int fx = 0, fy = 0;
        ok &= check(project(cam, 0.0f, 0.0f, 0.0f, fx, fy), "M5 project floor");
        const RgbSample s_dark = sample_box(rb_d, fx, fy, 2);

        rec_def.set_atmosphere(T1SceneAtmosphere::outdoor_preset());
        ok &= check(renderer.render_frame(rec_def, true, st_o, &rb_o), "M5 outdoor_preset render");
        const RgbSample s_out = sample_box(rb_o, fx, fy, 2);
        std::printf("[M5 Default Dark] default_luma=%.2f outdoor_preset_luma=%.2f\n", s_dark.luma, s_out.luma);
        ok &= check(s_dark.luma <= 0.5, "M5 default T1SceneAtmosphere{} dark room has luma == 0");
        ok &= check(s_out.luma > 40.0,  "M5 outdoor_preset() provides visible hemisphere ambient");
    }

    // ---------------------------------------------------------------------
    // M2: Close-Range 1.5 cm Local Shadow Caster + Per-Light shadow_near_m
    // ---------------------------------------------------------------------
    {
        const AeFrameCameraV3 cam = make_cam(0.0f, 2.2f, 2.6f, 0.0f, 0.0f, 0.0f);
        T1MetalFrameRecorder rec;
        rec.reset(kW, kH);
        rec.set_local_shadows_enabled(true);
        rec.set_sscs_enabled(false);
        const AeFrameRecorderV3 v3 = rec.make_v3_table();
        v3.set_camera(&rec, &cam);
        const AeFrameInstance3DV3 fl = make_inst(1u, floor_mesh, matte_mat, 0.0f, -0.05f, 0.0f, false);
        // Point light at (0, 1.0, 0), 2.4cm cube centered at (0, 0.973, 0) -> top face is 1.5 cm from light!
        // Floor shadow half-width = 0.012 / 0.015 = 0.80 m, so (0,0,0) is occluded and (1.4,0,0) is fully lit.
        const AeFrameInstance3DV3 caster = make_inst(2u, small_mesh, matte_mat, 0.0f, 0.973f, 0.0f, true);
        v3.push_instance_3d(&rec, &fl);
        v3.push_instance_3d(&rec, &caster);

        AeFrameLightV3 pt{};
        pt.light_type = 1u;
        pt.position[0] = 0.0f; pt.position[1] = 1.0f; pt.position[2] = 0.0f;
        pt.radius = 0.0f; pt.range = 10.0f;
        pt.color[0] = 1.0f; pt.color[1] = 1.0f; pt.color[2] = 1.0f; pt.intensity = 10.0f;
        v3.push_light(&rec, &pt); // Default path: 0 caller changes!

        T1FrameStats st{};
        T1ReadbackData rb{};
        ok &= check(renderer.render_frame(rec, true, st, &rb), "M2 close shadow default render");

        int occ_x = 0, occ_y = 0, lit_x = 0, lit_y = 0;
        ok &= check(project(cam, 0.0f, 0.0f, 0.0f, occ_x, occ_y), "M2 project shadow center");
        ok &= check(project(cam, 1.4f, 0.0f, 0.0f, lit_x, lit_y), "M2 project lit floor");
        const RgbSample s_occ = sample_box(rb, occ_x, occ_y, 2);
        const RgbSample s_lit = sample_box(rb, lit_x, lit_y, 2);

        // Verify per-light shadow_near_m override (set shadow_near_m = 0.25m clips the 1.5cm caster)
        T1MetalFrameRecorder rec_far_near;
        rec_far_near.reset(kW, kH);
        rec_far_near.set_local_shadows_enabled(true);
        rec_far_near.set_sscs_enabled(false);
        const AeFrameRecorderV3 v3b = rec_far_near.make_v3_table();
        v3b.set_camera(&rec_far_near, &cam);
        v3b.push_instance_3d(&rec_far_near, &fl);
        v3b.push_instance_3d(&rec_far_near, &caster);
        rec_far_near.push_light(pt, true, 0.25f);
        T1FrameStats st_fn{};
        T1ReadbackData rb_fn{};
        ok &= check(renderer.render_frame(rec_far_near, true, st_fn, &rb_fn), "M2 custom shadow_near_m=0.25 render");
        const RgbSample s_clipped = sample_box(rb_fn, occ_x, occ_y, 2);

        std::printf("[M2 Close Shadow 1.5cm] lit=%.1f default_occ=%.1f custom_near025=%.1f\n",
                    s_lit.luma, s_occ.luma, s_clipped.luma);
        ok &= check(s_lit.luma > 80.0, "M2 lit floor bright");
        ok &= check(s_occ.luma < 10.0, "M2 1.5cm close caster produces dark shadow out-of-the-box");
        ok &= check(s_clipped.luma > 100.0, "M2 per-light shadow_near_m=0.25 override works");
    }

    // ---------------------------------------------------------------------
    // M3: True Inverse-Square Falloff (10cm & 50cm) + Area Light + PCSS Softening + Determinism
    // ---------------------------------------------------------------------
    {
        // 3A: Measure inverse-square falloff at d=0.10m and d=0.50m (radius == 0)
        // Adjust intensity inversely with d^2 so true inverse-square yields equal radiance!
        const AeFrameCameraV3 cam = make_cam(0.0f, 1.8f, 1.8f, 0.0f, 0.0f, 0.0f);
        auto measure_center_hdr = [&](float dist_m, float intensity) -> double {
            T1MetalFrameRecorder rec;
            rec.reset(kW, kH);
            rec.set_local_shadows_enabled(false);
            rec.set_sscs_enabled(false);
            const AeFrameRecorderV3 v3 = rec.make_v3_table();
            v3.set_camera(&rec, &cam);
            const AeFrameInstance3DV3 fl = make_inst(1u, floor_mesh, matte_mat, 0.0f, -0.05f, 0.0f, false);
            v3.push_instance_3d(&rec, &fl);
            AeFrameLightV3 pt{};
            pt.light_type = 1u;
            pt.position[0] = 0.0f; pt.position[1] = dist_m; pt.position[2] = 0.0f;
            pt.radius = 0.0f; pt.range = 10.0f;
            pt.color[0] = 1.0f; pt.color[1] = 1.0f; pt.color[2] = 1.0f;
            pt.intensity = intensity;
            rec.push_light(pt, false);
            T1FrameStats st{};
            T1ReadbackData rb{};
            ok &= check(renderer.render_frame(rec, true, st, &rb), "M3 falloff render");
            int cx = 0, cy = 0;
            project(cam, 0.0f, 0.0f, 0.0f, cx, cy);
            const RgbSample s = sample_box(rb, cx, cy, 1);
            return inv_aces(srgb_to_lin_approx(s.luma));
        };
        // With intensity = 1.5 * d^2, true inverse-square gives constant HDR at all d!
        const double hdr_10cm = measure_center_hdr(0.10f, 1.5f * 0.01f);
        const double hdr_50cm = measure_center_hdr(0.50f, 1.5f * 0.25f);
        const double hdr_150cm = measure_center_hdr(1.50f, 1.5f * 2.25f);
        const double ratio_10_150 = hdr_10cm / std::max(hdr_150cm, 1e-6);
        const double ratio_50_150 = hdr_50cm / std::max(hdr_150cm, 1e-6);
        std::printf("[M3 Inverse-Square] hdr@10cm=%.4f hdr@50cm=%.4f hdr@150cm=%.4f (r10=%.3f r50=%.3f)\n",
                    hdr_10cm, hdr_50cm, hdr_150cm, ratio_10_150, ratio_50_150);
        ok &= check(ratio_10_150 > 0.88 && ratio_10_150 < 1.15, "M3 radius==0 at 10cm obeys true 1/d^2 (no +0.35 crush)");
        ok &= check(ratio_50_150 > 0.88 && ratio_50_150 < 1.15, "M3 radius==0 at 50cm obeys true 1/d^2");

        // 3B: PCSS contact-hardening soft shadow (radius=0.20m): compare penumbra width for contact vs elevated blocker
        // Floor at y=0, point light at (0, 3.0, 0) with radius=0.20m.
        // Left blocker touches floor (contact at y=0.5, bottom y=0), right blocker elevated at y=1.8 (1.3m above floor).
        const AeFrameCameraV3 pcam = make_cam(0.0f, 5.5f, 5.5f, 0.0f, 0.0f, 0.0f, 45.0f);
        T1MetalFrameRecorder prec;
        prec.reset(kW, kH);
        prec.set_local_shadows_enabled(true);
        prec.set_sscs_enabled(false);
        const AeFrameRecorderV3 pv3 = prec.make_v3_table();
        pv3.set_camera(&prec, &pcam);
        const AeFrameInstance3DV3 fl = make_inst(1u, floor_mesh, matte_mat, 0.0f, -0.05f, 0.0f, false);
        const AeFrameInstance3DV3 b_near = make_inst(2u, unit_mesh, matte_mat, -1.2f, 0.5f, 0.0f, true);
        const AeFrameInstance3DV3 b_far  = make_inst(3u, unit_mesh, matte_mat,  1.2f, 1.8f, 0.0f, true);
        pv3.push_instance_3d(&prec, &fl);
        pv3.push_instance_3d(&prec, &b_near);
        pv3.push_instance_3d(&prec, &b_far);

        AeFrameLightV3 area_pt{};
        area_pt.light_type = 1u;
        area_pt.position[0] = 0.0f; area_pt.position[1] = 3.2f; area_pt.position[2] = 0.0f;
        area_pt.radius = 0.20f; area_pt.range = 18.0f;
        area_pt.color[0] = 1.0f; area_pt.color[1] = 1.0f; area_pt.color[2] = 1.0f;
        area_pt.intensity = 35.0f;
        T1LightExtDesc ext{};
        ext.cast_shadows = true;
        ext.shape        = T1AreaLightShape::Sphere;
        prec.push_area_light(area_pt, ext);

        T1FrameStats st1{}, st2{};
        T1ReadbackData rb1{}, rb2{};
        ok &= check(renderer.render_frame(prec, true, st1, &rb1), "M3 PCSS run1 render");
        ok &= check(renderer.render_frame(prec, true, st2, &rb2), "M3 PCSS run2 render");
        ok &= check(!st1.frame_sha256.empty() && st1.frame_sha256 == st2.frame_sha256,
                    "M3 PCSS 2-run 0-bit SHA-256 determinism");

        // Count partial-shadow transition pixels along horizontal scanline across each shadow edge
        auto count_penumbra_px = [&](float x0, float x1, float z_row) -> int {
            int p0x = 0, p0y = 0, p1x = 0, p1y = 0;
            project(pcam, x0, 0.0f, z_row, p0x, p0y);
            project(pcam, x1, 0.0f, z_row, p1x, p1y);
            const int sx = std::min(p0x, p1x);
            const int ex = std::max(p0x, p1x);
            const int py = (p0y + p1y) / 2;
            double min_l = 1e9, max_l = 0.0;
            for (int x = sx; x <= ex; ++x) {
                const double l = sample_box(rb1, x, py, 0).luma;
                min_l = std::min(min_l, l); max_l = std::max(max_l, l);
            }
            const double lo = min_l + 0.15 * (max_l - min_l);
            const double hi = min_l + 0.85 * (max_l - min_l);
            int pen = 0;
            for (int x = sx; x <= ex; ++x) {
                const double l = sample_box(rb1, x, py, 0).luma;
                if (l > lo && l < hi) ++pen;
            }
            return pen;
        };
        const int pen_contact  = count_penumbra_px(-2.4f, -1.5f, 0.0f);
        const int pen_elevated = count_penumbra_px( 1.2f,  4.2f, 0.0f);
        std::printf("[M3 PCSS Softness] contact_penumbra_px=%d elevated_penumbra_px=%d sha=%s\n",
                    pen_contact, pen_elevated, st1.frame_sha256.substr(0, 16).c_str());
        ok &= check(pen_elevated > pen_contact, "M3 PCSS elevated blocker produces wider soft penumbra than contact blocker");
    }

    // ---------------------------------------------------------------------
    // M4: Non-Zero Per-Pass GPU Timings (Sync Readback + Async 3-Ring)
    // ---------------------------------------------------------------------
    {
        const AeFrameCameraV3 cam = make_cam(0.0f, 3.0f, 5.0f, 0.0f, 0.5f, 0.0f);
        T1MetalFrameRecorder rec;
        rec.reset(kW, kH);
        rec.set_csm_enabled(true);
        rec.set_local_shadows_enabled(true);
        rec.set_sscs_enabled(false);
        const AeFrameRecorderV3 v3 = rec.make_v3_table();
        v3.set_camera(&rec, &cam);
        const AeFrameInstance3DV3 fl = make_inst(1u, floor_mesh, matte_mat, 0.0f, -0.05f, 0.0f, false);
        const AeFrameInstance3DV3 bx = make_inst(2u, unit_mesh, matte_mat, 0.0f, 0.5f, 0.0f, true);
        v3.push_instance_3d(&rec, &fl);
        v3.push_instance_3d(&rec, &bx);
        AeFrameLightV3 sun{};
        sun.light_type = 0u; sun.direction[0] = -0.3f; sun.direction[1] = -0.9f; sun.direction[2] = -0.3f;
        sun.color[0] = 1.0f; sun.color[1] = 1.0f; sun.color[2] = 1.0f; sun.intensity = 2.0f;
        v3.push_light(&rec, &sun);

        T1FrameStats st_sync{};
        T1ReadbackData rb_sync{};
        ok &= check(renderer.render_frame(rec, true, st_sync, &rb_sync), "M4 sync timed render");

        T1FrameStats st_async{};
        for (int f = 0; f < 6; ++f) {
            ok &= check(renderer.render_frame(rec, false, st_async, nullptr), "M4 async timed render");
        }
        renderer.wait_idle();

        std::printf("[M4 Metal GPU Timings Sync]  total=%.3f cull=%.3f cluster=%.3f csm=%.3f raster=%.3f shade=%.3f copy=%.3f ms\n",
                    st_sync.total_gpu_ms, st_sync.cull_gpu_ms, st_sync.cluster_gpu_ms,
                    st_sync.csm_gpu_ms, st_sync.raster_gpu_ms, st_sync.shade_gpu_ms, st_sync.copy_gpu_ms);
        std::printf("[M4 Metal GPU Timings Async] total=%.3f cull=%.3f cluster=%.3f csm=%.3f raster=%.3f shade=%.3f ms\n",
                    st_async.total_gpu_ms, st_async.cull_gpu_ms, st_async.cluster_gpu_ms,
                    st_async.csm_gpu_ms, st_async.raster_gpu_ms, st_async.shade_gpu_ms);
        ok &= check(st_sync.total_gpu_ms > 0.0 && st_sync.cull_gpu_ms > 0.0 &&
                    st_sync.csm_gpu_ms > 0.0 && st_sync.shade_gpu_ms > 0.0,
                    "M4 sync per-pass GPU timestamps are > 0.0 ms");
        ok &= check(st_async.total_gpu_ms > 0.0 && st_async.cull_gpu_ms > 0.0 &&
                    st_async.shade_gpu_ms > 0.0,
                    "M4 async 3-ring per-pass GPU timestamps are > 0.0 ms");
    }

    // ---------------------------------------------------------------------
    // M6: CustomBsdf (Anisotropic Hair + Subsurface Skin thickness_m)
    // ---------------------------------------------------------------------
    {
        // M6a: Anisotropic Kajiya-Kay Hair BSDF
        T1CustomMaterialShaderDesc hair_desc{};
        hair_desc.mode  = T1CustomMaterialMode::CustomBsdf;
        hair_desc.label = "test_anisotropic_hair";
        hair_desc.msl_source = R"MSL(
T1CustomSurfaceOut eval_custom_surface(
    T1CustomVertexIn in,
    constant T1FrameUbo& ubo,
    constant T1CustomUserParams& params,
    texture2d<float> custom_tex,
    sampler custom_samp)
{
    (void)ubo; (void)custom_tex; (void)custom_samp;
    T1CustomSurfaceOut s;
    s.albedo     = float3(0.35f, 0.22f, 0.14f);
    s.normal     = normalize(in.world_normal);
    s.roughness  = 0.25f;
    s.metallic   = 0.0f;
    s.tangent_ws = normalize(params.user_params[0].xyz);
    return s;
}

float3 eval_custom_bsdf(
    T1CustomVertexIn in,
    T1CustomSurfaceOut surf,
    T1LightSample light,
    float3 V,
    constant T1FrameUbo& ubo,
    constant T1CustomUserParams& params)
{
    (void)in; (void)ubo; (void)params;
    float3 T = normalize(surf.tangent_ws);
    float3 H = normalize(light.L_spec + V);
    float TdH = dot(T, H);
    float sinTH = sqrt(max(1.0f - TdH * TdH, 0.0f));
    float spec1 = pow(sinTH, 48.0f) * 1.4f;
    float spec2 = pow(sinTH, 16.0f) * 0.45f;
    float diff  = max(dot(surf.normal, light.L), 0.0f) * 0.25f;
    return (surf.albedo * diff + float3(1.0f, 0.90f, 0.80f) * (spec1 + spec2)) * light.radiance * light.shadow_vis;
}
)MSL";
        std::string diag;
        ok &= check(renderer.set_custom_material_shader(3u, hair_desc, &diag), "M6a compile hair CustomBsdf");
        if (!diag.empty()) std::fprintf(stderr, "M6a diag: %s\n", diag.c_str());

        T1PbrMaterial hair_horiz{};
        hair_horiz.custom_shader_slot = 3u;
        hair_horiz.custom_params[0] = 1.0f; hair_horiz.custom_params[1] = 0.0f; hair_horiz.custom_params[2] = 0.0f; // T along X
        const uint32_t hair_h_mat = renderer.register_material(hair_horiz);

        T1PbrMaterial hair_vert = hair_horiz;
        hair_vert.custom_params[0] = 0.0f; hair_vert.custom_params[1] = 1.0f; hair_vert.custom_params[2] = 0.0f; // T along Y
        const uint32_t hair_v_mat = renderer.register_material(hair_vert);

        // Camera in front (+Z), light offset above (+Y) -> H points along (0, +y, +z) -> perpendicular to X-tangent (high sinTH), aligned with Y-tangent (low sinTH)!
        const AeFrameCameraV3 hcam = make_cam(0.0f, 0.0f, 4.5f, 0.0f, 0.0f, 0.0f);
        T1MetalFrameRecorder hrec;
        hrec.reset(kW, kH);
        hrec.set_local_shadows_enabled(true);
        hrec.set_sscs_enabled(false);
        const AeFrameRecorderV3 hv3 = hrec.make_v3_table();
        hv3.set_camera(&hrec, &hcam);
        const AeFrameInstance3DV3 q1 = make_inst(1u, quad_mesh, hair_h_mat, -1.2f, 0.0f, 0.0f, false);
        const AeFrameInstance3DV3 q2 = make_inst(2u, quad_mesh, hair_v_mat,  1.2f, 0.0f, 0.0f, false);
        hv3.push_instance_3d(&hrec, &q1);
        hv3.push_instance_3d(&hrec, &q2);
        AeFrameLightV3 hl{};
        hl.light_type = 1u; hl.position[0] = 0.0f; hl.position[1] = 3.2f; hl.position[2] = 1.2f;
        hl.radius = 0.05f; hl.range = 15.0f;
        hl.color[0] = 1.0f; hl.color[1] = 1.0f; hl.color[2] = 1.0f; hl.intensity = 22.0f;
        hv3.push_light(&hrec, &hl);

        T1FrameStats hst{};
        T1ReadbackData hrb{};
        ok &= check(renderer.render_frame(hrec, true, hst, &hrb), "M6a hair CustomBsdf render");
        int hx = 0, hy = 0, vx = 0, vy = 0;
        project(hcam, -1.2f, 0.0f, 0.01f, hx, hy);
        project(hcam,  1.2f, 0.0f, 0.01f, vx, vy);
        const RgbSample sh = sample_box(hrb, hx, hy, 2);
        const RgbSample sv = sample_box(hrb, vx, vy, 2);
        std::printf("[M6a Hair CustomBsdf] horiz_tangent_luma=%.1f vert_tangent_luma=%.1f\n", sh.luma, sv.luma);
        ok &= check(sh.luma > sv.luma + 35.0, "M6a anisotropic hair highlight responds strongly to tangent orientation");

        // M6b: Backlit Subsurface Skin Transmission via thickness_m
        T1CustomMaterialShaderDesc sss_desc{};
        sss_desc.mode  = T1CustomMaterialMode::CustomBsdf;
        sss_desc.label = "test_sss_skin";
        sss_desc.msl_source = R"MSL(
T1CustomSurfaceOut eval_custom_surface(
    T1CustomVertexIn in,
    constant T1FrameUbo& ubo,
    constant T1CustomUserParams& params,
    texture2d<float> custom_tex,
    sampler custom_samp)
{
    (void)ubo; (void)params; (void)custom_tex; (void)custom_samp;
    T1CustomSurfaceOut s;
    s.albedo           = float3(0.75f, 0.55f, 0.45f);
    s.normal           = normalize(in.world_normal);
    s.roughness        = 0.45f;
    s.metallic         = 0.0f;
    s.subsurface_color = float3(1.0f, 0.18f, 0.08f);
    return s;
}

float3 eval_custom_bsdf(
    T1CustomVertexIn in,
    T1CustomSurfaceOut surf,
    T1LightSample light,
    float3 V,
    constant T1FrameUbo& ubo,
    constant T1CustomUserParams& params)
{
    (void)in; (void)ubo; (void)params;
    float ndl = max(dot(surf.normal, light.L), 0.0f);
    float3 front_diff = surf.albedo * (ndl * 0.31830988f) * light.shadow_vis;
    float back_dot = saturate(dot(V, -light.L) * 0.7f + 0.3f);
    // Physical Beer-Lambert transmission using shadow-map thickness_m!
    float trans = (light.shadow_vis < 0.99f && light.thickness_m > 0.001f)
                  ? exp(-light.thickness_m * 16.0f) * back_dot
                  : 0.0f;
    return (front_diff + surf.subsurface_color * trans * 1.8f) * light.radiance;
}
)MSL";
        diag.clear();
        ok &= check(renderer.set_custom_material_shader(4u, sss_desc, &diag), "M6b compile skin SSS CustomBsdf");
        if (!diag.empty()) std::fprintf(stderr, "M6b diag: %s\n", diag.c_str());

        T1PbrMaterial skin_mat{};
        skin_mat.custom_shader_slot = 4u;
        const uint32_t skin_mat_id = renderer.register_material(skin_mat);

        // Camera at +Z looking toward 0; point light BEHIND the slabs at z = -1.2!
        const AeFrameCameraV3 scam = make_cam(0.0f, 0.0f, 4.0f, 0.0f, 0.0f, 0.0f);
        T1MetalFrameRecorder srec;
        srec.reset(kW, kH);
        srec.set_local_shadows_enabled(true);
        srec.set_sscs_enabled(false);
        const AeFrameRecorderV3 sv3 = srec.make_v3_table();
        sv3.set_camera(&srec, &scam);
        // Thin 2cm slab on left (back face at z=+0.01, front face at z=-0.01)
        // Thick 35cm slab on right (back face at z=+0.01, front face at z=-0.34 -> center at -0.165)
        const AeFrameInstance3DV3 s_thin  = make_inst(1u, thin_mesh,  skin_mat_id, -1.0f, 0.0f,  0.0f,    true);
        const AeFrameInstance3DV3 s_thick = make_inst(2u, thick_mesh, skin_mat_id,  1.0f, 0.0f, -0.165f, true);
        sv3.push_instance_3d(&srec, &s_thin);
        sv3.push_instance_3d(&srec, &s_thick);

        AeFrameLightV3 back_lt{};
        back_lt.light_type = 1u;
        back_lt.position[0] = 0.0f; back_lt.position[1] = 0.0f; back_lt.position[2] = -1.5f;
        back_lt.radius = 0.05f; back_lt.range = 12.0f;
        back_lt.color[0] = 1.0f; back_lt.color[1] = 1.0f; back_lt.color[2] = 1.0f;
        back_lt.intensity = 18.0f;
        sv3.push_light(&srec, &back_lt);

        T1FrameStats sst{};
        T1ReadbackData srb{};
        ok &= check(renderer.render_frame(srec, true, sst, &srb), "M6b backlit skin SSS render");
        int tx = 0, ty = 0, kx = 0, ky = 0;
        project(scam, -1.0f, 0.0f, 0.01f, tx, ty);
        project(scam,  1.0f, 0.0f, 0.01f, kx, ky);
        const RgbSample s_thn = sample_box(srb, tx, ty, 2);
        const RgbSample s_thk = sample_box(srb, kx, ky, 2);
        std::printf("[M6b Skin SSS thickness_m] thin_2cm=(%.1f,%.1f,%.1f) thick_35cm=(%.1f,%.1f,%.1f)\n",
                    s_thn.r, s_thn.g, s_thn.b, s_thk.r, s_thk.g, s_thk.b);
        ok &= check(s_thn.r > 90.0 && s_thn.r > s_thn.b + 40.0, "M6b thin 2cm backlit slab glows warm red via thickness_m");
        ok &= check(s_thk.r < s_thn.r * 0.35, "M6b thick 35cm backlit slab strongly attenuates transmission");

        renderer.clear_custom_material_shader(3u);
        renderer.clear_custom_material_shader(4u);
    }

    // ---------------------------------------------------------------------
    // M7: Extended Full-Screen Post-Process Sampling local_shadow_atlas
    // ---------------------------------------------------------------------
    {
        T1CustomFullscreenPassDesc ex_desc{};
        ex_desc.stage = T1CustomFullscreenStage::PostTonemapBeforeUi;
        ex_desc.use_extended_context = true;
        ex_desc.label = "test_fs_shadow_atlas_ex";
        ex_desc.msl_source = R"MSL(
float4 eval_custom_fullscreen_ex(
    T1FullscreenContext ctx,
    constant T1FrameUbo& ubo,
    constant T1CustomUserParams& params)
{
    (void)ubo; (void)params;
    float4 src = ctx.source_color.sample(ctx.linear_samp, ctx.uv);
    if (ctx.local_shadow_view_count > 0u && ctx.light_count > 0u) {
        T1LocalShadowViewGpu sv = ctx.local_shadow_views[0];
        float2 auv = sv.atlas_uv_rect.xy + ctx.uv * sv.atlas_uv_rect.zw;
        float sd = ctx.local_shadow_atlas.sample(ctx.nearest_samp, auv);
        // Visualize shadow caster depth (< 0.999) in vivid green channel!
        float occ = (sd < 0.999f) ? 0.9f : 0.0f;
        return float4(src.r * 0.1f, max(src.g * 0.1f, occ), 0.25f, 1.0f);
    }
    return float4(1.0f, 0.0f, 0.0f, 1.0f);
}
)MSL";
        std::string diag;
        ok &= check(renderer.set_custom_fullscreen_pass(ex_desc, &diag), "M7 compile eval_custom_fullscreen_ex");
        if (!diag.empty()) std::fprintf(stderr, "M7 diag: %s\n", diag.c_str());

        const AeFrameCameraV3 cam = make_cam(0.0f, 3.0f, 5.0f, 0.0f, 0.0f, 0.0f);
        T1MetalFrameRecorder rec;
        rec.reset(kW, kH);
        rec.set_local_shadows_enabled(true);
        rec.set_sscs_enabled(false);
        const AeFrameRecorderV3 v3 = rec.make_v3_table();
        v3.set_camera(&rec, &cam);
        const AeFrameInstance3DV3 fl = make_inst(1u, floor_mesh, matte_mat, 0.0f, -0.05f, 0.0f, true);
        const AeFrameInstance3DV3 bx = make_inst(2u, unit_mesh, matte_mat, 0.0f, 0.6f, 0.0f, true);
        v3.push_instance_3d(&rec, &fl);
        v3.push_instance_3d(&rec, &bx);
        AeFrameLightV3 sp{};
        sp.light_type = 2u; // spot -> 1 view directly aiming at box
        sp.position[0] = 0.0f; sp.position[1] = 3.0f; sp.position[2] = 0.0f;
        sp.direction[0] = 0.0f; sp.direction[1] = -1.0f; sp.direction[2] = 0.0f;
        sp.radius = 0.1f; sp.range = 12.0f;
        sp.color[0] = 1.0f; sp.color[1] = 1.0f; sp.color[2] = 1.0f; sp.intensity = 25.0f;
        sp.cos_inner = 0.7f; sp.cos_outer = 0.5f;
        v3.push_light(&rec, &sp);

        T1FrameStats st{};
        T1ReadbackData rb{};
        ok &= check(renderer.render_frame(rec, true, st, &rb), "M7 extended fullscreen render");
        const RgbSample ctr = sample_box(rb, static_cast<int>(kW / 2u), static_cast<int>(kH / 2u), 4);
        std::printf("[M7 FullscreenEx ShadowAtlas] center=(%.1f,%.1f,%.1f)\n", ctr.r, ctr.g, ctr.b);
        ok &= check(ctr.g > 180.0 && ctr.b > 40.0, "M7 eval_custom_fullscreen_ex read real depth from local_shadow_atlas");
        renderer.clear_custom_fullscreen_pass();
    }

    // ---------------------------------------------------------------------
    // M8: Translucent Pass (AlphaBlend + WeightedOit over Opaque Depth)
    // ---------------------------------------------------------------------
    {
        T1PbrMaterial red_ab{};
        red_ab.base_color_factor[0] = 1.0f; red_ab.base_color_factor[1] = 0.05f;
        red_ab.base_color_factor[2] = 0.05f; red_ab.base_color_factor[3] = 0.50f;
        red_ab.pbr_factors[1] = 0.85f;
        red_ab.blend_mode = T1BlendMode::AlphaBlend;
        const uint32_t red_ab_mat = renderer.register_material(red_ab);

        T1PbrMaterial blue_ab = red_ab;
        blue_ab.base_color_factor[0] = 0.05f; blue_ab.base_color_factor[1] = 0.15f;
        blue_ab.base_color_factor[2] = 1.0f;  blue_ab.base_color_factor[3] = 0.50f;
        const uint32_t blue_ab_mat = renderer.register_material(blue_ab);

        T1PbrMaterial red_oit  = red_ab;  red_oit.blend_mode  = T1BlendMode::WeightedOit;
        T1PbrMaterial blue_oit = blue_ab; blue_oit.blend_mode = T1BlendMode::WeightedOit;
        const uint32_t red_oit_mat  = renderer.register_material(red_oit);
        const uint32_t blue_oit_mat = renderer.register_material(blue_oit);

        const AeFrameCameraV3 tcam = make_cam(0.0f, 0.0f, 5.0f, 0.0f, 0.0f, 0.0f);
        auto render_trans_scene = [&](uint32_t front_mat, uint32_t back_mat, bool swap_submit_order) -> T1ReadbackData {
            T1MetalFrameRecorder rec;
            rec.reset(kW, kH);
            rec.set_sscs_enabled(false);
            const AeFrameRecorderV3 v3 = rec.make_v3_table();
            v3.set_camera(&rec, &tcam);
            // Opaque white back wall at z = -1.0, opaque occluder box at left x=-1.5 z=+1.5 (in front of translucent!)
            const AeFrameInstance3DV3 wall = make_inst(1u, wall_mesh, matte_mat, 0.0f, 0.0f, -1.0f, false);
            const AeFrameInstance3DV3 occ  = make_inst(2u, unit_mesh, matte_mat, -1.0f, 0.0f, 1.5f, false);
            const AeFrameInstance3DV3 q_front = make_inst(3u, quad_mesh, front_mat, 0.0f, 0.0f, 0.5f, false);
            const AeFrameInstance3DV3 q_back  = make_inst(4u, quad_mesh, back_mat,  0.0f, 0.0f, 0.0f, false);
            v3.push_instance_3d(&rec, &wall);
            v3.push_instance_3d(&rec, &occ);
            if (!swap_submit_order) {
                v3.push_instance_3d(&rec, &q_front);
                v3.push_instance_3d(&rec, &q_back);
            } else {
                v3.push_instance_3d(&rec, &q_back);
                v3.push_instance_3d(&rec, &q_front);
            }
            AeFrameLightV3 sun{};
            sun.light_type = 0u; sun.direction[0] = 0.0f; sun.direction[1] = 0.0f; sun.direction[2] = -1.0f;
            sun.color[0] = 1.0f; sun.color[1] = 1.0f; sun.color[2] = 1.0f; sun.intensity = 3.0f;
            rec.push_light(sun, false);
            T1FrameStats st{};
            T1ReadbackData rb{};
            ok &= check(renderer.render_frame(rec, true, st, &rb), "M8 translucent render");
            ok &= check(st.nan_inf_count == 0u, "M8 translucent nan_inf_count == 0");
            return rb;
        };

        // AlphaBlend: submit front-first AND back-first -> engine back-to-front sort makes both identical with front red dominating!
        const T1ReadbackData rb_ab1 = render_trans_scene(red_ab_mat, blue_ab_mat, false);
        const T1ReadbackData rb_ab2 = render_trans_scene(red_ab_mat, blue_ab_mat, true);
        int cx = 0, cy = 0, ox = 0, oy = 0;
        project(tcam,  0.2f, 0.0f, 0.5f, cx, cy);
        project(tcam, -0.8f, 0.0f, 2.0f, ox, oy);
        const RgbSample ab1 = sample_box(rb_ab1, cx, cy, 2);
        const RgbSample ab2 = sample_box(rb_ab2, cx, cy, 2);
        const RgbSample ab_occ = sample_box(rb_ab1, ox, oy, 2);

        // WeightedOit: submit in both orders -> order-independent identical blend!
        const T1ReadbackData rb_oit1 = render_trans_scene(red_oit_mat, blue_oit_mat, false);
        const T1ReadbackData rb_oit2 = render_trans_scene(red_oit_mat, blue_oit_mat, true);
        const RgbSample oit1 = sample_box(rb_oit1, cx, cy, 2);
        const RgbSample oit2 = sample_box(rb_oit2, cx, cy, 2);

        std::printf("[M8 Translucent] AB1=(%.1f,%.1f,%.1f) AB2=(%.1f,%.1f,%.1f) Occ=(%.1f,%.1f,%.1f) OIT1=(%.1f,%.1f,%.1f) OIT2=(%.1f,%.1f,%.1f)\n",
                    ab1.r, ab1.g, ab1.b, ab2.r, ab2.g, ab2.b, ab_occ.r, ab_occ.g, ab_occ.b,
                    oit1.r, oit1.g, oit1.b, oit2.r, oit2.g, oit2.b);
        const double ab1_r_lin = inv_aces(srgb_to_lin_approx(ab1.r));
        const double ab1_b_lin = inv_aces(srgb_to_lin_approx(ab1.b));
        ok &= check(ab1.r > ab1.b + 12.0 && ab1_r_lin > ab1_b_lin * 1.35 && ab1.b > 70.0,
                    "M8 AlphaBlend blends front red over back blue over opaque wall");
        ok &= check(std::fabs(ab1.r - ab2.r) < 1.5 && std::fabs(ab1.b - ab2.b) < 1.5,
                    "M8 AlphaBlend back-to-front sort is independent of submission order");
        ok &= check(std::fabs(ab_occ.r - ab_occ.b) < 5.0 && ab_occ.g > 150.0,
                    "M8 opaque front occluder depth-occludes translucent quads");
        ok &= check(oit1.r > 90.0 && oit1.b > 90.0, "M8 WeightedOit composites both translucent layers over opaque wall");
        ok &= check(std::fabs(oit1.r - oit2.r) < 2.0 && std::fabs(oit1.b - oit2.b) < 2.0,
                    "M8 WeightedOit is order-independent");
    }

    // ---------------------------------------------------------------------
    // M9: Anti-Aliasing (Fxaa + 8-Frame Halton Taa) with Crisp 2D UI Isolation
    // ---------------------------------------------------------------------
    {
        const AeFrameCameraV3 acam = make_cam(0.0f, 0.0f, 5.0f, 0.0f, 0.0f, 0.0f);
        auto build_aa_rec = [&](T1MetalFrameRecorder& rec) {
            rec.reset(kW, kH);
            rec.set_sscs_enabled(false);
            const AeFrameRecorderV3 v3 = rec.make_v3_table();
            v3.set_camera(&rec, &acam);
            // High-contrast bright white box rotated 28 degrees over pitch-black background -> classic stair-step diagonal edges!
            const AeFrameInstance3DV3 diag_box = make_inst(1u, unit_mesh, matte_mat, 0.0f, 0.0f, 0.0f, false, 0.488f);
            v3.push_instance_3d(&rec, &diag_box);
            AeFrameLightV3 sun{};
            sun.light_type = 0u; sun.direction[0] = 0.0f; sun.direction[1] = 0.0f; sun.direction[2] = -1.0f;
            sun.color[0] = 1.0f; sun.color[1] = 1.0f; sun.color[2] = 1.0f; sun.intensity = 4.0f;
            rec.push_light(sun, false);
            // Crisp 2D UI rectangle in top-left corner (must NOT be blurred by FXAA or TAA!)
            AeFrame2DRectV3 ui{};
            ui.elem_id = 50u; ui.x = 20.0f; ui.y = 20.0f; ui.w = 80.0f; ui.h = 40.0f;
            ui.fill_rgba8 = 0xFF00FF00u; // Pure G=255
            ui.border_rgba8 = 0xFF0000FFu; // Pure R=255 border
            ui.border_px = 2.0f;
            v3.push_2d_rect(&rec, &ui);
        };

        auto measure_diag_edge_stats = [&](const T1ReadbackData& rb, int& out_aa_mid_px, double& out_roughness) {
            out_aa_mid_px = 0;
            out_roughness = 0.0;
            std::vector<double> edge_x;
            for (int y = 90; y < 270; ++y) {
                // Find first bright edge pixel from left across center box
                double sum_w = 0.0;
                int first_bright = -1;
                for (int x = 180; x < 340; ++x) {
                    const double l = sample_box(rb, x, y, 0).luma;
                    if (l > 15.0 && l < 185.0) ++out_aa_mid_px;
                    if (first_bright < 0 && l > 100.0) first_bright = x;
                    sum_w += l / 255.0;
                }
                if (first_bright > 0) edge_x.push_back(sum_w);
            }
            // Stair-step metric: mean squared second difference of subpixel integrated row coverage!
            if (edge_x.size() >= 3u) {
                double acc = 0.0;
                for (size_t i = 1u; i + 1u < edge_x.size(); ++i) {
                    const double d2 = edge_x[i + 1u] - 2.0 * edge_x[i] + edge_x[i - 1u];
                    acc += d2 * d2;
                }
                out_roughness = acc / static_cast<double>(edge_x.size() - 2u);
            }
        };

        T1MetalFrameRecorder arec;
        build_aa_rec(arec);

        // None
        renderer.set_aa_mode(T1AaMode::None);
        T1FrameStats st_none{}; T1ReadbackData rb_none{};
        ok &= check(renderer.render_frame(arec, true, st_none, &rb_none), "M9 None render");

        // FXAA
        renderer.set_aa_mode(T1AaMode::Fxaa);
        T1FrameStats st_fxaa{}; T1ReadbackData rb_fxaa{};
        ok &= check(renderer.render_frame(arec, true, st_fxaa, &rb_fxaa), "M9 Fxaa render");

        // TAA (8 Halton frames to converge)
        renderer.set_aa_mode(T1AaMode::Taa);
        renderer.reset_taa_history();
        T1FrameStats st_taa{}; T1ReadbackData rb_taa{};
        for (int f = 0; f < 8; ++f) {
            ok &= check(renderer.render_frame(arec, f == 7, st_taa, (f == 7) ? &rb_taa : nullptr), "M9 Taa frame");
        }
        renderer.set_aa_mode(T1AaMode::None);

        int mid_none = 0, mid_fxaa = 0, mid_taa = 0;
        double r_none = 0.0, r_fxaa = 0.0, r_taa = 0.0;
        measure_diag_edge_stats(rb_none, mid_none, r_none);
        measure_diag_edge_stats(rb_fxaa, mid_fxaa, r_fxaa);
        measure_diag_edge_stats(rb_taa,  mid_taa,  r_taa);

        // Check crisp 2D UI border pixel at (20, 20) and interior at (50, 40)
        const RgbSample ui_border_fxaa = sample_box(rb_fxaa, 20, 20, 0);
        const RgbSample ui_border_taa  = sample_box(rb_taa,  20, 20, 0);
        const RgbSample ui_fill_taa    = sample_box(rb_taa,  50, 40, 0);

        std::printf("[M9 AA] None(mid=%d, rough=%.4f) FXAA(mid=%d, rough=%.4f) TAA(mid=%d, rough=%.4f) UI_FXAA=(%.0f,%.0f,%.0f) UI_TAA=(%.0f,%.0f,%.0f)\n",
                    mid_none, r_none, mid_fxaa, r_fxaa, mid_taa, r_taa,
                    ui_border_fxaa.r, ui_border_fxaa.g, ui_border_fxaa.b,
                    ui_border_taa.r, ui_border_taa.g, ui_border_taa.b);
        ok &= check(mid_fxaa > mid_none + 20 && r_fxaa < r_none, "M9 FXAA smooths diagonal edges vs None");
        ok &= check(mid_taa  > mid_none + 20 && r_taa  < r_none, "M9 8-frame Halton TAA smooths diagonal edges vs None");
        ok &= check(ui_border_fxaa.r == 255.0 && ui_border_fxaa.g == 0.0 && ui_border_fxaa.b == 0.0,
                    "M9 2D UI border stays razor-sharp under FXAA");
        ok &= check(ui_border_taa.r == 255.0 && ui_border_taa.g == 0.0 && ui_border_taa.b == 0.0 &&
                    ui_fill_taa.g == 255.0,
                    "M9 2D UI stays razor-sharp under TAA");
    }

    renderer.shutdown();
    return ok ? 0 : 1;
}

#else

// =========================================================================
// Vulkan Verification Suite (T1 / T2 / T3: V1..V4)
// =========================================================================
int run_vulkan_v012_tier(QualityTier tier) {
    bool ok = true;
    const char* tname = (tier == QualityTier::T1) ? "T1" : (tier == QualityTier::T2 ? "T2" : "T3");

    T1VulkanDevice dev;
    T1DeviceConfig dcfg{};
    const char* val_env = std::getenv("AE_VK_VALIDATION");
    dcfg.enable_validation  = (val_env && val_env[0] == '1');
    dcfg.enable_mesh_shader = (tier == QualityTier::T2 || tier == QualityTier::T3);
    dcfg.enable_ray_query   = (tier == QualityTier::T3);
    dcfg.frames_in_flight   = 2u;
    dcfg.app_name           = "ae_v012_gfx_light_bsdf_aa_test";

    std::string err;
    if (!dev.init(dcfg, err)) {
        if (tier != QualityTier::T1) {
            std::printf("[SKIP] Vulkan %s not supported on this GPU: %s\n", tname, err.c_str());
            return 0;
        }
        std::fprintf(stderr, "[FAIL] Vulkan %s T1VulkanDevice::init failed: %s\n", tname, err.c_str());
        return 1;
    }
    if ((tier == QualityTier::T2 && !dev.mesh_shader_enabled()) ||
        (tier == QualityTier::T3 && (!dev.mesh_shader_enabled() || !dev.ray_query_enabled()))) {
        std::printf("[SKIP] Vulkan %s extensions unavailable on %s\n", tname, dev.device_name());
        dev.shutdown();
        return 0;
    }

    T1Renderer renderer;
    T1RendererConfig cfg{};
    cfg.width                  = kW;
    cfg.height                 = kH;
    cfg.max_tier               = tier;
    cfg.active_tier            = tier;
    cfg.csm_resolution         = 1024u;
    cfg.local_shadow_atlas_res = 4096u;
    cfg.local_shadow_tile_res  = 512u;
    cfg.max_local_shadow_views = 64u;
    cfg.max_instances          = 512u;
    cfg.max_materials          = 512u;
    cfg.enable_froxel_vol      = false;
    cfg.enable_translucent     = false;
    cfg.enable_gi              = false;
    if (!renderer.init(dev, cfg, err)) {
        std::fprintf(stderr, "[FAIL] Vulkan %s T1Renderer::init failed: %s\n", tname, err.c_str());
        dev.shutdown();
        return 1;
    }
    renderer.set_compute_sha256_on_readback(true);

    const SimpleMesh floor_geo = make_box_mesh(12.0f, 0.05f, 12.0f);
    const SimpleMesh unit_geo  = make_box_mesh(0.5f, 0.5f, 0.5f);
    const SimpleMesh small_geo = make_box_mesh(0.012f, 0.012f, 0.012f);
    const uint32_t floor_mesh = renderer.register_static_mesh(
        floor_geo.verts.data(), static_cast<uint32_t>(floor_geo.verts.size()),
        floor_geo.indices.data(), static_cast<uint32_t>(floor_geo.indices.size()));
    const uint32_t unit_mesh = renderer.register_static_mesh(
        unit_geo.verts.data(), static_cast<uint32_t>(unit_geo.verts.size()),
        unit_geo.indices.data(), static_cast<uint32_t>(unit_geo.indices.size()));
    const uint32_t small_mesh = renderer.register_static_mesh(
        small_geo.verts.data(), static_cast<uint32_t>(small_geo.verts.size()),
        small_geo.indices.data(), static_cast<uint32_t>(small_geo.indices.size()));

    T1PbrMaterial matte{};
    matte.base_color_factor[0] = 0.85f; matte.base_color_factor[1] = 0.85f;
    matte.base_color_factor[2] = 0.85f; matte.base_color_factor[3] = 1.0f;
    matte.pbr_factors[0] = 0.0f; matte.pbr_factors[1] = 0.90f;
    const uint32_t matte_mat = renderer.register_material(matte);

    auto project = [&](const AeFrameCameraV3& cam, float wx, float wy, float wz, int& px, int& py) -> bool {
        float v[16], p[16], vp[16], ivp[16];
        T1Renderer::compute_camera_matrices(cam, v, p, vp, ivp);
        const float pt[3] = {wx, wy, wz};
        return project_world_to_pixel_vk(vp, kW, kH, pt, px, py);
    };

    // V1: >64 bindless textures (128 textures) + explicit last_error() diagnostics
    {
        std::string reg_err;
        const uint32_t bad = renderer.upload_material_texture_rgba8(nullptr, 0u, 0u, "bad", &reg_err);
        ok &= check(bad == T1_INVALID_INDEX && !reg_err.empty() && !renderer.last_error().empty(),
                    "V1 invalid texture sets explicit last_error()");
        ok &= check(renderer.resource_error_count() == 1u, "V1 resource_error_count == 1");
        renderer.clear_last_error();

        std::vector<uint32_t> tids;
        for (uint32_t i = 0u; i < 128u; ++i) {
            uint8_t px[16];
            uint8_t r = (i == 96u) ? 20u : 230u;
            uint8_t g = (i == 96u) ? 235u : 25u;
            uint8_t b = (i == 127u) ? 240u : 25u;
            if (i == 127u) { r = 20u; g = 30u; }
            for (int k = 0; k < 4; ++k) {
                px[k * 4 + 0] = r; px[k * 4 + 1] = g; px[k * 4 + 2] = b; px[k * 4 + 3] = 255u;
            }
            const uint32_t tid = renderer.upload_material_texture_rgba8(px, 2u, 2u, "vk_tex");
            ok &= check(tid != T1_INVALID_INDEX, "V1 upload >64 bindless texture succeeds");
            tids.push_back(tid);
        }
        T1PbrMaterial m96{};  m96.tex_indices[0] = tids[96u];  m96.pbr_factors[1] = 0.85f;
        T1PbrMaterial m127{}; m127.tex_indices[0] = tids[127u]; m127.pbr_factors[1] = 0.85f;
        const uint32_t mat96  = renderer.register_material(m96);
        const uint32_t mat127 = renderer.register_material(m127);

        const AeFrameCameraV3 cam = make_cam(0.0f, 0.0f, 6.0f, 0.0f, 0.0f, 0.0f);
        T1FrameRecorder rec;
        rec.reset(kW, kH);
        rec.set_sscs_enabled(false);
        const AeFrameRecorderV3 v3 = rec.make_v3_table();
        v3.set_camera(&rec, &cam);
        const AeFrameInstance3DV3 i1 = make_inst(1u, unit_mesh, mat96,  -1.0f, 0.0f, 0.0f, false);
        const AeFrameInstance3DV3 i2 = make_inst(2u, unit_mesh, mat127,  1.0f, 0.0f, 0.0f, false);
        v3.push_instance_3d(&rec, &i1);
        v3.push_instance_3d(&rec, &i2);
        AeFrameLightV3 sun{};
        sun.light_type = 0u; sun.direction[2] = -1.0f;
        sun.color[0] = 1.0f; sun.color[1] = 1.0f; sun.color[2] = 1.0f; sun.intensity = 2.8f;
        rec.push_light(sun, false);
        T1FrameStats st{}; T1ReadbackData rb{};
        ok &= check(renderer.render_frame(rec, true, false, st, &rb), "V1 render 128 bindless textures");
        ok &= check(st.resource_error_count == 1u, "V1 stats.resource_error_count == 1");
        int x1 = 0, y1 = 0, x2 = 0, y2 = 0;
        project(cam, -1.0f, 0.0f, 0.5f, x1, y1);
        project(cam,  1.0f, 0.0f, 0.5f, x2, y2);
        const RgbSample s1 = sample_box(rb, x1, y1, 2);
        const RgbSample s2 = sample_box(rb, x2, y2, 2);
        std::printf("[Vulkan %s V1 Bindless 128] #96=(%.0f,%.0f,%.0f) #127=(%.0f,%.0f,%.0f)\n",
                    tname, s1.r, s1.g, s1.b, s2.r, s2.g, s2.b);
        ok &= check(s1.g > s1.r + 70.0 && s1.g > s1.b + 70.0, "V1 slot 96 renders green");
        ok &= check(s2.b > s2.r + 70.0 && s2.b > s2.g + 70.0, "V1 slot 127 renders blue");
    }

    // V4: Zero default ambient in T1SceneAtmosphere{}
    {
        const AeFrameCameraV3 cam = make_cam(0.0f, 3.0f, 4.0f, 0.0f, 0.0f, 0.0f);
        T1FrameRecorder rec;
        rec.reset(kW, kH);
        rec.set_sscs_enabled(false);
        const AeFrameRecorderV3 v3 = rec.make_v3_table();
        v3.set_camera(&rec, &cam);
        const AeFrameInstance3DV3 fl = make_inst(1u, floor_mesh, matte_mat, 0.0f, -0.05f, 0.0f, false);
        v3.push_instance_3d(&rec, &fl);
        T1FrameStats st{}; T1ReadbackData rb{};
        ok &= check(renderer.render_frame(rec, true, false, st, &rb), "V4 default dark room render");
        int fx = 0, fy = 0;
        project(cam, 0.0f, 0.0f, 0.0f, fx, fy);
        const RgbSample s_dark = sample_box(rb, fx, fy, 2);

        rec.set_atmosphere(T1SceneAtmosphere::outdoor_preset());
        T1FrameStats st2{}; T1ReadbackData rb2{};
        ok &= check(renderer.render_frame(rec, true, false, st2, &rb2), "V4 outdoor_preset render");
        const RgbSample s_out = sample_box(rb2, fx, fy, 2);
        std::printf("[Vulkan %s V4 Dark] default=%.2f outdoor=%.2f\n", tname, s_dark.luma, s_out.luma);
        ok &= check(s_dark.luma <= 0.5, "V4 default T1SceneAtmosphere{} dark room luma == 0");
        ok &= check(s_out.luma > 40.0,  "V4 outdoor_preset() illuminates floor");
    }

    // V2: Close-range 1.5 cm local shadow caster
    {
        const AeFrameCameraV3 cam = make_cam(0.0f, 2.2f, 2.6f, 0.0f, 0.0f, 0.0f);
        T1FrameRecorder rec;
        rec.reset(kW, kH);
        rec.set_local_shadows_enabled(true);
        rec.set_sscs_enabled(false);
        const AeFrameRecorderV3 v3 = rec.make_v3_table();
        v3.set_camera(&rec, &cam);
        const AeFrameInstance3DV3 fl = make_inst(1u, floor_mesh, matte_mat, 0.0f, -0.05f, 0.0f, false);
        // 2.4cm cube centered at (0, 0.973, 0) -> top face is 1.5 cm from point light at (0, 1.0, 0)
        // Shadow half-width on floor = 0.012 / 0.015 = 0.80 m -> (0,0,0) occluded, (1.4,0,0) lit.
        const AeFrameInstance3DV3 caster = make_inst(2u, small_mesh, matte_mat, 0.0f, 0.973f, 0.0f, true);
        v3.push_instance_3d(&rec, &fl);
        v3.push_instance_3d(&rec, &caster);
        AeFrameLightV3 pt{};
        pt.light_type = 1u; pt.position[1] = 1.0f; pt.range = 10.0f;
        pt.color[0] = 1.0f; pt.color[1] = 1.0f; pt.color[2] = 1.0f; pt.intensity = 10.0f;
        v3.push_light(&rec, &pt);
        T1FrameStats st{}; T1ReadbackData rb{};
        ok &= check(renderer.render_frame(rec, true, false, st, &rb), "V2 close shadow render");
        int ox = 0, oy = 0, lx = 0, ly = 0;
        project(cam, 0.0f, 0.0f, 0.0f, ox, oy);
        project(cam, 1.4f, 0.0f, 0.0f, lx, ly);
        const RgbSample so = sample_box(rb, ox, oy, 2);
        const RgbSample sl = sample_box(rb, lx, ly, 2);

        // Verify per-light shadow_near_m=0.25 override clips the 1.5 cm caster
        T1FrameRecorder rec_fn;
        rec_fn.reset(kW, kH);
        rec_fn.set_local_shadows_enabled(true);
        rec_fn.set_sscs_enabled(false);
        const AeFrameRecorderV3 v3b = rec_fn.make_v3_table();
        v3b.set_camera(&rec_fn, &cam);
        v3b.push_instance_3d(&rec_fn, &fl);
        v3b.push_instance_3d(&rec_fn, &caster);
        rec_fn.push_light(pt, true, 0.25f);
        T1FrameStats st_fn{}; T1ReadbackData rb_fn{};
        ok &= check(renderer.render_frame(rec_fn, true, false, st_fn, &rb_fn), "V2 custom shadow_near_m=0.25 render");
        const RgbSample sc = sample_box(rb_fn, ox, oy, 2);

        std::printf("[Vulkan %s V2 Close 1.5cm] lit=%.1f occ=%.1f near025=%.1f\n", tname, sl.luma, so.luma, sc.luma);
        ok &= check(sl.luma > 80.0 && so.luma < 10.0, "V2 1.5cm close caster produces dark shadow out-of-the-box");
        ok &= check(sc.luma > 100.0, "V2 per-light shadow_near_m=0.25 override works");
    }

    // V3: True inverse-square falloff (10cm & 50cm) + PCSS contact-sharp vs elevated-soft penumbra
    {
        const AeFrameCameraV3 cam = make_cam(0.0f, 1.8f, 1.8f, 0.0f, 0.0f, 0.0f);
        auto measure_hdr = [&](float dist_m, float intensity) -> double {
            T1FrameRecorder rec;
            rec.reset(kW, kH);
            rec.set_local_shadows_enabled(false);
            rec.set_sscs_enabled(false);
            const AeFrameRecorderV3 v3 = rec.make_v3_table();
            v3.set_camera(&rec, &cam);
            const AeFrameInstance3DV3 fl = make_inst(1u, floor_mesh, matte_mat, 0.0f, -0.05f, 0.0f, false);
            v3.push_instance_3d(&rec, &fl);
            AeFrameLightV3 pt{};
            pt.light_type = 1u; pt.position[1] = dist_m; pt.radius = 0.0f; pt.range = 10.0f;
            pt.color[0] = 1.0f; pt.color[1] = 1.0f; pt.color[2] = 1.0f; pt.intensity = intensity;
            rec.push_light(pt, false);
            T1FrameStats st{}; T1ReadbackData rb{};
            ok &= check(renderer.render_frame(rec, true, false, st, &rb), "V3 falloff render");
            int cx = 0, cy = 0;
            project(cam, 0.0f, 0.0f, 0.0f, cx, cy);
            return inv_aces(srgb_to_lin_approx(sample_box(rb, cx, cy, 1).luma));
        };
        const double h10  = measure_hdr(0.10f, 1.5f * 0.01f);
        const double h50  = measure_hdr(0.50f, 1.5f * 0.25f);
        const double h150 = measure_hdr(1.50f, 1.5f * 2.25f);
        const double r10  = h10 / std::max(h150, 1e-6);
        const double r50  = h50 / std::max(h150, 1e-6);

        // PCSS penumbra widening
        const AeFrameCameraV3 pcam = make_cam(0.0f, 5.5f, 5.5f, 0.0f, 0.0f, 0.0f, 45.0f);
        T1FrameRecorder prec;
        prec.reset(kW, kH);
        prec.set_local_shadows_enabled(true);
        prec.set_sscs_enabled(false);
        const AeFrameRecorderV3 pv3 = prec.make_v3_table();
        pv3.set_camera(&prec, &pcam);
        const AeFrameInstance3DV3 fl = make_inst(1u, floor_mesh, matte_mat, 0.0f, -0.05f, 0.0f, false);
        const AeFrameInstance3DV3 b_near = make_inst(2u, unit_mesh, matte_mat, -1.2f, 0.5f, 0.0f, true);
        const AeFrameInstance3DV3 b_far  = make_inst(3u, unit_mesh, matte_mat,  1.2f, 1.8f, 0.0f, true);
        pv3.push_instance_3d(&prec, &fl);
        pv3.push_instance_3d(&prec, &b_near);
        pv3.push_instance_3d(&prec, &b_far);
        AeFrameLightV3 apt{};
        apt.light_type = 1u; apt.position[1] = 3.2f; apt.radius = 0.20f; apt.range = 18.0f;
        apt.color[0] = 1.0f; apt.color[1] = 1.0f; apt.color[2] = 1.0f; apt.intensity = 35.0f;
        T1LightExtDesc ext{}; ext.cast_shadows = true; ext.shape = T1AreaLightShape::Sphere;
        prec.push_area_light(apt, ext);

        T1FrameStats st1{}, st2{}; T1ReadbackData rb1{}, rb2{};
        renderer.reset_temporal_history();
        ok &= check(renderer.render_frame(prec, true, false, st1, &rb1), "V3 PCSS run1");
        renderer.reset_temporal_history();
        ok &= check(renderer.render_frame(prec, true, false, st2, &rb2), "V3 PCSS run2");
        ok &= check(!st1.frame_sha256.empty() && st1.frame_sha256 == st2.frame_sha256,
                    "V3 PCSS 2-run 0-bit SHA-256 determinism");

        auto count_pen = [&](float x0, float x1) -> int {
            int p0x = 0, p0y = 0, p1x = 0, p1y = 0;
            project(pcam, x0, 0.0f, 0.0f, p0x, p0y);
            project(pcam, x1, 0.0f, 0.0f, p1x, p1y);
            const int sx = std::min(p0x, p1x), ex = std::max(p0x, p1x), py = (p0y + p1y) / 2;
            double mn = 1e9, mx = 0.0;
            for (int x = sx; x <= ex; ++x) {
                const double l = sample_box(rb1, x, py, 0).luma;
                mn = std::min(mn, l); mx = std::max(mx, l);
            }
            const double lo = mn + 0.15 * (mx - mn), hi = mn + 0.85 * (mx - mn);
            int pen = 0;
            for (int x = sx; x <= ex; ++x) {
                const double l = sample_box(rb1, x, py, 0).luma;
                if (l > lo && l < hi) ++pen;
            }
            return pen;
        };
        const int pen_c = count_pen(-2.4f, -1.5f);
        const int pen_e = count_pen( 1.2f,  4.2f);
        std::printf("[Vulkan %s V3 Falloff+PCSS] r10=%.3f r50=%.3f contact_px=%d elevated_px=%d sha=%s\n",
                    tname, r10, r50, pen_c, pen_e, st1.frame_sha256.substr(0, 16).c_str());
        ok &= check(r10 > 0.88 && r10 < 1.15 && r50 > 0.88 && r50 < 1.15, "V3 true 1/d^2 falloff at 10cm & 50cm");
        ok &= check(pen_e > pen_c, "V3 PCSS elevated blocker penumbra wider than contact blocker");
    }

    renderer.shutdown();
    dev.shutdown();
    return ok ? 0 : 1;
}

#endif

} // namespace

int main() {
#if defined(__APPLE__)
    const int rc = run_metal_v012_suite();
    std::printf("ae_v012_gfx_light_bsdf_aa_test (Metal): %s\n", rc == 0 ? "PASS" : "FAIL");
    return rc;
#else
    int rc = 0;
    rc |= run_vulkan_v012_tier(QualityTier::T1);
    rc |= run_vulkan_v012_tier(QualityTier::T2);
    rc |= run_vulkan_v012_tier(QualityTier::T3);
    std::printf("ae_v012_gfx_light_bsdf_aa_test (Vulkan T1/T2/T3): %s\n", rc == 0 ? "PASS" : "FAIL");
    return rc;
#endif
}
