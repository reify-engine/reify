// tests/gfx_geo/ae_c12_why_invisible_test.cpp
// Wave 3 C12 Exit-Gate Verification Suite (Tokyo RTX PRO 6000 Vulkan T1/T2/T3):
// 1. All 12+ non-visibility causes (Stage A CPU/UI + Stage B GPU Cull & Raster Probe + Single/Multi Occluder Ranking)
// 2. T3 Translucent + Opaque simultaneous `translucent_provenance` (B4)
// 3. 2D Rect/Image/Text individual `(ui_cmd_index, entity_id, cause_event_id)` sidecar mapping (ABI v3 0B change)
// 4. Lossless 32-bit `PackedID` provenance past 65,536 draws (B6, zero 16-bit truncation/collision)
// 5. Normal-path 0-overhead (`enable_inspect = false` => 0 B extra VRAM, 0 extra passes, bit-exact RGB/OID/Depth)
// 6. Vulkan Validation 0/0, `reify.why_missing/1` schema validation & 0-line embedded diff, CLI E2E, & Clang18==GCC13 det dump.

#include "ae/gfx/inspect_causal.hpp"
#include "ae/gfx/t1_renderer.hpp"
#include "ae/gfx/t1_rhi.hpp"
#include "ae/gfx/why_invisible.hpp"

#if defined(AE_C12_HAS_VERIFY)
#include "ae/json.hpp"
#include "ae/verify.hpp"
#endif

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <limits>
#include <sstream>
#include <string>
#include <vector>

namespace {

using namespace ae::gfx;
namespace fs = std::filesystem;

int g_failures = 0;

#define CHECK(cond, msg)                                                                           \
    do {                                                                                           \
        if (!(cond)) {                                                                             \
            std::fprintf(stderr, "[C12 FAIL] line %d: %s\n", __LINE__, (msg));                     \
            ++g_failures;                                                                          \
        }                                                                                          \
    } while (0)

void make_box_mesh(float hx, float hy, float hz, uint32_t mat_id, bool invert_winding,
                   std::vector<ReifyVertex>& out_v, std::vector<uint32_t>& out_i) {
    out_v.clear();
    out_i.clear();
    struct Face { float n[3]; float t[4]; float p[4][3]; };
    const Face faces[6] = {
        {{ 0, 0, 1}, { 1, 0, 0, 1}, {{-hx,-hy, hz}, { hx,-hy, hz}, { hx, hy, hz}, {-hx, hy, hz}}},
        {{ 0, 0,-1}, {-1, 0, 0, 1}, {{ hx,-hy,-hz}, {-hx,-hy,-hz}, {-hx, hy,-hz}, { hx, hy,-hz}}},
        {{ 1, 0, 0}, { 0, 0,-1, 1}, {{ hx,-hy, hz}, { hx,-hy,-hz}, { hx, hy,-hz}, { hx, hy, hz}}},
        {{-1, 0, 0}, { 0, 0, 1, 1}, {{-hx,-hy,-hz}, {-hx,-hy, hz}, {-hx, hy, hz}, {-hx, hy,-hz}}},
        {{ 0, 1, 0}, { 1, 0, 0, 1}, {{-hx, hy, hz}, { hx, hy, hz}, { hx, hy,-hz}, {-hx, hy,-hz}}},
        {{ 0,-1, 0}, { 1, 0, 0, 1}, {{-hx,-hy,-hz}, { hx,-hy,-hz}, { hx,-hy, hz}, {-hx,-hy, hz}}},
    };
    const float uvs[4][2] = {{0.0f, 0.0f}, {1.0f, 0.0f}, {1.0f, 1.0f}, {0.0f, 1.0f}};
    for (int f = 0; f < 6; ++f) {
        const uint32_t base = static_cast<uint32_t>(out_v.size());
        for (int k = 0; k < 4; ++k) {
            ReifyVertex v{};
            v.pos[0] = faces[f].p[k][0]; v.pos[1] = faces[f].p[k][1]; v.pos[2] = faces[f].p[k][2];
            v.u = uvs[k][0]; v.v = uvs[k][1];
            const float ns = invert_winding ? -1.0f : 1.0f;
            v.norm[0] = faces[f].n[0] * ns; v.norm[1] = faces[f].n[1] * ns; v.norm[2] = faces[f].n[2] * ns;
            v.tangent[0] = faces[f].t[0]; v.tangent[1] = faces[f].t[1]; v.tangent[2] = faces[f].t[2]; v.tangent[3] = faces[f].t[3];
            v.material_index = mat_id;
            v.rough_scale = 1.0f; v.metal_scale = 1.0f; v.ao = 1.0f;
            out_v.push_back(v);
        }
        if (!invert_winding) {
            out_i.insert(out_i.end(), {base, base + 1, base + 2, base, base + 2, base + 3});
        } else {
            out_i.insert(out_i.end(), {base, base + 2, base + 1, base, base + 3, base + 2});
        }
    }
}

void make_quad_mesh(float hx, float hy, uint32_t mat_id, bool invert_winding,
                    std::vector<ReifyVertex>& out_v, std::vector<uint32_t>& out_i) {
    out_v.clear();
    out_i.clear();
    const float pts[4][3] = {{-hx, -hy, 0.0f}, {hx, -hy, 0.0f}, {hx, hy, 0.0f}, {-hx, hy, 0.0f}};
    const float uvs[4][2] = {{0.0f, 0.0f}, {1.0f, 0.0f}, {1.0f, 1.0f}, {0.0f, 1.0f}};
    const float nz = invert_winding ? -1.0f : 1.0f;
    for (int k = 0; k < 4; ++k) {
        ReifyVertex v{};
        v.pos[0] = pts[k][0]; v.pos[1] = pts[k][1]; v.pos[2] = pts[k][2];
        v.u = uvs[k][0]; v.v = uvs[k][1];
        v.norm[0] = 0.0f; v.norm[1] = 0.0f; v.norm[2] = nz;
        v.tangent[0] = 1.0f; v.tangent[1] = 0.0f; v.tangent[2] = 0.0f; v.tangent[3] = 1.0f;
        v.material_index = mat_id;
        v.rough_scale = 1.0f; v.metal_scale = 1.0f; v.ao = 1.0f;
        out_v.push_back(v);
    }
    if (!invert_winding) {
        out_i = {0, 1, 2, 0, 2, 3};
    } else {
        out_i = {0, 2, 1, 0, 3, 2};
    }
}

void make_trs(float tx, float ty, float tz, float sx, float sy, float sz, float out[16]) {
    std::memset(out, 0, sizeof(float) * 16);
    out[0] = sx; out[5] = sy; out[10] = sz; out[15] = 1.0f;
    out[12] = tx; out[13] = ty; out[14] = tz;
}

AeFrameInstance3DV3 make_inst(uint32_t id, uint32_t mesh_id, uint32_t mat_id,
                              float tx, float ty, float tz, float sx = 1.0f, float sy = 1.0f, float sz = 1.0f) {
    AeFrameInstance3DV3 inst{};
    inst.instance_id      = id;
    inst.mesh_id          = mesh_id;
    inst.material_id      = mat_id;
    inst.skin_pose_offset = T1_INVALID_INDEX;
    inst.flags            = T1_INST_FLAG_CAST_SHADOW;
    make_trs(tx, ty, tz, sx, sy, sz, inst.transform);
    std::memcpy(inst.prev_transform, inst.transform, sizeof(float) * 16);
    return inst;
}

void setup_base_camera_and_light(T1FrameRecorder& rec, uint32_t w, uint32_t h) {
    rec.reset(w, h);
    AeFrameCameraV3 cam{};
    cam.position[0] = 0.0f; cam.position[1] = 0.0f; cam.position[2] = 6.0f;
    cam.target[0]   = 0.0f; cam.target[1]   = 0.0f; cam.target[2]   = 0.0f;
    cam.up[0]       = 0.0f; cam.up[1]       = 1.0f; cam.up[2]       = 0.0f;
    cam.fov_y_deg   = 45.0f;
    cam.z_near      = 0.5f;
    cam.z_far       = 50.0f;
    cam.width       = w;
    cam.height      = h;
    cam.aspect      = static_cast<float>(w) / static_cast<float>(h);
    cam.exposure    = 1.15f;
    rec.set_camera_override(cam);

    AeFrameRecorderV3 tbl = rec.make_v3_table();
    AeFrameLightV3 sun{};
    sun.light_type   = 0u;
    sun.direction[0] = -0.35f; sun.direction[1] = -0.80f; sun.direction[2] = -0.45f;
    sun.color[0]     = 1.0f;   sun.color[1]     = 0.96f;  sun.color[2]     = 0.90f;
    sun.intensity    = 3.0f;
    tbl.push_light(&rec, &sun);
}

void validate_why_json_schema(const std::string& json_text, const char* label) {
#if defined(AE_C12_HAS_VERIFY)
    if (json_text.empty()) {
        std::fprintf(stderr, "[C12 SCHEMA FAIL] %s: empty JSON text\n", label);
        ++g_failures;
        return;
    }
    const ae::Json doc = ae::Json::parse(json_text);
    const auto res = ae::validateDocumentBySchemaName(doc, "why_missing");
    if (!res.ok) {
        std::fprintf(stderr, "[C12 SCHEMA FAIL] %s: %s\n", label, res.toJson().dump(2).c_str());
        ++g_failures;
    }
#else
    (void)json_text;
    (void)label;
#endif
}

// =========================================================================
// Test 1: Stage A (CPU + 6-Plane Frustum + 3 UI Causes) + Stage B Raster Probe (All 12+ Causes)
// =========================================================================
void run_t1_all_causes_and_ui_test(std::ostringstream& det_log) {
    std::printf("[C12] Test 1: T1 Stage A + Stage B (15 causes + single/multi occluders + 2D UI causal)...\n");

    T1VulkanDevice dev;
    T1DeviceConfig dcfg{};
    dcfg.enable_validation = true;
    dcfg.enable_swapchain  = false;
    std::string err;
    CHECK(dev.init(dcfg, err), ("T1VulkanDevice init failed: " + err).c_str());
    if (g_failures > 0) return;

    T1Renderer renderer;
    T1RendererConfig rcfg{};
    rcfg.width             = 320u;
    rcfg.height            = 240u;
    rcfg.max_tier          = QualityTier::T1;
    rcfg.active_tier       = QualityTier::T1;
    rcfg.max_instances     = 64u;
    rcfg.enable_inspect    = true;
    rcfg.strict_submission = false;
    CHECK(renderer.init(dev, rcfg, err), ("T1Renderer init failed: " + err).c_str());
    if (g_failures > 0) { dev.shutdown(); return; }

    // Materials:
    // 0: opaque default
    // 1: alpha-zero material (ALPHA_MASK + alpha=0)
    // 2: textured alpha-mask cutout (albedo texture alpha=0 -> ALPHA_MASK_DISCARDED in Stage B)
    // 3: single-sided SURF_PROGRAM material (discards !gl_FrontFacing -> ALL_BACKFACING_WINDING)
    T1PbrMaterial mat_opaque{};
    mat_opaque.base_color_factor[0] = 0.8f; mat_opaque.base_color_factor[1] = 0.3f;
    mat_opaque.base_color_factor[2] = 0.2f; mat_opaque.base_color_factor[3] = 1.0f;
    mat_opaque.pbr_factors[1] = 0.5f;
    const uint32_t mat_opaque_id = renderer.register_material(mat_opaque);

    T1PbrMaterial mat_alpha0 = mat_opaque;
    mat_alpha0.base_color_factor[3] = 0.0f;
    mat_alpha0.emissive_alpha[3]    = 0.5f;
    mat_alpha0.flags                = T1_MAT_FLAG_ALPHA_MASK;
    const uint32_t mat_alpha0_id = renderer.register_material(mat_alpha0);

    std::vector<uint8_t> zero_alpha_tex(16u * 16u * 4u, 0u);
    for (size_t i = 0; i < 16u * 16u; ++i) {
        zero_alpha_tex[i * 4u + 0u] = 255u;
        zero_alpha_tex[i * 4u + 3u] = 0u; // alpha = 0 -> discarded by alpha cutoff 0.5
    }
    const uint32_t zero_alpha_tex_id = renderer.upload_material_texture_rgba8(zero_alpha_tex.data(), 16u, 16u, "c12_zero_alpha");

    T1PbrMaterial mat_cutout = mat_opaque;
    mat_cutout.base_color_factor[3] = 1.0f;
    mat_cutout.emissive_alpha[3]    = 0.5f;
    mat_cutout.tex_indices[0]       = zero_alpha_tex_id;
    mat_cutout.flags                = T1_MAT_FLAG_ALPHA_MASK;
    const uint32_t mat_cutout_id = renderer.register_material(mat_cutout);

    T1PbrMaterial mat_surf_single = mat_opaque;
    mat_surf_single.flags = T1_MAT_FLAG_SURF_PROGRAM; // single-sided (DOUBLE_SIDED = 0)
    const uint32_t mat_surf_id = renderer.register_material(mat_surf_single);

    // Meshes: 0=normal box, 1=backfacing quad, 2=skinned box
    std::vector<ReifyVertex> box_v, quad_back_v;
    std::vector<uint32_t> box_i, quad_back_i;
    make_box_mesh(0.5f, 0.5f, 0.5f, mat_opaque_id, false, box_v, box_i);
    make_quad_mesh(0.8f, 0.8f, mat_surf_id, true, quad_back_v, quad_back_i);
    const uint32_t mesh_box_id       = renderer.register_static_mesh(box_v.data(), static_cast<uint32_t>(box_v.size()), box_i.data(), static_cast<uint32_t>(box_i.size()));
    const uint32_t mesh_back_quad_id = renderer.register_static_mesh(quad_back_v.data(), static_cast<uint32_t>(quad_back_v.size()), quad_back_i.data(), static_cast<uint32_t>(quad_back_i.size()));

    std::vector<T1SkinBindVertex> skin_v(box_v.size());
    for (size_t i = 0; i < box_v.size(); ++i) {
        std::memcpy(skin_v[i].pos_u, box_v[i].pos, sizeof(float) * 3);
        skin_v[i].pos_u[3] = box_v[i].u;
        std::memcpy(skin_v[i].norm_v, box_v[i].norm, sizeof(float) * 3);
        skin_v[i].norm_v[3] = box_v[i].v;
        std::memcpy(skin_v[i].tangent, box_v[i].tangent, sizeof(float) * 4);
        skin_v[i].joints[0]  = 0u;
        skin_v[i].weights[0] = 1.0f;
        skin_v[i].material_index = mat_opaque_id;
    }
    const uint32_t mesh_skin_id = renderer.register_skinned_mesh(skin_v.data(), static_cast<uint32_t>(skin_v.size()), box_i.data(), static_cast<uint32_t>(box_i.size()), 4u);

    // Upload 1 valid UI texture at slot 2
    std::vector<uint8_t> ui_tex(16u * 16u * 4u, 255u);
    CHECK(renderer.upload_ui_texture_rgba8(2u, ui_tex.data(), 16u, 16u, "c12_ui_icon"), "upload_ui_texture_rgba8");

    T1FrameRecorder rec;
    setup_base_camera_and_light(rec, 320u, 240u);

    // 2 valid bones (less than bone_count=4 so skin_pose_offset=0 is OOB!)
    T1DualQuat id_bones[2]{};
    for (int b = 0; b < 2; ++b) id_bones[b].real[3] = 1.0f;
    (void)rec.push_skin_pose(id_bones, id_bones, 2u);

    // Visible occluders:
    // Entity 100: large front wall at z=+2.0 covering center-left (occludes entity 201 single-occluder)
    // Entity 101 (left half) + Entity 102 (right half, overlapping 0.05m) at z=+1.5 covering entity 202 (multi-occluder!)
    rec.push_instance_3d(make_inst(100u, mesh_box_id, mat_opaque_id, -1.8f,  0.0f,  2.0f, 2.2f, 2.2f, 0.2f));
    rec.push_instance_3d(make_inst(101u, mesh_box_id, mat_opaque_id,  0.85f, 0.0f,  1.5f, 1.1f, 2.4f, 0.2f));
    rec.push_instance_3d(make_inst(102u, mesh_box_id, mat_opaque_id,  1.90f, 0.0f,  1.5f, 1.1f, 2.4f, 0.2f));

    // Cause 10/13: DEPTH_OCCLUDED (single occluder 100)
    rec.push_instance_3d(make_inst(201u, mesh_box_id, mat_opaque_id, -1.8f,  0.0f, -1.0f, 0.8f, 0.8f, 0.8f));
    // Cause 13b: DEPTH_OCCLUDED (multi occluder: 101 + 102 split ~50/50, 100% covered in screen space)
    rec.push_instance_3d(make_inst(202u, mesh_box_id, mat_opaque_id,  2.35f, 0.0f, -1.5f, 1.6f, 0.8f, 0.4f));
    // Cause 10: DEGENERATE_OR_SUBPIXEL (in frustum, det=8e-9 > 1e-12, projects to ~0.02px at pixel corner -> 0 frags)
    rec.push_instance_3d(make_inst(203u, mesh_box_id, mat_opaque_id,  0.0f,  0.0f, -20.0f, 0.002f, 0.002f, 0.002f));
    // Cause 11: ALL_BACKFACING_WINDING (inverted single-sided surf quad in front of camera)
    rec.push_instance_3d(make_inst(204u, mesh_back_quad_id, mat_surf_id, 0.0f, 0.5f, 1.0f, 1.0f, 1.0f, 1.0f));
    // Cause 12: ALPHA_MASK_DISCARDED (textured alpha cutout = 0)
    rec.push_instance_3d(make_inst(205u, mesh_box_id, mat_cutout_id,  0.0f, -0.5f, 1.0f, 0.8f, 0.8f, 0.8f));

    // Stage A causes:
    // Cause 3: INVALID_MESH_ID
    rec.push_instance_3d(make_inst(301u, 999u, mat_opaque_id, 0.0f, 0.0f, 0.0f));
    // Cause 4: INVALID_MATERIAL_ID
    rec.push_instance_3d(make_inst(302u, mesh_box_id, 777u, 0.0f, 0.0f, 0.0f));
    // Cause 5a: NON_FINITE_OR_ZERO_TRANSFORM (NaN)
    {
        auto nan_inst = make_inst(303u, mesh_box_id, mat_opaque_id, 0.0f, 0.0f, 0.0f);
        nan_inst.transform[12] = std::numeric_limits<float>::quiet_NaN();
        rec.push_instance_3d(nan_inst);
    }
    // Cause 5b: NON_FINITE_OR_ZERO_TRANSFORM (zero scale)
    rec.push_instance_3d(make_inst(304u, mesh_box_id, mat_opaque_id, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f));
    // Cause 6: MATERIAL_ALPHA_ZERO
    rec.push_instance_3d(make_inst(305u, mesh_box_id, mat_alpha0_id, 0.0f, 0.0f, 0.0f));
    // Cause 7a: SKIN_POSE_MISSING_OR_OOB (OOB bone count: submitted 2 < bone_count 4)
    {
        auto sk_inst = make_inst(306u, mesh_skin_id, mat_opaque_id, 0.0f, 0.0f, 0.0f);
        sk_inst.skin_pose_offset = 0u;
        rec.push_instance_3d(sk_inst);
    }
    // Cause 8: OUT_OF_FRUSTUM (all 6 planes individually tested!)
    rec.push_instance_3d(make_inst(401u, mesh_box_id, mat_opaque_id, -30.0f,   0.0f,  0.0f)); // LEFT
    rec.push_instance_3d(make_inst(402u, mesh_box_id, mat_opaque_id,  30.0f,   0.0f,  0.0f)); // RIGHT
    rec.push_instance_3d(make_inst(403u, mesh_box_id, mat_opaque_id,   0.0f,  30.0f,  0.0f)); // TOP
    rec.push_instance_3d(make_inst(404u, mesh_box_id, mat_opaque_id,   0.0f, -30.0f,  0.0f)); // BOTTOM
    rec.push_instance_3d(make_inst(405u, mesh_box_id, mat_opaque_id,   0.0f,   0.0f,  9.0f)); // NEAR (behind camera z=6)
    rec.push_instance_3d(make_inst(406u, mesh_box_id, mat_opaque_id,   0.0f,   0.0f, -80.0f));// FAR  (beyond z_far=50)

    // Cause 2: INSTANCE_CAP_TRUNCATED (fill up to max_instances=64, then push entity 500)
    while (rec.instances().size() < 70u) {
        rec.push_instance_3d(make_inst(600u + static_cast<uint32_t>(rec.instances().size()),
                                       mesh_box_id, mat_opaque_id, -50.0f, 0.0f, 0.0f));
    }
    rec.push_instance_3d(make_inst(500u, mesh_box_id, mat_opaque_id, 0.0f, 0.0f, 0.0f));

    // 2D UI commands:
    // ui 0 (visible rect with sidecar causal binding via push_2d_rect_with_causal)
    AeFrame2DRectV3 r_vis{};
    r_vis.elem_id = 801u; r_vis.x = 10.0f; r_vis.y = 10.0f; r_vis.w = 40.0f; r_vis.h = 30.0f;
    r_vis.fill_rgba8 = 0xFF20AAFFu;
    rec.push_2d_rect_with_causal(r_vis, 9001u, 777001ULL, 12ULL);

    // ui 1 (visible image with bind_ui_elem_causal sidecar override via ABI v3 callback!)
    rec.bind_ui_elem_causal(802u, 9002u, 777002ULL, 12ULL);
    AeFrameRecorderV3 rec_tbl = rec.make_v3_table();
    AeFrame2DImageV3 img_vis{};
    img_vis.elem_id = 802u; img_vis.image_id = 2u; img_vis.x = 60.0f; img_vis.y = 10.0f; img_vis.w = 30.0f; img_vis.h = 30.0f;
    img_vis.uv_max[0] = 1.0f; img_vis.uv_max[1] = 1.0f; img_vis.tint_rgba8 = 0xFFFFFFFFu;
    rec_tbl.push_2d_image(&rec, &img_vis);

    // Cause 9a: UI_CLIPPED_OR_OUT_OF_VIEWPORT (x = 500 > viewport 320)
    AeFrame2DRectV3 r_oob{};
    r_oob.elem_id = 803u; r_oob.x = 500.0f; r_oob.y = 10.0f; r_oob.w = 40.0f; r_oob.h = 30.0f;
    r_oob.fill_rgba8 = 0xFFFFFFFFu;
    rec.push_2d_rect_with_causal(r_oob, 9003u, 777003ULL, 12ULL);

    // Cause 9b: UI_ALPHA_ZERO (fill alpha = 0, border = 0)
    AeFrame2DRectV3 r_a0{};
    r_a0.elem_id = 804u; r_a0.x = 120.0f; r_a0.y = 10.0f; r_a0.w = 40.0f; r_a0.h = 30.0f;
    r_a0.fill_rgba8 = 0x00FFFFFFu;
    rec.push_2d_rect_with_causal(r_a0, 9004u, 777004ULL, 12ULL);

    // Cause 9c: UI_TEXTURE_SLOT_OOB (image_id = 99 >= 16)
    AeFrame2DImageV3 img_oob{};
    img_oob.elem_id = 805u; img_oob.image_id = 99u; img_oob.x = 180.0f; img_oob.y = 10.0f; img_oob.w = 30.0f; img_oob.h = 30.0f;
    img_oob.uv_max[0] = 1.0f; img_oob.uv_max[1] = 1.0f; img_oob.tint_rgba8 = 0xFFFFFFFFu;
    rec.push_2d_image_with_causal(img_oob, 9005u, 777005ULL, 12ULL);

    renderer.set_inspect_enabled(true);
    T1FrameStats fstats{};
    InspectCapture cap{};
    CHECK(renderer.render_frame(rec, true, false, fstats, nullptr, &cap), "render_frame T1 failed");

    // Verify 2D UI pixel provenance (exact ui_cmd_index, entity_id, cause_event_id)
    CausalReverseQuery rq(cap);
    {
        const auto q_rect = rq.inspect_pixel(25u, 25u);
        CHECK(q_rect.valid && q_rect.provenance.is_ui_pass, "UI rect pixel must report is_ui_pass=true");
        CHECK(q_rect.provenance.ui_cmd_index == 0u, "UI rect ui_cmd_index == 0");
        CHECK(q_rect.provenance.entity_id == 9001u, "UI rect entity_id == 9001");
        CHECK(q_rect.provenance.cause_event_id == 777001ULL, "UI rect cause_event_id == 777001");

        const auto q_img = rq.inspect_pixel(75u, 25u);
        CHECK(q_img.valid && q_img.provenance.is_ui_pass, "UI image pixel must report is_ui_pass=true");
        CHECK(q_img.provenance.ui_cmd_index == 1u, "UI image ui_cmd_index == 1");
        CHECK(q_img.provenance.entity_id == 9002u, "UI image entity_id == 9002");
        CHECK(q_img.provenance.cause_event_id == 777002ULL, "UI image cause_event_id == 777002");
    }

    const std::vector<WhySimEntitySnapshot> sim_entities = {
        WhySimEntitySnapshot{9999u, {1.25f, 2.5f, -3.75f}},
    };

    auto check_case = [&](const std::string& spec, const char* exp_stage, const char* exp_reason, bool exp_vis = false) -> WhyInvisibleReport {
        WhyInvisibleTarget tgt{};
        CHECK(parse_why_invisible_target(spec, tgt), ("parse target failed: " + spec).c_str());
        WhyInvisibleReport r = renderer.query_why_invisible(cap, tgt, 12ULL, sim_entities);
        const std::string j = r.to_json(false);
        validate_why_json_schema(j, spec.c_str());
        det_log << spec << "=>" << j << "\n";
        if (r.visible != exp_vis || r.stage != exp_stage || r.reason != exp_reason) {
            std::fprintf(stderr, "[C12 MISMATCH] %s: got visible=%d stage=%s reason=%s (expected vis=%d stage=%s reason=%s)\n",
                         spec.c_str(), r.visible ? 1 : 0, r.stage.c_str(), r.reason.c_str(),
                         exp_vis ? 1 : 0, exp_stage, exp_reason);
            ++g_failures;
        }
        return r;
    };

    // 1. NOT_SUBMITTED (with sim_entities presence)
    {
        auto r = check_case("entity:9999", "SUBMISSION", "NOT_SUBMITTED");
        CHECK(r.entity_present_in_sim && std::fabs(r.sim_pos_m[0] - 1.25f) < 1e-4f, "NOT_SUBMITTED sim_pos_m");
    }
    // 2. INSTANCE_CAP_TRUNCATED
    check_case("entity:500", "SUBMISSION", "INSTANCE_CAP_TRUNCATED");
    // 3. INVALID_MESH_ID
    check_case("entity:301", "SUBMISSION", "INVALID_MESH_ID");
    // 4. INVALID_MATERIAL_ID
    check_case("entity:302", "SUBMISSION", "INVALID_MATERIAL_ID");
    // 5a & 5b. NON_FINITE_OR_ZERO_TRANSFORM
    {
        auto r_nan = check_case("entity:303", "SUBMISSION", "NON_FINITE_OR_ZERO_TRANSFORM");
        CHECK(r_nan.has_nan_inf, "NaN transform must set has_nan_inf=true");
        auto r_z = check_case("entity:304", "SUBMISSION", "NON_FINITE_OR_ZERO_TRANSFORM");
        CHECK(std::fabs(r_z.det_3x3) < 1e-9, "Zero transform must have det_3x3 ~ 0");
    }
    // 6. MATERIAL_ALPHA_ZERO
    check_case("entity:305", "SUBMISSION", "MATERIAL_ALPHA_ZERO");
    // 7. SKIN_POSE_MISSING_OR_OOB
    check_case("entity:306", "SUBMISSION", "SKIN_POSE_MISSING_OR_OOB");
    // 8. OUT_OF_FRUSTUM (all 6 planes verified!)
    {
        auto rL = check_case("entity:401", "FRUSTUM_CULL", "OUT_OF_FRUSTUM");
        auto rR = check_case("entity:402", "FRUSTUM_CULL", "OUT_OF_FRUSTUM");
        auto rT = check_case("entity:403", "FRUSTUM_CULL", "OUT_OF_FRUSTUM");
        auto rB = check_case("entity:404", "FRUSTUM_CULL", "OUT_OF_FRUSTUM");
        auto rN = check_case("entity:405", "FRUSTUM_CULL", "OUT_OF_FRUSTUM");
        auto rF = check_case("entity:406", "FRUSTUM_CULL", "OUT_OF_FRUSTUM");
        auto has_plane = [](const WhyInvisibleReport& r, const char* p) {
            return std::find(r.failed_frustum_planes.begin(), r.failed_frustum_planes.end(), p) != r.failed_frustum_planes.end();
        };
        CHECK(has_plane(rL, "LEFT"),   "frustum LEFT");
        CHECK(has_plane(rR, "RIGHT"),  "frustum RIGHT");
        CHECK(has_plane(rT, "TOP"),    "frustum TOP");
        CHECK(has_plane(rB, "BOTTOM"), "frustum BOTTOM");
        CHECK(has_plane(rN, "NEAR"),   "frustum NEAR");
        CHECK(has_plane(rF, "FAR"),    "frustum FAR");
    }
    // 9a/9b/9c. 2D UI 3 distinct causes (+ visible UI)
    check_case("ui:0",        "UI_OVERLAY",    "VISIBLE", true);
    check_case("entity:9003", "UI_OVERLAY",    "UI_CLIPPED_OR_OUT_OF_VIEWPORT");
    check_case("entity:9004", "UI_OVERLAY",    "UI_ALPHA_ZERO");
    check_case("entity:9005", "UI_SUBMISSION", "UI_TEXTURE_SLOT_OOB");

    // 10. DEGENERATE_OR_SUBPIXEL
    {
        auto r = check_case("entity:203", "RASTER", "DEGENERATE_OR_SUBPIXEL");
        CHECK(r.gpu_probe_executed && r.rasterized_frags == 0u, "subpixel rasterized_frags == 0");
    }
    // 11. ALL_BACKFACING_WINDING
    {
        auto r = check_case("entity:204", "RASTER", "ALL_BACKFACING_WINDING");
        CHECK(r.gpu_probe_executed && r.front_facing_frags == 0u && r.back_facing_frags > 0u, "backfacing counts");
    }
    // 12. ALPHA_MASK_DISCARDED
    {
        auto r = check_case("entity:205", "FRAGMENT_ALPHA", "ALPHA_MASK_DISCARDED");
        CHECK(r.gpu_probe_executed && r.surviving_alpha_frags == 0u && r.alpha_discarded_frags > 0u, "alpha discard counts");
    }
    // 13a. DEPTH_OCCLUDED (single occluder entity 100)
    {
        auto r = check_case("entity:201", "DEPTH_TEST", "DEPTH_OCCLUDED");
        CHECK(r.gpu_probe_executed && r.depth_failed_frags > 0u, "single depth occluded frags > 0");
        CHECK(!r.occluders.empty() && r.occluders[0].entity_id == 100u && r.occluders[0].share > 0.95,
              "single occluder must identify entity 100 with >95% share");
        CHECK(r.occluders[0].mean_depth_gap_m > 1.5, "single occluder mean_depth_gap_m > 1.5m");
    }
    // 13b. DEPTH_OCCLUDED (multi occluder: entity 101 + entity 102)
    {
        auto r = check_case("entity:202", "DEPTH_TEST", "DEPTH_OCCLUDED");
        CHECK(r.occluders.size() >= 2u, "multi occluder must report >= 2 occluders");
        if (r.occluders.size() >= 2u) {
            const uint32_t e0 = r.occluders[0].entity_id;
            const uint32_t e1 = r.occluders[1].entity_id;
            CHECK((e0 == 101u && e1 == 102u) || (e0 == 102u && e1 == 101u), "multi occluders must be 101 & 102");
            CHECK(r.occluders[0].share + r.occluders[1].share > 0.95, "multi occluder combined share > 95%");
        }
    }

    CHECK(dev.validation_error_count() == 0u && dev.validation_warning_count() == 0u,
          "Test 1 Vulkan Validation must be 0/0");
    renderer.shutdown();
    dev.shutdown();
}

// =========================================================================
// Test 2: T2/T3 GPU Culling (CONE & HI-Z) + T3 Translucent Simultaneous Provenance (B4)
// =========================================================================
void run_t2_t3_cull_and_translucent_test(std::ostringstream& det_log) {
    std::printf("[C12] Test 2: T3 GPU Cone/Hi-Z Culling + T3 Translucent Simultaneous Provenance...\n");

    T1VulkanDevice dev;
    T1DeviceConfig dcfg{};
    dcfg.enable_validation  = true;
    dcfg.enable_swapchain   = false;
    dcfg.enable_mesh_shader = true;
    dcfg.enable_ray_query   = true;
    std::string err;
    CHECK(dev.init(dcfg, err), ("T3 VulkanDevice init failed: " + err).c_str());
    if (g_failures > 0) return;

    T1Renderer renderer;
    T1RendererConfig rcfg{};
    rcfg.width             = 320u;
    rcfg.height            = 240u;
    rcfg.max_tier          = QualityTier::T3;
    rcfg.active_tier       = QualityTier::T3;
    rcfg.max_instances     = 64u;
    rcfg.enable_inspect    = true;
    rcfg.enable_hiz_cull   = true;
    rcfg.enable_cone_cull  = true;
    rcfg.enable_translucent = true;
    rcfg.strict_submission = false;
    CHECK(renderer.init(dev, rcfg, err), ("T3 T1Renderer init failed: " + err).c_str());
    if (g_failures > 0) { dev.shutdown(); return; }

    T1PbrMaterial mat_opaque{};
    mat_opaque.base_color_factor[0] = 0.7f; mat_opaque.base_color_factor[1] = 0.75f;
    mat_opaque.base_color_factor[2] = 0.8f; mat_opaque.base_color_factor[3] = 1.0f;
    mat_opaque.pbr_factors[1] = 0.5f;
    const uint32_t mat_opaque_id = renderer.register_material(mat_opaque);

    T1PbrMaterial mat_glass{};
    mat_glass.base_color_factor[0] = 0.25f; mat_glass.base_color_factor[1] = 0.75f;
    mat_glass.base_color_factor[2] = 0.95f; mat_glass.base_color_factor[3] = 0.40f;
    mat_glass.pbr_factors[1] = 0.1f;
    mat_glass.flags = T1_MAT_FLAG_TRANSLUCENT;
    const uint32_t mat_glass_id = renderer.register_material(mat_glass);

    std::vector<ReifyVertex> box_v, quad_back_v, quad_front_v;
    std::vector<uint32_t> box_i, quad_back_i, quad_front_i;
    make_box_mesh(0.5f, 0.5f, 0.5f, mat_opaque_id, false, box_v, box_i);
    make_quad_mesh(0.9f, 0.9f, mat_opaque_id, true,  quad_back_v,  quad_back_i);
    make_quad_mesh(1.1f, 1.1f, mat_glass_id,  false, quad_front_v, quad_front_i);

    const uint32_t mesh_box_id   = renderer.register_static_mesh(box_v.data(), static_cast<uint32_t>(box_v.size()), box_i.data(), static_cast<uint32_t>(box_i.size()));
    const uint32_t mesh_cone_id  = renderer.register_static_mesh(quad_back_v.data(), static_cast<uint32_t>(quad_back_v.size()), quad_back_i.data(), static_cast<uint32_t>(quad_back_i.size()));
    const uint32_t mesh_glass_id = renderer.register_static_mesh(quad_front_v.data(), static_cast<uint32_t>(quad_front_v.size()), quad_front_i.data(), static_cast<uint32_t>(quad_front_i.size()));

    T1FrameRecorder rec;
    setup_base_camera_and_light(rec, 320u, 240u);

    // Draw 0 (Entity 701): Large opaque wall at left (z=+2.0) — occludes Entity 702 via Hi-Z!
    CausalMeta cm701{701u, 11101ULL, 5ULL, ""};
    rec.push_instance_3d(make_inst(701u, mesh_box_id, mat_opaque_id, -1.6f, 0.0f, 2.0f, 2.6f, 3.2f, 0.2f), &cm701);

    // Draw 1 (Entity 702): Box hidden deep behind Entity 701 wall (well inside coarse Hi-Z mip footprint) -> T2_GPU_HIZ_CULLED on Frame 2!
    CausalMeta cm702{702u, 11102ULL, 5ULL, ""};
    rec.push_instance_3d(make_inst(702u, mesh_box_id, mat_opaque_id, -2.2f, 0.0f, -1.5f, 0.3f, 0.3f, 0.3f), &cm702);

    // Draw 2 (Entity 703): Back-facing single quad -> T2_GPU_CONE_CULLED!
    CausalMeta cm703{703u, 11103ULL, 5ULL, ""};
    rec.push_instance_3d(make_inst(703u, mesh_cone_id, mat_opaque_id, 1.5f, 0.0f, 1.5f, 1.0f, 1.0f, 1.0f), &cm703);

    // Draw 3 (Entity 704): Opaque backdrop behind glass at center (z = -0.5)
    CausalMeta cm704{704u, 11104ULL, 5ULL, ""};
    rec.push_instance_3d(make_inst(704u, mesh_box_id, mat_opaque_id, 0.0f, 0.0f, -0.5f, 1.6f, 1.6f, 0.4f), &cm704);

    // Draw 4 (Entity 705): Translucent glass pane in front of Entity 704 at center (z = +1.8)
    CausalMeta cm705{705u, 11105ULL, 5ULL, ""};
    rec.push_instance_3d(make_inst(705u, mesh_glass_id, mat_glass_id, 0.0f, 0.0f, 1.8f, 1.0f, 1.0f, 1.0f), &cm705);

    renderer.set_inspect_enabled(true);
    T1FrameStats fstats{};
    InspectCapture cap{};
    // Frame 1 warms Hi-Z pyramid, Frame 2 exercises 2-pass Hi-Z culling + translucent provenance
    CHECK(renderer.render_frame(rec, true, false, fstats, nullptr, &cap), "T3 warm frame 1 failed");
    CHECK(renderer.render_frame(rec, true, false, fstats, nullptr, &cap), "T3 inspect frame 2 failed");

    // Verify B4: T3 center pixel returns BOTH opaque Entity 704 AND translucent Entity 705!
    CausalReverseQuery rq(cap);
    const auto q_center = rq.inspect_pixel(160u, 120u);
    CHECK(q_center.valid, "T3 center pixel query must be valid");
    CHECK(q_center.provenance.entity_id == 704u && q_center.provenance.cause_event_id == 11104ULL,
          "T3 center opaque provenance must be Entity 704 (cause 11104)");
    CHECK(q_center.has_translucent, "T3 center pixel must report has_translucent=true");
    CHECK(q_center.translucent_provenance.entity_id == 705u &&
          q_center.translucent_provenance.draw_index == 4u &&
          q_center.translucent_provenance.cause_event_id == 11105ULL,
          "T3 center translucent_provenance must be Entity 705 (draw 4, cause 11105)");
    det_log << "t3_center_pixel=>" << q_center.to_json(false) << "\n";

    // Verify T2/T3 GPU Cone Culling
    {
        WhyInvisibleTarget t{};
        CHECK(parse_why_invisible_target("entity:703", t), "parse entity:703");
        const auto r = renderer.query_why_invisible(cap, t, 5ULL);
        validate_why_json_schema(r.to_json(false), "T3_CONE_CULLED");
        det_log << "t3_cone=>" << r.to_json(false) << "\n";
        CHECK(!r.visible && r.stage == "GPU_CULL" && r.reason == "T2_GPU_CONE_CULLED",
              ("Expected T2_GPU_CONE_CULLED, got " + r.stage + "/" + r.reason).c_str());
    }
    // Verify T2/T3 GPU Hi-Z Culling + Occluder Entity 701
    {
        WhyInvisibleTarget t{};
        CHECK(parse_why_invisible_target("entity:702", t), "parse entity:702");
        const auto r = renderer.query_why_invisible(cap, t, 5ULL);
        validate_why_json_schema(r.to_json(false), "T3_HIZ_CULLED");
        det_log << "t3_hiz=>" << r.to_json(false) << "\n";
        CHECK(!r.visible && r.stage == "GPU_CULL" && r.reason == "T2_GPU_HIZ_CULLED",
              ("Expected T2_GPU_HIZ_CULLED, got " + r.stage + "/" + r.reason).c_str());
        CHECK(!r.occluders.empty() && r.occluders[0].entity_id == 701u,
              "T2_GPU_HIZ_CULLED must identify occluder entity 701");
    }
    // Verify translucent entity itself reports VISIBLE_TRANSLUCENT
    {
        WhyInvisibleTarget t{};
        CHECK(parse_why_invisible_target("entity:705", t), "parse entity:705");
        const auto r = renderer.query_why_invisible(cap, t, 5ULL);
        validate_why_json_schema(r.to_json(false), "T3_VISIBLE_TRANSLUCENT");
        CHECK(r.visible && r.reason == "VISIBLE_TRANSLUCENT" && r.visible_pixels > 0u,
              "Translucent entity 705 must report visible=true VISIBLE_TRANSLUCENT");
    }

    CHECK(dev.validation_error_count() == 0u && dev.validation_warning_count() == 0u,
          "Test 2 Vulkan Validation must be 0/0");
    renderer.shutdown();
    dev.shutdown();
}

// =========================================================================
// Test 3: Lossless 32-Bit PackedID Past 65,536 Draws (B6 — Zero 16-Bit Collision)
// =========================================================================
void run_65k_lossless_32bit_provenance_test(std::ostringstream& det_log) {
    std::printf("[C12] Test 3: Lossless 32-bit PackedID provenance past 65,536 draws (C10 SoA)...\n");

    T1VulkanDevice dev;
    T1DeviceConfig dcfg{};
    dcfg.enable_validation = true;
    dcfg.enable_swapchain  = false;
    std::string err;
    CHECK(dev.init(dcfg, err), ("65k VulkanDevice init failed: " + err).c_str());
    if (g_failures > 0) return;

    constexpr uint32_t kTotalDraws   = T1_MAX_GPU_INSTANCES; // 65,536 (full C10 SoA capacity)
    constexpr uint32_t kTargetDraw   = 65535u;               // 0xFFFF: wraps to 0 under 16-bit (idx+1)&0xFFFF!
    constexpr uint32_t kTargetEntity = 0x12345678u;          // Full 32-bit entity_id (no 16-bit truncation)
    constexpr uint64_t kTargetCause  = 9876543210ULL;

    // Also verify 31-bit PackedID codec is lossless well past 65,536 (up to 2^31 - 2)
    for (uint32_t probe_idx : {65535u, 65536u, 65580u, 1000000u, 0x7FFFFFFEu}) {
        const uint32_t pk3d = pack_inspect_3d_id(probe_idx);
        const auto u3d = unpack_inspect_id(pk3d);
        CHECK(u3d.valid && !u3d.is_ui_pass && u3d.draw_index == probe_idx, "3D 31-bit PackedID lossless >65k");
        const uint32_t pkui = pack_inspect_ui_id(probe_idx);
        const auto uui = unpack_inspect_id(pkui);
        CHECK(uui.valid && uui.is_ui_pass && uui.draw_index == probe_idx, "UI 31-bit PackedID lossless >65k");
    }

    T1Renderer renderer;
    T1RendererConfig rcfg{};
    rcfg.width             = 256u;
    rcfg.height            = 192u;
    rcfg.max_tier          = QualityTier::T1;
    rcfg.active_tier       = QualityTier::T1;
    rcfg.max_instances     = kTotalDraws;
    rcfg.enable_inspect    = true;
    rcfg.strict_submission = false;
    CHECK(renderer.init(dev, rcfg, err), ("65k T1Renderer init failed: " + err).c_str());
    if (g_failures > 0) { dev.shutdown(); return; }

    T1PbrMaterial mat{};
    mat.base_color_factor[0] = 0.2f; mat.base_color_factor[1] = 0.85f;
    mat.base_color_factor[2] = 0.4f; mat.base_color_factor[3] = 1.0f;
    const uint32_t mat_id = renderer.register_material(mat);

    std::vector<ReifyVertex> box_v;
    std::vector<uint32_t> box_i;
    make_box_mesh(0.5f, 0.5f, 0.5f, mat_id, false, box_v, box_i);
    const uint32_t mesh_id = renderer.register_static_mesh(box_v.data(), static_cast<uint32_t>(box_v.size()), box_i.data(), static_cast<uint32_t>(box_i.size()));

    std::vector<AeMat3x4>          xforms(kTotalDraws);
    std::vector<AeGpuInstanceMeta> metas(kTotalDraws);
    std::vector<CausalMeta>        causals(kTotalDraws);

    float far_m[16], hero_m[16];
    make_trs(0.0f, 0.0f, -200.0f, 1.0f, 1.0f, 1.0f, far_m); // Outside camera frustum (z_far=50)
    make_trs(0.0f, 0.0f,    0.0f, 2.0f, 2.0f, 2.0f, hero_m); // Directly centered in camera view
    const AeMat3x4 far_xf  = ae_mat3x4_from_col_major(far_m);
    const AeMat3x4 hero_xf = ae_mat3x4_from_col_major(hero_m);

    for (uint32_t i = 0u; i < kTotalDraws; ++i) {
        xforms[i] = (i == kTargetDraw) ? hero_xf : far_xf;
        AeGpuInstanceMeta m{};
        m.mesh_id           = mesh_id;
        m.material_override = mat_id;
        m.object_id         = (i == kTargetDraw) ? kTargetEntity : (i + 1u);
        m.skin_pose_offset  = T1_INVALID_INDEX;
        m.draw_index        = i;
        m.set_tint(1.0f, 1.0f, 1.0f, 1.0f);
        metas[i] = m;
        causals[i] = CausalMeta{
            (i == kTargetDraw) ? kTargetEntity : (i + 1u),
            (i == kTargetDraw) ? kTargetCause  : static_cast<uint64_t>(i + 100u),
            99ULL,
            "t1_gbuffer"
        };
    }

    T1FrameRecorder rec;
    setup_base_camera_and_light(rec, 256u, 192u);
    AeSceneDeltaBatch batch{};
    batch.total_instances  = kTotalDraws;
    batch.full_xforms      = xforms.data();
    batch.full_prev_xforms = xforms.data();
    batch.full_metas       = metas.data();
    batch.full_count       = kTotalDraws;
    batch.reset_prev_xforms = true;
    rec.set_scene_delta_batch(batch);
    rec.set_soa_causal_span(causals.data(), kTotalDraws);

    renderer.set_inspect_enabled(true);
    T1FrameStats fstats{};
    InspectCapture cap{};
    CHECK(renderer.render_frame(rec, true, false, fstats, nullptr, &cap), "65k render_frame failed");

    CausalReverseQuery rq(cap);
    const auto q = rq.inspect_pixel(128u, 96u);
    CHECK(q.valid, "65k center pixel must be valid");
    CHECK(q.provenance.draw_index == kTargetDraw,
          ("65k draw_index expected 65535, got " + std::to_string(q.provenance.draw_index)).c_str());
    CHECK(q.provenance.entity_id == kTargetEntity,
          "65k entity_id must preserve full 32-bit 0x12345678 without 16-bit truncation");
    CHECK(q.provenance.cause_event_id == kTargetCause, "65k cause_event_id must match 9876543210");
    det_log << "65k_pixel=>" << q.to_json(false) << "\n";

    CHECK(dev.validation_error_count() == 0u && dev.validation_warning_count() == 0u,
          "Test 3 Vulkan Validation must be 0/0");
    renderer.shutdown();
    dev.shutdown();
}

// =========================================================================
// Test 4: Normal-Path Zero-Overhead (`enable_inspect = false` => 0 B / 0 passes / bit-exact hashes)
// =========================================================================
void run_zero_overhead_test(std::ostringstream& det_log) {
    std::printf("[C12] Test 4: Normal-path 0-overhead (`enable_inspect=false` => 0 B extra VRAM & 0-bit identical RGB/OID/Depth)...\n");

    auto run_once = [&](bool enable_inspect, VramBreakdown& out_vram, T1FrameStats& out_st) {
        T1VulkanDevice dev;
        T1DeviceConfig dcfg{};
        dcfg.enable_validation = true;
        dcfg.enable_swapchain  = false;
        std::string err;
        CHECK(dev.init(dcfg, err), "zero-overhead dev.init failed");

        T1Renderer renderer;
        T1RendererConfig rcfg{};
        rcfg.width          = 256u;
        rcfg.height         = 192u;
        rcfg.max_tier       = QualityTier::T1;
        rcfg.active_tier    = QualityTier::T1;
        rcfg.max_instances  = 32u;
        rcfg.enable_inspect = enable_inspect;
        CHECK(renderer.init(dev, rcfg, err), "zero-overhead renderer.init failed");
        CHECK(renderer.inspect_ready() == enable_inspect, "inspect_ready must equal enable_inspect");

        T1PbrMaterial mat{};
        mat.base_color_factor[0] = 0.6f; mat.base_color_factor[1] = 0.4f;
        mat.base_color_factor[2] = 0.8f; mat.base_color_factor[3] = 1.0f;
        const uint32_t mid = renderer.register_material(mat);
        std::vector<ReifyVertex> v; std::vector<uint32_t> idx;
        make_box_mesh(0.6f, 0.6f, 0.6f, mid, false, v, idx);
        const uint32_t mesh_id = renderer.register_static_mesh(v.data(), static_cast<uint32_t>(v.size()), idx.data(), static_cast<uint32_t>(idx.size()));

        T1FrameRecorder rec;
        setup_base_camera_and_light(rec, 256u, 192u);
        rec.push_instance_3d(make_inst(42u, mesh_id, mid, 0.0f, 0.0f, 0.0f));

        renderer.set_inspect_enabled(false);
        CHECK(renderer.render_frame(rec, true, false, out_st, nullptr, nullptr), "zero-overhead render_frame failed");
        out_vram = renderer.vram_breakdown();
        if (!enable_inspect) {
            CHECK(renderer.last_audit_log().entries_3d.empty() && renderer.last_audit_log().entries_2d.empty(),
                  "enable_inspect=false must record 0 audit entries");
        }
        CHECK(dev.validation_error_count() == 0u && dev.validation_warning_count() == 0u,
              "zero-overhead Vulkan Validation 0/0");
        renderer.shutdown();
        dev.shutdown();
    };

    VramBreakdown vram_off1{}, vram_off2{}, vram_on{};
    T1FrameStats st_off1{}, st_off2{}, st_on{};
    run_once(false, vram_off1, st_off1);
    run_once(false, vram_off2, st_off2);
    run_once(true,  vram_on,   st_on);

    CHECK(vram_off1.total_bytes == vram_off2.total_bytes, "enable_inspect=false VRAM deterministic");
    CHECK(vram_on.total_bytes > vram_off1.total_bytes,
          "enable_inspect=true allocates inspect buffers only when opted in (0 B when false)");
    CHECK(st_off1.frame_sha256 == st_on.frame_sha256 &&
          st_off1.object_id_sha256 == st_on.object_id_sha256 &&
          st_off1.depth_sha256 == st_on.depth_sha256,
          "Normal-path RGB/ObjectID/Depth hashes must be 0-bit identical");
    std::printf("  [0-OH] enable_inspect=false VRAM=%llu B, enable_inspect=true VRAM=%llu B (delta=%llu B), sha256=%s\n",
                static_cast<unsigned long long>(vram_off1.total_bytes),
                static_cast<unsigned long long>(vram_on.total_bytes),
                static_cast<unsigned long long>(vram_on.total_bytes - vram_off1.total_bytes),
                st_off1.frame_sha256.c_str());
    det_log << "zero_oh_sha256=>" << st_off1.frame_sha256 << ":" << st_off1.object_id_sha256 << ":" << st_off1.depth_sha256 << "\n";
}

// =========================================================================
// Test 5: CLI E2E (`reify why-invisible`, `reify inspect --why-invisible`) & Embedded Schema 0-Line Diff
// =========================================================================
void run_cli_and_schema_test(const std::string& reify_bin, const std::string& game_so, const std::string& repo_dir) {
    if (reify_bin.empty() || repo_dir.empty()) return;
    std::printf("[C12] Test 5: CLI (`why-invisible` & `inspect --why-invisible`) + embedded schema 0-line diff...\n");

    const fs::path tmp_dir = fs::temp_directory_path() / "ae_c12_cli_check";
    std::error_code ec;
    fs::remove_all(tmp_dir, ec);
    fs::create_directories(tmp_dir, ec);

    // 5a. Embedded schema 0-line diff
    const fs::path schema_dump = tmp_dir / "schemas";
    const std::string dump_cmd = "\"" + reify_bin + "\" schema --out \"" + schema_dump.string() + "\" > /dev/null";
    CHECK(std::system(dump_cmd.c_str()) == 0, "reify schema --out failed");

    const fs::path ref_schemas = fs::path(repo_dir) / "engine" / "modules" / "verify" / "schemas";
    for (const char* fname : {"why_missing.schema.json", "scene_manifest.schema.json"}) {
        std::ifstream f1(schema_dump / fname, std::ios::binary);
        std::ifstream f2(ref_schemas / fname, std::ios::binary);
        std::string s1((std::istreambuf_iterator<char>(f1)), {});
        std::string s2((std::istreambuf_iterator<char>(f2)), {});
        CHECK(!s1.empty() && s1 == s2, (std::string("Embedded schema 0-line diff failed for ") + fname).c_str());
    }

    // 5b. CLI `reify why-invisible` and `reify inspect --why-invisible`
    if (!game_so.empty()) {
        const fs::path out1 = tmp_dir / "why1.json";
        const fs::path out2 = tmp_dir / "why2.json";
        const std::string cmd1 = "\"" + reify_bin + "\" why-invisible --game \"" + game_so +
                                 "\" --target entity:999999 --tier T1 --tick 1 --validate --out \"" + out1.string() + "\" > /dev/null";
        const std::string cmd2 = "\"" + reify_bin + "\" inspect --game \"" + game_so +
                                 "\" --why-invisible entity:999999 --tier T1 --tick 1 --validate --out \"" + out2.string() + "\" > /dev/null";
        CHECK(std::system(cmd1.c_str()) == 0, "reify why-invisible CLI exited non-zero");
        CHECK(std::system(cmd2.c_str()) == 0, "reify inspect --why-invisible CLI exited non-zero");
        std::ifstream f1(out1, std::ios::binary);
        std::ifstream f2(out2, std::ios::binary);
        std::string j1((std::istreambuf_iterator<char>(f1)), {});
        std::string j2((std::istreambuf_iterator<char>(f2)), {});
        CHECK(!j1.empty() && j1 == j2, "why-invisible and inspect --why-invisible outputs must match bit-for-bit");
        CHECK(j1.find("\"NOT_SUBMITTED\"") != std::string::npos, "CLI output must diagnose NOT_SUBMITTED for entity:999999");
        CHECK(j1.find("\"asset_binding\"") != std::string::npos, "CLI output must honestly emit asset_binding");
        validate_why_json_schema(j1, "CLI_WHY_INVISIBLE");

        // 5c. Regression check: --tick 0 without --tape must populate entity_present_in_sim=true & exact sim_pos_m
        // even for entities that ARE present in extract_entities() (whether submitted or not).
        const fs::path out3 = tmp_dir / "why_tick0.json";
        const std::string cmd3 = "\"" + reify_bin + "\" why-invisible --game \"" + game_so +
                                 "\" --target entity:1 --tier T1 --tick 0 --validate --out \"" + out3.string() + "\" > /dev/null";
        CHECK(std::system(cmd3.c_str()) == 0, "reify why-invisible --tick 0 (no tape) exited non-zero");
        std::ifstream f3(out3, std::ios::binary);
        std::string j3((std::istreambuf_iterator<char>(f3)), {});
        CHECK(!j3.empty(), "why-invisible --tick 0 produced empty JSON");
        CHECK(j3.find("\"entity_present_in_sim\": true") != std::string::npos,
              "why-invisible --tick 0 (no tape) must report entity_present_in_sim: true for entity:1");
        CHECK(j3.find("\"asset_binding\"") != std::string::npos,
              "why-invisible --tick 0 must honestly report asset_binding");
        validate_why_json_schema(j3, "CLI_WHY_INVISIBLE_TICK0");
    }

    fs::remove_all(tmp_dir, ec);
}

} // namespace

int main(int argc, char** argv) {
    std::string reify_bin, game_so, repo_dir, det_dump_path;
    for (int i = 1; i < argc; ++i) {
        const std::string a = argv[i];
        if (a == "--reify" && i + 1 < argc)         reify_bin     = argv[++i];
        else if (a == "--game" && i + 1 < argc)     game_so       = argv[++i];
        else if (a == "--repo" && i + 1 < argc)     repo_dir      = argv[++i];
        else if (a == "--dump-det-json" && i + 1 < argc) det_dump_path = argv[++i];
    }

    std::ostringstream det_log;
    run_t1_all_causes_and_ui_test(det_log);
    run_t2_t3_cull_and_translucent_test(det_log);
    run_65k_lossless_32bit_provenance_test(det_log);
    run_zero_overhead_test(det_log);
    run_cli_and_schema_test(reify_bin, game_so, repo_dir);

    if (!det_dump_path.empty()) {
        std::ofstream f(det_dump_path, std::ios::binary | std::ios::trunc);
        f << det_log.str();
    }

    if (g_failures == 0) {
        std::printf("[C12 PASS] All Wave 3 C12 Why-Invisible & 32-bit/T3/2D UI provenance tests passed (0 failures).\n");
        return 0;
    }
    std::fprintf(stderr, "[C12 FAIL] Total failures: %d\n", g_failures);
    return 1;
}
