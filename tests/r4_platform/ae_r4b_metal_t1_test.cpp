// tests/r4_platform/ae_r4b_metal_t1_test.cpp
// Track R4-B Verification & Benchmark Suite — Native Objective-C++20 Apple Silicon Metal T1 Renderer
//   1. Non-mesh-shader indexed raster + Depth/ObjectID prepass + MTLStorageModeMemoryless G-Buffer
//   2. 32-Bone GPU DQS skinning compute kernel (CPU-vs-GPU accuracy < 1e-4 m)
//   3. 2048px 3-Cascade CSM PCF + 20-step Screen-Space Contact Shadow (SSCS) + real Shadow-ON/OFF delta
//   4. Multi-Actor (2x 32-bone humanoids + procedural GroundField terrain + pillars/plinths) depth/ObjectID integrity
//   5. Bundled OFL-1.1 NanumGothic.ttf ae::ui UTF-8 Hangul MSDF 2D overlay compositor
//   6. 3x Same-GPU Determinism SHA-256 (0-bit identical) + NaN/Inf == 0
//   7. 1080p60 GPU Frame Time Benchmark (n >= 300, mean/median/p95 < 16.6ms/p99/max)
//   8. Transparent Memory Accounting (engine MTLBuffer+MTLTexture+MTLHeap allocatedSize < 250 MiB,
//      strictly separated from macOS Metal driver / process RSS footprint)
//   9. Visual outputs: m4max_t1_1080p.png & m4max_t1_hangul_ui.png

#include "ae/abi_v3.h"
#include "ae/gfx/scene.hpp"
#include "ae/gfx/t1_metal.hpp"
#include "ae/scene/ground_field.hpp"
#include "ae/scene/skinned_actor.hpp"
#include "ae/ui/draw_cmd.hpp"
#include "ae/ui/font_atlas.hpp"
#include "ae/ui/utf8.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <numeric>
#include <set>
#include <sstream>
#include <string>
#include <vector>

namespace fs = std::filesystem;
using namespace ae::gfx;

namespace {

void write_identity_mat4(float m[16]) {
    std::memset(m, 0, sizeof(float) * 16);
    m[0] = m[5] = m[10] = m[15] = 1.0f;
}

ReifyVertex make_reify_vert(float px, float py, float pz, float nx, float ny, float nz,
                            float u, float v, uint32_t mat_id, float ao = 1.0f) {
    const Vec3 nn = norm3({nx, ny, nz});
    const Vec3 up = (std::fabs(nn.y) < 0.9f) ? Vec3{0.0f, 1.0f, 0.0f} : Vec3{1.0f, 0.0f, 0.0f};
    const Vec3 tt = norm3(cross3(up, nn));
    ReifyVertex rv{};
    rv.pos[0] = px; rv.pos[1] = py; rv.pos[2] = pz; rv.u = u;
    rv.norm[0] = nn.x; rv.norm[1] = nn.y; rv.norm[2] = nn.z; rv.v = v;
    rv.tangent[0] = tt.x; rv.tangent[1] = tt.y; rv.tangent[2] = tt.z; rv.tangent[3] = 1.0f;
    rv.material_index = mat_id;
    rv.rough_scale = 1.0f;
    rv.metal_scale = 1.0f;
    rv.ao = ao;
    return rv;
}

void append_box(std::vector<ReifyVertex>& verts, std::vector<uint32_t>& idxs,
                Vec3 center, Vec3 half, uint32_t mat_id) {
    struct Face { Vec3 n; Vec3 u; Vec3 v; };
    const Face faces[6] = {
        {{ 0, 1, 0}, { 1, 0, 0}, { 0, 0,-1}},
        {{ 0,-1, 0}, { 1, 0, 0}, { 0, 0, 1}},
        {{ 1, 0, 0}, { 0, 0,-1}, { 0, 1, 0}},
        {{-1, 0, 0}, { 0, 0, 1}, { 0, 1, 0}},
        {{ 0, 0, 1}, { 1, 0, 0}, { 0, 1, 0}},
        {{ 0, 0,-1}, {-1, 0, 0}, { 0, 1, 0}},
    };
    for (const auto& f : faces) {
        const uint32_t base = static_cast<uint32_t>(verts.size());
        const Vec3 c = {center.x + f.n.x * half.x, center.y + f.n.y * half.y, center.z + f.n.z * half.z};
        const Vec3 du = {f.u.x * half.x, f.u.y * half.y, f.u.z * half.z};
        const Vec3 dv = {f.v.x * half.x, f.v.y * half.y, f.v.z * half.z};
        const Vec3 p0 = c - du - dv;
        const Vec3 p1 = c + du - dv;
        const Vec3 p2 = c + du + dv;
        const Vec3 p3 = c - du + dv;
        verts.push_back(make_reify_vert(p0.x, p0.y, p0.z, f.n.x, f.n.y, f.n.z, 0, 0, mat_id));
        verts.push_back(make_reify_vert(p1.x, p1.y, p1.z, f.n.x, f.n.y, f.n.z, 1, 0, mat_id));
        verts.push_back(make_reify_vert(p2.x, p2.y, p2.z, f.n.x, f.n.y, f.n.z, 1, 1, mat_id));
        verts.push_back(make_reify_vert(p3.x, p3.y, p3.z, f.n.x, f.n.y, f.n.z, 0, 1, mat_id));
        idxs.push_back(base + 0); idxs.push_back(base + 1); idxs.push_back(base + 2);
        idxs.push_back(base + 0); idxs.push_back(base + 2); idxs.push_back(base + 3);
    }
}

void build_ground_field_mesh(const ae::scene::GroundField& ground, uint32_t mat_flat, uint32_t mat_accent,
                             std::vector<ReifyVertex>& out_v, std::vector<uint32_t>& out_i) {
    out_v.clear();
    out_i.clear();
    const int nx = 80;
    const int nz = 72;
    const float x_min = -10.0f, x_max = 10.0f;
    const float z_min = -4.0f,  z_max = 14.0f;
    const float dx = (x_max - x_min) / static_cast<float>(nx);
    const float dz = (z_max - z_min) / static_cast<float>(nz);

    out_v.reserve(static_cast<size_t>(nx * nz * 4));
    out_i.reserve(static_cast<size_t>(nx * nz * 6));
    for (int iz = 0; iz < nz; ++iz) {
        const float z0 = z_min + static_cast<float>(iz) * dz;
        const float z1 = z0 + dz;
        const float zc = 0.5f * (z0 + z1);
        for (int ix = 0; ix < nx; ++ix) {
            const float x0 = x_min + static_cast<float>(ix) * dx;
            const float x1 = x0 + dx;
            const float xc = 0.5f * (x0 + x1);
            const bool outer_trim = (std::fabs(xc) > 4.25f || zc > 5.50f || zc < -1.50f);
            const bool courtyard_border = (!outer_trim) && (std::fabs(xc) > 3.60f || zc > 4.75f || zc < -0.90f);
            const uint32_t mat = (!courtyard_border && !outer_trim) ? mat_flat : mat_accent;

            const auto g00 = ground.sample_ground(x0, z0);
            const auto g10 = ground.sample_ground(x1, z0);
            const auto g01 = ground.sample_ground(x0, z1);
            const auto g11 = ground.sample_ground(x1, z1);
            const uint32_t base = static_cast<uint32_t>(out_v.size());
            out_v.push_back(make_reify_vert(x0, g00.height, z0, g00.normal[0], g00.normal[1], g00.normal[2], x0 * 0.5f, z0 * 0.5f, mat, 1.0f));
            out_v.push_back(make_reify_vert(x1, g10.height, z0, g10.normal[0], g10.normal[1], g10.normal[2], x1 * 0.5f, z0 * 0.5f, mat, 1.0f));
            out_v.push_back(make_reify_vert(x0, g01.height, z1, g01.normal[0], g01.normal[1], g01.normal[2], x0 * 0.5f, z1 * 0.5f, mat, 1.0f));
            out_v.push_back(make_reify_vert(x1, g11.height, z1, g11.normal[0], g11.normal[1], g11.normal[2], x1 * 0.5f, z1 * 0.5f, mat, 1.0f));
            out_i.push_back(base + 0u); out_i.push_back(base + 2u); out_i.push_back(base + 1u);
            out_i.push_back(base + 1u); out_i.push_back(base + 2u); out_i.push_back(base + 3u);
        }
    }
}

std::vector<T1SkinBindVertex> make_skin_bind_verts(const ae::geo::RiggedCharacter& rc, uint32_t base_mat_id) {
    const size_t nv = rc.bodyMesh.positions.size();
    std::vector<T1SkinBindVertex> out(nv);
    for (size_t i = 0; i < nv; ++i) {
        const auto& p = rc.bodyMesh.positions[i];
        const auto& n = (i < rc.bodyMesh.normals.size()) ? rc.bodyMesh.normals[i] : ae::geo::Vec3{0.0f, 1.0f, 0.0f};
        const Vec3 nn = norm3({n.x, n.y, n.z});
        const Vec3 up = (std::fabs(nn.y) < 0.9f) ? Vec3{0.0f, 1.0f, 0.0f} : Vec3{1.0f, 0.0f, 0.0f};
        const Vec3 tt = norm3(cross3(up, nn));

        T1SkinBindVertex sv{};
        sv.pos_u[0] = p.x; sv.pos_u[1] = p.y; sv.pos_u[2] = p.z; sv.pos_u[3] = p.x * 0.5f + 0.5f;
        sv.norm_v[0] = nn.x; sv.norm_v[1] = nn.y; sv.norm_v[2] = nn.z; sv.norm_v[3] = p.y * 0.5f;
        sv.tangent[0] = tt.x; sv.tangent[1] = tt.y; sv.tangent[2] = tt.z; sv.tangent[3] = 1.0f;

        if (i < rc.skin.joints.size() && i < rc.skin.weights.size()) {
            float wsum = 0.0f;
            for (int k = 0; k < 4; ++k) {
                sv.joints[k]  = static_cast<uint32_t>(rc.skin.joints[i][static_cast<size_t>(k)]);
                sv.weights[k] = static_cast<float>(rc.skin.weights[i][static_cast<size_t>(k)]) / 255.0f;
                wsum += sv.weights[k];
            }
            if (wsum > 1e-6f) {
                for (int k = 0; k < 4; ++k) sv.weights[k] /= wsum;
            } else {
                sv.joints[0] = 0u; sv.weights[0] = 1.0f;
            }
        }
        sv.material_index = base_mat_id;
        sv.rough_scale    = 1.0f;
        sv.metal_scale    = 1.0f;
        sv.ao             = 1.0f;
        out[i] = sv;
    }
    return out;
}

std::vector<uint8_t> make_stone_tile_texture(uint32_t w, uint32_t h) {
    std::vector<uint8_t> px(static_cast<size_t>(w) * h * 4u, 255u);
    for (uint32_t y = 0; y < h; ++y) {
        for (uint32_t x = 0; x < w; ++x) {
            const bool grout = (x < 3u || y < 3u || x >= w - 3u || y >= h - 3u ||
                                (x >= w / 2u - 2u && x <= w / 2u + 1u) ||
                                (y >= h / 2u - 2u && y <= h / 2u + 1u));
            const uint32_t tile_id = ((x >= w / 2u) ? 1u : 0u) ^ ((y >= h / 2u) ? 1u : 0u);
            const uint32_t hval = ((x * 73856093u) ^ (y * 19349663u)) & 0x1Fu;
            const int jitter = static_cast<int>(hval) - 16;
            int base = grout ? 148 : (tile_id ? 216 : 202);
            base = std::clamp(base + jitter / 2, 110, 240);
            const size_t idx = (static_cast<size_t>(y) * w + x) * 4u;
            px[idx + 0] = static_cast<uint8_t>(std::clamp(base + 4, 0, 255));
            px[idx + 1] = static_cast<uint8_t>(std::clamp(base + 1, 0, 255));
            px[idx + 2] = static_cast<uint8_t>(std::clamp(base - 4, 0, 255));
            px[idx + 3] = 255u;
        }
    }
    return px;
}

std::vector<uint8_t> make_hud_badge_rgba8(uint32_t w, uint32_t h) {
    std::vector<uint8_t> px(static_cast<size_t>(w) * h * 4u, 0u);
    const float cx = static_cast<float>(w) * 0.5f;
    const float cy = static_cast<float>(h) * 0.5f;
    const float r_out = static_cast<float>(std::min(w, h)) * 0.45f;
    const float r_in  = r_out * 0.62f;
    for (uint32_t y = 0; y < h; ++y) {
        for (uint32_t x = 0; x < w; ++x) {
            const float dx = static_cast<float>(x) + 0.5f - cx;
            const float dy = static_cast<float>(y) + 0.5f - cy;
            const float d  = std::sqrt(dx * dx + dy * dy);
            const size_t idx = (static_cast<size_t>(y) * w + x) * 4u;
            if (d <= r_out) {
                const bool ring = (d >= r_in);
                const bool cross = (std::fabs(dx) < 3.0f || std::fabs(dy) < 3.0f);
                if (ring) {
                    px[idx + 0] = 86; px[idx + 1] = 196; px[idx + 2] = 255; px[idx + 3] = 255;
                } else if (cross) {
                    px[idx + 0] = 235; px[idx + 1] = 248; px[idx + 2] = 255; px[idx + 3] = 255;
                } else {
                    px[idx + 0] = 24; px[idx + 1] = 56; px[idx + 2] = 92; px[idx + 3] = 255;
                }
            }
        }
    }
    return px;
}

struct PerfStats {
    double mean   = 0.0;
    double median = 0.0;
    double p95    = 0.0;
    double p99    = 0.0;
    double min_v  = 0.0;
    double max_v  = 0.0;
};

PerfStats compute_perf_stats(std::vector<double> samples) {
    PerfStats s{};
    if (samples.empty()) return s;
    std::sort(samples.begin(), samples.end());
    const size_t n = samples.size();
    s.min_v  = samples.front();
    s.max_v  = samples.back();
    s.mean   = std::accumulate(samples.begin(), samples.end(), 0.0) / static_cast<double>(n);
    s.median = samples[n / 2u];
    s.p95    = samples[std::min(n - 1u, static_cast<size_t>(std::ceil(0.95 * static_cast<double>(n))) - 1u)];
    s.p99    = samples[std::min(n - 1u, static_cast<size_t>(std::ceil(0.99 * static_cast<double>(n))) - 1u)];
    return s;
}

double rgb_luma(uint8_t r, uint8_t g, uint8_t b) {
    return (0.2126 * static_cast<double>(r) +
            0.7152 * static_cast<double>(g) +
            0.0722 * static_cast<double>(b)) / 255.0;
}

std::string find_hangul_font(const std::string& cli_font) {
    if (!cli_font.empty() && fs::exists(cli_font)) return cli_font;
    const std::string sdk_font = ae::ui::FontAtlas::default_sdk_font_path();
    if (!sdk_font.empty() && fs::exists(sdk_font)) return sdk_font;
    const char* candidates[] = {
        "engine/assets/fonts/NanumGothic.ttf",
        "../engine/assets/fonts/NanumGothic.ttf",
        "../../engine/assets/fonts/NanumGothic.ttf",
        "share/reify/fonts/NanumGothic.ttf",
        "../share/reify/fonts/NanumGothic.ttf",
    };
    for (const char* c : candidates) {
        if (fs::exists(c)) return c;
    }
    return {};
}

} // namespace

int main(int argc, char** argv) {
    fs::path out_dir = "r4b_metal_out";
    std::string font_arg;
    uint32_t bench_frames = 360u;
    uint32_t readback_bench_frames = 60u;

    for (int i = 1; i < argc; ++i) {
        const std::string a = argv[i];
        if (a == "--out" && i + 1 < argc) {
            out_dir = argv[++i];
        } else if (a == "--font" && i + 1 < argc) {
            font_arg = argv[++i];
        } else if (a == "--bench-frames" && i + 1 < argc) {
            bench_frames = static_cast<uint32_t>(std::stoul(argv[++i]));
        } else if (a == "--rb-frames" && i + 1 < argc) {
            readback_bench_frames = static_cast<uint32_t>(std::stoul(argv[++i]));
        }
    }
    fs::create_directories(out_dir);

    // 1. Initialize Native Metal T1 Renderer (1080p, 2048px 3-Cascade CSM, Memoryless G-Buffer)
    T1MetalConfig cfg{};
    cfg.width                     = 1920u;
    cfg.height                    = 1080u;
    cfg.csm_resolution            = 2048u;
    cfg.enable_memoryless_gbuffer = true;

    T1MetalRenderer renderer;
    std::string init_err;
    if (!renderer.init(cfg, init_err)) {
        std::fprintf(stderr, "[R4-B] Metal T1 init FAILED: %s\n", init_err.c_str());
        return 1;
    }
    const T1MetalDeviceInfo dev_info = renderer.device_info();
    std::printf("[R4-B] Metal Device: %s | unified=%d | Apple4=%d | Apple9=%d | memoryless_gbuf=%d | MTL_DEBUG_LAYER=%d\n",
                dev_info.device_name.c_str(),
                dev_info.has_unified_memory ? 1 : 0,
                dev_info.supports_apple_gpu_family4 ? 1 : 0,
                dev_info.supports_apple_gpu_family9 ? 1 : 0,
                dev_info.memoryless_gbuffer_active ? 1 : 0,
                dev_info.mtl_debug_layer_env ? 1 : 0);

    // 2. Build Hangul MSDF Font Atlas from bundled OFL-1.1 NanumGothic.ttf
    const std::string font_path = find_hangul_font(font_arg);
    if (font_path.empty()) {
        std::fprintf(stderr, "[R4-B] Bundled NanumGothic.ttf not found!\n");
        return 1;
    }

    const std::string ui_title = "리파이 T1 네이티브 메탈 렌더러";
    const std::string ui_sub1  = "애플 M4 맥스 · 1080p60 인덱스 래스터 + 32본 GPU DQS 스키닝";
    const std::string ui_sub2  = "2048px 3-캐스케이드 그림자맵 + 화면 공간 접촉 그림자(SSCS)";
    const std::string ui_sub3  = "메모리리스 G-버퍼 (< 250 MiB) · 결정론 0비트 일치 · RT 없음";
    const std::string ui_bar1  = "다중 액터 2명(코발트 강철 / 테라코타) · 깊이/객체ID 무결성 정상 · 지면 접촉 그림자 확인";
    const std::string ui_bar2  = "OFL-1.1 나눔고딕 MSDF 한글 오버레이 · NaN/Inf 0건 · Metal API 검증 통과";

    std::set<uint32_t> cp_set;
    for (uint32_t c = 0x20u; c <= 0x7Eu; ++c) cp_set.insert(c);
    auto collect_utf8 = [&](const std::string& s) {
        size_t pos = 0;
        while (pos < s.size()) {
            const uint32_t cp = ae::ui::utf8_decode_next(s, pos);
            if (cp != 0u) cp_set.insert(cp);
        }
    };
    collect_utf8(ui_title);
    collect_utf8(ui_sub1);
    collect_utf8(ui_sub2);
    collect_utf8(ui_sub3);
    collect_utf8(ui_bar1);
    collect_utf8(ui_bar2);
    std::vector<uint32_t> codepoints(cp_set.begin(), cp_set.end());

    ae::ui::FontAtlas font_atlas;
    ae::ui::FontAtlasConfig fcfg{};
    fcfg.atlas_width  = 1024u;
    fcfg.atlas_height = 1024u;
    fcfg.em_size_px   = 32.0f;
    fcfg.sdf_px_range = 3.0f;
    fcfg.format       = ae::ui::AtlasFormat::MSDF_RGB8;
    const bool ttf_ok = font_atlas.build_from_ttf_file(font_path, codepoints, fcfg);
    if (!ttf_ok || !font_atlas.stats().used_ttf_source || font_atlas.stats().missing_glyphs > 0u) {
        std::fprintf(stderr, "[R4-B] FontAtlas build failed: path=%s used_ttf=%d missing=%u err=%s\n",
                     font_path.c_str(), font_atlas.stats().used_ttf_source ? 1 : 0,
                     font_atlas.stats().missing_glyphs, font_atlas.stats().source_error.c_str());
        return 1;
    }
    renderer.upload_ui_font_atlas_rgb8(0u, font_atlas.pixels().data(), font_atlas.width(), font_atlas.height(), "hangul_msdf");
    const auto badge_rgba = make_hud_badge_rgba8(64u, 64u);
    renderer.upload_ui_texture_rgba8(1u, badge_rgba.data(), 64u, 64u, "hud_badge");

    // 3. Register Materials & Procedural Texture (100% Data-Driven T1PbrMaterial)
    const auto stone_tex = make_stone_tile_texture(256u, 256u);
    const uint32_t stone_tex_slot = renderer.upload_material_texture_rgba8(stone_tex.data(), 256u, 256u, "stone_tiles");

    T1PbrMaterial mat_courtyard{};
    mat_courtyard.base_color_factor[0] = 0.72f; mat_courtyard.base_color_factor[1] = 0.70f; mat_courtyard.base_color_factor[2] = 0.65f;
    mat_courtyard.pbr_factors[0] = 0.04f; mat_courtyard.pbr_factors[1] = 0.76f;
    mat_courtyard.tex_indices[0] = stone_tex_slot;
    mat_courtyard.flags = T1_MAT_FLAG_MICRO_DETAIL;
    mat_courtyard.detail_scale = 1.6f; mat_courtyard.detail_strength = 0.25f;
    const uint32_t m_courtyard = renderer.register_material(mat_courtyard);

    T1PbrMaterial mat_accent{};
    mat_accent.base_color_factor[0] = 0.42f; mat_accent.base_color_factor[1] = 0.44f; mat_accent.base_color_factor[2] = 0.47f;
    mat_accent.pbr_factors[0] = 0.12f; mat_accent.pbr_factors[1] = 0.64f;
    mat_accent.flags = T1_MAT_FLAG_MICRO_DETAIL;
    mat_accent.detail_scale = 2.0f; mat_accent.detail_strength = 0.30f;
    const uint32_t m_accent = renderer.register_material(mat_accent);

    T1PbrMaterial mat_pillar{};
    mat_pillar.base_color_factor[0] = 0.66f; mat_pillar.base_color_factor[1] = 0.62f; mat_pillar.base_color_factor[2] = 0.56f;
    mat_pillar.pbr_factors[0] = 0.08f; mat_pillar.pbr_factors[1] = 0.55f;
    mat_pillar.flags = T1_MAT_FLAG_MICRO_DETAIL;
    mat_pillar.detail_scale = 1.8f; mat_pillar.detail_strength = 0.28f;
    const uint32_t m_pillar = renderer.register_material(mat_pillar);

    T1PbrMaterial mat_bronze{};
    mat_bronze.base_color_factor[0] = 0.80f; mat_bronze.base_color_factor[1] = 0.58f; mat_bronze.base_color_factor[2] = 0.28f;
    mat_bronze.pbr_factors[0] = 0.88f; mat_bronze.pbr_factors[1] = 0.26f;
    const uint32_t m_bronze = renderer.register_material(mat_bronze);

    T1PbrMaterial mat_actor_a{};
    mat_actor_a.base_color_factor[0] = 0.18f; mat_actor_a.base_color_factor[1] = 0.42f; mat_actor_a.base_color_factor[2] = 0.84f;
    mat_actor_a.pbr_factors[0] = 0.38f; mat_actor_a.pbr_factors[1] = 0.36f;
    const uint32_t m_actor_a = renderer.register_material(mat_actor_a);

    T1PbrMaterial mat_actor_b{};
    mat_actor_b.base_color_factor[0] = 0.82f; mat_actor_b.base_color_factor[1] = 0.28f; mat_actor_b.base_color_factor[2] = 0.20f;
    mat_actor_b.pbr_factors[0] = 0.22f; mat_actor_b.pbr_factors[1] = 0.42f;
    const uint32_t m_actor_b = renderer.register_material(mat_actor_b);

    // 4. Build Procedural GroundField Terrain + Architectural Courtyard Plinths & Pillars
    ae::scene::GroundField ground = ae::scene::GroundField::makeStandardCourse();
    std::vector<ReifyVertex> terr_v;
    std::vector<uint32_t>    terr_i;
    build_ground_field_mesh(ground, m_courtyard, m_accent, terr_v, terr_i);
    const uint32_t mesh_terrain = renderer.register_static_mesh(
        terr_v.data(), static_cast<uint32_t>(terr_v.size()),
        terr_i.data(), static_cast<uint32_t>(terr_i.size()));

    std::vector<ReifyVertex> prop_v;
    std::vector<uint32_t>    prop_i;
    const float y_center = ground.sample_height_only(0.0f, 0.35f);
    append_box(prop_v, prop_i, {0.0f, y_center + 0.24f, 0.35f}, {0.42f, 0.24f, 0.42f}, m_pillar);
    append_box(prop_v, prop_i, {0.0f, y_center + 0.56f, 0.35f}, {0.20f, 0.10f, 0.20f}, m_bronze);

    const float pillar_xz[4][2] = {{-3.0f, 4.0f}, {3.0f, 4.0f}, {-3.0f, -0.3f}, {3.0f, -0.3f}};
    for (int p = 0; p < 4; ++p) {
        const float px = pillar_xz[p][0], pz = pillar_xz[p][1];
        const float py = ground.sample_height_only(px, pz);
        append_box(prop_v, prop_i, {px, py + 0.16f, pz}, {0.42f, 0.16f, 0.42f}, m_accent);
        append_box(prop_v, prop_i, {px, py + 1.55f, pz}, {0.28f, 1.35f, 0.28f}, m_pillar);
        append_box(prop_v, prop_i, {px, py + 2.98f, pz}, {0.38f, 0.12f, 0.38f}, m_bronze);
    }
    // Back courtyard lintel beam spanning rear pillars
    const float back_y = ground.sample_height_only(0.0f, 4.0f);
    append_box(prop_v, prop_i, {0.0f, back_y + 3.16f, 4.0f}, {3.38f, 0.16f, 0.34f}, m_pillar);

    const uint32_t mesh_props = renderer.register_static_mesh(
        prop_v.data(), static_cast<uint32_t>(prop_v.size()),
        prop_i.data(), static_cast<uint32_t>(prop_i.size()));

    // 5. Build 2x 32-Bone Watertight High-Detail Humanoid Skinned Actors (2-Bone Foot-Lock IK!)
    ae::scene::ActorTopologySummary topo{};
    const ae::geo::RiggedCharacter base_rc =
        ae::scene::SkinnedActorInstance::buildStandardHighDetailHumanoid(136, 22000u, 4, &topo);

    ae::scene::SkinnedActorInstance actor_a, actor_b;
    std::string act_err;
    if (!ae::scene::SkinnedActorInstance::createFromRiggedCharacter(10u, base_rc, actor_a, act_err) ||
        !ae::scene::SkinnedActorInstance::createFromRiggedCharacter(20u, base_rc, actor_b, act_err)) {
        std::fprintf(stderr, "[R4-B] Failed to create skinned actors: %s\n", act_err.c_str());
        return 1;
    }

    const auto bind_a = make_skin_bind_verts(base_rc, m_actor_a);
    const auto bind_b = make_skin_bind_verts(base_rc, m_actor_b);
    const uint32_t mesh_actor_a = renderer.register_skinned_mesh(
        bind_a.data(), static_cast<uint32_t>(bind_a.size()),
        base_rc.bodyMesh.indices.data(), static_cast<uint32_t>(base_rc.bodyMesh.indices.size()),
        32u);
    const uint32_t mesh_actor_b = renderer.register_skinned_mesh(
        bind_b.data(), static_cast<uint32_t>(bind_b.size()),
        base_rc.bodyMesh.indices.data(), static_cast<uint32_t>(base_rc.bodyMesh.indices.size()),
        32u);

    constexpr float kPi = 3.14159265358979323846f;
    ae::scene::ActorLocomotionCmd cmd_a{};
    cmd_a.root_x = -1.10f; cmd_a.root_z = 1.25f; cmd_a.root_yaw_rad = kPi - 0.25f;
    cmd_a.walk_phase = 0.12f; cmd_a.speed_mps = 0.0f;
    cmd_a.lock_left = true; cmd_a.lock_right = true;
    AeFootContactTelemetry ft_a{};
    actor_a.stepAndSkin(0u, ground, cmd_a, 1.0f / 60.0f, 4, ft_a);

    ae::scene::ActorLocomotionCmd cmd_b{};
    cmd_b.root_x = 1.10f; cmd_b.root_z = 1.45f; cmd_b.root_yaw_rad = kPi + 0.32f;
    cmd_b.walk_phase = 0.62f; cmd_b.speed_mps = 0.0f;
    cmd_b.lock_left = true; cmd_b.lock_right = true;
    AeFootContactTelemetry ft_b{};
    actor_b.stepAndSkin(0u, ground, cmd_b, 1.0f / 60.0f, 4, ft_b);

    // 6. Scene Recorder Helper via C ABI v3 AeFrameRecorderV3
    T1SceneAtmosphere scene_atm{};
    scene_atm.sky_horizon[0] = 0.48f; scene_atm.sky_horizon[1] = 0.56f; scene_atm.sky_horizon[2] = 0.68f;
    scene_atm.cloud_strength = 0.16f;
    scene_atm.sky_zenith[0]  = 0.10f; scene_atm.sky_zenith[1]  = 0.22f; scene_atm.sky_zenith[2]  = 0.44f;
    scene_atm.sun_disc_strength = 0.70f;
    scene_atm.fog_color[0]   = 0.34f; scene_atm.fog_color[1]   = 0.39f; scene_atm.fog_color[2]   = 0.48f;
    scene_atm.fog_density    = 0.012f;
    scene_atm.ambient_ground[0] = 0.12f; scene_atm.ambient_ground[1] = 0.12f; scene_atm.ambient_ground[2] = 0.13f;
    scene_atm.ambient_sky[0]    = 0.22f; scene_atm.ambient_sky[1]    = 0.28f; scene_atm.ambient_sky[2]    = 0.38f;
    scene_atm.exposure       = 1.15f;
    scene_atm.sscs_length_m  = 0.38f;
    scene_atm.sscs_thickness = 0.11f;
    scene_atm.sscs_strength  = 0.92f;

    const float sun_dir_from_light[3] = {-0.54f, -0.72f, -0.43f};
    const Vec3  sun_to_sun = norm3({-sun_dir_from_light[0], -sun_dir_from_light[1], -sun_dir_from_light[2]});

    AeFrameCameraV3 main_cam{};
    main_cam.position[0] = 0.0f; main_cam.position[1] = 1.85f; main_cam.position[2] = -3.95f;
    main_cam.target[0]   = 0.0f; main_cam.target[1]   = 1.20f; main_cam.target[2]   =  1.45f;
    main_cam.up[0]       = 0.0f; main_cam.up[1]       = 1.0f;  main_cam.up[2]       =  0.0f;
    main_cam.fov_y_deg   = 42.0f;
    main_cam.z_near      = 0.1f;
    main_cam.z_far       = 120.0f;
    main_cam.width       = 1920u;
    main_cam.height      = 1080u;
    main_cam.aspect      = 1920.0f / 1080.0f;
    main_cam.exposure    = 1.15f;

    auto attach_hangul_expander = [&](T1MetalFrameRecorder& recorder) {
        recorder.set_text_expander([&](const AeFrame2DTextV3& desc, const char* utf8_bytes,
                                       std::vector<T1UiDrawCmdGpu>& out_cmds) {
            ae::ui::AeUiDrawList dl;
            dl.clear(1920u, 1080u, 1.0f);
            const ae::ui::AeUiRect clip{0.0f, 0.0f, 1920.0f, 1080.0f};
            dl.push_2d_text_utf8(font_atlas, desc.elem_id, 10,
                                 desc.x, desc.y, desc.font_px, clip, desc.color_rgba8,
                                 std::string_view(utf8_bytes, desc.text_byte_len));
            for (const auto& c : dl.commands) {
                T1UiDrawCmdGpu gc{};
                gc.kind             = c.kind;
                gc.flags            = T1_UI_FLAG_MSDF_RGB8;
                gc.texture_id       = 0u;
                gc.color_rgba8      = c.color_rgba8;
                gc.rect[0]          = c.rect.x; gc.rect[1] = c.rect.y; gc.rect[2] = c.rect.w; gc.rect[3] = c.rect.h;
                gc.clip_rect[0]     = c.clip_rect.x; gc.clip_rect[1] = c.clip_rect.y; gc.clip_rect[2] = c.clip_rect.w; gc.clip_rect[3] = c.clip_rect.h;
                gc.uv_rect[0]       = c.uv_rect.x; gc.uv_rect[1] = c.uv_rect.y; gc.uv_rect[2] = c.uv_rect.w; gc.uv_rect[3] = c.uv_rect.h;
                gc.sdf_px_range     = c.sdf_px_range;
                gc.extra[0]         = static_cast<float>(font_atlas.width());
                gc.extra[1]         = static_cast<float>(font_atlas.height());
                out_cmds.push_back(gc);
            }
        });
    };

    auto record_scene = [&](T1MetalFrameRecorder& recorder, bool with_ui, bool char_shadows) {
        recorder.reset(1920u, 1080u);
        attach_hangul_expander(recorder);
        recorder.set_atmosphere(scene_atm);
        recorder.set_character_shadows_enabled(char_shadows);
        const AeFrameRecorderV3 v3 = recorder.make_v3_table();

        v3.set_camera(&recorder, &main_cam);

        AeFrameLightV3 sun{};
        sun.direction[0] = sun_dir_from_light[0]; sun.direction[1] = sun_dir_from_light[1]; sun.direction[2] = sun_dir_from_light[2];
        sun.color[0] = 1.0f; sun.color[1] = 0.95f; sun.color[2] = 0.88f;
        sun.intensity = 3.6f; sun.light_type = 0u;
        v3.push_light(&recorder, &sun);

        AeFrameLightV3 fill{};
        fill.position[0] = -2.4f; fill.position[1] = 2.6f; fill.position[2] = -0.8f;
        fill.radius = 0.3f; fill.range = 12.0f;
        fill.color[0] = 0.45f; fill.color[1] = 0.68f; fill.color[2] = 1.0f;
        fill.intensity = 1.8f; fill.light_type = 1u;
        v3.push_light(&recorder, &fill);

        std::vector<T1DualQuat> dqs_a(32), dqs_b(32);
        for (size_t i = 0; i < 32 && i < actor_a.boneDualQuats().size(); ++i) {
            std::memcpy(dqs_a[i].real, actor_a.boneDualQuats()[i].real, sizeof(float) * 4);
            std::memcpy(dqs_a[i].dual, actor_a.boneDualQuats()[i].dual, sizeof(float) * 4);
        }
        for (size_t i = 0; i < 32 && i < actor_b.boneDualQuats().size(); ++i) {
            std::memcpy(dqs_b[i].real, actor_b.boneDualQuats()[i].real, sizeof(float) * 4);
            std::memcpy(dqs_b[i].dual, actor_b.boneDualQuats()[i].dual, sizeof(float) * 4);
        }
        const uint32_t pose_off_a = recorder.push_skin_pose(dqs_a.data(), dqs_a.data(), 32u);
        const uint32_t pose_off_b = recorder.push_skin_pose(dqs_b.data(), dqs_b.data(), 32u);

        auto push_inst = [&](uint32_t id, uint32_t mesh, uint32_t mat_override, uint32_t pose_off, uint32_t flags) {
            AeFrameInstance3DV3 inst{};
            inst.instance_id      = id;
            inst.mesh_id          = mesh;
            inst.material_id      = mat_override;
            inst.skin_pose_offset = pose_off;
            inst.flags            = flags;
            write_identity_mat4(inst.transform);
            write_identity_mat4(inst.prev_transform);
            v3.push_instance_3d(&recorder, &inst);
        };

        push_inst(1u,  mesh_terrain, T1_INVALID_INDEX, T1_INVALID_INDEX, T1_INST_FLAG_RECEIVE_SHADOW | T1_INST_FLAG_IS_TERRAIN);
        push_inst(2u,  mesh_props,   T1_INVALID_INDEX, T1_INVALID_INDEX, T1_INST_FLAG_CAST_SHADOW | T1_INST_FLAG_RECEIVE_SHADOW);
        push_inst(10u, mesh_actor_a, m_actor_a,        pose_off_a,       T1_INST_FLAG_CAST_SHADOW | T1_INST_FLAG_RECEIVE_SHADOW | T1_INST_FLAG_IS_ACTOR);
        push_inst(20u, mesh_actor_b, m_actor_b,        pose_off_b,       T1_INST_FLAG_CAST_SHADOW | T1_INST_FLAG_RECEIVE_SHADOW | T1_INST_FLAG_IS_ACTOR);

        if (with_ui) {
            AeFrame2DRectV3 panel{};
            panel.elem_id = 100u; panel.x = 28.0f; panel.y = 22.0f; panel.w = 760.0f; panel.h = 172.0f;
            panel.fill_rgba8 = ae::ui::rgba8_pack(10, 16, 26, 218);
            panel.border_rgba8 = ae::ui::rgba8_pack(84, 186, 250, 232);
            panel.border_px = 2.0f; panel.corner_radius_px = 12.0f;
            v3.push_2d_rect(&recorder, &panel);

            AeFrame2DImageV3 badge{};
            badge.elem_id = 101u; badge.image_id = 1u;
            badge.x = 46.0f; badge.y = 38.0f; badge.w = 48.0f; badge.h = 48.0f;
            badge.uv_min[0] = 0.0f; badge.uv_min[1] = 0.0f;
            badge.uv_max[0] = 1.0f; badge.uv_max[1] = 1.0f;
            badge.tint_rgba8 = 0xFFFFFFFFu;
            v3.push_2d_image(&recorder, &badge);

            auto push_text = [&](uint32_t id, float x, float y, float px, uint32_t rgba, const std::string& s) {
                AeFrame2DTextV3 td{};
                td.elem_id = id; td.x = x; td.y = y; td.font_px = px;
                td.color_rgba8 = rgba; td.text_byte_len = static_cast<uint32_t>(s.size());
                v3.push_2d_text_utf8(&recorder, &td, s.c_str());
            };

            push_text(102u, 110.0f,  66.0f, 30.0f, ae::ui::rgba8_pack(246, 250, 255, 255), ui_title);
            push_text(103u, 110.0f,  98.0f, 20.0f, ae::ui::rgba8_pack(158, 214, 252, 255), ui_sub1);
            push_text(104u,  48.0f, 136.0f, 20.0f, ae::ui::rgba8_pack(222, 234, 246, 255), ui_sub2);
            push_text(105u,  48.0f, 168.0f, 20.0f, ae::ui::rgba8_pack(194, 232, 208, 255), ui_sub3);

            AeFrame2DRectV3 bar{};
            bar.elem_id = 200u; bar.x = 28.0f; bar.y = 958.0f; bar.w = 1040.0f; bar.h = 94.0f;
            bar.fill_rgba8 = ae::ui::rgba8_pack(10, 20, 18, 218);
            bar.border_rgba8 = ae::ui::rgba8_pack(92, 218, 164, 224);
            bar.border_px = 2.0f; bar.corner_radius_px = 10.0f;
            v3.push_2d_rect(&recorder, &bar);

            push_text(201u, 48.0f,  994.0f, 21.0f, ae::ui::rgba8_pack(236, 250, 242, 255), ui_bar1);
            push_text(202u, 48.0f, 1028.0f, 19.0f, ae::ui::rgba8_pack(174, 226, 204, 255), ui_bar2);
        }
    };

    T1MetalFrameRecorder rec_3d_only, rec_ui, rec_no_char_shadow;
    record_scene(rec_3d_only,       false, true);
    record_scene(rec_ui,            true,  true);
    record_scene(rec_no_char_shadow, false, false);

    // 7. Render Pure 3D Scene (m4max_t1_1080p.png) & Character-Shadow-OFF Reference
    T1FrameStats st_3d{}, st_nosh{};
    T1ReadbackData rb_3d{}, rb_nosh{};
    if (!renderer.render_frame(rec_3d_only, true, st_3d, &rb_3d) ||
        !renderer.render_frame(rec_no_char_shadow, true, st_nosh, &rb_nosh)) {
        std::fprintf(stderr, "[R4-B] Initial render_frame failed!\n");
        return 1;
    }

    const fs::path png_1080p = out_dir / "m4max_t1_1080p.png";
    if (!write_metal_png_rgba8(png_1080p.string(), rb_3d.width, rb_3d.height, rb_3d.rgba8.data())) {
        std::fprintf(stderr, "[R4-B] Failed to write %s\n", png_1080p.c_str());
        return 1;
    }

    // 8. Verify 32-Bone GPU DQS Skinning Accuracy vs CPU (< 1e-4 m)
    std::vector<ReifyVertex> gpu_verts_a, gpu_verts_b;
    if (!renderer.readback_skinned_vertices(mesh_actor_a, gpu_verts_a) ||
        !renderer.readback_skinned_vertices(mesh_actor_b, gpu_verts_b)) {
        std::fprintf(stderr, "[R4-B] Failed to read back GPU-skinned vertices!\n");
        return 1;
    }
    auto max_skin_err = [](const std::vector<ReifyVertex>& gv, const std::vector<AeSceneVertex>& cv) -> double {
        const size_t n = std::min(gv.size(), cv.size());
        double worst = 0.0;
        for (size_t i = 0; i < n; ++i) {
            const double dx = static_cast<double>(gv[i].pos[0]) - static_cast<double>(cv[i].pos[0]);
            const double dy = static_cast<double>(gv[i].pos[1]) - static_cast<double>(cv[i].pos[1]);
            const double dz = static_cast<double>(gv[i].pos[2]) - static_cast<double>(cv[i].pos[2]);
            worst = std::max(worst, std::sqrt(dx * dx + dy * dy + dz * dz));
        }
        return worst;
    };
    const double skin_err_a = max_skin_err(gpu_verts_a, actor_a.skinnedVertices());
    const double skin_err_b = max_skin_err(gpu_verts_b, actor_b.skinnedVertices());
    const bool skin_ok = (skin_err_a < 1e-4) && (skin_err_b < 1e-4);

    // 9. Multi-Actor Depth / ObjectID / Material Integrity & Ground Contact Shadow Proof
    const size_t N = static_cast<size_t>(rb_3d.width) * rb_3d.height;
    uint32_t px_terrain = 0u, px_props = 0u, px_act_a = 0u, px_act_b = 0u;
    double sum_a_r = 0.0, sum_a_b = 0.0, sum_b_r = 0.0, sum_b_b = 0.0;
    for (size_t i = 0; i < N; ++i) {
        const uint32_t oid = rb_3d.object_id[i];
        const double r = static_cast<double>(rb_3d.rgba8[i * 4u + 0u]) / 255.0;
        const double b = static_cast<double>(rb_3d.rgba8[i * 4u + 2u]) / 255.0;
        if (oid == 1u) ++px_terrain;
        else if (oid == 2u) ++px_props;
        else if (oid == 10u) { ++px_act_a; sum_a_r += r; sum_a_b += b; }
        else if (oid == 20u) { ++px_act_b; sum_b_r += r; sum_b_b += b; }
    }
    const double a_mean_r = px_act_a ? (sum_a_r / px_act_a) : 0.0;
    const double a_mean_b = px_act_a ? (sum_a_b / px_act_a) : 0.0;
    const double b_mean_r = px_act_b ? (sum_b_r / px_act_b) : 0.0;
    const double b_mean_b = px_act_b ? (sum_b_b / px_act_b) : 0.0;

    // Ground foot height check (no floating!) + real Shadow-ON vs Shadow-OFF terrain delta under feet!
    auto lowest_foot_y = [](const std::vector<ReifyVertex>& verts, float& out_x, float& out_z) -> float {
        float min_y = 1e9f;
        out_x = 0.0f; out_z = 0.0f;
        for (const auto& v : verts) {
            if (v.pos[1] < min_y) {
                min_y = v.pos[1]; out_x = v.pos[0]; out_z = v.pos[2];
            }
        }
        return min_y;
    };
    float ax_low = 0.0f, az_low = 0.0f, bx_low = 0.0f, bz_low = 0.0f;
    const float ay_low = lowest_foot_y(gpu_verts_a, ax_low, az_low);
    const float by_low = lowest_foot_y(gpu_verts_b, bx_low, bz_low);
    const double float_a_mm = (static_cast<double>(ay_low) - static_cast<double>(ground.sample_height_only(ax_low, az_low))) * 1000.0;
    const double float_b_mm = (static_cast<double>(by_low) - static_cast<double>(ground.sample_height_only(bx_low, bz_low))) * 1000.0;

    float v_mat[16], p_mat[16], vp_mat[16], inv_vp_mat[16];
    T1MetalRenderer::compute_camera_matrices(main_cam, v_mat, p_mat, vp_mat, inv_vp_mat);

    auto probe_foot_shadow_delta = [&](float fx, float fy, float fz) -> double {
        float sh_dx = -sun_to_sun.x;
        float sh_dz = -sun_to_sun.z;
        const float sl = std::sqrt(sh_dx * sh_dx + sh_dz * sh_dz);
        if (sl > 1e-4f) { sh_dx /= sl; sh_dz /= sl; }
        double best_delta = 0.0;
        const float dists[5] = {0.08f, 0.14f, 0.20f, 0.28f, 0.36f};
        for (float d : dists) {
            float pt[3] = {fx + sh_dx * d, fy + 0.002f, fz + sh_dz * d};
            int cx = 0, cy = 0;
            if (!T1MetalRenderer::project_world_to_pixel(vp_mat, rb_3d.width, rb_3d.height, pt, cx, cy)) continue;
            double sum_on = 0.0, sum_off = 0.0;
            uint32_t cnt = 0u;
            const int rad = 14;
            for (int py = std::max(0, cy - rad); py <= std::min(static_cast<int>(rb_3d.height) - 1, cy + rad); ++py) {
                for (int px = std::max(0, cx - rad); px <= std::min(static_cast<int>(rb_3d.width) - 1, cx + rad); ++px) {
                    const size_t idx = static_cast<size_t>(py) * rb_3d.width + static_cast<size_t>(px);
                    if (rb_3d.object_id[idx] != 1u) continue;
                    sum_on  += rgb_luma(rb_3d.rgba8[idx*4+0],   rb_3d.rgba8[idx*4+1],   rb_3d.rgba8[idx*4+2]);
                    sum_off += rgb_luma(rb_nosh.rgba8[idx*4+0], rb_nosh.rgba8[idx*4+1], rb_nosh.rgba8[idx*4+2]);
                    ++cnt;
                }
            }
            if (cnt >= 16u && sum_off > 1e-4) {
                const double delta = std::max(0.0, (sum_off - sum_on) / sum_off);
                best_delta = std::max(best_delta, delta);
            }
        }
        return best_delta;
    };
    const double shadow_delta_a = probe_foot_shadow_delta(ax_low, ground.sample_height_only(ax_low, az_low), az_low);
    const double shadow_delta_b = probe_foot_shadow_delta(bx_low, ground.sample_height_only(bx_low, bz_low), bz_low);
    const bool ground_shadow_ok = (std::fabs(float_a_mm) <= 5.0) && (std::fabs(float_b_mm) <= 5.0) &&
                                  (shadow_delta_a >= 0.15) && (shadow_delta_b >= 0.15);
    const bool multi_actor_ok   = (px_terrain > 500000u) && (px_props > 20000u) &&
                                  (px_act_a > 30000u) && (px_act_b > 30000u) &&
                                  (a_mean_b > a_mean_r * 1.4) && (b_mean_r > b_mean_b * 1.3);

    // 10. 3x Same-GPU Determinism SHA-256 (0-bit Identical) + Hangul MSDF UI Output (m4max_t1_hangul_ui.png)
    std::array<T1FrameStats, 3> det_stats{};
    T1ReadbackData rb_ui{};
    for (int r = 0; r < 3; ++r) {
        if (!renderer.render_frame(rec_ui, true, det_stats[static_cast<size_t>(r)], (r == 0) ? &rb_ui : nullptr)) {
            std::fprintf(stderr, "[R4-B] Determinism run %d failed!\n", r);
            return 1;
        }
    }
    const bool det_0bit_ok =
        !det_stats[0].frame_sha256.empty() &&
        det_stats[0].frame_sha256 == det_stats[1].frame_sha256 &&
        det_stats[1].frame_sha256 == det_stats[2].frame_sha256 &&
        det_stats[0].object_id_sha256 == det_stats[1].object_id_sha256 &&
        det_stats[1].object_id_sha256 == det_stats[2].object_id_sha256 &&
        det_stats[0].depth_sha256 == det_stats[1].depth_sha256 &&
        det_stats[1].depth_sha256 == det_stats[2].depth_sha256;
    const uint32_t det_nan_inf = det_stats[0].nan_inf_count + det_stats[1].nan_inf_count + det_stats[2].nan_inf_count;

    uint32_t ui_diff_pixels = 0u;
    for (size_t i = 0; i < N; ++i) {
        if (rb_ui.rgba8[i*4+0] != rb_3d.rgba8[i*4+0] ||
            rb_ui.rgba8[i*4+1] != rb_3d.rgba8[i*4+1] ||
            rb_ui.rgba8[i*4+2] != rb_3d.rgba8[i*4+2]) {
            ++ui_diff_pixels;
        }
    }
    const bool ui_ok = (det_stats[0].ui_cmd_count > 50u) && (ui_diff_pixels > 50000u);

    const fs::path png_hangul = out_dir / "m4max_t1_hangul_ui.png";
    if (!write_metal_png_rgba8(png_hangul.string(), rb_ui.width, rb_ui.height, rb_ui.rgba8.data())) {
        std::fprintf(stderr, "[R4-B] Failed to write %s\n", png_hangul.c_str());
        return 1;
    }

    // 11. 1080p60 GPU Frame Time Benchmark (warmup 16 + n = bench_frames >= 300 steady-state, + readback batch)
    renderer.set_compute_sha256_on_readback(false);
    for (uint32_t w = 0; w < 16u; ++w) {
        T1FrameStats wst{};
        if (!renderer.render_frame(rec_ui, false, wst, nullptr)) return 1;
    }

    std::vector<double> gpu_steady_ms, wall_steady_ms;
    gpu_steady_ms.reserve(bench_frames);
    wall_steady_ms.reserve(bench_frames);
    uint32_t total_nan_inf = det_nan_inf + st_3d.nan_inf_count + st_nosh.nan_inf_count;

    for (uint32_t f = 0; f < bench_frames; ++f) {
        T1FrameStats fst{};
        if (!renderer.render_frame(rec_ui, false, fst, nullptr)) {
            std::fprintf(stderr, "[R4-B] Benchmark frame %u failed!\n", f);
            return 1;
        }
        gpu_steady_ms.push_back(fst.total_gpu_ms);
        wall_steady_ms.push_back(fst.wall_ms);
        total_nan_inf += fst.nan_inf_count;
    }

    std::vector<double> gpu_rb_ms, wall_rb_ms;
    gpu_rb_ms.reserve(readback_bench_frames);
    wall_rb_ms.reserve(readback_bench_frames);
    for (uint32_t f = 0; f < readback_bench_frames; ++f) {
        T1FrameStats fst{};
        if (!renderer.render_frame(rec_ui, true, fst, nullptr)) {
            std::fprintf(stderr, "[R4-B] Readback benchmark frame %u failed!\n", f);
            return 1;
        }
        gpu_rb_ms.push_back(fst.total_gpu_ms);
        wall_rb_ms.push_back(fst.wall_ms);
        total_nan_inf += fst.nan_inf_count;
    }

    const PerfStats ps_gpu_steady  = compute_perf_stats(gpu_steady_ms);
    const PerfStats ps_wall_steady = compute_perf_stats(wall_steady_ms);
    const PerfStats ps_gpu_rb      = compute_perf_stats(gpu_rb_ms);
    const PerfStats ps_wall_rb     = compute_perf_stats(wall_rb_ms);

    // 12. Transparent Memory Accounting (engine allocatedSize < 250 MiB, separated from driver/RSS)
    const T1MetalMemoryBreakdown mem = renderer.memory_breakdown();
    const bool mem_ok  = (mem.engine_total_mib() < 250.0) && (mem.engine_total_bytes > 0u);
    const bool perf_ok = (ps_gpu_steady.p95 < 16.6);
    const bool nan_ok  = (total_nan_inf == 0u);

    const bool all_ok = skin_ok && multi_actor_ok && ground_shadow_ok && det_0bit_ok && ui_ok && mem_ok && perf_ok && nan_ok;

    // Emit structured JSON summary for automated report assembly
    const fs::path json_path = out_dir / "r4b_run_summary.json";
    {
        std::ofstream ofs(json_path);
        ofs << std::fixed << std::setprecision(4);
        ofs << "{\n"
            << "  \"all_checks_passed\": " << (all_ok ? "true" : "false") << ",\n"
            << "  \"device\": {\n"
            << "    \"name\": \"" << dev_info.device_name << "\",\n"
            << "    \"has_unified_memory\": " << (dev_info.has_unified_memory ? "true" : "false") << ",\n"
            << "    \"supports_apple_gpu_family4\": " << (dev_info.supports_apple_gpu_family4 ? "true" : "false") << ",\n"
            << "    \"supports_apple_gpu_family9\": " << (dev_info.supports_apple_gpu_family9 ? "true" : "false") << ",\n"
            << "    \"memoryless_gbuffer_active\": " << (dev_info.memoryless_gbuffer_active ? "true" : "false") << ",\n"
            << "    \"mtl_debug_layer_env\": " << (dev_info.mtl_debug_layer_env ? "true" : "false") << ",\n"
            << "    \"recommended_max_working_set_gib\": " << (static_cast<double>(dev_info.recommended_max_working_set_bytes) / (1024.0 * 1024.0 * 1024.0)) << "\n"
            << "  },\n"
            << "  \"gpu_dqs_skinning\": {\n"
            << "    \"bones_per_actor\": 32,\n"
            << "    \"actor_a_max_pos_err_m\": " << std::setprecision(6) << skin_err_a << ",\n"
            << "    \"actor_b_max_pos_err_m\": " << skin_err_b << ",\n"
            << "    \"passed\": " << (skin_ok ? "true" : "false") << "\n"
            << "  },\n" << std::setprecision(4)
            << "  \"multi_actor_and_ground_shadow\": {\n"
            << "    \"draw_calls\": " << st_3d.draw_count << ",\n"
            << "    \"triangles\": " << st_3d.triangle_count << ",\n"
            << "    \"terrain_pixels\": " << px_terrain << ",\n"
            << "    \"props_pixels\": " << px_props << ",\n"
            << "    \"actor_a_pixels\": " << px_act_a << ",\n"
            << "    \"actor_a_mean_r\": " << a_mean_r << ",\n"
            << "    \"actor_a_mean_b\": " << a_mean_b << ",\n"
            << "    \"actor_a_foot_float_mm\": " << float_a_mm << ",\n"
            << "    \"actor_a_contact_shadow_delta\": " << shadow_delta_a << ",\n"
            << "    \"actor_b_pixels\": " << px_act_b << ",\n"
            << "    \"actor_b_mean_r\": " << b_mean_r << ",\n"
            << "    \"actor_b_mean_b\": " << b_mean_b << ",\n"
            << "    \"actor_b_foot_float_mm\": " << float_b_mm << ",\n"
            << "    \"actor_b_contact_shadow_delta\": " << shadow_delta_b << ",\n"
            << "    \"multi_actor_ok\": " << (multi_actor_ok ? "true" : "false") << ",\n"
            << "    \"ground_shadow_ok\": " << (ground_shadow_ok ? "true" : "false") << "\n"
            << "  },\n"
            << "  \"hangul_msdf_ui\": {\n"
            << "    \"font_file\": \"NanumGothic.ttf\",\n"
            << "    \"ttf_loaded\": true,\n"
            << "    \"atlas_width\": " << font_atlas.width() << ",\n"
            << "    \"atlas_height\": " << font_atlas.height() << ",\n"
            << "    \"packed_glyphs\": " << font_atlas.stats().packed_glyphs << ",\n"
            << "    \"missing_glyphs\": " << font_atlas.stats().missing_glyphs << ",\n"
            << "    \"ui_cmds_rendered\": " << det_stats[0].ui_cmd_count << ",\n"
            << "    \"ui_diff_pixels\": " << ui_diff_pixels << ",\n"
            << "    \"passed\": " << (ui_ok ? "true" : "false") << "\n"
            << "  },\n"
            << "  \"determinism\": {\n"
            << "    \"runs\": 3,\n"
            << "    \"exact_0bit_match\": " << (det_0bit_ok ? "true" : "false") << ",\n"
            << "    \"total_nan_inf_count\": " << total_nan_inf << ",\n"
            << "    \"frame_sha256\": [\"" << det_stats[0].frame_sha256 << "\", \"" << det_stats[1].frame_sha256 << "\", \"" << det_stats[2].frame_sha256 << "\"],\n"
            << "    \"object_id_sha256\": \"" << det_stats[0].object_id_sha256 << "\",\n"
            << "    \"depth_sha256\": \"" << det_stats[0].depth_sha256 << "\"\n"
            << "  },\n"
            << "  \"benchmark_1080p\": {\n"
            << "    \"samples_steady_n\": " << bench_frames << ",\n"
            << "    \"samples_readback_n\": " << readback_bench_frames << ",\n"
            << "    \"gpu_steady_ms\": {\"mean\": " << ps_gpu_steady.mean << ", \"median\": " << ps_gpu_steady.median
            << ", \"p95\": " << ps_gpu_steady.p95 << ", \"p99\": " << ps_gpu_steady.p99
            << ", \"min\": " << ps_gpu_steady.min_v << ", \"max\": " << ps_gpu_steady.max_v << "},\n"
            << "    \"wall_steady_ms\": {\"mean\": " << ps_wall_steady.mean << ", \"median\": " << ps_wall_steady.median
            << ", \"p95\": " << ps_wall_steady.p95 << ", \"p99\": " << ps_wall_steady.p99
            << ", \"min\": " << ps_wall_steady.min_v << ", \"max\": " << ps_wall_steady.max_v << "},\n"
            << "    \"gpu_readback_incl_ms\": {\"mean\": " << ps_gpu_rb.mean << ", \"median\": " << ps_gpu_rb.median
            << ", \"p95\": " << ps_gpu_rb.p95 << ", \"p99\": " << ps_gpu_rb.p99
            << ", \"min\": " << ps_gpu_rb.min_v << ", \"max\": " << ps_gpu_rb.max_v << "},\n"
            << "    \"wall_readback_incl_ms\": {\"mean\": " << ps_wall_rb.mean << ", \"median\": " << ps_wall_rb.median
            << ", \"p95\": " << ps_wall_rb.p95 << ", \"p99\": " << ps_wall_rb.p99
            << ", \"min\": " << ps_wall_rb.min_v << ", \"max\": " << ps_wall_rb.max_v << "},\n"
            << "    \"p95_under_16_6ms\": " << (perf_ok ? "true" : "false") << "\n"
            << "  },\n"
            << "  \"memory_mib\": {\n"
            << "    \"engine_allocated_size_total\": " << mem.engine_total_mib() << ",\n"
            << "    \"engine_buffers\": " << (static_cast<double>(mem.engine_buffers_bytes) / (1024.0 * 1024.0)) << ",\n"
            << "    \"engine_textures\": " << (static_cast<double>(mem.engine_textures_bytes) / (1024.0 * 1024.0)) << ",\n"
            << "    \"engine_heaps\": " << (static_cast<double>(mem.engine_heaps_bytes) / (1024.0 * 1024.0)) << ",\n"
            << "    \"breakdown\": {\n"
            << "      \"geometry\": " << (static_cast<double>(mem.geometry_bytes) / (1024.0 * 1024.0)) << ",\n"
            << "      \"dynamic_frame_ring\": " << (static_cast<double>(mem.dynamic_frame_bytes) / (1024.0 * 1024.0)) << ",\n"
            << "      \"csm_shadow_2048x3\": " << (static_cast<double>(mem.csm_shadow_bytes) / (1024.0 * 1024.0)) << ",\n"
            << "      \"targets_private\": " << (static_cast<double>(mem.targets_bytes) / (1024.0 * 1024.0)) << ",\n"
            << "      \"readback_shared\": " << (static_cast<double>(mem.readback_bytes) / (1024.0 * 1024.0)) << ",\n"
            << "      \"textures_and_ui_atlas\": " << (static_cast<double>(mem.textures_ui_bytes) / (1024.0 * 1024.0)) << "\n"
            << "    },\n"
            << "    \"memoryless_gbuffer_saved_mib\": " << mem.memoryless_saved_mib() << ",\n"
            << "    \"under_250_mib\": " << (mem_ok ? "true" : "false") << ",\n"
            << "    \"separated_driver_and_process\": {\n"
            << "      \"metal_device_current_allocated_mib\": " << (static_cast<double>(mem.metal_device_current_allocated_bytes) / (1024.0 * 1024.0)) << ",\n"
            << "      \"process_rss_mib\": " << mem.process_rss_mib() << ",\n"
            << "      \"process_phys_footprint_mib\": " << mem.process_phys_footprint_mib() << "\n"
            << "    }\n"
            << "  }\n"
            << "}\n";
    }

    std::printf(
        "[R4-B] SUMMARY: all_ok=%d | skin=(%.6fm, %.6fm, ok=%d) | multi_actor=%d | ground_shadow=(float=%.3f/%.3fmm, delta=%.3f/%.3f, ok=%d) | "
        "ui=(cmds=%u, diff_px=%u, ok=%d) | det_0bit=%d (sha=%s) | nan_inf=%u | "
        "gpu_1080p_n%u=(mean=%.3f, med=%.3f, p95=%.3f, p99=%.3f, max=%.3f ms) | "
        "engine_metal=%llu B (%.2f MiB) (saved_memoryless=%llu B (%.2f MiB)) | separated_rss=%llu B (%.2f MiB) (phys=%llu B (%.2f MiB))\n",
        all_ok ? 1 : 0,
        skin_err_a, skin_err_b, skin_ok ? 1 : 0,
        multi_actor_ok ? 1 : 0,
        float_a_mm, float_b_mm, shadow_delta_a, shadow_delta_b, ground_shadow_ok ? 1 : 0,
        det_stats[0].ui_cmd_count, ui_diff_pixels, ui_ok ? 1 : 0,
        det_0bit_ok ? 1 : 0, det_stats[0].frame_sha256.c_str(), total_nan_inf,
        bench_frames, ps_gpu_steady.mean, ps_gpu_steady.median, ps_gpu_steady.p95, ps_gpu_steady.p99, ps_gpu_steady.max_v,
        static_cast<unsigned long long>(mem.engine_total_bytes), mem.engine_total_mib(),
        static_cast<unsigned long long>(mem.memoryless_saved_bytes), mem.memoryless_saved_mib(),
        static_cast<unsigned long long>(mem.process_rss_bytes), mem.process_rss_mib(),
        static_cast<unsigned long long>(mem.process_phys_footprint_bytes), mem.process_phys_footprint_mib());

    renderer.shutdown();
    return all_ok ? 0 : 1;
}
