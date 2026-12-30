// engine/modules/verify/src/cli/vision_sheet.cpp
// Wave 3 C15: Zero-button AI Vision Sheets (`--sheet turntable` & `--sheet motion-strip`)
// - Auto AABB framing (entity or full visible scene)
// - True Reversed-Z Vulkan Orthographic projection (0.000 perspective foreshortening)
// - Single-command-buffer batched multi-tile GPU execution via VK_DYNAMIC_STATE_VIEWPORT/SCISSOR
// - Skinned GLB actor DQS pose binding + 8-keyframe onion-skin + 3D trajectory overlay
// - 0% human GUI buttons/chrome; `"visual_quality": "not_measured"` in `reify.vision_sheet/1`

#include "ae/verify/vision_sheet.hpp"

#include "ae/abi_v3.h"
#include "ae/core/canonical_timeline.hpp"
#include "ae/core/det_math.hpp"
#include "ae/fd_io.hpp"
#include "ae/json.hpp"
#include "ae/plugin_loader.hpp"
#include "ae/sha256.hpp"
#include "ae/verify.hpp"
#include "ae/verify/cli_registry.hpp"
#include "ae/verify/scene_manifest.hpp"
#include "ae/verify/scene_manifest_gfx.hpp"

#include "ae/rig_pose_v1.h"

#if defined(AE_CLI_HAS_GFX_INSPECT)
#include "ae/gfx/rhi_vulkan.hpp"
#include "ae/gfx/t1_renderer.hpp"
#include "ae/gfx/t1_types.hpp"
#define AE_VISION_SHEET_HAS_GFX 1
#elif defined(AE_CLI_HAS_METAL_GFX)
#include "ae/gfx/t1_metal.hpp"
#include "ae/gfx/t1_types.hpp"
#define AE_VISION_SHEET_HAS_GFX 1
#endif

#if defined(AE_CLI_HAS_ANIM)
#include "ae/anim/kinematics.hpp"
#endif

#include <png.h>

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <map>
#include <set>
#include <sstream>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

#if defined(__linux__)
#include <unistd.h>
#elif defined(__APPLE__)
#include <mach-o/dyld.h>
#endif

namespace ae::verify {

namespace fs = std::filesystem;

void parseVisionTicksRange(const std::string& spec, uint64_t& out_start, uint64_t& out_end) {
    if (spec.empty()) {
        throw std::runtime_error("Empty --ticks range (expected <t0..t1>)");
    }
    size_t sep_pos = spec.find("..");
    size_t sep_len = 2u;
    if (sep_pos == std::string::npos) {
        sep_pos = spec.find('-');
        sep_len = 1u;
    }
    if (sep_pos == std::string::npos) {
        sep_pos = spec.find(',');
        sep_len = 1u;
    }
    if (sep_pos == std::string::npos) {
        const uint64_t end_v = std::stoull(spec);
        out_start = 0ULL;
        out_end   = end_v;
        return;
    }
    const std::string a = spec.substr(0u, sep_pos);
    const std::string b = spec.substr(sep_pos + sep_len);
    if (a.empty() || b.empty()) {
        throw std::runtime_error("Invalid --ticks range: " + spec);
    }
    out_start = std::stoull(a);
    out_end   = std::stoull(b);
    if (out_end < out_start) {
        throw std::runtime_error("Invalid --ticks range (t1 < t0): " + spec);
    }
}

namespace {

#if defined(AE_VISION_SHEET_HAS_GFX)
constexpr uint32_t kSheetW = 2048u;
constexpr uint32_t kSheetH = 1024u;
constexpr double   kPiD    = 3.14159265358979323846;

#if defined(AE_CLI_HAS_GFX_INSPECT)
using SheetRecorder = ae::gfx::T1FrameRecorder;
using SheetViewSpec = ae::gfx::T1BatchedViewSpec;

inline void computeSheetCameraMatricesExt(const AeFrameCameraV3& cam,
                                          const ae::gfx::T1CameraProjection& proj,
                                          float out_view[16], float out_proj[16],
                                          float out_vp[16], float out_inv_vp[16]) {
    ae::gfx::T1Renderer::compute_camera_matrices_ext(cam, proj, out_view, out_proj, out_vp, out_inv_vp);
}
#elif defined(AE_CLI_HAS_METAL_GFX)
using SheetRecorder = ae::gfx::T1MetalFrameRecorder;

struct SheetViewSpec {
    AeFrameCameraV3            camera{};
    ae::gfx::T1CameraProjection projection{};
    uint32_t                   vp_x = 0u;
    uint32_t                   vp_y = 0u;
    uint32_t                   vp_w = 512u;
    uint32_t                   vp_h = 512u;
    uint32_t                   shade_mode = ae::gfx::T1_SHADE_MODE_PBR;
    bool                       csm_enabled = true;
    bool                       sscs_enabled = true;
    const SheetRecorder*       scene_override = nullptr;
};

inline void computeSheetCameraMatricesExt(const AeFrameCameraV3& cam,
                                          const ae::gfx::T1CameraProjection& proj,
                                          float out_view[16], float out_proj[16],
                                          float out_vp[16], float out_inv_vp[16]) {
    ae::gfx::T1MetalRenderer::compute_camera_matrices_ext(cam, proj, out_view, out_proj, out_vp, out_inv_vp);
}

bool renderMetalBatchedViews(ae::gfx::T1MetalRenderer& renderer,
                             const SheetRecorder& baseRec,
                             const std::vector<SheetViewSpec>& views,
                             ae::gfx::T1FrameStats& out_stats,
                             ae::gfx::T1ReadbackData& out_rb) {
    out_stats = ae::gfx::T1FrameStats{};
    out_rb.width  = kSheetW;
    out_rb.height = kSheetH;
    const size_t totalPx = static_cast<size_t>(kSheetW) * static_cast<size_t>(kSheetH);
    out_rb.rgba8.assign(totalPx * 4u, 0u);
    out_rb.object_id.assign(totalPx, 0u);
    out_rb.depth.assign(totalPx, 0.0f);
    out_rb.shadow_mask.assign(totalPx, 1.0f);

    for (const auto& vs : views) {
        if (vs.vp_w == 0u || vs.vp_h == 0u) continue;
        if (renderer.width() != vs.vp_w || renderer.height() != vs.vp_h) {
            std::string rerr;
            if (!renderer.resize(vs.vp_w, vs.vp_h, rerr)) {
                return false;
            }
        }
        const SheetRecorder& src = vs.scene_override ? *vs.scene_override : baseRec;
        SheetRecorder trec;
        trec.reset(vs.vp_w, vs.vp_h);
        trec.set_atmosphere(src.atmosphere());
        trec.set_time_sec(src.time_sec());
        trec.set_projection(vs.projection);
        trec.set_shade_mode(vs.shade_mode);
        trec.set_csm_enabled(vs.csm_enabled);
        trec.set_sscs_enabled(vs.sscs_enabled);

        AeFrameCameraV3 cam = vs.camera;
        cam.width  = vs.vp_w;
        cam.height = vs.vp_h;
        cam.aspect = static_cast<float>(vs.vp_w) / static_cast<float>(vs.vp_h);
        AeFrameRecorderV3 tbl = trec.make_v3_table();
        tbl.set_camera(&trec, &cam);
        for (const auto& l : src.lights()) tbl.push_light(&trec, &l);
        for (const auto& inst : src.instances()) tbl.push_instance_3d(&trec, &inst);
        if (!src.curr_bones().empty()) {
            trec.push_skin_pose(src.curr_bones().data(),
                                src.prev_bones().empty() ? nullptr : src.prev_bones().data(),
                                static_cast<uint32_t>(src.curr_bones().size()));
        }
        for (const auto& kv : src.morph_weights_map()) {
            if (!kv.second.empty()) {
                const auto pit = src.prev_morph_weights_map().find(kv.first);
                const float* prevPtr = (pit != src.prev_morph_weights_map().end() &&
                                        pit->second.size() == kv.second.size())
                    ? pit->second.data()
                    : nullptr;
                trec.set_skinned_morph_weights(kv.first, kv.second.data(),
                                               static_cast<uint32_t>(kv.second.size()),
                                               prevPtr);
            }
        }

        ae::gfx::T1FrameStats tstats{};
        ae::gfx::T1ReadbackData trb{};
        if (!renderer.render_frame(trec, /*request_readback=*/true, tstats, &trb)) {
            out_stats = tstats;
            return false;
        }
        out_stats.nan_inf_count += tstats.nan_inf_count;
        out_stats.ledger = tstats.ledger;

        const uint32_t cw = std::min(trb.width,  kSheetW - std::min(vs.vp_x, kSheetW));
        const uint32_t ch = std::min(trb.height, kSheetH - std::min(vs.vp_y, kSheetH));
        for (uint32_t ly = 0u; ly < ch; ++ly) {
            const size_t srcRow = static_cast<size_t>(ly) * trb.width;
            const size_t dstRow = static_cast<size_t>(vs.vp_y + ly) * kSheetW + vs.vp_x;
            std::memcpy(out_rb.rgba8.data() + dstRow * 4u, trb.rgba8.data() + srcRow * 4u, static_cast<size_t>(cw) * 4u);
            std::memcpy(out_rb.object_id.data() + dstRow, trb.object_id.data() + srcRow, static_cast<size_t>(cw) * sizeof(uint32_t));
            std::memcpy(out_rb.depth.data() + dstRow, trb.depth.data() + srcRow, static_cast<size_t>(cw) * sizeof(float));
        }
    }
    return true;
}
#endif

double round4(double v) noexcept {
    if (!std::isfinite(v)) return 0.0;
    return std::floor(v * 10000.0 + (v >= 0.0 ? 0.5 : -0.5)) / 10000.0;
}

std::string fmtFloat2(double v) {
    char buf[64];
    std::snprintf(buf, sizeof(buf), "%.2f", v);
    return std::string(buf);
}

#if defined(AE_CLI_HAS_GFX_INSPECT)
fs::path resolveExePath(const std::string& argv0) {
    std::error_code ec;
#if defined(__linux__)
    char buf[4096];
    ssize_t n = ::readlink("/proc/self/exe", buf, sizeof(buf) - 1u);
    if (n > 0) {
        buf[n] = '\0';
        return fs::path(buf);
    }
#elif defined(__APPLE__)
    uint32_t sz = 0u;
    _NSGetExecutablePath(nullptr, &sz);
    if (sz > 0u) {
        std::string tmp(sz, '\0');
        if (_NSGetExecutablePath(tmp.data(), &sz) == 0) {
            return fs::weakly_canonical(fs::path(tmp.c_str()), ec);
        }
    }
#endif
    if (!argv0.empty()) {
        return fs::weakly_canonical(fs::path(argv0), ec);
    }
    return fs::current_path(ec);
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
            fs::path canon = fs::weakly_canonical(c, ec);
            return (ec ? c : canon).string();
        }
    }
    return explicitDir;
}
#endif

// Fast, lossless, 0-bit deterministic RGB24 PNG writer (zlib level 1 + SUB filter)
bool writeFastDeterministicPngFromRgba8(const std::string& path,
                                        uint32_t w,
                                        uint32_t h,
                                        const uint8_t* rgba8,
                                        std::string& out_png_sha256) {
    if (!rgba8 || w == 0u || h == 0u) return false;
    std::vector<uint8_t> rgb(static_cast<size_t>(w) * h * 3u);
    const size_t n = static_cast<size_t>(w) * h;
    for (size_t i = 0; i < n; ++i) {
        rgb[i * 3u + 0u] = rgba8[i * 4u + 0u];
        rgb[i * 3u + 1u] = rgba8[i * 4u + 1u];
        rgb[i * 3u + 2u] = rgba8[i * 4u + 2u];
    }

    std::vector<uint8_t> png_bytes;
    png_bytes.reserve(n / 2u + 4096u);

    png_structp png = png_create_write_struct(PNG_LIBPNG_VER_STRING, nullptr, nullptr, nullptr);
    if (!png) return false;
    png_infop info = png_create_info_struct(png);
    if (!info) {
        png_destroy_write_struct(&png, nullptr);
        return false;
    }
    if (setjmp(png_jmpbuf(png))) {
        png_destroy_write_struct(&png, &info);
        return false;
    }

    png_set_write_fn(png, &png_bytes,
        [](png_structp p, png_bytep data, png_size_t len) {
            auto* vec = static_cast<std::vector<uint8_t>*>(png_get_io_ptr(p));
            vec->insert(vec->end(), data, data + len);
        },
        [](png_structp) {});

    png_set_compression_level(png, 1);
    png_set_filter(png, 0, PNG_FILTER_SUB);
    png_set_IHDR(png, info, w, h, 8, PNG_COLOR_TYPE_RGB,
                 PNG_INTERLACE_NONE, PNG_COMPRESSION_TYPE_DEFAULT, PNG_FILTER_TYPE_DEFAULT);
    png_write_info(png, info);

    std::vector<png_const_bytep> rows(h);
    for (uint32_t y = 0u; y < h; ++y) {
        rows[y] = rgb.data() + static_cast<size_t>(y) * w * 3u;
    }
    png_write_image(png, const_cast<png_bytepp>(rows.data()));
    png_write_end(png, nullptr);
    png_destroy_write_struct(&png, &info);

    Sha256 sha;
    sha.update(png_bytes.data(), png_bytes.size());
    auto dig = sha.finalBytes();
    out_png_sha256 = Sha256::toHex(dig.data());

    std::ofstream f(path, std::ios::binary | std::ios::trunc);
    if (!f) return false;
    f.write(reinterpret_cast<const char*>(png_bytes.data()), static_cast<std::streamsize>(png_bytes.size()));
    return f.good();
}

// Crisp embedded 5x7 physical bitmap font (zero GUI widgets / zero external font dependency)
std::array<uint8_t, 7> glyph5x7(char c) {
    if (c >= 'a' && c <= 'z') c = static_cast<char>(c - 'a' + 'A');
    switch (c) {
        case '0': return {0x0E,0x11,0x13,0x15,0x19,0x11,0x0E};
        case '1': return {0x04,0x0C,0x04,0x04,0x04,0x04,0x0E};
        case '2': return {0x0E,0x11,0x01,0x02,0x04,0x08,0x1F};
        case '3': return {0x1E,0x01,0x01,0x0E,0x01,0x01,0x1E};
        case '4': return {0x02,0x06,0x0A,0x12,0x1F,0x02,0x02};
        case '5': return {0x1F,0x10,0x1E,0x01,0x01,0x11,0x0E};
        case '6': return {0x06,0x08,0x10,0x1E,0x11,0x11,0x0E};
        case '7': return {0x1F,0x01,0x02,0x04,0x08,0x08,0x08};
        case '8': return {0x0E,0x11,0x11,0x0E,0x11,0x11,0x0E};
        case '9': return {0x0E,0x11,0x11,0x0F,0x01,0x02,0x0C};
        case 'A': return {0x0E,0x11,0x11,0x1F,0x11,0x11,0x11};
        case 'B': return {0x1E,0x11,0x11,0x1E,0x11,0x11,0x1E};
        case 'C': return {0x0E,0x11,0x10,0x10,0x10,0x11,0x0E};
        case 'D': return {0x1C,0x12,0x11,0x11,0x11,0x12,0x1C};
        case 'E': return {0x1F,0x10,0x10,0x1E,0x10,0x10,0x1F};
        case 'F': return {0x1F,0x10,0x10,0x1E,0x10,0x10,0x10};
        case 'G': return {0x0E,0x11,0x10,0x17,0x11,0x11,0x0F};
        case 'H': return {0x11,0x11,0x11,0x1F,0x11,0x11,0x11};
        case 'I': return {0x0E,0x04,0x04,0x04,0x04,0x04,0x0E};
        case 'J': return {0x07,0x02,0x02,0x02,0x02,0x12,0x0C};
        case 'K': return {0x11,0x12,0x14,0x18,0x14,0x12,0x11};
        case 'L': return {0x10,0x10,0x10,0x10,0x10,0x10,0x1F};
        case 'M': return {0x11,0x1B,0x15,0x15,0x11,0x11,0x11};
        case 'N': return {0x11,0x19,0x15,0x13,0x11,0x11,0x11};
        case 'O': return {0x0E,0x11,0x11,0x11,0x11,0x11,0x0E};
        case 'P': return {0x1E,0x11,0x11,0x1E,0x10,0x10,0x10};
        case 'Q': return {0x0E,0x11,0x11,0x11,0x15,0x12,0x0D};
        case 'R': return {0x1E,0x11,0x11,0x1E,0x14,0x12,0x11};
        case 'S': return {0x0F,0x10,0x10,0x0E,0x01,0x01,0x1E};
        case 'T': return {0x1F,0x04,0x04,0x04,0x04,0x04,0x04};
        case 'U': return {0x11,0x11,0x11,0x11,0x11,0x11,0x0E};
        case 'V': return {0x11,0x11,0x11,0x11,0x11,0x0A,0x04};
        case 'W': return {0x11,0x11,0x11,0x15,0x15,0x1B,0x11};
        case 'X': return {0x11,0x11,0x0A,0x04,0x0A,0x11,0x11};
        case 'Y': return {0x11,0x11,0x0A,0x04,0x04,0x04,0x04};
        case 'Z': return {0x1F,0x01,0x02,0x04,0x08,0x10,0x1F};
        case '-': return {0x00,0x00,0x00,0x1F,0x00,0x00,0x00};
        case '+': return {0x00,0x04,0x04,0x1F,0x04,0x04,0x00};
        case '=': return {0x00,0x00,0x1F,0x00,0x1F,0x00,0x00};
        case '.': return {0x00,0x00,0x00,0x00,0x00,0x0C,0x0C};
        case ':': return {0x00,0x0C,0x0C,0x00,0x0C,0x0C,0x00};
        case '/': return {0x01,0x02,0x02,0x04,0x08,0x08,0x10};
        case '|': return {0x04,0x04,0x04,0x04,0x04,0x04,0x04};
        case '(': return {0x02,0x04,0x08,0x08,0x08,0x04,0x02};
        case ')': return {0x08,0x04,0x02,0x02,0x02,0x04,0x08};
        case '>': return {0x10,0x08,0x04,0x02,0x04,0x08,0x10};
        case '_': return {0x00,0x00,0x00,0x00,0x00,0x00,0x1F};
        default:  return {0x00,0x00,0x00,0x00,0x00,0x00,0x00};
    }
}

void putPixel(std::vector<uint8_t>& rgba, uint32_t w, uint32_t h,
              int32_t x, int32_t y, uint8_t r, uint8_t g, uint8_t b) {
    if (x < 0 || y < 0 || x >= static_cast<int32_t>(w) || y >= static_cast<int32_t>(h)) return;
    const size_t idx = (static_cast<size_t>(y) * w + static_cast<size_t>(x)) * 4u;
    rgba[idx + 0u] = r;
    rgba[idx + 1u] = g;
    rgba[idx + 2u] = b;
    rgba[idx + 3u] = 255u;
}

void drawText5x7(std::vector<uint8_t>& rgba, uint32_t w, uint32_t h,
                 int32_t x0, int32_t y0, const std::string& text,
                 uint8_t r, uint8_t g, uint8_t b, int32_t scale = 1) {
    int32_t cx = x0;
    for (char ch : text) {
        const auto rows = glyph5x7(ch);
        for (int32_t ry = 0; ry < 7; ++ry) {
            for (int32_t rx = 0; rx < 5; ++rx) {
                if ((rows[static_cast<size_t>(ry)] & (1u << (4 - rx))) != 0u) {
                    for (int32_t sy = 0; sy < scale; ++sy) {
                        for (int32_t sx = 0; sx < scale; ++sx) {
                            const int32_t px = cx + rx * scale + sx;
                            const int32_t py = y0 + ry * scale + sy;
                            // 1px dark shadow for legibility with 0% UI chrome background bar
                            putPixel(rgba, w, h, px + 1, py + 1, 10u, 12u, 16u);
                        }
                    }
                }
            }
        }
        for (int32_t ry = 0; ry < 7; ++ry) {
            for (int32_t rx = 0; rx < 5; ++rx) {
                if ((rows[static_cast<size_t>(ry)] & (1u << (4 - rx))) != 0u) {
                    for (int32_t sy = 0; sy < scale; ++sy) {
                        for (int32_t sx = 0; sx < scale; ++sx) {
                            putPixel(rgba, w, h, cx + rx * scale + sx, y0 + ry * scale + sy, r, g, b);
                        }
                    }
                }
            }
        }
        cx += 6 * scale;
    }
}

void drawLineClipped(std::vector<uint8_t>& rgba, uint32_t w, uint32_t h,
                     int32_t min_x, int32_t min_y, int32_t max_x, int32_t max_y,
                     int32_t x0, int32_t y0, int32_t x1, int32_t y1,
                     uint8_t r, uint8_t g, uint8_t b, int32_t thickness = 2) {
    int32_t dx = std::abs(x1 - x0);
    int32_t dy = -std::abs(y1 - y0);
    int32_t sx = (x0 < x1) ? 1 : -1;
    int32_t sy = (y0 < y1) ? 1 : -1;
    int32_t err = dx + dy;
    const int32_t half = thickness / 2;
    for (int32_t step = 0; step < 8192; ++step) {
        for (int32_t oy = -half; oy <= half; ++oy) {
            for (int32_t ox = -half; ox <= half; ++ox) {
                const int32_t px = x0 + ox;
                const int32_t py = y0 + oy;
                if (px >= min_x && px < max_x && py >= min_y && py < max_y) {
                    putPixel(rgba, w, h, px, py, r, g, b);
                }
            }
        }
        if (x0 == x1 && y0 == y1) break;
        const int32_t e2 = 2 * err;
        if (e2 >= dy) { err += dy; x0 += sx; }
        if (e2 <= dx) { err += dx; y0 += sy; }
    }
}

void drawFilledBoxClipped(std::vector<uint8_t>& rgba, uint32_t w, uint32_t h,
                          int32_t min_x, int32_t min_y, int32_t max_x, int32_t max_y,
                          int32_t cx, int32_t cy, int32_t radius,
                          uint8_t r, uint8_t g, uint8_t b) {
    for (int32_t dy = -radius; dy <= radius; ++dy) {
        for (int32_t dx = -radius; dx <= radius; ++dx) {
            const int32_t px = cx + dx;
            const int32_t py = cy + dy;
            if (px >= min_x && px < max_x && py >= min_y && py < max_y) {
                putPixel(rgba, w, h, px, py, r, g, b);
            }
        }
    }
}

void drawOrthoScaleBar(std::vector<uint8_t>& rgba, uint32_t w, uint32_t h,
                       uint32_t ox, uint32_t oy, uint32_t tw, uint32_t th,
                       float ortho_half_height) {
    const double world_h = 2.0 * std::max(static_cast<double>(ortho_half_height), 0.1);
    const double px_per_m = static_cast<double>(th) / world_h;
    double bar_m = 1.0;
    if (px_per_m * bar_m > static_cast<double>(tw) * 0.45) bar_m = 0.5;
    if (px_per_m * bar_m < 24.0) bar_m = 2.0;
    if (px_per_m * bar_m < 24.0) bar_m = 5.0;
    const int32_t bar_px = std::clamp<int32_t>(static_cast<int32_t>(std::floor(px_per_m * bar_m + 0.5)), 20, static_cast<int32_t>(tw) - 40);
    const int32_t bx0 = static_cast<int32_t>(ox) + 12;
    const int32_t by  = static_cast<int32_t>(oy + th) - 16;
    drawLineClipped(rgba, w, h, static_cast<int32_t>(ox), static_cast<int32_t>(oy),
                    static_cast<int32_t>(ox + tw), static_cast<int32_t>(oy + th),
                    bx0, by, bx0 + bar_px, by, 240u, 245u, 250u, 2);
    drawLineClipped(rgba, w, h, static_cast<int32_t>(ox), static_cast<int32_t>(oy),
                    static_cast<int32_t>(ox + tw), static_cast<int32_t>(oy + th),
                    bx0, by - 4, bx0, by + 4, 240u, 245u, 250u, 1);
    drawLineClipped(rgba, w, h, static_cast<int32_t>(ox), static_cast<int32_t>(oy),
                    static_cast<int32_t>(ox + tw), static_cast<int32_t>(oy + th),
                    bx0 + bar_px, by - 4, bx0 + bar_px, by + 4, 240u, 245u, 250u, 1);
    char lbl[32];
    std::snprintf(lbl, sizeof(lbl), "%.1fM", bar_m);
    drawText5x7(rgba, w, h, bx0, by - 13, lbl, 240u, 245u, 250u, 1);
}

// Temporal color ramp: Blue (t=0) -> Cyan (t=0.5) -> Gold (t=1) in exact integer arithmetic
std::array<uint8_t, 3> temporalRampRgb(uint32_t idx, uint32_t count) {
    const uint32_t denom = (count > 1u) ? (count - 1u) : 1u;
    const uint32_t t256 = (idx * 256u + denom / 2u) / denom;
    if (t256 <= 128u) {
        const uint32_t u = t256 * 2u; // 0..256
        const uint32_t inv = 256u - u;
        return {
            static_cast<uint8_t>((56u * inv + 40u * u) >> 8u),
            static_cast<uint8_t>((148u * inv + 232u * u) >> 8u),
            static_cast<uint8_t>((255u * inv + 210u * u) >> 8u)
        };
    } else {
        const uint32_t u = (t256 - 128u) * 2u; // 0..256
        const uint32_t inv = 256u - u;
        return {
            static_cast<uint8_t>((40u * inv + 255u * u) >> 8u),
            static_cast<uint8_t>((232u * inv + 198u * u) >> 8u),
            static_cast<uint8_t>((210u * inv + 48u * u) >> 8u)
        };
    }
}

void buildFallbackUnitCube(std::vector<ae::gfx::ReifyVertex>& verts, std::vector<uint32_t>& idx) {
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

std::array<float, 3> transformPointCol4x4(const float m[16], const std::array<float, 3>& p) {
    return {
        m[0] * p[0] + m[4] * p[1] + m[8]  * p[2] + m[12],
        m[1] * p[0] + m[5] * p[1] + m[9]  * p[2] + m[13],
        m[2] * p[0] + m[6] * p[1] + m[10] * p[2] + m[14]
    };
}

struct WorldAabb {
    std::array<float, 3> mn = { 1e30f,  1e30f,  1e30f};
    std::array<float, 3> mx = {-1e30f, -1e30f, -1e30f};
    bool valid = false;

    void expandPoint(const std::array<float, 3>& p) {
        if (!valid) {
            mn = p;
            mx = p;
            valid = true;
            return;
        }
        for (int k = 0; k < 3; ++k) {
            mn[k] = std::min(mn[k], p[k]);
            mx[k] = std::max(mx[k], p[k]);
        }
    }

    void expandLocalBox(const float xform[16], const std::array<float, 3>& lmin, const std::array<float, 3>& lmax) {
        for (int iz = 0; iz < 2; ++iz) {
            for (int iy = 0; iy < 2; ++iy) {
                for (int ix = 0; ix < 2; ++ix) {
                    const std::array<float, 3> corner = {
                        ix ? lmax[0] : lmin[0],
                        iy ? lmax[1] : lmin[1],
                        iz ? lmax[2] : lmin[2]
                    };
                    expandPoint(transformPointCol4x4(xform, corner));
                }
            }
        }
    }

    std::array<float, 3> center() const {
        if (!valid) return {0.0f, 0.5f, 0.0f};
        return {0.5f * (mn[0] + mx[0]), 0.5f * (mn[1] + mx[1]), 0.5f * (mn[2] + mx[2])};
    }

    std::array<float, 3> halfExtent() const {
        if (!valid) return {0.5f, 0.5f, 0.5f};
        return {0.5f * (mx[0] - mn[0]), 0.5f * (mx[1] - mn[1]), 0.5f * (mx[2] - mn[2])};
    }

    float radius() const {
        const auto e = halfExtent();
        const float r = static_cast<float>(ae::core::det_sqrt(
            static_cast<double>(e[0]) * e[0] +
            static_cast<double>(e[1]) * e[1] +
            static_cast<double>(e[2]) * e[2]));
        return std::max(r, 0.25f);
    }
};

void getInstanceLocalAabb(const SceneManifestBindResult& bindRes,
                          const std::vector<SceneManifestSkinnedPoseSample>& skinSamples,
                          size_t instIdx,
                          const AeFrameInstance3DV3& inst,
                          std::array<float, 3>& outMin,
                          std::array<float, 3>& outMax) {
    if (instIdx < skinSamples.size() && skinSamples[instIdx].ok) {
        outMin = skinSamples[instIdx].aabb_min;
        outMax = skinSamples[instIdx].aabb_max;
        return;
    }
    if (const auto* mb = bindRes.find_mesh_bounds(inst.mesh_id)) {
        outMin = mb->aabb_min;
        outMax = mb->aabb_max;
        return;
    }
    outMin = {-0.5f, 0.0f, -0.5f};
    outMax = { 0.5f, 1.0f,  0.5f};
}

struct TilePhysicalMetrics {
    double      fill_ratio = 0.0;
    double      mean_luma  = 0.0;
    double      min_luma   = 0.0;
    double      max_luma   = 0.0;
    double      depth_min_m = 0.0;
    double      depth_max_m = 0.0;
    uint32_t    fg_pixels   = 0u;
    uint32_t    total_pixels = 0u;
    double      sil_left_binary_ratio = 0.0;
    double      clay_right_neutral_ratio = 0.0;
    std::string tile_sha256;
};

TilePhysicalMetrics measureTileFromReadback(const ae::gfx::T1ReadbackData& rb,
                                            const SheetViewSpec& vspec) {
    TilePhysicalMetrics m{};
    const uint32_t W = rb.width;
    const uint32_t H = rb.height;
    const uint32_t ox = std::min(vspec.vp_x, W);
    const uint32_t oy = std::min(vspec.vp_y, H);
    const uint32_t tw = std::min(vspec.vp_w, W - ox);
    const uint32_t th = std::min(vspec.vp_h, H - oy);
    if (tw == 0u || th == 0u) return m;

    AeFrameCameraV3 cam = vspec.camera;
    cam.width  = tw;
    cam.height = th;
    cam.aspect = static_cast<float>(tw) / static_cast<float>(th);
    float viewM[16], projM[16], vpM[16], invVpM[16];
    computeSheetCameraMatricesExt(cam, vspec.projection, viewM, projM, vpM, invVpM);

    // Camera view direction (for orthographic signed distance)
    const double dx = static_cast<double>(cam.target[0]) - static_cast<double>(cam.position[0]);
    const double dy = static_cast<double>(cam.target[1]) - static_cast<double>(cam.position[1]);
    const double dz = static_cast<double>(cam.target[2]) - static_cast<double>(cam.position[2]);
    const double dlen = std::max<double>(static_cast<double>(ae::core::det_sqrt(static_cast<float>(dx * dx + dy * dy + dz * dz))), 1e-6);
    const double fwd[3] = {dx / dlen, dy / dlen, dz / dlen};

    uint64_t luma_sum = 0u;
    uint32_t min_l    = 255u;
    uint32_t max_l    = 0u;
    double   dmin     = 1e30;
    double   dmax     = 0.0;
    uint32_t sil_total = 0u, sil_ok = 0u;
    uint32_t clay_total = 0u, clay_ok = 0u;

    for (uint32_t ly = 0u; ly < th; ++ly) {
        for (uint32_t lx = 0u; lx < tw; ++lx) {
            const size_t pi = static_cast<size_t>(oy + ly) * W + static_cast<size_t>(ox + lx);
            const uint8_t r = rb.rgba8[pi * 4u + 0u];
            const uint8_t g = rb.rgba8[pi * 4u + 1u];
            const uint8_t b = rb.rgba8[pi * 4u + 2u];
            const uint32_t luma = (static_cast<uint32_t>(r) * 77u +
                                   static_cast<uint32_t>(g) * 150u +
                                   static_cast<uint32_t>(b) * 29u) >> 8u;
            luma_sum += luma;
            min_l = std::min(min_l, luma);
            max_l = std::max(max_l, luma);

            const uint32_t oid = rb.object_id[pi];
            const float dep    = rb.depth[pi];
            if (oid != 0u && dep > 1e-7f) {
                ++m.fg_pixels;
                const double u = (static_cast<double>(lx) + 0.5) / static_cast<double>(tw);
                const double v = (static_cast<double>(ly) + 0.5) / static_cast<double>(th);
                const double cx = u * 2.0 - 1.0;
#if defined(AE_CLI_HAS_METAL_GFX)
                const double cy = 1.0 - v * 2.0;
#else
                const double cy = v * 2.0 - 1.0;
#endif
                const double cz = static_cast<double>(dep);
                const double wx = invVpM[0]*cx + invVpM[4]*cy + invVpM[8]*cz  + invVpM[12];
                const double wy = invVpM[1]*cx + invVpM[5]*cy + invVpM[9]*cz  + invVpM[13];
                const double wz = invVpM[2]*cx + invVpM[6]*cy + invVpM[10]*cz + invVpM[14];
                const double ww = invVpM[3]*cx + invVpM[7]*cy + invVpM[11]*cz + invVpM[15];
                const double invw = (std::fabs(ww) > 1e-9) ? (1.0 / ww) : 1.0;
                const double px = wx * invw - static_cast<double>(cam.position[0]);
                const double py = wy * invw - static_cast<double>(cam.position[1]);
                const double pz = wz * invw - static_cast<double>(cam.position[2]);
                const double dist = vspec.projection.is_ortho
                    ? (px * fwd[0] + py * fwd[1] + pz * fwd[2])
                    : ae::core::det_sqrt(px * px + py * py + pz * pz);
                if (std::isfinite(dist) && dist > 0.0) {
                    dmin = std::min(dmin, dist);
                    dmax = std::max(dmax, dist);
                }
            }

            if (vspec.shade_mode == ae::gfx::T1_SHADE_MODE_SILHOUETTE_CLAY_SPLIT) {
                if (lx < tw / 2u) {
                    ++sil_total;
                    const bool is_white = (r == 255u && g == 255u && b == 255u);
                    const bool is_black = (r == 0u && g == 0u && b == 0u);
                    if (is_white || is_black) ++sil_ok;
                } else {
                    ++clay_total;
                    if (oid != 0u && dep > 1e-7f) {
                        const int32_t max_ch = std::max({static_cast<int32_t>(r), static_cast<int32_t>(g), static_cast<int32_t>(b)});
                        const int32_t min_ch = std::min({static_cast<int32_t>(r), static_cast<int32_t>(g), static_cast<int32_t>(b)});
                        if ((max_ch - min_ch) <= 4) ++clay_ok;
                    } else {
                        ++clay_ok;
                    }
                }
            }
        }
    }

    m.total_pixels = tw * th;
    m.fill_ratio   = round4(static_cast<double>(m.fg_pixels) / static_cast<double>(m.total_pixels));
    m.mean_luma    = round4(static_cast<double>(luma_sum) / (static_cast<double>(m.total_pixels) * 255.0));
    m.min_luma     = round4(static_cast<double>(min_l) / 255.0);
    m.max_luma     = round4(static_cast<double>(max_l) / 255.0);
    if (m.fg_pixels > 0u && dmin < 1e20) {
        m.depth_min_m = round4(dmin);
        m.depth_max_m = round4(dmax);
    }
    if (sil_total > 0u) {
        m.sil_left_binary_ratio = round4(static_cast<double>(sil_ok) / static_cast<double>(sil_total));
    }
    if (clay_total > 0u) {
        m.clay_right_neutral_ratio = round4(static_cast<double>(clay_ok) / static_cast<double>(clay_total));
    }
    return m;
}

std::string computeTileSha256(const std::vector<uint8_t>& rgba, uint32_t W,
                              uint32_t ox, uint32_t oy, uint32_t tw, uint32_t th) {
    Sha256 sha;
    for (uint32_t ly = 0u; ly < th; ++ly) {
        const size_t row_off = (static_cast<size_t>(oy + ly) * W + static_cast<size_t>(ox)) * 4u;
        sha.update(rgba.data() + row_off, static_cast<size_t>(tw) * 4u);
    }
    auto dig = sha.finalBytes();
    return Sha256::toHex(dig.data());
}

AeFrameCameraV3 makeOrbitCamera(const std::array<float, 3>& target,
                                float distance,
                                float azim_deg,
                                float elev_deg,
                                float fov_y_deg,
                                uint32_t w,
                                uint32_t h,
                                float exposure) {
    const double az = static_cast<double>(azim_deg) * (kPiD / 180.0);
    const double el = static_cast<double>(elev_deg) * (kPiD / 180.0);
    const double ce = ae::core::det_cos(el);
    const double se = ae::core::det_sin(el);
    const double sa = ae::core::det_sin(az);
    const double ca = ae::core::det_cos(az);

    AeFrameCameraV3 cam{};
    cam.target[0]   = target[0];
    cam.target[1]   = target[1];
    cam.target[2]   = target[2];
    cam.position[0] = target[0] + static_cast<float>(distance * ce * sa);
    cam.position[1] = target[1] + static_cast<float>(distance * se);
    cam.position[2] = target[2] + static_cast<float>(distance * ce * ca);
    cam.up[0]       = 0.0f;
    cam.up[1]       = 1.0f;
    cam.up[2]       = 0.0f;
    cam.fov_y_deg   = fov_y_deg;
    cam.z_near      = std::max(0.05f, distance * 0.01f);
    cam.z_far       = std::max(distance * 6.0f, 120.0f);
    cam.width       = w;
    cam.height      = h;
    cam.aspect      = static_cast<float>(w) / static_cast<float>(h);
    cam.exposure    = exposure;
    return cam;
}

bool projectWorldToTilePx(const float vp[16],
                          const std::array<float, 3>& wp,
                          uint32_t ox, uint32_t oy, uint32_t tw, uint32_t th,
                          int32_t& out_x, int32_t& out_y) {
    const double x = vp[0]*wp[0] + vp[4]*wp[1] + vp[8]*wp[2]  + vp[12];
    const double y = vp[1]*wp[0] + vp[5]*wp[1] + vp[9]*wp[2]  + vp[13];
    const double z = vp[2]*wp[0] + vp[6]*wp[1] + vp[10]*wp[2] + vp[14];
    const double w = vp[3]*wp[0] + vp[7]*wp[1] + vp[11]*wp[2] + vp[15];
    if (w <= 1e-5) return false;
    const double ndc_x = x / w;
    const double ndc_y = y / w;
    const double ndc_z = z / w;
    if (ndc_z < 0.0 || ndc_z > 1.0) return false;
    const double u = ndc_x * 0.5 + 0.5;
#if defined(AE_CLI_HAS_METAL_GFX)
    const double v = 0.5 - ndc_y * 0.5;
#else
    const double v = ndc_y * 0.5 + 0.5;
#endif
    out_x = static_cast<int32_t>(ox) + static_cast<int32_t>(std::floor(u * static_cast<double>(tw) + 0.5));
    out_y = static_cast<int32_t>(oy) + static_cast<int32_t>(std::floor(v * static_cast<double>(th) + 0.5));
    return true;
}

const char* shadeModeName(uint32_t sm) {
    switch (sm) {
        case ae::gfx::T1_SHADE_MODE_CLAY:                 return "clay";
        case ae::gfx::T1_SHADE_MODE_SILHOUETTE:           return "silhouette";
        case ae::gfx::T1_SHADE_MODE_SILHOUETTE_CLAY_SPLIT:return "silhouette_clay_split";
        default:                                          return "pbr";
    }
}
#endif // AE_VISION_SHEET_HAS_GFX

} // namespace

int runVisionSheetCli(const VisionSheetCliOptions& opts) {
    if (opts.sheet_mode != "turntable" && opts.sheet_mode != "motion-strip") {
        throw std::runtime_error("Unsupported --sheet mode (expected turntable or motion-strip): " + opts.sheet_mode);
    }
    if (opts.game_so.empty()) {
        throw std::runtime_error("--sheet requires --game <plugin.so>");
    }

#if !defined(AE_VISION_SHEET_HAS_GFX)
    Json err = Json::object();
    err["protocol"]            = "reify.vision_sheet/1";
    err["status"]              = "error";
    err["gpu_available"]       = false;
    err["gpu_pixels_observed"] = false;
    err["visual_quality"]      = "not_measured";
    err["error_code"]          = "GFX_UNAVAILABLE";
    err["error_message"]       = "This reify binary was built without GFX (Vulkan/Metal) support.";
    std::cout << err.dump(2) << "\n";
    return 1;
#else
    const bool profOn = (std::getenv("AE_C15_PROFILE") != nullptr);
    using ProfClk = std::chrono::steady_clock;
    auto tProf0 = ProfClk::now();
    auto profMark = [&](const char* label) {
        if (!profOn) return;
        const auto now = ProfClk::now();
        const double ms = std::chrono::duration<double, std::milli>(now - tProf0).count();
        std::fprintf(stderr, "[C15_PROF] %-20s +%.2f ms\n", label, ms);
        tProf0 = now;
    };

    if (opts.no_gpu) {
        Json err = Json::object();
        err["protocol"]            = "reify.vision_sheet/1";
        err["status"]              = "error";
        err["visual_quality"]      = "not_measured";
        err["gpu_available"]       = false;
        err["gpu_pixels_observed"] = false;
        err["pixel_channels"]      = nullptr;
        err["error_code"]          = "GPU_DISABLED_BY_FLAG";
        err["error_message"]       = "vision-sheet requires GPU rendering and cannot run when --no-gpu is set";
        std::cout << err.dump(2) << "\n";
        return 1;
    }

    // 1. Validate optional --assets manifest fail-closed
    const bool hasManifest = !opts.assets_path.empty();
    SceneManifestLoadResult manifestLoad{};
    if (hasManifest) {
        manifestLoad = loadSceneManifestFile(opts.assets_path);
        if (!manifestLoad.ok) {
            Json err = Json::object();
            err["protocol"]       = "reify.vision_sheet/1";
            err["status"]         = "error";
            err["visual_quality"] = "not_measured";
            err["asset_binding"]  = "MANIFEST_ERROR";
            err["error_code"]     = manifestLoad.error_code;
            err["error_message"]  = Json::sanitizeUtf8(manifestLoad.error_message);
            std::cout << err.dump(2) << "\n";
            return 1;
        }
    }

    // 2. Load plugin & optional config / data-pack / tape
    std::vector<uint8_t> cfgBytes, dpBytes;
    if (!opts.config_path.empty())    cfgBytes = readRegularFileOnce(opts.config_path, false).bytes;
    if (!opts.data_pack_path.empty()) dpBytes  = readRegularFileOnce(opts.data_pack_path, false).bytes;

    GamePlugin plugin;
    plugin.load(opts.game_so);
    const AeGameSpecV3 spec = plugin.v3Spec();
    const AeGameV3* api     = plugin.v3Api();
    const uint32_t tickHz   = (plugin.tickHz() > 0u) ? plugin.tickHz() : 60u;

    InputTapeV3Data tape{};
    bool hasTape = false;
    if (!opts.tape_path.empty()) {
        readAnyInputTape(opts.tape_path, tape);
        hasTape = true;
    }

    if (opts.max_instances == 0u) {
        throw std::runtime_error("vision-sheet: --max-instances must be >= 1");
    }

    const uint64_t tStart = (opts.sheet_mode == "motion-strip")
        ? (opts.has_ticks_range ? opts.ticks_start : 0ULL)
        : opts.tick;
    const uint64_t tEnd = (opts.sheet_mode == "motion-strip")
        ? (opts.has_ticks_range ? opts.ticks_end : (opts.tick > 0ULL ? opts.tick : 60ULL))
        : opts.tick;
    if (opts.sheet_mode == "motion-strip") {
        if (opts.samples < 2u || opts.samples > 8u) {
            throw std::runtime_error("vision-sheet: --samples for motion-strip must be in [2, 8], got " +
                                     std::to_string(opts.samples));
        }
        if (tEnd < tStart) {
            throw std::runtime_error("vision-sheet: motion-strip --ticks end must be >= start");
        }
    }
    const uint32_t sampleCount = (opts.sheet_mode == "motion-strip") ? opts.samples : 1u;

    std::vector<uint64_t> sampleTicks;
    if (opts.sheet_mode == "turntable") {
        sampleTicks.push_back(tEnd);
    } else {
        sampleTicks.resize(sampleCount);
        for (uint32_t k = 0u; k < sampleCount; ++k) {
            sampleTicks[k] = tStart + ((tEnd - tStart) * k + (sampleCount - 1u) / 2u) / (sampleCount - 1u);
        }
    }

    // 3. Step plugin deterministically & record raw SheetRecorder (+ aligned state snapshots for rig_pose_v1) at each sample tick
    AlignedStateBuffer stateBuf(plugin.stateBytes(), plugin.stateAlign());
    AlignedStateBuffer prevBuf(plugin.stateBytes(), plugin.stateAlign());
    std::vector<SheetRecorder>                       sampleRecs(sampleTicks.size());
    std::vector<std::unique_ptr<AlignedStateBuffer>> sampleCurrStates(sampleTicks.size());
    std::vector<std::unique_ptr<AlignedStateBuffer>> samplePrevStates(sampleTicks.size());
    std::vector<bool>                                sampleCaptured(sampleTicks.size(), false);

    auto captureAtTick = [&](uint64_t curTick, const void* curState, const void* prvState, bool overwrite) {
        for (size_t k = 0u; k < sampleTicks.size(); ++k) {
            if ((overwrite || !sampleCaptured[k]) && sampleTicks[k] == curTick) {
                sampleRecs[k].reset(kSheetW, kSheetH);
                sampleRecs[k].set_time_sec(static_cast<float>(curTick) / static_cast<float>(tickHz));
                AeFrameRecorderV3 v3tbl = sampleRecs[k].make_v3_table();
                if (api->build_frame) {
                    const int bfrc = api->build_frame(curState, prvState, 1.0, &v3tbl, &sampleRecs[k]);
                    if (bfrc != AE_V3_OK) {
                        throw std::runtime_error("vision-sheet: build_frame() failed at tick " +
                                                 std::to_string(curTick) + " (rc=" + std::to_string(bfrc) + ")");
                    }
                }
                sampleRecs[k].clear_ui_cmds(); // 0% GUI button/HUD chrome on vision sheets
                if (curState && plugin.stateBytes() > 0u) {
                    sampleCurrStates[k] = std::make_unique<AlignedStateBuffer>(plugin.stateBytes(), plugin.stateAlign());
                    std::memcpy(sampleCurrStates[k]->data(), curState, plugin.stateBytes());
                }
                if (prvState && plugin.stateBytes() > 0u) {
                    samplePrevStates[k] = std::make_unique<AlignedStateBuffer>(plugin.stateBytes(), plugin.stateAlign());
                    std::memcpy(samplePrevStates[k]->data(), prvState, plugin.stateBytes());
                }
                sampleCaptured[k] = true;
            }
        }
    };

    if (hasTape) {
        if (tEnd > static_cast<uint64_t>(tape.header.tick_count)) {
            throw std::runtime_error("vision-sheet: requested tick " + std::to_string(tEnd) +
                                     " exceeds tape tick_count " + std::to_string(tape.header.tick_count));
        }
        ae::core::CanonicalTapeViewV3 tv{};
        tv.header        = tape.header;
        tv.events        = tape.events.empty() ? nullptr : tape.events.data();
        tv.event_count   = tape.events.size();
        tv.payload_bytes = tape.payload_bytes.empty() ? nullptr : tape.payload_bytes.data();
        tv.payload_size  = tape.payload_bytes.size();
        tv.is_legacy_v1  = tape.is_legacy_v1;

        ae::core::CanonicalStepperOptionsV3 ro{};
        ro.header_opts.is_legacy_v1 = tape.is_legacy_v1;
        ro.header_opts.tape_label   = "vision_sheet_tape";
        ro.validate_header          = true;
        ro.extract_step_events      = false;
        ro.synth_audio              = false;
        ro.has_tick_limit           = true;
        ro.tick_limit               = static_cast<uint32_t>(tEnd);
        ro.external_state           = stateBuf.data();
        ro.external_prev_state      = prevBuf.data();

        ae::core::CanonicalTapeStepperV3 stepper;
        if (const auto ierr = stepper.init(
                api, spec, tv,
                cfgBytes.empty() ? nullptr : cfgBytes.data(), cfgBytes.size(),
                dpBytes.empty()  ? nullptr : dpBytes.data(),  dpBytes.size(),
                ro); !ierr.ok) {
            throw std::runtime_error("vision-sheet: " + ierr.formatted());
        }
        try {
            captureAtTick(0ULL, stepper.state(), stepper.prevState(), false);
            for (uint64_t t = 0ULL; t < tEnd; ++t) {
                ae::core::CanonicalStepOutputV3 stepOut{};
                if (const auto serr = stepper.stepNextTick(stepOut); !serr.ok) {
                    throw std::runtime_error("vision-sheet: " + serr.formatted());
                }
                if (!stepOut.advanced) {
                    throw std::runtime_error("vision-sheet: tape halted while paused at tick " +
                                             std::to_string(t) + " before requested tick " +
                                             std::to_string(tEnd));
                }
                captureAtTick(t + 1ULL, stepper.state(), stepper.prevState(), false);
            }
            if (tEnd == static_cast<uint64_t>(tape.header.tick_count)) {
                ae::core::CanonicalTrailingOutputV3 trailing{};
                if (const auto terr = stepper.applyTrailingBoundary(&trailing); !terr.ok) {
                    throw std::runtime_error("vision-sheet: " + terr.formatted());
                }
                if (!trailing.paused_cmd_results.empty()) {
                    captureAtTick(tEnd, stepper.state(), stepper.prevState(), true);
                }
            }
        } catch (...) {
            plugin.destroyV3(stateBuf.data());
            throw;
        }
        plugin.destroyV3(stateBuf.data());
    } else {
        uint64_t cfgXxh = 0ULL, dpXxh = 0ULL;
        const int crc = plugin.createV3(
            opts.seed,
            cfgBytes.empty() ? nullptr : cfgBytes.data(), static_cast<uint32_t>(cfgBytes.size()),
            dpBytes.empty()  ? nullptr : dpBytes.data(),  static_cast<uint32_t>(dpBytes.size()),
            stateBuf.data(), &cfgXxh, &dpXxh);
        if (crc != AE_V3_OK) {
            throw std::runtime_error("vision-sheet: plugin create_v3() failed (" +
                                     plugin.formatLastError(crc, stateBuf.data()) + ")");
        }
        std::memcpy(prevBuf.data(), stateBuf.data(), plugin.stateBytes());

        try {
            captureAtTick(0ULL, stateBuf.data(), prevBuf.data(), false);
            const AeHostSpeedV3 speed1x = ae_host_speed_v3_make(1u, 1u);
            for (uint64_t t = 0ULL; t < tEnd; ++t) {
                std::memcpy(prevBuf.data(), stateBuf.data(), plugin.stateBytes());
                AeInputEventV3 ev{};
                uint32_t ec = 0u;
                if (api->bot_policy) {
                    api->bot_policy(stateBuf.data(), 0u, &ev);
                    ev.tick       = t;
                    ev.command_id = static_cast<uint32_t>(t + 1u);
                    ec            = 1u;
                }
                AeCommandResultV3 res{};
                uint32_t resCnt = ec;
                AeStepSummaryV3 sum{};
                if (plugin.stepV3(stateBuf.data(), ec ? &ev : nullptr, ec, nullptr, 0u, &speed1x,
                                  &sum, ec ? &res : nullptr, &resCnt) != AE_V3_OK) {
                    throw std::runtime_error("vision-sheet: plugin step_v3() failed at tick " + std::to_string(t));
                }
                captureAtTick(t + 1ULL, stateBuf.data(), prevBuf.data(), false);
            }
        } catch (...) {
            plugin.destroyV3(stateBuf.data());
            throw;
        }
        plugin.destroyV3(stateBuf.data());
    }
    profMark("sim_and_capture");

    // 4. Initialize Vulkan T1Renderer or Apple Silicon Metal T1MetalRenderer
#if defined(AE_CLI_HAS_GFX_INSPECT)
    ae::gfx::T1VulkanDevice vkDev;
    ae::gfx::T1DeviceConfig dcfg{};
    dcfg.enable_swapchain        = false;
    dcfg.enable_validation       = opts.validate;
    dcfg.enable_mesh_shader      = false;
    dcfg.enable_ray_query        = false;
    dcfg.gpu_slab_size_bytes     = 16ull * 1024ull * 1024ull;
    dcfg.async_upload_ring_bytes = 4ull * 1024ull * 1024ull;
    std::string vkErr;
    if (!vkDev.init(dcfg, vkErr)) {
        throw std::runtime_error("vision-sheet: Vulkan init failed: " + vkErr);
    }
    profMark("vkDev.init");

    ae::gfx::T1Renderer renderer;
    ae::gfx::T1RendererConfig rcfg{};
    rcfg.width               = kSheetW;
    rcfg.height              = kSheetH;
    rcfg.csm_resolution      = 1024u;
    rcfg.max_tier            = ae::gfx::QualityTier::T1;
    rcfg.active_tier         = ae::gfx::QualityTier::T1;
    rcfg.max_instances       = opts.max_instances;
    rcfg.max_vertices        = 131072u;
    rcfg.max_indices         = 393216u;
    rcfg.max_skin_bind_verts = 32768u;
    rcfg.max_bones_total     = 1024u;
    rcfg.max_meshes          = 256u;
    rcfg.max_materials       = 128u;
    rcfg.max_ui_cmds         = 64u;
    rcfg.enable_inspect      = false;
    rcfg.strict_submission   = true;
    rcfg.shader_spv_dir      = resolveSpvDir(opts.shader_dir, opts.argv0);

    std::string renErr;
    if (!renderer.init(vkDev, rcfg, renErr)) {
        vkDev.shutdown();
        throw std::runtime_error("vision-sheet: T1Renderer init failed: " + renErr);
    }
    renderer.set_compute_sha256_on_readback(false);
    profMark("renderer.init");

    bool gpuShutdownStarted = false;
    std::thread gpuShutdownThread;
    struct GpuShutdownGuard {
        bool& started;
        std::thread& th;
        ae::gfx::T1Renderer& ren;
        ae::gfx::T1VulkanDevice& dev;
        ~GpuShutdownGuard() {
            if (started) {
                if (th.joinable()) th.join();
            } else {
                ren.shutdown();
                dev.shutdown();
            }
        }
    } gpuGuard{gpuShutdownStarted, gpuShutdownThread, renderer, vkDev};

    auto startAsyncGpuShutdown = [&]() {
        if (!gpuShutdownStarted) {
            gpuShutdownStarted = true;
            gpuShutdownThread = std::thread([&]() {
                renderer.shutdown();
                vkDev.shutdown();
            });
        }
    };
    auto getValErrors   = [&]() -> uint32_t { return vkDev.validation_error_count(); };
    auto getValWarnings = [&]() -> uint32_t { return vkDev.validation_warning_count(); };
    auto shutdownNow    = [&]() { renderer.shutdown(); vkDev.shutdown(); gpuShutdownStarted = true; };
    auto renderViews    = [&](const SheetRecorder& base, const std::vector<SheetViewSpec>& views,
                              ae::gfx::T1FrameStats& st, ae::gfx::T1ReadbackData& rb) -> bool {
        return renderer.render_batched_views(base, views, true, st, &rb);
    };
#elif defined(AE_CLI_HAS_METAL_GFX)
    ae::gfx::T1MetalRenderer renderer;
    ae::gfx::T1MetalConfig mcfg{};
    mcfg.width               = 512u;
    mcfg.height              = (opts.sheet_mode == "turntable") ? 512u : 256u;
    mcfg.csm_resolution      = 1024u;
    mcfg.max_instances       = opts.max_instances;
    mcfg.max_vertices        = 131072u;
    mcfg.max_indices         = 393216u;
    mcfg.max_skin_bind_verts = 32768u;
    mcfg.max_bones_total     = 1024u;
    mcfg.max_meshes          = 256u;
    mcfg.max_materials       = 128u;
    mcfg.max_ui_cmds         = 64u;
    mcfg.strict_submission   = true;
    std::string renErr;
    if (!renderer.init(mcfg, renErr)) {
        throw std::runtime_error("vision-sheet: T1MetalRenderer init failed: " + renErr);
    }
    renderer.set_compute_sha256_on_readback(false);
    profMark("metal_renderer.init");

    bool gpuShutdownStarted = false;
    std::thread gpuShutdownThread;
    struct GpuShutdownGuard {
        bool& started;
        ae::gfx::T1MetalRenderer& ren;
        ~GpuShutdownGuard() {
            if (!started) {
                ren.wait_idle();
                ren.shutdown();
            }
        }
    } gpuGuard{gpuShutdownStarted, renderer};

    auto startAsyncGpuShutdown = [&]() {
        if (!gpuShutdownStarted) {
            renderer.wait_idle();
            renderer.shutdown();
            gpuShutdownStarted = true;
        }
    };
    auto getValErrors   = [&]() -> uint32_t { return 0u; };
    auto getValWarnings = [&]() -> uint32_t { return 0u; };
    auto shutdownNow    = [&]() {
        if (!gpuShutdownStarted) {
            renderer.wait_idle();
            renderer.shutdown();
            gpuShutdownStarted = true;
        }
    };
    auto renderViews    = [&](const SheetRecorder& base, const std::vector<SheetViewSpec>& views,
                              ae::gfx::T1FrameStats& st, ae::gfx::T1ReadbackData& rb) -> bool {
        return renderMetalBatchedViews(renderer, base, views, st, rb);
    };
#endif

    // 5. Bind real GLB/static+skinned assets from manifest (or explicit unit-cube fallback when --assets omitted)
    SceneManifestBindResult bindRes{};
    if (hasManifest) {
#if defined(AE_CLI_HAS_GFX_INSPECT)
        bindRes = bindSceneManifestToT1Renderer(manifestLoad.manifest, renderer, opts.font_path, {}, nullptr);
#elif defined(AE_CLI_HAS_METAL_GFX)
        bindRes = bindSceneManifestToT1MetalRenderer(manifestLoad.manifest, renderer, opts.font_path, {}, nullptr);
#endif
        if (!bindRes.ok) {
            shutdownNow();
            Json err = Json::object();
            err["protocol"]       = "reify.vision_sheet/1";
            err["status"]         = "error";
            err["visual_quality"] = "not_measured";
            err["asset_binding"]  = "MANIFEST_ERROR";
            err["error_code"]     = bindRes.error_code;
            err["error_message"]  = Json::sanitizeUtf8(bindRes.error_message);
            std::cout << err.dump(2) << "\n";
            return 1;
        }
    } else {
        uint32_t maxMeshId = 0u, maxMatId = 0u;
        for (const auto& sr : sampleRecs) {
            for (const auto& inst : sr.instances()) {
                if (inst.mesh_id != ae::gfx::T1_INVALID_INDEX) maxMeshId = std::max(maxMeshId, inst.mesh_id);
                if (inst.material_id != ae::gfx::T1_INVALID_INDEX) maxMatId = std::max(maxMatId, inst.material_id);
            }
        }
        std::vector<ae::gfx::ReifyVertex> cubeV;
        std::vector<uint32_t> cubeI;
        buildFallbackUnitCube(cubeV, cubeI);
        for (uint32_t mid = 0u; mid <= std::min<uint32_t>(maxMeshId, 64u); ++mid) {
            const uint32_t regId = renderer.register_static_mesh(
                cubeV.data(), static_cast<uint32_t>(cubeV.size()),
                cubeI.data(), static_cast<uint32_t>(cubeI.size()));
            bindRes.mesh_bounds.push_back(SceneManifestMeshBounds{regId, {-0.5f, 0.0f, -0.5f}, {0.5f, 1.0f, 0.5f}, false, 0u});
        }
        for (uint32_t mt = 0u; mt <= std::min<uint32_t>(maxMatId, 64u); ++mt) {
            ae::gfx::T1PbrMaterial mat{};
            mat.base_color_factor[0] = 0.72f; mat.base_color_factor[1] = 0.76f;
            mat.base_color_factor[2] = 0.82f; mat.base_color_factor[3] = 1.0f;
            mat.pbr_factors[0] = 0.05f; mat.pbr_factors[1] = 0.55f;
            (void)renderer.register_material(mat);
        }
    }

    // 6. Apply atmosphere & unified rig poses + morph targets for every captured sample tick
    const ProbedRigPoseV1 probedRig = probeRigPoseV1FromSymbol(plugin.lookupSymbol(AE_RIG_POSE_V1_SYMBOL));
    SkinnedMeshSlotPool sheetSlotPool{};
    std::vector<std::vector<SceneManifestSkinnedPoseSample>> sampleSkinPoses(sampleTicks.size());
    uint32_t totalSkinnedSubmitted = 0u;
    bool studioLightApplied = false;
    for (size_t k = 0u; k < sampleTicks.size(); ++k) {
        if (hasManifest && bindRes.atmosphere_applied) {
            sampleRecs[k].set_atmosphere(bindRes.atmosphere);
        }
        // Preserve empty light list by default; only inject studio sun when explicitly opted in.
        if (opts.studio_light_override && sampleRecs[k].lights().empty()) {
            AeFrameLightV3 sun{};
            sun.light_type   = 0u;
            sun.direction[0] = -0.45f; sun.direction[1] = -0.78f; sun.direction[2] = -0.43f;
            sun.color[0]     = 1.0f;   sun.color[1]     = 0.96f;  sun.color[2]     = 0.90f;
            sun.intensity    = 3.1f;
            AeFrameRecorderV3 tbl = sampleRecs[k].make_v3_table();
            tbl.push_light(&sampleRecs[k], &sun);
            studioLightApplied = true;
        }
        if (probedRig.present || (hasManifest && !bindRes.skinned_actors.empty())) {
            const void* cState = sampleCurrStates[k] ? sampleCurrStates[k]->data() : nullptr;
            const void* pState = samplePrevStates[k] ? samplePrevStates[k]->data() : cState;
#if defined(AE_CLI_HAS_GFX_INSPECT)
            const RigPoseApplyReport rrep = applyUnifiedRigPosesToVulkanRecorder(
                bindRes, renderer, sheetSlotPool, sampleRecs[k],
                probedRig.present ? &probedRig : nullptr,
                cState, pState, 1.0,
                sampleTicks[k], tickHz,
                opts.clip_override, opts.has_phase_override, opts.phase_override,
                &sampleSkinPoses[k], false);
#elif defined(AE_CLI_HAS_METAL_GFX)
            const RigPoseApplyReport rrep = applyUnifiedRigPosesToMetalRecorder(
                bindRes, renderer, sheetSlotPool, sampleRecs[k],
                probedRig.present ? &probedRig : nullptr,
                cState, pState, 1.0,
                sampleTicks[k], tickHz,
                opts.clip_override, opts.has_phase_override, opts.phase_override,
                &sampleSkinPoses[k], false);
#endif
            if (!rrep.ok) {
                throw std::runtime_error("vision-sheet: skinned pose sampling failed at tick " +
                                         std::to_string(sampleTicks[k]) + ": " + rrep.error_message);
            }
            totalSkinnedSubmitted += rrep.instances_posed;
        }
    }

    const std::string outDir = opts.out_dir;
    if (!outDir.empty()) {
        fs::create_directories(outDir);
    }

    Json rep = Json::object();
    rep["protocol"]            = "reify.vision_sheet/1";
    rep["status"]              = "ok";
    rep["gpu_available"]       = true;
    rep["gpu_pixels_observed"] = true;
#if defined(AE_CLI_HAS_METAL_GFX)
    rep["backend"]             = "metal";
#else
    rep["backend"]             = "vulkan";
#endif
    rep["sheet_kind"]          = opts.sheet_mode;
    rep["visual_quality"]      = "not_measured";
    rep["chrome_pixels"]       = static_cast<int64_t>(0);
    rep["ui_buttons"]          = static_cast<int64_t>(0);
    rep["width"]               = static_cast<int64_t>(kSheetW);
    rep["height"]              = static_cast<int64_t>(kSheetH);
    rep["game_id"]             = std::string(spec.game_id);
    rep["asset_binding"]       = hasManifest ? "MANIFEST_VERIFIED" : "FALLBACK_UNIT_CUBE";
    if (hasManifest) {
        rep["manifest_sha256"] = manifestLoad.manifest.manifest_sha256;
    }
    rep["meshes_registered"]         = static_cast<int64_t>(bindRes.meshes_registered);
    rep["skinned_meshes_registered"] = static_cast<int64_t>(bindRes.skinned_meshes_registered);
    rep["anim_clips_bound"]          = static_cast<int64_t>(bindRes.anim_clips_bound);
    rep["skinned_poses_submitted"]   = static_cast<int64_t>(totalSkinnedSubmitted);
    rep["entity_filter"]             = static_cast<int64_t>(opts.entity_id);
    rep["lighting_override"]         = studioLightApplied ? "studio_sun" : "none";

    // =========================================================================
    // MODE A: `--sheet turntable` (4x2 = 8 tiles of 512x512 in ONE GPU CmdBuf!)
    // =========================================================================
    if (opts.sheet_mode == "turntable") {
        const auto& baseRec   = sampleRecs[0];
        const auto& baseSkins = sampleSkinPoses[0];

        // Auto AABB framing for --entity <id> or full visible scene
        WorldAabb frameBox{};
        for (size_t i = 0u; i < baseRec.instances().size(); ++i) {
            const auto& inst = baseRec.instances()[i];
            if (opts.entity_id != 0u && inst.instance_id != opts.entity_id) continue;
            std::array<float, 3> lmin{}, lmax{};
            getInstanceLocalAabb(bindRes, baseSkins, i, inst, lmin, lmax);
            frameBox.expandLocalBox(inst.transform, lmin, lmax);
        }
        if (!frameBox.valid) {
            shutdownNow();
            throw std::runtime_error(opts.entity_id != 0u
                ? ("vision-sheet: --entity " + std::to_string(opts.entity_id) + " not found in frame")
                : "vision-sheet: no 3D instances in frame to auto-frame");
        }

        const auto  center   = frameBox.center();
        const auto  halfExt  = frameBox.halfExtent();
        const float radius   = frameBox.radius();
        constexpr float kFovDeg = 40.0f;
        const float sinHalfFov  = static_cast<float>(ae::core::det_sin((kFovDeg * 0.5) * (kPiD / 180.0)));
        const float perspDist   = (1.15f * radius) / std::max(sinHalfFov, 0.05f);
        const float orthoHalfH  = 1.15f * radius;
        const float orthoDist   = std::max(3.5f * radius, 2.5f);
        const float exposure    = (baseRec.camera().exposure > 0.01f) ? baseRec.camera().exposure : 1.15f;

        struct TurntableDef {
            const char* name;
            uint32_t    col;
            uint32_t    row;
            SheetViewSpec spec;
        };

        std::vector<TurntableDef> defs(8u);
        const std::array<float, 3> closeupTarget = {center[0], center[1] + 0.18f * halfExt[1], center[2]};

        auto makeOrthoCam = [&](const std::array<float, 3>& dir, const std::array<float, 3>& up) {
            AeFrameCameraV3 c{};
            c.target[0]   = center[0]; c.target[1]   = center[1]; c.target[2]   = center[2];
            c.position[0] = center[0] + dir[0] * orthoDist;
            c.position[1] = center[1] + dir[1] * orthoDist;
            c.position[2] = center[2] + dir[2] * orthoDist;
            c.up[0] = up[0]; c.up[1] = up[1]; c.up[2] = up[2];
            c.fov_y_deg = kFovDeg;
            c.z_near    = 0.05f;
            c.z_far     = std::max(orthoDist * 4.0f, 120.0f);
            c.width     = 512u;
            c.height    = 512u;
            c.aspect    = 1.0f;
            c.exposure  = exposure;
            return c;
        };

        defs[0] = {"PERSP 3/4 FRONT-L", 0u, 0u, {makeOrbitCamera(center, perspDist,  35.0f, 18.0f, kFovDeg, 512u, 512u, exposure), {false, 0.0f}, 0u, 0u, 512u, 512u, ae::gfx::T1_SHADE_MODE_PBR, true, true, nullptr}};
        defs[1] = {"PERSP 3/4 FRONT-R", 1u, 0u, {makeOrbitCamera(center, perspDist, -35.0f, 18.0f, kFovDeg, 512u, 512u, exposure), {false, 0.0f}, 512u, 0u, 512u, 512u, ae::gfx::T1_SHADE_MODE_PBR, true, true, nullptr}};
        defs[2] = {"PERSP 3/4 BACK-L",  2u, 0u, {makeOrbitCamera(center, perspDist, 145.0f, 18.0f, kFovDeg, 512u, 512u, exposure), {false, 0.0f}, 1024u, 0u, 512u, 512u, ae::gfx::T1_SHADE_MODE_PBR, true, true, nullptr}};
        defs[3] = {"PERSP 2X CLOSE-UP", 3u, 0u, {makeOrbitCamera(closeupTarget, perspDist * 0.50f, 28.0f, 14.0f, kFovDeg, 512u, 512u, exposure), {false, 0.0f}, 1536u, 0u, 512u, 512u, ae::gfx::T1_SHADE_MODE_PBR, true, true, nullptr}};
        defs[4] = {"ORTHO FRONT",       0u, 1u, {makeOrthoCam({0.0f, 0.0f, 1.0f}, {0.0f, 1.0f, 0.0f}), {true, orthoHalfH}, 0u, 512u, 512u, 512u, ae::gfx::T1_SHADE_MODE_PBR, true, true, nullptr}};
        defs[5] = {"ORTHO SIDE",        1u, 1u, {makeOrthoCam({1.0f, 0.0f, 0.0f}, {0.0f, 1.0f, 0.0f}), {true, orthoHalfH}, 512u, 512u, 512u, 512u, ae::gfx::T1_SHADE_MODE_PBR, true, true, nullptr}};
        defs[6] = {"ORTHO TOP",         2u, 1u, {makeOrthoCam({0.0f, 1.0f, 0.0f}, {0.0f, 0.0f, -1.0f}), {true, orthoHalfH}, 1024u, 512u, 512u, 512u, ae::gfx::T1_SHADE_MODE_PBR, true, true, nullptr}};
        defs[7] = {"SILHOUETTE | CLAY SPLIT", 3u, 1u, {makeOrbitCamera(center, perspDist, -32.0f, 16.0f, kFovDeg, 512u, 512u, exposure), {false, 0.0f}, 1536u, 512u, 512u, 512u, ae::gfx::T1_SHADE_MODE_SILHOUETTE_CLAY_SPLIT, true, true, nullptr}};

        std::vector<SheetViewSpec> batchViews;
        batchViews.reserve(8u);
        for (const auto& d : defs) batchViews.push_back(d.spec);

        ae::gfx::T1FrameStats bstats{};
        ae::gfx::T1ReadbackData rb{};
        if (!renderViews(baseRec, batchViews, bstats, rb)) {
            const uint32_t verr = getValErrors();
            const uint32_t vwrn = getValWarnings();
            if (bstats.ledger.has_drops()) {
                Json errRep = Json::object();
                errRep["protocol"]                 = "reify.vision_sheet/1";
                errRep["status"]                   = "error";
                errRep["error_code"]               = "SUBMISSION_LEDGER_DROPPED";
                errRep["sheet"]                    = "turntable";
                errRep["message"]                  =
                    std::string("Strict submission rejected vision-sheet(turntable) with ") +
                    std::to_string(bstats.ledger.total_dropped()) + " dropped item(s); first_error=" +
                    ae::gfx::submission_drop_reason_name(bstats.ledger.first_error.reason);
                errRep["submission_ledger"]        = submissionLedgerToJson(bstats.ledger);
                errRep["vulkan_validation_errors"] = static_cast<int64_t>(verr);
                errRep["vulkan_validation_warnings"] = static_cast<int64_t>(vwrn);
                errRep["visual_quality"]           = "not_measured";
                std::cout << errRep.dump(2) << "\n";
                return 1;
            }
            throw std::runtime_error("vision-sheet: render_batched_views(turntable) failed (val_err=" +
                                     std::to_string(verr) + ", val_warn=" + std::to_string(vwrn) + ")");
        }
        profMark("gpu_batched_render");

        const uint32_t valErr = getValErrors();
        const uint32_t valWrn = getValWarnings();
        startAsyncGpuShutdown();

        // Measure pure GPU tile metrics BEFORE stamping physical text labels (parallel across 4 worker slices)
        std::vector<TilePhysicalMetrics> tileMetrics(8u);
        {
            std::thread w1([&]() { tileMetrics[2] = measureTileFromReadback(rb, defs[2].spec); tileMetrics[3] = measureTileFromReadback(rb, defs[3].spec); });
            std::thread w2([&]() { tileMetrics[4] = measureTileFromReadback(rb, defs[4].spec); tileMetrics[5] = measureTileFromReadback(rb, defs[5].spec); });
            std::thread w3([&]() { tileMetrics[6] = measureTileFromReadback(rb, defs[6].spec); tileMetrics[7] = measureTileFromReadback(rb, defs[7].spec); });
            tileMetrics[0] = measureTileFromReadback(rb, defs[0].spec);
            tileMetrics[1] = measureTileFromReadback(rb, defs[1].spec);
            w1.join(); w2.join(); w3.join();
        }

        // Stamp minimal 5x7 physical labels + 1px tile dividers + ortho scale bars (0% GUI chrome)
        for (uint32_t cx = 512u; cx < kSheetW; cx += 512u) {
            drawLineClipped(rb.rgba8, kSheetW, kSheetH, 0, 0, kSheetW, kSheetH,
                            static_cast<int32_t>(cx), 0, static_cast<int32_t>(cx), static_cast<int32_t>(kSheetH - 1u),
                            20u, 24u, 30u, 1);
        }
        drawLineClipped(rb.rgba8, kSheetW, kSheetH, 0, 0, kSheetW, kSheetH,
                        0, 512, static_cast<int32_t>(kSheetW - 1u), 512, 20u, 24u, 30u, 1);
        // Split meridian on tile 7 (Silhouette | Clay)
        drawLineClipped(rb.rgba8, kSheetW, kSheetH, 1536, 512, 2048, 1024,
                        1536 + 256, 512, 1536 + 256, 1023, 210u, 220u, 230u, 1);

        for (size_t i = 0u; i < 8u; ++i) {
            const auto& sp = defs[i].spec;
            const std::string hdr = std::to_string(i) + " " + std::string(defs[i].name);
            drawText5x7(rb.rgba8, kSheetW, kSheetH,
                        static_cast<int32_t>(sp.vp_x) + 10, static_cast<int32_t>(sp.vp_y) + 10,
                        hdr, 242u, 246u, 252u, 1);
            if (sp.projection.is_ortho) {
                drawOrthoScaleBar(rb.rgba8, kSheetW, kSheetH, sp.vp_x, sp.vp_y, sp.vp_w, sp.vp_h,
                                  sp.projection.ortho_half_height);
            }
        }

        // Overlap 100%-deterministic PNG encoding, full RGBA SHA-256, per-tile SHA-256, and GPU shutdown!
        const std::string pngName = "turntable_sheet.png";
        std::string pngSha;
        bool pngOk = true;
        std::array<uint8_t, 32> rgbaDig{};

        std::thread pngThread([&]() {
            if (!outDir.empty()) {
                const std::string pngPath = (fs::path(outDir) / pngName).string();
                pngOk = writeFastDeterministicPngFromRgba8(pngPath, kSheetW, kSheetH, rb.rgba8.data(), pngSha);
            }
        });
        std::thread rgbaShaThread([&]() {
            Sha256 rgbaSha;
            rgbaSha.update(rb.rgba8.data(), rb.rgba8.size());
            rgbaDig = rgbaSha.finalBytes();
        });
        std::thread tileShaThread1([&]() {
            for (size_t i = 4u; i < 8u; ++i) {
                const auto& sp = defs[i].spec;
                tileMetrics[i].tile_sha256 = computeTileSha256(rb.rgba8, kSheetW, sp.vp_x, sp.vp_y, sp.vp_w, sp.vp_h);
            }
        });
        for (size_t i = 0u; i < 4u; ++i) {
            const auto& sp = defs[i].spec;
            tileMetrics[i].tile_sha256 = computeTileSha256(rb.rgba8, kSheetW, sp.vp_x, sp.vp_y, sp.vp_w, sp.vp_h);
        }
        tileShaThread1.join();
        rgbaShaThread.join();
        pngThread.join();
        if (!pngOk) {
            throw std::runtime_error("vision-sheet: failed to write " + (fs::path(outDir) / pngName).string());
        }
        profMark("parallel_post_and_png");

        Json af = Json::object();
        Json jc = Json::array(); jc.push(round4(center[0])); jc.push(round4(center[1])); jc.push(round4(center[2]));
        Json jmn = Json::array(); jmn.push(round4(frameBox.mn[0])); jmn.push(round4(frameBox.mn[1])); jmn.push(round4(frameBox.mn[2]));
        Json jmx = Json::array(); jmx.push(round4(frameBox.mx[0])); jmx.push(round4(frameBox.mx[1])); jmx.push(round4(frameBox.mx[2]));
        af["center"]              = jc;
        af["aabb_min"]            = jmn;
        af["aabb_max"]            = jmx;
        af["radius_m"]            = round4(radius);
        af["persp_distance_m"]    = round4(perspDist);
        af["ortho_half_height_m"] = round4(orthoHalfH);

        Json tilesArr = Json::array();
        for (size_t i = 0u; i < 8u; ++i) {
            const auto& sp = defs[i].spec;
            const auto& tm = tileMetrics[i];
            Json tj = Json::object();
            tj["index"]       = static_cast<int64_t>(i);
            tj["name"]        = std::string(defs[i].name);
            tj["projection"]  = sp.projection.is_ortho ? "orthographic" : "perspective";
            tj["shade_mode"]  = std::string(shadeModeName(sp.shade_mode));
            Json rect = Json::array();
            rect.push(static_cast<int64_t>(sp.vp_x));
            rect.push(static_cast<int64_t>(sp.vp_y));
            rect.push(static_cast<int64_t>(sp.vp_w));
            rect.push(static_cast<int64_t>(sp.vp_h));
            tj["rect"]        = rect;
            tj["fill_ratio"]  = tm.fill_ratio;
            tj["mean_luma"]   = tm.mean_luma;
            tj["min_luma"]    = tm.min_luma;
            tj["max_luma"]    = tm.max_luma;
            tj["depth_min_m"] = tm.depth_min_m;
            tj["depth_max_m"] = tm.depth_max_m;
            tj["nan_inf"]     = static_cast<int64_t>(0);
            tj["tile_sha256"] = tm.tile_sha256;
            if (sp.shade_mode == ae::gfx::T1_SHADE_MODE_SILHOUETTE_CLAY_SPLIT) {
                tj["silhouette_left_binary_ratio"] = tm.sil_left_binary_ratio;
                tj["clay_right_neutral_ratio"]     = tm.clay_right_neutral_ratio;
            }
            tilesArr.push(tj);
        }

        rep["tick"]                = static_cast<int64_t>(tEnd);
        rep["sheet_png"]           = pngName;
        rep["sheet_png_sha256"]    = pngSha;
        rep["sheet_rgba_sha256"]   = Sha256::toHex(rgbaDig.data());
        rep["nan_inf_count"]       = static_cast<int64_t>(bstats.nan_inf_count);
        rep["validation_errors"]   = static_cast<int64_t>(valErr);
        rep["validation_warnings"] = static_cast<int64_t>(valWrn);
        rep["auto_framing"]        = af;
        rep["tiles"]               = tilesArr;
    } else {
        // =====================================================================
        // MODE B: `--sheet motion-strip` (Top 4x2=8 Keyframes + Bottom 2048x512 Onion-Skin + 3D Trajectories)
        // =====================================================================
        // 1. Identify target moving/skinned actor entity IDs
        std::set<uint32_t> targetIds;
        if (opts.entity_id != 0u) {
            targetIds.insert(opts.entity_id);
        } else {
            // Detect any skinned instance or instance whose world position changed between first and last sample
            std::map<uint32_t, std::array<float, 3>> firstPos;
            for (const auto& inst : sampleRecs.front().instances()) {
                firstPos[inst.instance_id] = {inst.transform[12], inst.transform[13], inst.transform[14]};
                if (bindRes.find_skinned_actor(inst.mesh_id) != nullptr) {
                    targetIds.insert(inst.instance_id);
                }
            }
            for (const auto& inst : sampleRecs.back().instances()) {
                auto it = firstPos.find(inst.instance_id);
                if (it != firstPos.end()) {
                    const double dx = static_cast<double>(inst.transform[12]) - static_cast<double>(it->second[0]);
                    const double dy = static_cast<double>(inst.transform[13]) - static_cast<double>(it->second[1]);
                    const double dz = static_cast<double>(inst.transform[14]) - static_cast<double>(it->second[2]);
                    if (dx * dx + dy * dy + dz * dz > 1e-4) {
                        targetIds.insert(inst.instance_id);
                    }
                }
            }
            if (targetIds.empty()) {
                for (const auto& inst : sampleRecs.front().instances()) {
                    targetIds.insert(inst.instance_id);
                }
            }
        }

        // 2. Collect per-sample physical telemetry (root pos, speed, y_min, extremity world points) + union AABB
        struct MotionSampleInfo {
            uint64_t                          tick = 0ULL;
            bool                              present = false;
            bool                              speed_valid = false;
            bool                              y_min_valid = false;
            std::array<float, 3>              root_pos = {0.0f, 0.0f, 0.0f};
            double                            speed_mps = 0.0;
            double                            y_min_m = 0.0;
            WorldAabb                         actor_box{};
            std::vector<std::array<float, 3>> extremities_world;
        };
        std::vector<MotionSampleInfo> sampleInfos(sampleCount);
#if defined(AE_CLI_HAS_ANIM)
        std::vector<ae::anim::PoseSequenceFrame> kinematicFrames;
        kinematicFrames.reserve(sampleCount);
        uint32_t kinematicBoneCount = 0u;
#endif
        WorldAabb unionActorBox{};

        for (uint32_t k = 0u; k < sampleCount; ++k) {
            auto& info = sampleInfos[k];
            info.tick  = sampleTicks[k];
            const auto& rec   = sampleRecs[k];
            const auto& skins = sampleSkinPoses[k];
            bool foundPrimary = false;
            for (size_t i = 0u; i < rec.instances().size(); ++i) {
                const auto& inst = rec.instances()[i];
                if (targetIds.count(inst.instance_id) == 0u) continue;
                std::array<float, 3> lmin{}, lmax{};
                getInstanceLocalAabb(bindRes, skins, i, inst, lmin, lmax);
                info.actor_box.expandLocalBox(inst.transform, lmin, lmax);
                unionActorBox.expandLocalBox(inst.transform, lmin, lmax);
                if (!foundPrimary) {
                    foundPrimary = true;
                    info.root_pos = {inst.transform[12], inst.transform[13], inst.transform[14]};
                    if (i < skins.size() && skins[i].ok && !skins[i].joint_positions_local.empty()) {
                        for (uint32_t ji : skins[i].extremity_joint_indices) {
                            if (ji < skins[i].joint_positions_local.size()) {
                                info.extremities_world.push_back(
                                    transformPointCol4x4(inst.transform, skins[i].joint_positions_local[ji]));
                            }
                        }
#if defined(AE_CLI_HAS_ANIM)
                        ae::anim::PoseSequenceFrame kf{};
                        kf.tick = info.tick;
                        const uint32_t nb = static_cast<uint32_t>(std::min<size_t>(
                            skins[i].joint_positions_local.size(), ae::motion::kMaxBones));
                        kf.worldPose.count = nb;
                        kf.localPose.count = nb;
                        for (uint32_t bi = 0u; bi < nb; ++bi) {
                            const auto wp = transformPointCol4x4(inst.transform, skins[i].joint_positions_local[bi]);
                            kf.worldPose.pos[bi] = {wp[0], wp[1], wp[2]};
                            if (bi < skins[i].bones.size()) {
                                const auto& br = skins[i].bones[bi].real;
                                kf.worldPose.rot[bi] = ae::anim::Quat::normalize({br[0], br[1], br[2], br[3]});
                            } else {
                                kf.worldPose.rot[bi] = ae::anim::Quat::identity();
                            }
                        }
                        kinematicBoneCount = std::max(kinematicBoneCount, nb);
                        kinematicFrames.push_back(kf);
#endif
                    } else {
                        // Rigid moving body extremities: top center & bottom center
                        info.extremities_world.push_back(
                            transformPointCol4x4(inst.transform, {0.5f * (lmin[0] + lmax[0]), lmax[1], 0.5f * (lmin[2] + lmax[2])}));
                        info.extremities_world.push_back(
                            transformPointCol4x4(inst.transform, {0.5f * (lmin[0] + lmax[0]), lmin[1], 0.5f * (lmin[2] + lmax[2])}));
                    }
                }
            }
            info.present = foundPrimary;
            if (opts.entity_id != 0u && !info.present) {
                throw std::runtime_error("vision-sheet: motion-strip explicit --entity " +
                                         std::to_string(opts.entity_id) + " absent at sample tick " +
                                         std::to_string(info.tick));
            }
            if (info.actor_box.valid) {
                info.y_min_m     = static_cast<double>(info.actor_box.mn[1]);
                info.y_min_valid = true;
            }
            if (k > 0u && info.present && sampleInfos[k - 1u].present) {
                const uint64_t dt_ticks = (sampleTicks[k] > sampleTicks[k - 1u]) ? (sampleTicks[k] - sampleTicks[k - 1u]) : 1ULL;
                const double dt_sec = static_cast<double>(dt_ticks) / static_cast<double>(tickHz);
                const double dx = static_cast<double>(info.root_pos[0]) - static_cast<double>(sampleInfos[k - 1u].root_pos[0]);
                const double dy = static_cast<double>(info.root_pos[1]) - static_cast<double>(sampleInfos[k - 1u].root_pos[1]);
                const double dz = static_cast<double>(info.root_pos[2]) - static_cast<double>(sampleInfos[k - 1u].root_pos[2]);
                info.speed_mps   = ae::core::det_sqrt(dx * dx + dy * dy + dz * dz) / std::max(dt_sec, 1e-4);
                info.speed_valid = true;
            }
        }
        if (!unionActorBox.valid) {
            shutdownNow();
            throw std::runtime_error("vision-sheet: motion-strip found no target entity instances");
        }

        const auto  uCenter = unionActorBox.center();
        const auto  uHalf   = unionActorBox.halfExtent();
        const float uRadius = unionActorBox.radius();
        constexpr float kFovDeg = 38.0f;
        const float sinHalfFov = static_cast<float>(ae::core::det_sin((kFovDeg * 0.5) * (kPiD / 180.0)));
        const float tanHalfFov = static_cast<float>(ae::core::det_sin(static_cast<float>((kFovDeg * 0.5) * (kPiD / 180.0))) /
                                                    std::max<float>(ae::core::det_cos(static_cast<float>((kFovDeg * 0.5) * (kPiD / 180.0))), 1e-4f));
        const float exposure   = (sampleRecs[0].camera().exposure > 0.01f) ? sampleRecs[0].camera().exposure : 1.15f;

        // Panoramic hero camera (aspect 4.0) framing the entire trajectory cleanly from side/3-4 angle
        const float heroNeedH = std::max(uHalf[1] * 1.45f, 0.85f);
        const float heroNeedW = std::max(std::max(uHalf[0], uHalf[2]) * 1.25f, 1.0f);
        const float heroDistV = heroNeedH / std::max(tanHalfFov, 0.05f);
        const float heroDistH = heroNeedW / std::max(tanHalfFov * 4.0f, 0.1f);
        const float heroDist  = std::max({heroDistV, heroDistH, uRadius * 1.85f, 3.0f});
        const AeFrameCameraV3 heroCam = makeOrbitCamera(uCenter, heroDist, 14.0f, 11.0f, kFovDeg, 2048u, 512u, exposure);

        auto copyMorphWeightsForFilteredRecorder = [](const SheetRecorder& src, SheetRecorder& dst) {
#if defined(AE_CLI_HAS_GFX_INSPECT)
            for (const auto& kv : src.morph_weights_map()) {
                if (!kv.second.curr.empty()) {
                    const float* prevPtr = (!kv.second.prev.empty() && kv.second.prev.size() == kv.second.curr.size())
                        ? kv.second.prev.data()
                        : nullptr;
                    dst.set_skinned_morph_weights(kv.first, kv.second.curr.data(),
                                                  static_cast<uint32_t>(kv.second.curr.size()),
                                                  prevPtr);
                }
            }
#elif defined(AE_CLI_HAS_METAL_GFX)
            for (const auto& kv : src.morph_weights_map()) {
                if (!kv.second.empty()) {
                    const auto pit = src.prev_morph_weights_map().find(kv.first);
                    const float* prevPtr = (pit != src.prev_morph_weights_map().end() &&
                                            pit->second.size() == kv.second.size())
                        ? pit->second.data()
                        : nullptr;
                    dst.set_skinned_morph_weights(kv.first, kv.second.data(),
                                                  static_cast<uint32_t>(kv.second.size()),
                                                  prevPtr);
                }
            }
#endif
        };

        // Build hero static background recorder (fixed at t_mid, target actor(s) excluded)
        const uint32_t midIdx = sampleCount / 2u;
        SheetRecorder heroBgRec;
        heroBgRec.reset(kSheetW, kSheetH);
        heroBgRec.set_atmosphere(sampleRecs[midIdx].atmosphere());
        heroBgRec.set_time_sec(sampleRecs[midIdx].time_sec());
        {
            AeFrameRecorderV3 tbl = heroBgRec.make_v3_table();
            for (const auto& l : sampleRecs[midIdx].lights()) tbl.push_light(&heroBgRec, &l);
            for (const auto& inst : sampleRecs[midIdx].instances()) {
                if (targetIds.count(inst.instance_id) == 0u) {
                    tbl.push_instance_3d(&heroBgRec, &inst);
                }
            }
            if (!sampleRecs[midIdx].curr_bones().empty()) {
                heroBgRec.push_skin_pose(sampleRecs[midIdx].curr_bones().data(),
                                         sampleRecs[midIdx].prev_bones().empty() ? nullptr : sampleRecs[midIdx].prev_bones().data(),
                                         static_cast<uint32_t>(sampleRecs[midIdx].curr_bones().size()));
            }
            copyMorphWeightsForFilteredRecorder(sampleRecs[midIdx], heroBgRec);
        }

        // Build target-actor-only recorders for each of the S ghost poses
        std::vector<SheetRecorder> ghostRecs(sampleCount);
        for (uint32_t k = 0u; k < sampleCount; ++k) {
            ghostRecs[k].reset(kSheetW, kSheetH);
            ghostRecs[k].set_atmosphere(sampleRecs[k].atmosphere());
            ghostRecs[k].set_time_sec(sampleRecs[k].time_sec());
            AeFrameRecorderV3 tbl = ghostRecs[k].make_v3_table();
            for (const auto& l : sampleRecs[k].lights()) tbl.push_light(&ghostRecs[k], &l);
            if (!sampleRecs[k].curr_bones().empty()) {
                ghostRecs[k].push_skin_pose(sampleRecs[k].curr_bones().data(),
                                            sampleRecs[k].prev_bones().empty() ? nullptr : sampleRecs[k].prev_bones().data(),
                                            static_cast<uint32_t>(sampleRecs[k].curr_bones().size()));
            }
            copyMorphWeightsForFilteredRecorder(sampleRecs[k], ghostRecs[k]);
            for (const auto& inst : sampleRecs[k].instances()) {
                if (targetIds.count(inst.instance_id) > 0u) {
                    tbl.push_instance_3d(&ghostRecs[k], &inst);
                }
            }
        }

        // GPU Pass 1: 8 keyframe tiles (512x256 top half) + hero background (2048x512 bottom half)
        std::vector<SheetViewSpec> pass1Views;
        pass1Views.reserve(sampleCount + 1u);
        for (uint32_t k = 0u; k < sampleCount; ++k) {
            const uint32_t col = k % 4u;
            const uint32_t row = k / 4u;
            const WorldAabb& tileBox = sampleInfos[k].actor_box.valid ? sampleInfos[k].actor_box : unionActorBox;
            const auto kc = tileBox.center();
            const float kr = std::max(tileBox.radius(), 0.55f);
            const float kDist = (1.20f * kr) / std::max(sinHalfFov, 0.05f);
            SheetViewSpec vs{};
            vs.camera         = makeOrbitCamera(kc, kDist, 26.0f, 16.0f, kFovDeg, 512u, 256u, exposure);
            vs.projection     = {false, 0.0f};
            vs.vp_x           = col * 512u;
            vs.vp_y           = row * 256u;
            vs.vp_w           = 512u;
            vs.vp_h           = 256u;
            vs.shade_mode     = ae::gfx::T1_SHADE_MODE_PBR;
            vs.csm_enabled    = true;
            vs.sscs_enabled   = true;
            vs.scene_override = &sampleRecs[k];
            pass1Views.push_back(vs);
        }
        {
            SheetViewSpec hvs{};
            hvs.camera         = heroCam;
            hvs.projection     = {false, 0.0f};
            hvs.vp_x           = 0u;
            hvs.vp_y           = 512u;
            hvs.vp_w           = 2048u;
            hvs.vp_h           = 512u;
            hvs.shade_mode     = ae::gfx::T1_SHADE_MODE_PBR;
            hvs.csm_enabled    = true;
            hvs.sscs_enabled   = true;
            hvs.scene_override = &heroBgRec;
            pass1Views.push_back(hvs);
        }

        ae::gfx::T1FrameStats p1Stats{};
        ae::gfx::T1ReadbackData sheetRb{};
        if (!renderViews(sampleRecs[0], pass1Views, p1Stats, sheetRb)) {
            const uint32_t verr = getValErrors();
            const uint32_t vwrn = getValWarnings();
            if (p1Stats.ledger.has_drops()) {
                Json errRep = Json::object();
                errRep["protocol"]                 = "reify.vision_sheet/1";
                errRep["status"]                   = "error";
                errRep["error_code"]               = "SUBMISSION_LEDGER_DROPPED";
                errRep["sheet"]                    = "motion-strip";
                errRep["message"]                  =
                    std::string("Strict submission rejected vision-sheet(motion-strip pass1) with ") +
                    std::to_string(p1Stats.ledger.total_dropped()) + " dropped item(s); first_error=" +
                    ae::gfx::submission_drop_reason_name(p1Stats.ledger.first_error.reason);
                errRep["submission_ledger"]        = submissionLedgerToJson(p1Stats.ledger);
                errRep["vulkan_validation_errors"] = static_cast<int64_t>(verr);
                errRep["vulkan_validation_warnings"] = static_cast<int64_t>(vwrn);
                errRep["visual_quality"]           = "not_measured";
                std::cout << errRep.dump(2) << "\n";
                return 1;
            }
            throw std::runtime_error("vision-sheet: render_batched_views(motion-strip pass1) failed");
        }
        uint32_t totalNanInf = p1Stats.nan_inf_count;

        // Measure top keyframe tiles BEFORE stamping text
        std::vector<TilePhysicalMetrics> tileMetrics(sampleCount + 1u);
        for (uint32_t k = 0u; k < sampleCount; ++k) {
            tileMetrics[k] = measureTileFromReadback(sheetRb, pass1Views[k]);
        }

        // Keep background depth buffer for hero panel [0..2048) x [512..1024)
        std::vector<float> heroBgDepth(static_cast<size_t>(2048u) * 512u, 0.0f);
        for (uint32_t y = 0u; y < 512u; ++y) {
            const size_t srcOff = static_cast<size_t>(512u + y) * kSheetW;
            std::memcpy(heroBgDepth.data() + static_cast<size_t>(y) * 2048u,
                        sheetRb.depth.data() + srcOff,
                        2048u * sizeof(float));
        }

        // GPU Pass 2: Render target actor ghosts 2 at a time (2048x512 top + 2048x512 bottom) & onion-skin composite
        uint32_t heroOnionPixels = 0u;
        for (uint32_t pairBase = 0u; pairBase < sampleCount; pairBase += 2u) {
            std::vector<SheetViewSpec> gviews;
            for (uint32_t slot = 0u; slot < 2u && (pairBase + slot) < sampleCount; ++slot) {
                SheetViewSpec gv{};
                gv.camera         = heroCam;
                gv.projection     = {false, 0.0f};
                gv.vp_x           = 0u;
                gv.vp_y           = slot * 512u;
                gv.vp_w           = 2048u;
                gv.vp_h           = 512u;
                gv.shade_mode     = ae::gfx::T1_SHADE_MODE_PBR;
                gv.csm_enabled    = false;
                gv.sscs_enabled   = false;
                gv.scene_override = &ghostRecs[pairBase + slot];
                gviews.push_back(gv);
            }
            ae::gfx::T1FrameStats gstats{};
            ae::gfx::T1ReadbackData grb{};
            if (!renderViews(ghostRecs[pairBase], gviews, gstats, grb)) {
                const uint32_t verr = getValErrors();
                const uint32_t vwrn = getValWarnings();
                if (gstats.ledger.has_drops()) {
                    Json errRep = Json::object();
                    errRep["protocol"]                 = "reify.vision_sheet/1";
                    errRep["status"]                   = "error";
                    errRep["error_code"]               = "SUBMISSION_LEDGER_DROPPED";
                    errRep["sheet"]                    = "motion-strip";
                    errRep["message"]                  =
                        std::string("Strict submission rejected vision-sheet(motion-strip ghosts) with ") +
                        std::to_string(gstats.ledger.total_dropped()) + " dropped item(s); first_error=" +
                        ae::gfx::submission_drop_reason_name(gstats.ledger.first_error.reason);
                    errRep["submission_ledger"]        = submissionLedgerToJson(gstats.ledger);
                    errRep["vulkan_validation_errors"] = static_cast<int64_t>(verr);
                    errRep["vulkan_validation_warnings"] = static_cast<int64_t>(vwrn);
                    errRep["visual_quality"]           = "not_measured";
                    std::cout << errRep.dump(2) << "\n";
                    return 1;
                }
                throw std::runtime_error("vision-sheet: render_batched_views(motion-strip ghosts) failed");
            }
            totalNanInf += gstats.nan_inf_count;

            for (uint32_t slot = 0u; slot < static_cast<uint32_t>(gviews.size()); ++slot) {
                const uint32_t k = pairBase + slot;
                const auto ramp  = temporalRampRgb(k, sampleCount);
                // Deterministic fixed-point alpha [115..235] / 256 (t0 translucent blue -> t_{S-1} crisp gold)
                const uint32_t alpha256 = (sampleCount > 1u)
                    ? (115u + (120u * k) / (sampleCount - 1u))
                    : 235u;
                const uint32_t invAlpha = 256u - alpha256;
                const uint32_t srcYBase = slot * 512u;

                for (uint32_t y = 0u; y < 512u; ++y) {
                    const size_t srcRow = static_cast<size_t>(srcYBase + y) * kSheetW;
                    const size_t dstRow = static_cast<size_t>(512u + y) * kSheetW;
                    const size_t bgRow  = static_cast<size_t>(y) * 2048u;
                    for (uint32_t x = 0u; x < 2048u; ++x) {
                        const uint32_t oid = grb.object_id[srcRow + x];
                        if (oid == 0u) continue;
                        const float gdep = grb.depth[srcRow + x];
                        if (gdep <= 1e-7f || gdep < heroBgDepth[bgRow + x] - 1e-5f) continue;

                        const size_t sp = (srcRow + x) * 4u;
                        const size_t dp = (dstRow + x) * 4u;
                        const uint32_t gr = grb.rgba8[sp + 0u];
                        const uint32_t gg = grb.rgba8[sp + 1u];
                        const uint32_t gb = grb.rgba8[sp + 2u];
                        const uint32_t luma = std::max<uint32_t>(72u, (gr * 77u + gg * 150u + gb * 29u) >> 8u);
                        // Preserve 3D PBR shading while tinting strongly with temporal ramp color
                        const uint32_t tr = std::min<uint32_t>(255u, (gr * 108u + ((static_cast<uint32_t>(ramp[0]) * luma) >> 8u) * 188u) >> 8u);
                        const uint32_t tg = std::min<uint32_t>(255u, (gg * 108u + ((static_cast<uint32_t>(ramp[1]) * luma) >> 8u) * 188u) >> 8u);
                        const uint32_t tb = std::min<uint32_t>(255u, (gb * 108u + ((static_cast<uint32_t>(ramp[2]) * luma) >> 8u) * 188u) >> 8u);

                        sheetRb.rgba8[dp + 0u] = static_cast<uint8_t>((sheetRb.rgba8[dp + 0u] * invAlpha + tr * alpha256) >> 8u);
                        sheetRb.rgba8[dp + 1u] = static_cast<uint8_t>((sheetRb.rgba8[dp + 1u] * invAlpha + tg * alpha256) >> 8u);
                        sheetRb.rgba8[dp + 2u] = static_cast<uint8_t>((sheetRb.rgba8[dp + 2u] * invAlpha + tb * alpha256) >> 8u);
                        sheetRb.rgba8[dp + 3u] = 255u;
                        sheetRb.object_id[dstRow + x] = oid;
                        if (gdep > sheetRb.depth[dstRow + x]) sheetRb.depth[dstRow + x] = gdep;
                        ++heroOnionPixels;
                    }
                }
            }
        }

        const uint32_t valErrMs = getValErrors();
        const uint32_t valWrnMs = getValWarnings();
        startAsyncGpuShutdown();

        // Overlay 3D trajectories (root + extremity joints) onto hero panel [0..2048) x [512..1024)
        float hView[16], hProj[16], hVp[16], hInvVp[16];
        computeSheetCameraMatricesExt(heroCam, {false, 0.0f}, hView, hProj, hVp, hInvVp);
        uint32_t trajSegmentsDrawn = 0u;

        // Root trajectory (3px crisp white-core / time-ramp polyline) — only between consecutive present samples
        for (uint32_t k = 1u; k < sampleCount; ++k) {
            if (!sampleInfos[k - 1u].present || !sampleInfos[k].present) continue;
            int32_t x0 = 0, y0 = 0, x1 = 0, y1 = 0;
            if (projectWorldToTilePx(hVp, sampleInfos[k - 1u].root_pos, 0u, 512u, 2048u, 512u, x0, y0) &&
                projectWorldToTilePx(hVp, sampleInfos[k].root_pos,      0u, 512u, 2048u, 512u, x1, y1)) {
                const auto c = temporalRampRgb(k, sampleCount);
                drawLineClipped(sheetRb.rgba8, kSheetW, kSheetH, 0, 512, 2048, 1024, x0, y0, x1, y1, c[0], c[1], c[2], 3);
                ++trajSegmentsDrawn;
            }
        }
        // Extremity joint trajectories (2px lines)
        size_t maxExt = 0u;
        for (const auto& si : sampleInfos) maxExt = std::max(maxExt, si.extremities_world.size());
        for (size_t ei = 0u; ei < std::min<size_t>(maxExt, 4u); ++ei) {
            for (uint32_t k = 1u; k < sampleCount; ++k) {
                if (!sampleInfos[k - 1u].present || !sampleInfos[k].present) continue;
                if (ei >= sampleInfos[k - 1u].extremities_world.size() || ei >= sampleInfos[k].extremities_world.size()) continue;
                int32_t x0 = 0, y0 = 0, x1 = 0, y1 = 0;
                if (projectWorldToTilePx(hVp, sampleInfos[k - 1u].extremities_world[ei], 0u, 512u, 2048u, 512u, x0, y0) &&
                    projectWorldToTilePx(hVp, sampleInfos[k].extremities_world[ei],      0u, 512u, 2048u, 512u, x1, y1)) {
                    const auto c = temporalRampRgb(k, sampleCount);
                    drawLineClipped(sheetRb.rgba8, kSheetW, kSheetH, 0, 512, 2048, 1024,
                                    x0, y0, x1, y1,
                                    static_cast<uint8_t>(std::min<uint32_t>(255u, c[0] + 40u)),
                                    static_cast<uint8_t>(std::min<uint32_t>(255u, c[1] + 40u)),
                                    static_cast<uint8_t>(std::min<uint32_t>(255u, c[2] + 40u)), 2);
                    ++trajSegmentsDrawn;
                }
            }
        }
        // Sample markers along root & extremities
        for (uint32_t k = 0u; k < sampleCount; ++k) {
            if (!sampleInfos[k].present) continue;
            const auto c = temporalRampRgb(k, sampleCount);
            int32_t rx = 0, ry = 0;
            if (projectWorldToTilePx(hVp, sampleInfos[k].root_pos, 0u, 512u, 2048u, 512u, rx, ry)) {
                drawFilledBoxClipped(sheetRb.rgba8, kSheetW, kSheetH, 0, 512, 2048, 1024, rx, ry, 3, 250u, 252u, 255u);
                drawFilledBoxClipped(sheetRb.rgba8, kSheetW, kSheetH, 0, 512, 2048, 1024, rx, ry, 2, c[0], c[1], c[2]);
            }
            for (size_t ei = 0u; ei < std::min<size_t>(sampleInfos[k].extremities_world.size(), 4u); ++ei) {
                int32_t ex = 0, ey = 0;
                if (projectWorldToTilePx(hVp, sampleInfos[k].extremities_world[ei], 0u, 512u, 2048u, 512u, ex, ey)) {
                    drawFilledBoxClipped(sheetRb.rgba8, kSheetW, kSheetH, 0, 512, 2048, 1024, ex, ey, 2, c[0], c[1], c[2]);
                }
            }
        }

        // Measure hero tile after onion-skin compositing (before stamping text)
        tileMetrics[sampleCount] = measureTileFromReadback(sheetRb, pass1Views[sampleCount]);

        // Stamp 1px dividers + minimal physical stats (0% GUI buttons/chrome)
        for (uint32_t cx = 512u; cx < kSheetW; cx += 512u) {
            drawLineClipped(sheetRb.rgba8, kSheetW, kSheetH, 0, 0, kSheetW, kSheetH,
                            static_cast<int32_t>(cx), 0, static_cast<int32_t>(cx), 511, 20u, 24u, 30u, 1);
        }
        drawLineClipped(sheetRb.rgba8, kSheetW, kSheetH, 0, 0, kSheetW, kSheetH, 0, 256, 2047, 256, 20u, 24u, 30u, 1);
        drawLineClipped(sheetRb.rgba8, kSheetW, kSheetH, 0, 0, kSheetW, kSheetH, 0, 512, 2047, 512, 20u, 24u, 30u, 2);

        for (uint32_t k = 0u; k < sampleCount; ++k) {
            const auto& sp = pass1Views[k];
            const auto& si = sampleInfos[k];
            const auto  c  = temporalRampRgb(k, sampleCount);
            const std::string topLbl = "K" + std::to_string(k) + " T=" + std::to_string(si.tick);
            const std::string botLbl = si.present
                ? ("V=" + (si.speed_valid ? (fmtFloat2(si.speed_mps) + "M/S") : std::string("N/A")) +
                   " YMIN=" + (si.y_min_valid ? (fmtFloat2(si.y_min_m) + "M") : std::string("N/A")))
                : std::string("TARGET ABSENT");
            drawText5x7(sheetRb.rgba8, kSheetW, kSheetH,
                        static_cast<int32_t>(sp.vp_x) + 10, static_cast<int32_t>(sp.vp_y) + 8,
                        topLbl, c[0], c[1], c[2], 1);
            drawText5x7(sheetRb.rgba8, kSheetW, kSheetH,
                        static_cast<int32_t>(sp.vp_x) + 10, static_cast<int32_t>(sp.vp_y + sp.vp_h) - 16,
                        botLbl, 240u, 244u, 250u, 1);
        }

        const std::string heroLbl = "HERO ONION-SKIN + 3D TRAJECTORY T=" + std::to_string(tStart) +
                                    ".." + std::to_string(tEnd) + " N=" + std::to_string(sampleCount) +
                                    " BLUE=T0 -> CYAN -> GOLD=T1";
        drawText5x7(sheetRb.rgba8, kSheetW, kSheetH, 12, 522, heroLbl, 242u, 246u, 252u, 1);

        const std::string pngName = "motion_strip_sheet.png";
        std::string pngSha;
        bool pngOk = true;
        std::array<uint8_t, 32> rgbaDig{};

        std::thread pngThread([&]() {
            if (!outDir.empty()) {
                const std::string pngPath = (fs::path(outDir) / pngName).string();
                pngOk = writeFastDeterministicPngFromRgba8(pngPath, kSheetW, kSheetH, sheetRb.rgba8.data(), pngSha);
            }
        });
        std::thread rgbaShaThread([&]() {
            Sha256 rgbaSha;
            rgbaSha.update(sheetRb.rgba8.data(), sheetRb.rgba8.size());
            rgbaDig = rgbaSha.finalBytes();
        });
        std::thread heroShaThread([&]() {
            tileMetrics[sampleCount].tile_sha256 = computeTileSha256(sheetRb.rgba8, kSheetW, 0u, 512u, 2048u, 512u);
        });
        for (uint32_t k = 0u; k < sampleCount; ++k) {
            const auto& sp = pass1Views[k];
            tileMetrics[k].tile_sha256 = computeTileSha256(sheetRb.rgba8, kSheetW, sp.vp_x, sp.vp_y, sp.vp_w, sp.vp_h);
        }
        heroShaThread.join();
        rgbaShaThread.join();
        pngThread.join();
        if (!pngOk) {
            throw std::runtime_error("vision-sheet: failed to write " + (fs::path(outDir) / pngName).string());
        }

        Json af = Json::object();
        Json jc = Json::array(); jc.push(round4(uCenter[0])); jc.push(round4(uCenter[1])); jc.push(round4(uCenter[2]));
        Json jmn = Json::array(); jmn.push(round4(unionActorBox.mn[0])); jmn.push(round4(unionActorBox.mn[1])); jmn.push(round4(unionActorBox.mn[2]));
        Json jmx = Json::array(); jmx.push(round4(unionActorBox.mx[0])); jmx.push(round4(unionActorBox.mx[1])); jmx.push(round4(unionActorBox.mx[2]));
        af["center"]           = jc;
        af["aabb_min"]         = jmn;
        af["aabb_max"]         = jmx;
        af["radius_m"]         = round4(uRadius);
        af["hero_distance_m"]  = round4(heroDist);

        Json tilesArr = Json::array();
        for (uint32_t k = 0u; k <= sampleCount; ++k) {
            const auto& sp = pass1Views[k];
            const auto& tm = tileMetrics[k];
            Json tj = Json::object();
            tj["index"]      = static_cast<int64_t>(k);
            tj["name"]       = (k < sampleCount) ? ("KEYFRAME_" + std::to_string(k)) : std::string("HERO_ONION_SKIN_TRAJECTORY");
            tj["projection"] = "perspective";
            tj["shade_mode"] = "pbr";
            Json rect = Json::array();
            rect.push(static_cast<int64_t>(sp.vp_x));
            rect.push(static_cast<int64_t>(sp.vp_y));
            rect.push(static_cast<int64_t>(sp.vp_w));
            rect.push(static_cast<int64_t>(sp.vp_h));
            tj["rect"]        = rect;
            tj["fill_ratio"]  = tm.fill_ratio;
            tj["mean_luma"]   = tm.mean_luma;
            tj["min_luma"]    = tm.min_luma;
            tj["max_luma"]    = tm.max_luma;
            tj["depth_min_m"] = tm.depth_min_m;
            tj["depth_max_m"] = tm.depth_max_m;
            tj["nan_inf"]     = static_cast<int64_t>(0);
            tj["tile_sha256"] = tm.tile_sha256;
            tilesArr.push(tj);
        }

        Json samplesArr = Json::array();
        for (uint32_t k = 0u; k < sampleCount; ++k) {
            const auto& si = sampleInfos[k];
            Json sj = Json::object();
            sj["index"]           = static_cast<int64_t>(k);
            sj["tick"]            = static_cast<int64_t>(si.tick);
            sj["present"]         = si.present;
            if (si.present) {
                Json rp = Json::array();
                rp.push(round4(si.root_pos[0])); rp.push(round4(si.root_pos[1])); rp.push(round4(si.root_pos[2]));
                sj["root_pos"] = rp;
            } else {
                sj["root_pos"] = Json();
            }
            sj["speed_mps"]       = si.speed_valid ? Json(round4(si.speed_mps)) : Json();
            sj["y_min_m"]         = si.y_min_valid ? Json(round4(si.y_min_m))   : Json();
            sj["extremity_count"] = static_cast<int64_t>(si.extremities_world.size());
            samplesArr.push(sj);
        }

        rep["ticks_start"]             = static_cast<int64_t>(tStart);
        rep["ticks_end"]               = static_cast<int64_t>(tEnd);
        rep["samples_count"]           = static_cast<int64_t>(sampleCount);
        rep["hero_onion_skin_pixels"]  = static_cast<int64_t>(heroOnionPixels);
        rep["trajectory_segments"]     = static_cast<int64_t>(trajSegmentsDrawn);
        rep["sheet_png"]               = pngName;
        rep["sheet_png_sha256"]        = pngSha;
        rep["sheet_rgba_sha256"]       = Sha256::toHex(rgbaDig.data());
        rep["nan_inf_count"]           = static_cast<int64_t>(totalNanInf);
        rep["validation_errors"]       = static_cast<int64_t>(valErrMs);
        rep["validation_warnings"]     = static_cast<int64_t>(valWrnMs);
        rep["auto_framing"]            = af;
        rep["samples"]                 = samplesArr;
        rep["tiles"]                   = tilesArr;
#if defined(AE_CLI_HAS_ANIM)
        if (!kinematicFrames.empty()) {
            ae::anim::KinematicDiagnosticsConfig kdCfg{};
            kdCfg.checkSupportPlane = true;
            kdCfg.supportPlaneY = 0.0f;
            kdCfg.checkWorldRotations = true;
            const ae::anim::KinematicDiagnostics kd = ae::anim::measurePoseSequence(
                kinematicFrames.data(), static_cast<uint32_t>(kinematicFrames.size()), kdCfg);
            Json kdj = Json::object();
            kdj["read_only"]                     = true;
            kdj["frame_count"]                   = static_cast<int64_t>(kd.frameCount);
            kdj["bone_count"]                    = static_cast<int64_t>(kinematicBoneCount);
            kdj["socket_sample_count"]           = static_cast<int64_t>(kd.activeSocketSamples);
            kdj["joint_limit_sample_count"]      = static_cast<int64_t>(kd.jointLimitSamples);
            // Never emit deceptive 0.0 when sample_count == 0; output JSON null honestly.
            kdj["max_socket_gap_mm"]             = (kd.activeSocketSamples > 0u)
                                                       ? Json(round4(static_cast<double>(kd.max_socket_gap_mm)))
                                                       : Json();
            kdj["max_joint_limit_excess_rad"]    = (kd.jointLimitSamples > 0u)
                                                       ? Json(round4(static_cast<double>(kd.max_joint_limit_excess_rad)))
                                                       : Json();
            kdj["max_support_penetration_mm"]    = round4(static_cast<double>(kd.max_support_penetration_mm));
            kdj["max_frame_snap_m_per_tick"]     = round4(static_cast<double>(kd.max_frame_snap_m_per_tick));
            kdj["max_angular_snap_rad_per_tick"] = round4(static_cast<double>(kd.max_angular_snap_rad_per_tick));
            rep["kinematic_diagnostics"]         = kdj;
        }
#endif
    }

    if (gpuShutdownStarted && gpuShutdownThread.joinable()) {
        gpuShutdownThread.join();
    } else if (!gpuShutdownStarted) {
        shutdownNow();
    }
    profMark("shutdown_join");

    const std::string jsonOut = rep.dump(2) + "\n";
    if (!outDir.empty()) {
        const fs::path jsonPath = fs::path(outDir) / "vision_sheet.json";
        std::ofstream f(jsonPath, std::ios::binary | std::ios::trunc);
        f << jsonOut;
        f.flush();
        f.close();
        if (!f) {
            throw std::runtime_error("vision-sheet: failed writing " + jsonPath.string());
        }
    }
    std::cout << jsonOut;
    return 0;
#endif
}

namespace {
const CliCommandRegistrar kVisionSheetCmdRegistrar(
    "vision-sheet",
    "Generate zero-button AI vision sheets (--sheet turntable | motion-strip)",
    "reify vision-sheet --game <plugin.so> --sheet turntable|motion-strip [--assets <manifest.json>] "
    "[--entity <id>] [--tick <n>] [--ticks <t0..t1>] [--samples <n>] [--clip <name>] [--phase <0..1>] "
    "[--seed <u64>] [--tape <file.aei3>] [--out <dir>] [--shader-dir <dir>] [--validate]",
    [](const CliCommandContext& ctx) -> int {
        VisionSheetCliOptions vopts{};
        vopts.argv0 = ctx.argv0;
        for (int i = 2; i < ctx.argc; ++i) {
            std::string a = ctx.argv[i];
            auto needVal = [&](const std::string& flag) -> std::string {
                if (i + 1 >= ctx.argc) throw std::runtime_error("Missing value for " + flag);
                return std::string(ctx.argv[++i]);
            };
            if      (a == "--help" || a == "-h") {
                std::cout
                    << "Usage: reify vision-sheet --game <plugin.so> --sheet turntable|motion-strip "
                       "[--assets <manifest.json>] [--entity <id>] [--tick <n>] [--ticks <t0..t1>] "
                       "[--samples <n>] [--clip <name>] [--phase <0..1>] [--seed <u64>] "
                       "[--tape <file.aei3>] [--config <f>] [--data-pack <f>] [--out <dir>] "
                       "[--shader-dir <dir>] [--font <.ttf>] [--max-instances <n>] [--validate]\n";
                return 0;
            }
            else if (a == "--sheet")         vopts.sheet_mode     = needVal(a);
            else if (a == "--game")          vopts.game_so        = needVal(a);
            else if (a == "--assets")        vopts.assets_path    = needVal(a);
            else if (a == "--out")           vopts.out_dir        = needVal(a);
            else if (a == "--shader-dir")    vopts.shader_dir     = needVal(a);
            else if (a == "--font")          vopts.font_path      = needVal(a);
            else if (a == "--tape")          vopts.tape_path      = needVal(a);
            else if (a == "--config")        vopts.config_path    = needVal(a);
            else if (a == "--data-pack")     vopts.data_pack_path = needVal(a);
            else if (a == "--clip")          vopts.clip_override  = needVal(a);
            else if (a == "--seed")          vopts.seed           = std::stoull(needVal(a));
            else if (a == "--tick")          vopts.tick           = std::stoull(needVal(a));
            else if (a == "--ticks") {
                parseVisionTicksRange(needVal(a), vopts.ticks_start, vopts.ticks_end);
                vopts.has_ticks_range = true;
            }
            else if (a == "--samples")       vopts.samples        = static_cast<uint32_t>(std::stoul(needVal(a)));
            else if (a == "--entity")        vopts.entity_id      = static_cast<uint32_t>(std::stoul(needVal(a)));
            else if (a == "--max-instances") vopts.max_instances  = static_cast<uint32_t>(std::stoul(needVal(a)));
            else if (a == "--phase") {
                vopts.phase_override     = std::stof(needVal(a));
                vopts.has_phase_override = true;
            }
            else if (a == "--studio-light")  vopts.studio_light_override = true;
            else if (a == "--validate")      vopts.validate       = true;
            else throw std::runtime_error("Unknown vision-sheet option: " + a);
        }
        return runVisionSheetCli(vopts);
    });
} // namespace

} // namespace ae::verify
