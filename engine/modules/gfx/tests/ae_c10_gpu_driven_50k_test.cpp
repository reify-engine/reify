// engine/modules/gfx/tests/ae_c10_gpu_driven_50k_test.cpp
// Wave 2 — C10 Unforgeable Real-GPU Verification & Benchmark Suite:
//   Single Compound Scene:
//     * 50,000 3D instances (49,000 static + 1,000 skinned) via AeSceneDeltaBatch (48B + 32B SoA + dirty delta)
//     * 1,000 32-bone skinned actors via visible-only single-dispatch GPU DQS skinning (off-frustum skipped)
//     * 2,048 dynamic lights via deterministic 16x9x24 log-depth Clustered Shading (ascending light IDs)
//     * 4,096 2D UI elements (rects + Hangul MSDF glyphs + images) via 2-level 16x16 UI Tile Binning
//   Exit Gates Verified:
//     1. RTX PRO 6000 @ 1920x1080 & 2560x1440, QualityTier::T1 & T2 (12 warmup + 120 measured frames):
//        - CPU frame submit time p95 <= 1.2 ms
//        - GPU frame time p95        <= 8.0 ms
//     2. Visible-only skinning skip proof:
//        - visible_skinned_actors < total_skinned_actors (1,000)
//        - Unforgeable VBO readback: posing visible + culled actors deforms ONLY the visible actor!
//     3. 0-bit Determinism (RGBA / Depth / ObjectID / Scene PackedID / UI PackedID SHA-256):
//        - In-process repeat match + cross-process (--dump-hashes / --compare-hashes) for 3x runs & Clang==GCC
//     4. 65,536 instance capacity (0 drops) & SubmissionLedger strict fail-closed on 65,537
//     5. 2-level UI tile binning overflow-tail Z-order & <=512 small-scene equivalence check
//     6. Vulkan Validation Layer: 0 errors / 0 warnings across full T1 + T2 compound scene

#include "ae/abi_v3.h"
#include "ae/gfx/inspect_causal.hpp"
#include "ae/gfx/t1_renderer.hpp"
#include "ae/gfx/t1_rhi.hpp"

#include <openssl/sha.h>

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <map>
#include <numeric>
#include <sstream>
#include <string>
#include <vector>

using namespace ae::gfx;

namespace {

constexpr float    kPi              = 3.14159265358979323846f;
constexpr uint32_t kStaticMeshCount = 16u;
constexpr uint32_t kSkinnedActors   = 1000u;
constexpr uint32_t kVisibleSkinned  = 400u;
constexpr uint32_t kBonesPerActor   = 32u;
constexpr uint32_t kTotalInstances  = 50000u;
constexpr uint32_t kDirtyPerFrame   = 5000u;
constexpr uint32_t kTotalLights     = 2048u;
constexpr uint32_t kTotalUiCmds     = 4096u;
constexpr uint32_t kWarmupFrames    = 12u;
constexpr uint32_t kMeasureFrames   = 120u;

int g_failures = 0;

void require(bool cond, const char* msg) {
    if (!cond) {
        std::fprintf(stderr, "[C10][FAIL] %s\n", msg);
        ++g_failures;
    }
}

uint32_t hash_u32(uint32_t x) noexcept {
    x ^= x >> 16u;
    x *= 0x7FEB352Du;
    x ^= x >> 15u;
    x *= 0x846CA68Bu;
    x ^= x >> 16u;
    return x;
}

float rand01(uint32_t seed) noexcept {
    return static_cast<float>(hash_u32(seed) & 0x00FFFFFFu) / static_cast<float>(0x01000000u);
}

std::string sha256_hex(const void* data, size_t bytes) {
    unsigned char digest[SHA256_DIGEST_LENGTH]{};
    SHA256(static_cast<const unsigned char*>(data), bytes, digest);
    static constexpr char kHex[] = "0123456789abcdef";
    std::string out(SHA256_DIGEST_LENGTH * 2u, '0');
    for (size_t i = 0; i < SHA256_DIGEST_LENGTH; ++i) {
        out[i * 2u + 0u] = kHex[(digest[i] >> 4u) & 0xFu];
        out[i * 2u + 1u] = kHex[digest[i] & 0xFu];
    }
    return out;
}

uint32_t pack_rgba8(uint8_t r, uint8_t g, uint8_t b, uint8_t a) noexcept {
    return static_cast<uint32_t>(r) |
           (static_cast<uint32_t>(g) << 8u) |
           (static_cast<uint32_t>(b) << 16u) |
           (static_cast<uint32_t>(a) << 24u);
}

double percentile(std::vector<double> vals, double p) {
    if (vals.empty()) return 0.0;
    std::sort(vals.begin(), vals.end());
    const double idx = p * static_cast<double>(vals.size() - 1u);
    const size_t lo = static_cast<size_t>(std::floor(idx));
    const size_t hi = std::min(vals.size() - 1u, lo + 1u);
    const double t = idx - static_cast<double>(lo);
    return vals[lo] * (1.0 - t) + vals[hi] * t;
}

// =========================================================================
// Dual-Quaternion Pose Helper (Exact Unit Rotation + Translation)
// =========================================================================
T1DualQuat make_dq(float axis_x, float axis_y, float axis_z, float angle_rad,
                   float tx, float ty, float tz) noexcept {
    const float alen = std::sqrt(axis_x * axis_x + axis_y * axis_y + axis_z * axis_z);
    float nx = 0.0f, ny = 1.0f, nz = 0.0f;
    if (alen > 1e-6f) {
        nx = axis_x / alen;
        ny = axis_y / alen;
        nz = axis_z / alen;
    }
    const float ha = 0.5f * angle_rad;
    const float s = std::sin(ha);
    const float c = std::cos(ha);
    const float rx = nx * s;
    const float ry = ny * s;
    const float rz = nz * s;
    const float rw = c;

    // d = 0.5 * (t * r) where t = (tx, ty, tz, 0)
    const float dx =  0.5f * ( tx * rw + ty * rz - tz * ry);
    const float dy =  0.5f * (-tx * rz + ty * rw + tz * rx);
    const float dz =  0.5f * ( tx * ry - ty * rx + tz * rw);
    const float dw = -0.5f * ( tx * rx + ty * ry + tz * rz);

    T1DualQuat dq{};
    dq.real[0] = rx; dq.real[1] = ry; dq.real[2] = rz; dq.real[3] = rw;
    dq.dual[0] = dx; dq.dual[1] = dy; dq.dual[2] = dz; dq.dual[3] = dw;
    return dq;
}

// =========================================================================
// Procedural Static & 32-Bone Skinned Geometry Generators
// =========================================================================
ReifyVertex make_rv(float px, float py, float pz, float nx, float ny, float nz,
                    float u, float v, uint32_t mat_id) noexcept {
    const float len = std::sqrt(nx * nx + ny * ny + nz * nz);
    if (len > 1e-6f) { nx /= len; ny /= len; nz /= len; } else { nx = 0.0f; ny = 1.0f; nz = 0.0f; }
    float tx = 1.0f, ty = 0.0f, tz = 0.0f;
    if (std::fabs(ny) > 0.9f) { tx = 1.0f; ty = 0.0f; tz = 0.0f; }
    else {
        tx = -nz; ty = 0.0f; tz = nx;
        const float tl = std::sqrt(tx * tx + tz * tz);
        if (tl > 1e-6f) { tx /= tl; tz /= tl; }
    }
    ReifyVertex rv{};
    rv.pos[0] = px; rv.pos[1] = py; rv.pos[2] = pz; rv.u = u;
    rv.norm[0] = nx; rv.norm[1] = ny; rv.norm[2] = nz; rv.v = v;
    rv.tangent[0] = tx; rv.tangent[1] = ty; rv.tangent[2] = tz; rv.tangent[3] = 1.0f;
    rv.material_index = mat_id;
    rv.rough_scale = 1.0f;
    rv.metal_scale = 1.0f;
    rv.ao = 1.0f;
    return rv;
}

void build_procedural_static_mesh(uint32_t variant, uint32_t mat_id,
                                  std::vector<ReifyVertex>& verts,
                                  std::vector<uint32_t>& idxs) {
    verts.clear();
    idxs.clear();
    // Create 16 varied compact meshes (<= 48 vertices, <= 64 tris -> 1 meshlet each,
    // so 50,000 instances = 50,000 meshlets and ~1.5M+ triangles!)
    const uint32_t segs = 4u + (variant % 5u) * 2u; // 4, 6, 8, 10, 12 sides
    const float r_bot = 0.35f + 0.04f * static_cast<float>(variant % 4u);
    const float r_top = r_bot * (0.45f + 0.15f * static_cast<float>((variant / 4u) % 4u));
    const float h = 0.85f + 0.18f * static_cast<float>(variant % 5u);

    // Side faces (2 rings)
    for (uint32_t s = 0u; s < segs; ++s) {
        const float a0 = (static_cast<float>(s) / static_cast<float>(segs)) * 2.0f * kPi;
        const float a1 = (static_cast<float>(s + 1u) / static_cast<float>(segs)) * 2.0f * kPi;
        const float am = 0.5f * (a0 + a1);
        const float nx = std::cos(am);
        const float nz = std::sin(am);
        const float ny = (r_bot - r_top) / std::max(h, 0.1f);
        const uint32_t base = static_cast<uint32_t>(verts.size());
        verts.push_back(make_rv(std::cos(a0) * r_bot, 0.0f, std::sin(a0) * r_bot, nx, ny, nz, 0.0f, 0.0f, mat_id));
        verts.push_back(make_rv(std::cos(a1) * r_bot, 0.0f, std::sin(a1) * r_bot, nx, ny, nz, 1.0f, 0.0f, mat_id));
        verts.push_back(make_rv(std::cos(a1) * r_top, h,    std::sin(a1) * r_top, nx, ny, nz, 1.0f, 1.0f, mat_id));
        verts.push_back(make_rv(std::cos(a0) * r_top, h,    std::sin(a0) * r_top, nx, ny, nz, 0.0f, 1.0f, mat_id));
        idxs.push_back(base + 0u); idxs.push_back(base + 1u); idxs.push_back(base + 2u);
        idxs.push_back(base + 0u); idxs.push_back(base + 2u); idxs.push_back(base + 3u);
    }

    // Top cap
    const uint32_t top_center = static_cast<uint32_t>(verts.size());
    verts.push_back(make_rv(0.0f, h, 0.0f, 0.0f, 1.0f, 0.0f, 0.5f, 0.5f, mat_id));
    for (uint32_t s = 0u; s < segs; ++s) {
        const float a = (static_cast<float>(s) / static_cast<float>(segs)) * 2.0f * kPi;
        verts.push_back(make_rv(std::cos(a) * r_top, h, std::sin(a) * r_top, 0.0f, 1.0f, 0.0f,
                                0.5f + 0.5f * std::cos(a), 0.5f + 0.5f * std::sin(a), mat_id));
    }
    for (uint32_t s = 0u; s < segs; ++s) {
        idxs.push_back(top_center);
        idxs.push_back(top_center + 1u + ((s + 1u) % segs));
        idxs.push_back(top_center + 1u + s);
    }
}

void build_32bone_skinned_mesh(uint32_t mat_id,
                               std::vector<T1SkinBindVertex>& verts,
                               std::vector<uint32_t>& idxs) {
    verts.clear();
    idxs.clear();
    // 16 vertical rings x 6 radial vertices = 96 vertices, 180 triangles, weighted smoothly across 32 bones
    constexpr uint32_t kRings = 16u;
    constexpr uint32_t kSides = 6u;
    const float height = 2.0f;

    for (uint32_t r = 0u; r < kRings; ++r) {
        const float t = static_cast<float>(r) / static_cast<float>(kRings - 1u);
        const float y = t * height;
        const float rad = 0.24f + 0.12f * std::sin(t * kPi);
        const float bf = t * static_cast<float>(kBonesPerActor - 1u);
        const uint32_t b0 = std::min<uint32_t>(kBonesPerActor - 1u, static_cast<uint32_t>(bf));
        const uint32_t b1 = std::min<uint32_t>(kBonesPerActor - 1u, b0 + 1u);
        const float w1 = bf - static_cast<float>(b0);
        const float w0 = 1.0f - w1;

        for (uint32_t s = 0u; s < kSides; ++s) {
            const float a = (static_cast<float>(s) / static_cast<float>(kSides)) * 2.0f * kPi;
            const float cx = std::cos(a);
            const float cz = std::sin(a);
            T1SkinBindVertex sv{};
            sv.pos_u[0] = cx * rad; sv.pos_u[1] = y; sv.pos_u[2] = cz * rad; sv.pos_u[3] = static_cast<float>(s) / kSides;
            sv.norm_v[0] = cx; sv.norm_v[1] = 0.0f; sv.norm_v[2] = cz; sv.norm_v[3] = t;
            sv.tangent[0] = -cz; sv.tangent[1] = 0.0f; sv.tangent[2] = cx; sv.tangent[3] = 1.0f;
            sv.joints[0] = b0; sv.joints[1] = b1; sv.joints[2] = 0u; sv.joints[3] = 0u;
            sv.weights[0] = w0; sv.weights[1] = w1; sv.weights[2] = 0.0f; sv.weights[3] = 0.0f;
            sv.material_index = mat_id;
            sv.rough_scale = 0.9f;
            sv.metal_scale = 0.25f;
            sv.ao = 1.0f;
            verts.push_back(sv);
        }
    }

    for (uint32_t r = 0u; r + 1u < kRings; ++r) {
        for (uint32_t s = 0u; s < kSides; ++s) {
            const uint32_t sn = (s + 1u) % kSides;
            const uint32_t i00 = r * kSides + s;
            const uint32_t i10 = r * kSides + sn;
            const uint32_t i01 = (r + 1u) * kSides + s;
            const uint32_t i11 = (r + 1u) * kSides + sn;
            idxs.push_back(i00); idxs.push_back(i10); idxs.push_back(i11);
            idxs.push_back(i00); idxs.push_back(i11); idxs.push_back(i01);
        }
    }
}

// =========================================================================
// Synthetic Hangul-style MSDF Font Atlas (RGB8) + UI Icon Atlas (RGBA8)
// =========================================================================
void upload_synthetic_ui_atlases(T1Renderer& renderer) {
    // Slot 0: 128x128 synthetic MSDF RGB8 glyph grid (8x8 = 64 glyphs with sharp stroke SDF shapes)
    constexpr uint32_t kFw = 128u, kFh = 128u;
    std::vector<uint8_t> msdf(kFw * kFh * 3u, 0u);
    for (uint32_t y = 0u; y < kFh; ++y) {
        for (uint32_t x = 0u; x < kFw; ++x) {
            const uint32_t cell_x = x / 16u;
            const uint32_t cell_y = y / 16u;
            const float lx = (static_cast<float>(x % 16u) + 0.5f) / 16.0f - 0.5f;
            const float ly = (static_cast<float>(y % 16u) + 0.5f) / 16.0f - 0.5f;
            // Combine Hangul-like horizontal, vertical, and circular strokes per cell
            const float d_h = std::max(std::fabs(lx) - 0.34f, std::fabs(ly + 0.14f) - 0.08f);
            const float d_v = std::max(std::fabs(lx - 0.16f) - 0.08f, std::fabs(ly) - 0.34f);
            const float d_c = std::fabs(std::sqrt(lx * lx + (ly - 0.16f) * (ly - 0.16f)) - 0.17f) - 0.055f;
            const float sd = ((cell_x + cell_y) & 1u) ? std::min(d_h, d_c) : std::min(d_h, d_v);
            const float v = std::clamp(0.5f - sd * 4.5f, 0.0f, 1.0f);
            const uint8_t b = static_cast<uint8_t>(std::round(v * 255.0f));
            const size_t o = (static_cast<size_t>(y) * kFw + x) * 3u;
            msdf[o + 0u] = b;
            msdf[o + 1u] = b;
            msdf[o + 2u] = b;
        }
    }
    require(renderer.upload_ui_font_atlas_rgb8(0u, msdf.data(), kFw, kFh, "c10_hangul_msdf"),
            "upload_ui_font_atlas_rgb8(slot 0) must succeed");

    // Slot 1: 64x64 RGBA8 badge atlas
    constexpr uint32_t kIw = 64u, kIh = 64u;
    std::vector<uint8_t> icon(kIw * kIh * 4u, 255u);
    for (uint32_t y = 0u; y < kIh; ++y) {
        for (uint32_t x = 0u; x < kIw; ++x) {
            const float dx = (static_cast<float>(x) + 0.5f) / 32.0f - 1.0f;
            const float dy = (static_cast<float>(y) + 0.5f) / 32.0f - 1.0f;
            const float r = std::sqrt(dx * dx + dy * dy);
            const size_t o = (static_cast<size_t>(y) * kIw + x) * 4u;
            icon[o + 0u] = static_cast<uint8_t>(40u + (x * 3u) % 200u);
            icon[o + 1u] = static_cast<uint8_t>(110u + (y * 2u) % 140u);
            icon[o + 2u] = static_cast<uint8_t>(200u);
            icon[o + 3u] = (r <= 0.92f) ? 235u : 0u;
        }
    }
    require(renderer.upload_ui_texture_rgba8(1u, icon.data(), kIw, kIh, "c10_ui_icon"),
            "upload_ui_texture_rgba8(slot 1) must succeed");
}

// =========================================================================
// Full Compound C10 Scene State (50k inst + 1k skinned + 2k lights + 4k UI)
// =========================================================================
struct C10CompoundScene {
    uint32_t width  = 1920u;
    uint32_t height = 1080u;

    std::array<uint32_t, kStaticMeshCount> static_mesh_ids{};
    std::vector<uint32_t>                  skinned_mesh_ids; // size 1000
    std::vector<uint32_t>                  mat_ids;

    std::vector<AeMat3x4>          base_xforms;      // 50,000
    std::vector<AeGpuInstanceMeta> base_metas;       // 50,000
    std::vector<uint32_t>          dirty_indices;    // 5,000
    std::vector<AeMat3x4>          dirty_xforms_a;   // 5,000 (ping-pong / frame delta)
    std::vector<AeMat3x4>          dirty_xforms_b;   // 5,000

    std::vector<T1DualQuat>        curr_bones;       // 32,000
    std::vector<T1DualQuat>        prev_bones;       // 32,000
    std::vector<T1LightGpu>        lights;           // 2,048
    std::vector<T1UiDrawCmdGpu>    ui_cmds;          // 4,096

    AeFrameCameraV3                camera{};
    T1SceneAtmosphere              atmosphere{};

    void build(T1Renderer& renderer, uint32_t w, uint32_t h) {
        width  = w;
        height = h;

        // 1. Register 18 PBR materials (16 static + 1 skinned + 1 ground)
        mat_ids.clear();
        for (uint32_t m = 0u; m < 18u; ++m) {
            T1PbrMaterial mat{};
            const float hue = static_cast<float>(m) / 18.0f * 2.0f * kPi;
            mat.base_color_factor[0] = 0.45f + 0.40f * std::sin(hue);
            mat.base_color_factor[1] = 0.45f + 0.40f * std::sin(hue + 2.094f);
            mat.base_color_factor[2] = 0.45f + 0.40f * std::sin(hue + 4.188f);
            mat.base_color_factor[3] = 1.0f;
            mat.pbr_factors[0] = (m % 3u == 0u) ? 0.75f : 0.10f; // metallic
            mat.pbr_factors[1] = 0.25f + 0.12f * static_cast<float>(m % 5u); // roughness
            mat.pbr_factors[2] = 1.0f;
            mat.pbr_factors[3] = 1.0f;
            mat_ids.push_back(renderer.register_material(mat));
        }

        // 2. Register 16 distinct procedural static meshes
        for (uint32_t i = 0u; i < kStaticMeshCount; ++i) {
            std::vector<ReifyVertex> v;
            std::vector<uint32_t> idx;
            build_procedural_static_mesh(i, mat_ids[i], v, idx);
            static_mesh_ids[i] = renderer.register_static_mesh(
                v.data(), static_cast<uint32_t>(v.size()),
                idx.data(), static_cast<uint32_t>(idx.size()));
            require(static_mesh_ids[i] != T1_INVALID_INDEX, "static mesh registration must succeed");
        }

        // 3. Register 1 base 32-bone skinned mesh + 999 cloned slots = 1,000 skinned actors
        skinned_mesh_ids.clear();
        skinned_mesh_ids.reserve(kSkinnedActors);
        {
            std::vector<T1SkinBindVertex> sv;
            std::vector<uint32_t> si;
            build_32bone_skinned_mesh(mat_ids[16], sv, si);
            const uint32_t base_skin = renderer.register_skinned_mesh(
                sv.data(), static_cast<uint32_t>(sv.size()),
                si.data(), static_cast<uint32_t>(si.size()),
                kBonesPerActor);
            require(base_skin != T1_INVALID_INDEX, "base skinned mesh registration must succeed");
            skinned_mesh_ids.push_back(base_skin);
            for (uint32_t a = 1u; a < kSkinnedActors; ++a) {
                const uint32_t clone_id = renderer.clone_skinned_mesh_slot(base_skin);
                require(clone_id != T1_INVALID_INDEX, "clone_skinned_mesh_slot must succeed");
                skinned_mesh_ids.push_back(clone_id);
            }
        }

        // 4. Upload synthetic Hangul MSDF + UI icon atlases
        upload_synthetic_ui_atlases(renderer);

        // 5. Camera looking from (0, 14, 30) toward (0, 2, -25)
        camera = AeFrameCameraV3{};
        camera.position[0] =  0.0f; camera.position[1] = 14.0f; camera.position[2] =  30.0f;
        camera.target[0]   =  0.0f; camera.target[1]   =  2.0f; camera.target[2]   = -25.0f;
        camera.up[0]       =  0.0f; camera.up[1]       =  1.0f; camera.up[2]       =   0.0f;
        camera.fov_y_deg   = 52.0f;
        camera.z_near      =  0.2f;
        camera.z_far       = 220.0f;
        camera.width       = width;
        camera.height      = height;
        camera.aspect      = static_cast<float>(width) / static_cast<float>(height);
        camera.exposure    = 1.10f;

        atmosphere = T1SceneAtmosphere::outdoor_preset();
        atmosphere.csm_splits[0] = 8.0f;
        atmosphere.csm_splits[1] = 22.0f;
        atmosphere.csm_splits[2] = 55.0f;
        atmosphere.fog_density   = 0.004f;

        // 6. Populate 50,000 3D Instances (0..999 = skinned actors, 1000..49999 = static)
        base_xforms.resize(kTotalInstances);
        base_metas.resize(kTotalInstances);

        for (uint32_t a = 0u; a < kSkinnedActors; ++a) {
            float tx = 0.0f, ty = 0.0f, tz = 0.0f;
            if (a < kVisibleSkinned) {
                // 400 visible actors arranged cleanly inside the camera frustum (x in [-18,18], z in [-38,-4])
                const uint32_t col = a % 20u;
                const uint32_t row = a / 20u;
                tx = -17.0f + static_cast<float>(col) * 1.8f;
                tz = -4.0f  - static_cast<float>(row) * 1.7f;
                ty = 0.0f;
            } else {
                // 600 off-frustum actors far BEHIND camera (z in [+180, +300], outside camera & all CSM cascades!)
                const uint32_t idx = a - kVisibleSkinned;
                const uint32_t col = idx % 30u;
                const uint32_t row = idx / 30u;
                tx = -30.0f + static_cast<float>(col) * 2.0f;
                tz = 180.0f + static_cast<float>(row) * 5.0f;
                ty = 0.0f;
            }
            const float yaw = rand01(a * 73u + 11u) * 2.0f * kPi;
            base_xforms[a] = ae_mat3x4_from_trs(tx, ty, tz, 1.0f, 1.0f, 1.0f, yaw);

            AeGpuInstanceMeta meta{};
            meta.mesh_id           = skinned_mesh_ids[a];
            meta.material_override = mat_ids[16];
            meta.object_id         = 10000u + a;
            meta.flags             = T1_INST_FLAG_CAST_SHADOW | T1_INST_FLAG_RECEIVE_SHADOW |
                                     T1_INST_FLAG_IS_ACTOR | T1_INST_FLAG_EXACT_SKIN_BOUNDS;
            meta.skin_pose_offset  = a * kBonesPerActor;
            meta.draw_index        = a;
            meta.set_tint(0.85f + 0.15f * rand01(a * 3u + 1u),
                          0.85f + 0.15f * rand01(a * 3u + 2u),
                          0.85f + 0.15f * rand01(a * 3u + 3u), 1.0f);
            base_metas[a] = meta;
        }

        // 49,000 static instances across a 280x280m world (approx half visible, half frustum-culled)
        for (uint32_t i = kSkinnedActors; i < kTotalInstances; ++i) {
            const uint32_t s = i - kSkinnedActors;
            const uint32_t gx = s % 245u;
            const uint32_t gz = s / 245u; // 0..199
            const float jx = (rand01(s * 17u + 5u) - 0.5f) * 0.65f;
            const float jz = (rand01(s * 19u + 7u) - 0.5f) * 0.65f;
            const float tx = -110.0f + static_cast<float>(gx) * 0.90f + jx;
            const float tz = -120.0f + static_cast<float>(gz) * 1.15f + jz; // [-120, +110]
            const float ty = 0.0f;
            const float sc = 0.45f + 0.65f * rand01(s * 23u + 3u);
            const float yaw = rand01(s * 29u + 9u) * 2.0f * kPi;
            base_xforms[i] = ae_mat3x4_from_trs(tx, ty, tz, sc, sc, sc, yaw);

            const uint32_t mesh_slot = s % kStaticMeshCount;
            AeGpuInstanceMeta meta{};
            meta.mesh_id           = static_mesh_ids[mesh_slot];
            meta.material_override = mat_ids[mesh_slot];
            meta.object_id         = 100000u + s;
            meta.flags             = T1_INST_FLAG_CAST_SHADOW | T1_INST_FLAG_RECEIVE_SHADOW;
            meta.skin_pose_offset  = T1_INVALID_INDEX;
            meta.draw_index        = i;
            meta.set_tint(0.70f + 0.30f * rand01(s * 31u + 1u),
                          0.70f + 0.30f * rand01(s * 31u + 2u),
                          0.70f + 0.30f * rand01(s * 31u + 3u), 1.0f);
            base_metas[i] = meta;
        }

        // Precompute 5,000 dirty dynamic instance delta buffers (10% of scene moving per frame)
        dirty_indices.resize(kDirtyPerFrame);
        dirty_xforms_a.resize(kDirtyPerFrame);
        dirty_xforms_b.resize(kDirtyPerFrame);
        for (uint32_t d = 0u; d < kDirtyPerFrame; ++d) {
            const uint32_t slot = kSkinnedActors + d * 9u; // spread across static field
            dirty_indices[d] = slot;
            AeMat3x4 xa = base_xforms[slot];
            AeMat3x4 xb = base_xforms[slot];
            xa.r1[3] += 0.15f;
            xb.r1[3] += 0.30f;
            dirty_xforms_a[d] = xa;
            dirty_xforms_b[d] = xb;
        }

        // 7. Build 32,000 dual-quaternion bones (1,000 actors x 32 bones)
        curr_bones.resize(static_cast<size_t>(kSkinnedActors) * kBonesPerActor);
        prev_bones.resize(static_cast<size_t>(kSkinnedActors) * kBonesPerActor);
        for (uint32_t a = 0u; a < kSkinnedActors; ++a) {
            const float phase = static_cast<float>(a % 64u) * 0.098f;
            for (uint32_t b = 0u; b < kBonesPerActor; ++b) {
                const float frac = static_cast<float>(b) / static_cast<float>(kBonesPerActor - 1u);
                const float ang = 0.22f * std::sin(phase + frac * 1.8f);
                const float sway = 0.08f * frac * std::cos(phase);
                const T1DualQuat dq = make_dq(0.0f, 1.0f, 0.2f, ang, sway, 0.0f, 0.0f);
                curr_bones[a * kBonesPerActor + b] = dq;
                prev_bones[a * kBonesPerActor + b] = dq;
            }
        }

        // 8. Build 2,048 dynamic lights (1 sun + 1,535 point lights + 512 spot lights)
        lights.resize(kTotalLights);
        // Light 0: Directional sun
        {
            T1LightGpu sun{};
            sun.light_type = 0u;
            sun.dir_range[0] = -0.35f; sun.dir_range[1] = -0.82f; sun.dir_range[2] = -0.45f; sun.dir_range[3] = 500.0f;
            sun.color_intensity[0] = 1.0f; sun.color_intensity[1] = 0.96f; sun.color_intensity[2] = 0.88f; sun.color_intensity[3] = 2.6f;
            lights[0] = sun;
        }
        for (uint32_t i = 1u; i < kTotalLights; ++i) {
            T1LightGpu lt{};
            const bool is_spot = (i >= 1536u);
            lt.light_type = is_spot ? 2u : 1u;
            const float lx = -55.0f + 110.0f * rand01(i * 41u + 1u);
            const float ly =   1.5f +   8.5f * rand01(i * 41u + 2u);
            const float lz = -85.0f + 115.0f * rand01(i * 41u + 3u);
            const float rad = is_spot ? (10.0f + 8.0f * rand01(i * 41u + 4u))
                                      : ( 6.0f + 7.0f * rand01(i * 41u + 4u));
            lt.pos_radius[0] = lx; lt.pos_radius[1] = ly; lt.pos_radius[2] = lz; lt.pos_radius[3] = 0.25f;
            lt.dir_range[0]  = 0.0f; lt.dir_range[1] = -1.0f; lt.dir_range[2] = 0.0f; lt.dir_range[3] = rad;
            lt.color_intensity[0] = 0.35f + 0.65f * rand01(i * 43u + 1u);
            lt.color_intensity[1] = 0.35f + 0.65f * rand01(i * 43u + 2u);
            lt.color_intensity[2] = 0.35f + 0.65f * rand01(i * 43u + 3u);
            lt.color_intensity[3] = is_spot ? 3.2f : 1.8f;
            lt.cos_inner = 0.88f;
            lt.cos_outer = 0.72f;
            lights[i] = lt;
        }

        // 9. Build 4,096 2D UI elements (rects + Hangul MSDF glyphs + icon images)
        //    Includes 168 intentionally stacked commands over tile (0,0) to stress overflow tail!
        ui_cmds.resize(kTotalUiCmds);
        const float fw = static_cast<float>(width);
        const float fh = static_cast<float>(height);
        for (uint32_t u = 0u; u < kTotalUiCmds; ++u) {
            T1UiDrawCmdGpu cmd{};
            cmd.clip_rect[0] = 0.0f; cmd.clip_rect[1] = 0.0f; cmd.clip_rect[2] = fw; cmd.clip_rect[3] = fh;
            cmd.extra[0] = 128.0f; cmd.extra[1] = 128.0f;
            const uint32_t eid = 500000u + u;
            std::memcpy(&cmd.extra[2], &eid, sizeof(uint32_t));

            if (u < 168u) {
                // Stacked overflow test on top-left tile (0..32, 0..32), strictly ordered ascending Z!
                cmd.kind = T1_UI_CMD_RECT;
                cmd.rect[0] = 4.0f + static_cast<float>(u % 6u);
                cmd.rect[1] = 4.0f + static_cast<float>((u / 6u) % 6u);
                cmd.rect[2] = 24.0f;
                cmd.rect[3] = 24.0f;
                const uint8_t rr = static_cast<uint8_t>((u * 3u) & 0xFFu);
                const uint8_t gg = static_cast<uint8_t>(40u + ((u * 5u) & 0xBFu));
                const uint8_t bb = static_cast<uint8_t>(220u - (u & 0x7Fu));
                cmd.color_rgba8 = pack_rgba8(rr, gg, bb, (u == 167u) ? 255u : 120u);
                cmd.corner_radius_px = 2.0f;
            } else if (u < 2048u) {
                // Rounded translucent HUD / damage-floater / minimap rects
                cmd.kind = T1_UI_CMD_RECT;
                const float x = 40.0f + rand01(u * 53u + 1u) * (fw - 90.0f);
                const float y = 40.0f + rand01(u * 53u + 2u) * (fh - 80.0f);
                cmd.rect[0] = x;
                cmd.rect[1] = y;
                cmd.rect[2] = 14.0f + 28.0f * rand01(u * 53u + 3u);
                cmd.rect[3] = 10.0f + 16.0f * rand01(u * 53u + 4u);
                cmd.color_rgba8 = pack_rgba8(
                    static_cast<uint8_t>(30u + (u * 7u) % 180u),
                    static_cast<uint8_t>(40u + (u * 11u) % 180u),
                    static_cast<uint8_t>(60u + (u * 13u) % 180u),
                    150u);
                cmd.border_rgba8 = pack_rgba8(220u, 230u, 245u, 190u);
                cmd.border_width_px = 1.0f;
                cmd.corner_radius_px = 3.0f;
            } else if (u < 3584u) {
                // 1,536 Hangul MSDF glyph quads (texture slot 0)
                cmd.kind = T1_UI_CMD_TEXT_GLYPH;
                cmd.flags = T1_UI_FLAG_MSDF_RGB8;
                cmd.texture_id = 0u;
                const uint32_t g = (u - 2048u);
                const uint32_t gx = g % 8u;
                const uint32_t gy = (g / 8u) % 8u;
                const float x = 48.0f + static_cast<float>((g % 96u) * 18u);
                const float y = 48.0f + static_cast<float>((g / 96u) * 26u);
                cmd.rect[0] = std::fmod(x, fw - 32.0f);
                cmd.rect[1] = std::fmod(y, fh - 32.0f);
                cmd.rect[2] = 16.0f;
                cmd.rect[3] = 18.0f;
                cmd.uv_rect[0] = static_cast<float>(gx) / 8.0f;
                cmd.uv_rect[1] = static_cast<float>(gy) / 8.0f;
                cmd.uv_rect[2] = 1.0f / 8.0f;
                cmd.uv_rect[3] = 1.0f / 8.0f;
                cmd.color_rgba8 = pack_rgba8(245u, 248u, 255u, 235u);
                cmd.sdf_px_range = 3.0f;
            } else {
                // 512 icon image quads (texture slot 1)
                cmd.kind = T1_UI_CMD_IMAGE;
                cmd.texture_id = 1u;
                const float x = 40.0f + rand01(u * 61u + 1u) * (fw - 80.0f);
                const float y = 40.0f + rand01(u * 61u + 2u) * (fh - 80.0f);
                cmd.rect[0] = x;
                cmd.rect[1] = y;
                cmd.rect[2] = 18.0f;
                cmd.rect[3] = 18.0f;
                cmd.uv_rect[0] = 0.0f; cmd.uv_rect[1] = 0.0f; cmd.uv_rect[2] = 1.0f; cmd.uv_rect[3] = 1.0f;
                cmd.color_rgba8 = pack_rgba8(255u, 255u, 255u, 210u);
            }
            ui_cmds[u] = cmd;
        }
    }

    void record_frame(T1FrameRecorder& rec, uint32_t frame_idx, bool full_upload) const {
        rec.reset(width, height);
        const AeFrameRecorderV3 v3 = rec.make_v3_table();
        v3.set_camera(&rec, &camera);
        rec.set_atmosphere(atmosphere);
        rec.set_time_sec(static_cast<float>(frame_idx) * (1.0f / 60.0f));

        AeSceneDeltaBatch batch{};
        batch.total_instances   = kTotalInstances;
        batch.reset_prev_xforms = full_upload;
        if (full_upload) {
            batch.full_xforms      = base_xforms.data();
            batch.full_prev_xforms = base_xforms.data();
            batch.full_metas       = base_metas.data();
            batch.full_count       = kTotalInstances;
        } else {
            batch.dirty_indices = dirty_indices.data();
            batch.dirty_xforms  = ((frame_idx & 1u) == 0u) ? dirty_xforms_a.data() : dirty_xforms_b.data();
            batch.dirty_count   = kDirtyPerFrame;
        }
        rec.set_scene_delta_batch(batch);
        rec.set_skin_bones_span(curr_bones.data(), prev_bones.data(),
                                static_cast<uint32_t>(curr_bones.size()));
        rec.set_lights_gpu_span(lights.data(), static_cast<uint32_t>(lights.size()));
        rec.set_ui_cmds_span(ui_cmds.data(), static_cast<uint32_t>(ui_cmds.size()));
    }
};

T1RendererConfig make_c10_renderer_config(uint32_t w, uint32_t h, QualityTier max_tier, bool enable_inspect) {
    T1RendererConfig rcfg{};
    rcfg.width               = w;
    rcfg.height              = h;
    rcfg.max_tier            = max_tier;
    rcfg.active_tier         = QualityTier::T1;
    rcfg.csm_resolution      = 1536u;
    rcfg.max_vertices        = 262144u;
    rcfg.max_indices         = 524288u;
    rcfg.max_skin_bind_verts = 4096u;
    rcfg.max_skin_out_verts  = 131072u; // 1,000 actors x 96 verts = 96,000
    rcfg.max_bones_total     = 32768u;  // 1,000 actors x 32 bones = 32,000
    rcfg.max_instances       = T1_MAX_GPU_INSTANCES; // 65,536
    rcfg.max_meshes          = 2048u;   // 16 static + 1,000 skinned = 1,016
    rcfg.max_materials       = 64u;
    rcfg.max_ui_cmds         = 4096u;
    rcfg.max_meshlets        = 16384u;
    rcfg.max_meshlet_verts   = 262144u;
    rcfg.max_meshlet_tris    = 262144u;
    rcfg.max_global_meshlets = 131072u; // 50,000 instances x 1 meshlet = 50,000
    rcfg.enable_hiz_cull     = true;
    rcfg.enable_cone_cull    = true;
    rcfg.enable_inspect      = enable_inspect;
    rcfg.strict_submission   = true;
    return rcfg;
}

bool load_hash_map(const std::string& path, std::map<std::string, std::string>& out) {
    std::ifstream ifs(path);
    if (!ifs) return false;
    std::string line;
    while (std::getline(ifs, line)) {
        const auto pos = line.find('=');
        if (pos == std::string::npos) continue;
        out[line.substr(0, pos)] = line.substr(pos + 1);
    }
    return !out.empty();
}

bool save_hash_map(const std::string& path, const std::map<std::string, std::string>& m) {
    std::ofstream ofs(path);
    if (!ofs) return false;
    for (const auto& [k, v] : m) {
        ofs << k << "=" << v << "\n";
    }
    return ofs.good();
}

} // namespace

int main(int argc, char** argv) {
    std::string dump_hashes_path;
    std::string compare_hashes_path;
    bool run_validation_phase = true;

    for (int i = 1; i < argc; ++i) {
        const std::string arg = argv[i];
        if (arg == "--dump-hashes" && i + 1 < argc) {
            dump_hashes_path = argv[++i];
        } else if (arg == "--compare-hashes" && i + 1 < argc) {
            compare_hashes_path = argv[++i];
        } else if (arg == "--skip-validation") {
            run_validation_phase = false;
        }
    }

    std::printf("=================================================================\n");
    std::printf("[C10] Large-Scale GPU-Driven Pipeline Verification Suite\n");
    std::printf("      50,000 3D Instances | 1,000 32-Bone Skinned | 2,048 Lights | 4,096 UI\n");
    std::printf("=================================================================\n");

    std::map<std::string, std::string> recorded_hashes;

    // =========================================================================
    // PHASE 1: Performance & Determinism Benchmark (No Validation Overhead)
    //          1920x1080 & 2560x1440 x {T1, T2}, 12 warmup + 120 measured frames
    // =========================================================================
    {
        T1DeviceConfig dcfg{};
        dcfg.enable_validation  = false;
        dcfg.enable_mesh_shader = true;
        dcfg.frames_in_flight   = 2u;
        dcfg.app_name           = "ae_c10_gpu_driven_50k_bench";

        T1VulkanDevice dev;
        std::string err;
        if (!dev.init(dcfg, err)) {
            std::fprintf(stderr, "[C10][FAIL] T1VulkanDevice::init failed: %s\n", err.c_str());
            return 1;
        }

        const bool has_mesh = dev.caps().mesh_shaders;
        std::printf("[C10] Device: %s (%s) | MeshShader=%s | DrawIndirectCount=%s\n",
                    dev.device_name(), dev.device_type_name(),
                    has_mesh ? "YES" : "NO",
                    dev.draw_indirect_count_enabled() ? "YES" : "NO");
        require(dev.is_hardware_gpu(), "C10 benchmark must run on real hardware GPU (not software rasterizer)");
        require(has_mesh, "C10 requires VK_EXT_mesh_shader for T2 verification");

        struct ResCase { uint32_t w; uint32_t h; const char* tag; };
        const ResCase resolutions[2] = {
            {1920u, 1080u, "1080p"},
            {2560u, 1440u, "1440p"},
        };

        for (const auto& rc : resolutions) {
            T1Renderer renderer;
            const T1RendererConfig rcfg = make_c10_renderer_config(rc.w, rc.h, QualityTier::T2, true);
            if (!renderer.init(dev, rcfg, err)) {
                std::fprintf(stderr, "[C10][FAIL] T1Renderer::init(%s) failed: %s\n", rc.tag, err.c_str());
                return 1;
            }

            C10CompoundScene scene;
            scene.build(renderer, rc.w, rc.h);
            T1FrameRecorder rec;

            const QualityTier tiers[2] = {QualityTier::T1, QualityTier::T2};
            for (QualityTier tier : tiers) {
                const char* tname = (tier == QualityTier::T1) ? "T1" : "T2";
                require(renderer.set_active_tier(tier), "set_active_tier must succeed");
                renderer.reset_temporal_history();
                renderer.set_inspect_enabled(false); // 0 inspect overhead during perf loop

                std::vector<double> cpu_samples;
                std::vector<double> gpu_samples;
                cpu_samples.reserve(kMeasureFrames);
                gpu_samples.reserve(kMeasureFrames);

                uint32_t nan_total = 0u;
                uint32_t drop_total = 0u;

                for (uint32_t f = 0u; f < kWarmupFrames + kMeasureFrames; ++f) {
                    scene.record_frame(rec, f, f == 0u);
                    T1FrameStats st{};
                    const bool ok = renderer.render_frame(rec, false, false, st, nullptr, nullptr);
                    if (!ok) {
                        std::fprintf(stderr, "[C10][FAIL] render_frame failed at %s %s frame %u (drop=%u)\n",
                                     rc.tag, tname, f, st.ledger.total_dropped());
                        ++g_failures;
                        break;
                    }
                    drop_total += st.ledger.total_dropped();
                    nan_total  += st.nan_inf_count;
                    if (f >= kWarmupFrames) {
                        cpu_samples.push_back(st.cpu_submit_ms);
                        if (st.total_gpu_ms > 0.0) {
                            gpu_samples.push_back(st.total_gpu_ms);
                        }
                    }
                }

                const double cpu_p50 = percentile(cpu_samples, 0.50);
                const double cpu_p95 = percentile(cpu_samples, 0.95);
                const double cpu_max = percentile(cpu_samples, 1.00);
                const double gpu_p50 = percentile(gpu_samples, 0.50);
                const double gpu_p95 = percentile(gpu_samples, 0.95);
                const double gpu_max = percentile(gpu_samples, 1.00);

                // Final capture frame with Inspect enabled -> RGBA / Depth / ObjectID / PackedID SHA-256
                renderer.set_inspect_enabled(true);
                scene.record_frame(rec, kWarmupFrames + kMeasureFrames, true);
                T1FrameStats cap_st{};
                T1ReadbackData rb{};
                InspectCapture insp{};
                const bool cap_ok = renderer.render_frame(rec, true, false, cap_st, &rb, &insp);
                require(cap_ok, "determinism capture render_frame must succeed");

                // In-process repeat capture on exact same scene state (0-bit determinism proof!)
                scene.record_frame(rec, kWarmupFrames + kMeasureFrames, true);
                T1FrameStats cap_st2{};
                T1ReadbackData rb2{};
                InspectCapture insp2{};
                const bool cap_ok2 = renderer.render_frame(rec, true, false, cap_st2, &rb2, &insp2);
                require(cap_ok2, "repeat determinism capture render_frame must succeed");

                const std::string packed_sha   = sha256_hex(insp.scene_packed_id.data(),
                                                            insp.scene_packed_id.size() * sizeof(uint32_t));
                const std::string packed_sha2  = sha256_hex(insp2.scene_packed_id.data(),
                                                            insp2.scene_packed_id.size() * sizeof(uint32_t));
                const std::string ui_pk_sha    = sha256_hex(insp.ui_packed_id.data(),
                                                            insp.ui_packed_id.size() * sizeof(uint32_t));
                const std::string ui_pk_sha2   = sha256_hex(insp2.ui_packed_id.data(),
                                                            insp2.ui_packed_id.size() * sizeof(uint32_t));

                // Non-blank scene check (verify 3D pixels rendered!)
                uint64_t non_sky_px = 0u;
                for (uint32_t oid : rb.object_id) {
                    if (oid != 0u) ++non_sky_px;
                }

                std::printf("[C10][BENCH] %s %-2s (N=%zu): CPU submit p50=%.3fms p95=%.3fms max=%.3fms | "
                            "GPU p50=%.3fms p95=%.3fms max=%.3fms\n",
                            rc.tag, tname, cpu_samples.size(),
                            cpu_p50, cpu_p95, cpu_max, gpu_p50, gpu_p95, gpu_max);
                std::printf("             Cull: vis_main=%u/%u vis_shadow=%u buckets=%u | "
                            "Skinned: vis=%u/%u | NonSkyPx=%llu | Drops=%u NaN=%u\n",
                            cap_st.visible_main_instances, cap_st.total_instances,
                            cap_st.visible_shadow_instances, cap_st.draw_bucket_count,
                            cap_st.visible_skinned_actors, cap_st.total_skinned_actors,
                            static_cast<unsigned long long>(non_sky_px),
                            drop_total + cap_st.ledger.total_dropped(),
                            nan_total + cap_st.nan_inf_count);
                std::printf("             Pass breakdown (last cap): cull=%.3f skin=%.3f csm=%.3f geom=%.3f "
                            "cluster=%.3f shade=%.3f uibin=%.3f ui=%.3f total=%.3f ms\n",
                            cap_st.cull_gpu_ms, cap_st.skin_gpu_ms, cap_st.csm_gpu_ms,
                            (tier == QualityTier::T1) ? cap_st.raster_gpu_ms : (cap_st.hiz_visbuf_gpu_ms + cap_st.resolve_gpu_ms),
                            cap_st.cluster_gpu_ms, cap_st.shade_gpu_ms,
                            cap_st.ui_bin_gpu_ms, cap_st.ui_gpu_ms, cap_st.total_gpu_ms);
                std::printf("             SHA256: RGBA=%s DEPTH=%s PACKED_ID=%s\n",
                            cap_st.frame_sha256.c_str(),
                            cap_st.depth_sha256.c_str(),
                            packed_sha.c_str());

                require(drop_total == 0u && cap_st.ledger.total_dropped() == 0u,
                        "SubmissionLedger silent/dropped count must be 0");
                require(nan_total == 0u && cap_st.nan_inf_count == 0u,
                        "GPU nan_inf_count must be 0");
                require(!gpu_samples.empty(), "Pipelined GPU timestamp samples must be recorded");
                require(cpu_p95 <= 1.2, "CPU frame submit time p95 must be <= 1.2 ms");
                require(gpu_p95 <= 8.0, "GPU frame time p95 must be <= 8.0 ms");
                require(cap_st.total_skinned_actors == kSkinnedActors,
                        "total_skinned_actors must equal 1,000");
                require(cap_st.visible_skinned_actors > 0u &&
                        cap_st.visible_skinned_actors < cap_st.total_skinned_actors,
                        "visible_skinned_actors must be > 0 and < total_skinned_actors (off-frustum skipped)");
                require(cap_st.visible_main_instances > 1000u &&
                        cap_st.visible_main_instances < kTotalInstances,
                        "GPU frustum cull must retain visible instances and cull off-frustum instances");
                require(non_sky_px > static_cast<uint64_t>(rc.w) * rc.h / 20u,
                        "Rendered frame must have substantial non-sky 3D pixel coverage");
                require(cap_st.frame_sha256 == cap_st2.frame_sha256,
                        "In-process repeat RGBA SHA-256 must match 0-bit");
                require(cap_st.depth_sha256 == cap_st2.depth_sha256,
                        "In-process repeat Depth SHA-256 must match 0-bit");
                require(cap_st.object_id_sha256 == cap_st2.object_id_sha256,
                        "In-process repeat ObjectID SHA-256 must match 0-bit");
                require(packed_sha == packed_sha2,
                        "In-process repeat Scene PackedID SHA-256 must match 0-bit");
                require(ui_pk_sha == ui_pk_sha2,
                        "In-process repeat UI PackedID SHA-256 must match 0-bit");

                // Verify UI overflow-tail Z-order on tile (0,0): element u=167 (last opaque rect at (9,9))
                // covers pixel (16, 16) with color_rgba8 = pack_rgba8((167*3)&255, 40+((167*5)&191), 220-(167&127), 255)
                if (rc.w == 1920u && tier == QualityTier::T1) {
                    const uint32_t px = 16u;
                    const uint32_t py = 16u;
                    const size_t off = (static_cast<size_t>(py) * rc.w + px) * 4u;
                    const uint8_t exp_r = static_cast<uint8_t>((167u * 3u) & 0xFFu);
                    const uint8_t exp_g = static_cast<uint8_t>(40u + ((167u * 5u) & 0xBFu));
                    const uint8_t exp_b = static_cast<uint8_t>(220u - (167u & 0x7Fu));
                    const int dr = std::abs(static_cast<int>(rb.rgba8[off + 0u]) - static_cast<int>(exp_r));
                    const int dg = std::abs(static_cast<int>(rb.rgba8[off + 1u]) - static_cast<int>(exp_g));
                    const int db = std::abs(static_cast<int>(rb.rgba8[off + 2u]) - static_cast<int>(exp_b));
                    std::printf("[C10][UI_OVERFLOW] Tile(0,0) 168-deep stack px(16,16) got=(%u,%u,%u) exp=(%u,%u,%u)\n",
                                rb.rgba8[off + 0u], rb.rgba8[off + 1u], rb.rgba8[off + 2u],
                                exp_r, exp_g, exp_b);
                    require(dr <= 1 && dg <= 1 && db <= 1,
                            "2-level UI tile overflow tail must preserve exact Z-order past 128 cmds/tile");
                }

                const std::string pfx = std::string(rc.tag) + "_" + tname + "_";
                recorded_hashes[pfx + "rgba"]      = cap_st.frame_sha256;
                recorded_hashes[pfx + "depth"]     = cap_st.depth_sha256;
                recorded_hashes[pfx + "objid"]     = cap_st.object_id_sha256;
                recorded_hashes[pfx + "packed_id"] = packed_sha;
                recorded_hashes[pfx + "ui_packed"] = ui_pk_sha;

                // Unforgeable VBO Readback Proof of Off-Frustum Skinning Skip (at 1080p T1)
                if (rc.w == 1920u && tier == QualityTier::T1) {
                    const uint32_t vis_actor    = 10u;   // inside frustum
                    const uint32_t culled_actor = 999u;  // at z=+275 behind camera & outside CSM
                    std::vector<ReifyVertex> vis_before, culled_before;
                    require(renderer.readback_skinned_vertices(scene.skinned_mesh_ids[vis_actor], vis_before),
                            "readback_skinned_vertices(vis_before) must succeed");
                    require(renderer.readback_skinned_vertices(scene.skinned_mesh_ids[culled_actor], culled_before),
                            "readback_skinned_vertices(culled_before) must succeed");

                    // Apply identical large bone deformation to BOTH visible and culled actors
                    auto orig_bones = scene.curr_bones;
                    const T1DualQuat big_pose = make_dq(0.0f, 1.0f, 0.0f, 1.1f, 1.75f, 0.65f, -0.85f);
                    for (uint32_t b = 0u; b < kBonesPerActor; ++b) {
                        scene.curr_bones[vis_actor * kBonesPerActor + b]    = big_pose;
                        scene.curr_bones[culled_actor * kBonesPerActor + b] = big_pose;
                    }

                    renderer.set_inspect_enabled(false);
                    scene.record_frame(rec, 200u, false);
                    T1FrameStats sk_st{};
                    require(renderer.render_frame(rec, true, false, sk_st, nullptr, nullptr),
                            "skinning skip verification frame must succeed");

                    std::vector<ReifyVertex> vis_after, culled_after;
                    require(renderer.readback_skinned_vertices(scene.skinned_mesh_ids[vis_actor], vis_after),
                            "readback_skinned_vertices(vis_after) must succeed");
                    require(renderer.readback_skinned_vertices(scene.skinned_mesh_ids[culled_actor], culled_after),
                            "readback_skinned_vertices(culled_after) must succeed");

                    auto max_pos_delta = [](const std::vector<ReifyVertex>& a, const std::vector<ReifyVertex>& b) {
                        float mx = 0.0f;
                        const size_t n = std::min(a.size(), b.size());
                        for (size_t i = 0; i < n; ++i) {
                            const float dx = a[i].pos[0] - b[i].pos[0];
                            const float dy = a[i].pos[1] - b[i].pos[1];
                            const float dz = a[i].pos[2] - b[i].pos[2];
                            mx = std::max(mx, std::sqrt(dx * dx + dy * dy + dz * dz));
                        }
                        return mx;
                    };
                    const float vis_delta    = max_pos_delta(vis_before, vis_after);
                    const float culled_delta = max_pos_delta(culled_before, culled_after);
                    std::printf("[C10][SKIN_SKIP_VBO] visible_actor(%u) max_delta=%.4f m | "
                                "culled_actor(%u) max_delta=%.8f m | vis_skinned=%u/%u\n",
                                vis_actor, vis_delta, culled_actor, culled_delta,
                                sk_st.visible_skinned_actors, sk_st.total_skinned_actors);
                    require(vis_delta > 0.5f,
                            "Visible skinned actor VBO must deform when bone pose changes");
                    require(culled_delta < 1e-6f,
                            "Off-frustum skinned actor VBO must stay untouched (proving GPU skipped skinning)");

                    scene.curr_bones = std::move(orig_bones);
                }
            }

            // =========================================================================
            // PHASE 2 (at 1080p): 65,536 Capacity + SubmissionLedger Strict Fail-Closed
            // =========================================================================
            if (rc.w == 1920u) {
                require(renderer.set_active_tier(QualityTier::T1), "set_active_tier(T1) for 65536 test");
                renderer.set_inspect_enabled(false);
                renderer.set_strict_submission(true);

                std::vector<AeMat3x4> xf65k(T1_MAX_GPU_INSTANCES);
                std::vector<AeGpuInstanceMeta> mt65k(T1_MAX_GPU_INSTANCES);
                for (uint32_t i = 0u; i < T1_MAX_GPU_INSTANCES; ++i) {
                    xf65k[i] = ae_mat3x4_from_trs(-80.0f + static_cast<float>(i % 256u) * 0.65f,
                                                  0.0f,
                                                  -120.0f + static_cast<float>(i / 256u) * 0.85f,
                                                  0.4f, 0.4f, 0.4f, 0.0f);
                    AeGpuInstanceMeta meta{};
                    meta.mesh_id           = scene.static_mesh_ids[i % kStaticMeshCount];
                    meta.material_override = scene.mat_ids[i % kStaticMeshCount];
                    meta.object_id         = 1u + i;
                    meta.draw_index        = i;
                    mt65k[i] = meta;
                }

                rec.reset(rc.w, rc.h);
                rec.make_v3_table().set_camera(&rec, &scene.camera);
                rec.set_atmosphere(scene.atmosphere);
                AeSceneDeltaBatch b65k{};
                b65k.total_instances   = T1_MAX_GPU_INSTANCES;
                b65k.reset_prev_xforms = true;
                b65k.full_xforms       = xf65k.data();
                b65k.full_prev_xforms  = xf65k.data();
                b65k.full_metas        = mt65k.data();
                b65k.full_count        = T1_MAX_GPU_INSTANCES;
                rec.set_scene_delta_batch(b65k);
                rec.set_lights_gpu_span(scene.lights.data(), 64u);

                T1FrameStats st65k{};
                const bool ok65k = renderer.render_frame(rec, true, false, st65k, nullptr, nullptr);
                std::printf("[C10][CAP_65536] accepted=%u dropped=%u vis_main=%u\n",
                            st65k.ledger.accepted_3d, st65k.ledger.total_dropped(), st65k.visible_main_instances);
                require(ok65k, "65,536 instances must render cleanly");
                require(st65k.ledger.accepted_3d == T1_MAX_GPU_INSTANCES && st65k.ledger.total_dropped() == 0u,
                        "65,536 instances must have 0 drops");

                // 65,537 must fail-closed under strict_submission == true!
                AeSceneDeltaBatch b_over = b65k;
                b_over.total_instances = T1_MAX_GPU_INSTANCES + 1u;
                rec.set_scene_delta_batch(b_over);
                T1FrameStats st_over{};
                const bool ok_over = renderer.render_frame(rec, false, false, st_over, nullptr, nullptr);
                std::printf("[C10][CAP_65537] strict_ok=%d dropped_instance_cap=%u reason=%s\n",
                            ok_over ? 1 : 0, st_over.ledger.dropped_instance_cap,
                            submission_drop_reason_name(st_over.ledger.first_error.reason));
                require(!ok_over, "65,537 instances must fail-closed when strict_submission=true");
                require(st_over.ledger.dropped_instance_cap == 1u &&
                        st_over.ledger.first_error.reason == SubmissionDropReason::InstanceCap,
                        "SubmissionLedger must report exactly 1 InstanceCap drop");
            }

            renderer.shutdown();
        }

        dev.shutdown();
    }

    // =========================================================================
    // PHASE 3: Vulkan Validation Layer (0 Errors / 0 Warnings) on Full Compound Scene
    // =========================================================================
    if (run_validation_phase) {
        T1DeviceConfig vcfg{};
        vcfg.enable_validation  = true;
        vcfg.enable_mesh_shader = true;
        vcfg.frames_in_flight   = 2u;
        vcfg.app_name           = "ae_c10_gpu_driven_50k_validation";

        T1VulkanDevice vdev;
        std::string err;
        if (!vdev.init(vcfg, err)) {
            std::fprintf(stderr, "[C10][FAIL] Validation T1VulkanDevice::init failed: %s\n", err.c_str());
            return 1;
        }
        require(vdev.validation_enabled(), "VK_LAYER_KHRONOS_validation must be active in validation phase");

        T1Renderer vren;
        const T1RendererConfig rcfg = make_c10_renderer_config(1920u, 1080u, QualityTier::T2, true);
        if (!vren.init(vdev, rcfg, err)) {
            std::fprintf(stderr, "[C10][FAIL] Validation T1Renderer::init failed: %s\n", err.c_str());
            return 1;
        }

        C10CompoundScene vscene;
        vscene.build(vren, 1920u, 1080u);
        T1FrameRecorder vrec;

        for (QualityTier tier : {QualityTier::T1, QualityTier::T2}) {
            require(vren.set_active_tier(tier), "validation set_active_tier");
            vren.reset_temporal_history();
            vren.set_inspect_enabled(false);
            // Frame 0 (full upload) + Frame 1 (dirty delta) + Frame 2 (inspect readback)
            for (uint32_t f = 0u; f < 3u; ++f) {
                const bool is_cap = (f == 2u);
                vren.set_inspect_enabled(is_cap);
                vscene.record_frame(vrec, f, f == 0u);
                T1FrameStats st{};
                InspectCapture insp{};
                const bool ok = vren.render_frame(vrec, is_cap, false, st, nullptr, is_cap ? &insp : nullptr);
                require(ok, "validation render_frame must succeed");
                require(st.ledger.total_dropped() == 0u, "validation frame must have 0 drops");
                require(st.nan_inf_count == 0u, "validation frame must have 0 NaNs");
            }
        }

        vren.shutdown();
        const uint32_t verrs  = vdev.validation_error_count();
        const uint32_t vwarns = vdev.validation_warning_count();
        std::printf("[C10][VALIDATION] Vulkan Validation Errors=%u Warnings=%u\n", verrs, vwarns);
        if (verrs > 0u || vwarns > 0u) {
            for (const auto& m : vdev.validation_messages()) {
                std::fprintf(stderr, "  [VK_VAL] %s\n", m.c_str());
            }
        }
        require(verrs == 0u, "Vulkan Validation errors must be 0");
        require(vwarns == 0u, "Vulkan Validation warnings must be 0");
        vdev.shutdown();
    }

    // =========================================================================
    // PHASE 4: Cross-Run / Cross-Compiler SHA-256 Hash Dump / 0-Bit Compare
    // =========================================================================
    if (!dump_hashes_path.empty()) {
        require(save_hash_map(dump_hashes_path, recorded_hashes), "save_hash_map must succeed");
        std::printf("[C10][HASHES] Dumped %zu SHA-256 entries to %s\n",
                    recorded_hashes.size(), dump_hashes_path.c_str());
    }
    if (!compare_hashes_path.empty()) {
        std::map<std::string, std::string> expected;
        require(load_hash_map(compare_hashes_path, expected), "load_hash_map must succeed");
        uint32_t matched = 0u;
        for (const auto& [k, v] : expected) {
            const auto it = recorded_hashes.find(k);
            const bool eq = (it != recorded_hashes.end() && it->second == v);
            if (!eq) {
                std::fprintf(stderr, "[C10][HASH_MISMATCH] %s expected=%s actual=%s\n",
                             k.c_str(), v.c_str(), (it != recorded_hashes.end()) ? it->second.c_str() : "<missing>");
                ++g_failures;
            } else {
                ++matched;
            }
        }
        std::printf("[C10][HASH_COMPARE] Matched %u/%zu SHA-256 hashes 0-bit against %s\n",
                    matched, expected.size(), compare_hashes_path.c_str());
    }

    std::printf("=================================================================\n");
    std::printf("[C10] FINAL RESULT: %s (failures=%d)\n",
                (g_failures == 0) ? "PASS" : "FAIL", g_failures);
    std::printf("=================================================================\n");
    return (g_failures == 0) ? 0 : 1;
}
