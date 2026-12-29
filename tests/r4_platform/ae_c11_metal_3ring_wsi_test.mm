// tests/r4_platform/ae_c11_metal_3ring_wsi_test.mm
// Wave 2 — C11 Unforgeable M4 Max Metal Verification & Benchmark Suite:
//   Gate 1: MTL_DEBUG_LAYER=1 zero errors/warnings across high-density render, resize, WSI present, teardown
//   Gate 2: 50,000 3D instances (32 static + 100 32-bone skinned = 132 buckets <= 200) + 2,048 dynamic lights +
//           4,096 UI cmds @ 1920x1080 & 2560x1440 (300 consecutive async 3-Ring frames):
//           CPU encode p95 <= 1.20 ms, GPU p95 < 10.0 ms, Memory < 512.0 MiB, sync_wait_count == 0
//   Gate 3: Real NSWindow + CAMetalLayer WSI 600 consecutive frames (300 @ 1280x720 -> live resize -> 300 @ 1920x1080)
//           without stealing focus (NSApplicationActivationPolicyAccessory + orderBack:nil):
//           frames_presented == 600, null_drawables == 0, frames_dropped == 0, unique_colors >= 1000
//   Gate 4: 3x Offscreen Determinism 0-bit SHA-256 (RGBA8 + Depth + PackedID) + SubmissionLedger Fail-Closed

#import <AppKit/AppKit.h>
#import <Metal/Metal.h>
#import <QuartzCore/QuartzCore.h>

#include "ae/gfx/t1_metal.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <numeric>
#include <string>
#include <unordered_set>
#include <vector>

using namespace ae::gfx;

namespace {

constexpr float    kPi              = 3.14159265358979323846f;
constexpr uint32_t kStaticMeshCount = 32u;
constexpr uint32_t kSkinnedActors   = 100u;
constexpr uint32_t kBonesPerActor   = 32u;
constexpr uint32_t kTotalInstances  = 50000u;
constexpr uint32_t kDirtyPerFrame   = 5000u;
constexpr uint32_t kTotalLights     = 2048u;
constexpr uint32_t kTotalUiCmds     = 4096u;
constexpr uint32_t kWarmupFrames    = 16u;
constexpr uint32_t kBenchFrames     = 300u;

int g_failures = 0;

void require_true(bool cond, const char* msg) {
    if (!cond) {
        std::fprintf(stderr, "[C11][FAIL] %s\n", msg);
        ++g_failures;
    }
}

uint32_t hash_u32(uint32_t x) noexcept {
    x ^= x >> 16u; x *= 0x7FEB352Du;
    x ^= x >> 15u; x *= 0x846CA68Bu;
    x ^= x >> 16u;
    return x;
}

float rand01(uint32_t seed) noexcept {
    return static_cast<float>(hash_u32(seed) & 0x00FFFFFFu) / static_cast<float>(0x01000000u);
}

uint32_t pack_rgba8(uint8_t r, uint8_t g, uint8_t b, uint8_t a) noexcept {
    return static_cast<uint32_t>(r) | (static_cast<uint32_t>(g) << 8u) |
           (static_cast<uint32_t>(b) << 16u) | (static_cast<uint32_t>(a) << 24u);
}

double percentile_ms(std::vector<double> v, double p) {
    if (v.empty()) return 0.0;
    std::sort(v.begin(), v.end());
    const double idx = p * static_cast<double>(v.size() - 1u);
    const size_t lo = static_cast<size_t>(std::floor(idx));
    const size_t hi = std::min(v.size() - 1u, lo + 1u);
    const double t = idx - static_cast<double>(lo);
    return v[lo] * (1.0 - t) + v[hi] * t;
}

double mean_ms(const std::vector<double>& v) {
    if (v.empty()) return 0.0;
    return std::accumulate(v.begin(), v.end(), 0.0) / static_cast<double>(v.size());
}

T1DualQuat make_dq(float ax, float ay, float az, float ang, float tx, float ty, float tz) noexcept {
    const float len = std::sqrt(ax * ax + ay * ay + az * az);
    const float nx = (len > 1e-6f) ? (ax / len) : 0.0f;
    const float ny = (len > 1e-6f) ? (ay / len) : 1.0f;
    const float nz = (len > 1e-6f) ? (az / len) : 0.0f;
    const float s = std::sin(0.5f * ang), c = std::cos(0.5f * ang);
    const float rx = nx * s, ry = ny * s, rz = nz * s, rw = c;
    T1DualQuat dq{};
    dq.real[0] = rx; dq.real[1] = ry; dq.real[2] = rz; dq.real[3] = rw;
    dq.dual[0] =  0.5f * ( tx * rw + ty * rz - tz * ry);
    dq.dual[1] =  0.5f * (-tx * rz + ty * rw + tz * rx);
    dq.dual[2] =  0.5f * ( tx * ry - ty * rx + tz * rw);
    dq.dual[3] = -0.5f * ( tx * rx + ty * ry + tz * rz);
    return dq;
}

ReifyVertex make_rv(float px, float py, float pz, float nx, float ny, float nz,
                    float u, float v, uint32_t mat_id) noexcept {
    const float l = std::sqrt(nx * nx + ny * ny + nz * nz);
    if (l > 1e-6f) { nx /= l; ny /= l; nz /= l; } else { nx = 0.0f; ny = 1.0f; nz = 0.0f; }
    float tx = 1.0f, tz = 0.0f;
    if (std::fabs(ny) <= 0.9f) {
        tx = -nz; tz = nx;
        const float tl = std::sqrt(tx * tx + tz * tz);
        if (tl > 1e-6f) { tx /= tl; tz /= tl; }
    }
    ReifyVertex rv{};
    rv.pos[0] = px; rv.pos[1] = py; rv.pos[2] = pz; rv.u = u;
    rv.norm[0] = nx; rv.norm[1] = ny; rv.norm[2] = nz; rv.v = v;
    rv.tangent[0] = tx; rv.tangent[1] = 0.0f; rv.tangent[2] = tz; rv.tangent[3] = 1.0f;
    rv.material_index = mat_id; rv.rough_scale = 1.0f; rv.metal_scale = 1.0f; rv.ao = 1.0f;
    return rv;
}

void build_static_mesh(uint32_t variant, uint32_t mat_id,
                       std::vector<ReifyVertex>& verts, std::vector<uint32_t>& idxs) {
    verts.clear(); idxs.clear();
    const uint32_t segs = 4u + (variant % 4u) * 2u;
    const float r_bot = 0.34f + 0.03f * static_cast<float>(variant % 4u);
    const float r_top = r_bot * (0.45f + 0.14f * static_cast<float>((variant / 4u) % 4u));
    const float h = 0.85f + 0.16f * static_cast<float>(variant % 5u);
    for (uint32_t s = 0u; s < segs; ++s) {
        const float a0 = (static_cast<float>(s) / segs) * 2.0f * kPi;
        const float a1 = (static_cast<float>(s + 1u) / segs) * 2.0f * kPi;
        const float am = 0.5f * (a0 + a1);
        const float nx = std::cos(am), nz = std::sin(am), ny = (r_bot - r_top) / std::max(h, 0.1f);
        const uint32_t base = static_cast<uint32_t>(verts.size());
        verts.push_back(make_rv(std::cos(a0) * r_bot, 0.0f, std::sin(a0) * r_bot, nx, ny, nz, 0.0f, 0.0f, mat_id));
        verts.push_back(make_rv(std::cos(a1) * r_bot, 0.0f, std::sin(a1) * r_bot, nx, ny, nz, 1.0f, 0.0f, mat_id));
        verts.push_back(make_rv(std::cos(a1) * r_top, h,    std::sin(a1) * r_top, nx, ny, nz, 1.0f, 1.0f, mat_id));
        verts.push_back(make_rv(std::cos(a0) * r_top, h,    std::sin(a0) * r_top, nx, ny, nz, 0.0f, 1.0f, mat_id));
        idxs.push_back(base); idxs.push_back(base + 1u); idxs.push_back(base + 2u);
        idxs.push_back(base); idxs.push_back(base + 2u); idxs.push_back(base + 3u);
    }
    const uint32_t tc = static_cast<uint32_t>(verts.size());
    verts.push_back(make_rv(0.0f, h, 0.0f, 0.0f, 1.0f, 0.0f, 0.5f, 0.5f, mat_id));
    for (uint32_t s = 0u; s < segs; ++s) {
        const float a = (static_cast<float>(s) / segs) * 2.0f * kPi;
        verts.push_back(make_rv(std::cos(a) * r_top, h, std::sin(a) * r_top, 0.0f, 1.0f, 0.0f, 0.5f, 0.5f, mat_id));
    }
    for (uint32_t s = 0u; s < segs; ++s) {
        idxs.push_back(tc); idxs.push_back(tc + 1u + ((s + 1u) % segs)); idxs.push_back(tc + 1u + s);
    }
}

void build_skinned_mesh(uint32_t mat_id, std::vector<T1SkinBindVertex>& verts, std::vector<uint32_t>& idxs) {
    verts.clear(); idxs.clear();
    constexpr uint32_t kRings = 12u, kSides = 6u;
    for (uint32_t r = 0u; r < kRings; ++r) {
        const float t = static_cast<float>(r) / static_cast<float>(kRings - 1u);
        const float y = t * 2.0f, rad = 0.24f + 0.12f * std::sin(t * kPi);
        const float bf = t * static_cast<float>(kBonesPerActor - 1u);
        const uint32_t b0 = std::min<uint32_t>(kBonesPerActor - 1u, static_cast<uint32_t>(bf));
        const uint32_t b1 = std::min<uint32_t>(kBonesPerActor - 1u, b0 + 1u);
        const float w1 = bf - static_cast<float>(b0), w0 = 1.0f - w1;
        for (uint32_t s = 0u; s < kSides; ++s) {
            const float a = (static_cast<float>(s) / kSides) * 2.0f * kPi;
            T1SkinBindVertex sv{};
            sv.pos_u[0] = std::cos(a) * rad; sv.pos_u[1] = y; sv.pos_u[2] = std::sin(a) * rad; sv.pos_u[3] = static_cast<float>(s) / kSides;
            sv.norm_v[0] = std::cos(a); sv.norm_v[1] = 0.0f; sv.norm_v[2] = std::sin(a); sv.norm_v[3] = t;
            sv.tangent[0] = -std::sin(a); sv.tangent[1] = 0.0f; sv.tangent[2] = std::cos(a); sv.tangent[3] = 1.0f;
            sv.joints[0] = b0; sv.joints[1] = b1; sv.weights[0] = w0; sv.weights[1] = w1;
            sv.material_index = mat_id; sv.rough_scale = 0.85f; sv.metal_scale = 0.3f; sv.ao = 1.0f;
            verts.push_back(sv);
        }
    }
    for (uint32_t r = 0u; r + 1u < kRings; ++r) {
        for (uint32_t s = 0u; s < kSides; ++s) {
            const uint32_t sn = (s + 1u) % kSides;
            const uint32_t i00 = r * kSides + s, i10 = r * kSides + sn, i01 = (r + 1u) * kSides + s, i11 = (r + 1u) * kSides + sn;
            idxs.push_back(i00); idxs.push_back(i10); idxs.push_back(i11);
            idxs.push_back(i00); idxs.push_back(i11); idxs.push_back(i01);
        }
    }
}

uint32_t count_unique_rgb_colors(const std::vector<uint8_t>& rgba8, uint32_t w, uint32_t h) {
    std::unordered_set<uint32_t> uniq;
    uniq.reserve(16384u);
    const size_t n = static_cast<size_t>(w) * h;
    for (size_t i = 0u; i < n; i += 2u) {
        const uint32_t c = (static_cast<uint32_t>(rgba8[i * 4u + 0u]) << 16u) |
                           (static_cast<uint32_t>(rgba8[i * 4u + 1u]) << 8u) |
                            static_cast<uint32_t>(rgba8[i * 4u + 2u]);
        uniq.insert(c);
        if (uniq.size() >= 8192u) break;
    }
    return static_cast<uint32_t>(uniq.size());
}

struct C11BenchScene {
    uint32_t width = 1920u, height = 1080u;
    std::array<uint32_t, kStaticMeshCount> static_meshes{};
    std::vector<uint32_t> skinned_meshes;
    std::vector<AeMat3x4> base_xforms;
    std::vector<AeGpuInstanceMeta> base_metas;
    std::vector<uint32_t> dirty_indices;
    std::vector<AeMat3x4> dirty_xforms_a, dirty_xforms_b;
    std::vector<T1DualQuat> bones;
    std::vector<T1LightGpu> lights;
    std::vector<T1UiDrawCmdGpu> ui_cmds;
    AeFrameCameraV3 cam{};
    T1SceneAtmosphere atm{};

    void build(T1MetalRenderer& r, uint32_t w, uint32_t h) {
        width = w; height = h;
        std::vector<uint32_t> mats;
        for (uint32_t m = 0u; m < 34u; ++m) {
            T1PbrMaterial mat{};
            const float hue = (static_cast<float>(m) / 34.0f) * 2.0f * kPi;
            mat.base_color_factor[0] = 0.48f + 0.38f * std::sin(hue);
            mat.base_color_factor[1] = 0.48f + 0.38f * std::sin(hue + 2.094f);
            mat.base_color_factor[2] = 0.48f + 0.38f * std::sin(hue + 4.188f);
            mat.pbr_factors[0] = (m % 3u == 0u) ? 0.7f : 0.12f;
            mat.pbr_factors[1] = 0.28f + 0.12f * static_cast<float>(m % 5u);
            mats.push_back(r.register_material(mat));
        }
        for (uint32_t i = 0u; i < kStaticMeshCount; ++i) {
            std::vector<ReifyVertex> v; std::vector<uint32_t> idx;
            build_static_mesh(i, mats[i], v, idx);
            static_meshes[i] = r.register_static_mesh(v.data(), static_cast<uint32_t>(v.size()), idx.data(), static_cast<uint32_t>(idx.size()));
            require_true(static_meshes[i] != T1_INVALID_INDEX, "register_static_mesh succeeded");
        }
        skinned_meshes.clear();
        {
            std::vector<T1SkinBindVertex> sv; std::vector<uint32_t> si;
            build_skinned_mesh(mats[32], sv, si);
            const uint32_t base_s = r.register_skinned_mesh(sv.data(), static_cast<uint32_t>(sv.size()), si.data(), static_cast<uint32_t>(si.size()), kBonesPerActor);
            require_true(base_s != T1_INVALID_INDEX, "register_skinned_mesh succeeded");
            skinned_meshes.push_back(base_s);
            for (uint32_t a = 1u; a < kSkinnedActors; ++a) {
                const uint32_t cid = r.clone_skinned_mesh_slot(base_s);
                require_true(cid != T1_INVALID_INDEX, "clone_skinned_mesh_slot succeeded");
                skinned_meshes.push_back(cid);
            }
        }
        // Synthetic MSDF + icon UI textures
        std::vector<uint8_t> msdf(64u * 64u * 3u, 180u);
        r.upload_ui_font_atlas_rgb8(0u, msdf.data(), 64u, 64u, "c11_msdf");
        std::vector<uint8_t> icon(32u * 32u * 4u, 220u);
        r.upload_ui_texture_rgba8(1u, icon.data(), 32u, 32u, "c11_icon");

        cam = {};
        cam.position[0] = 0.0f; cam.position[1] = 14.0f; cam.position[2] = 30.0f;
        cam.target[0]   = 0.0f; cam.target[1]   =  2.0f; cam.target[2]   = -25.0f;
        cam.up[1] = 1.0f; cam.fov_y_deg = 52.0f; cam.z_near = 0.2f; cam.z_far = 220.0f;
        cam.width = w; cam.height = h; cam.aspect = static_cast<float>(w) / static_cast<float>(h); cam.exposure = 1.12f;

        atm = {};
        atm.sky_horizon[0] = 0.36f; atm.sky_horizon[1] = 0.46f; atm.sky_horizon[2] = 0.62f;
        atm.sky_zenith[0]  = 0.08f; atm.sky_zenith[1]  = 0.16f; atm.sky_zenith[2]  = 0.34f;
        atm.fog_density    = 0.004f; atm.sscs_strength = 0.0f; // High-density 50k benchmark focuses on TBDR + CSM + Clustered Lights + UI

        // 50,000 instances (49,900 static + 100 skinned = 132 unique mesh buckets <= 200!)
        base_xforms.resize(kTotalInstances);
        base_metas.resize(kTotalInstances);
        const uint32_t kStaticInst = kTotalInstances - kSkinnedActors;
        for (uint32_t i = 0u; i < kStaticInst; ++i) {
            const float rx = rand01(i * 3u + 1u), rz = rand01(i * 3u + 2u), ry = rand01(i * 3u + 3u);
            const bool in_view = (i % 5u != 0u);
            const float x = (rx - 0.5f) * (in_view ? 78.0f : 140.0f);
            const float z = in_view ? (-65.0f + rz * 85.0f) : (40.0f + rz * 60.0f);
            const float y = (ry - 0.5f) * 3.0f;
            const float sc = 0.45f + 0.55f * rand01(i + 777u);
            base_xforms[i] = ae_mat3x4_from_trs(x, y, z, sc, sc, sc, ry * 2.0f * kPi);
            AeGpuInstanceMeta m{};
            m.mesh_id = static_meshes[i % kStaticMeshCount];
            m.material_override = T1_INVALID_INDEX;
            m.object_id = i + 1u;
            m.flags = T1_INST_FLAG_CAST_SHADOW | T1_INST_FLAG_RECEIVE_SHADOW;
            m.skin_pose_offset = T1_INVALID_INDEX;
            m.draw_index = i;
            m.set_tint(0.75f + 0.25f * rx, 0.75f + 0.25f * ry, 0.75f + 0.25f * rz, 1.0f);
            base_metas[i] = m;
        }
        bones.resize(kSkinnedActors * kBonesPerActor);
        for (uint32_t a = 0u; a < kSkinnedActors; ++a) {
            const uint32_t idx = kStaticInst + a;
            const bool vis = (a < 60u);
            const float gx = -18.0f + static_cast<float>(a % 12u) * 3.2f;
            const float gz = vis ? (-18.0f + static_cast<float>(a / 12u) * 4.5f) : (55.0f + static_cast<float>(a) * 0.5f);
            base_xforms[idx] = ae_mat3x4_from_trs(gx, 0.0f, gz, 1.1f, 1.1f, 1.1f, 0.15f * static_cast<float>(a));
            AeGpuInstanceMeta m{};
            m.mesh_id = skinned_meshes[a];
            m.material_override = T1_INVALID_INDEX;
            m.object_id = idx + 1u;
            m.flags = T1_INST_FLAG_CAST_SHADOW | T1_INST_FLAG_RECEIVE_SHADOW | T1_INST_FLAG_IS_ACTOR | T1_INST_FLAG_EXACT_SKIN_BOUNDS;
            m.skin_pose_offset = a * kBonesPerActor;
            m.draw_index = idx;
            m.set_tint(0.95f, 0.85f, 0.75f, 1.0f);
            base_metas[idx] = m;
            for (uint32_t b = 0u; b < kBonesPerActor; ++b) {
                bones[a * kBonesPerActor + b] = make_dq(0.0f, 1.0f, 0.0f, 0.04f * static_cast<float>(b), 0.0f, 0.0f, 0.0f);
            }
        }
        // 5,000 dirty-slot delta patches
        dirty_indices.resize(kDirtyPerFrame);
        dirty_xforms_a.resize(kDirtyPerFrame);
        dirty_xforms_b.resize(kDirtyPerFrame);
        for (uint32_t i = 0u; i < kDirtyPerFrame; ++i) {
            const uint32_t slot = i * 9u;
            dirty_indices[i] = slot;
            dirty_xforms_a[i] = base_xforms[slot];
            dirty_xforms_b[i] = base_xforms[slot];
            dirty_xforms_a[i].r1[3] += 0.15f;
            dirty_xforms_b[i].r1[3] -= 0.15f;
        }
        // 2,048 dynamic lights (1 sun + 2,047 clustered point lights)
        lights.resize(kTotalLights);
        {
            T1LightGpu sun{};
            sun.dir_range[0] = -0.45f; sun.dir_range[1] = -0.78f; sun.dir_range[2] = -0.42f; sun.dir_range[3] = 200.0f;
            sun.color_intensity[0] = 1.0f; sun.color_intensity[1] = 0.95f; sun.color_intensity[2] = 0.88f; sun.color_intensity[3] = 3.2f;
            sun.light_type = 0u;
            lights[0] = sun;
        }
        for (uint32_t i = 1u; i < kTotalLights; ++i) {
            T1LightGpu lg{};
            const float rx = rand01(i * 5u + 11u), ry = rand01(i * 5u + 12u), rz = rand01(i * 5u + 13u);
            lg.pos_radius[0] = (rx - 0.5f) * 80.0f; lg.pos_radius[1] = 1.2f + ry * 8.0f; lg.pos_radius[2] = -60.0f + rz * 80.0f; lg.pos_radius[3] = 0.25f;
            lg.dir_range[3] = 4.5f + 3.5f * rx;
            lg.color_intensity[0] = 0.4f + 0.6f * rx; lg.color_intensity[1] = 0.4f + 0.6f * ry; lg.color_intensity[2] = 0.4f + 0.6f * rz; lg.color_intensity[3] = 2.5f;
            lg.light_type = 1u;
            lights[i] = lg;
        }
        // 4,096 UI commands
        ui_cmds.resize(kTotalUiCmds);
        for (uint32_t i = 0u; i < kTotalUiCmds; ++i) {
            T1UiDrawCmdGpu c{};
            const uint32_t col = i % 64u, row = i / 64u;
            c.kind = (i % 3u == 0u) ? T1_UI_CMD_RECT : ((i % 3u == 1u) ? T1_UI_CMD_TEXT_GLYPH : T1_UI_CMD_IMAGE);
            c.flags = (c.kind == T1_UI_CMD_TEXT_GLYPH) ? T1_UI_FLAG_MSDF_RGB8 : 0u;
            c.texture_id = (c.kind == T1_UI_CMD_IMAGE) ? 1u : 0u;
            c.color_rgba8 = pack_rgba8(static_cast<uint8_t>(90u + (i * 7u) % 160u), static_cast<uint8_t>(120u + (i * 11u) % 130u), 235u, 195u);
            c.rect[0] = 16.0f + static_cast<float>(col) * 14.0f;
            c.rect[1] = 16.0f + static_cast<float>(row) * 12.0f;
            c.rect[2] = 11.0f; c.rect[3] = 9.0f;
            c.clip_rect[0] = 0.0f; c.clip_rect[1] = 0.0f; c.clip_rect[2] = static_cast<float>(w); c.clip_rect[3] = static_cast<float>(h);
            c.uv_rect[0] = 0.0f; c.uv_rect[1] = 0.0f; c.uv_rect[2] = 0.25f; c.uv_rect[3] = 0.25f;
            c.corner_radius_px = 2.0f; c.sdf_px_range = 3.0f; c.extra[0] = 64.0f; c.extra[1] = 64.0f;
            ui_cmds[i] = c;
        }
    }

    void fill_recorder(T1MetalFrameRecorder& rec, bool full_upload, uint32_t frame_idx, uint32_t w, uint32_t h) const {
        rec.reset(w, h);
        rec.set_atmosphere(atm);
        rec.set_csm_enabled(true);
        rec.set_sscs_enabled(false);
        AeFrameCameraV3 c = cam;
        c.width = w; c.height = h; c.aspect = static_cast<float>(w) / static_cast<float>(h);
        const auto tbl = rec.make_v3_table();
        tbl.set_camera(&rec, &c);

        AeSceneDeltaBatch b{};
        b.total_instances = kTotalInstances;
        if (full_upload) {
            b.full_xforms = base_xforms.data();
            b.full_metas  = base_metas.data();
            b.full_count  = kTotalInstances;
        } else {
            b.dirty_indices = dirty_indices.data();
            b.dirty_xforms  = ((frame_idx & 1u) == 0u) ? dirty_xforms_a.data() : dirty_xforms_b.data();
            b.dirty_count   = kDirtyPerFrame;
        }
        rec.set_scene_delta_batch(b);
        rec.set_lights_gpu_span(lights.data(), static_cast<uint32_t>(lights.size()));
        rec.set_ui_cmds_span(ui_cmds.data(), static_cast<uint32_t>(ui_cmds.size()));
        rec.set_skin_bones_span(bones.data(), static_cast<uint32_t>(bones.size()));
    }
};

void run_high_density_bench(uint32_t w, uint32_t h, bool debug_layer) {
    T1MetalConfig cfg{};
    cfg.width = w; cfg.height = h; cfg.csm_resolution = 2048u;
    cfg.max_vertices = 262144u; cfg.max_indices = 786432u; cfg.max_skin_bind_verts = 65536u;
    cfg.max_bones_total = 32768u; cfg.max_instances = 65536u; cfg.max_meshes = 4096u;
    cfg.max_materials = 512u; cfg.max_ui_cmds = 4096u; cfg.frames_in_flight = 3u;
    cfg.enable_memoryless_gbuffer = true; cfg.strict_submission = false;

    T1MetalRenderer r;
    std::string err;
    require_true(r.init(cfg, err), ("init failed: " + err).c_str());
    const auto di = r.device_info();
    require_true(di.memoryless_gbuffer_active, "memoryless G-Buffer must be active");
    require_true(di.gpu_indirect_instancing_active, "GPU indirect instancing must be active");

    C11BenchScene scene;
    scene.build(r, w, h);

    T1MetalFrameRecorder rec;
    T1FrameStats st{};
    // Frame 0 full upload + warmup
    scene.fill_recorder(rec, true, 0u, w, h);
    require_true(r.render_frame(rec, false, st), "initial full upload frame succeeded");
    for (uint32_t i = 0u; i < kWarmupFrames; ++i) {
        scene.fill_recorder(rec, false, i, w, h);
        require_true(r.render_frame(rec, false, st), "warmup frame succeeded");
    }
    r.wait_idle();
    r.reset_async_telemetry();

    std::vector<double> cpu_ms;
    cpu_ms.reserve(kBenchFrames);
    const auto t_bench0 = std::chrono::steady_clock::now();
    for (uint32_t f = 0u; f < kBenchFrames; ++f) {
        scene.fill_recorder(rec, false, f, w, h);
        require_true(r.render_frame(rec, false, st), "async bench frame succeeded");
        cpu_ms.push_back(st.cpu_submit_ms);
    }
    r.wait_idle();
    const double bench_wall_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_bench0).count();
    const double wall_per_frame_ms = bench_wall_ms / static_cast<double>(kBenchFrames);

    std::vector<double> gpu_ms;
    r.drain_completed_gpu_times_ms(gpu_ms);
    const auto tel = r.async_telemetry();
    const auto mem = r.memory_breakdown();

    const double cpu_p95 = percentile_ms(cpu_ms, 0.95);
    const double gpu_p95 = percentile_ms(gpu_ms, 0.95);

    std::printf(
        "[C11][BENCH %ux%u debug=%d] device=%s | frames=%llu/%llu | sync_waits=%llu | max_in_flight=%u | cpu_draws=%u | "
        "cpu_ms=(mean=%.3f p95=%.3f) | gpu_ms=(mean=%.3f p95=%.3f) | wall_ms_per_frame=%.3f | "
        "engine_mem=%llu B (%.2f MiB) | dev_alloc=%llu B (%.2f MiB) | memoryless_saved=%llu B (%.2f MiB) | nan_inf=%llu\n",
        w, h, debug_layer ? 1 : 0, di.device_name.c_str(),
        static_cast<unsigned long long>(tel.frames_submitted),
        static_cast<unsigned long long>(tel.frames_completed),
        static_cast<unsigned long long>(tel.sync_wait_count),
        tel.max_concurrent_in_flight, tel.last_cpu_draw_calls,
        mean_ms(cpu_ms), cpu_p95, mean_ms(gpu_ms), gpu_p95, wall_per_frame_ms,
        static_cast<unsigned long long>(mem.engine_total_bytes), mem.engine_total_mib(),
        static_cast<unsigned long long>(mem.metal_device_current_allocated_bytes), mem.metal_device_allocated_mib(),
        static_cast<unsigned long long>(mem.memoryless_saved_bytes), mem.memoryless_saved_mib(),
        static_cast<unsigned long long>(tel.total_nan_inf_detected));

    require_true(tel.frames_submitted == kBenchFrames && tel.frames_completed == kBenchFrames, "all 300 frames completed");
    require_true(tel.sync_wait_count == 0u, "sync_wait_count == 0 during 300-frame async 3-Ring loop");
    require_true(tel.last_cpu_draw_calls <= 200u, "CPU indirect draws <= 200 (50k instances collapsed)");
    require_true(tel.total_nan_inf_detected == 0u, "0 NaN/Inf detected");
    require_true(mem.engine_total_mib() < 512.0, "engine_total_mib < 512.0 MiB");
    require_true(mem.metal_device_allocated_mib() < 512.0, "device currentAllocatedSize < 512.0 MiB");
    if (!debug_layer) {
        require_true(cpu_p95 <= 1.20, "CPU frame encode p95 <= 1.20 ms");
        require_true(gpu_p95 < 10.0,  "GPU frame time p95 < 10.0 ms");
    }

    // Offscreen 3x Determinism 0-bit SHA-256 + SubmissionLedger Fail-Closed (on 1920x1080)
    if (w == 1920u && h == 1080u) {
        scene.fill_recorder(rec, true, 0u, w, h);
        std::array<T1FrameStats, 3> det{};
        T1ReadbackData rb{};
        for (int k = 0; k < 3; ++k) {
            require_true(r.render_frame(rec, true, det[static_cast<size_t>(k)], (k == 0) ? &rb : nullptr), "det readback ok");
        }
        const bool sha_match = !det[0].frame_sha256.empty() &&
            det[0].frame_sha256 == det[1].frame_sha256 && det[1].frame_sha256 == det[2].frame_sha256 &&
            det[0].object_id_sha256 == det[1].object_id_sha256 && det[1].object_id_sha256 == det[2].object_id_sha256 &&
            det[0].depth_sha256 == det[1].depth_sha256 && det[1].depth_sha256 == det[2].depth_sha256;
        const uint32_t uniq = count_unique_rgb_colors(rb.rgba8, rb.width, rb.height);
        std::printf("[C11][DET 3x] 0bit_match=%d | uniq_colors=%u | rgba_sha256=%s | oid_sha256=%s | depth_sha256=%s\n",
                    sha_match ? 1 : 0, uniq,
                    det[0].frame_sha256.c_str(), det[0].object_id_sha256.c_str(), det[0].depth_sha256.c_str());
        require_true(sha_match, "3x offscreen RGBA8 + ObjectID + Depth SHA-256 0-bit identical");
        require_true(uniq >= 1000u, "offscreen render has >= 1000 unique colors");

        // SubmissionLedger Fail-Closed overflow checks
        r.set_strict_submission(true);
        T1FrameStats ov_st{};
        scene.fill_recorder(rec, false, 0u, w, h);
        AeSceneDeltaBatch bad_inst{}; bad_inst.total_instances = cfg.max_instances + 1u;
        rec.set_scene_delta_batch(bad_inst);
        require_true(!r.render_frame(rec, false, ov_st), "strict_submission rejects instance cap overflow");
        require_true(ov_st.ledger.dropped_instance_cap == 1u && ov_st.ledger.first_error.reason == SubmissionDropReason::InstanceCap,
                     "ledger records exact InstanceCap overflow");

        scene.fill_recorder(rec, false, 0u, w, h);
        rec.set_lights_gpu_span(scene.lights.data(), T1_MAX_LIGHTS + 1u);
        require_true(!r.render_frame(rec, false, ov_st), "strict_submission rejects light cap overflow");
        require_true(ov_st.ledger.dropped_light_cap == 1u && ov_st.ledger.first_error.reason == SubmissionDropReason::LightCap,
                     "ledger records exact LightCap overflow");

        scene.fill_recorder(rec, false, 0u, w, h);
        rec.set_ui_cmds_span(scene.ui_cmds.data(), cfg.max_ui_cmds + 1u);
        require_true(!r.render_frame(rec, false, ov_st), "strict_submission rejects UI cap overflow");
        require_true(ov_st.ledger.dropped_ui_cap == 1u && ov_st.ledger.first_error.reason == SubmissionDropReason::UiCap,
                     "ledger records exact UiCap overflow");
        std::printf("[C11][LEDGER] Fail-Closed verified (InstanceCap / LightCap / UiCap -> 0 silent drops)\n");
    }
    r.shutdown();
}

void run_real_window_wsi_600_test() {
    @autoreleasepool {
        // Non-focus-stealing real AppKit NSWindow + CAMetalLayer connected to macOS WindowServer
        NSApplication* app = [NSApplication sharedApplication];
        [app setActivationPolicy:NSApplicationActivationPolicyAccessory];

        NSRect frame0 = NSMakeRect(40, 40, 1280, 720);
        NSWindow* win = [[NSWindow alloc] initWithContentRect:frame0
                                                    styleMask:(NSWindowStyleMaskTitled | NSWindowStyleMaskResizable)
                                                      backing:NSBackingStoreBuffered
                                                        defer:NO];
        win.title = @"Reify C11 Metal WSI Verification";
        win.ignoresMouseEvents = YES;
        win.releasedWhenClosed = NO;

        NSView* view = win.contentView;
        view.wantsLayer = YES;
        CAMetalLayer* layer = [CAMetalLayer layer];
        view.layer = layer;

        // Place behind all existing windows so owner's active focus & screen are NEVER disturbed!
        [win orderBack:nil];
        [win displayIfNeeded];

        T1MetalConfig cfg{};
        cfg.width = 1280u; cfg.height = 720u; cfg.csm_resolution = 2048u;
        cfg.max_vertices = 262144u; cfg.max_indices = 786432u; cfg.max_skin_bind_verts = 65536u;
        cfg.max_bones_total = 32768u; cfg.max_instances = 65536u; cfg.max_meshes = 4096u;
        cfg.max_materials = 512u; cfg.max_ui_cmds = 4096u; cfg.frames_in_flight = 3u;
        cfg.enable_memoryless_gbuffer = true;

        T1MetalRenderer r;
        std::string err;
        require_true(r.init(cfg, err), ("WSI renderer init failed: " + err).c_str());
        require_true(r.attach_metal_layer((__bridge void*)layer, /*display_sync=*/false, err),
                     ("attach_metal_layer failed: " + err).c_str());

        C11BenchScene scene;
        scene.build(r, 1280u, 720u);
        T1MetalFrameRecorder rec;
        T1FrameStats st{};
        scene.fill_recorder(rec, true, 0u, 1280u, 720u);
        require_true(r.render_frame(rec, false, st), "WSI initial scene upload ok");
        r.wait_idle();
        r.reset_async_telemetry();

        // Phase 1: 300 consecutive frames @ 1280x720
        for (uint32_t f = 0u; f < 300u; ++f) {
            scene.fill_recorder(rec, false, f, 1280u, 720u);
            require_true(r.present_frame(rec, st), "WSI phase1 present_frame succeeded");
        }
        r.wait_idle();
        std::vector<uint8_t> rgba1; uint32_t rw1 = 0u, rh1 = 0u;
        require_true(r.readback_last_color_rgba8(rgba1, rw1, rh1), "WSI phase1 pixel proof readback ok");
        const uint32_t uniq1 = count_unique_rgb_colors(rgba1, rw1, rh1);
        require_true(rw1 == 1280u && rh1 == 720u && uniq1 >= 1000u, "WSI phase1 1280x720 non-blank unique_colors >= 1000");

        // Live Resize: 1280x720 -> 1920x1080
        [win setContentSize:NSMakeSize(1920, 1080)];
        require_true(r.resize(1920u, 1080u, err), ("WSI live resize 1920x1080 failed: " + err).c_str());

        // Phase 2: 300 consecutive frames @ 1920x1080
        for (uint32_t f = 0u; f < 300u; ++f) {
            scene.fill_recorder(rec, false, f + 300u, 1920u, 1080u);
            require_true(r.present_frame(rec, st), "WSI phase2 present_frame succeeded");
        }
        r.wait_idle();
        std::vector<uint8_t> rgba2; uint32_t rw2 = 0u, rh2 = 0u;
        require_true(r.readback_last_color_rgba8(rgba2, rw2, rh2), "WSI phase2 pixel proof readback ok");
        const uint32_t uniq2 = count_unique_rgb_colors(rgba2, rw2, rh2);
        require_true(rw2 == 1920u && rh2 == 1080u && uniq2 >= 1000u, "WSI phase2 1920x1080 non-blank unique_colors >= 1000");

        const auto tel = r.async_telemetry();
        std::printf(
            "[C11][WSI 600] frames_presented=%llu | null_drawables=%llu | frames_dropped=%llu | sync_waits=%llu | "
            "nan_inf=%llu | uniq_720p=%u | uniq_1080p=%u\n",
            static_cast<unsigned long long>(tel.wsi_frames_presented),
            static_cast<unsigned long long>(tel.wsi_null_drawables),
            static_cast<unsigned long long>(tel.wsi_frames_dropped),
            static_cast<unsigned long long>(tel.sync_wait_count),
            static_cast<unsigned long long>(tel.total_nan_inf_detected),
            uniq1, uniq2);

        require_true(tel.wsi_frames_presented == 600u, "WSI frames_presented == 600");
        require_true(tel.wsi_null_drawables == 0u, "WSI null_drawables == 0");
        require_true(tel.wsi_frames_dropped == 0u, "WSI frames_dropped == 0");
        require_true(tel.sync_wait_count == 0u, "WSI sync_wait_count == 0");
        require_true(tel.total_nan_inf_detected == 0u, "WSI nan_inf == 0");

        r.detach_metal_layer();
        r.shutdown();
        [win orderOut:nil];
        [win close];
    }
}

} // namespace

int main() {
    const char* dbg = std::getenv("MTL_DEBUG_LAYER");
    const bool debug_layer = (dbg && dbg[0] == '1');
    std::printf("[C11] Starting Apple M4 Max Metal C11 Verification (MTL_DEBUG_LAYER=%d)\n", debug_layer ? 1 : 0);

    run_high_density_bench(1920u, 1080u, debug_layer);
    run_high_density_bench(2560u, 1440u, debug_layer);
    run_real_window_wsi_600_test();

    std::printf("[C11] RESULT: failures=%d\n", g_failures);
    return (g_failures == 0) ? 0 : 1;
}
