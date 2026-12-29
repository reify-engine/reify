// tests/gfx_geo/ae_r2b_tier_vulkan_test.cpp
// Track R2-B End-to-End Verification & Benchmark Suite:
//   Unified 64B ReifyVertex + Unified Scene Table + Unified shade() across QualityTier::T1 / T2 / T3
//   Layers verified:
//     1. T2: meshoptimizer Meshlets + 2-Pass Hi-Z Occlusion Culling + R32_UINT VisBuf + 100-actor 32-bone GPU DQS
//     2. T3-a: Half-Res Hardware VK_KHR_ray_query Shadows (dynamic BLAS/TLAS) + Joint Bilateral Filter
//     3. T3-b: Half-Res 1-Bounce Ray-Query GI + SVGF Temporal Accumulation + 3-Pass A-Trous Denoise
//     4. T3-c: Skinned Motion Vectors + Halton Jitter Temporal Upscale (1080p->1080p TAA & 1440p->4K)
//     5. T3-d: Forward Translucent Glass & Reflective Water (Fresnel + Hardware RQ + Beer-Lambert Depth)
//     6. T3-e: 160x90x64 Froxel Volumetric Fog & Light Shafts (100% Data-Driven)
//     + UTF-8 Hangul MSDF UI Overlay + 3x Same-GPU 0-bit Determinism + Validation 0 err/warn

#include "ae/abi_v3.h"
#include "ae/core/det_math.hpp"
#include "ae/core/hash.hpp"
#include "ae/geo/gltf_importer.hpp"
#include "ae/gfx/rhi_vulkan.hpp"
#include "ae/gfx/scene.hpp"
#include "ae/gfx/t1_renderer.hpp"
#include "ae/scene/ground_field.hpp"
#include "ae/scene/skinned_actor.hpp"
#include "ae/ui/draw_cmd.hpp"
#include "ae/ui/font_atlas.hpp"
#include "ae/ui/utf8.hpp"

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <numeric>
#include <sstream>
#include <string>
#include <vector>

namespace fs = std::filesystem;
using namespace ae::gfx;

namespace {

constexpr float kPi = 3.14159265358979323846f;
constexpr uint32_t kTerrainObjectId    = 1u;
constexpr uint32_t kHeroActorAObjId    = 10u;
constexpr uint32_t kHeroActorBObjId    = 20u;

void write_identity_mat4(float m[16]) {
    std::memset(m, 0, sizeof(float) * 16);
    m[0] = m[5] = m[10] = m[15] = 1.0f;
}

void write_trs_mat4(float m[16], float tx, float ty, float tz, float yaw_rad, float scale) {
    const float c = std::cos(yaw_rad);
    const float s = std::sin(yaw_rad);
    std::memset(m, 0, sizeof(float) * 16);
    m[0]  =  c * scale; m[2]  = -s * scale;
    m[5]  =  scale;
    m[8]  =  s * scale; m[10] =  c * scale;
    m[12] =  tx; m[13] = ty; m[14] = tz; m[15] = 1.0f;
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
                Vec3 center, Vec3 half, uint32_t mat_id, float uv_scale = 1.0f) {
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
        const float su = std::max(len3(du) * 2.0f * uv_scale, 0.5f);
        const float sv = std::max(len3(dv) * 2.0f * uv_scale, 0.5f);
        const Vec3 p0 = c - du - dv;
        const Vec3 p1 = c + du - dv;
        const Vec3 p2 = c + du + dv;
        const Vec3 p3 = c - du + dv;
        verts.push_back(make_reify_vert(p0.x, p0.y, p0.z, f.n.x, f.n.y, f.n.z, 0,  0,  mat_id));
        verts.push_back(make_reify_vert(p1.x, p1.y, p1.z, f.n.x, f.n.y, f.n.z, su, 0,  mat_id));
        verts.push_back(make_reify_vert(p2.x, p2.y, p2.z, f.n.x, f.n.y, f.n.z, su, sv, mat_id));
        verts.push_back(make_reify_vert(p3.x, p3.y, p3.z, f.n.x, f.n.y, f.n.z, 0,  sv, mat_id));
        idxs.push_back(base + 0); idxs.push_back(base + 1); idxs.push_back(base + 2);
        idxs.push_back(base + 0); idxs.push_back(base + 2); idxs.push_back(base + 3);
    }
}

void append_fluted_column(std::vector<ReifyVertex>& verts, std::vector<uint32_t>& idxs,
                          float radius, float height, int segs, int rings, uint32_t mat_stone, uint32_t mat_trim) {
    // Stepped base plinth & abacus capital
    append_box(verts, idxs, {0.0f, 0.14f, 0.0f}, {radius * 1.48f, 0.14f, radius * 1.48f}, mat_trim, 0.6f);
    append_box(verts, idxs, {0.0f, 0.34f, 0.0f}, {radius * 1.28f, 0.08f, radius * 1.28f}, mat_stone, 0.6f);
    append_box(verts, idxs, {0.0f, height - 0.18f, 0.0f}, {radius * 1.32f, 0.10f, radius * 1.32f}, mat_trim, 0.6f);
    append_box(verts, idxs, {0.0f, height - 0.04f, 0.0f}, {radius * 1.54f, 0.08f, radius * 1.54f}, mat_stone, 0.6f);

    const float y0 = 0.40f;
    const float y1 = height - 0.28f;
    const uint32_t base = static_cast<uint32_t>(verts.size());
    for (int r = 0; r <= rings; ++r) {
        const float t = static_cast<float>(r) / static_cast<float>(rings);
        const float y = y0 + t * (y1 - y0);
        const float entasis = 1.0f - 0.11f * t + 0.035f * std::sin(t * kPi);
        for (int s = 0; s <= segs; ++s) {
            const float u = static_cast<float>(s) / static_cast<float>(segs);
            const float ang = u * 2.0f * kPi;
            const float flute = 1.0f - 0.055f * std::max(0.0f, std::cos(ang * 12.0f));
            const float rr = radius * entasis * flute;
            const float px = std::cos(ang) * rr;
            const float pz = std::sin(ang) * rr;
            const float d_flute = 0.055f * 12.0f * std::sin(ang * 12.0f);
            const Vec3 n = norm3({std::cos(ang) - d_flute * 0.06f * std::sin(ang), 0.0f,
                                  std::sin(ang) + d_flute * 0.06f * std::cos(ang)});
            verts.push_back(make_reify_vert(px, y, pz, n.x, n.y, n.z, u * 3.0f, t * 5.0f, mat_stone,
                                            0.82f + 0.18f * flute));
        }
    }
    const int stride = segs + 1;
    for (int r = 0; r < rings; ++r) {
        for (int s = 0; s < segs; ++s) {
            const uint32_t i00 = base + static_cast<uint32_t>(r * stride + s);
            const uint32_t i10 = i00 + 1u;
            const uint32_t i01 = i00 + static_cast<uint32_t>(stride);
            const uint32_t i11 = i01 + 1u;
            idxs.push_back(i00); idxs.push_back(i01); idxs.push_back(i10);
            idxs.push_back(i10); idxs.push_back(i01); idxs.push_back(i11);
        }
    }
}

void append_arch_span(std::vector<ReifyVertex>& verts, std::vector<uint32_t>& idxs,
                      float span, float base_y, float arch_rise, float thickness, int steps, uint32_t mat_stone) {
    const float half_s = span * 0.5f;
    for (int i = 0; i < steps; ++i) {
        const float t0 = static_cast<float>(i) / static_cast<float>(steps);
        const float t1 = static_cast<float>(i + 1) / static_cast<float>(steps);
        const float tm = 0.5f * (t0 + t1);
        const float a0 = kPi * (1.0f - t0);
        const float a1 = kPi * (1.0f - t1);
        const float xm = 0.5f * (std::cos(a0) + std::cos(a1)) * half_s;
        const float ym = base_y + 0.5f * (std::sin(a0) + std::sin(a1)) * arch_rise
                       + 0.12f * std::sin(tm * kPi); // subtle pointed keystone profile
        const float seg_w = (span / static_cast<float>(steps)) * 0.72f;
        append_box(verts, idxs, {0.0f, ym, xm}, {thickness * 0.5f, 0.22f, seg_w}, mat_stone, 0.5f);
    }
    // Upper entablature cornice beam
    append_box(verts, idxs, {0.0f, base_y + arch_rise + 0.34f, 0.0f},
               {thickness * 0.62f, 0.20f, half_s + 0.22f}, mat_stone, 0.4f);
}

void append_brazier(std::vector<ReifyVertex>& verts, std::vector<uint32_t>& idxs,
                    uint32_t mat_bronze, uint32_t mat_flame) {
    // Tripod pedestal + flanged bowl + glowing faceted core
    append_box(verts, idxs, {0.0f, 0.12f, 0.0f}, {0.34f, 0.12f, 0.34f}, mat_bronze, 1.0f);
    append_box(verts, idxs, {0.0f, 0.52f, 0.0f}, {0.14f, 0.32f, 0.14f}, mat_bronze, 1.0f);
    append_box(verts, idxs, {0.0f, 0.92f, 0.0f}, {0.38f, 0.10f, 0.38f}, mat_bronze, 1.0f);
    append_box(verts, idxs, {-0.34f, 1.04f, 0.0f}, {0.05f, 0.09f, 0.38f}, mat_bronze, 1.0f);
    append_box(verts, idxs, { 0.34f, 1.04f, 0.0f}, {0.05f, 0.09f, 0.38f}, mat_bronze, 1.0f);
    append_box(verts, idxs, { 0.0f, 1.04f,-0.34f}, {0.38f, 0.09f, 0.05f}, mat_bronze, 1.0f);
    append_box(verts, idxs, { 0.0f, 1.04f, 0.34f}, {0.38f, 0.09f, 0.05f}, mat_bronze, 1.0f);

    // Subdivided glowing flame sphere inside bowl
    const int stacks = 10, slices = 16;
    const float rad = 0.22f;
    const Vec3 ctr{0.0f, 1.15f, 0.0f};
    const uint32_t base = static_cast<uint32_t>(verts.size());
    for (int st = 0; st <= stacks; ++st) {
        const float v = static_cast<float>(st) / static_cast<float>(stacks);
        const float phi = v * kPi;
        for (int sl = 0; sl <= slices; ++sl) {
            const float u = static_cast<float>(sl) / static_cast<float>(slices);
            const float th = u * 2.0f * kPi;
            const float sx = std::sin(phi) * std::cos(th);
            const float sy = std::cos(phi) * 1.35f;
            const float sz = std::sin(phi) * std::sin(th);
            verts.push_back(make_reify_vert(ctr.x + sx * rad, ctr.y + sy * rad, ctr.z + sz * rad,
                                            sx, sy, sz, u, v, mat_flame, 1.0f));
        }
    }
    const int str = slices + 1;
    for (int st = 0; st < stacks; ++st) {
        for (int sl = 0; sl < slices; ++sl) {
            const uint32_t i00 = base + static_cast<uint32_t>(st * str + sl);
            idxs.push_back(i00); idxs.push_back(i00 + str); idxs.push_back(i00 + 1);
            idxs.push_back(i00 + 1); idxs.push_back(i00 + str); idxs.push_back(i00 + str + 1);
        }
    }
}

void append_dense_urn(std::vector<ReifyVertex>& verts, std::vector<uint32_t>& idxs,
                      uint32_t mat_id, int stacks = 22, int slices = 32) {
    // High-density lathe prop placed behind occluder walls to test Hi-Z occlusion culling rigorously!
    const uint32_t base = static_cast<uint32_t>(verts.size());
    for (int st = 0; st <= stacks; ++st) {
        const float t = static_cast<float>(st) / static_cast<float>(stacks);
        const float y = t * 1.65f;
        const float r = 0.24f + 0.28f * std::sin(t * kPi * 1.15f) + 0.06f * std::cos(t * kPi * 4.0f);
        for (int sl = 0; sl <= slices; ++sl) {
            const float u = static_cast<float>(sl) / static_cast<float>(slices);
            const float ang = u * 2.0f * kPi;
            const float nx = std::cos(ang);
            const float nz = std::sin(ang);
            verts.push_back(make_reify_vert(nx * r, y, nz * r, nx, 0.15f, nz, u * 2.0f, t * 2.0f, mat_id, 1.0f));
        }
    }
    const int str = slices + 1;
    for (int st = 0; st < stacks; ++st) {
        for (int sl = 0; sl < slices; ++sl) {
            const uint32_t i00 = base + static_cast<uint32_t>(st * str + sl);
            idxs.push_back(i00); idxs.push_back(i00 + str); idxs.push_back(i00 + 1);
            idxs.push_back(i00 + 1); idxs.push_back(i00 + str); idxs.push_back(i00 + str + 1);
        }
    }
}

// Build courtyard terrain mesh with a recessed central reflective water basin (z in [2.9, 5.9], x in [-2.2, 2.2])
// while keeping the hero actor grounding region (z in [0.2, 2.4]) 100% exact to ae::scene::GroundField!
void build_sanctuary_ground_mesh(const ae::scene::GroundField& ground,
                                 uint32_t mat_stone, uint32_t mat_slate, uint32_t mat_basin,
                                 std::vector<ReifyVertex>& out_v, std::vector<uint32_t>& out_i) {
    out_v.clear();
    out_i.clear();
    const int nx = 96;
    const int nz = 96;
    const float x_min = -14.0f, x_max = 14.0f;
    const float z_min = -4.0f,  z_max = 22.0f;
    const float dx = (x_max - x_min) / static_cast<float>(nx);
    const float dz = (z_max - z_min) / static_cast<float>(nz);

    auto sample_h = [&](float x, float z, float out_n[3]) -> float {
        const auto gs = ground.sample_ground(x, z);
        float h = gs.height;
        out_n[0] = gs.normal[0]; out_n[1] = gs.normal[1]; out_n[2] = gs.normal[2];
        // Recessed reflective basin strictly away from hero actors (hero actors stand at z ~ 1.1..1.4)
        if (std::fabs(x) < 2.25f && z > 2.95f && z < 6.05f) {
            const float bx = std::clamp((2.25f - std::fabs(x)) / 0.45f, 0.0f, 1.0f);
            const float bz = std::clamp(std::min(z - 2.95f, 6.05f - z) / 0.45f, 0.0f, 1.0f);
            const float depth = 0.34f * bx * bz;
            h -= depth;
        }
        return h;
    };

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

            const bool in_basin = (std::fabs(xc) < 2.25f && zc > 2.95f && zc < 6.05f);
            const bool aisle_trim = (std::fabs(xc) > 4.2f && std::fabs(xc) < 5.3f) ||
                                    (std::fabs(xc) < 2.55f && zc > 2.65f && zc < 6.35f && !in_basin);
            const uint32_t mat = in_basin ? mat_basin : (aisle_trim ? mat_slate : mat_stone);

            float n00[3], n10[3], n01[3], n11[3];
            const float h00 = sample_h(x0, z0, n00);
            const float h10 = sample_h(x1, z0, n10);
            const float h01 = sample_h(x0, z1, n01);
            const float h11 = sample_h(x1, z1, n11);

            const uint32_t base = static_cast<uint32_t>(out_v.size());
            out_v.push_back(make_reify_vert(x0, h00, z0, n00[0], n00[1], n00[2], x0 * 0.45f, z0 * 0.45f, mat));
            out_v.push_back(make_reify_vert(x1, h10, z0, n10[0], n10[1], n10[2], x1 * 0.45f, z0 * 0.45f, mat));
            out_v.push_back(make_reify_vert(x0, h01, z1, n01[0], n01[1], n01[2], x0 * 0.45f, z1 * 0.45f, mat));
            out_v.push_back(make_reify_vert(x1, h11, z1, n11[0], n11[1], n11[2], x1 * 0.45f, z1 * 0.45f, mat));
            out_i.push_back(base + 0u); out_i.push_back(base + 2u); out_i.push_back(base + 1u);
            out_i.push_back(base + 1u); out_i.push_back(base + 2u); out_i.push_back(base + 3u);
        }
    }
}

void build_water_plane_mesh(uint32_t mat_water, std::vector<ReifyVertex>& out_v, std::vector<uint32_t>& out_i) {
    out_v.clear();
    out_i.clear();
    const int nx = 24, nz = 24;
    const float x0 = -2.18f, x1 = 2.18f, z0 = 3.02f, z1 = 5.98f, y = -0.025f;
    for (int iz = 0; iz <= nz; ++iz) {
        const float tz = static_cast<float>(iz) / static_cast<float>(nz);
        const float z = z0 + tz * (z1 - z0);
        for (int ix = 0; ix <= nx; ++ix) {
            const float tx = static_cast<float>(ix) / static_cast<float>(nx);
            const float x = x0 + tx * (x1 - x0);
            out_v.push_back(make_reify_vert(x, y, z, 0.0f, 1.0f, 0.0f, tx * 4.0f, tz * 4.0f, mat_water));
        }
    }
    const int str = nx + 1;
    for (int iz = 0; iz < nz; ++iz) {
        for (int ix = 0; ix < nx; ++ix) {
            const uint32_t i00 = static_cast<uint32_t>(iz * str + ix);
            out_i.push_back(i00); out_i.push_back(i00 + str); out_i.push_back(i00 + 1);
            out_i.push_back(i00 + 1); out_i.push_back(i00 + str); out_i.push_back(i00 + str + 1);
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

struct ImportedGlb {
    bool        ok       = false;
    std::string name;
    uint32_t    mesh_id  = T1_INVALID_INDEX;
    uint32_t    mat_id   = 0u;
    uint32_t    verts    = 0u;
    uint32_t    tris     = 0u;
    uint32_t    textures = 0u;
    float       height_m = 1.0f;
};

ImportedGlb load_external_glb(T1Renderer& renderer, const std::string& glb_path,
                              const float fallback_color[3], float fallback_rough, float fallback_metal) {
    ImportedGlb out{};
    out.name = fs::path(glb_path).filename().string();
    ae::geo::GltfImportOptions opts{};
    opts.rejectNonUniformJointScale = false;
    opts.decodeImagesAndBuildMips   = true;
    opts.optimizeWithMeshopt        = true;

    ae::geo::ImportedGltfAsset asset = ae::geo::importGltfFile(glb_path, opts);
    if (!asset.ok || asset.meshes.empty()) return out;

    std::vector<uint32_t> img_to_slot(asset.images.size(), T1_INVALID_INDEX);
    for (size_t i = 0; i < asset.images.size(); ++i) {
        const auto& im = asset.images[i];
        if (im.decoded && !im.mipLevels.empty() && !im.mipChainRgba8.empty()) {
            const auto& m0 = im.mipLevels[0];
            if (m0.width > 0u && m0.height > 0u && m0.byteOffset + m0.byteSize <= im.mipChainRgba8.size()) {
                img_to_slot[i] = renderer.upload_material_texture_rgba8(
                    im.mipChainRgba8.data() + m0.byteOffset, m0.width, m0.height, out.name.c_str());
                ++out.textures;
            }
        }
    }

    auto resolve_tex = [&](int tex_idx) -> uint32_t {
        if (tex_idx < 0 || static_cast<size_t>(tex_idx) >= asset.textures.size()) return T1_INVALID_INDEX;
        const int img_idx = asset.textures[static_cast<size_t>(tex_idx)].imageIndex;
        if (img_idx < 0 || static_cast<size_t>(img_idx) >= img_to_slot.size()) return T1_INVALID_INDEX;
        return img_to_slot[static_cast<size_t>(img_idx)];
    };

    std::vector<uint32_t> gltf_mat_to_t1(asset.materials.size(), 0u);
    for (size_t mi = 0; mi < asset.materials.size(); ++mi) {
        const auto& gm = asset.materials[mi];
        T1PbrMaterial tm{};
        const uint32_t alb_slot = resolve_tex(gm.baseColorTexture);
        const uint32_t nrm_slot = resolve_tex(gm.normalTexture);
        const uint32_t orm_slot = resolve_tex(gm.metallicRoughnessTexture);
        const uint32_t emi_slot = resolve_tex(gm.emissiveTexture);

        if (alb_slot != T1_INVALID_INDEX) {
            tm.base_color_factor[0] = gm.baseColorFactor.x;
            tm.base_color_factor[1] = gm.baseColorFactor.y;
            tm.base_color_factor[2] = gm.baseColorFactor.z;
            tm.base_color_factor[3] = gm.baseColorFactor.w;
        } else {
            tm.base_color_factor[0] = gm.baseColorFactor.x * fallback_color[0];
            tm.base_color_factor[1] = gm.baseColorFactor.y * fallback_color[1];
            tm.base_color_factor[2] = gm.baseColorFactor.z * fallback_color[2];
            tm.base_color_factor[3] = gm.baseColorFactor.w;
        }
        tm.pbr_factors[0] = (orm_slot != T1_INVALID_INDEX) ? gm.metallicFactor : fallback_metal;
        tm.pbr_factors[1] = (orm_slot != T1_INVALID_INDEX) ? gm.roughnessFactor : fallback_rough;
        tm.pbr_factors[2] = gm.normalScale;
        tm.pbr_factors[3] = gm.occlusionStrength;
        tm.emissive_alpha[0] = gm.emissiveFactor.x;
        tm.emissive_alpha[1] = gm.emissiveFactor.y;
        tm.emissive_alpha[2] = gm.emissiveFactor.z;
        tm.emissive_alpha[3] = gm.alphaCutoff;
        tm.tex_indices[0] = alb_slot;
        tm.tex_indices[1] = nrm_slot;
        tm.tex_indices[2] = orm_slot;
        tm.tex_indices[3] = emi_slot;
        if (gm.doubleSided) tm.flags |= T1_MAT_FLAG_DOUBLE_SIDED;
        if (gm.alphaMode == ae::geo::AlphaMode::Mask) tm.flags |= T1_MAT_FLAG_ALPHA_MASK;
        gltf_mat_to_t1[mi] = renderer.register_material(tm);
    }

    uint32_t default_mat = gltf_mat_to_t1.empty() ? 0u : gltf_mat_to_t1[0];
    if (gltf_mat_to_t1.empty()) {
        T1PbrMaterial tm{};
        tm.base_color_factor[0] = fallback_color[0];
        tm.base_color_factor[1] = fallback_color[1];
        tm.base_color_factor[2] = fallback_color[2];
        tm.pbr_factors[0] = fallback_metal;
        tm.pbr_factors[1] = fallback_rough;
        default_mat = renderer.register_material(tm);
    }
    out.mat_id = default_mat;

    std::vector<ReifyVertex> verts;
    std::vector<uint32_t>    idxs;
    float min_y =  1e9f;
    float max_y = -1e9f;

    auto append_mesh = [&](int mesh_idx, const ae::geo::Mat4& world_m) {
        if (mesh_idx < 0 || static_cast<size_t>(mesh_idx) >= asset.meshes.size()) return;
        const auto& m = asset.meshes[static_cast<size_t>(mesh_idx)];
        for (const auto& prim : m.primitives) {
            const uint32_t base_v = static_cast<uint32_t>(verts.size());
            const uint32_t mat_id = (prim.materialIndex >= 0 &&
                                     static_cast<size_t>(prim.materialIndex) < gltf_mat_to_t1.size())
                                    ? gltf_mat_to_t1[static_cast<size_t>(prim.materialIndex)]
                                    : default_mat;
            for (size_t vi = 0; vi < prim.positions.size(); ++vi) {
                const auto wp = world_m.transformPoint(prim.positions[vi]);
                const auto wn = (vi < prim.normals.size())
                    ? world_m.transformNormal(prim.normals[vi])
                    : ae::geo::Vec3{0.0f, 1.0f, 0.0f};
                const float u = (vi < prim.uv0.size()) ? prim.uv0[vi].x : 0.0f;
                const float v = (vi < prim.uv0.size()) ? prim.uv0[vi].y : 0.0f;
                ReifyVertex rv = make_reify_vert(wp.x, wp.y, wp.z, wn.x, wn.y, wn.z, u, v, mat_id);
                if (vi < prim.tangents.size()) {
                    const auto wt = world_m.transformDir({prim.tangents[vi].x, prim.tangents[vi].y, prim.tangents[vi].z});
                    const Vec3 tn = norm3({wt.x, wt.y, wt.z});
                    rv.tangent[0] = tn.x; rv.tangent[1] = tn.y; rv.tangent[2] = tn.z; rv.tangent[3] = prim.tangents[vi].w;
                }
                min_y = std::min(min_y, wp.y);
                max_y = std::max(max_y, wp.y);
                verts.push_back(rv);
            }
            for (uint32_t ii : prim.indices) idxs.push_back(base_v + ii);
        }
    };

    if (!asset.drawInstances.empty()) {
        for (const auto& di : asset.drawInstances) append_mesh(di.meshIndex, di.worldMatrix);
    } else {
        for (size_t mi = 0; mi < asset.meshes.size(); ++mi) append_mesh(static_cast<int>(mi), ae::geo::Mat4::identity());
    }
    if (verts.empty() || idxs.empty()) return out;

    for (auto& v : verts) v.pos[1] -= min_y;
    out.height_m = std::max(max_y - min_y, 0.01f);
    out.verts    = static_cast<uint32_t>(verts.size());
    out.tris     = static_cast<uint32_t>(idxs.size() / 3u);
    out.mesh_id  = renderer.register_static_mesh(verts.data(), out.verts, idxs.data(), static_cast<uint32_t>(idxs.size()));
    out.ok       = (out.mesh_id != T1_INVALID_INDEX);
    return out;
}

struct PercentileStats {
    double mean   = 0.0;
    double median = 0.0;
    double p95    = 0.0;
    double p99    = 0.0;
    double max_v  = 0.0;
};

PercentileStats compute_percentiles(std::vector<double> vals) {
    PercentileStats s{};
    if (vals.empty()) return s;
    std::sort(vals.begin(), vals.end());
    s.mean = std::accumulate(vals.begin(), vals.end(), 0.0) / static_cast<double>(vals.size());
    auto at_p = [&](double q) {
        const size_t idx = std::min(vals.size() - 1u,
                                    static_cast<size_t>(std::floor(q * static_cast<double>(vals.size() - 1u))));
        return vals[idx];
    };
    s.median = at_p(0.50);
    s.p95    = at_p(0.95);
    s.p99    = at_p(0.99);
    s.max_v  = vals.back();
    return s;
}

// =========================================================================
// Shared High-Density Scene Assets (Built Once on CPU, Uploaded to Any Tier Renderer!)
// =========================================================================
struct CrowdPlacement {
    float    x = 0.0f;
    float    z = 0.0f;
    float    yaw = 0.0f;
    float    phase0 = 0.0f;
    float    crouch = 0.0f;
    uint32_t mat_variant = 0u;
    bool     occluded_rear = false;
};

struct PrebuiltSceneCpu {
    ae::scene::GroundField        ground;
    ae::geo::RiggedCharacter      rig_hero_a;
    ae::geo::RiggedCharacter      rig_hero_b;
    ae::geo::RiggedCharacter      rig_crowd;
    ae::scene::SkinnedActorInstance hero_a;
    ae::scene::SkinnedActorInstance hero_b;
    ae::scene::SkinnedActorInstance crowd_template;
    std::vector<CrowdPlacement>   crowd_placements; // 98 actors (+ 2 heroes = 100!)
    // Pre-computed 16-phase deterministic 32-bone dual-quaternion pose bank for 98 crowd actors (fast per-frame lookup!)
    std::vector<std::array<T1DualQuat, 32>> crowd_pose_bank;
    ae::ui::FontAtlas             font_atlas;
    bool                          ttf_loaded = false;
};

struct RegisteredSceneGpu {
    uint32_t m_stone = 0, m_slate = 0, m_basin = 0, m_plinth = 0, m_bronze = 0;
    uint32_t m_flame_warm = 0, m_flame_cool = 0, m_water = 0, m_glass = 0;
    uint32_t m_hero_a = 0, m_hero_b = 0;
    uint32_t m_crowd_vars[4] = {};

    uint32_t mesh_ground   = T1_INVALID_INDEX;
    uint32_t mesh_water    = T1_INVALID_INDEX;
    uint32_t mesh_column   = T1_INVALID_INDEX;
    uint32_t mesh_arch     = T1_INVALID_INDEX;
    uint32_t mesh_brazier  = T1_INVALID_INDEX;
    uint32_t mesh_sconce   = T1_INVALID_INDEX;
    uint32_t mesh_wall     = T1_INVALID_INDEX;
    uint32_t mesh_glass    = T1_INVALID_INDEX;
    uint32_t mesh_plinth   = T1_INVALID_INDEX;
    uint32_t mesh_urn      = T1_INVALID_INDEX;

    uint32_t mesh_hero_a   = T1_INVALID_INDEX;
    uint32_t mesh_hero_b   = T1_INVALID_INDEX;
    std::vector<uint32_t> mesh_crowd; // 98 cloned skinned mesh slots!

    ImportedGlb glb_cesium{}, glb_avocado{}, glb_box{};
    uint32_t unique_tris = 0u;
    uint32_t unique_meshlets = 0u;
};

PrebuiltSceneCpu build_cpu_scene(const std::string& font_path) {
    PrebuiltSceneCpu sc{};
    sc.ground     = ae::scene::GroundField::makeStandardCourse();
    sc.rig_hero_a = ae::scene::SkinnedActorInstance::buildStandardHighDetailHumanoid(144, 20000, 8);
    sc.rig_hero_b = ae::scene::SkinnedActorInstance::buildStandardHighDetailHumanoid(128, 17000, 8);
    sc.rig_crowd  = ae::scene::SkinnedActorInstance::buildStandardHighDetailHumanoid(88, 6400, 8);

    std::string err;
    if (!ae::scene::SkinnedActorInstance::createFromRiggedCharacter(kHeroActorAObjId, sc.rig_hero_a, sc.hero_a, err) ||
        !ae::scene::SkinnedActorInstance::createFromRiggedCharacter(kHeroActorBObjId, sc.rig_hero_b, sc.hero_b, err) ||
        !ae::scene::SkinnedActorInstance::createFromRiggedCharacter(100u, sc.rig_crowd, sc.crowd_template, err)) {
        std::fprintf(stderr, "[R2-B] Failed to build rigged actors: %s\n", err.c_str());
        std::exit(1);
    }

    // Build 32 distinct deterministic animation phases in crowd_pose_bank (32 bones each)
    sc.crowd_pose_bank.resize(32u);
    for (uint32_t p = 0u; p < 32u; ++p) {
        ae::scene::ActorLocomotionCmd cmd{};
        cmd.root_x        = 0.0f;
        cmd.root_z        = 0.0f;
        cmd.root_yaw_rad  = 0.0f;
        cmd.walk_phase    = static_cast<float>(p) / 32.0f;
        cmd.speed_mps     = 0.9f;
        cmd.crouch_weight = 0.08f + 0.16f * std::sin(static_cast<float>(p) * 0.4f);
        cmd.lock_left     = false;
        cmd.lock_right    = false;
        AeFootContactTelemetry ft{};
        sc.crowd_template.stepAndSkin(p, sc.ground, cmd, 1.0f / 60.0f, 6, ft);
        const auto& dqs = sc.crowd_template.boneDualQuats();
        for (size_t b = 0; b < 32u; ++b) {
            if (b < dqs.size()) {
                std::memcpy(sc.crowd_pose_bank[p][b].real, dqs[b].real, sizeof(float) * 4);
                std::memcpy(sc.crowd_pose_bank[p][b].dual, dqs[b].dual, sizeof(float) * 4);
            }
        }
    }

    // Place 98 formation skinned actors:
    // - 28 visible along left/right colonnade walkways & rear courtyard dais
    // - 36 visible in mid-distance sanctuary ranks flanking the water basin
    // - 34 behind the rear cloister occluder wall (z = 12..19m) to exercise 2-pass Hi-Z occlusion culling!
    sc.crowd_placements.reserve(98u);
    auto push_actor = [&](float x, float z, float yaw, uint32_t idx, bool rear) {
        CrowdPlacement cp{};
        cp.x             = x;
        cp.z             = z;
        cp.yaw           = yaw;
        cp.phase0        = static_cast<float>(idx * 7u % 32u);
        cp.crouch        = static_cast<float>(idx % 5u) * 0.05f;
        cp.mat_variant   = idx % 4u;
        cp.occluded_rear = rear;
        sc.crowd_placements.push_back(cp);
    };

    uint32_t idx = 0u;
    // Left & right colonnade honor guard (16 actors)
    for (int i = 0; i < 8; ++i) {
        const float z = 1.6f + static_cast<float>(i) * 1.15f;
        push_actor(-3.55f, z,  kPi * 0.52f, idx++, false);
        push_actor( 3.55f, z, -kPi * 0.52f, idx++, false);
    }
    // Outer colonnade aisles (16 actors)
    for (int i = 0; i < 8; ++i) {
        const float z = 2.0f + static_cast<float>(i) * 1.15f;
        push_actor(-5.95f, z, kPi - 0.15f, idx++, false);
        push_actor( 5.95f, z, kPi + 0.15f, idx++, false);
    }
    // Mid-rear sanctuary formation behind the water basin (32 actors in 4 rows x 8)
    for (int r = 0; r < 4; ++r) {
        const float z = 6.75f + static_cast<float>(r) * 0.78f;
        for (int c = 0; c < 8; ++c) {
            const float x = -3.15f + static_cast<float>(c) * 0.90f;
            push_actor(x, z, kPi + 0.12f * std::sin(static_cast<float>(c + r)), idx++, false);
        }
    }
    // Rear cloister formation behind solid occluder walls (34 actors -> genuine Hi-Z culling test!)
    for (int r = 0; r < 3 && sc.crowd_placements.size() < 98u; ++r) {
        const float z = 12.2f + static_cast<float>(r) * 1.85f;
        for (int c = 0; c < 12 && sc.crowd_placements.size() < 98u; ++c) {
            const float x = -5.5f + static_cast<float>(c) * 1.0f;
            push_actor(x, z, kPi, idx++, true);
        }
    }

    // Build UTF-8 Hangul MSDF Font Atlas
    const std::vector<std::string> ui_strings = {
        "Reify v0.1.0 · T1 래스터 (1080p)",
        "Reify v0.1.0 · T2 메시릿 + Hi-Z VisBuf (1080p)",
        "Reify v0.1.0 · T3 하이브리드 RT (1080p)",
        "Reify v0.1.0 · T3 하이브리드 RT (1440p → 4K 업스케일)",
        "동일 64B 정점 · 동일 장면 표 · 동일 shade() · 100명 32본 GPU DQS",
        "RQ 그림자 · 반해상도 1-Bounce GI · 반투명/수면 · Froxel 볼륨 · 한글 MSDF UI"
    };
    std::vector<uint32_t> cps;
    for (uint32_t cp = 0x20u; cp <= 0x7Eu; ++cp) cps.push_back(cp);
    for (const auto& s : ui_strings) {
        for (uint32_t cp : ae::ui::utf8_decode_all(s)) cps.push_back(cp);
    }
    std::sort(cps.begin(), cps.end());
    cps.erase(std::unique(cps.begin(), cps.end()), cps.end());

    ae::ui::FontAtlasConfig fcfg{};
    fcfg.atlas_width  = 1024u;
    fcfg.atlas_height = 1024u;
    fcfg.em_size_px   = 36.0f;
    fcfg.sdf_px_range = 4.0f;
    fcfg.gutter_px    = 2u;
    fcfg.format       = ae::ui::AtlasFormat::MSDF_RGB8;
    sc.ttf_loaded = sc.font_atlas.build_from_ttf_file(font_path, cps, fcfg);
    return sc;
}

RegisteredSceneGpu upload_scene_to_renderer(T1Renderer& renderer, const PrebuiltSceneCpu& sc,
                                            const std::string& samples_dir) {
    RegisteredSceneGpu g{};

    renderer.upload_ui_font_atlas_rgb8(0u, sc.font_atlas.pixels().data(),
                                       sc.font_atlas.width(), sc.font_atlas.height(), "hangul_msdf");

    auto reg_mat = [&](float r, float gr, float b, float metal, float rough,
                       uint32_t flags = T1_MAT_FLAG_MICRO_DETAIL,
                       float detail_s = 2.4f, float detail_str = 0.22f,
                       float er = 0.0f, float eg = 0.0f, float eb = 0.0f, float alpha = 1.0f) {
        T1PbrMaterial m{};
        m.base_color_factor[0] = r; m.base_color_factor[1] = gr; m.base_color_factor[2] = b; m.base_color_factor[3] = alpha;
        m.pbr_factors[0] = metal; m.pbr_factors[1] = rough; m.pbr_factors[2] = 1.0f; m.pbr_factors[3] = 1.0f;
        m.emissive_alpha[0] = er; m.emissive_alpha[1] = eg; m.emissive_alpha[2] = eb; m.emissive_alpha[3] = 0.5f;
        m.flags = flags; m.detail_scale = detail_s; m.detail_strength = detail_str;
        return renderer.register_material(m);
    };

    // Architectural & PBR materials (data-driven, dramatic contrast for GI & RT reflections!)
    g.m_stone      = reg_mat(0.56f, 0.50f, 0.42f, 0.04f, 0.68f, T1_MAT_FLAG_MICRO_DETAIL, 2.6f, 0.26f);
    g.m_slate      = reg_mat(0.20f, 0.23f, 0.28f, 0.10f, 0.48f, T1_MAT_FLAG_MICRO_DETAIL, 2.8f, 0.24f);
    g.m_basin      = reg_mat(0.14f, 0.22f, 0.24f, 0.06f, 0.52f, T1_MAT_FLAG_MICRO_DETAIL, 3.0f, 0.22f);
    g.m_plinth     = reg_mat(0.64f, 0.56f, 0.46f, 0.05f, 0.54f, T1_MAT_FLAG_MICRO_DETAIL, 2.4f, 0.22f);
    g.m_bronze     = reg_mat(0.62f, 0.44f, 0.24f, 0.86f, 0.28f, T1_MAT_FLAG_MICRO_DETAIL, 3.2f, 0.14f);
    g.m_flame_warm = reg_mat(1.00f, 0.58f, 0.20f, 0.00f, 0.35f, 0u, 1.0f, 0.0f, 8.5f, 3.4f, 0.85f);
    g.m_flame_cool = reg_mat(0.32f, 0.78f, 1.00f, 0.00f, 0.25f, 0u, 1.0f, 0.0f, 1.1f, 4.2f, 8.0f);
    g.m_water      = reg_mat(0.08f, 0.22f, 0.28f, 0.04f, 0.06f, T1_MAT_FLAG_WATER | T1_MAT_FLAG_DOUBLE_SIDED, 1.0f, 0.0f, 0, 0, 0, 0.82f);
    g.m_glass      = reg_mat(0.34f, 0.76f, 0.90f, 0.05f, 0.08f, T1_MAT_FLAG_TRANSLUCENT | T1_MAT_FLAG_DOUBLE_SIDED, 1.0f, 0.0f, 0.06f, 0.18f, 0.24f, 0.36f);

    // Distinct character armor/cloth materials (rich color contrast for 1-bounce GI bounce!)
    g.m_hero_a        = reg_mat(0.16f, 0.38f, 0.74f, 0.76f, 0.26f, T1_MAT_FLAG_MICRO_DETAIL, 3.2f, 0.16f);
    g.m_hero_b        = reg_mat(0.80f, 0.28f, 0.16f, 0.28f, 0.38f, T1_MAT_FLAG_MICRO_DETAIL, 2.8f, 0.18f);
    g.m_crowd_vars[0] = reg_mat(0.24f, 0.44f, 0.62f, 0.52f, 0.36f, T1_MAT_FLAG_MICRO_DETAIL, 2.8f, 0.16f);
    g.m_crowd_vars[1] = reg_mat(0.68f, 0.32f, 0.20f, 0.22f, 0.46f, T1_MAT_FLAG_MICRO_DETAIL, 2.8f, 0.16f);
    g.m_crowd_vars[2] = reg_mat(0.32f, 0.52f, 0.36f, 0.18f, 0.52f, T1_MAT_FLAG_MICRO_DETAIL, 2.8f, 0.16f);
    g.m_crowd_vars[3] = reg_mat(0.72f, 0.58f, 0.34f, 0.65f, 0.32f, T1_MAT_FLAG_MICRO_DETAIL, 2.8f, 0.16f);

    auto reg_mesh = [&](const std::vector<ReifyVertex>& v, const std::vector<uint32_t>& idx) {
        g.unique_tris += static_cast<uint32_t>(idx.size() / 3u);
        return renderer.register_static_mesh(v.data(), static_cast<uint32_t>(v.size()),
                                             idx.data(), static_cast<uint32_t>(idx.size()));
    };

    std::vector<ReifyVertex> v;
    std::vector<uint32_t>    i;

    build_sanctuary_ground_mesh(sc.ground, g.m_stone, g.m_slate, g.m_basin, v, i);
    g.mesh_ground = reg_mesh(v, i);

    build_water_plane_mesh(g.m_water, v, i);
    g.mesh_water = reg_mesh(v, i);

    v.clear(); i.clear();
    append_fluted_column(v, i, 0.34f, 4.4f, 28, 12, g.m_plinth, g.m_slate);
    g.mesh_column = reg_mesh(v, i);

    v.clear(); i.clear();
    append_arch_span(v, i, 2.4f, 4.25f, 1.05f, 0.58f, 10, g.m_plinth);
    g.mesh_arch = reg_mesh(v, i);

    v.clear(); i.clear();
    append_brazier(v, i, g.m_bronze, g.m_flame_warm);
    g.mesh_brazier = reg_mesh(v, i);

    v.clear(); i.clear();
    append_brazier(v, i, g.m_bronze, g.m_flame_cool);
    g.mesh_sconce = reg_mesh(v, i);

    v.clear(); i.clear();
    append_box(v, i, {0.0f, 2.25f, 0.0f}, {5.4f, 2.25f, 0.32f}, g.m_slate, 0.35f);
    append_box(v, i, {0.0f, 4.60f, 0.0f}, {5.6f, 0.16f, 0.44f}, g.m_plinth, 0.35f);
    g.mesh_wall = reg_mesh(v, i);

    v.clear(); i.clear();
    append_box(v, i, {0.0f, 1.35f, 0.0f}, {0.92f, 1.35f, 0.045f}, g.m_glass, 0.5f);
    g.mesh_glass = reg_mesh(v, i);

    v.clear(); i.clear();
    append_box(v, i, {0.0f, 0.28f, 0.0f}, {0.42f, 0.28f, 0.42f}, g.m_plinth, 0.8f);
    append_box(v, i, {0.0f, 0.59f, 0.0f}, {0.48f, 0.04f, 0.48f}, g.m_slate, 0.8f);
    g.mesh_plinth = reg_mesh(v, i);

    v.clear(); i.clear();
    append_dense_urn(v, i, g.m_bronze, 22, 32);
    g.mesh_urn = reg_mesh(v, i);

    // Register 2 Hero Skinned Actors + 1 Crowd Base + 97 Clones = 100 GPU DQS Skinned Actors!
    const auto bind_a = make_skin_bind_verts(sc.rig_hero_a, g.m_hero_a);
    const auto bind_b = make_skin_bind_verts(sc.rig_hero_b, g.m_hero_b);
    const auto bind_c = make_skin_bind_verts(sc.rig_crowd,  g.m_crowd_vars[0]);

    g.mesh_hero_a = renderer.register_skinned_mesh(
        bind_a.data(), static_cast<uint32_t>(bind_a.size()),
        sc.rig_hero_a.bodyMesh.indices.data(), static_cast<uint32_t>(sc.rig_hero_a.bodyMesh.indices.size()), 32u);
    g.mesh_hero_b = renderer.register_skinned_mesh(
        bind_b.data(), static_cast<uint32_t>(bind_b.size()),
        sc.rig_hero_b.bodyMesh.indices.data(), static_cast<uint32_t>(sc.rig_hero_b.bodyMesh.indices.size()), 32u);
    g.unique_tris += static_cast<uint32_t>(sc.rig_hero_a.bodyMesh.indices.size() / 3u);
    g.unique_tris += static_cast<uint32_t>(sc.rig_hero_b.bodyMesh.indices.size() / 3u);

    const uint32_t crowd_base = renderer.register_skinned_mesh(
        bind_c.data(), static_cast<uint32_t>(bind_c.size()),
        sc.rig_crowd.bodyMesh.indices.data(), static_cast<uint32_t>(sc.rig_crowd.bodyMesh.indices.size()), 32u);
    g.unique_tris += static_cast<uint32_t>(sc.rig_crowd.bodyMesh.indices.size() / 3u);

    g.mesh_crowd.reserve(98u);
    g.mesh_crowd.push_back(crowd_base);
    for (uint32_t k = 1u; k < 98u; ++k) {
        g.mesh_crowd.push_back(renderer.clone_skinned_mesh_slot(crowd_base));
    }

    // Load real external Khronos GLB assets into the exact same unified 64B ReifyVertex buffer!
    if (!samples_dir.empty()) {
        const float c_cesium[3]  = {0.74f, 0.76f, 0.70f};
        const float c_avocado[3] = {0.32f, 0.56f, 0.24f};
        const float c_box[3]     = {0.88f, 0.88f, 0.88f};
        if (fs::exists(fs::path(samples_dir) / "CesiumMan.glb")) {
            g.glb_cesium = load_external_glb(renderer, (fs::path(samples_dir) / "CesiumMan.glb").string(), c_cesium, 0.55f, 0.08f);
            g.unique_tris += g.glb_cesium.tris;
        }
        if (fs::exists(fs::path(samples_dir) / "Avocado.glb")) {
            g.glb_avocado = load_external_glb(renderer, (fs::path(samples_dir) / "Avocado.glb").string(), c_avocado, 0.42f, 0.02f);
            g.unique_tris += g.glb_avocado.tris;
        }
        if (fs::exists(fs::path(samples_dir) / "BoxTextured.glb")) {
            g.glb_box = load_external_glb(renderer, (fs::path(samples_dir) / "BoxTextured.glb").string(), c_box, 0.48f, 0.05f);
            g.unique_tris += g.glb_box.tris;
        }
    }

    g.unique_meshlets = renderer.unique_meshlet_count();
    return g;
}

T1SceneAtmosphere make_sanctuary_atmosphere() {
    T1SceneAtmosphere atm{};
    // Dramatic golden-hour warm sun vs cool slate twilight sky (zero hardcoded constants in engine/modules/gfx!)
    atm.sky_horizon[0]     = 0.44f; atm.sky_horizon[1]     = 0.34f; atm.sky_horizon[2]     = 0.28f;
    atm.cloud_strength     = 0.20f;
    atm.sky_zenith[0]      = 0.05f; atm.sky_zenith[1]      = 0.10f; atm.sky_zenith[2]      = 0.21f;
    atm.sun_disc_strength  = 1.25f;
    atm.fog_color[0]       = 0.24f; atm.fog_color[1]       = 0.22f; atm.fog_color[2]       = 0.24f;
    atm.fog_density        = 0.0038f;
    atm.ambient_ground[0]  = 0.045f; atm.ambient_ground[1] = 0.040f; atm.ambient_ground[2] = 0.040f;
    atm.ambient_sky[0]     = 0.105f; atm.ambient_sky[1]    = 0.135f; atm.ambient_sky[2]    = 0.210f;
    atm.exposure           = 1.08f;
    atm.sscs_length_m      = 0.38f;
    atm.sscs_thickness     = 0.08f;
    atm.sscs_strength      = 0.88f;
    atm.csm_splits[0]      = 7.0f;  atm.csm_splits[1]      = 19.0f; atm.csm_splits[2]      = 58.0f;
    atm.csm_bias           = 0.0007f;
    atm.vol_scattering     = 0.0062f;
    atm.vol_anisotropy     = 0.72f;
    atm.vol_max_dist       = 42.0f;
    atm.gi_strength        = 0.82f;
    atm.sun_angular_rad    = 0.020f;
    atm.water_ior          = 1.333f;
    atm.water_absorption[0]= 0.45f; atm.water_absorption[1]= 0.16f; atm.water_absorption[2]= 0.08f;
    atm.water_wave_scale   = 2.8f;
    atm.water_wave_strength= 0.12f;
    atm.sharpen_strength   = 0.16f;
    return atm;
}

void attach_hangul_expander(T1FrameRecorder& rec, const ae::ui::FontAtlas& atlas, uint32_t out_w, uint32_t out_h) {
    rec.set_text_expander([&atlas, out_w, out_h](const AeFrame2DTextV3& desc, const char* utf8_bytes,
                                                 std::vector<T1UiDrawCmdGpu>& out_cmds) {
        ae::ui::AeUiDrawList dl;
        dl.clear(out_w, out_h, 1.0f);
        const ae::ui::AeUiRect clip{0.0f, 0.0f, static_cast<float>(out_w), static_cast<float>(out_h)};
        dl.push_2d_text_utf8(atlas, desc.elem_id, 10,
                             desc.x, desc.y, desc.font_px, clip, desc.color_rgba8,
                             std::string_view(utf8_bytes, desc.text_byte_len));
        for (const auto& c : dl.commands) {
            T1UiDrawCmdGpu gc{};
            gc.kind             = c.kind;
            gc.flags            = (atlas.format() == ae::ui::AtlasFormat::MSDF_RGB8)
                                      ? T1_UI_FLAG_MSDF_RGB8 : T1_UI_FLAG_SDF_R8;
            gc.texture_id       = 0u;
            gc.color_rgba8      = c.color_rgba8;
            gc.rect[0]          = c.rect.x; gc.rect[1] = c.rect.y; gc.rect[2] = c.rect.w; gc.rect[3] = c.rect.h;
            gc.clip_rect[0]     = c.clip_rect.x; gc.clip_rect[1] = c.clip_rect.y; gc.clip_rect[2] = c.clip_rect.w; gc.clip_rect[3] = c.clip_rect.h;
            gc.uv_rect[0]       = c.uv_rect.x; gc.uv_rect[1] = c.uv_rect.y; gc.uv_rect[2] = c.uv_rect.w; gc.uv_rect[3] = c.uv_rect.h;
            gc.sdf_px_range     = c.sdf_px_range;
            gc.extra[0]         = static_cast<float>(atlas.width());
            gc.extra[1]         = static_cast<float>(atlas.height());
            out_cmds.push_back(gc);
        }
    });
}

void record_high_density_frame(
    T1FrameRecorder& rec,
    const PrebuiltSceneCpu& sc,
    const RegisteredSceneGpu& g,
    const ae::scene::SkinnedActorInstance& hero_a,
    const ae::scene::SkinnedActorInstance& hero_b,
    const AeFrameCameraV3& cam,
    uint32_t frame_step,
    const std::string& hud_title,
    bool show_ui,
    bool char_shadows_on,
    float hero_a_y_offset = 0.0f) {

    const uint32_t ui_w = (cam.width > 0u) ? cam.width : 1920u;
    const uint32_t ui_h = (cam.height > 0u) ? cam.height : 1080u;
    rec.reset(ui_w, ui_h);
    rec.set_atmosphere(make_sanctuary_atmosphere());
    rec.set_time_sec(static_cast<float>(frame_step) * (1.0f / 60.0f));
    rec.set_character_shadows_enabled(char_shadows_on);
    rec.set_csm_enabled(true);
    rec.set_sscs_enabled(true);

    AeFrameRecorderV3 v3 = rec.make_v3_table();
    v3.set_camera(&rec, &cam);

    auto push_inst = [&](uint32_t obj_id, uint32_t mesh_id, uint32_t mat_override,
                         const float m[16], uint32_t flags, uint32_t skin_off = T1_INVALID_INDEX) {
        if (mesh_id == T1_INVALID_INDEX) return;
        AeFrameInstance3DV3 inst{};
        inst.instance_id      = obj_id;
        inst.mesh_id          = mesh_id;
        inst.material_id      = mat_override;
        inst.flags            = flags;
        inst.skin_pose_offset = skin_off;
        std::memcpy(inst.transform,      m, sizeof(float) * 16);
        std::memcpy(inst.prev_transform, m, sizeof(float) * 16);
        v3.push_instance_3d(&rec, &inst);
    };

    float id_m[16];
    write_identity_mat4(id_m);
    const uint32_t f_static = T1_INST_FLAG_CAST_SHADOW | T1_INST_FLAG_RECEIVE_SHADOW;
    const uint32_t f_actor  = T1_INST_FLAG_CAST_SHADOW | T1_INST_FLAG_RECEIVE_SHADOW | T1_INST_FLAG_IS_ACTOR;

    // 1. Courtyard Terrain + Reflective Water Basin
    push_inst(kTerrainObjectId, g.mesh_ground, T1_INVALID_INDEX, id_m, f_static | T1_INST_FLAG_IS_TERRAIN);
    push_inst(2u, g.mesh_water, g.m_water, id_m, T1_INST_FLAG_RECEIVE_SHADOW);

    // 2. Fluted Colonnade Pillars & Pointed Arches (Left & Right x = +/-4.75m, z = 0.8..10.4m)
    uint32_t oid = 100u;
    float trs[16];
    for (int i = 0; i < 5; ++i) {
        const float z = 0.8f + static_cast<float>(i) * 2.4f;
        write_trs_mat4(trs, -4.75f, 0.0f, z, 0.0f, 1.0f);
        push_inst(oid++, g.mesh_column, T1_INVALID_INDEX, trs, f_static);
        write_trs_mat4(trs,  4.75f, 0.0f, z, 0.0f, 1.0f);
        push_inst(oid++, g.mesh_column, T1_INVALID_INDEX, trs, f_static);
        if (i < 4) {
            const float zm = z + 1.2f;
            write_trs_mat4(trs, -4.75f, 0.0f, zm, 0.0f, 1.0f);
            push_inst(oid++, g.mesh_arch, T1_INVALID_INDEX, trs, f_static);
            write_trs_mat4(trs,  4.75f, 0.0f, zm, 0.0f, 1.0f);
            push_inst(oid++, g.mesh_arch, T1_INVALID_INDEX, trs, f_static);
        }
    }

    // 3. Rear Cloister Occluder Walls (z = 10.6m, non-overlapping butt joint at x=0!) + Dense Occluded Relics Behind
    write_trs_mat4(trs, -5.4f, 0.0f, 10.6f, 0.0f, 1.0f);
    push_inst(oid++, g.mesh_wall, T1_INVALID_INDEX, trs, f_static);
    write_trs_mat4(trs,  5.4f, 0.0f, 10.6f, 0.0f, 1.0f);
    push_inst(oid++, g.mesh_wall, T1_INVALID_INDEX, trs, f_static);
    write_trs_mat4(trs,  0.0f, 0.0f, 11.6f, 0.0f, 0.72f);
    push_inst(oid++, g.mesh_wall, T1_INVALID_INDEX, trs, f_static);

    // 48 Dense Bronze Urns behind the occluder walls (60K+ occluded tris for honest Hi-Z cull verification!)
    for (int r = 0; r < 4; ++r) {
        const float z = 12.8f + static_cast<float>(r) * 1.65f;
        for (int c = 0; c < 12; ++c) {
            const float x = -5.5f + static_cast<float>(c) * 1.0f;
            write_trs_mat4(trs, x, 0.0f, z, static_cast<float>(c) * 0.4f, 1.0f);
            push_inst(oid++, g.mesh_urn, g.m_bronze, trs, f_static);
        }
    }

    // 4. Emissive Warm Braziers & Cool Sconces flanking the water basin & colonnade
    const Vec3 warm_braziers[6] = {
        {-2.65f, 0.0f, 2.75f}, { 2.65f, 0.0f, 2.75f},
        {-2.65f, 0.0f, 6.20f}, { 2.65f, 0.0f, 6.20f},
        {-4.05f, 0.0f, 4.45f}, { 4.05f, 0.0f, 4.45f}
    };
    for (const auto& bp : warm_braziers) {
        write_trs_mat4(trs, bp.x, bp.y, bp.z, 0.0f, 1.0f);
        push_inst(oid++, g.mesh_brazier, T1_INVALID_INDEX, trs, f_static);
    }
    const Vec3 cool_sconces[4] = {
        {-4.05f, 0.0f, 2.00f}, { 4.05f, 0.0f, 2.00f},
        {-4.05f, 0.0f, 7.60f}, { 4.05f, 0.0f, 7.60f}
    };
    for (const auto& sp : cool_sconces) {
        write_trs_mat4(trs, sp.x, sp.y, sp.z, 0.0f, 0.86f);
        push_inst(oid++, g.mesh_sconce, T1_INVALID_INDEX, trs, f_static);
    }

    // 5. Translucent Glass Screens flanking the reflective basin (T3-d forward translucent pass!)
    write_trs_mat4(trs, -2.65f, 0.0f, 4.45f, kPi * 0.5f, 1.0f);
    push_inst(oid++, g.mesh_glass, g.m_glass, trs, T1_INST_FLAG_RECEIVE_SHADOW);
    write_trs_mat4(trs,  2.65f, 0.0f, 4.45f, kPi * 0.5f, 1.0f);
    push_inst(oid++, g.mesh_glass, g.m_glass, trs, T1_INST_FLAG_RECEIVE_SHADOW);

    // 6. External Khronos GLB Assets on Carved Pedestals in foreground
    write_trs_mat4(trs, 0.0f, 0.0f, 2.05f, 0.0f, 1.0f);
    push_inst(oid++, g.mesh_plinth, T1_INVALID_INDEX, trs, f_static);
    if (g.glb_avocado.ok) {
        const float s = 0.58f / g.glb_avocado.height_m;
        write_trs_mat4(trs, 0.0f, 0.63f, 2.05f, 0.45f, s);
        push_inst(oid++, g.glb_avocado.mesh_id, T1_INVALID_INDEX, trs, f_static);
    }
    if (g.glb_cesium.ok) {
        const float s = 1.68f / g.glb_cesium.height_m;
        write_trs_mat4(trs, -3.15f, 0.0f, 1.65f, kPi - 0.35f, s);
        push_inst(oid++, g.glb_cesium.mesh_id, T1_INVALID_INDEX, trs, f_static);
    }
    if (g.glb_box.ok) {
        const float s = 0.66f / g.glb_box.height_m;
        write_trs_mat4(trs, 2.85f, 0.0f, 1.55f, 0.42f, s);
        push_inst(oid++, g.glb_box.mesh_id, T1_INVALID_INDEX, trs, f_static);
    }

    // 7. 100 GPU-Skinned 32-Bone DQS Actors (2 Grounded Heroes + 98 Formation Actors!)
    auto push_hero_bones = [&](const ae::scene::SkinnedActorInstance& act) -> uint32_t {
        const auto& dqs = act.boneDualQuats();
        std::array<T1DualQuat, 32> buf{};
        for (size_t b = 0; b < 32u && b < dqs.size(); ++b) {
            std::memcpy(buf[b].real, dqs[b].real, sizeof(float) * 4);
            std::memcpy(buf[b].dual, dqs[b].dual, sizeof(float) * 4);
        }
        return rec.push_skin_pose(buf.data(), buf.data(), 32u);
    };

    const uint32_t bone_ha = push_hero_bones(hero_a);
    const uint32_t bone_hb = push_hero_bones(hero_b);
    float m_ha[16];
    write_trs_mat4(m_ha, 0.0f, hero_a_y_offset, 0.0f, 0.0f, 1.0f);
    push_inst(kHeroActorAObjId, g.mesh_hero_a, g.m_hero_a, m_ha, f_actor, bone_ha);
    push_inst(kHeroActorBObjId, g.mesh_hero_b, g.m_hero_b, id_m, f_actor, bone_hb);

    for (size_t k = 0; k < sc.crowd_placements.size() && k < g.mesh_crowd.size(); ++k) {
        const auto& cp = sc.crowd_placements[k];
        const uint32_t cur_p  = (static_cast<uint32_t>(cp.phase0) + frame_step) & 31u;
        const uint32_t prev_p = (frame_step > 0u) ? ((static_cast<uint32_t>(cp.phase0) + frame_step - 1u) & 31u) : cur_p;
        const uint32_t boff   = rec.push_skin_pose(sc.crowd_pose_bank[cur_p].data(),
                                                   sc.crowd_pose_bank[prev_p].data(), 32u);
        const auto gs = sc.ground.sample_ground(cp.x, cp.z);
        write_trs_mat4(trs, cp.x, gs.height, cp.z, cp.yaw, 1.0f);
        push_inst(2000u + static_cast<uint32_t>(k), g.mesh_crowd[k], g.m_crowd_vars[cp.mat_variant],
                  trs, f_actor, boff);
    }

    // 8. 28 Dynamic Lights (1 Dramatic Low-Angle Golden Sun + 27 Warm/Cool Point Lights)
    {
        AeFrameLightV3 sun{};
        sun.light_type   = 0u;
        sun.direction[0] = -0.62f; sun.direction[1] = -0.44f; sun.direction[2] = -0.65f;
        sun.color[0]     = 1.00f;  sun.color[1]     = 0.85f;  sun.color[2]     = 0.65f;
        sun.intensity    = 5.6f;
        v3.push_light(&rec, &sun);
    }
    const float flicker = 1.0f + 0.04f * std::sin(static_cast<float>(frame_step) * 0.25f);
    for (int i = 0; i < 6; ++i) {
        AeFrameLightV3 pl{};
        pl.light_type  = 1u;
        pl.position[0] = warm_braziers[i].x;
        pl.position[1] = 1.48f;
        pl.position[2] = warm_braziers[i].z;
        pl.radius      = 0.25f;
        pl.range       = 8.0f;
        pl.color[0]    = 1.00f; pl.color[1] = 0.56f; pl.color[2] = 0.22f;
        pl.intensity   = 8.5f * flicker;
        v3.push_light(&rec, &pl);
    }
    for (int i = 0; i < 4; ++i) {
        AeFrameLightV3 pl{};
        pl.light_type  = 1u;
        pl.position[0] = cool_sconces[i].x;
        pl.position[1] = 1.38f;
        pl.position[2] = cool_sconces[i].z;
        pl.radius      = 0.22f;
        pl.range       = 7.0f;
        pl.color[0]    = 0.34f; pl.color[1] = 0.78f; pl.color[2] = 1.00f;
        pl.intensity   = 6.5f;
        v3.push_light(&rec, &pl);
    }
    // 17 Colonnade & Sanctuary Fill Lights (total = 28 dynamic lights!)
    for (int i = 0; i < 17; ++i) {
        const float side = (i % 2 == 0) ? -4.2f : 4.2f;
        const float z    = 1.8f + static_cast<float>(i / 2) * 1.45f;
        AeFrameLightV3 pl{};
        pl.light_type  = 1u;
        pl.position[0] = (i == 16) ? 0.0f : side;
        pl.position[1] = (i == 16) ? 3.2f : 3.4f;
        pl.position[2] = (i == 16) ? 4.5f : z;
        pl.radius      = 0.3f;
        pl.range       = 6.2f;
        if (i % 3 == 0) {
            pl.color[0] = 1.00f; pl.color[1] = 0.72f; pl.color[2] = 0.42f;
            pl.intensity = 2.6f;
        } else {
            pl.color[0] = 0.45f; pl.color[1] = 0.68f; pl.color[2] = 0.98f;
            pl.intensity = 2.1f;
        }
        v3.push_light(&rec, &pl);
    }

    // 9. Clean, Minimal UTF-8 Hangul MSDF UI Overlay (0xAABBGGRR byte order, auto-scaled for 1080p & 4K!)
    if (show_ui) {
        const float s = static_cast<float>(ui_h) / 1080.0f;
        AeFrame2DRectV3 panel{};
        panel.x                = 24.0f * s;
        panel.y                = 20.0f * s;
        panel.w                = 700.0f * s;
        panel.h                = 118.0f * s;
        panel.fill_rgba8       = 0xD822160Cu; // dark slate (R=0x0C, G=0x16, B=0x22, A=0xD8)
        panel.border_rgba8     = 0xCCF7C34Fu; // sky cyan   (R=0x4F, G=0xC3, B=0xF7, A=0xCC)
        panel.border_px        = 1.5f * s;
        panel.corner_radius_px = 10.0f * s;
        v3.push_2d_rect(&rec, &panel);

        auto push_text = [&](uint32_t id, float x, float y, float px, uint32_t col, const std::string& txt) {
            AeFrame2DTextV3 td{};
            td.elem_id       = id;
            td.x             = x * s;
            td.y             = y * s;
            td.font_px       = px * s;
            td.color_rgba8   = col;
            td.text_byte_len = static_cast<uint32_t>(txt.size());
            v3.push_2d_text_utf8(&rec, &td, txt.c_str());
        };

        push_text(1u, 42.0f, 50.0f, 24.0f, 0xFFFFFAF5u, hud_title);
        push_text(2u, 42.0f, 82.0f, 16.5f, 0xFFF8D4A8u,
                  "동일 64B 정점 · 동일 장면 표 · 동일 shade() · 100명 32본 GPU DQS");
        push_text(3u, 42.0f, 108.0f, 15.5f, 0xFF8AD0FFu,
                  "RQ 그림자 · 반해상도 1-Bounce GI · 반투명/수면 · Froxel 볼륨 · 한글 MSDF UI");
    }
}

// Downsample RGBA8 buffer cleanly with 2x2 / bilinear box filter to build side-by-side comparison sheets!
void blit_resized_panel(const std::vector<uint8_t>& src, uint32_t sw, uint32_t sh,
                        std::vector<uint8_t>& dst, uint32_t dw, uint32_t dh,
                        uint32_t ox, uint32_t oy, uint32_t pw, uint32_t ph) {
    for (uint32_t y = 0; y < ph; ++y) {
        const float fy = (static_cast<float>(y) + 0.5f) * static_cast<float>(sh) / static_cast<float>(ph) - 0.5f;
        const uint32_t y0 = static_cast<uint32_t>(std::clamp(static_cast<int>(std::floor(fy)), 0, static_cast<int>(sh) - 1));
        const uint32_t y1 = std::min(y0 + 1u, sh - 1u);
        const float wy = std::clamp(fy - static_cast<float>(y0), 0.0f, 1.0f);
        for (uint32_t x = 0; x < pw; ++x) {
            const float fx = (static_cast<float>(x) + 0.5f) * static_cast<float>(sw) / static_cast<float>(pw) - 0.5f;
            const uint32_t x0 = static_cast<uint32_t>(std::clamp(static_cast<int>(std::floor(fx)), 0, static_cast<int>(sw) - 1));
            const uint32_t x1 = std::min(x0 + 1u, sw - 1u);
            const float wx = std::clamp(fx - static_cast<float>(x0), 0.0f, 1.0f);

            const uint8_t* p00 = &src[(y0 * sw + x0) * 4u];
            const uint8_t* p10 = &src[(y0 * sw + x1) * 4u];
            const uint8_t* p01 = &src[(y1 * sw + x0) * 4u];
            const uint8_t* p11 = &src[(y1 * sw + x1) * 4u];
            uint8_t* out = &dst[((oy + y) * dw + (ox + x)) * 4u];
            for (int c = 0; c < 3; ++c) {
                const float v0 = p00[c] * (1.0f - wx) + p10[c] * wx;
                const float v1 = p01[c] * (1.0f - wx) + p11[c] * wx;
                out[c] = static_cast<uint8_t>(std::clamp(std::lround(v0 * (1.0f - wy) + v1 * wy), 0L, 255L));
            }
            out[3] = 255u;
        }
    }
    (void)dh;
}

struct BenchSummary {
    std::string     label;
    uint32_t        render_w = 0, render_h = 0, out_w = 0, out_h = 0;
    uint32_t        samples  = 0;
    PercentileStats total_gpu_ms{};
    double          skin_ms = 0, csm_ms = 0, blas_tlas_ms = 0, hiz_visbuf_ms = 0, resolve_ms = 0;
    double          rq_shadow_ms = 0, rq_gi_ms = 0, froxel_ms = 0, shade_ms = 0, translucent_ms = 0;
    double          taa_upscale_ms = 0, ui_ms = 0, copy_ms = 0;
    uint32_t        draw_count = 0, total_tris = 0, unique_tris = 0, unique_meshlets = 0;
    uint32_t        total_meshlets = 0, visible_meshlets = 0, visible_tris = 0;
    uint32_t        frustum_culled = 0, cone_culled = 0, hiz_culled = 0, hiz_disocc = 0;
    uint32_t        skinned_actors = 0, active_lights = 0, nan_inf_total = 0;
    VramBreakdown   vram{};
};

BenchSummary run_tier_benchmark(
    const PrebuiltSceneCpu& sc,
    const std::string& samples_dir,
    const std::string& label,
    QualityTier tier,
    uint32_t render_w, uint32_t render_h,
    uint32_t out_w, uint32_t out_h,
    uint32_t bench_n,
    const AeFrameCameraV3& base_cam,
    const ae::scene::SkinnedActorInstance& hero_a,
    const ae::scene::SkinnedActorInstance& hero_b,
    const std::string& hud_title) {

    BenchSummary bs{};
    bs.label = label;
    bs.render_w = render_w; bs.render_h = render_h;
    bs.out_w = out_w; bs.out_h = out_h;
    bs.samples = bench_n;

    T1DeviceConfig dcfg{};
    dcfg.enable_validation  = false; // Pure driver performance measurement!
    dcfg.enable_mesh_shader = (tier >= QualityTier::T2);
    dcfg.enable_ray_query   = (tier >= QualityTier::T3);
    dcfg.frames_in_flight   = 2u;
    dcfg.app_name           = "ae_r2b_bench";

    T1VulkanDevice dev;
    std::string err;
    if (!dev.init(dcfg, err)) {
        std::fprintf(stderr, "[R2-B][%s] Device init failed: %s\n", label.c_str(), err.c_str());
        std::exit(1);
    }

    T1RendererConfig rcfg{};
    rcfg.width               = render_w;
    rcfg.height              = render_h;
    rcfg.output_width        = out_w;
    rcfg.output_height       = out_h;
    rcfg.max_tier            = tier;
    rcfg.active_tier         = tier;
    rcfg.csm_resolution      = 2048u;
    rcfg.max_vertices        = 655360u;
    rcfg.max_indices         = 1048576u;
    rcfg.max_skin_bind_verts = 65536u;
    rcfg.max_skin_out_verts  = 524288u;
    rcfg.max_bones_total     = 4096u;
    rcfg.max_instances       = 1024u;
    rcfg.max_materials       = 256u;
    rcfg.max_meshlets        = 131072u;
    rcfg.max_meshlet_verts   = 4194304u;
    rcfg.max_meshlet_tris    = 4194304u;
    rcfg.max_global_meshlets = 524288u;

    T1Renderer renderer;
    if (!renderer.init(dev, rcfg, err)) {
        std::fprintf(stderr, "[R2-B][%s] Renderer init failed: %s\n", label.c_str(), err.c_str());
        std::exit(1);
    }
    renderer.set_compute_sha256_on_readback(false); // Include full GPU vkCmdCopyImageToBuffer without CPU SHA-256 bottleneck!

    const RegisteredSceneGpu g = upload_scene_to_renderer(renderer, sc, samples_dir);
    bs.unique_tris     = g.unique_tris;
    bs.unique_meshlets = g.unique_meshlets;
    bs.vram            = renderer.vram_breakdown();

    T1FrameRecorder rec;
    attach_hangul_expander(rec, sc.font_atlas, out_w, out_h);

    AeFrameCameraV3 cam = base_cam;
    cam.width  = out_w;
    cam.height = out_h;
    cam.aspect = static_cast<float>(out_w) / static_cast<float>(out_h);

    // Warmup frames (converge Hi-Z & SVGF/TAA history!)
    const uint32_t warmup = 24u;
    T1FrameStats st{};
    for (uint32_t f = 0; f < warmup; ++f) {
        record_high_density_frame(rec, sc, g, hero_a, hero_b, cam, f, hud_title, true, true);
        (void)renderer.render_frame(rec, true, false, st, nullptr);
    }

    std::vector<double> totals;
    totals.reserve(bench_n);
    double sum_skin = 0, sum_csm = 0, sum_as = 0, sum_vis = 0, sum_res = 0;
    double sum_sh = 0, sum_gi = 0, sum_frx = 0, sum_shd = 0, sum_trn = 0, sum_taa = 0, sum_ui = 0, sum_cpy = 0;

    for (uint32_t f = 0; f < bench_n; ++f) {
        record_high_density_frame(rec, sc, g, hero_a, hero_b, cam, warmup + f, hud_title, true, true);
        if (!renderer.render_frame(rec, true, false, st, nullptr)) {
            std::fprintf(stderr, "[R2-B][%s] render_frame failed at %u\n", label.c_str(), f);
            std::exit(1);
        }
        totals.push_back(st.total_gpu_ms);
        sum_skin += st.skin_gpu_ms;
        sum_csm  += st.csm_gpu_ms;
        sum_as   += st.blas_tlas_gpu_ms;
        sum_vis  += st.hiz_visbuf_gpu_ms;
        sum_res  += st.resolve_gpu_ms;
        sum_sh   += st.rq_shadow_gpu_ms;
        sum_gi   += st.rq_gi_gpu_ms;
        sum_frx  += st.froxel_gpu_ms;
        sum_shd  += st.shade_gpu_ms;
        sum_trn  += st.translucent_gpu_ms;
        sum_taa  += st.taa_upscale_gpu_ms;
        sum_ui   += st.ui_gpu_ms;
        sum_cpy  += st.copy_gpu_ms;
        bs.nan_inf_total += st.nan_inf_count;
    }

    const double inv_n = 1.0 / static_cast<double>(std::max(bench_n, 1u));
    bs.total_gpu_ms     = compute_percentiles(totals);
    bs.skin_ms          = sum_skin * inv_n;
    bs.csm_ms           = sum_csm  * inv_n;
    bs.blas_tlas_ms     = sum_as   * inv_n;
    bs.hiz_visbuf_ms    = sum_vis  * inv_n;
    bs.resolve_ms       = sum_res  * inv_n;
    bs.rq_shadow_ms     = sum_sh   * inv_n;
    bs.rq_gi_ms         = sum_gi   * inv_n;
    bs.froxel_ms        = sum_frx  * inv_n;
    bs.shade_ms         = sum_shd  * inv_n;
    bs.translucent_ms   = sum_trn  * inv_n;
    bs.taa_upscale_ms   = sum_taa  * inv_n;
    bs.ui_ms            = sum_ui   * inv_n;
    bs.copy_ms          = sum_cpy  * inv_n;
    bs.draw_count       = st.draw_count;
    bs.total_tris       = st.triangle_count;
    bs.total_meshlets   = st.total_meshlets;
    bs.visible_meshlets = st.visible_meshlets;
    bs.visible_tris     = st.visible_triangles;
    bs.frustum_culled   = st.frustum_culled_meshlets;
    bs.cone_culled      = st.cone_culled_meshlets;
    bs.hiz_culled       = st.hiz_culled_meshlets;
    bs.hiz_disocc       = st.hiz_disoccluded_meshlets;
    bs.skinned_actors   = st.skinned_actor_count;
    bs.active_lights    = st.active_light_count;

    const double cull_pct = (bs.total_meshlets > 0u)
        ? 100.0 * (1.0 - static_cast<double>(bs.visible_meshlets) / static_cast<double>(bs.total_meshlets))
        : 0.0;

    std::printf("[R2-B][BENCH %s] n=%u | mean=%.3f median=%.3f p95=%.3f p99=%.3f max=%.3f ms | VRAM=%.1f MiB | tris=%u mls=%u vis=%u (cull=%.1f%%, hiz=%u, cone=%u, frust=%u) | actors=%u lights=%u NaN=%u\n",
                label.c_str(), bench_n,
                bs.total_gpu_ms.mean, bs.total_gpu_ms.median, bs.total_gpu_ms.p95,
                bs.total_gpu_ms.p99, bs.total_gpu_ms.max_v,
                static_cast<double>(bs.vram.total_bytes) / (1024.0 * 1024.0),
                bs.total_tris, bs.total_meshlets, bs.visible_meshlets, cull_pct,
                bs.hiz_culled, bs.cone_culled, bs.frustum_culled,
                bs.skinned_actors, bs.active_lights, bs.nan_inf_total);

    renderer.shutdown();
    dev.shutdown();
    return bs;
}

} // namespace

int main(int argc, char** argv) {
    std::string out_dir     = "r2b_out";
    std::string samples_dir = "";
    std::string font_path   = "/usr/share/fonts/truetype/nanum/NanumGothic.ttf";
    uint32_t    bench_n     = 1000u;

    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        if (a == "--out" && i + 1 < argc) out_dir = argv[++i];
        else if (a == "--samples-dir" && i + 1 < argc) samples_dir = argv[++i];
        else if (a == "--font" && i + 1 < argc) font_path = argv[++i];
        else if (a == "--bench-frames" && i + 1 < argc) bench_n = static_cast<uint32_t>(std::stoul(argv[++i]));
    }
    fs::create_directories(out_dir);

    std::printf("[R2-B] Building high-density sanctuary scene (100x 32-bone GPU DQS actors + Hangul MSDF atlas)...\n");
    PrebuiltSceneCpu sc = build_cpu_scene(font_path);

    // Step Hero Actor A & Hero Actor B into grounded stance poses facing camera
    ae::scene::ActorLocomotionCmd cmd_a{};
    cmd_a.root_x = -1.25f; cmd_a.root_z = 1.25f; cmd_a.root_yaw_rad = kPi - 0.28f;
    cmd_a.walk_phase = 0.0f; cmd_a.speed_mps = 0.0f; cmd_a.crouch_weight = 0.0f;
    cmd_a.lock_left = true; cmd_a.lock_right = true;
    AeFootContactTelemetry ft_a{};
    sc.hero_a.stepAndSkin(0u, sc.ground, cmd_a, 1.0f / 60.0f, 8, ft_a);

    ae::scene::ActorLocomotionCmd cmd_b{};
    cmd_b.root_x = 1.25f; cmd_b.root_z = 1.40f; cmd_b.root_yaw_rad = kPi + 0.30f;
    cmd_b.walk_phase = 0.22f; cmd_b.speed_mps = 0.0f; cmd_b.crouch_weight = 0.30f;
    cmd_b.lock_left = true; cmd_b.lock_right = true;
    AeFootContactTelemetry ft_b{};
    sc.hero_b.stepAndSkin(0u, sc.ground, cmd_b, 1.0f / 60.0f, 8, ft_b);

    // Hero camera framing foreground grounded heroes, Khronos GLBs, reflective water basin,
    // fluted colonnade arches, emissive braziers, translucent glass panels, and 100-actor formation!
    AeFrameCameraV3 hero_cam{};
    hero_cam.position[0] = 0.0f;  hero_cam.position[1] = 2.15f; hero_cam.position[2] = -2.85f;
    hero_cam.target[0]   = 0.0f;  hero_cam.target[1]   = 1.42f; hero_cam.target[2]   =  4.60f;
    hero_cam.up[0]       = 0.0f;  hero_cam.up[1]       = 1.0f;  hero_cam.up[2]       =  0.0f;
    hero_cam.fov_y_deg   = 44.0f;
    hero_cam.z_near      = 0.1f;
    hero_cam.z_far       = 160.0f;
    hero_cam.width       = 1920u;
    hero_cam.height      = 1080u;
    hero_cam.aspect      = 16.0f / 9.0f;
    hero_cam.exposure    = 1.08f;

    // =========================================================================
    // SUITE A: 1080p Unified Scene Table (T1 / T2 / T3) — Validation ON!
    //   - T1 vs T2 ObjectID/Depth/RGB parity
    //   - 3x Same-GPU 0-bit Determinism + NaN/Inf == 0 for T1, T2, T3(1080p)
    //   - Visual Captures: t2_1080p.png, t3_1080p.png, tier_t1_t2_t3_comparison.png
    // =========================================================================
    std::string gpu_name, vk_api_str;
    uint32_t val_err_1080 = 0u, val_warn_1080 = 0u;
    double   parity_objid_pct = 0.0, parity_depth_rmse = 0.0, parity_rgb_mad = 0.0;
    bool     det_t1_ok = false, det_t2_ok = false, det_t3_1080_ok = false;
    std::string sha_t1, sha_t2, sha_t3_1080;
    uint32_t nan_t1 = 0u, nan_t2 = 0u, nan_t3_1080 = 0u;

    {
        T1DeviceConfig dcfg{};
        dcfg.enable_validation  = true;
        dcfg.enable_mesh_shader = true;
        dcfg.enable_ray_query   = true;
        dcfg.frames_in_flight   = 2u;
        dcfg.app_name           = "ae_r2b_val_1080p";

        T1VulkanDevice dev;
        std::string err;
        if (!dev.init(dcfg, err)) {
            std::fprintf(stderr, "[R2-B] 1080p Validation device init failed: %s\n", err.c_str());
            return 1;
        }
        gpu_name = dev.caps().device_name;
        {
            std::ostringstream os;
            os << dev.caps().api_major << "." << dev.caps().api_minor << "." << dev.caps().api_patch;
            vk_api_str = os.str();
        }
        std::printf("[R2-B] GPU: %s (Vulkan %s), Validation=%s, MeshShader=%s, RayQuery=%s\n",
                    gpu_name.c_str(), vk_api_str.c_str(),
                    dev.validation_enabled() ? "ACTIVE" : "OFF",
                    dev.mesh_shader_enabled() ? "ON" : "OFF",
                    dev.ray_query_enabled() ? "ON" : "OFF");

        T1RendererConfig rcfg{};
        rcfg.width               = 1920u;
        rcfg.height              = 1080u;
        rcfg.max_tier            = QualityTier::T3;
        rcfg.active_tier         = QualityTier::T1;
        rcfg.csm_resolution      = 2048u;
        rcfg.max_vertices        = 655360u;
        rcfg.max_indices         = 1048576u;
        rcfg.max_skin_bind_verts = 65536u;
        rcfg.max_skin_out_verts  = 524288u;
        rcfg.max_bones_total     = 4096u;
        rcfg.max_instances       = 1024u;
        rcfg.max_materials       = 256u;
        rcfg.max_meshlets        = 131072u;
        rcfg.max_meshlet_verts   = 4194304u;
        rcfg.max_meshlet_tris    = 4194304u;
        rcfg.max_global_meshlets = 524288u;

        T1Renderer renderer;
        if (!renderer.init(dev, rcfg, err)) {
            std::fprintf(stderr, "[R2-B] 1080p Renderer init failed: %s\n", err.c_str());
            return 1;
        }
        const RegisteredSceneGpu g = upload_scene_to_renderer(renderer, sc, samples_dir);
        std::printf("[R2-B] Unified Scene Registered: unique_tris=%u, unique_meshlets=%u, GLBs=(Cesium:%s, Avocado:%s, Box:%s)\n",
                    g.unique_tris, g.unique_meshlets,
                    g.glb_cesium.ok ? "OK" : "NO", g.glb_avocado.ok ? "OK" : "NO", g.glb_box.ok ? "OK" : "NO");

        T1FrameRecorder rec;
        attach_hangul_expander(rec, sc.font_atlas, 1920u, 1080u);

        // --- A1 & A3: 3x Determinism + Visual Capture on T1, T2, T3(1080p) ---
        auto run_det_3x = [&](QualityTier tier, uint32_t conv_frames, const std::string& title,
                              std::string& out_sha, uint32_t& out_nan, T1ReadbackData& out_rb) -> bool {
            std::string hashes[3];
            T1ReadbackData rb_r1{};
            out_nan = 0u;
            for (int r = 0; r < 3; ++r) {
                renderer.set_active_tier(tier);
                renderer.reset_temporal_history();
                T1FrameStats st{};
                for (uint32_t f = 0; f < conv_frames; ++f) {
                    record_high_density_frame(rec, sc, g, sc.hero_a, sc.hero_b, hero_cam, 0u, title, true, true);
                    const bool last = (f + 1u == conv_frames);
                    T1ReadbackData* dst_rb = (last && r == 0) ? &out_rb : ((last && r == 1) ? &rb_r1 : nullptr);
                    (void)renderer.render_frame(rec, last, false, st, dst_rb);
                    out_nan += st.nan_inf_count;
                }
                hashes[r] = st.frame_sha256;
            }
            out_sha = hashes[0];
            const bool eq = (!hashes[0].empty() && hashes[0] == hashes[1] && hashes[1] == hashes[2]);
            std::printf("[R2-B][DET %s] 3x SHA-256=%s match=%s NaN=%u\n",
                        title.c_str(), out_sha.substr(0, 16).c_str(), eq ? "100% 0-BIT" : "MISMATCH", out_nan);
            if (!eq && out_rb.rgba8.size() == rb_r1.rgba8.size()) {
                uint64_t diff_px = 0u;
                int max_d = 0;
                for (size_t i = 0; i + 3 < out_rb.rgba8.size(); i += 4) {
                    int d = std::max({std::abs(int(out_rb.rgba8[i]) - int(rb_r1.rgba8[i])),
                                      std::abs(int(out_rb.rgba8[i+1]) - int(rb_r1.rgba8[i+1])),
                                      std::abs(int(out_rb.rgba8[i+2]) - int(rb_r1.rgba8[i+2]))});
                    if (d > 0) {
                        if (diff_px < 5u) {
                            const size_t p = i / 4u;
                            std::printf("     px(%zu,%zu) oid=%u rgb0=(%u,%u,%u) rgb1=(%u,%u,%u)\n",
                                        p % 1920u, p / 1920u,
                                        (p < out_rb.object_id.size()) ? out_rb.object_id[p] : 0u,
                                        out_rb.rgba8[i], out_rb.rgba8[i+1], out_rb.rgba8[i+2],
                                        rb_r1.rgba8[i], rb_r1.rgba8[i+1], rb_r1.rgba8[i+2]);
                        }
                        ++diff_px; max_d = std::max(max_d, d);
                    }
                }
                std::printf("   [DET DIAG] r0=%s r1=%s r2=%s | diff_px=%llu max_ch_diff=%d\n",
                            hashes[0].substr(0,12).c_str(), hashes[1].substr(0,12).c_str(), hashes[2].substr(0,12).c_str(),
                            static_cast<unsigned long long>(diff_px), max_d);
            }
            return eq;
        };

        T1ReadbackData rb_t1{}, rb_t2{}, rb_t3{};
        det_t1_ok      = run_det_3x(QualityTier::T1, 2u,  "Reify v0.1.0 · T1 래스터 (1080p)",              sha_t1,      nan_t1,      rb_t1);
        det_t2_ok      = run_det_3x(QualityTier::T2, 4u,  "Reify v0.1.0 · T2 메시릿 + Hi-Z VisBuf (1080p)", sha_t2,      nan_t2,      rb_t2);
        det_t3_1080_ok = run_det_3x(QualityTier::T3, 24u, "Reify v0.1.0 · T3 하이브리드 RT (1080p)",        sha_t3_1080, nan_t3_1080, rb_t3);

        // Compute T1 vs T2 exact parity (ObjectID, Depth RMSE, and RGB parity outside HUD area!)
        {
            const size_t n_px = static_cast<size_t>(1920u) * 1080u;
            uint64_t oid_match = 0u;
            double   depth_sq  = 0.0;
            uint64_t depth_cnt = 0u;
            double   rgb_abs   = 0.0;
            uint64_t rgb_cnt   = 0u;
            for (uint32_t y = 0; y < 1080u; ++y) {
                for (uint32_t x = 0; x < 1920u; ++x) {
                    const size_t i = static_cast<size_t>(y) * 1920u + x;
                    if (rb_t1.object_id[i] == rb_t2.object_id[i]) {
                        ++oid_match;
                        const double dd = static_cast<double>(rb_t1.depth[i]) - static_cast<double>(rb_t2.depth[i]);
                        depth_sq += dd * dd;
                        ++depth_cnt;
                    }
                    // Exclude top-left HUD box where title text differs ("T1" vs "T2")
                    if (!(x < 740u && y < 145u)) {
                        for (int c = 0; c < 3; ++c) {
                            rgb_abs += std::fabs(static_cast<double>(rb_t1.rgba8[i*4+c]) -
                                                 static_cast<double>(rb_t2.rgba8[i*4+c]));
                        }
                        ++rgb_cnt;
                    }
                }
            }
            parity_objid_pct  = 100.0 * static_cast<double>(oid_match) / static_cast<double>(n_px);
            parity_depth_rmse = (depth_cnt > 0u) ? std::sqrt(depth_sq / static_cast<double>(depth_cnt)) : 0.0;
            parity_rgb_mad    = (rgb_cnt > 0u)   ? (rgb_abs / (3.0 * static_cast<double>(rgb_cnt))) : 0.0;
            std::printf("[R2-B][T1 vs T2 PARITY] ObjectID=%.3f%% | DepthRMSE=%.6f | RGB_MAD=%.3f/255\n",
                        parity_objid_pct, parity_depth_rmse, parity_rgb_mad);
            if (parity_objid_pct < 99.5) {
                uint64_t zero_t2 = 0u, diff_nz = 0u;
                uint32_t ex_t1 = 0u, ex_t2 = 0u;
                for (size_t i = 0; i < n_px; ++i) {
                    if (rb_t1.object_id[i] != rb_t2.object_id[i]) {
                        if (rb_t2.object_id[i] == 0u) ++zero_t2; else { ++diff_nz; ex_t1 = rb_t1.object_id[i]; ex_t2 = rb_t2.object_id[i]; }
                    }
                }
                std::printf("   [PARITY DIAG] zero_t2=%llu diff_nz=%llu example=(t1:%u, t2:%u)\n",
                            static_cast<unsigned long long>(zero_t2), static_cast<unsigned long long>(diff_nz), ex_t1, ex_t2);
            }
        }

        // Write t2_1080p.png & t3_1080p.png
        write_t1_png_rgba8((fs::path(out_dir) / "t2_1080p.png").string(), 1920u, 1080u, rb_t2.rgba8.data());
        write_t1_png_rgba8((fs::path(out_dir) / "t3_1080p.png").string(), 1920u, 1080u, rb_t3.rgba8.data());

        // Compose tier_t1_t2_t3_comparison.png (3-panel 2880x540 crisp comparison of T1 | T2 | T3!)
        {
            const uint32_t pw = 960u, ph = 540u, gap = 8u;
            const uint32_t cw = pw * 3u + gap * 2u, ch = ph;
            std::vector<uint8_t> comp(static_cast<size_t>(cw) * ch * 4u, 22u);
            for (size_t i = 3; i < comp.size(); i += 4) comp[i] = 255u;
            blit_resized_panel(rb_t1.rgba8, 1920u, 1080u, comp, cw, ch, 0u,             0u, pw, ph);
            blit_resized_panel(rb_t2.rgba8, 1920u, 1080u, comp, cw, ch, pw + gap,       0u, pw, ph);
            blit_resized_panel(rb_t3.rgba8, 1920u, 1080u, comp, cw, ch, 2u * (pw + gap),0u, pw, ph);
            write_t1_png_rgba8((fs::path(out_dir) / "tier_t1_t2_t3_comparison.png").string(), cw, ch, comp.data());
        }

        val_err_1080  = dev.validation_error_count();
        val_warn_1080 = dev.validation_warning_count();
        std::printf("[R2-B][VAL 1080p] errors=%u warnings=%u\n", val_err_1080, val_warn_1080);

        renderer.shutdown();
        dev.shutdown();
    }

    // =========================================================================
    // SUITE B: T3 1440p -> 4K (3840x2160) — Validation ON + 3x Determinism + Visual Capture!
    // =========================================================================
    uint32_t val_err_4k = 0u, val_warn_4k = 0u;
    bool     det_t3_4k_ok = false;
    std::string sha_t3_4k;
    uint32_t nan_t3_4k = 0u;

    {
        T1DeviceConfig dcfg{};
        dcfg.enable_validation  = true;
        dcfg.enable_mesh_shader = true;
        dcfg.enable_ray_query   = true;
        dcfg.frames_in_flight   = 2u;
        dcfg.app_name           = "ae_r2b_val_4k";

        T1VulkanDevice dev;
        std::string err;
        if (!dev.init(dcfg, err)) {
            std::fprintf(stderr, "[R2-B] 4K Validation device init failed: %s\n", err.c_str());
            return 1;
        }

        T1RendererConfig rcfg{};
        rcfg.width               = 2560u;
        rcfg.height              = 1440u;
        rcfg.output_width        = 3840u;
        rcfg.output_height       = 2160u;
        rcfg.max_tier            = QualityTier::T3;
        rcfg.active_tier         = QualityTier::T3;
        rcfg.csm_resolution      = 2048u;
        rcfg.max_vertices        = 655360u;
        rcfg.max_indices         = 1048576u;
        rcfg.max_skin_bind_verts = 65536u;
        rcfg.max_skin_out_verts  = 524288u;
        rcfg.max_bones_total     = 4096u;
        rcfg.max_instances       = 1024u;
        rcfg.max_materials       = 256u;
        rcfg.max_meshlets        = 131072u;
        rcfg.max_meshlet_verts   = 4194304u;
        rcfg.max_meshlet_tris    = 4194304u;
        rcfg.max_global_meshlets = 524288u;

        T1Renderer renderer;
        if (!renderer.init(dev, rcfg, err)) {
            std::fprintf(stderr, "[R2-B] 4K Renderer init failed: %s\n", err.c_str());
            return 1;
        }
        const RegisteredSceneGpu g = upload_scene_to_renderer(renderer, sc, samples_dir);

        T1FrameRecorder rec;
        attach_hangul_expander(rec, sc.font_atlas, 3840u, 2160u);
        AeFrameCameraV3 cam4k = hero_cam;
        cam4k.width = 3840u; cam4k.height = 2160u; cam4k.aspect = 16.0f / 9.0f;

        std::string hashes[3];
        T1ReadbackData rb_4k{}, rb_4k_r1{}, rb_4k_r2{};
        for (int r = 0; r < 3; ++r) {
            renderer.reset_temporal_history();
            T1FrameStats st{};
            for (uint32_t f = 0; f < 24u; ++f) {
                record_high_density_frame(rec, sc, g, sc.hero_a, sc.hero_b, cam4k, 0u,
                                          "Reify v0.1.0 · T3 하이브리드 RT (1440p → 4K 업스케일)", true, true);
                const bool last = (f + 1u == 24u);
                T1ReadbackData* dst = last ? (r == 0 ? &rb_4k : (r == 1 ? &rb_4k_r1 : &rb_4k_r2)) : nullptr;
                (void)renderer.render_frame(rec, last, false, st, dst);
                nan_t3_4k += st.nan_inf_count;
            }
            hashes[r] = st.frame_sha256;
        }
        sha_t3_4k    = hashes[0];
        det_t3_4k_ok = (!hashes[0].empty() && hashes[0] == hashes[1] && hashes[1] == hashes[2]);
        std::printf("[R2-B][DET T3 1440p->4K] 3x SHA-256=%s match=%s NaN=%u\n",
                    sha_t3_4k.substr(0, 16).c_str(), det_t3_4k_ok ? "100% 0-BIT" : "MISMATCH", nan_t3_4k);
        if (!det_t3_4k_ok) {
            const auto& cmp = (hashes[0] != hashes[1]) ? rb_4k_r1 : rb_4k_r2;
            uint64_t diff_px = 0u; int max_d = 0;
            uint64_t oid_diff = 0u, dep_diff = 0u;
            for (size_t i = 0; i < rb_4k.object_id.size() && i < cmp.object_id.size(); ++i) {
                if (rb_4k.object_id[i] != cmp.object_id[i]) ++oid_diff;
                if (rb_4k.depth[i] != cmp.depth[i]) ++dep_diff;
            }
            for (size_t i = 0; i + 3 < rb_4k.rgba8.size() && i + 3 < cmp.rgba8.size(); i += 4) {
                int d = std::max({std::abs(int(rb_4k.rgba8[i]) - int(cmp.rgba8[i])),
                                  std::abs(int(rb_4k.rgba8[i+1]) - int(cmp.rgba8[i+1])),
                                  std::abs(int(rb_4k.rgba8[i+2]) - int(cmp.rgba8[i+2]))});
                if (d > 0) {
                    if (diff_px < 5u) {
                        const size_t p = i / 4u;
                        std::printf("     px(%zu,%zu) rgb0=(%u,%u,%u) rgb_cmp=(%u,%u,%u)\n",
                                    p % 3840u, p / 3840u,
                                    rb_4k.rgba8[i], rb_4k.rgba8[i+1], rb_4k.rgba8[i+2],
                                    cmp.rgba8[i], cmp.rgba8[i+1], cmp.rgba8[i+2]);
                    }
                    ++diff_px; max_d = std::max(max_d, d);
                }
            }
            std::printf("   [DET 4K DIAG] r0=%s r1=%s r2=%s | diff_px=%llu max_ch_diff=%d oid_diff=%llu dep_diff=%llu\n",
                        hashes[0].substr(0,12).c_str(), hashes[1].substr(0,12).c_str(), hashes[2].substr(0,12).c_str(),
                        static_cast<unsigned long long>(diff_px), max_d,
                        static_cast<unsigned long long>(oid_diff), static_cast<unsigned long long>(dep_diff));
        }

        write_t1_png_rgba8((fs::path(out_dir) / "t3_4k_upscaled.png").string(), 3840u, 2160u, rb_4k.rgba8.data());

        val_err_4k  = dev.validation_error_count();
        val_warn_4k = dev.validation_warning_count();
        std::printf("[R2-B][VAL 4K] errors=%u warnings=%u\n", val_err_4k, val_warn_4k);

        renderer.shutdown();
        dev.shutdown();
    }

    // =========================================================================
    // SUITE C: Pure GPU Benchmarks (n >= 1,000 samples with copy, Validation OFF!)
    // =========================================================================
    const BenchSummary b_t2_1080 = run_tier_benchmark(
        sc, samples_dir, "T2_1080p", QualityTier::T2, 1920u, 1080u, 1920u, 1080u, bench_n,
        hero_cam, sc.hero_a, sc.hero_b, "Reify v0.1.0 · T2 메시릿 + Hi-Z VisBuf (1080p)");

    const BenchSummary b_t3_1080 = run_tier_benchmark(
        sc, samples_dir, "T3_1080p", QualityTier::T3, 1920u, 1080u, 1920u, 1080u, bench_n,
        hero_cam, sc.hero_a, sc.hero_b, "Reify v0.1.0 · T3 하이브리드 RT (1080p)");

    const BenchSummary b_t3_4k = run_tier_benchmark(
        sc, samples_dir, "T3_1440p_to_4K", QualityTier::T3, 2560u, 1440u, 3840u, 2160u, bench_n,
        hero_cam, sc.hero_a, sc.hero_b, "Reify v0.1.0 · T3 하이브리드 RT (1440p → 4K 업스케일)");

    // =========================================================================
    // Write METRICS.json
    // =========================================================================
    auto write_bench_json = [](std::ostream& os, const BenchSummary& b, bool comma) {
        const double vram_mib = static_cast<double>(b.vram.total_bytes) / (1024.0 * 1024.0);
        const double cull_pct = (b.total_meshlets > 0u)
            ? 100.0 * (1.0 - static_cast<double>(b.visible_meshlets) / static_cast<double>(b.total_meshlets))
            : 0.0;
        os << "    \"" << b.label << "\": {\n"
           << "      \"render_resolution\": \"" << b.render_w << "x" << b.render_h << "\",\n"
           << "      \"output_resolution\": \"" << b.out_w << "x" << b.out_h << "\",\n"
           << "      \"samples\": " << b.samples << ",\n"
           << "      \"includes_readback_copy\": true,\n"
           << "      \"gpu_frame_ms\": {\n"
           << "        \"mean\": "   << std::fixed << std::setprecision(4) << b.total_gpu_ms.mean   << ",\n"
           << "        \"median\": " << b.total_gpu_ms.median << ",\n"
           << "        \"p95\": "    << b.total_gpu_ms.p95    << ",\n"
           << "        \"p99\": "    << b.total_gpu_ms.p99    << ",\n"
           << "        \"max\": "    << b.total_gpu_ms.max_v  << "\n"
           << "      },\n"
           << "      \"pass_breakdown_mean_ms\": {\n"
           << "        \"skin_dqs\": "    << b.skin_ms        << ",\n"
           << "        \"csm_shadow\": "  << b.csm_ms         << ",\n"
           << "        \"blas_tlas\": "   << b.blas_tlas_ms   << ",\n"
           << "        \"hiz_visbuf\": "  << b.hiz_visbuf_ms  << ",\n"
           << "        \"resolve\": "     << b.resolve_ms     << ",\n"
           << "        \"rq_shadow\": "   << b.rq_shadow_ms   << ",\n"
           << "        \"rq_gi\": "       << b.rq_gi_ms       << ",\n"
           << "        \"froxel_vol\": "  << b.froxel_ms      << ",\n"
           << "        \"shade_pbr\": "   << b.shade_ms       << ",\n"
           << "        \"translucent\": " << b.translucent_ms << ",\n"
           << "        \"taa_upscale\": " << b.taa_upscale_ms << ",\n"
           << "        \"hangul_ui\": "   << b.ui_ms          << ",\n"
           << "        \"readback_copy\": "<< b.copy_ms       << "\n"
           << "      },\n"
           << "      \"vram_mib\": {\n"
           << "        \"total\": "          << std::setprecision(2) << vram_mib << ",\n"
           << "        \"geometry\": "       << static_cast<double>(b.vram.geometry_bytes) / (1024.0 * 1024.0) << ",\n"
           << "        \"render_targets\": " << static_cast<double>(b.vram.targets_bytes)  / (1024.0 * 1024.0) << ",\n"
           << "        \"hiz_csm_vol\": "    << static_cast<double>(b.vram.hiz_bytes)      / (1024.0 * 1024.0) << ",\n"
           << "        \"frame_ring_rb\": "  << static_cast<double>(b.vram.staging_bytes)  / (1024.0 * 1024.0) << ",\n"
           << "        \"as_and_textures\": "<< static_cast<double>(b.vram.misc_bytes)     / (1024.0 * 1024.0) << "\n"
           << "      },\n"
           << "      \"scene_spec\": {\n"
           << "        \"draw_instances\": "        << b.draw_count       << ",\n"
           << "        \"unique_triangles\": "      << b.unique_tris      << ",\n"
           << "        \"instanced_triangles\": "   << b.total_tris       << ",\n"
           << "        \"visible_triangles\": "     << b.visible_tris     << ",\n"
           << "        \"unique_meshlets\": "       << b.unique_meshlets  << ",\n"
           << "        \"total_meshlets\": "        << b.total_meshlets   << ",\n"
           << "        \"visible_meshlets\": "      << b.visible_meshlets << ",\n"
           << "        \"culling_rate_pct\": "      << std::setprecision(2) << cull_pct << ",\n"
           << "        \"frustum_culled_meshlets\": "<< b.frustum_culled  << ",\n"
           << "        \"cone_culled_meshlets\": "  << b.cone_culled      << ",\n"
           << "        \"hiz_culled_meshlets\": "   << b.hiz_culled       << ",\n"
           << "        \"hiz_disoccluded_meshlets\":"<< b.hiz_disocc      << ",\n"
           << "        \"skinned_actors_32bone\": " << b.skinned_actors   << ",\n"
           << "        \"dynamic_lights\": "        << b.active_lights    << "\n"
           << "      },\n"
           << "      \"nan_inf_total\": " << b.nan_inf_total << "\n"
           << "    }" << (comma ? "," : "") << "\n";
    };

    {
        std::ofstream mf(fs::path(out_dir) / "METRICS.json", std::ios::binary);
        mf << "{\n"
           << "  \"track\": \"R2-B\",\n"
           << "  \"gpu\": \"" << gpu_name << "\",\n"
           << "  \"vulkan_api\": \"" << vk_api_str << "\",\n"
           << "  \"validation\": {\n"
           << "    \"errors_1080p\": "   << val_err_1080  << ",\n"
           << "    \"warnings_1080p\": " << val_warn_1080 << ",\n"
           << "    \"errors_4k\": "      << val_err_4k    << ",\n"
           << "    \"warnings_4k\": "    << val_warn_4k   << "\n"
           << "  },\n"
           << "  \"t1_vs_t2_parity\": {\n"
           << "    \"object_id_match_pct\": " << std::fixed << std::setprecision(4) << parity_objid_pct << ",\n"
           << "    \"depth_rmse\": "          << std::setprecision(6) << parity_depth_rmse << ",\n"
           << "    \"rgb_mad_255\": "         << std::setprecision(4) << parity_rgb_mad << "\n"
           << "  },\n"
           << "  \"determinism_3x\": {\n"
           << "    \"t1_1080p\": {\"identical\": " << (det_t1_ok ? "true" : "false") << ", \"sha256\": \"" << sha_t1 << "\", \"nan_inf\": " << nan_t1 << "},\n"
           << "    \"t2_1080p\": {\"identical\": " << (det_t2_ok ? "true" : "false") << ", \"sha256\": \"" << sha_t2 << "\", \"nan_inf\": " << nan_t2 << "},\n"
           << "    \"t3_1080p\": {\"identical\": " << (det_t3_1080_ok ? "true" : "false") << ", \"sha256\": \"" << sha_t3_1080 << "\", \"nan_inf\": " << nan_t3_1080 << "},\n"
           << "    \"t3_1440p_to_4k\": {\"identical\": " << (det_t3_4k_ok ? "true" : "false") << ", \"sha256\": \"" << sha_t3_4k << "\", \"nan_inf\": " << nan_t3_4k << "}\n"
           << "  },\n"
           << "  \"benchmarks\": {\n";
        write_bench_json(mf, b_t2_1080, true);
        write_bench_json(mf, b_t3_1080, true);
        write_bench_json(mf, b_t3_4k,   false);
        mf << "  }\n}\n";
    }

    const bool all_ok =
        (val_err_1080 == 0u && val_warn_1080 == 0u && val_err_4k == 0u && val_warn_4k == 0u) &&
        det_t1_ok && det_t2_ok && det_t3_1080_ok && det_t3_4k_ok &&
        (nan_t1 == 0u && nan_t2 == 0u && nan_t3_1080 == 0u && nan_t3_4k == 0u) &&
        (b_t2_1080.nan_inf_total == 0u && b_t3_1080.nan_inf_total == 0u && b_t3_4k.nan_inf_total == 0u) &&
        (b_t2_1080.total_gpu_ms.p95 < 10.0) &&
        (b_t3_1080.total_gpu_ms.p95 < 10.0) &&
        (b_t3_4k.total_gpu_ms.p95   < 16.6) &&
        (static_cast<double>(b_t2_1080.vram.total_bytes) < 1024.0 * 1024.0 * 1024.0) &&
        (static_cast<double>(b_t3_1080.vram.total_bytes) < 3.0 * 1024.0 * 1024.0 * 1024.0) &&
        (static_cast<double>(b_t3_4k.vram.total_bytes)   < 4.0 * 1024.0 * 1024.0 * 1024.0);

    std::printf("[R2-B] OVERALL PASS = %s\n", all_ok ? "TRUE" : "FALSE");
    return all_ok ? 0 : 2;
}
