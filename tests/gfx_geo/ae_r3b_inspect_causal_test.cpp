// tests/gfx_geo/ae_r3b_inspect_causal_test.cpp
// Track R3-B End-to-End Verification & Benchmark Suite:
//   Pillar A: Real-Render 6-Channel GPU Inspect (`reify::gfx::InspectCapture`)
//     1. Depth (32-bit Reversed-Z + linear meters + PNG)
//     2. Normal (world-space RGB16F + PNG)
//     3. ObjectID + DrawID (32-bit packed lossless 3D+UI ID + PNG)
//     4. Shadow (real CSM / Hardware RQ shadow visibility 0..1 + PNG)
//     5. Contact (screen-space contact shadow + 3D ground contact 0..1 + PNG)
//     6. Overdraw (atomic per-pixel raster + UI hit count + heatmap PNG)
//     -> 3x repeat 0-bit SHA-256 match, NaN/Inf == 0, Vulkan Validation 0 errors / 0 warnings across T1/T2/T3
//   Pillar B: `pixel(x,y) -> draw_call -> entity_id -> cause_event_id -> cause_tick` (`CausalReverseQuery`)
//     Proof 1: 3D 32-bone GPU DQS skinned actor torso pixel
//     Proof 2: External Khronos GLB asset pixel
//     Proof 3: 2D UTF-8 Hangul MSDF UI glyph pixel (`pass_name == "ui_overlay"`)
//     Proof 4: Grounding defect auto-diagnosis (`entity_id=#B, cause_event_id=0xCAFE0050, cause_tick=42, contact_term==0`)
//   Overhead Benchmark: Inspect OFF (baseline vs runtime-OFF) vs ON across T1 / T2 / T3 (`n = 300` frames)

#include "ae/abi_v3.h"
#include "ae/core/det_math.hpp"
#include "ae/core/hash.hpp"
#include "ae/geo/gltf_importer.hpp"
#include "ae/gfx/inspect_causal.hpp"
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
#include <cstdlib>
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

// Canonical entity & causal event IDs for the 4 reverse-query proofs
constexpr uint32_t kEntityTerrain     = 1u;
constexpr uint32_t kEntityWater       = 2u;
constexpr uint32_t kEntityActorA      = 101u; // Grounded 32-bone GPU DQS actor (0mm)
constexpr uint32_t kEntityActorB      = 102u; // Faulted 32-bone GPU DQS actor (+50mm float)
constexpr uint32_t kEntityGlbAvocado  = 201u; // External Khronos Avocado.glb
constexpr uint32_t kEntityGlbCesium   = 202u; // External Khronos CesiumMan.glb
constexpr uint32_t kEntityGlbBox      = 203u; // External Khronos BoxTextured.glb
constexpr uint32_t kEntityUiPanel     = 9001u;
constexpr uint32_t kEntityUiTitleKo   = 9002u;
constexpr uint32_t kEntityUiStatusKo  = 9003u;

constexpr uint64_t kEventTerrainInit  = 0x10000001ULL;
constexpr uint64_t kEventActorAMove   = 0x1000A001ULL;
constexpr uint64_t kEventActorBGround = 0x1000B001ULL;
constexpr uint64_t kEventActorBFault  = 0xCAFE0050ULL; // Mandatory +50mm float fault event!
constexpr uint64_t kEventGlbAvocado   = 0x2000B001ULL;
constexpr uint64_t kEventGlbCesium    = 0x2000B002ULL;
constexpr uint64_t kEventGlbBox       = 0x2000B003ULL;
constexpr uint64_t kEventUiPanel      = 0x90000001ULL;
constexpr uint64_t kEventUiTitleKo    = 0x90000002ULL;
constexpr uint64_t kEventUiStatusKo   = 0x90000003ULL;

constexpr uint64_t kTickInit          = 1ULL;
constexpr uint64_t kTickGlbSpawn      = 15ULL;
constexpr uint64_t kTickActorAMove    = 40ULL;
constexpr uint64_t kTickActorBGround  = 41ULL;
constexpr uint64_t kTickFault         = 42ULL;

const char* tier_name(QualityTier t) {
    switch (t) {
        case QualityTier::T1: return "T1";
        case QualityTier::T2: return "T2";
        case QualityTier::T3: return "T3";
    }
    return "T1";
}

std::string to_hex64(uint64_t v) {
    std::ostringstream oss;
    oss << "0x" << std::hex << std::uppercase << v;
    return oss.str();
}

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
            const Vec3 n = norm3({std::cos(ang), 0.0f, std::sin(ang)});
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

void build_ground_mesh(const ae::scene::GroundField& ground,
                       uint32_t mat_stone, uint32_t mat_slate, uint32_t mat_basin,
                       std::vector<ReifyVertex>& out_v, std::vector<uint32_t>& out_i) {
    out_v.clear();
    out_i.clear();
    const int nx = 96, nz = 96;
    const float x_min = -14.0f, x_max = 14.0f;
    const float z_min = -4.0f,  z_max = 20.0f;
    const float dx = (x_max - x_min) / static_cast<float>(nx);
    const float dz = (z_max - z_min) / static_cast<float>(nz);

    auto sample_h = [&](float x, float z, float out_n[3]) -> float {
        const auto gs = ground.sample_ground(x, z);
        float h = gs.height;
        out_n[0] = gs.normal[0]; out_n[1] = gs.normal[1]; out_n[2] = gs.normal[2];
        if (std::fabs(x) < 2.25f && z > 3.10f && z < 6.10f) {
            const float bx = std::clamp((2.25f - std::fabs(x)) / 0.45f, 0.0f, 1.0f);
            const float bz = std::clamp(std::min(z - 3.10f, 6.10f - z) / 0.45f, 0.0f, 1.0f);
            h -= 0.34f * bx * bz;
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
            const bool in_basin = (std::fabs(xc) < 2.25f && zc > 3.10f && zc < 6.10f);
            const bool trim = (std::fabs(xc) > 4.1f && std::fabs(xc) < 5.2f) ||
                              (std::fabs(xc) < 2.55f && zc > 2.80f && zc < 6.40f && !in_basin);
            const uint32_t mat = in_basin ? mat_basin : (trim ? mat_slate : mat_stone);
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
    const int nx = 20, nz = 20;
    const float x0 = -2.18f, x1 = 2.18f, z0 = 3.16f, z1 = 6.04f, y = -0.025f;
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
    bool        ok                = false;
    bool        from_external_glb = false;
    std::string name;
    uint32_t    mesh_id           = T1_INVALID_INDEX;
    uint32_t    mat_id            = 0u;
    uint32_t    verts             = 0u;
    uint32_t    tris              = 0u;
    uint32_t    textures          = 0u;
    float       height_m          = 1.0f;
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
        tm.base_color_factor[0] = (alb_slot != T1_INVALID_INDEX) ? gm.baseColorFactor.x : gm.baseColorFactor.x * fallback_color[0];
        tm.base_color_factor[1] = (alb_slot != T1_INVALID_INDEX) ? gm.baseColorFactor.y : gm.baseColorFactor.y * fallback_color[1];
        tm.base_color_factor[2] = (alb_slot != T1_INVALID_INDEX) ? gm.baseColorFactor.z : gm.baseColorFactor.z * fallback_color[2];
        tm.base_color_factor[3] = gm.baseColorFactor.w;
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
    out.mesh_id           = renderer.register_static_mesh(verts.data(), out.verts, idxs.data(), static_cast<uint32_t>(idxs.size()));
    out.ok                = (out.mesh_id != T1_INVALID_INDEX);
    out.from_external_glb = out.ok;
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

T1SceneAtmosphere make_inspect_atmosphere() {
    T1SceneAtmosphere atm{};
    atm.sky_horizon[0]     = 0.44f; atm.sky_horizon[1]     = 0.34f; atm.sky_horizon[2]     = 0.28f;
    atm.cloud_strength     = 0.18f;
    atm.sky_zenith[0]      = 0.05f; atm.sky_zenith[1]      = 0.10f; atm.sky_zenith[2]      = 0.22f;
    atm.sun_disc_strength  = 1.20f;
    atm.fog_color[0]       = 0.24f; atm.fog_color[1]       = 0.22f; atm.fog_color[2]       = 0.24f;
    atm.fog_density        = 0.0032f;
    atm.ambient_ground[0]  = 0.050f; atm.ambient_ground[1] = 0.045f; atm.ambient_ground[2] = 0.045f;
    atm.ambient_sky[0]     = 0.110f; atm.ambient_sky[1]    = 0.140f; atm.ambient_sky[2]    = 0.210f;
    atm.exposure           = 1.08f;
    atm.sscs_length_m      = 0.36f;
    atm.sscs_thickness     = 0.07f;
    atm.sscs_strength      = 0.88f;
    atm.csm_splits[0]      = 7.0f;  atm.csm_splits[1]      = 19.0f; atm.csm_splits[2]      = 58.0f;
    atm.csm_bias           = 0.0007f;
    atm.vol_scattering     = 0.0055f;
    atm.vol_anisotropy     = 0.72f;
    atm.vol_max_dist       = 40.0f;
    atm.gi_strength        = 0.80f;
    atm.sun_angular_rad    = 0.020f;
    atm.water_ior          = 1.333f;
    atm.water_absorption[0]= 0.45f; atm.water_absorption[1]= 0.16f; atm.water_absorption[2]= 0.08f;
    atm.water_wave_scale   = 2.8f;
    atm.water_wave_strength= 0.12f;
    atm.sharpen_strength   = 0.15f;
    return atm;
}

struct PrebuiltSceneCpu {
    ae::scene::GroundField           ground;
    ae::geo::RiggedCharacter         rig_a;
    ae::geo::RiggedCharacter         rig_b;
    ae::scene::SkinnedActorInstance  actor_a;
    ae::scene::SkinnedActorInstance  actor_b;
    ae::ui::FontAtlas                font_atlas;
    bool                             ttf_loaded = false;
    std::string                      ui_title_ko;
    std::string                      ui_status_ko;
};

struct RegisteredSceneGpu {
    uint32_t m_stone = 0, m_slate = 0, m_basin = 0, m_plinth = 0, m_bronze = 0;
    uint32_t m_water = 0, m_glass = 0, m_actor_a = 0, m_actor_b = 0;

    uint32_t mesh_ground  = T1_INVALID_INDEX;
    uint32_t mesh_water   = T1_INVALID_INDEX;
    uint32_t mesh_column  = T1_INVALID_INDEX;
    uint32_t mesh_wall    = T1_INVALID_INDEX;
    uint32_t mesh_glass   = T1_INVALID_INDEX;
    uint32_t mesh_plinth  = T1_INVALID_INDEX;
    uint32_t mesh_actor_a = T1_INVALID_INDEX;
    uint32_t mesh_actor_b = T1_INVALID_INDEX;

    ImportedGlb glb_avocado{}, glb_cesium{}, glb_box{};
};

PrebuiltSceneCpu build_cpu_scene(const std::string& font_path) {
    PrebuiltSceneCpu sc{};
    sc.ground = ae::scene::GroundField::makeStandardCourse();
    sc.rig_a  = ae::scene::SkinnedActorInstance::buildStandardHighDetailHumanoid(144, 18000, 8);
    sc.rig_b  = ae::scene::SkinnedActorInstance::buildStandardHighDetailHumanoid(128, 16000, 8);

    std::string err;
    if (!ae::scene::SkinnedActorInstance::createFromRiggedCharacter(kEntityActorA, sc.rig_a, sc.actor_a, err) ||
        !ae::scene::SkinnedActorInstance::createFromRiggedCharacter(kEntityActorB, sc.rig_b, sc.actor_b, err)) {
        std::fprintf(stderr, "[R3-B] Failed to build rigged actors: %s\n", err.c_str());
        std::exit(1);
    }

    // Step deterministic grounded poses for Actor #A (-1.05, 1.35) and Actor #B (+1.05, 1.35)
    {
        ae::scene::ActorLocomotionCmd cmd_a{};
        cmd_a.root_x = -1.05f; cmd_a.root_z = 1.35f; cmd_a.root_yaw_rad = kPi + 0.16f;
        cmd_a.walk_phase = 0.0f; cmd_a.speed_mps = 0.0f; cmd_a.crouch_weight = 0.0f;
        cmd_a.lock_left = true; cmd_a.lock_right = true;
        AeFootContactTelemetry ft_a{};
        sc.actor_a.stepAndSkin(40u, sc.ground, cmd_a, 1.0f / 60.0f, 8, ft_a);

        ae::scene::ActorLocomotionCmd cmd_b{};
        cmd_b.root_x = 1.05f; cmd_b.root_z = 1.35f; cmd_b.root_yaw_rad = kPi - 0.16f;
        cmd_b.walk_phase = 0.0f; cmd_b.speed_mps = 0.0f; cmd_b.crouch_weight = 0.0f;
        cmd_b.lock_left = true; cmd_b.lock_right = true;
        AeFootContactTelemetry ft_b{};
        sc.actor_b.stepAndSkin(42u, sc.ground, cmd_b, 1.0f / 60.0f, 8, ft_b);
    }

    sc.ui_title_ko  = "Reify v0.1.0 · 6채널 실렌더 관측 및 인과 역추적";
    sc.ui_status_ko = "엔티티 #B 접지 결함 진단: +50mm 부양 사건 0xCAFE0050 (틱 42)";

    std::vector<uint32_t> cps;
    for (uint32_t cp = 0x20u; cp <= 0x7Eu; ++cp) cps.push_back(cp);
    for (uint32_t cp : ae::ui::utf8_decode_all(sc.ui_title_ko))  cps.push_back(cp);
    for (uint32_t cp : ae::ui::utf8_decode_all(sc.ui_status_ko)) cps.push_back(cp);
    std::sort(cps.begin(), cps.end());
    cps.erase(std::unique(cps.begin(), cps.end()), cps.end());

    ae::ui::FontAtlasConfig fcfg{};
    fcfg.atlas_width  = 1024u;
    fcfg.atlas_height = 1024u;
    fcfg.em_size_px   = 40.0f;
    fcfg.sdf_px_range = 4.0f;
    fcfg.gutter_px    = 2u;
    fcfg.format       = ae::ui::AtlasFormat::MSDF_RGB8;
    sc.ttf_loaded = sc.font_atlas.build_from_ttf_file(font_path, cps, fcfg);
    return sc;
}

RegisteredSceneGpu upload_scene(T1Renderer& renderer, const PrebuiltSceneCpu& sc,
                                const std::string& samples_dir, bool allow_procedural_fallback) {
    RegisteredSceneGpu g{};
    if (sc.ttf_loaded) {
        renderer.upload_ui_font_atlas_rgb8(0u, sc.font_atlas.pixels().data(),
                                           sc.font_atlas.width(), sc.font_atlas.height(), "hangul_msdf");
    }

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

    g.m_stone   = reg_mat(0.56f, 0.50f, 0.42f, 0.04f, 0.68f, T1_MAT_FLAG_MICRO_DETAIL, 2.6f, 0.24f);
    g.m_slate   = reg_mat(0.22f, 0.25f, 0.30f, 0.10f, 0.48f, T1_MAT_FLAG_MICRO_DETAIL, 2.8f, 0.22f);
    g.m_basin   = reg_mat(0.14f, 0.22f, 0.24f, 0.06f, 0.52f, T1_MAT_FLAG_MICRO_DETAIL, 3.0f, 0.20f);
    g.m_plinth  = reg_mat(0.64f, 0.56f, 0.46f, 0.05f, 0.54f, T1_MAT_FLAG_MICRO_DETAIL, 2.4f, 0.20f);
    g.m_bronze  = reg_mat(0.62f, 0.44f, 0.24f, 0.86f, 0.28f, T1_MAT_FLAG_MICRO_DETAIL, 3.2f, 0.14f);
    g.m_water   = reg_mat(0.08f, 0.22f, 0.28f, 0.04f, 0.06f, T1_MAT_FLAG_WATER | T1_MAT_FLAG_DOUBLE_SIDED, 1.0f, 0.0f, 0, 0, 0, 0.82f);
    g.m_glass   = reg_mat(0.34f, 0.76f, 0.90f, 0.05f, 0.08f, T1_MAT_FLAG_TRANSLUCENT | T1_MAT_FLAG_DOUBLE_SIDED, 1.0f, 0.0f, 0.05f, 0.14f, 0.20f, 0.36f);
    g.m_actor_a = reg_mat(0.16f, 0.40f, 0.76f, 0.74f, 0.26f, T1_MAT_FLAG_MICRO_DETAIL, 3.2f, 0.16f);
    g.m_actor_b = reg_mat(0.82f, 0.26f, 0.16f, 0.28f, 0.36f, T1_MAT_FLAG_MICRO_DETAIL, 2.8f, 0.18f);

    std::vector<ReifyVertex> v;
    std::vector<uint32_t>    i;

    build_ground_mesh(sc.ground, g.m_stone, g.m_slate, g.m_basin, v, i);
    g.mesh_ground = renderer.register_static_mesh(v.data(), static_cast<uint32_t>(v.size()), i.data(), static_cast<uint32_t>(i.size()));

    build_water_plane_mesh(g.m_water, v, i);
    g.mesh_water = renderer.register_static_mesh(v.data(), static_cast<uint32_t>(v.size()), i.data(), static_cast<uint32_t>(i.size()));

    v.clear(); i.clear();
    append_fluted_column(v, i, 0.34f, 4.4f, 28, 12, g.m_plinth, g.m_slate);
    g.mesh_column = renderer.register_static_mesh(v.data(), static_cast<uint32_t>(v.size()), i.data(), static_cast<uint32_t>(i.size()));

    v.clear(); i.clear();
    append_box(v, i, {0.0f, 2.2f, 0.0f}, {5.2f, 2.2f, 0.30f}, g.m_stone, 0.35f);
    g.mesh_wall = renderer.register_static_mesh(v.data(), static_cast<uint32_t>(v.size()), i.data(), static_cast<uint32_t>(i.size()));

    v.clear(); i.clear();
    append_box(v, i, {0.0f, 1.45f, 0.0f}, {1.25f, 1.35f, 0.04f}, g.m_glass, 0.8f);
    g.mesh_glass = renderer.register_static_mesh(v.data(), static_cast<uint32_t>(v.size()), i.data(), static_cast<uint32_t>(i.size()));

    v.clear(); i.clear();
    append_box(v, i, {0.0f, 0.32f, 0.0f}, {0.42f, 0.32f, 0.42f}, g.m_plinth, 1.0f);
    append_box(v, i, {0.0f, 0.66f, 0.0f}, {0.48f, 0.04f, 0.48f}, g.m_slate,  1.0f);
    g.mesh_plinth = renderer.register_static_mesh(v.data(), static_cast<uint32_t>(v.size()), i.data(), static_cast<uint32_t>(i.size()));

    // Register 32-bone GPU DQS Skinned Actors #A and #B
    {
        auto bva = make_skin_bind_verts(sc.rig_a, g.m_actor_a);
        g.mesh_actor_a = renderer.register_skinned_mesh(
            bva.data(), static_cast<uint32_t>(bva.size()),
            sc.rig_a.bodyMesh.indices.data(), static_cast<uint32_t>(sc.rig_a.bodyMesh.indices.size()), 32u);

        auto bvb = make_skin_bind_verts(sc.rig_b, g.m_actor_b);
        g.mesh_actor_b = renderer.register_skinned_mesh(
            bvb.data(), static_cast<uint32_t>(bvb.size()),
            sc.rig_b.bodyMesh.indices.data(), static_cast<uint32_t>(sc.rig_b.bodyMesh.indices.size()), 32u);
    }

    // Load External Khronos GLB Assets. When an explicit samples_dir is specified (allow_procedural_fallback == false),
    // NEVER silently fall back to a procedural box on missing/corrupt GLB — fail closed instead!
    if (!samples_dir.empty()) {
        const float c_avo[3] = {0.32f, 0.56f, 0.24f};
        const float c_ces[3] = {0.74f, 0.76f, 0.70f};
        const float c_box[3] = {0.88f, 0.88f, 0.88f};
        if (fs::exists(fs::path(samples_dir) / "Avocado.glb")) {
            g.glb_avocado = load_external_glb(renderer, (fs::path(samples_dir) / "Avocado.glb").string(), c_avo, 0.42f, 0.02f);
        }
        if (fs::exists(fs::path(samples_dir) / "CesiumMan.glb")) {
            g.glb_cesium = load_external_glb(renderer, (fs::path(samples_dir) / "CesiumMan.glb").string(), c_ces, 0.55f, 0.08f);
        }
        if (fs::exists(fs::path(samples_dir) / "BoxTextured.glb")) {
            g.glb_box = load_external_glb(renderer, (fs::path(samples_dir) / "BoxTextured.glb").string(), c_box, 0.48f, 0.05f);
        }
    }
    if (!g.glb_avocado.ok && allow_procedural_fallback) {
        const uint32_t m_avo = reg_mat(0.32f, 0.56f, 0.24f, 0.02f, 0.42f, T1_MAT_FLAG_MICRO_DETAIL, 2.4f, 0.18f);
        std::vector<ReifyVertex> pv;
        std::vector<uint32_t>    pi;
        append_box(pv, pi, {0.0f, 0.36f, 0.0f}, {0.22f, 0.36f, 0.22f}, m_avo, 1.0f);
        g.glb_avocado.name              = "procedural_avocado_fallback";
        g.glb_avocado.mat_id            = m_avo;
        g.glb_avocado.mesh_id           = renderer.register_static_mesh(pv.data(), static_cast<uint32_t>(pv.size()),
                                                                        pi.data(), static_cast<uint32_t>(pi.size()));
        g.glb_avocado.verts             = static_cast<uint32_t>(pv.size());
        g.glb_avocado.tris              = static_cast<uint32_t>(pi.size() / 3u);
        g.glb_avocado.height_m          = 0.72f;
        g.glb_avocado.ok                = true;
        g.glb_avocado.from_external_glb = false;
    }
    return g;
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
            gc.kind         = c.kind;
            gc.flags        = (atlas.format() == ae::ui::AtlasFormat::MSDF_RGB8)
                                  ? T1_UI_FLAG_MSDF_RGB8 : T1_UI_FLAG_SDF_R8;
            gc.texture_id   = 0u;
            gc.color_rgba8  = c.color_rgba8;
            gc.rect[0]      = c.rect.x; gc.rect[1] = c.rect.y; gc.rect[2] = c.rect.w; gc.rect[3] = c.rect.h;
            gc.clip_rect[0] = c.clip_rect.x; gc.clip_rect[1] = c.clip_rect.y;
            gc.clip_rect[2] = c.clip_rect.w; gc.clip_rect[3] = c.clip_rect.h;
            gc.uv_rect[0]   = c.uv_rect.x; gc.uv_rect[1] = c.uv_rect.y;
            gc.uv_rect[2]   = c.uv_rect.w; gc.uv_rect[3] = c.uv_rect.h;
            gc.sdf_px_range = c.sdf_px_range;
            gc.extra[0]     = static_cast<float>(atlas.width());
            gc.extra[1]     = static_cast<float>(atlas.height());
            out_cmds.push_back(gc);
        }
    });
}

struct RecordedDrawIndices {
    uint32_t draw_actor_a    = 0u;
    uint32_t draw_actor_b    = 0u;
    uint32_t draw_glb_avocado = 0u;
    uint32_t draw_ui_title_first = 0u;
    uint32_t draw_ui_title_last  = 0u;
};

RecordedDrawIndices record_inspect_scene(
    T1FrameRecorder& rec,
    const PrebuiltSceneCpu& sc,
    const RegisteredSceneGpu& g,
    const AeFrameCameraV3& cam,
    float actor_b_y_offset_m,
    uint64_t actor_b_cause_event,
    uint64_t actor_b_cause_tick,
    bool show_ui) {

    RecordedDrawIndices rdi{};
    rec.reset(cam.width, cam.height);
    rec.set_atmosphere(make_inspect_atmosphere());
    rec.set_time_sec(42.0f / 60.0f);
    rec.set_character_shadows_enabled(true);
    rec.set_csm_enabled(true);
    rec.set_sscs_enabled(true);

    AeFrameRecorderV3 v3 = rec.make_v3_table();
    v3.set_camera(&rec, &cam);

    auto push_inst = [&](uint32_t entity_id, uint32_t mesh_id, uint32_t mat_override,
                         const float m[16], uint32_t flags,
                         uint64_t cause_ev, uint64_t cause_tick,
                         uint32_t skin_off = T1_INVALID_INDEX) -> uint32_t {
        if (mesh_id == T1_INVALID_INDEX) return T1_INVALID_INDEX;
        const uint32_t idx = static_cast<uint32_t>(rec.instances().size());
        rec.set_causal_context(cause_ev, cause_tick, entity_id);
        AeFrameInstance3DV3 inst{};
        inst.instance_id      = entity_id;
        inst.mesh_id          = mesh_id;
        inst.material_id      = mat_override;
        inst.flags            = flags;
        inst.skin_pose_offset = skin_off;
        std::memcpy(inst.transform,      m, sizeof(float) * 16);
        std::memcpy(inst.prev_transform, m, sizeof(float) * 16);
        v3.push_instance_3d(&rec, &inst);
        return idx;
    };

    float id_m[16], trs[16];
    write_identity_mat4(id_m);
    const uint32_t f_static = T1_INST_FLAG_CAST_SHADOW | T1_INST_FLAG_RECEIVE_SHADOW;
    const uint32_t f_actor  = T1_INST_FLAG_CAST_SHADOW | T1_INST_FLAG_RECEIVE_SHADOW | T1_INST_FLAG_IS_ACTOR;

    // 1. Courtyard Terrain & Reflective Water Basin
    push_inst(kEntityTerrain, g.mesh_ground, T1_INVALID_INDEX, id_m, f_static, kEventTerrainInit, kTickInit);
    push_inst(kEntityWater,   g.mesh_water,  g.m_water, id_m, T1_INST_FLAG_RECEIVE_SHADOW, kEventTerrainInit, kTickInit);

    // 2. Architectural Columns, Rear Occluder Wall, and Translucent Glass Screens (generates multi-layer Overdraw!)
    uint32_t arch_id = 300u;
    for (int i = 0; i < 4; ++i) {
        const float z = 1.4f + static_cast<float>(i) * 2.4f;
        write_trs_mat4(trs, -4.35f, 0.0f, z, 0.0f, 1.0f);
        push_inst(arch_id++, g.mesh_column, T1_INVALID_INDEX, trs, f_static, kEventTerrainInit, kTickInit);
        write_trs_mat4(trs,  4.35f, 0.0f, z, 0.0f, 1.0f);
        push_inst(arch_id++, g.mesh_column, T1_INVALID_INDEX, trs, f_static, kEventTerrainInit, kTickInit);
    }
    write_trs_mat4(trs, 0.0f, 0.0f, 10.4f, 0.0f, 1.0f);
    push_inst(arch_id++, g.mesh_wall, T1_INVALID_INDEX, trs, f_static, kEventTerrainInit, kTickInit);

    // Translucent glass panels flanking the water basin (intentional overdraw overlap with columns/water!)
    write_trs_mat4(trs, -2.55f, 0.0f, 4.45f, kPi * 0.5f, 1.0f);
    push_inst(arch_id++, g.mesh_glass, g.m_glass, trs, T1_INST_FLAG_RECEIVE_SHADOW, kEventTerrainInit, kTickInit);
    write_trs_mat4(trs,  2.55f, 0.0f, 4.45f, kPi * 0.5f, 1.0f);
    push_inst(arch_id++, g.mesh_glass, g.m_glass, trs, T1_INST_FLAG_RECEIVE_SHADOW, kEventTerrainInit, kTickInit);

    // 3. Foreground Pedestal + External Khronos GLB Assets
    write_trs_mat4(trs, 0.0f, 0.0f, 2.05f, 0.0f, 1.0f);
    push_inst(arch_id++, g.mesh_plinth, T1_INVALID_INDEX, trs, f_static, kEventTerrainInit, kTickInit);

    if (g.glb_avocado.ok) {
        const float s = 0.72f / g.glb_avocado.height_m;
        write_trs_mat4(trs, 0.0f, 0.70f, 2.05f, 0.40f, s);
        rdi.draw_glb_avocado = push_inst(kEntityGlbAvocado, g.glb_avocado.mesh_id, T1_INVALID_INDEX,
                                         trs, f_static, kEventGlbAvocado, kTickGlbSpawn);
    }
    if (g.glb_cesium.ok) {
        const float s = 1.65f / g.glb_cesium.height_m;
        write_trs_mat4(trs, -2.65f, 0.0f, 2.15f, kPi - 0.30f, s);
        push_inst(kEntityGlbCesium, g.glb_cesium.mesh_id, T1_INVALID_INDEX,
                  trs, f_static, kEventGlbCesium, kTickGlbSpawn + 1u);
    }
    if (g.glb_box.ok) {
        const float s = 0.76f / g.glb_box.height_m;
        write_trs_mat4(trs, 2.55f, 0.0f, 2.10f, -0.45f, s);
        push_inst(kEntityGlbBox, g.glb_box.mesh_id, T1_INVALID_INDEX,
                  trs, f_static, kEventGlbBox, kTickGlbSpawn + 2u);
    }

    // 4. 32-Bone GPU DQS Skinned Actors #A (grounded 0mm) & #B (faulted +50mm or baseline 0mm)
    auto upload_pose = [&](const ae::scene::SkinnedActorInstance& act) -> uint32_t {
        std::array<T1DualQuat, 32> dqs{};
        const auto& src = act.boneDualQuats();
        for (size_t b = 0; b < 32u && b < src.size(); ++b) {
            std::memcpy(dqs[b].real, src[b].real, sizeof(float) * 4);
            std::memcpy(dqs[b].dual, src[b].dual, sizeof(float) * 4);
        }
        return rec.push_skin_pose(dqs.data(), dqs.data(), 32u);
    };

    const uint32_t skin_off_a = upload_pose(sc.actor_a);
    rdi.draw_actor_a = push_inst(kEntityActorA, g.mesh_actor_a, g.m_actor_a, id_m, f_actor,
                                 kEventActorAMove, kTickActorAMove, skin_off_a);

    float mat_b[16];
    write_identity_mat4(mat_b);
    mat_b[13] = actor_b_y_offset_m; // +0.050m (+50mm) fault offset!
    const uint32_t skin_off_b = upload_pose(sc.actor_b);
    rdi.draw_actor_b = push_inst(kEntityActorB, g.mesh_actor_b, g.m_actor_b, mat_b, f_actor,
                                 actor_b_cause_event, actor_b_cause_tick, skin_off_b);

    // 5. Lights (Golden-hour directional sun + 2 warm/cool point fill lights)
    // Note: AeFrameLightV3::direction is the light travel direction (pointing DOWN from sky -> ground).
    {
        AeFrameLightV3 sun{};
        sun.light_type   = 0u;
        sun.direction[0] = -0.54f; sun.direction[1] = -0.58f; sun.direction[2] = 0.46f;
        sun.color[0]     = 1.00f;  sun.color[1]     = 0.90f;  sun.color[2]     = 0.76f;
        sun.intensity    = 4.2f;
        sun.range        = 100.0f;
        sun.volumetric   = 1.0f;
        v3.push_light(&rec, &sun);

        AeFrameLightV3 p0{};
        p0.light_type  = 1u;
        p0.position[0] = -2.2f; p0.position[1] = 1.8f; p0.position[2] = 2.6f;
        p0.color[0]    = 1.0f;  p0.color[1]    = 0.65f; p0.color[2]    = 0.30f;
        p0.intensity   = 2.8f;  p0.range       = 9.0f;  p0.volumetric  = 0.5f;
        v3.push_light(&rec, &p0);

        AeFrameLightV3 p1{};
        p1.light_type  = 1u;
        p1.position[0] = 2.2f;  p1.position[1] = 1.8f; p1.position[2] = 2.6f;
        p1.color[0]    = 0.35f; p1.color[1]    = 0.72f; p1.color[2]    = 1.0f;
        p1.intensity   = 2.4f;  p1.range       = 9.0f;  p1.volumetric  = 0.5f;
        v3.push_light(&rec, &p1);
    }

    // 6. 2D UTF-8 Hangul MSDF UI Overlay (tagged with explicit entity/cause_event/cause_tick!)
    if (show_ui && sc.ttf_loaded) {
        rec.set_causal_context(kEventUiPanel, kTickFault, kEntityUiPanel);
        AeFrame2DRectV3 panel{};
        panel.elem_id     = kEntityUiPanel;
        panel.x           = 28.0f;
        panel.y           = 24.0f;
        panel.w           = 1040.0f;
        panel.h           = 104.0f;
        panel.fill_rgba8  = 0xD8181410u; // ABGR: dark translucent slate
        v3.push_2d_rect(&rec, &panel);

        rec.set_causal_context(kEventUiTitleKo, kTickFault, kEntityUiTitleKo);
        rdi.draw_ui_title_first = static_cast<uint32_t>(rec.ui_cmds().size());
        AeFrame2DTextV3 t1{};
        t1.elem_id       = kEntityUiTitleKo;
        t1.x             = 48.0f;
        t1.y             = 40.0f;
        t1.font_px       = 34.0f;
        t1.color_rgba8   = 0xFFF2E8D8u;
        t1.text_byte_len = static_cast<uint32_t>(sc.ui_title_ko.size());
        v3.push_2d_text_utf8(&rec, &t1, sc.ui_title_ko.c_str());
        rdi.draw_ui_title_last = static_cast<uint32_t>(rec.ui_cmds().size());

        rec.set_causal_context(kEventUiStatusKo, kTickFault, kEntityUiStatusKo);
        AeFrame2DTextV3 t2{};
        t2.elem_id       = kEntityUiStatusKo;
        t2.x             = 48.0f;
        t2.y             = 86.0f;
        t2.font_px       = 24.0f;
        t2.color_rgba8   = 0xFF60B8FFu; // warm amber highlight
        t2.text_byte_len = static_cast<uint32_t>(sc.ui_status_ko.size());
        v3.push_2d_text_utf8(&rec, &t2, sc.ui_status_ko.c_str());
    }

    rec.clear_causal_context();
    return rdi;
}

// Find a representative interior pixel of an entity at a chosen vertical fraction (0.0 = top, 0.5 = torso, 1.0 = foot)
bool find_entity_pixel_at_y_frac(const InspectCapture& cap, uint32_t entity_id,
                                 const std::string& pass_filter, float y_frac,
                                 uint32_t& out_x, uint32_t& out_y) {
    CausalReverseQuery q(cap);
    std::vector<std::pair<uint32_t, uint32_t>> pts;
    uint32_t min_y = cap.output_height, max_y = 0u;
    for (uint32_t y = 0u; y < cap.output_height; ++y) {
        for (uint32_t x = 0u; x < cap.output_width; ++x) {
            const uint32_t packed = cap.packed_id[static_cast<size_t>(y) * cap.output_width + x];
            const UnpackedInspectId u = unpack_inspect_id(packed);
            if (!u.valid) continue;
            const auto& tbl = u.is_ui_pass ? cap.draw_table_ui : cap.draw_table_3d;
            if (u.draw_index >= tbl.size()) continue;
            const auto& rec = tbl[u.draw_index];
            if (rec.entity_id != entity_id) continue;
            if (!pass_filter.empty() && rec.pass_name != pass_filter) continue;
            pts.emplace_back(x, y);
            min_y = std::min(min_y, y);
            max_y = std::max(max_y, y);
        }
    }
    if (pts.empty()) return false;

    const uint32_t target_y = min_y + static_cast<uint32_t>(std::lround(
        std::clamp(y_frac, 0.0f, 1.0f) * static_cast<float>(max_y - min_y)));
    std::vector<uint32_t> row_xs;
    for (int dy = 0; dy <= 8 && row_xs.empty(); ++dy) {
        for (const auto& p : pts) {
            if (std::abs(static_cast<int>(p.second) - static_cast<int>(target_y)) <= dy) {
                row_xs.push_back(p.first);
            }
        }
    }
    if (row_xs.empty()) return false;
    std::sort(row_xs.begin(), row_xs.end());
    out_x = row_xs[row_xs.size() / 2u];
    // Pick exact pixel on that x closest to target_y
    uint32_t best_y = pts[0].second;
    int best_dy = 1000000;
    for (const auto& p : pts) {
        if (p.first == out_x) {
            const int d = std::abs(static_cast<int>(p.second) - static_cast<int>(target_y));
            if (d < best_dy) { best_dy = d; best_y = p.second; }
        }
    }
    out_y = best_y;
    (void)q;
    return true;
}

// Compute tight bounding box of two entities' lower foot region for Slot-8 Contact zoom panel
std::array<uint32_t, 4> compute_feet_zoom_rect(const InspectCapture& cap, uint32_t ent_a, uint32_t ent_b) {
    uint32_t min_x = cap.output_width, max_x = 0u;
    uint32_t max_y = 0u;
    for (uint32_t y = 0u; y < cap.output_height; ++y) {
        for (uint32_t x = 0u; x < cap.output_width; ++x) {
            const UnpackedInspectId u = unpack_inspect_id(cap.packed_id[static_cast<size_t>(y) * cap.output_width + x]);
            if (!u.valid || u.is_ui_pass || u.draw_index >= cap.draw_table_3d.size()) continue;
            const uint32_t eid = cap.draw_table_3d[u.draw_index].entity_id;
            if (eid == ent_a || eid == ent_b) {
                min_x = std::min(min_x, x);
                max_x = std::max(max_x, x);
                max_y = std::max(max_y, y);
            }
        }
    }
    if (min_x >= max_x || max_y == 0u) return {0u, 0u, 0u, 0u};
    const uint32_t pad_x = 90u;
    const uint32_t x0 = (min_x > pad_x) ? (min_x - pad_x) : 0u;
    const uint32_t x1 = std::min(cap.output_width, max_x + pad_x);
    const uint32_t w  = std::max(x1 - x0, 160u);
    const uint32_t h  = std::max<uint32_t>((w * 9u) / 16u, 140u);
    const uint32_t y_bot = std::min(cap.output_height, max_y + 42u);
    const uint32_t y0 = (y_bot > h) ? (y_bot - h) : 0u;
    return {x0, y0, std::min(w, cap.output_width - x0), std::min(h, cap.output_height - y0)};
}

struct TierDeterminismReport {
    QualityTier tier = QualityTier::T1;
    bool hashes_3x_match = false;
    uint32_t nan_inf_count = 0u;
    uint32_t max_overdraw = 0u;
    double avg_overdraw = 0.0;
    InspectChannelHashes hashes{};
    bool proof1_actor_a_ok = false;
    bool proof2_glb_ok     = false;
    bool proof3_ui_ko_ok   = false;
    bool proof4_fault_b_ok = false;
    bool control_a_grounded_ok = false;
    bool control_b_grounded_ok = false;
    CausalPixelQueryResult q_actor_a{};
    CausalPixelQueryResult q_glb{};
    CausalPixelQueryResult q_ui_ko{};
    CausalPixelQueryResult q_fault_b{};
    CausalPixelQueryResult q_control_a_foot{};
    CausalPixelQueryResult q_control_b_grounded_foot{};
};

struct TierBenchReport {
    QualityTier tier = QualityTier::T1;
    uint32_t sample_frames = 0u;
    PercentileStats baseline_no_alloc_gpu_ms{};
    PercentileStats inspect_ready_off_gpu_ms{};
    PercentileStats inspect_on_gpu_only_ms{};
    PercentileStats inspect_on_readback_gpu_ms{};
    PercentileStats inspect_on_readback_wall_ms{};
    double off_regression_ms  = 0.0;
    double off_regression_pct = 0.0;
    double on_gpu_overhead_ms  = 0.0;
    double on_gpu_overhead_pct = 0.0;
};

} // namespace

int main(int argc, char** argv) {
    std::string out_dir     = "./r3b_inspect_out";
    std::string samples_dir;
    bool samples_dir_explicit = false;
    if (const char* env_samples = std::getenv("REIFY_GLB_SAMPLES_DIR"); env_samples && env_samples[0] != '\0') {
        samples_dir = env_samples;
        samples_dir_explicit = true;
    } else {
        for (const char* cand : {"./sample_assets", "../sample_assets", "./tests/assets/glb", "../tests/assets/glb"}) {
            if (fs::exists(fs::path(cand) / "Avocado.glb")) {
                samples_dir = cand;
                break;
            }
        }
    }
    std::string font_path   = ae::ui::FontAtlas::default_sdk_font_path();
    uint32_t bench_frames   = 300u;

    for (int i = 1; i < argc; ++i) {
        const std::string arg = argv[i];
        if (arg == "--out" && i + 1 < argc)               out_dir = argv[++i];
        else if (arg == "--samples-dir" && i + 1 < argc)  { samples_dir = argv[++i]; samples_dir_explicit = true; }
        else if (arg == "--font" && i + 1 < argc)         font_path = argv[++i];
        else if (arg == "--bench-frames" && i + 1 < argc) bench_frames = static_cast<uint32_t>(std::atoi(argv[++i]));
    }
    fs::create_directories(out_dir);

    std::printf("===========================================================================\n");
    std::printf(" Track R3-B: Real-Render 6-Channel Inspect & Causal Reverse Query Suite\n");
    std::printf(" Out: %s | GLB: %s | Font: %s | Bench n=%u\n",
                out_dir.c_str(), samples_dir.empty() ? "<procedural_fallback>" : samples_dir.c_str(),
                font_path.c_str(), bench_frames);
    std::printf("===========================================================================\n");

    PrebuiltSceneCpu cpu_scene = build_cpu_scene(font_path);
    if (!cpu_scene.ttf_loaded) {
        std::fprintf(stderr, "[R3-B][FAIL] Could not load Hangul TTF font: %s\n", font_path.c_str());
        return 1;
    }

    AeFrameCameraV3 cam{};
    cam.width       = 1920u;
    cam.height      = 1080u;
    cam.aspect      = 1920.0f / 1080.0f;
    cam.exposure    = 1.08f;
    cam.fov_y_deg   = 44.0f;
    cam.z_near      = 0.1f;
    cam.z_far       = 160.0f;
    cam.position[0] = 0.0f;  cam.position[1] = 1.26f; cam.position[2] = -2.45f;
    cam.target[0]   = 0.0f;  cam.target[1]   = 0.86f; cam.target[2]   = 1.55f;
    cam.up[0]       = 0.0f;  cam.up[1]       = 1.0f;  cam.up[2]       = 0.0f;

    bool all_ok = true;
    bool external_glb_loaded = false;
    std::string gpu_name = "unknown";
    uint32_t val_errors = 0u, val_warnings = 0u;
    VramBreakdown vram_no_inspect{}, vram_with_inspect{};
    std::array<TierDeterminismReport, 3> det_reports{};
    InspectCapture canonical_t3_capture{};
    std::vector<InspectProbeOverlay> canonical_probes;

    // =========================================================================
    // PHASE 1: Validation + 3x 0-bit Determinism + 4 Causal Proofs (T1 / T2 / T3)
    // =========================================================================
    {
        T1VulkanDevice dev;
        T1DeviceConfig dcfg{};
        dcfg.enable_validation  = true;
        dcfg.enable_swapchain   = false;
        dcfg.enable_mesh_shader = true;
        dcfg.enable_ray_query   = true;
        std::string err;
        if (!dev.init(dcfg, err)) {
            std::fprintf(stderr, "[R3-B][FAIL] Vulkan init failed: %s\n", err.c_str());
            return 1;
        }
        gpu_name = dev.caps().device_name;
        VkPhysicalDeviceProperties pprops{};
        vkGetPhysicalDeviceProperties(dev.phys(), &pprops);
        std::printf("[R3-B] Device: %s | Vulkan %u.%u.%u | MeshShader=%s | RayQuery=%s | FragAtomics=%s | Validation=ON\n",
                    gpu_name.c_str(),
                    VK_API_VERSION_MAJOR(pprops.apiVersion),
                    VK_API_VERSION_MINOR(pprops.apiVersion),
                    VK_API_VERSION_PATCH(pprops.apiVersion),
                    dev.mesh_shader_enabled() ? "YES" : "NO",
                    dev.ray_query_enabled() ? "YES" : "NO",
                    dev.fragment_stores_and_atomics_enabled() ? "YES" : "NO");

        T1Renderer renderer;
        T1RendererConfig rcfg{};
        rcfg.width          = 1920u;
        rcfg.height         = 1080u;
        rcfg.output_width   = 1920u;
        rcfg.output_height  = 1080u;
        rcfg.max_tier       = QualityTier::T3;
        rcfg.active_tier    = QualityTier::T1;
        rcfg.enable_inspect = true;
        if (!renderer.init(dev, rcfg, err)) {
            std::fprintf(stderr, "[R3-B][FAIL] Renderer init failed: %s\n", err.c_str());
            return 1;
        }
        auto writeFailClosedGlbMetrics = [&](const std::string& reason) {
            std::ofstream mf(fs::path(out_dir) / "METRICS.json", std::ios::binary);
            mf << "{\n"
               << "  \"schema\": \"reify.r3b_metrics/1\",\n"
               << "  \"overall_pass\": false,\n"
               << "  \"asset_source\": \"external_glb_load_failed\",\n"
               << "  \"external_glb_loaded\": false,\n"
               << "  \"proof2_external_glb\": false,\n"
               << "  \"proof2_procedural_asset\": false,\n"
               << "  \"error\": \"" << reason << "\"\n"
               << "}\n";
        };
        if (samples_dir_explicit && !fs::exists(fs::path(samples_dir) / "Avocado.glb")) {
            std::fprintf(stderr, "[R3-B][FAIL] External Khronos Avocado.glb not found in explicit --samples-dir/REIFY_GLB_SAMPLES_DIR: %s\n",
                         samples_dir.c_str());
            writeFailClosedGlbMetrics("Avocado.glb not found in explicit samples_dir");
            renderer.shutdown();
            dev.shutdown();
            return 1;
        }
        const bool allow_fallback = !samples_dir_explicit;
        RegisteredSceneGpu gpu_scene = upload_scene(renderer, cpu_scene, samples_dir, allow_fallback);
        if (!gpu_scene.glb_avocado.ok || (samples_dir_explicit && !gpu_scene.glb_avocado.from_external_glb)) {
            std::fprintf(stderr, "[R3-B][FAIL] External Khronos Avocado.glb failed to load (corrupt/invalid GLB, fail-closed without procedural fallback) from: %s\n",
                         samples_dir.empty() ? "<unset>" : samples_dir.c_str());
            writeFailClosedGlbMetrics("Failed to decode external Avocado.glb from explicit samples_dir");
            renderer.shutdown();
            dev.shutdown();
            return 1;
        }
        external_glb_loaded = gpu_scene.glb_avocado.from_external_glb;
        std::printf("[R3-B] AssetSource=%s | external_glb_loaded=%s\n",
                    external_glb_loaded ? "external_glb" : "procedural_fallback",
                    external_glb_loaded ? "true" : "false");
        vram_with_inspect = renderer.vram_breakdown();

        T1FrameRecorder rec_fault;
        attach_hangul_expander(rec_fault, cpu_scene.font_atlas, cam.width, cam.height);
        const RecordedDrawIndices rdi_fault = record_inspect_scene(
            rec_fault, cpu_scene, gpu_scene, cam,
            0.050f, kEventActorBFault, kTickFault, true); // +50mm float fault on Actor #B!

        T1FrameRecorder rec_ctrl;
        attach_hangul_expander(rec_ctrl, cpu_scene.font_atlas, cam.width, cam.height);
        (void)record_inspect_scene(
            rec_ctrl, cpu_scene, gpu_scene, cam,
            0.0f, kEventActorBGround, kTickActorBGround, true); // 0mm grounded control for Actor #B!

        const QualityTier tiers[3] = {QualityTier::T1, QualityTier::T2, QualityTier::T3};
        for (size_t ti = 0; ti < 3u; ++ti) {
            const QualityTier tier = tiers[ti];
            auto& rep = det_reports[ti];
            rep.tier = tier;
            if (!renderer.set_active_tier(tier)) {
                std::fprintf(stderr, "[R3-B][FAIL] Failed to switch to tier %s\n", tier_name(tier));
                return 1;
            }

            auto capture_deterministic_frame = [&](const T1FrameRecorder& rec, InspectCapture& out_cap) -> bool {
                renderer.reset_temporal_history();
                const int warmup = (tier == QualityTier::T3) ? 3 : 1;
                T1FrameStats st{};
                renderer.set_inspect_enabled(false);
                for (int w = 0; w < warmup; ++w) {
                    if (!renderer.render_frame(rec, false, false, st)) return false;
                }
                renderer.set_inspect_enabled(true);
                T1ReadbackData rb{};
                return renderer.render_frame(rec, true, false, st, &rb, &out_cap);
            };

            InspectCapture cap_runs[3];
            for (int r = 0; r < 3; ++r) {
                if (!capture_deterministic_frame(rec_fault, cap_runs[r])) {
                    std::fprintf(stderr, "[R3-B][FAIL] %s repeat %d render failed\n", tier_name(tier), r);
                    return 1;
                }
            }

            const auto& h0 = cap_runs[0].hashes;
            bool match = true;
            for (int r = 1; r < 3; ++r) {
                const auto& hr = cap_runs[r].hashes;
                match = match &&
                        (hr.rgb_sha256       == h0.rgb_sha256) &&
                        (hr.depth_sha256     == h0.depth_sha256) &&
                        (hr.normal_sha256    == h0.normal_sha256) &&
                        (hr.packed_id_sha256 == h0.packed_id_sha256) &&
                        (hr.shadow_sha256    == h0.shadow_sha256) &&
                        (hr.contact_sha256   == h0.contact_sha256) &&
                        (hr.overdraw_sha256  == h0.overdraw_sha256);
            }
            rep.hashes_3x_match = match;
            rep.nan_inf_count   = cap_runs[0].nan_inf_count;
            rep.max_overdraw    = cap_runs[0].max_overdraw;
            rep.avg_overdraw    = cap_runs[0].avg_overdraw;
            rep.hashes          = h0;

            if (!match || rep.nan_inf_count != 0u) all_ok = false;

            // Execute all 4 mandatory Causal Reverse Queries on cap_runs[0]
            const InspectCapture& cap = cap_runs[0];
            CausalReverseQuery rq(cap);

            // Proof 1: 3D Skinned Actor #A torso pixel
            uint32_t px1 = 0u, py1 = 0u;
            if (find_entity_pixel_at_y_frac(cap, kEntityActorA, "", 0.36f, px1, py1)) {
                rep.q_actor_a = rq.inspect_pixel(px1, py1);
                const float nlen = std::sqrt(
                    rep.q_actor_a.pixel.normal[0] * rep.q_actor_a.pixel.normal[0] +
                    rep.q_actor_a.pixel.normal[1] * rep.q_actor_a.pixel.normal[1] +
                    rep.q_actor_a.pixel.normal[2] * rep.q_actor_a.pixel.normal[2]);
                rep.proof1_actor_a_ok =
                    rep.q_actor_a.valid &&
                    rep.q_actor_a.provenance.hit &&
                    rep.q_actor_a.provenance.entity_id == kEntityActorA &&
                    rep.q_actor_a.provenance.draw_index == rdi_fault.draw_actor_a &&
                    rep.q_actor_a.provenance.mesh_id == gpu_scene.mesh_actor_a &&
                    rep.q_actor_a.provenance.material_id == gpu_scene.m_actor_a &&
                    rep.q_actor_a.provenance.cause_event_id == kEventActorAMove &&
                    rep.q_actor_a.provenance.cause_tick == kTickActorAMove &&
                    rep.q_actor_a.pixel.depth_m > 0.5f &&
                    nlen > 0.85f && nlen < 1.15f;
            }

            // Proof 2: External Khronos GLB (Avocado.glb) pixel
            uint32_t px2 = 0u, py2 = 0u;
            if (find_entity_pixel_at_y_frac(cap, kEntityGlbAvocado, "", 0.50f, px2, py2)) {
                rep.q_glb = rq.inspect_pixel(px2, py2);
                rep.proof2_glb_ok =
                    rep.q_glb.valid &&
                    rep.q_glb.provenance.hit &&
                    rep.q_glb.provenance.entity_id == kEntityGlbAvocado &&
                    rep.q_glb.provenance.draw_index == rdi_fault.draw_glb_avocado &&
                    rep.q_glb.provenance.mesh_id == gpu_scene.glb_avocado.mesh_id &&
                    rep.q_glb.provenance.cause_event_id == kEventGlbAvocado &&
                    rep.q_glb.provenance.cause_tick == kTickGlbSpawn &&
                    std::isfinite(rep.q_glb.pixel.shadow_term) &&
                    rep.q_glb.pixel.shadow_term >= 0.0f && rep.q_glb.pixel.shadow_term <= 1.0f;
            }

            // Proof 3: 2D UTF-8 Hangul UI glyph pixel
            uint32_t px3 = 0u, py3 = 0u;
            if (find_entity_pixel_at_y_frac(cap, kEntityUiTitleKo, "ui_overlay", 0.50f, px3, py3)) {
                rep.q_ui_ko = rq.inspect_pixel(px3, py3);
                rep.proof3_ui_ko_ok =
                    rep.q_ui_ko.valid &&
                    rep.q_ui_ko.provenance.hit &&
                    rep.q_ui_ko.provenance.pass_name == "ui_overlay" &&
                    rep.q_ui_ko.provenance.entity_id == kEntityUiTitleKo &&
                    rep.q_ui_ko.provenance.draw_index >= rdi_fault.draw_ui_title_first &&
                    rep.q_ui_ko.provenance.draw_index <  rdi_fault.draw_ui_title_last &&
                    rep.q_ui_ko.provenance.cause_event_id == kEventUiTitleKo &&
                    rep.q_ui_ko.provenance.cause_tick == kTickFault &&
                    rep.q_ui_ko.pixel.overdraw_count >= 2u;
            }

            // Control A: Grounded Actor #A lowest foot pixel must have strong contact_term > 0.5
            uint32_t pxa_f = 0u, pya_f = 0u;
            if (rq.find_entity_pixel(kEntityActorA, "", true, pxa_f, pya_f)) {
                rep.q_control_a_foot = rq.inspect_pixel(pxa_f, pya_f);
                rep.control_a_grounded_ok =
                    rep.q_control_a_foot.valid &&
                    rep.q_control_a_foot.provenance.entity_id == kEntityActorA &&
                    rep.q_control_a_foot.pixel.contact_term > 0.50f;
            }

            // Proof 4: Grounding Defect Auto-Diagnosis — Actor #B floated +50mm by event 0xCAFE0050 at tick 42
            uint32_t px4 = 0u, py4 = 0u;
            if (rq.find_entity_pixel(kEntityActorB, "", true, px4, py4)) {
                rep.q_fault_b = rq.inspect_pixel(px4, py4);
                rep.proof4_fault_b_ok =
                    rep.q_fault_b.valid &&
                    rep.q_fault_b.provenance.hit &&
                    rep.q_fault_b.provenance.entity_id == kEntityActorB &&
                    rep.q_fault_b.provenance.draw_index == rdi_fault.draw_actor_b &&
                    rep.q_fault_b.provenance.cause_event_id == kEventActorBFault &&
                    rep.q_fault_b.provenance.cause_tick == kTickFault &&
                    rep.q_fault_b.pixel.contact_term == 0.0f;
            }

            // Control B: Grounded Actor #B (0mm) lowest foot pixel must have strong contact_term > 0.5
            InspectCapture cap_ctrl{};
            if (capture_deterministic_frame(rec_ctrl, cap_ctrl)) {
                CausalReverseQuery rq_ctrl(cap_ctrl);
                uint32_t pxb_c = 0u, pyb_c = 0u;
                if (rq_ctrl.find_entity_pixel(kEntityActorB, "", true, pxb_c, pyb_c)) {
                    rep.q_control_b_grounded_foot = rq_ctrl.inspect_pixel(pxb_c, pyb_c);
                    rep.control_b_grounded_ok =
                        rep.q_control_b_grounded_foot.valid &&
                        rep.q_control_b_grounded_foot.provenance.entity_id == kEntityActorB &&
                        rep.q_control_b_grounded_foot.provenance.cause_event_id == kEventActorBGround &&
                        rep.q_control_b_grounded_foot.pixel.contact_term > 0.50f;
                }
            }

            if (!(rep.proof1_actor_a_ok && rep.proof2_glb_ok && rep.proof3_ui_ko_ok &&
                  rep.proof4_fault_b_ok && rep.control_a_grounded_ok && rep.control_b_grounded_ok)) {
                all_ok = false;
            }

            std::printf("[R3-B][%s] 3x-SHA256=%s | NaN/Inf=%u | Overdraw(avg=%.2f, max=%u)\n",
                        tier_name(tier), rep.hashes_3x_match ? "0-BIT-MATCH" : "MISMATCH",
                        rep.nan_inf_count, rep.avg_overdraw, rep.max_overdraw);
            std::printf("  P1(ActorA torso @%u,%u): %s (ent=%u draw=%u mat=%u ev=%s tick=%llu)\n",
                        rep.q_actor_a.pixel.x, rep.q_actor_a.pixel.y,
                        rep.proof1_actor_a_ok ? "PASS" : "FAIL",
                        rep.q_actor_a.provenance.entity_id, rep.q_actor_a.provenance.draw_index,
                        rep.q_actor_a.provenance.material_id,
                        to_hex64(rep.q_actor_a.provenance.cause_event_id).c_str(),
                        static_cast<unsigned long long>(rep.q_actor_a.provenance.cause_tick));
            std::printf("  P2(%s @%u,%u): %s (ent=%u mesh=%u shadow=%.3f ev=%s)\n",
                        external_glb_loaded ? "GLB Avocado    " : "ProceduralAsset",
                        rep.q_glb.pixel.x, rep.q_glb.pixel.y,
                        rep.proof2_glb_ok ? "PASS" : "FAIL",
                        rep.q_glb.provenance.entity_id, rep.q_glb.provenance.mesh_id,
                        rep.q_glb.pixel.shadow_term,
                        to_hex64(rep.q_glb.provenance.cause_event_id).c_str());
            std::printf("  P3(Hangul UI    @%u,%u): %s (pass=%s ent=%u draw=%u overdraw=%u ev=%s)\n",
                        rep.q_ui_ko.pixel.x, rep.q_ui_ko.pixel.y,
                        rep.proof3_ui_ko_ok ? "PASS" : "FAIL",
                        rep.q_ui_ko.provenance.pass_name.c_str(),
                        rep.q_ui_ko.provenance.entity_id, rep.q_ui_ko.provenance.draw_index,
                        rep.q_ui_ko.pixel.overdraw_count,
                        to_hex64(rep.q_ui_ko.provenance.cause_event_id).c_str());
            std::printf("  P4(FaultB +50mm @%u,%u): %s (ent=%u ev=%s tick=%llu contact=%.4f | ctrlA=%.4f ctrlB=%.4f)\n",
                        rep.q_fault_b.pixel.x, rep.q_fault_b.pixel.y,
                        (rep.proof4_fault_b_ok && rep.control_a_grounded_ok && rep.control_b_grounded_ok) ? "PASS" : "FAIL",
                        rep.q_fault_b.provenance.entity_id,
                        to_hex64(rep.q_fault_b.provenance.cause_event_id).c_str(),
                        static_cast<unsigned long long>(rep.q_fault_b.provenance.cause_tick),
                        rep.q_fault_b.pixel.contact_term,
                        rep.q_control_a_foot.pixel.contact_term,
                        rep.q_control_b_grounded_foot.pixel.contact_term);

            if (tier == QualityTier::T3) {
                canonical_t3_capture = cap;
                canonical_probes = {
                    {rep.q_actor_a.pixel.x, rep.q_actor_a.pixel.y, "P1:ACTOR_A", { 80u, 220u, 255u}},
                    {rep.q_glb.pixel.x,     rep.q_glb.pixel.y,     "P2:GLB",     {100u, 255u, 110u}},
                    {rep.q_ui_ko.pixel.x,   rep.q_ui_ko.pixel.y,   "P3:UI_KO",   {255u, 220u,  60u}},
                    {rep.q_fault_b.pixel.x, rep.q_fault_b.pixel.y, "P4:FAULT_B", {255u,  70u,  70u}},
                };
            }
        }

        val_errors   = dev.validation_error_count();
        val_warnings = dev.validation_warning_count();
        std::printf("[R3-B] Vulkan Validation Layer: errors=%u warnings=%u\n", val_errors, val_warnings);
        if (val_errors != 0u || val_warnings != 0u) all_ok = false;

        renderer.shutdown();
        dev.shutdown();
    }

    // Export 6-channel PNGs + 4x2 comprehensive sheet (`r3b_inspect_6ch_sheet.png`) + `inspect_pixel_samples.json`
    {
        if (!canonical_t3_capture.export_channel_pngs((fs::path(out_dir) / "channels_t3").string())) {
            std::fprintf(stderr, "[R3-B][FAIL] Failed to export individual channel PNGs\n");
            all_ok = false;
        }
        const auto zoom_rect = compute_feet_zoom_rect(canonical_t3_capture, kEntityActorA, kEntityActorB);
        const std::string sheet_path = (fs::path(out_dir) / "r3b_inspect_6ch_sheet.png").string();
        if (!canonical_t3_capture.export_6ch_sheet_png(
                sheet_path, canonical_probes, zoom_rect,
                "7. CONTACT ZOOM: #A(0MM) VS #B(+50MM 0XCAFE0050)")) {
            std::fprintf(stderr, "[R3-B][FAIL] Failed to export %s\n", sheet_path.c_str());
            all_ok = false;
        }

        const auto& t3_rep = det_reports[2];
        std::ofstream sf(fs::path(out_dir) / "inspect_pixel_samples.json", std::ios::binary);
        sf << "{\n"
           << "  \"schema\": \"reify.inspect_pixel_samples/1\",\n"
           << "  \"canonical_tier\": \"T3\",\n"
           << "  \"gpu\": \"" << gpu_name << "\",\n"
           << "  \"resolution\": {\"width\": 1920, \"height\": 1080},\n"
           << "  \"samples\": {\n"
           << "    \"proof_1_skinned_actor_torso\": " << t3_rep.q_actor_a.to_json(true) << ",\n"
           << "    \"proof_2_external_khronos_glb\": " << t3_rep.q_glb.to_json(true) << ",\n"
           << "    \"proof_3_hangul_ui_glyph\": " << t3_rep.q_ui_ko.to_json(true) << ",\n"
           << "    \"proof_4_grounding_fault_plus50mm\": " << t3_rep.q_fault_b.to_json(true) << ",\n"
           << "    \"control_actor_a_grounded_foot\": " << t3_rep.q_control_a_foot.to_json(true) << ",\n"
           << "    \"control_actor_b_grounded_foot\": " << t3_rep.q_control_b_grounded_foot.to_json(true) << "\n"
           << "  }\n"
           << "}\n";
    }

    // =========================================================================
    // PHASE 2: Inspect OFF (Baseline & Runtime-OFF) vs Inspect ON Benchmark (Validation OFF)
    // =========================================================================
    std::array<TierBenchReport, 3> bench_reports{};
    {
        T1VulkanDevice dev;
        T1DeviceConfig dcfg{};
        dcfg.enable_validation  = false;
        dcfg.enable_swapchain   = false;
        dcfg.enable_mesh_shader = true;
        dcfg.enable_ray_query   = true;
        std::string err;
        if (!dev.init(dcfg, err)) {
            std::fprintf(stderr, "[R3-B][FAIL] Bench Vulkan init failed: %s\n", err.c_str());
            return 1;
        }

        const QualityTier tiers[3] = {QualityTier::T1, QualityTier::T2, QualityTier::T3};

        // 2A. Baseline renderer with enable_inspect = false (0 bytes inspect VRAM)
        {
            T1Renderer r_base;
            T1RendererConfig rcfg{};
            rcfg.width = 1920u; rcfg.height = 1080u; rcfg.output_width = 1920u; rcfg.output_height = 1080u;
            rcfg.max_tier = QualityTier::T3; rcfg.active_tier = QualityTier::T1;
            rcfg.enable_inspect = false;
            if (!r_base.init(dev, rcfg, err)) {
                std::fprintf(stderr, "[R3-B][FAIL] Bench baseline renderer init failed: %s\n", err.c_str());
                return 1;
            }
            r_base.set_compute_sha256_on_readback(false);
            RegisteredSceneGpu g_base = upload_scene(r_base, cpu_scene, samples_dir, !samples_dir_explicit);
            vram_no_inspect = r_base.vram_breakdown();

            T1FrameRecorder rec;
            attach_hangul_expander(rec, cpu_scene.font_atlas, cam.width, cam.height);
            (void)record_inspect_scene(rec, cpu_scene, g_base, cam, 0.050f, kEventActorBFault, kTickFault, true);

            for (size_t ti = 0; ti < 3u; ++ti) {
                bench_reports[ti].tier = tiers[ti];
                bench_reports[ti].sample_frames = bench_frames;
                r_base.set_active_tier(tiers[ti]);
                r_base.reset_temporal_history();
                T1FrameStats st{};
                for (int w = 0; w < 20; ++w) (void)r_base.render_frame(rec, true, false, st, nullptr);
                std::vector<double> gpu_ms;
                gpu_ms.reserve(bench_frames);
                for (uint32_t f = 0; f < bench_frames; ++f) {
                    (void)r_base.render_frame(rec, true, false, st, nullptr);
                    gpu_ms.push_back(std::max(0.0, st.total_gpu_ms - st.copy_gpu_ms));
                }
                bench_reports[ti].baseline_no_alloc_gpu_ms = compute_percentiles(gpu_ms);
            }
            r_base.shutdown();
        }

        // 2B. Inspect-capable renderer: runtime OFF vs runtime ON (GPU-only) vs runtime ON + 6ch readback
        {
            T1Renderer r_insp;
            T1RendererConfig rcfg{};
            rcfg.width = 1920u; rcfg.height = 1080u; rcfg.output_width = 1920u; rcfg.output_height = 1080u;
            rcfg.max_tier = QualityTier::T3; rcfg.active_tier = QualityTier::T1;
            rcfg.enable_inspect = true;
            if (!r_insp.init(dev, rcfg, err)) {
                std::fprintf(stderr, "[R3-B][FAIL] Bench inspect renderer init failed: %s\n", err.c_str());
                return 1;
            }
            r_insp.set_compute_sha256_on_readback(false); // isolate GPU timing cleanly
            RegisteredSceneGpu g_insp = upload_scene(r_insp, cpu_scene, samples_dir, !samples_dir_explicit);

            T1FrameRecorder rec;
            attach_hangul_expander(rec, cpu_scene.font_atlas, cam.width, cam.height);
            (void)record_inspect_scene(rec, cpu_scene, g_insp, cam, 0.050f, kEventActorBFault, kTickFault, true);

            for (size_t ti = 0; ti < 3u; ++ti) {
                auto& br = bench_reports[ti];
                r_insp.set_active_tier(tiers[ti]);
                T1FrameStats st{};

                // Runtime OFF (pure GPU render time = total_gpu_ms - copy_gpu_ms)
                r_insp.set_inspect_enabled(false);
                r_insp.reset_temporal_history();
                for (int w = 0; w < 20; ++w) (void)r_insp.render_frame(rec, true, false, st, nullptr);
                std::vector<double> off_ms;
                off_ms.reserve(bench_frames);
                for (uint32_t f = 0; f < bench_frames; ++f) {
                    (void)r_insp.render_frame(rec, true, false, st, nullptr);
                    off_ms.push_back(std::max(0.0, st.total_gpu_ms - st.copy_gpu_ms));
                }
                br.inspect_ready_off_gpu_ms = compute_percentiles(off_ms);

                // Runtime ON (pure GPU render time with 6-channel inspect shaders active, excluding readback copy)
                r_insp.set_inspect_enabled(true);
                r_insp.reset_temporal_history();
                for (int w = 0; w < 20; ++w) (void)r_insp.render_frame(rec, true, false, st, nullptr);
                std::vector<double> on_gpu_ms;
                on_gpu_ms.reserve(bench_frames);
                for (uint32_t f = 0; f < bench_frames; ++f) {
                    (void)r_insp.render_frame(rec, true, false, st, nullptr);
                    on_gpu_ms.push_back(std::max(0.0, st.total_gpu_ms - st.copy_gpu_ms));
                }
                br.inspect_on_gpu_only_ms = compute_percentiles(on_gpu_ms);

                // Runtime ON + Full 6-channel GPU copy + CPU finalize + SHA-256 (n = 30 samples)
                const uint32_t rb_n = std::min<uint32_t>(bench_frames, 30u);
                std::vector<double> rb_gpu_ms, rb_wall_ms;
                rb_gpu_ms.reserve(rb_n);
                rb_wall_ms.reserve(rb_n);
                InspectCapture cap_tmp{};
                T1ReadbackData rb_tmp{};
                for (uint32_t f = 0; f < rb_n; ++f) {
                    const auto t0 = std::chrono::steady_clock::now();
                    (void)r_insp.render_frame(rec, true, false, st, &rb_tmp, &cap_tmp);
                    const auto t1 = std::chrono::steady_clock::now();
                    rb_gpu_ms.push_back(st.total_gpu_ms);
                    rb_wall_ms.push_back(std::chrono::duration<double, std::milli>(t1 - t0).count());
                }
                br.inspect_on_readback_gpu_ms  = compute_percentiles(rb_gpu_ms);
                br.inspect_on_readback_wall_ms = compute_percentiles(rb_wall_ms);

                br.off_regression_ms   = br.inspect_ready_off_gpu_ms.median - br.baseline_no_alloc_gpu_ms.median;
                br.off_regression_pct  = (br.baseline_no_alloc_gpu_ms.median > 1e-6)
                    ? (100.0 * br.off_regression_ms / br.baseline_no_alloc_gpu_ms.median) : 0.0;
                br.on_gpu_overhead_ms  = br.inspect_on_gpu_only_ms.median - br.inspect_ready_off_gpu_ms.median;
                br.on_gpu_overhead_pct = (br.inspect_ready_off_gpu_ms.median > 1e-6)
                    ? (100.0 * br.on_gpu_overhead_ms / br.inspect_ready_off_gpu_ms.median) : 0.0;

                std::printf("[R3-B][BENCH %s n=%u] base_med=%.3fms | off_med=%.3fms (%+.3fms, %+.2f%%) | on_gpu_med=%.3fms (%+.3fms, %+.2f%%) | on+6ch_rb_wall=%.2fms\n",
                            tier_name(tiers[ti]), bench_frames,
                            br.baseline_no_alloc_gpu_ms.median,
                            br.inspect_ready_off_gpu_ms.median, br.off_regression_ms, br.off_regression_pct,
                            br.inspect_on_gpu_only_ms.median, br.on_gpu_overhead_ms, br.on_gpu_overhead_pct,
                            br.inspect_on_readback_wall_ms.median);
            }
            r_insp.shutdown();
        }
        dev.shutdown();
    }

    // Write comprehensive METRICS.json
    {
        auto pstats_json = [](const PercentileStats& p) -> std::string {
            std::ostringstream o;
            o << std::fixed << std::setprecision(4)
              << "{\"mean_ms\": " << p.mean
              << ", \"median_ms\": " << p.median
              << ", \"p95_ms\": " << p.p95
              << ", \"p99_ms\": " << p.p99
              << ", \"max_ms\": " << p.max_v << "}";
            return o.str();
        };

        const bool all_p2_ok = det_reports[0].proof2_glb_ok && det_reports[1].proof2_glb_ok && det_reports[2].proof2_glb_ok;
        const bool top_proof2_external_glb = external_glb_loaded && all_p2_ok;
        const bool top_proof2_procedural   = (!external_glb_loaded) && all_p2_ok;
        std::ofstream mf(fs::path(out_dir) / "METRICS.json", std::ios::binary);
        mf << "{\n"
           << "  \"schema\": \"reify.r3b_metrics/1\",\n"
           << "  \"overall_pass\": " << (all_ok ? "true" : "false") << ",\n"
           << "  \"asset_source\": \"" << (external_glb_loaded ? "external_glb" : "procedural_fallback") << "\",\n"
           << "  \"external_glb_loaded\": " << (external_glb_loaded ? "true" : "false") << ",\n"
           << "  \"proof2_external_glb\": " << (top_proof2_external_glb ? "true" : "false") << ",\n"
           << "  \"proof2_procedural_asset\": " << (top_proof2_procedural ? "true" : "false") << ",\n"
           << "  \"hardware\": {\n"
           << "    \"gpu\": \"" << gpu_name << "\",\n"
           << "    \"resolution\": \"1920x1080\",\n"
           << "    \"bench_frames_per_tier\": " << bench_frames << ",\n"
           << "    \"readback_bench_samples\": " << std::min<uint32_t>(bench_frames, 30u) << ",\n"
           << "    \"m4_max_metal_inspect\": \"안 쟀다 (Tokyo RTX PRO 6000 Vulkan 1.4 only)\"\n"
           << "  },\n"
           << "  \"vulkan_validation\": {\n"
           << "    \"errors\": " << val_errors << ",\n"
           << "    \"warnings\": " << val_warnings << "\n"
           << "  },\n"
           << "  \"vram_mb\": {\n"
           << "    \"baseline_no_inspect_total_mb\": " << std::fixed << std::setprecision(2)
           << (static_cast<double>(vram_no_inspect.total_bytes) / (1024.0 * 1024.0)) << ",\n"
           << "    \"with_inspect_total_mb\": "
           << (static_cast<double>(vram_with_inspect.total_bytes) / (1024.0 * 1024.0)) << ",\n"
           << "    \"inspect_delta_mb\": "
           << (static_cast<double>(vram_with_inspect.total_bytes - vram_no_inspect.total_bytes) / (1024.0 * 1024.0)) << "\n"
           << "  },\n"
           << "  \"determinism_and_causal\": [\n";
        for (size_t ti = 0; ti < 3u; ++ti) {
            const auto& r = det_reports[ti];
            mf << "    {\n"
               << "      \"tier\": \"" << tier_name(r.tier) << "\",\n"
               << "      \"repeat_count\": 3,\n"
               << "      \"hashes_0bit_match\": " << (r.hashes_3x_match ? "true" : "false") << ",\n"
               << "      \"nan_inf_count\": " << r.nan_inf_count << ",\n"
               << "      \"avg_overdraw\": " << std::setprecision(4) << r.avg_overdraw << ",\n"
               << "      \"max_overdraw\": " << r.max_overdraw << ",\n"
               << "      \"channel_sha256\": {\n"
               << "        \"rgb\": \"" << r.hashes.rgb_sha256 << "\",\n"
               << "        \"depth\": \"" << r.hashes.depth_sha256 << "\",\n"
               << "        \"normal\": \"" << r.hashes.normal_sha256 << "\",\n"
               << "        \"packed_id\": \"" << r.hashes.packed_id_sha256 << "\",\n"
               << "        \"shadow\": \"" << r.hashes.shadow_sha256 << "\",\n"
               << "        \"contact\": \"" << r.hashes.contact_sha256 << "\",\n"
               << "        \"overdraw\": \"" << r.hashes.overdraw_sha256 << "\"\n"
               << "      },\n"
               << "      \"causal_proofs\": {\n"
               << "        \"asset_source\": \"" << (external_glb_loaded ? "external_glb" : "procedural_fallback") << "\",\n"
               << "        \"proof1_actor_a_torso\": " << (r.proof1_actor_a_ok ? "true" : "false") << ",\n"
               << "        \"proof2_external_glb\": " << ((external_glb_loaded && r.proof2_glb_ok) ? "true" : "false") << ",\n"
               << "        \"proof2_procedural_asset\": " << (((!external_glb_loaded) && r.proof2_glb_ok) ? "true" : "false") << ",\n"
               << "        \"proof3_hangul_ui_glyph\": " << (r.proof3_ui_ko_ok ? "true" : "false") << ",\n"
               << "        \"proof4_fault_b_plus50mm\": " << (r.proof4_fault_b_ok ? "true" : "false") << ",\n"
               << "        \"control_a_grounded_contact\": " << r.q_control_a_foot.pixel.contact_term << ",\n"
               << "        \"control_b_grounded_contact\": " << r.q_control_b_grounded_foot.pixel.contact_term << ",\n"
               << "        \"fault_b_plus50mm_contact\": " << r.q_fault_b.pixel.contact_term << "\n"
               << "      }\n"
               << "    }" << (ti + 1u < 3u ? "," : "") << "\n";
        }
        mf << "  ],\n"
           << "  \"overhead_benchmarks\": [\n";
        for (size_t ti = 0; ti < 3u; ++ti) {
            const auto& b = bench_reports[ti];
            mf << "    {\n"
               << "      \"tier\": \"" << tier_name(b.tier) << "\",\n"
               << "      \"sample_frames\": " << b.sample_frames << ",\n"
               << "      \"baseline_no_inspect_gpu\": " << pstats_json(b.baseline_no_alloc_gpu_ms) << ",\n"
               << "      \"inspect_ready_off_gpu\": " << pstats_json(b.inspect_ready_off_gpu_ms) << ",\n"
               << "      \"inspect_on_gpu_only\": " << pstats_json(b.inspect_on_gpu_only_ms) << ",\n"
               << "      \"inspect_on_with_6ch_readback_gpu\": " << pstats_json(b.inspect_on_readback_gpu_ms) << ",\n"
               << "      \"inspect_on_with_6ch_readback_wall\": " << pstats_json(b.inspect_on_readback_wall_ms) << ",\n"
               << "      \"off_regression_ms\": " << std::setprecision(4) << b.off_regression_ms << ",\n"
               << "      \"off_regression_pct\": " << b.off_regression_pct << ",\n"
               << "      \"on_gpu_overhead_ms\": " << b.on_gpu_overhead_ms << ",\n"
               << "      \"on_gpu_overhead_pct\": " << b.on_gpu_overhead_pct << "\n"
               << "    }" << (ti + 1u < 3u ? "," : "") << "\n";
        }
        mf << "  ]\n"
           << "}\n";
    }

    std::printf("===========================================================================\n");
    std::printf(" [R3-B] FINAL VERDICT: %s\n", all_ok ? "ALL PASS" : "FAIL");
    std::printf("===========================================================================\n");
    return all_ok ? 0 : 1;
}
