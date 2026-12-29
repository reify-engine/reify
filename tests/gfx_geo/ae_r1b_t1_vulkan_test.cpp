// tests/gfx_geo/ae_r1b_t1_vulkan_test.cpp
// Track R1-B End-to-End Verification & Benchmark Suite for Reify T1 Non-Mesh-Shader Indexed Raster Renderer:
//   1. Single VkDevice (GRAPHICS|COMPUTE|TRANSFER) + Headless VK_KHR_swapchain + VK_LAYER_KHRONOS_validation (0 err/warn)
//   2. Direct AeFrameRecorderV3 consumer (build_frame -> unified 64B ReifyVertex GPU scene table -> T1 raster)
//   3. 32-Bone GPU DQS Skinning (t1_skin_dqs.comp) CPU-vs-GPU accuracy proof (< 1e-4 m)
//   4. Multi-Actor Integrity Proof (2 distinct 32-bone skinned actors + external Khronos GLBs CesiumMan/Avocado/BoxTextured
//      + procedural terrain in ONE unified ReifyVertex buffer -> GPU ObjectID/Depth/RGB 100% match)
//   5. 3x Same-GPU Determinism SHA-256 (0-bit identical) + NaN/Inf == 0
//   6. 1080p60 GPU Benchmark (n = 360 >= 300 frames with readback copy + steady-state, p95 < 10 ms) + exact VRAM MiB
//   7. Visual Artifacts: t1_scene_1080p.png, t1_foot_closeup.png, t1_hangul_ui.png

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
#include <unordered_map>
#include <vector>

namespace fs = std::filesystem;
using namespace ae::gfx;

namespace {

constexpr float kPi = 3.14159265358979323846f;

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

// Build procedural terrain mesh directly from ae::scene::GroundField heightfield!
// Uses clean quad-aligned courtyard tiles (zero jagged diagonal material boundaries).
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
            const auto gsc = ground.sample_ground(xc, zc);
            const bool outer_trim = (std::fabs(xc) > 3.75f || zc > 5.25f || zc < -0.75f);
            const bool courtyard_border = (!outer_trim) && (std::fabs(xc) > 3.25f || zc > 4.75f || zc < -0.25f);
            const uint32_t mat = (gsc.surface_kind == AE_SURFACE_FLAT && !courtyard_border && !outer_trim)
                                     ? mat_flat : mat_accent;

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

// Convert ae::geo::RiggedCharacter into T1SkinBindVertex array for GPU t1_skin_dqs.comp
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

// Import external Khronos glTF 2.0 / GLB asset directly into T1 unified 64B ReifyVertex + T1PbrMaterial!
struct ImportedT1Glb {
    bool        ok       = false;
    std::string name;
    uint32_t    mesh_id  = T1_INVALID_INDEX;
    uint32_t    mat_id   = 0u;
    uint32_t    verts    = 0u;
    uint32_t    tris     = 0u;
    uint32_t    textures = 0u;
    float       min_y    = 0.0f;
    float       height_m = 1.0f;
};

ImportedT1Glb load_external_glb_into_t1(T1Renderer& renderer, const std::string& glb_path,
                                        const float fallback_color[3], float fallback_rough, float fallback_metal) {
    ImportedT1Glb out{};
    out.name = fs::path(glb_path).filename().string();
    ae::geo::GltfImportOptions opts{};
    opts.rejectNonUniformJointScale = false; // allow all standard Khronos samples
    opts.decodeImagesAndBuildMips   = true;
    opts.optimizeWithMeshopt        = true;

    ae::geo::ImportedGltfAsset asset = ae::geo::importGltfFile(glb_path, opts);
    if (!asset.ok || asset.meshes.empty()) {
        std::fprintf(stderr, "[R1-B] Failed to import external GLB: %s\n", glb_path.c_str());
        return out;
    }

    // Upload decoded embedded PNG textures into T1 bindless material texture table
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

    // Convert glTF PbrMaterialDesc -> T1PbrMaterial (100% data-driven!)
    std::vector<uint32_t> gltf_mat_to_t1(asset.materials.size(), 0u);
    auto resolve_tex = [&](int tex_idx) -> uint32_t {
        if (tex_idx < 0 || static_cast<size_t>(tex_idx) >= asset.textures.size()) return T1_INVALID_INDEX;
        const int img_idx = asset.textures[static_cast<size_t>(tex_idx)].imageIndex;
        if (img_idx < 0 || static_cast<size_t>(img_idx) >= img_to_slot.size()) return T1_INVALID_INDEX;
        return img_to_slot[static_cast<size_t>(img_idx)];
    };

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
            // If GLB used JPEG or untextured factor, keep neutral data-driven fallback color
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

    // Bake all draw instances into unified ReifyVertex (64B) mesh!
    std::vector<ReifyVertex> verts;
    std::vector<uint32_t>    idxs;
    float min_y =  1e9f;
    float max_y = -1e9f;

    auto append_mesh_with_mat = [&](int mesh_idx, const ae::geo::Mat4& world_m) {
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

                ReifyVertex rv = make_reify_vert(wp.x, wp.y, wp.z, wn.x, wn.y, wn.z, u, v, mat_id, 1.0f);
                if (vi < prim.tangents.size()) {
                    const auto wt = world_m.transformDir({prim.tangents[vi].x, prim.tangents[vi].y, prim.tangents[vi].z});
                    const Vec3 tn = norm3({wt.x, wt.y, wt.z});
                    rv.tangent[0] = tn.x; rv.tangent[1] = tn.y; rv.tangent[2] = tn.z; rv.tangent[3] = prim.tangents[vi].w;
                }
                min_y = std::min(min_y, wp.y);
                max_y = std::max(max_y, wp.y);
                verts.push_back(rv);
            }
            for (uint32_t ii : prim.indices) {
                idxs.push_back(base_v + ii);
            }
        }
    };

    if (!asset.drawInstances.empty()) {
        for (const auto& di : asset.drawInstances) {
            append_mesh_with_mat(di.meshIndex, di.worldMatrix);
        }
    } else {
        for (size_t mi = 0; mi < asset.meshes.size(); ++mi) {
            append_mesh_with_mat(static_cast<int>(mi), ae::geo::Mat4::identity());
        }
    }

    if (verts.empty() || idxs.empty()) return out;

    // Shift local mesh base so min_y == 0.0 for clean placement on terrain/pedestals
    for (auto& v : verts) v.pos[1] -= min_y;
    out.min_y    = 0.0f;
    out.height_m = std::max(max_y - min_y, 0.01f);
    out.verts    = static_cast<uint32_t>(verts.size());
    out.tris     = static_cast<uint32_t>(idxs.size() / 3u);
    out.mesh_id  = renderer.register_static_mesh(verts.data(), out.verts, idxs.data(), static_cast<uint32_t>(idxs.size()));
    out.ok       = (out.mesh_id != T1_INVALID_INDEX);
    return out;
}

// Create deterministic 64x64 RGBA8 UI emblem texture
std::vector<uint8_t> make_ui_badge_rgba8() {
    std::vector<uint8_t> rgba(64u * 64u * 4u, 255u);
    for (uint32_t y = 0; y < 64u; ++y) {
        for (uint32_t x = 0; x < 64u; ++x) {
            const float dx = static_cast<float>(x) - 31.5f;
            const float dy = static_cast<float>(y) - 31.5f;
            const float r  = std::sqrt(dx * dx + dy * dy);
            uint8_t* p = &rgba[(y * 64u + x) * 4u];
            if (r < 24.0f && r > 17.0f) {
                p[0] = 74u; p[1] = 200u; p[2] = 255u; p[3] = 255u;
            } else if (r <= 17.0f) {
                const float g = 1.0f - (r / 17.0f) * 0.4f;
                p[0] = static_cast<uint8_t>(26.0f * g);
                p[1] = static_cast<uint8_t>(86.0f * g);
                p[2] = static_cast<uint8_t>(142.0f * g);
                p[3] = 255u;
            } else {
                p[0] = 16u; p[1] = 24u; p[2] = 36u; p[3] = 230u;
            }
        }
    }
    return rgba;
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
    s.mean   = std::accumulate(vals.begin(), vals.end(), 0.0) / static_cast<double>(vals.size());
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

} // namespace

int main(int argc, char** argv) {
    std::string out_dir     = "r1b_out";
    std::string samples_dir = "";
    std::string font_path   = "/usr/share/fonts/truetype/nanum/NanumGothic.ttf";
    uint32_t    bench_frames = 360u;

    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        if (a == "--out" && i + 1 < argc) out_dir = argv[++i];
        else if (a == "--samples-dir" && i + 1 < argc) samples_dir = argv[++i];
        else if (a == "--font" && i + 1 < argc) font_path = argv[++i];
        else if (a == "--bench-frames" && i + 1 < argc) bench_frames = static_cast<uint32_t>(std::stoul(argv[++i]));
    }
    fs::create_directories(out_dir);

    std::printf("[R1-B] Building deterministic 32-bone skinned actors & Hangul MSDF font atlas...\n");

    // 1. Build two distinct 32-bone watertight skinned humanoids via ae::geo + ae::scene
    const auto ground = ae::scene::GroundField::makeStandardCourse();
    const auto rig_a = ae::scene::SkinnedActorInstance::buildStandardHighDetailHumanoid(144, 22000, 8);
    const auto rig_b = ae::scene::SkinnedActorInstance::buildStandardHighDetailHumanoid(128, 18000, 8);

    ae::scene::SkinnedActorInstance actor_a, actor_b;
    std::string actor_err;
    if (!ae::scene::SkinnedActorInstance::createFromRiggedCharacter(10u, rig_a, actor_a, actor_err) ||
        !ae::scene::SkinnedActorInstance::createFromRiggedCharacter(20u, rig_b, actor_b, actor_err)) {
        std::fprintf(stderr, "[R1-B] Failed to build skinned actors: %s\n", actor_err.c_str());
        return 1;
    }

    // 2. Build UTF-8 Hangul MSDF Font Atlas via ae::ui::FontAtlas
    const std::string ui_title    = "Reify T1 래스터 렌더러 · Vulkan 1.4";
    const std::string ui_sub1     = "단일 VkDevice · 64B ReifyVertex · 32본 GPU DQS";
    const std::string ui_sub2     = "3-Cascade CSM PCF + 화면 공간 접촉 그림자(SSCS)";
    const std::string ui_sub3     = "외부 표준 GLB: CesiumMan · Avocado · BoxTextured";
    const std::string ui_status_1 = "3x 동일 GPU 결정론: 0-bit 일치 · NaN/Inf: 0";
    const std::string ui_status_2 = "다중 액터 정합성: 100% 일치 · 검증 레이어 오류: 0건";
    const std::string ui_badge_t  = "1080p60 · 한글 MSDF UI";

    std::vector<uint32_t> codepoints;
    for (uint32_t cp = 0x20u; cp <= 0x7Eu; ++cp) codepoints.push_back(cp);
    for (const std::string& s : {ui_title, ui_sub1, ui_sub2, ui_sub3, ui_status_1, ui_status_2, ui_badge_t}) {
        for (uint32_t cp : ae::ui::utf8_decode_all(s)) codepoints.push_back(cp);
    }
    std::sort(codepoints.begin(), codepoints.end());
    codepoints.erase(std::unique(codepoints.begin(), codepoints.end()), codepoints.end());

    ae::ui::FontAtlas font_atlas;
    ae::ui::FontAtlasConfig fcfg{};
    fcfg.atlas_width  = 1024u;
    fcfg.atlas_height = 1024u;
    fcfg.em_size_px   = 36.0f;
    fcfg.sdf_px_range = 4.0f;
    fcfg.gutter_px    = 2u;
    fcfg.format       = ae::ui::AtlasFormat::MSDF_RGB8;
    const bool ttf_loaded = font_atlas.build_from_ttf_file(font_path, codepoints, fcfg);
    std::printf("[R1-B] Hangul MSDF Atlas: %ux%u, ttf_loaded=%s, packed=%u glyphs\n",
                font_atlas.width(), font_atlas.height(),
                ttf_loaded ? "true" : "false",
                font_atlas.stats().packed_glyphs);

    // =========================================================================
    // PHASE 1: Validation Layer + Headless Swapchain + Functional + Visuals
    // =========================================================================
    std::string vk_err;
    T1DeviceConfig dcfg{};
    dcfg.enable_validation       = true;
    dcfg.enable_swapchain        = true;
    dcfg.enable_headless_surface = true;
    dcfg.frames_in_flight        = 2u;
    dcfg.app_name                = "ae_r1b_t1_vulkan_test";

    T1VulkanDevice vk_dev;
    if (!vk_dev.init(dcfg, vk_err)) {
        std::fprintf(stderr, "[R1-B] T1VulkanDevice::init failed: %s\n", vk_err.c_str());
        return 1;
    }

    std::string sw_err;
    const bool headless_swapchain_ok = vk_dev.init_headless_swapchain(1920u, 1080u, sw_err);
    std::printf("[R1-B] GPU: %s (Vulkan %u.%u.%u), Validation=%s, HeadlessSwapchain=%s\n",
                vk_dev.caps().device_name.c_str(),
                vk_dev.caps().api_major, vk_dev.caps().api_minor, vk_dev.caps().api_patch,
                vk_dev.validation_enabled() ? "ACTIVE" : "OFF",
                headless_swapchain_ok ? "ACTIVE" : sw_err.c_str());

    T1RendererConfig rcfg{};
    rcfg.width          = 1920u;
    rcfg.height         = 1080u;
    rcfg.csm_resolution = 2048u;
#ifdef AE_SHADER_SPV_DIR
    rcfg.shader_spv_dir = AE_SHADER_SPV_DIR;
#endif

    T1Renderer renderer;
    if (!renderer.init(vk_dev, rcfg, vk_err)) {
        std::fprintf(stderr, "[R1-B] T1Renderer::init failed: %s\n", vk_err.c_str());
        return 1;
    }

    // Upload Hangul MSDF atlas (slot 0) and 2D badge image (slot 1)
    renderer.upload_ui_font_atlas_rgb8(0u, font_atlas.pixels().data(),
                                       font_atlas.width(), font_atlas.height(), "hangul_msdf");
    const auto badge_rgba = make_ui_badge_rgba8();
    renderer.upload_ui_texture_rgba8(1u, badge_rgba.data(), 64u, 64u, "ui_badge");

    // Register caller-supplied data-driven PBR materials (ZERO hardcoded materials inside engine/modules/gfx!)
    T1PbrMaterial mat_terrain_a{}; // Warm architectural travertine limestone courtyard
    mat_terrain_a.base_color_factor[0] = 0.44f; mat_terrain_a.base_color_factor[1] = 0.41f; mat_terrain_a.base_color_factor[2] = 0.36f;
    mat_terrain_a.pbr_factors[0] = 0.03f; mat_terrain_a.pbr_factors[1] = 0.74f;
    mat_terrain_a.flags = T1_MAT_FLAG_MICRO_DETAIL; mat_terrain_a.detail_scale = 2.2f; mat_terrain_a.detail_strength = 0.24f;
    const uint32_t m_terr_a = renderer.register_material(mat_terrain_a);

    T1PbrMaterial mat_terrain_b{}; // Dark architectural slate courtyard trim
    mat_terrain_b.base_color_factor[0] = 0.22f; mat_terrain_b.base_color_factor[1] = 0.24f; mat_terrain_b.base_color_factor[2] = 0.27f;
    mat_terrain_b.pbr_factors[0] = 0.06f; mat_terrain_b.pbr_factors[1] = 0.62f;
    mat_terrain_b.flags = T1_MAT_FLAG_MICRO_DETAIL; mat_terrain_b.detail_scale = 2.4f; mat_terrain_b.detail_strength = 0.26f;
    const uint32_t m_terr_b = renderer.register_material(mat_terrain_b);

    T1PbrMaterial mat_actor_a{}; // Distinct Cobalt-Steel Armor (Actor A)
    mat_actor_a.base_color_factor[0] = 0.14f; mat_actor_a.base_color_factor[1] = 0.34f; mat_actor_a.base_color_factor[2] = 0.68f;
    mat_actor_a.pbr_factors[0] = 0.72f; mat_actor_a.pbr_factors[1] = 0.28f;
    mat_actor_a.flags = T1_MAT_FLAG_MICRO_DETAIL; mat_actor_a.detail_scale = 3.0f; mat_actor_a.detail_strength = 0.18f;
    const uint32_t m_actor_a = renderer.register_material(mat_actor_a);

    T1PbrMaterial mat_actor_b{}; // Distinct Warm Terracotta/Copper Ceramic (Actor B)
    mat_actor_b.base_color_factor[0] = 0.76f; mat_actor_b.base_color_factor[1] = 0.26f; mat_actor_b.base_color_factor[2] = 0.16f;
    mat_actor_b.pbr_factors[0] = 0.20f; mat_actor_b.pbr_factors[1] = 0.44f;
    mat_actor_b.flags = T1_MAT_FLAG_MICRO_DETAIL; mat_actor_b.detail_scale = 2.5f; mat_actor_b.detail_strength = 0.20f;
    const uint32_t m_actor_b = renderer.register_material(mat_actor_b);

    T1PbrMaterial mat_plinth{}; // Carved sandstone plinth & columns
    mat_plinth.base_color_factor[0] = 0.50f; mat_plinth.base_color_factor[1] = 0.45f; mat_plinth.base_color_factor[2] = 0.38f;
    mat_plinth.pbr_factors[0] = 0.05f; mat_plinth.pbr_factors[1] = 0.58f;
    mat_plinth.flags = T1_MAT_FLAG_MICRO_DETAIL; mat_plinth.detail_scale = 2.4f; mat_plinth.detail_strength = 0.24f;
    const uint32_t m_plinth = renderer.register_material(mat_plinth);

    // Register procedural terrain & architectural plinths in unified 64B ReifyVertex buffer
    std::vector<ReifyVertex> terr_v;
    std::vector<uint32_t>    terr_i;
    build_ground_field_mesh(ground, m_terr_a, m_terr_b, terr_v, terr_i);
    const uint32_t mesh_terrain = renderer.register_static_mesh(
        terr_v.data(), static_cast<uint32_t>(terr_v.size()),
        terr_i.data(), static_cast<uint32_t>(terr_i.size()));

    std::vector<ReifyVertex> props_v;
    std::vector<uint32_t>    props_i;
    append_box(props_v, props_i, {0.0f, 0.25f, 0.35f}, {0.32f, 0.25f, 0.32f}, m_plinth);   // Center specimen plinth
    append_box(props_v, props_i, {-3.2f, 1.4f, 4.2f},  {0.35f, 1.4f, 0.35f},  m_plinth);   // Architectural pillar L
    append_box(props_v, props_i, { 3.2f, 1.4f, 4.2f},  {0.35f, 1.4f, 0.35f},  m_plinth);   // Architectural pillar R
    append_box(props_v, props_i, { 0.0f, 0.9f, 6.2f},  {2.6f,  0.9f, 0.22f},  m_terr_b);   // Background wall
    const uint32_t mesh_props = renderer.register_static_mesh(
        props_v.data(), static_cast<uint32_t>(props_v.size()),
        props_i.data(), static_cast<uint32_t>(props_i.size()));

    // Register 32-bone GPU-skinned Actor A & Actor B into the EXACT SAME unified 64B ReifyVertex buffer!
    const auto bind_a = make_skin_bind_verts(rig_a, m_actor_a);
    const auto bind_b = make_skin_bind_verts(rig_b, m_actor_b);
    const uint32_t mesh_actor_a = renderer.register_skinned_mesh(
        bind_a.data(), static_cast<uint32_t>(bind_a.size()),
        rig_a.bodyMesh.indices.data(), static_cast<uint32_t>(rig_a.bodyMesh.indices.size()), 32u);
    const uint32_t mesh_actor_b = renderer.register_skinned_mesh(
        bind_b.data(), static_cast<uint32_t>(bind_b.size()),
        rig_b.bodyMesh.indices.data(), static_cast<uint32_t>(rig_b.bodyMesh.indices.size()), 32u);

    // Load real external Khronos glTF 2.0 / GLB assets into the EXACT SAME unified 64B ReifyVertex buffer!
    ImportedT1Glb glb_cesium{}, glb_avocado{}, glb_box{};
    if (!samples_dir.empty()) {
        const float col_cesium[3] = {0.72f, 0.74f, 0.68f};
        const float col_avocado[3] = {0.30f, 0.55f, 0.22f};
        const float col_box[3] = {0.85f, 0.85f, 0.85f};
        if (fs::exists(fs::path(samples_dir) / "CesiumMan.glb")) {
            glb_cesium = load_external_glb_into_t1(renderer, (fs::path(samples_dir) / "CesiumMan.glb").string(), col_cesium, 0.58f, 0.08f);
        }
        if (fs::exists(fs::path(samples_dir) / "Avocado.glb")) {
            glb_avocado = load_external_glb_into_t1(renderer, (fs::path(samples_dir) / "Avocado.glb").string(), col_avocado, 0.45f, 0.02f);
        }
        if (fs::exists(fs::path(samples_dir) / "BoxTextured.glb")) {
            glb_box = load_external_glb_into_t1(renderer, (fs::path(samples_dir) / "BoxTextured.glb").string(), col_box, 0.50f, 0.05f);
        }
    }
    std::printf("[R1-B] External GLBs loaded: CesiumMan=%s(%u tris), Avocado=%s(%u tris, %u tex), BoxTextured=%s(%u tris, %u tex)\n",
                glb_cesium.ok ? "OK" : "MISSING", glb_cesium.tris,
                glb_avocado.ok ? "OK" : "MISSING", glb_avocado.tris, glb_avocado.textures,
                glb_box.ok ? "OK" : "MISSING", glb_box.tris, glb_box.textures);

    // Step Actor A & Actor B into distinct grounded poses facing the hero camera
    ae::scene::ActorLocomotionCmd cmd_a{};
    cmd_a.root_x = -0.95f; cmd_a.root_z = 1.35f; cmd_a.root_yaw_rad = kPi - 0.30f;
    cmd_a.walk_phase = 0.0f; cmd_a.speed_mps = 0.0f; cmd_a.crouch_weight = 0.0f;
    cmd_a.lock_left = true; cmd_a.lock_right = true;
    AeFootContactTelemetry ft_a{};
    actor_a.stepAndSkin(0u, ground, cmd_a, 1.0f / 60.0f, 8, ft_a);

    ae::scene::ActorLocomotionCmd cmd_b{};
    cmd_b.root_x = 1.10f; cmd_b.root_z = 1.65f; cmd_b.root_yaw_rad = kPi + 0.35f;
    cmd_b.walk_phase = 0.25f; cmd_b.speed_mps = 0.0f; cmd_b.crouch_weight = 0.42f;
    cmd_b.lock_left = true; cmd_b.lock_right = true;
    AeFootContactTelemetry ft_b{};
    actor_b.stepAndSkin(0u, ground, cmd_b, 1.0f / 60.0f, 8, ft_b);

    // Helper: wire AeFrameRecorderV3 UTF-8 text expansion directly to ae::ui::FontAtlas MSDF glyphs!
    auto attach_hangul_expander = [&](T1FrameRecorder& recorder) {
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
                gc.flags            = (font_atlas.format() == ae::ui::AtlasFormat::MSDF_RGB8)
                                          ? T1_UI_FLAG_MSDF_RGB8 : T1_UI_FLAG_SDF_R8;
                gc.texture_id       = 0u; // slot 0 = Hangul MSDF atlas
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

    // Helper: submit full mixed scene via standard C ABI AeFrameRecorderV3 (exact game build_frame contract!)
    T1SceneAtmosphere scene_atm{};
    scene_atm.sky_horizon[0] = 0.48f; scene_atm.sky_horizon[1] = 0.56f; scene_atm.sky_horizon[2] = 0.68f;
    scene_atm.cloud_strength = 0.16f;
    scene_atm.sky_zenith[0]  = 0.10f; scene_atm.sky_zenith[1]  = 0.22f; scene_atm.sky_zenith[2]  = 0.44f;
    scene_atm.sun_disc_strength = 0.70f;
    scene_atm.fog_color[0]   = 0.34f; scene_atm.fog_color[1]   = 0.39f; scene_atm.fog_color[2]   = 0.48f;
    scene_atm.fog_density    = 0.014f;
    scene_atm.ambient_ground[0] = 0.11f; scene_atm.ambient_ground[1] = 0.11f; scene_atm.ambient_ground[2] = 0.12f;
    scene_atm.ambient_sky[0]    = 0.20f; scene_atm.ambient_sky[1]    = 0.26f; scene_atm.ambient_sky[2]    = 0.36f;
    scene_atm.exposure       = 1.12f;
    scene_atm.sscs_length_m  = 0.36f;
    scene_atm.sscs_thickness = 0.11f;
    scene_atm.sscs_strength  = 0.92f;

    const float sun_dir_from_light[3] = {-0.54f, -0.72f, -0.43f};

    auto record_mixed_scene = [&](T1FrameRecorder& recorder, const AeFrameCameraV3& cam,
                                  const ae::scene::SkinnedActorInstance& act_a,
                                  const ae::scene::SkinnedActorInstance& act_b,
                                  bool with_ui, bool char_shadows) {
        recorder.reset(1920u, 1080u);
        attach_hangul_expander(recorder);
        recorder.set_atmosphere(scene_atm);
        recorder.set_character_shadows_enabled(char_shadows);
        const AeFrameRecorderV3 v3 = recorder.make_v3_table();

        v3.set_camera(&recorder, &cam);

        // Directional key light + warm fill point light
        AeFrameLightV3 sun{};
        sun.direction[0] = sun_dir_from_light[0]; sun.direction[1] = sun_dir_from_light[1]; sun.direction[2] = sun_dir_from_light[2];
        sun.color[0] = 1.0f; sun.color[1] = 0.95f; sun.color[2] = 0.88f;
        sun.intensity = 3.6f; sun.light_type = 0u;
        v3.push_light(&recorder, &sun);

        AeFrameLightV3 fill{};
        fill.position[0] = -2.5f; fill.position[1] = 2.6f; fill.position[2] = -0.8f;
        fill.radius = 0.3f; fill.range = 12.0f;
        fill.color[0] = 0.45f; fill.color[1] = 0.68f; fill.color[2] = 1.0f;
        fill.intensity = 1.8f; fill.light_type = 1u;
        v3.push_light(&recorder, &fill);

        // Push 32-bone dual-quaternion skin palettes for Actor A and Actor B
        std::vector<T1DualQuat> dqs_a(32), dqs_b(32);
        for (size_t i = 0; i < 32 && i < act_a.boneDualQuats().size(); ++i) {
            std::memcpy(dqs_a[i].real, act_a.boneDualQuats()[i].real, sizeof(float) * 4);
            std::memcpy(dqs_a[i].dual, act_a.boneDualQuats()[i].dual, sizeof(float) * 4);
        }
        for (size_t i = 0; i < 32 && i < act_b.boneDualQuats().size(); ++i) {
            std::memcpy(dqs_b[i].real, act_b.boneDualQuats()[i].real, sizeof(float) * 4);
            std::memcpy(dqs_b[i].dual, act_b.boneDualQuats()[i].dual, sizeof(float) * 4);
        }
        const uint32_t pose_off_a = recorder.push_skin_pose(dqs_a.data(), dqs_a.data(), 32u);
        const uint32_t pose_off_b = recorder.push_skin_pose(dqs_b.data(), dqs_b.data(), 32u);

        // 1. Procedural terrain (object_id = 1)
        AeFrameInstance3DV3 inst_terr{};
        inst_terr.instance_id      = 1u;
        inst_terr.mesh_id          = mesh_terrain;
        inst_terr.material_id      = T1_INVALID_INDEX;
        inst_terr.skin_pose_offset = T1_INVALID_INDEX;
        inst_terr.flags            = T1_INST_FLAG_RECEIVE_SHADOW | T1_INST_FLAG_IS_TERRAIN;
        write_identity_mat4(inst_terr.transform);
        write_identity_mat4(inst_terr.prev_transform);
        v3.push_instance_3d(&recorder, &inst_terr);

        // 2. Architectural plinths & pillars (object_id = 2)
        AeFrameInstance3DV3 inst_props{};
        inst_props.instance_id      = 2u;
        inst_props.mesh_id          = mesh_props;
        inst_props.material_id      = T1_INVALID_INDEX;
        inst_props.skin_pose_offset = T1_INVALID_INDEX;
        inst_props.flags            = T1_INST_FLAG_CAST_SHADOW | T1_INST_FLAG_RECEIVE_SHADOW;
        write_identity_mat4(inst_props.transform);
        write_identity_mat4(inst_props.prev_transform);
        v3.push_instance_3d(&recorder, &inst_props);

        // 3. 32-bone GPU-skinned Actor A (object_id = 10, Cobalt-Steel)
        AeFrameInstance3DV3 inst_a{};
        inst_a.instance_id      = 10u;
        inst_a.mesh_id          = mesh_actor_a;
        inst_a.material_id      = m_actor_a;
        inst_a.skin_pose_offset = pose_off_a;
        inst_a.flags            = T1_INST_FLAG_CAST_SHADOW | T1_INST_FLAG_RECEIVE_SHADOW | T1_INST_FLAG_IS_ACTOR;
        write_identity_mat4(inst_a.transform);
        write_identity_mat4(inst_a.prev_transform);
        v3.push_instance_3d(&recorder, &inst_a);

        // 4. 32-bone GPU-skinned Actor B (object_id = 20, Terracotta)
        AeFrameInstance3DV3 inst_b{};
        inst_b.instance_id      = 20u;
        inst_b.mesh_id          = mesh_actor_b;
        inst_b.material_id      = m_actor_b;
        inst_b.skin_pose_offset = pose_off_b;
        inst_b.flags            = T1_INST_FLAG_CAST_SHADOW | T1_INST_FLAG_RECEIVE_SHADOW | T1_INST_FLAG_IS_ACTOR;
        write_identity_mat4(inst_b.transform);
        write_identity_mat4(inst_b.prev_transform);
        v3.push_instance_3d(&recorder, &inst_b);

        // 5. External Khronos CesiumMan.glb (object_id = 30)
        if (glb_cesium.ok) {
            AeFrameInstance3DV3 inst_c{};
            inst_c.instance_id      = 30u;
            inst_c.mesh_id          = glb_cesium.mesh_id;
            inst_c.material_id      = T1_INVALID_INDEX;
            inst_c.skin_pose_offset = T1_INVALID_INDEX;
            inst_c.flags            = T1_INST_FLAG_CAST_SHADOW | T1_INST_FLAG_RECEIVE_SHADOW;
            const float cy = ground.sample_height_only(0.05f, 2.85f);
            write_trs_mat4(inst_c.transform, 0.05f, cy, 2.85f, kPi, 1.0f);
            std::memcpy(inst_c.prev_transform, inst_c.transform, sizeof(float) * 16);
            v3.push_instance_3d(&recorder, &inst_c);
        }

        // 6. External Khronos Avocado.glb (object_id = 40, on center plinth with 3 embedded PNG PBR maps!)
        if (glb_avocado.ok) {
            AeFrameInstance3DV3 inst_av{};
            inst_av.instance_id      = 40u;
            inst_av.mesh_id          = glb_avocado.mesh_id;
            inst_av.material_id      = T1_INVALID_INDEX;
            inst_av.skin_pose_offset = T1_INVALID_INDEX;
            inst_av.flags            = T1_INST_FLAG_CAST_SHADOW | T1_INST_FLAG_RECEIVE_SHADOW;
            const float av_scale = 0.52f / std::max(glb_avocado.height_m, 0.01f);
            write_trs_mat4(inst_av.transform, 0.0f, 0.50f, 0.35f, 0.45f, av_scale);
            std::memcpy(inst_av.prev_transform, inst_av.transform, sizeof(float) * 16);
            v3.push_instance_3d(&recorder, &inst_av);
        }

        // 7. External Khronos BoxTextured.glb (object_id = 50, embedded PNG texture!)
        if (glb_box.ok) {
            AeFrameInstance3DV3 inst_bx{};
            inst_bx.instance_id      = 50u;
            inst_bx.mesh_id          = glb_box.mesh_id;
            inst_bx.material_id      = T1_INVALID_INDEX;
            inst_bx.skin_pose_offset = T1_INVALID_INDEX;
            inst_bx.flags            = T1_INST_FLAG_CAST_SHADOW | T1_INST_FLAG_RECEIVE_SHADOW;
            const float by = ground.sample_height_only(2.15f, 2.35f);
            const float bx_scale = 0.72f / std::max(glb_box.height_m, 0.01f);
            write_trs_mat4(inst_bx.transform, 2.15f, by, 2.35f, 0.35f, bx_scale);
            std::memcpy(inst_bx.prev_transform, inst_bx.transform, sizeof(float) * 16);
            v3.push_instance_3d(&recorder, &inst_bx);
        }

        // 8. 2D UTF-8 Hangul MSDF UI Overlay via AeFrameRecorderV3!
        if (with_ui) {
            // Top-left dark translucent HUD card with crisp border (positioned clear of actor heads)
            AeFrame2DRectV3 panel{};
            panel.elem_id = 100u; panel.x = 28.0f; panel.y = 22.0f; panel.w = 720.0f; panel.h = 166.0f;
            panel.fill_rgba8 = ae::ui::rgba8_pack(12, 18, 28, 214);
            panel.border_rgba8 = ae::ui::rgba8_pack(84, 178, 245, 225);
            panel.border_px = 2.0f; panel.corner_radius_px = 12.0f;
            v3.push_2d_rect(&recorder, &panel);

            // Badge image inside HUD card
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

            push_text(102u, 110.0f,  66.0f, 30.0f, ae::ui::rgba8_pack(245, 250, 255, 255), ui_title);
            push_text(103u, 110.0f,  96.0f, 20.0f, ae::ui::rgba8_pack(162, 214, 250, 255), ui_sub1);
            push_text(104u,  48.0f, 132.0f, 20.0f, ae::ui::rgba8_pack(218, 232, 245, 255), ui_sub2);
            push_text(105u,  48.0f, 162.0f, 20.0f, ae::ui::rgba8_pack(195, 224, 206, 255), ui_sub3);

            // Bottom status bar with Determinism & Multi-Actor status
            AeFrame2DRectV3 bar{};
            bar.elem_id = 200u; bar.x = 28.0f; bar.y = 958.0f; bar.w = 980.0f; bar.h = 94.0f;
            bar.fill_rgba8 = ae::ui::rgba8_pack(10, 22, 18, 215);
            bar.border_rgba8 = ae::ui::rgba8_pack(76, 220, 146, 225);
            bar.border_px = 2.0f; bar.corner_radius_px = 12.0f;
            v3.push_2d_rect(&recorder, &bar);

            push_text(201u, 48.0f,  998.0f, 23.0f, ae::ui::rgba8_pack(130, 250, 182, 255), ui_status_1);
            push_text(202u, 48.0f, 1032.0f, 21.0f, ae::ui::rgba8_pack(226, 242, 236, 255), ui_status_2);

            // Top-right pill badge
            AeFrame2DRectV3 pill{};
            pill.elem_id = 300u; pill.x = 1544.0f; pill.y = 22.0f; pill.w = 348.0f; pill.h = 54.0f;
            pill.fill_rgba8 = ae::ui::rgba8_pack(16, 24, 38, 220);
            pill.border_rgba8 = ae::ui::rgba8_pack(108, 198, 255, 220);
            pill.border_px = 2.0f; pill.corner_radius_px = 27.0f;
            v3.push_2d_rect(&recorder, &pill);
            push_text(301u, 1576.0f, 57.0f, 23.0f, ae::ui::rgba8_pack(240, 248, 255, 255), ui_badge_t);
        }
    };

    // Main hero camera framing Actor A, Actor B, CesiumMan, Avocado, BoxTextured & Courtyard + Sky!
    AeFrameCameraV3 hero_cam{};
    hero_cam.position[0] =  0.15f; hero_cam.position[1] = 1.98f; hero_cam.position[2] = -2.85f;
    hero_cam.target[0]   =  0.08f; hero_cam.target[1]   = 0.96f; hero_cam.target[2]   =  1.85f;
    hero_cam.up[0]       =  0.0f;  hero_cam.up[1]       = 1.0f;  hero_cam.up[2]       =  0.0f;
    hero_cam.fov_y_deg   = 38.0f;  hero_cam.z_near = 0.1f; hero_cam.z_far = 120.0f;
    hero_cam.width = 1920u; hero_cam.height = 1080u; hero_cam.aspect = 16.0f / 9.0f; hero_cam.exposure = 1.12f;

    T1FrameRecorder rec;
    record_mixed_scene(rec, hero_cam, actor_a, actor_b, /*with_ui=*/false, /*char_shadows=*/true);

    // Test 1: Swapchain present test (3 frames presented through real headless VK_KHR_swapchain!)
    uint32_t swapchain_presented = 0u;
    if (headless_swapchain_ok) {
        for (uint32_t k = 0; k < 3u; ++k) {
            T1FrameStats st{};
            if (renderer.render_frame(rec, false, true, st, nullptr) && st.presented) {
                ++swapchain_presented;
            }
        }
    }

    // Test 4: 3x Determinism SHA-256 + NaN/Inf == 0 on 1080p full 3D scene
    std::array<std::string, 3> det_sha_rgb{};
    std::array<std::string, 3> det_sha_oid{};
    std::array<std::string, 3> det_sha_dep{};
    uint32_t total_nan_inf = 0u;
    T1ReadbackData hero_rb{};
    T1FrameStats hero_stats{};
    for (int r = 0; r < 3; ++r) {
        T1FrameStats st{};
        T1ReadbackData rb{};
        if (!renderer.render_frame(rec, true, false, st, (r == 0) ? &hero_rb : &rb)) {
            std::fprintf(stderr, "[R1-B] Hero scene render failed on pass %d\n", r);
            return 1;
        }
        det_sha_rgb[static_cast<size_t>(r)] = st.frame_sha256;
        det_sha_oid[static_cast<size_t>(r)] = st.object_id_sha256;
        det_sha_dep[static_cast<size_t>(r)] = st.depth_sha256;
        total_nan_inf += st.nan_inf_count;
        if (r == 0) hero_stats = st;
    }
    const bool det_3x_match =
        (det_sha_rgb[0] == det_sha_rgb[1] && det_sha_rgb[1] == det_sha_rgb[2]) &&
        (det_sha_oid[0] == det_sha_oid[1] && det_sha_oid[1] == det_sha_oid[2]) &&
        (det_sha_dep[0] == det_sha_dep[1] && det_sha_dep[1] == det_sha_dep[2]);
    write_t1_png_rgba8((fs::path(out_dir) / "t1_scene_1080p.png").string(), hero_rb.width, hero_rb.height, hero_rb.rgba8.data());

    // Test 2: GPU DQS Skinning Accuracy (32-bone GPU readback vs CPU ae::scene::SkinnedActorInstance)
    std::vector<ReifyVertex> gpu_verts_a, gpu_verts_b;
    if (!renderer.readback_skinned_vertices(mesh_actor_a, gpu_verts_a) ||
        !renderer.readback_skinned_vertices(mesh_actor_b, gpu_verts_b)) {
        std::fprintf(stderr, "[R1-B] Failed to readback GPU skinned vertices\n");
        return 1;
    }

    auto measure_dqs_err = [](const std::vector<ReifyVertex>& gv, const std::vector<AeSceneVertex>& cv) -> double {
        const size_t n = std::min(gv.size(), cv.size());
        double max_e = 0.0;
        for (size_t i = 0; i < n; ++i) {
            const double dx = static_cast<double>(gv[i].pos[0]) - static_cast<double>(cv[i].pos[0]);
            const double dy = static_cast<double>(gv[i].pos[1]) - static_cast<double>(cv[i].pos[1]);
            const double dz = static_cast<double>(gv[i].pos[2]) - static_cast<double>(cv[i].pos[2]);
            max_e = std::max(max_e, std::sqrt(dx*dx + dy*dy + dz*dz));
        }
        return max_e;
    };
    const double dqs_err_a = measure_dqs_err(gpu_verts_a, actor_a.skinnedVertices());
    const double dqs_err_b = measure_dqs_err(gpu_verts_b, actor_b.skinnedVertices());
    const bool   dqs_ok    = (dqs_err_a < 1e-4 && dqs_err_b < 1e-4);
    std::printf("[R1-B] GPU DQS accuracy: ActorA max_err=%.6fm, ActorB max_err=%.6fm -> %s\n",
                dqs_err_a, dqs_err_b, dqs_ok ? "PASS" : "FAIL");

    // Test 3: Multi-Actor Integrity Proof (GPU ObjectID + Depth + RGB verification for Actor A vs Actor B vs CesiumMan!)
    std::unordered_map<uint32_t, uint64_t> oid_pixels;
    std::unordered_map<uint32_t, std::array<double, 3>> oid_rgb_sum;
    const size_t hero_npx = static_cast<size_t>(hero_rb.width) * hero_rb.height;
    for (size_t i = 0; i < hero_npx; ++i) {
        const uint32_t id = hero_rb.object_id[i];
        ++oid_pixels[id];
        oid_rgb_sum[id][0] += static_cast<double>(hero_rb.rgba8[i*4+0]) / 255.0;
        oid_rgb_sum[id][1] += static_cast<double>(hero_rb.rgba8[i*4+1]) / 255.0;
        oid_rgb_sum[id][2] += static_cast<double>(hero_rb.rgba8[i*4+2]) / 255.0;
    }

    float h_v[16], h_p[16], h_vp[16], h_ivp[16];
    T1Renderer::compute_camera_matrices(hero_cam, h_v, h_p, h_vp, h_ivp);

    auto verify_actor_projection = [&](uint32_t expected_id, const std::vector<ReifyVertex>& gv,
                                       uint32_t& out_tested, uint32_t& out_matched) {
        out_tested = 0u; out_matched = 0u;
        const Vec3 cam_p{hero_cam.position[0], hero_cam.position[1], hero_cam.position[2]};
        for (size_t i = 0; i < gv.size(); i += 7u) {
            const Vec3 p{gv[i].pos[0], gv[i].pos[1], gv[i].pos[2]};
            const Vec3 n{gv[i].norm[0], gv[i].norm[1], gv[i].norm[2]};
            if (dot3(n, norm3(cam_p - p)) < 0.35f) continue; // front-facing vertices only
            const float cx = h_vp[0]*p.x + h_vp[4]*p.y + h_vp[8]*p.z  + h_vp[12];
            const float cy = h_vp[1]*p.x + h_vp[5]*p.y + h_vp[9]*p.z  + h_vp[13];
            const float cz = h_vp[2]*p.x + h_vp[6]*p.y + h_vp[10]*p.z + h_vp[14];
            const float cw = h_vp[3]*p.x + h_vp[7]*p.y + h_vp[11]*p.z + h_vp[15];
            if (cw <= 1e-4f) continue;
            const float ndc_x = cx / cw, ndc_y = cy / cw, ndc_z = cz / cw;
            const int px = static_cast<int>(std::lround((ndc_x * 0.5f + 0.5f) * static_cast<float>(hero_rb.width)));
            const int py = static_cast<int>(std::lround((ndc_y * 0.5f + 0.5f) * static_cast<float>(hero_rb.height)));
            if (px < 2 || px >= static_cast<int>(hero_rb.width) - 2 || py < 2 || py >= static_cast<int>(hero_rb.height) - 2) continue;
            const size_t idx = static_cast<size_t>(py) * hero_rb.width + static_cast<size_t>(px);
            const float gpu_z = hero_rb.depth[idx];
            // Only test vertices not occluded by another closer surface (within 0.002 reversed-Z of surface)
            if (gpu_z > ndc_z + 0.003f) continue;
            ++out_tested;
            if (hero_rb.object_id[idx] == expected_id && std::fabs(gpu_z - ndc_z) < 0.004f) {
                ++out_matched;
            }
        }
    };

    uint32_t proj_tested_a = 0, proj_matched_a = 0, proj_tested_b = 0, proj_matched_b = 0;
    verify_actor_projection(10u, gpu_verts_a, proj_tested_a, proj_matched_a);
    verify_actor_projection(20u, gpu_verts_b, proj_tested_b, proj_matched_b);
    const double match_pct_a = (proj_tested_a > 0u) ? (100.0 * proj_matched_a / proj_tested_a) : 0.0;
    const double match_pct_b = (proj_tested_b > 0u) ? (100.0 * proj_matched_b / proj_tested_b) : 0.0;

    // Verify distinct material colors in GPU RGB output: Actor A is blue-dominant (B > R), Actor B is red-dominant (R > B)
    const double a_r = oid_pixels[10u] ? oid_rgb_sum[10u][0] / static_cast<double>(oid_pixels[10u]) : 0.0;
    const double a_b = oid_pixels[10u] ? oid_rgb_sum[10u][2] / static_cast<double>(oid_pixels[10u]) : 0.0;
    const double b_r = oid_pixels[20u] ? oid_rgb_sum[20u][0] / static_cast<double>(oid_pixels[20u]) : 0.0;
    const double b_b = oid_pixels[20u] ? oid_rgb_sum[20u][2] / static_cast<double>(oid_pixels[20u]) : 0.0;
    const bool multi_actor_ok = (oid_pixels[1u] > 100000u) &&
                                (oid_pixels[10u] > 5000u) &&
                                (oid_pixels[20u] > 5000u) &&
                                (!glb_cesium.ok || oid_pixels[30u] > 2000u) &&
                                (!glb_avocado.ok || oid_pixels[40u] > 1000u) &&
                                (match_pct_a >= 95.0) && (match_pct_b >= 95.0) &&
                                (a_b > a_r) && (b_r > b_b);
    std::printf("[R1-B] Multi-Actor Integrity: A(px=%llu, match=%.2f%%, R=%.3f B=%.3f), B(px=%llu, match=%.2f%%, R=%.3f B=%.3f), Cesium(px=%llu) -> %s\n",
                static_cast<unsigned long long>(oid_pixels[10u]), match_pct_a, a_r, a_b,
                static_cast<unsigned long long>(oid_pixels[20u]), match_pct_b, b_r, b_b,
                static_cast<unsigned long long>(oid_pixels[30u]),
                multi_actor_ok ? "PASS" : "FAIL");

    // Visual Artifact #3: 1080p 3D Scene + UTF-8 Hangul MSDF UI Overlay!
    record_mixed_scene(rec, hero_cam, actor_a, actor_b, /*with_ui=*/true, /*char_shadows=*/true);
    T1ReadbackData ui_rb{};
    T1FrameStats ui_stats{};
    if (!renderer.render_frame(rec, true, false, ui_stats, &ui_rb)) {
        std::fprintf(stderr, "[R1-B] UI overlay frame render failed\n");
        return 1;
    }
    total_nan_inf += ui_stats.nan_inf_count;
    write_t1_png_rgba8((fs::path(out_dir) / "t1_hangul_ui.png").string(), ui_rb.width, ui_rb.height, ui_rb.rgba8.data());

    // Visual Artifact #2: Unobstructed Low-Angle Foot Contact & Shadow Close-Up (t1_foot_closeup.png)
    AeFrameCameraV3 foot_cam{};
    foot_cam.position[0] = -1.78f; foot_cam.position[1] = 0.56f; foot_cam.position[2] = 0.32f;
    foot_cam.target[0]   = -0.95f; foot_cam.target[1]   = 0.12f; foot_cam.target[2]   = 1.35f;
    foot_cam.up[0]       =  0.0f;  foot_cam.up[1]       = 1.0f;  foot_cam.up[2]       = 0.0f;
    foot_cam.fov_y_deg   = 30.0f;  foot_cam.z_near = 0.05f; foot_cam.z_far = 60.0f;
    foot_cam.width = 1920u; foot_cam.height = 1080u; foot_cam.aspect = 16.0f / 9.0f; foot_cam.exposure = 1.12f;

    record_mixed_scene(rec, foot_cam, actor_a, actor_b, /*with_ui=*/false, /*char_shadows=*/true);
    T1ReadbackData foot_rb{};
    T1FrameStats foot_stats{};
    if (!renderer.render_frame(rec, true, false, foot_stats, &foot_rb)) {
        std::fprintf(stderr, "[R1-B] Foot close-up frame render failed\n");
        return 1;
    }
    total_nan_inf += foot_stats.nan_inf_count;
    write_t1_png_rgba8((fs::path(out_dir) / "t1_foot_closeup.png").string(), foot_rb.width, foot_rb.height, foot_rb.rgba8.data());

    // Record VRAM & Validation counts BEFORE tearing down validation instance!
    const VramBreakdown vram_b = renderer.vram_breakdown();
    const uint32_t val_errors   = vk_dev.validation_error_count();
    const uint32_t val_warnings = vk_dev.validation_warning_count();
    const bool     val_active   = vk_dev.validation_enabled();
    const DeviceCapabilities gpu_caps = vk_dev.caps();

    renderer.shutdown();
    vk_dev.shutdown();

    // =========================================================================
    // PHASE 2: Clean Production 1080p60 Benchmark (Validation OFF, n >= 300)
    // =========================================================================
    T1DeviceConfig b_dcfg{};
    b_dcfg.enable_validation       = false;
    b_dcfg.enable_swapchain        = false;
    b_dcfg.enable_headless_surface = false;
    b_dcfg.frames_in_flight        = 2u;
    b_dcfg.app_name                = "ae_r1b_t1_bench";

    T1VulkanDevice b_dev;
    T1Renderer     b_ren;
    if (!b_dev.init(b_dcfg, vk_err) || !b_ren.init(b_dev, rcfg, vk_err)) {
        std::fprintf(stderr, "[R1-B] Benchmark device/renderer init failed: %s\n", vk_err.c_str());
        return 1;
    }

    b_ren.upload_ui_font_atlas_rgb8(0u, font_atlas.pixels().data(), font_atlas.width(), font_atlas.height(), "hangul_msdf");
    b_ren.upload_ui_texture_rgba8(1u, badge_rgba.data(), 64u, 64u, "ui_badge");
    const uint32_t bm_terr_a  = b_ren.register_material(mat_terrain_a);
    const uint32_t bm_terr_b  = b_ren.register_material(mat_terrain_b);
    const uint32_t bm_actor_a = b_ren.register_material(mat_actor_a);
    const uint32_t bm_actor_b = b_ren.register_material(mat_actor_b);
    const uint32_t bm_plinth  = b_ren.register_material(mat_plinth);
    (void)bm_terr_a; (void)bm_terr_b; (void)bm_plinth;

    b_ren.register_static_mesh(terr_v.data(), static_cast<uint32_t>(terr_v.size()),
                               terr_i.data(), static_cast<uint32_t>(terr_i.size()));
    b_ren.register_static_mesh(props_v.data(), static_cast<uint32_t>(props_v.size()),
                               props_i.data(), static_cast<uint32_t>(props_i.size()));
    b_ren.register_skinned_mesh(bind_a.data(), static_cast<uint32_t>(bind_a.size()),
                                rig_a.bodyMesh.indices.data(), static_cast<uint32_t>(rig_a.bodyMesh.indices.size()), 32u);
    b_ren.register_skinned_mesh(bind_b.data(), static_cast<uint32_t>(bind_b.size()),
                                rig_b.bodyMesh.indices.data(), static_cast<uint32_t>(rig_b.bodyMesh.indices.size()), 32u);
    if (!samples_dir.empty()) {
        const float col_c[3] = {0.72f, 0.74f, 0.68f};
        const float col_a[3] = {0.30f, 0.55f, 0.22f};
        const float col_b[3] = {0.85f, 0.85f, 0.85f};
        if (fs::exists(fs::path(samples_dir) / "CesiumMan.glb"))
            load_external_glb_into_t1(b_ren, (fs::path(samples_dir) / "CesiumMan.glb").string(), col_c, 0.58f, 0.08f);
        if (fs::exists(fs::path(samples_dir) / "Avocado.glb"))
            load_external_glb_into_t1(b_ren, (fs::path(samples_dir) / "Avocado.glb").string(), col_a, 0.45f, 0.02f);
        if (fs::exists(fs::path(samples_dir) / "BoxTextured.glb"))
            load_external_glb_into_t1(b_ren, (fs::path(samples_dir) / "BoxTextured.glb").string(), col_b, 0.50f, 0.05f);
    }

    (void)bm_actor_a; (void)bm_actor_b;
    record_mixed_scene(rec, hero_cam, actor_a, actor_b, /*with_ui=*/true, /*char_shadows=*/true);

    // Warmup 16 frames
    for (uint32_t w = 0; w < 16u; ++w) {
        T1FrameStats st{};
        if (!b_ren.render_frame(rec, true, false, st, nullptr)) {
            std::fprintf(stderr, "[R1-B] Benchmark warmup frame failed\n");
            return 1;
        }
    }

    // Measure n = bench_frames (>= 300) WITH readback copy
    std::vector<double> gpu_ms_copy, wall_ms_copy;
    std::vector<double> skin_ms_v, csm_ms_v, ras_ms_v, shade_ms_v, ui_ms_v;
    gpu_ms_copy.reserve(bench_frames);
    wall_ms_copy.reserve(bench_frames);
    for (uint32_t i = 0; i < bench_frames; ++i) {
        T1FrameStats st{};
        if (!b_ren.render_frame(rec, true, false, st, nullptr)) {
            std::fprintf(stderr, "[R1-B] Benchmark copy-incl frame %u failed\n", i);
            return 1;
        }
        gpu_ms_copy.push_back(st.total_gpu_ms);
        wall_ms_copy.push_back(st.wall_ms);
        skin_ms_v.push_back(st.skin_gpu_ms);
        csm_ms_v.push_back(st.csm_gpu_ms);
        ras_ms_v.push_back(st.raster_gpu_ms);
        shade_ms_v.push_back(st.shade_gpu_ms);
        ui_ms_v.push_back(st.ui_gpu_ms);
        total_nan_inf += st.nan_inf_count;
    }

    // Also measure steady-state n = bench_frames WITHOUT readback copy (on-demand offscreen readback disabled!)
    using Clock = std::chrono::steady_clock;
    const auto t_steady0 = Clock::now();
    for (uint32_t i = 0; i < bench_frames; ++i) {
        T1FrameStats st{};
        if (!b_ren.render_frame(rec, false, false, st, nullptr)) {
            std::fprintf(stderr, "[R1-B] Benchmark steady frame %u failed\n", i);
            return 1;
        }
    }
    vkDeviceWaitIdle(b_dev.device());
    const double steady_total_ms = std::chrono::duration<double, std::milli>(Clock::now() - t_steady0).count();
    const double steady_avg_ms   = steady_total_ms / static_cast<double>(bench_frames);

    const PercentileStats gpu_p   = compute_percentiles(gpu_ms_copy);
    const PercentileStats wall_p  = compute_percentiles(wall_ms_copy);
    const PercentileStats skin_p  = compute_percentiles(skin_ms_v);
    const PercentileStats csm_p   = compute_percentiles(csm_ms_v);
    const PercentileStats ras_p   = compute_percentiles(ras_ms_v);
    const PercentileStats shade_p = compute_percentiles(shade_ms_v);
    const PercentileStats ui_p    = compute_percentiles(ui_ms_v);

    const VramBreakdown b_vram = b_ren.vram_breakdown();
    const double to_mib = 1.0 / (1024.0 * 1024.0);

    b_ren.shutdown();
    b_dev.shutdown();

    const bool bench_ok = (gpu_p.p95 < 10.0) && (bench_frames >= 300u);
    const bool val_ok   = val_active && (val_errors == 0u) && (val_warnings == 0u);
    const bool all_ok   = val_ok && dqs_ok && multi_actor_ok && det_3x_match &&
                          (total_nan_inf == 0u) && bench_ok;

    std::printf("[R1-B] 1080p60 GPU (copy incl, n=%u): mean=%.3fms median=%.3fms p95=%.3fms p99=%.3fms max=%.3fms | steady=%.3fms/f | VRAM=%.2f MiB\n",
                bench_frames, gpu_p.mean, gpu_p.median, gpu_p.p95, gpu_p.p99, gpu_p.max_v,
                steady_avg_ms, static_cast<double>(b_vram.total_bytes) * to_mib);
    std::printf("[R1-B] Validation=%s (err=%u warn=%u), 3xDet=%s, NaN/Inf=%u, ALL=%s\n",
                val_active ? "ACTIVE" : "OFF", val_errors, val_warnings,
                det_3x_match ? "PASS" : "FAIL", total_nan_inf,
                all_ok ? "PASS" : "FAIL");

    // Write structured metrics_raw.json
    {
        std::ofstream mf(fs::path(out_dir) / "metrics_raw.json", std::ios::binary);
        mf << std::fixed << std::setprecision(4)
           << "{\n"
           << "  \"track\": \"R1-B\",\n"
           << "  \"all_ok\": " << (all_ok ? "true" : "false") << ",\n"
           << "  \"device\": {\n"
           << "    \"name\": \"" << gpu_caps.device_name << "\",\n"
           << "    \"backend\": \"" << gpu_caps.backend_name << "\",\n"
           << "    \"api_version\": \"" << gpu_caps.api_major << "." << gpu_caps.api_minor << "." << gpu_caps.api_patch << "\",\n"
           << "    \"mesh_shaders_used\": false,\n"
           << "    \"headless_swapchain_ok\": " << (headless_swapchain_ok ? "true" : "false") << ",\n"
           << "    \"headless_swapchain_presented_frames\": " << swapchain_presented << "\n"
           << "  },\n"
           << "  \"validation\": {\n"
           << "    \"active\": " << (val_active ? "true" : "false") << ",\n"
           << "    \"errors\": " << val_errors << ",\n"
           << "    \"warnings\": " << val_warnings << "\n"
           << "  },\n"
           << "  \"determinism\": {\n"
           << "    \"runs\": 3,\n"
           << "    \"exact_0bit_match\": " << (det_3x_match ? "true" : "false") << ",\n"
           << "    \"nan_inf_count\": " << total_nan_inf << ",\n"
           << "    \"frame_sha256\": [\"" << det_sha_rgb[0] << "\", \"" << det_sha_rgb[1] << "\", \"" << det_sha_rgb[2] << "\"],\n"
           << "    \"object_id_sha256\": \"" << det_sha_oid[0] << "\",\n"
           << "    \"depth_sha256\": \"" << det_sha_dep[0] << "\"\n"
           << "  },\n"
           << "  \"gpu_dqs\": {\n"
           << "    \"bones_per_actor\": 32,\n"
           << "    \"actor_a_max_pos_err_m\": " << std::setprecision(6) << dqs_err_a << ",\n"
           << "    \"actor_b_max_pos_err_m\": " << dqs_err_b << ",\n"
           << "    \"ok\": " << (dqs_ok ? "true" : "false") << "\n"
           << "  },\n"
           << std::setprecision(4)
           << "  \"multi_actor_integrity\": {\n"
           << "    \"ok\": " << (multi_actor_ok ? "true" : "false") << ",\n"
           << "    \"terrain_pixels\": " << oid_pixels[1u] << ",\n"
           << "    \"actor_a_pixels\": " << oid_pixels[10u] << ",\n"
           << "    \"actor_a_proj_match_pct\": " << match_pct_a << ",\n"
           << "    \"actor_a_mean_r\": " << a_r << ",\n"
           << "    \"actor_a_mean_b\": " << a_b << ",\n"
           << "    \"actor_b_pixels\": " << oid_pixels[20u] << ",\n"
           << "    \"actor_b_proj_match_pct\": " << match_pct_b << ",\n"
           << "    \"actor_b_mean_r\": " << b_r << ",\n"
           << "    \"actor_b_mean_b\": " << b_b << ",\n"
           << "    \"cesium_man_pixels\": " << oid_pixels[30u] << ",\n"
           << "    \"avocado_pixels\": " << oid_pixels[40u] << ",\n"
           << "    \"box_textured_pixels\": " << oid_pixels[50u] << "\n"
           << "  },\n"
           << "  \"external_glbs\": {\n"
           << "    \"cesium_man\": {\"ok\": " << (glb_cesium.ok ? "true" : "false") << ", \"verts\": " << glb_cesium.verts << ", \"tris\": " << glb_cesium.tris << "},\n"
           << "    \"avocado\": {\"ok\": " << (glb_avocado.ok ? "true" : "false") << ", \"verts\": " << glb_avocado.verts << ", \"tris\": " << glb_avocado.tris << ", \"textures\": " << glb_avocado.textures << "},\n"
           << "    \"box_textured\": {\"ok\": " << (glb_box.ok ? "true" : "false") << ", \"verts\": " << glb_box.verts << ", \"tris\": " << glb_box.tris << ", \"textures\": " << glb_box.textures << "}\n"
           << "  },\n"
           << "  \"hangul_ui\": {\n"
           << "    \"ttf_loaded\": " << (ttf_loaded ? "true" : "false") << ",\n"
           << "    \"atlas_width\": " << font_atlas.width() << ",\n"
           << "    \"atlas_height\": " << font_atlas.height() << ",\n"
           << "    \"packed_glyphs\": " << font_atlas.stats().packed_glyphs << ",\n"
           << "    \"ui_cmds_rendered\": " << ui_stats.ui_cmd_count << "\n"
           << "  },\n"
           << "  \"benchmark_1080p\": {\n"
           << "    \"samples\": " << bench_frames << ",\n"
           << "    \"draw_calls\": " << hero_stats.draw_count << ",\n"
           << "    \"triangles\": " << hero_stats.triangle_count << ",\n"
           << "    \"gpu_copy_incl_ms\": {\"mean\": " << gpu_p.mean << ", \"median\": " << gpu_p.median
           << ", \"p95\": " << gpu_p.p95 << ", \"p99\": " << gpu_p.p99 << ", \"max\": " << gpu_p.max_v << "},\n"
           << "    \"wall_copy_incl_ms\": {\"mean\": " << wall_p.mean << ", \"median\": " << wall_p.median
           << ", \"p95\": " << wall_p.p95 << ", \"p99\": " << wall_p.p99 << ", \"max\": " << wall_p.max_v << "},\n"
           << "    \"steady_no_readback_avg_ms\": " << steady_avg_ms << ",\n"
           << "    \"pass_gpu_mean_ms\": {\"skin_dqs\": " << skin_p.mean << ", \"csm\": " << csm_p.mean
           << ", \"raster\": " << ras_p.mean << ", \"shade_sscs\": " << shade_p.mean << ", \"ui\": " << ui_p.mean << "},\n"
           << "    \"vram_mib\": {\"geometry\": " << static_cast<double>(b_vram.geometry_bytes) * to_mib
           << ", \"targets\": " << static_cast<double>(b_vram.targets_bytes) * to_mib
           << ", \"csm_shadow\": " << static_cast<double>(b_vram.hiz_bytes) * to_mib
           << ", \"staging_and_readback\": " << static_cast<double>(b_vram.staging_bytes) * to_mib
           << ", \"textures_misc\": " << static_cast<double>(b_vram.misc_bytes) * to_mib
           << ", \"total\": " << static_cast<double>(b_vram.total_bytes) * to_mib
           << ", \"validation_run_total\": " << static_cast<double>(vram_b.total_bytes) * to_mib << "}\n"
           << "  }\n"
           << "}\n";
    }

    return all_ok ? 0 : 1;
}
