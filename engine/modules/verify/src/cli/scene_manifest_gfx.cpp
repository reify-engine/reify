// engine/modules/verify/src/cli/scene_manifest_gfx.cpp — `reify.scene_manifest/1` -> `ae::gfx::T1Renderer` binder.

#include "ae/verify/scene_manifest_gfx.hpp"

#if defined(AE_VERIFY_HAS_VULKAN_T1) || defined(AE_VERIFY_HAS_METAL_T1)

#if defined(AE_CLI_HAS_GEO) || defined(AE_HAS_GEO)
#include "ae/geo/gltf_anim_player.hpp"
#include "ae/geo/gltf_importer.hpp"
#include "ae/geo/ktx2_loader.hpp"
#endif

#if defined(AE_CLI_HAS_ANIM) || defined(AE_HAS_ANIM)
#include "ae/anim/anim_math.hpp"
#endif

#include "ae/core/det_math.hpp"

#if defined(AE_CLI_HAS_RUNTIME) || defined(AE_HAS_UI)
#include "ae/ui/font_atlas.hpp"
#include "ae/ui/utf8.hpp"
#endif

#include <algorithm>
#include <cctype>
#include <cerrno>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <limits>
#include <set>

namespace ae::verify {
namespace fs = std::filesystem;

namespace {

std::string lowerExtension(const std::string& path) {
    std::string ext = fs::path(path).extension().string();
    for (char& c : ext) {
        c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
    }
    return ext;
}

SceneManifestBindResult bindFail(const std::string& code, const std::string& msg) {
    SceneManifestBindResult r{};
    r.ok            = false;
    r.error_code    = code;
    r.error_message = msg;
    return r;
}

void norm3f(float v[3], float fx, float fy, float fz) {
    const float len = ae::core::det_sqrt(v[0] * v[0] + v[1] * v[1] + v[2] * v[2]);
    if (len > 1e-8f && std::isfinite(len)) {
        v[0] /= len;
        v[1] /= len;
        v[2] /= len;
    } else {
        v[0] = fx;
        v[1] = fy;
        v[2] = fz;
    }
}

inline float canonZero(float v) noexcept {
    return (v == 0.0f) ? 0.0f : v;
}

#if defined(AE_CLI_HAS_GEO) || defined(AE_HAS_GEO)
// Deterministic zero-libm conversion from column-major rigid 4x4 skinning matrix -> 32B T1DualQuat
// using Shepperd's quaternion extraction + ae::core::det_sqrt (and ae::anim::DualQuat when linked).
ae::gfx::T1DualQuat mat4ToDualQuatDeterministic(const ae::geo::Mat4& m, float ground_y_offset) noexcept {
    float c0[3] = {m.m[0], m.m[1], m.m[2]};
    float c1[3] = {m.m[4], m.m[5], m.m[6]};
    float c2[3] = {m.m[8], m.m[9], m.m[10]};
    norm3f(c0, 1.0f, 0.0f, 0.0f);
    norm3f(c1, 0.0f, 1.0f, 0.0f);
    norm3f(c2, 0.0f, 0.0f, 1.0f);

    const float r00 = c0[0], r10 = c0[1], r20 = c0[2];
    const float r01 = c1[0], r11 = c1[1], r21 = c1[2];
    const float r02 = c2[0], r12 = c2[1], r22 = c2[2];

    float qx = 0.0f, qy = 0.0f, qz = 0.0f, qw = 1.0f;
    const float tr = r00 + r11 + r22;
    if (tr > 0.0f) {
        const float s = 2.0f * ae::core::det_sqrt(tr + 1.0f);
        qw = 0.25f * s;
        qx = (r21 - r12) / s;
        qy = (r02 - r20) / s;
        qz = (r10 - r01) / s;
    } else if (r00 > r11 && r00 > r22) {
        const float s = 2.0f * ae::core::det_sqrt(std::max(1e-12f, 1.0f + r00 - r11 - r22));
        qw = (r21 - r12) / s;
        qx = 0.25f * s;
        qy = (r01 + r10) / s;
        qz = (r02 + r20) / s;
    } else if (r11 > r22) {
        const float s = 2.0f * ae::core::det_sqrt(std::max(1e-12f, 1.0f + r11 - r00 - r22));
        qw = (r02 - r20) / s;
        qx = (r01 + r10) / s;
        qy = 0.25f * s;
        qz = (r12 + r21) / s;
    } else {
        const float s = 2.0f * ae::core::det_sqrt(std::max(1e-12f, 1.0f + r22 - r00 - r11));
        qw = (r10 - r01) / s;
        qx = (r02 + r20) / s;
        qy = (r12 + r21) / s;
        qz = 0.25f * s;
    }
    const float qlen = ae::core::det_sqrt(qx * qx + qy * qy + qz * qz + qw * qw);
    if (qlen > 1e-12f) {
        const float inv = 1.0f / qlen;
        qx *= inv; qy *= inv; qz *= inv; qw *= inv;
    } else {
        qx = 0.0f; qy = 0.0f; qz = 0.0f; qw = 1.0f;
    }

    // Conjugate translation when bind vertices were shifted by (0, -ground_y_offset, 0):
    // M' = T(0,-g,0) * M * T(0,+g,0) => t' = t + R*(0,g,0) - (0,g,0)
    float tx = m.m[12] + r01 * ground_y_offset;
    float ty = m.m[13] + (r11 - 1.0f) * ground_y_offset;
    float tz = m.m[14] + r21 * ground_y_offset;

    ae::gfx::T1DualQuat out{};
#if defined(AE_CLI_HAS_ANIM) || defined(AE_HAS_ANIM)
    ae::anim::DualQuat dq = ae::anim::DualQuat::fromRotTrans(
        ae::anim::Quat{qx, qy, qz, qw},
        ae::anim::Vec3{tx, ty, tz});
    dq.normalizeInPlace();
    out.real[0] = canonZero(dq.real.x);
    out.real[1] = canonZero(dq.real.y);
    out.real[2] = canonZero(dq.real.z);
    out.real[3] = canonZero(dq.real.w);
    out.dual[0] = canonZero(dq.dual.x);
    out.dual[1] = canonZero(dq.dual.y);
    out.dual[2] = canonZero(dq.dual.z);
    out.dual[3] = canonZero(dq.dual.w);
#else
    out.real[0] = canonZero(qx);
    out.real[1] = canonZero(qy);
    out.real[2] = canonZero(qz);
    out.real[3] = canonZero(qw);
    // dual = 0.5 * (t_quat * r)
    const float dx = 0.5f * ( tx * qw + ty * qz - tz * qy);
    const float dy = 0.5f * (-tx * qz + ty * qw + tz * qx);
    const float dz = 0.5f * ( tx * qy - ty * qx + tz * qw);
    const float dw = 0.5f * (-tx * qx - ty * qy - tz * qz);
    out.dual[0] = canonZero(dx);
    out.dual[1] = canonZero(dy);
    out.dual[2] = canonZero(dz);
    out.dual[3] = canonZero(dw);
#endif
    return out;
}
#endif

ae::gfx::T1PbrMaterial toT1Material(const SceneManifestMaterial& m) {
    ae::gfx::T1PbrMaterial tm{};
    for (int i = 0; i < 4; ++i) tm.base_color_factor[i] = m.base_color_factor[i];
    tm.emissive_alpha[0] = m.emissive_factor[0];
    tm.emissive_alpha[1] = m.emissive_factor[1];
    tm.emissive_alpha[2] = m.emissive_factor[2];
    tm.emissive_alpha[3] = m.alpha_cutoff;
    tm.pbr_factors[0]    = m.metallic;
    tm.pbr_factors[1]    = m.roughness;
    tm.pbr_factors[2]    = m.normal_scale;
    tm.pbr_factors[3]    = m.occlusion_strength;
    tm.tex_indices[0]    = (m.albedo_texture   == kSceneManifestInvalidId) ? ae::gfx::T1_INVALID_INDEX : m.albedo_texture;
    tm.tex_indices[1]    = (m.normal_texture   == kSceneManifestInvalidId) ? ae::gfx::T1_INVALID_INDEX : m.normal_texture;
    tm.tex_indices[2]    = (m.orm_texture      == kSceneManifestInvalidId) ? ae::gfx::T1_INVALID_INDEX : m.orm_texture;
    tm.tex_indices[3]    = (m.emissive_texture == kSceneManifestInvalidId) ? ae::gfx::T1_INVALID_INDEX : m.emissive_texture;
    tm.flags             = 0u;
    if (m.double_sided) tm.flags |= ae::gfx::T1_MAT_FLAG_DOUBLE_SIDED;
    if (m.alpha_mask)   tm.flags |= ae::gfx::T1_MAT_FLAG_ALPHA_MASK;
    if (m.micro_detail) tm.flags |= ae::gfx::T1_MAT_FLAG_MICRO_DETAIL;
    if (m.translucent)  tm.flags |= ae::gfx::T1_MAT_FLAG_TRANSLUCENT;
    if (m.water)        tm.flags |= ae::gfx::T1_MAT_FLAG_WATER;
    tm.detail_scale    = m.detail_scale;
    tm.detail_strength = m.detail_strength;
    tm.clearcoat       = m.clearcoat;
    return tm;
}

ae::gfx::T1SceneAtmosphere toT1Atmosphere(const SceneManifestAtmosphere& a) {
    ae::gfx::T1SceneAtmosphere t{};
    for (int i = 0; i < 3; ++i) {
        t.sky_horizon[i]      = a.sky_horizon[i];
        t.sky_zenith[i]       = a.sky_zenith[i];
        t.fog_color[i]        = a.fog_color[i];
        t.ambient_ground[i]   = a.ambient_ground[i];
        t.ambient_sky[i]      = a.ambient_sky[i];
        t.csm_splits[i]       = a.csm_splits[i];
        t.water_absorption[i] = a.water_absorption[i];
    }
    t.cloud_strength      = a.cloud_strength;
    t.sun_disc_strength   = a.sun_disc_strength;
    t.fog_density         = a.fog_density;
    t.exposure            = a.exposure;
    t.sscs_length_m       = a.sscs_length_m;
    t.sscs_thickness      = a.sscs_thickness;
    t.sscs_strength       = a.sscs_strength;
    t.csm_bias            = a.csm_bias;
    t.vol_scattering      = a.vol_scattering;
    t.vol_anisotropy      = a.vol_anisotropy;
    t.vol_max_dist        = a.vol_max_dist;
    t.gi_strength         = a.gi_strength;
    t.sun_angular_rad     = a.sun_angular_rad;
    t.water_ior           = a.water_ior;
    t.water_wave_scale    = a.water_wave_scale;
    t.water_wave_strength = a.water_wave_strength;
    t.sharpen_strength    = a.sharpen_strength;
    return t;
}

} // namespace

bool buildProceduralReifyMesh(const std::string& preset,
                              const std::array<float, 3>& size,
                              float uv_scale,
                              uint32_t mat_id,
                              std::vector<ae::gfx::ReifyVertex>& out_verts,
                              std::vector<uint32_t>& out_indices) {
    out_verts.clear();
    out_indices.clear();
    if (preset == "unit_cube" || preset == "box") {
        const float hx = (preset == "unit_cube") ? 0.5f : (0.5f * size[0]);
        const float hy = (preset == "unit_cube") ? 0.5f : (0.5f * size[1]);
        const float hz = (preset == "unit_cube") ? 0.5f : (0.5f * size[2]);
        struct Face { float n[3]; float t[4]; float p[4][3]; };
        const Face faces[6] = {
            {{ 0, 0, 1}, { 1, 0, 0, 1}, {{-hx,-hy, hz}, { hx,-hy, hz}, { hx, hy, hz}, {-hx, hy, hz}}},
            {{ 0, 0,-1}, {-1, 0, 0, 1}, {{ hx,-hy,-hz}, {-hx,-hy,-hz}, {-hx, hy,-hz}, { hx, hy,-hz}}},
            {{ 1, 0, 0}, { 0, 0,-1, 1}, {{ hx,-hy, hz}, { hx,-hy,-hz}, { hx, hy,-hz}, { hx, hy, hz}}},
            {{-1, 0, 0}, { 0, 0, 1, 1}, {{-hx,-hy,-hz}, {-hx,-hy, hz}, {-hx, hy, hz}, {-hx, hy,-hz}}},
            {{ 0, 1, 0}, { 1, 0, 0, 1}, {{-hx, hy, hz}, { hx, hy, hz}, { hx, hy,-hz}, {-hx, hy,-hz}}},
            {{ 0,-1, 0}, { 1, 0, 0, 1}, {{-hx,-hy,-hz}, { hx,-hy,-hz}, { hx,-hy, hz}, {-hx,-hy, hz}}},
        };
        const float uvs[4][2] = {{0.0f, 0.0f}, {uv_scale, 0.0f}, {uv_scale, uv_scale}, {0.0f, uv_scale}};
        out_verts.reserve(24u);
        out_indices.reserve(36u);
        for (int f = 0; f < 6; ++f) {
            const uint32_t base = static_cast<uint32_t>(out_verts.size());
            for (int k = 0; k < 4; ++k) {
                ae::gfx::ReifyVertex v{};
                v.pos[0] = faces[f].p[k][0]; v.pos[1] = faces[f].p[k][1]; v.pos[2] = faces[f].p[k][2];
                v.u = uvs[k][0]; v.v = uvs[k][1];
                v.norm[0] = faces[f].n[0]; v.norm[1] = faces[f].n[1]; v.norm[2] = faces[f].n[2];
                v.tangent[0] = faces[f].t[0]; v.tangent[1] = faces[f].t[1];
                v.tangent[2] = faces[f].t[2]; v.tangent[3] = faces[f].t[3];
                v.material_index = mat_id;
                out_verts.push_back(v);
            }
            out_indices.push_back(base + 0u); out_indices.push_back(base + 1u); out_indices.push_back(base + 2u);
            out_indices.push_back(base + 0u); out_indices.push_back(base + 2u); out_indices.push_back(base + 3u);
        }
        return true;
    }
    if (preset == "plane") {
        const float hx = 0.5f * size[0];
        const float hz = 0.5f * size[2];
        const float p[4][3] = {
            {-hx, 0.0f,  hz},
            { hx, 0.0f,  hz},
            { hx, 0.0f, -hz},
            {-hx, 0.0f, -hz},
        };
        const float uvs[4][2] = {{0.0f, 0.0f}, {uv_scale, 0.0f}, {uv_scale, uv_scale}, {0.0f, uv_scale}};
        out_verts.reserve(4u);
        out_indices = {0u, 1u, 2u, 0u, 2u, 3u};
        for (int k = 0; k < 4; ++k) {
            ae::gfx::ReifyVertex v{};
            v.pos[0] = p[k][0]; v.pos[1] = p[k][1]; v.pos[2] = p[k][2];
            v.u = uvs[k][0]; v.v = uvs[k][1];
            v.norm[0] = 0.0f; v.norm[1] = 1.0f; v.norm[2] = 0.0f;
            v.tangent[0] = 1.0f; v.tangent[1] = 0.0f; v.tangent[2] = 0.0f; v.tangent[3] = 1.0f;
            v.material_index = mat_id;
            out_verts.push_back(v);
        }
        return true;
    }
    return false;
}

struct SceneManifestSkinnedActor::Impl {
#if defined(AE_CLI_HAS_GEO) || defined(AE_HAS_GEO)
    ae::geo::GltfAnimPlayer          player;
    std::vector<int>                 joint_node_indices;
    std::vector<uint32_t>            extremity_joint_indices;
    std::vector<std::array<float,3>> bind_joint_positions;
    std::array<float, 3>             bind_aabb_min = {-0.5f, 0.0f, -0.5f};
    std::array<float, 3>             bind_aabb_max = { 0.5f, 1.8f,  0.5f};
    float                            ground_y_offset = 0.0f;
#endif
};

template <typename RendererT>
SceneManifestBindResult bindSceneManifestImpl(
    const SceneManifest& manifest,
    RendererT& renderer,
    const std::string& font_override_path,
    const std::vector<std::string>& ui_texts,
    ae::ui::FontAtlas* out_font_atlas) {

    SceneManifestBindResult res{};

    auto uploadMaterialTexFile = [&](const std::string& resolved_path,
                                     const std::string& label,
                                     uint32_t& out_slot,
                                     std::string& out_err_code,
                                     std::string& out_err_msg) -> bool {
        const std::string ext = lowerExtension(resolved_path);
        const char* cname = label.empty() ? "manifest_tex" : label.c_str();
        if (ext == ".png") {
            std::vector<uint8_t> rgba;
            uint32_t w = 0u, h = 0u;
            std::string perr;
            if (!decodePngFileToRgba8(resolved_path, rgba, w, h, perr)) {
                out_err_code = "SCENE_MANIFEST_ASSET_LOAD_FAILED";
                out_err_msg  = perr;
                return false;
            }
            out_slot = renderer.upload_material_texture_rgba8(rgba.data(), w, h, cname);
            if (out_slot == ae::gfx::T1_INVALID_INDEX) {
                out_err_code = "SCENE_MANIFEST_CAPACITY_EXCEEDED";
                out_err_msg  = "Material texture capacity exceeded (device max " +
                               std::to_string(renderer.max_bindless_textures()) + ") while uploading: " + resolved_path;
                return false;
            }
            return true;
        }
        if (ext == ".ktx2") {
#if defined(AE_CLI_HAS_GEO) || defined(AE_HAS_GEO)
            ae::geo::Ktx2LoadResult kr = ae::geo::loadKtx2File(resolved_path);
            if (!kr.ok || kr.texture.levels.empty()) {
                out_err_code = "SCENE_MANIFEST_ASSET_LOAD_FAILED";
                out_err_msg  = "KTX2 load failed (" + resolved_path + "): " + kr.message;
                return false;
            }
            const auto& m0 = kr.texture.levels[0];
            if (ae::geo::ktx2FormatIsBc7(kr.texture.vkFormat)) {
                out_slot = renderer.upload_material_texture_bc7(
                    m0.bytes.data(), m0.bytes.size(), m0.width, m0.height, cname);
            } else {
                out_slot = renderer.upload_material_texture_rgba8(
                    m0.bytes.data(), m0.width, m0.height, cname);
            }
            if (out_slot == ae::gfx::T1_INVALID_INDEX) {
                out_err_code = "SCENE_MANIFEST_CAPACITY_EXCEEDED";
                out_err_msg  = "Material texture capacity exceeded (device max " +
                               std::to_string(renderer.max_bindless_textures()) + ") while uploading KTX2: " + resolved_path;
                return false;
            }
            return true;
#else
            out_err_code = "SCENE_MANIFEST_GEO_UNAVAILABLE";
            out_err_msg  = "Binary built without ae_geo KTX2 loader; cannot load: " + resolved_path;
            return false;
#endif
        }
        out_err_code = "SCENE_MANIFEST_UNSUPPORTED_TEXTURE_FORMAT";
        out_err_msg  = "Unsupported texture extension (expected .png or .ktx2): " + resolved_path;
        return false;
    };

    // 1. Explicit material textures (IDs 0..T-1)
    for (const auto& tex : manifest.textures) {
        uint32_t slot = ae::gfx::T1_INVALID_INDEX;
        std::string ec, em;
        if (!uploadMaterialTexFile(tex.resolved_path, tex.name.empty() ? tex.path : tex.name, slot, ec, em)) {
            return bindFail(ec, em);
        }
        if (slot != tex.id) {
            return bindFail("SCENE_MANIFEST_ID_MISMATCH",
                            "Uploaded texture slot " + std::to_string(slot) +
                            " does not match declared texture id " + std::to_string(tex.id));
        }
        ++res.textures_uploaded;
    }

    // 2. Explicit PBR materials (slot 0 updates built-in default material; slots 1..M register contiguously)
    for (const auto& mat : manifest.materials) {
        const ae::gfx::T1PbrMaterial tm = toT1Material(mat);
        if (mat.id == 0u && renderer.material_count() >= 1u) {
            renderer.update_material(0u, tm);
        } else {
            const uint32_t mid = renderer.register_material(tm);
            if (mid == ae::gfx::T1_INVALID_INDEX) {
                return bindFail("SCENE_MANIFEST_CAPACITY_EXCEEDED",
                                "Material capacity exceeded while registering material id " + std::to_string(mat.id));
            }
            if (mid != mat.id) {
                return bindFail("SCENE_MANIFEST_ID_MISMATCH",
                                "Registered material id " + std::to_string(mid) +
                                " does not match declared material id " + std::to_string(mat.id));
            }
        }
        ++res.materials_registered;
    }

    // 3. Meshes (IDs 0..K-1) — static AND skinned GLB + procedural
    for (const auto& mesh : manifest.meshes) {
        std::vector<ae::gfx::ReifyVertex>       verts;
        std::vector<ae::gfx::T1SkinBindVertex8> skin_verts;
        std::vector<ae::gfx::T1MorphTargetDesc> morph_targets;
        std::vector<uint32_t>                   idxs;
        bool                                   is_skinned_reg = false;
        uint32_t                               skin_bone_cnt  = 0u;
        SceneManifestSkinnedActor              skinned_actor{};
        SceneManifestMeshBounds                mbounds{};
        mbounds.mesh_id = mesh.id;
        std::array<float, 3> bmin = { 1.0e30f,  1.0e30f,  1.0e30f};
        std::array<float, 3> bmax = {-1.0e30f, -1.0e30f, -1.0e30f};

        if (mesh.source == SceneManifestMeshSource::Procedural) {
            if (mesh.default_material_id >= renderer.material_count()) {
                return bindFail("SCENE_MANIFEST_INVALID",
                                "Procedural mesh " + std::to_string(mesh.id) +
                                " references unregistered material id " + std::to_string(mesh.default_material_id));
            }
            if (!buildProceduralReifyMesh(mesh.preset, mesh.size, mesh.uv_scale,
                                          mesh.default_material_id, verts, idxs)) {
                return bindFail("SCENE_MANIFEST_INVALID", "Unknown procedural mesh preset: " + mesh.preset);
            }
            for (const auto& v : verts) {
                for (int k = 0; k < 3; ++k) {
                    bmin[static_cast<size_t>(k)] = std::min(bmin[static_cast<size_t>(k)], v.pos[k]);
                    bmax[static_cast<size_t>(k)] = std::max(bmax[static_cast<size_t>(k)], v.pos[k]);
                }
            }
        } else {
#if defined(AE_CLI_HAS_GEO) || defined(AE_HAS_GEO)
            ae::geo::GltfImportOptions gopts{};
            gopts.rejectNonUniformJointScale = false;
            gopts.decodeImagesAndBuildMips   = true;
            gopts.optimizeWithMeshopt        = !mesh.skinned; // Keep bind vertex layout intact for skinned meshes
            gopts.unitScale                  = mesh.unit_scale;

            ae::geo::ImportedGltfAsset asset = ae::geo::importGltfFile(mesh.resolved_path, gopts);
            if (!asset.ok || asset.meshes.empty()) {
                std::string detail = asset.errors.empty()
                    ? "no meshes decoded"
                    : asset.errors[0].format();
                return bindFail("SCENE_MANIFEST_ASSET_LOAD_FAILED",
                                "Failed loading GLB (" + mesh.resolved_path + "): " + detail);
            }
            if (mesh.mesh_index >= 0 && static_cast<size_t>(mesh.mesh_index) >= asset.meshes.size()) {
                return bindFail("SCENE_MANIFEST_INVALID_MESH_INDEX",
                                "mesh_index " + std::to_string(mesh.mesh_index) +
                                " out of range for GLB (" + mesh.resolved_path +
                                ", meshes=" + std::to_string(asset.meshes.size()) + ")");
            }

            std::vector<uint32_t> gltf_mat_to_t1;
            uint32_t default_mat = mesh.default_material_id;

            if (mesh.import_embedded_materials) {
                std::vector<uint32_t> img_to_slot(asset.images.size(), ae::gfx::T1_INVALID_INDEX);
                const std::string label = mesh.name.empty() ? fs::path(mesh.resolved_path).filename().string() : mesh.name;
                for (size_t i = 0; i < asset.images.size(); ++i) {
                    const auto& im = asset.images[i];
                    if (im.decoded && !im.mipLevels.empty() && !im.mipChainRgba8.empty()) {
                        const auto& m0 = im.mipLevels[0];
                        if (m0.width > 0u && m0.height > 0u &&
                            m0.byteOffset + m0.byteSize <= im.mipChainRgba8.size()) {
                            const uint32_t slot = renderer.upload_material_texture_rgba8(
                                im.mipChainRgba8.data() + m0.byteOffset, m0.width, m0.height, label.c_str());
                            if (slot == ae::gfx::T1_INVALID_INDEX) {
                                return bindFail("SCENE_MANIFEST_CAPACITY_EXCEEDED",
                                                "Bindless material texture limit (" +
                                                std::to_string(renderer.max_bindless_textures()) +
                                                ") exceeded while importing GLB: " +
                                                mesh.resolved_path);
                            }
                            img_to_slot[i] = slot;
                            ++res.textures_uploaded;
                        }
                    } else if (im.format == ae::geo::ImageContainerFormat::Ktx2 && !im.rawBytes.empty()) {
                        ae::geo::Ktx2LoadResult kr = ae::geo::loadKtx2Memory(
                            im.rawBytes.data(), im.rawBytes.size(), label);
                        if (!kr.ok || kr.texture.levels.empty()) {
                            return bindFail("SCENE_MANIFEST_ASSET_LOAD_FAILED",
                                            "Embedded KTX2 decode failed in GLB (" + mesh.resolved_path + "): " + kr.message);
                        }
                        const auto& m0 = kr.texture.levels[0];
                        const uint32_t slot = ae::geo::ktx2FormatIsBc7(kr.texture.vkFormat)
                            ? renderer.upload_material_texture_bc7(m0.bytes.data(), m0.bytes.size(), m0.width, m0.height, label.c_str())
                            : renderer.upload_material_texture_rgba8(m0.bytes.data(), m0.width, m0.height, label.c_str());
                        if (slot == ae::gfx::T1_INVALID_INDEX) {
                            return bindFail("SCENE_MANIFEST_CAPACITY_EXCEEDED",
                                            "Bindless material texture limit (" +
                                            std::to_string(renderer.max_bindless_textures()) +
                                            ") exceeded for embedded KTX2 in: " +
                                            mesh.resolved_path);
                        }
                        img_to_slot[i] = slot;
                        ++res.textures_uploaded;
                    }
                }

                auto resolve_tex = [&](int tex_idx) -> uint32_t {
                    if (tex_idx < 0 || static_cast<size_t>(tex_idx) >= asset.textures.size()) {
                        return ae::gfx::T1_INVALID_INDEX;
                    }
                    const int img_idx = asset.textures[static_cast<size_t>(tex_idx)].imageIndex;
                    if (img_idx < 0 || static_cast<size_t>(img_idx) >= img_to_slot.size()) {
                        return ae::gfx::T1_INVALID_INDEX;
                    }
                    return img_to_slot[static_cast<size_t>(img_idx)];
                };

                gltf_mat_to_t1.resize(asset.materials.size(), 0u);
                for (size_t mi = 0; mi < asset.materials.size(); ++mi) {
                    const auto& gm = asset.materials[mi];
                    ae::gfx::T1PbrMaterial tm{};
                    tm.base_color_factor[0] = gm.baseColorFactor.x;
                    tm.base_color_factor[1] = gm.baseColorFactor.y;
                    tm.base_color_factor[2] = gm.baseColorFactor.z;
                    tm.base_color_factor[3] = gm.baseColorFactor.w;
                    tm.pbr_factors[0]       = gm.metallicFactor;
                    tm.pbr_factors[1]       = gm.roughnessFactor;
                    tm.pbr_factors[2]       = gm.normalScale;
                    tm.pbr_factors[3]       = gm.occlusionStrength;
                    tm.emissive_alpha[0]    = gm.emissiveFactor.x;
                    tm.emissive_alpha[1]    = gm.emissiveFactor.y;
                    tm.emissive_alpha[2]    = gm.emissiveFactor.z;
                    tm.emissive_alpha[3]    = gm.alphaCutoff;
                    tm.tex_indices[0]       = resolve_tex(gm.baseColorTexture);
                    tm.tex_indices[1]       = resolve_tex(gm.normalTexture);
                    tm.tex_indices[2]       = resolve_tex(gm.metallicRoughnessTexture);
                    tm.tex_indices[3]       = resolve_tex(gm.emissiveTexture);
                    if (gm.doubleSided) tm.flags |= ae::gfx::T1_MAT_FLAG_DOUBLE_SIDED;
                    if (gm.alphaMode == ae::geo::AlphaMode::Mask)  tm.flags |= ae::gfx::T1_MAT_FLAG_ALPHA_MASK;
                    if (gm.alphaMode == ae::geo::AlphaMode::Blend) tm.flags |= ae::gfx::T1_MAT_FLAG_TRANSLUCENT;
                    const uint32_t reg_id = renderer.register_material(tm);
                    if (reg_id == ae::gfx::T1_INVALID_INDEX) {
                        return bindFail("SCENE_MANIFEST_CAPACITY_EXCEEDED",
                                        "Material table capacity exceeded while importing GLB: " + mesh.resolved_path);
                    }
                    gltf_mat_to_t1[mi] = reg_id;
                    ++res.materials_registered;
                }

                if (default_mat == kSceneManifestInvalidId) {
                    if (!gltf_mat_to_t1.empty()) {
                        default_mat = gltf_mat_to_t1[0];
                    } else {
                        ae::gfx::T1PbrMaterial dm{};
                        default_mat = renderer.register_material(dm);
                        if (default_mat == ae::gfx::T1_INVALID_INDEX) {
                            return bindFail("SCENE_MANIFEST_CAPACITY_EXCEEDED",
                                            "Material table capacity exceeded for default GLB material");
                        }
                        ++res.materials_registered;
                    }
                }
            } else {
                if (default_mat == kSceneManifestInvalidId) default_mat = 0u;
                if (default_mat >= renderer.material_count()) {
                    return bindFail("SCENE_MANIFEST_INVALID",
                                    "GLB mesh " + std::to_string(mesh.id) +
                                    " references unregistered default_material_id " + std::to_string(default_mat));
                }
            }

            if (mesh.skinned) {
                if (mesh.skin_index >= asset.skins.size()) {
                    return bindFail("SCENE_MANIFEST_SKIN_MISSING",
                                    "GLB declared skinned=true with skin_index=" + std::to_string(mesh.skin_index) +
                                    ", but asset has " + std::to_string(asset.skins.size()) + " skin(s): " +
                                    mesh.resolved_path);
                }
                const auto& skin = asset.skins[mesh.skin_index];
                if (skin.jointNodeIndices.empty()) {
                    return bindFail("SCENE_MANIFEST_SKIN_MISSING",
                                    "GLB skin has 0 joints: " + mesh.resolved_path);
                }
                skin_bone_cnt = static_cast<uint32_t>(skin.jointNodeIndices.size());

                float min_y = 1.0e30f;
                auto append_skinned_mesh = [&](int mi) {
                    if (mi < 0 || static_cast<size_t>(mi) >= asset.meshes.size()) return;
                    const auto& gm = asset.meshes[static_cast<size_t>(mi)];
                    for (const auto& prim : gm.primitives) {
                        const uint32_t base_v = static_cast<uint32_t>(skin_verts.size());
                        const uint32_t mat_id = (mesh.import_embedded_materials &&
                                                 prim.materialIndex >= 0 &&
                                                 static_cast<size_t>(prim.materialIndex) < gltf_mat_to_t1.size())
                            ? gltf_mat_to_t1[static_cast<size_t>(prim.materialIndex)]
                            : default_mat;
                        for (size_t vi = 0; vi < prim.positions.size(); ++vi) {
                            const auto& wp = prim.positions[vi];
                            const auto  wn = (vi < prim.normals.size())
                                ? prim.normals[vi]
                                : ae::geo::Vec3{0.0f, 1.0f, 0.0f};
                            ae::gfx::T1SkinBindVertex8 sv{};
                            sv.pos_u[0] = wp.x;
                            sv.pos_u[1] = wp.y;
                            sv.pos_u[2] = wp.z;
                            sv.pos_u[3] = (vi < prim.uv0.size()) ? prim.uv0[vi].x : 0.0f;
                            float n3[3] = {wn.x, wn.y, wn.z};
                            norm3f(n3, 0.0f, 1.0f, 0.0f);
                            sv.norm_v[0] = n3[0];
                            sv.norm_v[1] = n3[1];
                            sv.norm_v[2] = n3[2];
                            sv.norm_v[3] = (vi < prim.uv0.size()) ? prim.uv0[vi].y : 0.0f;
                            if (vi < prim.tangents.size()) {
                                float t3[3] = {prim.tangents[vi].x, prim.tangents[vi].y, prim.tangents[vi].z};
                                norm3f(t3, 1.0f, 0.0f, 0.0f);
                                sv.tangent[0] = t3[0]; sv.tangent[1] = t3[1];
                                sv.tangent[2] = t3[2]; sv.tangent[3] = prim.tangents[vi].w;
                            } else {
                                sv.tangent[0] = 1.0f; sv.tangent[1] = 0.0f;
                                sv.tangent[2] = 0.0f; sv.tangent[3] = 1.0f;
                            }
                            if (prim.hasSkin && vi < prim.joints.size() && vi < prim.weights.size()) {
                                const bool has8 = (prim.hasSkin8 && vi < prim.joints1.size() && vi < prim.weights1.size());
                                float wsum = 0.0f;
                                for (int k = 0; k < 4; ++k) {
                                    sv.joints[k]  = std::min<uint32_t>(prim.joints[vi][static_cast<size_t>(k)],
                                                                       skin_bone_cnt - 1u);
                                    sv.weights[k] = std::max(0.0f, prim.weights[vi][static_cast<size_t>(k)]);
                                    wsum += sv.weights[k];
                                    if (has8) {
                                        sv.joints_hi[k]  = std::min<uint32_t>(prim.joints1[vi][static_cast<size_t>(k)],
                                                                              skin_bone_cnt - 1u);
                                        sv.weights_hi[k] = std::max(0.0f, prim.weights1[vi][static_cast<size_t>(k)]);
                                        wsum += sv.weights_hi[k];
                                    }
                                }
                                if (wsum > 1e-6f) {
                                    const float inv = 1.0f / wsum;
                                    for (int k = 0; k < 4; ++k) {
                                        sv.weights[k]    *= inv;
                                        sv.weights_hi[k] *= inv;
                                    }
                                } else {
                                    sv.joints[0] = 0u; sv.weights[0] = 1.0f;
                                    sv.weights[1] = sv.weights[2] = sv.weights[3] = 0.0f;
                                    sv.weights_hi[0] = sv.weights_hi[1] = sv.weights_hi[2] = sv.weights_hi[3] = 0.0f;
                                }
                            } else {
                                sv.joints[0] = 0u; sv.joints[1] = 0u; sv.joints[2] = 0u; sv.joints[3] = 0u;
                                sv.weights[0] = 1.0f; sv.weights[1] = 0.0f; sv.weights[2] = 0.0f; sv.weights[3] = 0.0f;
                            }
                            sv.material_index = mat_id;
                            sv.rough_scale    = 1.0f;
                            sv.metal_scale    = 1.0f;
                            sv.ao             = 1.0f;
                            min_y = std::min(min_y, wp.y);
                            skin_verts.push_back(sv);
                        }
                        if (!prim.morphTargets.empty()) {
                            const size_t tcnt = std::min<size_t>(prim.morphTargets.size(), ae::gfx::T1_MAX_MORPH_TARGETS);
                            if (morph_targets.size() < tcnt) {
                                const size_t old_t = morph_targets.size();
                                morph_targets.resize(tcnt);
                                for (size_t m = old_t; m < tcnt; ++m) {
                                    morph_targets[m].name = prim.morphTargets[m].name;
                                    morph_targets[m].default_weight = (m < prim.defaultMorphWeights.size()) ? prim.defaultMorphWeights[m] : 0.0f;
                                    morph_targets[m].deltas.resize(base_v);
                                }
                            }
                            for (size_t m = 0; m < morph_targets.size(); ++m) {
                                morph_targets[m].deltas.resize(skin_verts.size());
                                if (m < tcnt) {
                                    const auto& smt = prim.morphTargets[m];
                                    for (size_t vi = 0; vi < prim.positions.size(); ++vi) {
                                        ae::gfx::T1MorphDelta md{};
                                        if (vi < smt.deltaPositions.size()) {
                                            md.delta_pos[0] = smt.deltaPositions[vi].x;
                                            md.delta_pos[1] = smt.deltaPositions[vi].y;
                                            md.delta_pos[2] = smt.deltaPositions[vi].z;
                                        }
                                        if (vi < smt.deltaNormals.size()) {
                                            md.delta_normal[0] = smt.deltaNormals[vi].x;
                                            md.delta_normal[1] = smt.deltaNormals[vi].y;
                                            md.delta_normal[2] = smt.deltaNormals[vi].z;
                                        }
                                        if (vi < smt.deltaTangents.size()) {
                                            md.delta_tangent[0] = smt.deltaTangents[vi].x;
                                            md.delta_tangent[1] = smt.deltaTangents[vi].y;
                                            md.delta_tangent[2] = smt.deltaTangents[vi].z;
                                        }
                                        morph_targets[m].deltas[base_v + vi] = md;
                                    }
                                }
                            }
                        } else if (!morph_targets.empty()) {
                            for (auto& mt : morph_targets) mt.deltas.resize(skin_verts.size());
                        }
                        for (uint32_t ii : prim.indices) idxs.push_back(base_v + ii);
                    }
                };

                if (mesh.mesh_index >= 0) {
                    append_skinned_mesh(mesh.mesh_index);
                } else {
                    bool found_skin_di = false;
                    for (const auto& di : asset.drawInstances) {
                        if (di.skinIndex == static_cast<int>(mesh.skin_index)) {
                            append_skinned_mesh(di.meshIndex);
                            found_skin_di = true;
                        }
                    }
                    if (!found_skin_di) {
                        for (size_t mi = 0; mi < asset.meshes.size(); ++mi) {
                            append_skinned_mesh(static_cast<int>(mi));
                        }
                    }
                }
                if (skin_verts.empty() || idxs.empty()) {
                    return bindFail("SCENE_MANIFEST_ASSET_LOAD_FAILED",
                                    "Skinned GLB yielded empty geometry: " + mesh.resolved_path);
                }
                const float g_off = (mesh.ground_min_y && std::isfinite(min_y)) ? min_y : 0.0f;
                for (auto& sv : skin_verts) {
                    sv.pos_u[1] -= g_off;
                    for (int k = 0; k < 3; ++k) {
                        bmin[static_cast<size_t>(k)] = std::min(bmin[static_cast<size_t>(k)], sv.pos_u[k]);
                        bmax[static_cast<size_t>(k)] = std::max(bmax[static_cast<size_t>(k)], sv.pos_u[k]);
                    }
                }

                // Bind deterministic GltfAnimPlayer & identify leaf/extremity joints for 3D trajectories
                auto impl = std::make_shared<SceneManifestSkinnedActor::Impl>();
                impl->ground_y_offset    = g_off;
                impl->joint_node_indices = skin.jointNodeIndices;
                impl->bind_aabb_min      = bmin;
                impl->bind_aabb_max      = bmax;
                if (!impl->player.bind(asset, static_cast<int>(mesh.skin_index))) {
                    return bindFail("SCENE_MANIFEST_SKIN_BIND_FAILED",
                                    "GltfAnimPlayer::bind failed for skinned GLB: " + mesh.resolved_path);
                }

                // Compute leaf joints (joints with no other skin joint as child) + root/highest/lowest joints
                std::set<int> joint_node_set(skin.jointNodeIndices.begin(), skin.jointNodeIndices.end());
                impl->bind_joint_positions.resize(skin.jointNodeIndices.size(), {0.0f, 0.0f, 0.0f});
                for (size_t ji = 0; ji < skin.jointNodeIndices.size(); ++ji) {
                    const int ni = skin.jointNodeIndices[ji];
                    if (ni >= 0 && static_cast<size_t>(ni) < asset.nodes.size()) {
                        const auto& nd = asset.nodes[static_cast<size_t>(ni)];
                        impl->bind_joint_positions[ji] = {
                            nd.worldMatrix.m[12],
                            nd.worldMatrix.m[13] - g_off,
                            nd.worldMatrix.m[14]
                        };
                        bool has_joint_child = false;
                        for (int ch : nd.children) {
                            if (joint_node_set.count(ch) != 0u) {
                                has_joint_child = true;
                                break;
                            }
                        }
                        if (!has_joint_child && ji > 0u) {
                            impl->extremity_joint_indices.push_back(static_cast<uint32_t>(ji));
                        }
                    }
                }
                if (impl->extremity_joint_indices.empty() && skin_bone_cnt > 1u) {
                    impl->extremity_joint_indices.push_back(skin_bone_cnt - 1u);
                }
                if (impl->extremity_joint_indices.size() > 4u) {
                    // Deterministically keep up to 4 most spatially spread extremity joints (lowest/highest/left/right)
                    std::sort(impl->extremity_joint_indices.begin(), impl->extremity_joint_indices.end(),
                              [&](uint32_t a, uint32_t b) {
                                  const auto& pa = impl->bind_joint_positions[a];
                                  const auto& pb = impl->bind_joint_positions[b];
                                  if (pa[1] != pb[1]) return pa[1] < pb[1];
                                  if (pa[0] != pb[0]) return pa[0] < pb[0];
                                  return a < b;
                              });
                    std::vector<uint32_t> picked;
                    picked.push_back(impl->extremity_joint_indices.front());
                    picked.push_back(impl->extremity_joint_indices.back());
                    for (uint32_t idx : impl->extremity_joint_indices) {
                        if (picked.size() >= 4u) break;
                        if (std::find(picked.begin(), picked.end(), idx) == picked.end()) {
                            picked.push_back(idx);
                        }
                    }
                    impl->extremity_joint_indices = std::move(picked);
                }

                // Resolve default animation clip index
                int32_t resolved_clip = -1;
                const uint32_t clip_cnt = static_cast<uint32_t>(impl->player.clipCount());
                if (mesh.has_default_clip_index) {
                    if (mesh.default_clip_index < 0 ||
                        static_cast<uint32_t>(mesh.default_clip_index) >= clip_cnt) {
                        return bindFail("SCENE_MANIFEST_INVALID_CLIP",
                                        "default_clip index " + std::to_string(mesh.default_clip_index) +
                                        " out of range for GLB (clips=" + std::to_string(clip_cnt) + "): " +
                                        mesh.resolved_path);
                    }
                    resolved_clip = mesh.default_clip_index;
                } else if (!mesh.default_clip_name.empty()) {
                    for (uint32_t ci = 0u; ci < clip_cnt; ++ci) {
                        if (impl->player.clipName(static_cast<int>(ci)) == mesh.default_clip_name) {
                            resolved_clip = static_cast<int32_t>(ci);
                            break;
                        }
                    }
                    if (resolved_clip < 0) {
                        return bindFail("SCENE_MANIFEST_INVALID_CLIP",
                                        "default_clip '" + mesh.default_clip_name +
                                        "' not found in GLB: " + mesh.resolved_path);
                    }
                } else if (clip_cnt > 0u) {
                    resolved_clip = 0;
                }

                skinned_actor.mesh_id          = mesh.id;
                skinned_actor.bone_count       = skin_bone_cnt;
                skinned_actor.clip_count       = clip_cnt;
                skinned_actor.default_clip_idx = resolved_clip;
                skinned_actor.clip_fps         = mesh.clip_fps;
                skinned_actor.loop             = mesh.loop;
                skinned_actor.has_fixed_phase  = mesh.has_phase;
                skinned_actor.fixed_phase      = mesh.phase;
                skinned_actor.impl             = std::move(impl);
                is_skinned_reg                 = true;
            } else {
                float min_y = 1.0e30f;
                auto append_mesh = [&](int mi, const ae::geo::Mat4& world_m) {
                    if (mi < 0 || static_cast<size_t>(mi) >= asset.meshes.size()) return;
                    const auto& gm = asset.meshes[static_cast<size_t>(mi)];
                    for (const auto& prim : gm.primitives) {
                        const uint32_t base_v = static_cast<uint32_t>(verts.size());
                        const uint32_t mat_id = (mesh.import_embedded_materials &&
                                                 prim.materialIndex >= 0 &&
                                                 static_cast<size_t>(prim.materialIndex) < gltf_mat_to_t1.size())
                            ? gltf_mat_to_t1[static_cast<size_t>(prim.materialIndex)]
                            : default_mat;
                        for (size_t vi = 0; vi < prim.positions.size(); ++vi) {
                            const auto wp = world_m.transformPoint(prim.positions[vi]);
                            const auto wn = (vi < prim.normals.size())
                                ? world_m.transformNormal(prim.normals[vi])
                                : ae::geo::Vec3{0.0f, 1.0f, 0.0f};
                            ae::gfx::ReifyVertex rv{};
                            rv.pos[0]  = wp.x; rv.pos[1]  = wp.y; rv.pos[2]  = wp.z;
                            rv.norm[0] = wn.x; rv.norm[1] = wn.y; rv.norm[2] = wn.z;
                            norm3f(rv.norm, 0.0f, 1.0f, 0.0f);
                            rv.u = (vi < prim.uv0.size()) ? prim.uv0[vi].x : 0.0f;
                            rv.v = (vi < prim.uv0.size()) ? prim.uv0[vi].y : 0.0f;
                            if (vi < prim.tangents.size()) {
                                const auto wt = world_m.transformDir(
                                    {prim.tangents[vi].x, prim.tangents[vi].y, prim.tangents[vi].z});
                                float t3[3] = {wt.x, wt.y, wt.z};
                                norm3f(t3, 1.0f, 0.0f, 0.0f);
                                rv.tangent[0] = t3[0]; rv.tangent[1] = t3[1];
                                rv.tangent[2] = t3[2]; rv.tangent[3] = prim.tangents[vi].w;
                            } else {
                                rv.tangent[0] = 1.0f; rv.tangent[1] = 0.0f;
                                rv.tangent[2] = 0.0f; rv.tangent[3] = 1.0f;
                            }
                            rv.material_index = mat_id;
                            rv.rough_scale    = 1.0f;
                            rv.metal_scale    = 1.0f;
                            rv.ao             = 1.0f;
                            min_y = std::min(min_y, wp.y);
                            verts.push_back(rv);
                        }
                        for (uint32_t ii : prim.indices) idxs.push_back(base_v + ii);
                    }
                };

                if (mesh.mesh_index >= 0) {
                    append_mesh(mesh.mesh_index, ae::geo::Mat4::identity());
                } else if (!asset.drawInstances.empty()) {
                    for (const auto& di : asset.drawInstances) append_mesh(di.meshIndex, di.worldMatrix);
                } else {
                    for (size_t mi = 0; mi < asset.meshes.size(); ++mi) {
                        append_mesh(static_cast<int>(mi), ae::geo::Mat4::identity());
                    }
                }
                if (verts.empty() || idxs.empty()) {
                    return bindFail("SCENE_MANIFEST_ASSET_LOAD_FAILED",
                                    "GLB yielded empty geometry: " + mesh.resolved_path);
                }
                if (mesh.ground_min_y && std::isfinite(min_y)) {
                    for (auto& v : verts) v.pos[1] -= min_y;
                }
                for (const auto& v : verts) {
                    for (int k = 0; k < 3; ++k) {
                        bmin[static_cast<size_t>(k)] = std::min(bmin[static_cast<size_t>(k)], v.pos[k]);
                        bmax[static_cast<size_t>(k)] = std::max(bmax[static_cast<size_t>(k)], v.pos[k]);
                    }
                }
            }
#else
            return bindFail("SCENE_MANIFEST_GEO_UNAVAILABLE",
                            "Binary built without ae_geo glTF/GLB importer; cannot load: " + mesh.resolved_path);
#endif
        }

        uint32_t reg_mesh_id = ae::gfx::T1_INVALID_INDEX;
        if (is_skinned_reg) {
            reg_mesh_id = renderer.register_skinned_mesh_8(
                skin_verts.data(), static_cast<uint32_t>(skin_verts.size()),
                idxs.data(), static_cast<uint32_t>(idxs.size()),
                skin_bone_cnt);
            if (reg_mesh_id != ae::gfx::T1_INVALID_INDEX && !morph_targets.empty()) {
                std::string merr;
                if (!renderer.set_mesh_morph_targets(reg_mesh_id, morph_targets.data(),
                                                     static_cast<uint32_t>(morph_targets.size()), &merr)) {
                    return bindFail("SCENE_MANIFEST_MORPH_FAILED",
                                    "Morph target registration failed for mesh id " + std::to_string(mesh.id) + ": " + merr);
                }
            }
        } else {
            reg_mesh_id = renderer.register_static_mesh(
                verts.data(), static_cast<uint32_t>(verts.size()),
                idxs.data(), static_cast<uint32_t>(idxs.size()));
        }
        if (reg_mesh_id == ae::gfx::T1_INVALID_INDEX) {
            return bindFail("SCENE_MANIFEST_CAPACITY_EXCEEDED",
                            "Vertex/index buffer capacity exceeded registering mesh id " + std::to_string(mesh.id));
        }
        if (reg_mesh_id != mesh.id) {
            return bindFail("SCENE_MANIFEST_ID_MISMATCH",
                            "Registered mesh id " + std::to_string(reg_mesh_id) +
                            " does not match declared mesh id " + std::to_string(mesh.id));
        }
        mbounds.aabb_min   = bmin;
        mbounds.aabb_max   = bmax;
        mbounds.is_skinned = is_skinned_reg;
        mbounds.bone_count = skin_bone_cnt;
        res.mesh_bounds.push_back(mbounds);
        ++res.meshes_registered;
        if (is_skinned_reg) {
            ++res.skinned_meshes_registered;
            res.anim_clips_bound += skinned_actor.clip_count;
            res.skinned_actors.push_back(std::move(skinned_actor));
        }
    }

    // 4. UI textures (slots 0..15)
    for (const auto& ut : manifest.ui_textures) {
        const std::string ext = lowerExtension(ut.resolved_path);
        const char* cname = ut.name.empty() ? "manifest_ui_tex" : ut.name.c_str();
        bool up_ok = false;
        if (ext == ".png") {
            std::vector<uint8_t> rgba;
            uint32_t w = 0u, h = 0u;
            std::string perr;
            if (!decodePngFileToRgba8(ut.resolved_path, rgba, w, h, perr)) {
                return bindFail("SCENE_MANIFEST_ASSET_LOAD_FAILED", perr);
            }
            up_ok = renderer.upload_ui_texture_rgba8(ut.slot, rgba.data(), w, h, cname);
        } else if (ext == ".ktx2") {
#if defined(AE_CLI_HAS_GEO) || defined(AE_HAS_GEO)
            ae::geo::Ktx2LoadResult kr = ae::geo::loadKtx2File(ut.resolved_path);
            if (!kr.ok || kr.texture.levels.empty()) {
                return bindFail("SCENE_MANIFEST_ASSET_LOAD_FAILED",
                                "UI KTX2 load failed (" + ut.resolved_path + "): " + kr.message);
            }
            const auto& m0 = kr.texture.levels[0];
            up_ok = ae::geo::ktx2FormatIsBc7(kr.texture.vkFormat)
                ? renderer.upload_ui_texture_bc7(ut.slot, m0.bytes.data(), m0.bytes.size(), m0.width, m0.height, cname)
                : renderer.upload_ui_texture_rgba8(ut.slot, m0.bytes.data(), m0.width, m0.height, cname);
#else
            return bindFail("SCENE_MANIFEST_GEO_UNAVAILABLE",
                            "Binary built without ae_geo KTX2 loader; cannot load UI texture: " + ut.resolved_path);
#endif
        } else {
            return bindFail("SCENE_MANIFEST_UNSUPPORTED_TEXTURE_FORMAT",
                            "Unsupported UI texture extension (expected .png or .ktx2): " + ut.resolved_path);
        }
        if (!up_ok) {
            return bindFail("SCENE_MANIFEST_ASSET_LOAD_FAILED",
                            "Failed uploading UI texture to slot " + std::to_string(ut.slot) + ": " + ut.resolved_path);
        }
        ++res.ui_textures_uploaded;
    }

    // 5. Font (explicit --font / REIFY_FONT_PATH / manifest.font.path fail-closed;
    //    otherwise deterministic zero-file built-in fallback atlas when UI text is present)
#if defined(AE_CLI_HAS_RUNTIME) || defined(AE_HAS_UI)
    {
        const char* env_font_c = std::getenv("REIFY_FONT_PATH");
        const std::string env_font = (env_font_c && env_font_c[0] != '\0') ? std::string(env_font_c) : std::string{};
        const std::string explicit_font = !font_override_path.empty()
            ? font_override_path
            : (!env_font.empty()
                   ? env_font
                   : (manifest.has_font ? manifest.font.resolved_path : std::string{}));
        const bool need_font = !explicit_font.empty() || manifest.has_font || !ui_texts.empty();
        if (need_font) {
            for (const auto& ut : manifest.ui_textures) {
                if (ut.slot == 0u) {
                    return bindFail("SCENE_MANIFEST_SLOT_CONFLICT",
                                    "UI texture slot 0 collides with font atlas slot");
                }
            }
            std::vector<uint32_t> cps;
            for (uint32_t c = 0x20u; c <= 0x7Eu; ++c) cps.push_back(c);
            for (const auto& s : ui_texts) {
                for (uint32_t cp : ae::ui::utf8_decode_all(s)) cps.push_back(cp);
            }
            std::sort(cps.begin(), cps.end());
            cps.erase(std::unique(cps.begin(), cps.end()), cps.end());

            ae::ui::FontAtlasConfig fcfg{};
            fcfg.atlas_width  = manifest.has_font ? manifest.font.atlas_width  : 1024u;
            fcfg.atlas_height = manifest.has_font ? manifest.font.atlas_height : 1024u;
            fcfg.em_size_px   = manifest.has_font ? manifest.font.em_size_px   : 28.0f;
            fcfg.sdf_px_range = manifest.has_font ? manifest.font.sdf_px_range : 3.0f;
            fcfg.gutter_px    = manifest.has_font ? manifest.font.gutter_px    : 1u;
            fcfg.format       = ae::ui::AtlasFormat::MSDF_RGB8;
            fcfg.auto_expand  = true;

            ae::ui::FontAtlas local_atlas;
            ae::ui::FontAtlas* target_atlas = out_font_atlas ? out_font_atlas : &local_atlas;
            if (!explicit_font.empty()) {
                if (!target_atlas->build_from_ttf_file(explicit_font, cps, fcfg)) {
                    const std::string detail = target_atlas->stats().source_error.empty()
                        ? explicit_font
                        : (explicit_font + " (" + target_atlas->stats().source_error + ")");
                    return bindFail("SCENE_MANIFEST_FONT_LOAD_FAILED",
                                    "Failed loading TTF font file (fail-closed, no fallback): " + detail);
                }
            } else {
                target_atlas->build_fallback_only(cps, fcfg);
            }
            if (!renderer.upload_ui_font_atlas_rgb8(
                    0u, target_atlas->pixels().data(),
                    target_atlas->width(), target_atlas->height(),
                    explicit_font.empty() ? "manifest_builtin_fallback_sdf" : "manifest_font_msdf")) {
                return bindFail("SCENE_MANIFEST_FONT_LOAD_FAILED",
                                "Failed uploading font atlas to UI texture slot 0");
            }
            res.font_loaded        = true;
            res.resolved_font_path = explicit_font;
        }
    }
#else
    if (!font_override_path.empty() || manifest.has_font) {
        return bindFail("SCENE_MANIFEST_FONT_UNAVAILABLE",
                        "Binary built without ae_ui font support; cannot validate declared font");
    }
    (void)ui_texts;
    (void)out_font_atlas;
#endif

    // 6. Atmosphere
    if (manifest.has_atmosphere) {
        res.atmosphere         = toT1Atmosphere(manifest.atmosphere);
        res.atmosphere_applied = true;
    }

    res.ok = true;
    return res;
}

SceneManifestSkinnedPoseSample sampleManifestSkinnedActorPose(
    const SceneManifestSkinnedActor& actor,
    uint64_t tick,
    uint32_t tick_hz,
    const std::string& clip_override,
    bool has_phase_override,
    float phase_override) {

    SceneManifestSkinnedPoseSample out{};
    if (!actor.impl || actor.bone_count == 0u) return out;
    out.bones.assign(actor.bone_count, ae::gfx::T1DualQuat{});

#if defined(AE_CLI_HAS_GEO) || defined(AE_HAS_GEO)
    const auto& impl = *actor.impl;
    out.aabb_min                = impl.bind_aabb_min;
    out.aabb_max                = impl.bind_aabb_max;
    out.extremity_joint_indices = impl.extremity_joint_indices;
    out.joint_positions_local   = impl.bind_joint_positions;

    int clip_idx = actor.default_clip_idx;
    if (!clip_override.empty()) {
        if (actor.clip_count == 0u) {
            out.ok = false;
            out.error_message = "Clip override '" + clip_override + "' requested on mesh id " +
                                std::to_string(actor.mesh_id) + " which has 0 animation clips";
            return out;
        }
        bool matched = false;
        // Check strict numeric clip index first, then exact clip name
        char* endp = nullptr;
        errno = 0;
        const long parsed = std::strtol(clip_override.c_str(), &endp, 10);
        if (errno == 0 && endp && endp != clip_override.c_str() && *endp == '\0' &&
            parsed >= 0 && static_cast<uint64_t>(parsed) < static_cast<uint64_t>(actor.clip_count)) {
            clip_idx = static_cast<int>(parsed);
            matched = true;
        } else {
            for (uint32_t ci = 0u; ci < actor.clip_count; ++ci) {
                if (impl.player.clipName(static_cast<int>(ci)) == clip_override) {
                    clip_idx = static_cast<int>(ci);
                    matched = true;
                    break;
                }
            }
        }
        if (!matched) {
            out.ok = false;
            out.error_message = "Clip override '" + clip_override + "' not found on mesh id " +
                                std::to_string(actor.mesh_id) + " (clip_count=" +
                                std::to_string(actor.clip_count) + ")";
            return out;
        }
    }

    if (clip_idx < 0) {
        // Intentional bind pose when no clip is selected
        out.ok = true;
        out.used_bind_pose = true;
        return out;
    }
    if (static_cast<uint32_t>(clip_idx) >= actor.clip_count) {
        out.ok = false;
        out.error_message = "Clip index " + std::to_string(clip_idx) + " out of range for mesh id " +
                            std::to_string(actor.mesh_id) + " (clip_count=" +
                            std::to_string(actor.clip_count) + ")";
        return out;
    }

    const float dur = impl.player.clipDuration(clip_idx);
    float t_sec = 0.0f;
    float phi   = 0.0f;
    if (has_phase_override || actor.has_fixed_phase) {
        const float raw_phi = has_phase_override ? phase_override : actor.fixed_phase;
        if (!std::isfinite(raw_phi) || raw_phi < 0.0f || raw_phi > 1.0f) {
            out.ok = false;
            out.error_message = "Animation phase must be finite in [0, 1]";
            return out;
        }
        phi = raw_phi;
        t_sec = phi * dur;
    } else {
        const float fps = (actor.clip_fps > 0.0f && std::isfinite(actor.clip_fps))
            ? actor.clip_fps
            : static_cast<float>(tick_hz > 0u ? tick_hz : 60u);
        const float raw_t = static_cast<float>(static_cast<double>(tick) / static_cast<double>(fps));
        t_sec = ae::geo::GltfAnimPlayer::wrapTimeDeterministic(raw_t, dur, actor.loop);
        phi   = (dur > 1e-6f) ? std::clamp(t_sec / dur, 0.0f, 1.0f) : 0.0f;
    }

    const ae::geo::AnimSamplePose pose = impl.player.sample(clip_idx, t_sec, actor.loop);
    if (!pose.valid) {
        out.ok = false;
        out.error_message = "Animation pose sampling failed for mesh id " +
                            std::to_string(actor.mesh_id) + " clip index " + std::to_string(clip_idx);
        return out;
    }

    out.clip_index       = clip_idx;
    out.clip_name        = impl.player.clipName(clip_idx);
    out.sampled_time_sec = pose.sampledTimeSec;
    out.normalized_phase = phi;

    const size_t bn = std::min<size_t>(actor.bone_count, pose.skinMatrices.size());
    for (size_t bi = 0u; bi < bn; ++bi) {
        out.bones[bi] = mat4ToDualQuatDeterministic(pose.skinMatrices[bi], impl.ground_y_offset);
    }

    // Extract animated joint positions in mesh-local space & expand local AABB conservatively
    out.joint_positions_local.resize(impl.joint_node_indices.size(), {0.0f, 0.0f, 0.0f});
    for (size_t ji = 0u; ji < impl.joint_node_indices.size(); ++ji) {
        const int ni = impl.joint_node_indices[ji];
        if (ni >= 0 && static_cast<size_t>(ni) < pose.nodeGlobalMatrices.size()) {
            const auto& gm = pose.nodeGlobalMatrices[static_cast<size_t>(ni)];
            const std::array<float, 3> jp = {
                canonZero(gm.m[12]),
                canonZero(gm.m[13] - impl.ground_y_offset),
                canonZero(gm.m[14])
            };
            out.joint_positions_local[ji] = jp;
            for (int k = 0; k < 3; ++k) {
                out.aabb_min[static_cast<size_t>(k)] = std::min(out.aabb_min[static_cast<size_t>(k)], jp[static_cast<size_t>(k)] - 0.12f);
                out.aabb_max[static_cast<size_t>(k)] = std::max(out.aabb_max[static_cast<size_t>(k)], jp[static_cast<size_t>(k)] + 0.12f);
            }
        }
    }
    out.ok = true;
    return out;
#else
    (void)tick; (void)tick_hz; (void)clip_override; (void)has_phase_override; (void)phase_override;
    out.ok = true;
    return out;
#endif
}

ProbedRigPoseV1 probeRigPoseV1FromSymbol(void* raw_sym) noexcept {
    ProbedRigPoseV1 out{};
    if (!raw_sym) return out;
    out.present = true;
    auto entry_fn = reinterpret_cast<AeRigPoseV1EntryFn>(raw_sym);
    const AeRigPoseV1* api = entry_fn ? entry_fn() : nullptr;
    out.validation_rc = ae_rig_pose_v1_validate(api);
    if (out.validation_rc == AE_RIG_POSE_OK && api) {
        out.valid = true;
        out.api   = api;
    }
    return out;
}

namespace {

inline uint64_t rigHashMix(uint64_t h, uint64_t v) noexcept {
    h ^= v;
    h *= 1099511628211ULL;
    return h;
}

inline uint64_t rigF32Bits(float v) noexcept {
    if (v == 0.0f) v = 0.0f;
    uint32_t u = 0u;
    std::memcpy(&u, &v, sizeof(u));
    return static_cast<uint64_t>(u);
}

template <typename RendererT, typename RecorderT>
RigPoseApplyReport applyUnifiedRigPosesImpl(
    const SceneManifestBindResult& bind_res,
    RendererT& renderer,
    SkinnedMeshSlotPool& slot_pool,
    RecorderT& rec,
    const ProbedRigPoseV1* rig_pose,
    const void* state_buf,
    const void* prev_state_buf,
    double alpha,
    uint64_t tick,
    uint32_t tick_hz,
    const std::string& clip_override,
    bool has_phase_override,
    float phase_override,
    std::vector<SceneManifestSkinnedPoseSample>* out_instance_samples,
    bool force_override_pose) {

    RigPoseApplyReport rep{};
    if (out_instance_samples) out_instance_samples->clear();

    auto& insts = rec.mutable_instances();
    if (out_instance_samples) out_instance_samples->resize(insts.size());

    AeRigFrameDescV1 rigDesc{};
    bool hasRigDesc = false;
    std::vector<uint8_t> scratch;
    if (rig_pose && rig_pose->present) {
        if (!rig_pose->valid || !rig_pose->api || !rig_pose->api->query_frame_rig) {
            rep.ok = false;
            rep.error_message = "Plugin exported ae_rig_pose_v1_entry but validation failed (rc=" +
                                std::to_string(rig_pose->validation_rc) + ")";
            return rep;
        }
        if (state_buf) {
            const uint32_t wantScratch = std::max<uint32_t>(rig_pose->api->scratch_bytes, 65536u);
            scratch.assign(wantScratch, 0u);
            int qrc = rig_pose->api->query_frame_rig(
                state_buf, prev_state_buf ? prev_state_buf : state_buf, alpha,
                &rigDesc, scratch.data(), static_cast<uint32_t>(scratch.size()));
            if (qrc == AE_RIG_POSE_ERR_BUFFER_TOO_SMALL) {
                scratch.assign(std::max<uint32_t>(wantScratch * 4u, 262144u), 0u);
                rigDesc = AeRigFrameDescV1{};
                qrc = rig_pose->api->query_frame_rig(
                    state_buf, prev_state_buf ? prev_state_buf : state_buf, alpha,
                    &rigDesc, scratch.data(), static_cast<uint32_t>(scratch.size()));
            }
            if (qrc != AE_RIG_POSE_OK) {
                rep.ok = false;
                rep.error_message = "ae_rig_pose_v1 query_frame_rig failed (rc=" + std::to_string(qrc) + ")";
                return rep;
            }
            const int vrc = ae_rig_frame_desc_v1_validate(&rigDesc);
            if (vrc != AE_RIG_POSE_OK) {
                rep.ok = false;
                rep.error_message = "ae_rig_pose_v1 frame descriptor validation failed (rc=" + std::to_string(vrc) + ")";
                return rep;
            }
            hasRigDesc = true;
        }
    }

    auto findOverride = [&](size_t instIdx, const AeFrameInstance3DV3& inst) -> const AeRigInstanceOverrideV1* {
        if (!hasRigDesc || rigDesc.override_count == 0u || !rigDesc.overrides) return nullptr;
        // 1. Exact instance_index match
        for (uint32_t oi = 0u; oi < rigDesc.override_count; ++oi) {
            const auto& ov = rigDesc.overrides[oi];
            if (ov.instance_index == static_cast<uint32_t>(instIdx)) {
                if (ov.mesh_id == AE_RIG_POSE_INVALID_INDEX || ov.mesh_id == inst.mesh_id) {
                    return &ov;
                }
            }
        }
        // 2. instance_id match (when instance_id != 0 and instance_index is wildcard)
        if (inst.instance_id != 0u) {
            for (uint32_t oi = 0u; oi < rigDesc.override_count; ++oi) {
                const auto& ov = rigDesc.overrides[oi];
                if (ov.instance_index == AE_RIG_POSE_INVALID_INDEX && ov.object_id == inst.instance_id) {
                    if (ov.mesh_id == AE_RIG_POSE_INVALID_INDEX || ov.mesh_id == inst.mesh_id) {
                        return &ov;
                    }
                }
            }
        }
        return nullptr;
    };

    auto acquireSkinnedSlot = [&](uint32_t base_mesh_id, uint32_t use_idx, std::string& out_err) -> uint32_t {
        auto& slots = slot_pool.slots_by_base_mesh[base_mesh_id];
        if (slots.empty()) slots.push_back(base_mesh_id);
        while (slots.size() <= use_idx) {
            std::string cerr;
            const uint32_t cloned = renderer.clone_skinned_mesh_slot(base_mesh_id, &cerr);
            if (cloned == ae::gfx::T1_INVALID_INDEX) {
                out_err = cerr.empty()
                    ? ("clone_skinned_mesh_slot failed for base mesh_id=" + std::to_string(base_mesh_id))
                    : cerr;
                return ae::gfx::T1_INVALID_INDEX;
            }
            slots.push_back(cloned);
        }
        return slots[use_idx];
    };

    std::unordered_map<uint32_t, uint32_t> baseMeshUseCount;
    uint64_t rhash = 14695981039346656037ULL;

    for (size_t i = 0u; i < insts.size(); ++i) {
        auto& inst = insts[i];
        const uint32_t baseMeshId = inst.mesh_id;
        const SceneManifestSkinnedActor* sa = bind_res.find_skinned_actor(baseMeshId);
        const AeRigInstanceOverrideV1* ov = findOverride(i, inst);

        std::vector<ae::gfx::T1DualQuat> currBones;
        std::vector<ae::gfx::T1DualQuat> prevBones;
        SceneManifestSkinnedPoseSample sampleOut{};
        bool havePose = false;
        bool haveMorph = false;
        const float* morphCurrPtr = nullptr;
        const float* morphPrevPtr = nullptr;
        uint32_t morphCount = 0u;

        if (ov) {
            ++rep.overrides_matched;
            if ((ov->flags & AE_RIG_OVERRIDE_HAS_EXPLICIT_PALETTE) != 0u && !force_override_pose) {
                currBones.resize(ov->bone_count);
                prevBones.resize(ov->bone_count);
                for (uint32_t b = 0u; b < ov->bone_count; ++b) {
                    const auto& csrc = rigDesc.curr_bones[ov->bone_palette_offset + b];
                    for (int k = 0; k < 4; ++k) {
                        currBones[b].real[k] = canonZero(csrc.real[k]);
                        currBones[b].dual[k] = canonZero(csrc.dual[k]);
                    }
                    if ((ov->flags & AE_RIG_OVERRIDE_HAS_PREV_PALETTE) != 0u) {
                        const auto& psrc = rigDesc.prev_bones[ov->prev_bone_palette_offset + b];
                        for (int k = 0; k < 4; ++k) {
                            prevBones[b].real[k] = canonZero(psrc.real[k]);
                            prevBones[b].dual[k] = canonZero(psrc.dual[k]);
                        }
                    } else {
                        prevBones[b] = currBones[b];
                    }
                }
                havePose = true;
            } else if ((ov->flags & AE_RIG_OVERRIDE_HAS_CLIP_PHASE) != 0u && sa && !force_override_pose) {
                const float phi = static_cast<float>(static_cast<double>(ov->phase_q32) / 4294967295.0);
                const std::string clipIdxStr = std::to_string(ov->clip_index);
                sampleOut = sampleManifestSkinnedActorPose(*sa, tick, tick_hz, clipIdxStr, true, phi);
                if (!sampleOut.ok || sampleOut.bones.size() != sa->bone_count) {
                    rep.ok = false;
                    rep.error_message = !sampleOut.error_message.empty()
                        ? sampleOut.error_message
                        : ("Failed sampling rig_pose_v1 clip override for mesh_id=" + std::to_string(baseMeshId));
                    return rep;
                }
                currBones = sampleOut.bones;
                if ((ov->flags & AE_RIG_OVERRIDE_HAS_PREV_PHASE) != 0u) {
                    const float pphi = static_cast<float>(static_cast<double>(ov->prev_phase_q32) / 4294967295.0);
                    auto ps = sampleManifestSkinnedActorPose(*sa, tick, tick_hz, clipIdxStr, true, pphi);
                    prevBones = (ps.ok && ps.bones.size() == sa->bone_count) ? std::move(ps.bones) : currBones;
                } else {
                    prevBones = currBones;
                }
                havePose = true;
            }

            if ((ov->flags & AE_RIG_OVERRIDE_HAS_MORPH_WEIGHTS) != 0u && ov->morph_count > 0u) {
                haveMorph    = true;
                morphCurrPtr = &rigDesc.morph_weights[ov->morph_offset];
                morphPrevPtr = ((ov->flags & AE_RIG_OVERRIDE_HAS_PREV_MORPH) != 0u)
                    ? &rigDesc.prev_morph_weights[ov->prev_morph_offset]
                    : morphCurrPtr;
                morphCount   = ov->morph_count;
            }
        } else if (hasRigDesc && rigDesc.curr_bone_count > 0u && sa && !force_override_pose &&
                   inst.skin_pose_offset != ae::gfx::T1_INVALID_INDEX &&
                   static_cast<uint64_t>(inst.skin_pose_offset) + static_cast<uint64_t>(sa->bone_count) <=
                       static_cast<uint64_t>(rigDesc.curr_bone_count)) {
            // Direct `skin_pose_offset` palette indexing into `rigDesc.curr_bones`
            currBones.resize(sa->bone_count);
            prevBones.resize(sa->bone_count);
            const bool hasPrev = (rigDesc.prev_bone_count >= inst.skin_pose_offset + sa->bone_count);
            for (uint32_t b = 0u; b < sa->bone_count; ++b) {
                const auto& csrc = rigDesc.curr_bones[inst.skin_pose_offset + b];
                for (int k = 0; k < 4; ++k) {
                    currBones[b].real[k] = canonZero(csrc.real[k]);
                    currBones[b].dual[k] = canonZero(csrc.dual[k]);
                }
                if (hasPrev) {
                    const auto& psrc = rigDesc.prev_bones[inst.skin_pose_offset + b];
                    for (int k = 0; k < 4; ++k) {
                        prevBones[b].real[k] = canonZero(psrc.real[k]);
                        prevBones[b].dual[k] = canonZero(psrc.dual[k]);
                    }
                } else {
                    prevBones[b] = currBones[b];
                }
            }
            havePose = true;
        }

        // Manifest clip fallback when no explicit rig override provided a pose for a skinned actor
        if (!havePose && sa) {
            const bool needs_pose = force_override_pose ||
                (inst.skin_pose_offset == ae::gfx::T1_INVALID_INDEX) ||
                (inst.skin_pose_offset + sa->bone_count > rec.curr_bones().size());
            if (needs_pose) {
                sampleOut = sampleManifestSkinnedActorPose(
                    *sa, tick, tick_hz, clip_override, has_phase_override, phase_override);
                if (!sampleOut.ok || sampleOut.bones.size() != sa->bone_count) {
                    rep.ok = false;
                    rep.error_message = !sampleOut.error_message.empty()
                        ? sampleOut.error_message
                        : ("Failed sampling skinned pose for mesh id " + std::to_string(sa->mesh_id));
                    return rep;
                }
                SceneManifestSkinnedPoseSample prevSample = (tick > 0u && !has_phase_override && !sa->has_fixed_phase)
                    ? sampleManifestSkinnedActorPose(*sa, tick - 1u, tick_hz, clip_override, false, 0.0f)
                    : sampleOut;
                if (!prevSample.ok || prevSample.bones.size() != sa->bone_count) {
                    rep.ok = false;
                    rep.error_message = !prevSample.error_message.empty()
                        ? prevSample.error_message
                        : ("Failed sampling previous skinned pose for mesh id " + std::to_string(sa->mesh_id));
                    return rep;
                }
                currBones = sampleOut.bones;
                prevBones = std::move(prevSample.bones);
                havePose  = true;
            }
        }

        if (!havePose && !haveMorph) continue;

        // Allocate an independent skinned mesh slot whenever >1 instance shares `baseMeshId`
        uint32_t slotMeshId = baseMeshId;
        const bool isSkinnedMesh = (sa != nullptr) || havePose;
        if (isSkinnedMesh) {
            const uint32_t useIdx = baseMeshUseCount[baseMeshId]++;
            if (useIdx > 0u) {
                std::string cerr;
                const uint32_t cloned = acquireSkinnedSlot(baseMeshId, useIdx, cerr);
                if (cloned == ae::gfx::T1_INVALID_INDEX) {
                    rep.ok = false;
                    rep.error_message = cerr;
                    return rep;
                }
                slotMeshId   = cloned;
                inst.mesh_id = slotMeshId;
                ++rep.cloned_slots_used;
            }
        }

        rhash = rigHashMix(rhash, inst.instance_id);
        rhash = rigHashMix(rhash, baseMeshId);
        rhash = rigHashMix(rhash, slotMeshId);

        if (havePose) {
            const uint32_t off = rec.push_skin_pose(
                currBones.data(), prevBones.data(), static_cast<uint32_t>(currBones.size()));
            inst.skin_pose_offset = off;
            inst.flags |= (ae::gfx::T1_INST_FLAG_IS_ACTOR | ae::gfx::T1_INST_FLAG_EXACT_SKIN_BOUNDS);
            ++rep.instances_posed;

            rhash = rigHashMix(rhash, static_cast<uint64_t>(currBones.size()));
            for (const auto& dq : currBones) {
                for (int k = 0; k < 4; ++k) {
                    rhash = rigHashMix(rhash, rigF32Bits(dq.real[k]));
                    rhash = rigHashMix(rhash, rigF32Bits(dq.dual[k]));
                }
            }
            rhash = rigHashMix(rhash, static_cast<uint64_t>(prevBones.size()));
            for (const auto& dq : prevBones) {
                for (int k = 0; k < 4; ++k) {
                    rhash = rigHashMix(rhash, rigF32Bits(dq.real[k]));
                    rhash = rigHashMix(rhash, rigF32Bits(dq.dual[k]));
                }
            }
            if (out_instance_samples && sampleOut.ok) {
                (*out_instance_samples)[i] = std::move(sampleOut);
            }
        }

        if (haveMorph && morphCurrPtr && morphCount > 0u) {
            rec.set_skinned_morph_weights(slotMeshId, morphCurrPtr, morphCount, morphPrevPtr);
            ++rep.instances_morphed;
            rhash = rigHashMix(rhash, morphCount);
            for (uint32_t m = 0u; m < morphCount; ++m) {
                rhash = rigHashMix(rhash, rigF32Bits(morphCurrPtr[m]));
            }
            rhash = rigHashMix(rhash, morphPrevPtr ? 1ULL : 0ULL);
            if (morphPrevPtr) {
                for (uint32_t m = 0u; m < morphCount; ++m) {
                    rhash = rigHashMix(rhash, rigF32Bits(morphPrevPtr[m]));
                }
            }
        }
    }

    if (rep.instances_posed > 0u || rep.instances_morphed > 0u) {
        rep.resolved_rig_hash_64 = rhash;
    }
    return rep;
}

} // namespace

#if defined(AE_VERIFY_HAS_VULKAN_T1)
SceneManifestBindResult bindSceneManifestToT1Renderer(
    const SceneManifest& manifest,
    ae::gfx::T1Renderer& renderer,
    const std::string& font_override_path,
    const std::vector<std::string>& ui_texts,
    ae::ui::FontAtlas* out_font_atlas) {
    return bindSceneManifestImpl(manifest, renderer, font_override_path, ui_texts, out_font_atlas);
}

RigPoseApplyReport applyUnifiedRigPosesToVulkanRecorder(
    const SceneManifestBindResult& bind_res,
    ae::gfx::T1Renderer& renderer,
    SkinnedMeshSlotPool& slot_pool,
    ae::gfx::T1FrameRecorder& rec,
    const ProbedRigPoseV1* rig_pose,
    const void* state_buf,
    const void* prev_state_buf,
    double alpha,
    uint64_t tick,
    uint32_t tick_hz,
    const std::string& clip_override,
    bool has_phase_override,
    float phase_override,
    std::vector<SceneManifestSkinnedPoseSample>* out_instance_samples,
    bool force_override_pose) {
    return applyUnifiedRigPosesImpl(
        bind_res, renderer, slot_pool, rec, rig_pose, state_buf, prev_state_buf, alpha,
        tick, tick_hz, clip_override, has_phase_override, phase_override,
        out_instance_samples, force_override_pose);
}

uint32_t applyManifestSkinPosesToRecorder(
    const SceneManifestBindResult& bind_res,
    ae::gfx::T1FrameRecorder& rec,
    uint64_t tick,
    uint32_t tick_hz,
    const std::string& clip_override,
    bool has_phase_override,
    float phase_override,
    std::vector<SceneManifestSkinnedPoseSample>* out_instance_samples,
    bool force_override_pose,
    std::string* out_error) {

    if (out_instance_samples) out_instance_samples->clear();
    if (out_error) out_error->clear();
    if (bind_res.skinned_actors.empty()) return 0u;

    auto& insts = rec.mutable_instances();
    if (out_instance_samples) out_instance_samples->resize(insts.size());

    uint32_t applied = 0u;
    for (size_t i = 0u; i < insts.size(); ++i) {
        auto& inst = insts[i];
        const SceneManifestSkinnedActor* sa = bind_res.find_skinned_actor(inst.mesh_id);
        if (!sa) continue;

        const bool needs_pose = force_override_pose ||
            (inst.skin_pose_offset == ae::gfx::T1_INVALID_INDEX) ||
            (inst.skin_pose_offset + sa->bone_count > rec.curr_bones().size());
        if (!needs_pose) continue;

        SceneManifestSkinnedPoseSample curr_sample = sampleManifestSkinnedActorPose(
            *sa, tick, tick_hz, clip_override, has_phase_override, phase_override);
        if (!curr_sample.ok || curr_sample.bones.size() != sa->bone_count) {
            const std::string msg = !curr_sample.error_message.empty()
                ? curr_sample.error_message
                : ("Failed sampling skinned pose for mesh id " + std::to_string(sa->mesh_id));
            if (out_error) {
                *out_error = msg;
                return applied;
            }
            throw std::runtime_error(msg);
        }
        SceneManifestSkinnedPoseSample prev_sample = (tick > 0u && !has_phase_override && !sa->has_fixed_phase)
            ? sampleManifestSkinnedActorPose(*sa, tick - 1u, tick_hz, clip_override, false, 0.0f)
            : curr_sample;
        if (!prev_sample.ok || prev_sample.bones.size() != sa->bone_count) {
            const std::string msg = !prev_sample.error_message.empty()
                ? prev_sample.error_message
                : ("Failed sampling previous skinned pose for mesh id " + std::to_string(sa->mesh_id));
            if (out_error) {
                *out_error = msg;
                return applied;
            }
            throw std::runtime_error(msg);
        }

        const uint32_t off = rec.push_skin_pose(
            curr_sample.bones.data(),
            prev_sample.bones.data(),
            sa->bone_count);
        inst.skin_pose_offset = off;
        inst.flags |= (ae::gfx::T1_INST_FLAG_IS_ACTOR | ae::gfx::T1_INST_FLAG_EXACT_SKIN_BOUNDS);
        ++applied;
        if (out_instance_samples) (*out_instance_samples)[i] = std::move(curr_sample);
    }
    return applied;
}

uint32_t applyManifestUiCausalToRecorder(
    const SceneManifest& manifest,
    ae::gfx::T1FrameRecorder& rec) {
    uint32_t n = 0u;
    for (const auto& uc : manifest.ui_causal) {
        if (uc.ui_cmd_index != kSceneManifestInvalidId) {
            rec.bind_ui_cmd_causal_slot(uc.ui_cmd_index, uc.entity_id, uc.cause_event_id, uc.cause_tick);
            ++n;
        } else if (uc.elem_id != kSceneManifestInvalidId) {
            rec.bind_ui_elem_causal(uc.elem_id, uc.entity_id, uc.cause_event_id, uc.cause_tick);
            ++n;
        }
    }
    return n;
}
#endif

#if defined(AE_VERIFY_HAS_METAL_T1)
bool validateMetalRequestedTier(
    const std::string& tier_str,
    ae::gfx::QualityTier& out_tier,
    std::string& out_error) {
    if (tier_str == "T1") {
        out_tier = ae::gfx::QualityTier::T1;
        out_error.clear();
        return true;
    }
    if (tier_str == "T2" || tier_str == "T3") {
        out_tier = (tier_str == "T2") ? ae::gfx::QualityTier::T2 : ae::gfx::QualityTier::T3;
        out_error = "UNSUPPORTED_TIER_ON_BACKEND: Metal backend supports T1 only (requested " + tier_str + ")";
        return false;
    }
    out_tier = ae::gfx::QualityTier::T1;
    out_error = "INVALID_TIER: expected T1|T2|T3, got '" + tier_str + "'";
    return false;
}

uint32_t applyManifestUiCausalToMetalRecorder(
    const SceneManifest& manifest,
    ae::gfx::T1MetalFrameRecorder& rec) {
    uint32_t n = 0u;
    for (const auto& uc : manifest.ui_causal) {
        if (uc.ui_cmd_index != kSceneManifestInvalidId) {
            rec.bind_ui_cmd_causal_slot(uc.ui_cmd_index, uc.entity_id, uc.cause_event_id, uc.cause_tick);
            ++n;
        } else if (uc.elem_id != kSceneManifestInvalidId) {
            rec.bind_ui_elem_causal(uc.elem_id, uc.entity_id, uc.cause_event_id, uc.cause_tick);
            ++n;
        }
    }
    return n;
}

Json buildMetalInspectPixelJson(
    const ae::gfx::InspectCapture& capture,
    int64_t rx,
    int64_t ry,
    bool* out_oob) {
    const int64_t outW = static_cast<int64_t>(capture.output_width);
    const int64_t outH = static_cast<int64_t>(capture.output_height);
    if (rx < 0 || ry < 0 || rx >= outW || ry >= outH) {
        if (out_oob) *out_oob = true;
        Json pj = Json::object();
        pj["protocol"]        = "reify.inspect_pixel/1";
        pj["valid"]           = false;
        pj["error_code"]      = "INSPECT_PIXEL_OUT_OF_BOUNDS";
        pj["requested_pixel"] = Json(Json::Array{rx, ry});
        pj["frame_dims"]      = Json(Json::Array{outW, outH});
        pj["clamped"]         = false;
        return pj;
    }
    if (out_oob) *out_oob = false;
    ae::gfx::CausalReverseQuery rq(capture);
    const auto qres = rq.inspect_pixel(static_cast<uint32_t>(rx), static_cast<uint32_t>(ry));
    return Json::parse(qres.to_json(false));
}

SceneManifestBindResult bindSceneManifestToT1MetalRenderer(
    const SceneManifest& manifest,
    ae::gfx::T1MetalRenderer& renderer,
    const std::string& font_override_path,
    const std::vector<std::string>& ui_texts,
    ae::ui::FontAtlas* out_font_atlas) {
    return bindSceneManifestImpl(manifest, renderer, font_override_path, ui_texts, out_font_atlas);
}

RigPoseApplyReport applyUnifiedRigPosesToMetalRecorder(
    const SceneManifestBindResult& bind_res,
    ae::gfx::T1MetalRenderer& renderer,
    SkinnedMeshSlotPool& slot_pool,
    ae::gfx::T1MetalFrameRecorder& rec,
    const ProbedRigPoseV1* rig_pose,
    const void* state_buf,
    const void* prev_state_buf,
    double alpha,
    uint64_t tick,
    uint32_t tick_hz,
    const std::string& clip_override,
    bool has_phase_override,
    float phase_override,
    std::vector<SceneManifestSkinnedPoseSample>* out_instance_samples,
    bool force_override_pose) {
    return applyUnifiedRigPosesImpl(
        bind_res, renderer, slot_pool, rec, rig_pose, state_buf, prev_state_buf, alpha,
        tick, tick_hz, clip_override, has_phase_override, phase_override,
        out_instance_samples, force_override_pose);
}
#endif

Json submissionLedgerToJson(const ae::gfx::SubmissionLedger& l) {
    Json j = Json::object();
    j["submitted_3d"]                 = static_cast<int64_t>(l.submitted_3d);
    j["accepted_3d"]                  = static_cast<int64_t>(l.accepted_3d);
    j["dropped_instance_cap"]         = static_cast<int64_t>(l.dropped_instance_cap);
    j["dropped_invalid_mesh"]         = static_cast<int64_t>(l.dropped_invalid_mesh);
    j["dropped_invalid_material"]     = static_cast<int64_t>(l.dropped_invalid_material);
    j["dropped_non_finite_transform"] = static_cast<int64_t>(l.dropped_non_finite_transform);
    j["dropped_meshlet_cap"]          = static_cast<int64_t>(l.dropped_meshlet_cap);
    j["dropped_skin_oob"]             = static_cast<int64_t>(l.dropped_skin_oob);
    j["dropped_material_tex_oob"]     = static_cast<int64_t>(l.dropped_material_tex_oob);
    j["submitted_2d"]                 = static_cast<int64_t>(l.submitted_2d);
    j["accepted_2d"]                  = static_cast<int64_t>(l.accepted_2d);
    j["dropped_ui_cap"]               = static_cast<int64_t>(l.dropped_ui_cap);
    j["dropped_ui_tex_oob"]           = static_cast<int64_t>(l.dropped_ui_tex_oob);
    j["submitted_lights"]             = static_cast<int64_t>(l.submitted_lights);
    j["dropped_light_cap"]            = static_cast<int64_t>(l.dropped_light_cap);
    j["total_dropped"]                = static_cast<int64_t>(l.total_dropped());
    j["has_drops"]                    = l.has_drops();
    if (l.first_error.reason != ae::gfx::SubmissionDropReason::None) {
        Json fe = Json::object();
        fe["reason"]            = std::string(ae::gfx::submission_drop_reason_name(l.first_error.reason));
        fe["submission_index"]  = static_cast<int64_t>(l.first_error.submission_index);
        fe["object_or_elem_id"] = static_cast<int64_t>(l.first_error.object_or_elem_id);
        fe["offending_id"]      = static_cast<int64_t>(l.first_error.offending_id);
        fe["limit_or_size"]     = static_cast<int64_t>(l.first_error.limit_or_size);
        j["first_error"]        = std::move(fe);
    } else {
        j["first_error"] = nullptr;
    }
    return j;
}

} // namespace ae::verify
#endif
