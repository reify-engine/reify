// engine/modules/verify/src/verify/scene_manifest.cpp — Strict `reify.scene_manifest/1` parser, validator & PNG loader.

#include "ae/verify/scene_manifest.hpp"
#include "ae/fd_io.hpp"
#include "ae/sha256.hpp"

#include <png.h>

#include <algorithm>
#include <cmath>
#include <csetjmp>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <limits>
#include <set>
#include <sstream>

namespace ae::verify {
namespace fs = std::filesystem;

namespace {

SceneManifestLoadResult fail(const std::string& code, const std::string& field, const std::string& msg) {
    SceneManifestLoadResult r{};
    r.ok            = false;
    r.error_code    = code;
    r.error_field   = field;
    r.error_message = msg;
    return r;
}

bool checkAllowedKeys(const Json& obj, const std::set<std::string>& allowed,
                      const std::string& prefix, std::string& bad_key) {
    if (!obj.isObject()) return false;
    for (const auto& [k, _] : obj.asObject()) {
        if (allowed.count(k) == 0u) {
            bad_key = prefix.empty() ? k : (prefix + "." + k);
            return false;
        }
    }
    return true;
}

bool readFloatField(const Json& obj, const std::string& key, float& out,
                    const std::string& ctx, std::string& err) {
    if (!obj.has(key)) return true;
    const Json& v = obj.at(key);
    if (!v.isNumber()) {
        err = ctx + "." + key + " must be a finite number";
        return false;
    }
    const double d = v.asDouble();
    const float f = static_cast<float>(d);
    if (!std::isfinite(d) || !std::isfinite(f)) {
        err = ctx + "." + key + " must be a finite float32 value";
        return false;
    }
    out = f;
    return true;
}

template <size_t N>
bool readFloatArrayField(const Json& obj, const std::string& key, std::array<float, N>& out,
                         const std::string& ctx, std::string& err) {
    if (!obj.has(key)) return true;
    const Json& v = obj.at(key);
    if (!v.isArray() || v.asArray().size() != N) {
        err = ctx + "." + key + " must be an array of " + std::to_string(N) + " numbers";
        return false;
    }
    for (size_t i = 0; i < N; ++i) {
        const Json& el = v.asArray()[i];
        if (!el.isNumber()) {
            err = ctx + "." + key + "[" + std::to_string(i) + "] must be a finite number";
            return false;
        }
        const double d = el.asDouble();
        const float f = static_cast<float>(d);
        if (!std::isfinite(d) || !std::isfinite(f)) {
            err = ctx + "." + key + "[" + std::to_string(i) + "] must be a finite float32 value";
            return false;
        }
        out[i] = f;
    }
    return true;
}

bool readCheckedU32(const Json& v, uint32_t lo, uint32_t hi, uint32_t& out) {
    if (!v.isInt()) return false;
    if (v.isUInt()) {
        const uint64_t u = v.asU64();
        if (u < lo || u > hi) return false;
        out = static_cast<uint32_t>(u);
        return true;
    }
    const int64_t iv = v.asInt();
    if (iv < static_cast<int64_t>(lo) || iv > static_cast<int64_t>(hi)) return false;
    out = static_cast<uint32_t>(iv);
    return true;
}

bool readCheckedI32(const Json& v, int32_t lo, int32_t hi, int32_t& out) {
    if (!v.isInt() || v.isUInt()) return false;
    const int64_t iv = v.asInt();
    if (iv < static_cast<int64_t>(lo) || iv > static_cast<int64_t>(hi)) return false;
    out = static_cast<int32_t>(iv);
    return true;
}

bool readCheckedU64(const Json& v, uint64_t& out) {
    if (!v.isInt()) return false;
    if (v.isUInt()) {
        out = v.asU64();
        return true;
    }
    const int64_t iv = v.asInt();
    if (iv < 0) return false;
    out = static_cast<uint64_t>(iv);
    return true;
}

bool readBoolField(const Json& obj, const std::string& key, bool& out,
                   const std::string& ctx, std::string& err) {
    if (!obj.has(key)) return true;
    const Json& v = obj.at(key);
    if (!v.isBool()) {
        err = ctx + "." + key + " must be a boolean";
        return false;
    }
    out = v.asBool();
    return true;
}

bool readOptionalTexRef(const Json& obj, const std::string& key, uint32_t& out,
                        const std::string& ctx, std::string& err) {
    if (!obj.has(key)) return true;
    const Json& v = obj.at(key);
    if (v.isNull()) {
        out = kSceneManifestInvalidId;
        return true;
    }
    if (!v.isInt()) {
        err = ctx + "." + key + " must be an integer or null";
        return false;
    }
    const int64_t iv = v.asInt();
    if (iv < 0 || iv >= static_cast<int64_t>(kSceneManifestMaxTex)) {
        err = ctx + "." + key + " must be in [0, " + std::to_string(kSceneManifestMaxTex - 1u) + "]";
        return false;
    }
    out = static_cast<uint32_t>(iv);
    return true;
}

std::string resolvePath(const std::string& base_dir, const std::string& raw_path) {
    if (raw_path.empty()) return "";
    fs::path p(raw_path);
    if (p.is_relative() && !base_dir.empty()) {
        p = fs::path(base_dir) / p;
    }
    return p.lexically_normal().string();
}

} // namespace

SceneManifestLoadResult parseSceneManifestJson(const Json& root,
                                               const std::string& base_dir,
                                               const std::string& manifest_path,
                                               const std::string& manifest_sha256) {
    if (!root.isObject()) {
        return fail("SCENE_MANIFEST_INVALID", "$", "Manifest root must be a JSON object");
    }

    static const std::set<std::string> kRootAllowed = {
        "schema", "textures", "materials", "meshes", "ui_textures", "ui_causal", "font", "atmosphere"
    };
    std::string bad_key;
    if (!checkAllowedKeys(root, kRootAllowed, "", bad_key)) {
        return fail("SCENE_MANIFEST_INVALID", bad_key,
                    "Unknown top-level property (additionalProperties=false): " + bad_key);
    }

    if (!root.has("schema") || !root.at("schema").isString() ||
        root.at("schema").asString() != kSceneManifestSchemaId) {
        return fail("SCENE_MANIFEST_INVALID", "schema",
                    std::string("schema must equal \"") + kSceneManifestSchemaId + "\"");
    }
    if (!root.has("meshes") || !root.at("meshes").isArray()) {
        return fail("SCENE_MANIFEST_INVALID", "meshes", "Required field 'meshes' must be an array");
    }

    SceneManifest m{};
    m.schema          = kSceneManifestSchemaId;
    m.manifest_path   = manifest_path;
    m.base_dir        = base_dir;
    m.manifest_sha256 = manifest_sha256;

    // 1. textures (optional, contiguous unique IDs 0..T-1, max 4096)
    if (root.has("textures")) {
        const Json& arr = root.at("textures");
        if (!arr.isArray()) {
            return fail("SCENE_MANIFEST_INVALID", "textures", "'textures' must be an array");
        }
        if (arr.asArray().size() > kSceneManifestMaxTex) {
            return fail("SCENE_MANIFEST_INVALID", "textures",
                        "textures count exceeds max bindless limit (" + std::to_string(kSceneManifestMaxTex) + ")");
        }
        static const std::set<std::string> kTexAllowed = {"id", "name", "path", "srgb"};
        std::set<uint32_t> seen_ids;
        for (size_t i = 0; i < arr.asArray().size(); ++i) {
            const std::string ctx = "textures[" + std::to_string(i) + "]";
            const Json& it = arr.asArray()[i];
            if (!it.isObject()) return fail("SCENE_MANIFEST_INVALID", ctx, ctx + " must be an object");
            if (!checkAllowedKeys(it, kTexAllowed, ctx, bad_key)) {
                return fail("SCENE_MANIFEST_INVALID", bad_key, "Unknown property: " + bad_key);
            }
            if (!it.has("id") || !it.at("id").isInt()) {
                return fail("SCENE_MANIFEST_INVALID", ctx + ".id", "Missing integer 'id'");
            }
            const int64_t tid = it.at("id").asInt();
            if (tid < 0 || tid >= static_cast<int64_t>(kSceneManifestMaxTex)) {
                return fail("SCENE_MANIFEST_INVALID", ctx + ".id",
                            "Texture id out of range [0, " + std::to_string(kSceneManifestMaxTex - 1u) + "]");
            }
            if (!seen_ids.insert(static_cast<uint32_t>(tid)).second) {
                return fail("SCENE_MANIFEST_INVALID", ctx + ".id", "Duplicate texture id: " + std::to_string(tid));
            }
            if (!it.has("path") || !it.at("path").isString() || it.at("path").asString().empty()) {
                return fail("SCENE_MANIFEST_INVALID", ctx + ".path", "Missing non-empty string 'path'");
            }
            SceneManifestTexture t{};
            t.id            = static_cast<uint32_t>(tid);
            t.path          = it.at("path").asString();
            t.resolved_path = resolvePath(base_dir, t.path);
            if (it.has("name")) {
                if (!it.at("name").isString()) return fail("SCENE_MANIFEST_INVALID", ctx + ".name", "'name' must be string");
                t.name = it.at("name").asString();
            }
            std::string berr;
            if (!readBoolField(it, "srgb", t.srgb, ctx, berr)) {
                return fail("SCENE_MANIFEST_INVALID", ctx + ".srgb", berr);
            }
            m.textures.push_back(std::move(t));
        }
        std::sort(m.textures.begin(), m.textures.end(),
                  [](const SceneManifestTexture& a, const SceneManifestTexture& b) { return a.id < b.id; });
        for (size_t i = 0; i < m.textures.size(); ++i) {
            if (m.textures[i].id != static_cast<uint32_t>(i)) {
                return fail("SCENE_MANIFEST_INVALID", "textures",
                            "Texture IDs must be contiguous 0..N-1 (missing id " + std::to_string(i) + ")");
            }
        }
    }

    // 2. materials (optional, contiguous unique IDs 0..M-1, max 512)
    if (root.has("materials")) {
        const Json& arr = root.at("materials");
        if (!arr.isArray()) {
            return fail("SCENE_MANIFEST_INVALID", "materials", "'materials' must be an array");
        }
        if (arr.asArray().size() > kSceneManifestMaxMat) {
            return fail("SCENE_MANIFEST_INVALID", "materials", "materials count exceeds max limit (512)");
        }
        static const std::set<std::string> kMatAllowed = {
            "id", "name", "base_color_factor", "emissive_factor", "alpha_cutoff",
            "metallic", "roughness", "normal_scale", "occlusion_strength",
            "albedo_texture", "normal_texture", "orm_texture", "emissive_texture",
            "double_sided", "alpha_mask", "micro_detail", "translucent", "water",
            "detail_scale", "detail_strength", "clearcoat"
        };
        std::set<uint32_t> seen_ids;
        for (size_t i = 0; i < arr.asArray().size(); ++i) {
            const std::string ctx = "materials[" + std::to_string(i) + "]";
            const Json& it = arr.asArray()[i];
            if (!it.isObject()) return fail("SCENE_MANIFEST_INVALID", ctx, ctx + " must be an object");
            if (!checkAllowedKeys(it, kMatAllowed, ctx, bad_key)) {
                return fail("SCENE_MANIFEST_INVALID", bad_key, "Unknown property: " + bad_key);
            }
            if (!it.has("id") || !it.at("id").isInt()) {
                return fail("SCENE_MANIFEST_INVALID", ctx + ".id", "Missing integer 'id'");
            }
            const int64_t mid = it.at("id").asInt();
            if (mid < 0 || mid >= static_cast<int64_t>(kSceneManifestMaxMat)) {
                return fail("SCENE_MANIFEST_INVALID", ctx + ".id", "Material id out of range [0, 511]");
            }
            if (!seen_ids.insert(static_cast<uint32_t>(mid)).second) {
                return fail("SCENE_MANIFEST_INVALID", ctx + ".id", "Duplicate material id: " + std::to_string(mid));
            }
            SceneManifestMaterial mat{};
            mat.id = static_cast<uint32_t>(mid);
            if (it.has("name")) {
                if (!it.at("name").isString()) return fail("SCENE_MANIFEST_INVALID", ctx + ".name", "'name' must be string");
                mat.name = it.at("name").asString();
            }
            std::string err;
            if (!readFloatArrayField<4>(it, "base_color_factor", mat.base_color_factor, ctx, err) ||
                !readFloatArrayField<3>(it, "emissive_factor", mat.emissive_factor, ctx, err) ||
                !readFloatField(it, "alpha_cutoff", mat.alpha_cutoff, ctx, err) ||
                !readFloatField(it, "metallic", mat.metallic, ctx, err) ||
                !readFloatField(it, "roughness", mat.roughness, ctx, err) ||
                !readFloatField(it, "normal_scale", mat.normal_scale, ctx, err) ||
                !readFloatField(it, "occlusion_strength", mat.occlusion_strength, ctx, err) ||
                !readOptionalTexRef(it, "albedo_texture", mat.albedo_texture, ctx, err) ||
                !readOptionalTexRef(it, "normal_texture", mat.normal_texture, ctx, err) ||
                !readOptionalTexRef(it, "orm_texture", mat.orm_texture, ctx, err) ||
                !readOptionalTexRef(it, "emissive_texture", mat.emissive_texture, ctx, err) ||
                !readBoolField(it, "double_sided", mat.double_sided, ctx, err) ||
                !readBoolField(it, "alpha_mask", mat.alpha_mask, ctx, err) ||
                !readBoolField(it, "micro_detail", mat.micro_detail, ctx, err) ||
                !readBoolField(it, "translucent", mat.translucent, ctx, err) ||
                !readBoolField(it, "water", mat.water, ctx, err) ||
                !readFloatField(it, "detail_scale", mat.detail_scale, ctx, err) ||
                !readFloatField(it, "detail_strength", mat.detail_strength, ctx, err) ||
                !readFloatField(it, "clearcoat", mat.clearcoat, ctx, err)) {
                return fail("SCENE_MANIFEST_INVALID", ctx, err);
            }
            if (mat.metallic < 0.0f || mat.metallic > 1.0f) {
                return fail("SCENE_MANIFEST_INVALID", ctx + ".metallic", "metallic must be in [0, 1]");
            }
            if (mat.roughness < 0.0f || mat.roughness > 1.0f) {
                return fail("SCENE_MANIFEST_INVALID", ctx + ".roughness", "roughness must be in [0, 1]");
            }
            const uint32_t tex_refs[4] = {mat.albedo_texture, mat.normal_texture, mat.orm_texture, mat.emissive_texture};
            for (uint32_t tr : tex_refs) {
                if (tr != kSceneManifestInvalidId && tr >= m.textures.size()) {
                    return fail("SCENE_MANIFEST_INVALID", ctx,
                                "Material references undeclared texture id " + std::to_string(tr) +
                                " (declared textures: " + std::to_string(m.textures.size()) + ")");
                }
            }
            m.materials.push_back(std::move(mat));
        }
        std::sort(m.materials.begin(), m.materials.end(),
                  [](const SceneManifestMaterial& a, const SceneManifestMaterial& b) { return a.id < b.id; });
        if (!m.materials.empty()) {
            const uint32_t base_id = m.materials[0].id;
            if (base_id != 0u && base_id != 1u) {
                return fail("SCENE_MANIFEST_INVALID", "materials",
                            "Material IDs must start at 0 (override default slot 0) or 1 (keep default slot 0)");
            }
            for (size_t i = 0; i < m.materials.size(); ++i) {
                const uint32_t expected = base_id + static_cast<uint32_t>(i);
                if (m.materials[i].id != expected) {
                    return fail("SCENE_MANIFEST_INVALID", "materials",
                                "Material IDs must be contiguous starting at " + std::to_string(base_id) +
                                " (missing id " + std::to_string(expected) + ")");
                }
            }
        }
    }

    // T1Renderer::init() always seeds built-in default neutral material at slot 0.
    const uint32_t declared_mat_count = m.materials.empty()
        ? 1u
        : (m.materials.back().id + 1u);

    // 3. meshes (required, contiguous unique IDs 0..K-1)
    {
        const Json& arr = root.at("meshes");
        static const std::set<std::string> kGlbMeshAllowed = {
            "id", "name", "source", "path", "mesh_index", "import_embedded_materials",
            "ground_min_y", "unit_scale", "skinned", "skin_index", "default_clip",
            "clip_fps", "loop", "phase", "default_material_id"
        };
        static const std::set<std::string> kProcMeshAllowed = {
            "id", "name", "source", "preset", "size", "uv_scale", "default_material_id"
        };
        std::set<uint32_t> seen_ids;
        for (size_t i = 0; i < arr.asArray().size(); ++i) {
            const std::string ctx = "meshes[" + std::to_string(i) + "]";
            const Json& it = arr.asArray()[i];
            if (!it.isObject()) return fail("SCENE_MANIFEST_INVALID", ctx, ctx + " must be an object");
            if (!it.has("source") || !it.at("source").isString()) {
                return fail("SCENE_MANIFEST_INVALID", ctx + ".source", "Missing string 'source' ('glb'|'procedural')");
            }
            const std::string src = it.at("source").asString();
            if (src == "glb") {
                if (!checkAllowedKeys(it, kGlbMeshAllowed, ctx, bad_key)) {
                    return fail("SCENE_MANIFEST_INVALID", bad_key,
                                "Property not applicable for source='glb': " + bad_key);
                }
            } else if (src == "procedural") {
                if (!checkAllowedKeys(it, kProcMeshAllowed, ctx, bad_key)) {
                    return fail("SCENE_MANIFEST_INVALID", bad_key,
                                "Property not applicable for source='procedural': " + bad_key);
                }
            } else {
                return fail("SCENE_MANIFEST_INVALID", ctx + ".source",
                            "Unsupported mesh source (expected glb|procedural): " + src);
            }
            uint32_t mid = 0u;
            if (!it.has("id") || !readCheckedU32(it.at("id"), 0u, std::numeric_limits<uint32_t>::max(), mid)) {
                return fail("SCENE_MANIFEST_INVALID", ctx + ".id",
                            "Missing uint32 'id' in [0, 4294967295]");
            }
            if (!seen_ids.insert(mid).second) {
                return fail("SCENE_MANIFEST_INVALID", ctx + ".id", "Duplicate mesh id: " + std::to_string(mid));
            }

            SceneManifestMesh me{};
            me.id = mid;
            if (it.has("name")) {
                if (!it.at("name").isString()) return fail("SCENE_MANIFEST_INVALID", ctx + ".name", "'name' must be string");
                me.name = it.at("name").asString();
            }

            std::string err;
            if (it.has("default_material_id")) {
                const Json& dm = it.at("default_material_id");
                if (!dm.isNull()) {
                    uint32_t dmid = 0u;
                    if (!readCheckedU32(dm, 0u, kSceneManifestMaxMat - 1u, dmid)) {
                        return fail("SCENE_MANIFEST_INVALID", ctx + ".default_material_id",
                                    "default_material_id must be integer in [0, 511] or null");
                    }
                    me.default_material_id = dmid;
                }
            }

            if (src == "glb") {
                me.source = SceneManifestMeshSource::Glb;
                if (!it.has("path") || !it.at("path").isString() || it.at("path").asString().empty()) {
                    return fail("SCENE_MANIFEST_INVALID", ctx + ".path", "GLB mesh requires non-empty 'path'");
                }
                me.path          = it.at("path").asString();
                me.resolved_path = resolvePath(base_dir, me.path);
                if (it.has("mesh_index")) {
                    int32_t m_idx = -1;
                    if (!readCheckedI32(it.at("mesh_index"), -1, std::numeric_limits<int32_t>::max(), m_idx)) {
                        return fail("SCENE_MANIFEST_INVALID", ctx + ".mesh_index",
                                    "mesh_index must be int32 in [-1, 2147483647]");
                    }
                    me.mesh_index = m_idx;
                }
                if (!readBoolField(it, "import_embedded_materials", me.import_embedded_materials, ctx, err) ||
                    !readBoolField(it, "ground_min_y", me.ground_min_y, ctx, err) ||
                    !readFloatField(it, "unit_scale", me.unit_scale, ctx, err) ||
                    !readBoolField(it, "skinned", me.skinned, ctx, err) ||
                    !readFloatField(it, "clip_fps", me.clip_fps, ctx, err) ||
                    !readBoolField(it, "loop", me.loop, ctx, err)) {
                    return fail("SCENE_MANIFEST_INVALID", ctx, err);
                }
                if (me.unit_scale <= 0.0f) {
                    return fail("SCENE_MANIFEST_INVALID", ctx + ".unit_scale", "unit_scale must be > 0");
                }
                if (me.clip_fps <= 0.0f) {
                    return fail("SCENE_MANIFEST_INVALID", ctx + ".clip_fps", "clip_fps must be > 0");
                }
                if (it.has("skin_index")) {
                    uint32_t s_idx = 0u;
                    if (!readCheckedU32(it.at("skin_index"), 0u, std::numeric_limits<uint32_t>::max(), s_idx)) {
                        return fail("SCENE_MANIFEST_INVALID", ctx + ".skin_index",
                                    "skin_index must be uint32 in [0, 4294967295]");
                    }
                    me.skin_index = s_idx;
                }
                if (it.has("default_clip")) {
                    const Json& dc = it.at("default_clip");
                    if (dc.isInt()) {
                        int32_t c_idx = -1;
                        if (!readCheckedI32(dc, 0, std::numeric_limits<int32_t>::max(), c_idx)) {
                            return fail("SCENE_MANIFEST_INVALID", ctx + ".default_clip",
                                        "default_clip integer index must be in [0, 2147483647]");
                        }
                        me.has_default_clip_index = true;
                        me.default_clip_index     = c_idx;
                    } else if (dc.isString()) {
                        me.default_clip_name = dc.asString();
                    } else if (!dc.isNull()) {
                        return fail("SCENE_MANIFEST_INVALID", ctx + ".default_clip",
                                    "default_clip must be string, non-negative integer, or null");
                    }
                }
                if (it.has("phase")) {
                    const Json& ph = it.at("phase");
                    if (!ph.isNull()) {
                        if (!ph.isNumber()) {
                            return fail("SCENE_MANIFEST_INVALID", ctx + ".phase",
                                        "phase must be a finite number in [0, 1] or null");
                        }
                        const double pd = ph.asDouble();
                        const float pv = static_cast<float>(pd);
                        if (!std::isfinite(pd) || !std::isfinite(pv) || pv < 0.0f || pv > 1.0f) {
                            return fail("SCENE_MANIFEST_INVALID", ctx + ".phase",
                                        "phase must be finite in [0, 1]");
                        }
                        me.has_phase = true;
                        me.phase     = pv;
                    }
                }
                if (!me.import_embedded_materials) {
                    if (me.default_material_id == kSceneManifestInvalidId) me.default_material_id = 0u;
                    if (me.default_material_id >= declared_mat_count) {
                        return fail("SCENE_MANIFEST_INVALID", ctx + ".default_material_id",
                                    "GLB mesh with import_embedded_materials=false requires valid declared material id");
                    }
                }
            } else {
                me.source = SceneManifestMeshSource::Procedural;
                if (!it.has("preset") || !it.at("preset").isString()) {
                    return fail("SCENE_MANIFEST_INVALID", ctx + ".preset", "Procedural mesh requires 'preset'");
                }
                me.preset = it.at("preset").asString();
                if (me.preset != "unit_cube" && me.preset != "box" && me.preset != "plane") {
                    return fail("SCENE_MANIFEST_INVALID", ctx + ".preset",
                                "Unsupported procedural preset (expected unit_cube|box|plane): " + me.preset);
                }
                if (!readFloatArrayField<3>(it, "size", me.size, ctx, err) ||
                    !readFloatField(it, "uv_scale", me.uv_scale, ctx, err)) {
                    return fail("SCENE_MANIFEST_INVALID", ctx, err);
                }
                if (me.size[0] <= 0.0f || me.size[1] <= 0.0f || me.size[2] <= 0.0f) {
                    return fail("SCENE_MANIFEST_INVALID", ctx + ".size", "size components must be > 0");
                }
                if (me.uv_scale <= 0.0f) {
                    return fail("SCENE_MANIFEST_INVALID", ctx + ".uv_scale", "uv_scale must be > 0");
                }
                if (me.default_material_id == kSceneManifestInvalidId) me.default_material_id = 0u;
                if (me.default_material_id >= declared_mat_count) {
                    return fail("SCENE_MANIFEST_INVALID", ctx + ".default_material_id",
                                "Procedural mesh references undeclared material id " + std::to_string(me.default_material_id));
                }
            }
            m.meshes.push_back(std::move(me));
        }
        std::sort(m.meshes.begin(), m.meshes.end(),
                  [](const SceneManifestMesh& a, const SceneManifestMesh& b) { return a.id < b.id; });
        for (size_t i = 0; i < m.meshes.size(); ++i) {
            if (m.meshes[i].id != static_cast<uint32_t>(i)) {
                return fail("SCENE_MANIFEST_INVALID", "meshes",
                            "Mesh IDs must be contiguous 0..N-1 (missing id " + std::to_string(i) + ")");
            }
        }
    }

    // 4. ui_textures (optional, unique slots 0..15)
    if (root.has("ui_textures")) {
        const Json& arr = root.at("ui_textures");
        if (!arr.isArray()) {
            return fail("SCENE_MANIFEST_INVALID", "ui_textures", "'ui_textures' must be an array");
        }
        static const std::set<std::string> kUiAllowed = {"slot", "name", "path"};
        std::set<uint32_t> seen_slots;
        for (size_t i = 0; i < arr.asArray().size(); ++i) {
            const std::string ctx = "ui_textures[" + std::to_string(i) + "]";
            const Json& it = arr.asArray()[i];
            if (!it.isObject()) return fail("SCENE_MANIFEST_INVALID", ctx, ctx + " must be an object");
            if (!checkAllowedKeys(it, kUiAllowed, ctx, bad_key)) {
                return fail("SCENE_MANIFEST_INVALID", bad_key, "Unknown property: " + bad_key);
            }
            if (!it.has("slot") || !it.at("slot").isInt()) {
                return fail("SCENE_MANIFEST_INVALID", ctx + ".slot", "Missing integer 'slot'");
            }
            const int64_t sl = it.at("slot").asInt();
            if (sl < 0 || sl >= static_cast<int64_t>(kSceneManifestMaxUiSlots)) {
                return fail("SCENE_MANIFEST_INVALID", ctx + ".slot", "UI texture slot out of range [0, 15]");
            }
            if (!seen_slots.insert(static_cast<uint32_t>(sl)).second) {
                return fail("SCENE_MANIFEST_INVALID", ctx + ".slot", "Duplicate UI texture slot: " + std::to_string(sl));
            }
            if (!it.has("path") || !it.at("path").isString() || it.at("path").asString().empty()) {
                return fail("SCENE_MANIFEST_INVALID", ctx + ".path", "Missing non-empty string 'path'");
            }
            SceneManifestUiTexture ut{};
            ut.slot          = static_cast<uint32_t>(sl);
            ut.path          = it.at("path").asString();
            ut.resolved_path = resolvePath(base_dir, ut.path);
            if (it.has("name")) {
                if (!it.at("name").isString()) return fail("SCENE_MANIFEST_INVALID", ctx + ".name", "'name' must be string");
                ut.name = it.at("name").asString();
            }
            m.ui_textures.push_back(std::move(ut));
        }
        std::sort(m.ui_textures.begin(), m.ui_textures.end(),
                  [](const SceneManifestUiTexture& a, const SceneManifestUiTexture& b) { return a.slot < b.slot; });
    }

    // 4b. ui_causal (optional 2D UI elem_id / ui_cmd_index -> (entity_id, cause_event_id) sidecar bindings)
    if (root.has("ui_causal")) {
        const Json& arr = root.at("ui_causal");
        if (!arr.isArray()) {
            return fail("SCENE_MANIFEST_INVALID", "ui_causal", "'ui_causal' must be an array");
        }
        static const std::set<std::string> kUiCausalAllowed = {
            "elem_id", "ui_cmd_index", "entity_id", "cause_event_id", "cause_tick"
        };
        for (size_t i = 0; i < arr.asArray().size(); ++i) {
            const std::string ctx = "ui_causal[" + std::to_string(i) + "]";
            const Json& it = arr.asArray()[i];
            if (!it.isObject()) return fail("SCENE_MANIFEST_INVALID", ctx, ctx + " must be an object");
            if (!checkAllowedKeys(it, kUiCausalAllowed, ctx, bad_key)) {
                return fail("SCENE_MANIFEST_INVALID", bad_key, "Unknown property: " + bad_key);
            }
            SceneManifestUiCausal uc{};
            if (!it.has("entity_id") ||
                !readCheckedU32(it.at("entity_id"), 0u, std::numeric_limits<uint32_t>::max(), uc.entity_id)) {
                return fail("SCENE_MANIFEST_INVALID", ctx + ".entity_id",
                            "Missing uint32 'entity_id' in [0, 4294967295]");
            }
            if (it.has("elem_id")) {
                if (!readCheckedU32(it.at("elem_id"), 0u, kSceneManifestInvalidId - 1u, uc.elem_id)) {
                    return fail("SCENE_MANIFEST_INVALID", ctx + ".elem_id",
                                "'elem_id' must be uint32 in [0, 4294967294]");
                }
            }
            if (it.has("ui_cmd_index")) {
                if (!readCheckedU32(it.at("ui_cmd_index"), 0u, kSceneManifestInvalidId - 1u, uc.ui_cmd_index)) {
                    return fail("SCENE_MANIFEST_INVALID", ctx + ".ui_cmd_index",
                                "'ui_cmd_index' must be uint32 in [0, 4294967294]");
                }
            }
            if (uc.elem_id == kSceneManifestInvalidId && uc.ui_cmd_index == kSceneManifestInvalidId) {
                return fail("SCENE_MANIFEST_INVALID", ctx, "ui_causal entry must specify 'elem_id' or 'ui_cmd_index'");
            }
            if (it.has("cause_event_id")) {
                if (!readCheckedU64(it.at("cause_event_id"), uc.cause_event_id)) {
                    return fail("SCENE_MANIFEST_INVALID", ctx + ".cause_event_id",
                                "'cause_event_id' must be non-negative uint64");
                }
            }
            if (it.has("cause_tick")) {
                if (!readCheckedU64(it.at("cause_tick"), uc.cause_tick)) {
                    return fail("SCENE_MANIFEST_INVALID", ctx + ".cause_tick",
                                "'cause_tick' must be non-negative uint64");
                }
            }
            m.ui_causal.push_back(uc);
        }
    }

    // 5. font (optional)
    if (root.has("font")) {
        const Json& f = root.at("font");
        if (!f.isObject()) {
            return fail("SCENE_MANIFEST_INVALID", "font", "'font' must be an object");
        }
        static const std::set<std::string> kFontAllowed = {
            "path", "atlas_width", "atlas_height", "em_size_px", "sdf_px_range", "gutter_px"
        };
        if (!checkAllowedKeys(f, kFontAllowed, "font", bad_key)) {
            return fail("SCENE_MANIFEST_INVALID", bad_key, "Unknown property: " + bad_key);
        }
        m.has_font = true;
        if (f.has("path") && !f.at("path").isNull()) {
            if (!f.at("path").isString()) {
                return fail("SCENE_MANIFEST_INVALID", "font.path", "'font.path' must be a string or null");
            }
            m.font.path          = f.at("path").asString();
            m.font.resolved_path = resolvePath(base_dir, m.font.path);
        }
        auto readU32Range = [&](const char* key, uint32_t lo, uint32_t hi, uint32_t& out) -> bool {
            if (!f.has(key)) return true;
            if (!f.at(key).isInt()) return false;
            const int64_t v = f.at(key).asInt();
            if (v < static_cast<int64_t>(lo) || v > static_cast<int64_t>(hi)) return false;
            out = static_cast<uint32_t>(v);
            return true;
        };
        if (!readU32Range("atlas_width", 64u, 4096u, m.font.atlas_width) ||
            !readU32Range("atlas_height", 64u, 4096u, m.font.atlas_height) ||
            !readU32Range("gutter_px", 0u, 16u, m.font.gutter_px)) {
            return fail("SCENE_MANIFEST_INVALID", "font", "Invalid font integer atlas/gutter parameter");
        }
        std::string ferr;
        if (!readFloatField(f, "em_size_px", m.font.em_size_px, "font", ferr) ||
            !readFloatField(f, "sdf_px_range", m.font.sdf_px_range, "font", ferr)) {
            return fail("SCENE_MANIFEST_INVALID", "font", ferr);
        }
        if (m.font.em_size_px <= 0.0f || m.font.sdf_px_range <= 0.0f) {
            return fail("SCENE_MANIFEST_INVALID", "font", "font.em_size_px and font.sdf_px_range must be > 0");
        }
        for (const auto& ut : m.ui_textures) {
            if (ut.slot == 0u) {
                return fail("SCENE_MANIFEST_SLOT_CONFLICT", "ui_textures",
                            "UI texture slot 0 is reserved for the font atlas when 'font' is declared");
            }
        }
    }

    // 6. atmosphere (optional)
    if (root.has("atmosphere")) {
        const Json& a = root.at("atmosphere");
        if (!a.isObject()) {
            return fail("SCENE_MANIFEST_INVALID", "atmosphere", "'atmosphere' must be an object");
        }
        static const std::set<std::string> kAtmAllowed = {
            "sky_horizon", "cloud_strength", "sky_zenith", "sun_disc_strength",
            "fog_color", "fog_density", "ambient_ground", "ambient_sky",
            "exposure", "sscs_length_m", "sscs_thickness", "sscs_strength",
            "csm_splits", "csm_bias",
            "vol_scattering", "vol_anisotropy", "vol_max_dist", "gi_strength",
            "sun_angular_rad", "water_ior", "water_absorption",
            "water_wave_scale", "water_wave_strength", "sharpen_strength"
        };
        if (!checkAllowedKeys(a, kAtmAllowed, "atmosphere", bad_key)) {
            return fail("SCENE_MANIFEST_INVALID", bad_key, "Unknown property: " + bad_key);
        }
        m.has_atmosphere = true;
        std::string aerr;
        if (!readFloatArrayField<3>(a, "sky_horizon", m.atmosphere.sky_horizon, "atmosphere", aerr) ||
            !readFloatField(a, "cloud_strength", m.atmosphere.cloud_strength, "atmosphere", aerr) ||
            !readFloatArrayField<3>(a, "sky_zenith", m.atmosphere.sky_zenith, "atmosphere", aerr) ||
            !readFloatField(a, "sun_disc_strength", m.atmosphere.sun_disc_strength, "atmosphere", aerr) ||
            !readFloatArrayField<3>(a, "fog_color", m.atmosphere.fog_color, "atmosphere", aerr) ||
            !readFloatField(a, "fog_density", m.atmosphere.fog_density, "atmosphere", aerr) ||
            !readFloatArrayField<3>(a, "ambient_ground", m.atmosphere.ambient_ground, "atmosphere", aerr) ||
            !readFloatArrayField<3>(a, "ambient_sky", m.atmosphere.ambient_sky, "atmosphere", aerr) ||
            !readFloatField(a, "exposure", m.atmosphere.exposure, "atmosphere", aerr) ||
            !readFloatField(a, "sscs_length_m", m.atmosphere.sscs_length_m, "atmosphere", aerr) ||
            !readFloatField(a, "sscs_thickness", m.atmosphere.sscs_thickness, "atmosphere", aerr) ||
            !readFloatField(a, "sscs_strength", m.atmosphere.sscs_strength, "atmosphere", aerr) ||
            !readFloatArrayField<3>(a, "csm_splits", m.atmosphere.csm_splits, "atmosphere", aerr) ||
            !readFloatField(a, "csm_bias", m.atmosphere.csm_bias, "atmosphere", aerr) ||
            !readFloatField(a, "vol_scattering", m.atmosphere.vol_scattering, "atmosphere", aerr) ||
            !readFloatField(a, "vol_anisotropy", m.atmosphere.vol_anisotropy, "atmosphere", aerr) ||
            !readFloatField(a, "vol_max_dist", m.atmosphere.vol_max_dist, "atmosphere", aerr) ||
            !readFloatField(a, "gi_strength", m.atmosphere.gi_strength, "atmosphere", aerr) ||
            !readFloatField(a, "sun_angular_rad", m.atmosphere.sun_angular_rad, "atmosphere", aerr) ||
            !readFloatField(a, "water_ior", m.atmosphere.water_ior, "atmosphere", aerr) ||
            !readFloatArrayField<3>(a, "water_absorption", m.atmosphere.water_absorption, "atmosphere", aerr) ||
            !readFloatField(a, "water_wave_scale", m.atmosphere.water_wave_scale, "atmosphere", aerr) ||
            !readFloatField(a, "water_wave_strength", m.atmosphere.water_wave_strength, "atmosphere", aerr) ||
            !readFloatField(a, "sharpen_strength", m.atmosphere.sharpen_strength, "atmosphere", aerr)) {
            return fail("SCENE_MANIFEST_INVALID", "atmosphere", aerr);
        }
    }

    SceneManifestLoadResult out{};
    out.ok       = true;
    out.manifest = std::move(m);
    return out;
}

SceneManifestLoadResult loadSceneManifestFile(const std::string& path) {
    try {
        CheckedFile cf = readRegularFileOnce(path, false);
        const std::string sha = Sha256::hex(cf.bytes.data(), cf.bytes.size());
        const std::string text(reinterpret_cast<const char*>(cf.bytes.data()), cf.bytes.size());
        Json root = Json::parse(text);
        const std::string base_dir = fs::path(path).parent_path().string();
        return parseSceneManifestJson(root, base_dir, path, sha);
    } catch (const std::exception& exc) {
        return fail("SCENE_MANIFEST_LOAD_ERROR", "$", exc.what());
    }
}

bool decodePngFileToRgba8(const std::string& path,
                          std::vector<uint8_t>& out_rgba8,
                          uint32_t& out_w,
                          uint32_t& out_h,
                          std::string& out_error) {
    out_rgba8.clear();
    out_w = 0u;
    out_h = 0u;
    out_error.clear();

    std::vector<uint8_t> bytes;
    try {
        bytes = readRegularFileOnce(path, false).bytes;
    } catch (const std::exception& exc) {
        out_error = std::string("PNG read failed (") + path + "): " + exc.what();
        return false;
    }
    if (bytes.size() < 8u || png_sig_cmp(bytes.data(), 0, 8) != 0) {
        out_error = "Invalid PNG signature: " + path;
        return false;
    }

    png_structp png = png_create_read_struct(PNG_LIBPNG_VER_STRING, nullptr, nullptr, nullptr);
    if (!png) {
        out_error = "png_create_read_struct failed";
        return false;
    }
    png_infop info = png_create_info_struct(png);
    if (!info) {
        png_destroy_read_struct(&png, nullptr, nullptr);
        out_error = "png_create_info_struct failed";
        return false;
    }

    struct MemReader {
        const uint8_t* data;
        size_t         size;
        size_t         pos;
    } reader{bytes.data(), bytes.size(), 0u};

    if (setjmp(png_jmpbuf(png))) {
        png_destroy_read_struct(&png, &info, nullptr);
        out_error = "Corrupt PNG stream: " + path;
        return false;
    }

    png_set_read_fn(png, &reader, [](png_structp p, png_bytep out, png_size_t len) {
        auto* r = static_cast<MemReader*>(png_get_io_ptr(p));
        if (!r || r->pos + len > r->size) {
            png_error(p, "Truncated PNG data");
        }
        std::memcpy(out, r->data + r->pos, len);
        r->pos += len;
    });

    png_read_info(png, info);
    const png_uint_32 w = png_get_image_width(png, info);
    const png_uint_32 h = png_get_image_height(png, info);
    const int color_type = png_get_color_type(png, info);
    const int bit_depth  = png_get_bit_depth(png, info);

    if (w == 0u || h == 0u || w > 16384u || h > 16384u) {
        png_destroy_read_struct(&png, &info, nullptr);
        out_error = "Invalid PNG dimensions: " + path;
        return false;
    }

    if (bit_depth == 16) png_set_strip_16(png);
    if (color_type == PNG_COLOR_TYPE_PALETTE) png_set_palette_to_rgb(png);
    if (color_type == PNG_COLOR_TYPE_GRAY && bit_depth < 8) png_set_expand_gray_1_2_4_to_8(png);
    if (png_get_valid(png, info, PNG_INFO_tRNS)) png_set_tRNS_to_alpha(png);
    if (color_type == PNG_COLOR_TYPE_GRAY || color_type == PNG_COLOR_TYPE_GRAY_ALPHA) png_set_gray_to_rgb(png);
    if (color_type == PNG_COLOR_TYPE_RGB || color_type == PNG_COLOR_TYPE_GRAY || color_type == PNG_COLOR_TYPE_PALETTE) {
        png_set_filler(png, 0xFF, PNG_FILLER_AFTER);
    }
    png_read_update_info(png, info);

    out_rgba8.resize(static_cast<size_t>(w) * static_cast<size_t>(h) * 4u);
    std::vector<png_bytep> rows(h);
    for (png_uint_32 y = 0; y < h; ++y) {
        rows[y] = out_rgba8.data() + static_cast<size_t>(y) * static_cast<size_t>(w) * 4u;
    }
    png_read_image(png, rows.data());
    png_read_end(png, nullptr);
    png_destroy_read_struct(&png, &info, nullptr);

    out_w = static_cast<uint32_t>(w);
    out_h = static_cast<uint32_t>(h);
    return true;
}

} // namespace ae::verify
