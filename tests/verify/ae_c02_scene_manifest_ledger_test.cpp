// tests/verify/ae_c02_scene_manifest_ledger_test.cpp
// Wave 1 C02 Unforgeable Verification Suite:
//   1. CliCommandRegistry modular registration, duplicate guard, dispatch & `reify --list-commands`
//   2. `reify.scene_manifest/1` schema emission & strict fail-closed validation
//   3. Real GPU 0-bit exact parity: Direct C++ T1Renderer API == `reify inspect --game --assets manifest.json`
//      across multi-GLB (Avocado.glb + BoxTextured.glb) + external PNG/KTX2 + PBR material + Hangul UI
//   4. Honest `"asset_binding": "FALLBACK_UNIT_CUBE"` when `--assets` is omitted
//   5. Zero silent drops (`SubmissionLedger`): max_instances=64 with 65 submitted, invalid mesh_id,
//      invalid material_id, NaN transform, UI texture slot OOB (no clamp to 15), and corrupt GLB

#include "ae/abi_v3.h"
#include "ae/json.hpp"
#include "ae/plugin_loader.hpp"
#include "ae/sha256.hpp"
#include "ae/verify.hpp"
#include "ae/verify/cli_registry.hpp"
#include "ae/verify/scene_manifest.hpp"

#if defined(AE_C02_TEST_HAS_GFX)
#include "ae/gfx/inspect_causal.hpp"
#include "ae/gfx/t1_renderer.hpp"
#include "ae/verify/scene_manifest_gfx.hpp"
#endif

#if defined(AE_C02_TEST_HAS_GEO)
#include "ae/geo/gltf_importer.hpp"
#include "ae/geo/ktx2_loader.hpp"
#endif

#if defined(AE_C02_TEST_HAS_UI)
#include "ae/ui/font_atlas.hpp"
#include "ae/ui/frame_bridge.hpp"
#include "ae/ui/utf8.hpp"
#endif

#if defined(AE_C02_TEST_HAS_GFX) && defined(AE_C02_TEST_HAS_GEO) && defined(AE_C02_TEST_HAS_UI)
#include <png.h>
#endif

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

#if !defined(_WIN32)
#include <sys/wait.h>
#include <unistd.h>
#endif

namespace fs = std::filesystem;
using namespace ae;

namespace {

void require(bool cond, const std::string& msg) {
    if (!cond) {
        std::cerr << "[C02][FAIL] " << msg << "\n";
        std::exit(1);
    }
}

struct ProcOut {
    int         exit_code = -1;
    std::string stdout_str;
};

ProcOut runCmd(const std::vector<std::string>& args) {
    ProcOut r{};
#if defined(_WIN32)
    (void)args;
    throw std::runtime_error("runCmd not implemented on Win32");
#else
    int pipefd[2];
    require(::pipe(pipefd) == 0, "pipe() failed");
    pid_t pid = ::fork();
    require(pid >= 0, "fork() failed");
    if (pid == 0) {
        ::close(pipefd[0]);
        ::dup2(pipefd[1], STDOUT_FILENO);
        ::dup2(pipefd[1], STDERR_FILENO);
        ::close(pipefd[1]);
        std::vector<char*> argv;
        argv.reserve(args.size() + 1u);
        for (const auto& a : args) argv.push_back(const_cast<char*>(a.c_str()));
        argv.push_back(nullptr);
        ::execvp(argv[0], argv.data());
        ::_exit(127);
    }
    ::close(pipefd[1]);
    char buf[4096];
    ssize_t n = 0;
    while ((n = ::read(pipefd[0], buf, sizeof(buf))) > 0) {
        r.stdout_str.append(buf, static_cast<size_t>(n));
    }
    ::close(pipefd[0]);
    int status = 0;
    ::waitpid(pid, &status, 0);
    r.exit_code = WIFEXITED(status) ? WEXITSTATUS(status) : -1;
    return r;
#endif
}

Json parseLastJson(const std::string& raw) {
    const size_t pos = raw.find('{');
    require(pos != std::string::npos, "Expected JSON output, got: " + raw);
    return Json::parse(raw.substr(pos));
}

void writeTextFile(const fs::path& p, const std::string& content) {
    if (p.has_parent_path()) fs::create_directories(p.parent_path());
    std::ofstream f(p, std::ios::binary | std::ios::trunc);
    require(static_cast<bool>(f), "Failed opening file for write: " + p.string());
    f << content;
}

#if defined(AE_C02_TEST_HAS_GFX) && defined(AE_C02_TEST_HAS_GEO) && defined(AE_C02_TEST_HAS_UI)
void writePngRgba8(const fs::path& p, uint32_t w, uint32_t h, const std::vector<uint8_t>& rgba) {
    if (p.has_parent_path()) fs::create_directories(p.parent_path());
    FILE* fp = std::fopen(p.string().c_str(), "wb");
    require(fp != nullptr, "Failed opening PNG for write: " + p.string());
    png_structp png = png_create_write_struct(PNG_LIBPNG_VER_STRING, nullptr, nullptr, nullptr);
    png_infop info  = png_create_info_struct(png);
    require(png != nullptr && info != nullptr, "libpng init failed");
    require(setjmp(png_jmpbuf(png)) == 0, "libpng write error");
    png_init_io(png, fp);
    png_set_IHDR(png, info, w, h, 8, PNG_COLOR_TYPE_RGBA,
                 PNG_INTERLACE_NONE, PNG_COMPRESSION_TYPE_DEFAULT, PNG_FILTER_TYPE_DEFAULT);
    png_write_info(png, info);
    std::vector<png_const_bytep> rows(h);
    for (uint32_t y = 0u; y < h; ++y) {
        rows[y] = rgba.data() + static_cast<size_t>(y) * w * 4u;
    }
    png_write_image(png, const_cast<png_bytepp>(rows.data()));
    png_write_end(png, nullptr);
    png_destroy_write_struct(&png, &info);
    std::fclose(fp);
}

std::vector<uint8_t> makeCheckerRgba8(uint32_t w, uint32_t h, uint32_t tile,
                                      const uint8_t c0[4], const uint8_t c1[4]) {
    std::vector<uint8_t> px(static_cast<size_t>(w) * h * 4u, 255u);
    for (uint32_t y = 0u; y < h; ++y) {
        for (uint32_t x = 0u; x < w; ++x) {
            const bool alt = (((x / tile) + (y / tile)) & 1u) != 0u;
            const uint8_t* c = alt ? c1 : c0;
            const size_t off = (static_cast<size_t>(y) * w + x) * 4u;
            px[off + 0u] = c[0]; px[off + 1u] = c[1]; px[off + 2u] = c[2]; px[off + 3u] = c[3];
        }
    }
    return px;
}

std::string findSamplesDir(const std::string& explicit_dir) {
    if (!explicit_dir.empty()) return explicit_dir;
    if (const char* env = std::getenv("REIFY_GLB_SAMPLES_DIR")) {
        if (env[0] != '\0' && fs::exists(fs::path(env) / "Avocado.glb")) return env;
    }
    const std::vector<std::string> cands = {
        "sample_assets",
    };
    for (const auto& c : cands) {
        if (fs::exists(fs::path(c) / "Avocado.glb") && fs::exists(fs::path(c) / "BoxTextured.glb")) {
            return c;
        }
    }
    return "";
}
#endif

// =========================================================================
// Test 1: CliCommandRegistry modular dispatch & `reify --list-commands`
// =========================================================================
void testCliCommandRegistry(const std::string& reify_bin) {
    auto& reg = ae::verify::CliCommandRegistry::instance();
    bool invoked = false;
    std::string seen_sub;

    const bool ok_add = reg.register_command(ae::verify::CliCommandEntry{
        "c02-probe", "C02 modular test command", "reify c02-probe",
        [&](const ae::verify::CliCommandContext& ctx) -> int {
            invoked = true;
            seen_sub = ctx.subcommand;
            return 42;
        }
    });
    require(ok_add, "CliCommandRegistry::register_command failed");
    require(!reg.register_command(ae::verify::CliCommandEntry{
        "c02-probe", "dup", "", [](const ae::verify::CliCommandContext&) { return 0; }
    }), "CliCommandRegistry must reject duplicate command names");
    require(reg.find("c02-probe") != nullptr, "CliCommandRegistry::find failed");

    int rc = 0;
    const bool dispatched = reg.try_dispatch({2, nullptr, "reify", "c02-probe"}, rc);
    require(dispatched && invoked && seen_sub == "c02-probe" && rc == 42,
            "CliCommandRegistry::try_dispatch mismatch");
    require(reg.unregister_command("c02-probe"), "CliCommandRegistry::unregister_command failed");
    require(reg.find("c02-probe") == nullptr, "CliCommandRegistry command still present after unregister");

    const ProcOut ls = runCmd({reify_bin, "--list-commands"});
    require(ls.exit_code == 0, "reify --list-commands failed: " + ls.stdout_str);
    Json lj = parseLastJson(ls.stdout_str);
    require(lj.at("protocol").asString() == "reify.cli_commands/1", "Unexpected --list-commands protocol");
    require(lj.at("command_count").asInt() >= 12, "Expected >=12 built-in commands");
    std::cout << "[PASS 1/5] CliCommandRegistry unit + `reify --list-commands` ("
              << lj.at("command_count").asInt() << " commands)\n";
}

// =========================================================================
// Test 2: `reify.scene_manifest/1` schema emission & strict CPU validation
// =========================================================================
void testSceneManifestSchemaAndValidation(const std::string& reify_bin,
                                          const std::string& plugin_so,
                                          const fs::path& work) {
    const fs::path sch_dir = work / "schemas";
    const ProcOut sch = runCmd({reify_bin, "schema", "--out", sch_dir.string()});
    require(sch.exit_code == 0, "reify schema failed: " + sch.stdout_str);
    const fs::path sm_schema = sch_dir / "scene_manifest.schema.json";
    require(fs::exists(sm_schema), "scene_manifest.schema.json was not emitted by reify schema");
    Json sj = Json::parseFile(sm_schema.string());
    require(sj.at("additionalProperties").asBool() == false,
            "scene_manifest.schema.json must enforce additionalProperties=false");
    require(sj.at("properties").at("schema").at("const").asString() == "reify.scene_manifest/1",
            "scene_manifest.schema.json schema const mismatch");

    // Reject unknown top-level key
    const fs::path bad_key_path = work / "bad_key_manifest.json";
    writeTextFile(bad_key_path, R"JSON({
  "schema": "reify.scene_manifest/1",
  "meshes": [],
  "unexpected_key": 123
})JSON");
    const auto r_bad_key = ae::verify::loadSceneManifestFile(bad_key_path.string());
    require(!r_bad_key.ok && r_bad_key.error_code == "SCENE_MANIFEST_INVALID",
            "Unknown property must be rejected with SCENE_MANIFEST_INVALID");

    // Reject OOB UI texture slot 16
    const fs::path bad_slot_path = work / "bad_slot_manifest.json";
    writeTextFile(bad_slot_path, R"JSON({
  "schema": "reify.scene_manifest/1",
  "meshes": [],
  "ui_textures": [{"slot": 16, "path": "badge.png"}]
})JSON");
    const auto r_bad_slot = ae::verify::loadSceneManifestFile(bad_slot_path.string());
    require(!r_bad_slot.ok && r_bad_slot.error_code == "SCENE_MANIFEST_INVALID",
            "UI texture slot 16 must be rejected");

    // Reject slot 0 collision with font
    const fs::path bad_collide_path = work / "bad_slot0_manifest.json";
    writeTextFile(bad_collide_path, R"JSON({
  "schema": "reify.scene_manifest/1",
  "meshes": [],
  "ui_textures": [{"slot": 0, "path": "badge.png"}],
  "font": {"atlas_width": 512}
})JSON");
    const auto r_collide = ae::verify::loadSceneManifestFile(bad_collide_path.string());
    require(!r_collide.ok && r_collide.error_code == "SCENE_MANIFEST_SLOT_CONFLICT",
            "UI slot 0 + font collision must be rejected");

    // Accept 1-based materials manifest (keeps built-in default neutral slot 0, matches register_material())
    const fs::path mat1_path = work / "mat1_based_manifest.json";
    writeTextFile(mat1_path, R"JSON({
  "schema": "reify.scene_manifest/1",
  "materials": [{"id": 1, "name": "hero_mat", "roughness": 0.4}],
  "meshes": [{"id": 0, "source": "procedural", "preset": "unit_cube", "default_material_id": 1}]
})JSON");
    const auto r_mat1 = ae::verify::loadSceneManifestFile(mat1_path.string());
    require(r_mat1.ok && r_mat1.manifest.materials.size() == 1u && r_mat1.manifest.materials[0].id == 1u,
            "1-based materials manifest must be accepted: " + r_mat1.error_message);

    // Reject gap starting at material id 2 (neither 0-override nor 1-based)
    const fs::path mat2_path = work / "mat2_gap_manifest.json";
    writeTextFile(mat2_path, R"JSON({
  "schema": "reify.scene_manifest/1",
  "materials": [{"id": 2, "name": "bad_gap"}],
  "meshes": []
})JSON");
    const auto r_mat2 = ae::verify::loadSceneManifestFile(mat2_path.string());
    require(!r_mat2.ok && r_mat2.error_code == "SCENE_MANIFEST_INVALID",
            "Material id starting at 2 must be rejected");

    // CLI fail-closed on bad schema even under --no-gpu (exit 1, MANIFEST_ERROR)
    const ProcOut cli_bad = runCmd({reify_bin, "inspect", "--game", plugin_so,
                                    "--assets", bad_key_path.string(), "--no-gpu"});
    require(cli_bad.exit_code == 1, "Expected exit 1 for invalid manifest schema, got " + std::to_string(cli_bad.exit_code));
    Json bj = parseLastJson(cli_bad.stdout_str);
    require(bj.at("asset_binding").asString() == "MANIFEST_ERROR", "Expected MANIFEST_ERROR tag");
    require(bj.at("error_code").asString() == "SCENE_MANIFEST_INVALID", "Expected SCENE_MANIFEST_INVALID");

    // CLI without --assets explicitly tags FALLBACK_UNIT_CUBE
    const ProcOut cli_fb = runCmd({reify_bin, "inspect", "--game", plugin_so, "--no-gpu"});
    require(cli_fb.exit_code == 0, "Expected exit 0 for --no-gpu fallback inspect");
    Json fj = parseLastJson(cli_fb.stdout_str);
    require(fj.at("asset_binding").asString() == "FALLBACK_UNIT_CUBE",
            "Expected top-level asset_binding=FALLBACK_UNIT_CUBE when --assets omitted");
    require(fj.at("real_render_inspect").at("asset_binding").asString() == "FALLBACK_UNIT_CUBE",
            "Expected nested asset_binding=FALLBACK_UNIT_CUBE when --assets omitted");

    std::cout << "[PASS 2/5] scene_manifest.schema.json + strict validator + CLI fallback/error tags\n";
}

#if defined(AE_C02_TEST_HAS_GFX) && defined(AE_C02_TEST_HAS_GEO) && defined(AE_C02_TEST_HAS_UI)

void norm3Local(float v[3], float fx, float fy, float fz) {
    const float len = std::sqrt(v[0] * v[0] + v[1] * v[1] + v[2] * v[2]);
    if (len > 1e-8f && std::isfinite(len)) {
        v[0] /= len; v[1] /= len; v[2] /= len;
    } else {
        v[0] = fx; v[1] = fy; v[2] = fz;
    }
}

uint32_t directUploadGlb(ae::gfx::T1Renderer& renderer, const std::string& glb_path,
                         float unit_scale, bool ground_min_y) {
    ae::geo::GltfImportOptions gopts{};
    gopts.rejectNonUniformJointScale = false;
    gopts.decodeImagesAndBuildMips   = true;
    gopts.optimizeWithMeshopt        = true;
    gopts.unitScale                  = unit_scale;
    ae::geo::ImportedGltfAsset asset = ae::geo::importGltfFile(glb_path, gopts);
    require(asset.ok && !asset.meshes.empty(), "Direct GLB import failed: " + glb_path);

    std::vector<uint32_t> img_to_slot(asset.images.size(), ae::gfx::T1_INVALID_INDEX);
    const std::string label = fs::path(glb_path).filename().string();
    for (size_t i = 0; i < asset.images.size(); ++i) {
        const auto& im = asset.images[i];
        if (im.decoded && !im.mipLevels.empty() && !im.mipChainRgba8.empty()) {
            const auto& m0 = im.mipLevels[0];
            img_to_slot[i] = renderer.upload_material_texture_rgba8(
                im.mipChainRgba8.data() + m0.byteOffset, m0.width, m0.height, label.c_str());
            require(img_to_slot[i] != ae::gfx::T1_INVALID_INDEX, "Direct GLB texture upload failed");
        }
    }
    auto resolve_tex = [&](int tex_idx) -> uint32_t {
        if (tex_idx < 0 || static_cast<size_t>(tex_idx) >= asset.textures.size()) return ae::gfx::T1_INVALID_INDEX;
        const int ii = asset.textures[static_cast<size_t>(tex_idx)].imageIndex;
        if (ii < 0 || static_cast<size_t>(ii) >= img_to_slot.size()) return ae::gfx::T1_INVALID_INDEX;
        return img_to_slot[static_cast<size_t>(ii)];
    };
    std::vector<uint32_t> gltf_mat_to_t1(asset.materials.size(), 0u);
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
        gltf_mat_to_t1[mi] = renderer.register_material(tm);
    }
    const uint32_t default_mat = gltf_mat_to_t1.empty() ? 0u : gltf_mat_to_t1[0];
    std::vector<ae::gfx::ReifyVertex> verts;
    std::vector<uint32_t> idxs;
    float min_y = 1.0e30f;
    auto append_mesh = [&](int mi, const ae::geo::Mat4& world_m) {
        const auto& gm = asset.meshes[static_cast<size_t>(mi)];
        for (const auto& prim : gm.primitives) {
            const uint32_t base_v = static_cast<uint32_t>(verts.size());
            const uint32_t mat_id = (prim.materialIndex >= 0 &&
                                     static_cast<size_t>(prim.materialIndex) < gltf_mat_to_t1.size())
                ? gltf_mat_to_t1[static_cast<size_t>(prim.materialIndex)] : default_mat;
            for (size_t vi = 0; vi < prim.positions.size(); ++vi) {
                const auto wp = world_m.transformPoint(prim.positions[vi]);
                const auto wn = (vi < prim.normals.size())
                    ? world_m.transformNormal(prim.normals[vi]) : ae::geo::Vec3{0.0f, 1.0f, 0.0f};
                ae::gfx::ReifyVertex rv{};
                rv.pos[0] = wp.x; rv.pos[1] = wp.y; rv.pos[2] = wp.z;
                rv.norm[0] = wn.x; rv.norm[1] = wn.y; rv.norm[2] = wn.z;
                norm3Local(rv.norm, 0.0f, 1.0f, 0.0f);
                rv.u = (vi < prim.uv0.size()) ? prim.uv0[vi].x : 0.0f;
                rv.v = (vi < prim.uv0.size()) ? prim.uv0[vi].y : 0.0f;
                if (vi < prim.tangents.size()) {
                    const auto wt = world_m.transformDir(
                        {prim.tangents[vi].x, prim.tangents[vi].y, prim.tangents[vi].z});
                    float t3[3] = {wt.x, wt.y, wt.z};
                    norm3Local(t3, 1.0f, 0.0f, 0.0f);
                    rv.tangent[0] = t3[0]; rv.tangent[1] = t3[1];
                    rv.tangent[2] = t3[2]; rv.tangent[3] = prim.tangents[vi].w;
                } else {
                    rv.tangent[0] = 1.0f; rv.tangent[1] = 0.0f; rv.tangent[2] = 0.0f; rv.tangent[3] = 1.0f;
                }
                rv.material_index = mat_id;
                rv.rough_scale = 1.0f; rv.metal_scale = 1.0f; rv.ao = 1.0f;
                min_y = std::min(min_y, wp.y);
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
    if (ground_min_y && std::isfinite(min_y)) {
        for (auto& v : verts) v.pos[1] -= min_y;
    }
    const uint32_t mid = renderer.register_static_mesh(
        verts.data(), static_cast<uint32_t>(verts.size()),
        idxs.data(), static_cast<uint32_t>(idxs.size()));
    require(mid != ae::gfx::T1_INVALID_INDEX, "Direct GLB static mesh registration failed");
    return mid;
}

void runGpuTests(const std::string& reify_bin,
                 const std::string& plugin_so,
                 const std::string& samples_dir,
                 const std::string& font_path,
                 const std::string& shader_dir,
                 const fs::path& work,
                 bool require_gpu) {
    // Probe real hardware GPU availability
    ae::gfx::T1VulkanDevice probeDev;
    ae::gfx::T1DeviceConfig pcfg{};
    pcfg.enable_validation = true;
    pcfg.enable_swapchain  = false;
    std::string vkErr;
    const bool vkOk = probeDev.init(pcfg, vkErr);
    const bool hwGpu = vkOk && !probeDev.is_software_rasterizer();
    const std::string devName = vkOk ? std::string(probeDev.device_name()) : "(none)";
    if (vkOk) probeDev.shutdown();

    if (!hwGpu) {
        if (require_gpu) {
            require(false, "Real Vulkan hardware GPU required (--require-gpu), got: " + devName + " / " + vkErr);
        }
        std::cout << "[SKIP GPU] No hardware Vulkan GPU in this environment (" << devName
                  << "); CPU proofs passed. Run with --require-gpu on RTX PRO 6000.\n";
        return;
    }

    require(!samples_dir.empty() &&
            fs::exists(fs::path(samples_dir) / "Avocado.glb") &&
            fs::exists(fs::path(samples_dir) / "BoxTextured.glb"),
            "External Khronos Avocado.glb and BoxTextured.glb required in --samples-dir: " + samples_dir);

    const std::string resolved_font = font_path.empty()
        ? ae::ui::FontAtlas::default_sdk_font_path() : font_path;
    require(!resolved_font.empty() && fs::exists(resolved_font),
            "Bundled NanumGothic.ttf font required for Hangul UI proof");

    // Generate external PNG & KTX2 texture assets inside work/assets/
    const fs::path asset_dir = work / "assets";
    fs::create_directories(asset_dir);
    const uint8_t c0[4] = {184u, 170u, 146u, 255u};
    const uint8_t c1[4] = { 76u,  88u, 102u, 255u};
    const auto ground_rgba = makeCheckerRgba8(128u, 128u, 16u, c0, c1);
    const fs::path ground_png = asset_dir / "ground_checker.png";
    writePngRgba8(ground_png, 128u, 128u, ground_rgba);

    const uint8_t b0[4] = {240u, 196u,  68u, 255u};
    const uint8_t b1[4] = { 34u,  92u, 176u, 255u};
    const auto badge_rgba = makeCheckerRgba8(64u, 64u, 8u, b0, b1);
    const fs::path badge_png = asset_dir / "ui_badge.png";
    writePngRgba8(badge_png, 64u, 64u, badge_rgba);

    // Real KTX2 v2.0 RGBA8 texture
    const auto ktx2_bytes = ae::geo::encodeKtx2(
        ae::geo::Ktx2VkFormat::R8G8B8A8_UNORM, 128u, 128u, {ground_rgba});
    const fs::path ground_ktx2 = asset_dir / "ground_checker.ktx2";
    {
        std::ofstream kf(ground_ktx2, std::ios::binary | std::ios::trunc);
        kf.write(reinterpret_cast<const char*>(ktx2_bytes.data()),
                 static_cast<std::streamsize>(ktx2_bytes.size()));
    }

    // Write canonical `reify.scene_manifest/1`
    const fs::path manifest_path = work / "scene_manifest.json";
    {
        Json mj = Json::object();
        mj["schema"] = "reify.scene_manifest/1";

        Json tarr = Json::array();
        Json t0 = Json::object();
        t0["id"]   = 0;
        t0["name"] = "ground_checker";
        t0["path"] = "assets/ground_checker.png";
        t0["srgb"] = true;
        tarr.push(std::move(t0));
        mj["textures"] = std::move(tarr);

        Json marr = Json::array();
        Json m0 = Json::object();
        m0["id"]                = 0;
        m0["name"]              = "ground_pbr";
        m0["base_color_factor"] = Json(Json::Array{1.0, 1.0, 1.0, 1.0});
        m0["metallic"]          = 0.08;
        m0["roughness"]         = 0.62;
        m0["albedo_texture"]    = 0;
        marr.push(std::move(m0));
        mj["materials"] = std::move(marr);

        Json meshArr = Json::array();
        {
            Json g = Json::object();
            g["id"]                  = 0;
            g["name"]                = "ground_plane";
            g["source"]              = "procedural";
            g["preset"]              = "plane";
            g["size"]                = Json(Json::Array{8.0, 1.0, 8.0});
            g["uv_scale"]            = 4.0;
            g["default_material_id"] = 0;
            meshArr.push(std::move(g));
        }
        {
            Json avo = Json::object();
            avo["id"]                        = 1;
            avo["name"]                      = "avocado_glb";
            avo["source"]                    = "glb";
            avo["path"]                      = (fs::path(samples_dir) / "Avocado.glb").string();
            avo["mesh_index"]                = -1;
            avo["import_embedded_materials"] = true;
            avo["ground_min_y"]              = true;
            avo["unit_scale"]                = 14.0;
            meshArr.push(std::move(avo));
        }
        {
            Json bx = Json::object();
            bx["id"]                        = 2;
            bx["name"]                      = "box_textured_glb";
            bx["source"]                    = "glb";
            bx["path"]                      = (fs::path(samples_dir) / "BoxTextured.glb").string();
            bx["mesh_index"]                = -1;
            bx["import_embedded_materials"] = true;
            bx["ground_min_y"]              = true;
            bx["unit_scale"]                = 0.78;
            meshArr.push(std::move(bx));
        }
        mj["meshes"] = std::move(meshArr);

        Json uiArr = Json::array();
        Json u1 = Json::object();
        u1["slot"] = 1;
        u1["name"] = "ui_badge";
        u1["path"] = "assets/ui_badge.png";
        uiArr.push(std::move(u1));
        mj["ui_textures"] = std::move(uiArr);

        Json fj = Json::object();
        fj["path"]         = resolved_font;
        fj["atlas_width"]  = 512;
        fj["atlas_height"] = 512;
        fj["em_size_px"]   = 28.0;
        fj["sdf_px_range"] = 3.0;
        fj["gutter_px"]    = 1;
        mj["font"] = std::move(fj);

        Json atm = Json::object();
        atm["sky_horizon"]       = Json(Json::Array{0.34, 0.42, 0.54});
        atm["sky_zenith"]        = Json(Json::Array{0.06, 0.11, 0.22});
        atm["fog_color"]         = Json(Json::Array{0.20, 0.24, 0.30});
        atm["fog_density"]       = 0.004;
        atm["exposure"]          = 1.12;
        atm["sun_disc_strength"] = 0.85;
        mj["atmosphere"] = std::move(atm);

        writeTextFile(manifest_path, mj.dump(2) + "\n");
    }

    const auto loaded_manifest = ae::verify::loadSceneManifestFile(manifest_path.string());
    require(loaded_manifest.ok, "Canonical manifest failed to load: " + loaded_manifest.error_message);

    // =========================================================================
    // Test 3: Direct C++ T1Renderer API vs `reify inspect --assets` 0-bit parity!
    // =========================================================================
    ae::gfx::InspectCapture cap_direct{};
    {
        GamePlugin plugin;
        plugin.load(plugin_so);
        const AeGameV3* api = plugin.v3Api();
        const AeGameSpecV3& spec = plugin.v3Spec();
        AlignedStateBuffer stateBuf(spec.state_bytes, spec.state_align);
        AlignedStateBuffer prevBuf(spec.state_bytes, spec.state_align);

        require(plugin.createV3(20261227ULL, nullptr, 0u, nullptr, 0u, stateBuf.data()) == AE_V3_OK,
                "Direct plugin createV3 failed");
        std::memcpy(prevBuf.data(), stateBuf.data(), spec.state_bytes);

        AeHostSpeedV3 speed{};
        speed.speed_num   = 1u;
        speed.speed_den   = 1u;
        speed.paused_flag = 0u;
        AeStepSummaryV3 ssum{};
        uint32_t res_count = 0u;
        require(plugin.stepV3(stateBuf.data(), nullptr, 0u, nullptr, 0u, &speed, &ssum, nullptr, &res_count) == AE_V3_OK,
                "Direct plugin stepV3 failed");

        // Probe text codepoints identically to CLI
        std::vector<std::string> texts;
        ae::gfx::T1FrameRecorder probe;
        probe.reset(640u, 360u);
        probe.set_text_expander([&texts](const AeFrame2DTextV3& d, const char* u8,
                                         std::vector<ae::gfx::T1UiDrawCmdGpu>&) {
            if (u8 && d.text_byte_len > 0u) texts.emplace_back(u8, d.text_byte_len);
        });
        AeFrameRecorderV3 ptbl = probe.make_v3_table();
        api->build_frame(stateBuf.data(), prevBuf.data(), 1.0, &ptbl, &probe);

        ae::gfx::T1VulkanDevice vkDev;
        ae::gfx::T1DeviceConfig dcfg{};
        dcfg.enable_validation = true;
        dcfg.enable_swapchain  = false;
        std::string err;
        require(vkDev.init(dcfg, err), "Direct vkDev.init failed: " + err);

        ae::gfx::T1Renderer renderer;
        ae::gfx::T1RendererConfig rcfg{};
        rcfg.width             = 640u;
        rcfg.height            = 360u;
        rcfg.max_tier          = ae::gfx::QualityTier::T1;
        rcfg.active_tier       = ae::gfx::QualityTier::T1;
        rcfg.enable_inspect    = true;
        rcfg.strict_submission = true;
        if (!shader_dir.empty()) rcfg.shader_spv_dir = shader_dir;
        require(renderer.init(vkDev, rcfg, err), "Direct renderer.init failed: " + err);

        // Manually upload assets via direct T1Renderer C++ API (same order as manifest!)
        // T1Renderer::init() pre-seeds default neutral material at slot 0 (material_count() == 1).
        require(renderer.material_count() == 1u,
                "Expected T1Renderer::init() to pre-seed default material slot 0");
        const uint32_t tex0 = renderer.upload_material_texture_rgba8(ground_rgba.data(), 128u, 128u, "ground_checker");
        require(tex0 == 0u, "Expected ground texture slot 0");

        ae::gfx::T1PbrMaterial mat0{};
        mat0.base_color_factor[0] = 1.0f; mat0.base_color_factor[1] = 1.0f;
        mat0.base_color_factor[2] = 1.0f; mat0.base_color_factor[3] = 1.0f;
        mat0.pbr_factors[0] = 0.08f; mat0.pbr_factors[1] = 0.62f;
        mat0.tex_indices[0] = tex0;
        renderer.update_material(0u, mat0);

        std::vector<ae::gfx::ReifyVertex> gv;
        std::vector<uint32_t> gi;
        require(ae::verify::buildProceduralReifyMesh("plane", {8.0f, 1.0f, 8.0f}, 4.0f, 0u, gv, gi),
                "Direct procedural plane failed");
        const uint32_t mesh0 = renderer.register_static_mesh(
            gv.data(), static_cast<uint32_t>(gv.size()), gi.data(), static_cast<uint32_t>(gi.size()));
        require(mesh0 == 0u, "Expected ground mesh id 0");

        const uint32_t mesh1 = directUploadGlb(renderer, (fs::path(samples_dir) / "Avocado.glb").string(), 14.0f, true);
        require(mesh1 == 1u, "Expected Avocado mesh id 1");

        const uint32_t mesh2 = directUploadGlb(renderer, (fs::path(samples_dir) / "BoxTextured.glb").string(), 0.78f, true);
        require(mesh2 == 2u, "Expected BoxTextured mesh id 2");

        require(renderer.upload_ui_texture_rgba8(1u, badge_rgba.data(), 64u, 64u, "ui_badge"),
                "Direct UI badge upload failed");

        ae::ui::FontAtlas atlas;
        std::vector<uint32_t> cps;
        for (uint32_t c = 0x20u; c <= 0x7Eu; ++c) cps.push_back(c);
        for (const auto& s : texts) {
            for (uint32_t cp : ae::ui::utf8_decode_all(s)) cps.push_back(cp);
        }
        std::sort(cps.begin(), cps.end());
        cps.erase(std::unique(cps.begin(), cps.end()), cps.end());
        ae::ui::FontAtlasConfig fcfg{};
        fcfg.atlas_width = 512u; fcfg.atlas_height = 512u;
        fcfg.em_size_px = 28.0f; fcfg.sdf_px_range = 3.0f; fcfg.gutter_px = 1u;
        fcfg.format = ae::ui::AtlasFormat::MSDF_RGB8;
        require(atlas.build_from_ttf_file(resolved_font, cps, fcfg), "Direct font atlas build failed");
        require(renderer.upload_ui_font_atlas_rgb8(0u, atlas.pixels().data(), atlas.width(), atlas.height(), "font"),
                "Direct font atlas upload failed");

        ae::gfx::T1FrameRecorder frec;
        frec.reset(640u, 360u);
        frec.set_causal_context(0ULL, ssum.tick, 0u);
        ae::gfx::T1SceneAtmosphere atm{};
        atm.sky_horizon[0] = 0.34f; atm.sky_horizon[1] = 0.42f; atm.sky_horizon[2] = 0.54f;
        atm.sky_zenith[0]  = 0.06f; atm.sky_zenith[1]  = 0.11f; atm.sky_zenith[2]  = 0.22f;
        atm.fog_color[0]   = 0.20f; atm.fog_color[1]   = 0.24f; atm.fog_color[2]   = 0.30f;
        atm.fog_density    = 0.004f;
        atm.exposure       = 1.12f;
        atm.sun_disc_strength = 0.85f;
        frec.set_atmosphere(atm);

        frec.set_text_expander([&atlas](const AeFrame2DTextV3& desc, const char* utf8,
                                        std::vector<ae::gfx::T1UiDrawCmdGpu>& outCmds) {
            ae::ui::AeUiDrawList dl;
            dl.clear(640u, 360u, 1.0f);
            const ae::ui::AeUiRect clip{0.0f, 0.0f, 640.0f, 360.0f};
            const float fontPx = (desc.font_px > 0.0f) ? desc.font_px : 16.0f;
            dl.push_2d_text_utf8(atlas, desc.elem_id, 10,
                                 desc.x, desc.y + fontPx, fontPx, clip, desc.color_rgba8,
                                 std::string_view(utf8 ? utf8 : "", desc.text_byte_len));
            for (const auto& c : dl.commands) {
                ae::gfx::T1UiDrawCmdGpu gc{};
                gc.kind = c.kind; gc.flags = ae::gfx::T1_UI_FLAG_MSDF_RGB8; gc.texture_id = 0u;
                gc.color_rgba8 = c.color_rgba8;
                gc.rect[0] = c.rect.x; gc.rect[1] = c.rect.y; gc.rect[2] = c.rect.w; gc.rect[3] = c.rect.h;
                gc.clip_rect[0] = c.clip_rect.x; gc.clip_rect[1] = c.clip_rect.y;
                gc.clip_rect[2] = c.clip_rect.w; gc.clip_rect[3] = c.clip_rect.h;
                gc.uv_rect[0] = c.uv_rect.x; gc.uv_rect[1] = c.uv_rect.y;
                gc.uv_rect[2] = c.uv_rect.w; gc.uv_rect[3] = c.uv_rect.h;
                gc.sdf_px_range = c.sdf_px_range;
                gc.extra[0] = static_cast<float>(atlas.width());
                gc.extra[1] = static_cast<float>(atlas.height());
                outCmds.push_back(gc);
            }
        });

        AeFrameRecorderV3 v3tbl = frec.make_v3_table();
        api->build_frame(stateBuf.data(), prevBuf.data(), 1.0, &v3tbl, &frec);

        renderer.set_inspect_enabled(true);
        ae::gfx::T1FrameStats fstats{};
        ae::gfx::T1ReadbackData rb{};
        require(renderer.render_frame(frec, true, false, fstats, &rb, &cap_direct),
                "Direct T1Renderer::render_frame failed");
        require(fstats.ledger.submitted_3d == 3u && fstats.ledger.accepted_3d == 3u &&
                fstats.ledger.total_dropped() == 0u,
                "Direct SubmissionLedger expected 3/3 accepted and 0 dropped");
        require(cap_direct.nan_inf_count == 0u, "Direct render produced NaN/Inf");
        require(vkDev.validation_error_count() == 0u && vkDev.validation_warning_count() == 0u,
                "Direct render Vulkan validation errors/warnings != 0");

        // Verify distinct Avocado (201), BoxTextured (202), and Ground (101) entity IDs rendered on screen!
        bool saw101 = false, saw201 = false, saw202 = false;
        for (uint32_t pk : cap_direct.scene_packed_id) {
            const auto u = ae::gfx::unpack_inspect_id(pk);
            if (!u.valid || u.is_ui_pass || u.draw_index >= cap_direct.draw_table_3d.size()) continue;
            const uint32_t oid = cap_direct.draw_table_3d[u.draw_index].entity_id;
            if (oid == 101u) saw101 = true;
            if (oid == 201u) saw201 = true;
            if (oid == 202u) saw202 = true;
        }
        require(saw101 && saw201 && saw202,
                "Direct render did not cover all 3 entities (Ground=101, Avocado=201, BoxTextured=202)");

        plugin.destroyV3(stateBuf.data());
        renderer.shutdown();
        vkDev.shutdown();
    }

    // (B) CLI `reify inspect --game ... --assets manifest.json`
    std::vector<std::string> cli_args = {
        reify_bin, "inspect",
        "--game", plugin_so,
        "--assets", manifest_path.string(),
        "--tier", "T1", "--tick", "1", "--seed", "20261227",
        "--width", "640", "--height", "360",
        "--pixel", "200,200", "--pixel", "440,200",
        "--validate",
        "--out", (work / "cli_manifest_out").string()
    };
    if (!shader_dir.empty()) {
        cli_args.push_back("--shader-dir");
        cli_args.push_back(shader_dir);
    }
    const ProcOut cli_res = runCmd(cli_args);
    require(cli_res.exit_code == 0, "CLI inspect --assets failed: " + cli_res.stdout_str);
    Json cj = parseLastJson(cli_res.stdout_str);
    require(cj.at("asset_binding").asString() == "MANIFEST_VERIFIED",
            "CLI top-level asset_binding must be MANIFEST_VERIFIED");
    require(cj.at("manifest_sha256").asString() == loaded_manifest.manifest.manifest_sha256,
            "CLI manifest_sha256 mismatch");
    const Json& rr = cj.at("real_render_inspect");
    require(rr.at("render_source").asString() == "GPU_REAL", "Expected GPU_REAL");
    require(rr.at("asset_binding").asString() == "MANIFEST_VERIFIED", "Expected nested MANIFEST_VERIFIED");
    require(rr.at("validation_errors").asInt() == 0 && rr.at("validation_warnings").asInt() == 0,
            "CLI Vulkan validation errors/warnings != 0");
    require(rr.at("submission_ledger").at("total_dropped").asInt() == 0,
            "CLI submission_ledger reported unexpected drops");

    const Json& ch = rr.at("channels");
    require(ch.at("rgb_sha256").asString()       == cap_direct.hashes.rgb_sha256,
            "RGBA hash mismatch between Direct API and CLI --assets!");
    require(ch.at("depth_sha256").asString()     == cap_direct.hashes.depth_sha256,
            "Depth hash mismatch between Direct API and CLI --assets!");
    require(ch.at("packed_id_sha256").asString() == cap_direct.hashes.packed_id_sha256,
            "PackedID hash mismatch between Direct API and CLI --assets!");
    require(ch.at("normal_sha256").asString()    == cap_direct.hashes.normal_sha256,
            "Normal hash mismatch between Direct API and CLI --assets!");

    std::cout << "[PASS 3/5] 0-bit EXACT PARITY Direct C++ API == `reify inspect --assets` on " << devName << "\n"
              << "  rgb_sha256       = " << cap_direct.hashes.rgb_sha256 << "\n"
              << "  depth_sha256     = " << cap_direct.hashes.depth_sha256 << "\n"
              << "  packed_id_sha256 = " << cap_direct.hashes.packed_id_sha256 << "\n"
              << "  manifest_sha256  = " << loaded_manifest.manifest.manifest_sha256 << "\n";

    // =========================================================================
    // Test 4: KTX2 texture manifest + Fallback transparency (--assets omitted)
    // =========================================================================
    {
        // KTX2 variant of manifest (same RGBA8 checker pixels -> MUST produce 0-bit identical RGBA!)
        Json ktx_m = Json::parseFile(manifest_path.string());
        ktx_m["textures"].asArray()[0]["path"] = "assets/ground_checker.ktx2";
        const fs::path ktx_manifest = work / "scene_manifest_ktx2.json";
        writeTextFile(ktx_manifest, ktx_m.dump(2) + "\n");

        std::vector<std::string> kargs = {
            reify_bin, "inspect", "--game", plugin_so, "--assets", ktx_manifest.string(),
            "--tier", "T1", "--tick", "1", "--seed", "20261227",
            "--width", "640", "--height", "360", "--validate"
        };
        if (!shader_dir.empty()) { kargs.push_back("--shader-dir"); kargs.push_back(shader_dir); }
        const ProcOut kres = runCmd(kargs);
        require(kres.exit_code == 0, "KTX2 manifest inspect failed: " + kres.stdout_str);
        Json kj = parseLastJson(kres.stdout_str);
        require(kj.at("asset_binding").asString() == "MANIFEST_VERIFIED", "KTX2 MANIFEST_VERIFIED missing");
        require(kj.at("real_render_inspect").at("channels").at("rgb_sha256").asString() == cap_direct.hashes.rgb_sha256,
                "KTX2 RGBA8 ground texture did not match PNG 0-bit identically!");

        // Fallback mode (--assets omitted) on real GPU
        std::vector<std::string> fargs = {
            reify_bin, "inspect", "--game", plugin_so,
            "--tier", "T1", "--tick", "1", "--seed", "20261227",
            "--width", "640", "--height", "360", "--validate"
        };
        if (!shader_dir.empty()) { fargs.push_back("--shader-dir"); fargs.push_back(shader_dir); }
        const ProcOut fres = runCmd(fargs);
        require(fres.exit_code == 0, "GPU fallback inspect failed: " + fres.stdout_str);
        Json fj = parseLastJson(fres.stdout_str);
        require(fj.at("asset_binding").asString() == "FALLBACK_UNIT_CUBE",
                "Expected FALLBACK_UNIT_CUBE when --assets omitted on GPU");
        require(fj.at("real_render_inspect").at("channels").at("rgb_sha256").asString() != cap_direct.hashes.rgb_sha256,
                "Fallback unit cube RGB must differ from real Avocado+BoxTextured manifest!");

        std::cout << "[PASS 4/5] KTX2 RGBA8 0-bit parity + explicit FALLBACK_UNIT_CUBE transparency\n";
    }

    // =========================================================================
    // Test 5: Zero Silent Drops (SubmissionLedger + Strict Fail-Closed Proofs)
    // =========================================================================
    auto runFaultMode = [&](const std::string& mode_name,
                            const std::string& expected_ledger_field,
                            const std::string& expected_first_reason,
                            int64_t expected_drop_count,
                            uint32_t max_inst_override = 2048u) {
        const fs::path cfg_p = work / (mode_name + ".cfg");
        writeTextFile(cfg_p, mode_name);
        std::vector<std::string> args = {
            reify_bin, "inspect",
            "--game", plugin_so,
            "--assets", manifest_path.string(),
            "--config", cfg_p.string(),
            "--max-instances", std::to_string(max_inst_override),
            "--tier", "T1", "--tick", "1", "--seed", "20261227",
            "--width", "320", "--height", "180", "--validate"
        };
        if (!shader_dir.empty()) { args.push_back("--shader-dir"); args.push_back(shader_dir); }
        const ProcOut out = runCmd(args);
        require(out.exit_code == 1,
                "Fault mode '" + mode_name + "' expected exit 1, got " + std::to_string(out.exit_code) +
                "\n" + out.stdout_str);
        Json j = parseLastJson(out.stdout_str);
        require(j.at("error_code").asString() == "SUBMISSION_LEDGER_DROPPED",
                "Fault mode '" + mode_name + "' expected SUBMISSION_LEDGER_DROPPED");
        const Json& lg = j.at("submission_ledger");
        require(lg.at(expected_ledger_field).asInt() == expected_drop_count,
                "Fault mode '" + mode_name + "' ledger." + expected_ledger_field + " mismatch: " + lg.dump());
        require(lg.at("first_error").at("reason").asString() == expected_first_reason,
                "Fault mode '" + mode_name + "' first_error.reason mismatch: " + lg.dump());
        const Json& rr2 = j.at("real_render_inspect");
        require(rr2.at("validation_errors").asInt() == 0 && rr2.at("validation_warnings").asInt() == 0,
                "Fault mode '" + mode_name + "' leaked Vulkan validation error/warning!");
    };

    runFaultMode("overflow65", "dropped_instance_cap",         "INSTANCE_CAP_EXCEEDED", 1, 64u);
    runFaultMode("bad_mesh",   "dropped_invalid_mesh",         "INVALID_MESH_ID",       1);
    runFaultMode("bad_mat",    "dropped_invalid_material",     "INVALID_MATERIAL_ID",   1);
    runFaultMode("nan_xform",  "dropped_non_finite_transform", "NON_FINITE_TRANSFORM",  1);
    runFaultMode("bad_ui_tex", "dropped_ui_tex_oob",           "UI_TEXTURE_SLOT_OOB",   1);

    // Explicit regression for unregistered mesh_id=1: manifest registers ONLY mesh_id=0,
    // plugin submits mesh_id=0 and mesh_id=1 -> MUST fail closed (exit 1, dropped_invalid_mesh=1,
    // offending_id=1, limit_or_size=1), NEVER silently drawn as fallback box with status ok!
    {
        const fs::path single_mesh_manifest = work / "single_mesh_manifest.json";
        writeTextFile(single_mesh_manifest, R"JSON({
  "schema": "reify.scene_manifest/1",
  "meshes": [
    {"id": 0, "name": "ground_only", "source": "procedural", "preset": "plane", "size": [8.0, 1.0, 8.0], "default_material_id": 0}
  ],
  "ui_textures": [
    {"slot": 1, "name": "ui_badge", "path": "assets/ui_badge.png"}
  ]
})JSON");
        const fs::path cfg_p = work / "unreg_mesh1.cfg";
        writeTextFile(cfg_p, "unreg_mesh1");
        std::vector<std::string> uargs = {
            reify_bin, "inspect",
            "--game", plugin_so,
            "--assets", single_mesh_manifest.string(),
            "--config", cfg_p.string(),
            "--tier", "T1", "--tick", "1", "--seed", "20261227",
            "--width", "320", "--height", "180", "--validate"
        };
        if (!shader_dir.empty()) { uargs.push_back("--shader-dir"); uargs.push_back(shader_dir); }
        const ProcOut uout = runCmd(uargs);
        require(uout.exit_code == 1,
                "Unregistered mesh_id=1 must fail closed with exit 1, got " + std::to_string(uout.exit_code) +
                "\n" + uout.stdout_str);
        Json uj = parseLastJson(uout.stdout_str);
        require(uj.at("error_code").asString() == "SUBMISSION_LEDGER_DROPPED",
                "Unregistered mesh_id=1 expected SUBMISSION_LEDGER_DROPPED, got: " + uj.dump());
        const Json& ulg = uj.at("submission_ledger");
        require(ulg.at("submitted_3d").asInt() == 2 && ulg.at("accepted_3d").asInt() == 1 &&
                ulg.at("dropped_invalid_mesh").asInt() == 1,
                "Unregistered mesh_id=1 expected 2 submitted / 1 accepted / 1 dropped_invalid_mesh: " + ulg.dump());
        require(ulg.at("first_error").at("reason").asString() == "INVALID_MESH_ID" &&
                ulg.at("first_error").at("offending_id").asInt() == 1 &&
                ulg.at("first_error").at("limit_or_size").asInt() == 1,
                "Unregistered mesh_id=1 first_error mismatch: " + ulg.dump());
        const Json& urr = uj.at("real_render_inspect");
        require(urr.at("validation_errors").asInt() == 0 && urr.at("validation_warnings").asInt() == 0,
                "Unregistered mesh_id=1 leaked Vulkan validation error/warning!");
    }

    // Corrupt GLB fail-closed (truncated 20-byte GLB -> exit 1, MANIFEST_ERROR, 0 fallback!)
    {
        const fs::path corrupt_glb = work / "corrupt_avocado.glb";
        {
            std::ifstream src(fs::path(samples_dir) / "Avocado.glb", std::ios::binary);
            char head[20]{};
            src.read(head, 20);
            std::ofstream dst(corrupt_glb, std::ios::binary | std::ios::trunc);
            dst.write(head, 20);
        }
        Json cm = Json::parseFile(manifest_path.string());
        cm["meshes"].asArray()[1]["path"] = corrupt_glb.string();
        const fs::path corrupt_manifest = work / "corrupt_glb_manifest.json";
        writeTextFile(corrupt_manifest, cm.dump(2) + "\n");

        std::vector<std::string> cargs = {
            reify_bin, "inspect", "--game", plugin_so, "--assets", corrupt_manifest.string(),
            "--tier", "T1", "--tick", "1", "--width", "320", "--height", "180", "--validate"
        };
        if (!shader_dir.empty()) { cargs.push_back("--shader-dir"); cargs.push_back(shader_dir); }
        const ProcOut cres = runCmd(cargs);
        require(cres.exit_code == 1, "Corrupt GLB must return exit 1, got " + std::to_string(cres.exit_code));
        Json cj2 = parseLastJson(cres.stdout_str);
        require(cj2.at("asset_binding").asString() == "MANIFEST_ERROR",
                "Corrupt GLB must report MANIFEST_ERROR (zero silent cube fallback)");
        require(cj2.at("error_code").asString() == "SCENE_MANIFEST_ASSET_LOAD_FAILED",
                "Corrupt GLB expected SCENE_MANIFEST_ASSET_LOAD_FAILED, got: " + cj2.dump());
    }

    // (P0-1 regression) Batched view render_batched_views() MUST enforce identical strict SubmissionLedger:
    //   1) 2,049 lights -> LIGHT_CAP_EXCEEDED (submitted=2049, dropped_light_cap=1)
    //   2) prev_transform[0] = NaN -> NON_FINITE_TRANSFORM (dropped_non_finite_transform=1)
    {
        ae::gfx::T1VulkanDevice vkDev;
        ae::gfx::T1DeviceConfig dcfg{};
        dcfg.enable_validation = true;
        dcfg.enable_swapchain  = false;
        std::string verr;
        require(vkDev.init(dcfg, verr), "P0-1 batched ledger VkDevice init failed: " + verr);

        ae::gfx::T1Renderer renderer;
        ae::gfx::T1RendererConfig rcfg{};
        rcfg.width             = 256u;
        rcfg.height            = 256u;
        rcfg.max_tier          = ae::gfx::QualityTier::T1;
        rcfg.active_tier       = ae::gfx::QualityTier::T1;
        rcfg.max_instances     = 16u;
        rcfg.strict_submission = true;
        if (!shader_dir.empty()) rcfg.shader_spv_dir = shader_dir;
        std::string rerr;
        require(renderer.init(vkDev, rcfg, rerr), "P0-1 batched ledger T1Renderer init failed: " + rerr);

        ae::gfx::T1PbrMaterial mat{};
        mat.base_color_factor[0] = 0.7f; mat.base_color_factor[1] = 0.7f;
        mat.base_color_factor[2] = 0.7f; mat.base_color_factor[3] = 1.0f;
        const uint32_t mid_mat = renderer.register_material(mat);
        std::vector<ae::gfx::ReifyVertex> verts;
        std::vector<uint32_t> indices;
        require(ae::verify::buildProceduralReifyMesh("unit_cube", {1.0f, 1.0f, 1.0f}, 1.0f, mid_mat, verts, indices),
                "P0-1: buildProceduralReifyMesh unit_cube failed");
        const uint32_t mid_mesh = renderer.register_static_mesh(
            verts.data(), static_cast<uint32_t>(verts.size()),
            indices.data(), static_cast<uint32_t>(indices.size()));

        ae::gfx::T1BatchedViewSpec vs{};
        vs.camera.width = 128u; vs.camera.height = 128u;
        vs.camera.position[2] = 3.0f; vs.camera.up[1] = 1.0f;
        vs.camera.fov_y_deg = 60.0f; vs.camera.aspect = 1.0f;
        vs.camera.z_near = 0.1f; vs.camera.z_far = 50.0f; vs.camera.exposure = 1.0f;
        vs.vp_x = 0u; vs.vp_y = 0u; vs.vp_w = 128u; vs.vp_h = 128u;
        vs.shade_mode = ae::gfx::T1_SHADE_MODE_PBR;
        std::vector<ae::gfx::T1BatchedViewSpec> views{vs};

        auto make_ident_inst = [&](uint32_t id) {
            AeFrameInstance3DV3 inst{};
            inst.instance_id = id;
            inst.mesh_id = mid_mesh;
            inst.material_id = mid_mat;
            inst.skin_pose_offset = ae::gfx::T1_INVALID_INDEX;
            inst.transform[0] = inst.transform[5] = inst.transform[10] = inst.transform[15] = 1.0f;
            inst.prev_transform[0] = inst.prev_transform[5] = inst.prev_transform[10] = inst.prev_transform[15] = 1.0f;
            return inst;
        };

        // Case A: 2,049 lights -> LIGHT_CAP_EXCEEDED
        {
            ae::gfx::T1FrameRecorder rec;
            AeFrameRecorderV3 tbl = rec.make_v3_table();
            const auto inst = make_ident_inst(1u);
            tbl.push_instance_3d(&rec, &inst);
            AeFrameLightV3 l{};
            l.light_type = 1u; l.color[0] = 1.0f; l.intensity = 1.0f; l.range = 5.0f; l.radius = 0.5f;
            for (uint32_t k = 0u; k < ae::gfx::T1_MAX_LIGHTS + 1u; ++k) {
                (void)tbl.push_light(&rec, &l);
            }
            ae::gfx::T1FrameStats st{};
            require(!renderer.render_batched_views(rec, views, false, st, nullptr),
                    "P0-1: render_batched_views MUST reject 2,049 lights under strict_submission");
            require(st.ledger.submitted_lights == ae::gfx::T1_MAX_LIGHTS + 1u &&
                    st.ledger.dropped_light_cap == 1u &&
                    st.ledger.first_error.reason == ae::gfx::SubmissionDropReason::LightCap,
                    "P0-1: render_batched_views light ledger mismatch");
        }

        // Case B: prev_transform[0] = NaN -> NON_FINITE_TRANSFORM
        {
            ae::gfx::T1FrameRecorder rec;
            AeFrameRecorderV3 tbl = rec.make_v3_table();
            auto inst = make_ident_inst(42u);
            inst.prev_transform[0] = std::numeric_limits<float>::quiet_NaN();
            tbl.push_instance_3d(&rec, &inst);
            ae::gfx::T1FrameStats st{};
            require(!renderer.render_batched_views(rec, views, false, st, nullptr),
                    "P0-1: render_batched_views MUST reject NaN prev_transform under strict_submission");
            require(st.ledger.dropped_non_finite_transform == 1u &&
                    st.ledger.first_error.reason == ae::gfx::SubmissionDropReason::NonFiniteTransform,
                    "P0-1: render_batched_views prev_transform NaN ledger mismatch");
        }

        require(vkDev.validation_error_count() == 0u && vkDev.validation_warning_count() == 0u,
                "P0-1 batched ledger validation errors/warnings != 0");
        renderer.shutdown();
        vkDev.shutdown();
    }

    std::cout << "[PASS 5/5] Zero silent drops verified (overflow65/bad_mesh/bad_mat/nan_xform/bad_ui_tex/corrupt_glb/batched_lights_2049/batched_prev_nan) + 0 ValErr\n";
}
#endif

} // namespace

int main(int argc, char** argv) {
    if (argc < 3) {
        std::cerr << "Usage: ae_c02_scene_manifest_ledger_test <reify_bin> <game_c02_manifest.so>"
                     " [--samples-dir <dir>] [--font <ttf>] [--shader-dir <dir>] [--out <dir>] [--require-gpu]\n";
        return 2;
    }
    const std::string reify_bin = argv[1];
    const std::string plugin_so = argv[2];
    std::string samples_arg;
    std::string font_arg;
    std::string shader_arg;
    std::string out_arg;
    bool require_gpu = false;

    for (int i = 3; i < argc; ++i) {
        const std::string a = argv[i];
        if (a == "--samples-dir" && i + 1 < argc)     samples_arg = argv[++i];
        else if (a == "--font" && i + 1 < argc)       font_arg    = argv[++i];
        else if (a == "--shader-dir" && i + 1 < argc) shader_arg  = argv[++i];
        else if (a == "--out" && i + 1 < argc)        out_arg     = argv[++i];
        else if (a == "--require-gpu")                require_gpu = true;
    }

    const fs::path work = out_arg.empty()
        ? (fs::temp_directory_path() / ("reify_c02_test_" + std::to_string(::getpid())))
        : fs::path(out_arg);
    fs::remove_all(work);
    fs::create_directories(work);

    testCliCommandRegistry(reify_bin);
    testSceneManifestSchemaAndValidation(reify_bin, plugin_so, work);

#if defined(AE_C02_TEST_HAS_GFX) && defined(AE_C02_TEST_HAS_GEO) && defined(AE_C02_TEST_HAS_UI)
    runGpuTests(reify_bin, plugin_so, findSamplesDir(samples_arg), font_arg, shader_arg, work, require_gpu);
#else
    (void)samples_arg;
    (void)font_arg;
    (void)shader_arg;
    if (require_gpu) {
        require(false, "--require-gpu specified but test binary was built without ae_gfx/ae_geo/ae_ui");
    }
    std::cout << "[SKIP GPU] Built without ae_gfx/ae_geo/ae_ui; CPU proofs passed.\n";
#endif

    if (out_arg.empty()) fs::remove_all(work);
    std::cout << "[C02] ALL VERIFICATION CHECKS PASSED\n";
    return 0;
}
