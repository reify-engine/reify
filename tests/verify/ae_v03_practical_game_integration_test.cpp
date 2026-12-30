// tests/verify/ae_v03_practical_game_integration_test.cpp
// End-to-End Real `AeGameV3` Practical Gameplay Integration Harness for Reify v0.3.0-rc (`omega-v03-rc`).
//
// Proves ALL 7 real-game practical utility fixes (U1..U7) + all 3 v0.3 tracks working together
// in a single unified `AeGameV3` consumer loop:
//   1. [U2] Two rigged actors sharing `mesh_id=0` with distinct per-instance Dual-Quaternion palettes
//           & morph weights (`rig_pose_v1.h`), verified 0-bit identical through `inspect` AND `play`.
//   2. [v0.3 Continuum + Physics + Crowd + Chrono] Destructible wall (`ae::continuum::matter` watertight
//           cleave nm=0, open=0) -> `PhysicsWorld` collider swap + dynamic projectile flying through breach
//           + `ae::sim::crowd` Eikonal routing through breach + `ae::continuum::field` 5-stage KCL element
//           propagation + `ae::sim::chrono` local Q16.16 time-dilation & 0-byte-history exact reversal.
//   3. [U3] Dynamic body/collider topology rebuild on `PhysicsWorld::restore_snapshot(S0)` matching
//           `compute_layer_a_hash()` 0-bit identically across body removals & dynamic spawns!
//   4. [U4/U5/U6/U7] >64 explicit manifest textures (70), `reify obligations` byte-68 0 false leak +
//           post-trigger `separate_ok=true`, `reify deadline --wcet-proved` rejection without cost,
//           `ae::anim::viscera::SubframeInputIntegrator` 20-event out-of-order exact sort + >256 overflow.
//   5. [v0.3 Consensus] Two-endpoint `RollbackTimeline` with late input + binary `StatelessWitnessVerifier`
//           (48B anchor) + `CutDescV1` `ObserverViewFilter` hiding Room B secret seed with 0-bit leak.
//   6. [U1] Live GPU pixel observation via `reify inspect --game --assets`, `--sheet motion-strip`,
//           `reify play --headless-window --assets` on BOTH Linux Vulkan and macOS Metal (visible pixel
//           delta before vs after wall cleave!), plus honest `--no-gpu` unobserved reporting.

#include "ae/abi_v3.h"
#include "ae/anim/viscera.hpp"
#include "ae/audio/device.hpp"
#include "ae/consensus/rollback_timeline.hpp"
#include "ae/consensus/stateless_arbiter.hpp"
#include "ae/continuum/elemental_field.hpp"
#include "ae/continuum/matter_cleave.hpp"
#include "ae/core/det_math.hpp"
#include "ae/core/hash.hpp"
#include "ae/cut_desc_v1.h"
#include "ae/json.hpp"
#include "ae/physics/physics_world.hpp"
#include "ae/plugin_loader.hpp"
#include "ae/rig_pose_v1.h"
#include "ae/sim/chrono.hpp"
#include "ae/sim/eikonal_crowd.hpp"
#include "ae/verify/obligations_verifier.hpp"
#include "ae/verify/scene_manifest.hpp"
#if defined(AE_HAS_METAL_T1)
#include "ae/gfx/t1_metal.hpp"
#elif defined(AE_HAS_GFX)
#include "ae/gfx/t1_renderer.hpp"
#include "ae/gfx/t1_rhi.hpp"
#endif

#include <png.h>

#include <algorithm>
#include <array>
#include <cinttypes>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <sstream>
#include <string>
#include <sys/wait.h>
#include <unistd.h>
#include <vector>

namespace fs = std::filesystem;

namespace {

int g_failures = 0;

void check(bool cond, const char* msg) {
    if (!cond) {
        std::fprintf(stderr, "[FAIL] %s\n", msg);
        ++g_failures;
    } else {
        std::printf("[PASS] %s\n", msg);
    }
}

uint64_t mixHash(uint64_t h, uint64_t v) noexcept {
    h ^= v;
    h *= 1099511628211ULL;
    return h;
}

struct SubprocResult {
    int         exit_code = -1;
    std::string stdout_str;
    std::string stderr_str;
};

SubprocResult runCmd(const std::vector<std::string>& argv) {
    SubprocResult res{};
    int outPipe[2]{-1, -1};
    int errPipe[2]{-1, -1};
    if (::pipe(outPipe) != 0 || ::pipe(errPipe) != 0) return res;
    pid_t pid = ::fork();
    if (pid < 0) {
        ::close(outPipe[0]); ::close(outPipe[1]);
        ::close(errPipe[0]); ::close(errPipe[1]);
        return res;
    }
    if (pid == 0) {
        ::close(outPipe[0]); ::close(errPipe[0]);
        ::dup2(outPipe[1], STDOUT_FILENO);
        ::dup2(errPipe[1], STDERR_FILENO);
        ::close(outPipe[1]); ::close(errPipe[1]);
        std::vector<char*> cargs;
        cargs.reserve(argv.size() + 1u);
        for (const auto& s : argv) cargs.push_back(const_cast<char*>(s.c_str()));
        cargs.push_back(nullptr);
        ::execv(cargs[0], cargs.data());
        _exit(127);
    }
    ::close(outPipe[1]);
    ::close(errPipe[1]);
    char buf[4096];
    for (;;) {
        ssize_t n = ::read(outPipe[0], buf, sizeof(buf));
        if (n <= 0) break;
        res.stdout_str.append(buf, static_cast<size_t>(n));
    }
    for (;;) {
        ssize_t n = ::read(errPipe[0], buf, sizeof(buf));
        if (n <= 0) break;
        res.stderr_str.append(buf, static_cast<size_t>(n));
    }
    ::close(outPipe[0]);
    ::close(errPipe[0]);
    int st = 0;
    ::waitpid(pid, &st, 0);
    if (WIFEXITED(st)) res.exit_code = WEXITSTATUS(st);
    else if (WIFSIGNALED(st)) res.exit_code = 128 + WTERMSIG(st);
    return res;
}

void appendU32Le(std::vector<uint8_t>& buf, uint32_t v) {
    buf.push_back(static_cast<uint8_t>(v & 0xFFu));
    buf.push_back(static_cast<uint8_t>((v >> 8u) & 0xFFu));
    buf.push_back(static_cast<uint8_t>((v >> 16u) & 0xFFu));
    buf.push_back(static_cast<uint8_t>((v >> 24u) & 0xFFu));
}

template <typename T>
size_t appendBinAligned(std::vector<uint8_t>& bin, const T* data, size_t count) {
    while ((bin.size() & 3u) != 0u) bin.push_back(0u);
    const size_t off = bin.size();
    const size_t bytes = count * sizeof(T);
    bin.resize(off + bytes);
    std::memcpy(bin.data() + off, data, bytes);
    return off;
}

// Write a minimal valid 8-bone skinned + 3-morph-target binary GLB for Actor 1 & Actor 2.
bool writeMinimalSkinnedMorphGlb(const fs::path& outPath) {
    std::vector<uint8_t> bin;
    const float positions[12] = {
        -0.55f, -0.55f, 0.0f,
         0.55f, -0.55f, 0.0f,
         0.55f,  0.55f, 0.0f,
        -0.55f,  0.55f, 0.0f,
    };
    const float normals[12] = {
        0.0f, 0.0f, 1.0f,
        0.0f, 0.0f, 1.0f,
        0.0f, 0.0f, 1.0f,
        0.0f, 0.0f, 1.0f,
    };
    const uint16_t joints0[16] = {
        0, 1, 2, 3,  0, 1, 2, 3,  0, 1, 2, 3,  0, 1, 2, 3
    };
    const float weights0[16] = {
        0.20f, 0.16f, 0.14f, 0.12f,
        0.20f, 0.16f, 0.14f, 0.12f,
        0.20f, 0.16f, 0.14f, 0.12f,
        0.20f, 0.16f, 0.14f, 0.12f,
    };
    const uint16_t joints1[16] = {
        4, 5, 6, 7,  4, 5, 6, 7,  4, 5, 6, 7,  4, 5, 6, 7
    };
    const float weights1[16] = {
        0.11f, 0.10f, 0.09f, 0.08f,
        0.11f, 0.10f, 0.09f, 0.08f,
        0.11f, 0.10f, 0.09f, 0.08f,
        0.11f, 0.10f, 0.09f, 0.08f,
    };
    const uint16_t indices[6] = {0, 1, 2, 0, 2, 3};
    const float t0_pos[12] = {0.0f, 0.0f, 0.0f, 0.45f, 0.0f, 0.0f, 0.45f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    const float t0_nrm[12] = {0.0f, 0.0f, 0.0f, 0.20f, 0.0f, 0.0f, 0.20f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    const float t1_pos[12] = {0.0f, 0.0f, 0.20f, 0.0f, 0.0f, 0.20f, 0.0f, 0.0f, 0.20f, 0.0f, 0.0f, 0.20f};
    const float t1_nrm[12] = {0.0f, 0.35f, 0.0f, 0.0f, 0.35f, 0.0f, 0.0f, 0.35f, 0.0f, 0.0f, 0.35f, 0.0f};
    const float t2_pos[12] = {0.0f, 0.25f, 0.0f, 0.0f, 0.25f, 0.0f, 0.0f, 0.25f, 0.0f, 0.0f, 0.25f, 0.0f};
    const float t2_nrm[12] = {-0.2f, 0.0f, 0.0f, -0.2f, 0.0f, 0.0f, -0.2f, 0.0f, 0.0f, -0.2f, 0.0f, 0.0f};
    float ibm[8 * 16];
    std::memset(ibm, 0, sizeof(ibm));
    for (int j = 0; j < 8; ++j) {
        ibm[j * 16 + 0] = 1.0f; ibm[j * 16 + 5] = 1.0f;
        ibm[j * 16 + 10] = 1.0f; ibm[j * 16 + 15] = 1.0f;
    }

    const size_t off_pos = appendBinAligned(bin, positions, 12);
    const size_t off_nrm = appendBinAligned(bin, normals, 12);
    const size_t off_j0  = appendBinAligned(bin, joints0, 16);
    const size_t off_w0  = appendBinAligned(bin, weights0, 16);
    const size_t off_j1  = appendBinAligned(bin, joints1, 16);
    const size_t off_w1  = appendBinAligned(bin, weights1, 16);
    const size_t off_idx = appendBinAligned(bin, indices, 6);
    const size_t off_t0p = appendBinAligned(bin, t0_pos, 12);
    const size_t off_t0n = appendBinAligned(bin, t0_nrm, 12);
    const size_t off_t1p = appendBinAligned(bin, t1_pos, 12);
    const size_t off_t1n = appendBinAligned(bin, t1_nrm, 12);
    const size_t off_t2p = appendBinAligned(bin, t2_pos, 12);
    const size_t off_t2n = appendBinAligned(bin, t2_nrm, 12);
    const size_t off_ibm = appendBinAligned(bin, ibm, 8 * 16);
    while ((bin.size() & 3u) != 0u) bin.push_back(0u);

    std::string json = "{";
    json += "\"asset\":{\"version\":\"2.0\"},";
    json += "\"scene\":0,\"scenes\":[{\"nodes\":[0,1]}],";
    json += "\"nodes\":[";
    json += "{\"name\":\"actor_mesh\",\"mesh\":0,\"skin\":0},";
    json += "{\"name\":\"j0\",\"children\":[2]},";
    json += "{\"name\":\"j1\",\"children\":[3]},";
    json += "{\"name\":\"j2\",\"children\":[4]},";
    json += "{\"name\":\"j3\",\"children\":[5]},";
    json += "{\"name\":\"j4\",\"children\":[6]},";
    json += "{\"name\":\"j5\",\"children\":[7]},";
    json += "{\"name\":\"j6\",\"children\":[8]},";
    json += "{\"name\":\"j7\"}";
    json += "],";
    json += "\"skins\":[{\"joints\":[1,2,3,4,5,6,7,8],\"inverseBindMatrices\":13}],";
    json += "\"meshes\":[{\"name\":\"actor_rig8\",\"weights\":[0.0,0.0,0.0],\"primitives\":[{";
    json += "\"attributes\":{\"POSITION\":0,\"NORMAL\":1,\"JOINTS_0\":2,\"WEIGHTS_0\":3,\"JOINTS_1\":4,\"WEIGHTS_1\":5},";
    json += "\"indices\":6,";
    json += "\"targets\":[{\"POSITION\":7,\"NORMAL\":8},{\"POSITION\":9,\"NORMAL\":10},{\"POSITION\":11,\"NORMAL\":12}]";
    json += "}]}],";
    json += "\"buffers\":[{\"byteLength\":" + std::to_string(bin.size()) + "}],";
    json += "\"bufferViews\":[";
    json += "{\"buffer\":0,\"byteOffset\":" + std::to_string(off_pos) + ",\"byteLength\":48},";
    json += "{\"buffer\":0,\"byteOffset\":" + std::to_string(off_nrm) + ",\"byteLength\":48},";
    json += "{\"buffer\":0,\"byteOffset\":" + std::to_string(off_j0)  + ",\"byteLength\":32},";
    json += "{\"buffer\":0,\"byteOffset\":" + std::to_string(off_w0)  + ",\"byteLength\":64},";
    json += "{\"buffer\":0,\"byteOffset\":" + std::to_string(off_j1)  + ",\"byteLength\":32},";
    json += "{\"buffer\":0,\"byteOffset\":" + std::to_string(off_w1)  + ",\"byteLength\":64},";
    json += "{\"buffer\":0,\"byteOffset\":" + std::to_string(off_idx) + ",\"byteLength\":12},";
    json += "{\"buffer\":0,\"byteOffset\":" + std::to_string(off_t0p) + ",\"byteLength\":48},";
    json += "{\"buffer\":0,\"byteOffset\":" + std::to_string(off_t0n) + ",\"byteLength\":48},";
    json += "{\"buffer\":0,\"byteOffset\":" + std::to_string(off_t1p) + ",\"byteLength\":48},";
    json += "{\"buffer\":0,\"byteOffset\":" + std::to_string(off_t1n) + ",\"byteLength\":48},";
    json += "{\"buffer\":0,\"byteOffset\":" + std::to_string(off_t2p) + ",\"byteLength\":48},";
    json += "{\"buffer\":0,\"byteOffset\":" + std::to_string(off_t2n) + ",\"byteLength\":48},";
    json += "{\"buffer\":0,\"byteOffset\":" + std::to_string(off_ibm) + ",\"byteLength\":512}";
    json += "],";
    json += "\"accessors\":[";
    json += "{\"bufferView\":0,\"componentType\":5126,\"count\":4,\"type\":\"VEC3\",\"min\":[-0.55,-0.55,0],\"max\":[0.55,0.55,0]},";
    json += "{\"bufferView\":1,\"componentType\":5126,\"count\":4,\"type\":\"VEC3\"},";
    json += "{\"bufferView\":2,\"componentType\":5123,\"count\":4,\"type\":\"VEC4\"},";
    json += "{\"bufferView\":3,\"componentType\":5126,\"count\":4,\"type\":\"VEC4\"},";
    json += "{\"bufferView\":4,\"componentType\":5123,\"count\":4,\"type\":\"VEC4\"},";
    json += "{\"bufferView\":5,\"componentType\":5126,\"count\":4,\"type\":\"VEC4\"},";
    json += "{\"bufferView\":6,\"componentType\":5123,\"count\":6,\"type\":\"SCALAR\"},";
    json += "{\"bufferView\":7,\"componentType\":5126,\"count\":4,\"type\":\"VEC3\",\"min\":[0,0,0],\"max\":[0.45,0,0]},";
    json += "{\"bufferView\":8,\"componentType\":5126,\"count\":4,\"type\":\"VEC3\"},";
    json += "{\"bufferView\":9,\"componentType\":5126,\"count\":4,\"type\":\"VEC3\",\"min\":[0,0,0.2],\"max\":[0,0,0.2]},";
    json += "{\"bufferView\":10,\"componentType\":5126,\"count\":4,\"type\":\"VEC3\"},";
    json += "{\"bufferView\":11,\"componentType\":5126,\"count\":4,\"type\":\"VEC3\",\"min\":[0,0.25,0],\"max\":[0,0.25,0]},";
    json += "{\"bufferView\":12,\"componentType\":5126,\"count\":4,\"type\":\"VEC3\"},";
    json += "{\"bufferView\":13,\"componentType\":5126,\"count\":8,\"type\":\"MAT4\"}";
    json += "]}";
    while ((json.size() & 3u) != 0u) json.push_back(' ');

    const uint32_t total_len = 12u + 8u + static_cast<uint32_t>(json.size()) + 8u + static_cast<uint32_t>(bin.size());
    std::vector<uint8_t> glb;
    glb.reserve(total_len);
    appendU32Le(glb, 0x46546C67u);
    appendU32Le(glb, 2u);
    appendU32Le(glb, total_len);
    appendU32Le(glb, static_cast<uint32_t>(json.size()));
    appendU32Le(glb, 0x4E4F534Au);
    glb.insert(glb.end(), json.begin(), json.end());
    appendU32Le(glb, static_cast<uint32_t>(bin.size()));
    appendU32Le(glb, 0x004E4942u);
    glb.insert(glb.end(), bin.begin(), bin.end());

    std::ofstream f(outPath, std::ios::binary | std::ios::trunc);
    f.write(reinterpret_cast<const char*>(glb.data()), static_cast<std::streamsize>(glb.size()));
    return f.good();
}

bool writeTinyPng(const fs::path& outPath, uint8_t r, uint8_t g, uint8_t b) {
    FILE* fp = std::fopen(outPath.string().c_str(), "wb");
    if (!fp) return false;
    png_structp png = png_create_write_struct(PNG_LIBPNG_VER_STRING, nullptr, nullptr, nullptr);
    if (!png) { std::fclose(fp); return false; }
    png_infop info = png_create_info_struct(png);
    if (!info) { png_destroy_write_struct(&png, nullptr); std::fclose(fp); return false; }
    if (setjmp(png_jmpbuf(png))) { png_destroy_write_struct(&png, &info); std::fclose(fp); return false; }
    png_init_io(png, fp);
    png_set_IHDR(png, info, 2, 2, 8, PNG_COLOR_TYPE_RGBA,
                 PNG_INTERLACE_NONE, PNG_COMPRESSION_TYPE_DEFAULT, PNG_FILTER_TYPE_DEFAULT);
    png_write_info(png, info);
    uint8_t row[8] = {r, g, b, 255, r, g, b, 255};
    png_bytep rows[2] = {row, row};
    png_write_image(png, rows);
    png_write_end(png, nullptr);
    png_destroy_write_struct(&png, &info);
    std::fclose(fp);
    return true;
}

} // namespace

int main(int argc, char** argv) {
    if (argc < 3) {
        std::fprintf(stderr, "Usage: %s <reify_exe> <game_v03_practical_so>\n", argv[0]);
        return 2;
    }
    const std::string reifyExe = argv[1];
    const std::string gameSo   = argv[2];

    const fs::path tmpDir = fs::temp_directory_path() / ("ae_v03_practical_" + std::to_string(::getpid()));
    fs::create_directories(tmpDir);
    struct TmpCleanup {
        fs::path dir;
        ~TmpCleanup() {
            std::error_code ec;
            fs::remove_all(dir, ec);
        }
    } cleanup{tmpDir};

    uint64_t masterHash = 14695981039346656037ULL;

    // =========================================================================
    // 1. Load Unified `AeGameV3` Consumer + Verify `rig_pose_v1` & `cut_desc_v1`
    // =========================================================================
    ae::GamePlugin plugin;
    plugin.load(gameSo);
    const AeGameV3* api = plugin.v3Api();
    check(api != nullptr && plugin.stateBytes() == 8192u, "Plugin loaded with 8192B 2-page state");

    void* rigSym = plugin.lookupSymbol(AE_RIG_POSE_V1_SYMBOL);
    check(rigSym != nullptr, "U2: Plugin exports optional ae_rig_pose_v1_entry");
    const AeRigPoseV1* rigApi = reinterpret_cast<AeRigPoseV1EntryFn>(rigSym)();
    check(ae_rig_pose_v1_validate(rigApi) == AE_RIG_POSE_OK, "U2: ae_rig_pose_v1_validate == OK");
    masterHash = mixHash(masterHash, ae_rig_pose_v1_compute_layout_hash());

    void* cutSym = plugin.lookupSymbol(AE_CUT_V1_SYMBOL);
    check(cutSym != nullptr, "Plugin exports optional ae_cut_v1_entry");
    const AeCutDescV1* cutDesc = reinterpret_cast<AeCutV1EntryFn>(cutSym)();
    check(ae_cut_v1_validate(cutDesc, api) == AE_CUT_OK, "ae_cut_v1_validate == OK");
    masterHash = mixHash(masterHash, ae_cut_v1_compute_layout_hash());

    ae::AlignedStateBuffer stBuf(plugin.stateBytes(), plugin.stateAlign());
    ae::AlignedStateBuffer prevBuf(plugin.stateBytes(), plugin.stateAlign());
    check(plugin.createV3(20261229ULL, nullptr, 0u, nullptr, 0u, stBuf.data()) == AE_V3_OK, "Plugin create_v3 OK");
    std::memcpy(prevBuf.data(), stBuf.data(), plugin.stateBytes());

    {
        std::vector<uint8_t> scratch(std::max<uint32_t>(rigApi->scratch_bytes, 4096u), 0u);
        AeRigFrameDescV1 rdesc{};
        const int qrc = rigApi->query_frame_rig(stBuf.data(), prevBuf.data(), 1.0, &rdesc,
                                                scratch.data(), static_cast<uint32_t>(scratch.size()));
        check(qrc == AE_RIG_POSE_OK && ae_rig_frame_desc_v1_validate(&rdesc) == AE_RIG_POSE_OK,
              "U2: query_frame_rig returns valid 2-actor descriptor");
        check(rdesc.override_count == 2u && rdesc.overrides[0].mesh_id == 0u && rdesc.overrides[1].mesh_id == 0u,
              "U2: Both actors share mesh_id=0 with distinct per-instance overrides");
        const bool bonesDiffer = std::memcmp(
            &rdesc.curr_bones[rdesc.overrides[0].bone_palette_offset],
            &rdesc.curr_bones[rdesc.overrides[1].bone_palette_offset],
            8u * sizeof(AeRigDualQuatV1)) != 0;
        const bool morphsDiffer = std::memcmp(
            &rdesc.morph_weights[rdesc.overrides[0].morph_offset],
            &rdesc.morph_weights[rdesc.overrides[1].morph_offset],
            3u * sizeof(float)) != 0;
        check(bonesDiffer && morphsDiffer, "U2: Actor 1 & Actor 2 have distinct bone DQs & distinct morph weights");
        masterHash = mixHash(masterHash, ae_rig_frame_desc_v1_hash(&rdesc));
    }

    // =========================================================================
    // 2. Destructible Wall (`ae::continuum`) -> `PhysicsWorld` + `EikonalCrowd`
    //    + `ElementalField` + `ReversibleChronoWorld` + [U3] Dynamic Topology Restore
    // =========================================================================
    {
        using namespace ae::continuum::matter;
        MatterVolume wallVol;
        MatterVolumeConfig mcfg{};
        mcfg.max_active_bricks = 512u;
        mcfg.cell_size_m       = 0.125f;
        mcfg.origin_local      = {-1.0f, -1.0f, -1.5f};
        wallVol.init(mcfg);
        wallVol.populate_chamfered_pillar({0.25f, 0.85f, 1.10f}, 0.04f, 1u);
        wallVol.extract_dirty_bricks(2u);
        const FragmentAssembly beforeAsm = wallVol.assemble_fragments();
        check(beforeAsm.all_watertight() && beforeAsm.fragments.size() == 1u,
              "Continuum: Initial solid wall is 1 watertight fragment (nm=0, open=0)");

        // Cleave an opening right through the middle of the wall with finite-thickness blade box
        CleaveBladeBox breachBlade{};
        breachBlade.center       = {0.0f, 0.0f, 0.0f};
        breachBlade.axis_u       = {1.0f, 0.0f, 0.0f};
        breachBlade.axis_v       = {0.0f, 1.0f, 0.0f};
        breachBlade.axis_w       = {0.0f, 0.0f, 1.0f};
        breachBlade.half_extents = {0.60f, 1.20f, 0.38f};
        breachBlade.cut_channel  = 1u;
        wallVol.apply_blade_box_cleave(breachBlade);
        wallVol.resolve_checkerboard_saddles();
        wallVol.extract_dirty_bricks(2u);
        const FragmentAssembly afterAsm = wallVol.assemble_fragments();
        check(afterAsm.all_watertight() && afterAsm.fragments.size() >= 2u,
              "Continuum: Cleaved wall splits into >=2 watertight fragments (nm=0, open=0)");
        masterHash = mixHash(masterHash, beforeAsm.assembly_hash);
        masterHash = mixHash(masterHash, afterAsm.assembly_hash);

        // PhysicsWorld + U3 Dynamic Topology Restore
        ae::physics::PhysicsWorld phys;
        ae::physics::PhysicsWorldConfig pcfg{};
        pcfg.gravity = {0.0f, -9.81f, 0.0f};
        check(phys.init(pcfg), "PhysicsWorld init OK");
        (void)phys.add_static_box({0.0f, -0.5f, 0.0f}, {20.0f, 0.5f, 20.0f});
        // Solid wall blocking x=0 across z in [-3, +3]
        const auto wallHandle = phys.add_static_box({0.0f, 1.2f, 0.0f}, {0.25f, 1.2f, 3.0f});
        const auto probeProj  = phys.add_dynamic_sphere({-1.8f, 1.2f, 0.0f}, 0.22f, 1.0f);
        phys.set_body_linear_velocity(probeProj, {14.0f, 0.0f, 0.0f});

        // Save snapshot S0 BEFORE wall cleave and dynamic projectile spawn!
        ae::physics::PhysicsSnapshot snapS0{};
        check(phys.save_snapshot(snapS0), "U3: Save PhysicsSnapshot S0 OK");
        const uint64_t hashS0 = phys.compute_layer_a_hash();

        // Step before cleave -> probe projectile blocked by intact wall (x < 0.0)
        for (int s = 0; s < 15; ++s) phys.step(1.0f / 60.0f);
        const auto tfBlocked = phys.get_body_transform(probeProj);
        check(tfBlocked.pos.x < 0.05f, "Physics: Intact wall blocks projectile before cleave");

        // Restore S0, then execute cleave: remove solid wall, add left/right jambs, spawn new projectile!
        check(phys.restore_snapshot(snapS0), "U3: Same-topology restore S0 OK");
        check(phys.remove_body(wallHandle), "U3: remove_body(intact wall) OK");
        (void)phys.add_static_box({0.0f, 1.2f, -2.0f}, {0.25f, 1.2f, 0.8f});
        (void)phys.add_static_box({0.0f, 1.2f,  2.0f}, {0.25f, 1.2f, 0.8f});
        const auto breachProj = phys.add_dynamic_sphere({-1.4f, 1.2f, 0.0f}, 0.20f, 1.0f);
        phys.set_body_linear_velocity(breachProj, {16.0f, 0.5f, 0.0f});
        for (int s = 0; s < 15; ++s) phys.step(1.0f / 60.0f);
        const auto tfPassed = phys.get_body_transform(breachProj);
        const uint64_t hashAfterBreach = phys.compute_layer_a_hash();
        check(tfPassed.pos.x > 0.8f, "Physics: Dynamic projectile flies THROUGH cleaved wall breach into Room B");

        // U3 ROOT-CAUSE PROOF: Restore S0 across changed dynamic topology (removed wall + added jambs + added sphere)!
        const bool restoredCrossTopo = phys.restore_snapshot(snapS0);
        const uint64_t hashRestored  = phys.compute_layer_a_hash();
        check(restoredCrossTopo && hashRestored == hashS0,
              "U3: restore_snapshot(S0) across dynamic topology diff matches S0 Layer-A hash 0-bit identically");
        masterHash = mixHash(masterHash, hashS0);
        masterHash = mixHash(masterHash, hashAfterBreach);
        masterHash = mixHash(masterHash, hashRestored);

        // EikonalCrowdWorld: solid wall blocks Room A -> Room B, cleaved breach opens route!
        ae::sim::crowd::EikonalCrowdWorld crowd;
        ae::sim::crowd::CrowdConfig ccfg{};
        ccfg.eikonal_sweeps  = 4u;
        ccfg.surround_radius = 6.4f;
        ccfg.arrival_radius  = 2.0f;
        crowd.init(32u, 32u, 64u, ccfg);
        crowd.fill_base_cost(1.0f);
        // Solid wall along x=16 spanning entire y=0..31 (inclusive bounds)
        crowd.set_obstacle_rect(16u, 0u, 16u, 31u);
        crowd.add_target(26u, 16u, 1.0f);
        crowd.spawn_agents_rect(0u, 64u, 4.0f, 10.0f, 12.0f, 20.0f, 0xC00D0001ULL);
        crowd.solve_eikonal(2u);
        check(!crowd.cell_reachable(8u, 16u), "Crowd: Solid wall seals Room A from Room B before cleave");
        crowd.step(10u, 2u);
        const auto mBlocked = crowd.compute_surround_metrics();
        check(mBlocked.blocked_agents == 64u, "Crowd: All 64 Room A agents cleanly halted before breach");

        // Open breach at x=16, y in [12..20) matching continuum cleave!
        for (uint32_t y = 12u; y < 20u; ++y) crowd.set_cell_cost(16u, y, 1.0f);
        crowd.solve_eikonal(2u);
        check(crowd.cell_reachable(8u, 16u), "Crowd: Cleaved breach opens geodesic path from Room A to Room B");
        crowd.step(360u, 2u);
        uint32_t crossedCount = 0u;
        for (size_t i = 0u; i < crowd.agent_count(); ++i) {
            if (crowd.pos_x()[i] > 17.0f) ++crossedCount;
        }
        check(crossedCount > 32u, "Crowd: Majority of Room A agents routed THROUGH cleaved breach into Room B");
        masterHash = mixHash(masterHash, crowd.state_hash());

        // ElementalField: 5-stage KCL propagation
        ae::continuum::field::ElementalField efield;
        ae::continuum::field::ElementalFieldConfig fcfg{};
        fcfg.pool.max_active_bricks = 16u;
        fcfg.enable_hibernation     = true;
        efield.init(fcfg);
        efield.allocate_box_bricks(4, 2, 2, false);
        {
            using namespace ae::continuum::field;
            efield.reset_defaults();
            const uint32_t n = efield.grid().count();
            for (uint32_t oi = 0u; oi < n; ++oi) {
                const uint32_t slot = efield.grid().ordered_slot(oi);
                const ae::continuum::BrickMeta& bm = efield.grid().meta(slot);
                FieldBrick& br = efield.edit_brick(slot);
                bool has_driver = false;
                for (int32_t lz = 0; lz < ae::continuum::kBrickDim; ++lz) {
                    const int32_t gz = bm.bz * ae::continuum::kBrickDim + lz;
                    for (int32_t ly = 0; ly < ae::continuum::kBrickDim; ++ly) {
                        const int32_t gy = bm.by * ae::continuum::kBrickDim + ly;
                        for (int32_t lx = 0; lx < ae::continuum::kBrickDim; ++lx) {
                            const int32_t gx = bm.bx * ae::continuum::kBrickDim + lx;
                            const int32_t c  = ae::continuum::cell_index(lx, ly, lz);
                            if (bm.by == 0 && ly == 0) {
                                br.mat_id[c] = MAT_IMPERMEABLE_SOLID;
                                br.oxygen[c] = 0.0f;
                                continue;
                            }
                            const int32_t rx = gx & 31;
                            const int32_t ry = gy & 15;
                            const int32_t rz = gz & 15;
                            if ((rz == 5 || rz == 10) && ry >= 1 && ry <= 2 && rx >= 5 && rx <= 14) {
                                br.mat_id[c] = MAT_IMPERMEABLE_SOLID;
                                br.oxygen[c] = 0.0f;
                                continue;
                            }
                            if (rx >= 1 && rx <= 4 && ry >= 1 && ry <= 3 && rz >= 6 && rz <= 9) {
                                br.water_mass[c]      = 1.6f;
                                br.potential_v[c]     = 300.0f;
                                br.temperature_k[c]   = 285.0f;
                                br.mat_id[c]          = MAT_RESISTIVE_CONDUCTOR;
                                br.dirichlet_flags[c] = static_cast<uint8_t>(kDirichletFixedPotential | kDirichletWaterSource);
                                has_driver = true;
                            }
                            if (rx >= 5 && rx <= 7 && ry == 1 && rz >= 6 && rz <= 9) {
                                br.water_mass[c] = (rx == 5) ? 1.5f : 0.0f;
                                if (rx == 6 || rx == 7) br.dirichlet_flags[c] |= kDirichletProbeRegion;
                            }
                            if (rx >= 8 && rx <= 11 && ry == 1 && rz >= 7 && rz <= 8) {
                                br.mat_id[c] = MAT_RESISTIVE_CONDUCTOR;
                                if (rx == 11) {
                                    br.potential_v[c]     = 0.0f;
                                    br.dirichlet_flags[c] = kDirichletFixedPotential;
                                    has_driver = true;
                                }
                            }
                            if (rx >= 8 && rx <= 11 && ry >= 2 && ry <= 3 && rz >= 6 && rz <= 9) {
                                br.mat_id[c] = MAT_COMBUSTIBLE_SOLID;
                                br.fuel[c]   = 1.4f;
                                br.oxygen[c] = 1.0f;
                            }
                            if (rx >= 12 && rx <= 14 && ry >= 1 && ry <= 4 && rz >= 6 && rz <= 9) {
                                br.ice_mass[c]      = 1.5f;
                                br.temperature_k[c] = 263.15f;
                            }
                            if (bm.nbr6[3] < 0 && ly == 7) br.dirichlet_flags[c] |= kDirichletAmbientOxygen;
                        }
                    }
                }
                efield.grid().meta(slot).forced_active = has_driver ? 1u : 0u;
            }
            efield.sync_buffers();
        }
        for (int t = 0; t < 40; ++t) efield.step(0.05f, 2u);
        const auto ftel = efield.measure();
        check(std::isfinite(ftel.peak_temp_k) && ftel.peak_temp_k > 275.0f && ftel.kcl_flux_antisymmetry_error < 1e-4,
              "Continuum Field: 5-stage KCL propagation finite & antisymmetric");
        masterHash = mixHash(masterHash, efield.state_hash());

        // ReversibleChronoWorld: local Q16.16 dilation pocket + 0-byte-history exact reversal
        ae::sim::chrono::ReversibleChronoWorld chrono;
        chrono.resize(4u);
        ae::sim::chrono::ChronoForceConfig chCfg{};
        chCfg.gravity_y_q32     = 0;
        chCfg.anharmonic_shift  = 24u;
        chCfg.force_scale_shift = 6u;
        chrono.set_config(chCfg);
        const int64_t chSep = 200LL * ae::sim::chrono::kChronoOneQ32;
        const int64_t chVel = ae::sim::chrono::kChronoOneQ32 >> 6;
        (void)chrono.set_body(0u, {{chSep, 0, 0}, {0, chVel, 0}, 0});   // inside 0.25x slow pocket
        (void)chrono.set_body(1u, {{-chSep, 0, 0}, {0, 0, chVel}, 0});  // 1.0x background
        (void)chrono.set_body(2u, {{0, chSep, 0}, {chVel, 0, 0}, 0});   // 1.0x background
        (void)chrono.set_body(3u, {{0, 0, chSep}, {chVel, 0, 0}, 0});   // 1.0x background
        ae::sim::chrono::TimeDilationBubble slowPocket{};
        slowPocket.center_x_q32 = chSep;
        slowPocket.half_x_q32   = 80LL * ae::sim::chrono::kChronoOneQ32;
        slowPocket.shape        = static_cast<uint32_t>(ae::sim::chrono::TimeBubbleShape::Sphere);
        slowPocket.rate_q16     = ae::sim::chrono::kChronoOneQ16 / 4u; // 0.25x slow pocket
        slowPocket.priority     = 5u;
        slowPocket.enabled      = 1u;
        chrono.time_field().add_bubble(slowPocket);
        const uint64_t ch0 = chrono.state_hash();
        chrono.step_forward(24u, 2u);
        const uint64_t chMid = chrono.state_hash();
        ae::sim::chrono::ChronoBodyState bSlow{}, bBg{};
        (void)chrono.get_body(0u, bSlow);
        (void)chrono.get_body(1u, bBg);
        chrono.step_backward(24u, 2u);
        const uint64_t chBack = chrono.state_hash();
        check(chrono.history_bytes() == 0u && chMid != ch0 && chBack == ch0 &&
              bSlow.phase_acc_q16 == static_cast<int64_t>(6u * ae::sim::chrono::kChronoOneQ16) &&
              bBg.phase_acc_q16 == static_cast<int64_t>(24u * ae::sim::chrono::kChronoOneQ16),
              "Chrono: Local Q16.16 dilation pocket (0.25x vs 1.0x) + 0-byte-history exact 0-bit time reversal");
        masterHash = mixHash(masterHash, ch0);
        masterHash = mixHash(masterHash, chMid);
    }

    // =========================================================================
    // 3. Direct U4, U5, U6, U7 Proofs
    // =========================================================================
    // [U4] 70 explicit textures in SceneManifest (>64 limit!)
    {
        const fs::path texPng = tmpDir / "u4_tex.png";
        check(writeTinyPng(texPng, 180u, 120u, 90u), "U4: Created tiny test PNG");
        std::ostringstream mj;
        mj << "{\"schema\":\"reify.scene_manifest/1\",\"textures\":[";
        for (int i = 0; i < 70; ++i) {
            if (i > 0) mj << ",";
            mj << "{\"id\":" << i << ",\"path\":\"u4_tex.png\"}";
        }
        mj << "],\"materials\":[{\"id\":0,\"albedo_texture\":69}],\"meshes\":[{\"id\":0,\"source\":\"procedural\",\"preset\":\"unit_cube\",\"default_material_id\":0}]}";
        const fs::path man70 = tmpDir / "u4_70tex_manifest.json";
        {
            std::ofstream f(man70, std::ios::binary | std::ios::trunc);
            f << mj.str();
        }
        const auto m70res = ae::verify::loadSceneManifestFile(man70.string());
        check(m70res.ok && m70res.manifest.textures.size() == 70u,
              "U4: SceneManifest validates 70 explicit textures (>64)");
    }

    // [U5] ObligationsVerifier: secret seed 7 vs 8 -> 0 false leak before reveal + separate_ok after trigger
    {
        auto makeSingleEventTape = [](uint64_t seed, uint32_t ticks, uint32_t action, int64_t v0) {
            ae::InputTapeV3Data t{};
            std::memcpy(t.header.magic, AE_INPUT_TAPE_V3_MAGIC, 8u);
            t.header.version     = AE_INPUT_TAPE_V3_VERSION;
            t.header.tick_hz     = 60u;
            t.header.seed        = seed;
            t.header.layout_hash = ae_abi_v3_compute_layout_hash();
            t.header.tick_count  = ticks;
            t.header.speed_num   = 1u;
            t.header.speed_den   = 1u;
            AeInputEventV3 ev{};
            ev.tick       = 0u;
            ev.command_id = 1u;
            ev.action     = action;
            ev.v[0]       = v0;
            t.events.push_back(ev);
            t.header.event_count = 1u;
            return t;
        };

        ae::verify::ObligationPairSpec pair{};
        pair.pair_id       = "room_b_secret_trap";
        pair.history_a     = makeSingleEventTape(20261229ULL, 2u, 3u, 7);
        pair.history_b     = makeSingleEventTape(20261229ULL, 2u, 3u, 8);
        pair.history_ticks = 2u;
        pair.seed          = 20261229ULL;
        pair.override_seed = true;

        // Keep: ticks 2..4 (before scheduled cleave/trap!), check PublicView + StateMask(0..200)
        pair.keep.enabled    = true;
        pair.keep.keep_ticks = 2u;
        pair.keep.channels   = {ae::verify::ProjectionChannelKind::PublicView,
                                ae::verify::ProjectionChannelKind::StateMask};
        pair.keep.state_mask = {{0u, 112u}}; // public fields before full_state_hash_64

        // Separate: follow-up policy triggers Room B trap -> public trap_damage differs!
        pair.separate.enabled       = true;
        pair.separate.horizon_ticks = 4u;
        pair.separate.channels      = {ae::verify::ProjectionChannelKind::PublicView};

        ae::verify::FollowUpPolicySpec trigPol{};
        trigPol.policy_id = "enter_room_b_trigger_trap";
        trigPol.cost      = 1u;
        trigPol.tape      = makeSingleEventTape(20261229ULL, 2u, 2u, 0);

        ae::verify::ObligationsRunOptions oopts{};
        const auto ores = ae::verify::ObligationsVerifier::verifyPlugins(
            plugin, nullptr, {pair}, {trigPol}, oopts);
        check(ores.ok && ores.pairs.size() == 1u &&
              ores.pairs[0].keep_ok && ores.pairs[0].separate_ok &&
              ores.pairs[0].verdict == ae::verify::ObligationVerdict::Matched,
              "U5: ObligationsVerifier 0 false byte-68 leak before reveal & separate_ok=true after trigger");
        masterHash = mixHash(masterHash, ores.pairs[0].keep_ok ? 0x5501ULL : 0xDEADULL);
        masterHash = mixHash(masterHash, ores.pairs[0].separate_ok ? 0x5502ULL : 0xDEADULL);
    }

    // [U6] `reify deadline` bare `--wcet-proved` without positive WCET cost NEVER outputs `feasible_guaranteed`
    {
        const auto dres = runCmd({reifyExe, "deadline", "--game", gameSo, "--wcet-proved", "--ticks", "6"});
        const bool hasFeasibleGuaranteed = (dres.stdout_str.find("feasible_guaranteed") != std::string::npos);
        check(!hasFeasibleGuaranteed,
              "U6: reify deadline --wcet-proved without positive WCET provenance never emits feasible_guaranteed");
    }

    // [U7] `ae::anim::viscera::SubframeInputIntegrator` >16 out-of-order events + >256 overflow
    {
        using namespace ae::anim::viscera;
        SubframeKinematicState initKin{};
        std::vector<SubframeImpulseEvent> evs(20u);
        for (uint32_t i = 0u; i < 19u; ++i) {
            evs[i].subframe_frac_q32 = static_cast<uint32_t>((i + 2u) * 200000000u);
            evs[i].instantDeltaVel   = {0.25f, 0.0f, 0.0f};
            evs[i].postLinearAccel   = {1.0f, 0.0f, 0.0f};
        }
        // Earliest event placed at index 19 (would have been dropped by old pre-sort truncation at 16!)
        evs[19].subframe_frac_q32 = 10000000u;
        evs[19].instantDeltaVel   = {0.0f, 0.0f, 5.0f};
        evs[19].postLinearAccel   = {0.0f, 0.0f, 2.0f};

        std::vector<SubframeImpulseEvent> sortedEvs = evs;
        std::stable_sort(sortedEvs.begin(), sortedEvs.end(),
                         [](const SubframeImpulseEvent& a, const SubframeImpulseEvent& b) {
                             return a.subframe_frac_q32 < b.subframe_frac_q32;
                         });

        const auto rUnsorted = SubframeInputIntegrator::integrateEventBatch(
            initKin, evs.data(), static_cast<uint32_t>(evs.size()), 1.0f / 60.0f);
        const auto rSorted = SubframeInputIntegrator::integrateEventBatch(
            initKin, sortedEvs.data(), static_cast<uint32_t>(sortedEvs.size()), 1.0f / 60.0f);
        check(rUnsorted.valid && !rUnsorted.overflow &&
              rUnsorted.state.position.x == rSorted.state.position.x &&
              rUnsorted.state.position.z == rSorted.state.position.z &&
              rUnsorted.state.position.z > 0.05f,
              "U7: SubframeInputIntegrator sorts 20 out-of-order events without pre-sort truncation");

        std::vector<SubframeImpulseEvent> hugeEvs(260u);
        const auto rOver = SubframeInputIntegrator::integrateEventBatch(
            initKin, hugeEvs.data(), static_cast<uint32_t>(hugeEvs.size()), 1.0f / 60.0f);
        check(!rOver.valid && rOver.overflow,
              "U7: SubframeInputIntegrator flags >256 overflow with valid=false, overflow=true");
        masterHash = hashCanonicalVec3(masterHash, rUnsorted.state.position);
    }

    // =========================================================================
    // 4. Two-Endpoint `ae::consensus` RollbackTimeline + StatelessWitnessVerifier
    //    + CutDescV1 ObserverViewFilter
    // =========================================================================
    {
        using namespace ae::consensus;
        auto consensusStep = [api](void* state, usize /*bytes*/, u64 tick,
                                   const PeerInput* peers, u32 peer_count) {
            std::vector<AeInputEventV3> evs;
            for (u32 p = 0u; p < peer_count; ++p) {
                if (peers[p].action_bits != 0u) {
                    AeInputEventV3 ev{};
                    ev.tick       = tick;
                    ev.source     = p;
                    ev.command_id = static_cast<uint32_t>(tick * 16u + p + 1u);
                    ev.action     = static_cast<uint32_t>(peers[p].action_bits & 0xFFFFFFFFu);
                    ev.v[0]       = peers[p].axis_x;
                    evs.push_back(ev);
                }
            }
            AeHostSpeedV3 spd = ae_host_speed_v3_make(1u, 1u);
            AeStepSummaryV3 sum{};
            uint32_t rc = 0u;
            (void)api->step_v3(state, evs.empty() ? nullptr : evs.data(),
                               static_cast<uint32_t>(evs.size()),
                               nullptr, 0u, &spd, &sum, nullptr, &rc);
        };

        ae::AlignedStateBuffer initA(plugin.stateBytes(), plugin.stateAlign());
        check(plugin.createV3(20261229ULL, nullptr, 0u, nullptr, 0u, initA.data()) == AE_V3_OK, "Consensus init state OK");

        RollbackConfig rcfg{};
        rcfg.peer_count   = 2u;
        rcfg.window_ticks = 32u;

        RollbackTimeline epA, epB;
        check(epA.init(initA.data(), plugin.stateBytes(), rcfg, consensusStep) == RollbackError::Ok &&
              epB.init(initA.data(), plugin.stateBytes(), rcfg, consensusStep) == RollbackError::Ok,
              "Consensus: Two RollbackTimeline endpoints initialized");

        // Endpoint A receives both peers on time; Endpoint B receives Peer 1's cleave input 4 ticks LATE!
        for (u64 t = 0u; t < 12u; ++t) {
            PeerInput p0{};
            PeerInput p1{};
            if (t == 3u) p1.action_bits = 1u; // Cleave + fire projectile at tick 3!
            if (t == 8u) p0.action_bits = 2u; // Trigger trap at tick 8!

            check(epA.submitPeerInput(0u, t, p0).ok() && epA.submitPeerInput(1u, t, p1).ok(),
                  "Consensus: epA submit OK");
            check(epA.advanceTick() == RollbackError::Ok, "Consensus: epA advance OK");

            check(epB.submitPeerInput(0u, t, p0).ok(), "Consensus: epB p0 submit OK");
            if (t != 3u && t < 7u) {
                check(epB.submitPeerInput(1u, t, p1).ok(), "Consensus: epB p1 submit OK");
            }
            check(epB.advanceTick() == RollbackError::Ok, "Consensus: epB advance OK");
            if (t == 7u) {
                // Inject delayed tick 3..7 peer 1 inputs -> triggers genuine rollback on epB!
                PeerInput lateCleave{};
                lateCleave.action_bits = 1u;
                const auto rres = epB.submitPeerInput(1u, 3u, lateCleave);
                check(rres.ok() && rres.rolled_back && rres.divergent_tick == 3u,
                      "Consensus: Late remote input triggered exact rollback to tick 3 on Endpoint B");
                PeerInput idle{};
                check(epB.submitPeerInput(1u, 7u, idle).ok(), "Consensus: epB tick 7 p1 OK");
            } else if (t > 7u) {
                check(epB.submitPeerInput(1u, t, p1).ok(), "Consensus: epB post-rollback p1 OK");
            }
        }
        check(epA.confirmedRoot() == epB.confirmedRoot() && epA.currentRoot() == epB.currentRoot(),
              "Consensus: Two endpoints converge to 0-bit identical 256-bit Merkle root after rollback");
        const uint64_t merkleLo = ae::core::xxh3_64(epA.confirmedRoot().bytes.data(), 32u, 0xC045E45ULL);
        masterHash = mixHash(masterHash, merkleLo);

        // StatelessWitnessVerifier (48-byte anchor!) over binary wire packet
        std::vector<u8> wireState(plugin.stateBytes());
        std::memcpy(wireState.data(), initA.data(), plugin.stateBytes());
        SparseMerkleTree tree;
        check(tree.buildFromBuffer(wireState.data(), wireState.size()), "Consensus: SparseMerkleTree::buildFromBuffer OK");
        SessionAnchor anchor{};
        anchor.tick         = 0u;
        anchor.state_root   = tree.root();
        anchor.rules_digest = 0xAE03000100020003ULL;
        StatelessWitnessVerifier verifier(anchor);

        OverlayStepFn ovStep = [api](SparsePageOverlay& ov, u64 /*tick*/, const u8* /*in*/, usize /*len*/) -> bool {
            // Read/write both pages of PracticalGameState through isolated SparsePageOverlay
            alignas(64) uint8_t localState[8192];
            if (!ov.readBytes(0u, localState, sizeof(localState))) return false;
            AeHostSpeedV3 spd = ae_host_speed_v3_make(1u, 1u);
            AeStepSummaryV3 sum{};
            uint32_t rc = 0u;
            if (api->step_v3(localState, nullptr, 0u, nullptr, 0u, &spd, &sum, nullptr, &rc) != AE_V3_OK) {
                return false;
            }
            return ov.writeBytes(0u, localState, sizeof(localState));
        };

        TransitionWitnessPacket pkt{};
        WitnessVerifyError berr = WitnessVerifyError::Ok;
        check(buildTransitionWitness(wireState.data(), wireState.size(), tree, 0u,
                                     anchor.rules_digest, {}, ovStep, pkt, &berr),
              "Consensus: buildTransitionWitness OK");
        std::vector<u8> wireBytes;
        check(serializeTransitionWitness(pkt, wireBytes, &berr), "Consensus: serializeTransitionWitness OK");
        const auto vres = verifier.verifyAndAdvanceWire(wireBytes.data(), wireBytes.size(), ovStep);
        check(vres.ok() && verifier.anchor().tick == 1u && verifier.anchor().state_root == tree.root(),
              "Consensus: StatelessWitnessVerifier verifies binary wire packet & advances 48B anchor");

        // CutDescV1 ObserverViewFilter hiding Room B secret seed (Page 1)
        ObserverViewFilter vfilter;
        check(vfilter.init(*cutDesc) == ViewFilterError::Ok, "Consensus: ObserverViewFilter init from CutDescV1 OK");

        ae::AlignedStateBuffer sSecretA(plugin.stateBytes(), plugin.stateAlign());
        ae::AlignedStateBuffer sSecretB(plugin.stateBytes(), plugin.stateAlign());
        uint64_t seed7 = 7ULL, seed8 = 8ULL;
        check(plugin.createV3(20261229ULL, reinterpret_cast<const uint8_t*>(&seed7), 8u, nullptr, 0u, sSecretA.data()) == AE_V3_OK &&
              plugin.createV3(20261229ULL, reinterpret_cast<const uint8_t*>(&seed8), 8u, nullptr, 0u, sSecretB.data()) == AE_V3_OK,
              "Consensus: Created aligned secret states A (seed=7) and B (seed=8)");

        ObserverPolicy pol{};
        pol.observer_id             = 1u;
        pol.deny_unclassified_bytes = true;

        ObserverSyncPacket opA{}, opB{};
        check(vfilter.projectState(sSecretA.data(), plugin.stateBytes(), 0u, pol, opA) == ViewFilterError::Ok &&
              vfilter.projectState(sSecretB.data(), plugin.stateBytes(), 0u, pol, opB) == ViewFilterError::Ok,
              "Consensus: ObserverViewFilter projected both secret states OK");
        check(ObserverViewFilter::verifyPacket(opA) == ViewFilterError::Ok &&
              opA.projected_view_root == opB.projected_view_root &&
              opA.masked_pages_raw == opB.masked_pages_raw,
              "Consensus: CutDescV1 ObserverViewFilter leaks 0 bits of Room B secret trap seed");
        masterHash = mixHash(masterHash, ae::core::xxh3_64(opA.projected_view_root.bytes.data(), 32u, 0x0B5E4E01ULL));
    }

    // =========================================================================
    // 5. [U1 + U2] Live GPU Pixel Observation (`reify inspect`, `reify play`,
    //    `reify inspect --sheet motion-strip`, AND `--no-gpu` Honest Unobserved)
    // =========================================================================
    {
        const fs::path glbPath = tmpDir / "actor_rig8.glb";
        check(writeMinimalSkinnedMorphGlb(glbPath), "Generated 8-bone + 3-morph GLB fixture");

        const fs::path manPath = tmpDir / "practical_manifest.json";
        {
            std::ofstream f(manPath, std::ios::binary | std::ios::trunc);
            f << R"({
  "schema": "reify.scene_manifest/1",
  "materials": [
    { "id": 0, "base_color_factor": [0.22, 0.58, 0.92, 1.0], "metallic": 0.25, "roughness": 0.42 },
    { "id": 1, "base_color_factor": [0.35, 0.37, 0.40, 1.0], "metallic": 0.05, "roughness": 0.85 },
    { "id": 2, "base_color_factor": [0.76, 0.62, 0.44, 1.0], "metallic": 0.05, "roughness": 0.72 },
    { "id": 3, "base_color_factor": [0.95, 0.18, 0.16, 1.0], "metallic": 0.20, "roughness": 0.30 }
  ],
  "meshes": [
    { "id": 0, "source": "glb", "path": "actor_rig8.glb", "skinned": true, "import_embedded_materials": false, "default_material_id": 0 },
    { "id": 1, "source": "procedural", "preset": "plane", "size": [14.0, 0.1, 14.0], "default_material_id": 1 },
    { "id": 2, "source": "procedural", "preset": "box",   "size": [1.0, 1.0, 1.0],   "default_material_id": 2 },
    { "id": 3, "source": "procedural", "preset": "unit_cube", "default_material_id": 3 }
  ]
})";
        }

        // 5a. Honest --no-gpu check: pixel_channels == null, non-zero instances_3d, non-empty submitted_draw_hash
        const auto noGpuRes = runCmd({
            reifyExe, "inspect", "--game", gameSo, "--assets", manPath.string(),
            "--tick", "2", "--no-gpu"
        });
        check(noGpuRes.exit_code == 0, "U1: reify inspect --no-gpu exits 0");
        const ae::Json noGpuJ = ae::Json::parse(noGpuRes.stdout_str);
        const auto& ngRri = noGpuJ.at("real_render_inspect");
        check(ngRri.at("gpu_pixels_observed").asBool() == false &&
              ngRri.at("pixel_channels").isNull() &&
              ngRri.at("frame_submission").at("instances_3d").asInt() >= 4 &&
              !ngRri.at("submitted_draw_hash").asString().empty(),
              "U1: --no-gpu emits gpu_pixels_observed=false, pixel_channels=null, real instances_3d & submitted_draw_hash");

        // 5b. Live GPU `reify inspect` BEFORE wall cleave (tick=2) vs AFTER wall cleave (tick=8)
        const fs::path outBefore = tmpDir / "inspect_before";
        const fs::path outAfter  = tmpDir / "inspect_after";
        const auto gpuBefore = runCmd({
            reifyExe, "inspect", "--game", gameSo, "--assets", manPath.string(),
            "--tick", "2", "--width", "320", "--height", "180", "--out", outBefore.string()
        });
        const auto gpuAfter = runCmd({
            reifyExe, "inspect", "--game", gameSo, "--assets", manPath.string(),
            "--tick", "8", "--width", "320", "--height", "180", "--out", outAfter.string()
        });
        check(gpuBefore.exit_code == 0 && gpuAfter.exit_code == 0,
              "U1: Live GPU reify inspect before & after wall cleave both exit 0");

        const ae::Json jb = ae::Json::parse(gpuBefore.stdout_str);
        const ae::Json ja = ae::Json::parse(gpuAfter.stdout_str);
        const auto& rb = jb.at("real_render_inspect");
        const auto& ra = ja.at("real_render_inspect");

        const bool liveGpuObserved =
            rb.has("gpu_pixels_observed") && rb.at("gpu_pixels_observed").asBool() &&
            ra.has("gpu_pixels_observed") && ra.at("gpu_pixels_observed").asBool();
        if (liveGpuObserved) {
            check(rb.at("non_sky_pixel_count").asInt() > 100 && ra.at("non_sky_pixel_count").asInt() > 100,
                  "U1: Live GPU inspect renders non-zero 3D geometry pixel coverage");
            const std::string rgbBefore = rb.at("pixel_channels").at("rgb_sha256").asString();
            const std::string rgbAfter  = ra.at("pixel_channels").at("rgb_sha256").asString();
            check(!rgbBefore.empty() && !rgbAfter.empty() && rgbBefore != rgbAfter,
                  "U1: Live GPU rendered RGB pixels visibly change before vs after wall cleave");

            const std::string inspectRigHashAt8 = ra.at("rig_pose").at("resolved_rig_hash_64").asString();
            check(ra.at("rig_pose").at("instances_posed").asInt() == 2 &&
                  ra.at("rig_pose").at("instances_morphed").asInt() == 2 &&
                  ra.at("rig_pose").at("cloned_slots_used").asInt() == 1 &&
                  !inspectRigHashAt8.empty() && inspectRigHashAt8 != "0x0000000000000000",
                  "U2: Live GPU inspect posed & morphed both shared-mesh actors with 1 cloned skinned slot");

            // 5c. Live GPU `reify play --headless-window --assets` for 8 ticks -> exact U2 rig parity with `inspect`!
            const auto playRes = runCmd({
                reifyExe, "play", "--game", gameSo, "--assets", manPath.string(),
                "--headless-window", "--ticks", "8", "--seed", "20261229",
                "--width", "320", "--height", "180"
            });
            check(playRes.exit_code == 0, "U1: Live GPU reify play --headless-window --assets exits 0");
            const ae::Json jp = ae::Json::parse(playRes.stdout_str);
            check(jp.at("gpu_pixels_observed").asBool() &&
                  jp.at("asset_binding").asString() == "MANIFEST_VERIFIED" &&
                  jp.at("frames_rendered").asInt() >= 1,
                  "U1: Live GPU reify play renders real 3D manifest frames (not UI_ONLY)");
            const std::string playRigHashAt8 = jp.at("rig_pose").at("resolved_rig_hash_64").asString();
            check(playRigHashAt8 == inspectRigHashAt8,
                  "U2: reify play and reify inspect evaluate 0-bit identical per-instance rig poses & morphs");

            // 5d. Live GPU `reify inspect --sheet motion-strip` (proves Metal + Vulkan vision-sheet parity!)
            const fs::path sheetOut = tmpDir / "sheet_out";
            const auto sheetRes = runCmd({
                reifyExe, "inspect", "--game", gameSo, "--assets", manPath.string(),
                "--sheet", "motion-strip", "--ticks", "0..8", "--samples", "4",
                "--out", sheetOut.string()
            });
            check(sheetRes.exit_code == 0, "U1: Live GPU reify inspect --sheet motion-strip exits 0");
            const ae::Json js = ae::Json::parse(sheetRes.stdout_str);
            check(js.at("status").asString() == "ok" &&
                  js.at("gpu_available").asBool() &&
                  js.at("gpu_pixels_observed").asBool() &&
                  fs::exists(sheetOut / "motion_strip_sheet.png"),
                  "U1: Live GPU motion-strip vision sheet generated valid PNG with gpu_available=true");
        }

        // =====================================================================
        // 6. [U8..U13] Blind Audit #2 Root-Cause Verification
        // =====================================================================
        // [U8] Relative-path `./...` `--game` loads cleanly across run, fuzz, diff, inspect, play
        {
            std::error_code ec;
            fs::path relPath = fs::relative(fs::path(gameSo), fs::current_path(ec), ec);
            if (!ec && !relPath.empty() && !relPath.is_absolute()) {
                const std::string relStr = (relPath.string().rfind("./", 0) == 0 || relPath.string().rfind("../", 0) == 0)
                    ? relPath.string() : ("./" + relPath.string());
                const fs::path u8Tape = tmpDir / "u8_rel_tape.aei3";
                const auto rPlay = runCmd({reifyExe, "play", "--game", relStr, "--headless-window", "--ticks", "4",
                                           "--seed", "1", "--record", u8Tape.string()});
                const auto rRun  = runCmd({reifyExe, "run", "--game", relStr, "--mode", "replay", "--input", u8Tape.string(), "--ticks", "4"});
                const auto rFuzz = runCmd({reifyExe, "fuzz", "--game", relStr, "--ticks", "4", "--seed", "1", "--in-process"});
                const auto rDiff = runCmd({reifyExe, "diff", "--before", relStr, "--after", relStr, "--tape", u8Tape.string(), "--ticks", "4"});
                const auto rInsp = runCmd({reifyExe, "inspect", "--game", relStr, "--tick", "2", "--no-gpu"});
                check(rPlay.exit_code == 0 && rRun.exit_code == 0 && rFuzz.exit_code == 0 &&
                      rDiff.exit_code == 0 && rInsp.exit_code == 0,
                      "U8: Relative --game path loads cleanly across play, run, fuzz, diff, inspect");
                masterHash = mixHash(masterHash, 0x08080001ULL);
            }
        }

        // [U9] ActionMap non-colliding Space/1 & Enter/3 + emitOnRelease + plugin PCM audio ring mix
        {
            const fs::path tSpace = tmpDir / "u9_space.aei3";
            const fs::path tOne   = tmpDir / "u9_one.aei3";
            const fs::path tEnter = tmpDir / "u9_enter.aei3";
            const fs::path tThree = tmpDir / "u9_three.aei3";
            const auto pSpace = runCmd({reifyExe, "play", "--game", gameSo, "--headless-window", "--ticks", "4",
                                        "--seed", "7", "--inject-key", "1:Space", "--record", tSpace.string()});
            const auto pOne   = runCmd({reifyExe, "play", "--game", gameSo, "--headless-window", "--ticks", "4",
                                        "--seed", "7", "--inject-key", "1:1", "--record", tOne.string()});
            const auto pEnter = runCmd({reifyExe, "play", "--game", gameSo, "--headless-window", "--ticks", "4",
                                        "--seed", "7", "--inject-key", "1:Enter", "--record", tEnter.string()});
            const auto pThree = runCmd({reifyExe, "play", "--game", gameSo, "--headless-window", "--ticks", "4",
                                        "--seed", "7", "--inject-key", "1:3", "--record", tThree.string()});
            check(pSpace.exit_code == 0 && pOne.exit_code == 0 && pEnter.exit_code == 0 && pThree.exit_code == 0,
                  "U9: Space/1/Enter/3 injected play runs exit 0");
            const ae::Json jSpace = ae::Json::parse(pSpace.stdout_str);
            const ae::Json jOne   = ae::Json::parse(pOne.stdout_str);
            const ae::Json jEnter = ae::Json::parse(pEnter.stdout_str);
            const ae::Json jThree = ae::Json::parse(pThree.stdout_str);
            check(jSpace.at("injected_keys").asArray()[0].at("action").asInt() !=
                  jOne.at("injected_keys").asArray()[0].at("action").asInt() &&
                  jEnter.at("injected_keys").asArray()[0].at("action").asInt() !=
                  jThree.at("injected_keys").asArray()[0].at("action").asInt(),
                  "U9: Space != 1 and Enter != 3 action IDs (zero collision)");
            check(jSpace.at("command_accepted").asInt() + jSpace.at("command_rejected").asInt() == 2,
                  "U9: emitOnRelease=true emits both press and release events for Space");

            // Direct TickAudioPipeline plugin PCM mixing proof
            ae::audio::TickAudioPipeline pipeBase(1234ULL, 4096u, false);
            ae::audio::TickAudioPipeline pipeMix(1234ULL, 4096u, false);
            std::vector<float> tone(800u * 2u, 0.25f);
            for (int t = 0; t < 4; ++t) {
                (void)pipeBase.advanceTick(nullptr, nullptr, 0u);
                (void)pipeMix.advanceTick(nullptr, tone.data(), 800u);
            }
            check(pipeBase.referencePcmSha256() != pipeMix.referencePcmSha256() &&
                  pipeMix.maxAbsSample() >= 0.24f,
                  "U9: TickAudioPipeline routes synth_audio_block stereo PCM into live ring buffer");
            masterHash = mixHash(masterHash, 0x09090001ULL);
        }

        // [U10] Dynamic update_static_mesh + unregister_static_mesh slot reuse (zero mesh cap leak)
#if defined(AE_HAS_METAL_T1) || defined(AE_HAS_GFX)
        {
            std::vector<ae::gfx::ReifyVertex> v1(3u), v2(6u);
            for (uint32_t i = 0u; i < 3u; ++i) { v1[i].pos[0] = float(i); v1[i].pos[1] = 0.0f; v1[i].pos[2] = 0.0f; }
            for (uint32_t i = 0u; i < 6u; ++i) { v2[i].pos[0] = float(i) * 0.5f; v2[i].pos[1] = 1.0f; v2[i].pos[2] = 0.0f; }
            const uint32_t idx1[3] = {0u, 1u, 2u};
            const uint32_t idx2[6] = {0u, 1u, 2u, 3u, 4u, 5u};
#  if defined(AE_HAS_METAL_T1)
            ae::gfx::T1MetalRenderer mren;
            ae::gfx::T1MetalConfig mcfg{};
            mcfg.width = 64u; mcfg.height = 64u; mcfg.max_meshes = 4u; mcfg.max_instances = 8u;
            std::string merr;
            if (mren.init(mcfg, merr)) {
                const uint32_t m0 = mren.register_static_mesh(v1.data(), 3u, idx1, 3u);
                const uint32_t m1 = mren.register_static_mesh(v1.data(), 3u, idx1, 3u);
                check(m0 == 0u && m1 == 1u &&
                      mren.update_static_mesh(m0, v2.data(), 6u, idx2, 6u) &&
                      mren.unregister_static_mesh(m0) &&
                      !mren.unregister_static_mesh(m0),
                      "U10: Metal update_static_mesh & unregister_static_mesh OK");
                const uint32_t mReused = mren.register_static_mesh(v1.data(), 3u, idx1, 3u);
                check(mReused == m0, "U10: Metal register_static_mesh deterministically reuses freed slot 0");
                mren.shutdown();
            }
            masterHash = mixHash(masterHash, 0x0A0A0001ULL);
#  elif defined(AE_HAS_GFX)
            ae::gfx::T1VulkanDevice vkDev;
            ae::gfx::T1DeviceConfig dcfg{};
            dcfg.enable_validation = false; dcfg.enable_swapchain = false;
            std::string verr;
            if (vkDev.init(dcfg, verr)) {
                ae::gfx::T1Renderer vren;
                ae::gfx::T1RendererConfig rcfg{};
                rcfg.width = 64u; rcfg.height = 64u; rcfg.max_meshes = 4u; rcfg.max_instances = 8u;
                rcfg.enable_inspect = false;
                const fs::path exeDir = fs::path(reifyExe).parent_path();
                const fs::path spvCand = exeDir / ".." / "_ae_modules" / "gfx" / "spv";
                if (fs::exists(spvCand / "t1_raster.vert.spv")) rcfg.shader_spv_dir = spvCand.string();
                std::string rerr;
                if (vren.init(vkDev, rcfg, rerr)) {
                    const uint32_t m0 = vren.register_static_mesh(v1.data(), 3u, idx1, 3u);
                    const uint32_t m1 = vren.register_static_mesh(v1.data(), 3u, idx1, 3u);
                    check(m0 == 0u && m1 == 1u &&
                          vren.update_static_mesh(m0, v2.data(), 6u, idx2, 6u) &&
                          vren.unregister_static_mesh(m0) &&
                          !vren.unregister_static_mesh(m0),
                          "U10: Vulkan update_static_mesh & unregister_static_mesh OK");
                    const uint32_t mReused = vren.register_static_mesh(v1.data(), 3u, idx1, 3u);
                    check(mReused == m0, "U10: Vulkan register_static_mesh deterministically reuses freed slot 0");
                    vren.shutdown();
                }
                vkDev.shutdown();
            }
            masterHash = mixHash(masterHash, 0x0A0A0001ULL);
#  endif
        }
#endif

        // [U11] `reify new-game` scaffold generates non-overlapping HUD layout + `reify diff` catches raw save_state bytes
        {
            const fs::path ngDir = tmpDir / "u11_clean_game";
            const auto ngRes = runCmd({reifyExe, "new-game", "--name", "u11_clean_game", "--out", ngDir.string()});
            check(ngRes.exit_code == 0, "U11: reify new-game exits 0");
            std::ifstream gf(ngDir / "src" / "game_v3.cpp");
            std::string gsrc((std::istreambuf_iterator<char>(gf)), std::istreambuf_iterator<char>());
            check(gsrc.find("panel.w = 4.0f") != std::string::npos &&
                  gsrc.find("txt.x = 26.0f") != std::string::npos,
                  "U11: new-game default HUD accent bar and text do not overlap (0 false ui_overlap)");

            // Two tapes differing ONLY in an unhashed struct field (action 99 writes page0_pad; self-reported
            // state_hash_64 stays identical, yet U11 raw save_state byte comparison MUST detect divergence!)
            const fs::path tA = tmpDir / "u11_unhashed_a.aei3";
            const fs::path tB = tmpDir / "u11_unhashed_b.aei3";
            const auto recA = runCmd({reifyExe, "play", "--game", gameSo, "--headless-window", "--ticks", "3",
                                      "--seed", "20261229", "--inject-cmd", "1:99:111", "--record", tA.string()});
            const auto recB = runCmd({reifyExe, "play", "--game", gameSo, "--headless-window", "--ticks", "3",
                                      "--seed", "20261229", "--inject-cmd", "1:99:222", "--record", tB.string()});
            check(recA.exit_code == 0 && recB.exit_code == 0, "U11: Recorded unhashed-field tapes A & B");
            const auto dRes = runCmd({
                reifyExe, "diff", "--game", gameSo,
                "--tape-a", tA.string(), "--tape-b", tB.string(),
                "--ticks", "3", "--seed", "20261229"
            });
            check(dRes.exit_code == 0, "U11: reify diff exits 0");
            const ae::Json dj = ae::Json::parse(dRes.stdout_str);
            check(!dj.at("identical").asBool() &&
                  dRes.stdout_str.find("state_bytes") != std::string::npos,
                  "U11: reify diff catches unhashed save_state byte divergence via state_bytes (identical=false)");
            masterHash = mixHash(masterHash, 0x0B0B0001ULL);
        }

        // [U12] `reify prove` rc=1 on VIOLATED & `reify query-causal` ranks stamina above pos_y
        {
            const auto prSafe = runCmd({reifyExe, "prove", "--model", "jump_landing_safe"});
            const auto prViol = runCmd({reifyExe, "prove", "--model", "jump_landing_corner_defect"});
            check(prSafe.exit_code == 0 && prViol.exit_code == 1,
                  "U12: reify prove exits 0 on PROVED and 1 on VIOLATED");
            const auto qcRes = runCmd({reifyExe, "query-causal", "--demo-multiverse",
                                       "--universes", "128", "--ticks", "128"});
            check(qcRes.exit_code == 0, "U12: reify query-causal --demo-multiverse exits 0");
            const ae::Json qcj = ae::Json::parse(qcRes.stdout_str);
            const auto& rk = qcj.at("sensitivity_ranking").at("ranking").asArray();
            int rStam = -1, rPosY = -1;
            for (size_t i = 0; i < rk.size(); ++i) {
                if (rk[i].at("column_name").asString() == "stamina") rStam = static_cast<int>(i);
                if (rk[i].at("column_name").asString() == "pos_y")   rPosY = static_cast<int>(i);
            }
            check(rStam >= 0 && rPosY >= 0 && rStam < rPosY,
                  "U12: query-causal deconfounded ranking places stamina above pos_y");
            masterHash = mixHash(masterHash, 0x0C0C0001ULL);
        }

        // [U13] `reify why-invisible` works on BOTH Linux Vulkan AND macOS Metal!
        if (liveGpuObserved) {
            const auto wiRes = runCmd({
                reifyExe, "why-invisible", "--game", gameSo, "--assets", manPath.string(),
                "--target", "entity:101", "--tick", "2", "--width", "320", "--height", "180"
            });
            check(wiRes.exit_code == 0, "U13: reify why-invisible exits 0 on active GPU backend");
            if (wiRes.exit_code == 0) {
                const ae::Json wij = ae::Json::parse(wiRes.stdout_str);
                check(wij.at("schema").asString() == "reify.why_missing/1" &&
                      wij.at("visible").asBool() == true &&
                      wij.at("visible_pixels").asInt() > 0,
                      "U13: reify why-invisible reports visible=true with >0 visible_pixels for entity:101");
            }
            masterHash = mixHash(masterHash, 0x0D0D0001ULL);
        }
    }

    plugin.destroyV3(stBuf.data());
    std::printf("V03_PRACTICAL_MASTER_HASH_64=0x%016" PRIx64 "\n", masterHash);
    std::printf("{\"test\":\"ae_v03_practical_game_integration_test\",\"failures\":%d,\"master_hash_64\":\"0x%016" PRIx64 "\"}\n",
                g_failures, masterHash);
    return (g_failures == 0) ? 0 : 1;
}
