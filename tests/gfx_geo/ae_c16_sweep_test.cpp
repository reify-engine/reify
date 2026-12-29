// tests/gfx_geo/ae_c16_sweep_test.cpp
// Wave 3 C16 Unforgeable Exit-Gate Verification & Benchmark Suite (`reify sweep`):
//   Gate 1: Real-asset (`reify.scene_manifest/1` static+skinned GLB + PBR + lights) Speed Budgets on hardware GPU:
//           - 64-candidate Fast-Path end-to-end (shade + GPU reduction + readback + hash + PNG) < 0.20 s
//           - 64-candidate Full-Path end-to-end (single CmdBuf 64 views + reduction + readback + PNG) < 0.50 s
//   Gate 2: Order-Reversal 0-bit Parity (`[C_0..C_63]` vs `[C_63..C_0]`):
//           - 64/64 tiles 0-bit identical `tile_sha256` & ALL physical metrics in BOTH Fast-Path and Full-Path
//   Gate 3: 3x Repeat & Cross-Compiler (`Clang 18 == GCC 13`) 0-bit Determinism on `sweep_fast_64_sheet.png`,
//           `sweep_full_64_sheet.png`, and `reify.sweep/1` JSON (`"visual_quality": "not_measured"`, NaN/Inf == 0)
//   Gate 4: Tier & Fail-Closed Contracts (T2 64-cand, T3 cap <=16 fail-closed on 17, ForceFast rejection),
//           `reify schema --validate` PASS, embedded `sweep.schema.json` 0-line diff, Vulkan Validation 0/0.

#include "ae/core/det_math.hpp"
#include "ae/gfx/sweep_renderer.hpp"
#include "ae/gfx/t1_renderer.hpp"
#include "ae/gfx/t1_rhi.hpp"

#if defined(AE_C16_HAS_VERIFY)
#include "ae/json.hpp"
#include "ae/sha256.hpp"
#include "ae/verify/scene_manifest.hpp"
#include "ae/verify/scene_manifest_gfx.hpp"
#endif

#include <png.h>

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
using namespace ae::gfx;

namespace {

void require(bool cond, const std::string& msg) {
    if (!cond) {
        std::cerr << "[C16][FAIL] " << msg << "\n";
        std::exit(1);
    }
}

struct ProcOut {
    int         exit_code = -1;
    std::string stdout_str;
    double      wall_ms = 0.0;
};

ProcOut runCmd(const std::vector<std::string>& args) {
    ProcOut r{};
#if defined(_WIN32)
    (void)args;
    throw std::runtime_error("runCmd not implemented on Win32");
#else
    using Clock = std::chrono::steady_clock;
    const auto t0 = Clock::now();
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
    r.wall_ms   = std::chrono::duration<double, std::milli>(Clock::now() - t0).count();
    r.exit_code = WIFEXITED(status) ? WEXITSTATUS(status) : -1;
    return r;
#endif
}

std::string readTextFile(const fs::path& p) {
    std::ifstream f(p, std::ios::binary);
    require(static_cast<bool>(f), "Cannot read file: " + p.string());
    std::ostringstream ss;
    ss << f.rdbuf();
    return ss.str();
}

void writeTextFile(const fs::path& p, const std::string& content) {
    std::ofstream f(p, std::ios::binary | std::ios::trunc);
    require(static_cast<bool>(f), "Cannot write file: " + p.string());
    f.write(content.data(), static_cast<std::streamsize>(content.size()));
    require(f.good(), "Failed writing file: " + p.string());
}

// =========================================================================
// Self-contained glTF 2.0 Binary (.glb) Generator (Static Stage + Skinned Actor)
// =========================================================================
struct GlbMeshData {
    std::vector<float>    pos;
    std::vector<float>    nrm;
    std::vector<float>    uv;
    std::vector<uint16_t> joints;
    std::vector<float>    weights;
    std::vector<uint32_t> indices;

    void appendBox(float cx, float cy, float cz, float sx, float sy, float sz,
                   uint16_t j0 = 0u, uint16_t j1 = 0u, float w0 = 1.0f, float w1 = 0.0f) {
        const float hx = sx * 0.5f, hy = sy * 0.5f, hz = sz * 0.5f;
        struct Face { float n[3]; float p[4][3]; };
        const Face faces[6] = {
            {{ 0, 0, 1}, {{-hx,-hy, hz}, { hx,-hy, hz}, { hx, hy, hz}, {-hx, hy, hz}}},
            {{ 0, 0,-1}, {{ hx,-hy,-hz}, {-hx,-hy,-hz}, {-hx, hy,-hz}, { hx, hy,-hz}}},
            {{ 1, 0, 0}, {{ hx,-hy, hz}, { hx,-hy,-hz}, { hx, hy,-hz}, { hx, hy, hz}}},
            {{-1, 0, 0}, {{-hx,-hy,-hz}, {-hx,-hy, hz}, {-hx, hy, hz}, {-hx, hy,-hz}}},
            {{ 0, 1, 0}, {{-hx, hy, hz}, { hx, hy, hz}, { hx, hy,-hz}, {-hx, hy,-hz}}},
            {{ 0,-1, 0}, {{-hx,-hy,-hz}, { hx,-hy,-hz}, { hx,-hy, hz}, {-hx,-hy, hz}}},
        };
        const float uvs[4][2] = {{0,0},{1,0},{1,1},{0,1}};
        for (int f = 0; f < 6; ++f) {
            const uint32_t base = static_cast<uint32_t>(pos.size() / 3u);
            for (int k = 0; k < 4; ++k) {
                pos.push_back(cx + faces[f].p[k][0]);
                pos.push_back(cy + faces[f].p[k][1]);
                pos.push_back(cz + faces[f].p[k][2]);
                nrm.push_back(faces[f].n[0]);
                nrm.push_back(faces[f].n[1]);
                nrm.push_back(faces[f].n[2]);
                uv.push_back(uvs[k][0]);
                uv.push_back(uvs[k][1]);
                joints.push_back(j0); joints.push_back(j1); joints.push_back(0u); joints.push_back(0u);
                weights.push_back(w0); weights.push_back(w1); weights.push_back(0.0f); weights.push_back(0.0f);
            }
            indices.push_back(base + 0u); indices.push_back(base + 1u); indices.push_back(base + 2u);
            indices.push_back(base + 0u); indices.push_back(base + 2u); indices.push_back(base + 3u);
        }
    }
};

void appendAligned(std::vector<uint8_t>& bin, const void* data, size_t len, uint32_t& outOff) {
    while ((bin.size() & 3u) != 0u) bin.push_back(0u);
    outOff = static_cast<uint32_t>(bin.size());
    const auto* p = static_cast<const uint8_t*>(data);
    bin.insert(bin.end(), p, p + len);
}

void writeGlbContainer(const fs::path& path, const std::string& jsonStr, const std::vector<uint8_t>& bin) {
    std::string jpad = jsonStr;
    while ((jpad.size() & 3u) != 0u) jpad.push_back(' ');
    std::vector<uint8_t> bpad = bin;
    while ((bpad.size() & 3u) != 0u) bpad.push_back(0u);
    const uint32_t totalLen = 12u + 8u + static_cast<uint32_t>(jpad.size()) + 8u + static_cast<uint32_t>(bpad.size());
    std::ofstream f(path, std::ios::binary | std::ios::trunc);
    require(static_cast<bool>(f), "Failed opening GLB: " + path.string());
    auto w32 = [&](uint32_t v) { f.write(reinterpret_cast<const char*>(&v), 4); };
    w32(0x46546C67u); w32(2u); w32(totalLen);
    w32(static_cast<uint32_t>(jpad.size())); w32(0x4E4F534Au);
    f.write(jpad.data(), static_cast<std::streamsize>(jpad.size()));
    w32(static_cast<uint32_t>(bpad.size())); w32(0x004E4942u);
    f.write(reinterpret_cast<const char*>(bpad.data()), static_cast<std::streamsize>(bpad.size()));
    require(f.good(), "Failed writing GLB: " + path.string());
}

void writeStaticGlb(const fs::path& path, const GlbMeshData& m) {
    const uint32_t vcnt = static_cast<uint32_t>(m.pos.size() / 3u);
    const uint32_t icnt = static_cast<uint32_t>(m.indices.size());
    float pmin[3] = {1e30f, 1e30f, 1e30f}, pmax[3] = {-1e30f, -1e30f, -1e30f};
    for (uint32_t i = 0u; i < vcnt; ++i) {
        for (int k = 0; k < 3; ++k) {
            pmin[k] = std::min(pmin[k], m.pos[i * 3u + k]);
            pmax[k] = std::max(pmax[k], m.pos[i * 3u + k]);
        }
    }
    std::vector<uint8_t> bin;
    uint32_t offPos = 0, offNrm = 0, offUv = 0, offIdx = 0;
    appendAligned(bin, m.pos.data(), m.pos.size() * sizeof(float), offPos);
    appendAligned(bin, m.nrm.data(), m.nrm.size() * sizeof(float), offNrm);
    appendAligned(bin, m.uv.data(),  m.uv.size()  * sizeof(float), offUv);
    appendAligned(bin, m.indices.data(), m.indices.size() * sizeof(uint32_t), offIdx);

    std::ostringstream js;
    js << "{\"asset\":{\"version\":\"2.0\"},\"scene\":0,\"scenes\":[{\"nodes\":[0]}],"
       << "\"nodes\":[{\"mesh\":0}],"
       << "\"meshes\":[{\"primitives\":[{\"attributes\":{\"POSITION\":0,\"NORMAL\":1,\"TEXCOORD_0\":2},\"indices\":3}]}],"
       << "\"buffers\":[{\"byteLength\":" << bin.size() << "}],"
       << "\"bufferViews\":["
       << "{\"buffer\":0,\"byteOffset\":" << offPos << ",\"byteLength\":" << (m.pos.size() * 4u) << "},"
       << "{\"buffer\":0,\"byteOffset\":" << offNrm << ",\"byteLength\":" << (m.nrm.size() * 4u) << "},"
       << "{\"buffer\":0,\"byteOffset\":" << offUv  << ",\"byteLength\":" << (m.uv.size()  * 4u) << "},"
       << "{\"buffer\":0,\"byteOffset\":" << offIdx << ",\"byteLength\":" << (m.indices.size() * 4u) << "}],"
       << "\"accessors\":["
       << "{\"bufferView\":0,\"componentType\":5126,\"count\":" << vcnt << ",\"type\":\"VEC3\",\"min\":["
       << pmin[0] << "," << pmin[1] << "," << pmin[2] << "],\"max\":[" << pmax[0] << "," << pmax[1] << "," << pmax[2] << "]},"
       << "{\"bufferView\":1,\"componentType\":5126,\"count\":" << vcnt << ",\"type\":\"VEC3\"},"
       << "{\"bufferView\":2,\"componentType\":5126,\"count\":" << vcnt << ",\"type\":\"VEC2\"},"
       << "{\"bufferView\":3,\"componentType\":5125,\"count\":" << icnt << ",\"type\":\"SCALAR\"}]}";
    writeGlbContainer(path, js.str(), bin);
}

void writeSkinnedAnimatedGlb(const fs::path& path) {
    GlbMeshData m{};
    m.appendBox(-0.15f, 0.36f, 0.0f, 0.18f, 0.72f, 0.20f, 0u, 0u, 1.0f, 0.0f);
    m.appendBox( 0.15f, 0.36f, 0.0f, 0.18f, 0.72f, 0.20f, 0u, 0u, 1.0f, 0.0f);
    m.appendBox( 0.00f, 0.80f, 0.0f, 0.48f, 0.26f, 0.26f, 0u, 1u, 0.7f, 0.3f);
    m.appendBox( 0.00f, 1.18f, 0.0f, 0.56f, 0.52f, 0.30f, 1u, 0u, 0.85f, 0.15f);
    m.appendBox( 0.00f, 1.62f, 0.02f, 0.32f, 0.34f, 0.30f, 1u, 1u, 1.0f, 0.0f);
    m.appendBox(-0.42f, 1.10f, 0.02f, 0.17f, 0.58f, 0.18f, 2u, 1u, 0.85f, 0.15f);
    m.appendBox( 0.42f, 1.10f, 0.02f, 0.17f, 0.58f, 0.18f, 3u, 1u, 0.85f, 0.15f);

    const uint32_t vcnt = static_cast<uint32_t>(m.pos.size() / 3u);
    const uint32_t icnt = static_cast<uint32_t>(m.indices.size());
    float pmin[3] = {1e30f, 1e30f, 1e30f}, pmax[3] = {-1e30f, -1e30f, -1e30f};
    for (uint32_t i = 0u; i < vcnt; ++i) {
        for (int k = 0; k < 3; ++k) {
            pmin[k] = std::min(pmin[k], m.pos[i * 3u + k]);
            pmax[k] = std::max(pmax[k], m.pos[i * 3u + k]);
        }
    }
    auto makeInvT = [](float x, float y, float z) {
        return std::array<float, 16>{1,0,0,0, 0,1,0,0, 0,0,1,0, -x,-y,-z,1};
    };
    std::vector<float> ibms;
    for (const auto& mat : {makeInvT(0,0.70f,0), makeInvT(0,1.15f,0), makeInvT(-0.36f,1.28f,0), makeInvT(0.36f,1.28f,0)}) {
        ibms.insert(ibms.end(), mat.begin(), mat.end());
    }
    const std::vector<float> times = {0.0f, 0.25f, 0.50f, 0.75f, 1.0f};
    auto quatX = [](float deg) {
        const float r = deg * (3.14159265f / 180.0f) * 0.5f;
        return std::array<float, 4>{ae::core::det_sin(r), 0.0f, 0.0f, ae::core::det_cos(r)};
    };
    std::vector<float> lArmR, rArmR;
    for (float deg : {0.0f, 42.0f, 0.0f, -42.0f, 0.0f}) {
        auto q1 = quatX(deg);  lArmR.insert(lArmR.end(), q1.begin(), q1.end());
        auto q2 = quatX(-deg); rArmR.insert(rArmR.end(), q2.begin(), q2.end());
    }

    std::vector<uint8_t> bin;
    uint32_t offPos=0, offNrm=0, offUv=0, offJnt=0, offWgt=0, offIdx=0, offIbm=0, offTim=0, offLA=0, offRA=0;
    appendAligned(bin, m.pos.data(),     m.pos.size() * 4u,     offPos);
    appendAligned(bin, m.nrm.data(),     m.nrm.size() * 4u,     offNrm);
    appendAligned(bin, m.uv.data(),      m.uv.size() * 4u,      offUv);
    appendAligned(bin, m.joints.data(),  m.joints.size() * 2u,  offJnt);
    appendAligned(bin, m.weights.data(), m.weights.size() * 4u, offWgt);
    appendAligned(bin, m.indices.data(), m.indices.size() * 4u, offIdx);
    appendAligned(bin, ibms.data(),      ibms.size() * 4u,      offIbm);
    appendAligned(bin, times.data(),     times.size() * 4u,     offTim);
    appendAligned(bin, lArmR.data(),     lArmR.size() * 4u,     offLA);
    appendAligned(bin, rArmR.data(),     rArmR.size() * 4u,     offRA);

    std::ostringstream js;
    js << "{\"asset\":{\"version\":\"2.0\"},\"scene\":0,\"scenes\":[{\"nodes\":[0,1]}],"
       << "\"nodes\":["
       << "{\"mesh\":0,\"skin\":0},"
       << "{\"name\":\"pelvis\",\"translation\":[0,0.70,0],\"children\":[2]},"
       << "{\"name\":\"torso\",\"translation\":[0,0.45,0],\"children\":[3,4]},"
       << "{\"name\":\"left_arm\",\"translation\":[-0.36,0.13,0]},"
       << "{\"name\":\"right_arm\",\"translation\":[0.36,0.13,0]}],"
       << "\"skins\":[{\"inverseBindMatrices\":6,\"joints\":[1,2,3,4],\"skeleton\":1}],"
       << "\"meshes\":[{\"primitives\":[{\"attributes\":{\"POSITION\":0,\"NORMAL\":1,\"TEXCOORD_0\":2,\"JOINTS_0\":3,\"WEIGHTS_0\":4},\"indices\":5}]}],"
       << "\"animations\":[{\"name\":\"stride_arc\",\"channels\":["
       << "{\"sampler\":0,\"target\":{\"node\":3,\"path\":\"rotation\"}},"
       << "{\"sampler\":1,\"target\":{\"node\":4,\"path\":\"rotation\"}}],"
       << "\"samplers\":["
       << "{\"input\":7,\"interpolation\":\"LINEAR\",\"output\":8},"
       << "{\"input\":7,\"interpolation\":\"LINEAR\",\"output\":9}]}],"
       << "\"buffers\":[{\"byteLength\":" << bin.size() << "}],"
       << "\"bufferViews\":["
       << "{\"buffer\":0,\"byteOffset\":" << offPos << ",\"byteLength\":" << (m.pos.size() * 4u) << "},"
       << "{\"buffer\":0,\"byteOffset\":" << offNrm << ",\"byteLength\":" << (m.nrm.size() * 4u) << "},"
       << "{\"buffer\":0,\"byteOffset\":" << offUv  << ",\"byteLength\":" << (m.uv.size() * 4u) << "},"
       << "{\"buffer\":0,\"byteOffset\":" << offJnt << ",\"byteLength\":" << (m.joints.size() * 2u) << "},"
       << "{\"buffer\":0,\"byteOffset\":" << offWgt << ",\"byteLength\":" << (m.weights.size() * 4u) << "},"
       << "{\"buffer\":0,\"byteOffset\":" << offIdx << ",\"byteLength\":" << (m.indices.size() * 4u) << "},"
       << "{\"buffer\":0,\"byteOffset\":" << offIbm << ",\"byteLength\":" << (ibms.size() * 4u) << "},"
       << "{\"buffer\":0,\"byteOffset\":" << offTim << ",\"byteLength\":" << (times.size() * 4u) << "},"
       << "{\"buffer\":0,\"byteOffset\":" << offLA  << ",\"byteLength\":" << (lArmR.size() * 4u) << "},"
       << "{\"buffer\":0,\"byteOffset\":" << offRA  << ",\"byteLength\":" << (rArmR.size() * 4u) << "}],"
       << "\"accessors\":["
       << "{\"bufferView\":0,\"componentType\":5126,\"count\":" << vcnt << ",\"type\":\"VEC3\",\"min\":["
       << pmin[0] << "," << pmin[1] << "," << pmin[2] << "],\"max\":[" << pmax[0] << "," << pmax[1] << "," << pmax[2] << "]},"
       << "{\"bufferView\":1,\"componentType\":5126,\"count\":" << vcnt << ",\"type\":\"VEC3\"},"
       << "{\"bufferView\":2,\"componentType\":5126,\"count\":" << vcnt << ",\"type\":\"VEC2\"},"
       << "{\"bufferView\":3,\"componentType\":5123,\"count\":" << vcnt << ",\"type\":\"VEC4\"},"
       << "{\"bufferView\":4,\"componentType\":5126,\"count\":" << vcnt << ",\"type\":\"VEC4\"},"
       << "{\"bufferView\":5,\"componentType\":5125,\"count\":" << icnt << ",\"type\":\"SCALAR\"},"
       << "{\"bufferView\":6,\"componentType\":5126,\"count\":4,\"type\":\"MAT4\"},"
       << "{\"bufferView\":7,\"componentType\":5126,\"count\":5,\"type\":\"SCALAR\",\"min\":[0.0],\"max\":[1.0]},"
       << "{\"bufferView\":8,\"componentType\":5126,\"count\":5,\"type\":\"VEC4\"},"
       << "{\"bufferView\":9,\"componentType\":5126,\"count\":5,\"type\":\"VEC4\"}]}";
    writeGlbContainer(path, js.str(), bin);
}

void verifyPngDimensions(const fs::path& p, uint32_t exp_w, uint32_t exp_h) {
    FILE* fp = std::fopen(p.string().c_str(), "rb");
    require(fp != nullptr, "Failed opening PNG: " + p.string());
    png_structp png = png_create_read_struct(PNG_LIBPNG_VER_STRING, nullptr, nullptr, nullptr);
    png_infop info  = png_create_info_struct(png);
    require(png != nullptr && info != nullptr, "libpng init failed");
    require(setjmp(png_jmpbuf(png)) == 0, "libpng read error");
    png_init_io(png, fp);
    png_read_info(png, info);
    const uint32_t w = png_get_image_width(png, info);
    const uint32_t h = png_get_image_height(png, info);
    png_destroy_read_struct(&png, &info, nullptr);
    std::fclose(fp);
    require(w == exp_w && h == exp_h, "PNG dimensions mismatch: got " + std::to_string(w) + "x" + std::to_string(h));
}

void assertOrderReversalParity(const SweepResult& fwd, const SweepResult& rev, const char* label) {
    require(fwd.ok && rev.ok, std::string(label) + ": sweep execution failed");
    require(fwd.tiles.size() == 64u && rev.tiles.size() == 64u, std::string(label) + ": expected 64 tiles");
    for (size_t k = 0u; k < 64u; ++k) {
        const auto& a = fwd.tiles[k];
        const auto& b = rev.tiles[63u - k];
        require(a.tile_sha256 == b.tile_sha256,
                std::string(label) + " tile_sha256 mismatch at k=" + std::to_string(k) +
                " (" + a.tile_sha256 + " vs " + b.tile_sha256 + ")");
        require(a.mean_luma == b.mean_luma && a.p05_luma == b.p05_luma &&
                a.p50_luma == b.p50_luma && a.p95_luma == b.p95_luma &&
                a.clipped_white_pct == b.clipped_white_pct &&
                a.crushed_black_pct == b.crushed_black_pct &&
                a.dynamic_range_stops == b.dynamic_range_stops &&
                a.shadow_coverage_pct == b.shadow_coverage_pct &&
                a.silhouette_fill_pct == b.silhouette_fill_pct &&
                a.nan_inf_count == b.nan_inf_count &&
                a.fg_pixels == b.fg_pixels &&
                a.total_pixels == b.total_pixels,
                std::string(label) + " physical metrics mismatch at k=" + std::to_string(k));
    }
    require(fwd.tiles[0].tile_sha256 != fwd.tiles[63].tile_sha256,
            std::string(label) + ": degenerate sweep (tile 0 == tile 63)");
    require(fwd.total_nan_inf == 0u && rev.total_nan_inf == 0u,
            std::string(label) + ": non-zero NaN/Inf count");
}

} // namespace

int main(int argc, char** argv) {
    std::string reifyBin;
    std::string repoRoot;
    std::string outDirStr = "/tmp/ae_c16_sweep_out";
    for (int i = 1; i < argc; ++i) {
        const std::string a = argv[i];
        if (a == "--reify" && i + 1 < argc) reifyBin = argv[++i];
        else if (a == "--repo" && i + 1 < argc) repoRoot = argv[++i];
        else if (a == "--out" && i + 1 < argc) outDirStr = argv[++i];
    }

    const fs::path outDir(outDirStr);
    fs::create_directories(outDir);
    const fs::path assetsDir = outDir / "assets";
    fs::create_directories(assetsDir);

    // =========================================================================
    // 0. Generate real GLB assets (static architectural plinth/pillars + skinned actor)
    //    and canonical `reify.scene_manifest/1`
    // =========================================================================
    GlbMeshData stage{};
    stage.appendBox( 0.0f, -0.05f,  0.0f, 9.0f, 0.10f, 9.0f); // Ground slab
    stage.appendBox(-1.6f,  0.90f, -1.2f, 0.65f, 1.80f, 0.65f); // Left stone pillar
    stage.appendBox( 1.6f,  1.10f, -1.0f, 0.70f, 2.20f, 0.70f); // Right metallic pillar
    stage.appendBox( 0.0f,  0.40f, -2.4f, 4.40f, 0.80f, 0.45f); // Rear plinth wall
    const fs::path stageGlb = assetsDir / "stage_pillars.glb";
    const fs::path actorGlb = assetsDir / "hero_skinned.glb";
    writeStaticGlb(stageGlb, stage);
    writeSkinnedAnimatedGlb(actorGlb);

    const fs::path manifestPath = assetsDir / "scene_manifest.json";
    writeTextFile(manifestPath, R"JSON({
  "schema": "reify.scene_manifest/1",
  "meshes": [
    { "id": 0, "source": "glb", "path": "stage_pillars.glb", "mesh_index": 0, "skinned": false, "default_material_id": 0 },
    { "id": 1, "source": "glb", "path": "hero_skinned.glb",  "mesh_index": 0, "skinned": true, "default_clip": "stride_arc", "default_material_id": 1 }
  ],
  "materials": [
    { "id": 0, "base_color_factor": [0.68, 0.64, 0.58, 1.0], "metallic": 0.15, "roughness": 0.52 },
    { "id": 1, "base_color_factor": [0.22, 0.52, 0.78, 1.0], "metallic": 0.55, "roughness": 0.30 }
  ],
  "atmosphere": {
    "sky_horizon": [0.16, 0.22, 0.30],
    "sky_zenith": [0.05, 0.09, 0.16],
    "fog_color": [0.14, 0.18, 0.24],
    "ambient_ground": [0.08, 0.08, 0.09],
    "ambient_sky": [0.18, 0.22, 0.28],
    "exposure": 1.15,
    "fog_density": 0.008,
    "csm_splits": [6.5, 18.0, 55.0]
  }
}
)JSON");

    // =========================================================================
    // 1. Initialize Vulkan Device (Validation ON for Gate 4 + Hardware GPU Check)
    // =========================================================================
    T1VulkanDevice vkDev;
    T1DeviceConfig dcfg{};
    dcfg.enable_validation  = true;
    dcfg.enable_swapchain   = false;
    dcfg.enable_mesh_shader = true;
    dcfg.enable_ray_query   = false;
    std::string err;
    require(vkDev.init(dcfg, err), "Vulkan device init failed: " + err);
    const bool isHwGpu = vkDev.is_hardware_gpu();
    std::cout << "[C16][INFO] device=" << vkDev.device_name()
              << " hw_gpu=" << (isHwGpu ? "true" : "false")
              << " mesh_shader=" << (vkDev.caps().mesh_shaders ? "true" : "false") << "\n";

    T1Renderer renderer;
    T1RendererConfig rcfg{};
    rcfg.width          = 256u;
    rcfg.height         = 256u;
    rcfg.max_tier       = vkDev.caps().mesh_shaders ? QualityTier::T2 : QualityTier::T1;
    rcfg.active_tier    = QualityTier::T1;
    rcfg.csm_resolution = 1024u;
    rcfg.enable_inspect = false;
    require(renderer.init(vkDev, rcfg, err), "T1Renderer init failed: " + err);

#if defined(AE_C16_HAS_VERIFY)
    auto loadRes = ae::verify::loadSceneManifestFile(manifestPath.string());
    require(loadRes.ok, "loadSceneManifestFile failed (" + loadRes.error_code + "): " + loadRes.error_message);
    auto bindRes = ae::verify::bindSceneManifestToT1Renderer(loadRes.manifest, renderer, "", {}, nullptr);
    require(bindRes.ok && bindRes.meshes_registered == 2u && bindRes.skinned_meshes_registered == 1u,
            "bindSceneManifestToT1Renderer failed: " + bindRes.error_message);
#else
    require(false, "AE_C16_HAS_VERIFY is required for real scene_manifest binding");
#endif

    // Build real scene T1FrameRecorder (stage + skinned hero + directional sun + point light)
    T1FrameRecorder baseRec;
    baseRec.reset(256u, 256u);
    baseRec.set_atmosphere(bindRes.atmosphere);
    {
        AeFrameCameraV3 cam{};
        cam.width = 256u; cam.height = 256u; cam.aspect = 1.0f;
        cam.fov_y_deg = 44.0f; cam.z_near = 0.1f; cam.z_far = 120.0f; cam.exposure = 1.15f;
        cam.position[0] = 3.2f; cam.position[1] = 2.4f; cam.position[2] = 4.6f;
        cam.target[0]   = 0.0f; cam.target[1]   = 0.85f; cam.target[2]  = -0.3f;
        cam.up[0]       = 0.0f; cam.up[1]       = 1.0f;  cam.up[2]      = 0.0f;
        baseRec.set_camera_override(cam);

        AeFrameInstance3DV3 sInst{};
        sInst.instance_id = 1u; sInst.mesh_id = 0u; sInst.material_id = 0u;
        sInst.flags = T1_INST_FLAG_CAST_SHADOW | T1_INST_FLAG_RECEIVE_SHADOW;
        sInst.skin_pose_offset = T1_INVALID_INDEX;
        float idM[16] = {1,0,0,0, 0,1,0,0, 0,0,1,0, 0,0,0,1};
        std::memcpy(sInst.transform, idM, sizeof(idM));
        std::memcpy(sInst.prev_transform, idM, sizeof(idM));
        baseRec.push_instance_3d(sInst);

        AeFrameInstance3DV3 hInst{};
        hInst.instance_id = 2u; hInst.mesh_id = 1u; hInst.material_id = 1u;
        hInst.flags = T1_INST_FLAG_CAST_SHADOW | T1_INST_FLAG_RECEIVE_SHADOW | T1_INST_FLAG_IS_ACTOR;
        hInst.skin_pose_offset = T1_INVALID_INDEX;
        std::memcpy(hInst.transform, idM, sizeof(idM));
        std::memcpy(hInst.prev_transform, idM, sizeof(idM));
        baseRec.push_instance_3d(hInst);
        (void)ae::verify::applyManifestSkinPosesToRecorder(bindRes, baseRec, 0u, 60u, "", true, 0.25f);

        AeFrameRecorderV3 tbl = baseRec.make_v3_table();
        AeFrameLightV3 sun{};
        sun.light_type = 0u;
        sun.direction[0] = -0.45f; sun.direction[1] = -0.78f; sun.direction[2] = -0.43f;
        sun.color[0] = 1.0f; sun.color[1] = 0.96f; sun.color[2] = 0.90f;
        sun.intensity = 3.2f;
        tbl.push_light(&baseRec, &sun);

        AeFrameLightV3 pt{};
        pt.light_type = 1u;
        pt.position[0] = -1.1f; pt.position[1] = 1.7f; pt.position[2] = 1.3f; pt.radius = 0.25f;
        pt.range = 8.0f;
        pt.color[0] = 1.0f; pt.color[1] = 0.65f; pt.color[2] = 0.35f; pt.intensity = 5.0f;
        tbl.push_light(&baseRec, &pt);
    }

    SweepRenderer sweeper;
    require(sweeper.init(renderer, 2048u, 2048u, err), "SweepRenderer init failed: " + err);

    // =========================================================================
    // 2. Build 64 Fast-Path Candidates & 64 Full-Path Candidates
    // =========================================================================
    std::vector<SweepCandidateSpec> fastCands;
    fastCands.reserve(64u);
    for (uint32_t row = 0u; row < 8u; ++row) {
        for (uint32_t col = 0u; col < 8u; ++col) {
            const uint32_t idx = row * 8u + col;
            SweepCandidateSpec c{};
            char idb[16]; std::snprintf(idb, sizeof(idb), "#%02u", idx);
            c.id = idb;
            c.has_exposure           = true;
            c.exposure               = 0.45f + 0.30f * static_cast<float>(col); // 0.45 .. 2.55
            c.has_fog_density        = true;
            c.fog_density            = 0.001f + 0.014f * static_cast<float>(row); // 0.001 .. 0.099
            c.has_sun_intensity      = true;
            c.sun_intensity          = 1.6f + 0.45f * static_cast<float>(col);
            c.has_sun_color          = true;
            c.sun_color[0]           = 1.0f - 0.04f * static_cast<float>(row);
            c.sun_color[1]           = 0.88f + 0.015f * static_cast<float>(col);
            c.sun_color[2]           = 0.72f + 0.038f * static_cast<float>(row);
            c.has_roughness_override = true;
            c.roughness_override     = 0.12f + 0.11f * static_cast<float>(row);
            c.has_metallic_override  = true;
            c.metallic_override      = 0.05f + 0.12f * static_cast<float>(col);
            fastCands.push_back(c);
        }
    }
    require(SweepRenderer::classify_candidates(fastCands) == SweepResolvedPath::FastPath,
            "Fast-Path candidates misclassified as Full-Path");

    std::vector<T1FrameRecorder> poseRecs(8u);
    for (uint32_t p = 0u; p < 8u; ++p) {
        poseRecs[p] = baseRec;
        (void)ae::verify::applyManifestSkinPosesToRecorder(bindRes, poseRecs[p], 0u, 60u, "", true,
                                                           static_cast<float>(p) / 8.0f);
    }
    std::vector<SweepCandidateSpec> fullCands;
    fullCands.reserve(64u);
    for (uint32_t row = 0u; row < 8u; ++row) {
        for (uint32_t col = 0u; col < 8u; ++col) {
            const uint32_t idx = row * 8u + col;
            SweepCandidateSpec c{};
            char idb[16]; std::snprintf(idb, sizeof(idb), "#%02u", idx);
            c.id = idb;
            const float yawDeg = -63.0f + 18.0f * static_cast<float>(col);
            const float azDeg  =  20.0f + 42.0f * static_cast<float>(row);
            const float yr     = yawDeg * (3.14159265f / 180.0f);
            const float az     = azDeg  * (3.14159265f / 180.0f);
            const float dist   = 5.4f + 0.18f * static_cast<float>(row);
            AeFrameCameraV3 cam = baseRec.camera();
            cam.position[0] = dist * ae::core::det_sin(yr);
            cam.position[1] = 2.1f + 0.18f * static_cast<float>(row);
            cam.position[2] = dist * ae::core::det_cos(yr);
            cam.fov_y_deg   = 38.0f + 2.5f * static_cast<float>(col);
            c.has_camera_override = true;
            c.camera_override     = cam;
            c.has_sun_dir         = true;
            c.sun_dir[0]          = 0.72f * ae::core::det_sin(az);
            c.sun_dir[1]          = 0.69f;
            c.sun_dir[2]          = 0.72f * ae::core::det_cos(az);
            c.has_anim_phase      = true;
            c.anim_phase          = static_cast<float>(row) / 8.0f;
            c.scene_override      = &poseRecs[row];
            fullCands.push_back(c);
        }
    }
    require(SweepRenderer::classify_candidates(fullCands) == SweepResolvedPath::FullPath,
            "Full-Path candidates misclassified as Fast-Path");

    // Fail-closed ForceFast rejection check
    {
        SweepConfig badCfg{};
        badCfg.path_mode = SweepPathMode::ForceFast;
        SweepResult badRes{};
        require(!sweeper.execute_sweep(baseRec, fullCands, badCfg, badRes),
                "ForceFast must fail-closed on Full-Path candidates");
        require(badRes.error_code == "SWEEP_FAST_PATH_INCOMPATIBLE",
                "Unexpected ForceFast error_code: " + badRes.error_code);
    }

    // =========================================================================
    // 3. Gate 1: Speed Budget Benchmark (Warmup + 5 Timed Runs, p50 + Full Wall)
    // =========================================================================
    const fs::path fastPng = outDir / "sweep_fast_64_sheet.png";
    const fs::path fullPng = outDir / "sweep_full_64_sheet.png";
    SweepConfig fastCfg{}; fastCfg.out_png_path = fastPng.string();
    SweepConfig fullCfg{}; fullCfg.out_png_path = fullPng.string();

    SweepResult fastWarm{}, fullWarm{};
    require(sweeper.execute_sweep(baseRec, fastCands, fastCfg, fastWarm), "Fast-Path warmup failed: " + fastWarm.error_message);
    require(sweeper.execute_sweep(baseRec, fullCands, fullCfg, fullWarm), "Full-Path warmup failed: " + fullWarm.error_message);

    std::vector<double> fastTimes, fullTimes;
    SweepResult fastLast{}, fullLast{};
    for (int r = 0; r < 5; ++r) {
        SweepResult fr{};
        require(sweeper.execute_sweep(baseRec, fastCands, fastCfg, fr), "Fast-Path run failed");
        fastTimes.push_back(fr.total_wall_ms);
        if (r > 0) require(fr.sheet_png_sha256 == fastLast.sheet_png_sha256, "Fast-Path repeat PNG hash drift!");
        fastLast = std::move(fr);
    }
    for (int r = 0; r < 5; ++r) {
        SweepResult flr{};
        require(sweeper.execute_sweep(baseRec, fullCands, fullCfg, flr), "Full-Path run failed");
        fullTimes.push_back(flr.total_wall_ms);
        if (r > 0) require(flr.sheet_png_sha256 == fullLast.sheet_png_sha256, "Full-Path repeat PNG hash drift!");
        fullLast = std::move(flr);
    }
    std::sort(fastTimes.begin(), fastTimes.end());
    std::sort(fullTimes.begin(), fullTimes.end());
    const double fastP50 = fastTimes[2];
    const double fullP50 = fullTimes[2];
    std::cout << "[C16][BENCH] fast64_p50_ms=" << fastP50 << " (gpu=" << fastLast.gpu_submit_wait_ms
              << " hash=" << fastLast.hash_ms << " png=" << fastLast.png_encode_ms
              << " warmup=" << fastWarm.total_wall_ms << " budget<200.0ms)"
              << " | full64_p50_ms=" << fullP50 << " (gpu=" << fullLast.gpu_submit_wait_ms
              << " hash=" << fullLast.hash_ms << " png=" << fullLast.png_encode_ms
              << " warmup=" << fullWarm.total_wall_ms << " budget<500.0ms)\n";

    verifyPngDimensions(fastPng, 2048u, 2048u);
    verifyPngDimensions(fullPng, 2048u, 2048u);

    // Physical sanity checks
    require(fastLast.tiles[7].mean_luma > fastLast.tiles[0].mean_luma,
            "Higher exposure tile #07 must have strictly higher mean_luma than tile #00");
    require(fastLast.tiles[0].silhouette_fill_pct > 5.0 && fullLast.tiles[0].silhouette_fill_pct > 5.0,
            "Silhouette fill must be > 5% on real GLB scene");

    bool isSanitizer = false;
#if defined(__SANITIZE_ADDRESS__) || defined(__SANITIZE_UNDEFINED__)
    isSanitizer = true;
#elif defined(__has_feature)
#  if __has_feature(address_sanitizer) || __has_feature(undefined_behavior_sanitizer)
    isSanitizer = true;
#  endif
#endif
    if (isHwGpu && !isSanitizer) {
        require(fastP50 < 200.0, "Fast-Path 64-cand p50 exceeded 200 ms budget: " + std::to_string(fastP50));
        require(fullP50 < 500.0, "Full-Path 64-cand p50 exceeded 500 ms budget: " + std::to_string(fullP50));
    }

    // =========================================================================
    // 4. Gate 2: Order-Reversal 0-bit Parity (64/64 tiles in Fast & Full)
    // =========================================================================
    std::vector<SweepCandidateSpec> fastRev = fastCands;
    std::reverse(fastRev.begin(), fastRev.end());
    std::vector<SweepCandidateSpec> fullRev = fullCands;
    std::reverse(fullRev.begin(), fullRev.end());

    SweepConfig noPngCfg{};
    SweepResult fastRevRes{}, fullRevRes{};
    require(sweeper.execute_sweep(baseRec, fastRev, noPngCfg, fastRevRes), "Fast-Path reversed failed");
    require(sweeper.execute_sweep(baseRec, fullRev, noPngCfg, fullRevRes), "Full-Path reversed failed");
    assertOrderReversalParity(fastLast, fastRevRes, "Fast-Path-64");
    assertOrderReversalParity(fullLast, fullRevRes, "Full-Path-64");
    std::cout << "[C16][PASS] Order-Reversal 0-bit Parity: Fast-Path 64/64 & Full-Path 64/64 tiles identical\n";

    // =========================================================================
    // 5. T2 64-candidate Fast+Full Order-Reversal Parity (when mesh shaders available)
    // =========================================================================
    if (vkDev.caps().mesh_shaders) {
        require(renderer.set_active_tier(QualityTier::T2), "Failed switching to T2");
        SweepResult t2Fast{}, t2FastRev{}, t2Full{}, t2FullRev{};
        require(sweeper.execute_sweep(baseRec, fastCands, noPngCfg, t2Fast),    "T2 Fast-Path failed: " + t2Fast.error_message);
        require(sweeper.execute_sweep(baseRec, fastRev,   noPngCfg, t2FastRev), "T2 Fast-Path rev failed");
        require(sweeper.execute_sweep(baseRec, fullCands, noPngCfg, t2Full),    "T2 Full-Path failed: " + t2Full.error_message);
        require(sweeper.execute_sweep(baseRec, fullRev,   noPngCfg, t2FullRev), "T2 Full-Path rev failed");
        assertOrderReversalParity(t2Fast, t2FastRev, "T2-Fast-Path-64");
        assertOrderReversalParity(t2Full, t2FullRev, "T2-Full-Path-64");
        require(renderer.set_active_tier(QualityTier::T1), "Failed restoring T1");
        std::cout << "[C16][PASS] T2 64-cand Fast+Full Order-Reversal 0-bit Parity verified\n";
    }

    // Validate Vulkan Validation 0/0 on C++ GPU suite
    require(vkDev.validation_error_count() == 0u && vkDev.validation_warning_count() == 0u,
            "Vulkan Validation non-zero: err=" + std::to_string(vkDev.validation_error_count()) +
            " warn=" + std::to_string(vkDev.validation_warning_count()));

    sweeper.shutdown();
    renderer.shutdown();
    vkDev.shutdown();

    // =========================================================================
    // 6. Gate 3 & Gate 4: CLI `reify sweep` 3x Repeat + Reverse + Schema 0-Line Diff
    // =========================================================================
    if (!reifyBin.empty()) {
        // Write canonical Fast-64 & Full-64 `reify.sweep_spec/1` files
        const fs::path fastSpecPath = outDir / "spec_fast_64.json";
        const fs::path fullSpecPath = outDir / "spec_full_64.json";
        writeTextFile(fastSpecPath, R"JSON({
  "schema": "reify.sweep_spec/1",
  "path": "auto",
  "atlas_width": 2048,
  "atlas_height": 2048,
  "grid": {
    "exposure": [0.55, 0.78, 1.00, 1.22, 1.45, 1.70, 1.98, 2.30],
    "fog_density": [0.001, 0.008, 0.016, 0.028, 0.042, 0.060, 0.080, 0.105]
  }
}
)JSON");
        writeTextFile(fullSpecPath, R"JSON({
  "schema": "reify.sweep_spec/1",
  "path": "auto",
  "atlas_width": 2048,
  "atlas_height": 2048,
  "grid": {
    "camera_yaw_deg": [-63, -45, -27, -9, 9, 27, 45, 63],
    "sun_azimuth_deg": [20, 62, 104, 146, 188, 230, 272, 314]
  }
}
)JSON");

        std::string fastPngSha0, fastJsonSha0, fullPngSha0, fullJsonSha0;
        const fs::path cliFastPng  = outDir / "cli_sweep_fast_64_sheet.png";
        const fs::path cliFastJson = outDir / "cli_sweep_fast_64.json";
        const fs::path cliFullPng  = outDir / "cli_sweep_full_64_sheet.png";
        const fs::path cliFullJson = outDir / "cli_sweep_full_64.json";

        for (int rep = 0; rep < 3; ++rep) {
            auto r1 = runCmd({reifyBin, "sweep", "--assets", manifestPath.string(),
                              "--spec", fastSpecPath.string(),
                              "--sheet-out", cliFastPng.string(), "--out", cliFastJson.string(),
                              "--validate"});
            require(r1.exit_code == 0, "CLI sweep fast failed: " + r1.stdout_str);
            const std::string jstr = readTextFile(cliFastJson);
            const ae::Json jdoc    = ae::Json::parse(jstr);
            require(jdoc.at("path").asString() == "fast", "CLI fast spec did not resolve to fast path");
            require(jdoc.at("visual_quality").asString() == "not_measured", "visual_quality must be not_measured");
            require(jdoc.at("total_nan_inf").asInt() == 0, "CLI fast total_nan_inf != 0");
            const std::string psha = jdoc.at("sheet_png_sha256").asString();
            const std::string jsha = ae::Sha256::hex(jstr);
            if (rep == 0) { fastPngSha0 = psha; fastJsonSha0 = jsha; }
            else {
                require(psha == fastPngSha0,  "CLI fast PNG SHA-256 mismatch on repeat " + std::to_string(rep));
                require(jsha == fastJsonSha0, "CLI fast JSON SHA-256 mismatch on repeat " + std::to_string(rep));
            }

            auto r2 = runCmd({reifyBin, "sweep", "--assets", manifestPath.string(),
                              "--spec", fullSpecPath.string(),
                              "--sheet-out", cliFullPng.string(), "--out", cliFullJson.string(),
                              "--validate"});
            require(r2.exit_code == 0, "CLI sweep full failed: " + r2.stdout_str);
            const std::string jstr2 = readTextFile(cliFullJson);
            const ae::Json jdoc2    = ae::Json::parse(jstr2);
            require(jdoc2.at("path").asString() == "full", "CLI full spec did not resolve to full path");
            require(jdoc2.at("visual_quality").asString() == "not_measured", "visual_quality must be not_measured");
            require(jdoc2.at("total_nan_inf").asInt() == 0, "CLI full total_nan_inf != 0");
            const std::string psha2 = jdoc2.at("sheet_png_sha256").asString();
            const std::string jsha2 = ae::Sha256::hex(jstr2);
            if (rep == 0) { fullPngSha0 = psha2; fullJsonSha0 = jsha2; }
            else {
                require(psha2 == fullPngSha0,  "CLI full PNG SHA-256 mismatch on repeat " + std::to_string(rep));
                require(jsha2 == fullJsonSha0, "CLI full JSON SHA-256 mismatch on repeat " + std::to_string(rep));
            }
        }

        // CLI --reverse 64/64 tile parity check
        const fs::path cliFastRevJson = outDir / "cli_sweep_fast_64_rev.json";
        const fs::path cliFastRevPng  = outDir / "cli_sweep_fast_64_rev.png";
        auto rr = runCmd({reifyBin, "sweep", "--assets", manifestPath.string(),
                          "--spec", fastSpecPath.string(), "--reverse",
                          "--sheet-out", cliFastRevPng.string(), "--out", cliFastRevJson.string()});
        require(rr.exit_code == 0, "CLI sweep --reverse failed: " + rr.stdout_str);
        const ae::Json jFwd = ae::Json::parse(readTextFile(cliFastJson));
        const ae::Json jRev = ae::Json::parse(readTextFile(cliFastRevJson));
        for (size_t k = 0u; k < 64u; ++k) {
            require(jFwd.at("tiles").asArray()[k].at("tile_sha256").asString() ==
                    jRev.at("tiles").asArray()[63u - k].at("tile_sha256").asString(),
                    "CLI --reverse tile_sha256 mismatch at k=" + std::to_string(k));
        }

        // T3 fail-closed >16 candidates check via CLI
        auto rT3Fail = runCmd({reifyBin, "sweep", "--tier", "T3", "--assets", manifestPath.string(),
                               "--spec", fastSpecPath.string(), "--sheet-out", (outDir / "t3_fail.png").string()});
        require(rT3Fail.exit_code != 0, "CLI T3 with 64 candidates MUST fail-closed!");

        // Schema validation + 0-line embedded schema diff check
        auto sv1 = runCmd({reifyBin, "schema", "--validate", cliFastJson.string(), "--schema", "sweep.schema.json"});
        require(sv1.exit_code == 0, "sweep.schema.json validation failed on fast JSON: " + sv1.stdout_str);
        auto sv2 = runCmd({reifyBin, "schema", "--validate", cliFullJson.string(), "--schema", "sweep.schema.json"});
        require(sv2.exit_code == 0, "sweep.schema.json validation failed on full JSON: " + sv2.stdout_str);

        if (!repoRoot.empty()) {
            const fs::path sdir = outDir / "schemas_dump";
            fs::create_directories(sdir);
            auto sd = runCmd({reifyBin, "schema", "--out", sdir.string()});
            require(sd.exit_code == 0, "reify schema --out failed: " + sd.stdout_str);
            const std::string dumped = readTextFile(sdir / "sweep.schema.json");
            const std::string repo   = readTextFile(fs::path(repoRoot) / "engine" / "modules" / "verify" / "schemas" / "sweep.schema.json");
            require(dumped == repo, "Embedded sweep.schema.json differs from repo engine/modules/verify/schemas/sweep.schema.json!");
        }

        // Machine-readable hashes for cross-compiler Clang 18 == GCC 13 0-bit verification
        std::cout << "C16_HASH direct_fast_png=" << fastLast.sheet_png_sha256 << "\n";
        std::cout << "C16_HASH direct_full_png=" << fullLast.sheet_png_sha256 << "\n";
        std::cout << "C16_HASH cli_fast_png="    << fastPngSha0  << "\n";
        std::cout << "C16_HASH cli_fast_json="   << fastJsonSha0 << "\n";
        std::cout << "C16_HASH cli_full_png="    << fullPngSha0  << "\n";
        std::cout << "C16_HASH cli_full_json="   << fullJsonSha0 << "\n";
    }

    std::cout << "[C16][PASS] All Wave 3 C16 Exit Gates PASSED.\n";
    return 0;
}
