// tests/verify/ae_c15_vision_sheet_test.cpp
// Wave 3 C15 Unforgeable Exit-Gate Verification & Benchmark Suite:
//   Gate 1: Real multi-GLB static + skinned animated GLB rendering integrity (0% cube stubs, 0% GUI chrome)
//           - Turntable 2048x1024 (8 tiles, all fill_ratio > 0.02, nan_inf == 0)
//           - True Orthographic projection proof: identical-size pillars separated by 2.80 m in depth
//             project to IDENTICAL pixel width & height (<= 2 px raster quantization, 0.000 distortion)
//           - Tile [7] SILHOUETTE | CLAY SPLIT proof: left half 100% binary white/black, right half neutral gray clay
//           - Motion-Strip 2048x1024: 8 distinct animated keyframes + onion-skin hero + 3D trajectory lines
//   Gate 2: End-to-end single CLI wall-clock latency budget on hardware GPU (warmed p50/avg):
//           - --sheet turntable   < 250 ms
//           - --sheet motion-strip < 350 ms
//   Gate 3: 3-run 0-bit SHA-256 identity for turntable_sheet.png, motion_strip_sheet.png, vision_sheet.json
//           (plus machine-readable hash lines for cross-compiler Clang 18 == GCC 13 comparison)
//   Gate 4: Embedded schema 0-line diff (`scene_manifest.schema.json` == `reify schema --out`) + C05 validator pass
//   Gate 5: Vulkan validation 0 errors / 0 warnings under `--validate`

#include "ae/core/det_math.hpp"
#include "ae/gfx/t1_renderer.hpp"
#include "ae/json.hpp"
#include "ae/sha256.hpp"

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
using namespace ae;

namespace {

void require(bool cond, const std::string& msg) {
    if (!cond) {
        std::cerr << "[C15][FAIL] " << msg << "\n";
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

Json parseFirstJson(const std::string& raw) {
    const size_t pos = raw.find('{');
    require(pos != std::string::npos, "Expected JSON object, got: " + raw);
    return Json::parse(raw.substr(pos));
}

std::string readFileString(const fs::path& p) {
    std::ifstream f(p, std::ios::binary);
    require(static_cast<bool>(f), "Cannot read file: " + p.string());
    std::ostringstream ss;
    ss << f.rdbuf();
    return ss.str();
}

std::string sha256File(const fs::path& p) {
    const std::string s = readFileString(p);
    Sha256 sha;
    sha.update(s.data(), s.size());
    auto dig = sha.finalBytes();
    return Sha256::toHex(dig.data());
}

struct PngImage {
    uint32_t             width  = 0u;
    uint32_t             height = 0u;
    std::vector<uint8_t> rgb;
};

PngImage readPngRgb24(const fs::path& p) {
    FILE* fp = std::fopen(p.string().c_str(), "rb");
    require(fp != nullptr, "Failed to open PNG: " + p.string());
    png_structp png = png_create_read_struct(PNG_LIBPNG_VER_STRING, nullptr, nullptr, nullptr);
    png_infop info  = png_create_info_struct(png);
    require(png != nullptr && info != nullptr, "libpng read init failed");
    require(setjmp(png_jmpbuf(png)) == 0, "libpng read error");
    png_init_io(png, fp);
    png_read_info(png, info);
    const uint32_t w = png_get_image_width(png, info);
    const uint32_t h = png_get_image_height(png, info);
    const int ct     = png_get_color_type(png, info);
    const int bd     = png_get_bit_depth(png, info);
    if (bd == 16) png_set_strip_16(png);
    if (ct == PNG_COLOR_TYPE_PALETTE) png_set_palette_to_rgb(png);
    if (ct == PNG_COLOR_TYPE_GRAY && bd < 8) png_set_expand_gray_1_2_4_to_8(png);
    if (ct == PNG_COLOR_TYPE_GRAY || ct == PNG_COLOR_TYPE_GRAY_ALPHA) png_set_gray_to_rgb(png);
    if (ct & PNG_COLOR_MASK_ALPHA) png_set_strip_alpha(png);
    png_read_update_info(png, info);

    PngImage out{};
    out.width  = w;
    out.height = h;
    out.rgb.resize(static_cast<size_t>(w) * h * 3u);
    std::vector<png_bytep> rows(h);
    for (uint32_t y = 0u; y < h; ++y) {
        rows[y] = out.rgb.data() + static_cast<size_t>(y) * w * 3u;
    }
    png_read_image(png, rows.data());
    png_destroy_read_struct(&png, &info, nullptr);
    std::fclose(fp);
    return out;
}

// =========================================================================
// Self-contained glTF 2.0 Binary (.glb) Generator (Static & Skinned+Anim)
// =========================================================================
struct GlbMeshData {
    std::vector<float>    pos;     // 3 floats / vert
    std::vector<float>    nrm;     // 3 floats / vert
    std::vector<float>    uv;      // 2 floats / vert
    std::vector<uint16_t> joints;  // 4 u16 / vert (optional)
    std::vector<float>    weights; // 4 floats / vert (optional)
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
    require(static_cast<bool>(f), "Failed to open GLB for write: " + path.string());
    auto w32 = [&](uint32_t v) { f.write(reinterpret_cast<const char*>(&v), 4); };
    w32(0x46546C67u); // "glTF"
    w32(2u);
    w32(totalLen);
    w32(static_cast<uint32_t>(jpad.size()));
    w32(0x4E4F534Au); // "JSON"
    f.write(jpad.data(), static_cast<std::streamsize>(jpad.size()));
    w32(static_cast<uint32_t>(bpad.size()));
    w32(0x004E4942u); // "BIN\0"
    f.write(reinterpret_cast<const char*>(bpad.data()), static_cast<std::streamsize>(bpad.size()));
    require(f.good(), "Failed writing GLB: " + path.string());
}

void writeStaticGlb(const fs::path& path, const GlbMeshData& m) {
    const uint32_t vcnt = static_cast<uint32_t>(m.pos.size() / 3u);
    const uint32_t icnt = static_cast<uint32_t>(m.indices.size());
    float pmin[3] = { 1e30f,  1e30f,  1e30f};
    float pmax[3] = {-1e30f, -1e30f, -1e30f};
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
    js << "{"
       << "\"asset\":{\"version\":\"2.0\"},"
       << "\"scene\":0,\"scenes\":[{\"nodes\":[0]}],"
       << "\"nodes\":[{\"mesh\":0}],"
       << "\"meshes\":[{\"primitives\":[{\"attributes\":{\"POSITION\":0,\"NORMAL\":1,\"TEXCOORD_0\":2},\"indices\":3}]}],"
       << "\"buffers\":[{\"byteLength\":" << bin.size() << "}],"
       << "\"bufferViews\":["
       << "{\"buffer\":0,\"byteOffset\":" << offPos << ",\"byteLength\":" << (m.pos.size() * 4u) << "},"
       << "{\"buffer\":0,\"byteOffset\":" << offNrm << ",\"byteLength\":" << (m.nrm.size() * 4u) << "},"
       << "{\"buffer\":0,\"byteOffset\":" << offUv  << ",\"byteLength\":" << (m.uv.size()  * 4u) << "},"
       << "{\"buffer\":0,\"byteOffset\":" << offIdx << ",\"byteLength\":" << (m.indices.size() * 4u) << "}"
       << "],"
       << "\"accessors\":["
       << "{\"bufferView\":0,\"componentType\":5126,\"count\":" << vcnt << ",\"type\":\"VEC3\",\"min\":["
       << pmin[0] << "," << pmin[1] << "," << pmin[2] << "],\"max\":[" << pmax[0] << "," << pmax[1] << "," << pmax[2] << "]},"
       << "{\"bufferView\":1,\"componentType\":5126,\"count\":" << vcnt << ",\"type\":\"VEC3\"},"
       << "{\"bufferView\":2,\"componentType\":5126,\"count\":" << vcnt << ",\"type\":\"VEC2\"},"
       << "{\"bufferView\":3,\"componentType\":5125,\"count\":" << icnt << ",\"type\":\"SCALAR\"}"
       << "]}";
    writeGlbContainer(path, js.str(), bin);
}

// Writes a real articulated 4-bone skinned GLB with inverseBindMatrices + 5-keyframe TRS clip "stride_arc"
void writeSkinnedAnimatedGlb(const fs::path& path) {
    GlbMeshData m{};
    // Joint 0: root/pelvis at (0, 0.70, 0)
    // Joint 1: torso/head  at (0, 1.15, 0)  (child of 0, local +0.45 Y)
    // Joint 2: left_arm    at (-0.36, 1.28, 0) (child of 1, local -0.36 X, +0.13 Y)
    // Joint 3: right_arm   at (+0.36, 1.28, 0) (child of 1, local +0.36 X, +0.13 Y)
    // Lower legs & pelvis weighted to Joint 0
    m.appendBox(-0.14f, 0.34f, 0.0f, 0.16f, 0.68f, 0.18f, 0u, 0u, 1.0f, 0.0f);
    m.appendBox( 0.14f, 0.34f, 0.0f, 0.16f, 0.68f, 0.18f, 0u, 0u, 1.0f, 0.0f);
    m.appendBox( 0.00f, 0.76f, 0.0f, 0.44f, 0.24f, 0.24f, 0u, 1u, 0.7f, 0.3f);
    // Chest & head weighted to Joint 1
    m.appendBox( 0.00f, 1.12f, 0.0f, 0.50f, 0.48f, 0.28f, 1u, 0u, 0.85f, 0.15f);
    m.appendBox( 0.00f, 1.54f, 0.02f, 0.28f, 0.30f, 0.28f, 1u, 1u, 1.0f, 0.0f);
    // Left arm (extremity leaf Joint 2)
    m.appendBox(-0.38f, 1.06f, 0.02f, 0.15f, 0.52f, 0.16f, 2u, 1u, 0.85f, 0.15f);
    // Right arm (extremity leaf Joint 3)
    m.appendBox( 0.38f, 1.06f, 0.02f, 0.15f, 0.52f, 0.16f, 3u, 1u, 0.85f, 0.15f);

    const uint32_t vcnt = static_cast<uint32_t>(m.pos.size() / 3u);
    const uint32_t icnt = static_cast<uint32_t>(m.indices.size());
    float pmin[3] = { 1e30f,  1e30f,  1e30f};
    float pmax[3] = {-1e30f, -1e30f, -1e30f};
    for (uint32_t i = 0u; i < vcnt; ++i) {
        for (int k = 0; k < 3; ++k) {
            pmin[k] = std::min(pmin[k], m.pos[i * 3u + k]);
            pmax[k] = std::max(pmax[k], m.pos[i * 3u + k]);
        }
    }

    // Inverse bind matrices (column-major translation inverses of bind world positions)
    auto makeInvT = [](float x, float y, float z) {
        return std::array<float, 16>{
            1,0,0,0, 0,1,0,0, 0,0,1,0, -x,-y,-z,1
        };
    };
    std::vector<float> ibms;
    auto pushIbm = [&](const std::array<float, 16>& a) { ibms.insert(ibms.end(), a.begin(), a.end()); };
    pushIbm(makeInvT( 0.00f, 0.70f, 0.0f));
    pushIbm(makeInvT( 0.00f, 1.15f, 0.0f));
    pushIbm(makeInvT(-0.36f, 1.28f, 0.0f));
    pushIbm(makeInvT( 0.36f, 1.28f, 0.0f));

    // Animation clip "stride_arc": 5 keyframes over [0.0 .. 1.0] s
    const float times[5] = {0.0f, 0.25f, 0.50f, 0.75f, 1.0f};
    auto quatX = [](double deg) -> std::array<float, 4> {
        const double h = (deg * 3.14159265358979323846 / 180.0) * 0.5;
        return {static_cast<float>(ae::core::det_sin(h)), 0.0f, 0.0f, static_cast<float>(ae::core::det_cos(h))};
    };
    auto quatY = [](double deg) -> std::array<float, 4> {
        const double h = (deg * 3.14159265358979323846 / 180.0) * 0.5;
        return {0.0f, static_cast<float>(ae::core::det_sin(h)), 0.0f, static_cast<float>(ae::core::det_cos(h))};
    };

    std::vector<float> rotTorso, rotLeft, rotRight;
    const double tDeg[5] = {0.0,  14.0,  0.0, -14.0, 0.0};
    const double lDeg[5] = {0.0,  42.0,  0.0, -42.0, 0.0};
    const double rDeg[5] = {0.0, -42.0,  0.0,  42.0, 0.0};
    for (int k = 0; k < 5; ++k) {
        auto qt = quatY(tDeg[k]); rotTorso.insert(rotTorso.end(), qt.begin(), qt.end());
        auto ql = quatX(lDeg[k]); rotLeft.insert(rotLeft.end(),   ql.begin(), ql.end());
        auto qr = quatX(rDeg[k]); rotRight.insert(rotRight.end(), qr.begin(), qr.end());
    }

    std::vector<uint8_t> bin;
    uint32_t offPos=0, offNrm=0, offUv=0, offJnt=0, offWgt=0, offIdx=0, offIbm=0, offTim=0, offRt=0, offRl=0, offRr=0;
    appendAligned(bin, m.pos.data(),     m.pos.size()     * sizeof(float),    offPos);
    appendAligned(bin, m.nrm.data(),     m.nrm.size()     * sizeof(float),    offNrm);
    appendAligned(bin, m.uv.data(),      m.uv.size()      * sizeof(float),    offUv);
    appendAligned(bin, m.joints.data(),  m.joints.size()  * sizeof(uint16_t), offJnt);
    appendAligned(bin, m.weights.data(), m.weights.size() * sizeof(float),    offWgt);
    appendAligned(bin, m.indices.data(), m.indices.size() * sizeof(uint32_t), offIdx);
    appendAligned(bin, ibms.data(),      ibms.size()      * sizeof(float),    offIbm);
    appendAligned(bin, times,            sizeof(times),                       offTim);
    appendAligned(bin, rotTorso.data(),  rotTorso.size()  * sizeof(float),    offRt);
    appendAligned(bin, rotLeft.data(),   rotLeft.size()   * sizeof(float),    offRl);
    appendAligned(bin, rotRight.data(),  rotRight.size()  * sizeof(float),    offRr);

    // Node 0: Skinned mesh node; Nodes 1..4: joints [root, torso, left_arm, right_arm]
    std::ostringstream js;
    js << "{"
       << "\"asset\":{\"version\":\"2.0\"},"
       << "\"scene\":0,\"scenes\":[{\"nodes\":[0,1]}],"
       << "\"nodes\":["
       << "{\"name\":\"actor_mesh\",\"mesh\":0,\"skin\":0},"
       << "{\"name\":\"root\",\"translation\":[0.0,0.70,0.0],\"children\":[2]},"
       << "{\"name\":\"torso\",\"translation\":[0.0,0.45,0.0],\"children\":[3,4]},"
       << "{\"name\":\"left_arm\",\"translation\":[-0.36,0.13,0.0]},"
       << "{\"name\":\"right_arm\",\"translation\":[0.36,0.13,0.0]}"
       << "],"
       << "\"skins\":[{\"inverseBindMatrices\":6,\"joints\":[1,2,3,4],\"skeleton\":1}],"
       << "\"meshes\":[{\"primitives\":[{\"attributes\":{"
       << "\"POSITION\":0,\"NORMAL\":1,\"TEXCOORD_0\":2,\"JOINTS_0\":3,\"WEIGHTS_0\":4},\"indices\":5}]}],"
       << "\"animations\":[{\"name\":\"stride_arc\","
       << "\"samplers\":["
       << "{\"input\":7,\"interpolation\":\"LINEAR\",\"output\":8},"
       << "{\"input\":7,\"interpolation\":\"LINEAR\",\"output\":9},"
       << "{\"input\":7,\"interpolation\":\"LINEAR\",\"output\":10}"
       << "],"
       << "\"channels\":["
       << "{\"sampler\":0,\"target\":{\"node\":2,\"path\":\"rotation\"}},"
       << "{\"sampler\":1,\"target\":{\"node\":3,\"path\":\"rotation\"}},"
       << "{\"sampler\":2,\"target\":{\"node\":4,\"path\":\"rotation\"}}"
       << "]}],"
       << "\"buffers\":[{\"byteLength\":" << bin.size() << "}],"
       << "\"bufferViews\":["
       << "{\"buffer\":0,\"byteOffset\":" << offPos << ",\"byteLength\":" << (m.pos.size() * 4u) << "},"
       << "{\"buffer\":0,\"byteOffset\":" << offNrm << ",\"byteLength\":" << (m.nrm.size() * 4u) << "},"
       << "{\"buffer\":0,\"byteOffset\":" << offUv  << ",\"byteLength\":" << (m.uv.size() * 4u) << "},"
       << "{\"buffer\":0,\"byteOffset\":" << offJnt << ",\"byteLength\":" << (m.joints.size() * 2u) << "},"
       << "{\"buffer\":0,\"byteOffset\":" << offWgt << ",\"byteLength\":" << (m.weights.size() * 4u) << "},"
       << "{\"buffer\":0,\"byteOffset\":" << offIdx << ",\"byteLength\":" << (m.indices.size() * 4u) << "},"
       << "{\"buffer\":0,\"byteOffset\":" << offIbm << ",\"byteLength\":" << (ibms.size() * 4u) << "},"
       << "{\"buffer\":0,\"byteOffset\":" << offTim << ",\"byteLength\":" << sizeof(times) << "},"
       << "{\"buffer\":0,\"byteOffset\":" << offRt  << ",\"byteLength\":" << (rotTorso.size() * 4u) << "},"
       << "{\"buffer\":0,\"byteOffset\":" << offRl  << ",\"byteLength\":" << (rotLeft.size() * 4u) << "},"
       << "{\"buffer\":0,\"byteOffset\":" << offRr  << ",\"byteLength\":" << (rotRight.size() * 4u) << "}"
       << "],"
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
       << "{\"bufferView\":9,\"componentType\":5126,\"count\":5,\"type\":\"VEC4\"},"
       << "{\"bufferView\":10,\"componentType\":5126,\"count\":5,\"type\":\"VEC4\"}"
       << "]}";
    writeGlbContainer(path, js.str(), bin);
}

struct ColorBox {
    int32_t min_x = 100000, min_y = 100000, max_x = -1, max_y = -1;
    uint32_t count = 0u;
    int32_t width()  const { return (count > 0u) ? (max_x - min_x + 1) : 0; }
    int32_t height() const { return (count > 0u) ? (max_y - min_y + 1) : 0; }
};

template <typename Pred>
ColorBox findColorBoxInTile(const PngImage& img, uint32_t ox, uint32_t oy, uint32_t tw, uint32_t th, Pred pred) {
    ColorBox b{};
    // Skip top 22px label margin & bottom 30px scale-bar margin
    for (uint32_t ly = 22u; ly + 30u < th; ++ly) {
        for (uint32_t lx = 2u; lx + 2u < tw; ++lx) {
            const size_t idx = (static_cast<size_t>(oy + ly) * img.width + static_cast<size_t>(ox + lx)) * 3u;
            const uint8_t r = img.rgb[idx + 0u];
            const uint8_t g = img.rgb[idx + 1u];
            const uint8_t bl = img.rgb[idx + 2u];
            if (pred(r, g, bl)) {
                b.min_x = std::min(b.min_x, static_cast<int32_t>(lx));
                b.max_x = std::max(b.max_x, static_cast<int32_t>(lx));
                b.min_y = std::min(b.min_y, static_cast<int32_t>(ly));
                b.max_y = std::max(b.max_y, static_cast<int32_t>(ly));
                ++b.count;
            }
        }
    }
    return b;
}

} // namespace

int main(int argc, char** argv) {
    require(argc >= 4, "Usage: ae_c15_vision_sheet_test <reify_bin> <game_c15_so> <repo_root>");
    const std::string reifyBin = argv[1];
    const std::string gameSo   = argv[2];
    const fs::path    repoRoot = argv[3];

    const fs::path workDir = fs::temp_directory_path() / ("ae_c15_vision_sheet_" + std::to_string(::getpid()));
    fs::remove_all(workDir);
    fs::create_directories(workDir);

    // =========================================================================
    // 1. Mathematical Orthographic Projection Proof (0.000 Perspective Distortion)
    // =========================================================================
    {
        AeFrameCameraV3 cam{};
        cam.position[0] = 0.0f; cam.position[1] = 0.5f; cam.position[2] = 6.0f;
        cam.target[0]   = 0.0f; cam.target[1]   = 0.5f; cam.target[2]   = 0.0f;
        cam.up[0]       = 0.0f; cam.up[1]       = 1.0f; cam.up[2]       = 0.0f;
        cam.fov_y_deg   = 40.0f;
        cam.z_near      = 0.05f;
        cam.z_far       = 100.0f;
        cam.aspect      = 1.0f;

        float vO[16], pO[16], vpO[16], ivpO[16];
        ae::gfx::T1Renderer::compute_camera_matrices_ext(cam, {true, 2.5f}, vO, pO, vpO, ivpO);
        require(std::fabs(pO[15] - 1.0f) < 1e-6f && std::fabs(pO[11]) < 1e-6f,
                "True ortho matrix must have proj[3][3]==1.0 and proj[2][3]==0.0");

        auto projH = [](const float vp[16], float z) {
            auto yNdc = [&](float y) {
                const float cy = vp[1]*0.0f + vp[5]*y + vp[9]*z  + vp[13];
                const float cw = vp[3]*0.0f + vp[7]*y + vp[11]*z + vp[15];
                return cy / cw;
            };
            return std::fabs(yNdc(0.90f) - yNdc(0.0f));
        };
        const float hNearO = projH(vpO,  1.40f);
        const float hFarO  = projH(vpO, -1.40f);
        require(std::fabs(hNearO - hFarO) < 1e-6f, "Ortho projection must have 0.000 foreshortening across Z");

        float vP[16], pP[16], vpP[16], ivpP[16];
        ae::gfx::T1Renderer::compute_camera_matrices_ext(cam, {false, 0.0f}, vP, pP, vpP, ivpP);
        const float hNearP = projH(vpP,  1.40f);
        const float hFarP  = projH(vpP, -1.40f);
        require(hNearP > hFarP * 1.45f, "Perspective projection must foreshorten far pillar by > 45%");
    }

    // =========================================================================
    // 2. Build Real Static + Skinned Animated GLB Assets & Scene Manifest
    // =========================================================================
    const fs::path assetsDir = workDir / "assets";
    fs::create_directories(assetsDir);

    GlbMeshData deckMesh{};
    deckMesh.appendBox(0.0f, -0.06f, 0.0f, 4.4f, 0.12f, 4.0f);
    deckMesh.appendBox(0.0f, -0.14f, 0.0f, 4.8f, 0.06f, 4.4f);
    writeStaticGlb(assetsDir / "deck.glb", deckMesh);

    GlbMeshData pillarMesh{};
    pillarMesh.appendBox(0.0f, 0.45f, 0.0f, 0.50f, 0.90f, 0.50f);
    writeStaticGlb(assetsDir / "ref_pillar.glb", pillarMesh);

    writeSkinnedAnimatedGlb(assetsDir / "actor_skinned.glb");

    const fs::path manifestPath = assetsDir / "scene_manifest.json";
    {
        std::ofstream mf(manifestPath, std::ios::binary | std::ios::trunc);
        mf << R"({
  "schema": "reify.scene_manifest/1",
  "meshes": [
    { "id": 0, "source": "glb", "path": "deck.glb", "mesh_index": 0 },
    { "id": 1, "source": "glb", "path": "ref_pillar.glb", "mesh_index": 0 },
    {
      "id": 2,
      "source": "glb",
      "path": "actor_skinned.glb",
      "mesh_index": 0,
      "skinned": true,
      "skin_index": 0,
      "default_clip": "stride_arc",
      "clip_fps": 60.0,
      "loop": true
    }
  ],
  "materials": [
    { "id": 1, "base_color_factor": [0.42, 0.45, 0.50, 1.0], "metallic": 0.08, "roughness": 0.72 },
    { "id": 2, "base_color_factor": [0.96, 0.22, 0.08, 1.0], "metallic": 0.04, "roughness": 0.48 },
    { "id": 3, "base_color_factor": [0.08, 0.52, 0.96, 1.0], "metallic": 0.04, "roughness": 0.48 },
    { "id": 4, "base_color_factor": [0.18, 0.80, 0.34, 1.0], "metallic": 0.12, "roughness": 0.42 }
  ],
  "atmosphere": {
    "sky_horizon": [0.68, 0.76, 0.86],
    "sky_zenith": [0.22, 0.40, 0.68],
    "fog_density": 0.0,
    "exposure": 1.15
  }
}
)";
    }

    // =========================================================================
    // 3. Gate 4: Schema 0-line Sync & C05 Single-Entry Schema Validation
    // =========================================================================
    {
        const fs::path dumpDir = workDir / "schemas_dump";
        auto pDump = runCmd({reifyBin, "schema", "--out", dumpDir.string()});
        require(pDump.exit_code == 0, "reify schema --out failed: " + pDump.stdout_str);
        const std::string embedded = readFileString(dumpDir / "scene_manifest.schema.json");
        const std::string repoFile = readFileString(repoRoot / "engine/modules/verify/schemas/scene_manifest.schema.json");
        require(embedded == repoFile, "scene_manifest.schema.json differs from embedded schemas.cpp!");

        auto pVal = runCmd({reifyBin, "schema", "--validate", manifestPath.string(), "--schema", "scene_manifest"});
        require(pVal.exit_code == 0, "reify schema --validate scene_manifest failed: " + pVal.stdout_str);
        std::cout << "[C15][PASS] Gate 4: scene_manifest.schema.json 0-line diff & C05 schema validator PASS\n";
    }

    // =========================================================================
    // 4. Gate 1 & Gate 5: Validated Turntable + Motion-Strip Generation & Physical Proofs
    // =========================================================================
    const fs::path valTtDir = workDir / "val_turntable";
    auto pValTt = runCmd({
        reifyBin, "inspect",
        "--game", gameSo,
        "--assets", manifestPath.string(),
        "--sheet", "turntable",
        "--tick", "20",
        "--validate",
        "--out", valTtDir.string()
    });
    require(pValTt.exit_code == 0, "Validated turntable failed: " + pValTt.stdout_str);
    Json jTt = parseFirstJson(pValTt.stdout_str);
    require(jTt.at("protocol").asString() == "reify.vision_sheet/1", "Wrong protocol");
    require(jTt.at("visual_quality").asString() == "not_measured", "Missing visual_quality=not_measured");
    require(jTt.at("chrome_pixels").asInt() == 0 && jTt.at("ui_buttons").asInt() == 0, "Non-zero GUI chrome");
    require(jTt.at("asset_binding").asString() == "MANIFEST_VERIFIED", "Manifest not verified");
    require(jTt.at("skinned_meshes_registered").asInt() == 1, "Expected 1 skinned GLB mesh registered");
    require(jTt.at("anim_clips_bound").asInt() >= 1, "Expected >= 1 animation clip bound");
    require(jTt.at("skinned_poses_submitted").asInt() >= 1, "Expected skinned pose submitted");
    require(jTt.at("nan_inf_count").asInt() == 0, "NaN/Inf pixels detected in turntable");
    require(jTt.at("validation_errors").asInt() == 0 && jTt.at("validation_warnings").asInt() == 0,
            "Vulkan validation errors/warnings in turntable");

    const auto& ttTiles = jTt.at("tiles").asArray();
    require(ttTiles.size() == 8u, "Expected exactly 8 turntable tiles");
    for (size_t i = 0u; i < 8u; ++i) {
        const double fr = ttTiles[i].at("fill_ratio").asDouble();
        require(fr > 0.02, "Turntable tile " + std::to_string(i) + " fill_ratio too low: " + std::to_string(fr));
        require(ttTiles[i].at("nan_inf").asInt() == 0, "Turntable tile has NaN/Inf");
        require(ttTiles[i].at("tile_sha256").asString().size() == 64u, "Missing tile_sha256");
    }
    // Verify Tile [7] Silhouette | Clay Split physical invariants
    const double silBin  = ttTiles[7].at("silhouette_left_binary_ratio").asDouble();
    const double clayNeu = ttTiles[7].at("clay_right_neutral_ratio").asDouble();
    require(silBin >= 0.999, "Tile [7] left silhouette not pure binary white/black: " + std::to_string(silBin));
    require(clayNeu >= 0.99, "Tile [7] right clay not neutral gray: " + std::to_string(clayNeu));

    // Read turntable_sheet.png and physically measure near vs far reference pillars in Tile [4] (ORTHO FRONT)!
    const PngImage ttPng = readPngRgb24(valTtDir / "turntable_sheet.png");
    require(ttPng.width == 2048u && ttPng.height == 1024u, "Turntable PNG must be 2048x1024");

    auto isNearRedOrange = [](uint8_t r, uint8_t g, uint8_t b) {
        return r > 140u && r > static_cast<uint32_t>(g) + 55u && r > static_cast<uint32_t>(b) + 75u;
    };
    auto isFarBlueCyan = [](uint8_t r, uint8_t g, uint8_t b) {
        return b > 140u && b > static_cast<uint32_t>(r) + 65u && g > static_cast<uint32_t>(r) + 25u;
    };

    const ColorBox nearOrtho = findColorBoxInTile(ttPng, 0u, 512u, 512u, 512u, isNearRedOrange);
    const ColorBox farOrtho  = findColorBoxInTile(ttPng, 0u, 512u, 512u, 512u, isFarBlueCyan);
    require(nearOrtho.height() >= 35 && farOrtho.height() >= 35,
            "Ortho front pillars not visible: near=" + std::to_string(nearOrtho.height()) +
            " far=" + std::to_string(farOrtho.height()));
    const int32_t dhOrtho = std::abs(nearOrtho.height() - farOrtho.height());
    const int32_t dwOrtho = std::abs(nearOrtho.width()  - farOrtho.width());
    require(dhOrtho <= 2 && dwOrtho <= 2,
            "ORTHO FRONT has perspective distortion! near=(" + std::to_string(nearOrtho.width()) + "x" +
            std::to_string(nearOrtho.height()) + ") far=(" + std::to_string(farOrtho.width()) + "x" +
            std::to_string(farOrtho.height()) + ")");

    // Also verify Tile [7] left has real white foreground and right has real mid-gray clay foreground
    uint32_t t7WhiteLeft = 0u, t7ClayRight = 0u;
    for (uint32_t ly = 24u; ly < 500u; ++ly) {
        for (uint32_t lx = 4u; lx < 252u; ++lx) {
            const size_t idx = (static_cast<size_t>(512u + ly) * 2048u + static_cast<size_t>(1536u + lx)) * 3u;
            if (ttPng.rgb[idx] == 255u && ttPng.rgb[idx+1u] == 255u && ttPng.rgb[idx+2u] == 255u) ++t7WhiteLeft;
        }
        for (uint32_t lx = 260u; lx < 508u; ++lx) {
            const size_t idx = (static_cast<size_t>(512u + ly) * 2048u + static_cast<size_t>(1536u + lx)) * 3u;
            const uint8_t r = ttPng.rgb[idx], g = ttPng.rgb[idx+1u], b = ttPng.rgb[idx+2u];
            if (r > 45u && std::abs(int(r)-int(g)) <= 3 && std::abs(int(g)-int(b)) <= 3) ++t7ClayRight;
        }
    }
    require(t7WhiteLeft > 1500u && t7ClayRight > 1500u,
            "Tile [7] split missing foreground: whiteLeft=" + std::to_string(t7WhiteLeft) +
            " clayRight=" + std::to_string(t7ClayRight));

    std::cout << "[C15][PASS] Gate 1a: Turntable 8 tiles + True Ortho (near=" << nearOrtho.width() << "x" << nearOrtho.height()
              << ", far=" << farOrtho.width() << "x" << farOrtho.height() << ", dH=" << dhOrtho << "px)"
              << " + Silhouette|Clay split (bin=" << silBin << ", clay=" << clayNeu << ") PASS\n";

    // Validated Motion-Strip
    const fs::path valMsDir = workDir / "val_motion";
    auto pValMs = runCmd({
        reifyBin, "inspect",
        "--game", gameSo,
        "--assets", manifestPath.string(),
        "--sheet", "motion-strip",
        "--ticks", "0..60",
        "--samples", "8",
        "--entity", "4",
        "--validate",
        "--out", valMsDir.string()
    });
    require(pValMs.exit_code == 0, "Validated motion-strip failed: " + pValMs.stdout_str);
    Json jMs = parseFirstJson(pValMs.stdout_str);
    require(jMs.at("protocol").asString() == "reify.vision_sheet/1", "Wrong motion-strip protocol");
    require(jMs.at("visual_quality").asString() == "not_measured", "Missing visual_quality=not_measured");
    require(jMs.at("samples_count").asInt() == 8, "Expected 8 motion-strip samples");
    require(jMs.at("skinned_poses_submitted").asInt() >= 8, "Expected >= 8 skinned poses submitted");
    require(jMs.at("hero_onion_skin_pixels").asInt() > 3000, "Expected onion-skin pixels in hero panel");
    require(jMs.at("trajectory_segments").asInt() >= 7, "Expected >= 7 3D trajectory segments");
    require(jMs.at("nan_inf_count").asInt() == 0, "NaN/Inf detected in motion-strip");
    require(jMs.at("validation_errors").asInt() == 0 && jMs.at("validation_warnings").asInt() == 0,
            "Vulkan validation errors/warnings in motion-strip");
    // [Astra P1-9] sample_count == 0 kinematic metrics must report JSON null (never fake 0.0)!
    require(jMs.has("kinematic_diagnostics"), "Motion-strip JSON must include kinematic_diagnostics");
    {
        const Json& kd = jMs.at("kinematic_diagnostics");
        require(kd.at("socket_sample_count").asInt() == 0, "P1-9: expected socket_sample_count == 0");
        require(kd.at("joint_limit_sample_count").asInt() == 0, "P1-9: expected joint_limit_sample_count == 0");
        require(kd.at("max_socket_gap_mm").isNull(), "P1-9: max_socket_gap_mm must be JSON null when socket_sample_count == 0");
        require(kd.at("max_joint_limit_excess_rad").isNull(),
                "P1-9: max_joint_limit_excess_rad must be JSON null when joint_limit_sample_count == 0");
    }

    const PngImage msPng = readPngRgb24(valMsDir / "motion_strip_sheet.png");
    require(msPng.width == 2048u && msPng.height == 1024u, "Motion-strip PNG must be 2048x1024");
    const auto& msTiles = jMs.at("tiles").asArray();
    require(msTiles.size() == 9u, "Expected 8 keyframes + 1 hero panel");
    for (size_t i = 0u; i < 9u; ++i) {
        require(msTiles[i].at("fill_ratio").asDouble() > 0.02, "Motion-strip tile fill_ratio too low");
    }
    require(msTiles[0].at("tile_sha256").asString() != msTiles[4].at("tile_sha256").asString(),
            "Keyframes 0 and 4 must differ (proves animated motion)");
    std::cout << "[C15][PASS] Gate 1b: Motion-Strip 8 keyframes + onion-skin ("
              << jMs.at("hero_onion_skin_pixels").asInt() << " px) + 3D trajectories ("
              << jMs.at("trajectory_segments").asInt() << " segs) + Vulkan Validation 0/0 PASS\n";

    // =========================================================================
    // 5. Gate 2 & Gate 3: Warmed Wall-Clock Budget (<250ms / <350ms) + 3-Run 0-Bit SHA-256
    // =========================================================================
    // Warmup run (unvalidated production mode)
    const fs::path warmDir = workDir / "warm";
    require(runCmd({reifyBin, "inspect", "--game", gameSo, "--assets", manifestPath.string(),
                    "--sheet", "turntable", "--tick", "20", "--out", warmDir.string()}).exit_code == 0,
            "Warmup turntable failed");
    require(runCmd({reifyBin, "inspect", "--game", gameSo, "--assets", manifestPath.string(),
                    "--sheet", "motion-strip", "--ticks", "0..60", "--samples", "8", "--entity", "4",
                    "--out", warmDir.string()}).exit_code == 0,
            "Warmup motion-strip failed");

    std::vector<double> ttTimes, msTimes;
    std::string ttPngSha0, ttJsonSha0, msPngSha0, msJsonSha0;
    for (int r = 0; r < 3; ++r) {
        const fs::path rtDir = workDir / ("tt_run_" + std::to_string(r));
        auto pt = runCmd({reifyBin, "inspect", "--game", gameSo, "--assets", manifestPath.string(),
                          "--sheet", "turntable", "--tick", "20", "--out", rtDir.string()});
        require(pt.exit_code == 0, "Timed turntable run failed");
        ttTimes.push_back(pt.wall_ms);
        const std::string pSha = sha256File(rtDir / "turntable_sheet.png");
        const std::string jSha = sha256File(rtDir / "vision_sheet.json");
        if (r == 0) { ttPngSha0 = pSha; ttJsonSha0 = jSha; }
        else {
            require(pSha == ttPngSha0, "Turntable PNG non-deterministic across 3 runs!");
            require(jSha == ttJsonSha0, "Turntable JSON non-deterministic across 3 runs!");
        }

        const fs::path rmDir = workDir / ("ms_run_" + std::to_string(r));
        auto pm = runCmd({reifyBin, "inspect", "--game", gameSo, "--assets", manifestPath.string(),
                          "--sheet", "motion-strip", "--ticks", "0..60", "--samples", "8", "--entity", "4",
                          "--out", rmDir.string()});
        require(pm.exit_code == 0, "Timed motion-strip run failed");
        msTimes.push_back(pm.wall_ms);
        const std::string mpSha = sha256File(rmDir / "motion_strip_sheet.png");
        const std::string mjSha = sha256File(rmDir / "vision_sheet.json");
        if (r == 0) { msPngSha0 = mpSha; msJsonSha0 = mjSha; }
        else {
            require(mpSha == msPngSha0, "Motion-strip PNG non-deterministic across 3 runs!");
            require(mjSha == msJsonSha0, "Motion-strip JSON non-deterministic across 3 runs!");
        }
    }

    // Also verify validated run matched unvalidated runs 0-bit
    require(sha256File(valTtDir / "turntable_sheet.png") == ttPngSha0, "Validated vs unvalidated turntable PNG mismatch!");
    require(sha256File(valMsDir / "motion_strip_sheet.png") == msPngSha0, "Validated vs unvalidated motion-strip PNG mismatch!");

    std::sort(ttTimes.begin(), ttTimes.end());
    std::sort(msTimes.begin(), msTimes.end());
    const double ttP50 = ttTimes[1];
    const double msP50 = msTimes[1];
    std::cout << "[C15][BENCH] turntable_p50_ms=" << ttP50 << " (budget < 250.0 ms)"
              << " | motion_strip_p50_ms=" << msP50 << " (budget < 350.0 ms)\n";
    std::cout << "C15_HASH TURNTABLE_PNG_SHA256=" << ttPngSha0 << "\n";
    std::cout << "C15_HASH TURNTABLE_JSON_SHA256=" << ttJsonSha0 << "\n";
    std::cout << "C15_HASH MOTION_PNG_SHA256=" << msPngSha0 << "\n";
    std::cout << "C15_HASH MOTION_JSON_SHA256=" << msJsonSha0 << "\n";

    // Enforce hard speed budget unless running under ASan/UBSan sanitizer build
#if !defined(__SANITIZE_ADDRESS__) && !defined(__SANITIZE_UNDEFINED__)
    bool hasSan = false;
#if defined(__has_feature)
#if __has_feature(address_sanitizer) || __has_feature(undefined_behavior_sanitizer)
    hasSan = true;
#endif
#endif
    if (!hasSan) {
        require(ttP50 < 250.0, "Turntable p50 wall-clock exceeded 250 ms budget: " + std::to_string(ttP50));
        require(msP50 < 350.0, "Motion-strip p50 wall-clock exceeded 350 ms budget: " + std::to_string(msP50));
    }
#endif

    // Optional artifact export dir for inspection
    if (const char* exportDir = std::getenv("AE_C15_EXPORT_DIR"); exportDir && exportDir[0] != '\0') {
        fs::create_directories(exportDir);
        fs::copy_file(valTtDir / "turntable_sheet.png", fs::path(exportDir) / "turntable_sheet.png", fs::copy_options::overwrite_existing);
        fs::copy_file(valTtDir / "vision_sheet.json",   fs::path(exportDir) / "turntable_vision_sheet.json", fs::copy_options::overwrite_existing);
        fs::copy_file(valMsDir / "motion_strip_sheet.png", fs::path(exportDir) / "motion_strip_sheet.png", fs::copy_options::overwrite_existing);
        fs::copy_file(valMsDir / "vision_sheet.json",   fs::path(exportDir) / "motion_strip_vision_sheet.json", fs::copy_options::overwrite_existing);
    }

    // Verify CliCommandRegistry `reify vision-sheet` subcommand is registered & works
    {
        auto pList = runCmd({reifyBin, "--list-commands"});
        require(pList.exit_code == 0 && pList.stdout_str.find("\"vision-sheet\"") != std::string::npos,
                "CliCommandRegistry missing vision-sheet subcommand");
    }

    fs::remove_all(workDir);
    std::cout << "[C15][ALL PASS] Wave 3 C15 Vision Sheet Exit Gates 1-5 VERIFIED!\n";
    return 0;
}
