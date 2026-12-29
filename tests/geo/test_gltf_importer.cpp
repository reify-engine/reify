// Track R1C Pillar A Verification: ae_r1c_gltf_importer_test
// Tests standard glTF 2.0 / GLB full runtime importer (ae::geo::gltf_importer):
//   1. Independent raw glTF 2.0 binary spec builder (zero engine exporter code):
//      - Multi-mesh (2 meshes) + Multi-primitive (5 primitives)
//      - Low-poly (<5,000 tris) & non-watertight open cloth primitive (NEVER rejected; diagnostic metadata only!)
//      - Non-identity TRS & arbitrary 4x4 matrix hierarchy + full 4x4 inverseBindMatrices (rotation + scale)
//      - Interleaved byteStride buffer view + U8/U16/U32/S16/F32 + normalized integers
//      - Multiple skins + unnormalized JOINTS_0/WEIGHTS_0 deterministic normalization (sum == 1.0)
//      - Unified PbrMaterialDesc (OPAQUE/MASK/BLEND, doubleSided, emissive, all 5 texture indices)
//      - Embedded PNG (decoded RGBA8 + mip pyramid), JPEG header, KTX2 header (BC7), DDS DX10 BC7 header
//      - Animation clips (Translation/Rotation/Scale with STEP, LINEAR, CUBICSPLINE + deterministic evaluation)
//      - meshoptimizer vertex cache + meshlets + deterministic XXH3-64 content hash
//   2. Structured Error Rejection Matrix (ZERO silent drops):
//      - Non-uniform scale on skinned joint (DQS incompatible) -> file/node/skin error
//      - Missing POSITION attribute -> file/mesh/prim error
//      - Non-triangle primitive (LINES) -> file/mesh/prim error
//      - Unsupported required extension (KHR_draco_mesh_compression) -> file/code error
//      - Out-of-bounds joint index -> file/node/mesh/prim/skin error
//   3. Real External Khronos glTF-Sample-Assets GLBs (when --samples-dir <dir> is provided or present)

#include "ae/geo/gltf_importer.hpp"

#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <sstream>
#include <string>
#include <type_traits>
#include <vector>
#if !defined(_WIN32)
#include <unistd.h>
#endif

using namespace ae::geo;

namespace {

// Minimal raw GLB packer (completely independent of ae::geo::exportPbrGlb!)
std::vector<uint8_t> packRawGlb(const std::string& jsonStr, const std::vector<uint8_t>& binIn) {
    std::string js = jsonStr;
    while ((js.size() % 4u) != 0u) js.push_back(' ');
    std::vector<uint8_t> bin = binIn;
    while ((bin.size() % 4u) != 0u) bin.push_back(0u);

    const uint32_t totalLen = 12u + 8u + static_cast<uint32_t>(js.size()) +
                              8u + static_cast<uint32_t>(bin.size());
    std::vector<uint8_t> out;
    out.reserve(totalLen);
    auto pushU32 = [&](uint32_t v) {
        out.push_back(static_cast<uint8_t>(v & 0xFFu));
        out.push_back(static_cast<uint8_t>((v >> 8) & 0xFFu));
        out.push_back(static_cast<uint8_t>((v >> 16) & 0xFFu));
        out.push_back(static_cast<uint8_t>((v >> 24) & 0xFFu));
    };
    pushU32(0x46546C67u); // "glTF"
    pushU32(2u);
    pushU32(totalLen);
    pushU32(static_cast<uint32_t>(js.size()));
    pushU32(0x4E4F534Au); // "JSON"
    out.insert(out.end(), js.begin(), js.end());
    pushU32(static_cast<uint32_t>(bin.size()));
    pushU32(0x004E4942u); // "BIN\0"
    out.insert(out.end(), bin.begin(), bin.end());
    return out;
}

size_t appendAlign4(std::vector<uint8_t>& bin, const void* ptr, size_t len) {
    while ((bin.size() % 4u) != 0u) bin.push_back(0u);
    const size_t off = bin.size();
    const auto* p = static_cast<const uint8_t*>(ptr);
    bin.insert(bin.end(), p, p + len);
    while ((bin.size() % 4u) != 0u) bin.push_back(0u);
    return off;
}

// Build a spec-compliant uncompressed zlib PNG (8x8 RGBA8 checkerboard) from scratch
std::vector<uint8_t> makeTestPng8x8() {
    const uint32_t W = 8, H = 8;
    std::vector<uint8_t> raw;
    for (uint32_t y = 0; y < H; ++y) {
        raw.push_back(0u); // filter None
        for (uint32_t x = 0; x < W; ++x) {
            const bool odd = ((x ^ y) & 1u) != 0u;
            raw.push_back(odd ? 220u : 40u);
            raw.push_back(odd ? 80u  : 200u);
            raw.push_back(odd ? 60u  : 240u);
            raw.push_back(255u);
        }
    }
    // Wrap raw in RFC 1950 zlib stored block
    std::vector<uint8_t> zbuf;
    zbuf.push_back(0x78u);
    zbuf.push_back(0x01u);
    zbuf.push_back(0x01u); // BFINAL=1, BTYPE=00 (stored)
    const uint16_t len  = static_cast<uint16_t>(raw.size());
    const uint16_t nlen = static_cast<uint16_t>(len ^ 0xFFFFu);
    zbuf.push_back(static_cast<uint8_t>(len & 0xFFu));
    zbuf.push_back(static_cast<uint8_t>((len >> 8) & 0xFFu));
    zbuf.push_back(static_cast<uint8_t>(nlen & 0xFFu));
    zbuf.push_back(static_cast<uint8_t>((nlen >> 8) & 0xFFu));
    zbuf.insert(zbuf.end(), raw.begin(), raw.end());
    // Adler-32
    uint32_t s1 = 1, s2 = 0;
    for (uint8_t b : raw) {
        s1 = (s1 + b) % 65521u;
        s2 = (s2 + s1) % 65521u;
    }
    const uint32_t adler = (s2 << 16) | s1;
    zbuf.push_back(static_cast<uint8_t>((adler >> 24) & 0xFFu));
    zbuf.push_back(static_cast<uint8_t>((adler >> 16) & 0xFFu));
    zbuf.push_back(static_cast<uint8_t>((adler >> 8) & 0xFFu));
    zbuf.push_back(static_cast<uint8_t>(adler & 0xFFu));

    auto crc32 = [](const uint8_t* d, size_t n) -> uint32_t {
        uint32_t c = 0xFFFFFFFFu;
        for (size_t i = 0; i < n; ++i) {
            c ^= d[i];
            for (int k = 0; k < 8; ++k) c = (c & 1u) ? (0xEDB88320u ^ (c >> 1)) : (c >> 1);
        }
        return c ^ 0xFFFFFFFFu;
    };

    std::vector<uint8_t> png = {0x89, 0x50, 0x4E, 0x47, 0x0D, 0x0A, 0x1A, 0x0A};
    auto pushBe32 = [&](std::vector<uint8_t>& v, uint32_t x) {
        v.push_back(static_cast<uint8_t>((x >> 24) & 0xFFu));
        v.push_back(static_cast<uint8_t>((x >> 16) & 0xFFu));
        v.push_back(static_cast<uint8_t>((x >> 8) & 0xFFu));
        v.push_back(static_cast<uint8_t>(x & 0xFFu));
    };
    auto pushChunk = [&](const char type[4], const std::vector<uint8_t>& data) {
        pushBe32(png, static_cast<uint32_t>(data.size()));
        const size_t crcStart = png.size();
        png.insert(png.end(), type, type + 4);
        png.insert(png.end(), data.begin(), data.end());
        const uint32_t crc = crc32(png.data() + crcStart, 4 + data.size());
        pushBe32(png, crc);
    };

    std::vector<uint8_t> ihdr;
    pushBe32(ihdr, W);
    pushBe32(ihdr, H);
    ihdr.push_back(8u); // bit depth
    ihdr.push_back(6u); // RGBA
    ihdr.push_back(0u);
    ihdr.push_back(0u);
    ihdr.push_back(0u);
    pushChunk("IHDR", ihdr);
    pushChunk("IDAT", zbuf);
    pushChunk("IEND", {});
    return png;
}

// Minimal valid JPEG SOI + SOF0 (16x12, 3 channels, 8-bit) + EOI
std::vector<uint8_t> makeTestJpegHeader16x12() {
    return {
        0xFF, 0xD8,             // SOI
        0xFF, 0xC0, 0x00, 0x11, // SOF0, len=17
        0x08,                   // 8-bit precision
        0x00, 0x0C,             // height = 12
        0x00, 0x10,             // width = 16
        0x03,                   // 3 components
        0x01, 0x11, 0x00,
        0x02, 0x11, 0x00,
        0x03, 0x11, 0x00,
        0xFF, 0xD9              // EOI
    };
}

// Minimal valid KTX2 80-byte header (VK_FORMAT_BC7_UNORM_BLOCK=145, 64x32, 4 levels)
std::vector<uint8_t> makeTestKtx2Header64x32() {
    std::vector<uint8_t> k(80, 0u);
    const uint8_t sig[12] = {0xAB, 0x4B, 0x54, 0x58, 0x20, 0x32, 0x30, 0xBB, 0x0D, 0x0A, 0x1A, 0x0A};
    std::memcpy(k.data(), sig, 12);
    auto putLe32 = [&](size_t off, uint32_t v) {
        k[off + 0] = static_cast<uint8_t>(v & 0xFFu);
        k[off + 1] = static_cast<uint8_t>((v >> 8) & 0xFFu);
        k[off + 2] = static_cast<uint8_t>((v >> 16) & 0xFFu);
        k[off + 3] = static_cast<uint8_t>((v >> 24) & 0xFFu);
    };
    putLe32(12, 145u); // VK_FORMAT_BC7_UNORM_BLOCK
    putLe32(16, 1u);   // typeSize
    putLe32(20, 64u);  // pixelWidth
    putLe32(24, 32u);  // pixelHeight
    putLe32(40, 4u);   // levelCount
    return k;
}

// Minimal valid DDS + DX10 BC7 header (DXGI_FORMAT_BC7_UNORM=98, 32x32, 3 mips)
std::vector<uint8_t> makeTestDdsBc7Header32x32() {
    std::vector<uint8_t> d(148, 0u);
    d[0] = 'D'; d[1] = 'D'; d[2] = 'S'; d[3] = ' ';
    auto putLe32 = [&](size_t off, uint32_t v) {
        d[off + 0] = static_cast<uint8_t>(v & 0xFFu);
        d[off + 1] = static_cast<uint8_t>((v >> 8) & 0xFFu);
        d[off + 2] = static_cast<uint8_t>((v >> 16) & 0xFFu);
        d[off + 3] = static_cast<uint8_t>((v >> 24) & 0xFFu);
    };
    putLe32(4, 124u);        // dwSize
    putLe32(12, 32u);        // dwHeight
    putLe32(16, 32u);        // dwWidth
    putLe32(28, 3u);         // dwMipMapCount
    putLe32(76, 32u);        // ddspf.dwSize
    putLe32(84, 0x30315844u);// "DX10"
    putLe32(128, 98u);       // DXGI_FORMAT_BC7_UNORM
    return d;
}

struct InterleavedVert {
    float    px, py, pz;     // offset 0  (12 bytes)
    int16_t  nx, ny, nz, np; // offset 12 (8 bytes, normalized SHORT VEC3 + 2B pad)
    uint16_t u, v;           // offset 20 (4 bytes, normalized USHORT VEC2)
    uint8_t  j0, j1, j2, j3; // offset 24 (4 bytes, UBYTE VEC4)
    uint8_t  w0, w1, w2, w3; // offset 28 (4 bytes, normalized UBYTE VEC4)
    uint32_t pad;            // offset 32 (4 bytes -> stride = 36!)
};
static_assert(sizeof(InterleavedVert) == 36);

// Build complex full-feature standard GLB (multi-mesh, 5 prims, interleaved byteStride=36,
// open non-watertight cloth, 2 skins, rotated+scaled hierarchy + full 4x4 IBMs,
// 3 PBR materials OPAQUE/MASK/BLEND, 4 image containers PNG/JPEG/KTX2/BC7, 4 anim channels)
std::vector<uint8_t> buildComprehensiveSpecGlb(Mat4& outJoint0World, Mat4& outJoint1World,
                                               Mat4& outJoint0Ibm, Mat4& outJoint1Ibm,
                                               Mat4& outPropWorld) {
    std::vector<uint8_t> bin;
    struct BV { size_t off; size_t len; int stride; int target; };
    struct Acc { int bv; size_t off; int comp; size_t cnt; std::string type; bool norm; };
    std::vector<BV>  bvs;
    std::vector<Acc> accs;

    auto addBV = [&](const void* d, size_t l, int stride, int target) -> int {
        const size_t o = appendAlign4(bin, d, l);
        bvs.push_back({o, l, stride, target});
        return static_cast<int>(bvs.size() - 1);
    };
    auto addAcc = [&](int bv, size_t off, int comp, size_t cnt, const std::string& type, bool norm = false) -> int {
        accs.push_back({bv, off, comp, cnt, type, norm});
        return static_cast<int>(accs.size() - 1);
    };

    // --- Mesh 0, Prim 0: Closed low-poly cube (8 verts, 12 tris) with interleaved byteStride=36
    // Intentionally unnormalized weights [100, 100, 0, 0] -> importer MUST normalize to [0.5, 0.5, 0, 0]!
    const Vec3 cubePos[8] = {
        {-0.5f, 0.0f, -0.5f}, { 0.5f, 0.0f, -0.5f}, { 0.5f, 1.0f, -0.5f}, {-0.5f, 1.0f, -0.5f},
        {-0.5f, 0.0f,  0.5f}, { 0.5f, 0.0f,  0.5f}, { 0.5f, 1.0f,  0.5f}, {-0.5f, 1.0f,  0.5f}
    };
    std::vector<InterleavedVert> iv(8);
    for (int i = 0; i < 8; ++i) {
        iv[static_cast<size_t>(i)] = InterleavedVert{
            cubePos[i].x, cubePos[i].y, cubePos[i].z,
            0, 32767, 0, 0,
            static_cast<uint16_t>((i & 1) ? 65535u : 0u),
            static_cast<uint16_t>((i & 2) ? 65535u : 0u),
            0, 1, 0, 0,
            100, 100, 0, 0, // sum = 200/255 != 1.0 -> triggers deterministic weight normalization!
            0xDEADBEEFu
        };
    }
    const uint16_t cubeIdx[36] = {
        4,5,6, 4,6,7,  1,0,3, 1,3,2,  0,4,7, 0,7,3,
        5,1,2, 5,2,6,  3,7,6, 3,6,2,  0,1,5, 0,5,4
    };
    const int bvInterleaved = addBV(iv.data(), iv.size() * sizeof(InterleavedVert), 36, 34962);
    const int bvCubeIdx     = addBV(cubeIdx, sizeof(cubeIdx), 0, 34963);
    const int accM0P0Pos = addAcc(bvInterleaved, 0,  5126, 8, "VEC3", false);
    const int accM0P0Nrm = addAcc(bvInterleaved, 12, 5122, 8, "VEC3", true);  // SHORT normalized
    const int accM0P0Uv  = addAcc(bvInterleaved, 20, 5123, 8, "VEC2", true);  // USHORT normalized
    const int accM0P0Jnt = addAcc(bvInterleaved, 24, 5121, 8, "VEC4", false); // UBYTE
    const int accM0P0Wgt = addAcc(bvInterleaved, 28, 5121, 8, "VEC4", true);  // UBYTE normalized
    const int accM0P0Idx = addAcc(bvCubeIdx,     0,  5123, 36, "SCALAR", false); // USHORT

    // --- Mesh 0, Prim 1: Open non-watertight cloth cape (4 verts, 2 tris, 4 open boundary edges!)
    const Vec3 capePos[4] = {{-0.6f, 0.9f, -0.6f}, {0.6f, 0.9f, -0.6f}, {0.7f, 0.1f, -0.9f}, {-0.7f, 0.1f, -0.9f}};
    const uint8_t capeIdx[6] = {0, 1, 2, 0, 2, 3}; // UBYTE indices!
    const int accM0P1Pos = addAcc(addBV(capePos, sizeof(capePos), 0, 34962), 0, 5126, 4, "VEC3");
    const int accM0P1Idx = addAcc(addBV(capeIdx, sizeof(capeIdx), 0, 34963), 0, 5121, 6, "SCALAR");

    // --- Mesh 0, Prim 2: Visor (translucent BLEND alphaMode, 4 verts, 2 tris)
    const Vec3 visorPos[4] = {{-0.3f, 0.7f, 0.55f}, {0.3f, 0.7f, 0.55f}, {0.3f, 0.9f, 0.55f}, {-0.3f, 0.9f, 0.55f}};
    const uint8_t visorIdx[6] = {0, 1, 2, 0, 2, 3};
    const int accM0P2Pos = addAcc(addBV(visorPos, sizeof(visorPos), 0, 34962), 0, 5126, 4, "VEC3");
    const int accM0P2Idx = addAcc(addBV(visorIdx, sizeof(visorIdx), 0, 34963), 0, 5121, 6, "SCALAR");

    // --- Mesh 1, Prim 0: Pyramid with Skin 1 (U32 indices + FLOAT weights)
    const Vec3 pyrPos[4] = {{0.0f, 0.0f, 0.0f}, {1.0f, 0.0f, 0.0f}, {0.0f, 0.0f, 1.0f}, {0.3f, 0.8f, 0.3f}};
    const uint16_t pyrJnt[16] = {0,0,0,0, 0,0,0,0, 0,0,0,0, 0,0,0,0};
    const float pyrWgt[16]    = {1,0,0,0, 1,0,0,0, 1,0,0,0, 1,0,0,0};
    const uint32_t pyrIdx[12] = {0,2,1, 0,1,3, 1,2,3, 2,0,3}; // U32 indices!
    const int accM1P0Pos = addAcc(addBV(pyrPos, sizeof(pyrPos), 0, 34962), 0, 5126, 4, "VEC3");
    const int accM1P0Jnt = addAcc(addBV(pyrJnt, sizeof(pyrJnt), 0, 34962), 0, 5123, 4, "VEC4");
    const int accM1P0Wgt = addAcc(addBV(pyrWgt, sizeof(pyrWgt), 0, 34962), 0, 5126, 4, "VEC4");
    const int accM1P0Idx = addAcc(addBV(pyrIdx, sizeof(pyrIdx), 0, 34963), 0, 5125, 12, "SCALAR");

    // --- Mesh 1, Prim 1: Ribbon using TRIANGLE_STRIP (mode=5)
    const Vec3 ribPos[4] = {{0.0f, 0.0f, 0.0f}, {0.0f, 0.2f, 0.0f}, {0.5f, 0.0f, 0.0f}, {0.5f, 0.2f, 0.0f}};
    const int accM1P1Pos = addAcc(addBV(ribPos, sizeof(ribPos), 0, 34962), 0, 5126, 4, "VEC3");

    // --- Full 4x4 Node Hierarchy & IBMs (non-identity rotation + uniform scale!)
    const Vec3 rootT{1.0f, 2.0f, 3.0f};
    const Quat rootR = Quat::fromAxisAngle({0.0f, 1.0f, 0.0f}, 90.0f * kDeg2Rad);
    const Vec3 rootS{2.0f, 2.0f, 2.0f};
    const Mat4 rootWorld = Mat4::fromTRS(rootT, rootR, rootS);

    const Vec3 j0T{0.0f, 1.0f, 0.0f};
    const Quat j0R = Quat::fromAxisAngle({0.0f, 0.0f, 1.0f}, 45.0f * kDeg2Rad);
    const Vec3 j0S{1.0f, 1.0f, 1.0f};
    outJoint0World = rootWorld * Mat4::fromTRS(j0T, j0R, j0S);

    const Vec3 j1T{0.0f, 0.5f, 0.0f};
    const Quat j1R = Quat::fromAxisAngle({1.0f, 0.0f, 0.0f}, -30.0f * kDeg2Rad);
    const Vec3 j1S{1.0f, 1.0f, 1.0f};
    outJoint1World = outJoint0World * Mat4::fromTRS(j1T, j1R, j1S);

    (void)outJoint0World.inverse(outJoint0Ibm);
    (void)outJoint1World.inverse(outJoint1Ibm);

    // Prop node uses explicit 4x4 matrix (translation + 90 deg Y rot + scale 1.5)
    const Mat4 propLocal = Mat4::fromTRS({-2.0f, 0.5f, 1.0f},
                                         Quat::fromAxisAngle({0.0f, 1.0f, 0.0f}, 90.0f * kDeg2Rad),
                                         {1.5f, 1.5f, 1.5f});
    outPropWorld = rootWorld * propLocal;
    Mat4 propIbm{};
    (void)outPropWorld.inverse(propIbm);

    float skin0Ibms[32];
    std::memcpy(skin0Ibms,      outJoint0Ibm.m, 64);
    std::memcpy(skin0Ibms + 16, outJoint1Ibm.m, 64);
    const int accSkin0Ibm = addAcc(addBV(skin0Ibms, sizeof(skin0Ibms), 0, 0), 0, 5126, 2, "MAT4");
    const int accSkin1Ibm = addAcc(addBV(propIbm.m, 64, 0, 0), 0, 5126, 1, "MAT4");

    // --- 4 Embedded Images (PNG, JPEG, KTX2 BC7, DDS BC7)
    const auto pngBytes  = makeTestPng8x8();
    const auto jpgBytes  = makeTestJpegHeader16x12();
    const auto ktx2Bytes = makeTestKtx2Header64x32();
    const auto bc7Bytes  = makeTestDdsBc7Header32x32();
    const int bvImg0 = addBV(pngBytes.data(),  pngBytes.size(),  0, 0);
    const int bvImg1 = addBV(jpgBytes.data(),  jpgBytes.size(),  0, 0);
    const int bvImg2 = addBV(ktx2Bytes.data(), ktx2Bytes.size(), 0, 0);
    const int bvImg3 = addBV(bc7Bytes.data(),  bc7Bytes.size(),  0, 0);

    // --- Animations (LINEAR translation, STEP scale, LINEAR rotation, CUBICSPLINE translation)
    const float times[2] = {0.0f, 1.0f};
    const float tLin[6]  = {0.0f, 0.0f, 0.0f,  2.0f, 4.0f, 6.0f};
    const float sStep[6] = {1.0f, 1.0f, 1.0f,  3.0f, 3.0f, 3.0f};
    const Quat qEnd = Quat::fromAxisAngle({0.0f, 1.0f, 0.0f}, 90.0f * kDeg2Rad);
    const float rLin[8]  = {0.0f, 0.0f, 0.0f, 1.0f,  qEnd.x, qEnd.y, qEnd.z, qEnd.w};
    // CubicSpline: [in0, val0, out0, in1, val1, out1]
    const float tCub[18] = {
        0.0f, 0.0f, 0.0f,  0.0f, 0.0f, 0.0f,  1.0f, 0.0f, 0.0f,
        1.0f, 0.0f, 0.0f,  1.0f, 0.0f, 0.0f,  0.0f, 0.0f, 0.0f
    };
    const int accATime = addAcc(addBV(times, sizeof(times), 0, 0), 0, 5126, 2, "SCALAR");
    const int accATLin = addAcc(addBV(tLin,  sizeof(tLin),  0, 0), 0, 5126, 2, "VEC3");
    const int accASStp = addAcc(addBV(sStep, sizeof(sStep), 0, 0), 0, 5126, 2, "VEC3");
    const int accARLin = addAcc(addBV(rLin,  sizeof(rLin),  0, 0), 0, 5126, 2, "VEC4");
    const int accATCub = addAcc(addBV(tCub,  sizeof(tCub),  0, 0), 0, 5126, 6, "VEC3");

    std::ostringstream js;
    js << std::fixed << std::setprecision(7);
    js << "{\"asset\":{\"version\":\"2.0\",\"generator\":\"r1c-independent-spec-builder\"},";
    js << "\"scene\":0,\"scenes\":[{\"nodes\":[0]}],";

    // Nodes:
    //   0: root (TRS, children [1, 2, 4])
    //   1: char_mesh_node (mesh 0, skin 0)
    //   2: joint_0 (TRS, child [3])
    //   3: joint_1 (TRS)
    //   4: prop_matrix_node (explicit 4x4 matrix, mesh 1, skin 1)
    js << "\"nodes\":["
       << "{\"name\":\"root\",\"translation\":[" << rootT.x << "," << rootT.y << "," << rootT.z << "],"
       << "\"rotation\":[" << rootR.x << "," << rootR.y << "," << rootR.z << "," << rootR.w << "],"
       << "\"scale\":[" << rootS.x << "," << rootS.y << "," << rootS.z << "],\"children\":[1,2,4]},"
       << "{\"name\":\"char_mesh\",\"mesh\":0,\"skin\":0},"
       << "{\"name\":\"joint_0\",\"translation\":[" << j0T.x << "," << j0T.y << "," << j0T.z << "],"
       << "\"rotation\":[" << j0R.x << "," << j0R.y << "," << j0R.z << "," << j0R.w << "],\"children\":[3]},"
       << "{\"name\":\"joint_1\",\"translation\":[" << j1T.x << "," << j1T.y << "," << j1T.z << "],"
       << "\"rotation\":[" << j1R.x << "," << j1R.y << "," << j1R.z << "," << j1R.w << "]},"
       << "{\"name\":\"prop_mat\",\"mesh\":1,\"skin\":1,\"matrix\":[";
    for (int i = 0; i < 16; ++i) {
        if (i) js << ",";
        js << propLocal.m[i];
    }
    js << "]}],";

    // 2 Skins
    js << "\"skins\":["
       << "{\"name\":\"skin_char\",\"skeleton\":2,\"joints\":[2,3],\"inverseBindMatrices\":" << accSkin0Ibm << "},"
       << "{\"name\":\"skin_prop\",\"skeleton\":4,\"joints\":[4],\"inverseBindMatrices\":" << accSkin1Ibm << "}"
       << "],";

    // 2 Meshes, 5 Primitives
    js << "\"meshes\":["
       << "{\"name\":\"character_multi_prim\",\"primitives\":["
       << "{\"attributes\":{\"POSITION\":" << accM0P0Pos << ",\"NORMAL\":" << accM0P0Nrm
       << ",\"TEXCOORD_0\":" << accM0P0Uv << ",\"JOINTS_0\":" << accM0P0Jnt
       << ",\"WEIGHTS_0\":" << accM0P0Wgt << "},\"indices\":" << accM0P0Idx << ",\"material\":0},"
       << "{\"attributes\":{\"POSITION\":" << accM0P1Pos << "},\"indices\":" << accM0P1Idx << ",\"material\":1},"
       << "{\"attributes\":{\"POSITION\":" << accM0P2Pos << "},\"indices\":" << accM0P2Idx << ",\"material\":2}"
       << "]},"
       << "{\"name\":\"prop_multi_skin\",\"primitives\":["
       << "{\"attributes\":{\"POSITION\":" << accM1P0Pos << ",\"JOINTS_0\":" << accM1P0Jnt
       << ",\"WEIGHTS_0\":" << accM1P0Wgt << "},\"indices\":" << accM1P0Idx << ",\"material\":0},"
       << "{\"attributes\":{\"POSITION\":" << accM1P1Pos << "},\"mode\":5,\"material\":1}"
       << "]}],";

    // 3 Materials (OPAQUE, MASK+doubleSided+emissive, BLEND)
    js << "\"materials\":["
       << "{\"name\":\"mat_opaque\",\"pbrMetallicRoughness\":{\"baseColorFactor\":[0.9,0.8,0.7,1.0],"
       << "\"metallicFactor\":0.85,\"roughnessFactor\":0.25,\"baseColorTexture\":{\"index\":0},"
       << "\"metallicRoughnessTexture\":{\"index\":1}},\"normalTexture\":{\"index\":2,\"scale\":0.75},"
       << "\"occlusionTexture\":{\"index\":1,\"strength\":0.9},\"emissiveTexture\":{\"index\":3},"
       << "\"emissiveFactor\":[0.1,0.2,0.3]},"
       << "{\"name\":\"mat_cloth_mask\",\"alphaMode\":\"MASK\",\"alphaCutoff\":0.35,\"doubleSided\":true,"
       << "\"pbrMetallicRoughness\":{\"baseColorFactor\":[0.7,0.1,0.15,1.0],\"metallicFactor\":0.0,\"roughnessFactor\":0.9},"
       << "\"emissiveFactor\":[0.2,0.4,0.8]},"
       << "{\"name\":\"mat_visor_blend\",\"alphaMode\":\"BLEND\",\"pbrMetallicRoughness\":{"
       << "\"baseColorFactor\":[0.2,0.8,1.0,0.5],\"metallicFactor\":0.1,\"roughnessFactor\":0.15}}"
       << "],";

    js << "\"images\":["
       << "{\"name\":\"img_png\",\"bufferView\":" << bvImg0 << ",\"mimeType\":\"image/png\"},"
       << "{\"name\":\"img_jpg\",\"bufferView\":" << bvImg1 << ",\"mimeType\":\"image/jpeg\"},"
       << "{\"name\":\"img_ktx2\",\"bufferView\":" << bvImg2 << ",\"mimeType\":\"image/ktx2\"},"
       << "{\"name\":\"img_bc7\",\"bufferView\":" << bvImg3 << ",\"mimeType\":\"image/vnd-ms.dds\"}"
       << "],\"textures\":["
       << "{\"source\":0},{\"source\":1},{\"source\":2},{\"source\":3}],";

    // Animations
    js << "\"animations\":[{\"name\":\"test_clip\",\"samplers\":["
       << "{\"input\":" << accATime << ",\"output\":" << accATLin << ",\"interpolation\":\"LINEAR\"},"
       << "{\"input\":" << accATime << ",\"output\":" << accASStp << ",\"interpolation\":\"STEP\"},"
       << "{\"input\":" << accATime << ",\"output\":" << accARLin << ",\"interpolation\":\"LINEAR\"},"
       << "{\"input\":" << accATime << ",\"output\":" << accATCub << ",\"interpolation\":\"CUBICSPLINE\"}"
       << "],\"channels\":["
       << "{\"sampler\":0,\"target\":{\"node\":2,\"path\":\"translation\"}},"
       << "{\"sampler\":1,\"target\":{\"node\":2,\"path\":\"scale\"}},"
       << "{\"sampler\":2,\"target\":{\"node\":2,\"path\":\"rotation\"}},"
       << "{\"sampler\":3,\"target\":{\"node\":3,\"path\":\"translation\"}}"
       << "]}],";

    js << "\"buffers\":[{\"byteLength\":" << bin.size() << "}],\"bufferViews\":[";
    for (size_t i = 0; i < bvs.size(); ++i) {
        if (i) js << ",";
        js << "{\"buffer\":0,\"byteOffset\":" << bvs[i].off << ",\"byteLength\":" << bvs[i].len;
        if (bvs[i].stride > 0) js << ",\"byteStride\":" << bvs[i].stride;
        if (bvs[i].target > 0) js << ",\"target\":" << bvs[i].target;
        js << "}";
    }
    js << "],\"accessors\":[";
    for (size_t i = 0; i < accs.size(); ++i) {
        if (i) js << ",";
        const auto& a = accs[i];
        js << "{\"bufferView\":" << a.bv << ",\"byteOffset\":" << a.off
           << ",\"componentType\":" << a.comp << ",\"count\":" << a.cnt
           << ",\"type\":\"" << a.type << "\"";
        if (a.norm) js << ",\"normalized\":true";
        js << "}";
    }
    js << "]}";

    return packRawGlb(js.str(), bin);
}

// Negative-test GLB builders for structured error matrix
std::vector<uint8_t> buildFaultNonUniformJointScaleGlb() {
    std::vector<uint8_t> bin;
    const Vec3 pos[3] = {{0,0,0},{1,0,0},{0,1,0}};
    const uint8_t jnt[12] = {0,0,0,0, 0,0,0,0, 0,0,0,0};
    const float wgt[12]   = {1,0,0,0, 1,0,0,0, 1,0,0,0};
    const size_t oP = appendAlign4(bin, pos, sizeof(pos));
    const size_t oJ = appendAlign4(bin, jnt, sizeof(jnt));
    const size_t oW = appendAlign4(bin, wgt, sizeof(wgt));
    std::ostringstream js;
    js << "{\"asset\":{\"version\":\"2.0\"},\"scene\":0,\"scenes\":[{\"nodes\":[0,1]}],"
       << "\"nodes\":[{\"name\":\"skinned_mesh\",\"mesh\":0,\"skin\":0},"
       << "{\"name\":\"bad_joint_scale\",\"scale\":[1.0,2.5,1.0]}],"
       << "\"skins\":[{\"name\":\"bad_skin\",\"joints\":[1]}],"
       << "\"meshes\":[{\"primitives\":[{\"attributes\":{\"POSITION\":0,\"JOINTS_0\":1,\"WEIGHTS_0\":2}}]}],"
       << "\"buffers\":[{\"byteLength\":" << bin.size() << "}],"
       << "\"bufferViews\":["
       << "{\"buffer\":0,\"byteOffset\":" << oP << ",\"byteLength\":" << sizeof(pos) << "},"
       << "{\"buffer\":0,\"byteOffset\":" << oJ << ",\"byteLength\":" << sizeof(jnt) << "},"
       << "{\"buffer\":0,\"byteOffset\":" << oW << ",\"byteLength\":" << sizeof(wgt) << "}],"
       << "\"accessors\":["
       << "{\"bufferView\":0,\"componentType\":5126,\"count\":3,\"type\":\"VEC3\"},"
       << "{\"bufferView\":1,\"componentType\":5121,\"count\":3,\"type\":\"VEC4\"},"
       << "{\"bufferView\":2,\"componentType\":5126,\"count\":3,\"type\":\"VEC4\"}]}";
    return packRawGlb(js.str(), bin);
}

std::vector<uint8_t> buildFaultMissingPositionGlb() {
    std::vector<uint8_t> bin;
    const Vec3 nrm[3] = {{0,1,0},{0,1,0},{0,1,0}};
    const size_t oN = appendAlign4(bin, nrm, sizeof(nrm));
    std::ostringstream js;
    js << "{\"asset\":{\"version\":\"2.0\"},\"scene\":0,\"scenes\":[{\"nodes\":[0]}],"
       << "\"nodes\":[{\"mesh\":0}],\"meshes\":[{\"primitives\":[{\"attributes\":{\"NORMAL\":0}}]}],"
       << "\"buffers\":[{\"byteLength\":" << bin.size() << "}],"
       << "\"bufferViews\":[{\"buffer\":0,\"byteOffset\":" << oN << ",\"byteLength\":" << sizeof(nrm) << "}],"
       << "\"accessors\":[{\"bufferView\":0,\"componentType\":5126,\"count\":3,\"type\":\"VEC3\"}]}";
    return packRawGlb(js.str(), bin);
}

std::vector<uint8_t> buildFaultLinesPrimitiveGlb() {
    std::vector<uint8_t> bin;
    const Vec3 pos[2] = {{0,0,0},{1,0,0}};
    const size_t oP = appendAlign4(bin, pos, sizeof(pos));
    std::ostringstream js;
    js << "{\"asset\":{\"version\":\"2.0\"},\"scene\":0,\"scenes\":[{\"nodes\":[0]}],"
       << "\"nodes\":[{\"mesh\":0}],\"meshes\":[{\"primitives\":[{\"mode\":1,\"attributes\":{\"POSITION\":0}}]}],"
       << "\"buffers\":[{\"byteLength\":" << bin.size() << "}],"
       << "\"bufferViews\":[{\"buffer\":0,\"byteOffset\":" << oP << ",\"byteLength\":" << sizeof(pos) << "}],"
       << "\"accessors\":[{\"bufferView\":0,\"componentType\":5126,\"count\":2,\"type\":\"VEC3\"}]}";
    return packRawGlb(js.str(), bin);
}

std::vector<uint8_t> buildFaultDracoRequiredGlb() {
    const std::string js =
        "{\"asset\":{\"version\":\"2.0\"},"
        "\"extensionsUsed\":[\"KHR_draco_mesh_compression\"],"
        "\"extensionsRequired\":[\"KHR_draco_mesh_compression\"],"
        "\"scenes\":[{\"nodes\":[]}]}";
    return packRawGlb(js, {});
}

std::vector<uint8_t> buildFaultJointOobGlb() {
    std::vector<uint8_t> bin;
    const Vec3 pos[3] = {{0,0,0},{1,0,0},{0,1,0}};
    const uint8_t jnt[12] = {99,0,0,0, 0,0,0,0, 0,0,0,0}; // joint 99 >= 1!
    const float wgt[12]   = {1,0,0,0, 1,0,0,0, 1,0,0,0};
    const size_t oP = appendAlign4(bin, pos, sizeof(pos));
    const size_t oJ = appendAlign4(bin, jnt, sizeof(jnt));
    const size_t oW = appendAlign4(bin, wgt, sizeof(wgt));
    std::ostringstream js;
    js << "{\"asset\":{\"version\":\"2.0\"},\"scene\":0,\"scenes\":[{\"nodes\":[0,1]}],"
       << "\"nodes\":[{\"name\":\"oob_mesh\",\"mesh\":0,\"skin\":0},{\"name\":\"j0\"}],"
       << "\"skins\":[{\"name\":\"s0\",\"joints\":[1]}],"
       << "\"meshes\":[{\"primitives\":[{\"attributes\":{\"POSITION\":0,\"JOINTS_0\":1,\"WEIGHTS_0\":2}}]}],"
       << "\"buffers\":[{\"byteLength\":" << bin.size() << "}],"
       << "\"bufferViews\":["
       << "{\"buffer\":0,\"byteOffset\":" << oP << ",\"byteLength\":" << sizeof(pos) << "},"
       << "{\"buffer\":0,\"byteOffset\":" << oJ << ",\"byteLength\":" << sizeof(jnt) << "},"
       << "{\"buffer\":0,\"byteOffset\":" << oW << ",\"byteLength\":" << sizeof(wgt) << "}],"
       << "\"accessors\":["
       << "{\"bufferView\":0,\"componentType\":5126,\"count\":3,\"type\":\"VEC3\"},"
       << "{\"bufferView\":1,\"componentType\":5121,\"count\":3,\"type\":\"VEC4\"},"
       << "{\"bufferView\":2,\"componentType\":5126,\"count\":3,\"type\":\"VEC4\"}]}";
    return packRawGlb(js.str(), bin);
}

bool mat4Near(const Mat4& a, const Mat4& b, float eps = 1e-4f) {
    for (int i = 0; i < 16; ++i) {
        if (std::fabs(a.m[i] - b.m[i]) > eps) return false;
    }
    return true;
}

} // namespace

int main(int argc, char** argv) {
    std::string samplesDir;
    for (int i = 1; i + 1 < argc; ++i) {
        if (std::strcmp(argv[i], "--samples-dir") == 0) {
            samplesDir = argv[i + 1];
        }
    }

    bool allOk = true;

    // ------------------------------------------------------------------------
    // 1. Unified PbrMaterialDesc type identity check (procedural == glTF)
    // ------------------------------------------------------------------------
    const auto procMat = makeProceduralPbrMaterial("proc_test", true);
    static_assert(std::is_same_v<decltype(procMat), const PbrMaterialDesc>,
                  "Procedural and glTF materials must share identical PbrMaterialDesc");

    // ------------------------------------------------------------------------
    // 2. Comprehensive Independent Spec GLB Import Test
    // ------------------------------------------------------------------------
    Mat4 expJ0W{}, expJ1W{}, expJ0Ibm{}, expJ1Ibm{}, expPropW{};
    const auto specGlb = buildComprehensiveSpecGlb(expJ0W, expJ1W, expJ0Ibm, expJ1Ibm, expPropW);
    const ImportedGltfAsset a = importGlbMemory(specGlb.data(), specGlb.size(), "spec_comprehensive.glb");

    const bool specLoaded = a.ok && a.errors.empty();
    const bool multiMeshPrimOk = (a.meshes.size() == 2) &&
                                 (a.meshes[0].primitives.size() == 3) &&
                                 (a.meshes[1].primitives.size() == 2) &&
                                 (a.totalPrimitives == 5) &&
                                 (a.totalTriangles == 22); // 12 + 2 + 2 + 4 + 2 (low-poly < 5000 accepted!)

    // Non-watertight open cloth primitive MUST be accepted & accurately diagnosed
    bool openClothDiagOk = false;
    if (multiMeshPrimOk) {
        const auto& bodyPrim = a.meshes[0].primitives[0];
        const auto& capePrim = a.meshes[0].primitives[1];
        openClothDiagOk = bodyPrim.topology.isWatertight &&
                          !capePrim.topology.isWatertight &&
                          capePrim.topology.isOpenSurface &&
                          (capePrim.topology.openEdgeCount == 4);
    }

    // Interleaved byteStride=36 + weight normalization (100/255, 100/255 -> 0.5, 0.5, sum == 1.0)
    bool strideAndWeightsOk = false;
    if (multiMeshPrimOk) {
        const auto& p0 = a.meshes[0].primitives[0];
        strideAndWeightsOk = p0.hasSkin && (p0.weightsNormalizedCount == 8) && (p0.weights.size() == 8);
        for (size_t i = 0; i < p0.weights.size(); ++i) {
            const float sum = p0.weights[i][0] + p0.weights[i][1] + p0.weights[i][2] + p0.weights[i][3];
            if (std::fabs(sum - 1.0f) > 1e-5f || std::fabs(p0.weights[i][0] - 0.5f) > 1e-4f ||
                std::fabs(p0.weights[i][1] - 0.5f) > 1e-4f) {
                strideAndWeightsOk = false;
            }
        }
    }

    // Full 4x4 node hierarchy & full 4x4 IBMs (world * IBM == Identity!)
    bool hierarchyAndIbmOk = false;
    if (specLoaded && a.nodes.size() == 5 && a.skins.size() == 2) {
        const Mat4 id0 = a.nodes[2].worldMatrix * a.skins[0].inverseBindMatrices[0];
        const Mat4 id1 = a.nodes[3].worldMatrix * a.skins[0].inverseBindMatrices[1];
        const Mat4 idP = a.nodes[4].worldMatrix * a.skins[1].inverseBindMatrices[0];
        hierarchyAndIbmOk = mat4Near(a.nodes[2].worldMatrix, expJ0W) &&
                            mat4Near(a.nodes[3].worldMatrix, expJ1W) &&
                            mat4Near(a.nodes[4].worldMatrix, expPropW) &&
                            mat4Near(id0, Mat4::identity()) &&
                            mat4Near(id1, Mat4::identity()) &&
                            mat4Near(idP, Mat4::identity());
    }

    // PBR materials & all 4 image containers + PNG decode + mip pyramid
    bool pbrAndImagesOk = false;
    if (specLoaded && a.materials.size() == 3 && a.images.size() == 4) {
        const bool matsOk =
            (a.materials[0].alphaMode == AlphaMode::Opaque) &&
            (a.materials[0].baseColorTexture == 0) &&
            (a.materials[0].metallicRoughnessTexture == 1) &&
            (a.materials[0].normalTexture == 2) &&
            (a.materials[0].occlusionTexture == 1) &&
            (a.materials[0].emissiveTexture == 3) &&
            (a.materials[1].alphaMode == AlphaMode::Mask) &&
            (std::fabs(a.materials[1].alphaCutoff - 0.35f) < 1e-5f) &&
            (a.materials[1].doubleSided == true) &&
            (a.materials[2].alphaMode == AlphaMode::Blend) &&
            (std::fabs(a.materials[2].baseColorFactor.w - 0.5f) < 1e-5f);

        const auto& im0 = a.images[0];
        const auto& im1 = a.images[1];
        const auto& im2 = a.images[2];
        const auto& im3 = a.images[3];
        const bool pngPixOk = im0.decoded && im0.mipChainRgba8.size() >= 8 * 8 * 4 &&
                              im0.mipChainRgba8[0] == 40u && im0.mipChainRgba8[1] == 200u &&
                              im0.mipChainRgba8[2] == 240u && im0.mipChainRgba8[3] == 255u &&
                              im0.mipChainRgba8[4] == 220u && im0.mipChainRgba8[5] == 80u;
        const bool imgsOk =
            (im0.format == ImageContainerFormat::Png && im0.width == 8 && im0.height == 8 &&
             im0.mipLevels.size() == 4 && pngPixOk) &&
            (im1.format == ImageContainerFormat::Jpeg && im1.width == 16 && im1.height == 12 &&
             im1.channels == 3 && im1.mipLevels.size() == 5) &&
            (im2.format == ImageContainerFormat::Ktx2 && im2.vkOrDxgiFmt == 145u &&
             im2.width == 64 && im2.height == 32 && im2.mipLevels.size() == 4) &&
            (im3.format == ImageContainerFormat::Bc7Dds && im3.vkOrDxgiFmt == 98u &&
             im3.width == 32 && im3.height == 32 && im3.mipLevels.size() == 3);
        pbrAndImagesOk = matsOk && imgsOk;
    }

    // Animation clip evaluation (LINEAR, STEP, CUBICSPLINE)
    bool animOk = false;
    if (specLoaded && a.animations.size() == 1 && a.animations[0].channels.size() == 4) {
        Vec3 t2{}, s2{1,1,1};
        Quat r2 = Quat::identity();
        const bool hit2 = sampleAnimClipForNode(a.animations[0], 2, 0.5f, t2, r2, s2);
        const Quat expR45 = Quat::fromAxisAngle({0.0f, 1.0f, 0.0f}, 45.0f * kDeg2Rad);
        const float rDot = std::fabs(dot(r2, expR45));

        Vec3 t2End{}, s2End{1,1,1};
        Quat r2End = Quat::identity();
        (void)sampleAnimClipForNode(a.animations[0], 2, 1.0f, t2End, r2End, s2End);

        Vec3 t3{}, s3{1,1,1};
        Quat r3 = Quat::identity();
        const bool hit3 = sampleAnimClipForNode(a.animations[0], 3, 0.5f, t3, r3, s3);

        animOk = hit2 && hit3 &&
                 std::fabs(t2.x - 1.0f) < 1e-4f && std::fabs(t2.y - 2.0f) < 1e-4f && std::fabs(t2.z - 3.0f) < 1e-4f &&
                 std::fabs(s2.x - 1.0f) < 1e-4f && std::fabs(s2End.x - 3.0f) < 1e-4f &&
                 (rDot > 0.9999f) &&
                 std::fabs(t3.x - 0.5f) < 1e-4f;
    }

    const bool meshletsOk = specLoaded && (a.totalMeshlets >= 5) && (a.contentHashXxh3 != 0ULL);

    if (!specLoaded || !multiMeshPrimOk || !openClothDiagOk || !strideAndWeightsOk ||
        !hierarchyAndIbmOk || !pbrAndImagesOk || !animOk || !meshletsOk) {
        allOk = false;
    }

    // ------------------------------------------------------------------------
    // 3. Structured Error Rejection Matrix (ZERO silent drops!)
    // ------------------------------------------------------------------------
    const auto f1 = buildFaultNonUniformJointScaleGlb();
    const auto r1 = importGlbMemory(f1.data(), f1.size(), "fault_non_uniform_joint.glb");
    const bool rejNonUniform = !r1.ok && !r1.errors.empty() &&
                               r1.errors[0].code == "NON_UNIFORM_SKIN_JOINT_SCALE" &&
                               r1.errors[0].nodeIndex == 1 &&
                               r1.errors[0].nodeName == "bad_joint_scale" &&
                               r1.errors[0].skinIndex == 0 &&
                               r1.errors[0].filePath == "fault_non_uniform_joint.glb";

    const auto f2 = buildFaultMissingPositionGlb();
    const auto r2 = importGlbMemory(f2.data(), f2.size(), "fault_missing_pos.glb");
    const bool rejMissingPos = !r2.ok && !r2.errors.empty() &&
                               r2.errors[0].code == "MISSING_POSITION" &&
                               r2.errors[0].meshIndex == 0 && r2.errors[0].primitiveIndex == 0;

    const auto f3 = buildFaultLinesPrimitiveGlb();
    const auto r3 = importGlbMemory(f3.data(), f3.size(), "fault_lines.glb");
    const bool rejLines = !r3.ok && !r3.errors.empty() &&
                          r3.errors[0].code == "UNSUPPORTED_PRIMITIVE_MODE" &&
                          r3.errors[0].meshIndex == 0 && r3.errors[0].primitiveIndex == 0;

    const auto f4 = buildFaultDracoRequiredGlb();
    const auto r4 = importGlbMemory(f4.data(), f4.size(), "fault_draco.glb");
    const bool rejDraco = !r4.ok && !r4.errors.empty() &&
                          r4.errors[0].code == "UNSUPPORTED_REQUIRED_EXTENSION";

    const auto f5 = buildFaultJointOobGlb();
    const auto r5 = importGlbMemory(f5.data(), f5.size(), "fault_joint_oob.glb");
    const bool rejJointOob = !r5.ok && !r5.errors.empty() &&
                             r5.errors[0].code == "JOINT_INDEX_OUT_OF_RANGE" &&
                             r5.errors[0].skinIndex == 0;

    const bool errorMatrixOk = rejNonUniform && rejMissingPos && rejLines && rejDraco && rejJointOob;
    if (!errorMatrixOk) allOk = false;

    // ------------------------------------------------------------------------
    // 4. External Khronos glTF-Sample-Assets Verification
    // ------------------------------------------------------------------------
    struct SampleSummary {
        std::string name;
        bool        ok = false;
        uint32_t    meshes = 0, prims = 0, verts = 0, tris = 0, meshlets = 0;
        uint32_t    nodes = 0, skins = 0, mats = 0, imgs = 0, anims = 0;
        uint32_t    decodedPngs = 0;
        uint64_t    hash = 0;
        std::string err;
    };
    std::vector<SampleSummary> sampleResults;

    if (!samplesDir.empty() && std::filesystem::exists(samplesDir)) {
        const std::vector<std::string> sampleFiles = {
            "CesiumMan.glb",
            "BoxTextured.glb",
            "RiggedSimple.glb",
            "BoxInterleaved.glb",
            "InterpolationTest.glb",
            "Avocado.glb"
        };
        for (const auto& fn : sampleFiles) {
            const std::filesystem::path full = std::filesystem::path(samplesDir) / fn;
            if (!std::filesystem::exists(full)) continue;
            const ImportedGltfAsset sa = importGltfFile(full.string());
            SampleSummary ss{};
            ss.name     = fn;
            ss.ok       = sa.ok;
            ss.meshes   = static_cast<uint32_t>(sa.meshes.size());
            ss.prims    = sa.totalPrimitives;
            ss.verts    = sa.totalVertices;
            ss.tris     = sa.totalTriangles;
            ss.meshlets = sa.totalMeshlets;
            ss.nodes    = static_cast<uint32_t>(sa.nodes.size());
            ss.skins    = static_cast<uint32_t>(sa.skins.size());
            ss.mats     = static_cast<uint32_t>(sa.materials.size());
            ss.imgs     = static_cast<uint32_t>(sa.images.size());
            ss.anims    = static_cast<uint32_t>(sa.animations.size());
            ss.hash     = sa.contentHashXxh3;
            for (const auto& im : sa.images) {
                if (im.decoded) ++ss.decodedPngs;
            }
            if (!sa.ok && !sa.errors.empty()) {
                ss.err = sa.errors[0].format();
                allOk = false;
            }
            sampleResults.push_back(std::move(ss));
        }
    }

    // ------------------------------------------------------------------------
    // 3b. Bare filename (empty parent_path()) regression test for box.glb & external-buffer mesh.gltf
    // ------------------------------------------------------------------------
    bool bareGlbOk = false;
    bool bareGltfOk = false;
    {
        const auto uniqueSuffix =
            std::to_string(
#if !defined(_WIN32)
                static_cast<unsigned long long>(::getpid())
#else
                0ULL
#endif
                ) +
            "_" +
            std::to_string(static_cast<unsigned long long>(
                std::chrono::steady_clock::now().time_since_epoch().count()));
        const auto tmpDir =
            std::filesystem::temp_directory_path() / ("ae_r1c_bare_filename_test_" + uniqueSuffix);
        std::error_code ec;
        std::filesystem::remove_all(tmpDir, ec);
        std::filesystem::create_directories(tmpDir, ec);

        // Write box.glb from specGlb
        {
            std::ofstream outGlb(tmpDir / "box.glb", std::ios::binary);
            outGlb.write(reinterpret_cast<const char*>(specGlb.data()),
                         static_cast<std::streamsize>(specGlb.size()));
        }

        // Write mesh.bin (3 float3 positions = 36B + 3 uint16 indices = 6B -> 44B aligned) + mesh.gltf
        {
            const float verts[9] = {0.0f, 0.0f, 0.0f, 1.0f, 0.0f, 0.0f, 0.0f, 1.0f, 0.0f};
            const uint16_t idx[3] = {0u, 1u, 2u};
            uint8_t binBuf[44]{};
            std::memcpy(binBuf, verts, sizeof(verts));
            std::memcpy(binBuf + 36, idx, sizeof(idx));
            std::ofstream outBin(tmpDir / "mesh.bin", std::ios::binary);
            outBin.write(reinterpret_cast<const char*>(binBuf), sizeof(binBuf));

            const char* gltfJson = R"JSON({
  "asset": { "version": "2.0" },
  "buffers": [{ "uri": "mesh.bin", "byteLength": 44 }],
  "bufferViews": [
    { "buffer": 0, "byteOffset": 0, "byteLength": 36 },
    { "buffer": 0, "byteOffset": 36, "byteLength": 6 }
  ],
  "accessors": [
    { "bufferView": 0, "componentType": 5126, "count": 3, "type": "VEC3", "min": [0,0,0], "max": [1,1,0] },
    { "bufferView": 1, "componentType": 5123, "count": 3, "type": "SCALAR" }
  ],
  "meshes": [{ "primitives": [{ "attributes": { "POSITION": 0 }, "indices": 1 }] }],
  "nodes": [{ "mesh": 0 }],
  "scenes": [{ "nodes": [0] }],
  "scene": 0
})JSON";
            std::ofstream outGltf(tmpDir / "mesh.gltf", std::ios::binary);
            outGltf.write(gltfJson, static_cast<std::streamsize>(std::strlen(gltfJson)));
        }

        const auto prevCwd = std::filesystem::current_path(ec);
        std::filesystem::current_path(tmpDir, ec);
        if (!ec) {
            const ImportedGltfAsset bareGlb = importGltfFile("box.glb");
            const ImportedGltfAsset dotGlb  = importGltfFile("./box.glb");
            bareGlbOk = bareGlb.ok && dotGlb.ok &&
                        bareGlb.contentHashXxh3 == dotGlb.contentHashXxh3 &&
                        bareGlb.contentHashXxh3 == a.contentHashXxh3;

            const ImportedGltfAsset bareGltf = importGltfFile("mesh.gltf");
            const ImportedGltfAsset dotGltf  = importGltfFile("./mesh.gltf");
            bareGltfOk = bareGltf.ok && dotGltf.ok &&
                         bareGltf.totalVertices == 3 && bareGltf.totalTriangles == 1 &&
                         bareGltf.contentHashXxh3 == dotGltf.contentHashXxh3;

            std::filesystem::current_path(prevCwd, ec);
        }
        std::filesystem::remove_all(tmpDir, ec);
        if (!bareGlbOk || !bareGltfOk) allOk = false;
    }

    // Print deterministic JSON summary
    std::printf(
        "{\"test\":\"ae_r1c_gltf_importer_test\","
        "\"spec_glb\":{\"ok\":%s,\"multi_mesh_prim\":%s,\"open_cloth_diag\":%s,"
        "\"stride_and_weights\":%s,\"hierarchy_and_ibm\":%s,\"pbr_and_images\":%s,"
        "\"anim_step_linear_cubic\":%s,\"meshlets\":%s,"
        "\"meshes\":%zu,\"prims\":%u,\"verts\":%u,\"tris\":%u,\"meshlets_count\":%u,"
        "\"skins\":%zu,\"materials\":%zu,\"images\":%zu,\"animations\":%zu,"
        "\"content_hash_xxh3\":\"0x%016llx\"},"
        "\"error_matrix\":{\"non_uniform_joint\":%s,\"missing_pos\":%s,\"lines_mode\":%s,"
        "\"draco_required\":%s,\"joint_oob\":%s,\"all_ok\":%s},"
        "\"bare_filename\":{\"box_glb\":%s,\"mesh_gltf\":%s,\"all_ok\":%s},"
        "\"khronos_samples\":[",
        specLoaded ? "true" : "false",
        multiMeshPrimOk ? "true" : "false",
        openClothDiagOk ? "true" : "false",
        strideAndWeightsOk ? "true" : "false",
        hierarchyAndIbmOk ? "true" : "false",
        pbrAndImagesOk ? "true" : "false",
        animOk ? "true" : "false",
        meshletsOk ? "true" : "false",
        a.meshes.size(), a.totalPrimitives, a.totalVertices, a.totalTriangles, a.totalMeshlets,
        a.skins.size(), a.materials.size(), a.images.size(), a.animations.size(),
        static_cast<unsigned long long>(a.contentHashXxh3),
        rejNonUniform ? "true" : "false",
        rejMissingPos ? "true" : "false",
        rejLines ? "true" : "false",
        rejDraco ? "true" : "false",
        rejJointOob ? "true" : "false",
        errorMatrixOk ? "true" : "false",
        bareGlbOk ? "true" : "false",
        bareGltfOk ? "true" : "false",
        (bareGlbOk && bareGltfOk) ? "true" : "false"
    );
    for (size_t i = 0; i < sampleResults.size(); ++i) {
        const auto& s = sampleResults[i];
        if (i) std::printf(",");
        std::printf(
            "{\"name\":\"%s\",\"ok\":%s,\"meshes\":%u,\"prims\":%u,\"verts\":%u,\"tris\":%u,"
            "\"meshlets\":%u,\"nodes\":%u,\"skins\":%u,\"materials\":%u,\"images\":%u,"
            "\"decoded_pngs\":%u,\"anims\":%u,\"hash_xxh3\":\"0x%016llx\"}",
            s.name.c_str(), s.ok ? "true" : "false", s.meshes, s.prims, s.verts, s.tris,
            s.meshlets, s.nodes, s.skins, s.mats, s.imgs, s.decodedPngs, s.anims,
            static_cast<unsigned long long>(s.hash)
        );
    }
    std::printf("],\"ok\":%s}\n", allOk ? "true" : "false");
    return allOk ? 0 : 1;
}
