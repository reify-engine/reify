// tests/gfx/ae_purity_lane4a_test.cpp
// Reify Purity Remediation — Lane 4A Verification Suite:
//   - Metal custom-shader ClusterGridGpu (128 stride, cid > 0) & T1LocalShadowTableGpu (views[] offset)
//   - Physical metallic 1.0 zero diffuse ambient (Vulkan & Metal)
//   - Neutral albedo-derived non-green backlit SSS (Vulkan & Metal)
//   - Multi-directional lights (light_type == 0, >= 2 directional lights)
//   - Full 32-bit outObjectId (instance_id = 0x01000000u = 2^24 is non-sky and reads back verbatim)
//   - Metal orthographic projection, SurfProgram256, ShadeMode, clearcoat, RECEIVE_SHADOW opt-out, UI bool return
//   - Vulkan T1 AlphaBlend / WeightedOit + FXAA / TAA + atmosphere.exposure + RHI non-crashing error returns
//   - GLTF importer: unitScale != 1.0 skinned GLB (S * G * IBM), TEXCOORD_1 / texCoord, corrupt PNG rejection,
//     RGB PNG tRNS transparency preservation, invalid accessor rejection.

#include "ae/abi_v3.h"
#include "ae/geo/gltf_importer.hpp"
#include "ae/gfx/t1_types.hpp"

#if defined(__APPLE__)
#include "ae/gfx/t1_metal.hpp"
#else
#include "ae/gfx/t1_renderer.hpp"
#include "ae/gfx/t1_rhi.hpp"
#endif

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

namespace {

using namespace ae::gfx;

constexpr uint32_t kW = 320u;
constexpr uint32_t kH = 240u;

int g_failures = 0;

void check_cond(bool cond, const char* expr, const std::string& detail = {}) {
    if (!cond) {
        ++g_failures;
        std::fprintf(stderr, "[FAIL] %s%s%s\n", expr, detail.empty() ? "" : " :: ", detail.c_str());
    }
}

#define AE_CHECK(cond, msg) check_cond((cond), #cond, (msg))

struct SimpleMesh {
    std::vector<ReifyVertex> verts;
    std::vector<uint32_t>    indices;
};

SimpleMesh make_box_mesh(float hx, float hy, float hz) {
    SimpleMesh m;
    struct Face {
        float n[3];
        float t[3];
        float v[4][3];
    };
    const Face faces[6] = {
        {{ 0,  1,  0}, { 1, 0,  0}, {{-hx,  hy,  hz}, { hx,  hy,  hz}, { hx,  hy, -hz}, {-hx,  hy, -hz}}},
        {{ 0, -1,  0}, { 1, 0,  0}, {{-hx, -hy, -hz}, { hx, -hy, -hz}, { hx, -hy,  hz}, {-hx, -hy,  hz}}},
        {{ 0,  0,  1}, { 1, 0,  0}, {{-hx, -hy,  hz}, { hx, -hy,  hz}, { hx,  hy,  hz}, {-hx,  hy,  hz}}},
        {{ 0,  0, -1}, {-1, 0,  0}, {{ hx, -hy, -hz}, {-hx, -hy, -hz}, {-hx,  hy, -hz}, { hx,  hy, -hz}}},
        {{ 1,  0,  0}, { 0, 0, -1}, {{ hx, -hy,  hz}, { hx, -hy, -hz}, { hx,  hy, -hz}, { hx,  hy,  hz}}},
        {{-1,  0,  0}, { 0, 0,  1}, {{-hx, -hy, -hz}, {-hx, -hy,  hz}, {-hx,  hy,  hz}, {-hx,  hy, -hz}}},
    };
    const float uvs[4][2] = {{0.0f, 0.0f}, {1.0f, 0.0f}, {1.0f, 1.0f}, {0.0f, 1.0f}};
    for (int f = 0; f < 6; ++f) {
        const uint32_t base = static_cast<uint32_t>(m.verts.size());
        for (int i = 0; i < 4; ++i) {
            ReifyVertex rv{};
            rv.pos[0] = faces[f].v[i][0];
            rv.pos[1] = faces[f].v[i][1];
            rv.pos[2] = faces[f].v[i][2];
            rv.u      = uvs[i][0];
            rv.norm[0] = faces[f].n[0];
            rv.norm[1] = faces[f].n[1];
            rv.norm[2] = faces[f].n[2];
            rv.v       = uvs[i][1];
            rv.tangent[0] = faces[f].t[0];
            rv.tangent[1] = faces[f].t[1];
            rv.tangent[2] = faces[f].t[2];
            rv.tangent[3] = 1.0f;
            rv.rough_scale = 1.0f;
            rv.metal_scale = 1.0f;
            rv.ao          = 1.0f;
            m.verts.push_back(rv);
        }
        m.indices.push_back(base + 0u);
        m.indices.push_back(base + 1u);
        m.indices.push_back(base + 2u);
        m.indices.push_back(base + 0u);
        m.indices.push_back(base + 2u);
        m.indices.push_back(base + 3u);
    }
    return m;
}

void make_translation_mat(float tx, float ty, float tz, float out[16]) {
    std::memset(out, 0, sizeof(float) * 16u);
    out[0] = 1.0f; out[5] = 1.0f; out[10] = 1.0f; out[15] = 1.0f;
    out[12] = tx; out[13] = ty; out[14] = tz;
}

AeFrameInstance3DV3 make_inst(uint32_t obj_id, uint32_t mesh_id, uint32_t mat_id,
                              float tx, float ty, float tz,
                              uint32_t flags = T1_INST_FLAG_CAST_SHADOW | T1_INST_FLAG_RECEIVE_SHADOW) {
    AeFrameInstance3DV3 inst{};
    inst.instance_id      = obj_id;
    inst.mesh_id          = mesh_id;
    inst.material_id      = mat_id;
    inst.skin_pose_offset = T1_INVALID_INDEX;
    inst.flags            = flags;
    make_translation_mat(tx, ty, tz, inst.transform);
    make_translation_mat(tx, ty, tz, inst.prev_transform);
    return inst;
}

AeFrameCameraV3 make_cam(float px, float py, float pz, float tx, float ty, float tz, float fov = 45.0f) {
    AeFrameCameraV3 cam{};
    cam.position[0] = px; cam.position[1] = py; cam.position[2] = pz;
    cam.target[0]   = tx; cam.target[1]   = ty; cam.target[2]   = tz;
    cam.up[0]       = 0.0f; cam.up[1]     = 1.0f; cam.up[2]     = 0.0f;
    cam.fov_y_deg   = fov;
    cam.z_near      = 0.1f;
    cam.z_far       = 100.0f;
    cam.width       = kW;
    cam.height      = kH;
    cam.aspect      = 0.0f;
    cam.exposure    = 0.0f;
    return cam;
}

uint32_t f32_bits(float v) {
    uint32_t u = 0u;
    std::memcpy(&u, &v, sizeof(u));
    return u;
}

uint32_t pack_unorm4x8(uint8_t r, uint8_t g, uint8_t b, uint8_t a) {
    return static_cast<uint32_t>(r) |
           (static_cast<uint32_t>(g) << 8u) |
           (static_cast<uint32_t>(b) << 16u) |
           (static_cast<uint32_t>(a) << 24u);
}

AeSurfProgram256 make_red_sss_surf_program(uint8_t r, uint8_t g, uint8_t b, uint8_t sss_u8) {
    AeSurfProgram256 prog{};
    // header: nInst=2, bumpDefault=0, triSharp=4.0, coordScale=1.0
    prog.header[0] = 2u;
    prog.header[1] = 0u;
    prog.header[2] = f32_bits(4.0f);
    prog.header[3] = f32_bits(1.0f);
    // inst[0]: AE_SURF_OP_PBR_LAYER_BASE (11), dst=0, im8=0 (metallic=0), w1=(r,g,b,rough=160)
    prog.inst[0] = 11u;
    prog.inst[1] = pack_unorm4x8(r, g, b, 160u);
    // inst[1]: AE_SURF_OP_PBR_OP_COAT_SSS (15), dst=0, aux=1 (sub=1 -> sss + sheen), im8=0, w1=(0,0,0,sss_u8)
    prog.inst[2] = 15u | (1u << 20u);
    prog.inst[3] = pack_unorm4x8(0u, 0u, 0u, sss_u8);
    return prog;
}

// =========================================================================
// Minimal GLB & PNG Builder Helpers for GLTF Importer Purity Tests
// =========================================================================
void append_u32_le(std::vector<uint8_t>& out, uint32_t v) {
    out.push_back(static_cast<uint8_t>(v & 0xFFu));
    out.push_back(static_cast<uint8_t>((v >> 8u) & 0xFFu));
    out.push_back(static_cast<uint8_t>((v >> 16u) & 0xFFu));
    out.push_back(static_cast<uint8_t>((v >> 24u) & 0xFFu));
}

void append_u32_be(std::vector<uint8_t>& out, uint32_t v) {
    out.push_back(static_cast<uint8_t>((v >> 24u) & 0xFFu));
    out.push_back(static_cast<uint8_t>((v >> 16u) & 0xFFu));
    out.push_back(static_cast<uint8_t>((v >> 8u) & 0xFFu));
    out.push_back(static_cast<uint8_t>(v & 0xFFu));
}

uint32_t crc32_ieee(const uint8_t* data, size_t len) {
    uint32_t crc = 0xFFFFFFFFu;
    for (size_t i = 0; i < len; ++i) {
        crc ^= data[i];
        for (int b = 0; b < 8; ++b) {
            crc = (crc >> 1u) ^ ((crc & 1u) ? 0xEDB88320u : 0u);
        }
    }
    return crc ^ 0xFFFFFFFFu;
}

void append_png_chunk(std::vector<uint8_t>& out, const char type[4], const std::vector<uint8_t>& payload) {
    append_u32_be(out, static_cast<uint32_t>(payload.size()));
    const size_t type_start = out.size();
    out.insert(out.end(), type, type + 4);
    out.insert(out.end(), payload.begin(), payload.end());
    const uint32_t crc = crc32_ieee(out.data() + type_start, out.size() - type_start);
    append_u32_be(out, crc);
}

// Build a valid 2x1 8-bit RGB PNG with a tRNS chunk marking (255,0,255) transparent and (10,20,30) opaque.
// Uses an uncompressed zlib stored block (RFC 1950 + RFC 1951 BTYPE=00) so zero external zlib calls are needed.
std::vector<uint8_t> make_rgb_trns_png() {
    std::vector<uint8_t> png = {0x89u, 'P', 'N', 'G', 0x0Du, 0x0Au, 0x1Au, 0x0Au};
    // IHDR: 2x1, 8-bit, colorType=2 (RGB)
    std::vector<uint8_t> ihdr;
    append_u32_be(ihdr, 2u);
    append_u32_be(ihdr, 1u);
    ihdr.push_back(8u); // bit depth
    ihdr.push_back(2u); // RGB
    ihdr.push_back(0u); // compression
    ihdr.push_back(0u); // filter
    ihdr.push_back(0u); // interlace
    append_png_chunk(png, "IHDR", ihdr);

    // tRNS for RGB: 3 x 16-bit big-endian (R=255, G=0, B=255)
    std::vector<uint8_t> trns = {0x00u, 0xFFu, 0x00u, 0x00u, 0x00u, 0xFFu};
    append_png_chunk(png, "tRNS", trns);

    // Raw scanline: filter=0, px0=(255,0,255), px1=(10,20,30) -> 7 bytes
    const uint8_t raw[7] = {0u, 255u, 0u, 255u, 10u, 20u, 30u};
    uint32_t s1 = 1u, s2 = 0u;
    for (uint8_t b : raw) {
        s1 = (s1 + b) % 65521u;
        s2 = (s2 + s1) % 65521u;
    }
    const uint32_t adler = (s2 << 16u) | s1;
    std::vector<uint8_t> idat = {
        0x78u, 0x01u,             // zlib header (deflate, 32K, no preset dict, FCHECK)
        0x01u,                    // BFINAL=1, BTYPE=00 (stored)
        0x07u, 0x00u,             // LEN = 7
        0xF8u, 0xFFu,             // NLEN = ~7
    };
    idat.insert(idat.end(), raw, raw + 7);
    append_u32_be(idat, adler);
    append_png_chunk(png, "IDAT", idat);

    append_png_chunk(png, "IEND", {});
    return png;
}

std::vector<uint8_t> build_glb(const std::string& json_str, const std::vector<uint8_t>& bin_data) {
    std::string j = json_str;
    while ((j.size() & 3u) != 0u) j.push_back(' ');
    std::vector<uint8_t> b = bin_data;
    while ((b.size() & 3u) != 0u) b.push_back(0u);

    const uint32_t total_len = 12u + 8u + static_cast<uint32_t>(j.size()) +
                               (b.empty() ? 0u : (8u + static_cast<uint32_t>(b.size())));
    std::vector<uint8_t> glb;
    glb.reserve(total_len);
    append_u32_le(glb, 0x46546C67u); // "glTF"
    append_u32_le(glb, 2u);
    append_u32_le(glb, total_len);
    append_u32_le(glb, static_cast<uint32_t>(j.size()));
    append_u32_le(glb, 0x4E4F534Au); // "JSON"
    glb.insert(glb.end(), j.begin(), j.end());
    if (!b.empty()) {
        append_u32_le(glb, static_cast<uint32_t>(b.size()));
        append_u32_le(glb, 0x004E4942u); // "BIN\0"
        glb.insert(glb.end(), b.begin(), b.end());
    }
    return glb;
}

// =========================================================================
// Gate 1: GLTF Importer Purity Tests (B1-23, B1-26 UV1, B2-08)
// =========================================================================
void run_gltf_purity_tests() {
    std::printf("=== Lane 4A Gate 1: GLTF Importer Purity (B1-23, B1-26 UV1, B2-08) ===\n");

    // 1A: Skinned GLB with unitScale = 2.0f + TEXCOORD_1 + material texCoord + valid RGB tRNS PNG
    {
        std::vector<uint8_t> bin;
        auto push_bytes = [&](const void* ptr, size_t n) -> size_t {
            while ((bin.size() & 3u) != 0u) bin.push_back(0u);
            const size_t off = bin.size();
            const auto* p = static_cast<const uint8_t*>(ptr);
            bin.insert(bin.end(), p, p + n);
            return off;
        };

        // 3 vertices (1 triangle), bound 100% to joint 1 (located at (0, 1, 0) in bind pose)
        const float pos[9] = {0.5f, 1.0f, 0.0f,  1.0f, 1.0f, 0.0f,  0.5f, 1.5f, 0.0f};
        const float nrm[9] = {0.0f, 0.0f, 1.0f,  0.0f, 0.0f, 1.0f,  0.0f, 0.0f, 1.0f};
        const float uv0[6] = {0.0f, 0.0f,  1.0f, 0.0f,  0.0f, 1.0f};
        const float uv1[6] = {0.25f, 0.75f,  0.50f, 0.75f,  0.25f, 0.50f};
        const uint16_t jnt[12] = {1,0,0,0,  1,0,0,0,  1,0,0,0};
        const float wgt[12] = {1,0,0,0,  1,0,0,0,  1,0,0,0};
        const uint16_t idx[3] = {0, 1, 2};

        // 2 InverseBindMatrices: joint 0 = I, joint 1 = translate(0, -1, 0)
        ae::geo::Mat4 ibms[2] = {ae::geo::Mat4::identity(), ae::geo::Mat4::identity()};
        ibms[1].m[13] = -1.0f;

        const std::vector<uint8_t> png_trns = make_rgb_trns_png();

        const size_t off_pos = push_bytes(pos, sizeof(pos));
        const size_t off_nrm = push_bytes(nrm, sizeof(nrm));
        const size_t off_uv0 = push_bytes(uv0, sizeof(uv0));
        const size_t off_uv1 = push_bytes(uv1, sizeof(uv1));
        const size_t off_jnt = push_bytes(jnt, sizeof(jnt));
        const size_t off_wgt = push_bytes(wgt, sizeof(wgt));
        const size_t off_idx = push_bytes(idx, sizeof(idx));
        const size_t off_ibm = push_bytes(ibms, sizeof(ibms));
        const size_t off_png = push_bytes(png_trns.data(), png_trns.size());

        std::string json = "{";
        json += "\"asset\":{\"version\":\"2.0\"},";
        json += "\"scene\":0,\"scenes\":[{\"nodes\":[0,1]}],";
        json += "\"nodes\":[";
        json += "{\"name\":\"SkinnedMesh\",\"mesh\":0,\"skin\":0},";
        json += "{\"name\":\"RootJoint\",\"children\":[2]},";
        json += "{\"name\":\"ChildJoint\",\"translation\":[0.0,1.0,0.0]}";
        json += "],";
        json += "\"skins\":[{\"joints\":[1,2],\"inverseBindMatrices\":7}],";
        json += "\"images\":[{\"bufferView\":8,\"mimeType\":\"image/png\"}],";
        json += "\"textures\":[{\"source\":0}],";
        json += "\"materials\":[{\"name\":\"MatUV1\",\"pbrMetallicRoughness\":{\"baseColorTexture\":{\"index\":0,\"texCoord\":1}}}],";
        json += "\"meshes\":[{\"primitives\":[{\"attributes\":{\"POSITION\":0,\"NORMAL\":1,\"TEXCOORD_0\":2,\"TEXCOORD_1\":3,\"JOINTS_0\":4,\"WEIGHTS_0\":5},\"indices\":6,\"material\":0}]}],";
        json += "\"buffers\":[{\"byteLength\":" + std::to_string(bin.size()) + "}],";
        json += "\"bufferViews\":[";
        json += "{\"buffer\":0,\"byteOffset\":" + std::to_string(off_pos) + ",\"byteLength\":" + std::to_string(sizeof(pos)) + "},";
        json += "{\"buffer\":0,\"byteOffset\":" + std::to_string(off_nrm) + ",\"byteLength\":" + std::to_string(sizeof(nrm)) + "},";
        json += "{\"buffer\":0,\"byteOffset\":" + std::to_string(off_uv0) + ",\"byteLength\":" + std::to_string(sizeof(uv0)) + "},";
        json += "{\"buffer\":0,\"byteOffset\":" + std::to_string(off_uv1) + ",\"byteLength\":" + std::to_string(sizeof(uv1)) + "},";
        json += "{\"buffer\":0,\"byteOffset\":" + std::to_string(off_jnt) + ",\"byteLength\":" + std::to_string(sizeof(jnt)) + "},";
        json += "{\"buffer\":0,\"byteOffset\":" + std::to_string(off_wgt) + ",\"byteLength\":" + std::to_string(sizeof(wgt)) + "},";
        json += "{\"buffer\":0,\"byteOffset\":" + std::to_string(off_idx) + ",\"byteLength\":" + std::to_string(sizeof(idx)) + "},";
        json += "{\"buffer\":0,\"byteOffset\":" + std::to_string(off_ibm) + ",\"byteLength\":" + std::to_string(sizeof(ibms)) + "},";
        json += "{\"buffer\":0,\"byteOffset\":" + std::to_string(off_png) + ",\"byteLength\":" + std::to_string(png_trns.size()) + "}";
        json += "],";
        json += "\"accessors\":[";
        json += "{\"bufferView\":0,\"componentType\":5126,\"count\":3,\"type\":\"VEC3\"},";
        json += "{\"bufferView\":1,\"componentType\":5126,\"count\":3,\"type\":\"VEC3\"},";
        json += "{\"bufferView\":2,\"componentType\":5126,\"count\":3,\"type\":\"VEC2\"},";
        json += "{\"bufferView\":3,\"componentType\":5126,\"count\":3,\"type\":\"VEC2\"},";
        json += "{\"bufferView\":4,\"componentType\":5123,\"count\":3,\"type\":\"VEC4\"},";
        json += "{\"bufferView\":5,\"componentType\":5126,\"count\":3,\"type\":\"VEC4\"},";
        json += "{\"bufferView\":6,\"componentType\":5123,\"count\":3,\"type\":\"SCALAR\"},";
        json += "{\"bufferView\":7,\"componentType\":5126,\"count\":2,\"type\":\"MAT4\"}";
        json += "]}";

        const auto glb = build_glb(json, bin);
        ae::geo::GltfImportOptions opt{};
        opt.unitScale = 2.0f;
        opt.optimizeWithMeshopt = false; // keep vertex order deterministic for direct uv1 assertion
        const auto asset = ae::geo::importGlbMemory(glb.data(), glb.size(), "skinned_scale2.glb", opt);
        AE_CHECK(asset.ok, "unitScale=2.0 skinned GLB import must succeed");
        if (asset.ok) {
            AE_CHECK(asset.meshes.size() == 1u && asset.meshes[0].primitives.size() == 1u, "expected 1 primitive");
            const auto& prim = asset.meshes[0].primitives[0];
            AE_CHECK(prim.uv1.size() == 3u, "TEXCOORD_1 must be parsed into prim.uv1");
            if (prim.uv1.size() == 3u) {
                AE_CHECK(std::fabs(prim.uv1[0].x - 0.25f) < 1e-5f && std::fabs(prim.uv1[0].y - 0.75f) < 1e-5f,
                         "TEXCOORD_1 values must match");
            }
            AE_CHECK(asset.materialTexCoords.size() == 1u && asset.materialTexCoords[0].baseColorTexCoord == 1u,
                     "materialTexCoords[0].baseColorTexCoord must be 1");

            // Check RGB tRNS PNG transparency preservation (B2-08)
            AE_CHECK(asset.images.size() == 1u && asset.images[0].decoded && asset.images[0].mipChainRgba8.size() >= 8u,
                     "RGB tRNS PNG must decode cleanly");
            if (asset.images.size() == 1u && asset.images[0].mipChainRgba8.size() >= 8u) {
                const auto& px = asset.images[0].mipChainRgba8;
                AE_CHECK(px[3] == 0u, "pixel 0 matching tRNS RGB key must have alpha == 0");
                AE_CHECK(px[4] == 10u && px[5] == 20u && px[6] == 30u && px[7] == 255u,
                         "pixel 1 not matching tRNS key must stay opaque (10,20,30,255)");
            }

            // Check B1-23: unitScale=2.0f skinned transform math (G_scaled * IBM_bind -> S * G * IBM)
            // Bind-pose vertex (0.5, 1.0, 0.0) under joint 1 at (0, 2, 0) must land at (1.0, 2.0, 0.0)
            // (and under 90 deg Z rotation around joint 1, must pivot at (0, 2, 0) -> (0.0, 3.0, 0.0)!)
            AE_CHECK(asset.skins.size() == 1u && asset.skins[0].inverseBindMatrices.size() == 2u, "expected 2 IBMs");
            if (asset.skins.size() == 1u && asset.skins[0].inverseBindMatrices.size() == 2u) {
                const int j1_node = asset.skins[0].jointNodeIndices[1];
                const ae::geo::Mat4& G1_bind = asset.nodes[static_cast<size_t>(j1_node)].worldMatrix;
                const ae::geo::Mat4& IBM1    = asset.skins[0].inverseBindMatrices[1];
                const ae::geo::Mat4 M_bind   = G1_bind * IBM1;
                const ae::geo::Vec3 p_bind   = M_bind.transformPoint(prim.positions[0]);
                AE_CHECK(std::fabs(p_bind.x - 1.0f) < 1e-4f &&
                         std::fabs(p_bind.y - 2.0f) < 1e-4f &&
                         std::fabs(p_bind.z - 0.0f) < 1e-4f,
                         "B1-23 bind-pose skinned vertex must scale cleanly by unitScale=2.0 to (1,2,0)");

                // Rotate joint 1 by +90 deg around Z: (0.5, 1.0, 0.0) is +0.5 along +X from joint 1 -> +1.0 along +Y above (0,2,0) = (0, 3, 0)
                const float c90 = 0.0f, s90 = 1.0f;
                const ae::geo::Quat q90 = ae::geo::Quat::fromAxisAngle({0.0f, 0.0f, 1.0f}, 1.57079632679f);
                const ae::geo::Mat4 root_world = asset.nodes[static_cast<size_t>(asset.skins[0].jointNodeIndices[0])].worldMatrix;
                const ae::geo::Mat4 j1_local_posed = ae::geo::Mat4::fromTRS({0.0f, 1.0f, 0.0f}, q90, {1.0f, 1.0f, 1.0f});
                const ae::geo::Mat4 M_posed = (root_world * j1_local_posed) * IBM1;
                const ae::geo::Vec3 p_posed = M_posed.transformPoint(prim.positions[0]);
                (void)c90; (void)s90;
                AE_CHECK(std::fabs(p_posed.x - 0.0f) < 1e-3f &&
                         std::fabs(p_posed.y - 3.0f) < 1e-3f &&
                         std::fabs(p_posed.z - 0.0f) < 1e-3f,
                         "B1-23 posed skinned vertex must pivot around scaled joint (0,2,0) -> (0,3,0)");
            }
        }
    }

    // 1B: Corrupt PNG must fail cleanly (ok == false, error recorded)
    {
        std::vector<uint8_t> bin = {0x89u, 'P', 'N', 'G', 0x0Du, 0x0Au, 0x1Au, 0x0Au, 0xDEu, 0xADu, 0xBEu, 0xEFu};
        const std::string json =
            "{\"asset\":{\"version\":\"2.0\"},"
            "\"buffers\":[{\"byteLength\":12}],"
            "\"bufferViews\":[{\"buffer\":0,\"byteOffset\":0,\"byteLength\":12}],"
            "\"images\":[{\"bufferView\":0,\"mimeType\":\"image/png\"}]}";
        const auto glb = build_glb(json, bin);
        ae::geo::GltfImportOptions opt{};
        opt.decodeImagesAndBuildMips = true;
        const auto asset = ae::geo::importGlbMemory(glb.data(), glb.size(), "corrupt_png.glb", opt);
        AE_CHECK(!asset.ok && !asset.errors.empty(), "B2-08 corrupt PNG must fail with ok == false and error");
    }

    // 1C: Invalid attribute accessor index must fail cleanly (ok == false, error recorded)
    {
        const float pos[9] = {0,0,0, 1,0,0, 0,1,0};
        std::vector<uint8_t> bin(reinterpret_cast<const uint8_t*>(pos),
                                 reinterpret_cast<const uint8_t*>(pos) + sizeof(pos));
        const std::string json =
            "{\"asset\":{\"version\":\"2.0\"},"
            "\"buffers\":[{\"byteLength\":36}],"
            "\"bufferViews\":[{\"buffer\":0,\"byteOffset\":0,\"byteLength\":36}],"
            "\"accessors\":[{\"bufferView\":0,\"componentType\":5126,\"count\":3,\"type\":\"VEC3\"}],"
            "\"meshes\":[{\"primitives\":[{\"attributes\":{\"POSITION\":0,\"NORMAL\":999}}]}]}";
        const auto glb = build_glb(json, bin);
        const auto asset = ae::geo::importGlbMemory(glb.data(), glb.size(), "bad_accessor.glb");
        AE_CHECK(!asset.ok && !asset.errors.empty(), "B2-08 invalid attribute accessor must fail with ok == false");
    }
}

#if defined(__APPLE__)

// =========================================================================
// Gate 2 (macOS Apple Silicon Metal): Lane 4A Metal Remediation Tests
// =========================================================================
void run_metal_purity_tests() {
    std::printf("=== Lane 4A Gate 2: Apple Silicon Metal Purity Tests ===\n");
    T1MetalRenderer r;
    T1MetalConfig cfg{};
    cfg.width  = kW;
    cfg.height = kH;
    std::string err;
    AE_CHECK(r.init(cfg, err), "T1MetalRenderer::init failed: " + err);
    if (g_failures > 0) return;

    const SimpleMesh box = make_box_mesh(0.5f, 0.5f, 0.5f);
    const SimpleMesh wall = make_box_mesh(3.0f, 3.0f, 0.2f);
    const uint32_t box_mesh  = r.register_static_mesh(box.verts.data(), static_cast<uint32_t>(box.verts.size()),
                                                      box.indices.data(), static_cast<uint32_t>(box.indices.size()), &err);
    const uint32_t wall_mesh = r.register_static_mesh(wall.verts.data(), static_cast<uint32_t>(wall.verts.size()),
                                                      wall.indices.data(), static_cast<uint32_t>(wall.indices.size()), &err);
    AE_CHECK(box_mesh != T1_INVALID_INDEX && wall_mesh != T1_INVALID_INDEX, "mesh registration failed");

    // Helper: sample RGBA8 & objectId at (x, y)
    auto sample_rgb = [](const T1ReadbackData& rb, uint32_t x, uint32_t y) -> std::array<uint8_t, 3> {
        const size_t idx = (static_cast<size_t>(y) * rb.width + x) * 4u;
        return {rb.rgba8[idx + 0u], rb.rgba8[idx + 1u], rb.rgba8[idx + 2u]};
    };

    // --- M1 (B1-01): Metal custom shader ClusterGridGpu 128-stride parity (cid > 0) ---
    {
        T1CustomMaterialShaderDesc desc{};
        desc.mode  = T1CustomMaterialMode::CustomBsdf;
        desc.label = "lane4a_cluster_stride128";
        desc.msl_source = R"MSL(
static inline T1CustomSurface eval_custom_surface(
    T1CustomVertexIn vin, constant T1FrameUbo& ubo,
    constant T1CustomUserParams& params, texture2d<float> tex, sampler s
) {
    T1CustomSurface o;
    o.albedo = float3(1.0f, 1.0f, 1.0f);
    o.normal = vin.world_normal;
    o.roughness = 0.5f;
    o.metallic = 0.0f;
    return o;
}
static inline float3 eval_custom_bsdf(
    T1CustomVertexIn vin, T1CustomSurface surf, T1LightSample light,
    float3 V, constant T1FrameUbo& ubo, constant T1CustomUserParams& params
) {
    float ndl = max(dot(surf.normal, light.L), 0.0f);
    return surf.albedo * light.radiance * ndl * light.shadow_vis;
}
)MSL";
        AE_CHECK(r.set_custom_material_shader(1u, desc, &err), "M1 custom shader compile failed: " + err);

        T1PbrMaterial mat{};
        mat.custom_shader_slot = 1u;
        const uint32_t mat_id = r.register_material(mat, &err);

        T1MetalFrameRecorder rec;
        rec.reset(kW, kH);
        rec.set_csm_enabled(false);
        rec.set_sscs_enabled(false);
        T1SceneAtmosphere atm{};
        atm.ambient_intensity = 0.0f;
        atm.sky_horizon[0] = atm.sky_horizon[1] = atm.sky_horizon[2] = 0.0f;
        atm.sky_zenith[0]  = atm.sky_zenith[1]  = atm.sky_zenith[2]  = 0.0f;
        rec.set_atmosphere(atm);

        const auto tbl = rec.make_v3_table();
        const AeFrameCameraV3 cam = make_cam(0.0f, 0.0f, 6.0f, 0.0f, 0.0f, 0.0f);
        tbl.set_camera(&rec, &cam);
        // Place box at center (cid > 0 since cz > 0, cx = 8, cy = 4) and a bright green point light right in front
        const auto inst = make_inst(101u, box_mesh, mat_id, 0.0f, 0.0f, 0.0f);
        tbl.push_instance_3d(&rec, &inst);

        AeFrameLightV3 pt{};
        pt.light_type  = 1u; // Point
        pt.position[0] = 0.0f; pt.position[1] = 0.0f; pt.position[2] = 1.6f;
        pt.color[0]    = 0.0f; pt.color[1]    = 1.0f; pt.color[2]    = 0.0f;
        pt.intensity   = 12.0f;
        pt.range       = 6.0f;
        rec.push_light(pt, false);

        T1FrameStats st{};
        T1ReadbackData rb{};
        AE_CHECK(r.render_frame(rec, true, st, &rb), "M1 render_frame failed");
        const auto rgb = sample_rgb(rb, kW / 2u, kH / 2u);
        AE_CHECK(rgb[1] > 120u && rgb[0] < 20u && rgb[2] < 20u,
                 "B1-01 custom shader must read clustered point light at 128-stride (got G=" + std::to_string(rgb[1]) + ")");
        r.clear_custom_material_shader(1u);
    }

    // --- M2 (B1-02): Metal custom fullscreen T1LocalShadowTableGpu views[] offset parity ---
    {
        T1CustomFullscreenPassDesc fdesc{};
        fdesc.stage                = T1CustomFullscreenStage::PostTonemapBeforeUi;
        fdesc.use_extended_context = true;
        fdesc.label                = "lane4a_ls_table_offset";
        fdesc.msl_source = R"MSL(
static inline float4 eval_custom_fullscreen_ex(
    T1FullscreenContext ctx, constant T1FrameUbo& ubo, constant T1CustomUserParams& params
) {
    float r_ok = (ctx.local_shadow_view_count >= 1u) ? 1.0f : 0.0f;
    float g_ok = (ctx.local_shadow_view_count >= 1u && ctx.local_shadow_views[0].atlas_uv_rect.z > 0.05f) ? 1.0f : 0.0f;
    float b_ok = (ctx.local_shadow_view_count >= 1u && ctx.local_shadow_views[0].depth_params.y > 1.0f) ? 1.0f : 0.0f;
    return float4(r_ok, g_ok, b_ok, 1.0f);
}
)MSL";
        AE_CHECK(r.set_custom_fullscreen_pass(fdesc, &err), "M2 custom fullscreen compile failed: " + err);

        T1MetalFrameRecorder rec;
        rec.reset(kW, kH);
        const auto tbl = rec.make_v3_table();
        const AeFrameCameraV3 cam = make_cam(0.0f, 0.0f, 6.0f, 0.0f, 0.0f, 0.0f);
        tbl.set_camera(&rec, &cam);
        AeFrameLightV3 sp{};
        sp.light_type   = 2u; // Spot
        sp.position[0]  = 0.0f; sp.position[1] = 2.0f; sp.position[2] = 2.0f;
        sp.direction[0] = 0.0f; sp.direction[1] = -0.707f; sp.direction[2] = -0.707f;
        sp.color[0] = sp.color[1] = sp.color[2] = 1.0f;
        sp.intensity = 10.0f;
        sp.range     = 12.0f;
        sp.cos_inner = 0.9f;
        sp.cos_outer = 0.7f;
        rec.push_light(sp, true);

        T1FrameStats st{};
        T1ReadbackData rb{};
        AE_CHECK(r.render_frame(rec, true, st, &rb), "M2 render_frame failed");
        const auto rgb = sample_rgb(rb, kW / 2u, kH / 2u);
        AE_CHECK(rgb[0] > 200u && rgb[1] > 200u && rgb[2] > 200u,
                 "B1-02 custom fullscreen must read views[0] at exact 64-light offset (got " +
                 std::to_string(rgb[0]) + "," + std::to_string(rgb[1]) + "," + std::to_string(rgb[2]) + ")");
        r.clear_custom_fullscreen_pass();
    }

    // --- M3 (B3-01): Metallic 1.0 zero diffuse ambient ---
    {
        T1PbrMaterial mat{};
        mat.base_color_factor[0] = mat.base_color_factor[1] = mat.base_color_factor[2] = 1.0f;
        mat.pbr_factors[0] = 1.0f;
        mat.pbr_factors[1] = 0.8f;
        const uint32_t mat_id = r.register_material(mat, &err);

        T1MetalFrameRecorder rec;
        rec.reset(kW, kH);
        rec.set_csm_enabled(false);
        rec.set_sscs_enabled(false);
        T1SceneAtmosphere atm{};
        atm.sky_horizon[0] = atm.sky_horizon[1] = atm.sky_horizon[2] = 0.0f;
        atm.sky_zenith[0]  = atm.sky_zenith[1]  = atm.sky_zenith[2]  = 0.0f;
        atm.ambient_ground[0] = atm.ambient_ground[1] = atm.ambient_ground[2] = 1.0f;
        atm.ambient_sky[0]    = atm.ambient_sky[1]    = atm.ambient_sky[2]    = 1.0f;
        atm.ambient_intensity = 1.0f;
        rec.set_atmosphere(atm);

        const auto tbl = rec.make_v3_table();
        const AeFrameCameraV3 cam = make_cam(0.0f, 0.0f, 4.0f, 0.0f, 0.0f, 0.0f);
        tbl.set_camera(&rec, &cam);
        const auto inst = make_inst(201u, box_mesh, mat_id, 0.0f, 0.0f, 0.0f);
        tbl.push_instance_3d(&rec, &inst);

        T1FrameStats st{};
        T1ReadbackData rb{};
        AE_CHECK(r.render_frame(rec, true, st, &rb), "M3 render_frame failed");
        const auto rgb = sample_rgb(rb, kW / 2u, kH / 2u);
        AE_CHECK(rgb[0] <= 2u && rgb[1] <= 2u && rgb[2] <= 2u,
                 "B3-01 metallic=1.0 must have zero diffuse ambient (got " +
                 std::to_string(rgb[0]) + "," + std::to_string(rgb[1]) + "," + std::to_string(rgb[2]) + ")");
    }

    // --- M4 (B1-12 + B3-02): Metal SurfProgram256 + Neutral non-green backlit SSS ---
    {
        T1PbrMaterial mat{};
        mat.base_color_factor[0] = mat.base_color_factor[1] = mat.base_color_factor[2] = 0.05f;
        const uint32_t mat_id = r.register_material(mat, &err);
        const AeSurfProgram256 prog = make_red_sss_surf_program(255u, 25u, 25u, 230u);
        r.set_material_surf_program(mat_id, prog, true);

        T1MetalFrameRecorder rec;
        rec.reset(kW, kH);
        rec.set_csm_enabled(false);
        rec.set_sscs_enabled(false);
        T1SceneAtmosphere atm{};
        atm.ambient_intensity = 0.0f;
        atm.sky_horizon[0] = atm.sky_horizon[1] = atm.sky_horizon[2] = 0.0f;
        atm.sky_zenith[0]  = atm.sky_zenith[1]  = atm.sky_zenith[2]  = 0.0f;
        rec.set_atmosphere(atm);

        const auto tbl = rec.make_v3_table();
        const AeFrameCameraV3 cam = make_cam(0.0f, 0.0f, 4.0f, 0.0f, 0.0f, 0.0f);
        tbl.set_camera(&rec, &cam);
        // Box front face has normal +Z; directional light travels along +Z (so L = -dir = -Z -> backlit NoL = -1!)
        const auto inst = make_inst(301u, box_mesh, mat_id, 0.0f, 0.0f, 0.0f, T1_INST_FLAG_CAST_SHADOW);
        tbl.push_instance_3d(&rec, &inst);

        AeFrameLightV3 sun{};
        sun.light_type   = 0u;
        sun.direction[0] = 0.0f; sun.direction[1] = 0.0f; sun.direction[2] = 1.0f;
        sun.color[0] = sun.color[1] = sun.color[2] = 1.0f;
        sun.intensity = 4.0f;
        rec.push_light(sun, false);

        T1FrameStats st{};
        T1ReadbackData rb{};
        AE_CHECK(r.render_frame(rec, true, st, &rb), "M4 render_frame failed");
        const auto rgb = sample_rgb(rb, kW / 2u, kH / 2u);
        AE_CHECK(rgb[0] > 40u && rgb[0] > rgb[1] * 2u,
                 "B1-12/B3-02 SurfProgram256 red backlit SSS must be red, not green (got " +
                 std::to_string(rgb[0]) + "," + std::to_string(rgb[1]) + "," + std::to_string(rgb[2]) + ")");
    }

    // --- M5 (B1-10): Multi-directional lights ---
    {
        T1PbrMaterial mat{};
        mat.base_color_factor[0] = mat.base_color_factor[1] = mat.base_color_factor[2] = 1.0f;
        mat.pbr_factors[1] = 0.8f;
        const uint32_t mat_id = r.register_material(mat, &err);

        T1MetalFrameRecorder rec;
        rec.reset(kW, kH);
        rec.set_csm_enabled(false);
        rec.set_sscs_enabled(false);
        T1SceneAtmosphere atm{};
        atm.ambient_intensity = 0.0f;
        rec.set_atmosphere(atm);

        const auto tbl = rec.make_v3_table();
        const AeFrameCameraV3 cam = make_cam(0.0f, 0.0f, 4.0f, 0.0f, 0.0f, 0.0f);
        tbl.set_camera(&rec, &cam);
        const auto inst = make_inst(401u, box_mesh, mat_id, 0.0f, 0.0f, 0.0f);
        tbl.push_instance_3d(&rec, &inst);

        // Dir light 0: red from behind (zero contribution to front face)
        AeFrameLightV3 dir0{};
        dir0.light_type = 0u; dir0.direction[2] = 1.0f;
        dir0.color[0] = 1.0f; dir0.intensity = 2.0f;
        rec.push_light(dir0, false);

        // Dir light 1: bright blue from front (must NOT be dropped!)
        AeFrameLightV3 dir1{};
        dir1.light_type = 0u; dir1.direction[2] = -1.0f;
        dir1.color[2] = 1.0f; dir1.intensity = 3.0f;
        rec.push_light(dir1, false);

        T1FrameStats st{};
        T1ReadbackData rb{};
        AE_CHECK(r.render_frame(rec, true, st, &rb), "M5 render_frame failed");
        const auto rgb = sample_rgb(rb, kW / 2u, kH / 2u);
        AE_CHECK(rgb[2] > 120u && rgb[0] < 10u,
                 "B1-10 second directional light must illuminate scene (got B=" + std::to_string(rgb[2]) + ")");
    }

    // --- M6 (B2-01): Full 32-bit outObjectId (instance_id = 0x01000000u = 2^24 is non-sky) ---
    {
        T1PbrMaterial mat{};
        mat.base_color_factor[0] = 1.0f; mat.base_color_factor[1] = 0.0f; mat.base_color_factor[2] = 0.0f;
        mat.emissive_alpha[0]    = 2.0f;
        const uint32_t mat_id = r.register_material(mat, &err);

        T1MetalFrameRecorder rec;
        rec.reset(kW, kH);
        rec.set_csm_enabled(false);
        rec.set_sscs_enabled(false);
        T1SceneAtmosphere atm{};
        atm.sky_horizon[2] = 1.0f; atm.sky_zenith[2] = 1.0f; // blue sky
        rec.set_atmosphere(atm);

        const auto tbl = rec.make_v3_table();
        const AeFrameCameraV3 cam = make_cam(0.0f, 0.0f, 4.0f, 0.0f, 0.0f, 0.0f);
        tbl.set_camera(&rec, &cam);
        constexpr uint32_t kBigId = 0x01000000u; // 2^24 — previously truncated to 0 (sky)!
        const auto inst = make_inst(kBigId, box_mesh, mat_id, 0.0f, 0.0f, 0.0f);
        tbl.push_instance_3d(&rec, &inst);

        T1FrameStats st{};
        T1ReadbackData rb{};
        AE_CHECK(r.render_frame(rec, true, st, &rb), "M6 render_frame failed");
        const auto rgb = sample_rgb(rb, kW / 2u, kH / 2u);
        const uint32_t oid = rb.object_id[static_cast<size_t>(kH / 2u) * kW + (kW / 2u)];
        AE_CHECK(oid == kBigId, "B2-01 object_id must read back verbatim as 0x01000000u (got " + std::to_string(oid) + ")");
        AE_CHECK(rgb[0] > 150u && rgb[2] < 30u, "B2-01 instance_id=2^24 must render as red object, not blue sky");
    }

    // --- M7 (B4-01 + B1-03 + B1-06): Metal Ortho, ShadeMode, Clearcoat, RECEIVE_SHADOW opt-out, UI bool return ---
    {
        // Orthographic projection: two identical boxes at z=-2 and z=-10 must have identical vertical pixel span
        T1PbrMaterial mat{};
        mat.base_color_factor[0] = mat.base_color_factor[1] = mat.base_color_factor[2] = 0.8f;
        const uint32_t mat_id = r.register_material(mat, &err);

        T1MetalFrameRecorder rec;
        rec.reset(kW, kH);
        rec.set_csm_enabled(false);
        rec.set_sscs_enabled(false);
        rec.set_ortho(true, 2.0f);
        rec.set_shade_mode(T1_SHADE_MODE_SILHOUETTE);

        const auto tbl = rec.make_v3_table();
        const AeFrameCameraV3 cam = make_cam(0.0f, 0.0f, 5.0f, 0.0f, 0.0f, 0.0f);
        tbl.set_camera(&rec, &cam);
        const auto inst_near = make_inst(701u, box_mesh, mat_id, -1.2f, 0.0f, -2.0f);
        const auto inst_far  = make_inst(702u, box_mesh, mat_id,  1.2f, 0.0f, -10.0f);
        tbl.push_instance_3d(&rec, &inst_near);
        tbl.push_instance_3d(&rec, &inst_far);

        T1FrameStats st{};
        T1ReadbackData rb{};
        AE_CHECK(r.render_frame(rec, true, st, &rb), "M7 ortho render_frame failed");
        uint32_t h_near = 0u, h_far = 0u;
        for (uint32_t y = 0u; y < kH; ++y) {
            if (rb.object_id[static_cast<size_t>(y) * kW + (kW / 4u)] == 701u) ++h_near;
            if (rb.object_id[static_cast<size_t>(y) * kW + (3u * kW / 4u)] == 702u) ++h_far;
        }
        AE_CHECK(h_near > 30u && std::abs(static_cast<int>(h_near) - static_cast<int>(h_far)) <= 1,
                 "B4-01 ortho boxes at z=-2 and z=-10 must have equal screen height (near=" +
                 std::to_string(h_near) + ", far=" + std::to_string(h_far) + ")");
        // Also check T1_SHADE_MODE_MASK: sky at (0,0) is black, object at (kW/4, kH/2) is white
        const auto mask_sky = sample_rgb(rb, 2u, 2u);
        const auto mask_obj = sample_rgb(rb, kW / 4u, kH / 2u);
        AE_CHECK(mask_sky[0] == 0u && mask_obj[0] == 255u, "B4-01 T1_SHADE_MODE_MASK parity");

        // Clearcoat check (B1-03): clearcoat=1.0 produces brighter specular highlight than clearcoat=0.0
        T1PbrMaterial mat_nocc{};
        mat_nocc.base_color_factor[0] = mat_nocc.base_color_factor[1] = mat_nocc.base_color_factor[2] = 0.02f;
        mat_nocc.pbr_factors[1] = 0.95f; mat_nocc.clearcoat = 0.0f;
        T1PbrMaterial mat_cc = mat_nocc;
        mat_cc.clearcoat = 1.0f;
        const uint32_t id_nocc = r.register_material(mat_nocc, &err);
        const uint32_t id_cc   = r.register_material(mat_cc, &err);

        auto render_with_mat = [&](uint32_t mid) -> uint8_t {
            T1MetalFrameRecorder r2;
            r2.reset(kW, kH);
            r2.set_csm_enabled(false);
            r2.set_sscs_enabled(false);
            T1SceneAtmosphere atm{};
            atm.ambient_intensity = 0.0f;
            r2.set_atmosphere(atm);
            const auto t2 = r2.make_v3_table();
            const AeFrameCameraV3 c2 = make_cam(0.0f, 0.0f, 4.0f, 0.0f, 0.0f, 0.0f);
            t2.set_camera(&r2, &c2);
            const auto ins = make_inst(710u, box_mesh, mid, 0.0f, 0.0f, 0.0f);
            t2.push_instance_3d(&r2, &ins);
            AeFrameLightV3 sun{};
            sun.light_type = 0u; sun.direction[2] = -1.0f; // head-on specular (H == N)
            sun.color[0] = sun.color[1] = sun.color[2] = 1.0f;
            sun.intensity = 6.0f;
            r2.push_light(sun, false);
            T1FrameStats st2{};
            T1ReadbackData rb2{};
            AE_CHECK(r.render_frame(r2, true, st2, &rb2), "M7 clearcoat render_frame failed");
            return sample_rgb(rb2, kW / 2u, kH / 2u)[0];
        };
        const uint8_t l_nocc = render_with_mat(id_nocc);
        const uint8_t l_cc   = render_with_mat(id_cc);
        AE_CHECK(l_cc > l_nocc + 30u,
                 "B1-03 Metal clearcoat=1.0 must add specular lobe (nocc=" +
                 std::to_string(l_nocc) + ", cc=" + std::to_string(l_cc) + ")");

        // RECEIVE_SHADOW opt-out check (B1-06): wall behind occluder with flags=CAST_SHADOW (no RECEIVE_SHADOW) stays unshadowed
        {
            T1MetalFrameRecorder r3;
            r3.reset(kW, kH);
            r3.set_csm_enabled(true);
            r3.set_sscs_enabled(false);
            const auto t3 = r3.make_v3_table();
            const AeFrameCameraV3 c3 = make_cam(0.0f, 1.5f, 5.0f, 0.0f, 0.0f, 0.0f);
            t3.set_camera(&r3, &c3);
            const auto occ  = make_inst(801u, box_mesh,  mat_id, 0.0f, 0.0f, 1.2f, T1_INST_FLAG_CAST_SHADOW);
            const auto recv = make_inst(802u, wall_mesh, mat_id, 0.0f, 0.0f, -1.0f, T1_INST_FLAG_CAST_SHADOW); // no RECEIVE_SHADOW!
            t3.push_instance_3d(&r3, &occ);
            t3.push_instance_3d(&r3, &recv);
            AeFrameLightV3 sun{};
            sun.light_type = 0u; sun.direction[2] = -1.0f;
            sun.color[0] = sun.color[1] = sun.color[2] = 1.0f;
            sun.intensity = 3.0f;
            r3.push_light(sun, true);
            T1FrameStats st3{};
            T1ReadbackData rb3{};
            AE_CHECK(r.render_frame(r3, true, st3, &rb3), "M7 receive_shadow render_frame failed");
            // Pick a wall pixel directly in the shadow zone
            float sm_wall = -1.0f;
            for (uint32_t y = kH / 2u - 30u; y < kH / 2u + 30u; ++y) {
                for (uint32_t x = kW / 2u - 30u; x < kW / 2u + 30u; ++x) {
                    if (rb3.object_id[static_cast<size_t>(y) * kW + x] == 802u) {
                        sm_wall = rb3.shadow_mask[static_cast<size_t>(y) * kW + x];
                        break;
                    }
                }
                if (sm_wall >= 0.0f) break;
            }
            AE_CHECK(sm_wall >= 0.99f, "B1-06 receiver without RECEIVE_SHADOW must have shadow_mask == 1.0 (got " + std::to_string(sm_wall) + ")");
        }

        // UI upload bool return check (B4-01)
        const uint8_t px4[4] = {255u, 0u, 0u, 255u};
        AE_CHECK(!r.upload_ui_texture_rgba8(999u, px4, 1u, 1u, "bad_slot"), "upload_ui_texture_rgba8 invalid slot must return false");
        AE_CHECK(r.upload_ui_texture_rgba8(0u, px4, 1u, 1u, "ok_slot"), "upload_ui_texture_rgba8 valid slot must return true");
    }

    r.shutdown();
}

#else

// =========================================================================
// Gate 2 (Linux Vulkan): Lane 4A Vulkan & RHI Remediation Tests
// =========================================================================
void run_vulkan_purity_tests() {
    std::printf("=== Lane 4A Gate 2: Linux Vulkan Purity Tests ===\n");
    T1VulkanDevice dev;
    T1DeviceConfig dcfg{};
    std::string err;
    AE_CHECK(dev.init(dcfg, err), "T1VulkanDevice::init failed: " + err);
    if (g_failures > 0) return;

    T1Renderer r;
    T1RendererConfig cfg{};
    cfg.width  = kW;
    cfg.height = kH;
    AE_CHECK(r.init(dev, cfg, err), "T1Renderer::init failed: " + err);
    if (g_failures > 0) { dev.shutdown(); return; }

    const SimpleMesh box = make_box_mesh(0.5f, 0.5f, 0.5f);
    const uint32_t box_mesh = r.register_static_mesh(box.verts.data(), static_cast<uint32_t>(box.verts.size()),
                                                     box.indices.data(), static_cast<uint32_t>(box.indices.size()), &err);
    AE_CHECK(box_mesh != T1_INVALID_INDEX, "mesh registration failed");

    auto sample_rgb = [](const T1ReadbackData& rb, uint32_t x, uint32_t y) -> std::array<uint8_t, 3> {
        const size_t idx = (static_cast<size_t>(y) * rb.width + x) * 4u;
        return {rb.rgba8[idx + 0u], rb.rgba8[idx + 1u], rb.rgba8[idx + 2u]};
    };

    // --- V1 (B3-01): Metallic 1.0 zero diffuse ambient ---
    {
        T1PbrMaterial mat{};
        mat.base_color_factor[0] = mat.base_color_factor[1] = mat.base_color_factor[2] = 1.0f;
        mat.pbr_factors[0] = 1.0f;
        mat.pbr_factors[1] = 0.8f;
        const uint32_t mat_id = r.register_material(mat, &err);

        T1FrameRecorder rec;
        rec.reset(kW, kH);
        rec.set_csm_enabled(false);
        rec.set_sscs_enabled(false);
        T1SceneAtmosphere atm{};
        atm.sky_horizon[0] = atm.sky_horizon[1] = atm.sky_horizon[2] = 0.0f;
        atm.sky_zenith[0]  = atm.sky_zenith[1]  = atm.sky_zenith[2]  = 0.0f;
        atm.ambient_ground[0] = atm.ambient_ground[1] = atm.ambient_ground[2] = 1.0f;
        atm.ambient_sky[0]    = atm.ambient_sky[1]    = atm.ambient_sky[2]    = 1.0f;
        atm.ambient_intensity = 1.0f;
        rec.set_atmosphere(atm);

        const auto tbl = rec.make_v3_table();
        const AeFrameCameraV3 cam = make_cam(0.0f, 0.0f, 4.0f, 0.0f, 0.0f, 0.0f);
        tbl.set_camera(&rec, &cam);
        const auto inst = make_inst(201u, box_mesh, mat_id, 0.0f, 0.0f, 0.0f);
        tbl.push_instance_3d(&rec, &inst);

        T1FrameStats st{};
        T1ReadbackData rb{};
        AE_CHECK(r.render_frame(rec, true, false, st, &rb), "V1 render_frame failed");
        const auto rgb = sample_rgb(rb, kW / 2u, kH / 2u);
        AE_CHECK(rgb[0] <= 2u && rgb[1] <= 2u && rgb[2] <= 2u,
                 "B3-01 Vulkan metallic=1.0 must have zero diffuse ambient (got " +
                 std::to_string(rgb[0]) + "," + std::to_string(rgb[1]) + "," + std::to_string(rgb[2]) + ")");
    }

    // --- V2 (B3-02): Neutral non-green backlit SSS ---
    {
        T1PbrMaterial mat{};
        mat.base_color_factor[0] = mat.base_color_factor[1] = mat.base_color_factor[2] = 0.05f;
        const uint32_t mat_id = r.register_material(mat, &err);
        const AeSurfProgram256 prog = make_red_sss_surf_program(255u, 25u, 25u, 230u);
        r.set_material_surf_program(mat_id, prog, true);

        T1FrameRecorder rec;
        rec.reset(kW, kH);
        rec.set_csm_enabled(false);
        rec.set_sscs_enabled(false);
        T1SceneAtmosphere atm{};
        atm.ambient_intensity = 0.0f;
        atm.sky_horizon[0] = atm.sky_horizon[1] = atm.sky_horizon[2] = 0.0f;
        atm.sky_zenith[0]  = atm.sky_zenith[1]  = atm.sky_zenith[2]  = 0.0f;
        rec.set_atmosphere(atm);

        const auto tbl = rec.make_v3_table();
        const AeFrameCameraV3 cam = make_cam(0.0f, 0.0f, 4.0f, 0.0f, 0.0f, 0.0f);
        tbl.set_camera(&rec, &cam);
        const auto inst = make_inst(301u, box_mesh, mat_id, 0.0f, 0.0f, 0.0f, T1_INST_FLAG_CAST_SHADOW);
        tbl.push_instance_3d(&rec, &inst);

        AeFrameLightV3 sun{};
        sun.light_type   = 0u;
        sun.direction[0] = 0.0f; sun.direction[1] = 0.0f; sun.direction[2] = 1.0f;
        sun.color[0] = sun.color[1] = sun.color[2] = 1.0f;
        sun.intensity = 4.0f;
        rec.push_light(sun, false);

        T1FrameStats st{};
        T1ReadbackData rb{};
        AE_CHECK(r.render_frame(rec, true, false, st, &rb), "V2 render_frame failed");
        const auto rgb = sample_rgb(rb, kW / 2u, kH / 2u);
        AE_CHECK(rgb[0] > 40u && rgb[0] > rgb[1] * 2u,
                 "B3-02 Vulkan backlit SSS must be neutral red, not green (got " +
                 std::to_string(rgb[0]) + "," + std::to_string(rgb[1]) + "," + std::to_string(rgb[2]) + ")");
    }

    // --- V3 (B1-10): Multi-directional lights ---
    {
        T1PbrMaterial mat{};
        mat.base_color_factor[0] = mat.base_color_factor[1] = mat.base_color_factor[2] = 1.0f;
        mat.pbr_factors[1] = 0.8f;
        const uint32_t mat_id = r.register_material(mat, &err);

        T1FrameRecorder rec;
        rec.reset(kW, kH);
        rec.set_csm_enabled(false);
        rec.set_sscs_enabled(false);
        T1SceneAtmosphere atm{};
        atm.ambient_intensity = 0.0f;
        rec.set_atmosphere(atm);

        const auto tbl = rec.make_v3_table();
        const AeFrameCameraV3 cam = make_cam(0.0f, 0.0f, 4.0f, 0.0f, 0.0f, 0.0f);
        tbl.set_camera(&rec, &cam);
        const auto inst = make_inst(401u, box_mesh, mat_id, 0.0f, 0.0f, 0.0f);
        tbl.push_instance_3d(&rec, &inst);

        AeFrameLightV3 dir0{};
        dir0.light_type = 0u; dir0.direction[2] = 1.0f;
        dir0.color[0] = 1.0f; dir0.intensity = 2.0f;
        rec.push_light(dir0, false);

        AeFrameLightV3 dir1{};
        dir1.light_type = 0u; dir1.direction[2] = -1.0f;
        dir1.color[2] = 1.0f; dir1.intensity = 3.0f;
        rec.push_light(dir1, false);

        T1FrameStats st{};
        T1ReadbackData rb{};
        AE_CHECK(r.render_frame(rec, true, false, st, &rb), "V3 render_frame failed");
        const auto rgb = sample_rgb(rb, kW / 2u, kH / 2u);
        AE_CHECK(rgb[2] > 120u && rgb[0] < 10u,
                 "B1-10 Vulkan second directional light must illuminate scene (got B=" + std::to_string(rgb[2]) + ")");
    }

    // --- V4 (B2-01): Full 32-bit outObjectId (instance_id = 0x01000000u = 2^24) ---
    {
        T1PbrMaterial mat{};
        mat.base_color_factor[0] = 1.0f; mat.base_color_factor[1] = 0.0f; mat.base_color_factor[2] = 0.0f;
        mat.emissive_alpha[0]    = 2.0f;
        const uint32_t mat_id = r.register_material(mat, &err);

        T1FrameRecorder rec;
        rec.reset(kW, kH);
        rec.set_csm_enabled(false);
        rec.set_sscs_enabled(false);
        T1SceneAtmosphere atm{};
        atm.sky_horizon[2] = 1.0f; atm.sky_zenith[2] = 1.0f;
        rec.set_atmosphere(atm);

        const auto tbl = rec.make_v3_table();
        const AeFrameCameraV3 cam = make_cam(0.0f, 0.0f, 4.0f, 0.0f, 0.0f, 0.0f);
        tbl.set_camera(&rec, &cam);
        constexpr uint32_t kBigId = 0x01000000u;
        const auto inst = make_inst(kBigId, box_mesh, mat_id, 0.0f, 0.0f, 0.0f);
        tbl.push_instance_3d(&rec, &inst);

        T1FrameStats st{};
        T1ReadbackData rb{};
        AE_CHECK(r.render_frame(rec, true, false, st, &rb), "V4 render_frame failed");
        const auto rgb = sample_rgb(rb, kW / 2u, kH / 2u);
        const uint32_t oid = rb.object_id[static_cast<size_t>(kH / 2u) * kW + (kW / 2u)];
        AE_CHECK(oid == kBigId, "B2-01 Vulkan object_id must read back verbatim as 0x01000000u (got " + std::to_string(oid) + ")");
        AE_CHECK(rgb[0] > 150u && rgb[2] < 30u, "B2-01 Vulkan instance_id=2^24 must render as red object, not blue sky");
    }

    // --- V5 (B1-04): Vulkan T1 AlphaBlend + WeightedOit + FXAA + TAA ---
    {
        T1PbrMaterial mat_bg{};
        mat_bg.base_color_factor[0] = 0.0f; mat_bg.base_color_factor[1] = 0.0f; mat_bg.base_color_factor[2] = 1.0f;
        mat_bg.emissive_alpha[2]    = 1.5f;
        const uint32_t id_bg = r.register_material(mat_bg, &err);

        T1PbrMaterial mat_ab{};
        mat_ab.base_color_factor[0] = 1.0f; mat_ab.base_color_factor[1] = 0.0f; mat_ab.base_color_factor[2] = 0.0f;
        mat_ab.base_color_factor[3] = 0.5f;
        mat_ab.emissive_alpha[0]    = 1.5f;
        mat_ab.blend_mode           = T1BlendMode::AlphaBlend;
        const uint32_t id_ab = r.register_material(mat_ab, &err);

        T1PbrMaterial mat_oit = mat_ab;
        mat_oit.blend_mode = T1BlendMode::WeightedOit;
        const uint32_t id_oit = r.register_material(mat_oit, &err);

        for (T1BlendMode bm : {T1BlendMode::AlphaBlend, T1BlendMode::WeightedOit}) {
            T1FrameRecorder rec;
            rec.reset(kW, kH);
            rec.set_csm_enabled(false);
            rec.set_sscs_enabled(false);
            const auto tbl = rec.make_v3_table();
            const AeFrameCameraV3 cam = make_cam(0.0f, 0.0f, 4.0f, 0.0f, 0.0f, 0.0f);
            tbl.set_camera(&rec, &cam);
            const auto bg = make_inst(501u, box_mesh, id_bg, 0.0f, 0.0f, -1.0f);
            const auto fg = make_inst(502u, box_mesh, (bm == T1BlendMode::AlphaBlend) ? id_ab : id_oit, 0.0f, 0.0f, 0.5f);
            tbl.push_instance_3d(&rec, &bg);
            tbl.push_instance_3d(&rec, &fg);

            AE_CHECK(r.set_aa_mode(T1AaMode::Fxaa), "V5 set_aa_mode(Fxaa) failed");
            T1FrameStats st{};
            T1ReadbackData rb{};
            AE_CHECK(r.render_frame(rec, true, false, st, &rb), "V5 translucent+FXAA render_frame failed");
            const auto rgb = sample_rgb(rb, kW / 2u, kH / 2u);
            AE_CHECK(rgb[0] > 50u && rgb[2] > 50u && st.nan_inf_count == 0u,
                     "B1-04 translucent box over blue opaque box must blend R & B (got " +
                     std::to_string(rgb[0]) + "," + std::to_string(rgb[1]) + "," + std::to_string(rgb[2]) + ")");

            AE_CHECK(r.set_aa_mode(T1AaMode::Taa), "V5 set_aa_mode(Taa) failed");
            AE_CHECK(r.render_frame(rec, true, false, st, &rb), "V5 TAA frame 1 failed");
            AE_CHECK(r.render_frame(rec, true, false, st, &rb), "V5 TAA frame 2 failed");
            AE_CHECK(st.nan_inf_count == 0u, "B1-04 TAA 0 NaN");
        }
        AE_CHECK(r.set_aa_mode(T1AaMode::None), "V5 set_aa_mode(None) failed");
    }

    // --- V6 (B2-02): RHI non-crashing error returns (zero std::exit) ---
    {
        const VkShaderModule bad_mod = dev.load_spv_file("/nonexistent/purity_lane4a_missing.spv");
        AE_CHECK(bad_mod == VK_NULL_HANDLE, "B2-02 missing SPV must return VK_NULL_HANDLE without std::exit");
        AE_CHECK(!dev.last_error().empty(), "B2-02 missing SPV must populate last_error()");

        BufferHandle buf{};
        AE_CHECK(!dev.upload_buffer_async(buf, nullptr, 0u), "B2-02 upload_buffer_async(nullptr, 0) must return false");
    }

    r.shutdown();
    dev.shutdown();
}

#endif

} // namespace

int main() {
    run_gltf_purity_tests();
#if defined(__APPLE__)
    run_metal_purity_tests();
#else
    run_vulkan_purity_tests();
#endif
    if (g_failures > 0) {
        std::fprintf(stderr, "ae_purity_lane4a_test FAILED with %d failure(s).\n", g_failures);
        return 1;
    }
    std::printf("ae_purity_lane4a_test PASSED (0 failures).\n");
    return 0;
}
