// tests/gfx/ae_v012_skin8_morph_vkcustom_test.cpp
// Reify 8-bone skinning, morph targets & Vulkan custom shader verification suite:
//   Gate A: 8-Bone Vertex Skinning (register_skinned_mesh_8 + antipodal hemisphere alignment +
//           4-bone truncation comparison + 0 NaN + 2-run 0-bit determinism on Metal & Vulkan)
//           + binary GLB import of JOINTS_1 / WEIGHTS_1 via ae::geo::importGltfFile.
//   Gate B: Deterministic Morph Targets / Blendshapes (3 targets with delta_pos + delta_normal ->
//           changing morph_weights from {0,0,0} to {0.85, 0.55, 0.40} deterministically changes
//           BOTH shaded surface pixels/normals AND the cast local PCSS shadow silhouette on the
//           floor behind it on Metal & Vulkan) + binary GLB import of primitive targets + weights.
//   Gate C (Linux Vulkan T1 & T2): Custom GLSL Material Shader Slots (SurfacePbr / UnlitColor /
//           CustomBsdf consuming light.shadow_vis & light.thickness_m) + Extended Full-Screen
//           Post-Process Pass (eval_custom_fullscreen_ex sampling local_shadow_atlas, PostTonemapBeforeUi
//           and PreTonemapHdr) + unmodified crisp 2D UI overlay on top + fail-closed out_error on
//           invalid GLSL with 0 Vulkan validation errors.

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
#include <filesystem>
#include <fstream>
#include <string>
#include <vector>

namespace {

using namespace ae::gfx;

constexpr uint32_t kW = 512u;
constexpr uint32_t kH = 320u;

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
                              uint32_t skin_pose_offset = T1_INVALID_INDEX,
                              bool cast_shadow = true) {
    AeFrameInstance3DV3 inst{};
    inst.instance_id      = obj_id;
    inst.mesh_id          = mesh_id;
    inst.material_id      = mat_id;
    inst.skin_pose_offset = skin_pose_offset;
    inst.flags            = T1_INST_FLAG_RECEIVE_SHADOW | (cast_shadow ? T1_INST_FLAG_CAST_SHADOW : 0u);
    make_translation_mat(tx, ty, tz, inst.transform);
    make_translation_mat(tx, ty, tz, inst.prev_transform);
    return inst;
}

AeFrameCameraV3 make_camera(float px, float py, float pz, float tx, float ty, float tz, float fov = 42.0f) {
    AeFrameCameraV3 cam{};
    cam.position[0] = px; cam.position[1] = py; cam.position[2] = pz;
    cam.target[0]   = tx; cam.target[1]   = ty; cam.target[2]   = tz;
    cam.up[0]       = 0.0f; cam.up[1] = 1.0f; cam.up[2] = 0.0f;
    cam.fov_y_deg   = fov;
    cam.z_near      = 0.05f;
    cam.z_far       = 60.0f;
    cam.width       = kW;
    cam.height      = kH;
    cam.aspect      = static_cast<float>(kW) / static_cast<float>(kH);
    cam.exposure    = 1.0f;
    return cam;
}

T1DualQuat make_dq(float axis_x, float axis_y, float axis_z, float angle_rad,
                   float tx, float ty, float tz, float sign_flip = 1.0f) {
    const float al = std::sqrt(axis_x * axis_x + axis_y * axis_y + axis_z * axis_z);
    const float nx = (al > 1e-6f) ? (axis_x / al) : 0.0f;
    const float ny = (al > 1e-6f) ? (axis_y / al) : 1.0f;
    const float nz = (al > 1e-6f) ? (axis_z / al) : 0.0f;
    const float hs = std::sin(0.5f * angle_rad);
    const float hc = std::cos(0.5f * angle_rad);
    const float rx = nx * hs * sign_flip;
    const float ry = ny * hs * sign_flip;
    const float rz = nz * hs * sign_flip;
    const float rw = hc * sign_flip;
    // dual = 0.5 * (t_quat * r)
    const float dx = 0.5f * ( tx * rw + ty * rz - tz * ry);
    const float dy = 0.5f * (-tx * rz + ty * rw + tz * rx);
    const float dz = 0.5f * ( tx * ry - ty * rx + tz * rw);
    const float dw = 0.5f * (-tx * rx - ty * ry - tz * rz);
    T1DualQuat dq{};
    dq.real[0] = rx; dq.real[1] = ry; dq.real[2] = rz; dq.real[3] = rw;
    dq.dual[0] = dx; dq.dual[1] = dy; dq.dual[2] = dz; dq.dual[3] = dw;
    return dq;
}

struct RoiRgb {
    double r = 0.0;
    double g = 0.0;
    double b = 0.0;
    double luma = 0.0;
};

[[maybe_unused]] RoiRgb sample_roi(const std::vector<uint8_t>& rgba, uint32_t w, uint32_t h,
                  uint32_t cx, uint32_t cy, uint32_t half_r = 4u) {
    const uint32_t x0 = (cx > half_r) ? (cx - half_r) : 0u;
    const uint32_t y0 = (cy > half_r) ? (cy - half_r) : 0u;
    const uint32_t x1 = std::min(w - 1u, cx + half_r);
    const uint32_t y1 = std::min(h - 1u, cy + half_r);
    double sr = 0.0, sg = 0.0, sb = 0.0, cnt = 0.0;
    for (uint32_t y = y0; y <= y1; ++y) {
        for (uint32_t x = x0; x <= x1; ++x) {
            const size_t idx = (static_cast<size_t>(y) * w + x) * 4u;
            sr += rgba[idx + 0u];
            sg += rgba[idx + 1u];
            sb += rgba[idx + 2u];
            cnt += 1.0;
        }
    }
    RoiRgb out{};
    if (cnt > 0.0) {
        out.r = sr / cnt;
        out.g = sg / cnt;
        out.b = sb / cnt;
        out.luma = 0.2126 * out.r + 0.7152 * out.g + 0.0722 * out.b;
    }
    return out;
}

double frame_mae(const std::vector<uint8_t>& a, const std::vector<uint8_t>& b) {
    if (a.size() != b.size() || a.empty()) return -1.0;
    double sum = 0.0;
    const size_t px_n = a.size() / 4u;
    for (size_t i = 0; i < px_n; ++i) {
        sum += std::fabs(static_cast<double>(a[i * 4 + 0]) - static_cast<double>(b[i * 4 + 0]));
        sum += std::fabs(static_cast<double>(a[i * 4 + 1]) - static_cast<double>(b[i * 4 + 1]));
        sum += std::fabs(static_cast<double>(a[i * 4 + 2]) - static_cast<double>(b[i * 4 + 2]));
    }
    return sum / (static_cast<double>(px_n) * 3.0);
}

// Build a subdivided skinned quad in the XY plane facing +Z with customizable 8-bone weights.
struct Skin8MeshData {
    std::vector<T1SkinBindVertex8> verts;
    std::vector<uint32_t>          indices;
};

Skin8MeshData make_skinned8_panel(float hx, float hy, uint32_t nx, uint32_t ny, bool use_all_8_bones) {
    Skin8MeshData out;
    out.verts.reserve((nx + 1u) * (ny + 1u));
    for (uint32_t j = 0u; j <= ny; ++j) {
        const float tv = static_cast<float>(j) / static_cast<float>(ny);
        const float py = -hy + 2.0f * hy * tv;
        for (uint32_t i = 0u; i <= nx; ++i) {
            const float tu = static_cast<float>(i) / static_cast<float>(nx);
            const float px = -hx + 2.0f * hx * tu;
            T1SkinBindVertex8 v{};
            v.pos_u[0] = px; v.pos_u[1] = py; v.pos_u[2] = 0.0f; v.pos_u[3] = tu;
            v.norm_v[0] = 0.0f; v.norm_v[1] = 0.0f; v.norm_v[2] = 1.0f; v.norm_v[3] = tv;
            v.tangent[0] = 1.0f; v.tangent[1] = 0.0f; v.tangent[2] = 0.0f; v.tangent[3] = 1.0f;
            v.joints[0] = 0u; v.joints[1] = 1u; v.joints[2] = 2u; v.joints[3] = 3u;
            v.joints_hi[0] = 4u; v.joints_hi[1] = 5u; v.joints_hi[2] = 6u; v.joints_hi[3] = 7u;
            if (use_all_8_bones) {
                v.weights[0] = 0.14f; v.weights[1] = 0.12f; v.weights[2] = 0.10f; v.weights[3] = 0.09f;
                v.weights_hi[0] = 0.16f; v.weights_hi[1] = 0.15f; v.weights_hi[2] = 0.13f; v.weights_hi[3] = 0.11f;
            } else {
                // 4-bone truncation control (renormalized w0..w3, w4..w7 == 0)
                const float s4 = 0.14f + 0.12f + 0.10f + 0.09f;
                v.weights[0] = 0.14f / s4; v.weights[1] = 0.12f / s4;
                v.weights[2] = 0.10f / s4; v.weights[3] = 0.09f / s4;
                v.weights_hi[0] = 0.0f; v.weights_hi[1] = 0.0f;
                v.weights_hi[2] = 0.0f; v.weights_hi[3] = 0.0f;
            }
            v.rough_scale = 1.0f;
            v.metal_scale = 1.0f;
            v.ao          = 1.0f;
            out.verts.push_back(v);
        }
    }
    for (uint32_t j = 0u; j < ny; ++j) {
        for (uint32_t i = 0u; i < nx; ++i) {
            const uint32_t r0 = j * (nx + 1u) + i;
            const uint32_t r1 = (j + 1u) * (nx + 1u) + i;
            out.indices.push_back(r0);
            out.indices.push_back(r0 + 1u);
            out.indices.push_back(r1 + 1u);
            out.indices.push_back(r0);
            out.indices.push_back(r1 + 1u);
            out.indices.push_back(r1);
        }
    }
    return out;
}

// =========================================================================
// Synthetic Binary GLB Writer & Importer Verification (JOINTS_1/WEIGHTS_1 + Morph Targets)
// =========================================================================
void append_u32_le(std::vector<uint8_t>& buf, uint32_t v) {
    buf.push_back(static_cast<uint8_t>(v & 0xFFu));
    buf.push_back(static_cast<uint8_t>((v >> 8u) & 0xFFu));
    buf.push_back(static_cast<uint8_t>((v >> 16u) & 0xFFu));
    buf.push_back(static_cast<uint8_t>((v >> 24u) & 0xFFu));
}

template <typename T>
size_t append_bin_aligned(std::vector<uint8_t>& bin, const T* data, size_t count) {
    while ((bin.size() & 3u) != 0u) bin.push_back(0u);
    const size_t off = bin.size();
    const size_t bytes = count * sizeof(T);
    bin.resize(off + bytes);
    std::memcpy(bin.data() + off, data, bytes);
    return off;
}

bool test_glb_skin8_and_morph_import() {
    std::vector<uint8_t> bin;

    const float positions[12] = {
        -0.5f, -0.5f, 0.0f,
         0.5f, -0.5f, 0.0f,
         0.5f,  0.5f, 0.0f,
        -0.5f,  0.5f, 0.0f,
    };
    const float normals[12] = {
        0.0f, 0.0f, 1.0f,
        0.0f, 0.0f, 1.0f,
        0.0f, 0.0f, 1.0f,
        0.0f, 0.0f, 1.0f,
    };
    const uint16_t joints0[16] = {
        0, 1, 2, 3,
        0, 1, 2, 3,
        0, 1, 2, 3,
        0, 1, 2, 3,
    };
    const float weights0[16] = {
        0.20f, 0.16f, 0.14f, 0.12f,
        0.20f, 0.16f, 0.14f, 0.12f,
        0.20f, 0.16f, 0.14f, 0.12f,
        0.20f, 0.16f, 0.14f, 0.12f,
    };
    const uint16_t joints1[16] = {
        4, 5, 6, 7,
        4, 5, 6, 7,
        4, 5, 6, 7,
        4, 5, 6, 7,
    };
    const float weights1[16] = {
        0.11f, 0.10f, 0.09f, 0.08f,
        0.11f, 0.10f, 0.09f, 0.08f,
        0.11f, 0.10f, 0.09f, 0.08f,
        0.11f, 0.10f, 0.09f, 0.08f,
    };
    const uint16_t indices[6] = {0, 1, 2, 0, 2, 3};

    // 3 morph targets (POSITION + NORMAL deltas)
    const float t0_pos[12] = {0.0f, 0.0f, 0.0f, 0.60f, 0.0f, 0.0f, 0.60f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    const float t0_nrm[12] = {0.0f, 0.0f, 0.0f, 0.25f, 0.0f, 0.0f, 0.25f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    const float t1_pos[12] = {0.0f, 0.0f, 0.15f, 0.0f, 0.0f, 0.15f, 0.0f, 0.0f, 0.15f, 0.0f, 0.0f, 0.15f};
    const float t1_nrm[12] = {0.0f, 0.5f, 0.0f, 0.0f, 0.5f, 0.0f, 0.0f, 0.5f, 0.0f, 0.0f, 0.5f, 0.0f};
    const float t2_pos[12] = {0.0f, 0.20f, 0.0f, 0.0f, 0.20f, 0.0f, 0.0f, 0.20f, 0.0f, 0.0f, 0.20f, 0.0f};
    const float t2_nrm[12] = {-0.2f, 0.0f, 0.0f, -0.2f, 0.0f, 0.0f, -0.2f, 0.0f, 0.0f, -0.2f, 0.0f, 0.0f};

    float ibm[8 * 16];
    std::memset(ibm, 0, sizeof(ibm));
    for (int j = 0; j < 8; ++j) {
        ibm[j * 16 + 0] = 1.0f;
        ibm[j * 16 + 5] = 1.0f;
        ibm[j * 16 + 10] = 1.0f;
        ibm[j * 16 + 15] = 1.0f;
    }

    const size_t off_pos = append_bin_aligned(bin, positions, 12);
    const size_t off_nrm = append_bin_aligned(bin, normals, 12);
    const size_t off_j0  = append_bin_aligned(bin, joints0, 16);
    const size_t off_w0  = append_bin_aligned(bin, weights0, 16);
    const size_t off_j1  = append_bin_aligned(bin, joints1, 16);
    const size_t off_w1  = append_bin_aligned(bin, weights1, 16);
    const size_t off_idx = append_bin_aligned(bin, indices, 6);
    const size_t off_t0p = append_bin_aligned(bin, t0_pos, 12);
    const size_t off_t0n = append_bin_aligned(bin, t0_nrm, 12);
    const size_t off_t1p = append_bin_aligned(bin, t1_pos, 12);
    const size_t off_t1n = append_bin_aligned(bin, t1_nrm, 12);
    const size_t off_t2p = append_bin_aligned(bin, t2_pos, 12);
    const size_t off_t2n = append_bin_aligned(bin, t2_nrm, 12);
    const size_t off_ibm = append_bin_aligned(bin, ibm, 8 * 16);
    while ((bin.size() & 3u) != 0u) bin.push_back(0u);

    std::string json = "{";
    json += "\"asset\":{\"version\":\"2.0\"},";
    json += "\"scene\":0,\"scenes\":[{\"nodes\":[0,1]}],";
    json += "\"nodes\":[";
    json += "{\"name\":\"mesh_node\",\"mesh\":0,\"skin\":0},";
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
    json += "\"meshes\":[{\"name\":\"face_rig8\",\"weights\":[0.85,0.55,0.40],\"primitives\":[{";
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
    json += "{\"bufferView\":0,\"componentType\":5126,\"count\":4,\"type\":\"VEC3\",\"min\":[-0.5,-0.5,0],\"max\":[0.5,0.5,0]},";
    json += "{\"bufferView\":1,\"componentType\":5126,\"count\":4,\"type\":\"VEC3\"},";
    json += "{\"bufferView\":2,\"componentType\":5123,\"count\":4,\"type\":\"VEC4\"},";
    json += "{\"bufferView\":3,\"componentType\":5126,\"count\":4,\"type\":\"VEC4\"},";
    json += "{\"bufferView\":4,\"componentType\":5123,\"count\":4,\"type\":\"VEC4\"},";
    json += "{\"bufferView\":5,\"componentType\":5126,\"count\":4,\"type\":\"VEC4\"},";
    json += "{\"bufferView\":6,\"componentType\":5123,\"count\":6,\"type\":\"SCALAR\"},";
    json += "{\"bufferView\":7,\"componentType\":5126,\"count\":4,\"type\":\"VEC3\",\"min\":[0,0,0],\"max\":[0.6,0,0]},";
    json += "{\"bufferView\":8,\"componentType\":5126,\"count\":4,\"type\":\"VEC3\"},";
    json += "{\"bufferView\":9,\"componentType\":5126,\"count\":4,\"type\":\"VEC3\",\"min\":[0,0,0.15],\"max\":[0,0,0.15]},";
    json += "{\"bufferView\":10,\"componentType\":5126,\"count\":4,\"type\":\"VEC3\"},";
    json += "{\"bufferView\":11,\"componentType\":5126,\"count\":4,\"type\":\"VEC3\",\"min\":[0,0.2,0],\"max\":[0,0.2,0]},";
    json += "{\"bufferView\":12,\"componentType\":5126,\"count\":4,\"type\":\"VEC3\"},";
    json += "{\"bufferView\":13,\"componentType\":5126,\"count\":8,\"type\":\"MAT4\"}";
    json += "]}";
    while ((json.size() & 3u) != 0u) json.push_back(' ');

    const uint32_t total_len = 12u + 8u + static_cast<uint32_t>(json.size()) + 8u + static_cast<uint32_t>(bin.size());
    std::vector<uint8_t> glb;
    glb.reserve(total_len);
    append_u32_le(glb, 0x46546C67u); // "glTF"
    append_u32_le(glb, 2u);
    append_u32_le(glb, total_len);
    append_u32_le(glb, static_cast<uint32_t>(json.size()));
    append_u32_le(glb, 0x4E4F534Au); // "JSON"
    glb.insert(glb.end(), json.begin(), json.end());
    append_u32_le(glb, static_cast<uint32_t>(bin.size()));
    append_u32_le(glb, 0x004E4942u); // "BIN\0"
    glb.insert(glb.end(), bin.begin(), bin.end());

    const std::filesystem::path tmp_glb = std::filesystem::temp_directory_path() / "ae_v012_skin8_morph_test.glb";
    {
        std::ofstream ofs(tmp_glb, std::ios::binary);
        if (!ofs) {
            std::fprintf(stderr, "FAIL[GLB]: could not write temp GLB %s\n", tmp_glb.c_str());
            return false;
        }
        ofs.write(reinterpret_cast<const char*>(glb.data()), static_cast<std::streamsize>(glb.size()));
    }

    ae::geo::GltfImportOptions opt{};
    opt.optimizeWithMeshopt = true;
    ae::geo::ImportedGltfAsset asset = ae::geo::importGltfFile(tmp_glb.string(), opt);
    std::error_code ec;
    std::filesystem::remove(tmp_glb, ec);

    if (!asset.ok || asset.meshes.empty() || asset.meshes[0].primitives.empty()) {
        const std::string err = asset.errors.empty() ? "unknown" : asset.errors[0].format();
        std::fprintf(stderr, "FAIL[GLB]: importGltfFile failed: %s\n", err.c_str());
        return false;
    }
    const auto& prim = asset.meshes[0].primitives[0];
    const size_t nV = prim.positions.size();
    if (!prim.hasSkin || !prim.hasSkin8 || prim.joints1.size() != nV ||
        prim.weights1.size() != nV) {
        std::fprintf(stderr, "FAIL[GLB]: expected hasSkin8=true with JOINTS_1/WEIGHTS_1 populated\n");
        return false;
    }
    for (size_t i = 0; i < nV; ++i) {
        const float wsum = prim.weights[i][0] + prim.weights[i][1] + prim.weights[i][2] + prim.weights[i][3] +
                           prim.weights1[i][0] + prim.weights1[i][1] + prim.weights1[i][2] + prim.weights1[i][3];
        if (std::fabs(wsum - 1.0f) > 1e-4f || prim.joints1[i][3] != 7u || prim.weights1[i][0] < 0.05f) {
            std::fprintf(stderr, "FAIL[GLB]: bad 8-bone weights at v=%zu (sum=%.5f, j7=%u, w4=%.4f)\n",
                         i, wsum, prim.joints1[i][3], prim.weights1[i][0]);
            return false;
        }
    }
    if (prim.morphTargets.size() != 3u || prim.defaultMorphWeights.size() != 3u) {
        std::fprintf(stderr, "FAIL[GLB]: expected 3 morph targets + 3 default weights, got %zu / %zu\n",
                     prim.morphTargets.size(), prim.defaultMorphWeights.size());
        return false;
    }
    if (std::fabs(prim.defaultMorphWeights[0] - 0.85f) > 1e-4f ||
        std::fabs(prim.defaultMorphWeights[1] - 0.55f) > 1e-4f ||
        std::fabs(prim.defaultMorphWeights[2] - 0.40f) > 1e-4f) {
        std::fprintf(stderr, "FAIL[GLB]: defaultMorphWeights mismatch\n");
        return false;
    }
    float max_t0_dx = 0.0f;
    for (const auto& dp : prim.morphTargets[0].deltaPositions) {
        max_t0_dx = std::max(max_t0_dx, dp.x);
    }
    if (std::fabs(max_t0_dx - 0.60f) > 1e-4f) {
        std::fprintf(stderr, "FAIL[GLB]: morph target 0 deltaPositions mismatch (max_dx=%.4f)\n", max_t0_dx);
        return false;
    }

    std::printf("[PASS] GLB JOINTS_1/WEIGHTS_1 + 3 Morph Targets + default weights import verified\n");
    return true;
}

// Shared Gate A + Gate B verification parameterized on backend (T1MetalRenderer or T1Renderer)
template <typename RendererT, typename RecorderT>
bool run_gate_a_and_b(RendererT& r, const char* backend_tag) {
    // Materials
    T1PbrMaterial mat_white{};
    mat_white.base_color_factor[0] = 0.85f;
    mat_white.base_color_factor[1] = 0.85f;
    mat_white.base_color_factor[2] = 0.85f;
    mat_white.base_color_factor[3] = 1.0f;
    mat_white.pbr_factors[0]       = 0.0f;
    mat_white.pbr_factors[1]       = 0.65f;
    const uint32_t mat_id = r.register_material(mat_white);

    // Backdrop / receiver wall behind the morphable mesh so shadows are clearly visible from camera
    const SimpleMesh wall_box = make_box_mesh(4.0f, 3.0f, 0.08f);
    const uint32_t wall_mesh = r.register_static_mesh(
        wall_box.verts.data(), static_cast<uint32_t>(wall_box.verts.size()),
        wall_box.indices.data(), static_cast<uint32_t>(wall_box.indices.size()));

    // =========================================================================
    // Gate A: 8-Bone Skinning (8 active joints + antipodal sign flips on joints 4..7)
    // =========================================================================
    const Skin8MeshData panel8 = make_skinned8_panel(0.45f, 0.55f, 8u, 8u, true);
    const Skin8MeshData panel4 = make_skinned8_panel(0.45f, 0.55f, 8u, 8u, false);
    std::string reg_err;
    const uint32_t mesh_skin8 = r.register_skinned_mesh_8(
        panel8.verts.data(), static_cast<uint32_t>(panel8.verts.size()),
        panel8.indices.data(), static_cast<uint32_t>(panel8.indices.size()), 8u, &reg_err);
    const uint32_t mesh_skin4 = r.register_skinned_mesh_8(
        panel4.verts.data(), static_cast<uint32_t>(panel4.verts.size()),
        panel4.indices.data(), static_cast<uint32_t>(panel4.indices.size()), 8u, &reg_err);
    if (mesh_skin8 == T1_INVALID_INDEX || mesh_skin4 == T1_INVALID_INDEX) {
        std::fprintf(stderr, "FAIL[%s Gate A]: register_skinned_mesh_8 failed: %s\n", backend_tag, reg_err.c_str());
        return false;
    }

    // 8-joint pose: joints 0..3 stay near identity; joints 4..7 apply strong translation (+X, +Y)
    // AND antipodal quaternion sign flip (-1.0f) to verify hemisphere alignment prevents collapse!
    std::array<T1DualQuat, 8> pose8{};
    pose8[0] = make_dq(0, 1, 0,  0.00f,  0.00f, 0.00f, 0.00f,  1.0f);
    pose8[1] = make_dq(0, 1, 0,  0.05f,  0.02f, 0.00f, 0.00f,  1.0f);
    pose8[2] = make_dq(0, 0, 1,  0.05f,  0.04f, 0.02f, 0.00f,  1.0f);
    pose8[3] = make_dq(1, 0, 0,  0.05f,  0.05f, 0.03f, 0.00f,  1.0f);
    pose8[4] = make_dq(0, 0, 1,  0.45f,  0.90f, 0.35f, 0.00f, -1.0f);
    pose8[5] = make_dq(0, 0, 1,  0.50f,  1.05f, 0.40f, 0.00f, -1.0f);
    pose8[6] = make_dq(0, 1, 0,  0.35f,  1.15f, 0.45f, 0.00f, -1.0f);
    pose8[7] = make_dq(0, 1, 0,  0.40f,  1.25f, 0.50f, 0.00f, -1.0f);

    auto invoke_render = [&](const RecorderT& rec, T1FrameStats& st, T1ReadbackData& rb) -> bool {
#if defined(__APPLE__)
        return r.render_frame(rec, true, st, &rb);
#else
        return r.render_frame(rec, true, false, st, &rb);
#endif
    };

    auto render_skin_case = [&](uint32_t mesh_id, T1ReadbackData& out_rb, T1FrameStats& out_st) -> bool {
        RecorderT rec;
        rec.reset(kW, kH);
        rec.set_atmosphere(T1SceneAtmosphere{});
        rec.set_csm_enabled(false);
        rec.set_sscs_enabled(false);
        AeFrameRecorderV3 v3 = rec.make_v3_table();
        const AeFrameCameraV3 cam = make_camera(0.0f, 0.0f, 3.6f, 0.25f, 0.10f, 0.0f);
        v3.set_camera(&rec, &cam);
        const uint32_t pose_off = rec.push_skin_pose(pose8.data(), pose8.data(), 8u);
        const AeFrameInstance3DV3 inst = make_inst(10u, mesh_id, mat_id, 0.0f, 0.0f, 0.0f, pose_off, true);
        v3.push_instance_3d(&rec, &inst);

        AeFrameLightV3 lgt{};
        lgt.light_type  = 1u; // Point
        lgt.position[0] = 0.2f; lgt.position[1] = 0.4f; lgt.position[2] = 2.6f;
        lgt.color[0]    = 1.0f; lgt.color[1]    = 1.0f; lgt.color[2]    = 1.0f;
        lgt.intensity   = 18.0f;
        lgt.range       = 12.0f;
        lgt.radius      = 0.08f;
        rec.push_light(lgt, true);
        return invoke_render(rec, out_st, out_rb);
    };

    T1ReadbackData rb8_a{}, rb8_b{}, rb4{};
    T1FrameStats st8_a{}, st8_b{}, st4{};
    if (!render_skin_case(mesh_skin8, rb8_a, st8_a) ||
        !render_skin_case(mesh_skin8, rb8_b, st8_b) ||
        !render_skin_case(mesh_skin4, rb4, st4)) {
        std::fprintf(stderr, "FAIL[%s Gate A]: render_frame failed\n", backend_tag);
        return false;
    }
    if (st8_a.nan_inf_count != 0u || st4.nan_inf_count != 0u) {
        std::fprintf(stderr, "FAIL[%s Gate A]: NaN/Inf detected (%u / %u)\n",
                     backend_tag, st8_a.nan_inf_count, st4.nan_inf_count);
        return false;
    }
    if (st8_a.frame_sha256 != st8_b.frame_sha256) {
        std::fprintf(stderr, "FAIL[%s Gate A]: 8-bone skinning non-deterministic (%s vs %s)\n",
                     backend_tag, st8_a.frame_sha256.c_str(), st8_b.frame_sha256.c_str());
        return false;
    }
    const double mae_8_vs_4 = frame_mae(rb8_a.rgba8, rb4.rgba8);
    if (mae_8_vs_4 < 4.0) {
        std::fprintf(stderr, "FAIL[%s Gate A]: 8-bone deformation too close to 4-bone truncation (MAE=%.3f)\n",
                     backend_tag, mae_8_vs_4);
        return false;
    }
    std::printf("[PASS %s Gate A] 8-Bone Skinning: MAE(8-bone vs 4-bone)=%.2f, NaN=0, 0-bit sha256=%s\n",
                backend_tag, mae_8_vs_4, st8_a.frame_sha256.substr(0, 16).c_str());

    // =========================================================================
    // Gate B: 3 Morph Targets (delta_pos + delta_normal) + Cast PCSS Shadow Coupling
    // =========================================================================
    const Skin8MeshData morph_base = make_skinned8_panel(0.35f, 0.50f, 8u, 8u, false);
    const uint32_t vcnt = static_cast<uint32_t>(morph_base.verts.size());
    const uint32_t mesh_morph = r.register_skinned_mesh_8(
        morph_base.verts.data(), vcnt,
        morph_base.indices.data(), static_cast<uint32_t>(morph_base.indices.size()), 1u, &reg_err);
    if (mesh_morph == T1_INVALID_INDEX) {
        std::fprintf(stderr, "FAIL[%s Gate B]: register_skinned_mesh_8 failed: %s\n", backend_tag, reg_err.c_str());
        return false;
    }

    std::vector<T1MorphDelta> d0(vcnt), d1(vcnt), d2(vcnt);
    for (uint32_t i = 0u; i < vcnt; ++i) {
        // Target 0: expand the right half (+X) outward by +0.95 m -> dramatically widens cast shadow silhouette!
        if (morph_base.verts[i].pos_u[0] > -0.01f) {
            d0[i].delta_pos[0] = 0.95f;
        }
        // Target 1: strong normal tilt toward (-0.85, 0.85, -0.5) -> changes direct shading brightness on surface!
        d1[i].delta_normal[0] = -1.6f;
        d1[i].delta_normal[1] =  1.2f;
        d1[i].delta_normal[2] = -0.8f;
        // Target 2: lift top edge +Y by 0.25 m
        if (morph_base.verts[i].pos_u[1] > 0.0f) {
            d2[i].delta_pos[1] = 0.25f;
        }
    }
    const T1MorphTargetDesc targets[3] = {
        {"expand_x", std::move(d0), 0.0f},
        {"tilt_nrm", std::move(d1), 0.0f},
        {"lift_y",   std::move(d2), 0.0f},
    };
    if (!r.set_mesh_morph_targets(mesh_morph, targets, 3u, &reg_err) ||
        r.mesh_morph_target_count(mesh_morph) != 3u) {
        std::fprintf(stderr, "FAIL[%s Gate B]: set_mesh_morph_targets failed: %s\n", backend_tag, reg_err.c_str());
        return false;
    }

    const T1DualQuat id_bone = make_dq(0, 1, 0, 0.0f, 0, 0, 0, 1.0f);
    auto render_morph_case = [&](const std::array<float, 3>& w, T1ReadbackData& out_rb, T1FrameStats& out_st) -> bool {
        RecorderT rec;
        rec.reset(kW, kH);
        rec.set_atmosphere(T1SceneAtmosphere{});
        rec.set_csm_enabled(false);
        rec.set_sscs_enabled(false);
        AeFrameRecorderV3 v3 = rec.make_v3_table();
        const AeFrameCameraV3 cam = make_camera(0.20f, 0.0f, 4.2f, 0.45f, 0.0f, -0.8f);
        v3.set_camera(&rec, &cam);

        const uint32_t pose_off = rec.push_skin_pose(&id_bone, &id_bone, 1u);
        rec.set_skinned_morph_weights(mesh_morph, std::span<const float>(w.data(), w.size()));

        // Receiver wall at z = -1.2 (receives crisp PCSS shadow cast by the morphable panel at z = 0.0)
        const AeFrameInstance3DV3 wall_i = make_inst(1u, wall_mesh, mat_id, 0.0f, 0.0f, -1.2f, T1_INVALID_INDEX, false);
        v3.push_instance_3d(&rec, &wall_i);
        // Morphable panel at x = -0.35, z = 0.0 (expands rightward to x = +0.80 when morph active!)
        const AeFrameInstance3DV3 morph_i = make_inst(2u, mesh_morph, mat_id, -0.35f, 0.0f, 0.0f, pose_off, true);
        v3.push_instance_3d(&rec, &morph_i);

        AeFrameLightV3 lgt{};
        lgt.light_type  = 1u; // Point light in front of panel -> casts shadow onto receiver wall behind
        lgt.position[0] = -0.35f; lgt.position[1] = 0.0f; lgt.position[2] = 2.0f;
        lgt.color[0]    = 1.0f;   lgt.color[1]    = 1.0f; lgt.color[2]    = 1.0f;
        lgt.intensity   = 32.0f;
        lgt.range       = 15.0f;
        lgt.radius      = 0.05f;
        rec.push_light(lgt, true);
        return invoke_render(rec, out_st, out_rb);
    };

    T1ReadbackData rb_m0{}, rb_m1a{}, rb_m1b{};
    T1FrameStats st_m0{}, st_m1a{}, st_m1b{};
    if (!render_morph_case({0.0f, 0.0f, 0.0f}, rb_m0, st_m0) ||
        !render_morph_case({0.85f, 0.55f, 0.40f}, rb_m1a, st_m1a) ||
        !render_morph_case({0.85f, 0.55f, 0.40f}, rb_m1b, st_m1b)) {
        std::fprintf(stderr, "FAIL[%s Gate B]: morph render_frame failed\n", backend_tag);
        return false;
    }
    if (st_m0.nan_inf_count != 0u || st_m1a.nan_inf_count != 0u) {
        std::fprintf(stderr, "FAIL[%s Gate B]: NaN/Inf in morph render\n", backend_tag);
        return false;
    }
    if (st_m1a.frame_sha256 != st_m1b.frame_sha256) {
        std::fprintf(stderr, "FAIL[%s Gate B]: morph render non-deterministic (%s vs %s)\n",
                     backend_tag, st_m1a.frame_sha256.c_str(), st_m1b.frame_sha256.c_str());
        return false;
    }

    // Check 1: Surface pixels on the morphable panel (object_id == 2) change shading due to delta_normal
    double surf_diff_sum = 0.0;
    uint32_t surf_common_px = 0u;
    // Check 2: Receiver wall pixels (object_id == 1) that were brightly LIT under w={0,0,0}
    //          become SHADOWED (drop by > 40 luma!) under w={0.85, 0.55, 0.40} due to widened shadow silhouette!
    uint32_t newly_shadowed_wall_px = 0u;
    for (uint32_t i = 0u; i < kW * kH; ++i) {
        const uint32_t id0 = rb_m0.object_id[i] & 0x00FFFFFFu;
        const uint32_t id1 = rb_m1a.object_id[i] & 0x00FFFFFFu;
        const double l0 = 0.2126 * rb_m0.rgba8[i * 4 + 0] +
                          0.7152 * rb_m0.rgba8[i * 4 + 1] +
                          0.0722 * rb_m0.rgba8[i * 4 + 2];
        const double l1 = 0.2126 * rb_m1a.rgba8[i * 4 + 0] +
                          0.7152 * rb_m1a.rgba8[i * 4 + 1] +
                          0.0722 * rb_m1a.rgba8[i * 4 + 2];
        if (id0 == 2u && id1 == 2u) {
            surf_diff_sum += std::fabs(l0 - l1);
            ++surf_common_px;
        }
        if (id0 == 1u && id1 == 1u && l0 > 70.0 && (l0 - l1) > 40.0) {
            ++newly_shadowed_wall_px;
        }
    }
    const double mean_surf_luma_diff = (surf_common_px > 0u) ? (surf_diff_sum / static_cast<double>(surf_common_px)) : 0.0;
    if (surf_common_px < 200u || mean_surf_luma_diff < 12.0) {
        std::fprintf(stderr, "FAIL[%s Gate B]: morphed surface shading did not change enough (px=%u, diff=%.2f)\n",
                     backend_tag, surf_common_px, mean_surf_luma_diff);
        return false;
    }
    if (newly_shadowed_wall_px < 150u) {
        std::fprintf(stderr, "FAIL[%s Gate B]: cast PCSS shadow silhouette did not expand on receiver wall (newly_shadowed=%u)\n",
                     backend_tag, newly_shadowed_wall_px);
        return false;
    }
    std::printf("[PASS %s Gate B] Morph Targets + Shadow Coupling: surface_dLuma=%.2f (%u px), newly_shadowed_wall_px=%u, 0-bit sha256=%s\n",
                backend_tag, mean_surf_luma_diff, surf_common_px, newly_shadowed_wall_px,
                st_m1a.frame_sha256.substr(0, 16).c_str());
    return true;
}

// =========================================================================
// Gate D (Both Vulkan & Metal): Generational Asset Handles, 3-Frame Deferred Reclaim,
// 1,000-Cycle Zero-Growth Load/Unload, COW Mesh & Atomic UI Texture Replacement,
// Short Skin Palette Fail-Closed Rejection, (instance_id, generation) Velocity Cut,
// and Metal 65,536 Morph Weight Capacity Parity.
// =========================================================================
template <typename RendererT, typename RecorderT>
bool run_gate_d_lifecycle(RendererT& r, const char* backend_tag) {
    auto invoke_render_async = [&](const RecorderT& rec, T1FrameStats& st) -> bool {
#if defined(__APPLE__)
        return r.render_frame(rec, false, st, nullptr);
#else
        return r.render_frame(rec, false, false, st, nullptr);
#endif
    };
    auto invoke_render_sync = [&](const RecorderT& rec, T1FrameStats& st, T1ReadbackData& rb) -> bool {
#if defined(__APPLE__)
        return r.render_frame(rec, true, st, &rb);
#else
        return r.render_frame(rec, true, false, st, &rb);
#endif
    };

    T1PbrMaterial mat_base{};
    mat_base.base_color_factor[0] = 0.7f;
    mat_base.base_color_factor[1] = 0.7f;
    mat_base.base_color_factor[2] = 0.75f;
    mat_base.base_color_factor[3] = 1.0f;
    mat_base.pbr_factors[1]       = 0.6f;
    const uint32_t mat_id = r.register_material(mat_base);

    const SimpleMesh box_a = make_box_mesh(0.4f, 0.4f, 0.4f);
    const SimpleMesh box_b = make_box_mesh(0.7f, 0.25f, 0.3f);
    const Skin8MeshData skin_small = make_skinned8_panel(0.3f, 0.3f, 8u, 8u, true); // 81 verts
    const std::vector<uint8_t> tex_rgba(16u * 16u * 4u, 200u);
    const std::vector<uint8_t> tex_rgba2(16u * 16u * 4u, 110u);

    auto set_rec_cam = [](RecorderT& rec, const AeFrameCameraV3& cam) {
        AeFrameRecorderV3 v3 = rec.make_v3_table();
        v3.set_camera(&rec, &cam);
    };

    auto render_empty_frames = [&](int n) -> bool {
        RecorderT rec;
        rec.reset(kW, kH);
        rec.set_csm_enabled(false);
        rec.set_sscs_enabled(false);
        set_rec_cam(rec, make_camera(0.0f, 0.0f, 3.0f, 0.0f, 0.0f, 0.0f));
        T1FrameStats st{};
        for (int i = 0; i < n; ++i) {
            if (!invoke_render_async(rec, st)) return false;
        }
        return true;
    };

    // D1: stale_mesh_handle_rejected (100% ABA rejection across static mesh, skinned mesh, material texture)
    {
        r.reclaim_deferred_resources(true);
        std::string err;
        const uint32_t m1 = r.register_static_mesh(
            box_a.verts.data(), static_cast<uint32_t>(box_a.verts.size()),
            box_a.indices.data(), static_cast<uint32_t>(box_a.indices.size()), &err);
        if (m1 == T1_INVALID_INDEX) {
            std::fprintf(stderr, "FAIL[%s Gate D1]: register_static_mesh failed: %s\n", backend_tag, err.c_str());
            return false;
        }
        const T1MeshHandle h1 = r.mesh_handle(m1);
        if (!h1.valid() || !r.is_valid_mesh_handle(h1)) {
            std::fprintf(stderr, "FAIL[%s Gate D1]: initial T1MeshHandle invalid\n", backend_tag);
            return false;
        }
        if (!r.unload_mesh(h1, &err) || r.is_valid_mesh_handle(h1)) {
            std::fprintf(stderr, "FAIL[%s Gate D1]: unload_mesh(h1) failed: %s\n", backend_tag, err.c_str());
            return false;
        }
        // Double unload must reject with STALE_ASSET_HANDLE
        err.clear();
        if (r.unload_mesh(h1, &err) || err.find("STALE_ASSET_HANDLE") == std::string::npos) {
            std::fprintf(stderr, "FAIL[%s Gate D1]: stale double-unload did not reject with STALE_ASSET_HANDLE (err=%s)\n",
                         backend_tag, err.c_str());
            return false;
        }
        // Drain 3-frame deferred reclaim so slot m1 is recycled
        if (!render_empty_frames(4)) return false;
        r.reclaim_deferred_resources(true);

        const uint32_t m2 = r.register_static_mesh(
            box_b.verts.data(), static_cast<uint32_t>(box_b.verts.size()),
            box_b.indices.data(), static_cast<uint32_t>(box_b.indices.size()), &err);
        const T1MeshHandle h2 = r.mesh_handle(m2);
        if (!h2.valid() || h2.slot() != h1.slot() || h2.generation() == h1.generation()) {
            std::fprintf(stderr, "FAIL[%s Gate D1]: ABA slot reuse expected same slot %u with bumped gen (h1=%u:%u h2=%u:%u)\n",
                         backend_tag, h1.slot(), h1.slot(), h1.generation(), h2.slot(), h2.generation());
            return false;
        }
        // Stale h1 MUST NOT unload or update recycled slot h2!
        err.clear();
        if (r.unload_mesh(h1, &err) || err.find("STALE_ASSET_HANDLE") == std::string::npos) {
            std::fprintf(stderr, "FAIL[%s Gate D1]: ABA unload_mesh(h1) was not rejected!\n", backend_tag);
            return false;
        }
        err.clear();
        if (r.update_static_mesh(h1, box_a.verts.data(), static_cast<uint32_t>(box_a.verts.size()),
                                 box_a.indices.data(), static_cast<uint32_t>(box_a.indices.size()), &err) ||
            err.find("STALE_ASSET_HANDLE") == std::string::npos) {
            std::fprintf(stderr, "FAIL[%s Gate D1]: ABA update_static_mesh(h1) was not rejected!\n", backend_tag);
            return false;
        }
        if (!r.is_valid_mesh_handle(h2)) {
            std::fprintf(stderr, "FAIL[%s Gate D1]: live handle h2 was damaged by stale h1 calls!\n", backend_tag);
            return false;
        }

        // Skinned mesh ABA check
        const uint32_t sm1 = r.register_skinned_mesh_8(
            skin_small.verts.data(), static_cast<uint32_t>(skin_small.verts.size()),
            skin_small.indices.data(), static_cast<uint32_t>(skin_small.indices.size()), 8u, &err);
        const T1MeshHandle sh1 = r.mesh_handle(sm1);
        if (!sh1.valid() || !r.unregister_skinned_mesh(sh1, &err)) {
            std::fprintf(stderr, "FAIL[%s Gate D1]: skinned unload failed: %s\n", backend_tag, err.c_str());
            return false;
        }
        err.clear();
        if (r.unregister_skinned_mesh(sh1, &err) || err.find("STALE_ASSET_HANDLE") == std::string::npos) {
            std::fprintf(stderr, "FAIL[%s Gate D1]: stale skinned unload not rejected with STALE_ASSET_HANDLE\n", backend_tag);
            return false;
        }

        // Material texture ABA check
        const uint32_t tx1 = r.upload_material_texture_rgba8(tex_rgba.data(), 16u, 16u, "aba_tex1", &err);
        const T1TextureHandle th1 = r.texture_handle(tx1);
        if (tx1 == T1_INVALID_INDEX || !th1.valid() || !r.is_valid_texture_handle(th1)) {
            std::fprintf(stderr, "FAIL[%s Gate D1]: upload_material_texture_rgba8 failed: %s\n", backend_tag, err.c_str());
            return false;
        }
        if (!r.unload_texture(th1, &err) || r.is_valid_texture_handle(th1)) {
            std::fprintf(stderr, "FAIL[%s Gate D1]: unload_texture(th1) failed: %s\n", backend_tag, err.c_str());
            return false;
        }
        if (!render_empty_frames(4)) return false;
        r.reclaim_deferred_resources(true);
        const uint32_t tx2 = r.upload_material_texture_rgba8(tex_rgba2.data(), 16u, 16u, "aba_tex2", &err);
        const T1TextureHandle th2 = r.texture_handle(tx2);
        if (!th2.valid() || th2.slot() != th1.slot() || th2.generation() == th1.generation()) {
            std::fprintf(stderr, "FAIL[%s Gate D1]: texture slot reuse did not bump generation\n", backend_tag);
            return false;
        }
        err.clear();
        if (r.unload_texture(th1, &err) || err.find("STALE_ASSET_HANDLE") == std::string::npos || !r.is_valid_texture_handle(th2)) {
            std::fprintf(stderr, "FAIL[%s Gate D1]: ABA texture unload was not rejected\n", backend_tag);
            return false;
        }
        if (!r.unload_mesh(h2, &err) || !r.unload_texture(th2, &err)) return false;
        if (!render_empty_frames(4)) return false;
        r.reclaim_deferred_resources(true);
        std::printf("[PASS %s Gate D1] stale_mesh_handle_rejected: 100%% ABA rejection (static+skinned+texture)\n", backend_tag);
    }

    // D2: unload_waits_for_frames_in_flight (3-frame deferred reclaim window)
    {
        std::string err;
        const uint32_t mid = r.register_static_mesh(
            box_a.verts.data(), static_cast<uint32_t>(box_a.verts.size()),
            box_a.indices.data(), static_cast<uint32_t>(box_a.indices.size()), &err);
        const T1MeshHandle mh = r.mesh_handle(mid);
        RecorderT rec;
        rec.reset(kW, kH);
        rec.set_csm_enabled(false);
        rec.set_sscs_enabled(false);
        set_rec_cam(rec, make_camera(0.0f, 0.0f, 3.0f, 0.0f, 0.0f, 0.0f));
        AeFrameRecorderV3 v3 = rec.make_v3_table();
        const AeFrameInstance3DV3 inst = make_inst(300u, mid, mat_id, 0.0f, 0.0f, 0.0f);
        v3.push_instance_3d(&rec, &inst);
        T1FrameStats st{};
        if (!invoke_render_async(rec, st)) return false;

        const uint64_t reclaimed_before = r.asset_lifecycle_stats().total_deferred_reclaimed;
        if (!r.unload_mesh(mh, &err)) return false;
        const T1AssetLifecycleStats s_imm = r.asset_lifecycle_stats();
        if (s_imm.pending_deferred_reclaims == 0u || s_imm.deferred_frame_window < 3u) {
            std::fprintf(stderr, "FAIL[%s Gate D2]: unload freed immediately instead of deferring >= 3 frames (pending=%u win=%u)\n",
                         backend_tag, s_imm.pending_deferred_reclaims, s_imm.deferred_frame_window);
            return false;
        }
        // Advance 4 frames -> fence + frame window completes -> deferred reclaim drains cleanly
        if (!render_empty_frames(4)) return false;
        r.reclaim_deferred_resources(false);
        const T1AssetLifecycleStats s_after = r.asset_lifecycle_stats();
        if (s_after.pending_deferred_reclaims != 0u || s_after.total_deferred_reclaimed <= reclaimed_before) {
            // One extra idle flush in case GPU async completion took a moment
            r.reclaim_deferred_resources(true);
            const T1AssetLifecycleStats s_idle = r.asset_lifecycle_stats();
            if (s_idle.pending_deferred_reclaims != 0u || s_idle.total_deferred_reclaimed <= reclaimed_before) {
                std::fprintf(stderr, "FAIL[%s Gate D2]: deferred reclaim did not complete after 4 frames (pending=%u)\n",
                             backend_tag, s_idle.pending_deferred_reclaims);
                return false;
            }
        }
        std::printf("[PASS %s Gate D2] unload_waits_for_frames_in_flight: deferred window=%u drained cleanly\n",
                    backend_tag, s_imm.deferred_frame_window);
    }

    // D3: COW update_static_mesh & Atomic UI Texture Replacement
    {
        std::string err;
        const uint32_t mid = r.register_static_mesh(
            box_a.verts.data(), static_cast<uint32_t>(box_a.verts.size()),
            box_a.indices.data(), static_cast<uint32_t>(box_a.indices.size()), &err);
        const T1MeshHandle mh = r.mesh_handle(mid);
        // Render 1 frame referencing `mid` so COW update must genuinely defer-reclaim old slices
        if (!render_empty_frames(1)) return false;
        // Failing COW update (null/oversized) MUST preserve existing mesh handle intact!
        if (r.update_static_mesh(mh, nullptr, 0u, nullptr, 0u, &err) || !r.is_valid_mesh_handle(mh)) {
            std::fprintf(stderr, "FAIL[%s Gate D3]: failed COW update_static_mesh damaged live mesh!\n", backend_tag);
            return false;
        }
        // Successful COW update replaces geometry & defers old VBO/IBO slice reclaim
        const uint64_t enq_before = r.asset_lifecycle_stats().total_deferred_enqueued;
        if (!r.update_static_mesh(mh, box_b.verts.data(), static_cast<uint32_t>(box_b.verts.size()),
                                  box_b.indices.data(), static_cast<uint32_t>(box_b.indices.size()), &err) ||
            r.asset_lifecycle_stats().total_deferred_enqueued <= enq_before) {
            std::fprintf(stderr, "FAIL[%s Gate D3]: valid COW update_static_mesh failed or did not defer old slices\n", backend_tag);
            return false;
        }
        // Atomic UI texture replacement: upload -> failing replace preserves old -> valid replace defers old
        if (!r.upload_ui_texture_rgba8(1u, tex_rgba.data(), 16u, 16u, "ui_cow_1")) {
            std::fprintf(stderr, "FAIL[%s Gate D3]: initial upload_ui_texture_rgba8 failed\n", backend_tag);
            return false;
        }
        if (r.upload_ui_texture_rgba8(1u, nullptr, 0u, 0u, "ui_cow_bad")) {
            std::fprintf(stderr, "FAIL[%s Gate D3]: invalid upload_ui_texture_rgba8 unexpectedly succeeded\n", backend_tag);
            return false;
        }
        if (!r.upload_ui_texture_rgba8(1u, tex_rgba2.data(), 16u, 16u, "ui_cow_2")) {
            std::fprintf(stderr, "FAIL[%s Gate D3]: atomic replacement upload_ui_texture_rgba8 failed\n", backend_tag);
            return false;
        }
        // Render frame drawing the COW-updated mesh + replaced UI texture slot 1
        RecorderT rec;
        rec.reset(kW, kH);
        rec.set_csm_enabled(false);
        rec.set_sscs_enabled(false);
        set_rec_cam(rec, make_camera(0.0f, 0.0f, 3.0f, 0.0f, 0.0f, 0.0f));
        AeFrameRecorderV3 v3 = rec.make_v3_table();
        const AeFrameInstance3DV3 inst = make_inst(301u, mid, mat_id, 0.0f, 0.0f, 0.0f);
        v3.push_instance_3d(&rec, &inst);
        T1UiDrawCmdGpu ui{};
        ui.kind = T1_UI_CMD_IMAGE;
        ui.texture_id = 1u;
        ui.color_rgba8 = 0xFFFFFFFFu;
        ui.rect[0] = 8.0f; ui.rect[1] = 8.0f; ui.rect[2] = 32.0f; ui.rect[3] = 32.0f;
        ui.uv_rect[2] = 1.0f; ui.uv_rect[3] = 1.0f;
        rec.push_ui_cmd(ui);
        T1ReadbackData rb{};
        T1FrameStats st{};
        if (!invoke_render_sync(rec, st, rb) || st.nan_inf_count != 0u) {
            std::fprintf(stderr, "FAIL[%s Gate D3]: render after COW mesh/UI replacement failed\n", backend_tag);
            return false;
        }
        if (!r.unload_mesh(mh, &err)) return false;
        if (!render_empty_frames(4)) return false;
        r.reclaim_deferred_resources(true);
        std::printf("[PASS %s Gate D3] COW update_static_mesh & atomic UI texture replacement verified\n", backend_tag);
    }

    // D4: palette_short_of_mesh_bones_rejected (even when followed by another palette in curr_bones_)
    {
        std::string err;
        const uint32_t sm8 = r.register_skinned_mesh_8(
            skin_small.verts.data(), static_cast<uint32_t>(skin_small.verts.size()),
            skin_small.indices.data(), static_cast<uint32_t>(skin_small.indices.size()), 8u, &err);
        const T1MeshHandle smh = r.mesh_handle(sm8);
        std::array<T1DualQuat, 8> pose8{};
        for (auto& dq : pose8) dq = make_dq(0, 1, 0, 0.0f, 0, 0, 0, 1.0f);

        r.set_strict_submission(true);
        r.clear_last_error();
        RecorderT rec;
        rec.reset(kW, kH);
        rec.set_csm_enabled(false);
        rec.set_sscs_enabled(false);
        set_rec_cam(rec, make_camera(0.0f, 0.0f, 3.0f, 0.0f, 0.0f, 0.0f));
        const uint32_t short_off = rec.push_skin_pose(pose8.data(), pose8.data(), 4u); // ONLY 4 bones for 8-bone mesh!
        (void)rec.push_skin_pose(pose8.data(), pose8.data(), 8u);                      // Trailing palette makes total=12 >= 8!
        AeFrameRecorderV3 v3 = rec.make_v3_table();
        const AeFrameInstance3DV3 inst = make_inst(302u, sm8, mat_id, 0.0f, 0.0f, 0.0f, short_off, false);
        v3.push_instance_3d(&rec, &inst);

        T1FrameStats st{};
        const bool ok_short = invoke_render_async(rec, st);
        const std::string last_e = r.last_error();
        r.set_strict_submission(false);
        if (ok_short || last_e.find("RIG_POSE_APPLY_FAILED") == std::string::npos) {
            std::fprintf(stderr, "FAIL[%s Gate D4]: short skin palette was not rejected with RIG_POSE_APPLY_FAILED (ok=%d err=%s)\n",
                         backend_tag, ok_short ? 1 : 0, last_e.c_str());
            return false;
        }
        if (!r.unregister_skinned_mesh(smh, &err)) return false;
        if (!render_empty_frames(4)) return false;
        r.reclaim_deferred_resources(true);
        std::printf("[PASS %s Gate D4] palette_short_of_mesh_bones_rejected: %s\n", backend_tag, last_e.c_str());
    }

    // D5: (instance_id, generation) Velocity Cut
    {
        std::string err;
        const uint32_t mid = r.register_static_mesh(
            box_a.verts.data(), static_cast<uint32_t>(box_a.verts.size()),
            box_a.indices.data(), static_cast<uint32_t>(box_a.indices.size()), &err);
        const T1MeshHandle mh = r.mesh_handle(mid);
#if defined(__APPLE__)
        r.reset_taa_history();
#else
        r.reset_temporal_history();
#endif
        const uint64_t cuts0 = r.velocity_cut_count();

        auto render_gen_frame = [&](uint32_t gen, float tx) -> bool {
            RecorderT rec;
            rec.reset(kW, kH);
            rec.set_csm_enabled(false);
            rec.set_sscs_enabled(false);
            set_rec_cam(rec, make_camera(0.0f, 0.0f, 3.0f, 0.0f, 0.0f, 0.0f));
            AeFrameInstance3DV3 inst = make_inst(777u, mid, mat_id, tx, 0.0f, 0.0f);
            inst.generation = gen;
            AeFrameRecorderV3 v3 = rec.make_v3_table();
            v3.push_instance_3d(&rec, &inst);
            T1FrameStats st{};
            return invoke_render_async(rec, st);
        };
        if (!render_gen_frame(1u, 0.0f) || !render_gen_frame(1u, 0.4f)) return false;
        const uint64_t cuts1 = r.velocity_cut_count();
        if (!render_gen_frame(2u, -0.4f)) return false; // Same instance_id=777, bumped generation=2 -> velocity cut!
        const uint64_t cuts2 = r.velocity_cut_count();
        if (cuts1 != cuts0 || cuts2 != cuts1 + 1u) {
            std::fprintf(stderr, "FAIL[%s Gate D5]: velocity cut count mismatch (cuts0=%llu cuts1=%llu cuts2=%llu)\n",
                         backend_tag, static_cast<unsigned long long>(cuts0),
                         static_cast<unsigned long long>(cuts1), static_cast<unsigned long long>(cuts2));
            return false;
        }
        if (!r.unload_mesh(mh, &err)) return false;
        if (!render_empty_frames(4)) return false;
        r.reclaim_deferred_resources(true);
        std::printf("[PASS %s Gate D5] (instance_id, generation) velocity cut verified (+1 cut on generation bump)\n", backend_tag);
    }

    // D6: load_unload_1000_no_growth (1,024 cycles of static mesh + skinned mesh + material texture,
    //     totaling >107k vertices > max_vertices=65,536 -> physically impossible without real GPU reclaim!)
    {
        r.reclaim_deferred_resources(true);
        const T1AssetLifecycleStats base = r.asset_lifecycle_stats();
        std::string err;
        std::array<T1DualQuat, 8> pose8{};
        for (auto& dq : pose8) dq = make_dq(0, 1, 0, 0.0f, 0, 0, 0, 1.0f);

        constexpr uint32_t kCycles = 1024u;
        for (uint32_t c = 0u; c < kCycles; ++c) {
            const uint32_t mid = r.register_static_mesh(
                box_a.verts.data(), static_cast<uint32_t>(box_a.verts.size()),
                box_a.indices.data(), static_cast<uint32_t>(box_a.indices.size()), &err);
            const uint32_t smid = r.register_skinned_mesh_8(
                skin_small.verts.data(), static_cast<uint32_t>(skin_small.verts.size()),
                skin_small.indices.data(), static_cast<uint32_t>(skin_small.indices.size()), 8u, &err);
            const uint32_t tid = r.upload_material_texture_rgba8(tex_rgba.data(), 16u, 16u, "cycle_tex", &err);
            if (mid == T1_INVALID_INDEX || smid == T1_INVALID_INDEX || tid == T1_INVALID_INDEX) {
                std::fprintf(stderr, "FAIL[%s Gate D6]: allocation failed at cycle %u: %s\n",
                             backend_tag, c, err.c_str());
                return false;
            }
            const T1MeshHandle mh = r.mesh_handle(mid);
            const T1MeshHandle smh = r.mesh_handle(smid);
            const T1TextureHandle th = r.texture_handle(tid);

            RecorderT rec;
            rec.reset(kW, kH);
            rec.set_csm_enabled(false);
            rec.set_sscs_enabled(false);
            set_rec_cam(rec, make_camera(0.0f, 0.0f, 3.0f, 0.0f, 0.0f, 0.0f));
            const uint32_t poff = rec.push_skin_pose(pose8.data(), pose8.data(), 8u);
            AeFrameRecorderV3 v3 = rec.make_v3_table();
            const AeFrameInstance3DV3 i1 = make_inst(900u, mid, mat_id, -0.5f, 0.0f, 0.0f, T1_INVALID_INDEX, false);
            const AeFrameInstance3DV3 i2 = make_inst(901u, smid, mat_id, 0.5f, 0.0f, 0.0f, poff, false);
            v3.push_instance_3d(&rec, &i1);
            v3.push_instance_3d(&rec, &i2);
            T1FrameStats st{};
            if (!invoke_render_async(rec, st)) {
                std::fprintf(stderr, "FAIL[%s Gate D6]: render failed at cycle %u\n", backend_tag, c);
                return false;
            }
            if (!r.unload_mesh(mh, &err) || !r.unregister_skinned_mesh(smh, &err) || !r.unload_texture(th, &err)) {
                std::fprintf(stderr, "FAIL[%s Gate D6]: unload failed at cycle %u: %s\n", backend_tag, c, err.c_str());
                return false;
            }
        }
        if (!render_empty_frames(4)) return false;
        r.reclaim_deferred_resources(true);
        const T1AssetLifecycleStats after = r.asset_lifecycle_stats();
        if (after.pending_deferred_reclaims != 0u ||
            after.live_static_meshes != base.live_static_meshes ||
            after.live_skinned_meshes != base.live_skinned_meshes ||
            after.live_material_textures != base.live_material_textures ||
            after.vbo_used_verts != base.vbo_used_verts ||
            after.ibo_used_indices != base.ibo_used_indices ||
            after.skin_bind_used_verts != base.skin_bind_used_verts ||
            after.skin_prev_used_verts != base.skin_prev_used_verts ||
            after.morph_delta_used_elems != base.morph_delta_used_elems) {
            std::fprintf(stderr,
                         "FAIL[%s Gate D6]: steady-state leak after %u cycles! "
                         "pending=%u live(s=%u/%u sk=%u/%u tx=%u/%u) vbo=%u/%u ibo=%u/%u skin=%u/%u\n",
                         backend_tag, kCycles, after.pending_deferred_reclaims,
                         after.live_static_meshes, base.live_static_meshes,
                         after.live_skinned_meshes, base.live_skinned_meshes,
                         after.live_material_textures, base.live_material_textures,
                         after.vbo_used_verts, base.vbo_used_verts,
                         after.ibo_used_indices, base.ibo_used_indices,
                         after.skin_bind_used_verts, base.skin_bind_used_verts);
            return false;
        }
        std::printf("[PASS %s Gate D6] load_unload_1000_no_growth: %u cycles -> 0 steady-state growth "
                    "(vbo=%u ibo=%u skin=%u reclaimed=%llu)\n",
                    backend_tag, kCycles, after.vbo_used_verts, after.ibo_used_indices,
                    after.skin_bind_used_verts, static_cast<unsigned long long>(after.total_deferred_reclaimed));
    }

#if defined(__APPLE__)
    // D7 (Metal): Verify 65,536 morph weight capacity parity (> old 16,384 cap!)
    {
        std::string err;
        const Skin8MeshData tiny_quad = make_skinned8_panel(0.2f, 0.2f, 1u, 1u, false); // 4 verts
        const uint32_t vcnt = static_cast<uint32_t>(tiny_quad.verts.size());
        const uint32_t base_sm = r.register_skinned_mesh_8(
            tiny_quad.verts.data(), vcnt,
            tiny_quad.indices.data(), static_cast<uint32_t>(tiny_quad.indices.size()), 1u, &err);
        if (base_sm == T1_INVALID_INDEX) return false;
        std::vector<T1MorphTargetDesc> mtargets(T1_MAX_MORPH_TARGETS);
        for (uint32_t t = 0u; t < T1_MAX_MORPH_TARGETS; ++t) {
            mtargets[t].name = "mt_" + std::to_string(t);
            mtargets[t].deltas.resize(vcnt);
            if (t == 0u) {
                for (uint32_t vi = 0u; vi < vcnt; ++vi) mtargets[t].deltas[vi].delta_pos[0] = 1.0f;
            }
        }
        if (!r.set_mesh_morph_targets(base_sm, mtargets.data(), T1_MAX_MORPH_TARGETS, &err)) {
            std::fprintf(stderr, "FAIL[Metal Gate D7]: set_mesh_morph_targets(64) failed: %s\n", err.c_str());
            return false;
        }
        // Clone 150 skinned mesh slots: 150 * 64 * 2 (curr+prev) = 19,200 floats > old 16,384 cap!
        std::vector<T1MeshHandle> cloned;
        cloned.reserve(150u);
        uint32_t last_clone = base_sm;
        for (uint32_t k = 0u; k < 150u; ++k) {
            const uint32_t cid = r.clone_skinned_mesh_slot(base_sm, &err);
            if (cid == T1_INVALID_INDEX) {
                std::fprintf(stderr, "FAIL[Metal Gate D7]: clone_skinned_mesh_slot %u failed: %s\n", k, err.c_str());
                return false;
            }
            cloned.push_back(r.mesh_handle(cid));
            last_clone = cid;
        }
        const T1DualQuat id_bone = make_dq(0, 1, 0, 0.0f, 0, 0, 0, 1.0f);
        std::vector<float> w64(T1_MAX_MORPH_TARGETS, 0.0f);
        w64[0] = 1.0f;
        // Render 2 frames so curr + prev morph weights exceed 16,384 floats
        for (int f = 0; f < 2; ++f) {
            RecorderT rec;
            rec.reset(kW, kH);
            rec.set_csm_enabled(false);
            rec.set_sscs_enabled(false);
            set_rec_cam(rec, make_camera(0.0f, 0.0f, 4.0f, 0.0f, 0.0f, 0.0f));
            const uint32_t poff = rec.push_skin_pose(&id_bone, &id_bone, 1u);
            rec.set_skinned_morph_weights(last_clone, std::span<const float>(w64.data(), w64.size()));
            AeFrameRecorderV3 v3 = rec.make_v3_table();
            const AeFrameInstance3DV3 inst = make_inst(950u, last_clone, mat_id, 0.0f, 0.0f, 0.0f, poff, false);
            v3.push_instance_3d(&rec, &inst);
            T1ReadbackData rb{};
            T1FrameStats st{};
            if (!invoke_render_sync(rec, st, rb)) return false;
        }
        std::vector<ReifyVertex> skinned_out;
        if (!r.readback_skinned_vertices(last_clone, skinned_out) || skinned_out.size() != vcnt) {
            std::fprintf(stderr, "FAIL[Metal Gate D7]: readback_skinned_vertices failed\n");
            return false;
        }
        const float dx = skinned_out[0].pos[0] - tiny_quad.verts[0].pos_u[0];
        if (std::fabs(dx - 1.0f) > 0.05f) {
            std::fprintf(stderr, "FAIL[Metal Gate D7]: 150th cloned 64-target mesh did not receive morph weights beyond 16,384 cap (dx=%.4f)\n", dx);
            return false;
        }
        for (const auto& ch : cloned) (void)r.unregister_skinned_mesh(ch, &err);
        (void)r.unregister_skinned_mesh(r.mesh_handle(base_sm), &err);
        if (!render_empty_frames(4)) return false;
        r.reclaim_deferred_resources(true);
        std::printf("[PASS Metal Gate D7] 65,536 morph weight capacity parity verified (19,200 weights active, dx=%.3f)\n", dx);
    }
#endif

    // D8a: Unloading a skinned base before a live clone MUST preserve shared bind/IBO/morph GPU slices
    //      until the last clone is unloaded, then reclaim every slice cleanly with 0 steady-state growth.
    {
        r.reclaim_deferred_resources(true);
        const T1AssetLifecycleStats base_st = r.asset_lifecycle_stats();
        std::string err;

        Skin8MeshData mesh_a = make_skinned8_panel(0.4f, 0.4f, 2u, 2u, false);
        for (auto& v : mesh_a.verts) v.pos_u[0] += 0.25f;
        Skin8MeshData mesh_b = make_skinned8_panel(0.4f, 0.4f, 2u, 2u, false);
        for (auto& v : mesh_b.verts) v.pos_u[0] -= 3.0f;
        const uint32_t vcnt = static_cast<uint32_t>(mesh_a.verts.size());

        const uint32_t id_a = r.register_skinned_mesh_8(
            mesh_a.verts.data(), vcnt,
            mesh_a.indices.data(), static_cast<uint32_t>(mesh_a.indices.size()), 1u, &err);
        if (id_a == T1_INVALID_INDEX) {
            std::fprintf(stderr, "FAIL[%s Gate D8a]: register base A failed: %s\n", backend_tag, err.c_str());
            return false;
        }
        T1MorphTargetDesc mt_a{};
        mt_a.name = "mt_a";
        mt_a.deltas.resize(vcnt);
        for (uint32_t i = 0u; i < vcnt; ++i) mt_a.deltas[i].delta_pos[0] = 1.0f;
        if (!r.set_mesh_morph_targets(id_a, &mt_a, 1u, &err)) {
            std::fprintf(stderr, "FAIL[%s Gate D8a]: set_mesh_morph_targets(A) failed: %s\n", backend_tag, err.c_str());
            return false;
        }

        const uint32_t id_clone = r.clone_skinned_mesh_slot(id_a, &err);
        if (id_clone == T1_INVALID_INDEX) {
            std::fprintf(stderr, "FAIL[%s Gate D8a]: clone_skinned_mesh_slot(A) failed: %s\n", backend_tag, err.c_str());
            return false;
        }
        const T1MeshHandle h_a     = r.mesh_handle(id_a);
        const T1MeshHandle h_clone = r.mesh_handle(id_clone);

        // Unload base A BEFORE clone and drain deferred reclaims completely
        if (!r.unload_mesh(h_a, &err)) {
            std::fprintf(stderr, "FAIL[%s Gate D8a]: unload base A failed: %s\n", backend_tag, err.c_str());
            return false;
        }
        if (!render_empty_frames(4)) return false;
        r.reclaim_deferred_resources(true);

        const T1AssetLifecycleStats mid_st = r.asset_lifecycle_stats();
        if (mid_st.skin_bind_used_verts <= base_st.skin_bind_used_verts ||
            mid_st.ibo_used_indices <= base_st.ibo_used_indices ||
            mid_st.morph_delta_used_elems <= base_st.morph_delta_used_elems) {
            std::fprintf(stderr,
                         "FAIL[%s Gate D8a]: base unload prematurely reclaimed shared clone slices! "
                         "bind=%u/%u ibo=%u/%u morph=%u/%u\n",
                         backend_tag, mid_st.skin_bind_used_verts, base_st.skin_bind_used_verts,
                         mid_st.ibo_used_indices, base_st.ibo_used_indices,
                         mid_st.morph_delta_used_elems, base_st.morph_delta_used_elems);
            return false;
        }

        // Register equally sized mesh B + morph target M_B: must NOT overwrite clone's shared slices
        const uint32_t id_b = r.register_skinned_mesh_8(
            mesh_b.verts.data(), vcnt,
            mesh_b.indices.data(), static_cast<uint32_t>(mesh_b.indices.size()), 1u, &err);
        if (id_b == T1_INVALID_INDEX) return false;
        T1MorphTargetDesc mt_b{};
        mt_b.name = "mt_b";
        mt_b.deltas.resize(vcnt);
        for (uint32_t i = 0u; i < vcnt; ++i) mt_b.deltas[i].delta_pos[0] = -4.0f;
        if (!r.set_mesh_morph_targets(id_b, &mt_b, 1u, &err)) return false;
        const T1MeshHandle h_b = r.mesh_handle(id_b);

        // Render clone with morph weight 1.0 and verify skinned vertices still match A + M_A
        const T1DualQuat id_bone = make_dq(0, 1, 0, 0.0f, 0, 0, 0, 1.0f);
        const float w1 = 1.0f;
        RecorderT rec;
        rec.reset(kW, kH);
        rec.set_csm_enabled(false);
        rec.set_sscs_enabled(false);
        set_rec_cam(rec, make_camera(0.0f, 0.0f, 4.0f, 0.0f, 0.0f, 0.0f));
        const uint32_t poff = rec.push_skin_pose(&id_bone, &id_bone, 1u);
        rec.set_skinned_morph_weights(id_clone, std::span<const float>(&w1, 1u));
        AeFrameRecorderV3 v3 = rec.make_v3_table();
        const AeFrameInstance3DV3 inst = make_inst(960u, id_clone, mat_id, 0.0f, 0.0f, 0.0f, poff, false);
        v3.push_instance_3d(&rec, &inst);
        T1ReadbackData rb{};
        T1FrameStats st{};
        if (!invoke_render_sync(rec, st, rb) || st.nan_inf_count != 0u) {
            std::fprintf(stderr, "FAIL[%s Gate D8a]: render clone after base unload failed\n", backend_tag);
            return false;
        }
        std::vector<ReifyVertex> out_v;
        if (!r.readback_skinned_vertices(id_clone, out_v) || out_v.size() != vcnt) {
            std::fprintf(stderr, "FAIL[%s Gate D8a]: readback_skinned_vertices(clone) failed\n", backend_tag);
            return false;
        }
        const float expect_x = mesh_a.verts[0].pos_u[0] + 1.0f;
        if (std::fabs(out_v[0].pos[0] - expect_x) > 0.05f) {
            std::fprintf(stderr, "FAIL[%s Gate D8a]: clone geometry/morph corrupted after base unload (got=%.4f expect=%.4f)\n",
                         backend_tag, out_v[0].pos[0], expect_x);
            return false;
        }

        if (!r.unload_mesh(h_clone, &err) || !r.unload_mesh(h_b, &err)) return false;
        if (!render_empty_frames(4)) return false;
        r.reclaim_deferred_resources(true);
        const T1AssetLifecycleStats end_st = r.asset_lifecycle_stats();
        if (end_st.pending_deferred_reclaims != 0u ||
            end_st.vbo_used_verts != base_st.vbo_used_verts ||
            end_st.ibo_used_indices != base_st.ibo_used_indices ||
            end_st.skin_bind_used_verts != base_st.skin_bind_used_verts ||
            end_st.skin_prev_used_verts != base_st.skin_prev_used_verts ||
            end_st.morph_delta_used_elems != base_st.morph_delta_used_elems) {
            std::fprintf(stderr, "FAIL[%s Gate D8a]: slices not reclaimed after clone+B unload\n", backend_tag);
            return false;
        }
        std::printf("[PASS %s Gate D8a] skinned base unload preserves live clone slices, then reclaims cleanly\n", backend_tag);
    }

    // D8b: Replacing or clearing morph targets on a skinned base MUST NOT free a live clone's shared morph slice.
    {
        r.reclaim_deferred_resources(true);
        const T1AssetLifecycleStats base_st = r.asset_lifecycle_stats();
        std::string err;

        const Skin8MeshData panel = make_skinned8_panel(0.4f, 0.4f, 2u, 2u, false);
        const uint32_t vcnt = static_cast<uint32_t>(panel.verts.size());
        const uint32_t id_a = r.register_skinned_mesh_8(
            panel.verts.data(), vcnt,
            panel.indices.data(), static_cast<uint32_t>(panel.indices.size()), 1u, &err);
        if (id_a == T1_INVALID_INDEX) return false;

        auto make_mt = [&](const char* name, float dx) {
            T1MorphTargetDesc mt{};
            mt.name = name;
            mt.deltas.resize(vcnt);
            for (uint32_t i = 0u; i < vcnt; ++i) mt.deltas[i].delta_pos[0] = dx;
            return mt;
        };
        const T1MorphTargetDesc m1      = make_mt("m1", +1.5f);
        const T1MorphTargetDesc m2      = make_mt("m2", -2.5f);
        const T1MorphTargetDesc m_decoy = make_mt("decoy", +9.0f);
        const T1MorphTargetDesc m_dec2  = make_mt("decoy2", -7.0f);

        if (!r.set_mesh_morph_targets(id_a, &m1, 1u, &err)) return false;
        const uint32_t id_clone = r.clone_skinned_mesh_slot(id_a, &err);
        if (id_clone == T1_INVALID_INDEX) return false;

        // Replace base's morph targets, drain reclaims, and allocate a decoy morph mesh
        if (!r.set_mesh_morph_targets(id_a, &m2, 1u, &err)) return false;
        if (!render_empty_frames(4)) return false;
        r.reclaim_deferred_resources(true);
        const uint32_t id_decoy = r.register_skinned_mesh_8(
            panel.verts.data(), vcnt,
            panel.indices.data(), static_cast<uint32_t>(panel.indices.size()), 1u, &err);
        if (id_decoy == T1_INVALID_INDEX || !r.set_mesh_morph_targets(id_decoy, &m_decoy, 1u, &err)) return false;

        const T1DualQuat id_bone = make_dq(0, 1, 0, 0.0f, 0, 0, 0, 1.0f);
        const float w1 = 1.0f;
        auto check_morph_dx = [&](uint32_t mid, uint32_t oid, float expect_dx, const char* phase) -> bool {
            RecorderT rec;
            rec.reset(kW, kH);
            rec.set_csm_enabled(false);
            rec.set_sscs_enabled(false);
            set_rec_cam(rec, make_camera(0.0f, 0.0f, 4.0f, 0.0f, 0.0f, 0.0f));
            const uint32_t poff = rec.push_skin_pose(&id_bone, &id_bone, 1u);
            rec.set_skinned_morph_weights(mid, std::span<const float>(&w1, 1u));
            AeFrameRecorderV3 v3 = rec.make_v3_table();
            const AeFrameInstance3DV3 inst = make_inst(oid, mid, mat_id, 0.0f, 0.0f, 0.0f, poff, false);
            v3.push_instance_3d(&rec, &inst);
            T1ReadbackData rb{};
            T1FrameStats st{};
            if (!invoke_render_sync(rec, st, rb) || st.nan_inf_count != 0u) return false;
            std::vector<ReifyVertex> out_v;
            if (!r.readback_skinned_vertices(mid, out_v) || out_v.size() != vcnt) return false;
            const float got_dx = out_v[0].pos[0] - panel.verts[0].pos_u[0];
            if (std::fabs(got_dx - expect_dx) > 0.05f) {
                std::fprintf(stderr, "FAIL[%s Gate D8b %s]: got_dx=%.4f expect_dx=%.4f\n",
                             backend_tag, phase, got_dx, expect_dx);
                return false;
            }
            return true;
        };

        if (!check_morph_dx(id_clone, 961u, +1.5f, "clone_after_base_replace") ||
            !check_morph_dx(id_a,     962u, -2.5f, "base_after_replace")) {
            return false;
        }

        // Now clear base's morph targets while clone is still live + allocate another decoy
        if (!r.set_mesh_morph_targets(id_a, nullptr, 0u, &err)) return false;
        if (!render_empty_frames(4)) return false;
        r.reclaim_deferred_resources(true);
        const uint32_t id_decoy2 = r.register_skinned_mesh_8(
            panel.verts.data(), vcnt,
            panel.indices.data(), static_cast<uint32_t>(panel.indices.size()), 1u, &err);
        if (id_decoy2 == T1_INVALID_INDEX || !r.set_mesh_morph_targets(id_decoy2, &m_dec2, 1u, &err)) return false;
        if (!check_morph_dx(id_clone, 963u, +1.5f, "clone_after_base_clear")) return false;

        if (!r.unload_mesh(r.mesh_handle(id_clone), &err) ||
            !r.unload_mesh(r.mesh_handle(id_a), &err) ||
            !r.unload_mesh(r.mesh_handle(id_decoy), &err) ||
            !r.unload_mesh(r.mesh_handle(id_decoy2), &err)) {
            return false;
        }
        if (!render_empty_frames(4)) return false;
        r.reclaim_deferred_resources(true);
        const T1AssetLifecycleStats end_st = r.asset_lifecycle_stats();
        if (end_st.pending_deferred_reclaims != 0u ||
            end_st.morph_delta_used_elems != base_st.morph_delta_used_elems ||
            end_st.vbo_used_verts != base_st.vbo_used_verts ||
            end_st.ibo_used_indices != base_st.ibo_used_indices ||
            end_st.skin_bind_used_verts != base_st.skin_bind_used_verts) {
            std::fprintf(stderr, "FAIL[%s Gate D8b]: morph/geom leak after cleanup (morph=%u/%u)\n",
                         backend_tag, end_st.morph_delta_used_elems, base_st.morph_delta_used_elems);
            return false;
        }
        std::printf("[PASS %s Gate D8b] base morph replace/clear preserves live clone morph slice\n", backend_tag);
    }

    // D8c: Clone-owned morph slices MUST be reclaimed when the clone is unloaded (0 unbounded growth across 64 cycles).
    {
        r.reclaim_deferred_resources(true);
        std::string err;
        const Skin8MeshData panel = make_skinned8_panel(0.3f, 0.3f, 2u, 2u, false);
        const uint32_t vcnt = static_cast<uint32_t>(panel.verts.size());
        const uint32_t id_base = r.register_skinned_mesh_8(
            panel.verts.data(), vcnt,
            panel.indices.data(), static_cast<uint32_t>(panel.indices.size()), 1u, &err);
        if (id_base == T1_INVALID_INDEX) return false;
        const T1MeshHandle h_base = r.mesh_handle(id_base);
        const T1AssetLifecycleStats base_st = r.asset_lifecycle_stats();

        T1MorphTargetDesc mt_clone{};
        mt_clone.name = "clone_mt";
        mt_clone.deltas.resize(vcnt);
        for (uint32_t i = 0u; i < vcnt; ++i) mt_clone.deltas[i].delta_pos[1] = 0.5f;
        const T1DualQuat id_bone = make_dq(0, 1, 0, 0.0f, 0, 0, 0, 1.0f);
        const float w1 = 1.0f;

        constexpr uint32_t kCloneCycles = 64u;
        for (uint32_t c = 0u; c < kCloneCycles; ++c) {
            const uint32_t cid = r.clone_skinned_mesh_slot(id_base, &err);
            if (cid == T1_INVALID_INDEX) {
                std::fprintf(stderr, "FAIL[%s Gate D8c]: clone failed at cycle %u: %s\n", backend_tag, c, err.c_str());
                return false;
            }
            if (!r.set_mesh_morph_targets(cid, &mt_clone, 1u, &err)) {
                std::fprintf(stderr, "FAIL[%s Gate D8c]: set_mesh_morph_targets(clone) failed at cycle %u: %s\n",
                             backend_tag, c, err.c_str());
                return false;
            }
            RecorderT rec;
            rec.reset(kW, kH);
            rec.set_csm_enabled(false);
            rec.set_sscs_enabled(false);
            set_rec_cam(rec, make_camera(0.0f, 0.0f, 4.0f, 0.0f, 0.0f, 0.0f));
            const uint32_t poff = rec.push_skin_pose(&id_bone, &id_bone, 1u);
            rec.set_skinned_morph_weights(cid, std::span<const float>(&w1, 1u));
            AeFrameRecorderV3 v3 = rec.make_v3_table();
            const AeFrameInstance3DV3 inst = make_inst(970u, cid, mat_id, 0.0f, 0.0f, 0.0f, poff, false);
            v3.push_instance_3d(&rec, &inst);
            T1FrameStats st{};
            if (!invoke_render_async(rec, st)) return false;

            if (!r.unload_mesh(r.mesh_handle(cid), &err)) return false;
            if (!render_empty_frames(4)) return false;
            r.reclaim_deferred_resources(false);
        }
        r.reclaim_deferred_resources(true);
        const T1AssetLifecycleStats after_st = r.asset_lifecycle_stats();
        if (after_st.pending_deferred_reclaims != 0u ||
            after_st.morph_delta_used_elems != base_st.morph_delta_used_elems ||
            after_st.vbo_used_verts != base_st.vbo_used_verts ||
            after_st.skin_bind_used_verts != base_st.skin_bind_used_verts) {
            std::fprintf(stderr,
                         "FAIL[%s Gate D8c]: clone-owned morph slice leaked over %u cycles (morph=%u/%u vbo=%u/%u)\n",
                         backend_tag, kCloneCycles, after_st.morph_delta_used_elems, base_st.morph_delta_used_elems,
                         after_st.vbo_used_verts, base_st.vbo_used_verts);
            return false;
        }
        if (!r.unload_mesh(h_base, &err)) return false;
        if (!render_empty_frames(4)) return false;
        r.reclaim_deferred_resources(true);
        std::printf("[PASS %s Gate D8c] clone-owned morph slice reclaimed cleanly across %u cycles (morph=%u)\n",
                    backend_tag, kCloneCycles, after_st.morph_delta_used_elems);
    }

    // D8d: Rejected strict_submission frame MUST NOT mutate instance_prev_generation or consume velocity cuts.
    {
        std::string err;
        const uint32_t mid = r.register_static_mesh(
            box_a.verts.data(), static_cast<uint32_t>(box_a.verts.size()),
            box_a.indices.data(), static_cast<uint32_t>(box_a.indices.size()), &err);
        const T1MeshHandle mh = r.mesh_handle(mid);
#if defined(__APPLE__)
        r.reset_taa_history();
#else
        r.reset_temporal_history();
#endif
        r.set_strict_submission(true);

        // Frame 1 (valid): register (id=777, gen=1)
        {
            RecorderT rec;
            rec.reset(kW, kH);
            rec.set_csm_enabled(false);
            rec.set_sscs_enabled(false);
            set_rec_cam(rec, make_camera(0.0f, 0.0f, 3.0f, 0.0f, 0.0f, 0.0f));
            AeFrameInstance3DV3 inst = make_inst(777u, mid, mat_id, 0.0f, 0.0f, 0.0f);
            inst.generation = 1u;
            AeFrameRecorderV3 v3 = rec.make_v3_table();
            v3.push_instance_3d(&rec, &inst);
            T1FrameStats st{};
            if (!invoke_render_async(rec, st)) {
                r.set_strict_submission(false);
                std::fprintf(stderr, "FAIL[%s Gate D8d]: frame 1 unexpectedly failed\n", backend_tag);
                return false;
            }
        }
        const uint64_t cuts_after_f1 = r.velocity_cut_count();

        // Frame 2 (INVALID): valid bumped-generation (id=777, gen=2) PLUS an invalid instance (mesh_id=999999)
        {
            RecorderT rec;
            rec.reset(kW, kH);
            rec.set_csm_enabled(false);
            rec.set_sscs_enabled(false);
            set_rec_cam(rec, make_camera(0.0f, 0.0f, 3.0f, 0.0f, 0.0f, 0.0f));
            AeFrameInstance3DV3 inst_ok = make_inst(777u, mid, mat_id, 0.5f, 0.0f, 0.0f);
            inst_ok.generation = 2u;
            AeFrameInstance3DV3 inst_bad = make_inst(778u, 999999u, mat_id, 0.0f, 0.0f, 0.0f);
            inst_bad.generation = 1u;
            AeFrameRecorderV3 v3 = rec.make_v3_table();
            v3.push_instance_3d(&rec, &inst_ok);
            v3.push_instance_3d(&rec, &inst_bad);
            T1FrameStats st{};
            if (invoke_render_async(rec, st)) {
                r.set_strict_submission(false);
                std::fprintf(stderr, "FAIL[%s Gate D8d]: invalid strict frame was not rejected\n", backend_tag);
                return false;
            }
        }
        const uint64_t cuts_after_reject = r.velocity_cut_count();
        if (cuts_after_reject != cuts_after_f1) {
            r.set_strict_submission(false);
            std::fprintf(stderr, "FAIL[%s Gate D8d]: rejected strict frame mutated velocity_cut_count (%llu -> %llu)\n",
                         backend_tag, static_cast<unsigned long long>(cuts_after_f1),
                         static_cast<unsigned long long>(cuts_after_reject));
            return false;
        }

        // Resubmit corrected Frame 2 (ONLY id=777, gen=2): MUST now apply the velocity cut (+1)!
        {
            RecorderT rec;
            rec.reset(kW, kH);
            rec.set_csm_enabled(false);
            rec.set_sscs_enabled(false);
            set_rec_cam(rec, make_camera(0.0f, 0.0f, 3.0f, 0.0f, 0.0f, 0.0f));
            AeFrameInstance3DV3 inst_ok = make_inst(777u, mid, mat_id, 0.5f, 0.0f, 0.0f);
            inst_ok.generation = 2u;
            AeFrameRecorderV3 v3 = rec.make_v3_table();
            v3.push_instance_3d(&rec, &inst_ok);
            T1FrameStats st{};
            if (!invoke_render_async(rec, st)) {
                r.set_strict_submission(false);
                std::fprintf(stderr, "FAIL[%s Gate D8d]: corrected frame 2 unexpectedly failed\n", backend_tag);
                return false;
            }
        }
        r.set_strict_submission(false);
        const uint64_t cuts_after_accept = r.velocity_cut_count();
        if (cuts_after_accept != cuts_after_f1 + 1u) {
            std::fprintf(stderr, "FAIL[%s Gate D8d]: resubmitted frame 2 lost velocity cut (%llu -> %llu)\n",
                         backend_tag, static_cast<unsigned long long>(cuts_after_f1),
                         static_cast<unsigned long long>(cuts_after_accept));
            return false;
        }
        if (!r.unload_mesh(mh, &err)) return false;
        if (!render_empty_frames(4)) return false;
        r.reclaim_deferred_resources(true);
        std::printf("[PASS %s Gate D8d] rejected strict_submission frame preserves generation history & velocity cut\n",
                    backend_tag);
    }

    return true;
}

#if !defined(__APPLE__)
// =========================================================================
// Gate C (Linux Vulkan): Custom GLSL Material Shaders (SurfacePbr / UnlitColor / CustomBsdf)
// + Extended Full-Screen Post-Process (eval_custom_fullscreen_ex sampling local_shadow_atlas)
// + Unmodified Crisp 2D UI Overlay + Fail-Closed Invalid GLSL Diagnostics
// =========================================================================
bool run_gate_c_vulkan(T1Renderer& r) {
    // C1: Fail-closed invalid GLSL compilation
    {
        T1CustomMaterialShaderDesc bad{};
        bad.glsl_source = "THIS IS INVALID GLSL SYNTAX @@@;";
        std::string err;
        r.clear_last_error();
        if (r.set_custom_material_shader(1u, bad, &err) || err.empty() || r.last_error().empty() ||
            r.has_custom_material_shader(1u)) {
            std::fprintf(stderr, "FAIL[Vulkan Gate C1]: invalid custom material GLSL did not fail closed cleanly\n");
            return false;
        }
        T1CustomFullscreenPassDesc bad_fs{};
        bad_fs.glsl_source = "BROKEN FULLSCREEN GLSL !!!";
        err.clear();
        r.clear_last_error();
        if (r.set_custom_fullscreen_pass(bad_fs, &err) || err.empty() || r.last_error().empty() ||
            r.has_custom_fullscreen_pass()) {
            std::fprintf(stderr, "FAIL[Vulkan Gate C1]: invalid custom fullscreen GLSL did not fail closed cleanly\n");
            return false;
        }
        std::printf("[PASS Vulkan Gate C1] Fail-closed GLSL diagnostics verified\n");
    }

    // C2: Register SurfacePbr (slot 1), UnlitColor (slot 2), CustomBsdf (slot 3)
    std::string err;
    {
        T1CustomMaterialShaderDesc d1{};
        d1.mode        = T1CustomMaterialMode::SurfacePbr;
        d1.label       = "vk_custom_pbr";
        d1.glsl_source = R"GLSL(
T1CustomSurface eval_custom_surface(T1CustomVertexIn vin, T1FrameUbo ubo,
                                    T1CustomUserParams params, sampler2D custom_tex) {
    T1CustomSurface s = t1_default_custom_surface();
    s.albedo    = params.user_params[0].rgb;
    s.normal    = vin.world_normal;
    s.roughness = 0.45;
    s.metallic  = 0.0;
    s.ao        = 1.0;
    return s;
}
)GLSL";
        if (!r.set_custom_material_shader(1u, d1, &err) || !r.has_custom_material_shader(1u)) {
            std::fprintf(stderr, "FAIL[Vulkan Gate C2]: slot 1 SurfacePbr failed: %s\n", err.c_str());
            return false;
        }
    }
    {
        T1CustomMaterialShaderDesc d2{};
        d2.mode        = T1CustomMaterialMode::UnlitColor;
        d2.label       = "vk_custom_unlit";
        d2.glsl_source = R"GLSL(
T1CustomSurface eval_custom_surface(T1CustomVertexIn vin, T1FrameUbo ubo,
                                    T1CustomUserParams params, sampler2D custom_tex) {
    T1CustomSurface s = t1_default_custom_surface();
    s.albedo = params.user_params[0].rgb;
    return s;
}
)GLSL";
        if (!r.set_custom_material_shader(2u, d2, &err) || !r.has_custom_material_shader(2u)) {
            std::fprintf(stderr, "FAIL[Vulkan Gate C2]: slot 2 UnlitColor failed: %s\n", err.c_str());
            return false;
        }
    }
    {
        T1CustomMaterialShaderDesc d3{};
        d3.mode        = T1CustomMaterialMode::CustomBsdf;
        d3.label       = "vk_custom_bsdf_sss";
        d3.glsl_source = R"GLSL(
T1CustomSurface eval_custom_surface(T1CustomVertexIn vin, T1FrameUbo ubo,
                                    T1CustomUserParams params, sampler2D custom_tex) {
    T1CustomSurface s = t1_default_custom_surface();
    s.albedo           = vec3(0.20, 0.75, 0.90);
    s.subsurface_color = vec3(0.95, 0.15, 0.05);
    s.normal           = vin.world_normal;
    s.roughness        = 0.35;
    s.ao               = 1.0;
    return s;
}
vec3 eval_custom_bsdf(T1CustomVertexIn vin, T1CustomSurface s, T1LightSample light,
                      vec3 V, T1FrameUbo ubo, T1CustomUserParams params) {
    float ndl = max(dot(s.normal, light.L), 0.0);
    vec3 direct = s.albedo * (ndl * light.shadow_vis) * light.radiance;
    // Subsurface transmission through occluder using physical light.thickness_m when shadowed!
    float trans = (1.0 - light.shadow_vis) * step(0.02, light.thickness_m) * exp(-light.thickness_m * 0.8);
    vec3 sss = s.subsurface_color * (trans * 2.5) * light.radiance;
    return direct + sss;
}
)GLSL";
        if (!r.set_custom_material_shader(3u, d3, &err) || !r.has_custom_material_shader(3u)) {
            std::fprintf(stderr, "FAIL[Vulkan Gate C2]: slot 3 CustomBsdf failed: %s\n", err.c_str());
            return false;
        }
    }

    const SimpleMesh box = make_box_mesh(0.45f, 0.65f, 0.06f);
    const uint32_t box_mesh = r.register_static_mesh(
        box.verts.data(), static_cast<uint32_t>(box.verts.size()),
        box.indices.data(), static_cast<uint32_t>(box.indices.size()));
    const SimpleMesh blocker = make_box_mesh(0.15f, 0.75f, 0.04f);
    const uint32_t blocker_mesh = r.register_static_mesh(
        blocker.verts.data(), static_cast<uint32_t>(blocker.verts.size()),
        blocker.indices.data(), static_cast<uint32_t>(blocker.indices.size()));

    T1PbrMaterial m_pbr{};   m_pbr.custom_shader_slot = 1u;
    T1PbrMaterial m_unlit{}; m_unlit.custom_shader_slot = 2u;
    T1PbrMaterial m_bsdf{};  m_bsdf.custom_shader_slot = 3u;
    T1PbrMaterial m_blk{};   m_blk.base_color_factor[0] = 0.2f; m_blk.base_color_factor[1] = 0.2f; m_blk.base_color_factor[2] = 0.2f;

    const uint32_t id_pbr   = r.register_material(m_pbr);
    const uint32_t id_unlit = r.register_material(m_unlit);
    const uint32_t id_bsdf  = r.register_material(m_bsdf);
    const uint32_t id_blk   = r.register_material(m_blk);

    const float pbr_col[4]   = {0.05f, 0.90f, 0.15f, 1.0f}; // vivid green
    const float unlit_col[4] = {0.95f, 0.10f, 0.85f, 1.0f}; // vivid magenta
    r.set_material_custom_params(id_pbr, pbr_col, sizeof(pbr_col));
    r.set_material_custom_params(id_unlit, unlit_col, sizeof(unlit_col));

    auto build_custom_scene = [&](T1FrameRecorder& rec, bool add_ui) {
        rec.reset(kW, kH);
        rec.set_atmosphere(T1SceneAtmosphere{});
        rec.set_csm_enabled(false);
        rec.set_sscs_enabled(false);
        rec.set_camera_override(make_camera(0.0f, 0.0f, 3.8f, 0.0f, 0.0f, 0.0f));

        // Left: SurfacePbr (green), Center: UnlitColor (magenta), Right: CustomBsdf (cyan lit + red SSS in shadow!)
        AeFrameRecorderV3 v3 = rec.make_v3_table();
        const AeFrameInstance3DV3 i1 = make_inst(101u, box_mesh, id_pbr,   -1.20f, 0.0f, 0.0f, T1_INVALID_INDEX, true);
        const AeFrameInstance3DV3 i2 = make_inst(102u, box_mesh, id_unlit,  0.00f, 0.0f, 0.0f, T1_INVALID_INDEX, false);
        const AeFrameInstance3DV3 i3 = make_inst(103u, box_mesh, id_bsdf,   1.20f, 0.0f, 0.0f, T1_INVALID_INDEX, false);
        const AeFrameInstance3DV3 i4 = make_inst(104u, blocker_mesh, id_blk, 0.45f, 0.0f, 0.80f, T1_INVALID_INDEX, true);
        v3.push_instance_3d(&rec, &i1);
        v3.push_instance_3d(&rec, &i2);
        v3.push_instance_3d(&rec, &i3);
        v3.push_instance_3d(&rec, &i4);

        AeFrameLightV3 lgt{};
        lgt.light_type  = 1u;
        lgt.position[0] = -1.2f; lgt.position[1] = 0.2f; lgt.position[2] = 2.2f;
        lgt.color[0]    = 1.0f; lgt.color[1]    = 1.0f; lgt.color[2]    = 1.0f;
        lgt.intensity   = 30.0f;
        lgt.range       = 15.0f;
        lgt.radius      = 0.04f;
        rec.push_light(lgt, true);

        if (add_ui) {
            // Crisp 2D UI solid rect at top-left [16..96, 16..72] in exact RGB (224, 32, 0)
            T1UiDrawCmdGpu ui{};
            ui.kind        = T1_UI_CMD_RECT;
            ui.texture_id  = 0u;
            ui.color_rgba8 = (255u << 24u) | (0u << 16u) | (32u << 8u) | 224u; // 0xAABBGGRR -> (224, 32, 0, 255)
            ui.rect[0]     = 16.0f; ui.rect[1] = 16.0f; ui.rect[2] = 80.0f; ui.rect[3] = 56.0f;
            ui.uv_rect[0]  = 0.0f;  ui.uv_rect[1] = 0.0f; ui.uv_rect[2] = 1.0f; ui.uv_rect[3] = 1.0f;
            rec.push_ui_cmd(ui);
        }
    };

    T1FrameRecorder rec;
    build_custom_scene(rec, false);
    T1ReadbackData rb_mat{};
    T1FrameStats st_mat{};
    if (!r.render_frame(rec, true, false, st_mat, &rb_mat) || st_mat.nan_inf_count != 0u) {
        std::fprintf(stderr, "FAIL[Vulkan Gate C2]: custom material render failed (nan=%u)\n", st_mat.nan_inf_count);
        return false;
    }

    // Verify SurfacePbr (101) is vividly green, UnlitColor (102) is vividly magenta,
    // and CustomBsdf (103) has BOTH cyan lit pixels AND warm red subsurface-transmitted shadow pixels!
    double pbr_r = 0, pbr_g = 0, pbr_b = 0; uint32_t pbr_n = 0;
    double unl_r = 0, unl_g = 0, unl_b = 0; uint32_t unl_n = 0;
    uint32_t bsdf_lit_cyan = 0u, bsdf_sss_red = 0u;
    for (uint32_t i = 0u; i < kW * kH; ++i) {
        const uint32_t oid = rb_mat.object_id[i] & 0x00FFFFFFu;
        const uint8_t cr = rb_mat.rgba8[i * 4 + 0];
        const uint8_t cg = rb_mat.rgba8[i * 4 + 1];
        const uint8_t cb = rb_mat.rgba8[i * 4 + 2];
        if (oid == 101u) { pbr_r += cr; pbr_g += cg; pbr_b += cb; ++pbr_n; }
        else if (oid == 102u) { unl_r += cr; unl_g += cg; unl_b += cb; ++unl_n; }
        else if (oid == 103u) {
            if (cb > 100 && cg > 80 && cr < cg) ++bsdf_lit_cyan;
            if (cr > 80 && cr > cb + 30 && cr > cg + 20) ++bsdf_sss_red;
        }
    }
    if (pbr_n < 100u || (pbr_g / pbr_n) < (pbr_r / pbr_n) + 50.0) {
        std::fprintf(stderr, "FAIL[Vulkan Gate C2]: Slot 1 SurfacePbr green response invalid (n=%u rgb=%.1f,%.1f,%.1f)\n",
                     pbr_n, pbr_n ? pbr_r / pbr_n : 0.0, pbr_n ? pbr_g / pbr_n : 0.0, pbr_n ? pbr_b / pbr_n : 0.0);
        return false;
    }
    if (unl_n < 100u || (unl_r / unl_n) < 120.0 || (unl_b / unl_n) < 110.0 || (unl_g / unl_n) > 100.0) {
        std::fprintf(stderr, "FAIL[Vulkan Gate C2]: Slot 2 UnlitColor magenta response invalid (n=%u rgb=%.1f,%.1f,%.1f)\n",
                     unl_n, unl_n ? unl_r / unl_n : 0.0, unl_n ? unl_g / unl_n : 0.0, unl_n ? unl_b / unl_n : 0.0);
        return false;
    }
    if (bsdf_lit_cyan < 50u || bsdf_sss_red < 30u) {
        std::fprintf(stderr, "FAIL[Vulkan Gate C2]: Slot 3 CustomBsdf shadow_vis/thickness_m response invalid (lit_cyan=%u, sss_red=%u)\n",
                     bsdf_lit_cyan, bsdf_sss_red);
        return false;
    }
    std::printf("[PASS Vulkan Gate C2] Custom GLSL SurfacePbr (n=%u) + UnlitColor (n=%u) + CustomBsdf (cyan=%u, sss_red=%u)\n",
                pbr_n, unl_n, bsdf_lit_cyan, bsdf_sss_red);

    // C3: Extended Full-Screen Post-Process (eval_custom_fullscreen_ex sampling local_shadow_atlas)
    //     + Crisp Unmodified 2D UI Overlay (both PostTonemapBeforeUi & PreTonemapHdr!)
    for (int stage_i = 0; stage_i < 2; ++stage_i) {
        T1CustomFullscreenPassDesc fsd{};
        fsd.stage = (stage_i == 0) ? T1CustomFullscreenStage::PostTonemapBeforeUi
                                   : T1CustomFullscreenStage::PreTonemapHdr;
        fsd.use_extended_context = true;
        fsd.label                = (stage_i == 0) ? "vk_fs_ex_ldr" : "vk_fs_ex_hdr";
        fsd.glsl_source = R"GLSL(
vec4 eval_custom_fullscreen_ex(T1FullscreenContext ctx, T1FrameUbo ubo, T1CustomUserParams params) {
    vec3 src = texture(source_color, ctx.uv).rgb;
    float d  = texture(depth_tex, ctx.uv).r;
    float atlas_hit = 0.0;
    if (ctx.local_shadow_view_count > 0u) {
        for (uint v = 0u; v < min(ctx.local_shadow_view_count, 6u); ++v) {
            vec4 rect = local_shadow_views[v].atlas_uv_rect;
            vec2 auv  = rect.xy + ctx.uv * rect.zw;
            float sd  = texture(local_shadow_atlas, auv).r;
            if (sd < 0.999) atlas_hit = 1.0;
        }
    }
    vec3 tint = params.user_params[0].rgb;
    vec3 out_rgb = src + tint * (0.25 + 0.20 * atlas_hit) + vec3(0.0, 0.0, 0.05 * step(0.001, d));
    return vec4(out_rgb, 1.0);
}
)GLSL";
        if (!r.set_custom_fullscreen_pass(fsd, &err) || !r.has_custom_fullscreen_pass()) {
            std::fprintf(stderr, "FAIL[Vulkan Gate C3]: set_custom_fullscreen_pass(stage=%d) failed: %s\n",
                         stage_i, err.c_str());
            return false;
        }
        const float fs_tint[4] = {0.0f, 0.15f, 0.55f, 1.0f};
        r.set_custom_fullscreen_params(fs_tint, sizeof(fs_tint));

        T1FrameRecorder rec_ui;
        build_custom_scene(rec_ui, true);
        T1ReadbackData rb_fs1{}, rb_fs2{};
        T1FrameStats st_fs1{}, st_fs2{};
        if (!r.render_frame(rec_ui, true, false, st_fs1, &rb_fs1) ||
            !r.render_frame(rec_ui, true, false, st_fs2, &rb_fs2)) {
            std::fprintf(stderr, "FAIL[Vulkan Gate C3]: fullscreen render_frame(stage=%d) failed\n", stage_i);
            return false;
        }
        if (st_fs1.nan_inf_count != 0u || st_fs1.frame_sha256 != st_fs2.frame_sha256) {
            std::fprintf(stderr, "FAIL[Vulkan Gate C3]: fullscreen stage=%d NaN=%u or non-deterministic\n",
                         stage_i, st_fs1.nan_inf_count);
            return false;
        }

        // Background 3D region (bottom-right corner) MUST show blue post-process boost (b > 25)
        const RoiRgb bg = sample_roi(rb_fs1.rgba8, kW, kH, kW - 32u, kH - 32u, 4u);
        if (bg.b < 25.0) {
            std::fprintf(stderr, "FAIL[Vulkan Gate C3]: stage=%d fullscreen tint not applied (bg rgb=%.1f,%.1f,%.1f)\n",
                         stage_i, bg.r, bg.g, bg.b);
            return false;
        }
        // 2D UI rect center (56, 44) MUST remain exact unmodified (224, 32, 0) +/- 1!
        const RoiRgb ui_px = sample_roi(rb_fs1.rgba8, kW, kH, 56u, 44u, 3u);
        if (std::fabs(ui_px.r - 224.0) > 1.5 || std::fabs(ui_px.g - 32.0) > 1.5 || std::fabs(ui_px.b - 0.0) > 1.5) {
            std::fprintf(stderr, "FAIL[Vulkan Gate C3]: stage=%d 2D UI corrupted by post-process (got %.1f,%.1f,%.1f)\n",
                         stage_i, ui_px.r, ui_px.g, ui_px.b);
            return false;
        }
        std::printf("[PASS Vulkan Gate C3 stage=%d] eval_custom_fullscreen_ex (bg_b=%.1f) + crisp 2D UI (%.1f,%.1f,%.1f), 0-bit sha256=%s\n",
                    stage_i, bg.b, ui_px.r, ui_px.g, ui_px.b, st_fs1.frame_sha256.substr(0, 16).c_str());
    }

    r.clear_custom_fullscreen_pass();
    r.clear_custom_material_shader(1u);
    r.clear_custom_material_shader(2u);
    r.clear_custom_material_shader(3u);
    if (r.has_custom_fullscreen_pass() || r.has_custom_material_shader(1u)) {
        std::fprintf(stderr, "FAIL[Vulkan Gate C]: clear_custom_* failed\n");
        return false;
    }
    return true;
}
#endif

} // namespace

int main() {
    if (!test_glb_skin8_and_morph_import()) {
        return 1;
    }

#if defined(__APPLE__)
    T1MetalRenderer r;
    T1MetalConfig cfg{};
    cfg.width                  = kW;
    cfg.height                 = kH;
    cfg.csm_resolution         = 512u;
    cfg.local_shadow_atlas_res = 2048u;
    cfg.max_vertices           = 65536u;
    cfg.max_indices            = 196608u;
    cfg.max_skin_bind_verts    = 16384u;
    cfg.max_instances          = 256u;
    cfg.max_meshes             = 256u;
    cfg.max_materials          = 64u;
    std::string err;
    if (!r.init(cfg, err)) {
        std::fprintf(stderr, "FAIL[Metal]: T1MetalRenderer::init failed: %s\n", err.c_str());
        return 1;
    }
    const bool ok_ab = run_gate_a_and_b<T1MetalRenderer, T1MetalFrameRecorder>(r, "Metal");
    const bool ok_d  = ok_ab ? run_gate_d_lifecycle<T1MetalRenderer, T1MetalFrameRecorder>(r, "Metal") : false;
    const uint32_t val_errs = r.validation_error_count();
    r.shutdown();
    const bool ok = ok_ab && ok_d && (val_errs == 0u);
    std::printf("ae_v012_skin8_morph_vkcustom_test (Metal): %s (validation_errors=%u)\n", ok ? "PASS" : "FAIL", val_errs);
    return ok ? 0 : 1;
#else
    T1VulkanDevice dev;
    T1DeviceConfig dcfg{};
    dcfg.app_name          = "ae_v012_skin8_morph_vkcustom_test";
    dcfg.enable_validation = (std::getenv("AE_VK_VALIDATION") != nullptr);
    dcfg.enable_swapchain  = false;
    dcfg.frames_in_flight  = 2u;
    std::string err;
    if (!dev.init(dcfg, err)) {
        std::fprintf(stderr, "FAIL[Vulkan]: T1VulkanDevice::init failed: %s\n", err.c_str());
        return 1;
    }

    T1Renderer r;
    T1RendererConfig cfg{};
    cfg.width                  = kW;
    cfg.height                 = kH;
    cfg.csm_resolution         = 512u;
    cfg.local_shadow_atlas_res = 2048u;
    cfg.max_tier               = QualityTier::T1;
    cfg.active_tier            = QualityTier::T1;
    cfg.max_vertices           = 65536u;
    cfg.max_indices            = 196608u;
    cfg.max_skin_bind_verts    = 16384u;
    cfg.max_instances          = 256u;
    cfg.max_meshes             = 256u;
    cfg.max_materials          = 64u;
    if (!r.init(dev, cfg, err)) {
        std::fprintf(stderr, "FAIL[Vulkan]: T1Renderer::init failed: %s\n", err.c_str());
        dev.shutdown();
        return 1;
    }

    const bool ok_ab = run_gate_a_and_b<T1Renderer, T1FrameRecorder>(r, "Vulkan");
    const bool ok_c  = ok_ab ? run_gate_c_vulkan(r) : false;
    const bool ok_d  = ok_c  ? run_gate_d_lifecycle<T1Renderer, T1FrameRecorder>(r, "Vulkan") : false;
    const uint32_t val_errs = dev.validation_error_count();
    r.shutdown();
    dev.shutdown();
    const bool ok = ok_ab && ok_c && ok_d && (val_errs == 0u);
    std::printf("ae_v012_skin8_morph_vkcustom_test (Vulkan): %s (validation_errors=%u)\n", ok ? "PASS" : "FAIL", val_errs);
    return ok ? 0 : 1;
#endif
}
