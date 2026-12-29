#include "ae/gfx/scene.hpp"
#include <meshoptimizer.h>
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <unordered_map>

namespace ae::gfx {
namespace {

constexpr float PI = 3.14159265358979323846f;

struct MeshBuilder {
    std::vector<GpuVertex> verts;
    std::vector<uint32_t>  tris;

    uint32_t add_vert(Vec3 p, Vec3 n, float u, float v, uint32_t mat) {
        Vec3 nn = norm3(n);
        Vec3 up = std::fabs(nn.y) < 0.9f ? Vec3{0, 1, 0} : Vec3{1, 0, 0};
        Vec3 t = norm3(cross3(up, nn));
        uint32_t idx = static_cast<uint32_t>(verts.size());
        verts.push_back(GpuVertex{p.x, p.y, p.z, u, nn.x, nn.y, nn.z, v, t.x, t.y, t.z, static_cast<float>(mat)});
        return idx;
    }

    void add_tri(uint32_t a, uint32_t b, uint32_t c) {
        tris.push_back(a);
        tris.push_back(b);
        tris.push_back(c);
    }

    void add_quad(uint32_t a, uint32_t b, uint32_t c, uint32_t d) {
        add_tri(a, b, c);
        add_tri(a, c, d);
    }

    void add_lathe(Vec3 offset, int segs, int rings,
                   float (*radius_fn)(float t, float ang),
                   float y0, float y1, uint32_t mat) {
        uint32_t base = static_cast<uint32_t>(verts.size());
        for (int r = 0; r <= rings; ++r) {
            float t = static_cast<float>(r) / static_cast<float>(rings);
            float y = y0 + (y1 - y0) * t;
            float dt = 1.0f / static_cast<float>(rings);
            for (int s = 0; s <= segs; ++s) {
                float u = static_cast<float>(s) / static_cast<float>(segs);
                float ang = u * 2.0f * PI;
                float rad = radius_fn(t, ang);
                float rad_t1 = radius_fn(std::min(1.0f, t + dt * 0.5f), ang);
                float rad_t0 = radius_fn(std::max(0.0f, t - dt * 0.5f), ang);
                float dr_dy = (rad_t1 - rad_t0) / ((y1 - y0) * dt + 1e-5f);
                float dang = 2.0f * PI / static_cast<float>(segs);
                float dr_da = (radius_fn(t, ang + dang * 0.5f) - radius_fn(t, ang - dang * 0.5f)) / (dang + 1e-5f);

                float ca = std::cos(ang), sa = std::sin(ang);
                Vec3 p{offset.x + rad * ca, offset.y + y, offset.z + rad * sa};
                Vec3 tang_a{-rad * sa + dr_da * ca, 0.0f, rad * ca + dr_da * sa};
                Vec3 tang_y{dr_dy * ca, 1.0f, dr_dy * sa};
                Vec3 n = norm3(cross3(tang_y, tang_a));
                add_vert(p, n, u * 4.0f, t * 4.0f, mat);
            }
        }
        int stride = segs + 1;
        for (int r = 0; r < rings; ++r) {
            for (int s = 0; s < segs; ++s) {
                uint32_t i0 = base + r * stride + s;
                add_quad(i0, i0 + stride, i0 + stride + 1, i0 + 1);
            }
        }
    }

    void add_box(Vec3 center, Vec3 half, int sx, int sy, int sz, uint32_t mat, float bevel = 0.08f) {
        auto add_face = [&](Vec3 n, Vec3 u_ax, Vec3 v_ax, int nu, int nv) {
            uint32_t base = static_cast<uint32_t>(verts.size());
            for (int j = 0; j <= nv; ++j) {
                float fv = static_cast<float>(j) / static_cast<float>(nv) * 2.0f - 1.0f;
                for (int i = 0; i <= nu; ++i) {
                    float fu = static_cast<float>(i) / static_cast<float>(nu) * 2.0f - 1.0f;
                    float edge = std::max(std::fabs(fu), std::fabs(fv));
                    float inset = edge > (1.0f - bevel) ? (edge - (1.0f - bevel)) * 0.35f : 0.0f;
                    Vec3 p = center + u_ax * (fu * (1.0f - inset * 0.25f))
                                    + v_ax * (fv * (1.0f - inset * 0.25f))
                                    + n * (1.0f - inset);
                    Vec3 nn = norm3(n + u_ax * (fu * inset * 2.0f) + v_ax * (fv * inset * 2.0f));
                    add_vert(p, nn, (fu + 1.0f) * 0.5f, (fv + 1.0f) * 0.5f, mat);
                }
            }
            int st = nu + 1;
            for (int j = 0; j < nv; ++j) {
                for (int i = 0; i < nu; ++i) {
                    uint32_t a = base + j * st + i;
                    add_quad(a, a + 1, a + st + 1, a + st);
                }
            }
        };
        add_face({0, half.y, 0},  {half.x, 0, 0}, {0, 0, -half.z}, sx, sz);
        add_face({0, -half.y, 0}, {half.x, 0, 0}, {0, 0, half.z},  sx, sz);
        add_face({half.x, 0, 0},  {0, 0, -half.z},{0, half.y, 0},  sz, sy);
        add_face({-half.x, 0, 0}, {0, 0, half.z}, {0, half.y, 0},  sz, sy);
        add_face({0, 0, half.z},  {half.x, 0, 0}, {0, half.y, 0},  sx, sy);
        add_face({0, 0, -half.z}, {-half.x, 0, 0},{0, half.y, 0},  sx, sy);
    }

    void add_sphere(Vec3 center, Vec3 rad, int segs, int rings, uint32_t mat) {
        uint32_t base = static_cast<uint32_t>(verts.size());
        for (int r = 0; r <= rings; ++r) {
            float v = static_cast<float>(r) / static_cast<float>(rings);
            float phi = v * PI;
            float sp = std::sin(phi), cp = std::cos(phi);
            for (int s = 0; s <= segs; ++s) {
                float u = static_cast<float>(s) / static_cast<float>(segs);
                float th = u * 2.0f * PI;
                Vec3 dir{sp * std::cos(th), cp, sp * std::sin(th)};
                Vec3 p{center.x + dir.x * rad.x, center.y + dir.y * rad.y, center.z + dir.z * rad.z};
                Vec3 n{dir.x / (rad.x + 1e-5f), dir.y / (rad.y + 1e-5f), dir.z / (rad.z + 1e-5f)};
                add_vert(p, n, u * 2.0f, v * 2.0f, mat);
            }
        }
        int st = segs + 1;
        for (int r = 0; r < rings; ++r) {
            for (int s = 0; s < segs; ++s) {
                uint32_t i0 = base + r * st + s;
                add_quad(i0, i0 + st, i0 + st + 1, i0 + 1);
            }
        }
    }

    void add_arch(Vec3 center, float span, float height, float thick, int segs, int prof, uint32_t mat) {
        uint32_t base = static_cast<uint32_t>(verts.size());
        for (int i = 0; i <= segs; ++i) {
            float t = static_cast<float>(i) / static_cast<float>(segs);
            float a = t * PI;
            float x = std::cos(a) * span * 0.5f;
            float y = std::sin(a) * height + std::pow(std::sin(a), 3.0f) * (height * 0.22f);
            float dx = -std::sin(a) * span * 0.5f;
            float dy = std::cos(a) * height + 3.0f * std::pow(std::sin(a), 2.0f) * std::cos(a) * (height * 0.22f);
            Vec3 tang = norm3({dx, dy, 0.0f});
            Vec3 rad_n = norm3({-tang.y, tang.x, 0.0f});
            Vec3 bin{0, 0, 1};
            for (int j = 0; j <= prof; ++j) {
                float u = static_cast<float>(j) / static_cast<float>(prof);
                float ang = u * 2.0f * PI;
                float flute = 1.0f + 0.14f * std::cos(ang * 6.0f);
                Vec3 local = rad_n * (std::cos(ang) * thick * flute) + bin * (std::sin(ang) * thick * 1.15f * flute);
                add_vert(center + Vec3{x, y, 0.0f} + local, local, t * 6.0f, u * 2.0f, mat);
            }
        }
        int st = prof + 1;
        for (int i = 0; i < segs; ++i) {
            for (int j = 0; j < prof; ++j) {
                uint32_t a = base + i * st + j;
                add_quad(a, a + 1, a + st + 1, a + st);
            }
        }
    }
};

// 8 engine-neutral high-detail procedural archetypes (~145k unique tris -> ~16.5M instanced tris)
// Material indices 0..7 map into the data-driven GpuFrameUbo::materials[] table.
constexpr uint32_t MAT_SLOT_0 = 0u;
constexpr uint32_t MAT_SLOT_1 = 1u;
constexpr uint32_t MAT_SLOT_2 = 2u;
constexpr uint32_t MAT_SLOT_3 = 3u;
constexpr uint32_t MAT_SLOT_4 = 4u;
constexpr uint32_t MAT_SLOT_5 = 5u;
constexpr uint32_t MAT_SLOT_6 = 6u;
constexpr uint32_t MAT_SLOT_7 = 7u;

MeshBuilder build_arch_floor() {
    MeshBuilder mb;
    constexpr int RINGS = 72, SEGS = 192;
    uint32_t base = static_cast<uint32_t>(mb.verts.size());
    for (int r = 0; r <= RINGS; ++r) {
        float rf = static_cast<float>(r) / static_cast<float>(RINGS);
        float rad = rf * 110.0f;
        float step_y = (rad < 15.0f) ? 0.30f : ((rad < 38.0f) ? 0.0f : 0.65f);
        for (int s = 0; s <= SEGS; ++s) {
            float sf = static_cast<float>(s) / static_cast<float>(SEGS);
            float ang = sf * 2.0f * PI;
            float ripple = 0.025f * std::sin(rad * 0.6f) * std::cos(ang * 12.0f);
            Vec3 p{rad * std::cos(ang), step_y + ripple, rad * std::sin(ang)};
            mb.add_vert(p, {0, 1, 0}, p.x * 0.12f, p.z * 0.12f, MAT_SLOT_0);
        }
    }
    int st = SEGS + 1;
    for (int r = 0; r < RINGS; ++r) {
        for (int s = 0; s < SEGS; ++s) {
            uint32_t a = base + r * st + s;
            // CCW upward-facing normal (+Y)
            mb.add_quad(a, a + 1, a + st + 1, a + st);
        }
    }
    return mb;
}

MeshBuilder build_arch_column() {
    MeshBuilder mb;
    mb.add_box({0, 0.9f, 0}, {1.85f, 0.9f, 1.85f}, 18, 12, 18, MAT_SLOT_1);
    mb.add_lathe({0, 1.8f, 0}, 76, 96, [](float t, float ang) {
        float taper = 1.28f - 0.18f * t;
        float flute = 0.10f * std::cos(ang * 16.0f);
        float rings = (t < 0.07f || t > 0.93f) ? 0.24f : (std::fabs(t - 0.5f) < 0.03f ? 0.15f : 0.0f);
        return taper + flute + rings;
    }, 0.0f, 17.5f, MAT_SLOT_1);
    mb.add_box({0, 20.0f, 0}, {2.05f, 0.75f, 2.05f}, 16, 10, 16, MAT_SLOT_2);
    return mb;
}

MeshBuilder build_arch_pointed() {
    MeshBuilder mb;
    mb.add_arch({0, 0, 0}, 15.5f, 11.0f, 0.95f, 104, 38, MAT_SLOT_1);
    mb.add_arch({0, -0.35f, 0}, 14.0f, 9.8f, 0.42f, 80, 26, MAT_SLOT_2);
    mb.add_box({0, 13.0f, 0}, {8.2f, 1.15f, 1.25f}, 28, 10, 10, MAT_SLOT_1);
    return mb;
}

MeshBuilder build_arch_spire() {
    MeshBuilder mb;
    mb.add_box({0, 0.65f, 0}, {3.6f, 0.65f, 3.6f}, 22, 10, 22, MAT_SLOT_0);
    mb.add_lathe({0, 1.3f, 0}, 76, 92, [](float t, float ang) {
        float body = 1.65f * (1.0f - 0.35f * t) + 0.22f * std::sin(t * PI * 4.0f);
        float ribs = 0.14f * std::cos(ang * 8.0f);
        return body + ribs;
    }, 0.0f, 8.8f, MAT_SLOT_3);
    mb.add_arch({0, 8.6f, 0}, 5.2f, 4.4f, 0.32f, 64, 24, MAT_SLOT_2);
    mb.add_sphere({0, 6.2f, 0}, {1.25f, 1.65f, 1.25f}, 56, 38, MAT_SLOT_6);
    mb.add_box({-2.2f, 5.0f, 0}, {0.65f, 2.8f, 0.95f}, 12, 24, 12, MAT_SLOT_4);
    mb.add_box({ 2.2f, 5.0f, 0}, {0.65f, 2.8f, 0.95f}, 12, 24, 12, MAT_SLOT_4);
    return mb;
}

MeshBuilder build_arch_figure() {
    MeshBuilder mb;
    mb.add_lathe({0, 0.0f, 0}, 54, 54, [](float t, float ang) {
        float r = 0.68f * (1.0f - 0.22f * t) + 0.14f * std::sin(t * PI * 3.0f);
        return r + 0.06f * std::cos(ang * 6.0f);
    }, 0.0f, 3.2f, MAT_SLOT_3);
    mb.add_sphere({0, 3.65f, 0}, {0.42f, 0.52f, 0.44f}, 40, 28, MAT_SLOT_2);
    mb.add_box({-0.88f, 2.4f, 0.0f}, {0.35f, 0.52f, 0.45f}, 10, 14, 10, MAT_SLOT_3);
    mb.add_box({ 0.88f, 2.4f, 0.0f}, {0.35f, 0.52f, 0.45f}, 10, 14, 10, MAT_SLOT_3);
    mb.add_box({0.0f, 1.75f, -0.62f}, {0.72f, 1.45f, 0.16f}, 14, 24, 6, MAT_SLOT_4);
    mb.add_box({1.15f, 2.2f, 0.45f}, {0.10f, 2.25f, 0.18f}, 6, 28, 6, MAT_SLOT_5);
    return mb;
}

MeshBuilder build_arch_beacon() {
    MeshBuilder mb;
    mb.add_lathe({0, 0.0f, 0}, 56, 56, [](float t, float ang) {
        float flare = (t > 0.72f) ? (0.65f + (t - 0.72f) * 2.4f) : (0.58f - 0.22f * std::sin(t * PI));
        return flare + 0.05f * std::cos(ang * 12.0f);
    }, 0.0f, 3.4f, MAT_SLOT_2);
    mb.add_sphere({0, 3.9f, 0}, {0.65f, 0.85f, 0.65f}, 44, 32, MAT_SLOT_7);
    return mb;
}

MeshBuilder build_arch_occluder_wall() {
    MeshBuilder mb;
    mb.add_box({0, 6.5f, 0}, {5.6f, 6.5f, 1.65f}, 40, 40, 12, MAT_SLOT_1);
    mb.add_box({-4.6f, 7.8f, 0.6f}, {1.25f, 7.8f, 1.85f}, 14, 32, 14, MAT_SLOT_0);
    mb.add_box({ 4.6f, 7.8f, 0.6f}, {1.25f, 7.8f, 1.85f}, 14, 32, 14, MAT_SLOT_0);
    mb.add_box({0, 13.5f, 0}, {6.0f, 0.75f, 2.0f}, 26, 8, 10, MAT_SLOT_2);
    return mb;
}

MeshBuilder build_arch_prism() {
    MeshBuilder mb;
    mb.add_lathe({0, 0.0f, 0}, 32, 42, [](float t, float ang) {
        float s = std::sin(t * PI);
        return (0.12f + 0.72f * s) * (1.0f + 0.16f * std::cos(ang * 5.0f));
    }, -1.5f, 1.5f, MAT_SLOT_7);
    mb.add_box({0, 0, 0}, {0.42f, 0.42f, 0.42f}, 10, 10, 10, MAT_SLOT_6);
    return mb;
}

// Compute tight bounding sphere for an archetype
void compute_local_sphere(const std::vector<GpuVertex>& verts, float out[4]) {
    Vec3 mn{1e30f, 1e30f, 1e30f}, mx{-1e30f, -1e30f, -1e30f};
    for (const auto& v : verts) {
        mn.x = std::min(mn.x, v.px); mn.y = std::min(mn.y, v.py); mn.z = std::min(mn.z, v.pz);
        mx.x = std::max(mx.x, v.px); mx.y = std::max(mx.y, v.py); mx.z = std::max(mx.z, v.pz);
    }
    Vec3 c = (mn + mx) * 0.5f;
    float r2 = 0.0f;
    for (const auto& v : verts) {
        Vec3 d{v.px - c.x, v.py - c.y, v.pz - c.z};
        r2 = std::max(r2, dot3(d, d));
    }
    out[0] = c.x; out[1] = c.y; out[2] = c.z; out[3] = std::sqrt(r2);
}

// Pack byte-indexed local triangles into uint32 words
uint32_t append_packed_tris(std::vector<uint32_t>& dst, const unsigned char* tris, uint32_t tri_count) {
    uint32_t byte_count = tri_count * 3u;
    uint32_t word_count = (byte_count + 3u) / 4u;
    uint32_t base_word = static_cast<uint32_t>(dst.size());
    dst.resize(base_word + word_count, 0u);
    for (uint32_t b = 0; b < byte_count; ++b) {
        dst[base_word + (b >> 2u)] |= static_cast<uint32_t>(tris[b]) << ((b & 3u) * 8u);
    }
    return base_word;
}

// Build high-density meshlets with real meshoptimizer (115~124 tris/meshlet!)
void build_archetype_meshlets_meshopt(
    const std::vector<GpuVertex>& all_verts,
    uint32_t v_off, uint32_t v_cnt,
    const std::vector<uint32_t>& local_indices,
    MeshletBuildPack& pack,
    uint32_t& out_ml_offset, uint32_t& out_ml_count) {

    const size_t max_meshlets = meshopt_buildMeshletsBound(
        local_indices.size(), MAX_MESHLET_VERTS_OPT, MAX_MESHLET_TRIS_OPT);
    std::vector<meshopt_Meshlet> meshlets(max_meshlets);
    std::vector<unsigned int>    ml_verts(max_meshlets * MAX_MESHLET_VERTS_OPT);
    std::vector<unsigned char>   ml_tris(max_meshlets * MAX_MESHLET_TRIS_OPT * 3);

    const float* pos_ptr = &all_verts[v_off].px;
    const size_t ml_count = meshopt_buildMeshlets(
        meshlets.data(), ml_verts.data(), ml_tris.data(),
        local_indices.data(), local_indices.size(),
        pos_ptr, v_cnt, sizeof(GpuVertex),
        MAX_MESHLET_VERTS_OPT, MAX_MESHLET_TRIS_OPT, 0.15f);

    meshlets.resize(ml_count);
    out_ml_offset = static_cast<uint32_t>(pack.meshlets.size());
    out_ml_count  = static_cast<uint32_t>(ml_count);

    for (size_t i = 0; i < ml_count; ++i) {
        const auto& m = meshlets[i];
        meshopt_Bounds bounds = meshopt_computeMeshletBounds(
            &ml_verts[m.vertex_offset],
            &ml_tris[m.triangle_offset],
            m.triangle_count,
            pos_ptr, v_cnt, sizeof(GpuVertex));

        GpuMeshlet gm{};
        gm.vertex_offset = static_cast<uint32_t>(pack.meshlet_verts.size());
        gm.vertex_count  = m.vertex_count;
        gm.tri_count     = m.triangle_count;
        for (uint32_t v = 0; v < m.vertex_count; ++v) {
            pack.meshlet_verts.push_back(v_off + ml_verts[m.vertex_offset + v]);
        }
        gm.tri_word_offset = append_packed_tris(
            pack.meshlet_tris_packed, &ml_tris[m.triangle_offset], m.triangle_count);

        gm.bound_sphere[0] = bounds.center[0];
        gm.bound_sphere[1] = bounds.center[1];
        gm.bound_sphere[2] = bounds.center[2];
        gm.bound_sphere[3] = bounds.radius;

        gm.cone_apex[0] = bounds.cone_apex[0];
        gm.cone_apex[1] = bounds.cone_apex[1];
        gm.cone_apex[2] = bounds.cone_apex[2];
        gm.cone_apex[3] = 0.0f;

        gm.cone_axis_cut[0] = bounds.cone_axis[0];
        gm.cone_axis_cut[1] = bounds.cone_axis[1];
        gm.cone_axis_cut[2] = bounds.cone_axis[2];
        gm.cone_axis_cut[3] = bounds.cone_cutoff;

        pack.meshlets.push_back(gm);
    }
}

// Legacy W1B-style Morton greedy 64v/124t meshlet builder (~62 tris/meshlet baseline)
uint32_t expand_bits10(uint32_t v) {
    v = (v * 0x00010001u) & 0xFF0000FFu;
    v = (v * 0x00000101u) & 0x0F00F00Fu;
    v = (v * 0x00000011u) & 0xC30C30C3u;
    v = (v * 0x00000005u) & 0x49249249u;
    return v;
}

void build_archetype_meshlets_w1b(
    const std::vector<GpuVertex>& all_verts,
    uint32_t v_off, uint32_t v_cnt,
    const std::vector<uint32_t>& local_indices,
    MeshletBuildPack& pack,
    uint32_t& out_ml_offset, uint32_t& out_ml_count) {

    const uint32_t tri_cnt = static_cast<uint32_t>(local_indices.size() / 3);
    Vec3 mn{1e30f, 1e30f, 1e30f}, mx{-1e30f, -1e30f, -1e30f};
    for (uint32_t i = 0; i < v_cnt; ++i) {
        const auto& v = all_verts[v_off + i];
        mn.x = std::min(mn.x, v.px); mn.y = std::min(mn.y, v.py); mn.z = std::min(mn.z, v.pz);
        mx.x = std::max(mx.x, v.px); mx.y = std::max(mx.y, v.py); mx.z = std::max(mx.z, v.pz);
    }
    Vec3 ext{std::max(mx.x - mn.x, 1e-4f), std::max(mx.y - mn.y, 1e-4f), std::max(mx.z - mn.z, 1e-4f)};

    std::vector<std::pair<uint32_t, uint32_t>> order(tri_cnt);
    for (uint32_t t = 0; t < tri_cnt; ++t) {
        const auto& v0 = all_verts[v_off + local_indices[t * 3 + 0]];
        const auto& v1 = all_verts[v_off + local_indices[t * 3 + 1]];
        const auto& v2 = all_verts[v_off + local_indices[t * 3 + 2]];
        float cx = ((v0.px + v1.px + v2.px) / 3.0f - mn.x) / ext.x;
        float cy = ((v0.py + v1.py + v2.py) / 3.0f - mn.y) / ext.y;
        float cz = ((v0.pz + v1.pz + v2.pz) / 3.0f - mn.z) / ext.z;
        uint32_t ix = static_cast<uint32_t>(std::clamp(cx, 0.0f, 0.999f) * 1023.0f);
        uint32_t iy = static_cast<uint32_t>(std::clamp(cy, 0.0f, 0.999f) * 1023.0f);
        uint32_t iz = static_cast<uint32_t>(std::clamp(cz, 0.0f, 0.999f) * 1023.0f);
        uint32_t code = (expand_bits10(ix) << 2) | (expand_bits10(iy) << 1) | expand_bits10(iz);
        order[t] = {code, t};
    }
    std::stable_sort(order.begin(), order.end());

    out_ml_offset = static_cast<uint32_t>(pack.meshlets.size());
    constexpr uint32_t kMaxV = 64, kMaxT = 124;
    std::vector<unsigned int>  cur_verts;
    std::vector<unsigned char> cur_tris;
    std::unordered_map<uint32_t, unsigned char> vmap;

    const float* pos_ptr = &all_verts[v_off].px;
    auto flush = [&]() {
        if (cur_tris.empty()) return;
        uint32_t tc = static_cast<uint32_t>(cur_tris.size() / 3);
        meshopt_Bounds bounds = meshopt_computeMeshletBounds(
            cur_verts.data(), cur_tris.data(), tc, pos_ptr, v_cnt, sizeof(GpuVertex));
        GpuMeshlet gm{};
        gm.vertex_offset = static_cast<uint32_t>(pack.meshlet_verts.size());
        gm.vertex_count  = static_cast<uint32_t>(cur_verts.size());
        gm.tri_count     = tc;
        for (auto lv : cur_verts) pack.meshlet_verts.push_back(v_off + lv);
        gm.tri_word_offset = append_packed_tris(pack.meshlet_tris_packed, cur_tris.data(), tc);
        gm.bound_sphere[0] = bounds.center[0]; gm.bound_sphere[1] = bounds.center[1];
        gm.bound_sphere[2] = bounds.center[2]; gm.bound_sphere[3] = bounds.radius;
        gm.cone_apex[0] = bounds.cone_apex[0]; gm.cone_apex[1] = bounds.cone_apex[1];
        gm.cone_apex[2] = bounds.cone_apex[2]; gm.cone_apex[3] = 0.0f;
        gm.cone_axis_cut[0] = bounds.cone_axis[0]; gm.cone_axis_cut[1] = bounds.cone_axis[1];
        gm.cone_axis_cut[2] = bounds.cone_axis[2]; gm.cone_axis_cut[3] = bounds.cone_cutoff;
        pack.meshlets.push_back(gm);
        cur_verts.clear();
        cur_tris.clear();
        vmap.clear();
    };

    for (auto [_, ti] : order) {
        uint32_t a = local_indices[ti * 3 + 0];
        uint32_t b = local_indices[ti * 3 + 1];
        uint32_t c = local_indices[ti * 3 + 2];
        uint32_t add = (vmap.count(a) ? 0u : 1u) + (vmap.count(b) ? 0u : 1u) + (vmap.count(c) ? 0u : 1u);
        if (cur_verts.size() + add > kMaxV || (cur_tris.size() / 3) + 1 > kMaxT) {
            flush();
        }
        auto get_lv = [&](uint32_t v) -> unsigned char {
            auto it = vmap.find(v);
            if (it != vmap.end()) return it->second;
            auto id = static_cast<unsigned char>(cur_verts.size());
            cur_verts.push_back(v);
            vmap[v] = id;
            return id;
        };
        cur_tris.push_back(get_lv(a));
        cur_tris.push_back(get_lv(b));
        cur_tris.push_back(get_lv(c));
    }
    flush();
    out_ml_count = static_cast<uint32_t>(pack.meshlets.size()) - out_ml_offset;
}

} // namespace

SceneData build_deterministic_scene() {
    SceneData scene;
    std::vector<MeshBuilder> raw_archs = {
        build_arch_floor(),         // 0: FloorDisk
        build_arch_column(),        // 1: FlutedColumn
        build_arch_pointed(),       // 2: PointedArch
        build_arch_spire(),         // 3: CentralSpire
        build_arch_figure(),        // 4: ArticulatedFigure
        build_arch_beacon(),        // 5: BeaconPedestal
        build_arch_occluder_wall(), // 6: OccluderWall (major occluder)
        build_arch_prism(),         // 7: EmissivePrism
    };

    double t_opt_ms = 0.0, t_w1b_ms = 0.0;

    for (size_t a = 0; a < raw_archs.size(); ++a) {
        auto& mb = raw_archs[a];
        // Weld identical vertices + optimize vertex cache for maximum meshlet triangle density
        std::vector<unsigned int> remap(mb.verts.size());
        size_t unique_v = meshopt_generateVertexRemap(
            remap.data(), mb.tris.data(), mb.tris.size(),
            mb.verts.data(), mb.verts.size(), sizeof(GpuVertex));
        std::vector<GpuVertex> opt_verts(unique_v);
        std::vector<uint32_t>  opt_idx(mb.tris.size());
        meshopt_remapVertexBuffer(opt_verts.data(), mb.verts.data(), mb.verts.size(), sizeof(GpuVertex), remap.data());
        meshopt_remapIndexBuffer(opt_idx.data(), mb.tris.data(), mb.tris.size(), remap.data());
        meshopt_optimizeVertexCache(opt_idx.data(), opt_idx.data(), opt_idx.size(), unique_v);
        meshopt_optimizeVertexFetch(opt_verts.data(), opt_idx.data(), opt_idx.size(), opt_verts.data(), unique_v, sizeof(GpuVertex));

        ArchetypeInfo info{};
        info.vertex_offset = static_cast<uint32_t>(scene.vertices.size());
        info.vertex_count  = static_cast<uint32_t>(opt_verts.size());
        info.index_offset  = static_cast<uint32_t>(scene.indices.size());
        info.index_count   = static_cast<uint32_t>(opt_idx.size());
        compute_local_sphere(opt_verts, info.local_sphere);

        scene.vertices.insert(scene.vertices.end(), opt_verts.begin(), opt_verts.end());
        for (uint32_t idx : opt_idx) scene.indices.push_back(info.vertex_offset + idx);
        scene.unique_triangles += opt_idx.size() / 3;

        auto t0 = std::chrono::steady_clock::now();
        build_archetype_meshlets_meshopt(
            scene.vertices, info.vertex_offset, info.vertex_count, opt_idx,
            scene.pack_meshopt, info.meshlet_offset_opt, info.meshlet_count_opt);
        auto t1 = std::chrono::steady_clock::now();
        build_archetype_meshlets_w1b(
            scene.vertices, info.vertex_offset, info.vertex_count, opt_idx,
            scene.pack_w1b, info.meshlet_offset_w1b, info.meshlet_count_w1b);
        auto t2 = std::chrono::steady_clock::now();

        t_opt_ms += std::chrono::duration<double, std::milli>(t1 - t0).count();
        t_w1b_ms += std::chrono::duration<double, std::milli>(t2 - t1).count();

        scene.archetypes.push_back(info);
    }
    scene.pack_meshopt.build_ms = t_opt_ms;
    scene.pack_w1b.build_ms     = t_w1b_ms;

    // Populate 15.5M+ triangle multi-layer occluded benchmark scene
    auto add_inst = [&](uint32_t arch_id, Vec3 pos, float yaw, float pitch, float scale, uint32_t mat_ovr = 0xFFFFFFFFu) {
        const auto& arch = scene.archetypes[arch_id];
        Mat4 m = mat4_trs(pos, yaw, pitch, scale);
        float lx = arch.local_sphere[0], ly = arch.local_sphere[1], lz = arch.local_sphere[2];
        float wx = m.m[0] * lx + m.m[4] * ly + m.m[8]  * lz + m.m[12];
        float wy = m.m[1] * lx + m.m[5] * ly + m.m[9]  * lz + m.m[13];
        float wz = m.m[2] * lx + m.m[6] * ly + m.m[10] * lz + m.m[14];
        float wr = arch.local_sphere[3] * scale;

        auto push_to_pack = [&](MeshletBuildPack& pk, uint32_t ml_off, uint32_t ml_cnt) {
            uint32_t inst_id = static_cast<uint32_t>(pk.instances.size());
            uint32_t gbase = static_cast<uint32_t>(pk.global_owners.size());
            GpuInstance gi{};
            std::memcpy(gi.model, m.m, sizeof(m.m));
            gi.bound_sphere[0] = wx; gi.bound_sphere[1] = wy;
            gi.bound_sphere[2] = wz; gi.bound_sphere[3] = wr;
            gi.meshlet_offset = ml_off;
            gi.meshlet_count  = ml_cnt;
            gi.global_meshlet_base = gbase;
            gi.material_override = mat_ovr;
            gi.archetype_id = arch_id;
            gi.uniform_scale = scale;
            pk.instances.push_back(gi);
            for (uint32_t k = 0; k < ml_cnt; ++k) {
                pk.global_owners.push_back({inst_id, ml_off + k});
            }
            pk.total_instanced_meshlets += ml_cnt;
        };

        push_to_pack(scene.pack_meshopt, arch.meshlet_offset_opt, arch.meshlet_count_opt);
        push_to_pack(scene.pack_w1b,     arch.meshlet_offset_w1b, arch.meshlet_count_w1b);
        scene.total_instanced_triangles += arch.index_count / 3;
        scene.instance_count++;
    };

    // 1. Floor & Central Spire
    add_inst(0, {0, 0, 0}, 0, 0, 1.0f);
    add_inst(3, {0, 0.30f, 0}, 0.25f, 0, 1.25f);

    // 2. Foreground & Inner Ring Colonnade + Strategic Occluder Walls
    // Leaves a central corridor along +Z camera sightline while heavily occluding left/right & deep background!
    for (int i = 0; i < 16; ++i) {
        float a = i * (2.0f * PI / 16.0f);
        add_inst(1, {std::cos(a) * 16.5f, 0.0f, std::sin(a) * 16.5f}, -a, 0, 1.0f);
        add_inst(2, {std::cos(a + PI / 16.0f) * 16.5f, 15.0f, std::sin(a + PI / 16.0f) * 16.5f}, -a - PI / 16.0f + PI * 0.5f, 0, 0.55f);
    }
    // Inner-middle occluder walls flanking the corridor (creates deep real Hi-Z occlusion)
    for (int i = 0; i < 14; ++i) {
        float a = i * (2.0f * PI / 14.0f);
        // Keep central camera approach corridor (~+Z, angle ~PI/2) open
        if (std::fabs(std::sin(a) - 1.0f) < 0.08f && std::fabs(std::cos(a)) < 0.38f) continue;
        add_inst(6, {std::cos(a) * 23.5f, 0.0f, std::sin(a) * 23.5f}, -a + PI * 0.5f, 0, 1.15f);
    }

    // 3. Middle Ring (R=34..42m) — dense columns, arches, and second-layer occluder walls
    for (int i = 0; i < 36; ++i) {
        float a = i * (2.0f * PI / 36.0f);
        add_inst(1, {std::cos(a) * 34.0f, 0.0f, std::sin(a) * 34.0f}, -a, 0, 1.20f);
        add_inst(2, {std::cos(a) * 38.0f, 16.5f, std::sin(a) * 38.0f}, -a, 0, 1.10f);
    }
    for (int i = 0; i < 32; ++i) {
        float a = i * (2.0f * PI / 32.0f);
        add_inst(6, {std::cos(a) * 43.0f, 0.65f, std::sin(a) * 43.0f}, -a + PI * 0.5f, 0, 1.25f);
    }

    // 4. Outer Rings (R=54..88m) — heavily occluded behind inner & middle occluder walls
    for (int i = 0; i < 56; ++i) {
        float a = i * (2.0f * PI / 56.0f);
        add_inst(1, {std::cos(a) * 56.0f, 0.65f, std::sin(a) * 56.0f}, -a, 0, 1.38f);
        add_inst(2, {std::cos(a) * 62.0f, 19.5f, std::sin(a) * 62.0f}, -a, 0, 1.30f);
    }
    for (int i = 0; i < 64; ++i) {
        float a = i * (2.0f * PI / 64.0f);
        add_inst(6, {std::cos(a) * 72.0f, 0.65f, std::sin(a) * 72.0f}, -a + PI * 0.5f, 0, 1.50f);
    }

    // 5. Concentric Beacon Pedestals (96 instances)
    for (int i = 0; i < 16; ++i) {
        float a = (i + 0.5f) * (2.0f * PI / 16.0f);
        add_inst(5, {std::cos(a) * 11.8f, 0.30f, std::sin(a) * 11.8f}, -a, 0, 0.95f);
    }
    for (int i = 0; i < 32; ++i) {
        float a = (i + 0.5f) * (2.0f * PI / 32.0f);
        add_inst(5, {std::cos(a) * 28.0f, 0.0f, std::sin(a) * 28.0f}, -a, 0, 1.05f);
    }
    for (int i = 0; i < 48; ++i) {
        float a = (i + 0.5f) * (2.0f * PI / 48.0f);
        add_inst(5, {std::cos(a) * 49.0f, 0.65f, std::sin(a) * 49.0f}, -a, 0, 1.15f);
    }

    // 6. Articulated Figures across inner, middle, and occluded outer rings (392 instances)
    for (int i = 0; i < 20; ++i) {
        float a = i * (2.0f * PI / 20.0f) + 0.12f;
        add_inst(4, {std::cos(a) * 8.4f, 0.30f, std::sin(a) * 8.4f}, -a + PI * 0.5f, 0, 1.05f);
    }
    for (int i = 0; i < 72; ++i) {
        float a = i * (2.0f * PI / 72.0f);
        add_inst(4, {std::cos(a) * 29.5f, 0.0f, std::sin(a) * 29.5f}, -a + PI * 0.5f, 0, 1.08f);
    }
    for (int i = 0; i < 120; ++i) {
        float a = i * (2.0f * PI / 120.0f);
        add_inst(4, {std::cos(a) * 48.0f, 0.65f, std::sin(a) * 48.0f}, -a + PI * 0.5f, 0, 1.12f);
    }
    for (int i = 0; i < 180; ++i) {
        float a = i * (2.0f * PI / 180.0f) + 0.01f;
        float r = 63.0f + (i % 3) * 3.5f;
        add_inst(4, {std::cos(a) * r, 0.65f, std::sin(a) * r}, -a + PI * 0.5f, 0, 1.15f);
    }

    // 7. High-density outer spires & emissive prisms (pushes past 16M+ triangles)
    uint32_t rng = 0x51A9F00Du;
    auto randf = [&]() -> float {
        rng ^= rng << 13; rng ^= rng >> 17; rng ^= rng << 5;
        return static_cast<float>(rng & 0xFFFFFFu) * (1.0f / 16777216.0f);
    };
    for (int i = 0; i < 420; ++i) {
        bool high = (i < 56);
        float a = randf() * 2.0f * PI;
        float r = high ? (13.0f + randf() * 26.0f) : (25.0f + randf() * 54.0f);
        float y = high ? (8.5f + randf() * 9.0f) : (0.65f + randf() * 0.8f);
        float sc = high ? (0.55f + randf() * 0.45f) : (0.95f + randf() * 1.35f);
        add_inst(7, {std::cos(a) * r, y, std::sin(a) * r}, a, (randf() - 0.5f) * 0.4f, sc);
    }
    for (int i = 0; i < 48; ++i) {
        float a = i * (2.0f * PI / 48.0f);
        add_inst(3, {std::cos(a) * 80.0f, 0.65f, std::sin(a) * 80.0f}, -a, 0, 1.15f);
    }

    // Compute exact average meshlet densities
    auto finalize_pack = [](MeshletBuildPack& pk) {
        uint64_t sum_t = 0, sum_v = 0;
        for (const auto& m : pk.meshlets) {
            sum_t += m.tri_count;
            sum_v += m.vertex_count;
        }
        pk.avg_tris_per_meshlet  = pk.meshlets.empty() ? 0.0 : static_cast<double>(sum_t) / pk.meshlets.size();
        pk.avg_verts_per_meshlet = pk.meshlets.empty() ? 0.0 : static_cast<double>(sum_v) / pk.meshlets.size();
    };
    finalize_pack(scene.pack_meshopt);
    finalize_pack(scene.pack_w1b);

    return scene;
}

void build_scene_lights(float t, std::vector<GpuLight>& lights) {
    lights.resize(MAX_LIGHTS);
    uint32_t li = 0;
    for (int i = 0; i < 16; ++i) {
        float a = (i + 0.5f) * (2.0f * PI / 16.0f);
        float flick = 0.88f + 0.18f * std::sin(t * 7.5f + i * 2.1f);
        lights[li++] = {{std::cos(a) * 11.8f, 4.1f, std::sin(a) * 11.8f, 19.0f},
                        {1.00f, 0.44f, 0.12f, 36.0f * flick}};
    }
    for (int i = 0; i < 32; ++i) {
        float a = (i + 0.5f) * (2.0f * PI / 32.0f);
        float flick = 0.88f + 0.16f * std::sin(t * 6.3f + i * 1.7f);
        lights[li++] = {{std::cos(a) * 28.0f, 4.5f, std::sin(a) * 28.0f, 22.0f},
                        {1.00f, 0.50f, 0.18f, 38.0f * flick}};
    }
    for (int i = 0; i < 32; ++i) {
        float a = (i + 0.5f) * (2.0f * PI / 32.0f);
        float r = (i % 2 == 0) ? 13.5f : 31.0f;
        float pulse = 0.85f + 0.22f * std::sin(t * 3.0f + i * 1.3f);
        lights[li++] = {{std::cos(a) * r, 5.2f, std::sin(a) * r, 18.0f},
                        {0.14f, 0.92f, 0.86f, 28.0f * pulse}};
    }
    for (int i = 0; i < 24; ++i) {
        float a = i * (2.0f * PI / 24.0f);
        lights[li++] = {{std::cos(a) * 46.0f, 5.0f, std::sin(a) * 46.0f, 24.0f},
                        {0.96f, 0.18f, 0.14f, 40.0f}};
    }
    // Central primary accent lights
    for (int i = 0; i < 24; ++i) {
        float a = i * (2.0f * PI / 24.0f);
        float r = (i < 8) ? 5.5f : 18.5f;
        float y = (i < 8) ? 6.5f : 12.0f;
        lights[li++] = {{std::cos(a) * r, y, std::sin(a) * r, 18.0f},
                        {(i % 2 == 0) ? 0.95f : 0.22f, (i % 2 == 0) ? 0.30f : 0.85f, (i % 2 == 0) ? 0.18f : 0.98f, 26.0f}};
    }
}

} // namespace ae::gfx
