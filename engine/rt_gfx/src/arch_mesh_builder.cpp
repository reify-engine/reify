#include "ae/rt_gfx/arch_mesh_builder.hpp"
#include <algorithm>
#include <cmath>

namespace ae::rt_gfx {

namespace {
constexpr float kPi = 3.14159265358979323846f;
}

float ArchMeshBuilder::hash01(uint32_t& state) {
    state ^= state << 13;
    state ^= state >> 17;
    state ^= state << 5;
    return static_cast<float>(state & 0x00FFFFFFu) / static_cast<float>(0x01000000u);
}

Vec3 ArchMeshBuilder::rotateY(const Vec3& v, float yaw) {
    float c = std::cos(yaw);
    float s = std::sin(yaw);
    return {v.x * c + v.z * s, v.y, -v.x * s + v.z * c};
}

uint32_t ArchMeshBuilder::pushVertex(const Vec3& p, const Vec3& n, float u, float v, const MatStyle& st) {
    Vertex vtx{};
    vtx.pos[0] = p.x; vtx.pos[1] = p.y; vtx.pos[2] = p.z;
    vtx.u = u;
    Vec3 nn = normalize(n);
    vtx.norm[0] = nn.x; vtx.norm[1] = nn.y; vtx.norm[2] = nn.z;
    vtx.v = v;
    vtx.color[0] = st.tint.x;
    vtx.color[1] = st.tint.y;
    vtx.color[2] = st.tint.z;
    vtx.color[3] = st.alphaOrEmit;
    vtx.matId = st.matId;
    vtx.roughScale = st.roughScale;
    vtx.metalScale = st.metalScale;
    vtx.auxParam = st.aux;
    uint32_t idx = static_cast<uint32_t>(mesh_.vertices.size());
    mesh_.vertices.push_back(vtx);
    return idx;
}

void ArchMeshBuilder::pushTri(uint32_t a, uint32_t b, uint32_t c) {
    mesh_.indices.push_back(a);
    mesh_.indices.push_back(b);
    mesh_.indices.push_back(c);
}

void ArchMeshBuilder::pushQuad(const Vec3& p0, const Vec3& p1, const Vec3& p2, const Vec3& p3,
                               const Vec3& n, const MatStyle& st, float uScale, float vScale) {
    uint32_t i0 = pushVertex(p0, n, 0.0f, 0.0f, st);
    uint32_t i1 = pushVertex(p1, n, uScale, 0.0f, st);
    uint32_t i2 = pushVertex(p2, n, uScale, vScale, st);
    uint32_t i3 = pushVertex(p3, n, 0.0f, vScale, st);
    pushTri(i0, i1, i2);
    pushTri(i0, i2, i3);
}

void ArchMeshBuilder::addPlaneQuad(const Vec3& p0, const Vec3& p1, const Vec3& p2, const Vec3& p3, const MatStyle& st) {
    Vec3 n = normalize(cross(p1 - p0, p2 - p0));
    float uLen = length(p1 - p0);
    float vLen = length(p3 - p0);
    pushQuad(p0, p1, p2, p3, n, st, uLen, vLen);
}

void ArchMeshBuilder::addOrientedBox(const Vec3& center, const Vec3& he,
                                     const Vec3& ax, const Vec3& ay, const Vec3& az,
                                     const MatStyle& st) {
    auto pt = [&](float sx, float sy, float sz) {
        return center + ax * (sx * he.x) + ay * (sy * he.y) + az * (sz * he.z);
    };
    float wx = he.x * 2.0f, wy = he.y * 2.0f, wz = he.z * 2.0f;
    pushQuad(pt(-1, -1, 1), pt(1, -1, 1), pt(1, 1, 1), pt(-1, 1, 1), az, st, wx, wy);
    pushQuad(pt(1, -1, -1), pt(-1, -1, -1), pt(-1, 1, -1), pt(1, 1, -1), -az, st, wx, wy);
    pushQuad(pt(1, -1, 1), pt(1, -1, -1), pt(1, 1, -1), pt(1, 1, 1), ax, st, wz, wy);
    pushQuad(pt(-1, -1, -1), pt(-1, -1, 1), pt(-1, 1, 1), pt(-1, 1, -1), -ax, st, wz, wy);
    pushQuad(pt(-1, 1, 1), pt(1, 1, 1), pt(1, 1, -1), pt(-1, 1, -1), ay, st, wx, wz);
    pushQuad(pt(-1, -1, -1), pt(1, -1, -1), pt(1, -1, 1), pt(-1, -1, 1), -ay, st, wx, wz);
}

void ArchMeshBuilder::addBox(const Vec3& center, const Vec3& he, const MatStyle& st, float yawRad) {
    Vec3 ax = rotateY({1, 0, 0}, yawRad);
    Vec3 ay{0, 1, 0};
    Vec3 az = rotateY({0, 0, 1}, yawRad);
    addOrientedBox(center, he, ax, ay, az, st);
}

void ArchMeshBuilder::addBeveledBox(const Vec3& center, const Vec3& he, float bevel, const MatStyle& st, float yawRad) {
    float b = std::min({bevel, he.x * 0.4f, he.y * 0.4f, he.z * 0.4f});
    if (b <= 1e-4f) {
        addBox(center, he, st, yawRad);
        return;
    }
    Vec3 inner{he.x - b, he.y - b, he.z - b};
    addBox(center, {inner.x, he.y, inner.z}, st, yawRad);
    addBox(center, {he.x, inner.y, inner.z}, st, yawRad);
    addBox(center, {inner.x, inner.y, he.z}, st, yawRad);

    Vec3 ax = rotateY({1, 0, 0}, yawRad);
    Vec3 ay{0, 1, 0};
    Vec3 az = rotateY({0, 0, 1}, yawRad);
    auto bevelQuad = [&](Vec3 p0, Vec3 p1, Vec3 p2, Vec3 p3) {
        Vec3 n = normalize(cross(p1 - p0, p2 - p0));
        pushQuad(p0, p1, p2, p3, n, st, length(p1 - p0), b * 1.414f);
    };
    auto P = [&](float x, float y, float z) {
        return center + ax * x + ay * y + az * z;
    };
    // Top 4 bevels
    bevelQuad(P(-inner.x, inner.y, he.z), P(inner.x, inner.y, he.z), P(inner.x, he.y, inner.z), P(-inner.x, he.y, inner.z));
    bevelQuad(P(inner.x, inner.y, -he.z), P(-inner.x, inner.y, -he.z), P(-inner.x, he.y, -inner.z), P(inner.x, he.y, -inner.z));
    bevelQuad(P(he.x, inner.y, inner.z), P(he.x, inner.y, -inner.z), P(inner.x, he.y, -inner.z), P(inner.x, he.y, inner.z));
    bevelQuad(P(-he.x, inner.y, -inner.z), P(-he.x, inner.y, inner.z), P(-inner.x, he.y, inner.z), P(-inner.x, he.y, -inner.z));
    // Vertical 4 corner chamfers
    bevelQuad(P(inner.x, -inner.y, he.z), P(he.x, -inner.y, inner.z), P(he.x, inner.y, inner.z), P(inner.x, inner.y, he.z));
    bevelQuad(P(he.x, -inner.y, -inner.z), P(inner.x, -inner.y, -he.z), P(inner.x, inner.y, -he.z), P(he.x, inner.y, -inner.z));
    bevelQuad(P(-inner.x, -inner.y, -he.z), P(-he.x, -inner.y, -inner.z), P(-he.x, inner.y, -inner.z), P(-inner.x, inner.y, -he.z));
    bevelQuad(P(-he.x, -inner.y, inner.z), P(-inner.x, -inner.y, he.z), P(-inner.x, inner.y, he.z), P(-he.x, inner.y, inner.z));
}

void ArchMeshBuilder::addCylinder(const Vec3& p0, const Vec3& p1, float r0, float r1, int segs, const MatStyle& st, bool caps) {
    Vec3 axis = p1 - p0;
    float h = length(axis);
    if (h < 1e-6f || segs < 3) return;
    Vec3 dir = axis / h;
    Vec3 ref = (std::fabs(dir.y) < 0.9f) ? Vec3{0, 1, 0} : Vec3{1, 0, 0};
    Vec3 uAxis = normalize(cross(ref, dir));
    Vec3 vAxis = cross(dir, uAxis);

    uint32_t base = static_cast<uint32_t>(mesh_.vertices.size());
    float slope = (r0 - r1) / h;
    for (int i = 0; i <= segs; ++i) {
        float t = static_cast<float>(i) / static_cast<float>(segs);
        float ang = t * 2.0f * kPi;
        float ca = std::cos(ang), sa = std::sin(ang);
        Vec3 radial = uAxis * ca + vAxis * sa;
        Vec3 n = normalize(radial + dir * slope);
        pushVertex(p0 + radial * r0, n, t * (r0 + r1) * kPi, 0.0f, st);
        pushVertex(p1 + radial * r1, n, t * (r0 + r1) * kPi, h, st);
    }
    for (int i = 0; i < segs; ++i) {
        uint32_t a = base + static_cast<uint32_t>(i * 2);
        uint32_t b = a + 1;
        uint32_t c = a + 2;
        uint32_t d = a + 3;
        pushTri(a, c, d);
        pushTri(a, d, b);
    }
    if (caps) {
        if (r0 > 1e-5f) {
            uint32_t c0 = pushVertex(p0, -dir, 0.5f, 0.5f, st);
            for (int i = 0; i < segs; ++i) {
                float a0 = (static_cast<float>(i) / segs) * 2.0f * kPi;
                float a1 = (static_cast<float>(i + 1) / segs) * 2.0f * kPi;
                Vec3 v0 = p0 + (uAxis * std::cos(a0) + vAxis * std::sin(a0)) * r0;
                Vec3 v1 = p0 + (uAxis * std::cos(a1) + vAxis * std::sin(a1)) * r0;
                uint32_t i0 = pushVertex(v0, -dir, 0.5f + 0.5f * std::cos(a0), 0.5f + 0.5f * std::sin(a0), st);
                uint32_t i1 = pushVertex(v1, -dir, 0.5f + 0.5f * std::cos(a1), 0.5f + 0.5f * std::sin(a1), st);
                pushTri(c0, i1, i0);
            }
        }
        if (r1 > 1e-5f) {
            uint32_t c1 = pushVertex(p1, dir, 0.5f, 0.5f, st);
            for (int i = 0; i < segs; ++i) {
                float a0 = (static_cast<float>(i) / segs) * 2.0f * kPi;
                float a1 = (static_cast<float>(i + 1) / segs) * 2.0f * kPi;
                Vec3 v0 = p1 + (uAxis * std::cos(a0) + vAxis * std::sin(a0)) * r1;
                Vec3 v1 = p1 + (uAxis * std::cos(a1) + vAxis * std::sin(a1)) * r1;
                uint32_t i0 = pushVertex(v0, dir, 0.5f + 0.5f * std::cos(a0), 0.5f + 0.5f * std::sin(a0), st);
                uint32_t i1 = pushVertex(v1, dir, 0.5f + 0.5f * std::cos(a1), 0.5f + 0.5f * std::sin(a1), st);
                pushTri(c1, i0, i1);
            }
        }
    }
}

void ArchMeshBuilder::addSphere(const Vec3& center, float radius, int rings, int segs, const MatStyle& st, Vec3 scale) {
    uint32_t base = static_cast<uint32_t>(mesh_.vertices.size());
    for (int r = 0; r <= rings; ++r) {
        float v = static_cast<float>(r) / static_cast<float>(rings);
        float phi = v * kPi;
        float sp = std::sin(phi), cp = std::cos(phi);
        for (int s = 0; s <= segs; ++s) {
            float u = static_cast<float>(s) / static_cast<float>(segs);
            float theta = u * 2.0f * kPi;
            Vec3 n{sp * std::cos(theta), cp, sp * std::sin(theta)};
            Vec3 p = center + Vec3{n.x * scale.x, n.y * scale.y, n.z * scale.z} * radius;
            Vec3 sn = normalize({n.x / std::max(scale.x, 0.01f), n.y / std::max(scale.y, 0.01f), n.z / std::max(scale.z, 0.01f)});
            pushVertex(p, sn, u, v, st);
        }
    }
    int stride = segs + 1;
    for (int r = 0; r < rings; ++r) {
        for (int s = 0; s < segs; ++s) {
            uint32_t a = base + static_cast<uint32_t>(r * stride + s);
            uint32_t b = a + 1;
            uint32_t c = a + static_cast<uint32_t>(stride);
            uint32_t d = c + 1;
            pushTri(a, c, b);
            pushTri(b, c, d);
        }
    }
}

void ArchMeshBuilder::addWallWithTrim(const Vec3& p0, const Vec3& p1, float height, float thickness,
                                      const MatStyle& wallSt, const MatStyle& trimSt, bool topCap) {
    Vec3 diff = p1 - p0;
    float len = std::hypot(diff.x, diff.z);
    if (len < 1e-4f) return;
    float yaw = std::atan2(-diff.z, diff.x);
    Vec3 mid{(p0.x + p1.x) * 0.5f, p0.y + height * 0.5f, (p0.z + p1.z) * 0.5f};
    addBeveledBox(mid, {len * 0.5f, height * 0.5f, thickness * 0.5f}, 0.025f, wallSt, yaw);
    addBox({mid.x, p0.y + 0.08f, mid.z}, {len * 0.5f + 0.01f, 0.08f, thickness * 0.5f + 0.03f}, trimSt, yaw);
    if (topCap) {
        addBeveledBox({mid.x, p0.y + height + 0.03f, mid.z},
                      {len * 0.5f + 0.02f, 0.04f, thickness * 0.5f + 0.035f}, 0.015f, trimSt, yaw);
    }
}

} // namespace ae::rt_gfx
