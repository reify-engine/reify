#pragma once

#include "ae/rt_gfx/types.hpp"
#include <cstdint>

namespace ae::rt_gfx {

struct MatStyle {
    uint32_t matId = 0u;
    Vec3 tint{1.0f, 1.0f, 1.0f};
    float alphaOrEmit = 0.0f;
    float roughScale = 1.0f;
    float metalScale = -1.0f; // <0 uses material table default
    float aux = 0.0f;
};

// Engine-neutral watertight procedural geometry builder (domain-free primitives)
class ArchMeshBuilder {
public:
    explicit ArchMeshBuilder(MeshData& target) : mesh_(target) {}
    virtual ~ArchMeshBuilder() = default;

    // Core primitives (clean normals & UVs, watertight)
    void addBox(const Vec3& center, const Vec3& halfExtents, const MatStyle& st, float yawRad = 0.0f);
    void addBeveledBox(const Vec3& center, const Vec3& halfExtents, float bevel, const MatStyle& st, float yawRad = 0.0f);
    void addOrientedBox(const Vec3& center, const Vec3& halfExtents, const Vec3& axisX, const Vec3& axisY, const Vec3& axisZ, const MatStyle& st);
    void addCylinder(const Vec3& p0, const Vec3& p1, float r0, float r1, int segs, const MatStyle& st, bool caps = true);
    void addSphere(const Vec3& center, float radius, int rings, int segs, const MatStyle& st, Vec3 scale = {1, 1, 1});
    void addPlaneQuad(const Vec3& p0, const Vec3& p1, const Vec3& p2, const Vec3& p3, const MatStyle& st);

    // Generic wall segment with baseboard and optional top molding trim
    void addWallWithTrim(const Vec3& p0, const Vec3& p1, float height, float thickness,
                         const MatStyle& wallSt, const MatStyle& trimSt, bool topCap = true);

protected:
    MeshData& mesh_;

    uint32_t pushVertex(const Vec3& p, const Vec3& n, float u, float v, const MatStyle& st);
    void pushTri(uint32_t a, uint32_t b, uint32_t c);
    void pushQuad(const Vec3& p0, const Vec3& p1, const Vec3& p2, const Vec3& p3,
                  const Vec3& n, const MatStyle& st, float uScale = 1.0f, float vScale = 1.0f);
    static Vec3 rotateY(const Vec3& v, float yaw);
    static float hash01(uint32_t& state);
};

} // namespace ae::rt_gfx
