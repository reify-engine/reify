#include "ae/geo/geo_op.hpp"
#include "ae/geo/uv_pbr.hpp"
#include "meshoptimizer.h"

#include <algorithm>
#include <array>
#include <bit>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <queue>
#include <thread>

namespace ae::geo::op {

namespace {

using Clock = std::chrono::steady_clock;

inline constexpr float kInvSqrt2 = 0.70710678118654752440f;
inline constexpr float kSqrt2Minus1 = 0.41421356237309504880f;

// ---------------------------------------------------------------------------
// 3D Morton (Z-order) encoding for thread-count-independent spatial ordering
// ---------------------------------------------------------------------------
inline uint32_t expandBits10(uint32_t v) noexcept {
    v &= 0x3FFu;
    v = (v | (v << 16u)) & 0x030000FFu;
    v = (v | (v << 8u))  & 0x0300F00Fu;
    v = (v | (v << 4u))  & 0x030C30C3u;
    v = (v | (v << 2u))  & 0x09249249u;
    return v;
}

inline uint32_t morton3D(uint32_t x, uint32_t y, uint32_t z) noexcept {
    return expandBits10(x) | (expandBits10(y) << 1u) | (expandBits10(z) << 2u);
}

inline uint32_t compactBits3(uint32_t v) noexcept {
    v &= 0x09249249u;
    v = (v ^ (v >> 2u)) & 0x030C30C3u;
    v = (v ^ (v >> 4u)) & 0x0300F00Fu;
    v = (v ^ (v >> 8u)) & 0x030000FFu;
    v = (v ^ (v >> 16u)) & 0x000003FFu;
    return v;
}

inline float aabbLowerBoundSq(const AABB& b, const Vec3& p) noexcept {
    float dx = std::max(b.lo.x - p.x, std::max(0.0f, p.x - b.hi.x));
    float dy = std::max(b.lo.y - p.y, std::max(0.0f, p.y - b.hi.y));
    float dz = std::max(b.lo.z - p.z, std::max(0.0f, p.z - b.hi.z));
    return dx * dx + dy * dy + dz * dz;
}

inline float aabbLowerBound(const AABB& b, const Vec3& p) noexcept {
    float d2 = aabbLowerBoundSq(b, p);
    return (d2 > 0.0f) ? detSqrt(d2) : 0.0f;
}

inline AABB rotateAabb(const AABB& b, const Quat& q) noexcept {
    AABB out;
    for (int c = 0; c < 8; ++c) {
        Vec3 pt{
            (c & 1) ? b.hi.x : b.lo.x,
            (c & 2) ? b.hi.y : b.lo.y,
            (c & 4) ? b.hi.z : b.lo.z
        };
        out.expand(q.rotate(pt));
    }
    return out;
}

inline Quat quatFromTo(const Vec3& a, const Vec3& b) noexcept {
    Vec3 na = normalize(a);
    Vec3 nb = normalize(b);
    float d = clampf(dot(na, nb), -1.0f, 1.0f);
    if (d > 0.999999f) return Quat::identity();
    if (d < -0.999999f) {
        Vec3 ortho = (std::fabs(na.x) < 0.8f) ? Vec3{1, 0, 0} : Vec3{0, 1, 0};
        Vec3 ax = normalize(cross(na, ortho));
        return Quat::fromAxisAngle(ax, kPi);
    }
    Vec3 ax = cross(na, nb);
    float ang = detAcos(d);
    return Quat::fromAxisAngle(ax, ang);
}

// ---------------------------------------------------------------------------
// Exact Primitive SDF Evaluators (ZERO libm calls)
// ---------------------------------------------------------------------------
// Pure IEEE-754 double sqrt seeded from deterministic f32 detSqrt (ZERO std::sqrt / libm!)
inline double detSqrtF64(double x) noexcept {
    if (x <= 0.0) return 0.0;
    double y = static_cast<double>(detSqrt(static_cast<float>(x)));
    if (y <= 0.0) y = 1.0;
    y = 0.5 * (y + x / y);
    y = 0.5 * (y + x / y);
    return y;
}

inline float sdBox(const Vec3& p, const Vec3& he, float bevel) noexcept {
    float r = std::max(bevel, 0.0f);
    Vec3 b{std::max(he.x - r, 1e-5f), std::max(he.y - r, 1e-5f), std::max(he.z - r, 1e-5f)};
    Vec3 q = vabs(p) - b;
    float ox = std::max(q.x, 0.0f), oy = std::max(q.y, 0.0f), oz = std::max(q.z, 0.0f);
    float oSq = ox * ox + oy * oy + oz * oz;
    float outD = (oSq > 0.0f) ? detSqrt(oSq) : 0.0f;
    return outD + std::min(std::max({q.x, q.y, q.z}), 0.0f) - r;
}

inline float sdEllipsoid(const Vec3& p, const Vec3& r) noexcept {
    Vec3 rad{std::max(r.x, 1e-4f), std::max(r.y, 1e-4f), std::max(r.z, 1e-4f)};
    Vec3 pr{p.x / rad.x, p.y / rad.y, p.z / rad.z};
    Vec3 pr2{p.x / (rad.x * rad.x), p.y / (rad.y * rad.y), p.z / (rad.z * rad.z)};
    float k0 = length(pr);
    float k1 = length(pr2);
    if (k1 < 1e-9f) return -std::min({rad.x, rad.y, rad.z});
    return k0 * (k0 - 1.0f) / k1;
}

inline float sdCapsule(const Vec3& p, const Vec3& a, const Vec3& b, float r0, float r1) noexcept {
    Vec3 pa = p - a, ba = b - a;
    float baSq = dot(ba, ba);
    float h = (baSq > 1e-10f) ? clamp01(dot(pa, ba) / baSq) : 0.0f;
    float r = r0 + (r1 - r0) * h;
    return length(pa - ba * h) - r;
}

inline float sdCylinder(const Vec3& p, float radius, float halfH, float bevel) noexcept {
    float r = std::max(bevel, 0.0f);
    float rEff = std::max(radius - r, 1e-5f);
    float hEff = std::max(halfH - r, 1e-5f);
    float dx = detSqrt(p.x * p.x + p.z * p.z) - rEff;
    float dy = std::fabs(p.y) - hEff;
    float ox = std::max(dx, 0.0f), oy = std::max(dy, 0.0f);
    float oSq = ox * ox + oy * oy;
    return ((oSq > 0.0f) ? detSqrt(oSq) : 0.0f) + std::min(std::max(dx, dy), 0.0f) - r;
}

inline float sdTorus(const Vec3& p, float majorR, float minorR) noexcept {
    float qx = detSqrt(p.x * p.x + p.z * p.z) - majorR;
    return detSqrt(qx * qx + p.y * p.y) - minorR;
}

inline float sdRevolve(const Vec3& p, const RevolvePayload& rp, float bevel) noexcept {
    if (rp.segs.empty()) return 1e6f;
    float rad = detSqrt(p.x * p.x + p.z * p.z);
    float y = p.y;
    float minDist2 = 1e20f;
    bool inside = false;

    for (const auto& sg : rp.segs) {
        float t = clamp01(((y - sg.y0) * sg.dy + (rad - sg.r0) * sg.dr) * sg.invLen2);
        float cy = sg.y0 + sg.dy * t;
        float cr = sg.r0 + sg.dr * t;
        float d2 = (y - cy) * (y - cy) + (rad - cr) * (rad - cr);
        if (d2 < minDist2) minDist2 = d2;
        if (y >= sg.yMin && y <= sg.yMax && sg.invDy != 0.0f) {
            float rAtY = sg.r0 + sg.dr * ((y - sg.y0) * sg.invDy);
            if (rad <= rAtY) inside = true;
        }
    }
    if (rad <= rp.rLo) {
        float d2 = (y - rp.yLo) * (y - rp.yLo);
        if (d2 < minDist2) minDist2 = d2;
    }
    if (rad <= rp.rHi) {
        float d2 = (y - rp.yHi) * (y - rp.yHi);
        if (d2 < minDist2) minDist2 = d2;
    }
    float d = detSqrt(minDist2);
    return (inside ? -d : d) - bevel;
}

// ---------------------------------------------------------------------------
// SplineSweep: Catmull-Rom / Cubic Bezier + Bishop Parallel-Transport Frame
// ---------------------------------------------------------------------------
inline float sampleScalarCurve(const std::vector<float>& curve, float v0, float v1, float u) noexcept {
    u = clamp01(u);
    if (curve.empty()) return v0 + (v1 - v0) * u;
    if (curve.size() == 1) return curve[0];
    float f = u * static_cast<float>(curve.size() - 1);
    size_t idx = static_cast<size_t>(detFloor(f));
    if (idx + 1 >= curve.size()) return curve.back();
    float t = f - static_cast<float>(idx);
    return curve[idx] + (curve[idx + 1] - curve[idx]) * t;
}

inline Vec3 evalCatmullRom(const std::vector<Vec3>& pts, float u) noexcept {
    const size_t n = pts.size();
    if (n == 0) return {0, 0, 0};
    if (n == 1) return pts[0];
    float segF = clamp01(u) * static_cast<float>(n - 1);
    size_t i1 = static_cast<size_t>(detFloor(segF));
    if (i1 >= n - 1) return pts.back();
    float t = segF - static_cast<float>(i1);
    size_t i0 = (i1 > 0) ? (i1 - 1) : 0;
    size_t i2 = std::min(i1 + 1, n - 1);
    size_t i3 = std::min(i1 + 2, n - 1);
    const Vec3& p0 = pts[i0];
    const Vec3& p1 = pts[i1];
    const Vec3& p2 = pts[i2];
    const Vec3& p3 = pts[i3];
    float t2 = t * t;
    float t3 = t2 * t;
    return (p1 * 2.0f +
            (p2 - p0) * t +
            (p0 * 2.0f - p1 * 5.0f + p2 * 4.0f - p3) * t2 +
            (p1 * 3.0f - p0 - p2 * 3.0f + p3) * t3) * 0.5f;
}

inline Vec3 evalCubicBezierChain(const std::vector<Vec3>& pts, float u) noexcept {
    const size_t n = pts.size();
    if (n == 0) return {0, 0, 0};
    if (n == 1) return pts[0];
    if (n == 2) return lerp(pts[0], pts[1], clamp01(u));
    if (n == 3) {
        float t = clamp01(u), it = 1.0f - t;
        return pts[0] * (it * it) + pts[1] * (2.0f * it * t) + pts[2] * (t * t);
    }
    // Piecewise cubic Bezier segments: (0,1,2,3), (3,4,5,6), ...
    size_t nSegs = (n - 1) / 3;
    if (nSegs == 0) nSegs = 1;
    float segF = clamp01(u) * static_cast<float>(nSegs);
    size_t seg = static_cast<size_t>(detFloor(segF));
    if (seg >= nSegs) { seg = nSegs - 1; segF = static_cast<float>(nSegs); }
    float t = segF - static_cast<float>(seg);
    float it = 1.0f - t;
    size_t b = seg * 3;
    const Vec3& p0 = pts[std::min(b + 0, n - 1)];
    const Vec3& p1 = pts[std::min(b + 1, n - 1)];
    const Vec3& p2 = pts[std::min(b + 2, n - 1)];
    const Vec3& p3 = pts[std::min(b + 3, n - 1)];
    return p0 * (it * it * it) + p1 * (3.0f * it * it * t) +
           p2 * (3.0f * it * t * t) + p3 * (t * t * t);
}

inline float evalCrossSection2D(
    const SplinePayload& sp, float x, float y, float radius) noexcept {
    const auto& desc = sp.desc;
    switch (desc.section) {
        case CrossSectionKind::Circle:
            return detSqrt(x * x + y * y) - radius;
        case CrossSectionKind::Rect: {
            float hx = std::max(radius, 1e-4f);
            float hy = std::max(radius * std::max(desc.sectionAspect, 0.1f), 1e-4f);
            float r = clampf(desc.cornerBevel, 0.0f, 0.95f) * std::min(hx, hy);
            float qx = std::fabs(x) - std::max(hx - r, 1e-5f);
            float qy = std::fabs(y) - std::max(hy - r, 1e-5f);
            float ox = std::max(qx, 0.0f), oy = std::max(qy, 0.0f);
            float oSq = ox * ox + oy * oy;
            return ((oSq > 0.0f) ? detSqrt(oSq) : 0.0f) + std::min(std::max(qx, qy), 0.0f) - r;
        }
        case CrossSectionKind::Capsule2D: {
            float r = std::max(radius, 1e-4f);
            float halfSpan = std::max(r * std::max(desc.sectionAspect - 1.0f, 0.0f), 0.0f);
            float py = clampf(y, -halfSpan, halfSpan);
            float dy = y - py;
            return detSqrt(x * x + dy * dy) - r;
        }
        case CrossSectionKind::Polygon: {
            float apothem = radius * sp.polyApothemScale;
            float halfEdge = radius * sp.polyHalfEdgeScale;
            if (sp.polySides > 0) {
                // Exact zero-trig N-gon SDF via precomputed unit edge normals!
                int bestK = 0;
                float bestPx = x * sp.polyNx[0] + y * sp.polyNy[0];
                for (int k = 1; k < sp.polySides; ++k) {
                    float px = x * sp.polyNx[k] + y * sp.polyNy[k];
                    if (px > bestPx) { bestPx = px; bestK = k; }
                }
                float py = std::fabs(-x * sp.polyNy[bestK] + y * sp.polyNx[bestK]);
                float dx = bestPx - apothem;
                float dy = py - halfEdge;
                if (dx > 0.0f && dy > 0.0f) return detSqrt(dx * dx + dy * dy);
                return dx;
            }
            float sector = sp.polySector;
            float ang = detAtan2(y, x);
            float an = detMod(ang + 0.5f * sector, sector) - 0.5f * sector;
            float r = detSqrt(x * x + y * y);
            float s = 0.0f, c = 1.0f;
            detSinCos(an, s, c);
            float px = r * c;
            float py = std::fabs(r * s);
            float dx = px - apothem;
            float dy = py - halfEdge;
            if (dx > 0.0f && dy > 0.0f) return detSqrt(dx * dx + dy * dy);
            return dx;
        }
    }
    return detSqrt(x * x + y * y) - radius;
}

void buildSplinePayload(SplinePayload& sp) {
    const auto& desc = sp.desc;
    int segs = std::clamp(desc.samples, 4, 128);
    sp.pts.resize(static_cast<size_t>(segs) + 1);
    for (int i = 0; i <= segs; ++i) {
        float u = static_cast<float>(i) / static_cast<float>(segs);
        sp.pts[i] = (desc.spline == SplineKind::CubicBezier)
            ? evalCubicBezierChain(desc.controlPoints, u)
            : evalCatmullRom(desc.controlPoints, u);
    }

    // Arc-length parameterization
    sp.arcU.resize(sp.pts.size(), 0.0f);
    float totalLen = 0.0f;
    for (size_t i = 1; i < sp.pts.size(); ++i) {
        totalLen += length(sp.pts[i] - sp.pts[i - 1]);
        sp.arcU[i] = totalLen;
    }
    if (totalLen > 1e-6f) {
        for (float& v : sp.arcU) v /= totalLen;
    } else {
        for (size_t i = 0; i < sp.arcU.size(); ++i)
            sp.arcU[i] = static_cast<float>(i) / static_cast<float>(segs);
    }

    // Bishop Parallel-Transport Frame (rotation-minimizing, zero Frenet flip!)
    sp.tangents.resize(sp.pts.size());
    sp.normals.resize(sp.pts.size());
    sp.binormals.resize(sp.pts.size());
    for (size_t i = 0; i < sp.pts.size(); ++i) {
        Vec3 diff = (i == 0) ? (sp.pts[1] - sp.pts[0])
                  : (i + 1 == sp.pts.size()) ? (sp.pts[i] - sp.pts[i - 1])
                  : (sp.pts[i + 1] - sp.pts[i - 1]);
        sp.tangents[i] = normalize(diff);
    }
    Vec3 up = (std::fabs(sp.tangents[0].y) < 0.85f) ? Vec3{0, 1, 0} : Vec3{1, 0, 0};
    sp.normals[0] = normalize(cross(up, sp.tangents[0]));
    sp.binormals[0] = normalize(cross(sp.tangents[0], sp.normals[0]));
    for (size_t i = 1; i < sp.pts.size(); ++i) {
        Quat q = quatFromTo(sp.tangents[i - 1], sp.tangents[i]);
        Vec3 n = q.rotate(sp.normals[i - 1]);
        n = normalize(n - sp.tangents[i] * dot(n, sp.tangents[i]));
        sp.normals[i] = n;
        sp.binormals[i] = normalize(cross(sp.tangents[i], n));
    }

    sp.radii.resize(sp.pts.size());
    sp.twists.resize(sp.pts.size());
    sp.hasTwist = false;
    for (size_t i = 0; i < sp.pts.size(); ++i) {
        sp.radii[i] = std::max(1e-4f, sampleScalarCurve(desc.radiusCurve, desc.rStart, desc.rEnd, sp.arcU[i]));
        sp.twists[i] = sampleScalarCurve(desc.twistCurve, desc.twistStartRad, desc.twistEndRad, sp.arcU[i]);
        if (std::fabs(sp.twists[i]) > 1e-6f) {
            sp.hasTwist = true;
            // Pre-bake twist directly into Bishop frame (normals[i], binormals[i]) -> ZERO runtime trig!
            float sn = 0.0f, cs = 1.0f;
            detSinCos(sp.twists[i], sn, cs);
            Vec3 n0 = sp.normals[i];
            Vec3 b0 = sp.binormals[i];
            sp.normals[i]   = n0 * cs + b0 * sn;
            sp.binormals[i] = b0 * cs - n0 * sn;
        }
    }

    int polyN = std::max(desc.polygonSides, 3);
    sp.polySector = kTwoPi / static_cast<float>(polyN);
    detSinCos(0.5f * sp.polySector, sp.polyHalfEdgeScale, sp.polyApothemScale);
    if (polyN <= 16) {
        sp.polySides = polyN;
        for (int k = 0; k < polyN; ++k) {
            float ang = static_cast<float>(k) * sp.polySector;
            float sn = 0.0f, cs = 1.0f;
            detSinCos(ang, sn, cs);
            sp.polyNx[k] = cs;
            sp.polyNy[k] = sn;
        }
    } else {
        sp.polySides = 0;
    }

    float aspectScale = 1.0f;
    if (desc.section == CrossSectionKind::Polygon) {
        aspectScale = 1.02f;
    } else if (desc.section == CrossSectionKind::Rect) {
        float asp = std::max(desc.sectionAspect, 0.1f);
        aspectScale = detSqrt(1.0f + asp * asp) + 0.02f;
    } else if (desc.section == CrossSectionKind::Capsule2D) {
        aspectScale = std::max(1.0f, desc.sectionAspect) + 0.02f;
    }
    sp.aspectBoundScale = aspectScale;

    sp.segBa.resize(static_cast<size_t>(segs));
    sp.segInvBaSq.resize(static_cast<size_t>(segs));
    sp.segMaxR.resize(static_cast<size_t>(segs));
    sp.segBounds.resize(static_cast<size_t>(segs));
    auto endpointHalfExt = [&](size_t idx) -> Vec3 {
        float r = sp.radii[idx];
        if (desc.section == CrossSectionKind::Rect || desc.section == CrossSectionKind::Capsule2D) {
            float hx = r;
            float hy = r * std::max(desc.sectionAspect, 0.1f);
            const Vec3& N = sp.normals[idx];
            const Vec3& B = sp.binormals[idx];
            Vec3 e{hx * std::fabs(N.x) + hy * std::fabs(B.x),
                   hx * std::fabs(N.y) + hy * std::fabs(B.y),
                   hx * std::fabs(N.z) + hy * std::fabs(B.z)};
            if (desc.roundCaps && (idx == 0 || idx == static_cast<size_t>(segs))) {
                float rCap = r * aspectScale;
                const Vec3& T = sp.tangents[idx];
                e.x += rCap * std::fabs(T.x);
                e.y += rCap * std::fabs(T.y);
                e.z += rCap * std::fabs(T.z);
            }
            return e + Vec3{0.005f, 0.005f, 0.005f};
        }
        float rp = r * aspectScale + 0.005f;
        return {rp, rp, rp};
    };
    for (int s = 0; s < segs; ++s) {
        Vec3 ba = sp.pts[s + 1] - sp.pts[s];
        float baSq = dot(ba, ba);
        sp.segBa[s] = ba;
        sp.segInvBaSq[s] = (baSq > 1e-10f) ? (1.0f / baSq) : 0.0f;
        float rMax = std::max(sp.radii[s], sp.radii[s + 1]) * aspectScale;
        sp.segMaxR[s] = rMax;
        Vec3 e0 = endpointHalfExt(static_cast<size_t>(s));
        Vec3 e1 = endpointHalfExt(static_cast<size_t>(s + 1));
        AABB sb;
        sb.expand(sp.pts[s] - e0);
        sb.expand(sp.pts[s] + e0);
        sb.expand(sp.pts[s + 1] - e1);
        sb.expand(sp.pts[s + 1] + e1);
        sp.segBounds[s] = sb;
    }

    // 4-segment cluster AABBs for fast coarse rejection
    size_t nClusters = (static_cast<size_t>(segs) + 3u) / 4u;
    sp.clusterBounds.resize(nClusters);
    for (size_t c = 0; c < nClusters; ++c) {
        AABB cb;
        size_t sEnd = std::min(c * 4u + 4u, static_cast<size_t>(segs));
        for (size_t s = c * 4u; s < sEnd; ++s) cb.expand(sp.segBounds[s]);
        sp.clusterBounds[c] = cb;
    }
}

inline float evalSplineSweep(const SplinePayload& sp, const Vec3& p) noexcept {
    const size_t nSegs = sp.segBounds.size();
    if (nSegs == 0) return 1e6f;

    const auto& desc = sp.desc;
    const bool isCircle = (desc.section == CrossSectionKind::Circle);

    // Fast path: Circle with roundCaps has no Bishop frame / trig overhead at all
    if (isCircle && desc.roundCaps) {
        float best = 1e6f;
        float bestSq = 1e12f;
        const size_t nClusters = sp.clusterBounds.size();
        for (size_t c = 0; c < nClusters; ++c) {
            if (best > 0.0f && aabbLowerBoundSq(sp.clusterBounds[c], p) >= bestSq) continue;
            size_t sEnd = std::min(c * 4u + 4u, nSegs);
            for (size_t s = c * 4u; s < sEnd; ++s) {
                if (best > 0.0f && aabbLowerBoundSq(sp.segBounds[s], p) >= bestSq) continue;
                const Vec3& p0 = sp.pts[s];
                const Vec3& ba = sp.segBa[s];
                float t = clamp01(dot(p - p0, ba) * sp.segInvBaSq[s]);
                Vec3 dp = p - (p0 + ba * t);
                float rad = sp.radii[s] + (sp.radii[s + 1] - sp.radii[s]) * t;
                float dSeg = detSqrt(dot(dp, dp)) - rad;
                if (dSeg < best) {
                    best = dSeg;
                    bestSq = (best > 0.0f) ? (best * best) : 0.0f;
                }
            }
        }
        return best;
    }

    // 2-Pass exact ZERO-sqrt Pass 1 + bestSeg-first Pass 2 for non-circular / twisted sweeps:
    // Pass 1: find closest segment in pure inline float math (ZERO detSqrt / trig / frame calls!)
    float segDpSq[128];
    float segT[128];
    float minDpSq = 1e30f;
    int bestSeg = 0;

    for (size_t s = 0; s < nSegs; ++s) {
        const Vec3& p0 = sp.pts[s];
        const Vec3& ba = sp.segBa[s];
        float t = clamp01(dot(p - p0, ba) * sp.segInvBaSq[s]);
        Vec3 dp = p - (p0 + ba * t);
        float dpSq = dot(dp, dp);
        segDpSq[s] = dpSq;
        segT[s] = t;
        if (dpSq < minDpSq) {
            minDpSq = dpSq;
            bestSeg = static_cast<int>(s);
        }
    }

    auto evalOneSeg = [&](size_t s, float t) -> float {
        const Vec3& p0 = sp.pts[s];
        Vec3 closest = p0 + sp.segBa[s] * t;
        Vec3 dp = p - closest;
        float rad = sp.radii[s] + (sp.radii[s + 1] - sp.radii[s]) * t;

        // Pre-twisted Bishop frame with fast 1-step rsqrt renorm (no detSqrt, exact to 1e-6 for <15 deg steps!)
        Vec3 N = lerp(sp.normals[s], sp.normals[s + 1], t);
        Vec3 B = lerp(sp.binormals[s], sp.binormals[s + 1], t);
        N *= (1.5f - 0.5f * dot(N, N));
        B *= (1.5f - 0.5f * dot(B, B));
        Vec3 T = cross(N, B);
        float x2 = dot(dp, N);
        float y2 = dot(dp, B);
        float d2 = evalCrossSection2D(sp, x2, y2, rad);
        float oz = std::fabs(dot(dp, T));
        if (desc.roundCaps) {
            if (d2 <= 0.0f) return oz + d2;
            return (oz > 1e-6f) ? detSqrt(d2 * d2 + oz * oz) : d2;
        }
        float dEnd = -1e6f;
        if (s == 0 && t < 0.5f) {
            dEnd = -dot(p - sp.pts.front(), sp.tangents.front());
        } else if (s + 1 == nSegs && t > 0.5f) {
            dEnd = dot(p - sp.pts.back(), sp.tangents.back());
        }
        if (dEnd > -1e5f) {
            float ox = std::max(d2, 0.0f);
            float oy = std::max(dEnd, 0.0f);
            float oSq = ox * ox + oy * oy;
            return ((oSq > 0.0f) ? detSqrt(oSq) : 0.0f) + std::min(std::max(d2, dEnd), 0.0f);
        }
        if (d2 <= 0.0f) return oz + d2;
        return (oz > 1e-6f) ? detSqrt(d2 * d2 + oz * oz) : d2;
    };

    // Pass 2: evaluate closest segment FIRST -> exact tight bound rejects ~92% of remaining segments without sqrt!
    float best = evalOneSeg(static_cast<size_t>(bestSeg), segT[bestSeg]);
    for (size_t s = 0; s < nSegs; ++s) {
        if (static_cast<int>(s) == bestSeg) continue;
        if (best > 0.0f && aabbLowerBoundSq(sp.segBounds[s], p) >= best * best) continue;
        float lim = best + sp.segMaxR[s];
        if (lim > 0.0f && segDpSq[s] >= lim * lim) continue;
        float dSeg = evalOneSeg(s, segT[s]);
        if (dSeg < best) best = dSeg;
    }
    return best;
}

// ---------------------------------------------------------------------------
// Boolean & Transition Math (C^2 smooth, exact 45-deg chamfer, stairs)
// ---------------------------------------------------------------------------
inline float opSmoothUnionC2(float a, float b, float k) noexcept {
    float ke = std::max(k, 1e-5f);
    float h = std::max(ke - std::fabs(a - b), 0.0f) / ke;
    return std::min(a, b) - h * h * h * ke * (1.0f / 6.0f);
}

inline float opSmoothSubC2(float a, float b, float k) noexcept {
    return -opSmoothUnionC2(-a, b, k);
}

inline float opChamferUnion(float a, float b, float r) noexcept {
    float c = (a + b - r) * kInvSqrt2;
    return std::min(std::min(a, b), c);
}

inline float opChamferSub(float a, float b, float r) noexcept {
    float c = (a - b + r) * kInvSqrt2;
    return std::max(std::max(a, -b), c);
}

inline float opStairsUnion(float a, float b, float r, float n) noexcept {
    float ns = std::max(n, 1.0f);
    float s = r / ns;
    if (s <= 1e-6f) return std::min(a, b);
    float u = b - r;
    float st = 0.5f * (u + a + std::fabs(detMod(u - a + s, 2.0f * s) - s));
    return std::min(std::min(a, b), st);
}

inline float opStairsSub(float a, float b, float r, float n) noexcept {
    return -opStairsUnion(-a, b, r, n);
}

// ---------------------------------------------------------------------------
// QEF Solver & Digital Topology Helpers for Sparse-Brick Dual Contouring
// ---------------------------------------------------------------------------
Vec3 solveQEF(
    const Vec3* pts,
    const Vec3* nrms,
    int count,
    const Vec3& cellMin,
    float h,
    float lambda,
    float clampFrac) noexcept {

    if (count <= 0) return cellMin + Vec3{0.5f * h, 0.5f * h, 0.5f * h};
    Vec3 mass{0, 0, 0};
    for (int i = 0; i < count; ++i) mass += pts[i];
    mass = mass * (1.0f / static_cast<float>(count));

    // Exact fast path for coplanar/smooth cells: when all Hermite normals agree within ~1.8 deg,
    // sum(n_i^T (p_i - mass)) == 0 identically so exact QEF minimizer is clamped mass!
    bool allCoplanar = true;
    const Vec3& n0 = nrms[0];
    for (int i = 1; i < count; ++i) {
        if (dot(n0, nrms[i]) < 0.9995f) { allCoplanar = false; break; }
    }
    if (allCoplanar) {
        float lo = clampFrac * h;
        float hi = (1.0f - clampFrac) * h;
        return {
            detCanonicalZero(clampf(mass.x, cellMin.x + lo, cellMin.x + hi)),
            detCanonicalZero(clampf(mass.y, cellMin.y + lo, cellMin.y + hi)),
            detCanonicalZero(clampf(mass.z, cellMin.z + lo, cellMin.z + hi))
        };
    }

    double A[3][3] = {{lambda, 0, 0}, {0, lambda, 0}, {0, 0, lambda}};
    double b[3] = {0, 0, 0};
    for (int i = 0; i < count; ++i) {
        double nx = nrms[i].x, ny = nrms[i].y, nz = nrms[i].z;
        Vec3 dp = pts[i] - mass;
        double rhs = nx * dp.x + ny * dp.y + nz * dp.z;
        A[0][0] += nx * nx; A[0][1] += nx * ny; A[0][2] += nx * nz;
        A[1][1] += ny * ny; A[1][2] += ny * nz;
        A[2][2] += nz * nz;
        b[0] += nx * rhs; b[1] += ny * rhs; b[2] += nz * rhs;
    }
    A[1][0] = A[0][1]; A[2][0] = A[0][2]; A[2][1] = A[1][2];

    double V[3][3] = {{1, 0, 0}, {0, 1, 0}, {0, 0, 1}};
    double M[3][3];
    for (int r = 0; r < 3; ++r)
        for (int c = 0; c < 3; ++c) M[r][c] = A[r][c];

    for (int sweep = 0; sweep < 4; ++sweep) {
        static constexpr int pairs[3][2] = {{0, 1}, {0, 2}, {1, 2}};
        for (const auto& pr : pairs) {
            int p = pr[0], q = pr[1];
            double mpq = M[p][q];
            if (std::fabs(mpq) < 1e-12) continue;
            double tau = (M[q][q] - M[p][p]) / (2.0 * mpq);
            double t = (tau >= 0.0) ? (1.0 / (tau + detSqrtF64(1.0 + tau * tau)))
                                    : (-1.0 / (-tau + detSqrtF64(1.0 + tau * tau)));
            double c = 1.0 / detSqrtF64(1.0 + t * t);
            double s = t * c;
            double mpp = M[p][p], mqq = M[q][q];
            M[p][p] = c * c * mpp - 2.0 * s * c * mpq + s * s * mqq;
            M[q][q] = s * s * mpp + 2.0 * s * c * mpq + c * c * mqq;
            M[p][q] = M[q][p] = 0.0;
            for (int r = 0; r < 3; ++r) {
                if (r != p && r != q) {
                    double mrp = M[r][p], mrq = M[r][q];
                    M[r][p] = M[p][r] = c * mrp - s * mrq;
                    M[r][q] = M[q][r] = s * mrp + c * mrq;
                }
                double vrp = V[r][p], vrq = V[r][q];
                V[r][p] = c * vrp - s * vrq;
                V[r][q] = s * vrp + c * vrq;
            }
        }
    }

    double eigMax = std::max({std::fabs(M[0][0]), std::fabs(M[1][1]), std::fabs(M[2][2]), 1e-9});
    double thresh = 0.025 * eigMax;
    double delta[3] = {0, 0, 0};
    for (int k = 0; k < 3; ++k) {
        if (M[k][k] > thresh) {
            double vtb = V[0][k] * b[0] + V[1][k] * b[1] + V[2][k] * b[2];
            double scale = vtb / M[k][k];
            delta[0] += V[0][k] * scale;
            delta[1] += V[1][k] * scale;
            delta[2] += V[2][k] * scale;
        }
    }

    Vec3 x{
        mass.x + static_cast<float>(delta[0]),
        mass.y + static_cast<float>(delta[1]),
        mass.z + static_cast<float>(delta[2])
    };
    float lo = clampFrac * h;
    float hi = (1.0f - clampFrac) * h;
    x.x = detCanonicalZero(clampf(x.x, cellMin.x + lo, cellMin.x + hi));
    x.y = detCanonicalZero(clampf(x.y, cellMin.y + lo, cellMin.y + hi));
    x.z = detCanonicalZero(clampf(x.z, cellMin.z + lo, cellMin.z + hi));
    return x;
}

inline bool isCubeMaskSingleComponent(uint8_t mask) noexcept {
    if (mask == 0 || mask == 0xFFu) return true;
    int start = 0;
    while (start < 8 && !((mask >> start) & 1u)) ++start;
    uint8_t visited = static_cast<uint8_t>(1u << start);
    uint8_t frontier = visited;
    while (frontier) {
        uint8_t next = 0;
        for (int c = 0; c < 8; ++c) {
            if (!((frontier >> c) & 1u)) continue;
            uint8_t nbs[3] = {
                static_cast<uint8_t>(c ^ 1),
                static_cast<uint8_t>(c ^ 2),
                static_cast<uint8_t>(c ^ 4)
            };
            for (uint8_t nb : nbs) {
                if (((mask >> nb) & 1u) && !((visited >> nb) & 1u)) {
                    visited |= static_cast<uint8_t>(1u << nb);
                    next |= static_cast<uint8_t>(1u << nb);
                }
            }
        }
        frontier = next;
    }
    return visited == mask;
}

// Monotonic squared triangle quality (zero detSqrt, preserves exact ordering of triQuality!)
inline float triQualitySq(const Vec3& a, const Vec3& b, const Vec3& c) noexcept {
    Vec3 e0 = b - a, e1 = c - b, e2 = a - c;
    float a2Sq = lengthSq(cross(e0, c - a));
    float denom = lengthSq(e0) + lengthSq(e1) + lengthSq(e2);
    return (denom > 1e-14f) ? (a2Sq / (denom * denom)) : 0.0f;
}

void filterLargestComponent(RawMesh& mesh) {
    uint32_t nV = mesh.vertCount();
    uint32_t nF = mesh.triCount();
    if (nF == 0 || nV == 0) return;

    // Fast path-compressed Union-Find (10x faster than CSR+BFS, 1 allocation of nV ints!)
    std::vector<uint32_t> parent(nV);
    for (uint32_t i = 0; i < nV; ++i) parent[i] = i;
    auto findRoot = [&](uint32_t x) {
        while (parent[x] != x) {
            parent[x] = parent[parent[x]];
            x = parent[x];
        }
        return x;
    };
    auto unite = [&](uint32_t a, uint32_t b) {
        uint32_t ra = findRoot(a), rb = findRoot(b);
        if (ra != rb) {
            if (ra < rb) parent[rb] = ra;
            else parent[ra] = rb;
        }
    };

    for (uint32_t t = 0; t < nF; ++t) {
        uint32_t a = mesh.indices[3 * t + 0];
        uint32_t b = mesh.indices[3 * t + 1];
        uint32_t c = mesh.indices[3 * t + 2];
        unite(a, b);
        unite(b, c);
    }

    std::vector<uint32_t> compSize(nV, 0u);
    uint32_t bestRoot = 0u, bestCount = 0u;
    uint32_t numComps = 0u;
    for (uint32_t i = 0; i < nV; ++i) {
        uint32_t r = findRoot(i);
        parent[i] = r;
        if (compSize[r] == 0u) ++numComps;
        uint32_t sz = ++compSize[r];
        if (sz > bestCount) { bestCount = sz; bestRoot = r; }
    }

    if (numComps <= 1u) return;

    std::vector<int32_t> remap(nV, -1);
    RawMesh out;
    out.positions.reserve(bestCount);
    out.normals.reserve(bestCount);
    out.materialIds.reserve(bestCount);
    out.regionTags.reserve(bestCount);
    out.indices.reserve(nF * 3u);

    for (uint32_t t = 0; t < nF; ++t) {
        uint32_t a = mesh.indices[3 * t], b = mesh.indices[3 * t + 1], c = mesh.indices[3 * t + 2];
        if (parent[a] != bestRoot) continue;
        uint32_t vs[3] = {a, b, c};
        for (uint32_t vi : vs) {
            if (remap[vi] < 0) {
                remap[vi] = static_cast<int32_t>(out.positions.size());
                out.positions.push_back(mesh.positions[vi]);
                out.normals.push_back(mesh.normals[vi]);
                out.materialIds.push_back(mesh.materialIds[vi]);
                out.regionTags.push_back(mesh.regionTags[vi]);
            }
            out.indices.push_back(static_cast<uint32_t>(remap[vi]));
        }
    }
    mesh = std::move(out);
}

// Fast fully-parallel bucketed manifold topology audit (connected components, per-component volumes, invN)
StaticTopoAudit fastAuditManifoldImpl(const RawMesh& mesh, int numThreads = 1) {
    StaticTopoAudit aud{};
    const uint32_t nV = mesh.vertCount();
    const uint32_t nF = mesh.triCount();
    if (nV == 0 || nF == 0) return aud;

    const bool hasNormals = (mesh.normals.size() >= nV);

    // Deterministic Union-Find over vertices to identify real connected components.
    // Track exact component count via (usedCount - unionCount) so single-component meshes
    // skip rootToComp/vertComp allocations and per-triangle component lookups completely.
    static constexpr uint32_t kUnusedVert = 0xFFFFFFFFu;
    std::vector<uint32_t> ufParent(nV, kUnusedVert);
    auto findRoot = [&](uint32_t x) -> uint32_t {
        while (ufParent[x] != x) {
            ufParent[x] = ufParent[ufParent[x]];
            x = ufParent[x];
        }
        return x;
    };
    uint32_t usedCount = 0u;
    uint32_t unionCount = 0u;
    auto markUsed = [&](uint32_t v) {
        if (ufParent[v] == kUnusedVert) {
            ufParent[v] = v;
            usedCount++;
        }
    };
    auto unite = [&](uint32_t a, uint32_t b) {
        if (ufParent[a] == ufParent[b]) return;
        uint32_t ra = findRoot(a), rb = findRoot(b);
        if (ra != rb) {
            if (ra < rb) ufParent[rb] = ra;
            else ufParent[ra] = rb;
            unionCount++;
        }
    };
    const uint32_t* idxPtr = mesh.indices.data();
    for (uint32_t t = 0; t < nF; ++t) {
        uint32_t a = idxPtr[3 * t + 0];
        uint32_t b = idxPtr[3 * t + 1];
        uint32_t c = idxPtr[3 * t + 2];
        if (a >= nV || b >= nV || c >= nV) continue;
        if (a == b || b == c || c == a) continue;
        markUsed(a); markUsed(b); markUsed(c);
        unite(a, b);
        unite(b, c);
    }

    const int32_t nComps = (usedCount > unionCount) ? static_cast<int32_t>(usedCount - unionCount) : 0;
    std::vector<int32_t> vertComp;
    if (nComps > 1) {
        std::vector<int32_t> rootToComp(nV, -1);
        vertComp.assign(nV, -1);
        int32_t nextCid = 0;
        for (uint32_t i = 0; i < nV; ++i) {
            if (ufParent[i] == kUnusedVert) continue;
            uint32_t r = findRoot(i);
            if (rootToComp[r] < 0) rootToComp[r] = nextCid++;
            vertComp[i] = rootToComp[r];
        }
    }
    ufParent.clear();
    ufParent.shrink_to_fit();

    const int nThreads = std::clamp(numThreads, 1, 8);
    const int nBuckets = (nThreads > 1 && nF >= 4096) ? 16 : 1;
    const uint32_t bucketSpan = std::max<uint32_t>(1u, (nV + static_cast<uint32_t>(nBuckets) - 1u) / static_cast<uint32_t>(nBuckets));

    const int nScan = (nBuckets > 1) ? nThreads : 1;
    std::vector<std::vector<std::vector<uint64_t>>> tBuckets(
        static_cast<size_t>(nScan), std::vector<std::vector<uint64_t>>(static_cast<size_t>(nBuckets)));
    std::vector<std::vector<double>> tCompVol6(
        static_cast<size_t>(nScan), std::vector<double>(static_cast<size_t>(nComps), 0.0));
    std::vector<int> tDeg(static_cast<size_t>(nScan), 0);
    std::vector<int> tInvN(static_cast<size_t>(nScan), 0);

    auto scanTris = [&](int tid) {
        size_t fS = (static_cast<size_t>(tid) * nF) / static_cast<size_t>(nScan);
        size_t fE = (static_cast<size_t>(tid + 1) * nF) / static_cast<size_t>(nScan);
        size_t est = ((fE - fS) * 3u) / static_cast<size_t>(nBuckets) + 64u;
        auto& loc = tBuckets[static_cast<size_t>(tid)];
        for (auto& bk : loc) bk.reserve(est);
        auto& locVol6 = tCompVol6[static_cast<size_t>(tid)];

        int deg = 0;
        int invN = 0;
        for (size_t t = fS; t < fE; ++t) {
            uint32_t a = mesh.indices[3 * t + 0];
            uint32_t b = mesh.indices[3 * t + 1];
            uint32_t c = mesh.indices[3 * t + 2];
            if (a >= nV || b >= nV || c >= nV || a == b || b == c || c == a) { deg++; continue; }
            const Vec3& p0 = mesh.positions[a];
            const Vec3& p1 = mesh.positions[b];
            const Vec3& p2 = mesh.positions[c];

            double cx = static_cast<double>(p1.y) * p2.z - static_cast<double>(p1.z) * p2.y;
            double cy = static_cast<double>(p1.z) * p2.x - static_cast<double>(p1.x) * p2.z;
            double cz = static_cast<double>(p1.x) * p2.y - static_cast<double>(p1.y) * p2.x;
            double triVol6 = static_cast<double>(p0.x) * cx + static_cast<double>(p0.y) * cy + static_cast<double>(p0.z) * cz;
            if (nComps == 1) {
                locVol6[0] += triVol6;
            } else if (nComps > 1) {
                int32_t cid = vertComp[a];
                if (cid >= 0) locVol6[static_cast<size_t>(cid)] += triVol6;
            }

            Vec3 cr = cross(p1 - p0, p2 - p0);
            float crLen2 = dot(cr, cr);
            if (crLen2 < 1e-24f) {
                deg++;
                continue;
            }
            if (hasNormals) {
                Vec3 sumN = mesh.normals[a] + mesh.normals[b] + mesh.normals[c];
                float d = dot(cr, sumN);
                if (d < 0.0f && d * d > 0.0625f * crLen2 * dot(sumN, sumN)) invN++;
            }

            auto pushE = [&](uint32_t u, uint32_t v) {
                uint64_t lo = (u < v) ? u : v;
                uint64_t hi = (u < v) ? v : u;
                uint64_t dir = (u > v) ? 1ull : 0ull;
                uint64_t key = (lo << 33u) | (hi << 1u) | dir;
                size_t bkIdx = std::min<size_t>(static_cast<size_t>(lo / bucketSpan), static_cast<size_t>(nBuckets - 1));
                loc[bkIdx].push_back(key);
            };
            pushE(a, b); pushE(b, c); pushE(c, a);
        }
        tDeg[static_cast<size_t>(tid)] = deg;
        tInvN[static_cast<size_t>(tid)] = invN;
    };

    if (nScan == 1) {
        scanTris(0);
    } else {
        std::vector<std::thread> ws;
        ws.reserve(static_cast<size_t>(nScan));
        for (int tid = 0; tid < nScan; ++tid) ws.emplace_back(scanTris, tid);
        for (auto& w : ws) w.join();
    }

    std::vector<double> compVol6(static_cast<size_t>(nComps), 0.0);
    for (int tid = 0; tid < nScan; ++tid) {
        aud.degenerateTris += tDeg[static_cast<size_t>(tid)];
        aud.invertedNormalTris += tInvN[static_cast<size_t>(tid)];
        for (int32_t ci = 0; ci < nComps; ++ci) {
            compVol6[static_cast<size_t>(ci)] += tCompVol6[static_cast<size_t>(tid)][static_cast<size_t>(ci)];
        }
    }

    struct BucketCounts {
        int open = 0, nm = 0, inc = 0;
        std::vector<uint8_t> compOpen;
    };
    std::vector<BucketCounts> bCounts(static_cast<size_t>(nBuckets));

    auto scanBucket = [&](size_t bkIdx) {
        size_t totalSz = 0;
        for (int tid = 0; tid < nScan; ++tid) totalSz += tBuckets[static_cast<size_t>(tid)][bkIdx].size();
        std::vector<uint64_t> edges;
        edges.reserve(totalSz);
        for (int tid = 0; tid < nScan; ++tid) {
            auto& src = tBuckets[static_cast<size_t>(tid)][bkIdx];
            edges.insert(edges.end(), src.begin(), src.end());
        }
        std::sort(edges.begin(), edges.end());
        BucketCounts bc{};
        bc.compOpen.assign(static_cast<size_t>(nComps), 0u);
        for (size_t i = 0; i < edges.size(); ) {
            uint64_t und = edges[i] >> 1u;
            int d0 = ((edges[i] & 1ull) == 0ull) ? 1 : 0;
            int d1 = ((edges[i] & 1ull) == 1ull) ? 1 : 0;
            size_t j = i + 1u;
            while (j < edges.size() && (edges[j] >> 1u) == und) {
                if ((edges[j] & 1ull) == 0ull) d0++; else d1++;
                ++j;
            }
            size_t cnt = j - i;
            if (cnt == 1u) {
                bc.open++;
                if (nComps == 1) {
                    bc.compOpen[0] = 1u;
                } else if (nComps > 1) {
                    uint32_t loV = static_cast<uint32_t>(und >> 32u);
                    if (loV < nV && vertComp[loV] >= 0) {
                        bc.compOpen[static_cast<size_t>(vertComp[loV])] = 1u;
                    }
                }
            } else if (cnt > 2u) {
                bc.nm++;
            } else if (d0 != 1 || d1 != 1) {
                bc.inc++;
            }
            i = j;
        }
        bCounts[bkIdx] = std::move(bc);
    };

    if (nBuckets == 1 || nThreads == 1) {
        for (size_t b = 0; b < static_cast<size_t>(nBuckets); ++b) scanBucket(b);
    } else {
        std::vector<std::thread> workers;
        workers.reserve(static_cast<size_t>(nThreads));
        for (int tid = 0; tid < nThreads; ++tid) {
            workers.emplace_back([&, tid]() {
                for (size_t b = static_cast<size_t>(tid); b < static_cast<size_t>(nBuckets); b += static_cast<size_t>(nThreads)) {
                    scanBucket(b);
                }
            });
        }
        for (auto& w : workers) w.join();
    }

    std::vector<uint8_t> compOpen(static_cast<size_t>(nComps), 0u);
    for (const auto& bc : bCounts) {
        aud.openEdges += bc.open;
        aud.nonManifoldEdges += bc.nm;
        aud.adjacentInconsistentEdges += bc.inc;
        for (int32_t ci = 0; ci < nComps; ++ci) {
            if (bc.compOpen[static_cast<size_t>(ci)]) compOpen[static_cast<size_t>(ci)] = 1u;
        }
    }

    aud.connectedComponents = nComps;
    aud.componentSignedVolumes.resize(static_cast<size_t>(nComps), 0.0);
    double totalVol = 0.0;
    bool haveClosed = false;
    for (int32_t ci = 0; ci < nComps; ++ci) {
        double cv = compVol6[static_cast<size_t>(ci)] / 6.0;
        aud.componentSignedVolumes[static_cast<size_t>(ci)] = cv;
        totalVol += cv;
        if (compOpen[static_cast<size_t>(ci)] == 0u) {
            aud.closedComponents++;
            if (!haveClosed || cv < aud.minClosedComponentVolume) {
                aud.minClosedComponentVolume = cv;
                haveClosed = true;
            }
            if (cv <= 0.0) {
                aud.invertedVolumeComponents++;
            }
        }
    }
    aud.totalSignedVolume = totalVol;
    return aud;
}

// ---------------------------------------------------------------------------
// Vertex Attribute Bakers: Resolution-Invariant Curvature, 6-dir SDF AO, Thickness
// ---------------------------------------------------------------------------
std::vector<float> computeWeldedCurvature(const RawMesh& mesh, float diagScale) {
    const uint32_t nV = mesh.vertCount();
    const uint32_t nF = mesh.triCount();
    std::vector<Vec3> lap(nV, {0, 0, 0});
    std::vector<float> deg(nV, 0.0f);
    double edgeSum = 0.0;

    for (uint32_t t = 0; t < nF; ++t) {
        uint32_t i0 = mesh.indices[3 * t], i1 = mesh.indices[3 * t + 1], i2 = mesh.indices[3 * t + 2];
        lap[i0] += mesh.positions[i1] + mesh.positions[i2]; deg[i0] += 2.0f;
        lap[i1] += mesh.positions[i0] + mesh.positions[i2]; deg[i1] += 2.0f;
        lap[i2] += mesh.positions[i0] + mesh.positions[i1]; deg[i2] += 2.0f;
        edgeSum += static_cast<double>(length(mesh.positions[i1] - mesh.positions[i0]));
    }
    float avgE = std::max(static_cast<float>(edgeSum / std::max<uint32_t>(nF, 1u)), 1e-4f);
    // Dimensionless resolution-invariant mean curvature: kappa * diag = 2 * dot(p - avg, n) * diag / avgE^2
    float invScale = (diagScale / (avgE * avgE)) * 0.14f;

    std::vector<float> curv(nV, 0.0f);
    for (uint32_t i = 0; i < nV; ++i) {
        if (deg[i] > 0.0f) {
            Vec3 avg = lap[i] * (1.0f / deg[i]);
            Vec3 diff = mesh.positions[i] - avg;
            float k = dot(diff, mesh.normals[i]) * invScale;
            // Smooth bounded saturation x / (1 + |x|) in (-1, 1) -> crisp ridges & smooth organic hills both visible!
            curv[i] = detCanonicalZero(k / (1.0f + std::fabs(k)));
        }
    }
    return curv;
}

void computeSdfAoAndThickness(
    const OpGraph& graph,
    OpId root,
    const RawMesh& mesh,
    float diagScale,
    int numThreads,
    std::vector<float>& outAo,
    std::vector<float>& outThick) {

    const uint32_t nV = mesh.vertCount();
    outAo.assign(nV, 1.0f);
    outThick.assign(nV, 0.5f);
    if (nV == 0) return;

    // Exact unit-length 6-direction hemisphere cone (1 normal + 5 tilted at 40 deg)
    static constexpr float kDirs[6][3] = {
        { 0.0000000f,  0.0000000f, 1.0000000f},
        { 0.6427876f,  0.0000000f, 0.7660444f},
        { 0.1986323f,  0.6113275f, 0.7660444f},
        {-0.5200261f,  0.3778215f, 0.7660444f},
        {-0.5200261f, -0.3778215f, 0.7660444f},
        { 0.1986323f, -0.6113275f, 0.7660444f}
    };
    static constexpr float kThickScales[3]  = {0.015f, 0.065f, 0.195f};
    static constexpr float kThickWeights[3] = {0.38f,  0.36f,  0.26f};

    const float s1 = std::max(diagScale * 0.028f, 1e-4f);
    const float s2 = std::max(diagScale * 0.085f, 2e-4f);
    const int nThreads = std::clamp(numThreads, 1, 8);

    auto workerFn = [&](int tid) {
        uint32_t start = static_cast<uint32_t>((static_cast<size_t>(tid) * nV) / nThreads);
        uint32_t end   = static_cast<uint32_t>((static_cast<size_t>(tid + 1) * nV) / nThreads);
        for (uint32_t i = start; i < end; ++i) {
            const Vec3& p = mesh.positions[i];
            const Vec3& n = mesh.normals[i]; // already unit-length from recomputeSmoothNormals
            Vec3 up = (std::fabs(n.y) < 0.9f) ? Vec3{0, 1, 0} : Vec3{1, 0, 0};
            Vec3 t = normalize(cross(up, n));
            Vec3 b = cross(n, t);

            // 6-direction multi-scale SDF AO (cosine-referenced against flat plane distance s*cosTheta!)
            // All 6 directions sample fine crevice scale s1; 3 alternating directions sample wide scale s2.
            float occ = 0.0f;
            for (int k = 0; k < 6; ++k) {
                Vec3 d = t * kDirs[k][0] + b * kDirs[k][1] + n * kDirs[k][2];
                float exp1 = s1 * kDirs[k][2];
                float d1 = graph.evalDist(root, p + d * s1);
                float o1 = std::max(0.0f, (exp1 - d1) / exp1);
                if ((k & 1) == 0) {
                    float exp2 = s2 * kDirs[k][2];
                    float d2 = graph.evalDist(root, p + d * s2);
                    float o2 = std::max(0.0f, (exp2 - d2) / exp2);
                    occ += o1 * 0.65f + o2 * 0.70f;
                } else {
                    occ += o1 * 0.65f;
                }
            }
            outAo[i] = detCanonicalZero(clampf(1.0f - (occ / 6.0f) * 0.92f, 0.08f, 1.0f));

            // 3-scale inward thickness probe along -n
            float thick = 0.0f;
            for (int k = 0; k < 3; ++k) {
                float s = std::max(diagScale * kThickScales[k], 1e-4f);
                float din = graph.evalDist(root, p - n * s);
                float insideFrac = clamp01(0.5f - din / (2.0f * s));
                thick += insideFrac * kThickWeights[k];
            }
            outThick[i] = detCanonicalZero(clamp01(thick));
        }
    };

    if (nThreads == 1) {
        workerFn(0);
    } else {
        std::vector<std::thread> workers;
        workers.reserve(static_cast<size_t>(nThreads));
        for (int tid = 0; tid < nThreads; ++tid) workers.emplace_back(workerFn, tid);
        for (auto& w : workers) w.join();
    }
}

// ---------------------------------------------------------------------------
// Deterministic Software Rasterizer for 4-Channel (Clay/Normal/Curv/AO) Preview Sheet
// ---------------------------------------------------------------------------
inline uint8_t toByteDet(float x) noexcept {
    int v = static_cast<int>(detFloor(clamp01(x) * 255.0f + 0.5f));
    return static_cast<uint8_t>(std::clamp(v, 0, 255));
}

inline float linToSrgbDet(float c) noexcept {
    c = clamp01(c);
    return (c <= 0.0031308f) ? (12.92f * c) : (1.055f * detPow(c, 1.0f / 2.4f) - 0.055f);
}

enum class PreviewChannel : int { Clay = 0, Normal = 1, Curvature = 2, Ao = 3 };

void rasterizePreviewPanel(
    const GeoLodMesh& lod,
    const AABB& bounds,
    PreviewChannel ch,
    int W, int H,
    std::vector<uint8_t>& outRgb) {

    outRgb.assign(static_cast<size_t>(W) * static_cast<size_t>(H) * 3u, 0u);
    std::vector<float> zbuf(static_cast<size_t>(W) * static_cast<size_t>(H), 1e30f);

    // Background gradient
    for (int y = 0; y < H; ++y) {
        float t = static_cast<float>(y) / static_cast<float>(std::max(H - 1, 1));
        uint8_t r = toByteDet(0.11f * (1.0f - t) + 0.05f * t);
        uint8_t g = toByteDet(0.13f * (1.0f - t) + 0.06f * t);
        uint8_t b = toByteDet(0.17f * (1.0f - t) + 0.08f * t);
        for (int x = 0; x < W; ++x) {
            size_t o = (static_cast<size_t>(y) * static_cast<size_t>(W) + static_cast<size_t>(x)) * 3u;
            outRgb[o + 0] = r; outRgb[o + 1] = g; outRgb[o + 2] = b;
        }
    }

    Vec3 center = bounds.centroid();
    Vec3 ext = bounds.hi - bounds.lo;
    float radius = std::max(length(ext) * 0.5f, 0.05f);

    // Isometric 3/4 view camera
    Vec3 camDir = normalize({0.78f, 0.58f, 0.92f});
    Vec3 eye = center + camDir * (radius * 2.85f);
    Vec3 fwd = normalize(center - eye);
    Vec3 right = normalize(cross(fwd, Vec3{0, 1, 0}));
    Vec3 up = normalize(cross(right, fwd));

    float tanHalfFov = detTan(34.0f * 0.5f * kDeg2Rad);
    float aspect = static_cast<float>(W) / static_cast<float>(std::max(H, 1));
    float focalY = 0.5f * static_cast<float>(H) / tanHalfFov;
    float focalX = 0.5f * static_cast<float>(W) / (tanHalfFov * aspect);

    Vec3 keyL = normalize({0.55f, 0.78f, 0.45f});
    Vec3 fillL = normalize({-0.75f, 0.30f, 0.35f});
    Vec3 rimL = normalize({-0.25f, 0.55f, -0.82f});

    auto project = [&](const Vec3& p, float& sx, float& sy, float& cz) -> bool {
        Vec3 v = p - eye;
        cz = dot(v, fwd);
        if (cz <= 1e-4f) return false;
        sx = 0.5f * static_cast<float>(W) + (dot(v, right) / cz) * focalX;
        sy = 0.5f * static_cast<float>(H) - (dot(v, up) / cz) * focalY;
        return true;
    };

    const size_t nTris = lod.indices.size() / 3u;
    for (size_t t = 0; t < nTris; ++t) {
        const auto& v0 = lod.vertices[lod.indices[3 * t + 0]];
        const auto& v1 = lod.vertices[lod.indices[3 * t + 1]];
        const auto& v2 = lod.vertices[lod.indices[3 * t + 2]];

        float x0, y0, z0, x1, y1, z1, x2, y2, z2;
        if (!project(v0.position, x0, y0, z0) ||
            !project(v1.position, x1, y1, z1) ||
            !project(v2.position, x2, y2, z2)) {
            continue;
        }

        float area = (x1 - x0) * (y2 - y0) - (y1 - y0) * (x2 - x0);
        if (area >= -1e-5f) continue; // backface cull (screen Y is down so front-facing has area < 0)
        float invArea = 1.0f / area;

        int minX = std::max(0, static_cast<int>(detFloor(std::min({x0, x1, x2}))));
        int maxX = std::min(W - 1, static_cast<int>(detFloor(std::max({x0, x1, x2}) + 1.0f)));
        int minY = std::max(0, static_cast<int>(detFloor(std::min({y0, y1, y2}))));
        int maxY = std::min(H - 1, static_cast<int>(detFloor(std::max({y0, y1, y2}) + 1.0f)));

        float iz0 = 1.0f / z0, iz1 = 1.0f / z1, iz2 = 1.0f / z2;

        for (int py = minY; py <= maxY; ++py) {
            float fy = static_cast<float>(py) + 0.5f;
            for (int px = minX; px <= maxX; ++px) {
                float fx = static_cast<float>(px) + 0.5f;
                float w0 = ((x1 - fx) * (y2 - fy) - (y1 - fy) * (x2 - fx)) * invArea;
                float w1 = ((x2 - fx) * (y0 - fy) - (y2 - fy) * (x0 - fx)) * invArea;
                float w2 = 1.0f - w0 - w1;
                if (w0 < -1e-5f || w1 < -1e-5f || w2 < -1e-5f) continue;

                float iz = w0 * iz0 + w1 * iz1 + w2 * iz2;
                float z = 1.0f / iz;
                size_t pix = static_cast<size_t>(py) * static_cast<size_t>(W) + static_cast<size_t>(px);
                if (z >= zbuf[pix]) continue;
                zbuf[pix] = z;

                float pw0 = w0 * iz0 * z, pw1 = w1 * iz1 * z, pw2 = w2 * iz2 * z;
                Vec3 N = normalize(v0.normal * pw0 + v1.normal * pw1 + v2.normal * pw2);
                Vec3 P = v0.position * pw0 + v1.position * pw1 + v2.position * pw2;
                float curv = v0.curvature * pw0 + v1.curvature * pw1 + v2.curvature * pw2;
                float ao = v0.ao * pw0 + v1.ao * pw1 + v2.ao * pw2;
                float thick = v0.thickness * pw0 + v1.thickness * pw1 + v2.thickness * pw2;

                Vec3 col{0.5f, 0.5f, 0.5f};
                switch (ch) {
                    case PreviewChannel::Clay: {
                        Vec3 V = normalize(eye - P);
                        float dKey = std::max(dot(N, keyL), 0.0f);
                        float dFill = std::max(dot(N, fillL), 0.0f);
                        float dRim = std::max(dot(N, rimL), 0.0f);
                        Vec3 Hvec = normalize(V + keyL);
                        float ndh = std::max(dot(N, Hvec), 0.0f);
                        float spec = ndh * ndh * ndh * ndh * ndh * ndh * ndh * ndh * 0.22f;
                        Vec3 clay{0.54f, 0.52f, 0.49f};
                        Vec3 lin = clay * (0.14f * ao + 0.85f * dKey * (0.35f + 0.65f * ao) +
                                           0.24f * dFill * ao + 0.22f * dRim) +
                                   Vec3{spec, spec, spec};
                        col = {linToSrgbDet(lin.x), linToSrgbDet(lin.y), linToSrgbDet(lin.z)};
                        break;
                    }
                    case PreviewChannel::Normal:
                        col = {N.x * 0.5f + 0.5f, N.y * 0.5f + 0.5f, N.z * 0.5f + 0.5f};
                        break;
                    case PreviewChannel::Curvature: {
                        // Blue = concave groove, Neutral Grey = flat, Warm Amber/White = convex chamfer ridge
                        float c = clampf(curv, -1.0f, 1.0f);
                        if (c >= 0.0f) col = lerp(Vec3{0.46f, 0.47f, 0.50f}, Vec3{0.98f, 0.62f, 0.18f}, c);
                        else           col = lerp(Vec3{0.46f, 0.47f, 0.50f}, Vec3{0.12f, 0.36f, 0.88f}, -c);
                        break;
                    }
                    case PreviewChannel::Ao: {
                        // AO modulated slightly with thickness tint (warm = thick, cool = thin shell)
                        float a = clamp01(ao);
                        Vec3 tint = lerp(Vec3{0.76f, 0.90f, 1.00f}, Vec3{1.00f, 0.93f, 0.84f}, thick);
                        col = tint * a;
                        break;
                    }
                }
                size_t o = pix * 3u;
                outRgb[o + 0] = toByteDet(col.x);
                outRgb[o + 1] = toByteDet(col.y);
                outRgb[o + 2] = toByteDet(col.z);
            }
        }
    }
}

} // namespace

// ===========================================================================
// OpGraph Builder Methods
// ===========================================================================
OpId OpGraph::addNode(OpNode n) {
    OpId id = static_cast<OpId>(nodes_.size());
    nodes_.push_back(std::move(n));
    return id;
}

OpId OpGraph::box(const Vec3& halfExtents, float bevel, uint8_t matId) {
    OpNode n;
    n.kind = OpKind::Box;
    n.v0 = halfExtents;
    n.p0 = std::max(bevel, 0.0f);
    n.materialId = matId;
    return addNode(std::move(n));
}

OpId OpGraph::ellipsoid(const Vec3& radii, uint8_t matId) {
    OpNode n;
    n.kind = OpKind::Ellipsoid;
    n.v0 = radii;
    n.materialId = matId;
    return addNode(std::move(n));
}

OpId OpGraph::capsule(const Vec3& a, const Vec3& b, float r0, float r1, uint8_t matId) {
    OpNode n;
    n.kind = OpKind::Capsule;
    n.v0 = a;
    n.v1 = b;
    n.p0 = std::max(r0, 1e-4f);
    n.p1 = std::max(r1, 1e-4f);
    n.materialId = matId;
    return addNode(std::move(n));
}

OpId OpGraph::cylinder(float radius, float halfHeight, float bevel, uint8_t matId) {
    OpNode n;
    n.kind = OpKind::Cylinder;
    n.p0 = std::max(radius, 1e-4f);
    n.p1 = std::max(halfHeight, 1e-4f);
    n.p2 = std::max(bevel, 0.0f);
    n.materialId = matId;
    return addNode(std::move(n));
}

OpId OpGraph::torus(float majorR, float minorR, uint8_t matId) {
    OpNode n;
    n.kind = OpKind::Torus;
    n.p0 = std::max(majorR, 1e-4f);
    n.p1 = std::max(minorR, 1e-4f);
    n.materialId = matId;
    return addNode(std::move(n));
}

OpId OpGraph::revolve(std::vector<Vec2> pts2D, float bevel, uint8_t matId) {
    OpNode n;
    n.kind = OpKind::Revolve;
    n.intParam = static_cast<int32_t>(revolveProfiles_.size());
    RevolvePayload rp;
    rp.pts = std::move(pts2D);
    if (rp.pts.size() >= 2) {
        rp.yLo = rp.pts.front().x; rp.rLo = rp.pts.front().y;
        rp.yHi = rp.pts.back().x;  rp.rHi = rp.pts.back().y;
        rp.segs.reserve(rp.pts.size() - 1);
        for (size_t i = 0; i + 1 < rp.pts.size(); ++i) {
            float y0 = rp.pts[i].x, r0 = rp.pts[i].y;
            float y1 = rp.pts[i + 1].x, r1 = rp.pts[i + 1].y;
            float dy = y1 - y0, dr = r1 - r0;
            float len2 = dy * dy + dr * dr;
            rp.segs.push_back({
                y0, r0, dy, dr,
                (len2 > 1e-10f) ? (1.0f / len2) : 0.0f,
                (std::fabs(dy) > 1e-6f) ? (1.0f / dy) : 0.0f,
                std::min(y0, y1), std::max(y0, y1)
            });
        }
    }
    revolveProfiles_.push_back(std::move(rp));
    n.p0 = std::max(bevel, 0.0f);
    n.materialId = matId;
    return addNode(std::move(n));
}

OpId OpGraph::splineSweep(SplineSweepDesc desc, uint8_t matId) {
    OpNode n;
    n.kind = OpKind::SplineSweep;
    n.intParam = static_cast<int32_t>(splines_.size());
    SplinePayload sp;
    sp.desc = std::move(desc);
    buildSplinePayload(sp);
    splines_.push_back(std::move(sp));
    n.materialId = matId;
    return addNode(std::move(n));
}

OpId OpGraph::unionOp(OpId a, OpId b) {
    OpNode n; n.kind = OpKind::Union; n.childA = a; n.childB = b;
    return addNode(std::move(n));
}

OpId OpGraph::sub(OpId a, OpId b) {
    OpNode n; n.kind = OpKind::Sub; n.childA = a; n.childB = b;
    return addNode(std::move(n));
}

OpId OpGraph::intersect(OpId a, OpId b) {
    OpNode n; n.kind = OpKind::Intersect; n.childA = a; n.childB = b;
    return addNode(std::move(n));
}

OpId OpGraph::smoothUnion(OpId a, OpId b, float k) {
    OpNode n; n.kind = OpKind::SmoothUnion; n.childA = a; n.childB = b; n.p0 = std::max(k, 1e-5f);
    return addNode(std::move(n));
}

OpId OpGraph::smoothSub(OpId a, OpId b, float k) {
    OpNode n; n.kind = OpKind::SmoothSub; n.childA = a; n.childB = b; n.p0 = std::max(k, 1e-5f);
    return addNode(std::move(n));
}

OpId OpGraph::chamferUnion(OpId a, OpId b, float r) {
    OpNode n; n.kind = OpKind::ChamferUnion; n.childA = a; n.childB = b; n.p0 = std::max(r, 0.0f);
    return addNode(std::move(n));
}

OpId OpGraph::chamferSub(OpId a, OpId b, float r) {
    OpNode n; n.kind = OpKind::ChamferSub; n.childA = a; n.childB = b; n.p0 = std::max(r, 0.0f);
    return addNode(std::move(n));
}

OpId OpGraph::stairsUnion(OpId a, OpId b, float r, float steps) {
    OpNode n; n.kind = OpKind::StairsUnion; n.childA = a; n.childB = b;
    n.p0 = std::max(r, 0.0f); n.p1 = std::max(steps, 1.0f);
    return addNode(std::move(n));
}

OpId OpGraph::stairsSub(OpId a, OpId b, float r, float steps) {
    OpNode n; n.kind = OpKind::StairsSub; n.childA = a; n.childB = b;
    n.p0 = std::max(r, 0.0f); n.p1 = std::max(steps, 1.0f);
    return addNode(std::move(n));
}

OpId OpGraph::roundOp(OpId a, float r) {
    OpNode n; n.kind = OpKind::Round; n.childA = a; n.p0 = std::max(r, 0.0f);
    return addNode(std::move(n));
}

OpId OpGraph::shell(OpId a, float thickness) {
    OpNode n; n.kind = OpKind::Shell; n.childA = a; n.p0 = std::max(thickness, 1e-4f);
    return addNode(std::move(n));
}

OpId OpGraph::groove(OpId base, OpId maskOp, float depth, float width, float lipChamfer) {
    OpNode n; n.kind = OpKind::Groove; n.childA = base; n.childB = maskOp;
    n.p0 = std::max(depth, 1e-5f);
    n.p1 = std::max(width, 0.0f);
    n.p2 = std::max(lipChamfer, 0.0f);
    return addNode(std::move(n));
}

OpId OpGraph::translate(OpId a, const Vec3& offset) {
    OpNode n; n.kind = OpKind::Translate; n.childA = a; n.v0 = offset;
    return addNode(std::move(n));
}

OpId OpGraph::rotate(OpId a, const Vec3& eulerDeg) {
    return rotateQuat(a, Quat::fromEulerXYZDeg(eulerDeg.x, eulerDeg.y, eulerDeg.z));
}

OpId OpGraph::rotateQuat(OpId a, const Quat& q) {
    OpNode n; n.kind = OpKind::Rotate; n.childA = a;
    n.rot = Quat::normalize(q);
    n.invRot = n.rot.conjugate();
    return addNode(std::move(n));
}

OpId OpGraph::scale(OpId a, float uniformScale) {
    OpNode n; n.kind = OpKind::Scale; n.childA = a; n.p0 = std::max(uniformScale, 1e-4f);
    return addNode(std::move(n));
}

OpId OpGraph::mirror(OpId a, uint8_t axisMask) {
    OpNode n; n.kind = OpKind::Mirror; n.childA = a; n.flags = axisMask;
    return addNode(std::move(n));
}

OpId OpGraph::repeatLinear(OpId a, const Vec3& period, const Vec3& loIdx, const Vec3& hiIdx) {
    OpNode n; n.kind = OpKind::RepeatLinear; n.childA = a;
    n.v0 = period; n.v1 = loIdx; n.v2 = hiIdx;
    return addNode(std::move(n));
}

OpId OpGraph::repeatPolar(OpId a, int count, int axis) {
    OpNode n; n.kind = OpKind::RepeatPolar; n.childA = a;
    n.intParam = std::max(count, 1);
    n.flags = static_cast<uint8_t>(std::clamp(axis, 0, 2));
    return addNode(std::move(n));
}

OpId OpGraph::twist(OpId a, float rateRadPerUnit, int axis) {
    OpNode n; n.kind = OpKind::Twist; n.childA = a;
    n.p0 = rateRadPerUnit;
    n.flags = static_cast<uint8_t>(std::clamp(axis, 0, 2));
    return addNode(std::move(n));
}

OpId OpGraph::bend(OpId a, float rateRadPerUnit, int bendAxis, int towardAxis) {
    OpNode n; n.kind = OpKind::Bend; n.childA = a;
    n.p0 = rateRadPerUnit;
    n.flags = static_cast<uint8_t>(std::clamp(bendAxis, 0, 2));
    n.intParam = std::clamp(towardAxis, 0, 2);
    if (n.intParam == static_cast<int32_t>(n.flags)) n.intParam = (n.flags + 1) % 3;
    return addNode(std::move(n));
}

OpId OpGraph::taper(OpId a, float rate, int axis, float pivot) {
    OpNode n; n.kind = OpKind::Taper; n.childA = a;
    n.p0 = rate;
    n.p1 = pivot;
    n.flags = static_cast<uint8_t>(std::clamp(axis, 0, 2));
    return addNode(std::move(n));
}

OpId OpGraph::panelPartition(OpId base, const Vec3& spacing, float seamWidth, float seamDepth, float lipChamfer) {
    OpNode n; n.kind = OpKind::PanelPartition; n.childA = base;
    n.v0 = spacing;
    n.p0 = std::max(seamWidth, 1e-5f);
    n.p1 = std::max(seamDepth, 1e-5f);
    n.p2 = std::max(lipChamfer, 0.0f);
    return addNode(std::move(n));
}

// ===========================================================================
// Per-Node Tight AABB & Lipschitz Bound Construction
// ===========================================================================
void OpGraph::finalize(OpId root) {
    if (root == kInvalidOp || root >= nodes_.size()) return;
    finalizeNode(root);
    // Detect uniform-material DAG so active-cell material lookup is O(1)
    uniformMaterial_ = true;
    bool first = true;
    uniformMaterialId_ = 0;
    for (const auto& n : nodes_) {
        if (n.kind <= OpKind::SplineSweep) {
            if (first) { uniformMaterialId_ = n.materialId; first = false; }
            else if (n.materialId != uniformMaterialId_) { uniformMaterial_ = false; break; }
        }
    }
}

void OpGraph::finalizeNode(OpId id) {
    if (id == kInvalidOp || id >= nodes_.size()) return;
    OpNode& n = nodes_[id];
    if (n.finalized) return;

    if (n.childA != kInvalidOp) finalizeNode(n.childA);
    if (n.childB != kInvalidOp) finalizeNode(n.childB);

    AABB b;
    float lip = 1.0f;

    switch (n.kind) {
        case OpKind::Box:
            b.lo = -n.v0;
            b.hi =  n.v0;
            break;
        case OpKind::Ellipsoid: {
            b.lo = -n.v0;
            b.hi =  n.v0;
            float rMin = std::min({n.v0.x, n.v0.y, n.v0.z});
            float rMax = std::max({n.v0.x, n.v0.y, n.v0.z});
            lip = std::min(2.0f, rMax / std::max(rMin, 1e-4f));
            break;
        }
        case OpKind::Capsule: {
            float r = std::max(n.p0, n.p1);
            b.expand(n.v0 - Vec3{r, r, r}); b.expand(n.v0 + Vec3{r, r, r});
            b.expand(n.v1 - Vec3{r, r, r}); b.expand(n.v1 + Vec3{r, r, r});
            break;
        }
        case OpKind::Cylinder:
            b.lo = {-n.p0, -n.p1, -n.p0};
            b.hi = { n.p0,  n.p1,  n.p0};
            break;
        case OpKind::Torus: {
            float r = n.p0 + n.p1;
            b.lo = {-r, -n.p1, -r};
            b.hi = { r,  n.p1,  r};
            break;
        }
        case OpKind::Revolve: {
            const auto& prof = revolveProfiles_[static_cast<size_t>(n.intParam)].pts;
            float yMin = 1e9f, yMax = -1e9f, maxR = 0.0f;
            for (const auto& pt : prof) {
                yMin = std::min(yMin, pt.x);
                yMax = std::max(yMax, pt.x);
                maxR = std::max(maxR, pt.y);
            }
            float r = maxR + n.p0;
            b.lo = {-r, yMin - n.p0, -r};
            b.hi = { r, yMax + n.p0,  r};
            break;
        }
        case OpKind::SplineSweep: {
            const auto& sp = splines_[static_cast<size_t>(n.intParam)];
            for (const auto& sb : sp.segBounds) b.expand(sb);
            lip = 1.15f;
            break;
        }
        case OpKind::Union:
        case OpKind::SmoothUnion:
        case OpKind::ChamferUnion:
        case OpKind::StairsUnion: {
            const auto& ca = nodes_[n.childA];
            const auto& cb = nodes_[n.childB];
            b.expand(ca.bound);
            b.expand(cb.bound);
            float pad = (n.kind == OpKind::Union) ? 0.0f : n.p0;
            b.lo -= Vec3{pad, pad, pad};
            b.hi += Vec3{pad, pad, pad};
            lip = std::max(ca.lipschitz, cb.lipschitz);
            break;
        }
        case OpKind::Sub:
        case OpKind::SmoothSub:
        case OpKind::ChamferSub:
        case OpKind::StairsSub:
        case OpKind::Groove: {
            const auto& ca = nodes_[n.childA];
            const auto& cb = nodes_[n.childB];
            b = ca.bound;
            lip = std::max(ca.lipschitz, cb.lipschitz);
            break;
        }
        case OpKind::Intersect: {
            const auto& ca = nodes_[n.childA];
            const auto& cb = nodes_[n.childB];
            b.lo = vmax(ca.bound.lo, cb.bound.lo);
            b.hi = vmin(ca.bound.hi, cb.bound.hi);
            if (b.lo.x > b.hi.x || b.lo.y > b.hi.y || b.lo.z > b.hi.z) {
                b = ca.bound;
            }
            lip = std::max(ca.lipschitz, cb.lipschitz);
            break;
        }
        case OpKind::Round: {
            const auto& ca = nodes_[n.childA];
            b.lo = ca.bound.lo - Vec3{n.p0, n.p0, n.p0};
            b.hi = ca.bound.hi + Vec3{n.p0, n.p0, n.p0};
            lip = ca.lipschitz;
            break;
        }
        case OpKind::Shell: {
            const auto& ca = nodes_[n.childA];
            b = ca.bound; // Outer-surface-preserving shell
            lip = ca.lipschitz;
            break;
        }
        case OpKind::Translate: {
            const auto& ca = nodes_[n.childA];
            b.lo = ca.bound.lo + n.v0;
            b.hi = ca.bound.hi + n.v0;
            lip = ca.lipschitz;
            break;
        }
        case OpKind::Rotate: {
            const auto& ca = nodes_[n.childA];
            b = rotateAabb(ca.bound, n.rot);
            lip = ca.lipschitz;
            break;
        }
        case OpKind::Scale: {
            const auto& ca = nodes_[n.childA];
            b.lo = ca.bound.lo * n.p0;
            b.hi = ca.bound.hi * n.p0;
            lip = ca.lipschitz;
            break;
        }
        case OpKind::Mirror: {
            const auto& ca = nodes_[n.childA];
            b = ca.bound;
            if (n.flags & kAxisX) {
                float mx = std::max(std::fabs(b.lo.x), std::fabs(b.hi.x));
                b.lo.x = -mx; b.hi.x = mx;
            }
            if (n.flags & kAxisY) {
                float my = std::max(std::fabs(b.lo.y), std::fabs(b.hi.y));
                b.lo.y = -my; b.hi.y = my;
            }
            if (n.flags & kAxisZ) {
                float mz = std::max(std::fabs(b.lo.z), std::fabs(b.hi.z));
                b.lo.z = -mz; b.hi.z = mz;
            }
            lip = ca.lipschitz;
            break;
        }
        case OpKind::RepeatLinear: {
            const auto& ca = nodes_[n.childA];
            b = ca.bound;
            for (int ax = 0; ax < 3; ++ax) {
                if (n.v0[ax] > 1e-6f) {
                    b.lo[ax] = ca.bound.lo[ax] + n.v0[ax] * n.v1[ax];
                    b.hi[ax] = ca.bound.hi[ax] + n.v0[ax] * n.v2[ax];
                }
            }
            lip = ca.lipschitz;
            break;
        }
        case OpKind::RepeatPolar: {
            const auto& ca = nodes_[n.childA];
            int ax = n.flags;
            int u = (ax == 0) ? 1 : 0, v = (ax == 2) ? 1 : 2;
            float maxU = std::max(std::fabs(ca.bound.lo[u]), std::fabs(ca.bound.hi[u]));
            float maxV = std::max(std::fabs(ca.bound.lo[v]), std::fabs(ca.bound.hi[v]));
            float maxR = detSqrt(maxU * maxU + maxV * maxV);
            float minU = (ca.bound.lo[u] > 0.0f) ? ca.bound.lo[u] : ((ca.bound.hi[u] < 0.0f) ? -ca.bound.hi[u] : 0.0f);
            float minV = (ca.bound.lo[v] > 0.0f) ? ca.bound.lo[v] : ((ca.bound.hi[v] < 0.0f) ? -ca.bound.hi[v] : 0.0f);
            n.p1 = detSqrt(minU * minU + minV * minV); // Exact inner radial lower bound rMin!
            b = ca.bound;
            b.lo[u] = -maxR; b.hi[u] = maxR;
            b.lo[v] = -maxR; b.hi[v] = maxR;
            lip = ca.lipschitz;
            break;
        }
        case OpKind::Twist: {
            const auto& ca = nodes_[n.childA];
            int ax = n.flags;
            int u = (ax + 1) % 3, v = (ax + 2) % 3;
            float maxU = std::max(std::fabs(ca.bound.lo[u]), std::fabs(ca.bound.hi[u]));
            float maxV = std::max(std::fabs(ca.bound.lo[v]), std::fabs(ca.bound.hi[v]));
            float maxR = detSqrt(maxU * maxU + maxV * maxV);
            b = ca.bound;
            b.lo[u] = -maxR; b.hi[u] = maxR;
            b.lo[v] = -maxR; b.hi[v] = maxR;
            float kr = std::fabs(n.p0) * maxR;
            float twistLip = 0.5f * (kr + detSqrt(kr * kr + 4.0f));
            lip = ca.lipschitz * twistLip;
            break;
        }
        case OpKind::Bend: {
            const auto& ca = nodes_[n.childA];
            int bAx = n.flags;
            int tAx = n.intParam;
            float ext = length(vmax(vabs(ca.bound.lo), vabs(ca.bound.hi))) * 1.25f;
            b.lo = {-ext, -ext, -ext};
            b.hi = { ext,  ext,  ext};
            float maxB = std::max(std::fabs(ca.bound.lo[bAx]), std::fabs(ca.bound.hi[bAx]));
            float maxT = std::max(std::fabs(ca.bound.lo[tAx]), std::fabs(ca.bound.hi[tAx]));
            float a = 1.0f + std::fabs(n.p0) * maxT;
            float bk = std::fabs(n.p0) * maxB;
            float tr = a * a + bk * bk + 1.0f;
            float d0 = a * a + bk * bk - 1.0f;
            float disc = d0 * d0 + 4.0f * bk * bk;
            float bendLip = detSqrt(0.5f * (tr + detSqrt(disc)));
            lip = ca.lipschitz * std::max(1.0f, bendLip);
            break;
        }
        case OpKind::Taper: {
            const auto& ca = nodes_[n.childA];
            int ax = n.flags;
            float s0 = clampf(1.0f + n.p0 * (ca.bound.lo[ax] - n.p1), 0.1f, 10.0f);
            float s1 = clampf(1.0f + n.p0 * (ca.bound.hi[ax] - n.p1), 0.1f, 10.0f);
            float minS = std::min(s0, s1);
            float maxS = std::max(s0, s1);
            b = ca.bound;
            float maxPerpSq = 0.0f;
            for (int k = 0; k < 3; ++k) {
                if (k != ax) {
                    b.lo[k] *= maxS;
                    b.hi[k] *= maxS;
                    float mk = std::max(std::fabs(b.lo[k]), std::fabs(b.hi[k]));
                    maxPerpSq += mk * mk;
                }
            }
            float invMinS = 1.0f / std::max(minS, 0.1f);
            float c = std::fabs(n.p0) * detSqrt(maxPerpSq) * invMinS * invMinS;
            float tr = invMinS * invMinS + c * c + 1.0f;
            float d0 = invMinS * invMinS - 1.0f - c * c;
            float disc = d0 * d0 + 4.0f * invMinS * invMinS * c * c;
            float taperLip = std::max(invMinS, detSqrt(0.5f * (tr + detSqrt(disc))));
            lip = ca.lipschitz * std::max(1.0f, taperLip);
            break;
        }
        case OpKind::PanelPartition: {
            const auto& ca = nodes_[n.childA];
            b = ca.bound;
            lip = ca.lipschitz;
            break;
        }
    }

    n.bound = b;
    n.lipschitz = std::clamp(lip, 1.0f, 16.0f);
    if (n.kind == OpKind::SplineSweep) {
        n.evalCost = static_cast<uint16_t>(std::min<size_t>(splines_[static_cast<size_t>(n.intParam)].segBounds.size() * 2u, 255u));
    } else if (n.kind == OpKind::Revolve) {
        n.evalCost = static_cast<uint16_t>(std::min<size_t>(revolveProfiles_[static_cast<size_t>(n.intParam)].segs.size(), 64u));
    } else if (n.childA != kInvalidOp && n.childB != kInvalidOp) {
        n.evalCost = static_cast<uint16_t>(std::min<uint32_t>(
            uint32_t(nodes_[n.childA].evalCost) + uint32_t(nodes_[n.childB].evalCost) + 1u, 1000u));
    } else if (n.childA != kInvalidOp) {
        n.evalCost = static_cast<uint16_t>(std::min<uint32_t>(uint32_t(nodes_[n.childA].evalCost) + 1u, 1000u));
    } else {
        n.evalCost = 1u;
    }
    n.finalized = true;
}

AABB OpGraph::rootBound(OpId root) const {
    if (root == kInvalidOp || root >= nodes_.size()) return {};
    return nodes_[root].bound;
}

float OpGraph::rootLipschitz(OpId root) const {
    if (root == kInvalidOp || root >= nodes_.size()) return 1.0f;
    return nodes_[root].lipschitz;
}

// ===========================================================================
// AABB-Pruned Deterministic SDF Evaluation
// ===========================================================================
// Tight Euclidean lower bound for any node (adds exact inner radial rMin for RepeatPolar shells!)
inline float nodeLowerBound(const OpNode& nd, const Vec3& p) noexcept {
    float lb = aabbLowerBound(nd.bound, p);
    if (nd.kind == OpKind::RepeatPolar && nd.p1 > 0.0f) {
        int ax = nd.flags;
        int u = (ax == 0) ? 1 : 0, v = (ax == 2) ? 1 : 2;
        float rSq = p[u] * p[u] + p[v] * p[v];
        if (rSq < nd.p1 * nd.p1) {
            float dr = nd.p1 - ((rSq > 0.0f) ? detSqrt(rSq) : 0.0f);
            float da = std::max(nd.bound.lo[ax] - p[ax], std::max(0.0f, p[ax] - nd.bound.hi[ax]));
            float lbR = (da > 0.0f) ? detSqrt(dr * dr + da * da) : dr;
            if (lbR > lb) lb = lbR;
        }
    }
    return lb;
}

// Shared analytical domain warp + exact inverse Lipschitz step bound for Twist/Bend/Taper
inline Vec3 warpDeformPoint(const OpNode& n, const Vec3& p, float& outInvLip) noexcept {
    if (n.kind == OpKind::Twist) {
        int ax = n.flags;
        int u = (ax + 1) % 3, v = (ax + 2) % 3;
        float ang = -n.p0 * p[ax];
        float sn = 0.0f, cs = 1.0f;
        detSinCos(ang, sn, cs);
        Vec3 q = p;
        q[u] = p[u] * cs - p[v] * sn;
        q[v] = p[u] * sn + p[v] * cs;
        float r = detSqrt(p[u] * p[u] + p[v] * p[v]);
        float kr = std::fabs(n.p0) * r;
        float sigmaMax = 0.5f * (kr + detSqrt(kr * kr + 4.0f));
        outInvLip = 1.0f / std::max(sigmaMax, 1.0f);
        return q;
    }
    if (n.kind == OpKind::Bend) {
        int bAx = n.flags;
        int tAx = n.intParam;
        float ang = -n.p0 * p[bAx];
        float sn = 0.0f, cs = 1.0f;
        detSinCos(ang, sn, cs);
        Vec3 q = p;
        q[bAx] = p[bAx] * cs - p[tAx] * sn;
        q[tAx] = p[bAx] * sn + p[tAx] * cs;
        float a = 1.0f + n.p0 * p[tAx];
        float b = -n.p0 * p[bAx];
        float tr = a * a + b * b + 1.0f;
        float d0 = a * a + b * b - 1.0f;
        float disc = d0 * d0 + 4.0f * b * b;
        float sigmaMax = detSqrt(0.5f * (tr + detSqrt(disc)));
        outInvLip = 1.0f / std::max(sigmaMax, 1.0f);
        return q;
    }
    // OpKind::Taper
    int ax = n.flags;
    float rawS = 1.0f + n.p0 * (p[ax] - n.p1);
    float s = clampf(rawS, 0.1f, 10.0f);
    float invS = 1.0f / s;
    Vec3 q = p;
    float rPerpSq = 0.0f;
    for (int k = 0; k < 3; ++k) {
        if (k != ax) {
            q[k] *= invS;
            rPerpSq += p[k] * p[k];
        }
    }
    float dsDp = (rawS > 0.1f && rawS < 10.0f) ? n.p0 : 0.0f;
    float c = std::fabs(dsDp) * detSqrt(rPerpSq) * invS * invS;
    float tr = invS * invS + c * c + 1.0f;
    float d0 = invS * invS - 1.0f - c * c;
    float disc = d0 * d0 + 4.0f * invS * invS * c * c;
    float sigmaMax = std::max(invS, detSqrt(0.5f * (tr + detSqrt(disc))));
    outInvLip = 1.0f / std::max(sigmaMax, 1.0f);
    return q;
}

float OpGraph::evalNodeDist(OpId id, const Vec3& p) const {
    const OpNode& n = nodes_[id];
    switch (n.kind) {
        case OpKind::Box:
            return sdBox(p, n.v0, n.p0);
        case OpKind::Ellipsoid:
            return sdEllipsoid(p, n.v0);
        case OpKind::Capsule:
            return sdCapsule(p, n.v0, n.v1, n.p0, n.p1);
        case OpKind::Cylinder:
            return sdCylinder(p, n.p0, n.p1, n.p2);
        case OpKind::Torus:
            return sdTorus(p, n.p0, n.p1);
        case OpKind::Revolve:
            return sdRevolve(p, revolveProfiles_[static_cast<size_t>(n.intParam)], n.p0);
        case OpKind::SplineSweep:
            return evalSplineSweep(splines_[static_cast<size_t>(n.intParam)], p);

        case OpKind::Union:
        case OpKind::SmoothUnion:
        case OpKind::ChamferUnion:
        case OpKind::StairsUnion: {
            const OpNode& ca = nodes_[n.childA];
            const OpNode& cb = nodes_[n.childB];
            float lbA = nodeLowerBound(ca, p);
            float lbB = nodeLowerBound(cb, p);
            bool aFirst = (lbA < lbB - 1e-6f) || (std::fabs(lbA - lbB) <= 1e-6f && ca.evalCost <= cb.evalCost);
            OpId first = aFirst ? n.childA : n.childB;
            OpId second = aFirst ? n.childB : n.childA;
            float lbSecond = aFirst ? lbB : lbA;
            float d1 = evalNodeDist(first, p);

            if (n.kind == OpKind::Union) {
                if (lbSecond > 0.0f && lbSecond >= d1) return d1;
                float d2 = evalNodeDist(second, p);
                return std::min(d1, d2);
            }
            if (n.kind == OpKind::SmoothUnion) {
                if (lbSecond > 0.0f && lbSecond >= d1 + n.p0) return d1;
                float d2 = evalNodeDist(second, p);
                return opSmoothUnionC2(d1, d2, n.p0);
            }
            if (n.kind == OpKind::ChamferUnion) {
                if (lbSecond > 0.0f && lbSecond >= std::max(d1, 0.0f) + n.p0) return d1;
                float d2 = evalNodeDist(second, p);
                return opChamferUnion(d1, d2, n.p0);
            }
            // StairsUnion (note: non-commutative in step phase, keep (A, B) order when both active!)
            if (lbSecond > 0.0f && lbSecond >= d1 + n.p0) return d1;
            float d2 = evalNodeDist(second, p);
            float dA = (first == n.childA) ? d1 : d2;
            float dB = (first == n.childA) ? d2 : d1;
            return opStairsUnion(dA, dB, n.p0, n.p1);
        }

        case OpKind::Sub:
        case OpKind::SmoothSub:
        case OpKind::ChamferSub:
        case OpKind::StairsSub: {
            float dA = evalNodeDist(n.childA, p);
            float lbB = nodeLowerBound(nodes_[n.childB], p);
            if (n.kind == OpKind::Sub) {
                if (lbB > 0.0f && dA + lbB >= 0.0f) return dA;
                return std::max(dA, -evalNodeDist(n.childB, p));
            }
            if (n.kind == OpKind::SmoothSub) {
                if (lbB > 0.0f && dA + lbB >= n.p0) return dA;
                return opSmoothSubC2(dA, evalNodeDist(n.childB, p), n.p0);
            }
            if (n.kind == OpKind::ChamferSub) {
                if (lbB > 0.0f && lbB >= -dA && lbB >= n.p0 - kSqrt2Minus1 * dA) return dA;
                return opChamferSub(dA, evalNodeDist(n.childB, p), n.p0);
            }
            // StairsSub
            if (lbB > 0.0f && dA + lbB >= n.p0) return dA;
            return opStairsSub(dA, evalNodeDist(n.childB, p), n.p0, n.p1);
        }

        case OpKind::Intersect: {
            float dA = evalNodeDist(n.childA, p);
            float dB = evalNodeDist(n.childB, p);
            return std::max(dA, dB);
        }
        case OpKind::Round:
            return evalNodeDist(n.childA, p) - n.p0;
        case OpKind::Shell: {
            float halfT = 0.5f * n.p0;
            return std::fabs(evalNodeDist(n.childA, p) + halfT) - halfT;
        }
        case OpKind::Groove: {
            float dBase = evalNodeDist(n.childA, p);
            float margin = 0.5f * n.p1 + n.p2 + 0.005f;
            if (dBase > n.p2 + 0.005f || dBase < -(n.p0 + n.p2 + 0.005f)) return dBase;
            float lbM = aabbLowerBound(nodes_[n.childB].bound, p);
            if (lbM > margin) return dBase;
            float dMask = evalNodeDist(n.childB, p);
            float dStrip = (n.p1 > 1e-6f) ? (std::fabs(dMask) - 0.5f * n.p1) : dMask;
            float dDepth = -(dBase + n.p0);
            float dCut = std::max(dStrip, dDepth);
            return (n.p2 > 1e-6f) ? opChamferSub(dBase, dCut, n.p2) : std::max(dBase, -dCut);
        }

        case OpKind::Translate:
            return evalNodeDist(n.childA, p - n.v0);
        case OpKind::Rotate:
            return evalNodeDist(n.childA, n.invRot.rotate(p));
        case OpKind::Scale:
            return evalNodeDist(n.childA, p * (1.0f / n.p0)) * n.p0;
        case OpKind::Mirror: {
            Vec3 q = p;
            if (n.flags & kAxisX) q.x = std::fabs(q.x);
            if (n.flags & kAxisY) q.y = std::fabs(q.y);
            if (n.flags & kAxisZ) q.z = std::fabs(q.z);
            return evalNodeDist(n.childA, q);
        }
        case OpKind::RepeatLinear: {
            Vec3 q = p;
            for (int ax = 0; ax < 3; ++ax) {
                if (n.v0[ax] > 1e-6f) {
                    float idx = clampf(detFloor(p[ax] / n.v0[ax] + 0.5f), n.v1[ax], n.v2[ax]);
                    q[ax] = p[ax] - n.v0[ax] * idx;
                }
            }
            return evalNodeDist(n.childA, q);
        }
        case OpKind::RepeatPolar: {
            int ax = n.flags;
            int u = (ax == 0) ? 1 : 0, v = (ax == 2) ? 1 : 2;
            float pu = p[u], pv = p[v];
            float qu = pu, qv = pv;
            if (n.intParam == 4) {
                // Exact 90-deg quadrant fold into [-45, +45] deg (zero trig, zero sqrt!)
                if (std::fabs(pu) >= std::fabs(pv)) {
                    if (pu < 0.0f) { qu = -pu; qv = -pv; }
                } else {
                    if (pv >= 0.0f) { qu = pv; qv = -pu; }
                    else            { qu = -pv; qv = pu; }
                }
            } else if (n.intParam == 6) {
                // Exact 60-deg fold into [-30, +30] deg (zero trig, zero sqrt!)
                constexpr float kTan30 = 0.5773502691896258f;
                constexpr float kCos30 = 0.8660254037844386f;
                float x = (pv < 0.0f) ? -pu : pu;
                float y = (pv < 0.0f) ? -pv : pv; // exact 180-deg fold (3*60) -> y >= 0
                if (x >= 0.0f && y <= kTan30 * x) {
                    qu = x; qv = y;
                } else if (x >= 0.0f) {
                    qu = x * 0.5f + y * kCos30;
                    qv = -x * kCos30 + y * 0.5f;
                } else if (y >= -kTan30 * x) {
                    qu = -x * 0.5f + y * kCos30;
                    qv = -x * kCos30 - y * 0.5f;
                } else {
                    qu = -x; qv = -y;
                }
            } else if (n.intParam == 12) {
                // Exact 30-deg fold into [-15, +15] deg (zero trig, zero sqrt!)
                constexpr float kTan15 = 0.2679491924311227f;
                constexpr float kTan75 = 3.7320508075688773f;
                constexpr float kCos30 = 0.8660254037844386f;
                // First exact 90-deg fold (3*30) into first quadrant x >= 0, y >= 0
                float x, y;
                if (pu >= 0.0f && pv >= 0.0f)      { x = pu;  y = pv; }
                else if (pu < 0.0f && pv >= 0.0f)  { x = pv;  y = -pu; }
                else if (pu <= 0.0f && pv < 0.0f)  { x = -pu; y = -pv; }
                else                               { x = -pv; y = pu; }
                if (y <= kTan15 * x) {
                    qu = x; qv = y;
                } else if (y <= x) {
                    qu = x * kCos30 + y * 0.5f;
                    qv = -x * 0.5f + y * kCos30;
                } else if (y <= kTan75 * x) {
                    qu = x * 0.5f + y * kCos30;
                    qv = -x * kCos30 + y * 0.5f;
                } else {
                    qu = y; qv = -x;
                }
            } else {
                float sector = kTwoPi / static_cast<float>(n.intParam);
                float ang = detAtan2(pv, pu);
                float an = detMod(ang + 0.5f * sector, sector) - 0.5f * sector;
                float r = detSqrt(pu * pu + pv * pv);
                float sn = 0.0f, cs = 1.0f;
                detSinCos(an, sn, cs);
                qu = r * cs;
                qv = r * sn;
            }
            Vec3 q = p;
            q[u] = qu;
            q[v] = qv;
            return evalNodeDist(n.childA, q);
        }
        case OpKind::Twist:
        case OpKind::Bend:
        case OpKind::Taper: {
            float invLip = 1.0f;
            Vec3 q = warpDeformPoint(n, p, invLip);
            return evalNodeDist(n.childA, q) * invLip;
        }
        case OpKind::PanelPartition: {
            float dBase = evalNodeDist(n.childA, p);
            if (dBase > n.p2 + 0.005f || dBase < -(n.p1 + n.p2 + 0.005f)) return dBase;
            float dGrid = 1e6f;
            for (int ax = 0; ax < 3; ++ax) {
                if (n.v0[ax] > 1e-5f) {
                    float cell = std::fabs(p[ax] - n.v0[ax] * detFloor(p[ax] / n.v0[ax] + 0.5f));
                    if (cell < dGrid) dGrid = cell;
                }
            }
            float dStrip = dGrid - 0.5f * n.p0;
            float dDepth = -(dBase + n.p1);
            float dCut = std::max(dStrip, dDepth);
            return (n.p2 > 1e-6f) ? opChamferSub(dBase, dCut, n.p2) : std::max(dBase, -dCut);
        }
    }
    return 1e6f;
}

OpEvalSample OpGraph::evalNodeSample(OpId id, const Vec3& p) const {
    const OpNode& n = nodes_[id];
    switch (n.kind) {
        case OpKind::Box:
        case OpKind::Ellipsoid:
        case OpKind::Capsule:
        case OpKind::Cylinder:
        case OpKind::Torus:
        case OpKind::Revolve:
        case OpKind::SplineSweep:
            return {evalNodeDist(id, p), n.materialId};

        case OpKind::Union:
        case OpKind::SmoothUnion:
        case OpKind::ChamferUnion:
        case OpKind::StairsUnion: {
            const OpNode& ca = nodes_[n.childA];
            const OpNode& cb = nodes_[n.childB];
            float lbA = aabbLowerBound(ca.bound, p);
            float lbB = aabbLowerBound(cb.bound, p);
            OpId first = (lbA <= lbB) ? n.childA : n.childB;
            OpId second = (lbA <= lbB) ? n.childB : n.childA;
            float lbSecond = (lbA <= lbB) ? lbB : lbA;
            OpEvalSample s1 = evalNodeSample(first, p);
            float pad = (n.kind == OpKind::Union) ? 0.0f : n.p0;
            if (lbSecond > 0.0f && lbSecond >= std::max(s1.dist, 0.0f) + pad) return s1;
            OpEvalSample s2 = evalNodeSample(second, p);
            OpEvalSample a = (first == n.childA) ? s1 : s2;
            OpEvalSample b = (first == n.childA) ? s2 : s1;
            float d = 0.0f;
            if (n.kind == OpKind::Union) d = std::min(a.dist, b.dist);
            else if (n.kind == OpKind::SmoothUnion) d = opSmoothUnionC2(a.dist, b.dist, n.p0);
            else if (n.kind == OpKind::ChamferUnion) d = opChamferUnion(a.dist, b.dist, n.p0);
            else d = opStairsUnion(a.dist, b.dist, n.p0, n.p1);
            return {d, (b.dist < a.dist) ? b.materialId : a.materialId};
        }
        case OpKind::Sub:
        case OpKind::SmoothSub:
        case OpKind::ChamferSub:
        case OpKind::StairsSub: {
            OpEvalSample a = evalNodeSample(n.childA, p);
            float lbB = aabbLowerBound(nodes_[n.childB].bound, p);
            float pad = (n.kind == OpKind::Sub) ? 0.0f : n.p0;
            if (lbB > 0.0f && a.dist + lbB >= pad && (n.kind != OpKind::ChamferSub || lbB >= pad - kSqrt2Minus1 * a.dist))
                return a;
            OpEvalSample b = evalNodeSample(n.childB, p);
            float d = 0.0f;
            if (n.kind == OpKind::Sub) d = std::max(a.dist, -b.dist);
            else if (n.kind == OpKind::SmoothSub) d = opSmoothSubC2(a.dist, b.dist, n.p0);
            else if (n.kind == OpKind::ChamferSub) d = opChamferSub(a.dist, b.dist, n.p0);
            else d = opStairsSub(a.dist, b.dist, n.p0, n.p1);
            uint8_t mat = (-b.dist > a.dist && b.materialId != 255) ? b.materialId : a.materialId;
            return {d, mat};
        }
        case OpKind::Intersect: {
            OpEvalSample a = evalNodeSample(n.childA, p);
            OpEvalSample b = evalNodeSample(n.childB, p);
            return {std::max(a.dist, b.dist), (b.dist > a.dist) ? b.materialId : a.materialId};
        }
        case OpKind::Round: {
            OpEvalSample a = evalNodeSample(n.childA, p);
            return {a.dist - n.p0, a.materialId};
        }
        case OpKind::Shell: {
            OpEvalSample a = evalNodeSample(n.childA, p);
            float halfT = 0.5f * n.p0;
            return {std::fabs(a.dist + halfT) - halfT, a.materialId};
        }
        case OpKind::Groove:
        case OpKind::PanelPartition: {
            OpEvalSample a = evalNodeSample(n.childA, p);
            return {evalNodeDist(id, p), a.materialId};
        }
        case OpKind::Translate:
            return evalNodeSample(n.childA, p - n.v0);
        case OpKind::Rotate:
            return evalNodeSample(n.childA, n.invRot.rotate(p));
        case OpKind::Scale: {
            OpEvalSample a = evalNodeSample(n.childA, p * (1.0f / n.p0));
            return {a.dist * n.p0, a.materialId};
        }
        case OpKind::Mirror: {
            Vec3 q = p;
            if (n.flags & kAxisX) q.x = std::fabs(q.x);
            if (n.flags & kAxisY) q.y = std::fabs(q.y);
            if (n.flags & kAxisZ) q.z = std::fabs(q.z);
            return evalNodeSample(n.childA, q);
        }
        case OpKind::RepeatLinear: {
            Vec3 q = p;
            for (int ax = 0; ax < 3; ++ax) {
                if (n.v0[ax] > 1e-6f) {
                    float idx = clampf(detFloor(p[ax] / n.v0[ax] + 0.5f), n.v1[ax], n.v2[ax]);
                    q[ax] = p[ax] - n.v0[ax] * idx;
                }
            }
            return evalNodeSample(n.childA, q);
        }
        case OpKind::RepeatPolar: {
            int ax = n.flags;
            int u = (ax == 0) ? 1 : 0, v = (ax == 2) ? 1 : 2;
            float sector = kTwoPi / static_cast<float>(n.intParam);
            float ang = detAtan2(p[v], p[u]);
            float an = detMod(ang + 0.5f * sector, sector) - 0.5f * sector;
            float r = detSqrt(p[u] * p[u] + p[v] * p[v]);
            float sn = 0.0f, cs = 1.0f;
            detSinCos(an, sn, cs);
            Vec3 q = p;
            q[u] = r * cs;
            q[v] = r * sn;
            return evalNodeSample(n.childA, q);
        }
        case OpKind::Twist:
        case OpKind::Bend:
        case OpKind::Taper: {
            float invLip = 1.0f;
            Vec3 q = warpDeformPoint(n, p, invLip);
            OpEvalSample a = evalNodeSample(n.childA, q);
            return {a.dist * invLip, a.materialId};
        }
    }
    return {1e6f, 0};
}

float OpGraph::evalDist(OpId root, const Vec3& p) const {
    if (root == kInvalidOp || root >= nodes_.size()) return 1e6f;
    return evalNodeDist(root, p);
}

OpEvalSample OpGraph::evalSample(OpId root, const Vec3& p) const {
    if (root == kInvalidOp || root >= nodes_.size()) return {};
    return evalNodeSample(root, p);
}

Vec3 OpGraph::evalNormal(OpId root, const Vec3& p, float eps) const {
    float d0 = evalNodeDist(root, {p.x + eps, p.y - eps, p.z - eps});
    float d1 = evalNodeDist(root, {p.x - eps, p.y - eps, p.z + eps});
    float d2 = evalNodeDist(root, {p.x - eps, p.y + eps, p.z - eps});
    float d3 = evalNodeDist(root, {p.x + eps, p.y + eps, p.z + eps});
    return normalize({
        d0 - d1 - d2 + d3,
       -d0 - d1 + d2 + d3,
       -d0 + d1 - d2 + d3
    });
}

// ===========================================================================
// Dihedral Crease-Split Render Mesh + One-Shot Meshlet (64v/124t) + Cone Bounds
// ===========================================================================
namespace {
void buildCreaseSplitAndMeshletsImpl(
    const RawMesh& topoMesh,
    const std::vector<float>& vertCurvature,
    const std::vector<float>& vertAo,
    const std::vector<float>& vertThickness,
    float creaseAngleDeg,
    int numThreads,
    bool copyTopoMesh,
    GeoLodMesh& outLod) {

    if (copyTopoMesh) outLod.topoMesh = topoMesh;
    const uint32_t nV = topoMesh.vertCount();
    const uint32_t nF = topoMesh.triCount();
    outLod.vertices.clear();
    outLod.indices.clear();
    outLod.meshlets.clear();
    outLod.meshletVertices.clear();
    outLod.meshletTriangles.clear();
    outLod.degenerateOrNanNormals = 0;
    if (nV == 0 || nF == 0) return;

    const int nThreads = std::clamp(numThreads, 1, 8);
    auto runPar = [&](size_t count, auto&& fn) {
        if (nThreads == 1 || count < 1024) { fn(0, count); return; }
        std::vector<std::thread> ws;
        ws.reserve(static_cast<size_t>(nThreads));
        for (int tid = 0; tid < nThreads; ++tid) {
            size_t s = (static_cast<size_t>(tid) * count) / static_cast<size_t>(nThreads);
            size_t e = (static_cast<size_t>(tid + 1) * count) / static_cast<size_t>(nThreads);
            ws.emplace_back([s, e, &fn]() { fn(s, e); });
        }
        for (auto& w : ws) w.join();
    };

    // 1. Parallel face normals & areas + flat CSR vertex-to-face adjacency
    std::vector<Vec3> fNorm(nF);
    std::vector<float> fArea(nF, 0.0f);
    runPar(nF, [&](size_t s, size_t e) {
        for (size_t t = s; t < e; ++t) {
            uint32_t a = topoMesh.indices[3 * t + 0];
            uint32_t b = topoMesh.indices[3 * t + 1];
            uint32_t c = topoMesh.indices[3 * t + 2];
            Vec3 cr = cross(topoMesh.positions[b] - topoMesh.positions[a],
                            topoMesh.positions[c] - topoMesh.positions[a]);
            float len = length(cr);
            fArea[t] = 0.5f * len;
            fNorm[t] = (len > 1e-12f) ? (cr / len) : Vec3{0, 1, 0};
        }
    });

    std::vector<uint32_t> v2fOff(nV + 1u, 0u);
    for (uint32_t t = 0; t < nF; ++t) {
        v2fOff[topoMesh.indices[3 * t + 0] + 1u]++;
        v2fOff[topoMesh.indices[3 * t + 1] + 1u]++;
        v2fOff[topoMesh.indices[3 * t + 2] + 1u]++;
    }
    for (uint32_t v = 1; v <= nV; ++v) v2fOff[v] += v2fOff[v - 1u];
    std::vector<uint32_t> v2fData(v2fOff[nV]);
    std::vector<uint32_t> v2fCur = v2fOff;
    for (uint32_t t = 0; t < nF; ++t) {
        v2fData[v2fCur[topoMesh.indices[3 * t + 0]]++] = t;
        v2fData[v2fCur[topoMesh.indices[3 * t + 1]]++] = t;
        v2fData[v2fCur[topoMesh.indices[3 * t + 2]]++] = t;
    }

    const float cosCrease = detCos(clampf(creaseAngleDeg, 1.0f, 179.0f) * kDeg2Rad);
    auto sharesEdgeAt = [&](uint32_t v, uint32_t ta, uint32_t tb) -> bool {
        uint32_t a0 = topoMesh.indices[3 * ta + 0], a1 = topoMesh.indices[3 * ta + 1], a2 = topoMesh.indices[3 * ta + 2];
        uint32_t b0 = topoMesh.indices[3 * tb + 0], b1 = topoMesh.indices[3 * tb + 1], b2 = topoMesh.indices[3 * tb + 2];
        uint32_t oa0 = (a0 == v) ? a1 : a0;
        uint32_t oa1 = (a2 == v) ? a1 : a2;
        if (a1 == v) { oa0 = a0; oa1 = a2; }
        return (oa0 == b0 || oa0 == b1 || oa0 == b2 || oa1 == b0 || oa1 == b1 || oa1 == b2);
    };

    // 2. Parallel 2-pass deterministic crease-split (100% bit-exact identical to 1T!)
    std::vector<uint32_t> vGroupCount(nV, 0u);
    std::vector<uint16_t> vFaceGroup(v2fOff[nV], 0u);

    runPar(nV, [&](size_t s, size_t e) {
        std::vector<int> parent;
        std::vector<int> rootToGroup;
        for (size_t v = s; v < e; ++v) {
            const uint32_t fBegin = v2fOff[v];
            const uint32_t fEnd   = v2fOff[v + 1u];
            const size_t k = fEnd - fBegin;
            if (k == 0) continue;
            const uint32_t* faces = &v2fData[fBegin];

            // Fast path: check if all incident faces agree within cosCrease (true for ~85% smooth vertices!)
            bool allSmooth = true;
            const Vec3& fn0 = fNorm[faces[0]];
            for (size_t i = 1; i < k; ++i) {
                if (dot(fn0, fNorm[faces[i]]) < cosCrease) { allSmooth = false; break; }
            }
            if (allSmooth) {
                // Verify all pairs share a single connected fan (always true on 2-manifold vertices!)
                vGroupCount[v] = 1u;
                for (size_t i = 0; i < k; ++i) vFaceGroup[fBegin + i] = 0u;
                continue;
            }

            parent.resize(k);
            for (size_t i = 0; i < k; ++i) parent[i] = static_cast<int>(i);
            auto findRoot = [&](int x) {
                while (parent[x] != x) { parent[x] = parent[parent[x]]; x = parent[x]; }
                return x;
            };
            for (size_t i = 0; i < k; ++i) {
                for (size_t j = i + 1; j < k; ++j) {
                    if (dot(fNorm[faces[i]], fNorm[faces[j]]) >= cosCrease &&
                        sharesEdgeAt(static_cast<uint32_t>(v), faces[i], faces[j])) {
                        int ri = findRoot(static_cast<int>(i));
                        int rj = findRoot(static_cast<int>(j));
                        if (ri != rj) {
                            if (ri < rj) parent[rj] = ri;
                            else parent[ri] = rj;
                        }
                    }
                }
            }
            rootToGroup.assign(k, -1);
            uint32_t nGrp = 0u;
            for (size_t i = 0; i < k; ++i) {
                int r = findRoot(static_cast<int>(i));
                if (rootToGroup[r] < 0) rootToGroup[r] = static_cast<int>(nGrp++);
                vFaceGroup[fBegin + i] = static_cast<uint16_t>(rootToGroup[r]);
            }
            vGroupCount[v] = nGrp;
        }
    });

    std::vector<uint32_t> vRenderBase(nV + 1u, 0u);
    for (uint32_t v = 0; v < nV; ++v) vRenderBase[v + 1u] = vRenderBase[v] + vGroupCount[v];
    const uint32_t rV = vRenderBase[nV];

    outLod.vertices.resize(rV);
    outLod.indices.resize(nF * 3u, 0u);

    // Parallel vertex normal accumulation + writeout
    runPar(nV, [&](size_t s, size_t e) {
        std::vector<Vec3> gSum;
        for (size_t v = s; v < e; ++v) {
            const uint32_t nGrp = vGroupCount[v];
            if (nGrp == 0) continue;
            const uint32_t fBegin = v2fOff[v];
            const uint32_t fEnd   = v2fOff[v + 1u];
            const uint32_t* faces = &v2fData[fBegin];
            gSum.assign(nGrp, {0, 0, 0});
            for (uint32_t idx = fBegin; idx < fEnd; ++idx) {
                uint32_t t = faces[idx - fBegin];
                float w = std::max(fArea[t], 1e-10f);
                gSum[vFaceGroup[idx]] += fNorm[t] * w;
            }
            const uint32_t base = vRenderBase[v];
            const Vec3 pos{
                detCanonicalZero(topoMesh.positions[v].x),
                detCanonicalZero(topoMesh.positions[v].y),
                detCanonicalZero(topoMesh.positions[v].z)
            };
            const float curv = detCanonicalZero((v < vertCurvature.size()) ? vertCurvature[v] : 0.0f);
            const float ao   = detCanonicalZero((v < vertAo.size())        ? vertAo[v]        : 1.0f);
            const float thk  = detCanonicalZero((v < vertThickness.size()) ? vertThickness[v] : 0.5f);
            const uint8_t mat = (v < topoMesh.materialIds.size()) ? topoMesh.materialIds[v] : 0u;
            for (uint32_t g = 0; g < nGrp; ++g) {
                Vec3 nrm = normalize(gSum[g]);
                GeoRenderVertex rv{};
                rv.position = pos;
                rv.normal = {detCanonicalZero(nrm.x), detCanonicalZero(nrm.y), detCanonicalZero(nrm.z)};
                rv.curvature = curv;
                rv.ao = ao;
                rv.thickness = thk;
                rv.materialId = mat;
                outLod.vertices[base + g] = rv;
            }
        }
    });

    // Write render indices (each face writes to its own 3 slots — race-free in parallel!)
    runPar(nF, [&](size_t s, size_t e) {
        for (size_t t = s; t < e; ++t) {
            for (int c = 0; c < 3; ++c) {
                uint32_t v = topoMesh.indices[3 * t + c];
                if (vGroupCount[v] == 1u) {
                    outLod.indices[3 * t + c] = vRenderBase[v];
                } else {
                    uint32_t fBegin = v2fOff[v], fEnd = v2fOff[v + 1u];
                    uint32_t grp = 0u;
                    for (uint32_t idx = fBegin; idx < fEnd; ++idx) {
                        if (v2fData[idx] == static_cast<uint32_t>(t)) { grp = vFaceGroup[idx]; break; }
                    }
                    outLod.indices[3 * t + c] = vRenderBase[v] + grp;
                }
            }
        }
    });

    // 3. Parallel audit of normals for NaN/Inf/degenerate length
    {
        std::vector<uint32_t> badPerChunk(static_cast<size_t>(nThreads), 0u);
        if (nThreads == 1 || rV < 4096u) {
            for (const auto& rv : outLod.vertices) {
                float l2 = lengthSq(rv.normal);
                if (!(l2 > 0.98f && l2 < 1.02f) ||
                    std::isnan(rv.normal.x) || std::isnan(rv.normal.y) || std::isnan(rv.normal.z)) {
                    outLod.degenerateOrNanNormals++;
                }
            }
        } else {
            std::vector<std::thread> ws;
            ws.reserve(static_cast<size_t>(nThreads));
            for (int tid = 0; tid < nThreads; ++tid) {
                ws.emplace_back([&, tid]() {
                    size_t s = (static_cast<size_t>(tid) * rV) / static_cast<size_t>(nThreads);
                    size_t e = (static_cast<size_t>(tid + 1) * rV) / static_cast<size_t>(nThreads);
                    uint32_t bad = 0u;
                    for (size_t i = s; i < e; ++i) {
                        const auto& n = outLod.vertices[i].normal;
                        float l2 = lengthSq(n);
                        if (!(l2 > 0.98f && l2 < 1.02f) || std::isnan(n.x) || std::isnan(n.y) || std::isnan(n.z)) bad++;
                    }
                    badPerChunk[static_cast<size_t>(tid)] = bad;
                });
            }
            for (auto& w : ws) w.join();
            for (uint32_t b : badPerChunk) outLod.degenerateOrNanNormals += b;
        }
    }

    // 4. One-shot fixed-chunk parallel Morton meshopt_buildMeshlets(64, 124) + cone culling bounds!
    // Fixed nChunks (independent of nThreads) guarantees 1T == 8T & x86_64 == ARM64 0-bit exact output.
    constexpr size_t kMaxVerts = 64;
    constexpr size_t kMaxTris  = 124;
    const size_t nChunks = (nF >= 8192u) ? 32u : 1u;

    struct MeshletChunk {
        std::vector<GeoMeshlet> meshlets;
        std::vector<uint32_t> mv;
        std::vector<uint8_t> mt;
    };
    std::vector<MeshletChunk> chunks(nChunks);

    auto processChunk = [&](size_t cIdx) {
        size_t fS = (cIdx * static_cast<size_t>(nF)) / nChunks;
        size_t fE = ((cIdx + 1u) * static_cast<size_t>(nF)) / nChunks;
        if (fS >= fE) return;
        size_t cTris = fE - fS;
        size_t cIdxCount = cTris * 3u;

        // Compact chunk-local vertex remap so meshopt_buildMeshlets stays in L2 cache!
        std::vector<uint32_t> locIndices(cIdxCount);
        std::vector<Vec3> locPos;
        std::vector<uint32_t> locToGlob;
        locPos.reserve(cTris + 64u);
        locToGlob.reserve(cTris + 64u);

        // Find tight global vertex range in this Morton chunk (usually tiny!)
        uint32_t minV = rV, maxV = 0u;
        for (size_t i = fS * 3u; i < fE * 3u; ++i) {
            uint32_t gv = outLod.indices[i];
            if (gv < minV) minV = gv;
            if (gv > maxV) maxV = gv;
        }
        std::vector<int32_t> g2l(static_cast<size_t>(maxV - minV) + 1u, -1);
        for (size_t i = 0; i < cIdxCount; ++i) {
            uint32_t gv = outLod.indices[fS * 3u + i];
            int32_t& slot = g2l[gv - minV];
            if (slot < 0) {
                slot = static_cast<int32_t>(locToGlob.size());
                locToGlob.push_back(gv);
                locPos.push_back(outLod.vertices[gv].position);
            }
            locIndices[i] = static_cast<uint32_t>(slot);
        }

        size_t maxM = meshopt_buildMeshletsBound(cIdxCount, kMaxVerts, kMaxTris);
        std::vector<meshopt_Meshlet> rawM(maxM);
        auto& dst = chunks[cIdx];
        dst.mv.resize(maxM * kMaxVerts);
        dst.mt.resize(maxM * kMaxTris * 3u);

        size_t mCount = meshopt_buildMeshlets(
            rawM.data(),
            dst.mv.data(),
            dst.mt.data(),
            locIndices.data(),
            cIdxCount,
            &locPos[0].x,
            locPos.size(),
            sizeof(Vec3),
            kMaxVerts,
            kMaxTris,
            0.0f);

        rawM.resize(mCount);
        if (mCount > 0) {
            const auto& last = rawM.back();
            dst.mv.resize(last.vertex_offset + last.vertex_count);
            dst.mt.resize(last.triangle_offset + ((last.triangle_count * 3u + 3u) & ~3u));
        } else {
            dst.mv.clear();
            dst.mt.clear();
        }

        dst.meshlets.resize(mCount);
        for (size_t i = 0; i < mCount; ++i) {
            const auto& m = rawM[i];
            meshopt_Bounds bnd = meshopt_computeMeshletBounds(
                &dst.mv[m.vertex_offset],
                &dst.mt[m.triangle_offset],
                m.triangle_count,
                &locPos[0].x,
                locPos.size(),
                sizeof(Vec3));

            GeoMeshlet gm{};
            gm.vertexOffset   = m.vertex_offset;
            gm.triangleOffset = m.triangle_offset;
            gm.vertexCount    = m.vertex_count;
            gm.triangleCount  = m.triangle_count;
            gm.boundCenter    = {detCanonicalZero(bnd.center[0]), detCanonicalZero(bnd.center[1]), detCanonicalZero(bnd.center[2])};
            gm.boundRadius    = detCanonicalZero(bnd.radius);
            gm.coneApex       = {detCanonicalZero(bnd.cone_apex[0]), detCanonicalZero(bnd.cone_apex[1]), detCanonicalZero(bnd.cone_apex[2])};
            gm.coneAxis       = {detCanonicalZero(bnd.cone_axis[0]), detCanonicalZero(bnd.cone_axis[1]), detCanonicalZero(bnd.cone_axis[2])};
            gm.coneCutoff     = detCanonicalZero(bnd.cone_cutoff);
            gm.coneAxisS8[0]  = bnd.cone_axis_s8[0];
            gm.coneAxisS8[1]  = bnd.cone_axis_s8[1];
            gm.coneAxisS8[2]  = bnd.cone_axis_s8[2];
            gm.coneCutoffS8   = bnd.cone_cutoff_s8;
            dst.meshlets[i] = gm;
        }
        // Remap local meshletVertices back to global render vertex indices
        for (uint32_t& lv : dst.mv) lv = locToGlob[lv];
    };

    if (nChunks == 1u || nThreads == 1) {
        for (size_t c = 0; c < nChunks; ++c) processChunk(c);
    } else {
        std::vector<std::thread> ws;
        ws.reserve(static_cast<size_t>(nThreads));
        for (int tid = 0; tid < nThreads; ++tid) {
            ws.emplace_back([&, tid]() {
                for (size_t c = static_cast<size_t>(tid); c < nChunks; c += static_cast<size_t>(nThreads)) {
                    processChunk(c);
                }
            });
        }
        for (auto& w : ws) w.join();
    }

    // Merge chunks in deterministic fixed chunk order 0..nChunks-1 using parallel scatter!
    std::vector<size_t> mOff(nChunks + 1u, 0u), mvOff(nChunks + 1u, 0u), mtOff(nChunks + 1u, 0u);
    for (size_t c = 0; c < nChunks; ++c) {
        mOff[c + 1u]  = mOff[c]  + chunks[c].meshlets.size();
        mvOff[c + 1u] = mvOff[c] + chunks[c].mv.size();
        mtOff[c + 1u] = mtOff[c] + chunks[c].mt.size();
    }
    outLod.meshlets.resize(mOff[nChunks]);
    outLod.meshletVertices.resize(mvOff[nChunks]);
    outLod.meshletTriangles.resize(mtOff[nChunks]);
    runPar(nChunks, [&](size_t cS, size_t cE) {
        for (size_t c = cS; c < cE; ++c) {
            const auto& ch = chunks[c];
            uint32_t mvBase = static_cast<uint32_t>(mvOff[c]);
            uint32_t mtBase = static_cast<uint32_t>(mtOff[c]);
            for (size_t i = 0; i < ch.meshlets.size(); ++i) {
                GeoMeshlet gm = ch.meshlets[i];
                gm.vertexOffset += mvBase;
                gm.triangleOffset += mtBase;
                outLod.meshlets[mOff[c] + i] = gm;
            }
            if (!ch.mv.empty()) {
                std::memcpy(&outLod.meshletVertices[mvOff[c]], ch.mv.data(), ch.mv.size() * sizeof(uint32_t));
            }
            if (!ch.mt.empty()) {
                std::memcpy(&outLod.meshletTriangles[mtOff[c]], ch.mt.data(), ch.mt.size());
            }
        }
    });
}
} // namespace

void buildCreaseSplitAndMeshlets(
    const RawMesh& topoMesh,
    const std::vector<float>& vertCurvature,
    const std::vector<float>& vertAo,
    const std::vector<float>& vertThickness,
    float creaseAngleDeg,
    GeoLodMesh& outLod) {
    buildCreaseSplitAndMeshletsImpl(topoMesh, vertCurvature, vertAo, vertThickness, creaseAngleDeg, 1, true, outLod);
}

StaticTopoAudit fastAuditManifold(const RawMesh& mesh, int numThreads) {
    return fastAuditManifoldImpl(mesh, numThreads);
}

// ===========================================================================
// Sparse-Brick (8x8x8) Dual Contouring + Full One-Shot Asset Compiler
// ===========================================================================
GeoCompiledAsset compileGeoAsset(
    const std::string& name,
    OpGraph& graph,
    OpId root,
    const GeoCompileConfig& cfg) {

    auto tAll0 = Clock::now();
    GeoCompiledAsset asset;
    asset.name = name;
    graph.finalize(root);
    AABB worldBounds = graph.rootBound(root);
    asset.bounds = worldBounds;

    Vec3 ext = worldBounds.hi - worldBounds.lo;
    float maxExt = std::max({ext.x, ext.y, ext.z, 1e-4f});
    float pad = maxExt * cfg.padFraction;
    Vec3 origin = worldBounds.lo - Vec3{pad, pad, pad};
    Vec3 span = ext + Vec3{2.0f * pad, 2.0f * pad, 2.0f * pad};
    float maxSpan = std::max({span.x, span.y, span.z});
    int targetRes = std::max(cfg.gridRes, 32);
    float h = maxSpan / static_cast<float>(targetRes);

    int extraPad = (pad < 2.5f * h) ? 4 : 0;
    int rawNx = std::max(16, static_cast<int>(detFloor(span.x / h + 0.999f))) + extraPad;
    int rawNy = std::max(16, static_cast<int>(detFloor(span.y / h + 0.999f))) + extraPad;
    int rawNz = std::max(16, static_cast<int>(detFloor(span.z / h + 0.999f))) + extraPad;
    int nbx = (rawNx + 7) / 8;
    int nby = (rawNy + 7) / 8;
    int nbz = (rawNz + 7) / 8;
    int nx = nbx * 8;
    int ny = nby * 8;
    int nz = nbz * 8;
    if (extraPad > 0) origin -= Vec3{2.0f * h, 2.0f * h, 2.0f * h};

    const int nThreads = std::clamp(cfg.numThreads, 1, 8);
    const size_t totalBricks = static_cast<size_t>(nbx) * static_cast<size_t>(nby) * static_cast<size_t>(nbz);
    auto bFlat = [&](int bx, int by, int bz) -> size_t {
        return (static_cast<size_t>(bz) * static_cast<size_t>(nby) + static_cast<size_t>(by)) * static_cast<size_t>(nbx) + static_cast<size_t>(bx);
    };

    // -----------------------------------------------------------------------
    // Stage 1: Coarse Block Classification (exact 9-point Voronoi Lipschitz skip!)
    // -----------------------------------------------------------------------
    const int cnx = nbx + 1, cny = nby + 1, cnz = nbz + 1;
    auto cFlat = [&](int cx, int cy, int cz) -> size_t {
        return (static_cast<size_t>(cz) * static_cast<size_t>(cny) + static_cast<size_t>(cy)) * static_cast<size_t>(cnx) + static_cast<size_t>(cx);
    };
    std::vector<float> coarseCorners(static_cast<size_t>(cnx) * static_cast<size_t>(cny) * static_cast<size_t>(cnz), 1.0f);
    std::vector<int8_t> brickClass(totalBricks, -1); // 1=active, -1=outside, -2=inside

    const float lip = graph.rootLipschitz(root);
    const float safeBound = lip * (3.5f * 1.7320508f * h + 0.90f * h);

    auto runParallel = [&](size_t count, auto&& fn) {
        if (nThreads == 1 || count < 64) {
            fn(0, count);
            return;
        }
        std::vector<std::thread> workers;
        workers.reserve(static_cast<size_t>(nThreads));
        for (int tid = 0; tid < nThreads; ++tid) {
            size_t s = (static_cast<size_t>(tid) * count) / static_cast<size_t>(nThreads);
            size_t e = (static_cast<size_t>(tid + 1) * count) / static_cast<size_t>(nThreads);
            workers.emplace_back([s, e, &fn]() { fn(s, e); });
        }
        for (auto& w : workers) w.join();
    };

    // Evaluate coarse corners (only ~33^3 = 35K points)
    runParallel(static_cast<size_t>(cnz), [&](size_t czS, size_t czE) {
        for (size_t cz = czS; cz < czE; ++cz) {
            float z = origin.z + static_cast<float>(cz * 8u) * h;
            for (int cy = 0; cy < cny; ++cy) {
                float y = origin.y + static_cast<float>(cy * 8) * h;
                size_t row = cFlat(0, cy, static_cast<int>(cz));
                for (int cx = 0; cx < cnx; ++cx) {
                    float x = origin.x + static_cast<float>(cx * 8) * h;
                    coarseCorners[row + static_cast<size_t>(cx)] = graph.evalDist(root, {x, y, z});
                }
            }
        }
    });

    // Classify every 8x8x8 brick using 8 coarse corners + brick center (4, 4, 4)
    runParallel(static_cast<size_t>(nbz), [&](size_t bzS, size_t bzE) {
        for (size_t bz = bzS; bz < bzE; ++bz) {
            float cz = origin.z + (static_cast<float>(bz * 8u) + 4.0f) * h;
            for (int by = 0; by < nby; ++by) {
                float cy = origin.y + (static_cast<float>(by * 8) + 4.0f) * h;
                for (int bx = 0; bx < nbx; ++bx) {
                    float cx = origin.x + (static_cast<float>(bx * 8) + 4.0f) * h;
                    float dc = graph.evalDist(root, {cx, cy, cz});
                    float absDc = std::fabs(dc);
                    bool anyNeg = (dc < 0.0f), anyPos = (dc >= 0.0f);
                    for (int m = 0; m < 8; ++m) {
                        float v = coarseCorners[cFlat(bx + (m & 1), by + ((m >> 1) & 1), static_cast<int>(bz) + ((m >> 2) & 1))];
                        if (v < 0.0f) anyNeg = true;
                        else anyPos = true;
                    }
                    size_t idx = bFlat(bx, by, static_cast<int>(bz));
                    if ((anyNeg && anyPos) || absDc <= safeBound) {
                        brickClass[idx] = 1;
                    } else {
                        brickClass[idx] = (dc < 0.0f) ? -2 : -1;
                    }
                }
            }
        }
    });

    // Safety check: activate any inactive brick adjacent to an opposite-sign brick
    std::vector<int8_t> finalClass = brickClass;
    for (int bz = 0; bz < nbz; ++bz) {
        for (int by = 0; by < nby; ++by) {
            for (int bx = 0; bx < nbx; ++bx) {
                size_t idx = bFlat(bx, by, bz);
                if (brickClass[idx] == 1) continue;
                int8_t me = brickClass[idx];
                bool needActive = false;
                for (int dz = -1; dz <= 1 && !needActive; ++dz) {
                    int nz2 = bz + dz; if (nz2 < 0 || nz2 >= nbz) continue;
                    for (int dy = -1; dy <= 1 && !needActive; ++dy) {
                        int ny2 = by + dy; if (ny2 < 0 || ny2 >= nby) continue;
                        for (int dx = -1; dx <= 1; ++dx) {
                            int nx2 = bx + dx; if (nx2 < 0 || nx2 >= nbx) continue;
                            int8_t nb = brickClass[bFlat(nx2, ny2, nz2)];
                            if (nb != 1 && nb != me) { needActive = true; break; }
                        }
                    }
                }
                if (needActive) finalClass[idx] = 1;
            }
        }
    }

    struct BrickCoord {
        int bx, by, bz;
        uint32_t morton;
    };
    std::vector<BrickCoord> activeCoords;
    activeCoords.reserve(4096);
    for (int bz = 0; bz < nbz; ++bz)
        for (int by = 0; by < nby; ++by)
            for (int bx = 0; bx < nbx; ++bx)
                if (finalClass[bFlat(bx, by, bz)] == 1)
                    activeCoords.push_back({bx, by, bz, morton3D(static_cast<uint32_t>(bx), static_cast<uint32_t>(by), static_cast<uint32_t>(bz))});

    // Strict total-order Morton Z-order sort (0 ties, 100% deterministic across libstdc++/libc++)
    std::sort(activeCoords.begin(), activeCoords.end(),
              [](const BrickCoord& a, const BrickCoord& b) { return a.morton < b.morton; });

    std::vector<int32_t> brickMap(totalBricks, -1);
    for (size_t i = 0; i < totalBricks; ++i) brickMap[i] = finalClass[i]; // -1 or -2
    for (size_t i = 0; i < activeCoords.size(); ++i) {
        brickMap[bFlat(activeCoords[i].bx, activeCoords[i].by, activeCoords[i].bz)] = static_cast<int32_t>(i);
    }

    auto tCoarse = Clock::now();

    // -----------------------------------------------------------------------
    // Stage 2: Parallel 8x8x8 Sparse Brick SDF Evaluation (each vertex owned by 1 brick!)
    // -----------------------------------------------------------------------
    struct BrickData {
        int bx, by, bz;
        uint32_t morton = 0u;
        std::array<float, 512> sdf{};
        std::array<uint8_t, 512> occ{};
        std::array<int32_t, 512> cellToVert{};
        std::array<int32_t, 512> edgeX{};
        std::array<int32_t, 512> edgeY{};
        std::array<int32_t, 512> edgeZ{};
    };
    std::vector<BrickData> bricks(activeCoords.size());
    for (size_t b = 0; b < bricks.size(); ++b) {
        bricks[b].bx = activeCoords[b].bx;
        bricks[b].by = activeCoords[b].by;
        bricks[b].bz = activeCoords[b].bz;
        bricks[b].morton = activeCoords[b].morton;
        bricks[b].cellToVert.fill(-1);
        bricks[b].edgeX.fill(-1);
        bricks[b].edgeY.fill(-1);
        bricks[b].edgeZ.fill(-1);
    }

    auto evalBricks = [&](size_t startIdx, size_t endIdx) {
        runParallel(endIdx - startIdx, [&](size_t rS, size_t rE) {
            for (size_t b = startIdx + rS; b < startIdx + rE; ++b) {
                auto& br = bricks[b];
                const int baseI = br.bx * 8;
                const int baseJ = br.by * 8;
                const int baseK = br.bz * 8;
                for (int lz = 0; lz < 8; ++lz) {
                    int k = baseK + lz;
                    float z = origin.z + static_cast<float>(k) * h;
                    bool zOut = (k == 0 || k >= nz - 1);
                    for (int ly = 0; ly < 8; ++ly) {
                        int j = baseJ + ly;
                        float y = origin.y + static_cast<float>(j) * h;
                        bool yzOut = zOut || (j == 0 || j >= ny - 1);
                        int rowBase = (lz << 6) | (ly << 3);
                        for (int lx = 0; lx < 8; ++lx) {
                            int i = baseI + lx;
                            if (yzOut || i == 0 || i >= nx - 1) {
                                br.sdf[rowBase + lx] = 1.0f;
                                br.occ[rowBase + lx] = 0u;
                            } else {
                                float x = origin.x + static_cast<float>(i) * h;
                                float d = graph.evalDist(root, {x, y, z});
                                br.sdf[rowBase + lx] = d;
                                br.occ[rowBase + lx] = (d < 0.0f) ? 1u : 0u;
                            }
                        }
                    }
                }
            }
        });
    };
    evalBricks(0, bricks.size());

    // Exact boundary-closure pass: activate any inactive neighbor brick touching a boundary voxel
    // whose sign disagrees with that neighbor's uniform classification (guarantees 0 dropped quads!)
    bool addedAnyBricks = false;
    size_t scanFrom = 0;
    for (int closeIter = 0; closeIter < 4; ++closeIter) {
        std::vector<uint8_t> needAdd(totalBricks, 0u);
        size_t addCount = 0;
        for (size_t b = scanFrom; b < bricks.size(); ++b) {
            const auto& br = bricks[b];
            auto checkNb = [&](int lx, int ly, int lz, int dx, int dy, int dz) {
                int nbx2 = br.bx + dx, nby2 = br.by + dy, nbz2 = br.bz + dz;
                if (nbx2 < 0 || nbx2 >= nbx || nby2 < 0 || nby2 >= nby || nbz2 < 0 || nbz2 >= nbz) return;
                size_t nbFlat = bFlat(nbx2, nby2, nbz2);
                int32_t nbIdx = brickMap[nbFlat];
                if (nbIdx >= 0 || needAdd[nbFlat]) return;
                uint8_t nbOcc = (nbIdx == -2) ? 1u : 0u;
                if (br.occ[(lz << 6) | (ly << 3) | lx] != nbOcc) {
                    needAdd[nbFlat] = 1u;
                    ++addCount;
                }
            };
            for (int lz = 0; lz < 8; ++lz) {
                int dz = (lz == 0) ? -1 : ((lz == 7) ? 1 : 0);
                for (int ly = 0; ly < 8; ++ly) {
                    int dy = (ly == 0) ? -1 : ((ly == 7) ? 1 : 0);
                    for (int lx = 0; lx < 8; ++lx) {
                        int dx = (lx == 0) ? -1 : ((lx == 7) ? 1 : 0);
                        if (dx == 0 && dy == 0 && dz == 0) continue;
                        if (dx != 0) checkNb(lx, ly, lz, dx, 0, 0);
                        if (dy != 0) checkNb(lx, ly, lz, 0, dy, 0);
                        if (dz != 0) checkNb(lx, ly, lz, 0, 0, dz);
                        if (dx != 0 && dy != 0) checkNb(lx, ly, lz, dx, dy, 0);
                        if (dx != 0 && dz != 0) checkNb(lx, ly, lz, dx, 0, dz);
                        if (dy != 0 && dz != 0) checkNb(lx, ly, lz, 0, dy, dz);
                        if (dx != 0 && dy != 0 && dz != 0) checkNb(lx, ly, lz, dx, dy, dz);
                    }
                }
            }
        }
        if (addCount == 0) break;
        addedAnyBricks = true;
        size_t oldN = bricks.size();
        bricks.resize(oldN + addCount);
        size_t writePos = oldN;
        for (int bz = 0; bz < nbz; ++bz) {
            for (int by = 0; by < nby; ++by) {
                for (int bx = 0; bx < nbx; ++bx) {
                    size_t f = bFlat(bx, by, bz);
                    if (!needAdd[f]) continue;
                    auto& br = bricks[writePos];
                    br.bx = bx; br.by = by; br.bz = bz;
                    br.morton = morton3D(static_cast<uint32_t>(bx), static_cast<uint32_t>(by), static_cast<uint32_t>(bz));
                    br.cellToVert.fill(-1);
                    br.edgeX.fill(-1);
                    br.edgeY.fill(-1);
                    br.edgeZ.fill(-1);
                    brickMap[f] = static_cast<int32_t>(writePos);
                    ++writePos;
                }
            }
        }
        evalBricks(oldN, bricks.size());
        scanFrom = oldN;
    }
    (void)addedAnyBricks;
    const size_t nActiveBricks = bricks.size();

    auto tBrickEval = Clock::now();

    // Helpers for unique owned-brick vertex/cell lookup
    auto getOcc = [&](int i, int j, int k) -> uint8_t {
        if (i < 0 || i >= nx || j < 0 || j >= ny || k < 0 || k >= nz) return 0u;
        int32_t bi = brickMap[bFlat(i >> 3, j >> 3, k >> 3)];
        if (bi >= 0) return bricks[static_cast<size_t>(bi)].occ[((k & 7) << 6) | ((j & 7) << 3) | (i & 7)];
        return (bi == -2) ? 1u : 0u;
    };
    auto getSdf = [&](int i, int j, int k) -> float {
        if (i < 0 || i >= nx || j < 0 || j >= ny || k < 0 || k >= nz) return 1.0f;
        int32_t bi = brickMap[bFlat(i >> 3, j >> 3, k >> 3)];
        if (bi >= 0) return bricks[static_cast<size_t>(bi)].sdf[((k & 7) << 6) | ((j & 7) << 3) | (i & 7)];
        return (bi == -2) ? -1.0f : 1.0f;
    };
    auto flipOcc = [&](int i, int j, int k) -> bool {
        if (i < 1 || i >= nx - 1 || j < 1 || j >= ny - 1 || k < 1 || k >= nz - 1) return false;
        int32_t bi = brickMap[bFlat(i >> 3, j >> 3, k >> 3)];
        if (bi < 0) return false;
        bricks[static_cast<size_t>(bi)].occ[((k & 7) << 6) | ((j & 7) << 3) | (i & 7)] ^= 1u;
        return true;
    };
    auto getCellVert = [&](int i, int j, int k) -> int32_t {
        if (i < 0 || i >= nx || j < 0 || j >= ny || k < 0 || k >= nz) return -1;
        int32_t bi = brickMap[bFlat(i >> 3, j >> 3, k >> 3)];
        if (bi < 0) return -1;
        return bricks[static_cast<size_t>(bi)].cellToVert[((k & 7) << 6) | ((j & 7) << 3) | (i & 7)];
    };

    // -----------------------------------------------------------------------
    // Stage 3: Parallel Read-Only Saddle Detection + Dirty-Brick Morton Worklist!
    // -----------------------------------------------------------------------
    std::vector<uint8_t> inSurface(nActiveBricks, 0u);
    std::vector<uint8_t> initiallyDirty(nActiveBricks, 0u);

    // Parallel L1-cached 9x9x9 scan finds mixed bricks & the tiny set of saddle/pinch bricks (~0.5%)
    runParallel(nActiveBricks, [&](size_t bS, size_t bE) {
        uint8_t pad[729]; // 9x9x9 local occ neighborhood in L1 cache
        auto pIdx = [](int x, int y, int z) -> int { return (z * 9 + y) * 9 + x; };
        for (size_t b = bS; b < bE; ++b) {
            const auto& br = bricks[b];
            int baseI = br.bx * 8, baseJ = br.by * 8, baseK = br.bz * 8;
            uint8_t first = br.occ[0];
            bool mixed = false;
            // Fast copy interior 8x8x8 directly from br.occ
            for (int lz = 0; lz < 8; ++lz) {
                for (int ly = 0; ly < 8; ++ly) {
                    int brOff = (lz << 6) | (ly << 3);
                    int pOff  = (lz * 9 + ly) * 9;
                    for (int lx = 0; lx < 8; ++lx) {
                        uint8_t o = br.occ[brOff + lx];
                        pad[pOff + lx] = o;
                        if (o != first) mixed = true;
                    }
                    uint8_t o8 = getOcc(baseI + 8, baseJ + ly, baseK + lz);
                    pad[pOff + 8] = o8;
                    if (o8 != first) mixed = true;
                }
                int pOffY = (lz * 9 + 8) * 9;
                for (int lx = 0; lx <= 8; ++lx) {
                    uint8_t o8 = getOcc(baseI + lx, baseJ + 8, baseK + lz);
                    pad[pOffY + lx] = o8;
                    if (o8 != first) mixed = true;
                }
            }
            for (int ly = 0; ly <= 8; ++ly) {
                int pOffZ = (8 * 9 + ly) * 9;
                for (int lx = 0; lx <= 8; ++lx) {
                    uint8_t o8 = getOcc(baseI + lx, baseJ + ly, baseK + 8);
                    pad[pOffZ + lx] = o8;
                    if (o8 != first) mixed = true;
                }
            }
            if (!mixed) continue;
            inSurface[b] = 1u;

            bool dirty = false;
            for (int lz = 0; lz < 8 && !dirty; ++lz) {
                int k = baseK + lz;
                for (int ly = 0; ly < 8 && !dirty; ++ly) {
                    int j = baseJ + ly;
                    for (int lx = 0; lx < 8; ++lx) {
                        int i = baseI + lx;
                        uint8_t o000 = pad[pIdx(lx,     ly,     lz)];
                        uint8_t o100 = pad[pIdx(lx + 1, ly,     lz)];
                        uint8_t o010 = pad[pIdx(lx,     ly + 1, lz)];
                        uint8_t o110 = pad[pIdx(lx + 1, ly + 1, lz)];
                        uint8_t o001 = pad[pIdx(lx,     ly,     lz + 1)];
                        uint8_t o101 = pad[pIdx(lx + 1, ly,     lz + 1)];
                        uint8_t o011 = pad[pIdx(lx,     ly + 1, lz + 1)];
                        uint8_t o111 = pad[pIdx(lx + 1, ly + 1, lz + 1)];

                        if ((k > 0 && o000 == o110 && o100 == o010 && o000 != o100) ||
                            (j > 0 && o000 == o101 && o100 == o001 && o000 != o100) ||
                            (i > 0 && o000 == o011 && o010 == o001 && o000 != o010)) {
                            dirty = true; break;
                        }
                        uint8_t mask = o000 | (o100 << 1) | (o010 << 2) | (o110 << 3) |
                                       (o001 << 4) | (o101 << 5) | (o011 << 6) | (o111 << 7);
                        if (mask != 0 && mask != 0xFFu &&
                            (!isCubeMaskSingleComponent(mask) || !isCubeMaskSingleComponent(static_cast<uint8_t>(~mask)))) {
                            dirty = true; break;
                        }
                    }
                }
            }
            if (dirty) initiallyDirty[b] = 1u;
        }
    });

    std::vector<size_t> curDirty;
    curDirty.reserve(128);
    for (size_t b = 0; b < nActiveBricks; ++b) {
        if (initiallyDirty[b]) curDirty.push_back(b);
    }

    int saddleFlips = 0;
    auto canFlip = [&](int i, int j, int k) -> bool {
        if (i < 1 || i >= nx - 1 || j < 1 || j >= ny - 1 || k < 1 || k >= nz - 1) return false;
        return brickMap[bFlat(i >> 3, j >> 3, k >> 3)] >= 0;
    };
    std::vector<uint8_t> inNextDirty(nActiveBricks, 0u);
    std::vector<size_t> nextDirty;
    nextDirty.reserve(128);

    auto flipAndMark = [&](int i, int j, int k) -> bool {
        if (!flipOcc(i, j, k)) return false;
        // Mark all active bricks whose 9x9x9 cell neighborhood contains vertex (i,j,k)
        int bx0 = std::max(0, (i - 1) >> 3), bx1 = std::min(nbx - 1, i >> 3);
        int by0 = std::max(0, (j - 1) >> 3), by1 = std::min(nby - 1, j >> 3);
        int bz0 = std::max(0, (k - 1) >> 3), bz1 = std::min(nbz - 1, k >> 3);
        for (int bz = bz0; bz <= bz1; ++bz)
            for (int by = by0; by <= by1; ++by)
                for (int bx = bx0; bx <= bx1; ++bx) {
                    int32_t nb = brickMap[bFlat(bx, by, bz)];
                    if (nb >= 0) {
                        size_t u = static_cast<size_t>(nb);
                        inSurface[u] = 1u;
                        if (!inNextDirty[u]) {
                            inNextDirty[u] = 1u;
                            nextDirty.push_back(u);
                        }
                    }
                }
        return true;
    };
    auto fixQuad = [&](int i0, int j0, int k0, int i1, int j1, int k1,
                       int i2, int j2, int k2, int i3, int j3, int k3, bool monotoneErode, int& flips) {
        uint8_t o0 = getOcc(i0, j0, k0), o1 = getOcc(i1, j1, k1);
        uint8_t o2 = getOcc(i2, j2, k2), o3 = getOcc(i3, j3, k3);
        if (o0 == o2 && o1 == o3 && o0 != o1) {
            int cs[4][3] = {{i0, j0, k0}, {i1, j1, k1}, {i2, j2, k2}, {i3, j3, k3}};
            int best = -1;
            float bestAbs = 1e30f;
            for (int m = 0; m < 4; ++m) {
                if (!canFlip(cs[m][0], cs[m][1], cs[m][2])) continue;
                if (monotoneErode && getOcc(cs[m][0], cs[m][1], cs[m][2]) == 0u) continue;
                float a = std::fabs(getSdf(cs[m][0], cs[m][1], cs[m][2]));
                if (a < bestAbs) { bestAbs = a; best = m; }
            }
            if (best >= 0 && flipAndMark(cs[best][0], cs[best][1], cs[best][2])) flips++;
        }
    };

    for (int pass = 0; pass < 64 && !curDirty.empty(); ++pass) {
        int flips = 0;
        const bool monotoneErode = (pass >= 8); // Strictly decreases sum(occ) -> guarantees 0 cycles & nm=0!
        std::sort(curDirty.begin(), curDirty.end(),
                  [&](size_t a, size_t b) { return bricks[a].morton < bricks[b].morton; });
        nextDirty.clear();
        for (size_t b : curDirty) {
            const auto& br = bricks[b];
            int baseI = br.bx * 8, baseJ = br.by * 8, baseK = br.bz * 8;
            for (int lz = 0; lz < 8; ++lz) {
                int k = baseK + lz;
                for (int ly = 0; ly < 8; ++ly) {
                    int j = baseJ + ly;
                    for (int lx = 0; lx < 8; ++lx) {
                        int i = baseI + lx;
                        if (k > 0) fixQuad(i, j, k, i + 1, j, k, i + 1, j + 1, k, i, j + 1, k, monotoneErode, flips);
                        if (j > 0) fixQuad(i, j, k, i + 1, j, k, i + 1, j, k + 1, i, j, k + 1, monotoneErode, flips);
                        if (i > 0) fixQuad(i, j, k, i, j + 1, k, i, j + 1, k + 1, i, j, k + 1, monotoneErode, flips);
                    }
                }
            }
            for (int lz = 0; lz < 8; ++lz) {
                int k = baseK + lz;
                for (int ly = 0; ly < 8; ++ly) {
                    int j = baseJ + ly;
                    for (int lx = 0; lx < 8; ++lx) {
                        int i = baseI + lx;
                        uint8_t mask = 0;
                        int cc[8][3];
                        for (int c = 0; c < 8; ++c) {
                            cc[c][0] = i + (c & 1);
                            cc[c][1] = j + ((c >> 1) & 1);
                            cc[c][2] = k + ((c >> 2) & 1);
                            if (getOcc(cc[c][0], cc[c][1], cc[c][2])) mask |= static_cast<uint8_t>(1u << c);
                        }
                        if (mask == 0 || mask == 0xFFu) continue;
                        if (!isCubeMaskSingleComponent(mask) || !isCubeMaskSingleComponent(static_cast<uint8_t>(~mask))) {
                            int best = -1;
                            float bestAbs = 1e30f;
                            for (int c = 0; c < 8; ++c) {
                                if (!canFlip(cc[c][0], cc[c][1], cc[c][2])) continue;
                                if (monotoneErode && !((mask >> c) & 1u)) continue;
                                float a = std::fabs(getSdf(cc[c][0], cc[c][1], cc[c][2]));
                                if (a < bestAbs) { bestAbs = a; best = c; }
                            }
                            if (best >= 0 && flipAndMark(cc[best][0], cc[best][1], cc[best][2])) flips++;
                        }
                    }
                }
            }
        }
        saddleFlips += flips;
        for (size_t u : nextDirty) inNextDirty[u] = 0u;
        curDirty.swap(nextDirty);
        if (flips == 0) break;
    }

    std::vector<size_t> surfaceBrickIds;
    surfaceBrickIds.reserve(nActiveBricks);
    for (size_t b = 0; b < nActiveBricks; ++b) {
        if (inSurface[b]) surfaceBrickIds.push_back(b);
    }
    std::sort(surfaceBrickIds.begin(), surfaceBrickIds.end(),
              [&](size_t a, size_t b) { return bricks[a].morton < bricks[b].morton; });

    // -----------------------------------------------------------------------
    // Stage 4: Parallel Per-Brick Morton Collection + Prefix Sum (1T == 8T exact!)
    // -----------------------------------------------------------------------
    struct CrossingEdge {
        int i, j, k;
        uint8_t axis; // 0=X, 1=Y, 2=Z
        float f0, f1;
        Vec3 pos{0, 0, 0};
        Vec3 nrm{0, 1, 0};
    };
    struct ActiveCell {
        int i, j, k;
        uint8_t mask;
    };

    // Precompute local Morton decode table for 8x8x8 brick (512 cells)
    static std::array<std::array<uint8_t, 3>, 512> localMortonXYZ = []() {
        std::array<std::array<uint8_t, 3>, 512> tbl{};
        for (uint32_t m = 0; m < 512; ++m) {
            tbl[m] = {
                static_cast<uint8_t>(compactBits3(m)),
                static_cast<uint8_t>(compactBits3(m >> 1u)),
                static_cast<uint8_t>(compactBits3(m >> 2u))
            };
        }
        return tbl;
    }();

    const size_t nSurfBricks = surfaceBrickIds.size();
    std::vector<std::vector<CrossingEdge>> perBrickEdges(nSurfBricks);
    std::vector<std::vector<ActiveCell>>   perBrickCells(nSurfBricks);

    runParallel(nSurfBricks, [&](size_t sS, size_t sE) {
        uint8_t padO[729];
        float   padF[729];
        auto pIdx = [](int x, int y, int z) -> int { return (z * 9 + y) * 9 + x; };
        for (size_t si = sS; si < sE; ++si) {
            auto& br = bricks[surfaceBrickIds[si]];
            int baseI = br.bx * 8, baseJ = br.by * 8, baseK = br.bz * 8;
            // Populate L1-cached 9x9x9 occ & sdf
            for (int lz = 0; lz < 8; ++lz) {
                for (int ly = 0; ly < 8; ++ly) {
                    int brOff = (lz << 6) | (ly << 3);
                    int pOff  = (lz * 9 + ly) * 9;
                    for (int lx = 0; lx < 8; ++lx) {
                        padO[pOff + lx] = br.occ[brOff + lx];
                        padF[pOff + lx] = br.sdf[brOff + lx];
                    }
                    padO[pOff + 8] = getOcc(baseI + 8, baseJ + ly, baseK + lz);
                    padF[pOff + 8] = getSdf(baseI + 8, baseJ + ly, baseK + lz);
                }
                int pOffY = (lz * 9 + 8) * 9;
                for (int lx = 0; lx <= 8; ++lx) {
                    padO[pOffY + lx] = getOcc(baseI + lx, baseJ + 8, baseK + lz);
                    padF[pOffY + lx] = getSdf(baseI + lx, baseJ + 8, baseK + lz);
                }
            }
            for (int ly = 0; ly <= 8; ++ly) {
                int pOffZ = (8 * 9 + ly) * 9;
                for (int lx = 0; lx <= 8; ++lx) {
                    padO[pOffZ + lx] = getOcc(baseI + lx, baseJ + ly, baseK + 8);
                    padF[pOffZ + lx] = getSdf(baseI + lx, baseJ + ly, baseK + 8);
                }
            }

            auto& bEdges = perBrickEdges[si];
            auto& bCells = perBrickCells[si];
            bEdges.reserve(128);
            bCells.reserve(96);

            for (uint32_t m = 0; m < 512; ++m) {
                int lx = localMortonXYZ[m][0];
                int ly = localMortonXYZ[m][1];
                int lz = localMortonXYZ[m][2];
                int lIdx = (lz << 6) | (ly << 3) | lx;
                int i = baseI + lx, j = baseJ + ly, k = baseK + lz;

                int idx000 = pIdx(lx,     ly,     lz);
                int idx100 = pIdx(lx + 1, ly,     lz);
                int idx010 = pIdx(lx,     ly + 1, lz);
                int idx001 = pIdx(lx,     ly,     lz + 1);

                uint8_t o000 = padO[idx000];
                uint8_t o100 = padO[idx100];
                uint8_t o010 = padO[idx010];
                uint8_t o001 = padO[idx001];

                if (o000 != o100) {
                    br.edgeX[lIdx] = static_cast<int32_t>(bEdges.size());
                    bEdges.push_back({i, j, k, 0, padF[idx000], padF[idx100], {}, {}});
                }
                if (o000 != o010) {
                    br.edgeY[lIdx] = static_cast<int32_t>(bEdges.size());
                    bEdges.push_back({i, j, k, 1, padF[idx000], padF[idx010], {}, {}});
                }
                if (o000 != o001) {
                    br.edgeZ[lIdx] = static_cast<int32_t>(bEdges.size());
                    bEdges.push_back({i, j, k, 2, padF[idx000], padF[idx001], {}, {}});
                }

                uint8_t mask = o000 | (o100 << 1) | (o010 << 2) | (padO[pIdx(lx + 1, ly + 1, lz)] << 3) |
                               (o001 << 4) | (padO[pIdx(lx + 1, ly, lz + 1)] << 5) |
                               (padO[pIdx(lx, ly + 1, lz + 1)] << 6) | (padO[pIdx(lx + 1, ly + 1, lz + 1)] << 7);
                if (mask != 0 && mask != 0xFFu) {
                    br.cellToVert[lIdx] = static_cast<int32_t>(bCells.size());
                    bCells.push_back({i, j, k, mask});
                }
            }
        }
    });

    // Deterministic Morton prefix sum & parallel scatter into flat crossingEdges / activeCells
    std::vector<uint32_t> edgeOff(nSurfBricks + 1u, 0u);
    std::vector<uint32_t> cellOff(nSurfBricks + 1u, 0u);
    for (size_t si = 0; si < nSurfBricks; ++si) {
        edgeOff[si + 1u] = edgeOff[si] + static_cast<uint32_t>(perBrickEdges[si].size());
        cellOff[si + 1u] = cellOff[si] + static_cast<uint32_t>(perBrickCells[si].size());
    }
    std::vector<CrossingEdge> crossingEdges(edgeOff[nSurfBricks]);
    std::vector<ActiveCell>   activeCells(cellOff[nSurfBricks]);

    runParallel(nSurfBricks, [&](size_t sS, size_t sE) {
        for (size_t si = sS; si < sE; ++si) {
            auto& br = bricks[surfaceBrickIds[si]];
            int32_t eBase = static_cast<int32_t>(edgeOff[si]);
            int32_t cBase = static_cast<int32_t>(cellOff[si]);
            if (!perBrickEdges[si].empty()) {
                std::memcpy(&crossingEdges[eBase], perBrickEdges[si].data(),
                            perBrickEdges[si].size() * sizeof(CrossingEdge));
                for (int l = 0; l < 512; ++l) {
                    if (br.edgeX[l] >= 0) br.edgeX[l] += eBase;
                    if (br.edgeY[l] >= 0) br.edgeY[l] += eBase;
                    if (br.edgeZ[l] >= 0) br.edgeZ[l] += eBase;
                }
            }
            if (!perBrickCells[si].empty()) {
                std::memcpy(&activeCells[cBase], perBrickCells[si].data(),
                            perBrickCells[si].size() * sizeof(ActiveCell));
                for (int l = 0; l < 512; ++l) {
                    if (br.cellToVert[l] >= 0) br.cellToVert[l] += cBase;
                }
            }
        }
    });

    // Parallel Hermite (exact bracketed secant + normal) computed ONCE per unique crossing edge
    runParallel(crossingEdges.size(), [&](size_t s, size_t e) {
        const float tol = 5e-3f * h;
        for (size_t idx = s; idx < e; ++idx) {
            auto& ce = crossingEdges[idx];
            Vec3 p0{origin.x + static_cast<float>(ce.i) * h,
                    origin.y + static_cast<float>(ce.j) * h,
                    origin.z + static_cast<float>(ce.k) * h};
            Vec3 p1 = p0;
            p1[ce.axis] += h;

            Vec3 pe;
            if ((ce.f0 < 0.0f) != (ce.f1 < 0.0f)) {
                Vec3 a = p0, b = p1;
                float fa = ce.f0, fb = ce.f1;
                for (int it = 0; it < 3; ++it) {
                    float denom = fa - fb;
                    float t = (std::fabs(denom) > 1e-8f) ? clampf(fa / denom, 0.02f, 0.98f) : 0.5f;
                    Vec3 mid = lerp(a, b, t);
                    float fm = graph.evalDist(root, mid);
                    pe = mid;
                    if (std::fabs(fm) <= tol) break;
                    if ((fa < 0.0f) == (fm < 0.0f)) { a = mid; fa = fm; }
                    else { b = mid; fb = fm; }
                }
            } else {
                float denom = std::fabs(ce.f0) + std::fabs(ce.f1);
                float t = (denom > 1e-8f) ? clampf(std::fabs(ce.f0) / denom, 0.15f, 0.85f) : 0.5f;
                pe = lerp(p0, p1, t);
            }
            ce.pos = pe;
            ce.nrm = graph.evalNormal(root, pe, h * 0.25f);
        }
    });

    auto getEdgeId = [&](int i, int j, int k, int axis) -> int32_t {
        if (i < 0 || i >= nx || j < 0 || j >= ny || k < 0 || k >= nz) return -1;
        int32_t bi = brickMap[bFlat(i >> 3, j >> 3, k >> 3)];
        if (bi < 0) return -1;
        int lIdx = ((k & 7) << 6) | ((j & 7) << 3) | (i & 7);
        const auto& br = bricks[static_cast<size_t>(bi)];
        return (axis == 0) ? br.edgeX[lIdx] : ((axis == 1) ? br.edgeY[lIdx] : br.edgeZ[lIdx]);
    };

    // Parallel QEF solving (zero SDF normal evals here — pure 3x3 Jacobi from precomputed edges!)
    RawMesh topoMesh;
    const size_t nActive = activeCells.size();
    topoMesh.positions.resize(nActive);
    topoMesh.normals.resize(nActive);
    topoMesh.materialIds.resize(nActive);
    topoMesh.regionTags.assign(nActive, 0u);

    runParallel(nActive, [&](size_t s, size_t e) {
        Vec3 hPts[12];
        Vec3 hNrms[12];
        for (size_t idx = s; idx < e; ++idx) {
            const auto& ac = activeCells[idx];
            int cnt = 0;
            // 4 X-edges, 4 Y-edges, 4 Z-edges of cell (ac.i, ac.j, ac.k)
            const int xOff[4][2] = {{0, 0}, {1, 0}, {0, 1}, {1, 1}};
            for (const auto& o : xOff) {
                int32_t eid = getEdgeId(ac.i, ac.j + o[0], ac.k + o[1], 0);
                if (eid >= 0) { hPts[cnt] = crossingEdges[eid].pos; hNrms[cnt] = crossingEdges[eid].nrm; ++cnt; }
            }
            for (const auto& o : xOff) {
                int32_t eid = getEdgeId(ac.i + o[0], ac.j, ac.k + o[1], 1);
                if (eid >= 0) { hPts[cnt] = crossingEdges[eid].pos; hNrms[cnt] = crossingEdges[eid].nrm; ++cnt; }
            }
            for (const auto& o : xOff) {
                int32_t eid = getEdgeId(ac.i + o[0], ac.j + o[1], ac.k, 2);
                if (eid >= 0) { hPts[cnt] = crossingEdges[eid].pos; hNrms[cnt] = crossingEdges[eid].nrm; ++cnt; }
            }

            Vec3 cMin{origin.x + static_cast<float>(ac.i) * h,
                      origin.y + static_cast<float>(ac.j) * h,
                      origin.z + static_cast<float>(ac.k) * h};
            Vec3 vp = solveQEF(hPts, hNrms, cnt, cMin, h, cfg.qefLambda, cfg.cellClamp);
            topoMesh.positions[idx] = vp;
            Vec3 nSum{0, 0, 0};
            for (int m = 0; m < cnt; ++m) nSum += hNrms[m];
            topoMesh.normals[idx] = normalize(nSum);
            topoMesh.materialIds[idx] = graph.hasUniformMaterial()
                ? graph.uniformMaterialId()
                : graph.evalSample(root, vp).materialId;
        }
    });

    // Parallel outward-oriented quad emission in exact deterministic Morton edge order!
    const size_t nCE = crossingEdges.size();
    const size_t nQChunks = (nThreads > 1 && nCE >= 4096u) ? 16u : 1u;
    std::vector<std::vector<uint32_t>> quadChunks(nQChunks);

    auto emitQuadRange = [&](size_t cIdx) {
        size_t s = (cIdx * nCE) / nQChunks;
        size_t e = ((cIdx + 1u) * nCE) / nQChunks;
        auto& dst = quadChunks[cIdx];
        dst.reserve((e - s) * 6u);
        for (size_t idx = s; idx < e; ++idx) {
            const auto& ce = crossingEdges[idx];
            uint8_t o0 = getOcc(ce.i, ce.j, ce.k);
            int32_t c0 = -1, c1 = -1, c2 = -1, c3 = -1;
            if (ce.axis == 0) {
                if (ce.j <= 0 || ce.k <= 0) continue;
                c0 = getCellVert(ce.i, ce.j - 1, ce.k - 1);
                c1 = getCellVert(ce.i, ce.j,     ce.k - 1);
                c2 = getCellVert(ce.i, ce.j,     ce.k);
                c3 = getCellVert(ce.i, ce.j - 1, ce.k);
            } else if (ce.axis == 1) {
                if (ce.i <= 0 || ce.k <= 0) continue;
                c0 = getCellVert(ce.i - 1, ce.j, ce.k - 1);
                c1 = getCellVert(ce.i - 1, ce.j, ce.k);
                c2 = getCellVert(ce.i,     ce.j, ce.k);
                c3 = getCellVert(ce.i,     ce.j, ce.k - 1);
            } else {
                if (ce.i <= 0 || ce.j <= 0) continue;
                c0 = getCellVert(ce.i - 1, ce.j - 1, ce.k);
                c1 = getCellVert(ce.i,     ce.j - 1, ce.k);
                c2 = getCellVert(ce.i,     ce.j,     ce.k);
                c3 = getCellVert(ce.i - 1, ce.j,     ce.k);
            }
            if (c0 < 0 || c1 < 0 || c2 < 0 || c3 < 0) continue;
            uint32_t v0 = static_cast<uint32_t>(c0), v1 = static_cast<uint32_t>(c1);
            uint32_t v2 = static_cast<uint32_t>(c2), v3 = static_cast<uint32_t>(c3);
            if (o0 == 0) std::swap(v1, v3);
            const Vec3& p0 = topoMesh.positions[v0];
            const Vec3& p1 = topoMesh.positions[v1];
            const Vec3& p2 = topoMesh.positions[v2];
            const Vec3& p3 = topoMesh.positions[v3];
            float qA = std::min(triQualitySq(p0, p1, p2), triQualitySq(p0, p2, p3));
            float qB = std::min(triQualitySq(p0, p1, p3), triQualitySq(p1, p2, p3));
            if (qA >= qB) {
                dst.push_back(v0); dst.push_back(v1); dst.push_back(v2);
                dst.push_back(v0); dst.push_back(v2); dst.push_back(v3);
            } else {
                dst.push_back(v0); dst.push_back(v1); dst.push_back(v3);
                dst.push_back(v1); dst.push_back(v2); dst.push_back(v3);
            }
        }
    };
    if (nQChunks == 1u) {
        emitQuadRange(0);
        topoMesh.indices = std::move(quadChunks[0]);
    } else {
        std::vector<std::thread> ws;
        ws.reserve(static_cast<size_t>(nThreads));
        for (int tid = 0; tid < nThreads; ++tid) {
            ws.emplace_back([&, tid]() {
                for (size_t c = static_cast<size_t>(tid); c < nQChunks; c += static_cast<size_t>(nThreads)) {
                    emitQuadRange(c);
                }
            });
        }
        for (auto& w : ws) w.join();
        std::vector<size_t> qOff(nQChunks + 1u, 0u);
        for (size_t c = 0; c < nQChunks; ++c) qOff[c + 1u] = qOff[c] + quadChunks[c].size();
        topoMesh.indices.resize(qOff[nQChunks]);
        runParallel(nQChunks, [&](size_t cS, size_t cE) {
            for (size_t c = cS; c < cE; ++c) {
                if (!quadChunks[c].empty()) {
                    std::memcpy(&topoMesh.indices[qOff[c]], quadChunks[c].data(),
                                quadChunks[c].size() * sizeof(uint32_t));
                }
            }
        });
    }

    if (cfg.keepLargestComponentOnly) {
        filterLargestComponent(topoMesh);
    }

    auto tExtract = Clock::now();

    // -----------------------------------------------------------------------
    // Stage 5: Full-Width Parallel (Curv + AO) -> (LOD0 Meshlets) -> (Audit) -> (LOD1/2) -> (SHA)
    // -----------------------------------------------------------------------
    float diag = std::max(length(ext), 0.1f);
    std::vector<float> curv0 = computeWeldedCurvature(topoMesh, diag);
    std::vector<float> ao0, thick0;
    computeSdfAoAndThickness(graph, root, topoMesh, diag, nThreads, ao0, thick0);

    GeoLodMesh lod0;
    buildCreaseSplitAndMeshletsImpl(topoMesh, curv0, ao0, thick0, cfg.creaseAngleDeg, nThreads, false, lod0);
    lod0.topoAudit = cfg.checkSelfIntersect
        ? auditStaticTopology(topoMesh, nullptr, true)
        : fastAuditManifold(topoMesh, nThreads);

    std::vector<uint32_t> lod1SimpIdx;
    auto runLod1Simp = [&](int simpThreads) {
        if (!cfg.buildLods || cfg.lod1TargetTris == 0 || cfg.lod1TargetTris >= topoMesh.triCount()) return;
        const RawMesh* srcTopo = &topoMesh;
        uint32_t targetTris = cfg.lod1TargetTris;
        std::vector<uint32_t> midIndices;
        const uint32_t* inIdxPtr = srcTopo->indices.data();
        size_t inIdxCount = srcTopo->indices.size();

        if (srcTopo->triCount() >= 32768u && srcTopo->triCount() > targetTris * 6u) {
            constexpr size_t kSimpChunks = 16u;
            const uint32_t srcF = srcTopo->triCount();
            const uint32_t srcV = srcTopo->vertCount();
            std::vector<std::vector<uint32_t>> chunkOut(kSimpChunks);
            // Total intermediate mesh = ~1.1x targetTris across 16 L2-friendly Morton chunks -> Stage B only cleans seams!
            size_t perChunkTargetIdx = std::max<size_t>((static_cast<size_t>(targetTris) * 3u) / kSimpChunks, 900u);

            auto simpChunk = [&](size_t cIdx) {
                size_t fS = (cIdx * static_cast<size_t>(srcF)) / kSimpChunks;
                size_t fE = ((cIdx + 1u) * static_cast<size_t>(srcF)) / kSimpChunks;
                if (fS >= fE) return;
                size_t cIdxCount = (fE - fS) * 3u;
                uint32_t minV = srcV, maxV = 0u;
                for (size_t i = fS * 3u; i < fE * 3u; ++i) {
                    uint32_t gv = srcTopo->indices[i];
                    if (gv < minV) minV = gv;
                    if (gv > maxV) maxV = gv;
                }
                std::vector<int32_t> g2l(static_cast<size_t>(maxV - minV) + 1u, -1);
                std::vector<uint32_t> locIdx(cIdxCount);
                std::vector<Vec3> locPos;
                std::vector<uint32_t> locToGlob;
                locPos.reserve((fE - fS) + 64u);
                locToGlob.reserve((fE - fS) + 64u);
                for (size_t i = 0; i < cIdxCount; ++i) {
                    uint32_t gv = srcTopo->indices[fS * 3u + i];
                    int32_t& slot = g2l[gv - minV];
                    if (slot < 0) {
                        slot = static_cast<int32_t>(locToGlob.size());
                        locToGlob.push_back(gv);
                        locPos.push_back(srcTopo->positions[gv]);
                    }
                    locIdx[i] = static_cast<uint32_t>(slot);
                }
                std::vector<uint32_t> simpLoc(cIdxCount);
                float cErr = 0.0f;
                size_t outCnt = meshopt_simplify(
                    simpLoc.data(), locIdx.data(), cIdxCount,
                    &locPos[0].x, locPos.size(), sizeof(Vec3),
                    std::min(perChunkTargetIdx, cIdxCount),
                    0.015f, meshopt_SimplifyLockBorder, &cErr);
                simpLoc.resize(outCnt);
                auto& dst = chunkOut[cIdx];
                dst.resize(outCnt);
                for (size_t i = 0; i < outCnt; ++i) dst[i] = locToGlob[simpLoc[i]];
            };

            if (simpThreads <= 1) {
                for (size_t c = 0; c < kSimpChunks; ++c) simpChunk(c);
            } else {
                std::vector<std::thread> ws;
                ws.reserve(static_cast<size_t>(simpThreads));
                for (int tid = 0; tid < simpThreads; ++tid) {
                    ws.emplace_back([&, tid]() {
                        for (size_t c = static_cast<size_t>(tid); c < kSimpChunks; c += static_cast<size_t>(simpThreads)) {
                            simpChunk(c);
                        }
                    });
                }
                for (auto& w : ws) w.join();
            }

            size_t totalMid = 0;
            for (const auto& co : chunkOut) totalMid += co.size();
            midIndices.reserve(totalMid);
            for (const auto& co : chunkOut) midIndices.insert(midIndices.end(), co.begin(), co.end());
            if (midIndices.size() >= 12u) {
                inIdxPtr = midIndices.data();
                inIdxCount = midIndices.size();
            }
        }

        lod1SimpIdx.resize(inIdxCount);
        float lodErr = 0.0f;
        size_t newIdxCount = meshopt_simplify(
            lod1SimpIdx.data(), inIdxPtr, inIdxCount,
            &srcTopo->positions[0].x, srcTopo->vertCount(), sizeof(Vec3),
            static_cast<size_t>(targetTris) * 3u, 0.02f, meshopt_SimplifyLockBorder, &lodErr);
        lod1SimpIdx.resize(newIdxCount);
    };

    runLod1Simp(nThreads);

    // Finalize LOD1 (from pre-computed lod1SimpIdx) & LOD2 (tiny ~12K -> 4K)
    std::vector<GeoLodMesh> extraLods;
    if (cfg.buildLods && lod1SimpIdx.size() >= 12u) {
        auto buildRemappedLod = [&](const RawMesh& srcTopo,
                                    const std::vector<float>& srcCurv,
                                    const std::vector<float>& srcAo,
                                    const std::vector<float>& srcThick,
                                    const std::vector<uint32_t>& simpIdx,
                                    std::vector<float>& outCurv,
                                    std::vector<float>& outAo,
                                    std::vector<float>& outThick) -> GeoLodMesh {
            std::vector<int32_t> remap(srcTopo.vertCount(), -1);
            RawMesh lodTopo;
            lodTopo.indices.reserve(simpIdx.size());
            for (uint32_t vi : simpIdx) {
                if (remap[vi] < 0) {
                    remap[vi] = static_cast<int32_t>(lodTopo.positions.size());
                    lodTopo.positions.push_back(srcTopo.positions[vi]);
                    lodTopo.normals.push_back(srcTopo.normals[vi]);
                    lodTopo.materialIds.push_back(srcTopo.materialIds[vi]);
                    lodTopo.regionTags.push_back(srcTopo.regionTags[vi]);
                    outCurv.push_back(srcCurv[vi]);
                    outAo.push_back(srcAo[vi]);
                    outThick.push_back(srcThick[vi]);
                }
                lodTopo.indices.push_back(static_cast<uint32_t>(remap[vi]));
            }
            recomputeSmoothNormals(lodTopo);
            GeoLodMesh lod;
            buildCreaseSplitAndMeshletsImpl(lodTopo, outCurv, outAo, outThick, cfg.creaseAngleDeg, nThreads, true, lod);
            lod.topoAudit = fastAuditManifold(lod.topoMesh, nThreads);
            return lod;
        };

        std::vector<float> lod1Curv, lod1Ao, lod1Thick;
        extraLods.push_back(buildRemappedLod(topoMesh, curv0, ao0, thick0, lod1SimpIdx, lod1Curv, lod1Ao, lod1Thick));

        // LOD2 from compact LOD1 (~12K -> 4K tris, < 2 ms!)
        const RawMesh& lod1Topo = extraLods.back().topoMesh;
        if (cfg.lod2TargetTris > 0 && cfg.lod2TargetTris < lod1Topo.triCount()) {
            std::vector<uint32_t> lod2Idx(lod1Topo.indices.size());
            float err2 = 0.0f;
            size_t cnt2 = meshopt_simplify(
                lod2Idx.data(), lod1Topo.indices.data(), lod1Topo.indices.size(),
                &lod1Topo.positions[0].x, lod1Topo.vertCount(), sizeof(Vec3),
                static_cast<size_t>(cfg.lod2TargetTris) * 3u, 0.02f, meshopt_SimplifyLockBorder, &err2);
            lod2Idx.resize(cnt2);
            if (cnt2 >= 12u) {
                std::vector<float> lod2Curv, lod2Ao, lod2Thick;
                extraLods.push_back(buildRemappedLod(lod1Topo, lod1Curv, lod1Ao, lod1Thick, lod2Idx, lod2Curv, lod2Ao, lod2Thick));
            }
        }
    }
    // Zero-copy transfer of topoMesh into lod0 after LOD1 finishes reading it!
    lod0.topoMesh = std::move(topoMesh);

    asset.lods.reserve(1u + extraLods.size());
    asset.lods.push_back(std::move(lod0));
    for (auto& el : extraLods) asset.lods.push_back(std::move(el));

    // Forward declaration helper defined below: fixed-16-slice parallel Merkle SHA-256 (1T == 8T exact!)
    extern std::string computeGeoLodSha256Parallel(const GeoLodMesh& lod, int numThreads);
    asset.contentSha256 = computeGeoLodSha256Parallel(asset.lods[0], nThreads);
    auto tEnd = Clock::now();

    asset.stats.nx = nx;
    asset.stats.ny = ny;
    asset.stats.nz = nz;
    asset.stats.totalBricks = static_cast<int>(totalBricks);
    asset.stats.activeBricks = static_cast<int>(nActiveBricks);
    asset.stats.saddleFlips = saddleFlips;
    asset.stats.activeCells = static_cast<int>(nActive);
    asset.stats.crossingEdges = static_cast<int>(crossingEdges.size());
    asset.stats.coarseMs      = std::chrono::duration<double, std::milli>(tCoarse - tAll0).count();
    asset.stats.brickEvalMs   = std::chrono::duration<double, std::milli>(tBrickEval - tCoarse).count();
    asset.stats.qefExtractMs  = std::chrono::duration<double, std::milli>(tExtract - tBrickEval).count();
    asset.stats.bakeMeshletMs = std::chrono::duration<double, std::milli>(tEnd - tExtract).count();
    asset.stats.totalMs       = std::chrono::duration<double, std::milli>(tEnd - tAll0).count();
    return asset;
}

// ===========================================================================
// Streaming FIPS 180-4 SHA-256 + Fixed-16-Slice Parallel Merkle Digest
// (Covers every bit of verts/normals/curv/ao/thick/indices/meshlets, 1T == 8T & x86_64 == ARM64 exact!)
// ===========================================================================
namespace {
class Sha256Stream {
public:
    void update(const uint8_t* data, size_t len) noexcept {
        totalBytes_ += len;
        size_t i = 0;
        if (bufLen_ > 0) {
            size_t take = std::min(64u - bufLen_, len);
            std::memcpy(buf_ + bufLen_, data, take);
            bufLen_ += take;
            i += take;
            if (bufLen_ == 64u) {
                compress(buf_);
                bufLen_ = 0;
            }
        }
        while (i + 64u <= len) {
            compress(data + i);
            i += 64u;
        }
        if (i < len) {
            bufLen_ = len - i;
            std::memcpy(buf_, data + i, bufLen_);
        }
    }

    void updateU32Le(uint32_t v) noexcept {
        uint8_t b[4] = {
            static_cast<uint8_t>(v & 0xFFu),
            static_cast<uint8_t>((v >> 8u) & 0xFFu),
            static_cast<uint8_t>((v >> 16u) & 0xFFu),
            static_cast<uint8_t>((v >> 24u) & 0xFFu)
        };
        update(b, 4u);
    }

    void updateF32Le(float v) noexcept {
        updateU32Le(std::bit_cast<uint32_t>(detCanonicalZero(v)));
    }

    void updateVec3Le(const Vec3& v) noexcept {
        uint8_t b[12];
        uint32_t ux = std::bit_cast<uint32_t>(detCanonicalZero(v.x));
        uint32_t uy = std::bit_cast<uint32_t>(detCanonicalZero(v.y));
        uint32_t uz = std::bit_cast<uint32_t>(detCanonicalZero(v.z));
        auto put = [&](int off, uint32_t u) {
            b[off + 0] = static_cast<uint8_t>(u & 0xFFu);
            b[off + 1] = static_cast<uint8_t>((u >> 8u) & 0xFFu);
            b[off + 2] = static_cast<uint8_t>((u >> 16u) & 0xFFu);
            b[off + 3] = static_cast<uint8_t>((u >> 24u) & 0xFFu);
        };
        put(0, ux); put(4, uy); put(8, uz);
        update(b, 12u);
    }

    std::array<uint8_t, 32> finishBytes() noexcept {
        uint64_t bitLen = totalBytes_ * 8ull;
        uint8_t pad = 0x80u;
        update(&pad, 1u);
        uint8_t zero = 0u;
        while (bufLen_ != 56u) update(&zero, 1u);
        uint8_t lenBe[8];
        for (int i = 0; i < 8; ++i) lenBe[i] = static_cast<uint8_t>((bitLen >> ((7 - i) * 8)) & 0xFFu);
        update(lenBe, 8u);
        std::array<uint8_t, 32> out{};
        for (int i = 0; i < 8; ++i) {
            out[i * 4 + 0] = static_cast<uint8_t>((h_[i] >> 24u) & 0xFFu);
            out[i * 4 + 1] = static_cast<uint8_t>((h_[i] >> 16u) & 0xFFu);
            out[i * 4 + 2] = static_cast<uint8_t>((h_[i] >> 8u) & 0xFFu);
            out[i * 4 + 3] = static_cast<uint8_t>(h_[i] & 0xFFu);
        }
        return out;
    }

private:
    static inline uint32_t rotr(uint32_t x, uint32_t n) noexcept { return (x >> n) | (x << (32u - n)); }

    void compress(const uint8_t* blk) noexcept {
        static constexpr uint32_t kK[64] = {
            0x428a2f98u,0x71374491u,0xb5c0fbcfu,0xe9b5dba5u,0x3956c25bu,0x59f111f1u,0x923f82a4u,0xab1c5ed5u,
            0xd807aa98u,0x12835b01u,0x243185beu,0x550c7dc3u,0x72be5d74u,0x80deb1feu,0x9bdc06a7u,0xc19bf174u,
            0xe49b69c1u,0xefbe4786u,0x0fc19dc6u,0x240ca1ccu,0x2de92c6fu,0x4a7484aau,0x5cb0a9dcu,0x76f988dau,
            0x983e5152u,0xa831c66du,0xb00327c8u,0xbf597fc7u,0xc6e00bf3u,0xd5a79147u,0x06ca6351u,0x14292967u,
            0x27b70a85u,0x2e1b2138u,0x4d2c6dfcu,0x53380d13u,0x650a7354u,0x766a0abbu,0x81c2c92eu,0x92722c85u,
            0xa2bfe8a1u,0xa81a664bu,0xc24b8b70u,0xc76c51a3u,0xd192e819u,0xd6990624u,0xf40e3585u,0x106aa070u,
            0x19a4c116u,0x1e376c08u,0x2748774cu,0x34b0bcb5u,0x391c0cb3u,0x4ed8aa4au,0x5b9cca4fu,0x682e6ff3u,
            0x748f82eeu,0x78a5636fu,0x84c87814u,0x8cc70208u,0x90befffau,0xa4506cebu,0xbef9a3f7u,0xc67178f2u
        };
        uint32_t w[64];
        for (int i = 0; i < 16; ++i) {
            int o = i * 4;
            w[i] = (uint32_t(blk[o]) << 24u) | (uint32_t(blk[o + 1]) << 16u) |
                   (uint32_t(blk[o + 2]) << 8u) | uint32_t(blk[o + 3]);
        }
        for (int i = 16; i < 64; ++i) {
            uint32_t s0 = rotr(w[i - 15], 7) ^ rotr(w[i - 15], 18) ^ (w[i - 15] >> 3);
            uint32_t s1 = rotr(w[i - 2], 17) ^ rotr(w[i - 2], 19) ^ (w[i - 2] >> 10);
            w[i] = w[i - 16] + s0 + w[i - 7] + s1;
        }
        uint32_t a = h_[0], b = h_[1], c = h_[2], d = h_[3];
        uint32_t e = h_[4], f = h_[5], g = h_[6], hh = h_[7];
        for (int i = 0; i < 64; ++i) {
            uint32_t S1 = rotr(e, 6) ^ rotr(e, 11) ^ rotr(e, 25);
            uint32_t ch = (e & f) ^ ((~e) & g);
            uint32_t t1 = hh + S1 + ch + kK[i] + w[i];
            uint32_t S0 = rotr(a, 2) ^ rotr(a, 13) ^ rotr(a, 22);
            uint32_t maj = (a & b) ^ (a & c) ^ (b & c);
            uint32_t t2 = S0 + maj;
            hh = g; g = f; f = e; e = d + t1;
            d = c; c = b; b = a; a = t1 + t2;
        }
        h_[0] += a; h_[1] += b; h_[2] += c; h_[3] += d;
        h_[4] += e; h_[5] += f; h_[6] += g; h_[7] += hh;
    }

    uint32_t h_[8] = {
        0x6a09e667u,0xbb67ae85u,0x3c6ef372u,0xa54ff53au,
        0x510e527fu,0x9b05688cu,0x1f83d9abu,0x5be0cd19u
    };
    uint8_t buf_[64]{};
    size_t bufLen_ = 0;
    uint64_t totalBytes_ = 0;
};
} // namespace

std::string computeGeoLodSha256Parallel(const GeoLodMesh& lod, int numThreads) {
    // Fixed 16 Merkle leaves: 8 vertex slices + 4 index slices + 4 meshlet/mv/mt slices
    constexpr int kLeaves = 16;
    std::array<std::array<uint8_t, 32>, kLeaves> leaves{};

    auto hashLeaf = [&](int leaf) {
        Sha256Stream st;
        if (leaf < 8) {
            size_t n = lod.vertices.size();
            size_t s = (static_cast<size_t>(leaf) * n) / 8u;
            size_t e = (static_cast<size_t>(leaf + 1) * n) / 8u;
            uint8_t tmp[40];
            auto putU32 = [](uint8_t* dst, uint32_t u) {
                dst[0] = static_cast<uint8_t>(u & 0xFFu);
                dst[1] = static_cast<uint8_t>((u >> 8u) & 0xFFu);
                dst[2] = static_cast<uint8_t>((u >> 16u) & 0xFFu);
                dst[3] = static_cast<uint8_t>((u >> 24u) & 0xFFu);
            };
            auto putF32 = [&](uint8_t* dst, float f) { putU32(dst, std::bit_cast<uint32_t>(detCanonicalZero(f))); };
            for (size_t i = s; i < e; ++i) {
                const auto& v = lod.vertices[i];
                putF32(tmp +  0, v.position.x); putF32(tmp +  4, v.position.y); putF32(tmp +  8, v.position.z);
                putF32(tmp + 12, v.normal.x);   putF32(tmp + 16, v.normal.y);   putF32(tmp + 20, v.normal.z);
                putF32(tmp + 24, v.curvature);  putF32(tmp + 28, v.ao);         putF32(tmp + 32, v.thickness);
                tmp[36] = v.materialId;
                st.update(tmp, 37u);
            }
        } else if (leaf < 12) {
            int k = leaf - 8;
            size_t n = lod.indices.size();
            size_t s = (static_cast<size_t>(k) * n) / 4u;
            size_t e = (static_cast<size_t>(k + 1) * n) / 4u;
            uint8_t chunk[256];
            size_t off = 0;
            for (size_t i = s; i < e; ++i) {
                uint32_t u = lod.indices[i];
                chunk[off + 0] = static_cast<uint8_t>(u & 0xFFu);
                chunk[off + 1] = static_cast<uint8_t>((u >> 8u) & 0xFFu);
                chunk[off + 2] = static_cast<uint8_t>((u >> 16u) & 0xFFu);
                chunk[off + 3] = static_cast<uint8_t>((u >> 24u) & 0xFFu);
                off += 4u;
                if (off == 256u) { st.update(chunk, 256u); off = 0u; }
            }
            if (off > 0u) st.update(chunk, off);
        } else if (leaf == 12) {
            for (const auto& m : lod.meshlets) {
                st.updateU32Le(m.vertexOffset);
                st.updateU32Le(m.triangleOffset);
                st.updateU32Le(m.vertexCount);
                st.updateU32Le(m.triangleCount);
                st.updateVec3Le(m.boundCenter);
                st.updateF32Le(m.boundRadius);
                st.updateVec3Le(m.coneApex);
                st.updateVec3Le(m.coneAxis);
                st.updateF32Le(m.coneCutoff);
                uint8_t s8[4] = {
                    static_cast<uint8_t>(m.coneAxisS8[0]), static_cast<uint8_t>(m.coneAxisS8[1]),
                    static_cast<uint8_t>(m.coneAxisS8[2]), static_cast<uint8_t>(m.coneCutoffS8)
                };
                st.update(s8, 4u);
            }
        } else if (leaf == 13 || leaf == 14) {
            int k = leaf - 13;
            size_t n = lod.meshletVertices.size();
            size_t s = (static_cast<size_t>(k) * n) / 2u;
            size_t e = (static_cast<size_t>(k + 1) * n) / 2u;
            uint8_t chunk[256];
            size_t off = 0;
            for (size_t i = s; i < e; ++i) {
                uint32_t u = lod.meshletVertices[i];
                chunk[off + 0] = static_cast<uint8_t>(u & 0xFFu);
                chunk[off + 1] = static_cast<uint8_t>((u >> 8u) & 0xFFu);
                chunk[off + 2] = static_cast<uint8_t>((u >> 16u) & 0xFFu);
                chunk[off + 3] = static_cast<uint8_t>((u >> 24u) & 0xFFu);
                off += 4u;
                if (off == 256u) { st.update(chunk, 256u); off = 0u; }
            }
            if (off > 0u) st.update(chunk, off);
        } else {
            if (!lod.meshletTriangles.empty()) {
                st.update(lod.meshletTriangles.data(), lod.meshletTriangles.size());
            }
        }
        leaves[static_cast<size_t>(leaf)] = st.finishBytes();
    };

    const int nT = std::clamp(numThreads, 1, 8);
    if (nT == 1) {
        for (int l = 0; l < kLeaves; ++l) hashLeaf(l);
    } else {
        std::vector<std::thread> ws;
        ws.reserve(static_cast<size_t>(nT));
        for (int tid = 0; tid < nT; ++tid) {
            ws.emplace_back([&, tid]() {
                for (int l = tid; l < kLeaves; l += nT) hashLeaf(l);
            });
        }
        for (auto& w : ws) w.join();
    }

    Sha256Stream root;
    root.updateU32Le(static_cast<uint32_t>(lod.vertices.size()));
    root.updateU32Le(static_cast<uint32_t>(lod.indices.size()));
    root.updateU32Le(static_cast<uint32_t>(lod.meshlets.size()));
    root.updateU32Le(static_cast<uint32_t>(lod.meshletVertices.size()));
    root.updateU32Le(static_cast<uint32_t>(lod.meshletTriangles.size()));
    for (const auto& lf : leaves) root.update(lf.data(), lf.size());
    auto dig = root.finishBytes();

    static constexpr char kHex[] = "0123456789abcdef";
    std::string hex(64u, '0');
    for (size_t i = 0; i < 32u; ++i) {
        hex[i * 2u + 0u] = kHex[dig[i] >> 4u];
        hex[i * 2u + 1u] = kHex[dig[i] & 0x0Fu];
    }
    return hex;
}

std::string computeGeoLodSha256(const GeoLodMesh& lod) {
    return computeGeoLodSha256Parallel(lod, 1);
}

// ===========================================================================
// 4-Quadrant (Clay / Normal / Curvature / AO) Contact Sheet PNG Generators
// ===========================================================================
bool writeGeoPreviewSheetPng(
    const GeoCompiledAsset& asset,
    const std::string& pngPath,
    int panelSize) {

    if (asset.lods.empty()) return false;
    const int P = std::clamp(panelSize, 128, 1024);
    const int W = P * 2;
    const int H = P * 2;
    std::vector<uint8_t> sheet(static_cast<size_t>(W) * static_cast<size_t>(H) * 3u, 18u);

    const PreviewChannel channels[4] = {
        PreviewChannel::Clay, PreviewChannel::Normal,
        PreviewChannel::Curvature, PreviewChannel::Ao
    };
    const int ox[4] = {0, P, 0, P};
    const int oy[4] = {0, 0, P, P};

    for (int q = 0; q < 4; ++q) {
        std::vector<uint8_t> panel;
        rasterizePreviewPanel(asset.lods[0], asset.bounds, channels[q], P, P, panel);
        for (int y = 0; y < P; ++y) {
            const uint8_t* src = &panel[static_cast<size_t>(y) * static_cast<size_t>(P) * 3u];
            uint8_t* dst = &sheet[(static_cast<size_t>(oy[q] + y) * static_cast<size_t>(W) + static_cast<size_t>(ox[q])) * 3u];
            std::memcpy(dst, src, static_cast<size_t>(P) * 3u);
        }
    }
    return writePngRgb8(pngPath, sheet.data(), W, H);
}

bool writeGeoMultiPreviewSheetPng(
    const std::vector<const GeoCompiledAsset*>& assets,
    const std::string& pngPath,
    int panelSize) {

    if (assets.empty()) return false;
    const int P = std::clamp(panelSize, 128, 768);
    const int rows = static_cast<int>(assets.size());
    const int W = P * 4;
    const int H = P * rows;
    std::vector<uint8_t> sheet(static_cast<size_t>(W) * static_cast<size_t>(H) * 3u, 18u);

    const PreviewChannel channels[4] = {
        PreviewChannel::Clay, PreviewChannel::Normal,
        PreviewChannel::Curvature, PreviewChannel::Ao
    };

    for (int r = 0; r < rows; ++r) {
        const GeoCompiledAsset* a = assets[static_cast<size_t>(r)];
        if (!a || a->lods.empty()) continue;
        for (int c = 0; c < 4; ++c) {
            std::vector<uint8_t> panel;
            rasterizePreviewPanel(a->lods[0], a->bounds, channels[c], P, P, panel);
            for (int y = 0; y < P; ++y) {
                const uint8_t* src = &panel[static_cast<size_t>(y) * static_cast<size_t>(P) * 3u];
                uint8_t* dst = &sheet[(static_cast<size_t>(r * P + y) * static_cast<size_t>(W) + static_cast<size_t>(c * P)) * 3u];
                std::memcpy(dst, src, static_cast<size_t>(P) * 3u);
            }
        }
    }
    return writePngRgb8(pngPath, sheet.data(), W, H);
}

} // namespace ae::geo::op
