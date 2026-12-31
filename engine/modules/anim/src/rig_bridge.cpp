// engine/modules/anim/src/rig_bridge.cpp — Pure Stateless Lossless Animation Algebra Bridge
// Zero globals, zero TLS, zero hidden caches, zero heap allocations on hot paths, zero libm calls.

#include "ae/anim/rig_bridge.hpp"

#include <algorithm>
#include <cstddef>
#include <cstring>
#include <limits>

namespace ae::anim {

namespace {

inline float detRsqrt(float x) noexcept {
    if (!isFiniteF32(x) || x <= 0.0f) return 0.0f;
    const float s = detSqrt(x);
    return (s > 0.0f) ? (1.0f / s) : 0.0f;
}

inline Quat normalizeQuatDet(const Quat& q) noexcept {
    const float l2 = (((q.x * q.x) + (q.y * q.y)) + (q.z * q.z)) + (q.w * q.w);
    if (!isFiniteF32(l2) || !(l2 > 1e-12f)) return Quat::identity();
    const float inv = detRsqrt(l2);
    return {
        detCanonicalZero(q.x * inv),
        detCanonicalZero(q.y * inv),
        detCanonicalZero(q.z * inv),
        detCanonicalZero(q.w * inv)
    };
}

inline Quat mulQuatDet(const Quat& a, const Quat& b) noexcept {
    return {
        detCanonicalZero((((a.w * b.x) + (a.x * b.w)) + (a.y * b.z)) - (a.z * b.y)),
        detCanonicalZero((((a.w * b.y) - (a.x * b.z)) + (a.y * b.w)) + (a.z * b.x)),
        detCanonicalZero((((a.w * b.z) + (a.x * b.y)) - (a.y * b.x)) + (a.z * b.w)),
        detCanonicalZero((((a.w * b.w) - (a.x * b.x)) - (a.y * b.y)) - (a.z * b.z))
    };
}

inline Vec3 rotateVecDet(const Quat& q, const Vec3& v) noexcept {
    const Vec3 u{q.x, q.y, q.z};
    const Vec3 t = cross(u, v) * 2.0f;
    const Vec3 r = (v + (t * q.w)) + cross(u, t);
    return {detCanonicalZero(r.x), detCanonicalZero(r.y), detCanonicalZero(r.z)};
}

inline float dotDqReal(const AeRigDualQuatV1& a, const AeRigDualQuatV1& b) noexcept {
    return (((a.real[0] * b.real[0]) + (a.real[1] * b.real[1])) +
            (a.real[2] * b.real[2])) + (a.real[3] * b.real[3]);
}

inline void negateDq(AeRigDualQuatV1& dq) noexcept {
    for (int k = 0; k < 4; ++k) {
        dq.real[k] = detCanonicalZero(-dq.real[k]);
        dq.dual[k] = detCanonicalZero(-dq.dual[k]);
    }
}

inline AeRigDualQuatV1 makeDualQuatV1(const Quat& rIn, const Vec3& t) noexcept {
    const Quat r = normalizeQuatDet(rIn);
    const float dx = 0.5f * ((( t.x * r.w) + (t.y * r.z)) - (t.z * r.y));
    const float dy = 0.5f * (((-t.x * r.z) + (t.y * r.w)) + (t.z * r.x));
    const float dz = 0.5f * ((( t.x * r.y) - (t.y * r.x)) + (t.z * r.w));
    const float dw = 0.5f * (((-t.x * r.x) - (t.y * r.y)) - (t.z * r.z));
    AeRigDualQuatV1 dq{};
    dq.real[0] = detCanonicalZero(r.x);
    dq.real[1] = detCanonicalZero(r.y);
    dq.real[2] = detCanonicalZero(r.z);
    dq.real[3] = detCanonicalZero(r.w);
    dq.dual[0] = detCanonicalZero(dx);
    dq.dual[1] = detCanonicalZero(dy);
    dq.dual[2] = detCanonicalZero(dz);
    dq.dual[3] = detCanonicalZero(dw);
    return dq;
}

inline Vec3 extractDualQuatTrans(const AeRigDualQuatV1& dq, Quat& outUnitReal) noexcept {
    const Quat qr = normalizeQuatDet({dq.real[0], dq.real[1], dq.real[2], dq.real[3]});
    outUnitReal = qr;
    const Quat qd{2.0f * dq.dual[0], 2.0f * dq.dual[1], 2.0f * dq.dual[2], 2.0f * dq.dual[3]};
    const Quat tq = mulQuatDet(qd, qr.conjugate());
    return {detCanonicalZero(tq.x), detCanonicalZero(tq.y), detCanonicalZero(tq.z)};
}

inline ae::geo::Mat4 mat4FromTrsDet(const Vec3& t, const Quat& rIn, const Vec3& s) noexcept {
    const Quat r = normalizeQuatDet(rIn);
    const float xx = r.x * r.x;
    const float yy = r.y * r.y;
    const float zz = r.z * r.z;
    const float xy = r.x * r.y;
    const float xz = r.x * r.z;
    const float yz = r.y * r.z;
    const float wx = r.w * r.x;
    const float wy = r.w * r.y;
    const float wz = r.w * r.z;

    ae::geo::Mat4 out{};
    out.m[0]  = detCanonicalZero((1.0f - (2.0f * (yy + zz))) * s.x);
    out.m[1]  = detCanonicalZero((2.0f * (xy + wz)) * s.x);
    out.m[2]  = detCanonicalZero((2.0f * (xz - wy)) * s.x);
    out.m[3]  = 0.0f;

    out.m[4]  = detCanonicalZero((2.0f * (xy - wz)) * s.y);
    out.m[5]  = detCanonicalZero((1.0f - (2.0f * (xx + zz))) * s.y);
    out.m[6]  = detCanonicalZero((2.0f * (yz + wx)) * s.y);
    out.m[7]  = 0.0f;

    out.m[8]  = detCanonicalZero((2.0f * (xz + wy)) * s.z);
    out.m[9]  = detCanonicalZero((2.0f * (yz - wx)) * s.z);
    out.m[10] = detCanonicalZero((1.0f - (2.0f * (xx + yy))) * s.z);
    out.m[11] = 0.0f;

    out.m[12] = detCanonicalZero(t.x);
    out.m[13] = detCanonicalZero(t.y);
    out.m[14] = detCanonicalZero(t.z);
    out.m[15] = 1.0f;
    return out;
}

inline ae::geo::Mat4 mat4MulDet(const ae::geo::Mat4& a, const ae::geo::Mat4& b) noexcept {
    ae::geo::Mat4 out{};
    for (int col = 0; col < 4; ++col) {
        for (int row = 0; row < 4; ++row) {
            const float s0 = a.m[(0 * 4) + row] * b.m[(col * 4) + 0];
            const float s1 = a.m[(1 * 4) + row] * b.m[(col * 4) + 1];
            const float s2 = a.m[(2 * 4) + row] * b.m[(col * 4) + 2];
            const float s3 = a.m[(3 * 4) + row] * b.m[(col * 4) + 3];
            out.m[(col * 4) + row] = detCanonicalZero((s0 + s1) + (s2 + s3));
        }
    }
    return out;
}

inline bool invertAffineMat4Det(const ae::geo::Mat4& m, ae::geo::Mat4& outInv) noexcept {
    // General 3x3 cofactor inverse + affine translation inverse (zero libm, zero heap)
    const float a00 = m.m[0], a10 = m.m[1], a20 = m.m[2];
    const float a01 = m.m[4], a11 = m.m[5], a21 = m.m[6];
    const float a02 = m.m[8], a12 = m.m[9], a22 = m.m[10];

    const float c00 = (a11 * a22) - (a12 * a21);
    const float c01 = (a12 * a20) - (a10 * a22);
    const float c02 = (a10 * a21) - (a11 * a20);

    const float det = ((a00 * c00) + (a01 * c01)) + (a02 * c02);
    if (!isFiniteF32(det) || detAbs(det) < 1e-12f) return false;
    const float invDet = 1.0f / det;

    const float c10 = (a02 * a21) - (a01 * a22);
    const float c11 = (a00 * a22) - (a02 * a20);
    const float c12 = (a01 * a20) - (a00 * a21);

    const float c20 = (a01 * a12) - (a02 * a11);
    const float c21 = (a02 * a10) - (a00 * a12);
    const float c22 = (a00 * a11) - (a01 * a10);

    // Transpose of cofactor matrix * invDet (column-major storage)
    outInv = ae::geo::Mat4::identity();
    outInv.m[0]  = detCanonicalZero(c00 * invDet);
    outInv.m[1]  = detCanonicalZero(c01 * invDet);
    outInv.m[2]  = detCanonicalZero(c02 * invDet);
    outInv.m[3]  = 0.0f;

    outInv.m[4]  = detCanonicalZero(c10 * invDet);
    outInv.m[5]  = detCanonicalZero(c11 * invDet);
    outInv.m[6]  = detCanonicalZero(c12 * invDet);
    outInv.m[7]  = 0.0f;

    outInv.m[8]  = detCanonicalZero(c20 * invDet);
    outInv.m[9]  = detCanonicalZero(c21 * invDet);
    outInv.m[10] = detCanonicalZero(c22 * invDet);
    outInv.m[11] = 0.0f;

    const float tx = m.m[12], ty = m.m[13], tz = m.m[14];
    outInv.m[12] = detCanonicalZero(-(((outInv.m[0] * tx) + (outInv.m[4] * ty)) + (outInv.m[8]  * tz)));
    outInv.m[13] = detCanonicalZero(-(((outInv.m[1] * tx) + (outInv.m[5] * ty)) + (outInv.m[9]  * tz)));
    outInv.m[14] = detCanonicalZero(-(((outInv.m[2] * tx) + (outInv.m[6] * ty)) + (outInv.m[10] * tz)));
    outInv.m[15] = 1.0f;
    return true;
}

inline uint64_t hashNameFnv1a(const std::string& name) noexcept {
    constexpr uint64_t kFnvOffset = 14695981039346656037ULL;
    return fnv1aHashBytes(kFnvOffset, name.data(), name.size());
}

inline uint32_t meshMorphTargetCount(const ae::geo::ImportedMesh& mesh) noexcept {
    size_t cnt = mesh.defaultMorphWeights.size();
    for (const auto& p : mesh.primitives) {
        if (p.morphTargets.size() > cnt) cnt = p.morphTargets.size();
        if (p.defaultMorphWeights.size() > cnt) cnt = p.defaultMorphWeights.size();
    }
    return static_cast<uint32_t>(cnt);
}

inline bool buildKahnEvalOrder(uint32_t boneCount,
                               const std::array<int16_t, kRigBridgeMaxBones>& parent,
                               std::array<uint8_t, kRigBridgeMaxBones>& outOrder,
                               int32_t& outBadBone) noexcept {
    uint8_t indeg[kRigBridgeMaxBones]{};
    for (uint32_t i = 0u; i < boneCount; ++i) {
        const int16_t p = parent[i];
        if (p < -1 || p >= static_cast<int16_t>(boneCount) || p == static_cast<int16_t>(i)) {
            outBadBone = static_cast<int32_t>(i);
            return false;
        }
        if (p >= 0) indeg[i] = 1u;
    }

    uint8_t done[kRigBridgeMaxBones]{};
    uint32_t outIdx = 0u;
    for (uint32_t pass = 0u; pass < boneCount; ++pass) {
        bool picked = false;
        for (uint32_t i = 0u; i < boneCount; ++i) {
            if (!done[i] && indeg[i] == 0u) {
                done[i] = 1u;
                outOrder[outIdx++] = static_cast<uint8_t>(i);
                for (uint32_t c = 0u; c < boneCount; ++c) {
                    if (parent[c] == static_cast<int16_t>(i)) indeg[c] = 0u;
                }
                picked = true;
                break;
            }
        }
        if (!picked) break;
    }
    if (outIdx != boneCount) {
        for (uint32_t i = 0u; i < boneCount; ++i) {
            if (!done[i]) {
                outBadBone = static_cast<int32_t>(i);
                break;
            }
        }
        return false;
    }
    return true;
}

inline RigBridgeStatus validateBindMappingTopology(const RigBindMapping& mapping,
                                                   int32_t& outBadBone) noexcept {
    if (mapping.bone_count == 0u) return RigBridgeStatus::ErrInvalidBoneCount;
    if (mapping.bone_count > kRigBridgeMaxBones) return RigBridgeStatus::ErrRigLimitExceeded;

    uint8_t seen[kRigBridgeMaxBones]{};
    for (uint32_t i = 0u; i < mapping.bone_count; ++i) {
        const int16_t p = mapping.parent[i];
        if (p < -1 || p >= static_cast<int16_t>(mapping.bone_count) || p == static_cast<int16_t>(i)) {
            outBadBone = static_cast<int32_t>(i);
            return RigBridgeStatus::ErrInvalidParentIndex;
        }
    }
    for (uint32_t k = 0u; k < mapping.bone_count; ++k) {
        const uint32_t i = mapping.eval_order[k];
        if (i >= mapping.bone_count || seen[i] != 0u) {
            outBadBone = static_cast<int32_t>(k);
            return RigBridgeStatus::ErrCycleDetected;
        }
        const int16_t p = mapping.parent[i];
        if (p >= 0 && seen[static_cast<uint32_t>(p)] == 0u) {
            outBadBone = static_cast<int32_t>(i);
            return RigBridgeStatus::ErrCycleDetected;
        }
        seen[i] = 1u;
    }
    return RigBridgeStatus::Ok;
}

[[nodiscard]] inline RigBridgeStatus locateKeyframeIntervalDet(const std::vector<float>& times,
                                                               float timeSec,
                                                               size_t& outI0,
                                                               size_t& outI1,
                                                               float& outAlpha,
                                                               float& outDt) noexcept {
    const size_t nK = times.size();
    outI0    = 0u;
    outI1    = 0u;
    outAlpha = 0.0f;
    outDt    = 0.0f;

    if (nK == 0u) return RigBridgeStatus::ErrInvalidAsset;
    if (!isFiniteF32(timeSec)) return RigBridgeStatus::ErrNonFiniteInput;
    for (size_t k = 0u; k < nK; ++k) {
        if (!isFiniteF32(times[k])) return RigBridgeStatus::ErrNonFiniteInput;
        if (k > 0u && times[k] < times[k - 1u]) return RigBridgeStatus::ErrNonFiniteInput;
    }

    if (nK <= 1u || timeSec <= times.front()) {
        outI0 = outI1 = 0u;
    } else if (timeSec >= times.back()) {
        outI0 = outI1 = nK - 1u;
    } else {
        auto it = std::upper_bound(times.begin(), times.end(), timeSec);
        if (it == times.end()) return RigBridgeStatus::ErrNonFiniteInput;
        outI1 = static_cast<size_t>(std::distance(times.begin(), it));
        if (outI1 >= nK) return RigBridgeStatus::ErrNonFiniteInput;
        outI0 = (outI1 > 0u) ? (outI1 - 1u) : 0u;
        outDt = times[outI1] - times[outI0];
        if (!isFiniteF32(outDt)) return RigBridgeStatus::ErrNonFiniteInput;
        if (outDt > 1e-8f) {
            const float rawAlpha = (timeSec - times[outI0]) / outDt;
            if (!isFiniteF32(rawAlpha)) return RigBridgeStatus::ErrNonFiniteInput;
            outAlpha = clamp01(rawAlpha);
        }
    }
    return RigBridgeStatus::Ok;
}

[[nodiscard]] inline RigBridgeStatus evalTrsChannelDet(const ae::geo::ImportedAnimChannel& ch,
                                                       float timeSec,
                                                       Vec3& ioT,
                                                       Quat& ioR,
                                                       Vec3& ioS,
                                                       bool& outAnimated) noexcept {
    outAnimated = false;
    if (ch.times.empty() || ch.path == ae::geo::AnimPath::Weights) return RigBridgeStatus::Ok;
    const uint32_t C = ch.components;
    if (C == 0u || C > 4u) return RigBridgeStatus::ErrInvalidAsset;

    const size_t nK = ch.times.size();
    const size_t stride = (ch.interpolation == ae::geo::AnimInterpolation::CubicSpline) ? (3u * C) : C;
    if (stride == 0u || nK > (std::numeric_limits<size_t>::max() / stride) || ch.values.size() < nK * stride) {
        return RigBridgeStatus::ErrInvalidAsset;
    }

    size_t i0 = 0u, i1 = 0u;
    float alpha = 0.0f, dt = 0.0f;
    const RigBridgeStatus locSt = locateKeyframeIntervalDet(ch.times, timeSec, i0, i1, alpha, dt);
    if (locSt != RigBridgeStatus::Ok) return locSt;

    float res[4] = {0.0f, 0.0f, 0.0f, 1.0f};
    if (ch.interpolation == ae::geo::AnimInterpolation::Step || i0 == i1) {
        const size_t valOff = (ch.interpolation == ae::geo::AnimInterpolation::CubicSpline) ? C : 0u;
        const size_t base = i0 * stride + valOff;
        for (uint32_t k = 0u; k < C; ++k) {
            if (!isFiniteF32(ch.values[base + k])) return RigBridgeStatus::ErrNonFiniteInput;
            res[k] = ch.values[base + k];
        }
    } else if (ch.interpolation == ae::geo::AnimInterpolation::Linear) {
        const float* v0 = &ch.values[i0 * C];
        const float* v1 = &ch.values[i1 * C];
        for (uint32_t k = 0u; k < C; ++k) {
            if (!isFiniteF32(v0[k]) || !isFiniteF32(v1[k])) return RigBridgeStatus::ErrNonFiniteInput;
        }
        if (ch.path == ae::geo::AnimPath::Rotation && C == 4u) {
            const Quat q0{v0[0], v0[1], v0[2], v0[3]};
            Quat q1{v1[0], v1[1], v1[2], v1[3]};
            const float d = (((q0.x * q1.x) + (q0.y * q1.y)) + (q0.z * q1.z)) + (q0.w * q1.w);
            if (!isFiniteF32(d)) return RigBridgeStatus::ErrNonFiniteInput;
            if (d < 0.0f) q1 = {-q1.x, -q1.y, -q1.z, -q1.w};
            const float w0 = 1.0f - alpha;
            const Quat q = normalizeQuatDet({
                (q0.x * w0) + (q1.x * alpha),
                (q0.y * w0) + (q1.y * alpha),
                (q0.z * w0) + (q1.z * alpha),
                (q0.w * w0) + (q1.w * alpha)
            });
            res[0] = q.x; res[1] = q.y; res[2] = q.z; res[3] = q.w;
        } else {
            for (uint32_t k = 0u; k < C; ++k) {
                res[k] = v0[k] + ((v1[k] - v0[k]) * alpha);
                if (!isFiniteF32(res[k])) return RigBridgeStatus::ErrNonFiniteInput;
            }
        }
    } else {
        const float t   = alpha;
        const float t2  = t * t;
        const float t3  = t2 * t;
        const float h00 = ((2.0f * t3) - (3.0f * t2)) + 1.0f;
        const float h10 = ((t3 - (2.0f * t2)) + t) * dt;
        const float h01 = (-2.0f * t3) + (3.0f * t2);
        const float h11 = (t3 - t2) * dt;
        if (!isFiniteF32(h00) || !isFiniteF32(h10) || !isFiniteF32(h01) || !isFiniteF32(h11)) {
            return RigBridgeStatus::ErrNonFiniteInput;
        }

        const float* v0 = &ch.values[i0 * stride + C];
        const float* b0 = &ch.values[i0 * stride + (2u * C)];
        const float* a1 = &ch.values[i1 * stride];
        const float* v1 = &ch.values[i1 * stride + C];

        for (uint32_t k = 0u; k < C; ++k) {
            if (!isFiniteF32(v0[k]) || !isFiniteF32(b0[k]) ||
                !isFiniteF32(a1[k]) || !isFiniteF32(v1[k])) {
                return RigBridgeStatus::ErrNonFiniteInput;
            }
            const float p0 = (h00 * v0[k]) + (h10 * b0[k]);
            const float p1 = (h01 * v1[k]) + (h11 * a1[k]);
            res[k] = p0 + p1;
            if (!isFiniteF32(res[k])) return RigBridgeStatus::ErrNonFiniteInput;
        }
        if (ch.path == ae::geo::AnimPath::Rotation && C == 4u) {
            const Quat q = normalizeQuatDet({res[0], res[1], res[2], res[3]});
            res[0] = q.x; res[1] = q.y; res[2] = q.z; res[3] = q.w;
        }
    }

    for (uint32_t k = 0u; k < C; ++k) {
        if (!isFiniteF32(res[k])) return RigBridgeStatus::ErrNonFiniteInput;
    }

    if (ch.path == ae::geo::AnimPath::Translation && C >= 3u) {
        ioT = {detCanonicalZero(res[0]), detCanonicalZero(res[1]), detCanonicalZero(res[2])};
        outAnimated = true;
        return RigBridgeStatus::Ok;
    }
    if (ch.path == ae::geo::AnimPath::Rotation && C == 4u) {
        ioR = normalizeQuatDet({res[0], res[1], res[2], res[3]});
        outAnimated = true;
        return RigBridgeStatus::Ok;
    }
    if (ch.path == ae::geo::AnimPath::Scale && C >= 3u) {
        ioS = {detCanonicalZero(res[0]), detCanonicalZero(res[1]), detCanonicalZero(res[2])};
        outAnimated = true;
        return RigBridgeStatus::Ok;
    }
    return RigBridgeStatus::ErrInvalidAsset;
}

[[nodiscard]] inline RigBridgeStatus evalWeightsChannelDet(const ae::geo::ImportedAnimChannel& ch,
                                                           float timeSec,
                                                           RigMorphFrame64& ioMorphs) noexcept {
    if (ch.path != ae::geo::AnimPath::Weights || ch.times.empty()) return RigBridgeStatus::Ok;
    const uint32_t C = ch.components;
    if (C == 0u || C > kRigBridgeMaxMorphs) return RigBridgeStatus::ErrInvalidAsset;

    const size_t nK = ch.times.size();
    const size_t stride = (ch.interpolation == ae::geo::AnimInterpolation::CubicSpline) ? (3u * C) : C;
    if (stride == 0u || nK > (std::numeric_limits<size_t>::max() / stride) || ch.values.size() < nK * stride) {
        return RigBridgeStatus::ErrInvalidAsset;
    }

    size_t i0 = 0u, i1 = 0u;
    float alpha = 0.0f, dt = 0.0f;
    const RigBridgeStatus locSt = locateKeyframeIntervalDet(ch.times, timeSec, i0, i1, alpha, dt);
    if (locSt != RigBridgeStatus::Ok) return locSt;

    float staged[kRigBridgeMaxMorphs]{};
    if (ch.interpolation == ae::geo::AnimInterpolation::Step || i0 == i1) {
        const size_t valOff = (ch.interpolation == ae::geo::AnimInterpolation::CubicSpline) ? C : 0u;
        const size_t base = i0 * stride + valOff;
        for (uint32_t k = 0u; k < C; ++k) {
            if (!isFiniteF32(ch.values[base + k])) return RigBridgeStatus::ErrNonFiniteInput;
            staged[k] = detCanonicalZero(ch.values[base + k]);
        }
    } else if (ch.interpolation == ae::geo::AnimInterpolation::Linear) {
        const float* v0 = &ch.values[i0 * C];
        const float* v1 = &ch.values[i1 * C];
        for (uint32_t k = 0u; k < C; ++k) {
            if (!isFiniteF32(v0[k]) || !isFiniteF32(v1[k])) return RigBridgeStatus::ErrNonFiniteInput;
            const float outV = v0[k] + ((v1[k] - v0[k]) * alpha);
            if (!isFiniteF32(outV)) return RigBridgeStatus::ErrNonFiniteInput;
            staged[k] = detCanonicalZero(outV);
        }
    } else {
        const float t   = alpha;
        const float t2  = t * t;
        const float t3  = t2 * t;
        const float h00 = ((2.0f * t3) - (3.0f * t2)) + 1.0f;
        const float h10 = ((t3 - (2.0f * t2)) + t) * dt;
        const float h01 = (-2.0f * t3) + (3.0f * t2);
        const float h11 = (t3 - t2) * dt;
        if (!isFiniteF32(h00) || !isFiniteF32(h10) || !isFiniteF32(h01) || !isFiniteF32(h11)) {
            return RigBridgeStatus::ErrNonFiniteInput;
        }

        const float* v0 = &ch.values[i0 * stride + C];
        const float* b0 = &ch.values[i0 * stride + (2u * C)];
        const float* a1 = &ch.values[i1 * stride];
        const float* v1 = &ch.values[i1 * stride + C];

        for (uint32_t k = 0u; k < C; ++k) {
            if (!isFiniteF32(v0[k]) || !isFiniteF32(b0[k]) ||
                !isFiniteF32(a1[k]) || !isFiniteF32(v1[k])) {
                return RigBridgeStatus::ErrNonFiniteInput;
            }
            const float p0   = (h00 * v0[k]) + (h10 * b0[k]);
            const float p1   = (h01 * v1[k]) + (h11 * a1[k]);
            const float outV = p0 + p1;
            if (!isFiniteF32(outV)) return RigBridgeStatus::ErrNonFiniteInput;
            staged[k] = detCanonicalZero(outV);
        }
    }

    if (C > ioMorphs.count) ioMorphs.count = C;
    for (uint32_t k = 0u; k < C; ++k) {
        ioMorphs.weights[k] = staged[k];
    }
    return RigBridgeStatus::Ok;
}

[[nodiscard]] inline RigBridgeStatus evalNodeLocalMatAtTime(const ae::geo::ImportedGltfAsset& asset,
                                                            const ae::geo::ImportedAnimClip* clip,
                                                            int32_t nodeIndex,
                                                            float sampledT,
                                                            ae::geo::Mat4& outMat) noexcept {
    const auto& nd = asset.nodes[static_cast<size_t>(nodeIndex)];
    Vec3 t{nd.localTranslation.x, nd.localTranslation.y, nd.localTranslation.z};
    Quat r{nd.localRotation.x, nd.localRotation.y, nd.localRotation.z, nd.localRotation.w};
    Vec3 s{nd.localScale.x, nd.localScale.y, nd.localScale.z};
    bool anim = false;

    if (clip != nullptr) {
        for (const auto& ch : clip->channels) {
            if (ch.targetNode == nodeIndex && ch.path != ae::geo::AnimPath::Weights) {
                bool chAnim = false;
                const RigBridgeStatus st = evalTrsChannelDet(ch, sampledT, t, r, s, chAnim);
                if (st != RigBridgeStatus::Ok) return st;
                if (chAnim) anim = true;
            }
        }
    }
    if (anim) {
        outMat = mat4FromTrsDet(t, r, s);
        return RigBridgeStatus::Ok;
    }
    ae::geo::Mat4 lm = nd.localMatrix;
    for (int k = 0; k < 16; ++k) lm.m[k] = detCanonicalZero(lm.m[k]);
    outMat = lm;
    return RigBridgeStatus::Ok;
}

// Compute global transform of `nodeIndex` up to `stopBeforeNode` (-1 = full root-to-node chain with asset.unitScale).
[[nodiscard]] inline RigBridgeStatus evalNodeChainMatAtTime(const ae::geo::ImportedGltfAsset& asset,
                                                            const ae::geo::ImportedAnimClip* clip,
                                                            int32_t nodeIndex,
                                                            int32_t stopBeforeNode,
                                                            float sampledT,
                                                            ae::geo::Mat4& outMat) noexcept {
    constexpr uint32_t kMaxChainDepth = 64u;
    int32_t chain[kMaxChainDepth]{};
    uint32_t depth = 0u;
    int32_t cur = nodeIndex;
    const int32_t nNodes = static_cast<int32_t>(asset.nodes.size());

    while (cur >= 0 && cur < nNodes && cur != stopBeforeNode) {
        if (depth >= kMaxChainDepth) return RigBridgeStatus::ErrCycleDetected;
        chain[depth++] = cur;
        cur = asset.nodes[static_cast<size_t>(cur)].parentIndex;
    }
    if (stopBeforeNode >= 0 && cur != stopBeforeNode) return RigBridgeStatus::ErrCycleDetected;

    // Match importer contract (`gltf_importer.cpp:902-924, 1003-1004`): apply unitScale once at scene root
    // so skinMat = (S * G) * IBM and child joints inherit unitScale cleanly without double-scaling.
    ae::geo::Mat4 acc = ae::geo::Mat4::identity();
    if (stopBeforeNode < 0) {
        const float u = detCanonicalZero(asset.unitScale);
        acc = mat4FromTrsDet({0.0f, 0.0f, 0.0f}, Quat::identity(), {u, u, u});
    }
    for (uint32_t k = depth; k > 0u; --k) {
        ae::geo::Mat4 lm{};
        const RigBridgeStatus st = evalNodeLocalMatAtTime(asset, clip, chain[k - 1u], sampledT, lm);
        if (st != RigBridgeStatus::Ok) return st;
        acc = mat4MulDet(acc, lm);
    }
    outMat = acc;
    return RigBridgeStatus::Ok;
}

} // namespace

// =============================================================================
// 1. Matrix Decomposition & Bind Mapping Builders
// =============================================================================

RigMatrixDecomp decomposeRigMatrix4(
    const float mat4_col_major[16],
    float scale_rel_eps,
    float shear_eps) noexcept {

    RigMatrixDecomp out{};
    if (!mat4_col_major) {
        out.status = RigBridgeStatus::ErrNullArgument;
        return out;
    }
    for (int i = 0; i < 16; ++i) {
        if (!isFiniteF32(mat4_col_major[i])) {
            out.status = RigBridgeStatus::ErrNonFiniteInput;
            return out;
        }
    }

    out.translation = {
        detCanonicalZero(mat4_col_major[12]),
        detCanonicalZero(mat4_col_major[13]),
        detCanonicalZero(mat4_col_major[14])
    };

    const Vec3 c0{mat4_col_major[0], mat4_col_major[1], mat4_col_major[2]};
    const Vec3 c1{mat4_col_major[4], mat4_col_major[5], mat4_col_major[6]};
    const Vec3 c2{mat4_col_major[8], mat4_col_major[9], mat4_col_major[10]};

    const float sx = detSqrt(((c0.x * c0.x) + (c0.y * c0.y)) + (c0.z * c0.z));
    const float sy = detSqrt(((c1.x * c1.x) + (c1.y * c1.y)) + (c1.z * c1.z));
    const float sz = detSqrt(((c2.x * c2.x) + (c2.y * c2.y)) + (c2.z * c2.z));
    if (sx < 1e-7f || sy < 1e-7f || sz < 1e-7f) {
        out.status = RigBridgeStatus::ErrInvalidAsset;
        out.has_non_unit_scale = true;
        out.has_non_uniform_scale = true;
        out.uniform_scale = 0.0f;
        out.scale = {sx, sy, sz};
        return out;
    }

    const Vec3 u0 = c0 * (1.0f / sx);
    const Vec3 u1 = c1 * (1.0f / sy);
    const Vec3 u2 = c2 * (1.0f / sz);

    const float det = dot(cross(u0, u1), u2);
    if (det < 0.0f) {
        out.status = RigBridgeStatus::ErrNegativeDeterminant;
        out.scale = {sx, sy, -sz};
        out.has_non_unit_scale = true;
        out.has_non_uniform_scale = true;
        return out;
    }

    const float o01 = detAbs(dot(u0, u1));
    const float o02 = detAbs(dot(u0, u2));
    const float o12 = detAbs(dot(u1, u2));
    if (o01 > shear_eps || o02 > shear_eps || o12 > shear_eps) {
        out.status = RigBridgeStatus::ErrShearDetected;
        out.scale = {sx, sy, sz};
        out.has_non_unit_scale = true;
        out.has_non_uniform_scale = true;
        return out;
    }

    const float sAvg = ((sx + sy) + sz) * (1.0f / 3.0f);
    const float dx = detAbs(sx - sAvg);
    const float dy = detAbs(sy - sAvg);
    const float dz = detAbs(sz - sAvg);
    const float dMax = (dx > dy) ? ((dx > dz) ? dx : dz) : ((dy > dz) ? dy : dz);

    out.scale = {detCanonicalZero(sx), detCanonicalZero(sy), detCanonicalZero(sz)};
    out.uniform_scale = detCanonicalZero(sAvg);
    out.has_non_uniform_scale = (dMax > (scale_rel_eps * sAvg));
    out.has_non_unit_scale = out.has_non_uniform_scale || (detAbs(sAvg - 1.0f) > scale_rel_eps);

    // Exact Shepperd quaternion extraction from orthonormal columns (u0, u1, u2) — zero libm
    const float r00 = u0.x, r10 = u0.y, r20 = u0.z;
    const float r01 = u1.x, r11 = u1.y, r21 = u1.z;
    const float r02 = u2.x, r12 = u2.y, r22 = u2.z;
    const float tr = (r00 + r11) + r22;
    Quat q{};
    if (tr > 0.0f) {
        const float s = detSqrt(tr + 1.0f) * 2.0f;
        const float inv = 1.0f / s;
        q.w = 0.25f * s;
        q.x = (r21 - r12) * inv;
        q.y = (r02 - r20) * inv;
        q.z = (r10 - r01) * inv;
    } else if (r00 > r11 && r00 > r22) {
        const float s = detSqrt(clampf(((1.0f + r00) - r11) - r22, 1e-12f, 1e9f)) * 2.0f;
        const float inv = 1.0f / s;
        q.w = (r21 - r12) * inv;
        q.x = 0.25f * s;
        q.y = (r01 + r10) * inv;
        q.z = (r02 + r20) * inv;
    } else if (r11 > r22) {
        const float s = detSqrt(clampf(((1.0f + r11) - r00) - r22, 1e-12f, 1e9f)) * 2.0f;
        const float inv = 1.0f / s;
        q.w = (r02 - r20) * inv;
        q.x = (r01 + r10) * inv;
        q.y = 0.25f * s;
        q.z = (r12 + r21) * inv;
    } else {
        const float s = detSqrt(clampf(((1.0f + r22) - r00) - r11, 1e-12f, 1e9f)) * 2.0f;
        const float inv = 1.0f / s;
        q.w = (r10 - r01) * inv;
        q.x = (r02 + r20) * inv;
        q.y = (r12 + r21) * inv;
        q.z = 0.25f * s;
    }
    out.rotation = normalizeQuatDet(q);

    if (out.has_non_uniform_scale) {
        out.status = RigBridgeStatus::ErrNonUniformScale;
        return out;
    }
    out.status = RigBridgeStatus::Ok;
    return out;
}

RigBridgeDiagnostics buildRigBindMapping(
    const ae::geo::ImportedGltfAsset& asset,
    int32_t skin_index,
    NonUniformScalePolicy scale_policy,
    RigBindMapping& out_mapping,
    const SkeletonRig* target_skeleton) noexcept {

    RigBridgeDiagnostics diag{};
    if (!asset.ok || asset.nodes.empty() || skin_index < 0 ||
        static_cast<size_t>(skin_index) >= asset.skins.size()) {
        diag.status = RigBridgeStatus::ErrInvalidAsset;
        return diag;
    }
    if (!isFiniteF32(asset.unitScale) || !(asset.unitScale > 0.0f)) {
        diag.status = RigBridgeStatus::ErrNonFiniteInput;
        return diag;
    }

    const auto& skin = asset.skins[static_cast<size_t>(skin_index)];
    const size_t nJoints = skin.jointNodeIndices.size();
    if (nJoints == 0u) {
        diag.status = RigBridgeStatus::ErrInvalidBoneCount;
        return diag;
    }
    if (nJoints > kRigBridgeMaxBones) {
        diag.status         = RigBridgeStatus::ErrRigLimitExceeded;
        diag.required_count = static_cast<uint32_t>(nJoints);
        diag.limit_count    = kRigBridgeMaxBones;
        return diag;
    }

    // Fail-closed morph target cap audit across meshes & animation Weights channels
    for (const auto& mesh : asset.meshes) {
        const uint32_t mc = meshMorphTargetCount(mesh);
        if (mc > kRigBridgeMaxMorphs) {
            diag.status         = RigBridgeStatus::ErrRigLimitExceeded;
            diag.required_count = mc;
            diag.limit_count    = kRigBridgeMaxMorphs;
            return diag;
        }
    }
    for (const auto& clip : asset.animations) {
        for (const auto& ch : clip.channels) {
            if (ch.path == ae::geo::AnimPath::Weights && ch.components > kRigBridgeMaxMorphs) {
                diag.status         = RigBridgeStatus::ErrRigLimitExceeded;
                diag.required_count = ch.components;
                diag.limit_count    = kRigBridgeMaxMorphs;
                return diag;
            }
        }
    }

    RigBindMapping staged{};
    staged.bone_count = static_cast<uint32_t>(nJoints);
    staged.skin_index = skin_index;

    const int32_t nNodes = static_cast<int32_t>(asset.nodes.size());
    auto findJointBone = [&](int32_t nodeIdx) -> int16_t {
        for (uint32_t b = 0u; b < staged.bone_count; ++b) {
            if (skin.jointNodeIndices[b] == nodeIdx) return static_cast<int16_t>(b);
        }
        return -1;
    };

    for (uint32_t i = 0u; i < staged.bone_count; ++i) {
        const int32_t jNode = skin.jointNodeIndices[i];
        if (jNode < 0 || jNode >= nNodes) {
            diag.status         = RigBridgeStatus::ErrInvalidAsset;
            diag.offending_bone = static_cast<int32_t>(i);
            return diag;
        }
        staged.gltf_node_of_bone[i] = jNode;
        staged.joint_name_hash[i]   = hashNameFnv1a(asset.nodes[static_cast<size_t>(jNode)].name);

        if (target_skeleton != nullptr) {
            const int found = target_skeleton->findBone(asset.nodes[static_cast<size_t>(jNode)].name);
            staged.canonical_slot[i] = (found >= 0) ? static_cast<int16_t>(found) : static_cast<int16_t>(-1);
        } else {
            staged.canonical_slot[i] = static_cast<int16_t>(i);
        }

        // Find nearest ancestor node present in this skin (supports intermediate non-joint nodes)
        int16_t parentBone = -1;
        int32_t cur = asset.nodes[static_cast<size_t>(jNode)].parentIndex;
        uint32_t hops = 0u;
        while (cur >= 0 && cur < nNodes && hops < static_cast<uint32_t>(nNodes)) {
            const int16_t pb = findJointBone(cur);
            if (pb >= 0) {
                parentBone = pb;
                break;
            }
            cur = asset.nodes[static_cast<size_t>(cur)].parentIndex;
            ++hops;
        }
        staged.parent[i] = parentBone;
        staged.is_direct_child[i] = (parentBone >= 0 &&
            asset.nodes[static_cast<size_t>(jNode)].parentIndex ==
                skin.jointNodeIndices[static_cast<size_t>(parentBone)]) ? 1u : 0u;

        // Decompose full 4x4 inverse-bind matrix
        const ae::geo::Mat4 ibm = (i < skin.inverseBindMatrices.size())
            ? skin.inverseBindMatrices[i]
            : ae::geo::Mat4::identity();
        const RigMatrixDecomp id = decomposeRigMatrix4(ibm.m);
        if (id.status == RigBridgeStatus::ErrNonUniformScale) {
            staged.has_non_unit_scale    = true;
            staged.has_non_uniform_scale = true;
            diag.has_non_unit_scale      = true;
            diag.has_non_uniform_scale   = true;
            if (scale_policy == NonUniformScalePolicy::RejectStrict) {
                diag.status         = RigBridgeStatus::ErrNonUniformScale;
                diag.offending_bone = static_cast<int32_t>(i);
                return diag;
            }
        } else if (id.status != RigBridgeStatus::Ok) {
            diag.status                = id.status;
            diag.offending_bone        = static_cast<int32_t>(i);
            diag.has_non_unit_scale    = id.has_non_unit_scale;
            diag.has_non_uniform_scale = id.has_non_uniform_scale;
            return diag;
        }
        if (id.has_non_unit_scale) {
            staged.has_non_unit_scale = true;
            diag.has_non_unit_scale   = true;
        }
        staged.inv_bind[i].inv_bind_rot   = id.rotation;
        staged.inv_bind[i].inv_bind_pos   = id.translation;
        staged.inv_bind[i].inv_bind_scale = id.uniform_scale;
        staged.inv_bind_scale3[i]         = id.scale;

        // Extract canonical local bind transform in Pose64 space
        ae::geo::Mat4 localMat = ae::geo::Mat4::identity();
        if (parentBone < 0) {
            localMat = asset.nodes[static_cast<size_t>(jNode)].worldMatrix;
        } else if (staged.is_direct_child[i] != 0u) {
            localMat = asset.nodes[static_cast<size_t>(jNode)].localMatrix;
        } else {
            const int32_t pNode = skin.jointNodeIndices[static_cast<size_t>(parentBone)];
            ae::geo::Mat4 invParent{};
            if (!invertAffineMat4Det(asset.nodes[static_cast<size_t>(pNode)].worldMatrix, invParent)) {
                diag.status         = RigBridgeStatus::ErrNonUniformScale;
                diag.offending_bone = static_cast<int32_t>(i);
                return diag;
            }
            localMat = mat4MulDet(invParent, asset.nodes[static_cast<size_t>(jNode)].worldMatrix);
        }

        const RigMatrixDecomp ld = decomposeRigMatrix4(localMat.m);
        if (ld.status == RigBridgeStatus::ErrNonUniformScale) {
            staged.has_non_unit_scale    = true;
            staged.has_non_uniform_scale = true;
            diag.has_non_unit_scale      = true;
            diag.has_non_uniform_scale   = true;
            if (scale_policy == NonUniformScalePolicy::RejectStrict) {
                diag.status         = RigBridgeStatus::ErrNonUniformScale;
                diag.offending_bone = static_cast<int32_t>(i);
                return diag;
            }
        } else if (ld.status != RigBridgeStatus::Ok) {
            diag.status                = ld.status;
            diag.offending_bone        = static_cast<int32_t>(i);
            diag.has_non_unit_scale    = ld.has_non_unit_scale;
            diag.has_non_uniform_scale = ld.has_non_uniform_scale;
            return diag;
        }
        if (ld.has_non_unit_scale) {
            staged.has_non_unit_scale = true;
            diag.has_non_unit_scale   = true;
        }
        staged.bind_local[i] = {ld.translation, ld.rotation, ld.uniform_scale};
    }

    int32_t badBone = -1;
    if (!buildKahnEvalOrder(staged.bone_count, staged.parent, staged.eval_order, badBone)) {
        diag.status         = RigBridgeStatus::ErrCycleDetected;
        diag.offending_bone = badBone;
        return diag;
    }

    // Discover primary morph target node & default morph weights (prefer node referencing skin_index)
    auto nodeMorphInfo = [&](int32_t nodeIdx, uint32_t& outCount,
                             std::array<float, kRigBridgeMaxMorphs>& outDefaults) -> bool {
        outCount = 0u;
        outDefaults.fill(0.0f);
        const int mi = asset.nodes[static_cast<size_t>(nodeIdx)].meshIndex;
        if (mi >= 0 && static_cast<size_t>(mi) < asset.meshes.size()) {
            const auto& mesh = asset.meshes[static_cast<size_t>(mi)];
            outCount = meshMorphTargetCount(mesh);
            if (!mesh.defaultMorphWeights.empty()) {
                for (size_t m = 0u; m < mesh.defaultMorphWeights.size() && m < kRigBridgeMaxMorphs; ++m) {
                    outDefaults[m] = detCanonicalZero(mesh.defaultMorphWeights[m]);
                }
            } else {
                for (const auto& p : mesh.primitives) {
                    if (!p.defaultMorphWeights.empty()) {
                        for (size_t m = 0u; m < p.defaultMorphWeights.size() && m < kRigBridgeMaxMorphs; ++m) {
                            outDefaults[m] = detCanonicalZero(p.defaultMorphWeights[m]);
                        }
                        break;
                    }
                }
            }
        }
        for (const auto& clip : asset.animations) {
            for (const auto& ch : clip.channels) {
                if (ch.path == ae::geo::AnimPath::Weights && ch.targetNode == nodeIdx &&
                    ch.components > outCount) {
                    outCount = ch.components;
                }
            }
        }
        return outCount > 0u;
    };

    for (int32_t ni = 0; ni < nNodes; ++ni) {
        if (asset.nodes[static_cast<size_t>(ni)].skinIndex == skin_index) {
            uint32_t cnt = 0u;
            std::array<float, kRigBridgeMaxMorphs> defs{};
            if (nodeMorphInfo(ni, cnt, defs)) {
                staged.primary_morph_node    = ni;
                staged.morph_target_count    = cnt;
                staged.default_morph_weights = defs;
                break;
            }
        }
    }
    if (staged.primary_morph_node < 0) {
        for (int32_t ni = 0; ni < nNodes; ++ni) {
            uint32_t cnt = 0u;
            std::array<float, kRigBridgeMaxMorphs> defs{};
            if (nodeMorphInfo(ni, cnt, defs)) {
                staged.primary_morph_node    = ni;
                staged.morph_target_count    = cnt;
                staged.default_morph_weights = defs;
                break;
            }
        }
    }

    out_mapping = staged;
    diag.status = RigBridgeStatus::Ok;
    return diag;
}

RigBridgeDiagnostics buildRigBindMapping(
    uint32_t bone_count,
    const int16_t* parent_indices,
    const BoneTRS* bind_local_trs,
    const float* inverse_bind_mat4_col_major,
    NonUniformScalePolicy scale_policy,
    RigBindMapping& out_mapping) noexcept {

    RigBridgeDiagnostics diag{};
    if (bone_count == 0u) {
        diag.status = RigBridgeStatus::ErrInvalidBoneCount;
        return diag;
    }
    if (bone_count > kRigBridgeMaxBones) {
        diag.status         = RigBridgeStatus::ErrRigLimitExceeded;
        diag.required_count = bone_count;
        diag.limit_count    = kRigBridgeMaxBones;
        return diag;
    }
    if (!parent_indices || !bind_local_trs || !inverse_bind_mat4_col_major) {
        diag.status = RigBridgeStatus::ErrNullArgument;
        return diag;
    }

    RigBindMapping staged{};
    staged.bone_count = bone_count;

    for (uint32_t i = 0u; i < bone_count; ++i) {
        const int16_t p = parent_indices[i];
        if (p < -1 || p >= static_cast<int16_t>(bone_count) || p == static_cast<int16_t>(i)) {
            diag.status         = RigBridgeStatus::ErrInvalidParentIndex;
            diag.offending_bone = static_cast<int32_t>(i);
            return diag;
        }
        if (!isFiniteVec3(bind_local_trs[i].t) || !isFiniteQuat(bind_local_trs[i].r) ||
            !isFiniteF32(bind_local_trs[i].s) || !(bind_local_trs[i].s > 0.0f)) {
            diag.status         = RigBridgeStatus::ErrNonFiniteInput;
            diag.offending_bone = static_cast<int32_t>(i);
            return diag;
        }
        staged.parent[i] = p;
        staged.bind_local[i] = {
            {detCanonicalZero(bind_local_trs[i].t.x),
             detCanonicalZero(bind_local_trs[i].t.y),
             detCanonicalZero(bind_local_trs[i].t.z)},
            normalizeQuatDet(bind_local_trs[i].r),
            detCanonicalZero(bind_local_trs[i].s)
        };
        if (detAbs(staged.bind_local[i].s - 1.0f) > 1e-3f) {
            staged.has_non_unit_scale = true;
            diag.has_non_unit_scale   = true;
        }

        const RigMatrixDecomp id = decomposeRigMatrix4(inverse_bind_mat4_col_major + (static_cast<size_t>(i) * 16u));
        if (id.status == RigBridgeStatus::ErrNonUniformScale) {
            staged.has_non_unit_scale    = true;
            staged.has_non_uniform_scale = true;
            diag.has_non_unit_scale      = true;
            diag.has_non_uniform_scale   = true;
            if (scale_policy == NonUniformScalePolicy::RejectStrict) {
                diag.status         = RigBridgeStatus::ErrNonUniformScale;
                diag.offending_bone = static_cast<int32_t>(i);
                return diag;
            }
        } else if (id.status != RigBridgeStatus::Ok) {
            diag.status                = id.status;
            diag.offending_bone        = static_cast<int32_t>(i);
            diag.has_non_unit_scale    = id.has_non_unit_scale;
            diag.has_non_uniform_scale = id.has_non_uniform_scale;
            return diag;
        }
        if (id.has_non_unit_scale) {
            staged.has_non_unit_scale = true;
            diag.has_non_unit_scale   = true;
        }
        staged.inv_bind[i].inv_bind_rot   = id.rotation;
        staged.inv_bind[i].inv_bind_pos   = id.translation;
        staged.inv_bind[i].inv_bind_scale = id.uniform_scale;
        staged.inv_bind_scale3[i]         = id.scale;
    }

    int32_t badBone = -1;
    if (!buildKahnEvalOrder(bone_count, staged.parent, staged.eval_order, badBone)) {
        diag.status         = RigBridgeStatus::ErrCycleDetected;
        diag.offending_bone = badBone;
        return diag;
    }

    out_mapping = staged;
    diag.status = RigBridgeStatus::Ok;
    return diag;
}

void syncBindMappingToMotionTopology64(
    const RigBindMapping& src,
    ae::motion::RigTopology64& out_motion_topo) noexcept {

    out_motion_topo = ae::motion::RigTopology64{};
    if (src.bone_count == 0u || src.bone_count > kRigBridgeMaxBones) return;

    out_motion_topo.count = src.bone_count;
    for (uint32_t i = 0u; i < src.bone_count; ++i) {
        out_motion_topo.parent[i]       = src.parent[i];
        out_motion_topo.bindLocalPos[i] = src.bind_local[i].t;
    }
    out_motion_topo.finalizeHierarchy();
}

// =============================================================================
// 2. glTF Clip / Sample <-> Pose64 + RigMorphFrame64
// =============================================================================

RigBridgeDiagnostics gltfSampleToPose64(
    const RigBindMapping& mapping,
    const ae::geo::AnimSamplePose& sample,
    NonUniformScalePolicy scale_policy,
    ae::motion::Pose64& out_pose,
    RigMorphFrame64& out_morphs,
    std::array<Vec3, kRigBridgeMaxBones>* out_non_uniform_scales) noexcept {

    RigBridgeDiagnostics diag{};
    if (mapping.bone_count == 0u) {
        diag.status = RigBridgeStatus::ErrInvalidBoneCount;
        return diag;
    }
    if (mapping.bone_count > kRigBridgeMaxBones) {
        diag.status         = RigBridgeStatus::ErrRigLimitExceeded;
        diag.required_count = mapping.bone_count;
        diag.limit_count    = kRigBridgeMaxBones;
        return diag;
    }
    {
        int32_t badBone = -1;
        const RigBridgeStatus topoSt = validateBindMappingTopology(mapping, badBone);
        if (topoSt != RigBridgeStatus::Ok) {
            diag.status         = topoSt;
            diag.offending_bone = badBone;
            return diag;
        }
    }
    if (!sample.valid) {
        if (sample.error.code == ae::geo::GltfAnimErrorCode::RigLimitExceeded) {
            diag.status         = RigBridgeStatus::ErrRigLimitExceeded;
            diag.required_count = sample.error.required;
            diag.limit_count    = sample.error.limit;
        } else {
            diag.status = RigBridgeStatus::ErrInvalidAsset;
        }
        return diag;
    }
    if (sample.morphWeightCount > kRigBridgeMaxMorphs) {
        diag.status         = RigBridgeStatus::ErrRigLimitExceeded;
        diag.required_count = sample.morphWeightCount;
        diag.limit_count    = kRigBridgeMaxMorphs;
        return diag;
    }

    ae::motion::Pose64 stagedPose{};
    stagedPose.count = mapping.bone_count;
    std::array<Vec3, kRigBridgeMaxBones> stagedScales{};
    for (auto& s : stagedScales) s = {1.0f, 1.0f, 1.0f};

    for (uint32_t i = 0u; i < mapping.bone_count; ++i) {
        const int32_t jNode = mapping.gltf_node_of_bone[i];
        if (jNode < 0 || static_cast<size_t>(jNode) >= sample.nodeLocalMatrices.size() ||
            static_cast<size_t>(jNode) >= sample.nodeGlobalMatrices.size()) {
            diag.status         = RigBridgeStatus::ErrInvalidAsset;
            diag.offending_bone = static_cast<int32_t>(i);
            return diag;
        }

        ae::geo::Mat4 mat = ae::geo::Mat4::identity();
        const int16_t p = mapping.parent[i];
        if (p < 0) {
            mat = sample.nodeGlobalMatrices[static_cast<size_t>(jNode)];
        } else if (mapping.is_direct_child[i] != 0u) {
            mat = sample.nodeLocalMatrices[static_cast<size_t>(jNode)];
        } else {
            const int32_t pNode = mapping.gltf_node_of_bone[static_cast<size_t>(p)];
            if (pNode < 0 || static_cast<size_t>(pNode) >= sample.nodeGlobalMatrices.size()) {
                diag.status         = RigBridgeStatus::ErrInvalidAsset;
                diag.offending_bone = static_cast<int32_t>(i);
                return diag;
            }
            ae::geo::Mat4 invP{};
            if (!invertAffineMat4Det(sample.nodeGlobalMatrices[static_cast<size_t>(pNode)], invP)) {
                diag.status         = RigBridgeStatus::ErrNonUniformScale;
                diag.offending_bone = static_cast<int32_t>(i);
                return diag;
            }
            mat = mat4MulDet(invP, sample.nodeGlobalMatrices[static_cast<size_t>(jNode)]);
        }

        const RigMatrixDecomp d = decomposeRigMatrix4(mat.m);
        if (d.status == RigBridgeStatus::ErrNonUniformScale) {
            diag.has_non_unit_scale    = true;
            diag.has_non_uniform_scale = true;
            if (scale_policy == NonUniformScalePolicy::RejectStrict) {
                diag.status         = RigBridgeStatus::ErrNonUniformScale;
                diag.offending_bone = static_cast<int32_t>(i);
                return diag;
            }
        } else if (d.status != RigBridgeStatus::Ok) {
            diag.status                = d.status;
            diag.offending_bone        = static_cast<int32_t>(i);
            diag.has_non_unit_scale    = d.has_non_unit_scale;
            diag.has_non_uniform_scale = d.has_non_uniform_scale;
            return diag;
        }
        if (d.has_non_unit_scale) diag.has_non_unit_scale = true;

        stagedPose.local[i] = {d.translation, d.rotation, d.uniform_scale};
        stagedScales[i]     = d.scale;
    }

    RigMorphFrame64 stagedMorphs{};
    stagedMorphs.weights.fill(0.0f);
    if (mapping.primary_morph_node >= 0 &&
        static_cast<size_t>(mapping.primary_morph_node) < sample.nodeMorphWeights.size() &&
        !sample.nodeMorphWeights[static_cast<size_t>(mapping.primary_morph_node)].empty()) {
        const auto& mw = sample.nodeMorphWeights[static_cast<size_t>(mapping.primary_morph_node)];
        if (mw.size() > kRigBridgeMaxMorphs) {
            diag.status         = RigBridgeStatus::ErrRigLimitExceeded;
            diag.required_count = static_cast<uint32_t>(mw.size());
            diag.limit_count    = kRigBridgeMaxMorphs;
            return diag;
        }
        stagedMorphs.count = static_cast<uint32_t>(mw.size());
        for (uint32_t m = 0u; m < stagedMorphs.count; ++m) {
            if (!isFiniteF32(mw[m])) {
                diag.status = RigBridgeStatus::ErrNonFiniteInput;
                return diag;
            }
            stagedMorphs.weights[m] = detCanonicalZero(mw[m]);
        }
    } else if (sample.morphWeightCount > 0u) {
        stagedMorphs.count = sample.morphWeightCount;
        for (uint32_t m = 0u; m < stagedMorphs.count; ++m) {
            if (!isFiniteF32(sample.morphWeights[m])) {
                diag.status = RigBridgeStatus::ErrNonFiniteInput;
                return diag;
            }
            stagedMorphs.weights[m] = detCanonicalZero(sample.morphWeights[m]);
        }
    } else if (mapping.morph_target_count > 0u) {
        stagedMorphs.count   = mapping.morph_target_count;
        stagedMorphs.weights = mapping.default_morph_weights;
    }

    out_pose   = stagedPose;
    out_morphs = stagedMorphs;
    if (out_non_uniform_scales) *out_non_uniform_scales = stagedScales;
    diag.status = RigBridgeStatus::Ok;
    return diag;
}

RigBridgeDiagnostics sampleGltfClipFixedPhaseToPose64(
    const ae::geo::ImportedGltfAsset& asset,
    const RigBindMapping& mapping,
    int32_t clip_index,
    uint32_t phase_q32,
    bool loop,
    NonUniformScalePolicy scale_policy,
    ae::motion::Pose64& out_pose,
    RigMorphFrame64& out_morphs,
    std::array<Vec3, kRigBridgeMaxBones>* out_non_uniform_scales) noexcept {

    RigBridgeDiagnostics diag{};
    if (!asset.ok || asset.nodes.empty()) {
        diag.status = RigBridgeStatus::ErrInvalidAsset;
        return diag;
    }
    if (!isFiniteF32(asset.unitScale) || !(asset.unitScale > 0.0f)) {
        diag.status = RigBridgeStatus::ErrNonFiniteInput;
        return diag;
    }
    if (mapping.bone_count == 0u) {
        diag.status = RigBridgeStatus::ErrInvalidBoneCount;
        return diag;
    }
    if (mapping.bone_count > kRigBridgeMaxBones) {
        diag.status         = RigBridgeStatus::ErrRigLimitExceeded;
        diag.required_count = mapping.bone_count;
        diag.limit_count    = kRigBridgeMaxBones;
        return diag;
    }
    if (mapping.morph_target_count > kRigBridgeMaxMorphs) {
        diag.status         = RigBridgeStatus::ErrRigLimitExceeded;
        diag.required_count = mapping.morph_target_count;
        diag.limit_count    = kRigBridgeMaxMorphs;
        return diag;
    }
    {
        int32_t badBone = -1;
        const RigBridgeStatus topoSt = validateBindMappingTopology(mapping, badBone);
        if (topoSt != RigBridgeStatus::Ok) {
            diag.status         = topoSt;
            diag.offending_bone = badBone;
            return diag;
        }
    }
    if (clip_index < -1 || (clip_index >= 0 && static_cast<size_t>(clip_index) >= asset.animations.size())) {
        diag.status = RigBridgeStatus::ErrClipOutOfRange;
        return diag;
    }

    const ae::geo::ImportedAnimClip* clip = (clip_index >= 0)
        ? &asset.animations[static_cast<size_t>(clip_index)]
        : nullptr;
    if (clip != nullptr && !isFiniteF32(clip->durationSec)) {
        diag.status = RigBridgeStatus::ErrNonFiniteInput;
        return diag;
    }

    float sampledT = 0.0f;
    if (clip != nullptr && clip->durationSec > 0.0f) {
        const double phi  = static_cast<double>(phase_q32) / static_cast<double>(kRigBridgePhaseQ32Max);
        const float  rawT = static_cast<float>(phi * static_cast<double>(clip->durationSec));
        sampledT = ae::geo::GltfAnimPlayer::wrapTimeDeterministic(rawT, clip->durationSec, loop);
    }

    ae::motion::Pose64 stagedPose{};
    stagedPose.count = mapping.bone_count;
    std::array<Vec3, kRigBridgeMaxBones> stagedScales{};
    for (auto& s : stagedScales) s = {1.0f, 1.0f, 1.0f};

    const int32_t nNodes = static_cast<int32_t>(asset.nodes.size());
    for (uint32_t i = 0u; i < mapping.bone_count; ++i) {
        const int32_t jNode = mapping.gltf_node_of_bone[i];
        if (jNode < 0 || jNode >= nNodes) {
            diag.status         = RigBridgeStatus::ErrInvalidAsset;
            diag.offending_bone = static_cast<int32_t>(i);
            return diag;
        }

        ae::geo::Mat4 mat = ae::geo::Mat4::identity();
        const int16_t p = mapping.parent[i];
        if (p < 0) {
            const RigBridgeStatus cst = evalNodeChainMatAtTime(asset, clip, jNode, -1, sampledT, mat);
            if (cst != RigBridgeStatus::Ok) {
                diag.status         = cst;
                diag.offending_bone = static_cast<int32_t>(i);
                return diag;
            }
        } else if (mapping.is_direct_child[i] != 0u) {
            const RigBridgeStatus lst = evalNodeLocalMatAtTime(asset, clip, jNode, sampledT, mat);
            if (lst != RigBridgeStatus::Ok) {
                diag.status         = lst;
                diag.offending_bone = static_cast<int32_t>(i);
                return diag;
            }
        } else {
            const int32_t pNode = mapping.gltf_node_of_bone[static_cast<size_t>(p)];
            if (pNode < 0 || pNode >= nNodes) {
                diag.status         = RigBridgeStatus::ErrInvalidAsset;
                diag.offending_bone = static_cast<int32_t>(i);
                return diag;
            }
            const RigBridgeStatus cst = evalNodeChainMatAtTime(asset, clip, jNode, pNode, sampledT, mat);
            if (cst != RigBridgeStatus::Ok) {
                diag.status         = cst;
                diag.offending_bone = static_cast<int32_t>(i);
                return diag;
            }
        }

        const RigMatrixDecomp d = decomposeRigMatrix4(mat.m);
        if (d.status == RigBridgeStatus::ErrNonUniformScale) {
            diag.has_non_unit_scale    = true;
            diag.has_non_uniform_scale = true;
            if (scale_policy == NonUniformScalePolicy::RejectStrict) {
                diag.status         = RigBridgeStatus::ErrNonUniformScale;
                diag.offending_bone = static_cast<int32_t>(i);
                return diag;
            }
        } else if (d.status != RigBridgeStatus::Ok) {
            diag.status                = d.status;
            diag.offending_bone        = static_cast<int32_t>(i);
            diag.has_non_unit_scale    = d.has_non_unit_scale;
            diag.has_non_uniform_scale = d.has_non_uniform_scale;
            return diag;
        }
        if (d.has_non_unit_scale) diag.has_non_unit_scale = true;

        stagedPose.local[i] = {d.translation, d.rotation, d.uniform_scale};
        stagedScales[i]     = d.scale;
    }

    RigMorphFrame64 stagedMorphs{};
    stagedMorphs.count   = mapping.morph_target_count;
    stagedMorphs.weights = mapping.default_morph_weights;

    if (clip != nullptr) {
        for (const auto& ch : clip->channels) {
            if (ch.path != ae::geo::AnimPath::Weights) continue;
            if (ch.components > kRigBridgeMaxMorphs) {
                diag.status         = RigBridgeStatus::ErrRigLimitExceeded;
                diag.required_count = ch.components;
                diag.limit_count    = kRigBridgeMaxMorphs;
                return diag;
            }
            if (mapping.primary_morph_node < 0 || ch.targetNode == mapping.primary_morph_node) {
                const RigBridgeStatus wst = evalWeightsChannelDet(ch, sampledT, stagedMorphs);
                if (wst != RigBridgeStatus::Ok) {
                    diag.status = wst;
                    return diag;
                }
            }
        }
    }
    for (uint32_t m = 0u; m < stagedMorphs.count; ++m) {
        if (!isFiniteF32(stagedMorphs.weights[m])) {
            diag.status = RigBridgeStatus::ErrNonFiniteInput;
            return diag;
        }
    }

    out_pose   = stagedPose;
    out_morphs = stagedMorphs;
    if (out_non_uniform_scales) *out_non_uniform_scales = stagedScales;
    diag.status = RigBridgeStatus::Ok;
    return diag;
}

// =============================================================================
// 3. Pose64 <-> Skin-Space AeRigDualQuatV1 Palette + Hemisphere Alignment
// =============================================================================

RigBridgeDiagnostics alignDualQuatPaletteHemisphere(
    const RigBindMapping& mapping,
    const AeRigDualQuatV1* prev_palette_opt,
    AeRigDualQuatV1* io_palette) noexcept {

    RigBridgeDiagnostics diag{};
    if (!io_palette) {
        diag.status = RigBridgeStatus::ErrNullArgument;
        return diag;
    }
    if (mapping.bone_count == 0u) {
        diag.status = RigBridgeStatus::ErrInvalidBoneCount;
        return diag;
    }
    if (mapping.bone_count > kRigBridgeMaxBones) {
        diag.status         = RigBridgeStatus::ErrRigLimitExceeded;
        diag.required_count = mapping.bone_count;
        diag.limit_count    = kRigBridgeMaxBones;
        return diag;
    }
    {
        int32_t badBone = -1;
        const RigBridgeStatus topoSt = validateBindMappingTopology(mapping, badBone);
        if (topoSt != RigBridgeStatus::Ok) {
            diag.status         = topoSt;
            diag.offending_bone = badBone;
            return diag;
        }
    }

    // Traverse in topological parent-before-child order:
    //   - Root aligns temporally to prev_palette_opt[i] (or canonical positive-w hemisphere if null).
    //   - Child aligns to its parent so dot(q_parent, q_child) >= 0.0f unconditionally.
    for (uint32_t k = 0u; k < mapping.bone_count; ++k) {
        const uint32_t i = mapping.eval_order[k];
        const int16_t  p = mapping.parent[i];
        if (p < 0) {
            if (prev_palette_opt != nullptr) {
                if (dotDqReal(prev_palette_opt[i], io_palette[i]) < 0.0f) {
                    negateDq(io_palette[i]);
                    ++diag.antipodal_flips_corrected;
                }
            } else if (io_palette[i].real[3] < 0.0f) {
                negateDq(io_palette[i]);
                ++diag.antipodal_flips_corrected;
            }
        } else {
            const uint32_t pu = static_cast<uint32_t>(p);
            if (dotDqReal(io_palette[pu], io_palette[i]) < 0.0f) {
                negateDq(io_palette[i]);
                ++diag.antipodal_flips_corrected;
            }
        }
    }

    // Post-condition audit: verify 0 remaining parent-child antipodal inversions
    for (uint32_t i = 0u; i < mapping.bone_count; ++i) {
        const int16_t p = mapping.parent[i];
        if (p >= 0 && dotDqReal(io_palette[static_cast<uint32_t>(p)], io_palette[i]) < 0.0f) {
            ++diag.antipodal_flips_remaining;
        }
    }
    diag.status = RigBridgeStatus::Ok;
    return diag;
}

RigBridgeDiagnostics pose64ToDualQuatPalette(
    const RigBindMapping& mapping,
    const ae::motion::Pose64& local_pose,
    const AeRigDualQuatV1* prev_palette_opt,
    AeRigDualQuatV1* out_palette,
    ae::motion::WorldPose64* out_world_pose_opt,
    std::array<float, kRigBridgeMaxBones>* out_skin_scales_opt) noexcept {

    RigBridgeDiagnostics diag{};
    if (!out_palette) {
        diag.status = RigBridgeStatus::ErrNullArgument;
        return diag;
    }
    if (mapping.bone_count == 0u) {
        diag.status = RigBridgeStatus::ErrInvalidBoneCount;
        return diag;
    }
    if (mapping.bone_count > kRigBridgeMaxBones) {
        diag.status         = RigBridgeStatus::ErrRigLimitExceeded;
        diag.required_count = mapping.bone_count;
        diag.limit_count    = kRigBridgeMaxBones;
        return diag;
    }
    if (local_pose.count < mapping.bone_count) {
        diag.status = RigBridgeStatus::ErrInvalidBoneCount;
        return diag;
    }
    {
        int32_t badBone = -1;
        const RigBridgeStatus topoSt = validateBindMappingTopology(mapping, badBone);
        if (topoSt != RigBridgeStatus::Ok) {
            diag.status         = topoSt;
            diag.offending_bone = badBone;
            return diag;
        }
    }

    // Validate all local pose and inverse-bind inputs before writing anything (fail-closed)
    for (uint32_t i = 0u; i < mapping.bone_count; ++i) {
        if (!isFiniteVec3(local_pose.local[i].t) ||
            !isFiniteQuat(local_pose.local[i].r) ||
            !isFiniteF32(local_pose.local[i].s) ||
            !(local_pose.local[i].s > 0.0f) ||
            !isFiniteQuat(mapping.inv_bind[i].inv_bind_rot) ||
            !isFiniteVec3(mapping.inv_bind[i].inv_bind_pos) ||
            !isFiniteF32(mapping.inv_bind[i].inv_bind_scale) ||
            !(mapping.inv_bind[i].inv_bind_scale > 1e-7f)) {
            diag.status         = RigBridgeStatus::ErrNonFiniteInput;
            diag.offending_bone = static_cast<int32_t>(i);
            return diag;
        }
    }

    ae::motion::WorldPose64 wp{};
    wp.count = mapping.bone_count;
    std::array<AeRigDualQuatV1, kRigBridgeMaxBones> stagedPalette{};
    std::array<float, kRigBridgeMaxBones> stagedSkinScales{};
    stagedSkinScales.fill(1.0f);

    bool nonUnitSkinScale = false;

    for (uint32_t k = 0u; k < mapping.bone_count; ++k) {
        const uint32_t i = mapping.eval_order[k];
        const int16_t  p = mapping.parent[i];
        if (p < 0) {
            wp.pos[i]   = local_pose.local[i].t;
            wp.rot[i]   = normalizeQuatDet(local_pose.local[i].r);
            wp.scale[i] = local_pose.local[i].s;
        } else {
            const uint32_t pu = static_cast<uint32_t>(p);
            wp.scale[i] = wp.scale[pu] * local_pose.local[i].s;
            wp.rot[i]   = normalizeQuatDet(mulQuatDet(wp.rot[pu], local_pose.local[i].r));
            wp.pos[i]   = wp.pos[pu] + rotateVecDet(wp.rot[pu], local_pose.local[i].t * wp.scale[pu]);
        }

        // Full SE(3) x R_+ composition: G_i * IBM_i
        //   R_skin = norm(R_w * R_ib)
        //   t_skin = t_w + R_w.rotate(t_ib * s_w)
        //   s_skin = s_w * s_ib
        const Quat  rSkin = normalizeQuatDet(mulQuatDet(wp.rot[i], mapping.inv_bind[i].inv_bind_rot));
        const Vec3  tSkin = wp.pos[i] + rotateVecDet(wp.rot[i], mapping.inv_bind[i].inv_bind_pos * wp.scale[i]);
        const float sSkin = detCanonicalZero(wp.scale[i] * mapping.inv_bind[i].inv_bind_scale);

        stagedSkinScales[i] = sSkin;
        if (detAbs(sSkin - 1.0f) > 1e-3f) {
            nonUnitSkinScale = true;
        }
        stagedPalette[i] = makeDualQuatV1(rSkin, tSkin);
    }

    const RigBridgeDiagnostics alignDiag =
        alignDualQuatPaletteHemisphere(mapping, prev_palette_opt, stagedPalette.data());
    if (!alignDiag.ok()) return alignDiag;

    for (uint32_t i = 0u; i < mapping.bone_count; ++i) {
        out_palette[i] = stagedPalette[i];
    }
    if (out_world_pose_opt) {
        wp.hasNonUnitScale = nonUnitSkinScale;
        for (uint32_t i = 0u; i < mapping.bone_count; ++i) {
            wp.skinDQ[i].real = {
                stagedPalette[i].real[0], stagedPalette[i].real[1],
                stagedPalette[i].real[2], stagedPalette[i].real[3]
            };
            wp.skinDQ[i].dual = {
                stagedPalette[i].dual[0], stagedPalette[i].dual[1],
                stagedPalette[i].dual[2], stagedPalette[i].dual[3]
            };
        }
        *out_world_pose_opt = wp;
    }
    if (out_skin_scales_opt) {
        *out_skin_scales_opt = stagedSkinScales;
    }

    diag                           = alignDiag;
    diag.has_non_unit_scale        = nonUnitSkinScale;
    diag.has_non_uniform_scale     = mapping.has_non_uniform_scale;
    return diag;
}

RigBridgeDiagnostics dualQuatPaletteToPose64(
    const RigBindMapping& mapping,
    const AeRigDualQuatV1* skin_palette,
    ae::motion::Pose64& out_pose,
    const float* skin_scales_opt) noexcept {

    RigBridgeDiagnostics diag{};
    if (!skin_palette) {
        diag.status = RigBridgeStatus::ErrNullArgument;
        return diag;
    }
    if (mapping.bone_count == 0u) {
        diag.status = RigBridgeStatus::ErrInvalidBoneCount;
        return diag;
    }
    if (mapping.bone_count > kRigBridgeMaxBones) {
        diag.status         = RigBridgeStatus::ErrRigLimitExceeded;
        diag.required_count = mapping.bone_count;
        diag.limit_count    = kRigBridgeMaxBones;
        return diag;
    }
    {
        int32_t badBone = -1;
        const RigBridgeStatus topoSt = validateBindMappingTopology(mapping, badBone);
        if (topoSt != RigBridgeStatus::Ok) {
            diag.status         = topoSt;
            diag.offending_bone = badBone;
            return diag;
        }
    }

    std::array<Vec3,  kRigBridgeMaxBones> wPos{};
    std::array<Quat,  kRigBridgeMaxBones> wRot{};
    std::array<float, kRigBridgeMaxBones> wScale{};
    wScale.fill(1.0f);

    for (uint32_t i = 0u; i < mapping.bone_count; ++i) {
        for (int k = 0; k < 4; ++k) {
            if (!isFiniteF32(skin_palette[i].real[k]) || !isFiniteF32(skin_palette[i].dual[k])) {
                diag.status         = RigBridgeStatus::ErrNonFiniteInput;
                diag.offending_bone = static_cast<int32_t>(i);
                return diag;
            }
        }
        const float sSkin = skin_scales_opt ? skin_scales_opt[i] : 1.0f;
        if (!isFiniteF32(sSkin) || !(sSkin > 0.0f) ||
            !isFiniteQuat(mapping.inv_bind[i].inv_bind_rot) ||
            !isFiniteVec3(mapping.inv_bind[i].inv_bind_pos) ||
            !isFiniteF32(mapping.inv_bind[i].inv_bind_scale) ||
            !(mapping.inv_bind[i].inv_bind_scale > 1e-7f)) {
            diag.status         = RigBridgeStatus::ErrNonFiniteInput;
            diag.offending_bone = static_cast<int32_t>(i);
            return diag;
        }
        if (detAbs(sSkin - 1.0f) > 1e-3f) diag.has_non_unit_scale = true;

        Quat rSkin{};
        const Vec3 tSkin = extractDualQuatTrans(skin_palette[i], rSkin);

        // Bind world transform B_i = IBM_i^-1 = (R_ib^T, -s_b * R_ib^T * t_ib, 1 / s_ib)
        const float sBind = 1.0f / mapping.inv_bind[i].inv_bind_scale;
        const Quat  rBind = mapping.inv_bind[i].inv_bind_rot.conjugate();
        const Vec3  tBind = rotateVecDet(rBind, mapping.inv_bind[i].inv_bind_pos) * (-sBind);

        // Recover G_i = M_skin_i * B_i
        wScale[i] = detCanonicalZero(sSkin * sBind);
        wRot[i]   = normalizeQuatDet(mulQuatDet(rSkin, rBind));
        wPos[i]   = tSkin + rotateVecDet(rSkin, tBind * sSkin);
    }

    ae::motion::Pose64 staged{};
    staged.count = mapping.bone_count;
    for (uint32_t k = 0u; k < mapping.bone_count; ++k) {
        const uint32_t i = mapping.eval_order[k];
        const int16_t  p = mapping.parent[i];
        if (p < 0) {
            staged.local[i] = {wPos[i], wRot[i], wScale[i]};
        } else {
            const uint32_t pu = static_cast<uint32_t>(p);
            if (!isFiniteF32(wScale[pu]) || !(wScale[pu] > 1e-12f)) {
                diag.status         = RigBridgeStatus::ErrNonFiniteInput;
                diag.offending_bone = static_cast<int32_t>(i);
                return diag;
            }
            const Quat invPRot = wRot[pu].conjugate();
            const float invPScale = 1.0f / wScale[pu];
            staged.local[i].t = rotateVecDet(invPRot, wPos[i] - wPos[pu]) * invPScale;
            staged.local[i].r = normalizeQuatDet(mulQuatDet(invPRot, wRot[i]));
            staged.local[i].s = detCanonicalZero(wScale[i] * invPScale);
        }
    }

    out_pose    = staged;
    diag.status = RigBridgeStatus::Ok;
    return diag;
}

Vec3 skinPointDualQuat(
    const AeRigDualQuatV1* palette,
    uint32_t bone_count,
    const uint16_t joints[4],
    const float weights[4],
    const Vec3& bind_pos) noexcept {

    if (!palette || bone_count == 0u || !joints || !weights) return bind_pos;

    // Select anchor bone (highest weight) for non-adjacent hemisphere sign consistency
    int anchor = -1;
    float bestW = -1.0f;
    for (int k = 0; k < 4; ++k) {
        if (weights[k] > bestW && joints[k] < bone_count) {
            bestW  = weights[k];
            anchor = k;
        }
    }
    if (anchor < 0 || bestW <= 0.0f) return bind_pos;

    const AeRigDualQuatV1& ref = palette[joints[anchor]];
    AeRigDualQuatV1 acc{};
    for (int k = 0; k < 4; ++k) {
        const float w = weights[k];
        if (w <= 0.0f || joints[k] >= bone_count) continue;
        const AeRigDualQuatV1& dq = palette[joints[k]];
        const float sign = (dotDqReal(ref, dq) < 0.0f) ? -1.0f : 1.0f;
        const float ws = w * sign;
        for (int c = 0; c < 4; ++c) {
            acc.real[c] += dq.real[c] * ws;
            acc.dual[c] += dq.dual[c] * ws;
        }
    }

    const float r2 = (((acc.real[0] * acc.real[0]) + (acc.real[1] * acc.real[1])) +
                       (acc.real[2] * acc.real[2])) + (acc.real[3] * acc.real[3]);
    if (!isFiniteF32(r2) || !(r2 > 1e-12f)) return bind_pos;
    const float invLen = detRsqrt(r2);
    for (int c = 0; c < 4; ++c) {
        acc.real[c] *= invLen;
        acc.dual[c] *= invLen;
    }
    const float rd = (((acc.real[0] * acc.dual[0]) + (acc.real[1] * acc.dual[1])) +
                       (acc.real[2] * acc.dual[2])) + (acc.real[3] * acc.dual[3]);
    for (int c = 0; c < 4; ++c) {
        acc.dual[c] -= acc.real[c] * rd;
    }

    Quat qr{};
    const Vec3 t = extractDualQuatTrans(acc, qr);
    return rotateVecDet(qr, bind_pos) + t;
}

// =============================================================================
// 4. Explicit Optional Top-K Morph Compression & `rig_pose_v1.h` Frame Packing
// =============================================================================

RigBridgeDiagnostics compressMorphWeightsTopK(
    const float* in_weights,
    uint32_t in_count,
    uint32_t k,
    RigMorphTopKResult& out,
    uint32_t* out_dropped_count) noexcept {

    RigBridgeDiagnostics diag{};
    if (in_count > kRigBridgeMaxMorphs) {
        diag.status         = RigBridgeStatus::ErrRigLimitExceeded;
        diag.required_count = in_count;
        diag.limit_count    = kRigBridgeMaxMorphs;
        return diag;
    }
    if (in_count > 0u && !in_weights) {
        diag.status = RigBridgeStatus::ErrNullArgument;
        return diag;
    }

    struct Entry {
        uint16_t idx;
        float    w;
        float    aw;
    };
    std::array<Entry, kRigBridgeMaxMorphs> items{};
    uint32_t active = 0u;
    float totalL1 = 0.0f;

    for (uint32_t i = 0u; i < in_count; ++i) {
        if (!isFiniteF32(in_weights[i])) {
            diag.status = RigBridgeStatus::ErrNonFiniteInput;
            return diag;
        }
        const float w  = detCanonicalZero(in_weights[i]);
        const float aw = detAbs(w);
        totalL1 += aw;
        if (aw > 0.0f) {
            items[active++] = {static_cast<uint16_t>(i), w, aw};
        }
    }

    // Deterministic insertion sort by (|w| DESC, channel_index ASC) -> 0-bit cross-compiler parity
    for (uint32_t i = 1u; i < active; ++i) {
        const Entry key = items[i];
        uint32_t j = i;
        while (j > 0u) {
            const Entry& prev = items[j - 1u];
            const bool before = (key.aw > prev.aw) || (key.aw == prev.aw && key.idx < prev.idx);
            if (!before) break;
            items[j] = prev;
            --j;
        }
        items[j] = key;
    }

    const uint32_t cappedK = (k > kRigBridgeMaxMorphs) ? kRigBridgeMaxMorphs : k;
    const uint32_t keep    = (active < cappedK) ? active : cappedK;
    const uint32_t dropped = active - keep;

    RigMorphTopKResult staged{};
    staged.count         = keep;
    staged.dropped_count = dropped;
    staged.total_l1      = detCanonicalZero(totalL1);
    float retainedL1     = 0.0f;
    for (uint32_t i = 0u; i < keep; ++i) {
        staged.source_channel[i] = items[i].idx;
        staged.weights[i]        = items[i].w;
        retainedL1 += items[i].aw;
    }
    staged.retained_l1 = detCanonicalZero(retainedL1);

    out = staged;
    if (out_dropped_count) *out_dropped_count = dropped;
    diag.status = RigBridgeStatus::Ok;
    return diag;
}

RigBridgeDiagnostics packRigFrameDescV1(
    uint32_t object_id,
    uint32_t instance_index,
    uint32_t mesh_id,
    const AeRigDualQuatV1* curr_bones,
    const AeRigDualQuatV1* prev_bones_opt,
    uint32_t bone_count,
    const float* curr_morphs_opt,
    const float* prev_morphs_opt,
    uint32_t morph_count,
    void* scratch_buf,
    uint32_t scratch_bytes,
    AeRigFrameDescV1& out_desc) noexcept {

    RigBridgeDiagnostics diag{};
    if (bone_count == 0u) {
        diag.status = RigBridgeStatus::ErrInvalidBoneCount;
        return diag;
    }
    if (bone_count > kRigBridgeMaxBones) {
        diag.status         = RigBridgeStatus::ErrRigLimitExceeded;
        diag.required_count = bone_count;
        diag.limit_count    = kRigBridgeMaxBones;
        return diag;
    }
    if (morph_count > kRigBridgeMaxMorphs) {
        diag.status         = RigBridgeStatus::ErrRigLimitExceeded;
        diag.required_count = morph_count;
        diag.limit_count    = kRigBridgeMaxMorphs;
        return diag;
    }
    if (!curr_bones || !scratch_buf || (morph_count > 0u && !curr_morphs_opt)) {
        diag.status = RigBridgeStatus::ErrNullArgument;
        return diag;
    }

    // Validate finiteness before touching scratch_buf or out_desc (fail-closed)
    for (uint32_t i = 0u; i < bone_count; ++i) {
        for (int k = 0; k < 4; ++k) {
            if (!isFiniteF32(curr_bones[i].real[k]) || !isFiniteF32(curr_bones[i].dual[k])) {
                diag.status         = RigBridgeStatus::ErrNonFiniteInput;
                diag.offending_bone = static_cast<int32_t>(i);
                return diag;
            }
            if (prev_bones_opt &&
                (!isFiniteF32(prev_bones_opt[i].real[k]) || !isFiniteF32(prev_bones_opt[i].dual[k]))) {
                diag.status         = RigBridgeStatus::ErrNonFiniteInput;
                diag.offending_bone = static_cast<int32_t>(i);
                return diag;
            }
        }
    }
    for (uint32_t m = 0u; m < morph_count; ++m) {
        if (!isFiniteF32(curr_morphs_opt[m]) ||
            (prev_morphs_opt && !isFiniteF32(prev_morphs_opt[m]))) {
            diag.status = RigBridgeStatus::ErrNonFiniteInput;
            return diag;
        }
    }

    const bool hasPrevBones  = (prev_bones_opt != nullptr);
    const bool hasPrevMorphs = (morph_count > 0u && prev_morphs_opt != nullptr);

    static_assert(sizeof(AeRigInstanceOverrideV1) % 16u == 0u,
                  "AeRigInstanceOverrideV1 size must preserve 16-byte alignment for AeRigDualQuatV1");
    static_assert(sizeof(AeRigDualQuatV1) % 16u == 0u,
                  "AeRigDualQuatV1 size must preserve 16-byte alignment for subsequent arrays");

    const uintptr_t baseAddr    = reinterpret_cast<uintptr_t>(scratch_buf);
    const uintptr_t alignedAddr = (baseAddr + 15u) & ~static_cast<uintptr_t>(15u);
    const size_t    alignPad    = static_cast<size_t>(alignedAddr - baseAddr);

    const size_t ovBytes    = sizeof(AeRigInstanceOverrideV1);
    const size_t currBBytes = static_cast<size_t>(bone_count) * sizeof(AeRigDualQuatV1);
    const size_t prevBBytes = hasPrevBones ? currBBytes : 0u;
    const size_t currMBytes = static_cast<size_t>(morph_count) * sizeof(float);
    const size_t prevMBytes = hasPrevMorphs ? currMBytes : 0u;
    const size_t totalNeed  = alignPad + ovBytes + currBBytes + prevBBytes + currMBytes + prevMBytes;

    if (static_cast<size_t>(scratch_bytes) < totalNeed) {
        diag.status         = RigBridgeStatus::ErrScratchTooSmall;
        diag.required_count = rigBridgeRequiredScratchBytes(1u, bone_count, morph_count, hasPrevBones, hasPrevMorphs);
        diag.limit_count    = scratch_bytes;
        return diag;
    }

    auto* cursor = reinterpret_cast<uint8_t*>(alignedAddr);
    auto* ovOut  = reinterpret_cast<AeRigInstanceOverrideV1*>(cursor);
    cursor += ovBytes;
    auto* currBOut = reinterpret_cast<AeRigDualQuatV1*>(cursor);
    cursor += currBBytes;
    AeRigDualQuatV1* prevBOut = nullptr;
    if (hasPrevBones) {
        prevBOut = reinterpret_cast<AeRigDualQuatV1*>(cursor);
        cursor += prevBBytes;
    }
    float* currMOut = nullptr;
    if (morph_count > 0u) {
        currMOut = reinterpret_cast<float*>(cursor);
        cursor += currMBytes;
    }
    float* prevMOut = nullptr;
    if (hasPrevMorphs) {
        prevMOut = reinterpret_cast<float*>(cursor);
    }

    for (uint32_t i = 0u; i < bone_count; ++i) {
        for (int k = 0; k < 4; ++k) {
            currBOut[i].real[k] = detCanonicalZero(curr_bones[i].real[k]);
            currBOut[i].dual[k] = detCanonicalZero(curr_bones[i].dual[k]);
        }
        if (prevBOut) {
            for (int k = 0; k < 4; ++k) {
                prevBOut[i].real[k] = detCanonicalZero(prev_bones_opt[i].real[k]);
                prevBOut[i].dual[k] = detCanonicalZero(prev_bones_opt[i].dual[k]);
            }
        }
    }
    for (uint32_t m = 0u; m < morph_count; ++m) {
        currMOut[m] = detCanonicalZero(curr_morphs_opt[m]);
        if (prevMOut) prevMOut[m] = detCanonicalZero(prev_morphs_opt[m]);
    }

    uint32_t flags = AE_RIG_OVERRIDE_HAS_EXPLICIT_PALETTE;
    if (hasPrevBones)  flags |= AE_RIG_OVERRIDE_HAS_PREV_PALETTE;
    if (morph_count > 0u) flags |= AE_RIG_OVERRIDE_HAS_MORPH_WEIGHTS;
    if (hasPrevMorphs) flags |= AE_RIG_OVERRIDE_HAS_PREV_MORPH;

    AeRigInstanceOverrideV1 ov{};
    ov.object_id                = object_id;
    ov.instance_index           = instance_index;
    ov.mesh_id                  = mesh_id;
    ov.flags                    = flags;
    ov.bone_palette_offset      = 0u;
    ov.prev_bone_palette_offset = 0u;
    ov.bone_count               = bone_count;
    ov.clip_index               = -1;
    ov.phase_q32                = 0u;
    ov.prev_phase_q32           = 0u;
    ov.morph_offset             = 0u;
    ov.prev_morph_offset        = 0u;
    ov.morph_count              = static_cast<uint16_t>(morph_count);
    ov.reserved_zero            = 0u;
    *ovOut = ov;

    AeRigFrameDescV1 desc{};
    desc.override_count     = 1u;
    desc.curr_bone_count    = bone_count;
    desc.prev_bone_count    = hasPrevBones ? bone_count : 0u;
    desc.morph_weight_count = morph_count;
    desc.prev_morph_count   = hasPrevMorphs ? morph_count : 0u;
    desc.reserved_zero      = 0u;
    desc.overrides          = ovOut;
    desc.curr_bones         = currBOut;
    desc.prev_bones         = prevBOut;
    desc.morph_weights      = currMOut;
    desc.prev_morph_weights = prevMOut;
    desc.pose_hash_64       = ae_rig_frame_desc_v1_hash(&desc);

    if (ae_rig_frame_desc_v1_validate(&desc) != AE_RIG_POSE_OK) {
        diag.status = RigBridgeStatus::ErrInvalidAsset;
        return diag;
    }

    out_desc    = desc;
    diag.status = RigBridgeStatus::Ok;
    return diag;
}

} // namespace ae::anim
