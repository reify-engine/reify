#include "ae/anim/motion.hpp"

#include <algorithm>

namespace ae::motion {

namespace {

using ae::anim::clamp01;
using ae::anim::clampf;
using ae::anim::clampVecLen;
using ae::anim::cross;
using ae::anim::detAbs;
using ae::anim::detAcos;
using ae::anim::detAtan2;
using ae::anim::detCos;
using ae::anim::detFmod;
using ae::anim::detSin;
using ae::anim::detSinCos;
using ae::anim::detSqrt;
using ae::anim::det_exp_f32;
using ae::anim::dot;
using ae::anim::isFiniteF32;
using ae::anim::isFiniteQuat;
using ae::anim::isFiniteVec3;
using ae::anim::kDeg2Rad;
using ae::anim::kPi;
using ae::anim::kRad2Deg;
using ae::anim::kTwoPi;
using ae::anim::length;
using ae::anim::lengthSq;
using ae::anim::lerp;
using ae::anim::lerpf;
using ae::anim::nlerp;
using ae::anim::normalize;
using ae::anim::quatExp;
using ae::anim::quatLog;
using ae::anim::smootherstep;

inline Quat clampQuatAngle(const Quat& qIn, float maxAngleRad, float minAngleRad = 0.0f) noexcept {
    Quat q = Quat::normalize(qIn);
    if (!isFiniteQuat(q)) return Quat::identity();
    if (q.w < 0.0f) q = -q;
    const float maxA = (isFiniteF32(maxAngleRad) && maxAngleRad > 0.0f) ? maxAngleRad : 0.0f;
    if (maxA <= 1e-7f) return Quat::identity();
    const float minA = (isFiniteF32(minAngleRad) && minAngleRad > 0.0f) ? std::min(minAngleRad, maxA) : 0.0f;
    const Vec3 rv = quatLog(q);
    const float lenSq = lengthSq(rv);
    if (lenSq <= maxA * maxA && (minA <= 1e-7f || lenSq >= minA * minA)) return q;
    const float len = detSqrt(lenSq);
    if (len < 1e-7f) {
        return (minA > 1e-7f) ? Quat::fromAxisAngle({1.0f, 0.0f, 0.0f}, minA) : Quat::identity();
    }
    const float targetLen = (len > maxA) ? maxA : minA;
    return quatExp(rv * (targetLen / len));
}

inline Vec3 clampDirToCone(const Vec3& dirIn, const Vec3& axisIn, float maxConeRad) noexcept {
    const Vec3 dir  = normalize(dirIn);
    const Vec3 axis = normalize(axisIn);
    const float d = clampf(dot(dir, axis), -1.0f, 1.0f);
    const float ang = detAcos(d);
    if (ang <= maxConeRad || ang < 1e-6f) return dir;
    Vec3 ortho = dir - axis * d;
    const float oLen = length(ortho);
    if (oLen < 1e-6f) return axis;
    ortho = ortho * (1.0f / oLen);
    float s = 0.0f, c = 1.0f;
    detSinCos(maxConeRad, s, c);
    return normalize(axis * c + ortho * s);
}

inline Vec3 evalCubicBezier(const Vec3& p0, const Vec3& p1, const Vec3& p2, const Vec3& p3, float t) noexcept {
    const float u  = 1.0f - t;
    const float u2 = u * u;
    const float t2 = t * t;
    return p0 * (u2 * u) + p1 * (3.0f * u2 * t) + p2 * (3.0f * u * t2) + p3 * (t2 * t);
}

inline Vec3 evalQuadBezier(const Vec3& p0, const Vec3& p1, const Vec3& p2, float t) noexcept {
    const float u = 1.0f - t;
    return p0 * (u * u) + p1 * (2.0f * u * t) + p2 * (t * t);
}

inline float minJerkPoly(float u) noexcept {
    const float t = clamp01(u);
    const float t2 = t * t;
    const float t3 = t2 * t;
    return t3 * (10.0f + t * (-15.0f + 6.0f * t));
}

inline float wrapUnitPhase(float x) noexcept {
    if (x >= 0.0f && x < 1.0f) return x;
    if (x >= 1.0f && x < 2.0f) return x - 1.0f;
    return detFmod(x, 1.0f);
}

AE_ANIM_FORCEINLINE Quat quatFromAxisX(float rad) noexcept {
    float s = 0.0f, c = 1.0f;
    detSinCos(0.5f * rad, s, c);
    return {s, 0.0f, 0.0f, c};
}

AE_ANIM_FORCEINLINE Quat quatFromAxisY(float rad) noexcept {
    float s = 0.0f, c = 1.0f;
    detSinCos(0.5f * rad, s, c);
    return {0.0f, s, 0.0f, c};
}

AE_ANIM_FORCEINLINE Quat quatFromAxisZ(float rad) noexcept {
    float s = 0.0f, c = 1.0f;
    detSinCos(0.5f * rad, s, c);
    return {0.0f, 0.0f, s, c};
}

AE_ANIM_FORCEINLINE bool isNearIdentityQuat(const Quat& q) noexcept {
    const uint32_t bx = std::bit_cast<uint32_t>(q.x) & 0x7FFFFFFFu;
    const uint32_t by = std::bit_cast<uint32_t>(q.y) & 0x7FFFFFFFu;
    const uint32_t bz = std::bit_cast<uint32_t>(q.z) & 0x7FFFFFFFu;
    const uint32_t bw = std::bit_cast<uint32_t>(q.w) ^ 0x3F800000u;
    return ((bx | by | bz | bw) == 0u);
}

// Fast shortest-arc rotation between two ALREADY-UNIT vectors (sub-microradian accuracy, zero deadzone!)
AE_ANIM_FORCEINLINE Quat fromUnitToUnit(const Vec3& a, const Vec3& b) noexcept {
    const float d = clampf(dot(a, b), -1.0f, 1.0f);
    if (d < -0.999999f) {
        const Vec3 orth = (detAbs(a.x) < 0.8f) ? Vec3{1.0f, 0.0f, 0.0f} : Vec3{0.0f, 0.0f, 1.0f};
        return Quat::fromAxisAngle(normalize(cross(a, orth)), kPi);
    }
    const Vec3 c = cross(a, b);
    if (lengthSq(c) < 1e-14f && d > 0.0f) return Quat::identity();
    return Quat::normalize({c.x, c.y, c.z, 1.0f + d});
}

// Compute FK strictly along ancestor chain up to `targetBone` (avoids full 32..64-bone FK in intermediate steps)
inline void computeBoneChainFK(const RigTopology64& rig, const Pose64& localPose,
                               WorldPose64& wp, int16_t targetBone) noexcept {
    if (targetBone < 0 || static_cast<uint32_t>(targetBone) >= rig.count) return;
    int16_t stack[kMaxBones];
    uint32_t depth = 0u;
    int16_t cur = targetBone;
    while (cur >= 0 && static_cast<uint32_t>(cur) < rig.count && depth < kMaxBones) {
        stack[depth++] = cur;
        cur = rig.parent[static_cast<uint32_t>(cur)];
    }
    for (int k = static_cast<int>(depth) - 1; k >= 0; --k) {
        const uint32_t i = static_cast<uint32_t>(stack[k]);
        const int16_t par = rig.parent[i];
        const float rawS = localPose.local[i].s;
        if (par < 0 || static_cast<uint32_t>(par) >= rig.count) {
            wp.pos[i] = localPose.local[i].t;
            wp.rot[i] = isNearIdentityQuat(localPose.local[i].r) ? Quat::identity() : Quat::normalize(localPose.local[i].r);
            if (rawS != 1.0f) {
                wp.scale[i] = (isFiniteF32(rawS) && rawS > 0.0f) ? rawS : 1.0f;
                wp.hasNonUnitScale = true;
            } else if (wp.hasNonUnitScale) {
                wp.scale[i] = 1.0f;
            }
        } else {
            const uint32_t p = static_cast<uint32_t>(par);
            const Quat& lr = localPose.local[i].r;
            wp.rot[i] = isNearIdentityQuat(lr) ? wp.rot[p] : Quat::normalize(wp.rot[p] * lr);
            if (!wp.hasNonUnitScale && rawS == 1.0f) {
                wp.pos[i] = wp.pos[p] + wp.rot[p].rotate(localPose.local[i].t);
            } else {
                const float ps = wp.scale[p];
                const float ls = (isFiniteF32(rawS) && rawS > 0.0f) ? rawS : 1.0f;
                const float safePs = (isFiniteF32(ps) && ps > 0.0f) ? ps : 1.0f;
                wp.scale[i] = safePs * ls;
                wp.hasNonUnitScale = true;
                wp.pos[i] = wp.pos[p] + wp.rot[p].rotate(localPose.local[i].t * safePs);
            }
        }
    }
}

} // namespace

// =============================================================================
// 1. RigTopology64
// =============================================================================
bool RigTopology64::tryFinalizeHierarchy(int* outFirstErrorBone) noexcept {
    if (outFirstErrorBone) *outFirstErrorBone = -1;
    if (count == 0u || count > kMaxBones) {
        hasEvalOrder = false;
        if (outFirstErrorBone) *outFirstErrorBone = 0;
        return false;
    }
    if (helperCount > kMaxHelperDrivers) {
        hasEvalOrder = false;
        if (outFirstErrorBone) *outFirstErrorBone = static_cast<int>(count);
        return false;
    }

    uint8_t indeg[kMaxBones]{};
    for (uint32_t i = 0u; i < count; ++i) {
        const int16_t p = parent[i];
        if (p < -1 || p >= static_cast<int16_t>(count) || p == static_cast<int16_t>(i)) {
            hasEvalOrder = false;
            if (outFirstErrorBone) *outFirstErrorBone = static_cast<int>(i);
            return false;
        }
        if (!isFiniteVec3(bindLocalPos[i]) ||
            !isFiniteF32(minJointAngleRad[i]) || !isFiniteF32(maxJointAngleRad[i]) ||
            minJointAngleRad[i] < 0.0f || maxJointAngleRad[i] < minJointAngleRad[i] ||
            maxJointAngleRad[i] > kPi + 1e-3f) {
            hasEvalOrder = false;
            if (outFirstErrorBone) *outFirstErrorBone = static_cast<int>(i);
            return false;
        }
        if (p >= 0) {
            indeg[i] = 1u;
        }
    }

    for (uint32_t h = 0u; h < helperCount; ++h) {
        const auto& r = helperDrivers[h];
        if (r.targetBone < 0 || static_cast<uint32_t>(r.targetBone) >= count ||
            r.srcBoneA < 0 || static_cast<uint32_t>(r.srcBoneA) >= count ||
            (r.srcBoneB != -1 && (r.srcBoneB < 0 || static_cast<uint32_t>(r.srcBoneB) >= count))) {
            hasEvalOrder = false;
            if (outFirstErrorBone) *outFirstErrorBone = static_cast<int>(h);
            return false;
        }
    }

    // Deterministic Kahn topological sort (zero heap allocs)
    uint8_t queue[kMaxBones]{};
    uint32_t qHead = 0u;
    uint32_t qTail = 0u;
    for (uint32_t i = 0u; i < count; ++i) {
        if (indeg[i] == 0u) queue[qTail++] = static_cast<uint8_t>(i);
    }
    uint32_t outIdx = 0u;
    while (qHead < qTail) {
        const uint8_t u = queue[qHead++];
        evalOrder[outIdx++] = u;
        for (uint32_t c = 0u; c < count; ++c) {
            if (parent[c] == static_cast<int16_t>(u)) {
                if (--indeg[c] == 0u) {
                    queue[qTail++] = static_cast<uint8_t>(c);
                }
            }
        }
    }
    if (outIdx != count) {
        hasEvalOrder = false;
        if (outFirstErrorBone) {
            for (uint32_t i = 0u; i < count; ++i) {
                if (indeg[i] != 0u) {
                    *outFirstErrorBone = static_cast<int>(i);
                    break;
                }
            }
        }
        return false;
    }

    bool identityOrder = true;
    bool anyMinLimit   = false;
    for (uint32_t k = 0u; k < count; ++k) {
        const uint32_t i = evalOrder[k];
        if (i != k) identityOrder = false;
        if (minJointAngleRad[i] > 0.0f) anyMinLimit = true;
        const int16_t p = parent[i];
        if (p < 0) {
            bindWorldPos[i] = bindLocalPos[i];
        } else {
            bindWorldPos[i] = bindWorldPos[static_cast<uint32_t>(p)] + bindLocalPos[i];
        }
        invBindPos[i] = -bindWorldPos[i];
    }
    hasEvalOrder        = true;
    isIdentityEvalOrder = identityOrder;
    hasMinJointLimits   = anyMinLimit;
    hasStandardInvBind  = true;
    return true;
}

void RigTopology64::finalizeHierarchy() noexcept {
    (void)tryFinalizeHierarchy(nullptr);
}

void RigTopology64::makeBindPose(Pose64& out) const noexcept {
    out.count = count;
    for (uint32_t i = 0u; i < count; ++i) {
        out.local[i] = {bindLocalPos[i], Quat::identity(), 1.0f};
    }
}

void RigTopology64::driveHelpers(Pose64& localPose) const noexcept {
    uint32_t cachedSkirtA = ~0u;
    uint32_t cachedSkirtB = ~0u;
    Vec3 cachedDirA{};
    Vec3 cachedDirB{};

    for (uint32_t h = 0u; h < helperCount; ++h) {
        const auto& rule = helperDrivers[h];
        if (rule.targetBone < 0 || static_cast<uint32_t>(rule.targetBone) >= count) continue;
        if (rule.srcBoneA < 0 || static_cast<uint32_t>(rule.srcBoneA) >= count) continue;
        const uint32_t dst = static_cast<uint32_t>(rule.targetBone);
        const uint32_t srcA = static_cast<uint32_t>(rule.srcBoneA);

        if (rule.kind == ae::anim::HelperDriverKind::PauldronFollow) {
            if (isNearIdentityQuat(localPose.local[srcA].r)) continue;
            localPose.local[dst].r = nlerp(Quat::identity(), localPose.local[srcA].r, rule.ratio);
            if (dst == cachedSkirtA || dst == cachedSkirtB) {
                cachedSkirtA = ~0u;
                cachedSkirtB = ~0u;
            }
        } else if (rule.kind == ae::anim::HelperDriverKind::ForearmTwistShare) {
            if (isNearIdentityQuat(localPose.local[srcA].r)) continue;
            Quat twist = ae::anim::extractTwistAroundAxis(localPose.local[srcA].r, rule.axis);
            localPose.local[dst].r = nlerp(Quat::identity(), twist, rule.ratio);
            if (dst == cachedSkirtA || dst == cachedSkirtB) {
                cachedSkirtA = ~0u;
                cachedSkirtB = ~0u;
            }
        } else if ((rule.kind == ae::anim::HelperDriverKind::SkirtFlareFront ||
                    rule.kind == ae::anim::HelperDriverKind::SkirtFlareBack) &&
                   rule.srcBoneB >= 0 && static_cast<uint32_t>(rule.srcBoneB) < count) {
            const uint32_t srcB = static_cast<uint32_t>(rule.srcBoneB);
            if (srcA != cachedSkirtA || srcB != cachedSkirtB) {
                cachedDirA = localPose.local[srcA].r.rotate({0.0f, -1.0f, 0.0f});
                cachedDirB = localPose.local[srcB].r.rotate({0.0f, -1.0f, 0.0f});
                cachedSkirtA = srcA;
                cachedSkirtB = srcB;
            }
            float ang = 0.0f;
            if (rule.kind == ae::anim::HelperDriverKind::SkirtFlareFront) {
                const float a0 = (cachedDirA.z <= 0.0f && cachedDirA.y < 0.0f) ? 0.0f : std::max(0.0f, detAtan2(cachedDirA.z, -cachedDirA.y));
                const float a1 = (cachedDirB.z <= 0.0f && cachedDirB.y < 0.0f) ? 0.0f : std::max(0.0f, detAtan2(cachedDirB.z, -cachedDirB.y));
                ang = std::max(a0, a1);
                if (ang == 0.0f) {
                    localPose.local[dst].r = Quat::identity();
                } else if (rule.axis.x == 1.0f && rule.axis.y == 0.0f && rule.axis.z == 0.0f) {
                    localPose.local[dst].r = quatFromAxisX(-ang * rule.ratio);
                } else {
                    localPose.local[dst].r = Quat::fromAxisAngle(rule.axis, -ang * rule.ratio);
                }
            } else {
                const float a0 = (cachedDirA.z >= 0.0f && cachedDirA.y < 0.0f) ? 0.0f : std::max(0.0f, detAtan2(-cachedDirA.z, -cachedDirA.y));
                const float a1 = (cachedDirB.z >= 0.0f && cachedDirB.y < 0.0f) ? 0.0f : std::max(0.0f, detAtan2(-cachedDirB.z, -cachedDirB.y));
                ang = std::max(a0, a1);
                if (ang == 0.0f) {
                    localPose.local[dst].r = Quat::identity();
                } else if (rule.axis.x == 1.0f && rule.axis.y == 0.0f && rule.axis.z == 0.0f) {
                    localPose.local[dst].r = quatFromAxisX(+ang * rule.ratio);
                } else {
                    localPose.local[dst].r = Quat::fromAxisAngle(rule.axis, +ang * rule.ratio);
                }
            }
            if (dst == cachedSkirtA || dst == cachedSkirtB) {
                cachedSkirtA = ~0u;
                cachedSkirtB = ~0u;
            }
        }
    }
}

namespace {

template <bool ComputeSkinning>
AE_ANIM_FORCEINLINE void computeFKIdentityOrderImpl(const RigTopology64& rig,
                                                    const Pose64& src,
                                                    WorldPose64& out) noexcept {
    const uint32_t n = rig.count;
    const bool stdInvBind = rig.hasStandardInvBind;
    uint32_t i = 0u;
    for (; i < n; ++i) {
        if (src.local[i].s != 1.0f) break;
        const int16_t par = rig.parent[i];
        const Quat& lr = src.local[i].r;
        const bool lrId = isNearIdentityQuat(lr);
        if (par < 0) {
            out.pos[i] = src.local[i].t;
            out.rot[i] = lrId ? Quat::identity() : Quat::normalize(lr);
        } else {
            const uint32_t p = static_cast<uint32_t>(par);
            const Quat& pr = out.rot[p];
            if (isNearIdentityQuat(pr)) {
                out.rot[i] = lrId ? Quat::identity() : Quat::normalize(lr);
                out.pos[i] = out.pos[p] + src.local[i].t;
            } else {
                out.rot[i] = lrId ? pr : Quat::normalize(pr * lr);
                out.pos[i] = out.pos[p] + pr.rotate(src.local[i].t);
            }
        }
        if constexpr (ComputeSkinning) {
            if (par >= 0 && stdInvBind && lrId &&
                src.local[i].t.x == rig.bindLocalPos[i].x &&
                src.local[i].t.y == rig.bindLocalPos[i].y &&
                src.local[i].t.z == rig.bindLocalPos[i].z) {
                // Exact rigid-child invariant: T_i * T_{bind,i}^{-1} == T_p * T_{bind,p}^{-1}
                out.skinDQ[i] = out.skinDQ[static_cast<uint32_t>(par)];
            } else {
                const Quat& wr = out.rot[i];
                if (isNearIdentityQuat(wr)) {
                    const Vec3 skinT = out.pos[i] + rig.invBindPos[i];
                    out.skinDQ[i] = {Quat::identity(), {0.5f * skinT.x, 0.5f * skinT.y, 0.5f * skinT.z, 0.0f}};
                } else {
                    const Vec3 skinT = out.pos[i] + wr.rotate(rig.invBindPos[i]);
                    out.skinDQ[i] = DualQuat::fromUnitRotTrans(wr, skinT);
                }
            }
        }
    }
    if (i == n) {
        if (out.hasNonUnitScale) {
            for (uint32_t j = 0u; j < n; ++j) out.scale[j] = 1.0f;
            out.hasNonUnitScale = false;
        }
        return;
    }
    out.hasNonUnitScale = true;
    for (uint32_t j = 0u; j < i; ++j) out.scale[j] = 1.0f;
    for (; i < n; ++i) {
        const int16_t par = rig.parent[i];
        const Quat& lr = src.local[i].r;
        const bool lrId = isNearIdentityQuat(lr);
        const float ls = (isFiniteF32(src.local[i].s) && src.local[i].s > 0.0f) ? src.local[i].s : 1.0f;
        if (par < 0 || static_cast<uint32_t>(par) >= n) {
            out.pos[i]   = src.local[i].t;
            out.rot[i]   = lrId ? Quat::identity() : Quat::normalize(lr);
            out.scale[i] = ls;
        } else {
            const uint32_t p = static_cast<uint32_t>(par);
            out.scale[i] = out.scale[p] * ls;
            out.rot[i]   = lrId ? out.rot[p] : Quat::normalize(out.rot[p] * lr);
            out.pos[i]   = out.pos[p] + out.rot[p].rotate(src.local[i].t * out.scale[p]);
        }
        if constexpr (ComputeSkinning) {
            const Vec3 skinT = out.pos[i] + out.rot[i].rotate(rig.invBindPos[i] * out.scale[i]);
            out.skinDQ[i] = DualQuat::fromUnitRotTrans(out.rot[i], skinT);
        }
    }
}

} // namespace

void RigTopology64::computeFK(const Pose64& localPose, WorldPose64& out,
                              bool autoDriveHelpers, bool computeSkinning) const noexcept {
    if (autoDriveHelpers && helperCount > 0u) {
        Pose64 driven;
        driven.count = count;
        for (uint32_t i = 0u; i < count; ++i) driven.local[i] = localPose.local[i];
        driveHelpers(driven);
        computeFK(driven, out, false, computeSkinning);
        return;
    }
    out.count = count;
    const Pose64* src = &localPose;

    if (!hasEvalOrder || isIdentityEvalOrder) {
        if (computeSkinning) {
            computeFKIdentityOrderImpl<true>(*this, *src, out);
        } else {
            computeFKIdentityOrderImpl<false>(*this, *src, out);
        }
        return;
    }

    bool nonUnit = false;
    for (uint32_t k = 0u; k < count; ++k) {
        const uint32_t i = static_cast<uint32_t>(evalOrder[k]);
        const int16_t par = parent[i];
        const Quat& lr = src->local[i].r;
        const float ls = (isFiniteF32(src->local[i].s) && src->local[i].s > 0.0f) ? src->local[i].s : 1.0f;
        if (ls != 1.0f) nonUnit = true;
        if (par < 0 || static_cast<uint32_t>(par) >= count) {
            out.pos[i]   = src->local[i].t;
            out.rot[i]   = isNearIdentityQuat(lr) ? Quat::identity() : Quat::normalize(lr);
            out.scale[i] = ls;
        } else {
            const uint32_t p = static_cast<uint32_t>(par);
            out.scale[i] = out.scale[p] * ls;
            out.rot[i]   = isNearIdentityQuat(lr) ? out.rot[p] : Quat::normalize(out.rot[p] * lr);
            out.pos[i]   = out.pos[p] + out.rot[p].rotate(src->local[i].t * out.scale[p]);
        }
        if (computeSkinning) {
            const Vec3 skinT = out.pos[i] + out.rot[i].rotate(invBindPos[i] * out.scale[i]);
            out.skinDQ[i] = DualQuat::fromUnitRotTrans(out.rot[i], skinT);
        }
    }
    out.hasNonUnitScale = nonUnit;
}

bool RigTopology64::tryFromSkeletonRig(const ae::anim::SkeletonRig& rig,
                                       RigTopology64& out,
                                       int* outFirstErrorBone) noexcept {
    if (outFirstErrorBone) *outFirstErrorBone = -1;
    if (rig.bones.empty() || rig.bones.size() > kMaxBones) {
        if (outFirstErrorBone) *outFirstErrorBone = 0;
        return false;
    }
    if (rig.helperDrivers.size() > kMaxHelperDrivers) {
        if (outFirstErrorBone) *outFirstErrorBone = static_cast<int>(rig.bones.size());
        return false;
    }
    if (!rig.invBindPos.empty() && rig.invBindPos.size() != rig.bones.size()) {
        if (outFirstErrorBone) *outFirstErrorBone = 0;
        return false;
    }

    RigTopology64 tmp{};
    const uint32_t n = static_cast<uint32_t>(rig.bones.size());
    tmp.count = n;
    for (uint32_t i = 0u; i < n; ++i) {
        const auto& b = rig.bones[i];
        if (b.parent < -1 || b.parent >= static_cast<int>(n) || b.parent == static_cast<int>(i)) {
            if (outFirstErrorBone) *outFirstErrorBone = static_cast<int>(i);
            return false;
        }
        if (!isFiniteVec3(b.bindLocalPos) ||
            !isFiniteF32(b.minBendDeg) || !isFiniteF32(b.maxBendDeg) ||
            b.minBendDeg < 0.0f || b.maxBendDeg < b.minBendDeg || b.maxBendDeg > 180.0f) {
            if (outFirstErrorBone) *outFirstErrorBone = static_cast<int>(i);
            return false;
        }
        tmp.parent[i]           = static_cast<int16_t>(b.parent);
        tmp.bindLocalPos[i]     = b.bindLocalPos;
        tmp.isHelper[i]         = b.isHelper ? 1u : 0u;
        tmp.minJointAngleRad[i] = b.minBendDeg * kDeg2Rad;
        tmp.maxJointAngleRad[i] = b.maxBendDeg * kDeg2Rad;
        tmp.inertiaWeight[i]    = (i <= 1u) ? 0.35f : (i <= 6u ? 0.85f : 1.10f);
    }
    tmp.helperCount = static_cast<uint32_t>(rig.helperDrivers.size());
    for (uint32_t h = 0u; h < tmp.helperCount; ++h) {
        tmp.helperDrivers[h] = rig.helperDrivers[h];
    }
    if (!tmp.tryFinalizeHierarchy(outFirstErrorBone)) {
        return false;
    }
    if (rig.invBindPos.size() == n) {
        tmp.hasStandardInvBind = false;
        for (uint32_t i = 0u; i < n; ++i) {
            if (!isFiniteVec3(rig.invBindPos[i])) {
                if (outFirstErrorBone) *outFirstErrorBone = static_cast<int>(i);
                return false;
            }
            tmp.invBindPos[i] = rig.invBindPos[i];
        }
    }
    out = tmp;
    return true;
}

RigTopology64 RigTopology64::fromSkeletonRig(const ae::anim::SkeletonRig& rig) noexcept {
    RigTopology64 out{};
    if (!tryFromSkeletonRig(rig, out, nullptr)) {
        return RigTopology64{};
    }
    return out;
}

RigTopology64 RigTopology64::biped32(float s) noexcept {
    RigTopology64 rig{};
    rig.count      = 32u;
    rig.rootBone   = 0;
    rig.pelvisBone = 1;
    rig.spineBone  = 2;
    rig.chestBone  = 4;
    rig.headBone   = 6;

    auto setB = [&](uint32_t idx, int16_t par, Vec3 pos, float maxDeg, float w, bool helper = false) {
        rig.parent[idx]           = par;
        rig.bindLocalPos[idx]     = pos * s;
        rig.maxJointAngleRad[idx] = maxDeg * kDeg2Rad;
        rig.inertiaWeight[idx]    = w;
        rig.isHelper[idx]         = helper ? 1u : 0u;
    };

    setB( 0, -1, { 0.000f,  0.000f,  0.000f}, 180.0f, 0.00f); // root
    setB( 1,  0, { 0.000f,  0.960f,  0.000f},  75.0f, 0.35f); // pelvis
    setB( 2,  1, { 0.000f,  0.140f,  0.000f},  55.0f, 0.65f); // spine0
    setB( 3,  2, { 0.000f,  0.160f,  0.000f},  55.0f, 0.80f); // spine1
    setB( 4,  3, { 0.000f,  0.180f,  0.000f},  55.0f, 0.95f); // chest
    setB( 5,  4, { 0.000f,  0.160f,  0.010f},  60.0f, 1.15f); // neck
    setB( 6,  5, { 0.000f,  0.110f,  0.010f},  65.0f, 1.35f); // head

    setB( 7,  4, { 0.090f,  0.120f,  0.000f},  50.0f, 0.90f); // clavicle_L
    setB( 8,  7, { 0.140f, -0.020f,  0.000f}, 155.0f, 1.10f); // upper_arm_L
    setB( 9,  8, { 0.000f, -0.310f,  0.000f}, 145.0f, 1.25f); // forearm_L
    setB(10,  9, { 0.000f, -0.280f,  0.000f},  90.0f, 1.40f); // hand_L

    setB(11,  4, {-0.090f,  0.120f,  0.000f},  50.0f, 0.90f); // clavicle_R
    setB(12, 11, {-0.140f, -0.020f,  0.000f}, 155.0f, 1.10f); // upper_arm_R
    setB(13, 12, { 0.000f, -0.310f,  0.000f}, 145.0f, 1.25f); // forearm_R
    setB(14, 13, { 0.000f, -0.280f,  0.000f},  90.0f, 1.40f); // hand_R
    setB(15, 14, { 0.000f, -0.050f,  0.040f}, 120.0f, 1.50f); // tool_mount_R

    setB(16,  1, { 0.115f,  0.000f,  0.000f}, 135.0f, 0.70f); // thigh_L
    setB(17, 16, { 0.000f, -0.450f,  0.000f}, 140.0f, 0.85f); // shin_L
    setB(18, 17, { 0.000f, -0.430f,  0.000f},  85.0f, 0.90f); // foot_L
    setB(19, 18, { 0.000f, -0.060f,  0.145f},  70.0f, 0.95f); // toe_L

    setB(20,  1, {-0.115f,  0.000f,  0.000f}, 135.0f, 0.70f); // thigh_R
    setB(21, 20, { 0.000f, -0.450f,  0.000f}, 140.0f, 0.85f); // shin_R
    setB(22, 21, { 0.000f, -0.430f,  0.000f},  85.0f, 0.90f); // foot_R
    setB(23, 22, { 0.000f, -0.060f,  0.145f},  70.0f, 0.95f); // toe_R

    setB(24,  4, { 0.000f,  0.140f, -0.140f},  85.0f, 1.20f); // rear_mount
    setB(25,  9, { 0.045f, -0.180f,  0.030f},  90.0f, 1.20f); // aux_mount_L

    // 6 concentric mechanical/anatomical helper bones
    setB(26,  7, { 0.140f, -0.020f,  0.000f},  95.0f, 0.50f, true); // shoulder_helper_L
    setB(27, 11, {-0.140f, -0.020f,  0.000f},  95.0f, 0.50f, true); // shoulder_helper_R
    setB(28,  9, { 0.000f, -0.145f,  0.000f},  95.0f, 0.50f, true); // forearm_twist_L
    setB(29, 13, { 0.000f, -0.145f,  0.000f},  95.0f, 0.50f, true); // forearm_twist_R
    setB(30,  1, { 0.000f, -0.072f,  0.135f},  75.0f, 0.50f, true); // hip_panel_F
    setB(31,  1, { 0.000f, -0.072f, -0.135f},  75.0f, 0.50f, true); // hip_panel_B

    rig.helperCount = 6u;
    rig.helperDrivers[0] = {26,  8, -1, ae::anim::HelperDriverKind::PauldronFollow,    0.52f, {0, 0, 1}};
    rig.helperDrivers[1] = {27, 12, -1, ae::anim::HelperDriverKind::PauldronFollow,    0.52f, {0, 0, 1}};
    rig.helperDrivers[2] = {28, 10,  9, ae::anim::HelperDriverKind::ForearmTwistShare, 0.50f, {0, -1, 0}};
    rig.helperDrivers[3] = {29, 14, 13, ae::anim::HelperDriverKind::ForearmTwistShare, 0.50f, {0, -1, 0}};
    rig.helperDrivers[4] = {30, 16, 20, ae::anim::HelperDriverKind::SkirtFlareFront,   0.65f, {1, 0, 0}};
    rig.helperDrivers[5] = {31, 16, 20, ae::anim::HelperDriverKind::SkirtFlareBack,    0.45f, {1, 0, 0}};

    rig.finalizeHierarchy();
    return rig;
}

RigTopology64 RigTopology64::quadruped40(float s) noexcept {
    RigTopology64 rig{};
    rig.count      = 40u;
    rig.rootBone   = 0;
    rig.pelvisBone = 1;
    rig.spineBone  = 2;
    rig.chestBone  = 4;
    rig.headBone   = 7;

    auto setB = [&](uint32_t idx, int16_t par, Vec3 pos, float maxDeg, float w, bool helper = false) {
        rig.parent[idx]           = par;
        rig.bindLocalPos[idx]     = pos * s;
        rig.maxJointAngleRad[idx] = maxDeg * kDeg2Rad;
        rig.inertiaWeight[idx]    = w;
        rig.isHelper[idx]         = helper ? 1u : 0u;
    };

    // Axial torso & neck/head (0..8)
    setB( 0, -1, { 0.000f,  0.000f,  0.000f}, 180.0f, 0.00f); // root
    setB( 1,  0, { 0.000f,  0.760f, -0.440f},  70.0f, 0.35f); // pelvis
    setB( 2,  1, { 0.000f,  0.020f,  0.300f},  50.0f, 0.65f); // spine0
    setB( 3,  2, { 0.000f,  0.020f,  0.300f},  50.0f, 0.75f); // spine1
    setB( 4,  3, { 0.000f,  0.020f,  0.280f},  50.0f, 0.85f); // chest
    setB( 5,  4, { 0.000f,  0.100f,  0.180f},  60.0f, 1.05f); // neck0
    setB( 6,  5, { 0.000f,  0.090f,  0.160f},  60.0f, 1.15f); // neck1
    setB( 7,  6, { 0.000f,  0.060f,  0.160f},  65.0f, 1.30f); // head
    setB( 8,  7, { 0.000f, -0.070f,  0.110f},  55.0f, 1.35f); // jaw

    // 4-segment inertial tail chain (9..12)
    setB( 9,  1, { 0.000f,  0.020f, -0.180f},  75.0f, 1.25f);
    setB(10,  9, { 0.000f, -0.050f, -0.220f},  75.0f, 1.35f);
    setB(11, 10, { 0.000f, -0.060f, -0.220f},  75.0f, 1.45f);
    setB(12, 11, { 0.000f, -0.060f, -0.200f},  75.0f, 1.50f);

    // Front-Left limb (13..16)
    setB(13,  4, { 0.220f, -0.060f,  0.020f}, 135.0f, 0.75f);
    setB(14, 13, { 0.000f, -0.370f, -0.030f}, 140.0f, 0.85f);
    setB(15, 14, { 0.000f, -0.330f,  0.040f},  85.0f, 0.90f);
    setB(16, 15, { 0.000f, -0.030f,  0.090f},  65.0f, 0.95f);

    // Front-Right limb (17..20)
    setB(17,  4, {-0.220f, -0.060f,  0.020f}, 135.0f, 0.75f);
    setB(18, 17, { 0.000f, -0.370f, -0.030f}, 140.0f, 0.85f);
    setB(19, 18, { 0.000f, -0.330f,  0.040f},  85.0f, 0.90f);
    setB(20, 19, { 0.000f, -0.030f,  0.090f},  65.0f, 0.95f);

    // Back-Left limb (21..24)
    setB(21,  1, { 0.220f, -0.040f,  0.000f}, 135.0f, 0.75f);
    setB(22, 21, { 0.000f, -0.360f, -0.060f}, 140.0f, 0.85f);
    setB(23, 22, { 0.000f, -0.310f,  0.050f},  85.0f, 0.90f);
    setB(24, 23, { 0.000f, -0.030f,  0.090f},  65.0f, 0.95f);

    // Back-Right limb (25..28)
    setB(25,  1, {-0.220f, -0.040f,  0.000f}, 135.0f, 0.75f);
    setB(26, 25, { 0.000f, -0.360f, -0.060f}, 140.0f, 0.85f);
    setB(27, 26, { 0.000f, -0.310f,  0.050f},  85.0f, 0.90f);
    setB(28, 27, { 0.000f, -0.030f,  0.090f},  65.0f, 0.95f);

    // 4 scapula / hip helper bones (29..32)
    setB(29,  4, { 0.200f,  0.040f,  0.010f},  75.0f, 0.50f, true);
    setB(30,  4, {-0.200f,  0.040f,  0.010f},  75.0f, 0.50f, true);
    setB(31,  1, { 0.200f,  0.040f,  0.000f},  75.0f, 0.50f, true);
    setB(32,  1, {-0.200f,  0.040f,  0.000f},  75.0f, 0.50f, true);

    // 7 secondary ear / dorsal sensor bones (33..39)
    setB(33,  7, { 0.090f,  0.090f, -0.040f},  65.0f, 1.30f);
    setB(34, 33, { 0.040f,  0.080f, -0.030f},  65.0f, 1.40f);
    setB(35,  7, {-0.090f,  0.090f, -0.040f},  65.0f, 1.30f);
    setB(36, 35, {-0.040f,  0.080f, -0.030f},  65.0f, 1.40f);
    setB(37,  2, { 0.000f,  0.140f,  0.000f},  55.0f, 0.80f);
    setB(38,  3, { 0.000f,  0.150f,  0.000f},  55.0f, 0.80f);
    setB(39,  4, { 0.000f,  0.160f,  0.000f},  55.0f, 0.80f);

    rig.helperCount = 4u;
    rig.helperDrivers[0] = {29, 13, -1, ae::anim::HelperDriverKind::PauldronFollow, 0.45f, {0, 0, 1}};
    rig.helperDrivers[1] = {30, 17, -1, ae::anim::HelperDriverKind::PauldronFollow, 0.45f, {0, 0, 1}};
    rig.helperDrivers[2] = {31, 21, -1, ae::anim::HelperDriverKind::PauldronFollow, 0.45f, {0, 0, 1}};
    rig.helperDrivers[3] = {32, 25, -1, ae::anim::HelperDriverKind::PauldronFollow, 0.45f, {0, 0, 1}};

    rig.finalizeHierarchy();
    return rig;
}

RigTopology64 RigTopology64::reverseJointMech48(float s) noexcept {
    RigTopology64 rig{};
    rig.count      = 48u;
    rig.rootBone   = 0;
    rig.pelvisBone = 1;
    rig.spineBone  = 2;
    rig.chestBone  = 4;
    rig.headBone   = 6;

    auto setB = [&](uint32_t idx, int16_t par, Vec3 pos, float maxDeg, float w, bool helper = false) {
        rig.parent[idx]           = par;
        rig.bindLocalPos[idx]     = pos * s;
        rig.maxJointAngleRad[idx] = maxDeg * kDeg2Rad;
        rig.inertiaWeight[idx]    = w;
        rig.isHelper[idx]         = helper ? 1u : 0u;
    };

    // Core chassis & sensor turret (0..6)
    setB( 0, -1, { 0.000f,  0.000f,  0.000f}, 180.0f, 0.00f); // root
    setB( 1,  0, { 0.000f,  1.180f,  0.000f},  70.0f, 0.30f); // chassis_pelvis
    setB( 2,  1, { 0.000f,  0.160f,  0.000f},  60.0f, 0.55f); // turret_waist
    setB( 3,  2, { 0.000f,  0.220f,  0.000f},  55.0f, 0.75f); // torso_core
    setB( 4,  3, { 0.000f,  0.200f,  0.030f},  55.0f, 0.85f); // upper_hull
    setB( 5,  4, { 0.000f,  0.140f,  0.040f},  60.0f, 1.05f); // sensor_neck
    setB( 6,  5, { 0.000f,  0.100f,  0.060f},  65.0f, 1.25f); // sensor_head

    // Left 3-Link Reverse-Joint Leg (7..13): hip(7) -> femur(8, +Z) -> tibia(9, -Z reverse knee) -> ankle(10)
    setB( 7,  1, { 0.250f, -0.020f,  0.000f}, 140.0f, 0.65f); // leg_L_hip
    setB( 8,  7, { 0.000f, -0.360f,  0.200f}, 145.0f, 0.75f); // leg_L_femur_knee
    setB( 9,  8, { 0.000f, -0.420f, -0.260f}, 145.0f, 0.85f); // leg_L_tibia_hock
    setB(10,  9, { 0.000f, -0.320f,  0.080f},  90.0f, 0.90f); // leg_L_ankle
    setB(11, 10, { 0.000f, -0.040f,  0.160f},  65.0f, 0.95f); // leg_L_toe_front
    setB(12, 10, { 0.000f, -0.040f, -0.130f},  65.0f, 0.95f); // leg_L_toe_rear
    setB(13,  8, { 0.000f, -0.180f, -0.100f},  85.0f, 0.50f, true); // leg_L_damper_helper

    // Right 3-Link Reverse-Joint Leg (14..20)
    setB(14,  1, {-0.250f, -0.020f,  0.000f}, 140.0f, 0.65f); // leg_R_hip
    setB(15, 14, { 0.000f, -0.360f,  0.200f}, 145.0f, 0.75f); // leg_R_femur_knee
    setB(16, 15, { 0.000f, -0.420f, -0.260f}, 145.0f, 0.85f); // leg_R_tibia_hock
    setB(17, 16, { 0.000f, -0.320f,  0.080f},  90.0f, 0.90f); // leg_R_ankle
    setB(18, 17, { 0.000f, -0.040f,  0.160f},  65.0f, 0.95f); // leg_R_toe_front
    setB(19, 17, { 0.000f, -0.040f, -0.130f},  65.0f, 0.95f); // leg_R_toe_rear
    setB(20, 15, { 0.000f, -0.180f, -0.100f},  85.0f, 0.50f, true); // leg_R_damper_helper

    // Left Manipulator Arm (21..26)
    setB(21,  4, { 0.300f,  0.060f,  0.000f},  75.0f, 0.85f);
    setB(22, 21, { 0.140f, -0.060f,  0.020f}, 150.0f, 1.00f);
    setB(23, 22, { 0.000f, -0.340f,  0.040f}, 145.0f, 1.15f);
    setB(24, 23, { 0.000f, -0.280f,  0.060f},  95.0f, 1.25f);
    setB(25, 24, { 0.040f, -0.080f,  0.050f},  70.0f, 1.35f);
    setB(26, 24, {-0.040f, -0.080f,  0.050f},  70.0f, 1.35f);

    // Right Manipulator Arm (27..32)
    setB(27,  4, {-0.300f,  0.060f,  0.000f},  75.0f, 0.85f);
    setB(28, 27, {-0.140f, -0.060f,  0.020f}, 150.0f, 1.00f);
    setB(29, 28, { 0.000f, -0.340f,  0.040f}, 145.0f, 1.15f);
    setB(30, 29, { 0.000f, -0.280f,  0.060f},  95.0f, 1.25f);
    setB(31, 30, {-0.040f, -0.080f,  0.050f},  70.0f, 1.35f);
    setB(32, 30, { 0.040f, -0.080f,  0.050f},  70.0f, 1.35f);

    // Dorsal Stabilizer / Antenna Inertial Chains (33..40)
    setB(33,  4, { 0.160f,  0.180f, -0.180f},  80.0f, 1.25f);
    setB(34, 33, { 0.020f,  0.160f, -0.100f},  80.0f, 1.35f);
    setB(35, 34, { 0.020f,  0.160f, -0.080f},  80.0f, 1.45f);
    setB(36, 35, { 0.010f,  0.140f, -0.060f},  80.0f, 1.50f);

    setB(37,  4, {-0.160f,  0.180f, -0.180f},  80.0f, 1.25f);
    setB(38, 37, {-0.020f,  0.160f, -0.100f},  80.0f, 1.35f);
    setB(39, 38, {-0.020f,  0.160f, -0.080f},  80.0f, 1.45f);
    setB(40, 39, {-0.010f,  0.140f, -0.060f},  80.0f, 1.50f);

    // 7 Concentric Armor / Actuator Helpers (41..47)
    setB(41, 21, { 0.120f,  0.060f,  0.000f},  85.0f, 0.50f, true);
    setB(42, 27, {-0.120f,  0.060f,  0.000f},  85.0f, 0.50f, true);
    setB(43,  1, { 0.180f, -0.060f,  0.140f},  75.0f, 0.50f, true);
    setB(44,  1, {-0.180f, -0.060f,  0.140f},  75.0f, 0.50f, true);
    setB(45,  3, { 0.000f,  0.080f, -0.220f},  70.0f, 0.50f, true);
    setB(46,  9, { 0.000f, -0.140f,  0.040f},  70.0f, 0.50f, true);
    setB(47, 16, { 0.000f, -0.140f,  0.040f},  70.0f, 0.50f, true);

    rig.helperCount = 4u;
    rig.helperDrivers[0] = {41, 22, -1, ae::anim::HelperDriverKind::PauldronFollow, 0.50f, {0, 0, 1}};
    rig.helperDrivers[1] = {42, 28, -1, ae::anim::HelperDriverKind::PauldronFollow, 0.50f, {0, 0, 1}};
    rig.helperDrivers[2] = {43,  7, -1, ae::anim::HelperDriverKind::PauldronFollow, 0.45f, {1, 0, 0}};
    rig.helperDrivers[3] = {44, 14, -1, ae::anim::HelperDriverKind::PauldronFollow, 0.45f, {1, 0, 0}};

    rig.finalizeHierarchy();
    return rig;
}

// =============================================================================
// 2. Inertializer64 (Generalized C2 Quintic Hermite)
// =============================================================================
void QuinticHermite3::init(const Vec3& posOff, const Vec3& velOff, float blendDuration,
                           bool clampVelocity) noexcept {
    if (!isFiniteF32(blendDuration) || blendDuration <= 0.0f) {
        x0 = {};
        v0 = {};
        T  = 0.0f;
        return;
    }
    x0 = isFiniteVec3(posOff) ? posOff : Vec3{};
    T  = blendDuration;
    const Vec3 safeVel = isFiniteVec3(velOff) ? velOff : Vec3{};
    if (clampVelocity) {
        const float maxV = (length(x0) * 6.0f) / T + 12.0f;
        const float vLen = length(safeVel);
        v0 = (vLen > maxV && vLen > 1e-6f) ? (safeVel * (maxV / vLen)) : safeVel;
    } else {
        v0 = safeVel;
    }
}

Vec3 QuinticHermite3::eval(float t) const noexcept {
    if (T <= 0.0f || t >= T) return {0.0f, 0.0f, 0.0f};
    const float u  = clamp01(t / T);
    const float u2 = u * u;
    const float u3 = u2 * u;
    const float u4 = u3 * u;
    const float u5 = u4 * u;
    const float h0 = 1.0f - 10.0f * u3 + 15.0f * u4 - 6.0f * u5;
    const float h1 = u - 6.0f * u3 + 8.0f * u4 - 3.0f * u5;
    return x0 * h0 + v0 * (T * h1);
}

void Inertializer64::trigger(const Pose64& srcPrev, const Pose64& srcCurr,
                             const Pose64& dstCurr, const Pose64& dstNext,
                             float dt, float blendDuration, bool clampVelocity) noexcept {
    if (!isFiniteF32(blendDuration) || blendDuration <= 0.0f) {
        active      = false;
        elapsed     = 0.0f;
        maxDuration = 0.0f;
        boneCount   = 0u;
        return;
    }
    active      = true;
    elapsed     = 0.0f;
    maxDuration = blendDuration;
    boneCount   = std::min<uint32_t>({srcCurr.count, dstCurr.count, kMaxBones});
    const float invDt = (isFiniteF32(dt) && dt > 1e-6f) ? (1.0f / dt) : 0.0f;

    for (uint32_t i = 0u; i < boneCount; ++i) {
        const Vec3 x0   = srcCurr.local[i].t - dstCurr.local[i].t;
        const Vec3 vSrc = (srcCurr.local[i].t - srcPrev.local[i].t) * invDt;
        const Vec3 vDst = (dstNext.local[i].t - dstCurr.local[i].t) * invDt;
        posOff[i].init(x0, vSrc - vDst, maxDuration, clampVelocity);

        Quat dqDst = Quat::normalize(dstNext.local[i].r * dstCurr.local[i].r.conjugate());
        if (dqDst.w < 0.0f) dqDst = -dqDst;
        const Quat dstPrev = Quat::normalize(dqDst.conjugate() * dstCurr.local[i].r);

        Quat qOff0 = Quat::normalize(srcCurr.local[i].r * dstCurr.local[i].r.conjugate());
        if (qOff0.w < 0.0f) qOff0 = -qOff0;
        Quat qOffM1 = Quat::normalize(srcPrev.local[i].r * dstPrev.conjugate());
        if (dot(qOffM1, qOff0) < 0.0f) qOffM1 = -qOffM1;

        const Vec3 r0  = quatLog(qOff0);
        const Vec3 rM1 = quatLog(qOffM1);
        rotOff[i].init(r0, (r0 - rM1) * invDt, maxDuration, clampVelocity);
    }
}

void Inertializer64::apply(Pose64& dstPose, float dt) noexcept {
    if (!active) return;
    if (maxDuration <= 0.0f) {
        active = false;
        return;
    }
    elapsed += dt;
    if (elapsed >= maxDuration) {
        active = false;
        return;
    }
    const uint32_t n = std::min<uint32_t>(boneCount, dstPose.count);
    for (uint32_t i = 0u; i < n; ++i) {
        dstPose.local[i].t += posOff[i].eval(elapsed);
        const Vec3 dr = rotOff[i].eval(elapsed);
        if (lengthSq(dr) > 1e-12f) {
            dstPose.local[i].r = Quat::normalize(quatExp(dr) * dstPose.local[i].r);
        }
    }
}

// =============================================================================
// 3. IContactQuery Multi-Layer Support Selection
// =============================================================================
// Select the walkable support surface (normal.y >= minNormalY) inside [refY - maxDrop, refY + maxStepUp]
// that minimizes |y - refY| (A022, A023). Ties within 1e-4 m deterministically prefer higher y then lower bodyId.
namespace {

SurfaceContact pickBestSupport(const SurfaceContact* hits, uint32_t n,
                               float refY, float yTop, float yBottom,
                               float minNormalY) noexcept {
    SurfaceContact best{};
    float bestAbsDy = 1e30f;
    for (uint32_t i = 0u; i < n; ++i) {
        const auto& h = hits[i];
        if (!h.hit) continue;
        if (h.normal.y < minNormalY) continue;
        if (h.point.y > yTop + 1e-3f || h.point.y < yBottom - 1e-3f) continue;
        const float absDy = detAbs(h.point.y - refY);
        const bool closer = (!best.hit) ||
                            (absDy < bestAbsDy - 1e-4f) ||
                            (detAbs(absDy - bestAbsDy) <= 1e-4f &&
                             (h.point.y > best.point.y + 1e-5f ||
                              (detAbs(h.point.y - best.point.y) <= 1e-5f && h.bodyId < best.bodyId)));
        if (closer) {
            best      = h;
            bestAbsDy = absDy;
        }
    }
    return best;
}

#if defined(__GNUC__) || defined(__clang__)
__attribute__((noinline))
#endif
SurfaceContact selectSupportNearWide(const IContactQuery& q,
                                     float x, float z, float refY,
                                     float yTop, float yBottom,
                                     float minNormalY,
                                     bool* outOverflowed) noexcept {
    constexpr uint32_t kWideHits = 64u;
    SurfaceContact wideHits[kWideHits];
    const uint32_t nWide = q.queryVerticalSupports(x, z, yTop, yBottom, wideHits, kWideHits);
    if (outOverflowed) *outOverflowed = (nWide >= kWideHits);
    return pickBestSupport(wideHits, nWide, refY, yTop, yBottom, minNormalY);
}

} // namespace

SurfaceContact IContactQuery::selectSupportNearFiltered(float x, float z, float refY,
                                                        float maxStepUp, float maxDrop,
                                                        float minNormalY,
                                                        bool* outOverflowed) const noexcept {
    constexpr uint32_t kFastHits = 4u;
    const float yTop    = refY + maxStepUp;
    const float yBottom = refY - maxDrop;

    SurfaceContact fastHits[kFastHits];
    const uint32_t nFast = queryVerticalSupports(x, z, yTop, yBottom, fastHits, kFastHits);
    if (nFast < kFastHits) {
        if (outOverflowed) *outOverflowed = false;
        return pickBestSupport(fastHits, nFast, refY, yTop, yBottom, minNormalY);
    }
    return selectSupportNearWide(*this, x, z, refY, yTop, yBottom, minNormalY, outOverflowed);
}

SurfaceContact IContactQuery::selectSupportNear(float x, float z, float refY,
                                                float maxStepUp, float maxDrop,
                                                float minNormalY) const noexcept {
    return selectSupportNearFiltered(x, z, refY, maxStepUp, maxDrop, minNormalY, nullptr);
}

// =============================================================================
// 4. BalanceCoMController (Exact Local Centripetal Banking + Weight Shift)
// =============================================================================
void BalanceCoMController::reset() noexcept {
    bankSpring.reset(0.0f, 0.0f);
    pitchSpring.reset(0.0f, 0.0f);
    vertSpring.reset(0.0f, 0.0f);
    shiftSpring.reset({}, {});
    prevLocalVel = {};
    initialized = false;
}

BalanceCoMOutput BalanceCoMController::update(const Vec3& worldVel, const Quat& rootRot,
                                              float yawRateRadSec,
                                              const Vec3& supportCentroidLocal,
                                              float groundImpactDeltaVy,
                                              float dt) noexcept {
    BalanceCoMOutput out{};
    const Quat invRoot = rootRot.conjugate();
    const Vec3 localVel = invRoot.rotate(worldVel);
    if (!initialized) {
        prevLocalVel = localVel;
        initialized = true;
    }

    const float invDt = (dt > 1e-5f) ? (1.0f / dt) : 0.0f;
    // Exact kinematics in moving actor frame: a_eff = d(v_local)/dt + (omega x v_local)
    // In RH (+Y up, +Z forward, +X left): omega = (0, yawRate, 0) => omega x v_local = (yawRate * v_z, 0, -yawRate * v_x)
    const float dvx = (localVel.x - prevLocalVel.x) * invDt;
    const float dvz = (localVel.z - prevLocalVel.z) * invDt;
    const float aLat = dvx + yawRateRadSec * localVel.z;
    const float aFwd = dvz - yawRateRadSec * localVel.x;
    prevLocalVel = localVel;

    const float maxBankRad  = maxBankDeg * kDeg2Rad;
    const float maxPitchRad = maxPitchDeg * kDeg2Rad;
    const float rawBank  = (aLat == 0.0f) ? 0.0f : clampf(detAtan2(aLat, kGravityMps2), -maxBankRad, maxBankRad);
    const float rawPitch = (aFwd == 0.0f) ? 0.0f : clampf(detAtan2(aFwd, kGravityMps2), -maxPitchRad, maxPitchRad);

    out.targetBankRad = rawBank;
    out.bankAngleRad  = bankSpring.step(rawBank, bankOmega, dt);
    out.pitchAngleRad = pitchSpring.step(rawPitch, bankOmega, dt);

    // Scale pelvis travel bounds by rigScaleM (default 1.0f for 0.96 m biped pelvis) (A031)
    const float scale = (isFiniteF32(rigScaleM) && rigScaleM > 1e-3f) ? rigScaleM : 1.0f;

    // Inject landing/foot-strike vertical impulse into pelvis vertical compression spring
    if (detAbs(groundImpactDeltaVy) > 1e-4f) {
        vertSpring.v -= clampf(groundImpactDeltaVy * 0.45f, -3.5f * scale, 3.5f * scale);
    }
    const float vertOff = clampf(vertSpring.step(0.0f, verticalOmega, dt), -0.18f * scale, 0.10f * scale);
    out.verticalVelMps = vertSpring.v;

    // Weight shift toward support foot centroid in XZ
    const float maxShiftXZ = 0.14f * scale;
    const Vec3 desiredShift{
        clampf(supportCentroidLocal.x * weightShiftGain, -maxShiftXZ, maxShiftXZ),
        0.0f,
        clampf(supportCentroidLocal.z * weightShiftGain, -maxShiftXZ, maxShiftXZ)
    };
    const Vec3 smoothedShift = shiftSpring.step(desiredShift, shiftOmega, dt);
    out.pelvisShiftLocal = {smoothedShift.x, vertOff, smoothedShift.z};
    return out;
}

// =============================================================================
// 5. MultiLinkIK (2-Bone Analytical + 4-Iteration Constrained FABRIK)
// =============================================================================
namespace {

AE_ANIM_FORCEINLINE float solveTwoBoneIK64Core(const RigTopology64& rig, Pose64& localPose, WorldPose64& wp,
                                               int16_t bUpper, int16_t bLower, int16_t bEnd,
                                               const Vec3& targetEndWorld, const Vec3& poleHintWorld,
                                               const Vec3& groundNormal, float ankleRollRad,
                                               const LimbGaitState* cached) noexcept {
    const uint32_t u = static_cast<uint32_t>(bUpper);
    const uint32_t l = static_cast<uint32_t>(bLower);
    const uint32_t e = static_cast<uint32_t>(bEnd);

    const Vec3 hipPos = wp.pos[u];
    const Vec3& lt = localPose.local[l].t;
    const Vec3& et = localPose.local[e].t;
    const bool useCachedU = (cached != nullptr &&
                             lt.x == rig.bindLocalPos[l].x &&
                             lt.y == rig.bindLocalPos[l].y &&
                             lt.z == rig.bindLocalPos[l].z);
    const bool useCachedL = (cached != nullptr &&
                             et.x == rig.bindLocalPos[e].x &&
                             et.y == rig.bindLocalPos[e].y &&
                             et.z == rig.bindLocalPos[e].z);
    const float L1 = useCachedU ? cached->segLen[0] : length(lt);
    const float L2 = useCachedL ? cached->segLen[1] : length(et);
    const Vec3 toTarget = targetEndWorld - hipPos;
    const float dist = length(toTarget);

    const float maxReach = (L1 + L2) * 0.9995f;
    const float minReach = std::max(detAbs(L1 - L2) + 0.03f, (L1 + L2) * 0.20f);
    const float d = clampf(dist, minReach, maxReach);
    const Vec3 dir = (dist > 1e-6f) ? (toTarget * (1.0f / dist)) : Vec3{0.0f, -1.0f, 0.0f};

    const float cosA = clampf((L1 * L1 + d * d - L2 * L2) / std::max(2.0f * L1 * d, 1e-6f), -1.0f, 1.0f);
    const float sinA = detSqrt(std::max(0.0f, 1.0f - cosA * cosA));

    Vec3 bendAxis = cross(dir, poleHintWorld);
    if (lengthSq(bendAxis) < 1e-6f) bendAxis = cross(dir, {1.0f, 0.0f, 0.0f});
    bendAxis = normalize(bendAxis);
    const Vec3 poleOrtho = normalize(cross(bendAxis, dir));

    const Vec3 kneeTarget = hipPos + (dir * cosA + poleOrtho * sinA) * L1;

    const int16_t parUpper = rig.parent[u];
    const Quat parRot = (parUpper >= 0) ? wp.rot[static_cast<uint32_t>(parUpper)] : Quat::identity();

    // Align upper bone from bind child direction to desired knee direction (zero twist drift)
    const Vec3 bindDirU = useCachedU ? cached->segBindDir[0]
                                     : ((L1 > 1e-12f) ? (lt / L1) : Vec3{0.0f, 1.0f, 0.0f});
    const bool parIsId  = isNearIdentityQuat(parRot);
    const Vec3 curUpperDir = parIsId ? bindDirU : parRot.rotate(bindDirU);
    const Vec3 desUpperDir = normalize(kneeTarget - hipPos);
    const Quat deltaU = fromUnitToUnit(curUpperDir, desUpperDir);
    const Quat newUpperWorld = parIsId ? deltaU : Quat::normalize(deltaU * parRot);
    localPose.local[u].r = parIsId ? newUpperWorld : Quat::normalize(parRot.conjugate() * newUpperWorld);

    wp.rot[u] = newUpperWorld;
    wp.pos[l] = wp.pos[u] + wp.rot[u].rotate(lt);

    // Align lower bone to targetEndWorld
    const Vec3 bindDirL = useCachedL ? cached->segBindDir[1]
                                     : ((L2 > 1e-12f) ? (et / L2) : Vec3{0.0f, 1.0f, 0.0f});
    const Vec3 curLowerDir = wp.rot[u].rotate(bindDirL);
    const Vec3 desLowerDir = normalize(targetEndWorld - wp.pos[l]);
    const Quat newLowerWorld = Quat::normalize(fromUnitToUnit(curLowerDir, desLowerDir) * wp.rot[u]);
    localPose.local[l].r = Quat::normalize(wp.rot[u].conjugate() * newLowerWorld);

    wp.rot[l] = newLowerWorld;
    wp.pos[e] = wp.pos[l] + wp.rot[l].rotate(et);

    // Conform end-effector orientation to groundNormal + optional heel/toe pitch roll
    const Quat rootRot = wp.rot[static_cast<uint32_t>(rig.rootBone)];
    const Quat slopeTilt = (groundNormal.y > 0.99999f)
                               ? Quat::identity()
                               : fromUnitToUnit({0.0f, 1.0f, 0.0f}, normalize(groundNormal));
    Quat desEndWorld = isNearIdentityQuat(slopeTilt) ? rootRot : Quat::normalize(slopeTilt * rootRot);
    if (detAbs(ankleRollRad) > 1e-5f) {
        desEndWorld = Quat::normalize(desEndWorld * quatFromAxisX(ankleRollRad));
    }
    localPose.local[e].r = Quat::normalize(wp.rot[l].conjugate() * desEndWorld);
    wp.rot[e] = desEndWorld;

    return length(wp.pos[e] - targetEndWorld) * 1000.0f;
}

} // namespace

float solveTwoBoneIK64(const RigTopology64& rig, Pose64& localPose, WorldPose64& wp,
                       int16_t bUpper, int16_t bLower, int16_t bEnd,
                       const Vec3& targetEndWorld, const Vec3& poleHintWorld,
                       const Vec3& groundNormal, float ankleRollRad) noexcept {
    return solveTwoBoneIK64Core(rig, localPose, wp, bUpper, bLower, bEnd,
                                targetEndWorld, poleHintWorld, groundNormal, ankleRollRad, nullptr);
}

float solveConstrainedFABRIK64(const RigTopology64& rig, Pose64& localPose, WorldPose64& wp,
                               const LimbChainConfig& cfg,
                               const Vec3& targetEndWorld, const Vec3& poleHintWorld,
                               const Vec3& groundNormal, bool exactEndLock,
                               float ankleRollRad) noexcept {
    const uint32_t n = std::min<uint32_t>(cfg.boneCount, kMaxLimbChainBones);
    if (n < 3u) return 0.0f;
    if (n == 3u) {
        return solveTwoBoneIK64(rig, localPose, wp,
                                cfg.bones[0], cfg.bones[1], cfg.bones[2],
                                targetEndWorld, poleHintWorld, groundNormal, ankleRollRad);
    }

    const uint32_t M = n - 1u; // Number of segments
    std::array<Vec3, kMaxLimbChainBones> p{};
    std::array<float, kMaxLimbChainBones> L{};
    float totalL = 0.0f;

    const uint32_t b0 = static_cast<uint32_t>(cfg.bones[0]);
    const int16_t par0 = rig.parent[b0];
    const Quat par0Rot = (par0 >= 0) ? wp.rot[static_cast<uint32_t>(par0)] : Quat::identity();

    // Seed from bind-oriented joint chain rotated by parent frame (deterministic, preserves reverse-joint zig-zag!)
    p[0] = wp.pos[b0];
    for (uint32_t k = 0u; k < M; ++k) {
        const uint32_t childIdx = static_cast<uint32_t>(cfg.bones[k + 1u]);
        const Vec3 bindStep = rig.bindLocalPos[childIdx];
        L[k] = length(bindStep);
        totalL += L[k];
        p[k + 1u] = p[k] + par0Rot.rotate(bindStep);
    }

    // Clamp target within safe chain reach
    Vec3 effTarget = targetEndWorld;
    const Vec3 rootToTgt = effTarget - p[0];
    const float dist = length(rootToTgt);
    const float maxR = totalL * 0.9992f;
    if (dist > maxR && dist > 1e-6f) {
        effTarget = p[0] + rootToTgt * (maxR / dist);
    }

    const Vec3 poleUnit = normalize(poleHintWorld);
    const Vec3 rootRefDir = normalize(p[1] - p[0]);

    // Deterministic 4-iteration constrained FABRIK
    constexpr int kFabrikIters = 4;
    for (int iter = 0; iter < kFabrikIters; ++iter) {
        // Backward pass: end -> root
        p[M] = effTarget;
        for (int k = static_cast<int>(M) - 1; k >= 0; --k) {
            const uint32_t uk = static_cast<uint32_t>(k);
            Vec3 d = p[uk] - p[uk + 1u];
            const float dl = length(d);
            d = (dl > 1e-6f) ? (d * (1.0f / dl)) : Vec3{0.0f, 1.0f, 0.0f};
            p[uk] = p[uk + 1u] + d * L[uk];
        }

        // Forward pass: root -> end with per-joint cone & initial reverse-joint plane bias
        p[0] = wp.pos[b0];
        for (uint32_t k = 0u; k < M; ++k) {
            Vec3 d = p[k + 1u] - p[k];
            const float dl = length(d);
            d = (dl > 1e-6f) ? (d * (1.0f / dl)) : Vec3{0.0f, -1.0f, 0.0f};

            // Shape reverse-joint knee/hock silhouette on pass 0 without perturbing final convergence
            if (iter == 0 && cfg.reverseJoint && M >= 3u) {
                if (k == 0u)      d = normalize(d + poleUnit * 0.08f);
                else if (k == 1u) d = normalize(d - poleUnit * 0.10f);
            }

            const Vec3 refDir = (k == 0u) ? rootRefDir : normalize(p[k] - p[k - 1u]);
            d = clampDirToCone(d, refDir, cfg.maxConeAngleRad);
            p[k + 1u] = p[k] + d * L[k];
        }
    }

    // Exact analytical 2-link closure on final two links when stance foot lock is active (<= 0.001 mm)
    if (exactEndLock && M >= 2u) {
        const float L1 = L[M - 2u];
        const float L2 = L[M - 1u];
        const float minSubReach = detAbs(L1 - L2) + 0.005f;
        const float maxSubReach = (L1 + L2) * 0.9996f;
        // For 3-link chains (M==3), guarantee dist(p[1], effTarget) lies strictly inside [minSubReach, maxSubReach]
        // by intersecting sphere(p[0], L[0]) with sphere(effTarget, desiredSub) along poleUnit!
        if (M == 3u) {
            const float curSub = length(effTarget - p[1]);
            if (curSub < minSubReach || curSub > maxSubReach) {
                const Vec3 toT0 = effTarget - p[0];
                const float d0  = length(toT0);
                if (d0 > 1e-5f) {
                    const float lo = std::max(detAbs(d0 - L[0]) + 1e-5f, minSubReach);
                    const float hi = std::min(d0 + L[0] - 1e-5f, maxSubReach);
                    if (lo <= hi) {
                        const float desiredSub = clampf(curSub, lo, hi);
                        const float cB = clampf((L[0] * L[0] + d0 * d0 - desiredSub * desiredSub) / std::max(2.0f * L[0] * d0, 1e-6f), -1.0f, 1.0f);
                        const float sB = detSqrt(std::max(0.0f, 1.0f - cB * cB));
                        const Vec3 dir0 = toT0 * (1.0f / d0);
                        Vec3 pHint = poleUnit - dir0 * dot(poleUnit, dir0);
                        if (lengthSq(pHint) < 1e-6f) pHint = cross(dir0, {1.0f, 0.0f, 0.0f});
                        pHint = normalize(pHint);
                        p[1] = p[0] + (dir0 * cB + pHint * sB) * L[0];
                    }
                }
            }
        }
        const Vec3 baseP = p[M - 2u];
        const Vec3 toT = effTarget - baseP;
        const float dt = length(toT);
        if (dt > detAbs(L1 - L2) + 1e-4f && dt < (L1 + L2) * 0.9999f) {
            const Vec3 dir = toT * (1.0f / dt);
            const float cA = clampf((L1 * L1 + dt * dt - L2 * L2) / std::max(2.0f * L1 * dt, 1e-6f), -1.0f, 1.0f);
            const float sA = detSqrt(std::max(0.0f, 1.0f - cA * cA));
            Vec3 curMid = p[M - 1u] - baseP;
            Vec3 poleProj = curMid - dir * dot(curMid, dir);
            if (lengthSq(poleProj) < 1e-7f) {
                poleProj = (cfg.reverseJoint ? -poleUnit : poleUnit);
                poleProj = poleProj - dir * dot(poleProj, dir);
            }
            const Vec3 poleO = normalize(poleProj);
            p[M - 1u] = baseP + (dir * cA + poleO * sA) * L1;
            p[M]      = effTarget;
        }
    }

    // Convert solved joint positions p[0..M] back to exact length-preserving local quaternions
    Quat curParRot = par0Rot;
    wp.pos[b0] = p[0];
    for (uint32_t k = 0u; k < M; ++k) {
        const uint32_t bCur  = static_cast<uint32_t>(cfg.bones[k]);
        const uint32_t bNext = static_cast<uint32_t>(cfg.bones[k + 1u]);
        const Vec3 bindDir = normalize(localPose.local[bNext].t);
        const Vec3 curDir  = curParRot.rotate(bindDir);
        const Vec3 desDir  = normalize(p[k + 1u] - p[k]);
        const Quat newWorldRot = Quat::normalize(fromUnitToUnit(curDir, desDir) * curParRot);
        localPose.local[bCur].r = Quat::normalize(curParRot.conjugate() * newWorldRot);
        wp.rot[bCur]  = newWorldRot;
        wp.pos[bNext] = wp.pos[bCur] + newWorldRot.rotate(localPose.local[bNext].t);
        curParRot = newWorldRot;
    }

    // Align end-effector foot/ankle to groundNormal + optional heel/toe pitch
    const uint32_t bEnd = static_cast<uint32_t>(cfg.bones[M]);
    const Quat rootRot = wp.rot[static_cast<uint32_t>(rig.rootBone)];
    const Quat slopeTilt = (groundNormal.y > 0.99999f)
                               ? Quat::identity()
                               : fromUnitToUnit({0.0f, 1.0f, 0.0f}, normalize(groundNormal));
    Quat desEndWorld = isNearIdentityQuat(slopeTilt) ? rootRot : Quat::normalize(slopeTilt * rootRot);
    if (detAbs(ankleRollRad) > 1e-5f) {
        desEndWorld = Quat::normalize(desEndWorld * quatFromAxisX(ankleRollRad));
    }
    localPose.local[bEnd].r = Quat::normalize(curParRot.conjugate() * desEndWorld);
    wp.rot[bEnd] = desEndWorld;

    return length(wp.pos[bEnd] - targetEndWorld) * 1000.0f;
}

// =============================================================================
// 6. TrajectoryTaskSolver (Zero-Keyframe Action/Strike Arc)
// =============================================================================
void TrajectoryTaskSolver::launch(const TrajectoryTaskDesc& taskDesc, const Vec3& neutralEndLocalPos) noexcept {
    desc              = taskDesc;
    active            = true;
    phase             = TrajectoryPhase::Anticipation;
    elapsed           = 0.0f;
    neutralEndLocal   = neutralEndLocalPos;
    prevEndLocal      = neutralEndLocalPos;
    endVelLocal       = {};
    followInitialized = false;
}

void TrajectoryTaskSolver::stepAndApply(const RigTopology64& rig, Pose64& localPose, WorldPose64& wp,
                                        const Vec3& rootPos, const Quat& rootRot, float dt) noexcept {
    if (!active || desc.boneCount < 3u || desc.boneCount > kMaxTaskBones) return;
    if (!isFiniteF32(dt) || dt < 0.0f) return;

    elapsed += dt;
    const float Tw = (isFiniteF32(desc.windupSec)   && desc.windupSec   > 0.0f) ? desc.windupSec   : 0.0f;
    const float Ta = (isFiniteF32(desc.activeSec)   && desc.activeSec   > 0.0f) ? desc.activeSec   : 0.0f;
    const float Tr = (isFiniteF32(desc.recoverySec) && desc.recoverySec > 0.0f) ? desc.recoverySec : 0.0f;
    const float totalT = Tw + Ta + Tr;
    if (totalT <= 0.0f) {
        active = false;
        phase  = TrajectoryPhase::Idle;
        return;
    }

    // Anticipation counter-position: 0.28 * opposite of primary strike vector
    const Vec3 arcVec = desc.arcLocal[2] - desc.arcLocal[0];
    const Vec3 windupPosLocal = desc.arcLocal[0] - arcVec * (0.28f + 0.14f * clamp01(desc.massRatio));

    Vec3 desiredLocal = neutralEndLocal;
    float spineTwistRad = 0.0f;
    float spinePitchRad = 0.0f;

    if (Tw > 0.0f && elapsed < Tw) {
        phase = TrajectoryPhase::Anticipation;
        const float u = minJerkPoly(elapsed / Tw);
        desiredLocal  = lerp(neutralEndLocal, windupPosLocal, u);
        spineTwistRad = -0.36f * u * (1.0f + 0.35f * clamp01(desc.massRatio));
        spinePitchRad = -0.14f * u;
    } else if (Ta > 0.0f && elapsed < Tw + Ta) {
        phase = TrajectoryPhase::Active;
        const float rawU = clamp01((elapsed - Tw) / Ta);
        // Mass-ratio distortion: heavier tool => slower initial acceleration, steeper terminal whip
        const float warp = clampf(desc.massRatio * 0.85f, 0.0f, 0.45f);
        const float uEff = lerpf(rawU, rawU * rawU, warp);
        const float s    = minJerkPoly(uEff);
        desiredLocal  = evalQuadBezier(windupPosLocal, desc.arcLocal[1], desc.arcLocal[2], s);
        spineTwistRad = lerpf(-0.36f, +0.44f, s);
        spinePitchRad = lerpf(-0.14f, +0.20f, s);
    } else if (Tr > 0.0f && elapsed < totalT) {
        phase = TrajectoryPhase::FollowThrough;
        if (!followInitialized) {
            // Transfer terminal active velocity directly into critically damped spring for inertial overshoot
            const float overshootGain = 1.0f + 0.75f * clamp01(desc.massRatio);
            followSpring.reset(prevEndLocal, endVelLocal * overshootGain);
            followInitialized = true;
        }
        const float uRec = clamp01((elapsed - (Tw + Ta)) / Tr);
        desiredLocal  = followSpring.step(neutralEndLocal, desc.springOmega, dt);
        spineTwistRad = lerpf(+0.44f, 0.0f, minJerkPoly(uRec));
        spinePitchRad = lerpf(+0.20f, 0.0f, minJerkPoly(uRec));
    } else {
        active = false;
        phase  = TrajectoryPhase::Idle;
        return;
    }

    if (dt > 1e-5f) {
        endVelLocal = (desiredLocal - prevEndLocal) * (1.0f / dt);
    }
    prevEndLocal = desiredLocal;

    // Distribute torso twist/pitch across spine & chest before arm IK
    if (desc.twistBone0 >= 0 && static_cast<uint32_t>(desc.twistBone0) < rig.count) {
        const uint32_t b = static_cast<uint32_t>(desc.twistBone0);
        const Quat dq = Quat::fromAxisAngle({0, 1, 0}, spineTwistRad * 0.48f) *
                        Quat::fromAxisAngle({1, 0, 0}, spinePitchRad * 0.45f);
        localPose.local[b].r = clampQuatAngle(dq * localPose.local[b].r, rig.maxJointAngleRad[b], rig.minJointAngleRad[b]);
    }
    if (desc.twistBone1 >= 0 && static_cast<uint32_t>(desc.twistBone1) < rig.count) {
        const uint32_t b = static_cast<uint32_t>(desc.twistBone1);
        const Quat dq = Quat::fromAxisAngle({0, 1, 0}, spineTwistRad * 0.52f) *
                        Quat::fromAxisAngle({1, 0, 0}, spinePitchRad * 0.55f);
        localPose.local[b].r = clampQuatAngle(dq * localPose.local[b].r, rig.maxJointAngleRad[b], rig.minJointAngleRad[b]);
    }

    // Recompute FK so shoulder world position reflects torso twist
    rig.computeFK(localPose, wp, false, false);

    const Vec3 targetWorld = rootPos + rootRot.rotate(desiredLocal);
    const Vec3 poleWorld   = rootRot.rotate(desc.poleHintLocal);
    currentEndWorld        = targetWorld;

    LimbChainConfig armCfg{};
    armCfg.boneCount       = std::min<uint32_t>(desc.boneCount, kMaxLimbChainBones);
    armCfg.maxConeAngleRad = 1.65f;
    armCfg.reverseJoint    = false;
    for (uint32_t k = 0u; k < armCfg.boneCount; ++k) {
        if (desc.bones[k] < 0 || static_cast<uint32_t>(desc.bones[k]) >= rig.count) {
            active = false;
            phase  = TrajectoryPhase::Idle;
            return;
        }
        armCfg.bones[k] = desc.bones[k];
    }

    (void)solveConstrainedFABRIK64(rig, localPose, wp, armCfg, targetWorld, poleWorld,
                                   {0.0f, 1.0f, 0.0f}, true, 0.0f);
}

// =============================================================================
// 7. ImpulseReactionKernel (360-deg Torque + 42Hz Hitstop + Secondary Chains)
// =============================================================================
void ImpulseReactionKernel::reset() noexcept {
    hitstopRemaining    = 0.0f;
    hitstopElapsed      = 0.0f;
    hitstopAmplitude    = 0.0f;
    lastVibOffsetWorld  = {};
    lastRootTorqueWorld = {};
    activeBoneMask      = 0ull;
    prevRootVel         = {};
    for (uint32_t i = 0u; i < kMaxBones; ++i) {
        boneSprings[i].reset(Quat::identity(), {});
    }
    for (uint32_t c = 0u; c < kMaxSecondaryChains; ++c) {
        for (uint32_t j = 0u; j < kMaxSecondaryBones; ++j) {
            secondarySprings[c][j].reset(Quat::identity(), {});
        }
    }
}

bool ImpulseReactionKernel::tryAddSecondaryChain(const SecondaryChainConfig& cfg,
                                                 const RigTopology64* rig) noexcept {
    if (secondaryCount >= kMaxSecondaryChains ||
        cfg.boneCount == 0u || cfg.boneCount > kMaxSecondaryBones) {
        return false;
    }
    if (!isFiniteF32(cfg.omega) || cfg.omega <= 0.0f ||
        !isFiniteF32(cfg.lagScale) || !isFiniteF32(cfg.gravityBias) ||
        !isFiniteF32(cfg.maxAngleRad) || cfg.maxAngleRad < 0.0f) {
        return false;
    }
    for (uint32_t j = 0u; j < cfg.boneCount; ++j) {
        if (cfg.bones[j] < 0) return false;
        if (rig != nullptr && static_cast<uint32_t>(cfg.bones[j]) >= rig->count) return false;
    }
    secondaryConfigs[secondaryCount] = cfg;
    for (uint32_t j = 0u; j < kMaxSecondaryBones; ++j) {
        secondarySprings[secondaryCount][j].reset(Quat::identity(), {});
    }
    secondaryCount++;
    return true;
}

void ImpulseReactionKernel::addSecondaryChain(const SecondaryChainConfig& cfg) noexcept {
    (void)tryAddSecondaryChain(cfg, nullptr);
}

bool ImpulseReactionKernel::tryInjectImpulse(const RigTopology64& rig,
                                             const WorldPose64& currentWorldPose,
                                             const ContactImpulse& imp) noexcept {
    if (!rig.valid() || !isFiniteVec3(imp.contactPointWorld) ||
        !isFiniteVec3(imp.impulseWorld) || !isFiniteF32(imp.hitstopSec)) {
        return false;
    }
    const float jMag = length(imp.impulseWorld);
    if (jMag < 1e-5f || !isFiniteF32(jMag)) return false;

    int16_t cur = imp.hitBoneIdx;
    if (cur == kAutoHitBone) {
        cur = rig.chestBone;
        if (cur < 0 || static_cast<uint32_t>(cur) >= rig.count) cur = rig.pelvisBone;
        if (cur < 0 || static_cast<uint32_t>(cur) >= rig.count) return false;
    } else if (cur < 0 || static_cast<uint32_t>(cur) >= rig.count) {
        return false;
    }

    const float safeMass = (isFiniteF32(actorMassKg) && actorMassKg > 0.0f) ? actorMassKg : 80.0f;
    const float denomInertia = std::max(safeMass * 0.42f, 1e-4f);
    constexpr float kMaxSingleAngVel = 18.0f;

    // Walk ancestor chain from hitBone up to pelvis, distributing cross-product torque tau_k = (p_hit - p_k) x J
    bool recordedRootTorque = false;
    uint32_t depth = 0u;
    while (cur >= 0 && static_cast<uint32_t>(cur) < rig.count && depth < kMaxBones) {
        const uint32_t b = static_cast<uint32_t>(cur);
        if (b == static_cast<uint32_t>(rig.rootBone)) break;

        Vec3 r = imp.contactPointWorld - currentWorldPose.pos[b];
        if (lengthSq(r) < 0.01f) {
            // Ensure non-zero lever arm if hit lands directly on joint center (uses +Y offset from lower support)
            r = {0.0f, 0.28f, 0.0f};
        }
        const Vec3 tauWorld = cross(r, imp.impulseWorld);
        if (!recordedRootTorque || cur == rig.spineBone || cur == rig.pelvisBone) {
            lastRootTorqueWorld = tauWorld;
            recordedRootTorque = true;
        }

        const float scale = rig.inertiaWeight[b] / denomInertia;
        Vec3 dOmegaWorld = tauWorld * scale;
        // Smooth saturation so 500 N*s impulse produces clean, finite bounded deflection
        const float wLen = length(dOmegaWorld);
        if (wLen > 1e-5f) {
            const float satLen = (kMaxSingleAngVel * wLen) / detSqrt(kMaxSingleAngVel * kMaxSingleAngVel + wLen * wLen);
            dOmegaWorld = dOmegaWorld * (satLen / wLen);
        }

        const int16_t par = rig.parent[b];
        const Quat parRot = (par >= 0) ? currentWorldPose.rot[static_cast<uint32_t>(par)] : Quat::identity();
        const Vec3 dOmegaLocal = parRot.conjugate().rotate(dOmegaWorld);

        boneSprings[b].wVel = clampVecLen(boneSprings[b].wVel + dOmegaLocal, 28.0f);
        activeBoneMask |= (1ull << b);

        cur = par;
        depth++;
    }

    // Arm deterministic 42Hz damped hitstop vibration along impulse normal (honors finite authored hitstopSec, A029)
    if (imp.hitstopSec > 0.0f) {
        hitstopDuration  = imp.hitstopSec;
        hitstopRemaining = hitstopDuration;
        hitstopElapsed   = 0.0f;
        hitstopAxisWorld = normalize(imp.impulseWorld);
        hitstopAmplitude = std::min(jMag / std::max(safeMass * 28.0f, 1e-3f), 0.022f);
    }
    return true;
}

void ImpulseReactionKernel::injectImpulse(const RigTopology64& rig,
                                          const WorldPose64& currentWorldPose,
                                          const ContactImpulse& imp) noexcept {
    (void)tryInjectImpulse(rig, currentWorldPose, imp);
}

bool ImpulseReactionKernel::stepAndApply(const RigTopology64& rig, Pose64& localPose,
                                         const Vec3& rootVel, const Quat& rootRot,
                                         float dt) noexcept {
    bool hitstopActive = false;
    lastVibOffsetWorld = {};

    if (hitstopRemaining > 0.0f) {
        hitstopActive = true;
        hitstopElapsed += dt;
        hitstopRemaining = std::max(0.0f, hitstopRemaining - dt);
        const float tau = std::max(hitstopDuration * 0.45f, 1e-4f);
        const float env = det_exp_f32(-hitstopElapsed / tau);
        const float osc = detSin(kTwoPi * 42.0f * hitstopElapsed);
        lastVibOffsetWorld = hitstopAxisWorld * (hitstopAmplitude * env * osc);
        // Apply small world vibration offset to pelvis in root-local space
        if (rig.pelvisBone >= 0 && static_cast<uint32_t>(rig.pelvisBone) < rig.count) {
            localPose.local[static_cast<uint32_t>(rig.pelvisBone)].t += rootRot.conjugate().rotate(lastVibOffsetWorld);
        }
    }

    // Step only excited impulse spring bones (O(active) fast path for 10,000-actor throughput!)
    uint64_t mask = activeBoneMask;
    while (mask != 0ull) {
        const uint32_t b = static_cast<uint32_t>(__builtin_ctzll(mask));
        mask &= (mask - 1ull);
        if (b >= rig.count) {
            activeBoneMask &= ~(1ull << b);
            continue;
        }
        const float lim = rig.maxJointAngleRad[b] * 0.72f;
        const Quat off = boneSprings[b].step(Quat::identity(), springOmega, dt, lim);
        const Quat combined = clampQuatAngle(off * localPose.local[b].r, rig.maxJointAngleRad[b], rig.minJointAngleRad[b]);
        localPose.local[b].r = combined;

        // Retire bit once settled to identity
        const Vec3 rv = quatLog(boneSprings[b].q);
        if (lengthSq(rv) < 1e-9f && lengthSq(boneSprings[b].wVel) < 1e-7f) {
            boneSprings[b].reset(Quat::identity(), {});
            activeBoneMask &= ~(1ull << b);
        }
    }

    // Step generalized inertial secondary chains (tails, antennas, dorsal stabilizers)
    if (secondaryCount > 0u) {
        const Vec3 localAcc = (dt > 1e-5f) ? rootRot.conjugate().rotate((rootVel - prevRootVel) * (1.0f / dt)) : Vec3{};
        const Vec3 clampedAcc = clampVecLen(localAcc, 20.0f);
        for (uint32_t c = 0u; c < secondaryCount; ++c) {
            const auto& cfg = secondaryConfigs[c];
            const uint32_t n = std::min<uint32_t>(cfg.boneCount, kMaxSecondaryBones);
            for (uint32_t j = 0u; j < n; ++j) {
                const int16_t bIdx = cfg.bones[j];
                if (bIdx < 0 || static_cast<uint32_t>(bIdx) >= rig.count) continue;
                const uint32_t b = static_cast<uint32_t>(bIdx);
                const float depthGain = 0.6f + 0.25f * static_cast<float>(j);
                const float pitchTarget = clampf((clampedAcc.z * 0.035f + cfg.gravityBias) * cfg.lagScale * depthGain,
                                                 -cfg.maxAngleRad, cfg.maxAngleRad);
                const float yawTarget   = clampf(-clampedAcc.x * 0.045f * cfg.lagScale * depthGain,
                                                 -cfg.maxAngleRad, cfg.maxAngleRad);
                const Quat tgt = Quat::normalize(Quat::fromAxisAngle({0, 1, 0}, yawTarget) *
                                                 Quat::fromAxisAngle({1, 0, 0}, pitchTarget));
                const Quat qOut = secondarySprings[c][j].step(tgt, cfg.omega, dt, cfg.maxAngleRad);
                localPose.local[b].r = clampQuatAngle(qOut * localPose.local[b].r, rig.maxJointAngleRad[b], rig.minJointAngleRad[b]);
            }
        }
    }
    prevRootVel = rootVel;
    return hitstopActive;
}

// =============================================================================
// 8. MotionKernel (Unified 64-Bone Controller, Zero Runtime Heap Allocations)
// =============================================================================
bool MotionKernel::tryInit(const RigTopology64& topology, float massKgIn,
                           const IContactQuery* query) noexcept {
    if (!topology.valid() || !isFiniteF32(massKgIn) || massKgIn <= 0.0f) {
        return false;
    }
    RigTopology64 validated = topology;
    if (!validated.hasEvalOrder && !validated.tryFinalizeHierarchy(nullptr)) {
        return false;
    }

    rig                = validated;
    contactQuery       = query;
    limbCount          = 0u;
    gaitPhase          = 0.0f;
    currentFloorY      = 0.0f;
    smoothedPelvisDrop = 0.0f;
    floorInitialized   = false;
    isQuadrupedPitch   = false;
    allowSyntheticGroundPlane = false;

    balance.massKg = massKgIn;
    if (rig.pelvisBone >= 0 && static_cast<uint32_t>(rig.pelvisBone) < rig.count) {
        const float py = detAbs(rig.bindWorldPos[static_cast<uint32_t>(rig.pelvisBone)].y);
        balance.rigScaleM = (py > 0.05f) ? (py / 0.96f) : 1.0f;
    } else {
        balance.rigScaleM = 1.0f;
    }
    balance.reset();
    taskSolver.reset();
    impulseKernel.actorMassKg = massKgIn;
    impulseKernel.secondaryCount = 0u;
    impulseKernel.reset();
    inertializer.reset();

    rig.makeBindPose(currLocalPose);
    prevLocalPose = currLocalPose;
    rig.computeFK(currLocalPose, lastWorldPose, true, true);
    return true;
}

void MotionKernel::init(const RigTopology64& topology, float massKgIn,
                        const IContactQuery* query) noexcept {
    const float safeMass = (isFiniteF32(massKgIn) && massKgIn > 0.0f) ? massKgIn : 80.0f;
    (void)tryInit(topology, safeMass, query);
}

bool MotionKernel::setMassKg(float massKgIn) noexcept {
    if (!isFiniteF32(massKgIn) || massKgIn <= 0.0f) return false;
    balance.massKg            = massKgIn;
    impulseKernel.actorMassKg = massKgIn;
    return true;
}

bool MotionKernel::addLimb(const LimbChainConfig& cfg) noexcept {
    if (!rig.valid() || limbCount >= kMaxLimbs ||
        cfg.boneCount < 3u || cfg.boneCount > kMaxLimbChainBones) {
        return false;
    }
    if (!isFiniteVec3(cfg.restFootOffset) || !isFiniteVec3(cfg.poleHintLocal) ||
        !isFiniteF32(cfg.phaseOffset) || !isFiniteF32(cfg.stanceDuty) ||
        cfg.stanceDuty <= 0.0f || cfg.stanceDuty > 1.0f ||
        !isFiniteF32(cfg.stepHeight) || cfg.stepHeight < 0.0f ||
        !isFiniteF32(cfg.footGroundOffset) || cfg.footGroundOffset < 0.0f ||
        !isFiniteF32(cfg.maxConeAngleRad) || cfg.maxConeAngleRad <= 0.0f) {
        return false;
    }
    if (cfg.toeBone != -1 && (cfg.toeBone < 0 || static_cast<uint32_t>(cfg.toeBone) >= rig.count)) {
        return false;
    }
    for (uint32_t k = 0u; k < cfg.boneCount; ++k) {
        const int16_t b = cfg.bones[k];
        if (b < 0 || static_cast<uint32_t>(b) >= rig.count) return false;
        if (k > 0u && rig.parent[static_cast<uint32_t>(b)] != cfg.bones[k - 1u]) {
            return false;
        }
    }

    const uint32_t idx = limbCount++;
    limbConfigs[idx] = cfg;
    LimbGaitState st{};
    st.totalReach = 0.0f;
    for (uint32_t k = 0u; k + 1u < cfg.boneCount; ++k) {
        const uint32_t childB = static_cast<uint32_t>(cfg.bones[k + 1u]);
        st.segLen[k] = length(rig.bindLocalPos[childB]);
        st.segBindDir[k] = (st.segLen[k] > 1e-12f)
                               ? (rig.bindLocalPos[childB] / st.segLen[k])
                               : Vec3{0.0f, 1.0f, 0.0f};
        st.totalReach += st.segLen[k];
    }
    limbStates[idx] = st;
    return true;
}

void MotionKernel::addDefaultLimbsForBiped32() noexcept {
    limbCount = 0u;
    isQuadrupedPitch = false;

    LimbChainConfig legL{};
    legL.boneCount = 3u;
    legL.bones = {16, 17, 18, -1, -1, -1};
    legL.toeBone = 19;
    legL.restFootOffset = {rig.bindWorldPos[18].x, 0.0f, rig.bindWorldPos[18].z};
    legL.poleHintLocal = {0.0f, 0.0f, 1.0f};
    legL.phaseOffset = 0.0f;
    legL.stanceDuty = 0.56f;
    legL.stepHeight = 0.24f;
    legL.footGroundOffset = 0.08f;
    addLimb(legL);

    LimbChainConfig legR = legL;
    legR.bones = {20, 21, 22, -1, -1, -1};
    legR.toeBone = 23;
    legR.restFootOffset = {rig.bindWorldPos[22].x, 0.0f, rig.bindWorldPos[22].z};
    legR.phaseOffset = 0.5f;
    addLimb(legR);
}

void MotionKernel::addDefaultLimbsForQuadruped40() noexcept {
    limbCount = 0u;
    isQuadrupedPitch = true;

    // Diagonal trot gait: FL(0.0) + BR(0.0) vs FR(0.5) + BL(0.5)
    const int16_t chains[4][4] = {
        {13, 14, 15, 16}, // FL
        {17, 18, 19, 20}, // FR
        {21, 22, 23, 24}, // BL
        {25, 26, 27, 28}  // BR
    };
    const float phases[4] = {0.0f, 0.5f, 0.5f, 0.0f};
    const float poleZ[4]  = {-1.0f, -1.0f, +1.0f, +1.0f};

    for (int i = 0; i < 4; ++i) {
        LimbChainConfig cfg{};
        cfg.boneCount = 3u;
        cfg.bones = {chains[i][0], chains[i][1], chains[i][2], -1, -1, -1};
        cfg.toeBone = chains[i][3];
        cfg.restFootOffset = {rig.bindWorldPos[static_cast<uint32_t>(chains[i][2])].x, 0.0f,
                              rig.bindWorldPos[static_cast<uint32_t>(chains[i][2])].z};
        cfg.poleHintLocal = {0.0f, 0.0f, poleZ[i]};
        cfg.phaseOffset = phases[i];
        cfg.stanceDuty = 0.56f;
        cfg.stepHeight = 0.22f;
        cfg.footGroundOffset = 0.06f;
        addLimb(cfg);
    }

    // Attach 4-segment inertial tail secondary chain
    SecondaryChainConfig tail{};
    tail.boneCount = 4u;
    tail.bones = {9, 10, 11, 12, -1, -1, -1, -1};
    tail.omega = 13.0f;
    tail.lagScale = 0.40f;
    tail.gravityBias = 0.12f;
    tail.maxAngleRad = 0.85f;
    impulseKernel.addSecondaryChain(tail);
}

void MotionKernel::addDefaultLimbsForReverseJointMech48() noexcept {
    limbCount = 0u;
    isQuadrupedPitch = false;

    LimbChainConfig legL{};
    legL.boneCount = 4u; // 3-link reverse-joint leg solved by 4-iter constrained FABRIK!
    legL.bones = {7, 8, 9, 10, -1, -1};
    legL.toeBone = 11;
    legL.restFootOffset = {rig.bindWorldPos[10].x, 0.0f, rig.bindWorldPos[10].z};
    legL.poleHintLocal = {0.0f, 0.0f, 1.0f};
    legL.phaseOffset = 0.0f;
    legL.stanceDuty = 0.58f;
    legL.stepHeight = 0.28f;
    legL.footGroundOffset = 0.06f;
    legL.maxConeAngleRad = 1.55f;
    legL.reverseJoint = true;
    addLimb(legL);

    LimbChainConfig legR = legL;
    legR.bones = {14, 15, 16, 17, -1, -1};
    legR.toeBone = 18;
    legR.restFootOffset = {rig.bindWorldPos[17].x, 0.0f, rig.bindWorldPos[17].z};
    legR.phaseOffset = 0.5f;
    addLimb(legR);

    // Attach dorsal stabilizer inertial chains
    SecondaryChainConfig finL{};
    finL.boneCount = 4u;
    finL.bones = {33, 34, 35, 36, -1, -1, -1, -1};
    finL.omega = 15.0f;
    finL.lagScale = 0.32f;
    finL.gravityBias = 0.05f;
    finL.maxAngleRad = 0.75f;
    impulseKernel.addSecondaryChain(finL);

    SecondaryChainConfig finR = finL;
    finR.bones = {37, 38, 39, 40, -1, -1, -1, -1};
    impulseKernel.addSecondaryChain(finR);
}

bool MotionKernel::tryLaunchTask(const TrajectoryTaskDesc& desc) noexcept {
    if (!rig.valid() || desc.boneCount < 3u || desc.boneCount > kMaxTaskBones) return false;
    if (!isFiniteF32(desc.windupSec) || desc.windupSec < 0.0f ||
        !isFiniteF32(desc.activeSec) || desc.activeSec < 0.0f ||
        !isFiniteF32(desc.recoverySec) || desc.recoverySec < 0.0f ||
        (desc.windupSec + desc.activeSec + desc.recoverySec) <= 0.0f ||
        !isFiniteF32(desc.massRatio) || !isFiniteF32(desc.springOmega) || desc.springOmega <= 0.0f ||
        !isFiniteVec3(desc.arcLocal[0]) || !isFiniteVec3(desc.arcLocal[1]) ||
        !isFiniteVec3(desc.arcLocal[2]) || !isFiniteVec3(desc.poleHintLocal)) {
        return false;
    }
    if (desc.twistBone0 != -1 && (desc.twistBone0 < 0 || static_cast<uint32_t>(desc.twistBone0) >= rig.count)) {
        return false;
    }
    if (desc.twistBone1 != -1 && (desc.twistBone1 < 0 || static_cast<uint32_t>(desc.twistBone1) >= rig.count)) {
        return false;
    }
    for (uint32_t k = 0u; k < desc.boneCount; ++k) {
        const int16_t b = desc.bones[k];
        if (b < 0 || static_cast<uint32_t>(b) >= rig.count) return false;
        if (k > 0u && rig.parent[static_cast<uint32_t>(b)] != desc.bones[k - 1u]) {
            return false;
        }
    }
    const uint32_t endB = static_cast<uint32_t>(desc.bones[desc.boneCount - 1u]);
    taskSolver.launch(desc, rig.bindWorldPos[endB]);
    return true;
}

void MotionKernel::launchTask(const TrajectoryTaskDesc& desc) noexcept {
    (void)tryLaunchTask(desc);
}

bool MotionKernel::tryAddSecondaryChain(const SecondaryChainConfig& cfg) noexcept {
    return impulseKernel.tryAddSecondaryChain(cfg, &rig);
}

bool MotionKernel::tryInjectImpulse(const ContactImpulse& imp) noexcept {
    return impulseKernel.tryInjectImpulse(rig, lastWorldPose, imp);
}

void MotionKernel::injectImpulse(const ContactImpulse& imp) noexcept {
    (void)tryInjectImpulse(imp);
}

void MotionKernel::beginInertialTransition(const Pose64& dstCurr, const Pose64& dstNext,
                                           float dt, float blendDuration) noexcept {
    inertializer.trigger(prevLocalPose, currLocalPose, dstCurr, dstNext, dt, blendDuration);
}

MotionStepTelemetry MotionKernel::stepLocomotion(const LocomotionInput& in, float dt) noexcept {
    MotionStepTelemetry tel{};
    prevLocalPose.count = currLocalPose.count;
    if (currLocalPose.count > 0u) {
        std::memcpy(prevLocalPose.local.data(), currLocalPose.local.data(),
                    static_cast<size_t>(currLocalPose.count) * sizeof(BoneTRS));
    }

    const Quat rootRot = (detAbs(in.rootYawRad) < 1e-6f)
                             ? Quat::identity()
                             : quatFromAxisY(in.rootYawRad);
    const float horizSpeed = detSqrt(in.rootVel.x * in.rootVel.x + in.rootVel.z * in.rootVel.z);

    // 1. Multi-layer physical floor tracking (preserves airborne misses over gaps/pits, A025)
    bool rootSupported = false;
    if (!floorInitialized) {
        currentFloorY = in.rootPos.y;
        if (contactQuery) {
            const SurfaceContact initSup = contactQuery->selectSupportNear(
                in.rootPos.x, in.rootPos.z, in.rootPos.y, maxStepUpM, maxDropM);
            if (initSup.hit) {
                currentFloorY = initSup.point.y;
                rootSupported = true;
            } else if (allowSyntheticGroundPlane) {
                rootSupported = false;
            }
        } else {
            rootSupported = true;
        }
        floorInitialized = true;
    } else if (contactQuery) {
        const SurfaceContact sup = contactQuery->selectSupportNear(
            in.rootPos.x, in.rootPos.z, currentFloorY, maxStepUpM, maxDropM);
        if (sup.hit) {
            currentFloorY = sup.point.y;
            rootSupported = true;
        } else if (!allowSyntheticGroundPlane) {
            currentFloorY = in.rootPos.y;
            rootSupported = false;
        }
    } else {
        currentFloorY = in.rootPos.y;
        rootSupported = true;
    }
    tel.resolvedFloorY = currentFloorY;

    // 2. Advance gait phase (paused while hitstop freezes action clock)
    const bool hitstopWillFreeze = (impulseKernel.hitstopRemaining > 0.0f);
    float gaitFreqHz = 1.35f;
    if (in.enableGait && horizSpeed > 0.05f) {
        // Choose cadence so stance travel v * duty / freq stays comfortably inside limb reach
        float minReach = 0.85f;
        for (uint32_t L = 0u; L < limbCount; ++L) minReach = std::min(minReach, limbStates[L].totalReach);
        const float maxSafeStanceTravel = minReach * 0.50f;
        const float minFreq = (horizSpeed * 0.60f) / std::max(maxSafeStanceTravel, 0.25f);
        gaitFreqHz = clampf(std::max(1.15f + horizSpeed * 0.28f, minFreq), 1.0f, 3.6f);
        if (!hitstopWillFreeze) {
            gaitPhase = wrapUnitPhase(gaitPhase + gaitFreqHz * dt);
        }
    }

    // 3. Reset local pose from bind and place root
    rig.makeBindPose(currLocalPose);
    const Vec3 rootWorld{in.rootPos.x, currentFloorY, in.rootPos.z};
    currLocalPose.local[static_cast<uint32_t>(rig.rootBone)].t = rootWorld;
    currLocalPose.local[static_cast<uint32_t>(rig.rootBone)].r = rootRot;

    // 4. Compute support centroid in root-local frame from currently planted limbs
    Vec3 supSumLocal{};
    uint32_t plantedCount = 0u;
    const Quat invRootRot = rootRot.conjugate();
    for (uint32_t L = 0u; L < limbCount; ++L) {
        if (limbStates[L].initialized && limbStates[L].locked) {
            supSumLocal += invRootRot.rotate(limbStates[L].pinWorld - rootWorld);
            plantedCount++;
        }
    }
    const Vec3 supportCentroidLocal = (plantedCount > 0u) ? (supSumLocal * (1.0f / static_cast<float>(plantedCount))) : Vec3{};

    // 5. Update BalanceCoMController (banking + weight shift + landing compression)
    const BalanceCoMOutput com = balance.update(
        in.rootVel, rootRot, in.yawRateRadSec, supportCentroidLocal, in.groundImpactVy, dt);
    tel.bankAngleDeg       = com.bankAngleRad * kRad2Deg;
    tel.theoreticalBankDeg = com.targetBankRad * kRad2Deg;
    tel.pelvisVertVelMps   = com.verticalVelMps;

    const uint32_t pIdx = static_cast<uint32_t>(rig.pelvisBone);
    currLocalPose.local[pIdx].t += com.pelvisShiftLocal;
    // Slight locomotion bob proportional to speed
    const float gaitSin = (horizSpeed > 0.0f) ? detSin(gaitPhase * kTwoPi) : 0.0f;
    const float bobAmp = clampf(horizSpeed * 0.008f, 0.0f, 0.025f);
    currLocalPose.local[pIdx].t.y += bobAmp * detAbs(gaitSin);

    // Apply inward CoM banking (roll around +Z by -bankAngle) & fore-aft pitch (around +X by +pitchAngle)
    if (detAbs(com.bankAngleRad) > 1e-6f || detAbs(com.pitchAngleRad) > 1e-6f) {
        const Quat bankQ  = (detAbs(com.bankAngleRad) > 1e-6f)
                                ? quatFromAxisZ(-com.bankAngleRad)
                                : Quat::identity();
        const Quat pitchQ = (detAbs(com.pitchAngleRad) > 1e-6f)
                                ? quatFromAxisX(com.pitchAngleRad)
                                : Quat::identity();
        currLocalPose.local[pIdx].r = Quat::normalize(bankQ * pitchQ * currLocalPose.local[pIdx].r);
    }

    // Counter-swing upper spine gently during locomotion
    if (rig.spineBone >= 0 && static_cast<uint32_t>(rig.spineBone) < rig.count && horizSpeed > 0.05f) {
        const uint32_t sIdx = static_cast<uint32_t>(rig.spineBone);
        const float twist = 0.08f * clamp01(horizSpeed / 3.0f) * gaitSin;
        currLocalPose.local[sIdx].r = Quat::normalize(
            quatFromAxisY(twist) * currLocalPose.local[sIdx].r);
    }

    // 6. Compute minimal FK strictly for limb root anchors (shares root/pelvis FK across limbs)
    auto updateLimbAnchorsFK = [&]() noexcept {
        const bool pelvisValid = (rig.pelvisBone >= 0 && static_cast<uint32_t>(rig.pelvisBone) < rig.count &&
                                  !lastWorldPose.hasNonUnitScale);
        if (pelvisValid) {
            computeBoneChainFK(rig, currLocalPose, lastWorldPose, rig.pelvisBone);
        }
        for (uint32_t L = 0u; L < limbCount; ++L) {
            const int16_t b0 = limbConfigs[L].bones[0];
            if (pelvisValid && b0 >= 0 && static_cast<uint32_t>(b0) < rig.count &&
                rig.parent[static_cast<uint32_t>(b0)] == rig.pelvisBone &&
                currLocalPose.local[static_cast<uint32_t>(b0)].s == 1.0f) {
                const uint32_t bi = static_cast<uint32_t>(b0);
                const uint32_t pi = static_cast<uint32_t>(rig.pelvisBone);
                const Quat& pr = lastWorldPose.rot[pi];
                const Quat& lr = currLocalPose.local[bi].r;
                if (isNearIdentityQuat(pr)) {
                    lastWorldPose.rot[bi] = isNearIdentityQuat(lr) ? Quat::identity() : Quat::normalize(lr);
                    lastWorldPose.pos[bi] = lastWorldPose.pos[pi] + currLocalPose.local[bi].t;
                } else {
                    lastWorldPose.rot[bi] = isNearIdentityQuat(lr) ? pr : Quat::normalize(pr * lr);
                    lastWorldPose.pos[bi] = lastWorldPose.pos[pi] + pr.rotate(currLocalPose.local[bi].t);
                }
            } else {
                computeBoneChainFK(rig, currLocalPose, lastWorldPose, b0);
            }
        }
    };
    updateLimbAnchorsFK();

    // 7. Plan each limb target via ContactGaitGenerator (Raibert prediction + multi-layer support + zero-slip stance lock)
    const float stanceDuration = 0.56f / std::max(gaitFreqHz, 0.5f);
    const Vec3 horizVel{in.rootVel.x, 0.0f, in.rootVel.z};
    const Vec3 velErr{in.rootVel.x - in.commandedVel.x, 0.0f, in.rootVel.z - in.commandedVel.z};

    auto queryFootSupport = [&](float x, float z, float refY) noexcept -> SurfaceContact {
        if (contactQuery) {
            SurfaceContact sc = contactQuery->selectSupportNear(x, z, refY, maxStepUpM, maxDropM);
            if (sc.hit || !allowSyntheticGroundPlane) return sc;
        }
        SurfaceContact fb{};
        fb.point  = {x, currentFloorY, z};
        fb.normal = {0.0f, 1.0f, 0.0f};
        fb.hit    = true;
        return fb;
    };

    for (uint32_t L = 0u; L < limbCount; ++L) {
        const auto& cfg = limbConfigs[L];
        auto& st = limbStates[L];
        const float u = wrapUnitPhase(gaitPhase + cfg.phaseOffset);
        const bool wantStance = (!in.enableGait) || (horizSpeed < 0.05f) || (u < cfg.stanceDuty);
        const Vec3 restXZ = rootWorld + rootRot.rotate(cfg.restFootOffset);

        if (!st.initialized) {
            const SurfaceContact sc = queryFootSupport(restXZ.x, restXZ.z, currentFloorY);
            if (sc.hit) {
                st.pinWorld        = {restXZ.x, sc.point.y + cfg.footGroundOffset, restXZ.z};
                st.pinNormal       = sc.normal;
                st.inStance        = true;
                st.locked          = true;
                tel.supportedLimbMask |= static_cast<uint8_t>(1u << L);
            } else {
                st.pinWorld        = {restXZ.x, currentFloorY + cfg.footGroundOffset, restXZ.z};
                st.pinNormal       = {0.0f, 1.0f, 0.0f};
                st.inStance        = false;
                st.locked          = false;
            }
            st.liftOffWorld    = st.pinWorld;
            st.landTargetWorld = st.pinWorld;
            st.landNormal      = st.pinNormal;
            st.currentTarget   = st.pinWorld;
            st.initialized     = true;
        }

        if (wantStance) {
            if (!st.inStance) {
                // Touch-down transition: lock onto exact landing foothold only if support exists (A025)
                const SurfaceContact sc = queryFootSupport(st.landTargetWorld.x, st.landTargetWorld.z, currentFloorY);
                if (sc.hit) {
                    st.pinWorld  = {st.landTargetWorld.x, sc.point.y + cfg.footGroundOffset, st.landTargetWorld.z};
                    st.pinNormal = sc.normal;
                    st.inStance  = true;
                    st.locked    = true;
                    st.swingProgress = 0.0f;
                    tel.supportedLimbMask |= static_cast<uint8_t>(1u << L);
                } else {
                    st.inStance      = false;
                    st.locked        = false;
                    st.currentTarget = {restXZ.x, currentFloorY + cfg.footGroundOffset, restXZ.z};
                    continue;
                }
            } else if (contactQuery && !allowSyntheticGroundPlane && !rootSupported) {
                // Re-verify support under pinned foot if root itself lost ground support over a gap/pit
                const SurfaceContact sc = queryFootSupport(st.pinWorld.x, st.pinWorld.z, currentFloorY);
                if (sc.hit) {
                    tel.supportedLimbMask |= static_cast<uint8_t>(1u << L);
                } else {
                    st.inStance      = false;
                    st.locked        = false;
                    st.currentTarget = {restXZ.x, currentFloorY + cfg.footGroundOffset, restXZ.z};
                    continue;
                }
            } else {
                tel.supportedLimbMask |= static_cast<uint8_t>(1u << L);
            }
            st.currentTarget = st.pinWorld;
            tel.plantedLimbMask |= static_cast<uint8_t>(1u << L);
        } else {
            // Swing phase
            if (st.inStance) {
                st.liftOffWorld = st.pinWorld;
                st.inStance     = false;
                st.locked       = false;
            }
            const float s = clamp01((u - cfg.stanceDuty) / std::max(1.0f - cfg.stanceDuty, 0.05f));
            st.swingProgress = s;

            // Raibert foothold prediction clamped comfortably inside limb reach (safe even on 25-deg ramps/stairs)
            Vec3 predDelta = horizVel * (0.5f * stanceDuration) + velErr * 0.08f;
            predDelta = clampVecLen(predDelta, st.totalReach * 0.36f);
            const Vec3 predXZ = restXZ + predDelta;
            const SurfaceContact landSc = queryFootSupport(predXZ.x, predXZ.z, currentFloorY);
            if (landSc.hit) {
                st.landTargetWorld = {predXZ.x, landSc.point.y + cfg.footGroundOffset, predXZ.z};
                st.landNormal      = landSc.normal;
                tel.supportedLimbMask |= static_cast<uint8_t>(1u << L);
            } else {
                st.landTargetWorld = {predXZ.x, currentFloorY + cfg.footGroundOffset, predXZ.z};
                st.landNormal      = {0.0f, 1.0f, 0.0f};
            }

            const Vec3 p0 = st.liftOffWorld;
            const Vec3 p3 = st.landTargetWorld;
            const float peakY = std::max(p0.y, p3.y) + cfg.stepHeight;
            const Vec3 p1 = {lerpf(p0.x, p3.x, 0.28f), peakY, lerpf(p0.z, p3.z, 0.28f)};
            const Vec3 p2 = {lerpf(p0.x, p3.x, 0.72f), peakY, lerpf(p0.z, p3.z, 0.72f)};
            Vec3 arcPos = evalCubicBezier(p0, p1, p2, p3, smootherstep(s));

            // Keep swing foot above local surface at current XZ only if a real surface exists there
            const SurfaceContact curSc = queryFootSupport(arcPos.x, arcPos.z, currentFloorY);
            if (curSc.hit) {
                arcPos.y = std::max(arcPos.y, curSc.point.y + cfg.footGroundOffset);
            }
            st.currentTarget = arcPos;
        }
    }
    tel.grounded = rootSupported || (tel.supportedLimbMask != 0u);

    // 8. Quadruped slope pitch alignment (matches spine pitch between front & rear legs on 25-deg ramps/stairs)
    if (isQuadrupedPitch && limbCount >= 4u) {
        auto surfY = [&](uint32_t idx) noexcept {
            const float fy = limbStates[idx].inStance ? limbStates[idx].pinWorld.y : limbStates[idx].landTargetWorld.y;
            return fy - limbConfigs[idx].footGroundOffset;
        };
        const float frontY = 0.5f * (surfY(0u) + surfY(1u));
        const float backY  = 0.5f * (surfY(2u) + surfY(3u));
        const float wheelBase = std::max(length(rig.bindWorldPos[static_cast<uint32_t>(rig.chestBone)] -
                                                rig.bindWorldPos[static_cast<uint32_t>(rig.pelvisBone)]), 0.45f);
        const float slopePitch = clampf(-detAtan2(frontY - backY, wheelBase) * 0.90f, -0.52f, 0.52f);
        currLocalPose.local[pIdx].r = Quat::normalize(
            Quat::fromAxisAngle({1.0f, 0.0f, 0.0f}, slopePitch) * currLocalPose.local[pIdx].r);
        const float avgFootDeltaY = 0.5f * (frontY + backY) - currentFloorY;
        currLocalPose.local[pIdx].t.y += avgFootDeltaY;
        for (uint32_t L = 0u; L < limbCount; ++L) {
            computeBoneChainFK(rig, currLocalPose, lastWorldPose, limbConfigs[L].bones[0]);
        }
    }

    // 9. Pelvis height compensation so ALL planted limbs remain strictly inside [minReach, maxReach] on slopes/stairs
    float needDrop = 0.0f;
    for (uint32_t L = 0u; L < limbCount; ++L) {
        if (tel.plantedLimbMask != 0u && !limbStates[L].locked) continue;
        const uint32_t bHip = static_cast<uint32_t>(limbConfigs[L].bones[0]);
        const Vec3 hip = lastWorldPose.pos[bHip];
        const Vec3 tgt = limbStates[L].currentTarget;
        const float maxR = limbStates[L].totalReach * 0.985f;
        const float dx = tgt.x - hip.x;
        const float dz = tgt.z - hip.z;
        const float dy = hip.y - tgt.y;
        const float horizSq = dx * dx + dz * dz;
        if (dy > 0.0f && (dy * dy + horizSq) > (maxR * maxR * 0.998f)) {
            const float maxVert = detSqrt(std::max(0.0f, maxR * maxR - horizSq));
            const float maxHipY = tgt.y + maxVert;
            if (hip.y > maxHipY) {
                needDrop = std::max(needDrop, hip.y - maxHipY);
            }
        }
    }
    smoothedPelvisDrop = std::max(needDrop, lerpf(smoothedPelvisDrop, needDrop, clamp01(dt * 24.0f)));
    if (smoothedPelvisDrop > 0.0f) {
        float maxSafeDrop = 0.45f;
        for (uint32_t L = 0u; L < limbCount; ++L) {
            if (tel.plantedLimbMask != 0u && !limbStates[L].locked) continue;
            const uint32_t bHip = static_cast<uint32_t>(limbConfigs[L].bones[0]);
            const Vec3 hip = lastWorldPose.pos[bHip];
            const Vec3 tgt = limbStates[L].currentTarget;
            const float minR = limbStates[L].totalReach * 0.25f;
            const float dx = tgt.x - hip.x;
            const float dz = tgt.z - hip.z;
            const float horizSq = dx * dx + dz * dz;
            const float minVert = detSqrt(std::max(0.0f, minR * minR - horizSq));
            const float minHipY = tgt.y + minVert + 0.02f;
            if (hip.y > minHipY) {
                maxSafeDrop = std::min(maxSafeDrop, hip.y - minHipY);
            }
        }
        if (maxSafeDrop >= needDrop) {
            smoothedPelvisDrop = std::min(smoothedPelvisDrop, maxSafeDrop);
        }
    }
    currLocalPose.local[pIdx].t.y -= smoothedPelvisDrop;

    // 10. Apply ImpulseReactionKernel (360-deg springs + 42Hz hitstop + secondary inertial chains)
    if (impulseKernel.hitstopRemaining > 0.0f || impulseKernel.activeBoneMask != 0ull ||
        impulseKernel.secondaryCount > 0u) {
        tel.hitstopActive = impulseKernel.stepAndApply(rig, currLocalPose, in.rootVel, rootRot, dt);
    } else {
        impulseKernel.lastVibOffsetWorld = {};
        impulseKernel.prevRootVel        = in.rootVel;
        tel.hitstopActive                = false;
    }

    // 11. Apply TrajectoryTaskSolver (zero-keyframe anticipation -> minimum-jerk strike -> overshoot)
    if (taskSolver.active && !tel.hitstopActive) {
        taskSolver.stepAndApply(rig, currLocalPose, lastWorldPose, rootWorld, rootRot, dt);
    }
    tel.taskPhase = taskSolver.phase;

    // 12. Apply C2 Quintic Inertializer if transitioning states
    const bool inertialWasActive = inertializer.active;
    if (inertialWasActive) {
        inertializer.apply(currLocalPose, dt);
    }

    // 13. Recompute minimal FK for limb root anchors (skip if anchors unchanged) & solve MultiLinkIK
    const bool anchorsDirty = (smoothedPelvisDrop != 0.0f) || tel.hitstopActive ||
                              (impulseKernel.activeBoneMask != 0ull) || (impulseKernel.secondaryCount > 0u) ||
                              taskSolver.active || inertialWasActive;
    if (anchorsDirty) {
        updateLimbAnchorsFK();
    }
    float maxStanceErrMm = 0.0f;
    for (uint32_t L = 0u; L < limbCount; ++L) {
        const auto& cfg = limbConfigs[L];
        auto& st = limbStates[L];
        const Vec3 poleWorld = rootRot.rotate(cfg.poleHintLocal);
        const Vec3 nrm = st.inStance ? st.pinNormal : st.landNormal;
        // Heel-strike -> flat-lock -> toe-off ankle roll profile
        float ankleRoll = 0.0f;
        if (!st.inStance) {
            if (st.swingProgress < 0.25f) {
                ankleRoll = lerpf(0.20f, 0.0f, st.swingProgress / 0.25f); // Toe-off release
            } else if (st.swingProgress > 0.75f) {
                ankleRoll = lerpf(0.0f, -0.18f, (st.swingProgress - 0.75f) / 0.25f); // Heel-strike prep
            }
        }
        st.ikErrorMm = (cfg.boneCount == 3u)
                           ? solveTwoBoneIK64Core(rig, currLocalPose, lastWorldPose,
                                                  cfg.bones[0], cfg.bones[1], cfg.bones[2],
                                                  st.currentTarget, poleWorld, nrm, ankleRoll, &st)
                           : solveConstrainedFABRIK64(rig, currLocalPose, lastWorldPose, cfg,
                                                      st.currentTarget, poleWorld, nrm, st.locked, ankleRoll);
        const uint32_t endB = static_cast<uint32_t>(cfg.bones[cfg.boneCount - 1u]);
        st.solvedEndWorld = lastWorldPose.pos[endB];
        if (st.locked) {
            maxStanceErrMm = std::max(maxStanceErrMm, st.ikErrorMm);
        }

        // Solve toe bone ground-conformance and push-off / heel-strike roll (A026)
        if (cfg.toeBone >= 0 && static_cast<uint32_t>(cfg.toeBone) < rig.count) {
            const uint32_t toeB = static_cast<uint32_t>(cfg.toeBone);
            float toePitchRad = 0.0f;
            if (!st.inStance) {
                if (st.swingProgress < 0.25f) {
                    // Counter-extend toe during push-off so toe pad rolls cleanly off ground
                    toePitchRad = -ankleRoll * 0.85f;
                } else if (st.swingProgress > 0.75f) {
                    // Slight dorsiflexion ahead of heel strike
                    toePitchRad = -ankleRoll * 0.45f;
                }
            } else if (detAbs(ankleRoll) > 1e-5f) {
                toePitchRad = -ankleRoll;
            }
            const float maxLim = (isFiniteF32(rig.maxJointAngleRad[toeB]) && rig.maxJointAngleRad[toeB] > 0.0f)
                                     ? rig.maxJointAngleRad[toeB]
                                     : 0.0f;
            const float minLim = (rig.hasMinJointLimits && isFiniteF32(rig.minJointAngleRad[toeB]) &&
                                  rig.minJointAngleRad[toeB] > 0.0f)
                                     ? std::min(rig.minJointAngleRad[toeB], maxLim)
                                     : 0.0f;
            float clampedPitch = 0.0f;
            if (maxLim > 1e-7f) {
                const float absPitch = detAbs(toePitchRad);
                if (absPitch > maxLim) {
                    clampedPitch = (toePitchRad >= 0.0f) ? maxLim : -maxLim;
                } else if (minLim > 1e-7f && absPitch < minLim) {
                    clampedPitch = (toePitchRad < 0.0f) ? -minLim : minLim;
                } else {
                    clampedPitch = toePitchRad;
                }
            }
            if (detAbs(clampedPitch) > 1e-6f) {
                currLocalPose.local[toeB].r = quatFromAxisX(clampedPitch);
            } else {
                currLocalPose.local[toeB].r = Quat::identity();
            }
        }
    }
    tel.maxStanceFootErrMm = maxStanceErrMm;

    // 14. Final FK + helper drivers + 32-byte DualQuat skinning palette emission (zero stack copy)
    if (rig.helperCount > 0u) {
        rig.driveHelpers(currLocalPose);
    }
    rig.computeFK(currLocalPose, lastWorldPose, false, true);
    return tel;
}

void MotionKernel::finalizePose(WorldPose64& outWorldPose) const noexcept {
    rig.computeFK(currLocalPose, outWorldPose, true, true);
}

void MotionKernel::hashWorldPoseSha256(ae::anim::DetSha256& sha, const WorldPose64& wp) noexcept {
    const uint32_t n = std::min<uint32_t>(wp.count, kMaxBones);
    for (uint32_t i = 0u; i < n; ++i) {
        const auto& dq = wp.skinDQ[i];
        sha.updateCanonicalF32(dq.real.x);
        sha.updateCanonicalF32(dq.real.y);
        sha.updateCanonicalF32(dq.real.z);
        sha.updateCanonicalF32(dq.real.w);
        sha.updateCanonicalF32(dq.dual.x);
        sha.updateCanonicalF32(dq.dual.y);
        sha.updateCanonicalF32(dq.dual.z);
        sha.updateCanonicalF32(dq.dual.w);
    }
}

} // namespace ae::motion
