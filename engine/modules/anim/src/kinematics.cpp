#include "ae/anim/kinematics.hpp"

#include <algorithm>

namespace ae::anim {

namespace {

inline float sanitizeFloat(float x, float fallback = 0.0f) noexcept {
    return isFiniteF32(x) ? x : fallback;
}

inline Vec3 sanitizeVec3(const Vec3& v, const Vec3& fallback = {0.0f, 0.0f, 0.0f}) noexcept {
    return isFiniteVec3(v) ? v : fallback;
}

inline Quat sanitizeQuat(const Quat& q) noexcept {
    if (!isFiniteQuat(q)) return Quat::identity();
    const float l2 = dot(q, q);
    if (!isFiniteF32(l2) || l2 <= 1e-12f) return Quat::identity();
    const float inv = 1.0f / detSqrt(l2);
    return {q.x * inv, q.y * inv, q.z * inv, q.w * inv};
}

inline Vec3 normalizeSafe(const Vec3& v, const Vec3& fallback) noexcept {
    if (!isFiniteVec3(v)) return fallback;
    const float l2 = lengthSq(v);
    if (!isFiniteF32(l2) || l2 <= 1e-12f) return fallback;
    const float inv = 1.0f / detSqrt(l2);
    return {v.x * inv, v.y * inv, v.z * inv};
}

inline void buildOrthonormalBasis(const Vec3& twistAxisIn, const Vec3& swingYIn,
                                  Vec3& outT, Vec3& outU, Vec3& outV) noexcept {
    outT = normalizeSafe(twistAxisIn, {0.0f, 1.0f, 0.0f});
    Vec3 rawU = sanitizeVec3(swingYIn, {1.0f, 0.0f, 0.0f});
    rawU = rawU - outT * dot(rawU, outT);
    if (lengthSq(rawU) <= 1e-10f) {
        const Vec3 fallback = (detAbs(outT.x) < 0.8f) ? Vec3{1.0f, 0.0f, 0.0f} : Vec3{0.0f, 0.0f, 1.0f};
        rawU = fallback - outT * dot(fallback, outT);
    }
    outU = normalizeSafe(rawU, {1.0f, 0.0f, 0.0f});
    outV = normalizeSafe(cross(outT, outU), {0.0f, 0.0f, 1.0f});
}

inline float evalCurveShaping(PhaseCurveKind kind, float t) noexcept {
    return (kind == PhaseCurveKind::MinimumJerk) ? minimumJerk01(t) : cubicHermite01(t);
}

// Compute FK strictly along ancestor chain up to `targetBone` (zero heap alloc)
inline void computeAncestorChainFK(const ae::motion::RigTopology64& rig,
                                   const ae::motion::Pose64& localPose,
                                   ae::motion::WorldPose64& wp,
                                   int16_t targetBone) noexcept {
    if (targetBone < 0 || static_cast<uint32_t>(targetBone) >= rig.count) return;
    int16_t stack[ae::motion::kMaxBones];
    uint32_t depth = 0u;
    int16_t cur = targetBone;
    while (cur >= 0 && static_cast<uint32_t>(cur) < rig.count && depth < ae::motion::kMaxBones) {
        stack[depth++] = cur;
        cur = rig.parent[static_cast<uint32_t>(cur)];
    }
    for (int k = static_cast<int>(depth) - 1; k >= 0; --k) {
        const uint32_t i = static_cast<uint32_t>(stack[k]);
        const int16_t par = rig.parent[i];
        const float ls = (isFiniteF32(localPose.local[i].s) && localPose.local[i].s > 0.0f)
                             ? localPose.local[i].s
                             : 1.0f;
        if (par < 0 || static_cast<uint32_t>(par) >= rig.count) {
            wp.pos[i] = localPose.local[i].t;
            wp.rot[i] = sanitizeQuat(localPose.local[i].r);
            wp.scale[i] = ls;
        } else {
            const uint32_t p = static_cast<uint32_t>(par);
            const float ps = (isFiniteF32(wp.scale[p]) && wp.scale[p] > 0.0f) ? wp.scale[p] : 1.0f;
            wp.scale[i] = ps * ls;
            wp.rot[i] = sanitizeQuat(wp.rot[p] * localPose.local[i].r);
            wp.pos[i] = wp.pos[p] + wp.rot[p].rotate(localPose.local[i].t * ps);
        }
    }
}

inline TwoBoneIk6DofResult evaluateTwoBoneCandidate(
    const TwoBoneIk6DofInput& in,
    const Vec3& parentPos,
    const Quat& parentRot,
    const Vec3& rootPos,
    const Vec3& midOffset,
    const Vec3& tipOffset,
    float L1,
    float L2,
    const Vec3& u1Local,
    const Vec3& u2Local,
    const Vec3& targetPos,
    const Quat& targetRot,
    const Vec3& dir,
    float d,
    bool targetReachable,
    const Vec3& uPole,
    const Vec3& vPole,
    float swivelRad) noexcept {

    TwoBoneIk6DofResult res{};
    res.rootWorldPos = rootPos;
    res.solvedSwivelAngleRad = wrapAngleRad(swivelRad);
    res.targetReachable = targetReachable;

    float sPsi = 0.0f, cPsi = 1.0f;
    detSinCos(res.solvedSwivelAngleRad, sPsi, cPsi);
    const Vec3 poleDir = normalizeSafe(uPole * cPsi + vPole * sPsi, uPole);

    const float denom = 2.0f * L1 * d;
    const float cosAlpha = (denom > 1e-12f)
                               ? clampf((L1 * L1 + d * d - L2 * L2) / denom, -1.0f, 1.0f)
                               : 1.0f;
    const float sinAlpha = detSqrt(std::max(0.0f, 1.0f - cosAlpha * cosAlpha));

    const Vec3 midIdealPos = rootPos + (dir * cosAlpha + poleDir * sinAlpha) * L1;
    const Vec3 tipClampedPos = rootPos + dir * d;

    const Vec3 u1World = normalizeSafe(midIdealPos - rootPos, dir);
    const Vec3 u2World = normalizeSafe(tipClampedPos - midIdealPos, dir);

    // 1. Minimum-twist root orientation A -> B
    const Quat rootBindRef = sanitizeQuat(in.rootBindLocalRot);
    const Quat qA_ref = sanitizeQuat(parentRot * rootBindRef);
    const Vec3 u1Ref = normalizeSafe(qA_ref.rotate(u1Local), u1World);
    Quat qA_world = sanitizeQuat(Quat::fromToRotation(u1Ref, u1World) * qA_ref);

    // If midLimit specifies a strongly anisotropic hinge / asymmetric cone, align A's twist
    // around u1World (invariant on B's position!) so B's flexion plane matches its allowed axis.
    if (in.midLimit.enabled) {
        Vec3 mT{}, mU{}, mV{};
        buildOrthonormalBasis(in.midLimit.twistAxis, in.midLimit.swingAxisY, mT, mU, mV);
        const float aNeg = clampf(detAbs(sanitizeFloat(in.midLimit.swingYNegRad, kPi)), 0.0f, kPi);
        const float aPos = clampf(detAbs(sanitizeFloat(in.midLimit.swingYPosRad, kPi)), 0.0f, kPi);
        const float bNeg = clampf(detAbs(sanitizeFloat(in.midLimit.swingZNegRad, kPi)), 0.0f, kPi);
        const float bPos = clampf(detAbs(sanitizeFloat(in.midLimit.swingZPosRad, kPi)), 0.0f, kPi);
        const float spanY = aPos + aNeg;
        const float spanZ = bPos + bNeg;
        const bool anisotropic = (detAbs(spanY - spanZ) > 0.05f) ||
                                 (detAbs(aPos - aNeg) > 0.05f) ||
                                 (detAbs(bPos - bNeg) > 0.05f);
        if (anisotropic) {
            Vec3 hingeLocal = (spanY >= spanZ) ? ((aPos >= aNeg) ? mU : -mU)
                                               : ((bPos >= bNeg) ? mV : -mV);
            Vec3 bendN = cross(u1World, u2World);
            if (lengthSq(bendN) < 1e-10f) {
                bendN = cross(dir, poleDir);
            }
            if (lengthSq(bendN) > 1e-10f) {
                bendN = normalizeSafe(bendN, {1.0f, 0.0f, 0.0f});
                const Vec3 curHWorld = qA_world.rotate(hingeLocal);
                Vec3 curProj = curHWorld - u1World * dot(curHWorld, u1World);
                Vec3 desProj = bendN - u1World * dot(bendN, u1World);
                if (lengthSq(curProj) > 1e-10f && lengthSq(desProj) > 1e-10f) {
                    curProj = normalizeSafe(curProj, {1.0f, 0.0f, 0.0f});
                    desProj = normalizeSafe(desProj, {1.0f, 0.0f, 0.0f});
                    const float sinA = dot(cross(curProj, desProj), u1World);
                    const float cosA = clampf(dot(curProj, desProj), -1.0f, 1.0f);
                    const float alignAng = detAtan2(sinA, cosA);
                    qA_world = sanitizeQuat(Quat::fromAxisAngle(u1World, alignAng) * qA_world);
                }
            }
        }
    }

    Quat qA_local = sanitizeQuat(parentRot.conjugate() * qA_world);
    if (in.rootLimit.enabled) {
        const SwingTwistClampResult cr = clampSwingTwist(qA_local, in.rootLimit);
        qA_local = cr.clampedQuat;
        res.rootLimitExcessRad = cr.excessAngleRad;
    }
    qA_world = sanitizeQuat(parentRot * qA_local);
    const Vec3 midActualPos = rootPos + qA_world.rotate(midOffset);

    // 2. Mid joint orientation B -> C
    const Vec3 u2Des = normalizeSafe(tipClampedPos - midActualPos, u2World);
    const Quat midBindRef = sanitizeQuat(in.midBindLocalRot);
    const Quat qB_ref = sanitizeQuat(qA_world * midBindRef);
    const Vec3 u2Ref = normalizeSafe(qB_ref.rotate(u2Local), u2Des);
    const Quat qB_baseWorld = sanitizeQuat(Quat::fromToRotation(u2Ref, u2Des) * qB_ref);

    // 3. 6-DOF tip orientation lock + minimum-twist smooth forearm/shank twist distribution
    Quat qB_local = sanitizeQuat(qA_world.conjugate() * qB_baseWorld);
    Quat qC_local = sanitizeQuat(in.tipBindLocalRot);
    Quat lowerTwistShareLocal = Quat::identity();

    if (in.lockTipOrientation) {
        const Quat qRel = sanitizeQuat(qB_baseWorld.conjugate() * targetRot);
        // Extract left-twist around u2Local: qRel = qTwist * qSwing => qRel^-1 = qSwing^-1 * qTwist^-1
        const SwingTwistDecomposition invDec = decomposeSwingTwist(qRel.conjugate(), u2Local);
        const float axialTwistRad = -invDec.twistAngleRad;
        const float share = clamp01(sanitizeFloat(in.lowerTwistShare, 0.5f));
        const float sharedTwistRad = axialTwistRad * share;
        lowerTwistShareLocal = Quat::fromAxisAngle(u2Local, sharedTwistRad);

        // Twisting B around its own local bone axis u2Local preserves C's 3D position identically.
        const Quat qB_twistedWorld = sanitizeQuat(qB_baseWorld * lowerTwistShareLocal);
        qB_local = sanitizeQuat(qA_world.conjugate() * qB_twistedWorld);
        if (in.midLimit.enabled) {
            const SwingTwistClampResult cr = clampSwingTwist(qB_local, in.midLimit);
            qB_local = cr.clampedQuat;
            res.midLimitExcessRad = cr.excessAngleRad;
        }
        const Quat qB_worldFinal = sanitizeQuat(qA_world * qB_local);
        qC_local = sanitizeQuat(qB_worldFinal.conjugate() * targetRot);
        if (in.tipLimit.enabled) {
            const SwingTwistClampResult cr = clampSwingTwist(qC_local, in.tipLimit);
            qC_local = cr.clampedQuat;
            res.tipLimitExcessRad = cr.excessAngleRad;
        }
    } else {
        if (in.midLimit.enabled) {
            const SwingTwistClampResult cr = clampSwingTwist(qB_local, in.midLimit);
            qB_local = cr.clampedQuat;
            res.midLimitExcessRad = cr.excessAngleRad;
        }
        if (in.tipLimit.enabled) {
            const SwingTwistClampResult cr = clampSwingTwist(qC_local, in.tipLimit);
            qC_local = cr.clampedQuat;
            res.tipLimitExcessRad = cr.excessAngleRad;
        }
    }

    const Quat qB_world = sanitizeQuat(qA_world * qB_local);
    const Vec3 tipActualPos = midActualPos + qB_world.rotate(tipOffset);
    const Quat qC_world = sanitizeQuat(qB_world * qC_local);

    res.rootLocalRot = qA_local;
    res.midLocalRot = qB_local;
    res.tipLocalRot = qC_local;
    res.lowerTwistShareLocalRot = lowerTwistShareLocal;
    res.rootWorldPos = rootPos;
    res.rootWorldRot = qA_world;
    res.midWorldPos = midActualPos;
    res.midWorldRot = qB_world;
    res.tipWorldPos = tipActualPos;
    res.tipWorldRot = qC_world;
    res.positionErrorM = length(tipActualPos - targetPos);
    res.orientationErrorRad = in.lockTipOrientation
                                  ? quatAngularDistanceRad(qC_world, targetRot)
                                  : 0.0f;
    (void)parentPos;
    return res;
}

inline float twoBoneCandidateCost(const TwoBoneIk6DofResult& r, float refSwivelRad) noexcept {
    const float limitExcess = r.rootLimitExcessRad + r.midLimitExcessRad + r.tipLimitExcessRad;
    const float swivelDrift = detAbs(wrapAngleRad(r.solvedSwivelAngleRad - refSwivelRad));
    return r.positionErrorM * 100.0f + limitExcess * 4.0f + r.orientationErrorRad * 0.35f + swivelDrift * 0.005f;
}

} // namespace

// =============================================================================
// Shared Deterministic Geometry Helpers
// =============================================================================
float quatAngularDistanceRad(const Quat& aIn, const Quat& bIn) noexcept {
    const Quat a = sanitizeQuat(aIn);
    const Quat b = sanitizeQuat(bIn);
    Quat d = sanitizeQuat(a * b.conjugate());
    if (d.w < 0.0f) d = -d;
    const float vLen = detSqrt(d.x * d.x + d.y * d.y + d.z * d.z);
    return 2.0f * detAtan2(vLen, d.w);
}

float wrapAngleRad(float angleRad) noexcept {
    if (!isFiniteF32(angleRad)) return 0.0f;
    float a = detFmod(angleRad + kPi, kTwoPi);
    if (a < 0.0f) a += kTwoPi;
    return a - kPi;
}

float cubicHermite01(float t) noexcept {
    const float x = clamp01(sanitizeFloat(t, 0.0f));
    return x * x * (3.0f - 2.0f * x);
}

float minimumJerk01(float t) noexcept {
    const float x = clamp01(sanitizeFloat(t, 0.0f));
    const float x2 = x * x;
    const float x3 = x2 * x;
    return x3 * (10.0f + x * (-15.0f + 6.0f * x));
}

// =============================================================================
// 1. 3-Axis Asymmetric Swing-Twist Joint Limits
// =============================================================================
SwingTwistDecomposition decomposeSwingTwist(
    const Quat& qIn,
    const Vec3& twistAxis,
    const Vec3& swingAxisY) noexcept {

    SwingTwistDecomposition out{};
    Vec3 T{}, U{}, V{};
    buildOrthonormalBasis(twistAxis, swingAxisY, T, U, V);

    Quat q = sanitizeQuat(qIn);
    if (q.w < 0.0f) q = -q;

    const Vec3 qv{q.x, q.y, q.z};
    const float proj = dot(qv, T);
    const float twLenSq = proj * proj + q.w * q.w;

    if (!isFiniteF32(twLenSq) || twLenSq < 1e-12f) {
        // Pure 180-deg antipodal swing (Hopf pole): twist is identically zero, swing == q.
        out.atAntipodal = true;
        out.twist = Quat::identity();
        out.swing = q;
        out.twistAngleRad = 0.0f;
        const Vec3 axis = normalizeSafe(qv, U);
        const Vec3 rv = axis * kPi;
        out.swingYRad = dot(rv, U);
        out.swingZRad = dot(rv, V);
        out.swingAngleRad = kPi;
        return out;
    }

    const float invTw = 1.0f / detSqrt(twLenSq);
    Quat twist{T.x * (proj * invTw), T.y * (proj * invTw), T.z * (proj * invTw), q.w * invTw};
    if (twist.w < 0.0f) twist = -twist;

    Quat swing = sanitizeQuat(q * twist.conjugate());
    if (swing.w < 0.0f) swing = -swing;

    const float twistSin = dot({twist.x, twist.y, twist.z}, T);
    const Vec3 swingRv = quatLog(swing);

    out.swing = swing;
    out.twist = twist;
    out.twistAngleRad = 2.0f * detAtan2(twistSin, twist.w);
    out.swingYRad = dot(swingRv, U);
    out.swingZRad = dot(swingRv, V);
    out.swingAngleRad = detSqrt(out.swingYRad * out.swingYRad + out.swingZRad * out.swingZRad);
    out.atAntipodal = false;
    return out;
}

SwingTwistClampResult clampSwingTwist(const Quat& qIn, const SwingTwistLimit& limit) noexcept {
    SwingTwistClampResult out{};
    Quat qNorm = sanitizeQuat(qIn);
    if (qNorm.w < 0.0f) qNorm = -qNorm;

    if (!limit.enabled) {
        out.clampedQuat = qNorm;
        return out;
    }

    Vec3 T{}, U{}, V{};
    buildOrthonormalBasis(limit.twistAxis, limit.swingAxisY, T, U, V);

    const SwingTwistDecomposition dec = decomposeSwingTwist(qNorm, T, U);
    out.twistAngleRad = dec.twistAngleRad;
    out.swingAngleRad = dec.swingAngleRad;

    const float tMin = clampf(sanitizeFloat(limit.twistMinRad, -kPi), -kPi, kPi);
    const float tMax = clampf(sanitizeFloat(limit.twistMaxRad,  kPi), tMin, kPi);
    const float aNeg = clampf(detAbs(sanitizeFloat(limit.swingYNegRad, kPi)), 0.0f, kPi);
    const float aPos = clampf(detAbs(sanitizeFloat(limit.swingYPosRad, kPi)), 0.0f, kPi);
    const float bNeg = clampf(detAbs(sanitizeFloat(limit.swingZNegRad, kPi)), 0.0f, kPi);
    const float bPos = clampf(detAbs(sanitizeFloat(limit.swingZPosRad, kPi)), 0.0f, kPi);

    constexpr float kTol = 1e-6f;
    const float twistClamped = clampf(dec.twistAngleRad, tMin, tMax);
    const bool twistViolated = (dec.twistAngleRad < tMin - kTol) || (dec.twistAngleRad > tMax + kTol);

    const float sy = dec.swingYRad;
    const float sz = dec.swingZRad;
    float syC = sy;
    float szC = sz;
    bool swingViolated = false;

    const float a = (sy >= 0.0f) ? aPos : aNeg;
    const float b = (sz >= 0.0f) ? bPos : bNeg;

    if (a <= 1e-7f && b <= 1e-7f) {
        syC = 0.0f;
        szC = 0.0f;
        swingViolated = (detAbs(sy) > kTol) || (detAbs(sz) > kTol);
    } else if (a <= 1e-7f) {
        syC = 0.0f;
        szC = clampf(sz, -bNeg, bPos);
        swingViolated = (detAbs(sy) > kTol) || (sz < -bNeg - kTol) || (sz > bPos + kTol);
    } else if (b <= 1e-7f) {
        szC = 0.0f;
        syC = clampf(sy, -aNeg, aPos);
        swingViolated = (detAbs(sz) > kTol) || (sy < -aNeg - kTol) || (sy > aPos + kTol);
    } else {
        const float uRatio = sy / a;
        const float vRatio = sz / b;
        const float e2 = uRatio * uRatio + vRatio * vRatio;
        if (e2 > 1.0f + 1e-5f) {
            const float scale = 1.0f / detSqrt(e2);
            syC = sy * scale;
            szC = sz * scale;
            swingViolated = true;
        }
    }

    out.clampedTwistAngleRad = twistClamped;
    out.clampedSwingAngleRad = detSqrt(syC * syC + szC * szC);

    if (!twistViolated && !swingViolated) {
        out.clampedQuat = qNorm;
        out.excessAngleRad = 0.0f;
        out.wasClamped = false;
        return out;
    }

    const Quat qSwingC = quatExp(U * syC + V * szC);
    const Quat qTwistC = Quat::fromAxisAngle(T, twistClamped);
    Quat qClamped = sanitizeQuat(qSwingC * qTwistC);
    if (dot(qClamped, qNorm) < 0.0f) qClamped = -qClamped;

    out.clampedQuat = qClamped;
    out.excessAngleRad = quatAngularDistanceRad(qNorm, qClamped);
    out.wasClamped = (out.excessAngleRad > 0.0f);
    return out;
}

// =============================================================================
// 2. 6-DOF End-Effector Locked Minimum-Twist Analytical 2-Bone Swivel Solver
// =============================================================================
TwoBoneIk6DofResult solveTwoBoneIk6Dof(const TwoBoneIk6DofInput& in) noexcept {
    const Vec3 parentPos = sanitizeVec3(in.parentWorldPos);
    const Quat parentRot = sanitizeQuat(in.parentWorldRot);
    const Vec3 rootOffset = sanitizeVec3(in.rootBindLocalPos);
    const Vec3 midOffset = sanitizeVec3(in.midBindLocalPos);
    const Vec3 tipOffset = sanitizeVec3(in.tipBindLocalPos);
    const Vec3 targetPos = sanitizeVec3(in.targetWorldPos);
    const Quat targetRot = sanitizeQuat(in.targetWorldRot);
    const Vec3 rootPos = parentPos + parentRot.rotate(rootOffset);

    const float L1 = length(midOffset);
    const float L2 = length(tipOffset);

    // Degenerate zero-length chain guard (zero NaN, graceful valid result)
    if (!isFiniteF32(L1) || !isFiniteF32(L2) || L1 <= 1e-6f || L2 <= 1e-6f) {
        TwoBoneIk6DofResult res{};
        res.degenerateInput = true;
        res.targetReachable = false;
        res.rootLocalRot = in.rootLimit.enabled
                               ? clampSwingTwist(in.rootBindLocalRot, in.rootLimit).clampedQuat
                               : sanitizeQuat(in.rootBindLocalRot);
        res.midLocalRot = in.midLimit.enabled
                              ? clampSwingTwist(in.midBindLocalRot, in.midLimit).clampedQuat
                              : sanitizeQuat(in.midBindLocalRot);
        res.rootWorldPos = rootPos;
        res.rootWorldRot = sanitizeQuat(parentRot * res.rootLocalRot);
        res.midWorldPos = rootPos + res.rootWorldRot.rotate(midOffset);
        res.midWorldRot = sanitizeQuat(res.rootWorldRot * res.midLocalRot);
        if (in.lockTipOrientation) {
            Quat qC = sanitizeQuat(res.midWorldRot.conjugate() * targetRot);
            if (in.tipLimit.enabled) {
                const SwingTwistClampResult cr = clampSwingTwist(qC, in.tipLimit);
                qC = cr.clampedQuat;
                res.tipLimitExcessRad = cr.excessAngleRad;
            }
            res.tipLocalRot = qC;
        } else {
            res.tipLocalRot = sanitizeQuat(in.tipBindLocalRot);
        }
        res.tipWorldPos = res.midWorldPos + res.midWorldRot.rotate(tipOffset);
        res.tipWorldRot = sanitizeQuat(res.midWorldRot * res.tipLocalRot);
        res.positionErrorM = length(res.tipWorldPos - targetPos);
        res.orientationErrorRad = in.lockTipOrientation
                                      ? quatAngularDistanceRad(res.tipWorldRot, targetRot)
                                      : 0.0f;
        return res;
    }

    const Vec3 u1Local = midOffset * (1.0f / L1);
    const Vec3 u2Local = tipOffset * (1.0f / L2);

    const Vec3 toTarget = targetPos - rootPos;
    const float dist = length(toTarget);

    const float rawMin = detAbs(L1 - L2);
    const float rawMax = L1 + L2;
    const float epsReach = std::min(1e-6f * rawMax, 1e-5f);
    const float minReach = std::min(rawMin + epsReach, rawMax - epsReach);
    const float maxReach = std::max(rawMax - epsReach, minReach);
    const bool targetReachable = (dist >= rawMin - 1e-5f) && (dist <= rawMax + 1e-5f);
    const float d = clampf(dist, minReach, maxReach);

    const Vec3 defaultDir = normalizeSafe(parentRot.rotate(u1Local), {0.0f, -1.0f, 0.0f});
    const Vec3 dir = (dist > 1e-6f) ? (toTarget * (1.0f / dist)) : defaultDir;

    // Build orthonormal swivel circle basis (uPole, vPole) perpendicular to dir
    Vec3 poleRef = sanitizeVec3(in.poleRefWorld, {0.0f, 0.0f, 1.0f});
    Vec3 poleProj = poleRef - dir * dot(poleRef, dir);
    if (lengthSq(poleProj) < 1e-10f) {
        const Vec3 c0 = parentRot.rotate({0.0f, 0.0f, 1.0f});
        const Vec3 c1{1.0f, 0.0f, 0.0f};
        const Vec3 c2{0.0f, 1.0f, 0.0f};
        const float d0 = detAbs(dot(c0, dir));
        const float d1 = detAbs(dot(c1, dir));
        const float d2 = detAbs(dot(c2, dir));
        Vec3 pick = (d0 <= d1 && d0 <= d2) ? c0 : ((d1 <= d2) ? c1 : c2);
        poleProj = pick - dir * dot(pick, dir);
    }
    const Vec3 uPole = normalizeSafe(poleProj, {0.0f, 0.0f, 1.0f});
    const Vec3 vPole = normalizeSafe(cross(dir, uPole), {1.0f, 0.0f, 0.0f});

    const float baseSwivel = wrapAngleRad(sanitizeFloat(in.swivelAngleRad, 0.0f));
    TwoBoneIk6DofResult best = evaluateTwoBoneCandidate(
        in, parentPos, parentRot, rootPos, midOffset, tipOffset,
        L1, L2, u1Local, u2Local, targetPos, targetRot,
        dir, d, targetReachable, uPole, vPole, baseSwivel);

    const bool hasAnyLimit = in.rootLimit.enabled || in.midLimit.enabled || in.tipLimit.enabled;
    if (in.optimizeSwivelForLimits && hasAnyLimit) {
        float bestCost = twoBoneCandidateCost(best, baseSwivel);
        const float bestLimitExcess = best.rootLimitExcessRad + best.midLimitExcessRad + best.tipLimitExcessRad;
        if (bestLimitExcess > 1e-5f || best.positionErrorM > 1e-4f || best.orientationErrorRad > 1e-4f) {
            float bestPsi = baseSwivel;
            constexpr int kCoarseSamples = 16;
            const float coarseStep = kTwoPi / static_cast<float>(kCoarseSamples);
            for (int k = 1; k < kCoarseSamples; ++k) {
                const float psi = wrapAngleRad(baseSwivel + coarseStep * static_cast<float>(k));
                const TwoBoneIk6DofResult cand = evaluateTwoBoneCandidate(
                    in, parentPos, parentRot, rootPos, midOffset, tipOffset,
                    L1, L2, u1Local, u2Local, targetPos, targetRot,
                    dir, d, targetReachable, uPole, vPole, psi);
                const float c = twoBoneCandidateCost(cand, baseSwivel);
                if (c < bestCost) {
                    bestCost = c;
                    best = cand;
                    bestPsi = psi;
                }
            }
            float step = coarseStep * 0.5f;
            for (int it = 0; it < 6; ++it) {
                for (int dirSign = -1; dirSign <= 1; dirSign += 2) {
                    const float psi = wrapAngleRad(bestPsi + static_cast<float>(dirSign) * step);
                    const TwoBoneIk6DofResult cand = evaluateTwoBoneCandidate(
                        in, parentPos, parentRot, rootPos, midOffset, tipOffset,
                        L1, L2, u1Local, u2Local, targetPos, targetRot,
                        dir, d, targetReachable, uPole, vPole, psi);
                    const float c = twoBoneCandidateCost(cand, baseSwivel);
                    if (c < bestCost) {
                        bestCost = c;
                        best = cand;
                        bestPsi = psi;
                    }
                }
                step *= 0.5f;
            }
        }
    }

    return best;
}

TwoBoneIk6DofResult solveTwoBoneIk6Dof(
    const ae::motion::RigTopology64& rig,
    ae::motion::Pose64& localPose,
    ae::motion::WorldPose64& worldPose,
    int16_t rootBone,
    int16_t midBone,
    int16_t tipBone,
    const RigidTransform& targetWorld,
    const Vec3& poleRefWorld,
    float swivelAngleRad,
    const SwingTwistLimit* rootLimit,
    const SwingTwistLimit* midLimit,
    const SwingTwistLimit* tipLimit,
    bool lockTipOrientation,
    float lowerTwistShare,
    bool optimizeSwivelForLimits) noexcept {

    TwoBoneIk6DofResult empty{};
    if (!rig.valid() ||
        rootBone < 0 || static_cast<uint32_t>(rootBone) >= rig.count ||
        midBone < 0 || static_cast<uint32_t>(midBone) >= rig.count ||
        tipBone < 0 || static_cast<uint32_t>(tipBone) >= rig.count) {
        empty.degenerateInput = true;
        empty.targetReachable = false;
        return empty;
    }

    const int16_t parentBone = rig.parent[static_cast<uint32_t>(rootBone)];
    if (parentBone >= 0 && static_cast<uint32_t>(parentBone) < rig.count) {
        computeAncestorChainFK(rig, localPose, worldPose, parentBone);
    }

    auto sanitizeScale = [](float s) noexcept -> float {
        return (isFiniteF32(s) && s > 0.0f) ? s : 1.0f;
    };

    TwoBoneIk6DofInput in{};
    float parentWorldScale = 1.0f;
    if (parentBone >= 0 && static_cast<uint32_t>(parentBone) < rig.count) {
        const uint32_t p = static_cast<uint32_t>(parentBone);
        in.parentWorldPos = worldPose.pos[p];
        in.parentWorldRot = worldPose.rot[p];
        parentWorldScale  = sanitizeScale(worldPose.scale[p]);
    }
    const float rootWorldScale = parentWorldScale * sanitizeScale(localPose.local[static_cast<uint32_t>(rootBone)].s);
    const float midWorldScale  = rootWorldScale   * sanitizeScale(localPose.local[static_cast<uint32_t>(midBone)].s);
    const float tipWorldScale  = midWorldScale    * sanitizeScale(localPose.local[static_cast<uint32_t>(tipBone)].s);

    // Effective world-space offsets incorporate accumulated parent/root/mid uniform scales
    // so analytical IK lengths match forward kinematics (computeAncestorChainFK / computeWorldPose).
    in.rootBindLocalPos = localPose.local[static_cast<uint32_t>(rootBone)].t * parentWorldScale;
    in.midBindLocalPos  = localPose.local[static_cast<uint32_t>(midBone)].t  * rootWorldScale;
    in.tipBindLocalPos  = localPose.local[static_cast<uint32_t>(tipBone)].t  * midWorldScale;
    in.rootBindLocalRot = Quat::identity();
    in.midBindLocalRot = Quat::identity();
    in.tipBindLocalRot = Quat::identity();
    in.targetWorldPos = targetWorld.position;
    in.targetWorldRot = targetWorld.rotation;
    in.lockTipOrientation = lockTipOrientation;
    in.poleRefWorld = poleRefWorld;
    in.swivelAngleRad = swivelAngleRad;
    in.lowerTwistShare = lowerTwistShare;
    in.optimizeSwivelForLimits = optimizeSwivelForLimits;
    if (rootLimit) in.rootLimit = *rootLimit;
    if (midLimit)  in.midLimit = *midLimit;
    if (tipLimit)  in.tipLimit = *tipLimit;

    const TwoBoneIk6DofResult res = solveTwoBoneIk6Dof(in);
    localPose.local[static_cast<uint32_t>(rootBone)].r = res.rootLocalRot;
    localPose.local[static_cast<uint32_t>(midBone)].r = res.midLocalRot;
    localPose.local[static_cast<uint32_t>(tipBone)].r = res.tipLocalRot;

    worldPose.pos[static_cast<uint32_t>(rootBone)]   = res.rootWorldPos;
    worldPose.rot[static_cast<uint32_t>(rootBone)]   = res.rootWorldRot;
    worldPose.scale[static_cast<uint32_t>(rootBone)] = rootWorldScale;
    worldPose.pos[static_cast<uint32_t>(midBone)]    = res.midWorldPos;
    worldPose.rot[static_cast<uint32_t>(midBone)]    = res.midWorldRot;
    worldPose.scale[static_cast<uint32_t>(midBone)]  = midWorldScale;
    worldPose.pos[static_cast<uint32_t>(tipBone)]    = res.tipWorldPos;
    worldPose.rot[static_cast<uint32_t>(tipBone)]    = res.tipWorldRot;
    worldPose.scale[static_cast<uint32_t>(tipBone)]  = tipWorldScale;

    // Recompute global transforms for all descendant bones of {rootBone, midBone, tipBone}
    // in topological order so child sockets/hands/weapons never lag at stale coordinates.
    bool dirty[ae::motion::kMaxBones]{};
    bool updated[ae::motion::kMaxBones]{};
    dirty[static_cast<uint32_t>(rootBone)]   = true;
    dirty[static_cast<uint32_t>(midBone)]    = true;
    dirty[static_cast<uint32_t>(tipBone)]    = true;
    updated[static_cast<uint32_t>(rootBone)] = true;
    updated[static_cast<uint32_t>(midBone)]  = true;
    updated[static_cast<uint32_t>(tipBone)]  = true;

    for (uint32_t pass = 0u; pass < rig.count; ++pass) {
        bool changed = false;
        for (uint32_t i = 0u; i < rig.count; ++i) {
            if (dirty[i]) continue;
            const int16_t par = rig.parent[i];
            if (par >= 0 && static_cast<uint32_t>(par) < rig.count &&
                dirty[static_cast<uint32_t>(par)]) {
                dirty[i] = true;
                changed = true;
            }
        }
        if (!changed) break;
    }

    for (uint32_t pass = 0u; pass < rig.count; ++pass) {
        bool progressed = false;
        for (uint32_t i = 0u; i < rig.count; ++i) {
            if (!dirty[i] || updated[i]) continue;
            const int16_t par = rig.parent[i];
            if (par < 0 || static_cast<uint32_t>(par) >= rig.count) continue;
            const uint32_t p = static_cast<uint32_t>(par);
            if (!updated[p]) continue;
            const float ls = sanitizeScale(localPose.local[i].s);
            const float ps = sanitizeScale(worldPose.scale[p]);
            worldPose.scale[i] = ps * ls;
            worldPose.rot[i]   = sanitizeQuat(worldPose.rot[p] * localPose.local[i].r);
            worldPose.pos[i]   = worldPose.pos[p] + worldPose.rot[p].rotate(localPose.local[i].t * ps);
            updated[i] = true;
            progressed = true;
        }
        if (!progressed) break;
    }
    return res;
}

// =============================================================================
// 3. Root-Motion Trajectory, Contact-Phase Intervals & Proportional Retargeting
// =============================================================================
float evaluateContactWeight(const ContactPhaseInterval& iv, float timeSec) noexcept {
    if (!isFiniteF32(timeSec) || !isFiniteF32(iv.tStartSec) || !isFiniteF32(iv.tEndSec)) return 0.0f;
    if (iv.tEndSec < iv.tStartSec) return 0.0f;
    if (timeSec >= iv.tStartSec && timeSec <= iv.tEndSec) return 1.0f;
    if (timeSec < iv.tStartSec) {
        const float bi = sanitizeFloat(iv.blendInSec, 0.0f);
        if (bi <= 1e-6f) return 0.0f;
        const float u = (timeSec - (iv.tStartSec - bi)) / bi;
        return (u <= 0.0f) ? 0.0f : cubicHermite01(u);
    }
    const float bo = sanitizeFloat(iv.blendOutSec, 0.0f);
    if (bo <= 1e-6f) return 0.0f;
    const float u = (timeSec - iv.tEndSec) / bo;
    return (u >= 1.0f) ? 0.0f : (1.0f - cubicHermite01(u));
}

bool MotionClip::valid() const noexcept {
    return isFiniteF32(durationSec) && durationSec >= 0.0f &&
           boneCount > 0u && boneCount <= ae::motion::kMaxBones &&
           !keyframes.empty();
}

RootMotionSample MotionClip::sampleRoot(float timeSec) const noexcept {
    RootMotionSample out{};
    out.timeSec = sanitizeFloat(timeSec, 0.0f);
    if (rootTrack.empty()) return out;
    if (rootTrack.size() == 1u) {
        out.position = rootTrack[0].position;
        out.yawRad = rootTrack[0].yawRad;
        return out;
    }

    float t = out.timeSec;
    int32_t cycles = 0;
    if (looping && isFiniteF32(durationSec) && durationSec > 1e-6f) {
        const double durD = static_cast<double>(durationSec);
        const double ratio = static_cast<double>(t) / durD;
        constexpr double kMaxSafeCycles = 2147483520.0; // strictly inside int32_t range
        if (std::isfinite(ratio) && ratio >= -kMaxSafeCycles && ratio <= kMaxSafeCycles) {
            int64_t qi = static_cast<int64_t>(ratio);
            if (static_cast<double>(qi) > ratio) --qi;
            cycles = static_cast<int32_t>(qi);
            t = static_cast<float>(static_cast<double>(t) - static_cast<double>(qi) * durD);
            if (!isFiniteF32(t) || t < 0.0f) t = 0.0f;
            if (t > durationSec) t = durationSec;
        } else {
            cycles = (ratio < 0.0) ? static_cast<int32_t>(-kMaxSafeCycles)
                                   : static_cast<int32_t>(kMaxSafeCycles);
            t = 0.0f;
        }
    } else {
        t = clampf(t, rootTrack.front().timeSec, rootTrack.back().timeSec);
    }

    // Binary search for bracketing interval
    size_t lo = 0u;
    size_t hi = rootTrack.size() - 1u;
    if (t <= rootTrack[lo].timeSec) {
        out.position = rootTrack[lo].position;
        out.yawRad = rootTrack[lo].yawRad;
    } else if (t >= rootTrack[hi].timeSec) {
        out.position = rootTrack[hi].position;
        out.yawRad = rootTrack[hi].yawRad;
    } else {
        while (lo + 1u < hi) {
            const size_t mid = lo + ((hi - lo) >> 1u);
            if (rootTrack[mid].timeSec <= t) lo = mid;
            else hi = mid;
        }
        const RootMotionSample& a = rootTrack[lo];
        const RootMotionSample& b = rootTrack[hi];
        const float span = b.timeSec - a.timeSec;
        const float alpha = (span > 1e-7f) ? clamp01((t - a.timeSec) / span) : 0.0f;
        out.position = lerp(a.position, b.position, alpha);
        const float dYaw = wrapAngleRad(b.yawRad - a.yawRad);
        out.yawRad = a.yawRad + dYaw * alpha;
    }

    if (cycles != 0) {
        const Vec3 cycleDisp = rootTrack.back().position - rootTrack.front().position;
        const float cycleYaw = rootTrack.back().yawRad - rootTrack.front().yawRad;
        out.position = out.position + cycleDisp * static_cast<float>(cycles);
        out.yawRad = out.yawRad + cycleYaw * static_cast<float>(cycles);
    }
    return out;
}

RootMotionSample MotionClip::sampleRootDelta(float t0Sec, float t1Sec) const noexcept {
    const RootMotionSample s0 = sampleRoot(t0Sec);
    const RootMotionSample s1 = sampleRoot(t1Sec);
    RootMotionSample delta{};
    delta.timeSec = s1.timeSec - s0.timeSec;
    delta.position = s1.position - s0.position;
    delta.yawRad = wrapAngleRad(s1.yawRad - s0.yawRad);
    return delta;
}

void MotionClip::samplePose(float timeSec, ae::motion::Pose64& outPose) const noexcept {
    outPose.count = boneCount;
    if (keyframes.empty()) return;
    if (keyframes.size() == 1u) {
        outPose = keyframes[0].pose;
        outPose.count = boneCount;
        return;
    }

    float t = sanitizeFloat(timeSec, 0.0f);
    if (looping && isFiniteF32(durationSec) && durationSec > 1e-6f) {
        const double durD = static_cast<double>(durationSec);
        const double ratio = static_cast<double>(t) / durD;
        constexpr double kMaxSafeCycles = 2147483520.0;
        if (std::isfinite(ratio) && ratio >= -kMaxSafeCycles && ratio <= kMaxSafeCycles) {
            int64_t qi = static_cast<int64_t>(ratio);
            if (static_cast<double>(qi) > ratio) --qi;
            t = static_cast<float>(static_cast<double>(t) - static_cast<double>(qi) * durD);
            if (!isFiniteF32(t) || t < 0.0f) t = 0.0f;
            if (t > durationSec) t = durationSec;
        } else {
            t = 0.0f;
        }
    } else {
        t = clampf(t, keyframes.front().timeSec, keyframes.back().timeSec);
    }

    size_t lo = 0u;
    size_t hi = keyframes.size() - 1u;
    if (t <= keyframes[lo].timeSec) {
        outPose = keyframes[lo].pose;
        outPose.count = boneCount;
        return;
    }
    if (t >= keyframes[hi].timeSec) {
        outPose = keyframes[hi].pose;
        outPose.count = boneCount;
        return;
    }
    while (lo + 1u < hi) {
        const size_t mid = lo + ((hi - lo) >> 1u);
        if (keyframes[mid].timeSec <= t) lo = mid;
        else hi = mid;
    }
    const MotionClipKeyframe& a = keyframes[lo];
    const MotionClipKeyframe& b = keyframes[hi];
    const float span = b.timeSec - a.timeSec;
    const float alpha = (span > 1e-7f) ? clamp01((t - a.timeSec) / span) : 0.0f;
    const uint32_t n = std::min<uint32_t>(boneCount, ae::motion::kMaxBones);
    outPose.count = n;
    for (uint32_t i = 0u; i < n; ++i) {
        outPose.local[i] = BoneTRS::blend(a.pose.local[i], b.pose.local[i], alpha);
    }
}

void MotionClip::sample(float timeSec, MotionClipSample& outSample) const noexcept {
    outSample.timeSec = sanitizeFloat(timeSec, 0.0f);
    outSample.root = sampleRoot(outSample.timeSec);
    samplePose(outSample.timeSec, outSample.pose);
}

float MotionClip::contactWeight(int32_t effectorBone, float timeSec,
                                Vec3* outAnchorOffset,
                                int32_t* outIntervalIndex) const noexcept {
    if (outAnchorOffset) *outAnchorOffset = {0.0f, 0.0f, 0.0f};
    if (outIntervalIndex) *outIntervalIndex = -1;
    if (effectorBone < 0 || contactIntervals.empty()) return 0.0f;

    float t = sanitizeFloat(timeSec, 0.0f);
    if (looping && durationSec > 1e-6f) {
        const float cycF = detFloor(t / durationSec);
        t = t - cycF * durationSec;
    }

    float bestW = 0.0f;
    int32_t bestIdx = -1;
    Vec3 bestOffset{0.0f, 0.0f, 0.0f};
    for (size_t i = 0u; i < contactIntervals.size(); ++i) {
        const auto& iv = contactIntervals[i];
        if (iv.effectorBone != effectorBone) continue;
        const float w = evaluateContactWeight(iv, t);
        if (w > bestW) {
            bestW = w;
            bestIdx = static_cast<int32_t>(i);
            bestOffset = iv.localAnchorOffset;
        }
    }
    if (outAnchorOffset) *outAnchorOffset = bestOffset;
    if (outIntervalIndex) *outIntervalIndex = bestIdx;
    return bestW;
}

RetargetProfile RetargetProfile::buildFromRigs(
    const ae::motion::RigTopology64& sourceRig,
    const ae::motion::RigTopology64& targetRig,
    const RetargetLimbSpec* limbSpecs,
    uint32_t limbSpecCount,
    float maxBoneStretchRatio) noexcept {

    RetargetProfile prof{};
    prof.boneCount = std::min(sourceRig.count, targetRig.count);
    prof.maxBoneStretchRatio = std::max(0.0f, sanitizeFloat(maxBoneStretchRatio, 0.0f));

    // Pelvis height ratio from bind poses
    float pelvisRatio = 1.0f;
    if (sourceRig.pelvisBone >= 0 && targetRig.pelvisBone >= 0 &&
        static_cast<uint32_t>(sourceRig.pelvisBone) < sourceRig.count &&
        static_cast<uint32_t>(targetRig.pelvisBone) < targetRig.count) {
        const float srcPy = detAbs(sourceRig.bindWorldPos[static_cast<uint32_t>(sourceRig.pelvisBone)].y);
        const float tgtPy = detAbs(targetRig.bindWorldPos[static_cast<uint32_t>(targetRig.pelvisBone)].y);
        if (srcPy > 1e-4f && tgtPy > 1e-4f) {
            pelvisRatio = tgtPy / srcPy;
        }
    }
    prof.pelvisHeightScale = pelvisRatio;

    float supportScaleSum = 0.0f;
    uint32_t supportScaleCount = 0u;

    const uint32_t nLimbs = std::min<uint32_t>(limbSpecCount, kMaxRetargetLimbs);
    prof.limbCount = nLimbs;
    for (uint32_t i = 0u; i < nLimbs; ++i) {
        const RetargetLimbSpec& spec = limbSpecs[i];
        prof.limbs[i] = spec;
        float ratio = pelvisRatio;
        if (spec.upperBone >= 0 && spec.midBone >= 0 && spec.endBone >= 0 &&
            static_cast<uint32_t>(spec.midBone) < sourceRig.count &&
            static_cast<uint32_t>(spec.endBone) < sourceRig.count &&
            static_cast<uint32_t>(spec.midBone) < targetRig.count &&
            static_cast<uint32_t>(spec.endBone) < targetRig.count) {
            const float srcL = length(sourceRig.bindLocalPos[static_cast<uint32_t>(spec.midBone)]) +
                               length(sourceRig.bindLocalPos[static_cast<uint32_t>(spec.endBone)]);
            const float tgtL = length(targetRig.bindLocalPos[static_cast<uint32_t>(spec.midBone)]) +
                               length(targetRig.bindLocalPos[static_cast<uint32_t>(spec.endBone)]);
            if (srcL > 1e-5f && tgtL > 1e-5f) {
                ratio = tgtL / srcL;
            }
        }
        prof.limbScaleRatio[i] = ratio;
        if (spec.isSupportLimb) {
            supportScaleSum += ratio;
            ++supportScaleCount;
        }
    }

    const float legRatio = (supportScaleCount > 0u)
                               ? (supportScaleSum / static_cast<float>(supportScaleCount))
                               : pelvisRatio;
    prof.rootTranslationScaleXZ = legRatio;
    prof.rootTranslationScaleY = pelvisRatio;
    return prof;
}

RetargetResult Retargeter::retargetPose(
    const ae::motion::RigTopology64& sourceRig,
    const ae::motion::RigTopology64& targetRig,
    const RetargetProfile& profile,
    const MotionClip& clip,
    float timeSec,
    ae::motion::Pose64& outTargetLocal,
    ae::motion::WorldPose64& outTargetWorld) noexcept {

    RetargetResult res{};
    if (!sourceRig.valid() || !targetRig.valid() || !clip.valid()) return res;

    // 1. Sample source clip pose & root trajectory (zero heap alloc)
    MotionClipSample srcSample{};
    clip.sample(timeSec, srcSample);

    // 2. Initialize target pose from target bind pose so exact target bone lengths are preserved
    targetRig.makeBindPose(outTargetLocal);
    const uint32_t nMap = std::min<uint32_t>(profile.boneCount, std::min(sourceRig.count, targetRig.count));
    for (uint32_t sIdx = 0u; sIdx < nMap; ++sIdx) {
        const int16_t tIdx = profile.sourceToTargetBone[sIdx];
        if (tIdx < 0 || static_cast<uint32_t>(tIdx) >= targetRig.count) continue;
        const uint32_t t = static_cast<uint32_t>(tIdx);
        outTargetLocal.local[t].r = sanitizeQuat(srcSample.pose.local[sIdx].r);
        outTargetLocal.local[t].s = 1.0f;

        // Scale pelvis/root translational deltas proportionally while keeping limb bone offsets fixed
        if (static_cast<int16_t>(t) == targetRig.pelvisBone) {
            const Vec3 srcDelta = srcSample.pose.local[sIdx].t - sourceRig.bindLocalPos[sIdx];
            outTargetLocal.local[t].t = targetRig.bindLocalPos[t] + Vec3{
                srcDelta.x * profile.rootTranslationScaleXZ,
                srcDelta.y * profile.pelvisHeightScale,
                srcDelta.z * profile.rootTranslationScaleXZ
            };
        }
    }

    // 3. Apply proportionally scaled root motion trajectory
    const Vec3 scaledRootPos{
        srcSample.root.position.x * profile.rootTranslationScaleXZ,
        srcSample.root.position.y * profile.rootTranslationScaleY,
        srcSample.root.position.z * profile.rootTranslationScaleXZ
    };
    const float scaledRootYaw = srcSample.root.yawRad;
    if (targetRig.rootBone >= 0 && static_cast<uint32_t>(targetRig.rootBone) < targetRig.count) {
        const uint32_t rb = static_cast<uint32_t>(targetRig.rootBone);
        outTargetLocal.local[rb].t = scaledRootPos;
        outTargetLocal.local[rb].r = Quat::fromAxisAngle({0.0f, 1.0f, 0.0f}, scaledRootYaw);
    }
    res.scaledRootPos = scaledRootPos;
    res.scaledRootYawRad = scaledRootYaw;

    // 4. Compute initial target FK to determine natural FK end-effector poses
    targetRig.computeFK(outTargetLocal, outTargetWorld, false, false);
    const Quat rootRotWorld = (targetRig.rootBone >= 0 && static_cast<uint32_t>(targetRig.rootBone) < targetRig.count)
                                  ? outTargetWorld.rot[static_cast<uint32_t>(targetRig.rootBone)]
                                  : Quat::identity();

    // 5. Determine active contact phase targets & lock planted end-effectors (<= 0.01 mm slip)
    const uint32_t nLimbs = std::min<uint32_t>(profile.limbCount, RetargetProfile::kMaxRetargetLimbs);
    std::array<bool, RetargetProfile::kMaxRetargetLimbs> limbHasTarget{};
    std::array<float, RetargetProfile::kMaxRetargetLimbs> limbWeight{};
    std::array<Vec3, RetargetProfile::kMaxRetargetLimbs> limbTargetPos{};
    std::array<Quat, RetargetProfile::kMaxRetargetLimbs> limbTargetRot{};
    std::array<Vec3, RetargetProfile::kMaxRetargetLimbs> limbAnchorOffset{};

    for (uint32_t i = 0u; i < nLimbs; ++i) {
        const RetargetLimbSpec& spec = profile.limbs[i];
        if (spec.upperBone < 0 || spec.midBone < 0 || spec.endBone < 0 ||
            static_cast<uint32_t>(spec.upperBone) >= targetRig.count ||
            static_cast<uint32_t>(spec.midBone) >= targetRig.count ||
            static_cast<uint32_t>(spec.endBone) >= targetRig.count) {
            continue;
        }
        const uint32_t endB = static_cast<uint32_t>(spec.endBone);
        Vec3 anchorOff{};
        int32_t ivIdx = -1;
        const float w = clip.contactWeight(spec.endBone, timeSec, &anchorOff, &ivIdx);
        limbWeight[i] = w;
        limbAnchorOffset[i] = anchorOff;

        RetargetLimbLockState& lk = limbLocks[i];
        const Vec3 fkPos = outTargetWorld.pos[endB];
        const Quat fkRot = outTargetWorld.rot[endB];

        if (w >= 1.0f - 1e-4f) {
            if (!lk.locked || lk.lockedInterval != ivIdx) {
                lk.locked = true;
                lk.lockedInterval = ivIdx;
                lk.anchorOffset = anchorOff;
                lk.pinWorldRot = fkRot;
                lk.pinWorldAnchor = fkPos + fkRot.rotate(anchorOff);
            }
            const Quat tgtRot = lockContactOrientation ? lk.pinWorldRot : fkRot;
            limbTargetRot[i] = tgtRot;
            limbTargetPos[i] = lk.pinWorldAnchor - tgtRot.rotate(lk.anchorOffset);
            limbHasTarget[i] = true;
            res.lockedLimbMask |= static_cast<uint8_t>(1u << i);
        } else if (w > 1e-4f && lk.locked) {
            // Smooth C1 ramp-out from pinned world anchor back to FK
            const Quat tgtRot = lockContactOrientation ? nlerp(fkRot, lk.pinWorldRot, w) : fkRot;
            const Vec3 pinnedEnd = lk.pinWorldAnchor - tgtRot.rotate(lk.anchorOffset);
            limbTargetPos[i] = lerp(fkPos, pinnedEnd, w);
            limbTargetRot[i] = tgtRot;
            limbHasTarget[i] = true;
        } else {
            lk.locked = false;
            lk.lockedInterval = -1;
        }
    }

    // 6. Pelvis reach compensation so locked support limbs never over-extend or stretch bones
    float needPelvisDrop = 0.0f;
    for (uint32_t i = 0u; i < nLimbs; ++i) {
        if (!limbHasTarget[i] || !profile.limbs[i].isSupportLimb) continue;
        const RetargetLimbSpec& spec = profile.limbs[i];
        const float L1 = length(targetRig.bindLocalPos[static_cast<uint32_t>(spec.midBone)]);
        const float L2 = length(targetRig.bindLocalPos[static_cast<uint32_t>(spec.endBone)]);
        const float maxR = (L1 + L2) * 0.995f;
        const Vec3 hipW = outTargetWorld.pos[static_cast<uint32_t>(spec.upperBone)];
        const Vec3 tgt = limbTargetPos[i];
        const float dx = tgt.x - hipW.x;
        const float dz = tgt.z - hipW.z;
        const float horizSq = dx * dx + dz * dz;
        if (horizSq < maxR * maxR) {
            const float maxVert = detSqrt(std::max(0.0f, maxR * maxR - horizSq));
            const float maxHipY = tgt.y + maxVert;
            if (hipW.y > maxHipY) {
                needPelvisDrop = std::max(needPelvisDrop, hipW.y - maxHipY);
            }
        }
    }

    if (needPelvisDrop > 0.0f && targetRig.pelvisBone >= 0 &&
        static_cast<uint32_t>(targetRig.pelvisBone) < targetRig.count) {
        outTargetLocal.local[static_cast<uint32_t>(targetRig.pelvisBone)].t.y -= needPelvisDrop;
        targetRig.computeFK(outTargetLocal, outTargetWorld, false, false);
    }
    res.pelvisDropM = needPelvisDrop;

    // 7. Analytical 2-bone 6-DOF IK solve for active contact limbs (strict zero bone stretch)
    for (uint32_t i = 0u; i < nLimbs; ++i) {
        if (!limbHasTarget[i]) continue;
        const RetargetLimbSpec& spec = profile.limbs[i];
        const Vec3 poleWorld = normalizeSafe(rootRotWorld.rotate(spec.poleHintLocal), {0.0f, 0.0f, 1.0f});
        const RigidTransform tgt{limbTargetPos[i], limbTargetRot[i]};
        (void)solveTwoBoneIk6Dof(
            targetRig, outTargetLocal, outTargetWorld,
            spec.upperBone, spec.midBone, spec.endBone,
            tgt, poleWorld, 0.0f,
            spec.rootLimit.enabled ? &spec.rootLimit : nullptr,
            spec.midLimit.enabled ? &spec.midLimit : nullptr,
            spec.tipLimit.enabled ? &spec.tipLimit : nullptr,
            lockContactOrientation, 0.5f, true);
    }

    // 8. Final full FK with helper bones & skinning DualQuats + exact slip/stretch telemetry
    targetRig.computeFK(outTargetLocal, outTargetWorld, true, true);

    float maxSlipMm = 0.0f;
    float maxStretch = 0.0f;
    for (uint32_t i = 0u; i < nLimbs; ++i) {
        const RetargetLimbSpec& spec = profile.limbs[i];
        if (spec.upperBone < 0 || spec.midBone < 0 || spec.endBone < 0) continue;
        const uint32_t uB = static_cast<uint32_t>(spec.upperBone);
        const uint32_t mB = static_cast<uint32_t>(spec.midBone);
        const uint32_t eB = static_cast<uint32_t>(spec.endBone);
        if (uB >= targetRig.count || mB >= targetRig.count || eB >= targetRig.count) continue;

        const float bindL1 = length(targetRig.bindLocalPos[mB]);
        const float bindL2 = length(targetRig.bindLocalPos[eB]);
        const float curL1 = length(outTargetWorld.pos[mB] - outTargetWorld.pos[uB]);
        const float curL2 = length(outTargetWorld.pos[eB] - outTargetWorld.pos[mB]);
        if (bindL1 > 1e-5f) maxStretch = std::max(maxStretch, detAbs(curL1 - bindL1) / bindL1);
        if (bindL2 > 1e-5f) maxStretch = std::max(maxStretch, detAbs(curL2 - bindL2) / bindL2);

        if ((res.lockedLimbMask & static_cast<uint8_t>(1u << i)) != 0u) {
            const Vec3 actualAnchor = outTargetWorld.pos[eB] + outTargetWorld.rot[eB].rotate(limbLocks[i].anchorOffset);
            const float slipMm = length(actualAnchor - limbLocks[i].pinWorldAnchor) * 1000.0f;
            maxSlipMm = std::max(maxSlipMm, slipMm);
        }
    }

    res.maxContactSlipMm = maxSlipMm;
    res.maxBoneStretchRatio = maxStretch;
    res.valid = true;
    return res;
}

RetargetResult retargetPose(
    const ae::motion::RigTopology64& sourceRig,
    const ae::motion::RigTopology64& targetRig,
    const RetargetProfile& profile,
    const MotionClip& clip,
    float timeSec,
    Retargeter& state,
    ae::motion::Pose64& outTargetLocal,
    ae::motion::WorldPose64& outTargetWorld) noexcept {
    return state.retargetPose(sourceRig, targetRig, profile, clip, timeSec, outTargetLocal, outTargetWorld);
}

// =============================================================================
// 4. Generalized Multi-Effector Phase-Synchronized Kinematic Socket Primitive
// =============================================================================
bool SocketTrack::addKeyframe(const SocketTrackKeyframe& kf) noexcept {
    if (keyCount >= kMaxTrackKeys) return false;
    SocketTrackKeyframe clean = kf;
    clean.u = clamp01(sanitizeFloat(kf.u, 0.0f));
    clean.transform.position = sanitizeVec3(kf.transform.position);
    clean.transform.rotation = sanitizeQuat(kf.transform.rotation);
    clean.posTangent = sanitizeVec3(kf.posTangent);

    // Keep keyframes sorted by u (insertion sort, tiny N <= 16, zero heap alloc)
    uint32_t pos = keyCount;
    while (pos > 0u && keys[pos - 1u].u > clean.u) {
        keys[pos] = keys[pos - 1u];
        --pos;
    }
    keys[pos] = clean;
    ++keyCount;
    return true;
}

RigidTransform SocketTrack::evaluate(float uIn) const noexcept {
    const float u = clamp01(sanitizeFloat(uIn, 0.0f));

    if (useAnalyticArc) {
        const float s = evalCurveShaping(curveKind, u);
        const float angle = lerpf(sanitizeFloat(arcStartAngleRad, 0.0f),
                                  sanitizeFloat(arcEndAngleRad, 0.0f), s);
        const Vec3 pivot = sanitizeVec3(arcPivot);
        const Vec3 axis = normalizeSafe(arcAxis, {0.0f, 1.0f, 0.0f});
        const Quat qArc = Quat::fromAxisAngle(axis, angle);
        const RigidTransform arcFrame{pivot + qArc.rotate(-pivot), qArc};
        return arcFrame.compose({sanitizeVec3(arcOffsetLocal.position), sanitizeQuat(arcOffsetLocal.rotation)});
    }

    if (keyCount == 0u) return RigidTransform::identity();
    if (keyCount == 1u || u <= keys[0].u) return keys[0].transform;
    if (u >= keys[keyCount - 1u].u) return keys[keyCount - 1u].transform;

    uint32_t idx = 0u;
    while (idx + 1u < keyCount && keys[idx + 1u].u < u) {
        ++idx;
    }
    const SocketTrackKeyframe& k0 = keys[idx];
    const SocketTrackKeyframe& k1 = keys[idx + 1u];
    const float du = k1.u - k0.u;
    if (du <= 1e-7f) return k1.transform;
    const float t = clamp01((u - k0.u) / du);

    if (curveKind == PhaseCurveKind::MinimumJerk) {
        const float s = minimumJerk01(t);
        return {
            lerp(k0.transform.position, k1.transform.position, s),
            nlerp(k0.transform.rotation, k1.transform.rotation, s)
        };
    }

    // C1 Cubic Hermite with explicit or Catmull-Rom tangents
    auto computeTangent = [&](uint32_t i) -> Vec3 {
        if (keys[i].hasExplicitTangent) return keys[i].posTangent;
        if (keyCount < 2u) return {0.0f, 0.0f, 0.0f};
        if (i == 0u || i + 1u == keyCount) {
            // Zero endpoint velocity guarantees C1 smooth entry/exit at phase boundaries [0, 1]
            return {0.0f, 0.0f, 0.0f};
        }
        const float span = keys[i + 1u].u - keys[i - 1u].u;
        if (span <= 1e-7f) return {0.0f, 0.0f, 0.0f};
        return (keys[i + 1u].transform.position - keys[i - 1u].transform.position) * (1.0f / span);
    };

    const Vec3 m0 = computeTangent(idx) * du;
    const Vec3 m1 = computeTangent(idx + 1u) * du;
    const float t2 = t * t;
    const float t3 = t2 * t;
    const float h00 =  2.0f * t3 - 3.0f * t2 + 1.0f;
    const float h10 =         t3 - 2.0f * t2 + t;
    const float h01 = -2.0f * t3 + 3.0f * t2;
    const float h11 =         t3 -        t2;

    const Vec3 pos = k0.transform.position * h00 + m0 * h10 +
                     k1.transform.position * h01 + m1 * h11;
    const float rotS = cubicHermite01(t);
    const Quat rot = nlerp(k0.transform.rotation, k1.transform.rotation, rotS);
    return {pos, rot};
}

bool PhaseSocketBinding::addEffector(const EffectorSocketDesc& desc) noexcept {
    if (effectorCount >= kMaxEffectors) return false;
    effectors[effectorCount++] = desc;
    return true;
}

RigidTransform PhaseSocketBinding::drivenLocalTransform(float u) const noexcept {
    return drivenTrack.evaluate(u);
}

PhaseSocketEvalResult evaluatePhaseSocket(const PhaseSocketBinding& binding, float uIn) noexcept {
    PhaseSocketEvalResult res{};
    const float u = clamp01(sanitizeFloat(uIn, 0.0f));
    res.phase = u;

    const RigidTransform worldFrame{
        sanitizeVec3(binding.bindingWorldFrame.position),
        sanitizeQuat(binding.bindingWorldFrame.rotation)
    };
    const RigidTransform standLocal{
        sanitizeVec3(binding.standAnchor.position),
        sanitizeQuat(binding.standAnchor.rotation)
    };

    res.drivenLocal = binding.drivenLocalTransform(u);
    res.drivenWorld = worldFrame.compose(res.drivenLocal);

    const bool hasRootTrack = (binding.rootTrack.keyCount > 0u) || binding.rootTrack.useAnalyticArc;
    const RigidTransform actorLocal = hasRootTrack
                                          ? standLocal.compose(binding.rootTrack.evaluate(u))
                                          : standLocal;
    res.actorRootWorld = worldFrame.compose(actorLocal);

    const uint32_t nEff = std::min<uint32_t>(binding.effectorCount, PhaseSocketBinding::kMaxEffectors);
    res.effectorCount = nEff;
    for (uint32_t i = 0u; i < nEff; ++i) {
        const EffectorSocketDesc& e = binding.effectors[i];
        EffectorSocketEval& outE = res.effectors[i];
        outE.effectorBone = e.effectorBone;

        const float u0 = clamp01(sanitizeFloat(e.u0, 0.0f));
        const float u1 = clampf(sanitizeFloat(e.u1, 1.0f), u0, 1.0f);
        const float bi = std::max(0.0f, sanitizeFloat(e.blendInU, 0.0f));
        const float bo = std::max(0.0f, sanitizeFloat(e.blendOutU, 0.0f));

        outE.active = (u >= u0 && u <= u1);
        if (outE.active) {
            outE.blendWeight = 1.0f;
        } else if (u < u0) {
            outE.blendWeight = (bi > 1e-6f) ? evalCurveShaping(e.blendCurve, (u - (u0 - bi)) / bi) : 0.0f;
        } else {
            outE.blendWeight = (bo > 1e-6f) ? (1.0f - evalCurveShaping(e.blendCurve, (u - u1) / bo)) : 0.0f;
        }

        const float span = u1 - u0;
        outE.localPhase = (span > 1e-6f) ? clamp01((u - u0) / span) : ((u >= u0) ? 1.0f : 0.0f);

        const RigidTransform socketLocal = e.track.evaluate(outE.localPhase);
        outE.targetWorld = e.coupledToDriven
                               ? res.drivenWorld.compose(socketLocal)
                               : worldFrame.compose(socketLocal);
    }

    return res;
}

// =============================================================================
// 5. Read-Only Kinematic Continuity & Alignment Telemetry
// =============================================================================
KinematicDiagnostics measurePoseSequence(
    const PoseSequenceFrame* frames,
    uint32_t frameCount,
    const KinematicDiagnosticsConfig& config) noexcept {

    KinematicDiagnostics diag{};
    if (!frames || frameCount == 0u) return diag;
    diag.frameCount = frameCount;

    const bool checkSupport = (config.supportHeightFn != nullptr) || config.checkSupportPlane;

    // 1. Per-frame socket gaps, joint limit excesses, and support penetrations
    for (uint32_t f = 0u; f < frameCount; ++f) {
        const PoseSequenceFrame& fr = frames[f];
        const uint32_t wBones = std::min<uint32_t>(fr.worldPose.count, ae::motion::kMaxBones);
        const uint32_t lBones = std::min<uint32_t>(fr.localPose.count, ae::motion::kMaxBones);

        for (uint32_t b = 0u; b < wBones; ++b) {
            if (!isFiniteVec3(fr.worldPose.pos[b]) || !isFiniteQuat(fr.worldPose.rot[b])) {
                ++diag.nonFiniteCount;
            }
        }

        // Active-phase socket Euclidean gap (mm)
        const uint32_t nSock = std::min<uint32_t>(fr.socketCount, PhaseSocketBinding::kMaxEffectors);
        for (uint32_t s = 0u; s < nSock; ++s) {
            const SocketTargetSample& st = fr.sockets[s];
            if (!st.active || st.effectorBone < 0 || static_cast<uint32_t>(st.effectorBone) >= wBones) continue;
            if (!isFiniteVec3(st.targetWorldPos)) {
                ++diag.nonFiniteCount;
                continue;
            }
            ++diag.activeSocketSamples;
            const uint32_t eb = static_cast<uint32_t>(st.effectorBone);
            const float gapMm = length(fr.worldPose.pos[eb] - st.targetWorldPos) * 1000.0f;
            if (isFiniteF32(gapMm) && gapMm > diag.max_socket_gap_mm) {
                diag.max_socket_gap_mm = gapMm;
                diag.worstSocketGapFrame = f;
                diag.worstSocketGapBone = st.effectorBone;
            }
        }

        // Joint SwingTwistLimit violations (radians)
        if (config.jointLimits && config.jointLimitCount > 0u) {
            const uint32_t nLim = std::min<uint32_t>(lBones, config.jointLimitCount);
            for (uint32_t b = 0u; b < nLim; ++b) {
                if (!config.jointLimits[b].enabled) continue;
                ++diag.jointLimitSamples;
                const SwingTwistClampResult cr = clampSwingTwist(fr.localPose.local[b].r, config.jointLimits[b]);
                if (isFiniteF32(cr.excessAngleRad) && cr.excessAngleRad > diag.max_joint_limit_excess_rad) {
                    diag.max_joint_limit_excess_rad = cr.excessAngleRad;
                    diag.worstJointLimitFrame = f;
                    diag.worstJointLimitBone = static_cast<int32_t>(b);
                }
            }
        }

        // Support surface signed penetration (mm)
        if (checkSupport && wBones > 0u) {
            auto checkBoneSupport = [&](int32_t bIdx) noexcept {
                if (bIdx < 0 || static_cast<uint32_t>(bIdx) >= wBones) return;
                const Vec3 p = fr.worldPose.pos[static_cast<uint32_t>(bIdx)];
                if (!isFiniteVec3(p)) return;
                const float surfY = config.supportHeightFn
                                        ? config.supportHeightFn(config.supportUser, p.x, p.z)
                                        : config.supportPlaneY;
                if (!isFiniteF32(surfY)) return;
                const float penM = surfY - (p.y - config.supportClearanceM);
                if (penM > 0.0f) {
                    const float penMm = penM * 1000.0f;
                    if (penMm > diag.max_support_penetration_mm) {
                        diag.max_support_penetration_mm = penMm;
                        diag.worstSupportPenFrame = f;
                        diag.worstSupportPenBone = bIdx;
                    }
                }
            };

            if (config.supportBones && config.supportBoneCount > 0u) {
                for (uint32_t k = 0u; k < config.supportBoneCount; ++k) {
                    checkBoneSupport(config.supportBones[k]);
                }
            } else {
                for (uint32_t b = 0u; b < wBones; ++b) {
                    checkBoneSupport(static_cast<int32_t>(b));
                }
            }
        }
    }

    // 2. Frame-to-frame linear & angular continuity (first-order steps + second-order snap spikes)
    std::array<Vec3, ae::motion::kMaxBones> prevLinVel{};
    std::array<Vec3, ae::motion::kMaxBones> prevAngVel{};
    bool hasPrevVel = false;

    for (uint32_t f = 1u; f < frameCount; ++f) {
        const PoseSequenceFrame& prevF = frames[f - 1u];
        const PoseSequenceFrame& currF = frames[f];
        const uint32_t nBones = std::min<uint32_t>(
            std::min(prevF.worldPose.count, currF.worldPose.count),
            ae::motion::kMaxBones);
        const uint64_t dtTicksU = (currF.tick > prevF.tick) ? (currF.tick - prevF.tick) : 1ull;
        const float invDtTicks = 1.0f / static_cast<float>(dtTicksU);

        for (uint32_t b = 0u; b < nBones; ++b) {
            const Vec3 p0 = prevF.worldPose.pos[b];
            const Vec3 p1 = currF.worldPose.pos[b];
            if (!isFiniteVec3(p0) || !isFiniteVec3(p1)) continue;

            const Vec3 linVel = (p1 - p0) * invDtTicks;
            const float linStep = length(linVel);
            if (isFiniteF32(linStep) && linStep > diag.max_linear_step_m_per_tick) {
                diag.max_linear_step_m_per_tick = linStep;
            }

            Vec3 angVel{0.0f, 0.0f, 0.0f};
            if (config.checkWorldRotations) {
                const Quat q0 = sanitizeQuat(prevF.worldPose.rot[b]);
                const Quat q1 = sanitizeQuat(currF.worldPose.rot[b]);
                Quat dq = sanitizeQuat(q1 * q0.conjugate());
                if (dq.w < 0.0f) dq = -dq;
                angVel = quatLog(dq) * invDtTicks;
                const float angStep = length(angVel);
                if (isFiniteF32(angStep) && angStep > diag.max_angular_step_rad_per_tick) {
                    diag.max_angular_step_rad_per_tick = angStep;
                }
            }

            if (hasPrevVel) {
                const float linSnap = length(linVel - prevLinVel[b]);
                if (isFiniteF32(linSnap) && linSnap > diag.max_frame_snap_m_per_tick) {
                    diag.max_frame_snap_m_per_tick = linSnap;
                    diag.worstLinearSnapFrame = f;
                    diag.worstLinearSnapBone = static_cast<int32_t>(b);
                }
                if (config.checkWorldRotations) {
                    const float angSnap = length(angVel - prevAngVel[b]);
                    if (isFiniteF32(angSnap) && angSnap > diag.max_angular_snap_rad_per_tick) {
                        diag.max_angular_snap_rad_per_tick = angSnap;
                        diag.worstAngularSnapFrame = f;
                        diag.worstAngularSnapBone = static_cast<int32_t>(b);
                    }
                }
            }

            prevLinVel[b] = linVel;
            prevAngVel[b] = angVel;
        }
        hasPrevVel = true;
    }

    // For a 2-frame sequence (no 3rd frame for second difference), report 1st-order step as snap
    if (frameCount == 2u) {
        diag.max_frame_snap_m_per_tick = diag.max_linear_step_m_per_tick;
        diag.max_angular_snap_rad_per_tick = diag.max_angular_step_rad_per_tick;
        if (diag.max_frame_snap_m_per_tick > 0.0f) diag.worstLinearSnapFrame = 1u;
        if (diag.max_angular_snap_rad_per_tick > 0.0f) diag.worstAngularSnapFrame = 1u;
    }

    return diag;
}

void hashKinematicDiagnosticsSha256(DetSha256& sha, const KinematicDiagnostics& diag) noexcept {
    auto hashU32 = [&](uint32_t v) noexcept {
        const uint8_t le[4] = {
            static_cast<uint8_t>(v & 0xFFu),
            static_cast<uint8_t>((v >> 8u) & 0xFFu),
            static_cast<uint8_t>((v >> 16u) & 0xFFu),
            static_cast<uint8_t>((v >> 24u) & 0xFFu)
        };
        sha.update(le, 4u);
    };
    hashU32(diag.frameCount);
    hashU32(diag.activeSocketSamples);
    hashU32(diag.jointLimitSamples);
    sha.updateCanonicalF32(diag.max_socket_gap_mm);
    sha.updateCanonicalF32(diag.max_joint_limit_excess_rad);
    sha.updateCanonicalF32(diag.max_support_penetration_mm);
    sha.updateCanonicalF32(diag.max_frame_snap_m_per_tick);
    sha.updateCanonicalF32(diag.max_angular_snap_rad_per_tick);
    sha.updateCanonicalF32(diag.max_linear_step_m_per_tick);
    sha.updateCanonicalF32(diag.max_angular_step_rad_per_tick);
    hashU32(diag.nonFiniteCount);
}

} // namespace ae::anim
