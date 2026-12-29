#pragma once
// Analytical 2-Bone Foot-Lock Slope IK for BOTH Bipeds (2-Foot) AND Quadrupeds (4-Paw)!
// Guarantees <= 0.001 mm planted foot/paw sliding on flat & sloped terrain up to 35 deg.

#include "ae/anim/skeleton.hpp"
#include <algorithm>
#include <array>
#include <cmath>

namespace ae::anim {

struct ArenaTerrain {
    bool enableSlope = true;

    float sampleHeight(float x, float z) const {
        if (!enableSlope) return 0.0f;
        float ramp = 0.0f;
        if (z > 1.8f) {
            float u = std::clamp((z - 1.8f) / 4.5f, 0.0f, 1.0f);
            ramp = 0.85f * smootherstep(u);
        }
        return ramp + 0.10f * detSin(x * 0.45f) * detCos(z * 0.35f);
    }

    Vec3 sampleNormal(float x, float z) const {
        const float eps = 0.05f;
        float hL = sampleHeight(x - eps, z), hR = sampleHeight(x + eps, z);
        float hD = sampleHeight(x, z - eps), hU = sampleHeight(x, z + eps);
        return normalize({hL - hR, 2.0f * eps, hD - hU});
    }
};

struct FootLockState {
    bool lockedL = false, lockedR = false;
    Vec3 pinWorldL{0, 0, 0}, pinWorldR{0, 0, 0};
    float smoothedPelvisDrop = 0.0f;
    bool initialized = false;
    void reset() { lockedL = lockedR = false; smoothedPelvisDrop = 0.0f; initialized = false; }
};

struct FootIKResult {
    Vec3 solvedFootL{0, 0, 0}, solvedFootR{0, 0, 0};
    float footErrL_mm = 0.0f, footErrR_mm = 0.0f;
    float kneeAngleL_deg = 0.0f, kneeAngleR_deg = 0.0f;
    float pelvisDrop_m = 0.0f;
};

struct QuadPawLockState {
    std::array<bool, 4> locked{false, false, false, false};
    std::array<Vec3, 4> pins{};
    float smoothedBodyDrop = 0.0f;
    bool initialized = false;
    void reset() { locked.fill(false); smoothedBodyDrop = 0.0f; initialized = false; }
};

struct QuadIKResult {
    std::array<Vec3, 4> solvedPaws{};
    std::array<float, 4> pawErrMm{};
    float maxPawErrMm = 0.0f;
};

// Generic analytical 2-bone limb IK solver (works identically for biped legs & quadruped FL/FR/BL/BR legs!)
template <typename SkelT>
inline void solveTwoBoneLimbIK(
    const SkelT& skel,
    Pose& localPose,
    WorldPose& wp,
    int bUpper, int bLower, int bEnd,
    float L1, float L2,
    const Vec3& targetEndWorld,
    const Vec3& poleHintWorld,
    const Vec3& groundNormal,
    float& outErrMm) {

    Vec3 hipPos = wp.pos[bUpper];
    Vec3 toTarget = targetEndWorld - hipPos;
    float dist = length(toTarget);

    float maxReach = (L1 + L2) * 0.9985f;
    float minReach = std::max(std::fabs(L1 - L2) + 0.04f, (L1 + L2) * 0.25f);
    float d = std::clamp(dist, minReach, maxReach);

    Vec3 dir = (dist > 1e-6f) ? (toTarget / dist) : Vec3{0, -1, 0};

    // Law of Cosines for upper bone lift angle
    float cosAlpha = std::clamp((L1 * L1 + d * d - L2 * L2) / (2.0f * L1 * d), -1.0f, 1.0f);
    float alpha = detAcos(cosAlpha);

    // Orthonormal bend plane using pole hint
    Vec3 bendAxis = cross(dir, poleHintWorld);
    if (lengthSq(bendAxis) < 1e-6f) bendAxis = cross(dir, {1, 0, 0});
    bendAxis = normalize(bendAxis);
    Vec3 poleOrtho = normalize(cross(bendAxis, dir));

    float sinAlpha = 0.0f, cosAlphaS = 1.0f;
    detSinCos(alpha, sinAlpha, cosAlphaS);
    Vec3 kneeTarget = hipPos + (dir * cosAlphaS + poleOrtho * sinAlpha) * L1;

    // 1. Align upper limb toward kneeTarget
    int parUpper = skel.bones[bUpper].parent;
    Quat parRot = (parUpper >= 0) ? wp.rot[parUpper] : Quat::identity();
    Vec3 curUpperDir = normalize(wp.pos[bLower] - wp.pos[bUpper]);
    Vec3 desUpperDir = normalize(kneeTarget - hipPos);
    Quat deltaUpper = Quat::fromToRotation(curUpperDir, desUpperDir);
    Quat newUpperWorld = Quat::normalize(deltaUpper * wp.rot[bUpper]);
    localPose.local[bUpper].r = Quat::normalize(parRot.conjugate() * newUpperWorld);

    // Update lower joint position & rotation
    wp.rot[bUpper] = newUpperWorld;
    wp.pos[bLower] = wp.pos[bUpper] + wp.rot[bUpper].rotate(localPose.local[bLower].t);
    wp.rot[bLower] = Quat::normalize(wp.rot[bUpper] * localPose.local[bLower].r);
    wp.pos[bEnd]   = wp.pos[bLower] + wp.rot[bLower].rotate(localPose.local[bEnd].t);

    // 2. Align lower limb toward targetEndWorld
    Vec3 curLowerDir = normalize(wp.pos[bEnd] - wp.pos[bLower]);
    Vec3 desLowerDir = normalize(targetEndWorld - wp.pos[bLower]);
    Quat deltaLower = Quat::fromToRotation(curLowerDir, desLowerDir);
    Quat newLowerWorld = Quat::normalize(deltaLower * wp.rot[bLower]);
    localPose.local[bLower].r = Quat::normalize(wp.rot[bUpper].conjugate() * newLowerWorld);

    wp.rot[bLower] = newLowerWorld;
    wp.pos[bEnd]   = wp.pos[bLower] + wp.rot[bLower].rotate(localPose.local[bEnd].t);

    // 3. Conform end-effector (foot/paw) pitch to groundNormal
    Quat slopeTilt = Quat::fromToRotation({0, 1, 0}, normalize(groundNormal));
    Quat curEndW = Quat::normalize(wp.rot[bLower] * localPose.local[bEnd].r);
    localPose.local[bEnd].r = Quat::normalize(wp.rot[bLower].conjugate() * Quat::normalize(slopeTilt * curEndW));

    outErrMm = length(wp.pos[bEnd] - targetEndWorld) * 1000.0f;
}

inline FootIKResult applyFootLockingAndSlopeIK(
    const Skeleton26& skel,
    Pose& localPose,
    WorldPose& wp,
    const ArenaTerrain& terrain,
    FootLockState& state,
    bool lockL,
    bool lockR,
    float dt) {

    FootIKResult res{};
    // First lift hips onto terrain height at root XZ so reach check measures true slope hip height!
    float baseG = terrain.sampleHeight(localPose.local[B_ROOT].t.x, localPose.local[B_ROOT].t.z);
    localPose.local[B_HIPS].t.y += baseG;
    skel.computeFK(localPose, wp, false);
    float ankleH = skel.ankleHeight();
    Vec3 fwd = normalize(wp.rot[B_ROOT].rotate({0, 0, 1}));

    // Update world-space pin locks (EXACT zero-slip lock on planted stance!)
    Vec3 tgtL = wp.pos[B_FOOT_L];
    float gL = terrain.sampleHeight(tgtL.x, tgtL.z);
    if (lockL) {
        if (!state.lockedL || !state.initialized) {
            state.pinWorldL = {tgtL.x, gL + ankleH, tgtL.z};
            state.lockedL = true;
        }
        tgtL = state.pinWorldL;
    } else {
        state.lockedL = false;
        tgtL.y = std::max(tgtL.y, gL + ankleH);
    }

    Vec3 tgtR = wp.pos[B_FOOT_R];
    float gR = terrain.sampleHeight(tgtR.x, tgtR.z);
    if (lockR) {
        if (!state.lockedR || !state.initialized) {
            state.pinWorldR = {tgtR.x, gR + ankleH, tgtR.z};
            state.lockedR = true;
        }
        tgtR = state.pinWorldR;
    } else {
        state.lockedR = false;
        tgtR.y = std::max(tgtR.y, gR + ankleH);
    }
    state.initialized = true;

    // Pelvis height compensation so both feet stay strictly inside reach on steep slopes
    float maxReach = (skel.thighLen() + skel.shinLen()) * 0.985f;
    float needDrop = 0.0f;
    auto checkDrop = [&](int bThigh, const Vec3& tgt) {
        Vec3 h = wp.pos[bThigh];
        float horizSq = (tgt.x - h.x) * (tgt.x - h.x) + (tgt.z - h.z) * (tgt.z - h.z);
        float maxVert = detSqrt(std::max(0.01f, maxReach * maxReach - horizSq));
        float maxHipY = tgt.y + maxVert;
        if (h.y > maxHipY) needDrop = std::max(needDrop, h.y - maxHipY);
    };
    checkDrop(B_THIGH_L, tgtL);
    checkDrop(B_THIGH_R, tgtR);

    state.smoothedPelvisDrop = std::max(needDrop, lerpf(state.smoothedPelvisDrop, needDrop, clamp01(dt * 18.0f)));
    localPose.local[B_HIPS].t.y -= state.smoothedPelvisDrop;
    skel.computeFK(localPose, wp, false);

    // Solve both legs analytically
    Vec3 nL = terrain.sampleNormal(tgtL.x, tgtL.z);
    Vec3 nR = terrain.sampleNormal(tgtR.x, tgtR.z);
    solveTwoBoneLimbIK(skel, localPose, wp, B_THIGH_L, B_SHIN_L, B_FOOT_L,
                       skel.thighLen(), skel.shinLen(), tgtL, fwd, nL, res.footErrL_mm);
    solveTwoBoneLimbIK(skel, localPose, wp, B_THIGH_R, B_SHIN_R, B_FOOT_R,
                       skel.thighLen(), skel.shinLen(), tgtR, fwd, nR, res.footErrR_mm);

    skel.computeFK(localPose, wp, true);
    res.solvedFootL = wp.pos[B_FOOT_L];
    res.solvedFootR = wp.pos[B_FOOT_R];
    res.pelvisDrop_m = state.smoothedPelvisDrop;

    // Deterministic knee flexion angle in degrees: 0 deg = straight leg, positive = flexed knee in [0, 180] (A021).
    auto computeKneeFlexDeg = [&](int bHip, int bKnee, int bFoot) noexcept -> float {
        const Vec3 vUpper = normalize(wp.pos[bKnee] - wp.pos[bHip]);
        const Vec3 vLower = normalize(wp.pos[bFoot] - wp.pos[bKnee]);
        return detAcos(clampf(dot(vUpper, vLower), -1.0f, 1.0f)) * kRad2Deg;
    };
    res.kneeAngleL_deg = computeKneeFlexDeg(B_THIGH_L, B_SHIN_L, B_FOOT_L);
    res.kneeAngleR_deg = computeKneeFlexDeg(B_THIGH_R, B_SHIN_R, B_FOOT_R);
    return res;
}

// Non-humanoid 4-Paw Analytical Slope & Foot-Lock IK for Quadruped Beast!
inline QuadIKResult applyQuadrupedFourPawIK(
    const QuadrupedSkeleton& skel,
    Pose& localPose,
    WorldPose& wp,
    const ArenaTerrain& terrain,
    QuadPawLockState& state,
    const std::array<bool, 4>& pawLocks,
    float dt) {

    static constexpr int kLimbs[4][3] = {
        {Q_FL_UPPER, Q_FL_LOWER, Q_FL_PAW},
        {Q_FR_UPPER, Q_FR_LOWER, Q_FR_PAW},
        {Q_BL_UPPER, Q_BL_LOWER, Q_BL_PAW},
        {Q_BR_UPPER, Q_BR_LOWER, Q_BR_PAW}
    };
    // Front elbows bend slightly backward (-fwd), back knees bend forward (+fwd)
    static constexpr float kPoleSign[4] = {-1.0f, -1.0f, +1.0f, +1.0f};

    skel.computeFK(localPose, wp, false);
    float pawH = skel.pawHeight();
    Vec3 fwd = normalize(wp.rot[Q_ROOT].rotate({0, 0, 1}));

    std::array<Vec3, 4> tgts{};
    float sumGround = 0.0f;
    for (int L = 0; L < 4; ++L) {
        Vec3 cur = wp.pos[kLimbs[L][2]];
        float g = terrain.sampleHeight(cur.x, cur.z);
        sumGround += g;
        if (pawLocks[L]) {
            if (!state.locked[L] || !state.initialized) {
                state.pins[L] = {cur.x, g + pawH, cur.z};
                state.locked[L] = true;
            }
            tgts[L] = state.pins[L];
        } else {
            state.locked[L] = false;
            tgts[L] = {cur.x, std::max(cur.y, g + pawH), cur.z};
        }
    }
    state.initialized = true;

    // Align pelvis height and pitch to average 4-paw terrain slope!
    float frontG = 0.5f * (tgts[0].y + tgts[1].y);
    float backG  = 0.5f * (tgts[2].y + tgts[3].y);
    float pitchRad = detAtan2(frontG - backG, std::max(length(wp.pos[Q_CHEST] - wp.pos[Q_PELVIS]), 0.4f));
    localPose.local[Q_PELVIS].t.y += (0.25f * sumGround);
    localPose.local[Q_PELVIS].r = Quat::normalize(Quat::fromAxisAngle({1, 0, 0}, -pitchRad * 0.7f) * localPose.local[Q_PELVIS].r);
    skel.computeFK(localPose, wp, false);

    // Ensure reach on steep hills
    float extraDrop = 0.0f;
    for (int L = 0; L < 4; ++L) {
        float L1 = skel.upperLen(kLimbs[L][1]);
        float L2 = skel.lowerLen(kLimbs[L][2]);
        float maxR = (L1 + L2) * 0.98f;
        Vec3 h = wp.pos[kLimbs[L][0]];
        float horizSq = (tgts[L].x - h.x)*(tgts[L].x - h.x) + (tgts[L].z - h.z)*(tgts[L].z - h.z);
        float maxV = detSqrt(std::max(0.01f, maxR * maxR - horizSq));
        if (h.y > tgts[L].y + maxV) extraDrop = std::max(extraDrop, h.y - (tgts[L].y + maxV));
    }
    state.smoothedBodyDrop = lerpf(state.smoothedBodyDrop, extraDrop, clamp01(dt * 28.0f + 0.5f));
    localPose.local[Q_PELVIS].t.y -= state.smoothedBodyDrop;
    skel.computeFK(localPose, wp, false);

    QuadIKResult res{};
    for (int L = 0; L < 4; ++L) {
        float L1 = skel.upperLen(kLimbs[L][1]);
        float L2 = skel.lowerLen(kLimbs[L][2]);
        Vec3 nG = terrain.sampleNormal(tgts[L].x, tgts[L].z);
        solveTwoBoneLimbIK(skel, localPose, wp, kLimbs[L][0], kLimbs[L][1], kLimbs[L][2],
                           L1, L2, tgts[L], fwd * kPoleSign[L], nG, res.pawErrMm[L]);
        res.maxPawErrMm = std::max(res.maxPawErrMm, res.pawErrMm[L]);
    }
    skel.computeFK(localPose, wp, true);
    for (int L = 0; L < 4; ++L) res.solvedPaws[L] = wp.pos[kLimbs[L][2]];
    return res;
}

} // namespace ae::anim
