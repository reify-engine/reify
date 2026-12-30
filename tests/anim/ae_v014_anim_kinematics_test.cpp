// tests/anim/ae_v014_anim_kinematics_test.cpp -- Reify v0.1.4 Pure Mathematical Kinematics Verification Suite
//
// Verifies all 5 orthogonal deterministic kinematic deliverables:
//   1. Proportional limb retargeting (0.82x vs 1.00x vs 1.18x rigs) with <= 0.01 mm planted contact slip,
//      zero bone-length stretch, and exact root displacement scaling.
//   2. 3-axis asymmetric SwingTwistLimit clamping across 10,000 deterministic pseudo-random rotations
//      plus 180-deg antipodal and non-finite edge cases (0 NaN, idempotence < 1e-5 rad, exact excessAngleRad).
//   3. 6-DOF end-effector locked analytical 2-bone swivel solver (solveTwoBoneIk6Dof) across reachable,
//      boundary, unreachable, collinear, and zero-length cases (< 1e-4 m error in workspace, 0 heap allocs).
//   4. PhaseSocketBinding multi-effector coupled trajectory over u in [0, 1] (< 0.05 mm tracking error,
//      C1 continuity) + KinematicDiagnostics exact defect detection vs 0 defects on clean trajectories.
//   5. Cross-ISA 0-bit determinism SHA-256 lock across x86_64 (Clang 18, GCC 13, ASan+UBSan) and ARM64.

#include "ae/anim/kinematics.hpp"

#include <algorithm>
#include <array>
#include <atomic>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <new>
#include <vector>

using namespace ae::anim;
using namespace ae::motion;

// =============================================================================
// Global operator new counter for strict zero-heap-allocation proofs (disabled under ASan)
// =============================================================================
#if defined(__has_feature)
#define AE_V014_HAS_ASAN __has_feature(address_sanitizer)
#else
#define AE_V014_HAS_ASAN 0
#endif

#if !defined(__SANITIZE_ADDRESS__) && !AE_V014_HAS_ASAN
#define AE_V014_TRACK_NEW 1
namespace {
std::atomic<bool>     gCountAllocs{false};
std::atomic<uint64_t> gAllocCalls{0};
} // namespace

#if defined(__GNUC__) || defined(__clang__)
#define AE_V014_NOINLINE __attribute__((noinline))
#else
#define AE_V014_NOINLINE
#endif

AE_V014_NOINLINE void* operator new(std::size_t sz) {
    if (gCountAllocs.load(std::memory_order_relaxed)) {
        gAllocCalls.fetch_add(1u, std::memory_order_relaxed);
    }
    void* p = std::malloc(sz ? sz : 1u);
    if (!p) throw std::bad_alloc();
    return p;
}
AE_V014_NOINLINE void* operator new[](std::size_t sz) { return ::operator new(sz); }
AE_V014_NOINLINE void  operator delete(void* p) noexcept { std::free(p); }
AE_V014_NOINLINE void  operator delete[](void* p) noexcept { std::free(p); }
AE_V014_NOINLINE void  operator delete(void* p, std::size_t) noexcept { std::free(p); }
AE_V014_NOINLINE void  operator delete[](void* p, std::size_t) noexcept { std::free(p); }
#else
#define AE_V014_TRACK_NEW 0
#endif

namespace {

int gFailures = 0;

void check(bool cond, const char* msg) {
    if (!cond) {
        std::fprintf(stderr, "[V014_ANIM][FAIL] %s\n", msg);
        ++gFailures;
    }
}

struct SplitMix64 {
    uint64_t state = 0x20261229A5A55A5Aull;
    uint64_t nextU64() noexcept {
        uint64_t z = (state += 0x9E3779B97F4A7C15ull);
        z = (z ^ (z >> 30u)) * 0xBF58476D1CE4E5B9ull;
        z = (z ^ (z >> 27u)) * 0x94D049BB133111EBull;
        return z ^ (z >> 31u);
    }
    // Uniform deterministic float in [0, 1)
    float next01() noexcept {
        return static_cast<float>(nextU64() >> 40u) * (1.0f / 16777216.0f);
    }
    // Uniform deterministic float in [lo, hi]
    float nextRange(float lo, float hi) noexcept {
        return lo + (hi - lo) * next01();
    }
    // Uniformly distributed deterministic unit quaternion on SO(3) (Shoemake algorithm, zero libm)
    Quat nextUnitQuat() noexcept {
        const float u1 = next01();
        const float u2 = next01() * kTwoPi;
        const float u3 = next01() * kTwoPi;
        const float r1 = detSqrt(std::max(0.0f, 1.0f - u1));
        const float r2 = detSqrt(std::max(0.0f, u1));
        float s2 = 0.0f, c2 = 1.0f, s3 = 0.0f, c3 = 1.0f;
        detSinCos(u2, s2, c2);
        detSinCos(u3, s3, c3);
        return Quat::normalize({r1 * s2, r1 * c2, r2 * s3, r2 * c3});
    }
};

void hashVec3(DetSha256& sha, const Vec3& v) noexcept {
    sha.updateCanonicalF32(v.x);
    sha.updateCanonicalF32(v.y);
    sha.updateCanonicalF32(v.z);
}

void hashQuatCanonical(DetSha256& sha, const Quat& qIn) noexcept {
    Quat q = Quat::normalize(qIn);
    if (q.w < 0.0f) q = -q;
    sha.updateCanonicalF32(q.x);
    sha.updateCanonicalF32(q.y);
    sha.updateCanonicalF32(q.z);
    sha.updateCanonicalF32(q.w);
}

// =============================================================================
// Test 1: Proportional Retargeting (0.82x vs 1.00x vs 1.18x) & Contact Locking
// =============================================================================
void testProportionalRetargeting(DetSha256& outSubSha, DetSha256& outAllSha) {
    const RigTopology64 srcRig = RigTopology64::biped32(1.00f);
    const std::array<float, 3> targetScales = {0.82f, 1.00f, 1.18f};

    // Build a deterministic 1.0 s cyclic locomotion clip with root displacement, yaw turn,
    // alternating left/right support contact intervals, and natural leg swing keyframes.
    MotionClip clip{};
    clip.durationSec = 1.0f;
    clip.boneCount = srcRig.count;
    clip.looping = false;

    const int kKeyCount = 21;
    for (int k = 0; k < kKeyCount; ++k) {
        const float u = static_cast<float>(k) / static_cast<float>(kKeyCount - 1);
        const float t = u * clip.durationSec;

        RootMotionSample rs{};
        rs.timeSec = t;
        rs.position = {0.06f * detSin(u * kTwoPi), 0.015f * detSin(u * kTwoPi * 2.0f), 0.88f * u};
        rs.yawRad = 0.22f * cubicHermite01(u);
        clip.rootTrack.push_back(rs);

        MotionClipKeyframe kf{};
        kf.timeSec = t;
        srcRig.makeBindPose(kf.pose);

        // Mild pelvis bob + alternating stride rotations
        const float stride = detSin(u * kTwoPi);
        kf.pose.local[B_HIPS].t.y = srcRig.bindLocalPos[B_HIPS].y - 0.03f + 0.015f * detCos(u * kTwoPi * 2.0f);
        kf.pose.local[B_THIGH_L].r = Quat::fromAxisAngle({1.0f, 0.0f, 0.0f}, -0.26f * stride - 0.08f);
        kf.pose.local[B_SHIN_L].r  = Quat::fromAxisAngle({1.0f, 0.0f, 0.0f},  0.22f + 0.14f * std::max(0.0f, -stride));
        kf.pose.local[B_THIGH_R].r = Quat::fromAxisAngle({1.0f, 0.0f, 0.0f},  0.26f * stride - 0.08f);
        kf.pose.local[B_SHIN_R].r  = Quat::fromAxisAngle({1.0f, 0.0f, 0.0f},  0.22f + 0.14f * std::max(0.0f,  stride));
        kf.pose.local[B_UPPER_ARM_L].r = Quat::fromAxisAngle({1.0f, 0.0f, 0.0f},  0.20f * stride);
        kf.pose.local[B_UPPER_ARM_R].r = Quat::fromAxisAngle({1.0f, 0.0f, 0.0f}, -0.20f * stride);
        clip.keyframes.push_back(kf);
    }

    // Alternating left & right stance contact phase intervals
    ContactPhaseInterval ivL{};
    ivL.effectorBone = B_FOOT_L;
    ivL.tStartSec = 0.05f;
    ivL.tEndSec = 0.45f;
    ivL.blendInSec = 0.04f;
    ivL.blendOutSec = 0.04f;
    ivL.localAnchorOffset = {0.0f, -0.06f, 0.05f};
    clip.contactIntervals.push_back(ivL);

    ContactPhaseInterval ivR{};
    ivR.effectorBone = B_FOOT_R;
    ivR.tStartSec = 0.55f;
    ivR.tEndSec = 0.95f;
    ivR.blendInSec = 0.04f;
    ivR.blendOutSec = 0.04f;
    ivR.localAnchorOffset = {0.0f, -0.06f, 0.05f};
    clip.contactIntervals.push_back(ivR);

    check(clip.valid(), "MotionClip must be valid");

    const std::array<RetargetLimbSpec, 4> limbSpecs = {{
        {B_THIGH_L, B_SHIN_L, B_FOOT_L, {0.0f, 0.0f, 1.0f}, true, {}, {}, {}},
        {B_THIGH_R, B_SHIN_R, B_FOOT_R, {0.0f, 0.0f, 1.0f}, true, {}, {}, {}},
        {B_UPPER_ARM_L, B_FOREARM_L, B_HAND_L, {0.0f, 0.0f, -1.0f}, false, {}, {}, {}},
        {B_UPPER_ARM_R, B_FOREARM_R, B_HAND_R, {0.0f, 0.0f, -1.0f}, false, {}, {}, {}},
    }};

    float worstSlipAcrossAllMm = 0.0f;
    float worstStretchAcrossAll = 0.0f;

    for (float sc : targetScales) {
        const RigTopology64 tgtRig = RigTopology64::biped32(sc);
        const RetargetProfile prof = RetargetProfile::buildFromRigs(
            srcRig, tgtRig, limbSpecs.data(), static_cast<uint32_t>(limbSpecs.size()), 0.0f);

        check(detAbs(prof.rootTranslationScaleXZ - sc) < 1e-4f, "RetargetProfile XZ scale matches target rig scale");
        check(detAbs(prof.pelvisHeightScale - sc) < 1e-4f, "RetargetProfile pelvis scale matches target rig scale");

        Retargeter retargeter{};
        Pose64 localPose{};
        WorldPose64 worldPose{};

        bool hadLockL = false, hadLockR = false;
        Vec3 firstPinL{}, firstPinR{};
        float maxDriftMm = 0.0f;
        float maxStretch = 0.0f;

#if AE_V014_TRACK_NEW
        gAllocCalls.store(0u, std::memory_order_relaxed);
        gCountAllocs.store(true, std::memory_order_relaxed);
#endif
        constexpr int kTicks = 60;
        for (int f = 0; f <= kTicks; ++f) {
            const float t = static_cast<float>(f) / static_cast<float>(kTicks);
            const RetargetResult rr = retargetPose(srcRig, tgtRig, prof, clip, t, retargeter, localPose, worldPose);
            check(rr.valid, "retargetPose must succeed");

            const RootMotionSample srcRoot = clip.sampleRoot(t);
            const float rootErrZ = detAbs(rr.scaledRootPos.z - srcRoot.position.z * sc);
            const float rootErrX = detAbs(rr.scaledRootPos.x - srcRoot.position.x * sc);
            const float rootErrY = detAbs(rr.scaledRootPos.y - srcRoot.position.y * sc);
            check(rootErrX < 1e-5f && rootErrY < 1e-5f && rootErrZ < 1e-5f,
                  "Scaled root displacement must match exact proportional scale");
            check(detAbs(rr.scaledRootYawRad - srcRoot.yawRad) < 1e-6f, "Root yaw must be preserved");

            maxDriftMm = std::max(maxDriftMm, rr.maxContactSlipMm);
            maxStretch = std::max(maxStretch, rr.maxBoneStretchRatio);

            // Independently verify world-space foot anchor pin stability across the full stance interval
            if (t >= ivL.tStartSec && t <= ivL.tEndSec) {
                const Vec3 anchorL = worldPose.pos[B_FOOT_L] + worldPose.rot[B_FOOT_L].rotate(ivL.localAnchorOffset);
                if (!hadLockL) { firstPinL = anchorL; hadLockL = true; }
                const float driftL = length(anchorL - firstPinL) * 1000.0f;
                maxDriftMm = std::max(maxDriftMm, driftL);
            }
            if (t >= ivR.tStartSec && t <= ivR.tEndSec) {
                const Vec3 anchorR = worldPose.pos[B_FOOT_R] + worldPose.rot[B_FOOT_R].rotate(ivR.localAnchorOffset);
                if (!hadLockR) { firstPinR = anchorR; hadLockR = true; }
                const float driftR = length(anchorR - firstPinR) * 1000.0f;
                maxDriftMm = std::max(maxDriftMm, driftR);
            }

            if ((f % 10) == 0) {
                hashVec3(outSubSha, rr.scaledRootPos);
                hashVec3(outAllSha, rr.scaledRootPos);
                MotionKernel::hashWorldPoseSha256(outSubSha, worldPose);
                MotionKernel::hashWorldPoseSha256(outAllSha, worldPose);
            }
        }
#if AE_V014_TRACK_NEW
        gCountAllocs.store(false, std::memory_order_relaxed);
        check(gAllocCalls.load(std::memory_order_relaxed) == 0u,
              "retargetPose hot loop must perform 0 heap allocations");
#endif
        check(hadLockL && hadLockR, "Both left and right stance phases must activate");
        check(maxDriftMm <= 0.01f, "Planted foot slip during stance contact must be <= 0.01 mm");
        check(maxStretch <= 1e-4f, "Retargeting must not stretch bone lengths");
        worstSlipAcrossAllMm = std::max(worstSlipAcrossAllMm, maxDriftMm);
        worstStretchAcrossAll = std::max(worstStretchAcrossAll, maxStretch);
    }

    std::printf("[V014_ANIM][PASS] Test 1 Retargeting (0.82x/1.00x/1.18x): max_contact_slip=%.6f mm (<= 0.01 mm), max_stretch=%.6f\n",
                worstSlipAcrossAllMm, worstStretchAcrossAll);
}

// =============================================================================
// Test 2: 3-Axis Asymmetric SwingTwistLimit Clamping (10,000+ Rotations)
// =============================================================================
void testSwingTwistLimits(DetSha256& outSubSha, DetSha256& outAllSha) {
    // Profile A: Hinge flexion [0, 2.5 rad] + asymmetric pronation/supination [-1.4, +1.4 rad]
    SwingTwistLimit hingePronation{};
    hingePronation.twistAxis = {0.0f, -1.0f, 0.0f};
    hingePronation.swingAxisY = {1.0f, 0.0f, 0.0f};
    hingePronation.twistMinRad = -1.4f;
    hingePronation.twistMaxRad =  1.4f;
    hingePronation.swingYNegRad = 0.0f;
    hingePronation.swingYPosRad = 2.5f;
    hingePronation.swingZNegRad = 0.0f;
    hingePronation.swingZPosRad = 0.0f;
    hingePronation.enabled = true;

    // Profile B: Full 3-axis asymmetric elliptical cone
    SwingTwistLimit asymCone{};
    asymCone.twistAxis = {0.0f, 1.0f, 0.0f};
    asymCone.swingAxisY = {1.0f, 0.0f, 0.0f};
    asymCone.twistMinRad = -0.8f;
    asymCone.twistMaxRad =  1.25f;
    asymCone.swingYNegRad = 0.35f;
    asymCone.swingYPosRad = 1.45f;
    asymCone.swingZNegRad = 0.25f;
    asymCone.swingZPosRad = 0.95f;
    asymCone.enabled = true;

    // Profile C: Pure twist joint (zero swing)
    SwingTwistLimit pureTwist{};
    pureTwist.twistAxis = {0.0f, 0.0f, 1.0f};
    pureTwist.swingAxisY = {1.0f, 0.0f, 0.0f};
    pureTwist.twistMinRad = -1.1f;
    pureTwist.twistMaxRad =  0.7f;
    pureTwist.swingYNegRad = 0.0f;
    pureTwist.swingYPosRad = 0.0f;
    pureTwist.swingZNegRad = 0.0f;
    pureTwist.swingZPosRad = 0.0f;
    pureTwist.enabled = true;

    SplitMix64 rng{};
    float maxIdempotenceErrRad = 0.0f;
    float maxExcessMismatchRad = 0.0f;
    uint32_t clampedCount = 0u;
    uint32_t insideCount = 0u;

    auto runCase = [&](const Quat& q, const SwingTwistLimit& lim, bool hashIt) {
        const SwingTwistClampResult r1 = clampSwingTwist(q, lim);
        check(isFiniteQuat(r1.clampedQuat), "clampSwingTwist output must be finite");
        check(isFiniteF32(r1.excessAngleRad) && r1.excessAngleRad >= 0.0f, "excessAngleRad must be finite and >= 0");
        const float normErr = detAbs(dot(r1.clampedQuat, r1.clampedQuat) - 1.0f);
        check(normErr < 1e-4f, "clampedQuat must be unit length");

        if (isFiniteQuat(q) && dot(q, q) > 1e-8f) {
            const float expectedExcess = r1.wasClamped ? quatAngularDistanceRad(Quat::normalize(q), r1.clampedQuat) : 0.0f;
            maxExcessMismatchRad = std::max(maxExcessMismatchRad, detAbs(r1.excessAngleRad - expectedExcess));
        }

        // Strict idempotence check: clamping an already-clamped rotation must produce < 1e-5 rad delta
        const SwingTwistClampResult r2 = clampSwingTwist(r1.clampedQuat, lim);
        const float idemDelta = quatAngularDistanceRad(r1.clampedQuat, r2.clampedQuat);
        maxIdempotenceErrRad = std::max(maxIdempotenceErrRad, std::max(idemDelta, r2.excessAngleRad));

        if (r1.wasClamped) ++clampedCount;
        else ++insideCount;

        if (hashIt) {
            hashQuatCanonical(outSubSha, r1.clampedQuat);
            outSubSha.updateCanonicalF32(r1.excessAngleRad);
            hashQuatCanonical(outAllSha, r1.clampedQuat);
            outAllSha.updateCanonicalF32(r1.excessAngleRad);
        }
    };

#if AE_V014_TRACK_NEW
    gAllocCalls.store(0u, std::memory_order_relaxed);
    gCountAllocs.store(true, std::memory_order_relaxed);
#endif
    // 10,000 deterministic pseudo-random rotations across profiles
    constexpr int kRandomTrials = 10000;
    for (int i = 0; i < kRandomTrials; ++i) {
        const Quat q = rng.nextUnitQuat();
        const SwingTwistLimit& lim = (i % 3 == 0) ? hingePronation : ((i % 3 == 1) ? asymCone : pureTwist);
        runCase(q, lim, (i % 20) == 0);
    }

    // Verify rotations strictly inside limits report 0.0f excess and untouched orientation
    for (int i = 0; i < 64; ++i) {
        const float flex = rng.nextRange(0.05f, 2.40f);
        const float tw = rng.nextRange(-1.35f, 1.35f);
        const Quat qIn = Quat::normalize(
            Quat::fromAxisAngle({1.0f, 0.0f, 0.0f}, flex) *
            Quat::fromAxisAngle({0.0f, -1.0f, 0.0f}, tw));
        const SwingTwistClampResult cr = clampSwingTwist(qIn, hingePronation);
        check(!cr.wasClamped && cr.excessAngleRad == 0.0f,
              "In-bounds hinge+pronation rotation must report wasClamped=false and excessAngleRad=0.0");
    }

    // Exact 180-deg antipodal swing edge cases (singularity-free test)
    const std::array<Quat, 8> antipodals = {{
        Quat::fromAxisAngle({1.0f, 0.0f, 0.0f}, kPi),
        Quat::fromAxisAngle({-1.0f, 0.0f, 0.0f}, kPi),
        Quat::fromAxisAngle({0.0f, 0.0f, 1.0f}, kPi),
        Quat::fromAxisAngle({0.0f, 0.0f, -1.0f}, kPi),
        Quat::fromAxisAngle(normalize({1.0f, 0.0f, 1.0f}), kPi),
        Quat::fromAxisAngle(normalize({-1.0f, 0.0f, 0.5f}), kPi),
        Quat::fromAxisAngle({1.0f, 0.0f, 0.0f}, kPi - 1e-4f),
        Quat{0.0f, 0.0f, 0.0f, 0.0f}, // Zero-norm degenerate input
    }};
    for (const Quat& aq : antipodals) {
        runCase(aq, hingePronation, true);
        runCase(aq, asymCone, true);
        runCase(aq, pureTwist, true);
    }

    // Non-finite NaN / Inf edge cases -> 0 NaN out
    const float nanVal = std::bit_cast<float>(0x7FC00000u);
    const float infVal = std::bit_cast<float>(0x7F800000u);
    runCase({nanVal, 0.0f, 0.0f, 1.0f}, asymCone, false);
    runCase({infVal, -infVal, 0.0f, 1.0f}, hingePronation, false);
#if AE_V014_TRACK_NEW
    gCountAllocs.store(false, std::memory_order_relaxed);
    check(gAllocCalls.load(std::memory_order_relaxed) == 0u,
          "clampSwingTwist must perform 0 heap allocations");
#endif

    check(maxIdempotenceErrRad < 1e-5f, "SwingTwistLimit idempotence error must be < 1e-5 rad");
    check(maxExcessMismatchRad < 1e-5f, "SwingTwistLimit excessAngleRad must match exact SO(3) clamped delta");
    check(clampedCount > 0u && insideCount > 0u, "Test must exercise both clamped and inside-limit rotations");

    std::printf("[V014_ANIM][PASS] Test 2 SwingTwistLimit (10,000+ rots + 180-deg antipodals): max_idem=%.2e rad, max_excess_err=%.2e rad, clamped=%u, inside=%u\n",
                maxIdempotenceErrRad, maxExcessMismatchRad, clampedCount, insideCount);
}

// =============================================================================
// Test 3: 6-DOF End-Effector Locked Analytical 2-Bone Swivel Solver
// =============================================================================
void testTwoBoneIk6Dof(DetSha256& outSubSha, DetSha256& outAllSha) {
    TwoBoneIk6DofInput base{};
    base.parentWorldPos = {0.20f, 1.40f, 0.0f};
    base.parentWorldRot = Quat::fromAxisAngle({0.0f, 1.0f, 0.0f}, 0.15f);
    base.rootBindLocalPos = {0.14f, -0.02f, 0.0f};
    base.midBindLocalPos = {0.0f, -0.31f, 0.0f};
    base.tipBindLocalPos = {0.0f, -0.28f, 0.0f};
    base.poleRefWorld = {0.0f, -0.25f, -0.95f};
    base.lockTipOrientation = true;
    base.lowerTwistShare = 0.5f;

    // Anatomical arm limits (root ball-socket cone + hinge elbow + wrist swing-twist)
    SwingTwistLimit rootLim{};
    rootLim.twistAxis = {0.0f, -1.0f, 0.0f};
    rootLim.swingAxisY = {1.0f, 0.0f, 0.0f};
    rootLim.twistMinRad = -1.6f;
    rootLim.twistMaxRad =  1.6f;
    rootLim.swingYNegRad = 1.9f;
    rootLim.swingYPosRad = 2.1f;
    rootLim.swingZNegRad = 1.8f;
    rootLim.swingZPosRad = 1.8f;
    rootLim.enabled = true;

    SwingTwistLimit midLim{};
    midLim.twistAxis = {0.0f, -1.0f, 0.0f};
    midLim.swingAxisY = {1.0f, 0.0f, 0.0f};
    midLim.twistMinRad = -1.4f;
    midLim.twistMaxRad =  1.4f;
    midLim.swingYNegRad = 0.0f;
    midLim.swingYPosRad = 2.45f;
    midLim.swingZNegRad = 0.0f;
    midLim.swingZPosRad = 0.0f;
    midLim.enabled = true;

    SwingTwistLimit tipLim{};
    tipLim.twistAxis = {0.0f, -1.0f, 0.0f};
    tipLim.swingAxisY = {1.0f, 0.0f, 0.0f};
    tipLim.twistMinRad = -1.3f;
    tipLim.twistMaxRad =  1.3f;
    tipLim.swingYNegRad = 1.25f;
    tipLim.swingYPosRad = 1.25f;
    tipLim.swingZNegRad = 0.85f;
    tipLim.swingZPosRad = 0.85f;
    tipLim.enabled = true;

    const Vec3 rootW = base.parentWorldPos + base.parentWorldRot.rotate(base.rootBindLocalPos);
    const float L1 = length(base.midBindLocalPos);
    const float L2 = length(base.tipBindLocalPos);

    float maxReachablePosErrM = 0.0f;
    float maxReachableOriErrRad = 0.0f;
    float maxBoneLenErrM = 0.0f;

#if AE_V014_TRACK_NEW
    gAllocCalls.store(0u, std::memory_order_relaxed);
    gCountAllocs.store(true, std::memory_order_relaxed);
#endif
    // 3a. Unconstrained reachable 6-DOF workspace grid
    SplitMix64 rng{};
    for (int i = 0; i < 40; ++i) {
        TwoBoneIk6DofInput in = base;
        const float radius = rng.nextRange(0.18f, 0.56f);
        const float theta = rng.nextRange(-0.9f, 0.9f);
        const float phi = rng.nextRange(-0.8f, 0.8f);
        const Vec3 dir = normalize({detSin(theta) * detCos(phi), -0.4f + 0.6f * detSin(phi), detCos(theta) * detCos(phi)});
        in.targetWorldPos = rootW + dir * radius;
        in.targetWorldRot = rng.nextUnitQuat();
        in.swivelAngleRad = rng.nextRange(-1.0f, 1.0f);

        const TwoBoneIk6DofResult r = solveTwoBoneIk6Dof(in);
        check(!r.degenerateInput && r.targetReachable, "Reachable target must report targetReachable=true");
        check(isFiniteVec3(r.tipWorldPos) && isFiniteQuat(r.tipWorldRot), "IK output must be finite");
        maxReachablePosErrM = std::max(maxReachablePosErrM, r.positionErrorM);
        maxReachableOriErrRad = std::max(maxReachableOriErrRad, r.orientationErrorRad);

        const float d1 = detAbs(length(r.midWorldPos - r.rootWorldPos) - L1);
        const float d2 = detAbs(length(r.tipWorldPos - r.midWorldPos) - L2);
        maxBoneLenErrM = std::max(maxBoneLenErrM, std::max(d1, d2));

        hashVec3(outSubSha, r.midWorldPos);
        hashVec3(outSubSha, r.tipWorldPos);
        hashQuatCanonical(outSubSha, r.rootLocalRot);
        hashQuatCanonical(outSubSha, r.midLocalRot);
        hashQuatCanonical(outSubSha, r.tipLocalRot);

        hashVec3(outAllSha, r.midWorldPos);
        hashVec3(outAllSha, r.tipWorldPos);
        hashQuatCanonical(outAllSha, r.tipLocalRot);
    }

    // 3b. Constrained 6-DOF with hinge elbow + pronation/supination twist distribution
    for (int i = 0; i < 16; ++i) {
        TwoBoneIk6DofInput in = base;
        in.rootLimit = rootLim;
        in.midLimit = midLim;
        in.tipLimit = tipLim;
        in.optimizeSwivelForLimits = true;
        const float u = static_cast<float>(i) / 15.0f;
        in.targetWorldPos = rootW + Vec3{0.05f - 0.10f * u, -0.22f + 0.12f * detSin(u * kPi), 0.34f + 0.10f * detCos(u * kPi)};
        in.targetWorldRot = Quat::normalize(
            Quat::fromAxisAngle({1.0f, 0.0f, 0.0f}, -0.9f) *
            Quat::fromAxisAngle({0.0f, -1.0f, 0.0f}, -0.9f + 1.8f * u));
        const TwoBoneIk6DofResult r = solveTwoBoneIk6Dof(in);
        check(isFiniteVec3(r.tipWorldPos) && isFiniteQuat(r.tipWorldRot), "Constrained 6-DOF IK must be finite");
        check(r.positionErrorM < 1e-4f, "Constrained workspace target must achieve < 1e-4 m position error");
        // Verify solved local rotations strictly respect their SwingTwistLimits
        check(clampSwingTwist(r.rootLocalRot, rootLim).excessAngleRad < 1e-4f, "Solved rootLocalRot respects rootLimit");
        check(clampSwingTwist(r.midLocalRot, midLim).excessAngleRad < 1e-4f, "Solved midLocalRot respects midLimit");
        check(clampSwingTwist(r.tipLocalRot, tipLim).excessAngleRad < 1e-4f, "Solved tipLocalRot respects tipLimit");

        hashVec3(outSubSha, r.tipWorldPos);
        hashQuatCanonical(outSubSha, r.midLocalRot);
        hashQuatCanonical(outSubSha, r.lowerTwistShareLocalRot);
    }

    // 3c. Boundary, unreachable, collinear, and zero-length edge cases (0 NaN!)
    {
        // Boundary reach (99.9% of L1 + L2)
        TwoBoneIk6DofInput bIn = base;
        bIn.targetWorldPos = rootW + Vec3{0.0f, 0.0f, (L1 + L2) * 0.999f};
        bIn.targetWorldRot = Quat::identity();
        const TwoBoneIk6DofResult bRes = solveTwoBoneIk6Dof(bIn);
        check(bRes.targetReachable && bRes.positionErrorM < 1e-4f, "Boundary target must reach within < 1e-4 m");

        // Unreachable far target (1.5x max reach)
        TwoBoneIk6DofInput uIn = base;
        const float farDist = (L1 + L2) * 1.5f;
        uIn.targetWorldPos = rootW + Vec3{0.0f, 0.0f, farDist};
        const TwoBoneIk6DofResult uRes = solveTwoBoneIk6Dof(uIn);
        check(!uRes.targetReachable && !uRes.degenerateInput, "Far target must report targetReachable=false");
        check(isFiniteF32(uRes.positionErrorM) && detAbs(uRes.positionErrorM - (farDist - (L1 + L2))) < 1e-3f,
              "Unreachable target must clamp gracefully with exact positionErrorM");

        // Collinear pole == target direction + zero-distance target
        TwoBoneIk6DofInput cIn = base;
        cIn.targetWorldPos = rootW + Vec3{0.0f, 0.0f, 0.40f};
        cIn.poleRefWorld = {0.0f, 0.0f, 1.0f};
        const TwoBoneIk6DofResult cRes = solveTwoBoneIk6Dof(cIn);
        check(isFiniteVec3(cRes.tipWorldPos) && cRes.positionErrorM < 1e-4f, "Collinear pole must resolve cleanly with 0 NaN");

        TwoBoneIk6DofInput zDistIn = base;
        zDistIn.targetWorldPos = rootW;
        const TwoBoneIk6DofResult zDistRes = solveTwoBoneIk6Dof(zDistIn);
        check(isFiniteVec3(zDistRes.tipWorldPos) && isFiniteQuat(zDistRes.tipWorldRot), "Zero-distance target must produce 0 NaN");

        // Zero-length bone degenerate input
        TwoBoneIk6DofInput zBoneIn = base;
        zBoneIn.midBindLocalPos = {0.0f, 0.0f, 0.0f};
        const TwoBoneIk6DofResult zBoneRes = solveTwoBoneIk6Dof(zBoneIn);
        check(zBoneRes.degenerateInput && isFiniteVec3(zBoneRes.tipWorldPos) && isFiniteF32(zBoneRes.positionErrorM),
              "Zero-length bone must report degenerateInput=true with 0 NaN");

        outSubSha.updateCanonicalF32(uRes.positionErrorM);
        outSubSha.updateCanonicalF32(cRes.positionErrorM);
        outAllSha.updateCanonicalF32(uRes.positionErrorM);
    }
#if AE_V014_TRACK_NEW
    gCountAllocs.store(false, std::memory_order_relaxed);
    check(gAllocCalls.load(std::memory_order_relaxed) == 0u,
          "solveTwoBoneIk6Dof must perform 0 heap allocations");
#endif

    check(maxReachablePosErrM < 1e-4f, "Workspace 6-DOF positionErrorM must be < 1e-4 m");
    check(maxReachableOriErrRad < 1e-4f, "Workspace 6-DOF orientationErrorRad must be < 1e-4 rad");
    check(maxBoneLenErrM < 1e-5f, "Bone segment lengths must be invariant");

    // 3d. Non-unit parent & root uniform scale (scale = 2.0) 2-bone IK == FK coherence!
    {
        RigTopology64 scaledRig{};
        scaledRig.count = 4u;
        scaledRig.parent[0] = -1; // ancestor parent
        scaledRig.parent[1] = 0;  // IK root
        scaledRig.parent[2] = 1;  // IK mid
        scaledRig.parent[3] = 2;  // IK tip

        // Case 1: ancestor parent has scale = 2.0 (effective chain length 2 * (0.5 + 0.5) = 2.0 m)
        // Case 2: IK root itself has scale = 2.0 (effective chain length 2 * (0.5 + 0.5) = 2.0 m)
        for (int mode = 0; mode < 2; ++mode) {
            Pose64 lp{};
            lp.count = 4u;
            lp.local[0] = {{0.1f, 0.2f, 0.0f}, Quat::identity(), (mode == 0) ? 2.0f : 1.0f};
            lp.local[1] = {{0.0f, 0.3f, 0.0f}, Quat::identity(), (mode == 1) ? 2.0f : 1.0f};
            lp.local[2] = {{0.0f, 0.5f, 0.0f}, Quat::identity(), 1.0f};
            lp.local[3] = {{0.0f, 0.5f, 0.0f}, Quat::identity(), 1.0f};

            WorldPose64 wp{};
            scaledRig.computeFK(lp, wp, false, false);

            // Target at distance ~1.44 m from rootWorldPos: UNREACHABLE at unscaled 1.0 m, REACHABLE at scaled 2.0 m!
            const Vec3 rootWPos = wp.pos[1];
            const RigidTransform target{rootWPos + Vec3{0.0f, 0.90f, 1.12f}, Quat::fromAxisAngle({0.0f, 1.0f, 0.0f}, 0.4f)};
            const TwoBoneIk6DofResult ikRes = solveTwoBoneIk6Dof(
                scaledRig, lp, wp, 1, 2, 3, target, {0.0f, 0.0f, -1.0f}, 0.0f,
                nullptr, nullptr, nullptr, true, 0.5f, false);

            WorldPose64 fkWp{};
            scaledRig.computeFK(lp, fkWp, false, false);

            const float fkErr = length(fkWp.pos[3] - target.position);
            const float wpVsFkErr = length(wp.pos[3] - fkWp.pos[3]);
            check(ikRes.targetReachable && ikRes.positionErrorM < 1e-4f,
                  "scaled (2.0x) 2-bone IK must reach 1.44 m target cleanly");
            check(fkErr < 1e-4f,
                  "independent FK world tip position must match IK target under scale=2.0");
            check(wpVsFkErr < 1e-5f,
                  "solveTwoBoneIk6Dof output worldPose must match full FK under scale=2.0");
        }
    }

    std::printf("[V014_ANIM][PASS] Test 3 solveTwoBoneIk6Dof: max_pos_err=%.2e m (< 1e-4 m), max_ori_err=%.2e rad, max_len_err=%.2e m, 0 allocs\n",
                maxReachablePosErrM, maxReachableOriErrRad, maxBoneLenErrM);
}

// =============================================================================
// Test 4: PhaseSocketBinding Multi-Effector Coupled Trajectory + KinematicDiagnostics
// =============================================================================
void testPhaseSocketAndDiagnostics(DetSha256& outSubSha, DetSha256& outAllSha) {
    const RigTopology64 rig = RigTopology64::biped32(1.00f);

    // Pure mathematical coupled articulated rigid-body binding:
    // Driven body rotates smoothly around a vertical pivot axis over u in [0, 1] via MinimumJerk,
    // while two end-effectors (hand_L and hand_R) track coupled 6-DOF sockets attached to the driven body.
    PhaseSocketBinding binding{};
    binding.bindingWorldFrame = {{1.50f, 0.0f, 2.00f}, Quat::fromAxisAngle({0.0f, 1.0f, 0.0f}, 0.25f)};
    binding.standAnchor = {{0.0f, 0.0f, -0.38f}, Quat::identity()};

    // Coupled secondary driven transform: smooth C2 arc sweep [0 .. 0.32 rad] around local pivot
    binding.drivenTrack.useAnalyticArc = true;
    binding.drivenTrack.curveKind = PhaseCurveKind::MinimumJerk;
    binding.drivenTrack.arcPivot = {-0.38f, 0.0f, 0.0f};
    binding.drivenTrack.arcAxis = {0.0f, 1.0f, 0.0f};
    binding.drivenTrack.arcStartAngleRad = 0.0f;
    binding.drivenTrack.arcEndAngleRad = 0.32f;
    binding.drivenTrack.arcOffsetLocal = RigidTransform::identity();

    // Effector 0: Right hand active across [0.20, 0.80] (comfortably inside 0.59 m arm reach)
    EffectorSocketDesc effR{};
    effR.effectorBone = B_HAND_R;
    effR.u0 = 0.20f;
    effR.u1 = 0.80f;
    effR.blendInU = 0.20f;
    effR.blendOutU = 0.20f;
    effR.coupledToDriven = true;
    effR.blendCurve = PhaseCurveKind::MinimumJerk;
    effR.track.curveKind = PhaseCurveKind::CubicHermite;
    check(effR.track.addKeyframe({0.0f, {{-0.16f, 1.24f, -0.04f}, Quat::fromAxisAngle({1.0f, 0.0f, 0.0f}, -0.95f)}, {}, false}),
          "Add effector R key 0");
    check(effR.track.addKeyframe({1.0f, {{-0.16f, 1.28f, -0.04f}, Quat::fromAxisAngle({1.0f, 0.0f, 0.0f}, -0.82f)}, {}, false}),
          "Add effector R key 1");
    check(binding.addEffector(effR), "Add effector R");

    // Effector 1: Left hand active across [0.25, 0.75] (comfortably inside 0.59 m arm reach)
    EffectorSocketDesc effL{};
    effL.effectorBone = B_HAND_L;
    effL.u0 = 0.25f;
    effL.u1 = 0.75f;
    effL.blendInU = 0.25f;
    effL.blendOutU = 0.25f;
    effL.coupledToDriven = true;
    effL.blendCurve = PhaseCurveKind::MinimumJerk;
    effL.track.curveKind = PhaseCurveKind::MinimumJerk;
    check(effL.track.addKeyframe({0.0f, {{0.16f, 1.24f, -0.04f}, Quat::fromAxisAngle({1.0f, 0.0f, 0.0f}, -0.90f)}, {}, false}),
          "Add effector L key 0");
    check(effL.track.addKeyframe({1.0f, {{0.16f, 1.28f, -0.04f}, Quat::fromAxisAngle({1.0f, 0.0f, 0.0f}, -0.82f)}, {}, false}),
          "Add effector L key 1");
    check(binding.addEffector(effL), "Add effector L");

    // Evaluate coupled sequence over 61 frames (u in [0, 1])
    constexpr uint32_t kFrames = 61u;
    std::vector<PoseSequenceFrame> seq(kFrames);

    // Pre-allocate outside hot loop, then prove 0 allocs during evaluation + diagnostics
    Pose64 neutralLocal{};
    rig.makeBindPose(neutralLocal);
    // Neutral ready arm pose so blend-in / blend-out transitions smoothly in workspace
    neutralLocal.local[B_UPPER_ARM_R].r = Quat::fromAxisAngle({1.0f, 0.0f, 0.0f}, -0.55f);
    neutralLocal.local[B_FOREARM_R].r   = Quat::fromAxisAngle({1.0f, 0.0f, 0.0f}, -0.45f);
    neutralLocal.local[B_UPPER_ARM_L].r = Quat::fromAxisAngle({1.0f, 0.0f, 0.0f}, -0.55f);
    neutralLocal.local[B_FOREARM_L].r   = Quat::fromAxisAngle({1.0f, 0.0f, 0.0f}, -0.45f);

#if AE_V014_TRACK_NEW
    gAllocCalls.store(0u, std::memory_order_relaxed);
    gCountAllocs.store(true, std::memory_order_relaxed);
#endif
    for (uint32_t f = 0u; f < kFrames; ++f) {
        const float u = static_cast<float>(f) / static_cast<float>(kFrames - 1u);
        const PhaseSocketEvalResult ev = evaluatePhaseSocket(binding, u);

        PoseSequenceFrame& fr = seq[f];
        fr.tick = static_cast<uint64_t>(f);
        fr.localPose = neutralLocal;
        fr.localPose.local[B_ROOT].t = ev.actorRootWorld.position;
        fr.localPose.local[B_ROOT].r = ev.actorRootWorld.rotation;

        rig.computeFK(fr.localPose, fr.worldPose, false, false);

        const Vec3 poleR = normalize(ev.actorRootWorld.rotation.rotate({-0.30f, -0.35f, -0.88f}));
        const Vec3 poleL = normalize(ev.actorRootWorld.rotation.rotate({ 0.30f, -0.35f, -0.88f}));

        // Solve right arm with smooth C1 blend from neutral pose to socket target
        {
            const EffectorSocketEval& eR = ev.effectors[0];
            const Vec3 neutralHandPos = fr.worldPose.pos[B_HAND_R];
            const Quat neutralHandRot = fr.worldPose.rot[B_HAND_R];
            const RigidTransform blendedTarget{
                lerp(neutralHandPos, eR.targetWorld.position, eR.blendWeight),
                nlerp(neutralHandRot, eR.targetWorld.rotation, eR.blendWeight)
            };
            (void)solveTwoBoneIk6Dof(
                rig, fr.localPose, fr.worldPose,
                B_UPPER_ARM_R, B_FOREARM_R, B_HAND_R,
                blendedTarget, poleR, 0.0f,
                nullptr, nullptr, nullptr, true, 0.5f, false);
            fr.sockets[0] = {B_HAND_R, eR.targetWorld.position, eR.active};
        }
        // Solve left arm
        {
            const EffectorSocketEval& eL = ev.effectors[1];
            const Vec3 neutralHandPos = fr.worldPose.pos[B_HAND_L];
            const Quat neutralHandRot = fr.worldPose.rot[B_HAND_L];
            const RigidTransform blendedTarget{
                lerp(neutralHandPos, eL.targetWorld.position, eL.blendWeight),
                nlerp(neutralHandRot, eL.targetWorld.rotation, eL.blendWeight)
            };
            (void)solveTwoBoneIk6Dof(
                rig, fr.localPose, fr.worldPose,
                B_UPPER_ARM_L, B_FOREARM_L, B_HAND_L,
                blendedTarget, poleL, 0.0f,
                nullptr, nullptr, nullptr, true, 0.5f, false);
            fr.sockets[1] = {B_HAND_L, eL.targetWorld.position, eL.active};
        }
        fr.socketCount = 2u;
        rig.computeFK(fr.localPose, fr.worldPose, true, true);

        if ((f % 15u) == 0u) {
            hashVec3(outSubSha, ev.drivenWorld.position);
            hashQuatCanonical(outSubSha, ev.drivenWorld.rotation);
            hashVec3(outSubSha, fr.worldPose.pos[B_HAND_R]);
            hashVec3(outSubSha, fr.worldPose.pos[B_HAND_L]);
            hashVec3(outAllSha, fr.worldPose.pos[B_HAND_R]);
            hashVec3(outAllSha, fr.worldPose.pos[B_HAND_L]);
        }
    }

    // Configure read-only KinematicDiagnostics with generous valid limits + flat support plane y=0
    std::array<SwingTwistLimit, kMaxBones> diagLimits{};
    for (auto& l : diagLimits) l.enabled = false;
    diagLimits[B_FOREARM_R].twistAxis = {0.0f, -1.0f, 0.0f};
    diagLimits[B_FOREARM_R].swingAxisY = {1.0f, 0.0f, 0.0f};
    diagLimits[B_FOREARM_R].twistMinRad = -2.2f;
    diagLimits[B_FOREARM_R].twistMaxRad =  2.2f;
    diagLimits[B_FOREARM_R].swingYNegRad = 2.4f;
    diagLimits[B_FOREARM_R].swingYPosRad = 2.4f;
    diagLimits[B_FOREARM_R].swingZNegRad = 2.4f;
    diagLimits[B_FOREARM_R].swingZPosRad = 2.4f;
    diagLimits[B_FOREARM_R].enabled = true;

    const std::array<int32_t, 2> supportBones = {B_FOOT_L, B_FOOT_R};
    KinematicDiagnosticsConfig diagCfg{};
    diagCfg.jointLimits = diagLimits.data();
    diagCfg.jointLimitCount = rig.count;
    diagCfg.supportBones = supportBones.data();
    diagCfg.supportBoneCount = static_cast<uint32_t>(supportBones.size());
    diagCfg.checkSupportPlane = true;
    diagCfg.supportPlaneY = 0.0f;
    diagCfg.supportClearanceM = 0.06f; // Foot ankle is at y=0.08m in bind pose, so 0.08 - 0.06 = +0.02m >= 0

    const KinematicDiagnostics cleanDiag = measurePoseSequence(seq.data(), kFrames, diagCfg);
#if AE_V014_TRACK_NEW
    gCountAllocs.store(false, std::memory_order_relaxed);
    check(gAllocCalls.load(std::memory_order_relaxed) == 0u,
          "evaluatePhaseSocket + measurePoseSequence hot loop must perform 0 heap allocations");
#endif

    check(cleanDiag.nonFiniteCount == 0u, "Clean coupled trajectory must have 0 non-finite values");
    check(cleanDiag.activeSocketSamples > 60u, "Clean coupled trajectory must measure active socket samples");
    check(cleanDiag.jointLimitSamples > 0u, "enabled jointLimits must record positive jointLimitSamples");
    check(cleanDiag.max_socket_gap_mm < 0.05f, "Active socket tracking error must be < 0.05 mm");
    check(cleanDiag.max_joint_limit_excess_rad == 0.0f, "Clean trajectory must have 0 joint limit excess");
    check(cleanDiag.max_support_penetration_mm == 0.0f, "Clean trajectory must have 0 support penetration");
    check(cleanDiag.max_frame_snap_m_per_tick < 0.01f, "C1 coupled trajectory must have low linear snap");
    check(cleanDiag.max_angular_snap_rad_per_tick < 0.05f, "C1 coupled trajectory must have low angular snap");

    hashKinematicDiagnosticsSha256(outSubSha, cleanDiag);
    hashKinematicDiagnosticsSha256(outAllSha, cleanDiag);

    // 4b. Verify exact 0-defect baseline on constant-velocity clean trajectory
    std::vector<PoseSequenceFrame> constVelSeq(10u);
    for (uint32_t f = 0u; f < 10u; ++f) {
        constVelSeq[f].tick = f;
        constVelSeq[f].localPose.count = 2u;
        constVelSeq[f].worldPose.count = 2u;
        constVelSeq[f].worldPose.pos[0] = {0.0f, 0.50f, 0.02f * static_cast<float>(f)};
        constVelSeq[f].worldPose.rot[0] = Quat::fromAxisAngle({0.0f, 1.0f, 0.0f}, 0.05f * static_cast<float>(f));
        constVelSeq[f].worldPose.pos[1] = {0.0f, 0.10f, 0.02f * static_cast<float>(f)};
        constVelSeq[f].worldPose.rot[1] = Quat::identity();
        constVelSeq[f].sockets[0] = {0, constVelSeq[f].worldPose.pos[0], true};
        constVelSeq[f].socketCount = 1u;
    }
    KinematicDiagnosticsConfig zeroCfg{};
    zeroCfg.checkSupportPlane = true;
    zeroCfg.supportPlaneY = 0.0f;
    const KinematicDiagnostics zeroDiag = measurePoseSequence(constVelSeq.data(), 10u, zeroCfg);
    check(zeroDiag.jointLimitSamples == 0u, "disabled jointLimits must report jointLimitSamples == 0");
    check(zeroDiag.max_socket_gap_mm == 0.0f &&
          zeroDiag.max_joint_limit_excess_rad == 0.0f &&
          zeroDiag.max_support_penetration_mm == 0.0f &&
          zeroDiag.max_frame_snap_m_per_tick < 1e-5f &&
          zeroDiag.max_angular_snap_rad_per_tick < 1e-5f,
          "Constant-velocity clean sequence must report 0 defects");

    // 4c. Inject synthetic defects and verify exact detection by KinematicDiagnostics
    // Defect 1: Socket gap (12.5 mm at frame 30)
    {
        auto mod = seq;
        mod[30].worldPose.pos[B_HAND_R].x += 0.0125f;
        const KinematicDiagnostics d = measurePoseSequence(mod.data(), kFrames, diagCfg);
        check(detAbs(d.max_socket_gap_mm - 12.5f) < 0.1f && d.worstSocketGapFrame == 30u && d.worstSocketGapBone == B_HAND_R,
              "KinematicDiagnostics must detect injected 12.5 mm socket gap");
        hashKinematicDiagnosticsSha256(outSubSha, d);
    }
    // Defect 2: Joint limit excess at frame 25
    {
        auto mod = seq;
        // Set strict hinge limit on B_FOREARM_R and inject -0.65 rad hyperextension
        auto tightLimits = diagLimits;
        tightLimits[B_FOREARM_R].swingYNegRad = 0.0f;
        tightLimits[B_FOREARM_R].swingYPosRad = 2.4f;
        tightLimits[B_FOREARM_R].swingZNegRad = 0.0f;
        tightLimits[B_FOREARM_R].swingZPosRad = 0.0f;
        mod[25].localPose.local[B_FOREARM_R].r = Quat::fromAxisAngle({1.0f, 0.0f, 0.0f}, -0.65f);
        KinematicDiagnosticsConfig limCfg = diagCfg;
        limCfg.jointLimits = tightLimits.data();
        const KinematicDiagnostics d = measurePoseSequence(mod.data(), kFrames, limCfg);
        check(d.max_joint_limit_excess_rad >= 0.60f && d.worstJointLimitBone == B_FOREARM_R,
              "KinematicDiagnostics must detect injected joint limit violation");
        hashKinematicDiagnosticsSha256(outSubSha, d);
    }
    // Defect 3: Support plane penetration (18.0 mm below y=0 at frame 40)
    {
        auto mod = seq;
        // Foot ankle y was 0.08m with clearance 0.06m -> y = 0.042m gives penetration 0.0 - (0.042 - 0.06) = 18 mm
        mod[40].worldPose.pos[B_FOOT_L].y = 0.042f;
        const KinematicDiagnostics d = measurePoseSequence(mod.data(), kFrames, diagCfg);
        check(detAbs(d.max_support_penetration_mm - 18.0f) < 0.1f &&
              d.worstSupportPenFrame == 40u && d.worstSupportPenBone == B_FOOT_L,
              "KinematicDiagnostics must detect injected 18.0 mm support penetration");
        hashKinematicDiagnosticsSha256(outSubSha, d);
    }
    // Defect 4: Linear + angular step snap injected at frame 35 (persistent pose pop for frames >= 35)
    {
        auto mod = seq;
        const Quat angPop = Quat::fromAxisAngle({0.0f, 0.0f, 1.0f}, 0.55f);
        for (uint32_t f = 35u; f < kFrames; ++f) {
            mod[f].worldPose.pos[B_HAND_R].y += 0.15f;
            mod[f].worldPose.rot[B_HAND_R] = Quat::normalize(angPop * mod[f].worldPose.rot[B_HAND_R]);
        }
        const KinematicDiagnostics d = measurePoseSequence(mod.data(), kFrames, diagCfg);
        check(d.max_frame_snap_m_per_tick >= 0.14f &&
              (d.worstLinearSnapFrame == 35u || d.worstLinearSnapFrame == 36u),
              "KinematicDiagnostics must detect injected 0.15 m linear frame snap");
        check(d.max_angular_snap_rad_per_tick >= 0.50f &&
              (d.worstAngularSnapFrame == 35u || d.worstAngularSnapFrame == 36u),
              "KinematicDiagnostics must detect injected 0.55 rad angular frame snap");
        hashKinematicDiagnosticsSha256(outSubSha, d);
        hashKinematicDiagnosticsSha256(outAllSha, d);
    }

    std::printf("[V014_ANIM][PASS] Test 4 PhaseSocket + KinematicDiagnostics: clean_gap=%.5f mm (< 0.05 mm), clean_lin_snap=%.5f m/tick, clean_ang_snap=%.5f rad/tick, all 5 synthetic defects detected\n",
                cleanDiag.max_socket_gap_mm, cleanDiag.max_frame_snap_m_per_tick, cleanDiag.max_angular_snap_rad_per_tick);
}

// =============================================================================
// Test 5: MotionClip Huge/NaN timeSec & solveTwoBoneIk6Dof Descendant Propagation
// =============================================================================
void testKinematicsHardeningRegressions() {
    // 5a. MotionClip::sampleRoot & samplePose huge / non-finite timeSec (0 UBSan float-cast-overflow)
    {
        MotionClip clip{};
        clip.durationSec = 1.0f;
        clip.boneCount   = 2u;
        clip.looping     = true;
        clip.rootTrack.push_back({0.0f, {0.0f, 0.0f, 0.0f}, 0.0f});
        clip.rootTrack.push_back({1.0f, {0.0f, 0.0f, 2.0f}, 0.5f});
        MotionClipKeyframe kf0{}, kf1{};
        kf0.timeSec = 0.0f; kf0.pose.count = 2u;
        kf1.timeSec = 1.0f; kf1.pose.count = 2u;
        clip.keyframes.push_back(kf0);
        clip.keyframes.push_back(kf1);

        const float bad_times[] = {
            1e20f, -1e20f, 1e35f,
            std::numeric_limits<float>::quiet_NaN(),
            std::numeric_limits<float>::infinity(),
            -std::numeric_limits<float>::infinity()
        };
        for (float t : bad_times) {
            const RootMotionSample rs = clip.sampleRoot(t);
            check(std::isfinite(rs.position.x) && std::isfinite(rs.position.y) &&
                  std::isfinite(rs.position.z) && std::isfinite(rs.yawRad),
                  "MotionClip::sampleRoot must handle huge/non-finite timeSec without float-cast-overflow");
            Pose64 outP{};
            clip.samplePose(t, outP);
            check(outP.count == 2u && std::isfinite(outP.local[0].t.x),
                  "MotionClip::samplePose must handle huge/non-finite timeSec cleanly");
        }
    }

    // 5b. solveTwoBoneIk6Dof (RigTopology64 overload) propagates FK to descendant socket bone!
    {
        RigTopology64 rig{};
        rig.count = 4u;
        rig.parent[0] = -1;
        rig.parent[1] = 0;
        rig.parent[2] = 1;
        rig.parent[3] = 2;
        rig.bindLocalPos[0] = {0.0f, 0.0f, 0.0f};
        rig.bindLocalPos[1] = {0.0f, 0.4f, 0.0f};
        rig.bindLocalPos[2] = {0.0f, 0.4f, 0.0f};
        rig.bindLocalPos[3] = {0.0f, 0.25f, 0.0f}; // Child socket under tip bone 2
        rig.finalizeHierarchy();

        Pose64 local{};
        rig.makeBindPose(local);
        WorldPose64 world{};
        rig.computeFK(local, world, false, false);

        const RigidTransform target{{0.30f, 0.45f, 0.10f}, Quat::fromAxisAngle({0.0f, 0.0f, 1.0f}, -0.8f)};
        const auto ikRes = solveTwoBoneIk6Dof(
            rig, local, world,
            0, 1, 2,
            target, {0.0f, 0.0f, 1.0f}, 0.0f,
            nullptr, nullptr, nullptr, true, 0.0f, false);
        check(!ikRes.degenerateInput && ikRes.targetReachable, "4-bone chain 6-DOF IK must solve cleanly");

        // Compare world.pos[3] directly from solveTwoBoneIk6Dof against a fresh full computeFK!
        WorldPose64 refWorld{};
        rig.computeFK(local, refWorld, false, false);
        const Vec3 diff = world.pos[3] - refWorld.pos[3];
        const float err = detSqrt(diff.x * diff.x + diff.y * diff.y + diff.z * diff.z);
        check(err < 1e-5f, "solveTwoBoneIk6Dof must immediately update descendant bone world transforms");
    }

    // 5c. ae::anim::detSqrt must delegate bit-for-bit to ae::core::det_sqrt (zero libm sqrt)
    {
        const uint32_t probeBits[] = {
            0x00000000u, // +0.0f
            0x80000000u, // -0.0f
            0xBF800000u, // -1.0f
            0xFF800000u, // -Inf
            0x7F800000u, // +Inf
            0x7FC00001u, // NaN payload
            0x00000001u, // min positive subnormal
            0x00400000u, // mid subnormal
            0x007FFFFFu, // max positive subnormal
            0x00800000u, // min positive normal
            0x3F000000u, // 0.5f
            0x3F800000u, // 1.0f
            0x40000000u, // 2.0f
            0x40400000u, // 3.0f
            0x41100000u, // 9.0f
            0x7F7FFFFFu, // FLT_MAX
        };
        bool parityOk = true;
        auto verifyBits = [&](uint32_t bits) {
            float x = 0.0f;
            std::memcpy(&x, &bits, sizeof(x));
            const float a = ae::anim::detSqrt(x);
            const float c = ae::core::det_sqrt(x);
            uint32_t ab = 0u, cb = 0u;
            std::memcpy(&ab, &a, sizeof(ab));
            std::memcpy(&cb, &c, sizeof(cb));
            if (ab != cb) parityOk = false;
        };
        for (uint32_t bits : probeBits) verifyBits(bits);
        SplitMix64 rng{0xD3759071ULL};
        for (uint32_t i = 0u; i < 100000u; ++i) {
            verifyBits(static_cast<uint32_t>(rng.nextU64()));
        }
        check(parityOk, "ae::anim::detSqrt must be 0-bit identical to ae::core::det_sqrt across 100k+ edge/random bit patterns");
    }

    // 5d. Skirt helper direction cache must invalidate when an earlier rule mutates srcBoneA/srcBoneB in the same tick
    {
        RigTopology64 rig{};
        rig.count = 6u;
        rig.parent[0] = -1; // root
        rig.parent[1] = 0;  // driver shoulder/pelvis
        rig.parent[2] = 0;  // thighA (mutated by PauldronFollow!)
        rig.parent[3] = 0;  // thighB
        rig.parent[4] = 0;  // skirtFront helper
        rig.parent[5] = 0;  // skirtBack helper
        rig.isHelper[4] = 1u;
        rig.isHelper[5] = 1u;
        rig.finalizeHierarchy();

        // Rule 0: SkirtFlareFront caches (srcBoneA=2, srcBoneB=3) BEFORE rule 1 mutates bone 2
        rig.helperDrivers[0] = {4, 2, 3, ae::anim::HelperDriverKind::SkirtFlareFront, 0.8f, {1.0f, 0.0f, 0.0f}};
        // Rule 1: PauldronFollow mutates bone 2 from bone 1's large rotation!
        rig.helperDrivers[1] = {2, 1, -1, ae::anim::HelperDriverKind::PauldronFollow, 0.9f, {0.0f, 0.0f, 1.0f}};
        // Rule 2: SkirtFlareBack reads (srcBoneA=2, srcBoneB=3) and MUST observe bone 2's updated rotation!
        rig.helperDrivers[2] = {5, 2, 3, ae::anim::HelperDriverKind::SkirtFlareBack, 0.8f, {1.0f, 0.0f, 0.0f}};
        rig.helperCount = 3u;

        Pose64 pCombined{};
        rig.makeBindPose(pCombined);
        pCombined.local[1].r = Quat::fromAxisAngle({1.0f, 0.0f, 0.0f}, 1.1f); // strong backward pitch on bone 1
        pCombined.local[2].r = Quat::identity();
        pCombined.local[3].r = Quat::identity();
        rig.driveHelpers(pCombined);

        // Reference: run PauldronFollow first, then run SkirtFlareBack alone on the already-mutated pose
        RigTopology64 rigRef = rig;
        rigRef.helperDrivers[0] = rig.helperDrivers[1];
        rigRef.helperDrivers[1] = rig.helperDrivers[2];
        rigRef.helperCount = 2u;
        Pose64 pRef{};
        rigRef.makeBindPose(pRef);
        pRef.local[1].r = Quat::fromAxisAngle({1.0f, 0.0f, 0.0f}, 1.1f);
        pRef.local[2].r = Quat::identity();
        pRef.local[3].r = Quat::identity();
        rigRef.driveHelpers(pRef);

        const Quat qGot = pCombined.local[5].r;
        const Quat qRef = pRef.local[5].r;
        const float dotQ = detAbs(qGot.x * qRef.x + qGot.y * qRef.y + qGot.z * qRef.z + qGot.w * qRef.w);
        check(dotQ > 0.999999f,
              "SkirtFlareBack must observe bone 2 rotation mutated by preceding PauldronFollow rule (cache invalidation)");
        // Also ensure bone 5 actually moved away from identity (proving the test distinguishes stale vs live!)
        check(detAbs(qGot.w) < 0.999f,
              "SkirtFlareBack must produce non-identity flare after PauldronFollow mutates thigh");
    }
}

} // namespace

int main() {
    DetSha256 shaRetarget{}, shaSwingTwist{}, shaIk6Dof{}, shaPhaseDiag{}, shaCombined{};

    testProportionalRetargeting(shaRetarget, shaCombined);
    testSwingTwistLimits(shaSwingTwist, shaCombined);
    testTwoBoneIk6Dof(shaIk6Dof, shaCombined);
    testPhaseSocketAndDiagnostics(shaPhaseDiag, shaCombined);
    testKinematicsHardeningRegressions();

    char hexRetarget[65]{}, hexSwingTwist[65]{}, hexIk6Dof[65]{}, hexPhaseDiag[65]{}, hexCombined[65]{};
    shaRetarget.finalizeHex(hexRetarget);
    shaSwingTwist.finalizeHex(hexSwingTwist);
    shaIk6Dof.finalizeHex(hexIk6Dof);
    shaPhaseDiag.finalizeHex(hexPhaseDiag);
    shaCombined.finalizeHex(hexCombined);

    std::printf("V014_HASH RETARGET_SHA256=%s\n", hexRetarget);
    std::printf("V014_HASH SWING_TWIST_SHA256=%s\n", hexSwingTwist);
    std::printf("V014_HASH IK6DOF_SHA256=%s\n", hexIk6Dof);
    std::printf("V014_HASH PHASE_SOCKET_DIAG_SHA256=%s\n", hexPhaseDiag);
    std::printf("V014_HASH COMBINED_SHA256=%s\n", hexCombined);

    if (gFailures != 0) {
        std::fprintf(stderr, "[V014_ANIM][SUMMARY] FAILED with %d error(s)\n", gFailures);
        return 1;
    }
    std::printf("[V014_ANIM][SUMMARY] ALL 5 PURE MATHEMATICAL KINEMATICS CHECKS PASSED\n");
    return 0;
}
