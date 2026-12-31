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
#include "ae/anim/rig_bridge.hpp"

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

// =============================================================================
// Test 6: Lossless Animation Algebra Bridge (rig_bridge) & 64-Bone / 64-Morph Fail-Closed Suite
// =============================================================================
void testRigBridgeAlgebraAndParity(DetSha256& outRigSha, DetSha256& outAllSha) {
    // 6a. rig_pose_v1.h layout hash lock (0xad869175ef14be0f) + 17..64 active morphs + 65 fail-closed
    {
        const uint64_t layoutHash = ae_rig_pose_v1_compute_layout_hash();
        check(layoutHash == 0xad869175ef14be0fULL,
              "AE_RIG_POSE_V1 layout hash must remain 0-bit identical (0xad869175ef14be0f)");
        check(AE_RIG_POSE_MAX_MORPH_WEIGHTS == 64u, "AE_RIG_POSE_MAX_MORPH_WEIGHTS must be 64");
        check(AE_RIG_POSE_MAX_BONES == 64u, "AE_RIG_POSE_MAX_BONES must be 64");

        std::array<AeRigDualQuatV1, 64> idPalette{};
        for (auto& dq : idPalette) {
            dq.real[0] = 0.0f; dq.real[1] = 0.0f; dq.real[2] = 0.0f; dq.real[3] = 1.0f;
            dq.dual[0] = 0.0f; dq.dual[1] = 0.0f; dq.dual[2] = 0.0f; dq.dual[3] = 0.0f;
        }
        std::array<float, 64> morphCurr{};
        std::array<float, 64> morphPrev{};
        for (uint32_t m = 0u; m < 64u; ++m) {
            morphCurr[m] = static_cast<float>(m + 1u) / 64.0f;
            morphPrev[m] = static_cast<float>(m) / 64.0f;
        }

        // Exercise 17, 32, 48, and 64 active morph weights through rig_pose_v1.h
        const uint32_t morphCounts[] = {17u, 32u, 48u, 64u};
        alignas(16) uint8_t scratch[8192]{};
        for (uint32_t mc : morphCounts) {
            AeRigFrameDescV1 desc{};
            const RigBridgeDiagnostics pd = packRigFrameDescV1(
                701u, 0u, 3u,
                idPalette.data(), idPalette.data(), 64u,
                morphCurr.data(), morphPrev.data(), mc,
                scratch, static_cast<uint32_t>(sizeof(scratch)), desc);
            check(pd.ok(), "packRigFrameDescV1 must succeed for 64 bones and 17..64 morphs");
            check(ae_rig_frame_desc_v1_validate(&desc) == AE_RIG_POSE_OK,
                  "ae_rig_frame_desc_v1_validate must accept 17..64 morph weights");
            check(desc.morph_weight_count == mc && desc.prev_morph_count == mc,
                  "packRigFrameDescV1 must preserve all 17..64 morph weights without silent truncation");
            for (uint32_t m = 0u; m < mc; ++m) {
                check(desc.morph_weights[m] == morphCurr[m] && desc.prev_morph_weights[m] == morphPrev[m],
                      "Packed morph weight must match source bit-for-bit");
            }
            outRigSha.update(&desc.pose_hash_64, sizeof(desc.pose_hash_64));
            outAllSha.update(&desc.pose_hash_64, sizeof(desc.pose_hash_64));
        }

        // Direct C ABI fail-closed validation: 65 morphs -> AE_RIG_POSE_ERR_MORPH_CAP; 65 bones -> AE_RIG_POSE_ERR_BONE_CAP
        {
            std::array<AeRigDualQuatV1, 65> pal65{};
            std::array<float, 65> morph65{};
            AeRigInstanceOverrideV1 ov{};
            ov.object_id = 1u; ov.instance_index = 0u; ov.mesh_id = 0u;
            ov.flags = AE_RIG_OVERRIDE_HAS_EXPLICIT_PALETTE | AE_RIG_OVERRIDE_HAS_MORPH_WEIGHTS;
            ov.bone_count = 64u;
            ov.morph_count = 65u;
            AeRigFrameDescV1 badMorphDesc{};
            badMorphDesc.override_count = 1u;
            badMorphDesc.curr_bone_count = 65u;
            badMorphDesc.morph_weight_count = 65u;
            badMorphDesc.overrides = &ov;
            badMorphDesc.curr_bones = pal65.data();
            badMorphDesc.morph_weights = morph65.data();
            check(ae_rig_frame_desc_v1_validate(&badMorphDesc) == AE_RIG_POSE_ERR_MORPH_CAP,
                  "ae_rig_frame_desc_v1_validate must reject 65 morph weights with AE_RIG_POSE_ERR_MORPH_CAP");

            ov.bone_count = 65u;
            ov.morph_count = 64u;
            check(ae_rig_frame_desc_v1_validate(&badMorphDesc) == AE_RIG_POSE_ERR_BONE_CAP,
                  "ae_rig_frame_desc_v1_validate must reject 65 bones with AE_RIG_POSE_ERR_BONE_CAP");
        }
    }

    // Helper: build a synthetic glTF asset with rotated+translated+uniform-scaled Armature root,
    // non-topological 40-bone skin (with Mixamo/Blender-style non-identity bind rotations & uniform bind scales),
    // and 64 animated morph targets (STEP/LINEAR/CUBICSPLINE AnimPath::Weights).
    auto buildRichGltfAsset = [](uint32_t skinBones, uint32_t morphCount, bool injectNonUniformIbm) {
        ae::geo::ImportedGltfAsset asset{};
        asset.ok = true;
        asset.sourcePath = "<synthetic_bridge.glb>";

        // Node 0: Non-joint Armature root with rotation + translation + uniform scale 0.5x
        // Node 1: Skinned mesh node referencing skin 0 and mesh 0 (carries morph targets)
        // Nodes 2 .. 2 + skinBones - 1: Skin joints (with non-topological parent on bone 5 -> bone 6 when skinBones >= 8)
        const uint32_t totalNodes = 2u + skinBones;
        asset.nodes.resize(totalNodes);

        auto toGeoV3 = [](const Vec3& v) -> ae::geo::Vec3 { return {v.x, v.y, v.z}; };
        auto toGeoQ  = [](const Quat& q) -> ae::geo::Quat { return {q.x, q.y, q.z, q.w}; };

        // Node 0: Armature root (non-joint ancestor)
        {
            auto& nd = asset.nodes[0];
            nd.nodeIndex        = 0;
            nd.name             = "Armature";
            nd.parentIndex      = -1;
            nd.localTranslation = {0.25f, 0.10f, -0.30f};
            nd.localRotation    = toGeoQ(Quat::fromAxisAngle(normalize({0.2f, 1.0f, -0.1f}), 0.45f));
            nd.localScale       = {0.5f, 0.5f, 0.5f};
            nd.localMatrix      = ae::geo::Mat4::fromTRS(nd.localTranslation, nd.localRotation, nd.localScale);
            nd.worldMatrix      = nd.localMatrix;
        }
        // Node 1: Mesh node carrying morph targets
        {
            auto& nd = asset.nodes[1];
            nd.nodeIndex        = 1;
            nd.name             = "CharacterMesh";
            nd.parentIndex      = 0;
            nd.meshIndex        = 0;
            nd.skinIndex        = 0;
            nd.localMatrix      = ae::geo::Mat4::identity();
            nd.worldMatrix      = asset.nodes[0].worldMatrix;
            asset.nodes[0].children.push_back(1);
        }

        // Mesh 0 with `morphCount` morph targets
        {
            ae::geo::ImportedMesh mesh{};
            mesh.meshIndex = 0;
            mesh.name = "CharacterMesh";
            mesh.defaultMorphWeights.resize(morphCount, 0.0f);
            for (uint32_t m = 0u; m < morphCount; ++m) {
                mesh.defaultMorphWeights[m] = static_cast<float>((m % 7u) + 1u) * 0.02f;
            }
            ae::geo::ImportedPrimitive prim{};
            prim.meshIndex = 0;
            prim.primitiveIndex = 0;
            prim.morphTargets.resize(morphCount);
            prim.defaultMorphWeights = mesh.defaultMorphWeights;
            mesh.primitives.push_back(std::move(prim));
            asset.meshes.push_back(std::move(mesh));
        }

        ae::geo::ImportedSkin sk{};
        sk.skinIndex = 0;
        sk.name = "Skin";
        sk.skeletonRootNode = 2;

        // Assign joint parents (with non-topological parent bone 5 -> bone 6 when skinBones >= 8)
        std::vector<int> jointParentBone(skinBones, -1);
        for (uint32_t b = 0u; b < skinBones; ++b) {
            if (b == 0u) jointParentBone[b] = -1;
            else if (b == 5u && skinBones >= 8u) jointParentBone[b] = 6;
            else if (b == 6u && skinBones >= 8u) jointParentBone[b] = 2;
            else jointParentBone[b] = static_cast<int>((b - 1u) / 2u);
        }

        for (uint32_t b = 0u; b < skinBones; ++b) {
            const int nodeIdx = static_cast<int>(2u + b);
            auto& nd = asset.nodes[static_cast<size_t>(nodeIdx)];
            nd.nodeIndex = nodeIdx;
            nd.name      = "joint_" + std::to_string(b);
            nd.parentIndex = (jointParentBone[b] < 0) ? 0 : (2 + jointParentBone[b]);
            const float uniformBindS = (b == 0u) ? 2.0f : ((b == 2u) ? 1.25f : 1.0f);
            const Vec3  locT = (b == 0u)
                ? Vec3{0.0f, 0.90f, 0.0f}
                : Vec3{0.05f * detSin(static_cast<float>(b)), 0.16f, 0.03f * detCos(static_cast<float>(b))};
            const Quat  locR = Quat::fromAxisAngle(
                normalize({0.3f + 0.1f * static_cast<float>(b % 3u),
                           1.0f,
                           -0.2f + 0.15f * static_cast<float>(b % 5u)}),
                0.22f * detSin(static_cast<float>(b + 1u) * 0.7f));
            nd.localTranslation = toGeoV3(locT);
            nd.localRotation    = toGeoQ(locR);
            nd.localScale       = {uniformBindS, uniformBindS, uniformBindS};
            nd.localMatrix      = ae::geo::Mat4::fromTRS(nd.localTranslation, nd.localRotation, nd.localScale);
            asset.nodes[static_cast<size_t>(nd.parentIndex)].children.push_back(nodeIdx);
            sk.jointNodeIndices.push_back(nodeIdx);
        }

        // Compute world matrices in topological DFS order so non-topological joint 5 -> 6 is exact
        std::vector<uint8_t> done(totalNodes, 0u);
        auto calcWorld = [&](auto&& self, int idx) -> void {
            if (done[static_cast<size_t>(idx)]) return;
            const int p = asset.nodes[static_cast<size_t>(idx)].parentIndex;
            if (p >= 0) {
                self(self, p);
                asset.nodes[static_cast<size_t>(idx)].worldMatrix =
                    asset.nodes[static_cast<size_t>(p)].worldMatrix *
                    asset.nodes[static_cast<size_t>(idx)].localMatrix;
            } else {
                asset.nodes[static_cast<size_t>(idx)].worldMatrix =
                    asset.nodes[static_cast<size_t>(idx)].localMatrix;
            }
            done[static_cast<size_t>(idx)] = 1u;
        };
        for (uint32_t n = 0u; n < totalNodes; ++n) calcWorld(calcWorld, static_cast<int>(n));

        sk.inverseBindMatrices.resize(skinBones, ae::geo::Mat4::identity());
        for (uint32_t b = 0u; b < skinBones; ++b) {
            const int nodeIdx = sk.jointNodeIndices[b];
            ae::geo::Mat4 ibm{};
            const bool invOk = asset.nodes[static_cast<size_t>(nodeIdx)].worldMatrix.inverse(ibm);
            check(invOk, "Synthetic joint worldMatrix must invert cleanly");
            if (injectNonUniformIbm && b == 3u) {
                ibm = ae::geo::Mat4::fromTRS({0.1f, -0.4f, 0.2f},
                                             toGeoQ(Quat::fromAxisAngle({0.0f, 1.0f, 0.0f}, 0.5f)),
                                             {1.0f, 1.75f, 0.65f});
            }
            sk.inverseBindMatrices[b] = ibm;
        }
        asset.skins.push_back(std::move(sk));
        asset.sceneRootNodes = {0};

        // Animation Clip 0: Animated rotations/translations on joints + AnimPath::Weights on Node 1
        ae::geo::ImportedAnimClip clip{};
        clip.clipIndex   = 0;
        clip.name        = "bridge_clip";
        clip.durationSec = 2.0f;

        // Animate root joint (node 2) translation + rotation across 360+ degrees
        {
            ae::geo::ImportedAnimChannel chT{};
            chT.targetNode    = 2;
            chT.path          = ae::geo::AnimPath::Translation;
            chT.interpolation = ae::geo::AnimInterpolation::Linear;
            chT.components    = 3u;
            chT.times         = {0.0f, 1.0f, 2.0f};
            chT.values        = {
                0.0f, 0.90f, 0.0f,
                0.35f, 1.05f, -0.25f,
                0.0f, 0.90f, 0.0f
            };
            clip.channels.push_back(std::move(chT));

            ae::geo::ImportedAnimChannel chR{};
            chR.targetNode    = 2;
            chR.path          = ae::geo::AnimPath::Rotation;
            chR.interpolation = ae::geo::AnimInterpolation::Linear;
            chR.components    = 4u;
            chR.times         = {0.0f, 0.5f, 1.0f, 1.5f, 2.0f};
            const Quat rq[5] = {
                Quat::fromAxisAngle({0.0f, 1.0f, 0.0f}, 0.0f),
                Quat::fromAxisAngle({0.0f, 1.0f, 0.0f}, 1.8f),
                Quat::fromAxisAngle({0.0f, 1.0f, 0.0f}, 3.6f),
                Quat::fromAxisAngle({0.0f, 1.0f, 0.0f}, 5.4f),
                Quat::fromAxisAngle({0.0f, 1.0f, 0.0f}, 7.2f)
            };
            for (const Quat& q : rq) {
                chR.values.push_back(q.x); chR.values.push_back(q.y);
                chR.values.push_back(q.z); chR.values.push_back(q.w);
            }
            clip.channels.push_back(std::move(chR));
        }

        // Animate child joints (bones 1, 2, 3, 5, 6) with large multi-axis rotations
        for (uint32_t b : {1u, 2u, 3u, 5u, 6u}) {
            if (b >= skinBones) continue;
            ae::geo::ImportedAnimChannel ch{};
            ch.targetNode    = static_cast<int>(2u + b);
            ch.path          = ae::geo::AnimPath::Rotation;
            ch.interpolation = ae::geo::AnimInterpolation::Linear;
            ch.components    = 4u;
            ch.times         = {0.0f, 1.0f, 2.0f};
            const Vec3 ax = normalize({1.0f, 0.4f * static_cast<float>(b % 3u), -0.3f});
            const Quat q0 = Quat::fromAxisAngle(ax, 0.1f * static_cast<float>(b));
            const Quat q1 = Quat::fromAxisAngle(ax, 2.4f + 0.25f * static_cast<float>(b));
            const Quat q2 = Quat::fromAxisAngle(ax, 0.1f * static_cast<float>(b));
            for (const Quat& q : {q0, q1, q2}) {
                ch.values.push_back(q.x); ch.values.push_back(q.y);
                ch.values.push_back(q.z); ch.values.push_back(q.w);
            }
            clip.channels.push_back(std::move(ch));
        }

        // Morph Weights channel (LINEAR over 3 keyframes, all `morphCount` channels)
        if (morphCount > 0u) {
            ae::geo::ImportedAnimChannel chW{};
            chW.targetNode    = 1;
            chW.path          = ae::geo::AnimPath::Weights;
            chW.interpolation = ae::geo::AnimInterpolation::Linear;
            chW.components    = morphCount;
            chW.times         = {0.0f, 1.0f, 2.0f};
            chW.values.resize(3u * morphCount, 0.0f);
            for (uint32_t m = 0u; m < morphCount; ++m) {
                const float peak = (m % 4u == 0u) ? 0.90f : ((m % 3u == 0u) ? 0.35f : 0.04f);
                chW.values[0u * morphCount + m] = 0.05f * peak;
                chW.values[1u * morphCount + m] = peak;
                chW.values[2u * morphCount + m] = 0.10f * peak;
            }
            clip.channels.push_back(std::move(chW));
        }

        asset.animations.push_back(std::move(clip));
        return asset;
    };

    // 6b. Rotated + translated + uniform-scaled IBM skinning accuracy (< 1e-5f) +
    //     clip_pose64_rigpose_roundtrip_bits + GltfAnimPlayer AnimPath::Weights + 0-heap hot path
    {
        const uint32_t kBones  = 40u;
        const uint32_t kMorphs = 64u;
        const auto asset = buildRichGltfAsset(kBones, kMorphs, false);

        // Build target SkeletonRig to verify canonical joint name mapping
        SkeletonRig targetSkel{};
        targetSkel.bones.resize(kBones);
        for (uint32_t i = 0u; i < kBones; ++i) {
            targetSkel.bones[i].name = "joint_" + std::to_string((kBones - 1u) - i);
        }

        RigBindMapping mapping{};
        const RigBridgeDiagnostics bd = buildRigBindMapping(
            asset, 0, NonUniformScalePolicy::RejectStrict, mapping, &targetSkel);
        check(bd.ok(), "buildRigBindMapping must succeed on rotated + translated + uniform-scaled 40-bone 64-morph asset");
        check(mapping.bone_count == kBones && mapping.morph_target_count == kMorphs,
              "RigBindMapping must preserve exact 40 bones and 64 morph targets");
        check(mapping.has_non_unit_scale && !mapping.has_non_uniform_scale,
              "Uniform non-unit scale (0.5x/2.0x/1.25x) must set has_non_unit_scale=true and has_non_uniform_scale=false");
        for (uint32_t i = 0u; i < kBones; ++i) {
            check(mapping.canonical_slot[i] == static_cast<int16_t>((kBones - 1u) - i),
                  "buildRigBindMapping must align joint names against target SkeletonRig");
        }

        // Verify bind-pose identity skinning recovery (< 1e-5f)
        {
            Pose64 bindPose{};
            bindPose.count = mapping.bone_count;
            for (uint32_t i = 0u; i < mapping.bone_count; ++i) bindPose.local[i] = mapping.bind_local[i];
            std::array<AeRigDualQuatV1, kRigBridgeMaxBones> bindPal{};
            const RigBridgeDiagnostics pDiag = pose64ToDualQuatPalette(mapping, bindPose, nullptr, bindPal.data());
            check(pDiag.ok() && pDiag.antipodal_flips_remaining == 0u && !pDiag.has_non_unit_scale,
                  "Bind pose skinning must recover unit scale & 0 antipodal flips");
            float maxBindErr = 0.0f;
            for (uint32_t i = 0u; i < kBones; ++i) {
                const float er = detAbs(bindPal[i].real[0]) + detAbs(bindPal[i].real[1]) +
                                 detAbs(bindPal[i].real[2]) + detAbs(detAbs(bindPal[i].real[3]) - 1.0f);
                const float ed = detAbs(bindPal[i].dual[0]) + detAbs(bindPal[i].dual[1]) +
                                 detAbs(bindPal[i].dual[2]) + detAbs(bindPal[i].dual[3]);
                maxBindErr = std::max(maxBindErr, er + ed);
            }
            check(maxBindErr < 1e-5f, "Full SE(3) x R_+ IBM bind-pose identity error must be < 1e-5f");
        }

        // Bind GltfAnimPlayer (64-bone + AnimPath::Weights enabled!)
        ae::geo::GltfAnimPlayer player;
        ae::geo::GltfAnimError playerErr{};
        check(player.bind(asset, 0, &playerErr) && playerErr.ok(),
              "GltfAnimPlayer::bind must accept 40-bone 64-morph asset cleanly");
        check(player.morphWeightCount() == kMorphs, "GltfAnimPlayer must report 64 morph weights");

        float maxVertexErrVsLbs = 0.0f;
        float maxRoundtripPosErr = 0.0f;
        float maxRoundtripRotErr = 0.0f;
        float maxMorphErr = 0.0f;
        uint32_t totalRemainingFlips = 0u;
        uint32_t totalCorrectedFlips = 0u;

        std::array<AeRigDualQuatV1, kRigBridgeMaxBones> prevPal{};
        std::array<AeRigDualQuatV1, kRigBridgeMaxBones> currPal{};
        RigMorphFrame64 prevMorphs{};
        bool hasPrev = false;

        alignas(16) uint8_t scratch[16384]{};

        // 1) Compare GltfAnimPlayer -> gltfSampleToPose64 vs direct fixed-phase sampling & exact 4x4 Mat4 LBS
        constexpr uint32_t kCheckFrames = 24u;
        for (uint32_t f = 0u; f < kCheckFrames; ++f) {
            const uint32_t phaseQ32 = static_cast<uint32_t>(
                (static_cast<uint64_t>(f) * static_cast<uint64_t>(kRigBridgePhaseQ32Max)) / kCheckFrames);
            const double phi = static_cast<double>(phaseQ32) / static_cast<double>(kRigBridgePhaseQ32Max);
            const float tSec = static_cast<float>(phi * static_cast<double>(player.clipDuration(0)));

            const ae::geo::AnimSamplePose sample = player.sample(0, tSec, true);
            check(sample.valid && sample.activeBoneCount == kBones && sample.morphWeightCount == kMorphs,
                  "GltfAnimPlayer::sample must emit all 40 bones and 64 animated morph weights");

            Pose64 poseFromSample{};
            RigMorphFrame64 morphFromSample{};
            const RigBridgeDiagnostics sd = gltfSampleToPose64(
                mapping, sample, NonUniformScalePolicy::RejectStrict, poseFromSample, morphFromSample);
            check(sd.ok(), "gltfSampleToPose64 must succeed");

            Pose64 poseDirect{};
            RigMorphFrame64 morphDirect{};
            const RigBridgeDiagnostics dd = sampleGltfClipFixedPhaseToPose64(
                asset, mapping, 0, phaseQ32, true, NonUniformScalePolicy::RejectStrict, poseDirect, morphDirect);
            check(dd.ok(), "sampleGltfClipFixedPhaseToPose64 must succeed");

            // Check morph weights parity (including non-trivial animated values on channels 16..63)
            for (uint32_t m = 0u; m < kMorphs; ++m) {
                maxMorphErr = std::max(maxMorphErr, detAbs(morphFromSample.weights[m] - morphDirect.weights[m]));
            }

            // Convert Pose64 -> skin-space AeRigDualQuatV1 palette
            const RigBridgeDiagnostics pd = pose64ToDualQuatPalette(
                mapping, poseDirect, hasPrev ? prevPal.data() : nullptr, currPal.data());
            check(pd.ok() && pd.antipodal_flips_remaining == 0u,
                  "pose64ToDualQuatPalette must produce 0 remaining antipodal flips");
            totalRemainingFlips += pd.antipodal_flips_remaining;
            totalCorrectedFlips += pd.antipodal_flips_corrected;

            // Compare skinPointDualQuat against exact 4x4 Mat4 skinMatrices across 40 joints!
            for (uint32_t b = 0u; b < kBones; ++b) {
                const Vec3 bindP{
                    0.15f * detSin(static_cast<float>(b + 1u)),
                    0.20f + 0.04f * static_cast<float>(b),
                    -0.12f * detCos(static_cast<float>(b + 2u))
                };
                const uint16_t j4[4] = {static_cast<uint16_t>(b), 0u, 0u, 0u};
                const float    w4[4] = {1.0f, 0.0f, 0.0f, 0.0f};
                const Vec3 dqP = skinPointDualQuat(currPal.data(), kBones, j4, w4, bindP);

                const ae::geo::Vec3 lbsGeo = sample.skinMatrices[b].transformPoint({bindP.x, bindP.y, bindP.z});
                const Vec3 lbsP{lbsGeo.x, lbsGeo.y, lbsGeo.z};
                const float verr = length(dqP - lbsP);
                maxVertexErrVsLbs = std::max(maxVertexErrVsLbs, verr);
            }

            // clip_pose64_rigpose_roundtrip_bits:
            //   Pose64 -> AeRigDualQuatV1[] -> dualQuatPaletteToPose64 -> pose64ToDualQuatPalette -> packRigFrameDescV1
            Pose64 recoveredPose{};
            const RigBridgeDiagnostics rd = dualQuatPaletteToPose64(mapping, currPal.data(), recoveredPose);
            check(rd.ok() && recoveredPose.count == kBones, "dualQuatPaletteToPose64 must succeed");
            for (uint32_t b = 0u; b < kBones; ++b) {
                maxRoundtripPosErr = std::max(maxRoundtripPosErr, length(recoveredPose.local[b].t - poseDirect.local[b].t));
                maxRoundtripRotErr = std::max(maxRoundtripRotErr, quatAngularDistanceRad(recoveredPose.local[b].r, poseDirect.local[b].r));
            }
            std::array<AeRigDualQuatV1, kRigBridgeMaxBones> rePal{};
            const RigBridgeDiagnostics pd2 = pose64ToDualQuatPalette(
                mapping, recoveredPose, hasPrev ? prevPal.data() : nullptr, rePal.data());
            check(pd2.ok() && pd2.antipodal_flips_remaining == 0u, "Roundtrip re-evaluation must succeed with 0 flips");

            // Pack into AeRigFrameDescV1 and verify determinism & SHA-256 lock
            AeRigFrameDescV1 desc1{};
            const RigBridgeDiagnostics pk1 = packRigFrameDescV1(
                900u, 0u, 1u,
                currPal.data(), hasPrev ? prevPal.data() : nullptr, kBones,
                morphDirect.weights.data(), hasPrev ? prevMorphs.weights.data() : nullptr, morphDirect.count,
                scratch, static_cast<uint32_t>(sizeof(scratch)), desc1);
            check(pk1.ok() && ae_rig_frame_desc_v1_validate(&desc1) == AE_RIG_POSE_OK,
                  "packRigFrameDescV1 must produce valid AeRigFrameDescV1");

            // Re-evaluating identical phase must produce 0-bit identical pose_hash_64!
            alignas(16) uint8_t scratch2[16384]{};
            Pose64 poseRepeat{};
            RigMorphFrame64 morphRepeat{};
            std::array<AeRigDualQuatV1, kRigBridgeMaxBones> palRepeat{};
            AeRigFrameDescV1 descRepeat{};
            check(sampleGltfClipFixedPhaseToPose64(
                      asset, mapping, 0, phaseQ32, true, NonUniformScalePolicy::RejectStrict,
                      poseRepeat, morphRepeat).ok(), "Repeat sampling must succeed");
            check(pose64ToDualQuatPalette(
                      mapping, poseRepeat, hasPrev ? prevPal.data() : nullptr, palRepeat.data()).ok(),
                  "Repeat palette eval must succeed");
            check(packRigFrameDescV1(
                      900u, 0u, 1u,
                      palRepeat.data(), hasPrev ? prevPal.data() : nullptr, kBones,
                      morphRepeat.weights.data(), hasPrev ? prevMorphs.weights.data() : nullptr, morphRepeat.count,
                      scratch2, static_cast<uint32_t>(sizeof(scratch2)), descRepeat).ok(),
                  "Repeat pack must succeed");
            check(desc1.pose_hash_64 == descRepeat.pose_hash_64,
                  "clip_pose64_rigpose_roundtrip_bits: identical inputs must produce 0-bit identical pose_hash_64");

            outRigSha.update(&desc1.pose_hash_64, sizeof(desc1.pose_hash_64));
            outAllSha.update(&desc1.pose_hash_64, sizeof(desc1.pose_hash_64));

            prevPal    = currPal;
            prevMorphs = morphDirect;
            hasPrev    = true;
        }

        // 2) Strict ZERO-HEAP-ALLOCATION proof on hot evaluation path
        //    (sampleGltfClipFixedPhaseToPose64 -> Inertializer64 -> pose64ToDualQuatPalette -> packRigFrameDescV1)
        {
            RigTopology64 motionTopo{};
            syncBindMappingToMotionTopology64(mapping, motionTopo);
            check(motionTopo.valid() && motionTopo.count == kBones,
                  "syncBindMappingToMotionTopology64 must emit valid 40-bone RigTopology64");

            Inertializer64 inert{};
            Pose64 p0{}, p1{}, p2{};
            RigMorphFrame64 m0{};
            (void)sampleGltfClipFixedPhaseToPose64(asset, mapping, 0, 0u, true, NonUniformScalePolicy::RejectStrict, p0, m0);
            (void)sampleGltfClipFixedPhaseToPose64(asset, mapping, 0, 0x10000000u, true, NonUniformScalePolicy::RejectStrict, p1, m0);
            (void)sampleGltfClipFixedPhaseToPose64(asset, mapping, 0, 0x50000000u, true, NonUniformScalePolicy::RejectStrict, p2, m0);
            inert.trigger(p0, p1, p2, p2, 1.0f / 60.0f, 0.14f);

#if AE_V014_TRACK_NEW
            gAllocCalls.store(0u, std::memory_order_relaxed);
            gCountAllocs.store(true, std::memory_order_relaxed);
#endif
            for (uint32_t f = 0u; f < 30u; ++f) {
                const uint32_t ph = f * 0x05555555u;
                Pose64 hp{};
                RigMorphFrame64 hm{};
                std::array<AeRigDualQuatV1, kRigBridgeMaxBones> hpal{};
                WorldPose64 hwp{};
                AeRigFrameDescV1 hdesc{};
                const auto d1 = sampleGltfClipFixedPhaseToPose64(
                    asset, mapping, 0, ph, true, NonUniformScalePolicy::RejectStrict, hp, hm);
                inert.apply(hp, 1.0f / 60.0f);
                const auto d2 = pose64ToDualQuatPalette(mapping, hp, prevPal.data(), hpal.data(), &hwp);
                const auto d3 = packRigFrameDescV1(
                    901u, 0u, 1u, hpal.data(), prevPal.data(), kBones,
                    hm.weights.data(), prevMorphs.weights.data(), hm.count,
                    scratch, static_cast<uint32_t>(sizeof(scratch)), hdesc);
                check(d1.ok() && d2.ok() && d3.ok(), "Zero-heap hot path must succeed");
                prevPal = hpal;
                prevMorphs = hm;
            }
#if AE_V014_TRACK_NEW
            gCountAllocs.store(false, std::memory_order_relaxed);
            check(gAllocCalls.load(std::memory_order_relaxed) == 0u,
                  "rig_bridge hot evaluation path must perform 0 heap allocations");
#endif
        }

        check(maxVertexErrVsLbs < 1e-5f,
              "Rotated + translated + uniform-scaled IBM DQS vertex error vs Mat4 LBS must be < 1e-5f");
        check(maxRoundtripPosErr < 1e-5f && maxRoundtripRotErr < 1e-5f,
              "Pose64 <-> AeRigDualQuatV1 bidirectional roundtrip error must be < 1e-5f");
        check(maxMorphErr < 1e-6f, "GltfAnimPlayer and direct fixed-phase morph weights must match");
        check(totalRemainingFlips == 0u, "Hemisphere alignment must leave 0 antipodal flips");

        std::printf("[V014_ANIM][PASS] Test 6a-b RigBridge IBM Accuracy & Roundtrip: max_vtx_err=%.2e m (<1e-5), rt_pos=%.2e m, rt_rot=%.2e rad, flips_corr=%u, flips_rem=%u\n",
                    maxVertexErrVsLbs, maxRoundtripPosErr, maxRoundtripRotErr, totalCorrectedFlips, totalRemainingFlips);
    }

    // 6c. bridge_rejects_65_bones & bridge_rejects_65_morphs (fail-closed, output buffers untouched)
    {
        const auto asset65Bones = buildRichGltfAsset(65u, 16u, false);
        ae::geo::GltfAnimPlayer p65b;
        ae::geo::GltfAnimError err65b{};
        check(!p65b.bind(asset65Bones, 0, &err65b), "GltfAnimPlayer must reject 65-bone skin");
        check(err65b.code == ae::geo::GltfAnimErrorCode::RigLimitExceeded &&
              err65b.codeStr == "RIG_LIMIT_EXCEEDED" &&
              err65b.required == 65u && err65b.limit == 64u,
              "GltfAnimPlayer 65-bone error must report RIG_LIMIT_EXCEEDED (required=65, limit=64)");

        RigBindMapping sentinelMap{};
        sentinelMap.bone_count = 7u;
        sentinelMap.skin_index = 42;
        const RigBridgeDiagnostics d65b = buildRigBindMapping(
            asset65Bones, 0, NonUniformScalePolicy::RejectStrict, sentinelMap);
        check(d65b.status == RigBridgeStatus::ErrRigLimitExceeded &&
              std::strcmp(d65b.code(), "RIG_LIMIT_EXCEEDED") == 0 &&
              d65b.required_count == 65u && d65b.limit_count == 64u,
              "buildRigBindMapping must reject 65 bones with RIG_LIMIT_EXCEEDED (65/64)");
        check(sentinelMap.bone_count == 7u && sentinelMap.skin_index == 42,
              "buildRigBindMapping must not touch output buffer on 65-bone rejection");

        // 65 morphs
        const auto asset65Morphs = buildRichGltfAsset(16u, 65u, false);
        ae::geo::GltfAnimPlayer p65m;
        ae::geo::GltfAnimError err65m{};
        check(!p65m.bind(asset65Morphs, 0, &err65m), "GltfAnimPlayer must reject 65 morph weights");
        check(err65m.code == ae::geo::GltfAnimErrorCode::RigLimitExceeded &&
              err65m.codeStr == "RIG_LIMIT_EXCEEDED" &&
              err65m.required == 65u && err65m.limit == 64u,
              "GltfAnimPlayer 65-morph error must report RIG_LIMIT_EXCEEDED (required=65, limit=64)");

        const RigBridgeDiagnostics d65m = buildRigBindMapping(
            asset65Morphs, 0, NonUniformScalePolicy::RejectStrict, sentinelMap);
        check(d65m.status == RigBridgeStatus::ErrRigLimitExceeded &&
              std::strcmp(d65m.code(), "RIG_LIMIT_EXCEEDED") == 0 &&
              d65m.required_count == 65u && d65m.limit_count == 64u,
              "buildRigBindMapping must reject 65 morphs with RIG_LIMIT_EXCEEDED (65/64)");
        check(sentinelMap.bone_count == 7u && sentinelMap.skin_index == 42,
              "buildRigBindMapping must not touch output buffer on 65-morph rejection");

        // packRigFrameDescV1 fail-closed on 65 bones & 65 morphs (sentinel scratch untouched)
        std::array<AeRigDualQuatV1, 65> dummyBones{};
        std::array<float, 65> dummyMorphs{};
        alignas(16) uint8_t sentinelScratch[64]{};
        std::memset(sentinelScratch, 0xA5, sizeof(sentinelScratch));
        AeRigFrameDescV1 sentinelDesc{};
        sentinelDesc.pose_hash_64 = 0xDEADBEEFCAFEBABEULL;

        const auto pk65b = packRigFrameDescV1(
            1u, 0u, 0u, dummyBones.data(), nullptr, 65u, nullptr, nullptr, 0u,
            sentinelScratch, sizeof(sentinelScratch), sentinelDesc);
        check(pk65b.status == RigBridgeStatus::ErrRigLimitExceeded && pk65b.required_count == 65u && pk65b.limit_count == 64u,
              "packRigFrameDescV1 must reject 65 bones with RIG_LIMIT_EXCEEDED");
        const auto pk65m = packRigFrameDescV1(
            1u, 0u, 0u, dummyBones.data(), nullptr, 8u, dummyMorphs.data(), nullptr, 65u,
            sentinelScratch, sizeof(sentinelScratch), sentinelDesc);
        check(pk65m.status == RigBridgeStatus::ErrRigLimitExceeded && pk65m.required_count == 65u && pk65m.limit_count == 64u,
              "packRigFrameDescV1 must reject 65 morphs with RIG_LIMIT_EXCEEDED");
        check(sentinelDesc.pose_hash_64 == 0xDEADBEEFCAFEBABEULL && sentinelScratch[0] == 0xA5u && sentinelScratch[63] == 0xA5u,
              "packRigFrameDescV1 must leave output and scratch untouched on fail-closed rejection");

        RigMorphTopKResult sentinelTopK{};
        sentinelTopK.count = 9u;
        const auto tk65 = compressMorphWeightsTopK(dummyMorphs.data(), 65u, 16u, sentinelTopK);
        check(tk65.status == RigBridgeStatus::ErrRigLimitExceeded && sentinelTopK.count == 9u,
              "compressMorphWeightsTopK must reject 65 morphs fail-closed without touching out");
    }

    // 6d. bridge_reports_non_uniform_scale (non-uniform scale, reflection det<0, shear, dynamic scale)
    {
        const auto nusAsset = buildRichGltfAsset(12u, 8u, true);
        RigBindMapping mStrict{};
        mStrict.bone_count = 5u;
        const RigBridgeDiagnostics dStrict = buildRigBindMapping(
            nusAsset, 0, NonUniformScalePolicy::RejectStrict, mStrict);
        check(dStrict.status == RigBridgeStatus::ErrNonUniformScale &&
              std::strcmp(dStrict.code(), "RIG_NON_UNIFORM_SCALE") == 0 &&
              dStrict.offending_bone == 3 &&
              dStrict.has_non_uniform_scale && dStrict.has_non_unit_scale &&
              mStrict.bone_count == 5u,
              "RejectStrict must reject non-uniform IBM on bone 3 with RIG_NON_UNIFORM_SCALE without touching output");

        RigBindMapping mSep{};
        const RigBridgeDiagnostics dSep = buildRigBindMapping(
            nusAsset, 0, NonUniformScalePolicy::DecomposeSeparate, mSep);
        check(dSep.ok() && dSep.has_non_uniform_scale && dSep.has_non_unit_scale &&
              mSep.has_non_uniform_scale &&
              detAbs(mSep.inv_bind_scale3[3].x - 1.0f) < 1e-4f &&
              detAbs(mSep.inv_bind_scale3[3].y - 1.75f) < 1e-4f &&
              detAbs(mSep.inv_bind_scale3[3].z - 0.65f) < 1e-4f,
              "DecomposeSeparate must report has_non_uniform_scale and preserve per-axis scale3");

        // Negative determinant (reflection) & shear rejection
        const ae::geo::Mat4 negDet = ae::geo::Mat4::fromTRS({0.0f, 1.0f, 0.0f}, ae::geo::Quat::identity(), {-1.0f, 1.0f, 1.0f});
        const RigMatrixDecomp nd = decomposeRigMatrix4(negDet.m);
        check(nd.status == RigBridgeStatus::ErrNegativeDeterminant,
              "decomposeRigMatrix4 must reject negative-determinant reflection matrix");

        ae::geo::Mat4 shearMat = ae::geo::Mat4::identity();
        shearMat.m[4] = 0.25f; // non-orthogonal Y column
        const RigMatrixDecomp sh = decomposeRigMatrix4(shearMat.m);
        check(sh.status == RigBridgeStatus::ErrShearDetected,
              "decomposeRigMatrix4 must reject sheared matrix");

        // Dynamic uniform scale animation (s_skin != 1.0f) must report has_non_unit_scale
        const auto cleanAsset = buildRichGltfAsset(8u, 4u, false);
        RigBindMapping cleanMap{};
        check(buildRigBindMapping(cleanAsset, 0, NonUniformScalePolicy::RejectStrict, cleanMap).ok(),
              "Clean 8-bone asset buildRigBindMapping must succeed");
        Pose64 dynScalePose{};
        dynScalePose.count = cleanMap.bone_count;
        for (uint32_t i = 0u; i < cleanMap.bone_count; ++i) dynScalePose.local[i] = cleanMap.bind_local[i];
        dynScalePose.local[2].s *= 1.5f;
        std::array<AeRigDualQuatV1, kRigBridgeMaxBones> pal{};
        std::array<float, kRigBridgeMaxBones> skinScales{};
        WorldPose64 wp{};
        const RigBridgeDiagnostics dsDiag = pose64ToDualQuatPalette(
            cleanMap, dynScalePose, nullptr, pal.data(), &wp, &skinScales);
        check(dsDiag.ok() && dsDiag.has_non_unit_scale && wp.hasNonUnitScale &&
              detAbs(skinScales[2] - 1.5f) < 1e-4f,
              "pose64ToDualQuatPalette must explicitly flag has_non_unit_scale when dynamic s_skin != 1.0");
    }

    // 6e. 0 antipodal flips across 360+ deg (0 -> 720 deg) multi-joint trajectories + fault injection
    {
        constexpr uint32_t kChain = 12u;
        std::array<int16_t, kChain> parents = {-1, 0, 1, 2, 3, 4, 5, 1, 7, 8, 2, 10};
        std::array<BoneTRS, kChain> bindLocal{};
        std::array<float, kChain * 16u> ibmFloats{};
        for (uint32_t i = 0u; i < kChain; ++i) {
            bindLocal[i] = {
                {0.0f, (i == 0u) ? 0.0f : 0.20f, 0.0f},
                Quat::fromAxisAngle({0.0f, 0.0f, 1.0f}, 0.15f * static_cast<float>(i)),
                1.0f
            };
        }
        // Compute exact IBMs via bind FK
        {
            std::array<float, kChain * 16u> idIbms{};
            for (uint32_t i = 0u; i < kChain; ++i) {
                const ae::geo::Mat4 id = ae::geo::Mat4::identity();
                std::memcpy(&idIbms[i * 16u], id.m, 16u * sizeof(float));
            }
            RigBindMapping tmp{};
            check(buildRigBindMapping(kChain, parents.data(), bindLocal.data(), idIbms.data(),
                                      NonUniformScalePolicy::RejectStrict, tmp).ok(),
                  "Raw buildRigBindMapping must succeed");
            Pose64 bp{};
            bp.count = kChain;
            for (uint32_t i = 0u; i < kChain; ++i) bp.local[i] = bindLocal[i];
            std::array<AeRigDualQuatV1, kChain> tmpPal{};
            WorldPose64 wpBind{};
            check(pose64ToDualQuatPalette(tmp, bp, nullptr, tmpPal.data(), &wpBind).ok(),
                  "Bind FK for 360+ test must succeed");
            for (uint32_t i = 0u; i < kChain; ++i) {
                const Quat rInv = wpBind.rot[i].conjugate();
                const Vec3 tInv = rInv.rotate(-wpBind.pos[i]);
                const ae::geo::Mat4 ibm = ae::geo::Mat4::fromTRS(
                    {tInv.x, tInv.y, tInv.z}, {rInv.x, rInv.y, rInv.z, rInv.w}, {1.0f, 1.0f, 1.0f});
                std::memcpy(&ibmFloats[i * 16u], ibm.m, 16u * sizeof(float));
            }
        }

        RigBindMapping chainMap{};
        check(buildRigBindMapping(kChain, parents.data(), bindLocal.data(), ibmFloats.data(),
                                  NonUniformScalePolicy::RejectStrict, chainMap).ok(),
              "Chain RigBindMapping with rotated IBMs must succeed");

        std::array<AeRigDualQuatV1, kChain> prevPal{};
        std::array<AeRigDualQuatV1, kChain> currPal{};
        std::array<AeRigDualQuatV1, kChain> faultPal{};
        bool hasPrev = false;
        uint32_t remainSum = 0u;
        uint32_t temporalRootFlips = 0u;
        float maxFaultVtxDiff = 0.0f;

        constexpr uint32_t kSpinFrames = 120u;
        for (uint32_t f = 0u; f < kSpinFrames; ++f) {
            const float u = static_cast<float>(f) / static_cast<float>(kSpinFrames - 1u);
            Pose64 p{};
            p.count = kChain;
            for (uint32_t i = 0u; i < kChain; ++i) p.local[i] = bindLocal[i];
            // Root sweeps full 720 degrees (4*pi); children independently sweep 540+ degrees across X/Y/Z
            p.local[0].r = Quat::fromAxisAngle({0.0f, 1.0f, 0.0f}, u * 2.0f * kTwoPi);
            for (uint32_t i = 1u; i < kChain; ++i) {
                const Vec3 ax = normalize({detSin(static_cast<float>(i)), 0.7f, detCos(static_cast<float>(i))});
                p.local[i].r = Quat::normalize(bindLocal[i].r * Quat::fromAxisAngle(ax, u * 1.5f * kTwoPi * (1.0f + 0.1f * static_cast<float>(i))));
            }

            const RigBridgeDiagnostics d = pose64ToDualQuatPalette(
                chainMap, p, hasPrev ? prevPal.data() : nullptr, currPal.data());
            check(d.ok() && d.antipodal_flips_remaining == 0u, "360+ trajectory must have 0 remaining antipodal flips");
            remainSum += d.antipodal_flips_remaining;

            // Verify root temporal continuity
            if (hasPrev) {
                const float rdot = currPal[0].real[0] * prevPal[0].real[0] +
                                   currPal[0].real[1] * prevPal[0].real[1] +
                                   currPal[0].real[2] * prevPal[0].real[2] +
                                   currPal[0].real[3] * prevPal[0].real[3];
                if (rdot < 0.0f) ++temporalRootFlips;
            }
            // Verify every parent-child edge has dot >= 0
            for (uint32_t i = 1u; i < kChain; ++i) {
                const uint32_t par = static_cast<uint32_t>(parents[i]);
                const float pdot = currPal[par].real[0] * currPal[i].real[0] +
                                   currPal[par].real[1] * currPal[i].real[1] +
                                   currPal[par].real[2] * currPal[i].real[2] +
                                   currPal[par].real[3] * currPal[i].real[3];
                check(pdot >= 0.0f, "Every parent-child joint pair must be hemisphere aligned (dot >= 0)");
            }

            // Inject deliberate antipodal faults on every odd bone and verify alignDualQuatPaletteHemisphere recovers exact skinning
            faultPal = currPal;
            for (uint32_t i = 1u; i < kChain; i += 2u) {
                for (int c = 0; c < 4; ++c) {
                    faultPal[i].real[c] = -faultPal[i].real[c];
                    faultPal[i].dual[c] = -faultPal[i].dual[c];
                }
            }
            const RigBridgeDiagnostics fd = alignDualQuatPaletteHemisphere(
                chainMap, hasPrev ? prevPal.data() : nullptr, faultPal.data());
            check(fd.ok() && fd.antipodal_flips_remaining == 0u && fd.antipodal_flips_corrected >= 5u,
                  "alignDualQuatPaletteHemisphere must correct all injected antipodal faults");

            const uint16_t j4[4] = {2u, 3u, 4u, 0u};
            const float    w4[4] = {0.4f, 0.35f, 0.25f, 0.0f};
            const Vec3 vTest{0.05f, 0.55f, 0.08f};
            const Vec3 pClean = skinPointDualQuat(currPal.data(), kChain, j4, w4, vTest);
            const Vec3 pFault = skinPointDualQuat(faultPal.data(), kChain, j4, w4, vTest);
            maxFaultVtxDiff = std::max(maxFaultVtxDiff, length(pClean - pFault));

            for (uint32_t i = 0u; i < kChain; ++i) {
                for (int c = 0; c < 4; ++c) {
                    outRigSha.updateCanonicalF32(currPal[i].real[c]);
                    outRigSha.updateCanonicalF32(currPal[i].dual[c]);
                    outAllSha.updateCanonicalF32(currPal[i].real[c]);
                    outAllSha.updateCanonicalF32(currPal[i].dual[c]);
                }
            }

            prevPal = currPal;
            hasPrev = true;
        }
        check(remainSum == 0u && temporalRootFlips == 0u && maxFaultVtxDiff < 1e-6f,
              "720-deg multi-joint trajectory must maintain 0 antipodal flips and exact fault recovery");
    }

    // 6f. Explicit optional compressMorphWeightsTopK (reports exact dropped_count, deterministic tie-break)
    {
        std::array<float, 64> w64{};
        for (uint32_t m = 0u; m < 64u; ++m) {
            // Deliberate ties on pairs (m, m+1) to test deterministic channel_index ASC tie-breaking
            w64[m] = (m < 40u) ? (0.01f * static_cast<float>((m / 2u) + 1u)) : 0.0f;
        }
        w64[50] = -0.95f; // highest |w| (negative weight)
        w64[12] =  0.80f;
        w64[4]  =  0.80f; // tie with 12 -> channel 4 must precede channel 12!

        RigMorphTopKResult topk{};
        uint32_t dropped = 999u;
        const RigBridgeDiagnostics td = compressMorphWeightsTopK(w64.data(), 64u, 16u, topk, &dropped);
        check(td.ok(), "compressMorphWeightsTopK must succeed");
        // Active channels: 0..39 (40) + channel 50 (1) = 41 active; keep 16 -> dropped = 25
        check(topk.count == 16u && topk.dropped_count == 25u && dropped == 25u,
              "compressMorphWeightsTopK must explicitly report exact dropped_count=25");
        check(topk.source_channel[0] == 50u && topk.weights[0] == -0.95f,
              "Top-1 channel must be 50 (-0.95)");
        check(topk.source_channel[1] == 4u && topk.source_channel[2] == 12u,
              "Tied |w|=0.80 must break deterministically by channel_index ASC (4 before 12)");

        for (uint32_t i = 0u; i < topk.count; ++i) {
            const uint32_t ch = topk.source_channel[i];
            outRigSha.update(&ch, sizeof(ch));
            outRigSha.updateCanonicalF32(topk.weights[i]);
        }
    }

    // 6g. Boundary hardening: singular zero-scale matrix under DecomposeSeparate, corrupted eval_order, NaN/Inf time
    {
        float singularIbm[16]{};
        singularIbm[15] = 1.0f; // zero 3x3 scale columns
        const RigMatrixDecomp sd = decomposeRigMatrix4(singularIbm);
        check(sd.status == RigBridgeStatus::ErrInvalidAsset && sd.uniform_scale == 0.0f,
              "decomposeRigMatrix4 must reject singular zero-scale matrix as ErrInvalidAsset");

        const int16_t oneParent[1] = {-1};
        const BoneTRS oneTrs[1]    = {{{0.0f, 0.0f, 0.0f}, Quat::identity(), 1.0f}};
        RigBindMapping sentinelMap{};
        sentinelMap.bone_count = 7u;
        const RigBridgeDiagnostics singBuild = buildRigBindMapping(
            1u, oneParent, oneTrs, singularIbm, NonUniformScalePolicy::DecomposeSeparate, sentinelMap);
        check(singBuild.status == RigBridgeStatus::ErrInvalidAsset && sentinelMap.bone_count == 7u,
              "buildRigBindMapping must fail closed on singular IBM even under DecomposeSeparate");

        // Corrupted eval_order (child precedes parent) must fail closed without touching out_palette
        RigBindMapping badOrder{};
        badOrder.bone_count = 2u;
        badOrder.parent[0] = -1;
        badOrder.parent[1] = 0;
        badOrder.eval_order[0] = 1u; // child before parent!
        badOrder.eval_order[1] = 0u;
        ae::motion::Pose64 twoPose{};
        twoPose.count = 2u;
        AeRigDualQuatV1 guardPal[2]{};
        guardPal[0].real[0] = 77.0f;
        const RigBridgeDiagnostics badDiag = pose64ToDualQuatPalette(badOrder, twoPose, nullptr, guardPal);
        check(badDiag.status == RigBridgeStatus::ErrCycleDetected && guardPal[0].real[0] == 77.0f,
              "pose64ToDualQuatPalette must fail closed on invalid eval_order without touching out_palette");

        // Non-finite time / duration must clamp deterministically to 0.0f
        const float qnan = std::numeric_limits<float>::quiet_NaN();
        const float pinf = std::numeric_limits<float>::infinity();
        check(ae::geo::GltfAnimPlayer::wrapTimeDeterministic(qnan, 1.0f, false) == 0.0f &&
              ae::geo::GltfAnimPlayer::wrapTimeDeterministic(pinf, 1.0f, true) == 0.0f &&
              ae::geo::GltfAnimPlayer::wrapTimeDeterministic(0.5f, pinf, true) == 0.0f,
              "wrapTimeDeterministic must return 0.0f on NaN/Inf time or duration");
    }

    // 6h. Regression: GltfAnimPlayer NaN/non-monotonic keyframe times must not OOB-read or poison morphWeights
    {
        const float qnan = std::numeric_limits<float>::quiet_NaN();
        ae::geo::ImportedGltfAsset nanAsset{};
        nanAsset.ok        = true;
        nanAsset.unitScale = 1.0f;

        ae::geo::ImportedNode n0{};
        n0.nodeIndex        = 0;
        n0.parentIndex      = -1;
        n0.name             = "root_morph";
        n0.localTranslation = {0.0f, 0.0f, 0.0f};
        n0.localRotation    = {0.0f, 0.0f, 0.0f, 1.0f};
        n0.localScale       = {1.0f, 1.0f, 1.0f};
        n0.localMatrix      = ae::geo::Mat4::identity();
        n0.worldMatrix      = ae::geo::Mat4::identity();
        n0.skinIndex        = 0;
        n0.meshIndex        = 0;
        nanAsset.nodes.push_back(n0);

        ae::geo::ImportedMesh mesh{};
        mesh.defaultMorphWeights = {0.25f, 0.50f, 0.75f, 0.125f};
        nanAsset.meshes.push_back(mesh);

        ae::geo::ImportedSkin skin{};
        skin.skinIndex = 0;
        skin.jointNodeIndices = {0};
        skin.inverseBindMatrices = {ae::geo::Mat4::identity()};
        nanAsset.skins.push_back(skin);

        ae::geo::ImportedAnimClip clip{};
        clip.name        = "nan_weights_repro";
        clip.durationSec = 2.0f;

        ae::geo::ImportedAnimChannel trsCh{};
        trsCh.targetNode    = 0;
        trsCh.path          = ae::geo::AnimPath::Translation;
        trsCh.interpolation = ae::geo::AnimInterpolation::Linear;
        trsCh.components    = 3u;
        trsCh.times         = {0.0f, 2.0f};
        trsCh.values        = {0.0f, 0.0f, 0.0f,  1.0f, 0.0f, 0.0f};
        clip.channels.push_back(trsCh);

        ae::geo::ImportedAnimChannel wCh{};
        wCh.targetNode    = 0;
        wCh.path          = ae::geo::AnimPath::Weights;
        wCh.interpolation = ae::geo::AnimInterpolation::Linear;
        wCh.components    = 4u;
        wCh.times         = {0.0f, qnan};
        wCh.values        = {0.1f, 0.2f, 0.3f, 0.4f,  0.5f, 0.6f, 0.7f, 0.8f};
        clip.channels.push_back(wCh);
        nanAsset.animations.push_back(clip);

        ae::geo::GltfAnimPlayer player;
        ae::geo::GltfAnimError err{};
        check(player.bind(nanAsset, 0, &err), "GltfAnimPlayer::bind must succeed on valid-cap NaN-keyframe repro asset");
        const ae::geo::AnimSamplePose p1 = player.sample(0, 1.0f, true);
        const ae::geo::AnimSamplePose p2 = player.sample(0, 1.0f, true);
        check(p1.valid && p2.valid && p1.poseHashXxh3 == p2.poseHashXxh3,
              "GltfAnimPlayer::sample on NaN Weights keyframe must be deterministic with 0 OOB reads");
        check(p1.morphWeightCount == 4u, "morphWeightCount must preserve 4 default weights");
        for (uint32_t m = 0u; m < 4u; ++m) {
            check(isFiniteF32(p1.morphWeights[m]) && p1.morphWeights[m] == mesh.defaultMorphWeights[m],
                  "NaN Weights channel must fail closed and leave default finite morph weights intact");
        }

        // 6i. Regression: sampleGltfClipFixedPhaseToPose64 NaN keyframe times (Weights & TRS) must fail closed with ErrNonFiniteInput
        RigBindMapping nanMap{};
        const RigBridgeDiagnostics bm = buildRigBindMapping(nanAsset, 0, NonUniformScalePolicy::RejectStrict, nanMap);
        check(bm.ok(), "buildRigBindMapping must succeed on NaN-keyframe repro asset");

        ae::motion::Pose64 guardPose{};
        guardPose.count = 3u;
        guardPose.local[0].t = {9.0f, 8.0f, 7.0f};
        RigMorphFrame64 guardMorph{};
        guardMorph.count = 5u;
        guardMorph.weights[0] = 0.42f;

        const RigBridgeDiagnostics wNanDiag = sampleGltfClipFixedPhaseToPose64(
            nanAsset, nanMap, 0, 0x80000000u, true, NonUniformScalePolicy::RejectStrict, guardPose, guardMorph);
        check(wNanDiag.status == RigBridgeStatus::ErrNonFiniteInput &&
                  guardPose.count == 3u && guardPose.local[0].t.x == 9.0f &&
                  guardMorph.count == 5u && guardMorph.weights[0] == 0.42f,
              "sampleGltfClipFixedPhaseToPose64 must return ErrNonFiniteInput on NaN Weights keyframe without OOB or touching outputs");

        // Also verify NaN keyframe time in a LINEAR TRS channel fails closed with ErrNonFiniteInput
        ae::geo::ImportedGltfAsset nanTrsAsset = nanAsset;
        nanTrsAsset.animations[0].channels[1].times = {0.0f, 2.0f}; // make Weights valid
        nanTrsAsset.animations[0].channels[0].times = {0.0f, qnan}; // make TRS NaN
        const RigBridgeDiagnostics tNanDiag = sampleGltfClipFixedPhaseToPose64(
            nanTrsAsset, nanMap, 0, 0x80000000u, true, NonUniformScalePolicy::RejectStrict, guardPose, guardMorph);
        check(tNanDiag.status == RigBridgeStatus::ErrNonFiniteInput &&
                  guardPose.count == 3u && guardMorph.count == 5u,
              "sampleGltfClipFixedPhaseToPose64 must return ErrNonFiniteInput on NaN TRS keyframe without OOB or touching outputs");

        // Also verify non-monotonic keyframe times fail closed
        ae::geo::ImportedGltfAsset nonMonoAsset = nanAsset;
        nonMonoAsset.animations[0].channels[1].times = {1.5f, 0.5f};
        const RigBridgeDiagnostics nmDiag = sampleGltfClipFixedPhaseToPose64(
            nonMonoAsset, nanMap, 0, 0x80000000u, true, NonUniformScalePolicy::RejectStrict, guardPose, guardMorph);
        check(nmDiag.status == RigBridgeStatus::ErrNonFiniteInput &&
                  guardPose.count == 3u && guardMorph.count == 5u,
              "sampleGltfClipFixedPhaseToPose64 must fail closed on non-monotonic keyframe times");
    }

    // 6j. Regression: asset.unitScale parity between buildRigBindMapping and sampleGltfClipFixedPhaseToPose64
    {
        auto makeUnitScaleAsset = [](float uScale, uint32_t jointCount) {
            ae::geo::ImportedGltfAsset a{};
            a.ok        = true;
            a.unitScale = uScale;

            const ae::geo::Mat4 sMat = ae::geo::Mat4::fromTRS(
                {0.0f, 0.0f, 0.0f}, {0.0f, 0.0f, 0.0f, 1.0f}, {uScale, uScale, uScale});

            ae::geo::ImportedNode root{};
            root.nodeIndex        = 0;
            root.parentIndex      = -1;
            root.name             = "root";
            root.localTranslation = {0.5f, 1.25f, -0.75f};
            root.localRotation    = {0.0f, 0.0f, 0.0f, 1.0f};
            root.localScale       = {1.0f, 1.0f, 1.0f};
            root.localMatrix      = ae::geo::Mat4::fromTRS(root.localTranslation, root.localRotation, root.localScale);
            root.worldMatrix      = sMat * root.localMatrix;
            root.skinIndex        = 0;
            a.nodes.push_back(root);

            ae::geo::ImportedSkin skin{};
            skin.skinIndex = 0;
            skin.jointNodeIndices.push_back(0);
            // Pure glTF IBM = inv(G_raw_0) so skinMat = (S * G_raw) * IBM scales uniformly by unitScale
            skin.inverseBindMatrices.push_back(ae::geo::Mat4::fromTRS(
                {-root.localTranslation.x, -root.localTranslation.y, -root.localTranslation.z},
                {0.0f, 0.0f, 0.0f, 1.0f}, {1.0f, 1.0f, 1.0f}));

            if (jointCount >= 2u) {
                ae::geo::ImportedNode child{};
                child.nodeIndex        = 1;
                child.parentIndex      = 0;
                child.name             = "child";
                child.localTranslation = {0.0f, 0.8f, 0.2f};
                child.localRotation    = {0.0f, 0.0f, 0.0f, 1.0f};
                child.localScale       = {1.0f, 1.0f, 1.0f};
                child.localMatrix      = ae::geo::Mat4::fromTRS(child.localTranslation, child.localRotation, child.localScale);
                child.worldMatrix      = a.nodes[0].worldMatrix * child.localMatrix;
                a.nodes[0].children.push_back(1);
                a.nodes.push_back(child);

                skin.jointNodeIndices.push_back(1);
                skin.inverseBindMatrices.push_back(ae::geo::Mat4::fromTRS(
                    {-(root.localTranslation.x + child.localTranslation.x),
                     -(root.localTranslation.y + child.localTranslation.y),
                     -(root.localTranslation.z + child.localTranslation.z)},
                    {0.0f, 0.0f, 0.0f, 1.0f}, {1.0f, 1.0f, 1.0f}));
            }
            a.skins.push_back(skin);

            ae::geo::ImportedAnimClip clip{};
            clip.name        = "root_shift";
            clip.durationSec = 1.0f;
            ae::geo::ImportedAnimChannel rootT{};
            rootT.targetNode    = 0;
            rootT.path          = ae::geo::AnimPath::Translation;
            rootT.interpolation = ae::geo::AnimInterpolation::Linear;
            rootT.components    = 3u;
            rootT.times         = {0.0f, 1.0f};
            rootT.values        = {0.5f, 1.25f, -0.75f,  1.5f, 1.25f, -0.75f};
            clip.channels.push_back(rootT);
            a.animations.push_back(clip);
            return a;
        };

        const float testScales[] = {2.0f, 0.01f};
        for (float uScale : testScales) {
            for (uint32_t jc : {1u, 2u}) {
                const auto uAsset = makeUnitScaleAsset(uScale, jc);
                RigBindMapping uMap{};
                const RigBridgeDiagnostics bm = buildRigBindMapping(
                    uAsset, 0, NonUniformScalePolicy::RejectStrict, uMap);
                check(bm.ok(), "buildRigBindMapping must succeed for scaled skinned asset");

                ae::motion::Pose64 bindSample{};
                RigMorphFrame64 bindMorph{};
                const RigBridgeDiagnostics bs = sampleGltfClipFixedPhaseToPose64(
                    uAsset, uMap, -1, 0u, false, NonUniformScalePolicy::RejectStrict, bindSample, bindMorph);
                check(bs.ok() && bindSample.count == jc,
                      "sampleGltfClipFixedPhaseToPose64(clip_index=-1) must succeed for scaled asset");

                for (uint32_t i = 0u; i < jc; ++i) {
                    check(std::memcmp(&bindSample.local[i], &uMap.bind_local[i], sizeof(BoneTRS)) == 0,
                          "sampleGltfClipFixedPhaseToPose64(clip_index=-1) must match mapping.bind_local bit-for-bit");
                }
                check(detAbs(bindSample.local[0].s - uScale) < 1e-6f &&
                          detAbs(bindSample.local[0].t.x - (0.5f * uScale)) < 1e-5f,
                      "Root bind scale and translation must reflect asset.unitScale");
                if (jc == 2u) {
                    check(detAbs(bindSample.local[1].s - 1.0f) < 1e-6f &&
                              detAbs(bindSample.local[1].t.y - 0.8f) < 1e-5f,
                          "Child bind transform must NOT be double-scaled by asset.unitScale");
                }

                // Sampled clip at phase=0.5 (raw root t.x = 1.0 -> scaled root t.x = uScale * 1.0, scale = uScale)
                ae::motion::Pose64 clipSample{};
                RigMorphFrame64 clipMorph{};
                const RigBridgeDiagnostics cs = sampleGltfClipFixedPhaseToPose64(
                    uAsset, uMap, 0, 0x80000000u, false, NonUniformScalePolicy::RejectStrict, clipSample, clipMorph);
                check(cs.ok(), "Sampled clip must succeed with asset.unitScale");
                check(detAbs(clipSample.local[0].s - uScale) < 1e-6f &&
                          detAbs(clipSample.local[0].t.x - (1.0f * uScale)) < 1e-4f,
                      "Sampled clip root transform must preserve asset.unitScale without popping");

                // Verify FK skinMat = (S * G) * IBM produces world scale == uScale on both root and child (never uScale^2)
                std::array<AeRigDualQuatV1, 2> uPal{};
                ae::motion::WorldPose64 uWp{};
                std::array<float, kRigBridgeMaxBones> uSkinScales{};
                const RigBridgeDiagnostics pd = pose64ToDualQuatPalette(
                    uMap, bindSample, nullptr, uPal.data(), &uWp, &uSkinScales);
                check(pd.ok(), "pose64ToDualQuatPalette must succeed for unitScale asset");
                for (uint32_t i = 0u; i < jc; ++i) {
                    check(detAbs(uWp.scale[i] - uScale) < 1e-5f && detAbs(uSkinScales[i] - uScale) < 1e-5f,
                          "World and skin scale must equal asset.unitScale on every joint without double-scaling");
                }
            }
        }

        // Invalid unitScale (NaN, Inf, 0, negative) must fail closed with ErrNonFiniteInput
        const float badScales[] = {
            std::numeric_limits<float>::quiet_NaN(),
            std::numeric_limits<float>::infinity(),
            0.0f,
            -2.0f
        };
        const auto validRef = makeUnitScaleAsset(2.0f, 1u);
        RigBindMapping validRefMap{};
        check(buildRigBindMapping(validRef, 0, NonUniformScalePolicy::RejectStrict, validRefMap).ok(),
              "Valid unitScale=2 reference mapping must succeed");
        for (float bs : badScales) {
            auto badA = validRef;
            badA.unitScale = bs;
            RigBindMapping outM{};
            outM.bone_count = 11u;
            const RigBridgeDiagnostics d1 = buildRigBindMapping(badA, 0, NonUniformScalePolicy::RejectStrict, outM);
            check(d1.status == RigBridgeStatus::ErrNonFiniteInput && outM.bone_count == 11u,
                  "buildRigBindMapping must reject non-finite or non-positive asset.unitScale");

            ae::motion::Pose64 outP{};
            outP.count = 13u;
            RigMorphFrame64 outMf{};
            const RigBridgeDiagnostics d2 = sampleGltfClipFixedPhaseToPose64(
                badA, validRefMap, -1, 0u, false, NonUniformScalePolicy::RejectStrict, outP, outMf);
            check(d2.status == RigBridgeStatus::ErrNonFiniteInput && outP.count == 13u,
                  "sampleGltfClipFixedPhaseToPose64 must reject non-finite or non-positive asset.unitScale");
        }
    }

    std::printf("[V014_ANIM][PASS] Test 6c-j RigBridge Fail-Closed Caps (65 bones/65 morphs), Non-Uniform Scale, 720-deg Antipodal (0 flips), Top-K, Boundary & NaN/UnitScale Hardening\n");
}

} // namespace

int main() {
    DetSha256 shaRetarget{}, shaSwingTwist{}, shaIk6Dof{}, shaPhaseDiag{}, shaRigBridge{}, shaCombined{};

    testProportionalRetargeting(shaRetarget, shaCombined);
    testSwingTwistLimits(shaSwingTwist, shaCombined);
    testTwoBoneIk6Dof(shaIk6Dof, shaCombined);
    testPhaseSocketAndDiagnostics(shaPhaseDiag, shaCombined);
    testKinematicsHardeningRegressions();
    testRigBridgeAlgebraAndParity(shaRigBridge, shaCombined);

    char hexRetarget[65]{}, hexSwingTwist[65]{}, hexIk6Dof[65]{}, hexPhaseDiag[65]{}, hexRigBridge[65]{}, hexCombined[65]{};
    shaRetarget.finalizeHex(hexRetarget);
    shaSwingTwist.finalizeHex(hexSwingTwist);
    shaIk6Dof.finalizeHex(hexIk6Dof);
    shaPhaseDiag.finalizeHex(hexPhaseDiag);
    shaRigBridge.finalizeHex(hexRigBridge);
    shaCombined.finalizeHex(hexCombined);

    std::printf("V014_HASH RETARGET_SHA256=%s\n", hexRetarget);
    std::printf("V014_HASH SWING_TWIST_SHA256=%s\n", hexSwingTwist);
    std::printf("V014_HASH IK6DOF_SHA256=%s\n", hexIk6Dof);
    std::printf("V014_HASH PHASE_SOCKET_DIAG_SHA256=%s\n", hexPhaseDiag);
    std::printf("V014_HASH RIG_BRIDGE_SHA256=%s\n", hexRigBridge);
    std::printf("V014_HASH RIG_POSE_V1_LAYOUT_HASH=0x%016llx\n",
                static_cast<unsigned long long>(ae_rig_pose_v1_compute_layout_hash()));
    std::printf("V014_HASH COMBINED_SHA256=%s\n", hexCombined);

    if (gFailures != 0) {
        std::fprintf(stderr, "[V014_ANIM][SUMMARY] FAILED with %d error(s)\n", gFailures);
        return 1;
    }
    std::printf("[V014_ANIM][SUMMARY] ALL 6 PURE MATHEMATICAL KINEMATICS & RIG BRIDGE CHECKS PASSED\n");
    return 0;
}
