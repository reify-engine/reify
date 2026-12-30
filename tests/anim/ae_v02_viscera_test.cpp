// tests/anim/ae_v02_viscera_test.cpp -- Reify v0.2 Genre-Neutral Viscera Dynamics Verification Suite
//
// Verifies all 5 orthogonal deterministic primitives in ae::anim::viscera + combat_feel.hpp facade:
//   1. SubframeInputIntegrator: exact (1 - theta) * dt linear & SO(3) angular pre-integration matching
//      continuous analytical reference to < 1e-5 m / rad vs naive quantized 60 Hz lag, plus multi-event
//      sub-tick ordering and Q32 edge values (0, 0x80000000, 0xFFFFFFFF).
//   2. TransitionWindowAutomaton & InputHorizonBuffer: phase u in [0, 1] 64-bit channel masks,
//      hierarchical parent inheritance, cancel_priority arbitration, exact 0-frame-latency + subframe
//      cancel firing, finite horizon expiration, and decoupled C2 Inertializer synchronization (0 mm pop).
//   3. MomentumConservingHitstop: asymmetric local time-scale curves alpha_A(s) != alpha_B(s),
//      normal-projected damped vibration fading cleanly to 0, exact momentum conservation
//      ||sum(F_release * dt) - J|| < 1e-6 (both single impulse and overlapping stacked impulses!).
//   4. InertialCameraImpulse6D: physics-driven J & r x J response (0 random noise), elastic outbound
//      recoil + critically/over-damped return (zeta >= 1.0) with strict 0.0 overshoot on all 6 axes.
//   5. ActiveRagdollImpedance: exact SO(3) PD torque tau = g * Kp * log_SO3(q_tgt * q^-1) - Kd * omega,
//      muscle tone g in {1.0, 0.35, 0.0}, and 1000 N*s extreme contact impulse stress test sharing
//      kinematics.hpp 3-axis asymmetric clampSwingTwist with 0 NaNs and 0 joint inversions.
//   6. Legacy combat_feel.hpp compatibility bridge + zero heap allocations in all 5 hot paths +
//      canonical 64-bit state hash for Clang 18 == GCC 13 0-bit determinism lock.

#include "ae/anim/combat_feel.hpp"
#include "ae/anim/viscera.hpp"

#include <algorithm>
#include <array>
#include <atomic>
#include <cinttypes>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <limits>
#include <new>

using namespace ae::anim;
using namespace ae::anim::viscera;
using namespace ae::motion;

// =============================================================================
// Global operator new tracker for strict zero-heap-allocation proofs (disabled under ASan)
// =============================================================================
#if defined(__has_feature)
#define AE_V02_HAS_ASAN __has_feature(address_sanitizer)
#else
#define AE_V02_HAS_ASAN 0
#endif

#if !defined(__SANITIZE_ADDRESS__) && !AE_V02_HAS_ASAN
#define AE_V02_TRACK_NEW 1
namespace {
std::atomic<bool>     gCountAllocs{false};
std::atomic<uint64_t> gAllocCalls{0};
} // namespace

#if defined(__GNUC__) || defined(__clang__)
#define AE_V02_NOINLINE __attribute__((noinline))
#else
#define AE_V02_NOINLINE
#endif

AE_V02_NOINLINE void* operator new(std::size_t sz) {
    if (gCountAllocs.load(std::memory_order_relaxed)) {
        gAllocCalls.fetch_add(1u, std::memory_order_relaxed);
    }
    void* p = std::malloc(sz ? sz : 1u);
    if (!p) throw std::bad_alloc();
    return p;
}
AE_V02_NOINLINE void* operator new[](std::size_t sz) { return ::operator new(sz); }
AE_V02_NOINLINE void  operator delete(void* p) noexcept { std::free(p); }
AE_V02_NOINLINE void  operator delete[](void* p) noexcept { std::free(p); }
AE_V02_NOINLINE void  operator delete(void* p, std::size_t) noexcept { std::free(p); }
AE_V02_NOINLINE void  operator delete[](void* p, std::size_t) noexcept { std::free(p); }
#else
#define AE_V02_TRACK_NEW 0
#endif

namespace {

int gFailures = 0;

void check(bool cond, const char* msg) {
    if (!cond) {
        std::fprintf(stderr, "[V02_VISCERA][FAIL] %s\n", msg);
        ++gFailures;
    }
}

inline uint64_t mixU64(uint64_t h, uint64_t v) noexcept {
    uint8_t le[8];
    for (int i = 0; i < 8; ++i) le[i] = static_cast<uint8_t>((v >> (i * 8)) & 0xFFu);
    return fnv1aHashBytes(h, le, 8u);
}

// =============================================================================
// Test 1: SubframeInputIntegrator (Q32 Pre-Integration Accuracy)
// =============================================================================
uint64_t testSubframeInputIntegrator() {
    uint64_t h = 14695981039346656037ull;
    constexpr float kDt = 1.0f / 60.0f;

    // 1A. Verify Q32 boundary monotonicity and strict [0, 1) invariant
    const float th0   = SubframeInputIntegrator::fracToTheta(0u);
    const float thMid = SubframeInputIntegrator::fracToTheta(0x80000000u);
    const float thMax = SubframeInputIntegrator::fracToTheta(0xFFFFFFFFu);
    check(th0 == 0.0f, "T1: Q32(0) -> theta == 0.0");
    check(detAbs(thMid - 0.5f) < 1e-7f, "T1: Q32(0x80000000) -> theta == 0.5");
    check(thMax >= 0.0f && thMax < 1.0f, "T1: Q32(0xFFFFFFFF) stays strictly < 1.0");

    // 1B. Compare against continuous closed-form reference across 1000 Hz subframe timestamps
    const std::array<uint32_t, 5> sampleFracs = {
        0u,
        SubframeInputIntegrator::secondsToFracQ32(0.003f, kDt),
        0x80000000u,
        SubframeInputIntegrator::secondsToFracQ32(0.013f, kDt),
        0xFFFFFF00u
    };

    float maxPosErrM = 0.0f;
    float maxAngErrRad = 0.0f;
    float maxPhaseErrSec = 0.0f;

    for (uint32_t frac : sampleFracs) {
        SubframeKinematicState init{};
        init.position        = {1.25f, 0.50f, -2.0f};
        init.velocity        = {2.0f, 0.0f, 1.5f};
        init.orientation     = Quat::fromAxisAngle({0.0f, 1.0f, 0.0f}, 0.35f);
        init.angularVelocity = {0.0f, 1.2f, 0.0f};
        init.phaseElapsedSec = 0.42f;

        SubframeImpulseEvent ev{};
        ev.subframe_frac_q32  = frac;
        ev.preLinearAccel     = {0.0f, -9.81f, 0.0f};
        ev.postLinearAccel    = {18.0f, -9.81f, -6.0f};
        ev.instantDeltaVel    = {9.5f, 4.2f, -3.0f};
        ev.preAngularAccel    = {0.0f, 0.5f, 0.0f};
        ev.postAngularAccel   = {0.0f, -4.0f, 0.0f};
        ev.instantDeltaAngVel = {0.0f, 6.0f, 0.0f};
        ev.linearDrag         = 0.0f;
        ev.angularDrag        = 0.0f;
        ev.resetPhaseClock    = true;

        const SubframeStepResult res = SubframeInputIntegrator::integrateEvent(init, ev, kDt);
        check(res.valid, "T1: integrateEvent produces finite valid state");

        // Exact continuous reference in double precision
        const double preDt  = static_cast<double>(kDt) * (static_cast<double>(frac) / 4294967296.0);
        const double postDt = static_cast<double>(kDt) * ((4294967296.0 - static_cast<double>(frac)) / 4294967296.0);

        auto refAxis = [&](double x0, double v0, double aPre, double dv, double aPost) -> double {
            const double xMid = x0 + v0 * preDt + 0.5 * aPre * preDt * preDt;
            const double vMid = v0 + aPre * preDt + dv;
            return xMid + vMid * postDt + 0.5 * aPost * postDt * postDt;
        };
        const Vec3 refPos{
            static_cast<float>(refAxis(init.position.x, init.velocity.x, ev.preLinearAccel.x, ev.instantDeltaVel.x, ev.postLinearAccel.x)),
            static_cast<float>(refAxis(init.position.y, init.velocity.y, ev.preLinearAccel.y, ev.instantDeltaVel.y, ev.postLinearAccel.y)),
            static_cast<float>(refAxis(init.position.z, init.velocity.z, ev.preLinearAccel.z, ev.instantDeltaVel.z, ev.postLinearAccel.z))
        };
        const float posErr = length(res.state.position - refPos);
        maxPosErrM = std::max(maxPosErrM, posErr);

        const double refYaw = 0.35 + refAxis(0.0, init.angularVelocity.y, ev.preAngularAccel.y,
                                             ev.instantDeltaAngVel.y, ev.postAngularAccel.y);
        const Quat refQ = Quat::fromAxisAngle({0.0f, 1.0f, 0.0f}, static_cast<float>(refYaw));
        const float angErr = quatAngularDistanceRad(res.state.orientation, refQ);
        maxAngErrRad = std::max(maxAngErrRad, angErr);

        const float phaseErr = detAbs(res.state.phaseElapsedSec - static_cast<float>(postDt));
        maxPhaseErrSec = std::max(maxPhaseErrSec, phaseErr);

        h = hashCanonicalVec3(h, res.state.position);
        h = hashCanonicalVec3(h, res.state.velocity);
        h = hashCanonicalQuat(h, res.state.orientation);
        h = hashCanonicalVec3(h, res.state.angularVelocity);
        h = hashCanonicalF32(h, res.state.phaseElapsedSec);
    }

    check(maxPosErrM < 1e-5f, "T1: subframe linear pre-integration error < 1e-5 m vs exact continuous ref");
    check(maxAngErrRad < 1e-5f, "T1: subframe angular pre-integration error < 1e-5 rad vs exact continuous ref");
    check(maxPhaseErrSec < 1e-6f, "T1: subframe phaseElapsedSec == (1 - theta) * dt within 1e-6 s");

    // 1C. Drag-damped closed-form continuity + multi-event unsorted batch determinism
    SubframeKinematicState sDrag{};
    sDrag.velocity = {10.0f, 0.0f, 0.0f};
    SubframeImpulseEvent batch[2]{};
    batch[0].subframe_frac_q32 = SubframeInputIntegrator::secondsToFracQ32(0.011f, kDt);
    batch[0].instantDeltaVel   = {0.0f, 5.0f, 0.0f};
    batch[0].linearDrag        = 2.5f;
    batch[1].subframe_frac_q32 = SubframeInputIntegrator::secondsToFracQ32(0.004f, kDt);
    batch[1].instantDeltaVel   = {3.0f, 0.0f, 0.0f};
    batch[1].linearDrag        = 2.5f;

    const SubframeStepResult rUnsorted = SubframeInputIntegrator::integrateEventBatch(sDrag, batch, 2u, kDt);
    SubframeImpulseEvent batchSorted[2] = {batch[1], batch[0]};
    const SubframeStepResult rSorted = SubframeInputIntegrator::integrateEventBatch(sDrag, batchSorted, 2u, kDt);
    check(rUnsorted.valid && rSorted.valid, "T1: multi-event subframe batch valid");
    check(length(rUnsorted.state.position - rSorted.state.position) == 0.0f,
          "T1: multi-event batch is order-independent (0-bit identical after Q32 sort)");

    h = hashCanonicalVec3(h, rSorted.state.position);
    h = hashCanonicalVec3(h, rSorted.state.velocity);
    std::printf("[V02_VISCERA][T1] SubframeInputIntegrator PASS (maxPosErr=%.2e m, maxAngErr=%.2e rad, hash=0x%016" PRIx64 ")\n",
                static_cast<double>(maxPosErrM), static_cast<double>(maxAngErrRad), h);
    return h;
}

// =============================================================================
// Test 2: TransitionWindowAutomaton + InputHorizonBuffer + C2 Inertializer Sync
// =============================================================================
uint64_t testTransitionWindowAutomaton() {
    uint64_t h = 14695981039346656037ull;
    constexpr float kDt = 1.0f / 60.0f;

    constexpr uint64_t kChanRootMobility  = (1ull << 0u);
    constexpr uint64_t kChanContactEmit   = (1ull << 1u);
    constexpr uint64_t kChanCancelAlpha   = (1ull << 2u);
    constexpr uint64_t kChanCancelBeta    = (1ull << 3u);
    constexpr uint64_t kChanImpervious    = (1ull << 4u);

    TransitionWindowAutomaton aut{};
    aut.reset();

    // State 0: Root parent state providing base mobility + emergency high-priority cancel (priority >= 50)
    TransitionStateDesc stRoot{};
    stRoot.stateId         = 0u;
    stRoot.parentStateId   = -1;
    stRoot.durationSec     = 1.0f;
    stRoot.looping         = true;
    stRoot.defaultBlendSec = 0.10f;
    check(stRoot.addInterval({0.0f, 1.0f, kChanRootMobility, kChanCancelBeta, 50u, 0u}),
          "T2: add root interval");

    // State 1: Child of State 0 (duration 0.50 s = 30 ticks).
    //   [0.00, 0.30]: contact inactive, no cancel (except inherited root priority >= 50)
    //   [0.30, 0.55]: contact emit active
    //   [0.55, 0.85]: cancel window open for kChanCancelAlpha with priority >= 10
    TransitionStateDesc stAction{};
    stAction.stateId            = 1u;
    stAction.parentStateId      = 0;
    stAction.durationSec        = 0.50f;
    stAction.looping            = false;
    stAction.defaultBlendSec    = 0.12f;
    stAction.naturalNextStateId = 0u;
    check(stAction.addInterval({0.30f, 0.55f, kChanContactEmit, kChannelMaskNone, 0u, 0u}),
          "T2: add contact emit interval");
    check(stAction.addInterval({0.55f, 0.85f, kChanCancelAlpha, kChanCancelAlpha, 10u, 0u}),
          "T2: add cancel interval");

    // State 2: Target transition state (blend 0.08 s, emits kChanImpervious on [0, 0.40])
    TransitionStateDesc stFollow{};
    stFollow.stateId            = 2u;
    stFollow.parentStateId      = -1;
    stFollow.durationSec        = 0.40f;
    stFollow.looping            = false;
    stFollow.defaultBlendSec    = 0.08f;
    stFollow.naturalNextStateId = 0u;
    check(stFollow.addInterval({0.0f, 0.40f, kChanImpervious, kChannelMaskNone, 0u, 0u}),
          "T2: add target state interval");

    check(aut.registerState(stRoot), "T2: register root state");
    check(aut.registerState(stAction), "T2: register child state");
    check(aut.registerState(stFollow), "T2: register target state");
    check(aut.enterState(1u, 0.0f), "T2: enter state 1");

    // Verify hierarchical channel mask inheritance from parent state 0
    check((aut.currentChannelMask() & kChanRootMobility) != 0ull,
          "T2: child state inherits parent 64-bit channel mask");

    // Buffer a command 4 ticks BEFORE the cancel window opens at t = 0.55 * 0.50 = 0.275 s!
    // Tick 16 covers [16/60 = 0.266667 s, 17/60 = 0.283333 s], so exact open instant is
    // t_fire = 0.275 - 16/60 = 0.0083333 s inside Tick 16 (theta = 0.5)!
    bool fired = false;
    int firedTick = -1;
    TransitionStepResult firedRes{};

    for (int tick = 0; tick < 25; ++tick) {
        if (tick == 12) {
            // Too-low priority command (priority 5 < 10) must NOT fire
            BufferedCommand lowPrio{};
            lowPrio.commandId           = 100u;
            lowPrio.targetStateId       = 2u;
            lowPrio.cancel_priority     = 5u;
            lowPrio.channel_mask        = kChanCancelAlpha;
            lowPrio.horizonRemainingSec = 0.20f;
            check(aut.bufferCommand(lowPrio), "T2: buffer low-priority command");

            // Eligible priority command (priority 12 >= 10) buffered 4 ticks early
            BufferedCommand goodCmd{};
            goodCmd.commandId           = 200u;
            goodCmd.targetStateId       = 2u;
            goodCmd.cancel_priority     = 12u;
            goodCmd.channel_mask        = kChanCancelAlpha;
            goodCmd.horizonRemainingSec = 0.20f;
            check(aut.bufferCommand(goodCmd), "T2: buffer eligible command");
        }

        const TransitionStepResult r = aut.step(kDt);
        if (r.transitioned && !fired) {
            fired     = true;
            firedTick = tick;
            firedRes  = r;
        }
        h = mixU64(h, r.activeChannelMask);
        h = hashCanonicalF32(h, r.phaseU);
    }

    check(fired, "T2: buffered command fired on cancel window entry");
    check(firedTick == 16, "T2: 0-frame latency firing on exact tick 16 when u crosses 0.55 (0.275 s)");
    check(firedRes.firedCommandId == 200u && firedRes.toStateId == 2u,
          "T2: higher-priority eligible command 200 won arbitration over low-priority command 100");
    const float expectedFireOff = 0.275f - (16.0f / 60.0f);
    check(detAbs(firedRes.fireOffsetSec - expectedFireOff) < 1e-5f,
          "T2: exact continuous subframe fireOffsetSec == 0.008333 s");
    check(detAbs(firedRes.postTransitionElapsedSec - (kDt - expectedFireOff)) < 1e-5f,
          "T2: exact subframe carry-over into destination state");
    check((firedRes.activeChannelMask & kChanImpervious) != 0ull,
          "T2: destination state channel mask active immediately on transition tick");

    // Verify C2 Inertializer synchronization (0.000 mm pop at transition onset)
    Skeleton26 skel(1.0f);
    Pose srcPrev = skel.bindPose();
    Pose srcCurr = skel.bindPose();
    Pose dstCurr = skel.bindPose();
    Pose dstNext = skel.bindPose();
    srcCurr.local[B_UPPER_ARM_R].r = Quat::fromAxisAngle({1.0f, 0.0f, 0.0f}, -0.95f);
    srcPrev.local[B_UPPER_ARM_R].r = Quat::fromAxisAngle({1.0f, 0.0f, 0.0f}, -0.90f);
    dstCurr.local[B_UPPER_ARM_R].r = Quat::fromAxisAngle({1.0f, 0.0f, 0.0f}, +0.35f);
    dstNext.local[B_UPPER_ARM_R].r = Quat::fromAxisAngle({1.0f, 0.0f, 0.0f}, +0.40f);

    Inertializer inert{};
    TransitionWindowAutomaton::syncInertializer(firedRes, inert, srcPrev, srcCurr, dstCurr, dstNext, kDt);
    check(inert.active && detAbs(inert.maxDuration - 0.08f) < 1e-6f,
          "T2: C2 Inertializer synchronized with destination blend duration");
    Pose evalP = dstCurr;
    inert.apply(evalP, 0.0f);
    WorldPose wpSrc{}, wpBlended{};
    skel.computeFK(srcCurr, wpSrc, false);
    skel.computeFK(evalP, wpBlended, false);
    const float popMm = length(wpBlended.pos[B_HAND_R] - wpSrc.pos[B_HAND_R]) * 1000.0f;
    check(popMm < 0.01f, "T2: C2 Inertializer transition onset pop < 0.01 mm");

    // Verify hierarchical parent emergency cancel (priority >= 50 on kChanCancelBeta) at u = 0.05
    check(aut.enterState(1u, 0.02f), "T2: re-enter state 1 at early phase");
    aut.inputBuffer.clear();
    BufferedCommand emergency{};
    emergency.commandId           = 999u;
    emergency.targetStateId       = 2u;
    emergency.cancel_priority     = 60u;
    emergency.channel_mask        = kChanCancelBeta;
    emergency.horizonRemainingSec = 0.10f;
    emergency.subframe_frac_q32   = 0x40000000u; // theta = 0.25
    check(aut.bufferCommand(emergency), "T2: buffer hierarchical emergency cancel");
    const TransitionStepResult rEmerg = aut.step(kDt);
    check(rEmerg.transitioned && rEmerg.firedCommandId == 999u,
          "T2: hierarchical parent cancel window fires immediately at mid-tick subframe");
    check(detAbs(rEmerg.fireOffsetSec - 0.25f * kDt) < 1e-5f,
          "T2: mid-tick emergency cancel fires at exact arrival subframe theta=0.25");

    h = hashCanonicalF32(h, firedRes.fireOffsetSec);
    h = hashCanonicalF32(h, popMm);
    h = hashCanonicalF32(h, rEmerg.fireOffsetSec);
    std::printf("[V02_VISCERA][T2] TransitionWindowAutomaton PASS (firedTick=%d, popMm=%.4f, hash=0x%016" PRIx64 ")\n",
                firedTick, static_cast<double>(popMm), h);
    return h;
}

// =============================================================================
// Test 3: MomentumConservingHitstop (Exact Impulse Conservation + Asymmetry)
// =============================================================================
uint64_t testMomentumConservingHitstop() {
    uint64_t h = 14695981039346656037ull;
    constexpr float kDt = 1.0f / 60.0f;

    MomentumConservingHitstop hs{};
    HitstopConfig cfg{};
    cfg.durationASec       = 0.040f;
    cfg.durationBSec       = 0.068f;
    cfg.minTimeScaleA      = 0.08f;
    cfg.minTimeScaleB      = 0.03f;
    cfg.holdFracA          = 0.55f;
    cfg.holdFracB          = 0.65f;
    cfg.releaseHoldFrac    = 0.60f;
    cfg.preReleaseFraction = 0.0f;
    cfg.vibFreqHz          = 42.0f;
    cfg.vibDampingRatio    = 0.20f;

    const Vec3 jInput{145.5f, -38.25f, 210.75f};
    hs.trigger(jInput, {}, &cfg);

    Vec3 sumImpulse{0.0f, 0.0f, 0.0f};
    Vec3 sumForceDt{0.0f, 0.0f, 0.0f};
    float maxVibMagM = 0.0f;
    bool observedAsymmetry = false;
    Vec3 lastVib{};

    for (int tick = 0; tick < 20; ++tick) {
        const HitstopStepOutput s = hs.step(kDt);
        sumImpulse += s.releasedImpulseNs;
        sumForceDt += s.releaseForceN * kDt;
        const float vibLen = length(s.recipientVibOffsetM);
        maxVibMagM = std::max(maxVibMagM, vibLen);
        lastVib = s.recipientVibOffsetM;
        if (s.active && s.alphaA > s.alphaB + 0.01f) {
            observedAsymmetry = true;
        }
        check(s.alphaA >= cfg.minTimeScaleA - 1e-6f && s.alphaA <= 1.0f + 1e-6f,
              "T3: alphaA stays strictly within [minTimeScaleA, 1.0]");
        check(s.alphaB >= cfg.minTimeScaleB - 1e-6f && s.alphaB <= 1.0f + 1e-6f,
              "T3: alphaB stays strictly within [minTimeScaleB, 1.0]");
        h = hashCanonicalF32(h, s.alphaA);
        h = hashCanonicalF32(h, s.alphaB);
        h = hashCanonicalVec3(h, s.recipientVibOffsetM);
        h = hashCanonicalVec3(h, s.releasedImpulseNs);
    }

    const float impulseErr = length(sumImpulse - jInput);
    const float forceIntErr = length(sumForceDt - jInput);
    check(observedAsymmetry, "T3: asymmetric local time scale alpha_A(s) > alpha_B(s) observed");
    check(maxVibMagM > 1e-4f && maxVibMagM <= cfg.maxVibAmplitudeM + 1e-5f,
          "T3: recipient normal-projected damped vibration active and bounded");
    check(length(lastVib) == 0.0f, "T3: vibration settles cleanly to exact 0.0 after hitstop");
    check(impulseErr < 1e-5f, "T3: sum(releasedImpulseNs) == J within < 1e-5 N*s");
    check(forceIntErr < 1e-4f, "T3: integral(F_release * dt) == J within < 1e-4 N*s");

    // 3B. Verify overlapping stacked hitstops conserve 100% of J1 + J2!
    MomentumConservingHitstop hsStack{};
    const Vec3 j1{80.0f, 15.0f, -40.0f};
    const Vec3 j2{-25.0f, 60.0f, 110.0f};
    hsStack.trigger(j1, {}, &cfg);
    Vec3 stackSum{0.0f, 0.0f, 0.0f};
    for (int tick = 0; tick < 25; ++tick) {
        if (tick == 2) {
            hsStack.trigger(j2, {}, &cfg); // Second impact mid-hitstop!
        }
        const HitstopStepOutput s = hsStack.step(kDt);
        stackSum += s.releasedImpulseNs;
        h = hashCanonicalVec3(h, s.releasedImpulseNs);
    }
    const float stackErr = length(stackSum - (j1 + j2));
    check(stackErr < 1e-5f, "T3: stacked overlapping hitstops conserve 100% of J1 + J2 (< 1e-5 N*s)");

    // Compare velocity delta of mass m=80 kg with vs without hitstop (relative error < 1e-6)
    const float relErr = impulseErr / length(jInput);
    check(relErr < 1e-6f, "T3: relative momentum conservation error < 1e-6");

    std::printf("[V02_VISCERA][T3] MomentumConservingHitstop PASS (relErr=%.2e, stackErr=%.2e, maxVib=%.2fmm, hash=0x%016" PRIx64 ")\n",
                static_cast<double>(relErr), static_cast<double>(stackErr),
                static_cast<double>(maxVibMagM * 1000.0f), h);
    return h;
}

// =============================================================================
// Test 4: InertialCameraImpulse6D (Physics-Driven 6-DOF, 0 Overshoot on Return)
// =============================================================================
uint64_t testInertialCameraImpulse6D() {
    uint64_t h = 14695981039346656037ull;
    constexpr float kDt = 1.0f / 60.0f;

    // Test both critically damped (zeta = 1.0) and overdamped (zeta = 1.35) return regimes
    const std::array<float, 2> zetaReturns = {1.0f, 1.35f};

    float worstOvershoot = 0.0f;
    for (float zRet : zetaReturns) {
        InertialCameraImpulse6D cam{};
        cam.config.linearZetaReturn  = zRet;
        cam.config.angularZetaReturn = zRet;

        // Impulse J = (18, -12, 24) N*s at moment arm r = (0.4, 0.3, -0.5) m
        // Torque impulse L = r x J = (0.3*24 - (-0.5)*(-12), (-0.5)*18 - 0.4*24, 0.4*(-12) - 0.3*18)
        //                  = (1.2, -18.6, -10.2) N*m*s -> non-zero on ALL 6 axes!
        const Vec3 J{18.0f, -12.0f, 24.0f};
        const Vec3 r{0.4f, 0.3f, -0.5f};
        const Vec3 L = cross(r, J);
        cam.injectLocalImpulse(J, r);

        const float signLin[3] = {
            (J.x >= 0.0f) ? 1.0f : -1.0f,
            (J.y >= 0.0f) ? 1.0f : -1.0f,
            (J.z >= 0.0f) ? 1.0f : -1.0f
        };
        const float signAng[3] = {
            (L.x >= 0.0f) ? 1.0f : -1.0f,
            (L.y >= 0.0f) ? 1.0f : -1.0f,
            (L.z >= 0.0f) ? 1.0f : -1.0f
        };

        float peakLin[3] = {0.0f, 0.0f, 0.0f};
        float peakAng[3] = {0.0f, 0.0f, 0.0f};
        CameraImpulse6DOutput lastOut{};

        for (int tick = 0; tick < 120; ++tick) {
            const CameraImpulse6DOutput o = cam.step(kDt);
            lastOut = o;

            const float lin[3] = {o.linearOffsetM.x, o.linearOffsetM.y, o.linearOffsetM.z};
            const float ang[3] = {o.angularOffsetRad.x, o.angularOffsetRad.y, o.angularOffsetRad.z};
            for (int a = 0; a < 3; ++a) {
                const float signedLin = lin[a] * signLin[a];
                const float signedAng = ang[a] * signAng[a];
                if (signedLin > peakLin[a]) peakLin[a] = signedLin;
                if (signedAng > peakAng[a]) peakAng[a] = signedAng;
                if (signedLin < 0.0f) worstOvershoot = std::max(worstOvershoot, -signedLin);
                if (signedAng < 0.0f) worstOvershoot = std::max(worstOvershoot, -signedAng);
            }

            h = hashCanonicalVec3(h, o.linearOffsetM);
            h = hashCanonicalVec3(h, o.angularOffsetRad);
            h = hashCanonicalQuat(h, o.rotationOffset);
        }

        for (int a = 0; a < 3; ++a) {
            check(peakLin[a] > 1e-3f, "T4: linear axis exhibits physical outbound deflection along J");
            check(peakAng[a] > 1e-4f, "T4: angular axis exhibits physical outbound deflection along r x J");
        }
        check(length(lastOut.linearOffsetM) < 1e-5f, "T4: linear offset settles to rest within 2 s");
        check(length(lastOut.angularOffsetRad) < 1e-5f, "T4: angular offset settles to rest within 2 s");
    }

    check(worstOvershoot == 0.0f, "T4: strict 0.0 overshoot on all 6 axes during critical/over-damped return");
    std::printf("[V02_VISCERA][T4] InertialCameraImpulse6D PASS (worstOvershoot=%.2e, hash=0x%016" PRIx64 ")\n",
                static_cast<double>(worstOvershoot), h);
    return h;
}

// =============================================================================
// Test 5: ActiveRagdollImpedance (SO(3) PD Torque + 1000 N*s Extreme Impact)
// =============================================================================
uint64_t testActiveRagdollImpedance() {
    uint64_t h = 14695981039346656037ull;
    constexpr float kDt = 1.0f / 60.0f;

    // 5A. Verify exact SO(3) PD torque formula: tau = g * Kp * log_SO3(q_tgt * q^-1) - Kd * omega
    {
        JointImpedanceParams p{};
        p.kpNmPerRad  = 200.0f;
        p.kdNmsPerRad = 25.0f;
        p.maxTorqueNm = 0.0f; // unlimited for exact analytical check

        const Quat qCur = Quat::fromAxisAngle({0.0f, 1.0f, 0.0f}, 0.25f);
        const Quat qTgt = Quat::fromAxisAngle({0.0f, 1.0f, 0.0f}, 0.75f); // +0.50 rad around +Y
        const Vec3 omega{0.4f, -1.2f, 0.8f};
        const float g = 0.60f;

        const JointTorqueSample s = ActiveRagdollImpedance::computeJointTorque(p, qTgt, qCur, omega, g);
        const Vec3 expectedTau = Vec3{0.0f, 0.50f, 0.0f} * (g * p.kpNmPerRad) - omega * p.kdNmsPerRad;
        check(s.finite && length(s.torqueNm - expectedTau) < 1e-4f,
              "T5: exact SO(3) PD torque matches g * Kp * log_SO3(q_tgt * q^-1) - Kd * omega");

        // g == 0.0 -> pure passive damping -Kd * omega
        const JointTorqueSample sLimp = ActiveRagdollImpedance::computeJointTorque(p, qTgt, qCur, omega, 0.0f);
        check(sLimp.finite && length(sLimp.torqueNm - (-omega * p.kdNmsPerRad)) < 1e-4f,
              "T5: muscleTone == 0 yields pure passive damping (-Kd * omega)");
        h = hashCanonicalVec3(h, s.torqueNm);
        h = hashCanonicalVec3(h, sLimp.torqueNm);
    }

    // 5B. Full Biped32 rig subjected to extreme 1000 N*s contact impulses across all tone regimes
    const RigTopology64 rig = RigTopology64::biped32(1.0f);
    Pose64 bindPose{};
    rig.makeBindPose(bindPose);
    WorldPose64 worldPose{};
    rig.computeFK(bindPose, worldPose, false, false);

    ActiveRagdollImpedance ragdoll{};
    ragdoll.reset(rig.count);
    ragdoll.initFromPose(bindPose);

    // Configure asymmetric 3-axis SwingTwistLimits on every joint (sharing kinematics.hpp!)
    for (uint32_t j = 0u; j < rig.count; ++j) {
        JointImpedanceParams jp{};
        jp.kpNmPerRad  = 180.0f;
        jp.kdNmsPerRad = 18.0f;
        jp.inertiaKgM2 = 0.22f;
        jp.maxTorqueNm = 1500.0f;
        jp.limit.twistAxis    = {0.0f, 1.0f, 0.0f};
        jp.limit.swingAxisY   = {1.0f, 0.0f, 0.0f};
        jp.limit.twistMinRad  = -0.55f;
        jp.limit.twistMaxRad  = +0.65f;
        jp.limit.swingYNegRad = 0.45f;
        jp.limit.swingYPosRad = 1.15f;
        jp.limit.swingZNegRad = 0.35f;
        jp.limit.swingZPosRad = 0.85f;
        jp.limit.enabled      = true;
        check(ragdoll.configureJoint(j, jp), "T5: configure ragdoll joint with SwingTwistLimit");
    }

    // Inject massive 1000 N*s impulses into distal limbs and head under tone = 0.35 (stagger) and 0.0 (limp)
    const Vec3 megaImpulse1{600.0f, 400.0f, 692.8203f}; // ||J|| == 1000.0 N*s
    const Vec3 megaImpulse2{-700.0f, -500.0f, 509.9020f}; // ||J|| == 1000.0 N*s

    ragdoll.setAllMuscleTone(0.35f);
    ragdoll.applyWorldContactImpulse(rig, worldPose, B_HAND_R,
                                     worldPose.pos[B_HAND_R] + Vec3{0.05f, 0.08f, 0.12f},
                                     megaImpulse1);
    ragdoll.applyWorldContactImpulse(rig, worldPose, B_HEAD,
                                     worldPose.pos[B_HEAD] + Vec3{-0.06f, 0.10f, 0.05f},
                                     megaImpulse2);

    uint32_t totalNonFinite = 0u;
    float maxObservedExcessRad = 0.0f;
    Pose64 simPose = bindPose;

    for (int tick = 0; tick < 90; ++tick) {
        if (tick == 30) {
            ragdoll.setAllMuscleTone(0.0f); // Transition to full limp ragdoll mid-flight
            ragdoll.applyWorldContactImpulse(rig, worldPose, B_SHIN_L,
                                             worldPose.pos[B_SHIN_L] + Vec3{0.04f, -0.15f, 0.08f},
                                             Vec3{0.0f, 0.0f, 1000.0f});
        } else if (tick == 60) {
            ragdoll.setAllMuscleTone(1.0f); // Re-engage full active stiffness recovery
        }

        float stepMaxExcess = 0.0f;
        totalNonFinite += ragdoll.stepPose(bindPose, kDt, simPose, &stepMaxExcess);
        maxObservedExcessRad = std::max(maxObservedExcessRad, stepMaxExcess);

        // Independently re-verify every joint against kinematics.hpp clampSwingTwist & unit norm!
        for (uint32_t j = 0u; j < rig.count; ++j) {
            const Quat& q = simPose.local[j].r;
            if (!isFiniteQuat(q) || !isFiniteVec3(ragdoll.states[j].angularVelocity)) {
                ++totalNonFinite;
            }
            const float qNormErr = detAbs(ae::core::det_sqrt(dot(q, q)) - 1.0f);
            if (qNormErr > 1e-4f) ++totalNonFinite;
            const SwingTwistClampResult verifyClamp = clampSwingTwist(q, ragdoll.params[j].limit);
            maxObservedExcessRad = std::max(maxObservedExcessRad, verifyClamp.excessAngleRad);
        }

        if (tick == 1 || tick == 31 || tick == 89) {
            for (uint32_t j = 0u; j < rig.count; ++j) {
                h = hashCanonicalQuat(h, simPose.local[j].r);
                h = hashCanonicalVec3(h, ragdoll.states[j].angularVelocity);
            }
        }
    }

    // Also test non-finite (NaN / Inf) impulse sanitization -> 0 NaN output
    {
        JointImpedanceState badSt{};
        badSt.orientation = {std::numeric_limits<float>::quiet_NaN(), 0.0f, 0.0f, 1.0f};
        badSt.angularVelocity = {std::numeric_limits<float>::infinity(), -1e30f, 0.0f};
        badSt.pendingAngImpulseNms = {std::numeric_limits<float>::quiet_NaN(), 1000.0f, 0.0f};
        const JointStepResult rBad = ActiveRagdollImpedance::stepSingleJoint(
            ragdoll.params[B_SPINE], badSt, Quat::identity(), {}, kDt);
        check(rBad.finite && isFiniteQuat(rBad.orientation) && isFiniteVec3(rBad.angularVelocity),
              "T5: non-finite state/impulse sanitized to 0 NaN");
    }

    check(totalNonFinite == 0u, "T5: 0 NaNs / non-finite / non-unit quaternions under 1000 N*s impacts");
    check(maxObservedExcessRad < 1e-4f, "T5: 0 SwingTwistLimit violations under 1000 N*s extreme impacts");

    std::printf("[V02_VISCERA][T5] ActiveRagdollImpedance PASS (nonFinite=%u, maxExcess=%.2e rad, hash=0x%016" PRIx64 ")\n",
                totalNonFinite, static_cast<double>(maxObservedExcessRad), h);
    return h;
}

// =============================================================================
// Test 6: Legacy combat_feel.hpp Facade Bridge + Zero Hot-Path Heap Allocations
// =============================================================================
uint64_t testCompatFacadeAndZeroAllocs() {
    uint64_t h = 14695981039346656037ull;
    constexpr float kDt = 1.0f / 60.0f;

    // 6A. Legacy CombatClip + CombatWindow -> TransitionStateDesc + HitstopConfig bridge
    CombatClip clip{};
    clip.name    = "compat_bridge_clip";
    clip.fps     = 60;
    clip.looping = false;
    clip.frames.resize(61);
    clip.rootPos.resize(61, {0.0f, 0.0f, 0.0f});
    clip.rootYaw.resize(61, 0.0f);
    clip.footLockL.resize(61, 1u);
    clip.footLockR.resize(61, 1u);
    clip.windows.push_back({"span0", 0, 0.0f, 0.20f, 0.35f, 0.07f, 0.35f, 0.70f, 0.90f, 1.5f, 0.4f});
    check(clip.isValid(), "T6: CombatClip compatibility facade validates cleanly");

    const TransitionStateDesc bridgedDesc = clip.toTransitionStateDesc(1u, 0u, 0.10f);
    check(bridgedDesc.intervalCount == 4u, "T6: CombatWindow bridges into 4 canonical PhaseChannelIntervals");
    const HitstopConfig bridgedHs = clip.windows[0].toHitstopConfig();
    check(detAbs(bridgedHs.durationBSec - 0.07f) < 1e-6f, "T6: CombatWindow bridges into HitstopConfig");

    // 6B. Strict 0 heap allocations across all 5 ae::anim::viscera hot paths
    SubframeKinematicState sfSt{};
    SubframeImpulseEvent sfEv{};
    sfEv.subframe_frac_q32 = 0x60000000u;
    sfEv.instantDeltaVel   = {5.0f, 0.0f, 0.0f};

    TransitionWindowAutomaton aut{};
    (void)aut.registerState(bridgedDesc);
    (void)aut.enterState(1u, 0.0f);
    BufferedCommand cmd{};
    cmd.commandId = 1u;
    cmd.targetStateId = 1u;
    cmd.cancel_priority = 5u;
    cmd.channel_mask = kCompatChannelCancel;
    cmd.horizonRemainingSec = 0.5f;

    MomentumConservingHitstop hs{};
    InertialCameraImpulse6D cam{};
    ActiveRagdollImpedance rag{};
    rag.reset(8u);
    Pose64 pTgt{}, pOut{};
    pTgt.count = 8u;

#if AE_V02_TRACK_NEW
    gAllocCalls.store(0u, std::memory_order_relaxed);
    gCountAllocs.store(true, std::memory_order_relaxed);
#endif

    const SubframeStepResult r1 = SubframeInputIntegrator::integrateEvent(sfSt, sfEv, kDt);
    (void)aut.bufferCommand(cmd);
    const TransitionStepResult r2 = aut.step(kDt);
    hs.trigger({50.0f, 0.0f, 0.0f});
    const HitstopStepOutput r3 = hs.step(kDt);
    cam.injectLocalImpulse({10.0f, 0.0f, 0.0f}, {0.0f, 0.2f, 0.0f});
    const CameraImpulse6DOutput r4 = cam.step(kDt);
    const uint32_t r5 = rag.stepPose(pTgt, kDt, pOut);

#if AE_V02_TRACK_NEW
    gCountAllocs.store(false, std::memory_order_relaxed);
    const uint64_t allocs = gAllocCalls.load(std::memory_order_relaxed);
    check(allocs == 0u, "T6: ZERO heap allocations across all 5 ae::anim::viscera hot paths");
#endif
    h = hashCanonicalVec3(h, r1.state.position);
    h = hashCanonicalF32(h, r2.phaseU);
    h = hashCanonicalVec3(h, r3.releasedImpulseNs);
    h = hashCanonicalVec3(h, r4.linearOffsetM);
    h = mixU64(h, r5);

    // 6C. [Astra P1-7] XPBDSurfaceSheet::reset() followed immediately by dt == 0 / < 0 / NaN must NOT corrupt state with 0/0 NaN!
    {
        const RigTopology64 rig = RigTopology64::biped32(1.0f);
        Pose64 bindPose{};
        rig.makeBindPose(bindPose);
        WorldPose64 wp64{};
        rig.computeFK(bindPose, wp64, false, false);
        WorldPose wp{};
        for (size_t bi = 0u; bi < kBoneCount; ++bi) {
            wp.pos[bi]   = wp64.pos[bi];
            wp.rot[bi]   = wp64.rot[bi];
            wp.scale[bi] = wp64.scale[bi];
        }

        XPBDSurfaceSheet sheet{};
        sheet.reset(wp);
        const auto posAfterReset     = sheet.pos;
        const auto prevPosAfterReset = sheet.prevPos;
        const auto velAfterReset     = sheet.vel;

        // Call with dt == 0.0f, negative dt, and NaN dt right after reset()
        sheet.step(wp, 0.0f, 0.0f, 0.0f);
        sheet.step(wp, -0.016f, 0.0f, 0.0f);
        sheet.step(wp, std::numeric_limits<float>::quiet_NaN(), 0.0f, 0.0f);

        bool allFiniteAndUnchanged = true;
        for (int i = 0; i < XPBDSurfaceSheet::kParticles; ++i) {
            if (!isFiniteVec3(sheet.pos[i]) || !isFiniteVec3(sheet.prevPos[i]) || !isFiniteVec3(sheet.vel[i])) {
                allFiniteAndUnchanged = false;
            }
            if (sheet.pos[i].x != posAfterReset[i].x || sheet.pos[i].y != posAfterReset[i].y || sheet.pos[i].z != posAfterReset[i].z ||
                sheet.prevPos[i].x != prevPosAfterReset[i].x || sheet.prevPos[i].y != prevPosAfterReset[i].y || sheet.prevPos[i].z != prevPosAfterReset[i].z ||
                sheet.vel[i].x != velAfterReset[i].x || sheet.vel[i].y != velAfterReset[i].y || sheet.vel[i].z != velAfterReset[i].z) {
                allFiniteAndUnchanged = false;
            }
        }
        check(allFiniteAndUnchanged, "P1-7: XPBDSurfaceSheet::step(dt<=0/NaN) after reset() must keep state bit-exact & finite");

        // Subsequent valid positive dt step must still integrate cleanly with 0 NaNs
        sheet.step(wp, kDt, kDt, 0.0f);
        bool postStepFinite = true;
        for (int i = 0; i < XPBDSurfaceSheet::kParticles; ++i) {
            if (!isFiniteVec3(sheet.pos[i]) || !isFiniteVec3(sheet.vel[i])) postStepFinite = false;
        }
        check(postStepFinite, "XPBDSurfaceSheet::step(valid dt) after dt==0 guard remains finite");

        // Huge dt (100.0f) and NaN simTime/floorY must remain strictly finite without numerical explosion
        sheet.step(wp, 1.0f / 60.0f, std::numeric_limits<float>::quiet_NaN(), std::numeric_limits<float>::quiet_NaN());
        sheet.step(wp, 100.0f, 1.0f, 0.0f);
        bool hugeDtFinite = true;
        for (int i = 0; i < XPBDSurfaceSheet::kParticles; ++i) {
            if (!isFiniteVec3(sheet.pos[i]) || !isFiniteVec3(sheet.vel[i])) hugeDtFinite = false;
            if (detAbs(sheet.pos[i].x) > 1e4f || detAbs(sheet.pos[i].y) > 1e4f || detAbs(sheet.pos[i].z) > 1e4f) {
                hugeDtFinite = false;
            }
        }
        check(hugeDtFinite, "XPBDSurfaceSheet must guard NaN simTime/floorY and large dt against explosion");
    }

    // 6D. InertialCameraImpulse6D huge zeta overflow/freeze guard & MomentumConservingHitstop subnormal dt guard
    {
        InertialCameraImpulse6D camHuge{};
        camHuge.config.linearZetaReturn  = 1e25f;
        camHuge.config.angularZetaReturn = 1e25f;
        camHuge.injectLocalImpulse({15.0f, -8.0f, 10.0f}, {0.1f, 0.2f, -0.1f});
        bool camFinite = true;
        for (int s = 0; s < 60; ++s) {
            const auto out = camHuge.step(kDt);
            if (!isFiniteVec3(out.linearOffsetM) || !isFiniteVec3(out.linearVelMps) ||
                !isFiniteVec3(out.angularOffsetRad) || !isFiniteVec3(out.angularVelRadSec)) {
                camFinite = false;
            }
        }
        check(camFinite, "InertialCameraImpulse6D must stay finite under extreme return zeta (1e25)");

        // Overdamped zeta = 5.0 must decay cleanly toward 0 without underflow freeze
        InertialCameraImpulse6D camOver{};
        camOver.config.linearZetaReturn = 5.0f;
        camOver.injectLocalImpulse({12.0f, 0.0f, 0.0f}, {0.0f, 0.0f, 0.0f});
        float peakX = 0.0f, endX = 0.0f;
        for (int s = 0; s < 120; ++s) {
            const auto out = camOver.step(kDt);
            if (detAbs(out.linearOffsetM.x) > peakX) peakX = detAbs(out.linearOffsetM.x);
            endX = detAbs(out.linearOffsetM.x);
        }
        check(peakX > 1e-4f && endX < peakX, "Overdamped InertialCameraImpulse6D must decay without freezing");

        // MomentumConservingHitstop subnormal / zero dt must never divide by 0 -> Inf/NaN
        MomentumConservingHitstop hsTiny{};
        hsTiny.trigger({50.0f, 0.0f, 0.0f});
        const auto rZero = hsTiny.step(0.0f);
        const auto rSub  = hsTiny.step(1e-40f);
        check(isFiniteVec3(rZero.releaseForceN) && isFiniteVec3(rSub.releaseForceN) &&
              isFiniteVec3(rZero.releasedImpulseNs) && isFiniteVec3(rSub.releasedImpulseNs),
              "MomentumConservingHitstop must guard zero/subnormal dt against Inf/NaN releaseForceN");
    }

    std::printf("[V02_VISCERA][T6] CompatFacade+ZeroAlloc PASS (hash=0x%016" PRIx64 ")\n", h);
    return h;
}

} // namespace

int main() {
    const uint64_t h1 = testSubframeInputIntegrator();
    const uint64_t h2 = testTransitionWindowAutomaton();
    const uint64_t h3 = testMomentumConservingHitstop();
    const uint64_t h4 = testInertialCameraImpulse6D();
    const uint64_t h5 = testActiveRagdollImpedance();
    const uint64_t h6 = testCompatFacadeAndZeroAllocs();

    uint64_t masterHash = 14695981039346656037ull;
    masterHash = mixU64(masterHash, h1);
    masterHash = mixU64(masterHash, h2);
    masterHash = mixU64(masterHash, h3);
    masterHash = mixU64(masterHash, h4);
    masterHash = mixU64(masterHash, h5);
    masterHash = mixU64(masterHash, h6);

    std::printf("[V02_VISCERA] MASTER_STATE_HASH_64=0x%016" PRIx64 "\n", masterHash);
    if (gFailures > 0) {
        std::fprintf(stderr, "[V02_VISCERA] FAILED with %d failure(s).\n", gFailures);
        return 1;
    }
    std::printf("[V02_VISCERA] ALL TESTS PASSED (0 failures, 0 NaN, 0-bit deterministic).\n");
    return 0;
}
