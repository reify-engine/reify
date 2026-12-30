#pragma once
// ae/anim/viscera.hpp -- Reify v0.2 Genre-Neutral Kinesthetic & Viscera Dynamics Subsystem
//
// Five orthogonal, game-neutral, bit-exact deterministic C++23 dynamics primitives:
//   1. SubframeInputIntegrator      -- Q32 subframe timestamp pre-integration ((1 - theta) * dt)
//   2. TransitionWindowAutomaton    -- Pure phase u in [0,1] 64-bit channel mask + priority + InputHorizonBuffer
//                                      with zero-frame-latency cancel firing and C2 Inertializer sync
//   3. MomentumConservingHitstop    -- Asymmetric local time-scale curves alpha_A(s), alpha_B(s),
//                                      normal-projected damped oscillation, and exact momentum-conserving
//                                      release kernel integral(F_release dt) == J (< 1e-6 / machine precision)
//   4. InertialCameraImpulse6D      -- Physics-driven 6-DOF (J, r x J) nonlinear asymmetric spring-damper
//                                      (elastic outbound, critically/over-damped zeta >= 1.0 return, 0 overshoot)
//   5. ActiveRagdollImpedance       -- SO(3) PD-impedance torque tau = g * Kp * log_SO3(q_tgt * q^-1) - Kd * omega
//                                      sharing kinematics.hpp 3-axis asymmetric clampSwingTwist (0 NaN, 0 inversion)
//
// Strict invariants:
//   - ZERO libm transcendental calls (uses ae::core::det_math + ae::anim::det_exp_f32 only; lint_det_math clean)
//   - ZERO FMA reliance (-ffp-contract=off)
//   - ZERO runtime heap allocations in all 5 hot-path dynamics primitives
//   - ZERO game/genre-specific vocabulary
//   - 0-bit deterministic across Clang 18 (x86_64) == GCC 13 (x86_64)

#include "ae/anim/anim_math.hpp"
#include "ae/anim/inertialize.hpp"
#include "ae/anim/kinematics.hpp"
#include "ae/anim/motion.hpp"
#include "ae/anim/skeleton.hpp"

#include <algorithm>
#include <array>
#include <cstdint>
#include <limits>
#include <string>
#include <vector>

namespace ae::anim::viscera {

// =============================================================================
// Shared Deterministic Helpers (Zero libm)
// =============================================================================

inline constexpr uint64_t kChannelMaskNone = 0ull;
inline constexpr uint64_t kChannelMaskAll  = ~0ull;

// Strict IEEE-754 f32 largest value < 1.0f (0x3F7FFFFF)
inline constexpr float kMaxSubframeThetaF32 = 0.999999940395355224609375f;

// Canonical SO(3) shortest-path logarithm in radians (||r|| <= pi, zero libm, zero NaN).
[[nodiscard]] Vec3 so3Log(const Quat& q) noexcept;

// Canonical SO(3) exponential map from rotation vector in radians to unit quaternion (zero libm, zero NaN).
[[nodiscard]] Quat so3Exp(const Vec3& rotVecRad) noexcept;

// Deterministic 64-bit FNV-1a mixer for canonical IEEE-754 f32 (-0.0f normalized to +0.0f).
[[nodiscard]] uint64_t hashCanonicalF32(uint64_t h, float v) noexcept;
[[nodiscard]] uint64_t hashCanonicalVec3(uint64_t h, const Vec3& v) noexcept;
[[nodiscard]] uint64_t hashCanonicalQuat(uint64_t h, const Quat& q) noexcept;

// =============================================================================
// 1. SubframeInputIntegrator (Q32 Subframe Timestamp Pre-Integration)
// =============================================================================
// Given an input occurring at normalized fraction theta = subframe_frac_q32 / 2^32 in [0, 1)
// within a fixed tick dt (e.g. 1/60 s):
//   - Integrates pre-event kinematics over [0, theta * dt]
//   - Applies instantaneous velocity / angular-velocity change & transition onset at t = theta * dt
//   - Integrates post-event kinematics over exactly (1 - theta) * dt in closed form
// Reproduces 1000 Hz+ input responsiveness at 0-bit determinism inside a 60 Hz fixed-step loop.
struct SubframeKinematicState {
    Vec3  position{0.0f, 0.0f, 0.0f};
    Vec3  velocity{0.0f, 0.0f, 0.0f};
    Quat  orientation = Quat::identity();
    Vec3  angularVelocity{0.0f, 0.0f, 0.0f};
    float phaseElapsedSec = 0.0f; // Exact post-transition elapsed time inside newly triggered action
};

struct SubframeImpulseEvent {
    uint32_t subframe_frac_q32 = 0u;              // [0, 2^32) -> theta in [0, 1)
    Vec3     preLinearAccel{0.0f, 0.0f, 0.0f};    // Acceleration on [0, theta * dt]
    Vec3     postLinearAccel{0.0f, 0.0f, 0.0f};   // Acceleration on [theta * dt, dt]
    Vec3     instantDeltaVel{0.0f, 0.0f, 0.0f};   // Instantaneous linear velocity jump at theta * dt
    Vec3     preAngularAccel{0.0f, 0.0f, 0.0f};   // Angular acceleration on [0, theta * dt]
    Vec3     postAngularAccel{0.0f, 0.0f, 0.0f};  // Angular acceleration on [theta * dt, dt]
    Vec3     instantDeltaAngVel{0.0f, 0.0f, 0.0f};// Instantaneous angular velocity jump at theta * dt
    float    linearDrag = 0.0f;                   // Exponential linear damping rate >= 0 (1/s)
    float    angularDrag = 0.0f;                  // Exponential angular damping rate >= 0 (1/s)
    bool     resetPhaseClock = true;              // True => phaseElapsedSec = (1 - theta) * dt
};

struct SubframeStepResult {
    SubframeKinematicState state{};
    float                  theta = 0.0f;      // Normalized [0, 1)
    float                  preDtSec = 0.0f;   // theta * dt
    float                  postDtSec = 0.0f;  // (1 - theta) * dt
    bool                   valid = true;
    bool                   overflow = false;  // True when eventCount > kMaxSubframeEvents (never silently truncated!)
};

class SubframeInputIntegrator {
public:
    static constexpr uint32_t kMaxSubframeEvents = 256u;
    // Exact conversion from uint32_t Q32 fraction in [0, 2^32) to theta in [0, 1).
    [[nodiscard]] static float fracToTheta(uint32_t subframe_frac_q32) noexcept;

    // Exact conversion from sub-tick offset seconds in [0, dt) to Q32 fraction in [0, 2^32).
    [[nodiscard]] static uint32_t secondsToFracQ32(float offsetSec, float dt) noexcept;

    // Exact split of fixed tick dt into preDt = theta * dt and postDt = (1 - theta) * dt.
    static void splitTickDt(uint32_t subframe_frac_q32, float dt,
                            float& outPreDt, float& outPostDt) noexcept;

    // Closed-form constant-acceleration + optional exponential drag subinterval integration (zero libm).
    static void advanceSubinterval(SubframeKinematicState& state,
                                   const Vec3& linearAccel,
                                   const Vec3& angularAccel,
                                   float linearDrag,
                                   float angularDrag,
                                   float subDt) noexcept;

    // Integrate a single subframe input event inside a fixed tick [0, dt].
    [[nodiscard]] static SubframeStepResult integrateEvent(const SubframeKinematicState& initial,
                                                           const SubframeImpulseEvent& ev,
                                                           float dt) noexcept;

    // Integrate a list of subframe events (deterministically sorted over the FULL span by
    // (subframe_frac_q32, stable_index)) inside a single fixed tick [0, dt] with zero heap allocations.
    // Returns valid=false, overflow=true whenever eventCount > kMaxSubframeEvents (never truncates pre-sort!).
    [[nodiscard]] static SubframeStepResult integrateEventBatch(const SubframeKinematicState& initial,
                                                                const SubframeImpulseEvent* events,
                                                                uint32_t eventCount,
                                                                float dt) noexcept;
};

// =============================================================================
// 2. TransitionWindowAutomaton & InputHorizonBuffer (Phase u in [0, 1])
// =============================================================================
// Pure normalized-phase [0, 1] hierarchical interval automaton with 64-bit channel masks,
// numeric cancel priorities, finite-horizon buffered command queue, exact zero-frame /
// subframe cancel firing, and decoupled C2 Inertializer synchronization.
struct PhaseChannelInterval {
    float    uStart            = 0.0f;            // Inclusive start in [0, 1]
    float    uEnd              = 1.0f;            // Inclusive end in [0, 1]
    uint64_t channel_mask      = kChannelMaskNone;// Active channel bits emitted on [uStart, uEnd]
    uint64_t cancel_allow_mask = kChannelMaskNone;// Command channel bits permitted to interrupt on [uStart, uEnd]
    uint16_t cancel_priority   = 0u;              // Minimum command priority required to cancel in this interval
    uint16_t reserved          = 0u;
};

struct TransitionStateDesc {
    static constexpr uint32_t kMaxIntervals = 16u;

    uint16_t stateId             = 0u;
    int16_t  parentStateId       = -1;     // Hierarchical ancestor state (-1 = root)
    float    durationSec         = 1.0f;   // Strictly > 0 for timed phase progression
    bool     looping             = false;
    float    defaultBlendSec     = 0.12f;  // Default C2 inertialization duration
    uint16_t naturalNextStateId  = 0u;     // State entered upon non-looping completion (u == 1.0)
    uint16_t basePriority        = 0u;
    uint32_t intervalCount       = 0u;
    std::array<PhaseChannelInterval, kMaxIntervals> intervals{};

    [[nodiscard]] bool addInterval(const PhaseChannelInterval& iv) noexcept;
};

struct BufferedCommand {
    uint32_t commandId           = 0u;
    uint16_t targetStateId       = 0u;
    uint16_t cancel_priority     = 0u;
    uint64_t channel_mask        = kChannelMaskNone; // Must intersect interval's cancel_allow_mask
    float    blendDurationSec    = -1.0f;            // < 0 => inherit destination state's defaultBlendSec
    float    horizonRemainingSec = 0.15f;            // Finite input horizon TTL (> 0)
    uint32_t subframe_frac_q32   = 0u;               // Subframe arrival time within current tick (0 for prior ticks)
    uint64_t enqueueSeq          = 0ull;             // Monotonic FIFO tie-breaker (assigned by buffer)
    bool     arrivedThisTick     = true;
    bool     valid               = false;
};

class InputHorizonBuffer {
public:
    static constexpr uint32_t kCapacity = 16u;

    std::array<BufferedCommand, kCapacity> slots{};
    uint64_t nextSeq = 1ull;

    void clear() noexcept;

    // Enqueue a command into the finite-horizon buffer. If full, evicts lowest priority (oldest FIFO tie).
    [[nodiscard]] bool push(const BufferedCommand& cmd) noexcept;

    // Consume slot by index.
    void consume(uint32_t slotIndex) noexcept;

    // Advance TTL of remaining commands by tickDt and expire commands with horizon <= 0.
    // Newly arrived commands age by (1 - theta) * tickDt; older commands age by tickDt.
    void advanceTick(float tickDt) noexcept;

    [[nodiscard]] uint32_t activeCount() const noexcept;
};

struct TransitionStepResult {
    bool     transitioned             = false;
    bool     completedNaturally       = false;
    uint16_t fromStateId              = 0u;
    uint16_t toStateId                = 0u;
    uint32_t firedCommandId           = 0u;
    uint16_t firedCancelPriority      = 0u;
    uint32_t fireSubframeFracQ32      = 0u;   // Exact subframe Q32 when transition fired within [0, dt]
    float    fireOffsetSec            = 0.0f; // Exact offset in [0, dt]
    float    postTransitionElapsedSec = 0.0f; // Exact (dt - fireOffsetSec) carried into destination state
    float    blendDurationSec         = 0.0f; // C2 inertialization duration
    float    phaseU                   = 0.0f; // Resulting normalized phase u in [0, 1]
    uint64_t activeChannelMask        = kChannelMaskNone;
};

class TransitionWindowAutomaton {
public:
    static constexpr uint32_t kMaxStates = 64u;

    std::array<TransitionStateDesc, kMaxStates> states{};
    std::array<bool, kMaxStates>                stateDefined{};
    InputHorizonBuffer                          inputBuffer{};

    uint16_t currentStateId  = 0u;
    float    stateElapsedSec = 0.0f;
    bool     initialized     = false;

    void reset() noexcept;

    // Register or overwrite a state node (stateId < kMaxStates). Rejects invalid duration or parent cycles.
    [[nodiscard]] bool registerState(const TransitionStateDesc& desc) noexcept;

    // Enter a state directly (e.g., initialization).
    [[nodiscard]] bool enterState(uint16_t stateId, float initialElapsedSec = 0.0f) noexcept;

    // Enqueue a buffered command into the automaton's InputHorizonBuffer.
    [[nodiscard]] bool bufferCommand(const BufferedCommand& cmd) noexcept;

    // Current normalized phase u in [0, 1].
    [[nodiscard]] float currentPhaseU() const noexcept;

    // Active 64-bit channel mask at normalized phase u (aggregates hierarchical parent chain).
    [[nodiscard]] uint64_t queryChannelMask(uint16_t stateId, float u) const noexcept;
    [[nodiscard]] uint64_t currentChannelMask() const noexcept;

    // Advance the automaton by fixed tick dt. Fires buffered commands at the EXACT earliest
    // continuous subframe instant inside [0, dt] where channel_mask & cancel_allow_mask != 0
    // and cmd.cancel_priority >= interval.cancel_priority (0-frame latency).
    [[nodiscard]] TransitionStepResult step(float dt) noexcept;

    // Decoupled C2 Quintic Hermite Inertializer synchronization helpers (zero coupling to state graph).
    static void syncInertializer(const TransitionStepResult& res,
                                 Inertializer& inert,
                                 const Pose& srcPrev, const Pose& srcCurr,
                                 const Pose& dstCurr, const Pose& dstNext,
                                 float dt, bool clampVelocity = false) noexcept;

    static void syncInertializer64(const TransitionStepResult& res,
                                   ae::motion::Inertializer64& inert,
                                   const ae::motion::Pose64& srcPrev, const ae::motion::Pose64& srcCurr,
                                   const ae::motion::Pose64& dstCurr, const ae::motion::Pose64& dstNext,
                                   float dt, bool clampVelocity = false) noexcept;

private:
    // Collect active intervals for stateId + ancestor chain (bounded depth <= 8, zero heap alloc).
    uint32_t gatherHierarchyIntervals(uint16_t stateId,
                                      PhaseChannelInterval* outIntervals,
                                      uint32_t maxOut) const noexcept;
};

// =============================================================================
// 3. MomentumConservingHitstop (Asymmetric Time Dilation + Exact Momentum Kernel)
// =============================================================================
// Applies asymmetric local time-scale curves alpha_A(s), alpha_B(s) in [alpha_min, 1.0]
// and normal-projected damped vibration Delta_x(s) to recipient B, while withholding and
// releasing total impulse J via a smooth release kernel satisfying:
//   sum_k (F_release_k * dt_k) == J_total  to exact machine precision (< 1e-6).
// Even overlapping secondary impacts preserve 100% of withheld + newly injected momentum.
struct HitstopConfig {
    float durationASec        = 0.040f; // Impactor A dilation horizon (s)
    float durationBSec        = 0.065f; // Recipient B dilation & momentum release horizon (s)
    float minTimeScaleA       = 0.08f;  // Minimum local time scale alpha_A in [0.001, 1.0]
    float minTimeScaleB       = 0.03f;  // Minimum local time scale alpha_B in [0.001, 1.0]
    float holdFracA           = 0.60f;  // Plateau fraction before C2 ramp back to 1.0
    float holdFracB           = 0.65f;
    float releaseHoldFrac     = 0.60f;  // Fraction of durationB during which impulse is predominantly withheld
    float preReleaseFraction  = 0.0f;   // Optional linear leak fraction [0, 1) during freeze plateau
    float vibFreqHz           = 42.0f;  // Recipient high-frequency oscillation frequency (Hz)
    float vibDampingRatio     = 0.22f;  // Exponential decay damping ratio >= 0
    float vibMetersPerNs      = 0.00035f;// Oscillation amplitude scaling per N*s
    float maxVibAmplitudeM    = 0.025f; // Physical amplitude clamp (m)
};

struct HitstopStepOutput {
    float alphaA                = 1.0f; // Local time scale for A in [minTimeScaleA, 1.0]
    float alphaB                = 1.0f; // Local time scale for B in [minTimeScaleB, 1.0]
    float localDtA              = 0.0f; // dt * alphaA
    float localDtB              = 0.0f; // dt * alphaB
    Vec3  recipientVibOffsetM   {0.0f, 0.0f, 0.0f}; // Damped normal-projected displacement Delta_x(s)
    Vec3  releasedImpulseNs     {0.0f, 0.0f, 0.0f}; // Impulse slice Delta_J_k transferred to B (-Delta_J_k to A)
    Vec3  releaseForceN         {0.0f, 0.0f, 0.0f}; // Equivalent average release force F_release = Delta_J_k / dt
    Vec3  remainingImpulseNs    {0.0f, 0.0f, 0.0f}; // Unreleased impulse still stored in the coupling
    bool  active                = false;
    bool  justFinished          = false;
};

class MomentumConservingHitstop {
public:
    HitstopConfig config{};

    bool   active           = false;
    float  elapsedSec       = 0.0f;
    Vec3   contactNormal    {0.0f, 0.0f, 1.0f};
    double totalImpulseX    = 0.0; // Double-precision accumulator guarantees exact residual compensation
    double totalImpulseY    = 0.0;
    double totalImpulseZ    = 0.0;
    double releasedImpulseX = 0.0;
    double releasedImpulseY = 0.0;
    double releasedImpulseZ = 0.0;
    float  vibAmplitudeM    = 0.0f;

    void reset() noexcept;

    // Trigger (or stack onto an active coupling without losing any unreleased momentum).
    // If contactNormalOverride has zero length, normal defaults to normalize(impulseNs).
    void trigger(const Vec3& impulseNs,
                 const Vec3& contactNormalOverride = {0.0f, 0.0f, 0.0f},
                 const HitstopConfig* cfgOverride = nullptr) noexcept;

    // Evaluate smooth release CDF C(s) in [0, 1] with C(0)=0, C(1)=1.
    [[nodiscard]] float evaluateReleaseCdf(float s) const noexcept;

    // Evaluate asymmetric local time scale alpha(s) in [minScale, 1.0].
    [[nodiscard]] static float evaluateTimeScaleCurve(float s, float minScale, float holdFrac) noexcept;

    // Step coupling by fixed or variable world dt (> 0).
    [[nodiscard]] HitstopStepOutput step(float dt) noexcept;

    // Query currently withheld (unreleased) impulse vector.
    [[nodiscard]] Vec3 withheldImpulse() const noexcept;
};

// =============================================================================
// 4. InertialCameraImpulse6D (Nonlinear Critical-Damped 6-DOF Camera Dynamics)
// =============================================================================
// Purely physics-driven 6-DOF spring-damper driven by linear impulse J and angular
// moment-arm impulse L = r x J (zero random noise):
//   - Outbound phase (q * v > 0): crisp elastic response (zeta_out in [0, 1))
//   - Exact analytical turning-point split into Return phase (q * v <= 0)
//   - Return phase: closed-form critically-damped or overdamped (zeta_ret >= 1.0) -> EXACT 0.0 overshoot
struct CameraImpulse6DConfig {
    float linearMassKg         = 10.0f;  // Virtual linear inertia M_c (> 0)
    float angularInertiaKgM2   = 3.5f;   // Virtual rotational inertia I_c (> 0)
    float linearOmegaOut       = 26.0f;  // Outbound elastic natural frequency (rad/s)
    float linearZetaOut        = 0.35f;  // Outbound elastic damping ratio in [0, 0.99]
    float linearOmegaReturn    = 18.0f;  // Return natural frequency (rad/s)
    float linearZetaReturn     = 1.0f;   // Return damping ratio >= 1.0 (critically/over-damped, 0 overshoot)
    float angularOmegaOut      = 28.0f;
    float angularZetaOut       = 0.35f;
    float angularOmegaReturn   = 20.0f;
    float angularZetaReturn    = 1.0f;   // >= 1.0 => 0 overshoot
    float maxLinearOffsetM     = 0.35f;
    float maxAngularOffsetRad  = 0.28f;
};

struct CameraImpulse6DOutput {
    Vec3           linearOffsetM{0.0f, 0.0f, 0.0f};
    Vec3           linearVelMps{0.0f, 0.0f, 0.0f};
    Vec3           angularOffsetRad{0.0f, 0.0f, 0.0f};
    Vec3           angularVelRadSec{0.0f, 0.0f, 0.0f};
    Quat           rotationOffset = Quat::identity();
    RigidTransform localDelta{};
};

class InertialCameraImpulse6D {
public:
    CameraImpulse6DConfig config{};

    Vec3 linearPos{0.0f, 0.0f, 0.0f};
    Vec3 linearVel{0.0f, 0.0f, 0.0f};
    Vec3 angularPos{0.0f, 0.0f, 0.0f};
    Vec3 angularVel{0.0f, 0.0f, 0.0f};

    void reset() noexcept;

    // Inject physical impulse J (N*s) and moment arm r (m) expressed in camera local frame.
    // Drives linear velocity by J / M_c and angular velocity by (r x J) / I_c.
    void injectLocalImpulse(const Vec3& impulseLocalNs, const Vec3& momentArmLocalM) noexcept;

    // Inject world-space impulse J (N*s) and world-space moment arm r (m) transformed into camera frame.
    void injectWorldImpulse(const Vec3& impulseWorldNs,
                            const Vec3& momentArmWorldM,
                            const Quat& cameraWorldRot) noexcept;

    // Step exact closed-form asymmetric nonlinear 6-DOF spring-damper by dt (zero libm, 0 overshoot on return).
    [[nodiscard]] CameraImpulse6DOutput step(float dt) noexcept;

    [[nodiscard]] CameraImpulse6DOutput currentOutput() const noexcept;

private:
    static void stepAxisAsymmetric(float& q, float& v,
                                   float omegaOut, float zetaOut,
                                   float omegaRet, float zetaRet,
                                   float maxAbsQ, float dt) noexcept;
};

// =============================================================================
// 5. ActiveRagdollImpedance (SO(3) PD-Impedance Control + SwingTwistLimit)
// =============================================================================
// Computes exact SO(3) impedance torque:
//   tau_j = g_j * K_{p,j} * log_SO3(q_j^target * q_j^{-1}) - K_{d,j} * omega_j
// with muscle tone g_j in [0, 1] and directly shares kinematics.hpp 3-axis asymmetric
// clampSwingTwist so even 1000 N*s extreme impacts produce 0 NaNs and 0 joint inversions.
struct JointImpedanceParams {
    float           kpNmPerRad        = 160.0f; // Proportional stiffness K_p (>= 0)
    float           kdNmsPerRad       = 18.0f;  // Derivative damping K_d (>= 0)
    float           inertiaKgM2       = 0.25f;  // Effective joint rotational inertia (> 0)
    float           maxTorqueNm       = 1200.0f;// Actuator torque saturation (<= 0 => unlimited)
    float           limitRestitution  = 0.0f;   // Limit bounce restitution in [0, 1]
    SwingTwistLimit limit{
        {0.0f, 1.0f, 0.0f}, {1.0f, 0.0f, 0.0f},
        -kPi, kPi, kPi, kPi, kPi, kPi, false
    };
};

struct JointImpedanceState {
    Quat  orientation     = Quat::identity();
    Vec3  angularVelocity {0.0f, 0.0f, 0.0f};
    float muscleTone01    = 1.0f; // g_j in [0, 1]: 1.0 = taut tracking, 0.0 = limp passive ragdoll
    Vec3  pendingAngImpulseNms{0.0f, 0.0f, 0.0f};
};

struct JointTorqueSample {
    Vec3  torqueNm{0.0f, 0.0f, 0.0f};
    Vec3  errorRotVecRad{0.0f, 0.0f, 0.0f};
    float angularErrorRad = 0.0f;
    bool  finite          = true;
};

struct JointStepResult {
    Quat  orientation        = Quat::identity();
    Vec3  angularVelocity    {0.0f, 0.0f, 0.0f};
    Vec3  pdTorqueNm         {0.0f, 0.0f, 0.0f};
    float limitExcessBeforeRad = 0.0f;
    float limitExcessAfterRad  = 0.0f;
    bool  wasClamped         = false;
    bool  finite             = true;
};

class ActiveRagdollImpedance {
public:
    static constexpr uint32_t kMaxJoints = ae::motion::kMaxBones;

    uint32_t jointCount = 0u;
    std::array<JointImpedanceParams, kMaxJoints> params{};
    std::array<JointImpedanceState, kMaxJoints>  states{};

    void reset(uint32_t numJoints = 0u) noexcept;
    void initFromPose(const ae::motion::Pose64& bindPose) noexcept;

    [[nodiscard]] bool configureJoint(uint32_t jointIdx, const JointImpedanceParams& p) noexcept;
    void setMuscleTone(uint32_t jointIdx, float tone01) noexcept;
    void setAllMuscleTone(float tone01) noexcept;

    // Pure stateless SO(3) PD-impedance torque evaluation:
    //   tau = g * Kp * log_SO3(qTarget * qCurrent^-1) - Kd * omegaCurrent
    [[nodiscard]] static JointTorqueSample computeJointTorque(
        const JointImpedanceParams& p,
        const Quat& qTarget,
        const Quat& qCurrent,
        const Vec3& omegaCurrent,
        float muscleTone01) noexcept;

    // Step a single joint with unconditionally stable implicit PD integration and exact
    // clampSwingTwist hard-stop projection (zero NaN, zero inversion even at >= 1000 N*s impulse).
    [[nodiscard]] static JointStepResult stepSingleJoint(
        const JointImpedanceParams& p,
        JointImpedanceState& state,
        const Quat& qTarget,
        const Vec3& externalTorqueNm,
        float dt) noexcept;

    // Queue an external angular impulse (N*m*s) directly on jointIdx in local space.
    void injectLocalAngularImpulse(uint32_t jointIdx, const Vec3& angImpulseNms) noexcept;

    // Project a world-space contact impulse J (N*s) at contactPointWorld onto hitBoneIdx
    // and its ancestor chain via cross(r, J) transformed into each joint's local frame.
    void applyWorldContactImpulse(const ae::motion::RigTopology64& rig,
                                  const ae::motion::WorldPose64& worldPose,
                                  int16_t hitBoneIdx,
                                  const Vec3& contactPointWorld,
                                  const Vec3& impulseWorldNs,
                                  float ancestorDecay = 0.65f) noexcept;

    // Advance all active joints toward targetLocalPose by dt, writing clamped orientations
    // into outLocalPose. Returns number of non-finite occurrences (invariant: always 0).
    [[nodiscard]] uint32_t stepPose(const ae::motion::Pose64& targetLocalPose,
                                    float dt,
                                    ae::motion::Pose64& outLocalPose,
                                    float* outMaxLimitExcessRad = nullptr) noexcept;
};

// =============================================================================
// 6. Genre-Neutral Sampled Clip, Feature Matcher & XPBD Surface Sheet
//    (Canonical base primitives unified beneath combat_feel.hpp compatibility)
// =============================================================================
struct KineticClipBase {
    std::string          name;
    int                  fps     = 60;
    bool                 looping = false;
    std::vector<Pose>    frames;
    std::vector<Vec3>    rootPos;
    std::vector<float>   rootYaw;
    std::vector<uint8_t> footLockL;
    std::vector<uint8_t> footLockR;

    [[nodiscard]] bool isValid() const noexcept {
        return fps > 0 && !frames.empty() &&
               rootPos.size() == frames.size() &&
               rootYaw.size() == frames.size() &&
               footLockL.size() == frames.size() &&
               footLockR.size() == frames.size();
    }

    [[nodiscard]] float duration() const noexcept {
        if (fps <= 0 || frames.size() <= 1u) return 0.0f;
        return static_cast<float>(frames.size() - 1u) / static_cast<float>(fps);
    }

    [[nodiscard]] bool trySample(float timeSec, Pose& outPose, Vec3& outRootDelta, float& outYawDelta,
                                 bool& outLockL, bool& outLockR, float dt) const noexcept;

    void sample(float timeSec, Pose& outPose, Vec3& outRootDelta, float& outYawDelta,
                bool& outLockL, bool& outLockR, float dt) const noexcept {
        (void)trySample(timeSec, outPose, outRootDelta, outYawDelta, outLockL, outLockR, dt);
    }
};

struct FeatureVector18 {
    static constexpr int kDim = 18;
    std::array<float, kDim> f{};
};

class PoseFeatureMatcher {
public:
    struct Entry {
        int             clipIndex  = 0;
        int             frameIndex = 0;
        FeatureVector18 feat{};
    };
    struct MatchResult {
        int   clipIndex  = 0;
        int   frameIndex = 0;
        float bestCost   = 0.0f;
    };

    std::vector<Entry>                        db;
    std::array<float, FeatureVector18::kDim>  mean{};
    std::array<float, FeatureVector18::kDim>  invStd{};
    std::array<float, FeatureVector18::kDim>  weights{};

    PoseFeatureMatcher() noexcept {
        weights = {2.2f, 2.2f, 2.5f, 2.5f, 2.0f, 2.0f, 1.5f, 1.5f, 1.2f,
                   1.4f, 1.4f, 1.4f, 1.4f, 1.4f, 1.4f, 1.6f, 1.2f, 1.6f};
    }

    void buildFromClips(const Skeleton26& skel, const std::vector<const KineticClipBase*>& clips);
    [[nodiscard]] MatchResult query(const FeatureVector18& raw, int curClip, int curFrame,
                                    float hyst = 0.35f) const noexcept;
};

struct CollisionCapsule {
    Vec3  a{};
    Vec3  b{};
    float radius = 0.1f;
};

class XPBDSurfaceSheet {
public:
    static constexpr int kCols      = 5;
    static constexpr int kRows      = 7;
    static constexpr int kParticles = kCols * kRows;

    struct Constraint {
        int   i = 0;
        int   j = 0;
        float restLen = 0.1f;
        float compliance = 0.0f;
    };

    std::array<Vec3, kParticles>  pos{};
    std::array<Vec3, kParticles>  prevPos{};
    std::array<Vec3, kParticles>  vel{};
    std::array<float, kParticles> invMass{};
    std::vector<Constraint>       constraints;
    int                           lastPenetrationCount = 0;
    float                         maxStretchErrMm      = 0.0f;

    XPBDSurfaceSheet();

    [[nodiscard]] static Vec3 computePinWorld(const WorldPose& wp, int col) noexcept;
    void reset(const WorldPose& wp) noexcept;
    static void buildCapsules(const WorldPose& wp, std::array<CollisionCapsule, 10>& caps) noexcept;
    void step(const WorldPose& wp, float dt, float simTime, float floorY) noexcept;
};

} // namespace ae::anim::viscera

namespace ae {
namespace viscera = anim::viscera;
} // namespace ae
