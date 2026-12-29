#pragma once
// ae/anim/kinematics.hpp -- Reify v0.1.4 Pure Mathematical Kinematics Subsystem
//
// Five orthogonal, game-neutral, bit-exact deterministic C++23 kinematic primitives:
//   1. Root-Motion Trajectory, Contact-Phase Intervals & Proportional Limb Retargeting
//      (RootMotionSample, ContactPhaseInterval, MotionClip, RetargetProfile, Retargeter, retargetPose)
//   2. 3-Axis Asymmetric Swing-Twist Joint Limits
//      (SwingTwistLimit, SwingTwistDecomposition, SwingTwistClampResult, decomposeSwingTwist, clampSwingTwist)
//   3. 6-DOF End-Effector Locked Minimum-Twist Analytical 2-Bone Swivel Solver
//      (TwoBoneIk6DofInput, TwoBoneIk6DofResult, solveTwoBoneIk6Dof)
//   4. Generalized Multi-Effector Phase-Synchronized Kinematic Socket Primitive
//      (RigidTransform, SocketTrack, EffectorSocketDesc, PhaseSocketBinding, evaluatePhaseSocket)
//   5. Read-Only Kinematic Continuity & Alignment Telemetry
//      (PoseSequenceFrame, KinematicDiagnosticsConfig, KinematicDiagnostics, measurePoseSequence)
//
// Strict invariants:
//   - ZERO libm transcendental calls (uses ae::core::det_math / ae::anim::det* only)
//   - ZERO runtime heap allocations in hot-path solvers (SwingTwistLimit, solveTwoBoneIk6Dof,
//     evaluatePhaseSocket, Retargeter::retargetPose, measurePoseSequence)
//   - ZERO game/domain-specific vocabulary; ZERO pass/fail gate thresholds
//   - 0-bit deterministic across Clang 18 (x86_64), GCC 13 (x86_64), and AppleClang (ARM64)

#include "ae/anim/anim_math.hpp"
#include "ae/anim/motion.hpp"

#include <array>
#include <cstdint>
#include <vector>

namespace ae::anim {

// =============================================================================
// Shared Deterministic Geometry Helpers
// =============================================================================

// Exact geodesic angular distance between two unit quaternions in [0, pi] radians (zero libm).
[[nodiscard]] float quatAngularDistanceRad(const Quat& a, const Quat& b) noexcept;

// Shortest signed angle difference wrap(b - a) in (-pi, pi] radians.
[[nodiscard]] float wrapAngleRad(float angleRad) noexcept;

// C1 cubic Hermite smoothstep 3t^2 - 2t^3 on [0, 1].
[[nodiscard]] float cubicHermite01(float t) noexcept;

// C2 minimum-jerk polynomial 10t^3 - 15t^4 + 6t^5 on [0, 1].
[[nodiscard]] float minimumJerk01(float t) noexcept;

// Rigid SE(3) transform (position + unit rotation, zero scale distortion).
struct RigidTransform {
    Vec3 position{0.0f, 0.0f, 0.0f};
    Quat rotation = Quat::identity();

    [[nodiscard]] static RigidTransform identity() noexcept {
        return {{0.0f, 0.0f, 0.0f}, Quat::identity()};
    }
    [[nodiscard]] Vec3 transformPoint(const Vec3& p) const noexcept {
        return position + rotation.rotate(p);
    }
    [[nodiscard]] Vec3 transformDir(const Vec3& d) const noexcept {
        return rotation.rotate(d);
    }
    [[nodiscard]] RigidTransform compose(const RigidTransform& local) const noexcept {
        return {
            position + rotation.rotate(local.position),
            Quat::normalize(rotation * local.rotation)
        };
    }
    [[nodiscard]] RigidTransform inverse() const noexcept {
        const Quat invR = Quat::normalize(rotation).conjugate();
        return {invR.rotate(-position), invR};
    }
};

// =============================================================================
// 1. 3-Axis Asymmetric Swing-Twist Joint Limits
// =============================================================================
// Decomposes a local joint rotation q = q_swing * q_twist around an orthonormal
// local frame (T, U, V):
//   - T = normalize(twistAxis): primary bone axis; twist angle phi in [twistMinRad, twistMaxRad]
//   - U = orthonormalized swingAxisY: asymmetric half-axis limits swingYNegRad (-U) and swingYPosRad (+U)
//   - V = T x U: asymmetric half-axis limits swingZNegRad (-V) and swingZPosRad (+V)
//
// In each quadrant of the (s_u, s_v) swing tangent plane, the allowed region is the
// convex quarter-ellipse (s_u / a)^2 + (s_v / b)^2 <= 1, where:
//   a = (s_u >= 0) ? swingYPosRad : abs(swingYNegRad)
//   b = (s_v >= 0) ? swingZPosRad : abs(swingZNegRad)
// Zero-width semi-axes degenerate cleanly to exact asymmetric 1-DOF hinges (e.g. [0, 2.5 rad])
// or pure-twist joints. Singularity-free at 180 deg swing.
struct SwingTwistLimit {
    Vec3  twistAxis{0.0f, 1.0f, 0.0f};
    Vec3  swingAxisY{1.0f, 0.0f, 0.0f};
    float twistMinRad  = -kPi;
    float twistMaxRad  =  kPi;
    float swingYNegRad =  kPi; // Non-negative max angle toward -swingAxisY in [0, pi]
    float swingYPosRad =  kPi; // Non-negative max angle toward +swingAxisY in [0, pi]
    float swingZNegRad =  kPi; // Non-negative max angle toward -swingAxisZ in [0, pi]
    float swingZPosRad =  kPi; // Non-negative max angle toward +swingAxisZ in [0, pi]
    bool  enabled      = true;
};

struct SwingTwistDecomposition {
    Quat  swing         = Quat::identity();
    Quat  twist         = Quat::identity();
    float twistAngleRad = 0.0f; // Signed twist angle in [-pi, pi]
    float swingAngleRad = 0.0f; // Swing magnitude in [0, pi]
    float swingYRad     = 0.0f; // Tangent component along orthonormalized swingAxisY
    float swingZRad     = 0.0f; // Tangent component along swingAxisZ = twistAxis x swingAxisY
    bool  atAntipodal   = false;
};

struct SwingTwistClampResult {
    Quat  clampedQuat          = Quat::identity();
    float excessAngleRad       = 0.0f; // 0.0f when inside limits; exact SO(3) clamped angular delta otherwise
    float twistAngleRad        = 0.0f;
    float clampedTwistAngleRad = 0.0f;
    float swingAngleRad        = 0.0f;
    float clampedSwingAngleRad = 0.0f;
    bool  wasClamped           = false;
};

// Singularity-free decomposition q = swing * twist around orthonormalized (twistAxis, swingAxisY).
[[nodiscard]] SwingTwistDecomposition decomposeSwingTwist(
    const Quat& q,
    const Vec3& twistAxis,
    const Vec3& swingAxisY = {1.0f, 0.0f, 0.0f}) noexcept;

// Clamp quaternion q against a 3-axis asymmetric SwingTwistLimit (zero libm, idempotent, zero NaN).
[[nodiscard]] SwingTwistClampResult clampSwingTwist(
    const Quat& q,
    const SwingTwistLimit& limit) noexcept;

// =============================================================================
// 2. 6-DOF End-Effector Locked Minimum-Twist Analytical 2-Bone Swivel Solver
// =============================================================================
struct TwoBoneIk6DofInput {
    // Parent world transform of root joint A (identity when A is in world space)
    Vec3 parentWorldPos{0.0f, 0.0f, 0.0f};
    Quat parentWorldRot = Quat::identity();

    // Bind local offsets A (in parent), B (in A), C (in B) defining exact bone lengths L1, L2
    Vec3 rootBindLocalPos{0.0f, 0.0f, 0.0f};
    Vec3 midBindLocalPos{0.0f, -0.31f, 0.0f};
    Vec3 tipBindLocalPos{0.0f, -0.28f, 0.0f};

    // Reference local rotations for minimum-twist continuity (default identity)
    Quat rootBindLocalRot = Quat::identity();
    Quat midBindLocalRot  = Quat::identity();
    Quat tipBindLocalRot  = Quat::identity();

    // Target 6-DOF world-space transform for tip joint C
    Vec3 targetWorldPos{0.0f, 0.0f, 0.0f};
    Quat targetWorldRot     = Quat::identity();
    bool lockTipOrientation = true;

    // Swivel / pole-plane control
    Vec3  poleRefWorld{0.0f, 0.0f, 1.0f}; // Desired mid-joint bend direction reference in world space
    float swivelAngleRad          = 0.0f; // Explicit swivel rotation around (targetPos - A_pos)
    bool  optimizeSwivelForLimits = true; // Deterministic swivel refinement when limits are active

    // Smooth axial twist distribution factor [0..1] along lower segment B -> C
    // (fraction absorbed by lower segment / lowerTwistShareLocalRot vs tip joint C)
    float lowerTwistShare = 0.5f;

    // Optional per-joint 3-axis asymmetric swing-twist limits (disabled by default)
    SwingTwistLimit rootLimit{ {0.0f, 1.0f, 0.0f}, {1.0f, 0.0f, 0.0f}, -kPi, kPi, kPi, kPi, kPi, kPi, false };
    SwingTwistLimit midLimit{  {0.0f, 1.0f, 0.0f}, {1.0f, 0.0f, 0.0f}, -kPi, kPi, kPi, kPi, kPi, kPi, false };
    SwingTwistLimit tipLimit{  {0.0f, 1.0f, 0.0f}, {1.0f, 0.0f, 0.0f}, -kPi, kPi, kPi, kPi, kPi, kPi, false };
};

struct TwoBoneIk6DofResult {
    Quat rootLocalRot            = Quat::identity();
    Quat midLocalRot             = Quat::identity();
    Quat tipLocalRot             = Quat::identity();
    Quat lowerTwistShareLocalRot = Quat::identity();

    Vec3 rootWorldPos{};
    Quat rootWorldRot = Quat::identity();
    Vec3 midWorldPos{};
    Quat midWorldRot  = Quat::identity();
    Vec3 tipWorldPos{};
    Quat tipWorldRot  = Quat::identity();

    float solvedSwivelAngleRad = 0.0f;
    float positionErrorM       = 0.0f;
    float orientationErrorRad  = 0.0f;
    float rootLimitExcessRad   = 0.0f;
    float midLimitExcessRad    = 0.0f;
    float tipLimitExcessRad    = 0.0f;
    bool  targetReachable      = true;
    bool  degenerateInput      = false;
};

// Pure analytical 2-bone 6-DOF solver (zero heap allocations, zero libm, zero NaN).
[[nodiscard]] TwoBoneIk6DofResult solveTwoBoneIk6Dof(const TwoBoneIk6DofInput& in) noexcept;

// RigTopology64 / Pose64 convenience overload writing solved local rotations and updating chain FK.
[[nodiscard]] TwoBoneIk6DofResult solveTwoBoneIk6Dof(
    const ae::motion::RigTopology64& rig,
    ae::motion::Pose64& localPose,
    ae::motion::WorldPose64& worldPose,
    int16_t rootBone,
    int16_t midBone,
    int16_t tipBone,
    const RigidTransform& targetWorld,
    const Vec3& poleRefWorld,
    float swivelAngleRad = 0.0f,
    const SwingTwistLimit* rootLimit = nullptr,
    const SwingTwistLimit* midLimit  = nullptr,
    const SwingTwistLimit* tipLimit  = nullptr,
    bool lockTipOrientation = true,
    float lowerTwistShare   = 0.5f,
    bool optimizeSwivelForLimits = true) noexcept;

// =============================================================================
// 3. Root-Motion Trajectory, Contact-Phase Intervals & Proportional Retargeting
// =============================================================================
struct RootMotionSample {
    float timeSec = 0.0f;
    Vec3  position{0.0f, 0.0f, 0.0f};
    float yawRad = 0.0f;
};

struct ContactPhaseInterval {
    int32_t effectorBone = -1;
    float   tStartSec    = 0.0f; // Full locked contact start (weight == 1.0 on [tStartSec, tEndSec])
    float   tEndSec      = 0.0f; // Full locked contact end
    float   blendInSec   = 0.03f; // Smooth C1 ramp-in on [tStartSec - blendInSec, tStartSec]
    float   blendOutSec  = 0.03f; // Smooth C1 ramp-out on [tEndSec, tEndSec + blendOutSec]
    Vec3    localAnchorOffset{0.0f, 0.0f, 0.0f}; // Contact anchor offset in effector bone local space
};

// Evaluate C1 contact weight in [0, 1] for a ContactPhaseInterval at timeSec.
[[nodiscard]] float evaluateContactWeight(const ContactPhaseInterval& iv, float timeSec) noexcept;

struct MotionClipKeyframe {
    float              timeSec = 0.0f;
    ae::motion::Pose64 pose{};
};

struct MotionClipSample {
    float              timeSec = 0.0f;
    RootMotionSample   root{};
    ae::motion::Pose64 pose{};
};

struct MotionClip {
    float    durationSec = 0.0f;
    uint32_t boneCount   = 0u;
    bool     looping     = false;

    std::vector<RootMotionSample>     rootTrack;
    std::vector<ContactPhaseInterval> contactIntervals;
    std::vector<MotionClipKeyframe>   keyframes;

    [[nodiscard]] bool valid() const noexcept;
    [[nodiscard]] RootMotionSample sampleRoot(float timeSec) const noexcept;
    [[nodiscard]] RootMotionSample sampleRootDelta(float t0Sec, float t1Sec) const noexcept;
    void samplePose(float timeSec, ae::motion::Pose64& outPose) const noexcept;
    void sample(float timeSec, MotionClipSample& outSample) const noexcept;

    // Maximum active contact weight across all intervals for effectorBone at timeSec.
    [[nodiscard]] float contactWeight(int32_t effectorBone, float timeSec,
                                      Vec3* outAnchorOffset = nullptr,
                                      int32_t* outIntervalIndex = nullptr) const noexcept;
};

struct RetargetLimbSpec {
    int16_t upperBone = -1;
    int16_t midBone   = -1;
    int16_t endBone   = -1;
    Vec3    poleHintLocal{0.0f, 0.0f, 1.0f};
    bool    isSupportLimb = true;
    SwingTwistLimit rootLimit{ {0.0f, 1.0f, 0.0f}, {1.0f, 0.0f, 0.0f}, -kPi, kPi, kPi, kPi, kPi, kPi, false };
    SwingTwistLimit midLimit{  {0.0f, 1.0f, 0.0f}, {1.0f, 0.0f, 0.0f}, -kPi, kPi, kPi, kPi, kPi, kPi, false };
    SwingTwistLimit tipLimit{  {0.0f, 1.0f, 0.0f}, {1.0f, 0.0f, 0.0f}, -kPi, kPi, kPi, kPi, kPi, kPi, false };
};

struct RetargetProfile {
    static constexpr uint32_t kMaxRetargetLimbs = 8u;

    uint32_t boneCount = 0u;
    std::array<int16_t, ae::motion::kMaxBones> sourceToTargetBone{};

    float rootTranslationScaleXZ = 1.0f;
    float rootTranslationScaleY  = 1.0f;
    float pelvisHeightScale      = 1.0f;
    float maxBoneStretchRatio    = 0.0f; // 0.0f => strict zero bone-length stretch

    uint32_t limbCount = 0u;
    std::array<RetargetLimbSpec, kMaxRetargetLimbs> limbs{};
    std::array<float, kMaxRetargetLimbs>            limbScaleRatio{};

    RetargetProfile() noexcept {
        for (uint32_t i = 0u; i < ae::motion::kMaxBones; ++i) {
            sourceToTargetBone[i] = static_cast<int16_t>(i);
        }
        limbScaleRatio.fill(1.0f);
    }

    // Build deterministic proportional retarget profile from source/target rigs and limb chains.
    [[nodiscard]] static RetargetProfile buildFromRigs(
        const ae::motion::RigTopology64& sourceRig,
        const ae::motion::RigTopology64& targetRig,
        const RetargetLimbSpec* limbSpecs,
        uint32_t limbSpecCount,
        float maxBoneStretchRatio = 0.0f) noexcept;
};

struct RetargetLimbLockState {
    bool    locked         = false;
    int32_t lockedInterval = -1;
    Vec3    pinWorldAnchor{0.0f, 0.0f, 0.0f};
    Quat    pinWorldRot    = Quat::identity();
    Vec3    anchorOffset{0.0f, 0.0f, 0.0f};
};

struct RetargetResult {
    Vec3     scaledRootPos{0.0f, 0.0f, 0.0f};
    float    scaledRootYawRad    = 0.0f;
    float    pelvisDropM         = 0.0f;
    float    maxContactSlipMm    = 0.0f;
    float    maxBoneStretchRatio = 0.0f;
    uint8_t  lockedLimbMask      = 0u;
    bool     valid               = false;
};

class Retargeter {
public:
    std::array<RetargetLimbLockState, RetargetProfile::kMaxRetargetLimbs> limbLocks{};
    bool lockContactOrientation = true;

    void reset() noexcept {
        for (auto& st : limbLocks) st = RetargetLimbLockState{};
    }

    // Retarget clip at timeSec from sourceRig onto targetRig with contact-phase end-effector locking.
    // Performs ZERO heap allocations.
    [[nodiscard]] RetargetResult retargetPose(
        const ae::motion::RigTopology64& sourceRig,
        const ae::motion::RigTopology64& targetRig,
        const RetargetProfile& profile,
        const MotionClip& clip,
        float timeSec,
        ae::motion::Pose64& outTargetLocal,
        ae::motion::WorldPose64& outTargetWorld) noexcept;
};

// Free-function wrapper for stateless or stateful pose retargeting.
[[nodiscard]] RetargetResult retargetPose(
    const ae::motion::RigTopology64& sourceRig,
    const ae::motion::RigTopology64& targetRig,
    const RetargetProfile& profile,
    const MotionClip& clip,
    float timeSec,
    Retargeter& state,
    ae::motion::Pose64& outTargetLocal,
    ae::motion::WorldPose64& outTargetWorld) noexcept;

// =============================================================================
// 4. Generalized Multi-Effector Phase-Synchronized Kinematic Socket Primitive
// =============================================================================
enum class PhaseCurveKind : uint8_t {
    CubicHermite = 0u, // C1 cubic Hermite with Catmull-Rom or explicit tangents
    MinimumJerk  = 1u, // C2 minimum-jerk polynomial 10u^3 - 15u^4 + 6u^5
};

struct SocketTrackKeyframe {
    float          u = 0.0f; // Normalized phase in [0, 1]
    RigidTransform transform{};
    Vec3           posTangent{0.0f, 0.0f, 0.0f}; // Optional dp/du for CubicHermite
    bool           hasExplicitTangent = false;
};

struct SocketTrack {
    static constexpr uint32_t kMaxTrackKeys = 16u;

    uint32_t       keyCount  = 0u;
    PhaseCurveKind curveKind = PhaseCurveKind::CubicHermite;
    std::array<SocketTrackKeyframe, kMaxTrackKeys> keys{};

    // Optional analytic rotational arc around a local pivot and axis (zero chordal sag)
    bool           useAnalyticArc   = false;
    Vec3           arcPivot{0.0f, 0.0f, 0.0f};
    Vec3           arcAxis{0.0f, 1.0f, 0.0f};
    float          arcStartAngleRad = 0.0f;
    float          arcEndAngleRad   = 0.0f;
    RigidTransform arcOffsetLocal{};

    [[nodiscard]] bool addKeyframe(const SocketTrackKeyframe& kf) noexcept;
    [[nodiscard]] RigidTransform evaluate(float u) const noexcept;
};

struct EffectorSocketDesc {
    int32_t        effectorBone    = -1;
    float          u0              = 0.0f;  // Active window start in [0, 1]
    float          u1              = 1.0f;  // Active window end in [0, 1]
    float          blendInU        = 0.10f; // C1 ramp-in window width before u0
    float          blendOutU       = 0.10f; // C1 ramp-out window width after u1
    bool           coupledToDriven = true;  // true => track in driven body local frame; false => binding frame
    PhaseCurveKind blendCurve      = PhaseCurveKind::CubicHermite;
    SocketTrack    track{};
};

struct PhaseSocketBinding {
    static constexpr uint32_t kMaxEffectors = 8u;

    RigidTransform bindingWorldFrame{}; // World-space reference anchor frame
    RigidTransform standAnchor{};       // Synchronized actor root reference transform in binding frame
    SocketTrack    rootTrack{};         // Optional actor root refinement relative to standAnchor over u in [0, 1]
    SocketTrack    drivenTrack{};       // Coupled secondary articulated rigid-body trajectory drivenLocalTransform(u)

    uint32_t effectorCount = 0u;
    std::array<EffectorSocketDesc, kMaxEffectors> effectors{};

    [[nodiscard]] bool addEffector(const EffectorSocketDesc& desc) noexcept;
    [[nodiscard]] RigidTransform drivenLocalTransform(float u) const noexcept;
};

struct EffectorSocketEval {
    int32_t        effectorBone = -1;
    RigidTransform targetWorld{};
    float          blendWeight  = 0.0f; // C1 continuous weight in [0, 1] (1.0 across [u0, u1])
    float          localPhase   = 0.0f; // Normalized phase within [u0, u1]
    bool           active       = false;
};

struct PhaseSocketEvalResult {
    float          phase = 0.0f;
    RigidTransform actorRootWorld{};
    RigidTransform drivenLocal{};
    RigidTransform drivenWorld{};
    uint32_t       effectorCount = 0u;
    std::array<EffectorSocketEval, PhaseSocketBinding::kMaxEffectors> effectors{};
};

// Evaluate synchronized actor root, driven transform, and 1..N 6-DOF effector sockets at phase u in [0, 1].
[[nodiscard]] PhaseSocketEvalResult evaluatePhaseSocket(
    const PhaseSocketBinding& binding,
    float u) noexcept;

// =============================================================================
// 5. Read-Only Kinematic Continuity & Alignment Telemetry (ZERO Gate Thresholds)
// =============================================================================
using SupportHeightFn = float (*)(void* user, float x, float z) noexcept;

struct SocketTargetSample {
    int32_t effectorBone = -1;
    Vec3    targetWorldPos{0.0f, 0.0f, 0.0f};
    bool    active = false;
};

struct PoseSequenceFrame {
    uint64_t                tick = 0ull;
    ae::motion::Pose64      localPose{};
    ae::motion::WorldPose64 worldPose{};
    uint32_t                socketCount = 0u;
    std::array<SocketTargetSample, PhaseSocketBinding::kMaxEffectors> sockets{};
};

struct KinematicDiagnosticsConfig {
    const SwingTwistLimit* jointLimits          = nullptr;
    uint32_t               jointLimitCount      = 0u;
    const int32_t*         supportBones         = nullptr;
    uint32_t               supportBoneCount     = 0u;
    SupportHeightFn        supportHeightFn      = nullptr;
    void*                  supportUser          = nullptr;
    float                  supportPlaneY        = 0.0f;
    float                  supportClearanceM    = 0.0f;
    bool                   checkSupportPlane    = false;
    bool                   checkWorldRotations  = true;
};

struct KinematicDiagnostics {
    uint32_t frameCount          = 0u;
    uint32_t activeSocketSamples = 0u;
    uint32_t jointLimitSamples   = 0u;

    // Canonical read-only telemetry fields (never pass/fail thresholds)
    float max_socket_gap_mm             = 0.0f;
    float max_joint_limit_excess_rad    = 0.0f;
    float max_support_penetration_mm    = 0.0f;
    float max_frame_snap_m_per_tick     = 0.0f;
    float max_angular_snap_rad_per_tick = 0.0f;

    // Supplementary first-order per-tick motion bounds
    float max_linear_step_m_per_tick    = 0.0f;
    float max_angular_step_rad_per_tick = 0.0f;

    // Worst-sample provenance
    uint32_t worstSocketGapFrame  = 0u;
    int32_t  worstSocketGapBone   = -1;
    uint32_t worstJointLimitFrame = 0u;
    int32_t  worstJointLimitBone  = -1;
    uint32_t worstSupportPenFrame = 0u;
    int32_t  worstSupportPenBone  = -1;
    uint32_t worstLinearSnapFrame = 0u;
    int32_t  worstLinearSnapBone  = -1;
    uint32_t worstAngularSnapFrame = 0u;
    int32_t  worstAngularSnapBone  = -1;
    uint32_t nonFiniteCount       = 0u;
};

// Pure read-only measurement accumulator over a sequence of poses & active socket targets.
// Performs ZERO heap allocations and imposes ZERO pass/fail verdict thresholds.
[[nodiscard]] KinematicDiagnostics measurePoseSequence(
    const PoseSequenceFrame* frames,
    uint32_t frameCount,
    const KinematicDiagnosticsConfig& config = {}) noexcept;

// Canonical 0-bit deterministic SHA-256 serialization helpers.
void hashKinematicDiagnosticsSha256(DetSha256& sha, const KinematicDiagnostics& diag) noexcept;

} // namespace ae::anim
