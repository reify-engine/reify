#pragma once
// ae::motion — Genre-Neutral 64-Bone Physics & Kinematic Motion Kernel (C20)
//
// Core capabilities:
//   1. Dynamic up-to-64-bone RigTopology64 / Pose64 / WorldPose64 / Inertializer64 (0 runtime heap allocs)
//   2. Multi-layer physical terrain support interface IContactQuery (bridge upper/lower layer separation)
//   3. Closed-form analytical CriticalSpring<float / Vec3 / Quat> (det_exp_f32, tangent-space quat, 0 gimbal lock)
//   4. BalanceCoMController (centripetal banking atan2(a_lat, g), support weight shift, landing compression)
//   5. ContactGaitGenerator + MultiLinkIK (2-Bone analytical + 3+-link 4-iter constrained FABRIK, <=0.01mm skate)
//   6. TrajectoryTaskSolver (0-byte keyframe anticipation -> minimum-jerk active arc -> spring follow-through)
//   7. ImpulseReactionKernel (360-deg ancestor cross-product torque + 42Hz hitstop vibration + inertial chains)
//
// Strict invariants:
//   - ZERO libm transcendental calls (ae::core::det_math + IEEE-754 det_exp_f32 only)
//   - ZERO runtime heap allocations in step/solve/finalize hot paths
//   - ZERO game/fantasy-specific vocabulary
//   - 0-bit deterministic across 1T == 8T and x86_64 (Clang 18 / GCC 13) == ARM64

#include "ae/anim/anim_math.hpp"
#include "ae/anim/skeleton.hpp"

#include <array>
#include <cstdint>

namespace ae::motion {

using Vec3     = ae::anim::Vec3;
using Quat     = ae::anim::Quat;
using BoneTRS  = ae::anim::BoneTRS;
using DualQuat = ae::anim::DualQuat;
using Mat34    = ae::anim::Mat34;

inline constexpr uint32_t kMaxBones           = 64u;
inline constexpr uint32_t kMaxLimbs           = 8u;
inline constexpr uint32_t kMaxLimbChainBones  = 6u;
inline constexpr uint32_t kMaxTaskBones       = 6u;
inline constexpr uint32_t kMaxHelperDrivers   = 16u;
inline constexpr uint32_t kMaxSecondaryChains = 4u;
inline constexpr uint32_t kMaxSecondaryBones  = 8u;
inline constexpr float    kGravityMps2        = 9.81f;

// =============================================================================
// 1. Dynamic 64-Bone Rig & Zero-Allocation Pose Containers
// =============================================================================
struct Pose64 {
    uint32_t count = 0u;
    std::array<BoneTRS, kMaxBones> local{};
};

struct WorldPose64 {
    uint32_t count = 0u;
    bool     hasNonUnitScale = false;
    std::array<Vec3, kMaxBones>     pos{};
    std::array<Quat, kMaxBones>     rot{};
    std::array<float, kMaxBones>    scale{};
    std::array<DualQuat, kMaxBones> skinDQ{};

    WorldPose64() noexcept {
        scale.fill(1.0f);
    }
};

struct RigTopology64 {
    uint32_t count = 0u;
    int16_t  rootBone   = 0;
    int16_t  pelvisBone = 1;
    int16_t  spineBone  = 2;
    int16_t  chestBone  = 4;
    int16_t  headBone   = 6;

    std::array<int16_t, kMaxBones>  parent{};
    std::array<uint8_t, kMaxBones>  evalOrder{};         // Topological order supporting non-topological parents
    std::array<Vec3, kMaxBones>     bindLocalPos{};
    std::array<Vec3, kMaxBones>     bindWorldPos{};
    std::array<Vec3, kMaxBones>     invBindPos{};
    std::array<float, kMaxBones>    minJointAngleRad{};  // Per-bone minimum angular limit (rad)
    std::array<float, kMaxBones>    maxJointAngleRad{};  // Per-bone maximum angular limit (rad)
    std::array<float, kMaxBones>    inertiaWeight{};     // Torque distribution weight (w_k / I_k factor)
    std::array<uint8_t, kMaxBones>  isHelper{};
    bool                            hasEvalOrder        = false;
    bool                            isIdentityEvalOrder = true;
    bool                            hasMinJointLimits   = false;
    bool                            hasStandardInvBind  = true;

    uint32_t helperCount = 0u;
    std::array<ae::anim::HelperDriverRule, kMaxHelperDrivers> helperDrivers{};

    RigTopology64() noexcept {
        parent.fill(-1);
        for (uint32_t i = 0u; i < kMaxBones; ++i) evalOrder[i] = static_cast<uint8_t>(i);
        minJointAngleRad.fill(0.0f);
        maxJointAngleRad.fill(1.65f);
        inertiaWeight.fill(1.0f);
        isHelper.fill(0u);
    }

    [[nodiscard]] bool valid() const noexcept { return count > 0u && count <= kMaxBones; }

    [[nodiscard]] bool tryFinalizeHierarchy(int* outFirstErrorBone = nullptr) noexcept;
    void finalizeHierarchy() noexcept;
    void makeBindPose(Pose64& out) const noexcept;
    void driveHelpers(Pose64& localPose) const noexcept;
    void computeFK(const Pose64& localPose, WorldPose64& out,
                   bool autoDriveHelpers = true, bool computeSkinning = true) const noexcept;

    // Checked & legacy conversion from dynamic ae::anim::SkeletonRig (1..64 bones) (A017, A018)
    [[nodiscard]] static bool tryFromSkeletonRig(const ae::anim::SkeletonRig& rig,
                                                 RigTopology64& out,
                                                 int* outFirstErrorBone = nullptr) noexcept;
    static RigTopology64 fromSkeletonRig(const ae::anim::SkeletonRig& rig) noexcept;

    // 3 Genre-Neutral Archetype Factories (32-bone biped, 40-bone quadruped, 48-bone reverse-joint mech)
    static RigTopology64 biped32(float heightScale = 1.0f) noexcept;
    static RigTopology64 quadruped40(float heightScale = 1.0f) noexcept;
    static RigTopology64 reverseJointMech48(float heightScale = 1.0f) noexcept;
};

// =============================================================================
// 2. Generalized 64-Bone C2 Quintic Hermite Inertializer (Zero Heap Alloc)
// =============================================================================
struct QuinticHermite3 {
    Vec3  x0{0.0f, 0.0f, 0.0f};
    Vec3  v0{0.0f, 0.0f, 0.0f};
    float T = 0.14f;

    void init(const Vec3& posOff, const Vec3& velOff, float blendDuration, bool clampVelocity = false) noexcept;
    [[nodiscard]] Vec3 eval(float t) const noexcept;
};

class Inertializer64 {
public:
    bool     active      = false;
    uint32_t boneCount   = 0u;
    float    elapsed     = 0.0f;
    float    maxDuration = 0.14f;
    std::array<QuinticHermite3, kMaxBones> posOff{};
    std::array<QuinticHermite3, kMaxBones> rotOff{};

    void reset() noexcept { active = false; elapsed = 0.0f; }

    void trigger(const Pose64& srcPrev, const Pose64& srcCurr,
                 const Pose64& dstCurr, const Pose64& dstNext,
                 float dt, float blendDuration, bool clampVelocity = false) noexcept;

    void apply(Pose64& dstPose, float dt) noexcept;
};

// =============================================================================
// 3. Multi-Layer Physical Contact Query Interface (Zero-Bloat Decoupled)
// =============================================================================
struct SurfaceContact {
    Vec3     point{0.0f, 0.0f, 0.0f};
    Vec3     normal{0.0f, 1.0f, 0.0f};
    float    distance   = 0.0f;
    uint32_t bodyId     = 0u;
    uint16_t materialId = 0u;
    bool     hit        = false;
};

class IContactQuery {
public:
    virtual ~IContactQuery() = default;

    // Query all walkable vertical support surfaces at (x, z) inside [yBottom, yTop], sorted hit.point.y DESC.
    // Must perform ZERO heap allocations.
    virtual uint32_t queryVerticalSupports(float x, float z, float yTop, float yBottom,
                                           SurfaceContact* outHits, uint32_t maxHits) const noexcept = 0;

    // Streaming normal-filtered support selection closest to refY within [refY - maxDrop, refY + maxStepUp] (A022, A023).
    [[nodiscard]] virtual SurfaceContact selectSupportNearFiltered(float x, float z, float refY,
                                                                   float maxStepUp = 0.65f,
                                                                   float maxDrop = 1.25f,
                                                                   float minNormalY = 0.45f,
                                                                   bool* outOverflowed = nullptr) const noexcept;

    // Select the walkable support surface (normal.y >= minNormalY) closest to refY within [refY - maxDrop, refY + maxStepUp].
    [[nodiscard]] SurfaceContact selectSupportNear(float x, float z, float refY,
                                                   float maxStepUp = 0.65f,
                                                   float maxDrop = 1.25f,
                                                   float minNormalY = 0.45f) const noexcept;
};

// Zero-overhead function-pointer adapter for C-style or custom physics bindings
class FunctionContactQuery final : public IContactQuery {
public:
    using QueryFn = uint32_t (*)(void* user, float x, float z, float yTop, float yBottom,
                                 SurfaceContact* outHits, uint32_t maxHits) noexcept;

    FunctionContactQuery(QueryFn fn = nullptr, void* user = nullptr) noexcept
        : fn_(fn), user_(user) {}

    uint32_t queryVerticalSupports(float x, float z, float yTop, float yBottom,
                                   SurfaceContact* outHits, uint32_t maxHits) const noexcept override {
        if (!fn_ || !outHits || maxHits == 0u) return 0u;
        return fn_(user_, x, z, yTop, yBottom, outHits, maxHits);
    }

private:
    QueryFn fn_   = nullptr;
    void*   user_ = nullptr;
};

// =============================================================================
// 4. Primitive 1: Closed-Form Analytical Critically-Damped Spring
//    Uses det_exp_f32 (unconditionally stable for any dt > 0, zero gimbal lock)
// =============================================================================
template <typename T>
struct CriticalSpring;

template <>
struct CriticalSpring<float> {
    float x = 0.0f;
    float v = 0.0f;

    void reset(float val = 0.0f, float vel = 0.0f) noexcept { x = val; v = vel; }

    float step(float target, float omega, float dt) noexcept {
        if (dt <= 0.0f) return x;
        if (x == target && v == 0.0f) return x;
        const float w  = (omega > 1e-4f) ? omega : 1e-4f;
        const float e  = ae::anim::det_exp_f32(-w * dt);
        const float j0 = x - target;
        const float j1 = v + w * j0;
        x = target + (j0 + j1 * dt) * e;
        v = (v - w * j1 * dt) * e;
        if (!ae::anim::isFiniteF32(x) || !ae::anim::isFiniteF32(v)) {
            x = target;
            v = 0.0f;
        }
        return x;
    }
};

template <>
struct CriticalSpring<Vec3> {
    Vec3 x{0.0f, 0.0f, 0.0f};
    Vec3 v{0.0f, 0.0f, 0.0f};

    void reset(const Vec3& val = {}, const Vec3& vel = {}) noexcept { x = val; v = vel; }

    Vec3 step(const Vec3& target, float omega, float dt) noexcept {
        if (dt <= 0.0f) return x;
        if (x.x == target.x && x.y == target.y && x.z == target.z &&
            v.x == 0.0f && v.y == 0.0f && v.z == 0.0f) return x;
        const float w  = (omega > 1e-4f) ? omega : 1e-4f;
        const float e  = ae::anim::det_exp_f32(-w * dt);
        const Vec3  j0 = x - target;
        const Vec3  j1 = v + j0 * w;
        x = target + (j0 + j1 * dt) * e;
        v = (v - j1 * (w * dt)) * e;
        if (!ae::anim::isFiniteVec3(x) || !ae::anim::isFiniteVec3(v)) {
            x = target;
            v = {};
        }
        return x;
    }
};

template <>
struct CriticalSpring<Quat> {
    Quat q = Quat::identity();
    Vec3 wVel{0.0f, 0.0f, 0.0f}; // Tangent-space angular velocity (rad/s)

    void reset(const Quat& rot = Quat::identity(), const Vec3& angVel = {}) noexcept {
        q = Quat::normalize(rot);
        wVel = angVel;
    }

    Quat step(const Quat& targetIn, float omega, float dt, float maxAngleRad = 3.10f) noexcept {
        const Quat target = Quat::normalize(targetIn);
        if (dt <= 0.0f) return q;
        const float w  = (omega > 1e-4f) ? omega : 1e-4f;
        const float e  = ae::anim::det_exp_f32(-w * dt);
        Quat qErr = Quat::normalize(q * target.conjugate());
        if (qErr.w < 0.0f) qErr = -qErr;
        const Vec3 r0 = ae::anim::quatLog(qErr);
        const Vec3 j1 = wVel + r0 * w;
        Vec3 rNext = (r0 + j1 * dt) * e;
        wVel = (wVel - j1 * (w * dt)) * e;
        if (maxAngleRad <= 1e-7f) {
            q = target;
            wVel = {};
            return q;
        }
        const float lim = ae::anim::clampf(maxAngleRad, 1e-5f, 3.12f);
        rNext = ae::anim::clampVecLen(rNext, lim);
        wVel  = ae::anim::clampVecLen(wVel, 40.0f);
        q = Quat::normalize(ae::anim::quatExp(rNext) * target);
        if (!ae::anim::isFiniteQuat(q) || !ae::anim::isFiniteVec3(wVel)) {
            q = target;
            wVel = {};
        }
        return q;
    }
};

// =============================================================================
// 5. Primitive 2: BalanceCoMController (Banking, Weight Shift, Landing Compression)
// =============================================================================
struct BalanceCoMOutput {
    float bankAngleRad      = 0.0f; // Lateral banking lean angle (clamped +-24 deg)
    float pitchAngleRad     = 0.0f; // Fore-aft acceleration lean (clamped +-18 deg)
    Vec3  pelvisShiftLocal  {};     // XZ support weight shift + Y vertical compression
    float verticalVelMps    = 0.0f; // Current pelvis vertical spring velocity
    float targetBankRad     = 0.0f; // Theoretical atan2(a_lat, g) before spring smoothing
};

class BalanceCoMController {
public:
    // Note: acceleration-based banking atan2(a, g) is mass-independent; physical mass lives in ImpulseReactionKernel / MotionKernel::setMassKg() (A030).
    float massKg          = 80.0f;
    float rigScaleM       = 1.0f; // Pelvis travel bounds scale with rig height (pelvisY / 0.96m) (A031)
    float maxBankDeg      = 24.0f;
    float maxPitchDeg     = 18.0f;
    float bankOmega       = 18.0f;
    float shiftOmega      = 14.0f;
    float verticalOmega   = 15.0f;
    float weightShiftGain = 0.35f;

    CriticalSpring<float> bankSpring{};
    CriticalSpring<float> pitchSpring{};
    CriticalSpring<float> vertSpring{};
    CriticalSpring<Vec3>  shiftSpring{};

    Vec3  prevLocalVel{};
    bool  initialized = false;

    void reset() noexcept;

    // Update CoM dynamics from world velocity, yaw rate, support centroid in local frame, and vertical impact deltaVy
    BalanceCoMOutput update(const Vec3& worldVel, const Quat& rootRot, float yawRateRadSec,
                            const Vec3& supportCentroidLocal, float groundImpactDeltaVy,
                            float dt) noexcept;
};

// =============================================================================
// 6. Primitive 3: ContactGaitGenerator + MultiLinkIK (2-Bone + 4-Iter FABRIK)
// =============================================================================
struct LimbChainConfig {
    uint32_t boneCount = 3u; // 3 => 2-link analytical IK; 4..6 => 4-iter constrained FABRIK
    std::array<int16_t, kMaxLimbChainBones> bones{};
    int16_t  toeBone           = -1;
    Vec3     restFootOffset    {};            // Foot rest XZ relative to root in local frame
    Vec3     poleHintLocal     {0.0f, 0.0f, 1.0f}; // Primary knee/elbow bend hint in root local frame
    float    phaseOffset       = 0.0f;        // [0, 1) gait phase offset
    float    stanceDuty        = 0.58f;       // Fraction of gait cycle planted
    float    stepHeight        = 0.22f;       // Swing clearance height above terrain
    float    footGroundOffset  = 0.08f;       // Sole-to-ankle offset above ground
    float    maxConeAngleRad   = 1.45f;       // Per-joint cone limit for FABRIK
    bool     reverseJoint      = false;       // Reverse-joint digitigrade limb bend profile
};

struct LimbGaitState {
    bool  initialized     = false;
    bool  inStance        = true;
    bool  locked          = false;
    Vec3  pinWorld        {};
    Vec3  pinNormal       {0.0f, 1.0f, 0.0f};
    Vec3  liftOffWorld    {};
    Vec3  landTargetWorld {};
    Vec3  landNormal      {0.0f, 1.0f, 0.0f};
    Vec3  currentTarget   {};
    Vec3  solvedEndWorld  {};
    float ikErrorMm       = 0.0f;
    float swingProgress   = 0.0f;
    float totalReach      = 0.85f;
    std::array<float, kMaxLimbChainBones> segLen{};
    std::array<Vec3,  kMaxLimbChainBones> segBindDir{};
};

// Solve 2-Bone analytical IK on dynamic 64-bone rig
float solveTwoBoneIK64(const RigTopology64& rig, Pose64& localPose, WorldPose64& wp,
                       int16_t bUpper, int16_t bLower, int16_t bEnd,
                       const Vec3& targetEndWorld, const Vec3& poleHintWorld,
                       const Vec3& groundNormal, float ankleRollRad = 0.0f) noexcept;

// Solve 3+-Link deterministic 4-iteration constrained FABRIK with exact stance closure
float solveConstrainedFABRIK64(const RigTopology64& rig, Pose64& localPose, WorldPose64& wp,
                               const LimbChainConfig& cfg,
                               const Vec3& targetEndWorld, const Vec3& poleHintWorld,
                               const Vec3& groundNormal, bool exactEndLock,
                               float ankleRollRad = 0.0f) noexcept;

// =============================================================================
// 7. Primitive 4: TrajectoryTaskSolver (Zero-Keyframe Action/Strike Arc)
// =============================================================================
struct TrajectoryTaskDesc {
    uint32_t boneCount = 4u; // Chain from torso/shoulder down to end-effector (3..6 bones)
    std::array<int16_t, kMaxTaskBones> bones{};
    int16_t  twistBone0       = -1; // Optional spine bone for counter-twist anticipation
    int16_t  twistBone1       = -1; // Optional chest bone for counter-twist anticipation
    Vec3     arcLocal[3]      {};   // [0]=start, [1]=apex, [2]=finish in root local space
    Vec3     poleHintLocal    {0.0f, -0.35f, -0.85f};
    float    massRatio        = 0.20f; // Tool/payload mass ratio [0..1]
    float    windupSec        = 0.26f;
    float    activeSec        = 0.14f;
    float    recoverySec      = 0.34f;
    float    springOmega      = 15.0f;
};

enum class TrajectoryPhase : uint8_t {
    Idle         = 0u,
    Anticipation = 1u,
    Active       = 2u,
    FollowThrough = 3u
};

class TrajectoryTaskSolver {
public:
    bool               active      = false;
    TrajectoryPhase    phase       = TrajectoryPhase::Idle;
    float              elapsed     = 0.0f;
    TrajectoryTaskDesc desc        {};
    Vec3               prevEndLocal{};
    Vec3               endVelLocal {};
    Vec3               neutralEndLocal{};
    Vec3               currentEndWorld{};
    CriticalSpring<Vec3> followSpring{};
    bool               followInitialized = false;

    void reset() noexcept { active = false; phase = TrajectoryPhase::Idle; elapsed = 0.0f; followInitialized = false; }
    void launch(const TrajectoryTaskDesc& taskDesc, const Vec3& neutralEndLocalPos) noexcept;
    void stepAndApply(const RigTopology64& rig, Pose64& localPose, WorldPose64& wp,
                      const Vec3& rootPos, const Quat& rootRot, float dt) noexcept;
};

// =============================================================================
// 8. Primitive 5: ImpulseReactionKernel (360-deg Torque + 42Hz Hitstop) & Secondary Chains
// =============================================================================
inline constexpr int16_t kAutoHitBone = -1;

struct ContactImpulse {
    Vec3    contactPointWorld{};
    Vec3    impulseWorld     {}; // N*s vector (direction = push direction)
    int16_t hitBoneIdx       = kAutoHitBone;
    float   hitstopSec       = 0.06f;
};

struct SecondaryChainConfig {
    uint32_t boneCount   = 0u;
    std::array<int16_t, kMaxSecondaryBones> bones{};
    float    omega       = 14.0f;
    float    lagScale    = 0.35f;
    float    gravityBias = 0.15f;
    float    maxAngleRad = 0.95f;
};

class ImpulseReactionKernel {
public:
    float    actorMassKg       = 80.0f;
    float    springOmega       = 16.0f;
    float    hitstopRemaining  = 0.0f;
    float    hitstopElapsed    = 0.0f;
    float    hitstopDuration   = 0.06f;
    float    hitstopAmplitude  = 0.0f;
    Vec3     hitstopAxisWorld  {0.0f, 0.0f, 1.0f};
    Vec3     lastVibOffsetWorld{};
    Vec3     lastRootTorqueWorld{};

    uint64_t activeBoneMask    = 0ull; // Bitmask of bones with non-zero spring excitation
    std::array<CriticalSpring<Quat>, kMaxBones> boneSprings{};

    // Generalized inertial secondary chains (tails, antennas, stabilizers)
    uint32_t secondaryCount = 0u;
    std::array<SecondaryChainConfig, kMaxSecondaryChains> secondaryConfigs{};
    std::array<std::array<CriticalSpring<Quat>, kMaxSecondaryBones>, kMaxSecondaryChains> secondarySprings{};
    Vec3 prevRootVel{};

    void reset() noexcept;
    [[nodiscard]] bool tryAddSecondaryChain(const SecondaryChainConfig& cfg,
                                            const RigTopology64* rig = nullptr) noexcept;
    void addSecondaryChain(const SecondaryChainConfig& cfg) noexcept;

    [[nodiscard]] bool tryInjectImpulse(const RigTopology64& rig, const WorldPose64& currentWorldPose,
                                        const ContactImpulse& imp) noexcept;
    void injectImpulse(const RigTopology64& rig, const WorldPose64& currentWorldPose,
                       const ContactImpulse& imp) noexcept;

    // Step springs and hitstop vibration. Returns true if hitstop is actively freezing action clock.
    bool stepAndApply(const RigTopology64& rig, Pose64& localPose, const Vec3& rootVel,
                      const Quat& rootRot, float dt) noexcept;
};

// =============================================================================
// 9. Unified MotionKernel (Zero Runtime Heap Allocations)
// =============================================================================
struct LocomotionInput {
    Vec3  rootPos         {};
    Vec3  rootVel         {};
    Vec3  commandedVel    {};
    float rootYawRad      = 0.0f;
    float yawRateRadSec   = 0.0f;
    float groundImpactVy  = 0.0f;
    bool  enableGait      = true;
};

struct MotionStepTelemetry {
    float maxStanceFootErrMm   = 0.0f;
    float bankAngleDeg         = 0.0f;
    float theoreticalBankDeg   = 0.0f;
    float pelvisVertVelMps     = 0.0f;
    float resolvedFloorY       = 0.0f;
    bool  grounded             = true;
    bool  hitstopActive        = false;
    TrajectoryPhase taskPhase  = TrajectoryPhase::Idle;
    uint8_t plantedLimbMask    = 0u;
    uint8_t supportedLimbMask  = 0u;
};

class MotionKernel {
public:
    RigTopology64         rig{};
    const IContactQuery*  contactQuery = nullptr;
    BalanceCoMController  balance{};
    TrajectoryTaskSolver  taskSolver{};
    ImpulseReactionKernel impulseKernel{};
    Inertializer64        inertializer{};

    uint32_t limbCount = 0u;
    std::array<LimbChainConfig, kMaxLimbs> limbConfigs{};
    std::array<LimbGaitState, kMaxLimbs>   limbStates{};

    Pose64      currLocalPose{};
    Pose64      prevLocalPose{};
    WorldPose64 lastWorldPose{};

    float gaitPhase         = 0.0f;
    float currentFloorY     = 0.0f;
    float smoothedPelvisDrop = 0.0f;
    bool  floorInitialized  = false;
    bool  isQuadrupedPitch  = false;
    float maxStepUpM        = 0.65f;
    float maxDropM          = 1.25f;
    bool  allowSyntheticGroundPlane = false;

    [[nodiscard]] bool tryInit(const RigTopology64& topology, float massKg = 80.0f,
                               const IContactQuery* query = nullptr) noexcept;
    void init(const RigTopology64& topology, float massKg = 80.0f,
              const IContactQuery* query = nullptr) noexcept;
    [[nodiscard]] bool  setMassKg(float massKg) noexcept;
    [[nodiscard]] float massKg() const noexcept { return impulseKernel.actorMassKg; }
    void setContactQuery(const IContactQuery* query) noexcept { contactQuery = query; }

    bool addLimb(const LimbChainConfig& cfg) noexcept;
    void addDefaultLimbsForBiped32() noexcept;
    void addDefaultLimbsForQuadruped40() noexcept;
    void addDefaultLimbsForReverseJointMech48() noexcept;

    [[nodiscard]] bool tryLaunchTask(const TrajectoryTaskDesc& desc) noexcept;
    void launchTask(const TrajectoryTaskDesc& desc) noexcept;
    [[nodiscard]] bool tryAddSecondaryChain(const SecondaryChainConfig& cfg) noexcept;
    [[nodiscard]] bool tryInjectImpulse(const ContactImpulse& imp) noexcept;
    void injectImpulse(const ContactImpulse& imp) noexcept;

    // Trigger C2 inertialized transition from current pose to next evaluated pose
    void beginInertialTransition(const Pose64& dstCurr, const Pose64& dstNext,
                                 float dt, float blendDuration = 0.14f) noexcept;

    MotionStepTelemetry stepLocomotion(const LocomotionInput& in, float dt) noexcept;

    void finalizePose(WorldPose64& outWorldPose) const noexcept;

    // Canonical 0-bit deterministic SHA-256 update over skinDQ palette (canonicalizes -0.0f)
    static void hashWorldPoseSha256(ae::anim::DetSha256& sha, const WorldPose64& wp) noexcept;
};

} // namespace ae::motion
