// Real Jolt Physics v5.7.0 deterministic backend implementation (P0-05).
// Compiled ONLY when ae_physics is requested by a game/test.

#include "ae/physics/physics_world.hpp"
#include "ae/core/le_codec.hpp"

#include <Jolt/Jolt.h>
#include <Jolt/RegisterTypes.h>
#include <Jolt/Core/Factory.h>
#include <Jolt/Core/JobSystemSingleThreaded.h>
#include <Jolt/Core/JobSystemThreadPool.h>
#include <Jolt/Core/TempAllocator.h>
#include <Jolt/Physics/Body/BodyActivationListener.h>
#include <Jolt/Physics/Body/BodyCreationSettings.h>
#include <Jolt/Physics/Body/BodyLock.h>
#include <Jolt/Physics/Body/BodyLockMulti.h>
#include <Jolt/Physics/Character/CharacterVirtual.h>
#include <Jolt/Physics/Collision/CastResult.h>
#include <Jolt/Physics/Collision/CollisionCollectorImpl.h>
#include <Jolt/Physics/Collision/ContactListener.h>
#include <Jolt/Physics/Collision/RayCast.h>
#include <Jolt/Physics/Collision/Shape/BoxShape.h>
#include <Jolt/Physics/Collision/Shape/CapsuleShape.h>
#include <Jolt/Physics/Collision/Shape/ConvexHullShape.h>
#include <Jolt/Physics/Collision/Shape/HeightFieldShape.h>
#include <Jolt/Physics/Collision/Shape/MeshShape.h>
#include <Jolt/Physics/Collision/Shape/SphereShape.h>
#include <Jolt/Physics/Collision/ShapeCast.h>
#include <Jolt/Physics/Constraints/ContactConstraintManager.h>
#include <Jolt/Physics/Constraints/DistanceConstraint.h>
#include <Jolt/Physics/Constraints/FixedConstraint.h>
#include <Jolt/Physics/Constraints/HingeConstraint.h>
#include <Jolt/Physics/Constraints/SliderConstraint.h>
#include <Jolt/Physics/PhysicsSettings.h>
#include <Jolt/Physics/PhysicsSystem.h>
#include <Jolt/Physics/StateRecorder.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstring>
#include <functional>
#include <limits>
#include <map>
#include <mutex>
#include <thread>
#include <vector>

namespace ae::physics {

namespace {

std::mutex g_jolt_init_mutex;
int        g_jolt_ref_count = 0;

inline JPH::Vec3  to_jph(core::Vec3 v) noexcept { return JPH::Vec3(v.x, v.y, v.z); }
inline core::Vec3 canonicalize_vec3(core::Vec3 v) noexcept {
    return {core::canonical_zero(v.x), core::canonical_zero(v.y), core::canonical_zero(v.z)};
}
inline core::Quat canonicalize_quat(core::Quat q) noexcept {
    return {core::canonical_zero(q.x), core::canonical_zero(q.y),
            core::canonical_zero(q.z), core::canonical_zero(q.w)};
}
inline BodyMaterialOptions canonicalize_material(BodyMaterialOptions m) noexcept {
    m.friction        = core::canonical_zero(m.friction);
    m.restitution     = core::canonical_zero(m.restitution);
    m.linear_damping  = core::canonical_zero(m.linear_damping);
    m.angular_damping = core::canonical_zero(m.angular_damping);
    return m;
}
inline bool       try_to_jph_quat(core::Quat q, JPH::Quat& out) noexcept {
    if (!core::is_finite_f32(q.x) || !core::is_finite_f32(q.y) ||
        !core::is_finite_f32(q.z) || !core::is_finite_f32(q.w)) {
        return false;
    }
    const core::f32 l2 = ((q.x * q.x + q.y * q.y) + q.z * q.z) + q.w * q.w;
    if (!core::is_finite_f32(l2) || l2 <= 1e-12f) return false;
    const core::f32 inv = 1.0f / core::det_sqrt(l2);
    out = JPH::Quat(q.x * inv, q.y * inv, q.z * inv, q.w * inv);
    return true;
}
// Validates an already-normalized unit quaternion and constructs JPH::Quat directly
// without re-normalizing so creation-time joint frames survive rebuild bit-for-bit.
inline bool       try_to_jph_unit_quat_exact(core::Quat q, JPH::Quat& out) noexcept {
    if (!core::is_finite_f32(q.x) || !core::is_finite_f32(q.y) ||
        !core::is_finite_f32(q.z) || !core::is_finite_f32(q.w)) {
        return false;
    }
    const core::f32 l2 = ((q.x * q.x + q.y * q.y) + q.z * q.z) + q.w * q.w;
    if (!core::is_finite_f32(l2) || std::fabs(l2 - 1.0f) > 1e-4f) return false;
    out = JPH::Quat(q.x, q.y, q.z, q.w);
    return true;
}
inline bool valid_material_options(const BodyMaterialOptions& m) noexcept {
    return core::is_finite_f32(m.friction) && m.friction >= 0.0f &&
           core::is_finite_f32(m.restitution) && m.restitution >= 0.0f &&
           core::is_finite_f32(m.linear_damping) && m.linear_damping >= 0.0f &&
           core::is_finite_f32(m.angular_damping) && m.angular_damping >= 0.0f;
}
inline bool finite_vec3(core::Vec3 v) noexcept {
    return core::is_finite_f32(v.x) && core::is_finite_f32(v.y) && core::is_finite_f32(v.z);
}
inline core::Vec3 from_jph(JPH::Vec3 v) noexcept { return {v.GetX(), v.GetY(), v.GetZ()}; }
inline core::Quat from_jph(JPH::Quat q) noexcept { return {q.GetX(), q.GetY(), q.GetZ(), q.GetW()}; }

// Canonicalize ConvexHull input points: validate finite, apply scale, normalize -0.0f -> +0.0f,
// lexicographically sort (x, y, z), deduplicate, and reject < 4 or collinear/coplanar clouds.
inline bool canonicalize_convex_hull_points(const core::Vec3* points, core::usize count,
                                            core::Vec3 scale,
                                            std::vector<core::Vec3>& out_pts,
                                            core::Vec3& out_mn, core::Vec3& out_mx) noexcept {
    out_pts.clear();
    if (points == nullptr || count < 4u || !finite_vec3(scale)) return false;
    if (std::fabs(scale.x) < 1e-6f || std::fabs(scale.y) < 1e-6f || std::fabs(scale.z) < 1e-6f) {
        return false;
    }

    out_pts.reserve(count);
    for (core::usize i = 0u; i < count; ++i) {
        const core::Vec3& p = points[i];
        if (!finite_vec3(p)) return false;
        const core::f32 sx = core::canonical_zero(p.x * scale.x);
        const core::f32 sy = core::canonical_zero(p.y * scale.y);
        const core::f32 sz = core::canonical_zero(p.z * scale.z);
        if (!core::is_finite_f32(sx) || !core::is_finite_f32(sy) || !core::is_finite_f32(sz)) {
            return false;
        }
        out_pts.push_back({sx, sy, sz});
    }

    std::sort(out_pts.begin(), out_pts.end(), [](const core::Vec3& a, const core::Vec3& b) noexcept {
        if (a.x != b.x) return a.x < b.x;
        if (a.y != b.y) return a.y < b.y;
        return a.z < b.z;
    });
    out_pts.erase(std::unique(out_pts.begin(), out_pts.end(), [](const core::Vec3& a, const core::Vec3& b) noexcept {
        return core::f32_to_bits(a.x) == core::f32_to_bits(b.x) &&
               core::f32_to_bits(a.y) == core::f32_to_bits(b.y) &&
               core::f32_to_bits(a.z) == core::f32_to_bits(b.z);
    }), out_pts.end());

    if (out_pts.size() < 4u) return false;

    out_mn = { 1e30f,  1e30f,  1e30f};
    out_mx = {-1e30f, -1e30f, -1e30f};
    for (const auto& p : out_pts) {
        out_mn.x = std::min(out_mn.x, p.x); out_mn.y = std::min(out_mn.y, p.y); out_mn.z = std::min(out_mn.z, p.z);
        out_mx.x = std::max(out_mx.x, p.x); out_mx.y = std::max(out_mx.y, p.y); out_mx.z = std::max(out_mx.z, p.z);
    }

    // True 3D non-coplanarity check (rejects tilted coplanar polygons too)
    const core::Vec3 p0 = out_pts[0];
    core::usize i1 = 0u;
    core::f32 max_d2 = 0.0f;
    for (core::usize i = 1u; i < out_pts.size(); ++i) {
        const core::f32 d2 = core::length_sq(out_pts[i] - p0);
        if (d2 > max_d2) {
            max_d2 = d2;
            i1 = i;
        }
    }
    if (!core::is_finite_f32(max_d2) || max_d2 <= 1e-10f) return false;

    const core::Vec3 e1 = out_pts[i1] - p0;
    core::Vec3 best_n{};
    core::f32 max_n2 = 0.0f;
    for (core::usize i = 1u; i < out_pts.size(); ++i) {
        if (i == i1) continue;
        const core::Vec3 n = core::cross(e1, out_pts[i] - p0);
        const core::f32 n2 = core::length_sq(n);
        if (n2 > max_n2) {
            max_n2 = n2;
            best_n = n;
        }
    }
    if (!core::is_finite_f32(max_n2) || max_n2 <= 1e-10f) return false;

    core::f32 max_abs_dot = 0.0f;
    for (core::usize i = 1u; i < out_pts.size(); ++i) {
        const core::f32 d = std::fabs(core::dot(out_pts[i] - p0, best_n));
        if (d > max_abs_dot) max_abs_dot = d;
    }
    if (!core::is_finite_f32(max_abs_dot) || (max_abs_dot * max_abs_dot) <= 1e-10f * max_n2) {
        return false;
    }
    return true;
}

inline bool normalize_orthogonal_frame(core::Vec3 axis, core::Vec3 normal,
                                       JPH::Vec3& out_axis, JPH::Vec3& out_normal) noexcept {
    if (!finite_vec3(axis) || !finite_vec3(normal)) return false;
    const core::f32 a2 = core::length_sq(axis);
    if (!core::is_finite_f32(a2) || a2 <= 1e-12f) return false;
    const core::Vec3 ua = axis * (1.0f / core::det_sqrt(a2));
    const core::Vec3 proj = normal - ua * core::dot(ua, normal);
    const core::f32 p2 = core::length_sq(proj);
    if (!core::is_finite_f32(p2) || p2 <= 1e-12f) return false;
    const core::Vec3 un = proj * (1.0f / core::det_sqrt(p2));
    out_axis   = JPH::Vec3(core::canonical_zero(ua.x), core::canonical_zero(ua.y), core::canonical_zero(ua.z));
    out_normal = JPH::Vec3(core::canonical_zero(un.x), core::canonical_zero(un.y), core::canonical_zero(un.z));
    return true;
}

inline bool validate_joint_spring(const JointSpringSettings& s) noexcept {
    if (s.mode != JointSpringMode::FrequencyAndDamping &&
        s.mode != JointSpringMode::StiffnessAndDamping) {
        return false;
    }
    return core::is_finite_f32(s.frequency_or_stiffness) && s.frequency_or_stiffness >= 0.0f &&
           core::is_finite_f32(s.damping) && s.damping >= 0.0f;
}

inline bool validate_joint_motor(const JointMotorSettings& m) noexcept {
    if (!validate_joint_spring(m.spring)) return false;
    if (m.mode != JointMotorMode::Off &&
        m.mode != JointMotorMode::Velocity &&
        m.mode != JointMotorMode::Position) {
        return false;
    }
    if (!core::is_finite_f32(m.min_force_limit) || !core::is_finite_f32(m.max_force_limit) ||
        !core::is_finite_f32(m.min_torque_limit) || !core::is_finite_f32(m.max_torque_limit) ||
        !core::is_finite_f32(m.target_velocity) || !core::is_finite_f32(m.target_position)) {
        return false;
    }
    return m.min_force_limit <= m.max_force_limit && m.min_torque_limit <= m.max_torque_limit;
}

inline JPH::SpringSettings to_jph_spring(const JointSpringSettings& s) noexcept {
    const JPH::ESpringMode m = (s.mode == JointSpringMode::StiffnessAndDamping)
        ? JPH::ESpringMode::StiffnessAndDamping
        : JPH::ESpringMode::FrequencyAndDamping;
    return JPH::SpringSettings(m, s.frequency_or_stiffness, s.damping);
}

inline JPH::MotorSettings to_jph_motor(const JointMotorSettings& m) noexcept {
    JPH::MotorSettings out{};
    out.mSpringSettings = to_jph_spring(m.spring);
    out.SetForceLimits(m.min_force_limit, m.max_force_limit);
    out.SetTorqueLimits(m.min_torque_limit, m.max_torque_limit);
    return out;
}

inline JointDesc canonicalize_joint_desc(JointDesc d) noexcept {
    d.anchor_a                             = canonicalize_vec3(d.anchor_a);
    d.anchor_b                             = canonicalize_vec3(d.anchor_b);
    d.axis_a                               = canonicalize_vec3(d.axis_a);
    d.normal_a                             = canonicalize_vec3(d.normal_a);
    d.axis_b                               = canonicalize_vec3(d.axis_b);
    d.normal_b                             = canonicalize_vec3(d.normal_b);
    d.limits_min                           = core::canonical_zero(d.limits_min);
    d.limits_max                           = core::canonical_zero(d.limits_max);
    d.max_friction                         = core::canonical_zero(d.max_friction);
    d.limits_spring.frequency_or_stiffness = core::canonical_zero(d.limits_spring.frequency_or_stiffness);
    d.limits_spring.damping                = core::canonical_zero(d.limits_spring.damping);
    d.motor.spring.frequency_or_stiffness  = core::canonical_zero(d.motor.spring.frequency_or_stiffness);
    d.motor.spring.damping                 = core::canonical_zero(d.motor.spring.damping);
    d.motor.min_force_limit                = core::canonical_zero(d.motor.min_force_limit);
    d.motor.max_force_limit                = core::canonical_zero(d.motor.max_force_limit);
    d.motor.min_torque_limit               = core::canonical_zero(d.motor.min_torque_limit);
    d.motor.max_torque_limit               = core::canonical_zero(d.motor.max_torque_limit);
    d.motor.target_velocity                = core::canonical_zero(d.motor.target_velocity);
    d.motor.target_position                = core::canonical_zero(d.motor.target_position);
    return d;
}

inline bool validate_joint_desc(const JointDesc& d) noexcept {
    if (d.kind != JointKind::Fixed && d.kind != JointKind::Hinge &&
        d.kind != JointKind::Slider && d.kind != JointKind::Distance) {
        return false;
    }
    if (d.space != JointSpace::WorldSpace && d.space != JointSpace::LocalToBodyCOM) {
        return false;
    }
    if (!finite_vec3(d.anchor_a) || !finite_vec3(d.anchor_b) ||
        !finite_vec3(d.axis_a) || !finite_vec3(d.normal_a) ||
        !finite_vec3(d.axis_b) || !finite_vec3(d.normal_b) ||
        !core::is_finite_f32(d.limits_min) || !core::is_finite_f32(d.limits_max) ||
        !core::is_finite_f32(d.max_friction) || d.max_friction < 0.0f) {
        return false;
    }
    if (!validate_joint_spring(d.limits_spring) || !validate_joint_motor(d.motor)) {
        return false;
    }

    JPH::Vec3 ax1, n1, ax2, n2;
    if (d.kind == JointKind::Fixed) {
        if (d.space == JointSpace::LocalToBodyCOM || d.auto_detect_point == 0u) {
            if (!normalize_orthogonal_frame(d.axis_a, d.normal_a, ax1, n1) ||
                !normalize_orthogonal_frame(d.axis_b, d.normal_b, ax2, n2)) {
                return false;
            }
        }
    } else if (d.kind == JointKind::Hinge) {
        if (!normalize_orthogonal_frame(d.axis_a, d.normal_a, ax1, n1) ||
            !normalize_orthogonal_frame(d.axis_b, d.normal_b, ax2, n2)) {
            return false;
        }
        if (d.has_limits != 0u) {
            if (d.limits_min < -JPH::JPH_PI - 1e-4f || d.limits_min > 0.0f ||
                d.limits_max < 0.0f || d.limits_max > JPH::JPH_PI + 1e-4f ||
                d.limits_min > d.limits_max) {
                return false;
            }
        }
    } else if (d.kind == JointKind::Slider) {
        if (!normalize_orthogonal_frame(d.axis_a, d.normal_a, ax1, n1) ||
            !normalize_orthogonal_frame(d.axis_b, d.normal_b, ax2, n2)) {
            return false;
        }
        if (d.has_limits != 0u) {
            if (d.limits_min > 0.0f || d.limits_max < 0.0f || d.limits_min > d.limits_max) {
                return false;
            }
        }
    } else if (d.kind == JointKind::Distance) {
        if (d.space == JointSpace::LocalToBodyCOM) {
            if (d.has_limits == 0u || d.limits_min < 0.0f || d.limits_max < d.limits_min) {
                return false;
            }
        } else if (d.has_limits != 0u) {
            if (d.limits_min >= 0.0f && d.limits_max >= 0.0f && d.limits_min > d.limits_max) {
                return false;
            }
        }
    }
    return true;
}

inline JPH::Ref<JPH::TwoBodyConstraint> build_jolt_joint(const JointDesc& desc,
                                                         JPH::Body& body_a,
                                                         JPH::Body& body_b) noexcept {
    const JPH::EConstraintSpace space = (desc.space == JointSpace::LocalToBodyCOM)
        ? JPH::EConstraintSpace::LocalToBodyCOM
        : JPH::EConstraintSpace::WorldSpace;

    if (desc.kind == JointKind::Fixed) {
        JPH::FixedConstraintSettings s{};
        s.mSpace           = space;
        s.mAutoDetectPoint = (space == JPH::EConstraintSpace::WorldSpace && desc.auto_detect_point != 0u);
        if (!s.mAutoDetectPoint) {
            JPH::Vec3 ax1, n1, ax2, n2;
            if (!normalize_orthogonal_frame(desc.axis_a, desc.normal_a, ax1, n1) ||
                !normalize_orthogonal_frame(desc.axis_b, desc.normal_b, ax2, n2)) {
                return nullptr;
            }
            s.mPoint1 = JPH::RVec3(desc.anchor_a.x, desc.anchor_a.y, desc.anchor_a.z);
            s.mAxisX1 = ax1;
            s.mAxisY1 = n1;
            s.mPoint2 = JPH::RVec3(desc.anchor_b.x, desc.anchor_b.y, desc.anchor_b.z);
            s.mAxisX2 = ax2;
            s.mAxisY2 = n2;
        }
        return static_cast<JPH::TwoBodyConstraint*>(s.Create(body_a, body_b));
    }

    if (desc.kind == JointKind::Hinge) {
        JPH::Vec3 ax1, n1, ax2, n2;
        if (!normalize_orthogonal_frame(desc.axis_a, desc.normal_a, ax1, n1) ||
            !normalize_orthogonal_frame(desc.axis_b, desc.normal_b, ax2, n2)) {
            return nullptr;
        }
        JPH::HingeConstraintSettings s{};
        s.mSpace       = space;
        s.mPoint1      = JPH::RVec3(desc.anchor_a.x, desc.anchor_a.y, desc.anchor_a.z);
        s.mHingeAxis1  = ax1;
        s.mNormalAxis1 = n1;
        s.mPoint2      = JPH::RVec3(desc.anchor_b.x, desc.anchor_b.y, desc.anchor_b.z);
        s.mHingeAxis2  = ax2;
        s.mNormalAxis2 = n2;
        if (desc.has_limits != 0u) {
            s.mLimitsMin            = std::clamp(desc.limits_min, -JPH::JPH_PI, 0.0f);
            s.mLimitsMax            = std::clamp(desc.limits_max, 0.0f, JPH::JPH_PI);
            s.mLimitsSpringSettings = to_jph_spring(desc.limits_spring);
        } else {
            s.mLimitsMin = -JPH::JPH_PI;
            s.mLimitsMax =  JPH::JPH_PI;
        }
        s.mMaxFrictionTorque = desc.max_friction;
        s.mMotorSettings     = to_jph_motor(desc.motor);
        auto* hc = static_cast<JPH::HingeConstraint*>(s.Create(body_a, body_b));
        if (!hc) return nullptr;
        hc->SetTargetAngularVelocity(core::canonical_zero(desc.motor.target_velocity));
        hc->SetTargetAngle(core::canonical_zero(desc.motor.target_position));
        if (desc.motor.mode == JointMotorMode::Velocity) {
            hc->SetMotorState(JPH::EMotorState::Velocity);
        } else if (desc.motor.mode == JointMotorMode::Position) {
            hc->SetMotorState(JPH::EMotorState::Position);
        } else {
            hc->SetMotorState(JPH::EMotorState::Off);
        }
        return hc;
    }

    if (desc.kind == JointKind::Slider) {
        JPH::Vec3 ax1, n1, ax2, n2;
        if (!normalize_orthogonal_frame(desc.axis_a, desc.normal_a, ax1, n1) ||
            !normalize_orthogonal_frame(desc.axis_b, desc.normal_b, ax2, n2)) {
            return nullptr;
        }
        JPH::SliderConstraintSettings s{};
        s.mSpace           = space;
        s.mAutoDetectPoint = (space == JPH::EConstraintSpace::WorldSpace && desc.auto_detect_point != 0u);
        s.mPoint1          = JPH::RVec3(desc.anchor_a.x, desc.anchor_a.y, desc.anchor_a.z);
        s.mSliderAxis1     = ax1;
        s.mNormalAxis1     = n1;
        s.mPoint2          = JPH::RVec3(desc.anchor_b.x, desc.anchor_b.y, desc.anchor_b.z);
        s.mSliderAxis2     = ax2;
        s.mNormalAxis2     = n2;
        if (desc.has_limits != 0u) {
            s.mLimitsMin            = desc.limits_min;
            s.mLimitsMax            = desc.limits_max;
            s.mLimitsSpringSettings = to_jph_spring(desc.limits_spring);
        } else {
            s.mLimitsMin = -std::numeric_limits<core::f32>::max();
            s.mLimitsMax =  std::numeric_limits<core::f32>::max();
        }
        s.mMaxFrictionForce = desc.max_friction;
        s.mMotorSettings    = to_jph_motor(desc.motor);
        auto* sc = static_cast<JPH::SliderConstraint*>(s.Create(body_a, body_b));
        if (!sc) return nullptr;
        sc->SetTargetVelocity(core::canonical_zero(desc.motor.target_velocity));
        sc->SetTargetPosition(core::canonical_zero(desc.motor.target_position));
        if (desc.motor.mode == JointMotorMode::Velocity) {
            sc->SetMotorState(JPH::EMotorState::Velocity);
        } else if (desc.motor.mode == JointMotorMode::Position) {
            sc->SetMotorState(JPH::EMotorState::Position);
        } else {
            sc->SetMotorState(JPH::EMotorState::Off);
        }
        return sc;
    }

    if (desc.kind == JointKind::Distance) {
        JPH::DistanceConstraintSettings s{};
        s.mSpace  = space;
        s.mPoint1 = JPH::RVec3(desc.anchor_a.x, desc.anchor_a.y, desc.anchor_a.z);
        s.mPoint2 = JPH::RVec3(desc.anchor_b.x, desc.anchor_b.y, desc.anchor_b.z);
        if (desc.has_limits != 0u) {
            s.mMinDistance = desc.limits_min;
            s.mMaxDistance = desc.limits_max;
        } else {
            s.mMinDistance = -1.0f;
            s.mMaxDistance = -1.0f;
        }
        s.mLimitsSpringSettings = to_jph_spring(desc.limits_spring);
        return static_cast<JPH::TwoBodyConstraint*>(s.Create(body_a, body_b));
    }

    return nullptr;
}

namespace BroadPhaseLayers {
inline constexpr JPH::BroadPhaseLayer kNonMoving(0);
inline constexpr JPH::BroadPhaseLayer kLayerAMoving(1);
inline constexpr JPH::BroadPhaseLayer kLayerBVisual(2);
inline constexpr JPH::uint            kNumLayers = 3;
} // namespace BroadPhaseLayers

class BPLayerInterfaceImpl final : public JPH::BroadPhaseLayerInterface {
public:
    BPLayerInterfaceImpl() {
        map_[ObjectLayers::kStaticWorld]       = BroadPhaseLayers::kNonMoving;
        map_[ObjectLayers::kGameplayCharacter] = BroadPhaseLayers::kLayerAMoving;
        map_[ObjectLayers::kGameplayDynamic]   = BroadPhaseLayers::kLayerAMoving;
        map_[ObjectLayers::kGameplayKinematic] = BroadPhaseLayers::kLayerAMoving;
        map_[ObjectLayers::kVisualOnly]        = BroadPhaseLayers::kLayerBVisual;
        map_[ObjectLayers::kGameplaySensor]    = BroadPhaseLayers::kLayerAMoving;
    }

    JPH::uint GetNumBroadPhaseLayers() const override { return BroadPhaseLayers::kNumLayers; }

    JPH::BroadPhaseLayer GetBroadPhaseLayer(JPH::ObjectLayer inLayer) const override {
        return map_[inLayer < ObjectLayers::kNumLayers ? inLayer : 0];
    }

#if defined(JPH_EXTERNAL_PROFILE) || defined(JPH_PROFILE_ENABLED)
    const char* GetBroadPhaseLayerName(JPH::BroadPhaseLayer inLayer) const override {
        switch (static_cast<JPH::BroadPhaseLayer::Type>(inLayer)) {
            case 0: return "NON_MOVING";
            case 1: return "LAYER_A_MOVING";
            case 2: return "LAYER_B_VISUAL";
            default: return "UNKNOWN";
        }
    }
#endif

private:
    JPH::BroadPhaseLayer map_[ObjectLayers::kNumLayers];
};

class ObjectLayerPairFilterImpl final : public JPH::ObjectLayerPairFilter {
public:
    bool ShouldCollide(JPH::ObjectLayer a, JPH::ObjectLayer b) const override {
        const bool a_vis = (a == ObjectLayers::kVisualOnly);
        const bool b_vis = (b == ObjectLayers::kVisualOnly);
        if (a_vis && !b_vis) return b == ObjectLayers::kStaticWorld;
        if (b_vis && !a_vis) return a == ObjectLayers::kStaticWorld;
        if (a_vis && b_vis)  return true;
        if (a == ObjectLayers::kStaticWorld && b == ObjectLayers::kStaticWorld) return false;
        if (a == ObjectLayers::kGameplaySensor || b == ObjectLayers::kGameplaySensor) {
            const JPH::ObjectLayer other = (a == ObjectLayers::kGameplaySensor) ? b : a;
            return other == ObjectLayers::kGameplayDynamic ||
                   other == ObjectLayers::kGameplayKinematic ||
                   other == ObjectLayers::kStaticWorld;
        }
        return true;
    }
};

class ObjectVsBroadPhaseLayerFilterImpl final : public JPH::ObjectVsBroadPhaseLayerFilter {
public:
    bool ShouldCollide(JPH::ObjectLayer layer, JPH::BroadPhaseLayer bp) const override {
        if (layer == ObjectLayers::kStaticWorld) {
            return bp != BroadPhaseLayers::kNonMoving;
        }
        if (layer == ObjectLayers::kVisualOnly) {
            return bp == BroadPhaseLayers::kNonMoving || bp == BroadPhaseLayers::kLayerBVisual;
        }
        return bp == BroadPhaseLayers::kNonMoving || bp == BroadPhaseLayers::kLayerAMoving;
    }
};

class LayerAOnlyObjectFilter final : public JPH::ObjectLayerFilter {
public:
    bool ShouldCollide(JPH::ObjectLayer layer) const override {
        return layer == ObjectLayers::kGameplayDynamic || layer == ObjectLayers::kGameplayKinematic;
    }
};

class RaycastStaticOnlyBPFilter final : public JPH::BroadPhaseLayerFilter {
public:
    bool ShouldCollide(JPH::BroadPhaseLayer bp) const override {
        return bp == BroadPhaseLayers::kNonMoving;
    }
};

class RaycastLayerABPFilter final : public JPH::BroadPhaseLayerFilter {
public:
    bool ShouldCollide(JPH::BroadPhaseLayer bp) const override {
        return bp == BroadPhaseLayers::kNonMoving || bp == BroadPhaseLayers::kLayerAMoving;
    }
};

class RaycastStaticOnlyObjFilter final : public JPH::ObjectLayerFilter {
public:
    bool ShouldCollide(JPH::ObjectLayer layer) const override {
        return layer == ObjectLayers::kStaticWorld;
    }
};

class RaycastLayerAObjFilter final : public JPH::ObjectLayerFilter {
public:
    bool ShouldCollide(JPH::ObjectLayer layer) const override {
        return layer <= ObjectLayers::kGameplayKinematic;
    }
};

// Bounded flat-buffer JPH::StateRecorder with exact byte tracking.
class FlatStateRecorder final : public JPH::StateRecorder {
public:
    explicit FlatStateRecorder(std::vector<core::u8>& write_buf) noexcept
        : write_buf_(&write_buf), read_ptr_(nullptr), read_size_(0) {}

    FlatStateRecorder(const core::u8* read_ptr, core::usize read_size) noexcept
        : write_buf_(nullptr), read_ptr_(read_ptr), read_size_(read_size) {}

    void WriteBytes(const void* inData, size_t inNumBytes) override {
        if (write_buf_ == nullptr) { failed_ = true; return; }
        const core::usize old_size = write_buf_->size();
        write_buf_->resize(old_size + inNumBytes);
        if (inNumBytes > 0) std::memcpy(write_buf_->data() + old_size, inData, inNumBytes);
    }

    void ReadBytes(void* outData, size_t inNumBytes) override {
        if (read_ptr_ == nullptr || read_pos_ + inNumBytes > read_size_) {
            failed_ = true;
            return;
        }
        if (inNumBytes > 0) std::memcpy(outData, read_ptr_ + read_pos_, inNumBytes);
        read_pos_ += inNumBytes;
    }

    bool IsEOF() const override { return read_pos_ >= read_size_; }
    bool IsFailed() const override { return failed_; }

    [[nodiscard]] core::usize bytes_read() const noexcept { return read_pos_; }

private:
    std::vector<core::u8>* write_buf_ = nullptr;
    const core::u8*        read_ptr_  = nullptr;
    core::usize            read_size_ = 0;
    core::usize            read_pos_  = 0;
    bool                   failed_    = false;
};

enum class JoltPreflightResult : core::u8 {
    Ok,
    Invalid,
};

struct ExpectedJointState {
    JointKind      kind            = JointKind::Fixed;
    JointMotorMode motor_mode      = JointMotorMode::Off;
    core::f32      target_velocity = 0.0f;
    core::f32      target_position = 0.0f;
};

// Read-only pre-flight validator matching Jolt v5.7.0 PhysicsSystem::SaveState/RestoreState
// wire layout (including ContactConstraintManager + ConstraintManager + Fixed/Hinge/Slider/Distance).
// Rejects partial-state, truncated, trailing-byte, unknown-BodyID, invalid-contact-manifold,
// invalid-bool/disabled-joint, missing-constraint, or conflicting-motor-target streams BEFORE
// mutating any live physics/character/nav state.
JoltPreflightResult preflight_jolt_state_stream(const JPH::PhysicsSystem& sys,
                                                const PhysicsWorldConfig& cfg,
                                                const std::vector<ExpectedJointState>& expected_joints,
                                                const core::u8* ptr,
                                                core::usize len,
                                                bool* out_needs_jolt_backup = nullptr) noexcept {
    static_assert(sizeof(bool) == 1u, "Jolt Constraint::mEnabled expects 1-byte bool");
    if (out_needs_jolt_backup != nullptr) *out_needs_jolt_backup = false;
    if (!ptr || len < sizeof(JPH::EStateRecorderState)) return JoltPreflightResult::Invalid;
    core::usize pos = 0u;
    auto skip = [&](core::usize n) noexcept -> bool {
        if (n > len - pos) return false;
        pos += n;
        return true;
    };
    auto read_raw = [&](auto& out) noexcept -> bool {
        if (sizeof(out) > len - pos) return false;
        std::memcpy(&out, ptr + pos, sizeof(out));
        pos += sizeof(out);
        return true;
    };
    auto read_finite_f32s = [&](core::usize count) noexcept -> bool {
        for (core::usize k = 0u; k < count; ++k) {
            core::f32 v = 0.0f;
            if (!read_raw(v) || !core::is_finite_f32(v)) return false;
        }
        return true;
    };

    JPH::EStateRecorderState state{};
    if (!read_raw(state)) return JoltPreflightResult::Invalid;
    if (state != JPH::EStateRecorderState::All) {
        return JoltPreflightResult::Invalid;
    }

    constexpr core::usize kVec3WireBytes  = 3u * sizeof(float);
    constexpr core::usize kRVec3WireBytes = 3u * sizeof(JPH::Real);

    // 1. Global section (previous dt + gravity)
    if (!skip(sizeof(float) + kVec3WireBytes)) return JoltPreflightResult::Invalid;

    bool needs_backup = false;

    // 2. Bodies section
    {
        core::u32 num_bodies = 0u;
        if (!read_raw(num_bodies)) return JoltPreflightResult::Invalid;
        const auto& bli = sys.GetBodyLockInterfaceNoLock();
        constexpr core::usize kBodyBaseBytes =
            sizeof(bool) + kRVec3WireBytes + sizeof(JPH::Quat);
        constexpr core::usize kMotionBytes =
            kVec3WireBytes + kVec3WireBytes +
            sizeof(JPH::Float3) + sizeof(JPH::Float3) +
#ifdef JPH_DOUBLE_PRECISION
            sizeof(JPH::Double3) +
#endif
            sizeof(JPH::Sphere) * 3u + sizeof(float) + sizeof(bool);
        for (core::u32 i = 0u; i < num_bodies; ++i) {
            JPH::BodyID bid;
            if (!read_raw(bid)) return JoltPreflightResult::Invalid;
            const JPH::Body* b = bli.TryGetBody(bid);
            if (!b || b->IsSoftBody()) return JoltPreflightResult::Invalid;
            const core::usize need = kBodyBaseBytes +
                (b->GetMotionPropertiesUnchecked() != nullptr ? kMotionBytes : 0u);
            if (!skip(need)) return JoltPreflightResult::Invalid;
        }
    }

    // 3. Contacts & CCD section (never early-return before validating Constraints)
    {
        // Jolt ContactConstraintManager::Init clamps hash-map capacities to at least 4.
        const core::u64 max_bp_limit = std::max<core::u64>(cfg.max_body_pairs, 4u);
        const core::u64 max_mc_limit = std::max<core::u64>(cfg.max_contact_constraints, 4u);
        core::u32 num_body_pairs = 0u;
        if (!read_raw(num_body_pairs)) return JoltPreflightResult::Invalid;
        if (static_cast<core::u64>(num_body_pairs) > max_bp_limit) return JoltPreflightResult::Invalid;
        core::u64 total_manifolds = 0u;
        constexpr core::usize kBodyPairHeaderBytes =
            sizeof(JPH::BodyPair) + sizeof(JPH::Float3) + sizeof(JPH::Float3);
        constexpr core::usize kManifoldFixedBytes =
            sizeof(JPH::Float3) + sizeof(JPH::Vector<2>) + sizeof(float);
        constexpr core::usize kContactPointBytes =
            sizeof(JPH::Float3) + sizeof(JPH::Float3) + sizeof(float);
        for (core::u32 i = 0u; i < num_body_pairs; ++i) {
            if (!skip(kBodyPairHeaderBytes)) return JoltPreflightResult::Invalid;
            core::u32 num_manifolds = 0u;
            if (!read_raw(num_manifolds)) return JoltPreflightResult::Invalid;
            if (static_cast<core::u64>(num_manifolds) > max_mc_limit - total_manifolds) {
                return JoltPreflightResult::Invalid;
            }
            total_manifolds += num_manifolds;
            for (core::u32 j = 0u; j < num_manifolds; ++j) {
                if (!skip(sizeof(JPH::SubShapeIDPair))) return JoltPreflightResult::Invalid;
                core::u16 num_contact_points = 0u;
                if (!read_raw(num_contact_points)) return JoltPreflightResult::Invalid;
                // Jolt ContactConstraintManager::MaxContactPoints == 4.
                if (num_contact_points > 4u) return JoltPreflightResult::Invalid;
                const core::usize cp_bytes =
                    static_cast<core::usize>(num_contact_points) * kContactPointBytes;
                if (!skip(kManifoldFixedBytes + cp_bytes)) return JoltPreflightResult::Invalid;
            }
        }
        core::u32 num_ccd = 0u;
        if (!read_raw(num_ccd)) return JoltPreflightResult::Invalid;
        if (static_cast<core::u64>(num_ccd) > max_mc_limit - total_manifolds) {
            return JoltPreflightResult::Invalid;
        }
        total_manifolds += num_ccd;
        if (num_ccd > (len - pos) / sizeof(JPH::SubShapeIDPair)) {
            return JoltPreflightResult::Invalid;
        }
        pos += static_cast<core::usize>(num_ccd) * sizeof(JPH::SubShapeIDPair);
        if (total_manifolds > cfg.max_contact_constraints ||
            num_body_pairs > cfg.max_body_pairs) {
            needs_backup = true;
        }
    }

    // 4. Constraints section (always validated for every restore path)
    {
        core::u32 num_constraints = 0u;
        if (!read_raw(num_constraints)) return JoltPreflightResult::Invalid;
        if (num_constraints != expected_joints.size()) return JoltPreflightResult::Invalid;
        if (num_constraints > 0u) {
            needs_backup = true;
            std::vector<core::u8> seen_cidx(expected_joints.size(), 0u);
            for (core::u32 idx = 0u; idx < num_constraints; ++idx) {
                core::u32 cidx = 0u;
                core::u8 enabled_byte = 0u;
                if (!read_raw(cidx) || cidx >= expected_joints.size() || seen_cidx[cidx] != 0u) {
                    return JoltPreflightResult::Invalid;
                }
                seen_cidx[cidx] = 1u;
                // Every live joint created by PhysicsWorld is enabled (1); reject non-bool (>=2) and disabled (0).
                if (!read_raw(enabled_byte) || enabled_byte != 1u) {
                    return JoltPreflightResult::Invalid;
                }

                const ExpectedJointState& ej = expected_joints[cidx];
                if (ej.kind == JointKind::Fixed) {
                    // RotationConstraintPart (Vec3) + PointConstraintPart (Vec3)
                    if (!read_finite_f32s(6u)) return JoltPreflightResult::Invalid;
                } else if (ej.kind == JointKind::Distance) {
                    // AxisConstraintPart (float) + mWorldSpaceNormal (Vec3)
                    if (!read_finite_f32s(4u)) return JoltPreflightResult::Invalid;
                } else if (ej.kind == JointKind::Hinge || ej.kind == JointKind::Slider) {
                    // Motor(float) + Vector<2>(2*float) + Vec3(3*float) + Limits(float)
                    constexpr core::usize kPartFloatCount =
                        1u + (sizeof(JPH::Vector<2>) / sizeof(float)) + 3u + 1u;
                    if (!read_finite_f32s(kPartFloatCount)) return JoltPreflightResult::Invalid;

                    JPH::EMotorState mstate{};
                    core::f32 jolt_vel = 0.0f, jolt_pos = 0.0f;
                    if (!read_raw(mstate) || !read_raw(jolt_vel) || !read_raw(jolt_pos)) {
                        return JoltPreflightResult::Invalid;
                    }
                    const JPH::EMotorState expected_mstate =
                        (ej.motor_mode == JointMotorMode::Velocity) ? JPH::EMotorState::Velocity
                        : ((ej.motor_mode == JointMotorMode::Position) ? JPH::EMotorState::Position
                                                                       : JPH::EMotorState::Off);
                    if (mstate != expected_mstate ||
                        !core::is_finite_f32(jolt_vel) || !core::is_finite_f32(jolt_pos)) {
                        return JoltPreflightResult::Invalid;
                    }
                    if (core::f32_to_bits(core::canonical_zero(jolt_vel)) !=
                            core::f32_to_bits(core::canonical_zero(ej.target_velocity)) ||
                        core::f32_to_bits(core::canonical_zero(jolt_pos)) !=
                            core::f32_to_bits(core::canonical_zero(ej.target_position))) {
                        return JoltPreflightResult::Invalid;
                    }
                } else {
                    return JoltPreflightResult::Invalid;
                }
            }
        }
    }

    if (pos != len) return JoltPreflightResult::Invalid;
    if (out_needs_jolt_backup != nullptr) *out_needs_jolt_backup = needs_backup;
    return JoltPreflightResult::Ok;
}

enum class TrackedShapeKind : core::u8 {
    Box         = 1,
    Sphere      = 2,
    Capsule     = 3,
    Mesh        = 4,
    ConvexHull  = 5,
    HeightField = 6,
};

struct TrackedBody {
    JPH::BodyID jolt_id;
    core::u32   generation            = 1;
    core::u16   layer                 = 0;
    core::u8    is_kinematic          = 0;
    core::u8    is_static             = 0;
    core::u8    is_sensor             = 0;
    core::u8    shape_kind            = 0;
    bool        alive                 = true;
    core::f32   dim0                  = 0.0f;
    core::f32   dim1                  = 0.0f;
    core::f32   dim2                  = 0.0f;
    core::f32   mass                  = 0.0f;
    core::f32   inv_inertia[3]{0.0f, 0.0f, 0.0f};
    core::f32   friction              = 0.0f;
    core::f32   restitution           = 0.0f;
    core::f32   linear_damping        = 0.0f;
    core::f32   angular_damping       = 0.0f;
    core::f32   characteristic_radius = 0.0f;
    core::f32   convex_radius         = 0.0f;
    core::f32   gravity_factor        = 1.0f;
    core::u32   entity_id             = 0;
    core::u16   material_id           = 0;
    core::u64   user_id               = 0;
    core::u64   shape_hash            = 0;
    core::Vec3  static_pos{};
    core::Quat  static_rot{0.0f, 0.0f, 0.0f, 1.0f};
    core::u32   hf_grid_w             = 0;
    core::u32   hf_grid_h             = 0;
    core::Vec3  hf_scale{1.0f, 1.0f, 1.0f};
    core::Vec3  hf_offset{};
    // Deterministic creation geometry descriptors for topology rebuild on restore_snapshot
    std::vector<core::Vec3> mesh_verts;
    std::vector<core::u32>  mesh_indices;
    std::vector<core::Vec3> hull_points;
    std::vector<core::f32>  hf_samples;
    std::vector<core::u32>  attached_joints;
};

struct TrackedJoint {
    JPH::Ref<JPH::TwoBodyConstraint> constraint;
    core::u32  generation   = 1u;
    core::u64  creation_seq = 0u;
    core::u32  body_a_slot  = 0xFFFFFFFFu;
    core::u32  body_b_slot  = 0xFFFFFFFFu;
    core::Vec3 body_a_join_pos{};
    core::Quat body_a_join_rot{0.0f, 0.0f, 0.0f, 1.0f};
    core::Vec3 body_b_join_pos{};
    core::Quat body_b_join_rot{0.0f, 0.0f, 0.0f, 1.0f};
    JointDesc  desc{};
    bool       alive        = false;
};

struct TrackedBodyB {
    JPH::BodyID jolt_id;
    core::u32   generation  = 1u;
    core::u32   entity_id   = 0u;
    core::u16   material_id = 0u;
    core::u64   user_id     = 0u;
    bool        alive       = false;
};

// Isolated Layer B visual-only physics domain. Owns its own Jolt PhysicsSystem, TempAllocator,
// slot table, free list, generation counter, and capacity pool so Layer B operations can never
// shift Layer A handles, consume Layer A BodyIDs/capacity, or alter Layer A snapshots/hashes.
struct VisualWorld {
    BPLayerInterfaceImpl              bp_interface{};
    ObjectVsBroadPhaseLayerFilterImpl obj_vs_bp_filter{};
    ObjectLayerPairFilterImpl         obj_pair_filter{};

    std::unique_ptr<JPH::TempAllocatorImpl> temp_alloc;
    std::unique_ptr<JPH::JobSystem>         job_system;
    JPH::PhysicsSystem                      system;

    std::vector<TrackedBodyB> bodies;
    std::vector<core::u32>    free_body_slots;
    std::vector<JPH::BodyID>  mirrored_static_ids;
    core::u64                 next_gen_b   = 1ULL;
    core::u32                 live_count_b = 0u;
    core::u32                 max_b_bodies = 0u;
    bool                      initialized  = false;

    bool init(const PhysicsWorldConfig& cfg) noexcept {
        max_b_bodies = cfg.max_bodies;
        const core::u64 jolt_max_bodies_u64 = std::min<core::u64>(
            static_cast<core::u64>(cfg.max_bodies) * 2u,
            static_cast<core::u64>(JPH::BodyID::cMaxBodyIndex) + 1u);
        const core::u32 jolt_max_bodies   = static_cast<core::u32>(jolt_max_bodies_u64);
        const core::u32 b_max_pairs       = std::min<core::u32>(cfg.max_body_pairs, 4096u);
        const core::u32 b_max_constraints = std::min<core::u32>(cfg.max_contact_constraints, 4096u);

        const core::u64 cslots = std::max<core::u64>(b_max_constraints, 4u);
        const core::u64 pslots = std::max<core::u64>(b_max_pairs, 16384u);
        const core::u64 min_temp =
            cslots * (static_cast<core::u64>(JPH::ContactConstraintManager::cMaxConstraintSize) + 32u) +
            pslots * 16u +
            jolt_max_bodies_u64 * 64u +
            (256u * 1024u);
        if (min_temp > static_cast<core::u64>(std::numeric_limits<JPH::uint>::max())) {
            return false;
        }

        temp_alloc = std::make_unique<JPH::TempAllocatorImpl>(static_cast<JPH::uint>(min_temp));
        job_system = std::make_unique<JPH::JobSystemSingleThreaded>(JPH::cMaxPhysicsJobs);
        system.Init(jolt_max_bodies, 0, b_max_pairs, b_max_constraints,
                    bp_interface, obj_vs_bp_filter, obj_pair_filter);
        JPH::PhysicsSettings settings = system.GetPhysicsSettings();
        settings.mNumVelocitySteps    = 10;
        settings.mNumPositionSteps    = 2;
        system.SetPhysicsSettings(settings);
        system.SetGravity(to_jph(cfg.gravity));
        initialized = true;
        return true;
    }

    core::u32 alloc_next_gen_b() noexcept {
        if (next_gen_b > static_cast<core::u64>(std::numeric_limits<core::u32>::max())) {
            return 0u; // Generation space exhausted: fail closed rather than wrapping and aliasing handles.
        }
        return static_cast<core::u32>(next_gen_b++);
    }

    [[nodiscard]] const TrackedBodyB* resolve(BodyHandle h) const noexcept {
        if (!h.is_visual_layer_b() || h.generation == 0u) return nullptr;
        const core::u32 slot = h.index & ~kLayerBHandleFlag;
        if (slot >= bodies.size()) return nullptr;
        const TrackedBodyB& tb = bodies[slot];
        if (!tb.alive || tb.generation != h.generation) return nullptr;
        return &tb;
    }

    [[nodiscard]] TrackedBodyB* resolve(BodyHandle h) noexcept {
        if (!h.is_visual_layer_b() || h.generation == 0u) return nullptr;
        const core::u32 slot = h.index & ~kLayerBHandleFlag;
        if (slot >= bodies.size()) return nullptr;
        TrackedBodyB& tb = bodies[slot];
        if (!tb.alive || tb.generation != h.generation) return nullptr;
        return &tb;
    }

    BodyHandle create_dynamic_body(const JPH::ShapeRefC& shape,
                                   core::Vec3 pos,
                                   core::f32 mass,
                                   const BodyMaterialOptions& material) noexcept {
        if (!initialized || live_count_b >= max_b_bodies) return {};
        JPH::BodyCreationSettings bcs(
            shape, JPH::RVec3(pos.x, pos.y, pos.z), JPH::Quat::sIdentity(),
            JPH::EMotionType::Dynamic, ObjectLayers::kVisualOnly
        );
        bcs.mOverrideMassProperties       = JPH::EOverrideMassProperties::CalculateInertia;
        bcs.mMassPropertiesOverride.mMass = mass;
        bcs.mLinearDamping                = material.linear_damping;
        bcs.mAngularDamping               = material.angular_damping;
        bcs.mFriction                     = material.friction;
        bcs.mRestitution                  = material.restitution;

        const core::u32 gen = alloc_next_gen_b();
        if (gen == 0u) return {};

        JPH::BodyInterface& bi = system.GetBodyInterface();
        JPH::Body* body = bi.CreateBody(bcs);
        if (!body) return {};
        bi.AddBody(body->GetID(), JPH::EActivation::Activate);

        TrackedBodyB tb{};
        tb.jolt_id    = body->GetID();
        tb.generation = gen;
        tb.alive      = true;

        core::u32 slot = 0u;
        if (!free_body_slots.empty()) {
            slot = free_body_slots.back();
            free_body_slots.pop_back();
            bodies[slot] = tb;
        } else {
            if (bodies.size() >= static_cast<core::usize>(kLayerBHandleFlag - 1u)) {
                bi.RemoveBody(body->GetID());
                bi.DestroyBody(body->GetID());
                return {};
            }
            slot = static_cast<core::u32>(bodies.size());
            bodies.push_back(tb);
        }
        ++live_count_b;
        return BodyHandle{kLayerBHandleFlag | slot, gen};
    }

    bool remove_body(BodyHandle h) noexcept {
        TrackedBodyB* tb = resolve(h);
        if (!tb) return false;
        const core::u32 slot = h.index & ~kLayerBHandleFlag;
        const JPH::BodyID id = tb->jolt_id;
        JPH::BodyInterface& bi = system.GetBodyInterface();
        if (bi.IsAdded(id)) bi.RemoveBody(id);
        bi.DestroyBody(id);
        tb->alive   = false;
        tb->jolt_id = JPH::BodyID();
        if (live_count_b > 0u) --live_count_b;
        free_body_slots.push_back(slot);
        return true;
    }
};

// Zero-allocation stack-backed ordered ray collector for multi-layer vertical support queries (A009).
// Maintains the kCap smallest-fraction (highest-Y) hits deterministically regardless of BVH traversal order.
template <core::usize kCap>
class FixedOrderedRayCollector final : public JPH::CastRayCollector {
public:
    static bool hit_less(const JPH::RayCastResult& a, const JPH::RayCastResult& b) noexcept {
        if (a.mFraction != b.mFraction) return a.mFraction < b.mFraction;
        const core::u32 ai = a.mBodyID.GetIndexAndSequenceNumber();
        const core::u32 bi = b.mBodyID.GetIndexAndSequenceNumber();
        if (ai != bi) return ai < bi;
        return a.mSubShapeID2.GetValue() < b.mSubShapeID2.GetValue();
    }

    void AddHit(const JPH::RayCastResult& inResult) override {
        if (count_ == kCap && !hit_less(inResult, hits_[kCap - 1u])) {
            overflowed_ = true;
            return;
        }
        core::usize pos = count_;
        if (count_ < kCap) {
            ++count_;
        } else {
            overflowed_ = true;
            pos = kCap - 1u;
        }
        while (pos > 0u && hit_less(inResult, hits_[pos - 1u])) {
            hits_[pos] = hits_[pos - 1u];
            --pos;
        }
        hits_[pos] = inResult;
    }

    std::array<JPH::RayCastResult, kCap> hits_{};
    core::usize                          count_      = 0u;
    bool                                 overflowed_ = false;
};

struct TrackedChar {
    JPH::Ref<JPH::CharacterVirtual> cv;
    core::Vec3 desired_vel{};
    core::u32  generation  = 1;
    core::f32  radius      = 0.0f;
    core::f32  half_height = 0.0f;
    core::f32  max_slope   = 0.0f;
    core::f32  mass        = 0.0f;
    bool       alive       = true;
};

// Schema v4 FlatStateRecorder explicit LE header layout (88 bytes):
//   magic(4) + version(4) + tick(8) + layer_a_body_count(4) + char_count(4)
//   + nav_included(4) + nav_agent_count(4) + topology_hash(8)
//   + jolt_bytes(4) + char_bytes(4) + nav_bytes(4) + topo_bytes(4) + total_byte_len(8)
//   + payload_xxh3(8) + payload_fnv1a(8) + navmesh_hash_64(8) = 88 bytes
inline constexpr core::usize kPhysHeaderBytes    = 88;
// Optional canonical contact-state trailer appended inside topo_bytes when active Layer A contacts
// or pending removal separations exist. Absent in v0.3.0 v4 snapshots (backward compatible).
inline constexpr core::u32   kPhysTopoExtMagic     = 0x41454354u; // "AECT"
inline constexpr core::u32   kPhysTopoExtVersionV1 = 1u;
inline constexpr core::u32   kPhysTopoExtVersion   = 2u;
inline constexpr core::u32   kPhysV5ExtMagic       = 0x41455035u; // "AEP5"
inline constexpr core::u32   kPhysV5ExtVersion     = 1u;
inline constexpr core::usize kContactEventWireBytes = 73u;
inline constexpr core::usize kSensorEventWireBytes  = 33u;

} // namespace

void init_physics_runtime() noexcept {
    std::lock_guard<std::mutex> lock(g_jolt_init_mutex);
    if (g_jolt_ref_count == 0) {
        JPH::RegisterDefaultAllocator();
        JPH::Factory::sInstance = new JPH::Factory();
        JPH::RegisterTypes();
    }
    ++g_jolt_ref_count;
}

void shutdown_physics_runtime() noexcept {
    std::lock_guard<std::mutex> lock(g_jolt_init_mutex);
    if (g_jolt_ref_count <= 0) return;
    --g_jolt_ref_count;
    if (g_jolt_ref_count == 0) {
        JPH::UnregisterTypes();
        delete JPH::Factory::sInstance;
        JPH::Factory::sInstance = nullptr;
    }
}

struct PendingContactRemoval {
    JPH::BodyID b1;
    JPH::BodyID b2;
    core::u32   sub1 = 0u;
    core::u32   sub2 = 0u;
};

struct RawSensorSample {
    JPH::BodyID b1;
    JPH::BodyID b2;
    core::u32   sub1 = 0u;
    core::u32   sub2 = 0u;
    core::u8    kind = 0u; // 0 = Enter, 1 = Stay, 2 = Exit
};

inline constexpr core::usize kContactShardCount = 16u;

struct alignas(64) ContactShard {
    std::mutex                         mtx;
    std::vector<PhysicsContactEvent>   events;
    std::vector<PendingContactRemoval> removals;
    std::vector<RawSensorSample>       sensor_samples;
};

struct PhysicsWorld::Impl {
    class DeterministicContactListener final : public JPH::ContactListener {
    public:
        Impl* impl = nullptr;

        void OnContactAdded(const JPH::Body& inBody1, const JPH::Body& inBody2,
                            const JPH::ContactManifold& inManifold,
                            JPH::ContactSettings& ioSettings) override {
            if (impl != nullptr) {
                impl->record_contact_manifold(inBody1, inBody2, inManifold, ioSettings, true);
            }
        }

        void OnContactPersisted(const JPH::Body& inBody1, const JPH::Body& inBody2,
                                const JPH::ContactManifold& inManifold,
                                JPH::ContactSettings& ioSettings) override {
            if (impl != nullptr) {
                impl->record_contact_manifold(inBody1, inBody2, inManifold, ioSettings, false);
            }
        }

        void OnContactRemoved(const JPH::SubShapeIDPair& inSubShapePair) override {
            if (impl != nullptr) {
                impl->record_contact_removal(inSubShapePair);
            }
        }
    };

    PhysicsWorldConfig                cfg{};
    BPLayerInterfaceImpl              bp_interface{};
    ObjectVsBroadPhaseLayerFilterImpl obj_vs_bp_filter{};
    ObjectLayerPairFilterImpl         obj_pair_filter{};
    DeterministicContactListener      contact_listener{};

    std::unique_ptr<JPH::TempAllocatorImpl> temp_alloc;
    std::unique_ptr<JPH::JobSystem>         job_system;
    JPH::PhysicsSystem                      system;
    std::unique_ptr<VisualWorld>            visual;

    // Layer A authoritative body & character tracking (100% isolated from Layer B).
    std::vector<TrackedBody> bodies;
    std::vector<core::u32>   free_body_slots;
    std::vector<core::u32>   jolt_index_to_tracked;
    core::u32                next_jolt_body_index    = 0;
    std::vector<core::u32>   jolt_free_indices;
    std::vector<core::u8>    jolt_seq_numbers;
    std::vector<TrackedChar> chars;
    std::vector<core::u32>   free_char_slots;
    std::vector<TrackedJoint> joints;
    std::vector<core::u32>   free_joint_slots;
    std::vector<core::u32>   active_joint_order;
    core::u64                next_joint_seq          = 1u;
    core::u32                alive_joint_count       = 0u;
    core::u64                tick                    = 0;
    core::u32                next_gen                = 1;
    core::u64                next_visual_gen_b       = 1ULL;
    core::u32                layer_a_tracked_count   = 0;
    bool                     initialized             = false;
    bool                     owns_runtime_ref        = false;

    mutable core::u64              cached_topology_hash  = 0;
    mutable std::vector<core::u8>  cached_topology_bytes;
    mutable bool                   topology_dirty        = true;
    mutable bool                   topology_bytes_dirty  = true;
    core::u64                bound_navmesh_hash    = 0;
    core::f32                current_dt            = 1.0f / 60.0f;
    core::u32                last_step_errors      = StepErrorBits::kNone;
    mutable core::u64        invalid_handle_ops    = 0;

    struct ActiveContactKey {
        core::u32 body_a        = 0u;
        core::u32 body_b        = 0u;
        core::u64 sub_shape_key = 0u;

        [[nodiscard]] bool operator<(const ActiveContactKey& o) const noexcept {
            if (body_a != o.body_a) return body_a < o.body_a;
            if (body_b != o.body_b) return body_b < o.body_b;
            return sub_shape_key < o.sub_shape_key;
        }
    };

    struct ActiveSensorKey {
        core::u32 sensor_slot   = 0u;
        core::u32 other_slot    = 0u;
        core::u64 sub_shape_key = 0u;

        [[nodiscard]] bool operator<(const ActiveSensorKey& o) const noexcept {
            if (sensor_slot != o.sensor_slot) return sensor_slot < o.sensor_slot;
            if (other_slot != o.other_slot) return other_slot < o.other_slot;
            return sub_shape_key < o.sub_shape_key;
        }
    };

    std::array<ContactShard, kContactShardCount> contact_shards{};
    std::map<ActiveContactKey, PhysicsContactEvent> active_contacts;
    std::vector<PhysicsContactEvent>             pending_remove_separations;
    std::vector<PhysicsContactEvent>             merged_contacts;
    std::array<PhysicsContactEvent, kMaxContacts> contact_ring{};
    core::usize                                  contact_ring_count      = 0;
    core::usize                                  contact_total_count     = 0;
    core::usize                                  contact_discarded_count = 0;

    std::map<ActiveSensorKey, SensorEvent>       active_sensors;
    std::vector<SensorEvent>                     pending_sensor_exits;
    std::vector<SensorEvent>                     step_sensor_events;

    struct CharBackupSlot {
        core::Vec3            desired_vel{};
        std::vector<core::u8> cv_state;
    };
    std::vector<CharBackupSlot>                  char_backup_scratch;
    std::vector<core::u8>                        jolt_backup_scratch;

    core::u32 alloc_next_gen() noexcept {
        const core::u32 g = next_gen++;
        if (next_gen == 0u) next_gen = 1u;
        return g;
    }

    [[nodiscard]] const TrackedBody* resolve_body_a(BodyHandle h) const noexcept {
        if (!h.valid() || h.generation == 0u || h.is_visual_layer_b() || h.index >= bodies.size()) return nullptr;
        const TrackedBody& tb = bodies[h.index];
        if (!tb.alive || tb.generation != h.generation) return nullptr;
        return &tb;
    }

    [[nodiscard]] TrackedBody* resolve_body_a(BodyHandle h) noexcept {
        if (!h.valid() || h.generation == 0u || h.is_visual_layer_b() || h.index >= bodies.size()) return nullptr;
        TrackedBody& tb = bodies[h.index];
        if (!tb.alive || tb.generation != h.generation) return nullptr;
        return &tb;
    }

    [[nodiscard]] const TrackedBodyB* resolve_body_b(BodyHandle h) const noexcept {
        if (!visual) return nullptr;
        return visual->resolve(h);
    }

    [[nodiscard]] TrackedBodyB* resolve_body_b(BodyHandle h) noexcept {
        if (!visual) return nullptr;
        return visual->resolve(h);
    }

    [[nodiscard]] const TrackedChar* resolve_char(CharHandle ch) const noexcept {
        if (!ch.valid() || ch.generation == 0u || ch.index >= chars.size()) return nullptr;
        const TrackedChar& tc = chars[ch.index];
        if (!tc.alive || tc.generation != ch.generation) return nullptr;
        return &tc;
    }

    [[nodiscard]] TrackedChar* resolve_char(CharHandle ch) noexcept {
        if (!ch.valid() || ch.generation == 0u || ch.index >= chars.size()) return nullptr;
        TrackedChar& tc = chars[ch.index];
        if (!tc.alive || tc.generation != ch.generation) return nullptr;
        return &tc;
    }

    [[nodiscard]] const TrackedJoint* resolve_joint(JointHandle jh) const noexcept {
        if (!jh.valid() || jh.generation == 0u || jh.index >= joints.size()) return nullptr;
        const TrackedJoint& tj = joints[jh.index];
        if (!tj.alive || tj.generation != jh.generation || !tj.constraint) return nullptr;
        return &tj;
    }

    [[nodiscard]] TrackedJoint* resolve_joint(JointHandle jh) noexcept {
        if (!jh.valid() || jh.generation == 0u || jh.index >= joints.size()) return nullptr;
        TrackedJoint& tj = joints[jh.index];
        if (!tj.alive || tj.generation != jh.generation || !tj.constraint) return nullptr;
        return &tj;
    }

    [[nodiscard]] bool has_structural_v5_primitives() const noexcept {
        if (!joints.empty() || !free_joint_slots.empty() || next_joint_seq > 1u) return true;
        for (const auto& tb : bodies) {
            if (!tb.alive || !ObjectLayers::is_layer_a(tb.layer)) continue;
            if (tb.is_sensor != 0u) return true;
            if (tb.shape_kind == static_cast<core::u8>(TrackedShapeKind::Capsule)) return true;
            if (tb.shape_kind == static_cast<core::u8>(TrackedShapeKind::ConvexHull) && tb.is_static == 0u) return true;
        }
        return false;
    }

    [[nodiscard]] bool has_transient_sensor_queues() const noexcept {
        return !active_sensors.empty() || !pending_sensor_exits.empty() || !step_sensor_events.empty();
    }

    [[nodiscard]] bool has_v5_state() const noexcept {
        return has_structural_v5_primitives() || has_transient_sensor_queues();
    }

    void clear_all_joints_unlocked() noexcept {
        if (initialized) {
            for (core::usize k = active_joint_order.size(); k > 0u; --k) {
                const core::u32 jslot = active_joint_order[k - 1u];
                if (jslot < joints.size() && joints[jslot].constraint) {
                    system.RemoveConstraint(joints[jslot].constraint.GetPtr());
                }
            }
        }
        active_joint_order.clear();
        joints.clear();
        free_joint_slots.clear();
        alive_joint_count = 0u;
    }

    // Removes a joint while keeping Jolt's ConstraintManager::mConstraints strictly in
    // canonical creation_seq ASC order (eliminates ConstraintManager::Remove swap-and-pop drift).
    bool remove_joint_by_slot(core::u32 jslot) noexcept {
        if (jslot >= joints.size() || !joints[jslot].alive) return false;
        TrackedJoint& tj = joints[jslot];
        auto pos_it = std::find(active_joint_order.begin(), active_joint_order.end(), jslot);
        if (pos_it != active_joint_order.end()) {
            const core::usize pos = static_cast<core::usize>(pos_it - active_joint_order.begin());
            const core::usize end = active_joint_order.size();
            // Remove from back down to pos (zero swap-and-pop in Jolt), then re-add tail in creation_seq ASC order.
            for (core::usize k = end; k > pos; --k) {
                const core::u32 s = active_joint_order[k - 1u];
                if (s < joints.size() && joints[s].constraint) {
                    system.RemoveConstraint(joints[s].constraint.GetPtr());
                }
            }
            for (core::usize k = pos + 1u; k < end; ++k) {
                const core::u32 s = active_joint_order[k];
                if (s < joints.size() && joints[s].constraint) {
                    system.AddConstraint(joints[s].constraint.GetPtr());
                }
            }
            active_joint_order.erase(pos_it);
        } else if (tj.constraint) {
            system.RemoveConstraint(tj.constraint.GetPtr());
        }
        tj.constraint = nullptr;

        auto unlink = [&](core::u32 bslot) noexcept {
            if (bslot < bodies.size()) {
                auto& v = bodies[bslot].attached_joints;
                v.erase(std::remove(v.begin(), v.end(), jslot), v.end());
            }
        };
        unlink(tj.body_a_slot);
        unlink(tj.body_b_slot);

        tj.alive = false;
        if (alive_joint_count > 0u) --alive_joint_count;
        free_joint_slots.push_back(jslot);
        topology_dirty       = true;
        topology_bytes_dirty = true;
        return true;
    }

    [[nodiscard]] core::u32 count_layer_a_tracked_bodies() const noexcept {
        return layer_a_tracked_count;
    }

    [[nodiscard]] core::u32 count_alive_chars() const noexcept {
        core::u32 n = 0;
        for (const auto& tc : chars) {
            if (tc.alive) ++n;
        }
        return n;
    }

    [[nodiscard]] core::u32 find_tracked_index(JPH::BodyID id) const noexcept {
        const core::u32 jidx = id.GetIndex();
        if (jidx >= jolt_index_to_tracked.size()) return 0xFFFFFFFFu;
        const core::u32 tidx = jolt_index_to_tracked[jidx];
        if (tidx >= bodies.size()) return 0xFFFFFFFFu;
        if (!bodies[tidx].alive || bodies[tidx].jolt_id != id) return 0xFFFFFFFFu;
        return tidx;
    }

    [[nodiscard]] core::u32 available_layer_a_jolt_slots() const noexcept {
        const core::u32 fresh = (cfg.max_bodies > next_jolt_body_index)
            ? (cfg.max_bodies - next_jolt_body_index)
            : 0u;
        return fresh + static_cast<core::u32>(jolt_free_indices.size());
    }

    [[nodiscard]] JPH::Body* create_jolt_body_a(JPH::BodyInterface& bi,
                                                const JPH::BodyCreationSettings& bcs) noexcept {
        bool from_free = false;
        core::u32 idx  = 0u;
        core::u8 seq   = 1u;
        if (!jolt_free_indices.empty()) {
            from_free = true;
            idx = jolt_free_indices.back();
            const core::u8 prev_seq = jolt_seq_numbers[idx];
            seq = (prev_seq == 255u) ? 1u : static_cast<core::u8>(prev_seq + 1u);
        } else {
            if (next_jolt_body_index >= cfg.max_bodies ||
                next_jolt_body_index > JPH::BodyID::cMaxBodyIndex) {
                return nullptr;
            }
            idx = next_jolt_body_index;
            seq = 1u;
        }

        JPH::Body* body = bi.CreateBodyWithID(JPH::BodyID(idx, seq), bcs);
        if (!body) return nullptr;

        if (from_free) {
            jolt_free_indices.pop_back();
            jolt_seq_numbers[idx] = seq;
        } else {
            ++next_jolt_body_index;
            jolt_seq_numbers.push_back(seq);
        }
        return body;
    }

    void release_jolt_body_id_a(JPH::BodyID id) noexcept {
        jolt_free_indices.push_back(id.GetIndex());
    }

    void mirror_static_body_to_visual(core::u32 slot_a) noexcept {
        if (!visual || !visual->initialized || slot_a >= bodies.size()) return;
        const TrackedBody& tb = bodies[slot_a];
        if (!tb.alive || tb.is_static == 0u || tb.is_sensor != 0u || !ObjectLayers::is_layer_a(tb.layer)) return;
        if (slot_a >= visual->mirrored_static_ids.size()) {
            visual->mirrored_static_ids.resize(static_cast<core::usize>(slot_a) + 1u);
        }
        JPH::BodyInterface& bi_b = visual->system.GetBodyInterface();
        if (!visual->mirrored_static_ids[slot_a].IsInvalid()) {
            const JPH::BodyID old_id = visual->mirrored_static_ids[slot_a];
            if (bi_b.IsAdded(old_id)) bi_b.RemoveBody(old_id);
            bi_b.DestroyBody(old_id);
            visual->mirrored_static_ids[slot_a] = JPH::BodyID();
        }
        const auto& bi_a = system.GetBodyInterfaceNoLock();
        JPH::ShapeRefC shape = bi_a.GetShape(tb.jolt_id);
        if (!shape) return;
        JPH::RVec3 pos;
        JPH::Quat  rot;
        bi_a.GetPositionAndRotation(tb.jolt_id, pos, rot);
        JPH::BodyCreationSettings bcs(shape, pos, rot, JPH::EMotionType::Static, ObjectLayers::kStaticWorld);
        bcs.mFriction    = tb.friction;
        bcs.mRestitution = tb.restitution;
        JPH::Body* vb = bi_b.CreateBody(bcs);
        if (!vb) return;
        bi_b.AddBody(vb->GetID(), JPH::EActivation::DontActivate);
        visual->mirrored_static_ids[slot_a] = vb->GetID();
    }

    void unmirror_static_body_from_visual(core::u32 slot_a) noexcept {
        if (!visual || !visual->initialized || slot_a >= visual->mirrored_static_ids.size()) return;
        const JPH::BodyID old_id = visual->mirrored_static_ids[slot_a];
        if (old_id.IsInvalid()) return;
        JPH::BodyInterface& bi_b = visual->system.GetBodyInterface();
        if (bi_b.IsAdded(old_id)) bi_b.RemoveBody(old_id);
        bi_b.DestroyBody(old_id);
        visual->mirrored_static_ids[slot_a] = JPH::BodyID();
    }

    bool ensure_visual_world() noexcept {
        if (visual) return visual->initialized;
        auto vw = std::make_unique<VisualWorld>();
        if (!vw->init(cfg)) return false;
        vw->next_gen_b = (next_visual_gen_b == 0ULL) ? 1ULL : next_visual_gen_b;
        visual = std::move(vw);
        for (core::u32 i = 0u; i < bodies.size(); ++i) {
            if (bodies[i].alive && bodies[i].is_static != 0u && bodies[i].is_sensor == 0u &&
                ObjectLayers::is_layer_a(bodies[i].layer)) {
                mirror_static_body_to_visual(i);
            }
        }
        if (visual->system.GetNumBodies() > 0u) {
            visual->system.OptimizeBroadPhase();
        }
        return true;
    }

    core::u32 register_tracked_body(const TrackedBody& tb) noexcept {
        core::u32 idx = 0u;
        if (!free_body_slots.empty()) {
            idx = free_body_slots.back();
            free_body_slots.pop_back();
            bodies[idx] = tb;
        } else {
            idx = static_cast<core::u32>(bodies.size());
            bodies.push_back(tb);
        }
        const core::u32 jidx = tb.jolt_id.GetIndex();
        if (jidx >= jolt_index_to_tracked.size()) {
            jolt_index_to_tracked.resize(static_cast<core::usize>(jidx) + 64u, 0xFFFFFFFFu);
        }
        jolt_index_to_tracked[jidx] = idx;
        ++layer_a_tracked_count;
        topology_dirty       = true;
        topology_bytes_dirty = true;
        if (tb.is_static != 0u && tb.is_sensor == 0u && visual != nullptr) {
            mirror_static_body_to_visual(idx);
        }
        return idx;
    }

    core::u32 register_tracked_body_sequential(const TrackedBody& tb) noexcept {
        const core::u32 idx = static_cast<core::u32>(bodies.size());
        bodies.push_back(tb);
        const core::u32 jidx = tb.jolt_id.GetIndex();
        if (jidx >= jolt_index_to_tracked.size()) {
            jolt_index_to_tracked.resize(static_cast<core::usize>(jidx) + 64u, 0xFFFFFFFFu);
        }
        jolt_index_to_tracked[jidx] = idx;
        ++layer_a_tracked_count;
        return idx;
    }

    struct StagedBodyMetadata {
        core::u32 slot_idx              = 0u;
        core::f32 friction              = 0.0f;
        core::f32 restitution           = 0.0f;
        core::f32 linear_damping        = 0.0f;
        core::f32 angular_damping       = 0.0f;
        core::f32 characteristic_radius = 0.0f;
        core::f32 gravity_factor        = 1.0f;
        core::u32 entity_id             = 0u;
        core::u16 material_id           = 0u;
        core::u64 user_id               = 0u;
    };

    static void write_contact_event(core::LeWriter& w, const PhysicsContactEvent& ev) noexcept {
        w.write_u64(ev.sub_shape_key);
        w.write_u32(ev.body_a);
        w.write_u32(ev.body_b);
        w.write_u32(ev.entity_a);
        w.write_u32(ev.entity_b);
        w.write_u16(ev.material_a);
        w.write_u16(ev.material_b);
        w.write_u8(ev.kind);
        w.write_f32(ev.world_pos[0]);
        w.write_f32(ev.world_pos[1]);
        w.write_f32(ev.world_pos[2]);
        w.write_f32(ev.world_normal[0]);
        w.write_f32(ev.world_normal[1]);
        w.write_f32(ev.world_normal[2]);
        w.write_f32(ev.normal_impulse);
        w.write_f32(ev.normal_rel_speed);
        w.write_f32(ev.tangent_rel_speed);
        w.write_f32(ev.effective_mass);
        w.write_f32(ev.effective_radius);
    }

    static bool read_contact_event(core::LeReader& r, PhysicsContactEvent& ev) noexcept {
        ev = PhysicsContactEvent{};
        if (!r.read_u64(ev.sub_shape_key) ||
            !r.read_u32(ev.body_a) || !r.read_u32(ev.body_b) ||
            !r.read_u32(ev.entity_a) || !r.read_u32(ev.entity_b) ||
            !r.read_u16(ev.material_a) || !r.read_u16(ev.material_b) ||
            !r.read_u8(ev.kind) ||
            !r.read_f32(ev.world_pos[0]) || !r.read_f32(ev.world_pos[1]) || !r.read_f32(ev.world_pos[2]) ||
            !r.read_f32(ev.world_normal[0]) || !r.read_f32(ev.world_normal[1]) || !r.read_f32(ev.world_normal[2]) ||
            !r.read_f32(ev.normal_impulse) || !r.read_f32(ev.normal_rel_speed) ||
            !r.read_f32(ev.tangent_rel_speed) || !r.read_f32(ev.effective_mass) ||
            !r.read_f32(ev.effective_radius)) {
            return false;
        }
        if (ev.kind > static_cast<core::u8>(ContactKind::Separate)) return false;
        if (!core::is_finite_f32(ev.world_pos[0]) || !core::is_finite_f32(ev.world_pos[1]) ||
            !core::is_finite_f32(ev.world_pos[2]) || !core::is_finite_f32(ev.world_normal[0]) ||
            !core::is_finite_f32(ev.world_normal[1]) || !core::is_finite_f32(ev.world_normal[2]) ||
            !core::is_finite_f32(ev.normal_impulse) || !core::is_finite_f32(ev.normal_rel_speed) ||
            !core::is_finite_f32(ev.tangent_rel_speed) || !core::is_finite_f32(ev.effective_mass) ||
            !core::is_finite_f32(ev.effective_radius)) {
            return false;
        }
        return true;
    }

    struct StagedContactRing {
        std::vector<PhysicsContactEvent> events;
        core::usize                      total_count     = 0u;
        core::usize                      discarded_count = 0u;
    };

    static bool recompute_mesh_shape_hash(const std::vector<core::Vec3>& verts,
                                          const std::vector<core::u32>& indices,
                                          core::u64& out_hash) noexcept {
        if (verts.size() < 3u || indices.size() < 3u || (indices.size() % 3u) != 0u) return false;
        std::vector<core::u8> hash_buf;
        hash_buf.reserve(verts.size() * 12u + indices.size() * 4u + 16u);
        core::LeWriter hw(hash_buf);
        hw.write_u32(static_cast<core::u32>(verts.size()));
        hw.write_u32(static_cast<core::u32>(indices.size()));
        for (const auto& v : verts) {
            if (!core::is_finite_f32(v.x) || !core::is_finite_f32(v.y) || !core::is_finite_f32(v.z)) {
                return false;
            }
            hw.write_f32(v.x);
            hw.write_f32(v.y);
            hw.write_f32(v.z);
        }
        for (core::u32 idx : indices) {
            if (idx >= verts.size()) return false;
            hw.write_u32(idx);
        }
        out_hash = core::xxh3_64(hash_buf.data(), hash_buf.size(), 0x4D455348534850ULL);
        return true;
    }

    static bool recompute_hull_shape_hash(const std::vector<core::Vec3>& points,
                                          core::u64& out_hash) noexcept {
        if (points.size() < 4u) return false;
        std::vector<core::u8> hash_buf;
        hash_buf.reserve(points.size() * 12u + 16u);
        core::LeWriter hw(hash_buf);
        hw.write_u32(static_cast<core::u32>(points.size()));
        for (const auto& p : points) {
            if (!core::is_finite_f32(p.x) || !core::is_finite_f32(p.y) || !core::is_finite_f32(p.z)) {
                return false;
            }
            hw.write_f32(p.x);
            hw.write_f32(p.y);
            hw.write_f32(p.z);
        }
        out_hash = core::xxh3_64(hash_buf.data(), hash_buf.size(), 0x48554C4C534850ULL);
        return true;
    }

    static bool recompute_v5_hull_shape_hash(const std::vector<core::Vec3>& points,
                                             core::f32 convex_radius,
                                             core::u64& out_hash) noexcept {
        if (points.size() < 4u || !core::is_finite_f32(convex_radius) || convex_radius < 0.0f) {
            return false;
        }
        std::vector<core::u8> hash_buf;
        hash_buf.reserve(points.size() * 12u + 16u);
        core::LeWriter hw(hash_buf);
        hw.write_u32(static_cast<core::u32>(points.size()));
        hw.write_f32(convex_radius);
        for (const auto& p : points) {
            if (!core::is_finite_f32(p.x) || !core::is_finite_f32(p.y) || !core::is_finite_f32(p.z)) {
                return false;
            }
            hw.write_f32(p.x);
            hw.write_f32(p.y);
            hw.write_f32(p.z);
        }
        out_hash = core::xxh3_64(hash_buf.data(), hash_buf.size(), 0x48554C4C534850ULL);
        return true;
    }

    static bool recompute_heightfield_shape_hash(core::u32 grid_w, core::u32 grid_h,
                                                 const core::Vec3& scale, const core::Vec3& offset,
                                                 const std::vector<core::f32>& samples,
                                                 core::u64& out_hash) noexcept {
        if (grid_w < 2u || grid_h < 2u ||
            samples.size() != static_cast<core::u64>(grid_w) * grid_h) {
            return false;
        }
        if (!core::is_finite_f32(scale.x) || !core::is_finite_f32(scale.y) || !core::is_finite_f32(scale.z) ||
            scale.x <= 1e-6f || scale.y <= 1e-6f || scale.z <= 1e-6f ||
            !core::is_finite_f32(offset.x) || !core::is_finite_f32(offset.y) || !core::is_finite_f32(offset.z)) {
            return false;
        }
        std::vector<core::u8> hash_buf;
        hash_buf.reserve(samples.size() * 4u + 32u);
        core::LeWriter hw(hash_buf);
        hw.write_u32(grid_w);
        hw.write_u32(grid_h);
        hw.write_f32(scale.x); hw.write_f32(scale.y); hw.write_f32(scale.z);
        hw.write_f32(offset.x); hw.write_f32(offset.y); hw.write_f32(offset.z);
        for (core::f32 h : samples) {
            if (!core::is_finite_f32(h)) return false;
            hw.write_f32(h);
        }
        out_hash = core::xxh3_64(hash_buf.data(), hash_buf.size(), 0x484649454C4453ULL);
        return true;
    }

    void append_contact_extension(std::vector<core::u8>& out_buf) const noexcept {
        if (active_contacts.empty() && pending_remove_separations.empty() &&
            contact_ring_count == 0u && contact_total_count == 0u && contact_discarded_count == 0u) {
            return;
        }
        core::LeWriter w(out_buf);
        w.write_u32(kPhysTopoExtMagic);
        w.write_u32(kPhysTopoExtVersion);
        w.write_u32(static_cast<core::u32>(active_contacts.size()));
        for (const auto& kv : active_contacts) {
            write_contact_event(w, kv.second);
        }
        std::vector<PhysicsContactEvent> sorted_pending = pending_remove_separations;
        std::sort(sorted_pending.begin(), sorted_pending.end(), contact_event_less);
        w.write_u32(static_cast<core::u32>(sorted_pending.size()));
        for (const auto& ev : sorted_pending) {
            write_contact_event(w, ev);
        }
        w.write_u32(static_cast<core::u32>(contact_ring_count));
        w.write_u64(static_cast<core::u64>(contact_total_count));
        w.write_u64(static_cast<core::u64>(contact_discarded_count));
        for (core::usize i = 0u; i < contact_ring_count; ++i) {
            write_contact_event(w, contact_ring[i]);
        }
    }

    struct StagedJointMotor {
        core::u32      slot_idx        = 0u;
        JointMotorMode mode            = JointMotorMode::Off;
        core::f32      target_velocity = 0.0f;
        core::f32      target_position = 0.0f;
    };

    struct StagedV5Extension {
        struct BodyV5Meta {
            core::u32 slot_idx      = 0u;
            core::u8  is_sensor     = 0u;
            core::f32 convex_radius = 0.0f;
        };
        std::vector<BodyV5Meta>                body_meta;
        core::u64                              next_joint_seq = 1u;
        std::vector<core::u32>                 free_joint_slots;
        std::vector<TrackedJoint>              joints;
        std::map<ActiveSensorKey, SensorEvent> active_sensors;
        std::vector<SensorEvent>               pending_sensor_exits;
        std::vector<SensorEvent>               step_sensor_events;
    };

    static bool sensor_event_less(const SensorEvent& a, const SensorEvent& b) noexcept {
        if (a.sensor.index != b.sensor.index) return a.sensor.index < b.sensor.index;
        if (a.sensor.generation != b.sensor.generation) return a.sensor.generation < b.sensor.generation;
        if (a.other.index != b.other.index) return a.other.index < b.other.index;
        if (a.other.generation != b.other.generation) return a.other.generation < b.other.generation;
        if (a.kind != b.kind) return static_cast<core::u8>(a.kind) < static_cast<core::u8>(b.kind);
        return a.sub_shape_key < b.sub_shape_key;
    }

    static void write_sensor_event(core::LeWriter& w, const SensorEvent& ev) noexcept {
        w.write_u32(ev.sensor.index);
        w.write_u32(ev.sensor.generation);
        w.write_u32(ev.other.index);
        w.write_u32(ev.other.generation);
        w.write_u32(ev.sensor_entity);
        w.write_u32(ev.other_entity);
        w.write_u64(ev.sub_shape_key);
        w.write_u8(static_cast<core::u8>(ev.kind));
    }

    static bool read_sensor_event(core::LeReader& r, SensorEvent& ev) noexcept {
        ev = SensorEvent{};
        core::u8 kind_u8 = 0u;
        if (!r.read_u32(ev.sensor.index) || !r.read_u32(ev.sensor.generation) ||
            !r.read_u32(ev.other.index) || !r.read_u32(ev.other.generation) ||
            !r.read_u32(ev.sensor_entity) || !r.read_u32(ev.other_entity) ||
            !r.read_u64(ev.sub_shape_key) || !r.read_u8(kind_u8)) {
            return false;
        }
        if (kind_u8 > static_cast<core::u8>(SensorEventKind::Exit)) return false;
        ev.kind = static_cast<SensorEventKind>(kind_u8);
        return true;
    }

    static void write_joint_desc(core::LeWriter& w, const JointDesc& d) noexcept {
        w.write_u8(static_cast<core::u8>(d.kind));
        w.write_u8(static_cast<core::u8>(d.space));
        w.write_u8(d.auto_detect_point);
        w.write_u8(d.has_limits);
        w.write_u32(d.body_a.index);
        w.write_u32(d.body_a.generation);
        w.write_u32(d.body_b.index);
        w.write_u32(d.body_b.generation);
        w.write_f32(d.anchor_a.x); w.write_f32(d.anchor_a.y); w.write_f32(d.anchor_a.z);
        w.write_f32(d.anchor_b.x); w.write_f32(d.anchor_b.y); w.write_f32(d.anchor_b.z);
        w.write_f32(d.axis_a.x);   w.write_f32(d.axis_a.y);   w.write_f32(d.axis_a.z);
        w.write_f32(d.normal_a.x); w.write_f32(d.normal_a.y); w.write_f32(d.normal_a.z);
        w.write_f32(d.axis_b.x);   w.write_f32(d.axis_b.y);   w.write_f32(d.axis_b.z);
        w.write_f32(d.normal_b.x); w.write_f32(d.normal_b.y); w.write_f32(d.normal_b.z);
        w.write_f32(d.limits_min);
        w.write_f32(d.limits_max);
        w.write_f32(d.max_friction);
        w.write_u8(static_cast<core::u8>(d.limits_spring.mode));
        w.write_f32(d.limits_spring.frequency_or_stiffness);
        w.write_f32(d.limits_spring.damping);
        w.write_u8(static_cast<core::u8>(d.motor.spring.mode));
        w.write_f32(d.motor.spring.frequency_or_stiffness);
        w.write_f32(d.motor.spring.damping);
        w.write_f32(d.motor.min_force_limit);
        w.write_f32(d.motor.max_force_limit);
        w.write_f32(d.motor.min_torque_limit);
        w.write_f32(d.motor.max_torque_limit);
        w.write_u8(static_cast<core::u8>(d.motor.mode));
        w.write_f32(d.motor.target_velocity);
        w.write_f32(d.motor.target_position);
    }

    static bool read_joint_desc(core::LeReader& r, JointDesc& d) noexcept {
        d = JointDesc{};
        core::u8 kind_u8 = 0u, space_u8 = 0u, ls_mode = 0u, ms_mode = 0u, m_mode = 0u;
        if (!r.read_u8(kind_u8) || !r.read_u8(space_u8) ||
            !r.read_u8(d.auto_detect_point) || !r.read_u8(d.has_limits) ||
            !r.read_u32(d.body_a.index) || !r.read_u32(d.body_a.generation) ||
            !r.read_u32(d.body_b.index) || !r.read_u32(d.body_b.generation) ||
            !r.read_f32(d.anchor_a.x) || !r.read_f32(d.anchor_a.y) || !r.read_f32(d.anchor_a.z) ||
            !r.read_f32(d.anchor_b.x) || !r.read_f32(d.anchor_b.y) || !r.read_f32(d.anchor_b.z) ||
            !r.read_f32(d.axis_a.x)   || !r.read_f32(d.axis_a.y)   || !r.read_f32(d.axis_a.z) ||
            !r.read_f32(d.normal_a.x) || !r.read_f32(d.normal_a.y) || !r.read_f32(d.normal_a.z) ||
            !r.read_f32(d.axis_b.x)   || !r.read_f32(d.axis_b.y)   || !r.read_f32(d.axis_b.z) ||
            !r.read_f32(d.normal_b.x) || !r.read_f32(d.normal_b.y) || !r.read_f32(d.normal_b.z) ||
            !r.read_f32(d.limits_min) || !r.read_f32(d.limits_max) || !r.read_f32(d.max_friction) ||
            !r.read_u8(ls_mode) || !r.read_f32(d.limits_spring.frequency_or_stiffness) ||
            !r.read_f32(d.limits_spring.damping) ||
            !r.read_u8(ms_mode) || !r.read_f32(d.motor.spring.frequency_or_stiffness) ||
            !r.read_f32(d.motor.spring.damping) ||
            !r.read_f32(d.motor.min_force_limit) || !r.read_f32(d.motor.max_force_limit) ||
            !r.read_f32(d.motor.min_torque_limit) || !r.read_f32(d.motor.max_torque_limit) ||
            !r.read_u8(m_mode) || !r.read_f32(d.motor.target_velocity) ||
            !r.read_f32(d.motor.target_position)) {
            return false;
        }
        d.kind               = static_cast<JointKind>(kind_u8);
        d.space              = static_cast<JointSpace>(space_u8);
        d.limits_spring.mode = static_cast<JointSpringMode>(ls_mode);
        d.motor.spring.mode  = static_cast<JointSpringMode>(ms_mode);
        d.motor.mode         = static_cast<JointMotorMode>(m_mode);
        return validate_joint_desc(d);
    }

    static bool joint_desc_immutable_equal(const JointDesc& a, const JointDesc& b) noexcept {
        auto f_eq = [](core::f32 x, core::f32 y) noexcept {
            return core::f32_to_bits(core::canonical_zero(x)) == core::f32_to_bits(core::canonical_zero(y));
        };
        auto v3_eq = [&](const core::Vec3& u, const core::Vec3& v) noexcept {
            return f_eq(u.x, v.x) && f_eq(u.y, v.y) && f_eq(u.z, v.z);
        };
        return a.kind == b.kind &&
               a.space == b.space &&
               a.auto_detect_point == b.auto_detect_point &&
               a.has_limits == b.has_limits &&
               a.body_a.index == b.body_a.index && a.body_a.generation == b.body_a.generation &&
               a.body_b.index == b.body_b.index && a.body_b.generation == b.body_b.generation &&
               v3_eq(a.anchor_a, b.anchor_a) && v3_eq(a.anchor_b, b.anchor_b) &&
               v3_eq(a.axis_a, b.axis_a) && v3_eq(a.normal_a, b.normal_a) &&
               v3_eq(a.axis_b, b.axis_b) && v3_eq(a.normal_b, b.normal_b) &&
               f_eq(a.limits_min, b.limits_min) &&
               f_eq(a.limits_max, b.limits_max) &&
               f_eq(a.max_friction, b.max_friction) &&
               a.limits_spring.mode == b.limits_spring.mode &&
               f_eq(a.limits_spring.frequency_or_stiffness, b.limits_spring.frequency_or_stiffness) &&
               f_eq(a.limits_spring.damping, b.limits_spring.damping) &&
               a.motor.spring.mode == b.motor.spring.mode &&
               f_eq(a.motor.spring.frequency_or_stiffness, b.motor.spring.frequency_or_stiffness) &&
               f_eq(a.motor.spring.damping, b.motor.spring.damping) &&
               f_eq(a.motor.min_force_limit, b.motor.min_force_limit) &&
               f_eq(a.motor.max_force_limit, b.motor.max_force_limit) &&
               f_eq(a.motor.min_torque_limit, b.motor.min_torque_limit) &&
               f_eq(a.motor.max_torque_limit, b.motor.max_torque_limit);
    }

    static bool body_requires_v5_meta(const TrackedBody& tb) noexcept {
        return tb.alive && ObjectLayers::is_layer_a(tb.layer) &&
               (tb.is_sensor != 0u ||
                tb.shape_kind == static_cast<core::u8>(TrackedShapeKind::Capsule) ||
                (tb.shape_kind == static_cast<core::u8>(TrackedShapeKind::ConvexHull) && tb.is_static == 0u));
    }

    void append_v5_extension(std::vector<core::u8>& out_buf) const noexcept {
        core::LeWriter w(out_buf);
        w.write_u32(kPhysV5ExtMagic);
        w.write_u32(kPhysV5ExtVersion);

        // 1. Sparse per-body v5 flags (sensors, dynamic convex hulls, capsules)
        core::u32 v5_body_cnt = 0u;
        for (const auto& tb : bodies) {
            if (body_requires_v5_meta(tb)) ++v5_body_cnt;
        }
        w.write_u32(v5_body_cnt);
        for (core::u32 i = 0u; i < bodies.size(); ++i) {
            const auto& tb = bodies[i];
            if (body_requires_v5_meta(tb)) {
                w.write_u32(i);
                w.write_u8(tb.is_sensor);
                w.write_f32(tb.convex_radius);
            }
        }

        // 2. Joint allocator state + active joints serialized in canonical creation_seq ASC order
        w.write_u64(next_joint_seq);
        w.write_u32(static_cast<core::u32>(free_joint_slots.size()));
        for (core::u32 s : free_joint_slots) w.write_u32(s);
        w.write_u32(static_cast<core::u32>(joints.size()));
        for (const auto& tj : joints) {
            w.write_u8(tj.alive ? 1u : 0u);
            w.write_u32(tj.generation);
        }
        std::vector<core::u32> sorted_live_joints;
        sorted_live_joints.reserve(alive_joint_count);
        for (core::u32 i = 0u; i < joints.size(); ++i) {
            if (joints[i].alive) sorted_live_joints.push_back(i);
        }
        std::sort(sorted_live_joints.begin(), sorted_live_joints.end(), [&](core::u32 a, core::u32 b) noexcept {
            return joints[a].creation_seq < joints[b].creation_seq;
        });
        w.write_u32(static_cast<core::u32>(sorted_live_joints.size()));
        for (core::u32 jslot : sorted_live_joints) {
            const TrackedJoint& tj = joints[jslot];
            w.write_u32(jslot);
            w.write_u64(tj.creation_seq);
            w.write_u32(tj.body_a_slot);
            w.write_u32(tj.body_b_slot);
            w.write_f32(tj.body_a_join_pos.x); w.write_f32(tj.body_a_join_pos.y); w.write_f32(tj.body_a_join_pos.z);
            w.write_f32(tj.body_a_join_rot.x); w.write_f32(tj.body_a_join_rot.y);
            w.write_f32(tj.body_a_join_rot.z); w.write_f32(tj.body_a_join_rot.w);
            w.write_f32(tj.body_b_join_pos.x); w.write_f32(tj.body_b_join_pos.y); w.write_f32(tj.body_b_join_pos.z);
            w.write_f32(tj.body_b_join_rot.x); w.write_f32(tj.body_b_join_rot.y);
            w.write_f32(tj.body_b_join_rot.z); w.write_f32(tj.body_b_join_rot.w);
            write_joint_desc(w, tj.desc);
        }

        // 3. Canonical sorted active sensor-overlap pair set
        w.write_u32(static_cast<core::u32>(active_sensors.size()));
        for (const auto& kv : active_sensors) {
            write_sensor_event(w, kv.second);
        }

        // 4. Canonical sorted pending sensor removal exits
        std::vector<SensorEvent> sorted_exits = pending_sensor_exits;
        std::sort(sorted_exits.begin(), sorted_exits.end(), sensor_event_less);
        w.write_u32(static_cast<core::u32>(sorted_exits.size()));
        for (const auto& ev : sorted_exits) {
            write_sensor_event(w, ev);
        }

        // 5. Canonical sorted unpolled step sensor events
        std::vector<SensorEvent> sorted_step_events = step_sensor_events;
        std::sort(sorted_step_events.begin(), sorted_step_events.end(), sensor_event_less);
        w.write_u32(static_cast<core::u32>(sorted_step_events.size()));
        for (const auto& ev : sorted_step_events) {
            write_sensor_event(w, ev);
        }
    }

    static bool read_topo_extensions(
        core::LeReader& tr,
        core::u32 snap_version,
        core::u32 max_bodies_limit,
        const std::vector<TrackedBody>& target_bodies,
        std::map<ActiveContactKey, PhysicsContactEvent>& out_active_contacts,
        std::vector<PhysicsContactEvent>& out_pending_seps,
        StagedContactRing& out_ring,
        StagedV5Extension& out_v5) noexcept {
        out_active_contacts.clear();
        out_pending_seps.clear();
        out_ring = StagedContactRing{};
        out_v5   = StagedV5Extension{};

        bool have_magic = false;
        core::u32 next_magic = 0u;
        if (tr.remaining() > 0u) {
            if (!tr.read_u32(next_magic)) return false;
            have_magic = true;
        }

        // Optional AECT contact trailer (v1 or v2 with contact ring)
        if (have_magic && next_magic == kPhysTopoExtMagic) {
            core::u32 ext_ver = 0u, active_cnt = 0u, pending_cnt = 0u;
            if (!tr.read_u32(ext_ver) ||
                (ext_ver != kPhysTopoExtVersionV1 && ext_ver != kPhysTopoExtVersion)) {
                return false;
            }
            if (!tr.read_u32(active_cnt)) return false;
            if (static_cast<core::usize>(active_cnt) > tr.remaining() / kContactEventWireBytes) return false;

            bool has_prev_key = false;
            ActiveContactKey prev_key{};
            for (core::u32 i = 0u; i < active_cnt; ++i) {
                PhysicsContactEvent ev{};
                if (!read_contact_event(tr, ev)) return false;
                if (ev.body_a >= ev.body_b ||
                    ev.body_a >= target_bodies.size() || ev.body_b >= target_bodies.size() ||
                    !target_bodies[ev.body_a].alive || !target_bodies[ev.body_b].alive ||
                    !ObjectLayers::is_layer_a(target_bodies[ev.body_a].layer) ||
                    !ObjectLayers::is_layer_a(target_bodies[ev.body_b].layer) ||
                    target_bodies[ev.body_a].layer == ObjectLayers::kGameplaySensor ||
                    target_bodies[ev.body_b].layer == ObjectLayers::kGameplaySensor ||
                    target_bodies[ev.body_a].is_sensor != 0u ||
                    target_bodies[ev.body_b].is_sensor != 0u) {
                    return false;
                }
                const ActiveContactKey key{ev.body_a, ev.body_b, ev.sub_shape_key};
                if (has_prev_key && !(prev_key < key)) return false;
                prev_key = key;
                has_prev_key = true;
                out_active_contacts.emplace(key, ev);
            }

            if (!tr.read_u32(pending_cnt)) return false;
            if (static_cast<core::usize>(pending_cnt) > tr.remaining() / kContactEventWireBytes) return false;
            out_pending_seps.reserve(pending_cnt);
            for (core::u32 i = 0u; i < pending_cnt; ++i) {
                PhysicsContactEvent ev{};
                if (!read_contact_event(tr, ev)) return false;
                if (ev.kind != static_cast<core::u8>(ContactKind::Separate) ||
                    ev.body_a >= ev.body_b ||
                    ev.body_a >= target_bodies.size() || ev.body_b >= target_bodies.size()) {
                    return false;
                }
                out_pending_seps.push_back(ev);
            }

            if (ext_ver == kPhysTopoExtVersion) {
                core::u32 ring_cnt = 0u;
                core::u64 total_cnt = 0ULL, disc_cnt = 0ULL;
                if (!tr.read_u32(ring_cnt) || !tr.read_u64(total_cnt) || !tr.read_u64(disc_cnt)) {
                    return false;
                }
                if (ring_cnt > kMaxContacts ||
                    static_cast<core::usize>(ring_cnt) > tr.remaining() / kContactEventWireBytes ||
                    disc_cnt > total_cnt ||
                    static_cast<core::u64>(ring_cnt) > total_cnt - disc_cnt) {
                    return false;
                }
                out_ring.events.reserve(ring_cnt);
                for (core::u32 i = 0u; i < ring_cnt; ++i) {
                    PhysicsContactEvent ev{};
                    if (!read_contact_event(tr, ev)) return false;
                    if (ev.body_a >= ev.body_b ||
                        ev.body_a >= target_bodies.size() || ev.body_b >= target_bodies.size()) {
                        return false;
                    }
                    out_ring.events.push_back(ev);
                }
                out_ring.total_count     = static_cast<core::usize>(total_cnt);
                out_ring.discarded_count = static_cast<core::usize>(disc_cnt);
            }

            have_magic = false;
            if (tr.remaining() > 0u) {
                if (!tr.read_u32(next_magic)) return false;
                have_magic = true;
            }
        }

        if (snap_version == kPhysicsSnapVersion) {
            return !have_magic && tr.remaining() == 0u;
        }
        if (snap_version != kPhysicsSnapVersionV5) return false;
        if (!have_magic || next_magic != kPhysV5ExtMagic) return false;

        core::u32 v5_ver = 0u;
        if (!tr.read_u32(v5_ver) || v5_ver != kPhysV5ExtVersion) return false;

        // 1. Per-body v5 metadata (reject duplicates, non-Layer-A slots, or sensor/layer mismatch)
        core::u32 v5_body_cnt = 0u;
        if (!tr.read_u32(v5_body_cnt) || v5_body_cnt > target_bodies.size()) return false;
        out_v5.body_meta.reserve(v5_body_cnt);
        std::vector<core::u8> seen_v5_body(target_bodies.size(), 0u);
        for (core::u32 i = 0u; i < v5_body_cnt; ++i) {
            StagedV5Extension::BodyV5Meta bm{};
            if (!tr.read_u32(bm.slot_idx) || !tr.read_u8(bm.is_sensor) || !tr.read_f32(bm.convex_radius)) {
                return false;
            }
            if (bm.slot_idx >= target_bodies.size() || seen_v5_body[bm.slot_idx] != 0u ||
                !target_bodies[bm.slot_idx].alive ||
                !ObjectLayers::is_layer_a(target_bodies[bm.slot_idx].layer) ||
                !core::is_finite_f32(bm.convex_radius) || bm.convex_radius < 0.0f || bm.is_sensor > 1u ||
                (bm.is_sensor != 0u) != (target_bodies[bm.slot_idx].layer == ObjectLayers::kGameplaySensor)) {
                return false;
            }
            seen_v5_body[bm.slot_idx] = 1u;
            out_v5.body_meta.push_back(bm);
        }

        // 2. Joint allocator + joints in canonical creation_seq ASC order
        const core::u64 max_joint_slots = static_cast<core::u64>(max_bodies_limit) * 4ULL;
        core::u32 free_j_cnt = 0u, joint_slot_cnt = 0u, live_j_cnt = 0u;
        if (!tr.read_u64(out_v5.next_joint_seq) || out_v5.next_joint_seq == 0u) return false;
        if (!tr.read_u32(free_j_cnt) || static_cast<core::u64>(free_j_cnt) > max_joint_slots) return false;
        if (static_cast<core::u64>(free_j_cnt) * 4ULL > tr.remaining()) return false;
        out_v5.free_joint_slots.resize(free_j_cnt);
        for (core::u32 i = 0u; i < free_j_cnt; ++i) {
            if (!tr.read_u32(out_v5.free_joint_slots[i])) return false;
        }
        if (!tr.read_u32(joint_slot_cnt) || static_cast<core::u64>(joint_slot_cnt) > max_joint_slots) return false;
        if (static_cast<core::u64>(joint_slot_cnt) * 5ULL > tr.remaining()) return false;
        out_v5.joints.resize(joint_slot_cnt);
        core::u32 expected_live_j = 0u;
        for (core::u32 i = 0u; i < joint_slot_cnt; ++i) {
            core::u8 alive_u8 = 0u;
            core::u32 gen = 0u;
            if (!tr.read_u8(alive_u8) || !tr.read_u32(gen) || alive_u8 > 1u) return false;
            out_v5.joints[i].alive      = (alive_u8 != 0u);
            out_v5.joints[i].generation = gen;
            if (alive_u8 != 0u) ++expected_live_j;
        }
        if (!tr.read_u32(live_j_cnt) || live_j_cnt != expected_live_j) return false;

        std::vector<core::u8> seen_live_j(joint_slot_cnt, 0u);
        core::u64 prev_seq = 0u;
        for (core::u32 k = 0u; k < live_j_cnt; ++k) {
            core::u32 jslot = 0u;
            if (!tr.read_u32(jslot) || jslot >= joint_slot_cnt ||
                !out_v5.joints[jslot].alive || seen_live_j[jslot] != 0u) {
                return false;
            }
            seen_live_j[jslot] = 1u;
            TrackedJoint& tj = out_v5.joints[jslot];
            if (!tr.read_u64(tj.creation_seq) ||
                !tr.read_u32(tj.body_a_slot) || !tr.read_u32(tj.body_b_slot) ||
                !tr.read_f32(tj.body_a_join_pos.x) || !tr.read_f32(tj.body_a_join_pos.y) || !tr.read_f32(tj.body_a_join_pos.z) ||
                !tr.read_f32(tj.body_a_join_rot.x) || !tr.read_f32(tj.body_a_join_rot.y) ||
                !tr.read_f32(tj.body_a_join_rot.z) || !tr.read_f32(tj.body_a_join_rot.w) ||
                !tr.read_f32(tj.body_b_join_pos.x) || !tr.read_f32(tj.body_b_join_pos.y) || !tr.read_f32(tj.body_b_join_pos.z) ||
                !tr.read_f32(tj.body_b_join_rot.x) || !tr.read_f32(tj.body_b_join_rot.y) ||
                !tr.read_f32(tj.body_b_join_rot.z) || !tr.read_f32(tj.body_b_join_rot.w) ||
                !read_joint_desc(tr, tj.desc)) {
                return false;
            }
            if (tj.creation_seq == 0u || tj.creation_seq <= prev_seq || tj.creation_seq >= out_v5.next_joint_seq) {
                return false;
            }
            prev_seq = tj.creation_seq;
            if (tj.body_a_slot >= target_bodies.size() || tj.body_b_slot >= target_bodies.size() ||
                tj.body_a_slot == tj.body_b_slot ||
                !target_bodies[tj.body_a_slot].alive || !target_bodies[tj.body_b_slot].alive ||
                !ObjectLayers::is_layer_a(target_bodies[tj.body_a_slot].layer) ||
                !ObjectLayers::is_layer_a(target_bodies[tj.body_b_slot].layer) ||
                !finite_vec3(tj.body_a_join_pos) || !finite_vec3(tj.body_b_join_pos)) {
                return false;
            }
            JPH::Quat qa_chk, qb_chk;
            if (!try_to_jph_unit_quat_exact(tj.body_a_join_rot, qa_chk) ||
                !try_to_jph_unit_quat_exact(tj.body_b_join_rot, qb_chk)) {
                return false;
            }
            tj.body_a_join_pos = canonicalize_vec3(tj.body_a_join_pos);
            tj.body_a_join_rot = canonicalize_quat(tj.body_a_join_rot);
            tj.body_b_join_pos = canonicalize_vec3(tj.body_b_join_pos);
            tj.body_b_join_rot = canonicalize_quat(tj.body_b_join_rot);
        }
        // Validate free_joint_slots have no duplicates and point to dead slots
        std::vector<core::u8> seen_free_j(joint_slot_cnt, 0u);
        for (core::u32 s : out_v5.free_joint_slots) {
            if (s >= joint_slot_cnt || out_v5.joints[s].alive || seen_free_j[s] != 0u) return false;
            seen_free_j[s] = 1u;
        }

        auto slot_is_sensor = [&](core::u32 slot) noexcept -> bool {
            return slot < target_bodies.size() &&
                   target_bodies[slot].alive &&
                   target_bodies[slot].layer == ObjectLayers::kGameplaySensor;
        };

        // 3. Active sensor overlaps (strictly canonical ascending order; endpoint 1 sensor, endpoint 2 non-sensor)
        core::u32 as_cnt = 0u;
        if (!tr.read_u32(as_cnt)) return false;
        if (static_cast<core::usize>(as_cnt) > tr.remaining() / kSensorEventWireBytes) return false;
        bool has_prev_skey = false;
        ActiveSensorKey prev_skey{};
        for (core::u32 i = 0u; i < as_cnt; ++i) {
            SensorEvent ev{};
            if (!read_sensor_event(tr, ev)) return false;
            if ((ev.kind != SensorEventKind::Enter && ev.kind != SensorEventKind::Stay) ||
                ev.sensor.index >= target_bodies.size() || ev.other.index >= target_bodies.size() ||
                ev.sensor.index == ev.other.index ||
                ev.sensor.generation == 0u || ev.other.generation == 0u ||
                !target_bodies[ev.sensor.index].alive || !target_bodies[ev.other.index].alive ||
                !ObjectLayers::is_layer_a(target_bodies[ev.sensor.index].layer) ||
                !ObjectLayers::is_layer_a(target_bodies[ev.other.index].layer) ||
                ev.sensor.generation != target_bodies[ev.sensor.index].generation ||
                ev.other.generation != target_bodies[ev.other.index].generation ||
                !slot_is_sensor(ev.sensor.index) || slot_is_sensor(ev.other.index)) {
                return false;
            }
            const ActiveSensorKey sk{ev.sensor.index, ev.other.index, ev.sub_shape_key};
            if (has_prev_skey && !(prev_skey < sk)) return false;
            prev_skey = sk;
            has_prev_skey = true;
            out_v5.active_sensors.emplace(sk, ev);
        }

        auto validate_sensor_event_endpoints = [&](const SensorEvent& ev, bool require_at_least_one_dead) noexcept -> bool {
            if (ev.sensor.index >= target_bodies.size() || ev.other.index >= target_bodies.size() ||
                ev.sensor.index == ev.other.index ||
                ev.sensor.generation == 0u || ev.other.generation == 0u) {
                return false;
            }
            const TrackedBody& tbS = target_bodies[ev.sensor.index];
            const TrackedBody& tbO = target_bodies[ev.other.index];
            const bool sensor_alive_match = (tbS.alive && tbS.generation == ev.sensor.generation);
            const bool other_alive_match  = (tbO.alive && tbO.generation == ev.other.generation);
            if (require_at_least_one_dead && sensor_alive_match && other_alive_match) {
                return false;
            }
            if (sensor_alive_match) {
                if (!ObjectLayers::is_layer_a(tbS.layer) || !slot_is_sensor(ev.sensor.index)) return false;
            }
            if (other_alive_match) {
                if (!ObjectLayers::is_layer_a(tbO.layer) || slot_is_sensor(ev.other.index)) return false;
            }
            return true;
        };

        // 4. Pending sensor removal exits (non-zero generations + role validation)
        core::u32 pse_cnt = 0u;
        if (!tr.read_u32(pse_cnt)) return false;
        if (static_cast<core::usize>(pse_cnt) > tr.remaining() / kSensorEventWireBytes) return false;
        out_v5.pending_sensor_exits.reserve(pse_cnt);
        for (core::u32 i = 0u; i < pse_cnt; ++i) {
            SensorEvent ev{};
            if (!read_sensor_event(tr, ev)) return false;
            if (ev.kind != SensorEventKind::Exit || !validate_sensor_event_endpoints(ev, true)) {
                return false;
            }
            if (i > 0u && !sensor_event_less(out_v5.pending_sensor_exits.back(), ev)) {
                return false;
            }
            out_v5.pending_sensor_exits.push_back(ev);
        }

        // 5. Unpolled step sensor events queue (canonical non-decreasing order + endpoint validation)
        core::u32 se_cnt = 0u;
        if (!tr.read_u32(se_cnt)) return false;
        if (static_cast<core::usize>(se_cnt) > tr.remaining() / kSensorEventWireBytes) return false;
        out_v5.step_sensor_events.reserve(se_cnt);
        for (core::u32 i = 0u; i < se_cnt; ++i) {
            SensorEvent ev{};
            if (!read_sensor_event(tr, ev)) return false;
            if (!validate_sensor_event_endpoints(ev, false)) {
                return false;
            }
            if (i > 0u && sensor_event_less(ev, out_v5.step_sensor_events.back())) {
                return false;
            }
            out_v5.step_sensor_events.push_back(ev);
        }

        // Every pending removal Exit must have a 1-to-1 matching queued Exit in step_sensor_events.
        if (!out_v5.pending_sensor_exits.empty()) {
            std::vector<core::u8> matched_step_ev(out_v5.step_sensor_events.size(), 0u);
            for (const SensorEvent& p : out_v5.pending_sensor_exits) {
                bool found = false;
                for (core::usize j = 0u; j < out_v5.step_sensor_events.size(); ++j) {
                    if (matched_step_ev[j] != 0u) continue;
                    const SensorEvent& se = out_v5.step_sensor_events[j];
                    if (se.kind == SensorEventKind::Exit &&
                        se.sensor.index == p.sensor.index &&
                        se.sensor.generation == p.sensor.generation &&
                        se.other.index == p.other.index &&
                        se.other.generation == p.other.generation &&
                        se.sensor_entity == p.sensor_entity &&
                        se.other_entity == p.other_entity &&
                        se.sub_shape_key == p.sub_shape_key) {
                        matched_step_ev[j] = 1u;
                        found = true;
                        break;
                    }
                }
                if (!found) return false;
            }
        }

        // A v5 snapshot must carry at least one structural v5 primitive or transient sensor queue entry.
        const bool has_any_v5_content =
            !out_v5.body_meta.empty() ||
            !out_v5.joints.empty() ||
            !out_v5.free_joint_slots.empty() ||
            out_v5.next_joint_seq > 1u ||
            !out_v5.active_sensors.empty() ||
            !out_v5.pending_sensor_exits.empty() ||
            !out_v5.step_sensor_events.empty();
        if (!has_any_v5_content) return false;

        return tr.remaining() == 0u;
    }

    void apply_staged_contact_ring(const StagedContactRing& staged) noexcept {
        contact_ring_count      = std::min<core::usize>(staged.events.size(), kMaxContacts);
        contact_total_count     = staged.total_count;
        contact_discarded_count = staged.discarded_count;
        for (core::usize i = 0u; i < contact_ring_count; ++i) {
            contact_ring[i] = staged.events[i];
        }
    }

    bool parse_and_validate_same_topo_extensions(
        core::u32 snap_version,
        core::LeReader& tr,
        std::map<ActiveContactKey, PhysicsContactEvent>& out_active,
        std::vector<PhysicsContactEvent>& out_pending,
        StagedContactRing& out_ring,
        std::vector<StagedJointMotor>& out_joint_motors,
        std::map<ActiveSensorKey, SensorEvent>& out_active_sensors,
        std::vector<SensorEvent>& out_pending_sensor_exits,
        std::vector<SensorEvent>& out_step_sensor_events) const noexcept {
        StagedV5Extension v5{};
        if (!read_topo_extensions(tr, snap_version, cfg.max_bodies, bodies,
                                  out_active, out_pending, out_ring, v5)) {
            return false;
        }
        if (snap_version == kPhysicsSnapVersionV5) {
            if (v5.next_joint_seq != next_joint_seq ||
                v5.free_joint_slots != free_joint_slots ||
                v5.joints.size() != joints.size()) {
                return false;
            }
            core::u32 expected_v5_bodies = 0u;
            for (const auto& tb : bodies) {
                if (body_requires_v5_meta(tb)) ++expected_v5_bodies;
            }
            if (v5.body_meta.size() != expected_v5_bodies) return false;
            for (const auto& bm : v5.body_meta) {
                if (!body_requires_v5_meta(bodies[bm.slot_idx]) ||
                    bodies[bm.slot_idx].is_sensor != bm.is_sensor ||
                    core::f32_to_bits(bodies[bm.slot_idx].convex_radius) != core::f32_to_bits(bm.convex_radius)) {
                    return false;
                }
            }
            for (core::u32 j = 0u; j < joints.size(); ++j) {
                const TrackedJoint& cur = joints[j];
                const TrackedJoint& sv  = v5.joints[j];
                if (cur.alive != sv.alive || cur.generation != sv.generation) return false;
                if (!cur.alive) continue;
                if (cur.creation_seq != sv.creation_seq ||
                    cur.body_a_slot != sv.body_a_slot || cur.body_b_slot != sv.body_b_slot ||
                    !joint_desc_immutable_equal(cur.desc, sv.desc)) {
                    return false;
                }
                if (core::f32_to_bits(core::canonical_zero(cur.body_a_join_pos.x)) != core::f32_to_bits(core::canonical_zero(sv.body_a_join_pos.x)) ||
                    core::f32_to_bits(core::canonical_zero(cur.body_a_join_pos.y)) != core::f32_to_bits(core::canonical_zero(sv.body_a_join_pos.y)) ||
                    core::f32_to_bits(core::canonical_zero(cur.body_a_join_pos.z)) != core::f32_to_bits(core::canonical_zero(sv.body_a_join_pos.z)) ||
                    core::f32_to_bits(core::canonical_zero(cur.body_a_join_rot.x)) != core::f32_to_bits(core::canonical_zero(sv.body_a_join_rot.x)) ||
                    core::f32_to_bits(core::canonical_zero(cur.body_a_join_rot.y)) != core::f32_to_bits(core::canonical_zero(sv.body_a_join_rot.y)) ||
                    core::f32_to_bits(core::canonical_zero(cur.body_a_join_rot.z)) != core::f32_to_bits(core::canonical_zero(sv.body_a_join_rot.z)) ||
                    core::f32_to_bits(core::canonical_zero(cur.body_a_join_rot.w)) != core::f32_to_bits(core::canonical_zero(sv.body_a_join_rot.w)) ||
                    core::f32_to_bits(core::canonical_zero(cur.body_b_join_pos.x)) != core::f32_to_bits(core::canonical_zero(sv.body_b_join_pos.x)) ||
                    core::f32_to_bits(core::canonical_zero(cur.body_b_join_pos.y)) != core::f32_to_bits(core::canonical_zero(sv.body_b_join_pos.y)) ||
                    core::f32_to_bits(core::canonical_zero(cur.body_b_join_pos.z)) != core::f32_to_bits(core::canonical_zero(sv.body_b_join_pos.z)) ||
                    core::f32_to_bits(core::canonical_zero(cur.body_b_join_rot.x)) != core::f32_to_bits(core::canonical_zero(sv.body_b_join_rot.x)) ||
                    core::f32_to_bits(core::canonical_zero(cur.body_b_join_rot.y)) != core::f32_to_bits(core::canonical_zero(sv.body_b_join_rot.y)) ||
                    core::f32_to_bits(core::canonical_zero(cur.body_b_join_rot.z)) != core::f32_to_bits(core::canonical_zero(sv.body_b_join_rot.z)) ||
                    core::f32_to_bits(core::canonical_zero(cur.body_b_join_rot.w)) != core::f32_to_bits(core::canonical_zero(sv.body_b_join_rot.w))) {
                    return false;
                }
                out_joint_motors.push_back(StagedJointMotor{
                    j, sv.desc.motor.mode, sv.desc.motor.target_velocity, sv.desc.motor.target_position
                });
            }
            for (const auto& kv : v5.active_sensors) {
                if (bodies[kv.second.sensor.index].is_sensor == 0u ||
                    bodies[kv.second.other.index].is_sensor != 0u) {
                    return false;
                }
            }
            out_active_sensors       = std::move(v5.active_sensors);
            out_pending_sensor_exits = std::move(v5.pending_sensor_exits);
            out_step_sensor_events   = std::move(v5.step_sensor_events);
        } else {
            if (has_structural_v5_primitives()) return false;
            out_active_sensors.clear();
            out_pending_sensor_exits.clear();
            out_step_sensor_events.clear();
        }
        return true;
    }

    bool parse_same_topology_state(
        core::u32 snap_version,
        const core::u8* topo_ptr,
        core::usize topo_len,
        std::vector<StagedBodyMetadata>& out_meta,
        std::map<ActiveContactKey, PhysicsContactEvent>& out_active,
        std::vector<PhysicsContactEvent>& out_pending,
        StagedContactRing& out_ring,
        std::vector<StagedJointMotor>& out_joint_motors,
        std::map<ActiveSensorKey, SensorEvent>& out_active_sensors,
        std::vector<SensorEvent>& out_pending_sensor_exits,
        std::vector<SensorEvent>& out_step_sensor_events) const noexcept {
        out_meta.clear();
        out_active.clear();
        out_pending.clear();
        out_ring = StagedContactRing{};
        out_joint_motors.clear();
        out_active_sensors.clear();
        out_pending_sensor_exits.clear();
        out_step_sensor_events.clear();
        if (topo_ptr == nullptr || topo_len == 0u) return false;

        // Fast path: when topology_bytes_dirty is false and the snapshot's base topology prefix matches
        // cached_topology_bytes byte-for-byte, every body/slot/material/mesh/character descriptor
        // is already 100% identical to the live world; validate the optional AECT & v5 AEP5 trailers.
        if (!topology_bytes_dirty && !cached_topology_bytes.empty() &&
            topo_len >= cached_topology_bytes.size() &&
            std::memcmp(topo_ptr, cached_topology_bytes.data(), cached_topology_bytes.size()) == 0) {
            core::LeReader tail_tr(topo_ptr + cached_topology_bytes.size(),
                                   topo_len - cached_topology_bytes.size());
            return parse_and_validate_same_topo_extensions(
                snap_version, tail_tr, out_active, out_pending, out_ring,
                out_joint_motors, out_active_sensors, out_pending_sensor_exits, out_step_sensor_events);
        }

        core::LeReader tr(topo_ptr, topo_len);
        core::u32 saved_next_gen = 0u, saved_next_jolt_idx = 0u, jolt_free_cnt = 0u, jolt_seq_cnt = 0u;
        core::u32 free_b_cnt = 0u, free_c_cnt = 0u, body_slots = 0u;
        if (!tr.read_u32(saved_next_gen) || !tr.read_u32(saved_next_jolt_idx) ||
            !tr.read_u32(jolt_free_cnt)) {
            return false;
        }
        if (saved_next_gen != next_gen ||
            saved_next_jolt_idx != next_jolt_body_index ||
            jolt_free_cnt != jolt_free_indices.size()) {
            return false;
        }
        for (core::u32 i = 0u; i < jolt_free_cnt; ++i) {
            core::u32 s = 0u;
            if (!tr.read_u32(s) || s != jolt_free_indices[i]) return false;
        }
        if (!tr.read_u32(jolt_seq_cnt) || jolt_seq_cnt != jolt_seq_numbers.size()) return false;
        for (core::u32 i = 0u; i < jolt_seq_cnt; ++i) {
            core::u8 seq = 0u;
            if (!tr.read_u8(seq) || seq != jolt_seq_numbers[i]) return false;
        }
        if (!tr.read_u32(free_b_cnt) || free_b_cnt != free_body_slots.size()) return false;
        for (core::u32 i = 0u; i < free_b_cnt; ++i) {
            core::u32 s = 0u;
            if (!tr.read_u32(s) || s != free_body_slots[i]) return false;
        }
        if (!tr.read_u32(free_c_cnt) || free_c_cnt != free_char_slots.size()) return false;
        for (core::u32 i = 0u; i < free_c_cnt; ++i) {
            core::u32 s = 0u;
            if (!tr.read_u32(s) || s != free_char_slots[i]) return false;
        }
        if (!tr.read_u32(body_slots) || body_slots != bodies.size()) return false;

        out_meta.reserve(layer_a_tracked_count);
        for (core::u32 i = 0u; i < body_slots; ++i) {
            core::u8 alive_u8 = 0u;
            core::u32 gen = 0u;
            if (!tr.read_u8(alive_u8) || !tr.read_u32(gen)) return false;
            const TrackedBody& cur = bodies[i];
            if ((alive_u8 != 0u) != cur.alive || gen != cur.generation) return false;
            if (alive_u8 == 0u) continue;

            core::u32 jolt_id_raw = 0u;
            core::u16 layer = 0u, material_id = 0u;
            core::u8 is_kin = 0u, is_stat = 0u, skind = 0u;
            core::f32 d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, mass = 0.0f;
            core::f32 fric = 0.0f, rest = 0.0f, ldamp = 0.0f, adamp = 0.0f, crad = 0.0f;
            core::u32 entity_id = 0u;
            core::u64 user_id = 0u, shash = 0u;
            core::f32 spx = 0.0f, spy = 0.0f, spz = 0.0f, srx = 0.0f, sry = 0.0f, srz = 0.0f, srw = 0.0f;
            if (!tr.read_u32(jolt_id_raw) ||
                !tr.read_u16(layer) || !tr.read_u8(is_kin) || !tr.read_u8(is_stat) || !tr.read_u8(skind) ||
                !tr.read_f32(d0) || !tr.read_f32(d1) || !tr.read_f32(d2) || !tr.read_f32(mass) ||
                !tr.read_f32(fric) || !tr.read_f32(rest) || !tr.read_f32(ldamp) || !tr.read_f32(adamp) ||
                !tr.read_f32(crad) ||
                !tr.read_u32(entity_id) || !tr.read_u16(material_id) ||
                !tr.read_u64(user_id) || !tr.read_u64(shash) ||
                !tr.read_f32(spx) || !tr.read_f32(spy) || !tr.read_f32(spz) ||
                !tr.read_f32(srx) || !tr.read_f32(sry) || !tr.read_f32(srz) || !tr.read_f32(srw)) {
                return false;
            }
            if (jolt_id_raw != cur.jolt_id.GetIndexAndSequenceNumber() ||
                layer != cur.layer || is_kin != cur.is_kinematic ||
                is_stat != cur.is_static || skind != cur.shape_kind) {
                return false;
            }
            // Enforce exact parity with compute_topology_hash_uncached() so tampered metadata
            // (e.g. modified friction with stale header topo_hash) fails closed identically to rebuild.
            if (core::f32_to_bits(d0) != core::f32_to_bits(cur.dim0) ||
                core::f32_to_bits(d1) != core::f32_to_bits(cur.dim1) ||
                core::f32_to_bits(d2) != core::f32_to_bits(cur.dim2) ||
                core::f32_to_bits(mass) != core::f32_to_bits(cur.mass) ||
                core::f32_to_bits(fric) != core::f32_to_bits(cur.friction) ||
                core::f32_to_bits(rest) != core::f32_to_bits(cur.restitution) ||
                core::f32_to_bits(ldamp) != core::f32_to_bits(cur.linear_damping) ||
                core::f32_to_bits(adamp) != core::f32_to_bits(cur.angular_damping) ||
                user_id != cur.user_id || shash != cur.shape_hash) {
                return false;
            }
            if (is_stat != 0u &&
                (core::f32_to_bits(core::canonical_zero(spx)) != core::f32_to_bits(core::canonical_zero(cur.static_pos.x)) ||
                 core::f32_to_bits(core::canonical_zero(spy)) != core::f32_to_bits(core::canonical_zero(cur.static_pos.y)) ||
                 core::f32_to_bits(core::canonical_zero(spz)) != core::f32_to_bits(core::canonical_zero(cur.static_pos.z)) ||
                 core::f32_to_bits(core::canonical_zero(srx)) != core::f32_to_bits(core::canonical_zero(cur.static_rot.x)) ||
                 core::f32_to_bits(core::canonical_zero(sry)) != core::f32_to_bits(core::canonical_zero(cur.static_rot.y)) ||
                 core::f32_to_bits(core::canonical_zero(srz)) != core::f32_to_bits(core::canonical_zero(cur.static_rot.z)) ||
                 core::f32_to_bits(core::canonical_zero(srw)) != core::f32_to_bits(core::canonical_zero(cur.static_rot.w)))) {
                return false;
            }
            if (!core::is_finite_f32(fric) || fric < 0.0f ||
                !core::is_finite_f32(rest) || rest < 0.0f ||
                !core::is_finite_f32(ldamp) || ldamp < 0.0f ||
                !core::is_finite_f32(adamp) || adamp < 0.0f ||
                !core::is_finite_f32(crad)) {
                return false;
            }
            if (skind == static_cast<core::u8>(TrackedShapeKind::Mesh)) {
                core::u32 vc = 0u, ic = 0u;
                if (!tr.read_u32(vc) || vc < 3u) return false;
                const core::u64 vbytes = static_cast<core::u64>(vc) * 12u;
                if (vbytes > tr.remaining()) return false;
                std::vector<core::Vec3> mv(vc);
                for (core::u32 k = 0u; k < vc; ++k) {
                    if (!tr.read_f32(mv[k].x) || !tr.read_f32(mv[k].y) || !tr.read_f32(mv[k].z)) return false;
                }
                if (!tr.read_u32(ic) || ic < 3u || (ic % 3u) != 0u) return false;
                const core::u64 ibytes = static_cast<core::u64>(ic) * 4u;
                if (ibytes > tr.remaining()) return false;
                std::vector<core::u32> mi(ic);
                for (core::u32 k = 0u; k < ic; ++k) {
                    if (!tr.read_u32(mi[k]) || mi[k] >= vc) return false;
                }
                core::u64 recomputed = 0u;
                if (!recompute_mesh_shape_hash(mv, mi, recomputed) || recomputed != shash) return false;
            } else if (skind == static_cast<core::u8>(TrackedShapeKind::ConvexHull)) {
                core::u32 pc = 0u;
                if (!tr.read_u32(pc) || pc < 4u) return false;
                const core::u64 pbytes = static_cast<core::u64>(pc) * 12u;
                if (pbytes > tr.remaining()) return false;
                std::vector<core::Vec3> hp(pc);
                for (core::u32 k = 0u; k < pc; ++k) {
                    if (!tr.read_f32(hp[k].x) || !tr.read_f32(hp[k].y) || !tr.read_f32(hp[k].z)) return false;
                }
                core::u64 recomputed = 0u;
                const bool is_v5_hull = (cur.is_sensor != 0u || cur.is_static == 0u);
                const bool hash_ok = is_v5_hull
                    ? recompute_v5_hull_shape_hash(hp, cur.convex_radius, recomputed)
                    : recompute_hull_shape_hash(hp, recomputed);
                if (!hash_ok || recomputed != shash) return false;
            } else if (skind == static_cast<core::u8>(TrackedShapeKind::HeightField)) {
                core::u32 gw = 0u, gh = 0u, sc = 0u;
                core::Vec3 hscale{}, hoffset{};
                if (!tr.read_u32(gw) || !tr.read_u32(gh) ||
                    !tr.read_f32(hscale.x) || !tr.read_f32(hscale.y) || !tr.read_f32(hscale.z) ||
                    !tr.read_f32(hoffset.x) || !tr.read_f32(hoffset.y) || !tr.read_f32(hoffset.z) ||
                    !tr.read_u32(sc)) {
                    return false;
                }
                if (gw < 2u || gh < 2u || sc != static_cast<core::u64>(gw) * gh) return false;
                const core::u64 sbytes = static_cast<core::u64>(sc) * 4u;
                if (sbytes > tr.remaining()) return false;
                std::vector<core::f32> hs(sc);
                for (core::u32 k = 0u; k < sc; ++k) {
                    if (!tr.read_f32(hs[k])) return false;
                }
                core::u64 recomputed = 0u;
                if (!recompute_heightfield_shape_hash(gw, gh, hscale, hoffset, hs, recomputed) ||
                    recomputed != shash) {
                    return false;
                }
            }

            const core::f32 gf = (is_stat != 0u) ? 0.0f : 1.0f;
            if (core::f32_to_bits(crad) != core::f32_to_bits(cur.characteristic_radius) ||
                core::f32_to_bits(gf) != core::f32_to_bits(cur.gravity_factor) ||
                entity_id != cur.entity_id ||
                material_id != cur.material_id) {
                StagedBodyMetadata meta{};
                meta.slot_idx              = i;
                meta.friction              = fric;
                meta.restitution           = rest;
                meta.linear_damping        = ldamp;
                meta.angular_damping       = adamp;
                meta.characteristic_radius = crad;
                meta.gravity_factor        = gf;
                meta.entity_id             = entity_id;
                meta.material_id           = material_id;
                meta.user_id               = user_id;
                out_meta.push_back(meta);
            }
        }

        core::u32 char_slots = 0u;
        if (!tr.read_u32(char_slots) || char_slots != chars.size()) return false;
        for (core::u32 ci = 0u; ci < char_slots; ++ci) {
            core::u8 alive_u8 = 0u;
            core::u32 gen = 0u;
            if (!tr.read_u8(alive_u8) || !tr.read_u32(gen)) return false;
            if ((alive_u8 != 0u) != chars[ci].alive || gen != chars[ci].generation) return false;
            if (alive_u8 == 0u) continue;
            core::f32 rad = 0.0f, hh = 0.0f, msl = 0.0f, cmass = 0.0f;
            if (!tr.read_f32(rad) || !tr.read_f32(hh) || !tr.read_f32(msl) || !tr.read_f32(cmass)) {
                return false;
            }
            if (core::f32_to_bits(rad) != core::f32_to_bits(chars[ci].radius) ||
                core::f32_to_bits(hh) != core::f32_to_bits(chars[ci].half_height) ||
                core::f32_to_bits(msl) != core::f32_to_bits(chars[ci].max_slope) ||
                core::f32_to_bits(cmass) != core::f32_to_bits(chars[ci].mass)) {
                return false;
            }
        }

        return parse_and_validate_same_topo_extensions(
            snap_version, tr, out_active, out_pending, out_ring,
            out_joint_motors, out_active_sensors, out_pending_sensor_exits, out_step_sensor_events);
    }

    void apply_staged_joint_motors(const std::vector<StagedJointMotor>& staged_motors) noexcept {
        for (const auto& jm : staged_motors) {
            if (jm.slot_idx < joints.size() && joints[jm.slot_idx].alive) {
                joints[jm.slot_idx].desc.motor.mode            = jm.mode;
                joints[jm.slot_idx].desc.motor.target_velocity = jm.target_velocity;
                joints[jm.slot_idx].desc.motor.target_position = jm.target_position;
            }
        }
    }

    void apply_staged_body_metadata(const std::vector<StagedBodyMetadata>& staged_meta) noexcept {
        if (staged_meta.empty()) return;
        auto& lock_iface = system.GetBodyLockInterfaceNoLock();
        for (const auto& m : staged_meta) {
            TrackedBody& tb = bodies[m.slot_idx];
            tb.friction              = m.friction;
            tb.restitution           = m.restitution;
            tb.linear_damping        = m.linear_damping;
            tb.angular_damping       = m.angular_damping;
            tb.characteristic_radius = m.characteristic_radius;
            tb.gravity_factor        = m.gravity_factor;
            tb.entity_id             = m.entity_id;
            tb.material_id           = m.material_id;
            tb.user_id               = m.user_id;

            {
                JPH::BodyLockWrite lock(lock_iface, tb.jolt_id);
                if (lock.Succeeded()) {
                    JPH::Body& b = lock.GetBody();
                    b.SetFriction(tb.friction);
                    b.SetRestitution(tb.restitution);
                    b.SetUserData(tb.user_id);
                    if (b.IsDynamic()) {
                        if (JPH::MotionProperties* mp = b.GetMotionPropertiesUnchecked()) {
                            mp->SetLinearDamping(tb.linear_damping);
                            mp->SetAngularDamping(tb.angular_damping);
                            mp->SetGravityFactor(tb.gravity_factor);
                        }
                    }
                }
            }

            if (tb.is_static != 0u && visual && visual->initialized &&
                m.slot_idx < visual->mirrored_static_ids.size() &&
                !visual->mirrored_static_ids[m.slot_idx].IsInvalid()) {
                JPH::BodyLockWrite vlock(visual->system.GetBodyLockInterfaceNoLock(),
                                         visual->mirrored_static_ids[m.slot_idx]);
                if (vlock.Succeeded()) {
                    vlock.GetBody().SetFriction(tb.friction);
                    vlock.GetBody().SetRestitution(tb.restitution);
                }
            }
        }
        topology_dirty       = true;
        topology_bytes_dirty = true;
    }

    void ensure_topology_bytes_cache() const noexcept {
        if (!topology_bytes_dirty) return;
        cached_topology_bytes.clear();
        cached_topology_bytes.reserve(bodies.size() * 96u + chars.size() * 28u +
                                      (free_body_slots.size() + free_char_slots.size() +
                                       jolt_free_indices.size()) * 4u +
                                      jolt_seq_numbers.size() + 64u);
        core::LeWriter w(cached_topology_bytes);
        w.write_u32(next_gen);
        w.write_u32(next_jolt_body_index);
        w.write_u32(static_cast<core::u32>(jolt_free_indices.size()));
        for (core::u32 s : jolt_free_indices) w.write_u32(s);
        w.write_u32(static_cast<core::u32>(jolt_seq_numbers.size()));
        if (!jolt_seq_numbers.empty()) {
            w.write_bytes(jolt_seq_numbers.data(), jolt_seq_numbers.size());
        }
        w.write_u32(static_cast<core::u32>(free_body_slots.size()));
        for (core::u32 s : free_body_slots) w.write_u32(s);
        w.write_u32(static_cast<core::u32>(free_char_slots.size()));
        for (core::u32 s : free_char_slots) w.write_u32(s);
        w.write_u32(static_cast<core::u32>(bodies.size()));
        for (const auto& tb : bodies) {
            const bool keep = tb.alive && ObjectLayers::is_layer_a(tb.layer);
            w.write_u8(keep ? 1u : 0u);
            w.write_u32(tb.generation);
            if (!keep) continue;
            w.write_u32(tb.jolt_id.GetIndexAndSequenceNumber());
            w.write_u16(tb.layer);
            w.write_u8(tb.is_kinematic);
            w.write_u8(tb.is_static);
            w.write_u8(tb.shape_kind);
            w.write_f32(tb.dim0);
            w.write_f32(tb.dim1);
            w.write_f32(tb.dim2);
            w.write_f32(tb.mass);
            w.write_f32(tb.friction);
            w.write_f32(tb.restitution);
            w.write_f32(tb.linear_damping);
            w.write_f32(tb.angular_damping);
            w.write_f32(tb.characteristic_radius);
            w.write_u32(tb.entity_id);
            w.write_u16(tb.material_id);
            w.write_u64(tb.user_id);
            w.write_u64(tb.shape_hash);
            w.write_f32(tb.static_pos.x);
            w.write_f32(tb.static_pos.y);
            w.write_f32(tb.static_pos.z);
            w.write_f32(tb.static_rot.x);
            w.write_f32(tb.static_rot.y);
            w.write_f32(tb.static_rot.z);
            w.write_f32(tb.static_rot.w);
            if (tb.shape_kind == static_cast<core::u8>(TrackedShapeKind::Mesh)) {
                w.write_u32(static_cast<core::u32>(tb.mesh_verts.size()));
                for (const auto& v : tb.mesh_verts) {
                    w.write_f32(v.x); w.write_f32(v.y); w.write_f32(v.z);
                }
                w.write_u32(static_cast<core::u32>(tb.mesh_indices.size()));
                for (core::u32 idx : tb.mesh_indices) w.write_u32(idx);
            } else if (tb.shape_kind == static_cast<core::u8>(TrackedShapeKind::ConvexHull)) {
                w.write_u32(static_cast<core::u32>(tb.hull_points.size()));
                for (const auto& p : tb.hull_points) {
                    w.write_f32(p.x); w.write_f32(p.y); w.write_f32(p.z);
                }
            } else if (tb.shape_kind == static_cast<core::u8>(TrackedShapeKind::HeightField)) {
                w.write_u32(tb.hf_grid_w);
                w.write_u32(tb.hf_grid_h);
                w.write_f32(tb.hf_scale.x); w.write_f32(tb.hf_scale.y); w.write_f32(tb.hf_scale.z);
                w.write_f32(tb.hf_offset.x); w.write_f32(tb.hf_offset.y); w.write_f32(tb.hf_offset.z);
                w.write_u32(static_cast<core::u32>(tb.hf_samples.size()));
                for (core::f32 s : tb.hf_samples) w.write_f32(s);
            }
        }
        w.write_u32(static_cast<core::u32>(chars.size()));
        for (const auto& tc : chars) {
            w.write_u8(tc.alive ? 1u : 0u);
            w.write_u32(tc.generation);
            if (!tc.alive) continue;
            w.write_f32(tc.radius);
            w.write_f32(tc.half_height);
            w.write_f32(tc.max_slope);
            w.write_f32(tc.mass);
        }
        topology_bytes_dirty = false;
    }

    void clear_contact_shards() noexcept {
        for (auto& s : contact_shards) {
            s.events.clear();
            s.removals.clear();
            s.sensor_samples.clear();
        }
    }

    [[nodiscard]] core::u64 compute_topology_hash_uncached() const noexcept {
        std::vector<core::u8> buf;
        buf.reserve(bodies.size() * 44 + chars.size() * 24 + jolt_free_indices.size() * 4u +
                    jolt_seq_numbers.size() + 32u);
        core::LeWriter w(buf);
        w.write_u32(kPhysicsSnapVersion);
        w.write_u32(next_gen);
        w.write_u32(next_jolt_body_index);
        w.write_u32(static_cast<core::u32>(jolt_free_indices.size()));
        for (core::u32 s : jolt_free_indices) w.write_u32(s);
        w.write_u32(static_cast<core::u32>(jolt_seq_numbers.size()));
        if (!jolt_seq_numbers.empty()) {
            w.write_bytes(jolt_seq_numbers.data(), jolt_seq_numbers.size());
        }
        w.write_u32(static_cast<core::u32>(bodies.size()));
        w.write_u32(static_cast<core::u32>(free_body_slots.size()));
        for (core::u32 s : free_body_slots) w.write_u32(s);
        w.write_u32(static_cast<core::u32>(chars.size()));
        w.write_u32(static_cast<core::u32>(free_char_slots.size()));
        for (core::u32 s : free_char_slots) w.write_u32(s);
        w.write_u32(count_layer_a_tracked_bodies());
        w.write_u32(count_alive_chars());

        for (core::u32 i = 0; i < bodies.size(); ++i) {
            const auto& tb = bodies[i];
            if (!tb.alive || !ObjectLayers::is_layer_a(tb.layer)) continue;
            w.write_u32(i);
            w.write_u32(tb.jolt_id.GetIndexAndSequenceNumber());
            w.write_u32(tb.generation);
            w.write_u16(tb.layer);
            w.write_u8(tb.is_kinematic);
            w.write_u8(tb.is_static);
            w.write_u8(tb.shape_kind);
            w.write_u32(core::f32_to_bits(tb.dim0));
            w.write_u32(core::f32_to_bits(tb.dim1));
            w.write_u32(core::f32_to_bits(tb.dim2));
            w.write_u32(core::f32_to_bits(tb.mass));
            w.write_u32(core::f32_to_bits(tb.inv_inertia[0]));
            w.write_u32(core::f32_to_bits(tb.inv_inertia[1]));
            w.write_u32(core::f32_to_bits(tb.inv_inertia[2]));
            w.write_u32(core::f32_to_bits(tb.friction));
            w.write_u32(core::f32_to_bits(tb.restitution));
            w.write_u32(core::f32_to_bits(tb.linear_damping));
            w.write_u32(core::f32_to_bits(tb.angular_damping));
            w.write_u64(tb.user_id);
            w.write_u64(tb.shape_hash);
            if (tb.is_static != 0) {
                w.write_f32(tb.static_pos.x);
                w.write_f32(tb.static_pos.y);
                w.write_f32(tb.static_pos.z);
                w.write_f32(tb.static_rot.x);
                w.write_f32(tb.static_rot.y);
                w.write_f32(tb.static_rot.z);
                w.write_f32(tb.static_rot.w);
            }
        }
        for (core::u32 i = 0; i < chars.size(); ++i) {
            const auto& tc = chars[i];
            if (!tc.alive) continue;
            w.write_u32(i);
            w.write_u32(tc.generation);
            w.write_u32(core::f32_to_bits(tc.radius));
            w.write_u32(core::f32_to_bits(tc.half_height));
            w.write_u32(core::f32_to_bits(tc.max_slope));
            w.write_u32(core::f32_to_bits(tc.mass));
        }
        // Only hash structural v5 extensions when sensors, joints, dynamic capsules, or dynamic convex hulls are present.
        // Transient sensor event queues do not alter structural topology, and pure v4 worlds emit 0-bit identical hashes.
        if (has_structural_v5_primitives()) {
            w.write_u32(kPhysV5ExtMagic);
            w.write_u32(kPhysicsSnapVersionV5);
            for (core::u32 i = 0u; i < bodies.size(); ++i) {
                const auto& tb = bodies[i];
                if (!tb.alive || !ObjectLayers::is_layer_a(tb.layer)) continue;
                if (tb.is_sensor != 0u ||
                    tb.shape_kind == static_cast<core::u8>(TrackedShapeKind::Capsule) ||
                    (tb.shape_kind == static_cast<core::u8>(TrackedShapeKind::ConvexHull) && tb.is_static == 0u)) {
                    w.write_u32(i);
                    w.write_u8(tb.is_sensor);
                    w.write_u32(core::f32_to_bits(tb.convex_radius));
                }
            }
            w.write_u64(next_joint_seq);
            w.write_u32(static_cast<core::u32>(joints.size()));
            w.write_u32(static_cast<core::u32>(free_joint_slots.size()));
            for (core::u32 s : free_joint_slots) w.write_u32(s);
            for (core::u32 i = 0u; i < joints.size(); ++i) {
                const auto& tj = joints[i];
                if (!tj.alive) continue;
                w.write_u32(i);
                w.write_u32(tj.generation);
                w.write_u64(tj.creation_seq);
                w.write_u32(tj.body_a_slot);
                w.write_u32(tj.body_b_slot);
                w.write_f32(tj.body_a_join_pos.x); w.write_f32(tj.body_a_join_pos.y); w.write_f32(tj.body_a_join_pos.z);
                w.write_f32(tj.body_a_join_rot.x); w.write_f32(tj.body_a_join_rot.y);
                w.write_f32(tj.body_a_join_rot.z); w.write_f32(tj.body_a_join_rot.w);
                w.write_f32(tj.body_b_join_pos.x); w.write_f32(tj.body_b_join_pos.y); w.write_f32(tj.body_b_join_pos.z);
                w.write_f32(tj.body_b_join_rot.x); w.write_f32(tj.body_b_join_rot.y);
                w.write_f32(tj.body_b_join_rot.z); w.write_f32(tj.body_b_join_rot.w);
                w.write_u8(static_cast<core::u8>(tj.desc.kind));
                w.write_u8(static_cast<core::u8>(tj.desc.space));
                w.write_u8(tj.desc.auto_detect_point);
                w.write_u8(tj.desc.has_limits);
                w.write_f32(tj.desc.anchor_a.x); w.write_f32(tj.desc.anchor_a.y); w.write_f32(tj.desc.anchor_a.z);
                w.write_f32(tj.desc.anchor_b.x); w.write_f32(tj.desc.anchor_b.y); w.write_f32(tj.desc.anchor_b.z);
                w.write_f32(tj.desc.axis_a.x);   w.write_f32(tj.desc.axis_a.y);   w.write_f32(tj.desc.axis_a.z);
                w.write_f32(tj.desc.normal_a.x); w.write_f32(tj.desc.normal_a.y); w.write_f32(tj.desc.normal_a.z);
                w.write_f32(tj.desc.axis_b.x);   w.write_f32(tj.desc.axis_b.y);   w.write_f32(tj.desc.axis_b.z);
                w.write_f32(tj.desc.normal_b.x); w.write_f32(tj.desc.normal_b.y); w.write_f32(tj.desc.normal_b.z);
                w.write_f32(tj.desc.limits_min);
                w.write_f32(tj.desc.limits_max);
                w.write_f32(tj.desc.max_friction);
                w.write_u8(static_cast<core::u8>(tj.desc.limits_spring.mode));
                w.write_f32(tj.desc.limits_spring.frequency_or_stiffness);
                w.write_f32(tj.desc.limits_spring.damping);
                w.write_u8(static_cast<core::u8>(tj.desc.motor.spring.mode));
                w.write_f32(tj.desc.motor.spring.frequency_or_stiffness);
                w.write_f32(tj.desc.motor.spring.damping);
                w.write_f32(tj.desc.motor.min_force_limit);
                w.write_f32(tj.desc.motor.max_force_limit);
                w.write_f32(tj.desc.motor.min_torque_limit);
                w.write_f32(tj.desc.motor.max_torque_limit);
            }
        }
        return core::xxh3_64(buf.data(), buf.size(), 0x50485953544F5033ULL);
    }

    void record_sensor_contact(const JPH::Body& inBody1, const JPH::Body& inBody2,
                               const JPH::ContactManifold& inManifold,
                               bool is_added) noexcept {
        RawSensorSample sample{};
        sample.b1   = inBody1.GetID();
        sample.b2   = inBody2.GetID();
        sample.sub1 = inManifold.mSubShapeID1.GetValue();
        sample.sub2 = inManifold.mSubShapeID2.GetValue();
        sample.kind = is_added ? static_cast<core::u8>(SensorEventKind::Enter)
                               : static_cast<core::u8>(SensorEventKind::Stay);

        const core::usize shard_idx =
            std::hash<std::thread::id>{}(std::this_thread::get_id()) & (kContactShardCount - 1u);
        ContactShard& shard = contact_shards[shard_idx];
        std::lock_guard<std::mutex> lock(shard.mtx);
        shard.sensor_samples.push_back(sample);
    }

    void record_contact_manifold(const JPH::Body& inBody1, const JPH::Body& inBody2,
                                 const JPH::ContactManifold& inManifold,
                                 const JPH::ContactSettings& inSettings,
                                 bool is_added) noexcept {
        if (inBody1.IsSensor() || inBody2.IsSensor()) {
            record_sensor_contact(inBody1, inBody2, inManifold, is_added);
            return;
        }
        const core::u32 idx1 = find_tracked_index(inBody1.GetID());
        const core::u32 idx2 = find_tracked_index(inBody2.GetID());
        if (idx1 == 0xFFFFFFFFu || idx2 == 0xFFFFFFFFu || idx1 == idx2) return;

        const TrackedBody& tb1 = bodies[idx1];
        const TrackedBody& tb2 = bodies[idx2];
        if (!ObjectLayers::is_layer_a(tb1.layer) || !ObjectLayers::is_layer_a(tb2.layer)) return;

        const bool swap_ab = (idx1 > idx2);
        const core::u32    body_a = swap_ab ? idx2 : idx1;
        const core::u32    body_b = swap_ab ? idx1 : idx2;
        const JPH::Body*   jA     = swap_ab ? &inBody2 : &inBody1;
        const JPH::Body*   jB     = swap_ab ? &inBody1 : &inBody2;
        const TrackedBody& tbA    = swap_ab ? tb2 : tb1;
        const TrackedBody& tbB    = swap_ab ? tb1 : tb2;
        const core::u32    subA   = swap_ab ? inManifold.mSubShapeID2.GetValue() : inManifold.mSubShapeID1.GetValue();
        const core::u32    subB   = swap_ab ? inManifold.mSubShapeID1.GetValue() : inManifold.mSubShapeID2.GetValue();
        const core::f32    n_sign = swap_ab ? -1.0f : 1.0f;

        core::Vec3 world_pos{
            static_cast<core::f32>(inManifold.mBaseOffset.GetX()),
            static_cast<core::f32>(inManifold.mBaseOffset.GetY()),
            static_cast<core::f32>(inManifold.mBaseOffset.GetZ())
        };
        const core::usize n_pts = static_cast<core::usize>(inManifold.mRelativeContactPointsOn1.size());
        if (n_pts > 0u) {
            core::f32 sx = 0.0f, sy = 0.0f, sz = 0.0f;
            const bool has_p2 = (inManifold.mRelativeContactPointsOn2.size() == n_pts);
            for (core::usize k = 0; k < n_pts; ++k) {
                const JPH::Vec3 p1 = inManifold.mRelativeContactPointsOn1[static_cast<JPH::uint>(k)];
                if (has_p2) {
                    const JPH::Vec3 p2 = inManifold.mRelativeContactPointsOn2[static_cast<JPH::uint>(k)];
                    sx += 0.5f * (p1.GetX() + p2.GetX());
                    sy += 0.5f * (p1.GetY() + p2.GetY());
                    sz += 0.5f * (p1.GetZ() + p2.GetZ());
                } else {
                    sx += p1.GetX();
                    sy += p1.GetY();
                    sz += p1.GetZ();
                }
            }
            const core::f32 inv_n = 1.0f / static_cast<core::f32>(n_pts);
            world_pos.x += sx * inv_n;
            world_pos.y += sy * inv_n;
            world_pos.z += sz * inv_n;
        }

        const core::Vec3 raw_n = from_jph(inManifold.mWorldSpaceNormal) * n_sign;
        const core::Vec3 normal = core::normalize_safe(raw_n, {0.0f, 1.0f, 0.0f});

        auto point_velocity = [&](const JPH::Body* b) noexcept -> core::Vec3 {
            if (b->IsStatic()) return {0.0f, 0.0f, 0.0f};
            const JPH::RVec3 com = b->GetCenterOfMassPosition();
            const core::Vec3 r{
                world_pos.x - static_cast<core::f32>(com.GetX()),
                world_pos.y - static_cast<core::f32>(com.GetY()),
                world_pos.z - static_cast<core::f32>(com.GetZ())
            };
            const core::Vec3 lv = from_jph(b->GetLinearVelocity());
            const core::Vec3 av = from_jph(b->GetAngularVelocity());
            return lv + core::cross(av, r);
        };

        const core::Vec3 vA = point_velocity(jA);
        const core::Vec3 vB = point_velocity(jB);
        const core::Vec3 v_rel = vA - vB;

        const core::f32 vn_signed = core::dot(v_rel, normal);
        const core::f32 normal_rel_speed = (vn_signed > 0.0f) ? vn_signed : 0.0f;
        const core::Vec3 v_tan = v_rel - normal * vn_signed;
        const core::f32 tangent_rel_speed = core::det_sqrt(core::length_sq(v_tan));

        const core::f32 inv_m_a = jA->IsDynamic() ? jA->GetMotionProperties()->GetInverseMass() : 0.0f;
        const core::f32 inv_m_b = jB->IsDynamic() ? jB->GetMotionProperties()->GetInverseMass() : 0.0f;
        const core::f32 inv_m_sum = inv_m_a + inv_m_b;
        const core::f32 eff_mass = (inv_m_sum > 1e-12f) ? (1.0f / inv_m_sum) : 0.0f;

        const core::f32 inv_r_a = (tbA.characteristic_radius > 1e-6f) ? (1.0f / tbA.characteristic_radius) : 0.0f;
        const core::f32 inv_r_b = (tbB.characteristic_radius > 1e-6f) ? (1.0f / tbB.characteristic_radius) : 0.0f;
        const core::f32 inv_r_sum = inv_r_a + inv_r_b;
        const core::f32 eff_radius = (inv_r_sum > 1e-6f) ? (1.0f / inv_r_sum) : 0.5f;

        const core::Vec3 gA = jA->IsDynamic() ? cfg.gravity : core::Vec3{0.0f, 0.0f, 0.0f};
        const core::Vec3 gB = jB->IsDynamic() ? cfg.gravity : core::Vec3{0.0f, 0.0f, 0.0f};
        const core::f32 g_closing = core::dot(gA - gB, normal);
        const core::f32 g_load = (g_closing > 0.0f) ? (g_closing * current_dt) : 0.0f;

        const core::f32 restitution = (inSettings.mCombinedRestitution > 0.0f) ? inSettings.mCombinedRestitution : 0.0f;
        const core::f32 normal_impulse = eff_mass * ((1.0f + restitution) * normal_rel_speed + g_load);

        ContactKind kind = ContactKind::Impact;
        if (!is_added) {
            const core::Vec3 omegaA = jA->IsStatic() ? core::Vec3{} : from_jph(jA->GetAngularVelocity());
            const core::Vec3 omegaB = jB->IsStatic() ? core::Vec3{} : from_jph(jB->GetAngularVelocity());
            const core::Vec3 omega_rel = omegaA - omegaB;
            const core::Vec3 omega_tan = omega_rel - normal * core::dot(omega_rel, normal);
            const core::f32 roll_speed = core::det_sqrt(core::length_sq(omega_tan)) * eff_radius;
            if (roll_speed > 0.05f && tangent_rel_speed <= 0.25f * roll_speed) {
                kind = ContactKind::PersistRoll;
            } else {
                kind = ContactKind::PersistSlide;
            }
        }

        PhysicsContactEvent ev{};
        ev.sub_shape_key     = (static_cast<core::u64>(subA) << 32u) | static_cast<core::u64>(subB);
        ev.body_a            = body_a;
        ev.body_b            = body_b;
        ev.entity_a          = tbA.entity_id;
        ev.entity_b          = tbB.entity_id;
        ev.material_a        = tbA.material_id;
        ev.material_b        = tbB.material_id;
        ev.kind              = static_cast<core::u8>(kind);
        ev.world_pos[0]      = core::canonical_zero(world_pos.x);
        ev.world_pos[1]      = core::canonical_zero(world_pos.y);
        ev.world_pos[2]      = core::canonical_zero(world_pos.z);
        ev.world_normal[0]   = core::canonical_zero(normal.x);
        ev.world_normal[1]   = core::canonical_zero(normal.y);
        ev.world_normal[2]   = core::canonical_zero(normal.z);
        ev.normal_impulse    = core::canonical_zero(normal_impulse);
        ev.normal_rel_speed  = core::canonical_zero(normal_rel_speed);
        ev.tangent_rel_speed = core::canonical_zero(tangent_rel_speed);
        ev.effective_mass    = core::canonical_zero(eff_mass);
        ev.effective_radius  = core::canonical_zero(eff_radius);

        const core::usize shard_idx =
            std::hash<std::thread::id>{}(std::this_thread::get_id()) & (kContactShardCount - 1u);
        ContactShard& shard = contact_shards[shard_idx];
        std::lock_guard<std::mutex> lock(shard.mtx);
        shard.events.push_back(ev);
    }

    void record_contact_removal(const JPH::SubShapeIDPair& pair) noexcept {
        PendingContactRemoval rem{};
        rem.b1   = pair.GetBody1ID();
        rem.b2   = pair.GetBody2ID();
        rem.sub1 = pair.GetSubShapeID1().GetValue();
        rem.sub2 = pair.GetSubShapeID2().GetValue();

        const core::usize shard_idx =
            std::hash<std::thread::id>{}(std::this_thread::get_id()) & (kContactShardCount - 1u);
        ContactShard& shard = contact_shards[shard_idx];
        std::lock_guard<std::mutex> lock(shard.mtx);
        shard.removals.push_back(rem);
    }

    static bool contact_event_less(const PhysicsContactEvent& a, const PhysicsContactEvent& b) noexcept {
        if (a.body_a != b.body_a) return a.body_a < b.body_a;
        if (a.body_b != b.body_b) return a.body_b < b.body_b;
        if (a.kind != b.kind) return a.kind < b.kind;
        if (a.sub_shape_key != b.sub_shape_key) return a.sub_shape_key < b.sub_shape_key;
        const core::u32 ax = core::f32_to_bits(a.world_pos[0]);
        const core::u32 bx = core::f32_to_bits(b.world_pos[0]);
        if (ax != bx) return ax < bx;
        const core::u32 ay = core::f32_to_bits(a.world_pos[1]);
        const core::u32 by = core::f32_to_bits(b.world_pos[1]);
        if (ay != by) return ay < by;
        return core::f32_to_bits(a.world_pos[2]) < core::f32_to_bits(b.world_pos[2]);
    }

    void finalize_contact_ring() noexcept {
        merged_contacts.clear();
        if (!pending_remove_separations.empty()) {
            merged_contacts.insert(merged_contacts.end(),
                                   pending_remove_separations.begin(),
                                   pending_remove_separations.end());
            pending_remove_separations.clear();
        }
        const auto& bi = system.GetBodyInterfaceNoLock();

        for (auto& shard : contact_shards) {
            if (!shard.events.empty()) {
                for (const auto& ev : shard.events) {
                    active_contacts[ActiveContactKey{ev.body_a, ev.body_b, ev.sub_shape_key}] = ev;
                }
                merged_contacts.insert(merged_contacts.end(), shard.events.begin(), shard.events.end());
            }
            for (const auto& rem : shard.removals) {
                const core::u32 idx1 = find_tracked_index(rem.b1);
                const core::u32 idx2 = find_tracked_index(rem.b2);
                if (idx1 == 0xFFFFFFFFu || idx2 == 0xFFFFFFFFu) continue;
                const TrackedBody& tb1 = bodies[idx1];
                const TrackedBody& tb2 = bodies[idx2];
                if (!ObjectLayers::is_layer_a(tb1.layer) || !ObjectLayers::is_layer_a(tb2.layer)) continue;
                if (tb1.is_sensor != 0u || tb2.is_sensor != 0u) continue;

                const bool swap_ab = (idx1 > idx2);
                const core::u32    body_a = swap_ab ? idx2 : idx1;
                const core::u32    body_b = swap_ab ? idx1 : idx2;
                const TrackedBody& tbA    = swap_ab ? tb2 : tb1;
                const TrackedBody& tbB    = swap_ab ? tb1 : tb2;
                const core::u32    subA   = swap_ab ? rem.sub2 : rem.sub1;
                const core::u32    subB   = swap_ab ? rem.sub1 : rem.sub2;
                const core::u64    skey   = (static_cast<core::u64>(subA) << 32u) | static_cast<core::u64>(subB);
                active_contacts.erase(ActiveContactKey{body_a, body_b, skey});

                const JPH::RVec3 pA = bi.GetPosition(tbA.jolt_id);
                const JPH::RVec3 pB = bi.GetPosition(tbB.jolt_id);
                const core::Vec3 mid{
                    0.5f * static_cast<core::f32>(pA.GetX() + pB.GetX()),
                    0.5f * static_cast<core::f32>(pA.GetY() + pB.GetY()),
                    0.5f * static_cast<core::f32>(pA.GetZ() + pB.GetZ())
                };
                const core::Vec3 diff{
                    static_cast<core::f32>(pB.GetX() - pA.GetX()),
                    static_cast<core::f32>(pB.GetY() - pA.GetY()),
                    static_cast<core::f32>(pB.GetZ() - pA.GetZ())
                };
                const core::Vec3 n = core::normalize_safe(diff, {0.0f, 1.0f, 0.0f});

                const core::f32 inv_m_a = (tbA.is_static == 0 && tbA.is_kinematic == 0 && tbA.mass > 1e-6f) ? (1.0f / tbA.mass) : 0.0f;
                const core::f32 inv_m_b = (tbB.is_static == 0 && tbB.is_kinematic == 0 && tbB.mass > 1e-6f) ? (1.0f / tbB.mass) : 0.0f;
                const core::f32 inv_m_sum = inv_m_a + inv_m_b;
                const core::f32 eff_mass = (inv_m_sum > 1e-12f) ? (1.0f / inv_m_sum) : 0.0f;

                const core::f32 inv_r_a = (tbA.characteristic_radius > 1e-6f) ? (1.0f / tbA.characteristic_radius) : 0.0f;
                const core::f32 inv_r_b = (tbB.characteristic_radius > 1e-6f) ? (1.0f / tbB.characteristic_radius) : 0.0f;
                const core::f32 inv_r_sum = inv_r_a + inv_r_b;
                const core::f32 eff_radius = (inv_r_sum > 1e-6f) ? (1.0f / inv_r_sum) : 0.5f;

                PhysicsContactEvent ev{};
                ev.sub_shape_key    = skey;
                ev.body_a           = body_a;
                ev.body_b           = body_b;
                ev.entity_a         = tbA.entity_id;
                ev.entity_b         = tbB.entity_id;
                ev.material_a       = tbA.material_id;
                ev.material_b       = tbB.material_id;
                ev.kind             = static_cast<core::u8>(ContactKind::Separate);
                ev.world_pos[0]     = core::canonical_zero(mid.x);
                ev.world_pos[1]     = core::canonical_zero(mid.y);
                ev.world_pos[2]     = core::canonical_zero(mid.z);
                ev.world_normal[0]  = core::canonical_zero(n.x);
                ev.world_normal[1]  = core::canonical_zero(n.y);
                ev.world_normal[2]  = core::canonical_zero(n.z);
                ev.effective_mass   = core::canonical_zero(eff_mass);
                ev.effective_radius = core::canonical_zero(eff_radius);
                merged_contacts.push_back(ev);
            }
        }

        std::sort(merged_contacts.begin(), merged_contacts.end(), contact_event_less);

        contact_total_count     = merged_contacts.size();
        contact_ring_count      = std::min<core::usize>(contact_total_count, kMaxContacts);
        contact_discarded_count = contact_total_count - contact_ring_count;
        for (core::usize i = 0; i < contact_ring_count; ++i) {
            contact_ring[i] = merged_contacts[i];
        }
    }

    void finalize_sensor_events() noexcept {
        step_sensor_events.clear();
        if (!pending_sensor_exits.empty()) {
            step_sensor_events.insert(step_sensor_events.end(),
                                      pending_sensor_exits.begin(),
                                      pending_sensor_exits.end());
            pending_sensor_exits.clear();
        }

        struct CanonicalSensorSample {
            core::u32 sensor_slot   = 0u;
            core::u32 other_slot    = 0u;
            core::u64 sub_shape_key = 0u;
            core::u8  kind          = 0u;
        };
        std::vector<CanonicalSensorSample> samples;

        auto ingest_pair = [&](JPH::BodyID b1, JPH::BodyID b2, core::u32 sub1, core::u32 sub2, core::u8 kind) noexcept {
            const core::u32 idx1 = find_tracked_index(b1);
            const core::u32 idx2 = find_tracked_index(b2);
            if (idx1 == 0xFFFFFFFFu || idx2 == 0xFFFFFFFFu) return;
            const TrackedBody& tb1 = bodies[idx1];
            const TrackedBody& tb2 = bodies[idx2];
            if (!ObjectLayers::is_layer_a(tb1.layer) || !ObjectLayers::is_layer_a(tb2.layer)) return;
            const bool s1 = (tb1.is_sensor != 0u);
            const bool s2 = (tb2.is_sensor != 0u);
            if (!s1 && !s2) return;
            const core::u32 sens_slot = s1 ? idx1 : idx2;
            const core::u32 oth_slot  = s1 ? idx2 : idx1;
            const core::u32 sub_sens  = s1 ? sub1 : sub2;
            const core::u32 sub_oth   = s1 ? sub2 : sub1;
            const core::u64 skey      = (static_cast<core::u64>(sub_sens) << 32u) | static_cast<core::u64>(sub_oth);
            samples.push_back(CanonicalSensorSample{sens_slot, oth_slot, skey, kind});
        };

        for (const auto& shard : contact_shards) {
            for (const auto& s : shard.sensor_samples) {
                ingest_pair(s.b1, s.b2, s.sub1, s.sub2, s.kind);
            }
            for (const auto& rem : shard.removals) {
                ingest_pair(rem.b1, rem.b2, rem.sub1, rem.sub2, static_cast<core::u8>(SensorEventKind::Exit));
            }
        }

        // Sort samples canonically before applying state transitions so 1T == MT order is 0-bit identical.
        std::sort(samples.begin(), samples.end(),
                  [](const CanonicalSensorSample& a, const CanonicalSensorSample& b) noexcept {
                      if (a.sensor_slot != b.sensor_slot) return a.sensor_slot < b.sensor_slot;
                      if (a.other_slot != b.other_slot) return a.other_slot < b.other_slot;
                      if (a.sub_shape_key != b.sub_shape_key) return a.sub_shape_key < b.sub_shape_key;
                      return a.kind < b.kind;
                  });

        for (const auto& s : samples) {
            const TrackedBody& tbS = bodies[s.sensor_slot];
            const TrackedBody& tbO = bodies[s.other_slot];
            const ActiveSensorKey key{s.sensor_slot, s.other_slot, s.sub_shape_key};
            SensorEvent ev{};
            ev.sensor        = BodyHandle{s.sensor_slot, tbS.generation};
            ev.other         = BodyHandle{s.other_slot, tbO.generation};
            ev.sensor_entity = tbS.entity_id;
            ev.other_entity  = tbO.entity_id;
            ev.sub_shape_key = s.sub_shape_key;
            ev.kind          = static_cast<SensorEventKind>(s.kind);

            if (ev.kind == SensorEventKind::Enter) {
                if (active_sensors.find(key) == active_sensors.end()) {
                    active_sensors.emplace(key, ev);
                    step_sensor_events.push_back(ev);
                }
            } else if (ev.kind == SensorEventKind::Stay) {
                active_sensors[key] = ev;
                step_sensor_events.push_back(ev);
            } else {
                auto it = active_sensors.find(key);
                if (it != active_sensors.end()) {
                    active_sensors.erase(it);
                    step_sensor_events.push_back(ev);
                }
            }
        }

        std::sort(step_sensor_events.begin(), step_sensor_events.end(), sensor_event_less);
    }

    [[nodiscard]] std::vector<SurfaceHit> collect_raycast_hits(core::Vec3 origin, core::Vec3 dir,
                                                               core::f32 max_dist,
                                                               bool static_only) const {
        std::vector<SurfaceHit> hits;
        if (!initialized) return hits;
        if (!finite_vec3(origin) || !finite_vec3(dir) ||
            !core::is_finite_f32(max_dist) || max_dist <= 0.0f) {
            return hits;
        }
        const core::f32 dir_len2 = core::length_sq(dir);
        if (!core::is_finite_f32(dir_len2) || dir_len2 <= 1e-12f) return hits;
        const core::Vec3 unit_dir = dir * (1.0f / core::det_sqrt(dir_len2));

        const JPH::RRayCast ray(
            JPH::RVec3(origin.x, origin.y, origin.z),
            to_jph(unit_dir * max_dist)
        );
        JPH::RayCastSettings rsettings;
        rsettings.mBackFaceModeTriangles = JPH::EBackFaceMode::IgnoreBackFaces;
        rsettings.mBackFaceModeConvex    = JPH::EBackFaceMode::IgnoreBackFaces;
        rsettings.mTreatConvexAsSolid    = true;

        JPH::AllHitCollisionCollector<JPH::CastRayCollector> collector;
        if (static_only) {
            RaycastStaticOnlyBPFilter  bp_filter;
            RaycastStaticOnlyObjFilter obj_filter;
            system.GetNarrowPhaseQuery().CastRay(ray, rsettings, collector, bp_filter, obj_filter);
        } else {
            RaycastLayerABPFilter  bp_filter;
            RaycastLayerAObjFilter obj_filter;
            system.GetNarrowPhaseQuery().CastRay(ray, rsettings, collector, bp_filter, obj_filter);
        }

        if (collector.mHits.empty()) return hits;

        hits.reserve(collector.mHits.size());
        const auto& lock_iface = system.GetBodyLockInterface();

        for (const auto& h : collector.mHits) {
            const core::u32 tracked_idx = find_tracked_index(h.mBodyID);
            if (tracked_idx == 0xFFFFFFFFu) continue;
            const TrackedBody& tb = bodies[tracked_idx];

            const JPH::RVec3 jhit = ray.GetPointOnRay(h.mFraction);
            const core::Vec3 hit_pos{
                static_cast<core::f32>(jhit.GetX()),
                static_cast<core::f32>(jhit.GetY()),
                static_cast<core::f32>(jhit.GetZ())
            };
            core::Vec3 hit_normal{0.0f, 1.0f, 0.0f};
            core::u32  tri_idx = 0xFFFFFFFFu;

            {
                JPH::BodyLockRead lock(lock_iface, h.mBodyID);
                if (lock.Succeeded()) {
                    const JPH::Body& body = lock.GetBody();
                    const JPH::Vec3 wn = body.GetWorldSpaceSurfaceNormal(h.mSubShapeID2, jhit);
                    hit_normal = core::normalize_safe(from_jph(wn), {0.0f, 1.0f, 0.0f});

                    const JPH::Shape* shape = body.GetShape();
                    if (shape != nullptr) {
                        if (shape->GetSubType() == JPH::EShapeSubType::Mesh) {
                            const auto* mshape = static_cast<const JPH::MeshShape*>(shape);
                            tri_idx = mshape->GetTriangleUserData(h.mSubShapeID2);
                        } else if (shape->GetSubType() == JPH::EShapeSubType::HeightField &&
                                   tb.hf_grid_w >= 2u && tb.hf_grid_h >= 2u) {
                            const core::f32 gx = (hit_pos.x - tb.hf_offset.x) / tb.hf_scale.x;
                            const core::f32 gz = (hit_pos.z - tb.hf_offset.z) / tb.hf_scale.z;
                            const core::f32 fx = core::det_floor(gx);
                            const core::f32 fz = core::det_floor(gz);
                            const core::u32 cx = static_cast<core::u32>(
                                std::clamp(static_cast<core::i32>(fx), 0, static_cast<core::i32>(tb.hf_grid_w) - 2));
                            const core::u32 cz = static_cast<core::u32>(
                                std::clamp(static_cast<core::i32>(fz), 0, static_cast<core::i32>(tb.hf_grid_h) - 2));
                            const core::f32 lx = gx - fx;
                            const core::f32 lz = gz - fz;
                            const core::u32 sub_tri = (lx + lz <= 1.0f) ? 0u : 1u;
                            tri_idx = (cz * (tb.hf_grid_w - 1u) + cx) * 2u + sub_tri;
                        } else {
                            tri_idx = h.mSubShapeID2.GetValue();
                        }
                    }
                }
            }

            SurfaceHit sh{};
            sh.body           = BodyHandle{tracked_idx, tb.generation};
            sh.user_id        = tb.user_id;
            sh.point          = hit_pos;
            sh.normal         = hit_normal;
            sh.hit_y          = hit_pos.y;
            sh.distance       = h.mFraction * max_dist;
            sh.triangle_index = tri_idx;
            sh.object_layer   = tb.layer;
            sh._pad0          = 0;
            hits.push_back(sh);
        }

        std::sort(hits.begin(), hits.end(), [](const SurfaceHit& a, const SurfaceHit& b) noexcept {
            if (a.distance != b.distance) return a.distance < b.distance;
            if (a.body.index != b.body.index) return a.body.index < b.body.index;
            if (a.body.generation != b.body.generation) return a.body.generation < b.body.generation;
            return a.triangle_index < b.triangle_index;
        });
        return hits;
    }
};

PhysicsWorld::PhysicsWorld() : impl_(std::make_unique<Impl>()) {}
PhysicsWorld::~PhysicsWorld() {
    if (impl_) {
        const bool release_runtime = impl_->owns_runtime_ref;
        if (impl_->initialized) {
            impl_->system.SetContactListener(nullptr);
            impl_->clear_all_joints_unlocked();
            impl_->visual.reset();
            impl_->chars.clear();
            impl_->bodies.clear();
        }
        impl_.reset();
        if (release_runtime) {
            shutdown_physics_runtime();
        }
    }
}
PhysicsWorld::PhysicsWorld(PhysicsWorld&&) noexcept = default;
PhysicsWorld& PhysicsWorld::operator=(PhysicsWorld&& other) noexcept {
    if (this != &other) {
        if (impl_) {
            const bool release_runtime = impl_->owns_runtime_ref;
            if (impl_->initialized) {
                impl_->system.SetContactListener(nullptr);
                impl_->clear_all_joints_unlocked();
                impl_->visual.reset();
                impl_->chars.clear();
                impl_->bodies.clear();
            }
            impl_.reset();
            if (release_runtime) {
                shutdown_physics_runtime();
            }
        }
        impl_ = std::move(other.impl_);
    }
    return *this;
}

bool PhysicsWorld::init(const PhysicsWorldConfig& cfg) noexcept {
    if (cfg.max_bodies == 0u ||
        cfg.max_bodies > JPH::BodyID::cMaxBodyIndex + 1u ||
        cfg.max_body_pairs == 0u ||
        cfg.max_contact_constraints == 0u ||
        !finite_vec3(cfg.gravity) ||
        cfg.temp_allocator_bytes == 0u ||
        cfg.temp_allocator_bytes > static_cast<core::usize>(std::numeric_limits<JPH::uint>::max())) {
        return false;
    }

    // Conservative lower bound matching Jolt's TempAllocatorImpl per-step preallocations
    // (ContactConstraintManager constraint buffer + BodyPair/IslandBuilder scratch) to avoid SIGABRT.
    const core::u64 constraint_slots = std::max<core::u64>(cfg.max_contact_constraints, 4u);
    const core::u64 pair_slots       = std::max<core::u64>(cfg.max_body_pairs, 16384u);
    const core::u64 min_temp_bytes   =
        constraint_slots * (static_cast<core::u64>(JPH::ContactConstraintManager::cMaxConstraintSize) + 32u) +
        pair_slots * 16u +
        static_cast<core::u64>(cfg.max_bodies) * 64u +
        (256u * 1024u);
    if (static_cast<core::u64>(cfg.temp_allocator_bytes) < min_temp_bytes) {
        return false;
    }

    const bool had_runtime_ref = (impl_ && impl_->owns_runtime_ref);
    if (!had_runtime_ref) {
        init_physics_runtime();
    }

    if (impl_ && impl_->initialized) {
        impl_->system.SetContactListener(nullptr);
        impl_->clear_all_joints_unlocked();
        impl_->visual.reset();
        impl_->chars.clear();
        impl_->bodies.clear();
    }
    impl_ = std::make_unique<Impl>();
    impl_->owns_runtime_ref     = true;
    impl_->cfg                  = cfg;
    impl_->next_jolt_body_index = 0u;
    impl_->temp_alloc = std::make_unique<JPH::TempAllocatorImpl>(static_cast<JPH::uint>(cfg.temp_allocator_bytes));

    if (cfg.num_threads <= 1) {
        impl_->job_system = std::make_unique<JPH::JobSystemSingleThreaded>(JPH::cMaxPhysicsJobs);
    } else {
        const int workers = static_cast<int>(cfg.num_threads - 1);
        impl_->job_system = std::make_unique<JPH::JobSystemThreadPool>(
            JPH::cMaxPhysicsJobs, JPH::cMaxPhysicsBarriers, workers
        );
    }

    impl_->system.Init(
        cfg.max_bodies, 0, cfg.max_body_pairs, cfg.max_contact_constraints,
        impl_->bp_interface, impl_->obj_vs_bp_filter, impl_->obj_pair_filter
    );

    JPH::PhysicsSettings settings = impl_->system.GetPhysicsSettings();
    settings.mNumVelocitySteps    = 10;
    settings.mNumPositionSteps    = 2;
    impl_->system.SetPhysicsSettings(settings);
    impl_->system.SetGravity(to_jph(cfg.gravity));
    impl_->contact_listener.impl = impl_.get();
    impl_->system.SetContactListener(&impl_->contact_listener);
    impl_->jolt_index_to_tracked.assign(cfg.max_bodies, 0xFFFFFFFFu);
    impl_->initialized = true;
    return true;
}

BodyHandle PhysicsWorld::add_static_box(core::Vec3 center, core::Vec3 half_extents) noexcept {
    return add_static_box(center, half_extents, BodyMaterialOptions::static_box_default());
}

BodyHandle PhysicsWorld::add_static_box(core::Vec3 center, core::Vec3 half_extents,
                                        const BodyMaterialOptions& material) noexcept {
    if (!impl_->initialized || !finite_vec3(center) || !finite_vec3(half_extents)) return {};
    if (half_extents.x <= 0.0f || half_extents.y <= 0.0f || half_extents.z <= 0.0f) return {};
    if (!valid_material_options(material)) return {};

    JPH::BoxShapeSettings shape_cfg(to_jph(half_extents));
    shape_cfg.SetEmbedded();
    auto shape_res = shape_cfg.Create();
    if (shape_res.HasError()) return {};

    JPH::BodyCreationSettings bcs(
        shape_res.Get(), JPH::RVec3(center.x, center.y, center.z), JPH::Quat::sIdentity(),
        JPH::EMotionType::Static, ObjectLayers::kStaticWorld
    );
    bcs.mFriction    = material.friction;
    bcs.mRestitution = material.restitution;

    JPH::BodyInterface& bi = impl_->system.GetBodyInterface();
    JPH::Body* body = impl_->create_jolt_body_a(bi, bcs);
    if (!body) return {};
    bi.AddBody(body->GetID(), JPH::EActivation::DontActivate);

    const core::u32 gen = impl_->alloc_next_gen();
    TrackedBody tb{};
    tb.jolt_id         = body->GetID();
    tb.generation      = gen;
    tb.layer           = ObjectLayers::kStaticWorld;
    tb.is_kinematic    = 0;
    tb.is_static       = 1;
    tb.shape_kind      = static_cast<core::u8>(TrackedShapeKind::Box);
    tb.dim0            = half_extents.x;
    tb.dim1            = half_extents.y;
    tb.dim2            = half_extents.z;
    tb.mass            = 0.0f;
    tb.friction        = material.friction;
    tb.restitution     = material.restitution;
    tb.linear_damping  = 0.0f;
    tb.angular_damping = 0.0f;
    tb.gravity_factor  = 0.0f;
    tb.static_pos      = center;
    tb.static_rot      = {0.0f, 0.0f, 0.0f, 1.0f};
    const core::u32 idx = impl_->register_tracked_body(tb);
    return BodyHandle{idx, gen};
}

BodyHandle PhysicsWorld::add_static_triangle_mesh(const core::Vec3* verts, core::usize vert_count,
                                                  const core::u32* indices, core::usize index_count,
                                                  const StaticTransform& transform,
                                                  core::u64 user_id) noexcept {
    if (!impl_->initialized || verts == nullptr || indices == nullptr) return {};
    if (vert_count < 3 || index_count < 3 || (index_count % 3) != 0) return {};
    if (!core::is_finite_f32(transform.pos.x) || !core::is_finite_f32(transform.pos.y) || !core::is_finite_f32(transform.pos.z)) return {};
    if (!core::is_finite_f32(transform.scale.x) || !core::is_finite_f32(transform.scale.y) || !core::is_finite_f32(transform.scale.z)) return {};
    if (std::fabs(transform.scale.x) < 1e-6f || std::fabs(transform.scale.y) < 1e-6f || std::fabs(transform.scale.z) < 1e-6f) return {};
    JPH::Quat jrot;
    if (!try_to_jph_quat(transform.rot, jrot)) return {};

    JPH::VertexList jph_verts;
    jph_verts.reserve(vert_count);
    std::vector<core::Vec3> saved_mesh_verts;
    saved_mesh_verts.reserve(vert_count);
    std::vector<core::u8> hash_buf;
    hash_buf.reserve(vert_count * 12 + index_count * 4 + 32);
    core::LeWriter hw(hash_buf);
    hw.write_u32(static_cast<core::u32>(vert_count));
    hw.write_u32(static_cast<core::u32>(index_count));

    for (core::usize i = 0; i < vert_count; ++i) {
        const core::Vec3& v = verts[i];
        if (!core::is_finite_f32(v.x) || !core::is_finite_f32(v.y) || !core::is_finite_f32(v.z)) return {};
        const core::f32 sx = v.x * transform.scale.x;
        const core::f32 sy = v.y * transform.scale.y;
        const core::f32 sz = v.z * transform.scale.z;
        jph_verts.push_back(JPH::Float3(sx, sy, sz));
        saved_mesh_verts.push_back({sx, sy, sz});
        hw.write_f32(sx);
        hw.write_f32(sy);
        hw.write_f32(sz);
    }

    const bool flip_winding = (transform.scale.x * transform.scale.y * transform.scale.z) < 0.0f;
    const core::usize tri_count = index_count / 3;
    JPH::IndexedTriangleList jph_tris;
    jph_tris.reserve(tri_count);
    std::vector<core::u32> saved_mesh_indices;
    saved_mesh_indices.reserve(index_count);
    for (core::usize t = 0; t < tri_count; ++t) {
        const core::u32 i0 = indices[t * 3 + 0];
        const core::u32 i1 = indices[t * 3 + (flip_winding ? 2 : 1)];
        const core::u32 i2 = indices[t * 3 + (flip_winding ? 1 : 2)];
        if (i0 >= vert_count || i1 >= vert_count || i2 >= vert_count) return {};
        JPH::IndexedTriangle tri(i0, i1, i2, 0u, static_cast<JPH::uint32>(t));
        jph_tris.push_back(tri);
        saved_mesh_indices.push_back(i0);
        saved_mesh_indices.push_back(i1);
        saved_mesh_indices.push_back(i2);
        hw.write_u32(i0);
        hw.write_u32(i1);
        hw.write_u32(i2);
    }

    JPH::MeshShapeSettings mesh_cfg(std::move(jph_verts), std::move(jph_tris));
    mesh_cfg.mPerTriangleUserData = true;
    mesh_cfg.SetEmbedded();
    auto shape_res = mesh_cfg.Create();
    if (shape_res.HasError()) return {};

    JPH::BodyCreationSettings bcs(
        shape_res.Get(),
        JPH::RVec3(transform.pos.x, transform.pos.y, transform.pos.z),
        jrot,
        JPH::EMotionType::Static,
        ObjectLayers::kStaticWorld
    );
    bcs.mFriction    = 0.7f;
    bcs.mRestitution = 0.05f;
    bcs.mUserData    = user_id;

    JPH::BodyInterface& bi = impl_->system.GetBodyInterface();
    JPH::Body* body = impl_->create_jolt_body_a(bi, bcs);
    if (!body) return {};
    bi.AddBody(body->GetID(), JPH::EActivation::DontActivate);

    const core::u32 gen = impl_->alloc_next_gen();
    TrackedBody tb{};
    tb.jolt_id        = body->GetID();
    tb.generation     = gen;
    tb.layer          = ObjectLayers::kStaticWorld;
    tb.is_kinematic   = 0;
    tb.is_static      = 1;
    tb.shape_kind     = static_cast<core::u8>(TrackedShapeKind::Mesh);
    tb.dim0           = static_cast<core::f32>(vert_count);
    tb.dim1           = static_cast<core::f32>(tri_count);
    tb.dim2           = 0.0f;
    tb.mass           = 0.0f;
    tb.friction       = bcs.mFriction;
    tb.restitution    = bcs.mRestitution;
    tb.gravity_factor = 0.0f;
    tb.user_id        = user_id;
    tb.entity_id      = static_cast<core::u32>(user_id & 0xFFFFFFFFu);
    tb.shape_hash     = core::xxh3_64(hash_buf.data(), hash_buf.size(), 0x4D455348534850ULL);
    tb.static_pos     = transform.pos;
    tb.static_rot     = from_jph(jrot);
    tb.mesh_verts     = std::move(saved_mesh_verts);
    tb.mesh_indices   = std::move(saved_mesh_indices);
    const core::u32 idx = impl_->register_tracked_body(tb);
    return BodyHandle{idx, gen};
}

BodyHandle PhysicsWorld::add_static_convex_hull(const core::Vec3* points, core::usize point_count,
                                                const StaticTransform& transform,
                                                core::u64 user_id) noexcept {
    if (!impl_->initialized || points == nullptr || point_count < 4) return {};
    if (!core::is_finite_f32(transform.pos.x) || !core::is_finite_f32(transform.pos.y) || !core::is_finite_f32(transform.pos.z)) return {};
    if (!core::is_finite_f32(transform.scale.x) || !core::is_finite_f32(transform.scale.y) || !core::is_finite_f32(transform.scale.z)) return {};
    if (std::fabs(transform.scale.x) < 1e-6f || std::fabs(transform.scale.y) < 1e-6f || std::fabs(transform.scale.z) < 1e-6f) return {};
    JPH::Quat jrot;
    if (!try_to_jph_quat(transform.rot, jrot)) return {};

    JPH::Array<JPH::Vec3> jph_pts;
    jph_pts.reserve(point_count);
    std::vector<core::Vec3> saved_hull_pts;
    saved_hull_pts.reserve(point_count);
    std::vector<core::u8> hash_buf;
    hash_buf.reserve(point_count * 12 + 16);
    core::LeWriter hw(hash_buf);
    hw.write_u32(static_cast<core::u32>(point_count));

    core::Vec3 mn{ 1e30f,  1e30f,  1e30f};
    core::Vec3 mx{-1e30f, -1e30f, -1e30f};
    for (core::usize i = 0; i < point_count; ++i) {
        const core::Vec3& p = points[i];
        if (!core::is_finite_f32(p.x) || !core::is_finite_f32(p.y) || !core::is_finite_f32(p.z)) return {};
        const core::f32 sx = p.x * transform.scale.x;
        const core::f32 sy = p.y * transform.scale.y;
        const core::f32 sz = p.z * transform.scale.z;
        jph_pts.push_back(JPH::Vec3(sx, sy, sz));
        saved_hull_pts.push_back({sx, sy, sz});
        mn.x = std::min(mn.x, sx); mn.y = std::min(mn.y, sy); mn.z = std::min(mn.z, sz);
        mx.x = std::max(mx.x, sx); mx.y = std::max(mx.y, sy); mx.z = std::max(mx.z, sz);
        hw.write_f32(sx);
        hw.write_f32(sy);
        hw.write_f32(sz);
    }

    const core::f32 min_ext = std::min(mx.x - mn.x, std::min(mx.y - mn.y, mx.z - mn.z));
    if (min_ext <= 1e-5f) return {};
    const core::f32 convex_radius = std::max(0.001f, std::min(JPH::cDefaultConvexRadius, 0.25f * min_ext));

    JPH::ConvexHullShapeSettings hull_cfg(jph_pts, convex_radius);
    hull_cfg.SetEmbedded();
    auto shape_res = hull_cfg.Create();
    if (shape_res.HasError()) return {};

    JPH::BodyCreationSettings bcs(
        shape_res.Get(),
        JPH::RVec3(transform.pos.x, transform.pos.y, transform.pos.z),
        jrot,
        JPH::EMotionType::Static,
        ObjectLayers::kStaticWorld
    );
    bcs.mFriction    = 0.7f;
    bcs.mRestitution = 0.05f;
    bcs.mUserData    = user_id;

    JPH::BodyInterface& bi = impl_->system.GetBodyInterface();
    JPH::Body* body = impl_->create_jolt_body_a(bi, bcs);
    if (!body) return {};
    bi.AddBody(body->GetID(), JPH::EActivation::DontActivate);

    const core::u32 gen = impl_->alloc_next_gen();
    TrackedBody tb{};
    tb.jolt_id        = body->GetID();
    tb.generation     = gen;
    tb.layer          = ObjectLayers::kStaticWorld;
    tb.is_kinematic   = 0;
    tb.is_static      = 1;
    tb.shape_kind     = static_cast<core::u8>(TrackedShapeKind::ConvexHull);
    tb.dim0           = mx.x - mn.x;
    tb.dim1           = mx.y - mn.y;
    tb.dim2           = mx.z - mn.z;
    tb.mass           = 0.0f;
    tb.friction       = bcs.mFriction;
    tb.restitution    = bcs.mRestitution;
    tb.gravity_factor = 0.0f;
    tb.user_id        = user_id;
    tb.entity_id      = static_cast<core::u32>(user_id & 0xFFFFFFFFu);
    tb.shape_hash     = core::xxh3_64(hash_buf.data(), hash_buf.size(), 0x48554C4C534850ULL);
    tb.static_pos     = transform.pos;
    tb.static_rot     = from_jph(jrot);
    tb.hull_points    = std::move(saved_hull_pts);
    const core::u32 idx = impl_->register_tracked_body(tb);
    return BodyHandle{idx, gen};
}

BodyHandle PhysicsWorld::add_static_heightfield(const core::f32* samples, core::u32 grid_w, core::u32 grid_h,
                                                core::Vec3 scale, core::Vec3 offset,
                                                core::u64 user_id) noexcept {
    if (!impl_->initialized || samples == nullptr || grid_w < 2 || grid_h < 2) return {};
    if (!core::is_finite_f32(scale.x) || !core::is_finite_f32(scale.y) || !core::is_finite_f32(scale.z)) return {};
    if (scale.x <= 1e-6f || scale.y <= 1e-6f || scale.z <= 1e-6f) return {};
    if (!core::is_finite_f32(offset.x) || !core::is_finite_f32(offset.y) || !core::is_finite_f32(offset.z)) return {};

    // Jolt HeightFieldShape requires a square grid of sample_count x sample_count where
    // sample_count / mBlockSize >= 2 (with mBlockSize = 2, any even sample_count >= 4 works).
    // Non-square or odd grids are padded cleanly with JPH::HeightFieldShapeConstants::cNoCollisionValue.
    const core::u32 max_dim = std::max(grid_w, grid_h);
    const core::u32 sample_count = std::max(4u, (max_dim + 1u) & ~1u);

    std::vector<core::f32> padded(static_cast<core::usize>(sample_count) * sample_count,
                                  JPH::HeightFieldShapeConstants::cNoCollisionValue);

    std::vector<core::u8> hash_buf;
    hash_buf.reserve(static_cast<core::usize>(grid_w) * grid_h * 4 + 32);
    core::LeWriter hw(hash_buf);
    hw.write_u32(grid_w);
    hw.write_u32(grid_h);
    hw.write_f32(scale.x); hw.write_f32(scale.y); hw.write_f32(scale.z);
    hw.write_f32(offset.x); hw.write_f32(offset.y); hw.write_f32(offset.z);

    for (core::u32 z = 0; z < grid_h; ++z) {
        for (core::u32 x = 0; x < grid_w; ++x) {
            const core::f32 h = samples[static_cast<core::usize>(z) * grid_w + x];
            if (!core::is_finite_f32(h)) return {};
            padded[static_cast<core::usize>(z) * sample_count + x] = h;
            hw.write_f32(h);
        }
    }

    JPH::HeightFieldShapeSettings hf_cfg(
        padded.data(),
        to_jph(offset),
        to_jph(scale),
        sample_count
    );
    hf_cfg.mBlockSize     = 2;
    hf_cfg.mBitsPerSample = 16;
    hf_cfg.SetEmbedded();
    auto shape_res = hf_cfg.Create();
    if (shape_res.HasError()) return {};

    JPH::BodyCreationSettings bcs(
        shape_res.Get(),
        JPH::RVec3::sZero(),
        JPH::Quat::sIdentity(),
        JPH::EMotionType::Static,
        ObjectLayers::kStaticWorld
    );
    bcs.mFriction    = 0.75f;
    bcs.mRestitution = 0.05f;
    bcs.mUserData    = user_id;

    JPH::BodyInterface& bi = impl_->system.GetBodyInterface();
    JPH::Body* body = impl_->create_jolt_body_a(bi, bcs);
    if (!body) return {};
    bi.AddBody(body->GetID(), JPH::EActivation::DontActivate);

    const core::u32 gen = impl_->alloc_next_gen();
    TrackedBody tb{};
    tb.jolt_id        = body->GetID();
    tb.generation     = gen;
    tb.layer          = ObjectLayers::kStaticWorld;
    tb.is_kinematic   = 0;
    tb.is_static      = 1;
    tb.shape_kind     = static_cast<core::u8>(TrackedShapeKind::HeightField);
    tb.dim0           = scale.x * static_cast<core::f32>(grid_w - 1);
    tb.dim1           = scale.y;
    tb.dim2           = scale.z * static_cast<core::f32>(grid_h - 1);
    tb.mass           = 0.0f;
    tb.friction       = bcs.mFriction;
    tb.restitution    = bcs.mRestitution;
    tb.gravity_factor = 0.0f;
    tb.user_id        = user_id;
    tb.entity_id      = static_cast<core::u32>(user_id & 0xFFFFFFFFu);
    tb.shape_hash     = core::xxh3_64(hash_buf.data(), hash_buf.size(), 0x484649454C4453ULL);
    tb.static_pos     = offset;
    tb.static_rot     = {0.0f, 0.0f, 0.0f, 1.0f};
    tb.hf_grid_w      = grid_w;
    tb.hf_grid_h      = grid_h;
    tb.hf_scale       = scale;
    tb.hf_offset      = offset;
    tb.hf_samples.assign(samples, samples + static_cast<core::usize>(grid_w) * grid_h);
    const core::u32 idx = impl_->register_tracked_body(tb);
    return BodyHandle{idx, gen};
}

bool PhysicsWorld::try_build_perimeter_walls(core::f32 half_extent, core::f32 wall_height) noexcept {
    if (!impl_->initialized) return false;
    if (!core::is_finite_f32(half_extent) || half_extent <= 0.0f ||
        !core::is_finite_f32(wall_height) || wall_height <= 0.0f) {
        return false;
    }
    if (impl_->system.GetNumBodies() + 5u > impl_->cfg.max_bodies ||
        impl_->available_layer_a_jolt_slots() < 5u) {
        return false;
    }

    const core::f32 thick = 1.0f;
    struct WallSpec { core::Vec3 center; core::Vec3 half; };
    const std::array<WallSpec, 5u> specs{{
        {{0.0f, -0.5f, 0.0f}, {half_extent + thick, 0.5f, half_extent + thick}},
        {{0.0f, wall_height * 0.5f,  half_extent + thick * 0.5f}, {half_extent + thick, wall_height * 0.5f, thick * 0.5f}},
        {{0.0f, wall_height * 0.5f, -half_extent - thick * 0.5f}, {half_extent + thick, wall_height * 0.5f, thick * 0.5f}},
        {{ half_extent + thick * 0.5f, wall_height * 0.5f, 0.0f}, {thick * 0.5f, wall_height * 0.5f, half_extent + thick}},
        {{-half_extent - thick * 0.5f, wall_height * 0.5f, 0.0f}, {thick * 0.5f, wall_height * 0.5f, half_extent + thick}},
    }};

    const BodyMaterialOptions mat = BodyMaterialOptions::static_box_default();
    std::array<JPH::ShapeRefC, 5u> shapes{};
    for (core::usize i = 0u; i < 5u; ++i) {
        JPH::BoxShapeSettings shape_cfg(to_jph(specs[i].half));
        shape_cfg.SetEmbedded();
        auto shape_res = shape_cfg.Create();
        if (shape_res.HasError()) return false;
        shapes[i] = shape_res.Get();
    }

    const core::u32 saved_next_jolt = impl_->next_jolt_body_index;
    const auto saved_jolt_free      = impl_->jolt_free_indices;
    const auto saved_jolt_seq       = impl_->jolt_seq_numbers;

    JPH::BodyInterface& bi = impl_->system.GetBodyInterface();
    std::array<JPH::Body*, 5u> staged{};
    core::usize created = 0u;
    for (core::usize i = 0u; i < 5u; ++i) {
        JPH::BodyCreationSettings bcs(
            shapes[i],
            JPH::RVec3(specs[i].center.x, specs[i].center.y, specs[i].center.z),
            JPH::Quat::sIdentity(),
            JPH::EMotionType::Static,
            ObjectLayers::kStaticWorld
        );
        bcs.mFriction    = mat.friction;
        bcs.mRestitution = mat.restitution;
        JPH::Body* body = impl_->create_jolt_body_a(bi, bcs);
        if (!body) {
            for (core::usize k = 0u; k < created; ++k) bi.DestroyBody(staged[k]->GetID());
            impl_->next_jolt_body_index = saved_next_jolt;
            impl_->jolt_free_indices    = saved_jolt_free;
            impl_->jolt_seq_numbers     = saved_jolt_seq;
            return false;
        }
        staged[created++] = body;
    }

    for (core::usize i = 0u; i < 5u; ++i) {
        bi.AddBody(staged[i]->GetID(), JPH::EActivation::DontActivate);
        const core::u32 gen = impl_->alloc_next_gen();
        TrackedBody tb{};
        tb.jolt_id        = staged[i]->GetID();
        tb.generation     = gen;
        tb.layer          = ObjectLayers::kStaticWorld;
        tb.is_kinematic   = 0;
        tb.is_static      = 1;
        tb.shape_kind     = static_cast<core::u8>(TrackedShapeKind::Box);
        tb.dim0           = specs[i].half.x;
        tb.dim1           = specs[i].half.y;
        tb.dim2           = specs[i].half.z;
        tb.mass           = 0.0f;
        tb.friction       = mat.friction;
        tb.restitution    = mat.restitution;
        tb.gravity_factor = 0.0f;
        tb.static_pos     = specs[i].center;
        tb.static_rot     = {0.0f, 0.0f, 0.0f, 1.0f};
        (void)impl_->register_tracked_body(tb);
    }
    return true;
}

void PhysicsWorld::build_perimeter_walls(core::f32 half_extent, core::f32 wall_height) noexcept {
    (void)try_build_perimeter_walls(half_extent, wall_height);
}

BodyHandle PhysicsWorld::add_dynamic_box(core::Vec3 pos, core::Vec3 half_extents, core::f32 mass,
                                         bool visual_layer_b) noexcept {
    return add_dynamic_box(pos, half_extents, mass, visual_layer_b, BodyMaterialOptions::dynamic_box_default());
}

BodyHandle PhysicsWorld::add_dynamic_box(core::Vec3 pos, core::Vec3 half_extents, core::f32 mass,
                                         bool visual_layer_b, const BodyMaterialOptions& material) noexcept {
    if (!impl_->initialized || !finite_vec3(pos) || !finite_vec3(half_extents)) return {};
    if (half_extents.x <= 0.0f || half_extents.y <= 0.0f || half_extents.z <= 0.0f) return {};
    if (!core::is_finite_f32(mass) || mass <= 0.0f || !valid_material_options(material)) return {};

    JPH::BoxShapeSettings shape_cfg(to_jph(half_extents));
    shape_cfg.SetEmbedded();
    auto shape_res = shape_cfg.Create();
    if (shape_res.HasError()) return {};

    if (visual_layer_b) {
        if (!impl_->ensure_visual_world()) return {};
        return impl_->visual->create_dynamic_body(shape_res.Get(), pos, mass, material);
    }

    JPH::BodyCreationSettings bcs(
        shape_res.Get(), JPH::RVec3(pos.x, pos.y, pos.z), JPH::Quat::sIdentity(),
        JPH::EMotionType::Dynamic, ObjectLayers::kGameplayDynamic
    );
    bcs.mOverrideMassProperties       = JPH::EOverrideMassProperties::CalculateInertia;
    bcs.mMassPropertiesOverride.mMass = mass;
    bcs.mLinearDamping                = material.linear_damping;
    bcs.mAngularDamping               = material.angular_damping;
    bcs.mFriction                     = material.friction;
    bcs.mRestitution                  = material.restitution;

    JPH::BodyInterface& bi = impl_->system.GetBodyInterface();
    JPH::Body* body = impl_->create_jolt_body_a(bi, bcs);
    if (!body) return {};
    bi.AddBody(body->GetID(), JPH::EActivation::Activate);

    const core::u32 gen = impl_->alloc_next_gen();
    TrackedBody tb{};
    tb.jolt_id               = body->GetID();
    tb.generation            = gen;
    tb.layer                 = ObjectLayers::kGameplayDynamic;
    tb.is_kinematic          = 0;
    tb.is_static             = 0;
    tb.shape_kind            = static_cast<core::u8>(TrackedShapeKind::Box);
    tb.dim0                  = half_extents.x;
    tb.dim1                  = half_extents.y;
    tb.dim2                  = half_extents.z;
    tb.mass                  = mass;
    tb.friction              = material.friction;
    tb.restitution           = material.restitution;
    tb.linear_damping        = material.linear_damping;
    tb.angular_damping       = material.angular_damping;
    tb.characteristic_radius = std::min(half_extents.x, std::min(half_extents.y, half_extents.z));
    tb.gravity_factor        = 1.0f;
    if (const auto* mp = body->GetMotionPropertiesUnchecked()) {
        const JPH::Vec3 ii = mp->GetInverseInertiaDiagonal();
        tb.inv_inertia[0] = ii.GetX();
        tb.inv_inertia[1] = ii.GetY();
        tb.inv_inertia[2] = ii.GetZ();
    }
    const core::u32 idx = impl_->register_tracked_body(tb);
    return BodyHandle{idx, gen};
}

BodyHandle PhysicsWorld::add_dynamic_sphere(core::Vec3 pos, core::f32 radius, core::f32 mass,
                                            bool visual_layer_b) noexcept {
    return add_dynamic_sphere(pos, radius, mass, visual_layer_b, BodyMaterialOptions::dynamic_sphere_default());
}

BodyHandle PhysicsWorld::add_dynamic_sphere(core::Vec3 pos, core::f32 radius, core::f32 mass,
                                            bool visual_layer_b, const BodyMaterialOptions& material) noexcept {
    if (!impl_->initialized || !finite_vec3(pos)) return {};
    if (!core::is_finite_f32(radius) || radius <= 0.0f) return {};
    if (!core::is_finite_f32(mass) || mass <= 0.0f || !valid_material_options(material)) return {};

    JPH::SphereShapeSettings shape_cfg(radius);
    shape_cfg.SetEmbedded();
    auto shape_res = shape_cfg.Create();
    if (shape_res.HasError()) return {};

    if (visual_layer_b) {
        if (!impl_->ensure_visual_world()) return {};
        return impl_->visual->create_dynamic_body(shape_res.Get(), pos, mass, material);
    }

    JPH::BodyCreationSettings bcs(
        shape_res.Get(), JPH::RVec3(pos.x, pos.y, pos.z), JPH::Quat::sIdentity(),
        JPH::EMotionType::Dynamic, ObjectLayers::kGameplayDynamic
    );
    bcs.mOverrideMassProperties       = JPH::EOverrideMassProperties::CalculateInertia;
    bcs.mMassPropertiesOverride.mMass = mass;
    bcs.mLinearDamping                = material.linear_damping;
    bcs.mAngularDamping               = material.angular_damping;
    bcs.mFriction                     = material.friction;
    bcs.mRestitution                  = material.restitution;

    JPH::BodyInterface& bi = impl_->system.GetBodyInterface();
    JPH::Body* body = impl_->create_jolt_body_a(bi, bcs);
    if (!body) return {};
    bi.AddBody(body->GetID(), JPH::EActivation::Activate);

    const core::u32 gen = impl_->alloc_next_gen();
    TrackedBody tb{};
    tb.jolt_id               = body->GetID();
    tb.generation            = gen;
    tb.layer                 = ObjectLayers::kGameplayDynamic;
    tb.is_kinematic          = 0;
    tb.is_static             = 0;
    tb.shape_kind            = static_cast<core::u8>(TrackedShapeKind::Sphere);
    tb.dim0                  = radius;
    tb.dim1                  = 0.0f;
    tb.dim2                  = 0.0f;
    tb.mass                  = mass;
    tb.friction              = material.friction;
    tb.restitution           = material.restitution;
    tb.linear_damping        = material.linear_damping;
    tb.angular_damping       = material.angular_damping;
    tb.characteristic_radius = radius;
    tb.gravity_factor        = 1.0f;
    if (const auto* mp = body->GetMotionPropertiesUnchecked()) {
        const JPH::Vec3 ii = mp->GetInverseInertiaDiagonal();
        tb.inv_inertia[0] = ii.GetX();
        tb.inv_inertia[1] = ii.GetY();
        tb.inv_inertia[2] = ii.GetZ();
    }
    const core::u32 idx = impl_->register_tracked_body(tb);
    return BodyHandle{idx, gen};
}

BodyHandle PhysicsWorld::add_kinematic_box(core::Vec3 pos, core::Vec3 half_extents) noexcept {
    return add_kinematic_box(pos, half_extents, BodyMaterialOptions::kinematic_box_default());
}

BodyHandle PhysicsWorld::add_kinematic_box(core::Vec3 pos, core::Vec3 half_extents,
                                           const BodyMaterialOptions& material) noexcept {
    if (!impl_->initialized || !finite_vec3(pos) || !finite_vec3(half_extents)) return {};
    if (half_extents.x <= 0.0f || half_extents.y <= 0.0f || half_extents.z <= 0.0f) return {};
    if (!valid_material_options(material)) return {};

    JPH::BoxShapeSettings shape_cfg(to_jph(half_extents));
    shape_cfg.SetEmbedded();
    auto shape_res = shape_cfg.Create();
    if (shape_res.HasError()) return {};

    JPH::BodyCreationSettings bcs(
        shape_res.Get(), JPH::RVec3(pos.x, pos.y, pos.z), JPH::Quat::sIdentity(),
        JPH::EMotionType::Kinematic, ObjectLayers::kGameplayKinematic
    );
    bcs.mFriction    = material.friction;
    bcs.mRestitution = material.restitution;

    JPH::BodyInterface& bi = impl_->system.GetBodyInterface();
    JPH::Body* body = impl_->create_jolt_body_a(bi, bcs);
    if (!body) return {};
    bi.AddBody(body->GetID(), JPH::EActivation::Activate);

    const core::u32 gen = impl_->alloc_next_gen();
    TrackedBody tb{};
    tb.jolt_id        = body->GetID();
    tb.generation     = gen;
    tb.layer          = ObjectLayers::kGameplayKinematic;
    tb.is_kinematic   = 1;
    tb.is_static      = 0;
    tb.shape_kind     = static_cast<core::u8>(TrackedShapeKind::Box);
    tb.dim0           = half_extents.x;
    tb.dim1           = half_extents.y;
    tb.dim2           = half_extents.z;
    tb.mass           = 0.0f;
    tb.friction       = material.friction;
    tb.restitution    = material.restitution;
    tb.gravity_factor = 1.0f;
    const core::u32 idx = impl_->register_tracked_body(tb);
    return BodyHandle{idx, gen};
}

BodyHandle PhysicsWorld::add_body(const BodyDesc& desc) noexcept {
    if (!impl_ || !impl_->initialized) return {};
    if (!finite_vec3(desc.position) || !finite_vec3(desc.linear_velocity) ||
        !finite_vec3(desc.angular_velocity) || !valid_material_options(desc.material)) {
        return {};
    }
    JPH::Quat jrot;
    if (!try_to_jph_quat(desc.rotation, jrot)) return {};

    if (desc.motion_type != BodyMotionType::Static &&
        desc.motion_type != BodyMotionType::Kinematic &&
        desc.motion_type != BodyMotionType::Dynamic) {
        return {};
    }
    if (desc.is_sensor != 0u && desc.visual_layer_b != 0u) return {};
    if (desc.visual_layer_b != 0u && desc.motion_type != BodyMotionType::Dynamic) return {};
    if (desc.motion_type == BodyMotionType::Dynamic &&
        (!core::is_finite_f32(desc.mass) || desc.mass <= 0.0f)) {
        return {};
    }

    JPH::ShapeRefC shape;
    TrackedShapeKind tsk = TrackedShapeKind::Box;
    core::f32 dim0 = 0.0f, dim1 = 0.0f, dim2 = 0.0f;
    core::f32 char_radius = 0.0f;
    core::f32 eff_convex_radius = 0.0f;
    core::u64 shape_hash = 0u;
    std::vector<core::Vec3> canonical_hull;

    if (desc.shape_kind == BodyShapeKind::Box) {
        if (!finite_vec3(desc.half_extents) ||
            desc.half_extents.x <= 0.0f || desc.half_extents.y <= 0.0f || desc.half_extents.z <= 0.0f) {
            return {};
        }
        JPH::BoxShapeSettings scfg(to_jph(desc.half_extents));
        scfg.SetEmbedded();
        auto sr = scfg.Create();
        if (sr.HasError()) return {};
        shape       = sr.Get();
        tsk         = TrackedShapeKind::Box;
        dim0        = desc.half_extents.x;
        dim1        = desc.half_extents.y;
        dim2        = desc.half_extents.z;
        char_radius = std::min(dim0, std::min(dim1, dim2));
    } else if (desc.shape_kind == BodyShapeKind::Sphere) {
        if (!core::is_finite_f32(desc.radius) || desc.radius <= 0.0f) return {};
        JPH::SphereShapeSettings scfg(desc.radius);
        scfg.SetEmbedded();
        auto sr = scfg.Create();
        if (sr.HasError()) return {};
        shape       = sr.Get();
        tsk         = TrackedShapeKind::Sphere;
        dim0        = desc.radius;
        char_radius = desc.radius;
    } else if (desc.shape_kind == BodyShapeKind::Capsule) {
        if (!core::is_finite_f32(desc.radius) || desc.radius <= 0.0f ||
            !core::is_finite_f32(desc.half_height) || desc.half_height <= 0.0f) {
            return {};
        }
        JPH::CapsuleShapeSettings scfg(desc.half_height, desc.radius);
        scfg.SetEmbedded();
        auto sr = scfg.Create();
        if (sr.HasError()) return {};
        shape       = sr.Get();
        tsk         = TrackedShapeKind::Capsule;
        dim0        = desc.radius;
        dim1        = desc.half_height;
        char_radius = desc.radius;
    } else if (desc.shape_kind == BodyShapeKind::ConvexHull) {
        if (!core::is_finite_f32(desc.convex_radius) || desc.convex_radius < 0.0f) return {};
        core::Vec3 mn{}, mx{};
        if (!canonicalize_convex_hull_points(desc.hull_points, desc.hull_point_count,
                                             {1.0f, 1.0f, 1.0f}, canonical_hull, mn, mx)) {
            return {};
        }
        const core::f32 min_ext = std::min(mx.x - mn.x, std::min(mx.y - mn.y, mx.z - mn.z));
        const bool is_static_v4_hull =
            (desc.visual_layer_b == 0u && desc.motion_type == BodyMotionType::Static && desc.is_sensor == 0u);
        if (is_static_v4_hull) {
            eff_convex_radius = std::max(0.001f, std::min(JPH::cDefaultConvexRadius, 0.25f * min_ext));
        } else {
            eff_convex_radius = (desc.convex_radius == 0.0f)
                ? 0.0f
                : std::min(desc.convex_radius, std::max(0.001f, 0.25f * min_ext));
        }

        JPH::Array<JPH::Vec3> jpts;
        jpts.reserve(canonical_hull.size());
        for (const auto& p : canonical_hull) {
            jpts.push_back(JPH::Vec3(p.x, p.y, p.z));
        }
        JPH::ConvexHullShapeSettings hcfg(jpts, eff_convex_radius);
        hcfg.SetEmbedded();
        auto sr = hcfg.Create();
        if (sr.HasError()) return {};
        if (sr.Get()->GetVolume() <= 1e-7f) return {};
        shape       = sr.Get();
        tsk         = TrackedShapeKind::ConvexHull;
        dim0        = mx.x - mn.x;
        dim1        = mx.y - mn.y;
        dim2        = mx.z - mn.z;
        char_radius = 0.5f * std::max(min_ext, 1e-3f);
        const bool hash_ok = is_static_v4_hull
            ? Impl::recompute_hull_shape_hash(canonical_hull, shape_hash)
            : Impl::recompute_v5_hull_shape_hash(canonical_hull, eff_convex_radius, shape_hash);
        if (!hash_ok) return {};
    } else {
        return {};
    }

    if (desc.visual_layer_b != 0u) {
        if (!impl_->ensure_visual_world()) return {};
        BodyHandle vh = impl_->visual->create_dynamic_body(shape, desc.position, desc.mass, desc.material);
        if (!vh.valid()) return {};
        if (TrackedBodyB* vtb = impl_->resolve_body_b(vh)) {
            JPH::BodyInterface& vbi = impl_->visual->system.GetBodyInterface();
            vbi.SetPositionAndRotation(vtb->jolt_id,
                                       JPH::RVec3(desc.position.x, desc.position.y, desc.position.z),
                                       jrot, JPH::EActivation::Activate);
            vbi.SetLinearAndAngularVelocity(vtb->jolt_id, to_jph(desc.linear_velocity), to_jph(desc.angular_velocity));
            vtb->entity_id   = desc.entity_id;
            vtb->material_id = desc.material_id;
            vtb->user_id     = desc.user_id;
        }
        return vh;
    }

    const bool is_sensor = (desc.is_sensor != 0u);
    JPH::EMotionType mtype = JPH::EMotionType::Dynamic;
    core::u16 layer = ObjectLayers::kGameplayDynamic;
    if (desc.motion_type == BodyMotionType::Static) {
        mtype = JPH::EMotionType::Static;
        layer = is_sensor ? ObjectLayers::kGameplaySensor : ObjectLayers::kStaticWorld;
    } else if (desc.motion_type == BodyMotionType::Kinematic) {
        mtype = JPH::EMotionType::Kinematic;
        layer = is_sensor ? ObjectLayers::kGameplaySensor : ObjectLayers::kGameplayKinematic;
    } else {
        mtype = JPH::EMotionType::Dynamic;
        layer = is_sensor ? ObjectLayers::kGameplaySensor : ObjectLayers::kGameplayDynamic;
    }

    const BodyMaterialOptions mat = canonicalize_material(desc.material);

    JPH::BodyCreationSettings bcs(
        shape, JPH::RVec3(desc.position.x, desc.position.y, desc.position.z), jrot, mtype, layer
    );
    bcs.mIsSensor    = is_sensor;
    bcs.mFriction    = mat.friction;
    bcs.mRestitution = mat.restitution;
    bcs.mUserData    = desc.user_id;
    if (mtype == JPH::EMotionType::Kinematic && is_sensor) {
        bcs.mCollideKinematicVsNonDynamic = true;
    }
    if (mtype == JPH::EMotionType::Dynamic) {
        bcs.mOverrideMassProperties       = JPH::EOverrideMassProperties::CalculateInertia;
        bcs.mMassPropertiesOverride.mMass = desc.mass;
        bcs.mLinearDamping                = mat.linear_damping;
        bcs.mAngularDamping               = mat.angular_damping;
        bcs.mLinearVelocity               = to_jph(desc.linear_velocity);
        bcs.mAngularVelocity              = to_jph(desc.angular_velocity);
    } else if (mtype == JPH::EMotionType::Kinematic) {
        bcs.mLinearVelocity  = to_jph(desc.linear_velocity);
        bcs.mAngularVelocity = to_jph(desc.angular_velocity);
    }

    JPH::BodyInterface& bi = impl_->system.GetBodyInterface();
    JPH::Body* body = impl_->create_jolt_body_a(bi, bcs);
    if (!body) return {};
    bi.AddBody(body->GetID(),
               (mtype == JPH::EMotionType::Static) ? JPH::EActivation::DontActivate : JPH::EActivation::Activate);

    const core::u32 gen = impl_->alloc_next_gen();
    TrackedBody tb{};
    tb.jolt_id               = body->GetID();
    tb.generation            = gen;
    tb.layer                 = layer;
    tb.is_kinematic          = (mtype == JPH::EMotionType::Kinematic) ? 1u : 0u;
    tb.is_static             = (mtype == JPH::EMotionType::Static) ? 1u : 0u;
    tb.is_sensor             = is_sensor ? 1u : 0u;
    tb.shape_kind            = static_cast<core::u8>(tsk);
    tb.dim0                  = dim0;
    tb.dim1                  = dim1;
    tb.dim2                  = dim2;
    tb.mass                  = (mtype == JPH::EMotionType::Dynamic) ? desc.mass : 0.0f;
    tb.friction              = mat.friction;
    tb.restitution           = mat.restitution;
    tb.linear_damping        = (mtype == JPH::EMotionType::Dynamic) ? mat.linear_damping : 0.0f;
    tb.angular_damping       = (mtype == JPH::EMotionType::Dynamic) ? mat.angular_damping : 0.0f;
    tb.characteristic_radius = char_radius;
    tb.convex_radius         = eff_convex_radius;
    tb.gravity_factor        = (mtype == JPH::EMotionType::Static) ? 0.0f : 1.0f;
    tb.entity_id             = desc.entity_id;
    tb.material_id           = desc.material_id;
    tb.user_id               = desc.user_id;
    tb.shape_hash            = shape_hash;
    if (mtype == JPH::EMotionType::Static) {
        tb.static_pos = desc.position;
        tb.static_rot = from_jph(jrot);
    }
    tb.hull_points           = std::move(canonical_hull);
    if (mtype == JPH::EMotionType::Dynamic) {
        if (const auto* mp = body->GetMotionPropertiesUnchecked()) {
            const JPH::Vec3 ii = mp->GetInverseInertiaDiagonal();
            tb.inv_inertia[0] = ii.GetX();
            tb.inv_inertia[1] = ii.GetY();
            tb.inv_inertia[2] = ii.GetZ();
        }
    }
    const core::u32 idx = impl_->register_tracked_body(tb);
    return BodyHandle{idx, gen};
}

BodyHandle PhysicsWorld::add_dynamic_capsule(core::Vec3 pos, core::f32 radius, core::f32 half_height,
                                             core::f32 mass, bool visual_layer_b) noexcept {
    return add_dynamic_capsule(pos, radius, half_height, mass, visual_layer_b,
                               BodyMaterialOptions::dynamic_box_default(), {}, {});
}

BodyHandle PhysicsWorld::add_dynamic_capsule(core::Vec3 pos, core::f32 radius, core::f32 half_height,
                                             core::f32 mass, bool visual_layer_b,
                                             const BodyMaterialOptions& material,
                                             core::Vec3 linear_velocity, core::Vec3 angular_velocity) noexcept {
    BodyDesc d{};
    d.position         = pos;
    d.linear_velocity  = linear_velocity;
    d.angular_velocity = angular_velocity;
    d.radius           = radius;
    d.half_height      = half_height;
    d.mass             = mass;
    d.material         = material;
    d.shape_kind       = BodyShapeKind::Capsule;
    d.motion_type      = BodyMotionType::Dynamic;
    d.visual_layer_b   = visual_layer_b ? 1u : 0u;
    return add_body(d);
}

BodyHandle PhysicsWorld::add_dynamic_convex_hull(core::Vec3 pos, const core::Vec3* points, core::usize point_count,
                                                 core::f32 mass, const BodyMaterialOptions& material,
                                                 core::Vec3 linear_velocity, core::Vec3 angular_velocity,
                                                 core::Quat rot, core::u64 user_id) noexcept {
    BodyDesc d{};
    d.position         = pos;
    d.rotation         = rot;
    d.linear_velocity  = linear_velocity;
    d.angular_velocity = angular_velocity;
    d.mass             = mass;
    d.material         = material;
    d.user_id          = user_id;
    d.entity_id        = static_cast<core::u32>(user_id & 0xFFFFFFFFu);
    d.shape_kind       = BodyShapeKind::ConvexHull;
    d.motion_type      = BodyMotionType::Dynamic;
    d.hull_points      = points;
    d.hull_point_count = point_count;
    return add_body(d);
}

BodyHandle PhysicsWorld::add_sensor_box(core::Vec3 center, core::Vec3 half_extents,
                                        core::Quat rot, core::u64 user_id) noexcept {
    BodyDesc d{};
    d.position     = center;
    d.rotation     = rot;
    d.half_extents = half_extents;
    d.material     = BodyMaterialOptions::static_box_default();
    d.user_id      = user_id;
    d.entity_id    = static_cast<core::u32>(user_id & 0xFFFFFFFFu);
    d.shape_kind   = BodyShapeKind::Box;
    d.motion_type  = BodyMotionType::Static;
    d.is_sensor    = 1u;
    return add_body(d);
}

BodyHandle PhysicsWorld::add_sensor_sphere(core::Vec3 center, core::f32 radius, core::u64 user_id) noexcept {
    BodyDesc d{};
    d.position    = center;
    d.radius      = radius;
    d.material    = BodyMaterialOptions::static_box_default();
    d.user_id     = user_id;
    d.entity_id   = static_cast<core::u32>(user_id & 0xFFFFFFFFu);
    d.shape_kind  = BodyShapeKind::Sphere;
    d.motion_type = BodyMotionType::Static;
    d.is_sensor   = 1u;
    return add_body(d);
}

BodyHandle PhysicsWorld::add_sensor_capsule(core::Vec3 center, core::f32 radius, core::f32 half_height,
                                            core::Quat rot, core::u64 user_id) noexcept {
    BodyDesc d{};
    d.position    = center;
    d.rotation    = rot;
    d.radius      = radius;
    d.half_height = half_height;
    d.material    = BodyMaterialOptions::static_box_default();
    d.user_id     = user_id;
    d.entity_id   = static_cast<core::u32>(user_id & 0xFFFFFFFFu);
    d.shape_kind  = BodyShapeKind::Capsule;
    d.motion_type = BodyMotionType::Static;
    d.is_sensor   = 1u;
    return add_body(d);
}

BodyHandle PhysicsWorld::add_sensor_convex_hull(core::Vec3 center, const core::Vec3* points, core::usize point_count,
                                                core::Quat rot, core::u64 user_id) noexcept {
    BodyDesc d{};
    d.position         = center;
    d.rotation         = rot;
    d.material         = BodyMaterialOptions::static_box_default();
    d.user_id          = user_id;
    d.entity_id        = static_cast<core::u32>(user_id & 0xFFFFFFFFu);
    d.shape_kind       = BodyShapeKind::ConvexHull;
    d.motion_type      = BodyMotionType::Static;
    d.is_sensor        = 1u;
    d.hull_points      = points;
    d.hull_point_count = point_count;
    return add_body(d);
}

JointHandle PhysicsWorld::add_joint(const JointDesc& desc) noexcept {
    if (!impl_ || !impl_->initialized) return {};
    if (!validate_joint_desc(desc)) {
        ++impl_->invalid_handle_ops;
        return {};
    }
    if (desc.body_a.is_visual_layer_b() || desc.body_b.is_visual_layer_b()) {
        ++impl_->invalid_handle_ops;
        return {};
    }
    TrackedBody* ba = impl_->resolve_body_a(desc.body_a);
    TrackedBody* bb = impl_->resolve_body_a(desc.body_b);
    if (!ba || !bb || desc.body_a.index == desc.body_b.index) {
        ++impl_->invalid_handle_ops;
        return {};
    }
    if (ba->is_sensor != 0u || bb->is_sensor != 0u ||
        (ba->is_static != 0u && bb->is_static != 0u)) {
        ++impl_->invalid_handle_ops;
        return {};
    }
    const core::usize max_joint_slots = static_cast<core::usize>(impl_->cfg.max_bodies) * 4u;
    if (impl_->free_joint_slots.empty() && impl_->joints.size() >= max_joint_slots) {
        return {};
    }

    const JointDesc cdesc = canonicalize_joint_desc(desc);
    const JPH::BodyID lock_ids[2] = {ba->jolt_id, bb->jolt_id};
    JPH::Ref<JPH::TwoBodyConstraint> c;
    JPH::RVec3 pa{}, pb{};
    JPH::Quat  qa = JPH::Quat::sIdentity(), qb = JPH::Quat::sIdentity();
    JointDesc stored_desc = cdesc;
    {
        // BodyLockMultiWrite deduplicates & sorts per-body mutex buckets via MutexMask,
        // preventing EDEADLK when two distinct BodyIDs hash to the same SharedMutex bucket
        // (e.g. indices 1 and 9 on 4-vCPU hosts where Jolt allocates 8 body mutexes).
        JPH::BodyLockMultiWrite lock(impl_->system.GetBodyLockInterface(), lock_ids, 2);
        JPH::Body* jb_a = lock.GetBody(0);
        JPH::Body* jb_b = lock.GetBody(1);
        if (!jb_a || !jb_b) return {};

        c = build_jolt_joint(cdesc, *jb_a, *jb_b);
        if (!c) return {};

        // Synchronize clamped Jolt motor targets back into stored_desc so AEP5 and Jolt stream match bit-for-bit
        if (stored_desc.kind == JointKind::Hinge) {
            const auto* hc = static_cast<const JPH::HingeConstraint*>(c.GetPtr());
            stored_desc.motor.target_velocity = core::canonical_zero(hc->GetTargetAngularVelocity());
            stored_desc.motor.target_position = core::canonical_zero(hc->GetTargetAngle());
        } else if (stored_desc.kind == JointKind::Slider) {
            const auto* sc = static_cast<const JPH::SliderConstraint*>(c.GetPtr());
            stored_desc.motor.target_velocity = core::canonical_zero(sc->GetTargetVelocity());
            stored_desc.motor.target_position = core::canonical_zero(sc->GetTargetPosition());
        }

        pa = jb_a->GetPosition();
        qa = jb_a->GetRotation();
        pb = jb_b->GetPosition();
        qb = jb_b->GetRotation();
    }

    impl_->system.AddConstraint(c.GetPtr());

    const core::u32 gen = impl_->alloc_next_gen();
    TrackedJoint tj{};
    tj.constraint      = std::move(c);
    tj.generation      = gen;
    tj.creation_seq    = impl_->next_joint_seq++;
    tj.body_a_slot     = cdesc.body_a.index;
    tj.body_b_slot     = cdesc.body_b.index;
    tj.body_a_join_pos = canonicalize_vec3({static_cast<core::f32>(pa.GetX()), static_cast<core::f32>(pa.GetY()), static_cast<core::f32>(pa.GetZ())});
    tj.body_a_join_rot = canonicalize_quat(from_jph(qa));
    tj.body_b_join_pos = canonicalize_vec3({static_cast<core::f32>(pb.GetX()), static_cast<core::f32>(pb.GetY()), static_cast<core::f32>(pb.GetZ())});
    tj.body_b_join_rot = canonicalize_quat(from_jph(qb));
    tj.desc            = stored_desc;
    tj.alive           = true;

    core::u32 jslot = 0u;
    if (!impl_->free_joint_slots.empty()) {
        jslot = impl_->free_joint_slots.back();
        impl_->free_joint_slots.pop_back();
        impl_->joints[jslot] = std::move(tj);
    } else {
        jslot = static_cast<core::u32>(impl_->joints.size());
        impl_->joints.push_back(std::move(tj));
    }
    impl_->active_joint_order.push_back(jslot);
    ++impl_->alive_joint_count;
    ba->attached_joints.push_back(jslot);
    bb->attached_joints.push_back(jslot);
    impl_->topology_dirty       = true;
    impl_->topology_bytes_dirty = true;
    return JointHandle{jslot, gen};
}

bool PhysicsWorld::remove_joint(JointHandle jh) noexcept {
    if (!impl_ || !impl_->initialized) return false;
    if (!impl_->resolve_joint(jh)) {
        ++impl_->invalid_handle_ops;
        return false;
    }
    return impl_->remove_joint_by_slot(jh.index);
}

bool PhysicsWorld::try_set_joint_motor(JointHandle jh, JointMotorMode mode,
                                       core::f32 target_velocity, core::f32 target_position) noexcept {
    if (!impl_ || !impl_->initialized) return false;
    if ((mode != JointMotorMode::Off && mode != JointMotorMode::Velocity && mode != JointMotorMode::Position) ||
        !core::is_finite_f32(target_velocity) || !core::is_finite_f32(target_position)) {
        ++impl_->invalid_handle_ops;
        return false;
    }
    TrackedJoint* tj = impl_->resolve_joint(jh);
    if (!tj) {
        ++impl_->invalid_handle_ops;
        return false;
    }
    const core::f32 c_vel = core::canonical_zero(target_velocity);
    const core::f32 c_pos = core::canonical_zero(target_position);
    core::f32 eff_vel = c_vel;
    core::f32 eff_pos = c_pos;
    if (tj->desc.kind == JointKind::Hinge) {
        auto* hc = static_cast<JPH::HingeConstraint*>(tj->constraint.GetPtr());
        hc->SetTargetAngularVelocity(c_vel);
        hc->SetTargetAngle(c_pos);
        if (mode == JointMotorMode::Velocity) {
            hc->SetMotorState(JPH::EMotorState::Velocity);
        } else if (mode == JointMotorMode::Position) {
            hc->SetMotorState(JPH::EMotorState::Position);
        } else {
            hc->SetMotorState(JPH::EMotorState::Off);
        }
        eff_vel = core::canonical_zero(hc->GetTargetAngularVelocity());
        eff_pos = core::canonical_zero(hc->GetTargetAngle());
    } else if (tj->desc.kind == JointKind::Slider) {
        auto* sc = static_cast<JPH::SliderConstraint*>(tj->constraint.GetPtr());
        sc->SetTargetVelocity(c_vel);
        sc->SetTargetPosition(c_pos);
        if (mode == JointMotorMode::Velocity) {
            sc->SetMotorState(JPH::EMotorState::Velocity);
        } else if (mode == JointMotorMode::Position) {
            sc->SetMotorState(JPH::EMotorState::Position);
        } else {
            sc->SetMotorState(JPH::EMotorState::Off);
        }
        eff_vel = core::canonical_zero(sc->GetTargetVelocity());
        eff_pos = core::canonical_zero(sc->GetTargetPosition());
    } else {
        return false;
    }
    tj->desc.motor.mode            = mode;
    tj->desc.motor.target_velocity = eff_vel;
    tj->desc.motor.target_position = eff_pos;
    // Wake attached dynamic bodies so new motor targets take effect deterministically
    JPH::BodyInterface& bi = impl_->system.GetBodyInterface();
    if (tj->body_a_slot < impl_->bodies.size() && impl_->bodies[tj->body_a_slot].alive &&
        impl_->bodies[tj->body_a_slot].is_static == 0u) {
        bi.ActivateBody(impl_->bodies[tj->body_a_slot].jolt_id);
    }
    if (tj->body_b_slot < impl_->bodies.size() && impl_->bodies[tj->body_b_slot].alive &&
        impl_->bodies[tj->body_b_slot].is_static == 0u) {
        bi.ActivateBody(impl_->bodies[tj->body_b_slot].jolt_id);
    }
    return true;
}

bool PhysicsWorld::try_get_hinge_angle(JointHandle jh, core::f32& out_radians) const noexcept {
    const TrackedJoint* tj = impl_ ? impl_->resolve_joint(jh) : nullptr;
    if (!tj || tj->desc.kind != JointKind::Hinge) {
        if (impl_) ++impl_->invalid_handle_ops;
        return false;
    }
    const auto* hc = static_cast<const JPH::HingeConstraint*>(tj->constraint.GetPtr());
    out_radians = hc->GetCurrentAngle();
    return true;
}

bool PhysicsWorld::try_get_slider_position(JointHandle jh, core::f32& out_meters) const noexcept {
    const TrackedJoint* tj = impl_ ? impl_->resolve_joint(jh) : nullptr;
    if (!tj || tj->desc.kind != JointKind::Slider) {
        if (impl_) ++impl_->invalid_handle_ops;
        return false;
    }
    const auto* sc = static_cast<const JPH::SliderConstraint*>(tj->constraint.GetPtr());
    out_meters = sc->GetCurrentPosition();
    return true;
}

bool PhysicsWorld::try_get_distance_length(JointHandle jh, core::f32& out_meters) const noexcept {
    const TrackedJoint* tj = impl_ ? impl_->resolve_joint(jh) : nullptr;
    if (!tj || tj->desc.kind != JointKind::Distance) {
        if (impl_) ++impl_->invalid_handle_ops;
        return false;
    }
    const auto* dc = static_cast<const JPH::DistanceConstraint*>(tj->constraint.GetPtr());
    const JPH::Ref<JPH::ConstraintSettings> cs = dc->GetConstraintSettings();
    const auto* dcs = static_cast<const JPH::DistanceConstraintSettings*>(cs.GetPtr());
    const JPH::RVec3 w1 = dc->GetBody1()->GetCenterOfMassTransform() * dcs->mPoint1;
    const JPH::RVec3 w2 = dc->GetBody2()->GetCenterOfMassTransform() * dcs->mPoint2;
    const core::Vec3 diff{
        static_cast<core::f32>(w2.GetX() - w1.GetX()),
        static_cast<core::f32>(w2.GetY() - w1.GetY()),
        static_cast<core::f32>(w2.GetZ() - w1.GetZ())
    };
    out_meters = core::det_sqrt(core::length_sq(diff));
    return true;
}

core::usize PhysicsWorld::joint_count() const noexcept {
    return impl_ ? static_cast<core::usize>(impl_->alive_joint_count) : 0u;
}

CharHandle PhysicsWorld::add_character(core::Vec3 pos, core::f32 radius, core::f32 half_height,
                                       core::f32 mass) noexcept {
    if (!impl_ || !impl_->initialized || !finite_vec3(pos) ||
        !core::is_finite_f32(radius) || radius <= 0.0f ||
        !core::is_finite_f32(half_height) || half_height <= 0.0f ||
        !core::is_finite_f32(mass) || mass <= 0.0f) {
        return {};
    }
    const size_t max_char_slots = static_cast<size_t>(impl_->cfg.max_bodies) * 2u;
    if (impl_->free_char_slots.empty() && impl_->chars.size() >= max_char_slots) {
        return {};
    }
    const core::f32 max_slope = JPH::DegreesToRadians(45.0f);
    JPH::CharacterVirtualSettings cv_cfg;
    cv_cfg.mShape = new JPH::CapsuleShape(half_height, radius);
    cv_cfg.mMass  = mass;
    cv_cfg.mMaxStrength = 100.0f;
    cv_cfg.mMaxSlopeAngle = max_slope;
    cv_cfg.mBackFaceMode = JPH::EBackFaceMode::CollideWithBackFaces;
    cv_cfg.mSupportingVolume = JPH::Plane(JPH::Vec3::sAxisY(), -radius);

    JPH::Ref<JPH::CharacterVirtual> cv = new JPH::CharacterVirtual(
        &cv_cfg, JPH::RVec3(pos.x, pos.y, pos.z), JPH::Quat::sIdentity(), 0, &impl_->system
    );

    core::u32 idx = 0u;
    const core::u32 gen = impl_->alloc_next_gen();
    TrackedChar tc{cv, {0.0f, 0.0f, 0.0f}, gen, radius, half_height, max_slope, mass, true};
    if (!impl_->free_char_slots.empty()) {
        idx = impl_->free_char_slots.back();
        impl_->free_char_slots.pop_back();
        impl_->chars[idx] = std::move(tc);
    } else {
        idx = static_cast<core::u32>(impl_->chars.size());
        impl_->chars.push_back(std::move(tc));
    }
    impl_->topology_dirty = true;
    impl_->topology_bytes_dirty = true;
    return CharHandle{idx, gen};
}

bool PhysicsWorld::remove_body(BodyHandle h) noexcept {
    if (!impl_ || !impl_->initialized) return false;
    if (h.is_visual_layer_b()) {
        if (!impl_->visual || !impl_->visual->remove_body(h)) {
            ++impl_->invalid_handle_ops;
            return false;
        }
        return true;
    }

    TrackedBody* tb = impl_->resolve_body_a(h);
    if (!tb) {
        ++impl_->invalid_handle_ops;
        return false;
    }

    // 1. Automatically detach and remove any incident joints BEFORE destroying the Jolt body
    //    so Jolt constraints never hold a dangling Body* pointer (zero UAF).
    if (!tb->attached_joints.empty()) {
        const std::vector<core::u32> incident = tb->attached_joints;
        for (core::u32 jslot : incident) {
            (void)impl_->remove_joint_by_slot(jslot);
        }
    }

    // 2. Emit deterministic Separate contact events for any active persistent contacts involving this body
    //    and purge stale entries so downstream listeners never stay stuck in an active contact state.
    if (!impl_->active_contacts.empty()) {
        std::vector<PhysicsContactEvent> emitted;
        for (auto it = impl_->active_contacts.begin(); it != impl_->active_contacts.end(); ) {
            if (it->first.body_a == h.index || it->first.body_b == h.index) {
                PhysicsContactEvent sep = it->second;
                sep.kind              = static_cast<core::u8>(ContactKind::Separate);
                sep.normal_impulse    = 0.0f;
                sep.normal_rel_speed  = 0.0f;
                sep.tangent_rel_speed = 0.0f;
                emitted.push_back(sep);
                impl_->pending_remove_separations.push_back(sep);
                it = impl_->active_contacts.erase(it);
            } else {
                ++it;
            }
        }
        if (!emitted.empty()) {
            std::vector<PhysicsContactEvent> combined;
            combined.reserve(impl_->contact_ring_count + emitted.size());
            for (core::usize i = 0u; i < impl_->contact_ring_count; ++i) {
                combined.push_back(impl_->contact_ring[i]);
            }
            combined.insert(combined.end(), emitted.begin(), emitted.end());
            std::sort(combined.begin(), combined.end(), Impl::contact_event_less);
            const core::usize total = combined.size();
            const core::usize keep  = std::min<core::usize>(total, kMaxContacts);
            impl_->contact_ring_count       = keep;
            impl_->contact_total_count     += emitted.size();
            impl_->contact_discarded_count += (total - keep);
            for (core::usize i = 0u; i < keep; ++i) {
                impl_->contact_ring[i] = combined[i];
            }
        }
    }

    // 3. Emit deterministic SensorEventKind::Exit for any active sensor overlaps involving this body.
    if (!impl_->active_sensors.empty()) {
        bool emitted_any = false;
        for (auto it = impl_->active_sensors.begin(); it != impl_->active_sensors.end(); ) {
            if (it->first.sensor_slot == h.index || it->first.other_slot == h.index) {
                SensorEvent ex = it->second;
                ex.kind = SensorEventKind::Exit;
                impl_->pending_sensor_exits.push_back(ex);
                impl_->step_sensor_events.push_back(ex);
                emitted_any = true;
                it = impl_->active_sensors.erase(it);
            } else {
                ++it;
            }
        }
        if (emitted_any) {
            std::sort(impl_->step_sensor_events.begin(), impl_->step_sensor_events.end(), Impl::sensor_event_less);
        }
    }

    if (tb->is_static != 0u && tb->is_sensor == 0u) {
        impl_->unmirror_static_body_from_visual(h.index);
    }

    const JPH::BodyID removed_id = tb->jolt_id;
    JPH::BodyInterface& bi = impl_->system.GetBodyInterface();
    if (bi.IsAdded(removed_id)) {
        bi.RemoveBody(removed_id);
    }
    bi.DestroyBody(removed_id);
    impl_->release_jolt_body_id_a(removed_id);

    const core::u32 jidx = removed_id.GetIndex();
    if (jidx < impl_->jolt_index_to_tracked.size() && impl_->jolt_index_to_tracked[jidx] == h.index) {
        impl_->jolt_index_to_tracked[jidx] = 0xFFFFFFFFu;
    }
    if (impl_->layer_a_tracked_count > 0u) --impl_->layer_a_tracked_count;
    tb->alive         = false;
    tb->is_sensor     = 0u;
    tb->convex_radius = 0.0f;
    tb->mesh_verts.clear();
    tb->mesh_indices.clear();
    tb->hull_points.clear();
    tb->hf_samples.clear();
    tb->attached_joints.clear();
    impl_->free_body_slots.push_back(h.index);
    impl_->topology_dirty       = true;
    impl_->topology_bytes_dirty = true;
    return true;
}

bool PhysicsWorld::remove_character(CharHandle ch) noexcept {
    if (!impl_->initialized) return false;
    TrackedChar* tc = impl_->resolve_char(ch);
    if (!tc) {
        ++impl_->invalid_handle_ops;
        return false;
    }
    tc->cv = nullptr;
    tc->alive = false;
    impl_->free_char_slots.push_back(ch.index);
    impl_->topology_dirty = true;
    impl_->topology_bytes_dirty = true;
    return true;
}

bool PhysicsWorld::try_set_character_velocity(CharHandle ch, core::Vec3 vel) noexcept {
    TrackedChar* tc = impl_->resolve_char(ch);
    if (!tc || !finite_vec3(vel)) {
        ++impl_->invalid_handle_ops;
        return false;
    }
    tc->desired_vel = vel;
    return true;
}

void PhysicsWorld::set_character_velocity(CharHandle ch, core::Vec3 vel) noexcept {
    (void)try_set_character_velocity(ch, vel);
}

bool PhysicsWorld::try_get_character_position(CharHandle ch, core::Vec3& out) const noexcept {
    const TrackedChar* tc = impl_->resolve_char(ch);
    if (!tc) {
        ++impl_->invalid_handle_ops;
        return false;
    }
    const JPH::RVec3 p = tc->cv->GetPosition();
    out = {static_cast<core::f32>(p.GetX()), static_cast<core::f32>(p.GetY()), static_cast<core::f32>(p.GetZ())};
    return true;
}

bool PhysicsWorld::try_get_character_velocity(CharHandle ch, core::Vec3& out) const noexcept {
    const TrackedChar* tc = impl_->resolve_char(ch);
    if (!tc) {
        ++impl_->invalid_handle_ops;
        return false;
    }
    out = from_jph(tc->cv->GetLinearVelocity());
    return true;
}

bool PhysicsWorld::try_get_character_desired_velocity(CharHandle ch, core::Vec3& out) const noexcept {
    const TrackedChar* tc = impl_->resolve_char(ch);
    if (!tc) {
        ++impl_->invalid_handle_ops;
        return false;
    }
    out = tc->desired_vel;
    return true;
}

core::Vec3 PhysicsWorld::get_character_position(CharHandle ch) const noexcept {
    core::Vec3 out{};
    (void)try_get_character_position(ch, out);
    return out;
}

core::Vec3 PhysicsWorld::get_character_velocity(CharHandle ch) const noexcept {
    core::Vec3 out{};
    (void)try_get_character_velocity(ch, out);
    return out;
}

core::Vec3 PhysicsWorld::get_character_desired_velocity(CharHandle ch) const noexcept {
    core::Vec3 out{};
    (void)try_get_character_desired_velocity(ch, out);
    return out;
}

bool PhysicsWorld::apply_impulse(BodyHandle h, core::Vec3 impulse) noexcept {
    if (!finite_vec3(impulse)) {
        ++impl_->invalid_handle_ops;
        return false;
    }
    if (h.is_visual_layer_b()) {
        if (!impl_->resolve_body_b(h)) {
            ++impl_->invalid_handle_ops;
        }
        return false;
    }
    const TrackedBody* tb = impl_->resolve_body_a(h);
    if (!tb) {
        ++impl_->invalid_handle_ops;
        return false;
    }
    // Require Layer A gameplay dynamic layer (reject static and kinematic bodies).
    if (tb->layer != ObjectLayers::kGameplayDynamic || tb->is_kinematic != 0 || tb->is_static != 0) {
        return false;
    }
    impl_->system.GetBodyInterface().AddImpulse(tb->jolt_id, to_jph(impulse));
    return true;
}

bool PhysicsWorld::try_set_body_linear_velocity(BodyHandle h, core::Vec3 vel) noexcept {
    if (!finite_vec3(vel)) {
        ++impl_->invalid_handle_ops;
        return false;
    }
    if (h.is_visual_layer_b()) {
        const TrackedBodyB* tb = impl_->resolve_body_b(h);
        if (!tb) {
            ++impl_->invalid_handle_ops;
            return false;
        }
        impl_->visual->system.GetBodyInterface().SetLinearVelocity(tb->jolt_id, to_jph(vel));
        return true;
    }
    const TrackedBody* tb = impl_->resolve_body_a(h);
    if (!tb) {
        ++impl_->invalid_handle_ops;
        return false;
    }
    if (tb->is_static != 0) return false;
    impl_->system.GetBodyInterface().SetLinearVelocity(tb->jolt_id, to_jph(vel));
    return true;
}

void PhysicsWorld::set_body_linear_velocity(BodyHandle h, core::Vec3 vel) noexcept {
    (void)try_set_body_linear_velocity(h, vel);
}

bool PhysicsWorld::try_set_angular_velocity(BodyHandle h, core::Vec3 ang_vel) noexcept {
    if (!finite_vec3(ang_vel)) {
        ++impl_->invalid_handle_ops;
        return false;
    }
    if (h.is_visual_layer_b()) {
        const TrackedBodyB* tb = impl_->resolve_body_b(h);
        if (!tb) {
            ++impl_->invalid_handle_ops;
            return false;
        }
        impl_->visual->system.GetBodyInterface().SetAngularVelocity(tb->jolt_id, to_jph(ang_vel));
        return true;
    }
    const TrackedBody* tb = impl_->resolve_body_a(h);
    if (!tb) {
        ++impl_->invalid_handle_ops;
        return false;
    }
    if (tb->is_static != 0u) return false;
    impl_->system.GetBodyInterface().SetAngularVelocity(tb->jolt_id, to_jph(ang_vel));
    return true;
}

bool PhysicsWorld::set_angular_velocity(BodyHandle h, core::Vec3 ang_vel) noexcept {
    return try_set_angular_velocity(h, ang_vel);
}

bool PhysicsWorld::try_get_angular_velocity(BodyHandle h, core::Vec3& out) const noexcept {
    if (h.is_visual_layer_b()) {
        const TrackedBodyB* tb = impl_->resolve_body_b(h);
        if (!tb) {
            ++impl_->invalid_handle_ops;
            return false;
        }
        out = from_jph(impl_->visual->system.GetBodyInterface().GetAngularVelocity(tb->jolt_id));
        return true;
    }
    const TrackedBody* tb = impl_->resolve_body_a(h);
    if (!tb) {
        ++impl_->invalid_handle_ops;
        return false;
    }
    out = from_jph(impl_->system.GetBodyInterface().GetAngularVelocity(tb->jolt_id));
    return true;
}

core::Vec3 PhysicsWorld::get_angular_velocity(BodyHandle h) const noexcept {
    core::Vec3 out{};
    (void)try_get_angular_velocity(h, out);
    return out;
}

bool PhysicsWorld::try_is_body_sensor(BodyHandle h, bool& out) const noexcept {
    if (h.is_visual_layer_b()) {
        if (!impl_->resolve_body_b(h)) {
            ++impl_->invalid_handle_ops;
            return false;
        }
        out = false;
        return true;
    }
    const TrackedBody* tb = impl_->resolve_body_a(h);
    if (!tb) {
        ++impl_->invalid_handle_ops;
        return false;
    }
    out = (tb->is_sensor != 0u);
    return true;
}

bool PhysicsWorld::is_body_sensor(BodyHandle h) const noexcept {
    bool out = false;
    (void)try_is_body_sensor(h, out);
    return out;
}

bool PhysicsWorld::try_get_body_transform(BodyHandle h, BodyTransform& out) const noexcept {
    if (h.is_visual_layer_b()) {
        const TrackedBodyB* tb = impl_->resolve_body_b(h);
        if (!tb) {
            ++impl_->invalid_handle_ops;
            return false;
        }
        const auto& bi = impl_->visual->system.GetBodyInterface();
        JPH::RVec3 pos;
        JPH::Quat  rot;
        bi.GetPositionAndRotation(tb->jolt_id, pos, rot);
        JPH::Vec3 lv, av;
        bi.GetLinearAndAngularVelocity(tb->jolt_id, lv, av);
        out = BodyTransform{
            {static_cast<core::f32>(pos.GetX()), static_cast<core::f32>(pos.GetY()), static_cast<core::f32>(pos.GetZ())},
            from_jph(rot),
            from_jph(lv),
            from_jph(av)
        };
        return true;
    }
    const TrackedBody* tb = impl_->resolve_body_a(h);
    if (!tb) {
        ++impl_->invalid_handle_ops;
        return false;
    }
    const auto& bi = impl_->system.GetBodyInterface();
    JPH::RVec3 pos;
    JPH::Quat  rot;
    bi.GetPositionAndRotation(tb->jolt_id, pos, rot);
    JPH::Vec3 lv, av;
    bi.GetLinearAndAngularVelocity(tb->jolt_id, lv, av);
    out = BodyTransform{
        {static_cast<core::f32>(pos.GetX()), static_cast<core::f32>(pos.GetY()), static_cast<core::f32>(pos.GetZ())},
        from_jph(rot),
        from_jph(lv),
        from_jph(av)
    };
    return true;
}

bool PhysicsWorld::try_get_body_layer(BodyHandle h, core::u16& out) const noexcept {
    if (h.is_visual_layer_b()) {
        if (!impl_->resolve_body_b(h)) {
            ++impl_->invalid_handle_ops;
            return false;
        }
        out = ObjectLayers::kVisualOnly;
        return true;
    }
    const TrackedBody* tb = impl_->resolve_body_a(h);
    if (!tb) {
        ++impl_->invalid_handle_ops;
        return false;
    }
    out = tb->layer;
    return true;
}

bool PhysicsWorld::try_get_body_user_id(BodyHandle h, core::u64& out) const noexcept {
    if (h.is_visual_layer_b()) {
        const TrackedBodyB* tb = impl_->resolve_body_b(h);
        if (!tb) {
            ++impl_->invalid_handle_ops;
            return false;
        }
        out = tb->user_id;
        return true;
    }
    const TrackedBody* tb = impl_->resolve_body_a(h);
    if (!tb) {
        ++impl_->invalid_handle_ops;
        return false;
    }
    out = tb->user_id;
    return true;
}

bool PhysicsWorld::try_get_body_material(BodyHandle h, core::u16& out) const noexcept {
    if (h.is_visual_layer_b()) {
        const TrackedBodyB* tb = impl_->resolve_body_b(h);
        if (!tb) {
            ++impl_->invalid_handle_ops;
            return false;
        }
        out = tb->material_id;
        return true;
    }
    const TrackedBody* tb = impl_->resolve_body_a(h);
    if (!tb) {
        ++impl_->invalid_handle_ops;
        return false;
    }
    out = tb->material_id;
    return true;
}

bool PhysicsWorld::try_set_body_entity_material(BodyHandle h, core::u32 entity_id,
                                                core::u16 material_id) noexcept {
    if (h.is_visual_layer_b()) {
        TrackedBodyB* tb = impl_->resolve_body_b(h);
        if (!tb) {
            ++impl_->invalid_handle_ops;
            return false;
        }
        tb->entity_id   = entity_id;
        tb->material_id = material_id;
        return true;
    }
    TrackedBody* tb = impl_->resolve_body_a(h);
    if (!tb) {
        ++impl_->invalid_handle_ops;
        return false;
    }
    tb->entity_id   = entity_id;
    tb->material_id = material_id;
    impl_->topology_bytes_dirty = true;
    return true;
}

BodyTransform PhysicsWorld::get_body_transform(BodyHandle h) const noexcept {
    BodyTransform out{};
    (void)try_get_body_transform(h, out);
    return out;
}

core::u16 PhysicsWorld::get_body_layer(BodyHandle h) const noexcept {
    core::u16 out = 0xFFFFu;
    (void)try_get_body_layer(h, out);
    return out;
}

core::u64 PhysicsWorld::get_body_user_id(BodyHandle h) const noexcept {
    core::u64 out = 0u;
    (void)try_get_body_user_id(h, out);
    return out;
}

core::u16 PhysicsWorld::get_body_material(BodyHandle h) const noexcept {
    core::u16 out = 0u;
    (void)try_get_body_material(h, out);
    return out;
}

void PhysicsWorld::set_body_entity_material(BodyHandle h, core::u32 entity_id,
                                            core::u16 material_id) noexcept {
    (void)try_set_body_entity_material(h, entity_id, material_id);
}

core::u64 PhysicsWorld::invalid_handle_op_count() const noexcept {
    return impl_->invalid_handle_ops;
}

core::usize PhysicsWorld::poll_contact_events(PhysicsContactEvent* out_events,
                                              core::usize max_events) noexcept {
    if (out_events == nullptr || max_events == 0u || impl_->contact_ring_count == 0u) {
        return 0u;
    }
    const core::usize n = std::min(impl_->contact_ring_count, max_events);
    for (core::usize i = 0u; i < n; ++i) {
        out_events[i] = impl_->contact_ring[i];
        if (!impl_->pending_remove_separations.empty() &&
            out_events[i].kind == static_cast<core::u8>(ContactKind::Separate)) {
            auto it = std::find_if(impl_->pending_remove_separations.begin(),
                                   impl_->pending_remove_separations.end(),
                                   [&](const PhysicsContactEvent& p) noexcept {
                                       return p.body_a == out_events[i].body_a &&
                                              p.body_b == out_events[i].body_b &&
                                              p.sub_shape_key == out_events[i].sub_shape_key;
                                   });
            if (it != impl_->pending_remove_separations.end()) {
                impl_->pending_remove_separations.erase(it);
            }
        }
    }
    if (n < impl_->contact_ring_count) {
        const core::usize rem = impl_->contact_ring_count - n;
        for (core::usize i = 0u; i < rem; ++i) {
            impl_->contact_ring[i] = impl_->contact_ring[n + i];
        }
        impl_->contact_ring_count = rem;
    } else {
        impl_->contact_ring_count = 0u;
    }
    return n;
}

std::span<const PhysicsContactEvent> PhysicsWorld::contact_events() const noexcept {
    return std::span<const PhysicsContactEvent>(impl_->contact_ring.data(), impl_->contact_ring_count);
}

core::usize PhysicsWorld::last_step_contact_total() const noexcept {
    return impl_->contact_total_count;
}

core::usize PhysicsWorld::last_step_contact_discarded() const noexcept {
    return impl_->contact_discarded_count;
}

core::u64 PhysicsWorld::compute_contact_events_hash() const noexcept {
    std::vector<core::u8> buf;
    buf.reserve(impl_->contact_ring_count * 72u + 8u);
    core::LeWriter w(buf);
    w.write_u64(impl_->contact_ring_count);
    for (core::usize i = 0u; i < impl_->contact_ring_count; ++i) {
        const PhysicsContactEvent& ev = impl_->contact_ring[i];
        w.write_u64(ev.sub_shape_key);
        w.write_u32(ev.body_a);
        w.write_u32(ev.body_b);
        w.write_u32(ev.entity_a);
        w.write_u32(ev.entity_b);
        w.write_u16(ev.material_a);
        w.write_u16(ev.material_b);
        w.write_u8(ev.kind);
        w.write_f32(ev.world_pos[0]);
        w.write_f32(ev.world_pos[1]);
        w.write_f32(ev.world_pos[2]);
        w.write_f32(ev.world_normal[0]);
        w.write_f32(ev.world_normal[1]);
        w.write_f32(ev.world_normal[2]);
        w.write_f32(ev.normal_impulse);
        w.write_f32(ev.normal_rel_speed);
        w.write_f32(ev.tangent_rel_speed);
        w.write_f32(ev.effective_mass);
        w.write_f32(ev.effective_radius);
    }
    return core::xxh3_64(buf.data(), buf.size(), 0x434F4E5441435438ULL);
}

core::usize PhysicsWorld::poll_sensor_events(SensorEvent* out_events, core::usize max_events) noexcept {
    if (out_events == nullptr || max_events == 0u || impl_->step_sensor_events.empty()) {
        return 0u;
    }
    const core::usize n = std::min(impl_->step_sensor_events.size(), max_events);
    for (core::usize i = 0u; i < n; ++i) {
        out_events[i] = impl_->step_sensor_events[i];
        if (!impl_->pending_sensor_exits.empty() && out_events[i].kind == SensorEventKind::Exit) {
            auto it = std::find_if(impl_->pending_sensor_exits.begin(),
                                   impl_->pending_sensor_exits.end(),
                                   [&](const SensorEvent& p) noexcept {
                                       return p.sensor.index == out_events[i].sensor.index &&
                                              p.sensor.generation == out_events[i].sensor.generation &&
                                              p.other.index == out_events[i].other.index &&
                                              p.other.generation == out_events[i].other.generation &&
                                              p.sub_shape_key == out_events[i].sub_shape_key;
                                   });
            if (it != impl_->pending_sensor_exits.end()) {
                impl_->pending_sensor_exits.erase(it);
            }
        }
    }
    impl_->step_sensor_events.erase(impl_->step_sensor_events.begin(),
                                    impl_->step_sensor_events.begin() + static_cast<std::ptrdiff_t>(n));
    return n;
}

std::span<const SensorEvent> PhysicsWorld::sensor_events() const noexcept {
    return std::span<const SensorEvent>(impl_->step_sensor_events.data(), impl_->step_sensor_events.size());
}

core::u64 PhysicsWorld::compute_sensor_events_hash() const noexcept {
    std::vector<core::u8> buf;
    buf.reserve(impl_->step_sensor_events.size() * kSensorEventWireBytes + 8u);
    core::LeWriter w(buf);
    w.write_u64(static_cast<core::u64>(impl_->step_sensor_events.size()));
    for (const auto& ev : impl_->step_sensor_events) {
        Impl::write_sensor_event(w, ev);
    }
    return core::xxh3_64(buf.data(), buf.size(), 0x53454E534F524556ULL);
}

core::usize PhysicsWorld::query_vertical_support_hits(core::f32 x, core::f32 z,
                                                      core::f32 y_top, core::f32 y_bottom,
                                                      SurfaceHit* out_hits, core::usize max_hits,
                                                      bool static_only,
                                                      bool* out_overflowed) const noexcept {
    if (out_overflowed != nullptr) *out_overflowed = false;
    if (!impl_->initialized || out_hits == nullptr || max_hits == 0u || y_top <= y_bottom) return 0u;
    if (!core::is_finite_f32(x) || !core::is_finite_f32(z) ||
        !core::is_finite_f32(y_top) || !core::is_finite_f32(y_bottom)) {
        return 0u;
    }

    const core::f32 span = y_top - y_bottom;
    const JPH::RRayCast ray(JPH::RVec3(x, y_top, z), JPH::Vec3(0.0f, -span, 0.0f));

    JPH::RayCastSettings rsettings;
    rsettings.mBackFaceModeTriangles = JPH::EBackFaceMode::IgnoreBackFaces;
    rsettings.mBackFaceModeConvex    = JPH::EBackFaceMode::IgnoreBackFaces;
    rsettings.mTreatConvexAsSolid    = true;

    constexpr core::usize kStackCap = 128u;
    FixedOrderedRayCollector<kStackCap> collector;
    if (static_only) {
        RaycastStaticOnlyBPFilter  bp_filter;
        RaycastStaticOnlyObjFilter obj_filter;
        impl_->system.GetNarrowPhaseQuery().CastRay(ray, rsettings, collector, bp_filter, obj_filter);
    } else {
        RaycastLayerABPFilter  bp_filter;
        RaycastLayerAObjFilter obj_filter;
        impl_->system.GetNarrowPhaseQuery().CastRay(ray, rsettings, collector, bp_filter, obj_filter);
    }

    if (out_overflowed != nullptr) *out_overflowed = collector.overflowed_;
    if (collector.count_ == 0u) return 0u;

    std::array<SurfaceHit, kStackCap> raw{};
    core::usize raw_count = 0u;
    const auto& lock_iface = impl_->system.GetBodyLockInterface();

    for (core::usize hi = 0u; hi < collector.count_; ++hi) {
        const JPH::RayCastResult& h = collector.hits_[hi];
        const core::u32 tracked_idx = impl_->find_tracked_index(h.mBodyID);
        if (tracked_idx == 0xFFFFFFFFu) continue;
        const TrackedBody& tb = impl_->bodies[tracked_idx];

        const JPH::RVec3 jhit = ray.GetPointOnRay(h.mFraction);
        const core::Vec3 hit_pos{
            static_cast<core::f32>(jhit.GetX()),
            static_cast<core::f32>(jhit.GetY()),
            static_cast<core::f32>(jhit.GetZ())
        };
        core::Vec3 hit_normal{0.0f, 1.0f, 0.0f};
        core::u32  tri_idx = 0xFFFFFFFFu;

        {
            JPH::BodyLockRead lock(lock_iface, h.mBodyID);
            if (lock.Succeeded()) {
                const JPH::Body& body = lock.GetBody();
                const JPH::Vec3 wn = body.GetWorldSpaceSurfaceNormal(h.mSubShapeID2, jhit);
                hit_normal = core::normalize_safe(from_jph(wn), {0.0f, 1.0f, 0.0f});
                const JPH::Shape* shape = body.GetShape();
                if (shape != nullptr) {
                    if (shape->GetSubType() == JPH::EShapeSubType::Mesh) {
                        const auto* mshape = static_cast<const JPH::MeshShape*>(shape);
                        tri_idx = mshape->GetTriangleUserData(h.mSubShapeID2);
                    } else if (shape->GetSubType() == JPH::EShapeSubType::HeightField &&
                               tb.hf_grid_w >= 2u && tb.hf_grid_h >= 2u) {
                        const core::f32 gx = (hit_pos.x - tb.hf_offset.x) / tb.hf_scale.x;
                        const core::f32 gz = (hit_pos.z - tb.hf_offset.z) / tb.hf_scale.z;
                        const core::f32 fx = core::det_floor(gx);
                        const core::f32 fz = core::det_floor(gz);
                        const core::u32 cx = static_cast<core::u32>(
                            std::clamp(static_cast<core::i32>(fx), 0, static_cast<core::i32>(tb.hf_grid_w) - 2));
                        const core::u32 cz = static_cast<core::u32>(
                            std::clamp(static_cast<core::i32>(fz), 0, static_cast<core::i32>(tb.hf_grid_h) - 2));
                        const core::f32 lx = gx - fx;
                        const core::f32 lz = gz - fz;
                        const core::u32 sub_tri = (lx + lz <= 1.0f) ? 0u : 1u;
                        tri_idx = (cz * (tb.hf_grid_w - 1u) + cx) * 2u + sub_tri;
                    } else {
                        tri_idx = h.mSubShapeID2.GetValue();
                    }
                }
            }
        }

        SurfaceHit sh{};
        sh.body           = BodyHandle{tracked_idx, tb.generation};
        sh.user_id        = tb.user_id;
        sh.point          = hit_pos;
        sh.normal         = hit_normal;
        sh.hit_y          = hit_pos.y;
        sh.distance       = h.mFraction * span;
        sh.triangle_index = tri_idx;
        sh.object_layer   = tb.layer;
        sh._pad0          = 0u;
        raw[raw_count++]  = sh;
    }

    std::sort(raw.begin(), raw.begin() + static_cast<std::ptrdiff_t>(raw_count),
              [](const SurfaceHit& a, const SurfaceHit& b) noexcept {
                  if (a.hit_y != b.hit_y) return a.hit_y > b.hit_y;
                  if (a.distance != b.distance) return a.distance < b.distance;
                  if (a.body.index != b.body.index) return a.body.index < b.body.index;
                  if (a.body.generation != b.body.generation) return a.body.generation < b.body.generation;
                  return a.triangle_index < b.triangle_index;
              });

    core::usize written = 0u;
    for (core::usize i = 0u; i < raw_count; ++i) {
        const SurfaceHit& cur = raw[i];
        bool dup = false;
        for (core::usize j = written; j > 0u; --j) {
            const SurfaceHit& prev = out_hits[j - 1u];
            if (prev.hit_y - cur.hit_y > 1e-4f) break;
            if (prev.body.index == cur.body.index && prev.body.generation == cur.body.generation) {
                dup = true;
                break;
            }
        }
        if (!dup) {
            if (written < max_hits) {
                out_hits[written++] = cur;
            } else {
                if (out_overflowed != nullptr) *out_overflowed = true;
                break;
            }
        }
    }
    return written;
}

void PhysicsWorld::set_bound_navmesh_hash(core::u64 navmesh_hash_64) noexcept {
    impl_->bound_navmesh_hash = navmesh_hash_64;
}

core::u64 PhysicsWorld::bound_navmesh_hash() const noexcept {
    return impl_->bound_navmesh_hash;
}

core::usize PhysicsWorld::raycast_all(core::Vec3 origin, core::Vec3 dir, core::f32 max_dist,
                                      SurfaceHit* out_hits, core::usize max_hits,
                                      bool static_only) const noexcept {
    if (out_hits == nullptr || max_hits == 0) return 0;
    const std::vector<SurfaceHit> hits = impl_->collect_raycast_hits(origin, dir, max_dist, static_only);
    const core::usize n = std::min(hits.size(), max_hits);
    for (core::usize i = 0; i < n; ++i) out_hits[i] = hits[i];
    return n;
}

std::vector<SurfaceHit> PhysicsWorld::raycastAll(core::Vec3 origin, core::Vec3 dir, core::f32 max_dist,
                                                 bool static_only) const {
    return impl_->collect_raycast_hits(origin, dir, max_dist, static_only);
}

core::usize PhysicsWorld::query_surface_multi(core::f32 x, core::f32 z, core::f32 y_top, core::f32 y_bottom,
                                              SurfaceHit* out_hits, core::usize max_hits,
                                              bool static_only) const noexcept {
    if (out_hits == nullptr || max_hits == 0 || y_top <= y_bottom) return 0;
    const std::vector<SurfaceHit> deduped = querySurfaceMulti(x, z, y_top, y_bottom, static_only);
    const core::usize n = std::min(deduped.size(), max_hits);
    for (core::usize i = 0; i < n; ++i) out_hits[i] = deduped[i];
    return n;
}

std::vector<SurfaceHit> PhysicsWorld::querySurfaceMulti(core::f32 x, core::f32 z,
                                                        core::f32 y_top, core::f32 y_bottom,
                                                        bool static_only) const {
    std::vector<SurfaceHit> deduped;
    if (y_top <= y_bottom) return deduped;
    const core::f32 span = y_top - y_bottom;
    std::vector<SurfaceHit> raw = impl_->collect_raycast_hits(
        core::Vec3{x, y_top, z}, core::Vec3{0.0f, -1.0f, 0.0f}, span, static_only
    );
    std::sort(raw.begin(), raw.end(), [](const SurfaceHit& a, const SurfaceHit& b) noexcept {
        if (a.hit_y != b.hit_y) return a.hit_y > b.hit_y;
        if (a.distance != b.distance) return a.distance < b.distance;
        if (a.body.index != b.body.index) return a.body.index < b.body.index;
        if (a.body.generation != b.body.generation) return a.body.generation < b.body.generation;
        return a.triangle_index < b.triangle_index;
    });
    deduped.reserve(raw.size());
    for (const SurfaceHit& cur : raw) {
        bool dup = false;
        for (core::usize j = deduped.size(); j > 0u; --j) {
            const SurfaceHit& prev = deduped[j - 1u];
            if (prev.hit_y - cur.hit_y > 1e-4f) break;
            if (prev.body.index == cur.body.index && prev.body.generation == cur.body.generation) {
                dup = true;
                break;
            }
        }
        if (!dup) deduped.push_back(cur);
    }
    return deduped;
}

core::usize PhysicsWorld::cast_capsule_sweep(core::Vec3 start, core::Vec3 delta, core::f32 radius,
                                             core::f32 half_height, SweepHit* out_hits,
                                             core::usize max_hits) const noexcept {
    if (out_hits == nullptr || max_hits == 0) return 0;

    JPH::CapsuleShape capsule(half_height, radius);
    const JPH::RMat44 start_mat = JPH::RMat44::sTranslation(JPH::RVec3(start.x, start.y, start.z));
    JPH::RShapeCast shape_cast(&capsule, JPH::Vec3::sReplicate(1.0f), start_mat, to_jph(delta));

    JPH::ShapeCastSettings settings;
    settings.mReturnDeepestPoint = true;
    settings.mBackFaceModeTriangles = JPH::EBackFaceMode::CollideWithBackFaces;

    JPH::AllHitCollisionCollector<JPH::CastShapeCollector> collector;
    JPH::DefaultBroadPhaseLayerFilter bp_filter(impl_->obj_vs_bp_filter, ObjectLayers::kGameplayCharacter);
    LayerAOnlyObjectFilter obj_filter;

    impl_->system.GetNarrowPhaseQuery().CastShape(
        shape_cast, settings, JPH::RVec3::sZero(), collector, bp_filter, obj_filter
    );

    if (collector.mHits.empty()) return 0;

    std::vector<SweepHit> hits;
    hits.reserve(collector.mHits.size());
    for (const auto& h : collector.mHits) {
        BodyHandle found{};
        core::u16 layer = 0;
        for (core::u32 i = 0; i < impl_->bodies.size(); ++i) {
            if (impl_->bodies[i].alive && impl_->bodies[i].jolt_id == h.mBodyID2) {
                found = BodyHandle{i, impl_->bodies[i].generation};
                layer = impl_->bodies[i].layer;
                break;
            }
        }
        if (!found.valid()) continue;
        hits.push_back(SweepHit{
            found,
            h.mFraction,
            from_jph(h.mContactPointOn2),
            from_jph(-h.mPenetrationAxis.NormalizedOr(JPH::Vec3::sAxisY())),
            layer,
            0
        });
    }

    std::sort(hits.begin(), hits.end(), [](const SweepHit& a, const SweepHit& b) noexcept {
        if (a.fraction != b.fraction) return a.fraction < b.fraction;
        if (a.body.index != b.body.index) return a.body.index < b.body.index;
        return a.body.generation < b.body.generation;
    });

    const core::usize n = std::min(hits.size(), max_hits);
    for (core::usize i = 0; i < n; ++i) out_hits[i] = hits[i];
    return n;
}

void PhysicsWorld::optimize_broad_phase() noexcept {
    if (!impl_ || !impl_->initialized) return;
    impl_->system.OptimizeBroadPhase();
    if (impl_->visual && impl_->visual->initialized && impl_->visual->system.GetNumBodies() > 0u) {
        impl_->visual->system.OptimizeBroadPhase();
    }
}

bool PhysicsWorld::try_step(core::f32 dt, core::u32* out_error_bits) noexcept {
    if (!impl_->initialized) {
        impl_->last_step_errors = StepErrorBits::kNotInitialized;
        if (out_error_bits != nullptr) *out_error_bits = impl_->last_step_errors;
        return false;
    }
    if (!core::is_finite_f32(dt) || dt <= 0.0f) {
        impl_->last_step_errors = StepErrorBits::kInvalidDt;
        if (out_error_bits != nullptr) *out_error_bits = impl_->last_step_errors;
        return false;
    }

    impl_->last_step_errors = StepErrorBits::kNone;
    impl_->current_dt       = dt;
    impl_->clear_contact_shards();

    const JPH::Vec3 gravity = impl_->system.GetGravity();
    JPH::CharacterVirtual::ExtendedUpdateSettings ext_settings;
    JPH::DefaultBroadPhaseLayerFilter char_bp_filter(impl_->obj_vs_bp_filter, ObjectLayers::kGameplayCharacter);
    JPH::DefaultObjectLayerFilter char_obj_filter(impl_->obj_pair_filter, ObjectLayers::kGameplayCharacter);
    JPH::BodyFilter body_filter;
    JPH::ShapeFilter shape_filter;

    for (auto& tc : impl_->chars) {
        if (!tc.alive || !tc.cv) continue;
        tc.cv->UpdateGroundVelocity();
        const JPH::Vec3 cur_vel    = tc.cv->GetLinearVelocity();
        const JPH::Vec3 ground_vel = tc.cv->GetGroundVelocity();
        const bool on_ground       = (tc.cv->GetGroundState() == JPH::CharacterVirtual::EGroundState::OnGround);
        const JPH::Vec3 new_vel(
            tc.desired_vel.x,
            on_ground ? (ground_vel.GetY() + tc.desired_vel.y) : (cur_vel.GetY() + gravity.GetY() * dt),
            tc.desired_vel.z
        );
        tc.cv->SetLinearVelocity(new_vel);
        tc.cv->ExtendedUpdate(dt, gravity, ext_settings, char_bp_filter, char_obj_filter,
                              body_filter, shape_filter, *impl_->temp_alloc);
    }

    const JPH::EPhysicsUpdateError err =
        impl_->system.Update(dt, 1, impl_->temp_alloc.get(), impl_->job_system.get());
    core::u32 err_bits = StepErrorBits::kNone;
    if ((static_cast<core::u32>(err) & static_cast<core::u32>(JPH::EPhysicsUpdateError::ManifoldCacheFull)) != 0u) {
        err_bits |= StepErrorBits::kManifoldCacheFull;
    }
    if ((static_cast<core::u32>(err) & static_cast<core::u32>(JPH::EPhysicsUpdateError::BodyPairCacheFull)) != 0u) {
        err_bits |= StepErrorBits::kBodyPairCacheFull;
    }
    if ((static_cast<core::u32>(err) & static_cast<core::u32>(JPH::EPhysicsUpdateError::ContactConstraintsFull)) != 0u) {
        err_bits |= StepErrorBits::kContactConstraintsFull;
    }
    impl_->last_step_errors = err_bits;
    if (out_error_bits != nullptr) *out_error_bits = err_bits;

    impl_->finalize_contact_ring();
    impl_->finalize_sensor_events();
    if (err_bits != StepErrorBits::kNone) {
        return false;
    }
    if (impl_->visual && impl_->visual->initialized && impl_->visual->live_count_b > 0u) {
        (void)impl_->visual->system.Update(dt, 1, impl_->visual->temp_alloc.get(),
                                           impl_->visual->job_system.get());
    }
    ++impl_->tick;
    return true;
}

void PhysicsWorld::step(core::f32 dt) noexcept {
    (void)try_step(dt, nullptr);
}

core::u32 PhysicsWorld::last_step_error_bits() const noexcept {
    return impl_->last_step_errors;
}

bool PhysicsWorld::last_step_ok() const noexcept {
    return impl_->last_step_errors == StepErrorBits::kNone;
}

core::u64 PhysicsWorld::compute_topology_hash() const noexcept {
    if (impl_->topology_dirty) {
        impl_->cached_topology_hash = impl_->compute_topology_hash_uncached();
        impl_->topology_dirty       = false;
    }
    return impl_->cached_topology_hash;
}

bool PhysicsWorld::save_snapshot(PhysicsSnapshot& out, const NavWorld* nav) const noexcept {
    out.clear();

    const core::u32 la_body_cnt     = impl_->count_layer_a_tracked_bodies();
    const core::u32 char_cnt        = impl_->count_alive_chars();
    const core::u64 topo_hash       = compute_topology_hash();
    const core::u64 navmesh_hash_64 = (nav != nullptr) ? nav->navmesh_hash_64() : impl_->bound_navmesh_hash;
    impl_->ensure_topology_bytes_cache();

    // Single-buffer direct serialization (zero intermediate jolt_buf / payload copies).
    out.bytes.reserve(kPhysHeaderBytes + static_cast<core::usize>(la_body_cnt) * 256u +
                      static_cast<core::usize>(char_cnt) * 512u + impl_->cached_topology_bytes.size() + 4096u);
    out.bytes.resize(kPhysHeaderBytes, 0u);

    const core::usize jolt_start = out.bytes.size();
    {
        FlatStateRecorder jolt_rec(out.bytes);
        impl_->system.SaveState(jolt_rec, JPH::EStateRecorderState::All, nullptr);
        if (jolt_rec.IsFailed()) {
            out.clear();
            return false;
        }
    }
    const core::usize jolt_len = out.bytes.size() - jolt_start;

    const core::usize char_start = out.bytes.size();
    if (char_cnt > 0u) {
        std::vector<core::u8> cv_state;
        cv_state.reserve(256u);
        for (core::u32 i = 0; i < impl_->chars.size(); ++i) {
            const auto& tc = impl_->chars[i];
            if (!tc.alive || !tc.cv) continue;
            core::LeWriter cw(out.bytes);
            cw.write_u32(i);
            cw.write_u32(tc.generation);
            cw.write_f32(tc.desired_vel.x);
            cw.write_f32(tc.desired_vel.y);
            cw.write_f32(tc.desired_vel.z);

            cv_state.clear();
            FlatStateRecorder cv_rec(cv_state);
            tc.cv->SaveState(cv_rec);
            if (cv_rec.IsFailed()) {
                out.clear();
                return false;
            }
            cw.write_u32(static_cast<core::u32>(cv_state.size()));
            cw.write_bytes(cv_state.data(), cv_state.size());
        }
    }
    const core::usize char_len = out.bytes.size() - char_start;

    core::u32 nav_included = 0u;
    core::u32 nav_agents   = 0u;
    const core::usize nav_start = out.bytes.size();
    if (nav != nullptr) {
        NavSnapshot nav_snap{};
        if (!nav->save_snapshot(nav_snap)) {
            out.clear();
            return false;
        }
        nav_included = 1u;
        nav_agents   = nav_snap.active_agents;
        if (!nav_snap.bytes.empty()) {
            core::LeWriter nw(out.bytes);
            nw.write_bytes(nav_snap.bytes.data(), nav_snap.bytes.size());
        }
    }
    const core::usize nav_len = out.bytes.size() - nav_start;

    const bool use_v5 = impl_->has_v5_state();
    const core::u32 snap_version = use_v5 ? kPhysicsSnapVersionV5 : kPhysicsSnapVersion;

    const core::usize topo_start = out.bytes.size();
    if (!impl_->cached_topology_bytes.empty()) {
        core::LeWriter tw(out.bytes);
        tw.write_bytes(impl_->cached_topology_bytes.data(), impl_->cached_topology_bytes.size());
    }
    impl_->append_contact_extension(out.bytes);
    if (use_v5) {
        impl_->append_v5_extension(out.bytes);
    }
    const core::usize topo_len = out.bytes.size() - topo_start;

    const core::usize payload_len   = out.bytes.size() - kPhysHeaderBytes;
    const core::u8*   payload_ptr   = out.bytes.data() + kPhysHeaderBytes;
    const core::u64   total_len     = static_cast<core::u64>(out.bytes.size());
    const core::u64   payload_xxh3  = core::xxh3_64(payload_ptr, payload_len,
                                                    impl_->tick ^ topo_hash ^ navmesh_hash_64);
    const core::u64   payload_fnv1a = core::xxh3_64(payload_ptr, payload_len,
                                                    0x9E3779B97F4A7C15ULL ^ payload_xxh3 ^ (impl_->tick * 0xBF58476D1CE4E5B9ULL));

    std::vector<core::u8> hdr;
    hdr.reserve(kPhysHeaderBytes);
    core::LeWriter hw(hdr);
    hw.write_u32(kPhysicsSnapMagic);
    hw.write_u32(snap_version);
    hw.write_u64(impl_->tick);
    hw.write_u32(la_body_cnt);
    hw.write_u32(char_cnt);
    hw.write_u32(nav_included);
    hw.write_u32(nav_agents);
    hw.write_u64(topo_hash);
    hw.write_u32(static_cast<core::u32>(jolt_len));
    hw.write_u32(static_cast<core::u32>(char_len));
    hw.write_u32(static_cast<core::u32>(nav_len));
    hw.write_u32(static_cast<core::u32>(topo_len));
    hw.write_u64(total_len);
    hw.write_u64(payload_xxh3);
    hw.write_u64(payload_fnv1a);
    hw.write_u64(navmesh_hash_64);
    std::memcpy(out.bytes.data(), hdr.data(), kPhysHeaderBytes);

    out.tick            = impl_->tick;
    out.body_count      = la_body_cnt;
    out.char_count      = char_cnt;
    out.topology_hash   = topo_hash;
    out.navmesh_hash_64 = navmesh_hash_64;
    out.xxh3_hash       = payload_xxh3;
    out.fnv1a_hash      = payload_fnv1a;
    out.schema_version  = snap_version;
    out.nav_agent_count = nav_agents;
    return true;
}

bool PhysicsWorld::restore_snapshot(const PhysicsSnapshot& in, NavWorld* nav,
                                    bool allow_topology_rebuild) noexcept {
    // Fast 1-pass pre-flight validated restore + atomic dynamic topology rebuild (0 bytes mutated on reject)
    if (in.bytes.size() < kPhysHeaderBytes) return false;

    core::LeReader hr(in.bytes.data(), in.bytes.size());
    core::u32 magic = 0, version = 0, la_body_cnt = 0, char_cnt = 0;
    core::u32 nav_included = 0, nav_agents = 0;
    core::u64 snap_tick = 0, topo_hash = 0;
    core::u32 jolt_len = 0, char_len = 0, nav_len = 0, topo_len = 0;
    core::u64 total_len = 0, payload_xxh3 = 0, payload_fnv1a = 0, snap_navmesh_hash = 0;

    if (!hr.read_u32(magic) || !hr.read_u32(version) ||
        !hr.read_u64(snap_tick) || !hr.read_u32(la_body_cnt) || !hr.read_u32(char_cnt) ||
        !hr.read_u32(nav_included) || !hr.read_u32(nav_agents) ||
        !hr.read_u64(topo_hash) ||
        !hr.read_u32(jolt_len) || !hr.read_u32(char_len) || !hr.read_u32(nav_len) || !hr.read_u32(topo_len) ||
        !hr.read_u64(total_len) || !hr.read_u64(payload_xxh3) || !hr.read_u64(payload_fnv1a) ||
        !hr.read_u64(snap_navmesh_hash)) {
        return false;
    }

    // 1. O(1) Header, Integrity, and NavMesh Fingerprint Pre-flight Validation
    if (magic != kPhysicsSnapMagic ||
        (version != kPhysicsSnapVersion && version != kPhysicsSnapVersionV5)) {
        return false;
    }
    if (total_len != in.bytes.size()) return false;
    const core::usize payload_len = in.bytes.size() - kPhysHeaderBytes;
    if (static_cast<core::usize>(jolt_len) + static_cast<core::usize>(char_len) +
        static_cast<core::usize>(nav_len) + static_cast<core::usize>(topo_len) != payload_len) {
        return false;
    }

    const core::u64 expected_nav_hash = (nav != nullptr) ? nav->navmesh_hash_64() : impl_->bound_navmesh_hash;
    if (snap_navmesh_hash != expected_nav_hash) return false;

    if (nav_included != 0u) {
        if (nav == nullptr || nav_len == 0u) return false;
        if (static_cast<core::i32>(nav_agents) != nav->active_agent_count()) return false;
    } else {
        if (nav_len != 0u) return false;
    }

    // 2. Pre-flight Jolt stream leading header check + SIMD XXH3-64 payload integrity check
    const core::u8* payload_ptr = in.bytes.data() + kPhysHeaderBytes;
    const core::u8* jolt_ptr    = payload_ptr;
    const core::u8* char_ptr    = jolt_ptr + jolt_len;
    const core::u8* nav_ptr     = char_ptr + char_len;
    const core::u8* topo_ptr    = nav_ptr + nav_len;

    if (jolt_len < sizeof(JPH::EStateRecorderState) + sizeof(float) + sizeof(JPH::Vec3)) return false;
    JPH::EStateRecorderState jolt_state_tag{};
    std::memcpy(&jolt_state_tag, jolt_ptr, sizeof(jolt_state_tag));
    if (jolt_state_tag != JPH::EStateRecorderState::All) return false;

    const core::u64 expected_xxh3 = core::xxh3_64(payload_ptr, payload_len, snap_tick ^ topo_hash ^ snap_navmesh_hash);
    if (expected_xxh3 != payload_xxh3) {
        return false;
    }
    const core::u64 expected_secondary = core::xxh3_64(
        payload_ptr, payload_len,
        0x9E3779B97F4A7C15ULL ^ expected_xxh3 ^ (snap_tick * 0xBF58476D1CE4E5B9ULL));
    if (expected_secondary != payload_fnv1a) {
        return false;
    }

    if (nav_included != 0u) {
        if (!nav->validate_snapshot_bytes(nav_ptr, nav_len)) return false;
    }

    // Allow v4 and queue-only v5 snapshots to interoperate cleanly on strict rollback whenever
    // neither side has structural v5 primitives (preserving Layer-B visual bodies in place).
    const bool live_has_struct_v5 = impl_->has_structural_v5_primitives();
    const bool version_compatible =
        (version == kPhysicsSnapVersionV5) ||
        (version == kPhysicsSnapVersion && !live_has_struct_v5);
    const bool same_topology =
        version_compatible &&
        (la_body_cnt == impl_->count_layer_a_tracked_bodies()) &&
        (char_cnt == impl_->count_alive_chars()) &&
        (topo_hash == compute_topology_hash());

    std::vector<Impl::StagedBodyMetadata> staged_meta;
    std::map<Impl::ActiveContactKey, PhysicsContactEvent> staged_active_contacts;
    std::vector<PhysicsContactEvent> staged_pending_seps;
    Impl::StagedContactRing staged_contact_ring;
    std::vector<Impl::StagedJointMotor> staged_joint_motors;
    std::map<Impl::ActiveSensorKey, SensorEvent> staged_active_sensors;
    std::vector<SensorEvent> staged_pending_sensor_exits;
    std::vector<SensorEvent> staged_step_sensor_events;
    const bool use_same_topology_fast_path =
        same_topology &&
        impl_->parse_same_topology_state(version, topo_ptr, topo_len, staged_meta,
                                         staged_active_contacts, staged_pending_seps,
                                         staged_contact_ring,
                                         staged_joint_motors, staged_active_sensors,
                                         staged_pending_sensor_exits,
                                         staged_step_sensor_events);

    if (!use_same_topology_fast_path) {
        if (!allow_topology_rebuild || topo_len == 0u) return false;

        // Phase 1: Parse full topology + optional AECT + v5 AEP5 trailer BEFORE constructing Jolt bodies
        // (0 bits mutated on impl_ if anything fails; v5 per-body flags like is_sensor / convex_radius
        //  are merged onto parsed_bodies before Jolt shape/body construction).
        core::LeReader tr(topo_ptr, topo_len);
        core::u32 saved_next_gen = 1u, saved_next_jolt_idx = 0u, jolt_free_cnt = 0u, jolt_seq_cnt = 0u;
        core::u32 free_b_cnt = 0u, free_c_cnt = 0u, body_slots = 0u;
        if (!tr.read_u32(saved_next_gen) || !tr.read_u32(saved_next_jolt_idx) ||
            !tr.read_u32(jolt_free_cnt)) {
            return false;
        }
        if (saved_next_jolt_idx > impl_->cfg.max_bodies ||
            saved_next_jolt_idx > JPH::BodyID::cMaxBodyIndex + 1u ||
            jolt_free_cnt > saved_next_jolt_idx) {
            return false;
        }
        std::vector<core::u32> saved_jolt_free(jolt_free_cnt);
        for (core::u32 i = 0u; i < jolt_free_cnt; ++i) {
            if (!tr.read_u32(saved_jolt_free[i]) || saved_jolt_free[i] >= saved_next_jolt_idx) return false;
        }
        if (!tr.read_u32(jolt_seq_cnt) || jolt_seq_cnt != saved_next_jolt_idx) return false;
        std::vector<core::u8> saved_jolt_seq(jolt_seq_cnt);
        if (jolt_seq_cnt > 0u && !tr.read_bytes(saved_jolt_seq.data(), jolt_seq_cnt)) return false;

        if (!tr.read_u32(free_b_cnt)) return false;
        if (free_b_cnt > impl_->cfg.max_bodies * 2u) return false;
        std::vector<core::u32> saved_free_b(free_b_cnt);
        for (core::u32 i = 0u; i < free_b_cnt; ++i) {
            if (!tr.read_u32(saved_free_b[i])) return false;
        }
        if (!tr.read_u32(free_c_cnt)) return false;
        if (free_c_cnt > impl_->cfg.max_bodies * 2u) return false;
        std::vector<core::u32> saved_free_c(free_c_cnt);
        for (core::u32 i = 0u; i < free_c_cnt; ++i) {
            if (!tr.read_u32(saved_free_c[i])) return false;
        }
        if (!tr.read_u32(body_slots)) return false;
        if (body_slots > impl_->cfg.max_bodies * 2u) return false;

        std::vector<TrackedBody> parsed_bodies;
        std::vector<core::u32>   parsed_jolt_ids(body_slots, 0u);
        parsed_bodies.reserve(body_slots);
        for (core::u32 bi_idx = 0u; bi_idx < body_slots; ++bi_idx) {
            core::u8 alive_u8 = 0u;
            core::u32 gen = 0u;
            if (!tr.read_u8(alive_u8) || !tr.read_u32(gen)) return false;
            if (alive_u8 == 0u) {
                TrackedBody dead{};
                dead.alive      = false;
                dead.generation = gen;
                parsed_bodies.push_back(std::move(dead));
                continue;
            }

            TrackedBody tb{};
            core::u32 jolt_id_raw = 0u;
            tb.alive      = true;
            tb.generation = gen;
            if (!tr.read_u32(jolt_id_raw) ||
                !tr.read_u16(tb.layer) || !tr.read_u8(tb.is_kinematic) || !tr.read_u8(tb.is_static) ||
                !tr.read_u8(tb.shape_kind) ||
                !tr.read_f32(tb.dim0) || !tr.read_f32(tb.dim1) || !tr.read_f32(tb.dim2) ||
                !tr.read_f32(tb.mass) || !tr.read_f32(tb.friction) || !tr.read_f32(tb.restitution) ||
                !tr.read_f32(tb.linear_damping) || !tr.read_f32(tb.angular_damping) ||
                !tr.read_f32(tb.characteristic_radius) ||
                !tr.read_u32(tb.entity_id) || !tr.read_u16(tb.material_id) ||
                !tr.read_u64(tb.user_id) || !tr.read_u64(tb.shape_hash) ||
                !tr.read_f32(tb.static_pos.x) || !tr.read_f32(tb.static_pos.y) || !tr.read_f32(tb.static_pos.z) ||
                !tr.read_f32(tb.static_rot.x) || !tr.read_f32(tb.static_rot.y) ||
                !tr.read_f32(tb.static_rot.z) || !tr.read_f32(tb.static_rot.w)) {
                return false;
            }
            if (!ObjectLayers::is_layer_a(tb.layer)) return false;
            if (tb.is_static == 0u) {
                tb.static_pos = {0.0f, 0.0f, 0.0f};
                tb.static_rot = {0.0f, 0.0f, 0.0f, 1.0f};
            }
            if (!core::is_finite_f32(tb.friction) || tb.friction < 0.0f ||
                !core::is_finite_f32(tb.restitution) || tb.restitution < 0.0f ||
                !core::is_finite_f32(tb.linear_damping) || tb.linear_damping < 0.0f ||
                !core::is_finite_f32(tb.angular_damping) || tb.angular_damping < 0.0f ||
                !core::is_finite_f32(tb.characteristic_radius)) {
                return false;
            }
            parsed_jolt_ids[bi_idx] = jolt_id_raw;

            if (tb.shape_kind == static_cast<core::u8>(TrackedShapeKind::Mesh)) {
                core::u32 vc = 0u, ic = 0u;
                if (!tr.read_u32(vc) || vc < 3u) return false;
                if (static_cast<core::u64>(vc) * 12u > tr.remaining()) return false;
                tb.mesh_verts.resize(vc);
                for (core::u32 k = 0u; k < vc; ++k) {
                    if (!tr.read_f32(tb.mesh_verts[k].x) || !tr.read_f32(tb.mesh_verts[k].y) || !tr.read_f32(tb.mesh_verts[k].z)) {
                        return false;
                    }
                }
                if (!tr.read_u32(ic) || ic < 3u || (ic % 3u) != 0u) return false;
                if (static_cast<core::u64>(ic) * 4u > tr.remaining()) return false;
                tb.mesh_indices.resize(ic);
                for (core::u32 k = 0u; k < ic; ++k) {
                    if (!tr.read_u32(tb.mesh_indices[k]) || tb.mesh_indices[k] >= vc) return false;
                }
            } else if (tb.shape_kind == static_cast<core::u8>(TrackedShapeKind::ConvexHull)) {
                core::u32 pc = 0u;
                if (!tr.read_u32(pc) || pc < 4u) return false;
                if (static_cast<core::u64>(pc) * 12u > tr.remaining()) return false;
                tb.hull_points.resize(pc);
                for (core::u32 k = 0u; k < pc; ++k) {
                    if (!tr.read_f32(tb.hull_points[k].x) || !tr.read_f32(tb.hull_points[k].y) || !tr.read_f32(tb.hull_points[k].z)) {
                        return false;
                    }
                }
            } else if (tb.shape_kind == static_cast<core::u8>(TrackedShapeKind::HeightField)) {
                core::u32 sc = 0u;
                if (!tr.read_u32(tb.hf_grid_w) || !tr.read_u32(tb.hf_grid_h) ||
                    !tr.read_f32(tb.hf_scale.x) || !tr.read_f32(tb.hf_scale.y) || !tr.read_f32(tb.hf_scale.z) ||
                    !tr.read_f32(tb.hf_offset.x) || !tr.read_f32(tb.hf_offset.y) || !tr.read_f32(tb.hf_offset.z) ||
                    !tr.read_u32(sc)) {
                    return false;
                }
                if (tb.hf_grid_w < 2u || tb.hf_grid_h < 2u ||
                    sc != static_cast<core::u64>(tb.hf_grid_w) * tb.hf_grid_h ||
                    static_cast<core::u64>(sc) * 4u > tr.remaining()) {
                    return false;
                }
                tb.hf_samples.resize(sc);
                for (core::u32 k = 0u; k < sc; ++k) {
                    if (!tr.read_f32(tb.hf_samples[k])) return false;
                }
            } else if (tb.shape_kind != static_cast<core::u8>(TrackedShapeKind::Box) &&
                       tb.shape_kind != static_cast<core::u8>(TrackedShapeKind::Sphere) &&
                       tb.shape_kind != static_cast<core::u8>(TrackedShapeKind::Capsule)) {
                return false;
            }
            parsed_bodies.push_back(std::move(tb));
        }

        core::u32 char_slots = 0u;
        if (!tr.read_u32(char_slots)) return false;
        if (static_cast<uint64_t>(char_slots) > static_cast<uint64_t>(impl_->cfg.max_bodies) * 2ULL) return false;
        struct ParsedCharSpec {
            bool      alive       = false;
            core::u32 generation  = 0u;
            core::f32 radius      = 0.0f;
            core::f32 half_height = 0.0f;
            core::f32 max_slope   = 0.0f;
            core::f32 mass        = 0.0f;
        };
        std::vector<ParsedCharSpec> parsed_chars(char_slots);
        for (core::u32 ci = 0u; ci < char_slots; ++ci) {
            core::u8 alive_u8 = 0u;
            core::u32 gen = 0u;
            if (!tr.read_u8(alive_u8) || !tr.read_u32(gen)) return false;
            parsed_chars[ci].alive      = (alive_u8 != 0u);
            parsed_chars[ci].generation = gen;
            if (alive_u8 == 0u) continue;
            if (!tr.read_f32(parsed_chars[ci].radius) || !tr.read_f32(parsed_chars[ci].half_height) ||
                !tr.read_f32(parsed_chars[ci].max_slope) || !tr.read_f32(parsed_chars[ci].mass)) {
                return false;
            }
        }

        std::map<Impl::ActiveContactKey, PhysicsContactEvent> rb_active_contacts;
        std::vector<PhysicsContactEvent> rb_pending_seps;
        Impl::StagedContactRing rb_contact_ring;
        Impl::StagedV5Extension staged_v5{};
        if (!Impl::read_topo_extensions(tr, version, impl_->cfg.max_bodies, parsed_bodies,
                                        rb_active_contacts, rb_pending_seps, rb_contact_ring, staged_v5)) {
            return false;
        }

        std::vector<core::u8> has_v5_body_meta(body_slots, 0u);
        if (version == kPhysicsSnapVersionV5) {
            for (const auto& bm : staged_v5.body_meta) {
                if (has_v5_body_meta[bm.slot_idx] != 0u) return false;
                has_v5_body_meta[bm.slot_idx] = 1u;
                parsed_bodies[bm.slot_idx].is_sensor     = bm.is_sensor;
                parsed_bodies[bm.slot_idx].convex_radius = bm.convex_radius;
            }
            // Validate every sensor/capsule/dynamic-hull body has consistent v5 metadata & layer
            for (core::u32 bi_idx = 0u; bi_idx < body_slots; ++bi_idx) {
                const auto& tb = parsed_bodies[bi_idx];
                if (!tb.alive) continue;
                if ((tb.is_sensor != 0u) != (tb.layer == ObjectLayers::kGameplaySensor)) return false;
                if (Impl::body_requires_v5_meta(tb) != (has_v5_body_meta[bi_idx] != 0u)) return false;
            }
            // Validate joints refer to non-sensor, non-(static+static) bodies with matching generations
            for (const auto& tj : staged_v5.joints) {
                if (!tj.alive) continue;
                const TrackedBody& ba = parsed_bodies[tj.body_a_slot];
                const TrackedBody& bb = parsed_bodies[tj.body_b_slot];
                if (ba.is_sensor != 0u || bb.is_sensor != 0u) return false;
                if (ba.is_static != 0u && bb.is_static != 0u) return false;
                if (tj.desc.body_a.index != tj.body_a_slot || tj.desc.body_a.generation != ba.generation ||
                    tj.desc.body_b.index != tj.body_b_slot || tj.desc.body_b.generation != bb.generation) {
                    return false;
                }
            }
            for (const auto& kv : staged_v5.active_sensors) {
                if (parsed_bodies[kv.second.sensor.index].is_sensor == 0u ||
                    parsed_bodies[kv.second.other.index].is_sensor != 0u) {
                    return false;
                }
            }
        } else {
            for (const auto& tb : parsed_bodies) {
                if (!tb.alive) continue;
                if (tb.layer == ObjectLayers::kGameplaySensor ||
                    tb.shape_kind == static_cast<core::u8>(TrackedShapeKind::Capsule) ||
                    (tb.shape_kind == static_cast<core::u8>(TrackedShapeKind::ConvexHull) && tb.is_static == 0u)) {
                    return false;
                }
            }
        }

        // Phase 2: Construct brand-new Impl, bodies, characters, and canonical-order joints
        auto new_impl = std::make_unique<Impl>();
        new_impl->cfg                  = impl_->cfg;
        new_impl->bound_navmesh_hash   = impl_->bound_navmesh_hash;
        new_impl->current_dt           = impl_->current_dt;
        new_impl->next_jolt_body_index = 0u;
        new_impl->temp_alloc           = std::make_unique<JPH::TempAllocatorImpl>(
            static_cast<JPH::uint>(new_impl->cfg.temp_allocator_bytes));
        if (new_impl->cfg.num_threads <= 1) {
            new_impl->job_system = std::make_unique<JPH::JobSystemSingleThreaded>(JPH::cMaxPhysicsJobs);
        } else {
            const int workers = static_cast<int>(new_impl->cfg.num_threads - 1);
            new_impl->job_system = std::make_unique<JPH::JobSystemThreadPool>(
                JPH::cMaxPhysicsJobs, JPH::cMaxPhysicsBarriers, workers);
        }
        new_impl->system.Init(
            new_impl->cfg.max_bodies, 0, new_impl->cfg.max_body_pairs, new_impl->cfg.max_contact_constraints,
            new_impl->bp_interface, new_impl->obj_vs_bp_filter, new_impl->obj_pair_filter);
        {
            JPH::PhysicsSettings settings = new_impl->system.GetPhysicsSettings();
            settings.mNumVelocitySteps    = 10;
            settings.mNumPositionSteps    = 2;
            new_impl->system.SetPhysicsSettings(settings);
        }
        new_impl->system.SetGravity(to_jph(new_impl->cfg.gravity));
        new_impl->contact_listener.impl = new_impl.get();
        new_impl->system.SetContactListener(&new_impl->contact_listener);
        new_impl->jolt_index_to_tracked.assign(new_impl->cfg.max_bodies, 0xFFFFFFFFu);
        new_impl->initialized = true;
        new_impl->bodies.reserve(body_slots);

        JPH::BodyInterface& bi = new_impl->system.GetBodyInterface();

        for (core::u32 bi_idx = 0u; bi_idx < body_slots; ++bi_idx) {
            TrackedBody& tb = parsed_bodies[bi_idx];
            if (!tb.alive) {
                new_impl->bodies.push_back(std::move(tb));
                continue;
            }

            JPH::ShapeRefC shape;
            JPH::RVec3 init_pos(tb.static_pos.x, tb.static_pos.y, tb.static_pos.z);
            JPH::Quat  init_rot = JPH::Quat::sIdentity();
            if (tb.is_static != 0u) {
                if (!try_to_jph_unit_quat_exact(tb.static_rot, init_rot) &&
                    !try_to_jph_quat(tb.static_rot, init_rot)) {
                    return false;
                }
            }

            if (tb.shape_kind == static_cast<core::u8>(TrackedShapeKind::Box)) {
                JPH::BoxShapeSettings scfg(JPH::Vec3(tb.dim0, tb.dim1, tb.dim2));
                scfg.SetEmbedded();
                auto sr = scfg.Create();
                if (sr.HasError()) return false;
                shape = sr.Get();
            } else if (tb.shape_kind == static_cast<core::u8>(TrackedShapeKind::Sphere)) {
                JPH::SphereShapeSettings scfg(tb.dim0);
                scfg.SetEmbedded();
                auto sr = scfg.Create();
                if (sr.HasError()) return false;
                shape = sr.Get();
            } else if (tb.shape_kind == static_cast<core::u8>(TrackedShapeKind::Capsule)) {
                if (!core::is_finite_f32(tb.dim0) || tb.dim0 <= 0.0f ||
                    !core::is_finite_f32(tb.dim1) || tb.dim1 <= 0.0f) {
                    return false;
                }
                JPH::CapsuleShapeSettings scfg(tb.dim1, tb.dim0);
                scfg.SetEmbedded();
                auto sr = scfg.Create();
                if (sr.HasError()) return false;
                shape = sr.Get();
            } else if (tb.shape_kind == static_cast<core::u8>(TrackedShapeKind::Mesh)) {
                const core::u32 vc = static_cast<core::u32>(tb.mesh_verts.size());
                const core::u32 ic = static_cast<core::u32>(tb.mesh_indices.size());
                core::u64 recomputed = 0u;
                if (!Impl::recompute_mesh_shape_hash(tb.mesh_verts, tb.mesh_indices, recomputed) ||
                    recomputed != tb.shape_hash) {
                    return false;
                }
                JPH::VertexList jv;
                jv.reserve(vc);
                for (core::u32 k = 0u; k < vc; ++k) {
                    jv.push_back(JPH::Float3(tb.mesh_verts[k].x, tb.mesh_verts[k].y, tb.mesh_verts[k].z));
                }
                JPH::IndexedTriangleList jt;
                jt.reserve(ic / 3u);
                for (core::u32 t = 0u; t < ic / 3u; ++t) {
                    jt.push_back(JPH::IndexedTriangle(
                        tb.mesh_indices[t * 3u + 0u], tb.mesh_indices[t * 3u + 1u], tb.mesh_indices[t * 3u + 2u],
                        0u, static_cast<JPH::uint32>(t)));
                }
                JPH::MeshShapeSettings mcfg(std::move(jv), std::move(jt));
                mcfg.mPerTriangleUserData = true;
                mcfg.SetEmbedded();
                auto sr = mcfg.Create();
                if (sr.HasError()) return false;
                shape = sr.Get();
            } else if (tb.shape_kind == static_cast<core::u8>(TrackedShapeKind::ConvexHull)) {
                const core::u32 pc = static_cast<core::u32>(tb.hull_points.size());
                JPH::Array<JPH::Vec3> jp;
                jp.reserve(pc);
                core::Vec3 mn{ 1e30f,  1e30f,  1e30f};
                core::Vec3 mx{-1e30f, -1e30f, -1e30f};
                for (core::u32 k = 0u; k < pc; ++k) {
                    const auto& p = tb.hull_points[k];
                    jp.push_back(JPH::Vec3(p.x, p.y, p.z));
                    mn.x = std::min(mn.x, p.x); mn.y = std::min(mn.y, p.y); mn.z = std::min(mn.z, p.z);
                    mx.x = std::max(mx.x, p.x); mx.y = std::max(mx.y, p.y); mx.z = std::max(mx.z, p.z);
                }
                core::u64 recomputed = 0u;
                const bool is_v5_hull = (has_v5_body_meta[bi_idx] != 0u);
                const bool hash_ok = is_v5_hull
                    ? Impl::recompute_v5_hull_shape_hash(tb.hull_points, tb.convex_radius, recomputed)
                    : Impl::recompute_hull_shape_hash(tb.hull_points, recomputed);
                if (!hash_ok || recomputed != tb.shape_hash) {
                    return false;
                }
                const core::f32 min_ext = std::min(mx.x - mn.x, std::min(mx.y - mn.y, mx.z - mn.z));
                const core::f32 convex_radius = is_v5_hull
                    ? tb.convex_radius
                    : std::max(0.001f, std::min(JPH::cDefaultConvexRadius, 0.25f * min_ext));
                JPH::ConvexHullShapeSettings hcfg(jp, convex_radius);
                hcfg.SetEmbedded();
                auto sr = hcfg.Create();
                if (sr.HasError()) return false;
                shape = sr.Get();
            } else if (tb.shape_kind == static_cast<core::u8>(TrackedShapeKind::HeightField)) {
                core::u64 recomputed = 0u;
                if (!Impl::recompute_heightfield_shape_hash(tb.hf_grid_w, tb.hf_grid_h,
                                                            tb.hf_scale, tb.hf_offset,
                                                            tb.hf_samples, recomputed) ||
                    recomputed != tb.shape_hash) {
                    return false;
                }
                const core::u32 max_dim = std::max(tb.hf_grid_w, tb.hf_grid_h);
                const core::u32 sample_count = std::max(4u, (max_dim + 1u) & ~1u);
                std::vector<core::f32> padded(static_cast<core::usize>(sample_count) * sample_count,
                                              JPH::HeightFieldShapeConstants::cNoCollisionValue);
                for (core::u32 z = 0u; z < tb.hf_grid_h; ++z) {
                    for (core::u32 x = 0u; x < tb.hf_grid_w; ++x) {
                        padded[static_cast<core::usize>(z) * sample_count + x] =
                            tb.hf_samples[static_cast<core::usize>(z) * tb.hf_grid_w + x];
                    }
                }
                JPH::HeightFieldShapeSettings hfcfg(padded.data(), to_jph(tb.hf_offset), to_jph(tb.hf_scale), sample_count);
                hfcfg.mBlockSize     = 2;
                hfcfg.mBitsPerSample = 16;
                hfcfg.SetEmbedded();
                auto sr = hfcfg.Create();
                if (sr.HasError()) return false;
                shape = sr.Get();
                init_pos = JPH::RVec3::sZero();
                init_rot = JPH::Quat::sIdentity();
            } else {
                return false;
            }

            const JPH::EMotionType mtype = (tb.is_static != 0u) ? JPH::EMotionType::Static
                : ((tb.is_kinematic != 0u) ? JPH::EMotionType::Kinematic : JPH::EMotionType::Dynamic);
            tb.gravity_factor = (tb.is_static != 0u) ? 0.0f : 1.0f;
            JPH::BodyCreationSettings bcs(shape, init_pos, init_rot, mtype, tb.layer);
            bcs.mIsSensor    = (tb.is_sensor != 0u);
            bcs.mFriction    = tb.friction;
            bcs.mRestitution = tb.restitution;
            bcs.mUserData    = tb.user_id;
            if (mtype == JPH::EMotionType::Kinematic && tb.is_sensor != 0u) {
                bcs.mCollideKinematicVsNonDynamic = true;
            }
            if (mtype == JPH::EMotionType::Dynamic) {
                bcs.mOverrideMassProperties       = JPH::EOverrideMassProperties::CalculateInertia;
                bcs.mMassPropertiesOverride.mMass = tb.mass;
                bcs.mLinearDamping                = tb.linear_damping;
                bcs.mAngularDamping               = tb.angular_damping;
                bcs.mGravityFactor                = tb.gravity_factor;
            }

            JPH::Body* body = bi.CreateBodyWithID(JPH::BodyID(parsed_jolt_ids[bi_idx]), bcs);
            if (!body) return false;
            bi.AddBody(body->GetID(), (mtype == JPH::EMotionType::Static) ? JPH::EActivation::DontActivate
                                                                          : JPH::EActivation::Activate);
            tb.jolt_id = body->GetID();
            if (mtype == JPH::EMotionType::Dynamic) {
                if (const auto* mp = body->GetMotionPropertiesUnchecked()) {
                    const JPH::Vec3 ii = mp->GetInverseInertiaDiagonal();
                    tb.inv_inertia[0] = ii.GetX();
                    tb.inv_inertia[1] = ii.GetY();
                    tb.inv_inertia[2] = ii.GetZ();
                }
            }
            (void)new_impl->register_tracked_body_sequential(tb);
        }

        new_impl->chars.reserve(char_slots);
        for (core::u32 ci = 0u; ci < char_slots; ++ci) {
            const auto& pc = parsed_chars[ci];
            if (!pc.alive) {
                TrackedChar dead{};
                dead.alive      = false;
                dead.generation = pc.generation;
                new_impl->chars.push_back(std::move(dead));
                continue;
            }
            JPH::CharacterVirtualSettings cv_cfg;
            cv_cfg.mShape            = new JPH::CapsuleShape(pc.half_height, pc.radius);
            cv_cfg.mMass             = pc.mass;
            cv_cfg.mMaxStrength      = 100.0f;
            cv_cfg.mMaxSlopeAngle    = pc.max_slope;
            cv_cfg.mBackFaceMode     = JPH::EBackFaceMode::CollideWithBackFaces;
            cv_cfg.mSupportingVolume = JPH::Plane(JPH::Vec3::sAxisY(), -pc.radius);
            JPH::Ref<JPH::CharacterVirtual> cv = new JPH::CharacterVirtual(
                &cv_cfg, JPH::RVec3::sZero(), JPH::Quat::sIdentity(), 0, &new_impl->system);
            new_impl->chars.push_back(TrackedChar{cv, {0.0f, 0.0f, 0.0f}, pc.generation,
                                                  pc.radius, pc.half_height, pc.max_slope, pc.mass, true});
        }

        // Rebuild joints in canonical creation_seq ASC order (restoring exact Jolt ConstraintManager order
        // and WorldSpace local-anchor frames from each joint's creation-time body poses before Jolt RestoreState).
        if (version == kPhysicsSnapVersionV5) {
            new_impl->next_joint_seq   = staged_v5.next_joint_seq;
            new_impl->free_joint_slots = std::move(staged_v5.free_joint_slots);
            new_impl->joints           = std::move(staged_v5.joints);

            std::vector<core::u32> sorted_live_j;
            sorted_live_j.reserve(new_impl->joints.size());
            for (core::u32 j = 0u; j < new_impl->joints.size(); ++j) {
                if (new_impl->joints[j].alive) sorted_live_j.push_back(j);
            }
            std::sort(sorted_live_j.begin(), sorted_live_j.end(), [&](core::u32 a, core::u32 b) noexcept {
                return new_impl->joints[a].creation_seq < new_impl->joints[b].creation_seq;
            });

            auto& lock_iface = new_impl->system.GetBodyLockInterfaceNoLock();
            new_impl->active_joint_order.reserve(sorted_live_j.size());
            for (core::u32 jslot : sorted_live_j) {
                TrackedJoint& tj = new_impl->joints[jslot];
                TrackedBody&  ta = new_impl->bodies[tj.body_a_slot];
                TrackedBody&  tb = new_impl->bodies[tj.body_b_slot];

                JPH::Quat qa, qb;
                if (!try_to_jph_unit_quat_exact(tj.body_a_join_rot, qa) ||
                    !try_to_jph_unit_quat_exact(tj.body_b_join_rot, qb)) {
                    new_impl->clear_all_joints_unlocked();
                    return false;
                }
                if (ta.is_static == 0u) {
                    bi.SetPositionAndRotation(
                        ta.jolt_id,
                        JPH::RVec3(tj.body_a_join_pos.x, tj.body_a_join_pos.y, tj.body_a_join_pos.z),
                        qa, JPH::EActivation::DontActivate);
                }
                if (tb.is_static == 0u) {
                    bi.SetPositionAndRotation(
                        tb.jolt_id,
                        JPH::RVec3(tj.body_b_join_pos.x, tj.body_b_join_pos.y, tj.body_b_join_pos.z),
                        qb, JPH::EActivation::DontActivate);
                }

                JPH::Ref<JPH::TwoBodyConstraint> c;
                {
                    const JPH::BodyID lock_ids[2] = {ta.jolt_id, tb.jolt_id};
                    JPH::BodyLockMultiWrite lock(lock_iface, lock_ids, 2);
                    JPH::Body* jb_a = lock.GetBody(0);
                    JPH::Body* jb_b = lock.GetBody(1);
                    if (!jb_a || !jb_b) {
                        new_impl->clear_all_joints_unlocked();
                        return false;
                    }
                    c = build_jolt_joint(tj.desc, *jb_a, *jb_b);
                }
                if (!c) {
                    new_impl->clear_all_joints_unlocked();
                    return false;
                }
                new_impl->system.AddConstraint(c.GetPtr());
                tj.constraint = std::move(c);
                new_impl->active_joint_order.push_back(jslot);
                ta.attached_joints.push_back(jslot);
                tb.attached_joints.push_back(jslot);
                ++new_impl->alive_joint_count;
            }
        }

        // Validate restored free lists & Jolt BodyID allocator state cleanly without duplicates or collisions
        {
            std::vector<core::u8> seen_b(body_slots, 0u);
            for (core::u32 s : saved_free_b) {
                if (s >= body_slots || new_impl->bodies[s].alive || seen_b[s]) {
                    new_impl->clear_all_joints_unlocked();
                    return false;
                }
                seen_b[s] = 1u;
            }
            std::vector<core::u8> seen_c(char_slots, 0u);
            for (core::u32 s : saved_free_c) {
                if (s >= char_slots || new_impl->chars[s].alive || seen_c[s]) {
                    new_impl->clear_all_joints_unlocked();
                    return false;
                }
                seen_c[s] = 1u;
            }
            std::vector<core::u8> jolt_live(saved_next_jolt_idx, 0u);
            for (const auto& tb : new_impl->bodies) {
                if (!tb.alive || !ObjectLayers::is_layer_a(tb.layer)) continue;
                const core::u32 jidx = tb.jolt_id.GetIndex();
                if (jidx >= saved_next_jolt_idx || jolt_live[jidx] != 0u) {
                    new_impl->clear_all_joints_unlocked();
                    return false;
                }
                if (saved_jolt_seq[jidx] != tb.jolt_id.GetSequenceNumber()) {
                    new_impl->clear_all_joints_unlocked();
                    return false;
                }
                jolt_live[jidx] = 1u;
            }
            std::vector<core::u8> jolt_free_seen(saved_next_jolt_idx, 0u);
            for (core::u32 jidx : saved_jolt_free) {
                if (jidx >= saved_next_jolt_idx || jolt_live[jidx] != 0u || jolt_free_seen[jidx] != 0u) {
                    new_impl->clear_all_joints_unlocked();
                    return false;
                }
                jolt_free_seen[jidx] = 1u;
            }
        }
        new_impl->next_gen             = saved_next_gen;
        new_impl->next_jolt_body_index = saved_next_jolt_idx;
        new_impl->jolt_free_indices    = std::move(saved_jolt_free);
        new_impl->jolt_seq_numbers     = std::move(saved_jolt_seq);
        new_impl->free_body_slots      = std::move(saved_free_b);
        new_impl->free_char_slots      = std::move(saved_free_c);
        if (version == kPhysicsSnapVersionV5) {
            new_impl->active_sensors       = std::move(staged_v5.active_sensors);
            new_impl->pending_sensor_exits = std::move(staged_v5.pending_sensor_exits);
            new_impl->step_sensor_events   = std::move(staged_v5.step_sensor_events);
        }

        if (new_impl->count_layer_a_tracked_bodies() != la_body_cnt ||
            new_impl->count_alive_chars() != char_cnt ||
            new_impl->compute_topology_hash_uncached() != topo_hash) {
            new_impl->clear_all_joints_unlocked();
            return false;
        }

        // Restore CharacterVirtual states onto new_impl (reject duplicate or missing character slots)
        if (char_cnt > 0u) {
            std::vector<core::u8> seen_char_slots(new_impl->chars.size(), 0u);
            core::usize char_offset = 0u;
            for (core::u32 k = 0u; k < char_cnt; ++k) {
                core::LeReader cr(char_ptr + char_offset, char_len - char_offset);
                core::u32 idx = 0u, gen = 0u, cv_len = 0u;
                core::Vec3 dv{};
                if (!cr.read_u32(idx) || !cr.read_u32(gen) ||
                    !cr.read_f32(dv.x) || !cr.read_f32(dv.y) || !cr.read_f32(dv.z) ||
                    !cr.read_u32(cv_len)) {
                    new_impl->clear_all_joints_unlocked();
                    return false;
                }
                if (idx >= new_impl->chars.size() || !new_impl->chars[idx].alive ||
                    seen_char_slots[idx] != 0u ||
                    new_impl->chars[idx].generation != gen || !finite_vec3(dv) ||
                    cv_len > cr.remaining()) {
                    new_impl->clear_all_joints_unlocked();
                    return false;
                }
                seen_char_slots[idx] = 1u;
                const core::usize cv_start = char_offset + cr.pos();
                FlatStateRecorder cv_rec(char_ptr + cv_start, cv_len);
                new_impl->chars[idx].cv->RestoreState(cv_rec);
                if (cv_rec.IsFailed() || cv_rec.bytes_read() != cv_len) {
                    new_impl->clear_all_joints_unlocked();
                    return false;
                }
                new_impl->chars[idx].desired_vel = dv;
                char_offset = cv_start + cv_len;
            }
            if (char_offset != char_len) {
                new_impl->clear_all_joints_unlocked();
                return false;
            }
        } else if (char_len != 0u) {
            new_impl->clear_all_joints_unlocked();
            return false;
        }

        // Pre-flight validate Jolt state stream (including constraints, mEnabled bools, and motor parity)
        // BEFORE calling Jolt RestoreState so invalid/conflicting streams fail closed with zero UB.
        {
            std::vector<ExpectedJointState> rb_expected_joints;
            rb_expected_joints.reserve(new_impl->active_joint_order.size());
            for (core::u32 jslot : new_impl->active_joint_order) {
                const TrackedJoint& tj = new_impl->joints[jslot];
                rb_expected_joints.push_back(ExpectedJointState{
                    tj.desc.kind, tj.desc.motor.mode,
                    tj.desc.motor.target_velocity, tj.desc.motor.target_position
                });
            }
            if (preflight_jolt_state_stream(new_impl->system, new_impl->cfg,
                                            rb_expected_joints, jolt_ptr, jolt_len) !=
                JoltPreflightResult::Ok) {
                new_impl->clear_all_joints_unlocked();
                return false;
            }
        }

        // Restore Jolt state (bodies + contacts + constraint warm-start/motor state) onto new_impl
        FlatStateRecorder jolt_rec(jolt_ptr, jolt_len);
        if (!new_impl->system.RestoreState(jolt_rec, nullptr) ||
            jolt_rec.IsFailed() || jolt_rec.bytes_read() != jolt_len) {
            new_impl->clear_all_joints_unlocked();
            return false;
        }
        if (new_impl->system.GetNumBodies() > 0u) {
            new_impl->system.OptimizeBroadPhase();
        }

        if (nav_included != 0u) {
            NavSnapshot nav_snap{};
            nav_snap.bytes.assign(nav_ptr, nav_ptr + nav_len);
            if (!nav->restore_snapshot(nav_snap)) {
                new_impl->clear_all_joints_unlocked();
                return false;
            }
        }

        new_impl->tick                       = snap_tick;
        new_impl->cached_topology_hash       = topo_hash;
        new_impl->topology_dirty             = false;
        new_impl->topology_bytes_dirty       = true;
        new_impl->active_contacts            = std::move(rb_active_contacts);
        new_impl->pending_remove_separations = std::move(rb_pending_seps);
        new_impl->apply_staged_contact_ring(rb_contact_ring);
        new_impl->last_step_errors           = StepErrorBits::kNone;

        // Atomic commit: preserve monotonic Layer-B visual generation counter so pre-restore
        // Layer-B handles remain permanently invalidated after rebuild, detach old joints & listener, then swap.
        const core::u64 carried_gen_b = impl_->visual ? impl_->visual->next_gen_b : impl_->next_visual_gen_b;
        new_impl->next_visual_gen_b   = (carried_gen_b == 0ULL) ? 1ULL : carried_gen_b;
        new_impl->owns_runtime_ref    = impl_->owns_runtime_ref;
        impl_->owns_runtime_ref       = false;
        impl_->clear_all_joints_unlocked();
        impl_->system.SetContactListener(nullptr);
        impl_->visual.reset();
        impl_.swap(new_impl);
        return true;
    }

    // 3. Same-topology fast path: validate character framing without duplicates
    struct StagedChar {
        core::u32       slot_idx = 0u;
        core::Vec3      desired_vel{};
        const core::u8* cv_ptr = nullptr;
        core::u32       cv_len = 0;
    };
    constexpr core::usize kStackCharCap = 16u;
    std::array<StagedChar, kStackCharCap> stack_chars{};
    std::vector<StagedChar> heap_chars;
    StagedChar* staged_chars = stack_chars.data();
    if (char_cnt > kStackCharCap) {
        heap_chars.resize(char_cnt);
        staged_chars = heap_chars.data();
    }
    if (char_cnt > 0u) {
        std::array<core::u8, kStackCharCap> stack_seen_chars{};
        std::vector<core::u8> heap_seen_chars;
        core::u8* seen_char_slots = stack_seen_chars.data();
        if (impl_->chars.size() > kStackCharCap) {
            heap_seen_chars.assign(impl_->chars.size(), 0u);
            seen_char_slots = heap_seen_chars.data();
        }
        core::usize char_offset = 0u;
        for (core::u32 i = 0; i < char_cnt; ++i) {
            core::LeReader cr(char_ptr + char_offset, char_len - char_offset);
            core::u32 idx = 0, gen = 0, cv_len = 0;
            core::Vec3 dv{};
            if (!cr.read_u32(idx) || !cr.read_u32(gen) ||
                !cr.read_f32(dv.x) || !cr.read_f32(dv.y) || !cr.read_f32(dv.z) ||
                !cr.read_u32(cv_len)) {
                return false;
            }
            if (idx >= impl_->chars.size() || !impl_->chars[idx].alive ||
                seen_char_slots[idx] != 0u ||
                gen != impl_->chars[idx].generation) {
                return false;
            }
            seen_char_slots[idx] = 1u;
            if (!finite_vec3(dv)) return false;
            if (cv_len > cr.remaining()) return false;
            const core::usize cv_start = char_offset + cr.pos();
            staged_chars[i] = StagedChar{idx, dv, char_ptr + cv_start, cv_len};
            char_offset = cv_start + cv_len;
        }
        if (char_offset != char_len) return false;
    } else if (char_len != 0u) {
        return false;
    }

    // 3b. Pre-flight validate Jolt state stream bounds, BodyIDs, constraints, and motor parity
    //     BEFORE mutating chars/nav/PhysicsSystem
    std::vector<ExpectedJointState> expected_joints;
    expected_joints.reserve(impl_->active_joint_order.size());
    for (core::u32 jslot : impl_->active_joint_order) {
        const TrackedJoint& tj = impl_->joints[jslot];
        ExpectedJointState ej{tj.desc.kind, tj.desc.motor.mode,
                              tj.desc.motor.target_velocity, tj.desc.motor.target_position};
        for (const auto& sm : staged_joint_motors) {
            if (sm.slot_idx == jslot) {
                ej.motor_mode      = sm.mode;
                ej.target_velocity = sm.target_velocity;
                ej.target_position = sm.target_position;
                break;
            }
        }
        expected_joints.push_back(ej);
    }
    bool use_jolt_backup = false;
    const JoltPreflightResult jolt_pf =
        preflight_jolt_state_stream(impl_->system, impl_->cfg, expected_joints,
                                    jolt_ptr, jolt_len, &use_jolt_backup);
    if (jolt_pf != JoltPreflightResult::Ok) {
        return false;
    }

    // 4. Stage character & nav rollback backups BEFORE mutating PhysicsSystem
    NavSnapshot backup_nav{};
    if (nav_included != 0u) {
        if (!nav->save_snapshot(backup_nav)) return false;
    }
    auto& char_backups = impl_->char_backup_scratch;
    auto rollback_chars = [&](core::u32 count) noexcept {
        for (core::u32 k = 0u; k < count; ++k) {
            const core::u32 sidx = staged_chars[k].slot_idx;
            FlatStateRecorder rb_rec(char_backups[k].cv_state.data(), char_backups[k].cv_state.size());
            impl_->chars[sidx].cv->RestoreState(rb_rec);
            impl_->chars[sidx].desired_vel = char_backups[k].desired_vel;
        }
    };
    if (char_cnt > 0u) {
        if (char_backups.size() < char_cnt) char_backups.resize(char_cnt);
        for (core::u32 i = 0; i < char_cnt; ++i) {
            const core::u32 sidx = staged_chars[i].slot_idx;
            char_backups[i].desired_vel = impl_->chars[sidx].desired_vel;
            char_backups[i].cv_state.clear();
            if (char_backups[i].cv_state.capacity() < 256u) char_backups[i].cv_state.reserve(256u);
            FlatStateRecorder bk_rec(char_backups[i].cv_state);
            impl_->chars[sidx].cv->SaveState(bk_rec);
            if (bk_rec.IsFailed()) return false;
        }
        for (core::u32 i = 0; i < char_cnt; ++i) {
            const core::u32 sidx = staged_chars[i].slot_idx;
            FlatStateRecorder cv_rec(staged_chars[i].cv_ptr, staged_chars[i].cv_len);
            impl_->chars[sidx].cv->RestoreState(cv_rec);
            if (cv_rec.IsFailed() || cv_rec.bytes_read() != staged_chars[i].cv_len) {
                rollback_chars(i + 1u);
                return false;
            }
            impl_->chars[sidx].desired_vel = staged_chars[i].desired_vel;
        }
    }

    if (nav_included != 0u) {
        NavSnapshot nav_snap{};
        nav_snap.bytes.assign(nav_ptr, nav_ptr + nav_len);
        if (!nav->restore_snapshot(nav_snap)) {
            rollback_chars(char_cnt);
            return false;
        }
    }

    // 5. Restore Jolt PhysicsSystem state. When pre-flight proved exact byte consumption and zero
    // constraints, skip the expensive SaveState backup on the hot rollback path; otherwise capture
    // a zero-alloc scratch backup so any failure rolls back atomically.
    if (use_jolt_backup) {
        auto& jolt_bk = impl_->jolt_backup_scratch;
        jolt_bk.clear();
        if (jolt_bk.capacity() < jolt_len) {
            jolt_bk.reserve(jolt_len);
        }
        FlatStateRecorder bk_jolt_rec(jolt_bk);
        impl_->system.SaveState(bk_jolt_rec, JPH::EStateRecorderState::All, nullptr);
        if (bk_jolt_rec.IsFailed()) {
            if (nav_included != 0u) (void)nav->restore_snapshot(backup_nav);
            rollback_chars(char_cnt);
            return false;
        }
    }

    FlatStateRecorder jolt_rec(jolt_ptr, jolt_len);
    if (!impl_->system.RestoreState(jolt_rec, nullptr) ||
        jolt_rec.IsFailed() || jolt_rec.bytes_read() != jolt_len) {
        if (use_jolt_backup) {
            FlatStateRecorder rb_jolt(impl_->jolt_backup_scratch.data(), impl_->jolt_backup_scratch.size());
            (void)impl_->system.RestoreState(rb_jolt, nullptr);
        }
        if (nav_included != 0u) (void)nav->restore_snapshot(backup_nav);
        rollback_chars(char_cnt);
        return false;
    }

    // 6. Commit mutable per-body descriptors, joint motors, and canonical active Layer A contact/sensor state
    impl_->apply_staged_body_metadata(staged_meta);
    impl_->apply_staged_joint_motors(staged_joint_motors);
    impl_->tick                       = snap_tick;
    impl_->active_contacts            = std::move(staged_active_contacts);
    impl_->pending_remove_separations = std::move(staged_pending_seps);
    impl_->apply_staged_contact_ring(staged_contact_ring);
    impl_->active_sensors             = std::move(staged_active_sensors);
    impl_->pending_sensor_exits       = std::move(staged_pending_sensor_exits);
    impl_->step_sensor_events         = std::move(staged_step_sensor_events);
    impl_->last_step_errors           = StepErrorBits::kNone;
    return true;
}

bool PhysicsWorld::restore_snapshot_legacy_backup(const PhysicsSnapshot& in, NavWorld* nav) noexcept {
    // Legacy full-backup-then-restore path preserved for rollback benchmarking,
    // sharing identical validation, mutable metadata, active contact/sensor restoration, and atomic rollback on failure.
    if (in.bytes.size() < kPhysHeaderBytes) return false;

    core::LeReader hr(in.bytes.data(), in.bytes.size());
    core::u32 magic = 0, version = 0, la_body_cnt = 0, char_cnt = 0;
    core::u32 nav_included = 0, nav_agents = 0;
    core::u64 snap_tick = 0, topo_hash = 0;
    core::u32 jolt_len = 0, char_len = 0, nav_len = 0, topo_len = 0;
    core::u64 total_len = 0, payload_xxh3 = 0, payload_fnv1a = 0, snap_navmesh_hash = 0;

    if (!hr.read_u32(magic) || !hr.read_u32(version) ||
        !hr.read_u64(snap_tick) || !hr.read_u32(la_body_cnt) || !hr.read_u32(char_cnt) ||
        !hr.read_u32(nav_included) || !hr.read_u32(nav_agents) ||
        !hr.read_u64(topo_hash) ||
        !hr.read_u32(jolt_len) || !hr.read_u32(char_len) || !hr.read_u32(nav_len) || !hr.read_u32(topo_len) ||
        !hr.read_u64(total_len) || !hr.read_u64(payload_xxh3) || !hr.read_u64(payload_fnv1a) ||
        !hr.read_u64(snap_navmesh_hash)) {
        return false;
    }

    if (magic != kPhysicsSnapMagic ||
        (version != kPhysicsSnapVersion && version != kPhysicsSnapVersionV5)) {
        return false;
    }
    if (total_len != in.bytes.size()) return false;
    const core::usize payload_len = in.bytes.size() - kPhysHeaderBytes;
    if (static_cast<core::usize>(jolt_len) + static_cast<core::usize>(char_len) +
        static_cast<core::usize>(nav_len) + static_cast<core::usize>(topo_len) != payload_len) {
        return false;
    }
    if (la_body_cnt != impl_->count_layer_a_tracked_bodies()) return false;
    if (char_cnt != impl_->count_alive_chars()) return false;
    if (topo_hash != impl_->compute_topology_hash_uncached()) return false;

    const core::u64 expected_nav_hash = (nav != nullptr) ? nav->navmesh_hash_64() : impl_->bound_navmesh_hash;
    if (snap_navmesh_hash != expected_nav_hash) return false;
    if (nav_included != 0u) {
        if (nav == nullptr || nav_len == 0u) return false;
        if (static_cast<core::i32>(nav_agents) != nav->active_agent_count()) return false;
    } else if (nav_len != 0u) {
        return false;
    }

    const core::u8* payload_ptr = in.bytes.data() + kPhysHeaderBytes;
    const core::u64 expected_xxh3 = core::xxh3_64(payload_ptr, payload_len, snap_tick ^ topo_hash ^ snap_navmesh_hash);
    if (expected_xxh3 != payload_xxh3) {
        return false;
    }
    const core::u64 expected_secondary = core::xxh3_64(
        payload_ptr, payload_len,
        0x9E3779B97F4A7C15ULL ^ expected_xxh3 ^ (snap_tick * 0xBF58476D1CE4E5B9ULL));
    if (expected_secondary != payload_fnv1a) {
        return false;
    }

    const core::u8* jolt_ptr = payload_ptr;
    const core::u8* char_ptr = jolt_ptr + jolt_len;
    const core::u8* nav_ptr  = char_ptr + char_len;
    const core::u8* topo_ptr = nav_ptr + nav_len;

    std::vector<Impl::StagedBodyMetadata> staged_meta;
    std::map<Impl::ActiveContactKey, PhysicsContactEvent> staged_active_contacts;
    std::vector<PhysicsContactEvent> staged_pending_seps;
    Impl::StagedContactRing staged_contact_ring;
    std::vector<Impl::StagedJointMotor> staged_joint_motors;
    std::map<Impl::ActiveSensorKey, SensorEvent> staged_active_sensors;
    std::vector<SensorEvent> staged_pending_sensor_exits;
    std::vector<SensorEvent> staged_step_sensor_events;
    if (!impl_->parse_same_topology_state(version, topo_ptr, topo_len, staged_meta,
                                          staged_active_contacts, staged_pending_seps,
                                          staged_contact_ring,
                                          staged_joint_motors, staged_active_sensors,
                                          staged_pending_sensor_exits,
                                          staged_step_sensor_events)) {
        return false;
    }

    {
        std::vector<ExpectedJointState> legacy_expected_joints;
        legacy_expected_joints.reserve(impl_->active_joint_order.size());
        for (core::u32 jslot : impl_->active_joint_order) {
            const TrackedJoint& tj = impl_->joints[jslot];
            ExpectedJointState ej{tj.desc.kind, tj.desc.motor.mode,
                                  tj.desc.motor.target_velocity, tj.desc.motor.target_position};
            for (const auto& sm : staged_joint_motors) {
                if (sm.slot_idx == jslot) {
                    ej.motor_mode      = sm.mode;
                    ej.target_velocity = sm.target_velocity;
                    ej.target_position = sm.target_position;
                    break;
                }
            }
            legacy_expected_joints.push_back(ej);
        }
        if (preflight_jolt_state_stream(impl_->system, impl_->cfg, legacy_expected_joints,
                                        jolt_ptr, jolt_len) != JoltPreflightResult::Ok) {
            return false;
        }
    }

    // Pre-validate character framing and nav bytes before taking backup or mutating state
    struct StagedChar {
        core::u32       slot_idx = 0u;
        core::Vec3      desired_vel{};
        const core::u8* cv_ptr = nullptr;
        core::u32       cv_len = 0;
    };
    std::vector<StagedChar> staged_chars(char_cnt);
    if (char_cnt > 0u) {
        std::vector<core::u8> seen_char_slots(impl_->chars.size(), 0u);
        core::usize char_offset = 0u;
        for (core::u32 i = 0; i < char_cnt; ++i) {
            core::LeReader cr(char_ptr + char_offset, char_len - char_offset);
            core::u32 idx = 0, gen = 0, cv_len = 0;
            core::Vec3 dv{};
            if (!cr.read_u32(idx) || !cr.read_u32(gen) ||
                !cr.read_f32(dv.x) || !cr.read_f32(dv.y) || !cr.read_f32(dv.z) ||
                !cr.read_u32(cv_len)) {
                return false;
            }
            if (idx >= impl_->chars.size() || !impl_->chars[idx].alive ||
                seen_char_slots[idx] != 0u ||
                gen != impl_->chars[idx].generation || !finite_vec3(dv)) {
                return false;
            }
            seen_char_slots[idx] = 1u;
            if (cv_len > cr.remaining()) return false;
            const core::usize cv_start = char_offset + cr.pos();
            staged_chars[i] = StagedChar{idx, dv, char_ptr + cv_start, cv_len};
            char_offset = cv_start + cv_len;
        }
        if (char_offset != char_len) return false;
    } else if (char_len != 0u) {
        return false;
    }
    if (nav_included != 0u && !nav->validate_snapshot_bytes(nav_ptr, nav_len)) {
        return false;
    }

    // Retain a usable full backup (Jolt + chars + nav + tick) until all components commit
    const core::u64 backup_tick = impl_->tick;
    const core::u64 b_topo      = impl_->compute_topology_hash_uncached();
    std::vector<core::u8> backup_jolt;
    backup_jolt.reserve(65536u);
    {
        FlatStateRecorder bk_jolt_rec(backup_jolt);
        impl_->system.SaveState(bk_jolt_rec, JPH::EStateRecorderState::All, nullptr);
        if (bk_jolt_rec.IsFailed()) return false;
        const core::u64 b_xxh3 = core::xxh3_64(backup_jolt.data(), backup_jolt.size(), backup_tick ^ b_topo);
        const core::u64 b_fnv  = core::fnv1a64(backup_jolt.data(), backup_jolt.size());
        volatile core::u64 sink = b_xxh3 ^ b_fnv;
        (void)sink;
    }
    struct CharBackup {
        core::u32             slot_idx = 0u;
        core::Vec3            desired_vel{};
        std::vector<core::u8> cv_state;
    };
    std::vector<CharBackup> backup_chars(char_cnt);
    for (core::u32 i = 0; i < char_cnt; ++i) {
        const core::u32 sidx = staged_chars[i].slot_idx;
        backup_chars[i].slot_idx    = sidx;
        backup_chars[i].desired_vel = impl_->chars[sidx].desired_vel;
        backup_chars[i].cv_state.reserve(256u);
        FlatStateRecorder bk_cv(backup_chars[i].cv_state);
        impl_->chars[sidx].cv->SaveState(bk_cv);
        if (bk_cv.IsFailed()) return false;
    }
    NavSnapshot backup_nav{};
    if (nav_included != 0u) {
        if (!nav->save_snapshot(backup_nav)) return false;
    }

    auto rollback_all = [&]() noexcept {
        FlatStateRecorder rb_jolt(backup_jolt.data(), backup_jolt.size());
        (void)impl_->system.RestoreState(rb_jolt, nullptr);
        for (core::u32 i = 0; i < char_cnt; ++i) {
            const core::u32 sidx = backup_chars[i].slot_idx;
            FlatStateRecorder rb_cv(backup_chars[i].cv_state.data(), backup_chars[i].cv_state.size());
            impl_->chars[sidx].cv->RestoreState(rb_cv);
            impl_->chars[sidx].desired_vel = backup_chars[i].desired_vel;
        }
        if (nav_included != 0u) {
            (void)nav->restore_snapshot(backup_nav);
        }
        impl_->tick = backup_tick;
    };

    FlatStateRecorder jolt_rec(jolt_ptr, jolt_len);
    if (!impl_->system.RestoreState(jolt_rec, nullptr) || jolt_rec.IsFailed() || jolt_rec.bytes_read() != jolt_len) {
        rollback_all();
        return false;
    }

    for (core::u32 i = 0; i < char_cnt; ++i) {
        const core::u32 sidx = staged_chars[i].slot_idx;
        FlatStateRecorder cv_rec(staged_chars[i].cv_ptr, staged_chars[i].cv_len);
        impl_->chars[sidx].cv->RestoreState(cv_rec);
        if (cv_rec.IsFailed() || cv_rec.bytes_read() != staged_chars[i].cv_len) {
            rollback_all();
            return false;
        }
        impl_->chars[sidx].desired_vel = staged_chars[i].desired_vel;
    }

    if (nav_included != 0u) {
        NavSnapshot nav_snap{};
        nav_snap.bytes.assign(nav_ptr, nav_ptr + nav_len);
        if (!nav->restore_snapshot(nav_snap)) {
            rollback_all();
            return false;
        }
    }

    impl_->apply_staged_body_metadata(staged_meta);
    impl_->apply_staged_joint_motors(staged_joint_motors);
    impl_->tick                       = snap_tick;
    impl_->active_contacts            = std::move(staged_active_contacts);
    impl_->pending_remove_separations = std::move(staged_pending_seps);
    impl_->apply_staged_contact_ring(staged_contact_ring);
    impl_->active_sensors             = std::move(staged_active_sensors);
    impl_->pending_sensor_exits       = std::move(staged_pending_sensor_exits);
    impl_->step_sensor_events         = std::move(staged_step_sensor_events);
    impl_->last_step_errors           = StepErrorBits::kNone;
    return true;
}

core::u64 PhysicsWorld::compute_layer_a_hash() const noexcept {
    const auto& bi = impl_->system.GetBodyInterface();
    std::vector<core::u8> buf;
    buf.reserve(impl_->bodies.size() * 64 + impl_->chars.size() * 48 + 32);
    core::LeWriter w(buf);

    w.write_u64(impl_->tick);
    w.write_u32(impl_->count_layer_a_tracked_bodies());
    w.write_u32(impl_->count_alive_chars());

    for (const auto& tb : impl_->bodies) {
        if (!tb.alive || !ObjectLayers::is_layer_a(tb.layer)) continue;
        w.write_u32(tb.jolt_id.GetIndexAndSequenceNumber());
        w.write_u32(tb.generation);
        w.write_u16(tb.layer);
        w.write_u8(tb.is_kinematic);
        w.write_u8(tb.is_static);
        if (tb.is_static != 0) continue;

        JPH::RVec3 pos;
        JPH::Quat  rot;
        bi.GetPositionAndRotation(tb.jolt_id, pos, rot);
        JPH::Vec3 lv, av;
        bi.GetLinearAndAngularVelocity(tb.jolt_id, lv, av);
        w.write_f32(static_cast<core::f32>(pos.GetX()));
        w.write_f32(static_cast<core::f32>(pos.GetY()));
        w.write_f32(static_cast<core::f32>(pos.GetZ()));
        w.write_f32(rot.GetX());
        w.write_f32(rot.GetY());
        w.write_f32(rot.GetZ());
        w.write_f32(rot.GetW());
        w.write_f32(lv.GetX());
        w.write_f32(lv.GetY());
        w.write_f32(lv.GetZ());
        w.write_f32(av.GetX());
        w.write_f32(av.GetY());
        w.write_f32(av.GetZ());
    }

    // Include CharacterVirtual handle/gen, position, velocity, AND desired_vel (P0-03 & P0-05!)
    for (core::u32 i = 0; i < impl_->chars.size(); ++i) {
        const auto& tc = impl_->chars[i];
        if (!tc.alive || !tc.cv) continue;
        const JPH::RVec3 p = tc.cv->GetPosition();
        const JPH::Vec3  v = tc.cv->GetLinearVelocity();
        w.write_u32(i);
        w.write_u32(tc.generation);
        w.write_f32(static_cast<core::f32>(p.GetX()));
        w.write_f32(static_cast<core::f32>(p.GetY()));
        w.write_f32(static_cast<core::f32>(p.GetZ()));
        w.write_f32(v.GetX());
        w.write_f32(v.GetY());
        w.write_f32(v.GetZ());
        w.write_f32(tc.desired_vel.x);
        w.write_f32(tc.desired_vel.y);
        w.write_f32(tc.desired_vel.z);
    }

    // Pure v4 worlds emit 0-bit identical hashes; worlds with v5 primitives or sensor queues append v5 state.
    if (impl_->has_v5_state()) {
        w.write_u32(kPhysV5ExtMagic);
        for (core::u32 i = 0u; i < impl_->bodies.size(); ++i) {
            const auto& tb = impl_->bodies[i];
            if (tb.alive && ObjectLayers::is_layer_a(tb.layer) && tb.is_sensor != 0u) {
                w.write_u32(i);
                w.write_u8(tb.is_sensor);
            }
        }
        w.write_u64(impl_->next_joint_seq);
        w.write_u32(static_cast<core::u32>(impl_->active_joint_order.size()));
        for (core::u32 jslot : impl_->active_joint_order) {
            const TrackedJoint& tj = impl_->joints[jslot];
            if (!tj.alive || !tj.constraint) continue;
            w.write_u32(jslot);
            w.write_u32(tj.generation);
            w.write_u64(tj.creation_seq);
            w.write_u8(static_cast<core::u8>(tj.desc.kind));
            w.write_f32(tj.body_a_join_pos.x); w.write_f32(tj.body_a_join_pos.y); w.write_f32(tj.body_a_join_pos.z);
            w.write_f32(tj.body_a_join_rot.x); w.write_f32(tj.body_a_join_rot.y);
            w.write_f32(tj.body_a_join_rot.z); w.write_f32(tj.body_a_join_rot.w);
            w.write_f32(tj.body_b_join_pos.x); w.write_f32(tj.body_b_join_pos.y); w.write_f32(tj.body_b_join_pos.z);
            w.write_f32(tj.body_b_join_rot.x); w.write_f32(tj.body_b_join_rot.y);
            w.write_f32(tj.body_b_join_rot.z); w.write_f32(tj.body_b_join_rot.w);
            w.write_u8(static_cast<core::u8>(tj.desc.motor.mode));
            w.write_f32(core::canonical_zero(tj.desc.motor.target_velocity));
            w.write_f32(core::canonical_zero(tj.desc.motor.target_position));
            if (tj.desc.kind == JointKind::Hinge) {
                const auto* hc = static_cast<const JPH::HingeConstraint*>(tj.constraint.GetPtr());
                w.write_f32(core::canonical_zero(hc->GetCurrentAngle()));
            } else if (tj.desc.kind == JointKind::Slider) {
                const auto* sc = static_cast<const JPH::SliderConstraint*>(tj.constraint.GetPtr());
                w.write_f32(core::canonical_zero(sc->GetCurrentPosition()));
            } else if (tj.desc.kind == JointKind::Distance) {
                const auto* dc = static_cast<const JPH::DistanceConstraint*>(tj.constraint.GetPtr());
                const JPH::Ref<JPH::ConstraintSettings> cs = dc->GetConstraintSettings();
                const auto* dcs = static_cast<const JPH::DistanceConstraintSettings*>(cs.GetPtr());
                const JPH::RVec3 w1 = dc->GetBody1()->GetCenterOfMassTransform() * dcs->mPoint1;
                const JPH::RVec3 w2 = dc->GetBody2()->GetCenterOfMassTransform() * dcs->mPoint2;
                const core::Vec3 diff{
                    static_cast<core::f32>(w2.GetX() - w1.GetX()),
                    static_cast<core::f32>(w2.GetY() - w1.GetY()),
                    static_cast<core::f32>(w2.GetZ() - w1.GetZ())
                };
                w.write_f32(core::canonical_zero(core::det_sqrt(core::length_sq(diff))));
            }
        }
        w.write_u32(static_cast<core::u32>(impl_->active_sensors.size()));
        for (const auto& kv : impl_->active_sensors) {
            Impl::write_sensor_event(w, kv.second);
        }
        std::vector<SensorEvent> sorted_exits = impl_->pending_sensor_exits;
        std::sort(sorted_exits.begin(), sorted_exits.end(), Impl::sensor_event_less);
        w.write_u32(static_cast<core::u32>(sorted_exits.size()));
        for (const auto& ev : sorted_exits) {
            Impl::write_sensor_event(w, ev);
        }
        std::vector<SensorEvent> sorted_step_events = impl_->step_sensor_events;
        std::sort(sorted_step_events.begin(), sorted_step_events.end(), Impl::sensor_event_less);
        w.write_u32(static_cast<core::u32>(sorted_step_events.size()));
        for (const auto& ev : sorted_step_events) {
            Impl::write_sensor_event(w, ev);
        }
    }

    return core::xxh3_64(buf.data(), buf.size(), 0x4A4F4C54353730ULL);
}

core::u64 PhysicsWorld::tick() const noexcept { return impl_->tick; }

core::usize PhysicsWorld::layer_a_body_count() const noexcept {
    core::usize cnt = 0;
    for (const auto& tb : impl_->bodies) {
        if (tb.alive && ObjectLayers::is_layer_a(tb.layer) && tb.is_static == 0) ++cnt;
    }
    return cnt;
}

core::usize PhysicsWorld::character_count() const noexcept {
    return impl_->count_alive_chars();
}

} // namespace ae::physics
