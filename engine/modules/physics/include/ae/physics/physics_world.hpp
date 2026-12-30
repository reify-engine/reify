#pragma once
// Opaque-handle thin C++23 wrapper over Jolt Physics v5.7.0 (MIT license).
// ZERO Jolt headers are exposed to game translation units (strict binary & compile isolation).
// P0-05: Schema v2 FlatStateRecorder with topology/generation check, desired_vel, optional dtCrowd nav,
// exact byte-consumption verification, and atomic rollback preservation on failure.

#include "ae/core/det_math.hpp"
#include "ae/core/types.hpp"
#include "ae/physics/nav_world.hpp"
#include "ae/physics/state_recorder.hpp"
#include <memory>
#include <span>
#include <vector>

namespace ae::physics {

namespace ObjectLayers {
inline constexpr core::u16 kStaticWorld       = 0; // Layer A static geometry
inline constexpr core::u16 kGameplayCharacter = 1; // Layer A CharacterVirtual
inline constexpr core::u16 kGameplayDynamic   = 2; // Layer A deterministic rigid bodies
inline constexpr core::u16 kGameplayKinematic = 3; // Layer A kinematic (impulse-immune) bodies
inline constexpr core::u16 kVisualOnly        = 4; // Layer B visual-only bodies (excluded from Layer A)
inline constexpr core::u16 kGameplaySensor    = 5; // Layer A sensor/trigger volumes (zero physical impulse)
inline constexpr core::u16 kNumLayers         = 6;

[[nodiscard]] inline constexpr bool is_layer_a(core::u16 layer) noexcept {
    return layer <= kGameplayKinematic || layer == kGameplaySensor;
}
} // namespace ObjectLayers

inline constexpr core::u32 kLayerBHandleFlag = 0x80000000u;

struct BodyHandle {
    core::u32 index      = 0xFFFFFFFFu;
    core::u32 generation = 0u;
    [[nodiscard]] constexpr bool valid() const noexcept { return index != 0xFFFFFFFFu; }
    [[nodiscard]] constexpr bool is_visual_layer_b() const noexcept {
        return valid() && ((index & kLayerBHandleFlag) != 0u);
    }
};
AE_ASSERT_DETERMINISTIC_POD(BodyHandle);
static_assert(sizeof(BodyHandle) == 8, "BodyHandle must have zero implicit padding");

struct CharHandle {
    core::u32 index      = 0xFFFFFFFFu;
    core::u32 generation = 0u;
    [[nodiscard]] constexpr bool valid() const noexcept { return index != 0xFFFFFFFFu; }
};
AE_ASSERT_DETERMINISTIC_POD(CharHandle);
static_assert(sizeof(CharHandle) == 8, "CharHandle must have zero implicit padding");

struct JointHandle {
    core::u32 index      = 0xFFFFFFFFu;
    core::u32 generation = 0u;
    [[nodiscard]] constexpr bool valid() const noexcept { return index != 0xFFFFFFFFu; }
};
AE_ASSERT_DETERMINISTIC_POD(JointHandle);
static_assert(sizeof(JointHandle) == 8, "JointHandle must have zero implicit padding");

enum class SensorEventKind : core::u8 {
    Enter = 0u,
    Stay  = 1u,
    Exit  = 2u,
};

struct SensorEvent {
    BodyHandle      sensor{};
    BodyHandle      other{};
    core::u32       sensor_entity = 0u;
    core::u32       other_entity  = 0u;
    core::u64       sub_shape_key = 0u;
    SensorEventKind kind          = SensorEventKind::Enter;
    core::u8        _pad0[7]{};
};
AE_ASSERT_DETERMINISTIC_POD(SensorEvent);
static_assert(sizeof(SensorEvent) == 40, "SensorEvent must have zero implicit padding");

struct BodyTransform {
    core::Vec3 pos{};
    core::Quat rot{};
    core::Vec3 lin_vel{};
    core::Vec3 ang_vel{};
};
AE_ASSERT_DETERMINISTIC_POD(BodyTransform);
static_assert(sizeof(BodyTransform) == 52, "BodyTransform must have zero implicit padding");

struct SweepHit {
    BodyHandle body{};
    core::f32  fraction     = 1.0f;
    core::Vec3 point{};
    core::Vec3 normal{};
    core::u16  object_layer = 0;
    core::u16  _pad0        = 0;
};
AE_ASSERT_DETERMINISTIC_POD(SweepHit);
static_assert(sizeof(SweepHit) == 40, "SweepHit must have zero implicit padding");

struct StaticTransform {
    core::Vec3 pos{0.0f, 0.0f, 0.0f};
    core::Quat rot{0.0f, 0.0f, 0.0f, 1.0f};
    core::Vec3 scale{1.0f, 1.0f, 1.0f};
};
AE_ASSERT_DETERMINISTIC_POD(StaticTransform);
static_assert(sizeof(StaticTransform) == 40, "StaticTransform must have zero implicit padding");

struct SurfaceHit {
    BodyHandle body{};
    core::u64  user_id        = 0;
    core::Vec3 point{};
    core::Vec3 normal{};
    core::f32  hit_y          = 0.0f;
    core::f32  distance       = 0.0f;
    core::u32  triangle_index = 0xFFFFFFFFu;
    core::u16  object_layer   = 0;
    core::u16  _pad0          = 0;
};
AE_ASSERT_DETERMINISTIC_POD(SurfaceHit);
static_assert(sizeof(SurfaceHit) == 56, "SurfaceHit must have zero implicit padding");

inline constexpr core::usize kMaxContacts = 256u;

enum class ContactKind : core::u8 {
    Impact       = 0u,
    PersistSlide = 1u,
    PersistRoll  = 2u,
    Separate     = 3u,
};

struct PhysicsContactEvent {
    core::u64 sub_shape_key     = 0u;
    core::u32 body_a            = 0u;
    core::u32 body_b            = 0u;
    core::u32 entity_a          = 0u;
    core::u32 entity_b          = 0u;
    core::u16 material_a        = 0u;
    core::u16 material_b        = 0u;
    core::u8  kind              = 0u;
    core::u8  _pad0             = 0u;
    core::u16 _pad1             = 0u;
    core::f32 world_pos[3]      = {0.0f, 0.0f, 0.0f};
    core::f32 world_normal[3]   = {0.0f, 1.0f, 0.0f};
    core::f32 normal_impulse    = 0.0f;
    core::f32 normal_rel_speed  = 0.0f;
    core::f32 tangent_rel_speed = 0.0f;
    core::f32 effective_mass    = 0.0f;
    core::f32 effective_radius  = 0.0f;
    core::u32 _pad2             = 0u;
};
AE_ASSERT_DETERMINISTIC_POD(PhysicsContactEvent);
static_assert(sizeof(PhysicsContactEvent) == 80, "PhysicsContactEvent must have zero implicit padding");

struct PhysicsWorldConfig {
    core::usize temp_allocator_bytes    = 32u * 1024u * 1024u;
    core::u32   num_threads             = 1;
    core::u32   max_bodies              = 4096;
    core::u32   max_body_pairs          = 16384;
    core::u32   max_contact_constraints = 16384;
    core::Vec3  gravity                 = {0.0f, -9.81f, 0.0f};
    core::u32   _pad0                   = 0;
};
AE_ASSERT_DETERMINISTIC_POD(PhysicsWorldConfig);
static_assert(sizeof(PhysicsWorldConfig) == 40, "PhysicsWorldConfig must have zero implicit padding");

struct BodyMaterialOptions {
    core::f32 friction        = 0.6f;
    core::f32 restitution     = 0.15f;
    core::f32 linear_damping  = 0.12f;
    core::f32 angular_damping = 0.20f;

    [[nodiscard]] static constexpr BodyMaterialOptions static_box_default() noexcept {
        return {0.7f, 0.05f, 0.0f, 0.0f};
    }
    [[nodiscard]] static constexpr BodyMaterialOptions heightfield_default() noexcept {
        return {0.75f, 0.05f, 0.0f, 0.0f};
    }
    [[nodiscard]] static constexpr BodyMaterialOptions dynamic_box_default() noexcept {
        return {0.6f, 0.15f, 0.12f, 0.20f};
    }
    [[nodiscard]] static constexpr BodyMaterialOptions dynamic_sphere_default() noexcept {
        return {0.2f, 0.25f, 0.08f, 0.12f};
    }
    [[nodiscard]] static constexpr BodyMaterialOptions kinematic_box_default() noexcept {
        return {0.8f, 0.0f, 0.0f, 0.0f};
    }
    [[nodiscard]] static constexpr BodyMaterialOptions unified_default() noexcept {
        return {0.6f, 0.15f, 0.10f, 0.15f};
    }
};
AE_ASSERT_DETERMINISTIC_POD(BodyMaterialOptions);
static_assert(sizeof(BodyMaterialOptions) == 16, "BodyMaterialOptions must have zero implicit padding");

enum class BodyShapeKind : core::u8 {
    Box        = 1u,
    Sphere     = 2u,
    Capsule    = 3u,
    ConvexHull = 4u,
};

enum class BodyMotionType : core::u8 {
    Static    = 0u,
    Kinematic = 1u,
    Dynamic   = 2u,
};

struct BodyDesc {
    core::Vec3          position{0.0f, 0.0f, 0.0f};
    core::Quat          rotation{0.0f, 0.0f, 0.0f, 1.0f};
    core::Vec3          linear_velocity{0.0f, 0.0f, 0.0f};
    core::Vec3          angular_velocity{0.0f, 0.0f, 0.0f};
    core::Vec3          half_extents{0.5f, 0.5f, 0.5f};
    core::f32           radius           = 0.5f;
    core::f32           half_height      = 0.5f;
    core::f32           mass             = 1.0f;
    core::f32           convex_radius    = 0.02f;
    BodyMaterialOptions material         = BodyMaterialOptions::unified_default();
    core::u64           user_id          = 0u;
    core::u32           entity_id        = 0u;
    core::u16           material_id      = 0u;
    BodyShapeKind       shape_kind       = BodyShapeKind::Box;
    BodyMotionType      motion_type      = BodyMotionType::Dynamic;
    core::u8            is_sensor        = 0u;
    core::u8            visual_layer_b   = 0u;
    core::u8            _pad0[6]{};
    const core::Vec3*   hull_points      = nullptr;
    core::usize         hull_point_count = 0u;
};

enum class JointKind : core::u8 {
    Fixed    = 1u,
    Hinge    = 2u,
    Slider   = 3u,
    Distance = 4u,
};

enum class JointSpace : core::u8 {
    WorldSpace     = 0u,
    LocalToBodyCOM = 1u,
};

enum class JointMotorMode : core::u8 {
    Off      = 0u,
    Velocity = 1u,
    Position = 2u,
};

enum class JointSpringMode : core::u8 {
    FrequencyAndDamping = 0u,
    StiffnessAndDamping = 1u,
};

struct JointSpringSettings {
    JointSpringMode mode                   = JointSpringMode::FrequencyAndDamping;
    core::u8        _pad0[3]{};
    core::f32       frequency_or_stiffness = 0.0f;
    core::f32       damping                = 0.0f;
};
AE_ASSERT_DETERMINISTIC_POD(JointSpringSettings);
static_assert(sizeof(JointSpringSettings) == 12, "JointSpringSettings must have zero implicit padding");

struct JointMotorSettings {
    JointSpringSettings spring{JointSpringMode::FrequencyAndDamping, {}, 2.0f, 1.0f};
    core::f32           min_force_limit  = -1e30f;
    core::f32           max_force_limit  =  1e30f;
    core::f32           min_torque_limit = -1e30f;
    core::f32           max_torque_limit =  1e30f;
    JointMotorMode      mode             = JointMotorMode::Off;
    core::u8            _pad0[3]{};
    core::f32           target_velocity  = 0.0f;
    core::f32           target_position  = 0.0f;
};
AE_ASSERT_DETERMINISTIC_POD(JointMotorSettings);
static_assert(sizeof(JointMotorSettings) == 40, "JointMotorSettings must have zero implicit padding");

struct JointDesc {
    JointKind           kind              = JointKind::Fixed;
    JointSpace          space             = JointSpace::WorldSpace;
    core::u8            auto_detect_point = 0u;
    core::u8            has_limits        = 0u;
    BodyHandle          body_a{};
    BodyHandle          body_b{};
    core::Vec3          anchor_a{0.0f, 0.0f, 0.0f};
    core::Vec3          anchor_b{0.0f, 0.0f, 0.0f};
    core::Vec3          axis_a{0.0f, 1.0f, 0.0f};
    core::Vec3          normal_a{1.0f, 0.0f, 0.0f};
    core::Vec3          axis_b{0.0f, 1.0f, 0.0f};
    core::Vec3          normal_b{1.0f, 0.0f, 0.0f};
    core::f32           limits_min        = 0.0f;
    core::f32           limits_max        = 0.0f;
    core::f32           max_friction      = 0.0f;
    JointSpringSettings limits_spring{};
    JointMotorSettings  motor{};

    [[nodiscard]] static constexpr JointDesc make_fixed(
        BodyHandle a, BodyHandle b,
        core::Vec3 anchor_world = {0.0f, 0.0f, 0.0f},
        bool auto_detect = true) noexcept {
        JointDesc d{};
        d.kind              = JointKind::Fixed;
        d.space             = JointSpace::WorldSpace;
        d.auto_detect_point = auto_detect ? 1u : 0u;
        d.body_a            = a;
        d.body_b            = b;
        d.anchor_a          = anchor_world;
        d.anchor_b          = anchor_world;
        d.axis_a            = {1.0f, 0.0f, 0.0f};
        d.normal_a          = {0.0f, 1.0f, 0.0f};
        d.axis_b            = {1.0f, 0.0f, 0.0f};
        d.normal_b          = {0.0f, 1.0f, 0.0f};
        return d;
    }

    [[nodiscard]] static constexpr JointDesc make_hinge(
        BodyHandle a, BodyHandle b,
        core::Vec3 anchor_world,
        core::Vec3 hinge_axis,
        core::Vec3 normal_axis,
        core::f32 limits_min = -3.14159265f,
        core::f32 limits_max =  3.14159265f,
        bool enable_limits = false) noexcept {
        JointDesc d{};
        d.kind       = JointKind::Hinge;
        d.space      = JointSpace::WorldSpace;
        d.has_limits = enable_limits ? 1u : 0u;
        d.body_a     = a;
        d.body_b     = b;
        d.anchor_a   = anchor_world;
        d.anchor_b   = anchor_world;
        d.axis_a     = hinge_axis;
        d.normal_a   = normal_axis;
        d.axis_b     = hinge_axis;
        d.normal_b   = normal_axis;
        d.limits_min = limits_min;
        d.limits_max = limits_max;
        return d;
    }

    [[nodiscard]] static constexpr JointDesc make_slider(
        BodyHandle a, BodyHandle b,
        core::Vec3 anchor_world,
        core::Vec3 slider_axis,
        core::Vec3 normal_axis,
        core::f32 limits_min = -1e30f,
        core::f32 limits_max =  1e30f,
        bool enable_limits = false) noexcept {
        JointDesc d{};
        d.kind       = JointKind::Slider;
        d.space      = JointSpace::WorldSpace;
        d.has_limits = enable_limits ? 1u : 0u;
        d.body_a     = a;
        d.body_b     = b;
        d.anchor_a   = anchor_world;
        d.anchor_b   = anchor_world;
        d.axis_a     = slider_axis;
        d.normal_a   = normal_axis;
        d.axis_b     = slider_axis;
        d.normal_b   = normal_axis;
        d.limits_min = limits_min;
        d.limits_max = limits_max;
        return d;
    }

    [[nodiscard]] static constexpr JointDesc make_distance(
        BodyHandle a, BodyHandle b,
        core::Vec3 anchor_a_world,
        core::Vec3 anchor_b_world,
        core::f32 min_dist = -1.0f,
        core::f32 max_dist = -1.0f) noexcept {
        JointDesc d{};
        d.kind       = JointKind::Distance;
        d.space      = JointSpace::WorldSpace;
        d.has_limits = (min_dist >= 0.0f || max_dist >= 0.0f) ? 1u : 0u;
        d.body_a     = a;
        d.body_b     = b;
        d.anchor_a   = anchor_a_world;
        d.anchor_b   = anchor_b_world;
        d.limits_min = min_dist;
        d.limits_max = max_dist;
        return d;
    }
};
AE_ASSERT_DETERMINISTIC_POD(JointDesc);
static_assert(sizeof(JointDesc) == 156, "JointDesc must have zero implicit padding");

namespace StepErrorBits {
inline constexpr core::u32 kNone                   = 0u;
inline constexpr core::u32 kManifoldCacheFull      = 1u << 0u;
inline constexpr core::u32 kBodyPairCacheFull      = 1u << 1u;
inline constexpr core::u32 kContactConstraintsFull = 1u << 2u;
inline constexpr core::u32 kInvalidDt              = 1u << 3u;
inline constexpr core::u32 kNotInitialized         = 1u << 4u;
} // namespace StepErrorBits

void init_physics_runtime() noexcept;
void shutdown_physics_runtime() noexcept;

class PhysicsWorld {
public:
    PhysicsWorld();
    ~PhysicsWorld();

    PhysicsWorld(const PhysicsWorld&) = delete;
    PhysicsWorld& operator=(const PhysicsWorld&) = delete;
    PhysicsWorld(PhysicsWorld&&) noexcept;
    PhysicsWorld& operator=(PhysicsWorld&&) noexcept;

    [[nodiscard]] bool init(const PhysicsWorldConfig& cfg = PhysicsWorldConfig{}) noexcept;

    BodyHandle add_static_box(core::Vec3 center, core::Vec3 half_extents) noexcept;
    BodyHandle add_static_box(core::Vec3 center, core::Vec3 half_extents,
                              const BodyMaterialOptions& material) noexcept;
    BodyHandle add_static_triangle_mesh(const core::Vec3* verts, core::usize vert_count,
                                        const core::u32* indices, core::usize index_count,
                                        const StaticTransform& transform = StaticTransform{},
                                        core::u64 user_id = 0) noexcept;
    BodyHandle add_static_convex_hull(const core::Vec3* points, core::usize point_count,
                                      const StaticTransform& transform = StaticTransform{},
                                      core::u64 user_id = 0) noexcept;
    BodyHandle add_static_heightfield(const core::f32* samples, core::u32 grid_w, core::u32 grid_h,
                                      core::Vec3 scale, core::Vec3 offset = {},
                                      core::u64 user_id = 0) noexcept;

    // Convenience camelCase overloads matching R1C SDK contract
    BodyHandle addStaticTriangleMesh(std::span<const core::Vec3> verts,
                                     std::span<const core::u32> indices,
                                     const StaticTransform& transform = StaticTransform{},
                                     core::u64 user_id = 0) noexcept {
        return add_static_triangle_mesh(verts.data(), verts.size(), indices.data(), indices.size(), transform, user_id);
    }
    BodyHandle addStaticConvexHull(std::span<const core::Vec3> points,
                                   const StaticTransform& transform = StaticTransform{},
                                   core::u64 user_id = 0) noexcept {
        return add_static_convex_hull(points.data(), points.size(), transform, user_id);
    }
    BodyHandle addStaticHeightfield(std::span<const core::f32> samples,
                                    core::u32 grid_w, core::u32 grid_h,
                                    core::Vec3 scale, core::Vec3 offset = {},
                                    core::u64 user_id = 0) noexcept {
        if (samples.size() < static_cast<core::usize>(grid_w) * static_cast<core::usize>(grid_h)) {
            return {};
        }
        return add_static_heightfield(samples.data(), grid_w, grid_h, scale, offset, user_id);
    }

    [[nodiscard]] bool try_build_perimeter_walls(core::f32 half_extent, core::f32 wall_height = 6.0f) noexcept;
    void               build_perimeter_walls(core::f32 half_extent, core::f32 wall_height = 6.0f) noexcept;

    BodyHandle add_dynamic_box(core::Vec3 pos, core::Vec3 half_extents, core::f32 mass,
                               bool visual_layer_b = false) noexcept;
    BodyHandle add_dynamic_box(core::Vec3 pos, core::Vec3 half_extents, core::f32 mass,
                               bool visual_layer_b, const BodyMaterialOptions& material) noexcept;
    BodyHandle add_dynamic_sphere(core::Vec3 pos, core::f32 radius, core::f32 mass,
                                  bool visual_layer_b = false) noexcept;
    BodyHandle add_dynamic_sphere(core::Vec3 pos, core::f32 radius, core::f32 mass,
                                  bool visual_layer_b, const BodyMaterialOptions& material) noexcept;
    BodyHandle add_kinematic_box(core::Vec3 pos, core::Vec3 half_extents) noexcept;
    BodyHandle add_kinematic_box(core::Vec3 pos, core::Vec3 half_extents,
                                 const BodyMaterialOptions& material) noexcept;

    // Unified Layer-A/B body creation supporting sensors, initial linear/angular velocity,
    // dynamic/kinematic/static Box, Sphere, Capsule, and canonically sorted ConvexHull.
    BodyHandle add_body(const BodyDesc& desc) noexcept;

    BodyHandle add_dynamic_capsule(core::Vec3 pos, core::f32 radius, core::f32 half_height, core::f32 mass,
                                   bool visual_layer_b = false) noexcept;
    BodyHandle add_dynamic_capsule(core::Vec3 pos, core::f32 radius, core::f32 half_height, core::f32 mass,
                                   bool visual_layer_b, const BodyMaterialOptions& material,
                                   core::Vec3 linear_velocity = {}, core::Vec3 angular_velocity = {}) noexcept;
    BodyHandle add_dynamic_convex_hull(core::Vec3 pos, const core::Vec3* points, core::usize point_count,
                                       core::f32 mass,
                                       const BodyMaterialOptions& material = BodyMaterialOptions::dynamic_box_default(),
                                       core::Vec3 linear_velocity = {}, core::Vec3 angular_velocity = {},
                                       core::Quat rot = {0.0f, 0.0f, 0.0f, 1.0f},
                                       core::u64 user_id = 0u) noexcept;
    BodyHandle addDynamicConvexHull(core::Vec3 pos, std::span<const core::Vec3> points, core::f32 mass,
                                    const BodyMaterialOptions& material = BodyMaterialOptions::dynamic_box_default(),
                                    core::Vec3 linear_velocity = {}, core::Vec3 angular_velocity = {},
                                    core::Quat rot = {0.0f, 0.0f, 0.0f, 1.0f},
                                    core::u64 user_id = 0u) noexcept {
        return add_dynamic_convex_hull(pos, points.data(), points.size(), mass, material,
                                       linear_velocity, angular_velocity, rot, user_id);
    }

    BodyHandle add_sensor_box(core::Vec3 center, core::Vec3 half_extents,
                              core::Quat rot = {0.0f, 0.0f, 0.0f, 1.0f},
                              core::u64 user_id = 0u) noexcept;
    BodyHandle add_sensor_sphere(core::Vec3 center, core::f32 radius,
                                 core::u64 user_id = 0u) noexcept;
    BodyHandle add_sensor_capsule(core::Vec3 center, core::f32 radius, core::f32 half_height,
                                  core::Quat rot = {0.0f, 0.0f, 0.0f, 1.0f},
                                  core::u64 user_id = 0u) noexcept;
    BodyHandle add_sensor_convex_hull(core::Vec3 center, const core::Vec3* points, core::usize point_count,
                                      core::Quat rot = {0.0f, 0.0f, 0.0f, 1.0f},
                                      core::u64 user_id = 0u) noexcept;

    // 4 fundamental deterministic Layer-A joints (Fixed, Hinge, Slider, Distance).
    // Joints are automatically detached inside remove_body() prior to destroying the Jolt body.
    JointHandle        add_joint(const JointDesc& desc) noexcept;
    bool               remove_joint(JointHandle jh) noexcept;
    [[nodiscard]] bool try_set_joint_motor(JointHandle jh, JointMotorMode mode,
                                           core::f32 target_velocity, core::f32 target_position) noexcept;
    [[nodiscard]] bool try_get_hinge_angle(JointHandle jh, core::f32& out_radians) const noexcept;
    [[nodiscard]] bool try_get_slider_position(JointHandle jh, core::f32& out_meters) const noexcept;
    [[nodiscard]] bool try_get_distance_length(JointHandle jh, core::f32& out_meters) const noexcept;
    [[nodiscard]] core::usize joint_count() const noexcept;

    // Creates a Layer A CharacterVirtual. Total character slots are capped at `2 * cfg.max_bodies`
    // (reusing freed slots from remove_character()) so every reachable world round-trips through
    // save_snapshot() / restore_snapshot(allow_topology_rebuild=true). Returns invalid CharHandle on cap/bad input.
    CharHandle add_character(core::Vec3 pos, core::f32 radius, core::f32 half_height,
                             core::f32 mass = 80.0f) noexcept;
    bool       remove_body(BodyHandle h) noexcept;
    bool       remove_character(CharHandle ch) noexcept;
    [[nodiscard]] bool try_set_character_velocity(CharHandle ch, core::Vec3 vel) noexcept;
    void               set_character_velocity(CharHandle ch, core::Vec3 vel) noexcept;
    [[nodiscard]] bool try_get_character_position(CharHandle ch, core::Vec3& out) const noexcept;
    [[nodiscard]] bool try_get_character_velocity(CharHandle ch, core::Vec3& out) const noexcept;
    [[nodiscard]] bool try_get_character_desired_velocity(CharHandle ch, core::Vec3& out) const noexcept;
    [[nodiscard]] core::Vec3 get_character_position(CharHandle ch) const noexcept;
    [[nodiscard]] core::Vec3 get_character_velocity(CharHandle ch) const noexcept;
    [[nodiscard]] core::Vec3 get_character_desired_velocity(CharHandle ch) const noexcept;

    // Applies impulse to Layer A gameplay dynamic bodies only; strictly NO-OP on static, kinematic, or visual-only bodies.
    bool               apply_impulse(BodyHandle h, core::Vec3 impulse) noexcept;
    [[nodiscard]] bool try_set_body_linear_velocity(BodyHandle h, core::Vec3 vel) noexcept;
    void               set_body_linear_velocity(BodyHandle h, core::Vec3 vel) noexcept;
    [[nodiscard]] bool try_set_angular_velocity(BodyHandle h, core::Vec3 ang_vel) noexcept;
    [[nodiscard]] bool set_angular_velocity(BodyHandle h, core::Vec3 ang_vel) noexcept;
    [[nodiscard]] bool try_get_angular_velocity(BodyHandle h, core::Vec3& out) const noexcept;
    [[nodiscard]] core::Vec3 get_angular_velocity(BodyHandle h) const noexcept;
    [[nodiscard]] bool try_is_body_sensor(BodyHandle h, bool& out) const noexcept;
    [[nodiscard]] bool is_body_sensor(BodyHandle h) const noexcept;
    [[nodiscard]] bool try_get_body_transform(BodyHandle h, BodyTransform& out) const noexcept;
    [[nodiscard]] bool try_get_body_layer(BodyHandle h, core::u16& out) const noexcept;
    [[nodiscard]] bool try_get_body_user_id(BodyHandle h, core::u64& out) const noexcept;
    [[nodiscard]] bool try_get_body_material(BodyHandle h, core::u16& out) const noexcept;
    [[nodiscard]] bool try_set_body_entity_material(BodyHandle h, core::u32 entity_id,
                                                    core::u16 material_id) noexcept;
    [[nodiscard]] BodyTransform get_body_transform(BodyHandle h) const noexcept;
    [[nodiscard]] core::u16     get_body_layer(BodyHandle h) const noexcept;
    [[nodiscard]] core::u64     get_body_user_id(BodyHandle h) const noexcept;
    [[nodiscard]] core::u16     get_body_material(BodyHandle h) const noexcept;
    void                        set_body_entity_material(BodyHandle h, core::u32 entity_id,
                                                         core::u16 material_id) noexcept;
    [[nodiscard]] core::u64     invalid_handle_op_count() const noexcept;

    // Deterministic sorted ContactEvent fixed ring (kMaxContacts = 256, 1T == MT identical order).
    core::usize poll_contact_events(PhysicsContactEvent* out_events, core::usize max_events) noexcept;
    [[nodiscard]] std::span<const PhysicsContactEvent> contact_events() const noexcept;
    [[nodiscard]] core::usize last_step_contact_total() const noexcept;
    [[nodiscard]] core::usize last_step_contact_discarded() const noexcept;
    [[nodiscard]] core::u64   compute_contact_events_hash() const noexcept;

    // Deterministic sorted SensorEvent stream (Enter / Stay / Exit sorted by sensor_handle, other_handle).
    core::usize poll_sensor_events(SensorEvent* out_events, core::usize max_events) noexcept;
    [[nodiscard]] std::span<const SensorEvent> sensor_events() const noexcept;
    [[nodiscard]] core::u64   compute_sensor_events_hash() const noexcept;

    // Zero-allocation multi-layer vertical support query at (x, z) from y_top down to y_bottom (sorted hit_y DESC).
    core::usize query_vertical_support_hits(core::f32 x, core::f32 z, core::f32 y_top, core::f32 y_bottom,
                                            SurfaceHit* out_hits, core::usize max_hits,
                                            bool static_only = true,
                                            bool* out_overflowed = nullptr) const noexcept;

    core::usize cast_capsule_sweep(core::Vec3 start, core::Vec3 delta, core::f32 radius,
                                   core::f32 half_height, SweepHit* out_hits,
                                   core::usize max_hits) const noexcept;

    // Multi-hit deterministic raycast (sorted by distance ASC, body index/gen ASC, triangle_index ASC).
    core::usize raycast_all(core::Vec3 origin, core::Vec3 dir, core::f32 max_dist,
                            SurfaceHit* out_hits, core::usize max_hits,
                            bool static_only = false) const noexcept;
    [[nodiscard]] std::vector<SurfaceHit> raycastAll(core::Vec3 origin, core::Vec3 dir, core::f32 max_dist,
                                                     bool static_only = false) const;

    // Multi-layer vertical surface query at (x, z) from y_top down to y_bottom.
    // Returns ALL intersecting walkable surfaces sorted deterministically by height descending (hit_y DESC).
    core::usize query_surface_multi(core::f32 x, core::f32 z, core::f32 y_top, core::f32 y_bottom,
                                    SurfaceHit* out_hits, core::usize max_hits,
                                    bool static_only = true) const noexcept;
    [[nodiscard]] std::vector<SurfaceHit> querySurfaceMulti(core::f32 x, core::f32 z,
                                                            core::f32 y_top, core::f32 y_bottom,
                                                            bool static_only = true) const;

    void               optimize_broad_phase() noexcept;
    [[nodiscard]] bool try_step(core::f32 dt, core::u32* out_error_bits = nullptr) noexcept;
    void               step(core::f32 dt) noexcept;
    [[nodiscard]] core::u32 last_step_error_bits() const noexcept;
    [[nodiscard]] bool      last_step_ok() const noexcept;

    // Bind an explicit navmesh XXH3-64 fingerprint for Fail-Closed snapshot verification when NavWorld* is omitted.
    void                    set_bound_navmesh_hash(core::u64 navmesh_hash_64) noexcept;
    [[nodiscard]] core::u64 bound_navmesh_hash() const noexcept;

    // Schema v4 unified Layer A snapshot (includes Layer A Jolt bodies, deterministic Jolt BodyID allocator state,
    // CharacterVirtual + desired_vel, optional dtCrowd NavWorld, navmesh_hash_64 binding, creation descriptors,
    // mutable per-body metadata, and canonical active Layer A contact pairs).
    // Layer B visual-only bodies live in an isolated domain (handle flag kLayerBHandleFlag) and never perturb
    // Layer A handles, capacity, BodyIDs, snapshots, or hashes; topology rebuilds reconstruct the exact Layer A
    // snapshot topology atomically (up to cfg.max_bodies Layer A bodies and 2 * cfg.max_bodies virtual-character
    // slots, clearing any non-snapshotted Layer B bodies) and optimize broad phase.
    // When allow_topology_rebuild == false, topology diffs are rejected atomically with 0-bit mutation.
    [[nodiscard]] bool save_snapshot(PhysicsSnapshot& out, const NavWorld* nav = nullptr) const noexcept;
    [[nodiscard]] bool restore_snapshot(const PhysicsSnapshot& in, NavWorld* nav = nullptr,
                                        bool allow_topology_rebuild = true) noexcept;
    // Legacy backup-then-restore path preserved solely for A/B rollback acceleration benchmarking.
    [[nodiscard]] bool restore_snapshot_legacy_backup(const PhysicsSnapshot& in, NavWorld* nav = nullptr) noexcept;

    // Computes bit-exact XXH3-64 over Layer A bodies (incl. BodyID/gen) + CharacterVirtuals (incl. desired_vel).
    [[nodiscard]] core::u64   compute_layer_a_hash() const noexcept;
    [[nodiscard]] core::u64   compute_topology_hash() const noexcept;
    [[nodiscard]] core::u64   tick() const noexcept;
    // Count of live non-static Layer A bodies (dynamic + kinematic gameplay bodies).
    [[nodiscard]] core::usize layer_a_body_count() const noexcept;
    [[nodiscard]] core::usize character_count() const noexcept;

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

} // namespace ae::physics
