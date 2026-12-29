#pragma once
// ae::scene::SkinnedActorInstance — Enforces watertight ae::geo / fastgltf GLB skinned mesh
// + ae::anim 32-bone DQS skinning + closed-loop 2-Bone Foot-Lock IK grounding.

#include "ae/anim/skeleton.hpp"
#include "ae/geo/rigging.hpp"
#include "ae/scene/ground_field.hpp"
#include "ae/scene/scene_abi.h"

#include <array>
#include <cstdint>
#include <string>
#include <vector>

namespace ae::scene {

struct ActorValidationPolicy {
    uint32_t min_triangles = 5000;
    uint32_t min_active_bones = 16;
    bool require_watertight = true;
    bool allow_fault_injection = false; // Only true for negative IK solver fault tests
};

struct ActorLocomotionCmd {
    float root_x = 0.0f;
    float root_z = 0.0f;
    float root_yaw_rad = 0.0f;
    float walk_phase = 0.0f;     // [0, 1) periodic gait cycle
    float speed_mps = 0.0f;
    float crouch_weight = 0.0f;  // [0, 1] 0=upright walk, 1=tactical crouch cover
    bool  lock_left = true;
    bool  lock_right = true;
    // Fault injection knobs (all false/0 in normal operation)
    bool  disable_foot_lock_ik = false;
    float inject_float_offset_m = 0.0f;
};

struct ActorFootIkMemory {
    bool  initialized = false;
    bool  prev_lock_l = false;
    bool  prev_lock_r = false;
    ae::anim::Vec3 pin_sole_l{};
    ae::anim::Vec3 pin_sole_r{};
    ae::anim::Quat pin_rot_l = ae::anim::Quat::identity();
    ae::anim::Quat pin_rot_r = ae::anim::Quat::identity();
    ae::anim::Vec3 prev_contact_l{};
    ae::anim::Vec3 prev_contact_r{};
    float smoothed_pelvis_drop = 0.0f;

    void reset() noexcept {
        initialized = false;
        prev_lock_l = false;
        prev_lock_r = false;
        pin_sole_l = {};
        pin_sole_r = {};
        pin_rot_l = ae::anim::Quat::identity();
        pin_rot_r = ae::anim::Quat::identity();
        prev_contact_l = {};
        prev_contact_r = {};
        smoothed_pelvis_drop = 0.0f;
    }
};

struct ActorTopologySummary {
    uint32_t vertex_count = 0;
    uint32_t triangle_count = 0;
    uint32_t active_bone_count = 0;
    int non_manifold_edges = 0;
    int open_edges = 0;
    int degenerate_tris = 0;
    int inverted_normal_tris = 0;
    bool watertight = false;
};

class SkinnedActorInstance {
public:
    // Construct from ae::geo watertight rigged character (32-bone AE-RIG-26+6)
    static bool createFromRiggedCharacter(
        uint32_t actor_id,
        const ae::geo::RiggedCharacter& rig_char,
        SkinnedActorInstance& out_actor,
        std::string& out_error,
        const ActorValidationPolicy& policy = {});

    // Construct from standard glTF 2.0 / GLB via fastgltf
    static bool createFromGlb(
        uint32_t actor_id,
        const std::string& glb_path,
        SkinnedActorInstance& out_actor,
        std::string& out_error,
        const ActorValidationPolicy& policy = {});

    // Export deterministic welded 32-bone GLB (round-trip loadable via fastgltf & ae-gate)
    bool exportSkinnedGlb(const std::string& glb_path, std::string& out_error) const;

    // Build a game-neutral high-density (>= 20,000 tris) watertight 32-bone humanoid via ae::geo
    static ae::geo::RiggedCharacter buildStandardHighDetailHumanoid(
        int grid_res = 136,
        uint32_t target_tris = 22000,
        int num_threads = 8,
        ActorTopologySummary* out_topo = nullptr);

    // Build an intentional low-detail (~400 tri, 4-bone) box mannequin for Fault 3 testing only
    static ae::geo::RiggedCharacter buildLowDetailFaultMannequin();

    // Advance actor pose with 32-bone DQS + 2-Bone Foot-Lock IK + deterministic multi-threaded CPU skinning
    void stepAndSkin(
        uint32_t frame_index,
        const GroundField& ground,
        const ActorLocomotionCmd& cmd,
        float dt_sec,
        int num_threads,
        AeFootContactTelemetry& out_telemetry);

    void resetIkState() noexcept { ik_mem_.reset(); }

    [[nodiscard]] uint32_t actorId() const noexcept { return actor_id_; }
    [[nodiscard]] const ActorTopologySummary& topology() const noexcept { return topo_; }
    [[nodiscard]] uint32_t sourceFlags() const noexcept { return source_flags_; }
    [[nodiscard]] const ae::anim::SkeletonRig& skeleton() const noexcept { return rig_; }
    [[nodiscard]] const std::vector<AeSceneVertex>& skinnedVertices() const noexcept { return skinned_verts_; }
    [[nodiscard]] const std::vector<uint32_t>& indices() const noexcept { return indices_; }
    [[nodiscard]] const std::vector<AeDualQuat32>& boneDualQuats() const noexcept { return bone_dqs_; }
    [[nodiscard]] ae::anim::Vec3 rootPos() const noexcept { return root_pos_; }
    [[nodiscard]] float rootYawRad() const noexcept { return root_yaw_; }
    [[nodiscard]] std::array<float, 4> worldBoundSphere() const noexcept { return bound_sphere_; }
    [[nodiscard]] const std::vector<uint32_t>& footVertsLeft() const noexcept { return foot_verts_l_; }
    [[nodiscard]] const std::vector<uint32_t>& footVertsRight() const noexcept { return foot_verts_r_; }

private:
    uint32_t actor_id_ = 0;
    uint32_t source_flags_ = 0;
    ActorTopologySummary topo_{};
    ae::anim::SkeletonRig rig_{};

    // Bind-pose immutable geometry & skinning buffers
    std::vector<ae::anim::Vec3> bind_pos_;
    std::vector<ae::anim::Vec3> bind_nrm_;
    std::vector<std::array<float, 2>> bind_uv_;
    std::vector<uint32_t> bind_mat_;
    std::vector<std::array<uint16_t, 4>> joints_;
    std::vector<std::array<float, 4>> weights_;
    std::vector<uint32_t> indices_;

    // Foot sole geometry indices & bind-pose sole offsets (in foot bone local frame)
    int bone_hips_ = ae::anim::B_HIPS;
    int bone_thigh_l_ = ae::anim::B_THIGH_L;
    int bone_shin_l_ = ae::anim::B_SHIN_L;
    int bone_foot_l_ = ae::anim::B_FOOT_L;
    int bone_toe_l_ = ae::anim::B_TOE_L;
    int bone_thigh_r_ = ae::anim::B_THIGH_R;
    int bone_shin_r_ = ae::anim::B_SHIN_R;
    int bone_foot_r_ = ae::anim::B_FOOT_R;
    int bone_toe_r_ = ae::anim::B_TOE_R;
    float thigh_len_l_ = 0.43f, shin_len_l_ = 0.42f;
    float thigh_len_r_ = 0.43f, shin_len_r_ = 0.42f;
    ae::anim::Vec3 sole_local_l_{0.0f, -0.08f, 0.04f};
    ae::anim::Vec3 sole_local_r_{0.0f, -0.08f, 0.04f};
    std::vector<uint32_t> foot_verts_l_;
    std::vector<uint32_t> foot_verts_r_;
    std::vector<uint32_t> sole_verts_l_;
    std::vector<uint32_t> sole_verts_r_;

    // Runtime state & skinned output
    ActorFootIkMemory ik_mem_{};
    ae::anim::Vec3 root_pos_{};
    float root_yaw_ = 0.0f;
    std::array<float, 4> bound_sphere_{0.0f, 0.9f, 0.0f, 1.2f};
    std::vector<AeSceneVertex> skinned_verts_;
    std::vector<AeDualQuat32> bone_dqs_;

    void indexFootSoleVertices();
    void skinSubset(const std::vector<uint32_t>& vert_indices,
                    const std::vector<AeDualQuat32>& dqs,
                    std::vector<ae::anim::Vec3>& out_pos) const noexcept;
    void skinAllVerticesDeterministic(int num_threads, float extra_y_offset) noexcept;
};

} // namespace ae::scene
