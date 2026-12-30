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
        const bool a_vis = !ObjectLayers::is_layer_a(static_cast<core::u16>(a));
        const bool b_vis = !ObjectLayers::is_layer_a(static_cast<core::u16>(b));
        if (a_vis && !b_vis) return b == ObjectLayers::kStaticWorld;
        if (b_vis && !a_vis) return a == ObjectLayers::kStaticWorld;
        if (a_vis && b_vis)  return true;
        if (a == ObjectLayers::kStaticWorld && b == ObjectLayers::kStaticWorld) return false;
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
        return ObjectLayers::is_layer_a(static_cast<core::u16>(layer));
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
    ExactValidNoBackup,
    NeedsBackupFallback,
    Invalid,
};

// Read-only pre-flight validator matching Jolt v5.7.0 PhysicsSystem::SaveState/RestoreState
// wire layout. Rejects truncated, trailing-byte, or unknown-BodyID streams BEFORE mutating
// live physics state without incurring a full SaveState backup on every fast-path restore.
JoltPreflightResult preflight_jolt_state_stream(const JPH::PhysicsSystem& sys,
                                                const PhysicsWorldConfig& cfg,
                                                const core::u8* ptr,
                                                core::usize len) noexcept {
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

    JPH::EStateRecorderState state{};
    if (!read_raw(state)) return JoltPreflightResult::Invalid;
    const core::u8 state_bits = static_cast<core::u8>(state);
    if ((state_bits & ~static_cast<core::u8>(JPH::EStateRecorderState::All)) != 0u) {
        return JoltPreflightResult::Invalid;
    }

    constexpr core::usize kVec3WireBytes  = 3u * sizeof(float);
    constexpr core::usize kRVec3WireBytes = 3u * sizeof(JPH::Real);

    if (state_bits & static_cast<core::u8>(JPH::EStateRecorderState::Global)) {
        if (!skip(sizeof(float) + kVec3WireBytes)) return JoltPreflightResult::Invalid;
    }

    if (state_bits & static_cast<core::u8>(JPH::EStateRecorderState::Bodies)) {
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
            if (!b) return JoltPreflightResult::Invalid;
            if (b->IsSoftBody()) return JoltPreflightResult::NeedsBackupFallback;
            const core::usize need = kBodyBaseBytes +
                (b->GetMotionPropertiesUnchecked() != nullptr ? kMotionBytes : 0u);
            if (!skip(need)) return JoltPreflightResult::Invalid;
        }
    }

    if (state_bits & static_cast<core::u8>(JPH::EStateRecorderState::Contacts)) {
        core::u32 num_body_pairs = 0u;
        if (!read_raw(num_body_pairs)) return JoltPreflightResult::Invalid;
        if (num_body_pairs > cfg.max_body_pairs) return JoltPreflightResult::Invalid;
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
            total_manifolds += num_manifolds;
            if (total_manifolds > cfg.max_contact_constraints) {
                return JoltPreflightResult::NeedsBackupFallback;
            }
            for (core::u32 j = 0u; j < num_manifolds; ++j) {
                if (!skip(sizeof(JPH::SubShapeIDPair))) return JoltPreflightResult::Invalid;
                core::u16 num_contact_points = 0u;
                if (!read_raw(num_contact_points)) return JoltPreflightResult::Invalid;
                if (num_contact_points > 4u) {
                    return JoltPreflightResult::NeedsBackupFallback;
                }
                const core::usize cp_bytes =
                    static_cast<core::usize>(num_contact_points) * kContactPointBytes;
                if (!skip(kManifoldFixedBytes + cp_bytes)) return JoltPreflightResult::Invalid;
            }
        }
        core::u32 num_ccd = 0u;
        if (!read_raw(num_ccd)) return JoltPreflightResult::Invalid;
        total_manifolds += num_ccd;
        if (total_manifolds > cfg.max_contact_constraints) {
            return JoltPreflightResult::NeedsBackupFallback;
        }
        if (num_ccd > (len - pos) / sizeof(JPH::SubShapeIDPair)) {
            return JoltPreflightResult::Invalid;
        }
        pos += static_cast<core::usize>(num_ccd) * sizeof(JPH::SubShapeIDPair);
    }

    if (state_bits & static_cast<core::u8>(JPH::EStateRecorderState::Constraints)) {
        core::u32 num_constraints = 0u;
        if (!read_raw(num_constraints)) return JoltPreflightResult::Invalid;
        if (num_constraints > 0u) return JoltPreflightResult::NeedsBackupFallback;
    }

    if (pos != len) return JoltPreflightResult::Invalid;
    return JoltPreflightResult::ExactValidNoBackup;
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
inline constexpr core::usize kContactEventWireBytes = 73u;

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

inline constexpr core::usize kContactShardCount = 16u;

struct alignas(64) ContactShard {
    std::mutex                        mtx;
    std::vector<PhysicsContactEvent>  events;
    std::vector<PendingContactRemoval> removals;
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

    std::array<ContactShard, kContactShardCount> contact_shards{};
    std::map<ActiveContactKey, PhysicsContactEvent> active_contacts;
    std::vector<PhysicsContactEvent>             pending_remove_separations;
    std::vector<PhysicsContactEvent>             merged_contacts;
    std::array<PhysicsContactEvent, kMaxContacts> contact_ring{};
    core::usize                                  contact_ring_count      = 0;
    core::usize                                  contact_total_count     = 0;
    core::usize                                  contact_discarded_count = 0;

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
        if (!tb.alive || tb.is_static == 0u || !ObjectLayers::is_layer_a(tb.layer)) return;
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
            if (bodies[i].alive && bodies[i].is_static != 0u && ObjectLayers::is_layer_a(bodies[i].layer)) {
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
        if (tb.is_static != 0u && visual != nullptr) {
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

    static bool read_optional_contact_extension(
        core::LeReader& tr,
        const std::vector<TrackedBody>& target_bodies,
        std::map<ActiveContactKey, PhysicsContactEvent>& out_active,
        std::vector<PhysicsContactEvent>& out_pending,
        StagedContactRing& out_ring) noexcept {
        out_active.clear();
        out_pending.clear();
        out_ring = StagedContactRing{};
        if (tr.remaining() == 0u) return true;

        core::u32 ext_magic = 0u, ext_ver = 0u, active_cnt = 0u, pending_cnt = 0u;
        if (!tr.read_u32(ext_magic) || !tr.read_u32(ext_ver) ||
            ext_magic != kPhysTopoExtMagic ||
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
                !ObjectLayers::is_layer_a(target_bodies[ev.body_b].layer)) {
                return false;
            }
            const ActiveContactKey key{ev.body_a, ev.body_b, ev.sub_shape_key};
            if (has_prev_key && !(prev_key < key)) return false;
            prev_key = key;
            has_prev_key = true;
            out_active.emplace(key, ev);
        }

        if (!tr.read_u32(pending_cnt)) return false;
        if (static_cast<core::usize>(pending_cnt) > tr.remaining() / kContactEventWireBytes) return false;
        out_pending.reserve(pending_cnt);
        for (core::u32 i = 0u; i < pending_cnt; ++i) {
            PhysicsContactEvent ev{};
            if (!read_contact_event(tr, ev)) return false;
            if (ev.kind != static_cast<core::u8>(ContactKind::Separate) ||
                ev.body_a >= ev.body_b ||
                ev.body_a >= target_bodies.size() || ev.body_b >= target_bodies.size()) {
                return false;
            }
            out_pending.push_back(ev);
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

    bool parse_same_topology_state(
        const core::u8* topo_ptr,
        core::usize topo_len,
        std::vector<StagedBodyMetadata>& out_meta,
        std::map<ActiveContactKey, PhysicsContactEvent>& out_active,
        std::vector<PhysicsContactEvent>& out_pending,
        StagedContactRing& out_ring) const noexcept {
        out_meta.clear();
        out_active.clear();
        out_pending.clear();
        out_ring = StagedContactRing{};
        if (topo_ptr == nullptr || topo_len == 0u) return false;

        // Fast path: when topology_bytes_dirty is false and the snapshot's topology prefix matches
        // cached_topology_bytes byte-for-byte, every body/slot/material/mesh/character descriptor
        // is already 100% identical to the live world; validate only the optional AECT contact trailer.
        if (!topology_bytes_dirty && !cached_topology_bytes.empty() &&
            topo_len >= cached_topology_bytes.size() &&
            std::memcmp(topo_ptr, cached_topology_bytes.data(), cached_topology_bytes.size()) == 0) {
            core::LeReader tail_tr(topo_ptr + cached_topology_bytes.size(),
                                   topo_len - cached_topology_bytes.size());
            return read_optional_contact_extension(tail_tr, bodies, out_active, out_pending, out_ring);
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
                (core::f32_to_bits(spx) != core::f32_to_bits(cur.static_pos.x) ||
                 core::f32_to_bits(spy) != core::f32_to_bits(cur.static_pos.y) ||
                 core::f32_to_bits(spz) != core::f32_to_bits(cur.static_pos.z) ||
                 core::f32_to_bits(srx) != core::f32_to_bits(cur.static_rot.x) ||
                 core::f32_to_bits(sry) != core::f32_to_bits(cur.static_rot.y) ||
                 core::f32_to_bits(srz) != core::f32_to_bits(cur.static_rot.z) ||
                 core::f32_to_bits(srw) != core::f32_to_bits(cur.static_rot.w))) {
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
                if (!recompute_hull_shape_hash(hp, recomputed) || recomputed != shash) return false;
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

        return read_optional_contact_extension(tr, bodies, out_active, out_pending, out_ring);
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
        return core::xxh3_64(buf.data(), buf.size(), 0x50485953544F5033ULL);
    }

    void record_contact_manifold(const JPH::Body& inBody1, const JPH::Body& inBody2,
                                 const JPH::ContactManifold& inManifold,
                                 const JPH::ContactSettings& inSettings,
                                 bool is_added) noexcept {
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

    // Emit deterministic Separate contact events for any active persistent contacts involving this body
    // and purge stale entries so downstream listeners never stay stuck in an active contact state.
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

    if (tb->is_static != 0u) {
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
    tb->alive = false;
    tb->mesh_verts.clear();
    tb->mesh_indices.clear();
    tb->hull_points.clear();
    tb->hf_samples.clear();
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

    const core::usize topo_start = out.bytes.size();
    if (!impl_->cached_topology_bytes.empty()) {
        core::LeWriter tw(out.bytes);
        tw.write_bytes(impl_->cached_topology_bytes.data(), impl_->cached_topology_bytes.size());
    }
    impl_->append_contact_extension(out.bytes);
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
    hw.write_u32(kPhysicsSnapVersion);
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
    out.schema_version  = kPhysicsSnapVersion;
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
    if (magic != kPhysicsSnapMagic || version != kPhysicsSnapVersion) return false;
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

    const bool same_topology =
        (la_body_cnt == impl_->count_layer_a_tracked_bodies()) &&
        (char_cnt == impl_->count_alive_chars()) &&
        (topo_hash == compute_topology_hash());

    std::vector<Impl::StagedBodyMetadata> staged_meta;
    std::map<Impl::ActiveContactKey, PhysicsContactEvent> staged_active_contacts;
    std::vector<PhysicsContactEvent> staged_pending_seps;
    Impl::StagedContactRing staged_contact_ring;
    const bool use_same_topology_fast_path =
        same_topology &&
        impl_->parse_same_topology_state(topo_ptr, topo_len, staged_meta,
                                         staged_active_contacts, staged_pending_seps,
                                         staged_contact_ring);

    if (!use_same_topology_fast_path) {
        if (!allow_topology_rebuild || topo_len == 0u) return false;

        // Atomic dynamic topology rebuild into a brand-new Impl (0 bits mutated on impl_ if anything fails)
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
            core::u8 alive_u8 = 0u;
            core::u32 gen = 0u;
            if (!tr.read_u8(alive_u8) || !tr.read_u32(gen)) return false;
            if (alive_u8 == 0u) {
                TrackedBody dead{};
                dead.alive      = false;
                dead.generation = gen;
                new_impl->bodies.push_back(std::move(dead));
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
            if (!core::is_finite_f32(tb.friction) || tb.friction < 0.0f ||
                !core::is_finite_f32(tb.restitution) || tb.restitution < 0.0f ||
                !core::is_finite_f32(tb.linear_damping) || tb.linear_damping < 0.0f ||
                !core::is_finite_f32(tb.angular_damping) || tb.angular_damping < 0.0f ||
                !core::is_finite_f32(tb.characteristic_radius)) {
                return false;
            }

            JPH::ShapeRefC shape;
            JPH::RVec3 init_pos(tb.static_pos.x, tb.static_pos.y, tb.static_pos.z);
            JPH::Quat  init_rot = JPH::Quat::sIdentity();
            if (tb.is_static != 0u) {
                if (!try_to_jph_quat(tb.static_rot, init_rot)) return false;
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
            } else if (tb.shape_kind == static_cast<core::u8>(TrackedShapeKind::Mesh)) {
                core::u32 vc = 0u, ic = 0u;
                if (!tr.read_u32(vc) || vc < 3u) return false;
                if (static_cast<core::u64>(vc) * 12u > tr.remaining()) return false;
                tb.mesh_verts.resize(vc);
                JPH::VertexList jv;
                jv.reserve(vc);
                for (core::u32 k = 0u; k < vc; ++k) {
                    if (!tr.read_f32(tb.mesh_verts[k].x) || !tr.read_f32(tb.mesh_verts[k].y) || !tr.read_f32(tb.mesh_verts[k].z)) {
                        return false;
                    }
                    jv.push_back(JPH::Float3(tb.mesh_verts[k].x, tb.mesh_verts[k].y, tb.mesh_verts[k].z));
                }
                if (!tr.read_u32(ic) || ic < 3u || (ic % 3u) != 0u) return false;
                if (static_cast<core::u64>(ic) * 4u > tr.remaining()) return false;
                tb.mesh_indices.resize(ic);
                JPH::IndexedTriangleList jt;
                jt.reserve(ic / 3u);
                for (core::u32 k = 0u; k < ic; ++k) {
                    if (!tr.read_u32(tb.mesh_indices[k]) || tb.mesh_indices[k] >= vc) return false;
                }
                core::u64 recomputed = 0u;
                if (!Impl::recompute_mesh_shape_hash(tb.mesh_verts, tb.mesh_indices, recomputed) ||
                    recomputed != tb.shape_hash) {
                    return false;
                }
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
                core::u32 pc = 0u;
                if (!tr.read_u32(pc) || pc < 4u) return false;
                if (static_cast<core::u64>(pc) * 12u > tr.remaining()) return false;
                tb.hull_points.resize(pc);
                JPH::Array<JPH::Vec3> jp;
                jp.reserve(pc);
                core::Vec3 mn{ 1e30f,  1e30f,  1e30f};
                core::Vec3 mx{-1e30f, -1e30f, -1e30f};
                for (core::u32 k = 0u; k < pc; ++k) {
                    if (!tr.read_f32(tb.hull_points[k].x) || !tr.read_f32(tb.hull_points[k].y) || !tr.read_f32(tb.hull_points[k].z)) {
                        return false;
                    }
                    const auto& p = tb.hull_points[k];
                    jp.push_back(JPH::Vec3(p.x, p.y, p.z));
                    mn.x = std::min(mn.x, p.x); mn.y = std::min(mn.y, p.y); mn.z = std::min(mn.z, p.z);
                    mx.x = std::max(mx.x, p.x); mx.y = std::max(mx.y, p.y); mx.z = std::max(mx.z, p.z);
                }
                core::u64 recomputed = 0u;
                if (!Impl::recompute_hull_shape_hash(tb.hull_points, recomputed) ||
                    recomputed != tb.shape_hash) {
                    return false;
                }
                const core::f32 min_ext = std::min(mx.x - mn.x, std::min(mx.y - mn.y, mx.z - mn.z));
                const core::f32 convex_radius = std::max(0.001f, std::min(JPH::cDefaultConvexRadius, 0.25f * min_ext));
                JPH::ConvexHullShapeSettings hcfg(jp, convex_radius);
                hcfg.SetEmbedded();
                auto sr = hcfg.Create();
                if (sr.HasError()) return false;
                shape = sr.Get();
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
            bcs.mFriction    = tb.friction;
            bcs.mRestitution = tb.restitution;
            bcs.mUserData    = tb.user_id;
            if (mtype == JPH::EMotionType::Dynamic) {
                bcs.mOverrideMassProperties       = JPH::EOverrideMassProperties::CalculateInertia;
                bcs.mMassPropertiesOverride.mMass = tb.mass;
                bcs.mLinearDamping                = tb.linear_damping;
                bcs.mAngularDamping               = tb.angular_damping;
                bcs.mGravityFactor                = tb.gravity_factor;
            }

            JPH::Body* body = bi.CreateBodyWithID(JPH::BodyID(jolt_id_raw), bcs);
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

        core::u32 char_slots = 0u;
        if (!tr.read_u32(char_slots)) return false;
        if (static_cast<uint64_t>(char_slots) > static_cast<uint64_t>(impl_->cfg.max_bodies) * 2ULL) return false;
        new_impl->chars.reserve(char_slots);
        for (core::u32 ci = 0u; ci < char_slots; ++ci) {
            core::u8 alive_u8 = 0u;
            core::u32 gen = 0u;
            if (!tr.read_u8(alive_u8) || !tr.read_u32(gen)) return false;
            if (alive_u8 == 0u) {
                TrackedChar dead{};
                dead.alive      = false;
                dead.generation = gen;
                new_impl->chars.push_back(std::move(dead));
                continue;
            }
            core::f32 rad = 0.0f, hh = 0.0f, msl = 0.0f, cmass = 0.0f;
            if (!tr.read_f32(rad) || !tr.read_f32(hh) || !tr.read_f32(msl) || !tr.read_f32(cmass)) {
                return false;
            }
            JPH::CharacterVirtualSettings cv_cfg;
            cv_cfg.mShape            = new JPH::CapsuleShape(hh, rad);
            cv_cfg.mMass             = cmass;
            cv_cfg.mMaxStrength      = 100.0f;
            cv_cfg.mMaxSlopeAngle    = msl;
            cv_cfg.mBackFaceMode     = JPH::EBackFaceMode::CollideWithBackFaces;
            cv_cfg.mSupportingVolume = JPH::Plane(JPH::Vec3::sAxisY(), -rad);
            JPH::Ref<JPH::CharacterVirtual> cv = new JPH::CharacterVirtual(
                &cv_cfg, JPH::RVec3::sZero(), JPH::Quat::sIdentity(), 0, &new_impl->system);
            new_impl->chars.push_back(TrackedChar{cv, {0.0f, 0.0f, 0.0f}, gen, rad, hh, msl, cmass, true});
        }

        std::map<Impl::ActiveContactKey, PhysicsContactEvent> rb_active_contacts;
        std::vector<PhysicsContactEvent> rb_pending_seps;
        Impl::StagedContactRing rb_contact_ring;
        if (!Impl::read_optional_contact_extension(tr, new_impl->bodies,
                                                   rb_active_contacts, rb_pending_seps,
                                                   rb_contact_ring)) {
            return false;
        }
        // Validate restored free lists & Jolt BodyID allocator state cleanly without duplicates or collisions
        {
            std::vector<core::u8> seen_b(body_slots, 0u);
            for (core::u32 s : saved_free_b) {
                if (s >= body_slots || new_impl->bodies[s].alive || seen_b[s]) return false;
                seen_b[s] = 1u;
            }
            std::vector<core::u8> seen_c(char_slots, 0u);
            for (core::u32 s : saved_free_c) {
                if (s >= char_slots || new_impl->chars[s].alive || seen_c[s]) return false;
                seen_c[s] = 1u;
            }
            std::vector<core::u8> jolt_live(saved_next_jolt_idx, 0u);
            for (const auto& tb : new_impl->bodies) {
                if (!tb.alive || !ObjectLayers::is_layer_a(tb.layer)) continue;
                const core::u32 jidx = tb.jolt_id.GetIndex();
                if (jidx >= saved_next_jolt_idx || jolt_live[jidx] != 0u) return false;
                if (saved_jolt_seq[jidx] != tb.jolt_id.GetSequenceNumber()) return false;
                jolt_live[jidx] = 1u;
            }
            std::vector<core::u8> jolt_free_seen(saved_next_jolt_idx, 0u);
            for (core::u32 jidx : saved_jolt_free) {
                if (jidx >= saved_next_jolt_idx || jolt_live[jidx] != 0u || jolt_free_seen[jidx] != 0u) {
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

        if (new_impl->count_layer_a_tracked_bodies() != la_body_cnt ||
            new_impl->count_alive_chars() != char_cnt ||
            new_impl->compute_topology_hash_uncached() != topo_hash) {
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
                    return false;
                }
                if (idx >= new_impl->chars.size() || !new_impl->chars[idx].alive ||
                    seen_char_slots[idx] != 0u ||
                    new_impl->chars[idx].generation != gen || !finite_vec3(dv) ||
                    cv_len > cr.remaining()) {
                    return false;
                }
                seen_char_slots[idx] = 1u;
                const core::usize cv_start = char_offset + cr.pos();
                FlatStateRecorder cv_rec(char_ptr + cv_start, cv_len);
                new_impl->chars[idx].cv->RestoreState(cv_rec);
                if (cv_rec.IsFailed() || cv_rec.bytes_read() != cv_len) return false;
                new_impl->chars[idx].desired_vel = dv;
                char_offset = cv_start + cv_len;
            }
            if (char_offset != char_len) return false;
        } else if (char_len != 0u) {
            return false;
        }

        // Restore Jolt state onto new_impl
        FlatStateRecorder jolt_rec(jolt_ptr, jolt_len);
        if (!new_impl->system.RestoreState(jolt_rec, nullptr) ||
            jolt_rec.IsFailed() || jolt_rec.bytes_read() != jolt_len) {
            return false;
        }
        if (new_impl->system.GetNumBodies() > 0u) {
            new_impl->system.OptimizeBroadPhase();
        }

        if (nav_included != 0u) {
            NavSnapshot nav_snap{};
            nav_snap.bytes.assign(nav_ptr, nav_ptr + nav_len);
            if (!nav->restore_snapshot(nav_snap)) return false;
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
        // Layer-B handles remain permanently invalidated after rebuild, then swap.
        const core::u64 carried_gen_b = impl_->visual ? impl_->visual->next_gen_b : impl_->next_visual_gen_b;
        new_impl->next_visual_gen_b   = (carried_gen_b == 0ULL) ? 1ULL : carried_gen_b;
        new_impl->owns_runtime_ref    = impl_->owns_runtime_ref;
        impl_->owns_runtime_ref       = false;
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

    // 3b. Pre-flight validate Jolt state stream bounds & BodyIDs BEFORE mutating chars/nav/PhysicsSystem
    const JoltPreflightResult jolt_pf =
        preflight_jolt_state_stream(impl_->system, impl_->cfg, jolt_ptr, jolt_len);
    if (jolt_pf == JoltPreflightResult::Invalid) {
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
    const bool use_jolt_backup = (jolt_pf == JoltPreflightResult::NeedsBackupFallback);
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

    // 6. Commit mutable per-body descriptors and canonical active Layer A contact state
    impl_->apply_staged_body_metadata(staged_meta);
    impl_->tick                       = snap_tick;
    impl_->active_contacts            = std::move(staged_active_contacts);
    impl_->pending_remove_separations = std::move(staged_pending_seps);
    impl_->apply_staged_contact_ring(staged_contact_ring);
    impl_->last_step_errors           = StepErrorBits::kNone;
    return true;
}

bool PhysicsWorld::restore_snapshot_legacy_backup(const PhysicsSnapshot& in, NavWorld* nav) noexcept {
    // Legacy full-backup-then-restore path preserved for rollback benchmarking,
    // sharing identical validation, mutable metadata, active contact restoration, and atomic rollback on failure.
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

    if (magic != kPhysicsSnapMagic || version != kPhysicsSnapVersion) return false;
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
    if (!impl_->parse_same_topology_state(topo_ptr, topo_len, staged_meta,
                                          staged_active_contacts, staged_pending_seps,
                                          staged_contact_ring)) {
        return false;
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
    impl_->tick                       = snap_tick;
    impl_->active_contacts            = std::move(staged_active_contacts);
    impl_->pending_remove_separations = std::move(staged_pending_seps);
    impl_->apply_staged_contact_ring(staged_contact_ring);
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
