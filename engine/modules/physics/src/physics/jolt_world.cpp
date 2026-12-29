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
#include <Jolt/Physics/PhysicsSettings.h>
#include <Jolt/Physics/PhysicsSystem.h>
#include <Jolt/Physics/StateRecorder.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstring>
#include <functional>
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

class LayerAStateFilter final : public JPH::StateRecorderFilter {
public:
    bool ShouldSaveBody(const JPH::Body& inBody) const override {
        return ObjectLayers::is_layer_a(static_cast<core::u16>(inBody.GetObjectLayer()));
    }
    bool ShouldSaveConstraint(const JPH::Constraint&) const override { return true; }
    bool ShouldSaveContact(const JPH::BodyID&, const JPH::BodyID&) const override { return true; }
    bool ShouldRestoreContact(const JPH::BodyID&, const JPH::BodyID&) const override { return true; }
};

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
};

// Schema v3 FlatStateRecorder explicit LE header layout (84 bytes):
//   magic(4) + version(4) + tick(8) + layer_a_body_count(4) + char_count(4)
//   + nav_included(4) + nav_agent_count(4) + topology_hash(8)
//   + jolt_bytes(4) + char_bytes(4) + nav_bytes(4) + total_byte_len(8)
//   + payload_xxh3(8) + payload_fnv1a(8) + navmesh_hash_64(8) = 84 bytes
inline constexpr core::usize kPhysHeaderBytes = 84;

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

    std::vector<TrackedBody> bodies;
    std::vector<core::u32>   jolt_index_to_tracked;
    std::vector<TrackedChar> chars;
    core::u64                tick                  = 0;
    core::u32                next_gen              = 1;
    core::u32                layer_a_tracked_count = 0;
    bool                     has_layer_b_bodies    = false;
    bool                     initialized           = false;

    mutable core::u64        cached_topology_hash  = 0;
    mutable bool             topology_dirty        = true;
    core::u64                bound_navmesh_hash    = 0;
    core::f32                current_dt            = 1.0f / 60.0f;
    core::u32                last_step_errors      = StepErrorBits::kNone;
    mutable core::u64        invalid_handle_ops    = 0;

    std::array<ContactShard, kContactShardCount> contact_shards{};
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

    [[nodiscard]] const TrackedBody* resolve_body(BodyHandle h) const noexcept {
        if (!h.valid() || h.index >= bodies.size()) return nullptr;
        const TrackedBody& tb = bodies[h.index];
        if (tb.generation != h.generation) return nullptr;
        return &tb;
    }

    [[nodiscard]] TrackedBody* resolve_body(BodyHandle h) noexcept {
        if (!h.valid() || h.index >= bodies.size()) return nullptr;
        TrackedBody& tb = bodies[h.index];
        if (tb.generation != h.generation) return nullptr;
        return &tb;
    }

    [[nodiscard]] const TrackedChar* resolve_char(CharHandle ch) const noexcept {
        if (!ch.valid() || ch.index >= chars.size()) return nullptr;
        const TrackedChar& tc = chars[ch.index];
        if (tc.generation != ch.generation) return nullptr;
        return &tc;
    }

    [[nodiscard]] TrackedChar* resolve_char(CharHandle ch) noexcept {
        if (!ch.valid() || ch.index >= chars.size()) return nullptr;
        TrackedChar& tc = chars[ch.index];
        if (tc.generation != ch.generation) return nullptr;
        return &tc;
    }

    [[nodiscard]] core::u32 count_layer_a_tracked_bodies() const noexcept {
        return layer_a_tracked_count;
    }

    [[nodiscard]] core::u32 find_tracked_index(JPH::BodyID id) const noexcept {
        const core::u32 jidx = id.GetIndex();
        if (jidx >= jolt_index_to_tracked.size()) return 0xFFFFFFFFu;
        const core::u32 tidx = jolt_index_to_tracked[jidx];
        if (tidx >= bodies.size()) return 0xFFFFFFFFu;
        if (bodies[tidx].jolt_id != id) return 0xFFFFFFFFu;
        return tidx;
    }

    core::u32 register_tracked_body(const TrackedBody& tb) noexcept {
        const core::u32 idx = static_cast<core::u32>(bodies.size());
        bodies.push_back(tb);
        const core::u32 jidx = tb.jolt_id.GetIndex();
        if (jidx >= jolt_index_to_tracked.size()) {
            jolt_index_to_tracked.resize(static_cast<core::usize>(jidx) + 64u, 0xFFFFFFFFu);
        }
        jolt_index_to_tracked[jidx] = idx;
        if (ObjectLayers::is_layer_a(tb.layer)) {
            ++layer_a_tracked_count;
            topology_dirty = true;
        } else {
            has_layer_b_bodies = true;
        }
        return idx;
    }

    void clear_contact_shards() noexcept {
        for (auto& s : contact_shards) {
            s.events.clear();
            s.removals.clear();
        }
    }

    [[nodiscard]] core::u64 compute_topology_hash_uncached() const noexcept {
        std::vector<core::u8> buf;
        buf.reserve(bodies.size() * 44 + chars.size() * 24 + 16);
        core::LeWriter w(buf);
        w.write_u32(kPhysicsSnapVersion);
        w.write_u32(count_layer_a_tracked_bodies());
        w.write_u32(static_cast<core::u32>(chars.size()));

        for (const auto& tb : bodies) {
            if (!ObjectLayers::is_layer_a(tb.layer)) continue;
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
        if (idx1 == 0xFFFFFFFFu || idx2 == 0xFFFFFFFFu) return;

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

    void finalize_contact_ring() noexcept {
        merged_contacts.clear();
        const auto& bi = system.GetBodyInterfaceNoLock();

        for (auto& shard : contact_shards) {
            if (!shard.events.empty()) {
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
                ev.sub_shape_key    = (static_cast<core::u64>(subA) << 32u) | static_cast<core::u64>(subB);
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

        std::sort(merged_contacts.begin(), merged_contacts.end(),
                  [](const PhysicsContactEvent& a, const PhysicsContactEvent& b) noexcept {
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
                  });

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
    if (impl_ && impl_->initialized) {
        impl_->system.SetContactListener(nullptr);
        impl_->chars.clear();
        impl_->bodies.clear();
    }
}
PhysicsWorld::PhysicsWorld(PhysicsWorld&&) noexcept = default;
PhysicsWorld& PhysicsWorld::operator=(PhysicsWorld&&) noexcept = default;

bool PhysicsWorld::init(const PhysicsWorldConfig& cfg) noexcept {
    init_physics_runtime();
    impl_->cfg = cfg;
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
    JPH::Body* body = bi.CreateBody(bcs);
    if (!body) return {};
    bi.AddBody(body->GetID(), JPH::EActivation::DontActivate);

    const core::u32 gen = impl_->next_gen++;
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
        hw.write_f32(sx);
        hw.write_f32(sy);
        hw.write_f32(sz);
    }

    const bool flip_winding = (transform.scale.x * transform.scale.y * transform.scale.z) < 0.0f;
    const core::usize tri_count = index_count / 3;
    JPH::IndexedTriangleList jph_tris;
    jph_tris.reserve(tri_count);
    for (core::usize t = 0; t < tri_count; ++t) {
        const core::u32 i0 = indices[t * 3 + 0];
        const core::u32 i1 = indices[t * 3 + (flip_winding ? 2 : 1)];
        const core::u32 i2 = indices[t * 3 + (flip_winding ? 1 : 2)];
        if (i0 >= vert_count || i1 >= vert_count || i2 >= vert_count) return {};
        JPH::IndexedTriangle tri(i0, i1, i2, 0u, static_cast<JPH::uint32>(t));
        jph_tris.push_back(tri);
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
    JPH::Body* body = bi.CreateBody(bcs);
    if (!body) return {};
    bi.AddBody(body->GetID(), JPH::EActivation::DontActivate);

    const core::u32 gen = impl_->next_gen++;
    TrackedBody tb{};
    tb.jolt_id      = body->GetID();
    tb.generation   = gen;
    tb.layer        = ObjectLayers::kStaticWorld;
    tb.is_kinematic = 0;
    tb.is_static    = 1;
    tb.shape_kind   = static_cast<core::u8>(TrackedShapeKind::Mesh);
    tb.dim0         = static_cast<core::f32>(vert_count);
    tb.dim1         = static_cast<core::f32>(tri_count);
    tb.dim2         = 0.0f;
    tb.mass         = 0.0f;
    tb.friction     = bcs.mFriction;
    tb.restitution  = bcs.mRestitution;
    tb.user_id      = user_id;
    tb.entity_id    = static_cast<core::u32>(user_id & 0xFFFFFFFFu);
    tb.shape_hash   = core::xxh3_64(hash_buf.data(), hash_buf.size(), 0x4D455348534850ULL);
    tb.static_pos   = transform.pos;
    tb.static_rot   = from_jph(jrot);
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
    JPH::Body* body = bi.CreateBody(bcs);
    if (!body) return {};
    bi.AddBody(body->GetID(), JPH::EActivation::DontActivate);

    const core::u32 gen = impl_->next_gen++;
    TrackedBody tb{};
    tb.jolt_id      = body->GetID();
    tb.generation   = gen;
    tb.layer        = ObjectLayers::kStaticWorld;
    tb.is_kinematic = 0;
    tb.is_static    = 1;
    tb.shape_kind   = static_cast<core::u8>(TrackedShapeKind::ConvexHull);
    tb.dim0         = mx.x - mn.x;
    tb.dim1         = mx.y - mn.y;
    tb.dim2         = mx.z - mn.z;
    tb.mass         = 0.0f;
    tb.friction     = bcs.mFriction;
    tb.restitution  = bcs.mRestitution;
    tb.user_id      = user_id;
    tb.entity_id    = static_cast<core::u32>(user_id & 0xFFFFFFFFu);
    tb.shape_hash   = core::xxh3_64(hash_buf.data(), hash_buf.size(), 0x48554C4C534850ULL);
    tb.static_pos   = transform.pos;
    tb.static_rot   = from_jph(jrot);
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
    JPH::Body* body = bi.CreateBody(bcs);
    if (!body) return {};
    bi.AddBody(body->GetID(), JPH::EActivation::DontActivate);

    const core::u32 gen = impl_->next_gen++;
    TrackedBody tb{};
    tb.jolt_id      = body->GetID();
    tb.generation   = gen;
    tb.layer        = ObjectLayers::kStaticWorld;
    tb.is_kinematic = 0;
    tb.is_static    = 1;
    tb.shape_kind   = static_cast<core::u8>(TrackedShapeKind::HeightField);
    tb.dim0         = scale.x * static_cast<core::f32>(grid_w - 1);
    tb.dim1         = scale.y;
    tb.dim2         = scale.z * static_cast<core::f32>(grid_h - 1);
    tb.mass         = 0.0f;
    tb.friction     = bcs.mFriction;
    tb.restitution  = bcs.mRestitution;
    tb.user_id      = user_id;
    tb.entity_id    = static_cast<core::u32>(user_id & 0xFFFFFFFFu);
    tb.shape_hash   = core::xxh3_64(hash_buf.data(), hash_buf.size(), 0x484649454C4453ULL);
    tb.static_pos   = offset;
    tb.static_rot   = {0.0f, 0.0f, 0.0f, 1.0f};
    tb.hf_grid_w    = grid_w;
    tb.hf_grid_h    = grid_h;
    tb.hf_scale     = scale;
    tb.hf_offset    = offset;
    const core::u32 idx = impl_->register_tracked_body(tb);
    return BodyHandle{idx, gen};
}

bool PhysicsWorld::try_build_perimeter_walls(core::f32 half_extent, core::f32 wall_height) noexcept {
    if (!impl_->initialized) return false;
    if (!core::is_finite_f32(half_extent) || half_extent <= 0.0f ||
        !core::is_finite_f32(wall_height) || wall_height <= 0.0f) {
        return false;
    }
    if (impl_->system.GetNumBodies() + 5u > impl_->cfg.max_bodies) return false;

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
    JPH::BodyInterface& bi = impl_->system.GetBodyInterface();
    std::array<JPH::Body*, 5u> staged{};
    core::usize created = 0u;
    for (core::usize i = 0u; i < 5u; ++i) {
        JPH::BoxShapeSettings shape_cfg(to_jph(specs[i].half));
        shape_cfg.SetEmbedded();
        auto shape_res = shape_cfg.Create();
        if (shape_res.HasError()) {
            for (core::usize k = 0u; k < created; ++k) bi.DestroyBody(staged[k]->GetID());
            return false;
        }
        JPH::BodyCreationSettings bcs(
            shape_res.Get(),
            JPH::RVec3(specs[i].center.x, specs[i].center.y, specs[i].center.z),
            JPH::Quat::sIdentity(),
            JPH::EMotionType::Static,
            ObjectLayers::kStaticWorld
        );
        bcs.mFriction    = mat.friction;
        bcs.mRestitution = mat.restitution;
        JPH::Body* body = bi.CreateBody(bcs);
        if (!body) {
            for (core::usize k = 0u; k < created; ++k) bi.DestroyBody(staged[k]->GetID());
            return false;
        }
        staged[created++] = body;
    }

    for (core::usize i = 0u; i < 5u; ++i) {
        bi.AddBody(staged[i]->GetID(), JPH::EActivation::DontActivate);
        const core::u32 gen = impl_->next_gen++;
        TrackedBody tb{};
        tb.jolt_id         = staged[i]->GetID();
        tb.generation      = gen;
        tb.layer           = ObjectLayers::kStaticWorld;
        tb.is_kinematic    = 0;
        tb.is_static       = 1;
        tb.shape_kind      = static_cast<core::u8>(TrackedShapeKind::Box);
        tb.dim0            = specs[i].half.x;
        tb.dim1            = specs[i].half.y;
        tb.dim2            = specs[i].half.z;
        tb.mass            = 0.0f;
        tb.friction        = mat.friction;
        tb.restitution     = mat.restitution;
        tb.static_pos      = specs[i].center;
        tb.static_rot      = {0.0f, 0.0f, 0.0f, 1.0f};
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

    const core::u16 layer = visual_layer_b ? ObjectLayers::kVisualOnly : ObjectLayers::kGameplayDynamic;
    JPH::BodyCreationSettings bcs(
        shape_res.Get(), JPH::RVec3(pos.x, pos.y, pos.z), JPH::Quat::sIdentity(),
        JPH::EMotionType::Dynamic, layer
    );
    bcs.mOverrideMassProperties = JPH::EOverrideMassProperties::CalculateInertia;
    bcs.mMassPropertiesOverride.mMass = mass;
    bcs.mLinearDamping  = material.linear_damping;
    bcs.mAngularDamping = material.angular_damping;
    bcs.mFriction       = material.friction;
    bcs.mRestitution    = material.restitution;

    JPH::BodyInterface& bi = impl_->system.GetBodyInterface();
    JPH::Body* body = bi.CreateBody(bcs);
    if (!body) return {};
    bi.AddBody(body->GetID(), JPH::EActivation::Activate);

    const core::u32 gen = impl_->next_gen++;
    TrackedBody tb{};
    tb.jolt_id               = body->GetID();
    tb.generation            = gen;
    tb.layer                 = layer;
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

    const core::u16 layer = visual_layer_b ? ObjectLayers::kVisualOnly : ObjectLayers::kGameplayDynamic;
    JPH::BodyCreationSettings bcs(
        shape_res.Get(), JPH::RVec3(pos.x, pos.y, pos.z), JPH::Quat::sIdentity(),
        JPH::EMotionType::Dynamic, layer
    );
    bcs.mOverrideMassProperties = JPH::EOverrideMassProperties::CalculateInertia;
    bcs.mMassPropertiesOverride.mMass = mass;
    bcs.mLinearDamping  = material.linear_damping;
    bcs.mAngularDamping = material.angular_damping;
    bcs.mFriction       = material.friction;
    bcs.mRestitution    = material.restitution;

    JPH::BodyInterface& bi = impl_->system.GetBodyInterface();
    JPH::Body* body = bi.CreateBody(bcs);
    if (!body) return {};
    bi.AddBody(body->GetID(), JPH::EActivation::Activate);

    const core::u32 gen = impl_->next_gen++;
    TrackedBody tb{};
    tb.jolt_id               = body->GetID();
    tb.generation            = gen;
    tb.layer                 = layer;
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
    JPH::Body* body = bi.CreateBody(bcs);
    if (!body) return {};
    bi.AddBody(body->GetID(), JPH::EActivation::Activate);

    const core::u32 gen = impl_->next_gen++;
    TrackedBody tb{};
    tb.jolt_id      = body->GetID();
    tb.generation   = gen;
    tb.layer        = ObjectLayers::kGameplayKinematic;
    tb.is_kinematic = 1;
    tb.is_static    = 0;
    tb.shape_kind   = static_cast<core::u8>(TrackedShapeKind::Box);
    tb.dim0         = half_extents.x;
    tb.dim1         = half_extents.y;
    tb.dim2         = half_extents.z;
    tb.mass         = 0.0f;
    tb.friction     = material.friction;
    tb.restitution  = material.restitution;
    const core::u32 idx = impl_->register_tracked_body(tb);
    return BodyHandle{idx, gen};
}

CharHandle PhysicsWorld::add_character(core::Vec3 pos, core::f32 radius, core::f32 half_height,
                                       core::f32 mass) noexcept {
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

    const core::u32 idx = static_cast<core::u32>(impl_->chars.size());
    const core::u32 gen = impl_->next_gen++;
    impl_->chars.push_back(TrackedChar{cv, {0.0f, 0.0f, 0.0f}, gen, radius, half_height, max_slope, mass});
    impl_->topology_dirty = true;
    return CharHandle{idx, gen};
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
    const TrackedBody* tb = impl_->resolve_body(h);
    if (!tb || !finite_vec3(impulse)) {
        ++impl_->invalid_handle_ops;
        return false;
    }
    // Require Layer A gameplay dynamic layer (reject static, kinematic, and Layer B visual-only) (A002).
    if (tb->layer != ObjectLayers::kGameplayDynamic || tb->is_kinematic != 0 || tb->is_static != 0) {
        return false;
    }
    impl_->system.GetBodyInterface().AddImpulse(tb->jolt_id, to_jph(impulse));
    return true;
}

bool PhysicsWorld::try_set_body_linear_velocity(BodyHandle h, core::Vec3 vel) noexcept {
    const TrackedBody* tb = impl_->resolve_body(h);
    if (!tb || !finite_vec3(vel)) {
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
    const TrackedBody* tb = impl_->resolve_body(h);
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
    const TrackedBody* tb = impl_->resolve_body(h);
    if (!tb) {
        ++impl_->invalid_handle_ops;
        return false;
    }
    out = tb->layer;
    return true;
}

bool PhysicsWorld::try_get_body_user_id(BodyHandle h, core::u64& out) const noexcept {
    const TrackedBody* tb = impl_->resolve_body(h);
    if (!tb) {
        ++impl_->invalid_handle_ops;
        return false;
    }
    out = tb->user_id;
    return true;
}

bool PhysicsWorld::try_get_body_material(BodyHandle h, core::u16& out) const noexcept {
    const TrackedBody* tb = impl_->resolve_body(h);
    if (!tb) {
        ++impl_->invalid_handle_ops;
        return false;
    }
    out = tb->material_id;
    return true;
}

bool PhysicsWorld::try_set_body_entity_material(BodyHandle h, core::u32 entity_id,
                                                core::u16 material_id) noexcept {
    TrackedBody* tb = impl_->resolve_body(h);
    if (!tb) {
        ++impl_->invalid_handle_ops;
        return false;
    }
    tb->entity_id   = entity_id;
    tb->material_id = material_id;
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
            if (impl_->bodies[i].jolt_id == h.mBodyID2) {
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
    impl_->system.OptimizeBroadPhase();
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
    const core::u32 char_cnt        = static_cast<core::u32>(impl_->chars.size());
    const core::u64 topo_hash       = compute_topology_hash();
    const core::u64 navmesh_hash_64 = (nav != nullptr) ? nav->navmesh_hash_64() : impl_->bound_navmesh_hash;

    // Single-buffer direct serialization (zero intermediate jolt_buf / payload copies).
    out.bytes.reserve(kPhysHeaderBytes + static_cast<core::usize>(la_body_cnt) * 256u +
                      static_cast<core::usize>(char_cnt) * 512u + 4096u);
    out.bytes.resize(kPhysHeaderBytes, 0u);

    const core::usize jolt_start = out.bytes.size();
    {
        FlatStateRecorder jolt_rec(out.bytes);
        LayerAStateFilter filter;
        impl_->system.SaveState(jolt_rec, JPH::EStateRecorderState::All,
                                impl_->has_layer_b_bodies ? &filter : nullptr);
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
        for (core::u32 i = 0; i < char_cnt; ++i) {
            const auto& tc = impl_->chars[i];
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

bool PhysicsWorld::restore_snapshot(const PhysicsSnapshot& in, NavWorld* nav) noexcept {
    // C08 Fast 1-pass Pre-flight Validated Restore (ZERO backup save_snapshot, 0 bytes mutated on reject!)
    if (in.bytes.size() < kPhysHeaderBytes) return false;

    core::LeReader hr(in.bytes.data(), in.bytes.size());
    core::u32 magic = 0, version = 0, la_body_cnt = 0, char_cnt = 0;
    core::u32 nav_included = 0, nav_agents = 0;
    core::u64 snap_tick = 0, topo_hash = 0;
    core::u32 jolt_len = 0, char_len = 0, nav_len = 0;
    core::u64 total_len = 0, payload_xxh3 = 0, payload_fnv1a = 0, snap_navmesh_hash = 0;

    if (!hr.read_u32(magic) || !hr.read_u32(version) ||
        !hr.read_u64(snap_tick) || !hr.read_u32(la_body_cnt) || !hr.read_u32(char_cnt) ||
        !hr.read_u32(nav_included) || !hr.read_u32(nav_agents) ||
        !hr.read_u64(topo_hash) ||
        !hr.read_u32(jolt_len) || !hr.read_u32(char_len) || !hr.read_u32(nav_len) ||
        !hr.read_u64(total_len) || !hr.read_u64(payload_xxh3) || !hr.read_u64(payload_fnv1a) ||
        !hr.read_u64(snap_navmesh_hash)) {
        return false;
    }

    // 1. O(1) Header, Topology, and NavMesh Fingerprint Pre-flight Validation
    if (magic != kPhysicsSnapMagic || version != kPhysicsSnapVersion) return false;
    if (total_len != in.bytes.size()) return false;
    const core::usize payload_len = in.bytes.size() - kPhysHeaderBytes;
    if (static_cast<core::usize>(jolt_len) + static_cast<core::usize>(char_len) + static_cast<core::usize>(nav_len) != payload_len) {
        return false;
    }
    if (la_body_cnt != impl_->count_layer_a_tracked_bodies()) return false;
    if (char_cnt != static_cast<core::u32>(impl_->chars.size())) return false;
    if (topo_hash != compute_topology_hash()) return false;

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

    // 3. Zero-allocation character framing pre-flight validation
    struct StagedChar {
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
            if (idx != i || gen != impl_->chars[i].generation) return false;
            if (!finite_vec3(dv)) return false;
            if (cv_len > cr.remaining()) return false;
            const core::usize cv_start = char_offset + cr.pos();
            staged_chars[i] = StagedChar{dv, char_ptr + cv_start, cv_len};
            char_offset = cv_start + cv_len;
        }
        if (char_offset != char_len) return false;
    } else if (char_len != 0u) {
        return false;
    }

    // 4. Full NavSnapshot pre-flight validation BEFORE mutating Jolt or CharacterVirtual state (A011)
    if (nav_included != 0u) {
        if (!nav->validate_snapshot_bytes(nav_ptr, nav_len)) return false;
    }

    // 5. Stage character rollback backup (reusing Impl scratch for 0 steady-state allocs) and restore CharacterVirtual BEFORE mutating PhysicsSystem (A011)
    auto& char_backups = impl_->char_backup_scratch;
    auto rollback_chars = [&](core::u32 count) noexcept {
        for (core::u32 k = 0u; k < count; ++k) {
            FlatStateRecorder rb_rec(char_backups[k].cv_state.data(), char_backups[k].cv_state.size());
            impl_->chars[k].cv->RestoreState(rb_rec);
            impl_->chars[k].desired_vel = char_backups[k].desired_vel;
        }
    };
    if (char_cnt > 0u) {
        if (char_backups.size() < char_cnt) char_backups.resize(char_cnt);
        for (core::u32 i = 0; i < char_cnt; ++i) {
            char_backups[i].desired_vel = impl_->chars[i].desired_vel;
            char_backups[i].cv_state.clear();
            if (char_backups[i].cv_state.capacity() < 256u) char_backups[i].cv_state.reserve(256u);
            FlatStateRecorder bk_rec(char_backups[i].cv_state);
            impl_->chars[i].cv->SaveState(bk_rec);
            if (bk_rec.IsFailed()) return false;
        }
        for (core::u32 i = 0; i < char_cnt; ++i) {
            FlatStateRecorder cv_rec(staged_chars[i].cv_ptr, staged_chars[i].cv_len);
            impl_->chars[i].cv->RestoreState(cv_rec);
            if (cv_rec.IsFailed() || cv_rec.bytes_read() != staged_chars[i].cv_len) {
                rollback_chars(i + 1u);
                return false;
            }
            impl_->chars[i].desired_vel = staged_chars[i].desired_vel;
        }
    }

    // 6. All pre-flight checks & CharacterVirtual passed -> Direct 1-pass Jolt restore
    FlatStateRecorder jolt_rec(jolt_ptr, jolt_len);
    LayerAStateFilter filter;
    if (!impl_->system.RestoreState(jolt_rec, impl_->has_layer_b_bodies ? &filter : nullptr) ||
        jolt_rec.IsFailed() || jolt_rec.bytes_read() != jolt_len) {
        rollback_chars(char_cnt);
        return false;
    }

    if (nav_included != 0u) {
        NavSnapshot nav_snap{};
        nav_snap.bytes.assign(nav_ptr, nav_ptr + nav_len);
        if (!nav->restore_snapshot(nav_snap)) {
            rollback_chars(char_cnt);
            return false;
        }
    }

    impl_->tick                    = snap_tick;
    impl_->contact_ring_count      = 0u;
    impl_->contact_total_count     = 0u;
    impl_->contact_discarded_count = 0u;
    return true;
}

bool PhysicsWorld::restore_snapshot_legacy_backup(const PhysicsSnapshot& in, NavWorld* nav) noexcept {
    // Legacy full-backup-then-restore path preserved for A/B rollback acceleration benchmarking,
    // now sharing identical checked validation, bound navmesh hash, and real rollback on late failure (A010, A012).
    if (in.bytes.size() < kPhysHeaderBytes) return false;

    core::LeReader hr(in.bytes.data(), in.bytes.size());
    core::u32 magic = 0, version = 0, la_body_cnt = 0, char_cnt = 0;
    core::u32 nav_included = 0, nav_agents = 0;
    core::u64 snap_tick = 0, topo_hash = 0;
    core::u32 jolt_len = 0, char_len = 0, nav_len = 0;
    core::u64 total_len = 0, payload_xxh3 = 0, payload_fnv1a = 0, snap_navmesh_hash = 0;

    if (!hr.read_u32(magic) || !hr.read_u32(version) ||
        !hr.read_u64(snap_tick) || !hr.read_u32(la_body_cnt) || !hr.read_u32(char_cnt) ||
        !hr.read_u32(nav_included) || !hr.read_u32(nav_agents) ||
        !hr.read_u64(topo_hash) ||
        !hr.read_u32(jolt_len) || !hr.read_u32(char_len) || !hr.read_u32(nav_len) ||
        !hr.read_u64(total_len) || !hr.read_u64(payload_xxh3) || !hr.read_u64(payload_fnv1a) ||
        !hr.read_u64(snap_navmesh_hash)) {
        return false;
    }

    if (magic != kPhysicsSnapMagic || version != kPhysicsSnapVersion) return false;
    if (total_len != in.bytes.size()) return false;
    const core::usize payload_len = in.bytes.size() - kPhysHeaderBytes;
    if (static_cast<core::usize>(jolt_len) + static_cast<core::usize>(char_len) + static_cast<core::usize>(nav_len) != payload_len) {
        return false;
    }
    if (la_body_cnt != impl_->count_layer_a_tracked_bodies()) return false;
    if (char_cnt != static_cast<core::u32>(impl_->chars.size())) return false;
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

    // Pre-validate character framing and nav bytes before taking backup or mutating state
    struct StagedChar {
        core::Vec3      desired_vel{};
        const core::u8* cv_ptr = nullptr;
        core::u32       cv_len = 0;
    };
    std::vector<StagedChar> staged_chars(char_cnt);
    if (char_cnt > 0u) {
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
            if (idx != i || gen != impl_->chars[i].generation || !finite_vec3(dv)) return false;
            if (cv_len > cr.remaining()) return false;
            const core::usize cv_start = char_offset + cr.pos();
            staged_chars[i] = StagedChar{dv, char_ptr + cv_start, cv_len};
            char_offset = cv_start + cv_len;
        }
        if (char_offset != char_len) return false;
    } else if (char_len != 0u) {
        return false;
    }
    if (nav_included != 0u && !nav->validate_snapshot_bytes(nav_ptr, nav_len)) {
        return false;
    }

    // Retain a usable full backup (Jolt + chars + nav + tick) until all components commit (A012)
    const core::u64 backup_tick = impl_->tick;
    const core::u64 b_topo      = impl_->compute_topology_hash_uncached();
    std::vector<core::u8> backup_jolt;
    backup_jolt.reserve(65536u);
    {
        FlatStateRecorder bk_jolt_rec(backup_jolt);
        LayerAStateFilter bk_filter;
        impl_->system.SaveState(bk_jolt_rec, JPH::EStateRecorderState::All, &bk_filter);
        if (bk_jolt_rec.IsFailed()) return false;
        const core::u64 b_xxh3 = core::xxh3_64(backup_jolt.data(), backup_jolt.size(), backup_tick ^ b_topo);
        const core::u64 b_fnv  = core::fnv1a64(backup_jolt.data(), backup_jolt.size());
        volatile core::u64 sink = b_xxh3 ^ b_fnv;
        (void)sink;
    }
    struct CharBackup {
        core::Vec3            desired_vel{};
        std::vector<core::u8> cv_state;
    };
    std::vector<CharBackup> backup_chars(char_cnt);
    for (core::u32 i = 0; i < char_cnt; ++i) {
        backup_chars[i].desired_vel = impl_->chars[i].desired_vel;
        backup_chars[i].cv_state.reserve(256u);
        FlatStateRecorder bk_cv(backup_chars[i].cv_state);
        impl_->chars[i].cv->SaveState(bk_cv);
        if (bk_cv.IsFailed()) return false;
    }
    NavSnapshot backup_nav{};
    if (nav_included != 0u) {
        if (!nav->save_snapshot(backup_nav)) return false;
    }

    auto rollback_all = [&]() noexcept {
        FlatStateRecorder rb_jolt(backup_jolt.data(), backup_jolt.size());
        LayerAStateFilter rb_filter;
        (void)impl_->system.RestoreState(rb_jolt, &rb_filter);
        for (core::u32 i = 0; i < char_cnt; ++i) {
            FlatStateRecorder rb_cv(backup_chars[i].cv_state.data(), backup_chars[i].cv_state.size());
            impl_->chars[i].cv->RestoreState(rb_cv);
            impl_->chars[i].desired_vel = backup_chars[i].desired_vel;
        }
        if (nav_included != 0u) {
            (void)nav->restore_snapshot(backup_nav);
        }
        impl_->tick = backup_tick;
    };

    FlatStateRecorder jolt_rec(jolt_ptr, jolt_len);
    LayerAStateFilter filter;
    if (!impl_->system.RestoreState(jolt_rec, &filter) || jolt_rec.IsFailed() || jolt_rec.bytes_read() != jolt_len) {
        rollback_all();
        return false;
    }

    for (core::u32 i = 0; i < char_cnt; ++i) {
        FlatStateRecorder cv_rec(staged_chars[i].cv_ptr, staged_chars[i].cv_len);
        impl_->chars[i].cv->RestoreState(cv_rec);
        if (cv_rec.IsFailed() || cv_rec.bytes_read() != staged_chars[i].cv_len) {
            rollback_all();
            return false;
        }
        impl_->chars[i].desired_vel = staged_chars[i].desired_vel;
    }

    if (nav_included != 0u) {
        NavSnapshot nav_snap{};
        nav_snap.bytes.assign(nav_ptr, nav_ptr + nav_len);
        if (!nav->restore_snapshot(nav_snap)) {
            rollback_all();
            return false;
        }
    }

    impl_->tick                    = snap_tick;
    impl_->contact_ring_count      = 0u;
    impl_->contact_total_count     = 0u;
    impl_->contact_discarded_count = 0u;
    return true;
}

core::u64 PhysicsWorld::compute_layer_a_hash() const noexcept {
    const auto& bi = impl_->system.GetBodyInterface();
    std::vector<core::u8> buf;
    buf.reserve(impl_->bodies.size() * 64 + impl_->chars.size() * 48 + 32);
    core::LeWriter w(buf);

    w.write_u64(impl_->tick);
    w.write_u32(impl_->count_layer_a_tracked_bodies());
    w.write_u32(static_cast<core::u32>(impl_->chars.size()));

    for (const auto& tb : impl_->bodies) {
        if (!ObjectLayers::is_layer_a(tb.layer)) continue;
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
        if (ObjectLayers::is_layer_a(tb.layer) && tb.is_static == 0) ++cnt;
    }
    return cnt;
}

core::usize PhysicsWorld::character_count() const noexcept {
    return impl_->chars.size();
}

} // namespace ae::physics
