#pragma once
// Compile-time enforced Layer A (deterministic mutable state) / Layer B (const WorldView& read-only).
// P0-03 & P1-01 fixes:
//   - Zero game-specific vocabulary in engine layer
//   - Zero implicit compiler padding (-Wpadded clean in Clang 18 & GCC 13)
//   - No raw memset on class (no GCC -Wclass-memaccess)
//   - Explicit Little-Endian serialization & complete state hashing (every future-state field included!)

#include "ae/core/det_math.hpp"
#include "ae/core/fixed_math.hpp"
#include "ae/core/hash.hpp"
#include "ae/core/le_codec.hpp"
#include "ae/core/prng.hpp"
#include "ae/core/types.hpp"
#include <span>
#include <vector>

namespace ae::sim {

inline constexpr core::usize kMaxLayerAEntities = 64;

struct EntityStateA {
    core::u32    id         = 0;
    core::u32    generation = 0;
    core::u16    flags      = 0;
    core::u16    group_id   = 0;
    core::Vec3Mm pos_mm{};
    core::Vec3   vel{};
    core::f32    attr0      = 100.0f;
    core::f32    attr1      = 100.0f;
    core::f32    timer0     = 0.0f;
    core::f32    timer1     = 0.0f;
    core::u8     kinematic  = 0;
    core::u8     alive      = 1;
    core::u16    _pad       = 0;

    void serialize_le(core::LeWriter& w) const {
        w.write_u32(id);
        w.write_u32(generation);
        w.write_u16(flags);
        w.write_u16(group_id);
        w.write_i32(pos_mm.x);
        w.write_i32(pos_mm.y);
        w.write_i32(pos_mm.z);
        w.write_f32(vel.x);
        w.write_f32(vel.y);
        w.write_f32(vel.z);
        w.write_f32(attr0);
        w.write_f32(attr1);
        w.write_f32(timer0);
        w.write_f32(timer1);
        w.write_u8(kinematic);
        w.write_u8(alive);
        // Intentionally skip _pad so dirty padding bytes never affect hashes or snapshots!
    }

    [[nodiscard]] bool deserialize_le(core::LeReader& r) noexcept {
        _pad = 0;
        return r.read_u32(id) && r.read_u32(generation) &&
               r.read_u16(flags) && r.read_u16(group_id) &&
               r.read_i32(pos_mm.x) && r.read_i32(pos_mm.y) && r.read_i32(pos_mm.z) &&
               r.read_f32(vel.x) && r.read_f32(vel.y) && r.read_f32(vel.z) &&
               r.read_f32(attr0) && r.read_f32(attr1) &&
               r.read_f32(timer0) && r.read_f32(timer1) &&
               r.read_u8(kinematic) && r.read_u8(alive);
    }
};
AE_ASSERT_DETERMINISTIC_POD(EntityStateA);
static_assert(sizeof(EntityStateA) == 56, "EntityStateA must be 56B with zero implicit padding");

// Layer A: 100% deterministic, trivially copyable simulation state, 64B aligned with zero implicit padding.
struct alignas(64) LayerAWorld {
    core::u64              tick                 = 0;
    core::u64              master_seed          = 0;
    core::f32              world_half_extent    = 16.0f;
    core::u32              entity_count         = 0;
    core::u32              invariant_violations = 0;
    core::u32              oob_violations       = 0;
    core::SubsystemRngBank rng{};
    core::StateHashChain   hash_chain{};
    EntityStateA           entities[kMaxLayerAEntities]{};
    core::u8               _tail_pad[40]{}; // Explicit zero tail padding to 64B boundary (3904B = 61 * 64)

    void reset(core::u64 seed, core::f32 half_extent = 16.0f) noexcept {
        *this = LayerAWorld{};
        master_seed = seed;
        world_half_extent = half_extent;
        rng = core::SubsystemRngBank::from_master_seed(seed);
        hash_chain.reset(seed ^ 0x243F6A8885A308D3ULL);
    }

    [[nodiscard]] constexpr bool valid_entity_count() const noexcept {
        return entity_count <= kMaxLayerAEntities;
    }

    // Checked explicit LE serialization of all state-determining fields.
    // Returns false without writing partial bytes if entity_count exceeds kMaxLayerAEntities.
    [[nodiscard]] bool serialize_state_le_checked(core::LeWriter& w, bool include_chain) const {
        if (entity_count > kMaxLayerAEntities) return false;
        w.write_u64(tick);
        w.write_u64(master_seed);
        w.write_f32(world_half_extent);
        w.write_u32(entity_count);
        w.write_u32(invariant_violations);
        w.write_u32(oob_violations);
        rng.serialize_le(w);
        if (include_chain) {
            w.write_u64(hash_chain.chain_hash);
            w.write_u64(hash_chain.last_state);
            w.write_u64(hash_chain.tick_count);
        }
        for (core::usize i = 0; i < static_cast<core::usize>(entity_count); ++i) {
            entities[i].serialize_le(w);
        }
        return true;
    }

    // Explicit LE serialization of all state-determining fields (optionally including hash_chain for snapshots).
    void serialize_state_le(core::LeWriter& w, bool include_chain) const {
        (void)serialize_state_le_checked(w, include_chain);
    }

    [[nodiscard]] bool deserialize_state_le(core::LeReader& r, bool include_chain) noexcept {
        LayerAWorld tmp{};
        if (!r.read_u64(tmp.tick) ||
            !r.read_u64(tmp.master_seed) ||
            !r.read_f32(tmp.world_half_extent) ||
            !r.read_u32(tmp.entity_count) ||
            !r.read_u32(tmp.invariant_violations) ||
            !r.read_u32(tmp.oob_violations)) {
            return false;
        }
        if (tmp.entity_count > kMaxLayerAEntities) return false;
        if (!tmp.rng.deserialize_le(r)) return false;
        if (include_chain) {
            if (!r.read_u64(tmp.hash_chain.chain_hash) ||
                !r.read_u64(tmp.hash_chain.last_state) ||
                !r.read_u64(tmp.hash_chain.tick_count)) {
                return false;
            }
        }
        for (core::usize i = 0; i < tmp.entity_count; ++i) {
            if (!tmp.entities[i].deserialize_le(r)) return false;
        }
        if (!r.eof()) return false;
        *this = tmp;
        return true;
    }

    // Complete deterministic state hash: ANY 1-bit change in tick, master_seed, world_half_extent,
    // entity_count, invariant_violations, oob_violations, rng, or any active entity immediately changes the hash.
    [[nodiscard]] bool compute_state_hash_checked(core::u64& out_hash) const noexcept {
        if (entity_count > kMaxLayerAEntities) {
            out_hash = 0ULL;
            return false;
        }
        std::vector<core::u8> buf;
        buf.reserve(32 + sizeof(core::SubsystemRngBank) + static_cast<core::usize>(entity_count) * 54);
        core::LeWriter w(buf);
        if (!serialize_state_le_checked(w, false)) {
            out_hash = 0ULL;
            return false;
        }
        out_hash = core::xxh3_64(buf.data(), buf.size(), 0);
        return true;
    }

    [[nodiscard]] core::u64 compute_state_hash() const noexcept {
        core::u64 h = 0ULL;
        if (!compute_state_hash_checked(h)) return 0ULL;
        return h;
    }

    core::u64 commit_tick_hash() noexcept {
        return hash_chain.push(tick, compute_state_hash());
    }
};
AE_ASSERT_DETERMINISTIC_POD(LayerAWorld);
static_assert(sizeof(LayerAWorld) == 3904, "LayerAWorld must be 3904B (61*64) with zero implicit padding");
static_assert(alignof(LayerAWorld) == 64, "LayerAWorld must be 64-byte aligned");

// Layer B: Read-only observation facade. Exposes ZERO mutable pointers or references to Layer A.
class WorldView final {
public:
    explicit constexpr WorldView(const LayerAWorld& world) noexcept : world_(&world) {}

    [[nodiscard]] static constexpr bool try_create(const LayerAWorld& world, WorldView& out_view) noexcept {
        if (world.entity_count > kMaxLayerAEntities) return false;
        out_view = WorldView(world);
        return true;
    }

    [[nodiscard]] constexpr bool valid() const noexcept {
        return world_ != nullptr && world_->entity_count <= kMaxLayerAEntities;
    }
    [[nodiscard]] constexpr core::u64 tick() const noexcept { return world_->tick; }
    [[nodiscard]] constexpr core::u64 master_seed() const noexcept { return world_->master_seed; }
    [[nodiscard]] constexpr core::f32 world_half_extent() const noexcept { return world_->world_half_extent; }
    [[nodiscard]] constexpr core::u32 entity_count() const noexcept {
        return (world_->entity_count <= kMaxLayerAEntities) ? world_->entity_count : 0u;
    }
    [[nodiscard]] constexpr core::u32 invariant_violations() const noexcept { return world_->invariant_violations; }
    [[nodiscard]] constexpr core::u32 oob_violations() const noexcept { return world_->oob_violations; }
    [[nodiscard]] constexpr core::u64 chain_hash() const noexcept { return world_->hash_chain.chain_hash; }
    [[nodiscard]] core::u64 state_hash() const noexcept { return world_->compute_state_hash(); }

    [[nodiscard]] constexpr const EntityStateA& entity(core::usize i) const noexcept {
        return world_->entities[i];
    }

    [[nodiscard]] constexpr std::span<const EntityStateA> entities() const noexcept {
        const core::usize n = (world_->entity_count <= kMaxLayerAEntities)
            ? static_cast<core::usize>(world_->entity_count)
            : 0u;
        return std::span<const EntityStateA>(world_->entities, n);
    }

private:
    const LayerAWorld* world_;
};

class ILayerBObserver {
public:
    virtual ~ILayerBObserver() = default;
    virtual void observe(const WorldView& view) noexcept = 0;
};

static_assert(std::is_const_v<std::remove_reference_t<decltype(std::declval<const WorldView&>().entity(0))>>,
              "WorldView::entity() must return strictly const reference");

} // namespace ae::sim
