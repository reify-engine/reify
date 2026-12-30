#pragma once
// Pure C++23 flat byte-buffer snapshot types for ae::physics (ZERO Jolt/Recast headers exposed).
// P0-05: Schema v3 header records version, topology hash (body ID/gen + shape kind + IEEE-754 dims +
// mass/inv_inertia + char capsule radius/half_height/max_slope/mass), desired_vel, dtCrowd nav state,
// exact total byte length, and dual independent 64-bit payload checksums (128-bit total integrity).

#include "ae/core/hash.hpp"
#include "ae/core/types.hpp"
#include <vector>

namespace ae::physics {

inline constexpr core::u32 kPhysicsSnapMagic     = 0x41455053u; // "AEPS"
inline constexpr core::u32 kPhysicsSnapVersion   = 4u;
inline constexpr core::u32 kPhysicsSnapVersionV5 = 5u;
inline constexpr core::u32 kNavSnapMagic         = 0x41454E56u; // "AENV"
inline constexpr core::u32 kNavSnapVersion       = 2u;

struct NavSnapshot {
    core::u64 topology_hash   = 0;
    core::u64 navmesh_hash_64 = 0;
    core::u64 xxh3_hash       = 0;
    core::u64 fnv1a_hash      = 0;
    core::u32 max_agents      = 0;
    core::u32 active_agents   = 0;
    std::vector<core::u8> bytes;

    void clear() noexcept {
        topology_hash   = 0;
        navmesh_hash_64 = 0;
        xxh3_hash       = 0;
        fnv1a_hash      = 0;
        max_agents      = 0;
        active_agents   = 0;
        bytes.clear();
    }

    [[nodiscard]] core::usize size_bytes() const noexcept { return bytes.size(); }
};

struct PhysicsSnapshot {
    core::u64 tick               = 0;
    core::u64 body_count         = 0;
    core::u64 char_count         = 0;
    core::u64 topology_hash      = 0;
    core::u64 navmesh_hash_64    = 0;
    core::u64 xxh3_hash          = 0;
    core::u64 fnv1a_hash         = 0;
    core::u32 schema_version     = 0;
    core::u32 nav_agent_count    = 0;
    std::vector<core::u8> bytes;

    void reserve(core::usize cap) { bytes.reserve(cap); }
    void clear() noexcept {
        tick            = 0;
        body_count      = 0;
        char_count      = 0;
        topology_hash   = 0;
        navmesh_hash_64 = 0;
        xxh3_hash       = 0;
        fnv1a_hash      = 0;
        schema_version  = 0;
        nav_agent_count = 0;
        bytes.clear();
    }

    [[nodiscard]] core::usize size_bytes() const noexcept { return bytes.size(); }
};

} // namespace ae::physics
