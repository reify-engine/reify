#pragma once
// ae::scene::SceneFramePacket — Single unified frame packet consumed by both
// ae::gfx (Meshlet+Hi-Z+VisBuf+32-bone GPU DQS) and engine/rt_gfx (HW Ray Query RTGI),
// with deterministic binary serialization, global base-vertex index rebasing,
// N-point SupportContact list, neutral data-driven PBR materials, and XXH3-64 integrity.

#include "ae/scene/scene_abi.h"
#include "ae/scene/skinned_actor.hpp"

#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

namespace ae::scene {

inline constexpr uint64_t kScenePacketXxh3Seed = 0x5A3C1E7B9D2F4A61ULL;

struct SceneFramePacket {
    AeSceneFramePacketHeader header{};
    AeSceneCamera camera{};
    std::vector<AeSceneLight> lights;
    std::vector<AeSceneActorHeader> actors;
    std::vector<AeSceneVertex> vertices;
    std::vector<uint32_t> indices; // Globally rebased indices (local_idx + actor.vertex_offset)
    std::vector<AeDualQuat32> bone_dqs;
    std::vector<AeFootContactTelemetry> foot_telemetry;
    std::vector<AeSupportContact> support_contacts;
    std::vector<AeMaterialDesc> materials;

    void clear();

    void beginFrame(uint32_t frame_index, uint64_t sim_tick, float sim_time_sec, float dt_sec,
                    const AeSceneCamera& cam);
    void addLight(const AeSceneLight& light);
    void addMaterial(const AeMaterialDesc& mat);
    void addSupportContact(const AeSupportContact& contact);

    // Appends a skinned actor with global base-vertex rebasing and non-zero material enforcement
    void addSkinnedActor(const SkinnedActorInstance& actor, const AeFootContactTelemetry& telemetry);

    // Appends raw actor geometry (for multi-actor / non-biped / unit-test submission)
    void addRawActor(uint32_t actor_id,
                     const std::vector<AeSceneVertex>& actor_verts,
                     const std::vector<uint32_t>& local_indices,
                     const std::vector<AeDualQuat32>& actor_bones,
                     uint32_t mesh_flags,
                     const float root_pos[3],
                     float root_yaw_rad,
                     const float bound_sphere[4]);

    // Finalize counts, layout_hash, payload_xxh3_64, header_xxh3_64 and serialize to explicit LE bytes
    bool serialize(std::vector<uint8_t>& out_bytes, std::string& out_error);

    // Deserialize and strictly verify magic, version, layout_hash, bounds, header & payload XXH3-64
    static bool deserialize(const uint8_t* data, size_t len,
                            SceneFramePacket& out_packet, std::string& out_error);

    // Stream helpers for multi-frame packet archives (length-prefixed frames)
    static bool appendToStream(std::vector<uint8_t>& stream_bytes, SceneFramePacket& pkt, std::string& out_error);
    static bool readStream(const uint8_t* data, size_t len,
                           std::vector<SceneFramePacket>& out_packets, std::string& out_error);
};

} // namespace ae::scene
