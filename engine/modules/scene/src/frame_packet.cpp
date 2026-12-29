#include "ae/scene/frame_packet.hpp"

#include "ae/core/hash.hpp"
#include <algorithm>
#include <cstring>
#include <limits>

namespace ae::scene {

namespace {

template <typename T>
void appendPod(std::vector<uint8_t>& out, const T& val) {
    const auto* p = reinterpret_cast<const uint8_t*>(&val);
    out.insert(out.end(), p, p + sizeof(T));
}

template <typename T>
void appendPodVec(std::vector<uint8_t>& out, const std::vector<T>& vec) {
    if (vec.empty()) return;
    const auto* p = reinterpret_cast<const uint8_t*>(vec.data());
    out.insert(out.end(), p, p + vec.size() * sizeof(T));
}

void appendU64Le(std::vector<uint8_t>& out, uint64_t v) {
    for (int b = 0; b < 8; ++b) {
        out.push_back(static_cast<uint8_t>((v >> (b * 8)) & 0xFFu));
    }
}

bool readU64Le(const uint8_t* data, size_t len, size_t& off, uint64_t& out) {
    if (off + 8 > len) return false;
    uint64_t v = 0;
    for (int b = 0; b < 8; ++b) {
        v |= static_cast<uint64_t>(data[off + static_cast<size_t>(b)]) << (b * 8);
    }
    off += 8;
    out = v;
    return true;
}

template <typename T>
bool readPod(const uint8_t* data, size_t len, size_t& off, T& out) {
    if (off + sizeof(T) > len) return false;
    std::memcpy(&out, data + off, sizeof(T));
    off += sizeof(T);
    return true;
}

template <typename T>
bool readPodVec(const uint8_t* data, size_t len, size_t& off, uint32_t count, std::vector<T>& out) {
    const size_t nbytes = static_cast<size_t>(count) * sizeof(T);
    if (count > 0 && nbytes / sizeof(T) != static_cast<size_t>(count)) return false;
    if (off > len || nbytes > (len - off)) return false;
    out.resize(count);
    if (nbytes > 0) {
        std::memcpy(out.data(), data + off, nbytes);
        off += nbytes;
    }
    return true;
}

AeMaterialDesc makeDefaultActorMaterial() noexcept {
    AeMaterialDesc m{};
    m.material_id = AE_MATERIAL_ID_DEFAULT_ACTOR;
    m.flags = 0u;
    m.roughness = 0.55f;
    m.metallic = 0.10f;
    m.base_color[0] = 0.72f;
    m.base_color[1] = 0.74f;
    m.base_color[2] = 0.78f;
    m.base_color[3] = 1.0f;
    m.emissive[0] = 0.0f;
    m.emissive[1] = 0.0f;
    m.emissive[2] = 0.0f;
    m.ao_strength = 1.0f;
    return m;
}

} // namespace

void SceneFramePacket::clear() {
    std::memset(&header, 0, sizeof(header));
    std::memset(&camera, 0, sizeof(camera));
    lights.clear();
    actors.clear();
    vertices.clear();
    indices.clear();
    bone_dqs.clear();
    foot_telemetry.clear();
    support_contacts.clear();
    materials.clear();
}

void SceneFramePacket::beginFrame(
    uint32_t frame_index,
    uint64_t sim_tick,
    float sim_time_sec,
    float dt_sec,
    const AeSceneCamera& cam) {

    clear();
    std::memcpy(header.magic, AE_SCENE_PACKET_MAGIC, 8);
    header.version = AE_SCENE_PACKET_VERSION;
    header.frame_index = frame_index;
    header.sim_tick = sim_tick;
    header.layout_hash = ae_scene_compute_layout_hash();
    header.hash_algo = AE_SCENE_HASH_XXH3_64;
    header.sim_time_sec = sim_time_sec;
    header.dt_sec = dt_sec;
    camera = cam;
}

void SceneFramePacket::addLight(const AeSceneLight& light) {
    lights.push_back(light);
}

void SceneFramePacket::addMaterial(const AeMaterialDesc& mat) {
    if (mat.material_id == AE_MATERIAL_ID_INVALID) return;
    for (auto& existing : materials) {
        if (existing.material_id == mat.material_id) {
            existing = mat;
            return;
        }
    }
    materials.push_back(mat);
}

void SceneFramePacket::addSupportContact(const AeSupportContact& contact) {
    support_contacts.push_back(contact);
}

void SceneFramePacket::addRawActor(
    uint32_t actor_id,
    const std::vector<AeSceneVertex>& actor_verts,
    const std::vector<uint32_t>& local_indices,
    const std::vector<AeDualQuat32>& actor_bones,
    uint32_t mesh_flags,
    const float root_pos[3],
    float root_yaw_rad,
    const float bound_sphere[4]) {

    const uint32_t base_vertex = static_cast<uint32_t>(vertices.size());
    const uint32_t v_count = static_cast<uint32_t>(actor_verts.size());

    AeSceneActorHeader ah{};
    ah.actor_id = actor_id;
    ah.vertex_offset = base_vertex;
    ah.vertex_count = v_count;
    ah.index_offset = static_cast<uint32_t>(indices.size());
    ah.index_count = static_cast<uint32_t>(local_indices.size());
    ah.bone_offset = static_cast<uint32_t>(bone_dqs.size());
    ah.bone_count = static_cast<uint32_t>(actor_bones.size());
    ah.mesh_flags = mesh_flags;
    if (root_pos) {
        ah.root_pos[0] = root_pos[0];
        ah.root_pos[1] = root_pos[1];
        ah.root_pos[2] = root_pos[2];
    }
    ah.root_yaw_rad = root_yaw_rad;
    if (bound_sphere) {
        ah.bound_sphere[0] = bound_sphere[0];
        ah.bound_sphere[1] = bound_sphere[1];
        ah.bound_sphere[2] = bound_sphere[2];
        ah.bound_sphere[3] = bound_sphere[3];
    }

    actors.push_back(ah);

    bool used_default_mat = false;
    vertices.reserve(vertices.size() + actor_verts.size());
    for (auto v : actor_verts) {
        if (v.material_id == AE_MATERIAL_ID_INVALID) {
            v.material_id = AE_MATERIAL_ID_DEFAULT_ACTOR;
            used_default_mat = true;
        }
        vertices.push_back(v);
    }
    if (used_default_mat) {
        bool has_def = false;
        for (const auto& m : materials) {
            if (m.material_id == AE_MATERIAL_ID_DEFAULT_ACTOR) { has_def = true; break; }
        }
        if (!has_def) addMaterial(makeDefaultActorMaterial());
    }

    // Rebase every local actor index by explicit base_vertex so multi-actor buffers
    // NEVER alias Actor B's indices onto Actor A's vertices!
    indices.reserve(indices.size() + local_indices.size());
    for (uint32_t li : local_indices) {
        const uint32_t clamped = (v_count > 0u && li < v_count) ? li : 0u;
        indices.push_back(base_vertex + clamped);
    }

    bone_dqs.insert(bone_dqs.end(), actor_bones.begin(), actor_bones.end());
}

void SceneFramePacket::addSkinnedActor(
    const SkinnedActorInstance& actor,
    const AeFootContactTelemetry& telemetry) {

    const auto rp = actor.rootPos();
    const float rpos[3] = {rp.x, rp.y, rp.z};
    const auto bs = actor.worldBoundSphere();
    const float bs_arr[4] = {bs[0], bs[1], bs[2], bs[3]};

    addRawActor(actor.actorId(), actor.skinnedVertices(), actor.indices(),
                actor.boneDualQuats(), telemetry.topology_flags,
                rpos, actor.rootYawRad(), bs_arr);

    foot_telemetry.push_back(telemetry);

    // Emit generalized N-point SupportContact entries for each active effector
    auto pushFootContact = [&](uint32_t effector_id, bool active, const float pos[3], float verr_mm) {
        AeSupportContact sc{};
        sc.entity_id = telemetry.actor_id;
        sc.effector_id = effector_id;
        sc.support_id = 1u;
        sc.flags = active ? (AE_SUPPORT_CONTACT_ACTIVE | AE_SUPPORT_CONTACT_LOCKED) : 0u;
        sc.contact_pos[0] = pos[0];
        sc.contact_pos[1] = pos[1];
        sc.contact_pos[2] = pos[2];
        sc.vertical_err_mm = verr_mm;
        sc.normal[0] = 0.0f;
        sc.normal[1] = 1.0f;
        sc.normal[2] = 0.0f;
        sc.expected_interval_s = (header.dt_sec > 0.0f) ? header.dt_sec : (1.0f / 60.0f);
        support_contacts.push_back(sc);
    };
    pushFootContact(0u, (telemetry.stance_mask & AE_STANCE_LEFT) != 0u,
                    telemetry.foot_l_lowest_world, telemetry.foot_l_vertical_err_mm);
    pushFootContact(1u, (telemetry.stance_mask & AE_STANCE_RIGHT) != 0u,
                    telemetry.foot_r_lowest_world, telemetry.foot_r_vertical_err_mm);
}

bool SceneFramePacket::serialize(std::vector<uint8_t>& out_bytes, std::string& out_error) {
    out_error.clear();
    out_bytes.clear();

    std::memcpy(header.magic, AE_SCENE_PACKET_MAGIC, 8);
    header.version = AE_SCENE_PACKET_VERSION;
    header.layout_hash = ae_scene_compute_layout_hash();
    header.hash_algo = AE_SCENE_HASH_XXH3_64;
    header.actor_count = static_cast<uint32_t>(actors.size());
    header.light_count = static_cast<uint32_t>(lights.size());
    header.vertex_count = static_cast<uint32_t>(vertices.size());
    header.index_count = static_cast<uint32_t>(indices.size());
    header.bone_dq_count = static_cast<uint32_t>(bone_dqs.size());
    header.foot_telemetry_count = static_cast<uint32_t>(foot_telemetry.size());
    header.support_contact_count = static_cast<uint32_t>(support_contacts.size());
    header.material_count = static_cast<uint32_t>(materials.size());

    const size_t payload_bytes =
        sizeof(AeSceneCamera) +
        lights.size() * sizeof(AeSceneLight) +
        actors.size() * sizeof(AeSceneActorHeader) +
        vertices.size() * sizeof(AeSceneVertex) +
        indices.size() * sizeof(uint32_t) +
        bone_dqs.size() * sizeof(AeDualQuat32) +
        foot_telemetry.size() * sizeof(AeFootContactTelemetry) +
        support_contacts.size() * sizeof(AeSupportContact) +
        materials.size() * sizeof(AeMaterialDesc);

    out_bytes.reserve(sizeof(AeSceneFramePacketHeader) + payload_bytes);
    out_bytes.resize(sizeof(AeSceneFramePacketHeader), 0u);

    appendPod(out_bytes, camera);
    appendPodVec(out_bytes, lights);
    appendPodVec(out_bytes, actors);
    appendPodVec(out_bytes, vertices);
    appendPodVec(out_bytes, indices);
    appendPodVec(out_bytes, bone_dqs);
    appendPodVec(out_bytes, foot_telemetry);
    appendPodVec(out_bytes, support_contacts);
    appendPodVec(out_bytes, materials);

    header.payload_xxh3_64 = ae::core::xxh3_64(
        out_bytes.data() + sizeof(AeSceneFramePacketHeader),
        out_bytes.size() - sizeof(AeSceneFramePacketHeader),
        kScenePacketXxh3Seed);

    header.header_xxh3_64 = 0u;
    header.header_xxh3_64 = ae::core::xxh3_64(&header, sizeof(header), kScenePacketXxh3Seed);
    std::memcpy(out_bytes.data(), &header, sizeof(header));
    return true;
}

bool SceneFramePacket::deserialize(
    const uint8_t* data,
    size_t len,
    SceneFramePacket& out_packet,
    std::string& out_error) {

    out_error.clear();
    out_packet.clear();

    if (!data || len < sizeof(AeSceneFramePacketHeader)) {
        out_error = "SceneFramePacket truncated (smaller than 96-byte header)";
        return false;
    }

    size_t off = 0;
    AeSceneFramePacketHeader hdr{};
    if (!readPod(data, len, off, hdr)) {
        out_error = "Failed to read SceneFramePacketHeader";
        return false;
    }
    if (std::memcmp(hdr.magic, AE_SCENE_PACKET_MAGIC, 8) != 0) {
        out_error = "SceneFramePacket magic mismatch";
        return false;
    }
    if (hdr.version != AE_SCENE_PACKET_VERSION) {
        out_error = "SceneFramePacket unsupported version: " + std::to_string(hdr.version);
        return false;
    }
    const uint64_t exp_layout = ae_scene_compute_layout_hash();
    if (hdr.layout_hash != exp_layout) {
        out_error = "SceneFramePacket layout_hash mismatch";
        return false;
    }
    if (hdr.hash_algo != AE_SCENE_HASH_XXH3_64) {
        out_error = "SceneFramePacket unsupported hash_algo";
        return false;
    }

    AeSceneFramePacketHeader hdr_check = hdr;
    hdr_check.header_xxh3_64 = 0u;
    const uint64_t got_hdr_hash = ae::core::xxh3_64(&hdr_check, sizeof(hdr_check), kScenePacketXxh3Seed);
    if (got_hdr_hash != hdr.header_xxh3_64) {
        out_error = "SceneFramePacket header XXH3-64 verification failed";
        return false;
    }

    const size_t payload_len = len - sizeof(AeSceneFramePacketHeader);
    const uint64_t got_pay_hash = ae::core::xxh3_64(data + sizeof(AeSceneFramePacketHeader),
                                                    payload_len, kScenePacketXxh3Seed);
    if (got_pay_hash != hdr.payload_xxh3_64) {
        out_error = "SceneFramePacket payload XXH3-64 verification failed";
        return false;
    }

    out_packet.header = hdr;
    if (!readPod(data, len, off, out_packet.camera) ||
        !readPodVec(data, len, off, hdr.light_count, out_packet.lights) ||
        !readPodVec(data, len, off, hdr.actor_count, out_packet.actors) ||
        !readPodVec(data, len, off, hdr.vertex_count, out_packet.vertices) ||
        !readPodVec(data, len, off, hdr.index_count, out_packet.indices) ||
        !readPodVec(data, len, off, hdr.bone_dq_count, out_packet.bone_dqs) ||
        !readPodVec(data, len, off, hdr.foot_telemetry_count, out_packet.foot_telemetry) ||
        !readPodVec(data, len, off, hdr.support_contact_count, out_packet.support_contacts) ||
        !readPodVec(data, len, off, hdr.material_count, out_packet.materials)) {
        out_error = "SceneFramePacket payload truncated or count overflow";
        return false;
    }
    if (off != len) {
        out_error = "SceneFramePacket has unexpected trailing bytes";
        return false;
    }
    return true;
}

bool SceneFramePacket::appendToStream(
    std::vector<uint8_t>& stream_bytes,
    SceneFramePacket& pkt,
    std::string& out_error) {
    std::vector<uint8_t> one;
    if (!pkt.serialize(one, out_error)) return false;
    appendU64Le(stream_bytes, static_cast<uint64_t>(one.size()));
    stream_bytes.insert(stream_bytes.end(), one.begin(), one.end());
    return true;
}

bool SceneFramePacket::readStream(
    const uint8_t* data,
    size_t len,
    std::vector<SceneFramePacket>& out_packets,
    std::string& out_error) {

    out_error.clear();
    out_packets.clear();
    if (!data || len == 0) {
        out_error = "Empty SceneFramePacket stream";
        return false;
    }

    size_t off = 0;
    while (off < len) {
        uint64_t pkt_len = 0;
        if (!readU64Le(data, len, off, pkt_len)) {
            out_error = "Truncated packet length prefix in SceneFramePacket stream";
            return false;
        }
        if (pkt_len == 0 || pkt_len > static_cast<uint64_t>(len - off)) {
            out_error = "Invalid packet length in SceneFramePacket stream";
            return false;
        }
        SceneFramePacket pkt;
        if (!deserialize(data + off, static_cast<size_t>(pkt_len), pkt, out_error)) {
            return false;
        }
        out_packets.push_back(std::move(pkt));
        off += static_cast<size_t>(pkt_len);
    }
    return !out_packets.empty();
}

} // namespace ae::scene
