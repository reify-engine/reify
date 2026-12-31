// src/verify/diff.cpp — `reify diff` Causal Pre/Post-Build Diff Engine (reify.diff/1).

#include "ae/diff.hpp"
#include "ae/core/hash.hpp"
#include "ae/core/save_format.hpp"
#include "ae/fd_io.hpp"
#include "ae/rig_pose_v1.h"
#include "ae/sha256.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstring>
#include <exception>
#include <limits>
#include <map>
#include <stdexcept>
#include <thread>

namespace ae {

namespace {

constexpr uint64_t kDrawDigestSeed = 0x5245494659444946ULL;

struct ProbedRigSidecar {
    bool               present = false;
    bool               valid   = false;
    const AeRigPoseV1* api     = nullptr;
};

ProbedRigSidecar probeRigSidecar(const GamePlugin& plug) noexcept {
    ProbedRigSidecar out{};
    void* raw = plug.lookupSymbol(AE_RIG_POSE_V1_SYMBOL);
    if (!raw) return out;
    out.present = true;
    auto entry = reinterpret_cast<AeRigPoseV1EntryFn>(raw);
    const AeRigPoseV1* api = entry ? entry() : nullptr;
    if (api && ae_rig_pose_v1_validate(api) == AE_RIG_POSE_OK) {
        out.valid = true;
        out.api   = api;
    }
    return out;
}

RigPoseSnapshot captureRigPoseSnapshot(const ProbedRigSidecar& rig,
                                       const void* state,
                                       const void* prev_state,
                                       double alpha) {
    RigPoseSnapshot snap{};
    snap.sidecar_present = rig.present;
    snap.sidecar_valid   = rig.valid;
    if (!rig.present || !rig.valid || !rig.api || !rig.api->query_frame_rig) {
        return snap;
    }
    const uint32_t scratch_bytes = std::max<uint32_t>(rig.api->scratch_bytes, 65536u);
    std::vector<uint8_t> scratch(scratch_bytes, 0u);
    AeRigFrameDescV1 desc{};
    const int rc = rig.api->query_frame_rig(
        state, prev_state, alpha, &desc, scratch.data(), scratch_bytes);
    if (rc != AE_RIG_POSE_OK) {
        throw std::runtime_error("reify diff: ae_rig_pose_v1 query_frame_rig failed (rc=" + std::to_string(rc) + ")");
    }
    const int vrc = ae_rig_frame_desc_v1_validate(&desc);
    if (vrc != AE_RIG_POSE_OK) {
        throw std::runtime_error("reify diff: invalid AeRigFrameDescV1 returned by plugin (rc=" + std::to_string(vrc) + ")");
    }
    snap.curr_bone_count  = desc.curr_bone_count;
    snap.prev_bone_count  = desc.prev_bone_count;
    snap.morph_count      = desc.morph_weight_count;
    snap.prev_morph_count = desc.prev_morph_count;
    snap.override_count   = desc.override_count;
    snap.rig_pose_hash_64 = ae_rig_frame_desc_v1_hash(&desc);
    return snap;
}

bool rigPoseSnapshotsEqual(const RigPoseSnapshot& a, const RigPoseSnapshot& b) noexcept {
    return a.sidecar_present  == b.sidecar_present &&
           a.sidecar_valid    == b.sidecar_valid &&
           a.curr_bone_count  == b.curr_bone_count &&
           a.prev_bone_count  == b.prev_bone_count &&
           a.morph_count      == b.morph_count &&
           a.prev_morph_count == b.prev_morph_count &&
           a.override_count   == b.override_count &&
           a.rig_pose_hash_64 == b.rig_pose_hash_64;
}

Json rigPoseSnapToJson(const RigPoseSnapshot& s) {
    Json j = Json::object();
    j["sidecar_present"]  = s.sidecar_present;
    j["sidecar_valid"]    = s.sidecar_valid;
    j["curr_bone_count"]  = static_cast<int64_t>(s.curr_bone_count);
    j["prev_bone_count"]  = static_cast<int64_t>(s.prev_bone_count);
    j["morph_count"]      = static_cast<int64_t>(s.morph_count);
    j["prev_morph_count"] = static_cast<int64_t>(s.prev_morph_count);
    j["override_count"]   = static_cast<int64_t>(s.override_count);
    j["rig_pose_hash_64"] = hexU64(s.rig_pose_hash_64);
    return j;
}

bool floatBitsEqual(float a, float b) {
    uint32_t ba = 0, bb = 0;
    std::memcpy(&ba, &a, sizeof(ba));
    std::memcpy(&bb, &b, sizeof(bb));
    return ba == bb;
}

bool audioEventsEqual(const AeAudioEventV3& a, const AeAudioEventV3& b) {
    return a.sample_time == b.sample_time &&
           a.cause_event_id == b.cause_event_id &&
           a.cue_id == b.cue_id &&
           a.bus_id == b.bus_id &&
           floatBitsEqual(a.gain, b.gain) &&
           floatBitsEqual(a.pan, b.pan) &&
           floatBitsEqual(a.pitch, b.pitch) &&
           a.flags == b.flags &&
           floatBitsEqual(a.world_pos[0], b.world_pos[0]) &&
           floatBitsEqual(a.world_pos[1], b.world_pos[1]) &&
           floatBitsEqual(a.world_pos[2], b.world_pos[2]);
}

bool commandResultsEqual(const AeCommandResultV3& a, const AeCommandResultV3& b) {
    return a.command_id == b.command_id &&
           a.status == b.status &&
           a.reject_code == b.reject_code &&
           std::strncmp(a.diag_field, b.diag_field, sizeof(a.diag_field)) == 0 &&
           std::strncmp(a.diag_msg, b.diag_msg, sizeof(a.diag_msg)) == 0;
}

std::string safeFixedStr(const char* buf, size_t max_len) {
    size_t n = 0;
    while (n < max_len && buf[n] != '\0') ++n;
    return Json::sanitizeUtf8(std::string(buf, n));
}

// Lightweight AeFrameRecorderV3 collector for build_frame draw-command diffing
struct DiffFrameCollector {
    DrawCmdSnapshot         snap{};
    CapturedFrameCommandsV3 frame{};
    bool                    retain_commands = true;
    uint64_t                rolling = kDrawDigestSeed;

    void mix(uint32_t tag, const void* data, size_t len) {
        const uint64_t h = ae::core::xxh3_64(data, len, rolling ^ static_cast<uint64_t>(tag));
        rolling = ae::core::xxh3_64(&h, sizeof(h), rolling ^ 0x9E3779B97F4A7C15ULL);
    }

    static int onCamera(void* ctx, const AeFrameCameraV3* cam) {
        if (!ctx || !cam) return AE_V3_ERR_INVALID_ARG;
        auto* c = static_cast<DiffFrameCollector*>(ctx);
        c->snap.has_camera = 1u;
        if (c->retain_commands) {
            c->frame.has_camera = true;
            c->frame.camera     = *cam;
        }
        c->mix(1u, cam, sizeof(*cam));
        return AE_V3_OK;
    }
    static int onInst3D(void* ctx, const AeFrameInstance3DV3* inst) {
        if (!ctx || !inst) return AE_V3_ERR_INVALID_ARG;
        auto* c = static_cast<DiffFrameCollector*>(ctx);
        ++c->snap.instances_3d;
        if (c->retain_commands) c->frame.instances.push_back(*inst);
        c->mix(2u, inst, sizeof(*inst));
        return AE_V3_OK;
    }
    static int onLight(void* ctx, const AeFrameLightV3* l) {
        if (!ctx || !l) return AE_V3_ERR_INVALID_ARG;
        auto* c = static_cast<DiffFrameCollector*>(ctx);
        ++c->snap.lights;
        if (c->retain_commands) c->frame.lights.push_back(*l);
        c->mix(3u, l, sizeof(*l));
        return AE_V3_OK;
    }
    static int onRect2D(void* ctx, const AeFrame2DRectV3* r) {
        if (!ctx || !r) return AE_V3_ERR_INVALID_ARG;
        auto* c = static_cast<DiffFrameCollector*>(ctx);
        ++c->snap.rects_2d;
        if (c->retain_commands) c->frame.rects.push_back(*r);
        c->mix(4u, r, sizeof(*r));
        return AE_V3_OK;
    }
    static int onImage2D(void* ctx, const AeFrame2DImageV3* img) {
        if (!ctx || !img) return AE_V3_ERR_INVALID_ARG;
        auto* c = static_cast<DiffFrameCollector*>(ctx);
        ++c->snap.images_2d;
        if (c->retain_commands) c->frame.images.push_back(*img);
        c->mix(5u, img, sizeof(*img));
        return AE_V3_OK;
    }
    static int onText2D(void* ctx, const AeFrame2DTextV3* txt, const char* utf8) {
        if (!ctx || !txt) return AE_V3_ERR_INVALID_ARG;
        auto* c = static_cast<DiffFrameCollector*>(ctx);
        ++c->snap.texts_2d;
        if (c->retain_commands) {
            CapturedText2D ct{};
            ct.desc = *txt;
            if (utf8 && txt->text_byte_len > 0u) {
                ct.utf8.assign(utf8, txt->text_byte_len);
            }
            c->frame.texts.push_back(std::move(ct));
        }
        c->mix(6u, txt, sizeof(*txt));
        if (utf8 && txt->text_byte_len > 0u) {
            c->mix(7u, utf8, txt->text_byte_len);
        }
        return AE_V3_OK;
    }
    static int onAudio(void* ctx, const AeAudioEventV3* ev) {
        if (!ctx || !ev) return AE_V3_ERR_INVALID_ARG;
        auto* c = static_cast<DiffFrameCollector*>(ctx);
        ++c->snap.audio_events;
        c->snap.captured_audio.push_back(*ev);
        if (c->retain_commands) c->frame.audio_events.push_back(*ev);
        c->mix(8u, ev, sizeof(*ev));
        return AE_V3_OK;
    }

    AeFrameRecorderV3 makeRecorder() const {
        AeFrameRecorderV3 rec{};
        rec.recorder_version = AE_FRAME_RECORDER_V3_VER;
        rec.struct_size      = sizeof(AeFrameRecorderV3);
        rec.layout_hash      = ae_abi_v3_compute_layout_hash();
        rec.set_camera       = &onCamera;
        rec.push_instance_3d = &onInst3D;
        rec.push_light       = &onLight;
        rec.push_2d_rect     = &onRect2D;
        rec.push_2d_image    = &onImage2D;
        rec.push_2d_text_utf8 = &onText2D;
        rec.push_audio_event = &onAudio;
        return rec;
    }

    DrawCmdSnapshot finalize() {
        snap.digest_xxh3 = rolling;
        return snap;
    }
};

bool floatArrayBitsEqual(const float* a, const float* b, size_t count) {
    for (size_t i = 0; i < count; ++i) {
        if (!floatBitsEqual(a[i], b[i])) return false;
    }
    return true;
}

bool drawSnapshotsEqual(const DrawCmdSnapshot& a, const DrawCmdSnapshot& b) {
    return a.has_camera == b.has_camera &&
           a.instances_3d == b.instances_3d &&
           a.lights == b.lights &&
           a.rects_2d == b.rects_2d &&
           a.images_2d == b.images_2d &&
           a.texts_2d == b.texts_2d &&
           a.audio_events == b.audio_events &&
           a.digest_xxh3 == b.digest_xxh3;
}

std::vector<std::string> compareEntityRecords(const AeEntityObsRecord& a, const AeEntityObsRecord& b) {
    std::vector<std::string> diffs;
    if (a.generation != b.generation) diffs.push_back("generation");
    if (a.flags != b.flags) diffs.push_back("flags");
    if (a.group_id != b.group_id) diffs.push_back("group_id");
    if (a.state_code != b.state_code) diffs.push_back("state_code");
    if (a.pos_um[0] != b.pos_um[0]) diffs.push_back("pos_um.x");
    if (a.pos_um[1] != b.pos_um[1]) diffs.push_back("pos_um.y");
    if (a.pos_um[2] != b.pos_um[2]) diffs.push_back("pos_um.z");
    if (!floatBitsEqual(a.rot_xyzw[0], b.rot_xyzw[0]) ||
        !floatBitsEqual(a.rot_xyzw[1], b.rot_xyzw[1]) ||
        !floatBitsEqual(a.rot_xyzw[2], b.rot_xyzw[2]) ||
        !floatBitsEqual(a.rot_xyzw[3], b.rot_xyzw[3])) {
        diffs.push_back("rot_xyzw");
    }
    if (a.vel_mm_s[0] != b.vel_mm_s[0] ||
        a.vel_mm_s[1] != b.vel_mm_s[1] ||
        a.vel_mm_s[2] != b.vel_mm_s[2]) {
        diffs.push_back("vel_mm_s");
    }
    if (a.health != b.health) diffs.push_back("health");
    if (a.max_health != b.max_health) diffs.push_back("max_health");
    if (a.status_bits != b.status_bits) diffs.push_back("status_bits");
    return diffs;
}

Json entityRecordToJson(const AeEntityObsRecord& r) {
    Json j = Json::object();
    j["entity_id"] = static_cast<int64_t>(r.entity_id);
    j["generation"] = static_cast<int64_t>(r.generation);
    j["flags"] = static_cast<int64_t>(r.flags);
    j["group_id"] = static_cast<int64_t>(r.group_id);
    j["state_code"] = static_cast<int64_t>(r.state_code);
    j["pos_um"] = Json(Json::Array{
        Json(r.pos_um[0]), Json(r.pos_um[1]), Json(r.pos_um[2])
    });
    j["pos_m"] = Json(Json::Array{
        Json(static_cast<double>(r.pos_um[0]) * 1e-6),
        Json(static_cast<double>(r.pos_um[1]) * 1e-6),
        Json(static_cast<double>(r.pos_um[2]) * 1e-6)
    });
    j["rot_xyzw"] = Json(Json::Array{
        Json(static_cast<double>(r.rot_xyzw[0])),
        Json(static_cast<double>(r.rot_xyzw[1])),
        Json(static_cast<double>(r.rot_xyzw[2])),
        Json(static_cast<double>(r.rot_xyzw[3]))
    });
    j["vel_mm_s"] = Json(Json::Array{
        Json(static_cast<int64_t>(r.vel_mm_s[0])),
        Json(static_cast<int64_t>(r.vel_mm_s[1])),
        Json(static_cast<int64_t>(r.vel_mm_s[2]))
    });
    j["health"] = static_cast<int64_t>(r.health);
    j["max_health"] = static_cast<int64_t>(r.max_health);
    j["status_bits"] = static_cast<int64_t>(r.status_bits);
    return j;
}

Json cmdResultToJson(const AeCommandResultV3& r) {
    Json j = Json::object();
    j["command_id"] = static_cast<int64_t>(r.command_id);
    j["status"] = static_cast<int64_t>(r.status);
    j["status_name"] = (r.status == AE_CMD_ACCEPTED) ? "ACCEPTED" : "REJECTED";
    j["reject_code"] = static_cast<int64_t>(r.reject_code);
    j["diag_field"] = safeFixedStr(r.diag_field, sizeof(r.diag_field));
    j["diag_msg"] = safeFixedStr(r.diag_msg, sizeof(r.diag_msg));
    return j;
}

Json audioEventToJson(const AeAudioEventV3& ev) {
    Json j = Json::object();
    j["sample_time"] = ev.sample_time;
    j["cause_event_id"] = ev.cause_event_id;
    j["cause_event_id_hex"] = hexU64(ev.cause_event_id);
    j["cue_id"] = static_cast<int64_t>(ev.cue_id);
    j["bus_id"] = static_cast<int64_t>(ev.bus_id);
    j["gain"] = static_cast<double>(ev.gain);
    j["pan"] = static_cast<double>(ev.pan);
    j["pitch"] = static_cast<double>(ev.pitch);
    j["flags"] = static_cast<int64_t>(ev.flags);
    j["world_pos"] = Json(Json::Array{
        Json(static_cast<double>(ev.world_pos[0])),
        Json(static_cast<double>(ev.world_pos[1])),
        Json(static_cast<double>(ev.world_pos[2]))
    });
    return j;
}

Json drawSnapToJson(const DrawCmdSnapshot& s) {
    Json j = Json::object();
    j["has_camera"] = static_cast<int64_t>(s.has_camera);
    j["instances_3d"] = static_cast<int64_t>(s.instances_3d);
    j["lights"] = static_cast<int64_t>(s.lights);
    j["rects_2d"] = static_cast<int64_t>(s.rects_2d);
    j["images_2d"] = static_cast<int64_t>(s.images_2d);
    j["texts_2d"] = static_cast<int64_t>(s.texts_2d);
    j["audio_events"] = static_cast<int64_t>(s.audio_events);
    j["digest_xxh3"] = hexU64(s.digest_xxh3);
    return j;
}

} // namespace

ForkSnapshotData loadForkSnapshotFile(const std::string& path) {
    const auto raw = readRegularFileOnce(path, false).bytes;
    if (raw.size() < 32u) {
        throw std::runtime_error("Snapshot file truncated (<32B): " + path);
    }

    // 1. Check V3SnapshotBlob binary format (magic == 0xAE535633 LE, 32-byte header)
    uint32_t magic = 0u;
    std::memcpy(&magic, raw.data(), sizeof(magic));
    constexpr uint32_t kV3SnapMagic = 0xAE535633u;
    if (magic == kV3SnapMagic) {
        uint32_t fmt_ver = 0u, schema_ver = 0u, pad0 = 0u;
        uint64_t tick = 0ULL, payload_xxh3 = 0ULL;
        std::memcpy(&fmt_ver,      raw.data() + 4u,  4u);
        std::memcpy(&schema_ver,   raw.data() + 8u,  4u);
        std::memcpy(&pad0,         raw.data() + 12u, 4u);
        std::memcpy(&tick,         raw.data() + 16u, 8u);
        std::memcpy(&payload_xxh3, raw.data() + 24u, 8u);
        (void)pad0;
        if (fmt_ver != 1u || raw.size() <= 32u) {
            throw std::runtime_error("Corrupt V3SnapshotBlob header in: " + path);
        }
        const uint8_t* pl = raw.data() + 32u;
        const size_t   pl_len = raw.size() - 32u;
        const uint64_t got = ae::core::xxh3_64(pl, pl_len, tick ^ 0x5633534E41505348ULL);
        if (got != payload_xxh3) {
            throw std::runtime_error("V3SnapshotBlob payload checksum mismatch in: " + path);
        }
        ForkSnapshotData out{};
        out.container_kind = "V3SnapshotBlob";
        out.schema_version = schema_ver;
        out.tick           = tick;
        out.state_hash_64  = payload_xxh3;
        out.payload.assign(pl, pl + pl_len);
        return out;
    }

    // 2. Canonical LSS2 / backward-compat LSS1 save container (.ses / .lss2)
    const ae::core::SaveParseResult pr = ae::core::parseSaveContainer(raw.data(), raw.size(), path);
    if (!pr.ok()) {
        throw std::runtime_error(std::string("Invalid snapshot container (") +
                                 ae::core::saveParseErrorCode(pr.error) + "): " + pr.message);
    }
    if (pr.data.host_checkpoint_binding_hash != 0ULL) {
        throw std::runtime_error(
            "CHECKPOINT_REQUIRED: snapshot '" + path +
            "' is bound to a companion host checkpoint (.hostcp); standalone LSS2 loading would drop queued paused commands");
    }
    ForkSnapshotData out{};
    out.container_kind    = (pr.data.container_format == ae::core::SaveContainerFormat::Lss2) ? "LSS2" : "LSS1";
    out.game_identity     = pr.data.game_identity;
    out.game_id_hash      = pr.data.game_id_hash;
    out.schema_version    = pr.data.schema_version;
    out.seed              = pr.data.seed;
    out.tick              = pr.data.tick;
    out.state_hash_64     = pr.data.state_hash_64;
    out.config_xxh3_64    = pr.data.config_xxh3_64;
    out.data_pack_xxh3_64 = pr.data.data_pack_xxh3_64;
    out.exec_state        = pr.data.exec_state;
    out.payload           = pr.data.payload;
    return out;
}

void analyzeDrawCmdDiff(const CapturedFrameCommandsV3& a,
                        const CapturedFrameCommandsV3& b,
                        DrawCmdDiffDetail& out_detail) {
    out_detail.camera_changed = false;
    out_detail.camera_diff_fields.clear();
    out_detail.first_diff_instance_idx = -1;
    out_detail.first_diff_instance_id  = 0u;
    out_detail.diff_fields.clear();
    out_detail.light_diff_idx = -1;
    out_detail.ui_diff_idx    = -1;

    // 1. Camera diff
    if (a.has_camera != b.has_camera) {
        out_detail.camera_changed = true;
        out_detail.camera_diff_fields.push_back("presence");
    } else if (a.has_camera && b.has_camera) {
        if (!floatArrayBitsEqual(a.camera.position, b.camera.position, 3u))
            out_detail.camera_diff_fields.push_back("position");
        if (!floatArrayBitsEqual(a.camera.target, b.camera.target, 3u))
            out_detail.camera_diff_fields.push_back("target");
        if (!floatArrayBitsEqual(a.camera.up, b.camera.up, 3u))
            out_detail.camera_diff_fields.push_back("up");
        if (!floatBitsEqual(a.camera.fov_y_deg, b.camera.fov_y_deg))
            out_detail.camera_diff_fields.push_back("fov_y_deg");
        if (!floatBitsEqual(a.camera.z_near, b.camera.z_near) || !floatBitsEqual(a.camera.z_far, b.camera.z_far))
            out_detail.camera_diff_fields.push_back("clip_planes");
        if (!floatBitsEqual(a.camera.aspect, b.camera.aspect))
            out_detail.camera_diff_fields.push_back("aspect");
        out_detail.camera_changed = !out_detail.camera_diff_fields.empty();
    }

    // 2. First divergent 3D instance + exact changed field names
    const size_t max_inst = std::max(a.instances.size(), b.instances.size());
    for (size_t i = 0; i < max_inst; ++i) {
        if (i >= a.instances.size() || i >= b.instances.size()) {
            out_detail.first_diff_instance_idx = static_cast<int64_t>(i);
            out_detail.first_diff_instance_id  = (i < a.instances.size())
                ? a.instances[i].instance_id : b.instances[i].instance_id;
            out_detail.diff_fields.push_back("instance_count");
            break;
        }
        const auto& ia = a.instances[i];
        const auto& ib = b.instances[i];
        std::vector<std::string> fields;
        if (!floatArrayBitsEqual(ia.transform, ib.transform, 16u))       fields.push_back("transform");
        if (!floatArrayBitsEqual(ia.prev_transform, ib.prev_transform, 16u)) fields.push_back("prev_transform");
        if (ia.material_id != ib.material_id)                            fields.push_back("material_id");
        if (ia.mesh_id != ib.mesh_id)                                    fields.push_back("mesh_id");
        if (ia.flags != ib.flags)                                        fields.push_back("flags");
        if (ia.instance_id != ib.instance_id)                            fields.push_back("instance_id");
        if (ia.skin_pose_offset != ib.skin_pose_offset)                  fields.push_back("skin_pose_offset");
        if (ia.generation != ib.generation)                              fields.push_back("generation");
        if (!fields.empty()) {
            out_detail.first_diff_instance_idx = static_cast<int64_t>(i);
            out_detail.first_diff_instance_id  = ia.instance_id;
            out_detail.diff_fields             = std::move(fields);
            break;
        }
    }

    // 3. First divergent light
    const size_t max_l = std::max(a.lights.size(), b.lights.size());
    for (size_t i = 0; i < max_l; ++i) {
        if (i >= a.lights.size() || i >= b.lights.size() ||
            std::memcmp(&a.lights[i], &b.lights[i], sizeof(AeFrameLightV3)) != 0) {
            out_detail.light_diff_idx = static_cast<int64_t>(i);
            break;
        }
    }

    // 4. First divergent 2D UI draw command (rects -> images -> texts)
    int64_t ui_cursor = 0;
    const size_t max_r = std::max(a.rects.size(), b.rects.size());
    for (size_t i = 0; i < max_r && out_detail.ui_diff_idx < 0; ++i, ++ui_cursor) {
        if (i >= a.rects.size() || i >= b.rects.size() ||
            std::memcmp(&a.rects[i], &b.rects[i], sizeof(AeFrame2DRectV3)) != 0) {
            out_detail.ui_diff_idx = ui_cursor;
            break;
        }
    }
    const size_t max_im = std::max(a.images.size(), b.images.size());
    for (size_t i = 0; i < max_im && out_detail.ui_diff_idx < 0; ++i, ++ui_cursor) {
        if (i >= a.images.size() || i >= b.images.size() ||
            std::memcmp(&a.images[i], &b.images[i], sizeof(AeFrame2DImageV3)) != 0) {
            out_detail.ui_diff_idx = ui_cursor;
            break;
        }
    }
    const size_t max_tx = std::max(a.texts.size(), b.texts.size());
    for (size_t i = 0; i < max_tx && out_detail.ui_diff_idx < 0; ++i, ++ui_cursor) {
        if (i >= a.texts.size() || i >= b.texts.size() ||
            std::memcmp(&a.texts[i].desc, &b.texts[i].desc, sizeof(AeFrame2DTextV3)) != 0 ||
            a.texts[i].utf8 != b.texts[i].utf8) {
            out_detail.ui_diff_idx = ui_cursor;
            break;
        }
    }
}

PixelDiffBbox computePixelDiffBbox(const FrameImage& before, const FrameImage& after,
                                   int64_t tick, const std::string& source) {
    PixelDiffBbox box{};
    box.compared = true;
    box.tick     = tick;
    box.source   = source;
    box.width    = std::max(before.width, after.width);
    box.height   = std::max(before.height, after.height);
    box.total_pixels = static_cast<uint64_t>(box.width) * static_cast<uint64_t>(box.height);

    if (before.width != after.width || before.height != after.height) {
        box.has_diff = true;
        box.x = 0;
        box.y = 0;
        box.w = box.width;
        box.h = box.height;
        box.changed_pixels = box.total_pixels;
        box.max_abs_diff = 255u;
        return box;
    }

    const uint32_t w = before.width;
    const uint32_t h = before.height;
    if (w == 0u || h == 0u || before.rgb.size() < size_t(w) * h * 3u || after.rgb.size() < size_t(w) * h * 3u) {
        box.compared = false;
        return box;
    }

    uint32_t min_x = w, min_y = h, max_x = 0, max_y = 0;
    const bool cmp_alpha = before.has_alpha && after.has_alpha &&
                           before.alpha.size() >= size_t(w) * h &&
                           after.alpha.size() >= size_t(w) * h;

    for (uint32_t py = 0; py < h; ++py) {
        for (uint32_t px = 0; px < w; ++px) {
            const size_t idx = size_t(py) * w + px;
            const size_t off = idx * 3u;
            uint32_t diff = 0u;
            for (size_t c = 0; c < 3u; ++c) {
                const int d = static_cast<int>(before.rgb[off + c]) - static_cast<int>(after.rgb[off + c]);
                const uint32_t ad = static_cast<uint32_t>(d < 0 ? -d : d);
                if (ad > diff) diff = ad;
            }
            if (cmp_alpha) {
                const int da = static_cast<int>(before.alpha[idx]) - static_cast<int>(after.alpha[idx]);
                const uint32_t ada = static_cast<uint32_t>(da < 0 ? -da : da);
                if (ada > diff) diff = ada;
            }
            if (diff > 0u) {
                ++box.changed_pixels;
                if (diff > box.max_abs_diff) box.max_abs_diff = diff;
                if (px < min_x) min_x = px;
                if (py < min_y) min_y = py;
                if (px > max_x) max_x = px;
                if (py > max_y) max_y = py;
            }
        }
    }

    if (box.changed_pixels > 0u) {
        box.has_diff = true;
        box.x = min_x;
        box.y = min_y;
        box.w = (max_x - min_x) + 1u;
        box.h = (max_y - min_y) + 1u;
    }
    return box;
}

DiffResult runCausalDiff(const GamePlugin& before, const GamePlugin& after, const DiffOptions& opts) {
    using Clock = std::chrono::steady_clock;
    const auto t0 = Clock::now();

    if (!before.loaded() || !after.loaded()) {
        throw std::runtime_error("runCausalDiff: both before and after plugins must be loaded");
    }

    const AeGameV3* api_a = before.v3Api();
    const AeGameV3* api_b = after.v3Api();
    const AeGameSpecV3& spec_a = before.v3Spec();
    const AeGameSpecV3& spec_b = after.v3Spec();

    // Load config and data_pack bytes
    std::vector<uint8_t> cfg_a = opts.config_bytes;
    std::vector<uint8_t> dp_a  = opts.data_pack_bytes;
    if (cfg_a.empty() && !opts.config_path.empty()) {
        cfg_a = readRegularFileOnce(opts.config_path, false).bytes;
    }
    if (dp_a.empty() && !opts.data_pack_path.empty()) {
        dp_a = readRegularFileOnce(opts.data_pack_path, false).bytes;
    }
    const std::vector<uint8_t>& cfg_b = opts.use_after_overrides ? opts.after_config_bytes : cfg_a;
    const std::vector<uint8_t>& dp_b  = opts.use_after_overrides ? opts.after_data_pack_bytes : dp_a;

    // Load tape A and optional tape B (or inline events)
    uint64_t seed_a = opts.seed;
    uint64_t seed_b = opts.seed;
    uint32_t ticks  = opts.ticks;
    AeHostSpeedV3 host_speed_a = ae_host_speed_v3_make(opts.speed_num, opts.speed_den);
    AeHostSpeedV3 host_speed_b = host_speed_a;

    bool has_tape_a = false;
    bool has_tape_b = false;

    InputTapeV3Data td_a{}, td_b{};
    if (!opts.tape_path.empty()) {
        readAnyInputTape(opts.tape_path, td_a);
        has_tape_a = true;
        if (!opts.has_explicit_seed) {
            seed_a = td_a.header.seed;
            seed_b = td_a.header.seed;
        }
        if (!opts.has_explicit_ticks) ticks = td_a.header.tick_count;
        if (!opts.has_explicit_speed && td_a.header.speed_den > 0u) {
            host_speed_a = ae_host_speed_v3_make(td_a.header.speed_num, td_a.header.speed_den);
            host_speed_b = host_speed_a;
        }
    } else if (!opts.inline_events.empty()) {
        has_tape_a = true;
    }

    if (!opts.tape_b_path.empty()) {
        readAnyInputTape(opts.tape_b_path, td_b);
        has_tape_b = true;
        if (!opts.has_explicit_seed) seed_b = td_b.header.seed;
        if (!opts.has_explicit_ticks) {
            ticks = has_tape_a ? std::max(ticks, td_b.header.tick_count) : td_b.header.tick_count;
        }
        if (!opts.has_explicit_speed && td_b.header.speed_den > 0u) {
            host_speed_b = ae_host_speed_v3_make(td_b.header.speed_num, td_b.header.speed_den);
        }
    } else if (!opts.inline_events_b.empty()) {
        has_tape_b = true;
    }

    // Require complete external frame pair if either frame path is given (A149).
    if (opts.before_frame_path.empty() != opts.after_frame_path.empty()) {
        throw std::runtime_error(
            "reify diff: --before-frame and --after-frame must both be provided together");
    }

    DiffResult res{};
    res.before_plugin   = opts.before_plugin_path.empty() ? before.path() : opts.before_plugin_path;
    res.after_plugin    = opts.after_plugin_path.empty() ? after.path() : opts.after_plugin_path;
    res.before_game_id  = std::string(spec_a.game_id);
    res.after_game_id   = std::string(spec_b.game_id);
    res.seed            = seed_a;
    res.ticks_requested = ticks;

    // External PNG / AERAW frames (if explicitly provided)
    const bool has_ext_frames = (!opts.before_frame_path.empty() && !opts.after_frame_path.empty());
    if (has_ext_frames) {
        FrameImage fa = loadAnyFrame(opts.before_frame_path);
        FrameImage fb = loadAnyFrame(opts.after_frame_path);
        res.pixel_diff_bbox = computePixelDiffBbox(fa, fb, -1, "external_frames");
    }

    const uint32_t ent_cap = std::max<uint32_t>(1u, std::max(spec_a.max_entities, spec_b.max_entities));
    std::vector<AeEntityObsRecord> ents_a(ent_cap), ents_b(ent_cap);

    auto computePluginStateHash = [](const GamePlugin& plugin, const void* stPtr) -> uint64_t {
        if (!stPtr) return 0ULL;
        const AeGameV3* api = plugin.v3Api();
        if (api && api->save_state) {
            thread_local std::vector<uint8_t> buf;
            uint32_t cap = std::max<uint32_t>(
                static_cast<uint32_t>(std::min<size_t>(plugin.stateBytes(), 1u << 26)) * 2u, 4096u);
            if (buf.size() < cap) buf.resize(cap);
            uint32_t out_len = 0u;
            int src = api->save_state(stPtr, buf.data(), static_cast<uint32_t>(buf.size()), &out_len);
            if (src == AE_V3_ERR_BUFFER_TOO_SMALL && out_len > buf.size()) {
                buf.resize(out_len);
                out_len = 0u;
                src = api->save_state(stPtr, buf.data(), static_cast<uint32_t>(buf.size()), &out_len);
            }
            if (src != AE_V3_OK || out_len > buf.size()) {
                throw std::runtime_error(
                    "reify diff: save_state() failed while computing state hash (rc=" +
                    std::to_string(src) + ")");
            }
            return ae::core::xxh3_64(buf.data(), out_len, 0ULL);
        }
        return ae::core::xxh3_64(stPtr, plugin.stateBytes(), 0ULL);
    };

    const uint32_t sample_hz = before.sampleHz();
    const uint32_t samples_per_tick = static_cast<uint32_t>(before.samplesPerTick());
    const bool do_pcm = opts.compare_audio_pcm &&
                        (api_a->synth_audio_block != nullptr || api_b->synth_audio_block != nullptr);

    const bool can_cpu_render = !has_ext_frames && opts.compare_cpu_frames &&
                                (api_a->render_cpu_frame != nullptr && api_b->render_cpu_frame != nullptr);
    const uint32_t rw = spec_a.render_width ? spec_a.render_width : 64u;
    const uint32_t rh = spec_a.render_height ? spec_a.render_height : 64u;
    const bool render_every_tick = can_cpu_render && opts.render_tick < 0 &&
                                   ticks <= 256u && (uint64_t(rw) * uint64_t(rh) <= 320ULL * 180ULL);
    if (has_ext_frames) {
        res.cpu_frame_sampling_policy = "external_frames";
    } else if (!can_cpu_render) {
        res.cpu_frame_sampling_policy = "disabled";
    } else if (opts.render_tick >= 0) {
        res.cpu_frame_sampling_policy = "explicit_render_tick";
    } else if (render_every_tick) {
        res.cpu_frame_sampling_policy = "every_tick";
    } else {
        res.cpu_frame_sampling_policy = "divergent_and_final_tick";
    }

    if (opts.snapshot_path.empty() && opts.render_tick >= 0 &&
        static_cast<uint64_t>(opts.render_tick) >= static_cast<uint64_t>(ticks)) {
        throw std::runtime_error(
            "reify diff: --render-tick (" + std::to_string(opts.render_tick) +
            ") out of executed tick range [0, " + std::to_string(ticks) + ")");
    }

    const ProbedRigSidecar rig_a = probeRigSidecar(before);
    const ProbedRigSidecar rig_b = probeRigSidecar(after);

    auto recordChannelAtTick = [&](uint64_t t, const std::string& ch) {
        if (!res.has_first_divergent_tick) {
            res.has_first_divergent_tick = true;
            res.first_divergent_tick = t;
            res.first_divergent_channels.push_back(ch);
        } else if (t == res.first_divergent_tick) {
            if (std::find(res.first_divergent_channels.begin(), res.first_divergent_channels.end(), ch) ==
                res.first_divergent_channels.end()) {
                res.first_divergent_channels.push_back(ch);
            }
        }
    };

    auto compareEntitiesAtTick = [&](uint64_t t, const void* st_a, const void* st_b) {
        if (res.entity_diff.has_diff) return;
        AeEntityObsHeader hdr_a{}, hdr_b{};
        const int ea_rc = before.extractEntitiesV3(st_a, &hdr_a, ents_a.data(), ent_cap);
        const int eb_rc = after.extractEntitiesV3(st_b, &hdr_b, ents_b.data(), ent_cap);
        if (ea_rc != AE_V3_OK || eb_rc != AE_V3_OK) {
            throw std::runtime_error(
                "reify diff: extract_entities() failed at tick " + std::to_string(t) +
                " (before_rc=" + std::to_string(ea_rc) + ", after_rc=" + std::to_string(eb_rc) + ")");
        }
        if (hdr_a.entity_count > ent_cap || hdr_b.entity_count > ent_cap) {
            throw std::runtime_error(
                "reify diff: extract_entities() count exceeded negotiated capacity at tick " + std::to_string(t));
        }
        {
            const uint32_t na = hdr_a.entity_count;
            const uint32_t nb = hdr_b.entity_count;
            std::map<uint32_t, const AeEntityObsRecord*> map_a, map_b;
            for (uint32_t i = 0; i < na; ++i) map_a[ents_a[i].entity_id] = &ents_a[i];
            for (uint32_t i = 0; i < nb; ++i) map_b[ents_b[i].entity_id] = &ents_b[i];

            auto ia = map_a.begin();
            auto ib = map_b.begin();
            while (ia != map_a.end() || ib != map_b.end()) {
                if (ia != map_a.end() && (ib == map_b.end() || ia->first < ib->first)) {
                    res.entity_diff.has_diff = true;
                    res.entity_diff.tick = t;
                    res.entity_diff.entity_id = ia->first;
                    res.entity_diff.present_before = true;
                    res.entity_diff.present_after = false;
                    res.entity_diff.before = *ia->second;
                    res.entity_diff.changed_fields = {"removed_entity"};
                    break;
                }
                if (ib != map_b.end() && (ia == map_a.end() || ib->first < ia->first)) {
                    res.entity_diff.has_diff = true;
                    res.entity_diff.tick = t;
                    res.entity_diff.entity_id = ib->first;
                    res.entity_diff.present_before = false;
                    res.entity_diff.present_after = true;
                    res.entity_diff.after = *ib->second;
                    res.entity_diff.changed_fields = {"added_entity"};
                    break;
                }
                auto fields = compareEntityRecords(*ia->second, *ib->second);
                if (!fields.empty()) {
                    res.entity_diff.has_diff = true;
                    res.entity_diff.tick = t;
                    res.entity_diff.entity_id = ia->first;
                    res.entity_diff.present_before = true;
                    res.entity_diff.present_after = true;
                    res.entity_diff.before = *ia->second;
                    res.entity_diff.after = *ib->second;
                    res.entity_diff.changed_fields = std::move(fields);
                    break;
                }
                ++ia;
                ++ib;
            }
            if (res.entity_diff.has_diff) {
                recordChannelAtTick(t, "entity");
            }
        }
    };

    auto compareCommandVectorsAtTick = [&](uint64_t t,
                                           const std::vector<AeCommandResultV3>& ca,
                                           const std::vector<AeCommandResultV3>& cb) {
        if (res.command_diff.has_diff) return;
        const size_t max_rc = std::max(ca.size(), cb.size());
        for (size_t i = 0; i < max_rc; ++i) {
            const bool pa = (i < ca.size());
            const bool pb = (i < cb.size());
            if (!pa || !pb || !commandResultsEqual(ca[i], cb[i])) {
                res.command_diff.has_diff = true;
                res.command_diff.tick = t;
                res.command_diff.present_before = pa;
                res.command_diff.present_after = pb;
                if (pa) res.command_diff.before = ca[i];
                if (pb) res.command_diff.after = cb[i];
                res.command_diff.command_id = pa ? ca[i].command_id : cb[i].command_id;
                recordChannelAtTick(t, "command_result");
                break;
            }
        }
    };

    auto compareTickChannels = [&](uint64_t t,
                                   const void* st_a, const void* pv_a,
                                   const void* st_b, const void* pv_b,
                                   const AeStepSummaryV3& sum_a, const AeStepSummaryV3& sum_b,
                                   const std::vector<AeCommandResultV3>& cmds_a,
                                   const std::vector<AeCommandResultV3>& cmds_b,
                                   const std::vector<AeHudSlotV2>& huds_a,
                                   const std::vector<AeHudSlotV2>& huds_b,
                                   const std::vector<AeContactEventV2>& cts_a,
                                   const std::vector<AeContactEventV2>& cts_b,
                                   const std::vector<AeAudioEventV3>& auds_a,
                                   const std::vector<AeAudioEventV3>& auds_b,
                                   const std::vector<float>& pcm_a,
                                   const std::vector<float>& pcm_b) {
        // --- Channel 1: Full AeStepSummaryV3 + full serialized save_state raw-byte hash ---
        const bool summary_diff = (std::memcmp(&sum_a, &sum_b, sizeof(AeStepSummaryV3)) != 0);
        const uint64_t raw_hash_a = computePluginStateHash(before, st_a);
        const uint64_t raw_hash_b = computePluginStateHash(after, st_b);
        const bool raw_state_diff = (raw_hash_a != raw_hash_b);
        if (summary_diff || raw_state_diff) {
            if (!res.state_hash_diverged) {
                res.state_hash_diverged = true;
                res.state_hash_diff_tick = t;
                res.before_first_summary = sum_a;
                res.after_first_summary  = sum_b;
                if (!summary_diff && raw_state_diff) {
                    res.before_first_summary.state_hash_64 = raw_hash_a;
                    res.after_first_summary.state_hash_64  = raw_hash_b;
                }
            }
            if (summary_diff) recordChannelAtTick(t, "state_hash");
            if (raw_state_diff) recordChannelAtTick(t, "state_bytes");
        }

        // --- Channel 2: Entity array ---
        compareEntitiesAtTick(t, st_a, st_b);

        // --- Channel 3: Command acceptance/rejection results ---
        compareCommandVectorsAtTick(t, cmds_a, cmds_b);

        // --- Channel 4 & 6a: Step events (audio/contacts/HUD) + build_frame draw commands ---
        DrawCmdSnapshot dsnap_a{}, dsnap_b{};
        if (opts.compare_draw_cmds) {
            DiffFrameCollector col_a, col_b;
            AeFrameRecorderV3 rec_a = col_a.makeRecorder();
            AeFrameRecorderV3 rec_b = col_b.makeRecorder();
            if (api_a->build_frame) {
                const int bfa = before.buildFrameV3(st_a, pv_a, 1.0, &rec_a, &col_a);
                if (bfa != AE_V3_OK) {
                    throw std::runtime_error(
                        "reify diff: before build_frame() failed at tick " + std::to_string(t) +
                        " (rc=" + std::to_string(bfa) + ")");
                }
            }
            if (api_b->build_frame) {
                const int bfb = after.buildFrameV3(st_b, pv_b, 1.0, &rec_b, &col_b);
                if (bfb != AE_V3_OK) {
                    throw std::runtime_error(
                        "reify diff: after build_frame() failed at tick " + std::to_string(t) +
                        " (rc=" + std::to_string(bfb) + ")");
                }
            }
            dsnap_a = col_a.finalize();
            dsnap_b = col_b.finalize();
            if (!res.draw_cmd_diff.has_diff && !drawSnapshotsEqual(dsnap_a, dsnap_b)) {
                res.draw_cmd_diff.has_diff = true;
                res.draw_cmd_diff.tick = t;
                res.draw_cmd_diff.before = dsnap_a;
                res.draw_cmd_diff.after  = dsnap_b;
                analyzeDrawCmdDiff(col_a.frame, col_b.frame, res.draw_cmd_diff);
                recordChannelAtTick(t, "draw_cmds");
            }
            if (rig_a.present || rig_b.present) {
                const RigPoseSnapshot rsnap_a = captureRigPoseSnapshot(rig_a, st_a, pv_a, 1.0);
                const RigPoseSnapshot rsnap_b = captureRigPoseSnapshot(rig_b, st_b, pv_b, 1.0);
                if (!res.rig_pose_diff.has_diff && !rigPoseSnapshotsEqual(rsnap_a, rsnap_b)) {
                    res.rig_pose_diff.has_diff = true;
                    res.rig_pose_diff.tick     = t;
                    res.rig_pose_diff.before   = rsnap_a;
                    res.rig_pose_diff.after    = rsnap_b;
                    recordChannelAtTick(t, "rig_pose");
                }
            }
            if (opts.capture_render_frames) {
                const bool is_target =
                    (opts.render_tick >= 0 && static_cast<int64_t>(t) == opts.render_tick) ||
                    (opts.render_tick < 0 && res.has_first_divergent_tick && t == res.first_divergent_tick && !res.has_captured_render_frames) ||
                    (opts.render_tick < 0 && !res.has_captured_render_frames && t + 1u == ticks);
                if (is_target) {
                    res.effective_render_tick      = t;
                    res.has_captured_render_frames = true;
                    res.before_render_frame        = std::move(col_a.frame);
                    res.after_render_frame         = std::move(col_b.frame);
                    if (st_a && before.stateBytes() > 0u) {
                        res.before_render_state.assign(
                            static_cast<const uint8_t*>(st_a),
                            static_cast<const uint8_t*>(st_a) + before.stateBytes());
                    }
                    if (pv_a && before.stateBytes() > 0u) {
                        res.before_render_prev_state.assign(
                            static_cast<const uint8_t*>(pv_a),
                            static_cast<const uint8_t*>(pv_a) + before.stateBytes());
                    }
                    if (st_b && after.stateBytes() > 0u) {
                        res.after_render_state.assign(
                            static_cast<const uint8_t*>(st_b),
                            static_cast<const uint8_t*>(st_b) + after.stateBytes());
                    }
                    if (pv_b && after.stateBytes() > 0u) {
                        res.after_render_prev_state.assign(
                            static_cast<const uint8_t*>(pv_b),
                            static_cast<const uint8_t*>(pv_b) + after.stateBytes());
                    }
                }
            }
        }

        if (!res.event_diff.has_diff) {
            std::vector<AeAudioEventV3> all_a = auds_a;
            std::vector<AeAudioEventV3> all_b = auds_b;
            if (all_a.empty() && !dsnap_a.captured_audio.empty()) all_a = dsnap_a.captured_audio;
            if (all_b.empty() && !dsnap_b.captured_audio.empty()) all_b = dsnap_b.captured_audio;

            const size_t max_ac = std::max(all_a.size(), all_b.size());
            for (size_t i = 0; i < max_ac; ++i) {
                const bool pa = (i < all_a.size());
                const bool pb = (i < all_b.size());
                if (!pa || !pb || !audioEventsEqual(all_a[i], all_b[i])) {
                    res.event_diff.has_diff = true;
                    res.event_diff.tick = t;
                    res.event_diff.kind = "audio_event";
                    res.event_diff.before_count = static_cast<uint32_t>(all_a.size());
                    res.event_diff.after_count  = static_cast<uint32_t>(all_b.size());
                    res.event_diff.first_index  = static_cast<uint32_t>(i);
                    res.event_diff.has_audio_before = pa;
                    res.event_diff.has_audio_after  = pb;
                    if (pa) {
                        res.event_diff.before_audio = all_a[i];
                        res.event_diff.before_cause_event_id = all_a[i].cause_event_id;
                    }
                    if (pb) {
                        res.event_diff.after_audio = all_b[i];
                        res.event_diff.after_cause_event_id = all_b[i].cause_event_id;
                    }
                    res.event_diff.cause_event_id = pb
                        ? (all_b[i].cause_event_id ? all_b[i].cause_event_id : res.event_diff.before_cause_event_id)
                        : res.event_diff.before_cause_event_id;
                    recordChannelAtTick(t, "event");
                    break;
                }
            }
            if (!res.event_diff.has_diff) {
                if (cts_a.size() != cts_b.size() ||
                    (!cts_a.empty() && std::memcmp(cts_a.data(), cts_b.data(),
                                                   cts_a.size() * sizeof(AeContactEventV2)) != 0)) {
                    res.event_diff.has_diff = true;
                    res.event_diff.tick = t;
                    res.event_diff.kind = "contact_event";
                    res.event_diff.before_count = static_cast<uint32_t>(cts_a.size());
                    res.event_diff.after_count  = static_cast<uint32_t>(cts_b.size());
                    recordChannelAtTick(t, "event");
                } else if (huds_a.size() != huds_b.size() ||
                           (!huds_a.empty() && std::memcmp(huds_a.data(), huds_b.data(),
                                                           huds_a.size() * sizeof(AeHudSlotV2)) != 0)) {
                    res.event_diff.has_diff = true;
                    res.event_diff.tick = t;
                    res.event_diff.kind = "hud_slot";
                    res.event_diff.before_count = static_cast<uint32_t>(huds_a.size());
                    res.event_diff.after_count  = static_cast<uint32_t>(huds_b.size());
                    recordChannelAtTick(t, "event");
                }
            }
        }

        // --- Channel 5: Audio reference PCM ---
        if (do_pcm) {
            const uint64_t start_sample = static_cast<uint64_t>(t) * samples_per_tick;
            const size_t min_frames = std::min(pcm_a.size(), pcm_b.size()) / 2u;
            res.total_pcm_frames += samples_per_tick;
            for (size_t f = 0; f < min_frames; ++f) {
                for (uint32_t ch = 0; ch < 2u; ++ch) {
                    const float sa = pcm_a[f * 2u + ch];
                    const float sb = pcm_b[f * 2u + ch];
                    if (!floatBitsEqual(sa, sb)) {
                        const double ad = std::fabs(static_cast<double>(sa) - static_cast<double>(sb));
                        if (!res.audio_pcm_diff.has_diff) {
                            res.audio_pcm_diff.has_diff      = true;
                            res.audio_pcm_diff.tick          = t;
                            res.audio_pcm_diff.sample_index  = start_sample + f;
                            res.audio_pcm_diff.local_frame   = static_cast<uint32_t>(f);
                            res.audio_pcm_diff.channel       = ch;
                            res.audio_pcm_diff.before_sample = sa;
                            res.audio_pcm_diff.after_sample  = sb;
                            res.audio_pcm_diff.max_abs_diff  = ad;
                            recordChannelAtTick(t, "audio_pcm");
                        } else if (ad > res.audio_pcm_diff.max_abs_diff) {
                            res.audio_pcm_diff.max_abs_diff = ad;
                        }
                    }
                }
            }
        }

        // --- Channel 6b: CPU-ref Pixel diff bbox ---
        if (can_cpu_render && !res.pixel_diff_bbox.has_diff) {
            const bool should_render_now =
                render_every_tick ||
                (opts.render_tick >= 0 && static_cast<int64_t>(t) == opts.render_tick) ||
                (opts.render_tick < 0 && res.has_first_divergent_tick && t == res.first_divergent_tick) ||
                (opts.render_tick < 0 && t + 1u == ticks);
            if (should_render_now) {
                FrameImage fa, fb;
                fa.width = rw; fa.height = rh;
                fb.width = rw; fb.height = rh;
                AeRenderTelemetry ta{}, tb{};
                const AeRenderSourceKind sa = before.renderCpuFrameV3(st_a, rw, rh, fa.rgb, nullptr, nullptr, &ta);
                const AeRenderSourceKind sb = after.renderCpuFrameV3(st_b, rw, rh, fb.rgb, nullptr, nullptr, &tb);
                if (sa == AE_RENDER_SOURCE_UNOBSERVED || sb == AE_RENDER_SOURCE_UNOBSERVED) {
                    throw std::runtime_error(
                        "reify diff: render_cpu_frame() returned UNOBSERVED at tick " + std::to_string(t));
                }
                {
                    ++res.cpu_frames_compared;
                    PixelDiffBbox box = computePixelDiffBbox(fa, fb, static_cast<int64_t>(t), "cpu_ref");
                    res.pixel_diff_bbox = box;
                    if (box.has_diff) {
                        recordChannelAtTick(t, "pixels");
                    }
                }
            }
        }
    };

    if (!opts.snapshot_path.empty()) {
        // Mid-tick snapshot fork mode (S9/S10): restore snapshot at tick T, run W ticks in 2 parallel threads.
        const ForkSnapshotData snap = loadForkSnapshotFile(opts.snapshot_path);
        const uint64_t start_tick = snap.tick;
        const uint32_t win_ticks = (opts.fork_window_ticks > 0u)
            ? opts.fork_window_ticks
            : (opts.has_explicit_ticks ? opts.ticks : 60u);
        res.forked_from_snapshot = true;
        res.fork_from_tick       = start_tick;
        res.snapshot_format      = snap.container_kind;
        res.ticks_requested      = win_ticks;
        res.cpu_frame_sampling_policy = has_ext_frames ? "external_frames" : "disabled";

        // Validate LSS1/LSS2 source save metadata against baseline (and after unless explicit overrides) (A146).
        // Exact parity with StepperV3::loadSaveFileAtomic: compare via ae::core::computeSaveGameIdHash so
        // canonical LSS2 "<game_id> <version>" identities match plugin game_id while rejecting foreign saves.
        if (snap.container_kind != "V3SnapshotBlob") {
            const uint64_t actual_cfg_a = cfg_a.empty() ? 0ULL
                : ae::core::xxh3_64(cfg_a.data(), cfg_a.size(), 0ULL);
            const uint64_t actual_dp_a = dp_a.empty() ? 0ULL
                : ae::core::xxh3_64(dp_a.data(), dp_a.size(), 0ULL);
            auto saveMatchesGameId = [&](const std::string& plugin_gid) -> bool {
                const uint64_t expected_hash = ae::core::computeSaveGameIdHash(plugin_gid);
                if (expected_hash == 0ULL) return false;
                if (snap.game_id_hash == 0ULL && snap.game_identity.empty()) return false;
                if (snap.game_id_hash != 0ULL && snap.game_id_hash != expected_hash) return false;
                if (!snap.game_identity.empty() &&
                    ae::core::computeSaveGameIdHash(snap.game_identity) != expected_hash) {
                    return false;
                }
                return true;
            };
            if (!saveMatchesGameId(res.before_game_id)) {
                throw std::runtime_error(
                    "SAVE_GAME_ID_MISMATCH: snapshot game_identity '" + snap.game_identity +
                    "' does not match before plugin game_id '" + res.before_game_id + "'");
            }
            if (!opts.use_after_overrides && !saveMatchesGameId(res.after_game_id)) {
                throw std::runtime_error(
                    "SAVE_GAME_ID_MISMATCH: snapshot game_identity '" + snap.game_identity +
                    "' does not match after plugin game_id '" + res.after_game_id + "'");
            }
            if (snap.config_xxh3_64 != actual_cfg_a) {
                throw std::runtime_error(
                    "SAVE_CONFIG_HASH_MISMATCH: snapshot config hash " + hexU64(snap.config_xxh3_64) +
                    " does not match baseline config hash " + hexU64(actual_cfg_a));
            }
            if (snap.data_pack_xxh3_64 != actual_dp_a) {
                throw std::runtime_error(
                    "SAVE_DATA_PACK_HASH_MISMATCH: snapshot data_pack hash " + hexU64(snap.data_pack_xxh3_64) +
                    " does not match baseline data_pack hash " + hexU64(actual_dp_a));
            }
            // Preserve genuine seed == 0 for LSS1/LSS2 saves when caller did not override seed.
            if (!opts.has_explicit_seed) {
                seed_a = snap.seed;
                seed_b = snap.seed;
                res.seed = snap.seed;
            }
        } else if (!opts.has_explicit_seed && snap.seed != 0ULL) {
            seed_a = snap.seed;
            seed_b = snap.seed;
            res.seed = snap.seed;
        }

        // Validate explicit --render-tick strictly in absolute window coordinates [start_tick, start_tick + win_ticks) (A149).
        if (opts.render_tick >= 0) {
            const uint64_t rt = static_cast<uint64_t>(opts.render_tick);
            const bool valid_rt = (win_ticks == 0u)
                ? (rt == start_tick)
                : (rt >= start_tick && rt < start_tick + static_cast<uint64_t>(win_ticks));
            if (!valid_rt) {
                throw std::runtime_error(
                    "reify diff: --render-tick (" + std::to_string(opts.render_tick) +
                    ") out of snapshot window range [" + std::to_string(start_tick) + ", " +
                    std::to_string(start_tick + static_cast<uint64_t>(win_ticks)) + ")");
            }
        }

        // Partition optional tape events into per-window buckets [start_tick .. start_tick + win_ticks],
        // and reconstruct the canonical host speed active at start_tick from prior host-control records (A147).
        auto buildWindowBuckets = [&](bool has_t, bool from_file, const InputTapeV3Data& td,
                                      const std::vector<AeInputEventV3>& in_evs,
                                      const std::vector<uint8_t>& in_pl,
                                      const AeHostSpeedV3& base_speed,
                                      AeHostSpeedV3& out_speed_at_start,
                                      std::vector<std::vector<AeInputEventV3>>& out_buckets,
                                      std::vector<AeInputEventV3>& out_trailing,
                                      const std::vector<uint8_t>*& out_payload) {
            out_speed_at_start = base_speed;
            out_buckets.assign(win_ticks, {});
            out_trailing.clear();
            out_payload = nullptr;
            if (!has_t) return;
            const auto& evs = from_file ? td.events : in_evs;
            out_payload     = from_file ? &td.payload_bytes : &in_pl;
            for (const auto& ev : evs) {
                if (ev.tick < start_tick) {
                    if (ev.source == ae::core::kTapeSourceHostControl &&
                        ev.action == ae::core::kTapeHostActionSpeed) {
                        if (ev.v[0] < 0 || ev.v[1] <= 0 ||
                            ev.v[0] > static_cast<int64_t>(std::numeric_limits<uint32_t>::max()) ||
                            ev.v[1] > static_cast<int64_t>(std::numeric_limits<uint32_t>::max())) {
                            throw std::runtime_error("reify diff: invalid host speed control record in tape before snapshot tick");
                        }
                        out_speed_at_start = ae_host_speed_v3_make(
                            static_cast<uint32_t>(ev.v[0]), static_cast<uint32_t>(ev.v[1]));
                    }
                } else if (ev.tick < start_tick + win_ticks) {
                    out_buckets[static_cast<size_t>(ev.tick - start_tick)].push_back(ev);
                } else if (ev.tick == start_tick + win_ticks) {
                    out_trailing.push_back(ev);
                }
            }
        };

        AeHostSpeedV3 win_speed_a = host_speed_a;
        AeHostSpeedV3 win_speed_b = host_speed_b;
        std::vector<std::vector<AeInputEventV3>> buckets_a, buckets_b;
        std::vector<AeInputEventV3> trailing_a, trailing_b;
        const std::vector<uint8_t>* pl_a = nullptr;
        const std::vector<uint8_t>* pl_b = nullptr;
        buildWindowBuckets(has_tape_a, !opts.tape_path.empty(), td_a, opts.inline_events, opts.inline_payload,
                           host_speed_a, win_speed_a, buckets_a, trailing_a, pl_a);
        if (has_tape_b) {
            buildWindowBuckets(true, !opts.tape_b_path.empty(), td_b, opts.inline_events_b, opts.inline_payload_b,
                               host_speed_b, win_speed_b, buckets_b, trailing_b, pl_b);
        } else {
            win_speed_b = win_speed_a;
            buckets_b   = buckets_a;
            trailing_b  = trailing_a;
            pl_b        = pl_a;
        }

        struct BranchTickRec {
            bool                          advanced = false;
            AeStepSummaryV3               summary{};
            uint64_t                      saved_state_hash = 0ULL;
            std::vector<AeCommandResultV3> cmds;
            std::vector<AeHudSlotV2>       huds;
            std::vector<AeContactEventV2>  contacts;
            std::vector<AeAudioEventV3>    audio_events;
            std::vector<AeEntityObsRecord> entities;
            DrawCmdSnapshot                draw_snap{};
            CapturedFrameCommandsV3        draw_frame{};
            RigPoseSnapshot                rig_snap{};
            std::vector<uint8_t>           state_bytes;
            std::vector<uint8_t>           prev_state_bytes;
            std::vector<float>             pcm;
        };
        struct BranchOutput {
            std::vector<BranchTickRec> ticks;
            uint32_t                   ticks_executed = 0u;
            bool                       paused = false;
            std::vector<AeCommandResultV3> trailing_cmds;
            bool                       snapshot_frame_captured = false;
            DrawCmdSnapshot            snapshot_draw_snap{};
            CapturedFrameCommandsV3    snapshot_frame{};
            RigPoseSnapshot            snapshot_rig_snap{};
            std::vector<uint8_t>       snapshot_state_bytes;
            std::vector<uint8_t>       snapshot_prev_state_bytes;
            uint64_t                   initial_state_hash = 0ULL;
            uint64_t                   final_state_hash = 0ULL;
            uint64_t                   final_saved_state_hash = 0ULL;
            std::string                state_chain_sha256;
            std::string                pcm_sha256;
            std::exception_ptr         err;
        };

        auto runBranch = [&](const GamePlugin& plugin,
                             uint64_t b_seed,
                             const std::vector<uint8_t>& b_cfg,
                             const std::vector<uint8_t>& b_dp,
                             const AeHostSpeedV3& b_speed,
                             bool has_t,
                             const std::vector<std::vector<AeInputEventV3>>& b_buckets,
                             const std::vector<AeInputEventV3>& b_trailing,
                             const std::vector<uint8_t>* b_pl,
                             BranchOutput& out) {
            try {
                const AeGameV3* api = plugin.v3Api();
                AlignedStateBuffer state(plugin.stateBytes(), plugin.stateAlign());
                AlignedStateBuffer prev(plugin.stateBytes(), plugin.stateAlign());
                const int c_rc = plugin.createV3(
                    b_seed,
                    b_cfg.empty() ? nullptr : b_cfg.data(), static_cast<uint32_t>(b_cfg.size()),
                    b_dp.empty() ? nullptr : b_dp.data(), static_cast<uint32_t>(b_dp.size()),
                    state.data());
                if (c_rc != AE_V3_OK) {
                    throw std::runtime_error("fork-diff create_v3 failed (" +
                                             plugin.formatLastError(c_rc, state.data()) + ")");
                }
                const int l_rc = plugin.loadOrMigrateV3Atomic(
                    state.data(), snap.schema_version,
                    snap.payload.data(), static_cast<uint32_t>(snap.payload.size()));
                if (l_rc != AE_V3_OK) {
                    plugin.destroyV3(state.data());
                    throw std::runtime_error("fork-diff loadOrMigrateV3Atomic failed (rc=" +
                                             std::to_string(l_rc) + ")");
                }
                std::memcpy(prev.data(), state.data(), plugin.stateBytes());
                out.initial_state_hash     = computePluginStateHash(plugin, state.data());
                out.final_state_hash       = out.initial_state_hash;
                out.final_saved_state_hash = out.initial_state_hash;

                out.ticks.resize(win_ticks);
                Sha256 chain_sha, pcm_sha;
                std::vector<AeEntityObsRecord> ent_scratch(ent_cap);
                AeHudSlotV2 hud_buf[AE_ABI_HUD_SLOTS]{};
                AeContactEventV2 ct_buf[AE_ABI_MAX_CONTACTS]{};
                AeAudioEventV3 aud_buf[AE_ABI_MAX_AUDIO_EVENTS]{};
                AeHostSpeedV3 cur_speed = b_speed;
                out.paused = (cur_speed.speed_num == 0u);
                bool finished = (snap.exec_state == AE_EXEC_FINISHED);

                auto checkNoInputsAfterFinish = [&](uint32_t from_w, uint64_t fin_tick) {
                    if (!has_t) return;
                    auto isExecutable = [](const AeInputEventV3& ev) -> bool {
                        return !(ev.source == ae::core::kTapeSourceHostControl &&
                                 ev.action == ae::core::kTapeHostActionSpeed);
                    };
                    for (uint32_t w2 = from_w; w2 < win_ticks; ++w2) {
                        for (const auto& ev : b_buckets[w2]) {
                            if (isExecutable(ev)) {
                                throw std::runtime_error(
                                    "INPUT_AFTER_FINISH: fork-diff executable input at tick " +
                                    std::to_string(start_tick + w2) +
                                    " after AE_EXEC_FINISHED at tick " + std::to_string(fin_tick));
                            }
                        }
                    }
                    for (const auto& ev : b_trailing) {
                        if (isExecutable(ev)) {
                            throw std::runtime_error(
                                "INPUT_AFTER_FINISH: fork-diff executable input at trailing tick " +
                                std::to_string(start_tick + win_ticks) +
                                " after AE_EXEC_FINISHED at tick " + std::to_string(fin_tick));
                        }
                    }
                };

                struct QueuedPausedEv {
                    AeInputEventV3       ev{};
                    std::vector<uint8_t> payload;
                };
                std::vector<QueuedPausedEv> paused_queue;

                auto dispatchPausedOrControl = [&](const AeInputEventV3& ev,
                                                   std::vector<AeCommandResultV3>& out_cmd_res,
                                                   std::vector<AeInputEventV3>* out_live_evs) {
                    if (ev.source == ae::core::kTapeSourceHostControl &&
                        ev.action == ae::core::kTapeHostActionSpeed) {
                        if (ev.v[0] < 0 || ev.v[1] <= 0 ||
                            ev.v[0] > static_cast<int64_t>(std::numeric_limits<uint32_t>::max()) ||
                            ev.v[1] > static_cast<int64_t>(std::numeric_limits<uint32_t>::max())) {
                            throw std::runtime_error("fork-diff invalid host speed control record in tape");
                        }
                        cur_speed = ae_host_speed_v3_make(
                            static_cast<uint32_t>(ev.v[0]), static_cast<uint32_t>(ev.v[1]));
                        out.paused = (cur_speed.speed_num == 0u);
                        return;
                    }
                    const size_t pl_total = b_pl ? b_pl->size() : 0u;
                    const uint64_t end_off = static_cast<uint64_t>(ev.payload_offset) +
                                             static_cast<uint64_t>(ev.payload_len);
                    if (ev.payload_len > 0u && (!b_pl || end_off > static_cast<uint64_t>(pl_total))) {
                        throw std::runtime_error("fork-diff tape payload slice out of bounds");
                    }
                    if ((ev.flags & ae::core::kTapeFlagWhilePaused) != 0u) {
                        AeInputEventV3 norm = ev;
                        norm.flags &= ~ae::core::kTapeFlagWhilePaused;
                        norm.payload_offset = 0u;
                        const uint8_t* slice_ptr = (norm.payload_len > 0u && b_pl)
                            ? (b_pl->data() + ev.payload_offset) : nullptr;
                        if (api->apply_paused_command) {
                            AeCommandResultV3 pr{};
                            const int prc = api->apply_paused_command(
                                state.data(), &norm, slice_ptr, &pr);
                            if (prc != AE_V3_OK) {
                                throw std::runtime_error("fork-diff apply_paused_command failed (rc=" +
                                                         std::to_string(prc) + ")");
                            }
                            out_cmd_res.push_back(pr);
                            out.final_saved_state_hash = computePluginStateHash(plugin, state.data());
                            out.final_state_hash       = out.final_saved_state_hash;
                        } else {
                            QueuedPausedEv q{};
                            q.ev = norm;
                            if (slice_ptr && norm.payload_len > 0u) {
                                q.payload.assign(slice_ptr, slice_ptr + norm.payload_len);
                            }
                            paused_queue.push_back(std::move(q));
                        }
                        return;
                    }
                    if (out_live_evs) {
                        out_live_evs->push_back(ev);
                    }
                };

                try {
                    const ProbedRigSidecar b_rig = probeRigSidecar(plugin);
                    if (finished) {
                        checkNoInputsAfterFinish(0u, start_tick);
                    }
                    for (uint32_t w = 0; !finished && w < win_ticks; ++w) {
                        const uint64_t abs_t = start_tick + w;
                        std::memcpy(prev.data(), state.data(), plugin.stateBytes());

                        auto& tr = out.ticks[w];
                        std::vector<AeInputEventV3> live_evs;
                        if (has_t) {
                            for (const auto& ev : b_buckets[w]) {
                                dispatchPausedOrControl(ev, tr.cmds, &live_evs);
                            }
                        } else if (cur_speed.speed_num > 0u && api->bot_policy) {
                            AeInputEventV3 bev{};
                            api->bot_policy(state.data(), 0u, &bev);
                            bev.tick       = abs_t;
                            bev.command_id = static_cast<uint32_t>(abs_t + 1ULL);
                            live_evs.push_back(bev);
                        }

                        if (cur_speed.speed_num == 0u) {
                            tr.advanced = false;
                            out.paused = true;
                            break;
                        }

                        // Build merged step batch: queued paused events first, then live events with rebased payloads.
                        std::vector<AeInputEventV3> evs_this_tick;
                        std::vector<uint8_t> merged_pl;
                        evs_this_tick.reserve(paused_queue.size() + live_evs.size());
                        for (auto& q : paused_queue) {
                            AeInputEventV3 e = q.ev;
                            e.tick = abs_t;
                            e.payload_offset = static_cast<uint32_t>(merged_pl.size());
                            e.payload_len = static_cast<uint32_t>(q.payload.size());
                            merged_pl.insert(merged_pl.end(), q.payload.begin(), q.payload.end());
                            evs_this_tick.push_back(e);
                        }
                        paused_queue.clear();
                        for (const auto& le : live_evs) {
                            AeInputEventV3 e = le;
                            if (e.payload_len > 0u && b_pl) {
                                e.payload_offset = static_cast<uint32_t>(merged_pl.size());
                                merged_pl.insert(merged_pl.end(),
                                                 b_pl->data() + le.payload_offset,
                                                 b_pl->data() + le.payload_offset + le.payload_len);
                            } else {
                                e.payload_offset = 0u;
                                e.payload_len = 0u;
                            }
                            evs_this_tick.push_back(e);
                        }

                        uint32_t cmd_cap = std::max<uint32_t>(1u, static_cast<uint32_t>(evs_this_tick.size()));
                        std::vector<AeCommandResultV3> step_cmds(cmd_cap);
                        uint32_t cmd_cnt = cmd_cap;
                        const int s_rc = plugin.stepV3(
                            state.data(),
                            evs_this_tick.empty() ? nullptr : evs_this_tick.data(),
                            static_cast<uint32_t>(evs_this_tick.size()),
                            merged_pl.empty() ? nullptr : merged_pl.data(),
                            static_cast<uint32_t>(merged_pl.size()),
                            &cur_speed, &tr.summary, step_cmds.data(), &cmd_cnt);
                        if (s_rc != AE_V3_OK) {
                            throw std::runtime_error("fork-diff step_v3 failed at tick " + std::to_string(abs_t) +
                                                     " (" + plugin.formatLastError(s_rc, state.data()) + ")");
                        }
                        if (cmd_cnt > cmd_cap) {
                            throw std::runtime_error("fork-diff step_v3 returned cmd_cnt > capacity at tick " +
                                                     std::to_string(abs_t));
                        }
                        step_cmds.resize(cmd_cnt);
                        tr.cmds.insert(tr.cmds.end(), step_cmds.begin(), step_cmds.end());
                        tr.advanced = true;
                        ++out.ticks_executed;
                        chain_sha.update(&tr.summary, sizeof(tr.summary));
                        tr.saved_state_hash        = computePluginStateHash(plugin, state.data());
                        out.final_state_hash       = tr.summary.state_hash_64;
                        out.final_saved_state_hash = tr.saved_state_hash;

                        uint32_t hc = AE_ABI_HUD_SLOTS, cc = AE_ABI_MAX_CONTACTS, ac = AE_ABI_MAX_AUDIO_EVENTS;
                        std::memset(hud_buf, 0, sizeof(hud_buf));
                        if (api->extract_step_events) {
                            const int ex_rc = api->extract_step_events(
                                state.data(), hud_buf, &hc, ct_buf, &cc, aud_buf, &ac);
                            if (ex_rc != AE_V3_OK || hc > AE_ABI_HUD_SLOTS ||
                                cc > AE_ABI_MAX_CONTACTS || ac > AE_ABI_MAX_AUDIO_EVENTS) {
                                throw std::runtime_error("fork-diff extract_step_events failed at tick " +
                                                         std::to_string(abs_t));
                            }
                            tr.huds.assign(hud_buf, hud_buf + hc);
                            tr.contacts.assign(ct_buf, ct_buf + cc);
                            tr.audio_events.assign(aud_buf, aud_buf + ac);
                        }

                        AeEntityObsHeader ehdr{};
                        const int ee_rc = plugin.extractEntitiesV3(state.data(), &ehdr, ent_scratch.data(), ent_cap);
                        if (ee_rc != AE_V3_OK || ehdr.entity_count > ent_cap) {
                            throw std::runtime_error("fork-diff extract_entities failed at tick " +
                                                     std::to_string(abs_t));
                        }
                        tr.entities.assign(ent_scratch.data(), ent_scratch.data() + ehdr.entity_count);

                        if (opts.compare_draw_cmds || opts.capture_render_frames) {
                            DiffFrameCollector col;
                            col.retain_commands = true;
                            AeFrameRecorderV3 rec = col.makeRecorder();
                            if (api->build_frame) {
                                const int bf_rc = plugin.buildFrameV3(state.data(), prev.data(), 1.0, &rec, &col);
                                if (bf_rc != AE_V3_OK) {
                                    throw std::runtime_error("fork-diff build_frame failed at tick " +
                                                             std::to_string(abs_t));
                                }
                            }
                            tr.draw_snap  = col.finalize();
                            tr.draw_frame = std::move(col.frame);
                            if (b_rig.present) {
                                tr.rig_snap = captureRigPoseSnapshot(b_rig, state.data(), prev.data(), 1.0);
                            }
                            if (opts.capture_render_frames && (b_rig.present || rig_a.present || rig_b.present)) {
                                tr.state_bytes.assign(
                                    static_cast<const uint8_t*>(state.data()),
                                    static_cast<const uint8_t*>(state.data()) + plugin.stateBytes());
                                tr.prev_state_bytes.assign(
                                    static_cast<const uint8_t*>(prev.data()),
                                    static_cast<const uint8_t*>(prev.data()) + plugin.stateBytes());
                            }
                        }

                        if (do_pcm) {
                            tr.pcm.assign(size_t(samples_per_tick) * 2u, 0.0f);
                            if (api->synth_audio_block) {
                                const int au_rc = api->synth_audio_block(
                                    state.data(), abs_t * samples_per_tick,
                                    samples_per_tick, sample_hz, tr.pcm.data());
                                if (au_rc != AE_V3_OK) {
                                    throw std::runtime_error("fork-diff synth_audio_block failed at tick " +
                                                             std::to_string(abs_t));
                                }
                            }
                            pcm_sha.update(tr.pcm.data(), tr.pcm.size() * sizeof(float));
                        }

                        if (tr.summary.exec_state == AE_EXEC_FINISHED) {
                            finished = true;
                            checkNoInputsAfterFinish(w + 1u, tr.summary.tick);
                            break;
                        }
                    }

                    // Trailing boundary host controls and paused commands at tick == start_tick + win_ticks
                    // Gate on out.ticks_executed == win_ticks (matching CanonicalTapeStepperV3::applyTrailingBoundary):
                    // runs for win_ticks == 0 even when starting paused at 0/1, and skips when win_ticks > 0 pauses early.
                    if (!finished && out.ticks_executed == win_ticks && has_t && !b_trailing.empty()) {
                        for (const auto& ev : b_trailing) {
                            dispatchPausedOrControl(ev, out.trailing_cmds, nullptr);
                        }
                    }

                    // Capture snapshot-tick frame / draw commands / rig pose whenever 0 ticks executed
                    // (win_ticks == 0, AE_EXEC_FINISHED snapshot, or immediate 0/1 pause), after any tick-0
                    // trailing boundary paused commands so captured frames reflect the final snapshot state.
                    if (out.ticks_executed == 0u && (opts.capture_render_frames || opts.compare_draw_cmds)) {
                        if (api->build_frame) {
                            DiffFrameCollector col;
                            col.retain_commands = true;
                            AeFrameRecorderV3 rec = col.makeRecorder();
                            const int bfrc = plugin.buildFrameV3(state.data(), prev.data(), 1.0, &rec, &col);
                            if (bfrc != AE_V3_OK) {
                                throw std::runtime_error("fork-diff build_frame failed at snapshot tick (rc=" +
                                                         std::to_string(bfrc) + ")");
                            }
                            out.snapshot_draw_snap      = col.finalize();
                            out.snapshot_frame          = std::move(col.frame);
                            out.snapshot_frame_captured = true;
                            if (opts.capture_render_frames) {
                                out.snapshot_state_bytes.assign(
                                    static_cast<const uint8_t*>(state.data()),
                                    static_cast<const uint8_t*>(state.data()) + plugin.stateBytes());
                                out.snapshot_prev_state_bytes.assign(
                                    static_cast<const uint8_t*>(prev.data()),
                                    static_cast<const uint8_t*>(prev.data()) + plugin.stateBytes());
                            }
                        }
                        if (b_rig.present) {
                            out.snapshot_rig_snap = captureRigPoseSnapshot(b_rig, state.data(), prev.data(), 1.0);
                        }
                    }
                } catch (...) {
                    plugin.destroyV3(state.data());
                    throw;
                }
                plugin.destroyV3(state.data());

                const auto cd = chain_sha.finalBytes();
                out.state_chain_sha256 = Sha256::toHex(cd.data());
                if (do_pcm) {
                    const auto pd = pcm_sha.finalBytes();
                    out.pcm_sha256 = Sha256::toHex(pd.data());
                }
            } catch (...) {
                out.err = std::current_exception();
            }
        };

        BranchOutput out_a{}, out_b{};
        if (opts.parallel_fork) {
            std::thread th_b([&]() {
                runBranch(after, seed_b, cfg_b, dp_b, win_speed_b,
                          has_tape_a || has_tape_b, buckets_b, trailing_b, pl_b, out_b);
            });
            runBranch(before, seed_a, cfg_a, dp_a, win_speed_a,
                      has_tape_a, buckets_a, trailing_a, pl_a, out_a);
            th_b.join();
        } else {
            runBranch(before, seed_a, cfg_a, dp_a, win_speed_a,
                      has_tape_a, buckets_a, trailing_a, pl_a, out_a);
            runBranch(after, seed_b, cfg_b, dp_b, win_speed_b,
                      has_tape_a || has_tape_b, buckets_b, trailing_b, pl_b, out_b);
        }
        if (out_a.err) std::rethrow_exception(out_a.err);
        if (out_b.err) std::rethrow_exception(out_b.err);

        res.ticks_executed            = std::min(out_a.ticks_executed, out_b.ticks_executed);
        res.paused_before             = out_a.paused;
        res.paused_after              = out_b.paused;
        res.initial_state_hash_before = out_a.initial_state_hash;
        res.initial_state_hash_after  = out_b.initial_state_hash;
        res.final_state_hash_before   = out_a.final_state_hash;
        res.final_state_hash_after    = out_b.final_state_hash;
        res.state_chain_before_sha256 = out_a.state_chain_sha256;
        res.state_chain_after_sha256  = out_b.state_chain_sha256;
        res.pcm_before_sha256         = out_a.pcm_sha256;
        res.pcm_after_sha256          = out_b.pcm_sha256;

        if (res.initial_state_hash_before != res.initial_state_hash_after) {
            res.state_hash_diverged                = true;
            res.state_hash_diff_tick               = start_tick;
            res.before_first_summary.tick          = start_tick;
            res.before_first_summary.state_hash_64 = res.initial_state_hash_before;
            res.after_first_summary.tick           = start_tick;
            res.after_first_summary.state_hash_64  = res.initial_state_hash_after;
            recordChannelAtTick(start_tick, "state_hash");
        }

        // Deterministic sequential comparison across [start_tick .. start_tick + win_ticks)
        for (uint32_t w = 0; w < win_ticks; ++w) {
            const uint64_t abs_t = start_tick + w;
            const auto& ta = out_a.ticks[w];
            const auto& tb = out_b.ticks[w];
            if (!ta.advanced || !tb.advanced) {
                compareCommandVectorsAtTick(abs_t, ta.cmds, tb.cmds);
                if (ta.advanced != tb.advanced) {
                    if (!res.state_hash_diverged) {
                        res.state_hash_diverged  = true;
                        res.state_hash_diff_tick = abs_t;
                        res.before_first_summary = ta.summary;
                        res.after_first_summary  = tb.summary;
                    }
                    recordChannelAtTick(abs_t, "state_hash");
                }
                break;
            }

            const bool summary_diff   = (std::memcmp(&ta.summary, &tb.summary, sizeof(AeStepSummaryV3)) != 0);
            const bool raw_state_diff = (ta.saved_state_hash != tb.saved_state_hash);
            if (summary_diff || raw_state_diff) {
                if (!res.state_hash_diverged) {
                    res.state_hash_diverged  = true;
                    res.state_hash_diff_tick = abs_t;
                    res.before_first_summary = ta.summary;
                    res.after_first_summary  = tb.summary;
                    if (!summary_diff && raw_state_diff) {
                        res.before_first_summary.state_hash_64 = ta.saved_state_hash;
                        res.after_first_summary.state_hash_64  = tb.saved_state_hash;
                    }
                }
                if (summary_diff) recordChannelAtTick(abs_t, "state_hash");
                if (raw_state_diff) recordChannelAtTick(abs_t, "state_bytes");
            }

            if (!res.entity_diff.has_diff) {
                std::map<uint32_t, const AeEntityObsRecord*> map_a, map_b;
                for (const auto& e : ta.entities) map_a[e.entity_id] = &e;
                for (const auto& e : tb.entities) map_b[e.entity_id] = &e;
                auto ia = map_a.begin(), ib = map_b.begin();
                while (ia != map_a.end() || ib != map_b.end()) {
                    if (ia != map_a.end() && (ib == map_b.end() || ia->first < ib->first)) {
                        res.entity_diff.has_diff = true;
                        res.entity_diff.tick = abs_t;
                        res.entity_diff.entity_id = ia->first;
                        res.entity_diff.present_before = true;
                        res.entity_diff.before = *ia->second;
                        res.entity_diff.changed_fields = {"removed_entity"};
                        break;
                    }
                    if (ib != map_b.end() && (ia == map_a.end() || ib->first < ia->first)) {
                        res.entity_diff.has_diff = true;
                        res.entity_diff.tick = abs_t;
                        res.entity_diff.entity_id = ib->first;
                        res.entity_diff.present_after = true;
                        res.entity_diff.after = *ib->second;
                        res.entity_diff.changed_fields = {"added_entity"};
                        break;
                    }
                    auto fields = compareEntityRecords(*ia->second, *ib->second);
                    if (!fields.empty()) {
                        res.entity_diff.has_diff = true;
                        res.entity_diff.tick = abs_t;
                        res.entity_diff.entity_id = ia->first;
                        res.entity_diff.present_before = true;
                        res.entity_diff.present_after  = true;
                        res.entity_diff.before = *ia->second;
                        res.entity_diff.after  = *ib->second;
                        res.entity_diff.changed_fields = std::move(fields);
                        break;
                    }
                    ++ia; ++ib;
                }
                if (res.entity_diff.has_diff) recordChannelAtTick(abs_t, "entity");
            }

            compareCommandVectorsAtTick(abs_t, ta.cmds, tb.cmds);

            if (opts.compare_draw_cmds && !res.draw_cmd_diff.has_diff &&
                !drawSnapshotsEqual(ta.draw_snap, tb.draw_snap)) {
                res.draw_cmd_diff.has_diff = true;
                res.draw_cmd_diff.tick     = abs_t;
                res.draw_cmd_diff.before   = ta.draw_snap;
                res.draw_cmd_diff.after    = tb.draw_snap;
                analyzeDrawCmdDiff(ta.draw_frame, tb.draw_frame, res.draw_cmd_diff);
                recordChannelAtTick(abs_t, "draw_cmds");
            }
            if ((rig_a.present || rig_b.present) && !res.rig_pose_diff.has_diff &&
                !rigPoseSnapshotsEqual(ta.rig_snap, tb.rig_snap)) {
                res.rig_pose_diff.has_diff = true;
                res.rig_pose_diff.tick     = abs_t;
                res.rig_pose_diff.before   = ta.rig_snap;
                res.rig_pose_diff.after    = tb.rig_snap;
                recordChannelAtTick(abs_t, "rig_pose");
            }

            if (!res.event_diff.has_diff) {
                const auto& all_a = !ta.audio_events.empty() ? ta.audio_events : ta.draw_snap.captured_audio;
                const auto& all_b = !tb.audio_events.empty() ? tb.audio_events : tb.draw_snap.captured_audio;
                const size_t max_ac = std::max(all_a.size(), all_b.size());
                for (size_t i = 0; i < max_ac; ++i) {
                    const bool pa = (i < all_a.size()), pb = (i < all_b.size());
                    if (!pa || !pb || !audioEventsEqual(all_a[i], all_b[i])) {
                        res.event_diff.has_diff = true;
                        res.event_diff.tick = abs_t;
                        res.event_diff.kind = "audio_event";
                        res.event_diff.before_count = static_cast<uint32_t>(all_a.size());
                        res.event_diff.after_count  = static_cast<uint32_t>(all_b.size());
                        res.event_diff.first_index  = static_cast<uint32_t>(i);
                        res.event_diff.has_audio_before = pa;
                        res.event_diff.has_audio_after  = pb;
                        if (pa) { res.event_diff.before_audio = all_a[i]; res.event_diff.before_cause_event_id = all_a[i].cause_event_id; }
                        if (pb) { res.event_diff.after_audio  = all_b[i]; res.event_diff.after_cause_event_id  = all_b[i].cause_event_id; }
                        res.event_diff.cause_event_id = pb
                            ? (all_b[i].cause_event_id ? all_b[i].cause_event_id : res.event_diff.before_cause_event_id)
                            : res.event_diff.before_cause_event_id;
                        recordChannelAtTick(abs_t, "event");
                        break;
                    }
                }
            }

            if (do_pcm) {
                const uint64_t start_sample = abs_t * samples_per_tick;
                const size_t min_frames = std::min(ta.pcm.size(), tb.pcm.size()) / 2u;
                res.total_pcm_frames += samples_per_tick;
                for (size_t f = 0; f < min_frames; ++f) {
                    for (uint32_t ch = 0; ch < 2u; ++ch) {
                        const float sa = ta.pcm[f * 2u + ch];
                        const float sb = tb.pcm[f * 2u + ch];
                        if (!floatBitsEqual(sa, sb)) {
                            const double ad = std::fabs(static_cast<double>(sa) - static_cast<double>(sb));
                            if (!res.audio_pcm_diff.has_diff) {
                                res.audio_pcm_diff.has_diff      = true;
                                res.audio_pcm_diff.tick          = abs_t;
                                res.audio_pcm_diff.sample_index  = start_sample + f;
                                res.audio_pcm_diff.local_frame   = static_cast<uint32_t>(f);
                                res.audio_pcm_diff.channel       = ch;
                                res.audio_pcm_diff.before_sample = sa;
                                res.audio_pcm_diff.after_sample  = sb;
                                res.audio_pcm_diff.max_abs_diff  = ad;
                                recordChannelAtTick(abs_t, "audio_pcm");
                            } else if (ad > res.audio_pcm_diff.max_abs_diff) {
                                res.audio_pcm_diff.max_abs_diff = ad;
                            }
                        }
                    }
                }
            }
        }

        compareCommandVectorsAtTick(start_tick + win_ticks, out_a.trailing_cmds, out_b.trailing_cmds);

        if (out_a.ticks_executed == 0u && out_b.ticks_executed == 0u &&
            opts.compare_draw_cmds && !res.draw_cmd_diff.has_diff &&
            (out_a.snapshot_frame_captured || out_b.snapshot_frame_captured) &&
            (out_a.snapshot_frame_captured != out_b.snapshot_frame_captured ||
             !drawSnapshotsEqual(out_a.snapshot_draw_snap, out_b.snapshot_draw_snap))) {
            res.draw_cmd_diff.has_diff = true;
            res.draw_cmd_diff.tick     = start_tick;
            res.draw_cmd_diff.before   = out_a.snapshot_draw_snap;
            res.draw_cmd_diff.after    = out_b.snapshot_draw_snap;
            analyzeDrawCmdDiff(out_a.snapshot_frame, out_b.snapshot_frame, res.draw_cmd_diff);
            recordChannelAtTick(start_tick, "draw_cmds");
        }

        if (out_a.ticks_executed == 0u && out_b.ticks_executed == 0u &&
            (rig_a.present || rig_b.present) && !res.rig_pose_diff.has_diff &&
            !rigPoseSnapshotsEqual(out_a.snapshot_rig_snap, out_b.snapshot_rig_snap)) {
            res.rig_pose_diff.has_diff = true;
            res.rig_pose_diff.tick     = start_tick;
            res.rig_pose_diff.before   = out_a.snapshot_rig_snap;
            res.rig_pose_diff.after    = out_b.snapshot_rig_snap;
            recordChannelAtTick(start_tick, "rig_pose");
        }

        if (opts.capture_render_frames && res.ticks_executed == 0u) {
            if (out_a.snapshot_frame_captured && out_b.snapshot_frame_captured) {
                res.effective_render_tick      = start_tick;
                res.has_captured_render_frames = true;
                res.before_render_frame        = std::move(out_a.snapshot_frame);
                res.after_render_frame         = std::move(out_b.snapshot_frame);
                res.before_render_state        = std::move(out_a.snapshot_state_bytes);
                res.before_render_prev_state   = std::move(out_a.snapshot_prev_state_bytes);
                res.after_render_state         = std::move(out_b.snapshot_state_bytes);
                res.after_render_prev_state    = std::move(out_b.snapshot_prev_state_bytes);
            }
        } else if (opts.capture_render_frames && res.ticks_executed > 0u) {
            const uint32_t exec_w = res.ticks_executed;
            uint32_t pick_w = exec_w - 1u;
            if (opts.render_tick >= 0) {
                const uint64_t rt = static_cast<uint64_t>(opts.render_tick);
                if (rt < start_tick || rt >= start_tick + exec_w) {
                    throw std::runtime_error(
                        "reify diff: --render-tick (" + std::to_string(opts.render_tick) +
                        ") was not reached in snapshot window (executed [" +
                        std::to_string(start_tick) + ", " + std::to_string(start_tick + exec_w) + "))");
                }
                pick_w = static_cast<uint32_t>(rt - start_tick);
            } else if (res.draw_cmd_diff.has_diff &&
                       res.draw_cmd_diff.tick >= start_tick &&
                       res.draw_cmd_diff.tick < start_tick + exec_w) {
                pick_w = static_cast<uint32_t>(res.draw_cmd_diff.tick - start_tick);
            } else if (res.rig_pose_diff.has_diff &&
                       res.rig_pose_diff.tick >= start_tick &&
                       res.rig_pose_diff.tick < start_tick + exec_w) {
                pick_w = static_cast<uint32_t>(res.rig_pose_diff.tick - start_tick);
            } else if (res.has_first_divergent_tick &&
                       res.first_divergent_tick >= start_tick &&
                       res.first_divergent_tick < start_tick + exec_w) {
                pick_w = static_cast<uint32_t>(res.first_divergent_tick - start_tick);
            }
            res.effective_render_tick      = start_tick + pick_w;
            res.has_captured_render_frames = true;
            res.before_render_frame        = std::move(out_a.ticks[pick_w].draw_frame);
            res.after_render_frame         = std::move(out_b.ticks[pick_w].draw_frame);
            res.before_render_state        = std::move(out_a.ticks[pick_w].state_bytes);
            res.before_render_prev_state   = std::move(out_a.ticks[pick_w].prev_state_bytes);
            res.after_render_state         = std::move(out_b.ticks[pick_w].state_bytes);
            res.after_render_prev_state    = std::move(out_b.ticks[pick_w].prev_state_bytes);
        }
    } else if (has_tape_a || has_tape_b) {
        // Canonical V3 tape runner path (unified header/clock checks, 0x paused start, speed transitions,
        // paused commands, multi-event per-tick batches, and trailing paused boundary commands).
        auto makeView = [&](bool fromFile, const InputTapeV3Data& td,
                            const std::vector<AeInputEventV3>& inEvs,
                            const std::vector<uint8_t>& inPl,
                            uint64_t sd, const AeHostSpeedV3& sp) {
            ae::core::CanonicalTapeViewV3 v{};
            if (fromFile) {
                v.header        = td.header;
                if (opts.has_explicit_speed) {
                    v.header.speed_num = sp.speed_num;
                    v.header.speed_den = sp.speed_den ? sp.speed_den : 1u;
                }
                v.events        = td.events.empty() ? nullptr : td.events.data();
                v.event_count   = td.events.size();
                v.payload_bytes = td.payload_bytes.empty() ? nullptr : td.payload_bytes.data();
                v.payload_size  = td.payload_bytes.size();
                v.is_legacy_v1  = td.is_legacy_v1;
            } else {
                std::memcpy(v.header.magic, AE_INPUT_TAPE_V3_MAGIC, 8);
                v.header.version    = AE_INPUT_TAPE_V3_VERSION;
                v.header.seed       = sd;
                v.header.tick_count = ticks;
                v.header.speed_num  = sp.speed_num;
                v.header.speed_den  = sp.speed_den ? sp.speed_den : 1u;
                v.events            = inEvs.empty() ? nullptr : inEvs.data();
                v.event_count       = inEvs.size();
                v.payload_bytes     = inPl.empty() ? nullptr : inPl.data();
                v.payload_size      = inPl.size();
                v.is_legacy_v1      = false;
            }
            return v;
        };

        const bool file_a = !opts.tape_path.empty();
        const bool file_b = !opts.tape_b_path.empty();
        const ae::core::CanonicalTapeViewV3 view_a = makeView(
            file_a, td_a, opts.inline_events, opts.inline_payload, seed_a, host_speed_a);
        const ae::core::CanonicalTapeViewV3 view_b = has_tape_b
            ? makeView(file_b, td_b, opts.inline_events_b, opts.inline_payload_b, seed_b, host_speed_b)
            : view_a;

        ae::core::CanonicalStepperOptionsV3 sopts_a{};
        sopts_a.validate_header                     = file_a;
        sopts_a.header_opts.is_legacy_v1            = view_a.is_legacy_v1;
        sopts_a.header_opts.tape_label              = "tape-a";
        sopts_a.header_opts.enforce_config_datapack = true;
        sopts_a.has_seed_override                   = opts.has_explicit_seed;
        sopts_a.seed_override                       = seed_a;
        sopts_a.has_tick_limit                      = true;
        sopts_a.tick_limit                          = ticks;
        sopts_a.extract_step_events                 = true;
        sopts_a.synth_audio                         = do_pcm;

        const bool cross_plugin_shared_tape = (!has_tape_b && res.before_game_id != res.after_game_id);
        if (cross_plugin_shared_tape && file_a && !view_a.is_legacy_v1 &&
            view_a.header.tick_hz != 0u && view_a.header.tick_hz != after.tickHz()) {
            throw std::runtime_error(
                "TICK_HZ_MISMATCH: tape-a tick_hz (" + std::to_string(view_a.header.tick_hz) +
                ") does not match after plugin tick_hz (" + std::to_string(after.tickHz()) + ")");
        }

        ae::core::CanonicalStepperOptionsV3 sopts_b{};
        sopts_b.validate_header                     = has_tape_b ? file_b : file_a;
        sopts_b.header_opts.is_legacy_v1            = view_b.is_legacy_v1;
        sopts_b.header_opts.tape_label              = has_tape_b ? "tape-b" : "tape-a";
        sopts_b.header_opts.enforce_identity_and_hz = !cross_plugin_shared_tape;
        sopts_b.header_opts.enforce_config_datapack = !opts.use_after_overrides;
        sopts_b.has_seed_override                   = opts.has_explicit_seed;
        sopts_b.seed_override                       = seed_b;
        sopts_b.has_tick_limit                      = true;
        sopts_b.tick_limit                          = ticks;
        sopts_b.extract_step_events                 = true;
        sopts_b.synth_audio                         = do_pcm;

        ae::core::CanonicalTapeStepperV3 stepper_a, stepper_b;
        if (const auto err_a = stepper_a.init(
                api_a, spec_a, view_a,
                cfg_a.empty() ? nullptr : cfg_a.data(), cfg_a.size(),
                dp_a.empty() ? nullptr : dp_a.data(), dp_a.size(),
                sopts_a); !err_a.ok) {
            throw std::runtime_error(err_a.formatted());
        }
        if (const auto err_b = stepper_b.init(
                api_b, spec_b, view_b,
                cfg_b.empty() ? nullptr : cfg_b.data(), cfg_b.size(),
                dp_b.empty() ? nullptr : dp_b.data(), dp_b.size(),
                sopts_b); !err_b.ok) {
            throw std::runtime_error(err_b.formatted());
        }

        res.initial_state_hash_before = stepper_a.finalStateHash();
        res.initial_state_hash_after  = stepper_b.finalStateHash();
        const uint64_t init_raw_a     = stepper_a.initialRawSaveHash();
        const uint64_t init_raw_b     = stepper_b.initialRawSaveHash();
        const bool init_hash_diff     = (res.initial_state_hash_before != res.initial_state_hash_after);
        const bool init_raw_diff      = (init_raw_a != init_raw_b);
        if (init_hash_diff || init_raw_diff) {
            res.state_hash_diverged  = true;
            res.state_hash_diff_tick = 0ULL;
            res.before_first_summary = stepper_a.lastSummary();
            res.after_first_summary  = stepper_b.lastSummary();
            if (!init_hash_diff && init_raw_diff) {
                res.before_first_summary.state_hash_64 = init_raw_a;
                res.after_first_summary.state_hash_64  = init_raw_b;
            }
            if (init_hash_diff) recordChannelAtTick(0ULL, "state_hash");
            if (init_raw_diff) recordChannelAtTick(0ULL, "state_bytes");
        }

        for (uint32_t t = 0; t < ticks; ++t) {
            ae::core::CanonicalStepOutputV3 step_a{}, step_b{};
            if (const auto sa = stepper_a.stepNextTick(step_a); !sa.ok) {
                throw std::runtime_error("reify diff: " + sa.formatted());
            }
            if (const auto sb = stepper_b.stepNextTick(step_b); !sb.ok) {
                throw std::runtime_error("reify diff: " + sb.formatted());
            }
            if (!step_a.advanced || !step_b.advanced) {
                compareCommandVectorsAtTick(t, step_a.paused_cmd_results, step_b.paused_cmd_results);
                if (!step_a.paused_cmd_results.empty() || !step_b.paused_cmd_results.empty()) {
                    compareEntitiesAtTick(t, stepper_a.state(), stepper_b.state());
                }
                if (step_a.advanced != step_b.advanced) {
                    if (!res.state_hash_diverged) {
                        res.state_hash_diverged  = true;
                        res.state_hash_diff_tick = t;
                        res.before_first_summary = step_a.summary;
                        res.after_first_summary  = step_b.summary;
                    }
                    recordChannelAtTick(t, "state_hash");
                }
                break;
            }
            ++res.ticks_executed;

            std::vector<AeCommandResultV3> all_cmd_a = step_a.paused_cmd_results;
            all_cmd_a.insert(all_cmd_a.end(), step_a.step_cmd_results.begin(), step_a.step_cmd_results.end());
            std::vector<AeCommandResultV3> all_cmd_b = step_b.paused_cmd_results;
            all_cmd_b.insert(all_cmd_b.end(), step_b.step_cmd_results.begin(), step_b.step_cmd_results.end());

            compareTickChannels(t,
                                stepper_a.state(), stepper_a.prevState(),
                                stepper_b.state(), stepper_b.prevState(),
                                step_a.summary, step_b.summary,
                                all_cmd_a, all_cmd_b,
                                step_a.hud_slots, step_b.hud_slots,
                                step_a.contacts, step_b.contacts,
                                step_a.audio_events, step_b.audio_events,
                                step_a.audio_pcm, step_b.audio_pcm);
        }

        // Trailing boundary paused commands (tick == totalTicks) & final boundary state hash parity
        ae::core::CanonicalTrailingOutputV3 trail_a{}, trail_b{};
        if (const auto ta = stepper_a.applyTrailingBoundary(&trail_a); !ta.ok) {
            throw std::runtime_error("reify diff: " + ta.formatted());
        }
        if (const auto tb = stepper_b.applyTrailingBoundary(&trail_b); !tb.ok) {
            throw std::runtime_error("reify diff: " + tb.formatted());
        }
        compareCommandVectorsAtTick(ticks, trail_a.paused_cmd_results, trail_b.paused_cmd_results);
        if (!trail_a.paused_cmd_results.empty() || !trail_b.paused_cmd_results.empty()) {
            compareEntitiesAtTick(ticks, stepper_a.state(), stepper_b.state());
        }

        const ae::core::CanonicalTapeResultV3 ra = stepper_a.finishResult();
        const ae::core::CanonicalTapeResultV3 rb = stepper_b.finishResult();
        res.paused_before             = ra.paused;
        res.paused_after              = rb.paused;
        res.final_state_hash_before   = ra.final_state_hash;
        res.final_state_hash_after    = rb.final_state_hash;
        res.state_chain_before_sha256 = ra.state_chain_sha256;
        res.state_chain_after_sha256  = rb.state_chain_sha256;
        if (do_pcm) {
            res.pcm_before_sha256 = ra.reference_pcm_sha256;
            res.pcm_after_sha256  = rb.reference_pcm_sha256;
        }
        const uint64_t final_raw_a = computePluginStateHash(before, stepper_a.state());
        const uint64_t final_raw_b = computePluginStateHash(after, stepper_b.state());
        if ((res.final_state_hash_before != res.final_state_hash_after || final_raw_a != final_raw_b) &&
            !res.state_hash_diverged) {
            res.state_hash_diverged  = true;
            res.state_hash_diff_tick = ticks;
            res.before_first_summary = ra.last_summary;
            res.before_first_summary.state_hash_64 =
                (res.final_state_hash_before != res.final_state_hash_after) ? ra.final_state_hash : final_raw_a;
            res.after_first_summary  = rb.last_summary;
            res.after_first_summary.state_hash_64  =
                (res.final_state_hash_before != res.final_state_hash_after) ? rb.final_state_hash : final_raw_b;
            if (res.final_state_hash_before != res.final_state_hash_after) {
                recordChannelAtTick(ticks, "state_hash");
            }
            if (final_raw_a != final_raw_b) {
                recordChannelAtTick(ticks, "state_bytes");
            }
        }
    } else {
        // Pure bot-policy diff mode (no tape or inline events)
        AlignedStateBuffer state_a(before.stateBytes(), before.stateAlign());
        AlignedStateBuffer state_b(after.stateBytes(), after.stateAlign());
        AlignedStateBuffer prev_a(before.stateBytes(), before.stateAlign());
        AlignedStateBuffer prev_b(after.stateBytes(), after.stateAlign());

        const int ca_rc = before.createV3(seed_a,
                                          cfg_a.empty() ? nullptr : cfg_a.data(), static_cast<uint32_t>(cfg_a.size()),
                                          dp_a.empty() ? nullptr : dp_a.data(), static_cast<uint32_t>(dp_a.size()),
                                          state_a.data());
        if (ca_rc != AE_V3_OK) {
            throw std::runtime_error("reify diff: before plugin create_v3() failed (" +
                                     before.formatLastError(ca_rc, state_a.data()) + ")");
        }
        const int cb_rc = after.createV3(seed_b,
                                         cfg_b.empty() ? nullptr : cfg_b.data(), static_cast<uint32_t>(cfg_b.size()),
                                         dp_b.empty() ? nullptr : dp_b.data(), static_cast<uint32_t>(dp_b.size()),
                                         state_b.data());
        if (cb_rc != AE_V3_OK) {
            before.destroyV3(state_a.data());
            throw std::runtime_error("reify diff: after plugin create_v3() failed (" +
                                     after.formatLastError(cb_rc, state_b.data()) + ")");
        }
        std::memcpy(prev_a.data(), state_a.data(), before.stateBytes());
        std::memcpy(prev_b.data(), state_b.data(), after.stateBytes());

        res.initial_state_hash_before = computePluginStateHash(before, state_a.data());
        res.initial_state_hash_after  = computePluginStateHash(after, state_b.data());
        res.final_state_hash_before   = res.initial_state_hash_before;
        res.final_state_hash_after    = res.initial_state_hash_after;
        res.paused_before             = (host_speed_a.speed_num == 0u);
        res.paused_after              = (host_speed_b.speed_num == 0u);
        if (res.initial_state_hash_before != res.initial_state_hash_after) {
            res.state_hash_diverged                = true;
            res.state_hash_diff_tick               = 0ULL;
            res.before_first_summary.tick          = 0ULL;
            res.before_first_summary.state_hash_64 = res.initial_state_hash_before;
            res.after_first_summary.tick           = 0ULL;
            res.after_first_summary.state_hash_64  = res.initial_state_hash_after;
            recordChannelAtTick(0ULL, "state_hash");
        }

        Sha256 chain_a, chain_b, pcm_sha_a, pcm_sha_b;
        std::vector<float> pcm_blk_a, pcm_blk_b;
        if (do_pcm) {
            pcm_blk_a.resize(size_t(samples_per_tick) * 2u, 0.0f);
            pcm_blk_b.resize(size_t(samples_per_tick) * 2u, 0.0f);
        }
        AeHudSlotV2 hud_a[AE_ABI_HUD_SLOTS]{}, hud_b[AE_ABI_HUD_SLOTS]{};
        AeContactEventV2 contacts_a[AE_ABI_MAX_CONTACTS]{}, contacts_b[AE_ABI_MAX_CONTACTS]{};
        AeAudioEventV3 audio_a[AE_ABI_MAX_AUDIO_EVENTS]{}, audio_b[AE_ABI_MAX_AUDIO_EVENTS]{};

        try {
            if (!res.paused_before && !res.paused_after) {
            for (uint32_t t = 0; t < ticks; ++t) {
                std::memcpy(prev_a.data(), state_a.data(), before.stateBytes());
                std::memcpy(prev_b.data(), state_b.data(), after.stateBytes());

                AeInputEventV3 ev{};
                if (api_a->bot_policy) {
                    api_a->bot_policy(state_a.data(), 0u, &ev);
                }
                ev.tick = t;
                ev.command_id = t + 1u;

                AeCommandResultV3 cr_a{}, cr_b{};
                uint32_t rc_a = 1u, rc_b = 1u;
                AeStepSummaryV3 sum_a{}, sum_b{};
                const int st_a = before.stepV3(state_a.data(), &ev, 1u, nullptr, 0u, &host_speed_a, &sum_a, &cr_a, &rc_a);
                const int st_b = after.stepV3(state_b.data(), &ev, 1u, nullptr, 0u, &host_speed_b, &sum_b, &cr_b, &rc_b);
                if (st_a != AE_V3_OK || st_b != AE_V3_OK) {
                    throw std::runtime_error("reify diff: step_v3() failed at tick " + std::to_string(t) +
                                             " (before_rc=" + std::to_string(st_a) +
                                             ", after_rc=" + std::to_string(st_b) + ")");
                }

                chain_a.update(&sum_a, sizeof(sum_a));
                chain_b.update(&sum_b, sizeof(sum_b));
                res.final_state_hash_before = sum_a.state_hash_64;
                res.final_state_hash_after  = sum_b.state_hash_64;
                ++res.ticks_executed;

                uint32_t hc_a = AE_ABI_HUD_SLOTS, cc_a = AE_ABI_MAX_CONTACTS, ac_a = AE_ABI_MAX_AUDIO_EVENTS;
                uint32_t hc_b = AE_ABI_HUD_SLOTS, cc_b = AE_ABI_MAX_CONTACTS, ac_b = AE_ABI_MAX_AUDIO_EVENTS;
                std::memset(hud_a, 0, sizeof(hud_a));
                std::memset(hud_b, 0, sizeof(hud_b));
                if (api_a->extract_step_events) {
                    const int exa = api_a->extract_step_events(
                        state_a.data(), hud_a, &hc_a, contacts_a, &cc_a, audio_a, &ac_a);
                    if (exa != AE_V3_OK || hc_a > AE_ABI_HUD_SLOTS ||
                        cc_a > AE_ABI_MAX_CONTACTS || ac_a > AE_ABI_MAX_AUDIO_EVENTS) {
                        throw std::runtime_error("reify diff: before extract_step_events() failed at tick " +
                                                 std::to_string(t));
                    }
                } else { hc_a = cc_a = ac_a = 0u; }
                if (api_b->extract_step_events) {
                    const int exb = api_b->extract_step_events(
                        state_b.data(), hud_b, &hc_b, contacts_b, &cc_b, audio_b, &ac_b);
                    if (exb != AE_V3_OK || hc_b > AE_ABI_HUD_SLOTS ||
                        cc_b > AE_ABI_MAX_CONTACTS || ac_b > AE_ABI_MAX_AUDIO_EVENTS) {
                        throw std::runtime_error("reify diff: after extract_step_events() failed at tick " +
                                                 std::to_string(t));
                    }
                } else { hc_b = cc_b = ac_b = 0u; }

                if (do_pcm) {
                    const uint64_t start_sample = static_cast<uint64_t>(t) * samples_per_tick;
                    std::fill(pcm_blk_a.begin(), pcm_blk_a.end(), 0.0f);
                    std::fill(pcm_blk_b.begin(), pcm_blk_b.end(), 0.0f);
                    if (api_a->synth_audio_block) {
                        const int aua = api_a->synth_audio_block(
                            state_a.data(), start_sample, samples_per_tick, sample_hz, pcm_blk_a.data());
                        if (aua != AE_V3_OK) {
                            throw std::runtime_error("reify diff: before synth_audio_block() failed at tick " +
                                                     std::to_string(t));
                        }
                    }
                    if (api_b->synth_audio_block) {
                        const int aub = api_b->synth_audio_block(
                            state_b.data(), start_sample, samples_per_tick, sample_hz, pcm_blk_b.data());
                        if (aub != AE_V3_OK) {
                            throw std::runtime_error("reify diff: after synth_audio_block() failed at tick " +
                                                     std::to_string(t));
                        }
                    }
                    pcm_sha_a.update(pcm_blk_a.data(), pcm_blk_a.size() * sizeof(float));
                    pcm_sha_b.update(pcm_blk_b.data(), pcm_blk_b.size() * sizeof(float));
                }

                std::vector<AeCommandResultV3> cmds_a(rc_a > 0u ? 1u : 0u, cr_a);
                std::vector<AeCommandResultV3> cmds_b(rc_b > 0u ? 1u : 0u, cr_b);
                compareTickChannels(t,
                                    state_a.data(), prev_a.data(),
                                    state_b.data(), prev_b.data(),
                                    sum_a, sum_b,
                                    cmds_a, cmds_b,
                                    std::vector<AeHudSlotV2>(hud_a, hud_a + hc_a),
                                    std::vector<AeHudSlotV2>(hud_b, hud_b + hc_b),
                                    std::vector<AeContactEventV2>(contacts_a, contacts_a + cc_a),
                                    std::vector<AeContactEventV2>(contacts_b, contacts_b + cc_b),
                                    std::vector<AeAudioEventV3>(audio_a, audio_a + ac_a),
                                    std::vector<AeAudioEventV3>(audio_b, audio_b + ac_b),
                                    pcm_blk_a, pcm_blk_b);
            }
            }
        } catch (...) {
            before.destroyV3(state_a.data());
            after.destroyV3(state_b.data());
            throw;
        }
        before.destroyV3(state_a.data());
        after.destroyV3(state_b.data());

        const auto cba = chain_a.finalBytes();
        const auto cbb = chain_b.finalBytes();
        res.state_chain_before_sha256 = Sha256::toHex(cba.data());
        res.state_chain_after_sha256  = Sha256::toHex(cbb.data());
        if (do_pcm) {
            const auto pa = pcm_sha_a.finalBytes();
            const auto pb = pcm_sha_b.finalBytes();
            res.pcm_before_sha256 = Sha256::toHex(pa.data());
            res.pcm_after_sha256  = Sha256::toHex(pb.data());
        }
    }

    if (res.pixel_diff_bbox.has_diff && has_ext_frames && !res.has_first_divergent_tick) {
        res.first_divergent_channels.push_back("pixels");
    }

    // Root invariant guard: any mismatch in initial/final state hash, state chain hash,
    // or PCM digest MUST guarantee `identical == false` with a populated divergence summary.
    const bool init_hash_mismatch  = (res.initial_state_hash_before != res.initial_state_hash_after);
    const bool final_hash_mismatch = (res.final_state_hash_before != res.final_state_hash_after);
    const bool chain_hash_mismatch = (res.state_chain_before_sha256 != res.state_chain_after_sha256);
    const bool pcm_hash_mismatch   = (res.pcm_before_sha256 != res.pcm_after_sha256);

    if (init_hash_mismatch || final_hash_mismatch || chain_hash_mismatch) {
        const uint64_t fallback_tick = init_hash_mismatch
            ? (res.forked_from_snapshot ? res.fork_from_tick : 0ULL)
            : (res.forked_from_snapshot ? (res.fork_from_tick + res.ticks_executed) : res.ticks_executed);
        if (!res.state_hash_diverged) {
            res.state_hash_diverged                = true;
            res.state_hash_diff_tick               = fallback_tick;
            res.before_first_summary.tick          = fallback_tick;
            res.before_first_summary.state_hash_64 = init_hash_mismatch
                ? res.initial_state_hash_before : res.final_state_hash_before;
            res.after_first_summary.tick           = fallback_tick;
            res.after_first_summary.state_hash_64  = init_hash_mismatch
                ? res.initial_state_hash_after : res.final_state_hash_after;
        }
        recordChannelAtTick(res.state_hash_diff_tick,
                            (chain_hash_mismatch && !init_hash_mismatch && !final_hash_mismatch)
                                ? "state_chain" : "state_hash");
    }
    if (pcm_hash_mismatch && !res.audio_pcm_diff.has_diff) {
        const uint64_t pt = res.forked_from_snapshot ? (res.fork_from_tick + res.ticks_executed) : res.ticks_executed;
        res.audio_pcm_diff.has_diff = true;
        res.audio_pcm_diff.tick     = pt;
        recordChannelAtTick(pt, "audio_pcm");
    }

    res.identical = !res.has_first_divergent_tick &&
                    !res.state_hash_diverged &&
                    !res.entity_diff.has_diff &&
                    !res.command_diff.has_diff &&
                    !res.event_diff.has_diff &&
                    !res.audio_pcm_diff.has_diff &&
                    !res.draw_cmd_diff.has_diff &&
                    !res.rig_pose_diff.has_diff &&
                    !res.pixel_diff_bbox.has_diff &&
                    (res.paused_before == res.paused_after) &&
                    !init_hash_mismatch &&
                    !final_hash_mismatch &&
                    !chain_hash_mismatch &&
                    !pcm_hash_mismatch;

    const auto t1 = Clock::now();
    res.elapsed_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
    return res;
}

DiffResult runCausalDiffFromPaths(const DiffOptions& opts) {
    GamePlugin before, after;
    before.load(opts.before_plugin_path);
    after.load(opts.after_plugin_path);
    return runCausalDiff(before, after, opts);
}

Json diffResultToJson(const DiffResult& res) {
    Json j = Json::object();
    j["protocol"]        = "reify.diff/1";
    j["identical"]       = res.identical;
    j["visual_quality"]  = "not_measured";
    j["before_plugin"]   = res.before_plugin;
    j["after_plugin"]    = res.after_plugin;
    j["before_game_id"]  = res.before_game_id;
    j["after_game_id"]   = res.after_game_id;
    j["seed"]            = res.seed;
    j["ticks_requested"] = static_cast<int64_t>(res.ticks_requested);
    j["ticks_executed"]  = static_cast<int64_t>(res.ticks_executed);
    if (res.forked_from_snapshot) {
        j["fork_from_tick"]  = static_cast<int64_t>(res.fork_from_tick);
        j["snapshot_format"] = res.snapshot_format;
    }
    j["paused_before"]   = res.paused_before;
    j["paused_after"]    = res.paused_after;
    j["paused"]          = (res.paused_before && res.paused_after);
    j["elapsed_ms"]      = res.elapsed_ms;

    if (res.has_first_divergent_tick) {
        j["first_divergent_tick"] = static_cast<int64_t>(res.first_divergent_tick);
    } else {
        j["first_divergent_tick"] = Json(nullptr);
    }

    Json chs = Json::array();
    for (const auto& c : res.first_divergent_channels) chs.push(c);
    j["first_divergent_channels"] = chs;

    if (res.state_hash_diverged) {
        Json sh = Json::object();
        sh["tick"]                = static_cast<int64_t>(res.state_hash_diff_tick);
        sh["before_state_hash"]           = hexU64(res.before_first_summary.state_hash_64);
        sh["after_state_hash"]            = hexU64(res.after_first_summary.state_hash_64);
        sh["before_audio_sample_cursor"]  = static_cast<int64_t>(res.before_first_summary.audio_sample_cursor);
        sh["after_audio_sample_cursor"]   = static_cast<int64_t>(res.after_first_summary.audio_sample_cursor);
        sh["before_exec_state"]   = static_cast<int64_t>(res.before_first_summary.exec_state);
        sh["after_exec_state"]    = static_cast<int64_t>(res.after_first_summary.exec_state);
        sh["before_outcome_id"]   = static_cast<int64_t>(res.before_first_summary.outcome_id);
        sh["after_outcome_id"]    = static_cast<int64_t>(res.after_first_summary.outcome_id);
        sh["before_entity_count"] = static_cast<int64_t>(res.before_first_summary.entity_count);
        sh["after_entity_count"]  = static_cast<int64_t>(res.after_first_summary.entity_count);
        j["state_hash_diff"]      = sh;
    } else {
        j["state_hash_diff"] = Json(nullptr);
    }

    if (res.entity_diff.has_diff) {
        j["first_divergent_entity_id"] = static_cast<int64_t>(res.entity_diff.entity_id);
        Json ed = Json::object();
        ed["tick"]      = static_cast<int64_t>(res.entity_diff.tick);
        ed["entity_id"] = static_cast<int64_t>(res.entity_diff.entity_id);
        Json cf = Json::array();
        for (const auto& f : res.entity_diff.changed_fields) cf.push(f);
        ed["changed_fields"] = cf;
        ed["before"] = res.entity_diff.present_before ? entityRecordToJson(res.entity_diff.before) : Json(nullptr);
        ed["after"]  = res.entity_diff.present_after  ? entityRecordToJson(res.entity_diff.after)  : Json(nullptr);
        j["entity_diff"] = ed;
    } else {
        j["first_divergent_entity_id"] = Json(nullptr);
        j["entity_diff"] = Json(nullptr);
    }

    if (res.command_diff.has_diff) {
        Json cd = Json::object();
        cd["tick"]       = static_cast<int64_t>(res.command_diff.tick);
        cd["command_id"] = static_cast<int64_t>(res.command_diff.command_id);
        cd["before"]     = res.command_diff.present_before ? cmdResultToJson(res.command_diff.before) : Json(nullptr);
        cd["after"]      = res.command_diff.present_after  ? cmdResultToJson(res.command_diff.after)  : Json(nullptr);
        j["first_divergent_command"] = cd;
    } else {
        j["first_divergent_command"] = Json(nullptr);
    }

    if (res.event_diff.has_diff) {
        j["cause_event_id"]     = res.event_diff.cause_event_id;
        j["cause_event_id_hex"] = hexU64(res.event_diff.cause_event_id);
        Json evd = Json::object();
        evd["tick"]                  = static_cast<int64_t>(res.event_diff.tick);
        evd["kind"]                  = res.event_diff.kind;
        evd["cause_event_id"]        = res.event_diff.cause_event_id;
        evd["cause_event_id_hex"]    = hexU64(res.event_diff.cause_event_id);
        evd["before_cause_event_id"] = res.event_diff.before_cause_event_id;
        evd["after_cause_event_id"]  = res.event_diff.after_cause_event_id;
        evd["before_count"]          = static_cast<int64_t>(res.event_diff.before_count);
        evd["after_count"]           = static_cast<int64_t>(res.event_diff.after_count);
        evd["first_index"]           = static_cast<int64_t>(res.event_diff.first_index);
        if (res.event_diff.has_audio_before) evd["before"] = audioEventToJson(res.event_diff.before_audio);
        if (res.event_diff.has_audio_after)  evd["after"]  = audioEventToJson(res.event_diff.after_audio);
        j["event_diff"] = evd;
    } else {
        j["cause_event_id"]     = Json(nullptr);
        j["cause_event_id_hex"] = Json(nullptr);
        j["event_diff"]         = Json(nullptr);
    }

    if (res.audio_pcm_diff.has_diff) {
        j["first_divergent_pcm_sample"] = static_cast<int64_t>(res.audio_pcm_diff.sample_index);
        Json pd = Json::object();
        pd["tick"]          = static_cast<int64_t>(res.audio_pcm_diff.tick);
        pd["sample_index"]  = static_cast<int64_t>(res.audio_pcm_diff.sample_index);
        pd["local_frame"]   = static_cast<int64_t>(res.audio_pcm_diff.local_frame);
        pd["channel"]       = static_cast<int64_t>(res.audio_pcm_diff.channel);
        pd["before_sample"] = static_cast<double>(res.audio_pcm_diff.before_sample);
        pd["after_sample"]  = static_cast<double>(res.audio_pcm_diff.after_sample);
        pd["max_abs_diff"]  = res.audio_pcm_diff.max_abs_diff;
        j["audio_pcm_diff"] = pd;
    } else {
        j["first_divergent_pcm_sample"] = Json(nullptr);
        j["audio_pcm_diff"]             = Json(nullptr);
    }

    if (res.draw_cmd_diff.has_diff) {
        Json dd = Json::object();
        dd["tick"]                    = static_cast<int64_t>(res.draw_cmd_diff.tick);
        dd["before"]                  = drawSnapToJson(res.draw_cmd_diff.before);
        dd["after"]                   = drawSnapToJson(res.draw_cmd_diff.after);
        dd["camera_changed"]          = res.draw_cmd_diff.camera_changed;
        Json cdf = Json::array();
        for (const auto& f : res.draw_cmd_diff.camera_diff_fields) cdf.push(f);
        dd["camera_diff_fields"]      = std::move(cdf);
        if (res.draw_cmd_diff.first_diff_instance_idx >= 0) {
            dd["first_diff_instance_idx"] = res.draw_cmd_diff.first_diff_instance_idx;
            dd["first_diff_instance_id"]  = static_cast<int64_t>(res.draw_cmd_diff.first_diff_instance_id);
        } else {
            dd["first_diff_instance_idx"] = Json(nullptr);
            dd["first_diff_instance_id"]  = Json(nullptr);
        }
        Json df = Json::array();
        for (const auto& f : res.draw_cmd_diff.diff_fields) df.push(f);
        dd["diff_fields"]             = std::move(df);
        dd["light_diff_idx"]          = (res.draw_cmd_diff.light_diff_idx >= 0)
            ? Json(res.draw_cmd_diff.light_diff_idx) : Json(nullptr);
        dd["ui_diff_idx"]             = (res.draw_cmd_diff.ui_diff_idx >= 0)
            ? Json(res.draw_cmd_diff.ui_diff_idx) : Json(nullptr);
        j["draw_cmd_diff"] = dd;
    } else {
        j["draw_cmd_diff"] = Json(nullptr);
    }

    if (res.rig_pose_diff.has_diff) {
        Json rd = Json::object();
        rd["tick"]   = static_cast<int64_t>(res.rig_pose_diff.tick);
        rd["before"] = rigPoseSnapToJson(res.rig_pose_diff.before);
        rd["after"]  = rigPoseSnapToJson(res.rig_pose_diff.after);
        j["rig_pose_diff"] = std::move(rd);
    } else {
        j["rig_pose_diff"] = Json(nullptr);
    }

    if (res.pixel_diff_bbox.compared) {
        Json pb = Json::object();
        pb["x"]              = static_cast<int64_t>(res.pixel_diff_bbox.x);
        pb["y"]              = static_cast<int64_t>(res.pixel_diff_bbox.y);
        pb["w"]              = static_cast<int64_t>(res.pixel_diff_bbox.w);
        pb["h"]              = static_cast<int64_t>(res.pixel_diff_bbox.h);
        pb["changed_pixels"] = static_cast<int64_t>(res.pixel_diff_bbox.changed_pixels);
        pb["total_pixels"]   = static_cast<int64_t>(res.pixel_diff_bbox.total_pixels);
        pb["max_abs_diff"]   = static_cast<int64_t>(res.pixel_diff_bbox.max_abs_diff);
        pb["width"]          = static_cast<int64_t>(res.pixel_diff_bbox.width);
        pb["height"]         = static_cast<int64_t>(res.pixel_diff_bbox.height);
        pb["tick"]           = res.pixel_diff_bbox.tick;
        pb["source"]         = res.pixel_diff_bbox.source;
        j["pixel_diff_bbox"] = pb;
    } else {
        j["pixel_diff_bbox"] = Json(nullptr);
    }

    j["cpu_frame_sampling_policy"] = res.cpu_frame_sampling_policy.empty() ? "disabled" : res.cpu_frame_sampling_policy;
    j["cpu_frames_compared"]       = static_cast<int64_t>(res.cpu_frames_compared);

    j["initial_state_hash_before_64"] = hexU64(res.initial_state_hash_before);
    j["initial_state_hash_after_64"]  = hexU64(res.initial_state_hash_after);
    j["final_state_hash_before_64"]   = hexU64(res.final_state_hash_before);
    j["final_state_hash_after_64"]  = hexU64(res.final_state_hash_after);
    j["state_chain_before_sha256"]  = res.state_chain_before_sha256;
    j["state_chain_after_sha256"]   = res.state_chain_after_sha256;
    j["before_pcm_sha256"]         = res.pcm_before_sha256;
    j["after_pcm_sha256"]          = res.pcm_after_sha256;
    j["total_pcm_frames"]          = static_cast<int64_t>(res.total_pcm_frames);
    return j;
}

} // namespace ae
