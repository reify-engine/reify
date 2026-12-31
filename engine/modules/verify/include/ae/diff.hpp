#pragma once
// include/ae/diff.hpp — `reify diff` Causal Pre/Post-Build Diff Engine (schema: reify.diff/1).
// Compares two ABI v3 (or adapted V2/V1) plugins tick-by-tick under identical seed, config,
// data_pack, speed, and input tape across 6 causal channels:
//   1. state_hash & AeStepSummaryV3
//   2. Entity array (entity_id, pos_um x/y/z, rot_xyzw, vel_mm_s, health/max_health, state_code, flags)
//   3. Command acceptance/rejection results (AeCommandResultV3)
//   4. Step/frame events & causal provenance (AeAudioEventV3.cause_event_id, contacts, HUD)
//   5. Reference stereo float32 PCM (exact first divergent sample index)
//   6. Frame draw commands (build_frame) & pixel diff bounding box (external PNG/aeraw or CPU raster)

#include "ae/abi_v3.h"
#include "ae/json.hpp"
#include "ae/plugin_loader.hpp"
#include "ae/verify.hpp"

#include <cstdint>
#include <string>
#include <vector>

namespace ae {

struct PixelDiffBbox {
    bool     compared       = false;
    bool     has_diff       = false;
    uint32_t x              = 0;
    uint32_t y              = 0;
    uint32_t w              = 0;
    uint32_t h              = 0;
    uint64_t changed_pixels = 0;
    uint64_t total_pixels   = 0;
    uint32_t max_abs_diff   = 0;
    uint32_t width          = 0;
    uint32_t height         = 0;
    int64_t  tick           = -1;
    std::string source; // "external_frames", "cpu_ref", "unobserved"
};

struct EntityDiffDetail {
    bool     has_diff       = false;
    uint64_t tick           = 0;
    uint32_t entity_id      = 0;
    bool     present_before = false;
    bool     present_after  = false;
    AeEntityObsRecord before{};
    AeEntityObsRecord after{};
    std::vector<std::string> changed_fields;
};

struct CommandDiffDetail {
    bool     has_diff       = false;
    uint64_t tick           = 0;
    uint32_t command_id     = 0;
    bool     present_before = false;
    bool     present_after  = false;
    AeCommandResultV3 before{};
    AeCommandResultV3 after{};
};

struct EventDiffDetail {
    bool     has_diff              = false;
    uint64_t tick                  = 0;
    std::string kind; // "audio_event", "contact_event", "hud_slot"
    uint64_t cause_event_id        = 0;
    uint64_t before_cause_event_id = 0;
    uint64_t after_cause_event_id  = 0;
    uint32_t before_count          = 0;
    uint32_t after_count           = 0;
    uint32_t first_index           = 0;
    AeAudioEventV3 before_audio{};
    AeAudioEventV3 after_audio{};
    bool     has_audio_before      = false;
    bool     has_audio_after       = false;
};

struct AudioPcmDiffDetail {
    bool     has_diff       = false;
    uint64_t tick           = 0;
    uint64_t sample_index   = 0; // Global stereo frame index (tick * samples_per_tick + local_frame)
    uint32_t local_frame    = 0;
    uint32_t channel        = 0; // 0 = L, 1 = R
    float    before_sample  = 0.0f;
    float    after_sample   = 0.0f;
    double   max_abs_diff   = 0.0;
};

struct CapturedText2D {
    AeFrame2DTextV3 desc{};
    std::string     utf8;
};

struct CapturedFrameCommandsV3 {
    bool                             has_camera = false;
    AeFrameCameraV3                  camera{};
    std::vector<AeFrameInstance3DV3> instances;
    std::vector<AeFrameLightV3>      lights;
    std::vector<AeFrame2DRectV3>     rects;
    std::vector<AeFrame2DImageV3>    images;
    std::vector<CapturedText2D>      texts;
    std::vector<AeAudioEventV3>      audio_events;
};

struct ForkSnapshotData {
    std::string          container_kind; // "LSS2", "LSS1", "V3SnapshotBlob"
    std::string          game_identity;
    uint64_t             game_id_hash      = 0ULL;
    uint32_t             schema_version    = 0u;
    uint64_t             seed              = 0ULL;
    uint64_t             tick              = 0ULL;
    uint64_t             state_hash_64     = 0ULL;
    uint64_t             config_xxh3_64    = 0ULL;
    uint64_t             data_pack_xxh3_64 = 0ULL;
    uint32_t             exec_state        = AE_EXEC_RUNNING;
    std::vector<uint8_t> payload;
};

struct DrawCmdSnapshot {
    uint32_t has_camera    = 0;
    uint32_t instances_3d  = 0;
    uint32_t lights        = 0;
    uint32_t rects_2d      = 0;
    uint32_t images_2d     = 0;
    uint32_t texts_2d      = 0;
    uint32_t audio_events  = 0;
    uint64_t digest_xxh3   = 0;
    std::vector<AeAudioEventV3> captured_audio;
};

struct DrawCmdDiffDetail {
    bool                     has_diff                = false;
    uint64_t                 tick                    = 0;
    DrawCmdSnapshot          before{};
    DrawCmdSnapshot          after{};
    bool                     camera_changed          = false;
    std::vector<std::string> camera_diff_fields;
    int64_t                  first_diff_instance_idx = -1;
    uint32_t                 first_diff_instance_id  = 0u;
    std::vector<std::string> diff_fields; // "transform", "prev_transform", "material_id", "mesh_id", "flags", ...
    int64_t                  light_diff_idx          = -1;
    int64_t                  ui_diff_idx             = -1;
};

struct RigPoseSnapshot {
    bool     sidecar_present  = false;
    bool     sidecar_valid    = false;
    uint32_t curr_bone_count  = 0u;
    uint32_t prev_bone_count  = 0u;
    uint32_t morph_count      = 0u;
    uint32_t prev_morph_count = 0u;
    uint32_t override_count   = 0u;
    uint64_t rig_pose_hash_64 = 0ULL;
};

struct RigPoseDiffDetail {
    bool            has_diff = false;
    uint64_t        tick     = 0ULL;
    RigPoseSnapshot before{};
    RigPoseSnapshot after{};
};

struct DiffOptions {
    std::string before_plugin_path;
    std::string after_plugin_path;
    std::string tape_path;
    std::string tape_b_path;              // Optional second tape for 2-tape direct comparison (--tape-a / --tape-b)
    std::string config_path;
    std::string data_pack_path;
    std::string before_frame_path;
    std::string after_frame_path;
    std::string snapshot_path;            // Optional LSS2/LSS1 (.ses/.lss2) or V3SnapshotBlob mid-tick snapshot
    uint32_t    fork_window_ticks   = 0u; // Window ticks W when snapshot_path is set (0 => use ticks or 60)
    bool        parallel_fork       = true; // Run before & after branches concurrently on 2 threads
    bool        capture_render_frames = false; // Retain full CapturedFrameCommandsV3 at effective_render_tick
    std::vector<uint8_t> config_bytes;    // Optional direct in-memory override
    std::vector<uint8_t> data_pack_bytes; // Optional direct in-memory override
    std::vector<uint8_t> after_config_bytes;    // Optional override for after plugin (in-process testing)
    std::vector<uint8_t> after_data_pack_bytes; // Optional override for after plugin (in-process testing)
    bool     use_after_overrides = false;
    uint64_t seed                = 20261227ULL;
    bool     has_explicit_seed   = false;
    uint32_t ticks               = 60u;
    bool     has_explicit_ticks  = false;
    uint32_t speed_num           = 1u;
    uint32_t speed_den           = 1u;
    bool     has_explicit_speed  = false;
    int64_t  render_tick         = -1; // -1 = auto
    bool     compare_cpu_frames  = true;
    bool     compare_audio_pcm   = true;
    bool     compare_draw_cmds   = true;
    bool     fail_on_diff        = false;
    // Optional direct in-memory tape override (skips file read when non-empty)
    std::vector<AeInputEventV3> inline_events;
    std::vector<uint8_t>        inline_payload;
    std::vector<AeInputEventV3> inline_events_b;
    std::vector<uint8_t>        inline_payload_b;
};

struct DiffResult {
    bool        identical = true;
    std::string before_plugin;
    std::string after_plugin;
    std::string before_game_id;
    std::string after_game_id;
    uint64_t    seed            = 0;
    uint32_t    ticks_requested = 0;
    uint32_t    ticks_executed  = 0;
    double      elapsed_ms      = 0.0;

    bool        has_first_divergent_tick = false;
    uint64_t    first_divergent_tick     = 0;
    std::vector<std::string> first_divergent_channels;

    // Channel 1: state_hash / step summary & raw serialized save_state bytes
    bool            state_hash_diverged  = false;
    uint64_t        state_hash_diff_tick = 0;
    bool            state_bytes_diverged  = false;
    uint64_t        state_bytes_diff_tick = 0;
    AeStepSummaryV3 before_first_summary{};
    AeStepSummaryV3 after_first_summary{};

    // Channel 2: entity array
    EntityDiffDetail   entity_diff{};
    // Channel 3: command results
    CommandDiffDetail  command_diff{};
    // Channel 4: events & causal provenance
    EventDiffDetail    event_diff{};
    // Channel 5: audio PCM
    AudioPcmDiffDetail audio_pcm_diff{};
    // Channel 6: build_frame draw cmds, rig_pose_v1 sidecar & pixels
    DrawCmdDiffDetail  draw_cmd_diff{};
    RigPoseDiffDetail  rig_pose_diff{};
    PixelDiffBbox      pixel_diff_bbox{};
    std::string        cpu_frame_sampling_policy;
    uint32_t           cpu_frames_compared = 0u;

    // End-to-end digests
    bool        paused_before             = false;
    bool        paused_after              = false;
    uint64_t    initial_state_hash_before = 0;
    uint64_t    initial_state_hash_after  = 0;
    uint64_t    final_state_hash_before   = 0;
    uint64_t    final_state_hash_after    = 0;
    std::string state_chain_before_sha256;
    std::string state_chain_after_sha256;
    std::string pcm_before_sha256;
    std::string pcm_after_sha256;
    uint64_t    total_pcm_frames = 0;

    // Mid-tick snapshot fork metadata & optional captured render frames
    bool                    forked_from_snapshot       = false;
    uint64_t                fork_from_tick             = 0ULL;
    std::string             snapshot_format;
    uint64_t                effective_render_tick      = 0ULL;
    bool                    has_captured_render_frames = false;
    CapturedFrameCommandsV3 before_render_frame{};
    CapturedFrameCommandsV3 after_render_frame{};
    std::vector<uint8_t>    before_render_state;
    std::vector<uint8_t>    before_render_prev_state;
    std::vector<uint8_t>    after_render_state;
    std::vector<uint8_t>    after_render_prev_state;
};

// Load and verify an LSS2/LSS1 save file (.ses/.lss2) or V3SnapshotBlob file for mid-tick forking.
ForkSnapshotData loadForkSnapshotFile(const std::string& path);

// Analyze detailed draw-command diffs between two captured ABI v3 frames.
void analyzeDrawCmdDiff(const CapturedFrameCommandsV3& a,
                        const CapturedFrameCommandsV3& b,
                        DrawCmdDiffDetail& out_detail);

// Pure pixel bounding box comparison between two RGB/RGBA frames.
PixelDiffBbox computePixelDiffBbox(const FrameImage& before, const FrameImage& after,
                                   int64_t tick, const std::string& source);

// Run causal diff on two already-loaded plugins.
DiffResult runCausalDiff(const GamePlugin& before, const GamePlugin& after, const DiffOptions& opts);

// Load plugins from paths in opts and run causal diff.
DiffResult runCausalDiffFromPaths(const DiffOptions& opts);

// Serialize DiffResult to canonical `reify.diff/1` JSON.
Json diffResultToJson(const DiffResult& res);

} // namespace ae
