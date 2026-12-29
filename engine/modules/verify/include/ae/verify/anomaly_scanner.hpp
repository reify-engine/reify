#pragma once
// include/ae/verify/anomaly_scanner.hpp — Wave 3 C14:
// 2-Tier Temporal Physical Anomaly Radar (`reify scan`, protocol `reify.scan/1`).
//
// Strict principle: 0% value judgment ("mode": "physical_anomaly_radar",
// "visual_quality": "not_measured"). Reports pure physical discontinuities only.
//   - Tier-A (all ticks, ultra-fast CPU, >= 30,000 ticks/s):
//       kinematics_snap, camera_snap, ui_layout_anomaly, frame_time_spike, audio_pcm_anomaly
//   - Tier-B (selective microburst [t-1, t, t+1] GPU compute tile reduction at 640x360):
//       z_fighting, skin_vertex_explosion, render_nan_or_flicker
//   - Output: Top-K compressed `reify.scan/1` JSON + single 2048x1152 `scan_anomalies_sheet.png`.

#include "ae/abi_v3.h"
#include "ae/core/canonical_timeline.hpp"
#include "ae/json.hpp"
#include "ae/plugin_loader.hpp"
#include "ae/verify.hpp"

#include <array>
#include <cstdint>
#include <map>
#include <string>
#include <vector>

namespace ae::verify {

struct ScanThresholds {
    // Sliding MAD window length (ticks for kinematics/camera/timing)
    uint32_t mad_window_ticks        = 64u;
    double   z_mad_threshold         = 8.0;

    // 1. kinematics_snap
    double   kin_min_pos_accel_m     = 0.25;  // meters / tick^2 floor
    double   kin_eps_pos_accel_m     = 0.05;  // MAD noise floor
    double   kin_min_rot_deg         = 25.0;  // deg / tick floor
    double   kin_eps_rot_deg         = 5.0;

    // 2. camera_snap
    double   cam_min_eye_jump_m      = 0.50;
    double   cam_eps_eye_jump_m      = 0.08;
    double   cam_min_angle_deg       = 15.0;
    double   cam_eps_angle_deg       = 2.0;
    double   cam_min_fov_deg         = 5.0;
    double   cam_eps_fov_deg         = 0.5;

    // 3. ui_layout_anomaly
    double   ui_min_overlap_px2      = 4.0;
    double   ui_min_jitter_px        = 12.0;
    double   ui_eps_jitter_px        = 2.0;

    // 4. frame_time_spike
    double   frame_budget_ms         = 16.67;
    double   frame_z_mad_threshold   = 8.0;

    // 5. audio_pcm_anomaly
    double   audio_click_min_d1      = 0.08;
    double   audio_click_min_d2      = 0.10;
    double   audio_click_z_mad       = 12.0;
    double   audio_lr_inv_corr       = -0.5;
    double   audio_lr_min_rms        = 0.003981; // -48 dBFS
    double   audio_clip_abs          = 1.0;
    double   audio_silence_pre_rms   = 0.05;
    uint32_t audio_silence_zero_run  = 128u;

    // 6. z_fighting (Tier-B GPU)
    uint32_t zfight_min_osc_pixels   = 12u;
    double   zfight_depth_rel_eps    = 0.005;  // 0.5% of linear depth
    double   zfight_depth_abs_eps_m  = 0.002;  // 2 mm minimum

    // 7. skin_vertex_explosion & render_nan_or_flicker (Tier-B GPU)
    double   skin_max_delta_m        = 0.50;
    double   skin_max_stretch_ratio  = 3.5;
    double   flicker_luma_delta      = 0.22;
    double   flicker_neighbor_tol    = 0.08;
};

struct ScanAnomalyEvent {
    std::string             channel;
    std::string             sub_kind;
    uint64_t                tick             = 0u;
    double                  severity_score   = 0.0; // Physical magnitude / z_mad for Top-K ranking only
    uint32_t                entity_id        = 0u;
    uint32_t                entity_b         = 0u;
    uint32_t                mesh_id          = 0xFFFFFFFFu;
    uint32_t                worst_vertex_idx = 0u;
    uint64_t                sample_index     = 0u;
    std::string             channel_lr;
    std::string             pass_name;
    bool                    has_bbox         = false;
    std::array<uint32_t, 4> pixel_bbox       = {0u, 0u, 0u, 0u}; // x, y, w, h
    double                  z_mad            = 0.0;
    double                  delta_m          = 0.0;
    double                  delta_deg        = 0.0;
    double                  delta_fov        = 0.0;
    double                  overlap_px2      = 0.0;
    double                  duration_ms      = 0.0;
    double                  p50_ms           = 0.0;
    double                  audio_delta      = 0.0;
    double                  local_rms        = 0.0;
    double                  lr_corr          = 0.0;
    uint32_t                osc_pixels       = 0u;
    double                  depth_gap_mm     = 0.0;
    double                  stretch_ratio    = 0.0;
    uint32_t                nan_count        = 0u;
    double                  luma_delta       = 0.0;
};

struct ScanVisualClip {
    ScanAnomalyEvent     event;
    uint32_t             width             = 0u;
    uint32_t             height            = 0u;
    std::vector<uint8_t> rgba_prev;        // width * height * 4
    std::vector<uint8_t> rgba_curr;        // width * height * 4
    std::vector<uint8_t> rgba_next;        // width * height * 4
    bool                 is_audio_waveform = false;
    std::vector<float>   pcm_window_lr;    // interleaved stereo f32 around anomaly sample
};

struct ScanCpuOptions {
    uint64_t               seed             = 20261227ULL;
    bool                   has_seed         = false;
    uint32_t               ticks            = 1000u;
    bool                   has_tick_limit   = false;
    uint32_t               top_k            = 8u;
    uint32_t               viewport_w       = 640u;
    uint32_t               viewport_h       = 360u;
    bool                   scan_audio       = true;
    bool                   scan_timing      = false; // True when explicit pass timings or --measure-timing requested
    bool                   capture_audio_clips = true;
    ScanThresholds         thresholds{};
    std::vector<uint8_t>   config_bytes;
    std::vector<uint8_t>   data_pack_bytes;
    // Optional recorded pass timings (tick -> {pass_name, duration_ms}) for deterministic frame_time_spike scanning
    std::vector<std::pair<uint64_t, std::pair<std::string, double>>> external_pass_timings;
};

struct ScanSummary {
    bool                                    ok                   = false;
    std::string                             error_message;
    std::string                             game_id;
    uint32_t                                tick_hz              = 60u;
    uint32_t                                sample_hz            = 48000u;
    uint64_t                                ticks_scanned        = 0u;
    uint64_t                                audio_samples_scanned = 0u;
    uint32_t                                top_k                = 8u;
    uint32_t                                gpu_bursts_executed  = 0u;
    bool                                    gpu_enabled          = false;
    std::string                             gpu_device_name;
    std::string                             asset_binding;
    double                                  tier_a_elapsed_ms    = 0.0;
    double                                  tier_a_ticks_per_sec = 0.0;
    double                                  tier_b_elapsed_ms    = 0.0;
    double                                  total_elapsed_ms     = 0.0;
    uint64_t                                total_anomalies_raw  = 0u;
    std::map<std::string, uint64_t>         channel_raw_counts;
    std::vector<ScanAnomalyEvent>           anomalies;           // Compressed Top-K per channel, sorted by tick then channel
    std::vector<uint64_t>                   suspect_ticks;       // Unique Tier-A suspect ticks for Tier-B GPU microbursts
    std::string                             sheet_path;
    std::string                             sheet_sha256;
    uint32_t                                sheet_width          = 0u;
    uint32_t                                sheet_height         = 0u;
    uint32_t                                vulkan_val_errors    = 0u;
    uint32_t                                vulkan_val_warnings  = 0u;
};

// Tier-A all-tick ultra-fast CPU physical anomaly radar (headless, 0 GPU dependency, >= 30,000 ticks/s).
ScanSummary runTemporalScanCpu(const GamePlugin& plugin,
                               const InputTapeV3Data* optional_tape,
                               const ScanCpuOptions& opts,
                               std::vector<ScanVisualClip>* out_audio_clips = nullptr);

// Compress raw anomaly events to Top-K per channel, sorted deterministically by (tick, channel, entity_id, sample_index).
void compressTopKPerChannel(ScanSummary& summary, uint32_t top_k);

// Serialize `ScanSummary` to canonical `reify.scan/1` JSON ("mode": "physical_anomaly_radar",
// "visual_quality": "not_measured").
Json scanSummaryToJson(const ScanSummary& summary);

// Render single 2048x1152 `scan_anomalies_sheet.png` combining Top-K visual [t-1, t, t+1] crops
// (with bbox highlight) and audio waveform strips + 5x7 bitmap annotations (0% GUI chrome, 0-bit deterministic).
bool writeScanAnomaliesSheetPng(const std::string& out_path,
                                const ScanSummary& summary,
                                const std::vector<ScanVisualClip>& clips,
                                std::string& out_sha256,
                                std::string& out_error);

} // namespace ae::verify
