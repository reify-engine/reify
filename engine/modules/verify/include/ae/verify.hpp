#pragma once
// include/ae/verify.hpp — Core verification, inspection, fuzzing, and ae-gate v1/v2 interfaces.

#include "ae/abi.h"
#include "ae/abi_v3.h"
#include "ae/json.hpp"
#include "ae/plugin_loader.hpp"

#include <cstdint>
#include <map>
#include <string>
#include <vector>

namespace ae {

#ifndef REIFY_VERSION_STRING
#define REIFY_VERSION_STRING "0.3.0"
#endif
inline constexpr const char* kReifyVersionString = REIFY_VERSION_STRING;

// =========================================================================
// Binary Formats & Inspection (src/verify/formats.cpp)
// =========================================================================
struct FrameImage {
    uint32_t width = 0;
    uint32_t height = 0;
    uint32_t channels = 3;          // 3 (RGB) or 4 (RGBA)
    uint32_t bit_depth = 8;
    bool     has_alpha = false;
    std::string format;             // "aeraw" or "png"
    std::string color_type;         // "RGB", "RGBA", "GRAY", "GRAY_ALPHA", "PALETTE"
    std::string color_space;        // "sRGB", "linear", "ICC:...", "gamma:...", "sRGB_assumed"
    std::vector<uint8_t> rgb;       // width * height * 3
    std::vector<uint8_t> alpha;     // optional: width * height (when has_alpha)
    std::vector<float>   depth;     // optional: width * height
    std::vector<uint16_t> ids;      // optional: width * height
    uint32_t nan_pixels = 0;
    uint32_t inf_pixels = 0;
};

struct FrameInspectResult {
    std::string format;
    std::string color_type;
    std::string color_space;
    uint32_t width = 0;
    uint32_t height = 0;
    uint32_t channels = 3;
    uint32_t bit_depth = 8;
    bool     has_alpha = false;
    uint32_t alpha_min = 255;
    uint32_t alpha_max = 255;
    uint64_t transparent_pixels = 0;
    uint32_t nan_pixels = 0;
    uint32_t inf_pixels = 0;
    bool     is_black = false;
    bool     is_white = false;
    double   white_ratio = 0.0;
    uint32_t unique_colors = 0;
    double   laplacian_energy = 0.0;
    double   plane_residual_rms = 0.0;
    bool     is_flat_or_gradient = false;
    double   mean_rgb[3] = {0, 0, 0};
    double   min_depth = 0.0;
    double   max_depth = 0.0;
    uint32_t unique_ids = 0;
    std::string rgb_sha256;
    std::string rgba_sha256;
    // Reference comparison (when ref provided)
    bool     has_ref = false;
    double   rgb_mae8 = 0.0;
    uint32_t max_pixel_err = 0;
    uint32_t worst_x = 0;
    uint32_t worst_y = 0;
    bool     bit_exact = false;
};

struct AudioInspectResult {
    uint32_t sample_hz = 0;
    uint32_t channels = 0;
    uint32_t bits_per_sample = 0;
    uint64_t total_frames = 0;
    double   duration_s = 0.0;
    double   lufs_i = -120.0;
    double   dbtp = -120.0;
    double   dc_offset[2] = {0.0, 0.0};
    uint64_t post_write_near_fullscale = 0;
    int64_t  first_near_fullscale_frame = -1;
    int32_t  first_near_fullscale_channel = -1;
    int64_t  first_nonzero_frame = -1;
    std::string pcm_sha256;
    // Pre-write float32 buffer metrics (separate from clamped WAV!)
    bool     has_prewrite = false;
    uint32_t pre_write_sample_hz = 0;
    uint32_t pre_write_channels = 0;
    uint64_t pre_write_frames = 0;
    uint64_t pre_write_clips = 0;
    int64_t  first_pre_write_clip_frame = -1;
    int32_t  first_pre_write_clip_channel = -1;
    double   pre_write_peak_abs = 0.0;
    double   pre_write_dbtp = -120.0;
    // Same-run provenance binding between pre_write and post_write WAV (P0-11)
    bool     provenance_format_match = false;
    bool     signal_correlation_checked = false;
    bool     signal_correlation_ok = false;
    double   max_signal_diff = 0.0;
    double   rms_signal_diff = 0.0;
    int64_t  first_signal_mismatch_frame = -1;
    int32_t  first_signal_mismatch_channel = -1;
};

struct MeshInspectResult {
    std::string format;               // "aemesh" or "glb"
    uint32_t mesh_count = 1;
    uint32_t primitive_count = 1;
    uint32_t vertex_count = 0;
    uint32_t unique_position_count = 0;
    uint32_t triangle_count = 0;
    uint32_t non_manifold_edges = 0;
    uint32_t open_boundary_edges = 0;
    uint32_t degenerate_triangles = 0;
    uint32_t inverted_triangles = 0;
    uint32_t orientation_conflict_edges = 0;
    double   signed_volume = 0.0;
    bool     area_ratios_measured = false;
    bool     edge_ratios_measured = false;
    double   min_area_ratio = 1.0;
    double   max_area_ratio = 1.0;
    double   min_edge_ratio = 1.0;
    double   max_edge_ratio = 1.0;
    double   bbox_min[3] = {0, 0, 0};
    double   bbox_max[3] = {0, 0, 0};
    // Skinning / joint range validation (GLB)
    bool     has_skin = false;
    uint32_t skin_count = 0;
    uint32_t skin_joint_count = 0;
    int32_t  max_joint_index = -1;
    uint32_t joint_index_oob_count = 0;
    bool     helper_joints_measured = false;
    uint32_t helper_joint_vertex_count = 0;
    uint32_t weight_sum_bad_count = 0;
    std::string file_sha256;
};

struct HudInspectResult {
    uint32_t active_slots = 0;
    uint32_t overlap_pairs = 0;
    uint32_t out_of_safe_area = 0;
    double   min_wcag_contrast = 21.0;
    int32_t  first_overlap_a = -1;
    int32_t  first_overlap_b = -1;
};

// Input tape (.aei1 legacy & .aei3 native ABI v3 pinning config/data_pack XXH3-64)
void writeInputTape(const std::string& path, uint64_t seed, uint32_t tick_hz,
                    const std::string& game_id, const std::vector<AeInputFrame>& inputs);
void readInputTapeFromBytes(const uint8_t* data, size_t len, const std::string& label,
                            AeInputTapeHeader& out_header, std::vector<AeInputFrame>& out_inputs);
void readInputTape(const std::string& path, AeInputTapeHeader& out_header, std::vector<AeInputFrame>& out_inputs);

struct InputTapeV3Data {
    AeInputTapeHeaderV3          header{};
    std::vector<AeInputEventV3>  events;
    std::vector<uint8_t>         payload_bytes;
    bool                         is_legacy_v1 = false;
};

std::vector<uint8_t> serializeInputTapeV3(uint64_t seed, uint32_t tick_hz,
                                          const std::string& game_id,
                                          uint64_t config_xxh3_64, uint64_t data_pack_xxh3_64,
                                          uint32_t speed_num, uint32_t speed_den,
                                          uint32_t tick_count,
                                          const std::vector<AeInputEventV3>& events,
                                          const std::vector<uint8_t>& payload_bytes);
void writeInputTapeV3(const std::string& path,
                      uint64_t seed, uint32_t tick_hz,
                      const std::string& game_id,
                      uint64_t config_xxh3_64, uint64_t data_pack_xxh3_64,
                      uint32_t speed_num, uint32_t speed_den,
                      uint32_t tick_count,
                      const std::vector<AeInputEventV3>& events,
                      const std::vector<uint8_t>& payload_bytes);
void readInputTapeV3FromBytes(const uint8_t* data, size_t len, const std::string& label,
                              InputTapeV3Data& out_data);
void readInputTapeV3(const std::string& path, InputTapeV3Data& out_data);
void readAnyInputTapeFromBytes(const uint8_t* data, size_t len, const std::string& label,
                               InputTapeV3Data& out_data);
void readAnyInputTape(const std::string& path, InputTapeV3Data& out_data);

// Frame (.aeraw and full libpng .png RGB/RGBA/DEFLATE)
void writeAeraw(const std::string& path, const FrameImage& img);
FrameImage readAerawFromBytes(const uint8_t* data, size_t len, const std::string& label);
FrameImage readAeraw(const std::string& path);
void writePngRgb24(const std::string& path, uint32_t w, uint32_t h, const uint8_t* rgb);
FrameImage readPngFromBytes(const uint8_t* data, size_t len, const std::string& label);
FrameImage readPngRgb24(const std::string& path);
FrameImage loadAnyFrameFromBytes(const uint8_t* data, size_t len, const std::string& label);
FrameImage loadAnyFrame(const std::string& path);
FrameInspectResult inspectFrame(const FrameImage& img, const FrameImage* ref = nullptr);

// Audio (.wav 16/24/32f PCM & pre-write stereo f32) + same-run signal correlation
void writeWavPcm24(const std::string& path, uint32_t sample_hz, const std::vector<float>& stereo_f32);
void writePrewriteF32(const std::string& path, uint32_t sample_hz, const std::vector<float>& stereo_f32);
AudioInspectResult inspectAudioFromBytes(const std::vector<uint8_t>* wav_bytes, const std::string& wav_label,
                                         const std::vector<uint8_t>* prewrite_bytes, const std::string& prewrite_label);
AudioInspectResult inspectAudio(const std::string& wav_path, const std::string& prewrite_path = "");

// Mesh (.aemesh and glTF 2.0 / .glb via fastgltf)
struct SimpleMesh {
    std::vector<float> vertices;      // 3 floats per vertex
    std::vector<uint32_t> indices;    // 3 uint32 per triangle
    std::vector<float> ref_areas;     // optional: 1 per triangle
    std::vector<float> ref_edges;     // optional: 3 per triangle
};
void writeAemesh(const std::string& path, const SimpleMesh& mesh);
void writeSimpleGlb(const std::string& path, const SimpleMesh& mesh, const std::string& name = "mesh");
MeshInspectResult inspectMeshFromBytes(const uint8_t* data, size_t len, const std::string& label,
                                       const std::string& precomputed_sha256 = "");
MeshInspectResult inspectMesh(const std::string& path);

// HUD inspection
double wcagContrastRatio(uint32_t fg_rgba8, uint32_t bg_rgba8);
HudInspectResult inspectHudSlots(const AeHudSlot* slots, uint32_t count);

// =========================================================================
// L1-L4 Fuzzer, Delta Shrinker & Self-Play (src/verify/fuzzer.cpp)
// =========================================================================
struct FuzzOptions {
    uint64_t seed = 20261227ULL;
    uint64_t target_ticks = 200000;
    uint32_t max_ticks_per_run = 240;
    uint32_t snapshot_interval = 40;
    bool     require_l3 = true;
    bool     enable_shrink = true;
    std::string out_dir;
    std::string golden_path;
    std::vector<uint8_t> config_bytes;
    std::vector<uint8_t> data_pack_bytes;
};

struct FuzzSummary {
    uint64_t ticks_executed = 0;
    uint32_t runs_executed = 0;
    double   elapsed_ms = 0.0;
    double   ticks_per_sec = 0.0;
    uint32_t snapshot_checks = 0;
    uint32_t snapshot_mismatches = 0;
    bool     has_check_invariants_hook = false;
    bool     declares_custom_invariants = false;
    bool     missing_custom_invariants_hook = false;
    uint64_t invariant_checks_executed = 0;
    bool     found_violation = false;
    std::string violation_id;
    uint64_t failing_seed = 0;
    uint32_t failing_tick = 0;
    uint32_t original_len = 0;
    uint32_t minimal_len = 0;
    double   shrink_ms = 0.0;
    uint64_t shrink_ticks = 0;
    std::vector<AeInputEventV3> minimal_events;
    std::string minimal_tape_path;
    std::string minimal_tape_sha256;
    // L3 interaction matrix
    uint32_t l3_total_cells = 0;
    uint32_t l3_covered_cells = 0;
    uint32_t l3_required_cells = 0;
    uint32_t l3_uncovered_required = 0;
    std::vector<std::pair<std::string, uint64_t>> l3_hits;
    std::vector<std::string> l3_missing_required;
    // L4 golden check
    bool        golden_checked = false;
    bool        golden_match = true;
    uint32_t    golden_first_diff_tick = 0;
    uint32_t    golden_expected_ticks = 0;
    uint32_t    golden_compared_ticks = 0;
    uint64_t    golden_final_state_hash = 0;
    std::string golden_state_chain_sha256;
};

FuzzSummary runFuzzer(const GamePlugin& plugin, const FuzzOptions& opts);

struct SelfPlaySummary {
    uint32_t games = 0;
    uint32_t exec_finished = 0;
    uint32_t exec_paused = 0;
    uint32_t exec_error = 0;
    uint32_t p0_wins = 0;
    uint32_t p1_wins = 0;
    uint32_t draws = 0;
    uint32_t unfinished = 0;
    uint32_t deadlocks = 0;
    double   p0_win_rate = 0.0;
    uint32_t median_ticks = 0;
    uint32_t max_ticks = 0;
    bool     has_first_unfinished_seed = false;
    uint64_t first_unfinished_seed = 0;
    double   elapsed_ms = 0.0;
    std::map<uint32_t, uint32_t>    outcome_counts;
    std::map<uint32_t, std::string> outcome_names;
};

SelfPlaySummary runSelfPlay(const GamePlugin& plugin, uint64_t base_seed, uint32_t num_games, uint32_t max_ticks_per_game,
                            const std::vector<uint8_t>& config_bytes = {},
                            const std::vector<uint8_t>& data_pack_bytes = {});

// =========================================================================
// Strengthened ae-gate v1/v2 Verifier (src/verify/gate.cpp)
// =========================================================================
struct GateRunOptions {
    std::string              policy_path;
    std::string              policy_sha256;
    std::string              bundle_path;
    std::string              out_dir;
    std::string              config_path;
    std::string              data_pack_path;
    std::vector<std::string> requested_gates; // Optional explicit gate subset; empty = all policy-enabled gates
    uint32_t                 worker_timeout_ms = 5000;
    uint64_t                 worker_mem_limit_mb = 512;
};

int runAeGateV1(const GateRunOptions& opts, Json& out_stdout_summary, AeGateVerdict* out_verdict = nullptr);

// =========================================================================
// Schemas, Single Entry-Point Validator & DAG Planner (src/cli/schemas.cpp)
// =========================================================================
// Single Source of Truth (SSOT) derived directly from frozen ABI v3 struct:
// AeGameSpecV3::game_id[24] / AeInputTapeHeaderV3::game_id[24] => max 23 bytes + NUL.
inline constexpr size_t kMaxGameIdBytes = sizeof(AeGameSpecV3::game_id) - 1u;
static_assert(kMaxGameIdBytes == 23u, "SSOT game_id max length must be 23 bytes (char game_id[24] - NUL)");
static_assert(sizeof(AeInputTapeHeaderV3::game_id) - 1u == kMaxGameIdBytes,
              "AeInputTapeHeaderV3::game_id must match AeGameSpecV3::game_id");

bool isRegisteredGateName(const std::string& name) noexcept;
bool looksLikeGateName(const std::string& name) noexcept;

struct SchemaValidationIssue {
    std::string error_code; // "SCHEMA_VIOLATION", "UNKNOWN_GATE", "ZERO_CHECKS_REJECT"
    std::string path;       // JSON pointer (e.g., "/bogus_field", "/game_id")
    std::string rule;       // Schema keyword (e.g., "additionalProperties", "type", "required", "maxLength")
    std::string message;
    Json        observed;
    Json        expected;
};

struct SchemaValidationResult {
    bool                               ok = true;
    std::string                        schema_name;
    std::string                        error_code; // Empty when ok; primary structured error code when !ok
    std::vector<SchemaValidationIssue> issues;

    Json toJson() const;
};

SchemaValidationResult validateJsonAgainstSchema(const Json& doc,
                                                 const Json& schema,
                                                 const std::string& schema_name = "");
SchemaValidationResult validateDocumentBySchemaName(const Json& doc,
                                                    const std::string& schema_name);

Json buildAllSchemas();
Json buildAbiIntrospectionJson();
Json computeBuildPlan(const Json& game_spec, const Json* prev_hashes = nullptr,
                      const std::string& spec_dir = "");

} // namespace ae
