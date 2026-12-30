#pragma once
// ae/verify/deadline_analyzer.hpp — Latest-Feasible-Decision Deadline Back-Calculator (`reify deadline`).
// Structural invariants:
//   Given two legal executions p, q over canonical observation channels (authoritative state bytes/fields,
//   build_frame draw packets, 48 kHz audio PCM blocks, kinematic sockets, net projections, effect intents):
//     Delta(p, q) = { (j, i) | projected_output(p, j, i) != projected_output(q, j, i) }
//     L_safe      = min_{(j,i) in Delta} (D(j, i) - C_max(j, i))
//     L_limit     = min_{(j,i) in Delta} (D(j, i) - C_min(j, i))
//   Zero value scoring: reports exact divergence witnesses, slack intervals, and dominant bottleneck channel.

#include "ae/abi_v3.h"
#include "ae/cut_desc_v1.h"
#include "ae/json.hpp"
#include "ae/plugin_loader.hpp"
#include "ae/verify.hpp"

#include <cstdint>
#include <optional>
#include <string>
#include <vector>

namespace ae::verify {

struct ChannelTimingConfig {
    uint32_t           port_id          = 0u;
    std::string        channel_name;
    AeCutChannelKindV1 channel_kind     = AE_CUT_CHANNEL_STATE_FIELD;
    AeCutZoneV1        zone             = AE_CUT_ZONE_A;
    int64_t            base_deadline_ns = 0;          // D(j, 0) before submit_lead_ns subtraction
    int64_t            sample_period_ns = 16666667;   // Period per sample index (ns)
    int64_t            submit_lead_ns   = 0;          // Submission lead time ahead of sample timestamp (ns)
    int64_t            c_min_ns         = 0;          // Residual post-decision lower bound C_min (ns)
    int64_t            c_max_ns         = 0;          // Residual post-decision upper bound C_max (ns)
    bool               wcet_proved      = false;      // True only when c_max_ns is a verified WCET bound
    bool               shared_queue     = false;      // True if port shares a serialized submission queue
    uint32_t           queue_group_id   = 0u;

    // Optional per-sample overrides (when index i < size(), overrides affine formula / scalar C_min, C_max).
    std::vector<int64_t> explicit_deadlines_ns;
    std::vector<int64_t> explicit_c_min_ns;
    std::vector<int64_t> explicit_c_max_ns;

    [[nodiscard]] int64_t deadlineAt(uint64_t sample_index) const noexcept;
    [[nodiscard]] int64_t cMinAt(uint64_t sample_index) const noexcept;
    [[nodiscard]] int64_t cMaxAt(uint64_t sample_index) const noexcept;
};

struct ChannelStreamPair {
    ChannelTimingConfig               timing{};
    std::vector<std::vector<uint8_t>> samples_a;
    std::vector<std::vector<uint8_t>> samples_b;

    // Encode 1-float-per-sample sequences (e.g. kinematic socket Y) using exact IEEE-754 little-endian bits.
    [[nodiscard]] static ChannelStreamPair makeFloat32Channel(
        ChannelTimingConfig timing,
        const std::vector<float>& samples_a_f32,
        const std::vector<float>& samples_b_f32);

    // Slice interleaved stereo f32 PCM buffers into fixed-size frame blocks using exact IEEE-754 bits.
    [[nodiscard]] static ChannelStreamPair makeStereoPcmBlockChannel(
        ChannelTimingConfig timing,
        const std::vector<float>& stereo_a,
        const std::vector<float>& stereo_b,
        uint32_t block_frames = 128u);
};

struct DeadlineAnalysisOptions {
    std::optional<int64_t> target_decision_ns;
    AeCutConfidenceV1      confidence              = AE_CUT_CONF_OBSERVED;
    bool                   has_cut_desc            = false;
    uint64_t               cut_rules_identity_hash = 0ULL;
};

struct ChannelDivergenceReport {
    uint32_t           port_id                 = 0u;
    std::string        channel_name;
    AeCutChannelKindV1 channel_kind            = AE_CUT_CHANNEL_STATE_FIELD;
    AeCutZoneV1        zone                    = AE_CUT_ZONE_A;
    uint64_t           samples_a_count         = 0ULL;
    uint64_t           samples_b_count         = 0ULL;
    uint64_t           samples_compared        = 0ULL;
    bool               length_mismatch         = false;
    bool               diverged                = false;
    uint64_t           first_diff_sample       = 0ULL;
    uint64_t           last_diff_sample        = 0ULL;
    uint64_t           diff_sample_count       = 0ULL;
    uint64_t           first_diff_byte_offset  = 0ULL;
    std::string        first_diff_hex_a;
    std::string        first_diff_hex_b;
    int64_t            first_diff_deadline_ns  = 0;
    int64_t            channel_l_safe_ns       = 0;
    int64_t            channel_l_limit_ns      = 0;
    uint64_t           critical_sample_safe    = 0ULL;
    uint64_t           critical_sample_limit   = 0ULL;
    bool               wcet_proved             = false;
    bool               shared_queue            = false;
    uint32_t           queue_group_id          = 0u;
    std::string        stream_a_sha256;
    std::string        stream_b_sha256;

    [[nodiscard]] Json toJson() const;
};

struct DeadlineAnalysisResult {
    bool              ok                         = true;
    std::string       error_code;
    std::string       error_message;
    AeCutConfidenceV1 confidence                 = AE_CUT_CONF_OBSERVED;
    bool              has_cut_desc               = false;
    uint64_t          cut_rules_identity_hash    = 0ULL;
    bool              has_divergence             = false;
    bool              unconstrained              = false;
    bool              all_bottleneck_wcet_proved = false;
    bool              has_shared_queue_contention = false;
    int64_t           l_safe_ns                  = 0;
    int64_t           l_limit_ns                 = 0;
    std::string       l_safe_status; // "guaranteed" | "unverified_wcet" | "unconstrained"

    std::string       dominant_bottleneck_safe_channel;
    uint64_t          dominant_bottleneck_safe_sample  = 0ULL;
    std::string       dominant_bottleneck_limit_channel;
    uint64_t          dominant_bottleneck_limit_sample = 0ULL;

    bool              has_target_decision        = false;
    int64_t           target_decision_ns         = 0;
    std::string       target_verdict; // "not_requested" | "unconstrained" | "feasible_guaranteed" |
                                      // "feasible_unverified_wcet" | "indeterminate_margin" | "impossible_past_limit"

    std::vector<ChannelDivergenceReport> channels;

    [[nodiscard]] Json toJson() const;
};

// Owned copy of optional `ae_cut_v1_entry` descriptor probed from a loaded plugin.
struct ProbedCutDescriptor {
    bool                           present               = false;
    bool                           valid                 = false;
    int                            validation_rc         = AE_CUT_OK;
    uint64_t                       rules_identity_hash   = 0ULL;
    uint64_t                       compiler_profile_hash = 0ULL;
    uint32_t                       state_schema_version  = 0u;
    uint32_t                       state_bytes           = 0u;
    AeCutConfidenceV1              default_confidence    = AE_CUT_CONF_OPAQUE;
    std::vector<AeStateFieldDescV1> fields;
    std::vector<AeCutPortDescV1>    ports;
    std::vector<AeCutKernelDescV1>  kernels;
};

struct PluginDeadlineRunOptions {
    uint64_t               seed                      = 0ULL;
    bool                   override_seed             = false;
    uint32_t               max_ticks                 = 0u; // 0 => derived from tapes
    uint32_t               audio_block_frames        = 128u;
    std::vector<uint8_t>   config_bytes;
    std::vector<uint8_t>   data_pack_bytes;
    bool                   capture_state             = true;
    bool                   capture_frame             = true;
    bool                   capture_audio_pcm         = true;
    bool                   wcet_proved               = false;
    bool                   state_wcet_proved         = false;
    bool                   frame_wcet_proved         = false;
    bool                   audio_wcet_proved         = false;
    std::optional<int64_t> target_decision_ns;

    // Optional timing overrides by channel kind (when port descriptor is absent or overridden).
    // Any unverified CLI/override bound clears `wcet_proved` on that port so `feasible_guaranteed`
    // cannot be spoofed by external unverified overrides.
    bool    state_timing_overridden = false;
    int64_t state_submit_lead_ns    = 0;
    int64_t state_c_min_ns          = 0;
    int64_t state_c_max_ns          = 0;

    bool    frame_timing_overridden = false;
    int64_t frame_submit_lead_ns    = 0;
    int64_t frame_c_min_ns          = 0;
    int64_t frame_c_max_ns          = 0;

    bool    audio_timing_overridden = false;
    int64_t audio_submit_lead_ns    = 0;
    int64_t audio_c_min_ns          = 0;
    int64_t audio_c_max_ns          = 0;
};

class DeadlineAnalyzer {
public:
    // Probe optional `ae_cut_v1_entry` symbol from a loaded plugin shared object.
    [[nodiscard]] static ProbedCutDescriptor probePluginCutDesc(const GamePlugin& plugin);

    // Core multi-channel canonical stream analyzer (0-bit comparison + exact L_safe / L_limit).
    [[nodiscard]] static DeadlineAnalysisResult analyzeStreams(
        const std::vector<ChannelStreamPair>& streams,
        const DeadlineAnalysisOptions& opts = {});

    // Execute two legal ABI v3 input tapes on a plugin and compute exact multi-channel deadlines.
    [[nodiscard]] static DeadlineAnalysisResult analyzePluginTapes(
        const GamePlugin& plugin,
        const InputTapeV3Data& tape_a,
        const InputTapeV3Data& tape_b,
        const PluginDeadlineRunOptions& opts = {});

    // Build an alternative tape from tape_a by injecting/replacing a command at branch_tick.
    [[nodiscard]] static InputTapeV3Data makeBranchedTape(
        const InputTapeV3Data& base_tape,
        uint64_t branch_tick,
        const AeInputEventV3& alt_event,
        const std::vector<uint8_t>& alt_payload = {});

    // Parse and execute a declarative `reify.deadline_spec/1` JSON document.
    [[nodiscard]] static DeadlineAnalysisResult analyzeJsonSpec(const Json& spec);
};

} // namespace ae::verify
