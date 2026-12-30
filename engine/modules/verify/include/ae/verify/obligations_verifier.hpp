#pragma once
// ae/verify/obligations_verifier.hpp — Future-Distinction Save-Pair Hyperproperty Verifier (`reify obligations`).
// Structural invariants:
//   Prevents multi-session choice-bit evaporation & premature secret leakage across save migrations:
//     - `keep`:     pre-reveal projections (state mask / frame / PCM / public view) MUST be 0-bit identical
//                   -> catches `leak_detected` with exact first counterexample.
//     - `separate`: follow-up policies MUST distinguish pair within horizon H on required channels
//                   (supports 2-run single-version and 4-run old-vs-new save-migration comparison)
//                   -> catches `lost_distinction`.
//     - Deterministic Greedy Set-Cover (exact 128-bit integer cost/gain ratio, lexicographical tie-break)
//       computes the minimal verification tape set to hand off to the next AI session.
//   Zero value scoring: reports pure structural preservation/distinction verdicts and witnesses.

#include "ae/abi_v3.h"
#include "ae/cut_desc_v1.h"
#include "ae/json.hpp"
#include "ae/plugin_loader.hpp"
#include "ae/verify.hpp"

#include <cstdint>
#include <functional>
#include <map>
#include <string>
#include <vector>

namespace ae::verify {

enum class ProjectionChannelKind : uint8_t {
    StateMask  = 0u,
    FrameDraw  = 1u,
    AudioPcm   = 2u,
    PublicView = 3u,
    Outcome    = 4u,
};

[[nodiscard]] const char* projectionChannelName(ProjectionChannelKind k) noexcept;
[[nodiscard]] ProjectionChannelKind parseProjectionChannelName(const std::string& name);

struct ObligationByteRange {
    uint32_t offset = 0u;
    uint32_t length = 0u;
};

enum class ObligationVerdict : uint8_t {
    Matched             = 0u,
    LeakDetected        = 1u,
    LostDistinction     = 2u,
    Unreachable         = 3u,
    Retired             = 4u,
    Unknown             = 5u,
    ObservationOverflow = 6u,
};

[[nodiscard]] const char* obligationVerdictName(ObligationVerdict v) noexcept;

enum class MatrixCellStatus : uint8_t {
    Distinguishes = 0u,
    Identical     = 1u,
    Inapplicable  = 2u,
    Unverified    = 3u,
};

[[nodiscard]] const char* matrixCellStatusName(MatrixCellStatus s) noexcept;

struct DivergenceWitness {
    bool                  found       = false;
    ProjectionChannelKind channel     = ProjectionChannelKind::PublicView;
    uint64_t              tick        = 0ULL;
    uint64_t              byte_offset = 0ULL;
    std::string           digest_a;
    std::string           digest_b;
    std::string           hex_a;
    std::string           hex_b;

    [[nodiscard]] Json toJson() const;
};

struct KeepContractSpec {
    bool                               enabled = true;
    uint32_t                           keep_ticks = 0u; // 0 => check checkpoint only; >0 => also step pre-reveal ticks
    std::vector<ProjectionChannelKind> channels;        // Empty => {PublicView, FrameDraw, AudioPcm}
    std::vector<ObligationByteRange>   state_mask;      // Used when StateMask is in channels
    InputTapeV3Data                    pre_reveal_tape; // Optional inputs during keep_ticks
};

struct SeparateContractSpec {
    bool                               enabled       = true;
    uint32_t                           horizon_ticks = 16u;
    std::vector<ProjectionChannelKind> channels;        // Empty => {PublicView, FrameDraw, AudioPcm} (+ cut_desc public fields if present)
    std::vector<ObligationByteRange>   state_mask;      // Used when StateMask is in channels
    std::vector<std::string>           candidate_policy_ids; // Empty => evaluate all policies
};

struct FollowUpPolicySpec {
    std::string     policy_id;
    uint64_t        cost      = 1ULL; // Execution cost weight (>= 1)
    InputTapeV3Data tape;             // Follow-up events starting at tick 0 after checkpoint
    uint32_t        max_ticks = 0u;   // 0 => use pair's separate.horizon_ticks
};

struct ObligationPairSpec {
    std::string          pair_id;
    bool                 retired = false;
    std::string          retired_reason;
    InputTapeV3Data      history_a;
    InputTapeV3Data      history_b;
    uint32_t             history_ticks = 0u; // 0 => derived from history_a / history_b
    uint64_t             seed          = 0ULL;
    bool                 override_seed = false;
    KeepContractSpec     keep{};
    SeparateContractSpec separate{};
};

struct ObligationsRunOptions {
    std::vector<uint8_t> config_bytes;
    std::vector<uint8_t> data_pack_bytes;
    bool                 enforce_old_separation = false; // If true in 4-run mode, fail if old didn't separate either
};

// Result for one (pair, policy) matrix cell
struct MatrixCellResult {
    std::string       pair_id;
    std::string       policy_id;
    MatrixCellStatus  status                  = MatrixCellStatus::Unverified;
    DivergenceWitness witness{};
    // 4-run cross-version telemetry (populated when old_plugin / old_version is supplied)
    bool              four_run_checked        = false;
    MatrixCellStatus  old_status              = MatrixCellStatus::Unverified;
    DivergenceWitness old_witness{};
    bool              regression_lost_in_new  = false;

    [[nodiscard]] Json toJson() const;
};

struct PairVerificationResult {
    std::string                   pair_id;
    ObligationVerdict             verdict                  = ObligationVerdict::Unknown;
    bool                          retired                  = false;
    std::string                   retired_reason;
    bool                          four_run_mode            = false;
    bool                          reachable                = true;
    std::string                   unreachable_reason;
    bool                          observation_overflow     = false;
    std::string                   overflow_reason;
    bool                          keep_checked             = false;
    bool                          keep_ok                  = true;
    DivergenceWitness             leak_witness{};
    bool                          separate_enabled         = true;
    bool                          separate_checked         = false;
    bool                          separate_ok              = true;
    bool                          cross_version_regression = false;
    std::vector<std::string>      distinguishing_policies;
    std::vector<MatrixCellResult> cells;

    [[nodiscard]] Json toJson() const;
};

// Deterministic Greedy Set-Cover types
struct SetCoverPolicyCost {
    std::string policy_id;
    uint64_t    cost = 1ULL;
};

struct SetCoverStep {
    std::string              policy_id;
    uint64_t                 cost = 1ULL;
    std::vector<std::string> newly_covered_pairs;

    [[nodiscard]] Json toJson() const;
};

struct GreedySetCoverResult {
    std::vector<SetCoverStep> selected_steps;
    std::vector<std::string>  selected_policy_ids;
    uint64_t                  total_selected_cost   = 0ULL;
    uint64_t                  total_active_pairs    = 0ULL;
    uint64_t                  covered_pair_count    = 0ULL;
    std::vector<std::string>  uncovered_pairs;
    bool                      all_obligations_covered = true;

    [[nodiscard]] Json toJson() const;
};

struct ObligationsVerifyResult {
    bool                                ok                      = true;
    std::string                         error_code;
    std::string                         error_message;
    bool                                four_run_mode           = false;
    uint64_t                            total_pairs             = 0ULL;
    uint64_t                            matched_count           = 0ULL;
    uint64_t                            leak_detected_count     = 0ULL;
    uint64_t                            lost_distinction_count  = 0ULL;
    uint64_t                            unreachable_count          = 0ULL;
    uint64_t                            observation_overflow_count = 0ULL;
    uint64_t                            retired_count              = 0ULL;
    std::vector<PairVerificationResult> pairs;
    GreedySetCoverResult                minimal_verification_set{};

    [[nodiscard]] Json toJson() const;
};

// Pre-computed observation traces for canonical model / JSON spec verification
struct CanonicalPairObservation {
    std::string                                        pair_id;
    bool                                               retired = false;
    std::string                                        retired_reason;
    bool                                               reachable = true;
    std::string                                        unreachable_reason;
    bool                                               observation_overflow = false;
    std::string                                        overflow_reason;
    bool                                               four_run_mode = false;
    bool                                               separate_enabled = true;

    // Pre-reveal keep observations per tick: channel -> samples[tick] = raw bytes
    std::map<ProjectionChannelKind, std::vector<std::vector<uint8_t>>> keep_a;
    std::map<ProjectionChannelKind, std::vector<std::vector<uint8_t>>> keep_b;

    // Follow-up policy observations: policy_id -> (applicable, channel -> samples[tick])
    struct PolicyTrace {
        bool applicable = true;
        std::map<ProjectionChannelKind, std::vector<std::vector<uint8_t>>> trace_a;
        std::map<ProjectionChannelKind, std::vector<std::vector<uint8_t>>> trace_b;
    };
    std::map<std::string, PolicyTrace> new_policy_traces;
    std::map<std::string, PolicyTrace> old_policy_traces; // Populated in 4-run mode
};

class ObligationsVerifier {
public:
    // Deterministic Greedy Set-Cover (exact 128-bit integer cost/gain ratio, lexicographical tie-break on policy_id).
    [[nodiscard]] static GreedySetCoverResult solveGreedySetCover(
        const std::vector<PairVerificationResult>& pairs,
        const std::vector<SetCoverPolicyCost>& policies);

    // Verify canonical pre-collected observation pairs (2-run or 4-run) + compute minimal greedy set cover.
    [[nodiscard]] static ObligationsVerifyResult verifyCanonicalObservations(
        const std::vector<CanonicalPairObservation>& observations,
        const std::vector<SetCoverPolicyCost>& policies,
        bool enforce_old_separation = false);

    // Execute real ABI v3 plugin(s) (2-run when old_plugin == nullptr; 4-run save+migrate when old_plugin != nullptr).
    [[nodiscard]] static ObligationsVerifyResult verifyPlugins(
        const GamePlugin& new_plugin,
        const GamePlugin* old_plugin,
        const std::vector<ObligationPairSpec>& pairs,
        const std::vector<FollowUpPolicySpec>& policies,
        const ObligationsRunOptions& opts = {});

    // Parse and verify declarative `reify.obligations_spec/1` JSON document.
    [[nodiscard]] static ObligationsVerifyResult verifyJsonSpec(
        const Json& spec,
        const GamePlugin* cli_new_plugin = nullptr,
        const GamePlugin* cli_old_plugin = nullptr);
};

} // namespace ae::verify
