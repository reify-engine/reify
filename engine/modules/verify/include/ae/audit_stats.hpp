#pragma once
// include/ae/audit_stats.hpp — Statistical FP/FN Audit Evaluator & Confusion Matrix (reify.audit_stats/1).
// Evaluates capability-declared normal and defect samples through real Reify verification engines
// without ever exposing ground-truth labels to the evaluator.

#include "ae/abi_v3.h"
#include "ae/diff.hpp"
#include "ae/json.hpp"
#include "ae/plugin_loader.hpp"
#include "ae/verify.hpp"

#include <cstdint>
#include <map>
#include <string>
#include <vector>

namespace ae {

struct AuditSampleConfig {
    std::string sample_id;
    std::string category;
    uint32_t    capability_flags          = 0u;
    bool        check_baseline_diff       = false;
    bool        check_cmd_reject_contract = false;
    bool        check_save_migrate        = false;
    uint64_t    seed                      = 1u;
    uint32_t    ticks                     = 30u;
    uint32_t    speed_num                 = 1u;
    uint32_t    speed_den                 = 1u;

    std::vector<uint8_t> baseline_config;
    std::vector<uint8_t> candidate_config;
    std::vector<uint8_t> data_pack;
    std::vector<AeInputEventV3> events;

    // Optional capability artifacts
    std::vector<uint8_t> mesh_aemesh_bytes;
    bool                 has_override_frame = false;
    FrameImage           override_frame;

    // Optional save migration check
    std::vector<uint8_t> save_file_bytes;
    uint32_t             save_expected_tick       = 10u;
    uint32_t             save_post_migrate_ticks  = 15u;
};

struct AuditSampleVerdict {
    std::string sample_id;
    std::string category;
    bool        passed = true; // true = normal/PASS, false = defect/REJECT
    std::vector<std::string> triggered_rules;
    double      elapsed_ms = 0.0;
};

struct CategoryConfusion {
    std::string category;
    bool        is_defect_category = false;
    uint32_t    total = 0u;
    uint32_t    tp    = 0u;
    uint32_t    tn    = 0u;
    uint32_t    fp    = 0u;
    uint32_t    fn    = 0u;
    std::map<std::string, uint32_t> rule_hits;
};

struct AuditConfusionReport {
    uint32_t total_samples = 0u;
    uint32_t normal_total  = 0u;
    uint32_t defect_total  = 0u;
    uint32_t tp            = 0u;
    uint32_t tn            = 0u;
    uint32_t fp            = 0u;
    uint32_t fn            = 0u;
    double   fp_rate       = 0.0;
    double   fn_rate       = 0.0;
    double   precision     = 0.0;
    double   recall        = 0.0;
    double   f1            = 0.0;
    double   accuracy      = 0.0;
    double   total_ms      = 0.0;
    std::vector<CategoryConfusion> categories;
    std::vector<std::string> false_positive_ids;
    std::vector<std::string> false_negative_ids;
    std::string verdicts_sha256;

    void record(const AuditSampleVerdict& verdict, bool ground_truth_is_defect);
    void finalize();
    Json toJson() const;
};

// Pure label-blind verifier: never sees whether a sample is normal or defective.
AuditSampleVerdict evaluateAuditSample(const GamePlugin& baseline_plugin,
                                       const GamePlugin& candidate_plugin,
                                       const AuditSampleConfig& sample);

} // namespace ae
