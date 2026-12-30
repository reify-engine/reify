// src/verify/gate.cpp — Hardened `ae-gate` Deterministic Verification Compiler (Pure Genre-Neutral Core).
// Enforces:
//   - Independent sandboxed child-process verification (`ae_plugin_worker`), zero in-process dlopen
//   - Single-fd zero-TOCTOU SHA-256 verification of all artifacts
//   - Strict Fail-Closed policy & bundle schema enforcement (`additionalProperties: false`, capability allow-list)
//   - Capability-declared selective gates (`ae.policy/2` + `ae.bundle/3`, plus backward-compat `ae.policy/1`)
//   - Policy numeric sanity bounds
//   - Visual degeneracy rejection (blocks CE-1 solid/gradient frames even with MAE=0)
//   - External read-only ref frame hash pinning (blocks CE-4 self-copied frame_ref)
//   - High-density 3D mesh minimum triangle enforcement (blocks CE-2 12-tri fake cube)
//   - Always emits `"visual_quality": "not_measured"` in every report and receipt summary

#include "ae/verify.hpp"
#include "ae/abi_v3.h"
#include "ae/core/hash.hpp"
#include "ae/fd_io.hpp"
#include "ae/sandbox.hpp"
#include "ae/sha256.hpp"

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <limits>
#include <set>
#include <stdexcept>
#include <string>
#include <vector>

namespace ae {

namespace fs = std::filesystem;

namespace {

constexpr int64_t kMaxFuzzTicks              = 100000000LL;
constexpr int64_t kMaxSelfplayGames          = 1000000LL;
constexpr int64_t kMaxMedianTicks            = 100000000LL;
constexpr int64_t kMaxSaveMigrateVerifyTicks = 10000000LL;
constexpr int64_t kMaxSafeEvidenceCount      = 1000000000000LL;

bool isHex64(const std::string& s) {
    if (s.size() != 64) return false;
    for (char c : s) {
        if (!((c >= '0' && c <= '9') || (c >= 'a' && c <= 'f'))) return false;
    }
    return true;
}

bool isHex16Prefixed(const std::string& s) {
    if (s.size() != 18 || s[0] != '0' || s[1] != 'x') return false;
    for (size_t i = 2; i < 18; ++i) {
        char c = s[i];
        if (!((c >= '0' && c <= '9') || (c >= 'a' && c <= 'f'))) return false;
    }
    return true;
}

bool isFiniteInRange(double v, double lo, double hi) {
    return std::isfinite(v) && v >= lo && v <= hi;
}

int64_t saturatingAddI64(int64_t a, int64_t b) {
    if (a >= std::numeric_limits<int64_t>::max() - b) {
        return std::numeric_limits<int64_t>::max();
    }
    return a + b;
}

bool readBoundedNonNegInt(const Json& obj, const char* key, int64_t max_val,
                          int64_t& out_val, Json& out_observed) {
    if (!obj.isObject() || !obj.has(key)) {
        out_observed = Json(nullptr);
        return false;
    }
    const Json& v = obj.at(key);
    out_observed = v;
    if (!v.isInt()) return false;
    const int64_t n = v.asInt();
    if (n < 0 || n > max_val) return false;
    out_val = n;
    return true;
}

bool readFiniteNonNegDouble(const Json& obj, const char* key,
                            double& out_val, Json& out_observed) {
    if (!obj.isObject() || !obj.has(key)) {
        out_observed = Json(nullptr);
        return false;
    }
    const Json& v = obj.at(key);
    out_observed = v;
    if (!v.isNumber()) return false;
    const double d = v.asDouble();
    if (!std::isfinite(d) || d < 0.0) return false;
    out_val = d;
    return true;
}

bool readFiniteDoubleInRange(const Json& obj, const char* key, double lo, double hi,
                             double& out_val, Json& out_observed) {
    if (!obj.isObject() || !obj.has(key)) {
        out_observed = Json(nullptr);
        return false;
    }
    const Json& v = obj.at(key);
    out_observed = v;
    if (!v.isNumber()) return false;
    const double d = v.asDouble();
    if (!isFiniteInRange(d, lo, hi)) return false;
    out_val = d;
    return true;
}

bool isValidWorstPose(const Json& obj, Json& out_observed) {
    if (!obj.isObject() || !obj.has("worst_pose")) {
        out_observed = Json(nullptr);
        return false;
    }
    const Json& v = obj.at("worst_pose");
    out_observed = v;
    if (v.isString()) return !v.asString().empty();
    if (v.isInt()) return v.asInt() >= 0 && v.asInt() <= kMaxSafeEvidenceCount;
    return false;
}

struct GateAccumulator {
    std::array<std::string, 7> status = {
        "not_run", "not_run", "not_run", "not_run", "not_run", "not_run", "not_run"
    };
    std::array<uint32_t, 7> checks_executed = {0u, 0u, 0u, 0u, 0u, 0u, 0u};
    bool check_save_migrate = false;
    bool contract_failed = false;
    std::string primary_error_code;
    Json failures = Json::array();
    Json counterexamples = Json::object();
    Json warnings = Json::array();

    static int gateIndex(const std::string& g) {
        if (g == "G1") return 0;
        if (g == "G2") return 1;
        if (g == "G3") return 2;
        if (g == "G4") return 3;
        if (g == "G5") return 4;
        if (g == "G6") return 5;
        if (g == "G_SAVE_MIGRATE" || g == "save_migrate") return 6;
        throw std::runtime_error("UNKNOWN_GATE: Unknown gate ID: " + g);
    }

    static const char* gateName(size_t idx) {
        static constexpr const char* kNames[7] = {
            "G1", "G2", "G3", "G4", "G5", "G6", "G_SAVE_MIGRATE"
        };
        return kNames[idx];
    }

    void recordErrorCode(const std::string& code) {
        if (primary_error_code.empty() && !code.empty()) {
            primary_error_code = code;
        }
    }

    void skipGate(const std::string& gate) {
        int idx = gateIndex(gate);
        if (status[static_cast<size_t>(idx)] != "reject") {
            status[static_cast<size_t>(idx)] = "skipped_by_capability";
        }
    }

    void markNotRun(const std::string& gate) {
        int idx = gateIndex(gate);
        if (status[static_cast<size_t>(idx)] != "reject") {
            status[static_cast<size_t>(idx)] = "not_run";
        }
    }

    void check(const std::string& gate, const std::string& rule, bool ok,
               const Json& observed, const Json& budget,
               const Json& witness = Json::object(),
               const std::string& error_code = "") {
        int idx = gateIndex(gate);
        ++checks_executed[static_cast<size_t>(idx)];
        if (ok) {
            if (status[static_cast<size_t>(idx)] == "not_run") {
                status[static_cast<size_t>(idx)] = "pass";
            }
            return;
        }
        status[static_cast<size_t>(idx)] = "reject";
        Json item = Json::object();
        item["gate"] = gate;
        item["rule"] = rule;
        if (!error_code.empty()) {
            item["error_code"] = error_code;
            recordErrorCode(error_code);
        }
        item["observed"] = observed;
        item["budget"] = budget;
        if (!witness.isNull() && (!witness.isObject() || !witness.asObject().empty())) {
            item["witness"] = witness;
        }
        failures.push(item);
        if (!counterexamples.has(gate)) {
            counterexamples[gate] = item;
        }
    }

    void checkContract(const std::string& gate_for_status, bool mark_gate_status,
                       const std::string& rule, bool ok,
                       const Json& observed, const Json& budget,
                       const Json& witness = Json::object(),
                       const std::string& error_code = "") {
        if (mark_gate_status) {
            check(gate_for_status, rule, ok, observed, budget, witness, error_code);
            return;
        }
        if (ok) return;
        contract_failed = true;
        Json item = Json::object();
        item["gate"] = "CONTRACT";
        item["rule"] = rule;
        if (!error_code.empty()) {
            item["error_code"] = error_code;
            recordErrorCode(error_code);
        }
        item["observed"] = observed;
        item["budget"] = budget;
        if (!witness.isNull() && (!witness.isObject() || !witness.asObject().empty())) {
            item["witness"] = witness;
        }
        failures.push(item);
        if (!counterexamples.has("CONTRACT")) {
            counterexamples["CONTRACT"] = item;
        }
    }

    void enforceActiveChecks(const std::array<bool, 7>& active_gates) {
        for (size_t i = 0; i < 7; ++i) {
            if (!active_gates[i]) continue;
            if (checks_executed[i] == 0u) {
                check(gateName(i), "gate.zero_checks_executed", false,
                      0, ">= 1", Json::object(), "ZERO_CHECKS_REJECT");
            }
        }
    }

    Json checksRunJson(bool include_save_migrate) const {
        Json c = Json::object();
        for (size_t i = 0; i < 6; ++i) {
            c[gateName(i)] = static_cast<int64_t>(checks_executed[i]);
        }
        if (include_save_migrate) {
            c["G_SAVE_MIGRATE"] = static_cast<int64_t>(checks_executed[6]);
        }
        return c;
    }

    static bool isPassingStatus(const std::string& st) {
        return st == "pass" || st == "skipped_by_capability";
    }

    bool allPass(const std::array<bool, 7>& active_gates) const {
        if (contract_failed) return false;
        bool any_real_pass = false;
        for (size_t i = 0; i < 7; ++i) {
            if (active_gates[i]) {
                if (status[i] != "pass" || checks_executed[i] == 0u) return false;
                any_real_pass = true;
            } else if (status[i] == "reject") {
                return false;
            }
        }
        return any_real_pass;
    }
};

// Opens artifact ONCE (open->fstat->read->SHA-256 on same fd), checks size & SHA-256,
// and returns the verified in-memory bytes (+ optional open rewound fd) with zero TOCTOU.
CheckedFile loadVerifiedArtifact(const fs::path& base_dir, const std::string& label,
                                 const Json& entry, bool keep_fd = false) {
    if (!entry.isObject()) throw std::runtime_error("Bundle artifact '" + label + "' must be object");
    std::string rel = entry.at("path").asString();
    std::string expected_sha = entry.at("sha256").asString();
    uint64_t expected_bytes = entry.at("bytes").asU64();
    if (!isHex64(expected_sha)) throw std::runtime_error("Invalid sha256 hex for artifact: " + label);
    if (rel.empty() || rel.find("..") != std::string::npos || rel[0] == '/') {
        throw std::runtime_error("Unsafe artifact relative path for " + label + ": " + rel);
    }
    fs::path p = base_dir / rel;
    CheckedFile cf = readRegularFileOnce(p.string(), keep_fd);
    if (cf.size != expected_bytes) {
        throw std::runtime_error("Bundle artifact byte-size mismatch (" + label + "): expected " +
                                 std::to_string(expected_bytes) + ", got " + std::to_string(cf.size));
    }
    if (cf.sha256 != expected_sha) {
        throw std::runtime_error("Bundle artifact SHA-256 tamper detected (" + label + "): expected " +
                                 expected_sha + ", got " + cf.sha256);
    }
    return cf;
}

// Enforce hard numeric sanity bounds on policy budgets so out-of-range policy values are ALWAYS REJECTED (exit 1)!
void validatePolicySanityBounds(const Json& policy,
                                bool check_g2, bool check_g3, bool check_g4,
                                GateAccumulator& acc) {
    if (check_g2 && policy.has("G2") && policy.at("G2").isObject()) {
        const Json& p2 = policy.at("G2");
        if (p2.has("max_penetration_mm")) {
            double v = p2.at("max_penetration_mm").asDouble();
            acc.check("G2", "policy.max_penetration_mm_out_of_bounds",
                      isFiniteInRange(v, 0.0, 50.0), v, Json(Json::Array{0.0, 50.0}));
        }
        if (p2.has("min_area_ratio")) {
            double v = p2.at("min_area_ratio").asDouble();
            acc.check("G2", "policy.min_area_ratio_out_of_bounds",
                      isFiniteInRange(v, 0.01, 1.0), v, Json(Json::Array{0.01, 1.0}));
        }
        if (p2.has("max_area_ratio")) {
            double v = p2.at("max_area_ratio").asDouble();
            acc.check("G2", "policy.max_area_ratio_out_of_bounds",
                      isFiniteInRange(v, 1.0, 10.0), v, Json(Json::Array{1.0, 10.0}));
        }
    }
    if (check_g3 && policy.has("G3") && policy.at("G3").isObject()) {
        const Json& p3 = policy.at("G3");
        if (p3.has("max_cancel_um")) {
            double v = p3.at("max_cancel_um").asDouble();
            acc.check("G3", "policy.max_cancel_um_out_of_bounds",
                      isFiniteInRange(v, 0.0, 5000.0), v, Json(Json::Array{0.0, 5000.0}));
        }
        for (const char* off_key : {"max_sample_offset", "max_contact_sample_offset"}) {
            if (p3.has(off_key)) {
                int64_t v = p3.at(off_key).asInt();
                acc.check("G3", "policy.max_sample_offset_out_of_bounds",
                          v >= 0 && v <= 480, v, Json(Json::Array{0, 480}));
            }
        }
    }
    if (check_g4 && policy.has("G4") && policy.at("G4").isObject()) {
        const Json& p4 = policy.at("G4");
        if (p4.has("max_rgb_mae8")) {
            double v = p4.at("max_rgb_mae8").asDouble();
            acc.check("G4", "policy.max_rgb_mae8_out_of_bounds",
                      isFiniteInRange(v, 0.0, 32.0), v, Json(Json::Array{0.0, 32.0}));
        }
    }
}

struct PolicyCapabilities {
    bool cap_3d_scene = true;
    bool cap_rigged_character = true;
    bool cap_text_ui = true;
    bool cap_audio = true;
    bool cap_versus_balance = true;
    bool cap_custom_invariants = true;
    bool cap_save_migrate = false;
    bool explicit_declared = false;
};

const std::set<std::string>& allowedPolicyTopLevelKeys() {
    static const std::set<std::string> kAllowed = {
        "version", "capabilities", "save_migrate",
        "G1", "G2", "G3", "G4", "G5", "G6",
        "G_SAVE_MIGRATE", "sandbox"
    };
    return kAllowed;
}

const std::set<std::string>& allowedBundleTopLevelKeys() {
    static const std::set<std::string> kAllowed = {
        "version", "game_id", "run_id", "abi_version", "abi_layout_hash",
        "plugin_sha256", "input_tape_sha256", "config_xxh3_64", "data_pack_xxh3_64",
        "tick_count", "sample_rate", "audio_frames", "artifacts"
    };
    return kAllowed;
}

const std::set<std::string>& allowedPolicyCapabilities() {
    static const std::set<std::string> kKnown = {
        "3d_scene", "rigged_character", "3d_character",
        "text_ui", "audio", "versus_balance", "custom_invariants", "save_migrate"
    };
    return kKnown;
}

void pushSchemaFailure(Json& failures, Json& counterexamples,
                       const std::string& scope, const std::string& rule,
                       const Json& observed, const Json& budget,
                       const std::string& error_code = "SCHEMA_VIOLATION") {
    Json item = Json::object();
    item["gate"] = scope;
    item["rule"] = rule;
    if (!error_code.empty()) {
        item["error_code"] = error_code;
    }
    item["observed"] = observed;
    item["budget"] = budget;
    failures.push(item);
    if (!counterexamples.has(scope)) {
        counterexamples[scope] = item;
    }
}

std::string primaryFailureErrorCode(const Json& failures, const std::string& fallback = "") {
    if (!failures.isArray()) return fallback;
    // Prefer specific high-signal entry error codes (UNKNOWN_GATE, ZERO_CHECKS_REJECT) over generic SCHEMA_VIOLATION.
    for (const char* priority : {"UNKNOWN_GATE", "ZERO_CHECKS_REJECT"}) {
        for (const auto& item : failures.asArray()) {
            if (item.isObject() && item.has("error_code") && item.at("error_code").isString() &&
                item.at("error_code").asString() == priority) {
                return priority;
            }
        }
    }
    for (const auto& item : failures.asArray()) {
        if (item.isObject() && item.has("error_code") && item.at("error_code").isString() &&
            !item.at("error_code").asString().empty()) {
            return item.at("error_code").asString();
        }
    }
    return fallback;
}

bool validateStrictPolicySchema(const Json& policy,
                                std::string& out_policy_ver,
                                PolicyCapabilities& out_caps,
                                Json& out_failures,
                                Json& out_counterexamples) {
    if (!policy.isObject()) {
        pushSchemaFailure(out_failures, out_counterexamples,
                          "policy", "policy.invalid_type", "non_object", "object",
                          "SCHEMA_VIOLATION");
        return false;
    }

    // Strict additionalProperties: false matching policy.schema.json
    const auto& allowed_keys = allowedPolicyTopLevelKeys();
    for (const auto& [k, _] : policy.asObject()) {
        if (allowed_keys.count(k) == 0u) {
            const bool unknown_gate = looksLikeGateName(k) && !isRegisteredGateName(k);
            pushSchemaFailure(out_failures, out_counterexamples,
                              "policy", "policy.additional_property_rejected",
                              k,
                              unknown_gate ? "registered gate id in {G1..G6, G_SAVE_MIGRATE}"
                                           : "policy.schema.json additionalProperties=false",
                              unknown_gate ? "UNKNOWN_GATE" : "SCHEMA_VIOLATION");
        }
    }

    if (!policy.has("version") || !policy.at("version").isString()) {
        pushSchemaFailure(out_failures, out_counterexamples,
                          "policy", "policy.missing_or_invalid_version",
                          policy.has("version") ? policy.at("version") : Json(nullptr),
                          Json(Json::Array{"ae.policy/1", "ae.policy/2"}),
                          "SCHEMA_VIOLATION");
        return false;
    }
    out_policy_ver = policy.at("version").asString();
    if (out_policy_ver != "ae.policy/1" && out_policy_ver != "ae.policy/2") {
        pushSchemaFailure(out_failures, out_counterexamples,
                          "policy", "policy.unsupported_version",
                          out_policy_ver,
                          Json(Json::Array{"ae.policy/1", "ae.policy/2"}),
                          "SCHEMA_VIOLATION");
    }

    out_caps = PolicyCapabilities{};
    const auto& known_caps = allowedPolicyCapabilities();
    auto applyCap = [&](const std::string& c, bool val) {
        if (known_caps.count(c) == 0u) {
            Json allowed_arr = Json::array();
            for (const auto& ak : known_caps) allowed_arr.push(ak);
            pushSchemaFailure(out_failures, out_counterexamples,
                              "policy", "policy.unknown_capability",
                              c, allowed_arr, "SCHEMA_VIOLATION");
            return;
        }
        if (c == "3d_scene") out_caps.cap_3d_scene = val;
        else if (c == "rigged_character" || c == "3d_character") {
            if (val) out_caps.cap_rigged_character = true;
        }
        else if (c == "text_ui") out_caps.cap_text_ui = val;
        else if (c == "audio") out_caps.cap_audio = val;
        else if (c == "versus_balance") out_caps.cap_versus_balance = val;
        else if (c == "custom_invariants") out_caps.cap_custom_invariants = val;
        else if (c == "save_migrate") out_caps.cap_save_migrate = val;
    };

    if (out_policy_ver == "ae.policy/2" || policy.has("capabilities")) {
        if (!policy.has("capabilities") || !policy.at("capabilities").isArray()) {
            pushSchemaFailure(out_failures, out_counterexamples,
                              "policy", "policy.missing_or_invalid_capabilities",
                              policy.has("capabilities") ? policy.at("capabilities") : Json(nullptr),
                              "non_empty_array_of_strings", "SCHEMA_VIOLATION");
        } else {
            out_caps.explicit_declared = true;
            out_caps.cap_3d_scene = false;
            out_caps.cap_rigged_character = false;
            out_caps.cap_text_ui = false;
            out_caps.cap_audio = false;
            out_caps.cap_versus_balance = false;
            out_caps.cap_custom_invariants = false;
            out_caps.cap_save_migrate = false;

            const auto& arr = policy.at("capabilities").asArray();
            if (arr.empty()) {
                pushSchemaFailure(out_failures, out_counterexamples,
                                  "policy", "policy.empty_capabilities",
                                  0, "minItems=1", "ZERO_CHECKS_REJECT");
            }
            for (const auto& cj : arr) {
                if (!cj.isString()) {
                    pushSchemaFailure(out_failures, out_counterexamples,
                                      "policy", "policy.invalid_capability_entry",
                                      cj, "string", "SCHEMA_VIOLATION");
                } else {
                    applyCap(cj.asString(), true);
                }
            }
        }
    }

    if (policy.has("save_migrate")) {
        if (!policy.at("save_migrate").isBool()) {
            pushSchemaFailure(out_failures, out_counterexamples,
                              "policy", "policy.invalid_save_migrate_flag",
                              policy.at("save_migrate"), "boolean", "SCHEMA_VIOLATION");
        } else if (policy.at("save_migrate").asBool()) {
            out_caps.cap_save_migrate = true;
        }
    }

    // Enforce EVERY nested schema constraint matching policy.schema.json (Draft 2020-12 1:1 parity)
    if (policy.has("G1")) {
        if (!policy.at("G1").isObject()) {
            pushSchemaFailure(out_failures, out_counterexamples, "policy", "policy.G1.invalid_type",
                              policy.at("G1"), "object");
        } else {
            const Json& g1 = policy.at("G1");
            if (!g1.has("min_ticks") || !g1.at("min_ticks").isInt() ||
                g1.at("min_ticks").asInt() < 1 || g1.at("min_ticks").asInt() > kMaxFuzzTicks) {
                pushSchemaFailure(out_failures, out_counterexamples, "policy", "policy.G1.invalid_min_ticks",
                                  g1.has("min_ticks") ? g1.at("min_ticks") : Json(nullptr),
                                  "integer in [1, 100000000]");
            }
            if (!g1.has("require_all_l3_cells") || !g1.at("require_all_l3_cells").isBool()) {
                pushSchemaFailure(out_failures, out_counterexamples, "policy", "policy.G1.invalid_require_all_l3_cells",
                                  g1.has("require_all_l3_cells") ? g1.at("require_all_l3_cells") : Json(nullptr), "boolean");
            }
            const bool req_l3 = g1.has("require_all_l3_cells") && g1.at("require_all_l3_cells").isBool() &&
                                g1.at("require_all_l3_cells").asBool();
            if (g1.has("independent_fuzz_ticks") &&
                (!g1.at("independent_fuzz_ticks").isInt() ||
                 g1.at("independent_fuzz_ticks").asInt() < 1 ||
                 g1.at("independent_fuzz_ticks").asInt() > kMaxFuzzTicks)) {
                pushSchemaFailure(out_failures, out_counterexamples, "policy", "policy.G1.invalid_independent_fuzz_ticks",
                                  g1.at("independent_fuzz_ticks"), "integer in [1, 100000000]");
            }
            if (g1.has("required_l3_cells")) {
                if (!g1.at("required_l3_cells").isArray()) {
                    pushSchemaFailure(out_failures, out_counterexamples, "policy", "policy.G1.invalid_required_l3_cells",
                                      g1.at("required_l3_cells"), "array of strings");
                } else {
                    const auto& l3arr = g1.at("required_l3_cells").asArray();
                    if (req_l3 && l3arr.empty()) {
                        pushSchemaFailure(out_failures, out_counterexamples, "policy",
                                          "policy.G1.empty_required_l3_cells",
                                          0, "minItems=1 when require_all_l3_cells=true",
                                          "ZERO_CHECKS_REJECT");
                    }
                    for (const auto& item : l3arr) {
                        if (!item.isString()) {
                            pushSchemaFailure(out_failures, out_counterexamples, "policy",
                                              "policy.G1.invalid_required_l3_cells_item", item, "string");
                            break;
                        }
                    }
                }
            }
            if (g1.has("required_l3_cells_by_game")) {
                if (!g1.at("required_l3_cells_by_game").isObject()) {
                    pushSchemaFailure(out_failures, out_counterexamples, "policy",
                                      "policy.G1.invalid_required_l3_cells_by_game",
                                      g1.at("required_l3_cells_by_game"), "object mapping game_id -> array of strings");
                } else {
                    for (const auto& [gk, gv] : g1.at("required_l3_cells_by_game").asObject()) {
                        if (!gv.isArray()) {
                            pushSchemaFailure(out_failures, out_counterexamples, "policy",
                                              "policy.G1.invalid_required_l3_cells_by_game_entry",
                                              gk, "array of strings");
                            break;
                        }
                        if (req_l3 && gv.asArray().empty()) {
                            pushSchemaFailure(out_failures, out_counterexamples, "policy",
                                              "policy.G1.empty_required_l3_cells_by_game_entry",
                                              gk, "minItems=1 when require_all_l3_cells=true",
                                              "ZERO_CHECKS_REJECT");
                        }
                        bool bad_item = false;
                        for (const auto& item : gv.asArray()) {
                            if (!item.isString()) {
                                pushSchemaFailure(out_failures, out_counterexamples, "policy",
                                                  "policy.G1.invalid_required_l3_cells_by_game_item",
                                                  gk, "string");
                                bad_item = true;
                                break;
                            }
                        }
                        if (bad_item) break;
                    }
                }
            }
        }
    }
    if (policy.has("G2")) {
        if (!policy.at("G2").isObject()) {
            pushSchemaFailure(out_failures, out_counterexamples, "policy", "policy.G2.invalid_type",
                              policy.at("G2"), "object");
        } else {
            const Json& g2 = policy.at("G2");
            if (!g2.has("max_penetration_mm") || !g2.at("max_penetration_mm").isNumber()) {
                pushSchemaFailure(out_failures, out_counterexamples, "policy",
                                  "policy.G2.missing_or_invalid_max_penetration_mm",
                                  g2.has("max_penetration_mm") ? g2.at("max_penetration_mm") : Json(nullptr),
                                  "number in [0, 50]");
            } else if (!isFiniteInRange(g2.at("max_penetration_mm").asDouble(), 0.0, 50.0)) {
                pushSchemaFailure(out_failures, out_counterexamples, "policy",
                                  "policy.max_penetration_mm_out_of_bounds",
                                  g2.at("max_penetration_mm"), Json(Json::Array{0.0, 50.0}));
            }
            if (!g2.has("min_area_ratio") || !g2.at("min_area_ratio").isNumber()) {
                pushSchemaFailure(out_failures, out_counterexamples, "policy",
                                  "policy.G2.missing_or_invalid_min_area_ratio",
                                  g2.has("min_area_ratio") ? g2.at("min_area_ratio") : Json(nullptr),
                                  "number in [0.01, 1.0]");
            } else if (!isFiniteInRange(g2.at("min_area_ratio").asDouble(), 0.01, 1.0)) {
                pushSchemaFailure(out_failures, out_counterexamples, "policy",
                                  "policy.min_area_ratio_out_of_bounds",
                                  g2.at("min_area_ratio"), Json(Json::Array{0.01, 1.0}));
            }
            if (!g2.has("max_area_ratio") || !g2.at("max_area_ratio").isNumber()) {
                pushSchemaFailure(out_failures, out_counterexamples, "policy",
                                  "policy.G2.missing_or_invalid_max_area_ratio",
                                  g2.has("max_area_ratio") ? g2.at("max_area_ratio") : Json(nullptr),
                                  "number in [1.0, 10.0]");
            } else if (!isFiniteInRange(g2.at("max_area_ratio").asDouble(), 1.0, 10.0)) {
                pushSchemaFailure(out_failures, out_counterexamples, "policy",
                                  "policy.max_area_ratio_out_of_bounds",
                                  g2.at("max_area_ratio"), Json(Json::Array{1.0, 10.0}));
            }
            if (g2.has("min_triangles") && (!g2.at("min_triangles").isInt() || g2.at("min_triangles").asInt() < 1)) {
                pushSchemaFailure(out_failures, out_counterexamples, "policy", "policy.G2.invalid_min_triangles",
                                  g2.at("min_triangles"), "integer >= 1");
            }
            if (g2.has("require_watertight") && !g2.at("require_watertight").isBool()) {
                pushSchemaFailure(out_failures, out_counterexamples, "policy", "policy.G2.invalid_require_watertight",
                                  g2.at("require_watertight"), "boolean");
            }
        }
    }
    if (policy.has("G3")) {
        if (!policy.at("G3").isObject()) {
            pushSchemaFailure(out_failures, out_counterexamples, "policy", "policy.G3.invalid_type",
                              policy.at("G3"), "object");
        } else {
            const Json& g3 = policy.at("G3");
            if (g3.has("max_cancel_um")) {
                if (!g3.at("max_cancel_um").isNumber()) {
                    pushSchemaFailure(out_failures, out_counterexamples, "policy", "policy.G3.invalid_max_cancel_um",
                                      g3.at("max_cancel_um"), "number in [0, 5000]");
                } else if (!isFiniteInRange(g3.at("max_cancel_um").asDouble(), 0.0, 5000.0)) {
                    pushSchemaFailure(out_failures, out_counterexamples, "policy", "policy.max_cancel_um_out_of_bounds",
                                      g3.at("max_cancel_um"), Json(Json::Array{0.0, 5000.0}));
                }
            }
            for (const char* off_key : {"max_sample_offset", "max_contact_sample_offset"}) {
                if (g3.has(off_key)) {
                    if (!g3.at(off_key).isInt()) {
                        pushSchemaFailure(out_failures, out_counterexamples, "policy",
                                          std::string("policy.G3.invalid_") + off_key,
                                          g3.at(off_key), "integer in [0, 480]");
                    } else {
                        const int64_t v = g3.at(off_key).asInt();
                        if (v < 0 || v > 480) {
                            pushSchemaFailure(out_failures, out_counterexamples, "policy",
                                              "policy.max_sample_offset_out_of_bounds",
                                              g3.at(off_key), Json(Json::Array{0, 480}));
                        }
                    }
                }
            }
        }
    }
    if (policy.has("G4")) {
        if (!policy.at("G4").isObject()) {
            pushSchemaFailure(out_failures, out_counterexamples, "policy", "policy.G4.invalid_type",
                              policy.at("G4"), "object");
        } else {
            const Json& g4 = policy.at("G4");
            if (!g4.has("max_rgb_mae8") || !g4.at("max_rgb_mae8").isNumber()) {
                pushSchemaFailure(out_failures, out_counterexamples, "policy", "policy.G4.missing_or_invalid_max_rgb_mae8",
                                  g4.has("max_rgb_mae8") ? g4.at("max_rgb_mae8") : Json(nullptr), "number in [0, 32]");
            } else if (!isFiniteInRange(g4.at("max_rgb_mae8").asDouble(), 0.0, 32.0)) {
                pushSchemaFailure(out_failures, out_counterexamples, "policy", "policy.max_rgb_mae8_out_of_bounds",
                                  g4.at("max_rgb_mae8"), Json(Json::Array{0.0, 32.0}));
            }
            if (g4.has("pinned_ref_frame_sha256") &&
                (!g4.at("pinned_ref_frame_sha256").isString() || !isHex64(g4.at("pinned_ref_frame_sha256").asString()))) {
                pushSchemaFailure(out_failures, out_counterexamples, "policy", "policy.G4.invalid_pinned_ref_frame_sha256",
                                  g4.at("pinned_ref_frame_sha256"), "64-hex sha256");
            }
        }
    }
    if (policy.has("G5")) {
        if (!policy.at("G5").isObject()) {
            pushSchemaFailure(out_failures, out_counterexamples, "policy", "policy.G5.invalid_type",
                              policy.at("G5"), "object");
        } else {
            const Json& g5 = policy.at("G5");
            for (const char* k : {"lufs_min", "lufs_max", "max_dbtp"}) {
                if (g5.has(k) && (!g5.at(k).isNumber() || !std::isfinite(g5.at(k).asDouble()))) {
                    pushSchemaFailure(out_failures, out_counterexamples, "policy",
                                      std::string("policy.G5.invalid_") + k, g5.at(k), "finite number");
                }
            }
            for (const char* k : {"max_signal_diff", "max_abs_dc"}) {
                if (g5.has(k) &&
                    (!g5.at(k).isNumber() || !std::isfinite(g5.at(k).asDouble()) || g5.at(k).asDouble() < 0.0)) {
                    pushSchemaFailure(out_failures, out_counterexamples, "policy",
                                      std::string("policy.G5.invalid_") + k, g5.at(k), "number >= 0");
                }
            }
            if (g5.has("min_wcag_contrast") &&
                (!g5.at("min_wcag_contrast").isNumber() ||
                 !std::isfinite(g5.at("min_wcag_contrast").asDouble()) ||
                 g5.at("min_wcag_contrast").asDouble() < 1.0)) {
                pushSchemaFailure(out_failures, out_counterexamples, "policy",
                                  "policy.G5.invalid_min_wcag_contrast",
                                  g5.at("min_wcag_contrast"), "number >= 1");
            }
        }
    }
    if (policy.has("G6")) {
        if (!policy.at("G6").isObject()) {
            pushSchemaFailure(out_failures, out_counterexamples, "policy", "policy.G6.invalid_type",
                              policy.at("G6"), "object");
        } else {
            const Json& g6 = policy.at("G6");
            if (!g6.has("min_games") || !g6.at("min_games").isInt() ||
                g6.at("min_games").asInt() < 1 || g6.at("min_games").asInt() > kMaxSelfplayGames) {
                pushSchemaFailure(out_failures, out_counterexamples, "policy",
                                  "policy.G6.invalid_min_games",
                                  g6.has("min_games") ? g6.at("min_games") : Json(nullptr),
                                  "integer in [1, 1000000]");
            }
            for (const char* k : {"median_ticks_min", "median_ticks_max"}) {
                if (!g6.has(k) || !g6.at(k).isInt() ||
                    g6.at(k).asInt() < 1 || g6.at(k).asInt() > kMaxMedianTicks) {
                    pushSchemaFailure(out_failures, out_counterexamples, "policy",
                                      std::string("policy.G6.invalid_") + k,
                                      g6.has(k) ? g6.at(k) : Json(nullptr),
                                      "integer in [1, 100000000]");
                }
            }
            if (g6.has("independent_verify_games") &&
                (!g6.at("independent_verify_games").isInt() ||
                 g6.at("independent_verify_games").asInt() < 1 ||
                 g6.at("independent_verify_games").asInt() > kMaxSelfplayGames)) {
                pushSchemaFailure(out_failures, out_counterexamples, "policy",
                                  "policy.G6.invalid_independent_verify_games",
                                  g6.at("independent_verify_games"), "integer in [1, 1000000]");
            }
            if (g6.has("max_ticks_per_game") &&
                (!g6.at("max_ticks_per_game").isInt() ||
                 g6.at("max_ticks_per_game").asInt() < 1 ||
                 g6.at("max_ticks_per_game").asInt() > kMaxMedianTicks)) {
                pushSchemaFailure(out_failures, out_counterexamples, "policy",
                                  "policy.G6.invalid_max_ticks_per_game",
                                  g6.at("max_ticks_per_game"), "integer in [1, 100000000]");
            }
            for (const char* k : {"win_rate_min", "win_rate_max"}) {
                if (!g6.has(k) || !g6.at(k).isNumber() || !isFiniteInRange(g6.at(k).asDouble(), 0.0, 1.0)) {
                    pushSchemaFailure(out_failures, out_counterexamples, "policy",
                                      std::string("policy.G6.invalid_") + k,
                                      g6.has(k) ? g6.at(k) : Json(nullptr), "number in [0, 1]");
                }
            }
        }
    }
    if (policy.has("G_SAVE_MIGRATE")) {
        if (!policy.at("G_SAVE_MIGRATE").isObject()) {
            pushSchemaFailure(out_failures, out_counterexamples, "policy", "policy.G_SAVE_MIGRATE.invalid_type",
                              policy.at("G_SAVE_MIGRATE"), "object");
        } else if (policy.at("G_SAVE_MIGRATE").has("verify_ticks") &&
                   (!policy.at("G_SAVE_MIGRATE").at("verify_ticks").isInt() ||
                    policy.at("G_SAVE_MIGRATE").at("verify_ticks").asInt() < 1 ||
                    policy.at("G_SAVE_MIGRATE").at("verify_ticks").asInt() > kMaxSaveMigrateVerifyTicks)) {
            pushSchemaFailure(out_failures, out_counterexamples, "policy", "policy.G_SAVE_MIGRATE.invalid_verify_ticks",
                              policy.at("G_SAVE_MIGRATE").at("verify_ticks"), "integer in [1, 10000000]");
        }
    }

    // Enforce capability-required policy blocks (1:1 parity with policy.schema.json allOf).
    const bool is_legacy_v1 = (out_policy_ver == "ae.policy/1");
    const bool need_g1_block = is_legacy_v1;
    const bool need_g2_block = is_legacy_v1 || out_caps.cap_3d_scene;
    const bool need_g4_block = is_legacy_v1 || out_caps.cap_3d_scene;
    const bool need_g5_audio_keys = is_legacy_v1 || out_caps.cap_audio;
    const bool need_g5_hud_keys = is_legacy_v1 || out_caps.cap_text_ui;
    const bool need_g5_block = need_g5_audio_keys || need_g5_hud_keys;
    const bool need_g6_block = is_legacy_v1 || out_caps.cap_versus_balance;

    if (need_g1_block && !policy.has("G1")) {
        pushSchemaFailure(out_failures, out_counterexamples, "policy", "policy.missing_required_G1",
                          Json(nullptr), "required G1 object for ae.policy/1");
    }
    if (need_g2_block && !policy.has("G2")) {
        pushSchemaFailure(out_failures, out_counterexamples, "policy", "policy.missing_required_G2",
                          Json(nullptr), "required G2 object for 3d_scene capability");
    }
    if (need_g4_block && !policy.has("G4")) {
        pushSchemaFailure(out_failures, out_counterexamples, "policy", "policy.missing_required_G4",
                          Json(nullptr), "required G4 object for 3d_scene capability");
    }
    if (need_g5_block && !policy.has("G5")) {
        pushSchemaFailure(out_failures, out_counterexamples, "policy", "policy.missing_required_G5",
                          Json(nullptr), "required G5 object for audio/text_ui capability");
    }
    if (policy.has("G5") && policy.at("G5").isObject()) {
        const Json& g5 = policy.at("G5");
        if (need_g5_audio_keys) {
            for (const char* k : {"lufs_min", "lufs_max", "max_dbtp", "max_abs_dc"}) {
                if (!g5.has(k)) {
                    pushSchemaFailure(out_failures, out_counterexamples, "policy",
                                      std::string("policy.G5.missing_required_") + k,
                                      Json(nullptr), "required for audio capability");
                }
            }
        }
        if (need_g5_hud_keys && !g5.has("min_wcag_contrast")) {
            pushSchemaFailure(out_failures, out_counterexamples, "policy",
                              "policy.G5.missing_required_min_wcag_contrast",
                              Json(nullptr), "required for text_ui capability");
        }
    }
    if (need_g6_block && !policy.has("G6")) {
        pushSchemaFailure(out_failures, out_counterexamples, "policy", "policy.missing_required_G6",
                          Json(nullptr), "required G6 object for versus_balance capability");
    }
    if (policy.has("sandbox")) {
        if (!policy.at("sandbox").isObject()) {
            pushSchemaFailure(out_failures, out_counterexamples, "policy", "policy.sandbox.invalid_type",
                              policy.at("sandbox"), "object");
        } else {
            const Json& sb = policy.at("sandbox");
            if (sb.has("timeout_ms") &&
                (!sb.at("timeout_ms").isInt() || sb.at("timeout_ms").asInt() < 100 || sb.at("timeout_ms").asInt() > 3600000)) {
                pushSchemaFailure(out_failures, out_counterexamples, "policy", "policy.sandbox.invalid_timeout_ms",
                                  sb.at("timeout_ms"), "integer in [100, 3600000]");
            }
            if (sb.has("memory_limit_mb") &&
                (!sb.at("memory_limit_mb").isInt() || sb.at("memory_limit_mb").asInt() < 16 || sb.at("memory_limit_mb").asInt() > 65536)) {
                pushSchemaFailure(out_failures, out_counterexamples, "policy", "policy.sandbox.invalid_memory_limit_mb",
                                  sb.at("memory_limit_mb"), "integer in [16, 65536]");
            }
            if (sb.has("cpu_limit_seconds") &&
                (!sb.at("cpu_limit_seconds").isInt() || sb.at("cpu_limit_seconds").asInt() < 1 || sb.at("cpu_limit_seconds").asInt() > 3600)) {
                pushSchemaFailure(out_failures, out_counterexamples, "policy", "policy.sandbox.invalid_cpu_limit_seconds",
                                  sb.at("cpu_limit_seconds"), "integer in [1, 3600]");
            }
        }
    }

    // Block zero-gate approval (must execute at least one real gate)
    const bool any_gate =
        (out_caps.cap_custom_invariants || !out_caps.explicit_declared) ||
        out_caps.cap_3d_scene ||
        out_caps.cap_rigged_character ||
        out_caps.cap_audio ||
        out_caps.cap_text_ui ||
        out_caps.cap_versus_balance ||
        out_caps.cap_save_migrate;
    if (!any_gate) {
        pushSchemaFailure(out_failures, out_counterexamples,
                          "policy", "gate.no_gates_executed",
                          0, "at least 1 enabled gate", "ZERO_CHECKS_REJECT");
    }

    // Single entry-point Draft 2020-12 JSON Schema verification against canonical policy.schema.json
    // Catches nested additionalProperties (e.g. bogus_field inside G1..G6/sandbox) and any missed constraints.
    const SchemaValidationResult sv = validateDocumentBySchemaName(policy, "policy.schema.json");
    if (!sv.ok) {
        const bool had_legacy_failures = !out_failures.asArray().empty();
        for (const auto& iss : sv.issues) {
            // Always surface nested additionalProperties; surface other schema issues if not already covered.
            const bool is_nested_addprop =
                (iss.rule == "additionalProperties" && iss.path.find('/', 1) != std::string::npos);
            if (!had_legacy_failures || is_nested_addprop) {
                pushSchemaFailure(out_failures, out_counterexamples,
                                  "policy",
                                  is_nested_addprop
                                      ? "policy.nested_additional_property_rejected"
                                      : ("policy.schema." + iss.rule),
                                  iss.path + ": " + iss.message,
                                  "policy.schema.json",
                                  iss.error_code.empty() ? "SCHEMA_VIOLATION" : iss.error_code);
            }
        }
    }

    return out_failures.asArray().empty();
}

bool validateStrictBundleSchema(const Json& bundle,
                                std::string& out_bundle_ver,
                                Json& out_failures,
                                Json& out_counterexamples) {
    if (!bundle.isObject()) {
        pushSchemaFailure(out_failures, out_counterexamples,
                          "bundle", "bundle.invalid_type", "non_object", "object");
        return false;
    }

    const auto& allowed_keys = allowedBundleTopLevelKeys();
    for (const auto& [k, _] : bundle.asObject()) {
        if (allowed_keys.count(k) == 0u) {
            pushSchemaFailure(out_failures, out_counterexamples,
                              "bundle", "bundle.additional_property_rejected",
                              k, "bundle.schema.json additionalProperties=false");
        }
    }

    if (!bundle.has("version") || !bundle.at("version").isString()) {
        pushSchemaFailure(out_failures, out_counterexamples,
                          "bundle", "bundle.missing_or_invalid_version",
                          bundle.has("version") ? bundle.at("version") : Json(nullptr),
                          Json(Json::Array{"ae.bundle/1", "ae.bundle/3"}));
        return false;
    }
    out_bundle_ver = bundle.at("version").asString();
    if (out_bundle_ver != "ae.bundle/1" && out_bundle_ver != "ae.bundle/3") {
        pushSchemaFailure(out_failures, out_counterexamples,
                          "bundle", "bundle.unsupported_version",
                          out_bundle_ver,
                          Json(Json::Array{"ae.bundle/1", "ae.bundle/3"}));
    }

    // Strict required top-level fields & types matching bundle.schema.json
    for (const char* sk : {"game_id", "run_id"}) {
        if (!bundle.has(sk) || !bundle.at(sk).isString() || bundle.at(sk).asString().empty()) {
            pushSchemaFailure(out_failures, out_counterexamples, "bundle",
                              std::string("bundle.missing_or_invalid_") + sk,
                              bundle.has(sk) ? bundle.at(sk) : Json(nullptr), "non-empty string",
                              "SCHEMA_VIOLATION");
        }
    }
    if (bundle.has("game_id") && bundle.at("game_id").isString() &&
        bundle.at("game_id").asString().size() > kMaxGameIdBytes) {
        pushSchemaFailure(out_failures, out_counterexamples, "bundle",
                          "bundle.game_id_too_long",
                          static_cast<int64_t>(bundle.at("game_id").asString().size()),
                          static_cast<int64_t>(kMaxGameIdBytes),
                          "SCHEMA_VIOLATION");
    }
    if (!bundle.has("abi_version") || !bundle.at("abi_version").isInt() ||
        (bundle.at("abi_version").asInt() != 1 && bundle.at("abi_version").asInt() != 2 &&
         bundle.at("abi_version").asInt() != 3)) {
        pushSchemaFailure(out_failures, out_counterexamples, "bundle", "bundle.missing_or_invalid_abi_version",
                          bundle.has("abi_version") ? bundle.at("abi_version") : Json(nullptr),
                          Json(Json::Array{1, 2, 3}));
    }
    if (!bundle.has("abi_layout_hash") || !bundle.at("abi_layout_hash").isString() ||
        !isHex16Prefixed(bundle.at("abi_layout_hash").asString())) {
        pushSchemaFailure(out_failures, out_counterexamples, "bundle", "bundle.missing_or_invalid_abi_layout_hash",
                          bundle.has("abi_layout_hash") ? bundle.at("abi_layout_hash") : Json(nullptr),
                          "^0x[0-9a-f]{16}$");
    }
    for (const char* hk : {"plugin_sha256", "input_tape_sha256"}) {
        if (!bundle.has(hk) || !bundle.at(hk).isString() || !isHex64(bundle.at(hk).asString())) {
            pushSchemaFailure(out_failures, out_counterexamples, "bundle",
                              std::string("bundle.missing_or_invalid_") + hk,
                              bundle.has(hk) ? bundle.at(hk) : Json(nullptr), "64-hex sha256");
        }
    }
    for (const char* opt_h16 : {"config_xxh3_64", "data_pack_xxh3_64"}) {
        if (bundle.has(opt_h16) &&
            (!bundle.at(opt_h16).isString() || !isHex16Prefixed(bundle.at(opt_h16).asString()))) {
            pushSchemaFailure(out_failures, out_counterexamples, "bundle",
                              std::string("bundle.invalid_") + opt_h16,
                              bundle.at(opt_h16), "^0x[0-9a-f]{16}$");
        }
    }
    if (!bundle.has("tick_count") || !bundle.at("tick_count").isInt() || bundle.at("tick_count").asInt() < 1) {
        pushSchemaFailure(out_failures, out_counterexamples, "bundle", "bundle.missing_or_invalid_tick_count",
                          bundle.has("tick_count") ? bundle.at("tick_count") : Json(nullptr), "integer >= 1");
    }
    for (const char* opt_u : {"sample_rate", "audio_frames"}) {
        if (bundle.has(opt_u) && (!bundle.at(opt_u).isInt() || bundle.at(opt_u).asInt() < 0)) {
            pushSchemaFailure(out_failures, out_counterexamples, "bundle",
                              std::string("bundle.invalid_") + opt_u,
                              bundle.at(opt_u), "integer >= 0");
        }
    }

    // Strict artifacts validation matching bundle.schema.json (including additionalProperties: false per entry!)
    if (!bundle.has("artifacts") || !bundle.at("artifacts").isObject()) {
        pushSchemaFailure(out_failures, out_counterexamples, "bundle", "bundle.missing_or_invalid_artifacts",
                          bundle.has("artifacts") ? bundle.at("artifacts") : Json(nullptr), "object");
    } else {
        const auto& arts = bundle.at("artifacts").asObject();
        for (const char* req_a : {"evidence_json", "input_tape", "plugin_so"}) {
            if (arts.count(req_a) == 0u) {
                pushSchemaFailure(out_failures, out_counterexamples, "bundle",
                                  std::string("bundle.missing_required_artifact.") + req_a,
                                  Json(nullptr), req_a);
            }
        }
        static const std::set<std::string> kAllowedArtKeys = {"path", "sha256", "bytes"};
        for (const auto& [ak, av] : arts) {
            if (!av.isObject()) {
                pushSchemaFailure(out_failures, out_counterexamples, "bundle",
                                  "bundle.artifact_invalid_type", ak, "object{path,sha256,bytes}");
                continue;
            }
            for (const auto& [ek, _] : av.asObject()) {
                if (kAllowedArtKeys.count(ek) == 0u) {
                    pushSchemaFailure(out_failures, out_counterexamples, "bundle",
                                      "bundle.artifact_additional_property_rejected",
                                      ak + "." + ek, "bundle.schema.json additionalProperties=false");
                }
            }
            if (!av.has("path") || !av.at("path").isString() || av.at("path").asString().empty()) {
                pushSchemaFailure(out_failures, out_counterexamples, "bundle",
                                  "bundle.artifact_missing_or_invalid_path",
                                  ak, "non-empty string");
            }
            if (!av.has("sha256") || !av.at("sha256").isString() || !isHex64(av.at("sha256").asString())) {
                pushSchemaFailure(out_failures, out_counterexamples, "bundle",
                                  "bundle.artifact_missing_or_invalid_sha256",
                                  ak, "64-hex sha256");
            }
            if (!av.has("bytes") || !av.at("bytes").isInt() || av.at("bytes").asInt() < 1) {
                pushSchemaFailure(out_failures, out_counterexamples, "bundle",
                                  "bundle.artifact_missing_or_invalid_bytes",
                                  ak, "integer >= 1", "SCHEMA_VIOLATION");
            }
        }
    }

    // Single entry-point Draft 2020-12 JSON Schema verification against canonical bundle.schema.json
    const SchemaValidationResult sv = validateDocumentBySchemaName(bundle, "bundle.schema.json");
    if (!sv.ok && out_failures.asArray().empty()) {
        for (const auto& iss : sv.issues) {
            pushSchemaFailure(out_failures, out_counterexamples,
                              "bundle", "bundle.schema." + iss.rule,
                              iss.path + ": " + iss.message,
                              "bundle.schema.json",
                              iss.error_code.empty() ? "SCHEMA_VIOLATION" : iss.error_code);
        }
    }

    return out_failures.asArray().empty();
}

} // namespace

int runAeGateV1(const GateRunOptions& opts, Json& out_stdout_summary, AeGateVerdict* out_verdict) {
    using Clock = std::chrono::steady_clock;
    auto t0 = Clock::now();

    static const std::array<std::string, 6> kGateIds = {"G1", "G2", "G3", "G4", "G5", "G6"};

    Json report = Json::object();
    report["protocol"] = "ae-gate/v1";
    report["abi_version"] = static_cast<int64_t>(AE_ABI_VERSION_3);
    report["expected_abi_v3_layout_hash"] = hexU64(ae_abi_v3_compute_layout_hash());
    report["expected_abi_layout_hash"] = hexU64(ae_abi_compute_layout_hash());
    report["visual_quality"] = "not_measured";
    report["promotion_authorized"] = false;

    int rc = 2;
    bool out_dir_created = false;
    bool partial_gate_run = false;
    fs::path out_path;
    Json extra_error_fields = Json::object();

    try {
        if (opts.policy_path.empty() || opts.policy_sha256.empty() ||
            opts.bundle_path.empty() || opts.out_dir.empty()) {
            throw std::runtime_error("Missing required arguments: --policy, --policy-sha, --bundle, --out");
        }
        if (!isHex64(opts.policy_sha256)) {
            throw std::runtime_error("Invalid --policy-sha (expected 64 lowercase hex chars)");
        }
        out_path = fs::path(opts.out_dir);
        if (fs::exists(out_path)) {
            throw std::runtime_error("Output directory already exists (receipt requires fresh dir): " + opts.out_dir);
        }
        fs::create_directories(out_path);
        out_dir_created = true;

        // 0. Entry-point validation of explicit `--gates` selection (before any SHA/worker work):
        //    Rejects unregistered gate names with explicit `UNKNOWN_GATE` (never misleading 0x0 hash error)
        //    and rejects empty gate sets with `ZERO_CHECKS_REJECT`.
        bool has_gate_filter = !opts.requested_gates.empty();
        std::set<std::string> requested_gate_set;
        Json req_gate_failures = Json::array();
        Json req_gate_counterexamples = Json::object();
        if (has_gate_filter) {
            for (const auto& rg : opts.requested_gates) {
                if (rg.empty()) {
                    pushSchemaFailure(req_gate_failures, req_gate_counterexamples,
                                      "request", "gate.empty_requested_gates",
                                      "", "non-empty comma-separated registered gate IDs",
                                      "ZERO_CHECKS_REJECT");
                    continue;
                }
                if (!isRegisteredGateName(rg)) {
                    pushSchemaFailure(req_gate_failures, req_gate_counterexamples,
                                      "request", "gate.unknown_gate_requested",
                                      rg, "registered gate id in {G1..G6, G_SAVE_MIGRATE}",
                                      "UNKNOWN_GATE");
                    continue;
                }
                requested_gate_set.insert(rg);
            }
            if (req_gate_failures.asArray().empty() && requested_gate_set.empty()) {
                pushSchemaFailure(req_gate_failures, req_gate_counterexamples,
                                  "request", "gate.zero_gates_requested",
                                  0, ">= 1 registered gate",
                                  "ZERO_CHECKS_REJECT");
            }
        }

        if (!req_gate_failures.asArray().empty()) {
            const std::string err_code = primaryFailureErrorCode(req_gate_failures, "UNKNOWN_GATE");
            rc = 1;
            report["status"] = "reject";
            report["error_code"] = err_code;
            report["promotion_authorized"] = false;
            Json gates_json = Json::object();
            Json checks_json = Json::object();
            for (const auto& g : kGateIds) {
                gates_json[g] = "not_run";
                checks_json[g] = 0;
            }
            report["gates"] = gates_json;
            report["checks_run"] = checks_json;
            report["failures"] = req_gate_failures;
            report["counterexamples"] = req_gate_counterexamples;

            if (out_verdict) {
                std::memset(out_verdict, 0, sizeof(AeGateVerdict));
                out_verdict->abi_version = AE_ABI_VERSION_3;
                out_verdict->exit_code = 1u;
                for (size_t i = 0; i < 6; ++i) out_verdict->gate_status[i] = AE_GATE_REJECT;
                out_verdict->promotion_authorized = 0u;
                out_verdict->failure_count = static_cast<uint32_t>(req_gate_failures.asArray().size());
                out_verdict->layout_hash = ae_abi_v3_compute_layout_hash();
            }
        } else {

        // 1. Single-fd policy read & SHA-256 verification against pinned --policy-sha
        CheckedFile policy_cf = readRegularFileOnce(opts.policy_path, false);
        if (policy_cf.sha256 != opts.policy_sha256) {
            throw std::runtime_error("Policy SHA-256 mismatch: expected " + opts.policy_sha256 +
                                     ", got " + policy_cf.sha256);
        }
        Json policy = Json::parse(std::string_view(reinterpret_cast<const char*>(policy_cf.bytes.data()),
                                                   policy_cf.bytes.size()));

        std::string policy_ver;
        PolicyCapabilities caps{};
        Json schema_failures = Json::array();
        Json schema_counterexamples = Json::object();
        const bool policy_schema_ok = validateStrictPolicySchema(
            policy, policy_ver, caps, schema_failures, schema_counterexamples);

        CheckedFile bundle_cf{};
        bool bundle_loaded = false;
        Json bundle;
        std::string bundle_ver;
        bool bundle_schema_ok = true;
        if (policy_schema_ok) {
            bundle_cf = readRegularFileOnce(opts.bundle_path, false);
            bundle_loaded = true;
            bundle = Json::parse(std::string_view(reinterpret_cast<const char*>(bundle_cf.bytes.data()),
                                                  bundle_cf.bytes.size()));
            bundle_schema_ok = validateStrictBundleSchema(
                bundle, bundle_ver, schema_failures, schema_counterexamples);
        }

        if (!policy_schema_ok || !bundle_schema_ok) {
            const std::string err_code = primaryFailureErrorCode(schema_failures, "SCHEMA_VIOLATION");
            rc = 1;
            report["status"] = "reject";
            report["error_code"] = err_code;
            report["promotion_authorized"] = false;
            report["policy_sha256"] = policy_cf.sha256;
            if (bundle_loaded) {
                report["bundle_sha256"] = bundle_cf.sha256;
            }
            Json gates_json = Json::object();
            Json checks_json = Json::object();
            for (const auto& g : kGateIds) {
                gates_json[g] = "not_run";
                checks_json[g] = 0;
            }
            report["gates"] = gates_json;
            report["checks_run"] = checks_json;
            report["failures"] = schema_failures;
            report["counterexamples"] = schema_counterexamples;

            if (out_verdict) {
                std::memset(out_verdict, 0, sizeof(AeGateVerdict));
                out_verdict->abi_version = AE_ABI_VERSION_3;
                out_verdict->exit_code = 1u;
                for (size_t i = 0; i < 6; ++i) out_verdict->gate_status[i] = AE_GATE_REJECT;
                out_verdict->promotion_authorized = 0u;
                out_verdict->failure_count = static_cast<uint32_t>(schema_failures.asArray().size());
                out_verdict->layout_hash = ae_abi_v3_compute_layout_hash();
                Sha256::fromHex(policy_cf.sha256, out_verdict->policy_sha256);
            }
        } else {
            auto isGateRequested = [&](const std::string& g) -> bool {
                return !has_gate_filter || requested_gate_set.count(g) > 0u;
            };
            const bool cap_g1 = caps.cap_custom_invariants || !caps.explicit_declared;
            const bool cap_g2 = caps.cap_3d_scene;
            const bool cap_g3_motion = caps.cap_rigged_character;
            const bool cap_g3_audio  = caps.cap_audio;
            const bool cap_g3 = cap_g3_audio || cap_g3_motion;
            const bool cap_g4 = caps.cap_3d_scene;
            const bool cap_g5_audio = caps.cap_audio;
            const bool cap_g5_hud   = caps.cap_text_ui || !caps.explicit_declared;
            const bool cap_g5 = cap_g5_audio || cap_g5_hud;
            const bool cap_g6 = caps.cap_versus_balance;
            const bool cap_save_migrate = caps.cap_save_migrate;

            const bool run_g1 = cap_g1 && isGateRequested("G1");
            const bool run_g2 = cap_g2 && isGateRequested("G2");
            const bool run_g3 = cap_g3 && isGateRequested("G3");
            const bool run_g3_motion = cap_g3_motion && run_g3;
            const bool run_g3_audio  = cap_g3_audio && run_g3;
            const bool run_g4 = cap_g4 && isGateRequested("G4");
            const bool run_g5 = cap_g5 && isGateRequested("G5");
            const bool run_g5_audio = cap_g5_audio && run_g5;
            const bool run_g5_hud   = cap_g5_hud && run_g5;
            const bool run_g6 = cap_g6 && isGateRequested("G6");
            const bool run_save_migrate = cap_save_migrate && isGateRequested("G_SAVE_MIGRATE");
            const std::array<bool, 7> active_gates = {
                run_g1, run_g2, run_g3, run_g4, run_g5, run_g6, run_save_migrate
            };
            partial_gate_run = has_gate_filter && (
                (cap_g1 && !run_g1) ||
                (cap_g2 && !run_g2) ||
                (cap_g3 && !run_g3) ||
                (cap_g4 && !run_g4) ||
                (cap_g5 && !run_g5) ||
                (cap_g6 && !run_g6) ||
                (cap_save_migrate && !run_save_migrate));
            const bool any_requested_active =
                run_g1 || run_g2 || run_g3 || run_g4 || run_g5 || run_g6 || run_save_migrate;
            // G1 can also be activated dynamically after plugin load when the plugin declares
            // AE_CAP_BIT_CUSTOM_INVARIANTS or provides a non-null check_invariants hook.
            // Defer semantic ZERO_CHECKS_REJECT until plugin inspection whenever G1 is requested.
            const bool pre_any_requested_active =
                any_requested_active || (!cap_g1 && isGateRequested("G1"));
            if (!pre_any_requested_active) {
                Json zf = Json::array();
                Json zc = Json::object();
                pushSchemaFailure(zf, zc, "request", "gate.zero_checks_executed",
                                  0, "at least 1 requested gate enabled by policy capabilities",
                                  "ZERO_CHECKS_REJECT");
                rc = 1;
                report["status"] = "reject";
                report["error_code"] = "ZERO_CHECKS_REJECT";
                report["promotion_authorized"] = false;
                report["policy_sha256"] = policy_cf.sha256;
                report["bundle_sha256"] = bundle_cf.sha256;
                Json gates_json = Json::object();
                Json checks_json = Json::object();
                for (const auto& g : kGateIds) {
                    gates_json[g] = "not_run";
                    checks_json[g] = 0;
                }
                report["gates"] = gates_json;
                report["checks_run"] = checks_json;
                report["failures"] = zf;
                report["counterexamples"] = zc;
                if (out_verdict) {
                    std::memset(out_verdict, 0, sizeof(AeGateVerdict));
                    out_verdict->abi_version = AE_ABI_VERSION_3;
                    out_verdict->exit_code = 1u;
                    for (size_t i = 0; i < 6; ++i) out_verdict->gate_status[i] = AE_GATE_REJECT;
                    out_verdict->promotion_authorized = 0u;
                    out_verdict->failure_count = 1u;
                    out_verdict->layout_hash = ae_abi_v3_compute_layout_hash();
                    Sha256::fromHex(policy_cf.sha256, out_verdict->policy_sha256);
                }
            } else {

            // 2. Strict ABI & provenance schema enforcement
            const std::string game_id = bundle.at("game_id").asString();
            const uint64_t bundle_abi_ver = bundle.at("abi_version").asU64();
            std::string expected_layout_hex;
            if (bundle_abi_ver == AE_ABI_VERSION_3) {
                expected_layout_hex = hexU64(ae_abi_v3_compute_layout_hash());
            } else if (bundle_abi_ver == AE_ABI_VERSION_2) {
                expected_layout_hex = hexU64(ae_abi_v2_compute_layout_hash());
            } else if (bundle_abi_ver == AE_ABI_VERSION_1) {
                expected_layout_hex = hexU64(ae_abi_compute_layout_hash());
            } else {
                throw std::runtime_error("Bundle ABI version mismatch: got " + std::to_string(bundle_abi_ver));
            }
            const std::string bundle_layout_hex = bundle.at("abi_layout_hash").asString();
            if (bundle_layout_hex != expected_layout_hex) {
                throw std::runtime_error("Bundle ABI layout_hash mismatch (struct padding/offset drift): expected " +
                                         expected_layout_hex + ", got " + bundle_layout_hex);
            }

            const std::string run_id = bundle.at("run_id").asString();
            const std::string manifest_plugin_sha = bundle.at("plugin_sha256").asString();
            const std::string manifest_tape_sha = bundle.at("input_tape_sha256").asString();
            const uint64_t manifest_tick_count = bundle.at("tick_count").asU64();
            const uint64_t manifest_sample_rate = bundle.has("sample_rate") ? bundle.at("sample_rate").asU64() : 0u;
            const uint64_t manifest_audio_frames = bundle.has("audio_frames") ? bundle.at("audio_frames").asU64() : 0u;

            if (run_id.empty()) throw std::runtime_error("Bundle manifest run_id must be non-empty");
            if (!isHex64(manifest_plugin_sha)) throw std::runtime_error("Invalid manifest plugin_sha256");
            if (!isHex64(manifest_tape_sha)) throw std::runtime_error("Invalid manifest input_tape_sha256");
            if (manifest_tick_count == 0) {
                throw std::runtime_error("Bundle manifest tick_count must be > 0");
            }
            if (run_g5_audio && (manifest_sample_rate == 0 || manifest_audio_frames == 0)) {
                throw std::runtime_error("Bundle manifest sample_rate/audio_frames must be > 0 when audio capability is enabled");
            }

            // 3. Single-fd verification of capability-required artifacts
            fs::path bundle_dir = fs::path(opts.bundle_path).parent_path();
            if (bundle_dir.empty()) bundle_dir = ".";

            const auto& artifacts = bundle.at("artifacts").asObject();
            std::vector<std::string> req_artifacts = {"evidence_json", "input_tape", "plugin_so"};
            if (run_g2 || run_g4) {
                req_artifacts.push_back("frame_actual");
                req_artifacts.push_back("frame_ref");
                req_artifacts.push_back("frame_repeat");
                req_artifacts.push_back("mesh_aemesh");
            }
            if (run_g5_audio) {
                req_artifacts.push_back("audio_wav");
                req_artifacts.push_back("audio_prewrite");
            }
            if (run_save_migrate) {
                req_artifacts.push_back("legacy_save");
            }
            for (const auto& req_name : req_artifacts) {
                if (artifacts.count(req_name) == 0) {
                    throw std::runtime_error("Bundle missing required artifact key: " + req_name);
                }
            }

            CheckedFile cf_ev     = loadVerifiedArtifact(bundle_dir, "evidence_json", artifacts.at("evidence_json"), false);
            CheckedFile cf_tape   = loadVerifiedArtifact(bundle_dir, "input_tape",    artifacts.at("input_tape"),    true);
            CheckedFile cf_plugin = loadVerifiedArtifact(bundle_dir, "plugin_so",     artifacts.at("plugin_so"),     true);

            if (cf_plugin.sha256 != manifest_plugin_sha) {
                throw std::runtime_error("Manifest plugin_sha256 mismatch with verified plugin_so fd: manifest=" +
                                         manifest_plugin_sha + ", actual=" + cf_plugin.sha256);
            }
            if (cf_tape.sha256 != manifest_tape_sha) {
                throw std::runtime_error("Manifest input_tape_sha256 mismatch with verified input_tape fd: manifest=" +
                                         manifest_tape_sha + ", actual=" + cf_tape.sha256);
            }

            CheckedFile cf_config{};
            bool has_config_art = false;
            if (artifacts.count("config_bytes") != 0) {
                cf_config = loadVerifiedArtifact(bundle_dir, "config_bytes", artifacts.at("config_bytes"), true);
                has_config_art = true;
                if (!opts.config_path.empty()) {
                    CheckedFile cli_cfg = readRegularFileOnce(opts.config_path, false);
                    if (cli_cfg.sha256 != cf_config.sha256) {
                        throw std::runtime_error("CONFIG_HASH_MISMATCH: CLI --config differs from bundle config_bytes artifact");
                    }
                }
            } else if (!opts.config_path.empty()) {
                cf_config = readRegularFileOnce(opts.config_path, true);
                has_config_art = true;
            }
            CheckedFile cf_dp{};
            bool has_dp_art = false;
            if (artifacts.count("data_pack_bytes") != 0) {
                cf_dp = loadVerifiedArtifact(bundle_dir, "data_pack_bytes", artifacts.at("data_pack_bytes"), true);
                has_dp_art = true;
                if (!opts.data_pack_path.empty()) {
                    CheckedFile cli_dp = readRegularFileOnce(opts.data_pack_path, false);
                    if (cli_dp.sha256 != cf_dp.sha256) {
                        throw std::runtime_error("DATAPACK_HASH_MISMATCH: CLI --data-pack differs from bundle data_pack_bytes artifact");
                    }
                }
            } else if (!opts.data_pack_path.empty()) {
                cf_dp = readRegularFileOnce(opts.data_pack_path, true);
                has_dp_art = true;
            }
            CheckedFile cf_legacy_save{};
            bool has_legacy_save = false;
            if (run_save_migrate) {
                cf_legacy_save = loadVerifiedArtifact(bundle_dir, "legacy_save", artifacts.at("legacy_save"), true);
                has_legacy_save = true;
            }
            CheckedFile cf_ref_save{};
            bool has_ref_save = false;
            if (run_save_migrate && artifacts.count("reference_save") != 0) {
                cf_ref_save = loadVerifiedArtifact(bundle_dir, "reference_save", artifacts.at("reference_save"), true);
                has_ref_save = true;
            }

            CheckedFile cf_actual{}, cf_ref{}, cf_repeat{}, cf_mesh{};
            FrameInspectResult f_actual_vs_ref{}, f_actual_vs_rep{};
            MeshInspectResult mesh{};
            if (run_g2 || run_g4) {
                cf_actual = loadVerifiedArtifact(bundle_dir, "frame_actual", artifacts.at("frame_actual"), false);
                cf_ref    = loadVerifiedArtifact(bundle_dir, "frame_ref",    artifacts.at("frame_ref"),    false);
                cf_repeat = loadVerifiedArtifact(bundle_dir, "frame_repeat", artifacts.at("frame_repeat"), false);
                cf_mesh   = loadVerifiedArtifact(bundle_dir, "mesh_aemesh",  artifacts.at("mesh_aemesh"),  false);

                FrameImage img_actual = loadAnyFrameFromBytes(cf_actual.bytes.data(), cf_actual.bytes.size(), cf_actual.path);
                FrameImage img_ref    = loadAnyFrameFromBytes(cf_ref.bytes.data(), cf_ref.bytes.size(), cf_ref.path);
                FrameImage img_repeat = loadAnyFrameFromBytes(cf_repeat.bytes.data(), cf_repeat.bytes.size(), cf_repeat.path);
                f_actual_vs_ref = inspectFrame(img_actual, &img_ref);
                f_actual_vs_rep = inspectFrame(img_actual, &img_repeat);
                mesh = inspectMeshFromBytes(cf_mesh.bytes.data(), cf_mesh.bytes.size(), cf_mesh.path, cf_mesh.sha256);
            }

            CheckedFile cf_wav{}, cf_pre{};
            AudioInspectResult aud{};
            if (run_g5_audio) {
                cf_wav = loadVerifiedArtifact(bundle_dir, "audio_wav",      artifacts.at("audio_wav"),      false);
                cf_pre = loadVerifiedArtifact(bundle_dir, "audio_prewrite", artifacts.at("audio_prewrite"), true);
                aud = inspectAudioFromBytes(&cf_wav.bytes, cf_wav.path, &cf_pre.bytes, cf_pre.path);
            }

            // 4. Parse verified evidence JSON & input tape (supports both V3 .aei3 and legacy V1 .aei1)
            Json ev = Json::parse(std::string_view(reinterpret_cast<const char*>(cf_ev.bytes.data()),
                                                   cf_ev.bytes.size()));

            InputTapeV3Data tape_v3;
            readAnyInputTapeFromBytes(cf_tape.bytes.data(), cf_tape.bytes.size(), cf_tape.path, tape_v3);

            // P0-2: Mandatory V3 tape config_xxh3_64 & data_pack_xxh3_64 verification BEFORE worker replay!
            // Missing or mismatched config/data_pack MUST fail closed with exit 1, 0 receipts (NEVER silent default replay).
            const uint64_t actual_cfg_xxh3 = (has_config_art && !cf_config.bytes.empty())
                ? ae::core::xxh3_64(cf_config.bytes.data(), cf_config.bytes.size(), 0ULL) : 0ULL;
            const uint64_t actual_dp_xxh3 = (has_dp_art && !cf_dp.bytes.empty())
                ? ae::core::xxh3_64(cf_dp.bytes.data(), cf_dp.bytes.size(), 0ULL) : 0ULL;
            if (!tape_v3.is_legacy_v1 &&
                (tape_v3.header.config_xxh3_64 != actual_cfg_xxh3 ||
                 tape_v3.header.data_pack_xxh3_64 != actual_dp_xxh3)) {
                cf_plugin.fd.reset();
                cf_tape.fd.reset();
                cf_pre.fd.reset();
                cf_config.fd.reset();
                cf_dp.fd.reset();
                cf_legacy_save.fd.reset();
                cf_ref_save.fd.reset();

                GateAccumulator pin_acc;
                Json pin_w = Json::object();
                pin_w["tape_config_xxh3_64"] = hexU64(tape_v3.header.config_xxh3_64);
                pin_w["actual_config_xxh3_64"] = hexU64(actual_cfg_xxh3);
                pin_w["tape_data_pack_xxh3_64"] = hexU64(tape_v3.header.data_pack_xxh3_64);
                pin_w["actual_data_pack_xxh3_64"] = hexU64(actual_dp_xxh3);
                if (tape_v3.header.config_xxh3_64 != actual_cfg_xxh3) {
                    pin_w["error_code"] = "CONFIG_HASH_MISMATCH";
                    pin_acc.check("G1", "provenance.tape_config_xxh3_64_mismatch", false,
                                  hexU64(actual_cfg_xxh3), hexU64(tape_v3.header.config_xxh3_64), pin_w);
                }
                if (tape_v3.header.data_pack_xxh3_64 != actual_dp_xxh3) {
                    pin_w["error_code"] = "DATAPACK_HASH_MISMATCH";
                    pin_acc.check("G1", "provenance.tape_data_pack_xxh3_64_mismatch", false,
                                  hexU64(actual_dp_xxh3), hexU64(tape_v3.header.data_pack_xxh3_64), pin_w);
                }
                if (!run_g2) pin_acc.skipGate("G2");
                if (!run_g3) pin_acc.skipGate("G3");
                if (!run_g4) pin_acc.skipGate("G4");
                if (!run_g5) pin_acc.skipGate("G5");
                if (!run_g6) pin_acc.skipGate("G6");

                Json gates_json = Json::object();
                for (size_t i = 0; i < 6; ++i) gates_json[kGateIds[i]] = pin_acc.status[i];
                if (run_save_migrate) gates_json["G_SAVE_MIGRATE"] = "not_run";

                rc = 1;
                report["status"] = "reject";
                report["promotion_authorized"] = false;
                report["game_id"] = game_id;
                report["run_id"] = run_id;
                report["policy_version"] = policy_ver;
                report["policy_sha256"] = policy_cf.sha256;
                report["bundle_sha256"] = bundle_cf.sha256;
                report["config_xxh3_64"] = hexU64(actual_cfg_xxh3);
                report["data_pack_xxh3_64"] = hexU64(actual_dp_xxh3);
                if (caps.explicit_declared) report["capabilities"] = policy.at("capabilities");
                report["gates"] = gates_json;
                report["failures"] = pin_acc.failures;
                report["counterexamples"] = pin_acc.counterexamples;

                if (out_verdict) {
                    std::memset(out_verdict, 0, sizeof(AeGateVerdict));
                    out_verdict->abi_version = AE_ABI_VERSION_3;
                    out_verdict->exit_code = 1u;
                    for (size_t i = 0; i < 6; ++i) {
                        out_verdict->gate_status[i] = GateAccumulator::isPassingStatus(pin_acc.status[i])
                            ? AE_GATE_PASS : AE_GATE_REJECT;
                    }
                    out_verdict->promotion_authorized = 0u;
                    out_verdict->failure_count = static_cast<uint32_t>(pin_acc.failures.asArray().size());
                    out_verdict->layout_hash = ae_abi_v3_compute_layout_hash();
                    Sha256::fromHex(policy_cf.sha256, out_verdict->policy_sha256);
                }
            } else {

            // 5. Execute candidate plugin in ISOLATED child process (`ae_plugin_worker`)
            uint64_t indep_fuzz_ticks = 0;
            if (run_g1 && policy.has("G1") && policy.at("G1").isObject()) {
                const Json& p1_cfg = policy.at("G1");
                if (p1_cfg.has("independent_fuzz_ticks")) {
                    indep_fuzz_ticks = p1_cfg.at("independent_fuzz_ticks").asU64();
                } else if (p1_cfg.has("min_ticks")) {
                    indep_fuzz_ticks = std::min<uint64_t>(p1_cfg.at("min_ticks").asU64(), 50000ULL);
                }
            }
            uint64_t fallback_inv_fuzz_ticks = 0;
            if (isGateRequested("G1")) {
                if (policy.has("G1") && policy.at("G1").isObject()) {
                    const Json& p1_cfg = policy.at("G1");
                    if (p1_cfg.has("independent_fuzz_ticks")) {
                        fallback_inv_fuzz_ticks = p1_cfg.at("independent_fuzz_ticks").asU64();
                    } else if (p1_cfg.has("min_ticks")) {
                        fallback_inv_fuzz_ticks = std::min<uint64_t>(p1_cfg.at("min_ticks").asU64(), 50000ULL);
                    }
                } else {
                    fallback_inv_fuzz_ticks = std::clamp<uint64_t>(manifest_tick_count, 2000ULL, 50000ULL);
                }
            }
            uint64_t indep_sp_games = 0;
            uint64_t indep_sp_max_ticks = 500ULL;
            if (run_g6 && policy.has("G6") && policy.at("G6").isObject()) {
                const Json& p6_cfg = policy.at("G6");
                indep_sp_games = p6_cfg.has("independent_verify_games")
                    ? p6_cfg.at("independent_verify_games").asU64()
                    : p6_cfg.at("min_games").asU64();
                if (p6_cfg.has("max_ticks_per_game")) {
                    indep_sp_max_ticks = p6_cfg.at("max_ticks_per_game").asU64();
                } else if (p6_cfg.has("median_ticks_max")) {
                    const uint64_t med_hi = p6_cfg.at("median_ticks_max").asU64();
                    indep_sp_max_ticks = std::min<uint64_t>(
                        static_cast<uint64_t>(kMaxMedianTicks),
                        std::max<uint64_t>(500ULL, med_hi > (static_cast<uint64_t>(kMaxMedianTicks) / 2ULL)
                                                       ? static_cast<uint64_t>(kMaxMedianTicks)
                                                       : (med_hi * 2ULL)));
                }
            }

            // A161: Initialize sandbox limits from CLI/defaults first, then merge only present policy.sandbox keys.
            SandboxLimits slimits;
            slimits.timeout_ms = opts.worker_timeout_ms;
            slimits.memory_limit_bytes = opts.worker_mem_limit_mb * 1024ULL * 1024ULL;
            slimits.cpu_limit_seconds = std::max<uint64_t>(2ULL, (slimits.timeout_ms + 999u) / 1000u);
            if (policy.has("sandbox") && policy.at("sandbox").isObject()) {
                const Json& sb = policy.at("sandbox");
                if (sb.has("timeout_ms")) {
                    slimits.timeout_ms = static_cast<uint32_t>(sb.at("timeout_ms").asU64());
                    if (!sb.has("cpu_limit_seconds")) {
                        slimits.cpu_limit_seconds = std::max<uint64_t>(2ULL, (slimits.timeout_ms + 999u) / 1000u);
                    }
                }
                if (sb.has("memory_limit_mb")) {
                    slimits.memory_limit_bytes = sb.at("memory_limit_mb").asU64() * 1024ULL * 1024ULL;
                }
                if (sb.has("cpu_limit_seconds")) {
                    slimits.cpu_limit_seconds = sb.at("cpu_limit_seconds").asU64();
                }
            }

            std::vector<std::string> wargs = {
                "--op", "verify-bundle",
                "--plugin-fd", std::to_string(cf_plugin.fd.get()),
                "--plugin-label", cf_plugin.path,
                "--tape-fd", std::to_string(cf_tape.fd.get()),
                "--fuzz-ticks", std::to_string(indep_fuzz_ticks),
                "--fuzz-ticks-if-invariants", std::to_string(fallback_inv_fuzz_ticks),
                "--selfplay-games", std::to_string(indep_sp_games),
                "--selfplay-max-ticks", std::to_string(indep_sp_max_ticks)
            };
            std::vector<int> pass_fds = {cf_plugin.fd.get(), cf_tape.fd.get()};
            if (run_g5_audio) {
                wargs.push_back("--prewrite-fd");
                wargs.push_back(std::to_string(cf_pre.fd.get()));
                pass_fds.push_back(cf_pre.fd.get());
            } else {
                wargs.push_back("--skip-audio");
            }
            if (has_config_art) {
                wargs.push_back("--config-fd");
                wargs.push_back(std::to_string(cf_config.fd.get()));
                pass_fds.push_back(cf_config.fd.get());
            }
            if (has_dp_art) {
                wargs.push_back("--data-pack-fd");
                wargs.push_back(std::to_string(cf_dp.fd.get()));
                pass_fds.push_back(cf_dp.fd.get());
            }
            uint64_t requested_mig_ticks = 60ULL;
            if (has_legacy_save) {
                wargs.push_back("--legacy-save-fd");
                wargs.push_back(std::to_string(cf_legacy_save.fd.get()));
                pass_fds.push_back(cf_legacy_save.fd.get());
                if (policy.has("G_SAVE_MIGRATE") && policy.at("G_SAVE_MIGRATE").isObject() &&
                    policy.at("G_SAVE_MIGRATE").has("verify_ticks")) {
                    requested_mig_ticks = policy.at("G_SAVE_MIGRATE").at("verify_ticks").asU64();
                }
                wargs.push_back("--migrate-verify-ticks");
                wargs.push_back(std::to_string(requested_mig_ticks));
            }
            if (has_ref_save) {
                wargs.push_back("--ref-save-fd");
                wargs.push_back(std::to_string(cf_ref_save.fd.get()));
                pass_fds.push_back(cf_ref_save.fd.get());
            }

            SandboxResult wres = runPluginWorker(wargs, pass_fds, slimits);
            cf_plugin.fd.reset();
            cf_tape.fd.reset();
            cf_pre.fd.reset();
            cf_config.fd.reset();
            cf_dp.fd.reset();
            cf_legacy_save.fd.reset();
            cf_ref_save.fd.reset();

            const bool structured_worker_reject =
                !wres.ok && !wres.timed_out && !wres.crashed && wres.exit_code == 1 &&
                wres.payload.isObject() &&
                wres.payload.has("status") && wres.payload.at("status").isString() &&
                wres.payload.at("status").asString() == "reject" &&
                wres.payload.has("plugin_spec") && wres.payload.at("plugin_spec").isObject() &&
                wres.payload.has("replay") && wres.payload.at("replay").isObject() &&
                wres.payload.has("independent_fuzz") && wres.payload.at("independent_fuzz").isObject();

            if (!wres.ok && !structured_worker_reject) {
                extra_error_fields["sandbox_isolated"] = true;
                extra_error_fields["worker_elapsed_ms"] = wres.elapsed_ms;
                if (wres.timed_out) {
                    extra_error_fields["sandbox_fault"] = "timeout";
                    extra_error_fields["timed_out"] = true;
                    extra_error_fields["timeout_ms"] = static_cast<int64_t>(slimits.timeout_ms);
                } else if (wres.crashed) {
                    extra_error_fields["sandbox_fault"] = "signal";
                    extra_error_fields["signal"] = wres.signal;
                    extra_error_fields["signal_name"] = wres.signal_name;
                } else {
                    extra_error_fields["sandbox_fault"] = "worker_error";
                    extra_error_fields["worker_exit_code"] = wres.exit_code;
                }
                throw std::runtime_error("Isolated plugin verification failed: " + wres.reason);
            }

            const Json& w_spec   = wres.payload.at("plugin_spec");
            const Json& w_replay = wres.payload.at("replay");
            const Json& w_probe  = wres.payload.at("geometry_probe");
            const Json& w_fuzz   = wres.payload.at("independent_fuzz");
            const Json& w_sp     = wres.payload.at("independent_selfplay");

            const uint64_t plugin_tick_hz = w_spec.at("tick_hz").asU64();
            const uint64_t plugin_sample_hz = w_spec.at("sample_hz").asU64();
            const std::string plugin_game_id = w_spec.at("game_id").asString();
            const uint64_t plugin_abi_ver = w_spec.at("abi_version").asU64();
            const size_t tgid_len = strnlen(tape_v3.header.game_id, sizeof(tape_v3.header.game_id));
            const std::string tape_game_id(tape_v3.header.game_id, tgid_len);
            const uint32_t tape_tick_hz = tape_v3.header.tick_hz;

            if (plugin_tick_hz == 0) {
                throw std::runtime_error("Invalid plugin tick_hz reported by worker");
            }
            if (run_g5_audio && (plugin_sample_hz == 0 || (plugin_sample_hz % plugin_tick_hz) != 0)) {
                throw std::runtime_error("Invalid plugin audio sample_hz reported by worker");
            }
            const uint64_t expected_audio_frames = run_g5_audio
                ? (manifest_tick_count * (plugin_sample_hz / plugin_tick_hz))
                : 0u;

            // =================================================================
            // Evaluate enabled gates + enforce 3-way identity, ABI, tick_hz & policy bounds!
            // =================================================================
            GateAccumulator acc;
            validatePolicySanityBounds(policy, run_g2, run_g3, run_g4, acc);

            // Entry-boundary fail-closed ABI & policy contract (enforced BEFORE --gates selection / run_g1!):
            // Unified G1 activation: G1 is mandatory whenever policy requests custom_invariants,
            // plugin declares AE_CAP_BIT_CUSTOM_INVARIANTS, OR plugin provides a non-null check_invariants hook.
            const bool plugin_declares_custom_inv = w_spec.has("declares_custom_invariants") &&
                                                    w_spec.at("declares_custom_invariants").asBool();
            const bool plugin_has_inv_hook        = w_spec.has("has_check_invariants_hook") &&
                                                    w_spec.at("has_check_invariants_hook").asBool();
            const int64_t replay_inv_checks       = w_replay.has("invariant_checks_executed")
                                                    ? w_replay.at("invariant_checks_executed").asInt() : 0;
            const int64_t replay_ticks_executed   = w_replay.has("ticks")
                                                    ? w_replay.at("ticks").asInt() : 0;
            const int64_t indep_replay_viols_all  = w_replay.at("violations").asInt();
            const bool indep_fuzz_viol_all        = w_fuzz.at("found_violation").asBool();
            const bool indep_fuzz_missing_hook    = w_fuzz.has("missing_custom_invariants_hook") &&
                                                    w_fuzz.at("missing_custom_invariants_hook").asBool();

            const bool g1_applicable = cap_g1 || plugin_declares_custom_inv || plugin_has_inv_hook;
            const bool eff_run_g1    = g1_applicable && isGateRequested("G1");
            std::array<bool, 7> eff_active_gates = active_gates;
            eff_active_gates[0] = eff_run_g1;
            if (has_gate_filter && g1_applicable && !eff_run_g1) {
                partial_gate_run = true;
            }

            if (plugin_declares_custom_inv || caps.cap_custom_invariants) {
                const bool hook_ok = plugin_has_inv_hook && !indep_fuzz_missing_hook &&
                                     (replay_ticks_executed <= 0 || replay_inv_checks >= replay_ticks_executed);
                Json cw = Json::object();
                cw["plugin_declares_custom_invariants"] = plugin_declares_custom_inv;
                cw["policy_requires_custom_invariants"] = caps.cap_custom_invariants;
                cw["has_check_invariants_hook"] = plugin_has_inv_hook;
                cw["invariant_checks_executed"] = replay_inv_checks;
                cw["replay_ticks_executed"] = replay_ticks_executed;
                acc.checkContract("G1", eff_run_g1, "invariants.custom_invariants_hook_present",
                                  hook_ok,
                                  plugin_has_inv_hook ? replay_inv_checks : 0,
                                  plugin_has_inv_hook ? replay_ticks_executed : 1,
                                  cw,
                                  "MISSING_CUSTOM_INVARIANTS_HOOK");
            }

            // Even when G1 is excluded by --gates (e.g. --gates G5), any observed invariant violation
            // during isolated verify-bundle replay/fuzz MUST reject unconditionally (0% accept bypass).
            if (!eff_run_g1 && (indep_replay_viols_all > 0 || (indep_fuzz_viol_all && !indep_fuzz_missing_hook))) {
                Json vw = Json::object();
                vw["independent_replay_violations"] = indep_replay_viols_all;
                vw["independent_fuzz_violation"] = indep_fuzz_viol_all;
                if (indep_replay_viols_all > 0) {
                    vw["first_replay_violation_id"] = w_replay.at("first_violation_id");
                    vw["first_replay_violation_tick"] = w_replay.at("first_violation_tick");
                }
                if (indep_fuzz_viol_all) {
                    vw["independent_fuzz_violation_id"] = w_fuzz.at("violation_id");
                    vw["independent_fuzz_failing_seed"] = w_fuzz.at("failing_seed");
                    vw["independent_fuzz_failing_tick"] = w_fuzz.at("failing_tick");
                }
                acc.checkContract("G1", false, "invariants.violation_detected",
                                  false,
                                  indep_replay_viols_all + (indep_fuzz_viol_all ? 1 : 0),
                                  0,
                                  vw,
                                  "INVARIANT_VIOLATION");
            }

            // Unconditional evidence.json root & provenance validation (runs before gate subset / capability branches).
            if (!ev.isObject()) {
                acc.checkContract("G1", eff_run_g1, "evidence.root_not_object",
                                  false, ev, "JSON object", Json::object(),
                                  "MISSING_CANDIDATE_EVIDENCE");
            }
            const bool has_ev_run_id = ev.isObject() && ev.has("run_id") &&
                                       ev.at("run_id").isString() && !ev.at("run_id").asString().empty();
            const std::string ev_run_id = has_ev_run_id ? ev.at("run_id").asString() : "";
            const Json obs_ev_run_id = (ev.isObject() && ev.has("run_id")) ? ev.at("run_id") : Json(nullptr);
            Json prov_w = Json::object();
            prov_w["bundle_run_id"] = run_id;
            prov_w["evidence_run_id"] = obs_ev_run_id;
            prov_w["manifest_tick_count"] = static_cast<int64_t>(manifest_tick_count);
            prov_w["tape_tick_count"] = static_cast<int64_t>(tape_v3.header.tick_count);
            acc.checkContract("G1", eff_run_g1, "provenance.run_id_match",
                              has_ev_run_id && ev_run_id == run_id,
                              obs_ev_run_id, run_id, prov_w,
                              has_ev_run_id ? "" : "MISSING_CANDIDATE_EVIDENCE");
            acc.checkContract("G1", eff_run_g1, "provenance.tick_count_match",
                              manifest_tick_count == tape_v3.header.tick_count,
                              static_cast<int64_t>(tape_v3.header.tick_count),
                              static_cast<int64_t>(manifest_tick_count), prov_w);
            if (bundle.has("config_xxh3_64")) {
                const std::string want_cfg = bundle.at("config_xxh3_64").asString();
                const std::string got_cfg  = w_replay.at("config_xxh3_64").asString();
                acc.checkContract("G1", eff_run_g1, "provenance.config_xxh3_64_match",
                                  want_cfg == got_cfg, got_cfg, want_cfg, prov_w);
            }
            if (bundle.has("data_pack_xxh3_64")) {
                const std::string want_dp = bundle.at("data_pack_xxh3_64").asString();
                const std::string got_dp  = w_replay.at("data_pack_xxh3_64").asString();
                acc.checkContract("G1", eff_run_g1, "provenance.data_pack_xxh3_64_match",
                                  want_dp == got_dp, got_dp, want_dp, prov_w);
            }

            // Mandatory 3-way game_id match (bundle == plugin == non-empty tape) before G1 policy lookup.
            if (eff_run_g1) {
                Json id_w = Json::object();
                id_w["bundle_game_id"] = game_id;
                id_w["plugin_game_id"] = plugin_game_id;
                id_w["tape_game_id"] = tape_game_id;
                id_w["bundle_abi_version"] = static_cast<int64_t>(bundle_abi_ver);
                id_w["plugin_abi_version"] = static_cast<int64_t>(plugin_abi_ver);
                id_w["plugin_abi_entry"] = w_spec.has("abi_entry") ? w_spec.at("abi_entry") : Json("");
                id_w["tape_tick_hz"] = static_cast<int64_t>(tape_tick_hz);
                id_w["plugin_tick_hz"] = static_cast<int64_t>(plugin_tick_hz);

                acc.check("G1", "gate.game_id_mismatch",
                          game_id == plugin_game_id,
                          game_id, plugin_game_id, id_w);
                if (!tape_game_id.empty()) {
                    acc.check("G1", "gate.tape_game_id_mismatch",
                              tape_game_id == plugin_game_id && tape_game_id == game_id,
                              tape_game_id, plugin_game_id, id_w);
                }
                // P1-1: Mandatory loaded plugin ABI version & tape tick_hz match!
                acc.check("G1", "gate.abi_version_mismatch",
                          bundle_abi_ver == plugin_abi_ver,
                          static_cast<int64_t>(bundle_abi_ver),
                          static_cast<int64_t>(plugin_abi_ver), id_w);
                if (tape_tick_hz != 0u) {
                    acc.check("G1", "gate.tape_tick_hz_mismatch",
                              tape_tick_hz == plugin_tick_hz,
                              static_cast<int64_t>(tape_tick_hz),
                              static_cast<int64_t>(plugin_tick_hz), id_w);
                }
                // P0-2 secondary defense-in-depth: worker replay hashes must match tape header pins!
                if (!tape_v3.is_legacy_v1) {
                    const std::string want_tcfg = hexU64(tape_v3.header.config_xxh3_64);
                    const std::string got_tcfg  = w_replay.at("config_xxh3_64").asString();
                    const std::string want_tdp  = hexU64(tape_v3.header.data_pack_xxh3_64);
                    const std::string got_tdp   = w_replay.at("data_pack_xxh3_64").asString();
                    acc.check("G1", "provenance.tape_config_xxh3_64_mismatch",
                              want_tcfg == got_tcfg, got_tcfg, want_tcfg, id_w);
                    acc.check("G1", "provenance.tape_data_pack_xxh3_64_mismatch",
                              want_tdp == got_tdp, got_tdp, want_tdp, id_w);
                }
            }

            // --- G1: Rules, Provenance Binding, Independent Replay & Optional Policy-Pinned L3 Coverage ---
            if (eff_run_g1) {
                const bool has_p1 = policy.has("G1") && policy.at("G1").isObject();
                const bool has_e1 = ev.isObject() && ev.has("G1") && ev.at("G1").isObject();

                const std::string indep_state_chain = w_replay.at("state_chain_sha256").asString();
                const std::string indep_live_chain  = w_replay.has("live_state_chain_sha256")
                    ? w_replay.at("live_state_chain_sha256").asString() : "";
                const bool indep_live_eq_replay     = w_replay.has("live_equals_replay_independent")
                    ? w_replay.at("live_equals_replay_independent").asBool() : false;
                const std::string indep_l3_mask = w_replay.at("l3_event_mask").asString();
                const int64_t indep_replay_viols = indep_replay_viols_all;
                const bool indep_fuzz_viol = indep_fuzz_viol_all;
                const int64_t indep_snap_mm = w_fuzz.at("snapshot_mismatches").asInt();
                const int64_t indep_fuzz_ticks_executed = w_fuzz.at("ticks_executed").asInt();

                Json rw = Json::object();
                rw["independent_state_chain_sha256"] = indep_state_chain;
                rw["independent_live_state_chain_sha256"] = indep_live_chain;
                rw["independent_live_equals_replay"] = indep_live_eq_replay;
                rw["independent_l3_event_mask"] = indep_l3_mask;
                rw["independent_replay_violations"] = indep_replay_viols;
                rw["independent_fuzz_ticks_executed"] = indep_fuzz_ticks_executed;
                rw["plugin_declares_custom_invariants"] = plugin_declares_custom_inv;
                rw["policy_requires_custom_invariants"] = caps.cap_custom_invariants;
                rw["has_check_invariants_hook"] = plugin_has_inv_hook;
                rw["invariant_checks_executed"] = replay_inv_checks;
                rw["replay_ticks_executed"] = replay_ticks_executed;
                if (indep_replay_viols > 0) {
                    rw["first_replay_violation_id"] = w_replay.at("first_violation_id");
                    rw["first_replay_violation_tick"] = w_replay.at("first_violation_tick");
                }
                if (indep_fuzz_viol) {
                    rw["independent_fuzz_violation_id"] = w_fuzz.at("violation_id");
                    rw["independent_fuzz_failing_seed"] = w_fuzz.at("failing_seed");
                    rw["independent_fuzz_failing_tick"] = w_fuzz.at("failing_tick");
                }

                // Always enforce independent worker replay/fuzz invariants whenever G1 is active
                acc.check("G1", "live_vs_replay.independent_chain_match",
                          indep_live_eq_replay && !indep_live_chain.empty() && indep_live_chain == indep_state_chain,
                          indep_live_chain, indep_state_chain, rw);
                if (plugin_has_inv_hook && replay_ticks_executed > 0) {
                    acc.check("G1", "invariants.replay_checks_executed",
                              replay_inv_checks >= replay_ticks_executed,
                              replay_inv_checks, replay_ticks_executed, rw,
                              "MISSING_CUSTOM_INVARIANTS_HOOK");
                }
                acc.check("G1", "independent_replay.violations",
                          indep_replay_viols == 0, indep_replay_viols, 0, rw,
                          indep_replay_viols > 0 ? "INVARIANT_VIOLATION" : "");
                acc.check("G1", "independent_fuzz.violations",
                          !indep_fuzz_viol, indep_fuzz_viol ? 1 : 0, 0, rw,
                          indep_fuzz_viol
                              ? (indep_fuzz_missing_hook ? "MISSING_CUSTOM_INVARIANTS_HOOK" : "INVARIANT_VIOLATION")
                              : "");
                acc.check("G1", "independent_fuzz.snapshot_mismatches",
                          indep_snap_mm == 0, indep_snap_mm, 0, rw);
                const uint64_t expected_indep_fuzz = (indep_fuzz_ticks > 0)
                    ? indep_fuzz_ticks
                    : fallback_inv_fuzz_ticks;
                if (!indep_fuzz_viol && !indep_fuzz_missing_hook && expected_indep_fuzz > 0) {
                    acc.check("G1", "independent_fuzz.ticks_executed",
                              indep_fuzz_ticks_executed >= static_cast<int64_t>(expected_indep_fuzz),
                              indep_fuzz_ticks_executed,
                              static_cast<int64_t>(expected_indep_fuzz), rw);
                }

                const int64_t min_ticks_req = has_p1 ? policy.at("G1").at("min_ticks").asInt() : 1LL;
                if (!has_e1) {
                    const Json observed_e1 = (ev.isObject() && ev.has("G1")) ? ev.at("G1") : Json(nullptr);
                    Json mw = rw;
                    mw["evidence_has_G1"] = ev.isObject() && ev.has("G1");
                    mw["evidence_G1_value"] = observed_e1;
                    acc.check("G1", "g1.missing_candidate_evidence", false,
                              observed_e1, "non-null G1 object in evidence.json",
                              mw, "MISSING_CANDIDATE_EVIDENCE");
                    if (has_p1) {
                        acc.check("G1", "fuzz_ticks",
                                  indep_fuzz_ticks_executed >= min_ticks_req,
                                  indep_fuzz_ticks_executed, policy.at("G1").at("min_ticks"), mw);
                    }
                } else {
                    const Json& e1 = ev.at("G1");
                    const bool has_chain = e1.has("state_chain_sha256") && e1.at("state_chain_sha256").isString() &&
                                           isHex64(e1.at("state_chain_sha256").asString());
                    const Json obs_chain = e1.has("state_chain_sha256") ? e1.at("state_chain_sha256") : Json(nullptr);
                    const std::string claimed_state_chain = has_chain ? e1.at("state_chain_sha256").asString() : "";

                    const bool has_mask = e1.has("l3_event_mask") && e1.at("l3_event_mask").isString() &&
                                          isHex16Prefixed(e1.at("l3_event_mask").asString());
                    const Json obs_mask = e1.has("l3_event_mask") ? e1.at("l3_event_mask") : Json(nullptr);
                    const std::string claimed_l3_mask = has_mask ? e1.at("l3_event_mask").asString() : "";

                    rw["claimed_state_chain_sha256"] = obs_chain;
                    rw["claimed_l3_event_mask"] = obs_mask;

                    acc.check("G1", "independent_replay.state_chain_sha256",
                              has_chain && claimed_state_chain == indep_state_chain,
                              obs_chain, indep_state_chain, rw,
                              has_chain ? "" : "MISSING_CANDIDATE_EVIDENCE");
                    acc.check("G1", "independent_replay.l3_event_mask",
                              has_mask && claimed_l3_mask == indep_l3_mask,
                              obs_mask, indep_l3_mask, rw,
                              has_mask ? "" : "MISSING_CANDIDATE_EVIDENCE");

                    int64_t ticks = -1;
                    int64_t viols = -1;
                    int64_t snap_mm = -1;
                    Json obs_ticks, obs_viols, obs_snap;
                    const bool has_ticks = readBoundedNonNegInt(e1, "fuzz_ticks", kMaxSafeEvidenceCount, ticks, obs_ticks);
                    const bool has_viols = readBoundedNonNegInt(e1, "violations_total", kMaxSafeEvidenceCount, viols, obs_viols);
                    const bool has_snap  = readBoundedNonNegInt(e1, "snapshot_mismatches", kMaxSafeEvidenceCount, snap_mm, obs_snap);
                    const bool has_bot_eq = e1.has("bot_equals_replay") && e1.at("bot_equals_replay").isBool();
                    const bool has_live   = has_bot_eq ||
                        (e1.has("live_equals_replay") && e1.at("live_equals_replay").isBool());
                    const Json obs_live   = e1.has("bot_equals_replay")
                        ? e1.at("bot_equals_replay")
                        : (e1.has("live_equals_replay") ? e1.at("live_equals_replay") : Json(nullptr));
                    const bool live_eq_rep = has_bot_eq
                        ? e1.at("bot_equals_replay").asBool()
                        : (has_live && e1.at("live_equals_replay").asBool());
                    const std::string parity_check_name = e1.has("bot_equals_replay")
                        ? "bot_equals_replay" : "live_equals_replay";

                    bool l3_cov_valid = e1.has("l3_coverage") && e1.at("l3_coverage").isObject();
                    if (l3_cov_valid) {
                        for (const auto& [ck, cv] : e1.at("l3_coverage").asObject()) {
                            (void)ck;
                            if (!cv.isInt() || cv.asInt() < 0 || cv.asInt() > kMaxSafeEvidenceCount) {
                                l3_cov_valid = false;
                                break;
                            }
                        }
                    }
                    const Json obs_l3_cov = e1.has("l3_coverage") ? e1.at("l3_coverage") : Json(nullptr);
                    Json g1_w = e1.has("counterexample") ? e1.at("counterexample") : rw;

                    acc.check("G1", "violations_total", has_viols && viols == 0,
                              obs_viols, 0, g1_w, has_viols ? "" : "MISSING_CANDIDATE_EVIDENCE");
                    acc.check("G1", "fuzz_ticks", has_ticks && ticks >= min_ticks_req,
                              obs_ticks, min_ticks_req, g1_w, has_ticks ? "" : "MISSING_CANDIDATE_EVIDENCE");
                    acc.check("G1", "snapshot_mismatches", has_snap && snap_mm == 0,
                              obs_snap, 0, g1_w, has_snap ? "" : "MISSING_CANDIDATE_EVIDENCE");
                    acc.check("G1", parity_check_name, has_live && live_eq_rep,
                              obs_live, true, g1_w, has_live ? "" : "MISSING_CANDIDATE_EVIDENCE");
                    acc.check("G1", "g1.candidate_l3_coverage_valid", l3_cov_valid,
                              obs_l3_cov, "object mapping cell names to non-negative integers",
                              rw, l3_cov_valid ? "" : "MISSING_CANDIDATE_EVIDENCE");
                }

                // Always enforce policy-required L3 cells independently of candidate evidence presence.
                if (has_p1) {
                    const Json& p1 = policy.at("G1");
                    if (p1.has("require_all_l3_cells") && p1.at("require_all_l3_cells").asBool()) {
                        std::vector<std::string> req_cell_names;
                        if (p1.has("required_l3_cells_by_game") && p1.at("required_l3_cells_by_game").isObject() &&
                            p1.at("required_l3_cells_by_game").has(plugin_game_id)) {
                            for (const auto& cj : p1.at("required_l3_cells_by_game").at(plugin_game_id).asArray()) {
                                req_cell_names.push_back(cj.asString());
                            }
                        } else if (p1.has("required_l3_cells") && p1.at("required_l3_cells").isArray()) {
                            for (const auto& cj : p1.at("required_l3_cells").asArray()) {
                                req_cell_names.push_back(cj.asString());
                            }
                        } else {
                            for (const auto& cj : w_fuzz.at("l3_required_names").asArray()) {
                                req_cell_names.push_back(cj.asString());
                            }
                        }

                        const auto& w_rl3 = w_replay.at("l3_hits").asObject();
                        const auto& w_fl3 = w_fuzz.at("l3_hits").asObject();
                        const bool has_ev_l3 =
                            has_e1 && ev.at("G1").has("l3_coverage") && ev.at("G1").at("l3_coverage").isObject();

                        if (req_cell_names.empty()) {
                            acc.check("G1", "l3_required.empty_obligation_list", false,
                                      0, ">= 1 required L3 cell when require_all_l3_cells=true",
                                      rw, "ZERO_CHECKS_REJECT");
                        }
                        for (const auto& cname : req_cell_names) {
                            int64_t indep_hits = 0;
                            if (w_rl3.count(cname)) indep_hits += w_rl3.at(cname).asInt();
                            if (w_fl3.count(cname)) indep_hits += w_fl3.at(cname).asInt();
                            int64_t ev_hits = 0;
                            if (has_ev_l3) {
                                const auto& ev_l3 = ev.at("G1").at("l3_coverage").asObject();
                                if (ev_l3.count(cname) && ev_l3.at(cname).isInt()) {
                                    ev_hits = ev_l3.at(cname).asInt();
                                }
                            }

                            Json cw = Json::object();
                            cw["cell"] = cname;
                            cw["independent_hits"] = indep_hits;
                            cw["claimed_hits"] = ev_hits;
                            cw["candidate_evidence_present"] = has_ev_l3;
                            acc.check("G1", "l3_required." + cname, indep_hits >= 1 && ev_hits >= 1,
                                      indep_hits, 1, cw);
                        }
                    }
                }
            } else if (!g1_applicable) {
                acc.skipGate("G1");
            } else {
                acc.markNotRun("G1");
            }

            // --- G2: Geometry, Manifold Mesh (.aemesh OR .glb), High-Density Min Triangles, Skinning & Rig ---
            if (run_g2) {
                const bool has_p2 = policy.has("G2") && policy.at("G2").isObject();
                const bool has_e2 = ev.isObject() && ev.has("G2") && ev.at("G2").isObject();
                const Json& p2 = policy.at("G2");
                Json m_w = Json::object();
                m_w["format"] = mesh.format;
                m_w["vertex_count"] = static_cast<int64_t>(mesh.vertex_count);
                m_w["unique_position_count"] = static_cast<int64_t>(mesh.unique_position_count);
                m_w["triangle_count"] = static_cast<int64_t>(mesh.triangle_count);
                m_w["signed_volume"] = mesh.signed_volume;
                if (mesh.has_skin) {
                    m_w["skin_joint_count"] = static_cast<int64_t>(mesh.skin_joint_count);
                    m_w["max_joint_index"] = static_cast<int64_t>(mesh.max_joint_index);
                    m_w["joint_index_oob_count"] = static_cast<int64_t>(mesh.joint_index_oob_count);
                    m_w["weight_sum_bad_count"] = static_cast<int64_t>(mesh.weight_sum_bad_count);
                }

                if (!has_e2) {
                    const Json observed_e2 = (ev.isObject() && ev.has("G2")) ? ev.at("G2") : Json(nullptr);
                    acc.check("G2", "g2.missing_candidate_evidence", false,
                              observed_e2, "non-null G2 object in evidence.json",
                              m_w, "MISSING_CANDIDATE_EVIDENCE");
                }

                // CE-2: Enforce policy-declared minimum triangle density for 3D scene profile.
                if (has_p2 && p2.has("min_triangles")) {
                    const uint64_t min_tris = p2.at("min_triangles").asU64();
                    acc.check("G2", "mesh.min_triangles_violation",
                              mesh.triangle_count >= min_tris,
                              static_cast<int64_t>(mesh.triangle_count),
                              static_cast<int64_t>(min_tris), m_w);
                }

                const bool require_watertight = !has_p2 || !p2.has("require_watertight") || p2.at("require_watertight").asBool();
                acc.check("G2", "mesh.non_manifold_edges", mesh.non_manifold_edges == 0,
                          static_cast<int64_t>(mesh.non_manifold_edges), 0, m_w);
                if (require_watertight) {
                    acc.check("G2", "mesh.open_boundary_edges", mesh.open_boundary_edges == 0,
                              static_cast<int64_t>(mesh.open_boundary_edges), 0, m_w);
                }
                acc.check("G2", "mesh.degenerate_triangles", mesh.degenerate_triangles == 0,
                          static_cast<int64_t>(mesh.degenerate_triangles), 0, m_w);
                acc.check("G2", "mesh.inverted_triangles", mesh.inverted_triangles == 0,
                          static_cast<int64_t>(mesh.inverted_triangles), 0, m_w);
                if (mesh.has_skin) {
                    acc.check("G2", "mesh.skin_joint_index_oob", mesh.joint_index_oob_count == 0,
                              static_cast<int64_t>(mesh.joint_index_oob_count), 0, m_w);
                    acc.check("G2", "mesh.skin_weight_sum_bad", mesh.weight_sum_bad_count == 0,
                              static_cast<int64_t>(mesh.weight_sum_bad_count), 0, m_w);
                }

                const Json e2_safe = has_e2 ? ev.at("G2") : Json::object();
                double ev_pen_mm = 0.0;
                Json obs_pen, obs_pose;
                const bool has_ev_pen = readFiniteNonNegDouble(e2_safe, "max_penetration_mm", ev_pen_mm, obs_pen);
                const bool has_ev_pose = isValidWorstPose(e2_safe, obs_pose);
                const bool probe_pen_measured =
                    w_probe.has("penetration_measured") && w_probe.at("penetration_measured").asBool() &&
                    w_probe.has("max_penetration_mm") && w_probe.at("max_penetration_mm").isNumber();
                const double indep_pen_mm = probe_pen_measured ? w_probe.at("max_penetration_mm").asDouble() : 0.0;

                // A222: Present area ratios must be strictly positive finite numbers (> 0.0).
                bool ev_min_ar_present = false;
                bool ev_min_ar_valid = true;
                double ev_min_ar = 0.0;
                if (has_e2 && e2_safe.has("min_area_ratio")) {
                    ev_min_ar_present = true;
                    const Json& v = e2_safe.at("min_area_ratio");
                    ev_min_ar_valid = v.isNumber() && std::isfinite(v.asDouble()) && v.asDouble() > 0.0;
                    if (ev_min_ar_valid) ev_min_ar = v.asDouble();
                }
                bool ev_max_ar_present = false;
                bool ev_max_ar_valid = true;
                double ev_max_ar = 0.0;
                if (has_e2 && e2_safe.has("max_area_ratio")) {
                    ev_max_ar_present = true;
                    const Json& v = e2_safe.at("max_area_ratio");
                    ev_max_ar_valid = v.isNumber() && std::isfinite(v.asDouble()) && v.asDouble() > 0.0;
                    if (ev_max_ar_valid) ev_max_ar = v.asDouble();
                }

                // A221: Track availability per metric; exclude unmeasured mesh/probe area ratios from aggregation.
                const bool probe_ar_measured =
                    w_probe.has("area_ratios_measured") && w_probe.at("area_ratios_measured").asBool() &&
                    w_probe.has("min_area_ratio") && w_probe.at("min_area_ratio").isNumber() &&
                    w_probe.has("max_area_ratio") && w_probe.at("max_area_ratio").isNumber();
                const bool has_indep_ar = mesh.area_ratios_measured || probe_ar_measured;
                double indep_min_ar = std::numeric_limits<double>::infinity();
                double indep_max_ar = 0.0;
                if (mesh.area_ratios_measured) {
                    indep_min_ar = std::min(indep_min_ar, mesh.min_area_ratio);
                    indep_max_ar = std::max(indep_max_ar, mesh.max_area_ratio);
                }
                if (probe_ar_measured) {
                    indep_min_ar = std::min(indep_min_ar, w_probe.at("min_area_ratio").asDouble());
                    indep_max_ar = std::max(indep_max_ar, w_probe.at("max_area_ratio").asDouble());
                }

                double max_pen = p2.at("max_penetration_mm").asDouble();
                double min_ar_budget = p2.at("min_area_ratio").asDouble();
                double max_ar_budget = p2.at("max_area_ratio").asDouble();
                Json pw = Json::object();
                pw["worst_pose"] = obs_pose;
                pw["claimed_max_penetration_mm"] = obs_pen;
                pw["independent_penetration_measured"] = probe_pen_measured;
                pw["independent_max_penetration_mm"] = probe_pen_measured ? Json(indep_pen_mm) : Json("not_measured");
                pw["mesh_area_ratios_measured"] = mesh.area_ratios_measured;
                pw["mesh_min_area_ratio"] = mesh.area_ratios_measured ? Json(mesh.min_area_ratio) : Json("not_measured");
                pw["mesh_max_area_ratio"] = mesh.area_ratios_measured ? Json(mesh.max_area_ratio) : Json("not_measured");
                pw["probe_area_ratios_measured"] = probe_ar_measured;
                if (has_e2) {
                    acc.check("G2", "g2.candidate_worst_pose", has_ev_pose,
                              obs_pose, "non-empty string or non-negative integer", pw,
                              has_ev_pose ? "" : "MISSING_CANDIDATE_EVIDENCE");
                    if (ev_min_ar_present && !ev_min_ar_valid) {
                        acc.check("G2", "g2.invalid_candidate_min_area_ratio", false,
                                  e2_safe.at("min_area_ratio"), "finite number > 0", pw, "SCHEMA_VIOLATION");
                    }
                    if (ev_max_ar_present && !ev_max_ar_valid) {
                        acc.check("G2", "g2.invalid_candidate_max_area_ratio", false,
                                  e2_safe.at("max_area_ratio"), "finite number > 0", pw, "SCHEMA_VIOLATION");
                    }
                }
                const bool pen_ok = has_ev_pen && (ev_pen_mm <= max_pen) &&
                                    (!probe_pen_measured || indep_pen_mm <= max_pen);
                const Json pen_obs = !has_ev_pen
                    ? obs_pen
                    : Json(probe_pen_measured ? std::max(ev_pen_mm, indep_pen_mm) : ev_pen_mm);
                acc.check("G2", "rig.max_penetration_mm", pen_ok, pen_obs, max_pen, pw,
                          has_ev_pen ? "" : "MISSING_CANDIDATE_EVIDENCE");

                const bool ev_min_ar_reported = ev_min_ar_present && ev_min_ar_valid;
                const bool min_ar_have_any = has_indep_ar || ev_min_ar_reported;
                const bool min_ar_ok = min_ar_have_any &&
                                       (!has_indep_ar || indep_min_ar >= min_ar_budget) &&
                                       (!ev_min_ar_present || (ev_min_ar_valid && ev_min_ar >= min_ar_budget));
                Json min_ar_obs = Json("not_measured");
                if (has_indep_ar && ev_min_ar_reported) min_ar_obs = Json(std::min(indep_min_ar, ev_min_ar));
                else if (has_indep_ar) min_ar_obs = Json(indep_min_ar);
                else if (ev_min_ar_reported) min_ar_obs = Json(ev_min_ar);
                else if (ev_min_ar_present) min_ar_obs = e2_safe.at("min_area_ratio");
                acc.check("G2", "rig.min_area_ratio", min_ar_ok, min_ar_obs, p2.at("min_area_ratio"), pw,
                          min_ar_have_any ? "" : "MISSING_CANDIDATE_EVIDENCE");

                const bool ev_max_ar_reported = ev_max_ar_present && ev_max_ar_valid;
                const bool max_ar_have_any = has_indep_ar || ev_max_ar_reported;
                const bool max_ar_ok = max_ar_have_any &&
                                       (!has_indep_ar || indep_max_ar <= max_ar_budget) &&
                                       (!ev_max_ar_present || (ev_max_ar_valid && ev_max_ar <= max_ar_budget));
                Json max_ar_obs = Json("not_measured");
                if (has_indep_ar && ev_max_ar_reported) max_ar_obs = Json(std::max(indep_max_ar, ev_max_ar));
                else if (has_indep_ar) max_ar_obs = Json(indep_max_ar);
                else if (ev_max_ar_reported) max_ar_obs = Json(ev_max_ar);
                else if (ev_max_ar_present) max_ar_obs = e2_safe.at("max_area_ratio");
                acc.check("G2", "rig.max_area_ratio", max_ar_ok, max_ar_obs, p2.at("max_area_ratio"), pw,
                          max_ar_have_any ? "" : "MISSING_CANDIDATE_EVIDENCE");
            } else if (!cap_g2) {
                acc.skipGate("G2");
            } else {
                acc.markNotRun("G2");
            }

            // --- G3: Motion Continuity (rigged_character/3d_character) & Genre-Neutral Audio Sync (audio) ---
            if (run_g3) {
                const bool has_p3 = policy.has("G3") && policy.at("G3").isObject();
                const bool has_e3 = ev.isObject() && ev.has("G3") && ev.at("G3").isObject();
                const Json p3 = has_p3 ? policy.at("G3") : Json::object();
                const Json e3 = has_e3 ? ev.at("G3") : Json::object();
                Json w3 = Json::object();
                w3["motion_checks_enabled"] = run_g3_motion;
                w3["audio_sync_checks_enabled"] = run_g3_audio;

                if (!has_e3) {
                    const Json observed_e3 = (ev.isObject() && ev.has("G3")) ? ev.at("G3") : Json(nullptr);
                    acc.check("G3", "g3.missing_candidate_evidence", false,
                              observed_e3, "non-null G3 object in evidence.json",
                              w3, "MISSING_CANDIDATE_EVIDENCE");
                }

                if (run_g3_motion) {
                    double ev_cancel_um = 0.0;
                    Json obs_cancel;
                    const bool has_ev_cancel = readFiniteNonNegDouble(e3, "cancel_continuity_um", ev_cancel_um, obs_cancel);
                    const bool probe_cancel_measured =
                        w_probe.has("cancel_continuity_measured") && w_probe.at("cancel_continuity_measured").asBool() &&
                        w_probe.has("cancel_continuity_um") && w_probe.at("cancel_continuity_um").isNumber();
                    const double indep_cancel_um = probe_cancel_measured ? w_probe.at("cancel_continuity_um").asDouble() : 0.0;
                    w3["claimed_cancel_continuity_um"] = obs_cancel;
                    w3["independent_cancel_continuity_measured"] = probe_cancel_measured;
                    w3["independent_cancel_continuity_um"] = probe_cancel_measured ? Json(indep_cancel_um) : Json("not_measured");

                    const double max_cancel_um = (p3.has("max_cancel_um") && p3.at("max_cancel_um").isNumber())
                        ? p3.at("max_cancel_um").asDouble() : 100.0;
                    w3["max_cancel_um_budget"] = max_cancel_um;
                    const bool cancel_ok = has_ev_cancel && (ev_cancel_um <= max_cancel_um) &&
                                           (!probe_cancel_measured || indep_cancel_um <= max_cancel_um);
                    const Json cancel_obs = !has_ev_cancel
                        ? obs_cancel
                        : Json(probe_cancel_measured ? std::max(ev_cancel_um, indep_cancel_um) : ev_cancel_um);
                    acc.check("G3", "cancel_continuity_um", cancel_ok, cancel_obs, max_cancel_um, w3,
                              has_ev_cancel ? "" : "MISSING_CANDIDATE_EVIDENCE");
                } else {
                    w3["motion_checks_skipped_by_capability"] = true;
                }

                if (run_g3_audio) {
                    int64_t ev_sample_err = 0;
                    Json obs_sample;
                    const bool has_ev_sample = readBoundedNonNegInt(
                        e3, "contact_sample_offset_max", kMaxSafeEvidenceCount, ev_sample_err, obs_sample);
                    const int64_t max_sample_off = (p3.has("max_sample_offset") && p3.at("max_sample_offset").isNumber())
                        ? p3.at("max_sample_offset").asInt()
                        : ((p3.has("max_contact_sample_offset") && p3.at("max_contact_sample_offset").isNumber())
                            ? p3.at("max_contact_sample_offset").asInt() : 0);
                    const int64_t indep_sample_err = w_replay.at("contact_sample_offset_max").asInt();
                    w3["claimed_contact_sample_offset_max"] = obs_sample;
                    w3["independent_contact_sample_offset_max"] = indep_sample_err;

                    const bool sample_ok = has_ev_sample && (ev_sample_err <= max_sample_off) &&
                                           (indep_sample_err <= max_sample_off);
                    const Json sample_obs = !has_ev_sample ? obs_sample : Json(std::max(ev_sample_err, indep_sample_err));
                    acc.check("G3", "contact_sample_offset_max", sample_ok, sample_obs, max_sample_off, w3,
                              has_ev_sample ? "" : "MISSING_CANDIDATE_EVIDENCE");
                }
            } else if (!cap_g3) {
                acc.skipGate("G3");
            } else {
                acc.markNotRun("G3");
            }

            // --- G4: Frame Integrity, Non-Degeneracy (CE-1), External Ref Pin (CE-4), RGB MAE & Repeat ---
            if (run_g4) {
                const bool has_e4 = ev.isObject() && ev.has("G4") && ev.at("G4").isObject();
                const Json& p4 = policy.at("G4");
                const Json e4 = has_e4 ? ev.at("G4") : Json::object();

                int64_t ev_nan = 0;
                int64_t ev_inf = 0;
                int64_t ev_rep = 0;
                Json obs_nan, obs_inf, obs_rep;
                const bool has_ev_nan = readBoundedNonNegInt(e4, "nan_pixels", kMaxSafeEvidenceCount, ev_nan, obs_nan);
                const bool has_ev_inf = readBoundedNonNegInt(e4, "inf_pixels", kMaxSafeEvidenceCount, ev_inf, obs_inf);
                const bool has_ev_rep = readBoundedNonNegInt(e4, "repeat_frame_mismatches", kMaxSafeEvidenceCount, ev_rep, obs_rep);

                const int64_t indep_nan = static_cast<int64_t>(f_actual_vs_ref.nan_pixels);
                const int64_t indep_inf = static_cast<int64_t>(f_actual_vs_ref.inf_pixels);
                const int64_t indep_rep = f_actual_vs_rep.bit_exact ? 0LL : 1LL;
                const int64_t diag_nan  = has_ev_nan ? saturatingAddI64(indep_nan, ev_nan) : indep_nan;
                const int64_t diag_inf  = has_ev_inf ? saturatingAddI64(indep_inf, ev_inf) : indep_inf;
                const int64_t diag_rep  = has_ev_rep ? saturatingAddI64(indep_rep, ev_rep) : indep_rep;

                Json w4 = Json::object();
                w4["format"] = f_actual_vs_ref.format;
                w4["color_type"] = f_actual_vs_ref.color_type;
                w4["color_space"] = f_actual_vs_ref.color_space;
                w4["width"] = static_cast<int64_t>(f_actual_vs_ref.width);
                w4["height"] = static_cast<int64_t>(f_actual_vs_ref.height);
                w4["unique_colors"] = static_cast<int64_t>(f_actual_vs_ref.unique_colors);
                w4["laplacian_energy"] = f_actual_vs_ref.laplacian_energy;
                w4["plane_residual_rms"] = f_actual_vs_ref.plane_residual_rms;
                w4["is_flat_or_gradient"] = f_actual_vs_ref.is_flat_or_gradient;
                w4["fixed_rgb_mae8"] = f_actual_vs_ref.rgb_mae8;
                w4["max_pixel_err"] = static_cast<int64_t>(f_actual_vs_ref.max_pixel_err);
                w4["worst_xy"] = Json(Json::Array{static_cast<int64_t>(f_actual_vs_ref.worst_x),
                                                  static_cast<int64_t>(f_actual_vs_ref.worst_y)});
                w4["actual_sha256"] = f_actual_vs_ref.rgb_sha256;
                w4["ref_file_sha256"] = cf_ref.sha256;
                w4["repeat_bit_exact"] = f_actual_vs_rep.bit_exact;
                w4["claimed_nan_pixels"] = obs_nan;
                w4["independent_nan_pixels"] = indep_nan;
                w4["claimed_inf_pixels"] = obs_inf;
                w4["independent_inf_pixels"] = indep_inf;
                w4["claimed_repeat_frame_mismatches"] = obs_rep;
                w4["independent_repeat_frame_mismatches"] = indep_rep;
                w4["repeat_frame_mismatches"] = diag_rep;
                w4["nan_pixels"] = diag_nan;

                if (!has_e4) {
                    const Json observed_e4 = (ev.isObject() && ev.has("G4")) ? ev.at("G4") : Json(nullptr);
                    acc.check("G4", "g4.missing_candidate_evidence", false,
                              observed_e4, "non-null G4 object in evidence.json",
                              w4, "MISSING_CANDIDATE_EVIDENCE");
                }

                // CE-1: Reject solid-color or linear-gradient frames even when MAE == 0.
                acc.check("G4", "visual.degenerate_flat_or_gradient_frame",
                          !f_actual_vs_ref.is_flat_or_gradient,
                          f_actual_vs_ref.plane_residual_rms, 1.5, w4);

                // CE-4: External read-only policy ref frame SHA-256 pin (blocks self-copied frame_ref).
                if (p4.has("pinned_ref_frame_sha256")) {
                    const std::string pinned_ref = p4.at("pinned_ref_frame_sha256").asString();
                    w4["pinned_ref_frame_sha256"] = pinned_ref;
                    acc.check("G4", "visual.ref_frame_pin_mismatch",
                              cf_ref.sha256 == pinned_ref,
                              cf_ref.sha256, pinned_ref, w4);
                }

                // Evaluate independent and candidate 64-bit error counts separately (never wrap-sum).
                acc.check("G4", "nan_pixels",
                          indep_nan == 0 && has_ev_nan && ev_nan == 0,
                          has_ev_nan ? Json(diag_nan) : obs_nan, 0, w4,
                          has_ev_nan ? "" : "MISSING_CANDIDATE_EVIDENCE");
                acc.check("G4", "inf_pixels",
                          indep_inf == 0 && has_ev_inf && ev_inf == 0,
                          has_ev_inf ? Json(diag_inf) : obs_inf, 0, w4,
                          has_ev_inf ? "" : "MISSING_CANDIDATE_EVIDENCE");
                acc.check("G4", "black_frames", !f_actual_vs_ref.is_black, f_actual_vs_ref.is_black ? 1 : 0, 0, w4);
                acc.check("G4", "white_frames", !f_actual_vs_ref.is_white, f_actual_vs_ref.is_white ? 1 : 0, 0, w4);
                acc.check("G4", "fixed_rgb_mae8", f_actual_vs_ref.rgb_mae8 <= p4.at("max_rgb_mae8").asDouble(),
                          f_actual_vs_ref.rgb_mae8, p4.at("max_rgb_mae8"), w4);
                acc.check("G4", "repeat_frame_mismatches",
                          f_actual_vs_rep.bit_exact && has_ev_rep && ev_rep == 0,
                          has_ev_rep ? Json(diag_rep) : obs_rep, 0, w4,
                          has_ev_rep ? "" : "MISSING_CANDIDATE_EVIDENCE");
            } else if (!cap_g4) {
                acc.skipGate("G4");
            } else {
                acc.markNotRun("G4");
            }

            // --- G5: Audio Provenance/Metering (when audio ON) + Text/HUD Layout & WCAG Contrast (when text_ui ON) ---
            if (run_g5) {
                const bool has_e5 = ev.isObject() && ev.has("G5") && ev.at("G5").isObject();
                const Json& p5 = policy.at("G5");
                const Json e5 = has_e5 ? ev.at("G5") : Json::object();

                if (!has_e5) {
                    const Json observed_e5 = (ev.isObject() && ev.has("G5")) ? ev.at("G5") : Json(nullptr);
                    acc.check("G5", "g5.missing_candidate_evidence", false,
                              observed_e5, "non-null G5 object in evidence.json",
                              Json::object(), "MISSING_CANDIDATE_EVIDENCE");
                }

                if (run_g5_audio) {
                    Json w5a = Json::object();
                    w5a["manifest_sample_rate"] = static_cast<int64_t>(manifest_sample_rate);
                    w5a["manifest_audio_frames"] = static_cast<int64_t>(manifest_audio_frames);
                    w5a["expected_audio_frames_from_ticks"] = static_cast<int64_t>(expected_audio_frames);
                    w5a["wav_sample_hz"] = static_cast<int64_t>(aud.sample_hz);
                    w5a["wav_channels"] = static_cast<int64_t>(aud.channels);
                    w5a["wav_total_frames"] = static_cast<int64_t>(aud.total_frames);
                    w5a["pre_write_sample_hz"] = static_cast<int64_t>(aud.pre_write_sample_hz);
                    w5a["pre_write_channels"] = static_cast<int64_t>(aud.pre_write_channels);
                    w5a["pre_write_frames"] = static_cast<int64_t>(aud.pre_write_frames);
                    w5a["provenance_format_match"] = aud.provenance_format_match;
                    w5a["signal_correlation_ok"] = aud.signal_correlation_ok;
                    w5a["max_signal_diff"] = std::isfinite(aud.max_signal_diff) ? aud.max_signal_diff : 1e9;
                    w5a["rms_signal_diff"] = aud.rms_signal_diff;
                    w5a["first_signal_mismatch_frame"] = aud.first_signal_mismatch_frame;
                    w5a["pre_write_clips"] = static_cast<int64_t>(aud.pre_write_clips);
                    w5a["first_pre_write_clip_frame"] = aud.first_pre_write_clip_frame;
                    w5a["pre_write_dbtp"] = aud.pre_write_dbtp;
                    w5a["post_write_near_fullscale"] = static_cast<int64_t>(aud.post_write_near_fullscale);
                    w5a["first_near_fullscale_frame"] = aud.first_near_fullscale_frame;
                    w5a["lufs_i"] = aud.lufs_i;
                    w5a["dbtp"] = aud.dbtp;
                    w5a["dc_max_abs"] = std::max(std::abs(aud.dc_offset[0]), std::abs(aud.dc_offset[1]));

                    const uint64_t replay_exp_frames = w_replay.at("expected_audio_frames").asU64();
                    const std::string replay_exp_pre_sha = w_replay.at("expected_prewrite_sha256").asString();
                    const std::string replay_exp_wav_sha = w_replay.at("expected_wav_sha256").asString();
                    const bool replay_pre_checked = w_replay.at("replay_prewrite_checked").asBool();
                    const bool replay_pre_frames_ok = w_replay.at("replay_prewrite_frames_match").asBool();
                    const double replay_pre_max_diff = w_replay.at("replay_prewrite_max_abs_diff").asDouble();
                    const int64_t replay_first_mm = w_replay.at("replay_prewrite_first_mismatch_frame").asInt();

                    w5a["independent_expected_audio_frames"] = static_cast<int64_t>(replay_exp_frames);
                    w5a["independent_expected_prewrite_sha256"] = replay_exp_pre_sha;
                    w5a["submitted_prewrite_sha256"] = cf_pre.sha256;
                    w5a["independent_expected_wav_sha256"] = replay_exp_wav_sha;
                    w5a["submitted_wav_sha256"] = cf_wav.sha256;
                    w5a["replay_prewrite_max_abs_diff"] = replay_pre_max_diff;
                    w5a["replay_prewrite_first_mismatch_frame"] = replay_first_mm;

                    const bool replay_pcm_ok =
                        replay_pre_checked &&
                        replay_pre_frames_ok &&
                        (replay_exp_frames == aud.pre_write_frames) &&
                        (replay_exp_frames == aud.total_frames) &&
                        (replay_pre_max_diff <= 1e-6) &&
                        (cf_pre.sha256 == replay_exp_pre_sha);

                    acc.check("G5", "audio.replay_pcm_mismatch",
                              replay_pcm_ok, replay_pre_max_diff, 1e-6, w5a);
                    acc.check("G5", "audio.provenance_sample_rate_match",
                              aud.sample_hz == manifest_sample_rate &&
                              aud.pre_write_sample_hz == manifest_sample_rate &&
                              plugin_sample_hz == manifest_sample_rate,
                              static_cast<int64_t>(aud.sample_hz), static_cast<int64_t>(manifest_sample_rate), w5a);
                    acc.check("G5", "audio.provenance_channel_match",
                              aud.channels == aud.pre_write_channels && aud.channels == 2,
                              static_cast<int64_t>(aud.channels), static_cast<int64_t>(aud.pre_write_channels), w5a);
                    acc.check("G5", "audio.provenance_frames_match",
                              aud.total_frames == aud.pre_write_frames &&
                              aud.total_frames == manifest_audio_frames &&
                              manifest_audio_frames == expected_audio_frames,
                              static_cast<int64_t>(aud.total_frames), static_cast<int64_t>(aud.pre_write_frames), w5a);
                    acc.check("G5", "audio.pre_post_signal_correlation",
                              aud.signal_correlation_checked && aud.signal_correlation_ok,
                              std::isfinite(aud.max_signal_diff) ? aud.max_signal_diff : 1e9,
                              (aud.bits_per_sample == 16) ? 2e-4 : 1e-5, w5a);
                    acc.check("G5", "audio.pre_write_clips", aud.pre_write_clips == 0,
                              static_cast<int64_t>(aud.pre_write_clips), 0, w5a);
                    acc.check("G5", "audio.post_write_near_fullscale", aud.post_write_near_fullscale == 0,
                              static_cast<int64_t>(aud.post_write_near_fullscale), 0, w5a);
                    acc.check("G5", "audio.dbtp", aud.dbtp <= p5.at("max_dbtp").asDouble(),
                              aud.dbtp, p5.at("max_dbtp"), w5a);
                    acc.check("G5", "audio.pre_write_dbtp", aud.pre_write_dbtp <= p5.at("max_dbtp").asDouble(),
                              aud.pre_write_dbtp, p5.at("max_dbtp"), w5a);
                    double lufs_lo = p5.at("lufs_min").asDouble();
                    double lufs_hi = p5.at("lufs_max").asDouble();
                    acc.check("G5", "audio.lufs_i", aud.lufs_i >= lufs_lo && aud.lufs_i <= lufs_hi,
                              aud.lufs_i, Json(Json::Array{lufs_lo, lufs_hi}), w5a);
                    double dc_abs = std::max(std::abs(aud.dc_offset[0]), std::abs(aud.dc_offset[1]));
                    acc.check("G5", "audio.dc_offset", dc_abs <= p5.at("max_abs_dc").asDouble(),
                              dc_abs, p5.at("max_abs_dc"), w5a);
                }

                if (run_g5_hud) {
                    int64_t ev_hud_ov = 0;
                    int64_t ev_hud_oob = 0;
                    double ev_hud_cr = 0.0;
                    Json obs_ov, obs_oob, obs_cr;
                    const bool has_ev_ov  = readBoundedNonNegInt(e5, "hud_overlap_pairs", kMaxSafeEvidenceCount, ev_hud_ov, obs_ov);
                    const bool has_ev_oob = readBoundedNonNegInt(e5, "hud_out_of_safe_area", kMaxSafeEvidenceCount, ev_hud_oob, obs_oob);
                    const bool has_ev_cr  = readFiniteNonNegDouble(e5, "hud_min_wcag_contrast", ev_hud_cr, obs_cr);

                    const int64_t indep_hud_ov     = w_replay.at("hud_overlap_pairs").asInt();
                    const int64_t indep_hud_oob    = w_replay.at("hud_out_of_safe_area").asInt();
                    const int64_t indep_hud_active = w_replay.has("hud_active_sample_count")
                        ? w_replay.at("hud_active_sample_count").asInt() : 0;
                    const double indep_hud_cr      = (indep_hud_active > 0)
                        ? w_replay.at("hud_min_wcag_contrast").asDouble() : 0.0;
                    const double min_wcag          = p5.at("min_wcag_contrast").asDouble();
                    const bool require_active_hud  = !(p5.has("require_active_hud") &&
                                                       p5.at("require_active_hud").isBool() &&
                                                       !p5.at("require_active_hud").asBool());

                    Json w5h = Json::object();
                    w5h["claimed_hud_overlap_pairs"] = obs_ov;
                    w5h["claimed_hud_out_of_safe_area"] = obs_oob;
                    w5h["claimed_hud_min_wcag_contrast"] = obs_cr;
                    w5h["independent_hud_overlap_pairs"] = indep_hud_ov;
                    w5h["independent_hud_out_of_safe_area"] = indep_hud_oob;
                    w5h["independent_hud_active_sample_count"] = indep_hud_active;
                    w5h["independent_hud_min_wcag_contrast"] = indep_hud_cr;

                    acc.check("G5", "hud.overlap_pairs",
                              indep_hud_ov == 0 && has_ev_ov && ev_hud_ov == 0,
                              has_ev_ov ? Json(std::max(ev_hud_ov, indep_hud_ov)) : obs_ov, 0, w5h,
                              has_ev_ov ? "" : "MISSING_CANDIDATE_EVIDENCE");
                    acc.check("G5", "hud.out_of_safe_area",
                              indep_hud_oob == 0 && has_ev_oob && ev_hud_oob == 0,
                              has_ev_oob ? Json(std::max(ev_hud_oob, indep_hud_oob)) : obs_oob, 0, w5h,
                              has_ev_oob ? "" : "MISSING_CANDIDATE_EVIDENCE");
                    const bool hud_samples_ok = (!require_active_hud) || (min_wcag <= 0.0) || (indep_hud_active > 0);
                    const bool hud_cr_ok = hud_samples_ok && indep_hud_cr >= min_wcag &&
                                           has_ev_cr && ev_hud_cr >= min_wcag;
                    const std::string hud_cr_err = !has_ev_cr
                        ? "MISSING_CANDIDATE_EVIDENCE"
                        : (!hud_samples_ok ? "HUD_NO_ACTIVE_SAMPLES" : "");
                    acc.check("G5", "hud.min_wcag_contrast",
                              hud_cr_ok,
                              !hud_samples_ok ? Json(0.0)
                                              : (has_ev_cr ? Json(std::min(ev_hud_cr, indep_hud_cr)) : obs_cr),
                              p5.at("min_wcag_contrast"), w5h,
                              hud_cr_err);
                }
            } else if (!cap_g5) {
                acc.skipGate("G5");
            } else {
                acc.markNotRun("G5");
            }

            // --- G6: Balance & Deadlock (ONLY when versus_balance capability is enabled) ---
            if (run_g6) {
                const bool has_e6 = ev.isObject() && ev.has("G6") && ev.at("G6").isObject();
                const Json& p6 = policy.at("G6");
                const Json e6 = has_e6 ? ev.at("G6") : Json::object();

                int64_t ev_games = 0;
                int64_t ev_unfin = 0;
                int64_t ev_deadl = 0;
                double ev_wr = 0.0;
                int64_t ev_med = 0;
                Json obs_games, obs_unfin, obs_deadl, obs_wr, obs_med;
                const bool has_ev_games = readBoundedNonNegInt(e6, "games", kMaxSafeEvidenceCount, ev_games, obs_games);
                const bool has_ev_unfin = readBoundedNonNegInt(e6, "unfinished", kMaxSafeEvidenceCount, ev_unfin, obs_unfin);
                const bool has_ev_deadl = readBoundedNonNegInt(e6, "deadlocks", kMaxSafeEvidenceCount, ev_deadl, obs_deadl);
                const bool has_ev_wr    = readFiniteDoubleInRange(e6, "p0_win_rate", 0.0, 1.0, ev_wr, obs_wr);
                const bool has_ev_med   = readBoundedNonNegInt(e6, "median_ticks", kMaxSafeEvidenceCount, ev_med, obs_med);

                const int64_t w_games = w_sp.at("games").asInt();
                const int64_t w_unfin = w_sp.at("unfinished").asInt();
                const int64_t w_deadl = w_sp.at("deadlocks").asInt();
                const double w_wr     = w_sp.at("p0_win_rate").asDouble();
                const int64_t w_med   = w_sp.at("median_ticks").asInt();

                const int64_t min_games = p6.at("min_games").asInt();
                const double wr_lo      = p6.at("win_rate_min").asDouble();
                const double wr_hi      = p6.at("win_rate_max").asDouble();
                const int64_t med_lo    = p6.at("median_ticks_min").asInt();
                const int64_t med_hi    = p6.at("median_ticks_max").asInt();

                Json w6 = Json::object();
                w6["claimed_games"] = obs_games;
                w6["independent_games"] = w_games;
                w6["requested_independent_games"] = static_cast<int64_t>(indep_sp_games);
                w6["claimed_unfinished"] = obs_unfin;
                w6["independent_unfinished"] = w_unfin;
                w6["claimed_deadlocks"] = obs_deadl;
                w6["independent_deadlocks"] = w_deadl;
                w6["claimed_p0_win_rate"] = obs_wr;
                w6["independent_p0_win_rate"] = w_wr;
                w6["claimed_median_ticks"] = obs_med;
                w6["independent_median_ticks"] = w_med;
                w6["first_unfinished_seed"] = w_sp.at("first_unfinished_seed");

                if (!has_e6) {
                    const Json observed_e6 = (ev.isObject() && ev.has("G6")) ? ev.at("G6") : Json(nullptr);
                    acc.check("G6", "g6.missing_candidate_evidence", false,
                              observed_e6, "non-null G6 object in evidence.json",
                              w6, "MISSING_CANDIDATE_EVIDENCE");
                }

                const bool games_ok = has_ev_games && (ev_games >= min_games) &&
                                      (w_games >= static_cast<int64_t>(indep_sp_games));
                const Json games_obs = !has_ev_games
                    ? obs_games
                    : Json((ev_games < min_games) ? ev_games : w_games);
                acc.check("G6", "selfplay.games", games_ok, games_obs, p6.at("min_games"), w6,
                          has_ev_games ? "" : "MISSING_CANDIDATE_EVIDENCE");

                acc.check("G6", "selfplay.unfinished",
                          has_ev_unfin && ev_unfin == 0 && w_unfin == 0,
                          has_ev_unfin ? Json(std::max(ev_unfin, w_unfin)) : obs_unfin, 0, w6,
                          has_ev_unfin ? "" : "MISSING_CANDIDATE_EVIDENCE");

                acc.check("G6", "selfplay.deadlocks",
                          has_ev_deadl && ev_deadl == 0 && w_deadl == 0,
                          has_ev_deadl ? Json(std::max(ev_deadl, w_deadl)) : obs_deadl, 0, w6,
                          has_ev_deadl ? "" : "MISSING_CANDIDATE_EVIDENCE");

                const bool cand_wr_ok = has_ev_wr && (ev_wr >= wr_lo && ev_wr <= wr_hi);
                const bool indep_wr_ok = (w_wr >= wr_lo && w_wr <= wr_hi);
                const Json wr_obs = !has_ev_wr ? obs_wr : Json(!cand_wr_ok ? ev_wr : w_wr);
                acc.check("G6", "selfplay.win_rate", cand_wr_ok && indep_wr_ok,
                          wr_obs, Json(Json::Array{wr_lo, wr_hi}), w6,
                          has_ev_wr ? "" : "MISSING_CANDIDATE_EVIDENCE");

                const bool cand_med_ok = has_ev_med && (ev_med >= med_lo && ev_med <= med_hi);
                const bool indep_med_ok = (w_med >= med_lo && w_med <= med_hi);
                const Json med_obs = !has_ev_med ? obs_med : Json(!cand_med_ok ? ev_med : w_med);
                acc.check("G6", "selfplay.median_ticks", cand_med_ok && indep_med_ok,
                          med_obs, Json(Json::Array{med_lo, med_hi}), w6,
                          has_ev_med ? "" : "MISSING_CANDIDATE_EVIDENCE");
            } else if (!cap_g6) {
                acc.skipGate("G6");
            } else {
                acc.markNotRun("G6");
            }

            // --- G_SAVE_MIGRATE: ONLY when save_migrate capability is enabled ---
            Json indep_save_migrate = Json::object();
            if (run_save_migrate) {
                acc.check_save_migrate = true;
                if (!wres.payload.has("save_migrate") || !wres.payload.at("save_migrate").isObject()) {
                    acc.check("G_SAVE_MIGRATE", "save_migrate.worker_probe_missing", false, false, true);
                } else {
                    const Json& sm = wres.payload.at("save_migrate");
                    indep_save_migrate = sm;
                    const bool has_mig    = sm.has("plugin_has_migrate") && sm.at("plugin_has_migrate").asBool();
                    const bool parse_ok   = sm.has("legacy_parse_ok") && sm.at("legacy_parse_ok").asBool();
                    const bool older_ver  = sm.has("legacy_schema_older") && sm.at("legacy_schema_older").asBool();
                    const bool gid_ok     = sm.has("legacy_game_id_match") && sm.at("legacy_game_id_match").asBool();
                    const bool ref_gid_ok = !has_ref_save ||
                                            (sm.has("reference_game_id_match") && sm.at("reference_game_id_match").asBool());
                    const bool cfg_ok     = sm.has("legacy_config_hash_match") && sm.at("legacy_config_hash_match").asBool();
                    const bool dp_ok      = sm.has("legacy_data_pack_hash_match") && sm.at("legacy_data_pack_hash_match").asBool();
                    const bool mig_ok     = sm.has("migrate_succeeded") && sm.at("migrate_succeeded").asBool();
                    const bool tick_ok    = sm.has("tick_continuity_ok") && sm.at("tick_continuity_ok").asBool();
                    const int64_t mig_viols = sm.has("post_migrate_violations") ? sm.at("post_migrate_violations").asInt() : 1;
                    const bool rel_exact  = sm.has("upgraded_reload_bit_exact") && sm.at("upgraded_reload_bit_exact").asBool();
                    const bool cor_ok     = sm.has("corrupt_reject_all_passed") && sm.at("corrupt_reject_all_passed").asBool();
                    const int64_t cor_mut = sm.has("corrupt_max_mutated_bytes") ? sm.at("corrupt_max_mutated_bytes").asInt() : -1;

                    acc.check("G_SAVE_MIGRATE", "save_migrate.plugin_has_migrate", has_mig, has_mig, true, sm);
                    acc.check("G_SAVE_MIGRATE", "save_migrate.legacy_parse_ok", parse_ok, parse_ok, true, sm);
                    acc.check("G_SAVE_MIGRATE", "save_migrate.legacy_schema_older", older_ver, older_ver, true, sm);
                    Json gid_witness = sm;
                    std::string mismatch_source = "none";
                    Json observed_gid = sm.has("legacy_game_identity") ? sm.at("legacy_game_identity") : Json("");
                    if (!gid_ok && !ref_gid_ok) {
                        mismatch_source = "both";
                        const std::string lg = sm.has("legacy_game_identity") ? sm.at("legacy_game_identity").asString() : "";
                        const std::string rg = sm.has("reference_game_identity") ? sm.at("reference_game_identity").asString() : "";
                        const std::string lh = sm.has("legacy_game_id_hash") ? sm.at("legacy_game_id_hash").asString() : "0x0000000000000000";
                        const std::string rh = sm.has("reference_game_id_hash") ? sm.at("reference_game_id_hash").asString() : "0x0000000000000000";
                        observed_gid = Json(std::string("legacy=") + (lg.empty() ? lh : lg) +
                                            ",reference=" + (rg.empty() ? rh : rg));
                    } else if (!gid_ok) {
                        mismatch_source = "legacy_save";
                        const std::string lg = sm.has("legacy_game_identity") ? sm.at("legacy_game_identity").asString() : "";
                        const std::string lh = sm.has("legacy_game_id_hash") ? sm.at("legacy_game_id_hash").asString() : "0x0000000000000000";
                        observed_gid = Json(lg.empty() ? lh : lg);
                    } else if (!ref_gid_ok) {
                        mismatch_source = "reference_save";
                        const std::string rg = sm.has("reference_game_identity") ? sm.at("reference_game_identity").asString() : "";
                        const std::string rh = sm.has("reference_game_id_hash") ? sm.at("reference_game_id_hash").asString() : "0x0000000000000000";
                        observed_gid = Json(rg.empty() ? rh : rg);
                    }
                    gid_witness["mismatch_source"] = mismatch_source;
                    acc.check("G_SAVE_MIGRATE", "save_migrate.game_id_mismatch",
                              gid_ok && ref_gid_ok,
                              observed_gid,
                              sm.has("plugin_game_id") ? sm.at("plugin_game_id") : Json(game_id),
                              gid_witness);
                    acc.check("G_SAVE_MIGRATE", "save_migrate.config_hash_match", cfg_ok, cfg_ok, true, sm);
                    acc.check("G_SAVE_MIGRATE", "save_migrate.data_pack_hash_match", dp_ok, dp_ok, true, sm);
                    acc.check("G_SAVE_MIGRATE", "save_migrate.migrate_succeeded", mig_ok, mig_ok, true, sm);
                    acc.check("G_SAVE_MIGRATE", "save_migrate.tick_mismatch", tick_ok,
                              sm.has("post_migrate_tick") ? sm.at("post_migrate_tick") : Json(-1),
                              sm.has("legacy_saved_tick") ? sm.at("legacy_saved_tick") : Json(-1), sm);
                    acc.check("G_SAVE_MIGRATE", "save_migrate.post_migrate_invariants",
                              mig_viols == 0, mig_viols, 0, sm);
                    acc.check("G_SAVE_MIGRATE", "save_migrate.upgraded_reload_bit_exact", rel_exact, rel_exact, true, sm);

                    // Fail-closed baseline requirement: MUST verify state equivalence against either
                    // a valid compatible reference_save OR a continuous from-scratch tape covering [0..saved_tick).
                    const bool ref_checked  = has_ref_save && sm.has("reference_baseline_checked") &&
                                              sm.at("reference_baseline_checked").asBool();
                    const bool cont_checked = sm.has("continuous_baseline_checked") &&
                                              sm.at("continuous_baseline_checked").asBool();
                    const bool has_verifiable_baseline = ref_checked || cont_checked;
                    acc.check("G_SAVE_MIGRATE", "save_migrate.baseline_unverifiable",
                              has_verifiable_baseline,
                              has_verifiable_baseline ? "verified_baseline" : "none",
                              "reference_save_or_continuous_tape_to_saved_tick",
                              sm);
                    if (ref_checked) {
                        const bool ref_exact = sm.has("reference_bit_exact") && sm.at("reference_bit_exact").asBool();
                        acc.check("G_SAVE_MIGRATE", "save_migrate.state_divergence", ref_exact, ref_exact, true, sm);
                    } else if (cont_checked) {
                        const bool cont_exact = sm.has("continuous_baseline_bit_exact") && sm.at("continuous_baseline_bit_exact").asBool();
                        acc.check("G_SAVE_MIGRATE", "save_migrate.state_divergence", cont_exact, cont_exact, true, sm);
                    }
                    acc.check("G_SAVE_MIGRATE", "save_migrate.corrupt_reject_zero_byte_mutation",
                              cor_ok && cor_mut == 0, cor_mut, 0, sm);
                    const int64_t verified_mig_ticks =
                        (sm.has("verify_ticks") && sm.at("verify_ticks").isInt())
                            ? sm.at("verify_ticks").asInt() : -1;
                    acc.check("G_SAVE_MIGRATE", "save_migrate.verify_ticks_match",
                              verified_mig_ticks == static_cast<int64_t>(requested_mig_ticks),
                              verified_mig_ticks, static_cast<int64_t>(requested_mig_ticks), sm);
                }
            }

            // Fail-closed zero-check guard: NO active gate may ever pass with 0 executed checks,
            // and a requested gate subset with 0 effective active gates MUST reject with ZERO_CHECKS_REJECT!
            acc.enforceActiveChecks(eff_active_gates);
            const bool eff_any_requested_active =
                std::any_of(eff_active_gates.begin(), eff_active_gates.end(), [](bool v) { return v; });
            if (!eff_any_requested_active) {
                acc.checkContract("G1", false, "gate.zero_checks_executed", false,
                                  0, "at least 1 requested gate enabled by policy or plugin capabilities",
                                  Json::object(), "ZERO_CHECKS_REJECT");
            }

            Json gates_json = Json::object();
            for (size_t i = 0; i < 6; ++i) gates_json[kGateIds[i]] = acc.status[i];
            if (acc.check_save_migrate || cap_save_migrate) {
                gates_json["G_SAVE_MIGRATE"] = acc.check_save_migrate ? acc.status[6] : "not_run";
            }

            rc = acc.allPass(eff_active_gates) ? 0 : 1;
            report["status"] = (rc == 0) ? "accept" : "reject";
            report["partial_gate_run"] = partial_gate_run;
            if (rc != 0) {
                const std::string ec = !acc.primary_error_code.empty()
                    ? acc.primary_error_code
                    : primaryFailureErrorCode(acc.failures, "");
                if (!ec.empty()) report["error_code"] = ec;
            }
            report["promotion_authorized"] = (rc == 0 && !partial_gate_run);
            report["game_id"] = game_id;
            report["run_id"] = run_id;
            report["policy_version"] = policy_ver;
            report["policy_sha256"] = policy_cf.sha256;
            report["bundle_sha256"] = bundle_cf.sha256;
            report["config_xxh3_64"] = w_replay.at("config_xxh3_64");
            report["data_pack_xxh3_64"] = w_replay.at("data_pack_xxh3_64");
            if (caps.explicit_declared) {
                report["capabilities"] = policy.at("capabilities");
            }
            report["gates"] = gates_json;
            report["checks_run"] = acc.checksRunJson(acc.check_save_migrate || cap_save_migrate);
            report["failures"] = acc.failures;
            report["counterexamples"] = acc.counterexamples;
            if (!acc.warnings.asArray().empty()) {
                report["warnings"] = acc.warnings;
            }

            Json indep = Json::object();
            indep["sandbox_isolated"] = true;
            indep["worker_elapsed_ms"] = wres.elapsed_ms;
            indep["replay_state_chain_sha256"] = w_replay.at("state_chain_sha256");
            indep["replay_l3_event_mask"] = w_replay.at("l3_event_mask");
            indep["replay_violations"] = w_replay.at("violations");
            indep["has_check_invariants_hook"] = w_spec.has("has_check_invariants_hook")
                ? w_spec.at("has_check_invariants_hook") : Json(false);
            indep["declares_custom_invariants"] = w_spec.has("declares_custom_invariants")
                ? w_spec.at("declares_custom_invariants") : Json(false);
            indep["invariant_checks_executed"] = w_replay.has("invariant_checks_executed")
                ? w_replay.at("invariant_checks_executed") : Json(static_cast<int64_t>(0));
            indep["fuzz_invariant_checks_executed"] = w_fuzz.has("invariant_checks_executed")
                ? w_fuzz.at("invariant_checks_executed") : Json(static_cast<int64_t>(0));
            report["has_check_invariants_hook"] = indep["has_check_invariants_hook"];
            report["invariant_checks_executed"] = indep["invariant_checks_executed"];
            indep["config_xxh3_64"] = w_replay.at("config_xxh3_64");
            indep["data_pack_xxh3_64"] = w_replay.at("data_pack_xxh3_64");
            indep["fuzz_ticks_verified"] = w_fuzz.at("ticks_executed");
            indep["fuzz_found_violation"] = w_fuzz.at("found_violation");
            if (run_g2 || run_g4) {
                indep["frame_format"] = f_actual_vs_ref.format;
                indep["frame_color_space"] = f_actual_vs_ref.color_space;
                indep["frame_unique_colors"] = static_cast<int64_t>(f_actual_vs_ref.unique_colors);
                indep["frame_plane_residual_rms"] = f_actual_vs_ref.plane_residual_rms;
                indep["frame_is_flat_or_gradient"] = f_actual_vs_ref.is_flat_or_gradient;
                indep["fixed_rgb_mae8"] = f_actual_vs_ref.rgb_mae8;
                indep["repeat_bit_exact"] = f_actual_vs_rep.bit_exact;
                indep["mesh_format"] = mesh.format;
                indep["mesh_triangle_count"] = static_cast<int64_t>(mesh.triangle_count);
                indep["mesh_non_manifold_edges"] = static_cast<int64_t>(mesh.non_manifold_edges);
                indep["mesh_open_boundary_edges"] = static_cast<int64_t>(mesh.open_boundary_edges);
                indep["mesh_inverted_triangles"] = static_cast<int64_t>(mesh.inverted_triangles);
                indep["mesh_signed_volume"] = mesh.signed_volume;
                indep["mesh_skin_joint_count"] = static_cast<int64_t>(mesh.skin_joint_count);
            }
            if (run_g5_audio) {
                indep["audio_provenance_format_match"] = aud.provenance_format_match;
                indep["audio_signal_correlation_ok"] = aud.signal_correlation_ok;
                indep["audio_max_signal_diff"] = std::isfinite(aud.max_signal_diff) ? aud.max_signal_diff : 1e9;
                indep["audio_lufs_i"] = aud.lufs_i;
                indep["audio_dbtp"] = aud.dbtp;
                indep["audio_pre_write_clips"] = static_cast<int64_t>(aud.pre_write_clips);
                indep["audio_post_write_near_fullscale"] = static_cast<int64_t>(aud.post_write_near_fullscale);
            }
            indep["tape_ticks"] = static_cast<int64_t>(tape_v3.header.tick_count);
            if (acc.check_save_migrate) indep["G_SAVE_MIGRATE"] = indep_save_migrate;
            report["independent_probes"] = indep;

            if (out_verdict) {
                std::memset(out_verdict, 0, sizeof(AeGateVerdict));
                out_verdict->abi_version = AE_ABI_VERSION_3;
                out_verdict->exit_code = static_cast<uint32_t>(rc);
                for (size_t i = 0; i < 6; ++i) {
                    out_verdict->gate_status[i] = GateAccumulator::isPassingStatus(acc.status[i])
                        ? AE_GATE_PASS : AE_GATE_REJECT;
                }
                out_verdict->promotion_authorized = (rc == 0 && !partial_gate_run) ? 1u : 0u;
                out_verdict->failure_count = static_cast<uint32_t>(acc.failures.asArray().size());
                out_verdict->layout_hash = ae_abi_v3_compute_layout_hash();
                Sha256::fromHex(policy_cf.sha256, out_verdict->policy_sha256);
            }
            } // end V3 tape config/data_pack pre-check
            } // end any_requested_active
        }
        } // end req_gate_failures pre-check
    } catch (const std::exception& exc) {
        rc = 2;
        report["status"] = "error";
        Json err = extra_error_fields;
        err["reason"] = Json::sanitizeUtf8(exc.what());
        report["error"] = err;
        Json gates_json = Json::object();
        for (const auto& g : kGateIds) gates_json[g] = "not_run";
        report["gates"] = gates_json;

        if (out_verdict) {
            std::memset(out_verdict, 0, sizeof(AeGateVerdict));
            out_verdict->abi_version = AE_ABI_VERSION_3;
            out_verdict->exit_code = 2u;
            for (size_t i = 0; i < 6; ++i) out_verdict->gate_status[i] = AE_GATE_ERROR;
            out_verdict->layout_hash = ae_abi_v3_compute_layout_hash();
        }
    }

    auto t1 = Clock::now();
    double elapsed_s = std::chrono::duration<double>(t1 - t0).count();
    const bool eligible_for_promotion = (rc == 0 && !partial_gate_run);
    report["exit"] = rc;
    report["partial_gate_run"] = partial_gate_run;
    report["promotion_authorized"] = eligible_for_promotion;
    report["verification_seconds"] = elapsed_s;
    report["visual_quality"] = "not_measured";

    std::string report_str = report.dump(2) + "\n";
    std::string report_sha = Sha256::hex(report_str);
    bool report_written = false;
    bool receipt_written = false;

    auto writeTextFileAtomic = [](const fs::path& dst, const std::string& content) -> bool {
        fs::path tmp = dst;
        tmp += ".tmp";
        {
            std::ofstream f(tmp, std::ios::binary | std::ios::trunc);
            if (!f) return false;
            f.write(content.data(), static_cast<std::streamsize>(content.size()));
            f.flush();
            const bool write_ok = static_cast<bool>(f);
            f.close();
            if (!write_ok || f.fail()) {
                std::error_code rm_ec;
                fs::remove(tmp, rm_ec);
                return false;
            }
        }
        std::error_code ren_ec;
        fs::rename(tmp, dst, ren_ec);
        if (ren_ec) {
            std::error_code rm_ec;
            fs::remove(tmp, rm_ec);
            return false;
        }
        return fs::is_regular_file(dst);
    };

    if (out_dir_created) {
        try {
            const fs::path rep_file = out_path / "report.json";
            const fs::path final_rcpt = out_path / "receipt.sha256";
            if (eligible_for_promotion) {
                // A163: Stage both report and receipt atomically; if receipt fails, never leave
                // promotion_authorized=true on disk — overwrite report.json with rollback error state.
                const fs::path tmp_rep = out_path / "report.json.tmp";
                const fs::path tmp_rcpt = out_path / "receipt.tmp";
                auto writePlain = [](const fs::path& p, const std::string& s) -> bool {
                    std::ofstream f(p, std::ios::binary | std::ios::trunc);
                    if (!f) return false;
                    f.write(s.data(), static_cast<std::streamsize>(s.size()));
                    f.flush();
                    const bool ok = static_cast<bool>(f);
                    f.close();
                    return ok && !f.fail();
                };
                if (writePlain(tmp_rep, report_str) &&
                    writePlain(tmp_rcpt, report_sha + "  report.json\n")) {
                    std::error_code ec_rcpt, ec_rep;
                    fs::rename(tmp_rcpt, final_rcpt, ec_rcpt);
                    if (!ec_rcpt) {
                        fs::rename(tmp_rep, rep_file, ec_rep);
                        if (!ec_rep && fs::is_regular_file(rep_file) && fs::is_regular_file(final_rcpt)) {
                            report_written = true;
                            receipt_written = true;
                        } else {
                            std::error_code rm_ec;
                            fs::remove(final_rcpt, rm_ec);
                            fs::remove(tmp_rep, rm_ec);
                        }
                    } else {
                        std::error_code rm_ec;
                        fs::remove(tmp_rcpt, rm_ec);
                        fs::remove(tmp_rep, rm_ec);
                    }
                } else {
                    std::error_code rm_ec;
                    fs::remove(tmp_rcpt, rm_ec);
                    fs::remove(tmp_rep, rm_ec);
                }
            } else {
                report_written = writeTextFileAtomic(rep_file, report_str);
            }
        } catch (...) {
            report_written = false;
            receipt_written = false;
        }
    }

    // Invariant (P0-02 / A163): full-gate promotion_authorized=true is strictly impossible without receipt_written=true;
    // any report write failure on partial/reject runs also fails closed with rc=2, and rollback state is persisted to disk.
    if ((eligible_for_promotion && (!receipt_written || !report_written)) ||
        (out_dir_created && !report_written)) {
        rc = 2;
        report["exit"] = 2;
        report["status"] = "error";
        report["promotion_authorized"] = false;
        Json err = Json::object();
        err["reason"] = eligible_for_promotion
            ? "Promotion receipt or report could not be atomically written"
            : "Verification report could not be atomically written";
        report["error"] = err;
        report_str = report.dump(2) + "\n";
        report_sha = Sha256::hex(report_str);
        if (out_dir_created) {
            std::error_code rm_ec;
            fs::remove(out_path / "receipt.sha256", rm_ec);
            (void)writeTextFileAtomic(out_path / "report.json", report_str);
        }
    }

    const bool promo_ok = (eligible_for_promotion && receipt_written);
    report["promotion_authorized"] = promo_ok;

    if (out_verdict) {
        out_verdict->exit_code = static_cast<uint32_t>(rc);
        out_verdict->promotion_authorized = promo_ok ? 1u : 0u;
        out_verdict->elapsed_seconds = elapsed_s;
        out_verdict->receipt_valid = receipt_written ? 1u : 0u;
        Sha256::fromHex(report_sha, out_verdict->report_sha256);
    }

    out_stdout_summary = Json::object();
    out_stdout_summary["protocol"] = "ae-gate/v1";
    out_stdout_summary["status"] = report["status"];
    out_stdout_summary["exit"] = rc;
    out_stdout_summary["partial_gate_run"] = partial_gate_run;
    out_stdout_summary["promotion_authorized"] = promo_ok;
    out_stdout_summary["visual_quality"] = "not_measured";
    out_stdout_summary["gates"] = report["gates"];
    if (report.has("checks_run")) out_stdout_summary["checks_run"] = report["checks_run"];
    if (report.has("error_code")) out_stdout_summary["error_code"] = report["error_code"];
    out_stdout_summary["report_sha256"] = report_sha;
    out_stdout_summary["receipt_written"] = receipt_written;
    if (report.has("config_xxh3_64")) out_stdout_summary["config_xxh3_64"] = report["config_xxh3_64"];
    if (report.has("data_pack_xxh3_64")) out_stdout_summary["data_pack_xxh3_64"] = report["data_pack_xxh3_64"];
    if (report.has("warnings") && !report["warnings"].asArray().empty()) {
        out_stdout_summary["warnings"] = report["warnings"];
    }
    if (report.has("counterexamples") && !report["counterexamples"].asObject().empty()) {
        out_stdout_summary["counterexamples"] = report["counterexamples"];
    }
    if (report.has("error")) {
        out_stdout_summary["error"] = report["error"];
    }
    return rc;
}

} // namespace ae
