// engine/modules/session/src/input_fate.cpp — Deterministic Why-Ignored tracer & JSON line formatter.

#include "ae/session/input_fate.hpp"
#include "ae/core/types.hpp"

#include <algorithm>
#include <cstdio>
#include <cstring>

namespace ae::session {

const char* inputFateStageName(InputFateStage stage) noexcept {
    switch (stage) {
        case InputFateStage::PLATFORM_FOCUS: return "PLATFORM_FOCUS";
        case InputFateStage::IME_GUARD:      return "IME_GUARD";
        case InputFateStage::ACTION_MAP:     return "ACTION_MAP";
        case InputFateStage::UI_DISPATCH:    return "UI_DISPATCH";
        case InputFateStage::SESSION_QUEUE:  return "SESSION_QUEUE";
        case InputFateStage::PLUGIN_STEP:    return "PLUGIN_STEP";
        case InputFateStage::STATE_DIFF:     return "STATE_DIFF";
    }
    return "PLATFORM_FOCUS";
}

const char* inputFateReasonName(InputFateReason fate) noexcept {
    switch (fate) {
        case InputFateReason::APPLIED_STATE_CHANGED:   return "APPLIED_STATE_CHANGED";
        case InputFateReason::WINDOW_UNFOCUSED:        return "WINDOW_UNFOCUSED";
        case InputFateReason::IME_COMPOSING_GUARD:     return "IME_COMPOSING_GUARD";
        case InputFateReason::UNBOUND_INPUT:           return "UNBOUND_INPUT";
        case InputFateReason::CONSUMED_BY_UI:          return "CONSUMED_BY_UI";
        case InputFateReason::QUEUED_WHILE_PAUSED:     return "QUEUED_WHILE_PAUSED";
        case InputFateReason::PLUGIN_REJECTED_COMMAND: return "PLUGIN_REJECTED_COMMAND";
        case InputFateReason::ACCEPTED_NO_STATE_DIFF:  return "ACCEPTED_NO_STATE_DIFF";
    }
    return "UNBOUND_INPUT";
}

namespace {

template <size_t N>
void copyStrField(char (&dst)[N], std::string_view src) noexcept {
    std::memset(dst, 0, N);
    if (src.empty() || N <= 1u) return;
    const size_t n = std::min(src.size(), N - 1u);
    std::memcpy(dst, src.data(), n);
    dst[n] = '\0';
}

template <size_t N>
void copyCStrField(char (&dst)[N], const char* src, size_t maxSrcLen) noexcept {
    std::memset(dst, 0, N);
    if (!src || N <= 1u) return;
    size_t len = 0u;
    while (len < maxSrcLen && src[len] != '\0') ++len;
    const size_t n = std::min(len, N - 1u);
    std::memcpy(dst, src, n);
    dst[n] = '\0';
}

bool matchesQuery(const InputFateEntry& e, const WhyIgnoredQuery& q) noexcept {
    if (q.has_tick && e.tick != q.tick) return false;
    if (q.has_command_id && e.command_id != q.command_id) return false;
    if (q.has_action_id && e.action_id != q.action_id) return false;
    if (!q.input_name.empty()) {
        if (std::string_view(e.input_name) != q.input_name) return false;
    }
    return true;
}

std::string jsonEscape(std::string_view s) {
    std::string out;
    out.reserve(s.size() + 2u);
    out.push_back('"');
    for (unsigned char c : s) {
        switch (c) {
            case '"':  out += "\\\""; break;
            case '\\': out += "\\\\"; break;
            case '\b': out += "\\b";  break;
            case '\f': out += "\\f";  break;
            case '\n': out += "\\n";  break;
            case '\r': out += "\\r";  break;
            case '\t': out += "\\t";  break;
            default:
                if (c < 0x20u) {
                    char u[8];
                    std::snprintf(u, sizeof(u), "\\u%04x", static_cast<unsigned>(c));
                    out += u;
                } else {
                    out.push_back(static_cast<char>(c));
                }
                break;
        }
    }
    out.push_back('"');
    return out;
}

std::string fmtF4(float v) {
    char buf[48];
    const float c = ae::core::is_finite_f32(v) ? ae::core::canonical_zero(v) : 0.0f;
    const double d = (c > -0.00005f && c < 0.00005f) ? 0.0 : static_cast<double>(c);
    std::snprintf(buf, sizeof(buf), "%.4f", d == 0.0 ? 0.0 : d);
    if (buf[0] == '-' && buf[1] == '0' && buf[2] == '.' &&
        buf[3] == '0' && buf[4] == '0' && buf[5] == '0' && buf[6] == '0' && buf[7] == '\0') {
        return "0.0000";
    }
    return std::string(buf);
}

std::string fmtHex64(uint64_t v) {
    char buf[24];
    std::snprintf(buf, sizeof(buf), "0x%016llx", static_cast<unsigned long long>(v));
    return std::string(buf);
}

} // namespace

void InputFateRing::recordWindowUnfocused(uint64_t tick, std::string_view inputName,
                                          float pointerX, float pointerY) noexcept {
    InputFateEntry e{};
    e.tick           = tick;
    e.pointer_x      = pointerX;
    e.pointer_y      = pointerY;
    e.stage          = InputFateStage::PLATFORM_FOCUS;
    e.fate           = InputFateReason::WINDOW_UNFOCUSED;
    e.window_focused = 0u;
    copyStrField(e.input_name, inputName);
    record(e);
}

void InputFateRing::recordImeComposingGuard(uint64_t tick, std::string_view inputName,
                                            uint32_t matchedActionId) noexcept {
    InputFateEntry e{};
    e.tick       = tick;
    e.action_id  = matchedActionId;
    e.stage      = InputFateStage::IME_GUARD;
    e.fate       = InputFateReason::IME_COMPOSING_GUARD;
    e.ime_active = 1u;
    copyStrField(e.input_name, inputName);
    record(e);
}

void InputFateRing::recordUnboundInput(uint64_t tick, std::string_view inputName,
                                       float pointerX, float pointerY) noexcept {
    InputFateEntry e{};
    e.tick      = tick;
    e.pointer_x = pointerX;
    e.pointer_y = pointerY;
    e.stage     = InputFateStage::ACTION_MAP;
    e.fate      = InputFateReason::UNBOUND_INPUT;
    copyStrField(e.input_name, inputName);
    record(e);
}

void InputFateRing::recordConsumedByUi(uint64_t tick, std::string_view inputName,
                                       uint32_t uiWidgetId,
                                       float pointerX, float pointerY) noexcept {
    InputFateEntry e{};
    e.tick         = tick;
    e.ui_widget_id = uiWidgetId;
    e.pointer_x    = pointerX;
    e.pointer_y    = pointerY;
    e.stage        = InputFateStage::UI_DISPATCH;
    e.fate         = InputFateReason::CONSUMED_BY_UI;
    copyStrField(e.input_name, inputName);
    record(e);
}

void InputFateRing::recordQueuedWhilePaused(uint64_t tick, const AeInputEventV3& ev,
                                            uint64_t stateHash,
                                            std::string_view inputName) noexcept {
    InputFateEntry e{};
    e.tick            = tick;
    e.command_id      = ev.command_id;
    e.action_id       = ev.action;
    e.source_id       = ev.source;
    e.speed_num       = 0u;
    e.speed_den       = 1u;
    e.paused_flag     = 1u;
    e.prev_state_hash = stateHash;
    e.curr_state_hash = stateHash;
    e.stage           = InputFateStage::SESSION_QUEUE;
    e.fate            = InputFateReason::QUEUED_WHILE_PAUSED;
    copyStrField(e.input_name, inputName);
    record(e);
}

void InputFateRing::recordPluginCommandOutcome(uint64_t tick, const AeInputEventV3& ev,
                                               const AeCommandResultV3& res,
                                               uint64_t prevStateHash, uint64_t currStateHash,
                                               uint32_t speedNum, uint32_t speedDen,
                                               bool stateChanged,
                                               uint32_t stateDiffBytes,
                                               bool counterfactualUsed,
                                               uint64_t counterfactualHash,
                                               std::string_view inputName) noexcept {
    InputFateEntry e{};
    e.tick                = tick;
    e.command_id          = (res.command_id != 0u) ? res.command_id : ev.command_id;
    e.action_id           = ev.action;
    e.source_id           = ev.source;
    e.speed_num           = speedNum;
    e.speed_den           = speedDen ? speedDen : 1u;
    e.paused_flag         = (speedNum == 0u) ? 1u : 0u;
    e.prev_state_hash     = prevStateHash;
    e.curr_state_hash     = currStateHash;
    e.counterfactual_hash = counterfactualHash;
    e.counterfactual_used = counterfactualUsed ? 1u : 0u;
    e.command_status      = static_cast<uint8_t>(res.status);
    e.reject_code         = res.reject_code;
    e.state_diff_bytes    = stateDiffBytes;
    copyStrField(e.input_name, inputName);
    copyCStrField(e.diag_field, res.diag_field, sizeof(res.diag_field));
    copyCStrField(e.diag_msg, res.diag_msg, sizeof(res.diag_msg));

    if (res.status != AE_CMD_ACCEPTED) {
        e.stage            = InputFateStage::PLUGIN_STEP;
        e.fate             = InputFateReason::PLUGIN_REJECTED_COMMAND;
        e.state_diff_bytes = 0u;
        e.state_diff_known = 1u;
    } else if (!stateChanged || prevStateHash == currStateHash) {
        e.stage            = InputFateStage::STATE_DIFF;
        e.fate             = InputFateReason::ACCEPTED_NO_STATE_DIFF;
        e.state_diff_bytes = 0u;
        e.state_diff_known = 1u;
    } else {
        e.stage            = InputFateStage::STATE_DIFF;
        e.fate             = InputFateReason::APPLIED_STATE_CHANGED;
        e.state_diff_known = (stateDiffBytes != kStateDiffBytesUnknown) ? 1u : 0u;
    }
    record(e);
}

WhyIgnoredReport InputFateRing::queryWhyIgnored(const WhyIgnoredQuery& q) const noexcept {
    WhyIgnoredReport rep{};
    rep.query_tick    = q.has_tick ? q.tick : 0u;
    rep.query_command = q.has_command_id ? q.command_id : 0u;
    rep.matched       = false;
    rep.ignored       = false;
    rep.stage         = InputFateStage::ACTION_MAP;
    rep.fate          = InputFateReason::UNBOUND_INPUT;

    const InputFateEntry* bestIgnored = nullptr;
    const InputFateEntry* bestApplied = nullptr;
    uint32_t matchedCount = 0u;

    for (size_t i = 0u; i < count_; ++i) {
        const InputFateEntry& e = entryAt(i);
        if (!matchesQuery(e, q)) continue;
        ++matchedCount;
        if (e.fate != InputFateReason::APPLIED_STATE_CHANGED) {
            bestIgnored = &e;
        } else {
            bestApplied = &e;
        }
    }

    rep.matched_count = matchedCount;
    if (bestIgnored != nullptr) {
        rep.matched = true;
        rep.ignored = true;
        rep.stage   = bestIgnored->stage;
        rep.fate    = bestIgnored->fate;
        rep.entry   = *bestIgnored;
        return rep;
    }
    if (bestApplied != nullptr) {
        rep.matched = true;
        rep.ignored = false;
        rep.stage   = bestApplied->stage;
        rep.fate    = InputFateReason::APPLIED_STATE_CHANGED;
        rep.entry   = *bestApplied;
        return rep;
    }

    rep.entry.tick       = rep.query_tick;
    rep.entry.command_id = rep.query_command;
    copyStrField(rep.entry.input_name, q.input_name);
    return rep;
}

std::string formatWhyIgnoredJsonLine(const WhyIgnoredReport& r) {
    const InputFateEntry& e = r.entry;
    char head[512];
    std::snprintf(
        head, sizeof(head),
        "{\"schema\":\"reify.why_ignored/1\",\"domain\":\"input\",\"ignored\":%s,\"matched\":%s,"
        "\"stage\":\"%s\",\"fate\":\"%s\",\"tick\":%llu,\"command_id\":%u,\"action_id\":%u,"
        "\"source_id\":%u,\"window_focused\":%s,\"ime_active\":%s,\"paused\":%s,"
        "\"speed_num\":%u,\"speed_den\":%u,\"command_status\":%u,\"reject_code\":%u,",
        r.ignored ? "true" : "false",
        r.matched ? "true" : "false",
        inputFateStageName(r.stage),
        inputFateReasonName(r.fate),
        static_cast<unsigned long long>(e.tick),
        static_cast<unsigned>(e.command_id),
        static_cast<unsigned>(e.action_id),
        static_cast<unsigned>(e.source_id),
        e.window_focused ? "true" : "false",
        e.ime_active ? "true" : "false",
        e.paused_flag ? "true" : "false",
        static_cast<unsigned>(e.speed_num),
        static_cast<unsigned>(e.speed_den),
        static_cast<unsigned>(e.command_status),
        static_cast<unsigned>(e.reject_code));

    std::string out(head);
    if (e.state_diff_known && e.state_diff_bytes != kStateDiffBytesUnknown) {
        out += "\"state_diff_bytes\":";
        out += std::to_string(e.state_diff_bytes);
    } else {
        out += "\"state_diff_bytes\":null";
    }
    out += ",\"state_diff_scope\":\"";
    out += e.counterfactual_used ? "per_input_measured"
         : (e.state_diff_known ? "tick_hash_zero" : "tick_hash_only");
    out += "\",\"counterfactual_checked\":";
    out += e.counterfactual_used ? "true" : "false";
    out += ",\"matched_entries\":";
    out += std::to_string(r.matched_count);
    out += ",";
    if (e.ui_widget_id != 0xFFFFFFFFu) {
        out += "\"ui_widget_id\":";
        out += std::to_string(e.ui_widget_id);
    } else {
        out += "\"ui_widget_id\":null";
    }
    out += ",\"input_name\":";           out += jsonEscape(e.input_name);
    out += ",\"diag_field\":";           out += jsonEscape(e.diag_field);
    out += ",\"diag_msg\":";             out += jsonEscape(e.diag_msg);
    out += ",\"prev_state_hash\":\"";    out += fmtHex64(e.prev_state_hash); out += "\"";
    out += ",\"curr_state_hash\":\"";    out += fmtHex64(e.curr_state_hash); out += "\"";
    out += ",\"counterfactual_hash\":\""; out += fmtHex64(e.counterfactual_hash); out += "\"";
    out += ",\"pointer_x\":";            out += fmtF4(e.pointer_x);
    out += ",\"pointer_y\":";            out += fmtF4(e.pointer_y);
    out += "}";
    return out;
}

} // namespace ae::session
