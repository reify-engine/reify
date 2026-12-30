// engine/modules/platform/src/action_map.cpp — Declarative ae.action_map.v1 JSON & AeInputEventV3 normalization.
// Zero libm calls: uses ae::core::det_sqrt for scaled-radial deadzone and diagonal normalization.

#include "ae/platform/action_map.hpp"

#include "ae/core/det_math.hpp"

#include <algorithm>
#include <array>
#include <bit>
#include <cstdio>
#include <cstring>
#include <limits>
#include <locale>
#include <map>
#include <set>
#include <sstream>
#include <string>
#include <tuple>
#include <variant>
#include <vector>

namespace ae::platform {

namespace {

[[nodiscard]] bool isFiniteF32(float v) noexcept {
    const uint32_t u = std::bit_cast<uint32_t>(v);
    return (u & 0x7F800000u) != 0x7F800000u;
}

[[nodiscard]] bool isFiniteF64(double v) noexcept {
    const uint64_t u = std::bit_cast<uint64_t>(v);
    return (u & 0x7FF0000000000000ULL) != 0x7FF0000000000000ULL;
}

[[nodiscard]] float fabsF32(float v) noexcept {
    const uint32_t u = std::bit_cast<uint32_t>(v) & 0x7FFFFFFFu;
    return std::bit_cast<float>(u);
}

[[nodiscard]] int64_t detRoundScaled(float v, int32_t scale) noexcept {
    if (!isFiniteF32(v)) return 0;
    const double scaled = static_cast<double>(v) * static_cast<double>(scale);
    if (!isFiniteF64(scaled)) return 0;
    if (scaled >= static_cast<double>(std::numeric_limits<int64_t>::max() / 2)) {
        return std::numeric_limits<int64_t>::max() / 2;
    }
    if (scaled <= static_cast<double>(std::numeric_limits<int64_t>::min() / 2)) {
        return std::numeric_limits<int64_t>::min() / 2;
    }
    return (scaled >= 0.0) ? static_cast<int64_t>(scaled + 0.5)
                           : static_cast<int64_t>(scaled - 0.5);
}

[[nodiscard]] std::string canonicalButtonName(std::string_view name) {
    if (name == "LeftShift" || name == "LShift") return "Shift";
    if (name == "RightShift")                    return "RShift";
    if (name == "LeftCtrl"  || name == "LCtrl")  return "Ctrl";
    if (name == "RightCtrl")                     return "RCtrl";
    if (name == "LeftAlt"   || name == "LAlt")   return "Alt";
    if (name == "RightAlt")                      return "RAlt";
    return std::string(name);
}

// Strict known token classifiers matching window.cpp buttonNames() + canonical aliases.
[[nodiscard]] bool resolveKeyboardToken(std::string_view tok, std::string& outCanon) {
    static constexpr const char* kValidKeys[] = {
        "A","B","C","D","E","F","G","H","I","J","K","L","M",
        "N","O","P","Q","R","S","T","U","V","W","X","Y","Z",
        "0","1","2","3","4","5","6","7","8","9",
        "Space","Enter","Escape","Tab","Backspace",
        "Shift","RShift","Ctrl","RCtrl","Alt","RAlt",
        "Up","Down","Left","Right",
        "F1","F2","F3","F4","F5","F6","F7","F8","F9","F10","F11","F12"
    };
    const std::string c = canonicalButtonName(tok);
    for (const char* k : kValidKeys) {
        if (c == k) {
            outCanon = c;
            return true;
        }
    }
    return false;
}

[[nodiscard]] bool resolveMouseButtonToken(std::string_view tok, std::string& outCanon) {
    if (tok == "MouseLeft"    || tok == "Left")    { outCanon = "MouseLeft";    return true; }
    if (tok == "MouseRight"   || tok == "Right")   { outCanon = "MouseRight";   return true; }
    if (tok == "MouseMiddle"  || tok == "Middle")  { outCanon = "MouseMiddle";  return true; }
    if (tok == "MouseBack"    || tok == "Back"    || tok == "X1") { outCanon = "MouseBack";    return true; }
    if (tok == "MouseForward" || tok == "Forward" || tok == "X2") { outCanon = "MouseForward"; return true; }
    return false;
}

[[nodiscard]] bool resolveGamepadButtonToken(std::string_view tok, std::string& outCanon) {
    if (tok == "PadSouth"         || tok == "South")         { outCanon = "PadSouth";         return true; }
    if (tok == "PadEast"          || tok == "East")          { outCanon = "PadEast";          return true; }
    if (tok == "PadWest"          || tok == "West")          { outCanon = "PadWest";          return true; }
    if (tok == "PadNorth"         || tok == "North")         { outCanon = "PadNorth";         return true; }
    if (tok == "PadLeftShoulder"  || tok == "LeftShoulder")  { outCanon = "PadLeftShoulder";  return true; }
    if (tok == "PadRightShoulder" || tok == "RightShoulder") { outCanon = "PadRightShoulder"; return true; }
    if (tok == "PadStart"         || tok == "Start")         { outCanon = "PadStart";         return true; }
    if (tok == "PadBack"          || tok == "Back")          { outCanon = "PadBack";          return true; }
    if (tok == "PadUp"            || tok == "Up")            { outCanon = "PadUp";            return true; }
    if (tok == "PadDown"          || tok == "Down")          { outCanon = "PadDown";          return true; }
    if (tok == "PadLeftSide"      || tok == "Left")          { outCanon = "PadLeftSide";      return true; }
    if (tok == "PadRightSide"     || tok == "Right")         { outCanon = "PadRightSide";     return true; }
    return false;
}

[[nodiscard]] bool resolveAnyButtonToken(std::string_view tok, std::string& outCanon) {
    if (resolveKeyboardToken(tok, outCanon)) return true;
    if (tok.starts_with("Mouse") && resolveMouseButtonToken(tok, outCanon)) return true;
    if (tok.starts_with("Pad") && resolveGamepadButtonToken(tok, outCanon)) return true;
    return false;
}

[[nodiscard]] bool resolveGamepadStickToken(std::string_view tok, std::string& outCanon, bool& outIsTrigger) {
    outIsTrigger = false;
    if (tok == "PadLeft"  || tok == "left"  || tok == "Left")  { outCanon = "PadLeft";  return true; }
    if (tok == "PadRight" || tok == "right" || tok == "Right") { outCanon = "PadRight"; return true; }
    if (tok == "PadLeftTrigger" || tok == "left_trigger" || tok == "LeftTrigger") {
        outCanon = "PadLeftTrigger";
        outIsTrigger = true;
        return true;
    }
    if (tok == "PadRightTrigger" || tok == "right_trigger" || tok == "RightTrigger") {
        outCanon = "PadRightTrigger";
        outIsTrigger = true;
        return true;
    }
    return false;
}

[[nodiscard]] bool resolveModifierToken(std::string_view tok, uint16_t& outBit) {
    if (tok == "Shift")                              { outBit = kActionModAnyShift; return true; }
    if (tok == "LShift" || tok == "LeftShift")       { outBit = kActionModLShift;   return true; }
    if (tok == "RShift" || tok == "RightShift")      { outBit = kActionModRShift;   return true; }
    if (tok == "Ctrl")                               { outBit = kActionModAnyCtrl;  return true; }
    if (tok == "LCtrl"  || tok == "LeftCtrl")        { outBit = kActionModLCtrl;    return true; }
    if (tok == "RCtrl"  || tok == "RightCtrl")       { outBit = kActionModRCtrl;    return true; }
    if (tok == "Alt")                                { outBit = kActionModAnyAlt;   return true; }
    if (tok == "LAlt"   || tok == "LeftAlt")         { outBit = kActionModLAlt;     return true; }
    if (tok == "RAlt"   || tok == "RightAlt")        { outBit = kActionModRAlt;     return true; }
    return false;
}

[[nodiscard]] uint8_t modifierBitForButton(std::string_view canonBtn) noexcept {
    if (canonBtn == "Shift")  return static_cast<uint8_t>(kActionModLShift);
    if (canonBtn == "RShift") return static_cast<uint8_t>(kActionModRShift);
    if (canonBtn == "Ctrl")   return static_cast<uint8_t>(kActionModLCtrl);
    if (canonBtn == "RCtrl")  return static_cast<uint8_t>(kActionModRCtrl);
    if (canonBtn == "Alt")    return static_cast<uint8_t>(kActionModLAlt);
    if (canonBtn == "RAlt")   return static_cast<uint8_t>(kActionModRAlt);
    return 0u;
}

[[nodiscard]] uint8_t heldModifierBits(const std::vector<std::string>& heldButtons) noexcept {
    uint8_t mask = 0u;
    for (const auto& b : heldButtons) {
        mask |= modifierBitForButton(b);
    }
    return mask;
}

[[nodiscard]] bool modifiersSatisfied(uint16_t required, uint8_t heldExact) noexcept {
    const uint8_t reqExact = static_cast<uint8_t>(required & 0x3Fu);
    if ((heldExact & reqExact) != reqExact) return false;
    if ((required & kActionModAnyShift) != 0u &&
        (heldExact & (kActionModLShift | kActionModRShift)) == 0u) return false;
    if ((required & kActionModAnyCtrl) != 0u &&
        (heldExact & (kActionModLCtrl | kActionModRCtrl)) == 0u) return false;
    if ((required & kActionModAnyAlt) != 0u &&
        (heldExact & (kActionModLAlt | kActionModRAlt)) == 0u) return false;
    return true;
}

[[nodiscard]] uint32_t modifierSpecificity(uint16_t req) noexcept {
    uint32_t c = 0u;
    for (uint32_t i = 0u; i < 6u; ++i) {
        if ((req & (1u << i)) != 0u) ++c;
    }
    for (uint32_t i = 8u; i < 11u; ++i) {
        if ((req & (1u << i)) != 0u) ++c;
    }
    return c;
}

// Two modifier requirements conflict on the same key if they have the same specificity
// and can both be satisfied simultaneously (e.g. exact duplicate, or Shift vs LShift).
[[nodiscard]] bool modifiersConflict(uint16_t a, uint16_t b) noexcept {
    if (a == b) return true;
    if (modifierSpecificity(a) != modifierSpecificity(b)) return false;
    auto groupKind = [](uint16_t m, uint16_t lBit, uint16_t rBit, uint16_t anyBit) noexcept -> uint8_t {
        if ((m & anyBit) != 0u) return 3u;
        const bool l = (m & lBit) != 0u;
        const bool r = (m & rBit) != 0u;
        if (l && r) return 4u;
        if (l) return 1u;
        if (r) return 2u;
        return 0u;
    };
    auto grpOverlap = [](uint8_t ga, uint8_t gb) noexcept -> bool {
        if (ga == 0u && gb == 0u) return true;
        if (ga == 0u || gb == 0u) return false;
        if (ga == gb) return true;
        if (ga == 3u && (gb == 1u || gb == 2u)) return true;
        if (gb == 3u && (ga == 1u || ga == 2u)) return true;
        return false;
    };
    return grpOverlap(groupKind(a, kActionModLShift, kActionModRShift, kActionModAnyShift),
                      groupKind(b, kActionModLShift, kActionModRShift, kActionModAnyShift)) &&
           grpOverlap(groupKind(a, kActionModLCtrl, kActionModRCtrl, kActionModAnyCtrl),
                      groupKind(b, kActionModLCtrl, kActionModRCtrl, kActionModAnyCtrl)) &&
           grpOverlap(groupKind(a, kActionModLAlt, kActionModRAlt, kActionModAnyAlt),
                      groupKind(b, kActionModLAlt, kActionModRAlt, kActionModAnyAlt));
}

// Zero-libm scaled-radial deadzone using ae::core::det_sqrt.
void applyScaledRadialDeadzone(float x, float y,
                               float dIn, float dOut,
                               float& outX, float& outY) noexcept {
    if (!isFiniteF32(x) || !isFiniteF32(y) ||
        !isFiniteF32(dIn) || !isFiniteF32(dOut) ||
        dIn < 0.0f || dIn >= 1.0f || dOut <= dIn || dOut > 1.0f) {
        outX = 0.0f;
        outY = 0.0f;
        return;
    }
    const float r2 = x * x + y * y;
    const float r  = ae::core::det_sqrt(r2);
    if (!isFiniteF32(r) || r <= dIn || r <= 1e-12f) {
        outX = 0.0f;
        outY = 0.0f;
        return;
    }
    const float span = dOut - dIn;
    float s = (span > 1e-6f) ? ((r - dIn) / span) : 1.0f;
    if (s < 0.0f) s = 0.0f;
    if (s > 1.0f) s = 1.0f;
    const float invR = 1.0f / r;
    outX = (x * invR) * s;
    outY = (y * invR) * s;
}

void applyAxialDeadzone(float v, float dIn, float dOut, float& outV) noexcept {
    if (!isFiniteF32(v) || !isFiniteF32(dIn) || !isFiniteF32(dOut) ||
        dIn < 0.0f || dIn >= 1.0f || dOut <= dIn || dOut > 1.0f) {
        outV = 0.0f;
        return;
    }
    const float av = fabsF32(v);
    if (av <= dIn) {
        outV = 0.0f;
        return;
    }
    const float span = dOut - dIn;
    float s = (span > 1e-6f) ? ((av - dIn) / span) : 1.0f;
    if (s < 0.0f) s = 0.0f;
    if (s > 1.0f) s = 1.0f;
    outV = (v < 0.0f) ? -s : s;
}

// =============================================================================
// Strict Zero-Dependency RFC-8259 JSON Parser
// =============================================================================
struct JsonValue {
    using Object = std::vector<std::pair<std::string, JsonValue>>;
    using Array  = std::vector<JsonValue>;
    std::variant<std::nullptr_t, bool, double, std::string, Array, Object> data{nullptr};

    [[nodiscard]] bool isNull()   const noexcept { return std::holds_alternative<std::nullptr_t>(data); }
    [[nodiscard]] bool isBool()   const noexcept { return std::holds_alternative<bool>(data); }
    [[nodiscard]] bool isNumber() const noexcept { return std::holds_alternative<double>(data); }
    [[nodiscard]] bool isString() const noexcept { return std::holds_alternative<std::string>(data); }
    [[nodiscard]] bool isArray()  const noexcept { return std::holds_alternative<Array>(data); }
    [[nodiscard]] bool isObject() const noexcept { return std::holds_alternative<Object>(data); }

    [[nodiscard]] bool               asBool()   const { return std::get<bool>(data); }
    [[nodiscard]] double             asNumber() const { return std::get<double>(data); }
    [[nodiscard]] const std::string& asString() const { return std::get<std::string>(data); }
    [[nodiscard]] const Array&       asArray()  const { return std::get<Array>(data); }
    [[nodiscard]] const Object&      asObject() const { return std::get<Object>(data); }

    [[nodiscard]] const JsonValue* find(std::string_view key) const noexcept {
        if (!isObject()) return nullptr;
        for (const auto& [k, v] : asObject()) {
            if (k == key) return &v;
        }
        return nullptr;
    }
};

class JsonParser {
public:
    explicit JsonParser(std::string_view src) noexcept : src_(src) {}

    bool parse(JsonValue& out, std::string& err) {
        skipWs();
        if (!parseValue(out, 0, err)) return false;
        skipWs();
        if (pos_ != src_.size()) {
            err = "JSON syntax error: unexpected trailing characters at offset " + std::to_string(pos_);
            return false;
        }
        return true;
    }

private:
    static constexpr int kMaxDepth = 32;
    std::string_view src_;
    size_t           pos_ = 0u;

    void skipWs() noexcept {
        while (pos_ < src_.size()) {
            const char c = src_[pos_];
            if (c == ' ' || c == '\t' || c == '\r' || c == '\n') ++pos_;
            else break;
        }
    }

    bool parseValue(JsonValue& out, int depth, std::string& err) {
        if (depth > kMaxDepth) {
            err = "JSON nesting depth exceeded maximum (32)";
            return false;
        }
        skipWs();
        if (pos_ >= src_.size()) {
            err = "JSON syntax error: unexpected end of input";
            return false;
        }
        const char c = src_[pos_];
        if (c == '{') return parseObject(out, depth + 1, err);
        if (c == '[') return parseArray(out, depth + 1, err);
        if (c == '"') {
            std::string s;
            if (!parseString(s, err)) return false;
            out.data = std::move(s);
            return true;
        }
        if (c == 't') {
            if (src_.substr(pos_, 4) == "true") {
                pos_ += 4u;
                out.data = true;
                return true;
            }
            err = "JSON syntax error: invalid literal at offset " + std::to_string(pos_);
            return false;
        }
        if (c == 'f') {
            if (src_.substr(pos_, 5) == "false") {
                pos_ += 5u;
                out.data = false;
                return true;
            }
            err = "JSON syntax error: invalid literal at offset " + std::to_string(pos_);
            return false;
        }
        if (c == 'n') {
            if (src_.substr(pos_, 4) == "null") {
                pos_ += 4u;
                out.data = nullptr;
                return true;
            }
            err = "JSON syntax error: invalid literal at offset " + std::to_string(pos_);
            return false;
        }
        if (c == '-' || (c >= '0' && c <= '9')) {
            return parseNumber(out, err);
        }
        err = "JSON syntax error: unexpected character at offset " + std::to_string(pos_);
        return false;
    }

    bool parseString(std::string& out, std::string& err) {
        if (pos_ >= src_.size() || src_[pos_] != '"') {
            err = "JSON syntax error: expected '\"' at offset " + std::to_string(pos_);
            return false;
        }
        ++pos_;
        out.clear();
        while (pos_ < src_.size()) {
            const char c = src_[pos_++];
            if (c == '"') return true;
            if (static_cast<unsigned char>(c) < 0x20u) {
                err = "JSON syntax error: unescaped control character in string";
                return false;
            }
            if (c == '\\') {
                if (pos_ >= src_.size()) {
                    err = "JSON syntax error: truncated escape sequence";
                    return false;
                }
                const char e = src_[pos_++];
                switch (e) {
                    case '"':  out.push_back('"');  break;
                    case '\\': out.push_back('\\'); break;
                    case '/':  out.push_back('/');  break;
                    case 'b':  out.push_back('\b'); break;
                    case 'f':  out.push_back('\f'); break;
                    case 'n':  out.push_back('\n'); break;
                    case 'r':  out.push_back('\r'); break;
                    case 't':  out.push_back('\t'); break;
                    case 'u': {
                        if (pos_ + 4u > src_.size()) {
                            err = "JSON syntax error: truncated \\u escape";
                            return false;
                        }
                        uint32_t cp = 0u;
                        for (int i = 0; i < 4; ++i) {
                            const char h = src_[pos_++];
                            cp <<= 4u;
                            if (h >= '0' && h <= '9') cp |= static_cast<uint32_t>(h - '0');
                            else if (h >= 'a' && h <= 'f') cp |= static_cast<uint32_t>(h - 'a' + 10);
                            else if (h >= 'A' && h <= 'F') cp |= static_cast<uint32_t>(h - 'A' + 10);
                            else {
                                err = "JSON syntax error: invalid hex digit in \\u escape";
                                return false;
                            }
                        }
                        if (cp < 0x80u) {
                            out.push_back(static_cast<char>(cp));
                        } else if (cp < 0x800u) {
                            out.push_back(static_cast<char>(0xC0u | (cp >> 6u)));
                            out.push_back(static_cast<char>(0x80u | (cp & 0x3Fu)));
                        } else {
                            out.push_back(static_cast<char>(0xE0u | (cp >> 12u)));
                            out.push_back(static_cast<char>(0x80u | ((cp >> 6u) & 0x3Fu)));
                            out.push_back(static_cast<char>(0x80u | (cp & 0x3Fu)));
                        }
                        break;
                    }
                    default:
                        err = "JSON syntax error: invalid escape sequence";
                        return false;
                }
            } else {
                out.push_back(c);
            }
        }
        err = "JSON syntax error: unterminated string";
        return false;
    }

    bool parseNumber(JsonValue& out, std::string& err) {
        const size_t start = pos_;
        if (src_[pos_] == '-') ++pos_;
        if (pos_ >= src_.size()) {
            err = "JSON syntax error: truncated number";
            return false;
        }
        if (src_[pos_] == '0') {
            ++pos_;
            if (pos_ < src_.size() && src_[pos_] >= '0' && src_[pos_] <= '9') {
                err = "JSON syntax error: leading zero in number";
                return false;
            }
        } else if (src_[pos_] >= '1' && src_[pos_] <= '9') {
            while (pos_ < src_.size() && src_[pos_] >= '0' && src_[pos_] <= '9') ++pos_;
        } else {
            err = "JSON syntax error: invalid number at offset " + std::to_string(start);
            return false;
        }
        if (pos_ < src_.size() && src_[pos_] == '.') {
            ++pos_;
            if (pos_ >= src_.size() || src_[pos_] < '0' || src_[pos_] > '9') {
                err = "JSON syntax error: expected digit after decimal point";
                return false;
            }
            while (pos_ < src_.size() && src_[pos_] >= '0' && src_[pos_] <= '9') ++pos_;
        }
        if (pos_ < src_.size() && (src_[pos_] == 'e' || src_[pos_] == 'E')) {
            ++pos_;
            if (pos_ < src_.size() && (src_[pos_] == '+' || src_[pos_] == '-')) ++pos_;
            if (pos_ >= src_.size() || src_[pos_] < '0' || src_[pos_] > '9') {
                err = "JSON syntax error: expected digit in exponent";
                return false;
            }
            while (pos_ < src_.size() && src_[pos_] >= '0' && src_[pos_] <= '9') ++pos_;
        }
        const std::string tok(src_.substr(start, pos_ - start));
        double val = 0.0;
        std::istringstream iss(tok);
        iss.imbue(std::locale::classic());
        iss >> val;
        if (!iss || !iss.eof() || !isFiniteF64(val)) {
            err = "JSON syntax error: non-finite or out-of-range number '" + tok + "'";
            return false;
        }
        out.data = val;
        return true;
    }

    bool parseArray(JsonValue& out, int depth, std::string& err) {
        ++pos_; // '['
        JsonValue::Array arr;
        skipWs();
        if (pos_ < src_.size() && src_[pos_] == ']') {
            ++pos_;
            out.data = std::move(arr);
            return true;
        }
        while (true) {
            JsonValue elem;
            if (!parseValue(elem, depth, err)) return false;
            arr.push_back(std::move(elem));
            skipWs();
            if (pos_ >= src_.size()) {
                err = "JSON syntax error: unterminated array";
                return false;
            }
            if (src_[pos_] == ']') {
                ++pos_;
                out.data = std::move(arr);
                return true;
            }
            if (src_[pos_] != ',') {
                err = "JSON syntax error: expected ',' or ']' in array at offset " + std::to_string(pos_);
                return false;
            }
            ++pos_;
        }
    }

    bool parseObject(JsonValue& out, int depth, std::string& err) {
        ++pos_; // '{'
        JsonValue::Object obj;
        std::set<std::string> seenKeys;
        skipWs();
        if (pos_ < src_.size() && src_[pos_] == '}') {
            ++pos_;
            out.data = std::move(obj);
            return true;
        }
        while (true) {
            skipWs();
            std::string key;
            if (!parseString(key, err)) return false;
            if (!seenKeys.insert(key).second) {
                err = "JSON validation error: duplicate object key '" + key + "'";
                return false;
            }
            skipWs();
            if (pos_ >= src_.size() || src_[pos_] != ':') {
                err = "JSON syntax error: expected ':' after key '" + key + "'";
                return false;
            }
            ++pos_;
            JsonValue val;
            if (!parseValue(val, depth, err)) return false;
            obj.emplace_back(std::move(key), std::move(val));
            skipWs();
            if (pos_ >= src_.size()) {
                err = "JSON syntax error: unterminated object";
                return false;
            }
            if (src_[pos_] == '}') {
                ++pos_;
                out.data = std::move(obj);
                return true;
            }
            if (src_[pos_] != ',') {
                err = "JSON syntax error: expected ',' or '}' in object at offset " + std::to_string(pos_);
                return false;
            }
            ++pos_;
        }
    }
};

[[nodiscard]] bool readExactInt64(const JsonValue& v, int64_t& out) noexcept {
    if (!v.isNumber()) return false;
    const double d = v.asNumber();
    if (!isFiniteF64(d)) return false;
    if (d < -9007199254740991.0 || d > 9007199254740991.0) return false;
    const int64_t i = static_cast<int64_t>(d);
    if (static_cast<double>(i) != d) return false;
    out = i;
    return true;
}

[[nodiscard]] bool readExactUint32(const JsonValue& v, uint32_t& out) noexcept {
    int64_t i = 0;
    if (!readExactInt64(v, i) || i < 0 || i > static_cast<int64_t>(std::numeric_limits<uint32_t>::max())) {
        return false;
    }
    out = static_cast<uint32_t>(i);
    return true;
}

[[nodiscard]] std::string escapeJsonString(std::string_view s) {
    std::string out;
    out.reserve(s.size() + 2u);
    out.push_back('"');
    for (char c : s) {
        switch (c) {
            case '"':  out += "\\\""; break;
            case '\\': out += "\\\\"; break;
            case '\n': out += "\\n";  break;
            case '\r': out += "\\r";  break;
            case '\t': out += "\\t";  break;
            default:   out.push_back(c); break;
        }
    }
    out.push_back('"');
    return out;
}

[[nodiscard]] std::string formatFloatJson(float v) {
    if (!isFiniteF32(v)) return "0";
    if (v == 0.0f) return "0";
    char buf[64]{};
    const int n = std::snprintf(buf, sizeof(buf), "%.6g", static_cast<double>(v));
    if (n <= 0) return "0";
    return std::string(buf, static_cast<size_t>(n));
}

[[nodiscard]] std::vector<std::string> modifierMaskToTokens(uint16_t mask) {
    std::vector<std::string> out;
    if ((mask & kActionModAnyShift) != 0u) out.emplace_back("Shift");
    if ((mask & kActionModLShift)   != 0u) out.emplace_back("LShift");
    if ((mask & kActionModRShift)   != 0u) out.emplace_back("RShift");
    if ((mask & kActionModAnyCtrl)  != 0u) out.emplace_back("Ctrl");
    if ((mask & kActionModLCtrl)    != 0u) out.emplace_back("LCtrl");
    if ((mask & kActionModRCtrl)    != 0u) out.emplace_back("RCtrl");
    if ((mask & kActionModAnyAlt)   != 0u) out.emplace_back("Alt");
    if ((mask & kActionModLAlt)     != 0u) out.emplace_back("LAlt");
    if ((mask & kActionModRAlt)     != 0u) out.emplace_back("RAlt");
    return out;
}

[[nodiscard]] bool isMouseButtonCanon(std::string_view name) noexcept {
    return name == "MouseLeft" || name == "MouseRight" || name == "MouseMiddle" ||
           name == "MouseBack" || name == "MouseForward";
}

[[nodiscard]] bool isGamepadButtonCanon(std::string_view name) noexcept {
    return name.starts_with("Pad");
}

} // namespace

void AeActionMap::clear() {
    buttons_.clear();
    axes_.clear();
    relativeMouse_.clear();
    defaults_ = AeActionMapDefaults{};
    actionMeta_.clear();
    heldButtons_.clear();
    activeActions_.clear();
    hasTextCommit_ = false;
    textCommitAction_ = 0u;
    textCommitSource_ = 0u;
    hasPointerMotion_ = false;
    pointerMotionAction_ = 0u;
    pointerMotionSource_ = 1u;
    hasWheel_ = false;
    wheelAction_ = 0u;
    wheelSource_ = 1u;
    wheelScale_ = 1000;
}

void AeActionMap::bindButton(AeActionBinding binding) {
    binding.buttonName = canonicalButtonName(binding.buttonName);
    buttons_.push_back(std::move(binding));
}

void AeActionMap::bindAxis(AeAxisBinding binding) {
    axes_.push_back(std::move(binding));
}

void AeActionMap::bindRelativeMouse(AeRelativeMouseBinding binding) {
    relativeMouse_.push_back(std::move(binding));
}

void AeActionMap::bindTextCommit(uint32_t actionId, uint32_t sourceId) {
    hasTextCommit_    = true;
    textCommitAction_ = actionId;
    textCommitSource_ = sourceId;
}

void AeActionMap::clearTextCommit() {
    hasTextCommit_ = false;
}

void AeActionMap::bindPointerMotion(uint32_t actionId, uint32_t sourceId) {
    hasPointerMotion_    = true;
    pointerMotionAction_ = actionId;
    pointerMotionSource_ = sourceId;
}

void AeActionMap::clearPointerMotion() {
    hasPointerMotion_ = false;
}

void AeActionMap::bindWheel(uint32_t actionId, uint32_t sourceId, int32_t scale) {
    hasWheel_    = true;
    wheelAction_ = actionId;
    wheelSource_ = sourceId;
    wheelScale_  = (scale > 0) ? scale : 1000;
}

void AeActionMap::clearWheel() {
    hasWheel_ = false;
}

uint32_t AeActionMap::releaseHeldActions(uint64_t tick,
                                         uint32_t& ioNextCommandId,
                                         std::vector<AeInputEventV3>& outEvents) const {
    if (activeActions_.empty()) {
        heldButtons_.clear();
        return 0u;
    }

    auto pending = activeActions_;
    std::sort(pending.begin(), pending.end(), [](const HeldActionState& a, const HeldActionState& b) {
        if (a.sourceId != b.sourceId) return a.sourceId < b.sourceId;
        if (a.actionId != b.actionId) return a.actionId < b.actionId;
        if (a.axisGroupId != b.axisGroupId) return a.axisGroupId < b.axisGroupId;
        return a.bindingIndex < b.bindingIndex;
    });

    uint32_t emitted = 0u;
    std::set<std::tuple<uint32_t, uint32_t, uint32_t>> emittedKeys;
    for (const auto& act : pending) {
        const auto key = std::make_tuple(act.sourceId, act.actionId, act.axisGroupId);
        if (!emittedKeys.insert(key).second) continue;

        AeInputEventV3 ev{};
        ev.tick           = tick;
        ev.source         = act.sourceId;
        ev.command_id     = ioNextCommandId++;
        ev.action         = act.actionId;
        ev.flags          = act.declarativeAxis ? 2u : 0u;
        for (int i = 0; i < 4; ++i) ev.v[i] = act.releaseValues[i];
        if (act.keyCodeTag != 0 && ev.v[2] == 0) {
            ev.v[2] = act.keyCodeTag;
        }
        ev.payload_offset = 0u;
        ev.payload_len    = 0u;
        outEvents.push_back(ev);
        ++emitted;
    }

    activeActions_.clear();
    heldButtons_.clear();
    return emitted;
}

std::vector<uint32_t> AeActionMap::heldActionIds() const {
    std::vector<uint32_t> ids;
    ids.reserve(activeActions_.size());
    for (const auto& a : activeActions_) {
        ids.push_back(a.actionId);
    }
    std::sort(ids.begin(), ids.end());
    ids.erase(std::unique(ids.begin(), ids.end()), ids.end());
    return ids;
}

bool AeActionMap::loadFromJson(std::string_view jsonText,
                               std::string* outError,
                               uint64_t releaseTick,
                               uint32_t* ioNextCommandId,
                               std::vector<AeInputEventV3>* outReleaseEvents) {
    auto fail = [&](const std::string& msg) -> bool {
        if (outError) *outError = msg;
        return false;
    };

    JsonValue root;
    std::string parseErr;
    JsonParser parser(jsonText);
    if (!parser.parse(root, parseErr)) {
        return fail("ACTION_MAP_INVALID_JSON: " + parseErr);
    }
    if (!root.isObject()) {
        return fail("ACTION_MAP_SCHEMA_ERROR: root JSON value must be an object");
    }

    const JsonValue* schemaVal = root.find("schema");
    if (!schemaVal || !schemaVal->isString()) {
        return fail("ACTION_MAP_SCHEMA_ERROR: missing or non-string 'schema' field");
    }
    if (schemaVal->asString() != "ae.action_map.v1") {
        return fail("ACTION_MAP_UNSUPPORTED_SCHEMA: expected 'ae.action_map.v1', got '" +
                    schemaVal->asString() + "'");
    }

    // Parse optional defaults
    AeActionMapDefaults candDefaults{};
    if (const JsonValue* defVal = root.find("defaults")) {
        if (!defVal->isObject()) {
            return fail("ACTION_MAP_SCHEMA_ERROR: 'defaults' must be an object");
        }
        if (const JsonValue* v = defVal->find("gamepad_radial_deadzone")) {
            if (!v->isNumber()) return fail("ACTION_MAP_INVALID_DEADZONE: gamepad_radial_deadzone must be numeric");
            const double dz = v->asNumber();
            if (!isFiniteF64(dz) || dz < 0.0 || dz >= 1.0) {
                return fail("ACTION_MAP_INVALID_DEADZONE: gamepad_radial_deadzone must be in [0.0, 1.0)");
            }
            candDefaults.gamepadRadialDeadzone = static_cast<float>(dz);
        }
        if (const JsonValue* v = defVal->find("gamepad_outer_threshold")) {
            if (!v->isNumber()) return fail("ACTION_MAP_INVALID_DEADZONE: gamepad_outer_threshold must be numeric");
            const double outer = v->asNumber();
            if (!isFiniteF64(outer) || outer <= 0.0 || outer > 1.0) {
                return fail("ACTION_MAP_INVALID_DEADZONE: gamepad_outer_threshold must be in (0.0, 1.0]");
            }
            candDefaults.gamepadOuterThreshold = static_cast<float>(outer);
        }
        if (candDefaults.gamepadRadialDeadzone >= candDefaults.gamepadOuterThreshold) {
            return fail("ACTION_MAP_INVALID_DEADZONE: gamepad_radial_deadzone must be < gamepad_outer_threshold");
        }
        if (const JsonValue* v = defVal->find("mouse_sensitivity_rad_per_px")) {
            if (!v->isNumber() || !isFiniteF64(v->asNumber())) {
                return fail("ACTION_MAP_SCHEMA_ERROR: mouse_sensitivity_rad_per_px must be a finite number");
            }
            candDefaults.mouseSensitivityX = static_cast<float>(v->asNumber());
            candDefaults.mouseSensitivityY = static_cast<float>(v->asNumber());
        }
        if (const JsonValue* v = defVal->find("mouse_sensitivity_x")) {
            if (!v->isNumber() || !isFiniteF64(v->asNumber())) {
                return fail("ACTION_MAP_SCHEMA_ERROR: mouse_sensitivity_x must be a finite number");
            }
            candDefaults.mouseSensitivityX = static_cast<float>(v->asNumber());
        }
        if (const JsonValue* v = defVal->find("mouse_sensitivity_y")) {
            if (!v->isNumber() || !isFiniteF64(v->asNumber())) {
                return fail("ACTION_MAP_SCHEMA_ERROR: mouse_sensitivity_y must be a finite number");
            }
            candDefaults.mouseSensitivityY = static_cast<float>(v->asNumber());
        }
        if (const JsonValue* v = defVal->find("mouse_invert_y")) {
            if (!v->isBool()) return fail("ACTION_MAP_SCHEMA_ERROR: mouse_invert_y must be boolean");
            candDefaults.mouseInvertY = v->asBool();
        }
        if (const JsonValue* v = defVal->find("unlock_key")) {
            if (!v->isString()) return fail("ACTION_MAP_SCHEMA_ERROR: unlock_key must be a string");
            std::string canonUnlock;
            if (!resolveKeyboardToken(v->asString(), canonUnlock)) {
                return fail("ACTION_MAP_UNKNOWN_TOKEN: unknown unlock_key '" + v->asString() + "'");
            }
            candDefaults.unlockKey = std::move(canonUnlock);
        }
    }

    const JsonValue* actionsVal = root.find("actions");
    if (!actionsVal || !actionsVal->isArray()) {
        return fail("ACTION_MAP_SCHEMA_ERROR: missing or non-array 'actions' field");
    }
    if (actionsVal->asArray().empty()) {
        return fail("ACTION_MAP_SCHEMA_ERROR: 'actions' array must not be empty");
    }

    // Candidate state (atomic commit only after full validation passes)
    std::vector<AeActionBinding>        candButtons;
    std::vector<AeAxisBinding>          candAxes;
    std::vector<AeRelativeMouseBinding> candRelMouse;
    std::vector<ActionMeta>             candMeta;

    std::set<std::string> seenActionNames;
    std::set<uint32_t>    seenActionIds;
    std::vector<std::pair<std::string, uint16_t>> claimedButtonChords;
    std::set<std::string> claimedSticks;
    bool claimedMouseDx = false;
    bool claimedMouseDy = false;
    uint32_t nextAxisGroupId = 1u;

    auto claimButtonChord = [&](const std::string& canonBtn, uint16_t modMask, std::string& errOut) -> bool {
        for (const auto& [existingBtn, existingMod] : claimedButtonChords) {
            if (existingBtn == canonBtn && modifiersConflict(existingMod, modMask)) {
                errOut = "ACTION_MAP_DUPLICATE_BINDING: conflicting duplicate binding on '" + canonBtn + "'";
                return false;
            }
        }
        claimedButtonChords.emplace_back(canonBtn, modMask);
        return true;
    };

    auto parseModifiers = [&](const JsonValue& obj, uint16_t& outMask, std::string& errOut) -> bool {
        outMask = kActionModNone;
        const JsonValue* mVal = obj.find("modifiers");
        if (!mVal) return true;
        if (!mVal->isArray()) {
            errOut = "ACTION_MAP_SCHEMA_ERROR: 'modifiers' must be an array";
            return false;
        }
        for (const auto& item : mVal->asArray()) {
            if (!item.isString()) {
                errOut = "ACTION_MAP_SCHEMA_ERROR: modifier entry must be a string";
                return false;
            }
            uint16_t bit = 0u;
            if (!resolveModifierToken(item.asString(), bit)) {
                errOut = "ACTION_MAP_UNKNOWN_TOKEN: unknown modifier '" + item.asString() + "'";
                return false;
            }
            if ((outMask & bit) != 0u) {
                errOut = "ACTION_MAP_DUPLICATE_BINDING: duplicate modifier '" + item.asString() + "' in chord";
                return false;
            }
            outMask |= bit;
        }
        return true;
    };

    for (size_t ai = 0u; ai < actionsVal->asArray().size(); ++ai) {
        const JsonValue& act = actionsVal->asArray()[ai];
        if (!act.isObject()) {
            return fail("ACTION_MAP_SCHEMA_ERROR: actions[" + std::to_string(ai) + "] must be an object");
        }

        const JsonValue* nameVal = act.find("name");
        if (!nameVal || !nameVal->isString() || nameVal->asString().empty()) {
            return fail("ACTION_MAP_SCHEMA_ERROR: action missing non-empty string 'name'");
        }
        const std::string& actName = nameVal->asString();
        if (!seenActionNames.insert(actName).second) {
            return fail("ACTION_MAP_DUPLICATE_BINDING: duplicate action name '" + actName + "'");
        }

        const JsonValue* idVal = act.find("action_id");
        uint32_t actionId = 0u;
        if (!idVal || !readExactUint32(*idVal, actionId) || actionId == 0u) {
            return fail("ACTION_MAP_SCHEMA_ERROR: action '" + actName + "' must have positive integer 'action_id'");
        }
        if (!seenActionIds.insert(actionId).second) {
            return fail("ACTION_MAP_DUPLICATE_BINDING: duplicate action_id " + std::to_string(actionId));
        }

        uint32_t sourceId = 0u;
        if (const JsonValue* sVal = act.find("source_id")) {
            if (!readExactUint32(*sVal, sourceId)) {
                return fail("ACTION_MAP_SCHEMA_ERROR: action '" + actName + "' has invalid 'source_id'");
            }
        }

        const JsonValue* kindVal = act.find("kind");
        if (!kindVal || !kindVal->isString()) {
            return fail("ACTION_MAP_SCHEMA_ERROR: action '" + actName + "' missing string 'kind'");
        }
        const std::string& kind = kindVal->asString();
        if (kind != "digital" && kind != "digital_edge" && kind != "axis2d" &&
            kind != "delta2d" && kind != "relative_look") {
            return fail("ACTION_MAP_SCHEMA_ERROR: action '" + actName + "' has unknown kind '" + kind + "'");
        }

        int32_t scale = 1000;
        if (const JsonValue* scVal = act.find("scale")) {
            int64_t sc64 = 0;
            if (!readExactInt64(*scVal, sc64) || sc64 <= 0 ||
                sc64 > static_cast<int64_t>(std::numeric_limits<int32_t>::max())) {
                return fail("ACTION_MAP_SCHEMA_ERROR: action '" + actName + "' has invalid positive 'scale'");
            }
            scale = static_cast<int32_t>(sc64);
        }

        bool allowDuringIme = false;
        if (const JsonValue* imeVal = act.find("allow_during_ime")) {
            if (!imeVal->isBool()) {
                return fail("ACTION_MAP_SCHEMA_ERROR: action '" + actName + "' allow_during_ime must be boolean");
            }
            allowDuringIme = imeVal->asBool();
        }

        bool emitOnRelease = (kind != "digital_edge");
        if (const JsonValue* relVal = act.find("emit_on_release")) {
            if (!relVal->isBool()) {
                return fail("ACTION_MAP_SCHEMA_ERROR: action '" + actName + "' emit_on_release must be boolean");
            }
            emitOnRelease = relVal->asBool();
        }

        int64_t pressValues[4]   = {1, 0, 0, 0};
        int64_t releaseValues[4] = {0, 0, 0, 0};
        if (const JsonValue* pv = act.find("press_values")) {
            if (!pv->isArray() || pv->asArray().size() > 4u) {
                return fail("ACTION_MAP_SCHEMA_ERROR: press_values must be an array of at most 4 integers");
            }
            for (size_t i = 0u; i < 4u; ++i) pressValues[i] = 0;
            for (size_t i = 0u; i < pv->asArray().size(); ++i) {
                if (!readExactInt64(pv->asArray()[i], pressValues[i])) {
                    return fail("ACTION_MAP_SCHEMA_ERROR: press_values entry must be an integer");
                }
            }
        }
        if (const JsonValue* rv = act.find("release_values")) {
            if (!rv->isArray() || rv->asArray().size() > 4u) {
                return fail("ACTION_MAP_SCHEMA_ERROR: release_values must be an array of at most 4 integers");
            }
            for (size_t i = 0u; i < 4u; ++i) releaseValues[i] = 0;
            for (size_t i = 0u; i < rv->asArray().size(); ++i) {
                if (!readExactInt64(rv->asArray()[i], releaseValues[i])) {
                    return fail("ACTION_MAP_SCHEMA_ERROR: release_values entry must be an integer");
                }
            }
        }

        const JsonValue* bindingsVal = act.find("bindings");
        if (!bindingsVal || !bindingsVal->isArray() || bindingsVal->asArray().empty()) {
            return fail("ACTION_MAP_SCHEMA_ERROR: action '" + actName + "' must have non-empty 'bindings' array");
        }

        ActionMeta meta{};
        meta.name           = actName;
        meta.kind           = kind;
        meta.actionId       = actionId;
        meta.sourceId       = sourceId;
        meta.scale          = scale;
        meta.allowDuringIme = allowDuringIme;
        meta.emitOnRelease  = emitOnRelease;
        for (int i = 0; i < 4; ++i) {
            meta.pressValues[i]   = pressValues[i];
            meta.releaseValues[i] = releaseValues[i];
        }
        candMeta.push_back(std::move(meta));

        for (size_t bi = 0u; bi < bindingsVal->asArray().size(); ++bi) {
            const JsonValue& bObj = bindingsVal->asArray()[bi];
            if (!bObj.isObject()) {
                return fail("ACTION_MAP_SCHEMA_ERROR: binding entry must be an object");
            }
            const JsonValue* devVal = bObj.find("device");
            if (!devVal || !devVal->isString()) {
                return fail("ACTION_MAP_SCHEMA_ERROR: binding missing string 'device'");
            }
            const std::string& dev = devVal->asString();

            if (dev == "keyboard" || dev == "keyboard_key" || dev == "keyboard_chord") {
                if (kind != "digital" && kind != "digital_edge") {
                    return fail("ACTION_MAP_SCHEMA_ERROR: keyboard key binding requires digital/digital_edge action");
                }
                const JsonValue* keyVal = bObj.find("key");
                if (!keyVal || !keyVal->isString()) {
                    return fail("ACTION_MAP_SCHEMA_ERROR: keyboard binding missing string 'key'");
                }
                std::string canonKey;
                if (!resolveKeyboardToken(keyVal->asString(), canonKey)) {
                    return fail("ACTION_MAP_UNKNOWN_TOKEN: unknown keyboard key '" + keyVal->asString() + "'");
                }
                uint16_t modMask = kActionModNone;
                std::string modErr;
                if (!parseModifiers(bObj, modMask, modErr)) return fail(modErr);
                if (dev == "keyboard_chord" && modMask == kActionModNone) {
                    return fail("ACTION_MAP_SCHEMA_ERROR: keyboard_chord binding must specify non-empty 'modifiers'");
                }
                std::string conflictErr;
                if (!claimButtonChord(canonKey, modMask, conflictErr)) return fail(conflictErr);

                AeActionBinding b{};
                b.buttonName        = canonKey;
                b.actionId          = actionId;
                b.sourceId          = sourceId;
                for (int i = 0; i < 4; ++i) {
                    b.pressValues[i]   = pressValues[i];
                    b.releaseValues[i] = releaseValues[i];
                }
                b.emitOnRelease     = emitOnRelease;
                b.allowDuringIme    = allowDuringIme;
                b.axisGroupId       = 0u;
                b.keyCodeTag        = 0;
                b.requiredModifiers = modMask;
                b.suppressMousePos  = true;
                candButtons.push_back(std::move(b));
            } else if (dev == "keyboard_dpad") {
                if (kind != "axis2d") {
                    return fail("ACTION_MAP_SCHEMA_ERROR: keyboard_dpad binding requires 'axis2d' action kind");
                }
                const char* dirKeys[4] = {"up", "down", "left", "right"};
                const int64_t dirVec[4][2] = {{0, 1}, {0, -1}, {-1, 0}, {1, 0}};
                bool normalizeDiag = true;
                if (const JsonValue* ndVal = bObj.find("normalize_diag")) {
                    if (!ndVal->isBool()) {
                        return fail("ACTION_MAP_SCHEMA_ERROR: normalize_diag must be boolean");
                    }
                    normalizeDiag = ndVal->asBool();
                }
                const uint32_t groupId = nextAxisGroupId++;
                for (int d = 0; d < 4; ++d) {
                    const JsonValue* kv = bObj.find(dirKeys[d]);
                    if (!kv || !kv->isString()) {
                        return fail(std::string("ACTION_MAP_SCHEMA_ERROR: keyboard_dpad missing '") + dirKeys[d] + "'");
                    }
                    std::string canonKey;
                    if (!resolveKeyboardToken(kv->asString(), canonKey)) {
                        return fail("ACTION_MAP_UNKNOWN_TOKEN: unknown keyboard_dpad key '" + kv->asString() + "'");
                    }
                    std::string conflictErr;
                    if (!claimButtonChord(canonKey, kActionModNone, conflictErr)) return fail(conflictErr);

                    AeActionBinding b{};
                    b.buttonName        = canonKey;
                    b.actionId          = actionId;
                    b.sourceId          = sourceId;
                    b.pressValues[0]    = dirVec[d][0];
                    b.pressValues[1]    = dirVec[d][1];
                    b.pressValues[2]    = 0;
                    b.pressValues[3]    = 0;
                    b.releaseValues[0]  = 0;
                    b.releaseValues[1]  = 0;
                    b.releaseValues[2]  = 0;
                    b.releaseValues[3]  = 0;
                    b.emitOnRelease     = true;
                    b.allowDuringIme    = allowDuringIme;
                    b.axisGroupId       = groupId;
                    b.keyCodeTag        = 0;
                    b.requiredModifiers = kActionModNone;
                    b.axisScale         = scale;
                    b.normalizeDiag     = normalizeDiag;
                    b.suppressMousePos  = true;
                    candButtons.push_back(std::move(b));
                }
            } else if (dev == "mouse_button") {
                if (kind != "digital" && kind != "digital_edge") {
                    return fail("ACTION_MAP_SCHEMA_ERROR: mouse_button binding requires digital/digital_edge action");
                }
                const JsonValue* btnVal = bObj.find("button");
                if (!btnVal || !btnVal->isString()) {
                    return fail("ACTION_MAP_SCHEMA_ERROR: mouse_button binding missing string 'button'");
                }
                std::string canonBtn;
                if (!resolveMouseButtonToken(btnVal->asString(), canonBtn)) {
                    return fail("ACTION_MAP_UNKNOWN_TOKEN: unknown mouse button '" + btnVal->asString() + "'");
                }
                uint16_t modMask = kActionModNone;
                std::string modErr;
                if (!parseModifiers(bObj, modMask, modErr)) return fail(modErr);
                std::string conflictErr;
                if (!claimButtonChord(canonBtn, modMask, conflictErr)) return fail(conflictErr);

                AeActionBinding b{};
                b.buttonName        = canonBtn;
                b.actionId          = actionId;
                b.sourceId          = sourceId;
                for (int i = 0; i < 4; ++i) {
                    b.pressValues[i]   = pressValues[i];
                    b.releaseValues[i] = releaseValues[i];
                }
                b.emitOnRelease     = emitOnRelease;
                b.allowDuringIme    = allowDuringIme;
                b.axisGroupId       = 0u;
                b.keyCodeTag        = 0;
                b.requiredModifiers = modMask;
                b.suppressMousePos  = true;
                candButtons.push_back(std::move(b));
            } else if (dev == "mouse_relative") {
                if (kind != "delta2d" && kind != "relative_look") {
                    return fail("ACTION_MAP_SCHEMA_ERROR: mouse_relative binding requires delta2d/relative_look action");
                }
                AeRelativeMouseBinding rb{};
                rb.actionId     = actionId;
                rb.sourceId     = sourceId;
                rb.scale        = scale;
                rb.sensitivityX = candDefaults.mouseSensitivityX;
                rb.sensitivityY = candDefaults.mouseSensitivityY;
                rb.invertY      = candDefaults.mouseInvertY;
                rb.enableX      = true;
                rb.enableY      = true;
                rb.requireLocked = true;

                if (const JsonValue* axesField = bObj.find("axes")) {
                    if (!axesField->isArray() || axesField->asArray().empty()) {
                        return fail("ACTION_MAP_SCHEMA_ERROR: mouse_relative 'axes' must be a non-empty array");
                    }
                    rb.enableX = false;
                    rb.enableY = false;
                    for (const auto& ax : axesField->asArray()) {
                        if (!ax.isString()) {
                            return fail("ACTION_MAP_SCHEMA_ERROR: mouse_relative axis entry must be a string");
                        }
                        if (ax.asString() == "mouse_dx") rb.enableX = true;
                        else if (ax.asString() == "mouse_dy") rb.enableY = true;
                        else {
                            return fail("ACTION_MAP_UNKNOWN_TOKEN: unknown mouse_relative axis '" + ax.asString() + "'");
                        }
                    }
                } else if (const JsonValue* axisField = bObj.find("axis")) {
                    if (!axisField->isString()) {
                        return fail("ACTION_MAP_SCHEMA_ERROR: mouse_relative 'axis' must be a string");
                    }
                    rb.enableX = (axisField->asString() == "mouse_dx");
                    rb.enableY = (axisField->asString() == "mouse_dy");
                    if (!rb.enableX && !rb.enableY) {
                        return fail("ACTION_MAP_UNKNOWN_TOKEN: unknown mouse_relative axis '" + axisField->asString() + "'");
                    }
                }

                if ((rb.enableX && claimedMouseDx) || (rb.enableY && claimedMouseDy)) {
                    return fail("ACTION_MAP_DUPLICATE_BINDING: conflicting duplicate mouse_relative axis binding");
                }
                if (rb.enableX) claimedMouseDx = true;
                if (rb.enableY) claimedMouseDy = true;

                if (const JsonValue* v = bObj.find("sensitivity_x")) {
                    if (!v->isNumber() || !isFiniteF64(v->asNumber())) {
                        return fail("ACTION_MAP_SCHEMA_ERROR: sensitivity_x must be finite");
                    }
                    rb.sensitivityX = static_cast<float>(v->asNumber());
                } else if (const JsonValue* v2 = bObj.find("scale_x")) {
                    if (!v2->isNumber() || !isFiniteF64(v2->asNumber())) {
                        return fail("ACTION_MAP_SCHEMA_ERROR: scale_x must be finite");
                    }
                    rb.sensitivityX = static_cast<float>(v2->asNumber());
                }
                if (const JsonValue* v = bObj.find("sensitivity_y")) {
                    if (!v->isNumber() || !isFiniteF64(v->asNumber())) {
                        return fail("ACTION_MAP_SCHEMA_ERROR: sensitivity_y must be finite");
                    }
                    rb.sensitivityY = static_cast<float>(v->asNumber());
                } else if (const JsonValue* v2 = bObj.find("scale_y")) {
                    if (!v2->isNumber() || !isFiniteF64(v2->asNumber())) {
                        return fail("ACTION_MAP_SCHEMA_ERROR: scale_y must be finite");
                    }
                    rb.sensitivityY = static_cast<float>(v2->asNumber());
                }
                if (const JsonValue* v = bObj.find("invert_y")) {
                    if (!v->isBool()) return fail("ACTION_MAP_SCHEMA_ERROR: invert_y must be boolean");
                    rb.invertY = v->asBool();
                }
                if (const JsonValue* v = bObj.find("require_locked")) {
                    if (!v->isBool()) return fail("ACTION_MAP_SCHEMA_ERROR: require_locked must be boolean");
                    rb.requireLocked = v->asBool();
                }
                if (const JsonValue* v = bObj.find("clamp_abs")) {
                    if (!v->isNumber() || !isFiniteF64(v->asNumber()) || v->asNumber() < 0.0) {
                        return fail("ACTION_MAP_SCHEMA_ERROR: clamp_abs must be a non-negative finite number");
                    }
                    rb.clampAbs = static_cast<float>(v->asNumber());
                }
                candRelMouse.push_back(rb);
            } else if (dev == "gamepad_button") {
                if (kind != "digital" && kind != "digital_edge") {
                    return fail("ACTION_MAP_SCHEMA_ERROR: gamepad_button binding requires digital/digital_edge action");
                }
                const JsonValue* btnVal = bObj.find("button");
                if (!btnVal || !btnVal->isString()) {
                    return fail("ACTION_MAP_SCHEMA_ERROR: gamepad_button binding missing string 'button'");
                }
                std::string canonBtn;
                if (!resolveGamepadButtonToken(btnVal->asString(), canonBtn)) {
                    return fail("ACTION_MAP_UNKNOWN_TOKEN: unknown gamepad button '" + btnVal->asString() + "'");
                }
                std::string conflictErr;
                if (!claimButtonChord(canonBtn, kActionModNone, conflictErr)) return fail(conflictErr);

                AeActionBinding b{};
                b.buttonName        = canonBtn;
                b.actionId          = actionId;
                b.sourceId          = sourceId;
                for (int i = 0; i < 4; ++i) {
                    b.pressValues[i]   = pressValues[i];
                    b.releaseValues[i] = releaseValues[i];
                }
                b.emitOnRelease     = emitOnRelease;
                b.allowDuringIme    = allowDuringIme;
                b.axisGroupId       = 0u;
                b.keyCodeTag        = 0;
                b.requiredModifiers = kActionModNone;
                b.suppressMousePos  = true;
                candButtons.push_back(std::move(b));
            } else if (dev == "gamepad_stick") {
                if (kind != "axis2d" && kind != "delta2d" && kind != "relative_look") {
                    return fail("ACTION_MAP_SCHEMA_ERROR: gamepad_stick requires axis2d/delta2d/relative_look action");
                }
                const JsonValue* stickVal = bObj.find("stick");
                if (!stickVal || !stickVal->isString()) {
                    return fail("ACTION_MAP_SCHEMA_ERROR: gamepad_stick binding missing string 'stick'");
                }
                std::string canonStick;
                bool isTrigger = false;
                if (!resolveGamepadStickToken(stickVal->asString(), canonStick, isTrigger)) {
                    return fail("ACTION_MAP_UNKNOWN_TOKEN: unknown gamepad stick '" + stickVal->asString() + "'");
                }
                if (!claimedSticks.insert(canonStick).second) {
                    return fail("ACTION_MAP_DUPLICATE_BINDING: conflicting duplicate gamepad stick '" + canonStick + "'");
                }

                float dIn  = candDefaults.gamepadRadialDeadzone;
                float dOut = candDefaults.gamepadOuterThreshold;
                if (const JsonValue* v = bObj.find("deadzone_inner")) {
                    if (!v->isNumber() || !isFiniteF64(v->asNumber())) {
                        return fail("ACTION_MAP_INVALID_DEADZONE: deadzone_inner must be numeric");
                    }
                    const double d = v->asNumber();
                    if (d < 0.0 || d >= 1.0) {
                        return fail("ACTION_MAP_INVALID_DEADZONE: deadzone_inner must be in [0.0, 1.0)");
                    }
                    dIn = static_cast<float>(d);
                } else if (const JsonValue* v2 = bObj.find("deadzone")) {
                    if (!v2->isNumber() || !isFiniteF64(v2->asNumber())) {
                        return fail("ACTION_MAP_INVALID_DEADZONE: deadzone must be numeric");
                    }
                    const double d = v2->asNumber();
                    if (d < 0.0 || d >= 1.0) {
                        return fail("ACTION_MAP_INVALID_DEADZONE: deadzone must be in [0.0, 1.0)");
                    }
                    dIn = static_cast<float>(d);
                }
                if (const JsonValue* v = bObj.find("deadzone_outer")) {
                    if (!v->isNumber() || !isFiniteF64(v->asNumber())) {
                        return fail("ACTION_MAP_INVALID_DEADZONE: deadzone_outer must be numeric");
                    }
                    const double d = v->asNumber();
                    if (d <= 0.0 || d > 1.0) {
                        return fail("ACTION_MAP_INVALID_DEADZONE: deadzone_outer must be in (0.0, 1.0]");
                    }
                    dOut = static_cast<float>(d);
                }
                if (dIn >= dOut) {
                    return fail("ACTION_MAP_INVALID_DEADZONE: deadzone_inner must be strictly less than deadzone_outer");
                }

                bool radial = !isTrigger;
                if (const JsonValue* dm = bObj.find("deadzone_mode")) {
                    if (!dm->isString()) return fail("ACTION_MAP_SCHEMA_ERROR: deadzone_mode must be string");
                    if (dm->asString() == "scaled_radial") radial = true;
                    else if (dm->asString() == "axial")    radial = false;
                    else {
                        return fail("ACTION_MAP_SCHEMA_ERROR: unknown deadzone_mode '" + dm->asString() + "'");
                    }
                }

                float sx = 1.0f;
                float sy = 1.0f;
                if (const JsonValue* v = bObj.find("rate_per_tick")) {
                    if (!v->isNumber() || !isFiniteF64(v->asNumber())) {
                        return fail("ACTION_MAP_SCHEMA_ERROR: rate_per_tick must be finite");
                    }
                    sx = static_cast<float>(v->asNumber());
                    sy = static_cast<float>(v->asNumber());
                }
                if (const JsonValue* v = bObj.find("sensitivity_x")) {
                    if (!v->isNumber() || !isFiniteF64(v->asNumber())) {
                        return fail("ACTION_MAP_SCHEMA_ERROR: sensitivity_x must be finite");
                    }
                    sx = static_cast<float>(v->asNumber());
                }
                if (const JsonValue* v = bObj.find("sensitivity_y")) {
                    if (!v->isNumber() || !isFiniteF64(v->asNumber())) {
                        return fail("ACTION_MAP_SCHEMA_ERROR: sensitivity_y must be finite");
                    }
                    sy = static_cast<float>(v->asNumber());
                }

                AeAxisBinding ax{};
                ax.stickName      = canonStick;
                ax.actionId       = actionId;
                ax.sourceId       = sourceId;
                ax.scale          = scale;
                ax.deadzoneInner  = dIn;
                ax.deadzoneOuter  = dOut;
                ax.sensitivityX   = sx;
                ax.sensitivityY   = sy;
                ax.radialDeadzone = radial;
                candAxes.push_back(std::move(ax));
            } else {
                return fail("ACTION_MAP_UNKNOWN_TOKEN: unknown binding device '" + dev + "'");
            }
        }
    }

    // All validation passed! Synthesize releases for currently held actions before mutating.
    if (outReleaseEvents != nullptr && ioNextCommandId != nullptr) {
        (void)releaseHeldActions(releaseTick, *ioNextCommandId, *outReleaseEvents);
    } else {
        activeActions_.clear();
        heldButtons_.clear();
    }

    buttons_       = std::move(candButtons);
    axes_          = std::move(candAxes);
    relativeMouse_ = std::move(candRelMouse);
    defaults_      = std::move(candDefaults);
    actionMeta_    = std::move(candMeta);
    if (outError) outError->clear();
    return true;
}

bool AeActionMap::rebindFromJson(std::string_view jsonText,
                                 uint64_t tick,
                                 uint32_t& ioNextCommandId,
                                 std::vector<AeInputEventV3>& outReleaseEvents,
                                 std::string* outError) {
    return loadFromJson(jsonText, outError, tick, &ioNextCommandId, &outReleaseEvents);
}

bool AeActionMap::rebindButton(uint32_t actionId,
                               std::string_view newButtonName,
                               uint64_t tick,
                               uint32_t& ioNextCommandId,
                               std::vector<AeInputEventV3>& outReleaseEvents,
                               std::string* outError,
                               uint16_t newModifiers) {
    auto fail = [&](const std::string& msg) -> bool {
        if (outError) *outError = msg;
        return false;
    };

    std::string canonNew;
    if (!resolveAnyButtonToken(newButtonName, canonNew)) {
        return fail("ACTION_MAP_UNKNOWN_TOKEN: unknown button token '" + std::string(newButtonName) + "'");
    }
    constexpr uint16_t kValidModMask =
        kActionModLShift | kActionModRShift | kActionModLCtrl | kActionModRCtrl |
        kActionModLAlt | kActionModRAlt | kActionModAnyShift | kActionModAnyCtrl | kActionModAnyAlt;
    if ((newModifiers & static_cast<uint16_t>(~kValidModMask)) != 0u) {
        return fail("ACTION_MAP_UNKNOWN_TOKEN: invalid modifier bitmask in rebindButton");
    }

    size_t matchedIdx = buttons_.size();
    for (size_t i = 0u; i < buttons_.size(); ++i) {
        if (buttons_[i].actionId == actionId && buttons_[i].axisGroupId == 0u) {
            matchedIdx = i;
            break;
        }
    }
    if (matchedIdx == buttons_.size()) {
        return fail("ACTION_MAP_UNKNOWN_ACTION: no digital button binding found for action_id " +
                    std::to_string(actionId));
    }

    // Check for duplicate conflicting bindings against other actions.
    for (size_t i = 0u; i < buttons_.size(); ++i) {
        if (i == matchedIdx) continue;
        if (buttons_[i].buttonName == canonNew &&
            modifiersConflict(buttons_[i].requiredModifiers, newModifiers)) {
            return fail("ACTION_MAP_DUPLICATE_BINDING: '" + canonNew +
                        "' conflicts with existing binding for action_id " +
                        std::to_string(buttons_[i].actionId));
        }
    }

    // Automatically synthesize deterministic releases for all currently held actions so nothing sticks.
    (void)releaseHeldActions(tick, ioNextCommandId, outReleaseEvents);

    buttons_[matchedIdx].buttonName        = std::move(canonNew);
    buttons_[matchedIdx].requiredModifiers = newModifiers;
    if (outError) outError->clear();
    return true;
}

std::string AeActionMap::toJson() const {
    std::ostringstream oss;
    oss << "{\n";
    oss << "  \"schema\": \"ae.action_map.v1\",\n";
    oss << "  \"defaults\": {\n";
    oss << "    \"gamepad_radial_deadzone\": " << formatFloatJson(defaults_.gamepadRadialDeadzone) << ",\n";
    oss << "    \"gamepad_outer_threshold\": " << formatFloatJson(defaults_.gamepadOuterThreshold) << ",\n";
    oss << "    \"mouse_sensitivity_x\": " << formatFloatJson(defaults_.mouseSensitivityX) << ",\n";
    oss << "    \"mouse_sensitivity_y\": " << formatFloatJson(defaults_.mouseSensitivityY) << ",\n";
    oss << "    \"mouse_invert_y\": " << (defaults_.mouseInvertY ? "true" : "false") << ",\n";
    oss << "    \"unlock_key\": " << escapeJsonString(defaults_.unlockKey) << "\n";
    oss << "  },\n";
    oss << "  \"actions\": [\n";

    // Build effective ordered action list (use actionMeta_ when populated, else synthesize from raw bindings).
    std::vector<ActionMeta> metas = actionMeta_;
    if (metas.empty()) {
        std::set<uint32_t> seen;
        for (const auto& b : buttons_) {
            if (!seen.insert(b.actionId).second) continue;
            ActionMeta m{};
            m.name           = "action_" + std::to_string(b.actionId);
            m.kind           = (b.axisGroupId != 0u) ? "axis2d" : (b.emitOnRelease ? "digital" : "digital_edge");
            m.actionId       = b.actionId;
            m.sourceId       = b.sourceId;
            m.scale          = (b.axisGroupId != 0u) ? std::max<int32_t>(1, b.axisScale) : 1000;
            m.allowDuringIme = b.allowDuringIme;
            m.emitOnRelease  = b.emitOnRelease;
            for (int i = 0; i < 4; ++i) {
                m.pressValues[i]   = b.pressValues[i];
                m.releaseValues[i] = b.releaseValues[i];
            }
            metas.push_back(std::move(m));
        }
        for (const auto& a : axes_) {
            if (!seen.insert(a.actionId).second) continue;
            ActionMeta m{};
            m.name     = "action_" + std::to_string(a.actionId);
            m.kind     = "axis2d";
            m.actionId = a.actionId;
            m.sourceId = a.sourceId;
            m.scale    = a.scale;
            metas.push_back(std::move(m));
        }
        for (const auto& r : relativeMouse_) {
            if (!seen.insert(r.actionId).second) continue;
            ActionMeta m{};
            m.name     = "action_" + std::to_string(r.actionId);
            m.kind     = "delta2d";
            m.actionId = r.actionId;
            m.sourceId = r.sourceId;
            m.scale    = r.scale;
            metas.push_back(std::move(m));
        }
    }

    for (size_t mi = 0u; mi < metas.size(); ++mi) {
        const auto& m = metas[mi];
        oss << "    {\n";
        oss << "      \"name\": " << escapeJsonString(m.name) << ",\n";
        oss << "      \"action_id\": " << m.actionId << ",\n";
        oss << "      \"source_id\": " << m.sourceId << ",\n";
        oss << "      \"kind\": " << escapeJsonString(m.kind) << ",\n";
        oss << "      \"scale\": " << m.scale << ",\n";
        oss << "      \"allow_during_ime\": " << (m.allowDuringIme ? "true" : "false") << ",\n";
        oss << "      \"emit_on_release\": " << (m.emitOnRelease ? "true" : "false") << ",\n";
        if (m.kind == "digital" || m.kind == "digital_edge") {
            oss << "      \"press_values\": ["
                << m.pressValues[0] << ", " << m.pressValues[1] << ", "
                << m.pressValues[2] << ", " << m.pressValues[3] << "],\n";
            oss << "      \"release_values\": ["
                << m.releaseValues[0] << ", " << m.releaseValues[1] << ", "
                << m.releaseValues[2] << ", " << m.releaseValues[3] << "],\n";
        }
        oss << "      \"bindings\": [\n";

        std::vector<std::string> bStrings;

        // Collect keyboard_dpad groups belonging to this action
        std::set<uint32_t> emittedGroups;
        for (const auto& b : buttons_) {
            if (b.actionId != m.actionId) continue;
            if (b.axisGroupId != 0u) {
                if (!emittedGroups.insert(b.axisGroupId).second) continue;
                std::string kUp, kDown, kLeft, kRight;
                bool normDiag = b.normalizeDiag;
                for (const auto& o : buttons_) {
                    if (o.actionId != m.actionId || o.axisGroupId != b.axisGroupId) continue;
                    if (o.pressValues[1] > 0)      kUp    = o.buttonName;
                    else if (o.pressValues[1] < 0) kDown  = o.buttonName;
                    else if (o.pressValues[0] < 0) kLeft  = o.buttonName;
                    else if (o.pressValues[0] > 0) kRight = o.buttonName;
                }
                std::ostringstream bs;
                bs << "        { \"device\": \"keyboard_dpad\", \"up\": " << escapeJsonString(kUp)
                   << ", \"down\": " << escapeJsonString(kDown)
                   << ", \"left\": " << escapeJsonString(kLeft)
                   << ", \"right\": " << escapeJsonString(kRight)
                   << ", \"normalize_diag\": " << (normDiag ? "true" : "false") << " }";
                bStrings.push_back(bs.str());
                continue;
            }

            std::ostringstream bs;
            if (isMouseButtonCanon(b.buttonName)) {
                bs << "        { \"device\": \"mouse_button\", \"button\": " << escapeJsonString(b.buttonName);
            } else if (isGamepadButtonCanon(b.buttonName)) {
                bs << "        { \"device\": \"gamepad_button\", \"button\": " << escapeJsonString(b.buttonName);
            } else {
                const char* devName = (b.requiredModifiers != 0u) ? "keyboard_chord" : "keyboard";
                bs << "        { \"device\": \"" << devName << "\", \"key\": " << escapeJsonString(b.buttonName);
            }
            if (b.requiredModifiers != 0u) {
                const auto mods = modifierMaskToTokens(b.requiredModifiers);
                bs << ", \"modifiers\": [";
                for (size_t k = 0u; k < mods.size(); ++k) {
                    if (k > 0u) bs << ", ";
                    bs << escapeJsonString(mods[k]);
                }
                bs << "]";
            }
            bs << " }";
            bStrings.push_back(bs.str());
        }

        for (const auto& a : axes_) {
            if (a.actionId != m.actionId) continue;
            std::ostringstream bs;
            bs << "        { \"device\": \"gamepad_stick\", \"stick\": " << escapeJsonString(a.stickName)
               << ", \"deadzone_mode\": \"" << (a.radialDeadzone ? "scaled_radial" : "axial") << "\""
               << ", \"deadzone_inner\": " << formatFloatJson(a.deadzoneInner)
               << ", \"deadzone_outer\": " << formatFloatJson(a.deadzoneOuter)
               << ", \"sensitivity_x\": " << formatFloatJson(a.sensitivityX)
               << ", \"sensitivity_y\": " << formatFloatJson(a.sensitivityY) << " }";
            bStrings.push_back(bs.str());
        }

        for (const auto& r : relativeMouse_) {
            if (r.actionId != m.actionId) continue;
            std::ostringstream bs;
            bs << "        { \"device\": \"mouse_relative\", \"axes\": [";
            bool firstAxis = true;
            if (r.enableX) { bs << "\"mouse_dx\""; firstAxis = false; }
            if (r.enableY) { if (!firstAxis) bs << ", "; bs << "\"mouse_dy\""; }
            bs << "], \"require_locked\": " << (r.requireLocked ? "true" : "false")
               << ", \"sensitivity_x\": " << formatFloatJson(r.sensitivityX)
               << ", \"sensitivity_y\": " << formatFloatJson(r.sensitivityY)
               << ", \"invert_y\": " << (r.invertY ? "true" : "false")
               << ", \"clamp_abs\": " << formatFloatJson(r.clampAbs) << " }";
            bStrings.push_back(bs.str());
        }

        for (size_t bi = 0u; bi < bStrings.size(); ++bi) {
            oss << bStrings[bi] << (bi + 1u < bStrings.size() ? ",\n" : "\n");
        }
        oss << "      ]\n";
        oss << "    }" << (mi + 1u < metas.size() ? ",\n" : "\n");
    }

    oss << "  ]\n";
    oss << "}\n";
    return oss.str();
}

uint32_t AeActionMap::translate(const Happen& h,
                                uint64_t tick,
                                uint32_t& ioNextCommandId,
                                std::vector<AeInputEventV3>& outEvents,
                                std::vector<uint8_t>& outPayload,
                                ActionTranslateReport* outReport,
                                bool windowFocused) const {
    uint32_t emitted = 0u;
    const bool effectiveFocused = h.windowFocused && windowFocused;

    auto finishReport = [&](ActionTranslateDisposition disp, uint32_t matchedAction,
                            uint32_t firstCmd, bool allowIme) {
        if (outReport == nullptr) return;
        outReport->disposition     = disp;
        outReport->emittedCount    = emitted;
        outReport->matchedActionId = matchedAction;
        outReport->firstCommandId  = firstCmd;
        outReport->imeActive       = h.imeActive;
        outReport->allowDuringIme  = allowIme;
        outReport->windowFocused   = effectiveFocused;
    };

    if (h.kind == Happen::Blur) {
        heldButtons_.clear();
        finishReport(ActionTranslateDisposition::IgnoredEventKind, 0u, 0u, false);
        return 0u;
    }

    const bool isInputKind = (h.kind == Happen::Button || h.kind == Happen::Stick ||
                              h.kind == Happen::Point || h.kind == Happen::Wheel ||
                              h.kind == Happen::TextInput || h.kind == Happen::TextEditing);
    if (!effectiveFocused && isInputKind) {
        finishReport(ActionTranslateDisposition::WindowUnfocused, 0u, 0u, false);
        return 0u;
    }

    if (h.kind == Happen::TextEditing) {
        finishReport(h.imeActive ? ActionTranslateDisposition::ImeComposingGuard
                                 : ActionTranslateDisposition::IgnoredEventKind,
                     0u, 0u, false);
        return 0u;
    }

    if (h.kind == Happen::Button) {
        bool blockedByIme        = false;
        bool filteredRelease     = false;
        bool hasRejected         = false;
        uint32_t rejectedAction  = 0u;
        bool rejectedAllowIme    = false;

        uint32_t emittedAction   = 0u;
        uint32_t emittedFirstCmd = 0u;
        bool emittedAllowIme     = false;

        const std::string canonName = canonicalButtonName(h.name);
        const uint8_t modsBefore = heldModifierBits(heldButtons_);

        // Update live held-button set for deterministic stateful directional & chord evaluation.
        if (h.down) {
            if (std::find(heldButtons_.begin(), heldButtons_.end(), canonName) == heldButtons_.end()) {
                heldButtons_.push_back(canonName);
            }
        } else {
            heldButtons_.erase(std::remove(heldButtons_.begin(), heldButtons_.end(), canonName), heldButtons_.end());
        }

        const uint8_t modsAfter = heldModifierBits(heldButtons_);

        auto recordEmittedMeta = [&](const AeActionBinding& b, uint32_t cmdId) {
            if (emitted == 0u) {
                emittedAction   = b.actionId;
                emittedFirstCmd = cmdId;
                emittedAllowIme = b.allowDuringIme;
            }
            ++emitted;
        };

        if (h.down) {
            // Find highest matching chord specificity for canonName.
            uint32_t bestSpec = 0u;
            bool anyMatched   = false;
            for (const auto& b : buttons_) {
                if (b.buttonName != canonName) continue;
                if (b.requiredModifiers != 0u && !modifiersSatisfied(b.requiredModifiers, modsBefore)) {
                    continue;
                }
                const uint32_t spec = modifierSpecificity(b.requiredModifiers);
                if (!anyMatched || spec > bestSpec) {
                    bestSpec   = spec;
                    anyMatched = true;
                }
            }

            if (anyMatched) {
                for (size_t idx = 0u; idx < buttons_.size(); ++idx) {
                    const auto& b = buttons_[idx];
                    if (b.buttonName != canonName) continue;
                    if (b.requiredModifiers != 0u && !modifiersSatisfied(b.requiredModifiers, modsBefore)) {
                        continue;
                    }
                    if (modifierSpecificity(b.requiredModifiers) != bestSpec) continue;

                    // IME collision guard: block game shortcut presses while IME text input is active.
                    if (h.imeActive && !b.allowDuringIme) {
                        blockedByIme = true;
                        if (!hasRejected) {
                            hasRejected      = true;
                            rejectedAction   = b.actionId;
                            rejectedAllowIme = b.allowDuringIme;
                        }
                        continue;
                    }

                    AeInputEventV3 ev{};
                    ev.tick       = tick;
                    ev.source     = b.sourceId;
                    ev.command_id = ioNextCommandId++;
                    ev.action     = b.actionId;
                    const bool isDeclarativeAxis = (b.axisGroupId != 0u && b.suppressMousePos);
                    ev.flags      = isDeclarativeAxis ? 2u : 1u;
                    for (int i = 0; i < 4; ++i) ev.v[i] = b.pressValues[i];

                    if (b.axisGroupId != 0u) {
                        int64_t sumX = 0;
                        int64_t sumY = 0;
                        for (const auto& other : buttons_) {
                            if (other.axisGroupId != b.axisGroupId) continue;
                            if (std::find(heldButtons_.begin(), heldButtons_.end(), other.buttonName) !=
                                heldButtons_.end()) {
                                sumX += other.pressValues[0];
                                sumY += other.pressValues[1];
                            }
                        }
                        const int64_t cx = std::clamp<int64_t>(sumX, -1, 1);
                        const int64_t cy = std::clamp<int64_t>(sumY, -1, 1);
                        if (b.axisScale == 1 && !b.normalizeDiag) {
                            ev.v[0] = cx;
                            ev.v[1] = cy;
                        } else {
                            float fx = static_cast<float>(cx);
                            float fy = static_cast<float>(cy);
                            if (b.normalizeDiag && cx != 0 && cy != 0) {
                                const float invDiag = 1.0f / ae::core::det_sqrt(2.0f);
                                fx *= invDiag;
                                fy *= invDiag;
                            }
                            ev.v[0] = detRoundScaled(fx, b.axisScale);
                            ev.v[1] = detRoundScaled(fy, b.axisScale);
                        }
                    }

                    if (b.keyCodeTag != 0 && ev.v[2] == 0) {
                        ev.v[2] = b.keyCodeTag;
                    }
                    if (!b.suppressMousePos && h.x >= 0.0f && h.y >= 0.0f) {
                        if (ev.v[2] == 0 && ev.v[3] == 0) {
                            ev.v[2] = detRoundScaled(h.x, 1000);
                            ev.v[3] = detRoundScaled(h.y, 1000);
                        }
                    }
                    ev.payload_offset = 0u;
                    ev.payload_len    = 0u;
                    outEvents.push_back(ev);
                    recordEmittedMeta(b, ev.command_id);

                    // Track held action for automatic release synthesis on rebind / resume / chord release.
                    if (b.emitOnRelease || b.axisGroupId != 0u) {
                        auto it = std::find_if(activeActions_.begin(), activeActions_.end(),
                                               [&](const HeldActionState& st) {
                                                   if (b.axisGroupId != 0u) {
                                                       return st.isAxisGroup && st.axisGroupId == b.axisGroupId;
                                                   }
                                                   return !st.isAxisGroup && st.bindingIndex == idx;
                                               });
                        if (it == activeActions_.end()) {
                            HeldActionState st{};
                            st.actionId        = b.actionId;
                            st.sourceId        = b.sourceId;
                            st.axisGroupId     = b.axisGroupId;
                            for (int i = 0; i < 4; ++i) st.releaseValues[i] = b.releaseValues[i];
                            st.keyCodeTag      = b.keyCodeTag;
                            st.isAxisGroup     = (b.axisGroupId != 0u);
                            st.declarativeAxis = isDeclarativeAxis;
                            st.bindingIndex    = idx;
                            activeActions_.push_back(st);
                        }
                    }
                }
            }
        } else {
            // Release path:
            // 1. Release any active chord whose main key was released OR whose required modifier was released.
            std::vector<size_t> releasedChordIndices;
            for (auto it = activeActions_.begin(); it != activeActions_.end(); ) {
                if (!it->isAxisGroup && it->bindingIndex < buttons_.size()) {
                    const auto& b = buttons_[it->bindingIndex];
                    if (b.requiredModifiers != 0u &&
                        (b.buttonName == canonName || !modifiersSatisfied(b.requiredModifiers, modsAfter))) {
                        releasedChordIndices.push_back(it->bindingIndex);
                        it = activeActions_.erase(it);
                        continue;
                    }
                }
                ++it;
            }
            for (size_t idx : releasedChordIndices) {
                const auto& b = buttons_[idx];
                if (!b.emitOnRelease) {
                    filteredRelease = true;
                    if (!hasRejected) {
                        hasRejected      = true;
                        rejectedAction   = b.actionId;
                        rejectedAllowIme = b.allowDuringIme;
                    }
                    continue;
                }
                AeInputEventV3 ev{};
                ev.tick       = tick;
                ev.source     = b.sourceId;
                ev.command_id = ioNextCommandId++;
                ev.action     = b.actionId;
                ev.flags      = 0u;
                for (int i = 0; i < 4; ++i) ev.v[i] = b.releaseValues[i];
                if (b.keyCodeTag != 0 && ev.v[2] == 0) {
                    ev.v[2] = b.keyCodeTag;
                }
                ev.payload_offset = 0u;
                ev.payload_len    = 0u;
                outEvents.push_back(ev);
                recordEmittedMeta(b, ev.command_id);
            }

            // 2. Release regular (non-chord) bindings matching canonName.
            for (size_t idx = 0u; idx < buttons_.size(); ++idx) {
                const auto& b = buttons_[idx];
                if (b.buttonName != canonName) continue;
                if (b.requiredModifiers != 0u) continue; // Handled by active chord release above

                // Update activeActions_
                bool wasActive = false;
                if (b.axisGroupId != 0u) {
                    auto prevCount = activeActions_.size();
                    bool anyStillHeld = false;
                    for (const auto& other : buttons_) {
                        if (other.axisGroupId != b.axisGroupId) continue;
                        if (std::find(heldButtons_.begin(), heldButtons_.end(), other.buttonName) !=
                            heldButtons_.end()) {
                            anyStillHeld = true;
                            break;
                        }
                    }
                    if (!anyStillHeld) {
                        activeActions_.erase(
                            std::remove_if(activeActions_.begin(), activeActions_.end(),
                                           [&](const HeldActionState& st) {
                                               return st.isAxisGroup && st.axisGroupId == b.axisGroupId;
                                           }),
                            activeActions_.end());
                    }
                    wasActive = anyStillHeld || (activeActions_.size() != prevCount);
                } else {
                    auto prevCount = activeActions_.size();
                    activeActions_.erase(
                        std::remove_if(activeActions_.begin(), activeActions_.end(),
                                       [&](const HeldActionState& st) {
                                           return !st.isAxisGroup && st.bindingIndex == idx;
                                       }),
                        activeActions_.end());
                    wasActive = (activeActions_.size() != prevCount);
                }

                // For declarative digital bindings, do not emit ghost releases if the key press was
                // consumed by a higher-specificity modifier chord (so this binding was never active).
                if (b.suppressMousePos && b.axisGroupId == 0u && !wasActive) {
                    continue;
                }

                if (!b.emitOnRelease) {
                    filteredRelease = true;
                    if (!hasRejected) {
                        hasRejected      = true;
                        rejectedAction   = b.actionId;
                        rejectedAllowIme = b.allowDuringIme;
                    }
                    continue;
                }

                AeInputEventV3 ev{};
                ev.tick       = tick;
                ev.source     = b.sourceId;
                ev.command_id = ioNextCommandId++;
                ev.action     = b.actionId;
                const bool isDeclarativeAxis = (b.axisGroupId != 0u && b.suppressMousePos);
                ev.flags      = isDeclarativeAxis ? 2u : 0u;
                for (int i = 0; i < 4; ++i) ev.v[i] = b.releaseValues[i];

                if (b.axisGroupId != 0u) {
                    int64_t sumX = 0;
                    int64_t sumY = 0;
                    for (const auto& other : buttons_) {
                        if (other.axisGroupId != b.axisGroupId) continue;
                        if (std::find(heldButtons_.begin(), heldButtons_.end(), other.buttonName) !=
                            heldButtons_.end()) {
                            sumX += other.pressValues[0];
                            sumY += other.pressValues[1];
                        }
                    }
                    const int64_t cx = std::clamp<int64_t>(sumX, -1, 1);
                    const int64_t cy = std::clamp<int64_t>(sumY, -1, 1);
                    if (b.axisScale == 1 && !b.normalizeDiag) {
                        ev.v[0] = cx;
                        ev.v[1] = cy;
                    } else {
                        float fx = static_cast<float>(cx);
                        float fy = static_cast<float>(cy);
                        if (b.normalizeDiag && cx != 0 && cy != 0) {
                            const float invDiag = 1.0f / ae::core::det_sqrt(2.0f);
                            fx *= invDiag;
                            fy *= invDiag;
                        }
                        ev.v[0] = detRoundScaled(fx, b.axisScale);
                        ev.v[1] = detRoundScaled(fy, b.axisScale);
                    }
                }

                if (b.keyCodeTag != 0 && ev.v[2] == 0) {
                    ev.v[2] = b.keyCodeTag;
                }
                if (!b.suppressMousePos && h.x >= 0.0f && h.y >= 0.0f) {
                    if (ev.v[2] == 0 && ev.v[3] == 0) {
                        ev.v[2] = detRoundScaled(h.x, 1000);
                        ev.v[3] = detRoundScaled(h.y, 1000);
                    }
                }
                ev.payload_offset = 0u;
                ev.payload_len    = 0u;
                outEvents.push_back(ev);
                recordEmittedMeta(b, ev.command_id);
            }
        }

        if (emitted > 0u) {
            finishReport(ActionTranslateDisposition::Emitted, emittedAction, emittedFirstCmd, emittedAllowIme);
        } else if (blockedByIme) {
            finishReport(ActionTranslateDisposition::ImeComposingGuard, rejectedAction, 0u, false);
        } else if (filteredRelease) {
            finishReport(ActionTranslateDisposition::ReleaseFiltered, rejectedAction, 0u, rejectedAllowIme);
        } else {
            finishReport(ActionTranslateDisposition::UnboundInput, 0u, 0u, false);
        }
        return emitted;
    }

    if (h.kind == Happen::Stick) {
        uint32_t matchedAct = 0u;
        uint32_t firstCmd   = 0u;
        for (const auto& a : axes_) {
            if (a.stickName != h.name) continue;
            float ax = h.x;
            float ay = h.y;
            if (a.radialDeadzone) {
                applyScaledRadialDeadzone(ax, ay, a.deadzoneInner, a.deadzoneOuter, ax, ay);
            } else if (a.deadzoneInner > 0.0f || a.deadzoneOuter < 1.0f) {
                applyAxialDeadzone(ax, a.deadzoneInner, a.deadzoneOuter, ax);
                applyAxialDeadzone(ay, a.deadzoneInner, a.deadzoneOuter, ay);
            }
            ax *= a.sensitivityX;
            ay *= a.sensitivityY;

            AeInputEventV3 ev{};
            ev.tick       = tick;
            ev.source     = a.sourceId;
            ev.command_id = ioNextCommandId++;
            if (emitted == 0u) {
                firstCmd   = ev.command_id;
                matchedAct = a.actionId;
            }
            ev.action     = a.actionId;
            ev.flags      = 2u; // Analog axis update
            ev.v[0]       = detRoundScaled(ax, a.scale);
            ev.v[1]       = detRoundScaled(ay, a.scale);
            ev.v[2]       = 0;
            ev.v[3]       = 0;
            outEvents.push_back(ev);
            ++emitted;
        }
        finishReport(emitted > 0u ? ActionTranslateDisposition::Emitted
                                  : ActionTranslateDisposition::UnboundInput,
                     matchedAct, firstCmd, false);
        return emitted;
    }

    if (h.kind == Happen::Point) {
        uint32_t matchedAct = 0u;
        uint32_t firstCmd   = 0u;

        // Declarative relative mouse look bindings (mouse_dx / mouse_dy -> quantized fixed-point payload).
        for (const auto& rb : relativeMouse_) {
            if (rb.requireLocked && !h.relativeMouse) continue;
            float dx = rb.enableX ? (h.relX * rb.sensitivityX) : 0.0f;
            float dy = rb.enableY ? (h.relY * rb.sensitivityY * (rb.invertY ? -1.0f : 1.0f)) : 0.0f;
            if (!isFiniteF32(dx)) dx = 0.0f;
            if (!isFiniteF32(dy)) dy = 0.0f;
            if (rb.clampAbs > 0.0f) {
                dx = std::clamp(dx, -rb.clampAbs, rb.clampAbs);
                dy = std::clamp(dy, -rb.clampAbs, rb.clampAbs);
            }
            AeInputEventV3 ev{};
            ev.tick       = tick;
            ev.source     = rb.sourceId;
            ev.command_id = ioNextCommandId++;
            if (emitted == 0u) {
                firstCmd   = ev.command_id;
                matchedAct = rb.actionId;
            }
            ev.action     = rb.actionId;
            ev.flags      = h.relativeMouse ? (8u | 32u) : 8u;
            ev.v[0]       = detRoundScaled(dx, rb.scale);
            ev.v[1]       = detRoundScaled(dy, rb.scale);
            ev.v[2]       = 0;
            ev.v[3]       = 0;
            outEvents.push_back(ev);
            ++emitted;
        }

        if (hasPointerMotion_) {
            AeInputEventV3 ev{};
            ev.tick       = tick;
            ev.source     = pointerMotionSource_;
            ev.command_id = ioNextCommandId++;
            if (emitted == 0u) {
                firstCmd   = ev.command_id;
                matchedAct = pointerMotionAction_;
            }
            ev.action     = pointerMotionAction_;
            ev.flags      = h.relativeMouse ? (8u | 32u) : 8u; // Pointer motion (bit 5 = relative mode)
            ev.v[0]       = detRoundScaled(h.relX, 1000);
            ev.v[1]       = detRoundScaled(h.relY, 1000);
            ev.v[2]       = (h.x >= 0.0f) ? detRoundScaled(h.x, 1000) : 0;
            ev.v[3]       = (h.y >= 0.0f) ? detRoundScaled(h.y, 1000) : 0;
            outEvents.push_back(ev);
            ++emitted;
        }

        finishReport(emitted > 0u ? ActionTranslateDisposition::Emitted
                                  : ActionTranslateDisposition::UnboundInput,
                     matchedAct, firstCmd, false);
        return emitted;
    }

    if (h.kind == Happen::Wheel) {
        if (hasWheel_) {
            AeInputEventV3 ev{};
            ev.tick       = tick;
            ev.source     = wheelSource_;
            ev.command_id = ioNextCommandId++;
            ev.action     = wheelAction_;
            ev.flags      = 16u; // Mouse wheel scroll update
            ev.v[0]       = detRoundScaled(h.wheelX, wheelScale_);
            ev.v[1]       = detRoundScaled(h.wheelY, wheelScale_);
            ev.v[2]       = (h.x >= 0.0f) ? detRoundScaled(h.x, 1000) : 0;
            ev.v[3]       = (h.y >= 0.0f) ? detRoundScaled(h.y, 1000) : 0;
            outEvents.push_back(ev);
            ++emitted;
            finishReport(ActionTranslateDisposition::Emitted, wheelAction_, ev.command_id, false);
            return emitted;
        }
        finishReport(ActionTranslateDisposition::UnboundInput, 0u, 0u, false);
        return 0u;
    }

    if (h.kind == Happen::TextInput) {
        if (hasTextCommit_ && !h.text.empty()) {
            AeInputEventV3 ev{};
            ev.tick           = tick;
            ev.source         = textCommitSource_;
            ev.command_id     = ioNextCommandId++;
            ev.action         = textCommitAction_;
            ev.flags          = 4u; // UTF-8 committed text payload
            ev.payload_offset = static_cast<uint32_t>(outPayload.size());
            ev.payload_len    = static_cast<uint32_t>(h.text.size());
            outPayload.insert(outPayload.end(), h.text.begin(), h.text.end());
            outEvents.push_back(ev);
            ++emitted;
            finishReport(ActionTranslateDisposition::Emitted, textCommitAction_, ev.command_id, true);
            return emitted;
        }
        finishReport(ActionTranslateDisposition::UnboundInput, 0u, 0u, false);
        return 0u;
    }

    finishReport(ActionTranslateDisposition::IgnoredEventKind, 0u, 0u, false);
    return emitted;
}

} // namespace ae::platform
