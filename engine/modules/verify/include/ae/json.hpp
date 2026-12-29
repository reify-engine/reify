#pragma once
// include/ae/json.hpp — 0-dependency strict RFC 8259 JSON parser & serializer.
// Explicitly rejects duplicate object keys, NaN/Infinity, and trailing garbage (W1E/W2B gate hygiene).

#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <fstream>
#include <iomanip>
#include <limits>
#include <map>
#include <sstream>
#include <stdexcept>
#include <string>
#include <string_view>
#include <variant>
#include <vector>

namespace ae {

struct Json {
    using Object = std::map<std::string, Json>;
    using Array  = std::vector<Json>;
    using Value  = std::variant<std::nullptr_t, bool, int64_t, uint64_t, double, std::string, Array, Object>;

    Value val = nullptr;

    Json() = default;
    Json(std::nullptr_t) : val(nullptr) {}
    Json(bool b) : val(b) {}
    Json(int v) : val(static_cast<int64_t>(v)) {}
    Json(unsigned v) : val(static_cast<int64_t>(v)) {}
    Json(int64_t v) : val(v) {}
    Json(uint64_t v) {
        if (v <= static_cast<uint64_t>(std::numeric_limits<int64_t>::max())) {
            val = static_cast<int64_t>(v);
        } else {
            val = v;
        }
    }
    Json(double d) : val(d) {
        if (!std::isfinite(d)) throw std::runtime_error("JSON forbids non-finite number (NaN/Inf)");
    }
    Json(const char* s) : val(std::string(s)) {}
    Json(std::string s) : val(std::move(s)) {}
    Json(Array a) : val(std::move(a)) {}
    Json(Object o) : val(std::move(o)) {}

    static Json object() { return Json(Object{}); }
    static Json array()  { return Json(Array{}); }

    bool isNull()   const { return std::holds_alternative<std::nullptr_t>(val); }
    bool isBool()   const { return std::holds_alternative<bool>(val); }
    bool isUInt()   const { return std::holds_alternative<uint64_t>(val); }
    bool isInt()    const { return std::holds_alternative<int64_t>(val) || std::holds_alternative<uint64_t>(val); }
    bool isDouble() const { return std::holds_alternative<double>(val); }
    bool isNumber() const { return isInt() || isDouble(); }
    bool isString() const { return std::holds_alternative<std::string>(val); }
    bool isArray()  const { return std::holds_alternative<Array>(val); }
    bool isObject() const { return std::holds_alternative<Object>(val); }

    bool asBool() const {
        if (!isBool()) throw std::runtime_error("JSON expected bool");
        return std::get<bool>(val);
    }
    int64_t asInt() const {
        if (std::holds_alternative<int64_t>(val)) return std::get<int64_t>(val);
        if (std::holds_alternative<uint64_t>(val)) {
            uint64_t u = std::get<uint64_t>(val);
            if (u <= static_cast<uint64_t>(std::numeric_limits<int64_t>::max())) {
                return static_cast<int64_t>(u);
            }
            throw std::runtime_error("JSON integer exceeds int64 range");
        }
        throw std::runtime_error("JSON expected integer");
    }
    uint64_t asU64() const {
        if (std::holds_alternative<uint64_t>(val)) return std::get<uint64_t>(val);
        if (std::holds_alternative<int64_t>(val)) {
            int64_t v = std::get<int64_t>(val);
            if (v < 0) throw std::runtime_error("JSON expected non-negative integer");
            return static_cast<uint64_t>(v);
        }
        throw std::runtime_error("JSON expected non-negative integer");
    }
    double asDouble() const {
        if (isDouble()) return std::get<double>(val);
        if (std::holds_alternative<int64_t>(val)) return static_cast<double>(std::get<int64_t>(val));
        if (std::holds_alternative<uint64_t>(val)) return static_cast<double>(std::get<uint64_t>(val));
        throw std::runtime_error("JSON expected number");
    }
    const std::string& asString() const {
        if (!isString()) throw std::runtime_error("JSON expected string");
        return std::get<std::string>(val);
    }
    const Array& asArray() const {
        if (!isArray()) throw std::runtime_error("JSON expected array");
        return std::get<Array>(val);
    }
    Array& asArray() {
        if (!isArray()) throw std::runtime_error("JSON expected array");
        return std::get<Array>(val);
    }
    const Object& asObject() const {
        if (!isObject()) throw std::runtime_error("JSON expected object");
        return std::get<Object>(val);
    }
    Object& asObject() {
        if (!isObject()) throw std::runtime_error("JSON expected object");
        return std::get<Object>(val);
    }

    bool has(const std::string& key) const {
        if (!isObject()) return false;
        return asObject().count(key) > 0;
    }

    const Json& at(const std::string& key) const {
        const auto& o = asObject();
        auto it = o.find(key);
        if (it == o.end()) throw std::runtime_error("JSON missing required key: " + key);
        return it->second;
    }

    Json& operator[](const std::string& key) {
        if (isNull()) val = Object{};
        return asObject()[key];
    }

    void push(Json item) {
        if (isNull()) val = Array{};
        asArray().push_back(std::move(item));
    }

    std::string dump(int indent = -1) const {
        std::ostringstream os;
        dumpTo(os, indent, 0);
        return os.str();
    }

    static Json parse(std::string_view src) {
        Parser p{src, 0};
        Json v = p.parseValue();
        p.skipWs();
        if (p.pos != p.src.size()) {
            throw std::runtime_error("JSON trailing characters at byte " + std::to_string(p.pos));
        }
        return v;
    }

    static Json parseFile(const std::string& path) {
        std::ifstream f(path, std::ios::binary);
        if (!f) throw std::runtime_error("Cannot open JSON file: " + path);
        std::ostringstream ss;
        ss << f.rdbuf();
        return parse(ss.str());
    }

    static std::string sanitizeUtf8(std::string_view s) {
        std::string out;
        out.reserve(s.size());
        size_t i = 0;
        const size_t n = s.size();
        auto hexByte = [&](unsigned char b) {
            static constexpr char kHex[] = "0123456789abcdef";
            out.push_back('\\');
            out.push_back('x');
            out.push_back(kHex[b >> 4]);
            out.push_back(kHex[b & 0x0Fu]);
        };
        while (i < n) {
            unsigned char c = static_cast<unsigned char>(s[i]);
            if (c < 0x80) {
                out.push_back(static_cast<char>(c));
                ++i;
            } else if ((c & 0xE0) == 0xC0 && i + 1 < n) {
                unsigned char c1 = static_cast<unsigned char>(s[i + 1]);
                uint32_t cp = ((uint32_t(c & 0x1F) << 6) | uint32_t(c1 & 0x3F));
                if ((c1 & 0xC0) == 0x80 && cp >= 0x80) {
                    out.push_back(static_cast<char>(c));
                    out.push_back(static_cast<char>(c1));
                    i += 2;
                } else {
                    hexByte(c);
                    ++i;
                }
            } else if ((c & 0xF0) == 0xE0 && i + 2 < n) {
                unsigned char c1 = static_cast<unsigned char>(s[i + 1]);
                unsigned char c2 = static_cast<unsigned char>(s[i + 2]);
                uint32_t cp = ((uint32_t(c & 0x0F) << 12) | (uint32_t(c1 & 0x3F) << 6) | uint32_t(c2 & 0x3F));
                if ((c1 & 0xC0) == 0x80 && (c2 & 0xC0) == 0x80 && cp >= 0x800 && !(cp >= 0xD800 && cp <= 0xDFFF)) {
                    out.push_back(static_cast<char>(c));
                    out.push_back(static_cast<char>(c1));
                    out.push_back(static_cast<char>(c2));
                    i += 3;
                } else {
                    hexByte(c);
                    ++i;
                }
            } else if ((c & 0xF8) == 0xF0 && i + 3 < n) {
                unsigned char c1 = static_cast<unsigned char>(s[i + 1]);
                unsigned char c2 = static_cast<unsigned char>(s[i + 2]);
                unsigned char c3 = static_cast<unsigned char>(s[i + 3]);
                uint32_t cp = ((uint32_t(c & 0x07) << 18) | (uint32_t(c1 & 0x3F) << 12) |
                               (uint32_t(c2 & 0x3F) << 6) | uint32_t(c3 & 0x3F));
                if ((c1 & 0xC0) == 0x80 && (c2 & 0xC0) == 0x80 && (c3 & 0xC0) == 0x80 &&
                    cp >= 0x10000 && cp <= 0x10FFFF) {
                    out.push_back(static_cast<char>(c));
                    out.push_back(static_cast<char>(c1));
                    out.push_back(static_cast<char>(c2));
                    out.push_back(static_cast<char>(c3));
                    i += 4;
                } else {
                    hexByte(c);
                    ++i;
                }
            } else {
                hexByte(c);
                ++i;
            }
        }
        return out;
    }

private:
    static void writeEscaped(std::ostringstream& os, const std::string& raw) {
        std::string s = sanitizeUtf8(raw);
        os << '"';
        for (unsigned char c : s) {
            switch (c) {
                case '"':  os << "\\\""; break;
                case '\\': os << "\\\\"; break;
                case '\b': os << "\\b";  break;
                case '\f': os << "\\f";  break;
                case '\n': os << "\\n";  break;
                case '\r': os << "\\r";  break;
                case '\t': os << "\\t";  break;
                default:
                    if (c < 0x20) {
                        os << "\\u00" << std::hex << std::setw(2) << std::setfill('0') << int(c) << std::dec;
                    } else {
                        os << static_cast<char>(c);
                    }
            }
        }
        os << '"';
    }

    void dumpTo(std::ostringstream& os, int indent, int depth) const {
        if (isNull()) { os << "null"; return; }
        if (isBool()) { os << (std::get<bool>(val) ? "true" : "false"); return; }
        if (std::holds_alternative<int64_t>(val))  { os << std::get<int64_t>(val); return; }
        if (std::holds_alternative<uint64_t>(val)) { os << std::get<uint64_t>(val); return; }
        if (isDouble()) {
            double d = std::get<double>(val);
            if (!std::isfinite(d)) throw std::runtime_error("JSON forbids NaN/Inf on serialize");
            std::ostringstream ns;
            ns << std::setprecision(12) << d;
            std::string s = ns.str();
            if (s.find('.') == std::string::npos && s.find('e') == std::string::npos && s.find('E') == std::string::npos) {
                s += ".0";
            }
            os << s;
            return;
        }
        if (isString()) { writeEscaped(os, std::get<std::string>(val)); return; }
        if (isArray()) {
            const auto& a = asArray();
            os << '[';
            for (size_t i = 0; i < a.size(); ++i) {
                if (i) os << ',';
                if (indent >= 0) os << '\n' << std::string(static_cast<size_t>((depth + 1) * indent), ' ');
                a[i].dumpTo(os, indent, depth + 1);
            }
            if (indent >= 0 && !a.empty()) os << '\n' << std::string(static_cast<size_t>(depth * indent), ' ');
            os << ']';
            return;
        }
        if (isObject()) {
            const auto& o = asObject();
            os << '{';
            bool first = true;
            for (const auto& [k, v] : o) {
                if (!first) os << ',';
                first = false;
                if (indent >= 0) os << '\n' << std::string(static_cast<size_t>((depth + 1) * indent), ' ');
                writeEscaped(os, k);
                os << (indent >= 0 ? ": " : ":");
                v.dumpTo(os, indent, depth + 1);
            }
            if (indent >= 0 && !o.empty()) os << '\n' << std::string(static_cast<size_t>(depth * indent), ' ');
            os << '}';
        }
    }

    struct Parser {
        std::string_view src;
        size_t pos = 0;

        void skipWs() {
            while (pos < src.size() && (src[pos] == ' ' || src[pos] == '\t' || src[pos] == '\r' || src[pos] == '\n')) {
                ++pos;
            }
        }

        char peek() {
            skipWs();
            if (pos >= src.size()) throw std::runtime_error("JSON unexpected EOF");
            return src[pos];
        }

        Json parseValue() {
            char c = peek();
            if (c == '{') return parseObject();
            if (c == '[') return parseArray();
            if (c == '"') return Json(parseString());
            if (c == 't') return parseLiteral("true", Json(true));
            if (c == 'f') return parseLiteral("false", Json(false));
            if (c == 'n') return parseLiteral("null", Json(nullptr));
            if (c == '-' || (c >= '0' && c <= '9')) return parseNumber();
            throw std::runtime_error(std::string("JSON unexpected token '") + c + "' at byte " + std::to_string(pos));
        }

        Json parseLiteral(std::string_view lit, Json result) {
            if (src.substr(pos, lit.size()) != lit) {
                throw std::runtime_error("JSON invalid literal at byte " + std::to_string(pos));
            }
            pos += lit.size();
            return result;
        }

        std::string parseString() {
            if (src[pos] != '"') throw std::runtime_error("JSON expected '\"'");
            ++pos;
            std::string out;
            while (pos < src.size()) {
                char c = src[pos++];
                if (c == '"') return out;
                if (static_cast<unsigned char>(c) < 0x20) {
                    throw std::runtime_error("JSON unescaped control char in string");
                }
                if (c == '\\') {
                    if (pos >= src.size()) throw std::runtime_error("JSON truncated escape");
                    char e = src[pos++];
                    switch (e) {
                        case '"':  out.push_back('"'); break;
                        case '\\': out.push_back('\\'); break;
                        case '/':  out.push_back('/'); break;
                        case 'b':  out.push_back('\b'); break;
                        case 'f':  out.push_back('\f'); break;
                        case 'n':  out.push_back('\n'); break;
                        case 'r':  out.push_back('\r'); break;
                        case 't':  out.push_back('\t'); break;
                        case 'u': {
                            auto readHex4 = [&]() -> uint32_t {
                                if (pos + 4 > src.size()) throw std::runtime_error("JSON truncated \\u escape");
                                uint32_t code = 0;
                                for (int i = 0; i < 4; ++i) {
                                    char h = src[pos++];
                                    code <<= 4;
                                    if (h >= '0' && h <= '9') code |= uint32_t(h - '0');
                                    else if (h >= 'a' && h <= 'f') code |= uint32_t(h - 'a' + 10);
                                    else if (h >= 'A' && h <= 'F') code |= uint32_t(h - 'A' + 10);
                                    else throw std::runtime_error("JSON invalid hex in \\u escape");
                                }
                                return code;
                            };
                            uint32_t cp = readHex4();
                            if (cp >= 0xDC00u && cp <= 0xDFFFu) {
                                throw std::runtime_error("JSON unpaired low UTF-16 surrogate");
                            }
                            if (cp >= 0xD800u && cp <= 0xDBFFu) {
                                if (pos + 2 > src.size() || src[pos] != '\\' || src[pos + 1] != 'u') {
                                    throw std::runtime_error("JSON unpaired high UTF-16 surrogate");
                                }
                                pos += 2;
                                uint32_t low = readHex4();
                                if (low < 0xDC00u || low > 0xDFFFu) {
                                    throw std::runtime_error("JSON invalid low UTF-16 surrogate");
                                }
                                cp = 0x10000u + (((cp - 0xD800u) << 10) | (low - 0xDC00u));
                            }
                            if (cp < 0x80u) {
                                out.push_back(static_cast<char>(cp));
                            } else if (cp < 0x800u) {
                                out.push_back(static_cast<char>(0xC0u | (cp >> 6)));
                                out.push_back(static_cast<char>(0x80u | (cp & 0x3Fu)));
                            } else if (cp < 0x10000u) {
                                out.push_back(static_cast<char>(0xE0u | (cp >> 12)));
                                out.push_back(static_cast<char>(0x80u | ((cp >> 6) & 0x3Fu)));
                                out.push_back(static_cast<char>(0x80u | (cp & 0x3Fu)));
                            } else {
                                out.push_back(static_cast<char>(0xF0u | (cp >> 18)));
                                out.push_back(static_cast<char>(0x80u | ((cp >> 12) & 0x3Fu)));
                                out.push_back(static_cast<char>(0x80u | ((cp >> 6) & 0x3Fu)));
                                out.push_back(static_cast<char>(0x80u | (cp & 0x3Fu)));
                            }
                            break;
                        }
                        default:
                            throw std::runtime_error("JSON invalid escape sequence");
                    }
                } else {
                    out.push_back(c);
                }
            }
            throw std::runtime_error("JSON unterminated string");
        }

        Json parseNumber() {
            size_t start = pos;
            if (src[pos] == '-') ++pos;
            if (pos >= src.size() || src[pos] < '0' || src[pos] > '9') {
                throw std::runtime_error("JSON invalid number");
            }
            if (src[pos] == '0') {
                ++pos;
            } else {
                while (pos < src.size() && src[pos] >= '0' && src[pos] <= '9') ++pos;
            }
            bool is_float = false;
            if (pos < src.size() && src[pos] == '.') {
                is_float = true;
                ++pos;
                if (pos >= src.size() || src[pos] < '0' || src[pos] > '9') {
                    throw std::runtime_error("JSON invalid fractional number");
                }
                while (pos < src.size() && src[pos] >= '0' && src[pos] <= '9') ++pos;
            }
            if (pos < src.size() && (src[pos] == 'e' || src[pos] == 'E')) {
                is_float = true;
                ++pos;
                if (pos < src.size() && (src[pos] == '+' || src[pos] == '-')) ++pos;
                if (pos >= src.size() || src[pos] < '0' || src[pos] > '9') {
                    throw std::runtime_error("JSON invalid exponent");
                }
                while (pos < src.size() && src[pos] >= '0' && src[pos] <= '9') ++pos;
            }
            std::string num(src.substr(start, pos - start));
            if (!is_float) {
                try {
                    size_t idx = 0;
                    if (num[0] == '-') {
                        int64_t iv = std::stoll(num, &idx);
                        if (idx == num.size()) return Json(iv);
                    } else {
                        uint64_t uv = std::stoull(num, &idx);
                        if (idx == num.size()) return Json(uv);
                    }
                } catch (...) {
                    // fall through to double if out of 64-bit integer range
                }
            }
            char* endptr = nullptr;
            double dv = std::strtod(num.c_str(), &endptr);
            if (!endptr || static_cast<size_t>(endptr - num.c_str()) != num.size() || !std::isfinite(dv)) {
                throw std::runtime_error("JSON non-finite or invalid number: " + num);
            }
            return Json(dv);
        }

        Json parseArray() {
            ++pos; // '['
            Array arr;
            if (peek() == ']') { ++pos; return Json(std::move(arr)); }
            while (true) {
                arr.push_back(parseValue());
                char c = peek();
                if (c == ']') { ++pos; return Json(std::move(arr)); }
                if (c != ',') throw std::runtime_error("JSON expected ',' or ']'");
                ++pos;
            }
        }

        Json parseObject() {
            ++pos; // '{'
            Object obj;
            if (peek() == '}') { ++pos; return Json(std::move(obj)); }
            while (true) {
                if (peek() != '"') throw std::runtime_error("JSON expected object key string");
                std::string key = parseString();
                if (obj.count(key)) {
                    throw std::runtime_error("JSON duplicate object key forbidden: " + key);
                }
                if (peek() != ':') throw std::runtime_error("JSON expected ':'");
                ++pos;
                obj.emplace(std::move(key), parseValue());
                char c = peek();
                if (c == '}') { ++pos; return Json(std::move(obj)); }
                if (c != ',') throw std::runtime_error("JSON expected ',' or '}'");
                ++pos;
            }
        }
    };
};

} // namespace ae
