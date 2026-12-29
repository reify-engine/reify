#pragma once
// ae/ui/utf8.hpp — RFC 3629 Compliant Deterministic UTF-8 Codec & Hangul Predicates
// Invalid/overlong/surrogate/truncated byte sequences safely yield U+FFFD with zero overrun.

#include <cstddef>
#include <cstdint>
#include <string>
#include <string_view>
#include <vector>

namespace ae::ui {

inline constexpr uint32_t kReplacementChar = 0xFFFDu;

// Decodes one Unicode codepoint starting at `offset` and advances `offset`.
// Guaranteed to advance `offset` by at least 1 when `offset < text.size()`.
[[nodiscard]] inline uint32_t utf8_decode_next(std::string_view text, size_t& offset) noexcept {
    const size_t n = text.size();
    if (offset >= n) {
        return 0u;
    }
    const uint8_t b0 = static_cast<uint8_t>(text[offset]);

    // 1-byte ASCII: 0xxxxxxx
    if (b0 < 0x80u) {
        offset += 1u;
        return static_cast<uint32_t>(b0);
    }

    // Stray continuation byte or invalid lead (0x80..0xC1, 0xF5..0xFF)
    if (b0 < 0xC2u || b0 > 0xF4u) {
        offset += 1u;
        return kReplacementChar;
    }

    // 2-byte sequence: 110xxxxx 10xxxxxx (U+0080..U+07FF)
    if (b0 < 0xE0u) {
        if (offset + 1u >= n) {
            offset += 1u;
            return kReplacementChar;
        }
        const uint8_t b1 = static_cast<uint8_t>(text[offset + 1u]);
        if ((b1 & 0xC0u) != 0x80u) {
            offset += 1u;
            return kReplacementChar;
        }
        offset += 2u;
        return (static_cast<uint32_t>(b0 & 0x1Fu) << 6u)
             |  static_cast<uint32_t>(b1 & 0x3Fu);
    }

    // 3-byte sequence: 1110xxxx 10xxxxxx 10xxxxxx (U+0800..U+FFFF, excluding surrogates U+D800..U+DFFF)
    if (b0 < 0xF0u) {
        if (offset + 2u >= n) {
            offset += 1u;
            return kReplacementChar;
        }
        const uint8_t b1 = static_cast<uint8_t>(text[offset + 1u]);
        const uint8_t b2 = static_cast<uint8_t>(text[offset + 2u]);
        if ((b1 & 0xC0u) != 0x80u || (b2 & 0xC0u) != 0x80u) {
            offset += 1u;
            return kReplacementChar;
        }
        // Reject overlong (< U+0800) and UTF-16 surrogates (U+D800..U+DFFF)
        if ((b0 == 0xE0u && b1 < 0xA0u) || (b0 == 0xEDu && b1 >= 0xA0u)) {
            offset += 1u;
            return kReplacementChar;
        }
        offset += 3u;
        return (static_cast<uint32_t>(b0 & 0x0Fu) << 12u)
             | (static_cast<uint32_t>(b1 & 0x3Fu) << 6u)
             |  static_cast<uint32_t>(b2 & 0x3Fu);
    }

    // 4-byte sequence: 11110xxx 10xxxxxx 10xxxxxx 10xxxxxx (U+10000..U+10FFFF)
    if (offset + 3u >= n) {
        offset += 1u;
        return kReplacementChar;
    }
    const uint8_t b1 = static_cast<uint8_t>(text[offset + 1u]);
    const uint8_t b2 = static_cast<uint8_t>(text[offset + 2u]);
    const uint8_t b3 = static_cast<uint8_t>(text[offset + 3u]);
    if ((b1 & 0xC0u) != 0x80u || (b2 & 0xC0u) != 0x80u || (b3 & 0xC0u) != 0x80u) {
        offset += 1u;
        return kReplacementChar;
    }
    // Reject overlong (< U+10000) and out-of-range (> U+10FFFF)
    if ((b0 == 0xF0u && b1 < 0x90u) || (b0 == 0xF4u && b1 >= 0x90u)) {
        offset += 1u;
        return kReplacementChar;
    }
    offset += 4u;
    return (static_cast<uint32_t>(b0 & 0x07u) << 18u)
         | (static_cast<uint32_t>(b1 & 0x3Fu) << 12u)
         | (static_cast<uint32_t>(b2 & 0x3Fu) << 6u)
         |  static_cast<uint32_t>(b3 & 0x3Fu);
}

[[nodiscard]] inline std::vector<uint32_t> utf8_decode_all(std::string_view text) {
    std::vector<uint32_t> cps;
    cps.reserve(text.size());
    size_t offset = 0u;
    while (offset < text.size()) {
        cps.push_back(utf8_decode_next(text, offset));
    }
    return cps;
}

inline void utf8_append_codepoint(std::string& out, uint32_t cp) {
    if (cp > 0x10FFFFu || (cp >= 0xD800u && cp <= 0xDFFFu)) {
        cp = kReplacementChar;
    }
    if (cp < 0x80u) {
        out.push_back(static_cast<char>(cp));
    } else if (cp < 0x800u) {
        out.push_back(static_cast<char>(0xC0u | (cp >> 6u)));
        out.push_back(static_cast<char>(0x80u | (cp & 0x3Fu)));
    } else if (cp < 0x10000u) {
        out.push_back(static_cast<char>(0xE0u | (cp >> 12u)));
        out.push_back(static_cast<char>(0x80u | ((cp >> 6u) & 0x3Fu)));
        out.push_back(static_cast<char>(0x80u | (cp & 0x3Fu)));
    } else {
        out.push_back(static_cast<char>(0xF0u | (cp >> 18u)));
        out.push_back(static_cast<char>(0x80u | ((cp >> 12u) & 0x3Fu)));
        out.push_back(static_cast<char>(0x80u | ((cp >> 6u) & 0x3Fu)));
        out.push_back(static_cast<char>(0x80u | (cp & 0x3Fu)));
    }
}

// Normalizes arbitrary bytes into strictly valid UTF-8 (invalid sequences -> U+FFFD).
[[nodiscard]] inline std::string utf8_sanitize(std::string_view text) {
    std::string out;
    out.reserve(text.size());
    size_t offset = 0u;
    while (offset < text.size()) {
        utf8_append_codepoint(out, utf8_decode_next(text, offset));
    }
    return out;
}

[[nodiscard]] inline size_t utf8_codepoint_count(std::string_view text) noexcept {
    size_t count = 0u;
    size_t offset = 0u;
    while (offset < text.size()) {
        (void)utf8_decode_next(text, offset);
        ++count;
    }
    return count;
}

// Returns the byte offset of the previous codepoint boundary strictly before `cursor`.
[[nodiscard]] inline size_t utf8_prev_boundary(std::string_view text, size_t cursor) noexcept {
    if (cursor == 0u) return 0u;
    if (cursor > text.size()) cursor = text.size();
    size_t prev = 0u;
    size_t off = 0u;
    while (off < cursor) {
        prev = off;
        (void)utf8_decode_next(text, off);
    }
    return prev;
}

// Returns the byte offset of the next codepoint boundary strictly after `cursor`.
[[nodiscard]] inline size_t utf8_next_boundary(std::string_view text, size_t cursor) noexcept {
    if (cursor >= text.size()) return text.size();
    size_t off = cursor;
    (void)utf8_decode_next(text, off);
    return off;
}

// Safely deletes the last UTF-8 codepoint from a string (returns true if one was removed).
inline bool utf8_pop_last_codepoint(std::string& text) noexcept {
    if (text.empty()) return false;
    const size_t prev = utf8_prev_boundary(text, text.size());
    text.erase(prev);
    return true;
}

// Unicode range predicates
[[nodiscard]] inline constexpr bool is_ascii_printable(uint32_t cp) noexcept {
    return cp >= 0x0020u && cp <= 0x007Eu;
}

[[nodiscard]] inline constexpr bool is_hangul_syllable(uint32_t cp) noexcept {
    return cp >= 0xAC00u && cp <= 0xD7A3u;
}

[[nodiscard]] inline constexpr bool is_hangul_jamo(uint32_t cp) noexcept {
    return (cp >= 0x1100u && cp <= 0x11FFu)
        || (cp >= 0x3130u && cp <= 0x318Fu);
}

[[nodiscard]] inline constexpr bool is_hangul_breakable(uint32_t cp) noexcept {
    return is_hangul_syllable(cp) || is_hangul_jamo(cp);
}

[[nodiscard]] inline constexpr bool is_whitespace(uint32_t cp) noexcept {
    return cp == 0x0020u || cp == 0x0009u || cp == 0x3000u;
}

} // namespace ae::ui
