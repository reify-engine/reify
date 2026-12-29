#pragma once
// ae/ui/ksx1001.hpp — Canonical KS X 1001 (2,350 Wansung Hangul Syllables) & Default UI Codepoint Sets

#include <cstddef>
#include <cstdint>
#include <span>
#include <vector>

namespace ae::ui {

inline constexpr size_t kKsx1001HangulCount = 2350u;

// Sorted ascending list of all 2,350 KS X 1001 Hangul syllables (U+AC00..U+D79D).
[[nodiscard]] std::span<const uint32_t> ksx1001_hangul_codepoints() noexcept;

// Returns true iff `cp` is one of the 2,350 KS X 1001 Hangul syllables.
[[nodiscard]] bool is_ksx1001_hangul(uint32_t cp) noexcept;

// Canonical default Korean UI codepoint set (sorted, deduplicated):
//   - ASCII printable (U+0020..U+007E): 95 codepoints
//   - Hangul Compatibility Jamo (U+3131..U+3163): 51 codepoints (for IME composition)
//   - Common punctuation & UI symbols (U+00B7, U+2014..U+2015, U+2018..U+201D, U+2022, U+2026, U+2190..U+2193, U+25A0..U+25A1, U+25B6, U+25CF, U+2605, U+3000): 19 codepoints
//   - KS X 1001 Hangul Syllables: 2,350 codepoints
// Total: 2,515 codepoints.
[[nodiscard]] std::vector<uint32_t> default_korean_ui_codepoints();

// Builds an explicit sorted, deduplicated codepoint list combining default_korean_ui_codepoints()
// with any additional requested codepoints (e.g., on-demand non-KSX1001 U+AC00..U+D7A3 syllables).
[[nodiscard]] std::vector<uint32_t> merge_codepoints(
    std::span<const uint32_t> base,
    std::span<const uint32_t> extra
);

} // namespace ae::ui
