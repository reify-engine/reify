#pragma once
// engine/modules/core/include/ae/core/ground_pass_encoding.hpp
// Pure deterministic ObjectID -> RGB8 visualization encoding helper.

#include <cstdint>

namespace ae::core {

/// Deterministic ObjectID -> RGB8 hash color (0 -> black background).
inline void encodeObjectIdVisRgb(uint32_t oid, uint8_t& r, uint8_t& g, uint8_t& b) noexcept {
    if (oid == 0u) {
        r = 0u;
        g = 0u;
        b = 0u;
        return;
    }
    const uint32_t h1 = (oid * 2654435761u) & 0xFFu;
    const uint32_t h2 = ((oid * 2246822519u) >> 8) & 0xFFu;
    const uint32_t h3 = ((oid * 3266489917u) >> 16) & 0xFFu;
    r = static_cast<uint8_t>(64u + (h1 * 191u) / 255u);
    g = static_cast<uint8_t>(64u + (h2 * 191u) / 255u);
    b = static_cast<uint8_t>(64u + (h3 * 191u) / 255u);
}

/// Packed 0x00RRGGBB form of encodeObjectIdVisRgb(oid).
inline uint32_t encodeObjectIdVisRgb24(uint32_t oid) noexcept {
    uint8_t r = 0u, g = 0u, b = 0u;
    encodeObjectIdVisRgb(oid, r, g, b);
    return (static_cast<uint32_t>(r) << 16u) |
           (static_cast<uint32_t>(g) << 8u)  |
            static_cast<uint32_t>(b);
}

} // namespace ae::core
