#pragma once
// ae/geo/png_loader.hpp — Zero-Dependency Deterministic RGBA8 PNG Loader & Encoder.
// Pure C++23 RFC 1950/1951 Inflate + RFC 2083 PNG decoder (0 libm calls, 0 libpng/stb_image deps).
// Supports color types 0 (Gray + tRNS), 2 (RGB + tRNS), 3 (Indexed PLTE + tRNS),
// 4 (Gray+Alpha), and 6 (RGBA8/16), bit depths 1/2/4/8/16, all 5 PNG scanline filters,
// and Adam7 interlacing. Preserves full straight-alpha transparency for UI/icon textures.

#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

namespace ae::geo {

struct Rgba8Image {
    uint32_t             width          = 0;
    uint32_t             height         = 0;
    uint32_t             sourceChannels = 0; // Original PNG channel count (1, 2, 3, or 4)
    uint32_t             sourceBitDepth = 0; // Original PNG bit depth (1, 2, 4, 8, or 16)
    std::vector<uint8_t> pixels;             // Row-major RGBA8 (width * height * 4 bytes, straight alpha)
    std::string          error;              // Non-empty diagnostic when ok == false
    bool                 ok             = false;

    [[nodiscard]] bool empty() const noexcept {
        return !ok || width == 0u || height == 0u || pixels.empty();
    }
};

// Decode PNG bytes in memory directly to straight-alpha RGBA8 (100% deterministic).
Rgba8Image decodePngRgba8(const uint8_t* bytes, size_t size);

// Load a PNG file from disk directly to straight-alpha RGBA8 (no .glb workaround required).
Rgba8Image loadPngRgba8(const std::string& filePath);

// Convenience overload writing directly into caller-owned width, height, and RGBA8 pixel vector.
bool loadPngRgba8(const std::string& filePath,
                  uint32_t& outWidth,
                  uint32_t& outHeight,
                  std::vector<uint8_t>& outRgba8,
                  std::string* outError = nullptr);

// Encode straight-alpha RGBA8 pixels to in-memory PNG bytes or write a PNG file.
std::vector<uint8_t> encodePngRgba8(const uint8_t* rgba8, uint32_t width, uint32_t height);
bool writePngRgba8(const std::string& filePath, const uint8_t* rgba8, uint32_t width, uint32_t height);

} // namespace ae::geo
