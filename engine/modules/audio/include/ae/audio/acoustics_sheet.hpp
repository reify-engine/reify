#pragma once
// ae/audio/acoustics_sheet.hpp — Pure C++23 deterministic 2048x1152 acoustic spectrogram,
// waveform, 24-tap early reflection IR, and Schroeder EDC comparison sheet renderer +
// dependency-free bit-exact PNG encoder (0-bit identical across x86_64 Clang/GCC & ARM64).

#include "ae/audio/acoustics.hpp"

#include <array>
#include <cstdint>
#include <string>
#include <vector>

namespace ae::acoustics {

inline constexpr int kAudioSheetWidth  = 2048;
inline constexpr int kAudioSheetHeight = 1152;

struct MaterialImpactPlot {
    std::string        label;
    std::vector<float> mono;
    double             centroid_hz = 0.0;
    float              tc_ms       = 0.0f;
};

struct RoomDecayPlot {
    std::string        label;
    std::vector<float> edc_db;       // downsampled Schroeder EDC (dB, [0 .. -60])
    double             duration_sec  = 2.6;
    double             theory_rt60   = 0.0;
    double             measured_rt60 = 0.0;
    bool               is_outdoor    = false;
    bool               edc_valid     = true;
};

struct AudioSheetData {
    // Panel 1: 4 Material pairs Hertzian contact spectrograms
    std::array<MaterialImpactPlot, 4> impacts;

    // Panel 2: Continuous Stick-Slip velocity sweep (0.2 -> 4.0 m/s) + high-energy debris cascade
    std::vector<float> friction_sweep_mono;
    std::vector<float> debris_cascade_mono;
    uint32_t           debris_grain_count = 0u;

    // Panel 3: 24-tap Image-Source Early Reflections (Small Room vs Large Hall)
    std::string                         small_room_label;
    std::array<EarlyTapInfo, kEarlyTapCount> small_room_taps{};
    std::string                         large_room_label;
    std::array<EarlyTapInfo, kEarlyTapCount> large_room_taps{};

    // Panel 4: Schroeder EDC (Closet, Medium Hall, Cathedral, Outdoor) measured vs Eyring-Sabine theory
    std::array<RoomDecayPlot, 4> rooms;
};

// Renders the 2048x1152 RGB8 acoustic verification sheet (zero wall-clock data -> 0-bit deterministic).
void renderAudioSheetRgb8(const AudioSheetData& data,
                          std::vector<uint8_t>& outRgb,
                          std::string& outRgbSha256Hex);

// Encodes RGB8 pixels into a valid deterministic PNG byte buffer (zero external libs, stored DEFLATE).
void encodeDeterministicPngRgb8(const uint8_t* rgb, int width, int height,
                                std::vector<uint8_t>& outPngBytes,
                                std::string& outPngSha256Hex);

// Writes deterministic PNG bytes to disk.
bool writeDeterministicPngFile(const std::string& path,
                               const std::vector<uint8_t>& pngBytes);

} // namespace ae::acoustics
