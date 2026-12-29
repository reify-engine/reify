#pragma once
// Deterministic High-Resolution (2048x1152) Motion Verification Contact Sheet Rasterizer (C20)
// Pure CPU software 3D capsule/sphere renderer + translucent multi-layer terrain + telemetry plots.
// ZERO GPU, ZERO libm transcendentals, 0-bit identical across x86_64 Clang18 / GCC13 / ARM64.

#include "ae/anim/motion.hpp"

#include <cstdint>
#include <string>
#include <vector>

namespace ae::motion {

struct SheetTerrainBox {
    Vec3  minP{};
    Vec3  maxP{};
    float r = 0.25f, g = 0.34f, b = 0.45f, alpha = 0.35f;
};

struct SheetTerrainRamp {
    Vec3  p0{}, p1{}, p2{}, p3{}; // Top walkable quad corners (CCW)
    float thickness = 0.20f;
    float r = 0.28f, g = 0.42f, b = 0.52f, alpha = 0.40f;
};

struct SheetStrobePose {
    WorldPose64 pose{};
    float       t01   = 0.0f; // Normalized time [0, 1] for time-ramp coloring
    uint8_t     phase = 0u;   // Optional phase tag (0=normal/windup, 1=active, 2=follow-through)
};

struct SheetImpulseCase {
    WorldPose64 neutralPose{};
    WorldPose64 reactedPose{};
    Vec3        contactPoint{};
    Vec3        impulseDir{};
    std::string label;
};

struct MotionSheetData {
    // Panel 1: Multi-layer stairs + 2-floor bridge + 3 archetypes (biped32, quad40, revMech48)
    RigTopology64                 bipedRig{};
    RigTopology64                 quadRig{};
    RigTopology64                 mechRig{};
    std::vector<SheetTerrainBox>  terrainBoxes;
    std::vector<SheetTerrainRamp> terrainRamps;
    std::vector<SheetStrobePose>  bipedStrobes;
    std::vector<SheetStrobePose>  quadStrobes;
    std::vector<SheetStrobePose>  mechStrobes;
    std::vector<std::vector<Vec3>> footTrajectories;

    // Panel 2: Zero-keyframe minimum-jerk strike arc strobe
    std::vector<SheetStrobePose>  strikeStrobes;
    std::vector<Vec3>             strikeArcTrail;
    std::vector<uint8_t>          strikeArcPhases;

    // Panel 3: 4-direction 500 N*s physical impulse reactions
    std::vector<SheetImpulseCase> impulseCases;

    // Panel 4: Real measured telemetry series
    std::vector<float> skateBipedMm;
    std::vector<float> skateQuadMm;
    std::vector<float> skateMechMm;
    std::vector<float> bankMeasuredDeg;
    std::vector<float> bankTheoryDeg;
    std::vector<float> pelvisVertVelMps;
    std::vector<float> hitstopVibMm;

    // Summary metrics for crisp header/footer annotations
    float maxSkateMm      = 0.0f;
    float maxBankErrDeg   = 0.0f;
    float maxC2PopMm      = 0.0f;
    float bench10kMs      = 0.0f; // Side-channel wall-clock timing (never rendered into canonical RGB pixels)
};

// Side-channel metadata returned alongside canonical pixel-hashed sheet rendering (A033)
struct MotionSheetRenderMeta {
    float       bench10kMs                  = 0.0f;
    bool        benchTimingIncludedInPixels = false;
    std::string summaryLine;
};

// Render deterministic 2048x1152 RGB8 image buffer and compute exact FIPS 180-4 SHA-256 hex digest
void renderMotionSheetRgb8(const MotionSheetData& data,
                           std::vector<uint8_t>& outRgb,
                           std::string& outRgbSha256Hex,
                           int width = 2048,
                           int height = 1152);

void renderMotionSheetRgb8(const MotionSheetData& data,
                           std::vector<uint8_t>& outRgb,
                           std::string& outRgbSha256Hex,
                           MotionSheetRenderMeta* outMeta,
                           int width = 2048,
                           int height = 1152);

} // namespace ae::motion
