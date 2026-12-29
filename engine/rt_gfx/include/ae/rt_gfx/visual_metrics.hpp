#pragma once

#include <cstdint>
#include <string>
#include <vector>

namespace ae::rt_gfx {

struct RegionStats {
    double meanR = 0.0;
    double meanG = 0.0;
    double meanB = 0.0;
    double meanLuma = 0.0;
    double warmthRB = 0.0;   // meanR - meanB (>0 warm amber, <0 cool blue)
    double p05Luma = 0.0;
    double p95Luma = 0.0;
    double dynamicRange = 0.0;
};

struct VisualMetrics {
    uint32_t width = 0;
    uint32_t height = 0;
    uint64_t nanOrInfCount = 0;
    RegionStats full;
    RegionStats leftHalf;
    RegionStats rightHalf;
    RegionStats topHalf;
    RegionStats bottomHalf;
    std::string sha256Hex;
};

VisualMetrics analyzeRgba8(const uint8_t* rgba, uint32_t width, uint32_t height, uint64_t gpuNanOrInfCount = 0);
VisualMetrics analyzeHdrFloat(const float* rgbaFloat, uint32_t width, uint32_t height);
std::string sha256Hex(const uint8_t* data, size_t len);
bool writePngRgba8(const std::string& path, const uint8_t* rgba, uint32_t width, uint32_t height);

} // namespace ae::rt_gfx
