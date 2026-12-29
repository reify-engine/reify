#pragma once
// src/cli/scan_gpu_radar.hpp — Internal Wave 3 C14 Tier-B Selective Microburst GPU Radar.
// Implemented purely inside `verify` using public `T1VulkanDevice`, `T1Renderer`,
// `InspectCapture`, and `ae::shade::ShaderHotReloader::compile_glsl` (ZERO edits to `gfx`).

#include "ae/verify/anomaly_scanner.hpp"

#include <cstdint>
#include <string>
#include <vector>

namespace ae::verify {

struct ScanGpuOptions {
    std::string           argv0;
    std::string           assets_manifest_path;
    std::string           shader_spv_dir;
    std::string           shader_src_dir;
    std::string           font_path;
    uint32_t              width           = 640u;
    uint32_t              height          = 360u;
    uint32_t              gpu_stride      = 15u;   // 0 = only suspect + explicit ticks
    uint32_t              max_gpu_bursts  = 64u;
    uint32_t              max_instances   = 2048u;
    bool                  validate_vulkan = false;
    std::vector<uint64_t> explicit_gpu_ticks;
};

// Runs Tier-B selective microburst GPU radar over [t-1, t, t+1] anchor triples,
// appends GPU anomalies (`z_fighting`, `skin_vertex_explosion`, `render_nan_or_flicker`)
// into `io_summary`, and collects visual `[t-1, t, t+1]` crops into `io_clips`.
bool runTemporalScanGpuMicrobursts(const GamePlugin& plugin,
                                   const InputTapeV3Data* optional_tape,
                                   const ScanCpuOptions& cpu_opts,
                                   const ScanGpuOptions& gpu_opts,
                                   ScanSummary& io_summary,
                                   std::vector<ScanVisualClip>& io_clips);

} // namespace ae::verify
