#pragma once

#include "ae/rt_gfx/types.hpp"
#include <cstdint>
#include <functional>
#include <memory>
#include <string>
#include <vector>

#ifndef AE_RT_GFX_SHADER_DIR
#define AE_RT_GFX_SHADER_DIR "shaders/rt_gfx/spv"
#endif

namespace ae::rt_gfx {

struct GpuInfo {
    std::string deviceName;
    uint32_t apiMajor = 0;
    uint32_t apiMinor = 0;
    uint32_t apiPatch = 0;
    bool hardwareRayQuery = false;
    uint64_t totalVramBytes = 0;
};

class Renderer {
public:
    Renderer();
    ~Renderer();
    Renderer(const Renderer&) = delete;
    Renderer& operator=(const Renderer&) = delete;

    void initialize(const RenderQuality& quality, const std::string& shaderDir = AE_RT_GFX_SHADER_DIR);
    void resize(const RenderQuality& quality);
    void shutdown();

    // Upload static + dynamic triangle mesh and build Vulkan BLAS + TLAS
    void uploadSceneMesh(const MeshData& mesh);

    // Upload data-driven PBR material table (up to kMaxMaterials entries)
    void uploadMaterialTable(const std::vector<PbrMaterialDesc>& materials);

    // Explicitly invalidate Temporal SVGF + TAA history buffers (e.g. across cuts or determinism replays)
    void resetTemporalHistory();

    // Render 1 or 2 SceneViews followed by bloom and ACES filmic tonemap.
    // Outputs RGBA8 pixels into outRgba (size = width * height * 4) and fills GPU timing.
    void renderFrame(const std::vector<SceneView>& views,
                     std::vector<uint8_t>& outRgba,
                     FrameTiming& outTiming);

    using ErrorCallback = std::function<void(const std::string&)>;
    void setErrorCallback(ErrorCallback cb);
    const std::string& lastError() const;

    GpuInfo gpuInfo() const;
    uint32_t uploadedTriCount() const;

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

} // namespace ae::rt_gfx
