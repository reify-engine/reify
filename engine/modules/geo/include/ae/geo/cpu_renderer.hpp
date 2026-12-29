#pragma once
// Pure-CPU PBR Software Renderer (0% GPU, 0 MB VRAM) for High-Res Visual Inspection Sheets
// Features: Perspective-correct Z-buffered rasterizer, bilinear 2K PBR (Albedo/Normal/ORM/Emissive),
// Cook-Torrance GGX + Fresnel + 3-point studio lighting + ACES filmic tonemap + crisp bitmap HUD text.

#include "ae/geo/qa_gate.hpp"
#include "ae/geo/uv_pbr.hpp"
#include <cstdint>
#include <string>
#include <vector>

namespace ae::geo {

struct Framebuffer {
    int width = 0;
    int height = 0;
    std::vector<uint8_t> rgb;  // sRGB8 (w * h * 3)
    std::vector<float> depth;  // linear view depth

    Framebuffer(int w, int h) : width(w), height(h), rgb(static_cast<size_t>(w) * h * 3, 20), depth(static_cast<size_t>(w) * h, 1e9f) {}

    void clearGradient(uint8_t topR, uint8_t topG, uint8_t topB, uint8_t botR, uint8_t botG, uint8_t botB);
    void blitSubImage(int dstX, int dstY, const Framebuffer& src);
    void blitRgbResized(int dstX, int dstY, int dstW, int dstH, const uint8_t* srcRgb, int srcW, int srcH);
    void drawRectBorder(int x, int y, int w, int h, uint8_t r, uint8_t g, uint8_t b, int thickness = 2);
    void fillRect(int x, int y, int w, int h, uint8_t r, uint8_t g, uint8_t b);
    void drawText(int x, int y, const std::string& text, uint8_t r, uint8_t g, uint8_t b, int scale = 2);
};

struct CameraView {
    Vec3 eye{0, 1.0f, 3.0f};
    Vec3 target{0, 0.9f, 0};
    Vec3 up{0, 1, 0};
    float fovYDeg = 34.0f;
    float exposure = 1.0f;
};

struct RenderDrawable {
    const UvMesh* mesh = nullptr;
    const PbrTextureSet* pbr = nullptr;
    const std::vector<Vec3>* overridePos = nullptr; // Optional posed positions (same size as mesh->positions)
    const std::vector<Vec3>* overrideNrm = nullptr; // Optional posed normals
    Transform worldTransform{};
    bool wireframeOverlay = false;
};

void renderPbrPanel(
    Framebuffer& fb,
    const CameraView& cam,
    const std::vector<RenderDrawable>& drawables,
    bool drawFloorPlane = true,
    int numThreads = 8);

// Helper: deform UvMesh positions/normals using posed welded vertices (via posIds)
void transferPosedToUvMesh(
    const UvMesh& uvMesh,
    const std::vector<Vec3>& weldedPosedPos,
    const std::vector<Vec3>& weldedPosedNrm,
    std::vector<Vec3>& outUvPos,
    std::vector<Vec3>& outUvNrm);

} // namespace ae::geo
