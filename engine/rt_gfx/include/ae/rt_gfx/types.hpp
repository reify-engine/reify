#pragma once

#include <cmath>
#include <cstdint>
#include <string>
#include <vector>

namespace ae::rt_gfx {

struct Vec2 {
    float x = 0.0f, y = 0.0f;
    constexpr Vec2() = default;
    constexpr Vec2(float x_, float y_) : x(x_), y(y_) {}
    Vec2 operator+(const Vec2& o) const { return {x + o.x, y + o.y}; }
    Vec2 operator-(const Vec2& o) const { return {x - o.x, y - o.y}; }
    Vec2 operator*(float s) const { return {x * s, y * s}; }
};

struct Vec3 {
    float x = 0.0f, y = 0.0f, z = 0.0f;
    constexpr Vec3() = default;
    constexpr Vec3(float v) : x(v), y(v), z(v) {}
    constexpr Vec3(float x_, float y_, float z_) : x(x_), y(y_), z(z_) {}
    Vec3 operator+(const Vec3& o) const { return {x + o.x, y + o.y, z + o.z}; }
    Vec3 operator-(const Vec3& o) const { return {x - o.x, y - o.y, z - o.z}; }
    Vec3 operator-() const { return {-x, -y, -z}; }
    Vec3 operator*(float s) const { return {x * s, y * s, z * s}; }
    Vec3 operator*(const Vec3& o) const { return {x * o.x, y * o.y, z * o.z}; }
    Vec3 operator/(float s) const { return {x / s, y / s, z / s}; }
    Vec3& operator+=(const Vec3& o) { x += o.x; y += o.y; z += o.z; return *this; }
};

inline Vec3 operator*(float s, const Vec3& v) { return v * s; }
inline float dot(const Vec3& a, const Vec3& b) { return a.x * b.x + a.y * b.y + a.z * b.z; }
inline Vec3 cross(const Vec3& a, const Vec3& b) {
    return {a.y * b.z - a.z * b.y, a.z * b.x - a.x * b.z, a.x * b.y - a.y * b.x};
}
inline float length(const Vec3& v) { return std::sqrt(dot(v, v)); }
inline Vec3 normalize(const Vec3& v) {
    float l = length(v);
    return l > 1e-7f ? v / l : Vec3{0.0f, 1.0f, 0.0f};
}
inline Vec3 lerp(const Vec3& a, const Vec3& b, float t) { return a + (b - a) * t; }

struct Vec4 {
    float x = 0.0f, y = 0.0f, z = 0.0f, w = 0.0f;
    constexpr Vec4() = default;
    constexpr Vec4(float x_, float y_, float z_, float w_) : x(x_), y(y_), z(z_), w(w_) {}
    constexpr Vec4(const Vec3& v, float w_) : x(v.x), y(v.y), z(v.z), w(w_) {}
};

// Engine-neutral physical surface transport classes (shared with GLSL)
enum SurfaceClass : uint32_t {
    SURFACE_OPAQUE       = 0,
    SURFACE_EMISSIVE     = 1,
    SURFACE_TRANSMISSIVE = 2,
    SURFACE_LIQUID       = 3
};

// Engine-neutral procedural micro-surface pattern modes (data-driven via PbrMaterialDesc)
enum ProceduralPattern : uint32_t {
    PATTERN_NONE           = 0,
    PATTERN_PANEL_GRAIN    = 1,
    PATTERN_WET_CRACKS     = 2,
    PATTERN_DRIFT_SPARKLE  = 3,
    PATTERN_CORRUGATED     = 4,
    PATTERN_BRUSHED_METAL  = 5,
    PATTERN_DIAGONAL_BAND  = 6,
    PATTERN_PERFORATED     = 7,
    PATTERN_LINEAR_GRAIN   = 8,
    PATTERN_STRATA_ROCK    = 9,
    PATTERN_GRID_TILE      = 10,
    PATTERN_WOVEN_CHECK    = 11,
    PATTERN_WOVEN_BORDER   = 12,
    PATTERN_MICRO_WEAVE    = 13,
    PATTERN_ORGANIC_VEIN   = 14,
    PATTERN_FOIL_BANDS     = 15,
    PATTERN_RIPPLE_LIQUID  = 16,
    PATTERN_WEATHERED_COAT = 17
};

static constexpr uint32_t kMaxMaterials = 64;
static constexpr uint32_t kMaxLights    = 128;
static constexpr uint32_t kMaxZones     = 32;
static constexpr uint32_t kMaxViews     = 2;

enum MaterialFlags : uint32_t {
    MAT_FLAG_NONE         = 0u,
    MAT_FLAG_DOUBLE_SIDED = 1u << 0,
    MAT_FLAG_ALPHA_MASK   = 1u << 1,
    MAT_FLAG_UNLIT        = 1u << 2
};

// Data-driven PBR material descriptor uploaded via SSBO (std430: 80 bytes)
struct alignas(16) PbrMaterialDesc {
    float baseColor[4]      = {1.0f, 1.0f, 1.0f, 1.0f}; // rgb tint multiplier, a=reserved
    float secondaryColor[4] = {0.2f, 0.2f, 0.2f, 0.8f}; // rgb secondary/absorption/pattern tint, a=shadowTransmittance
    float pbrParams[4]      = {0.55f, 0.0f, 1.333f, 0.0f}; // x=roughness, y=metallic, z=ior, w=emissiveScale
    float patternParams[4]  = {1.0f, 0.02f, 0.5f, 0.0f};   // x=scale, y=bumpStrength, z=detailMix, w=aux
    uint32_t surfaceClass   = SURFACE_OPAQUE;
    uint32_t pattern        = PATTERN_NONE;
    uint32_t flags          = 0;
    uint32_t pad0           = 0;
};
static_assert(sizeof(PbrMaterialDesc) == 80);

inline std::vector<PbrMaterialDesc> defaultMaterialTable() {
    std::vector<PbrMaterialDesc> tbl(4);
    tbl[0].surfaceClass = SURFACE_OPAQUE;
    tbl[0].pattern = PATTERN_NONE;
    tbl[1].surfaceClass = SURFACE_EMISSIVE;
    tbl[1].pbrParams[0] = 0.12f;
    tbl[1].pbrParams[3] = 1.0f;
    tbl[2].surfaceClass = SURFACE_TRANSMISSIVE;
    tbl[2].secondaryColor[3] = 0.78f;
    tbl[2].pbrParams[0] = 0.03f;
    tbl[2].pbrParams[2] = 1.50f;
    tbl[3].surfaceClass = SURFACE_LIQUID;
    tbl[3].pattern = PATTERN_RIPPLE_LIQUID;
    tbl[3].secondaryColor[3] = 0.85f;
    tbl[3].pbrParams[0] = 0.072f;
    tbl[3].pbrParams[2] = 1.333f;
    return tbl;
}

// GPU Vertex layout (std430 aligned: 64 bytes)
struct alignas(16) Vertex {
    float pos[3];
    float u;
    float norm[3];
    float v;
    float color[4];      // rgb tint/albedo override (or emissive color), a = emissive intensity or pattern seed
    uint32_t matId;
    float roughScale;    // multiplier / roughness override (>0)
    float metalScale;    // metallic override (>=0, <0 means use material default)
    float auxParam;      // extra procedural param
};
static_assert(sizeof(Vertex) == 64);

struct MeshData {
    std::vector<Vertex> vertices;
    std::vector<uint32_t> indices;

    void clear() {
        vertices.clear();
        indices.clear();
    }
    uint32_t triCount() const { return static_cast<uint32_t>(indices.size() / 3); }
};

enum LightType : uint32_t {
    LIGHT_POINT       = 0,
    LIGHT_SPOT        = 1,
    LIGHT_AREA_RECT   = 2,
    LIGHT_DIRECTIONAL = 3
};

// GPU Light struct (std430: 80 bytes)
struct alignas(16) Light {
    float pos[3];        // world pos (or direction for directional)
    float radius;        // physical source radius for soft RT shadows
    float dir[3];        // normalized spotlight / area normal / dir
    float range;         // max attenuation range
    float color[3];      // linear HDR radiance
    float intensity;     // multiplier
    float cosInner;      // spot inner cone cos
    float cosOuter;      // spot outer cone cos
    uint32_t type;       // LightType
    float volumetric;    // >0 enables 3D RT volumetric cone/halo scattering
    float areaSize[2];   // half-extents for area light
    float pad[2];
};
static_assert(sizeof(Light) == 80);

// 3D Volumetric Fog / Mist / Vapor Zone (std430: 64 bytes)
struct alignas(16) VolumeZone {
    float boxMin[3];
    float density;       // extinction/scattering density
    float boxMax[3];
    float noiseScale;    // 3D FBM spatial frequency
    float scatterColor[3];
    float heightFalloff; // vertical fade rate
    float flowDir[3];    // animated drift velocity
    uint32_t style;      // 0 = low ground haze, 1 = rising vapor wisps, 2 = drifting particulate haze
};
static_assert(sizeof(VolumeZone) == 64);

struct Camera {
    Vec3 position{16.0f, 15.0f, 16.0f};
    Vec3 target{0.0f, 1.0f, 0.0f};
    Vec3 up{0.0f, 1.0f, 0.0f};
    float fovDeg = 26.0f;
    float orthoSize = 0.0f; // >0 enables orthographic-like narrow projection blending
    float zNear = 0.01f;
    float zFar = 1000.0f;
};

// Data-driven Scene Environment / Atmosphere settings (zero hardcoded game art defaults)
struct Environment {
    Vec3 skyZenith{0.03f, 0.05f, 0.09f};
    Vec3 skyHorizon{0.08f, 0.12f, 0.18f};
    Vec3 ambientColor{0.04f, 0.06f, 0.09f};
    Vec3 fogColor{0.09f, 0.13f, 0.19f};
    float fogDensity = 0.0f;
    float exposure = 1.0f;
    float bloomStrength = 0.25f;
    float bloomThreshold = 1.05f;
    float creaseStrength = 0.0f;
    float particleIntensity = 0.0f; // >0 renders 3D drifting atmospheric streaks
    float vignetteStrength = 0.0f;
    float liquidRefHeight = -100.0f;
    Vec3 liquidAbsorbColor{1.15f, 0.24f, 0.26f};
    Vec3 liquidScatterColor{0.06f, 0.44f, 0.46f};
    Vec3 liquidCausticColor{0.22f, 0.96f, 0.90f};
    Vec3 particleColor{0.76f, 0.85f, 0.96f};
};

struct RenderQuality {
    uint32_t width = 1920;
    uint32_t height = 1080;
    uint32_t giRaysPerPixel = 12;
    uint32_t shadowSamples = 4;
    uint32_t volSteps = 32;
    uint32_t denoisePasses = 4;
    uint32_t aaSamples = 2;         // 1 = 1spp, 2 = 2x rotated AA, 4 = 2x2 stratified AA
};

// Viewport description (supports single full-frame OR 2-viewport split rendering)
struct SceneView {
    Camera camera;
    Environment env;
    std::vector<Light> lights;
    std::vector<VolumeZone> volumes;
    float timeSec = 0.0f;
    uint32_t frameIndex = 0;
    // Normalized viewport rectangle [x0, y0, x1, y1] in [0, 1]
    float vpMinX = 0.0f, vpMinY = 0.0f, vpMaxX = 1.0f, vpMaxY = 1.0f;
    // When true, camera projection uses full frame [0..1] and vpRect acts purely as a pixel scissor clip
    bool scissorOnly = false;
    // Temporal SVGF + Reprojection TAA controls (resetHistory=true on scene cuts or stills)
    bool enableTemporal = false;
    bool resetHistory = true;
    // Optional world clip plane (dot(pos, clipPlane.xyz) + clipPlane.w < 0 discarded)
    Vec4 clipPlane{0.0f, 0.0f, 0.0f, 1e6f};
};

struct FrameTiming {
    double gpuTotalMs = 0.0;
    double gbufferMs = 0.0;
    double giTraceMs = 0.0;
    double denoiseMs = 0.0;
    double shadeVolMs = 0.0;
    double postMs = 0.0;
    uint64_t vramAllocatedBytes = 0;
    uint32_t nanInfCount = 0;
};

} // namespace ae::rt_gfx
