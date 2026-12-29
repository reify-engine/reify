#pragma once
// ae::scene::GroundField — Generalized deterministic multi-layer surface query contract
// (`query_surface`) with a thin 2.5D heightfield adapter (`sample_ground`).
// Supports stacked multi-floor structures (e.g., Level 0..3 / Floor 0..3), flat decks, slopes, stairs,
// metal grating, snow, and mud using ae::core::det_math only (0 libm calls).

#include "ae/scene/scene_abi.h"
#include <cstdint>
#include <vector>

namespace ae::scene {

using GroundSample = AeGroundSample;

struct GroundZone {
    float z_min = -100.0f;
    float z_max =  100.0f;
    float x_min = -100.0f;
    float x_max =  100.0f;
    uint32_t surface_kind = AE_SURFACE_FLAT;
    uint32_t support_id = 1u;
    uint32_t layer_index = 0u;
    float base_height = 0.0f;
    float end_height = 0.0f;
    float step_rise_m = 0.14f;
    float step_run_m = 0.45f;
    float ripple_amp_m = 0.0f;
    float ripple_freq = 0.0f;
    float snow_or_mud_sink_m = 0.0f;
    float friction = 0.90f;
};

class GroundField {
public:
    GroundField();

    // Default multi-terrain 2.5D course: flat -> slope -> stairs -> metal grate -> packed snow field
    static GroundField makeStandardCourse();

    // Multi-layer stacked structure (e.g., Level 0..3 / Floor 0..3 subterranean levels) for query_surface verification
    static GroundField makeMultiFloorStructure(uint32_t floor_count = 4u, float floor_spacing_m = 3.5f);

    void clearZones();
    void addZone(const GroundZone& zone);
    void addSurfaceLayer(uint32_t support_id, uint32_t layer_index,
                         float x_min, float x_max, float z_min, float z_max,
                         float elevation_y, uint32_t surface_kind = AE_SURFACE_FLAT,
                         float friction = 0.90f, float sink_m = 0.0f);

    // Generalized multi-layer surface ray query:
    // Casts ray origin + t * norm(dir) for t in [0, max_dist], returning up to max_hits
    // intersections sorted ascending by hit distance.
    [[nodiscard]] uint32_t query_surface(
        const float origin[3],
        const float dir[3],
        float max_dist,
        AeSurfaceHit* out_hits,
        uint32_t max_hits) const noexcept;

    // Thin 2.5D heightfield adapter over query_surface / top-layer zone evaluation
    [[nodiscard]] GroundSample sample_ground(float x, float z) const noexcept;
    [[nodiscard]] float sample_height_only(float x, float z) const noexcept;

    [[nodiscard]] static const char* surfaceKindName(uint32_t kind) noexcept;

private:
    std::vector<GroundZone> zones_;

    [[nodiscard]] float evalZoneHeight(const GroundZone& z, float x, float pz) const noexcept;
    void evalZoneNormal(const GroundZone& z, float x, float pz, float out_n[3]) const noexcept;
    [[nodiscard]] const GroundZone* findZone(float x, float z) const noexcept;
};

} // namespace ae::scene
