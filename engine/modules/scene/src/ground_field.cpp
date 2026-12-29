#include "ae/scene/ground_field.hpp"

#include "ae/core/det_math.hpp"
#include <algorithm>

namespace ae::scene {

namespace {

inline float clampf(float v, float lo, float hi) noexcept {
    return (v < lo) ? lo : ((v > hi) ? hi : v);
}

inline float detAbs(float v) noexcept {
    return (v < 0.0f) ? -v : v;
}

inline float smootherstep01(float x) noexcept {
    const float t = clampf(x, 0.0f, 1.0f);
    return t * t * t * (t * (t * 6.0f - 15.0f) + 10.0f);
}

} // namespace

GroundField::GroundField() = default;

GroundField GroundField::makeStandardCourse() {
    GroundField gf;
    gf.clearZones();

    // Zone 0: Flat deck staging area (z in [-10, 0.8])
    GroundZone flat{};
    flat.z_min = -10.0f;
    flat.z_max = 0.8f;
    flat.surface_kind = AE_SURFACE_FLAT;
    flat.support_id = 100u;
    flat.layer_index = 0u;
    flat.base_height = 0.0f;
    flat.end_height = 0.0f;
    flat.friction = 0.95f;
    gf.addZone(flat);

    // Zone 1: Sloped concrete ramp (z in [0.8, 2.4], rises 0.00 -> 0.42 m, grade ~16 deg)
    GroundZone slope{};
    slope.z_min = 0.8f;
    slope.z_max = 2.4f;
    slope.surface_kind = AE_SURFACE_SLOPE;
    slope.support_id = 101u;
    slope.layer_index = 0u;
    slope.base_height = 0.0f;
    slope.end_height = 0.42f;
    slope.ripple_amp_m = 0.010f;
    slope.ripple_freq = 0.90f;
    slope.friction = 0.88f;
    gf.addZone(slope);

    // Zone 2: Stepped stairs (z in [2.4, 3.8], 4 treads of 0.35 m run x 0.10 m rise -> 0.42 -> 0.82 m)
    GroundZone stairs{};
    stairs.z_min = 2.4f;
    stairs.z_max = 3.8f;
    stairs.surface_kind = AE_SURFACE_STAIRS;
    stairs.support_id = 102u;
    stairs.layer_index = 0u;
    stairs.base_height = 0.42f;
    stairs.end_height = 0.82f;
    stairs.step_rise_m = 0.10f;
    stairs.step_run_m = 0.35f;
    stairs.friction = 0.92f;
    gf.addZone(stairs);

    // Zone 3: Elevated metal grating walkway (z in [3.8, 4.6], h = 0.82 m with fine grate ripple)
    GroundZone grate{};
    grate.z_min = 3.8f;
    grate.z_max = 4.6f;
    grate.surface_kind = AE_SURFACE_GRATE;
    grate.support_id = 103u;
    grate.layer_index = 0u;
    grate.base_height = 0.82f;
    grate.end_height = 0.82f;
    grate.ripple_amp_m = 0.003f;
    grate.ripple_freq = 6.0f;
    grate.friction = 0.82f;
    gf.addZone(grate);

    // Zone 4: Packed snow drift field (z in [4.6, 20.0], gentle descent + packed snow sink)
    GroundZone snow{};
    snow.z_min = 4.6f;
    snow.z_max = 20.0f;
    snow.surface_kind = AE_SURFACE_SNOW;
    snow.support_id = 104u;
    snow.layer_index = 0u;
    snow.base_height = 0.82f;
    snow.end_height = 0.72f;
    snow.ripple_amp_m = 0.014f;
    snow.ripple_freq = 0.70f;
    snow.snow_or_mud_sink_m = 0.0006f; // 0.6 mm compacted snow crust impression
    snow.friction = 0.68f;
    gf.addZone(snow);

    return gf;
}

GroundField GroundField::makeMultiFloorStructure(uint32_t floor_count, float floor_spacing_m) {
    GroundField gf;
    gf.clearZones();
    const float spacing = (floor_spacing_m > 0.5f) ? floor_spacing_m : 3.5f;
    for (uint32_t i = 0; i < floor_count; ++i) {
        // Floor 0 at -spacing, Floor 1 at -2*spacing, ..., Floor 3 at -4*spacing
        const float elev = -static_cast<float>(i + 1u) * spacing;
        const uint32_t skind = (i % 2u == 0u) ? AE_SURFACE_FLAT : AE_SURFACE_GRATE;
        gf.addSurfaceLayer(1000u + i + 1u, i + 1u, -50.0f, 50.0f, -50.0f, 50.0f, elev, skind, 0.90f, 0.0f);
    }
    return gf;
}

void GroundField::clearZones() {
    zones_.clear();
}

void GroundField::addZone(const GroundZone& zone) {
    GroundZone z = zone;
    if (z.support_id == 0u) {
        z.support_id = static_cast<uint32_t>(zones_.size()) + 1u;
    }
    zones_.push_back(z);
}

void GroundField::addSurfaceLayer(uint32_t support_id, uint32_t layer_index,
                                  float x_min, float x_max, float z_min, float z_max,
                                  float elevation_y, uint32_t surface_kind,
                                  float friction, float sink_m) {
    GroundZone z{};
    z.x_min = x_min;
    z.x_max = x_max;
    z.z_min = z_min;
    z.z_max = z_max;
    z.surface_kind = surface_kind;
    z.support_id = support_id;
    z.layer_index = layer_index;
    z.base_height = elevation_y;
    z.end_height = elevation_y;
    z.friction = friction;
    z.snow_or_mud_sink_m = sink_m;
    addZone(z);
}

const GroundZone* GroundField::findZone(float x, float z) const noexcept {
    const GroundZone* best = nullptr;
    float best_h = -1e30f;
    for (const auto& zone : zones_) {
        if (x >= zone.x_min && x <= zone.x_max && z >= zone.z_min && z < zone.z_max) {
            const float h = evalZoneHeight(zone, x, z);
            if (!best || h > best_h) {
                best = &zone;
                best_h = h;
            }
        }
    }
    if (best) return best;
    if (!zones_.empty()) {
        if (z < zones_.front().z_min) return &zones_.front();
        return &zones_.back();
    }
    return nullptr;
}

float GroundField::evalZoneHeight(const GroundZone& z, float x, float pz) const noexcept {
    const float span = (z.z_max - z.z_min);
    const float u = (span > 1e-5f) ? clampf((pz - z.z_min) / span, 0.0f, 1.0f) : 0.0f;

    switch (z.surface_kind) {
        case AE_SURFACE_FLAT:
            return z.base_height;

        case AE_SURFACE_SLOPE: {
            const float h = z.base_height + (z.end_height - z.base_height) * smootherstep01(u);
            const float env = smootherstep01(u * 4.0f) * smootherstep01((1.0f - u) * 4.0f);
            const float rip = z.ripple_amp_m * env *
                              ae::core::det_sin(x * z.ripple_freq) *
                              ae::core::det_cos(pz * z.ripple_freq);
            return h + rip;
        }

        case AE_SURFACE_STAIRS: {
            const float local_z = clampf(pz - z.z_min, 0.0f, span);
            const float run = (z.step_run_m > 0.05f) ? z.step_run_m : 0.40f;
            const float idx_f = ae::core::det_floor(local_z / run);
            const float frac = (local_z - idx_f * run) / run;
            const float bevel = smootherstep01(clampf(frac / 0.10f, 0.0f, 1.0f));
            const float step_h = z.base_height + (idx_f + bevel) * z.step_rise_m;
            return (step_h > z.end_height) ? z.end_height : step_h;
        }

        case AE_SURFACE_GRATE: {
            const float env = smootherstep01(u * 6.0f) * smootherstep01((1.0f - u) * 6.0f);
            const float rip = z.ripple_amp_m * env * ae::core::det_sin(x * z.ripple_freq) *
                              ae::core::det_sin(pz * z.ripple_freq);
            return z.base_height + rip;
        }

        case AE_SURFACE_SNOW:
        case AE_SURFACE_MUD: {
            const float h = z.base_height + (z.end_height - z.base_height) * smootherstep01(u);
            const float env = smootherstep01(u * 5.0f);
            const float drift = z.ripple_amp_m * env *
                                ae::core::det_sin(x * z.ripple_freq + 0.35f) *
                                ae::core::det_cos(pz * z.ripple_freq);
            return h + drift;
        }

        default:
            return z.base_height;
    }
}

void GroundField::evalZoneNormal(const GroundZone& zone, float x, float z, float out_n[3]) const noexcept {
    if (zone.surface_kind == AE_SURFACE_STAIRS || zone.surface_kind == AE_SURFACE_FLAT) {
        out_n[0] = 0.0f;
        out_n[1] = 1.0f;
        out_n[2] = 0.0f;
        return;
    }
    const float eps = 0.03f;
    const float hL = evalZoneHeight(zone, x - eps, z);
    const float hR = evalZoneHeight(zone, x + eps, z);
    const float hD = evalZoneHeight(zone, x, z - eps);
    const float hU = evalZoneHeight(zone, x, z + eps);

    const float nx = hL - hR;
    const float ny = 2.0f * eps;
    const float nz = hD - hU;
    const float len_sq = (nx * nx + ny * ny) + nz * nz;
    if (len_sq > 1e-12f) {
        const float inv = 1.0f / ae::core::det_sqrt(len_sq);
        out_n[0] = nx * inv;
        out_n[1] = ny * inv;
        out_n[2] = nz * inv;
    } else {
        out_n[0] = 0.0f;
        out_n[1] = 1.0f;
        out_n[2] = 0.0f;
    }
}

uint32_t GroundField::query_surface(
    const float origin[3],
    const float dir[3],
    float max_dist,
    AeSurfaceHit* out_hits,
    uint32_t max_hits) const noexcept {

    if (!origin || !dir || !out_hits || max_hits == 0u || max_dist <= 0.0f) {
        return 0u;
    }
    const float dl2 = (dir[0] * dir[0] + dir[1] * dir[1]) + dir[2] * dir[2];
    if (dl2 <= 1e-12f) return 0u;
    const float inv_dl = 1.0f / ae::core::det_sqrt(dl2);
    const float dx = dir[0] * inv_dl;
    const float dy = dir[1] * inv_dl;
    const float dz = dir[2] * inv_dl;

    std::vector<AeSurfaceHit> hits;
    hits.reserve(zones_.size());

    for (const auto& zone : zones_) {
        // Solve ray intersection with surface y = evalZoneHeight(zone, ox + t*dx, oz + t*dz)
        // Fast exact solution when horizontal ray component is negligible (vertical support query),
        // and deterministic fixed-point iteration for sloped/angled rays.
        float t = -1.0f;
        if (detAbs(dy) > 1e-6f) {
            const float h0 = evalZoneHeight(zone, origin[0], origin[2]);
            t = (h0 - origin[1]) / dy;
            // Refine 6 iterations for angled rays across sloped/rippled surfaces
            for (int it = 0; it < 6; ++it) {
                if (t < 0.0f || t > max_dist) break;
                const float hx = origin[0] + t * dx;
                const float hz = origin[2] + t * dz;
                const float hy = evalZoneHeight(zone, hx, hz);
                const float f = (origin[1] + t * dy) - hy;
                if (detAbs(f) < 1e-5f) break;
                t -= f / dy;
            }
        }
        if (t < 0.0f || t > max_dist) continue;

        const float hx = origin[0] + t * dx;
        const float hz = origin[2] + t * dz;
        if (hx < zone.x_min || hx > zone.x_max || hz < zone.z_min || hz >= zone.z_max) {
            continue;
        }
        const float hy = evalZoneHeight(zone, hx, hz);
        const float ry = origin[1] + t * dy;
        if (detAbs(ry - hy) > 0.02f) continue;

        AeSurfaceHit hit{};
        hit.hit_pos[0] = hx;
        hit.hit_pos[1] = hy;
        hit.hit_pos[2] = hz;
        hit.distance = t;
        evalZoneNormal(zone, hx, hz, hit.normal);
        hit.support_id = zone.support_id;
        hit.surface_kind = zone.surface_kind;
        hit.sink_m = zone.snow_or_mud_sink_m;
        hit.friction = zone.friction;
        hit.layer_index = zone.layer_index;
        hits.push_back(hit);
    }

    std::sort(hits.begin(), hits.end(), [](const AeSurfaceHit& a, const AeSurfaceHit& b) {
        if (a.distance != b.distance) return a.distance < b.distance;
        return a.support_id < b.support_id;
    });

    const uint32_t out_n = static_cast<uint32_t>(std::min<size_t>(hits.size(), max_hits));
    for (uint32_t i = 0; i < out_n; ++i) {
        out_hits[i] = hits[i];
    }
    return out_n;
}

float GroundField::sample_height_only(float x, float z) const noexcept {
    const GroundZone* zone = findZone(x, z);
    if (!zone) return 0.0f;
    return evalZoneHeight(*zone, x, z);
}

GroundSample GroundField::sample_ground(float x, float z) const noexcept {
    GroundSample s{};
    s.height = 0.0f;
    s.normal[0] = 0.0f;
    s.normal[1] = 1.0f;
    s.normal[2] = 0.0f;
    s.surface_kind = AE_SURFACE_FLAT;
    s.snow_or_mud_sink_m = 0.0f;
    s.friction = 0.90f;
    s.flags = 0u;

    // Thin 2.5D adapter via generalized multi-layer query_surface (top-most surface under +1000m)
    const float origin[3] = {x, 1000.0f, z};
    const float down[3]   = {0.0f, -1.0f, 0.0f};
    AeSurfaceHit top_hit{};
    if (query_surface(origin, down, 2000.0f, &top_hit, 1u) > 0u) {
        s.height = top_hit.hit_pos[1];
        s.normal[0] = top_hit.normal[0];
        s.normal[1] = top_hit.normal[1];
        s.normal[2] = top_hit.normal[2];
        s.surface_kind = top_hit.surface_kind;
        s.snow_or_mud_sink_m = top_hit.sink_m;
        s.friction = top_hit.friction;
        s.flags = (top_hit.sink_m > 0.0f) ? 1u : 0u;
        return s;
    }

    const GroundZone* zone = findZone(x, z);
    if (!zone) return s;

    s.height = evalZoneHeight(*zone, x, z);
    s.surface_kind = zone->surface_kind;
    s.snow_or_mud_sink_m = zone->snow_or_mud_sink_m;
    s.friction = zone->friction;
    s.flags = (zone->snow_or_mud_sink_m > 0.0f) ? 1u : 0u;
    evalZoneNormal(*zone, x, z, s.normal);
    return s;
}

const char* GroundField::surfaceKindName(uint32_t kind) noexcept {
    switch (kind) {
        case AE_SURFACE_FLAT:   return "flat";
        case AE_SURFACE_SLOPE:  return "slope";
        case AE_SURFACE_STAIRS: return "stairs";
        case AE_SURFACE_GRATE:  return "grate";
        case AE_SURFACE_SNOW:   return "snow";
        case AE_SURFACE_MUD:    return "mud";
        default:                return "unknown";
    }
}

} // namespace ae::scene
