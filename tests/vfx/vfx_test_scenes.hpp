#pragma once
// tests/vfx/vfx_test_scenes.hpp — Reusable 3D scenes & metrics helpers for Wave 4 C22 VFX verification

#include "ae/vfx/vfx_sim.hpp"
#include "ae/vfx/vfx_types.hpp"

#if defined(AE_VFX_HAS_VULKAN)
#include "ae/gfx/t1_renderer.hpp"
#include "ae/gfx/t1_types.hpp"
#elif defined(AE_VFX_HAS_METAL)
#include "ae/gfx/t1_metal.hpp"
#include "ae/gfx/t1_types.hpp"
#endif

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <vector>

namespace ae::vfx::test_scenes {

struct ImageDiffMetrics {
    double mae_u8  = 0.0; // Mean absolute error in [0..255]
    double psnr_db = 99.0;
    uint8_t max_diff = 0u;
};

inline ImageDiffMetrics compute_rgb_diff(const std::vector<uint8_t>& a, const std::vector<uint8_t>& b) {
    ImageDiffMetrics m{};
    const size_t n = std::min(a.size(), b.size()) / 4u;
    if (n == 0u) return m;
    double sum_abs = 0.0;
    double sum_sq  = 0.0;
    for (size_t i = 0u; i < n; ++i) {
        for (int c = 0; c < 3; ++c) {
            const int d = std::abs(static_cast<int>(a[i * 4u + c]) - static_cast<int>(b[i * 4u + c]));
            if (d > static_cast<int>(m.max_diff)) m.max_diff = static_cast<uint8_t>(d);
            sum_abs += static_cast<double>(d);
            sum_sq  += static_cast<double>(d * d);
        }
    }
    const double total = static_cast<double>(n) * 3.0;
    m.mae_u8 = sum_abs / total;
    const double mse = sum_sq / total;
    m.psnr_db = (mse <= 1e-12) ? 99.0 : (10.0 * std::log10((255.0 * 255.0) / mse));
    return m;
}

#if defined(AE_VFX_HAS_VULKAN) || defined(AE_VFX_HAS_METAL)

template <typename RendererT>
inline uint32_t register_box_mesh(RendererT& t1, float hx, float hy, float hz, uint32_t mat_id = 0u) {
    using ae::gfx::ReifyVertex;
    std::vector<ReifyVertex> verts;
    std::vector<uint32_t>    idx;
    struct Face { float n[3]; float t[3]; float p[4][3]; };
    const Face faces[6] = {
        {{ 0, 1, 0}, {1,0,0}, {{-hx, hy,-hz}, {-hx, hy, hz}, { hx, hy, hz}, { hx, hy,-hz}}},
        {{ 0,-1, 0}, {1,0,0}, {{-hx,-hy, hz}, {-hx,-hy,-hz}, { hx,-hy,-hz}, { hx,-hy, hz}}},
        {{ 0, 0, 1}, {1,0,0}, {{-hx,-hy, hz}, { hx,-hy, hz}, { hx, hy, hz}, {-hx, hy, hz}}},
        {{ 0, 0,-1}, {-1,0,0},{{ hx,-hy,-hz}, {-hx,-hy,-hz}, {-hx, hy,-hz}, { hx, hy,-hz}}},
        {{ 1, 0, 0}, {0,0,-1},{{ hx,-hy, hz}, { hx,-hy,-hz}, { hx, hy,-hz}, { hx, hy, hz}}},
        {{-1, 0, 0}, {0,0,1}, {{-hx,-hy,-hz}, {-hx,-hy, hz}, {-hx, hy, hz}, {-hx, hy,-hz}}},
    };
    const float uvs[4][2] = {{0,0}, {1,0}, {1,1}, {0,1}};
    for (int f = 0; f < 6; ++f) {
        const uint32_t base = static_cast<uint32_t>(verts.size());
        for (int k = 0; k < 4; ++k) {
            ReifyVertex v{};
            v.pos[0] = faces[f].p[k][0]; v.pos[1] = faces[f].p[k][1]; v.pos[2] = faces[f].p[k][2];
            v.u = uvs[k][0]; v.v = uvs[k][1];
            v.norm[0] = faces[f].n[0]; v.norm[1] = faces[f].n[1]; v.norm[2] = faces[f].n[2];
            v.tangent[0] = faces[f].t[0]; v.tangent[1] = faces[f].t[1]; v.tangent[2] = faces[f].t[2]; v.tangent[3] = 1.0f;
            v.material_index = mat_id;
            verts.push_back(v);
        }
        idx.push_back(base + 0); idx.push_back(base + 1); idx.push_back(base + 2);
        idx.push_back(base + 0); idx.push_back(base + 2); idx.push_back(base + 3);
    }
    return t1.register_static_mesh(verts.data(), static_cast<uint32_t>(verts.size()),
                                   idx.data(), static_cast<uint32_t>(idx.size()));
}

template <typename RendererT>
inline uint32_t register_ramp_mesh(RendererT& t1, float w, float h, float len, uint32_t mat_id = 0u) {
    using ae::gfx::ReifyVertex;
    std::vector<ReifyVertex> verts;
    std::vector<uint32_t>    idx;
    const float hw = w * 0.5f;
    const float hl = len * 0.5f;
    // Sloped top from z=+hl (y=0) up to z=-hl (y=h)
    const float ny = len;
    const float nz = h;
    const float nl = std::sqrt(ny * ny + nz * nz);
    auto push_quad = [&](const float p0[3], const float p1[3], const float p2[3], const float p3[3],
                         const float n[3]) {
        const uint32_t b = static_cast<uint32_t>(verts.size());
        const float* ps[4] = {p0, p1, p2, p3};
        const float uv[4][2] = {{0,0},{1,0},{1,1},{0,1}};
        for (int k = 0; k < 4; ++k) {
            ReifyVertex v{};
            v.pos[0]=ps[k][0]; v.pos[1]=ps[k][1]; v.pos[2]=ps[k][2];
            v.norm[0]=n[0]; v.norm[1]=n[1]; v.norm[2]=n[2];
            v.u=uv[k][0]; v.v=uv[k][1];
            v.material_index = mat_id;
            verts.push_back(v);
        }
        idx.push_back(b+0); idx.push_back(b+1); idx.push_back(b+2);
        idx.push_back(b+0); idx.push_back(b+2); idx.push_back(b+3);
    };
    const float a[3]={-hw, 0, hl}, b[3]={hw, 0, hl}, c[3]={hw, h, -hl}, d[3]={-hw, h, -hl};
    const float e[3]={-hw, 0,-hl}, f[3]={hw, 0,-hl};
    const float ns[3]={0, ny/nl, nz/nl};
    const float nb[3]={0, 0, -1};
    push_quad(a, b, c, d, ns); // sloped top
    push_quad(f, e, d, c, nb); // back face
    // Side triangles
    auto push_tri = [&](const float p0[3], const float p1[3], const float p2[3], const float n[3]) {
        const uint32_t base = static_cast<uint32_t>(verts.size());
        const float* ps[3] = {p0, p1, p2};
        for (int k = 0; k < 3; ++k) {
            ReifyVertex v{};
            v.pos[0]=ps[k][0]; v.pos[1]=ps[k][1]; v.pos[2]=ps[k][2];
            v.norm[0]=n[0]; v.norm[1]=n[1]; v.norm[2]=n[2];
            v.material_index = mat_id;
            verts.push_back(v);
        }
        idx.push_back(base); idx.push_back(base+1); idx.push_back(base+2);
    };
    const float nlx[3]={-1,0,0}, nrx[3]={1,0,0};
    push_tri(e, a, d, nlx);
    push_tri(b, f, c, nrx);
    return t1.register_static_mesh(verts.data(), static_cast<uint32_t>(verts.size()),
                                   idx.data(), static_cast<uint32_t>(idx.size()));
}

inline AeFrameInstance3DV3 make_inst(uint32_t mesh_id, uint32_t mat_id, uint32_t inst_id,
                                     float tx, float ty, float tz,
                                     float sx = 1.0f, float sy = 1.0f, float sz = 1.0f) {
    AeFrameInstance3DV3 inst{};
    inst.mesh_id      = mesh_id;
    inst.material_id  = mat_id;
    inst.instance_id  = inst_id;
    inst.flags        = ae::gfx::T1_INST_FLAG_CAST_SHADOW | ae::gfx::T1_INST_FLAG_RECEIVE_SHADOW;
    inst.skin_pose_offset = ae::gfx::T1_INVALID_INDEX;
    inst.transform[0]  = sx; inst.transform[5]  = sy; inst.transform[10] = sz; inst.transform[15] = 1.0f;
    inst.transform[12] = tx; inst.transform[13] = ty; inst.transform[14] = tz;
    std::memcpy(inst.prev_transform, inst.transform, sizeof(inst.transform));
    return inst;
}

inline AeFrameCameraV3 make_camera(float ex, float ey, float ez,
                                   float tx, float ty, float tz,
                                   uint32_t w, uint32_t h, float fov_deg = 48.0f) {
    AeFrameCameraV3 c{};
    c.position[0] = ex; c.position[1] = ey; c.position[2] = ez;
    c.target[0]   = tx; c.target[1]   = ty; c.target[2]   = tz;
    c.up[0] = 0.0f; c.up[1] = 1.0f; c.up[2] = 0.0f;
    c.fov_y_deg   = fov_deg;
    c.aspect      = static_cast<float>(w) / static_cast<float>(h);
    c.z_near      = 0.1f;
    c.z_far       = 120.0f;
    return c;
}

// Visualize trans_packed_id into a distinct high-contrast RGBA8 inset (for Panel 4)
inline void overlay_causal_id_inset(std::vector<uint8_t>& rgb, uint32_t w, uint32_t h,
                                    const std::vector<uint32_t>& trans_id) {
    if (trans_id.size() < static_cast<size_t>(w) * h) return;
    const uint32_t iw = w / 3u;
    const uint32_t ih = h / 3u;
    const uint32_t ox = w - iw - 18u;
    const uint32_t oy = h - ih - 18u;
    // Border
    for (uint32_t y = oy - 3u; y < oy + ih + 3u; ++y) {
        for (uint32_t x = ox - 3u; x < ox + iw + 3u; ++x) {
            if (x < w && y < h) {
                const size_t idx = (static_cast<size_t>(y) * w + x) * 4u;
                rgb[idx+0] = 220u; rgb[idx+1] = 235u; rgb[idx+2] = 255u; rgb[idx+3] = 255u;
            }
        }
    }
    for (uint32_t py = 0u; py < ih; ++py) {
        const uint32_t sy = (py * h) / ih;
        for (uint32_t px = 0u; px < iw; ++px) {
            const uint32_t sx = (px * w) / iw;
            const uint32_t pk = trans_id[static_cast<size_t>(sy) * w + sx];
            const size_t di = (static_cast<size_t>(oy + py) * w + (ox + px)) * 4u;
            if (pk == 0u) {
                rgb[di+0] = 16u; rgb[di+1] = 20u; rgb[di+2] = 30u; rgb[di+3] = 255u;
            } else {
                uint32_t hh = pk * 2654435761u;
                hh ^= hh >> 16u;
                rgb[di+0] = static_cast<uint8_t>(60u + ((hh >>  0u) & 0xBFu));
                rgb[di+1] = static_cast<uint8_t>(60u + ((hh >>  8u) & 0xBFu));
                rgb[di+2] = static_cast<uint8_t>(60u + ((hh >> 16u) & 0xBFu));
                rgb[di+3] = 255u;
            }
        }
    }
}

#endif // AE_VFX_HAS_VULKAN || AE_VFX_HAS_METAL

// Build deterministic 100k-particle + 256-ribbon + 1,024-decal benchmark & cross-arch SHA-256 workload
inline void populate_full_benchmark_world(VfxWorld& world) {
    world.reset(0xC2202026ULL);

    ForceFieldDesc ff{};
    ff.gravity[0]       = 0.0f; ff.gravity[1] = -3.6f; ff.gravity[2] = 0.0f;
    ff.linear_drag      = 0.65f;
    ff.vortex_center[0] = 0.0f; ff.vortex_center[1] = 1.0f; ff.vortex_center[2] = 0.0f;
    ff.vortex_strength  = 7.5f;
    ff.vortex_pull      = 1.2f;
    ff.curl_strength    = 4.2f;
    ff.curl_frequency   = 0.55f;
    ff.curl_scroll_y    = 0.45f;
    ff.floor_y          = 0.02f;
    ff.floor_bounce     = 0.35f;
    ff.enable_floor     = 1u;
    world.particles().set_force_field(ff);

    // 8 emitters totaling exactly 100,000 burst particles (staying alive across 60 ticks)
    const uint32_t bursts[8] = {18000u, 18000u, 16000u, 14000u, 10000u, 8000u, 8000u, 8000u};
    const EmitterShape shapes[4] = {EmitterShape::Sphere, EmitterShape::Cone, EmitterShape::Box, EmitterShape::Point};
    const ParticleStyle styles[5] = {ParticleStyle::Fire, ParticleStyle::Smoke, ParticleStyle::Spark, ParticleStyle::Shockwave, ParticleStyle::MagicGlow};

    for (uint32_t e = 0u; e < 8u; ++e) {
        EmitterDesc ed{};
        ed.entity_id      = 5000u + e;
        ed.seed_salt      = 100u + e * 37u;
        ed.cause_event_id = 900000ULL + e;
        ed.cause_tick     = 1ULL;
        ed.shape          = shapes[e % 4u];
        ed.style          = styles[e % 5u];
        const float ang = static_cast<float>(e) * 0.785398f;
        float sa = 0.0f, ca = 1.0f;
        ae::core::det_sincos(ang, sa, ca);
        ed.position[0]      = ca * 0.8f;
        ed.position[1]      = 0.35f + static_cast<float>(e % 3u) * 0.25f;
        ed.position[2]      = sa * 0.8f;
        ed.direction[0]     = ca * 0.25f;
        ed.direction[1]     = 1.0f;
        ed.direction[2]     = sa * 0.25f;
        ed.shape_extents[0] = 0.45f;
        ed.shape_extents[1] = 0.65f;
        ed.shape_extents[2] = 0.45f;
        ed.speed_min        = 1.5f;
        ed.speed_max        = 5.8f;
        ed.lifetime_min     = 2.2f;
        ed.lifetime_max     = 3.4f;
        ed.size_scale       = (ed.style == ParticleStyle::Spark) ? 0.35f : 0.62f;
        ed.soft_radius_m    = 0.45f;
        ed.burst_count      = bursts[e];
        if (ed.style == ParticleStyle::Smoke) {
            ed.curve.stops[0] = {0.00f, 0.55f, 0.38f, 0.28f, 0.48f, 0.14f};
            ed.curve.stops[1] = {0.30f, 0.28f, 0.25f, 0.24f, 0.42f, 0.24f};
            ed.curve.stops[2] = {0.70f, 0.16f, 0.16f, 0.18f, 0.26f, 0.32f};
            ed.curve.stops[3] = {1.00f, 0.10f, 0.10f, 0.12f, 0.00f, 0.40f};
        }
        world.particles().add_emitter(ed);
    }

    // 256 spline ribbons
    for (uint32_t r = 0u; r < 256u; ++r) {
        RibbonDesc rd{};
        rd.entity_id      = 6000u + r;
        rd.cause_event_id = 910000ULL + r;
        rd.cause_tick     = 1ULL;
        rd.lifetime_sec   = 1.6f;
        rd.base_width     = 0.14f;
        rd.subdivisions   = 4u;
        rd.head_rgba[0]   = (r % 2u == 0u) ? 0.35f : 2.6f;
        rd.head_rgba[1]   = (r % 2u == 0u) ? 1.80f : 1.1f;
        rd.head_rgba[2]   = (r % 2u == 0u) ? 2.90f : 0.25f;
        rd.head_rgba[3]   = 0.85f;
        world.ribbons().create_ribbon(rd);
    }

    // 1,024 projected decals across arena floor
    for (uint32_t d = 0u; d < 1024u; ++d) {
        DecalDesc dd{};
        dd.entity_id      = 7000u + d;
        dd.cause_event_id = 920000ULL + d;
        dd.cause_tick     = 1ULL;
        dd.pattern        = static_cast<DecalPattern>(d % 4u);
        const uint32_t gx = d % 32u;
        const uint32_t gz = d / 32u;
        dd.center[0]      = (static_cast<float>(gx) - 15.5f) * 0.55f;
        dd.center[1]      = 0.0f;
        dd.center[2]      = (static_cast<float>(gz) - 15.5f) * 0.55f;
        dd.normal[0]      = 0.0f; dd.normal[1] = 1.0f; dd.normal[2] = 0.0f;
        dd.half_extents[0]= 0.32f; dd.half_extents[1] = 0.25f; dd.half_extents[2] = 0.32f;
        dd.normal_fade_cos= 0.60f;
        dd.lifetime_sec   = 30.0f;
        dd.seed           = 1u + d * 13u;
        if (dd.pattern == DecalPattern::RuneRing) {
            dd.emissive_rgb[0] = 0.3f; dd.emissive_rgb[1] = 1.2f; dd.emissive_rgb[2] = 2.0f;
        }
        world.decals().spawn_decal(dd);
    }
}

inline void advance_benchmark_ribbons(VfxWorld& world, uint32_t tick) {
    const float t = static_cast<float>(tick) * (1.0f / 60.0f);
    for (uint32_t r = 0u; r < 256u; ++r) {
        const float phase = static_cast<float>(r) * 0.095f + t * 3.8f;
        float sp = 0.0f, cp = 1.0f;
        ae::core::det_sincos(phase, sp, cp);
        const float rad = 1.6f + static_cast<float>(r % 16u) * 0.22f;
        const float pos[3] = {
            cp * rad,
            0.6f + static_cast<float>(r / 16u) * 0.14f + 0.35f * sp,
            sp * rad
        };
        const float side[3] = {cp, 0.3f, sp};
        world.ribbons().push_sample(r, pos, side, 1.0f, false);
    }
}

} // namespace ae::vfx::test_scenes
