// engine/modules/vfx/src/vfx_ribbon_decal.cpp — Wave 4 C22 Spline Ribbons (256) + Projected OBB Decals (4,096)
// Zero libm calls, 0 runtime heap allocations, 1T == 8T 0-bit deterministic.

#include "ae/vfx/vfx_sim.hpp"
#include "ae/core/det_math.hpp"
#include "ae/core/hash.hpp"

#include <algorithm>
#include <cstring>

namespace ae::vfx {

namespace {

inline float clamp01(float x) noexcept {
    if (x < 0.0f) return 0.0f;
    if (x > 1.0f) return 1.0f;
    return x;
}

inline ae::core::Vec3 catmull_rom3(ae::core::Vec3 p0, ae::core::Vec3 p1,
                                   ae::core::Vec3 p2, ae::core::Vec3 p3,
                                   float t) noexcept {
    const float t2 = t * t;
    const float t3 = t2 * t;
    auto eval = [&](float a, float b, float c, float d) noexcept {
        const float c0 = 2.0f * b;
        const float c1 = (-a + c) * t;
        const float c2 = ((2.0f * a - 5.0f * b) + (4.0f * c - d)) * t2;
        const float c3 = ((-a + 3.0f * b) + (-3.0f * c + d)) * t3;
        return 0.5f * ((c0 + c1) + (c2 + c3));
    };
    return {
        eval(p0.x, p1.x, p2.x, p3.x),
        eval(p0.y, p1.y, p2.y, p3.y),
        eval(p0.z, p1.z, p2.z, p3.z)
    };
}

} // namespace

// =========================================================================
// RibbonTrailPool (256 Catmull-Rom Spline Ribbon Trails)
// =========================================================================
RibbonTrailPool::RibbonTrailPool() {
    ribbons_.resize(kMaxRibbons);
    scratch_verts_.resize(static_cast<size_t>(kMaxRibbons) * kMaxVertsPerRibbon);
    scratch_indices_.resize(static_cast<size_t>(kMaxRibbons) * kMaxIndicesPerRibbon);
    gpu_verts_.reserve(static_cast<size_t>(kMaxRibbons) * kMaxVertsPerRibbon);
    gpu_indices_.reserve(static_cast<size_t>(kMaxRibbons) * kMaxIndicesPerRibbon);
    reset();
}

void RibbonTrailPool::reset() {
    ribbon_count_  = 0u;
    total_verts_   = 0u;
    total_indices_ = 0u;
    for (auto& r : ribbons_) {
        r.head   = 0u;
        r.count  = 0u;
        r.active = 0u;
    }
    per_ribbon_vcount_.fill(0u);
    per_ribbon_icount_.fill(0u);
    for (auto& b : per_ribbon_bounds_) b = {0.0f, 0.0f, 0.0f, 0.0f};
    gpu_verts_.clear();
    gpu_indices_.clear();
}

uint32_t RibbonTrailPool::create_ribbon(const RibbonDesc& desc) {
    if (ribbon_count_ >= kMaxRibbons) return 0xFFFFFFFFu;
    const uint32_t id = ribbon_count_++;
    RibbonState& r = ribbons_[id];
    r.desc   = desc;
    if (r.desc.subdivisions < 1u) r.desc.subdivisions = 1u;
    if (r.desc.subdivisions > kRibbonMaxSubdivSteps) r.desc.subdivisions = kRibbonMaxSubdivSteps;
    r.head   = 0u;
    r.count  = 0u;
    r.active = 1u;
    return id;
}

void RibbonTrailPool::update_ribbon_desc(uint32_t ribbon_id, const RibbonDesc& desc) {
    if (ribbon_id >= ribbon_count_) return;
    ribbons_[ribbon_id].desc = desc;
    if (ribbons_[ribbon_id].desc.subdivisions < 1u) ribbons_[ribbon_id].desc.subdivisions = 1u;
    if (ribbons_[ribbon_id].desc.subdivisions > kRibbonMaxSubdivSteps)
        ribbons_[ribbon_id].desc.subdivisions = kRibbonMaxSubdivSteps;
}

void RibbonTrailPool::push_sample(uint32_t ribbon_id,
                                  const float pos[3],
                                  const float side_axis[3],
                                  float width_scale,
                                  bool force_break) noexcept {
    if (ribbon_id >= ribbon_count_) return;
    RibbonState& r = ribbons_[ribbon_id];
    if (r.active == 0u) return;

    bool is_break = force_break;
    if (r.count > 0u && !is_break && r.desc.teleport_break_m > 0.0f) {
        const uint32_t last_idx = (r.head + r.count - 1u) % kRibbonMaxControlPts;
        const ControlPoint& prev = r.ring[last_idx];
        const float dx = pos[0] - prev.pos[0];
        const float dy = pos[1] - prev.pos[1];
        const float dz = pos[2] - prev.pos[2];
        const float dist2 = (dx * dx + dy * dy) + dz * dz;
        const float lim2 = r.desc.teleport_break_m * r.desc.teleport_break_m;
        if (dist2 > lim2) is_break = true;
    }

    uint32_t dst_idx = 0u;
    if (r.count < kRibbonMaxControlPts) {
        dst_idx = (r.head + r.count) % kRibbonMaxControlPts;
        ++r.count;
    } else {
        dst_idx = r.head;
        r.head  = (r.head + 1u) % kRibbonMaxControlPts;
    }

    const ae::core::Vec3 s = ae::core::normalize_safe(
        {side_axis[0], side_axis[1], side_axis[2]}, {1.0f, 0.0f, 0.0f});

    ControlPoint& cp = r.ring[dst_idx];
    cp.pos[0]       = pos[0];
    cp.pos[1]       = pos[1];
    cp.pos[2]       = pos[2];
    cp.side[0]      = s.x;
    cp.side[1]      = s.y;
    cp.side[2]      = s.z;
    cp.width        = r.desc.base_width * (width_scale > 0.0f ? width_scale : 0.0f);
    cp.age          = 0.0f;
    cp.break_before = is_break ? 1u : 0u;
}

void RibbonTrailPool::push_bone_sample(uint32_t ribbon_id, const ae::core::Mat3x4& bone_world,
                                       float width_scale, bool force_break) noexcept {
    const float pos[3]  = {bone_world.m[3], bone_world.m[7], bone_world.m[11]};
    const float side[3] = {bone_world.m[0], bone_world.m[4], bone_world.m[8]};
    push_sample(ribbon_id, pos, side, width_scale, force_break);
}

void RibbonTrailPool::build_single_ribbon(uint32_t ridx, float dt, uint32_t causal_slot_base) noexcept {
    RibbonState& r = ribbons_[ridx];
    per_ribbon_vcount_[ridx] = 0u;
    per_ribbon_icount_[ridx] = 0u;
    per_ribbon_bounds_[ridx] = {0.0f, 0.0f, 0.0f, 0.0f};
    if (r.active == 0u || r.desc.enabled == 0u || r.count == 0u) return;

    // Advance ages and drop expired samples from the head (oldest)
    const float max_life = (r.desc.lifetime_sec > 0.01f) ? r.desc.lifetime_sec : 0.01f;
    const float inv_life = 1.0f / max_life;
    for (uint32_t k = 0u; k < r.count; ++k) {
        r.ring[(r.head + k) % kRibbonMaxControlPts].age += dt;
    }
    while (r.count > 0u && r.ring[r.head].age >= max_life) {
        r.head = (r.head + 1u) % kRibbonMaxControlPts;
        --r.count;
    }
    if (r.count < 2u) {
        if (r.count == 1u) {
            const auto& cp = r.ring[r.head];
            per_ribbon_bounds_[ridx] = {cp.pos[0], cp.pos[1], cp.pos[2], cp.width + 0.1f};
        }
        return;
    }

    // Gather active points sequentially into local stack array
    ControlPoint pts[kRibbonMaxControlPts];
    for (uint32_t k = 0u; k < r.count; ++k) {
        pts[k] = r.ring[(r.head + k) % kRibbonMaxControlPts];
    }

    VfxRibbonVertexGpu* vout = scratch_verts_.data() + static_cast<size_t>(ridx) * kMaxVertsPerRibbon;
    uint32_t*           iout = scratch_indices_.data() + static_cast<size_t>(ridx) * kMaxIndicesPerRibbon;
    uint32_t vc = 0u;
    uint32_t ic = 0u;

    const uint32_t subdiv = r.desc.subdivisions;
    const uint32_t causal_slot = causal_slot_base + ridx;

    float minx = 1e30f, miny = 1e30f, minz = 1e30f;
    float maxx = -1e30f, maxy = -1e30f, maxz = -1e30f;

    const float width_taper = clamp01(r.desc.width_taper);
    const float max_opacity = clamp01(r.desc.max_opacity);

    auto emit_pair = [&](ae::core::Vec3 center, ae::core::Vec3 side, float width,
                         float u_coord, float age_n) noexcept -> bool {
        if (vc + 2u > kMaxVertsPerRibbon) return false;
        const float half_w = 0.5f * width * (1.0f - width_taper * age_n);
        const float life_w = 1.0f - age_n;
        const float cr = r.desc.tail_rgba[0] + (r.desc.head_rgba[0] - r.desc.tail_rgba[0]) * life_w;
        const float cg = r.desc.tail_rgba[1] + (r.desc.head_rgba[1] - r.desc.tail_rgba[1]) * life_w;
        const float cb = r.desc.tail_rgba[2] + (r.desc.head_rgba[2] - r.desc.tail_rgba[2]) * life_w;
        float ca = clamp01((r.desc.tail_rgba[3] + (r.desc.head_rgba[3] - r.desc.tail_rgba[3]) * life_w) * r.desc.alpha_scale);
        if (ca > max_opacity) ca = max_opacity;

        for (int sgn = 0; sgn < 2; ++sgn) {
            const float k = (sgn == 0) ? -half_w : half_w;
            const float px = center.x + side.x * k;
            const float py = center.y + side.y * k;
            const float pz = center.z + side.z * k;
            if (px < minx) minx = px;
            if (py < miny) miny = py;
            if (pz < minz) minz = pz;
            if (px > maxx) maxx = px;
            if (py > maxy) maxy = py;
            if (pz > maxz) maxz = pz;

            VfxRibbonVertexGpu& v = vout[vc++];
            v.pos_u[0]      = px;
            v.pos_u[1]      = py;
            v.pos_u[2]      = pz;
            v.pos_u[3]      = u_coord;
            v.color_rgba[0] = cr;
            v.color_rgba[1] = cg;
            v.color_rgba[2] = cb;
            v.color_rgba[3] = ca;
            v.params[0]     = (sgn == 0) ? 0.0f : 1.0f;
            v.params[1]     = r.desc.soft_radius_m;
            v.params[2]     = age_n;
            v.params[3]     = r.desc.glow_boost;
            v.meta[0]       = r.desc.style;
            v.meta[1]       = causal_slot;
            v.meta[2]       = ridx;
            v.meta[3]       = 0u;
        }
        return true;
    };

    // Process each contiguous run separated by teleport breaks
    uint32_t run_start = 0u;
    bool cap_reached = false;
    while (run_start < r.count && !cap_reached) {
        uint32_t run_end = run_start + 1u;
        while (run_end < r.count && pts[run_end].break_before == 0u) {
            ++run_end;
        }
        const uint32_t run_len = run_end - run_start;
        if (run_len >= 2u) {
            const uint32_t total_steps = (run_len - 1u) * subdiv;
            const float inv_steps = 1.0f / static_cast<float>(total_steps);
            const uint32_t run_vbase = vc;
            uint32_t step_idx = 0u;

            for (uint32_t i = 0u; i + 1u < run_len && !cap_reached; ++i) {
                const uint32_t i0 = (i > 0u) ? (run_start + i - 1u) : (run_start + i);
                const uint32_t i1 = run_start + i;
                const uint32_t i2 = run_start + i + 1u;
                const uint32_t i3 = (i + 2u < run_len) ? (run_start + i + 2u) : (run_start + i + 1u);

                const ae::core::Vec3 p0{pts[i0].pos[0], pts[i0].pos[1], pts[i0].pos[2]};
                const ae::core::Vec3 p1{pts[i1].pos[0], pts[i1].pos[1], pts[i1].pos[2]};
                const ae::core::Vec3 p2{pts[i2].pos[0], pts[i2].pos[1], pts[i2].pos[2]};
                const ae::core::Vec3 p3{pts[i3].pos[0], pts[i3].pos[1], pts[i3].pos[2]};

                const ae::core::Vec3 s0{pts[i0].side[0], pts[i0].side[1], pts[i0].side[2]};
                const ae::core::Vec3 s1{pts[i1].side[0], pts[i1].side[1], pts[i1].side[2]};
                const ae::core::Vec3 s2{pts[i2].side[0], pts[i2].side[1], pts[i2].side[2]};
                const ae::core::Vec3 s3{pts[i3].side[0], pts[i3].side[1], pts[i3].side[2]};

                const uint32_t sub_end = (i + 2u == run_len) ? (subdiv + 1u) : subdiv;
                for (uint32_t s = 0u; s < sub_end; ++s) {
                    const float t = static_cast<float>(s) / static_cast<float>(subdiv);
                    const ae::core::Vec3 c_pos = catmull_rom3(p0, p1, p2, p3, t);
                    const ae::core::Vec3 c_sid = ae::core::normalize_safe(catmull_rom3(s0, s1, s2, s3, t), s1);
                    const float w  = pts[i1].width + (pts[i2].width - pts[i1].width) * t;
                    const float ag = clamp01((pts[i1].age + (pts[i2].age - pts[i1].age) * t) * inv_life);
                    const float uc = static_cast<float>(step_idx) * inv_steps;
                    if (!emit_pair(c_pos, c_sid, w, uc, ag)) {
                        cap_reached = true;
                        break;
                    }
                    if (step_idx > 0u) {
                        const uint32_t v0 = run_vbase + (step_idx - 1u) * 2u;
                        const uint32_t v1 = v0 + 1u;
                        const uint32_t v2 = v0 + 2u;
                        const uint32_t v3 = v0 + 3u;
                        if (ic + 6u > kMaxIndicesPerRibbon || v3 >= vc) {
                            cap_reached = true;
                            break;
                        }
                        iout[ic++] = v0; iout[ic++] = v1; iout[ic++] = v2;
                        iout[ic++] = v2; iout[ic++] = v1; iout[ic++] = v3;
                    }
                    ++step_idx;
                }
            }
        }
        run_start = run_end;
    }

    per_ribbon_vcount_[ridx] = vc;
    per_ribbon_icount_[ridx] = ic;
    if (vc > 0u) {
        const float cx = 0.5f * (minx + maxx);
        const float cy = 0.5f * (miny + maxy);
        const float cz = 0.5f * (minz + maxz);
        const float dx = maxx - cx, dy = maxy - cy, dz = maxz - cz;
        per_ribbon_bounds_[ridx] = {cx, cy, cz, ae::core::det_sqrt((dx * dx + dy * dy) + dz * dz) + 0.05f};
    }
}

void RibbonTrailPool::step_and_build(float dt, uint32_t num_threads,
                                     ae::core::DeterministicThreadPool* pool,
                                     uint32_t causal_slot_base) {
    if (dt < 0.0f) dt = 0.0f;
    if (ribbon_count_ == 0u) {
        total_verts_ = 0u; total_indices_ = 0u;
        gpu_verts_.clear(); gpu_indices_.clear();
        return;
    }

    if (num_threads > 1u && pool != nullptr) {
        pool->parallel_for_static_ranges(ribbon_count_, num_threads,
            [&](uint32_t /*wid*/, ae::core::usize b, ae::core::usize e) {
                for (ae::core::usize i = b; i < e; ++i) {
                    build_single_ribbon(static_cast<uint32_t>(i), dt, causal_slot_base);
                }
            });
    } else {
        for (uint32_t i = 0u; i < ribbon_count_; ++i) {
            build_single_ribbon(i, dt, causal_slot_base);
        }
    }

    uint32_t tv = 0u, ti = 0u;
    for (uint32_t i = 0u; i < ribbon_count_; ++i) {
        per_ribbon_voff_[i] = tv;
        per_ribbon_ioff_[i] = ti;
        tv += per_ribbon_vcount_[i];
        ti += per_ribbon_icount_[i];
    }

    total_verts_   = tv;
    total_indices_ = ti;
    gpu_verts_.resize(tv);
    gpu_indices_.resize(ti);

    for (uint32_t i = 0u; i < ribbon_count_; ++i) {
        const uint32_t vc = per_ribbon_vcount_[i];
        const uint32_t ic = per_ribbon_icount_[i];
        if (vc == 0u || ic == 0u) continue;
        const uint32_t vbase = per_ribbon_voff_[i];
        std::memcpy(gpu_verts_.data() + vbase,
                    scratch_verts_.data() + static_cast<size_t>(i) * kMaxVertsPerRibbon,
                    static_cast<size_t>(vc) * sizeof(VfxRibbonVertexGpu));
        const uint32_t* isrc = scratch_indices_.data() + static_cast<size_t>(i) * kMaxIndicesPerRibbon;
        uint32_t*       idst = gpu_indices_.data() + per_ribbon_ioff_[i];
        for (uint32_t k = 0u; k < ic; ++k) {
            idst[k] = isrc[k] + vbase;
        }
    }
}

size_t RibbonTrailPool::allocated_bytes() const noexcept {
    auto vecBytes = [](const auto& v) -> size_t {
        using Elem = typename std::decay_t<decltype(v)>::value_type;
        return v.capacity() * sizeof(Elem);
    };
    return vecBytes(ribbons_) +
           vecBytes(scratch_verts_) +
           vecBytes(scratch_indices_) +
           vecBytes(gpu_verts_) +
           vecBytes(gpu_indices_);
}

uint64_t RibbonTrailPool::state_xxh3() const noexcept {
    if (total_verts_ == 0u) return ae::core::xxh3_64(&total_verts_, sizeof(total_verts_), 0xC222u);
    const uint64_t hv = ae::core::xxh3_64(gpu_verts_.data(), static_cast<size_t>(total_verts_) * sizeof(VfxRibbonVertexGpu), 0xC222ULL);
    const uint64_t hi = ae::core::xxh3_64(gpu_indices_.data(), static_cast<size_t>(total_indices_) * sizeof(uint32_t), hv);
    return hi;
}

// =========================================================================
// ProjectedDecalPool (4,096 OBB Projected Decals)
// =========================================================================
ProjectedDecalPool::ProjectedDecalPool() {
    slots_.resize(kMaxDecals);
    gpu_decals_.reserve(kMaxDecals);
    reset();
}

void ProjectedDecalPool::reset() {
    slot_count_   = 0u;
    next_recycle_ = 0u;
    active_count_ = 0u;
    for (auto& s : slots_) {
        s.alive = 0u;
        s.age   = 0.0f;
        s.effective_alpha = 0.0f;
    }
    gpu_decals_.clear();
}

void ProjectedDecalPool::build_decal_matrices(const DecalDesc& d,
                                              float out_wfd[16],
                                              float out_wtd[16],
                                              float out_unit_nrm[3]) noexcept {
    // Orthonormal OBB basis: Y = projection normal, X = tangent, Z = cross(X, Y)
    const ae::core::Vec3 n = ae::core::normalize_safe({d.normal[0], d.normal[1], d.normal[2]}, {0.0f, 1.0f, 0.0f});
    ae::core::Vec3 t_raw{d.tangent[0], d.tangent[1], d.tangent[2]};
    t_raw = t_raw - n * ae::core::dot(t_raw, n);
    if (ae::core::length_sq(t_raw) <= 1e-8f) {
        const ae::core::Vec3 fallback = (n.y > 0.9f || n.y < -0.9f) ? ae::core::Vec3{1.0f, 0.0f, 0.0f}
                                                                   : ae::core::Vec3{0.0f, 1.0f, 0.0f};
        t_raw = ae::core::cross(fallback, n);
    }
    const ae::core::Vec3 x_axis = ae::core::normalize_safe(t_raw, {1.0f, 0.0f, 0.0f});
    const ae::core::Vec3 z_axis = ae::core::normalize_safe(ae::core::cross(x_axis, n), {0.0f, 0.0f, 1.0f});

    out_unit_nrm[0] = n.x;
    out_unit_nrm[1] = n.y;
    out_unit_nrm[2] = n.z;

    // Unit cube is [-0.5, +0.5]^3 -> full size along each axis is 2 * half_extents
    const float sx = (d.half_extents[0] > 1e-4f) ? (2.0f * d.half_extents[0]) : 0.002f;
    const float sy = (d.half_extents[1] > 1e-4f) ? (2.0f * d.half_extents[1]) : 0.002f;
    const float sz = (d.half_extents[2] > 1e-4f) ? (2.0f * d.half_extents[2]) : 0.002f;

    // Column-major world_from_decal = [x_axis*sx, n*sy, z_axis*sz, center]
    out_wfd[0]  = x_axis.x * sx; out_wfd[1]  = x_axis.y * sx; out_wfd[2]  = x_axis.z * sx; out_wfd[3]  = 0.0f;
    out_wfd[4]  = n.x * sy;      out_wfd[5]  = n.y * sy;      out_wfd[6]  = n.z * sy;      out_wfd[7]  = 0.0f;
    out_wfd[8]  = z_axis.x * sz; out_wfd[9]  = z_axis.y * sz; out_wfd[10] = z_axis.z * sz; out_wfd[11] = 0.0f;
    out_wfd[12] = d.center[0];   out_wfd[13] = d.center[1];   out_wfd[14] = d.center[2];   out_wfd[15] = 1.0f;

    // Exact analytic inverse world_to_decal = diag(1/sx, 1/sy, 1/sz) * R^T * (p - center)
    const float isx = 1.0f / sx;
    const float isy = 1.0f / sy;
    const float isz = 1.0f / sz;
    const ae::core::Vec3 c{d.center[0], d.center[1], d.center[2]};
    const float tx = -ae::core::dot(x_axis, c) * isx;
    const float ty = -ae::core::dot(n, c)      * isy;
    const float tz = -ae::core::dot(z_axis, c) * isz;

    out_wtd[0]  = x_axis.x * isx; out_wtd[1]  = n.x * isy; out_wtd[2]  = z_axis.x * isz; out_wtd[3]  = 0.0f;
    out_wtd[4]  = x_axis.y * isx; out_wtd[5]  = n.y * isy; out_wtd[6]  = z_axis.y * isz; out_wtd[7]  = 0.0f;
    out_wtd[8]  = x_axis.z * isx; out_wtd[9]  = n.z * isy; out_wtd[10] = z_axis.z * isz; out_wtd[11] = 0.0f;
    out_wtd[12] = tx;             out_wtd[13] = ty;        out_wtd[14] = tz;             out_wtd[15] = 1.0f;
}

uint32_t ProjectedDecalPool::spawn_decal(const DecalDesc& desc) {
    uint32_t idx = 0u;
    if (slot_count_ < kMaxDecals) {
        idx = slot_count_++;
    } else {
        idx = next_recycle_;
        next_recycle_ = (next_recycle_ + 1u) % kMaxDecals;
    }
    DecalSlot& s = slots_[idx];
    s.desc  = desc;
    s.age   = 0.0f;
    s.alive = desc.enabled ? 1u : 0u;
    s.effective_alpha = s.alive ? clamp01(desc.albedo_rgba[3]) : 0.0f;
    build_decal_matrices(desc, s.world_from_decal, s.world_to_decal, s.unit_normal);
    return idx;
}

void ProjectedDecalPool::step(float dt, uint32_t causal_slot_base) {
    if (dt < 0.0f) dt = 0.0f;
    gpu_decals_.clear();
    for (uint32_t i = 0u; i < slot_count_; ++i) {
        DecalSlot& s = slots_[i];
        if (s.alive == 0u) continue;
        s.age += dt;
        const float life = (s.desc.lifetime_sec > 0.01f) ? s.desc.lifetime_sec : 0.01f;
        if (s.age >= life) {
            s.alive = 0u;
            s.effective_alpha = 0.0f;
            continue;
        }
        float fade = 1.0f;
        const float rem = life - s.age;
        if (s.desc.fade_out_sec > 1e-4f && rem < s.desc.fade_out_sec) {
            fade = clamp01(rem / s.desc.fade_out_sec);
        }
        const float eff_a = clamp01(s.desc.albedo_rgba[3] * fade);
        s.effective_alpha = eff_a;
        if (eff_a <= 1e-5f) continue;

        VfxDecalGpu g{};
        std::memcpy(g.world_from_decal, s.world_from_decal, sizeof(g.world_from_decal));
        std::memcpy(g.world_to_decal,   s.world_to_decal,   sizeof(g.world_to_decal));
        g.decal_normal_fade[0] = s.unit_normal[0];
        g.decal_normal_fade[1] = s.unit_normal[1];
        g.decal_normal_fade[2] = s.unit_normal[2];
        g.decal_normal_fade[3] = s.desc.normal_fade_cos;
        g.albedo_rgba[0]       = s.desc.albedo_rgba[0];
        g.albedo_rgba[1]       = s.desc.albedo_rgba[1];
        g.albedo_rgba[2]       = s.desc.albedo_rgba[2];
        g.albedo_rgba[3]       = eff_a;
        g.emissive_rough[0]    = s.desc.emissive_rgb[0] * fade;
        g.emissive_rough[1]    = s.desc.emissive_rgb[1] * fade;
        g.emissive_rough[2]    = s.desc.emissive_rgb[2] * fade;
        g.emissive_rough[3]    = s.desc.roughness_mod;
        g.meta[0]              = static_cast<uint32_t>(s.desc.pattern);
        g.meta[1]              = causal_slot_base + i;
        g.meta[2]              = i;
        g.meta[3]              = s.desc.seed;
        gpu_decals_.push_back(g);
    }
    active_count_ = static_cast<uint32_t>(gpu_decals_.size());
}

size_t ProjectedDecalPool::allocated_bytes() const noexcept {
    return slots_.capacity() * sizeof(DecalSlot) +
           gpu_decals_.capacity() * sizeof(VfxDecalGpu);
}

uint64_t ProjectedDecalPool::state_xxh3() const noexcept {
    if (gpu_decals_.empty()) return ae::core::xxh3_64(&active_count_, sizeof(active_count_), 0xC223u);
    return ae::core::xxh3_64(gpu_decals_.data(),
                             gpu_decals_.size() * sizeof(VfxDecalGpu),
                             0xC223ULL ^ active_count_);
}

} // namespace ae::vfx
