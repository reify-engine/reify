// engine/modules/continuum/src/matter_cleave.cpp
#include "ae/continuum/matter_cleave.hpp"
#include "ae/core/thread_pool.hpp"

#include <algorithm>
#include <cstring>

namespace ae::continuum::matter {

namespace {

[[nodiscard]] inline constexpr f32 clampf(f32 v, f32 lo, f32 hi) noexcept {
    return (v < lo) ? lo : ((v > hi) ? hi : v);
}
[[nodiscard]] inline constexpr f32 absf(f32 v) noexcept { return v < 0.0f ? -v : v; }
[[nodiscard]] inline constexpr f32 maxf(f32 a, f32 b) noexcept { return a > b ? a : b; }
[[nodiscard]] inline constexpr f32 minf(f32 a, f32 b) noexcept { return a < b ? a : b; }

[[nodiscard]] inline constexpr u32 hash_u32(u32 x) noexcept {
    x ^= x >> 16u;
    x *= 0x7FEB352Du;
    x ^= x >> 15u;
    x *= 0x846CA68Bu;
    x ^= x >> 16u;
    return x;
}

struct QefAccum {
    f32 a00 = 0.0f, a01 = 0.0f, a02 = 0.0f;
    f32 a11 = 0.0f, a12 = 0.0f, a22 = 0.0f;
    f32 bx = 0.0f, by = 0.0f, bz = 0.0f;
    Vec3 mass{0.0f, 0.0f, 0.0f};
    i32 count = 0;

    void add(Vec3 p, Vec3 n) noexcept {
        a00 += n.x * n.x;
        a01 += n.x * n.y;
        a02 += n.x * n.z;
        a11 += n.y * n.y;
        a12 += n.y * n.z;
        a22 += n.z * n.z;
        const f32 d = ae::core::dot(n, p);
        bx += n.x * d;
        by += n.y * d;
        bz += n.z * d;
        mass += p;
        ++count;
    }

    [[nodiscard]] Vec3 solve(Vec3 cell_min, f32 h) const noexcept {
        if (count == 0) {
            return cell_min + Vec3{0.5f * h, 0.5f * h, 0.5f * h};
        }
        const Vec3 mp = mass * (1.0f / static_cast<f32>(count));
        constexpr f32 lam = 0.04f;
        const f32 m00 = a00 + lam, m01 = a01,       m02 = a02;
        const f32 m11 = a11 + lam, m12 = a12,       m22 = a22 + lam;
        const f32 r0  = bx + lam * mp.x;
        const f32 r1  = by + lam * mp.y;
        const f32 r2  = bz + lam * mp.z;

        const f32 c00 = m11 * m22 - m12 * m12;
        const f32 c01 = m01 * m22 - m12 * m02;
        const f32 c02 = m01 * m12 - m11 * m02;
        const f32 det = m00 * c00 - m01 * c01 + m02 * c02;

        Vec3 sol = mp;
        if (absf(det) > 1e-10f) {
            const f32 inv = 1.0f / det;
            const f32 x = (r0 * c00 - m01 * (r1 * m22 - m12 * r2) + m02 * (r1 * m12 - m11 * r2)) * inv;
            const f32 y = (m00 * (r1 * m22 - m12 * r2) - r0 * c01 + m02 * (m01 * r2 - r1 * m02)) * inv;
            const f32 z = (m00 * (m11 * r2 - r1 * m12) - m01 * (m01 * r2 - r1 * m02) + r0 * c02) * inv;
            if (ae::core::is_finite_f32(x) && ae::core::is_finite_f32(y) && ae::core::is_finite_f32(z)) {
                sol = {x, y, z};
            }
        }

        const f32 pad = 0.08f * h;
        sol.x = clampf(sol.x, cell_min.x + pad, cell_min.x + h - pad);
        sol.y = clampf(sol.y, cell_min.y + pad, cell_min.y + h - pad);
        sol.z = clampf(sol.z, cell_min.z + pad, cell_min.z + h - pad);
        return sol;
    }
};

struct DisjointSet {
    std::vector<u32> parent;
    explicit DisjointSet(u32 n) : parent(n) {
        for (u32 i = 0u; i < n; ++i) parent[i] = i;
    }
    u32 find(u32 x) noexcept {
        while (parent[x] != x) {
            parent[x] = parent[parent[x]];
            x = parent[x];
        }
        return x;
    }
    void unite(u32 a, u32 b) noexcept {
        a = find(a);
        b = find(b);
        if (a != b) {
            if (a < b) parent[b] = a;
            else parent[a] = b;
        }
    }
};

} // namespace

// Exact sorted-edge + vertex-umbrella manifoldness topology audit (zero std::unordered_map, 100% deterministic)
void audit_fragment_topology(MatterFragment& frag) {
    std::vector<u64> edges;
    edges.reserve(frag.tris.size() * 3u);
    for (const auto& t : frag.tris) {
        for (u32 e = 0u; e < 3u; ++e) {
            const u32 a = t.v[e];
            const u32 b = t.v[(e + 1u) % 3u];
            if (a == b) continue;
            const u64 key = (a < b) ? ((static_cast<u64>(a) << 32u) | b)
                                    : ((static_cast<u64>(b) << 32u) | a);
            edges.push_back(key);
        }
    }
    std::sort(edges.begin(), edges.end());

    u32 nm = 0u;
    u32 open = 0u;
    usize i = 0u;
    while (i < edges.size()) {
        usize j = i + 1u;
        while (j < edges.size() && edges[j] == edges[i]) {
            ++j;
        }
        const usize cnt = j - i;
        if (cnt == 1u) ++open;
        else if (cnt != 2u) ++nm;
        i = j;
    }
    frag.non_manifold_edges  = nm;
    frag.open_boundary_edges = open;

    // Vertex-manifoldness (connected edge-fan umbrella) check: detects 3D body-diagonal vertex pinches
    const u32 nv = static_cast<u32>(frag.verts.size());
    const u32 nt = static_cast<u32>(frag.tris.size());
    std::vector<u32> offsets(static_cast<usize>(nv) + 1u, 0u);
    for (u32 ti = 0u; ti < nt; ++ti) {
        const auto& tr = frag.tris[ti];
        if (tr.v[0] < nv) offsets[tr.v[0] + 1u]++;
        if (tr.v[1] < nv) offsets[tr.v[1] + 1u]++;
        if (tr.v[2] < nv) offsets[tr.v[2] + 1u]++;
    }
    for (u32 vi = 0u; vi < nv; ++vi) {
        offsets[vi + 1u] += offsets[vi];
    }
    std::vector<u32> cursor = offsets;
    std::vector<u32> opp_a(offsets[nv], 0u);
    std::vector<u32> opp_b(offsets[nv], 0u);
    for (u32 ti = 0u; ti < nt; ++ti) {
        const auto& tr = frag.tris[ti];
        for (u32 k = 0u; k < 3u; ++k) {
            const u32 v = tr.v[k];
            if (v >= nv) continue;
            const u32 p = cursor[v]++;
            opp_a[p] = tr.v[(k + 1u) % 3u];
            opp_b[p] = tr.v[(k + 2u) % 3u];
        }
    }

    u32 pinch = 0u;
    std::vector<u8> visited;
    std::vector<u32> queue;
    for (u32 vi = 0u; vi < nv; ++vi) {
        const u32 beg = offsets[vi];
        const u32 end = offsets[vi + 1u];
        const u32 deg = end - beg;
        if (deg <= 1u) continue;
        visited.assign(deg, 0u);
        queue.clear();
        visited[0] = 1u;
        queue.push_back(0u);
        usize qhead = 0u;
        while (qhead < queue.size()) {
            const u32 cur = queue[qhead++];
            const u32 cu = opp_a[beg + cur];
            const u32 cw = opp_b[beg + cur];
            for (u32 b = 0u; b < deg; ++b) {
                if (visited[b]) continue;
                const u32 bu = opp_a[beg + b];
                const u32 bw = opp_b[beg + b];
                if (cu == bu || cu == bw || cw == bu || cw == bw) {
                    visited[b] = 1u;
                    queue.push_back(b);
                }
            }
        }
        if (queue.size() < deg) {
            ++pinch;
        }
    }
    frag.pinch_vertices = pinch;
}

namespace {

// Compute crease-preserved corner normals for every triangle using flat CSR adjacency
void compute_crease_normals(MatterFragment& frag, f32 cos_crease) {
    const u32 nv = static_cast<u32>(frag.verts.size());
    const u32 nt = static_cast<u32>(frag.tris.size());

    // First compute unit face normals
    for (u32 ti = 0u; ti < nt; ++ti) {
        auto& tr = frag.tris[ti];
        const Vec3 p0 = frag.verts[tr.v[0]].local_pos;
        const Vec3 p1 = frag.verts[tr.v[1]].local_pos;
        const Vec3 p2 = frag.verts[tr.v[2]].local_pos;
        tr.face_normal = ae::core::normalize_safe(ae::core::cross(p1 - p0, p2 - p0), {0.0f, 1.0f, 0.0f});
    }

    // Build flat CSR vertex -> incident triangle list
    std::vector<u32> offsets(static_cast<usize>(nv) + 1u, 0u);
    for (u32 ti = 0u; ti < nt; ++ti) {
        const auto& tr = frag.tris[ti];
        offsets[tr.v[0] + 1u]++;
        offsets[tr.v[1] + 1u]++;
        offsets[tr.v[2] + 1u]++;
    }
    for (u32 vi = 0u; vi < nv; ++vi) {
        offsets[vi + 1u] += offsets[vi];
    }
    std::vector<u32> cursor = offsets;
    std::vector<u32> adj(offsets[nv], 0u);
    for (u32 ti = 0u; ti < nt; ++ti) {
        const auto& tr = frag.tris[ti];
        adj[cursor[tr.v[0]]++] = ti;
        adj[cursor[tr.v[1]]++] = ti;
        adj[cursor[tr.v[2]]++] = ti;
    }

    // For each triangle corner, average only incident faces in same cut_exposed group within crease angle
    for (u32 ti = 0u; ti < nt; ++ti) {
        auto& tr = frag.tris[ti];
        for (u32 k = 0u; k < 3u; ++k) {
            const u32 vi = tr.v[k];
            Vec3 acc = tr.face_normal;
            const u32 beg = offsets[vi];
            const u32 end = offsets[vi + 1u];
            for (u32 a = beg; a < end; ++a) {
                const u32 other_ti = adj[a];
                if (other_ti == ti) continue;
                const auto& otr = frag.tris[other_ti];
                if (otr.cut_exposed != tr.cut_exposed) continue;
                if (ae::core::dot(tr.face_normal, otr.face_normal) >= cos_crease) {
                    acc += otr.face_normal;
                }
            }
            tr.corner_normal[k] = ae::core::normalize_safe(acc, tr.face_normal);
        }
    }
}

// Exact Divergence-Theorem closed-mesh Volume, COM, Mass, and 3x3 Inertia Tensor (f64 accumulators)
// Shifts coordinates relative to local AABB center BEFORE 2nd-order covariance accumulation to eliminate
// catastrophic cancellation at large world/origin_local offsets (e.g. origin_local = 1e5).
void compute_fragment_mass_props(MatterFragment& frag, f32 density_kg_m3) noexcept {
    if (frag.tris.empty() || frag.verts.empty()) {
        frag.mass_props = FragmentMassProps{};
        return;
    }

    f64 min_x = static_cast<f64>(frag.verts[0].local_pos.x), max_x = min_x;
    f64 min_y = static_cast<f64>(frag.verts[0].local_pos.y), max_y = min_y;
    f64 min_z = static_cast<f64>(frag.verts[0].local_pos.z), max_z = min_z;
    for (const auto& v : frag.verts) {
        const f64 vx = static_cast<f64>(v.local_pos.x);
        const f64 vy = static_cast<f64>(v.local_pos.y);
        const f64 vz = static_cast<f64>(v.local_pos.z);
        if (vx < min_x) min_x = vx;
        if (vx > max_x) max_x = vx;
        if (vy < min_y) min_y = vy;
        if (vy > max_y) max_y = vy;
        if (vz < min_z) min_z = vz;
        if (vz > max_z) max_z = vz;
    }
    const f64 ref_x = 0.5 * (min_x + max_x);
    const f64 ref_y = 0.5 * (min_y + max_y);
    const f64 ref_z = 0.5 * (min_z + max_z);

    f64 vol_sum = 0.0;
    f64 com_num[3] = {0.0, 0.0, 0.0};
    // Symmetric covariance about local ref origin: Cxx, Cyy, Czz, Cxy, Cxz, Cyz
    f64 cov[6] = {0.0, 0.0, 0.0, 0.0, 0.0, 0.0};

    for (const auto& tr : frag.tris) {
        const Vec3 a = frag.verts[tr.v[0]].local_pos;
        const Vec3 b = frag.verts[tr.v[1]].local_pos;
        const Vec3 c = frag.verts[tr.v[2]].local_pos;

        const f64 x0 = static_cast<f64>(a.x) - ref_x, y0 = static_cast<f64>(a.y) - ref_y, z0 = static_cast<f64>(a.z) - ref_z;
        const f64 x1 = static_cast<f64>(b.x) - ref_x, y1 = static_cast<f64>(b.y) - ref_y, z1 = static_cast<f64>(b.z) - ref_z;
        const f64 x2 = static_cast<f64>(c.x) - ref_x, y2 = static_cast<f64>(c.y) - ref_y, z2 = static_cast<f64>(c.z) - ref_z;

        const f64 cx = y1 * z2 - z1 * y2;
        const f64 cy = z1 * x2 - x1 * z2;
        const f64 cz = x1 * y2 - y1 * x2;
        const f64 v6 = x0 * cx + y0 * cy + z0 * cz; // 6 * signed tet volume
        const f64 vt = v6 * (1.0 / 6.0);

        vol_sum += vt;
        com_num[0] += vt * (x0 + x1 + x2) * 0.25;
        com_num[1] += vt * (y0 + y1 + y2) * 0.25;
        com_num[2] += vt * (z0 + z1 + z2) * 0.25;

        const f64 w = vt * 0.05; // vt / 20
        cov[0] += w * (2.0 * (x0 * x0 + x1 * x1 + x2 * x2) + 2.0 * (x0 * x1 + x0 * x2 + x1 * x2));
        cov[1] += w * (2.0 * (y0 * y0 + y1 * y1 + y2 * y2) + 2.0 * (y0 * y1 + y0 * y2 + y1 * y2));
        cov[2] += w * (2.0 * (z0 * z0 + z1 * z1 + z2 * z2) + 2.0 * (z0 * z1 + z0 * z2 + z1 * z2));
        cov[3] += w * (2.0 * (x0 * y0 + x1 * y1 + x2 * y2) +
                       x0 * y1 + x1 * y0 + x0 * y2 + x2 * y0 + x1 * y2 + x2 * y1);
        cov[4] += w * (2.0 * (x0 * z0 + x1 * z1 + x2 * z2) +
                       x0 * z1 + x1 * z0 + x0 * z2 + x2 * z0 + x1 * z2 + x2 * z1);
        cov[5] += w * (2.0 * (y0 * z0 + y1 * z1 + y2 * z2) +
                       y0 * z1 + y1 * z0 + y0 * z2 + y2 * z0 + y1 * z2 + y2 * z1);
    }

    FragmentMassProps mp{};
    if (vol_sum > 1e-12) {
        mp.volume_m3 = vol_sum;
        mp.mass_kg   = vol_sum * static_cast<f64>(density_kg_m3);

        const f64 lcmx = com_num[0] / vol_sum;
        const f64 lcmy = com_num[1] / vol_sum;
        const f64 lcmz = com_num[2] / vol_sum;
        mp.center_of_mass[0] = ref_x + lcmx;
        mp.center_of_mass[1] = ref_y + lcmy;
        mp.center_of_mass[2] = ref_z + lcmz;

        // Parallel axis shift of covariance matrix from local ref origin to center of mass
        const f64 cxx = cov[0] - vol_sum * lcmx * lcmx;
        const f64 cyy = cov[1] - vol_sum * lcmy * lcmy;
        const f64 czz = cov[2] - vol_sum * lcmz * lcmz;
        const f64 cxy = cov[3] - vol_sum * lcmx * lcmy;
        const f64 cxz = cov[4] - vol_sum * lcmx * lcmz;
        const f64 cyz = cov[5] - vol_sum * lcmy * lcmz;

        const f64 rho = static_cast<f64>(density_kg_m3);
        mp.inertia_tensor[0] = rho * (cyy + czz); // Ixx
        mp.inertia_tensor[1] = rho * (cxx + czz); // Iyy
        mp.inertia_tensor[2] = rho * (cxx + cyy); // Izz
        mp.inertia_tensor[3] = -rho * cxy;        // Ixy
        mp.inertia_tensor[4] = -rho * cxz;        // Ixz
        mp.inertia_tensor[5] = -rho * cyz;        // Iyz
    }
    frag.mass_props = mp;
}

[[nodiscard]] u64 hash_fragment(const MatterFragment& frag) noexcept {
    DetHasher64 h;
    h.mix_u32(static_cast<u32>(frag.verts.size()));
    h.mix_u32(static_cast<u32>(frag.tris.size()));
    h.mix_u32(frag.non_manifold_edges);
    h.mix_u32(frag.open_boundary_edges);
    h.mix_u32(frag.pinch_vertices);
    for (const auto& v : frag.verts) {
        h.mix_f32(v.local_pos.x);
        h.mix_f32(v.local_pos.y);
        h.mix_f32(v.local_pos.z);
        h.mix_f32(v.normal.x);
        h.mix_f32(v.normal.y);
        h.mix_f32(v.normal.z);
        h.mix_f32(v.orig_sdf);
        h.mix_u32(static_cast<u32>(v.mat_id) |
                  (static_cast<u32>(v.cut_exposed) << 8u) |
                  (static_cast<u32>(v.cut_channel) << 16u));
    }
    for (const auto& t : frag.tris) {
        h.mix_u32(t.v[0]);
        h.mix_u32(t.v[1]);
        h.mix_u32(t.v[2]);
        for (u32 k = 0u; k < 3u; ++k) {
            h.mix_f32(t.corner_normal[k].x);
            h.mix_f32(t.corner_normal[k].y);
            h.mix_f32(t.corner_normal[k].z);
        }
        h.mix_u32(static_cast<u32>(t.mat_id) |
                  (static_cast<u32>(t.cut_exposed) << 8u) |
                  (static_cast<u32>(t.cut_channel) << 16u));
    }
    h.mix_f64(frag.mass_props.volume_m3);
    h.mix_f64(frag.mass_props.center_of_mass[0]);
    h.mix_f64(frag.mass_props.center_of_mass[1]);
    h.mix_f64(frag.mass_props.center_of_mass[2]);
    for (u32 k = 0u; k < 6u; ++k) {
        h.mix_f64(frag.mass_props.inertia_tensor[k]);
    }
    return h.h;
}

} // namespace

// ============================================================================
// Public Helpers
// ============================================================================
f32 det_vnoise3(Vec3 p, u32 seed) noexcept {
    // Reject non-finite or out-of-i32-neighbor-range coordinates before float->int conversion (zero UB).
    constexpr f32 kMaxNoiseCoord = 2147483000.0f;
    if (!ae::core::is_finite_f32(p.x) || !ae::core::is_finite_f32(p.y) || !ae::core::is_finite_f32(p.z)) {
        return 0.0f;
    }
    if (p.x < -kMaxNoiseCoord || p.x > kMaxNoiseCoord ||
        p.y < -kMaxNoiseCoord || p.y > kMaxNoiseCoord ||
        p.z < -kMaxNoiseCoord || p.z > kMaxNoiseCoord) {
        return 0.0f;
    }

    const f32 fx = ae::core::det_floor(p.x);
    const f32 fy = ae::core::det_floor(p.y);
    const f32 fz = ae::core::det_floor(p.z);
    const i32 ix = static_cast<i32>(fx);
    const i32 iy = static_cast<i32>(fy);
    const i32 iz = static_cast<i32>(fz);

    f32 ux = p.x - fx;
    f32 uy = p.y - fy;
    f32 uz = p.z - fz;
    ux = ux * ux * (3.0f - 2.0f * ux);
    uy = uy * uy * (3.0f - 2.0f * uy);
    uz = uz * uz * (3.0f - 2.0f * uz);

    auto h01 = [seed](u32 cx, u32 cy, u32 cz) noexcept -> f32 {
        const u32 h = cx * 374761393u +
                      cy * 668265263u +
                      cz * 2147483647u +
                      seed * 1597334677u;
        return static_cast<f32>(hash_u32(h) & 0x00FFFFFFu) * (1.0f / 16777216.0f);
    };
    auto mix = [](f32 a, f32 b, f32 t) noexcept -> f32 { return a + (b - a) * t; };

    const u32 ux0 = static_cast<u32>(ix);
    const u32 uy0 = static_cast<u32>(iy);
    const u32 uz0 = static_cast<u32>(iz);
    const u32 ux1 = ux0 + 1u;
    const u32 uy1 = uy0 + 1u;
    const u32 uz1 = uz0 + 1u;

    const f32 n000 = h01(ux0, uy0, uz0);
    const f32 n100 = h01(ux1, uy0, uz0);
    const f32 n010 = h01(ux0, uy1, uz0);
    const f32 n110 = h01(ux1, uy1, uz0);
    const f32 n001 = h01(ux0, uy0, uz1);
    const f32 n101 = h01(ux1, uy0, uz1);
    const f32 n011 = h01(ux0, uy1, uz1);
    const f32 n111 = h01(ux1, uy1, uz1);

    return mix(mix(mix(n000, n100, ux), mix(n010, n110, ux), uy),
               mix(mix(n001, n101, ux), mix(n011, n111, ux), uy), uz);
}

Vec3 solve_anisotropic_cleavage_normal(const StressFractureInput& in) noexcept {
    const Vec3 e1 = ae::core::normalize_safe(in.principal_tensile_dir, {1.0f, 0.0f, 0.0f});
    const Vec3 f  = ae::core::normalize_safe(in.fiber_axis, {0.0f, 1.0f, 0.0f});

    static constexpr Vec3 kDirs[14] = {
        {1.0f, 0.0f, 0.0f}, {0.0f, 1.0f, 0.0f}, {0.0f, 0.0f, 1.0f},
        {0.70710678f,  0.70710678f, 0.0f}, {0.70710678f, -0.70710678f, 0.0f},
        {0.70710678f, 0.0f,  0.70710678f}, {0.70710678f, 0.0f, -0.70710678f},
        {0.0f, 0.70710678f,  0.70710678f}, {0.0f, 0.70710678f, -0.70710678f},
        { 0.57735027f,  0.57735027f,  0.57735027f},
        { 0.57735027f, -0.57735027f,  0.57735027f},
        { 0.57735027f,  0.57735027f, -0.57735027f},
        {-0.57735027f,  0.57735027f,  0.57735027f},
        {0.85065081f,  0.52573111f,  0.0f}
    };

    f32 best_ratio = -1.0f;
    Vec3 best_n = e1;
    for (const auto& d : kDirs) {
        const Vec3 n = ae::core::normalize_safe(d, {1.0f, 0.0f, 0.0f});
        const f32 ne = ae::core::dot(n, e1);
        const f32 nf = ae::core::dot(n, f);
        const f32 sigma_n = in.sigma_peak_mpa * (0.2f + 0.8f * ne * ne);
        const f32 k_ic    = maxf(1e-4f, in.k_ic_iso * (1.0f + in.grain_anisotropy * nf * nf));
        const f32 ratio   = sigma_n / k_ic;
        if (ratio > best_ratio) {
            best_ratio = ratio;
            best_n = n;
        }
    }
    return best_n;
}

f32 sd_chamfered_box(Vec3 p, Vec3 half_extents, f32 bevel) noexcept {
    const Vec3 b{
        maxf(0.0f, half_extents.x - bevel),
        maxf(0.0f, half_extents.y - bevel),
        maxf(0.0f, half_extents.z - bevel)
    };
    const Vec3 q{absf(p.x) - b.x, absf(p.y) - b.y, absf(p.z) - b.z};
    const f32 ox = maxf(q.x, 0.0f);
    const f32 oy = maxf(q.y, 0.0f);
    const f32 oz = maxf(q.z, 0.0f);
    const f32 out_d = ae::core::det_sqrt((ox * ox + oy * oy) + oz * oz);
    return out_d + minf(maxf(q.x, maxf(q.y, q.z)), 0.0f) - bevel;
}

f32 sd_sphere(Vec3 p, Vec3 center, f32 radius) noexcept {
    const Vec3 d = p - center;
    return ae::core::det_sqrt((d.x * d.x + d.y * d.y) + d.z * d.z) - radius;
}

f32 sd_cylinder_y(Vec3 p, f32 radius, f32 half_height) noexcept {
    const f32 dx = ae::core::det_sqrt(p.x * p.x + p.z * p.z) - radius;
    const f32 dy = absf(p.y) - half_height;
    const f32 ox = maxf(dx, 0.0f);
    const f32 oy = maxf(dy, 0.0f);
    return ae::core::det_sqrt(ox * ox + oy * oy) + minf(maxf(dx, dy), 0.0f);
}

// ============================================================================
// MatterVolume Implementation
// ============================================================================
void MatterVolume::init(const MatterVolumeConfig& cfg) {
    cfg_ = cfg;
    if (cfg_.max_active_bricks == 0u) cfg_.max_active_bricks = 1u;
    if (cfg_.cell_size_m <= 0.0f) cfg_.cell_size_m = 2.0f / 63.0f;

    BrickPoolConfig pcfg{};
    pcfg.max_active_bricks  = cfg_.max_active_bricks;
    pcfg.cell_size_m        = cfg_.cell_size_m;
    pcfg.dormant_idle_ticks = 4u;
    pcfg.activity_epsilon   = 1e-6f;
    grid_.init(pcfg);

    bricks_.assign(cfg_.max_active_bricks, MatterBrick{});
    dc_cache_.assign(cfg_.max_active_bricks, BrickDcCache{});
    dirty_scratch_.assign(cfg_.max_active_bricks, 0u);
    halo_scratch_.assign(cfg_.max_active_bricks, 0u);
    brick_cap_exhausted_ = false;
}

void MatterVolume::clear() noexcept {
    const u32 n = grid_.count();
    for (u32 i = 0u; i < n; ++i) {
        bricks_[i] = MatterBrick{};
        dc_cache_[i].vert_count = 0u;
        dc_cache_[i].extracted  = 0u;
    }
    grid_.clear();
    brick_cap_exhausted_ = false;
}

bool MatterVolume::copy_from(const MatterVolume& other) noexcept {
    if (cfg_.max_active_bricks < other.grid_.count()) {
        brick_cap_exhausted_ = true;
        return false;
    }
    cfg_.cell_size_m      = other.cfg_.cell_size_m;
    cfg_.origin_local     = other.cfg_.origin_local;
    cfg_.density_kg_m3    = other.cfg_.density_kg_m3;
    cfg_.crease_cos_angle = other.cfg_.crease_cos_angle;

    clear();
    brick_cap_exhausted_ = other.brick_cap_exhausted_;
    const u32 n = other.grid_.count();
    for (u32 oi = 0u; oi < n; ++oi) {
        const u32 src_slot = other.grid_.ordered_slot(oi);
        const BrickMeta& sm = other.grid_.meta(src_slot);
        const i32 dst_slot = grid_.allocate_brick(sm.bx, sm.by, sm.bz);
        if (dst_slot < 0) {
            brick_cap_exhausted_ = true;
            return false;
        }
        bricks_[static_cast<u32>(dst_slot)]   = other.bricks_[src_slot];
        dc_cache_[static_cast<u32>(dst_slot)] = other.dc_cache_[src_slot];
    }
    return true;
}

u32 MatterVolume::populate_chamfered_pillar(Vec3 half_extents, f32 bevel, u8 mat_id) {
    const Vec3 pad{cfg_.cell_size_m * 3.0f, cfg_.cell_size_m * 3.0f, cfg_.cell_size_m * 3.0f};
    return populate_from_sdf(
        Vec3{-half_extents.x, -half_extents.y, -half_extents.z} - pad,
        half_extents + pad,
        mat_id,
        [half_extents, bevel](Vec3 p) noexcept {
            return sd_chamfered_box(p, half_extents, bevel);
        });
}

u32 MatterVolume::populate_sphere(Vec3 center, f32 radius, u8 mat_id) {
    const f32 rpad = radius + cfg_.cell_size_m * 3.0f;
    return populate_from_sdf(
        center - Vec3{rpad, rpad, rpad},
        center + Vec3{rpad, rpad, rpad},
        mat_id,
        [center, radius](Vec3 p) noexcept {
            return sd_sphere(p, center, radius);
        });
}

void MatterVolume::ensure_negative_halos() noexcept {
    // Copy current brick slots into scratch list so allocating halo bricks doesn't perturb iteration
    const u32 initial_count = grid_.count();
    for (u32 oi = 0u; oi < initial_count; ++oi) {
        halo_scratch_[oi] = grid_.ordered_slot(oi);
    }

    for (u32 i = 0u; i < initial_count; ++i) {
        const u32 slot = halo_scratch_[i];
        const MatterBrick& br = bricks_[slot];
        if (br.has_solid == 0u) continue;

        bool neg_x0 = false, neg_y0 = false, neg_z0 = false;
        for (i32 lz = 0; lz < kBrickDim; ++lz) {
            for (i32 ly = 0; ly < kBrickDim; ++ly) {
                for (i32 lx = 0; lx < kBrickDim; ++lx) {
                    if (br.sdf[cell_index(lx, ly, lz)] < 0.0f) {
                        if (lx == 0) neg_x0 = true;
                        if (ly == 0) neg_y0 = true;
                        if (lz == 0) neg_z0 = true;
                    }
                }
            }
        }
        if (!neg_x0 && !neg_y0 && !neg_z0) continue;

        const BrickMeta bm = grid_.meta(slot);
        for (i32 ez = 0; ez <= (neg_z0 ? 1 : 0); ++ez) {
            for (i32 ey = 0; ey <= (neg_y0 ? 1 : 0); ++ey) {
                for (i32 ex = 0; ex <= (neg_x0 ? 1 : 0); ++ex) {
                    if (ex == 0 && ey == 0 && ez == 0) continue;
                    bool created = false;
                    const i32 hslot = grid_.allocate_brick(bm.bx - ex, bm.by - ey, bm.bz - ez, &created);
                    if (hslot < 0) {
                        brick_cap_exhausted_ = true;
                    } else if (created) {
                        MatterBrick& hbr = bricks_[static_cast<u32>(hslot)];
                        for (i32 c = 0; c < kBrickCells; ++c) {
                            hbr.sdf[c]      = 1.0f;
                            hbr.orig_sdf[c] = 1.0f;
                            hbr.mat_id[c]   = 0u;
                            hbr.cut_mask[c] = 0u;
                        }
                        hbr.dirty_flag = 1u;
                        hbr.has_solid  = 0u;
                        dc_cache_[static_cast<u32>(hslot)].extracted = 0u;
                    }
                }
            }
        }
    }
}

f32 MatterVolume::sample_sdf_node(i32 gx, i32 gy, i32 gz) const noexcept {
    const i32 bx = floor_div8(gx);
    const i32 by = floor_div8(gy);
    const i32 bz = floor_div8(gz);
    const i32 slot = grid_.find_slot(bx, by, bz);
    if (slot < 0) {
        return 1.0f; // strictly positive exterior outside sparse bricks
    }
    const i32 lx = gx - (bx << 3);
    const i32 ly = gy - (by << 3);
    const i32 lz = gz - (bz << 3);
    return bricks_[static_cast<u32>(slot)].sdf[cell_index(lx, ly, lz)];
}

f32 MatterVolume::sample_sdf_trilinear(Vec3 local_pos) const noexcept {
    const f32 inv_h = 1.0f / cfg_.cell_size_m;
    const f32 fx = (local_pos.x - cfg_.origin_local.x) * inv_h;
    const f32 fy = (local_pos.y - cfg_.origin_local.y) * inv_h;
    const f32 fz = (local_pos.z - cfg_.origin_local.z) * inv_h;

    const f32 flx = ae::core::det_floor(fx);
    const f32 fly = ae::core::det_floor(fy);
    const f32 flz = ae::core::det_floor(fz);

    const i32 gx = static_cast<i32>(flx);
    const i32 gy = static_cast<i32>(fly);
    const i32 gz = static_cast<i32>(flz);

    const f32 tx = fx - flx;
    const f32 ty = fy - fly;
    const f32 tz = fz - flz;

    auto mix = [](f32 a, f32 b, f32 t) noexcept -> f32 { return a + (b - a) * t; };

    const f32 c000 = sample_sdf_node(gx,     gy,     gz);
    const f32 c100 = sample_sdf_node(gx + 1, gy,     gz);
    const f32 c010 = sample_sdf_node(gx,     gy + 1, gz);
    const f32 c110 = sample_sdf_node(gx + 1, gy + 1, gz);
    const f32 c001 = sample_sdf_node(gx,     gy,     gz + 1);
    const f32 c101 = sample_sdf_node(gx + 1, gy,     gz + 1);
    const f32 c011 = sample_sdf_node(gx,     gy + 1, gz + 1);
    const f32 c111 = sample_sdf_node(gx + 1, gy + 1, gz + 1);

    return mix(mix(mix(c000, c100, tx), mix(c010, c110, tx), ty),
               mix(mix(c001, c101, tx), mix(c011, c111, tx), ty), tz);
}

Vec3 MatterVolume::eval_sdf_gradient(Vec3 local_pos) const noexcept {
    const f32 e = 0.5f * cfg_.cell_size_m;
    const f32 gx = sample_sdf_trilinear({local_pos.x + e, local_pos.y, local_pos.z}) -
                   sample_sdf_trilinear({local_pos.x - e, local_pos.y, local_pos.z});
    const f32 gy = sample_sdf_trilinear({local_pos.x, local_pos.y + e, local_pos.z}) -
                   sample_sdf_trilinear({local_pos.x, local_pos.y - e, local_pos.z});
    const f32 gz = sample_sdf_trilinear({local_pos.x, local_pos.y, local_pos.z + e}) -
                   sample_sdf_trilinear({local_pos.x, local_pos.y, local_pos.z - e});
    return ae::core::normalize_safe({gx, gy, gz}, {0.0f, 1.0f, 0.0f});
}

f32 MatterVolume::eval_plane_crack_sdf(Vec3 p, const CleavePlane& plane, Vec3 unit_n) const noexcept {
    const f32 plane_d = ae::core::dot(p - plane.point, unit_n);
    if (plane.roughness_amp <= 0.0f) {
        return plane_d;
    }
    // Anisotropic coordinate scaling along fiber_axis (fibrous materials splinter along grain)
    Vec3 q = p;
    if (plane.grain_anisotropy > 0.0f) {
        const Vec3 f = ae::core::normalize_safe(plane.fiber_axis, {0.0f, 1.0f, 0.0f});
        const f32 along = ae::core::dot(p, f);
        const Vec3 perp = p - f * along;
        const f32 stretch = 1.0f / (1.0f + plane.grain_anisotropy * 1.5f);
        q = perp * (1.0f + plane.grain_anisotropy * 0.4f) + f * (along * stretch);
    }
    const f32 n1 = det_vnoise3(q * 6.5f, plane.seed) - 0.5f;
    const f32 n2 = det_vnoise3(q * 14.0f, plane.seed + 31u) - 0.5f;
    return plane_d + plane.roughness_amp * (n1 + 0.45f * n2);
}

f32 MatterVolume::eval_blade_box_sdf(Vec3 p, const CleaveBladeBox& blade) const noexcept {
    const Vec3 d = p - blade.center;
    const Vec3 u = ae::core::normalize_safe(blade.axis_u, {1.0f, 0.0f, 0.0f});
    const Vec3 v = ae::core::normalize_safe(blade.axis_v, {0.0f, 1.0f, 0.0f});
    const Vec3 w = ae::core::normalize_safe(blade.axis_w, {0.0f, 0.0f, 1.0f});
    const Vec3 lp{ae::core::dot(d, u), ae::core::dot(d, v), ae::core::dot(d, w)};
    const Vec3 q{
        absf(lp.x) - blade.half_extents.x,
        absf(lp.y) - blade.half_extents.y,
        absf(lp.z) - blade.half_extents.z
    };
    const f32 ox = maxf(q.x, 0.0f);
    const f32 oy = maxf(q.y, 0.0f);
    const f32 oz = maxf(q.z, 0.0f);
    f32 sd = ae::core::det_sqrt((ox * ox + oy * oy) + oz * oz) + minf(maxf(q.x, maxf(q.y, q.z)), 0.0f);
    if (blade.roughness_amp > 0.0f) {
        Vec3 np = p;
        if (blade.grain_anisotropy > 0.0f) {
            const Vec3 f = ae::core::normalize_safe(blade.fiber_axis, {0.0f, 1.0f, 0.0f});
            const f32 along = ae::core::dot(p, f);
            np = (p - f * along) * (1.0f + blade.grain_anisotropy * 0.4f) +
                 f * (along / (1.0f + blade.grain_anisotropy * 1.5f));
        }
        sd += blade.roughness_amp * (det_vnoise3(np * 8.0f, blade.seed) - 0.5f);
    }
    return sd;
}

void MatterVolume::mark_brick_and_neg_neighbors_dirty(u32 slot) noexcept {
    bricks_[slot].dirty_flag = 1u;
    const BrickMeta& bm = grid_.meta(slot);
    // Mark negative-offset neighbors whose border cells (lx=7 / ly=7 / lz=7) sample our border nodes
    for (i32 ez = -1; ez <= 0; ++ez) {
        for (i32 ey = -1; ey <= 0; ++ey) {
            for (i32 ex = -1; ex <= 0; ++ex) {
                if (ex == 0 && ey == 0 && ez == 0) continue;
                const i32 nb = bm.nbr26[nbr26_index(ex, ey, ez)];
                if (nb >= 0) {
                    bricks_[static_cast<u32>(nb)].dirty_flag = 1u;
                }
            }
        }
    }
}

CleaveStats MatterVolume::apply_halfspace_cleave(const CleavePlane& plane, f32 side) noexcept {
    CleaveStats st{};
    st.active_bricks = grid_.count();
    const Vec3 unit_n = ae::core::normalize_safe(plane.normal, {1.0f, 0.0f, 0.0f});
    const f32 sgn = (side >= 0.0f) ? 1.0f : -1.0f;
    const f32 brick_diag = static_cast<f32>(kBrickDim) * cfg_.cell_size_m * 0.8660254f +
                           absf(plane.roughness_amp) + 2.0f * cfg_.cell_size_m;
    const f32 cut_band = 2.0f * cfg_.cell_size_m;

    const u32 n = grid_.count();
    for (u32 oi = 0u; oi < n; ++oi) {
        const u32 slot = grid_.ordered_slot(oi);
        const BrickMeta& bm = grid_.meta(slot);
        MatterBrick& br = bricks_[slot];
        if (br.has_solid == 0u) continue;

        const Vec3 c = node_to_local(bm.bx * kBrickDim + 4, bm.by * kBrickDim + 4, bm.bz * kBrickDim + 4);
        const f32 plane_c = ae::core::dot(c - plane.point, unit_n) * sgn;
        // Strictly on the kept side -> ZERO mutation, brick stays clean!
        if (plane_c < -brick_diag) continue;

        bool mutated = false;
        u32 solid_found = 0u;
        for (i32 lz = 0; lz < kBrickDim; ++lz) {
            const i32 gz = bm.bz * kBrickDim + lz;
            for (i32 ly = 0; ly < kBrickDim; ++ly) {
                const i32 gy = bm.by * kBrickDim + ly;
                for (i32 lx = 0; lx < kBrickDim; ++lx) {
                    const i32 gx = bm.bx * kBrickDim + lx;
                    const i32 idx = cell_index(lx, ly, lz);
                    const f32 old_d = br.sdf[idx];
                    const f32 cd = eval_plane_crack_sdf(node_to_local(gx, gy, gz), plane, unit_n) * sgn;
                    if (cd > old_d) {
                        br.sdf[idx] = cd;
                        mutated = true;
                        if (absf(cd) <= cut_band && br.orig_sdf[idx] < -0.25f * cfg_.cell_size_m) {
                            br.cut_mask[idx] = static_cast<u8>(1u | ((plane.cut_channel & 0x7Fu) << 1u));
                            if (plane.cut_material_id != kKeepUnderlyingMaterial) {
                                br.mat_id[idx] = plane.cut_material_id;
                            }
                        }
                    } else if (absf(cd) <= cut_band && br.orig_sdf[idx] < -0.25f * cfg_.cell_size_m && old_d < 0.0f) {
                        br.cut_mask[idx] = static_cast<u8>(1u | ((plane.cut_channel & 0x7Fu) << 1u));
                        if (plane.cut_material_id != kKeepUnderlyingMaterial) {
                            br.mat_id[idx] = plane.cut_material_id;
                        }
                    }
                    if (br.sdf[idx] < 0.0f) solid_found = 1u;
                }
            }
        }
        br.has_solid = solid_found;
        if (mutated) {
            ++st.dirty_bricks;
            mark_brick_and_neg_neighbors_dirty(slot);
        }
    }

    st.saddles_resolved    = resolve_checkerboard_saddles();
    st.brick_cap_exhausted = brick_cap_exhausted_;
    return st;
}

CleaveStats MatterVolume::apply_kerf_plane_cleave(const CleavePlane& plane) noexcept {
    CleaveStats st{};
    st.active_bricks = grid_.count();
    const Vec3 unit_n = ae::core::normalize_safe(plane.normal, {1.0f, 0.0f, 0.0f});
    const f32 kerf = maxf(plane.kerf_half_width, 0.85f * cfg_.cell_size_m);
    const f32 brick_diag = static_cast<f32>(kBrickDim) * cfg_.cell_size_m * 0.8660254f +
                           kerf + absf(plane.roughness_amp) + 2.0f * cfg_.cell_size_m;
    const f32 cut_band = 2.0f * cfg_.cell_size_m;

    const u32 n = grid_.count();
    for (u32 oi = 0u; oi < n; ++oi) {
        const u32 slot = grid_.ordered_slot(oi);
        const BrickMeta& bm = grid_.meta(slot);
        MatterBrick& br = bricks_[slot];
        if (br.has_solid == 0u) continue;

        const Vec3 c = node_to_local(bm.bx * kBrickDim + 4, bm.by * kBrickDim + 4, bm.bz * kBrickDim + 4);
        const f32 dist_c = absf(ae::core::dot(c - plane.point, unit_n));
        if (dist_c > brick_diag) continue; // untouched brick!

        bool mutated = false;
        u32 solid_found = 0u;
        for (i32 lz = 0; lz < kBrickDim; ++lz) {
            const i32 gz = bm.bz * kBrickDim + lz;
            for (i32 ly = 0; ly < kBrickDim; ++ly) {
                const i32 gy = bm.by * kBrickDim + ly;
                for (i32 lx = 0; lx < kBrickDim; ++lx) {
                    const i32 gx = bm.bx * kBrickDim + lx;
                    const i32 idx = cell_index(lx, ly, lz);
                    const f32 old_d = br.sdf[idx];
                    // Slab SDF: negative inside slab [-kerf, +kerf]; subtract slab => max(old_d, kerf - |crack_d|)
                    const f32 crack_d = eval_plane_crack_sdf(node_to_local(gx, gy, gz), plane, unit_n);
                    const f32 cut_d = kerf - absf(crack_d);
                    if (cut_d > old_d) {
                        br.sdf[idx] = cut_d;
                        mutated = true;
                        if (absf(cut_d) <= cut_band && br.orig_sdf[idx] < -0.25f * cfg_.cell_size_m) {
                            br.cut_mask[idx] = static_cast<u8>(1u | ((plane.cut_channel & 0x7Fu) << 1u));
                            if (plane.cut_material_id != kKeepUnderlyingMaterial) {
                                br.mat_id[idx] = plane.cut_material_id;
                            }
                        }
                    } else if (absf(cut_d) <= cut_band && br.orig_sdf[idx] < -0.25f * cfg_.cell_size_m && old_d < 0.0f) {
                        br.cut_mask[idx] = static_cast<u8>(1u | ((plane.cut_channel & 0x7Fu) << 1u));
                        if (plane.cut_material_id != kKeepUnderlyingMaterial) {
                            br.mat_id[idx] = plane.cut_material_id;
                        }
                    }
                    if (br.sdf[idx] < 0.0f) solid_found = 1u;
                }
            }
        }
        br.has_solid = solid_found;
        if (mutated) {
            ++st.dirty_bricks;
            mark_brick_and_neg_neighbors_dirty(slot);
        }
    }

    st.saddles_resolved    = resolve_checkerboard_saddles();
    st.brick_cap_exhausted = brick_cap_exhausted_;
    return st;
}

CleaveStats MatterVolume::apply_blade_box_cleave(const CleaveBladeBox& blade) noexcept {
    CleaveStats st{};
    st.active_bricks = grid_.count();
    const f32 brick_diag = static_cast<f32>(kBrickDim) * cfg_.cell_size_m * 0.8660254f +
                           absf(blade.roughness_amp) + 2.0f * cfg_.cell_size_m;
    const f32 cut_band = 2.0f * cfg_.cell_size_m;

    const u32 n = grid_.count();
    for (u32 oi = 0u; oi < n; ++oi) {
        const u32 slot = grid_.ordered_slot(oi);
        const BrickMeta& bm = grid_.meta(slot);
        MatterBrick& br = bricks_[slot];
        if (br.has_solid == 0u) continue;

        const Vec3 c = node_to_local(bm.bx * kBrickDim + 4, bm.by * kBrickDim + 4, bm.bz * kBrickDim + 4);
        const f32 blade_c = eval_blade_box_sdf(c, blade);
        if (blade_c > brick_diag) continue; // brick far outside blade sweep box!

        bool mutated = false;
        u32 solid_found = 0u;
        for (i32 lz = 0; lz < kBrickDim; ++lz) {
            const i32 gz = bm.bz * kBrickDim + lz;
            for (i32 ly = 0; ly < kBrickDim; ++ly) {
                const i32 gy = bm.by * kBrickDim + ly;
                for (i32 lx = 0; lx < kBrickDim; ++lx) {
                    const i32 gx = bm.bx * kBrickDim + lx;
                    const i32 idx = cell_index(lx, ly, lz);
                    const f32 old_d = br.sdf[idx];
                    // Subtract blade box: max(old_d, -sd_blade_box(p))
                    const f32 cut_d = -eval_blade_box_sdf(node_to_local(gx, gy, gz), blade);
                    if (cut_d > old_d) {
                        br.sdf[idx] = cut_d;
                        mutated = true;
                        if (absf(cut_d) <= cut_band && br.orig_sdf[idx] < -0.25f * cfg_.cell_size_m) {
                            br.cut_mask[idx] = static_cast<u8>(1u | ((blade.cut_channel & 0x7Fu) << 1u));
                            if (blade.cut_material_id != kKeepUnderlyingMaterial) {
                                br.mat_id[idx] = blade.cut_material_id;
                            }
                        }
                    } else if (absf(cut_d) <= cut_band && br.orig_sdf[idx] < -0.25f * cfg_.cell_size_m && old_d < 0.0f) {
                        br.cut_mask[idx] = static_cast<u8>(1u | ((blade.cut_channel & 0x7Fu) << 1u));
                        if (blade.cut_material_id != kKeepUnderlyingMaterial) {
                            br.mat_id[idx] = blade.cut_material_id;
                        }
                    }
                    if (br.sdf[idx] < 0.0f) solid_found = 1u;
                }
            }
        }
        br.has_solid = solid_found;
        if (mutated) {
            ++st.dirty_bricks;
            mark_brick_and_neg_neighbors_dirty(slot);
        }
    }

    st.saddles_resolved    = resolve_checkerboard_saddles();
    st.brick_cap_exhausted = brick_cap_exhausted_;
    return st;
}

u32 MatterVolume::resolve_checkerboard_saddles() noexcept {
    // Monotone checkerboard-face elimination:
    // Any grid face with alternating signs (-, +, -, +) causes 4 dual quads to share one dual edge
    // (non-manifold edge). Flipping the shallower negative corner of that face to +1e-5f strictly
    // decreases the total count of negative nodes, guaranteeing finite termination and 0 checkerboard
    // faces everywhere -> provably nm == 0 && open == 0!
    constexpr f32 kPosEps = 1e-5f;
    u32 total_fixed = 0u;
    const u32 n = grid_.count();

    auto resolve_face = [&](i32 ax, i32 ay, i32 az,
                            i32 bx, i32 by, i32 bz,
                            i32 cx, i32 cy, i32 cz,
                            i32 dx, i32 dy, i32 dz) noexcept -> bool {
        const f32 va = sample_sdf_node(ax, ay, az);
        const f32 vb = sample_sdf_node(bx, by, bz);
        const f32 vc = sample_sdf_node(cx, cy, cz);
        const f32 vd = sample_sdf_node(dx, dy, dz);
        const bool sa = (va < 0.0f);
        const bool sb = (vb < 0.0f);
        const bool sc = (vc < 0.0f);
        const bool sd = (vd < 0.0f);
        // Diagonal pairs are (a, d) and (b, c)
        if (!(sa == sd && sb == sc && sa != sb)) {
            return false;
        }
        // Choose the shallower negative diagonal corner to promote to +kPosEps
        i32 tx = ax, ty = ay, tz = az;
        if (sa) {
            // a and d are negative; pick the one closer to 0 (larger value)
            if (vd > va) { tx = dx; ty = dy; tz = dz; }
        } else {
            // b and c are negative
            tx = bx; ty = by; tz = bz;
            if (vc > vb) { tx = cx; ty = cy; tz = cz; }
        }
        const i32 tbx = floor_div8(tx), tby = floor_div8(ty), tbz = floor_div8(tz);
        const i32 tslot = grid_.find_slot(tbx, tby, tbz);
        if (tslot >= 0) {
            const i32 tlx = tx - (tbx << 3);
            const i32 tly = ty - (tby << 3);
            const i32 tlz = tz - (tbz << 3);
            bricks_[static_cast<u32>(tslot)].sdf[cell_index(tlx, tly, tlz)] = kPosEps;
            mark_brick_and_neg_neighbors_dirty(static_cast<u32>(tslot));
            return true;
        }
        return false;
    };

    auto is_cube_subset_connected = [](u32 mask) noexcept -> bool {
        if (mask == 0u) return true;
        u32 seed = 0u;
        for (u32 b = 0u; b < 8u; ++b) {
            if ((mask & (1u << b)) != 0u) {
                seed = (1u << b);
                break;
            }
        }
        u32 reached = seed;
        for (u32 iter = 0u; iter < 8u; ++iter) {
            u32 next = reached;
            for (u32 b = 0u; b < 8u; ++b) {
                if ((reached & (1u << b)) == 0u) continue;
                next |= (1u << (b ^ 1u)) | (1u << (b ^ 2u)) | (1u << (b ^ 4u));
            }
            next &= mask;
            if (next == reached) break;
            reached = next;
        }
        return reached == mask;
    };

    auto resolve_cell_pinch = [&](i32 gx, i32 gy, i32 gz) noexcept -> bool {
        f32 vals[8];
        u32 neg_mask = 0u;
        for (u32 b = 0u; b < 8u; ++b) {
            const i32 cx = gx + static_cast<i32>(b & 1u);
            const i32 cy = gy + static_cast<i32>((b >> 1u) & 1u);
            const i32 cz = gz + static_cast<i32>((b >> 2u) & 1u);
            vals[b] = sample_sdf_node(cx, cy, cz);
            if (vals[b] < 0.0f) neg_mask |= (1u << b);
        }
        if (neg_mask == 0u || neg_mask == 0xFFu) return false;
        const u32 pos_mask = (~neg_mask) & 0xFFu;
        if (is_cube_subset_connected(neg_mask) && is_cube_subset_connected(pos_mask)) {
            return false;
        }
        u32 best_b = 0xFFu;
        f32 best_v = -1e30f;
        for (u32 b = 0u; b < 8u; ++b) {
            if ((neg_mask & (1u << b)) != 0u && vals[b] > best_v) {
                best_v = vals[b];
                best_b = b;
            }
        }
        if (best_b >= 8u) return false;
        const i32 tx = gx + static_cast<i32>(best_b & 1u);
        const i32 ty = gy + static_cast<i32>((best_b >> 1u) & 1u);
        const i32 tz = gz + static_cast<i32>((best_b >> 2u) & 1u);
        const i32 tbx = floor_div8(tx), tby = floor_div8(ty), tbz = floor_div8(tz);
        const i32 tslot = grid_.find_slot(tbx, tby, tbz);
        if (tslot >= 0) {
            const i32 tlx = tx - (tbx << 3);
            const i32 tly = ty - (tby << 3);
            const i32 tlz = tz - (tbz << 3);
            bricks_[static_cast<u32>(tslot)].sdf[cell_index(tlx, tly, tlz)] = kPosEps;
            mark_brick_and_neg_neighbors_dirty(static_cast<u32>(tslot));
            return true;
        }
        return false;
    };

    for (u32 pass = 0u; pass < 32u; ++pass) {
        u32 fixed_this_pass = 0u;
        for (u32 oi = 0u; oi < n; ++oi) {
            const u32 slot = grid_.ordered_slot(oi);
            const BrickMeta& bm = grid_.meta(slot);
            for (i32 lz = 0; lz < kBrickDim; ++lz) {
                const i32 gz = bm.bz * kBrickDim + lz;
                for (i32 ly = 0; ly < kBrickDim; ++ly) {
                    const i32 gy = bm.by * kBrickDim + ly;
                    for (i32 lx = 0; lx < kBrickDim; ++lx) {
                        const i32 gx = bm.bx * kBrickDim + lx;
                        // XY face: (gx,gy,gz), (gx+1,gy,gz), (gx,gy+1,gz), (gx+1,gy+1,gz)
                        if (resolve_face(gx, gy, gz, gx + 1, gy, gz, gx, gy + 1, gz, gx + 1, gy + 1, gz)) {
                            ++fixed_this_pass;
                        }
                        // XZ face: (gx,gy,gz), (gx+1,gy,gz), (gx,gy,gz+1), (gx+1,gy,gz+1)
                        if (resolve_face(gx, gy, gz, gx + 1, gy, gz, gx, gy, gz + 1, gx + 1, gy, gz + 1)) {
                            ++fixed_this_pass;
                        }
                        // YZ face: (gx,gy,gz), (gx,gy+1,gz), (gx,gy,gz+1), (gx,gy+1,gz+1)
                        if (resolve_face(gx, gy, gz, gx, gy + 1, gz, gx, gy, gz + 1, gx, gy + 1, gz + 1)) {
                            ++fixed_this_pass;
                        }
                        // 3D cell vertex-pinch resolution (disconnected neg or pos cube components)
                        if (resolve_cell_pinch(gx, gy, gz)) {
                            ++fixed_this_pass;
                        }
                    }
                }
            }
        }
        total_fixed += fixed_this_pass;
        if (fixed_this_pass == 0u) break;
    }
    return total_fixed;
}

void MatterVolume::extract_single_brick(u32 slot) noexcept {
    const BrickMeta& bm = grid_.meta(slot);
    BrickDcCache& cache = dc_cache_[slot];
    cache.vert_count = 0u;
    cache.extracted  = 1u;

    static constexpr i32 kEdges[12][2] = {
        {0, 1}, {2, 3}, {4, 5}, {6, 7},
        {0, 2}, {1, 3}, {4, 6}, {5, 7},
        {0, 4}, {1, 5}, {2, 6}, {3, 7}
    };
    static constexpr i32 kOff[8][3] = {
        {0, 0, 0}, {1, 0, 0}, {0, 1, 0}, {1, 1, 0},
        {0, 0, 1}, {1, 0, 1}, {0, 1, 1}, {1, 1, 1}
    };

    auto fetch_corner = [&](i32 lx, i32 ly, i32 lz, f32& out_sdf, f32& out_orig, u8& out_mat, u8& out_cut) noexcept {
        const i32 dx = (lx >= kBrickDim) ? 1 : 0;
        const i32 dy = (ly >= kBrickDim) ? 1 : 0;
        const i32 dz = (lz >= kBrickDim) ? 1 : 0;
        u32 target_slot = slot;
        if (dx != 0 || dy != 0 || dz != 0) {
            const i32 nb = bm.nbr26[nbr26_index(dx, dy, dz)];
            if (nb < 0) {
                out_sdf  = 1.0f;
                out_orig = 1.0f;
                out_mat  = 0u;
                out_cut  = 0u;
                return;
            }
            target_slot = static_cast<u32>(nb);
        }
        const i32 c = cell_index(lx & 7, ly & 7, lz & 7);
        const MatterBrick& tbr = bricks_[target_slot];
        out_sdf  = tbr.sdf[c];
        out_orig = tbr.orig_sdf[c];
        out_mat  = tbr.mat_id[c];
        out_cut  = tbr.cut_mask[c];
    };

    for (i32 lz = 0; lz < kBrickDim; ++lz) {
        const i32 gz = bm.bz * kBrickDim + lz;
        for (i32 ly = 0; ly < kBrickDim; ++ly) {
            const i32 gy = bm.by * kBrickDim + ly;
            for (i32 lx = 0; lx < kBrickDim; ++lx) {
                const i32 gx = bm.bx * kBrickDim + lx;
                const i32 ci = cell_index(lx, ly, lz);

                f32 v[8];
                f32 orig_v[8];
                u8  mat_v[8];
                u8  cut_v[8];
                u32 mask = 0u;
                for (u32 k = 0u; k < 8u; ++k) {
                    fetch_corner(lx + kOff[k][0], ly + kOff[k][1], lz + kOff[k][2],
                                 v[k], orig_v[k], mat_v[k], cut_v[k]);
                    if (v[k] < 0.0f) mask |= (1u << k);
                }
                if (mask == 0u || mask == 255u) {
                    cache.cell_local_vert[ci] = -1;
                    continue;
                }

                QefAccum qef;
                f32 orig_sum = 0.0f;
                u32 crossing_count = 0u;
                u32 cut_votes = 0u;
                u8  chosen_mat = 0u;
                u8  chosen_cut_chan = 0u;
                bool has_mat = false;

                for (u32 e = 0u; e < 12u; ++e) {
                    const i32 a = kEdges[e][0];
                    const i32 b = kEdges[e][1];
                    const bool sa = (v[a] < 0.0f);
                    const bool sb = (v[b] < 0.0f);
                    if (sa == sb) continue;

                    const f32 denom = v[a] - v[b];
                    const f32 t = (absf(denom) > 1e-12f) ? clampf(v[a] / denom, 0.0f, 1.0f) : 0.5f;
                    const Vec3 pa = node_to_local(gx + kOff[a][0], gy + kOff[a][1], gz + kOff[a][2]);
                    const Vec3 pb = node_to_local(gx + kOff[b][0], gy + kOff[b][1], gz + kOff[b][2]);
                    const Vec3 ep = pa + (pb - pa) * t;
                    qef.add(ep, eval_sdf_gradient(ep));

                    orig_sum += orig_v[a] + (orig_v[b] - orig_v[a]) * t;
                    ++crossing_count;

                    const i32 inside_c = sa ? a : b;
                    if (!has_mat) {
                        chosen_mat = mat_v[inside_c];
                        has_mat = true;
                    }
                    if ((cut_v[a] & 1u) != 0u || (cut_v[b] & 1u) != 0u) {
                        ++cut_votes;
                        const i32 cut_c = ((cut_v[inside_c] & 1u) != 0u)
                                              ? inside_c
                                              : (((cut_v[a] & 1u) != 0u) ? a : b);
                        chosen_cut_chan = static_cast<u8>(cut_v[cut_c] >> 1u);
                        chosen_mat      = mat_v[cut_c];
                    }
                }

                const Vec3 cmin = node_to_local(gx, gy, gz);
                const Vec3 vp   = qef.solve(cmin, cfg_.cell_size_m);
                const Vec3 vn   = eval_sdf_gradient(vp);
                const f32  od   = (crossing_count > 0u) ? (orig_sum / static_cast<f32>(crossing_count)) : 0.0f;
                const u8   exp  = (cut_votes > 0u && od < -0.15f * cfg_.cell_size_m) ? 1u : 0u;

                const u32 lv = cache.vert_count++;
                cache.cell_local_vert[ci] = static_cast<i16>(lv);
                cache.verts[lv] = MatterVertex{
                    vp,
                    vn,
                    od,
                    chosen_mat,
                    exp,
                    exp ? chosen_cut_chan : static_cast<u8>(0u),
                    0u
                };
            }
        }
    }

    bricks_[slot].dirty_flag = 0u;
}

u32 MatterVolume::dirty_brick_count() const noexcept {
    u32 cnt = 0u;
    const u32 n = grid_.count();
    for (u32 oi = 0u; oi < n; ++oi) {
        const u32 slot = grid_.ordered_slot(oi);
        if (bricks_[slot].dirty_flag != 0u || dc_cache_[slot].extracted == 0u) {
            ++cnt;
        }
    }
    return cnt;
}

u32 MatterVolume::extract_dirty_bricks(u32 threads) {
    u32 dirty_n = 0u;
    const u32 n = grid_.count();
    for (u32 oi = 0u; oi < n; ++oi) {
        const u32 slot = grid_.ordered_slot(oi);
        if (bricks_[slot].dirty_flag != 0u || dc_cache_[slot].extracted == 0u) {
            dirty_scratch_[dirty_n++] = slot;
        }
    }
    if (dirty_n == 0u) return 0u;

    const u32 eff_threads = std::clamp<u32>(threads, 1u, ae::core::kThreadPoolMaxWorkers);
    if (eff_threads <= 1u || dirty_n < 4u) {
        for (u32 i = 0u; i < dirty_n; ++i) {
            extract_single_brick(dirty_scratch_[i]);
        }
    } else {
        auto& pool = ae::core::shared_deterministic_pool(eff_threads);
        pool.parallel_for_static_ranges(dirty_n, eff_threads, [&](u32 /*wid*/, usize b, usize e) {
            for (usize i = b; i < e; ++i) {
                extract_single_brick(dirty_scratch_[i]);
            }
        });
    }
    return dirty_n;
}

FragmentAssembly MatterVolume::assemble_fragments() const {
    FragmentAssembly out{};
    out.brick_cap_exhausted = brick_cap_exhausted_;
    const u32 n = grid_.count();
    if (n == 0u) return out;

    // 1. Prefix-sum global vertex offsets in strict ascending 64-bit Morton order
    std::vector<u32> vert_base(grid_.capacity(), 0u);
    u32 total_v = 0u;
    for (u32 oi = 0u; oi < n; ++oi) {
        const u32 slot = grid_.ordered_slot(oi);
        vert_base[slot] = total_v;
        total_v += dc_cache_[slot].vert_count;
    }
    if (total_v == 0u) return out;

    std::vector<MatterVertex> all_verts(total_v);
    for (u32 oi = 0u; oi < n; ++oi) {
        const u32 slot = grid_.ordered_slot(oi);
        const BrickDcCache& cache = dc_cache_[slot];
        if (cache.vert_count > 0u) {
            std::memcpy(&all_verts[vert_base[slot]], cache.verts,
                        static_cast<usize>(cache.vert_count) * sizeof(MatterVertex));
        }
    }

    auto lookup_cell_vert = [&](u32 base_slot, i32 lx, i32 ly, i32 lz) noexcept -> i32 {
        i32 dx = 0, dy = 0, dz = 0;
        if (lx < 0)      { dx = -1; lx += kBrickDim; }
        else if (lx > 7) { dx =  1; lx -= kBrickDim; }
        if (ly < 0)      { dy = -1; ly += kBrickDim; }
        else if (ly > 7) { dy =  1; ly -= kBrickDim; }
        if (lz < 0)      { dz = -1; lz += kBrickDim; }
        else if (lz > 7) { dz =  1; lz -= kBrickDim; }

        u32 tslot = base_slot;
        if (dx != 0 || dy != 0 || dz != 0) {
            const i32 nb = grid_.meta(base_slot).nbr26[nbr26_index(dx, dy, dz)];
            if (nb < 0) return -1;
            tslot = static_cast<u32>(nb);
        }
        const i16 lv = dc_cache_[tslot].cell_local_vert[cell_index(lx, ly, lz)];
        if (lv < 0) return -1;
        return static_cast<i32>(vert_base[tslot] + static_cast<u32>(lv));
    };

    // 2. Emit dual quads across every sign-changing grid edge in strict Morton order
    std::vector<MatterTriangle> all_tris;
    all_tris.reserve(static_cast<usize>(total_v) * 2u);

    auto emit_quad = [&](i32 v0, i32 v1, i32 v2, i32 v3, bool flip) {
        if (v0 < 0 || v1 < 0 || v2 < 0 || v3 < 0) return;
        const u32 u0 = static_cast<u32>(v0);
        const u32 u1 = static_cast<u32>(v1);
        const u32 u2 = static_cast<u32>(v2);
        const u32 u3 = static_cast<u32>(v3);

        auto push_tri = [&](u32 a, u32 b, u32 c) {
            MatterTriangle t{};
            t.v[0] = a;
            t.v[1] = b;
            t.v[2] = c;
            const auto& va = all_verts[a];
            const auto& vb = all_verts[b];
            const auto& vc = all_verts[c];
            const u32 exp_votes = static_cast<u32>(va.cut_exposed) +
                                  static_cast<u32>(vb.cut_exposed) +
                                  static_cast<u32>(vc.cut_exposed);
            t.cut_exposed = (exp_votes >= 2u) ? 1u : 0u;
            if (t.cut_exposed) {
                t.cut_channel = va.cut_exposed ? va.cut_channel
                                               : (vb.cut_exposed ? vb.cut_channel : vc.cut_channel);
                t.mat_id = va.cut_exposed ? va.mat_id
                                          : (vb.cut_exposed ? vb.mat_id : vc.mat_id);
            } else {
                t.cut_channel = 0u;
                t.mat_id = va.mat_id;
            }
            all_tris.push_back(t);
        };

        if (!flip) {
            push_tri(u0, u1, u2);
            push_tri(u0, u2, u3);
        } else {
            push_tri(u0, u2, u1);
            push_tri(u0, u3, u2);
        }
    };

    for (u32 oi = 0u; oi < n; ++oi) {
        const u32 slot = grid_.ordered_slot(oi);
        const BrickMeta& bm = grid_.meta(slot);
        const MatterBrick& br = bricks_[slot];

        for (i32 lz = 0; lz < kBrickDim; ++lz) {
            const i32 gz = bm.bz * kBrickDim + lz;
            for (i32 ly = 0; ly < kBrickDim; ++ly) {
                const i32 gy = bm.by * kBrickDim + ly;
                for (i32 lx = 0; lx < kBrickDim; ++lx) {
                    const i32 gx = bm.bx * kBrickDim + lx;
                    const bool s0 = br.sdf[cell_index(lx, ly, lz)] < 0.0f;

                    // +X edge
                    const bool sx = sample_sdf_node(gx + 1, gy, gz) < 0.0f;
                    if (s0 != sx) {
                        emit_quad(lookup_cell_vert(slot, lx, ly - 1, lz - 1),
                                  lookup_cell_vert(slot, lx, ly,     lz - 1),
                                  lookup_cell_vert(slot, lx, ly,     lz),
                                  lookup_cell_vert(slot, lx, ly - 1, lz),
                                  !s0);
                    }
                    // +Y edge
                    const bool sy = sample_sdf_node(gx, gy + 1, gz) < 0.0f;
                    if (s0 != sy) {
                        emit_quad(lookup_cell_vert(slot, lx - 1, ly, lz - 1),
                                  lookup_cell_vert(slot, lx - 1, ly, lz),
                                  lookup_cell_vert(slot, lx,     ly, lz),
                                  lookup_cell_vert(slot, lx,     ly, lz - 1),
                                  !s0);
                    }
                    // +Z edge
                    const bool sz = sample_sdf_node(gx, gy, gz + 1) < 0.0f;
                    if (s0 != sz) {
                        emit_quad(lookup_cell_vert(slot, lx - 1, ly - 1, lz),
                                  lookup_cell_vert(slot, lx,     ly - 1, lz),
                                  lookup_cell_vert(slot, lx,     ly,     lz),
                                  lookup_cell_vert(slot, lx - 1, ly,     lz),
                                  !s0);
                    }
                }
            }
        }
    }

    if (all_tris.empty()) return out;

    // 3. Deterministic Connected Component Separation via Union-Find (zero std::unordered_map)
    DisjointSet dsu(total_v);
    std::vector<u8> vert_used(total_v, 0u);
    for (const auto& t : all_tris) {
        vert_used[t.v[0]] = 1u;
        vert_used[t.v[1]] = 1u;
        vert_used[t.v[2]] = 1u;
        dsu.unite(t.v[0], t.v[1]);
        dsu.unite(t.v[1], t.v[2]);
    }

    std::vector<i32> root_to_comp(total_v, -1);
    u32 comp_count = 0u;
    for (u32 vi = 0u; vi < total_v; ++vi) {
        if (!vert_used[vi]) continue;
        const u32 r = dsu.find(vi);
        if (root_to_comp[r] < 0) {
            root_to_comp[r] = static_cast<i32>(comp_count++);
        }
    }

    out.fragments.resize(comp_count);
    std::vector<u32> vert_remap(total_v, 0u);
    for (u32 vi = 0u; vi < total_v; ++vi) {
        if (!vert_used[vi]) continue;
        const u32 cid = static_cast<u32>(root_to_comp[dsu.find(vi)]);
        auto& frag = out.fragments[cid];
        vert_remap[vi] = static_cast<u32>(frag.verts.size());
        frag.verts.push_back(all_verts[vi]);
        if (all_verts[vi].cut_exposed != 0u) {
            ++frag.interior_exposed_verts;
        }
    }

    for (const auto& t : all_tris) {
        const u32 cid = static_cast<u32>(root_to_comp[dsu.find(t.v[0])]);
        auto& frag = out.fragments[cid];
        MatterTriangle rt = t;
        rt.v[0] = vert_remap[t.v[0]];
        rt.v[1] = vert_remap[t.v[1]];
        rt.v[2] = vert_remap[t.v[2]];
        if (rt.cut_exposed != 0u) {
            ++frag.interior_exposed_tris;
        }
        frag.tris.push_back(rt);
    }

    // 4. Finalize each fragment: crease normals, exact mass/inertia, topology audit, hash
    for (auto& frag : out.fragments) {
        compute_crease_normals(frag, cfg_.crease_cos_angle);
        compute_fragment_mass_props(frag, cfg_.density_kg_m3);
        audit_fragment_topology(frag);
        frag.fragment_hash = hash_fragment(frag);
    }

    // Deterministic canonical ordering of fragments by (volume desc, COM x/y/z asc, hash asc)
    std::sort(out.fragments.begin(), out.fragments.end(),
              [](const MatterFragment& a, const MatterFragment& b) {
                  if (a.tris.size() != b.tris.size()) return a.tris.size() > b.tris.size();
                  if (a.mass_props.center_of_mass[0] != b.mass_props.center_of_mass[0]) {
                      return a.mass_props.center_of_mass[0] < b.mass_props.center_of_mass[0];
                  }
                  if (a.mass_props.center_of_mass[1] != b.mass_props.center_of_mass[1]) {
                      return a.mass_props.center_of_mass[1] < b.mass_props.center_of_mass[1];
                  }
                  return a.fragment_hash < b.fragment_hash;
              });

    DetHasher64 ah;
    ah.mix_u32(static_cast<u32>(out.fragments.size()));
    for (const auto& frag : out.fragments) {
        out.total_verts               += static_cast<u32>(frag.verts.size());
        out.total_tris                += static_cast<u32>(frag.tris.size());
        out.total_exposed_verts       += frag.interior_exposed_verts;
        out.total_non_manifold_edges  += frag.non_manifold_edges;
        out.total_open_boundary_edges += frag.open_boundary_edges;
        out.total_pinch_vertices      += frag.pinch_vertices;
        ah.mix_u64(frag.fragment_hash);
    }
    out.assembly_hash = ah.h;
    return out;
}

u64 MatterVolume::volume_hash() const noexcept {
    DetHasher64 h;
    h.mix_u64(grid_.topology_hash());
    const u32 n = grid_.count();
    for (u32 oi = 0u; oi < n; ++oi) {
        const u32 slot = grid_.ordered_slot(oi);
        const MatterBrick& br = bricks_[slot];
        for (i32 c = 0; c < kBrickCells; ++c) {
            h.mix_f32(br.sdf[c]);
            h.mix_u32(static_cast<u32>(br.mat_id[c]) | (static_cast<u32>(br.cut_mask[c]) << 8u));
        }
    }
    return h.h;
}

} // namespace ae::continuum::matter
