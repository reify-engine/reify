// engine/modules/continuum/src/elemental_field.cpp
#include "ae/continuum/elemental_field.hpp"
#include "ae/core/thread_pool.hpp"

#include <algorithm>
#include <cstring>

namespace ae::continuum::field {

namespace {

[[nodiscard]] inline constexpr f32 clampf(f32 v, f32 lo, f32 hi) noexcept {
    return (v < lo) ? lo : ((v > hi) ? hi : v);
}
[[nodiscard]] inline constexpr f32 absf(f32 v) noexcept { return v < 0.0f ? -v : v; }
[[nodiscard]] inline constexpr f32 maxf(f32 a, f32 b) noexcept { return a > b ? a : b; }
[[nodiscard]] inline constexpr f32 minf(f32 a, f32 b) noexcept { return a < b ? a : b; }

[[nodiscard]] inline constexpr u8 sanitize_mat_id(u8 id) noexcept {
    return (id < MAT_COUNT) ? id : static_cast<u8>(MAT_POROUS_MEDIUM);
}

[[nodiscard]] inline constexpr const ConstitutiveMaterial& material_for(u8 id) noexcept {
    return kDefaultMaterials[sanitize_mat_id(id)];
}

[[nodiscard]] inline constexpr f32 cell_conductivity(const ConstitutiveMaterial& mt, f32 water) noexcept {
    return mt.base_conductivity_s_m + mt.wet_conductivity_s_m * minf(water, 1.5f);
}

[[nodiscard]] inline constexpr f32 harmonic_mean(f32 a, f32 b) noexcept {
    return (2.0f * a * b) / (a + b + 1e-6f);
}

inline constexpr u32 kFieldSnapMagic   = 0x46454541u; // "AEEF" little-endian
inline constexpr u32 kFieldSnapVersion = 1u;

void appendU32Le(std::vector<u8>& dst, u32 v) {
    dst.push_back(static_cast<u8>(v & 0xFFu));
    dst.push_back(static_cast<u8>((v >> 8u) & 0xFFu));
    dst.push_back(static_cast<u8>((v >> 16u) & 0xFFu));
    dst.push_back(static_cast<u8>((v >> 24u) & 0xFFu));
}

void appendF32Le(std::vector<u8>& dst, f32 v) {
    appendU32Le(dst, std::bit_cast<u32>(v));
}

void appendU64Le(std::vector<u8>& dst, u64 v) {
    appendU32Le(dst, static_cast<u32>(v & 0xFFFFFFFFULL));
    appendU32Le(dst, static_cast<u32>(v >> 32u));
}

bool readU32Le(const u8* data, usize len, usize& cursor, u32& out) noexcept {
    if (cursor > len || len - cursor < 4u) return false;
    out = static_cast<u32>(data[cursor + 0u]) |
          (static_cast<u32>(data[cursor + 1u]) << 8u) |
          (static_cast<u32>(data[cursor + 2u]) << 16u) |
          (static_cast<u32>(data[cursor + 3u]) << 24u);
    cursor += 4u;
    return true;
}

bool readF32Le(const u8* data, usize len, usize& cursor, f32& out) noexcept {
    u32 raw = 0u;
    if (!readU32Le(data, len, cursor, raw)) return false;
    out = std::bit_cast<f32>(raw);
    return true;
}

bool readU64Le(const u8* data, usize len, usize& cursor, u64& out) noexcept {
    u32 lo = 0u, hi = 0u;
    if (!readU32Le(data, len, cursor, lo) || !readU32Le(data, len, cursor, hi)) return false;
    out = static_cast<u64>(lo) | (static_cast<u64>(hi) << 32u);
    return true;
}

u64 hashFieldBytes(const u8* data, usize len) noexcept {
    DetHasher64 h;
    h.mix_u64(static_cast<u64>(len));
    usize i = 0u;
    while (i + 4u <= len) {
        const u32 w = static_cast<u32>(data[i + 0u]) |
                      (static_cast<u32>(data[i + 1u]) << 8u) |
                      (static_cast<u32>(data[i + 2u]) << 16u) |
                      (static_cast<u32>(data[i + 3u]) << 24u);
        h.mix_u32(w);
        i += 4u;
    }
    while (i < len) {
        h.mix_u32(static_cast<u32>(data[i++]));
    }
    return h.h;
}

} // namespace

void ElementalField::init(const ElementalFieldConfig& cfg) {
    cfg_ = cfg;
    if (cfg_.pool.max_active_bricks == 0u) {
        cfg_.pool.max_active_bricks = 64u;
    }
    grid_.init(cfg_.pool);
    // Synchronize normalized BrickGrid pool parameters (e.g. cell_size_m <= 0 -> 0.125f)
    // so step_checked substep calculation is 0-bit identical before and after save/load.
    cfg_.pool = grid_.config();
    const u32 cap = grid_.capacity();
    curr_.assign(cap, FieldBrick{});
    next_.assign(cap, FieldBrick{});
    brick_max_delta_.assign(cap, 0.0f);
    brick_boundary_mask_.assign(cap, 0u);
    newly_dormant_scratch_.assign(cap, 0u);
    last_substeps_     = 0u;
    cfl_clamped_steps_ = 0u;
    last_cfl_clamped_  = false;
}

void ElementalField::clear() noexcept {
    grid_.clear();
    last_substeps_     = 0u;
    cfl_clamped_steps_ = 0u;
    last_cfl_clamped_  = false;
}

void ElementalField::init_brick_defaults(u32 slot) noexcept {
    FieldBrick& br = curr_[slot];
    for (i32 c = 0; c < kBrickCells; ++c) {
        br.water_mass[c]      = 0.0f;
        br.ice_mass[c]        = 0.0f;
        br.vapor_mass[c]      = 0.0f;
        br.fuel[c]            = 0.0f;
        br.oxygen[c]          = 1.0f;
        br.temperature_k[c]   = cfg_.ambient_temp_k;
        br.potential_v[c]     = 0.0f;
        br.mat_id[c]          = MAT_POROUS_MEDIUM;
        br.dirichlet_flags[c] = 0u;
    }
    next_[slot] = br;
}

i32 ElementalField::allocate_brick(i32 bx, i32 by, i32 bz) noexcept {
    bool created = false;
    const i32 slot = grid_.allocate_brick(bx, by, bz, &created);
    if (slot >= 0 && created) {
        init_brick_defaults(static_cast<u32>(slot));
    }
    return slot;
}

u32 ElementalField::allocate_box_bricks(i32 nbx, i32 nby, i32 nbz, bool enable_periodic_x_seam) {
    clear();
    for (i32 bz = 0; bz < nbz; ++bz) {
        for (i32 by = 0; by < nby; ++by) {
            for (i32 bx = 0; bx < nbx; ++bx) {
                if (allocate_brick(bx, by, bz) < 0) {
                    break;
                }
            }
        }
    }

    if (enable_periodic_x_seam && nbx >= 2) {
        const u32 n = grid_.count();
        for (u32 oi = 0u; oi < n; ++oi) {
            const u32 slot = grid_.ordered_slot(oi);
            const BrickMeta& bm = grid_.meta(slot);
            if (bm.bx == nbx - 1) {
                const i32 dst = grid_.find_slot(0, bm.by, bm.bz);
                if (dst >= 0) grid_.set_seam_neighbor(static_cast<i32>(slot), 1u, dst);
            }
            if (bm.bx == 0) {
                const i32 dst = grid_.find_slot(nbx - 1, bm.by, bm.bz);
                if (dst >= 0) grid_.set_seam_neighbor(static_cast<i32>(slot), 0u, dst);
            }
        }
    }
    return grid_.count();
}

FieldBrick& ElementalField::edit_brick(u32 slot) noexcept {
    grid_.wake_brick(static_cast<i32>(slot), true, false);
    return curr_[slot];
}

void ElementalField::sync_buffers() noexcept {
    grid_.recount_states();
    const u32 n = grid_.count();
    for (u32 oi = 0u; oi < n; ++oi) {
        const u32 slot = grid_.ordered_slot(oi);
        next_[slot] = curr_[slot];
    }
}

void ElementalField::reset_defaults() noexcept {
    const u32 n = grid_.count();
    for (u32 oi = 0u; oi < n; ++oi) {
        const u32 slot = grid_.ordered_slot(oi);
        init_brick_defaults(slot);
        grid_.meta(slot).forced_active = 0u;
    }
    sync_buffers();
}

void ElementalField::seed_closed_conservation_box() {
    const u32 n = grid_.count();
    for (u32 oi = 0u; oi < n; ++oi) {
        const u32 slot = grid_.ordered_slot(oi);
        const BrickMeta& bm = grid_.meta(slot);
        FieldBrick& br = curr_[slot];
        init_brick_defaults(slot);
        grid_.meta(slot).forced_active = 0u;

        for (i32 lz = 0; lz < kBrickDim; ++lz) {
            const i32 gz = bm.bz * kBrickDim + lz;
            for (i32 ly = 0; ly < kBrickDim; ++ly) {
                const i32 gy = bm.by * kBrickDim + ly;
                for (i32 lx = 0; lx < kBrickDim; ++lx) {
                    const i32 gx = bm.bx * kBrickDim + lx;
                    const i32 c  = cell_index(lx, ly, lz);

                    br.temperature_k[c] = 290.0f;
                    br.oxygen[c]        = 0.8f;
                    br.potential_v[c]   = 0.0f;

                    // Hot water blob in lower-left, cold ice block in upper-right, vapor pocket in middle
                    if (gx >= 2 && gx <= 5 && gy >= 2 && gy <= 5 && gz >= 2 && gz <= 5) {
                        br.water_mass[c]    = 1.1f;
                        br.temperature_k[c] = 360.0f;
                        br.potential_v[c]   = 40.0f;
                    } else if (gx >= 6 && gx <= 9 && gy >= 2 && gy <= 5 && gz >= 2 && gz <= 5) {
                        br.ice_mass[c]      = 0.9f;
                        br.temperature_k[c] = 265.0f;
                        br.potential_v[c]   = -20.0f;
                    } else if (gx >= 4 && gx <= 7 && gy >= 6 && gy <= 8 && gz >= 2 && gz <= 5) {
                        br.vapor_mass[c]    = 0.4f;
                        br.temperature_k[c] = 330.0f;
                    }
                }
            }
        }
    }
    sync_buffers();
}

void ElementalField::fetch_face_neighbor(u32 slot, i32 lx, i32 ly, i32 lz, u32 face,
                                         f32& w, f32& ic, f32& vap, f32& fl, f32& o2, f32& T, f32& V,
                                         u8& mat) const noexcept {
    i32 nx = lx + kFaceDx[face];
    i32 ny = ly + kFaceDy[face];
    i32 nz = lz + kFaceDz[face];
    u32 tslot = slot;

    if (nx < 0 || nx > 7 || ny < 0 || ny > 7 || nz < 0 || nz > 7) {
        const i32 nb = grid_.meta(slot).nbr6[face];
        if (nb < 0) {
            // Insulated impermeable outer boundary: zero mass/heat/electric flux!
            const FieldBrick& self = curr_[slot];
            const i32 sc = cell_index(lx, ly, lz);
            w   = 0.0f;
            ic  = 0.0f;
            vap = 0.0f;
            fl  = 0.0f;
            o2  = 0.0f;
            T   = self.temperature_k[sc]; // adiabatic Neumann dT/dn = 0 at outer boundary
            V   = self.potential_v[sc];   // insulated Neumann dV/dn = 0 at outer boundary
            mat = MAT_IMPERMEABLE_SOLID;
            return;
        }
        tslot = static_cast<u32>(nb);
        nx &= 7;
        ny &= 7;
        nz &= 7;
    }

    const FieldBrick& nbr = curr_[tslot];
    const i32 nc = cell_index(nx, ny, nz);
    w   = nbr.water_mass[nc];
    ic  = nbr.ice_mass[nc];
    vap = nbr.vapor_mass[nc];
    fl  = nbr.fuel[nc];
    o2  = nbr.oxygen[nc];
    T   = nbr.temperature_k[nc];
    V   = nbr.potential_v[nc];
    mat = sanitize_mat_id(nbr.mat_id[nc]);
}

void ElementalField::wake_dormant_flux_neighbors() noexcept {
    const u32 n = grid_.count();
    if (grid_.dormant_count() == 0u || grid_.active_count() == 0u) return;

    // Wake any dormant brick sharing a face with an active brick that has non-zero boundary flux.
    // Ensures exact pairwise flux antisymmetry (F_{A->B} == -F_{B->A}) before the substep executes!
    for (u32 oi = 0u; oi < n; ++oi) {
        const u32 slot = grid_.ordered_slot(oi);
        const BrickMeta& bm = grid_.meta(slot);
        if (bm.state != static_cast<u32>(BrickState::Active)) continue;

        const FieldBrick& a = curr_[slot];
        for (u32 f = 0u; f < 6u; ++f) {
            const i32 nb = bm.nbr6[f];
            if (nb < 0) continue;
            const u32 nslot = static_cast<u32>(nb);
            if (grid_.meta(nslot).state != static_cast<u32>(BrickState::Dormant)) continue;

            const FieldBrick& b = curr_[nslot];
            bool has_flux = false;
            for (i32 u = 0; u < kBrickDim && !has_flux; ++u) {
                for (i32 v = 0; v < kBrickDim && !has_flux; ++v) {
                    i32 ax = 0, ay = 0, az = 0;
                    i32 bx = 0, by = 0, bz = 0;
                    if (f == 0u)      { ax = 0; ay = u; az = v; bx = 7; by = u; bz = v; }
                    else if (f == 1u) { ax = 7; ay = u; az = v; bx = 0; by = u; bz = v; }
                    else if (f == 2u) { ax = u; ay = 0; az = v; bx = u; by = 7; bz = v; }
                    else if (f == 3u) { ax = u; ay = 7; az = v; bx = u; by = 0; bz = v; }
                    else if (f == 4u) { ax = u; ay = v; az = 0; bx = u; by = v; bz = 7; }
                    else              { ax = u; ay = v; az = 7; bx = u; by = v; bz = 0; }

                    const i32 ca = cell_index(ax, ay, az);
                    const i32 cb = cell_index(bx, by, bz);
                    const ConstitutiveMaterial& ma = material_for(a.mat_id[ca]);
                    const ConstitutiveMaterial& mb = material_for(b.mat_id[cb]);

                    if (absf(a.temperature_k[ca] - b.temperature_k[cb]) > 1e-6f ||
                        absf(a.potential_v[ca]   - b.potential_v[cb])   > 1e-6f) {
                        has_flux = true;
                        break;
                    }
                    const f32 perm = minf(ma.porosity, mb.porosity);
                    if (perm > 0.0f) {
                        if (absf(a.water_mass[ca] - b.water_mass[cb]) > 1e-6f ||
                            absf(a.vapor_mass[ca] - b.vapor_mass[cb]) > 1e-6f ||
                            absf(a.oxygen[ca]     - b.oxygen[cb])     > 1e-6f ||
                            (f == 2u && (a.water_mass[ca] > 1e-6f || b.vapor_mass[cb] > 1e-6f)) ||
                            (f == 3u && (b.water_mass[cb] > 1e-6f || a.vapor_mass[ca] > 1e-6f))) {
                            has_flux = true;
                            break;
                        }
                    }
                }
            }
            if (has_flux) {
                grid_.wake_brick(nb, false, false);
                next_[nslot] = curr_[nslot];
            }
        }
    }
}

void ElementalField::step_voltage_range(u32 order_begin, u32 order_end) noexcept {
    for (u32 oi = order_begin; oi < order_end; ++oi) {
        const u32 slot = grid_.ordered_slot(oi);
        if (grid_.meta(slot).state != static_cast<u32>(BrickState::Active)) continue;

        const FieldBrick& src = curr_[slot];
        FieldBrick& dst = next_[slot];

        for (i32 lz = 0; lz < kBrickDim; ++lz) {
            for (i32 ly = 0; ly < kBrickDim; ++ly) {
                for (i32 lx = 0; lx < kBrickDim; ++lx) {
                    const i32 c = cell_index(lx, ly, lz);
                    if ((src.dirichlet_flags[c] & kDirichletFixedPotential) != 0u) {
                        dst.potential_v[c] = src.potential_v[c];
                        continue;
                    }
                    const ConstitutiveMaterial& mt0 = material_for(src.mat_id[c]);
                    const f32 sig0 = cell_conductivity(mt0, src.water_mass[c]);
                    const f32 V0   = src.potential_v[c];

                    f32 v_flux  = 0.0f;
                    f32 sig_sum = 0.0f;
                    for (u32 f = 0u; f < 6u; ++f) {
                        f32 nw, nic, nvap, nfl, no2, nT, nV;
                        u8 nm;
                        fetch_face_neighbor(slot, lx, ly, lz, f, nw, nic, nvap, nfl, no2, nT, nV, nm);
                        const ConstitutiveMaterial& mtn = material_for(nm);
                        const f32 sign = cell_conductivity(mtn, nw);
                        const f32 g_elec = harmonic_mean(sig0, sign);
                        v_flux  += g_elec * (nV - V0);
                        sig_sum += g_elec;
                    }
                    const f32 alpha_v = 0.90f / (sig_sum + 0.05f);
                    dst.potential_v[c] = clampf(V0 + alpha_v * v_flux, -2000.0f, 2000.0f);
                }
            }
        }
    }
}

void ElementalField::step_brick_range(u32 order_begin, u32 order_end, f32 dt) noexcept {
    const f32 w_max = cfg_.max_water_mass;
    const f32 v_max = cfg_.max_vapor_mass;
    const f32 dx = maxf(cfg_.pool.cell_size_m, 1e-4f);
    const f32 dx_scale = 0.125f / dx;
    const f32 inv_dx2_rel = maxf(1.0f, dx_scale * dx_scale);

    for (u32 oi = order_begin; oi < order_end; ++oi) {
        const u32 slot = grid_.ordered_slot(oi);
        const BrickMeta& bm = grid_.meta(slot);
        if (bm.state != static_cast<u32>(BrickState::Active)) {
            brick_max_delta_[slot]     = 0.0f;
            brick_boundary_mask_[slot] = 0u;
            continue;
        }

        const FieldBrick& src = curr_[slot];
        FieldBrick& dst = next_[slot];

        f32 max_delta = 0.0f;
        u8  bmask     = 0u;

        for (i32 lz = 0; lz < kBrickDim; ++lz) {
            for (i32 ly = 0; ly < kBrickDim; ++ly) {
                for (i32 lx = 0; lx < kBrickDim; ++lx) {
                    const i32 c = cell_index(lx, ly, lz);
                    const u8 m0 = sanitize_mat_id(src.mat_id[c]);
                    const ConstitutiveMaterial& mt0 = kDefaultMaterials[m0];
                    const u8 dflag = src.dirichlet_flags[c];

                    const f32 w0   = src.water_mass[c];
                    const f32 ic0  = src.ice_mass[c];
                    const f32 vap0 = src.vapor_mass[c];
                    const f32 fl0  = src.fuel[c];
                    const f32 o2_0 = src.oxygen[c];
                    const f32 T0   = src.temperature_k[c];
                    const f32 V0   = src.potential_v[c];

                    const f32 sig0 = cell_conductivity(mt0, w0);

                    f32 v_flux      = 0.0f;
                    f32 sig_sum     = 0.0f;
                    f32 joule_power = 0.0f;
                    f32 t_flux      = 0.0f;
                    f32 w_flux      = 0.0f;
                    f32 vap_flux    = 0.0f;
                    f32 o2_flux     = 0.0f;

                    for (u32 f = 0u; f < 6u; ++f) {
                        f32 nw, nic, nvap, nfl, no2, nT, nV;
                        u8 nm;
                        fetch_face_neighbor(slot, lx, ly, lz, f, nw, nic, nvap, nfl, no2, nT, nV, nm);
                        const ConstitutiveMaterial& mtn = material_for(nm);

                        // 1. KCL Electric current & symmetric interface Joule dissipation
                        const f32 sign   = cell_conductivity(mtn, nw);
                        const f32 g_elec = harmonic_mean(sig0, sign);
                        const f32 dV     = nV - V0;
                        v_flux      += g_elec * dV;
                        sig_sum     += g_elec;
                        joule_power += 0.5f * g_elec * dV * dV;

                        // 2. Antisymmetric Fourier heat conduction + antisymmetric Boussinesq updraft
                        const f32 k_th = harmonic_mean(mt0.thermal_diffusivity, mtn.thermal_diffusivity) * inv_dx2_rel;
                        f32 face_q = k_th * (nT - T0);
                        const f32 perm = minf(mt0.porosity, mtn.porosity);
                        if (perm > 0.0f) {
                            if (f == 2u && nT > T0) {
                                // Heat rises from -Y neighbor into us
                                face_q += cfg_.buoyancy_heat_coeff * perm * (nT - T0);
                            } else if (f == 3u && T0 > nT) {
                                // Exact opposite: heat leaves us into +Y neighbor (F_{l->u} = -F_{u->l})
                                face_q -= cfg_.buoyancy_heat_coeff * perm * (T0 - nT);
                            }
                        }
                        t_flux += face_q;

                        // 3. Exact antisymmetric water, vapor & oxygen mass fluxes
                        f32 face_w = 0.0f;
                        f32 face_vap = 0.0f;
                        f32 face_o2 = 0.0f;
                        if (perm > 0.0f) {
                            if (f == 2u) {
                                // -Y: water falls downward; vapor rises from below
                                const f32 w_out = maxf(0.0f, minf(w0, w_max - nw)) * cfg_.gravity_flow * perm;
                                face_w -= w_out;
                                const f32 v_in  = maxf(0.0f, minf(nvap, v_max - vap0)) * cfg_.vapor_rise * perm;
                                face_vap += v_in;
                            } else if (f == 3u) {
                                // +Y: water falls from above; vapor rises upward out of us
                                const f32 w_in  = maxf(0.0f, minf(nw, w_max - w0)) * cfg_.gravity_flow * perm;
                                face_w += w_in;
                                const f32 v_out = maxf(0.0f, minf(vap0, v_max - nvap)) * cfg_.vapor_rise * perm;
                                face_vap -= v_out;
                            } else {
                                // Lateral hydrostatic pressure equalization
                                face_w   += (nw - w0) * cfg_.lateral_flow * perm;
                                face_vap += (nvap - vap0) * cfg_.vapor_diffuse * perm;
                            }
                            face_o2 += (no2 - o2_0) * cfg_.oxygen_diffuse * perm;
                            w_flux   += face_w;
                            vap_flux += face_vap;
                            o2_flux  += face_o2;
                        }

                        // Flag boundary face if any non-zero flux crosses out of this brick
                        const bool on_face =
                            (f == 0u && lx == 0) || (f == 1u && lx == 7) ||
                            (f == 2u && ly == 0) || (f == 3u && ly == 7) ||
                            (f == 4u && lz == 0) || (f == 5u && lz == 7);
                        if (on_face &&
                            (absf(face_w) > 1e-7f || absf(face_vap) > 1e-7f ||
                             absf(face_o2) > 1e-7f || absf(face_q) > 1e-5f ||
                             absf(g_elec * dV) > 1e-5f)) {
                            bmask |= static_cast<u8>(1u << f);
                        }
                    }

                    // Update electric potential (explicit CFL-safe relaxation)
                    f32 V1 = V0;
                    if ((dflag & kDirichletFixedPotential) == 0u) {
                        const f32 alpha_v = 0.85f / (sig_sum + 1.0f);
                        V1 = clampf(V0 + alpha_v * v_flux, -2000.0f, 2000.0f);
                    }

                    // Update conserved masses
                    f32 w1   = clampf(w0 + w_flux * dt, 0.0f, w_max);
                    f32 vap1 = clampf(vap0 + vap_flux * dt, 0.0f, v_max);
                    f32 ic1  = ic0;
                    f32 fl1  = fl0;
                    f32 o2_1 = clampf(o2_0 + o2_flux * dt, 0.0f, 1.0f);

                    if ((dflag & kDirichletWaterSource) != 0u) {
                        w1 = maxf(w1, 1.5f);
                    }
                    if ((dflag & kDirichletAmbientOxygen) != 0u && mt0.porosity > 0.0f) {
                        o2_1 = 1.0f;
                    }

                    // Update thermal energy: Fourier + Boussinesq + Joule heating
                    f32 T1 = T0 + ((t_flux + joule_power * cfg_.joule_scale) / mt0.heat_capacity) * dt;
                    if (cfg_.ambient_cooling_rate > 0.0f) {
                        T1 += (cfg_.ambient_temp_k - T1) * cfg_.ambient_cooling_rate * dt;
                    }
                    if ((dflag & kDirichletFixedTemp) != 0u) {
                        T1 = T0;
                    }

                    // 4. Latent-Heat Conserving Phase Transitions (Ice <-> Water <-> Vapor)
                    // Substep-invariant finite-rate relaxation (matches 0.25 / 0.35 at reference dt = 0.5s).
                    const f32 melt_frac = clampf(0.50f * dt, 0.0f, 0.50f);
                    const f32 boil_frac = clampf(0.70f * dt, 0.0f, 0.70f);
                    if (ic1 > 0.0f && T1 > cfg_.melt_temp_k) {
                        const f32 max_melt_e = (T1 - cfg_.melt_temp_k) * mt0.heat_capacity * (melt_frac / cfg_.latent_melt_k);
                        const f32 room_w = maxf(0.0f, w_max - w1);
                        const f32 melt = minf(minf(ic1, max_melt_e), room_w);
                        ic1 -= melt;
                        w1  += melt;
                        T1  -= (melt * cfg_.latent_melt_k) / mt0.heat_capacity;
                    } else if (w1 > 0.0f && T1 < cfg_.melt_temp_k) {
                        const f32 max_frz_e = (cfg_.melt_temp_k - T1) * mt0.heat_capacity * (melt_frac / cfg_.latent_melt_k);
                        const f32 room_i = maxf(0.0f, w_max - ic1);
                        const f32 freeze = minf(minf(w1, max_frz_e), room_i);
                        w1  -= freeze;
                        ic1 += freeze;
                        T1  += (freeze * cfg_.latent_melt_k) / mt0.heat_capacity;
                    }

                    if (w1 > 0.0f && T1 > cfg_.boil_temp_k) {
                        const f32 max_boil_e = (T1 - cfg_.boil_temp_k) * mt0.heat_capacity * (boil_frac / cfg_.latent_boil_k);
                        const f32 room_v = maxf(0.0f, v_max - vap1);
                        const f32 boil = minf(minf(w1, max_boil_e), room_v);
                        w1   -= boil;
                        vap1 += boil;
                        T1   -= (boil * cfg_.latent_boil_k) / mt0.heat_capacity;
                    }

                    // 5. Arrhenius Combustion (fuel + oxygen + T > T_ign -> heat + exhaust vapor)
                    if (fl1 > 0.0f && T1 > mt0.ignition_temp_k && o2_1 > 1e-4f) {
                        const f32 disp = clampf(1.0f - 0.85f * w1 - 0.65f * vap1, 0.0f, 1.0f);
                        const f32 o2_avail = clampf(o2_1 * disp, 0.0f, 1.0f);
                        const f32 excess_T = clampf((T1 - mt0.ignition_temp_k) * 0.004f, 0.0f, 1.0f);
                        const f32 max_by_o2 = (cfg_.o2_stoich_ratio > 1e-5f) ? (o2_1 / cfg_.o2_stoich_ratio) : fl1;
                        const f32 burn = minf(minf(fl1, max_by_o2), 0.50f * o2_avail * excess_T * dt);
                        fl1  -= burn;
                        o2_1  = maxf(0.0f, o2_1 - burn * cfg_.o2_stoich_ratio);
                        T1   += (burn * mt0.combustion_enthalpy) / mt0.heat_capacity;
                        vap1  = minf(v_max, vap1 + burn * 0.60f);
                    }

                    // Open-top atmospheric vapor dissipation (disabled in closed conservation mode)
                    // Substep-invariant rate: at dt=0.5s, 1 - 0.24*0.5 = 0.88.
                    if (cfg_.open_top_vent && bm.nbr6[3] < 0 && ly == 7) {
                        vap1 *= clampf(1.0f - 0.24f * dt, 0.0f, 1.0f);
                    }

                    T1 = clampf(T1, 100.0f, 2500.0f);

                    dst.water_mass[c]      = w1;
                    dst.ice_mass[c]        = ic1;
                    dst.vapor_mass[c]      = vap1;
                    dst.fuel[c]            = fl1;
                    dst.oxygen[c]          = o2_1;
                    dst.temperature_k[c]   = T1;
                    dst.potential_v[c]     = V1;
                    dst.mat_id[c]          = m0;
                    dst.dirichlet_flags[c] = dflag;

                    // Track activity delta for equilibrium hibernation & boundary stimulus wake
                    const f32 d_cell = maxf(
                        maxf(absf(w1 - w0), absf(ic1 - ic0)),
                        maxf(maxf(absf(vap1 - vap0), absf(fl1 - fl0)),
                             maxf(absf(o2_1 - o2_0), maxf(absf(T1 - T0) * 0.01f, absf(V1 - V0) * 0.001f))));
                    if (d_cell > max_delta) max_delta = d_cell;
                    if (d_cell > cfg_.pool.activity_epsilon) {
                        if (lx == 0) bmask |= (1u << 0u);
                        if (lx == 7) bmask |= (1u << 1u);
                        if (ly == 0) bmask |= (1u << 2u);
                        if (ly == 7) bmask |= (1u << 3u);
                        if (lz == 0) bmask |= (1u << 4u);
                        if (lz == 7) bmask |= (1u << 5u);
                    }
                }
            }
        }

        brick_max_delta_[slot]     = max_delta;
        brick_boundary_mask_[slot] = bmask;
    }
}

void ElementalField::step(f32 dt, u32 threads) {
    const u32 n = grid_.count();
    if (n == 0u || !ae::core::is_finite_f32(dt) || dt <= 0.0f) return;

    const u32 eff_threads = std::clamp<u32>(threads, 1u, ae::core::kThreadPoolMaxWorkers);
    auto dispatch = [&](auto&& range_fn) {
        if (eff_threads <= 1u || n < 4u) {
            range_fn(0u, n);
        } else {
            auto& pool = ae::core::shared_deterministic_pool(eff_threads);
            pool.parallel_for_static_ranges(n, eff_threads, [&](u32 /*wid*/, usize b, usize e) {
                range_fn(static_cast<u32>(b), static_cast<u32>(e));
            });
        }
    };

    // Wake any dormant brick sharing a non-zero boundary flux face with an active brick BEFORE stepping
    // so pairwise antisymmetric fluxes are always applied symmetrically on both sides.
    if (cfg_.enable_hibernation) {
        wake_dormant_flux_neighbors();
    }

    // Timescale splitting: fast elliptic KCL voltage sub-sweeps before thermal/fluid/combustion
    for (u32 vs = 0u; vs < cfg_.kcl_subsweeps; ++vs) {
        dispatch([this](u32 b, u32 e) { step_voltage_range(b, e); });
        for (u32 oi = 0u; oi < n; ++oi) {
            const u32 slot = grid_.ordered_slot(oi);
            if (grid_.meta(slot).state == static_cast<u32>(BrickState::Active)) {
                std::memcpy(curr_[slot].potential_v, next_[slot].potential_v, sizeof(curr_[slot].potential_v));
            }
        }
    }

    // Conservative CFL substepping incorporating fluid, gas, AND thermal diffusivity (6 * k_th / (C_v * dx^2)):
    // Reference cell spacing dx_ref = 0.125f corresponds to default constitutive table scaling;
    // finer cell_size_m < dx_ref tightens CFL as inv_dx2 = (dx_ref / dx)^2 so sub-millimeter grids never blow up.
    const f32 dx = maxf(cfg_.pool.cell_size_m, 1e-4f);
    const f32 dx_scale = 0.125f / dx;
    const f32 inv_dx2_rel = maxf(1.0f, dx_scale * dx_scale);
    f32 max_t_rate = 0.0f;
    for (u32 m = 0u; m < MAT_COUNT; ++m) {
        const f32 cv = maxf(kDefaultMaterials[m].heat_capacity, 1e-4f);
        const f32 tr = (6.0f * maxf(0.0f, kDefaultMaterials[m].thermal_diffusivity) +
                        maxf(0.0f, cfg_.buoyancy_heat_coeff)) / cv;
        if (tr > max_t_rate) max_t_rate = tr;
    }
    const f32 max_w_rate = maxf(0.0f, cfg_.gravity_flow) + 4.0f * maxf(0.0f, cfg_.lateral_flow);
    const f32 max_v_rate = maxf(0.0f, cfg_.vapor_rise)   + 4.0f * maxf(0.0f, cfg_.vapor_diffuse);
    const f32 max_o_rate = 6.0f * maxf(0.0f, cfg_.oxygen_diffuse);
    const f32 max_rate   = maxf(max_t_rate * inv_dx2_rel,
                                maxf(max_w_rate, maxf(max_v_rate, max_o_rate)) * maxf(1.0f, dx_scale));
    constexpr f32 kMaxCfl = 0.90f;
    constexpr u32 kMaxSubsteps = 1024u;
    u32 substeps = 1u;
    bool cfl_clamped = false;
    if (max_rate * dt > kMaxCfl) {
        const f64 req = (static_cast<f64>(max_rate) * static_cast<f64>(dt)) / static_cast<f64>(kMaxCfl);
        if (req > static_cast<f64>(kMaxSubsteps)) {
            substeps = kMaxSubsteps;
            cfl_clamped = true;
        } else {
            const u32 trunc_sub = static_cast<u32>(req);
            substeps = (req > static_cast<f64>(trunc_sub)) ? (trunc_sub + 1u) : std::max<u32>(1u, trunc_sub);
            if (substeps > kMaxSubsteps) {
                substeps = kMaxSubsteps;
                cfl_clamped = true;
            }
        }
    }
    last_substeps_    = substeps;
    last_cfl_clamped_ = cfl_clamped;
    if (cfl_clamped) {
        ++cfl_clamped_steps_;
    }
    const f32 sub_dt = dt / static_cast<f32>(substeps);

    // Main coupled multiphysics conservation step(s)
    for (u32 s = 0u; s < substeps; ++s) {
        if (cfg_.enable_hibernation && s > 0u) {
            wake_dormant_flux_neighbors();
        }
        dispatch([this, sub_dt](u32 b, u32 e) { step_brick_range(b, e, sub_dt); });
        // O(1) double-buffer swap (ZERO heap allocation)
        curr_.swap(next_);
    }

    // Deterministic hibernation / wake reconciliation
    if (cfg_.enable_hibernation) {
        u32 newly_dormant_n = 0u;
        grid_.reconcile_hibernation(
            brick_max_delta_.data(),
            brick_boundary_mask_.data(),
            false,
            newly_dormant_scratch_.data(),
            newly_dormant_n);
        // Sync next_[slot] = curr_[slot] ONCE upon entering Dormant so buffer swaps never drift!
        for (u32 k = 0u; k < newly_dormant_n; ++k) {
            const u32 slot = newly_dormant_scratch_[k];
            next_[slot] = curr_[slot];
        }
    }
}

FieldTelemetry ElementalField::measure() const noexcept {
    FieldTelemetry tm{};
    tm.active_bricks     = grid_.active_count();
    tm.dormant_bricks    = grid_.dormant_count();
    tm.last_substeps     = last_substeps_;
    tm.cfl_clamped_steps = cfl_clamped_steps_;
    tm.last_cfl_clamped  = last_cfl_clamped_;

    f64 signed_current_sum = 0.0;
    const u32 n = grid_.count();
    for (u32 oi = 0u; oi < n; ++oi) {
        const u32 slot = grid_.ordered_slot(oi);
        const FieldBrick& br = curr_[slot];

        for (i32 lz = 0; lz < kBrickDim; ++lz) {
            for (i32 ly = 0; ly < kBrickDim; ++ly) {
                for (i32 lx = 0; lx < kBrickDim; ++lx) {
                    const i32 c  = cell_index(lx, ly, lz);
                    const u8 mid = sanitize_mat_id(br.mat_id[c]);
                    const ConstitutiveMaterial& mt = kDefaultMaterials[mid];

                    const f32 w   = br.water_mass[c];
                    const f32 ic  = br.ice_mass[c];
                    const f32 vap = br.vapor_mass[c];
                    const f32 fl  = br.fuel[c];
                    const f32 o2  = br.oxygen[c];
                    const f32 T   = br.temperature_k[c];
                    const f32 V   = br.potential_v[c];

                    tm.total_water_mass  += static_cast<f64>(w);
                    tm.total_ice_mass    += static_cast<f64>(ic);
                    tm.total_vapor_mass  += static_cast<f64>(vap);
                    tm.total_fuel_mass   += static_cast<f64>(fl);
                    tm.total_oxygen_mass += static_cast<f64>(o2);

                    tm.total_thermal_energy += static_cast<f64>(mt.heat_capacity) * static_cast<f64>(T);
                    tm.total_latent_energy  += static_cast<f64>(cfg_.latent_melt_k) * static_cast<f64>(w) +
                                               static_cast<f64>(cfg_.latent_melt_k + cfg_.latent_boil_k) * static_cast<f64>(vap);

                    if (T > tm.peak_temp_k) tm.peak_temp_k = T;

                    if (mid == MAT_COMBUSTIBLE_SOLID) {
                        if (V > tm.max_potential_in_fuel_v) tm.max_potential_in_fuel_v = V;
                        if (T > mt.ignition_temp_k) ++tm.burning_cells;
                    }

                    if ((br.dirichlet_flags[c] & kDirichletProbeRegion) != 0u) {
                        if (w > tm.max_water_in_gap) tm.max_water_in_gap = w;
                    }

                    // Verify KCL face-flux antisymmetry across all 6 faces
                    const f32 sig0 = cell_conductivity(mt, w);
                    for (u32 f = 0u; f < 6u; ++f) {
                        f32 nw, nic, nvap, nfl, no2, nT, nV;
                        u8 nm;
                        fetch_face_neighbor(slot, lx, ly, lz, f, nw, nic, nvap, nfl, no2, nT, nV, nm);
                        const f32 sign = cell_conductivity(material_for(nm), nw);
                        const f32 g_elec = harmonic_mean(sig0, sign);
                        signed_current_sum += static_cast<f64>(g_elec * (nV - V));
                    }
                }
            }
        }
    }

    tm.total_h2o_mass = tm.total_water_mass + tm.total_ice_mass + tm.total_vapor_mass;
    tm.total_conserved_energy = tm.total_thermal_energy + tm.total_latent_energy;
    tm.kcl_flux_antisymmetry_error = (signed_current_sum < 0.0) ? -signed_current_sum : signed_current_sum;
    return tm;
}

u64 ElementalField::state_hash() const noexcept {
    DetHasher64 h;
    h.mix_u64(grid_.topology_hash());
    const u32 n = grid_.count();
    for (u32 oi = 0u; oi < n; ++oi) {
        const u32 slot = grid_.ordered_slot(oi);
        const FieldBrick& br = curr_[slot];
        for (i32 c = 0; c < kBrickCells; ++c) {
            h.mix_f32(br.water_mass[c]);
            h.mix_f32(br.ice_mass[c]);
            h.mix_f32(br.vapor_mass[c]);
            h.mix_f32(br.fuel[c]);
            h.mix_f32(br.oxygen[c]);
            h.mix_f32(br.temperature_k[c]);
            h.mix_f32(br.potential_v[c]);
            h.mix_u32(static_cast<u32>(br.mat_id[c]) | (static_cast<u32>(br.dirichlet_flags[c]) << 8u));
        }
    }
    return h.h;
}

bool ElementalField::save_snapshot(std::vector<u8>& out_bytes) const {
    out_bytes.clear();
    std::vector<u8> grid_bytes;
    if (!grid_.save_snapshot(grid_bytes)) return false;

    const u32 n = grid_.count();
    if (curr_.size() < grid_.capacity()) return false;

    constexpr usize kBrickPayloadBytes = static_cast<usize>(kBrickCells) * (7u * 4u + 2u); // 15,360 B
    out_bytes.reserve(128u + grid_bytes.size() + static_cast<usize>(n) * kBrickPayloadBytes);

    appendU32Le(out_bytes, kFieldSnapMagic);
    appendU32Le(out_bytes, kFieldSnapVersion);

    // ElementalFieldConfig scalar fields (pool config is stored inside grid_bytes)
    appendF32Le(out_bytes, cfg_.ambient_temp_k);
    appendF32Le(out_bytes, cfg_.melt_temp_k);
    appendF32Le(out_bytes, cfg_.boil_temp_k);
    appendF32Le(out_bytes, cfg_.latent_melt_k);
    appendF32Le(out_bytes, cfg_.latent_boil_k);
    appendF32Le(out_bytes, cfg_.gravity_flow);
    appendF32Le(out_bytes, cfg_.lateral_flow);
    appendF32Le(out_bytes, cfg_.vapor_rise);
    appendF32Le(out_bytes, cfg_.vapor_diffuse);
    appendF32Le(out_bytes, cfg_.oxygen_diffuse);
    appendF32Le(out_bytes, cfg_.buoyancy_heat_coeff);
    appendF32Le(out_bytes, cfg_.ambient_cooling_rate);
    appendF32Le(out_bytes, cfg_.joule_scale);
    appendF32Le(out_bytes, cfg_.o2_stoich_ratio);
    appendF32Le(out_bytes, cfg_.max_water_mass);
    appendF32Le(out_bytes, cfg_.max_vapor_mass);
    appendU32Le(out_bytes, cfg_.kcl_subsweeps);
    const u32 flags = (cfg_.open_top_vent ? 1u : 0u) |
                      (cfg_.enable_hibernation ? 2u : 0u) |
                      (last_cfl_clamped_ ? 4u : 0u);
    appendU32Le(out_bytes, flags);
    appendU32Le(out_bytes, last_substeps_);
    appendU32Le(out_bytes, cfl_clamped_steps_);

    appendU32Le(out_bytes, static_cast<u32>(grid_bytes.size()));
    out_bytes.insert(out_bytes.end(), grid_bytes.begin(), grid_bytes.end());

    // Serialize bricks in strict ascending Morton order (matches restored BrickGrid slot indices 0..n-1)
    for (u32 oi = 0u; oi < n; ++oi) {
        const u32 slot = grid_.ordered_slot(oi);
        const FieldBrick& br = curr_[slot];
        for (i32 c = 0; c < kBrickCells; ++c) appendF32Le(out_bytes, br.water_mass[c]);
        for (i32 c = 0; c < kBrickCells; ++c) appendF32Le(out_bytes, br.ice_mass[c]);
        for (i32 c = 0; c < kBrickCells; ++c) appendF32Le(out_bytes, br.vapor_mass[c]);
        for (i32 c = 0; c < kBrickCells; ++c) appendF32Le(out_bytes, br.fuel[c]);
        for (i32 c = 0; c < kBrickCells; ++c) appendF32Le(out_bytes, br.oxygen[c]);
        for (i32 c = 0; c < kBrickCells; ++c) appendF32Le(out_bytes, br.temperature_k[c]);
        for (i32 c = 0; c < kBrickCells; ++c) appendF32Le(out_bytes, br.potential_v[c]);
        out_bytes.insert(out_bytes.end(), br.mat_id, br.mat_id + kBrickCells);
        out_bytes.insert(out_bytes.end(), br.dirichlet_flags, br.dirichlet_flags + kBrickCells);
    }

    const u64 checksum = hashFieldBytes(out_bytes.data(), out_bytes.size());
    appendU64Le(out_bytes, checksum);
    return true;
}

bool ElementalField::load_snapshot(const u8* data, usize len) {
    constexpr usize kMinHeaderBytes    = (2u + 16u + 5u) * 4u; // 92 B
    constexpr usize kBrickPayloadBytes = static_cast<usize>(kBrickCells) * (7u * 4u + 2u);
    if (data == nullptr || len < kMinHeaderBytes + 8u) return false;

    const usize payload_len = len - 8u;
    usize tail_cursor = payload_len;
    u64 want_checksum = 0ULL;
    if (!readU64Le(data, len, tail_cursor, want_checksum)) return false;
    if (hashFieldBytes(data, payload_len) != want_checksum) return false;

    usize cursor = 0u;
    u32 magic = 0u, version = 0u;
    if (!readU32Le(data, payload_len, cursor, magic) ||
        !readU32Le(data, payload_len, cursor, version)) {
        return false;
    }
    if (magic != kFieldSnapMagic || version != kFieldSnapVersion) return false;

    ElementalFieldConfig cfg{};
    u32 flags = 0u, last_sub = 0u, cfl_clamped_cnt = 0u, grid_len = 0u;
    if (!readF32Le(data, payload_len, cursor, cfg.ambient_temp_k) ||
        !readF32Le(data, payload_len, cursor, cfg.melt_temp_k) ||
        !readF32Le(data, payload_len, cursor, cfg.boil_temp_k) ||
        !readF32Le(data, payload_len, cursor, cfg.latent_melt_k) ||
        !readF32Le(data, payload_len, cursor, cfg.latent_boil_k) ||
        !readF32Le(data, payload_len, cursor, cfg.gravity_flow) ||
        !readF32Le(data, payload_len, cursor, cfg.lateral_flow) ||
        !readF32Le(data, payload_len, cursor, cfg.vapor_rise) ||
        !readF32Le(data, payload_len, cursor, cfg.vapor_diffuse) ||
        !readF32Le(data, payload_len, cursor, cfg.oxygen_diffuse) ||
        !readF32Le(data, payload_len, cursor, cfg.buoyancy_heat_coeff) ||
        !readF32Le(data, payload_len, cursor, cfg.ambient_cooling_rate) ||
        !readF32Le(data, payload_len, cursor, cfg.joule_scale) ||
        !readF32Le(data, payload_len, cursor, cfg.o2_stoich_ratio) ||
        !readF32Le(data, payload_len, cursor, cfg.max_water_mass) ||
        !readF32Le(data, payload_len, cursor, cfg.max_vapor_mass) ||
        !readU32Le(data, payload_len, cursor, cfg.kcl_subsweeps) ||
        !readU32Le(data, payload_len, cursor, flags) ||
        !readU32Le(data, payload_len, cursor, last_sub) ||
        !readU32Le(data, payload_len, cursor, cfl_clamped_cnt) ||
        !readU32Le(data, payload_len, cursor, grid_len)) {
        return false;
    }

    if ((flags & ~7u) != 0u) return false;
    cfg.open_top_vent      = (flags & 1u) != 0u;
    cfg.enable_hibernation = (flags & 2u) != 0u;

    if (grid_len == 0u || static_cast<usize>(grid_len) > payload_len - cursor) return false;

    BrickGrid parsed_grid;
    if (!parsed_grid.load_snapshot(data + cursor, static_cast<usize>(grid_len))) return false;
    cursor += static_cast<usize>(grid_len);
    cfg.pool = parsed_grid.config();

    const u32 n = parsed_grid.count();
    const usize remaining = payload_len - cursor;
    if (static_cast<u64>(n) > static_cast<u64>(remaining / kBrickPayloadBytes) ||
        remaining != static_cast<usize>(n) * kBrickPayloadBytes) {
        return false;
    }

    ElementalField tmp;
    tmp.init(cfg);
    tmp.grid_              = std::move(parsed_grid);
    tmp.last_substeps_     = last_sub;
    tmp.cfl_clamped_steps_ = cfl_clamped_cnt;
    tmp.last_cfl_clamped_  = (flags & 4u) != 0u;

    for (u32 oi = 0u; oi < n; ++oi) {
        const u32 slot = tmp.grid_.ordered_slot(oi);
        FieldBrick& br = tmp.curr_[slot];
        for (i32 c = 0; c < kBrickCells; ++c) {
            if (!readF32Le(data, payload_len, cursor, br.water_mass[c])) return false;
        }
        for (i32 c = 0; c < kBrickCells; ++c) {
            if (!readF32Le(data, payload_len, cursor, br.ice_mass[c])) return false;
        }
        for (i32 c = 0; c < kBrickCells; ++c) {
            if (!readF32Le(data, payload_len, cursor, br.vapor_mass[c])) return false;
        }
        for (i32 c = 0; c < kBrickCells; ++c) {
            if (!readF32Le(data, payload_len, cursor, br.fuel[c])) return false;
        }
        for (i32 c = 0; c < kBrickCells; ++c) {
            if (!readF32Le(data, payload_len, cursor, br.oxygen[c])) return false;
        }
        for (i32 c = 0; c < kBrickCells; ++c) {
            if (!readF32Le(data, payload_len, cursor, br.temperature_k[c])) return false;
        }
        for (i32 c = 0; c < kBrickCells; ++c) {
            if (!readF32Le(data, payload_len, cursor, br.potential_v[c])) return false;
        }
        if (payload_len - cursor < static_cast<usize>(kBrickCells) * 2u) return false;
        std::memcpy(br.mat_id, data + cursor, kBrickCells);
        cursor += kBrickCells;
        std::memcpy(br.dirichlet_flags, data + cursor, kBrickCells);
        cursor += kBrickCells;
    }

    if (cursor != payload_len) return false;
    tmp.sync_buffers();
    *this = std::move(tmp);
    return true;
}

} // namespace ae::continuum::field
