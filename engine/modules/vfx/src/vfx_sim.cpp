// engine/modules/vfx/src/vfx_sim.cpp — Wave 4 C22 Deterministic 100k SIMD Particle Kernel + VfxWorld + SHA-256
#include "ae/vfx/vfx_sim.hpp"
#include "vfx_sim_simd.hpp"

#include "ae/core/det_math.hpp"
#include "ae/core/hash.hpp"

#include <algorithm>
#include <array>
#include <cstring>

namespace ae::vfx {

namespace {

inline float clamp01(float x) noexcept {
    if (x < 0.0f) return 0.0f;
    if (x > 1.0f) return 1.0f;
    return x;
}

// Deterministic octahedral unit-vector encoding into uint32 (0 libm, bit-exact across ISAs)
inline uint32_t pack_oct_dir_u32(float vx, float vy, float vz) noexcept {
    const float ax = vx < 0.0f ? -vx : vx;
    const float ay = vy < 0.0f ? -vy : vy;
    const float az = vz < 0.0f ? -vz : vz;
    const float l1 = (ax + ay) + az;
    if (l1 <= 1e-7f) return 0u;
    const float inv = 1.0f / l1;
    float ox = vx * inv;
    float oy = vy * inv;
    const float oz = vz * inv;
    if (oz < 0.0f) {
        const float oax = ox < 0.0f ? -ox : ox;
        const float oay = oy < 0.0f ? -oy : oy;
        const float nx = (1.0f - oay) * (ox >= 0.0f ? 1.0f : -1.0f);
        const float ny = (1.0f - oax) * (oy >= 0.0f ? 1.0f : -1.0f);
        ox = nx;
        oy = ny;
    }
    const uint32_t qx = static_cast<uint32_t>(clamp01(ox * 0.5f + 0.5f) * 65535.0f + 0.5f);
    const uint32_t qy = static_cast<uint32_t>(clamp01(oy * 0.5f + 0.5f) * 65535.0f + 0.5f);
    return (qx & 0xFFFFu) | ((qy & 0xFFFFu) << 16u);
}

inline void eval_life_curve(const ParticleLifeCurve& c, float t,
                            float& out_r, float& out_g, float& out_b,
                            float& out_a, float& out_size) noexcept {
    t = clamp01(t);
    uint32_t seg = 0u;
    if (t >= c.stops[2].t) {
        seg = 2u;
    } else if (t >= c.stops[1].t) {
        seg = 1u;
    }
    const LifeCurveStop& s0 = c.stops[seg];
    const LifeCurveStop& s1 = c.stops[seg + 1u];
    const float span = s1.t - s0.t;
    const float u = (span > 1e-6f) ? clamp01((t - s0.t) / span) : 0.0f;
    out_r    = s0.r    + (s1.r    - s0.r)    * u;
    out_g    = s0.g    + (s1.g    - s0.g)    * u;
    out_b    = s0.b    + (s1.b    - s0.b)    * u;
    out_a    = s0.a    + (s1.a    - s0.a)    * u;
    out_size = s0.size + (s1.size - s0.size) * u;
}

template <typename S>
inline void integrate_physics_simd(
    uint32_t begin, uint32_t end,
    float* pos_x, float* pos_y, float* pos_z,
    float* vel_x, float* vel_y, float* vel_z,
    float* age, const float* inv_life,
    float* rot, const float* spin,
    const uint8_t* alive,
    const ForceFieldDesc& f,
    float dt, float curl_time) noexcept {

    const auto v_dt     = S::splat_f32(dt);
    const auto v_gx     = S::splat_f32(f.gravity[0]);
    const auto v_gy     = S::splat_f32(f.gravity[1]);
    const auto v_gz     = S::splat_f32(f.gravity[2]);
    const float damp_s  = (1.0f - f.linear_drag * dt) > 0.0f ? (1.0f - f.linear_drag * dt) : 0.0f;
    const auto v_damp   = S::splat_f32(damp_s);
    const auto v_vcx    = S::splat_f32(f.vortex_center[0]);
    const auto v_vcy    = S::splat_f32(f.vortex_center[1]);
    const auto v_vcz    = S::splat_f32(f.vortex_center[2]);
    const auto v_vstr   = S::splat_f32(f.vortex_strength);
    const auto v_vpull  = S::splat_f32(f.vortex_pull);
    const float core_r  = (f.vortex_core_radius > 1e-4f) ? f.vortex_core_radius : 1e-4f;
    const auto v_veps   = S::splat_f32(core_r * core_r);
    const auto v_cstr   = S::splat_f32(f.curl_strength);
    const auto v_cfreq  = S::splat_f32(f.curl_frequency);
    const auto v_cscr   = S::splat_f32(curl_time * f.curl_scroll_y);
    const auto v_flr_y  = S::splat_f32(f.floor_y);
    const auto v_flr_b  = S::splat_f32(-f.floor_bounce);
    const auto v_zero   = S::splat_f32(0.0f);
    const auto v_fric   = S::splat_f32(clamp01(f.floor_friction));

    const bool do_vortex = (f.vortex_strength != 0.0f || f.vortex_pull != 0.0f);
    const bool do_curl   = (f.curl_strength != 0.0f);
    const bool do_floor  = (f.enable_floor != 0u);

    constexpr uint32_t W = S::kWidth;
    for (uint32_t i = begin; i < end; i += W) {
        // Quick skip if all W lanes are dead
        uint32_t any_alive = 0u;
        for (uint32_t k = 0u; k < W; ++k) any_alive |= alive[i + k];
        if (any_alive == 0u) continue;

        auto px = S::load_f32(pos_x + i);
        auto py = S::load_f32(pos_y + i);
        auto pz = S::load_f32(pos_z + i);
        auto vx = S::load_f32(vel_x + i);
        auto vy = S::load_f32(vel_y + i);
        auto vz = S::load_f32(vel_z + i);
        auto ag = S::load_f32(age + i);
        auto rt = S::load_f32(rot + i);
        const auto sp = S::load_f32(spin + i);

        auto ax = v_gx;
        auto ay = v_gy;
        auto az = v_gz;

        if (do_vortex) {
            const auto rx   = S::sub(px, v_vcx);
            const auto ry   = S::sub(py, v_vcy);
            const auto rz   = S::sub(pz, v_vcz);
            const auto r2   = S::add(S::add(S::add(S::mul(rx, rx), S::mul(ry, ry)), S::mul(rz, rz)), v_veps);
            const auto invr = S::div(S::splat_f32(1.0f), r2);
            const auto sw   = S::mul(v_vstr, invr);
            const auto pl   = S::mul(v_vpull, invr);
            ax = S::add(ax, S::sub(S::mul(S::sub(v_zero, rz), sw), S::mul(rx, pl)));
            ay = S::sub(ay, S::mul(ry, pl));
            az = S::add(az, S::sub(S::mul(rx, sw), S::mul(rz, pl)));
        }

        if (do_curl) {
            typename S::F32 cx, cy, cz;
            detail::eval_curl_noise3<S>(px, py, pz, v_cfreq, v_cscr, cx, cy, cz);
            ax = S::add(ax, S::mul(cx, v_cstr));
            ay = S::add(ay, S::mul(cy, v_cstr));
            az = S::add(az, S::mul(cz, v_cstr));
        }

        vx = S::mul(S::add(vx, S::mul(ax, v_dt)), v_damp);
        vy = S::mul(S::add(vy, S::mul(ay, v_dt)), v_damp);
        vz = S::mul(S::add(vz, S::mul(az, v_dt)), v_damp);

        px = S::add(px, S::mul(vx, v_dt));
        py = S::add(py, S::mul(vy, v_dt));
        pz = S::add(pz, S::mul(vz, v_dt));

        if (do_floor) {
            const auto hit = S::cmp_lt(py, v_flr_y);
            py = S::select(hit, v_flr_y, py);
            const auto neg_vy = S::cmp_lt(vy, v_zero);
            const auto vy_b = S::select(neg_vy, S::mul(vy, v_flr_b), vy);
            vy = S::select(hit, vy_b, vy);
            vx = S::select(hit, S::mul(vx, v_fric), vx);
            vz = S::select(hit, S::mul(vz, v_fric), vz);
        }

        ag = S::add(ag, v_dt);
        rt = S::add(rt, S::mul(sp, v_dt));

        S::store_f32(pos_x + i, px);
        S::store_f32(pos_y + i, py);
        S::store_f32(pos_z + i, pz);
        S::store_f32(vel_x + i, vx);
        S::store_f32(vel_y + i, vy);
        S::store_f32(vel_z + i, vz);
        S::store_f32(age + i, ag);
        S::store_f32(rot + i, rt);
        (void)inv_life;
    }
}

// Pure deterministic FIPS 180-4 SHA-256 (0 OpenSSL dependency for ARM64 CPU-only build)
struct Sha256Ctx {
    uint32_t state[8] = {
        0x6a09e667u, 0xbb67ae85u, 0x3c6ef372u, 0xa54ff53au,
        0x510e527fu, 0x9b05688cu, 0x1f83d9abu, 0x5be0cd19u
    };
    uint64_t bitlen = 0u;
    uint8_t  buf[64]{};
    uint32_t buflen = 0u;

    static inline uint32_t rotr(uint32_t x, uint32_t n) noexcept {
        return (x >> n) | (x << (32u - n));
    }

    void transform(const uint8_t blk[64]) noexcept {
        static constexpr uint32_t K[64] = {
            0x428a2f98u,0x71374491u,0xb5c0fbcfu,0xe9b5dba5u,0x3956c25bu,0x59f111f1u,0x923f82a4u,0xab1c5ed5u,
            0xd807aa98u,0x12835b01u,0x243185beu,0x550c7dc3u,0x72be5d74u,0x80deb1feu,0x9bdc06a7u,0xc19bf174u,
            0xe49b69c1u,0xefbe4786u,0x0fc19dc6u,0x240ca1ccu,0x2de92c6fu,0x4a7484aau,0x5cb0a9dcu,0x76f988dau,
            0x983e5152u,0xa831c66du,0xb00327c8u,0xbf597fc7u,0xc6e00bf3u,0xd5a79147u,0x06ca6351u,0x14292967u,
            0x27b70a85u,0x2e1b2138u,0x4d2c6dfcu,0x53380d13u,0x650a7354u,0x766a0abbu,0x81c2c92eu,0x92722c85u,
            0xa2bfe8a1u,0xa81a664bu,0xc24b8b70u,0xc76c51a3u,0xd192e819u,0xd6990624u,0xf40e3585u,0x106aa070u,
            0x19a4c116u,0x1e376c08u,0x2748774cu,0x34b0bcb5u,0x391c0cb3u,0x4ed8aa4au,0x5b9cca4fu,0x682e6ff3u,
            0x748f82eeu,0x78a5636fu,0x84c87814u,0x8cc70208u,0x90befffau,0xa4506cebu,0xbef9a3f7u,0xc67178f2u
        };
        uint32_t w[64];
        for (int i = 0; i < 16; ++i) {
            w[i] = (static_cast<uint32_t>(blk[i*4+0]) << 24u) |
                   (static_cast<uint32_t>(blk[i*4+1]) << 16u) |
                   (static_cast<uint32_t>(blk[i*4+2]) <<  8u) |
                   (static_cast<uint32_t>(blk[i*4+3]));
        }
        for (int i = 16; i < 64; ++i) {
            const uint32_t s0 = rotr(w[i-15], 7u) ^ rotr(w[i-15], 18u) ^ (w[i-15] >> 3u);
            const uint32_t s1 = rotr(w[i-2], 17u) ^ rotr(w[i-2], 19u) ^ (w[i-2] >> 10u);
            w[i] = w[i-16] + s0 + w[i-7] + s1;
        }
        uint32_t a=state[0], b=state[1], c=state[2], d=state[3];
        uint32_t e=state[4], f=state[5], g=state[6], h=state[7];
        for (int i = 0; i < 64; ++i) {
            const uint32_t S1 = rotr(e, 6u) ^ rotr(e, 11u) ^ rotr(e, 25u);
            const uint32_t ch = (e & f) ^ ((~e) & g);
            const uint32_t t1 = h + S1 + ch + K[i] + w[i];
            const uint32_t S0 = rotr(a, 2u) ^ rotr(a, 13u) ^ rotr(a, 22u);
            const uint32_t maj = (a & b) ^ (a & c) ^ (b & c);
            const uint32_t t2 = S0 + maj;
            h=g; g=f; f=e; e=d+t1; d=c; c=b; b=a; a=t1+t2;
        }
        state[0]+=a; state[1]+=b; state[2]+=c; state[3]+=d;
        state[4]+=e; state[5]+=f; state[6]+=g; state[7]+=h;
    }

    void update(const void* data, size_t len) noexcept {
        const auto* p = static_cast<const uint8_t*>(data);
        for (size_t i = 0u; i < len; ++i) {
            buf[buflen++] = p[i];
            if (buflen == 64u) {
                transform(buf);
                bitlen += 512u;
                buflen = 0u;
            }
        }
    }

    std::string final_hex() {
        bitlen += static_cast<uint64_t>(buflen) * 8u;
        buf[buflen++] = 0x80u;
        if (buflen > 56u) {
            while (buflen < 64u) buf[buflen++] = 0u;
            transform(buf);
            buflen = 0u;
        }
        while (buflen < 56u) buf[buflen++] = 0u;
        for (int i = 7; i >= 0; --i) {
            buf[56 + (7 - i)] = static_cast<uint8_t>((bitlen >> (i * 8)) & 0xFFu);
        }
        transform(buf);
        static constexpr char kHex[] = "0123456789abcdef";
        std::string out(64u, '0');
        for (int i = 0; i < 8; ++i) {
            for (int j = 0; j < 8; ++j) {
                out[static_cast<size_t>(i * 8 + j)] = kHex[(state[i] >> ((7 - j) * 4)) & 0xFu];
            }
        }
        return out;
    }
};

} // namespace

std::string sha256_hex_bytes(const void* data, size_t len) {
    Sha256Ctx ctx;
    if (data && len > 0u) ctx.update(data, len);
    return ctx.final_hex();
}

// =========================================================================
// ParticleSystemSoA
// =========================================================================
ParticleSystemSoA::ParticleSystemSoA(uint32_t capacity)
    : capacity_(capacity > 0u ? capacity : kDefaultMaxParticles) {
    padded_cap_ = (capacity_ + 7u) & ~7u;
    num_chunks_ = (capacity_ + kParticleChunkSize - 1u) / kParticleChunkSize;

    pos_x_.assign(padded_cap_, 0.0f);
    pos_y_.assign(padded_cap_, 0.0f);
    pos_z_.assign(padded_cap_, 0.0f);
    vel_x_.assign(padded_cap_, 0.0f);
    vel_y_.assign(padded_cap_, 0.0f);
    vel_z_.assign(padded_cap_, 0.0f);
    age_.assign(padded_cap_, 0.0f);
    inv_life_.assign(padded_cap_, 1.0f);
    rot_.assign(padded_cap_, 0.0f);
    spin_.assign(padded_cap_, 0.0f);
    size_scale_.assign(padded_cap_, 1.0f);
    soft_radius_.assign(padded_cap_, 0.35f);
    emitter_idx_.assign(padded_cap_, 0u);
    alive_.assign(padded_cap_, 0u);
    style_.assign(padded_cap_, 0u);

    chunk_alive_counts_.assign(num_chunks_, 0u);
    chunk_alive_offsets_.assign(num_chunks_, 0u);
    chunk_dead_counts_.assign(num_chunks_, 0u);
    chunk_dead_offsets_.assign(num_chunks_, 0u);
    chunk_newly_dead_slots_.assign(padded_cap_, 0u);
    free_slots_.assign(capacity_, 0u);
    staging_gpu_.assign(padded_cap_, VfxParticleInstanceGpu{});
    gpu_instances_.reserve(capacity_);

    reset(0xC2201000ULL);
}

std::size_t ParticleSystemSoA::allocated_bytes() const noexcept {
    auto vbytes = [](const auto& v) noexcept -> std::size_t {
        using Elem = typename std::decay_t<decltype(v)>::value_type;
        return v.capacity() * sizeof(Elem);
    };
    return vbytes(pos_x_) + vbytes(pos_y_) + vbytes(pos_z_) +
           vbytes(vel_x_) + vbytes(vel_y_) + vbytes(vel_z_) +
           vbytes(age_) + vbytes(inv_life_) +
           vbytes(rot_) + vbytes(spin_) +
           vbytes(size_scale_) + vbytes(soft_radius_) +
           vbytes(emitter_idx_) + vbytes(alive_) + vbytes(style_) +
           vbytes(chunk_alive_counts_) + vbytes(chunk_alive_offsets_) +
           vbytes(chunk_dead_counts_) + vbytes(chunk_dead_offsets_) +
           vbytes(chunk_newly_dead_slots_) + vbytes(free_slots_) +
           vbytes(staging_gpu_) + vbytes(gpu_instances_);
}

void ParticleSystemSoA::reset(uint64_t master_seed) {
    master_seed_ = master_seed;
    sim_time_    = 0.0f;
    active_count_ = 0u;
    emitter_count_ = 0u;
    std::fill(alive_.begin(), alive_.end(), static_cast<uint8_t>(0u));
    std::fill(emitter_live_counts_.begin(), emitter_live_counts_.end(), 0u);
    for (auto& b : emitter_bounds_) b = {0.0f, 0.0f, 0.0f, 0.0f};
    // Stack pops from back: push descending so slot 0 is allocated first deterministically
    for (uint32_t i = 0u; i < capacity_; ++i) {
        free_slots_[i] = capacity_ - 1u - i;
    }
    free_top_ = capacity_;
    gpu_instances_.clear();
}

uint32_t ParticleSystemSoA::add_emitter(const EmitterDesc& desc) {
    if (emitter_count_ >= kMaxEmitters) return 0xFFFFFFFFu;
    const uint32_t id = emitter_count_++;
    auto& st = emitters_[id];
    st.desc          = desc;
    st.rng           = ae::core::PCG64::from_seed(master_seed_ ^ (static_cast<uint64_t>(desc.seed_salt) * 0x9E3779B97F4A7C15ULL),
                                                  static_cast<uint64_t>(id) + 1ULL);
    st.emit_accum    = 0.0f;
    st.pending_burst = desc.burst_count;
    st.active        = 1u;
    emitter_bounds_[id] = {desc.position[0], desc.position[1], desc.position[2], 0.5f};
    return id;
}

void ParticleSystemSoA::update_emitter(uint32_t emitter_id, const EmitterDesc& desc) {
    if (emitter_id >= emitter_count_) return;
    emitters_[emitter_id].desc = desc;
    if (desc.burst_count > 0u) emitters_[emitter_id].pending_burst += desc.burst_count;
}

void ParticleSystemSoA::trigger_burst(uint32_t emitter_id, uint32_t count) {
    if (emitter_id >= emitter_count_) return;
    emitters_[emitter_id].pending_burst += count;
}

void ParticleSystemSoA::clear_emitters() noexcept {
    emitter_count_ = 0u;
    active_count_  = 0u;
    std::fill(alive_.begin(), alive_.end(), static_cast<uint8_t>(0u));
    std::fill(emitter_live_counts_.begin(), emitter_live_counts_.end(), 0u);
    for (auto& b : emitter_bounds_) b = {0.0f, 0.0f, 0.0f, 0.0f};
    for (uint32_t i = 0u; i < capacity_; ++i) {
        free_slots_[i] = capacity_ - 1u - i;
    }
    free_top_ = capacity_;
    gpu_instances_.clear();
}

void ParticleSystemSoA::spawn_particle_into_slot(uint32_t slot, uint32_t emitter_id, EmitterState& em) noexcept {
    const EmitterDesc& d = em.desc;
    auto& rng = em.rng;

    float px = d.position[0], py = d.position[1], pz = d.position[2];
    float dx = d.direction[0], dy = d.direction[1], dz = d.direction[2];

    // Normalize emitter direction deterministically
    const float dlen = ae::core::det_sqrt((dx * dx + dy * dy) + dz * dz);
    if (dlen > 1e-6f) {
        const float inv = 1.0f / dlen;
        dx *= inv; dy *= inv; dz *= inv;
    } else {
        dx = 0.0f; dy = 1.0f; dz = 0.0f;
    }

    // Build orthonormal tangent basis around direction
    const float upx = (dy > 0.9f || dy < -0.9f) ? 1.0f : 0.0f;
    const float upy = (dy > 0.9f || dy < -0.9f) ? 0.0f : 1.0f;
    const float upz = 0.0f;
    ae::core::Vec3 dir_v{dx, dy, dz};
    ae::core::Vec3 t1 = ae::core::normalize_safe(ae::core::cross(ae::core::Vec3{upx, upy, upz}, dir_v), {1.0f, 0.0f, 0.0f});
    ae::core::Vec3 t2 = ae::core::cross(dir_v, t1);

    float vdx = dx, vdy = dy, vdz = dz;
    const float u1 = rng.next_unit_f32();
    const float u2 = rng.next_unit_f32();
    const float u3 = rng.next_unit_f32();
    const float u4 = rng.next_unit_f32();
    const float u5 = rng.next_unit_f32();
    const float u6 = rng.next_unit_f32();
    const float u7 = rng.next_unit_f32();
    const float u8 = rng.next_unit_f32();
    const float u9 = rng.next_unit_f32();

    if (d.shape == EmitterShape::Sphere || d.shape == EmitterShape::Point) {
        const float phi = u1 * ae::core::kTwoPi;
        const float cos_t = u2 * 2.0f - 1.0f;
        const float sin_t = ae::core::det_sqrt((1.0f - cos_t * cos_t) > 0.0f ? (1.0f - cos_t * cos_t) : 0.0f);
        float sp = 0.0f, cp = 1.0f;
        ae::core::det_sincos(phi, sp, cp);
        vdx = sin_t * cp;
        vdy = cos_t;
        vdz = sin_t * sp;
        if (d.shape == EmitterShape::Sphere) {
            const float r = d.shape_extents[0] * ae::core::det_sqrt(u3);
            px += vdx * r;
            py += vdy * r;
            pz += vdz * r;
        }
    } else if (d.shape == EmitterShape::Cone) {
        const float phi = u1 * ae::core::kTwoPi;
        const float min_cos = clamp01(d.shape_extents[1]);
        const float cos_t = min_cos + (1.0f - min_cos) * u2;
        const float sin_t = ae::core::det_sqrt((1.0f - cos_t * cos_t) > 0.0f ? (1.0f - cos_t * cos_t) : 0.0f);
        float sp = 0.0f, cp = 1.0f;
        ae::core::det_sincos(phi, sp, cp);
        vdx = dir_v.x * cos_t + (t1.x * cp + t2.x * sp) * sin_t;
        vdy = dir_v.y * cos_t + (t1.y * cp + t2.y * sp) * sin_t;
        vdz = dir_v.z * cos_t + (t1.z * cp + t2.z * sp) * sin_t;
        const float rad = d.shape_extents[0] * ae::core::det_sqrt(u3);
        const float axial = (d.shape_extents[2] > 0.0f) ? (u7 * d.shape_extents[2]) : 0.0f;
        px += (t1.x * cp + t2.x * sp) * rad + dir_v.x * axial;
        py += (t1.y * cp + t2.y * sp) * rad + dir_v.y * axial;
        pz += (t1.z * cp + t2.z * sp) * rad + dir_v.z * axial;
    } else { // Box: independent PCG channels (u7, u8, u9) for velocity scatter
        const float bx = (u1 * 2.0f - 1.0f) * d.shape_extents[0];
        const float by = (u2 * 2.0f - 1.0f) * d.shape_extents[1];
        const float bz = (u3 * 2.0f - 1.0f) * d.shape_extents[2];
        px += bx; py += by; pz += bz;
        vdx = dx + (u7 - 0.5f) * 0.4f;
        vdy = dy + (u8 - 0.5f) * 0.4f;
        vdz = dz + (u9 - 0.5f) * 0.4f;
        const ae::core::Vec3 vn = ae::core::normalize_safe({vdx, vdy, vdz}, dir_v);
        vdx = vn.x; vdy = vn.y; vdz = vn.z;
    }

    const float spd  = d.speed_min + (d.speed_max - d.speed_min) * u4;
    const float life = (d.lifetime_min + (d.lifetime_max - d.lifetime_min) * u5);
    const float safe_life = (life > 0.01f) ? life : 0.01f;

    pos_x_[slot]       = px;
    pos_y_[slot]       = py;
    pos_z_[slot]       = pz;
    vel_x_[slot]       = vdx * spd;
    vel_y_[slot]       = vdy * spd;
    vel_z_[slot]       = vdz * spd;
    age_[slot]         = 0.0f;
    inv_life_[slot]    = 1.0f / safe_life;
    rot_[slot]         = u6 * ae::core::kTwoPi;
    spin_[slot]        = d.spin_min + (d.spin_max - d.spin_min) * u5;
    size_scale_[slot]  = d.size_scale;
    soft_radius_[slot] = d.soft_radius_m;
    emitter_idx_[slot] = static_cast<uint16_t>(emitter_id);
    alive_[slot]       = 1u;
    style_[slot]       = static_cast<uint8_t>(d.style);
}

void ParticleSystemSoA::integrate_chunk(uint32_t chunk_idx, float dt, float curl_time, bool force_scalar) noexcept {
    const uint32_t begin = chunk_idx * kParticleChunkSize;
    const uint32_t end   = (begin + kParticleChunkSize < capacity_) ? (begin + kParticleChunkSize) : capacity_;
    const uint32_t simd_end = (end + 7u) & ~7u;

    if (force_scalar) {
        integrate_physics_simd<detail::SimdScalar>(
            begin, end,
            pos_x_.data(), pos_y_.data(), pos_z_.data(),
            vel_x_.data(), vel_y_.data(), vel_z_.data(),
            age_.data(), inv_life_.data(), rot_.data(), spin_.data(),
            alive_.data(), field_, dt, curl_time);
    } else {
#if defined(__AVX2__)
        integrate_physics_simd<detail::SimdAvx2>(
            begin, simd_end,
            pos_x_.data(), pos_y_.data(), pos_z_.data(),
            vel_x_.data(), vel_y_.data(), vel_z_.data(),
            age_.data(), inv_life_.data(), rot_.data(), spin_.data(),
            alive_.data(), field_, dt, curl_time);
#elif defined(__aarch64__) || defined(_M_ARM64)
        integrate_physics_simd<detail::SimdNeon>(
            begin, simd_end,
            pos_x_.data(), pos_y_.data(), pos_z_.data(),
            vel_x_.data(), vel_y_.data(), vel_z_.data(),
            age_.data(), inv_life_.data(), rot_.data(), spin_.data(),
            alive_.data(), field_, dt, curl_time);
#else
        integrate_physics_simd<detail::SimdScalar>(
            begin, end,
            pos_x_.data(), pos_y_.data(), pos_z_.data(),
            vel_x_.data(), vel_y_.data(), vel_z_.data(),
            age_.data(), inv_life_.data(), rot_.data(), spin_.data(),
            alive_.data(), field_, dt, curl_time);
#endif
    }

    uint32_t alive_c = 0u;
    uint32_t dead_c  = 0u;
    uint32_t* dead_out = chunk_newly_dead_slots_.data() + begin;
    VfxParticleInstanceGpu* gpu_out = staging_gpu_.data() + begin;

    for (uint32_t i = begin; i < end; ++i) {
        if (alive_[i] == 0u) continue;
        const float t = age_[i] * inv_life_[i];
        if (t >= 1.0f) {
            alive_[i] = 0u;
            dead_out[dead_c++] = i;
            continue;
        }
        const uint32_t eid = emitter_idx_[i];
        if (eid >= emitter_count_) {
            alive_[i] = 0u;
            dead_out[dead_c++] = i;
            continue;
        }
        const EmitterDesc& ed = emitters_[eid].desc;
        float r, g, b, a, sz;
        eval_life_curve(ed.curve, t, r, g, b, a, sz);
        a *= ed.alpha_scale;
        const float max_op = clamp01(ed.max_opacity);
        if (a > max_op) a = max_op;
        sz *= size_scale_[i];

        float stretch = 0.0f;
        uint32_t vel_oct = 0u;
        if (ed.vel_stretch > 0.0f) {
            const float vx = vel_x_[i], vy = vel_y_[i], vz = vel_z_[i];
            const float spd = ae::core::det_sqrt((vx * vx + vy * vy) + vz * vz);
            stretch = spd * ed.vel_stretch;
            if (spd > 1e-5f) {
                const float inv_s = 1.0f / spd;
                vel_oct = pack_oct_dir_u32(vx * inv_s, vy * inv_s, vz * inv_s);
            }
        }

        VfxParticleInstanceGpu& inst = gpu_out[alive_c++];
        inst.pos_size[0]   = pos_x_[i];
        inst.pos_size[1]   = pos_y_[i];
        inst.pos_size[2]   = pos_z_[i];
        inst.pos_size[3]   = sz;
        inst.color_rgba[0] = r;
        inst.color_rgba[1] = g;
        inst.color_rgba[2] = b;
        inst.color_rgba[3] = clamp01(a);
        inst.anim_soft[0]  = rot_[i];
        inst.anim_soft[1]  = soft_radius_[i];
        inst.anim_soft[2]  = t;
        inst.anim_soft[3]  = stretch;
        inst.meta[0]       = style_[i];
        inst.meta[1]       = eid; // causal_slot == emitter_id
        inst.meta[2]       = eid;
        inst.meta[3]       = vel_oct;
    }

    chunk_alive_counts_[chunk_idx] = alive_c;
    chunk_dead_counts_[chunk_idx]  = dead_c;
}

void ParticleSystemSoA::step(float dt, uint32_t num_threads,
                             ae::core::DeterministicThreadPool* pool,
                             bool force_scalar) {
    if (dt < 0.0f) dt = 0.0f;
    sim_time_ += dt;
    const float curl_t = sim_time_;

    auto run_chunks = [&](auto&& fn) {
        if (num_threads > 1u && pool != nullptr) {
            pool->parallel_for_static_ranges(num_chunks_, num_threads,
                [&](uint32_t /*wid*/, ae::core::usize b, ae::core::usize e) {
                    for (ae::core::usize c = b; c < e; ++c) fn(static_cast<uint32_t>(c));
                });
        } else {
            for (uint32_t c = 0u; c < num_chunks_; ++c) fn(c);
        }
    };

    // Phase 1: Parallel fixed-chunk SIMD integration + staging (1T == 8T 0-bit!)
    run_chunks([&](uint32_t c) { integrate_chunk(c, dt, curl_t, force_scalar); });

    // Phase 2: Deterministic prefix sum over fixed chunks (98 ints -> <1 us)
    uint32_t total_alive = 0u;
    uint32_t total_dead  = 0u;
    for (uint32_t c = 0u; c < num_chunks_; ++c) {
        chunk_alive_offsets_[c] = total_alive;
        total_alive += chunk_alive_counts_[c];
        chunk_dead_offsets_[c] = total_dead;
        total_dead += chunk_dead_counts_[c];
    }

    // Recycle newly dead slots in strict ascending index order
    for (uint32_t c = 0u; c < num_chunks_; ++c) {
        const uint32_t dc = chunk_dead_counts_[c];
        if (dc == 0u) continue;
        const uint32_t* src = chunk_newly_dead_slots_.data() + c * kParticleChunkSize;
        for (uint32_t k = 0u; k < dc; ++k) {
            if (free_top_ < capacity_) {
                free_slots_[free_top_++] = src[k];
            }
        }
    }

    // Compact existing alive instances in parallel (0 heap allocation: resize <= capacity_)
    gpu_instances_.resize(total_alive);
    if (total_alive > 0u) {
        run_chunks([&](uint32_t c) {
            const uint32_t ac = chunk_alive_counts_[c];
            if (ac == 0u) return;
            std::memcpy(gpu_instances_.data() + chunk_alive_offsets_[c],
                        staging_gpu_.data() + c * kParticleChunkSize,
                        static_cast<size_t>(ac) * sizeof(VfxParticleInstanceGpu));
        });
    }

    // Phase 3: Deterministic emitter spawning (strict emitter_id order)
    for (uint32_t eid = 0u; eid < emitter_count_; ++eid) {
        EmitterState& em = emitters_[eid];
        if (em.active == 0u || em.desc.enabled == 0u) continue;
        uint32_t to_spawn = em.pending_burst;
        em.pending_burst = 0u;
        if (em.desc.emit_rate_hz > 0.0f && dt > 0.0f) {
            em.emit_accum += em.desc.emit_rate_hz * dt;
            const uint32_t cont = static_cast<uint32_t>(em.emit_accum);
            em.emit_accum -= static_cast<float>(cont);
            to_spawn += cont;
        }
        for (uint32_t s = 0u; s < to_spawn && free_top_ > 0u; ++s) {
            const uint32_t slot = free_slots_[--free_top_];
            spawn_particle_into_slot(slot, eid, em);

            float r, g, b, a, sz;
            eval_life_curve(em.desc.curve, 0.0f, r, g, b, a, sz);
            float eff_a = a * em.desc.alpha_scale;
            const float max_op = clamp01(em.desc.max_opacity);
            if (eff_a > max_op) eff_a = max_op;
            float stretch = 0.0f;
            uint32_t vel_oct = 0u;
            if (em.desc.vel_stretch > 0.0f) {
                const float vx = vel_x_[slot], vy = vel_y_[slot], vz = vel_z_[slot];
                const float spd = ae::core::det_sqrt((vx * vx + vy * vy) + vz * vz);
                stretch = spd * em.desc.vel_stretch;
                if (spd > 1e-5f) {
                    const float inv_s = 1.0f / spd;
                    vel_oct = pack_oct_dir_u32(vx * inv_s, vy * inv_s, vz * inv_s);
                }
            }
            VfxParticleInstanceGpu inst{};
            inst.pos_size[0]   = pos_x_[slot];
            inst.pos_size[1]   = pos_y_[slot];
            inst.pos_size[2]   = pos_z_[slot];
            inst.pos_size[3]   = sz * size_scale_[slot];
            inst.color_rgba[0] = r;
            inst.color_rgba[1] = g;
            inst.color_rgba[2] = b;
            inst.color_rgba[3] = clamp01(eff_a);
            inst.anim_soft[0]  = rot_[slot];
            inst.anim_soft[1]  = soft_radius_[slot];
            inst.anim_soft[2]  = 0.0f;
            inst.anim_soft[3]  = stretch;
            inst.meta[0]       = style_[slot];
            inst.meta[1]       = eid;
            inst.meta[2]       = eid;
            inst.meta[3]       = vel_oct;
            gpu_instances_.push_back(inst);
        }
    }

    active_count_ = static_cast<uint32_t>(gpu_instances_.size());

    // Update per-emitter live counts & conservative world bounds (for Stage-A Why-Invisible frustum check)
    std::fill(emitter_live_counts_.begin(), emitter_live_counts_.begin() + emitter_count_, 0u);
    std::array<float, kMaxEmitters> minx{}, miny{}, minz{}, maxx{}, maxy{}, maxz{};
    for (uint32_t eid = 0u; eid < emitter_count_; ++eid) {
        minx[eid] = 1e30f; miny[eid] = 1e30f; minz[eid] = 1e30f;
        maxx[eid] = -1e30f; maxy[eid] = -1e30f; maxz[eid] = -1e30f;
    }
    for (uint32_t i = 0u; i < active_count_; ++i) {
        const auto& p = gpu_instances_[i];
        const uint32_t eid = p.meta[2];
        if (eid >= emitter_count_) continue;
        emitter_live_counts_[eid]++;
        const float sz = p.pos_size[3];
        if (p.pos_size[0] - sz < minx[eid]) minx[eid] = p.pos_size[0] - sz;
        if (p.pos_size[1] - sz < miny[eid]) miny[eid] = p.pos_size[1] - sz;
        if (p.pos_size[2] - sz < minz[eid]) minz[eid] = p.pos_size[2] - sz;
        if (p.pos_size[0] + sz > maxx[eid]) maxx[eid] = p.pos_size[0] + sz;
        if (p.pos_size[1] + sz > maxy[eid]) maxy[eid] = p.pos_size[1] + sz;
        if (p.pos_size[2] + sz > maxz[eid]) maxz[eid] = p.pos_size[2] + sz;
    }
    for (uint32_t eid = 0u; eid < emitter_count_; ++eid) {
        if (emitter_live_counts_[eid] > 0u) {
            const float cx = 0.5f * (minx[eid] + maxx[eid]);
            const float cy = 0.5f * (miny[eid] + maxy[eid]);
            const float cz = 0.5f * (minz[eid] + maxz[eid]);
            const float dx = maxx[eid] - cx, dy = maxy[eid] - cy, dz = maxz[eid] - cz;
            emitter_bounds_[eid] = {cx, cy, cz, ae::core::det_sqrt((dx * dx + dy * dy) + dz * dz) + 0.05f};
        } else {
            const auto& d = emitters_[eid].desc;
            emitter_bounds_[eid] = {d.position[0], d.position[1], d.position[2], 0.25f};
        }
    }
}

uint64_t ParticleSystemSoA::state_xxh3() const noexcept {
    if (gpu_instances_.empty()) return ae::core::xxh3_64(&active_count_, sizeof(active_count_), 0xC221u);
    return ae::core::xxh3_64(gpu_instances_.data(),
                             gpu_instances_.size() * sizeof(VfxParticleInstanceGpu),
                             0xC221ULL ^ active_count_);
}

// =========================================================================
// VfxWorld
// =========================================================================
VfxWorld::VfxWorld(uint32_t max_particles)
    : particles_(max_particles) {
    causal_slots_.reserve(kMaxCausalSlots);
}

size_t VfxWorld::allocated_bytes() const noexcept {
    return particles_.allocated_bytes() +
           ribbons_.allocated_bytes() +
           decals_.allocated_bytes() +
           causal_slots_.capacity() * sizeof(VfxCausalSlotEntry);
}

void VfxWorld::reset(uint64_t master_seed) {
    particles_.reset(master_seed);
    ribbons_.reset();
    decals_.reset();
    causal_slots_.clear();
}

void VfxWorld::step(float dt, uint32_t num_threads,
                    ae::core::DeterministicThreadPool* pool,
                    bool force_scalar) {
    particles_.step(dt, num_threads, pool, force_scalar);
    const uint32_t ribbon_base = particles_.emitter_count();
    ribbons_.step_and_build(dt, num_threads, pool, ribbon_base);
    const uint32_t decal_base = ribbon_base + ribbons_.ribbon_count();
    decals_.step(dt, decal_base);
    rebuild_causal_slots();
}

void VfxWorld::rebuild_causal_slots() noexcept {
    causal_slots_.clear();
    const uint32_t ec = particles_.emitter_count();
    for (uint32_t i = 0u; i < ec; ++i) {
        const auto& d = particles_.emitter_desc(i);
        const auto& b = particles_.emitter_world_bounds(i);
        float max_a = 0.0f;
        for (int k = 0; k < 4; ++k) {
            if (d.curve.stops[k].a > max_a) max_a = d.curve.stops[k].a;
        }
        VfxCausalSlotEntry e{};
        e.kind            = VfxItemKind::ParticleEmitter;
        e.item_id         = i;
        e.entity_id       = d.entity_id;
        e.cause_event_id  = d.cause_event_id;
        e.cause_tick      = d.cause_tick;
        e.active_elements = particles_.emitter_active_particles(i);
        e.max_alpha       = max_a * d.alpha_scale;
        e.bound_center[0] = b[0]; e.bound_center[1] = b[1]; e.bound_center[2] = b[2];
        e.bound_radius    = b[3];
        causal_slots_.push_back(e);
    }
    const uint32_t rc = ribbons_.ribbon_count();
    for (uint32_t i = 0u; i < rc; ++i) {
        const auto& d = ribbons_.ribbon_desc(i);
        const auto& b = ribbons_.ribbon_world_bounds(i);
        const float max_a = (d.head_rgba[3] > d.tail_rgba[3] ? d.head_rgba[3] : d.tail_rgba[3]) * d.alpha_scale;
        VfxCausalSlotEntry e{};
        e.kind            = VfxItemKind::RibbonTrail;
        e.item_id         = i;
        e.entity_id       = d.entity_id;
        e.cause_event_id  = d.cause_event_id;
        e.cause_tick      = d.cause_tick;
        e.active_elements = ribbons_.ribbon_vertex_count(i);
        e.max_alpha       = max_a;
        e.bound_center[0] = b[0]; e.bound_center[1] = b[1]; e.bound_center[2] = b[2];
        e.bound_radius    = b[3];
        causal_slots_.push_back(e);
    }
    const uint32_t dc = decals_.slot_count();
    for (uint32_t i = 0u; i < dc; ++i) {
        const auto& d = decals_.slot_desc(i);
        const float r = ae::core::det_sqrt(
            (d.half_extents[0] * d.half_extents[0] + d.half_extents[1] * d.half_extents[1]) +
            d.half_extents[2] * d.half_extents[2]);
        VfxCausalSlotEntry e{};
        e.kind            = VfxItemKind::ProjectedDecal;
        e.item_id         = i;
        e.entity_id       = d.entity_id;
        e.cause_event_id  = d.cause_event_id;
        e.cause_tick      = d.cause_tick;
        e.active_elements = decals_.slot_alive(i) ? 1u : 0u;
        e.max_alpha       = decals_.slot_effective_alpha(i);
        e.bound_center[0] = d.center[0]; e.bound_center[1] = d.center[1]; e.bound_center[2] = d.center[2];
        e.bound_radius    = r;
        causal_slots_.push_back(e);
    }
}

std::string VfxWorld::compute_buffers_sha256_hex() const {
    Sha256Ctx ctx;
    const uint32_t counts[4] = {
        particles_.active_count(),
        ribbons_.total_vertex_count(),
        ribbons_.total_index_count(),
        decals_.active_count()
    };
    ctx.update(counts, sizeof(counts));
    if (!particles_.gpu_instances().empty()) {
        ctx.update(particles_.gpu_instances().data(),
                   particles_.gpu_instances().size() * sizeof(VfxParticleInstanceGpu));
    }
    if (ribbons_.total_vertex_count() > 0u) {
        ctx.update(ribbons_.gpu_vertices().data(),
                   static_cast<size_t>(ribbons_.total_vertex_count()) * sizeof(VfxRibbonVertexGpu));
    }
    if (ribbons_.total_index_count() > 0u) {
        ctx.update(ribbons_.gpu_indices().data(),
                   static_cast<size_t>(ribbons_.total_index_count()) * sizeof(uint32_t));
    }
    if (!decals_.gpu_decals().empty()) {
        ctx.update(decals_.gpu_decals().data(),
                   decals_.gpu_decals().size() * sizeof(VfxDecalGpu));
    }
    return ctx.final_hex();
}

uint64_t VfxWorld::compute_state_xxh3() const noexcept {
    const uint64_t h[3] = {
        particles_.state_xxh3(),
        ribbons_.state_xxh3(),
        decals_.state_xxh3()
    };
    return ae::core::xxh3_64(h, sizeof(h), 0xC220BEEFULL);
}

} // namespace ae::vfx
