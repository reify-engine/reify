// engine/modules/gfx/src/sweep_renderer.cpp
// Wave 3 C16: Single-Pass 16..64 Candidate Parallel Variant Explorer (`reify sweep`)
// - Fast-Path (<0.20s): 1x G-Buffer -> 1x `t1_shade_sweep.comp` (64 tiles) -> 1x `sweep_metrics_reduce.comp`
// - Full-Path (<0.50s): 1x Geometry upload -> 1 VkCommandBuffer dynamic viewport loop -> 1 submit/readback
// - 0-bit Order-Reversal Invariance: tile-local viewport (0,0,tw,th) + tile-local SSCS IGN jitter + pure SHA-256
// - 0% aesthetic scoring ("visual_quality": "not_measured")

#include "ae/gfx/sweep_renderer.hpp"
#include "ae/gfx/scene.hpp"

#include <openssl/evp.h>
#include <openssl/sha.h>
#include <png.h>

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <thread>

namespace ae::gfx {

namespace {

struct alignas(16) SweepShadePushConst {
    uint32_t atlas_w;
    uint32_t atlas_h;
    uint32_t tile_w;
    uint32_t tile_h;
    uint32_t cols;
    uint32_t candidate_count;
    uint32_t single_tile_index; // 0xFFFFFFFFu = Fast-Path full atlas, 0..63 = Full-Path single tile
    uint32_t flags;             // bit0 = draw_labels, bit1 = gbuf_matches_tile
};
static_assert(sizeof(SweepShadePushConst) == 32);

struct alignas(8) SweepReducePushConst {
    uint32_t tile_w;
    uint32_t tile_h;
    uint32_t cols;
    uint32_t candidate_count;
    uint32_t pad0;
    uint32_t pad1;
};
static_assert(sizeof(SweepReducePushConst) == 24);

struct alignas(8) LocalSkinPushConst {
    uint32_t prev_bone_stride;
    uint32_t write_prev;
};

struct alignas(16) LocalSceneDeltaPushConst {
    uint32_t mode;
    uint32_t count;
    uint32_t has_metas;
    uint32_t has_explicit_prev;
    uint32_t reset_prev;
    uint32_t total_instances;
};

struct alignas(16) LocalClusterPushConst {
    float    z_near;
    float    z_far;
    uint32_t light_count;
    uint32_t enabled;
};

void cmd_update_buf_chunked(VkCommandBuffer cmd, VkBuffer dst, VkDeviceSize base_off,
                            const void* src, VkDeviceSize total_bytes) {
    const auto* p = static_cast<const uint8_t*>(src);
    VkDeviceSize done = 0u;
    constexpr VkDeviceSize kMaxChunk = 65536u;
    while (done < total_bytes) {
        const VkDeviceSize chunk = std::min(kMaxChunk, total_bytes - done);
        vkCmdUpdateBuffer(cmd, dst, base_off + done, chunk, p + done);
        done += chunk;
    }
}

// Pure IEEE-754 deterministic log2(x) for x > 0 (0-bit identical across Clang/GCC, zero libm variance)
double det_log2_pos(double x) noexcept {
    if (!(x > 0.0) || !std::isfinite(x)) return 0.0;
    uint64_t bits = 0u;
    std::memcpy(&bits, &x, sizeof(bits));
    int64_t exp_unbiased = static_cast<int64_t>((bits >> 52u) & 0x7FFu) - 1023;
    const uint64_t mant_bits = (bits & 0x000FFFFFFFFFFFFFULL) | (1023ULL << 52u);
    double m = 1.0;
    std::memcpy(&m, &mant_bits, sizeof(m));
    // Reduce m in [1, 2) to [sqrt(0.5), sqrt(2)] for rapid atanh convergence
    if (m > 1.4142135623730951) {
        m *= 0.5;
        ++exp_unbiased;
    }
    const double t  = (m - 1.0) / (m + 1.0);
    const double t2 = t * t;
    // ln(m) = 2 * t * (1 + t^2/3 + t^4/5 + t^6/7 + t^8/9 + t^10/11 + t^12/13)
    const double poly = 1.0 + t2 * (1.0 / 3.0 + t2 * (1.0 / 5.0 + t2 * (1.0 / 7.0 +
                        t2 * (1.0 / 9.0 + t2 * (1.0 / 11.0 + t2 * (1.0 / 13.0))))));
    const double ln_m = 2.0 * t * poly;
    constexpr double kInvLn2 = 1.44269504088896340736;
    return static_cast<double>(exp_unbiased) + ln_m * kInvLn2;
}

double round4_det(double v) noexcept {
    if (!std::isfinite(v)) return 0.0;
    const double scaled = v * 10000.0;
    const double rounded = (scaled >= 0.0) ? std::floor(scaled + 0.5) : std::ceil(scaled - 0.5);
    const double out = rounded / 10000.0;
    return (out == 0.0) ? 0.0 : out; // eliminate -0.0
}

std::string sha256_hex_bytes(const uint8_t* data, size_t len) {
    unsigned char dig[SHA256_DIGEST_LENGTH];
    SHA256(data, len, dig);
    static constexpr char kHex[] = "0123456789abcdef";
    std::string out(SHA256_DIGEST_LENGTH * 2u, '0');
    for (size_t i = 0; i < SHA256_DIGEST_LENGTH; ++i) {
        out[i * 2u + 0u] = kHex[(dig[i] >> 4u) & 0xFu];
        out[i * 2u + 1u] = kHex[dig[i] & 0xFu];
    }
    return out;
}

std::string sha256_tile_rgba8(const uint8_t* atlas_rgba8, uint32_t atlas_w,
                              uint32_t tile_x, uint32_t tile_y, uint32_t tile_w, uint32_t tile_h) {
    EVP_MD_CTX* ctx = EVP_MD_CTX_new();
    EVP_DigestInit_ex(ctx, EVP_sha256(), nullptr);
    const size_t row_bytes = static_cast<size_t>(tile_w) * 4u;
    for (uint32_t y = 0u; y < tile_h; ++y) {
        const size_t off = (static_cast<size_t>(tile_y + y) * atlas_w + tile_x) * 4u;
        EVP_DigestUpdate(ctx, atlas_rgba8 + off, row_bytes);
    }
    unsigned char dig[EVP_MAX_MD_SIZE];
    unsigned int dlen = 0u;
    EVP_DigestFinal_ex(ctx, dig, &dlen);
    EVP_MD_CTX_free(ctx);
    static constexpr char kHex[] = "0123456789abcdef";
    std::string out(SHA256_DIGEST_LENGTH * 2u, '0');
    for (size_t i = 0; i < SHA256_DIGEST_LENGTH; ++i) {
        out[i * 2u + 0u] = kHex[(dig[i] >> 4u) & 0xFu];
        out[i * 2u + 1u] = kHex[dig[i] & 0xFu];
    }
    return out;
}

// Embedded 5x7 glyph rows (matching t1_shade_sweep.comp bit-for-bit for T3 CPU labeling parity)
uint32_t cpu_sweep_glyph_row(uint32_t ch, uint32_t row) noexcept {
    static constexpr uint32_t kGlyphs[11][7] = {
        {0x0Eu,0x11u,0x13u,0x15u,0x19u,0x11u,0x0Eu}, // 0
        {0x04u,0x0Cu,0x04u,0x04u,0x04u,0x04u,0x0Eu}, // 1
        {0x0Eu,0x11u,0x01u,0x02u,0x04u,0x08u,0x1Fu}, // 2
        {0x1Eu,0x01u,0x01u,0x0Eu,0x01u,0x01u,0x1Eu}, // 3
        {0x02u,0x06u,0x0Au,0x12u,0x1Fu,0x02u,0x02u}, // 4
        {0x1Fu,0x10u,0x1Eu,0x01u,0x01u,0x11u,0x0Eu}, // 5
        {0x06u,0x08u,0x10u,0x1Eu,0x11u,0x11u,0x0Eu}, // 6
        {0x1Fu,0x01u,0x02u,0x04u,0x08u,0x08u,0x08u}, // 7
        {0x0Eu,0x11u,0x11u,0x0Eu,0x11u,0x11u,0x0Eu}, // 8
        {0x0Eu,0x11u,0x11u,0x0Fu,0x01u,0x02u,0x0Cu}, // 9
        {0x0Au,0x0Au,0x1Fu,0x0Au,0x1Fu,0x0Au,0x0Au}, // #
    };
    return kGlyphs[(ch < 11u) ? ch : 10u][(row < 7u) ? row : 0u];
}

void stamp_cpu_tile_label(uint8_t* atlas_rgba8, uint32_t atlas_w,
                          uint32_t tile_x, uint32_t tile_y,
                          uint32_t tile_w, uint32_t tile_h, uint32_t tile_idx) {
    constexpr int scale   = 2;
    constexpr int ox      = 4;
    constexpr int oy      = 4;
    constexpr int pad     = 3;
    constexpr int badge_w = 17 * scale + pad * 2;
    constexpr int badge_h = 7 * scale + pad * 2;

    for (uint32_t ly = 0u; ly < tile_h; ++ly) {
        for (uint32_t lx = 0u; lx < tile_w; ++lx) {
            const size_t off = (static_cast<size_t>(tile_y + ly) * atlas_w + (tile_x + lx)) * 4u;
            if (lx == 0u || ly == 0u) {
                atlas_rgba8[off + 0u] = static_cast<uint8_t>(std::lround(atlas_rgba8[off + 0u] * 0.25 + 12.75 * 0.75));
                atlas_rgba8[off + 1u] = static_cast<uint8_t>(std::lround(atlas_rgba8[off + 1u] * 0.25 + 15.30 * 0.75));
                atlas_rgba8[off + 2u] = static_cast<uint8_t>(std::lround(atlas_rgba8[off + 2u] * 0.25 + 20.40 * 0.75));
                continue;
            }
            const int ix = static_cast<int>(lx);
            const int iy = static_cast<int>(ly);
            if (ix < ox || ix >= ox + badge_w || iy < oy || iy >= oy + badge_h) continue;
            uint8_t r = static_cast<uint8_t>(std::lround(atlas_rgba8[off + 0u] * 0.20 + 7.65 * 0.80));
            uint8_t g = static_cast<uint8_t>(std::lround(atlas_rgba8[off + 1u] * 0.20 + 8.925 * 0.80));
            uint8_t b = static_cast<uint8_t>(std::lround(atlas_rgba8[off + 2u] * 0.20 + 11.475 * 0.80));
            const int gx = (ix - (ox + pad)) / scale;
            const int gy = (iy - (oy + pad)) / scale;
            if (gx >= 0 && gx < 17 && gy >= 0 && gy < 7) {
                const int slot = gx / 6;
                const int col  = gx - slot * 6;
                if (col < 5 && slot < 3) {
                    const uint32_t ch = (slot == 0) ? 10u
                                      : ((slot == 1) ? ((tile_idx / 10u) % 10u) : (tile_idx % 10u));
                    const uint32_t mask = cpu_sweep_glyph_row(ch, static_cast<uint32_t>(gy));
                    if (((mask >> static_cast<uint32_t>(4 - col)) & 1u) != 0u) {
                        r = 250u; g = 252u; b = 255u;
                    }
                }
            }
            atlas_rgba8[off + 0u] = r;
            atlas_rgba8[off + 1u] = g;
            atlas_rgba8[off + 2u] = b;
            atlas_rgba8[off + 3u] = 255u;
        }
    }
}

T1SweepCandidateGpu pack_candidate_gpu(const SweepCandidateSpec& spec,
                                       const T1FrameRecorder& base_rec,
                                       const float base_sun_col[3],
                                       float base_sun_int,
                                       uint32_t tile_idx,
                                       bool draw_labels) noexcept {
    const auto& atm = base_rec.atmosphere();
    const auto& cam = base_rec.camera();
    T1SweepCandidateGpu g{};

    const float* sc = spec.has_sun_color ? spec.sun_color : base_sun_col;
    g.sun_color_intensity[0] = sc[0];
    g.sun_color_intensity[1] = sc[1];
    g.sun_color_intensity[2] = sc[2];
    g.sun_color_intensity[3] = spec.has_sun_intensity ? spec.sun_intensity : base_sun_int;

    const float* fc = spec.has_fog_color ? spec.fog_color : atm.fog_color;
    g.fog_color_density[0] = fc[0];
    g.fog_color_density[1] = fc[1];
    g.fog_color_density[2] = fc[2];
    g.fog_color_density[3] = spec.has_fog_density ? spec.fog_density : atm.fog_density;

    const float* ag = spec.has_ambient_ground ? spec.ambient_ground : atm.ambient_ground;
    g.ambient_ground_mode[0] = ag[0];
    g.ambient_ground_mode[1] = ag[1];
    g.ambient_ground_mode[2] = ag[2];
    g.ambient_ground_mode[3] = static_cast<float>(spec.shade_mode);

    const float* as = spec.has_ambient_sky ? spec.ambient_sky : atm.ambient_sky;
    g.ambient_sky_int[0] = as[0];
    g.ambient_sky_int[1] = as[1];
    g.ambient_sky_int[2] = as[2];
    g.ambient_sky_int[3] = spec.has_ambient_intensity ? spec.ambient_intensity : atm.ambient_intensity;

    const float* sh = spec.has_sky_horizon ? spec.sky_horizon : atm.sky_horizon;
    g.sky_horizon_cloud[0] = sh[0];
    g.sky_horizon_cloud[1] = sh[1];
    g.sky_horizon_cloud[2] = sh[2];
    g.sky_horizon_cloud[3] = atm.cloud_strength;

    const float* sz = spec.has_sky_zenith ? spec.sky_zenith : atm.sky_zenith;
    g.sky_zenith_disc[0] = sz[0];
    g.sky_zenith_disc[1] = sz[1];
    g.sky_zenith_disc[2] = sz[2];
    g.sky_zenith_disc[3] = atm.sun_disc_strength;

    const float base_exp = (cam.exposure > 0.01f) ? cam.exposure : atm.exposure;
    g.post_params[0] = spec.has_exposure ? spec.exposure : base_exp;
    g.post_params[1] = atm.sscs_length_m;
    g.post_params[2] = atm.sscs_thickness;
    g.post_params[3] = spec.has_sscs_strength ? spec.sscs_strength : atm.sscs_strength;

    if (spec.has_base_color_override) {
        g.mat_albedo_override[0] = spec.base_color_override[0];
        g.mat_albedo_override[1] = spec.base_color_override[1];
        g.mat_albedo_override[2] = spec.base_color_override[2];
        g.mat_albedo_override[3] = 1.0f;
    } else if (spec.has_base_color_tint) {
        g.mat_albedo_override[0] = spec.base_color_tint[0];
        g.mat_albedo_override[1] = spec.base_color_tint[1];
        g.mat_albedo_override[2] = spec.base_color_tint[2];
        g.mat_albedo_override[3] = 0.0f;
    } else {
        g.mat_albedo_override[0] = 1.0f;
        g.mat_albedo_override[1] = 1.0f;
        g.mat_albedo_override[2] = 1.0f;
        g.mat_albedo_override[3] = 0.0f;
    }

    g.mat_pbr_override[0] = spec.has_roughness_override ? spec.roughness_override : -1.0f;
    g.mat_pbr_override[1] = spec.has_metallic_override  ? spec.metallic_override  : -1.0f;
    g.mat_pbr_override[2] = spec.roughness_scale;
    g.mat_pbr_override[3] = spec.metallic_scale;

    g.flags[0] = (spec.has_csm_enabled ? spec.csm_enabled : base_rec.csm_enabled()) ? 1u : 0u;
    g.flags[1] = (spec.has_sscs_enabled ? spec.sscs_enabled : base_rec.sscs_enabled()) ? 1u : 0u;
    g.flags[2] = draw_labels ? 1u : 0u;
    g.flags[3] = tile_idx;
    return g;
}

} // namespace

SweepRenderer::~SweepRenderer() {
    shutdown();
}

SweepResolvedPath SweepRenderer::classify_candidates(
    const std::vector<SweepCandidateSpec>& candidates) noexcept {
    for (const auto& c : candidates) {
        if (c.has_camera_override ||
            c.has_projection_override ||
            c.has_sun_dir ||
            c.has_tick ||
            c.has_anim_phase ||
            c.scene_override != nullptr) {
            return SweepResolvedPath::FullPath;
        }
    }
    return SweepResolvedPath::FastPath;
}

bool SweepRenderer::init(T1Renderer& renderer, uint32_t atlas_w, uint32_t atlas_h, std::string& out_error) {
    shutdown();
    if (!renderer.initialized_ || !renderer.dev_) {
        out_error = "SweepRenderer::init requires an initialized T1Renderer";
        return false;
    }
    if (atlas_w == 0u || atlas_h == 0u || (atlas_w % 8u) != 0u || (atlas_h % 8u) != 0u) {
        out_error = "SweepRenderer atlas dimensions must be non-zero multiples of 8";
        return false;
    }

    renderer_ = &renderer;
    dev_      = renderer.dev_;
    atlas_w_  = atlas_w;
    atlas_h_  = atlas_h;
    VkDevice vkdev = dev_->device();
    const uint32_t ring_n = dev_->frames_in_flight();

    // 1. Dedicated Sweep Atlas Targets (Pure RGBA8, Labeled RGBA8, Shadow/Foreground Aux RG8)
    rt_sweep_pure_ = dev_->create_texture({
        "sweep_rt_pure", Format::RGBA8Unorm, atlas_w_, atlas_h_, 1u, 1u,
        TextureUsage::Storage | TextureUsage::TransferSrc | TextureUsage::TransferDst,
        MemoryHint::DeviceLocal
    }, 1u, 1u);
    rt_sweep_labeled_ = dev_->create_texture({
        "sweep_rt_labeled", Format::RGBA8Unorm, atlas_w_, atlas_h_, 1u, 1u,
        TextureUsage::Storage | TextureUsage::TransferSrc | TextureUsage::TransferDst,
        MemoryHint::DeviceLocal
    }, 1u, 1u);
    rt_sweep_aux_ = dev_->create_texture({
        "sweep_rt_aux", Format::RG8Unorm, atlas_w_, atlas_h_, 1u, 1u,
        TextureUsage::Storage | TextureUsage::TransferDst,
        MemoryHint::DeviceLocal
    }, 1u, 1u);

    // 2. SSBOs & Pre-allocated Readback Staging Buffers
    const uint64_t atlas_bytes = static_cast<uint64_t>(atlas_w_) * atlas_h_ * 4u;
    buf_candidates_ = dev_->create_buffer({
        "sweep_candidates", sizeof(T1SweepCandidateGpu) * kSweepMaxCandidatesT1T2,
        BufferUsage::Storage | BufferUsage::TransferDst, MemoryHint::HostShared
    }, 4u);
    buf_tile_nan_ = dev_->create_buffer({
        "sweep_tile_nan", sizeof(uint32_t) * kSweepMaxCandidatesT1T2,
        BufferUsage::Storage | BufferUsage::TransferDst, MemoryHint::DeviceLocal
    }, 4u);
    buf_metrics_ = dev_->create_buffer({
        "sweep_metrics", sizeof(T1SweepTileMetricsGpu) * kSweepMaxCandidatesT1T2,
        BufferUsage::Storage | BufferUsage::TransferDst, MemoryHint::Readback
    }, 3u);
    rb_pure_ = dev_->create_buffer({
        "sweep_rb_pure", atlas_bytes, BufferUsage::TransferDst, MemoryHint::Readback
    }, 3u);
    rb_labeled_ = dev_->create_buffer({
        "sweep_rb_labeled", atlas_bytes, BufferUsage::TransferDst, MemoryHint::Readback
    }, 3u);

    // 3. Descriptor Pool
    VkDescriptorPoolSize sizes[4] = {
        {VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER,         ring_n * 2u},
        {VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,         ring_n * 8u + 4u},
        {VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, ring_n * 10u},
        {VK_DESCRIPTOR_TYPE_STORAGE_IMAGE,          ring_n * 4u + 4u},
    };
    VkDescriptorPoolCreateInfo dpci{};
    dpci.sType         = VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO;
    dpci.maxSets       = ring_n + 2u;
    dpci.poolSizeCount = 4u;
    dpci.pPoolSizes    = sizes;
    if (vkCreateDescriptorPool(vkdev, &dpci, nullptr, &desc_pool_) != VK_SUCCESS) {
        out_error = "SweepRenderer: vkCreateDescriptorPool failed";
        shutdown();
        return false;
    }

    auto make_dsl = [&](std::initializer_list<VkDescriptorSetLayoutBinding> bindings,
                        VkDescriptorSetLayout& out_dsl) -> bool {
        std::vector<VkDescriptorSetLayoutBinding> b(bindings);
        VkDescriptorSetLayoutCreateInfo ci{};
        ci.sType        = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO;
        ci.bindingCount = static_cast<uint32_t>(b.size());
        ci.pBindings    = b.data();
        return vkCreateDescriptorSetLayout(vkdev, &ci, nullptr, &out_dsl) == VK_SUCCESS;
    };

    if (!make_dsl({
            {0,  VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER,         1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
            {1,  VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,         1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
            {2,  VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,         1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
            {3,  VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
            {4,  VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
            {5,  VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
            {6,  VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
            {7,  VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
            {8,  VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
            {9,  VK_DESCRIPTOR_TYPE_STORAGE_IMAGE,          1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
            {10, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE,          1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
            {11, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE,          1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
            {12, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,         1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
            {13, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,         1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
            {14, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,         1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
            {15, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
        }, dsl_shade_)) {
        out_error = "SweepRenderer: dsl_shade creation failed";
        shutdown();
        return false;
    }

    if (!make_dsl({
            {0, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE,  1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
            {1, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE,  1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
            {2, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
            {3, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
        }, dsl_reduce_)) {
        out_error = "SweepRenderer: dsl_reduce creation failed";
        shutdown();
        return false;
    }

    // Allocate descriptor sets
    ds_shade_.resize(ring_n, VK_NULL_HANDLE);
    {
        std::vector<VkDescriptorSetLayout> layouts(ring_n, dsl_shade_);
        VkDescriptorSetAllocateInfo ai{};
        ai.sType              = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO;
        ai.descriptorPool     = desc_pool_;
        ai.descriptorSetCount = ring_n;
        ai.pSetLayouts        = layouts.data();
        if (vkAllocateDescriptorSets(vkdev, &ai, ds_shade_.data()) != VK_SUCCESS) {
            out_error = "SweepRenderer: alloc ds_shade failed";
            shutdown();
            return false;
        }
    }
    {
        VkDescriptorSetAllocateInfo ai{};
        ai.sType              = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO;
        ai.descriptorPool     = desc_pool_;
        ai.descriptorSetCount = 1u;
        ai.pSetLayouts        = &dsl_reduce_;
        if (vkAllocateDescriptorSets(vkdev, &ai, &ds_reduce_) != VK_SUCCESS) {
            out_error = "SweepRenderer: alloc ds_reduce failed";
            shutdown();
            return false;
        }
    }

    // Populate descriptor sets
    VkDescriptorImageInfo img_alb{dev_->nearest_sampler(), dev_->get_texture(renderer_->rt_albedo_metal_).view, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL};
    VkDescriptorImageInfo img_nrm{dev_->nearest_sampler(), dev_->get_texture(renderer_->rt_normal_rough_).view, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL};
    VkDescriptorImageInfo img_emi{dev_->nearest_sampler(), dev_->get_texture(renderer_->rt_emissive_ao_).view,  VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL};
    VkDescriptorImageInfo img_oid{dev_->nearest_sampler(), dev_->get_texture(renderer_->rt_object_id_).view,    VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL};
    VkDescriptorImageInfo img_dep{dev_->nearest_sampler(), dev_->get_texture(renderer_->rt_depth_).view,        VK_IMAGE_LAYOUT_DEPTH_STENCIL_READ_ONLY_OPTIMAL};
    VkDescriptorImageInfo img_csm{dev_->shadow_sampler(), dev_->get_texture(renderer_->rt_csm_depth_).view, VK_IMAGE_LAYOUT_DEPTH_STENCIL_READ_ONLY_OPTIMAL};
    VkDescriptorImageInfo img_ls_atlas{dev_->shadow_sampler(), dev_->get_texture(renderer_->rt_local_shadow_atlas_).view, VK_IMAGE_LAYOUT_DEPTH_STENCIL_READ_ONLY_OPTIMAL};

    VkDescriptorImageInfo img_pure{VK_NULL_HANDLE, dev_->get_texture(rt_sweep_pure_).view,    VK_IMAGE_LAYOUT_GENERAL};
    VkDescriptorImageInfo img_lab {VK_NULL_HANDLE, dev_->get_texture(rt_sweep_labeled_).view, VK_IMAGE_LAYOUT_GENERAL};
    VkDescriptorImageInfo img_aux {VK_NULL_HANDLE, dev_->get_texture(rt_sweep_aux_).view,     VK_IMAGE_LAYOUT_GENERAL};

    VkDescriptorBufferInfo b_nan  {dev_->get_buffer(buf_tile_nan_).buf,   0, VK_WHOLE_SIZE};
    VkDescriptorBufferInfo b_cands{dev_->get_buffer(buf_candidates_).buf, 0, VK_WHOLE_SIZE};
    VkDescriptorBufferInfo b_met  {dev_->get_buffer(buf_metrics_).buf,    0, VK_WHOLE_SIZE};

    for (uint32_t s = 0u; s < ring_n; ++s) {
        const auto& fb = renderer_->frame_bufs_[s];
        VkDescriptorBufferInfo b_ubo  {dev_->get_buffer(fb.ubo).buf,                0, VK_WHOLE_SIZE};
        VkDescriptorBufferInfo b_lgt  {dev_->get_buffer(fb.lights).buf,             0, VK_WHOLE_SIZE};
        VkDescriptorBufferInfo b_clust{dev_->get_buffer(fb.cluster_grid).buf,       0, VK_WHOLE_SIZE};
        VkDescriptorBufferInfo b_lstbl{dev_->get_buffer(fb.local_shadow_table).buf, 0, VK_WHOLE_SIZE};

        VkWriteDescriptorSet w[16]{};
        w[0]  = {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, ds_shade_[s], 0,  0, 1, VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER,         nullptr,   &b_ubo,   nullptr};
        w[1]  = {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, ds_shade_[s], 1,  0, 1, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,         nullptr,   &b_lgt,   nullptr};
        w[2]  = {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, ds_shade_[s], 2,  0, 1, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,         nullptr,   &b_nan,   nullptr};
        w[3]  = {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, ds_shade_[s], 3,  0, 1, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, &img_alb,  nullptr,  nullptr};
        w[4]  = {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, ds_shade_[s], 4,  0, 1, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, &img_nrm,  nullptr,  nullptr};
        w[5]  = {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, ds_shade_[s], 5,  0, 1, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, &img_emi,  nullptr,  nullptr};
        w[6]  = {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, ds_shade_[s], 6,  0, 1, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, &img_oid,  nullptr,  nullptr};
        w[7]  = {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, ds_shade_[s], 7,  0, 1, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, &img_dep,  nullptr,  nullptr};
        w[8]  = {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, ds_shade_[s], 8,  0, 1, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, &img_csm,  nullptr,  nullptr};
        w[9]  = {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, ds_shade_[s], 9,  0, 1, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE,          &img_pure, nullptr,  nullptr};
        w[10] = {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, ds_shade_[s], 10, 0, 1, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE,          &img_lab,  nullptr,  nullptr};
        w[11] = {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, ds_shade_[s], 11, 0, 1, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE,          &img_aux,  nullptr,  nullptr};
        w[12] = {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, ds_shade_[s], 12, 0, 1, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,         nullptr,   &b_clust, nullptr};
        w[13] = {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, ds_shade_[s], 13, 0, 1, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,         nullptr,   &b_cands, nullptr};
        w[14] = {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, ds_shade_[s], 14, 0, 1, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,         nullptr,   &b_lstbl, nullptr};
        w[15] = {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, ds_shade_[s], 15, 0, 1, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, &img_ls_atlas, nullptr, nullptr};
        vkUpdateDescriptorSets(vkdev, 16u, w, 0u, nullptr);
    }

    {
        VkWriteDescriptorSet w[4]{};
        w[0] = {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, ds_reduce_, 0, 0, 1, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE,  &img_pure, nullptr, nullptr};
        w[1] = {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, ds_reduce_, 1, 0, 1, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE,  &img_aux,  nullptr, nullptr};
        w[2] = {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, ds_reduce_, 2, 0, 1, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, nullptr,   &b_nan,  nullptr};
        w[3] = {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, ds_reduce_, 3, 0, 1, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, nullptr,   &b_met,  nullptr};
        vkUpdateDescriptorSets(vkdev, 4u, w, 0u, nullptr);
    }

    // Pipeline layouts & compute pipelines
    auto make_pl = [&](VkDescriptorSetLayout dsl, uint32_t pc_size, VkPipelineLayout& out_pl) -> bool {
        VkPushConstantRange pcr{VK_SHADER_STAGE_COMPUTE_BIT, 0u, pc_size};
        VkPipelineLayoutCreateInfo ci{};
        ci.sType                  = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO;
        ci.setLayoutCount         = 1u;
        ci.pSetLayouts            = &dsl;
        ci.pushConstantRangeCount = 1u;
        ci.pPushConstantRanges    = &pcr;
        return vkCreatePipelineLayout(vkdev, &ci, nullptr, &out_pl) == VK_SUCCESS;
    };

    if (!make_pl(dsl_shade_,  sizeof(SweepShadePushConst),  pl_shade_) ||
        !make_pl(dsl_reduce_, sizeof(SweepReducePushConst), pl_reduce_)) {
        out_error = "SweepRenderer: vkCreatePipelineLayout failed";
        shutdown();
        return false;
    }

    auto make_comp = [&](const char* spv_name, VkPipelineLayout pl, VkPipeline& out_pipe) -> bool {
        const std::string spv_path = renderer_->cfg_.shader_spv_dir + "/" + spv_name + ".spv";
        VkShaderModule sm = dev_->load_spv_file(spv_path);
        if (sm == VK_NULL_HANDLE) return false;
        VkComputePipelineCreateInfo ci{};
        ci.sType        = VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO;
        ci.stage.sType  = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
        ci.stage.stage  = VK_SHADER_STAGE_COMPUTE_BIT;
        ci.stage.module = sm;
        ci.stage.pName  = "main";
        ci.layout       = pl;
        VkResult r = vkCreateComputePipelines(vkdev, dev_->pipe_cache(), 1u, &ci, nullptr, &out_pipe);
        vkDestroyShaderModule(vkdev, sm, nullptr);
        return r == VK_SUCCESS;
    };

    if (!make_comp("t1_shade_sweep.comp",       pl_shade_,  pipe_shade_) ||
        !make_comp("sweep_metrics_reduce.comp", pl_reduce_, pipe_reduce_)) {
        out_error = "SweepRenderer: compute pipeline creation failed (missing SPIR-V in " + renderer_->cfg_.shader_spv_dir + ")";
        shutdown();
        return false;
    }

    initialized_ = true;
    return true;
}

void SweepRenderer::shutdown() {
    if (dev_ && dev_->device() != VK_NULL_HANDLE) {
        vkDeviceWaitIdle(dev_->device());
        VkDevice vkdev = dev_->device();
        if (pipe_shade_)  { vkDestroyPipeline(vkdev, pipe_shade_, nullptr);              pipe_shade_  = VK_NULL_HANDLE; }
        if (pipe_reduce_) { vkDestroyPipeline(vkdev, pipe_reduce_, nullptr);             pipe_reduce_ = VK_NULL_HANDLE; }
        if (pl_shade_)    { vkDestroyPipelineLayout(vkdev, pl_shade_, nullptr);          pl_shade_    = VK_NULL_HANDLE; }
        if (pl_reduce_)   { vkDestroyPipelineLayout(vkdev, pl_reduce_, nullptr);         pl_reduce_   = VK_NULL_HANDLE; }
        if (dsl_shade_)   { vkDestroyDescriptorSetLayout(vkdev, dsl_shade_, nullptr);    dsl_shade_   = VK_NULL_HANDLE; }
        if (dsl_reduce_)  { vkDestroyDescriptorSetLayout(vkdev, dsl_reduce_, nullptr);   dsl_reduce_  = VK_NULL_HANDLE; }
        if (desc_pool_)   { vkDestroyDescriptorPool(vkdev, desc_pool_, nullptr);         desc_pool_   = VK_NULL_HANDLE; }

        if (rt_sweep_pure_)    { dev_->destroy_texture(rt_sweep_pure_);    rt_sweep_pure_    = {}; }
        if (rt_sweep_labeled_) { dev_->destroy_texture(rt_sweep_labeled_); rt_sweep_labeled_ = {}; }
        if (rt_sweep_aux_)     { dev_->destroy_texture(rt_sweep_aux_);     rt_sweep_aux_     = {}; }
        if (buf_candidates_)   { dev_->destroy_buffer(buf_candidates_);    buf_candidates_   = {}; }
        if (buf_tile_nan_)     { dev_->destroy_buffer(buf_tile_nan_);      buf_tile_nan_     = {}; }
        if (buf_metrics_)      { dev_->destroy_buffer(buf_metrics_);       buf_metrics_      = {}; }
        if (rb_pure_)          { dev_->destroy_buffer(rb_pure_);           rb_pure_          = {}; }
        if (rb_labeled_)       { dev_->destroy_buffer(rb_labeled_);        rb_labeled_       = {}; }
    }
    ds_shade_.clear();
    ds_reduce_   = VK_NULL_HANDLE;
    renderer_    = nullptr;
    dev_         = nullptr;
    atlas_w_     = 0u;
    atlas_h_     = 0u;
    initialized_ = false;
}

bool SweepRenderer::write_fast_deterministic_png(
    const std::string& path, uint32_t w, uint32_t h,
    const uint8_t* rgba8, std::string& out_png_sha256) {
    if (!rgba8 || w == 0u || h == 0u) return false;
    const size_t px_n = static_cast<size_t>(w) * h;
    std::vector<uint8_t> rgb(px_n * 3u);
    for (size_t i = 0u; i < px_n; ++i) {
        rgb[i * 3u + 0u] = rgba8[i * 4u + 0u];
        rgb[i * 3u + 1u] = rgba8[i * 4u + 1u];
        rgb[i * 3u + 2u] = rgba8[i * 4u + 2u];
    }

    std::vector<uint8_t> png_bytes;
    png_bytes.reserve(px_n / 2u + 4096u);

    png_structp png = png_create_write_struct(PNG_LIBPNG_VER_STRING, nullptr, nullptr, nullptr);
    if (!png) return false;
    png_infop info = png_create_info_struct(png);
    if (!info) {
        png_destroy_write_struct(&png, nullptr);
        return false;
    }
    if (setjmp(png_jmpbuf(png))) {
        png_destroy_write_struct(&png, &info);
        return false;
    }

    png_set_write_fn(png, &png_bytes,
        [](png_structp p, png_bytep data, png_size_t len) {
            auto* vec = static_cast<std::vector<uint8_t>*>(png_get_io_ptr(p));
            vec->insert(vec->end(), data, data + len);
        },
        [](png_structp) {});

    png_set_compression_level(png, 1);
    png_set_filter(png, 0, PNG_FILTER_SUB);
    png_set_IHDR(png, info, w, h, 8, PNG_COLOR_TYPE_RGB,
                 PNG_INTERLACE_NONE, PNG_COMPRESSION_TYPE_DEFAULT, PNG_FILTER_TYPE_DEFAULT);
    png_write_info(png, info);

    std::vector<png_const_bytep> rows(h);
    for (uint32_t y = 0u; y < h; ++y) {
        rows[y] = rgb.data() + static_cast<size_t>(y) * w * 3u;
    }
    png_write_image(png, const_cast<png_bytepp>(rows.data()));
    png_write_end(png, nullptr);
    png_destroy_write_struct(&png, &info);

    out_png_sha256 = sha256_hex_bytes(png_bytes.data(), png_bytes.size());

    std::ofstream f(path, std::ios::binary | std::ios::trunc);
    if (!f) return false;
    f.write(reinterpret_cast<const char*>(png_bytes.data()), static_cast<std::streamsize>(png_bytes.size()));
    return f.good();
}

void SweepRenderer::finalize_metrics_and_hashes(
    const T1SweepTileMetricsGpu* gpu_metrics,
    const uint8_t* pure_rgba8,
    const uint8_t* labeled_rgba8,
    const std::vector<SweepCandidateSpec>& candidates,
    uint32_t cols, uint32_t /*rows*/, uint32_t tile_w, uint32_t tile_h,
    SweepResult& out_result) {
    const uint32_t n = static_cast<uint32_t>(candidates.size());
    out_result.tiles.resize(n);
    out_result.total_nan_inf = 0u;

    for (uint32_t k = 0u; k < n; ++k) {
        const auto& m = gpu_metrics[k];
        auto& tr = out_result.tiles[k];
        tr.index  = k;
        tr.col    = k % cols;
        tr.row    = k / cols;
        tr.tile_x = tr.col * tile_w;
        tr.tile_y = tr.row * tile_h;
        tr.tile_w = tile_w;
        tr.tile_h = tile_h;
        if (!candidates[k].id.empty()) {
            tr.id = candidates[k].id;
        } else {
            char id_buf[16];
            std::snprintf(id_buf, sizeof(id_buf), "#%02u", k);
            tr.id = id_buf;
        }
        tr.params_json_raw = candidates[k].params_json_raw;

        const double total_px = static_cast<double>(std::max(m.total_pixels, 1u));
        const double luma_sum = static_cast<double>(m.luma_sum_lo) +
                                static_cast<double>(m.luma_sum_hi) * 4294967296.0;
        const double mean_l = (luma_sum / total_px) / 255.0;
        const double p05_l  = static_cast<double>(m.p05_bin) / 255.0;
        const double p50_l  = static_cast<double>(m.p50_bin) / 255.0;
        const double p95_l  = static_cast<double>(m.p95_bin) / 255.0;
        const double dr     = (p95_l > 0.0)
            ? std::max(0.0, det_log2_pos(p95_l / std::max(p05_l, 1e-4)))
            : 0.0;

        tr.mean_luma           = round4_det(mean_l);
        tr.p05_luma            = round4_det(p05_l);
        tr.p50_luma            = round4_det(p50_l);
        tr.p95_luma            = round4_det(p95_l);
        tr.clipped_white_pct   = round4_det((static_cast<double>(m.clipped_white_pixels) / total_px) * 100.0);
        tr.crushed_black_pct   = round4_det((static_cast<double>(m.crushed_black_pixels) / total_px) * 100.0);
        tr.dynamic_range_stops = round4_det(dr);
        tr.shadow_coverage_pct = (m.fg_pixels > 0u)
            ? round4_det((static_cast<double>(m.shadowed_fg_pixels) / static_cast<double>(m.fg_pixels)) * 100.0)
            : 0.0;
        tr.silhouette_fill_pct = round4_det((static_cast<double>(m.fg_pixels) / total_px) * 100.0);
        tr.nan_inf_count       = m.nan_inf_count;
        tr.total_pixels        = m.total_pixels;
        tr.fg_pixels           = m.fg_pixels;
        out_result.total_nan_inf += m.nan_inf_count;
    }

    // Parallel deterministic per-tile SHA-256 hashing (zero shared mutable state across tiles)
    const uint32_t workers = std::min<uint32_t>(std::max<uint32_t>(1u, std::min<uint32_t>(4u, n)), n);
    std::vector<std::thread> pool;
    pool.reserve(workers);
    for (uint32_t w = 0u; w < workers; ++w) {
        pool.emplace_back([&, w]() {
            for (uint32_t k = w; k < n; k += workers) {
                auto& tr = out_result.tiles[k];
                tr.tile_sha256 = sha256_tile_rgba8(pure_rgba8, atlas_w_, tr.tile_x, tr.tile_y, tr.tile_w, tr.tile_h);
                tr.labeled_tile_sha256 = sha256_tile_rgba8(labeled_rgba8, atlas_w_, tr.tile_x, tr.tile_y, tr.tile_w, tr.tile_h);
            }
        });
    }
    for (auto& t : pool) t.join();

    const size_t atlas_bytes = static_cast<size_t>(atlas_w_) * atlas_h_ * 4u;
    out_result.atlas_pure_sha256    = sha256_hex_bytes(pure_rgba8, atlas_bytes);
    out_result.atlas_labeled_sha256 = sha256_hex_bytes(labeled_rgba8, atlas_bytes);
}

bool SweepRenderer::execute_t3_sweep(
    const T1FrameRecorder& base_rec,
    const std::vector<SweepCandidateSpec>& candidates,
    const SweepConfig& cfg,
    uint32_t cols, uint32_t rows, uint32_t tile_w, uint32_t tile_h,
    SweepResult& out_result,
    bool keep_rgba8_copy) {
    using Clock = std::chrono::steady_clock;
    const auto t_gpu0 = Clock::now();
    const uint32_t n = static_cast<uint32_t>(candidates.size());

    const size_t atlas_bytes = static_cast<size_t>(atlas_w_) * atlas_h_ * 4u;
    std::vector<uint8_t> pure_atlas(atlas_bytes, 0u);
    std::vector<uint8_t> labeled_atlas(atlas_bytes, 0u);
    for (size_t i = 0u; i < static_cast<size_t>(atlas_w_) * atlas_h_; ++i) {
        pure_atlas[i * 4u + 0u] = 8u; pure_atlas[i * 4u + 1u] = 8u; pure_atlas[i * 4u + 2u] = 10u; pure_atlas[i * 4u + 3u] = 255u;
    }

    std::array<T1SweepTileMetricsGpu, kSweepMaxCandidatesT1T2> gpu_metrics{};
    const std::vector<T1PbrMaterial> saved_materials = renderer_->materials_;
    auto restore_materials = [&]() {
        for (uint32_t mid = 0u; mid < static_cast<uint32_t>(saved_materials.size()); ++mid) {
            renderer_->update_material(mid, saved_materials[mid]);
        }
    };
    for (uint32_t k = 0u; k < n; ++k) {
        const auto& spec = candidates[k];
        T1FrameRecorder rec = spec.scene_override ? *spec.scene_override : base_rec;
        T1SceneAtmosphere atm = rec.atmosphere();
        if (spec.has_exposure)          atm.exposure          = spec.exposure;
        if (spec.has_fog_density)       atm.fog_density       = spec.fog_density;
        if (spec.has_fog_color)         std::memcpy(atm.fog_color, spec.fog_color, sizeof(float) * 3u);
        if (spec.has_ambient_ground)    std::memcpy(atm.ambient_ground, spec.ambient_ground, sizeof(float) * 3u);
        if (spec.has_ambient_sky)       std::memcpy(atm.ambient_sky, spec.ambient_sky, sizeof(float) * 3u);
        if (spec.has_ambient_intensity) atm.ambient_intensity = spec.ambient_intensity;
        if (spec.has_sky_horizon)       std::memcpy(atm.sky_horizon, spec.sky_horizon, sizeof(float) * 3u);
        if (spec.has_sky_zenith)        std::memcpy(atm.sky_zenith, spec.sky_zenith, sizeof(float) * 3u);
        if (spec.has_sscs_strength)     atm.sscs_strength     = spec.sscs_strength;
        rec.set_atmosphere(atm);
        if (spec.has_csm_enabled)         rec.set_csm_enabled(spec.csm_enabled);
        if (spec.has_sscs_enabled)        rec.set_sscs_enabled(spec.sscs_enabled);
        if (spec.has_camera_override)     rec.set_camera_override(spec.camera_override);
        if (spec.has_projection_override) rec.set_projection(spec.projection_override);
        if (spec.has_anim_phase)          rec.set_time_sec(spec.anim_phase);
        else if (spec.has_tick)           rec.set_time_sec(static_cast<float>(spec.tick) / 60.0f);
        rec.set_shade_mode(spec.shade_mode);

        if (spec.has_sun_color || spec.has_sun_intensity || spec.has_sun_dir) {
            auto& ml = rec.mutable_lights();
            bool patched = false;
            for (auto& sl : ml) {
                if (sl.light_type == 0u) {
                    if (spec.has_sun_color) {
                        sl.color[0] = spec.sun_color[0];
                        sl.color[1] = spec.sun_color[1];
                        sl.color[2] = spec.sun_color[2];
                    }
                    if (spec.has_sun_intensity) {
                        sl.intensity = spec.sun_intensity;
                    }
                    if (spec.has_sun_dir) {
                        const Vec3 d = norm3({spec.sun_dir[0], spec.sun_dir[1], spec.sun_dir[2]});
                        sl.direction[0] = -d.x;
                        sl.direction[1] = -d.y;
                        sl.direction[2] = -d.z;
                    }
                    patched = true;
                    break;
                }
            }
            if (!patched) {
                AeFrameLightV3 sun{};
                sun.light_type = 0u;
                const Vec3 d = spec.has_sun_dir
                    ? norm3({spec.sun_dir[0], spec.sun_dir[1], spec.sun_dir[2]})
                    : norm3({0.42f, 0.80f, 0.42f});
                sun.direction[0] = -d.x; sun.direction[1] = -d.y; sun.direction[2] = -d.z;
                sun.color[0]     = spec.has_sun_color ? spec.sun_color[0] : 1.0f;
                sun.color[1]     = spec.has_sun_color ? spec.sun_color[1] : 0.96f;
                sun.color[2]     = spec.has_sun_color ? spec.sun_color[2] : 0.90f;
                sun.intensity    = spec.has_sun_intensity ? spec.sun_intensity : 3.0f;
                sun.volumetric   = 1.0f;
                rec.push_light(sun, true);
            }
        }

        const bool has_mat_ov =
            spec.has_roughness_override || spec.has_metallic_override ||
            spec.has_base_color_tint || spec.has_base_color_override ||
            std::fabs(spec.roughness_scale - 1.0f) > 1e-5f ||
            std::fabs(spec.metallic_scale - 1.0f) > 1e-5f;
        if (has_mat_ov) {
            for (uint32_t mid = 0u; mid < static_cast<uint32_t>(saved_materials.size()); ++mid) {
                T1PbrMaterial m = saved_materials[mid];
                if (spec.has_base_color_override) {
                    m.base_color_factor[0] = spec.base_color_override[0];
                    m.base_color_factor[1] = spec.base_color_override[1];
                    m.base_color_factor[2] = spec.base_color_override[2];
                } else if (spec.has_base_color_tint) {
                    m.base_color_factor[0] *= spec.base_color_tint[0];
                    m.base_color_factor[1] *= spec.base_color_tint[1];
                    m.base_color_factor[2] *= spec.base_color_tint[2];
                }
                if (spec.has_roughness_override) {
                    m.pbr_factors[1] = std::clamp(spec.roughness_override, 0.04f, 0.98f);
                } else {
                    m.pbr_factors[1] = std::clamp(m.pbr_factors[1] * spec.roughness_scale, 0.04f, 0.98f);
                }
                if (spec.has_metallic_override) {
                    m.pbr_factors[0] = std::clamp(spec.metallic_override, 0.0f, 1.0f);
                } else {
                    m.pbr_factors[0] = std::clamp(m.pbr_factors[0] * spec.metallic_scale, 0.0f, 1.0f);
                }
                renderer_->update_material(mid, m);
            }
        }

        // Reset temporal history before EVERY candidate for 0 cross-tile pollution (Order-Reversal Parity!)
        renderer_->reset_temporal_history();
        T1FrameStats st{};
        T1ReadbackData rb{};
        const bool ok_ren = renderer_->render_frame(rec, true, false, st, &rb, nullptr);
        if (has_mat_ov) restore_materials();
        if (!ok_ren) {
            out_result.ok = false;
            out_result.error_code = "SWEEP_T3_RENDER_FAILED";
            out_result.error_message = "T3 candidate render_frame failed at index " + std::to_string(k);
            return false;
        }

        const uint32_t col = k % cols;
        const uint32_t row = k / cols;
        const uint32_t tx  = col * tile_w;
        const uint32_t ty  = row * tile_h;

        std::array<uint32_t, 256> hist{};
        uint32_t luma_sum = 0u, clipped = 0u, crushed = 0u, fg = 0u, sh_fg = 0u;

        for (uint32_t y = 0u; y < tile_h; ++y) {
            const uint32_t sy = (rb.height == tile_h) ? y : ((y * rb.height) / tile_h);
            for (uint32_t x = 0u; x < tile_w; ++x) {
                const uint32_t sx = (rb.width == tile_w) ? x : ((x * rb.width) / tile_w);
                const size_t sidx = static_cast<size_t>(sy) * rb.width + sx;
                const size_t doff = (static_cast<size_t>(ty + y) * atlas_w_ + (tx + x)) * 4u;
                const uint8_t r8 = rb.rgba8[sidx * 4u + 0u];
                const uint8_t g8 = rb.rgba8[sidx * 4u + 1u];
                const uint8_t b8 = rb.rgba8[sidx * 4u + 2u];
                pure_atlas[doff + 0u] = r8;
                pure_atlas[doff + 1u] = g8;
                pure_atlas[doff + 2u] = b8;
                pure_atlas[doff + 3u] = 255u;

                const uint32_t luma8 = (54u * r8 + 183u * g8 + 19u * b8 + 128u) >> 8u;
                ++hist[luma8];
                luma_sum += luma8;
                if (luma8 >= 254u) ++clipped;
                if (luma8 <= 4u)   ++crushed;
                if (sidx < rb.object_id.size() && rb.object_id[sidx] != 0u) {
                    ++fg;
                    if (sidx < rb.shadow_mask.size() && rb.shadow_mask[sidx] < 0.5f) ++sh_fg;
                }
            }
        }

        const uint32_t total = tile_w * tile_h;
        const uint32_t t05 = std::max(1u, (total * 5u  + 99u) / 100u);
        const uint32_t t50 = std::max(1u, (total * 50u + 99u) / 100u);
        const uint32_t t95 = std::max(1u, (total * 95u + 99u) / 100u);
        uint32_t acc = 0u, p05 = 0u, p50 = 0u, p95 = 0u;
        bool g05 = false, g50 = false, g95 = false;
        for (uint32_t b = 0u; b < 256u; ++b) {
            acc += hist[b];
            if (!g05 && acc >= t05) { p05 = b; g05 = true; }
            if (!g50 && acc >= t50) { p50 = b; g50 = true; }
            if (!g95 && acc >= t95) { p95 = b; g95 = true; }
        }
        auto& gm = gpu_metrics[k];
        gm.total_pixels         = total;
        gm.fg_pixels            = fg;
        gm.shadowed_fg_pixels   = sh_fg;
        gm.clipped_white_pixels = clipped;
        gm.crushed_black_pixels = crushed;
        gm.nan_inf_count        = st.nan_inf_count;
        gm.luma_sum_lo          = luma_sum;
        gm.p05_bin              = p05;
        gm.p50_bin              = p50;
        gm.p95_bin              = p95;
    }

    labeled_atlas = pure_atlas;
    if (cfg.draw_labels) {
        for (uint32_t k = 0u; k < n; ++k) {
            stamp_cpu_tile_label(labeled_atlas.data(), atlas_w_,
                                 (k % cols) * tile_w, (k / cols) * tile_h, tile_w, tile_h, k);
        }
    }
    out_result.gpu_submit_wait_ms = std::chrono::duration<double, std::milli>(Clock::now() - t_gpu0).count();

    const auto t_hash0 = Clock::now();
    finalize_metrics_and_hashes(gpu_metrics.data(), pure_atlas.data(), labeled_atlas.data(),
                                candidates, cols, rows, tile_w, tile_h, out_result);
    out_result.hash_ms = std::chrono::duration<double, std::milli>(Clock::now() - t_hash0).count();

    if (!cfg.out_png_path.empty()) {
        const auto t_png0 = Clock::now();
        if (!write_fast_deterministic_png(cfg.out_png_path, atlas_w_, atlas_h_, labeled_atlas.data(), out_result.sheet_png_sha256)) {
            out_result.ok = false;
            out_result.error_code = "SWEEP_PNG_WRITE_FAILED";
            out_result.error_message = "Failed to write contact sheet PNG: " + cfg.out_png_path;
            return false;
        }
        out_result.sheet_png_path = cfg.out_png_path;
        out_result.png_encode_ms = std::chrono::duration<double, std::milli>(Clock::now() - t_png0).count();
    }
    if (keep_rgba8_copy) out_result.atlas_labeled_rgba8 = std::move(labeled_atlas);
    out_result.ok = true;
    return true;
}

bool SweepRenderer::execute_sweep(
    const T1FrameRecorder& base_rec,
    const std::vector<SweepCandidateSpec>& candidates,
    const SweepConfig& cfg,
    SweepResult& out_result,
    bool keep_rgba8_copy) {

    using Clock = std::chrono::steady_clock;
    const auto t_wall0 = Clock::now();
    out_result = {};

    if (!initialized_ || !renderer_ || !dev_) {
        out_result.error_code = "SWEEP_NOT_INITIALIZED";
        out_result.error_message = "SweepRenderer is not initialized";
        return false;
    }
    const uint32_t n = static_cast<uint32_t>(candidates.size());
    if (n == 0u) {
        out_result.error_code = "SWEEP_EMPTY_CANDIDATES";
        out_result.error_message = "Sweep requires at least 1 candidate";
        return false;
    }

    const QualityTier tier = renderer_->active_tier();
    const uint32_t max_cands = (tier == QualityTier::T3) ? kSweepMaxCandidatesT3 : kSweepMaxCandidatesT1T2;
    if (n > max_cands) {
        out_result.error_code = (tier == QualityTier::T3) ? "SWEEP_T3_CANDIDATE_CAP_EXCEEDED" : "SWEEP_CANDIDATE_CAP_EXCEEDED";
        out_result.error_message = "Candidate count " + std::to_string(n) + " exceeds tier limit " + std::to_string(max_cands);
        return false;
    }

    uint32_t cols = cfg.cols;
    uint32_t rows = cfg.rows;
    if (cols == 0u || rows == 0u) {
        if (n <= 16u) { cols = 4u; rows = 4u; }
        else          { cols = 8u; rows = 8u; }
    }
    if (cols * rows < n || (atlas_w_ % cols) != 0u || (atlas_h_ % rows) != 0u) {
        out_result.error_code = "SWEEP_INVALID_GRID";
        out_result.error_message = "Invalid sweep grid dimensions for atlas";
        return false;
    }
    const uint32_t tile_w = atlas_w_ / cols;
    const uint32_t tile_h = atlas_h_ / rows;

    const SweepResolvedPath auto_path = classify_candidates(candidates);
    SweepResolvedPath resolved_path   = auto_path;
    if (cfg.path_mode == SweepPathMode::ForceFast) {
        if (auto_path == SweepResolvedPath::FullPath) {
            out_result.error_code = "SWEEP_FAST_PATH_INCOMPATIBLE";
            out_result.error_message = "Fast-Path forced, but candidates vary camera, sun_dir, tick, pose, or scene";
            return false;
        }
        resolved_path = SweepResolvedPath::FastPath;
    } else if (cfg.path_mode == SweepPathMode::ForceFull) {
        resolved_path = SweepResolvedPath::FullPath;
    }

    out_result.tier            = tier;
    out_result.resolved_path   = resolved_path;
    out_result.atlas_width     = atlas_w_;
    out_result.atlas_height    = atlas_h_;
    out_result.cols            = cols;
    out_result.rows            = rows;
    out_result.tile_width      = tile_w;
    out_result.tile_height     = tile_h;
    out_result.candidate_count = n;

    if (tier == QualityTier::T3) {
        const bool ok = execute_t3_sweep(base_rec, candidates, cfg, cols, rows, tile_w, tile_h, out_result, keep_rgba8_copy);
        out_result.total_wall_ms = std::chrono::duration<double, std::milli>(Clock::now() - t_wall0).count();
        return ok;
    }

    // -------------------------------------------------------------------------
    // T1 / T2 Shared Single-CommandBuffer Sweep (Fast-Path & Full-Path)
    // -------------------------------------------------------------------------
    const uint32_t mesh_cnt = static_cast<uint32_t>(renderer_->meshes_.size());
    const uint32_t skin_cnt = static_cast<uint32_t>(renderer_->skin_meshes_.size());

    struct PackedScene {
        std::vector<AeMat3x4>          xforms;
        std::vector<AeMat3x4>          prev_xforms;
        std::vector<AeGpuInstanceMeta> metas;
        const T1DualQuat*              bones_ptr  = nullptr;
        uint32_t                       bone_count = 0u;
    };

    auto pack_scene = [&](const T1FrameRecorder& rec, PackedScene& out) {
        out = {};
        const auto& src_insts = rec.instances();
        const auto& src_bones = rec.curr_bones();
        out.bones_ptr  = src_bones.empty() ? nullptr : src_bones.data();
        out.bone_count = static_cast<uint32_t>(std::min<size_t>(src_bones.size(), renderer_->cfg_.max_bones_total));
        out.xforms.reserve(std::min<size_t>(src_insts.size(), renderer_->cfg_.max_instances));
        out.prev_xforms.reserve(std::min<size_t>(src_insts.size(), renderer_->cfg_.max_instances));
        out.metas.reserve(std::min<size_t>(src_insts.size(), renderer_->cfg_.max_instances));

        for (size_t i = 0; i < src_insts.size(); ++i) {
            const auto& si = src_insts[i];
            if (out.xforms.size() >= renderer_->cfg_.max_instances) break;
            if (si.mesh_id >= renderer_->meshes_.size()) continue;
            const auto& mesh = renderer_->meshes_[si.mesh_id];
            const uint32_t resolved_mat = (si.material_id != T1_INVALID_INDEX) ? si.material_id : mesh.default_mat_id;
            if ((si.material_id != T1_INVALID_INDEX && si.material_id >= renderer_->materials_.size()) ||
                resolved_mat >= renderer_->materials_.size()) continue;
            bool fin_ok = true;
            for (int k = 0; k < 16; ++k) {
                if (!std::isfinite(si.transform[k])) { fin_ok = false; break; }
            }
            if (!fin_ok) continue;
            if (mesh.is_skinned && si.skin_pose_offset != T1_INVALID_INDEX) {
                if (mesh.skin_slot >= renderer_->skin_meshes_.size() ||
                    si.skin_pose_offset + renderer_->skin_meshes_[mesh.skin_slot].bone_count > out.bone_count) {
                    continue;
                }
            }
            const uint32_t draw_idx = static_cast<uint32_t>(out.xforms.size());
            const uint32_t obj_id   = (si.instance_id != 0u) ? si.instance_id : (draw_idx + 1u);
            uint32_t flags = si.flags;
            if (mesh.is_skinned && !rec.character_shadows_enabled()) flags &= ~T1_INST_FLAG_CAST_SHADOW;

            AeGpuInstanceMeta meta{};
            meta.mesh_id           = si.mesh_id;
            meta.material_override = si.material_id;
            meta.object_id         = obj_id;
            meta.flags             = flags;
            meta.skin_pose_offset  = si.skin_pose_offset;
            meta.draw_index        = draw_idx;
            meta.set_tint(1.0f, 1.0f, 1.0f, 1.0f);
            out.xforms.push_back(ae_mat3x4_from_col_major(si.transform));
            out.prev_xforms.push_back(ae_mat3x4_from_col_major(si.prev_transform));
            out.metas.push_back(meta);
        }
    };

    PackedScene base_scene{};
    pack_scene(base_rec, base_scene);
    std::vector<PackedScene> override_scenes(n);
    if (resolved_path == SweepResolvedPath::FullPath) {
        for (uint32_t k = 0u; k < n; ++k) {
            if (candidates[k].scene_override != nullptr) {
                pack_scene(*candidates[k].scene_override, override_scenes[k]);
            }
        }
    }

    // Extract base directional sun & lights (zero implicit sun when no directional light is submitted)
    float base_sun_dir[3] = {0.42f, 0.80f, 0.42f};
    float base_sun_col[3] = {1.0f, 0.96f, 0.90f};
    float base_sun_int    = 0.0f;
    const auto& src_lights = base_rec.lights();
    const uint32_t light_count = std::min<uint32_t>(static_cast<uint32_t>(src_lights.size()), T1_MAX_LIGHTS);
    renderer_->scratch_lights_.resize(std::max(1u, light_count));
    bool found_dir = false;
    for (uint32_t i = 0u; i < light_count; ++i) {
        const auto& sl = src_lights[i];
        T1LightGpu gl{};
        gl.pos_radius[0]      = sl.position[0];  gl.pos_radius[1] = sl.position[1];  gl.pos_radius[2] = sl.position[2];  gl.pos_radius[3] = sl.radius;
        gl.dir_range[0]       = sl.direction[0]; gl.dir_range[1]  = sl.direction[1]; gl.dir_range[2]  = sl.direction[2]; gl.dir_range[3]  = sl.range;
        gl.color_intensity[0] = sl.color[0];     gl.color_intensity[1] = sl.color[1]; gl.color_intensity[2] = sl.color[2]; gl.color_intensity[3] = sl.intensity;
        gl.light_type         = sl.light_type;
        gl.cos_inner          = sl.cos_inner;
        gl.cos_outer          = sl.cos_outer;
        const bool cast_sh    = (i < base_rec.light_cast_shadows().size()) ? (base_rec.light_cast_shadows()[i] != 0u) : true;
        uint32_t lflags       = cast_sh ? 0u : T1_LIGHT_FLAG_NO_SHADOW;
        if (i < base_rec.light_exts().size()) {
            const T1LightExtDesc& ext = base_rec.light_exts()[i];
            lflags |= (static_cast<uint32_t>(ext.shape) & 0x3u) << T1_LIGHT_FLAG_AREA_SHAPE_SHIFT;
            Vec3 tax{ext.tangent_axis[0], ext.tangent_axis[1], ext.tangent_axis[2]};
            if (len3(tax) > 1e-5f) tax = norm3(tax);
            else tax = {1.0f, 0.0f, 0.0f};
            if (ext.radius_m >= 0.0f) {
                gl.pos_radius[3] = ext.radius_m;
            }
            gl.area_tangent_len[0] = tax.x;
            gl.area_tangent_len[1] = tax.y;
            gl.area_tangent_len[2] = tax.z;
            gl.area_tangent_len[3] = std::max(ext.width_m, 0.0f);
            gl.area_dims[0]        = std::max(ext.height_m, 0.0f);
            gl.area_dims[1]        = std::max(ext.shadow_near_m, 0.0f);
        } else {
            gl.area_tangent_len[0] = 1.0f;
        }
        gl.area_dims[2]       = std::max(sl.volumetric, 0.0f);
        gl.flags              = lflags;
        renderer_->scratch_lights_[i] = gl;
        if (sl.light_type == 0u && !found_dir) {
            Vec3 d = norm3({-sl.direction[0], -sl.direction[1], -sl.direction[2]});
            base_sun_dir[0] = d.x; base_sun_dir[1] = d.y; base_sun_dir[2] = d.z;
            base_sun_col[0] = sl.color[0]; base_sun_col[1] = sl.color[1]; base_sun_col[2] = sl.color[2];
            base_sun_int    = sl.intensity;
            found_dir       = true;
        }
    }

    // Upload T1SweepCandidateGpu[64] directly to mapped HostShared SSBO
    std::array<T1SweepCandidateGpu, kSweepMaxCandidatesT1T2> gpu_cands{};
    for (uint32_t k = 0u; k < n; ++k) {
        const T1FrameRecorder& cref = (candidates[k].scene_override) ? *candidates[k].scene_override : base_rec;
        gpu_cands[k] = pack_candidate_gpu(candidates[k], cref, base_sun_col, base_sun_int, k, cfg.draw_labels);
    }
    std::memcpy(dev_->get_buffer(buf_candidates_).mapped, gpu_cands.data(), sizeof(gpu_cands));

    const auto t_gpu0 = Clock::now();
    const uint64_t fidx   = renderer_->frame_counter_++;
    const uint32_t ring_s = static_cast<uint32_t>(fidx % dev_->frames_in_flight());
    T1FrameSyncSlot& slot = dev_->acquire_frame_slot(fidx);
    auto& fb              = renderer_->frame_bufs_[ring_s];
    VkCommandBuffer cmd   = slot.cmd;

    if (light_count > 0u) {
        (void)dev_->upload_buffer_async(fb.lights, renderer_->scratch_lights_.data(),
                                        static_cast<uint64_t>(light_count) * sizeof(T1LightGpu), 0u);
    }
    dev_->record_pending_uploads_to_slot(slot);

    vkCmdFillBuffer(cmd, dev_->get_buffer(buf_tile_nan_).buf, 0, sizeof(uint32_t) * kSweepMaxCandidatesT1T2, 0u);
    vkCmdFillBuffer(cmd, dev_->get_buffer(buf_metrics_).buf,  0, sizeof(T1SweepTileMetricsGpu) * kSweepMaxCandidatesT1T2, 0u);

    // Transition dedicated sweep atlas targets to GENERAL once before shading
    auto transition_atlas_general = [&](TextureHandle th, bool clear_bg) {
        if (clear_bg) {
            VkClearColorValue bg{{0.03f, 0.032f, 0.038f, 1.0f}};
            VkImageSubresourceRange rng{VK_IMAGE_ASPECT_COLOR_BIT, 0u, 1u, 0u, 1u};
            T1VulkanDevice::cmd_transition_image(cmd, dev_->get_texture(th).img,
                VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
                VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT,
                0, VK_ACCESS_TRANSFER_WRITE_BIT);
            vkCmdClearColorImage(cmd, dev_->get_texture(th).img,
                                 VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, &bg, 1u, &rng);
            T1VulkanDevice::cmd_transition_image(cmd, dev_->get_texture(th).img,
                VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, VK_IMAGE_LAYOUT_GENERAL,
                VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                VK_ACCESS_TRANSFER_WRITE_BIT, VK_ACCESS_SHADER_WRITE_BIT);
        } else {
            T1VulkanDevice::cmd_transition_image(cmd, dev_->get_texture(th).img,
                VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_GENERAL,
                VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                0, VK_ACCESS_SHADER_WRITE_BIT);
        }
    };
    const bool need_bg_clear = (resolved_path == SweepResolvedPath::FullPath && n < cols * rows);
    transition_atlas_general(rt_sweep_pure_,    need_bg_clear);
    transition_atlas_general(rt_sweep_labeled_, need_bg_clear);
    transition_atlas_general(rt_sweep_aux_,     false);

    const bool use_t2 = (tier == QualityTier::T2);
    const bool gbuf_fits_tile = (!use_t2 && renderer_->cfg_.width >= tile_w && renderer_->cfg_.height >= tile_h) ||
                                (use_t2 && renderer_->cfg_.width == tile_w && renderer_->cfg_.height == tile_h);
    const uint32_t gbuf_w = gbuf_fits_tile ? tile_w : renderer_->cfg_.width;
    const uint32_t gbuf_h = gbuf_fits_tile ? tile_h : renderer_->cfg_.height;

    VkBuffer vbo_handle = dev_->get_buffer(renderer_->unified_vbo_).buf;
    VkBuffer ibo_handle = dev_->get_buffer(renderer_->unified_ibo_).buf;
    VkDeviceSize zero_off = 0u;

    auto cmd_draw_buckets = [&](VkBuffer ind_buf, VkDeviceSize count_off, uint32_t act_n) {
        if (mesh_cnt == 0u || act_n == 0u) return;
        if (dev_->draw_indirect_count_enabled()) {
            dev_->pfn_cmd_draw_indexed_indirect_count()(
                cmd, ind_buf, 0, dev_->get_buffer(fb.cull_control).buf, count_off,
                mesh_cnt, sizeof(VkDrawIndexedIndirectCommand));
        } else {
            vkCmdDrawIndexedIndirect(cmd, ind_buf, 0, mesh_cnt, sizeof(VkDrawIndexedIndirectCommand));
        }
    };

    const T1FrameRecorder* loaded_scene_ptr = nullptr;
    uint32_t loaded_active_n   = 0u;
    uint32_t loaded_bone_count = 0u;

    auto record_gbuffer_pass = [&](uint32_t pass_idx,
                                   const T1FrameRecorder& cur_rec,
                                   const PackedScene& cur_scene,
                                   const AeFrameCameraV3& in_cam,
                                   const T1CameraProjection& in_proj,
                                   const float sun_dir[3],
                                   bool csm_on, bool sscs_on,
                                   float time_sec_override) {
        const bool need_scene_upload = (loaded_scene_ptr != &cur_rec);
        if (pass_idx > 0u) {
            T1VulkanDevice::cmd_memory_barrier(cmd,
                VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT |
                VK_PIPELINE_STAGE_LATE_FRAGMENT_TESTS_BIT | VK_PIPELINE_STAGE_VERTEX_SHADER_BIT,
                VK_PIPELINE_STAGE_TRANSFER_BIT | VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT |
                VK_PIPELINE_STAGE_VERTEX_SHADER_BIT | VK_PIPELINE_STAGE_EARLY_FRAGMENT_TESTS_BIT |
                VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT,
                VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT |
                VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT | VK_ACCESS_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT,
                VK_ACCESS_TRANSFER_WRITE_BIT | VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT |
                VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT | VK_ACCESS_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT);
        }

        if (need_scene_upload) {
            loaded_scene_ptr  = &cur_rec;
            loaded_active_n   = static_cast<uint32_t>(cur_scene.xforms.size());
            loaded_bone_count = cur_scene.bone_count;
            renderer_->active_soa_count_ = loaded_active_n;

            if (loaded_active_n > 0u) {
                cmd_update_buf_chunked(cmd, dev_->get_buffer(fb.delta_xforms).buf, 0,
                                       cur_scene.xforms.data(),
                                       static_cast<VkDeviceSize>(loaded_active_n) * sizeof(AeMat3x4));
                cmd_update_buf_chunked(cmd, dev_->get_buffer(fb.delta_prev_xforms).buf, 0,
                                       cur_scene.prev_xforms.data(),
                                       static_cast<VkDeviceSize>(loaded_active_n) * sizeof(AeMat3x4));
                cmd_update_buf_chunked(cmd, dev_->get_buffer(fb.delta_metas).buf, 0,
                                       cur_scene.metas.data(),
                                       static_cast<VkDeviceSize>(loaded_active_n) * sizeof(AeGpuInstanceMeta));
            }
            if (loaded_bone_count > 0u && cur_scene.bones_ptr != nullptr) {
                cmd_update_buf_chunked(cmd, dev_->get_buffer(fb.curr_bones).buf, 0,
                                       cur_scene.bones_ptr,
                                       static_cast<VkDeviceSize>(loaded_bone_count) * sizeof(T1DualQuat));
            }
            T1VulkanDevice::cmd_memory_barrier(cmd,
                VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                VK_ACCESS_TRANSFER_WRITE_BIT, VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT);

            if (loaded_active_n > 0u) {
                vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, renderer_->pipe_delta_);
                vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, renderer_->pl_delta_, 0, 1, &renderer_->ds_delta_[ring_s], 0, nullptr);
                const LocalSceneDeltaPushConst dpc{2u, loaded_active_n, 1u, 1u, 1u, loaded_active_n};
                vkCmdPushConstants(cmd, renderer_->pl_delta_, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(dpc), &dpc);
                vkCmdDispatch(cmd, (loaded_active_n + 255u) >> 8u, 1u, 1u);
            }
        }

        AeFrameCameraV3 cam = in_cam;
        cam.width  = gbuf_w;
        cam.height = gbuf_h;
        // Sweep renders into tile-sized (gbuf_w x gbuf_h) targets independent of the game's
        // swapchain dimensions; always match the tile's physical pixel aspect ratio so e.g.
        // 16:9 game cameras are never anamorphically squished inside square sweep tiles.
        cam.aspect = static_cast<float>(gbuf_w) / static_cast<float>(gbuf_h);

        const auto& atm = cur_rec.atmosphere();
        T1FrameUbo ubo{};
        T1Renderer::compute_camera_matrices_ext(cam, in_proj, ubo.view, ubo.proj, ubo.view_proj, ubo.inv_view_proj, 0.0f, 0.0f);
        renderer_->compute_csm_matrices(cam, in_proj, sun_dir, atm.csm_splits, ubo.csm_vp);
        ubo.csm_splits[0] = atm.csm_splits[0]; ubo.csm_splits[1] = atm.csm_splits[1];
        ubo.csm_splits[2] = atm.csm_splits[2]; ubo.csm_splits[3] = atm.csm_bias;
        ubo.cam_pos[0] = cam.position[0]; ubo.cam_pos[1] = cam.position[1]; ubo.cam_pos[2] = cam.position[2]; ubo.cam_pos[3] = time_sec_override;
        ubo.sun_dir[0] = sun_dir[0]; ubo.sun_dir[1] = sun_dir[1]; ubo.sun_dir[2] = sun_dir[2]; ubo.sun_dir[3] = base_sun_int;
        ubo.sun_color[0] = base_sun_col[0]; ubo.sun_color[1] = base_sun_col[1]; ubo.sun_color[2] = base_sun_col[2]; ubo.sun_color[3] = atm.ambient_intensity;
        ubo.sky_horizon[0] = atm.sky_horizon[0]; ubo.sky_horizon[1] = atm.sky_horizon[1]; ubo.sky_horizon[2] = atm.sky_horizon[2]; ubo.sky_horizon[3] = atm.cloud_strength;
        ubo.sky_zenith[0]  = atm.sky_zenith[0];  ubo.sky_zenith[1]  = atm.sky_zenith[1];  ubo.sky_zenith[2]  = atm.sky_zenith[2];  ubo.sky_zenith[3]  = atm.sun_disc_strength;
        ubo.fog_color_density[0] = atm.fog_color[0]; ubo.fog_color_density[1] = atm.fog_color[1]; ubo.fog_color_density[2] = atm.fog_color[2]; ubo.fog_color_density[3] = atm.fog_density;
        ubo.ambient_ground[0] = atm.ambient_ground[0]; ubo.ambient_ground[1] = atm.ambient_ground[1]; ubo.ambient_ground[2] = atm.ambient_ground[2];
        ubo.ambient_sky[0]    = atm.ambient_sky[0];    ubo.ambient_sky[1]    = atm.ambient_sky[1];    ubo.ambient_sky[2]    = atm.ambient_sky[2];    ubo.ambient_sky[3]    = atm.sun_angular_rad;
        ubo.post_params[0] = (cam.exposure > 0.01f) ? cam.exposure : atm.exposure;
        ubo.post_params[1] = atm.sscs_length_m; ubo.post_params[2] = atm.sscs_thickness; ubo.post_params[3] = atm.sscs_strength;
        ubo.dims_counts[0] = gbuf_w; ubo.dims_counts[1] = gbuf_h; ubo.dims_counts[2] = light_count; ubo.dims_counts[3] = loaded_active_n;
        ubo.flags_pad[0]   = csm_on ? 1u : 0u; ubo.flags_pad[1] = sscs_on ? 1u : 0u;
        ubo.flags_pad[2]   = renderer_->cfg_.csm_resolution; ubo.flags_pad[3] = 0u;

        AeGpuCullUbo cubo{};
        T1Renderer::extract_frustum_planes(ubo.view_proj, cubo.frustum);
        for (uint32_t c = 0u; c < T1_MAX_CSM_CASCADES; ++c) {
            T1Renderer::extract_frustum_planes(ubo.csm_vp[c], cubo.csm_frustum[c]);
        }
        cubo.instance_count       = loaded_active_n;
        cubo.mesh_count           = mesh_cnt;
        cubo.skin_mesh_count      = skin_cnt;
        cubo.max_global_meshlets  = renderer_->cfg_.max_global_meshlets;
        cubo.enable_csm           = csm_on ? 1u : 0u;
        cubo.enable_char_shadows  = cur_rec.character_shadows_enabled() ? 1u : 0u;
        cubo.total_bones_capacity = loaded_bone_count;

        T1LocalShadowTableGpu ls_tbl{};
        renderer_->build_local_shadow_table(cam, cubo.frustum, renderer_->scratch_lights_.data(), light_count,
                                            cur_rec.local_shadows_enabled(), ls_tbl);
        const uint32_t active_local_views = ls_tbl.header[0];

        vkCmdUpdateBuffer(cmd, dev_->get_buffer(fb.ubo).buf,      0, sizeof(ubo),  &ubo);
        vkCmdUpdateBuffer(cmd, dev_->get_buffer(fb.cull_ubo).buf, 0, sizeof(cubo), &cubo);
        cmd_update_buf_chunked(cmd, dev_->get_buffer(fb.local_shadow_table).buf, 0, &ls_tbl, sizeof(ls_tbl));

        if (active_local_views > 0u) {
            const uint32_t ls_init_ctrl[8] = {0u, 0u, renderer_->max_local_shadow_pairs_, 0u, 0u, 1u, 1u, 0u};
            vkCmdUpdateBuffer(cmd, dev_->get_buffer(fb.local_control).buf, 0, sizeof(ls_init_ctrl), ls_init_ctrl);
            if (mesh_cnt > 0u) {
                vkCmdFillBuffer(cmd, dev_->get_buffer(fb.local_mesh_buckets).buf, 0,
                                static_cast<VkDeviceSize>(mesh_cnt) * 8u, 0u);
                if (!dev_->draw_indirect_count_enabled()) {
                    vkCmdFillBuffer(cmd, dev_->get_buffer(fb.local_indirect).buf, 0,
                                    static_cast<VkDeviceSize>(mesh_cnt) * sizeof(VkDrawIndexedIndirectCommand), 0u);
                }
            }
        }

        if (use_t2) {
            T2TierFrameUbo tubo{};
            std::memcpy(tubo.prev_view, ubo.view, sizeof(ubo.view));
            std::memcpy(tubo.prev_proj, ubo.proj, sizeof(ubo.proj));
            std::memcpy(tubo.unjittered_vp, ubo.view_proj, sizeof(ubo.view_proj));
            std::memcpy(tubo.prev_unjittered_vp, ubo.view_proj, sizeof(ubo.view_proj));
            T1Renderer::extract_frustum_planes(ubo.view_proj, tubo.frustum);
            tubo.proj_params[0] = std::max(cam.z_near, 0.05f);
            tubo.proj_params[1] = std::max(cam.z_far, tubo.proj_params[0] + 1.0f);
            tubo.proj_params[2] = ubo.proj[0];
            tubo.proj_params[3] = std::fabs(ubo.proj[5]);
            tubo.hiz_dims[0]    = renderer_->hiz_w_;
            tubo.hiz_dims[1]    = renderer_->hiz_h_;
            tubo.hiz_dims[2]    = renderer_->hiz_mips_;
            tubo.hiz_dims[3]    = 0u;
            // Disable prev-frame Hi-Z & force temporal reset for 0% cross-tile dependency!
            tubo.tier_flags[0]  = 2u;
            tubo.tier_flags[1]  = 0u;
            tubo.tier_flags[2]  = renderer_->cfg_.enable_cone_cull ? 1u : 0u;
            tubo.tier_flags[3]  = 1u;
            tubo.out_dims[0]    = gbuf_w; tubo.out_dims[1] = gbuf_h;
            tubo.out_dims[2]    = renderer_->half_w_; tubo.out_dims[3] = renderer_->half_h_;
            vkCmdUpdateBuffer(cmd, dev_->get_buffer(fb.tier_ubo).buf, 0, sizeof(tubo), &tubo);
        }

        vkCmdFillBuffer(cmd, dev_->get_buffer(fb.cull_control).buf, 0, 64u, 0u);
        vkCmdFillBuffer(cmd, dev_->get_buffer(fb.cull_stats).buf,   0, sizeof(AeGpuCullStats), 0u);
        if (mesh_cnt > 0u) {
            vkCmdFillBuffer(cmd, dev_->get_buffer(fb.mesh_buckets).buf, 0, static_cast<VkDeviceSize>(mesh_cnt) * 16u, 0u);
            if (!dev_->draw_indirect_count_enabled()) {
                vkCmdFillBuffer(cmd, dev_->get_buffer(fb.indirect_main).buf, 0,
                                static_cast<VkDeviceSize>(mesh_cnt) * sizeof(VkDrawIndexedIndirectCommand), 0u);
                vkCmdFillBuffer(cmd, dev_->get_buffer(fb.indirect_shadow).buf, 0,
                                static_cast<VkDeviceSize>(mesh_cnt) * sizeof(VkDrawIndexedIndirectCommand), 0u);
            }
        }
        if (skin_cnt > 0u) {
            vkCmdFillBuffer(cmd, dev_->get_buffer(fb.skin_slot_pose).buf, 0,
                            static_cast<VkDeviceSize>(skin_cnt) * sizeof(uint32_t), T1_INVALID_INDEX);
        }

        T1VulkanDevice::cmd_memory_barrier(cmd,
            VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_TRANSFER_BIT,
            VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_VERTEX_SHADER_BIT | VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT,
            VK_ACCESS_SHADER_WRITE_BIT | VK_ACCESS_TRANSFER_WRITE_BIT,
            VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT | VK_ACCESS_UNIFORM_READ_BIT);

        if (loaded_active_n > 0u && mesh_cnt > 0u) {
            const uint32_t inst_wg = (loaded_active_n + 255u) >> 8u;
            vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, renderer_->pl_cull_, 0, 1, &renderer_->ds_cull_[ring_s], 0, nullptr);
            vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, renderer_->pipe_cull_);
            vkCmdDispatch(cmd, inst_wg, 1u, 1u);
            if (active_local_views > 0u) {
                vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, renderer_->pl_local_shadow_cull_, 0, 1, &renderer_->ds_local_shadow_cull_[ring_s], 0, nullptr);
                vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, renderer_->pipe_local_shadow_cull_);
                vkCmdDispatch(cmd, inst_wg, 1u, 1u);
                vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, renderer_->pl_cull_, 0, 1, &renderer_->ds_cull_[ring_s], 0, nullptr);
            }
            T1VulkanDevice::cmd_memory_barrier(cmd, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                                               VK_ACCESS_SHADER_WRITE_BIT, VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT);
            vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, renderer_->pipe_cull_prefix_);
            vkCmdDispatch(cmd, 1u, 1u, 1u);
            if (active_local_views > 0u) {
                vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, renderer_->pl_local_shadow_cull_, 0, 1, &renderer_->ds_local_shadow_cull_[ring_s], 0, nullptr);
                vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, renderer_->pipe_local_shadow_prefix_);
                vkCmdDispatch(cmd, 1u, 1u, 1u);
                vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, renderer_->pl_cull_, 0, 1, &renderer_->ds_cull_[ring_s], 0, nullptr);
            }
            T1VulkanDevice::cmd_memory_barrier(cmd, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                                               VK_ACCESS_SHADER_WRITE_BIT, VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT);
            vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, renderer_->pipe_cull_scatter_);
            vkCmdDispatch(cmd, inst_wg, 1u, 1u);
            if (active_local_views > 0u) {
                vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, renderer_->pl_local_shadow_cull_, 0, 1, &renderer_->ds_local_shadow_cull_[ring_s], 0, nullptr);
                vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, renderer_->pipe_local_shadow_scatter_);
                vkCmdDispatch(cmd, inst_wg, 1u, 1u);
            }
            T1VulkanDevice::cmd_memory_barrier(cmd, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                                               VK_PIPELINE_STAGE_DRAW_INDIRECT_BIT | VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                                               VK_ACCESS_SHADER_WRITE_BIT,
                                               VK_ACCESS_INDIRECT_COMMAND_READ_BIT | VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT);

            vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, renderer_->pipe_bucket_sort_);
            vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, renderer_->pl_sort_, 0, 1, &renderer_->ds_sort_[ring_s], 0, nullptr);
            const uint32_t sort_main_flag = 0u;
            const uint32_t sort_shad_flag = 1u;
            vkCmdPushConstants(cmd, renderer_->pl_sort_, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(uint32_t), &sort_main_flag);
            vkCmdDispatchIndirect(cmd, dev_->get_buffer(fb.cull_control).buf, 16u);
            if (csm_on) {
                vkCmdPushConstants(cmd, renderer_->pl_sort_, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(uint32_t), &sort_shad_flag);
                vkCmdDispatchIndirect(cmd, dev_->get_buffer(fb.cull_control).buf, 32u);
            }
            if (active_local_views > 0u) {
                vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, renderer_->pl_sort_, 0, 1, &renderer_->ds_local_shadow_sort_[ring_s], 0, nullptr);
                vkCmdPushConstants(cmd, renderer_->pl_sort_, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(uint32_t), &sort_main_flag);
                vkCmdDispatchIndirect(cmd, dev_->get_buffer(fb.local_control).buf, 16u);
            }
            T1VulkanDevice::cmd_memory_barrier(cmd, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                                               VK_PIPELINE_STAGE_DRAW_INDIRECT_BIT | VK_PIPELINE_STAGE_VERTEX_SHADER_BIT | VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                                               VK_ACCESS_SHADER_WRITE_BIT,
                                               VK_ACCESS_INDIRECT_COMMAND_READ_BIT | VK_ACCESS_SHADER_READ_BIT);
        }

        if (skin_cnt > 0u && loaded_bone_count > 0u && loaded_active_n > 0u) {
            T1VulkanDevice::cmd_buffer_barrier(cmd, dev_->get_buffer(renderer_->unified_vbo_).buf,
                VK_PIPELINE_STAGE_VERTEX_INPUT_BIT | VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                VK_ACCESS_VERTEX_ATTRIBUTE_READ_BIT | VK_ACCESS_SHADER_READ_BIT,
                VK_ACCESS_SHADER_WRITE_BIT);
            vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, renderer_->pipe_skin_);
            vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, renderer_->pl_skin_, 0, 1, &renderer_->ds_skin_[ring_s], 0, nullptr);
            const LocalSkinPushConst spc{renderer_->cfg_.max_bones_total, 0u};
            vkCmdPushConstants(cmd, renderer_->pl_skin_, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(spc), &spc);
            vkCmdDispatchIndirect(cmd, dev_->get_buffer(fb.cull_control).buf, 48u);
            T1VulkanDevice::cmd_buffer_barrier(cmd, dev_->get_buffer(renderer_->unified_vbo_).buf,
                VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_PIPELINE_STAGE_VERTEX_INPUT_BIT,
                VK_ACCESS_SHADER_WRITE_BIT, VK_ACCESS_VERTEX_ATTRIBUTE_READ_BIT);
        }

        // Clustered light assignment
        {
            vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, renderer_->pipe_cluster_);
            vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, renderer_->pl_cluster_, 0, 1, &renderer_->ds_cluster_[ring_s], 0, nullptr);
            LocalClusterPushConst cpc{};
            cpc.z_near      = std::max(cam.z_near, 0.05f);
            cpc.z_far       = std::max(cam.z_far, cpc.z_near + 1.0f);
            cpc.light_count = light_count;
            cpc.enabled     = (light_count > 0u) ? 1u : 0u;
            vkCmdPushConstants(cmd, renderer_->pl_cluster_, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(cpc), &cpc);
            vkCmdDispatch(cmd, T1_CLUSTER_X, T1_CLUSTER_Y, T1_CLUSTER_Z);
            T1VulkanDevice::cmd_buffer_barrier(cmd, dev_->get_buffer(fb.cluster_grid).buf,
                VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                VK_ACCESS_SHADER_WRITE_BIT, VK_ACCESS_SHADER_READ_BIT);
        }

        // Local Light Shadow Atlas Pass (always transition on pass 0)
        if (pass_idx == 0u || (active_local_views > 0u && loaded_active_n > 0u && mesh_cnt > 0u)) {
            const uint32_t ls_atlas = std::max(renderer_->cfg_.local_shadow_atlas_res, 512u);
            VkClearValue cv{};
            cv.depthStencil = {1.0f, 0u};
            VkRenderPassBeginInfo rpbi{};
            rpbi.sType             = VK_STRUCTURE_TYPE_RENDER_PASS_BEGIN_INFO;
            rpbi.renderPass        = renderer_->rp_local_shadow_;
            rpbi.framebuffer       = renderer_->fb_local_shadow_;
            rpbi.renderArea.extent = {ls_atlas, ls_atlas};
            rpbi.clearValueCount   = 1u;
            rpbi.pClearValues      = &cv;
            vkCmdBeginRenderPass(cmd, &rpbi, VK_SUBPASS_CONTENTS_INLINE);
            if (active_local_views > 0u && loaded_active_n > 0u && mesh_cnt > 0u) {
                vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, renderer_->pipe_local_shadow_draw_);
                vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, renderer_->pl_local_shadow_draw_, 0, 1, &renderer_->ds_local_shadow_draw_[ring_s], 0, nullptr);
                vkCmdBindVertexBuffers(cmd, 0, 1, &vbo_handle, &zero_off);
                vkCmdBindIndexBuffer(cmd, ibo_handle, 0, VK_INDEX_TYPE_UINT32);
                if (dev_->draw_indirect_count_enabled()) {
                    dev_->pfn_cmd_draw_indexed_indirect_count()(
                        cmd, dev_->get_buffer(fb.local_indirect).buf, 0,
                        dev_->get_buffer(fb.local_control).buf, 0,
                        mesh_cnt, sizeof(VkDrawIndexedIndirectCommand));
                } else {
                    vkCmdDrawIndexedIndirect(cmd, dev_->get_buffer(fb.local_indirect).buf, 0,
                                             mesh_cnt, sizeof(VkDrawIndexedIndirectCommand));
                }
            }
            vkCmdEndRenderPass(cmd);
        }

        // 3-Cascade CSM Shadow Pass
        if (pass_idx == 0u || (csm_on && loaded_active_n > 0u && mesh_cnt > 0u)) {
            for (uint32_t c = 0u; c < T1_MAX_CSM_CASCADES; ++c) {
                VkClearValue cv{};
                cv.depthStencil = {1.0f, 0u};
                VkRenderPassBeginInfo rpbi{};
                rpbi.sType             = VK_STRUCTURE_TYPE_RENDER_PASS_BEGIN_INFO;
                rpbi.renderPass        = renderer_->rp_csm_;
                rpbi.framebuffer       = renderer_->fb_csm_[c];
                rpbi.renderArea.extent = {renderer_->cfg_.csm_resolution, renderer_->cfg_.csm_resolution};
                rpbi.clearValueCount   = 1u;
                rpbi.pClearValues      = &cv;
                vkCmdBeginRenderPass(cmd, &rpbi, VK_SUBPASS_CONTENTS_INLINE);
                if (csm_on && loaded_active_n > 0u && mesh_cnt > 0u) {
                    vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, renderer_->pipe_csm_);
                    vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, renderer_->pl_csm_, 0, 1, &renderer_->ds_raster_[ring_s], 0, nullptr);
                    vkCmdBindVertexBuffers(cmd, 0, 1, &vbo_handle, &zero_off);
                    vkCmdBindIndexBuffer(cmd, ibo_handle, 0, VK_INDEX_TYPE_UINT32);
                    vkCmdPushConstants(cmd, renderer_->pl_csm_, VK_SHADER_STAGE_VERTEX_BIT, 0, sizeof(uint32_t), &c);
                    cmd_draw_buckets(dev_->get_buffer(fb.indirect_shadow).buf, 4u, loaded_active_n);
                }
                vkCmdEndRenderPass(cmd);
            }
        }

        // G-Buffer Raster Pass (always tile-local (0,0,gbuf_w,gbuf_h) for 0-bit Order-Reversal Invariance!)
        if (!use_t2) {
            VkClearValue cvs[5]{};
            cvs[0].color = {{0.0f, 0.0f, 0.0f, 0.0f}};
            cvs[1].color = {{0.0f, 1.0f, 0.0f, 0.5f}};
            cvs[2].color = {{0.0f, 0.0f, 0.0f, 1.0f}};
            cvs[3].color.uint32[0] = 0u;
            cvs[4].depthStencil    = {0.0f, 0u};

            VkRenderPassBeginInfo rpbi{};
            rpbi.sType             = VK_STRUCTURE_TYPE_RENDER_PASS_BEGIN_INFO;
            rpbi.renderPass        = renderer_->rp_gbuf_;
            rpbi.framebuffer       = renderer_->fb_gbuf_;
            rpbi.renderArea.extent = {renderer_->cfg_.width, renderer_->cfg_.height};
            rpbi.clearValueCount   = 5u;
            rpbi.pClearValues      = cvs;
            vkCmdBeginRenderPass(cmd, &rpbi, VK_SUBPASS_CONTENTS_INLINE);

            if (loaded_active_n > 0u && mesh_cnt > 0u) {
                const VkViewport tvp{0.0f, 0.0f, static_cast<float>(gbuf_w), static_cast<float>(gbuf_h), 0.0f, 1.0f};
                const VkRect2D   tsc{{0, 0}, {gbuf_w, gbuf_h}};
                vkCmdSetViewport(cmd, 0, 1, &tvp);
                vkCmdSetScissor(cmd, 0, 1, &tsc);
                vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, renderer_->pipe_raster_);
                vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, renderer_->pl_raster_, 0, 1, &renderer_->ds_raster_[ring_s], 0, nullptr);
                vkCmdBindVertexBuffers(cmd, 0, 1, &vbo_handle, &zero_off);
                vkCmdBindIndexBuffer(cmd, ibo_handle, 0, VK_INDEX_TYPE_UINT32);
                cmd_draw_buckets(dev_->get_buffer(fb.indirect_main).buf, 0u, loaded_active_n);
            }
            vkCmdEndRenderPass(cmd);
        } else {
            if (pass_idx > 0u) {
                vkCmdResetQueryPool(cmd, slot.timestamp_pool, 5u, 3u);
            }
            renderer_->cmd_record_t2_visbuf(cmd, ring_s, loaded_active_n, false, slot, 5u, 6u, 7u);
        }
    };

    const uint32_t base_shade_flags = (cfg.draw_labels ? 1u : 0u) | (gbuf_fits_tile ? 2u : 0u);

    if (resolved_path == SweepResolvedPath::FastPath) {
        // FAST-PATH: 1x G-Buffer -> 1x Batched t1_shade_sweep.comp across entire 2048x2048 atlas!
        record_gbuffer_pass(0u, base_rec, base_scene, base_rec.camera(), base_rec.projection(),
                            base_sun_dir, base_rec.csm_enabled(), base_rec.sscs_enabled(), base_rec.time_sec());

        const SweepShadePushConst spc{
            atlas_w_, atlas_h_, tile_w, tile_h, cols, n, 0xFFFFFFFFu, base_shade_flags
        };
        vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pipe_shade_);
        vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pl_shade_, 0, 1, &ds_shade_[ring_s], 0, nullptr);
        vkCmdPushConstants(cmd, pl_shade_, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(spc), &spc);
        vkCmdDispatch(cmd, (atlas_w_ + 7u) / 8u, (atlas_h_ + 7u) / 8u, 1u);
    } else {
        // FULL-PATH: Single VkCommandBuffer loop k = 0..N-1 -> single tile shading into atlas!
        for (uint32_t k = 0u; k < n; ++k) {
            const auto& cs = candidates[k];
            const T1FrameRecorder& cur_rec = cs.scene_override ? *cs.scene_override : base_rec;
            const PackedScene&     cur_sc  = cs.scene_override ? override_scenes[k] : base_scene;
            const AeFrameCameraV3  cam     = cs.has_camera_override ? cs.camera_override : cur_rec.camera();
            const T1CameraProjection proj  = cs.has_projection_override ? cs.projection_override : cur_rec.projection();
            float sdir[3] = {base_sun_dir[0], base_sun_dir[1], base_sun_dir[2]};
            if (cs.has_sun_dir) {
                Vec3 d = norm3({cs.sun_dir[0], cs.sun_dir[1], cs.sun_dir[2]});
                sdir[0] = d.x; sdir[1] = d.y; sdir[2] = d.z;
            }
            const bool csm_on  = cs.has_csm_enabled  ? cs.csm_enabled  : cur_rec.csm_enabled();
            const bool sscs_on = cs.has_sscs_enabled ? cs.sscs_enabled : cur_rec.sscs_enabled();
            const float c_time = cs.has_anim_phase
                ? cs.anim_phase
                : (cs.has_tick ? (static_cast<float>(cs.tick) / 60.0f) : cur_rec.time_sec());

            record_gbuffer_pass(k, cur_rec, cur_sc, cam, proj, sdir, csm_on, sscs_on, c_time);

            const SweepShadePushConst spc{
                atlas_w_, atlas_h_, tile_w, tile_h, cols, n, k, base_shade_flags
            };
            vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pipe_shade_);
            vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pl_shade_, 0, 1, &ds_shade_[ring_s], 0, nullptr);
            vkCmdPushConstants(cmd, pl_shade_, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(spc), &spc);
            vkCmdDispatch(cmd, (tile_w + 7u) / 8u, (tile_h + 7u) / 8u, 1u);
        }
    }

    // Single GPU Physical Metrics Reduction Pass over all N pure tiles (1 workgroup per tile)
    T1VulkanDevice::cmd_memory_barrier(cmd,
        VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
        VK_ACCESS_SHADER_WRITE_BIT, VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT);
    {
        const SweepReducePushConst rpc{tile_w, tile_h, cols, n, 0u, 0u};
        vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pipe_reduce_);
        vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pl_reduce_, 0, 1, &ds_reduce_, 0, nullptr);
        vkCmdPushConstants(cmd, pl_reduce_, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(rpc), &rpc);
        vkCmdDispatch(cmd, n, 1u, 1u);
    }

    // Single Readback of Pure Atlas + Labeled Atlas + Metrics SSBO
    T1VulkanDevice::cmd_memory_barrier(cmd,
        VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_PIPELINE_STAGE_HOST_BIT | VK_PIPELINE_STAGE_TRANSFER_BIT,
        VK_ACCESS_SHADER_WRITE_BIT, VK_ACCESS_HOST_READ_BIT | VK_ACCESS_TRANSFER_READ_BIT);

    T1VulkanDevice::cmd_transition_image(cmd, dev_->get_texture(rt_sweep_pure_).img,
        VK_IMAGE_LAYOUT_GENERAL, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
        VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT,
        VK_ACCESS_SHADER_WRITE_BIT | VK_ACCESS_SHADER_READ_BIT, VK_ACCESS_TRANSFER_READ_BIT);
    T1VulkanDevice::cmd_transition_image(cmd, dev_->get_texture(rt_sweep_labeled_).img,
        VK_IMAGE_LAYOUT_GENERAL, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
        VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT,
        VK_ACCESS_SHADER_WRITE_BIT, VK_ACCESS_TRANSFER_READ_BIT);

    VkBufferImageCopy reg{};
    reg.imageSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0u, 0u, 1u};
    reg.imageExtent      = {atlas_w_, atlas_h_, 1u};
    vkCmdCopyImageToBuffer(cmd, dev_->get_texture(rt_sweep_pure_).img, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
                           dev_->get_buffer(rb_pure_).buf, 1u, &reg);
    vkCmdCopyImageToBuffer(cmd, dev_->get_texture(rt_sweep_labeled_).img, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
                           dev_->get_buffer(rb_labeled_).buf, 1u, &reg);

    // Single vkQueueSubmit + Single Fence Wait!
    dev_->submit_frame_slot(slot, false, false);
    dev_->wait_frame_slot(slot);
    out_result.gpu_submit_wait_ms = std::chrono::duration<double, std::milli>(Clock::now() - t_gpu0).count();

    const auto* gpu_metrics = static_cast<const T1SweepTileMetricsGpu*>(dev_->get_buffer(buf_metrics_).mapped);
    const auto* pure_ptr    = static_cast<const uint8_t*>(dev_->get_buffer(rb_pure_).mapped);
    const auto* lab_ptr     = static_cast<const uint8_t*>(dev_->get_buffer(rb_labeled_).mapped);

    const auto t_hash0 = Clock::now();
    finalize_metrics_and_hashes(gpu_metrics, pure_ptr, lab_ptr, candidates, cols, rows, tile_w, tile_h, out_result);
    out_result.hash_ms = std::chrono::duration<double, std::milli>(Clock::now() - t_hash0).count();

    if (!cfg.out_png_path.empty()) {
        const auto t_png0 = Clock::now();
        if (!write_fast_deterministic_png(cfg.out_png_path, atlas_w_, atlas_h_, lab_ptr, out_result.sheet_png_sha256)) {
            out_result.ok = false;
            out_result.error_code = "SWEEP_PNG_WRITE_FAILED";
            out_result.error_message = "Failed to write contact sheet PNG: " + cfg.out_png_path;
            out_result.total_wall_ms = std::chrono::duration<double, std::milli>(Clock::now() - t_wall0).count();
            return false;
        }
        out_result.sheet_png_path = cfg.out_png_path;
        out_result.png_encode_ms = std::chrono::duration<double, std::milli>(Clock::now() - t_png0).count();
    }

    if (keep_rgba8_copy) {
        const size_t atlas_bytes = static_cast<size_t>(atlas_w_) * atlas_h_ * 4u;
        out_result.atlas_labeled_rgba8.assign(lab_ptr, lab_ptr + atlas_bytes);
    }

    out_result.ok = true;
    out_result.total_wall_ms = std::chrono::duration<double, std::milli>(Clock::now() - t_wall0).count();
    return true;
}

} // namespace ae::gfx
