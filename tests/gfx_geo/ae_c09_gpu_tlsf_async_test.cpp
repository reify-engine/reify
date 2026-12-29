// tests/gfx_geo/ae_c09_gpu_tlsf_async_test.cpp
// Wave 2 — C09 Unforgeable Real-GPU Verification Suite:
//   1. 64 MiB Slab + O(1) TLSF GPU Suballocator:
//      5,000 buffers + 2,000 textures x 10 cycles (70,000 alloc/upload/free) -> vkAllocateMemory <= 32!
//      Plus > 64 MiB dedicated allocation & immediate vkFreeMemory verification.
//   2. 32-bit Generational Handle Slot Pool (20-bit index + 12-bit generation):
//      Zero slot growth after cycle 1 + 100% safe rejection of stale handles (no UAF/crash/corruption).
//   3. Async Staging Transfer Ring:
//      0 runtime synchronous fence stalls across all 70,000 streaming uploads + GPU data readback parity.
//   4. Vulkan Bindless Descriptor Expansion (64 -> 16,384, PARTIALLY_BOUND + UPDATE_AFTER_BIND):
//      512 unique textures simultaneously rendered in one pass (exceeding legacy 64 cap by 8x),
//      3x repeat SHA-256 0-bit identical, pixel proof for slots > 64, SubmissionLedger OOB rejection,
//      and runtime mid-frame streaming with 0 sync stalls.
//   5. Vulkan Validation Layer: 0 errors / 0 warnings across the entire suite.

#include "ae/abi_v3.h"
#include "ae/gfx/t1_renderer.hpp"
#include "ae/gfx/t1_rhi.hpp"

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <unordered_set>
#include <vector>

using namespace ae::gfx;

namespace {

int g_failures = 0;

void require(bool cond, const char* msg) {
    if (!cond) {
        std::fprintf(stderr, "[C09][FAIL] %s\n", msg);
        ++g_failures;
    }
}

void write_trs_mat4(float m[16], float tx, float ty, float tz, float sx, float sy, float sz) {
    std::memset(m, 0, sizeof(float) * 16);
    m[0]  = sx;
    m[5]  = sy;
    m[10] = sz;
    m[12] = tx;
    m[13] = ty;
    m[14] = tz;
    m[15] = 1.0f;
}

ReifyVertex make_vert(float px, float py, float pz, float u, float v) {
    ReifyVertex rv{};
    rv.pos[0] = px; rv.pos[1] = py; rv.pos[2] = pz; rv.u = u;
    rv.norm[0] = 0.0f; rv.norm[1] = 0.0f; rv.norm[2] = 1.0f; rv.v = v;
    rv.tangent[0] = 1.0f; rv.tangent[1] = 0.0f; rv.tangent[2] = 0.0f; rv.tangent[3] = 1.0f;
    rv.material_index = 0u;
    rv.rough_scale = 1.0f;
    rv.metal_scale = 1.0f;
    rv.ao = 1.0f;
    return rv;
}

// Deterministic distinct RGB color per texture index (0..16383)
void color_for_tex_index(uint32_t idx, uint8_t& r, uint8_t& g, uint8_t& b) {
    const uint32_t h = (idx + 1u) * 2654435761u;
    r = static_cast<uint8_t>(48u + ((h >> 0u)  & 0xBFu));
    g = static_cast<uint8_t>(48u + ((h >> 8u)  & 0xBFu));
    b = static_cast<uint8_t>(48u + ((h >> 16u) & 0xBFu));
}

void make_unique_texture_rgba8(uint32_t idx, uint32_t w, uint32_t h, std::vector<uint8_t>& out) {
    out.resize(static_cast<size_t>(w) * h * 4u);
    uint8_t r = 0, g = 0, b = 0;
    color_for_tex_index(idx, r, g, b);
    for (uint32_t y = 0; y < h; ++y) {
        for (uint32_t x = 0; x < w; ++x) {
            const bool chk = (((x >> 2u) ^ (y >> 2u)) & 1u) != 0u;
            const size_t o = (static_cast<size_t>(y) * w + x) * 4u;
            out[o + 0u] = chk ? r : static_cast<uint8_t>(std::min<uint32_t>(255u, r + 24u));
            out[o + 1u] = chk ? g : static_cast<uint8_t>(std::min<uint32_t>(255u, g + 24u));
            out[o + 2u] = chk ? b : static_cast<uint8_t>(std::min<uint32_t>(255u, b + 24u));
            out[o + 3u] = 255u;
        }
    }
}

} // namespace

int main() {
    using Clock = std::chrono::steady_clock;
    const auto t_suite0 = Clock::now();

    std::printf("=================================================================\n");
    std::printf("[C09] GPU 64 MiB Slab+TLSF, Generational Pool, Async Ring, Bindless 16384 Test\n");
    std::printf("=================================================================\n");

    T1DeviceConfig dcfg{};
    dcfg.enable_validation = true;
    dcfg.frames_in_flight  = 2u;
    dcfg.app_name          = "ae_c09_gpu_tlsf_async_test";

    T1VulkanDevice dev;
    std::string err;
    if (!dev.init(dcfg, err)) {
        std::fprintf(stderr, "[C09][FAIL] T1VulkanDevice::init failed: %s\n", err.c_str());
        return 1;
    }

    std::printf("[C09] Device: %s (%s) | Validation=%s | BindlessMax=%u (UAB=%s)\n",
                dev.device_name(),
                dev.device_type_name(),
                dev.validation_enabled() ? "ON" : "OFF",
                dev.max_bindless_textures(),
                dev.bindless_update_after_bind_enabled() ? "YES" : "NO");

    require(dev.validation_enabled(), "VK_LAYER_KHRONOS_validation must be active");
    require(dev.max_bindless_textures() == T1_MAX_BINDLESS_TEXTURES,
            "max_bindless_textures() must reach 16,384 on capable hardware");
    require(dev.bindless_update_after_bind_enabled(),
            "Bindless PARTIALLY_BOUND + UPDATE_AFTER_BIND must be enabled");

    // =========================================================================
    // PHASE 1: 70,000-Resource Stress (5,000 Buffers + 2,000 Textures x 10 Cycles)
    //          + Generational Stale Handle Rejection + Async Upload 0 Sync Stalls
    // =========================================================================
    {
        const auto t0 = Clock::now();
        dev.reset_sync_stall_counter();

        constexpr uint32_t kCycles         = 10u;
        constexpr uint32_t kBufsPerCycle   = 5000u;
        constexpr uint32_t kTexsPerCycle   = 2000u;
        constexpr uint32_t kStaleProbeCnt  = 64u;

        // Reusable source payloads for fast deterministic async upload
        std::vector<uint8_t> buf_payload(8192u);
        for (size_t i = 0; i < buf_payload.size(); ++i) {
            buf_payload[i] = static_cast<uint8_t>((i * 131u + 17u) & 0xFFu);
        }
        std::vector<uint8_t> tex_payload_16(16u * 16u * 4u, 0x7Fu);
        std::vector<uint8_t> tex_payload_32(32u * 32u * 4u, 0xA5u);

        uint32_t cycle1_buf_cap = 0u;
        uint32_t cycle1_tex_cap = 0u;
        uint32_t cycle10_buf_cap = 0u;
        uint32_t cycle10_tex_cap = 0u;
        uint64_t stale_checks_passed = 0u;

        std::vector<BufferHandle>  bufs;
        std::vector<TextureHandle> texs;
        bufs.reserve(kBufsPerCycle);
        texs.reserve(kTexsPerCycle);

        const uint64_t buf_sizes[5] = {512u, 1024u, 2048u, 4096u, 8192u};

        for (uint32_t c = 0u; c < kCycles; ++c) {
            bufs.clear();
            texs.clear();

            for (uint32_t i = 0u; i < kBufsPerCycle; ++i) {
                const uint64_t sz = buf_sizes[(i + c) % 5u];
                BufferHandle bh = dev.create_buffer({
                    "c09_stress_buf", sz,
                    BufferUsage::Storage | BufferUsage::TransferDst,
                    MemoryHint::DeviceLocal
                }, 0);
                require(static_cast<bool>(bh) && dev.is_valid_buffer(bh), "create_buffer must return valid generational handle");
                buf_payload[0] = static_cast<uint8_t>((c * 31u + i) & 0xFFu);
                const bool uok = dev.upload_buffer_async(bh, buf_payload.data(), sz, 0u);
                require(uok, "upload_buffer_async must succeed");
                bufs.push_back(bh);
            }

            for (uint32_t i = 0u; i < kTexsPerCycle; ++i) {
                const bool big = ((i + c) & 3u) == 0u;
                const uint32_t dim = big ? 32u : 16u;
                TextureHandle th = dev.create_texture({
                    "c09_stress_tex", Format::RGBA8Unorm, dim, dim, 1u, 1u,
                    TextureUsage::Sampled | TextureUsage::TransferDst,
                    MemoryHint::DeviceLocal
                }, 1u, 4u);
                require(static_cast<bool>(th) && dev.is_valid_texture(th), "create_texture must return valid generational handle");
                const auto& tp = big ? tex_payload_32 : tex_payload_16;
                const bool uok = dev.upload_texture_rgba8_async(th, tp.data(), dim, dim);
                require(uok, "upload_texture_rgba8_async must succeed");
                texs.push_back(th);
            }

            // Flush cycle uploads asynchronously (NON-BLOCKING!)
            dev.flush_async_uploads();

            const T1RhiMemoryStats mid = dev.memory_stats();
            if (c == 0u) {
                cycle1_buf_cap = mid.buffer_slot_capacity;
                cycle1_tex_cap = mid.texture_slot_capacity;
            } else if (c == kCycles - 1u) {
                cycle10_buf_cap = mid.buffer_slot_capacity;
                cycle10_tex_cap = mid.texture_slot_capacity;
            }

            // Sample handles to test stale-handle rejection after destruction
            std::vector<BufferHandle>  stale_bufs(bufs.begin(), bufs.begin() + kStaleProbeCnt);
            std::vector<TextureHandle> stale_texs(texs.begin(), texs.begin() + kStaleProbeCnt);

            for (auto bh : bufs) dev.destroy_buffer(bh);
            for (auto th : texs) dev.destroy_texture(th);

            // Immediately allocate fresh replacement resources that reuse the freed slot indices!
            std::vector<BufferHandle>  new_bufs;
            std::vector<TextureHandle> new_texs;
            new_bufs.reserve(kStaleProbeCnt);
            new_texs.reserve(kStaleProbeCnt);
            for (uint32_t k = 0u; k < kStaleProbeCnt; ++k) {
                new_bufs.push_back(dev.create_buffer({"c09_reuse_b", 512u, BufferUsage::Storage | BufferUsage::TransferDst, MemoryHint::DeviceLocal}, 0));
                new_texs.push_back(dev.create_texture({"c09_reuse_t", Format::RGBA8Unorm, 16u, 16u, 1u, 1u, TextureUsage::Sampled | TextureUsage::TransferDst, MemoryHint::DeviceLocal}, 1u, 4u));
            }

            // Verify 100% safe rejection of all stale handles WITHOUT corrupting the recycled slots!
            for (uint32_t k = 0u; k < kStaleProbeCnt; ++k) {
                const BufferHandle sb = stale_bufs[k];
                const TextureHandle st = stale_texs[k];
                require(!dev.is_valid_buffer(sb), "stale buffer handle must report invalid");
                require(dev.try_get_buffer(sb) == nullptr, "try_get_buffer(stale) must return nullptr");
                require(!dev.upload_buffer_async(sb, buf_payload.data(), 64u, 0u), "upload_buffer_async(stale) must return false");
                dev.destroy_buffer(sb); // Must be safely ignored!

                require(!dev.is_valid_texture(st), "stale texture handle must report invalid");
                require(dev.try_get_texture(st) == nullptr, "try_get_texture(stale) must return nullptr");
                require(!dev.upload_texture_rgba8_async(st, tex_payload_16.data(), 16u, 16u), "upload_texture_rgba8_async(stale) must return false");
                dev.destroy_texture(st); // Must be safely ignored!
                stale_checks_passed += 2u;
            }

            // Confirm every newly recycled handle is STILL alive & valid after stale destroys!
            for (uint32_t k = 0u; k < kStaleProbeCnt; ++k) {
                require(dev.is_valid_buffer(new_bufs[k]), "recycled buffer slot must survive stale destroy");
                require(dev.is_valid_texture(new_texs[k]), "recycled texture slot must survive stale destroy");
                dev.destroy_buffer(new_bufs[k]);
                dev.destroy_texture(new_texs[k]);
            }
        }

        // Verify zero runtime sync stalls across all 70,000+ streaming uploads BEFORE explicit drain
        const T1RhiMemoryStats pre_wait = dev.memory_stats();
        require(pre_wait.sync_fence_stall_count == 0u,
                "sync_fence_stall_count must be 0 across 70,000 async uploads!");

        // Drain GPU timeline and verify full TLSF coalescing & slot convergence
        dev.wait_async_uploads();

        // Also verify > 64 MiB dedicated allocation & immediate vkFreeMemory reclamation
        const T1RhiMemoryStats before_ded = dev.memory_stats();
        BufferHandle huge_buf = dev.create_buffer({
            "c09_huge_72mib", 72ull * 1024ull * 1024ull,
            BufferUsage::Storage | BufferUsage::TransferDst,
            MemoryHint::DeviceLocal
        }, 0);
        require(dev.is_valid_buffer(huge_buf), "72 MiB dedicated buffer creation must succeed");
        const T1RhiMemoryStats during_ded = dev.memory_stats();
        require(during_ded.suballoc.active_dedicated_count == 1u, "72 MiB buffer must use dedicated VkDeviceMemory");
        require(during_ded.suballoc.vk_allocate_memory_count == before_ded.suballoc.vk_allocate_memory_count + 1u,
                "72 MiB buffer must invoke exactly 1 dedicated vkAllocateMemory");
        dev.destroy_buffer(huge_buf);
        dev.wait_async_uploads();
        const T1RhiMemoryStats after_ded = dev.memory_stats();
        require(after_ded.suballoc.active_dedicated_count == 0u, "72 MiB dedicated allocation must be released immediately on destroy");
        require(after_ded.suballoc.vk_free_memory_count == before_ded.suballoc.vk_free_memory_count + 1u,
                "72 MiB dedicated allocation must invoke vkFreeMemory immediately");

        // GPU data integrity spot-check: async upload -> GPU copy to Readback -> byte-exact compare
        {
            constexpr uint64_t kCheckBytes = 4096u;
            std::vector<uint8_t> expected(kCheckBytes);
            for (size_t i = 0; i < kCheckBytes; ++i) {
                expected[i] = static_cast<uint8_t>(((i * 73u) ^ 0x5Au) & 0xFFu);
            }
            BufferHandle dev_b = dev.create_buffer({
                "c09_verify_dev", kCheckBytes,
                BufferUsage::Storage | BufferUsage::TransferDst | BufferUsage::TransferSrc,
                MemoryHint::DeviceLocal
            }, 0);
            BufferHandle rb_b = dev.create_buffer({
                "c09_verify_rb", kCheckBytes,
                BufferUsage::TransferDst,
                MemoryHint::Readback
            }, 3);
            require(dev.upload_buffer_async(dev_b, expected.data(), kCheckBytes, 0u), "async verify upload failed");
            // begin_setup_cmd auto-flushes pending async uploads on the unified queue before copying back!
            VkCommandBuffer cmd = dev.begin_setup_cmd();
            VkBufferCopy cpy{0u, 0u, kCheckBytes};
            vkCmdCopyBuffer(cmd, dev.get_buffer(dev_b).buf, dev.get_buffer(rb_b).buf, 1u, &cpy);
            dev.end_setup_cmd(cmd);
            const auto* got = static_cast<const uint8_t*>(dev.get_buffer(rb_b).mapped);
            require(got != nullptr && std::memcmp(got, expected.data(), kCheckBytes) == 0,
                    "Async uploaded GPU buffer data must match CPU bytes 100%");
            dev.destroy_buffer(dev_b);
            dev.destroy_buffer(rb_b);
            dev.wait_async_uploads();
        }

        const double stress_ms = std::chrono::duration<double, std::milli>(Clock::now() - t0).count();
        std::printf("[C09][PHASE1] 10 cycles x (5000 bufs + 2000 texs) = 70,000+ alloc/free in %.1f ms\n", stress_ms);
        std::printf("[C09][PHASE1] vkAllocateMemory=%llu (limit <= 32) | active_slabs=%u (%.1f MiB) | coalesces=%llu | frag=%.4f\n",
                    static_cast<unsigned long long>(after_ded.suballoc.vk_allocate_memory_count),
                    after_ded.suballoc.active_slab_count,
                    static_cast<double>(after_ded.suballoc.total_slab_bytes) / (1024.0 * 1024.0),
                    static_cast<unsigned long long>(after_ded.suballoc.coalesce_count),
                    after_ded.suballoc.fragmentation_ratio);
        std::printf("[C09][PHASE1] SlotPool: buf_cap c1=%u -> c10=%u (active=%u) | tex_cap c1=%u -> c10=%u (active=%u) | stale_rejects=%llu\n",
                    cycle1_buf_cap, cycle10_buf_cap, after_ded.buffer_slot_active,
                    cycle1_tex_cap, cycle10_tex_cap, after_ded.texture_slot_active,
                    static_cast<unsigned long long>(after_ded.stale_handle_rejects));
        std::printf("[C09][PHASE1] AsyncRing: enqueued=%llu (%.1f MiB) | batches=%llu | overflows=%llu | sync_stalls=%llu\n",
                    static_cast<unsigned long long>(pre_wait.async_uploads_enqueued),
                    static_cast<double>(pre_wait.async_upload_bytes) / (1024.0 * 1024.0),
                    static_cast<unsigned long long>(pre_wait.async_batches_submitted),
                    static_cast<unsigned long long>(pre_wait.async_overflow_chunks),
                    static_cast<unsigned long long>(pre_wait.sync_fence_stall_count));

        require(after_ded.suballoc.vk_allocate_memory_count <= 32u,
                "Total vkAllocateMemory across 70,000+ allocs must be <= 32!");
        require(after_ded.suballoc.total_suballoc_requests >= 70000u,
                "Must execute >= 70,000 suballocations");
        require(cycle1_buf_cap == kBufsPerCycle && cycle10_buf_cap == kBufsPerCycle,
                "Buffer slot pool capacity must converge at 5,000 with 0 growth across 10 cycles");
        require(cycle1_tex_cap == kTexsPerCycle && cycle10_tex_cap == kTexsPerCycle,
                "Texture slot pool capacity must converge at 2,000 with 0 growth across 10 cycles");
        require(after_ded.buffer_slot_active == 0u && after_ded.texture_slot_active == 0u,
                "All stress buffers/textures must be cleanly destroyed");
        require(after_ded.deferred_destroys_pending == 0u,
                "All deferred destroys must be reclaimed after wait_async_uploads");
        require(after_ded.stale_handle_rejects >= stale_checks_passed,
                "All stale handle accesses must be recorded and rejected");
        require(after_ded.suballoc.coalesce_count >= 50000u,
                "TLSF allocator must perform O(1) physical neighbor coalescing");
        require(after_ded.suballoc.fragmentation_ratio < 0.05,
                "Coalesced slabs must have near-zero fragmentation (< 0.05) after drain");
    }

    // =========================================================================
    // PHASE 2: Bindless 512 Unique Textures (> 64 cap) + 3x Deterministic SHA-256
    //          + SubmissionLedger Range Validation + Runtime Async Streaming (0 stalls)
    // =========================================================================
    {
        T1RendererConfig rcfg{};
        rcfg.width         = 640u;
        rcfg.height        = 480u;
        rcfg.csm_resolution = 512u;
        rcfg.max_tier      = QualityTier::T1;
        rcfg.active_tier   = QualityTier::T1;
        rcfg.max_instances = 1024u;
        rcfg.max_materials = 1024u;
        rcfg.max_vertices  = 16384u;
        rcfg.max_indices   = 32768u;
        rcfg.strict_submission = true;

        T1Renderer renderer;
        if (!renderer.init(dev, rcfg, err)) {
            std::fprintf(stderr, "[C09][FAIL] T1Renderer::init failed: %s\n", err.c_str());
            return 1;
        }
        require(renderer.max_bindless_textures() == T1_MAX_BINDLESS_TEXTURES,
                "T1Renderer::max_bindless_textures() must be 16,384");

        // Zero sync stall counter for the entire runtime streaming + rendering benchmark!
        dev.reset_sync_stall_counter();

        // Register a unit quad facing +Z
        const ReifyVertex quad_v[4] = {
            make_vert(-0.46f, -0.46f, 0.0f, 0.0f, 0.0f),
            make_vert( 0.46f, -0.46f, 0.0f, 1.0f, 0.0f),
            make_vert( 0.46f,  0.46f, 0.0f, 1.0f, 1.0f),
            make_vert(-0.46f,  0.46f, 0.0f, 0.0f, 1.0f),
        };
        const uint32_t quad_i[6] = {0u, 1u, 2u, 0u, 2u, 3u};
        const uint32_t quad_mesh = renderer.register_static_mesh(quad_v, 4u, quad_i, 6u);
        require(quad_mesh != T1_INVALID_INDEX, "register_static_mesh(quad) must succeed");

        // Upload 512 unique bindless textures (8x past legacy 64 limit!) and 512 materials
        constexpr uint32_t kCols = 32u;
        constexpr uint32_t kRows = 16u;
        constexpr uint32_t kBindlessCount = kCols * kRows; // 512

        std::vector<uint32_t> tex_slots(kBindlessCount, T1_INVALID_INDEX);
        std::vector<uint32_t> mat_ids(kBindlessCount, T1_INVALID_INDEX);
        std::vector<uint8_t>  rgba;

        for (uint32_t i = 0u; i < kBindlessCount; ++i) {
            make_unique_texture_rgba8(i, 32u, 32u, rgba);
            tex_slots[i] = renderer.upload_material_texture_rgba8(rgba.data(), 32u, 32u, "c09_bindless_tex");
            require(tex_slots[i] == i, "Bindless texture slot must succeed up to 512 (> 64)");

            T1PbrMaterial mat{};
            mat.base_color_factor[0] = 1.0f;
            mat.base_color_factor[1] = 1.0f;
            mat.base_color_factor[2] = 1.0f;
            mat.base_color_factor[3] = 1.0f;
            mat.pbr_factors[0]       = 0.0f; // dielectric
            mat.pbr_factors[1]       = 0.9f; // diffuse
            mat.tex_indices[0]       = tex_slots[i];
            mat.flags                = T1_MAT_FLAG_DOUBLE_SIDED;
            mat_ids[i] = renderer.register_material(mat);
            require(mat_ids[i] != T1_INVALID_INDEX, "register_material for bindless slot must succeed");
        }
        require(renderer.material_texture_count() == kBindlessCount,
                "Renderer must hold all 512 uploaded bindless material textures");

        // Build frame with 512 simultaneous quads arranged in a 32x16 wall facing the camera
        auto build_bindless_frame = [&](T1FrameRecorder& rec, uint32_t count, uint32_t mat_offset = 0u) {
            rec.reset(rcfg.width, rcfg.height);
            rec.set_csm_enabled(false);
            rec.set_sscs_enabled(false);

            T1SceneAtmosphere atm{};
            atm.fog_density      = 0.0f;
            atm.cloud_strength   = 0.0f;
            atm.sun_disc_strength = 0.0f;
            atm.ambient_ground[0] = 0.35f; atm.ambient_ground[1] = 0.35f; atm.ambient_ground[2] = 0.35f;
            atm.ambient_sky[0]    = 0.45f; atm.ambient_sky[1]    = 0.45f; atm.ambient_sky[2]    = 0.45f;
            atm.exposure          = 1.0f;
            rec.set_atmosphere(atm);

            AeFrameRecorderV3 tbl = rec.make_v3_table();

            AeFrameCameraV3 cam{};
            cam.position[0] = 0.0f; cam.position[1] = 0.0f; cam.position[2] = 24.0f;
            cam.target[0]   = 0.0f; cam.target[1]   = 0.0f; cam.target[2]   = 0.0f;
            cam.up[0]       = 0.0f; cam.up[1]       = 1.0f; cam.up[2]       = 0.0f;
            cam.fov_y_deg   = 55.0f;
            cam.z_near      = 0.5f;
            cam.z_far       = 100.0f;
            cam.width       = rcfg.width;
            cam.height      = rcfg.height;
            cam.aspect      = static_cast<float>(rcfg.width) / static_cast<float>(rcfg.height);
            cam.exposure    = 1.0f;
            tbl.set_camera(&rec, &cam);

            AeFrameLightV3 sun{};
            sun.light_type   = 0u;
            sun.direction[0] = 0.0f; sun.direction[1] = 0.0f; sun.direction[2] = -1.0f;
            sun.color[0]     = 1.0f; sun.color[1]     = 1.0f; sun.color[2]     = 1.0f;
            sun.intensity    = 2.6f;
            tbl.push_light(&rec, &sun);

            for (uint32_t i = 0u; i < count; ++i) {
                const uint32_t cx = i % kCols;
                const uint32_t cy = i / kCols;
                const float wx = (static_cast<float>(cx) - (static_cast<float>(kCols) - 1.0f) * 0.5f) * 0.92f;
                const float wy = (static_cast<float>(cy) - (static_cast<float>(kRows) - 1.0f) * 0.5f) * 0.92f;

                AeFrameInstance3DV3 inst{};
                inst.instance_id      = 100u + i;
                inst.mesh_id          = quad_mesh;
                inst.material_id      = mat_ids[mat_offset + i];
                inst.flags            = T1_INST_FLAG_RECEIVE_SHADOW;
                inst.skin_pose_offset = T1_INVALID_INDEX;
                write_trs_mat4(inst.transform, wx, wy, 0.0f, 0.92f, 0.92f, 1.0f);
                write_trs_mat4(inst.prev_transform, wx, wy, 0.0f, 0.92f, 0.92f, 1.0f);
                tbl.push_instance_3d(&rec, &inst);
            }
        };

        T1FrameRecorder rec;
        build_bindless_frame(rec, kBindlessCount);

        std::array<std::string, 3> rgb_sha;
        std::array<std::string, 3> oid_sha;
        std::array<std::string, 3> dep_sha;
        T1ReadbackData rb{};

        for (int run = 0; run < 3; ++run) {
            T1FrameStats st{};
            const bool ok = renderer.render_frame(rec, true, false, st, (run == 0) ? &rb : nullptr);
            require(ok, "render_frame with 512 simultaneous bindless textures must succeed");
            require(!st.ledger.has_drops(), "512-texture frame must have 0 SubmissionLedger drops");
            require(st.nan_inf_count == 0u, "512-texture frame must have 0 NaN/Inf pixels");
            require(!st.frame_sha256.empty(), "frame_sha256 must be populated");
            rgb_sha[run] = st.frame_sha256;
            oid_sha[run] = st.object_id_sha256;
            dep_sha[run] = st.depth_sha256;
        }

        require(rgb_sha[0] == rgb_sha[1] && rgb_sha[1] == rgb_sha[2],
                "512-texture bindless render must be 0-bit SHA-256 identical across 3 runs (RGBA8)");
        require(oid_sha[0] == oid_sha[1] && oid_sha[1] == oid_sha[2],
                "512-texture bindless render must be 0-bit SHA-256 identical across 3 runs (ObjectID)");
        require(dep_sha[0] == dep_sha[1] && dep_sha[1] == dep_sha[2],
                "512-texture bindless render must be 0-bit SHA-256 identical across 3 runs (Depth)");

        // Unforgeable pixel proof: verify slots > 64 (specifically 64..511) actually rendered distinct colors!
        std::unordered_set<uint32_t> visible_ids;
        std::unordered_set<uint32_t> high_slot_colors;
        uint32_t high_slot_visible_ids = 0u;
        const size_t px_n = static_cast<size_t>(rb.width) * rb.height;
        for (size_t p = 0u; p < px_n; ++p) {
            const uint32_t oid = rb.object_id[p];
            if (oid >= 100u && oid < 100u + kBindlessCount) {
                const bool inserted = visible_ids.insert(oid).second;
                const uint32_t slot = oid - 100u;
                if (slot >= 64u) {
                    if (inserted) ++high_slot_visible_ids;
                    const uint32_t rgb24 = (static_cast<uint32_t>(rb.rgba8[p * 4u + 0u]) << 16u) |
                                           (static_cast<uint32_t>(rb.rgba8[p * 4u + 1u]) << 8u)  |
                                           (static_cast<uint32_t>(rb.rgba8[p * 4u + 2u]));
                    high_slot_colors.insert(rgb24);
                }
            }
        }
        std::printf("[C09][PHASE2] 512 Bindless Render: visible_tiles=%zu/512 | slots>=64_visible=%u/448 | distinct_rgb_in_slots>=64=%zu\n",
                    visible_ids.size(), high_slot_visible_ids, high_slot_colors.size());
        std::printf("[C09][PHASE2] 3x Repeat SHA-256 (0-bit match): %s\n", rgb_sha[0].c_str());

        require(visible_ids.size() >= 500u, "Nearly all 512 bindless tiles must be visible in ObjectID buffer");
        require(high_slot_visible_ids >= 430u, "Bindless texture slots 64..511 must be visibly rendered");
        require(high_slot_colors.size() >= 256u, "Bindless texture slots 64..511 must sample distinct unique texture colors");

        // Runtime mid-frame streaming test: upload 16 additional bindless textures (slots 512..527) and render!
        for (uint32_t i = kBindlessCount; i < kBindlessCount + 16u; ++i) {
            make_unique_texture_rgba8(i, 32u, 32u, rgba);
            const uint32_t slot = renderer.upload_material_texture_rgba8(rgba.data(), 32u, 32u, "c09_stream_tex");
            require(slot == i, "Runtime mid-frame bindless texture upload must succeed");
            T1PbrMaterial mat{};
            mat.tex_indices[0] = slot;
            mat.flags          = T1_MAT_FLAG_DOUBLE_SIDED;
            const uint32_t mid = renderer.register_material(mat);
            require(mid != T1_INVALID_INDEX, "Runtime mid-frame material registration must succeed");
            mat_ids.push_back(mid);
        }
        {
            T1FrameRecorder rec_stream;
            build_bindless_frame(rec_stream, kBindlessCount, 16u); // Samples slots 16..527 (including freshly streamed 512..527!)
            T1FrameStats st_stream{};
            const bool ok = renderer.render_frame(rec_stream, true, false, st_stream);
            require(ok && !st_stream.ledger.has_drops() && st_stream.nan_inf_count == 0u,
                    "Post-streaming render_frame must succeed cleanly");
            require(st_stream.frame_sha256 != rgb_sha[0],
                    "Post-streaming frame sampling slots 512..527 must differ visually from frame 0");
        }

        // Verify ZERO sync fence stalls during all 528 texture uploads + 528 materials + 4 rendered frames!
        const T1RhiMemoryStats post_render = dev.memory_stats();
        std::printf("[C09][PHASE2] Post-528-Bindless-Streaming sync_fence_stall_count=%llu | total_vkAllocateMemory=%llu\n",
                    static_cast<unsigned long long>(post_render.sync_fence_stall_count),
                    static_cast<unsigned long long>(post_render.suballoc.vk_allocate_memory_count));
        require(post_render.sync_fence_stall_count == 0u,
                "Runtime bindless texture & mesh streaming must incur 0 sync fence stalls!");
        require(post_render.suballoc.vk_allocate_memory_count <= 32u,
                "Cumulative vkAllocateMemory including T1Renderer + 528 textures must stay <= 32!");

        // SubmissionLedger OOB check: material referencing out-of-range texture slot must fail closed!
        {
            T1PbrMaterial bad_mat{};
            bad_mat.tex_indices[0] = renderer.material_texture_count(); // OOB (528 >= 528)
            const uint32_t bad_mid = renderer.register_material(bad_mat);

            T1FrameRecorder bad_rec;
            bad_rec.reset(rcfg.width, rcfg.height);
            AeFrameRecorderV3 tbl = bad_rec.make_v3_table();
            AeFrameInstance3DV3 inst{};
            inst.instance_id      = 999u;
            inst.mesh_id          = quad_mesh;
            inst.material_id      = bad_mid;
            inst.skin_pose_offset = T1_INVALID_INDEX;
            write_trs_mat4(inst.transform, 0, 0, 0, 1, 1, 1);
            write_trs_mat4(inst.prev_transform, 0, 0, 0, 1, 1, 1);
            tbl.push_instance_3d(&bad_rec, &inst);

            T1FrameStats bad_st{};
            const bool ok = renderer.render_frame(bad_rec, false, false, bad_st);
            require(!ok, "strict_submission must fail closed on OOB material texture slot");
            require(bad_st.ledger.dropped_material_tex_oob == 1u &&
                    bad_st.ledger.first_error.reason == SubmissionDropReason::MaterialTexOob,
                    "SubmissionLedger must report MaterialTexOob for OOB bindless texture index");
        }

        renderer.shutdown();
    }

    dev.wait_async_uploads();
    const uint32_t val_err  = dev.validation_error_count();
    const uint32_t val_warn = dev.validation_warning_count();
    dev.shutdown();

    const double total_ms = std::chrono::duration<double, std::milli>(Clock::now() - t_suite0).count();
    std::printf("[C09] Validation Layer: errors=%u warnings=%u | Total time=%.1f ms\n",
                val_err, val_warn, total_ms);
    require(val_err == 0u && val_warn == 0u,
            "Vulkan Validation Layer must report 0 errors and 0 warnings");

    if (g_failures == 0) {
        std::printf("[C09] ALL CHECKS PASSED (0 failures)\n");
        return 0;
    }
    std::fprintf(stderr, "[C09] FAILED with %d failure(s)\n", g_failures);
    return 1;
}
