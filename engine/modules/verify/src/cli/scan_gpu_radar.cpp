// src/cli/scan_gpu_radar.cpp — Wave 3 C14 Tier-B GPU Physical Anomaly Microburst Radar.
// Uses T1VulkanDevice + T1Renderer (640x360 InspectCapture) + ShaderHotReloader::compile_glsl
// compute tile reduction shaders (`scan_gpu_anomalies.comp` & `scan_skin_bounds.comp`) with
// ZERO modifications to `engine/modules/gfx/**`.

#include "scan_gpu_radar.hpp"
#include "ae/verify/scene_manifest.hpp"
#include "ae/verify/scene_manifest_gfx.hpp"
#include "ae/core/det_math.hpp"
#include "ae/core/hash.hpp"

#if defined(AE_CLI_HAS_GFX_INSPECT)
#include "ae/gfx/inspect_causal.hpp"
#include "ae/gfx/t1_renderer.hpp"
#include "ae/gfx/t1_rhi.hpp"
#include "ae/shade/hot_reload.hpp"
#endif

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <map>
#include <set>
#include <sstream>
#include <vector>

#if defined(__linux__)
#include <unistd.h>
#endif

namespace ae::verify {

#if !defined(AE_CLI_HAS_GFX_INSPECT)

bool runTemporalScanGpuMicrobursts(const GamePlugin&,
                                   const InputTapeV3Data*,
                                   const ScanCpuOptions&,
                                   const ScanGpuOptions&,
                                   ScanSummary& io_summary,
                                   std::vector<ScanVisualClip>&) {
    io_summary.gpu_enabled = false;
    return true;
}

#else

namespace fs = std::filesystem;

namespace {

// GPU compute shader 1: 16x16 tile reduction for 3-frame Z-fighting + NaN + 1-frame flicker
const char* kScanGpuAnomaliesGlsl = R"GLSL(
#version 450
layout(local_size_x = 16, local_size_y = 16, local_size_z = 1) in;

layout(std430, binding = 0) readonly buffer IdPrevBuf    { uint  id_prev[]; };
layout(std430, binding = 1) readonly buffer IdCurrBuf    { uint  id_curr[]; };
layout(std430, binding = 2) readonly buffer IdNextBuf    { uint  id_next[]; };
layout(std430, binding = 3) readonly buffer DepthPrevBuf { float d_prev[];  };
layout(std430, binding = 4) readonly buffer DepthCurrBuf { float d_curr[];  };
layout(std430, binding = 5) readonly buffer Rgb3Buf      { uint  rgb3[];    };

layout(std430, binding = 6) buffer SummaryBuf {
    uint osc_pixels;
    uint osc_min_x;
    uint osc_min_y;
    uint osc_max_x;
    uint osc_max_y;
    uint depth_gap_um_sum;
    uint first_id_a;
    uint first_id_b;
    uint depth_nan_count;
    uint flicker_pixels;
    uint flick_min_x;
    uint flick_min_y;
    uint flick_max_x;
    uint flick_max_y;
    uint luma0_sum;
    uint luma1_sum;
    uint luma2_sum;
    uint _pad0;
} out_sum;

layout(push_constant) uniform PushCfg {
    uint  width;
    uint  height;
    float depth_rel_eps;
    float depth_abs_eps;
    float flick_thresh;
    float flick_nbr_tol;
} pc;

float unpackLuma(uint packed_rgba8) {
    float r = float(packed_rgba8 & 0xFFu) * (1.0 / 255.0);
    float g = float((packed_rgba8 >> 8u) & 0xFFu) * (1.0 / 255.0);
    float b = float((packed_rgba8 >> 16u) & 0xFFu) * (1.0 / 255.0);
    return 0.2126 * r + 0.7152 * g + 0.0722 * b;
}

void main() {
    uint x = gl_GlobalInvocationID.x;
    uint y = gl_GlobalInvocationID.y;
    if (x >= pc.width || y >= pc.height) return;
    uint n = pc.width * pc.height;
    uint idx = y * pc.width + x;

    uint i0 = id_prev[idx];
    uint i1 = id_curr[idx];
    uint i2 = id_next[idx];
    float z0 = d_prev[idx];
    float z1 = d_curr[idx];

    if (isnan(z1) || isinf(z1)) {
        atomicAdd(out_sum.depth_nan_count, 1u);
    }

    // 1. Coplanar Z-fighting: A -> B -> A oscillation AND linear depth gap < eps_z(d)
    if (i0 != 0u && i1 != 0u && i0 == i2 && i1 != i0 && !isnan(z0) && !isnan(z1)) {
        float dmin = min(z0, z1);
        float gap  = abs(z1 - z0);
        float eps  = max(pc.depth_rel_eps * dmin, pc.depth_abs_eps);
        if (gap < eps) {
            atomicAdd(out_sum.osc_pixels, 1u);
            atomicMin(out_sum.osc_min_x, x);
            atomicMin(out_sum.osc_min_y, y);
            atomicMax(out_sum.osc_max_x, x);
            atomicMax(out_sum.osc_max_y, y);
            uint gap_um = uint(min(gap * 1000000.0, 1000000.0));
            atomicAdd(out_sum.depth_gap_um_sum, gap_um);
            atomicMin(out_sum.first_id_a, min(i0, i1));
            atomicMax(out_sum.first_id_b, max(i0, i1));
        }
    }

    // 2. Luminance & 1-frame flash/blackout flicker
    float y0 = unpackLuma(rgb3[idx]);
    float y1 = unpackLuma(rgb3[n + idx]);
    float y2 = unpackLuma(rgb3[2u * n + idx]);
    atomicAdd(out_sum.luma0_sum, uint(y0 * 255.0 + 0.5));
    atomicAdd(out_sum.luma1_sum, uint(y1 * 255.0 + 0.5));
    atomicAdd(out_sum.luma2_sum, uint(y2 * 255.0 + 0.5));

    float d_mid = abs(y1 - 0.5 * (y0 + y2));
    float d_nbr = abs(y0 - y2);
    if (d_mid > pc.flick_thresh && d_nbr < pc.flick_nbr_tol) {
        atomicAdd(out_sum.flicker_pixels, 1u);
        atomicMin(out_sum.flick_min_x, x);
        atomicMin(out_sum.flick_min_y, y);
        atomicMax(out_sum.flick_max_x, x);
        atomicMax(out_sum.flick_max_y, y);
    }
}
)GLSL";

// GPU compute shader 2: Skinned vertex explosion reduction (displacement + edge stretch + NaN)
const char* kScanSkinBoundsGlsl = R"GLSL(
#version 450
layout(local_size_x = 64, local_size_y = 1, local_size_z = 1) in;

layout(std430, binding = 0) readonly buffer PrevVerts { vec4 prev_pos[]; };
layout(std430, binding = 1) readonly buffer CurrVerts { vec4 curr_pos[]; };
layout(std430, binding = 2) readonly buffer EdgeRefs  { vec4 edges[];    }; // xy=u32 pair, z=ref_len

layout(std430, binding = 3) buffer SkinSummary {
    uint nan_verts;
    uint max_delta_um;
    uint packed_worst_delta;   // (min(um>>4, 0xFFFF)<<16) | (vidx & 0xFFFF)
    uint max_stretch_milli;
    uint packed_worst_stretch; // (min(milli, 0xFFFF)<<16) | (vidx & 0xFFFF)
    uint _pad0;
} out_skin;

layout(push_constant) uniform SkinPush {
    uint vert_count;
    uint edge_count;
} pc;

void main() {
    uint i = gl_GlobalInvocationID.x;
    if (i < pc.vert_count) {
        vec3 p0 = prev_pos[i].xyz;
        vec3 p1 = curr_pos[i].xyz;
        if (any(isnan(p1)) || any(isinf(p1))) {
            atomicAdd(out_skin.nan_verts, 1u);
        } else if (!any(isnan(p0)) && !any(isinf(p0))) {
            float d = length(p1 - p0);
            uint d_um = uint(min(d * 1000000.0, 4000000000.0));
            atomicMax(out_skin.max_delta_um, d_um);
            uint hi = min(d_um >> 4u, 0xFFFFu);
            atomicMax(out_skin.packed_worst_delta, (hi << 16u) | (i & 0xFFFFu));
        }
    }
    if (i < pc.edge_count) {
        uint v0 = floatBitsToUint(edges[i].x);
        uint v1 = floatBitsToUint(edges[i].y);
        float ref_len = edges[i].z;
        if (v0 < pc.vert_count && v1 < pc.vert_count && ref_len > 1e-4) {
            vec3 a = curr_pos[v0].xyz;
            vec3 b = curr_pos[v1].xyz;
            if (!any(isnan(a)) && !any(isnan(b))) {
                float cur_len = length(b - a);
                uint milli = uint(min((cur_len / ref_len) * 1000.0, 4000000000.0));
                atomicMax(out_skin.max_stretch_milli, milli);
                uint hi = min(milli, 0xFFFFu);
                atomicMax(out_skin.packed_worst_stretch, (hi << 16u) | (v0 & 0xFFFFu));
            }
        }
    }
}
)GLSL";

struct alignas(4) GpuAnomSummaryHost {
    uint32_t osc_pixels       = 0u;
    uint32_t osc_min_x        = 0xFFFFFFFFu;
    uint32_t osc_min_y        = 0xFFFFFFFFu;
    uint32_t osc_max_x        = 0u;
    uint32_t osc_max_y        = 0u;
    uint32_t depth_gap_um_sum = 0u;
    uint32_t first_id_a       = 0u;
    uint32_t first_id_b       = 0u;
    uint32_t depth_nan_count  = 0u;
    uint32_t flicker_pixels   = 0u;
    uint32_t flick_min_x      = 0xFFFFFFFFu;
    uint32_t flick_min_y      = 0xFFFFFFFFu;
    uint32_t flick_max_x      = 0u;
    uint32_t flick_max_y      = 0u;
    uint32_t luma0_sum        = 0u;
    uint32_t luma1_sum        = 0u;
    uint32_t luma2_sum        = 0u;
    uint32_t _pad0            = 0u;
};

struct alignas(4) GpuSkinSummaryHost {
    uint32_t nan_verts            = 0u;
    uint32_t max_delta_um         = 0u;
    uint32_t packed_worst_delta   = 0u;
    uint32_t max_stretch_milli    = 0u;
    uint32_t packed_worst_stretch = 0u;
    uint32_t _pad0                = 0u;
};

struct GpuAnomPush {
    uint32_t width;
    uint32_t height;
    float    depth_rel_eps;
    float    depth_abs_eps;
    float    flick_thresh;
    float    flick_nbr_tol;
};

struct GpuSkinPush {
    uint32_t vert_count;
    uint32_t edge_count;
};

std::string resolveSpvDirLocal(const std::string& explicit_dir, const std::string& argv0) {
    std::error_code ec;
    if (!explicit_dir.empty() && fs::exists(fs::path(explicit_dir) / "t1_raster.vert.spv", ec)) {
        return explicit_dir;
    }
    if (const char* env_d = std::getenv("REIFY_SHADER_SPV_DIR");
        env_d && env_d[0] != '\0' && fs::exists(fs::path(env_d) / "t1_raster.vert.spv", ec)) {
        return std::string(env_d);
    }
    fs::path exe_p = argv0.empty() ? fs::current_path(ec) : fs::weakly_canonical(fs::path(argv0), ec);
#if defined(__linux__)
    char buf[4096];
    const ssize_t n = ::readlink("/proc/self/exe", buf, sizeof(buf) - 1);
    if (n > 0) { buf[n] = '\0'; exe_p = fs::path(buf); }
#endif
    const fs::path d = exe_p.parent_path();
    const std::vector<fs::path> cands = {
        d / ".." / "share" / "reify" / "shaders" / "gfx" / "spv",
        d / ".." / "_ae_modules" / "gfx" / "spv",
        d / ".." / "engine" / "modules" / "gfx" / "spv",
        d / "share" / "reify" / "shaders" / "gfx" / "spv",
        d / "spv"
    };
    for (const auto& c : cands) {
        if (fs::exists(c / "t1_raster.vert.spv", ec)) {
            return fs::weakly_canonical(c, ec).string();
        }
    }
    return explicit_dir;
}

class ComputeRadarPipelines {
public:
    ComputeRadarPipelines() = default;
    ~ComputeRadarPipelines() { shutdown(); }

    bool init(ae::gfx::T1VulkanDevice& dev, uint32_t w, uint32_t h, uint32_t max_skin_verts,
              const std::string& shader_src_dir, std::string& err) {
        dev_ = &dev;
        w_ = w;
        h_ = h;
        max_skin_verts_ = std::max<uint32_t>(max_skin_verts, 1024u);
        max_skin_edges_ = max_skin_verts_ * 2u;

        std::string anom_src = kScanGpuAnomaliesGlsl;
        std::string skin_src = kScanSkinBoundsGlsl;
        std::string include_root = ".";
        if (!shader_src_dir.empty()) {
            std::error_code ec;
            const fs::path sd(shader_src_dir);
            if (!fs::exists(sd, ec) || !fs::is_directory(sd, ec)) {
                err = "shader_src_dir does not exist or is not a directory: " + shader_src_dir;
                return false;
            }
            include_root = shader_src_dir;
            auto loadOverride = [&](const char* fname, std::string& dst) -> bool {
                const fs::path p = sd / fname;
                if (!fs::exists(p, ec)) return true;
                std::ifstream ifs(p, std::ios::binary);
                if (!ifs) {
                    err = "failed reading shader override: " + p.string();
                    return false;
                }
                std::ostringstream ss;
                ss << ifs.rdbuf();
                dst = ss.str();
                return true;
            };
            if (!loadOverride("scan_gpu_anomalies.comp", anom_src) ||
                !loadOverride("scan_skin_bounds.comp", skin_src)) {
                return false;
            }
        }

        ae::shade::ShaderHotReloader compiler(include_root);
        const auto c1 = compiler.compile_glsl("scan_gpu_anomalies.comp", anom_src, shaderc_compute_shader);
        if (!c1.ok) { err = "compile scan_gpu_anomalies.comp: " + c1.error_message; return false; }
        const auto c2 = compiler.compile_glsl("scan_skin_bounds.comp", skin_src, shaderc_compute_shader);
        if (!c2.ok) { err = "compile scan_skin_bounds.comp: " + c2.error_message; return false; }

        VkDevice vk = dev_->device();
        auto makeStorageLayout = [&](uint32_t count, VkDescriptorSetLayout& out_dsl) -> bool {
            std::vector<VkDescriptorSetLayoutBinding> b(count);
            for (uint32_t i = 0u; i < count; ++i) {
                b[i].binding         = i;
                b[i].descriptorType  = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
                b[i].descriptorCount = 1u;
                b[i].stageFlags      = VK_SHADER_STAGE_COMPUTE_BIT;
            }
            VkDescriptorSetLayoutCreateInfo ci{};
            ci.sType        = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO;
            ci.bindingCount = count;
            ci.pBindings    = b.data();
            return vkCreateDescriptorSetLayout(vk, &ci, nullptr, &out_dsl) == VK_SUCCESS;
        };

        if (!makeStorageLayout(7u, dsl_anom_) || !makeStorageLayout(4u, dsl_skin_)) {
            err = "vkCreateDescriptorSetLayout failed";
            return false;
        }

        auto makePipe = [&](VkDescriptorSetLayout dsl, uint32_t push_sz, const std::vector<uint32_t>& spv,
                            VkPipelineLayout& out_pl, VkPipeline& out_pipe) -> bool {
            VkPushConstantRange pcr{VK_SHADER_STAGE_COMPUTE_BIT, 0u, push_sz};
            VkPipelineLayoutCreateInfo plci{};
            plci.sType                  = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO;
            plci.setLayoutCount         = 1u;
            plci.pSetLayouts            = &dsl;
            plci.pushConstantRangeCount = 1u;
            plci.pPushConstantRanges    = &pcr;
            if (vkCreatePipelineLayout(vk, &plci, nullptr, &out_pl) != VK_SUCCESS) return false;

            VkShaderModuleCreateInfo smci{};
            smci.sType    = VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO;
            smci.codeSize = spv.size() * sizeof(uint32_t);
            smci.pCode    = spv.data();
            VkShaderModule mod = VK_NULL_HANDLE;
            if (vkCreateShaderModule(vk, &smci, nullptr, &mod) != VK_SUCCESS) return false;

            VkComputePipelineCreateInfo cpci{};
            cpci.sType        = VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO;
            cpci.stage.sType  = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
            cpci.stage.stage  = VK_SHADER_STAGE_COMPUTE_BIT;
            cpci.stage.module = mod;
            cpci.stage.pName  = "main";
            cpci.layout       = out_pl;
            const VkResult r = vkCreateComputePipelines(vk, dev_->pipe_cache(), 1u, &cpci, nullptr, &out_pipe);
            vkDestroyShaderModule(vk, mod, nullptr);
            return r == VK_SUCCESS;
        };

        if (!makePipe(dsl_anom_, sizeof(GpuAnomPush), c1.spirv, pl_anom_, pipe_anom_) ||
            !makePipe(dsl_skin_, sizeof(GpuSkinPush), c2.spirv, pl_skin_, pipe_skin_)) {
            err = "vkCreateComputePipelines failed";
            return false;
        }

        // Allocate host-visible storage buffers (compact 640x360 buffers + 72B summary)
        const uint64_t npix = static_cast<uint64_t>(w_) * h_;
        auto mkBuf = [&](const char* name, uint64_t sz) {
            ae::gfx::BufferDesc bd{};
            bd.name   = name;
            bd.size   = std::max<uint64_t>(sz, 64u);
            bd.usage  = ae::gfx::BufferUsage::Storage;
            bd.memory = ae::gfx::MemoryHint::HostShared;
            return dev_->create_buffer(bd, 4u);
        };
        buf_id_[0]   = mkBuf("scan_id0", npix * 4u);
        buf_id_[1]   = mkBuf("scan_id1", npix * 4u);
        buf_id_[2]   = mkBuf("scan_id2", npix * 4u);
        buf_d_[0]    = mkBuf("scan_d0",  npix * 4u);
        buf_d_[1]    = mkBuf("scan_d1",  npix * 4u);
        buf_rgb3_    = mkBuf("scan_rgb3", npix * 12u);
        buf_anom_sum_= mkBuf("scan_anom_sum", sizeof(GpuAnomSummaryHost));

        buf_skin_prev_ = mkBuf("scan_skin_p0", static_cast<uint64_t>(max_skin_verts_) * 16u);
        buf_skin_curr_ = mkBuf("scan_skin_p1", static_cast<uint64_t>(max_skin_verts_) * 16u);
        buf_skin_edge_ = mkBuf("scan_skin_ed", static_cast<uint64_t>(max_skin_edges_) * 16u);
        buf_skin_sum_  = mkBuf("scan_skin_sm", sizeof(GpuSkinSummaryHost));

        VkDescriptorPoolSize ps{VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 16u};
        VkDescriptorPoolCreateInfo dpci{};
        dpci.sType         = VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO;
        dpci.maxSets       = 2u;
        dpci.poolSizeCount = 1u;
        dpci.pPoolSizes    = &ps;
        if (vkCreateDescriptorPool(vk, &dpci, nullptr, &pool_) != VK_SUCCESS) {
            err = "vkCreateDescriptorPool failed";
            return false;
        }

        VkDescriptorSetLayout dsls[2] = {dsl_anom_, dsl_skin_};
        VkDescriptorSet sets[2]{};
        VkDescriptorSetAllocateInfo dsai{};
        dsai.sType              = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO;
        dsai.descriptorPool     = pool_;
        dsai.descriptorSetCount = 2u;
        dsai.pSetLayouts        = dsls;
        if (vkAllocateDescriptorSets(vk, &dsai, sets) != VK_SUCCESS) {
            err = "vkAllocateDescriptorSets failed";
            return false;
        }
        ds_anom_ = sets[0];
        ds_skin_ = sets[1];

        auto bindSet = [&](VkDescriptorSet ds, const std::vector<ae::gfx::BufferHandle>& hs) {
            std::vector<VkDescriptorBufferInfo> infos(hs.size());
            std::vector<VkWriteDescriptorSet>   writes(hs.size());
            for (size_t i = 0u; i < hs.size(); ++i) {
                const auto& r = dev_->get_buffer(hs[i]);
                infos[i] = {r.buf, 0u, VK_WHOLE_SIZE};
                writes[i].sType           = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
                writes[i].dstSet          = ds;
                writes[i].dstBinding      = static_cast<uint32_t>(i);
                writes[i].descriptorCount = 1u;
                writes[i].descriptorType  = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
                writes[i].pBufferInfo     = &infos[i];
            }
            vkUpdateDescriptorSets(vk, static_cast<uint32_t>(writes.size()), writes.data(), 0u, nullptr);
        };
        bindSet(ds_anom_, {buf_id_[0], buf_id_[1], buf_id_[2], buf_d_[0], buf_d_[1], buf_rgb3_, buf_anom_sum_});
        bindSet(ds_skin_, {buf_skin_prev_, buf_skin_curr_, buf_skin_edge_, buf_skin_sum_});
        return true;
    }

    GpuAnomSummaryHost reduce3Frames(const ae::gfx::InspectCapture& f0,
                                     const ae::gfx::InspectCapture& f1,
                                     const ae::gfx::InspectCapture& f2,
                                     const ScanThresholds& th) {
        const size_t npix = static_cast<size_t>(w_) * h_;
        std::memcpy(dev_->get_buffer(buf_id_[0]).mapped, f0.scene_packed_id.data(), npix * 4u);
        std::memcpy(dev_->get_buffer(buf_id_[1]).mapped, f1.scene_packed_id.data(), npix * 4u);
        std::memcpy(dev_->get_buffer(buf_id_[2]).mapped, f2.scene_packed_id.data(), npix * 4u);
        std::memcpy(dev_->get_buffer(buf_d_[0]).mapped,  f0.depth_linear_m.data(),  npix * 4u);
        std::memcpy(dev_->get_buffer(buf_d_[1]).mapped,  f1.depth_linear_m.data(),  npix * 4u);
        auto* rgb_dst = static_cast<uint8_t*>(dev_->get_buffer(buf_rgb3_).mapped);
        std::memcpy(rgb_dst,               f0.rgb_rgba8.data(), npix * 4u);
        std::memcpy(rgb_dst + npix * 4u,   f1.rgb_rgba8.data(), npix * 4u);
        std::memcpy(rgb_dst + npix * 8u,   f2.rgb_rgba8.data(), npix * 4u);

        GpuAnomSummaryHost zero{};
        zero.first_id_a = 0xFFFFFFFFu;
        std::memcpy(dev_->get_buffer(buf_anom_sum_).mapped, &zero, sizeof(zero));

        GpuAnomPush pc{};
        pc.width         = w_;
        pc.height        = h_;
        pc.depth_rel_eps = static_cast<float>(th.zfight_depth_rel_eps);
        pc.depth_abs_eps = static_cast<float>(th.zfight_depth_abs_eps_m);
        pc.flick_thresh  = static_cast<float>(th.flicker_luma_delta);
        pc.flick_nbr_tol = static_cast<float>(th.flicker_neighbor_tol);

        VkCommandBuffer cmd = dev_->begin_setup_cmd();
        ae::gfx::T1VulkanDevice::cmd_memory_barrier(
            cmd, VK_PIPELINE_STAGE_HOST_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
            VK_ACCESS_HOST_WRITE_BIT, VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT);
        vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pipe_anom_);
        vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pl_anom_, 0u, 1u, &ds_anom_, 0u, nullptr);
        vkCmdPushConstants(cmd, pl_anom_, VK_SHADER_STAGE_COMPUTE_BIT, 0u, sizeof(pc), &pc);
        vkCmdDispatch(cmd, (w_ + 15u) / 16u, (h_ + 15u) / 16u, 1u);
        ae::gfx::T1VulkanDevice::cmd_memory_barrier(
            cmd, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_PIPELINE_STAGE_HOST_BIT,
            VK_ACCESS_SHADER_WRITE_BIT, VK_ACCESS_HOST_READ_BIT);
        dev_->end_setup_cmd(cmd);

        GpuAnomSummaryHost out{};
        std::memcpy(&out, dev_->get_buffer(buf_anom_sum_).mapped, sizeof(out));
        return out;
    }

    GpuSkinSummaryHost reduceSkinVerts(const std::vector<ae::gfx::ReifyVertex>& prev_v,
                                       const std::vector<ae::gfx::ReifyVertex>& curr_v,
                                       const std::vector<std::array<float, 4>>& ref_edges) {
        const uint32_t vc = static_cast<uint32_t>(std::min<size_t>({prev_v.size(), curr_v.size(), max_skin_verts_}));
        const uint32_t ec = static_cast<uint32_t>(std::min<size_t>(ref_edges.size(), max_skin_edges_));
        auto* p0 = static_cast<float*>(dev_->get_buffer(buf_skin_prev_).mapped);
        auto* p1 = static_cast<float*>(dev_->get_buffer(buf_skin_curr_).mapped);
        for (uint32_t i = 0u; i < vc; ++i) {
            p0[i * 4u + 0u] = prev_v[i].pos[0]; p0[i * 4u + 1u] = prev_v[i].pos[1]; p0[i * 4u + 2u] = prev_v[i].pos[2]; p0[i * 4u + 3u] = 0.0f;
            p1[i * 4u + 0u] = curr_v[i].pos[0]; p1[i * 4u + 1u] = curr_v[i].pos[1]; p1[i * 4u + 2u] = curr_v[i].pos[2]; p1[i * 4u + 3u] = 0.0f;
        }
        if (ec > 0u) {
            std::memcpy(dev_->get_buffer(buf_skin_edge_).mapped, ref_edges.data(), static_cast<size_t>(ec) * 16u);
        }
        GpuSkinSummaryHost zero{};
        std::memcpy(dev_->get_buffer(buf_skin_sum_).mapped, &zero, sizeof(zero));

        GpuSkinPush pc{vc, ec};
        const uint32_t n = std::max(vc, ec);
        if (n > 0u) {
            VkCommandBuffer cmd = dev_->begin_setup_cmd();
            ae::gfx::T1VulkanDevice::cmd_memory_barrier(
                cmd, VK_PIPELINE_STAGE_HOST_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                VK_ACCESS_HOST_WRITE_BIT, VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT);
            vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pipe_skin_);
            vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pl_skin_, 0u, 1u, &ds_skin_, 0u, nullptr);
            vkCmdPushConstants(cmd, pl_skin_, VK_SHADER_STAGE_COMPUTE_BIT, 0u, sizeof(pc), &pc);
            vkCmdDispatch(cmd, (n + 63u) / 64u, 1u, 1u);
            ae::gfx::T1VulkanDevice::cmd_memory_barrier(
                cmd, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_PIPELINE_STAGE_HOST_BIT,
                VK_ACCESS_SHADER_WRITE_BIT, VK_ACCESS_HOST_READ_BIT);
            dev_->end_setup_cmd(cmd);
        }

        GpuSkinSummaryHost out{};
        std::memcpy(&out, dev_->get_buffer(buf_skin_sum_).mapped, sizeof(out));
        return out;
    }

    void shutdown() {
        if (!dev_) return;
        VkDevice vk = dev_->device();
        if (vk != VK_NULL_HANDLE) {
            vkDeviceWaitIdle(vk);
            if (pipe_anom_) vkDestroyPipeline(vk, pipe_anom_, nullptr);
            if (pipe_skin_) vkDestroyPipeline(vk, pipe_skin_, nullptr);
            if (pl_anom_)   vkDestroyPipelineLayout(vk, pl_anom_, nullptr);
            if (pl_skin_)   vkDestroyPipelineLayout(vk, pl_skin_, nullptr);
            if (dsl_anom_)  vkDestroyDescriptorSetLayout(vk, dsl_anom_, nullptr);
            if (dsl_skin_)  vkDestroyDescriptorSetLayout(vk, dsl_skin_, nullptr);
            if (pool_)      vkDestroyDescriptorPool(vk, pool_, nullptr);
        }
        pipe_anom_ = pipe_skin_ = VK_NULL_HANDLE;
        pl_anom_   = pl_skin_   = VK_NULL_HANDLE;
        dsl_anom_  = dsl_skin_  = VK_NULL_HANDLE;
        pool_      = VK_NULL_HANDLE;
        for (int i = 0; i < 3; ++i) dev_->destroy_buffer(buf_id_[i]);
        for (int i = 0; i < 2; ++i) dev_->destroy_buffer(buf_d_[i]);
        dev_->destroy_buffer(buf_rgb3_);
        dev_->destroy_buffer(buf_anom_sum_);
        dev_->destroy_buffer(buf_skin_prev_);
        dev_->destroy_buffer(buf_skin_curr_);
        dev_->destroy_buffer(buf_skin_edge_);
        dev_->destroy_buffer(buf_skin_sum_);
        dev_ = nullptr;
    }

private:
    ae::gfx::T1VulkanDevice* dev_ = nullptr;
    uint32_t w_ = 0u, h_ = 0u, max_skin_verts_ = 0u, max_skin_edges_ = 0u;
    VkDescriptorPool      pool_      = VK_NULL_HANDLE;
    VkDescriptorSetLayout dsl_anom_  = VK_NULL_HANDLE;
    VkDescriptorSetLayout dsl_skin_  = VK_NULL_HANDLE;
    VkPipelineLayout      pl_anom_   = VK_NULL_HANDLE;
    VkPipelineLayout      pl_skin_   = VK_NULL_HANDLE;
    VkPipeline            pipe_anom_ = VK_NULL_HANDLE;
    VkPipeline            pipe_skin_ = VK_NULL_HANDLE;
    VkDescriptorSet       ds_anom_   = VK_NULL_HANDLE;
    VkDescriptorSet       ds_skin_   = VK_NULL_HANDLE;
    ae::gfx::BufferHandle buf_id_[3]{};
    ae::gfx::BufferHandle buf_d_[2]{};
    ae::gfx::BufferHandle buf_rgb3_{};
    ae::gfx::BufferHandle buf_anom_sum_{};
    ae::gfx::BufferHandle buf_skin_prev_{};
    ae::gfx::BufferHandle buf_skin_curr_{};
    ae::gfx::BufferHandle buf_skin_edge_{};
    ae::gfx::BufferHandle buf_skin_sum_{};
};

uint32_t resolveEntityIdFromPacked(const ae::gfx::InspectCapture& cap, uint32_t packed) noexcept {
    const auto u = ae::gfx::unpack_inspect_id(packed);
    if (!u.valid || u.is_ui_pass) return 0u;
    if (u.draw_index < cap.draw_table_3d.size()) return cap.draw_table_3d[u.draw_index].entity_id;
    return 0u;
}

bool computeEntityBbox(const ae::gfx::InspectCapture& cap, uint32_t target_entity,
                       std::array<uint32_t, 4>& out_bbox) noexcept {
    uint32_t x0 = cap.width, y0 = cap.height, x1 = 0u, y1 = 0u;
    bool found = false;
    for (uint32_t y = 0u; y < cap.height; ++y) {
        for (uint32_t x = 0u; x < cap.width; ++x) {
            const uint32_t p = cap.scene_packed_id[static_cast<size_t>(y) * cap.width + x];
            if (p != 0u && resolveEntityIdFromPacked(cap, p) == target_entity) {
                x0 = std::min(x0, x); y0 = std::min(y0, y);
                x1 = std::max(x1, x); y1 = std::max(y1, y);
                found = true;
            }
        }
    }
    if (!found) return false;
    out_bbox = {x0, y0, x1 - x0 + 1u, y1 - y0 + 1u};
    return true;
}

} // namespace

bool runTemporalScanGpuMicrobursts(const GamePlugin& plugin,
                                   const InputTapeV3Data* optional_tape,
                                   const ScanCpuOptions& cpu_opts,
                                   const ScanGpuOptions& gpu_opts,
                                   ScanSummary& io_summary,
                                   std::vector<ScanVisualClip>& io_clips) {
    using Clock = std::chrono::steady_clock;
    const auto t0 = Clock::now();

    if (!plugin.loaded() || !plugin.v3Api()) {
        io_summary.error_message = "Tier-B GPU radar: plugin not loaded";
        return false;
    }
    if (!plugin.v3Api()->build_frame) {
        if (!gpu_opts.explicit_gpu_ticks.empty()) {
            io_summary.error_message = "Tier-B GPU radar requires plugin build_frame()";
            return false;
        }
        return true;
    }
    if (io_summary.ticks_scanned < 3u) {
        if (!gpu_opts.explicit_gpu_ticks.empty()) {
            io_summary.error_message =
                "Tier-B explicit --gpu-ticks requested, but only " +
                std::to_string(io_summary.ticks_scanned) +
                " ticks were scanned (minimum 3 required for [t-1, t, t+1])";
            return false;
        }
        return true;
    }

    // 1. Validate explicit anchor ticks strictly, then merge suspect & stride ticks within max_gpu_bursts
    std::set<uint64_t> anchors;
    const uint64_t max_anchor = io_summary.ticks_scanned - 1u;
    for (uint64_t t : gpu_opts.explicit_gpu_ticks) {
        if (t < 2u || t > max_anchor) {
            io_summary.error_message =
                "Tier-B explicit --gpu-ticks value " + std::to_string(t) +
                " out of valid [2, " + std::to_string(max_anchor) + "] anchor range";
            return false;
        }
        anchors.insert(t);
    }
    if (anchors.size() > gpu_opts.max_gpu_bursts) {
        io_summary.error_message =
            "Tier-B explicit --gpu-ticks count (" + std::to_string(anchors.size()) +
            ") exceeds --max-gpu-bursts (" + std::to_string(gpu_opts.max_gpu_bursts) + ")";
        return false;
    }
    for (uint64_t t : io_summary.suspect_ticks) {
        if (t >= 2u && t <= max_anchor && anchors.size() < gpu_opts.max_gpu_bursts) anchors.insert(t);
    }
    if (gpu_opts.gpu_stride > 0u) {
        for (uint64_t t = std::max<uint64_t>(2u, gpu_opts.gpu_stride);
             t <= max_anchor && anchors.size() < gpu_opts.max_gpu_bursts;
             t += gpu_opts.gpu_stride) {
            anchors.insert(t);
        }
    }
    if (anchors.empty()) return true;

    std::set<uint64_t> needed_ticks;
    for (uint64_t a : anchors) {
        needed_ticks.insert(a - 1u);
        needed_ticks.insert(a);
        needed_ticks.insert(a + 1u);
    }

    // 2. Initialize T1VulkanDevice + T1Renderer (640x360, enable_inspect=true) + ComputeRadarPipelines
    ae::gfx::T1VulkanDevice dev;
    ae::gfx::T1DeviceConfig dcfg{};
    dcfg.enable_validation = gpu_opts.validate_vulkan;
    dcfg.app_name          = "reify_scan_radar";
    std::string err;
    if (!dev.init(dcfg, err)) {
        io_summary.error_message = "Tier-B GPU init failed: " + err;
        return false;
    }

    ae::gfx::T1Renderer renderer;
    ae::gfx::T1RendererConfig rcfg{};
    rcfg.width          = gpu_opts.width;
    rcfg.height         = gpu_opts.height;
    rcfg.max_tier       = ae::gfx::QualityTier::T1;
    rcfg.active_tier    = ae::gfx::QualityTier::T1;
    rcfg.max_instances  = gpu_opts.max_instances;
    rcfg.enable_inspect = true;
    rcfg.shader_spv_dir = resolveSpvDirLocal(gpu_opts.shader_spv_dir, gpu_opts.argv0);
    rcfg.shader_src_dir = gpu_opts.shader_src_dir;
    if (!renderer.init(dev, rcfg, err)) {
        io_summary.error_message = "Tier-B T1Renderer init failed: " + err;
        dev.shutdown();
        return false;
    }
    renderer.set_inspect_enabled(true);
    renderer.set_compute_sha256_on_readback(false);

    SceneManifestBindResult bind_res{};
    bool has_manifest = false;
    SceneManifest manifest{};
    if (!gpu_opts.assets_manifest_path.empty()) {
        auto mres = loadSceneManifestFile(gpu_opts.assets_manifest_path);
        if (!mres.ok) {
            io_summary.error_message = "Tier-B scene manifest error: " + mres.error_message;
            renderer.shutdown();
            dev.shutdown();
            return false;
        }
        manifest = std::move(mres.manifest);
        bind_res = bindSceneManifestToT1Renderer(manifest, renderer, gpu_opts.font_path, {});
        if (!bind_res.ok) {
            io_summary.error_message = "Tier-B manifest bind failed: " + bind_res.error_message;
            renderer.shutdown();
            dev.shutdown();
            return false;
        }
        has_manifest = true;
        io_summary.asset_binding = "MANIFEST_VERIFIED";
    } else {
        // Explicit synthetic unit-cube fallback when --assets is omitted: always tagged honestly in JSON.
        io_summary.asset_binding = "SYNTHETIC_UNIT_CUBE_NO_MANIFEST";
        std::vector<ae::gfx::ReifyVertex> verts;
        std::vector<uint32_t> inds;
        buildProceduralReifyMesh("unit_cube", {1.0f, 1.0f, 1.0f}, 1.0f, 0u, verts, inds);
        renderer.register_static_mesh(verts.data(), static_cast<uint32_t>(verts.size()),
                                      inds.data(), static_cast<uint32_t>(inds.size()));
        ae::gfx::T1PbrMaterial mat{};
        mat.base_color_factor[0] = 0.72f; mat.base_color_factor[1] = 0.72f;
        mat.base_color_factor[2] = 0.74f; mat.base_color_factor[3] = 1.0f;
        mat.pbr_factors[1] = 0.5f;
        renderer.register_material(mat);
    }

    uint32_t max_skin_v = 1024u;
    for (uint32_t m = 0u; m < renderer.mesh_count(); ++m) {
        if (renderer.get_mesh(m).is_skinned) {
            max_skin_v = std::max(max_skin_v, renderer.get_mesh(m).vertex_count);
        }
    }

    ComputeRadarPipelines radar;
    if (!radar.init(dev, gpu_opts.width, gpu_opts.height, max_skin_v, gpu_opts.shader_src_dir, err)) {
        io_summary.error_message = "Tier-B compute pipeline init failed: " + err;
        renderer.shutdown();
        dev.shutdown();
        return false;
    }

    // 3. Single forward simulation pass rendering ONLY ticks in `needed_ticks`
    const AeGameV3* api = plugin.v3Api();
    AeGameSpecV3 spec{};
    api->get_spec(&spec);

    InputTapeV3Data synth_tape{};
    const InputTapeV3Data* tape_ptr = optional_tape;
    if (!tape_ptr) {
        std::memcpy(synth_tape.header.magic, AE_INPUT_TAPE_V3_MAGIC, 8);
        synth_tape.header.version           = AE_INPUT_TAPE_V3_VERSION;
        synth_tape.header.tick_hz           = io_summary.tick_hz;
        synth_tape.header.seed              = cpu_opts.has_seed ? cpu_opts.seed : spec.default_seed;
        synth_tape.header.layout_hash       = ae_abi_v3_compute_layout_hash();
        synth_tape.header.config_xxh3_64    = cpu_opts.config_bytes.empty() ? 0ULL
            : ae::core::xxh3_64(cpu_opts.config_bytes.data(), cpu_opts.config_bytes.size(), 0ULL);
        synth_tape.header.data_pack_xxh3_64 = cpu_opts.data_pack_bytes.empty() ? 0ULL
            : ae::core::xxh3_64(cpu_opts.data_pack_bytes.data(), cpu_opts.data_pack_bytes.size(), 0ULL);
        synth_tape.header.tick_count        = static_cast<uint32_t>(io_summary.ticks_scanned);
        synth_tape.header.speed_num         = 1u;
        synth_tape.header.speed_den         = 1u;
        std::memcpy(synth_tape.header.game_id, spec.game_id, sizeof(synth_tape.header.game_id));
        tape_ptr = &synth_tape;
    }

    ae::core::CanonicalTapeViewV3 tv{};
    tv.header        = tape_ptr->header;
    tv.events        = tape_ptr->events.empty() ? nullptr : tape_ptr->events.data();
    tv.event_count   = tape_ptr->events.size();
    tv.payload_bytes = tape_ptr->payload_bytes.empty() ? nullptr : tape_ptr->payload_bytes.data();
    tv.payload_size  = tape_ptr->payload_bytes.size();
    tv.is_legacy_v1  = tape_ptr->is_legacy_v1;

    ae::core::CanonicalStepperOptionsV3 sopts{};
    sopts.has_seed_override   = cpu_opts.has_seed;
    sopts.seed_override       = cpu_opts.seed;
    sopts.has_tick_limit      = true;
    sopts.tick_limit          = static_cast<uint32_t>(*needed_ticks.rbegin());
    sopts.extract_step_events = false;
    sopts.synth_audio         = false;
    sopts.validate_header     = (optional_tape != nullptr);

    ae::core::CanonicalTapeStepperV3 stepper;
    const auto ierr = stepper.init(
        api, spec, tv,
        cpu_opts.config_bytes.empty() ? nullptr : cpu_opts.config_bytes.data(),
        cpu_opts.config_bytes.size(),
        cpu_opts.data_pack_bytes.empty() ? nullptr : cpu_opts.data_pack_bytes.data(),
        cpu_opts.data_pack_bytes.size(),
        sopts);
    if (!ierr.ok) {
        io_summary.error_message = "Tier-B stepper init failed: " + ierr.formatted();
        radar.shutdown();
        renderer.shutdown();
        dev.shutdown();
        return false;
    }

    std::set<uint64_t> camera_snap_ticks;
    for (const auto& ev : io_summary.anomalies) {
        if (ev.channel == "camera_snap") camera_snap_ticks.insert(ev.tick);
    }

    struct RenderedSlot {
        uint64_t                                          tick = 0u;
        ae::gfx::InspectCapture                           cap;
        ae::gfx::T1FrameStats                             stats{};
        std::map<uint32_t, std::vector<ae::gfx::ReifyVertex>> skin_verts;
        std::map<uint32_t, uint32_t>                      skin_mesh_entity;
    };
    std::map<uint64_t, RenderedSlot> cache;
    std::map<uint32_t, std::vector<std::array<float, 4>>> skin_ref_edges;

    ae::gfx::T1FrameRecorder rec;
    const AeFrameRecorderV3 rec_tbl = rec.make_v3_table();
    const ProbedRigPoseV1 probed_rig = probeRigPoseV1FromSymbol(plugin.lookupSymbol(AE_RIG_POSE_V1_SYMBOL));
    SkinnedMeshSlotPool slot_pool;
    ae::core::CanonicalStepOutputV3 step_out{};
    const ScanThresholds& th = cpu_opts.thresholds;
    const uint64_t last_needed = *needed_ticks.rbegin();

    for (uint32_t i = 0u; i < stepper.plannedTicks(); ++i) {
        const auto serr = stepper.stepNextTick(step_out);
        if (!serr.ok) {
            io_summary.error_message = "Tier-B stepper failed at tick " + std::to_string(i) + ": " + serr.formatted();
            radar.shutdown();
            renderer.shutdown();
            dev.shutdown();
            return false;
        }
        if (!step_out.advanced) {
            io_summary.error_message = "Tier-B replay halted while paused at tick " + std::to_string(i) +
                                       " before completing all GPU anchors";
            radar.shutdown();
            renderer.shutdown();
            dev.shutdown();
            return false;
        }
        const uint64_t tick = step_out.summary.tick;

        if (needed_ticks.count(tick) > 0u) {
            rec.reset(gpu_opts.width, gpu_opts.height);
            if (has_manifest && bind_res.atmosphere_applied) rec.set_atmosphere(bind_res.atmosphere);
            const int bfrc = api->build_frame(stepper.state(), stepper.prevState(), 1.0, &rec_tbl, &rec);
            if (bfrc != AE_V3_OK) {
                io_summary.error_message = "Tier-B build_frame failed at tick " + std::to_string(tick) +
                                           " (rc=" + std::to_string(bfrc) + ")";
                radar.shutdown();
                renderer.shutdown();
                dev.shutdown();
                return false;
            }
            if (has_manifest || probed_rig.present) {
                const auto rrep = applyUnifiedRigPosesToVulkanRecorder(
                    bind_res, renderer, slot_pool, rec,
                    probed_rig.present ? &probed_rig : nullptr,
                    stepper.state(), stepper.prevState(), 1.0, tick, io_summary.tick_hz,
                    "", false, 0.0f, nullptr, false);
                if (!rrep.ok) {
                    io_summary.error_message = "Tier-B rig pose apply failed at tick " +
                                               std::to_string(tick) + ": " + rrep.error_message;
                    radar.shutdown();
                    renderer.shutdown();
                    dev.shutdown();
                    return false;
                }
            }
            // Clamp mesh/material IDs safely when running without manifest
            if (!has_manifest) {
                for (auto& inst : rec.mutable_instances()) {
                    if (inst.mesh_id >= renderer.mesh_count()) inst.mesh_id = 0u;
                    if (inst.material_id >= renderer.material_count()) inst.material_id = 0u;
                }
            }

            RenderedSlot slot{};
            slot.tick = tick;
            ae::gfx::T1ReadbackData rb{};
            if (!renderer.render_frame(rec, true, false, slot.stats, &rb, &slot.cap)) {
                io_summary.error_message = "Tier-B render_frame failed at tick " + std::to_string(tick);
                radar.shutdown();
                renderer.shutdown();
                dev.shutdown();
                return false;
            }
            for (const auto& inst : rec.instances()) {
                if (inst.mesh_id < renderer.mesh_count() && renderer.get_mesh(inst.mesh_id).is_skinned) {
                    slot.skin_mesh_entity[inst.mesh_id] = inst.instance_id;
                    if (slot.skin_verts.find(inst.mesh_id) == slot.skin_verts.end()) {
                        std::vector<ae::gfx::ReifyVertex> sv;
                        if (renderer.readback_skinned_vertices(inst.mesh_id, sv)) {
                            if (skin_ref_edges.find(inst.mesh_id) == skin_ref_edges.end() && sv.size() >= 2u) {
                                std::vector<std::array<float, 4>> edges;
                                edges.reserve(sv.size());
                                for (uint32_t vi = 0u; vi + 1u < sv.size(); ++vi) {
                                    const float dx = sv[vi + 1u].pos[0] - sv[vi].pos[0];
                                    const float dy = sv[vi + 1u].pos[1] - sv[vi].pos[1];
                                    const float dz = sv[vi + 1u].pos[2] - sv[vi].pos[2];
                                    const float len = ae::core::det_sqrt(dx * dx + dy * dy + dz * dz);
                                    if (len > 1e-3f && std::isfinite(len)) {
                                        float f0 = 0.0f, f1 = 0.0f;
                                        const uint32_t v0 = vi, v1 = vi + 1u;
                                        std::memcpy(&f0, &v0, 4u);
                                        std::memcpy(&f1, &v1, 4u);
                                        edges.push_back({f0, f1, len, 0.0f});
                                    }
                                }
                                skin_ref_edges[inst.mesh_id] = std::move(edges);
                            }
                            slot.skin_verts[inst.mesh_id] = std::move(sv);
                        }
                    }
                }
            }
            cache[tick] = std::move(slot);

            // Evaluate any anchor `a` whose [a-1, a, a+1] are now complete
            if (tick >= 2u && anchors.count(tick - 1u) > 0u) {
                const uint64_t a = tick - 1u;
                auto it0 = cache.find(a - 1u), it1 = cache.find(a), it2 = cache.find(a + 1u);
                if (it0 != cache.end() && it1 != cache.end() && it2 != cache.end()) {
                    const auto& s0 = it0->second;
                    const auto& s1 = it1->second;
                    const auto& s2 = it2->second;
                    const GpuAnomSummaryHost g = radar.reduce3Frames(s0.cap, s1.cap, s2.cap, th);
                    ++io_summary.gpu_bursts_executed;

                    auto recordGpuEvent = [&](const ScanAnomalyEvent& ev) {
                        ++io_summary.total_anomalies_raw;
                        io_summary.channel_raw_counts[ev.channel] += 1u;
                        io_summary.anomalies.push_back(ev);
                        if (io_clips.size() < 24u) {
                            ScanVisualClip cl{};
                            cl.event     = ev;
                            cl.width     = gpu_opts.width;
                            cl.height    = gpu_opts.height;
                            cl.rgba_prev = s0.cap.rgb_rgba8;
                            cl.rgba_curr = s1.cap.rgb_rgba8;
                            cl.rgba_next = s2.cap.rgb_rgba8;
                            io_clips.push_back(std::move(cl));
                        }
                    };

                    const bool is_cam_cut = (camera_snap_ticks.count(a) > 0u);

                    // Channel 6: z_fighting (skip pixel-correspondence check on camera-snap ticks)
                    if (!is_cam_cut && g.osc_pixels >= th.zfight_min_osc_pixels && g.osc_max_x >= g.osc_min_x) {
                        uint32_t ea = resolveEntityIdFromPacked(s0.cap, g.first_id_a);
                        if (ea == 0u) ea = resolveEntityIdFromPacked(s1.cap, g.first_id_a);
                        uint32_t eb = resolveEntityIdFromPacked(s1.cap, g.first_id_b);
                        if (eb == 0u) eb = resolveEntityIdFromPacked(s0.cap, g.first_id_b);
                        if (ea > eb) std::swap(ea, eb);
                        ScanAnomalyEvent ev{};
                        ev.channel        = "z_fighting";
                        ev.sub_kind       = "coplanar_oscillation";
                        ev.tick           = a;
                        ev.entity_id      = ea;
                        ev.entity_b       = eb;
                        ev.osc_pixels     = g.osc_pixels;
                        ev.depth_gap_mm   = (static_cast<double>(g.depth_gap_um_sum) / g.osc_pixels) * 0.001;
                        ev.has_bbox       = true;
                        ev.pixel_bbox     = {g.osc_min_x, g.osc_min_y,
                                             g.osc_max_x - g.osc_min_x + 1u,
                                             g.osc_max_y - g.osc_min_y + 1u};
                        ev.severity_score = static_cast<double>(g.osc_pixels);
                        recordGpuEvent(ev);
                    }

                    // Channel 7a: render_nan_or_flicker
                    const uint32_t total_nan = s1.cap.nan_inf_count + s1.stats.nan_inf_count + g.depth_nan_count;
                    const double npix_f = static_cast<double>(gpu_opts.width) * gpu_opts.height * 255.0;
                    const double y0 = static_cast<double>(g.luma0_sum) / npix_f;
                    const double y1 = static_cast<double>(g.luma1_sum) / npix_f;
                    const double y2 = static_cast<double>(g.luma2_sum) / npix_f;
                    const double d_luma = std::fabs(y1 - 0.5 * (y0 + y2));
                    const double d_nbr  = std::fabs(y0 - y2);
                    const bool is_flicker = !is_cam_cut && (
                        (d_luma > th.flicker_luma_delta && d_nbr < th.flicker_neighbor_tol) ||
                        (g.flicker_pixels >= (gpu_opts.width * gpu_opts.height) / 25u && d_nbr < th.flicker_neighbor_tol));
                    if (total_nan > 0u || is_flicker) {
                        ScanAnomalyEvent ev{};
                        ev.channel        = "render_nan_or_flicker";
                        ev.sub_kind       = (total_nan > 0u) ? "render_nan_inf" : "luma_flicker_1frame";
                        ev.tick           = a;
                        ev.nan_count      = total_nan;
                        ev.luma_delta     = d_luma;
                        if (g.flicker_pixels > 0u && g.flick_max_x >= g.flick_min_x) {
                            ev.has_bbox   = true;
                            ev.pixel_bbox = {g.flick_min_x, g.flick_min_y,
                                             g.flick_max_x - g.flick_min_x + 1u,
                                             g.flick_max_y - g.flick_min_y + 1u};
                        }
                        ev.severity_score = (total_nan > 0u) ? (500.0 + total_nan) : (100.0 * d_luma);
                        recordGpuEvent(ev);
                    }

                    // Channel 7b: skin_vertex_explosion
                    for (const auto& [mid, curr_v] : s1.skin_verts) {
                        auto pit = s0.skin_verts.find(mid);
                        if (pit == s0.skin_verts.end()) continue;
                        const auto& edges = skin_ref_edges[mid];
                        const GpuSkinSummaryHost sk = radar.reduceSkinVerts(pit->second, curr_v, edges);
                        const double max_delta_m = static_cast<double>(sk.max_delta_um) * 1e-6;
                        const double max_stretch = static_cast<double>(sk.max_stretch_milli) * 1e-3;
                        if (sk.nan_verts > 0u || max_delta_m > th.skin_max_delta_m || max_stretch > th.skin_max_stretch_ratio) {
                            ScanAnomalyEvent ev{};
                            ev.channel          = "skin_vertex_explosion";
                            ev.sub_kind         = (sk.nan_verts > 0u) ? "skin_nan_vertex" : "vertex_stretch_or_jump";
                            ev.tick             = a;
                            auto eit = s1.skin_mesh_entity.find(mid);
                            ev.entity_id        = (eit != s1.skin_mesh_entity.end()) ? eit->second : 0u;
                            ev.mesh_id          = mid;
                            ev.worst_vertex_idx = (max_stretch > th.skin_max_stretch_ratio)
                                ? (sk.packed_worst_stretch & 0xFFFFu) : (sk.packed_worst_delta & 0xFFFFu);
                            ev.stretch_ratio    = max_stretch;
                            ev.delta_m          = max_delta_m;
                            ev.nan_count        = sk.nan_verts;
                            ev.has_bbox         = computeEntityBbox(s1.cap, ev.entity_id, ev.pixel_bbox);
                            ev.severity_score   = (sk.nan_verts > 0u) ? 800.0 : (max_stretch * 10.0 + max_delta_m * 10.0);
                            recordGpuEvent(ev);
                        }
                    }

                    // Also capture [t-1, t, t+1] visual clip for any Tier-A visual anomaly at tick `a`
                    if (io_clips.size() < 24u) {
                        for (const auto& ev : io_summary.anomalies) {
                            if (ev.tick == a && (ev.channel == "kinematics_snap" ||
                                                 ev.channel == "camera_snap" ||
                                                 ev.channel == "ui_layout_anomaly")) {
                                ScanVisualClip cl{};
                                cl.event     = ev;
                                cl.width     = gpu_opts.width;
                                cl.height    = gpu_opts.height;
                                cl.rgba_prev = s0.cap.rgb_rgba8;
                                cl.rgba_curr = s1.cap.rgb_rgba8;
                                cl.rgba_next = s2.cap.rgb_rgba8;
                                if (!cl.event.has_bbox && cl.event.entity_id != 0u) {
                                    cl.event.has_bbox = computeEntityBbox(s1.cap, cl.event.entity_id, cl.event.pixel_bbox);
                                }
                                io_clips.push_back(std::move(cl));
                                break;
                            }
                        }
                    }
                }
                // Evict ticks < a from cache to keep RAM tiny
                for (auto it = cache.begin(); it != cache.end(); ) {
                    if (it->first < a) it = cache.erase(it);
                    else ++it;
                }
            }
        }
        if (tick >= last_needed) break;
    }

    io_summary.gpu_enabled         = true;
    io_summary.gpu_device_name     = dev.device_name();
    io_summary.vulkan_val_errors   = dev.validation_error_count();
    io_summary.vulkan_val_warnings = dev.validation_warning_count();

    radar.shutdown();
    renderer.shutdown();
    dev.shutdown();

    // Select diverse top-6 clips (at most 1 highest-severity clip per distinct channel first,
    // then fill any remaining slots by severity) so all anomaly classes appear on the 6-slot sheet.
    if (io_clips.size() > 6u) {
        std::vector<ScanVisualClip> selected;
        selected.reserve(6u);
        std::vector<bool> used(io_clips.size(), false);
        static const char* kChanOrder[] = {
            "kinematics_snap", "ui_layout_anomaly", "audio_pcm_anomaly",
            "z_fighting", "skin_vertex_explosion", "render_nan_or_flicker", "camera_snap"
        };
        for (const char* ch : kChanOrder) {
            if (selected.size() >= 6u) break;
            size_t best = io_clips.size();
            for (size_t i = 0u; i < io_clips.size(); ++i) {
                if (used[i] || io_clips[i].event.channel != ch) continue;
                if (best == io_clips.size() || io_clips[i].event.severity_score > io_clips[best].event.severity_score) {
                    best = i;
                }
            }
            if (best < io_clips.size()) {
                used[best] = true;
                selected.push_back(std::move(io_clips[best]));
            }
        }
        for (size_t i = 0u; i < io_clips.size() && selected.size() < 6u; ++i) {
            if (!used[i]) selected.push_back(std::move(io_clips[i]));
        }
        io_clips = std::move(selected);
    }

    compressTopKPerChannel(io_summary, io_summary.top_k);
    const auto t1 = Clock::now();
    io_summary.tier_b_elapsed_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
    io_summary.total_elapsed_ms  = io_summary.tier_a_elapsed_ms + io_summary.tier_b_elapsed_ms;
    return true;
}

#endif // AE_CLI_HAS_GFX_INSPECT

} // namespace ae::verify
