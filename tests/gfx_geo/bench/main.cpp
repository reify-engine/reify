#include "ae/gfx/rhi.hpp"
#include "ae/gfx/rhi_metal_abi.hpp"
#include "ae/gfx/rhi_vulkan.hpp"
#include "ae/gfx/scene.hpp"
#include "ae/shade/hot_reload.hpp"
#include "ae/hud/sdf_hud.hpp"

#include <png.h>
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <numeric>
#include <sstream>
#include <unordered_set>
#include <vector>

using namespace ae::gfx;
using namespace ae::shade;
using namespace ae::hud;

namespace {

#define VK_OK(expr) do { \
    VkResult _r = (expr); \
    if (_r != VK_SUCCESS) { \
        std::fprintf(stderr, "[bench] Vulkan error %d at %s:%d: %s\n", (int)_r, __FILE__, __LINE__, #expr); \
        std::exit(1); \
    } \
} while (0)

constexpr float PI = 3.14159265358979323846f;

bool write_png_rgba8(const std::string& path, uint32_t w, uint32_t h, const uint8_t* rgba) {
    FILE* fp = std::fopen(path.c_str(), "wb");
    if (!fp) return false;
    png_structp png = png_create_write_struct(PNG_LIBPNG_VER_STRING, nullptr, nullptr, nullptr);
    png_infop info = png_create_info_struct(png);
    if (setjmp(png_jmpbuf(png))) {
        png_destroy_write_struct(&png, &info);
        std::fclose(fp);
        return false;
    }
    png_init_io(png, fp);
    png_set_IHDR(png, info, w, h, 8, PNG_COLOR_TYPE_RGBA, PNG_INTERLACE_NONE,
                 PNG_COMPRESSION_TYPE_DEFAULT, PNG_FILTER_TYPE_DEFAULT);
    png_write_info(png, info);
    std::vector<png_bytep> rows(h);
    for (uint32_t y = 0; y < h; ++y) {
        rows[y] = const_cast<png_bytep>(rgba + static_cast<size_t>(y) * w * 4);
    }
    png_write_image(png, rows.data());
    png_write_end(png, nullptr);
    png_destroy_write_struct(&png, &info);
    std::fclose(fp);
    return true;
}

std::string read_text_file(const std::string& path) {
    std::ifstream ifs(path);
    if (!ifs) {
        std::fprintf(stderr, "[bench] Cannot open file: %s\n", path.c_str());
        std::exit(1);
    }
    std::ostringstream oss;
    oss << ifs.rdbuf();
    return oss.str();
}

// 4x4 matrix inverse (Gauss-Jordan, deterministic)
Mat4 mat4_invert(const Mat4& in) {
    double a[4][8]{};
    for (int r = 0; r < 4; ++r) {
        for (int c = 0; c < 4; ++c) a[r][c] = in.m[c * 4 + r];
        a[r][4 + r] = 1.0;
    }
    for (int col = 0; col < 4; ++col) {
        int piv = col;
        for (int r = col + 1; r < 4; ++r) {
            if (std::fabs(a[r][col]) > std::fabs(a[piv][col])) piv = r;
        }
        for (int k = 0; k < 8; ++k) std::swap(a[col][k], a[piv][k]);
        double div = a[col][col];
        for (int k = 0; k < 8; ++k) a[col][k] /= div;
        for (int r = 0; r < 4; ++r) {
            if (r == col) continue;
            double f = a[r][col];
            for (int k = 0; k < 8; ++k) a[r][k] -= f * a[col][k];
        }
    }
    Mat4 out{};
    for (int r = 0; r < 4; ++r)
        for (int c = 0; c < 4; ++c)
            out.m[c * 4 + r] = static_cast<float>(a[r][4 + c]);
    return out;
}

uint32_t prev_pow2(uint32_t v) {
    uint32_t p = 1;
    while ((p << 1) <= v) p <<= 1;
    return p;
}

uint32_t calc_mip_count(uint32_t w, uint32_t h) {
    uint32_t m = 1;
    while (w > 1 || h > 1) {
        w = std::max(1u, w >> 1);
        h = std::max(1u, h >> 1);
        ++m;
    }
    return m;
}

double percentile(std::vector<double> vals, double p) {
    if (vals.empty()) return 0.0;
    std::sort(vals.begin(), vals.end());
    double idx = p * static_cast<double>(vals.size() - 1);
    size_t lo = static_cast<size_t>(std::floor(idx));
    size_t hi = std::min(vals.size() - 1, lo + 1);
    double f = idx - static_cast<double>(lo);
    return vals[lo] * (1.0 - f) + vals[hi] * f;
}

double mean_of(const std::vector<double>& v) {
    if (v.empty()) return 0.0;
    return std::accumulate(v.begin(), v.end(), 0.0) / static_cast<double>(v.size());
}

void fill_frame_ubo(GpuFrameUbo& ubo, uint32_t w, uint32_t h, uint32_t hiz_w, uint32_t hiz_h, uint32_t hiz_mips,
                    uint32_t inst_cnt, uint32_t frame_idx, float cam_angle, float time_s,
                    const Mat4& prev_view, const Mat4& prev_proj, bool enable_hiz) {
    float aspect = static_cast<float>(w) / static_cast<float>(h);
    float zn = 0.25f, zf = 260.0f;
    // Hero sanctuary corridor framing: clear sightline to wet basalt floor, central monolith & braziers,
    // framed by flanking fluted columns & inner bastion occluders hiding the outer 16M+ tri fortress!
    Vec3 eye{std::sin(cam_angle) * 21.5f, 8.6f, std::cos(cam_angle) * 21.5f};
    Vec3 target{0.0f, 3.8f, 0.0f};
    Mat4 view = mat4_look_at(eye, target, {0, 1, 0});
    Mat4 proj = mat4_perspective_vk_revz(52.0f * PI / 180.0f, aspect, zn, zf);
    Mat4 vp   = mat4_mul(proj, view);
    Mat4 inv_vp = mat4_invert(vp);

    std::memcpy(ubo.view, view.m, sizeof(view.m));
    std::memcpy(ubo.proj, proj.m, sizeof(proj.m));
    std::memcpy(ubo.view_proj, vp.m, sizeof(vp.m));
    std::memcpy(ubo.prev_view, prev_view.m, sizeof(prev_view.m));
    std::memcpy(ubo.prev_proj, prev_proj.m, sizeof(prev_proj.m));
    std::memcpy(ubo.inv_view_proj, inv_vp.m, sizeof(inv_vp.m));
    extract_frustum_planes_revz(vp, ubo.frustum);

    ubo.cam_pos[0] = eye.x; ubo.cam_pos[1] = eye.y; ubo.cam_pos[2] = eye.z; ubo.cam_pos[3] = time_s;
    Vec3 sdir = norm3({-0.35f, 0.42f, -0.84f});
    ubo.sun_dir[0] = sdir.x; ubo.sun_dir[1] = sdir.y; ubo.sun_dir[2] = sdir.z; ubo.sun_dir[3] = 2.6f;
    ubo.sun_color[0] = 0.78f; ubo.sun_color[1] = 0.82f; ubo.sun_color[2] = 1.00f; ubo.sun_color[3] = 1.0f;

    ubo.width = w;
    ubo.height = h;
    ubo.instance_count = inst_cnt;
    ubo.light_count = MAX_LIGHTS;
    ubo.hiz_width = hiz_w;
    ubo.hiz_height = hiz_h;
    ubo.hiz_mips = hiz_mips;
    ubo.frame_index = frame_idx;
    ubo.enable_cone_cull = 1u;
    ubo.enable_hiz_cull = enable_hiz ? 1u : 0u;
    ubo.pass_index = 0u;
    ubo.debug_mode = 0u;
    ubo.z_near = zn;
    ubo.z_far = zf;
    ubo.p00 = proj.m[0];
    ubo.p11 = -proj.m[5];
}

// Descriptor helpers
VkDescriptorSetLayout make_dsl(VkDevice dev, const std::vector<VkDescriptorSetLayoutBinding>& bindings) {
    VkDescriptorSetLayoutCreateInfo ci{};
    ci.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO;
    ci.bindingCount = static_cast<uint32_t>(bindings.size());
    ci.pBindings = bindings.data();
    VkDescriptorSetLayout dsl = VK_NULL_HANDLE;
    VK_OK(vkCreateDescriptorSetLayout(dev, &ci, nullptr, &dsl));
    return dsl;
}

VkPipelineLayout make_pipe_layout(VkDevice dev, VkDescriptorSetLayout dsl, uint32_t pc_bytes = 0, VkShaderStageFlags pc_stages = 0) {
    VkPushConstantRange pcr{pc_stages, 0, pc_bytes};
    VkPipelineLayoutCreateInfo ci{};
    ci.sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO;
    ci.setLayoutCount = 1;
    ci.pSetLayouts = &dsl;
    if (pc_bytes > 0) {
        ci.pushConstantRangeCount = 1;
        ci.pPushConstantRanges = &pcr;
    }
    VkPipelineLayout pl = VK_NULL_HANDLE;
    VK_OK(vkCreatePipelineLayout(dev, &ci, nullptr, &pl));
    return pl;
}

VkPipeline make_compute_pipe(VulkanBackend& vk, VkPipelineLayout layout, const std::string& spv_name) {
    VkShaderModule mod = vk.load_spv_file(std::string(AE_SHADER_SPV_DIR) + "/" + spv_name);
    VkComputePipelineCreateInfo ci{};
    ci.sType = VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO;
    ci.stage.sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
    ci.stage.stage = VK_SHADER_STAGE_COMPUTE_BIT;
    ci.stage.module = mod;
    ci.stage.pName = "main";
    ci.layout = layout;
    VkPipeline p = VK_NULL_HANDLE;
    VK_OK(vkCreateComputePipelines(vk.device(), vk.pipe_cache(), 1, &ci, nullptr, &p));
    vkDestroyShaderModule(vk.device(), mod, nullptr);
    return p;
}

VkDescriptorPool make_desc_pool(VkDevice dev, uint32_t max_sets) {
    VkDescriptorPoolSize sizes[] = {
        {VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER,         64},
        {VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,         256},
        {VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 128},
        {VK_DESCRIPTOR_TYPE_STORAGE_IMAGE,          128},
    };
    VkDescriptorPoolCreateInfo ci{};
    ci.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO;
    ci.maxSets = max_sets;
    ci.poolSizeCount = static_cast<uint32_t>(std::size(sizes));
    ci.pPoolSizes = sizes;
    VkDescriptorPool pool = VK_NULL_HANDLE;
    VK_OK(vkCreateDescriptorPool(dev, &ci, nullptr, &pool));
    return pool;
}

VkDescriptorSet alloc_ds(VkDevice dev, VkDescriptorPool pool, VkDescriptorSetLayout dsl) {
    VkDescriptorSetAllocateInfo ai{};
    ai.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO;
    ai.descriptorPool = pool;
    ai.descriptorSetCount = 1;
    ai.pSetLayouts = &dsl;
    VkDescriptorSet ds = VK_NULL_HANDLE;
    VK_OK(vkAllocateDescriptorSets(dev, &ai, &ds));
    return ds;
}

void write_buf_ds(VkDevice dev, VkDescriptorSet ds, uint32_t binding, VkDescriptorType type, VkBuffer buf) {
    VkDescriptorBufferInfo bi{buf, 0, VK_WHOLE_SIZE};
    VkWriteDescriptorSet w{};
    w.sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
    w.dstSet = ds;
    w.dstBinding = binding;
    w.descriptorCount = 1;
    w.descriptorType = type;
    w.pBufferInfo = &bi;
    vkUpdateDescriptorSets(dev, 1, &w, 0, nullptr);
}

void write_img_ds(VkDevice dev, VkDescriptorSet ds, uint32_t binding, VkDescriptorType type,
                  VkImageView view, VkImageLayout layout, VkSampler sampler = VK_NULL_HANDLE) {
    VkDescriptorImageInfo ii{sampler, view, layout};
    VkWriteDescriptorSet w{};
    w.sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
    w.dstSet = ds;
    w.dstBinding = binding;
    w.descriptorCount = 1;
    w.descriptorType = type;
    w.pImageInfo = &ii;
    vkUpdateDescriptorSets(dev, 1, &w, 0, nullptr);
}

struct PipelineBenchResult {
    std::string mode;
    uint32_t width = 0, height = 0, frames = 0;
    uint32_t cpu_draw_calls = 0;
    double   cpu_record_avg_ms = 0.0;
    double   gpu_total_avg_ms = 0.0;
    double   gpu_total_median_ms = 0.0;
    double   gpu_total_p99_ms = 0.0;
    double   gpu_median_fps = 0.0;
    std::vector<PassTiming> passes_avg;
    GpuCullStats last_stats{};
    double   frustum_cull_pct = 0.0;
    double   cone_cull_pct = 0.0;
    double   hiz_cull_pct = 0.0;
    double   total_cull_pct = 0.0;
    VramBreakdown vram{};
    ObservationFrame obs{};
    HudValidationReport hud_val{};
    std::vector<uint8_t> final_rgba;
    std::vector<uint8_t> debug_rgba;
};

struct HotReloadBenchResult {
    uint32_t cold_samples = 0;
    uint32_t warm_samples = 0;
    double cold_compile_median_ms = 0.0;
    double cold_analyze_median_ms = 0.0;
    double cold_pso_median_ms = 0.0;
    double cold_rerender_median_ms = 0.0;
    double cold_e2e_median_ms = 0.0;
    double cold_e2e_p95_ms = 0.0;
    double warm_e2e_median_ms = 0.0;
    double warm_e2e_p95_ms = 0.0;
    bool   invalid_shader_rollback_ok = false;
    std::string before_sha256;
    std::string after_sha256;
    uint32_t after_nan_inf = 0;
    SpirvStaticMetrics last_spirv_metrics{};
};

struct DeterminismResult {
    uint32_t runs_1080p = 0;
    uint32_t runs_4k = 0;
    bool     bit_identical_1080p = false;
    bool     bit_identical_4k = false;
    bool     visbuf_identical_1080p = false;
    bool     object_id_identical_1080p = false;
    bool     depth_identical_1080p = false;
    std::string ref_frame_sha256_1080p;
    std::string ref_visbuf_sha256_1080p;
    std::string ref_objid_sha256_1080p;
    std::string ref_depth_sha256_1080p;
    std::string ref_frame_sha256_4k;
};

// =========================================================================
// Runner 1: Traditional & W1B G-Buffer Meshlet Pipelines (isolated VRAM)
// =========================================================================
PipelineBenchResult run_gbuffer_pipeline(
    VulkanDevice& dev, const SceneData& scene, const std::vector<GpuLight>& lights,
    bool use_meshlet, uint32_t w, uint32_t h, uint32_t frames) {

    auto& vk = dev.native();
    VkDevice d = vk.device();
    PipelineBenchResult res{};
    res.mode = use_meshlet ? "w1b_meshlet_gbuf" : "trad_gbuf";
    res.width = w; res.height = h; res.frames = frames;

    const auto& pk = scene.pack_w1b;

    // Geometry buffers (bucket 0)
    auto b_verts = vk.create_buffer({"verts", scene.vertices.size() * sizeof(GpuVertex),
                                     BufferUsage::Vertex | BufferUsage::Storage | BufferUsage::TransferDst, MemoryHint::DeviceLocal}, 0);
    auto b_idx   = vk.create_buffer({"indices", scene.indices.size() * sizeof(uint32_t),
                                     BufferUsage::Index | BufferUsage::TransferDst, MemoryHint::DeviceLocal}, 0);
    auto b_inst  = vk.create_buffer({"instances", pk.instances.size() * sizeof(GpuInstance),
                                     BufferUsage::Storage | BufferUsage::TransferDst, MemoryHint::DeviceLocal}, 0);
    auto b_lights= vk.create_buffer({"lights", lights.size() * sizeof(GpuLight),
                                     BufferUsage::Storage | BufferUsage::TransferDst, MemoryHint::DeviceLocal}, 0);
    vk.upload_buffer(b_verts, scene.vertices.data(), scene.vertices.size() * sizeof(GpuVertex));
    vk.upload_buffer(b_idx, scene.indices.data(), scene.indices.size() * sizeof(uint32_t));
    vk.upload_buffer(b_inst, pk.instances.data(), pk.instances.size() * sizeof(GpuInstance));
    vk.upload_buffer(b_lights, lights.data(), lights.size() * sizeof(GpuLight));

    BufferHandle b_ml{}, b_mlv{}, b_mlt{}, b_tasks{}, b_indir{};
    if (use_meshlet) {
        b_ml  = vk.create_buffer({"w1b_ml", pk.meshlets.size() * sizeof(GpuMeshlet), BufferUsage::Storage | BufferUsage::TransferDst, MemoryHint::DeviceLocal}, 0);
        b_mlv = vk.create_buffer({"w1b_mlv", pk.meshlet_verts.size() * sizeof(uint32_t), BufferUsage::Storage | BufferUsage::TransferDst, MemoryHint::DeviceLocal}, 0);
        b_mlt = vk.create_buffer({"w1b_mlt", pk.meshlet_tris_packed.size() * sizeof(uint32_t), BufferUsage::Storage | BufferUsage::TransferDst, MemoryHint::DeviceLocal}, 0);
        vk.upload_buffer(b_ml, pk.meshlets.data(), pk.meshlets.size() * sizeof(GpuMeshlet));
        vk.upload_buffer(b_mlv, pk.meshlet_verts.data(), pk.meshlet_verts.size() * sizeof(uint32_t));
        vk.upload_buffer(b_mlt, pk.meshlet_tris_packed.data(), pk.meshlet_tris_packed.size() * sizeof(uint32_t));

        uint32_t max_tasks = static_cast<uint32_t>((pk.total_instanced_meshlets / 32) + pk.instances.size() + 64);
        b_tasks = vk.create_buffer({"tasks", max_tasks * sizeof(GpuTaskWorkItem), BufferUsage::Storage, MemoryHint::DeviceLocal}, 0);
        b_indir = vk.create_buffer({"indir", 16, BufferUsage::Storage | BufferUsage::Indirect | BufferUsage::TransferDst, MemoryHint::DeviceLocal}, 0);
    }

    auto b_ubo   = vk.create_buffer({"ubo", sizeof(GpuFrameUbo), BufferUsage::Uniform, MemoryHint::HostShared}, 4);
    auto b_stats = vk.create_buffer({"stats", sizeof(GpuCullStats), BufferUsage::Storage | BufferUsage::TransferDst | BufferUsage::TransferSrc, MemoryHint::DeviceLocal}, 4);

    // 5-MRT W1B-style G-Buffer targets (bucket 1)
    auto t_wpd  = vk.create_texture({"g_wpd", Format::RGBA32Float, w, h, 1, 1, TextureUsage::ColorTarget | TextureUsage::Sampled}, 1);
    auto t_nrm  = vk.create_texture({"g_nrm", Format::RGBA16Float, w, h, 1, 1, TextureUsage::ColorTarget | TextureUsage::Sampled}, 1);
    auto t_alb  = vk.create_texture({"g_alb", Format::RGBA16Float, w, h, 1, 1, TextureUsage::ColorTarget | TextureUsage::Sampled}, 1);
    auto t_emi  = vk.create_texture({"g_emi", Format::RGBA16Float, w, h, 1, 1, TextureUsage::ColorTarget | TextureUsage::Sampled}, 1);
    auto t_oid  = vk.create_texture({"g_oid", Format::R32Uint, w, h, 1, 1, TextureUsage::ColorTarget | TextureUsage::TransferSrc}, 1);
    auto t_dep  = vk.create_texture({"g_dep", Format::D32Float, w, h, 1, 1, TextureUsage::DepthTarget | TextureUsage::TransferSrc}, 1);
    auto t_out  = vk.create_texture({"out_rgba", Format::RGBA8Unorm, w, h, 1, 1, TextureUsage::Storage | TextureUsage::TransferSrc}, 1);

    res.vram = vk.vram_breakdown();

    // RenderPass for 5-MRT G-Buffer
    VkAttachmentDescription atts[6]{};
    VkFormat fmts[6] = {VK_FORMAT_R32G32B32A32_SFLOAT, VK_FORMAT_R16G16B16A16_SFLOAT,
                        VK_FORMAT_R16G16B16A16_SFLOAT, VK_FORMAT_R16G16B16A16_SFLOAT,
                        VK_FORMAT_R32_UINT, VK_FORMAT_D32_SFLOAT};
    for (int i = 0; i < 5; ++i) {
        atts[i].format = fmts[i];
        atts[i].samples = VK_SAMPLE_COUNT_1_BIT;
        atts[i].loadOp = VK_ATTACHMENT_LOAD_OP_CLEAR;
        atts[i].storeOp = VK_ATTACHMENT_STORE_OP_STORE;
        atts[i].initialLayout = VK_IMAGE_LAYOUT_UNDEFINED;
        atts[i].finalLayout = (i < 4) ? VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL : VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL;
    }
    atts[5].format = VK_FORMAT_D32_SFLOAT;
    atts[5].samples = VK_SAMPLE_COUNT_1_BIT;
    atts[5].loadOp = VK_ATTACHMENT_LOAD_OP_CLEAR;
    atts[5].storeOp = VK_ATTACHMENT_STORE_OP_STORE;
    atts[5].initialLayout = VK_IMAGE_LAYOUT_UNDEFINED;
    atts[5].finalLayout = VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL;

    VkAttachmentReference crefs[5] = {{0, VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL},
                                      {1, VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL},
                                      {2, VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL},
                                      {3, VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL},
                                      {4, VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL}};
    VkAttachmentReference dref{5, VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL};

    VkSubpassDescription sub{};
    sub.pipelineBindPoint = VK_PIPELINE_BIND_POINT_GRAPHICS;
    sub.colorAttachmentCount = 5;
    sub.pColorAttachments = crefs;
    sub.pDepthStencilAttachment = &dref;

    VkRenderPassCreateInfo rpci{};
    rpci.sType = VK_STRUCTURE_TYPE_RENDER_PASS_CREATE_INFO;
    rpci.attachmentCount = 6;
    rpci.pAttachments = atts;
    rpci.subpassCount = 1;
    rpci.pSubpasses = &sub;
    VkRenderPass rp = VK_NULL_HANDLE;
    VK_OK(vkCreateRenderPass(d, &rpci, nullptr, &rp));

    VkImageView fb_views[6] = {
        vk.get_texture(t_wpd).view, vk.get_texture(t_nrm).view,
        vk.get_texture(t_alb).view, vk.get_texture(t_emi).view,
        vk.get_texture(t_oid).view, vk.get_texture(t_dep).view,
    };
    VkFramebufferCreateInfo fbci{};
    fbci.sType = VK_STRUCTURE_TYPE_FRAMEBUFFER_CREATE_INFO;
    fbci.renderPass = rp;
    fbci.attachmentCount = 6;
    fbci.pAttachments = fb_views;
    fbci.width = w; fbci.height = h; fbci.layers = 1;
    VkFramebuffer fb = VK_NULL_HANDLE;
    VK_OK(vkCreateFramebuffer(d, &fbci, nullptr, &fb));

    VkDescriptorPool pool = make_desc_pool(d, 16);

    // Descriptor layouts & pipelines
    VkDescriptorSetLayout dsl_cull = make_dsl(d, {
        {0, VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
        {1, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
        {2, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
        {3, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
        {4, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
    });
    VkPipelineLayout pl_cull = make_pipe_layout(d, dsl_cull);
    VkPipeline pipe_cull = make_compute_pipe(vk, pl_cull, "cull_instances.comp.spv");

    VkDescriptorSetLayout dsl_geom = use_meshlet
        ? make_dsl(d, {
            {0, VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, 1, VK_SHADER_STAGE_TASK_BIT_EXT | VK_SHADER_STAGE_MESH_BIT_EXT | VK_SHADER_STAGE_FRAGMENT_BIT, nullptr},
            {1, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, VK_SHADER_STAGE_TASK_BIT_EXT | VK_SHADER_STAGE_MESH_BIT_EXT, nullptr},
            {2, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, VK_SHADER_STAGE_TASK_BIT_EXT, nullptr},
            {3, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, VK_SHADER_STAGE_TASK_BIT_EXT | VK_SHADER_STAGE_MESH_BIT_EXT, nullptr},
            {4, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, VK_SHADER_STAGE_MESH_BIT_EXT, nullptr},
            {5, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, VK_SHADER_STAGE_MESH_BIT_EXT, nullptr},
            {6, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, VK_SHADER_STAGE_MESH_BIT_EXT, nullptr},
            {7, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, VK_SHADER_STAGE_TASK_BIT_EXT, nullptr},
        })
        : make_dsl(d, {
            {0, VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, 1, VK_SHADER_STAGE_VERTEX_BIT | VK_SHADER_STAGE_FRAGMENT_BIT, nullptr},
            {1, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, VK_SHADER_STAGE_VERTEX_BIT, nullptr},
        });
    VkPipelineLayout pl_geom = use_meshlet
        ? make_pipe_layout(d, dsl_geom)
        : make_pipe_layout(d, dsl_geom, sizeof(uint32_t), VK_SHADER_STAGE_VERTEX_BIT);

    VkPipeline pipe_geom = VK_NULL_HANDLE;
    {
        std::vector<VkPipelineShaderStageCreateInfo> stages;
        VkShaderModule m0 = VK_NULL_HANDLE, m1 = VK_NULL_HANDLE, m2 = VK_NULL_HANDLE;
        if (use_meshlet) {
            m0 = vk.load_spv_file(std::string(AE_SHADER_SPV_DIR) + "/mesh_gbuf.task.spv");
            m1 = vk.load_spv_file(std::string(AE_SHADER_SPV_DIR) + "/mesh_gbuf.mesh.spv");
            m2 = vk.load_spv_file(std::string(AE_SHADER_SPV_DIR) + "/gbuffer.frag.spv");
            stages.push_back({VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO, nullptr, 0, VK_SHADER_STAGE_TASK_BIT_EXT, m0, "main", nullptr});
            stages.push_back({VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO, nullptr, 0, VK_SHADER_STAGE_MESH_BIT_EXT, m1, "main", nullptr});
            stages.push_back({VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO, nullptr, 0, VK_SHADER_STAGE_FRAGMENT_BIT, m2, "main", nullptr});
        } else {
            m0 = vk.load_spv_file(std::string(AE_SHADER_SPV_DIR) + "/trad.vert.spv");
            m1 = vk.load_spv_file(std::string(AE_SHADER_SPV_DIR) + "/gbuffer.frag.spv");
            stages.push_back({VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO, nullptr, 0, VK_SHADER_STAGE_VERTEX_BIT, m0, "main", nullptr});
            stages.push_back({VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO, nullptr, 0, VK_SHADER_STAGE_FRAGMENT_BIT, m1, "main", nullptr});
        }

        VkVertexInputBindingDescription vbind{0, sizeof(GpuVertex), VK_VERTEX_INPUT_RATE_VERTEX};
        VkVertexInputAttributeDescription vattr[3] = {
            {0, 0, VK_FORMAT_R32G32B32A32_SFLOAT, 0},
            {1, 0, VK_FORMAT_R32G32B32A32_SFLOAT, 16},
            {2, 0, VK_FORMAT_R32G32B32A32_SFLOAT, 32},
        };
        VkPipelineVertexInputStateCreateInfo vi{VK_STRUCTURE_TYPE_PIPELINE_VERTEX_INPUT_STATE_CREATE_INFO};
        if (!use_meshlet) {
            vi.vertexBindingDescriptionCount = 1; vi.pVertexBindingDescriptions = &vbind;
            vi.vertexAttributeDescriptionCount = 3; vi.pVertexAttributeDescriptions = vattr;
        }
        VkPipelineInputAssemblyStateCreateInfo ia{VK_STRUCTURE_TYPE_PIPELINE_INPUT_ASSEMBLY_STATE_CREATE_INFO};
        ia.topology = VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST;

        VkViewport vp{0, 0, static_cast<float>(w), static_cast<float>(h), 0.0f, 1.0f};
        VkRect2D sc{{0, 0}, {w, h}};
        VkPipelineViewportStateCreateInfo vps{VK_STRUCTURE_TYPE_PIPELINE_VIEWPORT_STATE_CREATE_INFO};
        vps.viewportCount = 1; vps.pViewports = &vp; vps.scissorCount = 1; vps.pScissors = &sc;

        VkPipelineRasterizationStateCreateInfo rs{VK_STRUCTURE_TYPE_PIPELINE_RASTERIZATION_STATE_CREATE_INFO};
        rs.polygonMode = VK_POLYGON_MODE_FILL;
        rs.cullMode = VK_CULL_MODE_BACK_BIT;
        rs.frontFace = VK_FRONT_FACE_COUNTER_CLOCKWISE;
        rs.lineWidth = 1.0f;

        VkPipelineMultisampleStateCreateInfo ms{VK_STRUCTURE_TYPE_PIPELINE_MULTISAMPLE_STATE_CREATE_INFO};
        ms.rasterizationSamples = VK_SAMPLE_COUNT_1_BIT;

        VkPipelineDepthStencilStateCreateInfo ds{VK_STRUCTURE_TYPE_PIPELINE_DEPTH_STENCIL_STATE_CREATE_INFO};
        ds.depthTestEnable = VK_TRUE;
        ds.depthWriteEnable = VK_TRUE;
        ds.depthCompareOp = VK_COMPARE_OP_GREATER_OR_EQUAL; // Reversed-Z!

        VkPipelineColorBlendAttachmentState cba[5]{};
        for (auto& a : cba) a.colorWriteMask = 0xF;
        VkPipelineColorBlendStateCreateInfo cb{VK_STRUCTURE_TYPE_PIPELINE_COLOR_BLEND_STATE_CREATE_INFO};
        cb.attachmentCount = 5; cb.pAttachments = cba;

        VkGraphicsPipelineCreateInfo gpci{VK_STRUCTURE_TYPE_GRAPHICS_PIPELINE_CREATE_INFO};
        gpci.stageCount = static_cast<uint32_t>(stages.size());
        gpci.pStages = stages.data();
        gpci.pVertexInputState = use_meshlet ? nullptr : &vi;
        gpci.pInputAssemblyState = use_meshlet ? nullptr : &ia;
        gpci.pViewportState = &vps;
        gpci.pRasterizationState = &rs;
        gpci.pMultisampleState = &ms;
        gpci.pDepthStencilState = &ds;
        gpci.pColorBlendState = &cb;
        gpci.layout = pl_geom;
        gpci.renderPass = rp;
        VK_OK(vkCreateGraphicsPipelines(d, vk.pipe_cache(), 1, &gpci, nullptr, &pipe_geom));
        if (m0) vkDestroyShaderModule(d, m0, nullptr);
        if (m1) vkDestroyShaderModule(d, m1, nullptr);
        if (m2) vkDestroyShaderModule(d, m2, nullptr);
    }

    VkDescriptorSetLayout dsl_light = make_dsl(d, {
        {0, VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
        {1, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
        {2, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
        {3, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
        {4, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
        {5, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
        {6, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
        {7, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
    });
    VkPipelineLayout pl_light = make_pipe_layout(d, dsl_light);
    VkPipeline pipe_light = make_compute_pipe(vk, pl_light, "deferred_light.comp.spv");

    VkDescriptorSet ds_cull = alloc_ds(d, pool, dsl_cull);
    VkDescriptorSet ds_geom = alloc_ds(d, pool, dsl_geom);
    VkDescriptorSet ds_light = alloc_ds(d, pool, dsl_light);

    if (use_meshlet) {
        write_buf_ds(d, ds_cull, 0, VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, vk.get_buffer(b_ubo).buf);
        write_buf_ds(d, ds_cull, 1, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, vk.get_buffer(b_inst).buf);
        write_buf_ds(d, ds_cull, 2, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, vk.get_buffer(b_tasks).buf);
        write_buf_ds(d, ds_cull, 3, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, vk.get_buffer(b_indir).buf);
        write_buf_ds(d, ds_cull, 4, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, vk.get_buffer(b_stats).buf);

        write_buf_ds(d, ds_geom, 0, VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, vk.get_buffer(b_ubo).buf);
        write_buf_ds(d, ds_geom, 1, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, vk.get_buffer(b_inst).buf);
        write_buf_ds(d, ds_geom, 2, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, vk.get_buffer(b_tasks).buf);
        write_buf_ds(d, ds_geom, 3, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, vk.get_buffer(b_ml).buf);
        write_buf_ds(d, ds_geom, 4, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, vk.get_buffer(b_verts).buf);
        write_buf_ds(d, ds_geom, 5, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, vk.get_buffer(b_mlv).buf);
        write_buf_ds(d, ds_geom, 6, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, vk.get_buffer(b_mlt).buf);
        write_buf_ds(d, ds_geom, 7, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, vk.get_buffer(b_stats).buf);
    } else {
        write_buf_ds(d, ds_geom, 0, VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, vk.get_buffer(b_ubo).buf);
        write_buf_ds(d, ds_geom, 1, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, vk.get_buffer(b_inst).buf);
    }

    write_buf_ds(d, ds_light, 0, VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, vk.get_buffer(b_ubo).buf);
    write_buf_ds(d, ds_light, 1, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, vk.get_buffer(b_lights).buf);
    write_buf_ds(d, ds_light, 2, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, vk.get_buffer(b_stats).buf);
    write_img_ds(d, ds_light, 3, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, vk.get_texture(t_wpd).view, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL, vk.nearest_sampler());
    write_img_ds(d, ds_light, 4, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, vk.get_texture(t_nrm).view, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL, vk.nearest_sampler());
    write_img_ds(d, ds_light, 5, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, vk.get_texture(t_alb).view, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL, vk.nearest_sampler());
    write_img_ds(d, ds_light, 6, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, vk.get_texture(t_emi).view, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL, vk.nearest_sampler());
    write_img_ds(d, ds_light, 7, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, vk.get_texture(t_out).view, VK_IMAGE_LAYOUT_GENERAL);

    // Transition out image once
    {
        VkCommandBuffer c = vk.begin_one_shot();
        VulkanBackend::cmd_transition_image(c, vk.get_texture(t_out).img, VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_GENERAL,
                                            VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, 0, VK_ACCESS_SHADER_WRITE_BIT);
        vk.end_one_shot(c);
    }

    // Timestamp query pool: 0=start, 1=after_cull, 2=after_gbuf, 3=after_light
    VkQueryPoolCreateInfo qpci{VK_STRUCTURE_TYPE_QUERY_POOL_CREATE_INFO};
    qpci.queryType = VK_QUERY_TYPE_TIMESTAMP;
    qpci.queryCount = 4;
    VkQueryPool qp = VK_NULL_HANDLE;
    VK_OK(vkCreateQueryPool(d, &qpci, nullptr, &qp));

    VkCommandBufferAllocateInfo cbai{VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO};
    cbai.commandPool = vk.cmd_pool();
    cbai.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
    cbai.commandBufferCount = 1;
    VkCommandBuffer cmd = VK_NULL_HANDLE;
    VK_OK(vkAllocateCommandBuffers(d, &cbai, &cmd));

    VkFenceCreateInfo fci{VK_STRUCTURE_TYPE_FENCE_CREATE_INFO};
    VkFence fence = VK_NULL_HANDLE;
    VK_OK(vkCreateFence(d, &fci, nullptr, &fence));

    Mat4 id = mat4_identity();
    GpuFrameUbo ubo{};
    fill_frame_ubo(ubo, w, h, 1, 1, 1, scene.instance_count, 0, 0.14f, 1.5f, id, id, false);
    std::memcpy(vk.get_buffer(b_ubo).mapped, &ubo, sizeof(ubo));

    std::vector<double> t_cull, t_gbuf, t_light, t_tot, t_cpu;
    const uint32_t warmup = 5;
    for (uint32_t f = 0; f < warmup + frames; ++f) {
        VK_OK(vkResetCommandBuffer(cmd, 0));
        auto c0 = std::chrono::steady_clock::now();

        VkCommandBufferBeginInfo bi{VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO};
        bi.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
        VK_OK(vkBeginCommandBuffer(cmd, &bi));
        vkCmdResetQueryPool(cmd, qp, 0, 4);
        vkCmdFillBuffer(cmd, vk.get_buffer(b_stats).buf, 0, sizeof(GpuCullStats), 0);
        if (use_meshlet) {
            uint32_t init_cmd[3] = {0, 1, 1};
            vkCmdUpdateBuffer(cmd, vk.get_buffer(b_indir).buf, 0, sizeof(init_cmd), init_cmd);
        }
        VulkanBackend::cmd_buffer_barrier(cmd, vk.get_buffer(b_stats).buf,
                                          VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_TASK_SHADER_BIT_EXT,
                                          VK_ACCESS_TRANSFER_WRITE_BIT, VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT);
        vkCmdWriteTimestamp(cmd, VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT, qp, 0);

        if (use_meshlet) {
            vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pipe_cull);
            vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pl_cull, 0, 1, &ds_cull, 0, nullptr);
            vkCmdDispatch(cmd, (scene.instance_count + 63) / 64, 1, 1);
            VulkanBackend::cmd_buffer_barrier(cmd, vk.get_buffer(b_indir).buf,
                                              VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_PIPELINE_STAGE_DRAW_INDIRECT_BIT,
                                              VK_ACCESS_SHADER_WRITE_BIT, VK_ACCESS_INDIRECT_COMMAND_READ_BIT);
            VulkanBackend::cmd_buffer_barrier(cmd, vk.get_buffer(b_tasks).buf,
                                              VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_PIPELINE_STAGE_TASK_SHADER_BIT_EXT,
                                              VK_ACCESS_SHADER_WRITE_BIT, VK_ACCESS_SHADER_READ_BIT);
        }
        vkCmdWriteTimestamp(cmd, VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT, qp, 1);

        VkClearValue cvs[6]{};
        cvs[4].color.uint32[0] = 0xFFFFFFFFu;
        cvs[5].depthStencil = {0.0f, 0}; // Reversed-Z far = 0.0
        VkRenderPassBeginInfo rpbi{VK_STRUCTURE_TYPE_RENDER_PASS_BEGIN_INFO};
        rpbi.renderPass = rp; rpbi.framebuffer = fb;
        rpbi.renderArea = {{0, 0}, {w, h}};
        rpbi.clearValueCount = 6; rpbi.pClearValues = cvs;
        vkCmdBeginRenderPass(cmd, &rpbi, VK_SUBPASS_CONTENTS_INLINE);
        vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, pipe_geom);
        vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, pl_geom, 0, 1, &ds_geom, 0, nullptr);

        if (use_meshlet) {
            vk.pfn_draw_mesh_tasks_indirect()(cmd, vk.get_buffer(b_indir).buf, 0, 1, 12);
            res.cpu_draw_calls = 1;
        } else {
            VkBuffer vb = vk.get_buffer(b_verts).buf;
            VkDeviceSize off = 0;
            vkCmdBindVertexBuffers(cmd, 0, 1, &vb, &off);
            vkCmdBindIndexBuffer(cmd, vk.get_buffer(b_idx).buf, 0, VK_INDEX_TYPE_UINT32);
            for (uint32_t i = 0; i < scene.instance_count; ++i) {
                uint32_t aid = pk.instances[i].archetype_id;
                const auto& arch = scene.archetypes[aid];
                vkCmdPushConstants(cmd, pl_geom, VK_SHADER_STAGE_VERTEX_BIT, 0, sizeof(uint32_t), &i);
                vkCmdDrawIndexed(cmd, arch.index_count, 1, arch.index_offset, 0, 0);
            }
            res.cpu_draw_calls = scene.instance_count;
        }
        vkCmdEndRenderPass(cmd);
        vkCmdWriteTimestamp(cmd, VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT, qp, 2);

        // Deferred 128-light PBR compute
        vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pipe_light);
        vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pl_light, 0, 1, &ds_light, 0, nullptr);
        vkCmdDispatch(cmd, (w + 15) / 16, (h + 15) / 16, 1);
        vkCmdWriteTimestamp(cmd, VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT, qp, 3);
        VK_OK(vkEndCommandBuffer(cmd));

        auto c1 = std::chrono::steady_clock::now();

        VK_OK(vkResetFences(d, 1, &fence));
        VkSubmitInfo si{VK_STRUCTURE_TYPE_SUBMIT_INFO};
        si.commandBufferCount = 1; si.pCommandBuffers = &cmd;
        VK_OK(vkQueueSubmit(vk.queue(), 1, &si, fence));
        VK_OK(vkWaitForFences(d, 1, &fence, VK_TRUE, UINT64_MAX));

        if (f >= warmup) {
            uint64_t ts[4]{};
            VK_OK(vkGetQueryPoolResults(d, qp, 0, 4, sizeof(ts), ts, sizeof(uint64_t), VK_QUERY_RESULT_64_BIT | VK_QUERY_RESULT_WAIT_BIT));
            double scale = static_cast<double>(vk.caps().timestamp_period_ns) * 1e-6;
            t_cull.push_back((ts[1] - ts[0]) * scale);
            t_gbuf.push_back((ts[2] - ts[1]) * scale);
            t_light.push_back((ts[3] - ts[2]) * scale);
            t_tot.push_back((ts[3] - ts[0]) * scale);
            t_cpu.push_back(std::chrono::duration<double, std::milli>(c1 - c0).count());
        }
    }

    vk.readback_buffer(b_stats, &res.last_stats, sizeof(GpuCullStats));
    res.cpu_record_avg_ms = mean_of(t_cpu);
    res.gpu_total_avg_ms  = mean_of(t_tot);
    res.gpu_total_median_ms = percentile(t_tot, 0.5);
    res.gpu_total_p99_ms  = percentile(t_tot, 0.99);
    res.gpu_median_fps    = res.gpu_total_median_ms > 0 ? 1000.0 / res.gpu_total_median_ms : 0.0;
    res.passes_avg = {
        {"gpu_instance_cull", mean_of(t_cull)},
        {"gbuffer_geom_5mrt", mean_of(t_gbuf)},
        {"deferred_128light_pbr", mean_of(t_light)},
    };
    if (use_meshlet) {
        double tot_ml = static_cast<double>(pk.total_instanced_meshlets);
        res.frustum_cull_pct = 100.0 * res.last_stats.frustum_culled_meshlets / tot_ml;
        res.cone_cull_pct    = 100.0 * res.last_stats.cone_culled_meshlets / tot_ml;
        res.total_cull_pct   = res.frustum_cull_pct + res.cone_cull_pct;
    }

    res.final_rgba.resize(static_cast<size_t>(w) * h * 4);
    vk.readback_texture(t_out, res.final_rgba.data(), res.final_rgba.size(), VK_IMAGE_LAYOUT_GENERAL);
    res.obs.width = w; res.obs.height = h;
    res.obs.frame_sha256 = compute_sha256_hex(res.final_rgba.data(), res.final_rgba.size());
    res.obs.nan_inf_count = res.last_stats.nan_inf_count;
    res.obs.total_gpu_ms = res.gpu_total_median_ms;
    res.obs.vram = res.vram;

    // Cleanup all resources cleanly so next pipeline measures exact isolated VRAM
    vkDestroyFence(d, fence, nullptr);
    vkFreeCommandBuffers(d, vk.cmd_pool(), 1, &cmd);
    vkDestroyQueryPool(d, qp, nullptr);
    vkDestroyPipeline(d, pipe_light, nullptr); vkDestroyPipelineLayout(d, pl_light, nullptr); vkDestroyDescriptorSetLayout(d, dsl_light, nullptr);
    vkDestroyPipeline(d, pipe_geom, nullptr);  vkDestroyPipelineLayout(d, pl_geom, nullptr);  vkDestroyDescriptorSetLayout(d, dsl_geom, nullptr);
    vkDestroyPipeline(d, pipe_cull, nullptr);  vkDestroyPipelineLayout(d, pl_cull, nullptr);  vkDestroyDescriptorSetLayout(d, dsl_cull, nullptr);
    vkDestroyDescriptorPool(d, pool, nullptr);
    vkDestroyFramebuffer(d, fb, nullptr);
    vkDestroyRenderPass(d, rp, nullptr);
    vk.destroy_texture(t_wpd); vk.destroy_texture(t_nrm); vk.destroy_texture(t_alb);
    vk.destroy_texture(t_emi); vk.destroy_texture(t_oid); vk.destroy_texture(t_dep); vk.destroy_texture(t_out);
    vk.destroy_buffer(b_verts); vk.destroy_buffer(b_idx); vk.destroy_buffer(b_inst);
    vk.destroy_buffer(b_lights); vk.destroy_buffer(b_ubo); vk.destroy_buffer(b_stats);
    if (use_meshlet) {
        vk.destroy_buffer(b_ml); vk.destroy_buffer(b_mlv); vk.destroy_buffer(b_mlt);
        vk.destroy_buffer(b_tasks); vk.destroy_buffer(b_indir);
    }
    return res;
}

// =========================================================================
// Runner 2: NEW meshoptimizer + 2-Pass Hi-Z + Visibility Buffer + SDF HUD
//           (+ optional live GPU Hot-Reload & Debug Hi-Z Capture)
// =========================================================================
PipelineBenchResult run_visbuf_hiz_pipeline(
    VulkanDevice& dev, const SceneData& scene, const std::vector<GpuLight>& lights,
    uint32_t w, uint32_t h, uint32_t frames,
    bool capture_debug, bool capture_full_obs, bool test_motion,
    HotReloadBenchResult* out_hotreload = nullptr,
    std::vector<uint8_t>* out_hotreload_split = nullptr) {

    auto& vk = dev.native();
    VkDevice d = vk.device();
    PipelineBenchResult res{};
    res.mode = "meshopt_hiz_visbuf";
    res.width = w; res.height = h; res.frames = frames;
    res.cpu_draw_calls = 2; // 1 indirect Pass 1 + 1 indirect Pass 2 (0 per-instance draws!)

    const auto& pk = scene.pack_meshopt;

    // Geometry & culling buffers (bucket 0)
    auto b_verts  = vk.create_buffer({"verts", scene.vertices.size() * sizeof(GpuVertex), BufferUsage::Storage | BufferUsage::TransferDst, MemoryHint::DeviceLocal}, 0);
    auto b_inst   = vk.create_buffer({"instances", pk.instances.size() * sizeof(GpuInstance), BufferUsage::Storage | BufferUsage::TransferDst, MemoryHint::DeviceLocal}, 0);
    auto b_ml     = vk.create_buffer({"opt_ml", pk.meshlets.size() * sizeof(GpuMeshlet), BufferUsage::Storage | BufferUsage::TransferDst, MemoryHint::DeviceLocal}, 0);
    auto b_mlv    = vk.create_buffer({"opt_mlv", pk.meshlet_verts.size() * sizeof(uint32_t), BufferUsage::Storage | BufferUsage::TransferDst, MemoryHint::DeviceLocal}, 0);
    auto b_mlt    = vk.create_buffer({"opt_mlt", pk.meshlet_tris_packed.size() * sizeof(uint32_t), BufferUsage::Storage | BufferUsage::TransferDst, MemoryHint::DeviceLocal}, 0);
    auto b_owners = vk.create_buffer({"global_owners", pk.global_owners.size() * sizeof(GpuMeshletOwner), BufferUsage::Storage | BufferUsage::TransferDst, MemoryHint::DeviceLocal}, 0);
    auto b_lights = vk.create_buffer({"lights", lights.size() * sizeof(GpuLight), BufferUsage::Storage | BufferUsage::TransferDst, MemoryHint::DeviceLocal}, 0);

    vk.upload_buffer(b_verts,  scene.vertices.data(), scene.vertices.size() * sizeof(GpuVertex));
    vk.upload_buffer(b_inst,   pk.instances.data(), pk.instances.size() * sizeof(GpuInstance));
    vk.upload_buffer(b_ml,     pk.meshlets.data(), pk.meshlets.size() * sizeof(GpuMeshlet));
    vk.upload_buffer(b_mlv,    pk.meshlet_verts.data(), pk.meshlet_verts.size() * sizeof(uint32_t));
    vk.upload_buffer(b_mlt,    pk.meshlet_tris_packed.data(), pk.meshlet_tris_packed.size() * sizeof(uint32_t));
    vk.upload_buffer(b_owners, pk.global_owners.data(), pk.global_owners.size() * sizeof(GpuMeshletOwner));
    vk.upload_buffer(b_lights, lights.data(), lights.size() * sizeof(GpuLight));

    uint32_t max_tasks = static_cast<uint32_t>((pk.total_instanced_meshlets / 32) + pk.instances.size() + 64);
    auto b_tasks   = vk.create_buffer({"tasks", max_tasks * sizeof(GpuTaskWorkItem), BufferUsage::Storage, MemoryHint::DeviceLocal}, 0);
    auto b_p2cand  = vk.create_buffer({"pass2_cands", pk.total_instanced_meshlets * sizeof(GpuPass2Candidate), BufferUsage::Storage, MemoryHint::DeviceLocal}, 0);
    auto b_indir1  = vk.create_buffer({"indir_p1", 16, BufferUsage::Storage | BufferUsage::Indirect | BufferUsage::TransferDst, MemoryHint::DeviceLocal}, 0);
    auto b_indir2  = vk.create_buffer({"indir_p2", 16, BufferUsage::Storage | BufferUsage::Indirect | BufferUsage::TransferDst, MemoryHint::DeviceLocal}, 0);
    auto b_ubo     = vk.create_buffer({"ubo", sizeof(GpuFrameUbo), BufferUsage::Uniform, MemoryHint::HostShared}, 4);
    auto b_stats   = vk.create_buffer({"stats", sizeof(GpuCullStats), BufferUsage::Storage | BufferUsage::TransferDst | BufferUsage::TransferSrc, MemoryHint::DeviceLocal}, 4);

    // Ultra-light Visibility Buffer + Depth + ObjectID + OutColor targets (bucket 1)
    auto t_vis  = vk.create_texture({"visbuf_r32u", Format::R32Uint, w, h, 1, 1, TextureUsage::ColorTarget | TextureUsage::Sampled | TextureUsage::TransferSrc}, 1);
    auto t_dep  = vk.create_texture({"depth_d32f", Format::D32Float, w, h, 1, 1, TextureUsage::DepthTarget | TextureUsage::Sampled | TextureUsage::TransferSrc}, 1);
    auto t_oid  = vk.create_texture({"object_id_r32u", Format::R32Uint, w, h, 1, 1, TextureUsage::Storage | TextureUsage::TransferSrc}, 1);
    auto t_out  = vk.create_texture({"out_rgba8", Format::RGBA8Unorm, w, h, 1, 1, TextureUsage::Storage | TextureUsage::TransferSrc}, 1);

    // Power-of-two Hi-Z Depth Pyramids (bucket 2: prev_hiz + curr_hiz)
    const uint32_t hiz_w = prev_pow2(w / 2);
    const uint32_t hiz_h = prev_pow2(h / 2);
    const uint32_t hiz_mips = calc_mip_count(hiz_w, hiz_h);
    TextureHandle t_hiz[2] = {
        vk.create_texture({"hiz_0", Format::R32Float, hiz_w, hiz_h, hiz_mips, 1, TextureUsage::Sampled | TextureUsage::Storage}, 2),
        vk.create_texture({"hiz_1", Format::R32Float, hiz_w, hiz_h, hiz_mips, 1, TextureUsage::Sampled | TextureUsage::Storage}, 2),
    };

    // SDF HUD resources (bucket 4: tiny <0.1 MiB)
    SdfFontAtlas font = build_procedural_sdf_font_atlas();
    auto t_font = vk.create_texture({"hud_sdf_font", Format::R8Unorm, font.width, font.height, 1, 1, TextureUsage::Sampled | TextureUsage::TransferDst}, 4);
    {
        auto stg = vk.create_buffer({"font_stg", font.pixels.size(), BufferUsage::TransferSrc, MemoryHint::HostShared}, 3);
        std::memcpy(vk.get_buffer(stg).mapped, font.pixels.data(), font.pixels.size());
        VkCommandBuffer c = vk.begin_one_shot();
        VulkanBackend::cmd_transition_image(c, vk.get_texture(t_font).img, VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
                                            VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT, 0, VK_ACCESS_TRANSFER_WRITE_BIT);
        VkBufferImageCopy r{};
        r.imageSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1};
        r.imageExtent = {font.width, font.height, 1};
        vkCmdCopyBufferToImage(c, vk.get_buffer(stg).buf, vk.get_texture(t_font).img, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, 1, &r);
        VulkanBackend::cmd_transition_image(c, vk.get_texture(t_font).img, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
                                            VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_ACCESS_TRANSFER_WRITE_BIT, VK_ACCESS_SHADER_READ_BIT);
        vk.end_one_shot(c);
        vk.destroy_buffer(stg);
    }

    auto b_hud_hdr = vk.create_buffer({"hud_hdr", sizeof(HudHeader), BufferUsage::Uniform, MemoryHint::HostShared}, 4);
    auto b_hud_pan = vk.create_buffer({"hud_panels", 16 * sizeof(HudPanel), BufferUsage::Storage, MemoryHint::HostShared}, 4);
    auto b_hud_gly = vk.create_buffer({"hud_glyphs", 256 * sizeof(HudGlyph), BufferUsage::Storage, MemoryHint::HostShared}, 4);

    // Record exact steady-state VRAM BEFORE optional debug image
    res.vram = vk.vram_breakdown();

    // Two RenderPasses for Visibility Buffer: Pass 1 (CLEAR), Pass 2 (LOAD)
    auto make_vis_rp = [&](bool clear_pass) {
        VkAttachmentDescription atts[2]{};
        atts[0].format = VK_FORMAT_R32_UINT;
        atts[0].samples = VK_SAMPLE_COUNT_1_BIT;
        atts[0].loadOp = clear_pass ? VK_ATTACHMENT_LOAD_OP_CLEAR : VK_ATTACHMENT_LOAD_OP_LOAD;
        atts[0].storeOp = VK_ATTACHMENT_STORE_OP_STORE;
        atts[0].initialLayout = clear_pass ? VK_IMAGE_LAYOUT_UNDEFINED : VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL;
        atts[0].finalLayout = clear_pass ? VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL : VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;

        atts[1].format = VK_FORMAT_D32_SFLOAT;
        atts[1].samples = VK_SAMPLE_COUNT_1_BIT;
        atts[1].loadOp = clear_pass ? VK_ATTACHMENT_LOAD_OP_CLEAR : VK_ATTACHMENT_LOAD_OP_LOAD;
        atts[1].storeOp = VK_ATTACHMENT_STORE_OP_STORE;
        atts[1].initialLayout = clear_pass ? VK_IMAGE_LAYOUT_UNDEFINED : VK_IMAGE_LAYOUT_DEPTH_STENCIL_READ_ONLY_OPTIMAL;
        atts[1].finalLayout = VK_IMAGE_LAYOUT_DEPTH_STENCIL_READ_ONLY_OPTIMAL;

        VkAttachmentReference cref{0, VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL};
        VkAttachmentReference dref{1, VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL};
        VkSubpassDescription sub{};
        sub.pipelineBindPoint = VK_PIPELINE_BIND_POINT_GRAPHICS;
        sub.colorAttachmentCount = 1; sub.pColorAttachments = &cref;
        sub.pDepthStencilAttachment = &dref;

        VkRenderPassCreateInfo rpci{VK_STRUCTURE_TYPE_RENDER_PASS_CREATE_INFO};
        rpci.attachmentCount = 2; rpci.pAttachments = atts;
        rpci.subpassCount = 1; rpci.pSubpasses = &sub;
        VkRenderPass rp = VK_NULL_HANDLE;
        VK_OK(vkCreateRenderPass(d, &rpci, nullptr, &rp));
        return rp;
    };

    VkRenderPass rp_p1 = make_vis_rp(true);
    VkRenderPass rp_p2 = make_vis_rp(false);
    VkImageView fb_views[2] = {vk.get_texture(t_vis).view, vk.get_texture(t_dep).view};
    VkFramebufferCreateInfo fbci{VK_STRUCTURE_TYPE_FRAMEBUFFER_CREATE_INFO};
    fbci.renderPass = rp_p1; fbci.attachmentCount = 2; fbci.pAttachments = fb_views;
    fbci.width = w; fbci.height = h; fbci.layers = 1;
    VkFramebuffer fb_p1 = VK_NULL_HANDLE, fb_p2 = VK_NULL_HANDLE;
    VK_OK(vkCreateFramebuffer(d, &fbci, nullptr, &fb_p1));
    fbci.renderPass = rp_p2;
    VK_OK(vkCreateFramebuffer(d, &fbci, nullptr, &fb_p2));

    VkDescriptorPool pool = make_desc_pool(d, 64);

    // 1. cull_instances.comp
    VkDescriptorSetLayout dsl_cull = make_dsl(d, {
        {0, VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
        {1, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
        {2, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
        {3, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
        {4, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
    });
    VkPipelineLayout pl_cull = make_pipe_layout(d, dsl_cull);
    VkPipeline pipe_cull = make_compute_pipe(vk, pl_cull, "cull_instances.comp.spv");

    // 2. cull_pass2_prepare.comp
    VkDescriptorSetLayout dsl_p2prep = make_dsl(d, {
        {0, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
        {1, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
    });
    VkPipelineLayout pl_p2prep = make_pipe_layout(d, dsl_p2prep);
    VkPipeline pipe_p2prep = make_compute_pipe(vk, pl_p2prep, "cull_pass2_prepare.comp.spv");

    // 3. VisBuf Meshlet Graphics Pipeline (mesh_hiz.task + mesh_visbuf.mesh + visbuf.frag)
    VkDescriptorSetLayout dsl_vis = make_dsl(d, {
        {0, VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, 1, VK_SHADER_STAGE_TASK_BIT_EXT | VK_SHADER_STAGE_MESH_BIT_EXT, nullptr},
        {1, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, VK_SHADER_STAGE_TASK_BIT_EXT | VK_SHADER_STAGE_MESH_BIT_EXT, nullptr},
        {2, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, VK_SHADER_STAGE_TASK_BIT_EXT, nullptr},
        {3, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, VK_SHADER_STAGE_TASK_BIT_EXT | VK_SHADER_STAGE_MESH_BIT_EXT, nullptr},
        {4, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, VK_SHADER_STAGE_MESH_BIT_EXT, nullptr},
        {5, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, VK_SHADER_STAGE_MESH_BIT_EXT, nullptr},
        {6, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, VK_SHADER_STAGE_MESH_BIT_EXT, nullptr},
        {7, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, VK_SHADER_STAGE_TASK_BIT_EXT, nullptr},
        {8, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, VK_SHADER_STAGE_TASK_BIT_EXT, nullptr},
        {9, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 1, VK_SHADER_STAGE_TASK_BIT_EXT, nullptr},
    });
    VkPipelineLayout pl_vis = make_pipe_layout(d, dsl_vis, sizeof(uint32_t), VK_SHADER_STAGE_TASK_BIT_EXT);

    VkPipeline pipe_vis = VK_NULL_HANDLE;
    {
        VkShaderModule mt = vk.load_spv_file(std::string(AE_SHADER_SPV_DIR) + "/mesh_hiz.task.spv");
        VkShaderModule mm = vk.load_spv_file(std::string(AE_SHADER_SPV_DIR) + "/mesh_visbuf.mesh.spv");
        VkShaderModule mf = vk.load_spv_file(std::string(AE_SHADER_SPV_DIR) + "/visbuf.frag.spv");
        VkPipelineShaderStageRequiredSubgroupSizeCreateInfo req_sg{};
        req_sg.sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_REQUIRED_SUBGROUP_SIZE_CREATE_INFO;
        req_sg.requiredSubgroupSize = 32u;
        VkPipelineShaderStageCreateInfo stgs[3] = {
            {VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO,
             vk.caps().task_supports_required_subgroup_32 ? &req_sg : nullptr,
             0, VK_SHADER_STAGE_TASK_BIT_EXT, mt, "main", nullptr},
            {VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO, nullptr, 0, VK_SHADER_STAGE_MESH_BIT_EXT, mm, "main", nullptr},
            {VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO, nullptr, 0, VK_SHADER_STAGE_FRAGMENT_BIT, mf, "main", nullptr},
        };
        VkViewport vp{0, 0, static_cast<float>(w), static_cast<float>(h), 0.0f, 1.0f};
        VkRect2D sc{{0, 0}, {w, h}};
        VkPipelineViewportStateCreateInfo vps{VK_STRUCTURE_TYPE_PIPELINE_VIEWPORT_STATE_CREATE_INFO};
        vps.viewportCount = 1; vps.pViewports = &vp; vps.scissorCount = 1; vps.pScissors = &sc;
        VkPipelineRasterizationStateCreateInfo rs{VK_STRUCTURE_TYPE_PIPELINE_RASTERIZATION_STATE_CREATE_INFO};
        rs.polygonMode = VK_POLYGON_MODE_FILL; rs.cullMode = VK_CULL_MODE_BACK_BIT;
        rs.frontFace = VK_FRONT_FACE_COUNTER_CLOCKWISE; rs.lineWidth = 1.0f;
        VkPipelineMultisampleStateCreateInfo ms{VK_STRUCTURE_TYPE_PIPELINE_MULTISAMPLE_STATE_CREATE_INFO};
        ms.rasterizationSamples = VK_SAMPLE_COUNT_1_BIT;
        VkPipelineDepthStencilStateCreateInfo ds{VK_STRUCTURE_TYPE_PIPELINE_DEPTH_STENCIL_STATE_CREATE_INFO};
        ds.depthTestEnable = VK_TRUE; ds.depthWriteEnable = VK_TRUE;
        ds.depthCompareOp = VK_COMPARE_OP_GREATER_OR_EQUAL;
        VkPipelineColorBlendAttachmentState cba{}; cba.colorWriteMask = 0xF;
        VkPipelineColorBlendStateCreateInfo cb{VK_STRUCTURE_TYPE_PIPELINE_COLOR_BLEND_STATE_CREATE_INFO};
        cb.attachmentCount = 1; cb.pAttachments = &cba;

        VkGraphicsPipelineCreateInfo gpci{VK_STRUCTURE_TYPE_GRAPHICS_PIPELINE_CREATE_INFO};
        gpci.stageCount = 3; gpci.pStages = stgs;
        gpci.pViewportState = &vps; gpci.pRasterizationState = &rs;
        gpci.pMultisampleState = &ms; gpci.pDepthStencilState = &ds;
        gpci.pColorBlendState = &cb; gpci.layout = pl_vis; gpci.renderPass = rp_p1;
        VK_OK(vkCreateGraphicsPipelines(d, vk.pipe_cache(), 1, &gpci, nullptr, &pipe_vis));
        vkDestroyShaderModule(d, mt, nullptr);
        vkDestroyShaderModule(d, mm, nullptr);
        vkDestroyShaderModule(d, mf, nullptr);
    }

    // 4. hiz_build.comp
    VkDescriptorSetLayout dsl_hiz = make_dsl(d, {
        {0, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
        {1, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
    });
    VkPipelineLayout pl_hiz = make_pipe_layout(d, dsl_hiz, sizeof(uint32_t) * 5, VK_SHADER_STAGE_COMPUTE_BIT);
    VkPipeline pipe_hiz = make_compute_pipe(vk, pl_hiz, "hiz_build.comp.spv");

    // 5. visbuf_resolve.comp (also hot-swappable!)
    VkDescriptorSetLayout dsl_res = make_dsl(d, {
        {0, VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
        {1, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
        {2, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
        {3, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
        {4, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
        {5, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
        {6, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
        {7, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
        {8, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
        {9, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
        {10, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
        {11, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
    });
    VkPipelineLayout pl_res = make_pipe_layout(d, dsl_res);
    VkPipeline pipe_res = make_compute_pipe(vk, pl_res, "visbuf_resolve.comp.spv");

    // 6. hud_sdf.comp
    VkDescriptorSetLayout dsl_hud = make_dsl(d, {
        {0, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
        {1, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
        {2, VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
        {3, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
        {4, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
    });
    VkPipelineLayout pl_hud = make_pipe_layout(d, dsl_hud);
    VkPipeline pipe_hud = make_compute_pipe(vk, pl_hud, "hud_sdf.comp.spv");

    // Descriptor sets
    VkDescriptorSet ds_cull   = alloc_ds(d, pool, dsl_cull);
    VkDescriptorSet ds_p2prep = alloc_ds(d, pool, dsl_p2prep);
    VkDescriptorSet ds_vis[2] = {alloc_ds(d, pool, dsl_vis), alloc_ds(d, pool, dsl_vis)};
    VkDescriptorSet ds_res    = alloc_ds(d, pool, dsl_res);
    VkDescriptorSet ds_hud    = alloc_ds(d, pool, dsl_hud);

    std::vector<VkDescriptorSet> ds_hiz[2];
    for (int hi = 0; hi < 2; ++hi) {
        ds_hiz[hi].resize(hiz_mips);
        for (uint32_t m = 0; m < hiz_mips; ++m) {
            ds_hiz[hi][m] = alloc_ds(d, pool, dsl_hiz);
            VkImageView src_v = (m == 0) ? vk.get_texture(t_dep).view : vk.get_texture(t_hiz[hi]).mip_views[m - 1];
            VkImageLayout src_l = (m == 0) ? VK_IMAGE_LAYOUT_DEPTH_STENCIL_READ_ONLY_OPTIMAL : VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
            write_img_ds(d, ds_hiz[hi][m], 0, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, src_v, src_l, vk.nearest_sampler());
            write_img_ds(d, ds_hiz[hi][m], 1, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, vk.get_texture(t_hiz[hi]).mip_views[m], VK_IMAGE_LAYOUT_GENERAL);
        }
    }

    write_buf_ds(d, ds_cull, 0, VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, vk.get_buffer(b_ubo).buf);
    write_buf_ds(d, ds_cull, 1, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, vk.get_buffer(b_inst).buf);
    write_buf_ds(d, ds_cull, 2, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, vk.get_buffer(b_tasks).buf);
    write_buf_ds(d, ds_cull, 3, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, vk.get_buffer(b_indir1).buf);
    write_buf_ds(d, ds_cull, 4, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, vk.get_buffer(b_stats).buf);

    write_buf_ds(d, ds_p2prep, 0, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, vk.get_buffer(b_stats).buf);
    write_buf_ds(d, ds_p2prep, 1, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, vk.get_buffer(b_indir2).buf);

    for (int hi = 0; hi < 2; ++hi) {
        write_buf_ds(d, ds_vis[hi], 0, VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, vk.get_buffer(b_ubo).buf);
        write_buf_ds(d, ds_vis[hi], 1, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, vk.get_buffer(b_inst).buf);
        write_buf_ds(d, ds_vis[hi], 2, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, vk.get_buffer(b_tasks).buf);
        write_buf_ds(d, ds_vis[hi], 3, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, vk.get_buffer(b_ml).buf);
        write_buf_ds(d, ds_vis[hi], 4, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, vk.get_buffer(b_verts).buf);
        write_buf_ds(d, ds_vis[hi], 5, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, vk.get_buffer(b_mlv).buf);
        write_buf_ds(d, ds_vis[hi], 6, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, vk.get_buffer(b_mlt).buf);
        write_buf_ds(d, ds_vis[hi], 7, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, vk.get_buffer(b_stats).buf);
        write_buf_ds(d, ds_vis[hi], 8, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, vk.get_buffer(b_p2cand).buf);
        write_img_ds(d, ds_vis[hi], 9, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, vk.get_texture(t_hiz[hi]).view, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL, vk.nearest_sampler());
    }

    write_buf_ds(d, ds_res, 0, VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, vk.get_buffer(b_ubo).buf);
    write_buf_ds(d, ds_res, 1, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, vk.get_buffer(b_inst).buf);
    write_buf_ds(d, ds_res, 2, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, vk.get_buffer(b_ml).buf);
    write_buf_ds(d, ds_res, 3, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, vk.get_buffer(b_verts).buf);
    write_buf_ds(d, ds_res, 4, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, vk.get_buffer(b_mlv).buf);
    write_buf_ds(d, ds_res, 5, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, vk.get_buffer(b_mlt).buf);
    write_buf_ds(d, ds_res, 6, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, vk.get_buffer(b_owners).buf);
    write_buf_ds(d, ds_res, 7, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, vk.get_buffer(b_lights).buf);
    write_buf_ds(d, ds_res, 8, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, vk.get_buffer(b_stats).buf);
    write_img_ds(d, ds_res, 9, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, vk.get_texture(t_vis).view, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL, vk.nearest_sampler());
    write_img_ds(d, ds_res, 10, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, vk.get_texture(t_out).view, VK_IMAGE_LAYOUT_GENERAL);
    write_img_ds(d, ds_res, 11, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, vk.get_texture(t_oid).view, VK_IMAGE_LAYOUT_GENERAL);

    write_img_ds(d, ds_hud, 0, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, vk.get_texture(t_out).view, VK_IMAGE_LAYOUT_GENERAL);
    write_img_ds(d, ds_hud, 1, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, vk.get_texture(t_font).view, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL, vk.linear_sampler());
    write_buf_ds(d, ds_hud, 2, VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, vk.get_buffer(b_hud_hdr).buf);
    write_buf_ds(d, ds_hud, 3, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, vk.get_buffer(b_hud_pan).buf);
    write_buf_ds(d, ds_hud, 4, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, vk.get_buffer(b_hud_gly).buf);

    // Initial image layouts
    {
        VkCommandBuffer c = vk.begin_one_shot();
        VulkanBackend::cmd_transition_image(c, vk.get_texture(t_out).img, VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_GENERAL,
                                            VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, 0, VK_ACCESS_SHADER_WRITE_BIT);
        VulkanBackend::cmd_transition_image(c, vk.get_texture(t_oid).img, VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_GENERAL,
                                            VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, 0, VK_ACCESS_SHADER_WRITE_BIT);
        for (int hi = 0; hi < 2; ++hi) {
            VulkanBackend::cmd_transition_image(c, vk.get_texture(t_hiz[hi]).img, VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
                                                VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT, VK_PIPELINE_STAGE_TASK_SHADER_BIT_EXT, 0, VK_ACCESS_SHADER_READ_BIT,
                                                VK_IMAGE_ASPECT_COLOR_BIT, 0, hiz_mips);
        }
        vk.end_one_shot(c);
    }

    // Upload initial HUD layout
    auto upload_hud = [&](const HudTelemetryInput& tel) {
        HudFrameData hf = build_hud_layout(w, h, tel);
        std::memcpy(vk.get_buffer(b_hud_hdr).mapped, &hf.header, sizeof(HudHeader));
        std::memcpy(vk.get_buffer(b_hud_pan).mapped, hf.panels.data(), hf.panels.size() * sizeof(HudPanel));
        std::memcpy(vk.get_buffer(b_hud_gly).mapped, hf.glyphs.data(), hf.glyphs.size() * sizeof(HudGlyph));
        res.hud_val = hf.validation;
    };
    upload_hud({"VISBUF+HIZ", 0.5, 2000.0, 85.0, static_cast<double>(res.vram.total_bytes) / (1024.0 * 1024.0), scene.total_instanced_triangles, 0, 0.42f});

    // Timestamp queries: 0=start, 1=cull, 2=pass1_visbuf, 3=hiz_mid, 4=pass2_visbuf, 5=hiz_final, 6=visbuf_resolve, 7=hud_sdf
    VkQueryPoolCreateInfo qpci{VK_STRUCTURE_TYPE_QUERY_POOL_CREATE_INFO};
    qpci.queryType = VK_QUERY_TYPE_TIMESTAMP;
    qpci.queryCount = 8;
    VkQueryPool qp = VK_NULL_HANDLE;
    VK_OK(vkCreateQueryPool(d, &qpci, nullptr, &qp));

    VkCommandBufferAllocateInfo cbai{VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO};
    cbai.commandPool = vk.cmd_pool(); cbai.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY; cbai.commandBufferCount = 1;
    VkCommandBuffer cmd = VK_NULL_HANDLE;
    VK_OK(vkAllocateCommandBuffers(d, &cbai, &cmd));

    VkFenceCreateInfo fci{VK_STRUCTURE_TYPE_FENCE_CREATE_INFO};
    VkFence fence = VK_NULL_HANDLE;
    VK_OK(vkCreateFence(d, &fci, nullptr, &fence));

    auto record_hiz_build = [&](VkCommandBuffer c, int hi) {
        vkCmdBindPipeline(c, VK_PIPELINE_BIND_POINT_COMPUTE, pipe_hiz);
        uint32_t sw = w, sh = h, dw = hiz_w, dh = hiz_h;
        for (uint32_t m = 0; m < hiz_mips; ++m) {
            VulkanBackend::cmd_transition_image(c, vk.get_texture(t_hiz[hi]).img,
                                                VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL, VK_IMAGE_LAYOUT_GENERAL,
                                                VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_TASK_SHADER_BIT_EXT,
                                                VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                                                VK_ACCESS_SHADER_READ_BIT, VK_ACCESS_SHADER_WRITE_BIT,
                                                VK_IMAGE_ASPECT_COLOR_BIT, m, 1);
            uint32_t pc[5] = {dw, dh, sw, sh, (m == 0) ? 1u : 0u};
            vkCmdPushConstants(c, pl_hiz, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(pc), pc);
            vkCmdBindDescriptorSets(c, VK_PIPELINE_BIND_POINT_COMPUTE, pl_hiz, 0, 1, &ds_hiz[hi][m], 0, nullptr);
            vkCmdDispatch(c, (dw + 15) / 16, (dh + 15) / 16, 1);
            VulkanBackend::cmd_transition_image(c, vk.get_texture(t_hiz[hi]).img,
                                                VK_IMAGE_LAYOUT_GENERAL, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
                                                VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                                                VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_TASK_SHADER_BIT_EXT,
                                                VK_ACCESS_SHADER_WRITE_BIT, VK_ACCESS_SHADER_READ_BIT,
                                                VK_IMAGE_ASPECT_COLOR_BIT, m, 1);
            sw = dw; sh = dh;
            dw = std::max(1u, dw >> 1);
            dh = std::max(1u, dh >> 1);
        }
    };

    int prev_hiz = 0, curr_hiz = 1;
    Mat4 prev_view = mat4_identity(), prev_proj = mat4_identity();

    auto execute_one_frame = [&](uint32_t f_idx, float cam_angle, bool run_hud,
                                 double* cpu_rec_ms, uint64_t out_ts[8]) {
        GpuFrameUbo ubo{};
        fill_frame_ubo(ubo, w, h, hiz_w, hiz_h, hiz_mips, scene.instance_count, f_idx, cam_angle, 1.5f, prev_view, prev_proj, true);
        std::memcpy(vk.get_buffer(b_ubo).mapped, &ubo, sizeof(ubo));
        std::memcpy(prev_view.m, ubo.view, sizeof(prev_view.m));
        std::memcpy(prev_proj.m, ubo.proj, sizeof(prev_proj.m));

        VK_OK(vkResetCommandBuffer(cmd, 0));
        auto c0 = std::chrono::steady_clock::now();

        VkCommandBufferBeginInfo bi{VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO};
        bi.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
        VK_OK(vkBeginCommandBuffer(cmd, &bi));
        vkCmdResetQueryPool(cmd, qp, 0, 8);
        vkCmdFillBuffer(cmd, vk.get_buffer(b_stats).buf, 0, sizeof(GpuCullStats), 0);
        uint32_t init_cmd[3] = {0, 1, 1};
        vkCmdUpdateBuffer(cmd, vk.get_buffer(b_indir1).buf, 0, sizeof(init_cmd), init_cmd);
        vkCmdUpdateBuffer(cmd, vk.get_buffer(b_indir2).buf, 0, sizeof(init_cmd), init_cmd);
        VulkanBackend::cmd_buffer_barrier(cmd, vk.get_buffer(b_stats).buf,
                                          VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_TASK_SHADER_BIT_EXT,
                                          VK_ACCESS_TRANSFER_WRITE_BIT, VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT);
        vkCmdWriteTimestamp(cmd, VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT, qp, 0);

        // 1. Instance frustum culling
        vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pipe_cull);
        vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pl_cull, 0, 1, &ds_cull, 0, nullptr);
        vkCmdDispatch(cmd, (scene.instance_count + 63) / 64, 1, 1);
        VulkanBackend::cmd_buffer_barrier(cmd, vk.get_buffer(b_indir1).buf,
                                          VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_PIPELINE_STAGE_DRAW_INDIRECT_BIT,
                                          VK_ACCESS_SHADER_WRITE_BIT, VK_ACCESS_INDIRECT_COMMAND_READ_BIT);
        VulkanBackend::cmd_buffer_barrier(cmd, vk.get_buffer(b_tasks).buf,
                                          VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_PIPELINE_STAGE_TASK_SHADER_BIT_EXT,
                                          VK_ACCESS_SHADER_WRITE_BIT, VK_ACCESS_SHADER_READ_BIT);
        vkCmdWriteTimestamp(cmd, VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT, qp, 1);

        // 2. Pass 1: VisBuf + Depth (culls vs prev_hiz, queues occluded to pass2Candidates)
        VkClearValue cvs[2]{};
        cvs[0].color.uint32[0] = 0u;
        cvs[1].depthStencil = {0.0f, 0};
        VkRenderPassBeginInfo rpbi{VK_STRUCTURE_TYPE_RENDER_PASS_BEGIN_INFO};
        rpbi.renderPass = rp_p1; rpbi.framebuffer = fb_p1;
        rpbi.renderArea = {{0, 0}, {w, h}};
        rpbi.clearValueCount = 2; rpbi.pClearValues = cvs;
        vkCmdBeginRenderPass(cmd, &rpbi, VK_SUBPASS_CONTENTS_INLINE);
        vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, pipe_vis);
        vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, pl_vis, 0, 1, &ds_vis[prev_hiz], 0, nullptr);
        uint32_t pass0 = 0u;
        vkCmdPushConstants(cmd, pl_vis, VK_SHADER_STAGE_TASK_BIT_EXT, 0, sizeof(uint32_t), &pass0);
        vk.pfn_draw_mesh_tasks_indirect()(cmd, vk.get_buffer(b_indir1).buf, 0, 1, 12);
        vkCmdEndRenderPass(cmd);
        vkCmdWriteTimestamp(cmd, VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT, qp, 2);

        // 3. Mid-frame Hi-Z pyramid build from Pass 1 Depth -> curr_hiz
        record_hiz_build(cmd, curr_hiz);
        // Prepare Pass 2 indirect command
        vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pipe_p2prep);
        vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pl_p2prep, 0, 1, &ds_p2prep, 0, nullptr);
        vkCmdDispatch(cmd, 1, 1, 1);
        VulkanBackend::cmd_buffer_barrier(cmd, vk.get_buffer(b_indir2).buf,
                                          VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_PIPELINE_STAGE_DRAW_INDIRECT_BIT,
                                          VK_ACCESS_SHADER_WRITE_BIT, VK_ACCESS_INDIRECT_COMMAND_READ_BIT);
        VulkanBackend::cmd_buffer_barrier(cmd, vk.get_buffer(b_p2cand).buf,
                                          VK_PIPELINE_STAGE_TASK_SHADER_BIT_EXT, VK_PIPELINE_STAGE_TASK_SHADER_BIT_EXT,
                                          VK_ACCESS_SHADER_WRITE_BIT, VK_ACCESS_SHADER_READ_BIT);
        vkCmdWriteTimestamp(cmd, VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT, qp, 3);

        // 4. Pass 2: Disocclusion Verification vs curr_hiz (LOAD existing VisBuf + Depth)
        rpbi.renderPass = rp_p2; rpbi.framebuffer = fb_p2;
        rpbi.clearValueCount = 0; rpbi.pClearValues = nullptr;
        vkCmdBeginRenderPass(cmd, &rpbi, VK_SUBPASS_CONTENTS_INLINE);
        vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, pipe_vis);
        vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, pl_vis, 0, 1, &ds_vis[curr_hiz], 0, nullptr);
        uint32_t pass1 = 1u;
        vkCmdPushConstants(cmd, pl_vis, VK_SHADER_STAGE_TASK_BIT_EXT, 0, sizeof(uint32_t), &pass1);
        vk.pfn_draw_mesh_tasks_indirect()(cmd, vk.get_buffer(b_indir2).buf, 0, 1, 12);
        vkCmdEndRenderPass(cmd);
        vkCmdWriteTimestamp(cmd, VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT, qp, 4);

        // 5. Final Hi-Z pyramid update for next frame's prev_hiz
        record_hiz_build(cmd, curr_hiz);
        vkCmdWriteTimestamp(cmd, VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT, qp, 5);

        // 6. Single-pass Compute VisBuf Material + 128-Light Tiled PBR + ACES + NaN/Inf + ObjectID
        vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pipe_res);
        vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pl_res, 0, 1, &ds_res, 0, nullptr);
        vkCmdDispatch(cmd, (w + 15) / 16, (h + 15) / 16, 1);
        vkCmdWriteTimestamp(cmd, VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT, qp, 6);

        // 7. Single-pass GPU SDF HUD (in-place RGBA8 read-modify-write)
        if (run_hud) {
            VulkanBackend::cmd_transition_image(cmd, vk.get_texture(t_out).img, VK_IMAGE_LAYOUT_GENERAL, VK_IMAGE_LAYOUT_GENERAL,
                                                VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                                                VK_ACCESS_SHADER_WRITE_BIT, VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT);
            vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pipe_hud);
            vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pl_hud, 0, 1, &ds_hud, 0, nullptr);
            vkCmdDispatch(cmd, (w + 15) / 16, (h + 15) / 16, 1);
        }
        vkCmdWriteTimestamp(cmd, VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT, qp, 7);
        VK_OK(vkEndCommandBuffer(cmd));

        auto c1 = std::chrono::steady_clock::now();
        if (cpu_rec_ms) *cpu_rec_ms = std::chrono::duration<double, std::milli>(c1 - c0).count();

        VK_OK(vkResetFences(d, 1, &fence));
        VkSubmitInfo si{VK_STRUCTURE_TYPE_SUBMIT_INFO};
        si.commandBufferCount = 1; si.pCommandBuffers = &cmd;
        VK_OK(vkQueueSubmit(vk.queue(), 1, &si, fence));
        VK_OK(vkWaitForFences(d, 1, &fence, VK_TRUE, UINT64_MAX));

        VK_OK(vkGetQueryPoolResults(d, qp, 0, 8, sizeof(uint64_t) * 8, out_ts, sizeof(uint64_t), VK_QUERY_RESULT_64_BIT | VK_QUERY_RESULT_WAIT_BIT));
        std::swap(prev_hiz, curr_hiz);
    };

    std::vector<double> t_cull, t_p1, t_hiz1, t_p2, t_hiz2, t_res, t_hud, t_tot, t_cpu;
    const uint32_t warmup = 6;
    for (uint32_t f = 0; f < warmup + frames; ++f) {
        double c_ms = 0.0;
        uint64_t ts[8]{};
        float angle = test_motion ? (0.14f + 0.012f * static_cast<float>(f)) : 0.14f;
        execute_one_frame(f, angle, true, &c_ms, ts);
        if (f >= warmup) {
            double sc = static_cast<double>(vk.caps().timestamp_period_ns) * 1e-6;
            t_cull.push_back((ts[1] - ts[0]) * sc);
            t_p1.push_back((ts[2] - ts[1]) * sc);
            t_hiz1.push_back((ts[3] - ts[2]) * sc);
            t_p2.push_back((ts[4] - ts[3]) * sc);
            t_hiz2.push_back((ts[5] - ts[4]) * sc);
            t_res.push_back((ts[6] - ts[5]) * sc);
            t_hud.push_back((ts[7] - ts[6]) * sc);
            t_tot.push_back((ts[7] - ts[0]) * sc);
            t_cpu.push_back(c_ms);
        }
    }

    vk.readback_buffer(b_stats, &res.last_stats, sizeof(GpuCullStats));
    res.cpu_record_avg_ms   = mean_of(t_cpu);
    res.gpu_total_avg_ms    = mean_of(t_tot);
    res.gpu_total_median_ms = percentile(t_tot, 0.5);
    res.gpu_total_p99_ms    = percentile(t_tot, 0.99);
    res.gpu_median_fps      = res.gpu_total_median_ms > 0 ? 1000.0 / res.gpu_total_median_ms : 0.0;
    res.passes_avg = {
        {"gpu_instance_cull",    mean_of(t_cull)},
        {"pass1_visbuf_meshlet", mean_of(t_p1)},
        {"hiz_build_mid",        mean_of(t_hiz1)},
        {"pass2_hiz_disocc",     mean_of(t_p2)},
        {"hiz_build_final",      mean_of(t_hiz2)},
        {"visbuf_resolve_pbr",   mean_of(t_res)},
        {"hud_sdf_compute",      mean_of(t_hud)},
    };

    double tot_ml = static_cast<double>(pk.total_instanced_meshlets);
    res.frustum_cull_pct = 100.0 * res.last_stats.frustum_culled_meshlets / tot_ml;
    res.cone_cull_pct    = 100.0 * res.last_stats.cone_culled_meshlets / tot_ml;
    res.hiz_cull_pct     = 100.0 * res.last_stats.hiz_final_culled / tot_ml;
    res.total_cull_pct   = res.frustum_cull_pct + res.cone_cull_pct + res.hiz_cull_pct;

    // Re-render final frame with exact measured telemetry displayed on the GPU SDF HUD!
    upload_hud({
        "VISBUF+HIZ",
        res.gpu_total_median_ms,
        res.gpu_median_fps,
        res.total_cull_pct,
        static_cast<double>(res.vram.total_bytes) / (1024.0 * 1024.0),
        scene.total_instanced_triangles,
        res.last_stats.nan_inf_count,
        0.42f,
    });
    {
        uint64_t ts[8]{};
        execute_one_frame(warmup + frames, 0.14f, true, nullptr, ts);
    }

    // Readback final RGBA8 + first-class machine observation channels
    res.final_rgba.resize(static_cast<size_t>(w) * h * 4);
    vk.readback_texture(t_out, res.final_rgba.data(), res.final_rgba.size(), VK_IMAGE_LAYOUT_GENERAL);
    res.obs.width = w; res.obs.height = h;
    res.obs.frame_sha256 = compute_sha256_hex(res.final_rgba.data(), res.final_rgba.size());
    res.obs.nan_inf_count = res.last_stats.nan_inf_count;
    res.obs.total_gpu_ms = res.gpu_total_median_ms;
    res.obs.passes = res.passes_avg;
    res.obs.vram = res.vram;

    if (capture_full_obs) {
        std::vector<uint32_t> vis_buf(static_cast<size_t>(w) * h);
        std::vector<uint32_t> oid_buf(static_cast<size_t>(w) * h);
        std::vector<float>    dep_buf(static_cast<size_t>(w) * h);
        vk.readback_texture(t_vis, vis_buf.data(), vis_buf.size() * 4, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL);
        vk.readback_texture(t_oid, oid_buf.data(), oid_buf.size() * 4, VK_IMAGE_LAYOUT_GENERAL);
        vk.readback_texture(t_dep, dep_buf.data(), dep_buf.size() * 4, VK_IMAGE_LAYOUT_DEPTH_STENCIL_READ_ONLY_OPTIMAL);

        res.obs.visbuf_sha256    = compute_sha256_hex(vis_buf.data(), vis_buf.size() * 4);
        res.obs.object_id_sha256 = compute_sha256_hex(oid_buf.data(), oid_buf.size() * 4);
        res.obs.depth_sha256     = compute_sha256_hex(dep_buf.data(), dep_buf.size() * 4);

        std::unordered_set<uint32_t> uniq;
        uint64_t cov = 0;
        float dmin = 1.0f, dmax = 0.0f;
        for (size_t i = 0; i < oid_buf.size(); ++i) {
            if (oid_buf[i] != 0xFFFFFFFFu) {
                uniq.insert(oid_buf[i]);
                ++cov;
            }
            dmin = std::min(dmin, dep_buf[i]);
            dmax = std::max(dmax, dep_buf[i]);
        }
        res.obs.unique_objects = static_cast<uint32_t>(uniq.size());
        res.obs.coverage_pct   = 100.0 * static_cast<double>(cov) / static_cast<double>(oid_buf.size());
        res.obs.depth_min      = dmin;
        res.obs.depth_max      = dmax;
    }

    // Optional debug visualization (meshlet cluster IDs + live Hi-Z depth pyramid inset)
    if (capture_debug) {
        auto t_dbg = vk.create_texture({"dbg_out", Format::RGBA8Unorm, w, h, 1, 1, TextureUsage::Storage | TextureUsage::TransferSrc}, 4);
        VkDescriptorSetLayout dsl_dbg = make_dsl(d, {
            {0, VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
            {1, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
            {2, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
            {3, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
            {4, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
        });
        VkPipelineLayout pl_dbg = make_pipe_layout(d, dsl_dbg);
        VkPipeline pipe_dbg = make_compute_pipe(vk, pl_dbg, "debug_hiz_vis.comp.spv");
        VkDescriptorSet ds_dbg = alloc_ds(d, pool, dsl_dbg);
        write_buf_ds(d, ds_dbg, 0, VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, vk.get_buffer(b_ubo).buf);
        write_img_ds(d, ds_dbg, 1, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, vk.get_texture(t_vis).view, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL, vk.nearest_sampler());
        write_img_ds(d, ds_dbg, 2, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, vk.get_texture(t_hiz[prev_hiz]).view, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL, vk.nearest_sampler());
        write_img_ds(d, ds_dbg, 3, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, vk.get_texture(t_dep).view, VK_IMAGE_LAYOUT_DEPTH_STENCIL_READ_ONLY_OPTIMAL, vk.nearest_sampler());
        write_img_ds(d, ds_dbg, 4, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, vk.get_texture(t_dbg).view, VK_IMAGE_LAYOUT_GENERAL);

        VkCommandBuffer c = vk.begin_one_shot();
        VulkanBackend::cmd_transition_image(c, vk.get_texture(t_dbg).img, VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_GENERAL,
                                            VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, 0, VK_ACCESS_SHADER_WRITE_BIT);
        vkCmdBindPipeline(c, VK_PIPELINE_BIND_POINT_COMPUTE, pipe_dbg);
        vkCmdBindDescriptorSets(c, VK_PIPELINE_BIND_POINT_COMPUTE, pl_dbg, 0, 1, &ds_dbg, 0, nullptr);
        vkCmdDispatch(c, (w + 15) / 16, (h + 15) / 16, 1);
        vk.end_one_shot(c);

        res.debug_rgba.resize(static_cast<size_t>(w) * h * 4);
        vk.readback_texture(t_dbg, res.debug_rgba.data(), res.debug_rgba.size(), VK_IMAGE_LAYOUT_GENERAL);

        vkDestroyPipeline(d, pipe_dbg, nullptr);
        vkDestroyPipelineLayout(d, pl_dbg, nullptr);
        vkDestroyDescriptorSetLayout(d, dsl_dbg, nullptr);
        vk.destroy_texture(t_dbg);
    }

    // Optional Real End-to-End <100ms GPU Shader Hot-Reload Benchmark!
    if (out_hotreload) {
        HotReloadBenchResult hr{};
        ShaderHotReloader reloader(AE_SHADER_SRC_DIR);
        reloader.preload_include("common.glsl", read_text_file(std::string(AE_SHADER_SRC_DIR) + "/common.glsl"));
        std::string base_src = read_text_file(std::string(AE_SHADER_SRC_DIR) + "/visbuf_resolve.comp");

        // Capture BEFORE image (no HUD so split comparison is pure shaded pixels)
        uint64_t dummy_ts[8]{};
        execute_one_frame(100, 0.14f, false, nullptr, dummy_ts);
        std::vector<uint8_t> before_rgba(static_cast<size_t>(w) * h * 4);
        vk.readback_texture(t_out, before_rgba.data(), before_rgba.size(), VK_IMAGE_LAYOUT_GENERAL);
        hr.before_sha256 = compute_sha256_hex(before_rgba.data(), before_rgba.size());

        // Warm up compiler once so libshaderc internal pools represent steady-state resident engine
        {
            std::string warm_src = base_src;
            const std::string kExpAnchor = "const float AE_HOTRELOAD_EXPOSURE_SCALE   = 1.00;";
            auto pos = warm_src.find(kExpAnchor);
            warm_src.replace(pos, kExpAnchor.size(), "const float AE_HOTRELOAD_EXPOSURE_SCALE   = 1.01;");
            reloader.hot_swap_compute_pipeline(vk, pl_res, "visbuf_resolve.comp", warm_src, &pipe_res, false);
        }

        // N=20 COLD 1-line edits -> full in-process compile -> SPIR-V analyze -> VkPipeline -> GPU re-render!
        std::vector<double> c_comp, c_ana, c_pso, c_reren, c_e2e;
        std::vector<std::string> cached_variants;
        for (int i = 0; i < 20; ++i) {
            std::string mutated = base_src;
            char repl[128];
            const std::string kExpAnchor = "const float AE_HOTRELOAD_EXPOSURE_SCALE   = 1.00;";
            std::snprintf(repl, sizeof(repl), "const float AE_HOTRELOAD_EXPOSURE_SCALE   = %.3f;", 0.95 + 0.015 * i);
            auto pos = mutated.find(kExpAnchor);
            mutated.replace(pos, kExpAnchor.size(), repl);
            cached_variants.push_back(mutated);

            auto t0 = std::chrono::steady_clock::now();
            HotSwapResult sw = reloader.hot_swap_compute_pipeline(vk, pl_res, "visbuf_resolve.comp", mutated, &pipe_res, true);
            auto t_ren0 = std::chrono::steady_clock::now();
            execute_one_frame(101 + i, 0.14f, true, nullptr, dummy_ts);
            auto t_end = std::chrono::steady_clock::now();

            double rerender_ms = std::chrono::duration<double, std::milli>(t_end - t_ren0).count();
            double e2e_ms      = std::chrono::duration<double, std::milli>(t_end - t0).count();
            if (sw.ok) {
                c_comp.push_back(sw.compile_ms);
                c_ana.push_back(sw.analyze_ms);
                c_pso.push_back(sw.pso_create_ms);
                c_reren.push_back(rerender_ms);
                c_e2e.push_back(e2e_ms);
                hr.last_spirv_metrics = sw.metrics;
            }
        }

        // N=20 WARM cache-hit hot-swaps -> SPIR-V cache hit -> VkPipeline -> GPU re-render!
        std::vector<double> w_e2e;
        for (int i = 0; i < 20; ++i) {
            auto t0 = std::chrono::steady_clock::now();
            HotSwapResult sw = reloader.hot_swap_compute_pipeline(vk, pl_res, "visbuf_resolve.comp", cached_variants[i], &pipe_res, false);
            execute_one_frame(130 + i, 0.14f, true, nullptr, dummy_ts);
            auto t_end = std::chrono::steady_clock::now();
            if (sw.ok && sw.cache_hit) {
                w_e2e.push_back(std::chrono::duration<double, std::milli>(t_end - t0).count());
            }
        }

        // Verify broken-shader zero-downtime rollback
        {
            std::string broken = base_src + "\nSYNTAX_ERROR_INTENTIONAL();\n";
            VkPipeline before_ptr = pipe_res;
            HotSwapResult bad = reloader.hot_swap_compute_pipeline(vk, pl_res, "visbuf_resolve.comp", broken, &pipe_res, true);
            hr.invalid_shader_rollback_ok = (!bad.ok && pipe_res == before_ptr && !bad.error_message.empty());
        }

        // Dramatic visual 1-line hot-reload for side-by-side PNG proof!
        std::string visual_after = base_src;
        {
            const std::string kAtmoAnchor = "const vec3  AE_HOTRELOAD_ATMOSPHERE_SCALE = vec3(1.00, 1.00, 1.00);";
            auto p1 = visual_after.find(kAtmoAnchor);
            visual_after.replace(p1, kAtmoAnchor.size(), "const vec3  AE_HOTRELOAD_ATMOSPHERE_SCALE = vec3(0.45, 1.65, 1.85);");
            const std::string kRimAnchor = "const vec3  AE_HOTRELOAD_RIM_SCALE        = vec3(1.00, 1.00, 1.00);";
            auto p2 = visual_after.find(kRimAnchor);
            visual_after.replace(p2, kRimAnchor.size(), "const vec3  AE_HOTRELOAD_RIM_SCALE        = vec3(0.65, 4.50, 5.00);");
            const std::string kExpAnchor = "const float AE_HOTRELOAD_EXPOSURE_SCALE   = 1.00;";
            auto p3 = visual_after.find(kExpAnchor);
            visual_after.replace(p3, kExpAnchor.size(), "const float AE_HOTRELOAD_EXPOSURE_SCALE   = 1.24;");
        }
        reloader.hot_swap_compute_pipeline(vk, pl_res, "visbuf_resolve.comp", visual_after, &pipe_res, true);
        execute_one_frame(200, 0.14f, false, nullptr, dummy_ts);
        std::vector<uint8_t> after_rgba(static_cast<size_t>(w) * h * 4);
        vk.readback_texture(t_out, after_rgba.data(), after_rgba.size(), VK_IMAGE_LAYOUT_GENERAL);
        hr.after_sha256 = compute_sha256_hex(after_rgba.data(), after_rgba.size());

        GpuCullStats st_after{};
        vk.readback_buffer(b_stats, &st_after, sizeof(GpuCullStats));
        hr.after_nan_inf = st_after.nan_inf_count;

        hr.cold_samples = static_cast<uint32_t>(c_e2e.size());
        hr.warm_samples = static_cast<uint32_t>(w_e2e.size());
        hr.cold_compile_median_ms  = percentile(c_comp, 0.5);
        hr.cold_analyze_median_ms  = percentile(c_ana, 0.5);
        hr.cold_pso_median_ms      = percentile(c_pso, 0.5);
        hr.cold_rerender_median_ms = percentile(c_reren, 0.5);
        hr.cold_e2e_median_ms      = percentile(c_e2e, 0.5);
        hr.cold_e2e_p95_ms         = percentile(c_e2e, 0.95);
        hr.warm_e2e_median_ms      = percentile(w_e2e, 0.5);
        hr.warm_e2e_p95_ms         = percentile(w_e2e, 0.95);
        *out_hotreload = hr;

        if (out_hotreload_split) {
            out_hotreload_split->resize(static_cast<size_t>(w) * h * 4);
            for (uint32_t y = 0; y < h; ++y) {
                for (uint32_t x = 0; x < w; ++x) {
                    size_t idx = (static_cast<size_t>(y) * w + x) * 4;
                    if (std::abs(static_cast<int>(x) - static_cast<int>(w / 2)) <= 2) {
                        (*out_hotreload_split)[idx + 0] = 240;
                        (*out_hotreload_split)[idx + 1] = 200;
                        (*out_hotreload_split)[idx + 2] = 90;
                        (*out_hotreload_split)[idx + 3] = 255;
                    } else {
                        const auto& src = (x < w / 2) ? before_rgba : after_rgba;
                        std::memcpy(&(*out_hotreload_split)[idx], &src[idx], 4);
                    }
                }
            }
        }
        reloader.flush_retired_pipelines(d);
    }

    // Cleanup
    vkDestroyFence(d, fence, nullptr);
    vkFreeCommandBuffers(d, vk.cmd_pool(), 1, &cmd);
    vkDestroyQueryPool(d, qp, nullptr);
    vkDestroyPipeline(d, pipe_hud, nullptr);    vkDestroyPipelineLayout(d, pl_hud, nullptr);    vkDestroyDescriptorSetLayout(d, dsl_hud, nullptr);
    vkDestroyPipeline(d, pipe_res, nullptr);    vkDestroyPipelineLayout(d, pl_res, nullptr);    vkDestroyDescriptorSetLayout(d, dsl_res, nullptr);
    vkDestroyPipeline(d, pipe_hiz, nullptr);    vkDestroyPipelineLayout(d, pl_hiz, nullptr);    vkDestroyDescriptorSetLayout(d, dsl_hiz, nullptr);
    vkDestroyPipeline(d, pipe_vis, nullptr);    vkDestroyPipelineLayout(d, pl_vis, nullptr);    vkDestroyDescriptorSetLayout(d, dsl_vis, nullptr);
    vkDestroyPipeline(d, pipe_p2prep, nullptr); vkDestroyPipelineLayout(d, pl_p2prep, nullptr); vkDestroyDescriptorSetLayout(d, dsl_p2prep, nullptr);
    vkDestroyPipeline(d, pipe_cull, nullptr);   vkDestroyPipelineLayout(d, pl_cull, nullptr);   vkDestroyDescriptorSetLayout(d, dsl_cull, nullptr);
    vkDestroyDescriptorPool(d, pool, nullptr);
    vkDestroyFramebuffer(d, fb_p1, nullptr); vkDestroyFramebuffer(d, fb_p2, nullptr);
    vkDestroyRenderPass(d, rp_p1, nullptr);  vkDestroyRenderPass(d, rp_p2, nullptr);
    vk.destroy_texture(t_vis); vk.destroy_texture(t_dep); vk.destroy_texture(t_oid); vk.destroy_texture(t_out);
    vk.destroy_texture(t_hiz[0]); vk.destroy_texture(t_hiz[1]); vk.destroy_texture(t_font);
    vk.destroy_buffer(b_verts); vk.destroy_buffer(b_inst); vk.destroy_buffer(b_ml); vk.destroy_buffer(b_mlv);
    vk.destroy_buffer(b_mlt); vk.destroy_buffer(b_owners); vk.destroy_buffer(b_lights);
    vk.destroy_buffer(b_tasks); vk.destroy_buffer(b_p2cand); vk.destroy_buffer(b_indir1); vk.destroy_buffer(b_indir2);
    vk.destroy_buffer(b_ubo); vk.destroy_buffer(b_stats);
    vk.destroy_buffer(b_hud_hdr); vk.destroy_buffer(b_hud_pan); vk.destroy_buffer(b_hud_gly);
    return res;
}

void write_metrics_json(const std::string& path,
                        const DeviceCapabilities& caps,
                        const SceneData& scene,
                        const PipelineBenchResult& p1080_trad,
                        const PipelineBenchResult& p1080_w1b,
                        const PipelineBenchResult& p1080_vis,
                        const PipelineBenchResult& p1080_motion,
                        const PipelineBenchResult& p4k_trad,
                        const PipelineBenchResult& p4k_w1b,
                        const PipelineBenchResult& p4k_vis,
                        const DeterminismResult& det,
                        const HotReloadBenchResult& hr) {
    std::ofstream o(path);
    o << std::fixed << std::setprecision(4);
    auto write_pipe = [&](const PipelineBenchResult& r, bool comma) {
        o << "    \"" << r.mode << "_" << r.height << "p\": {\n";
        o << "      \"width\": " << r.width << ", \"height\": " << r.height << ", \"frames\": " << r.frames << ",\n";
        o << "      \"cpu_draw_calls\": " << r.cpu_draw_calls << ",\n";
        o << "      \"cpu_record_avg_ms\": " << r.cpu_record_avg_ms << ",\n";
        o << "      \"gpu_total_avg_ms\": " << r.gpu_total_avg_ms << ",\n";
        o << "      \"gpu_total_median_ms\": " << r.gpu_total_median_ms << ",\n";
        o << "      \"gpu_total_p99_ms\": " << r.gpu_total_p99_ms << ",\n";
        o << "      \"gpu_median_fps\": " << r.gpu_median_fps << ",\n";
        o << "      \"passes_avg_ms\": {\n";
        for (size_t i = 0; i < r.passes_avg.size(); ++i) {
            o << "        \"" << r.passes_avg[i].name << "\": " << r.passes_avg[i].gpu_ms
              << (i + 1 < r.passes_avg.size() ? ",\n" : "\n");
        }
        o << "      },\n";
        o << "      \"culling\": {\n";
        o << "        \"frustum_culled_pct\": " << r.frustum_cull_pct << ",\n";
        o << "        \"cone_culled_pct\": " << r.cone_cull_pct << ",\n";
        o << "        \"hiz_culled_pct\": " << r.hiz_cull_pct << ",\n";
        o << "        \"total_culled_pct\": " << r.total_cull_pct << ",\n";
        o << "        \"visible_meshlets\": " << r.last_stats.visible_meshlets << ",\n";
        o << "        \"visible_triangles\": " << r.last_stats.visible_triangles << ",\n";
        o << "        \"hiz_pass1_occluded\": " << r.last_stats.hiz_pass1_occluded << ",\n";
        o << "        \"hiz_pass2_disoccluded\": " << r.last_stats.hiz_pass2_disoccluded << ",\n";
        o << "        \"hiz_final_culled\": " << r.last_stats.hiz_final_culled << "\n";
        o << "      },\n";
        o << "      \"vram_mib\": {\n";
        o << "        \"total\": " << (double)r.vram.total_bytes / (1024.0 * 1024.0) << ",\n";
        o << "        \"geometry\": " << (double)r.vram.geometry_bytes / (1024.0 * 1024.0) << ",\n";
        o << "        \"targets\": " << (double)r.vram.targets_bytes / (1024.0 * 1024.0) << ",\n";
        o << "        \"hiz\": " << (double)r.vram.hiz_bytes / (1024.0 * 1024.0) << ",\n";
        o << "        \"misc\": " << (double)r.vram.misc_bytes / (1024.0 * 1024.0) << "\n";
        o << "      },\n";
        o << "      \"observation\": {\n";
        o << "        \"frame_sha256\": \"" << r.obs.frame_sha256 << "\",\n";
        o << "        \"visbuf_sha256\": \"" << r.obs.visbuf_sha256 << "\",\n";
        o << "        \"object_id_sha256\": \"" << r.obs.object_id_sha256 << "\",\n";
        o << "        \"depth_sha256\": \"" << r.obs.depth_sha256 << "\",\n";
        o << "        \"nan_inf_count\": " << r.obs.nan_inf_count << ",\n";
        o << "        \"unique_objects\": " << r.obs.unique_objects << ",\n";
        o << "        \"coverage_pct\": " << r.obs.coverage_pct << ",\n";
        o << "        \"depth_min\": " << r.obs.depth_min << ", \"depth_max\": " << r.obs.depth_max << "\n";
        o << "      }\n";
        o << "    }" << (comma ? ",\n" : "\n");
    };

    o << "{\n";
    o << "  \"device\": {\n";
    o << "    \"name\": \"" << caps.device_name << "\",\n";
    o << "    \"backend\": \"" << caps.backend_name << "\",\n";
    o << "    \"vulkan_api\": \"" << caps.api_major << "." << caps.api_minor << "." << caps.api_patch << "\",\n";
    o << "    \"zero_virtual_rhi\": true,\n";
    o << "    \"max_mesh_output_vertices\": " << caps.max_mesh_output_vertices << ",\n";
    o << "    \"max_mesh_output_primitives\": " << caps.max_mesh_output_primitives << "\n";
    o << "  },\n";
    o << "  \"scene\": {\n";
    o << "    \"archetypes\": " << scene.archetypes.size() << ",\n";
    o << "    \"instances\": " << scene.instance_count << ",\n";
    o << "    \"unique_triangles\": " << scene.unique_triangles << ",\n";
    o << "    \"total_instanced_triangles\": " << scene.total_instanced_triangles << ",\n";
    o << "    \"dynamic_lights\": " << MAX_LIGHTS << ",\n";
    o << "    \"meshopt_unique_meshlets\": " << scene.pack_meshopt.meshlets.size() << ",\n";
    o << "    \"meshopt_instanced_meshlets\": " << scene.pack_meshopt.total_instanced_meshlets << ",\n";
    o << "    \"meshopt_avg_tris_per_meshlet\": " << scene.pack_meshopt.avg_tris_per_meshlet << ",\n";
    o << "    \"meshopt_avg_verts_per_meshlet\": " << scene.pack_meshopt.avg_verts_per_meshlet << ",\n";
    o << "    \"meshopt_build_ms\": " << scene.pack_meshopt.build_ms << ",\n";
    o << "    \"w1b_morton_unique_meshlets\": " << scene.pack_w1b.meshlets.size() << ",\n";
    o << "    \"w1b_morton_instanced_meshlets\": " << scene.pack_w1b.total_instanced_meshlets << ",\n";
    o << "    \"w1b_morton_avg_tris_per_meshlet\": " << scene.pack_w1b.avg_tris_per_meshlet << ",\n";
    o << "    \"w1b_morton_build_ms\": " << scene.pack_w1b.build_ms << "\n";
    o << "  },\n";
    o << "  \"pipelines\": {\n";
    write_pipe(p1080_trad, true);
    write_pipe(p1080_w1b, true);
    write_pipe(p1080_vis, true);
    write_pipe(p4k_trad, true);
    write_pipe(p4k_w1b, true);
    write_pipe(p4k_vis, false);
    o << "  },\n";
    o << "  \"motion_disocclusion_check_1080p\": {\n";
    o << "    \"frames\": " << p1080_motion.frames << ",\n";
    o << "    \"gpu_total_median_ms\": " << p1080_motion.gpu_total_median_ms << ",\n";
    o << "    \"hiz_pass1_occluded\": " << p1080_motion.last_stats.hiz_pass1_occluded << ",\n";
    o << "    \"hiz_pass2_disoccluded\": " << p1080_motion.last_stats.hiz_pass2_disoccluded << ",\n";
    o << "    \"hiz_final_culled\": " << p1080_motion.last_stats.hiz_final_culled << "\n";
    o << "  },\n";
    o << "  \"hud_validation\": {\n";
    o << "    \"overlap_count\": " << p1080_vis.hud_val.overlap_count << ",\n";
    o << "    \"out_of_bounds_count\": " << p1080_vis.hud_val.out_of_bounds_count << ",\n";
    o << "    \"min_wcag_contrast\": " << p1080_vis.hud_val.min_wcag_contrast << ",\n";
    o << "    \"passed\": " << (p1080_vis.hud_val.passed ? "true" : "false") << ",\n";
    o << "    \"hud_1080p_avg_ms\": " << p1080_vis.passes_avg.back().gpu_ms << ",\n";
    o << "    \"hud_4k_avg_ms\": " << p4k_vis.passes_avg.back().gpu_ms << "\n";
    o << "  },\n";
    o << "  \"determinism\": {\n";
    o << "    \"runs_1080p\": " << det.runs_1080p << ",\n";
    o << "    \"runs_4k\": " << det.runs_4k << ",\n";
    o << "    \"bit_identical_1080p\": " << (det.bit_identical_1080p ? "true" : "false") << ",\n";
    o << "    \"bit_identical_4k\": " << (det.bit_identical_4k ? "true" : "false") << ",\n";
    o << "    \"visbuf_identical_1080p\": " << (det.visbuf_identical_1080p ? "true" : "false") << ",\n";
    o << "    \"object_id_identical_1080p\": " << (det.object_id_identical_1080p ? "true" : "false") << ",\n";
    o << "    \"depth_identical_1080p\": " << (det.depth_identical_1080p ? "true" : "false") << ",\n";
    o << "    \"ref_frame_sha256_1080p\": \"" << det.ref_frame_sha256_1080p << "\",\n";
    o << "    \"ref_visbuf_sha256_1080p\": \"" << det.ref_visbuf_sha256_1080p << "\",\n";
    o << "    \"ref_objid_sha256_1080p\": \"" << det.ref_objid_sha256_1080p << "\",\n";
    o << "    \"ref_depth_sha256_1080p\": \"" << det.ref_depth_sha256_1080p << "\",\n";
    o << "    \"ref_frame_sha256_4k\": \"" << det.ref_frame_sha256_4k << "\"\n";
    o << "  },\n";
    o << "  \"shader_hot_reload_e2e\": {\n";
    o << "    \"compiler\": \"libshaderc (in-process glslang + SPIRV-Tools)\",\n";
    o << "    \"cold_samples\": " << hr.cold_samples << ",\n";
    o << "    \"warm_samples\": " << hr.warm_samples << ",\n";
    o << "    \"cold_compile_median_ms\": " << hr.cold_compile_median_ms << ",\n";
    o << "    \"cold_analyze_median_ms\": " << hr.cold_analyze_median_ms << ",\n";
    o << "    \"cold_pso_median_ms\": " << hr.cold_pso_median_ms << ",\n";
    o << "    \"cold_rerender_median_ms\": " << hr.cold_rerender_median_ms << ",\n";
    o << "    \"cold_e2e_median_ms\": " << hr.cold_e2e_median_ms << ",\n";
    o << "    \"cold_e2e_p95_ms\": " << hr.cold_e2e_p95_ms << ",\n";
    o << "    \"warm_e2e_median_ms\": " << hr.warm_e2e_median_ms << ",\n";
    o << "    \"warm_e2e_p95_ms\": " << hr.warm_e2e_p95_ms << ",\n";
    o << "    \"invalid_shader_rollback_ok\": " << (hr.invalid_shader_rollback_ok ? "true" : "false") << ",\n";
    o << "    \"before_sha256\": \"" << hr.before_sha256 << "\",\n";
    o << "    \"after_sha256\": \"" << hr.after_sha256 << "\",\n";
    o << "    \"after_nan_inf\": " << hr.after_nan_inf << ",\n";
    o << "    \"spirv_static\": {\n";
    o << "      \"id_bound\": " << hr.last_spirv_metrics.id_bound << ",\n";
    o << "      \"total_instructions\": " << hr.last_spirv_metrics.total_instructions << ",\n";
    o << "      \"alu_ops\": " << hr.last_spirv_metrics.alu_ops << ",\n";
    o << "      \"tex_sample_ops\": " << hr.last_spirv_metrics.tex_sample_ops << ",\n";
    o << "      \"branch_ops\": " << hr.last_spirv_metrics.branch_ops << ",\n";
    o << "      \"register_pressure_tier\": " << hr.last_spirv_metrics.register_pressure_tier << "\n";
    o << "    }\n";
    o << "  }\n";
    o << "}\n";
}

} // namespace

int main(int argc, char** argv) {
    std::string out_dir = (argc > 1) ? argv[1] : "out";
    std::filesystem::create_directories(out_dir);

    VulkanDevice dev;
    dev.native().init();
    const auto& caps = dev.caps();
    std::printf("[ae::gfx] Device: %s | Vulkan %u.%u.%u | MaxMeshVerts=%u MaxMeshPrims=%u | ZeroVirtualRHI=%d\n",
                caps.device_name.c_str(), caps.api_major, caps.api_minor, caps.api_patch,
                caps.max_mesh_output_vertices, caps.max_mesh_output_primitives,
                static_cast<int>(kZeroVirtualOverhead<VulkanBackend>));

    SceneData scene = build_deterministic_scene();
    std::vector<GpuLight> lights;
    build_scene_lights(1.5f, lights);

    std::printf("[scene] Archetypes=%zu Instances=%u UniqueTris=%llu TotalInstancedTris=%llu\n",
                scene.archetypes.size(), scene.instance_count,
                (unsigned long long)scene.unique_triangles,
                (unsigned long long)scene.total_instanced_triangles);
    std::printf("[meshlet] meshoptimizer: %zu unique / %llu instanced | avg %.2f tris/ml, %.2f verts/ml (build %.1f ms)\n",
                scene.pack_meshopt.meshlets.size(),
                (unsigned long long)scene.pack_meshopt.total_instanced_meshlets,
                scene.pack_meshopt.avg_tris_per_meshlet,
                scene.pack_meshopt.avg_verts_per_meshlet,
                scene.pack_meshopt.build_ms);
    std::printf("[meshlet] w1b-morton:    %zu unique / %llu instanced | avg %.2f tris/ml, %.2f verts/ml (build %.1f ms)\n",
                scene.pack_w1b.meshlets.size(),
                (unsigned long long)scene.pack_w1b.total_instanced_meshlets,
                scene.pack_w1b.avg_tris_per_meshlet,
                scene.pack_w1b.avg_verts_per_meshlet,
                scene.pack_w1b.build_ms);

    // 1. 1080p Head-to-Head (120 frames each)
    std::printf("\n--- Running 1080p (1920x1080, 120 frames) ---\n");
    auto p1080_trad = run_gbuffer_pipeline(dev, scene, lights, false, 1920, 1080, 120);
    auto p1080_w1b  = run_gbuffer_pipeline(dev, scene, lights, true,  1920, 1080, 120);
    HotReloadBenchResult hr{};
    std::vector<uint8_t> hr_split_rgba;
    auto p1080_vis  = run_visbuf_hiz_pipeline(dev, scene, lights, 1920, 1080, 120, true, true, false, &hr, &hr_split_rgba);
    auto p1080_mot  = run_visbuf_hiz_pipeline(dev, scene, lights, 1920, 1080, 24,  false, false, true);

    // 2. Native 4K Head-to-Head (60 frames each)
    std::printf("\n--- Running 4K (3840x2160, 60 frames) ---\n");
    auto p4k_trad = run_gbuffer_pipeline(dev, scene, lights, false, 3840, 2160, 60);
    auto p4k_w1b  = run_gbuffer_pipeline(dev, scene, lights, true,  3840, 2160, 60);
    auto p4k_vis  = run_visbuf_hiz_pipeline(dev, scene, lights, 3840, 2160, 60, false, true, false);

    // 3. Pixel Determinism Verification (5 independent cold pipeline runs @ 1080p, 3 @ 4K)
    std::printf("\n--- Verifying 100%% Pixel Determinism (5x 1080p, 3x 4K) ---\n");
    DeterminismResult det{};
    det.runs_1080p = 5;
    det.runs_4k = 3;
    det.ref_frame_sha256_1080p  = p1080_vis.obs.frame_sha256;
    det.ref_visbuf_sha256_1080p = p1080_vis.obs.visbuf_sha256;
    det.ref_objid_sha256_1080p  = p1080_vis.obs.object_id_sha256;
    det.ref_depth_sha256_1080p  = p1080_vis.obs.depth_sha256;
    det.ref_frame_sha256_4k     = p4k_vis.obs.frame_sha256;
    det.bit_identical_1080p = det.visbuf_identical_1080p = det.object_id_identical_1080p = det.depth_identical_1080p = true;
    det.bit_identical_4k = true;

    for (uint32_t r = 1; r < det.runs_1080p; ++r) {
        auto chk = run_visbuf_hiz_pipeline(dev, scene, lights, 1920, 1080, 4, false, true, false);
        if (chk.obs.frame_sha256     != det.ref_frame_sha256_1080p)  det.bit_identical_1080p = false;
        if (chk.obs.visbuf_sha256    != det.ref_visbuf_sha256_1080p) det.visbuf_identical_1080p = false;
        if (chk.obs.object_id_sha256 != det.ref_objid_sha256_1080p)  det.object_id_identical_1080p = false;
        if (chk.obs.depth_sha256     != det.ref_depth_sha256_1080p)  det.depth_identical_1080p = false;
    }
    for (uint32_t r = 1; r < det.runs_4k; ++r) {
        auto chk = run_visbuf_hiz_pipeline(dev, scene, lights, 3840, 2160, 4, false, false, false);
        if (chk.obs.frame_sha256 != det.ref_frame_sha256_4k) det.bit_identical_4k = false;
    }

    // Print summary table
    auto print_row = [](const PipelineBenchResult& r) {
        std::printf("  %-20s %4ux%-4u | med %6.3f ms (%6.1f FPS) p99 %6.3f ms | VRAM %6.1f MiB | cull %5.1f%% (HiZ %4.1f%%) | NaN:%u\n",
                    r.mode.c_str(), r.width, r.height, r.gpu_total_median_ms, r.gpu_median_fps, r.gpu_total_p99_ms,
                    (double)r.vram.total_bytes / (1024.0 * 1024.0), r.total_cull_pct, r.hiz_cull_pct, r.obs.nan_inf_count);
    };
    std::printf("\n=== SUMMARY ===\n");
    print_row(p1080_trad); print_row(p1080_w1b); print_row(p1080_vis);
    print_row(p4k_trad);   print_row(p4k_w1b);   print_row(p4k_vis);
    std::printf("  Motion Pass2 Disocc: pass1_occ=%u pass2_disocc=%u final_culled=%u\n",
                p1080_mot.last_stats.hiz_pass1_occluded, p1080_mot.last_stats.hiz_pass2_disoccluded, p1080_mot.last_stats.hiz_final_culled);
    std::printf("  HUD SDF: 1080p=%.4f ms, 4K=%.4f ms | overlap=%u | min_wcag=%.2f:1 | passed=%d\n",
                p1080_vis.passes_avg.back().gpu_ms, p4k_vis.passes_avg.back().gpu_ms,
                p1080_vis.hud_val.overlap_count, p1080_vis.hud_val.min_wcag_contrast, (int)p1080_vis.hud_val.passed);
    std::printf("  Determinism: 1080p=%d (vis=%d oid=%d dep=%d) | 4K=%d\n",
                (int)det.bit_identical_1080p, (int)det.visbuf_identical_1080p,
                (int)det.object_id_identical_1080p, (int)det.depth_identical_1080p, (int)det.bit_identical_4k);
    std::printf("  Hot-Reload E2E: cold_med=%.2f ms (compile=%.2f analyze=%.3f pso=%.2f rerender=%.2f) p95=%.2f ms | warm_med=%.2f ms p95=%.2f ms | rollback=%d\n",
                hr.cold_e2e_median_ms, hr.cold_compile_median_ms, hr.cold_analyze_median_ms, hr.cold_pso_median_ms,
                hr.cold_rerender_median_ms, hr.cold_e2e_p95_ms, hr.warm_e2e_median_ms, hr.warm_e2e_p95_ms,
                (int)hr.invalid_shader_rollback_ok);

    // Save 4 required PNGs + METRICS.json
    write_png_rgba8(out_dir + "/visbuf_1080p.png", 1920, 1080, p1080_vis.final_rgba.data());
    write_png_rgba8(out_dir + "/visbuf_4k.png", 3840, 2160, p4k_vis.final_rgba.data());
    write_png_rgba8(out_dir + "/meshlet_hiz_debug.png", 1920, 1080, p1080_vis.debug_rgba.data());
    write_png_rgba8(out_dir + "/hotreload_before_after.png", 1920, 1080, hr_split_rgba.data());
    write_metrics_json(out_dir + "/METRICS.json", caps, scene,
                       p1080_trad, p1080_w1b, p1080_vis, p1080_mot,
                       p4k_trad, p4k_w1b, p4k_vis, det, hr);

    std::printf("[done] Wrote PNGs & METRICS.json to %s/\n", out_dir.c_str());
    return 0;
}
