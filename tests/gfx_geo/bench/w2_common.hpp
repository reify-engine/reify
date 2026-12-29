#pragma once
// Wave 2 Track B (det-w2-gfx-geo) Verification Suite — Shared Types & Helpers

#include "ae/gfx/rhi.hpp"
#include "ae/gfx/rhi_metal_abi.hpp"
#include "ae/gfx/rhi_vulkan.hpp"
#include "ae/gfx/scene.hpp"
#include "ae/shade/hot_reload.hpp"

#include <png.h>
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <numeric>
#include <sstream>
#include <string>
#include <vector>

namespace ae::w2 {

#define W2_VK_OK(expr) do { \
    VkResult _r = (expr); \
    if (_r != VK_SUCCESS) { \
        std::fprintf(stderr, "[w2_suite] Vulkan error %d at %s:%d: %s\n", (int)_r, __FILE__, __LINE__, #expr); \
        std::exit(1); \
    } \
} while (0)

constexpr float kPi = 3.14159265358979323846f;

inline std::string json_esc(const std::string& s) {
    std::string o;
    o.reserve(s.size() + 8);
    for (char c : s) {
        if (c == '\\') o += "\\\\";
        else if (c == '"') o += "\\\"";
        else if (c == '\n') o += "\\n";
        else if (c == '\r') o += "\\r";
        else o.push_back(c);
    }
    return o;
}

inline bool write_png_rgba8(const std::string& path, uint32_t w, uint32_t h, const uint8_t* rgba) {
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

inline bool write_png_rgb8(const std::string& path, uint32_t w, uint32_t h, const uint8_t* rgb) {
    std::vector<uint8_t> rgba(static_cast<size_t>(w) * h * 4, 255);
    for (size_t i = 0; i < static_cast<size_t>(w) * h; ++i) {
        rgba[4 * i + 0] = rgb[3 * i + 0];
        rgba[4 * i + 1] = rgb[3 * i + 1];
        rgba[4 * i + 2] = rgb[3 * i + 2];
    }
    return write_png_rgba8(path, w, h, rgba.data());
}

inline bool decode_png_memory_rgba8(const uint8_t* bytes, size_t len,
                                    uint32_t& outW, uint32_t& outH, std::vector<uint8_t>& outRgba) {
    struct Reader { const uint8_t* p; size_t sz; size_t off; };
    Reader rdr{bytes, len, 0};
    png_structp png = png_create_read_struct(PNG_LIBPNG_VER_STRING, nullptr, nullptr, nullptr);
    if (!png) return false;
    png_infop info = png_create_info_struct(png);
    if (!info || setjmp(png_jmpbuf(png))) {
        png_destroy_read_struct(&png, &info, nullptr);
        return false;
    }
    png_set_read_fn(png, &rdr, [](png_structp p, png_bytep dst, png_size_t n) {
        auto* r = static_cast<Reader*>(png_get_io_ptr(p));
        if (r->off + n > r->sz) png_error(p, "PNG EOF");
        std::memcpy(dst, r->p + r->off, n);
        r->off += n;
    });
    png_read_info(png, info);
    outW = png_get_image_width(png, info);
    outH = png_get_image_height(png, info);
    int ctype = png_get_color_type(png, info);
    int depth = png_get_bit_depth(png, info);
    if (depth == 16) png_set_strip_16(png);
    if (ctype == PNG_COLOR_TYPE_PALETTE) png_set_palette_to_rgb(png);
    if (ctype == PNG_COLOR_TYPE_GRAY && depth < 8) png_set_expand_gray_1_2_4_to_8(png);
    if (png_get_valid(png, info, PNG_INFO_tRNS)) png_set_tRNS_to_alpha(png);
    if (ctype == PNG_COLOR_TYPE_RGB || ctype == PNG_COLOR_TYPE_GRAY || ctype == PNG_COLOR_TYPE_PALETTE)
        png_set_filler(png, 0xFF, PNG_FILLER_AFTER);
    if (ctype == PNG_COLOR_TYPE_GRAY || ctype == PNG_COLOR_TYPE_GRAY_ALPHA)
        png_set_gray_to_rgb(png);
    png_read_update_info(png, info);

    outRgba.resize(static_cast<size_t>(outW) * outH * 4);
    std::vector<png_bytep> rows(outH);
    for (uint32_t y = 0; y < outH; ++y) rows[y] = outRgba.data() + static_cast<size_t>(y) * outW * 4;
    png_read_image(png, rows.data());
    png_destroy_read_struct(&png, &info, nullptr);
    return true;
}

inline std::string read_text_file(const std::string& path) {
    std::ifstream ifs(path);
    if (!ifs) {
        std::fprintf(stderr, "[w2_suite] Cannot open file: %s\n", path.c_str());
        std::exit(1);
    }
    std::ostringstream oss;
    oss << ifs.rdbuf();
    return oss.str();
}

inline double percentile(std::vector<double> v, double p) {
    if (v.empty()) return 0.0;
    std::sort(v.begin(), v.end());
    double idx = p * static_cast<double>(v.size() - 1);
    size_t lo = static_cast<size_t>(std::floor(idx));
    size_t hi = std::min(v.size() - 1, lo + 1);
    double f = idx - static_cast<double>(lo);
    return v[lo] * (1.0 - f) + v[hi] * f;
}

inline double mean_of(const std::vector<double>& v) {
    if (v.empty()) return 0.0;
    return std::accumulate(v.begin(), v.end(), 0.0) / static_cast<double>(v.size());
}

inline ae::gfx::Mat4 mat4_invert(const ae::gfx::Mat4& in) {
    double a[4][8]{};
    for (int r = 0; r < 4; ++r) {
        for (int c = 0; c < 4; ++c) a[r][c] = in.m[c * 4 + r];
        a[r][4 + r] = 1.0;
    }
    for (int col = 0; col < 4; ++col) {
        int piv = col;
        for (int r = col + 1; r < 4; ++r)
            if (std::fabs(a[r][col]) > std::fabs(a[piv][col])) piv = r;
        for (int k = 0; k < 8; ++k) std::swap(a[col][k], a[piv][k]);
        double div = a[col][col];
        for (int k = 0; k < 8; ++k) a[col][k] /= div;
        for (int r = 0; r < 4; ++r) {
            if (r == col) continue;
            double f = a[r][col];
            for (int k = 0; k < 8; ++k) a[r][k] -= f * a[col][k];
        }
    }
    ae::gfx::Mat4 out{};
    for (int r = 0; r < 4; ++r)
        for (int c = 0; c < 4; ++c)
            out.m[c * 4 + r] = static_cast<float>(a[r][4 + c]);
    return out;
}

// Vulkan descriptor helpers
inline VkDescriptorSetLayout make_dsl(VkDevice dev, const std::vector<VkDescriptorSetLayoutBinding>& b) {
    VkDescriptorSetLayoutCreateInfo ci{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO};
    ci.bindingCount = static_cast<uint32_t>(b.size());
    ci.pBindings = b.data();
    VkDescriptorSetLayout out = VK_NULL_HANDLE;
    W2_VK_OK(vkCreateDescriptorSetLayout(dev, &ci, nullptr, &out));
    return out;
}

inline VkPipelineLayout make_pipe_layout(VkDevice dev, VkDescriptorSetLayout dsl,
                                         uint32_t pc_bytes = 0, VkShaderStageFlags pc_stages = 0) {
    VkPushConstantRange pcr{pc_stages, 0, pc_bytes};
    VkPipelineLayoutCreateInfo ci{VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO};
    ci.setLayoutCount = 1;
    ci.pSetLayouts = &dsl;
    if (pc_bytes > 0) { ci.pushConstantRangeCount = 1; ci.pPushConstantRanges = &pcr; }
    VkPipelineLayout out = VK_NULL_HANDLE;
    W2_VK_OK(vkCreatePipelineLayout(dev, &ci, nullptr, &out));
    return out;
}

inline VkPipeline make_compute_pipe(ae::gfx::VulkanBackend& vk, VkPipelineLayout layout, const std::string& spv_name) {
    VkShaderModule mod = vk.load_spv_file(std::string(AE_SHADER_SPV_DIR) + "/" + spv_name);
    VkComputePipelineCreateInfo ci{VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO};
    ci.stage.sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
    ci.stage.stage = VK_SHADER_STAGE_COMPUTE_BIT;
    ci.stage.module = mod;
    ci.stage.pName = "main";
    ci.layout = layout;
    VkPipeline p = VK_NULL_HANDLE;
    W2_VK_OK(vkCreateComputePipelines(vk.device(), vk.pipe_cache(), 1, &ci, nullptr, &p));
    vkDestroyShaderModule(vk.device(), mod, nullptr);
    return p;
}

inline VkDescriptorPool make_desc_pool(VkDevice dev, uint32_t max_sets) {
    VkDescriptorPoolSize sizes[] = {
        {VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER,         64},
        {VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,         256},
        {VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 128},
        {VK_DESCRIPTOR_TYPE_STORAGE_IMAGE,          128},
    };
    VkDescriptorPoolCreateInfo ci{VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO};
    ci.maxSets = max_sets;
    ci.poolSizeCount = static_cast<uint32_t>(std::size(sizes));
    ci.pPoolSizes = sizes;
    VkDescriptorPool pool = VK_NULL_HANDLE;
    W2_VK_OK(vkCreateDescriptorPool(dev, &ci, nullptr, &pool));
    return pool;
}

inline VkDescriptorSet alloc_ds(VkDevice dev, VkDescriptorPool pool, VkDescriptorSetLayout dsl) {
    VkDescriptorSetAllocateInfo ai{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO};
    ai.descriptorPool = pool;
    ai.descriptorSetCount = 1;
    ai.pSetLayouts = &dsl;
    VkDescriptorSet ds = VK_NULL_HANDLE;
    W2_VK_OK(vkAllocateDescriptorSets(dev, &ai, &ds));
    return ds;
}

inline void write_buf_ds(VkDevice dev, VkDescriptorSet ds, uint32_t binding, VkDescriptorType type, VkBuffer buf) {
    VkDescriptorBufferInfo bi{buf, 0, VK_WHOLE_SIZE};
    VkWriteDescriptorSet w{VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET};
    w.dstSet = ds; w.dstBinding = binding; w.descriptorCount = 1;
    w.descriptorType = type; w.pBufferInfo = &bi;
    vkUpdateDescriptorSets(dev, 1, &w, 0, nullptr);
}

inline void write_img_ds(VkDevice dev, VkDescriptorSet ds, uint32_t binding, VkDescriptorType type,
                         VkImageView view, VkImageLayout layout, VkSampler sampler = VK_NULL_HANDLE) {
    VkDescriptorImageInfo ii{sampler, view, layout};
    VkWriteDescriptorSet w{VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET};
    w.dstSet = ds; w.dstBinding = binding; w.descriptorCount = 1;
    w.descriptorType = type; w.pImageInfo = &ii;
    vkUpdateDescriptorSets(dev, 1, &w, 0, nullptr);
}

// =========================================================================
// Structured Output Packets across W2-B Modules
// =========================================================================
struct GeoPosesSuiteResult {
    bool p1_05_passed = false;
    bool p1_06_passed = false;
    std::string heroGlbPath;
    std::string bossGlbPath;
    std::string heroGlbSha256;
    std::string bossGlbSha256;
    std::string p1_05_json;
    std::string p1_06_json;
};

struct GpuSkinningSuiteResult {
    bool p0_07_passed = false;
    std::string p0_07_json;
};

struct GfxSuiteResult {
    bool p0_06_passed = false;
    bool p1_03_passed = false;
    bool p1_04_passed = false;
    std::string p0_06_json;
    std::string p1_03_json;
    std::string p1_04_json;
};

GeoPosesSuiteResult run_p1_05_and_p1_06(const std::filesystem::path& recipeDir,
                                        const std::filesystem::path& outDir,
                                        int numThreads);

GpuSkinningSuiteResult run_p0_07_gpu_skinning(ae::gfx::VulkanDevice& dev,
                                              const std::string& heroGlbPath,
                                              const std::string& bossGlbPath,
                                              const std::filesystem::path& outDir);

GfxSuiteResult run_p0_06_and_p1_03_04(ae::gfx::VulkanDevice& dev,
                                      const std::filesystem::path& outDir);

} // namespace ae::w2
