#include <shaderc/shaderc.hpp>
#include "ae/shade/hot_reload.hpp"
#include <algorithm>
#include <chrono>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <set>
#include <sstream>

namespace ae::shade {

namespace fs = std::filesystem;

namespace {

std::string normalize_rel_path(const std::string& p) {
    if (p.empty()) return {};
    fs::path np = fs::path(p).lexically_normal();
    std::string s = np.generic_string();
    if (s.rfind("./", 0) == 0) s.erase(0, 2);
    return s;
}

// Strip C/C++/GLSL comments while preserving newlines so commented-out #include directives are ignored.
std::string strip_glsl_comments(const std::string& src) {
    std::string out;
    out.reserve(src.size());
    size_t n = src.size();
    for (size_t i = 0; i < n; ) {
        if (i + 1 < n && src[i] == '/' && src[i + 1] == '/') {
            i += 2;
            while (i < n && src[i] != '\n') ++i;
        } else if (i + 1 < n && src[i] == '/' && src[i + 1] == '*') {
            i += 2;
            while (i + 1 < n && !(src[i] == '*' && src[i + 1] == '/')) {
                if (src[i] == '\n') out.push_back('\n');
                ++i;
            }
            if (i + 1 < n) i += 2;
        } else {
            out.push_back(src[i++]);
        }
    }
    return out;
}

// Extract all `#include "..."` or `#include <...>` targets from comment-stripped GLSL source.
std::vector<std::string> extract_include_directives(const std::string& src) {
    std::vector<std::string> out;
    std::string clean = strip_glsl_comments(src);
    std::istringstream iss(clean);
    std::string line;
    while (std::getline(iss, line)) {
        size_t p = line.find_first_not_of(" \t\r");
        if (p == std::string::npos || line[p] != '#') continue;
        ++p;
        while (p < line.size() && (line[p] == ' ' || line[p] == '\t')) ++p;
        if (line.compare(p, 7, "include") != 0) continue;
        p += 7;
        if (p >= line.size() || (line[p] != ' ' && line[p] != '\t' && line[p] != '"' && line[p] != '<')) continue;
        while (p < line.size() && (line[p] == ' ' || line[p] == '\t')) ++p;
        if (p >= line.size()) continue;
        char open = line[p];
        char close = (open == '"') ? '"' : (open == '<' ? '>' : '\0');
        if (close == '\0') continue;
        size_t end = line.find(close, p + 1);
        if (end != std::string::npos && end > p + 1) {
            out.push_back(line.substr(p + 1, end - (p + 1)));
        }
    }
    return out;
}

class CanonicalIncluder final : public shaderc::CompileOptions::IncluderInterface {
public:
    CanonicalIncluder(const std::string& base_dir,
                      const std::unordered_map<std::string, std::string>& cache)
        : base_dir_(base_dir), cache_(cache) {}

    shaderc_include_result* GetInclude(const char* requested_source,
                                       shaderc_include_type type,
                                       const char* requesting_source, size_t) override {
        auto* res = new shaderc_include_result{};
        auto* holder = new std::pair<std::string, std::string>();

        std::string req_raw = requested_source ? requested_source : "";
        std::string parent_dir;
        if (type == shaderc_include_type_relative && requesting_source && requesting_source[0] != '\0') {
            fs::path rp = fs::path(normalize_rel_path(requesting_source)).parent_path();
            parent_dir = rp.generic_string();
        }

        std::string cand_rel = parent_dir.empty()
            ? normalize_rel_path(req_raw)
            : normalize_rel_path((fs::path(parent_dir) / req_raw).generic_string());
        std::string cand_root = normalize_rel_path(req_raw);

        bool found = false;
        // 1. Check in-memory cache (relative canonical path first, then root-relative canonical path)
        if (auto it = cache_.find(cand_rel); it != cache_.end()) {
            holder->first = cand_rel;
            holder->second = it->second;
            found = true;
        } else if (auto it2 = cache_.find(cand_root); it2 != cache_.end()) {
            holder->first = cand_root;
            holder->second = it2->second;
            found = true;
        }

        // 2. Check filesystem under base_dir_
        if (!found) {
            std::vector<std::string> try_paths = {cand_rel};
            if (cand_root != cand_rel) try_paths.push_back(cand_root);
            for (const auto& rel : try_paths) {
                fs::path full = fs::path(base_dir_) / rel;
                std::ifstream ifs(full, std::ios::binary);
                if (ifs) {
                    std::ostringstream oss;
                    oss << ifs.rdbuf();
                    holder->first = rel;
                    holder->second = oss.str();
                    found = true;
                    break;
                }
            }
        }

        if (!found) {
            holder->first.clear();
            holder->second = std::string("Include not found: ") + req_raw;
        }

        res->source_name = holder->first.c_str();
        res->source_name_length = holder->first.size();
        res->content = holder->second.c_str();
        res->content_length = holder->second.size();
        res->user_data = holder;
        return res;
    }

    void ReleaseInclude(shaderc_include_result* data) override {
        delete static_cast<std::pair<std::string, std::string>*>(data->user_data);
        delete data;
    }

private:
    const std::string& base_dir_;
    const std::unordered_map<std::string, std::string>& cache_;
};

} // namespace

SpirvStaticMetrics analyze_spirv(const uint32_t* words, size_t word_count) {
    auto t0 = std::chrono::steady_clock::now();
    SpirvStaticMetrics m{};
    if (!words || word_count < 5) {
        m.error = "SPIR-V buffer too small (<5 words)";
        m.analyze_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
        return m;
    }
    if (words[0] != 0x07230203u) {
        m.error = "Invalid SPIR-V magic number";
        m.analyze_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
        return m;
    }
    m.version_major = (words[1] >> 16) & 0xFFu;
    m.version_minor = (words[1] >> 8) & 0xFFu;
    m.id_bound = words[3];

    size_t i = 5;
    while (i < word_count) {
        uint32_t head = words[i];
        uint32_t wc = head >> 16;
        uint32_t op = head & 0xFFFFu;
        if (wc == 0 || i + wc > word_count) {
            m.error = "Malformed SPIR-V instruction";
            m.analyze_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
            return m;
        }
        ++m.total_instructions;
        if ((op >= 87 && op <= 98) || (op >= 100 && op <= 102)) ++m.tex_sample_ops;
        else if ((op >= 126 && op <= 148) || (op >= 170 && op <= 207)) ++m.alu_ops;
        else if (op == 249 || op == 250 || op == 251) ++m.branch_ops;
        else if (op == 61 || op == 62 || op == 65 || op == 66) ++m.memory_ops;
        i += wc;
    }

    if (m.id_bound > 2000 || m.tex_sample_ops > 24) m.register_pressure_tier = 2;
    else if (m.id_bound > 600 || m.tex_sample_ops > 8) m.register_pressure_tier = 1;
    else m.register_pressure_tier = 0;

    m.valid = true;
    m.analyze_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    return m;
}

struct ShaderHotReloader::Impl {
    shaderc::Compiler compiler;
};

ShaderHotReloader::ShaderHotReloader(std::string include_dir, ShaderCompileConfig cfg)
    : include_dir_(std::move(include_dir)),
      config_(std::move(cfg)),
      impl_(std::make_unique<Impl>()) {}

ShaderHotReloader::~ShaderHotReloader() = default;
ShaderHotReloader::ShaderHotReloader(ShaderHotReloader&&) noexcept = default;
ShaderHotReloader& ShaderHotReloader::operator=(ShaderHotReloader&&) noexcept = default;

void ShaderHotReloader::preload_include(const std::string& filename, const std::string& content) {
    include_cache_[normalize_rel_path(filename)] = content;
}

void ShaderHotReloader::clear_include_override(const std::string& filename) {
    include_cache_.erase(normalize_rel_path(filename));
}

std::string ShaderHotReloader::compiler_fingerprint() const {
    unsigned int spv_ver = 0, spv_rev = 0;
    shaderc_get_spv_version(&spv_ver, &spv_rev);
    std::ostringstream oss;
    oss << "shaderc_spv=" << spv_ver << "." << spv_rev
        << "|vk_env=" << config_.vulkan_env_version
        << "|spv_target=" << config_.spirv_version
        << "|opt=" << opt_profile_name(config_.opt_profile);
    for (const auto& [k, v] : config_.macros) {
        oss << "|D:" << k << "=" << v;
    }
    return oss.str();
}

bool ShaderHotReloader::resolve_include_bytes(const std::string& requesting_canonical,
                                              const std::string& requested_raw,
                                              std::string& out_canonical,
                                              std::string& out_bytes,
                                              std::string& out_err) const {
    std::string parent_dir = fs::path(requesting_canonical).parent_path().generic_string();
    std::string cand_rel = parent_dir.empty()
        ? normalize_rel_path(requested_raw)
        : normalize_rel_path((fs::path(parent_dir) / requested_raw).generic_string());
    std::string cand_root = normalize_rel_path(requested_raw);

    if (auto it = include_cache_.find(cand_rel); it != include_cache_.end()) {
        out_canonical = cand_rel;
        out_bytes = it->second;
        return true;
    }
    if (auto it2 = include_cache_.find(cand_root); it2 != include_cache_.end()) {
        out_canonical = cand_root;
        out_bytes = it2->second;
        return true;
    }

    std::vector<std::string> try_paths = {cand_rel};
    if (cand_root != cand_rel) try_paths.push_back(cand_root);
    for (const auto& rel : try_paths) {
        fs::path full = fs::path(include_dir_) / rel;
        std::ifstream ifs(full, std::ios::binary);
        if (ifs) {
            std::ostringstream oss;
            oss << ifs.rdbuf();
            out_canonical = rel;
            out_bytes = oss.str();
            return true;
        }
    }

    out_err = "Transitive include not found: '" + requested_raw + "' (requested from '" + requesting_canonical + "')";
    return false;
}

bool ShaderHotReloader::gather_transitive_includes(
    const std::string& entry_canonical,
    const std::string& entry_source,
    std::map<std::string, TransitiveIncludeEntry>& out_sorted,
    std::string& out_err) const {

    std::set<std::string> visited;
    std::vector<std::pair<std::string, std::string>> stack;
    stack.emplace_back(entry_canonical, entry_source);
    visited.insert(entry_canonical);

    while (!stack.empty()) {
        auto [cur_path, cur_src] = std::move(stack.back());
        stack.pop_back();

        auto directives = extract_include_directives(cur_src);
        for (const auto& raw_inc : directives) {
            std::string inc_canon, inc_bytes;
            if (!resolve_include_bytes(cur_path, raw_inc, inc_canon, inc_bytes, out_err)) {
                return false;
            }
            if (out_sorted.find(inc_canon) == out_sorted.end()) {
                TransitiveIncludeEntry te;
                te.canonical_path = inc_canon;
                te.byte_size = inc_bytes.size();
                te.content_sha256 = ae::gfx::compute_sha256_hex(inc_bytes.data(), inc_bytes.size());
                out_sorted.emplace(inc_canon, std::move(te));
            }
            if (visited.insert(inc_canon).second) {
                stack.emplace_back(inc_canon, std::move(inc_bytes));
            }
        }
    }
    return true;
}

CompileResult ShaderHotReloader::compile_glsl(const std::string& virtual_name,
                                              const std::string& glsl_source,
                                              uint32_t kind,
                                              bool bypass_cache) {
    CompileResult r{};
    auto t0 = std::chrono::steady_clock::now();

    std::string entry_canon = normalize_rel_path(virtual_name);
    r.compiler_fingerprint = compiler_fingerprint();

    // 1. Walk full transitive #include dependency tree (normalized, sorted paths + byte content SHA-256!)
    std::map<std::string, TransitiveIncludeEntry> deps;
    std::string dep_err;
    if (!gather_transitive_includes(entry_canon, glsl_source, deps, dep_err)) {
        r.ok = false;
        r.error_message = dep_err;
        r.compile_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
        return r;
    }

    r.transitive_includes.reserve(deps.size());
    for (const auto& [path, te] : deps) {
        r.transitive_includes.push_back(te);
    }

    // 2. Construct deterministic content-addressed cache key covering:
    //    shader kind + compiler version/target/opt/macros + entry content SHA-256 + ALL transitive include content SHA-256s
    std::string entry_sha = ae::gfx::compute_sha256_hex(glsl_source.data(), glsl_source.size());
    std::ostringstream key_oss;
    key_oss << "ae.shade.cache.v2\n"
            << "kind=" << static_cast<int>(kind) << "\n"
            << "compiler=" << r.compiler_fingerprint << "\n"
            << "entry=" << entry_canon << "|" << entry_sha << "|" << glsl_source.size() << "\n";
    for (const auto& te : r.transitive_includes) {
        key_oss << "inc=" << te.canonical_path << "|" << te.content_sha256 << "|" << te.byte_size << "\n";
    }
    const std::string key_material = key_oss.str();
    r.source_sha256 = ae::gfx::compute_sha256_hex(key_material.data(), key_material.size());

    if (!bypass_cache) {
        auto it = spv_cache_.find(r.source_sha256);
        if (it != spv_cache_.end()) {
            r.ok = true;
            r.cache_hit = true;
            r.spirv = it->second;
            r.compile_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
            r.metrics = analyze_spirv(r.spirv.data(), r.spirv.size());
            r.analyze_ms = r.metrics.analyze_ms;
            return r;
        }
    }

    // 3. Compile with explicitly fixed target env, SPIR-V version, optimization profile, and macros
    shaderc::CompileOptions opts;
    opts.SetTargetEnvironment(shaderc_target_env_vulkan, config_.vulkan_env_version);
    opts.SetTargetSpirv(static_cast<shaderc_spirv_version>(config_.spirv_version));
    opts.SetOptimizationLevel(config_.opt_profile == ShaderOptProfile::Performance
                                  ? shaderc_optimization_level_performance
                                  : shaderc_optimization_level_zero);
    for (const auto& [mk, mv] : config_.macros) {
        if (mv.empty()) opts.AddMacroDefinition(mk);
        else opts.AddMacroDefinition(mk, mv);
    }
    opts.SetIncluder(std::make_unique<CanonicalIncluder>(include_dir_, include_cache_));

    auto spv = impl_->compiler.CompileGlslToSpv(
        glsl_source, static_cast<shaderc_shader_kind>(kind), entry_canon.c_str(), opts);
    r.compile_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();

    if (spv.GetCompilationStatus() != shaderc_compilation_status_success) {
        r.ok = false;
        r.error_message = spv.GetErrorMessage();
        return r;
    }

    r.spirv.assign(spv.cbegin(), spv.cend());
    r.metrics = analyze_spirv(r.spirv.data(), r.spirv.size());
    r.analyze_ms = r.metrics.analyze_ms;
    if (!r.metrics.valid) {
        r.ok = false;
        r.error_message = r.metrics.error;
        return r;
    }

    spv_cache_[r.source_sha256] = r.spirv;
    r.ok = true;
    return r;
}

HotSwapResult ShaderHotReloader::hot_swap_compute_pipeline(
    ae::gfx::VulkanBackend& vk,
    VkPipelineLayout layout,
    const std::string& virtual_name,
    const std::string& glsl_source,
    VkPipeline* active_pipe,
    bool bypass_cache,
    uint64_t current_frame,
    uint32_t frames_in_flight,
    VkFence frame_fence) {

    HotSwapResult res{};
    auto t_start = std::chrono::steady_clock::now();

    CompileResult cr = compile_glsl(virtual_name, glsl_source, shaderc_glsl_compute_shader, bypass_cache);
    res.source_sha256        = cr.source_sha256;
    res.compiler_fingerprint = cr.compiler_fingerprint;
    res.transitive_includes  = cr.transitive_includes;
    res.cache_hit            = cr.cache_hit;
    res.compile_ms           = cr.compile_ms;
    res.analyze_ms           = cr.analyze_ms;
    res.metrics              = cr.metrics;

    if (!cr.ok) {
        res.ok = false;
        res.error_message = cr.error_message;
        res.pending_retired_psos = retirement_queue_.pending_count();
        res.total_swap_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_start).count();
        return res;
    }

    auto t_pso0 = std::chrono::steady_clock::now();
    VkShaderModule mod = vk.create_shader_module(cr.spirv.data(), cr.spirv.size());

    VkPipelineShaderStageCreateInfo stg{};
    stg.sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
    stg.stage = VK_SHADER_STAGE_COMPUTE_BIT;
    stg.module = mod;
    stg.pName = "main";

    VkComputePipelineCreateInfo cpci{};
    cpci.sType = VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO;
    cpci.stage = stg;
    cpci.layout = layout;

    VkPipeline new_pipe = VK_NULL_HANDLE;
    VkResult vr = vkCreateComputePipelines(vk.device(), vk.pipe_cache(), 1, &cpci, nullptr, &new_pipe);
    vkDestroyShaderModule(vk.device(), mod, nullptr);

    if (vr != VK_SUCCESS || new_pipe == VK_NULL_HANDLE) {
        res.ok = false;
        res.error_message = "vkCreateComputePipelines failed (" + std::to_string(static_cast<int>(vr)) + ")";
        res.pending_retired_psos = retirement_queue_.pending_count();
        res.pso_create_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_pso0).count();
        res.total_swap_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_start).count();
        return res;
    }

    // Safe deferred retirement: enqueue old pipeline instead of immediate vkDestroyPipeline!
    VkPipeline old_pipe = *active_pipe;
    *active_pipe = new_pipe;
    if (old_pipe != VK_NULL_HANDLE) {
        uint32_t delay = (frames_in_flight == 0) ? 1u : frames_in_flight;
        retirement_queue_.retire(old_pipe, current_frame, delay, frame_fence);
        res.retired_safe_frame = current_frame + delay;
    }
    res.pending_retired_psos = retirement_queue_.pending_count();

    res.pso_create_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_pso0).count();
    res.total_swap_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_start).count();
    res.ok = true;
    return res;
}

} // namespace ae::shade
