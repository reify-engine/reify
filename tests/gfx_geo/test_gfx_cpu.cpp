// tests/gfx_geo/test_gfx_cpu.cpp — Pure-CPU verification of P1-03 (129-light renderer rejection)
// and P1-04 (honest Metal ABI reflection without unsubstantiated curStor[4] slot-cap claim).
// Runs with 0% GPU usage!

#include "ae/gfx/rhi_metal_abi.hpp"
#include "ae/gfx/rhi_vulkan.hpp"
#include "ae/gfx/scene.hpp"

#include <cstdio>
#include <string>
#include <vector>

using namespace ae::gfx;

int main() {
    bool all_ok = true;

    // -------------------------------------------------------------------------
    // P1-03: Renderer light budget enforcement BEFORE GPU allocation/upload
    // -------------------------------------------------------------------------
    const LightBudgetCheck chk128 = validate_light_budget(128);
    const LightBudgetCheck chk129 = validate_light_budget(129);
    if (!chk128.ok || chk129.ok) all_ok = false;

    // Real VulkanBackend renderer entry point rejects >=129 lights BEFORE touching VkDevice / GPU buffers!
    VulkanBackend vk; // uninitialized -> any GPU call would fail; budget gate MUST fire first!
    std::vector<GpuLight> lights129(129);
    std::vector<GpuLight> lights256(256);
    BufferHandle bh129{};
    BufferHandle bh256{};
    std::string err129, err256;

    const bool ok129 = vk.create_and_upload_lights(lights129.data(), 129, sizeof(GpuLight), bh129, err129);
    const bool ok256 = vk.create_and_upload_lights(lights256.data(), 256, sizeof(GpuLight), bh256, err256);
    const bool p1_03_rejected_129 = (!ok129) && (bh129.id == 0) && (err129.find("129") != std::string::npos) &&
                                    (err129.find("MAX_LIGHTS=128") != std::string::npos);
    const bool p1_03_rejected_256 = (!ok256) && (bh256.id == 0) && (err256.find("256") != std::string::npos);
    const VramBreakdown vram_after = vk.vram_breakdown();
    const bool zero_gpu_alloc = (vram_after.total_bytes == 0);
    if (!p1_03_rejected_129 || !p1_03_rejected_256 || !zero_gpu_alloc) all_ok = false;

    // -------------------------------------------------------------------------
    // P1-04: Honest Metal ABI reflection (NO curStor[4] hard-cap diagnosis!)
    // -------------------------------------------------------------------------
    const auto f_rgba8 = metal_abi::validate_format_for_legacy_gfx_metal(Format::RGBA8Unorm);
    const auto f_r32u  = metal_abi::validate_format_for_legacy_gfx_metal(Format::R32Uint);
    const auto f_rg32u = metal_abi::validate_format_for_legacy_gfx_metal(Format::RG32Uint);
    const auto f_f32   = metal_abi::validate_format_for_legacy_gfx_metal(Format::RGBA32Float);
    const auto rt_err  = metal_abi::verify_metal_runtime_available();

    const bool fmt_ok = (f_rgba8.status == metal_abi::AbiStatus::Ok) &&
                        (f_r32u.status == metal_abi::AbiStatus::UnsupportedPixelFormat) &&
                        (f_rg32u.status == metal_abi::AbiStatus::UnsupportedPixelFormat) &&
                        (f_f32.status == metal_abi::AbiStatus::UnsupportedPixelFormat) &&
                        (rt_err.status == metal_abi::AbiStatus::MetalRuntimeNotVerifiedOnHost);

    bool passes_ok = true;
    bool visbuf_reason_honest = false;
    bool no_curstor_claim = true;
    for (const auto& ps : metal_abi::kPassReflectionSpecs) {
        const auto pe = metal_abi::validate_pass_for_legacy_gfx_metal(ps);
        if (pe.detail.find("curStor") != std::string::npos) no_curstor_claim = false;
        if (std::string(ps.pass_name) == "visbuf_resolve.comp") {
            visbuf_reason_honest = (pe.status == metal_abi::AbiStatus::UnsupportedPixelFormat);
        } else if (std::string(ps.pass_name) == "deferred_light.comp" ||
                   std::string(ps.pass_name) == "skin_dqs.comp") {
            if (pe.status != metal_abi::AbiStatus::MissingComputeStorageBufferBinding) passes_ok = false;
            if (pe.detail.find("SSBO") == std::string::npos && pe.detail.find("Storage Buffer") == std::string::npos) {
                passes_ok = false;
            }
        } else if (std::string(ps.pass_name) == "mesh_hiz.task") {
            if (pe.status != metal_abi::AbiStatus::UnsupportedMeshShaderStageInLegacyGfxMetal) passes_ok = false;
        }
    }
    if (!fmt_ok || !passes_ok || !visbuf_reason_honest || !no_curstor_claim) all_ok = false;

    std::printf(
        "{\"test\":\"test_gfx_cpu\","
        "\"p1_03\":{\"chk128_ok\":%s,\"chk129_ok\":%s,\"renderer_reject_129\":%s,\"renderer_reject_256\":%s,\"zero_gpu_alloc\":%s,\"err129\":\"%s\"},"
        "\"p1_04\":{\"fmt_ok\":%s,\"passes_ok\":%s,\"visbuf_reason_honest\":%s,\"compute_ssbo_reason_honest\":%s,\"no_curstor_claim\":%s,\"runtime_unverified_tag\":%s},"
        "\"ok\":%s}\n",
        chk128.ok ? "true" : "false",
        chk129.ok ? "true" : "false",
        p1_03_rejected_129 ? "true" : "false",
        p1_03_rejected_256 ? "true" : "false",
        zero_gpu_alloc ? "true" : "false",
        err129.c_str(),
        fmt_ok ? "true" : "false",
        passes_ok ? "true" : "false",
        visbuf_reason_honest ? "true" : "false",
        passes_ok ? "true" : "false",
        no_curstor_claim ? "true" : "false",
        (rt_err.status == metal_abi::AbiStatus::MetalRuntimeNotVerifiedOnHost) ? "true" : "false",
        all_ok ? "true" : "false"
    );
    return all_ok ? 0 : 1;
}
