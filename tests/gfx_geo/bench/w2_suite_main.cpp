// Wave 2 Track B (`det-w2-gfx-geo`) — End-to-End Verification Driver
// Executes P1-05, P1-06, P0-07, P0-06, P1-03, and P1-04 on Tokyo RTX PRO 6000 Vulkan 1.4
// and writes structured METRICS.json + 3 visual verification PNGs.

#include "w2_common.hpp"
#include <fstream>
#include <iostream>
#include <sstream>

int main(int argc, char** argv) {
    std::filesystem::path recipeDir = (argc > 1) ? std::filesystem::path(argv[1]) : std::filesystem::path("recipes");
    std::filesystem::path outDir    = (argc > 2) ? std::filesystem::path(argv[2]) : std::filesystem::path("w2_out");
    int numThreads = (argc > 3) ? std::atoi(argv[3]) : 8;
    std::filesystem::create_directories(outDir);

    std::cout << "=== Wave 2 Track B (det-w2-gfx-geo) Verification Suite ===\n";
    std::cout << "  recipes: " << recipeDir << "\n";
    std::cout << "  outDir : " << outDir << "\n";
    std::cout << "  threads: " << numThreads << "\n";
    std::cout << "  meshoptimizer_pin: " << AE_MESHOPTIMIZER_PIN << "\n";

    // 1. Pure-CPU Geometry & Pose QA (P1-05 + P1-06 + GLB export)
    auto geoRes = ae::w2::run_p1_05_and_p1_06(recipeDir, outDir, numThreads);

    // 2. Initialize Vulkan 1.4 Device on RTX PRO 6000
    ae::gfx::VulkanDevice dev;
    dev.native().init();
    const auto& caps = dev.caps();
    std::cout << "  GPU: " << caps.device_name
              << " | Vulkan " << caps.api_major << "." << caps.api_minor << "." << caps.api_patch
              << " | subgroup=" << caps.subgroup_size
              << " (min=" << caps.min_subgroup_size << ", max=" << caps.max_subgroup_size << ")\n";

    // 3. P0-07: Real 32-Bone GLB -> ae::anim::SkeletonRig -> Vulkan 1.4 GPU DQS Skinning & PBR Render
    auto skinRes = ae::w2::run_p0_07_gpu_skinning(dev, geoRes.heroGlbPath, geoRes.bossGlbPath, outDir);

    // 4. P0-06 + P1-03 + P1-04: Transitive Hot-Reload, 24-Frame Hi-Z vs Ref, Metal ABI Reflection
    auto gfxRes = ae::w2::run_p0_06_and_p1_03_04(dev, outDir);

    dev.native().shutdown();

    bool allPass = geoRes.p1_05_passed && geoRes.p1_06_passed &&
                   skinRes.p0_07_passed &&
                   gfxRes.p0_06_passed && gfxRes.p1_03_passed && gfxRes.p1_04_passed;

    std::ostringstream mj;
    mj << "{\n"
       << "  \"track\": \"det-w2-gfx-geo\",\n"
       << "  \"overall_passed\": " << (allPass ? "true" : "false") << ",\n"
       << "  \"environment\": {\n"
       << "    \"gpu\": \"" << ae::w2::json_esc(caps.device_name) << "\",\n"
       << "    \"vulkan_api\": \"" << caps.api_major << "." << caps.api_minor << "." << caps.api_patch << "\",\n"
       << "    \"subgroup_size\": " << caps.subgroup_size << ",\n"
       << "    \"cpu_threads\": " << numThreads << ",\n"
       << "    \"meshoptimizer_pin\": \"" << AE_MESHOPTIMIZER_PIN << "\"\n"
       << "  },\n"
       << "  \"p0_06_hot_reload\": " << gfxRes.p0_06_json << ",\n"
       << "  \"p0_07_gpu_skinning_32bone\": " << skinRes.p0_07_json << ",\n"
       << "  \"p1_03_subgroup_hiz_24f\": " << gfxRes.p1_03_json << ",\n"
       << "  \"p1_04_metal_abi_contract\": " << gfxRes.p1_04_json << ",\n"
       << "  \"p1_05_signed_volume_sdf\": " << geoRes.p1_05_json << ",\n"
       << "  \"p1_06_unseen_poses_g2\": " << geoRes.p1_06_json << "\n"
       << "}\n";

    std::ofstream ofs(outDir / "METRICS.json");
    ofs << mj.str();
    ofs.close();

    std::cout << "\n=== W2-B SUMMARY ===\n"
              << "  P0-06 (Hot-Reload + Deferred PSO + 4K): " << (gfxRes.p0_06_passed ? "PASS" : "FAIL") << "\n"
              << "  P0-07 (32-Bone GLB Vulkan GPU Skinning): " << (skinRes.p0_07_passed ? "PASS" : "FAIL") << "\n"
              << "  P1-03 (Subgroup + 128L + 24f Hi-Z Ref): " << (gfxRes.p1_03_passed ? "PASS" : "FAIL") << "\n"
              << "  P1-04 (Honest Metal ABI Reflection)   : " << (gfxRes.p1_04_passed ? "PASS" : "FAIL") << "\n"
              << "  P1-05 (Signed Volume + SDF Outward)   : " << (geoRes.p1_05_passed ? "PASS" : "FAIL") << "\n"
              << "  P1-06 (Unseen 135deg + Exact G2 Grip) : " << (geoRes.p1_06_passed ? "PASS" : "FAIL") << "\n"
              << "  OVERALL                               : " << (allPass ? "PASS" : "FAIL") << "\n";

    return allPass ? 0 : 1;
}
