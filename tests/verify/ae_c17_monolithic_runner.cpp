// tests/verify/ae_c17_monolithic_runner.cpp
// Wave 3 C17: `AE_LINK_MODE_MONOLITHIC` Static Single-Binary Runner.
// Built with `reify_game_monolithic(...)` directly linking `game_c17_surgical.cpp`
// with ZERO dlopen / ZERO PLT-GOT indirection and 0-bit parity with `libgame_c17_surgical_before.so`.

#include "ae/abi_v3_dispatch.hpp"

#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iostream>
#include <string>
#include <vector>

#if !AE_IS_MONOLITHIC_BUILD
#error "ae_c17_monolithic_runner MUST be compiled with -DAE_LINK_MODE_MONOLITHIC=1"
#endif

namespace {

bool readFileBytes(const std::string& path, std::vector<uint8_t>& out) {
    std::ifstream ifs(path, std::ios::binary);
    if (!ifs) return false;
    out.assign(std::istreambuf_iterator<char>(ifs), std::istreambuf_iterator<char>());
    return true;
}

} // namespace

int main(int argc, char** argv) {
    uint64_t ticks = 100000u;
    uint64_t seed  = 20261228ULL;
    std::string cfg_path;
    std::string dp_path;

    for (int i = 1; i < argc; ++i) {
        const std::string a = argv[i];
        if (a == "--ticks" && i + 1 < argc) {
            ticks = std::strtoull(argv[++i], nullptr, 10);
        } else if (a == "--seed" && i + 1 < argc) {
            seed = std::strtoull(argv[++i], nullptr, 10);
        } else if (a == "--config" && i + 1 < argc) {
            cfg_path = argv[++i];
        } else if (a == "--data-pack" && i + 1 < argc) {
            dp_path = argv[++i];
        }
    }

    std::vector<uint8_t> cfg_bytes;
    std::vector<uint8_t> dp_bytes;
    if (!cfg_path.empty() && !readFileBytes(cfg_path, cfg_bytes)) {
        std::cerr << "Failed to read config: " << cfg_path << "\n";
        return 2;
    }
    if (!dp_path.empty() && !readFileBytes(dp_path, dp_bytes)) {
        std::cerr << "Failed to read data-pack: " << dp_path << "\n";
        return 2;
    }

    ae::DirectV3Driver drv;
    std::string err;
    if (!drv.bindStatic(&err)) {
        std::cerr << "bindStatic failed: " << err << "\n";
        return 1;
    }

    const int crc = drv.create(
        seed,
        cfg_bytes.empty() ? nullptr : cfg_bytes.data(),
        static_cast<uint32_t>(cfg_bytes.size()),
        dp_bytes.empty() ? nullptr : dp_bytes.data(),
        static_cast<uint32_t>(dp_bytes.size()));
    if (crc != AE_V3_OK) {
        std::cerr << "create failed rc=" << crc << "\n";
        return 1;
    }

    using Clock = std::chrono::steady_clock;
    AeStepSummaryV3 last_sum{};
    uint64_t chain = 0ULL;

    const auto t0 = Clock::now();
    const int src = drv.stepBatch(ticks, 1u, 1u, &last_sum, &chain);
    const auto t1 = Clock::now();
    if (src != AE_V3_OK) {
        std::cerr << "stepBatch failed rc=" << src << "\n";
        return 1;
    }

    uint32_t inst3d_count = 0u;
    const uint64_t draw_digest = drv.computeDrawDigest64(&inst3d_count);
    const double elapsed_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
    const double ticks_per_sec = (elapsed_ms > 0.0) ? (static_cast<double>(ticks) * 1000.0 / elapsed_ms) : 0.0;

    std::printf(
        "{\"link_mode\":\"%s\",\"game_id\":\"%s\",\"ticks\":%llu,\"final_tick\":%llu,"
        "\"final_state_hash_64\":\"%016llx\",\"state_chain_xxh3\":\"%016llx\","
        "\"final_draw_digest_64\":\"%016llx\",\"inst3d_count\":%u,"
        "\"config_xxh3_64\":\"%016llx\",\"data_pack_xxh3_64\":\"%016llx\","
        "\"elapsed_ms\":%.4f,\"ticks_per_sec\":%.1f}\n",
        AE_LINK_MODE_NAME,
        drv.spec().game_id,
        static_cast<unsigned long long>(ticks),
        static_cast<unsigned long long>(last_sum.tick),
        static_cast<unsigned long long>(last_sum.state_hash_64),
        static_cast<unsigned long long>(chain),
        static_cast<unsigned long long>(draw_digest),
        inst3d_count,
        static_cast<unsigned long long>(last_sum.config_xxh3_64),
        static_cast<unsigned long long>(last_sum.data_pack_xxh3_64),
        elapsed_ms,
        ticks_per_sec);
    return 0;
}
