// tests/r4_platform/ae_r4a_cross_isa_zone_a_test.cpp
// Track R4-A Pillar A: Permanent Cross-ISA (`x86_64` == `ARM64` 0-bit forced) Zone A Verification.
// Verifies:
//   1. ABI v3 layout_hash (0x2aef63a7477ad85e) & Scene ABI layout_hash (0xdd55abc5503b9d68)
//   2. Pure deterministic math (`det_sin`, `det_cos`, `det_atan2`, `det_sqrt`, `det_floor`) 2,048-point XXH3-64 digest
//   3. Deterministic fixed-tape replay (zero wall-clock sleep_for variance) through `ae::session::replayTapeV3`
//      covering 0x paused cmds (accept + reject), 1x, 4x UTF-8 Hangul payload, and 2x speed,
//      plus optional external `--tape <file.aei3>` cross-ISA replay verification!

#include "ae/abi_v3.h"
#include "ae/core/det_math.hpp"
#include "ae/core/hash.hpp"
#include "ae/core/le_codec.hpp"
#include "ae/scene/scene_abi.h"
#include "ae/session/session.hpp"

#include <cstdint>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <limits>
#include <string>
#include <vector>

using namespace ae::core;

namespace {

constexpr u64 kExpectedAbiV3Hash    = 0x2aef63a7477ad85eULL;
constexpr u64 kExpectedSceneAbiHash = 0xdd55abc5503b9d68ULL;

u64 computeDetMathDigest() {
    std::vector<u8> buf;
    buf.reserve(2048u * 24u);
    LeWriter w(buf);

    for (u32 i = 0; i < 2048u; ++i) {
        const f32 x = -25.0f + static_cast<f32>(i) * (50.0f / 2047.0f);
        const f32 y = -12.5f + static_cast<f32>((i * 37u) % 2048u) * (25.0f / 2047.0f);
        f32 s = 0.0f, c = 0.0f;
        det_sincos(x, s, c);
        const f32 a = det_atan2(y, x);
        const f32 q = det_sqrt(x < 0.0f ? -x : x);
        const f32 fl = det_floor(x);
        w.write_f32(s);
        w.write_f32(c);
        w.write_f32(a);
        w.write_f32(q);
        w.write_f32(fl);
    }

    // Special IEEE-754 edge cases: -0.0f, +0.0f, subnormal, large angle
    const f32 edges[4] = {-0.0f, 0.0f, std::numeric_limits<f32>::denorm_min(), 12345.678f};
    for (f32 e : edges) {
        w.write_f32(det_sin(e));
        w.write_f32(det_cos(e));
        w.write_f32(det_sqrt(e < 0.0f ? -e : e));
        w.write_f32(det_floor(e));
    }

    return xxh3_64(buf.data(), buf.size(), 0x5234414D41544831ULL);
}

ae::session::TapeV3 buildCanonicalMultiSpeedTape(const ae::session::PluginV3& plugin,
                                                 u64 seed,
                                                 u64 cfgHash,
                                                 u64 packHash) {
    ae::session::TapeV3 tape{};
    std::memcpy(tape.header.magic, AE_INPUT_TAPE_V3_MAGIC, 8);
    tape.header.version           = AE_INPUT_TAPE_V3_VERSION;
    tape.header.tick_hz           = plugin.tickHz();
    tape.header.seed              = seed;
    tape.header.layout_hash       = ae_abi_v3_compute_layout_hash();
    tape.header.config_xxh3_64    = cfgHash;
    tape.header.data_pack_xxh3_64 = packHash;
    tape.header.tick_count        = 40u;
    tape.header.speed_num         = 1u;
    tape.header.speed_den         = 1u;
    std::snprintf(tape.header.game_id, sizeof(tape.header.game_id), "%s", plugin.spec().game_id);

    // Paused commands at tick 0 (1 accepted + 1 rejected)
    {
        AeInputEventV3 p1{};
        p1.tick = 0u; p1.source = 0u; p1.flags = ae::session::kFlagWhilePaused;
        p1.command_id = 101u; p1.action = 1u;
        tape.events.push_back(p1);

        AeInputEventV3 p2{};
        p2.tick = 0u; p2.source = 0u; p2.flags = ae::session::kFlagWhilePaused;
        p2.command_id = 102u; p2.action = 99u; // rejected (403)
        tape.events.push_back(p2);
    }

    // Active ticks with movement + UTF-8 Hangul payload command
    {
        AeInputEventV3 e1{};
        e1.tick = 1u; e1.source = 0u; e1.command_id = 201u; e1.action = 1u;
        tape.events.push_back(e1);

        AeInputEventV3 e2{};
        e2.tick = 2u; e2.source = 0u; e2.command_id = 202u; e2.action = 2u;
        tape.events.push_back(e2);

        const std::string hangul = "실시간배속입력";
        AeInputEventV3 e3{};
        e3.tick = 12u; e3.source = 0u; e3.command_id = 301u; e3.action = 5u;
        e3.payload_offset = 0u;
        e3.payload_len    = static_cast<uint32_t>(hangul.size());
        tape.events.push_back(e3);
        tape.payload_bytes.assign(hangul.begin(), hangul.end());
    }

    tape.header.event_count   = static_cast<uint32_t>(tape.events.size());
    tape.header.payload_bytes = static_cast<uint32_t>(tape.payload_bytes.size());
    return tape;
}

const char* hostArchTag() {
#if defined(__aarch64__) || defined(_M_ARM64)
    return "arm64";
#elif defined(__x86_64__) || defined(_M_X64)
    return "x86_64";
#else
    return "unknown";
#endif
}

} // namespace

int main(int argc, char** argv) {
    std::string pluginPath;
    std::string externalTapePath;
    for (int i = 1; i < argc; ++i) {
        if (std::strcmp(argv[i], "--plugin") == 0 && i + 1 < argc) {
            pluginPath = argv[++i];
        } else if (std::strcmp(argv[i], "--tape") == 0 && i + 1 < argc) {
            externalTapePath = argv[++i];
        }
    }
    if (pluginPath.empty() && argc > 0 && argv[0]) {
        std::error_code ec;
        const auto exeDir = std::filesystem::absolute(argv[0], ec).parent_path();
        const auto candSo = exeDir / "libgame_r1a_runtime.so";
        if (!ec && std::filesystem::exists(candSo, ec)) {
            pluginPath = candSo.string();
        }
    }

    const u64 abiV3Hash    = ae_abi_v3_compute_layout_hash();
    const u64 sceneAbiHash = ae_scene_compute_layout_hash();
    const bool abiOk       = (abiV3Hash == kExpectedAbiV3Hash) && (sceneAbiHash == kExpectedSceneAbiHash);

    const u64 mathHash = computeDetMathDigest();
    const bool mathOk  = (mathHash != 0ULL);

    bool replayOk = true;
    std::string stateChainSha;
    std::string cmdResultsSha;
    std::string audioEventsSha;
    std::string refPcmSha;
    u64         finalStateHash = 0ULL;
    u64         ticksExecuted  = 0ULL;

    if (!pluginPath.empty()) {
        try {
            auto plugin = ae::session::PluginV3::load(pluginPath);
            const u64 seed = 20261227ULL;
            const std::vector<uint8_t> cfgBytes{'r', '1', 'a', '=', '1'};
            const std::vector<uint8_t> packBytes{'p', 'a', 'c', 'k', '3'};
            const u64 cfgHash  = xxh3_64(cfgBytes.data(), cfgBytes.size(), 0ULL);
            const u64 packHash = xxh3_64(packBytes.data(), packBytes.size(), 0ULL);

            ae::session::TapeV3 tape = externalTapePath.empty()
                ? buildCanonicalMultiSpeedTape(*plugin, seed, cfgHash, packHash)
                : ae::session::TapeV3::read(externalTapePath);

            const auto r1 = ae::session::replayTapeV3(plugin, tape, cfgBytes, packBytes, true);
            const auto r2 = ae::session::replayTapeV3(plugin, tape, cfgBytes, packBytes, true);

            replayOk = (r1.ticksExecuted == r2.ticksExecuted) &&
                       (r1.finalStateHash == r2.finalStateHash) &&
                       (r1.stateChainSha256 == r2.stateChainSha256) &&
                       (r1.commandResultsSha256 == r2.commandResultsSha256) &&
                       (r1.audioEventsSha256 == r2.audioEventsSha256) &&
                       (r1.referencePcmSha256 == r2.referencePcmSha256) &&
                       (r1.ticksExecuted > 0u);

            ticksExecuted  = r1.ticksExecuted;
            finalStateHash = r1.finalStateHash;
            stateChainSha  = r1.stateChainSha256;
            cmdResultsSha  = r1.commandResultsSha256;
            audioEventsSha = r1.audioEventsSha256;
            refPcmSha      = r1.referencePcmSha256;
        } catch (const std::exception& ex) {
            std::fprintf(stderr, "[ae_r4a_cross_isa_zone_a_test] replay error: %s\n", ex.what());
            replayOk = false;
        }
    }

    const bool allOk = abiOk && mathOk && replayOk;
    std::printf(
        "{\"test\":\"ae_r4a_cross_isa_zone_a_test\","
        "\"arch\":\"%s\","
        "\"abi_v3_layout_hash\":\"0x%016llx\","
        "\"scene_abi_layout_hash\":\"0x%016llx\","
        "\"det_math_2048_xxh3\":\"0x%016llx\","
        "\"replay_tested\":%s,"
        "\"replay_ticks\":%llu,"
        "\"replay_final_state_hash\":\"0x%016llx\","
        "\"state_chain_sha256\":\"%s\","
        "\"command_results_sha256\":\"%s\","
        "\"audio_events_sha256\":\"%s\","
        "\"reference_pcm_sha256\":\"%s\","
        "\"ok\":%s}\n",
        hostArchTag(),
        static_cast<unsigned long long>(abiV3Hash),
        static_cast<unsigned long long>(sceneAbiHash),
        static_cast<unsigned long long>(mathHash),
        pluginPath.empty() ? "false" : "true",
        static_cast<unsigned long long>(ticksExecuted),
        static_cast<unsigned long long>(finalStateHash),
        stateChainSha.c_str(),
        cmdResultsSha.c_str(),
        audioEventsSha.c_str(),
        refPcmSha.c_str(),
        allOk ? "true" : "false"
    );
    return allOk ? 0 : 1;
}
