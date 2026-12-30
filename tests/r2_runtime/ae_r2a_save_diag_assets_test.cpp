// tests/r2_runtime/ae_r2a_save_diag_assets_test.cpp — Track R2-A Complete Verification Suite.
// Verifies all 3 pillars + GCC 13 == Clang 18 0-bit determinism:
//   1. Pillar A: LSS2 (+ LSS1 compat) atomic save, v1 -> v2 migrate 60-tick 0-bit match vs native v2,
//                5 corrupt save classes with 0-byte live state mutation, and `reify gate` save_migrate rule.
//   2. Pillar B: `ae::core::Diagnostics` (`reify.diagnostics/1`) pass stats/histograms, 250 MiB GPU budget
//                over-budget detection, 64-entry CrashTailLog restoration, atomic & signal-safe JSON dumps.
//   3. Pillar C: KTX2/BC7 3-level mip chain parsing + 4 corrupt rejections; `GltfAnimPlayer` 60-frame
//                STEP/LINEAR/CUBICSPLINE sampling on synthetic 32-bone rig + Khronos `CesiumMan.glb` &
//                `InterpolationTest.glb`; `ContentAssetCache` miss -> hit speedup -> 1-bit flip miss ->
//                corrupt cache rejection & rebuild.

#include "ae/abi_v3.h"
#include "ae/core/diagnostics.hpp"
#include "ae/core/hash.hpp"
#include "ae/core/le_codec.hpp"
#include "ae/core/save_format.hpp"
#include "ae/geo/content_asset_cache.hpp"
#include "ae/geo/gltf_anim_player.hpp"
#include "ae/geo/gltf_importer.hpp"
#include "ae/geo/ktx2_loader.hpp"
#include "ae/json.hpp"
#include "ae/session/session.hpp"
#include "ae/sha256.hpp"
#include "ae/verify.hpp"

#include <chrono>
#include <cmath>
#include <csignal>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

#if !defined(_WIN32)
#include <sys/wait.h>
#include <unistd.h>
#endif

namespace fs = std::filesystem;

namespace {

void require(bool cond, const std::string& msg) {
    if (!cond) throw std::runtime_error("FAIL: " + msg);
}

std::string hex64(uint64_t v) {
    char buf[17];
    std::snprintf(buf, sizeof(buf), "%016llx", static_cast<unsigned long long>(v));
    return std::string(buf, 16u);
}

std::string readTextFile(const fs::path& p) {
    std::ifstream f(p, std::ios::binary);
    require(static_cast<bool>(f), "Cannot read text file: " + p.string());
    return std::string((std::istreambuf_iterator<char>(f)), std::istreambuf_iterator<char>());
}

void writeBytesFile(const fs::path& p, const uint8_t* data, size_t len) {
    fs::create_directories(p.parent_path());
    std::ofstream f(p, std::ios::binary | std::ios::trunc);
    require(static_cast<bool>(f), "Cannot write file: " + p.string());
    if (len > 0u) f.write(reinterpret_cast<const char*>(data), static_cast<std::streamsize>(len));
    require(static_cast<bool>(f), "Write failed: " + p.string());
}

void writeTextFile(const fs::path& p, const std::string& s) {
    writeBytesFile(p, reinterpret_cast<const uint8_t*>(s.data()), s.size());
}

ae::Json makeArtifactEntry(const fs::path& baseDir, const std::string& relPath) {
    const fs::path full = baseDir / relPath;
    std::ifstream f(full, std::ios::binary | std::ios::ate);
    require(static_cast<bool>(f), "Artifact missing: " + full.string());
    const auto sz = f.tellg();
    std::vector<uint8_t> b(static_cast<size_t>(sz));
    f.seekg(0, std::ios::beg);
    if (sz > 0) f.read(reinterpret_cast<char*>(b.data()), sz);

    ae::Json e = ae::Json::object();
    e["path"]   = relPath;
    e["bytes"]  = static_cast<int64_t>(b.size());
    e["sha256"] = ae::Sha256::hex(b.data(), b.size());
    return e;
}

// Mirror of SaveStateV1 in game_r2a_migrate.cpp
struct alignas(8) TestSaveStateV1 {
    uint32_t magic;
    uint32_t schema_version;
    uint64_t seed;
    uint64_t tick;
    int64_t  score;
    int64_t  pos_x_um;
    uint64_t checksum;
};

constexpr uint32_t kR2aMagicV1  = 0x52325631u;
constexpr uint64_t kR2aHashSeed = 0x52324153415645ULL;

std::vector<uint8_t> makeValidV1Payload(uint64_t seed, uint64_t tick, int64_t score, int64_t posX) {
    TestSaveStateV1 v1{};
    v1.magic          = kR2aMagicV1;
    v1.schema_version = 1u;
    v1.seed           = seed;
    v1.tick           = tick;
    v1.score          = score;
    v1.pos_x_um       = posX;
    v1.checksum       = ae::core::xxh3_64(&v1, offsetof(TestSaveStateV1, checksum), kR2aHashSeed ^ 0x1111ULL);
    std::vector<uint8_t> out(sizeof(v1));
    std::memcpy(out.data(), &v1, sizeof(v1));
    return out;
}

// Build a synthetic ImportedGltfAsset exercising STEP, LINEAR, CUBICSPLINE T/R/S + 32-bone AE-RIG-26+6 skin
ae::geo::ImportedGltfAsset buildSyntheticAnimAsset() {
    ae::geo::ImportedGltfAsset a;
    a.ok = true;
    a.sourcePath = "<synthetic_rig32.glb>";

    a.nodes.resize(ae::geo::kMaxRigBones);
    ae::geo::ImportedSkin sk;
    sk.skinIndex = 0;
    sk.name = "synthetic_rig32";
    sk.skeletonRootNode = 0;

    for (uint32_t i = 0; i < ae::geo::kMaxRigBones; ++i) {
        auto& nd = a.nodes[i];
        nd.nodeIndex        = static_cast<int>(i);
        nd.name             = "bone_" + std::to_string(i);
        nd.parentIndex      = (i == 0u) ? -1 : static_cast<int>((i - 1u) / 2u);
        nd.localTranslation = {0.0f, (i == 0u) ? 0.0f : 0.15f, 0.0f};
        nd.localRotation    = ae::geo::Quat::identity();
        nd.localScale       = {1.0f, 1.0f, 1.0f};
        nd.localMatrix      = ae::geo::Mat4::fromTRS(nd.localTranslation, nd.localRotation, nd.localScale);
        if (nd.parentIndex >= 0) {
            a.nodes[static_cast<size_t>(nd.parentIndex)].children.push_back(static_cast<int>(i));
            nd.worldMatrix = a.nodes[static_cast<size_t>(nd.parentIndex)].worldMatrix * nd.localMatrix;
        } else {
            nd.worldMatrix = nd.localMatrix;
        }

        sk.jointNodeIndices.push_back(static_cast<int>(i));
        ae::geo::Mat4 ibm = ae::geo::Mat4::identity();
        require(nd.worldMatrix.inverse(ibm), "synthetic bone inverseBindMatrix must invert");
        sk.inverseBindMatrices.push_back(ibm);
    }
    a.sceneRootNodes = {0};
    a.skins.push_back(sk);

    ae::geo::ImportedAnimClip clip;
    clip.clipIndex   = 0;
    clip.name        = "all_interp_modes";
    clip.durationSec = 2.0f;

    // Channel 0: Node 0 Translation STEP
    {
        ae::geo::ImportedAnimChannel ch;
        ch.targetNode    = 0;
        ch.path          = ae::geo::AnimPath::Translation;
        ch.interpolation = ae::geo::AnimInterpolation::Step;
        ch.components    = 3u;
        ch.times         = {0.0f, 0.7f, 1.4f, 2.0f};
        ch.values        = {
            0.0f, 0.0f, 0.0f,
            0.5f, 0.1f, -0.2f,
            1.0f, 0.2f, 0.3f,
            0.0f, 0.0f, 0.0f
        };
        clip.channels.push_back(std::move(ch));
    }
    // Channel 1: Node 1 Rotation LINEAR (normalized quaternions)
    {
        ae::geo::ImportedAnimChannel ch;
        ch.targetNode    = 1;
        ch.path          = ae::geo::AnimPath::Rotation;
        ch.interpolation = ae::geo::AnimInterpolation::Linear;
        ch.components    = 4u;
        ch.times         = {0.0f, 1.0f, 2.0f};
        // Identity -> 90 deg Y -> Identity
        const float s45 = 0.70710678f;
        ch.values = {
            0.0f, 0.0f, 0.0f, 1.0f,
            0.0f, s45,  0.0f, s45,
            0.0f, 0.0f, 0.0f, 1.0f
        };
        clip.channels.push_back(std::move(ch));
    }
    // Channel 2: Node 2 Scale CUBICSPLINE (3 * 3 floats per keyframe: inTangent, value, outTangent)
    {
        ae::geo::ImportedAnimChannel ch;
        ch.targetNode    = 2;
        ch.path          = ae::geo::AnimPath::Scale;
        ch.interpolation = ae::geo::AnimInterpolation::CubicSpline;
        ch.components    = 3u;
        ch.times         = {0.0f, 1.0f, 2.0f};
        ch.values        = {
            // key 0: a0, v0, b0
            0.0f, 0.0f, 0.0f,  1.0f, 1.0f, 1.0f,  0.5f, 0.2f, 0.5f,
            // key 1: a1, v1, b1
            0.2f, 0.1f, 0.2f,  1.25f, 1.1f, 1.25f, -0.2f, -0.1f, -0.2f,
            // key 2: a2, v2, b2
            -0.5f, -0.2f, -0.5f, 1.0f, 1.0f, 1.0f, 0.0f, 0.0f, 0.0f
        };
        clip.channels.push_back(std::move(ch));
    }
    // Channel 3: Node 3 Rotation CUBICSPLINE
    {
        ae::geo::ImportedAnimChannel ch;
        ch.targetNode    = 3;
        ch.path          = ae::geo::AnimPath::Rotation;
        ch.interpolation = ae::geo::AnimInterpolation::CubicSpline;
        ch.components    = 4u;
        ch.times         = {0.0f, 1.0f, 2.0f};
        ch.values        = {
            0.0f, 0.0f, 0.0f, 0.0f,  0.0f, 0.0f, 0.0f, 1.0f,   0.3f, 0.0f, 0.0f, 0.0f,
            0.0f, 0.0f, 0.0f, 0.0f,  0.3826834f, 0.0f, 0.0f, 0.9238795f,  0.0f, 0.0f, 0.0f, 0.0f,
            -0.3f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 1.0f,   0.0f, 0.0f, 0.0f, 0.0f
        };
        clip.channels.push_back(std::move(ch));
    }
    a.animations.push_back(std::move(clip));
    return a;
}

uint64_t runAnimPlayer60Frames(const ae::geo::ImportedGltfAsset& asset,
                               const std::string& label,
                               uint32_t& outActiveBones,
                               size_t& outUniquePoses) {
    ae::geo::GltfAnimPlayer player;
    require(player.bind(asset, 0), "GltfAnimPlayer::bind failed for " + label);
    require(player.clipCount() > 0u, "Asset has no animation clips: " + label);

    const float dur = std::max(player.clipDuration(0), 1.0f);
    ae::core::StateHashChain chain;
    chain.reset(0x5232414E494DULL);

    std::vector<uint64_t> seenHashes;
    outActiveBones = 0u;
    for (uint32_t f = 0; f < 60u; ++f) {
        const float t = (static_cast<float>(f) / 60.0f) * dur;
        const ae::geo::AnimSamplePose pose = player.sample(0, t, true);
        require(pose.valid, "Sampled pose invalid at frame " + std::to_string(f) + " for " + label);
        require(pose.activeBoneCount > 0u && pose.activeBoneCount <= ae::geo::kMaxRigBones,
                "Unexpected activeBoneCount for " + label);
        outActiveBones = pose.activeBoneCount;

        // Verify all rig matrices are strictly finite (zero NaN/Inf)
        for (uint32_t b = 0; b < ae::geo::kMaxRigBones; ++b) {
            for (int k = 0; k < 16; ++k) {
                require(std::isfinite(pose.rigLocalMatrices[b].m[k]), "Non-finite rigLocalMatrix");
                require(std::isfinite(pose.rigGlobalMatrices[b].m[k]), "Non-finite rigGlobalMatrix");
                require(std::isfinite(pose.rigSkinMatrices[b].m[k]), "Non-finite rigSkinMatrix");
            }
        }
        chain.push(f, pose.poseHashXxh3);
        if (std::find(seenHashes.begin(), seenHashes.end(), pose.poseHashXxh3) == seenHashes.end()) {
            seenHashes.push_back(pose.poseHashXxh3);
        }
    }
    outUniquePoses = seenHashes.size();
    require(outUniquePoses >= 2u, "Animation clip produced static poses across 60 frames: " + label);
    return chain.chain_hash;
}

} // namespace

int main(int argc, char** argv) {
    try {
        const fs::path exeDir = fs::absolute(argv[0]).parent_path();
        std::string pluginPath = (exeDir / "libgame_r2a_migrate.so").string();
        std::string reifyBin   = (exeDir / "reify").string();
        std::string sampleDir;
        std::string outJsonPath;

        if (const char* envSample = std::getenv("AE_GLTF_SAMPLE_DIR")) {
            sampleDir = envSample;
        }
        for (int i = 1; i < argc; ++i) {
            const std::string arg = argv[i];
            if (arg == "--plugin" && i + 1 < argc) pluginPath = argv[++i];
            else if (arg == "--reify" && i + 1 < argc) reifyBin = argv[++i];
            else if (arg == "--sample-dir" && i + 1 < argc) sampleDir = argv[++i];
            else if (arg == "--out-json" && i + 1 < argc) outJsonPath = argv[++i];
            else if (i == 1 && arg.rfind("--", 0) != 0) pluginPath = arg;
            else if (i == 2 && arg.rfind("--", 0) != 0) reifyBin = arg;
        }

        const fs::path tmpDir = fs::temp_directory_path() /
                                ("ae_r2a_test_" + std::to_string(
#if defined(_WIN32)
                                    0
#else
                                    static_cast<long>(::getpid())
#endif
                                ));
        fs::remove_all(tmpDir);
        fs::create_directories(tmpDir);

        ae::Json metrics = ae::Json::object();

        // =====================================================================
        // PILLAR A: LSS2 (+ LSS1 compat) Save Migration + 5 Corrupt Rejections + `reify gate`
        // =====================================================================
        {
            auto plugin = ae::session::PluginV3::load(pluginPath);
            const std::vector<uint8_t> cfgBytes = {0x10u, 0x20u, 0x30u, 0x40u};
            const std::vector<uint8_t> dpBytes  = {0xA1u, 0xB2u, 0xC3u, 0xD4u};
            constexpr uint64_t kSeed = 20261227ULL;

            // 1. Run native v2 stepper for 20 ticks to establish exact native v2 checkpoint
            ae::session::StepperV3 nativeStepper(plugin, kSeed, cfgBytes, dpBytes, nullptr);
            const AeHostSpeedV3 sp1 = ae_host_speed_v3_make(1u, 1u);
            int64_t expectedScore = 0;
            int64_t expectedPosX  = 0;
            for (uint64_t t = 0; t < 20u; ++t) {
                AeInputEventV3 ev{};
                ev.tick       = t;
                ev.source     = 0u;
                ev.command_id = static_cast<uint32_t>(t + 1u);
                ev.action     = 1u;
                ev.v[0]       = static_cast<int64_t>((t % 5u) + 2u);
                expectedScore += ev.v[0];
                expectedPosX  += 1000 + ev.v[0] * 250;
                nativeStepper.begin({ev}, {}, sp1);
                (void)nativeStepper.commit();
            }
            const ae::session::SaveV3 nativeSaveV2 = nativeStepper.save();
            require(nativeSaveV2.schema_version == 2u, "native save must be schema v2");
            require(nativeSaveV2.game_id_hash == ae::core::computeSaveGameIdHash(plugin->gameId()),
                    "LSS2 game_id_hash must match plugin gameId");
            const std::vector<uint8_t> nativeLss2Bytes = nativeSaveV2.encode();
            require(nativeLss2Bytes.size() >= ae::core::kSaveLss2Header &&
                    std::memcmp(nativeLss2Bytes.data(), "LSS2", 4) == 0,
                    "SaveV3::encode must emit canonical LSS2 header");

            // 2. Construct equivalent v1 save in BOTH LSS2 and legacy LSS1 containers
            ae::session::SaveV3 legacySave;
            legacySave.game_identity     = plugin->gameId() + " 1.0.0";
            legacySave.schema_version    = 1u;
            legacySave.game_id_hash      = ae::core::computeSaveGameIdHash(plugin->gameId());
            legacySave.seed              = kSeed;
            legacySave.config_xxh3_64    = nativeStepper.configHash();
            legacySave.data_pack_xxh3_64 = nativeStepper.dataPackHash();
            legacySave.tick              = 20u;
            legacySave.elapsed_ms        = static_cast<int32_t>((20ULL * 1000ULL) / 60ULL);
            legacySave.state_hash_64     = 0ULL;
            legacySave.payload           = makeValidV1Payload(kSeed, 20u, expectedScore, expectedPosX);

            const std::vector<uint8_t> legacyLss2Bytes = legacySave.encode();
            const std::vector<uint8_t> legacyLss1Bytes = legacySave.encodeLss1();
            require(std::memcmp(legacyLss2Bytes.data(), "LSS2", 4) == 0, "legacy LSS2 magic");
            require(std::memcmp(legacyLss1Bytes.data(), "LSS1", 4) == 0, "legacy LSS1 magic");

            // Verify LSS1 backward-compatible parsing
            const ae::session::SaveV3 parsedLss1 = ae::session::SaveV3::parse(
                legacyLss1Bytes.data(), legacyLss1Bytes.size(), "legacy.lss1");
            require(parsedLss1.container_format == ae::core::SaveContainerFormat::Lss1, "LSS1 detected");
            require(parsedLss1.schema_version == 1u && parsedLss1.payload == legacySave.payload,
                    "LSS1 backward-compat parse mismatch");

            // 3. Verify 5 corrupt save classes NEVER mutate even 1 byte of live state
            ae::session::StepperV3 liveStepper(plugin, 9999ULL, cfgBytes, dpBytes, nullptr);
            {
                AeInputEventV3 ev{};
                ev.tick = 0; ev.command_id = 1; ev.action = 1; ev.v[0] = 42;
                liveStepper.begin({ev}, {}, sp1);
                (void)liveStepper.commit();
            }
            const size_t stBytes = liveStepper.stateBytes();
            std::vector<uint8_t> snapBase(stBytes), snapPrev(stBytes), snapLive(stBytes);
            std::memcpy(snapBase.data(), liveStepper.baseState(), stBytes);
            std::memcpy(snapPrev.data(), liveStepper.prevState(), stBytes);
            std::memcpy(snapLive.data(), liveStepper.liveState(), stBytes);
            const AeStepSummaryV3 snapSummary = liveStepper.lastCommitted();

            auto assertZeroMutation = [&](const std::vector<uint8_t>& badBytes,
                                          ae::session::SaveLoadErrorCode wantCode,
                                          const char* caseName) {
                const auto lr = liveStepper.loadSaveAtomic(badBytes.data(), badBytes.size(), caseName);
                require(!lr.ok, std::string("Corrupt save unexpectedly accepted: ") + caseName);
                require(lr.error_code == wantCode,
                        std::string("Unexpected error_code for ") + caseName + ": got " +
                            ae::session::saveLoadErrorCodeName(lr.error_code));
                require(std::memcmp(snapBase.data(), liveStepper.baseState(), stBytes) == 0,
                        std::string("baseState_ mutated on ") + caseName);
                require(std::memcmp(snapPrev.data(), liveStepper.prevState(), stBytes) == 0,
                        std::string("prevState_ mutated on ") + caseName);
                require(std::memcmp(snapLive.data(), liveStepper.liveState(), stBytes) == 0,
                        std::string("liveState_ mutated on ") + caseName);
                require(std::memcmp(&snapSummary, &liveStepper.lastCommitted(), sizeof(AeStepSummaryV3)) == 0,
                        std::string("committedSummary_ mutated on ") + caseName);
            };

            // Corrupt 1: Magic corruption
            {
                auto b = legacyLss2Bytes;
                b[0] = 'X';
                assertZeroMutation(b, ae::session::SaveLoadErrorCode::InvalidMagic, "corrupt_magic");
            }
            // Corrupt 2: 1-bit flip in payload (breaks payload XXH3-64 checksum)
            {
                auto b = legacyLss2Bytes;
                b.back() ^= 0x01u;
                assertZeroMutation(b, ae::session::SaveLoadErrorCode::ChecksumMismatch, "checksum_1bit_flip");
            }
            // Corrupt 3: Truncated save
            {
                auto b = legacyLss2Bytes;
                b.resize(b.size() - 12u);
                assertZeroMutation(b, ae::session::SaveLoadErrorCode::Truncated, "truncated_save");
            }
            // Corrupt 4: Unsupported future schema version (v99)
            {
                ae::session::SaveV3 fut = legacySave;
                fut.schema_version = 99u;
                assertZeroMutation(fut.encode(), ae::session::SaveLoadErrorCode::UnsupportedSchemaVersion, "unsupported_version");
            }
            // Corrupt 5: Valid LSS2 header/checksum, but corrupt inner payload rejected by plugin migrate()
            {
                ae::session::SaveV3 badInner = legacySave;
                badInner.payload[0] ^= 0xFFu; // breaks v1 inner magic & checksum
                assertZeroMutation(badInner.encode(), ae::session::SaveLoadErrorCode::PluginRejected, "plugin_rejected");
            }

            // 4. Atomic v1 -> v2 migration from BOTH LSS2 and LSS1, then run 60 ticks and verify 0-bit match with native v2!
            const auto migLss2Res = liveStepper.loadSaveAtomic(legacyLss2Bytes.data(), legacyLss2Bytes.size(), "v1_lss2");
            require(migLss2Res.ok && migLss2Res.migrated &&
                    migLss2Res.from_schema_version == 1u && migLss2Res.to_schema_version == 2u,
                    "LSS2 v1 -> v2 migration failed: " + migLss2Res.message);

            ae::session::StepperV3 lss1Stepper(plugin, 7777ULL, cfgBytes, dpBytes, nullptr);
            const auto migLss1Res = lss1Stepper.loadSaveAtomic(legacyLss1Bytes.data(), legacyLss1Bytes.size(), "v1_lss1");
            require(migLss1Res.ok && migLss1Res.migrated &&
                    migLss1Res.container_format == ae::core::SaveContainerFormat::Lss1,
                    "LSS1 v1 -> v2 migration failed: " + migLss1Res.message);

            ae::core::StateHashChain nativeChain, migLss2Chain, migLss1Chain;
            for (uint64_t t = 0; t < 60u; ++t) {
                AeInputEventV3 ev{};
                ev.tick       = 20u + t;
                ev.source     = 0u;
                ev.command_id = static_cast<uint32_t>(100u + t);
                ev.action     = (t % 7u == 0u) ? 2u : 1u;
                ev.v[0]       = static_cast<int64_t>((t % 9u) + 1u);

                nativeStepper.begin({ev}, {}, sp1);
                const auto cNat = nativeStepper.commit();

                liveStepper.begin({ev}, {}, sp1);
                const auto cM2 = liveStepper.commit();

                lss1Stepper.begin({ev}, {}, sp1);
                const auto cM1 = lss1Stepper.commit();

                require(std::memcmp(&cNat.summary, &cM2.summary, sizeof(AeStepSummaryV3)) == 0,
                        "LSS2 migrated summary diverged from native v2 at offset tick " + std::to_string(t));
                require(std::memcmp(&cNat.summary, &cM1.summary, sizeof(AeStepSummaryV3)) == 0,
                        "LSS1 migrated summary diverged from native v2 at offset tick " + std::to_string(t));

                nativeChain.push(cNat.summary.tick, cNat.summary.state_hash_64);
                migLss2Chain.push(cM2.summary.tick, cM2.summary.state_hash_64);
                migLss1Chain.push(cM1.summary.tick, cM1.summary.state_hash_64);
            }
            require(nativeChain.chain_hash == migLss2Chain.chain_hash &&
                    nativeChain.chain_hash == migLss1Chain.chain_hash,
                    "60-tick state hash chains must be 0-bit identical");

            // 5. End-to-end `reify gate` `save_migrate` verification (both ACCEPT and REJECT!)
            const fs::path gateDir = tmpDir / "gate_save_migrate";
            fs::create_directories(gateDir);
            fs::copy_file(pluginPath, gateDir / "plugin.so", fs::copy_options::overwrite_existing);
            writeBytesFile(gateDir / "config.bin", cfgBytes.data(), cfgBytes.size());
            writeBytesFile(gateDir / "data_pack.bin", dpBytes.data(), dpBytes.size());
            writeBytesFile(gateDir / "legacy_v1.ses", legacyLss2Bytes.data(), legacyLss2Bytes.size());
            writeBytesFile(gateDir / "ref_v2.ses", nativeLss2Bytes.data(), nativeLss2Bytes.size());

            // Build deterministic 10-tick tape + matching evidence_json for G1 + G_SAVE_MIGRATE
            ae::session::StepperV3 tapeStepper(plugin, kSeed, cfgBytes, dpBytes, nullptr);
            std::vector<AeInputEventV3> tapeEvs;
            ae::Sha256 evStateChain;
            uint64_t l3Mask = 0;
            uint64_t l3Hits0 = 0, l3Hits1 = 0;
            for (uint32_t t = 0; t < 10u; ++t) {
                AeInputEventV3 ev{};
                ev.tick = t; ev.source = 0u; ev.command_id = t + 1u;
                ev.action = (t == 3u) ? 2u : 1u; ev.v[0] = 3;
                tapeEvs.push_back(ev);
                tapeStepper.begin({ev}, {}, sp1);
                const auto c = tapeStepper.commit();
                evStateChain.update(&c.summary, sizeof(c.summary));
                l3Mask |= c.summary.l3_event_mask;
                if ((c.summary.l3_event_mask >> 0) & 1ULL) ++l3Hits0;
                if ((c.summary.l3_event_mask >> 1) & 1ULL) ++l3Hits1;
            }
            ae::writeInputTapeV3((gateDir / "input.aei3").string(),
                                 kSeed, 60u, plugin->gameId(),
                                 nativeStepper.configHash(), nativeStepper.dataPackHash(),
                                 1u, 1u, 10u, tapeEvs, {});

            ae::Json evJson = ae::Json::object();
            evJson["run_id"] = "r2a_save_migrate_gate_run";
            ae::Json g1e = ae::Json::object();
            g1e["state_chain_sha256"]  = ae::Sha256::toHex(evStateChain.finalBytes().data());
            g1e["l3_event_mask"]       = ae::hexU64(l3Mask);
            g1e["fuzz_ticks"]          = 200;
            g1e["violations_total"]    = 0;
            g1e["snapshot_mismatches"] = 0;
            g1e["live_equals_replay"]  = true;
            ae::Json l3c = ae::Json::object();
            l3c["step_tick"]                    = static_cast<int64_t>(l3Hits0);
            l3c["state_migrated_or_progressed"] = static_cast<int64_t>(l3Hits1);
            g1e["l3_coverage"] = l3c;
            evJson["G1"] = g1e;
            writeTextFile(gateDir / "evidence.json", evJson.dump(2) + "\n");

            // Policy with capability array `["custom_invariants", "save_migrate"]`
            ae::Json policy = ae::Json::object();
            policy["version"] = "ae.policy/2";
            policy["capabilities"] = ae::Json(ae::Json::Array{"custom_invariants", "save_migrate"});
            ae::Json g1p = ae::Json::object();
            g1p["min_ticks"]              = 100;
            g1p["independent_fuzz_ticks"] = 100;
            g1p["require_all_l3_cells"]   = true;
            policy["G1"] = g1p;
            ae::Json smp = ae::Json::object();
            smp["verify_ticks"] = 60;
            policy["G_SAVE_MIGRATE"] = smp;
            const std::string policyStr = policy.dump(2) + "\n";
            writeTextFile(gateDir / "policy.json", policyStr);
            const std::string policySha = ae::Sha256::hex(policyStr);

            auto writeBundle = [&](const std::string& bname, const std::string& legFile) {
                ae::Json b = ae::Json::object();
                b["version"]           = "ae.bundle/3";
                b["game_id"]           = plugin->gameId();
                b["run_id"]            = "r2a_save_migrate_gate_run";
                b["abi_version"]       = 3;
                b["abi_layout_hash"]   = ae::hexU64(ae_abi_v3_compute_layout_hash());
                b["tick_count"]        = 10;
                b["config_xxh3_64"]    = ae::hexU64(nativeStepper.configHash());
                b["data_pack_xxh3_64"] = ae::hexU64(nativeStepper.dataPackHash());
                ae::Json arts = ae::Json::object();
                arts["evidence_json"]   = makeArtifactEntry(gateDir, "evidence.json");
                arts["input_tape"]      = makeArtifactEntry(gateDir, "input.aei3");
                arts["plugin_so"]       = makeArtifactEntry(gateDir, "plugin.so");
                arts["config_bytes"]    = makeArtifactEntry(gateDir, "config.bin");
                arts["data_pack_bytes"] = makeArtifactEntry(gateDir, "data_pack.bin");
                arts["legacy_save"]     = makeArtifactEntry(gateDir, legFile);
                arts["reference_save"]  = makeArtifactEntry(gateDir, "ref_v2.ses");
                b["plugin_sha256"]      = arts["plugin_so"]["sha256"];
                b["input_tape_sha256"]  = arts["input_tape"]["sha256"];
                b["artifacts"]          = arts;
                writeTextFile(gateDir / bname, b.dump(2) + "\n");
            };

            writeBundle("bundle_pass.json", "legacy_v1.ses");
            ae::GateRunOptions gopts;
            gopts.policy_path   = (gateDir / "policy.json").string();
            gopts.policy_sha256 = policySha;
            gopts.bundle_path   = (gateDir / "bundle_pass.json").string();
            gopts.out_dir       = (gateDir / "out_pass").string();
            ae::Json gateSummaryPass;
            AeGateVerdict verdictPass{};
            const int rcPass = ae::runAeGateV1(gopts, gateSummaryPass, &verdictPass);
            require(rcPass == 0 && verdictPass.promotion_authorized == 1u &&
                    gateSummaryPass.at("gates").at("G_SAVE_MIGRATE").asString() == "pass",
                    "reify gate save_migrate valid bundle must PASS: " + gateSummaryPass.dump());

            // Now test REJECT when legacy_save is corrupt!
            auto badLegacy = legacyLss2Bytes;
            badLegacy.back() ^= 0x01u;
            writeBytesFile(gateDir / "legacy_corrupt.ses", badLegacy.data(), badLegacy.size());
            writeBundle("bundle_reject.json", "legacy_corrupt.ses");
            gopts.bundle_path = (gateDir / "bundle_reject.json").string();
            gopts.out_dir     = (gateDir / "out_reject").string();
            ae::Json gateSummaryRej;
            AeGateVerdict verdictRej{};
            const int rcRej = ae::runAeGateV1(gopts, gateSummaryRej, &verdictRej);
            require(rcRej == 1 && verdictRej.promotion_authorized == 0u &&
                    gateSummaryRej.at("gates").at("G_SAVE_MIGRATE").asString() == "reject",
                    "reify gate save_migrate corrupt bundle must REJECT: " + gateSummaryRej.dump());

            ae::Json pa = ae::Json::object();
            pa["native_60tick_chain_xxh3"]   = hex64(nativeChain.chain_hash);
            pa["migrated_lss2_60tick_xxh3"]  = hex64(migLss2Chain.chain_hash);
            pa["migrated_lss1_60tick_xxh3"]  = hex64(migLss1Chain.chain_hash);
            pa["corrupt_cases_zero_mutated"] = 5;
            pa["gate_save_migrate_accept"]   = true;
            pa["gate_save_migrate_reject"]   = true;
            metrics["pillar_a_save_migrate"] = pa;
            std::cout << "[PASS] Pillar A: LSS2+LSS1 v1->v2 60-tick 0-bit match (" << hex64(nativeChain.chain_hash)
                      << "), 5/5 corrupt 0-byte mutation, reify gate save_migrate PASS+REJECT\n";
        }

        // =====================================================================
        // PILLAR B: Structured Diagnostics JSON (`reify.diagnostics/1`)
        // =====================================================================
        {
            ae::core::Diagnostics diag;

            // 1. Pass timing samples (CPU & GPU separated, 100 samples each)
            for (int i = 1; i <= 100; ++i) {
                diag.recordPassTimeUs("sim_step", ae::core::PassScopeKind::Cpu, static_cast<double>(i) * 10.0);
                diag.recordPassTimeUs("shadow_csm", ae::core::PassScopeKind::Gpu, static_cast<double>(i) * 25.0);
            }
            {
                ae::core::ScopedPassTimer t(diag, "scoped_probe", ae::core::PassScopeKind::Cpu, 100u, true);
                volatile uint64_t sink = 0;
                for (int k = 0; k < 200; ++k) sink += static_cast<uint64_t>(k);
                (void)sink;
            }

            ae::core::PassTimingStats simSt{};
            require(diag.getPassStats("sim_step", ae::core::PassScopeKind::Cpu, simSt), "sim_step stats missing");
            require(simSt.sample_count == 100u, "sim_step n != 100");
            require(std::abs(simSt.mean_us - 505.0) < 1e-6, "sim_step mean_us mismatch");
            require(std::abs(simSt.median_us - 505.0) < 1e-6, "sim_step median_us mismatch");
            require(std::abs(simSt.p95_us - 950.5) < 1e-6, "sim_step p95_us mismatch");
            require(std::abs(simSt.p99_us - 990.1) < 1e-6, "sim_step p99_us mismatch");
            require(std::abs(simSt.max_us - 1000.0) < 1e-6, "sim_step max_us mismatch");
            uint64_t histSum = 0;
            for (uint64_t c : simSt.histogram) histSum += c;
            require(histSum == 100u, "sim_step histogram count sum != 100");

            // 2. Module & global M4 Max 250 MiB GPU allocation budget tracking
            constexpr uint64_t kMiB = 1024ULL * 1024ULL;
            constexpr uint64_t kM4MaxCapBytes = 250ULL * kMiB;
            diag.setTotalBudget(ae::core::BudgetDomain::GpuMemory, kM4MaxCapBytes);
            diag.setModuleBudget("ae_gfx", ae::core::BudgetDomain::GpuMemory, 200ULL * kMiB);
            diag.setModuleBudget("ae_geo", ae::core::BudgetDomain::CpuMemory, 64ULL * kMiB);

            diag.recordAlloc("ae_gfx", ae::core::BudgetDomain::GpuMemory, 180ULL * kMiB);
            diag.recordAlloc("ae_geo", ae::core::BudgetDomain::CpuMemory, 32ULL * kMiB);
            require(!diag.anyOverBudget(), "Must NOT be over budget below 250 MiB / 200 MiB");

            // Exceed both module (200 MiB) and global M4 Max cap (250 MiB)
            diag.recordAlloc("ae_gfx", ae::core::BudgetDomain::GpuMemory, 80ULL * kMiB); // 260 MiB
            require(diag.anyOverBudget(), "Must detect over_budget when exceeding 250 MiB cap");
            const auto gpuTotPeak = diag.collectTotalBudgetStats(ae::core::BudgetDomain::GpuMemory);
            require(gpuTotPeak.current_bytes == 260ULL * kMiB && gpuTotPeak.peak_bytes == 260ULL * kMiB &&
                    gpuTotPeak.currently_over_budget && gpuTotPeak.peak_over_budget && gpuTotPeak.over_budget,
                    "Total GPU budget stats mismatch at peak");

            // Free back under budget: currently_over_budget becomes false, peak_over_budget remains true!
            diag.recordFree("ae_gfx", ae::core::BudgetDomain::GpuMemory, 100ULL * kMiB); // 160 MiB
            const auto gpuTotAfter = diag.collectTotalBudgetStats(ae::core::BudgetDomain::GpuMemory);
            require(gpuTotAfter.current_bytes == 160ULL * kMiB && !gpuTotAfter.currently_over_budget &&
                    gpuTotAfter.peak_over_budget && gpuTotAfter.over_budget,
                    "Total GPU budget stats mismatch after free");

            // 3. CrashTailLog: push 100 entries (1..100 + 1 scoped marker already pushed => verify last 64!)
            diag.crashTail().clear();
            for (uint64_t i = 1; i <= 100u; ++i) {
                if (i % 4u == 1u)      diag.logTick(i, 0xABCD0000ULL + i, "step_ok");
                else if (i % 4u == 2u) diag.logInput(i, static_cast<uint32_t>(i), "cmd", "move");
                else if (i % 4u == 3u) diag.logPassMarker(i, "sim_step", "end", i * 1000ULL);
                else                   diag.logEvent(i, "ev", "marker", i);
            }
            const auto snap = diag.crashTail().snapshot();
            require(snap.size() == 64u, "CrashTailLog must retain exactly 64 entries");
            require(snap.front().seq == 37u && snap.back().seq == 100u,
                    "CrashTailLog chronological ring wrap mismatch (expected seq 37..100)");
            for (size_t i = 1; i < snap.size(); ++i) {
                require(snap[i].seq == snap[i - 1].seq + 1u, "CrashTailLog sequence not strictly consecutive");
            }

            // 4. Atomic JSON dump + parse validation (`reify.diagnostics/1`)
            const fs::path diagPath = tmpDir / "diagnostics.json";
            require(diag.dumpAtomic(diagPath.string(), "exception:simulated_oom", 0), "dumpAtomic failed");
            const std::string diagText = readTextFile(diagPath);
            const ae::Json dj = ae::Json::parse(diagText);
            require(dj.at("schema").asString() == "reify.diagnostics/1", "schema version mismatch");
            require(dj.at("termination_reason").asString() == "exception:simulated_oom", "termination_reason mismatch");
            require(dj.at("any_over_budget").asBool(), "any_over_budget must be true");
            require(dj.at("passes").asArray().size() == 3u, "expected 3 pass entries");
            require(dj.at("crash_tail").at("capacity").asInt() == 64, "crash_tail capacity != 64");
            require(dj.at("crash_tail").at("total_events_pushed").asInt() == 100, "total_events_pushed != 100");
            require(dj.at("crash_tail").at("retained_count").asInt() == 64, "retained_count != 64");
            const auto& entries = dj.at("crash_tail").at("entries").asArray();
            require(entries.size() == 64u &&
                    entries.front().at("seq").asInt() == 37 &&
                    entries.back().at("seq").asInt() == 100,
                    "Restored JSON crash_tail entries mismatch");

            // 5. Async-signal-safe crash dump verification
            const fs::path sigPath = tmpDir / "diagnostics_signal.json";
            require(diag.dumpSignalSafe(sigPath.string().c_str(), SIGABRT), "dumpSignalSafe failed");
            const ae::Json sj = ae::Json::parse(readTextFile(sigPath));
            require(sj.at("schema").asString() == "reify.diagnostics/1" &&
                    sj.at("signal_safe_dump").asBool() &&
                    sj.at("signal").asInt() == SIGABRT &&
                    sj.at("crash_tail").at("entries").asArray().size() == 64u,
                    "Signal-safe diagnostics JSON validation failed");

            ae::Json pb = ae::Json::object();
            pb["schema"]               = "reify.diagnostics/1";
            pb["sim_step_mean_us"]     = simSt.mean_us;
            pb["sim_step_p95_us"]      = simSt.p95_us;
            pb["sim_step_p99_us"]      = simSt.p99_us;
            pb["gpu_peak_bytes"]       = static_cast<int64_t>(gpuTotAfter.peak_bytes);
            pb["gpu_budget_bytes"]     = static_cast<int64_t>(kM4MaxCapBytes);
            pb["over_budget_detected"] = gpuTotAfter.over_budget;
            pb["crash_tail_restored"]  = 64;
            pb["signal_safe_dump_ok"]  = true;
            metrics["pillar_b_diagnostics"] = pb;
            std::cout << "[PASS] Pillar B: reify.diagnostics/1 pass stats, 250 MiB over-budget detect, 64-entry crash tail & signal-safe dump\n";
        }

        // =====================================================================
        // PILLAR C-1: KTX2 / BC7 3-Level Mip Chain Parser + 4 Corrupt Rejections
        // =====================================================================
        {
            std::vector<std::vector<uint8_t>> bc7Mips(3);
            const uint32_t dims[3] = {64u, 32u, 16u};
            for (int lvl = 0; lvl < 3; ++lvl) {
                const size_t nBytes = ae::geo::ktx2ExpectedMipBytes(
                    ae::geo::Ktx2VkFormat::BC7_UNORM_BLOCK, dims[lvl], dims[lvl], 1u);
                bc7Mips[static_cast<size_t>(lvl)].resize(nBytes);
                for (size_t i = 0; i < nBytes; ++i) {
                    bc7Mips[static_cast<size_t>(lvl)][i] = static_cast<uint8_t>((i * 37u + static_cast<size_t>(lvl) * 13u) & 0xFFu);
                }
            }
            const std::vector<uint8_t> ktx2Bytes = ae::geo::encodeKtx2(
                ae::geo::Ktx2VkFormat::BC7_UNORM_BLOCK, 64u, 64u, bc7Mips);

            const fs::path ktx2Path = tmpDir / "synthetic_bc7.ktx2";
            writeBytesFile(ktx2Path, ktx2Bytes.data(), ktx2Bytes.size());

            const auto lr = ae::geo::loadKtx2File(ktx2Path.string());
            require(lr.ok && lr.error_code == ae::geo::Ktx2ErrorCode::Ok, "BC7 KTX2 load failed: " + lr.message);
            require(lr.texture.vkFormat == ae::geo::Ktx2VkFormat::BC7_UNORM_BLOCK, "BC7 format mismatch");
            require(lr.texture.isCompressed && !lr.texture.isSrgb, "BC7 flags mismatch");
            require(lr.texture.width == 64u && lr.texture.height == 64u && lr.texture.levelCount == 3u, "BC7 dims/levels mismatch");
            require(lr.texture.dfd.colorModel == ae::geo::kKhrDfModelBc7 &&
                    lr.texture.dfd.blockDim[0] == 4u && lr.texture.dfd.blockDim[1] == 4u &&
                    lr.texture.dfd.bytesPlane[0] == 16u,
                    "BC7 DFD validation mismatch");
            for (size_t lvl = 0; lvl < 3u; ++lvl) {
                require(lr.texture.levels[lvl].width == dims[lvl] && lr.texture.levels[lvl].height == dims[lvl],
                        "BC7 mip dims mismatch");
                require(lr.texture.levels[lvl].bytes == bc7Mips[lvl], "BC7 mip payload bytes mismatch");
            }

            // Also verify RGBA8_SRGB 3-level mip chain
            std::vector<std::vector<uint8_t>> rgbaMips(3);
            for (int lvl = 0; lvl < 3; ++lvl) {
                const uint32_t d = 16u >> lvl;
                rgbaMips[static_cast<size_t>(lvl)].assign(static_cast<size_t>(d) * d * 4u, static_cast<uint8_t>(0x40u + lvl));
            }
            const auto rgbaKtx2 = ae::geo::encodeKtx2(ae::geo::Ktx2VkFormat::R8G8B8A8_SRGB, 16u, 16u, rgbaMips);
            const auto rgbaLr = ae::geo::loadKtx2Memory(rgbaKtx2.data(), rgbaKtx2.size(), "rgba8.ktx2");
            require(rgbaLr.ok && !rgbaLr.texture.isCompressed && rgbaLr.texture.isSrgb && rgbaLr.texture.levelCount == 3u,
                    "RGBA8_SRGB KTX2 parse failed: " + rgbaLr.message);

            // 4 Corrupt KTX2 rejection tests
            // 1. Corrupt magic
            {
                auto bad = ktx2Bytes;
                bad[0] = 0x00u;
                const auto r = ae::geo::loadKtx2Memory(bad.data(), bad.size(), "bad_magic.ktx2");
                require(!r.ok && r.error_code == ae::geo::Ktx2ErrorCode::InvalidMagic, "KTX2 bad magic not rejected");
            }
            // 2. Truncated mip payload
            {
                auto bad = ktx2Bytes;
                bad.resize(bad.size() - 64u);
                const auto r = ae::geo::loadKtx2Memory(bad.data(), bad.size(), "trunc_mip.ktx2");
                require(!r.ok && r.error_code == ae::geo::Ktx2ErrorCode::TruncatedMipData, "KTX2 truncated mip not rejected");
            }
            // 3. Unsupported vkFormat (999)
            {
                auto bad = ktx2Bytes;
                bad[12] = 0xE7u; bad[13] = 0x03u; bad[14] = 0x00u; bad[15] = 0x00u;
                const auto r = ae::geo::loadKtx2Memory(bad.data(), bad.size(), "bad_fmt.ktx2");
                require(!r.ok && r.error_code == ae::geo::Ktx2ErrorCode::UnsupportedFormat, "KTX2 unsupported format not rejected");
            }
            // 4. Unsupported supercompressionScheme (= 2 Zstd) + Corrupt DFD (colorModel mismatch)
            {
                auto badSc = ktx2Bytes;
                badSc[44] = 2u;
                const auto rSc = ae::geo::loadKtx2Memory(badSc.data(), badSc.size(), "bad_supercomp.ktx2");
                require(!rSc.ok && rSc.error_code == ae::geo::Ktx2ErrorCode::UnsupportedSupercompression,
                        "KTX2 unsupported supercompression not rejected");

                auto badDfd = ktx2Bytes;
                const uint32_t dfdOff = 80u + 3u * 24u;
                badDfd[dfdOff + 12u] = 1u; // RGBSDA instead of BC7!
                const auto rDfd = ae::geo::loadKtx2Memory(badDfd.data(), badDfd.size(), "bad_dfd.ktx2");
                require(!rDfd.ok && rDfd.error_code == ae::geo::Ktx2ErrorCode::InvalidDfd,
                        "KTX2 mismatched DFD not rejected");
            }

            ae::Json pk = ae::Json::object();
            pk["bc7_levels"]       = static_cast<int64_t>(lr.texture.levelCount);
            pk["bc7_hash_xxh3"]    = hex64(lr.texture.contentHashXxh3);
            pk["rgba8_hash_xxh3"]  = hex64(rgbaLr.texture.contentHashXxh3);
            pk["corrupt_rejected"] = 5;
            metrics["pillar_c_ktx2"] = pk;
            std::cout << "[PASS] Pillar C-1: KTX2/BC7 3-level mip chain (" << hex64(lr.texture.contentHashXxh3)
                      << ") + RGBA8 + 5/5 corrupt rejections\n";
        }

        // =====================================================================
        // PILLAR C-2: GLB Animation Clip Runtime Player (Synthetic + Khronos GLBs)
        // =====================================================================
        {
            ae::Json pa = ae::Json::object();

            // Always run synthetic 32-bone STEP/LINEAR/CUBICSPLINE asset
            const auto synAsset = buildSyntheticAnimAsset();
            uint32_t synBones = 0;
            size_t synUnique = 0;
            const uint64_t synHash = runAnimPlayer60Frames(synAsset, "synthetic_rig32", synBones, synUnique);
            require(synBones == ae::geo::kMaxRigBones, "synthetic rig must populate all kMaxRigBones slots");
            pa["synthetic_32bone_60f_xxh3"] = hex64(synHash);
            pa["synthetic_active_bones"]    = static_cast<int64_t>(synBones);
            pa["synthetic_unique_poses"]    = static_cast<int64_t>(synUnique);

            // Real Khronos sample GLBs when available
            std::string cesiumPath, interpPath;
            if (!sampleDir.empty()) {
                if (fs::exists(fs::path(sampleDir) / "CesiumMan.glb")) {
                    cesiumPath = (fs::path(sampleDir) / "CesiumMan.glb").string();
                }
                if (fs::exists(fs::path(sampleDir) / "InterpolationTest.glb")) {
                    interpPath = (fs::path(sampleDir) / "InterpolationTest.glb").string();
                }
            }

            if (!cesiumPath.empty()) {
                ae::geo::GltfImportOptions opt;
                opt.rejectNonUniformJointScale = false;
                opt.decodeImagesAndBuildMips   = false;
                const auto cesium = ae::geo::importGltfFile(cesiumPath, opt);
                require(cesium.ok, "Failed importing CesiumMan.glb");
                uint32_t cBones = 0;
                size_t cUnique = 0;
                const uint64_t cHash = runAnimPlayer60Frames(cesium, "CesiumMan.glb", cBones, cUnique);
                pa["cesium_man_60f_xxh3"]    = hex64(cHash);
                pa["cesium_man_active_bones"] = static_cast<int64_t>(cBones);
                pa["cesium_man_unique_poses"] = static_cast<int64_t>(cUnique);
                std::cout << "[PASS] Pillar C-2a: Khronos CesiumMan.glb 60-frame anim hash=" << hex64(cHash)
                          << " (bones=" << cBones << ", unique_poses=" << cUnique << ")\n";
            } else {
                pa["cesium_man_60f_xxh3"] = "not_provided";
            }

            if (!interpPath.empty()) {
                ae::geo::GltfImportOptions opt;
                opt.rejectNonUniformJointScale = false;
                opt.decodeImagesAndBuildMips   = false;
                const auto interp = ae::geo::importGltfFile(interpPath, opt);
                require(interp.ok, "Failed importing InterpolationTest.glb");
                uint32_t iBones = 0;
                size_t iUnique = 0;
                const uint64_t iHash = runAnimPlayer60Frames(interp, "InterpolationTest.glb", iBones, iUnique);
                pa["interpolation_test_60f_xxh3"]    = hex64(iHash);
                pa["interpolation_test_active_bones"] = static_cast<int64_t>(iBones);
                pa["interpolation_test_unique_poses"] = static_cast<int64_t>(iUnique);
                std::cout << "[PASS] Pillar C-2b: Khronos InterpolationTest.glb 60-frame anim hash=" << hex64(iHash)
                          << " (bones=" << iBones << ", unique_poses=" << iUnique << ")\n";
            } else {
                pa["interpolation_test_60f_xxh3"] = "not_provided";
            }

            metrics["pillar_c_anim_player"] = pa;
            std::cout << "[PASS] Pillar C-2: GltfAnimPlayer synthetic 32-bone STEP/LINEAR/CUBICSPLINE hash="
                      << hex64(synHash) << "\n";
        }

        // =====================================================================
        // PILLAR C-3: Content-Hash Asset Cache (Miss -> Rename/mtime Hit -> 1-bit Miss -> Corrupt Rebuild)
        // =====================================================================
        {
            const fs::path cacheDir = tmpDir / "asset_cache";
            ae::geo::ContentAssetCache cache(cacheDir.string());

            // Pick real CesiumMan.glb if available so miss/hit speedup reflects real GLB import + meshopt!
            fs::path inputA = tmpDir / "asset_original_name.bin";
            bool usingCesium = false;
            if (!sampleDir.empty() && fs::exists(fs::path(sampleDir) / "CesiumMan.glb")) {
                fs::copy_file(fs::path(sampleDir) / "CesiumMan.glb", inputA, fs::copy_options::overwrite_existing);
                usingCesium = true;
            } else {
                // Synthetic 64 KiB asset payload
                std::vector<uint8_t> syn(65536u);
                for (size_t i = 0; i < syn.size(); ++i) syn[i] = static_cast<uint8_t>((i * 131u + 7u) & 0xFFu);
                writeBytesFile(inputA, syn.data(), syn.size());
            }

            uint64_t builderCalls = 0;
            auto builder = [&](const uint8_t* data, size_t len, std::vector<uint8_t>& out) -> bool {
                ++builderCalls;
                if (usingCesium) {
                    // Real GLB import + meshoptimizer pass on miss (expensive CPU work)
                    ae::geo::GltfImportOptions opt;
                    opt.rejectNonUniformJointScale = false;
                    opt.decodeImagesAndBuildMips   = false;
                    const auto imported = ae::geo::importGlbMemory(data, len, "<cached.glb>", opt);
                    if (imported.ok) {
                        out.clear();
                        ae::core::LeWriter w(out);
                        w.write_u64(imported.contentHashXxh3);
                        w.write_u32(imported.totalVertices);
                        w.write_u32(imported.totalTriangles);
                        w.write_u32(imported.totalMeshlets);
                        for (const auto& m : imported.meshes) {
                            for (const auto& p : m.primitives) {
                                for (const auto& v : p.positions) {
                                    w.write_f32(v.x); w.write_f32(v.y); w.write_f32(v.z);
                                }
                            }
                        }
                        return true;
                    }
                    // Fallback for 1-bit flipped GLB bytes (may fail glTF parse -> still produce deterministic processed binary)
                }
                // Deterministic CPU transform (multi-round XXH3 digest + expansion)
                out.resize(16384u);
                uint64_t h = ae::core::xxh3_64(data, len, 0xCA001ULL);
                for (size_t i = 0; i < out.size(); i += 8u) {
                    h = ae::core::xxh3_64(&h, sizeof(h), 0xCA002ULL + i);
                    std::memcpy(out.data() + i, &h, 8u);
                }
                return true;
            };

            constexpr uint64_t kOptSalt = 0x52324155ULL;

            // Step 1: Cold cache -> MISS & build
            const auto r1 = cache.getOrBuildFile(ae::geo::CacheAssetKind::GltfBundle, inputA.string(), kOptSalt, builder);
            require(r1.ok && r1.status == ae::geo::CacheStatus::MissBuilt && builderCalls == 1u,
                    "1st cache call must be MissBuilt");

            // Step 2: Rename file AND shift mtime +120s -> must be HIT (0 builder calls, 0-bit identical payload!)
            const fs::path inputRenamed = tmpDir / "completely_different_filename_mtime_changed.bin";
            fs::copy_file(inputA, inputRenamed, fs::copy_options::overwrite_existing);
            {
                const auto curTime = fs::last_write_time(inputRenamed);
                fs::last_write_time(inputRenamed, curTime + std::chrono::seconds(120));
            }
            const auto r2 = cache.getOrBuildFile(ae::geo::CacheAssetKind::GltfBundle, inputRenamed.string(), kOptSalt, builder);
            require(r2.ok && r2.status == ae::geo::CacheStatus::Hit && builderCalls == 1u,
                    "2nd call after rename+mtime change must be Hit");
            require(r2.contentKeyXxh3 == r1.contentKeyXxh3 && r2.payload == r1.payload,
                    "Cache hit payload must be 0-bit identical");

            // Step 3: Flip 1 single bit in input file -> immediate MISS & different key!
            const fs::path inputMutated = tmpDir / "asset_1bit_flipped.bin";
            {
                std::ifstream f(inputA, std::ios::binary | std::ios::ate);
                std::vector<uint8_t> b(static_cast<size_t>(f.tellg()));
                f.seekg(0, std::ios::beg);
                f.read(reinterpret_cast<char*>(b.data()), static_cast<std::streamsize>(b.size()));
                b[b.size() / 2u] ^= 0x01u;
                writeBytesFile(inputMutated, b.data(), b.size());
            }
            const auto r3 = cache.getOrBuildFile(ae::geo::CacheAssetKind::GltfBundle, inputMutated.string(), kOptSalt, builder);
            require(r3.ok && r3.status == ae::geo::CacheStatus::MissBuilt && builderCalls == 2u,
                    "1-bit mutated input must MISS and rebuild");
            require(r3.contentKeyXxh3 != r1.contentKeyXxh3, "1-bit mutation must produce distinct XXH3-64 key");

            // Step 4: Corrupt on-disk cache file for inputA (1-bit flip in payload) -> auto-reject & rebuild!
            {
                std::ifstream f(r1.cacheFilePath, std::ios::binary | std::ios::ate);
                std::vector<uint8_t> cb(static_cast<size_t>(f.tellg()));
                f.seekg(0, std::ios::beg);
                f.read(reinterpret_cast<char*>(cb.data()), static_cast<std::streamsize>(cb.size()));
                cb.back() ^= 0x01u;
                writeBytesFile(r1.cacheFilePath, cb.data(), cb.size());
            }
            const auto r4 = cache.getOrBuildFile(ae::geo::CacheAssetKind::GltfBundle, inputA.string(), kOptSalt, builder);
            require(r4.ok && r4.status == ae::geo::CacheStatus::RebuiltAfterCorruption &&
                    r4.corruptCacheRejected && builderCalls == 3u,
                    "Corrupt cache entry must be rejected and rebuilt");
            require(r4.payload == r1.payload, "Rebuilt payload must be 0-bit identical to original");

            // Step 5: Verify subsequent lookup after rebuild is a clean HIT
            const auto r5 = cache.getOrBuildFile(ae::geo::CacheAssetKind::GltfBundle, inputA.string(), kOptSalt, builder);
            require(r5.ok && r5.status == ae::geo::CacheStatus::Hit && builderCalls == 3u && r5.payload == r1.payload,
                    "Post-rebuild lookup must be clean Hit");

            const double speedup = (r2.elapsedUs > 1e-3) ? (r1.elapsedUs / r2.elapsedUs) : 0.0;
            ae::Json pc = ae::Json::object();
            pc["used_real_cesium_glb"]  = usingCesium;
            pc["content_key_xxh3"]      = hex64(r1.contentKeyXxh3);
            pc["payload_xxh3"]          = hex64(r1.payloadXxh3);
            pc["miss_us"]               = r1.elapsedUs;
            pc["hit_us"]                = r2.elapsedUs;
            pc["speedup_x"]             = speedup;
            pc["rename_mtime_hit"]      = true;
            pc["one_bit_flip_miss"]     = true;
            pc["corrupt_cache_rebuilt"] = true;
            pc["hits"]                  = static_cast<int64_t>(cache.metrics().hits);
            pc["misses"]                = static_cast<int64_t>(cache.metrics().misses);
            pc["corrupt_rejects"]       = static_cast<int64_t>(cache.metrics().corrupt_rejects);
            metrics["pillar_c_cache"]   = pc;
            std::cout << "[PASS] Pillar C-3: ContentAssetCache miss=" << r1.elapsedUs << "us hit=" << r2.elapsedUs
                      << "us (" << speedup << "x speedup), rename+mtime HIT, 1-bit MISS, corrupt REBUILT\n";
        }

        if (!outJsonPath.empty()) {
            writeTextFile(outJsonPath, metrics.dump(2) + "\n");
        }
        std::cout << "R2A_METRICS_JSON=" << metrics.dump() << "\n";

        fs::remove_all(tmpDir);
        return 0;
    } catch (const std::exception& ex) {
        std::cerr << "[ae_r2a_save_diag_assets_test] ERROR: " << ex.what() << "\n";
        return 1;
    }
}
