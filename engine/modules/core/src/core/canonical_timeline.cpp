// engine/modules/core/src/core/canonical_timeline.cpp — Single canonical ABI v3 clock validator,
// .aei3 tape header validator, and deterministic V3 tape timeline stepper/runner.
// Zero libm transcendental calls; zero game/genre vocabulary.

#include "ae/core/canonical_timeline.hpp"
#include "ae/core/hash.hpp"

#include <algorithm>
#include <array>
#include <cstdio>
#include <cstring>
#include <limits>

namespace ae::core {

namespace {

inline constexpr uint32_t kSha256K[64] = {
    0x428a2f98u, 0x71374491u, 0xb5c0fbcfu, 0xe9b5dba5u, 0x3956c25bu, 0x59f111f1u, 0x923f82a4u, 0xab1c5ed5u,
    0xd807aa98u, 0x12835b01u, 0x243185beu, 0x550c7dc3u, 0x72be5d74u, 0x80deb1feu, 0x9bdc06a7u, 0xc19bf174u,
    0xe49b69c1u, 0xefbe4786u, 0x0fc19dc6u, 0x240ca1ccu, 0x2de92c6fu, 0x4a7484aau, 0x5cb0a9dcu, 0x76f988dau,
    0x983e5152u, 0xa831c66du, 0xb00327c8u, 0xbf597fc7u, 0xc6e00bf3u, 0xd5a79147u, 0x06ca6351u, 0x14292967u,
    0x27b70a85u, 0x2e1b2138u, 0x4d2c6dfcu, 0x53380d13u, 0x650a7354u, 0x766a0abbu, 0x81c2c92eu, 0x92722c85u,
    0xa2bfe8a1u, 0xa81a664bu, 0xc24b8b70u, 0xc76c51a3u, 0xd192e819u, 0xd6990624u, 0xf40e3585u, 0x106aa070u,
    0x19a4c116u, 0x1e376c08u, 0x2748774cu, 0x34b0bcb5u, 0x391c0cb3u, 0x4ed8aa4au, 0x5b9cca4fu, 0x682e6ff3u,
    0x748f82eeu, 0x78a5636fu, 0x84c87814u, 0x8cc70208u, 0x90befffau, 0xa4506cebu, 0xbef9a3f7u, 0xc67178f2u
};

inline uint32_t rotr32(uint32_t x, uint32_t n) noexcept {
    return (x >> n) | (x << (32u - n));
}

struct CoreSha256 {
    uint32_t h[8]{};
    uint8_t  block[64]{};
    size_t   blockLen  = 0;
    uint64_t totalBits = 0;

    CoreSha256() { reset(); }

    void reset() noexcept {
        h[0] = 0x6a09e667u; h[1] = 0xbb67ae85u; h[2] = 0x3c6ef372u; h[3] = 0xa54ff53au;
        h[4] = 0x510e527fu; h[5] = 0x9b05688cu; h[6] = 0x1f83d9abu; h[7] = 0x5be0cd19u;
        blockLen  = 0;
        totalBits = 0;
    }

    void compress(const uint8_t b[64]) noexcept {
        uint32_t w[64];
        for (int i = 0; i < 16; ++i) {
            w[i] = (uint32_t(b[i * 4]) << 24) | (uint32_t(b[i * 4 + 1]) << 16) |
                   (uint32_t(b[i * 4 + 2]) << 8) | uint32_t(b[i * 4 + 3]);
        }
        for (int i = 16; i < 64; ++i) {
            const uint32_t s0 = rotr32(w[i - 15], 7) ^ rotr32(w[i - 15], 18) ^ (w[i - 15] >> 3);
            const uint32_t s1 = rotr32(w[i - 2], 17) ^ rotr32(w[i - 2], 19) ^ (w[i - 2] >> 10);
            w[i] = w[i - 16] + s0 + w[i - 7] + s1;
        }
        uint32_t a = h[0], bb = h[1], c = h[2], d = h[3], e = h[4], f = h[5], g = h[6], hh = h[7];
        for (int i = 0; i < 64; ++i) {
            const uint32_t S1 = rotr32(e, 6) ^ rotr32(e, 11) ^ rotr32(e, 25);
            const uint32_t ch = (e & f) ^ ((~e) & g);
            const uint32_t t1 = hh + S1 + ch + kSha256K[i] + w[i];
            const uint32_t S0 = rotr32(a, 2) ^ rotr32(a, 13) ^ rotr32(a, 22);
            const uint32_t maj = (a & bb) ^ (a & c) ^ (bb & c);
            const uint32_t t2 = S0 + maj;
            hh = g; g = f; f = e; e = d + t1;
            d = c; c = bb; bb = a; a = t1 + t2;
        }
        h[0] += a; h[1] += bb; h[2] += c; h[3] += d;
        h[4] += e; h[5] += f; h[6] += g; h[7] += hh;
    }

    void update(const void* data, size_t len) noexcept {
        if (!data || len == 0) return;
        const auto* p = static_cast<const uint8_t*>(data);
        totalBits += static_cast<uint64_t>(len) * 8ULL;
        while (len > 0) {
            const size_t take = std::min(len, 64u - blockLen);
            std::memcpy(block + blockLen, p, take);
            blockLen += take;
            p += take;
            len -= take;
            if (blockLen == 64u) {
                compress(block);
                blockLen = 0;
            }
        }
    }

    std::string hexDigest() const {
        CoreSha256 copy = *this;
        copy.block[copy.blockLen++] = 0x80u;
        if (copy.blockLen > 56u) {
            while (copy.blockLen < 64u) copy.block[copy.blockLen++] = 0u;
            copy.compress(copy.block);
            copy.blockLen = 0;
        }
        while (copy.blockLen < 56u) copy.block[copy.blockLen++] = 0u;
        for (int i = 7; i >= 0; --i) {
            copy.block[copy.blockLen++] = static_cast<uint8_t>((copy.totalBits >> (i * 8)) & 0xFFu);
        }
        copy.compress(copy.block);
        char out[65];
        for (int i = 0; i < 8; ++i) {
            std::snprintf(out + i * 8, 9, "%08x", static_cast<unsigned>(copy.h[i]));
        }
        out[64] = '\0';
        return std::string(out, 64);
    }
};

std::string formatHexU64(uint64_t v) {
    char buf[19];
    std::snprintf(buf, sizeof(buf), "0x%016llx", static_cast<unsigned long long>(v));
    return std::string(buf, 18);
}

CanonicalError hashSavedState(const AeGameV3* api, const void* statePtr, size_t stateBytes,
                              uint64_t& outHash, uint64_t* outRawSaveHash = nullptr) {
    if (!api || !api->save_state || !statePtr) {
        return CanonicalError::fail("SAVE_FAILED", "Plugin save_state callback is null");
    }
    uint32_t cap = std::max<uint32_t>(static_cast<uint32_t>(stateBytes) * 2u, 4096u);
    uint32_t probeLen = 0u;
    if (api->save_state(statePtr, nullptr, 0u, &probeLen) == AE_V3_OK && probeLen > cap) {
        cap = probeLen;
    }
    std::vector<uint8_t> buf(cap);
    uint32_t outLen = 0u;
    int rc = api->save_state(statePtr, buf.data(), cap, &outLen);
    if (rc == AE_V3_ERR_BUFFER_TOO_SMALL && outLen > cap) {
        cap = outLen;
        buf.resize(cap);
        outLen = 0u;
        rc = api->save_state(statePtr, buf.data(), cap, &outLen);
    }
    if (rc != AE_V3_OK || outLen > cap) {
        return CanonicalError::fail("SAVE_FAILED", "Plugin save_state failed rc=" + std::to_string(rc));
    }
    const uint64_t rawHash = (outLen == 0u) ? 0ULL : xxh3_64(buf.data(), outLen, 0ULL);
    if (outRawSaveHash) {
        *outRawSaveHash = rawHash;
    }
    if (api->extract_entities) {
        const uint32_t entCap = std::max<uint32_t>(1u, api->max_entities);
        std::vector<AeEntityObsRecord> recs(entCap);
        AeEntityObsHeader hdr{};
        if (api->extract_entities(statePtr, &hdr, recs.data(), entCap) == AE_V3_OK &&
            hdr.state_hash_64 != 0ULL) {
            outHash = hdr.state_hash_64;
            return CanonicalError::success();
        }
    }
    outHash = rawHash;
    return CanonicalError::success();
}

struct QueuedPausedItem {
    AeInputEventV3       ev{};
    std::vector<uint8_t> payload;
};

} // namespace

// =============================================================================
// 1. Unified Rational Clock Validator
// =============================================================================
CanonicalError validateRationalClock(const AeRationalClock& clock, RationalClockInfo* outInfo) {
    if (clock.tick_num == 0u || clock.tick_den == 0u) {
        return CanonicalError::fail(
            "CLOCK_INVALID",
            "Invalid rational tick clock: tick_num=" + std::to_string(clock.tick_num) +
                " tick_den=" + std::to_string(clock.tick_den));
    }
    if (clock.audio_sample_hz == 0u || clock.audio_block_frames == 0u) {
        return CanonicalError::fail(
            "CLOCK_INVALID",
            "Invalid audio clock: audio_sample_hz=" + std::to_string(clock.audio_sample_hz) +
                " audio_block_frames=" + std::to_string(clock.audio_block_frames));
    }
    if ((clock.tick_den % clock.tick_num) != 0u) {
        return CanonicalError::fail(
            "CLOCK_INVALID",
            "Non-integer tick frequency (" + std::to_string(clock.tick_den) + "/" +
                std::to_string(clock.tick_num) + " Hz) is not supported");
    }
    const uint32_t tickHz = clock.tick_den / clock.tick_num;
    if (tickHz == 0u) {
        return CanonicalError::fail(
            "CLOCK_INVALID",
            "Computed tick_hz is zero for " + std::to_string(clock.tick_den) + "/" +
                std::to_string(clock.tick_num));
    }
    uint64_t spt = 0ULL;
    if (!ae_clock_samples_per_tick(&clock, &spt) || spt == 0ULL) {
        return CanonicalError::fail(
            "CLOCK_INVALID",
            "Non-integer audio samples per tick: audio_sample_hz=" +
                std::to_string(clock.audio_sample_hz) + " * tick_num=" +
                std::to_string(clock.tick_num) + " / tick_den=" +
                std::to_string(clock.tick_den));
    }
    if (outInfo) {
        outInfo->tick_hz          = tickHz;
        outInfo->sample_hz        = clock.audio_sample_hz;
        outInfo->samples_per_tick = spt;
        outInfo->tick_ns = (static_cast<int64_t>(clock.tick_num) * 1000000000LL) /
                           static_cast<int64_t>(clock.tick_den);
    }
    return CanonicalError::success();
}

CanonicalError validateHostSpeedV3(uint32_t speed_num, uint32_t speed_den, AeHostSpeedV3* outSpeed) {
    if (speed_den == 0u) {
        return CanonicalError::fail("CLOCK_INVALID", "Invalid host speed denominator 0");
    }
    if (outSpeed) {
        *outSpeed = ae_host_speed_v3_make(speed_num, speed_den);
    }
    return CanonicalError::success();
}

CanonicalError validateHostSpeedV3(const AeHostSpeedV3& spd, AeHostSpeedV3* outSpeed) {
    if (spd.speed_den == 0u) {
        return CanonicalError::fail("CLOCK_INVALID", "Invalid host speed denominator 0");
    }
    if (!ae_host_speed_v3_is_valid(&spd) || spd.paused_flag > 1u) {
        return CanonicalError::fail("CLOCK_INVALID", "Inconsistent AeHostSpeedV3 paused_flag or reserved padding");
    }
    if (outSpeed) {
        *outSpeed = ae_host_speed_v3_make(spd.speed_num, spd.speed_den);
    }
    return CanonicalError::success();
}

CanonicalError decodeTapeSpeedEventV3(const AeInputEventV3& ev, AeHostSpeedV3& outSpeed) {
    if (ev.v[0] < 0 || ev.v[0] > static_cast<int64_t>(UINT32_MAX) ||
        ev.v[1] <= 0 || ev.v[1] > static_cast<int64_t>(UINT32_MAX)) {
        return CanonicalError::fail(
            "CLOCK_INVALID",
            "Invalid host speed control operands v[0]=" + std::to_string(ev.v[0]) +
                " v[1]=" + std::to_string(ev.v[1]));
    }
    outSpeed = ae_host_speed_v3_make(static_cast<uint32_t>(ev.v[0]), static_cast<uint32_t>(ev.v[1]));
    return CanonicalError::success();
}

// =============================================================================
// 2. Unified V3 Tape Header Validator
// =============================================================================
CanonicalError validateTapeHeaderV3(const AeGameSpecV3& spec,
                                    const AeInputTapeHeaderV3& header,
                                    uint64_t actualConfigHash,
                                    uint64_t actualDataPackHash,
                                    const TapeHeaderValidationOptions& opts,
                                    RationalClockInfo* outClock) {
    const std::string label(opts.tape_label.empty() ? "tape" : opts.tape_label);

    // 1. Plugin ABI version & layout hash
    if (spec.abi_version != AE_ABI_VERSION_3 ||
        spec.layout_hash != ae_abi_v3_compute_layout_hash()) {
        return CanonicalError::fail(
            "ABI_VERSION_MISMATCH",
            "Plugin ABI version/layout mismatch (abi_version=" + std::to_string(spec.abi_version) + ")");
    }

    // 2. Plugin rational clock
    RationalClockInfo clk{};
    if (const auto clkErr = validateRationalClock(spec.clock, &clk); !clkErr.ok) {
        return clkErr;
    }

    // 3. Tape container header ABI & rational speed denominator (V3 tapes)
    if (!opts.is_legacy_v1) {
        if (std::memcmp(header.magic, AE_INPUT_TAPE_V3_MAGIC, 8) != 0) {
            return CanonicalError::fail("TAPE_NOT", "Invalid AEI3 magic in " + label);
        }
        if (header.version != AE_INPUT_TAPE_V3_VERSION) {
            return CanonicalError::fail(
                "ABI_VERSION_MISMATCH",
                label + " version (" + std::to_string(header.version) +
                    ") does not match AE_INPUT_TAPE_V3_VERSION (" +
                    std::to_string(AE_INPUT_TAPE_V3_VERSION) + ")");
        }
        if (header.layout_hash != ae_abi_v3_compute_layout_hash()) {
            return CanonicalError::fail(
                "ABI_VERSION_MISMATCH",
                label + " layout_hash (" + formatHexU64(header.layout_hash) +
                    ") does not match ABI v3 layout_hash (" +
                    formatHexU64(ae_abi_v3_compute_layout_hash()) + ")");
        }
        if (header.speed_den == 0u) {
            return CanonicalError::fail(
                "CLOCK_INVALID",
                label + " has invalid host speed denominator 0");
        }
    }

    // 4. Identity & tick_hz checks
    if (opts.enforce_identity_and_hz) {
        if (std::memchr(spec.game_id, '\0', sizeof(spec.game_id)) == nullptr) {
            return CanonicalError::fail("GAME_ID_MISMATCH", "Plugin game_id is not NUL-terminated within 23 bytes");
        }
        if (!opts.is_legacy_v1 && std::memchr(header.game_id, '\0', sizeof(header.game_id)) == nullptr) {
            return CanonicalError::fail("GAME_ID_MISMATCH", label + " game_id is not NUL-terminated within 23 bytes");
        }
        const size_t tgidLen = strnlen(header.game_id, sizeof(header.game_id));
        const size_t pgidLen = strnlen(spec.game_id, sizeof(spec.game_id));
        const std::string tapeGid(header.game_id, tgidLen);
        const std::string pluginGid(spec.game_id, pgidLen);
        if (!tapeGid.empty() && tapeGid != pluginGid) {
            return CanonicalError::fail(
                "GAME_ID_MISMATCH",
                label + " game_id ('" + tapeGid + "') does not match plugin game_id ('" + pluginGid + "')");
        }
        if ((!opts.is_legacy_v1 && header.tick_hz == 0u) ||
            (header.tick_hz != 0u && header.tick_hz != clk.tick_hz)) {
            return CanonicalError::fail(
                "TICK_HZ_MISMATCH",
                label + " tick_hz (" + std::to_string(header.tick_hz) +
                    ") does not match plugin tick_hz (" + std::to_string(clk.tick_hz) + ")");
        }
    }

    // 5. Config & data_pack XXH3-64 pins (V3 tapes)
    if (!opts.is_legacy_v1 && opts.enforce_config_datapack) {
        if (header.config_xxh3_64 != actualConfigHash) {
            return CanonicalError::fail(
                "CONFIG_HASH_MISMATCH",
                label + " config_xxh3_64 (" + formatHexU64(header.config_xxh3_64) +
                    ") does not match provided config (" + formatHexU64(actualConfigHash) + ")");
        }
        if (header.data_pack_xxh3_64 != actualDataPackHash) {
            return CanonicalError::fail(
                "DATAPACK_HASH_MISMATCH",
                label + " data_pack_xxh3_64 (" + formatHexU64(header.data_pack_xxh3_64) +
                    ") does not match provided data_pack (" + formatHexU64(actualDataPackHash) + ")");
        }
    }

    if (outClock) *outClock = clk;
    return CanonicalError::success();
}

// =============================================================================
// 2B. Unified Canonical Replay Planner (base_tick / Auto / Absolute / Relative)
// =============================================================================
CanonicalError planReplay(const ReplayPlanRequest& req, ReplayPlan& outPlan) {
    outPlan = ReplayPlan{};
    const std::string label(req.tape_label.empty() ? "tape" : req.tape_label);

    if (req.event_count > 0u && req.events == nullptr) {
        return CanonicalError::fail("TAPE_DAMAGED", label + " has non-zero event_count with null events pointer");
    }

    AeHostSpeedV3 initSpeed{};
    if (req.is_legacy_v1 && req.header.speed_den == 0u) {
        initSpeed = ae_host_speed_v3_make(1u, 1u);
    } else {
        const auto serr = validateHostSpeedV3(req.header.speed_num, req.header.speed_den, &initSpeed);
        if (!serr.ok) return serr;
    }

    const uint64_t tapeBase = req.is_legacy_v1 ? 0ULL : static_cast<uint64_t>(req.header._pad0);
    const uint64_t tapeN    = static_cast<uint64_t>(req.header.tick_count);
    const uint64_t baseTick = req.has_resume_save ? req.resume_base_tick : 0ULL;

    ReplayAddressMode resolved = req.address_mode;
    uint64_t deltaTicks        = 0ULL;
    uint64_t declaredEnd       = 0ULL;
    uint64_t eventOffset       = 0ULL;

    if (tapeBase > 0ULL) {
        // Explicit tail tape recorded from non-zero base_tick: MUST be paired with exact matching resume save.
        if (!req.has_resume_save) {
            return CanonicalError::fail(
                "TAPE_BASE_TICK_MISMATCH",
                label + " is a tail tape recorded from base_tick=" + std::to_string(tapeBase) +
                    " and requires a matching resume save at tick " + std::to_string(tapeBase));
        }
        if (baseTick != tapeBase) {
            return CanonicalError::fail(
                "TAPE_BASE_TICK_MISMATCH",
                label + " was recorded from base_tick=" + std::to_string(tapeBase) +
                    " but resume save is at tick=" + std::to_string(baseTick));
        }
        if (req.address_mode == ReplayAddressMode::Absolute) {
            return CanonicalError::fail(
                "TAPE_BASE_TICK_MISMATCH",
                label + " has relative tail base_tick=" + std::to_string(tapeBase) +
                    " which conflicts with Absolute address mode");
        }
        if (tapeN > std::numeric_limits<uint64_t>::max() - baseTick) {
            return CanonicalError::fail("TAPE_OVERFLOW", label + " base_tick + tick_count overflows uint64");
        }
        resolved    = ReplayAddressMode::Relative;
        deltaTicks  = tapeN;
        declaredEnd = baseTick + tapeN;
        eventOffset = baseTick;
    } else if (!req.has_resume_save || baseTick == 0ULL) {
        resolved    = (req.address_mode == ReplayAddressMode::Relative)
                          ? ReplayAddressMode::Relative
                          : ReplayAddressMode::Absolute;
        deltaTicks  = tapeN;
        declaredEnd = tapeN;
        eventOffset = 0ULL;
    } else {
        // Untagged tape (_pad0 == 0) paired with resume save at baseTick > 0.
        if (resolved == ReplayAddressMode::Auto) {
            bool anyBeforeBase    = false;
            bool anyAtOrAfterBase = false;
            for (size_t i = 0; i < req.event_count; ++i) {
                if (req.events[i].tick < baseTick) anyBeforeBase = true;
                else anyAtOrAfterBase = true;
            }
            if (tapeN >= baseTick && !anyBeforeBase && anyAtOrAfterBase) {
                resolved = ReplayAddressMode::Absolute;
            } else if (tapeN < baseTick && !anyAtOrAfterBase) {
                resolved = ReplayAddressMode::Relative;
            } else {
                return CanonicalError::fail(
                    "TAPE_BASE_TICK_MISMATCH",
                    label + " has base_tick=0 (tick_count=" + std::to_string(tapeN) +
                        ") which does not match resume save tick=" + std::to_string(baseTick));
            }
        }

        if (resolved == ReplayAddressMode::Absolute) {
            if (tapeN < baseTick) {
                return CanonicalError::fail(
                    "WAL_TICK_MISMATCH",
                    label + " absolute tick_count (" + std::to_string(tapeN) +
                        ") < baseline save tick (" + std::to_string(baseTick) + ")");
            }
            deltaTicks  = tapeN - baseTick;
            declaredEnd = tapeN;
            eventOffset = 0ULL;
        } else {
            if (tapeN > std::numeric_limits<uint64_t>::max() - baseTick) {
                return CanonicalError::fail("TAPE_OVERFLOW", label + " base_tick + tick_count overflows uint64");
            }
            deltaTicks  = tapeN;
            declaredEnd = baseTick + tapeN;
            eventOffset = baseTick;
        }
    }

    uint64_t plannedTicks = deltaTicks;
    if (req.has_tick_limit) {
        plannedTicks = req.has_resume_save ? std::min(req.tick_limit, deltaTicks) : req.tick_limit;
    }
    if (plannedTicks > std::numeric_limits<uint64_t>::max() - baseTick) {
        return CanonicalError::fail("TAPE_OVERFLOW", label + " base_tick + planned_ticks overflows uint64");
    }
    const uint64_t limitEnd = baseTick + plannedTicks;

    // Validate event tick bounds & terminal boundary BEFORE any state allocation or stepping.
    if (req.events && req.event_count > 0u) {
        const uint64_t maxRelAllowed = std::max(deltaTicks, plannedTicks);
        const uint64_t maxAbsAllowed = std::max(declaredEnd, limitEnd);
        for (size_t i = 0; i < req.event_count; ++i) {
            const AeInputEventV3& ev = req.events[i];
            const bool isHostSpeed   = (ev.source == kTapeSourceHostControl && ev.action == kTapeHostActionSpeed);
            const bool isPausedCmd   = ((ev.flags & kTapeFlagWhilePaused) != 0u);
            if (resolved == ReplayAddressMode::Relative) {
                if (ev.tick > maxRelAllowed) {
                    return CanonicalError::fail(
                        req.has_resume_save ? "WAL_TICK_OUT_OF_RANGE" : "TAPE_DAMAGED",
                        "Relative event tick (" + std::to_string(ev.tick) +
                            ") exceeds tape tick_count (" + std::to_string(maxRelAllowed) + ")");
                }
                if (ev.tick == deltaTicks && plannedTicks <= deltaTicks && !isHostSpeed && !isPausedCmd) {
                    return CanonicalError::fail(
                        "TAPE_DAMAGED",
                        "Ordinary input event at terminal tick " + std::to_string(ev.tick) +
                            " is outside executable ticks");
                }
            } else {
                if (ev.tick > maxAbsAllowed) {
                    return CanonicalError::fail(
                        req.has_resume_save ? "WAL_TICK_OUT_OF_RANGE" : "TAPE_DAMAGED",
                        "Absolute event tick (" + std::to_string(ev.tick) +
                            ") exceeds tape end tick (" + std::to_string(maxAbsAllowed) + ")");
                }
                if (ev.tick == declaredEnd && limitEnd <= declaredEnd && !isHostSpeed && !isPausedCmd) {
                    return CanonicalError::fail(
                        "TAPE_DAMAGED",
                        "Ordinary input event at terminal tick " + std::to_string(ev.tick) +
                            " is outside executable ticks");
                }
            }
        }
    }

    outPlan.base_tick     = baseTick;
    outPlan.declared_end  = declaredEnd;
    outPlan.limit_end     = limitEnd;
    outPlan.delta_ticks   = deltaTicks;
    outPlan.planned_ticks = plannedTicks;
    outPlan.event_offset  = eventOffset;
    outPlan.resolved_mode = resolved;
    outPlan.initial_speed = initSpeed;
    return CanonicalError::success();
}

// =============================================================================
// 3. CanonicalTapeStepperV3 Implementation
// =============================================================================
struct CanonicalTapeStepperV3::Impl {
    const AeGameV3*     api  = nullptr;
    AeGameSpecV3        spec{};
    CanonicalStepperOptionsV3 opts{};
    RationalClockInfo   clock{};

    void*               state      = nullptr;
    void*               prevState  = nullptr;
    bool                ownsState  = false;
    bool                ownsPrev   = false;
    bool                created    = false;
    size_t              stateBytes = 0;

    uint64_t            seed          = 0;
    uint64_t            configHash    = 0;
    uint64_t            dataPackHash  = 0;
    uint32_t            tapeTicks     = 0;
    uint32_t            plannedTicks  = 0;
    uint32_t            nextTick      = 0;
    bool                trailingDone    = false;
    bool                trailingApplied = false;
    bool                haltedPaused    = false;
    bool                haltedFinished  = false;

    const uint8_t*      payloadBytes  = nullptr;
    size_t              payloadSize   = 0;
    std::vector<std::vector<AeInputEventV3>> byTick;

    AeHostSpeedV3       curSpeed           = ae_host_speed_v3_make(1u, 1u);
    AeStepSummaryV3     lastSummary{};
    uint64_t            finalStateHash     = 0;
    uint64_t            initialRawSaveHash = 0;
    uint64_t            finalRawSaveHash   = 0;

    std::vector<QueuedPausedItem> pausedQueue;

    CoreSha256          stateChain;
    CoreSha256          cmdChain;
    CoreSha256          audioEvChain;
    CoreSha256          pcmChain;
    uint64_t            acceptedCommands = 0;
    uint64_t            rejectedCommands = 0;

    ~Impl() {
        cleanup();
    }

    void cleanup() {
        if (api && api->destroy && ownsState && created && state) {
            api->destroy(state);
        }
        if (ownsState && state) {
            ae_v2_free_state(state);
        }
        if (ownsPrev && prevState) {
            ae_v2_free_state(prevState);
        }
        state          = nullptr;
        prevState      = nullptr;
        ownsState      = false;
        ownsPrev       = false;
        created         = false;
        trailingDone    = false;
        trailingApplied    = false;
        haltedPaused       = false;
        haltedFinished     = false;
        finalStateHash     = 0;
        initialRawSaveHash = 0;
        finalRawSaveHash   = 0;
    }

    CanonicalError applyPausedEvent(const AeInputEventV3& ev,
                                    const uint8_t* plPtr,
                                    uint32_t plLen,
                                    bool& outAppliedImmediate,
                                    AeCommandResultV3& outRes) {
        outAppliedImmediate = false;
        std::memset(&outRes, 0, sizeof(outRes));
        outRes.command_id = ev.command_id;

        AeInputEventV3 clean = ev;
        clean.flags &= ~kTapeFlagWhilePaused;

        if (api->apply_paused_command != nullptr) {
            clean.payload_offset = 0u;
            clean.payload_len    = plLen;
            const int rc = api->apply_paused_command(state, &clean, plPtr, &outRes);
            if (rc != AE_V3_OK && outRes.status != AE_CMD_REJECTED) {
                outRes.status = AE_CMD_REJECTED;
                if (outRes.reject_code == 0u) outRes.reject_code = static_cast<uint32_t>(-rc);
            }
            cmdChain.update(&outRes, sizeof(outRes));
            if (outRes.status == AE_CMD_ACCEPTED) {
                ++acceptedCommands;
            } else {
                ++rejectedCommands;
            }
            // Refresh canonical state hash on every committed apply_paused_command call
            // (matches StepperV3 and replayTapeFileStreamingV3 even when status == AE_CMD_REJECTED).
            uint64_t h = 0ULL;
            uint64_t rawH = 0ULL;
            const auto herr = hashSavedState(api, state, stateBytes, h, &rawH);
            if (!herr.ok) return herr;
            finalStateHash            = h;
            finalRawSaveHash          = rawH;
            lastSummary.state_hash_64 = h;
            outAppliedImmediate = true;
            return CanonicalError::success();
        }

        // Fallback when apply_paused_command == NULL: deterministically queue FIFO for next running tick
        QueuedPausedItem q{};
        q.ev = clean;
        if (plPtr && plLen > 0u) {
            q.payload.assign(plPtr, plPtr + plLen);
        }
        q.ev.payload_offset = 0u;
        q.ev.payload_len    = static_cast<uint32_t>(q.payload.size());
        pausedQueue.push_back(std::move(q));
        outRes.status = AE_CMD_ACCEPTED;
        std::snprintf(outRes.diag_field, sizeof(outRes.diag_field), "paused_queue");
        std::snprintf(outRes.diag_msg, sizeof(outRes.diag_msg), "queued_for_resume_tick");
        outAppliedImmediate = false;
        return CanonicalError::success();
    }

    CanonicalError resolvePayloadSlice(const AeInputEventV3& ev, const uint8_t*& outPtr) const {
        outPtr = nullptr;
        if (ev.payload_len == 0u) return CanonicalError::success();
        const uint64_t end = static_cast<uint64_t>(ev.payload_offset) + static_cast<uint64_t>(ev.payload_len);
        if (!payloadBytes || end > static_cast<uint64_t>(payloadSize)) {
            return CanonicalError::fail("TAPE_DAMAGED", "Event payload slice out of bounds");
        }
        outPtr = payloadBytes + ev.payload_offset;
        return CanonicalError::success();
    }
};

CanonicalTapeStepperV3::CanonicalTapeStepperV3() : impl_(std::make_unique<Impl>()) {}
CanonicalTapeStepperV3::~CanonicalTapeStepperV3() = default;

CanonicalError CanonicalTapeStepperV3::init(const AeGameV3* api,
                                            const AeGameSpecV3& spec,
                                            const CanonicalTapeViewV3& tape,
                                            const uint8_t* configBytes,
                                            size_t configLen,
                                            const uint8_t* dataPackBytes,
                                            size_t dataPackLen,
                                            const CanonicalStepperOptionsV3& opts) {
    impl_->cleanup();
    if (!api) {
        return CanonicalError::fail("REQUEST_BAD", "CanonicalTapeStepperV3: plugin api is null");
    }

    const uint64_t cfgHash = (configBytes && configLen > 0u) ? xxh3_64(configBytes, configLen, 0ULL) : 0ULL;
    const uint64_t dpHash  = (dataPackBytes && dataPackLen > 0u) ? xxh3_64(dataPackBytes, dataPackLen, 0ULL) : 0ULL;

    TapeHeaderValidationOptions hopts = opts.header_opts;
    hopts.is_legacy_v1 = tape.is_legacy_v1 || opts.header_opts.is_legacy_v1;

    if (tape.event_count > 0u && tape.events == nullptr) {
        return CanonicalError::fail("TAPE_DAMAGED", "CanonicalTapeViewV3 has non-zero event_count with null events pointer");
    }
    if (tape.payload_size > 0u && tape.payload_bytes == nullptr) {
        return CanonicalError::fail("TAPE_DAMAGED", "CanonicalTapeViewV3 has non-zero payload_size with null payload_bytes pointer");
    }

    RationalClockInfo clk{};
    if (opts.validate_header) {
        const auto verr = validateTapeHeaderV3(spec, tape.header, cfgHash, dpHash, hopts, &clk);
        if (!verr.ok) return verr;
        if (!hopts.is_legacy_v1) {
            if (tape.event_count != static_cast<size_t>(tape.header.event_count)) {
                return CanonicalError::fail(
                    "TAPE_DAMAGED",
                    "CanonicalTapeViewV3 event_count (" + std::to_string(tape.event_count) +
                        ") does not match header event_count (" + std::to_string(tape.header.event_count) + ")");
            }
            if (tape.payload_size != static_cast<size_t>(tape.header.payload_bytes)) {
                return CanonicalError::fail(
                    "TAPE_DAMAGED",
                    "CanonicalTapeViewV3 payload_size (" + std::to_string(tape.payload_size) +
                        ") does not match header payload_bytes (" + std::to_string(tape.header.payload_bytes) + ")");
            }
        }
    } else {
        const auto cerr = validateRationalClock(spec.clock, &clk);
        if (!cerr.ok) return cerr;
    }

    ReplayPlanRequest planReq{};
    planReq.header           = tape.header;
    planReq.events           = tape.events;
    planReq.event_count      = tape.event_count;
    planReq.has_resume_save  = false;
    planReq.resume_base_tick = 0ULL;
    planReq.address_mode     = ReplayAddressMode::Auto;
    planReq.has_tick_limit   = opts.has_tick_limit;
    planReq.tick_limit       = opts.tick_limit;
    planReq.is_legacy_v1     = hopts.is_legacy_v1;
    planReq.tape_label       = hopts.tape_label;

    ReplayPlan plan{};
    if (const auto perr = planReplay(planReq, plan); !perr.ok) {
        return perr;
    }

    // Pre-validate every event payload slice BEFORE allocating state or invoking create_v3
    // (matches TapeV3::parse and replayTapeFileStreamingV3 even when speed == 0/1 or tick_limit == 0).
    for (size_t i = 0; i < tape.event_count; ++i) {
        const AeInputEventV3& ev = tape.events[i];
        if (ev.payload_len > 0u) {
            if (!tape.payload_bytes ||
                static_cast<size_t>(ev.payload_offset) > tape.payload_size ||
                static_cast<size_t>(ev.payload_len) > tape.payload_size - static_cast<size_t>(ev.payload_offset)) {
                return CanonicalError::fail(
                    "TAPE_DAMAGED",
                    "Event #" + std::to_string(i) + " payload slice [" +
                        std::to_string(ev.payload_offset) + ", +" + std::to_string(ev.payload_len) +
                        ") exceeds tape payload_size (" + std::to_string(tape.payload_size) + ")");
            }
        }
    }

    impl_->api          = api;
    impl_->spec         = spec;
    impl_->opts         = opts;
    impl_->clock        = clk;
    impl_->stateBytes   = api->state_bytes;
    impl_->seed         = opts.has_seed_override ? opts.seed_override : tape.header.seed;
    impl_->configHash   = cfgHash;
    impl_->dataPackHash = dpHash;
    impl_->tapeTicks    = static_cast<uint32_t>(plan.delta_ticks);
    impl_->plannedTicks = static_cast<uint32_t>(plan.planned_ticks);
    impl_->nextTick        = 0u;
    impl_->trailingDone    = false;
    impl_->trailingApplied = false;
    impl_->haltedPaused    = false;
    impl_->haltedFinished  = false;
    impl_->payloadBytes   = tape.payload_bytes;
    impl_->payloadSize  = tape.payload_size;
    impl_->curSpeed     = plan.initial_speed;
    impl_->pausedQueue.clear();
    impl_->stateChain.reset();
    impl_->cmdChain.reset();
    impl_->audioEvChain.reset();
    impl_->pcmChain.reset();
    impl_->acceptedCommands = 0u;
    impl_->rejectedCommands = 0u;

    const uint32_t maxBucket = std::max(impl_->tapeTicks, impl_->plannedTicks);

    // Allocate or bind aligned non-overlapping state buffers (A103)
    if (opts.external_state) {
        if ((reinterpret_cast<uintptr_t>(opts.external_state) % api->state_align) != 0u) {
            return CanonicalError::fail("STATE_ALIGN", "External state buffer does not satisfy plugin state_align");
        }
        impl_->state     = opts.external_state;
        impl_->ownsState = false;
    } else {
        impl_->state = ae_v2_alloc_state(api->state_bytes, api->state_align);
        if (!impl_->state) {
            return CanonicalError::fail("OUT_OF_MEMORY", "Failed allocating aligned plugin state buffer");
        }
        impl_->ownsState = true;
    }

    if (opts.external_prev_state) {
        if ((reinterpret_cast<uintptr_t>(opts.external_prev_state) % api->state_align) != 0u) {
            impl_->cleanup();
            return CanonicalError::fail("STATE_ALIGN", "External prev_state buffer does not satisfy plugin state_align");
        }
        const uintptr_t a0 = reinterpret_cast<uintptr_t>(impl_->state);
        const uintptr_t a1 = a0 + impl_->stateBytes;
        const uintptr_t b0 = reinterpret_cast<uintptr_t>(opts.external_prev_state);
        const uintptr_t b1 = b0 + impl_->stateBytes;
        if (!(a1 <= b0 || b1 <= a0)) {
            impl_->cleanup();
            return CanonicalError::fail("REQUEST_BAD", "External prev_state buffer overlaps active state buffer");
        }
        impl_->prevState = opts.external_prev_state;
        impl_->ownsPrev  = false;
    } else {
        impl_->prevState = ae_v2_alloc_state(api->state_bytes, api->state_align);
        if (!impl_->prevState) {
            impl_->cleanup();
            return CanonicalError::fail("OUT_OF_MEMORY", "Failed allocating aligned plugin prev_state buffer");
        }
        impl_->ownsPrev = true;
    }

    const int crc = api->create_v3(
        impl_->seed,
        (configBytes && configLen > 0u) ? configBytes : nullptr,
        static_cast<uint32_t>(configLen),
        (dataPackBytes && dataPackLen > 0u) ? dataPackBytes : nullptr,
        static_cast<uint32_t>(dataPackLen),
        impl_->state);
    if (crc != AE_V3_OK) {
        const char* lastErr = api->get_last_error ? api->get_last_error(impl_->state) : nullptr;
        std::string msg = "Plugin create_v3 failed rc=" + std::to_string(crc);
        if (lastErr && lastErr[0] != '\0') msg += std::string(": ") + lastErr;
        impl_->cleanup();
        return CanonicalError::fail("RULES_FAILED", std::move(msg));
    }
    impl_->created = true;
    std::memcpy(impl_->prevState, impl_->state, impl_->stateBytes);

    // Compute canonical initial state hash (matches StepperV3 / SessionV3 initial finalStateHash)
    // alongside the unconditional raw save_state XXH3 hash for serialized-bytes diffing.
    uint64_t initHash = 0ULL;
    uint64_t initRawHash = 0ULL;
    if (const auto herr = hashSavedState(api, impl_->state, impl_->stateBytes, initHash, &initRawHash); !herr.ok) {
        impl_->cleanup();
        return herr;
    }
    impl_->lastSummary                      = AeStepSummaryV3{};
    impl_->lastSummary.tick                 = 0u;
    impl_->lastSummary.state_hash_64        = initHash;
    impl_->lastSummary.config_xxh3_64       = cfgHash;
    impl_->lastSummary.data_pack_xxh3_64    = dpHash;
    impl_->lastSummary.state_schema_version = api->state_schema_version;
    impl_->lastSummary.speed_num            = impl_->curSpeed.speed_num;
    impl_->lastSummary.speed_den            = impl_->curSpeed.speed_den;
    if (impl_->curSpeed.speed_num == 0u) {
        impl_->lastSummary.exec_state = AE_EXEC_PAUSED;
    }
    impl_->finalStateHash                   = initHash;
    impl_->initialRawSaveHash               = initRawHash;
    impl_->finalRawSaveHash                 = initRawHash;

    // Bucket validated events across [0 .. maxBucket] inclusive
    impl_->byTick.assign(static_cast<size_t>(maxBucket) + 1u, {});
    if (tape.events && tape.event_count > 0u) {
        for (size_t i = 0; i < tape.event_count; ++i) {
            const AeInputEventV3& ev = tape.events[i];
            impl_->byTick[static_cast<size_t>(ev.tick)].push_back(ev);
        }
    }

    return CanonicalError::success();
}

CanonicalError CanonicalTapeStepperV3::stepNextTick(CanonicalStepOutputV3& outStep) {
    outStep = CanonicalStepOutputV3{};
    if (!impl_->created || !impl_->api) {
        return CanonicalError::fail("STEPPER_STATE", "CanonicalTapeStepperV3 not initialized");
    }
    if (impl_->haltedFinished) {
        outStep.tick_index = impl_->nextTick;
        outStep.advanced   = false;
        outStep.paused     = false;
        outStep.finished   = true;
        outStep.step_speed = impl_->curSpeed;
        outStep.summary    = impl_->lastSummary;
        return CanonicalError::success();
    }
    if (impl_->haltedPaused) {
        outStep.tick_index = impl_->nextTick;
        outStep.advanced   = false;
        outStep.paused     = true;
        outStep.step_speed = impl_->curSpeed;
        outStep.summary    = impl_->lastSummary;
        return CanonicalError::success();
    }
    if (impl_->nextTick >= impl_->plannedTicks) {
        return CanonicalError::fail("STEPPER_STATE", "stepNextTick called past plannedTicks");
    }

    const uint32_t t = impl_->nextTick;
    outStep.tick_index = t;

    std::vector<AeInputEventV3> tickEvs;
    std::vector<uint8_t>        tickPl;

    for (const auto& ev : impl_->byTick[static_cast<size_t>(t)]) {
        if (ev.source == kTapeSourceHostControl && ev.action == kTapeHostActionSpeed) {
            AeHostSpeedV3 decoded{};
            if (const auto serr = decodeTapeSpeedEventV3(ev, decoded); !serr.ok) {
                return serr;
            }
            impl_->curSpeed = decoded;
            continue;
        }
        const uint8_t* plPtr = nullptr;
        if (const auto perr = impl_->resolvePayloadSlice(ev, plPtr); !perr.ok) {
            return perr;
        }
        if ((ev.flags & kTapeFlagWhilePaused) != 0u) {
            bool appliedImmediate = false;
            AeCommandResultV3 res{};
            if (const auto aerr = impl_->applyPausedEvent(ev, plPtr, ev.payload_len, appliedImmediate, res);
                !aerr.ok) {
                return aerr;
            }
            if (appliedImmediate) {
                outStep.paused_cmd_results.push_back(res);
            }
            continue;
        }
        AeInputEventV3 local = ev;
        local.tick = t;
        if (plPtr && ev.payload_len > 0u) {
            local.payload_offset = static_cast<uint32_t>(tickPl.size());
            local.payload_len    = ev.payload_len;
            tickPl.insert(tickPl.end(), plPtr, plPtr + ev.payload_len);
        } else {
            local.payload_offset = 0u;
            local.payload_len    = 0u;
        }
        tickEvs.push_back(local);
    }

    // Explicit 0/1 PAUSED semantics: if speed remains 0/1 after processing host-control events
    // at this tick (no resume event), stop cleanly without fabricating 1/1 or blocking infinitely.
    if (impl_->curSpeed.speed_num == 0u) {
        impl_->haltedPaused              = true;
        impl_->trailingDone              = true; // byTick[t] was already processed above
        impl_->lastSummary.exec_state    = AE_EXEC_PAUSED;
        impl_->lastSummary.speed_num     = impl_->curSpeed.speed_num;
        impl_->lastSummary.speed_den     = impl_->curSpeed.speed_den;
        impl_->lastSummary.state_hash_64 = impl_->finalStateHash;
        outStep.advanced                 = false;
        outStep.paused                   = true;
        outStep.step_speed               = impl_->curSpeed;
        outStep.summary                  = impl_->lastSummary;
        return CanonicalError::success();
    }

    const AeHostSpeedV3 stepSpeed = impl_->curSpeed;
    outStep.advanced    = true;
    outStep.paused      = false;
    outStep.step_speed  = stepSpeed;
    outStep.live_events = tickEvs;

    // Build final step batch: prepend FIFO queued paused commands (when apply_paused_command == NULL)
    std::vector<AeInputEventV3> batchEvs;
    std::vector<uint8_t>        batchPl;
    if (!impl_->pausedQueue.empty()) {
        batchEvs.reserve(impl_->pausedQueue.size() + tickEvs.size());
        for (const auto& qp : impl_->pausedQueue) {
            AeInputEventV3 e = qp.ev;
            e.tick = t;
            if (!qp.payload.empty()) {
                e.payload_offset = static_cast<uint32_t>(batchPl.size());
                e.payload_len    = static_cast<uint32_t>(qp.payload.size());
                batchPl.insert(batchPl.end(), qp.payload.begin(), qp.payload.end());
            } else {
                e.payload_offset = 0u;
                e.payload_len    = 0u;
            }
            batchEvs.push_back(e);
        }
        for (const auto& le : tickEvs) {
            AeInputEventV3 e = le;
            if (le.payload_len > 0u) {
                e.payload_offset = static_cast<uint32_t>(batchPl.size());
                batchPl.insert(batchPl.end(),
                               tickPl.begin() + le.payload_offset,
                               tickPl.begin() + le.payload_offset + le.payload_len);
            }
            batchEvs.push_back(e);
        }
        impl_->pausedQueue.clear();
    } else {
        batchEvs = tickEvs;
        batchPl  = std::move(tickPl);
    }

    if (batchEvs.size() > impl_->api->max_events_per_tick) {
        return CanonicalError::fail("INPUT_TRUNCATION", "Events per tick exceeded plugin max_events_per_tick");
    }

    // Mirror pre-step committed state into prevState (exact StepperV3 build_frame parity)
    std::memcpy(impl_->prevState, impl_->state, impl_->stateBytes);

    const uint32_t evCnt = static_cast<uint32_t>(batchEvs.size());
    std::vector<AeCommandResultV3> cmdRes(std::max<size_t>(1u, batchEvs.size()), AeCommandResultV3{});
    uint32_t resCnt = evCnt;
    AeStepSummaryV3 sum{};
    const int src = impl_->api->step_v3(
        impl_->state,
        evCnt > 0u ? batchEvs.data() : nullptr,
        evCnt,
        batchPl.empty() ? nullptr : batchPl.data(),
        static_cast<uint32_t>(batchPl.size()),
        &stepSpeed,
        &sum,
        evCnt > 0u ? cmdRes.data() : nullptr,
        &resCnt);
    if (src != AE_V3_OK) {
        const char* lastErr = impl_->api->get_last_error ? impl_->api->get_last_error(impl_->state) : nullptr;
        std::string msg = "Plugin step_v3 failed at tick " + std::to_string(t) + " rc=" + std::to_string(src);
        if (lastErr && lastErr[0] != '\0') msg += std::string(": ") + lastErr;
        return CanonicalError::fail("RULES_FAILED", std::move(msg));
    }
    if (resCnt > evCnt) {
        return CanonicalError::fail("INPUT_TRUNCATION", "step_v3 returned out-of-range command_result_count");
    }
    cmdRes.resize(resCnt);

    outStep.summary          = sum;
    outStep.step_cmd_results = std::move(cmdRes);

    impl_->stateChain.update(&sum, sizeof(sum));
    impl_->lastSummary    = sum;
    impl_->finalStateHash = sum.state_hash_64;

    for (const auto& cr : outStep.step_cmd_results) {
        impl_->cmdChain.update(&cr, sizeof(cr));
        if (cr.status == AE_CMD_ACCEPTED) ++impl_->acceptedCommands;
        else ++impl_->rejectedCommands;
    }

    if (impl_->opts.extract_step_events && impl_->api->extract_step_events) {
        const uint32_t hudCap     = std::max<uint32_t>(32u, impl_->spec.max_hud_slots);
        constexpr uint32_t kContactCap = 64u;
        constexpr uint32_t kAudioCap   = 64u;
        std::vector<AeHudSlotV2>      hud(hudCap);
        std::vector<AeContactEventV2> contacts(kContactCap);
        std::vector<AeAudioEventV3>   audio(kAudioCap);
        uint32_t hc = hudCap, cc = kContactCap, ac = kAudioCap;
        const int erc = impl_->api->extract_step_events(
            impl_->state, hud.data(), &hc, contacts.data(), &cc, audio.data(), &ac);
        if (erc != AE_V3_OK || hc > hudCap || cc > kContactCap || ac > kAudioCap) {
            return CanonicalError::fail("RULES_FAILED",
                                        "Plugin extract_step_events failed or out-of-range at tick " + std::to_string(t));
        }
        outStep.hud_slots.assign(hud.begin(), hud.begin() + static_cast<std::ptrdiff_t>(hc));
        outStep.contacts.assign(contacts.begin(), contacts.begin() + static_cast<std::ptrdiff_t>(cc));
        outStep.audio_events.assign(audio.begin(), audio.begin() + static_cast<std::ptrdiff_t>(ac));
        if (ac > 0u) {
            impl_->audioEvChain.update(outStep.audio_events.data(),
                                       outStep.audio_events.size() * sizeof(AeAudioEventV3));
        }
    }

    if (impl_->opts.synth_audio) {
        const uint32_t spt = static_cast<uint32_t>(impl_->clock.samples_per_tick);
        outStep.audio_pcm.assign(static_cast<size_t>(spt) * 2u, 0.0f);
        if (impl_->api->synth_audio_block) {
            uint64_t startSample = 0ULL;
            if (!ae_clock_event_sample_checked(&impl_->spec.clock, static_cast<uint64_t>(t), 0u, &startSample)) {
                return CanonicalError::fail("CLOCK_INVALID",
                                            "Audio sample timestamp overflow/invalid clock at tick " + std::to_string(t));
            }
            const int arc = impl_->api->synth_audio_block(
                impl_->state, startSample, spt, impl_->clock.sample_hz, outStep.audio_pcm.data());
            if (arc != AE_V3_OK) {
                return CanonicalError::fail("RULES_FAILED",
                                            "Plugin synth_audio_block failed at tick " + std::to_string(t));
            }
        }
        if (!outStep.audio_pcm.empty()) {
            impl_->pcmChain.update(outStep.audio_pcm.data(), outStep.audio_pcm.size() * sizeof(float));
        }
    }

    ++impl_->nextTick;

    // Enforce unified AE_EXEC_FINISHED terminal boundary identically to save+WAL replay:
    // stop advancing at the finishing tick and fail closed if any executable input remains at a later tick.
    if (sum.exec_state == AE_EXEC_FINISHED) {
        impl_->haltedFinished = true;
        impl_->trailingDone   = true;
        outStep.finished      = true;
        const size_t maxBucket = impl_->byTick.size();
        for (size_t k = static_cast<size_t>(t) + 1u; k < maxBucket; ++k) {
            for (const auto& rem : impl_->byTick[k]) {
                const bool isHostSpeed =
                    (rem.source == kTapeSourceHostControl && rem.action == kTapeHostActionSpeed);
                if (!isHostSpeed) {
                    return CanonicalError::fail(
                        "INPUT_AFTER_FINISH",
                        "Executable input at tick " + std::to_string(k) +
                            " remains after simulation reached AE_EXEC_FINISHED at tick " +
                            std::to_string(sum.tick));
                }
            }
        }
    }
    return CanonicalError::success();
}

CanonicalError CanonicalTapeStepperV3::applyTrailingBoundary(CanonicalTrailingOutputV3* outTrailing) {
    if (!impl_->created || !impl_->api) {
        return CanonicalError::fail("STEPPER_STATE", "CanonicalTapeStepperV3 not initialized");
    }
    CanonicalTrailingOutputV3 localOut{};
    if (!impl_->trailingDone && impl_->nextTick == impl_->tapeTicks) {
        impl_->trailingDone    = true;
        impl_->trailingApplied = true;
        const auto& bucket = impl_->byTick[static_cast<size_t>(impl_->tapeTicks)];
        for (const auto& ev : bucket) {
            if (ev.source == kTapeSourceHostControl && ev.action == kTapeHostActionSpeed) {
                AeHostSpeedV3 decoded{};
                if (const auto serr = decodeTapeSpeedEventV3(ev, decoded); !serr.ok) {
                    return serr;
                }
                impl_->curSpeed = decoded;
                continue;
            }
            if ((ev.flags & kTapeFlagWhilePaused) != 0u) {
                const uint8_t* plPtr = nullptr;
                if (const auto perr = impl_->resolvePayloadSlice(ev, plPtr); !perr.ok) {
                    return perr;
                }
                bool appliedImmediate = false;
                AeCommandResultV3 res{};
                if (const auto aerr = impl_->applyPausedEvent(ev, plPtr, ev.payload_len, appliedImmediate, res);
                    !aerr.ok) {
                    return aerr;
                }
                if (appliedImmediate) {
                    localOut.paused_cmd_results.push_back(res);
                }
                continue;
            }
            return CanonicalError::fail(
                "TAPE_DAMAGED",
                "Ordinary input event at terminal tick " + std::to_string(impl_->tapeTicks) +
                    " is outside executable ticks");
        }
        if (impl_->curSpeed.speed_num == 0u) {
            impl_->lastSummary.exec_state    = AE_EXEC_PAUSED;
            impl_->lastSummary.speed_num     = impl_->curSpeed.speed_num;
            impl_->lastSummary.speed_den     = impl_->curSpeed.speed_den;
            impl_->lastSummary.state_hash_64 = impl_->finalStateHash;
        }
    }
    localOut.final_speed      = impl_->curSpeed;
    localOut.final_state_hash = impl_->finalStateHash;
    if (outTrailing) *outTrailing = std::move(localOut);
    return CanonicalError::success();
}

CanonicalTapeResultV3 CanonicalTapeStepperV3::finishResult() const {
    CanonicalTapeResultV3 r{};
    r.ticks_executed         = impl_->nextTick;
    r.final_state_hash       = impl_->finalStateHash;
    r.last_summary           = impl_->lastSummary;
    r.final_speed            = impl_->curSpeed;
    r.paused                    = (impl_->curSpeed.paused_flag != 0u);
    r.finished                  = impl_->haltedFinished || (impl_->lastSummary.exec_state == AE_EXEC_FINISHED);
    r.halted_while_paused       = impl_->haltedPaused;
    r.trailing_boundary_applied = impl_->trailingApplied;
    r.config_hash            = impl_->configHash;
    r.data_pack_hash         = impl_->dataPackHash;
    r.clock                  = impl_->clock;
    r.state_chain_sha256     = impl_->stateChain.hexDigest();
    r.command_results_sha256 = impl_->cmdChain.hexDigest();
    r.audio_events_sha256    = impl_->audioEvChain.hexDigest();
    r.reference_pcm_sha256   = impl_->pcmChain.hexDigest();
    r.accepted_commands      = impl_->acceptedCommands;
    r.rejected_commands      = impl_->rejectedCommands;
    return r;
}

uint32_t CanonicalTapeStepperV3::plannedTicks() const noexcept { return impl_->plannedTicks; }
uint32_t CanonicalTapeStepperV3::tapeTickCount() const noexcept { return impl_->tapeTicks; }
uint32_t CanonicalTapeStepperV3::currentTickIndex() const noexcept { return impl_->nextTick; }
uint64_t CanonicalTapeStepperV3::finalStateHash() const noexcept { return impl_->finalStateHash; }
uint64_t CanonicalTapeStepperV3::initialRawSaveHash() const noexcept { return impl_->initialRawSaveHash; }
uint64_t CanonicalTapeStepperV3::finalRawSaveHash() const noexcept { return impl_->finalRawSaveHash; }
AeHostSpeedV3 CanonicalTapeStepperV3::currentSpeed() const noexcept { return impl_->curSpeed; }
bool CanonicalTapeStepperV3::haltedWhilePaused() const noexcept { return impl_->haltedPaused; }
bool CanonicalTapeStepperV3::haltedFinished() const noexcept { return impl_->haltedFinished; }
size_t CanonicalTapeStepperV3::pendingPausedCount() const noexcept { return impl_->pausedQueue.size(); }
const AeStepSummaryV3& CanonicalTapeStepperV3::lastSummary() const noexcept { return impl_->lastSummary; }
const RationalClockInfo& CanonicalTapeStepperV3::clockInfo() const noexcept { return impl_->clock; }
const void* CanonicalTapeStepperV3::state() const noexcept { return impl_->state; }
const void* CanonicalTapeStepperV3::prevState() const noexcept { return impl_->prevState; }
uint64_t CanonicalTapeStepperV3::configHash() const noexcept { return impl_->configHash; }
uint64_t CanonicalTapeStepperV3::dataPackHash() const noexcept { return impl_->dataPackHash; }

CanonicalError runCanonicalTapeV3(const AeGameV3* api,
                                  const AeGameSpecV3& spec,
                                  const CanonicalTapeViewV3& tape,
                                  const uint8_t* configBytes,
                                  size_t configLen,
                                  const uint8_t* dataPackBytes,
                                  size_t dataPackLen,
                                  const CanonicalStepperOptionsV3& opts,
                                  CanonicalTapeResultV3& outResult,
                                  const CanonicalTickCallbackV3& onTick,
                                  CanonicalTrailingOutputV3* outTrailing) {
    CanonicalTapeStepperV3 stepper;
    if (const auto ierr = stepper.init(api, spec, tape, configBytes, configLen,
                                       dataPackBytes, dataPackLen, opts);
        !ierr.ok) {
        return ierr;
    }

    const uint32_t n = stepper.plannedTicks();
    std::vector<AeCommandResultV3> haltedPausedCmds;
    for (uint32_t t = 0; t < n; ++t) {
        CanonicalStepOutputV3 step{};
        if (const auto serr = stepper.stepNextTick(step); !serr.ok) {
            return serr;
        }
        if (!step.advanced) {
            haltedPausedCmds = std::move(step.paused_cmd_results);
            break;
        }
        if (onTick) {
            onTick(step, stepper.state(), stepper.prevState());
        }
        if (step.finished) {
            break;
        }
    }

    if (const auto terr = stepper.applyTrailingBoundary(outTrailing); !terr.ok) {
        return terr;
    }
    if (outTrailing && !haltedPausedCmds.empty()) {
        outTrailing->paused_cmd_results.insert(
            outTrailing->paused_cmd_results.begin(),
            haltedPausedCmds.begin(), haltedPausedCmds.end());
    }
    outResult = stepper.finishResult();
    return CanonicalError::success();
}

} // namespace ae::core
