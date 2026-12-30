// engine/modules/session/src/replay.cpp — Headless 0-Bit Replay, Crash Recovery (WAL + LSS1) & Branch Causality Proof.
#include "ae/session/session.hpp"
#include "ae/core/hash.hpp"
#include "sha256_internal.hpp"

#include <algorithm>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <limits>
#include <map>

namespace ae::session {

namespace {

struct TextCollectorCtx {
    std::vector<std::string> texts;
};

int cbNoopCamera(void*, const AeFrameCameraV3*) { return AE_V3_OK; }
int cbNoopInst(void*, const AeFrameInstance3DV3*) { return AE_V3_OK; }
int cbNoopLight(void*, const AeFrameLightV3*) { return AE_V3_OK; }
int cbNoopRect(void*, const AeFrame2DRectV3*) { return AE_V3_OK; }
int cbNoopImg(void*, const AeFrame2DImageV3*) { return AE_V3_OK; }
int cbNoopAudio(void*, const AeAudioEventV3*) { return AE_V3_OK; }
int cbCollectText(void* ctx, const AeFrame2DTextV3* desc, const char* utf8) {
    auto* tc = static_cast<TextCollectorCtx*>(ctx);
    if (desc && utf8 && desc->text_byte_len > 0u) {
        tc->texts.emplace_back(utf8, desc->text_byte_len);
    }
    return AE_V3_OK;
}

AeFrameRecorderV3 makeTextCollectorRecorder() {
    AeFrameRecorderV3 r{};
    r.recorder_version = AE_FRAME_RECORDER_V3_VER;
    r.struct_size      = sizeof(AeFrameRecorderV3);
    r.layout_hash      = ae_abi_v3_compute_layout_hash();
    r.set_camera       = cbNoopCamera;
    r.push_instance_3d = cbNoopInst;
    r.push_light       = cbNoopLight;
    r.push_2d_rect     = cbNoopRect;
    r.push_2d_image    = cbNoopImg;
    r.push_2d_text_utf8 = cbCollectText;
    r.push_audio_event = cbNoopAudio;
    return r;
}

// Strict line field extractors for record.jsonl (fixed known schema written by RecorderV3).
bool extractJsonString(std::string_view line, std::string_view key, std::string& out) {
    const std::string pat = "\"" + std::string(key) + "\":\"";
    auto pos = line.find(pat);
    if (pos == std::string_view::npos) return false;
    pos += pat.size();
    std::string val;
    while (pos < line.size()) {
        const char c = line[pos++];
        if (c == '"') {
            out = std::move(val);
            return true;
        }
        if (c == '\\') {
            if (pos >= line.size()) return false;
            const char esc = line[pos++];
            switch (esc) {
                case '"':  val.push_back('"'); break;
                case '\\': val.push_back('\\'); break;
                case 'n':  val.push_back('\n'); break;
                case 'r':  val.push_back('\r'); break;
                case 't':  val.push_back('\t'); break;
                default:   return false;
            }
        } else {
            val.push_back(c);
        }
    }
    return false;
}

bool extractJsonU64(std::string_view line, std::string_view key, uint64_t& out) {
    const std::string pat = "\"" + std::string(key) + "\":";
    auto pos = line.find(pat);
    if (pos == std::string_view::npos) return false;
    pos += pat.size();
    if (pos >= line.size() || (line[pos] < '0' || line[pos] > '9')) return false;
    uint64_t v = 0u;
    while (pos < line.size() && line[pos] >= '0' && line[pos] <= '9') {
        const uint64_t d = static_cast<uint64_t>(line[pos] - '0');
        if (v > (std::numeric_limits<uint64_t>::max() - d) / 10u) return false;
        v = v * 10u + d;
        ++pos;
    }
    if (pos < line.size()) {
        const char next = line[pos];
        if (next != ',' && next != '}' && next != ' ' && next != '\t') return false;
    }
    out = v;
    return true;
}

bool parseStrictHexU64(std::string_view hex, uint64_t& out) noexcept {
    if (hex.size() == 18u && hex[0] == '0' && (hex[1] == 'x' || hex[1] == 'X')) {
        hex.remove_prefix(2u);
    }
    if (hex.size() != 16u) return false;
    uint64_t v = 0u;
    for (char c : hex) {
        uint64_t d = 0u;
        if (c >= '0' && c <= '9') d = static_cast<uint64_t>(c - '0');
        else if (c >= 'a' && c <= 'f') d = static_cast<uint64_t>(10 + (c - 'a'));
        else if (c >= 'A' && c <= 'F') d = static_cast<uint64_t>(10 + (c - 'A'));
        else return false;
        v = (v << 4u) | d;
    }
    out = v;
    return true;
}

#if defined(_WIN32)
int seekFile64(std::FILE* f, uint64_t off) {
    return _fseeki64(f, static_cast<__int64>(off), SEEK_SET);
}
int64_t fileSize64(std::FILE* f) {
    if (_fseeki64(f, 0, SEEK_END) != 0) return -1;
    return static_cast<int64_t>(_ftelli64(f));
}
#else
int seekFile64(std::FILE* f, uint64_t off) {
    return ::fseeko(f, static_cast<off_t>(off), SEEK_SET);
}
int64_t fileSize64(std::FILE* f) {
    if (::fseeko(f, 0, SEEK_END) != 0) return -1;
    return static_cast<int64_t>(::ftello(f));
}
#endif

uint64_t hashPluginState(const AeGameV3* api, const void* statePtr, size_t stateBytes, std::vector<uint8_t>& scratch) {
    if (!api || !api->save_state || !statePtr) {
        throw SessionError("SAVE_FAILED", "Plugin save_state callback is null");
    }
    uint32_t cap = std::max<uint32_t>(static_cast<uint32_t>(stateBytes) * 2u, 4096u);
    uint32_t probeLen = 0u;
    if (api->save_state(statePtr, nullptr, 0u, &probeLen) == AE_V3_OK && probeLen > cap) {
        cap = probeLen;
    }
    if (scratch.size() < cap) scratch.resize(cap);
    uint32_t outLen = 0u;
    int rc = api->save_state(statePtr, scratch.data(), cap, &outLen);
    if (rc == AE_V3_ERR_BUFFER_TOO_SMALL && outLen > cap) {
        cap = outLen;
        scratch.resize(cap);
        outLen = 0u;
        rc = api->save_state(statePtr, scratch.data(), cap, &outLen);
    }
    if (rc != AE_V3_OK || outLen > cap) {
        throw SessionError("SAVE_FAILED", "Plugin save_state failed rc=" + std::to_string(rc));
    }
    if (api->extract_entities) {
        const uint32_t entCap = std::max<uint32_t>(1u, api->max_entities);
        std::vector<AeEntityObsRecord> recs(entCap);
        AeEntityObsHeader hdr{};
        if (api->extract_entities(statePtr, &hdr, recs.data(), entCap) == AE_V3_OK &&
            hdr.state_hash_64 != 0ULL) {
            return hdr.state_hash_64;
        }
    }
    return (outLen == 0u) ? 0ULL : ae::core::xxh3_64(scratch.data(), outLen, 0ULL);
}

struct ScopedFile {
    std::FILE* f = nullptr;
    explicit ScopedFile(std::FILE* fp) : f(fp) {}
    ~ScopedFile() {
        if (f) std::fclose(f);
    }
    ScopedFile(const ScopedFile&) = delete;
    ScopedFile& operator=(const ScopedFile&) = delete;
};

struct ScopedPluginState {
    const AeGameV3* api = nullptr;
    void* state = nullptr;
    void* prevState = nullptr;
    bool created = false;
    ~ScopedPluginState() {
        if (api && api->destroy && created && state) {
            api->destroy(state);
        }
        ae_v2_free_state(state);
        ae_v2_free_state(prevState);
    }
};

} // namespace

// =============================================================================
// 1A. Bounded <= 8 MiB Streaming Deterministic Replay (.aei3 file -> O(1) RAM)
// =============================================================================
StreamingReplayResultV3 replayTapeFileStreamingV3(std::shared_ptr<PluginV3> plugin,
                                                  const std::string& tapePath,
                                                  const std::vector<uint8_t>& configBytes,
                                                  const std::vector<uint8_t>& dataPackBytes,
                                                  const ReplayStreamOptionsV3& opts,
                                                  const ReplayTickCallbackV3& onTick,
                                                  const AeFrameRecorderV3* finalFrameRec,
                                                  void* finalFrameCtx) {
    if (!plugin) {
        throw SessionError("REQUEST_BAD", "replayTapeFileStreamingV3: plugin is null");
    }

    ScopedFile sf(std::fopen(tapePath.c_str(), "rb"));
    if (!sf.f) {
        throw SessionError("FILE_NOT_FOUND", "Cannot open tape file: " + tapePath, tapePath);
    }

    const int64_t fsz = fileSize64(sf.f);
    if (fsz < 0) {
        throw SessionError("READ_FAILED", "Cannot stat tape file: " + tapePath, tapePath);
    }
    if (static_cast<uint64_t>(fsz) < sizeof(AeInputTapeHeaderV3)) {
        throw SessionError("TAPE_CUT", "Truncated AEI3 tape header: " + tapePath, tapePath);
    }
    if (seekFile64(sf.f, 0u) != 0) {
        throw SessionError("READ_FAILED", "Failed seeking AEI3 header: " + tapePath, tapePath);
    }

    AeInputTapeHeaderV3 hdr{};
    if (std::fread(&hdr, 1u, sizeof(hdr), sf.f) != sizeof(hdr)) {
        throw SessionError("READ_FAILED", "Failed reading AEI3 header: " + tapePath, tapePath);
    }
    if (std::memcmp(hdr.magic, AE_INPUT_TAPE_V3_MAGIC, 8u) != 0) {
        throw SessionError("TAPE_NOT", "Invalid AEI3 tape magic: " + tapePath, tapePath);
    }
    if (hdr.version != AE_INPUT_TAPE_V3_VERSION) {
        throw SessionError("ABI_VERSION_MISMATCH", "Unsupported AEI3 tape version: " + tapePath, tapePath);
    }
    if (hdr.layout_hash != ae_abi_v3_compute_layout_hash()) {
        throw SessionError("ABI_VERSION_MISMATCH", "AEI3 layout_hash mismatch: " + tapePath, tapePath);
    }

    const uint64_t evTotalBytes = static_cast<uint64_t>(hdr.event_count) * sizeof(AeInputEventV3);
    const uint64_t plTotalBytes = static_cast<uint64_t>(hdr.payload_bytes);
    const uint64_t evFileOffset = sizeof(AeInputTapeHeaderV3);
    const uint64_t plFileOffset = evFileOffset + evTotalBytes;
    if (plFileOffset + plTotalBytes != static_cast<uint64_t>(fsz)) {
        throw SessionError("TAPE_DAMAGED", "AEI3 tape byte length mismatch: " + tapePath, tapePath);
    }

    const uint64_t cfgHash = configBytes.empty()
        ? 0ULL : ae::core::xxh3_64(configBytes.data(), configBytes.size(), 0ULL);
    const uint64_t dpHash  = dataPackBytes.empty()
        ? 0ULL : ae::core::xxh3_64(dataPackBytes.data(), dataPackBytes.size(), 0ULL);

    ae::core::RationalClockInfo clk{};
    if (opts.validateHeader) {
        ae::core::TapeHeaderValidationOptions hopts{};
        hopts.tape_label = tapePath;
        const auto verr = ae::core::validateTapeHeaderV3(plugin->spec(), hdr, cfgHash, dpHash, hopts, &clk);
        if (!verr.ok) {
            throw SessionError(verr.code, verr.message, tapePath);
        }
    } else {
        const auto cerr = ae::core::validateRationalClock(plugin->spec().clock, &clk);
        if (!cerr.ok) {
            throw SessionError(cerr.code, cerr.message, tapePath);
        }
    }

    // Enforce canonical replay plan (including rejecting base_tick > 0 tail tapes without a resume save).
    ae::core::ReplayPlanRequest planReq{};
    planReq.header           = hdr;
    planReq.events           = nullptr;
    planReq.event_count      = 0u;
    planReq.has_resume_save  = false;
    planReq.resume_base_tick = 0u;
    planReq.address_mode     = ae::core::ReplayAddressMode::Auto;
    planReq.has_tick_limit   = opts.hasTickLimit;
    planReq.tick_limit       = opts.tickLimit;
    planReq.is_legacy_v1     = false;
    planReq.tape_label       = tapePath;

    ae::core::ReplayPlan plan{};
    const auto planErr = ae::core::planReplay(planReq, plan);
    if (!planErr.ok) {
        throw SessionError(planErr.code, planErr.message, tapePath);
    }

    // Strict aggregate sliding-window allocation budget (never silently floored above caller request)
    constexpr size_t kMinReplayWindowBytes = 4u * 1024u;
    if (opts.maxWindowBytes < kMinReplayWindowBytes) {
        throw SessionError("TAPE_WINDOW_TOO_SMALL",
                           "Replay streaming maxWindowBytes (" + std::to_string(opts.maxWindowBytes) +
                               ") is below minimum required budget (" +
                               std::to_string(kMinReplayWindowBytes) + " bytes)",
                           tapePath);
    }
    const size_t maxWindowBytes = opts.maxWindowBytes;
    const size_t evBufBudget    = std::min<size_t>(maxWindowBytes / 4u, 2u * 1024u * 1024u);
    const size_t evBufCap       = evBufBudget / sizeof(AeInputEventV3);
    const size_t plBufCap       = std::min<size_t>(maxWindowBytes / 4u, 1u * 1024u * 1024u);
    if (evBufCap == 0u || plBufCap < 256u) {
        throw SessionError("TAPE_WINDOW_TOO_SMALL",
                           "Replay streaming maxWindowBytes cannot hold minimum event and payload windows",
                           tapePath);
    }

    std::vector<AeInputEventV3> eventBuf(evBufCap);
    std::vector<uint8_t>        payloadBuf(plBufCap);

    StreamingReplayStatsV3 sstats{};
    sstats.configuredWindowBytes    = maxWindowBytes;
    sstats.eventsAreMonotonicByTick = true;

    const uint32_t plannedTicks   = static_cast<uint32_t>(plan.planned_ticks);
    const uint64_t maxAllowedTick = std::max<uint64_t>(plan.declared_end, plan.limit_end);

    // Pass 1: Stream SHA-256 verification + monotonicity & tick-range check in bounded fixed chunks
    {
        detail::Sha256 sha;
        uint64_t remEv = hdr.event_count;
        uint64_t prevTick = 0u;
        bool hasPrevTick = false;
        while (remEv > 0u) {
            const size_t take = static_cast<size_t>(std::min<uint64_t>(evBufCap, remEv));
            if (std::fread(eventBuf.data(), sizeof(AeInputEventV3), take, sf.f) != take) {
                throw SessionError("READ_FAILED", "Failed streaming AEI3 events for verification: " + tapePath, tapePath);
            }
            ++sstats.chunksRead;
            if (opts.verifyTapeSha256) {
                sha.update(eventBuf.data(), take * sizeof(AeInputEventV3));
            }
            for (size_t i = 0u; i < take; ++i) {
                const AeInputEventV3& ev = eventBuf[i];
                if (ev.payload_len > 0u) {
                    const uint64_t end =
                        static_cast<uint64_t>(ev.payload_offset) + static_cast<uint64_t>(ev.payload_len);
                    if (end > plTotalBytes) {
                        throw SessionError("TAPE_DAMAGED",
                                           "Event payload slice out of bounds: " + tapePath,
                                           tapePath);
                    }
                }
                if (ev.tick > maxAllowedTick) {
                    throw SessionError("TAPE_DAMAGED",
                                       "AEI3 event tick (" + std::to_string(ev.tick) +
                                           ") exceeds tape tick_count (" + std::to_string(maxAllowedTick) + ")",
                                       tapePath);
                }
                const bool isHostSpeed = (ev.source == kSourceHostControl && ev.action == kHostActionSpeed);
                const bool isPausedCmd = ((ev.flags & kFlagWhilePaused) != 0u);
                if (ev.tick == plan.declared_end && plan.limit_end <= plan.declared_end &&
                    !isHostSpeed && !isPausedCmd) {
                    throw SessionError("TAPE_DAMAGED",
                                       "Ordinary input event at terminal tick boundary " +
                                           std::to_string(ev.tick) + " cannot execute",
                                       tapePath);
                }
                if (hasPrevTick && ev.tick < prevTick) {
                    sstats.eventsAreMonotonicByTick = false;
                }
                prevTick = ev.tick;
                hasPrevTick = true;
            }
            remEv -= take;
        }
        if (opts.verifyTapeSha256) {
            uint64_t remPl = plTotalBytes;
            while (remPl > 0u) {
                const size_t take = static_cast<size_t>(std::min<uint64_t>(plBufCap, remPl));
                if (std::fread(payloadBuf.data(), 1u, take, sf.f) != take) {
                    throw SessionError("READ_FAILED", "Failed streaming AEI3 payload for verification: " + tapePath, tapePath);
                }
                ++sstats.chunksRead;
                sha.update(payloadBuf.data(), take);
                remPl -= take;
            }
            const auto dig = sha.finalBytes();
            if (std::memcmp(dig.data(), hdr.events_sha256, 32u) != 0) {
                throw SessionError("TAPE_TAMPERED", "AEI3 events_sha256 mismatch: " + tapePath, tapePath);
            }
        }
    }

    // Initialize plugin state (mirrors CanonicalTapeStepperV3::init 0-bit identically)
    const AeGameV3* api = plugin->api();
    ScopedPluginState ps;
    ps.api       = api;
    ps.state     = ae_v2_alloc_state(api->state_bytes, api->state_align);
    ps.prevState = ae_v2_alloc_state(api->state_bytes, api->state_align);
    if (!ps.state || !ps.prevState) {
        throw SessionError("OUT_OF_MEMORY", "Failed allocating aligned plugin state buffers");
    }
    const int crc = api->create_v3(
        hdr.seed,
        configBytes.empty() ? nullptr : configBytes.data(),
        static_cast<uint32_t>(configBytes.size()),
        dataPackBytes.empty() ? nullptr : dataPackBytes.data(),
        static_cast<uint32_t>(dataPackBytes.size()),
        ps.state);
    if (crc != AE_V3_OK) {
        const char* lastErr = api->get_last_error ? api->get_last_error(ps.state) : nullptr;
        std::string msg = "Plugin create_v3 failed rc=" + std::to_string(crc);
        if (lastErr && lastErr[0] != '\0') msg += std::string(": ") + lastErr;
        throw SessionError("RULES_FAILED", std::move(msg));
    }
    ps.created = true;
    std::memcpy(ps.prevState, ps.state, api->state_bytes);

    std::vector<uint8_t> saveScratch;
    const uint64_t initHash = hashPluginState(api, ps.state, api->state_bytes, saveScratch);

    AeHostSpeedV3 curSpeed = ae_host_speed_v3_make(hdr.speed_num, hdr.speed_den);
    AeStepSummaryV3 lastSummary{};
    lastSummary.tick                 = 0u;
    lastSummary.state_hash_64        = initHash;
    lastSummary.config_xxh3_64       = cfgHash;
    lastSummary.data_pack_xxh3_64    = dpHash;
    lastSummary.state_schema_version = api->state_schema_version;
    lastSummary.speed_num            = curSpeed.speed_num;
    lastSummary.speed_den            = curSpeed.speed_den;
    if (curSpeed.speed_num == 0u) {
        lastSummary.exec_state = AE_EXEC_PAUSED;
    }
    uint64_t finalStateHash = initHash;

    detail::Sha256 stateChain;
    detail::Sha256 cmdChain;
    detail::Sha256 audioEvChain;
    detail::Sha256 pcmChain;
    uint64_t acceptedCommands = 0u;
    uint64_t rejectedCommands = 0u;

    BoundedRingBuffer<AeStepSummaryV3>   recentSummaries(opts.retainRecentSummariesCap);
    BoundedRingBuffer<AeCommandResultV3> recentCmdResults(opts.retainRecentCmdResultsCap);

    struct QueuedPaused {
        AeInputEventV3       ev{};
        std::vector<uint8_t> payload;
    };
    std::vector<QueuedPaused> pausedQueue;

    // Reusable per-tick scratch vectors (zero per-tick reallocation churn!)
    std::vector<AeInputEventV3>    rawTickEvents;
    std::vector<AeInputEventV3>    tickEvs;
    std::vector<uint8_t>           tickPl;
    std::vector<AeInputEventV3>    batchEvs;
    std::vector<uint8_t>           batchPl;
    std::vector<AeCommandResultV3> cmdRes;
    std::vector<AeAudioEventV3>    audioEvents;
    std::vector<float>             audioPcm;
    std::vector<uint8_t>           pausedPlScratch;
    if (opts.synthAudio) {
        const size_t pcmBytes = static_cast<size_t>(clk.samples_per_tick) * 2u * sizeof(float);
        const size_t fixedBytes = eventBuf.capacity() * sizeof(AeInputEventV3) + payloadBuf.capacity();
        if (fixedBytes + pcmBytes > maxWindowBytes) {
            throw SessionError("TAPE_WINDOW_TOO_SMALL",
                               "Replay streaming maxWindowBytes cannot fit fixed buffers + tick audio PCM",
                               tapePath);
        }
        audioPcm.assign(static_cast<size_t>(clk.samples_per_tick) * 2u, 0.0f);
    }

    auto currentBufferBytes = [&]() -> size_t {
        size_t pausedBytes = pausedQueue.capacity() * sizeof(QueuedPaused);
        for (const auto& qp : pausedQueue) pausedBytes += qp.payload.capacity();
        return eventBuf.capacity() * sizeof(AeInputEventV3) +
               payloadBuf.capacity() +
               rawTickEvents.capacity() * sizeof(AeInputEventV3) +
               tickEvs.capacity() * sizeof(AeInputEventV3) +
               tickPl.capacity() +
               batchEvs.capacity() * sizeof(AeInputEventV3) +
               batchPl.capacity() +
               cmdRes.capacity() * sizeof(AeCommandResultV3) +
               audioEvents.capacity() * sizeof(AeAudioEventV3) +
               audioPcm.capacity() * sizeof(float) +
               pausedPlScratch.capacity() +
               pausedBytes;
    };

    auto enforceBudget = [&](size_t pendingAdditionalBytes) {
        const size_t cur = currentBufferBytes();
        if (cur > sstats.peakStreamBufferBytes) {
            sstats.peakStreamBufferBytes = cur;
        }
        if (cur > maxWindowBytes || pendingAdditionalBytes > maxWindowBytes - cur) {
            throw SessionError("TAPE_WINDOW_EXCEEDED",
                               "Replay streaming aggregate buffer usage exceeded maxWindowBytes (" +
                                   std::to_string(maxWindowBytes) + " bytes)",
                               tapePath);
        }
    };

    auto accountPeak = [&]() {
        enforceBudget(0u);
    };

    auto ensureVecGrowth = [&]<typename T>(std::vector<T>& vec, size_t addCount) {
        if (addCount == 0u) return;
        const size_t need = vec.size() + addCount;
        if (need <= vec.capacity()) return;
        const size_t deltaElems = need - vec.capacity();
        if (deltaElems > std::numeric_limits<size_t>::max() / sizeof(T)) {
            throw SessionError("TAPE_WINDOW_EXCEEDED", "Buffer growth overflow", tapePath);
        }
        enforceBudget(deltaElems * sizeof(T));
        vec.reserve(need);
        enforceBudget(0u);
    };

    // Sliding payload window state
    uint64_t plWinStart = 0u;
    size_t   plWinLen   = 0u;

    auto readPayloadInto = [&](uint32_t offset, uint32_t len, std::vector<uint8_t>& dst) {
        if (len == 0u) return;
        const uint64_t end = static_cast<uint64_t>(offset) + static_cast<uint64_t>(len);
        if (end > plTotalBytes) {
            throw SessionError("TAPE_DAMAGED", "Event payload slice out of bounds: " + tapePath, tapePath);
        }
        ensureVecGrowth(dst, len);
        sstats.payloadBytesStreamed += len;
        if (len <= plBufCap) {
            if (plWinLen == 0u || static_cast<uint64_t>(offset) < plWinStart || end > plWinStart + plWinLen) {
                const uint64_t toRead = std::min<uint64_t>(plBufCap, plTotalBytes - offset);
                if (seekFile64(sf.f, plFileOffset + offset) != 0 ||
                    std::fread(payloadBuf.data(), 1u, static_cast<size_t>(toRead), sf.f) != static_cast<size_t>(toRead)) {
                    throw SessionError("READ_FAILED", "Failed reading AEI3 payload window: " + tapePath, tapePath);
                }
                plWinStart = offset;
                plWinLen   = static_cast<size_t>(toRead);
                ++sstats.payloadWindowMisses;
                ++sstats.chunksRead;
            }
            const size_t rel = static_cast<size_t>(offset - plWinStart);
            dst.insert(dst.end(), payloadBuf.data() + rel, payloadBuf.data() + rel + len);
        } else {
            const size_t prevSz = dst.size();
            dst.resize(prevSz + len);
            if (seekFile64(sf.f, plFileOffset + offset) != 0 ||
                std::fread(dst.data() + prevSz, 1u, len, sf.f) != len) {
                throw SessionError("READ_FAILED", "Failed reading large AEI3 event payload: " + tapePath, tapePath);
            }
            ++sstats.payloadWindowMisses;
            ++sstats.chunksRead;
        }
        enforceBudget(0u);
    };

    // Monotonic sequential event chunk cursor
    uint64_t evFileCursorIdx = 0u; // index of next event in file not yet loaded into eventBuf
    size_t   evChunkCount    = 0u;
    size_t   evChunkPos      = 0u;

    auto ensureMonotonicChunk = [&]() -> bool {
        if (evChunkPos < evChunkCount) return true;
        if (evFileCursorIdx >= hdr.event_count) return false;
        const size_t want = static_cast<size_t>(std::min<uint64_t>(evBufCap, hdr.event_count - evFileCursorIdx));
        const uint64_t byteOff = evFileOffset + evFileCursorIdx * sizeof(AeInputEventV3);
        if (seekFile64(sf.f, byteOff) != 0 ||
            std::fread(eventBuf.data(), sizeof(AeInputEventV3), want, sf.f) != want) {
            throw SessionError("READ_FAILED", "Failed reading AEI3 event chunk: " + tapePath, tapePath);
        }
        evFileCursorIdx += want;
        evChunkCount     = want;
        evChunkPos       = 0u;
        ++sstats.chunksRead;
        return true;
    };

    // Bounded non-monotonic fallback: collect events for a single tick by streaming chunks
    auto fetchEventsForTick = [&](uint32_t targetTick, std::vector<AeInputEventV3>& out) {
        out.clear();
        if (sstats.eventsAreMonotonicByTick) {
            while (ensureMonotonicChunk()) {
                const AeInputEventV3& ev = eventBuf[evChunkPos];
                if (ev.tick < targetTick) {
                    ++evChunkPos;
                    continue;
                }
                if (ev.tick > targetTick) {
                    break;
                }
                ensureVecGrowth(out, 1u);
                out.push_back(ev);
                ++evChunkPos;
                ++sstats.eventsStreamed;
            }
        } else {
            uint64_t rem = hdr.event_count;
            uint64_t idx = 0u;
            while (rem > 0u) {
                const size_t want = static_cast<size_t>(std::min<uint64_t>(evBufCap, rem));
                if (seekFile64(sf.f, evFileOffset + idx * sizeof(AeInputEventV3)) != 0 ||
                    std::fread(eventBuf.data(), sizeof(AeInputEventV3), want, sf.f) != want) {
                    throw SessionError("READ_FAILED", "Failed scanning AEI3 events: " + tapePath, tapePath);
                }
                ++sstats.chunksRead;
                for (size_t i = 0u; i < want; ++i) {
                    if (eventBuf[i].tick == targetTick) {
                        ensureVecGrowth(out, 1u);
                        out.push_back(eventBuf[i]);
                        ++sstats.eventsStreamed;
                    }
                }
                idx += want;
                rem -= want;
            }
        }
    };

    auto applyPaused = [&](const AeInputEventV3& ev, const uint8_t* plPtr, uint32_t plLen) {
        AeCommandResultV3 res{};
        res.command_id = ev.command_id;
        AeInputEventV3 clean = ev;
        clean.flags &= ~kFlagWhilePaused;

        if (api->apply_paused_command != nullptr) {
            clean.payload_offset = 0u;
            clean.payload_len    = plLen;
            const int rc = api->apply_paused_command(ps.state, &clean, plPtr, &res);
            if (rc != AE_V3_OK && res.status != AE_CMD_REJECTED) {
                res.status = AE_CMD_REJECTED;
                if (res.reject_code == 0u) res.reject_code = static_cast<uint32_t>(-rc);
            }
            cmdChain.update(&res, sizeof(res));
            if (opts.retainRecentCmdResultsCap > 0u) recentCmdResults.push(res);
            if (res.status == AE_CMD_ACCEPTED) {
                ++acceptedCommands;
            } else {
                ++rejectedCommands;
            }
            // Refresh canonical state hash on every committed apply_paused_command call
            // (matches StepperV3 and CanonicalTapeStepperV3 even when status == AE_CMD_REJECTED).
            finalStateHash            = hashPluginState(api, ps.state, api->state_bytes, saveScratch);
            lastSummary.state_hash_64 = finalStateHash;
            return;
        }

        const size_t entryCost =
            ((pausedQueue.size() + 1u > pausedQueue.capacity()) ? sizeof(QueuedPaused) : 0u) +
            static_cast<size_t>(plLen);
        enforceBudget(entryCost);
        if (pausedQueue.size() + 1u > pausedQueue.capacity()) {
            pausedQueue.reserve(pausedQueue.size() + 1u);
        }
        QueuedPaused q{};
        q.ev = clean;
        if (plPtr && plLen > 0u) {
            q.payload.reserve(plLen);
            q.payload.assign(plPtr, plPtr + plLen);
        }
        q.ev.payload_offset = 0u;
        q.ev.payload_len    = static_cast<uint32_t>(q.payload.size());
        pausedQueue.push_back(std::move(q));
        enforceBudget(0u);
    };

    uint32_t ticksExecuted = 0u;
    bool haltedPaused = false;
    bool haltedFinished = false;
    bool trailingDone = false;

    accountPeak();

    for (uint32_t t = 0u; t < plannedTicks; ++t) {
        fetchEventsForTick(t, rawTickEvents);
        tickEvs.clear();
        tickPl.clear();

        for (const auto& ev : rawTickEvents) {
            if (ev.source == kSourceHostControl && ev.action == kHostActionSpeed) {
                const auto decErr = ae::core::decodeTapeSpeedEventV3(ev, curSpeed);
                if (!decErr.ok) {
                    throw SessionError(decErr.code, decErr.message, tapePath);
                }
                continue;
            }
            if ((ev.flags & kFlagWhilePaused) != 0u) {
                pausedPlScratch.clear();
                readPayloadInto(ev.payload_offset, ev.payload_len, pausedPlScratch);
                applyPaused(ev,
                            pausedPlScratch.empty() ? nullptr : pausedPlScratch.data(),
                            static_cast<uint32_t>(pausedPlScratch.size()));
                continue;
            }
            AeInputEventV3 local = ev;
            local.tick = t;
            if (ev.payload_len > 0u) {
                if (static_cast<uint64_t>(tickPl.size()) >
                    static_cast<uint64_t>(std::numeric_limits<uint32_t>::max()) - ev.payload_len) {
                    throw SessionError("TAPE_DAMAGED", "Tick payload exceeds uint32 wire limit", tapePath);
                }
                local.payload_offset = static_cast<uint32_t>(tickPl.size());
                local.payload_len    = ev.payload_len;
                readPayloadInto(ev.payload_offset, ev.payload_len, tickPl);
            } else {
                local.payload_offset = 0u;
                local.payload_len    = 0u;
            }
            ensureVecGrowth(tickEvs, 1u);
            tickEvs.push_back(local);
        }

        if (curSpeed.speed_num == 0u) {
            haltedPaused              = true;
            trailingDone              = true;
            lastSummary.exec_state    = AE_EXEC_PAUSED;
            lastSummary.speed_num     = curSpeed.speed_num;
            lastSummary.speed_den     = curSpeed.speed_den;
            lastSummary.state_hash_64 = finalStateHash;
            break;
        }

        const AeHostSpeedV3 stepSpeed = curSpeed;
        const std::vector<AeInputEventV3>* runEvs = &tickEvs;
        const std::vector<uint8_t>*        runPl  = &tickPl;
        if (!pausedQueue.empty()) {
            batchEvs.clear();
            batchPl.clear();
            const size_t totalEvNeed = pausedQueue.size() + tickEvs.size();
            size_t totalPlNeed = tickPl.size();
            for (const auto& qp : pausedQueue) {
                if (qp.payload.size() > std::numeric_limits<size_t>::max() - totalPlNeed) {
                    throw SessionError("TAPE_WINDOW_EXCEEDED", "Batch payload size overflow", tapePath);
                }
                totalPlNeed += qp.payload.size();
            }
            if (totalPlNeed > std::numeric_limits<uint32_t>::max()) {
                throw SessionError("TAPE_DAMAGED", "Combined tick payload exceeds uint32 wire limit", tapePath);
            }
            ensureVecGrowth(batchEvs, totalEvNeed);
            ensureVecGrowth(batchPl, totalPlNeed);
            for (const auto& qp : pausedQueue) {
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
                                   tickPl.begin() + static_cast<std::ptrdiff_t>(le.payload_offset),
                                   tickPl.begin() + static_cast<std::ptrdiff_t>(le.payload_offset) +
                                       static_cast<std::ptrdiff_t>(le.payload_len));
                }
                batchEvs.push_back(e);
            }
            pausedQueue.clear();
            runEvs = &batchEvs;
            runPl  = &batchPl;
        }

        if (runEvs->size() > api->max_events_per_tick) {
            throw SessionError("INPUT_TRUNCATION", "Events per tick exceeded plugin max_events_per_tick");
        }

        std::memcpy(ps.prevState, ps.state, api->state_bytes);

        const uint32_t evCnt = static_cast<uint32_t>(runEvs->size());
        const size_t cmdCapNeed = std::max<size_t>(1u, runEvs->size());
        cmdRes.clear();
        ensureVecGrowth(cmdRes, cmdCapNeed);
        cmdRes.assign(cmdCapNeed, AeCommandResultV3{});
        uint32_t resCnt = evCnt;
        AeStepSummaryV3 sum{};
        const int src = api->step_v3(
            ps.state,
            evCnt > 0u ? runEvs->data() : nullptr,
            evCnt,
            runPl->empty() ? nullptr : runPl->data(),
            static_cast<uint32_t>(runPl->size()),
            &stepSpeed,
            &sum,
            evCnt > 0u ? cmdRes.data() : nullptr,
            &resCnt);
        if (src != AE_V3_OK) {
            const char* lastErr = api->get_last_error ? api->get_last_error(ps.state) : nullptr;
            std::string msg = "Plugin step_v3 failed at tick " + std::to_string(t) + " rc=" + std::to_string(src);
            if (lastErr && lastErr[0] != '\0') msg += std::string(": ") + lastErr;
            throw SessionError("RULES_FAILED", std::move(msg));
        }
        if (resCnt > evCnt) {
            throw SessionError("INPUT_TRUNCATION", "step_v3 returned out-of-range command_result_count");
        }
        cmdRes.resize(resCnt);

        stateChain.update(&sum, sizeof(sum));
        lastSummary    = sum;
        finalStateHash = sum.state_hash_64;
        if (opts.retainRecentSummariesCap > 0u) recentSummaries.push(sum);

        for (const auto& cr : cmdRes) {
            cmdChain.update(&cr, sizeof(cr));
            if (opts.retainRecentCmdResultsCap > 0u) recentCmdResults.push(cr);
            if (cr.status == AE_CMD_ACCEPTED) ++acceptedCommands;
            else ++rejectedCommands;
        }

        audioEvents.clear();
        if (opts.extractStepEvents && api->extract_step_events) {
            const uint32_t hudCap          = std::max<uint32_t>(32u, plugin->spec().max_hud_slots);
            constexpr uint32_t kContactCap = 64u;
            constexpr uint32_t kAudioCap   = 64u;
            std::vector<AeHudSlotV2> hud(hudCap);
            AeContactEventV2 contacts[kContactCap]{};
            AeAudioEventV3   audio[kAudioCap]{};
            uint32_t hc = hudCap, cc = kContactCap, ac = kAudioCap;
            const int erc = api->extract_step_events(ps.state, hud.data(), &hc, contacts, &cc, audio, &ac);
            if (erc != AE_V3_OK || hc > hudCap || cc > kContactCap || ac > kAudioCap) {
                throw SessionError("RULES_FAILED",
                                   "Plugin extract_step_events failed or out-of-range at tick " + std::to_string(t));
            }
            if (ac > 0u) {
                ensureVecGrowth(audioEvents, ac);
                audioEvents.assign(audio, audio + ac);
                audioEvChain.update(audioEvents.data(), audioEvents.size() * sizeof(AeAudioEventV3));
            }
        }

        if (opts.synthAudio) {
            const uint32_t spt = static_cast<uint32_t>(clk.samples_per_tick);
            audioPcm.assign(static_cast<size_t>(spt) * 2u, 0.0f);
            if (api->synth_audio_block) {
                uint64_t startSample = 0u;
                if (!ae_clock_event_sample_checked(&plugin->spec().clock, t, 0u, &startSample)) {
                    throw SessionError("CLOCK_INVALID",
                                       "Audio sample clock overflow at tick " + std::to_string(t), tapePath);
                }
                const int arc = api->synth_audio_block(
                    ps.state, startSample, spt, clk.sample_hz, audioPcm.data());
                if (arc != AE_V3_OK) {
                    throw SessionError("RULES_FAILED",
                                       "Plugin synth_audio_block failed at tick " + std::to_string(t));
                }
            }
            if (!audioPcm.empty()) {
                pcmChain.update(audioPcm.data(), audioPcm.size() * sizeof(float));
            }
        }

        if (onTick) {
            onTick(t, sum, cmdRes, audioEvents, audioPcm, ps.state, ps.prevState);
        }

        accountPeak();
        ++ticksExecuted;

        // Enforce unified AE_EXEC_FINISHED terminal boundary identically to CanonicalTapeStepperV3
        // and save+WAL replay: stop advancing at the finishing tick and fail closed if any
        // non-host executable input remains at a strictly later tick.
        if (sum.exec_state == AE_EXEC_FINISHED) {
            haltedFinished = true;
            trailingDone   = true;
            if (sstats.eventsAreMonotonicByTick) {
                while (ensureMonotonicChunk()) {
                    const AeInputEventV3& rem = eventBuf[evChunkPos];
                    ++evChunkPos;
                    if (rem.tick <= t) continue;
                    const bool isHostSpeed =
                        (rem.source == kSourceHostControl && rem.action == kHostActionSpeed);
                    if (!isHostSpeed) {
                        throw SessionError(
                            "INPUT_AFTER_FINISH",
                            "Executable input at tick " + std::to_string(rem.tick) +
                                " remains after simulation reached AE_EXEC_FINISHED at tick " +
                                std::to_string(sum.tick),
                            tapePath);
                    }
                }
            } else {
                uint64_t remCnt = hdr.event_count;
                uint64_t idx = 0u;
                while (remCnt > 0u) {
                    const size_t want = static_cast<size_t>(std::min<uint64_t>(evBufCap, remCnt));
                    if (seekFile64(sf.f, evFileOffset + idx * sizeof(AeInputEventV3)) != 0 ||
                        std::fread(eventBuf.data(), sizeof(AeInputEventV3), want, sf.f) != want) {
                        throw SessionError("READ_FAILED",
                                           "Failed scanning AEI3 events after finish: " + tapePath,
                                           tapePath);
                    }
                    ++sstats.chunksRead;
                    for (size_t i = 0u; i < want; ++i) {
                        const AeInputEventV3& rem = eventBuf[i];
                        if (rem.tick <= t) continue;
                        const bool isHostSpeed =
                            (rem.source == kSourceHostControl && rem.action == kHostActionSpeed);
                        if (!isHostSpeed) {
                            throw SessionError(
                                "INPUT_AFTER_FINISH",
                                "Executable input at tick " + std::to_string(rem.tick) +
                                    " remains after simulation reached AE_EXEC_FINISHED at tick " +
                                    std::to_string(sum.tick),
                                tapePath);
                        }
                    }
                    idx += want;
                    remCnt -= want;
                }
            }
            break;
        }
    }

    // Trailing boundary at tick == hdr.tick_count (exact parity with CanonicalTapeStepperV3::applyTrailingBoundary)
    if (!trailingDone && ticksExecuted == hdr.tick_count) {
        trailingDone = true;
        fetchEventsForTick(hdr.tick_count, rawTickEvents);
        for (const auto& ev : rawTickEvents) {
            if (ev.source == kSourceHostControl && ev.action == kHostActionSpeed) {
                const auto decErr = ae::core::decodeTapeSpeedEventV3(ev, curSpeed);
                if (!decErr.ok) {
                    throw SessionError(decErr.code, decErr.message, tapePath);
                }
                continue;
            }
            if ((ev.flags & kFlagWhilePaused) != 0u) {
                pausedPlScratch.clear();
                readPayloadInto(ev.payload_offset, ev.payload_len, pausedPlScratch);
                applyPaused(ev,
                            pausedPlScratch.empty() ? nullptr : pausedPlScratch.data(),
                            static_cast<uint32_t>(pausedPlScratch.size()));
                continue;
            }
            throw SessionError("TAPE_DAMAGED",
                               "Ordinary input event at terminal tick boundary " +
                                   std::to_string(hdr.tick_count) + " cannot execute",
                               tapePath);
        }
        if (curSpeed.speed_num == 0u) {
            lastSummary.exec_state    = AE_EXEC_PAUSED;
            lastSummary.speed_num     = curSpeed.speed_num;
            lastSummary.speed_den     = curSpeed.speed_den;
            lastSummary.state_hash_64 = finalStateHash;
        }
    }

    if (finalFrameRec) {
        if (!api->build_frame) {
            throw SessionError("FRAME_BUILD_UNAVAILABLE",
                               "Plugin does not implement build_frame for requested final frame", tapePath);
        }
        const int frc = api->build_frame(ps.state, ps.prevState, 1.0, finalFrameRec, finalFrameCtx);
        if (frc != AE_V3_OK) {
            throw SessionError("FRAME_BUILD_FAILED",
                               "Plugin build_frame failed rc=" + std::to_string(frc), tapePath);
        }
    }

    accountPeak();

    StreamingReplayResultV3 out{};
    out.ticksExecuted        = ticksExecuted;
    out.finalStateHash       = finalStateHash;
    out.paused               = haltedPaused || (curSpeed.speed_num == 0u);
    out.finished             = haltedFinished || (lastSummary.exec_state == AE_EXEC_FINISHED);
    out.lastSummary          = lastSummary;
    out.finalSpeed           = curSpeed;
    out.stateChainSha256     = stateChain.hexDigest();
    out.commandResultsSha256 = cmdChain.hexDigest();
    out.audioEventsSha256    = audioEvChain.hexDigest();
    out.referencePcmSha256   = pcmChain.hexDigest();
    out.acceptedCommands     = acceptedCommands;
    out.rejectedCommands     = rejectedCommands;
    out.streamStats          = sstats;
    if (opts.retainRecentSummariesCap > 0u)  out.recentSummaries      = recentSummaries.snapshot();
    if (opts.retainRecentCmdResultsCap > 0u) out.recentCommandResults = recentCmdResults.snapshot();
    return out;
}

// =============================================================================
// 1. Headless Deterministic Replay (.aei3 -> 0-bit match with real-time SessionV3)
// =============================================================================
ReplayResultV3 replayTapeV3(std::shared_ptr<PluginV3> plugin,
                            const TapeV3& tape,
                            const std::vector<uint8_t>& configBytes,
                            const std::vector<uint8_t>& dataPackBytes,
                            bool captureObservables,
                            const AeFrameRecorderV3* finalFrameRec,
                            void* finalFrameCtx) {
    if (!plugin) {
        throw SessionError("REQUEST_BAD", "replayTapeV3: plugin is null");
    }

    ae::core::CanonicalTapeViewV3 view{};
    view.header        = tape.header;
    view.events        = tape.events.empty() ? nullptr : tape.events.data();
    view.event_count   = tape.events.size();
    view.payload_bytes = tape.payload_bytes.empty() ? nullptr : tape.payload_bytes.data();
    view.payload_size  = tape.payload_bytes.size();
    view.is_legacy_v1  = false;

    ae::core::CanonicalStepperOptionsV3 opts{};
    opts.extract_step_events = true;
    opts.synth_audio         = true;
    opts.validate_header     = true;

    ae::core::CanonicalTapeStepperV3 stepper;
    const auto ierr = stepper.init(
        plugin->api(), plugin->spec(), view,
        configBytes.empty() ? nullptr : configBytes.data(), configBytes.size(),
        dataPackBytes.empty() ? nullptr : dataPackBytes.data(), dataPackBytes.size(),
        opts);
    if (!ierr.ok) {
        throw SessionError(ierr.code, ierr.message);
    }

    ReplayResultV3 out;
    const uint32_t totalTicks = stepper.plannedTicks();
    AeFrameRecorderV3 textRec = makeTextCollectorRecorder();
    out.summaries.reserve(totalTicks);
    if (captureObservables) {
        out.entitiesPerTick.reserve(totalTicks);
        out.uiTextsPerTick.reserve(totalTicks);
        out.audioEventsPerTick.reserve(totalTicks);
    }

    const uint32_t entCap = std::max<uint32_t>(1u, plugin->api()->max_entities);
    for (uint32_t t = 0; t < totalTicks; ++t) {
        ae::core::CanonicalStepOutputV3 step{};
        const auto serr = stepper.stepNextTick(step);
        if (!serr.ok) {
            throw SessionError(serr.code, serr.message);
        }
        if (!step.advanced) {
            out.commandResults.insert(out.commandResults.end(),
                                      step.paused_cmd_results.begin(), step.paused_cmd_results.end());
            break;
        }

        out.summaries.push_back(step.summary);
        out.commandResults.insert(out.commandResults.end(),
                                  step.paused_cmd_results.begin(), step.paused_cmd_results.end());
        out.commandResults.insert(out.commandResults.end(),
                                  step.step_cmd_results.begin(), step.step_cmd_results.end());
        if (captureObservables) {
            if (!step.audio_pcm.empty()) {
                out.pcmStereoF32.insert(out.pcmStereoF32.end(),
                                        step.audio_pcm.begin(), step.audio_pcm.end());
            }

            AeEntityObsHeader eh{};
            std::vector<AeEntityObsRecord> ents;
            if (plugin->api()->extract_entities) {
                ents.resize(entCap);
                const int erc = plugin->api()->extract_entities(stepper.state(), &eh, ents.data(), entCap);
                if (erc != AE_V3_OK) {
                    throw SessionError("OBSERVATION_FAILED",
                                       "Plugin extract_entities failed rc=" + std::to_string(erc) +
                                           " at tick " + std::to_string(t));
                }
                if (eh.entity_count > entCap) {
                    throw SessionError("OBSERVATION_FAILED",
                                       "Plugin extract_entities returned entity_count (" +
                                           std::to_string(eh.entity_count) + ") > capacity (" +
                                           std::to_string(entCap) + ") at tick " + std::to_string(t));
                }
                ents.resize(eh.entity_count);
            }
            out.entitiesPerTick.push_back(std::move(ents));

            TextCollectorCtx tc{};
            if (plugin->api()->build_frame) {
                const int frc = plugin->api()->build_frame(stepper.state(), stepper.prevState(), 1.0, &textRec, &tc);
                if (frc != AE_V3_OK) {
                    throw SessionError("FRAME_BUILD_FAILED",
                                       "Plugin build_frame failed rc=" + std::to_string(frc) +
                                           " at tick " + std::to_string(t));
                }
            }
            out.uiTextsPerTick.push_back(std::move(tc.texts));
            out.audioEventsPerTick.push_back(std::move(step.audio_events));
        }
    }

    ae::core::CanonicalTrailingOutputV3 trailing{};
    const auto terr = stepper.applyTrailingBoundary(&trailing);
    if (!terr.ok) {
        throw SessionError(terr.code, terr.message);
    }
    out.commandResults.insert(out.commandResults.end(),
                              trailing.paused_cmd_results.begin(), trailing.paused_cmd_results.end());

    if (finalFrameRec) {
        if (!plugin->api()->build_frame) {
            throw SessionError("FRAME_BUILD_UNAVAILABLE",
                               "Plugin does not implement build_frame for requested final frame");
        }
        const int frc = plugin->api()->build_frame(
            stepper.state(), stepper.prevState(), 1.0, finalFrameRec, finalFrameCtx);
        if (frc != AE_V3_OK) {
            throw SessionError("FRAME_BUILD_FAILED",
                               "Plugin build_frame failed rc=" + std::to_string(frc));
        }
    }

    const ae::core::CanonicalTapeResultV3 cr = stepper.finishResult();
    out.ticksExecuted        = cr.ticks_executed;
    out.finalStateHash       = cr.final_state_hash;
    out.paused               = cr.paused;
    out.stateChainSha256     = cr.state_chain_sha256;
    out.commandResultsSha256 = cr.command_results_sha256;
    out.audioEventsSha256    = cr.audio_events_sha256;
    out.referencePcmSha256   = cr.reference_pcm_sha256;
    out.acceptedCommands     = cr.accepted_commands;
    out.rejectedCommands     = cr.rejected_commands;
    return out;
}

// =============================================================================
// 2. Crash Recovery (tail.log WAL + record.jsonl + last.ses/start.ses)
// =============================================================================
RecoveredV3 recoverV3(const std::string& dir,
                      std::shared_ptr<PluginV3> plugin,
                      const std::vector<uint8_t>& configBytes,
                      const std::vector<uint8_t>& dataPackBytes) {
    const std::string recPath = (std::filesystem::path(dir) / "record.jsonl").string();
    const std::string whole   = Tail::whole(recPath);

    RecoveredV3 out;
    struct RecStep {
        uint64_t      seq      = 0u;
        uint64_t      wantHash = 0u;
        AeHostSpeedV3 speed    = ae_host_speed_v3_make(1u, 1u);
    };
    struct RecPaused {
        uint64_t             seq = 0u;
        AeInputEventV3       ev{};
        std::vector<uint8_t> pl;
    };
    struct RecInputs {
        std::vector<AeInputEventV3> evs;
        std::vector<uint8_t>        pl;
    };
    struct RecCheckpoint {
        uint64_t seq  = 0u;
        uint64_t tick = 0u;
        uint64_t hash = 0u;
    };

    std::map<uint64_t, RecStep>                  steps;
    std::map<uint64_t, std::vector<RecPaused>>   pausedByTick;
    std::map<uint64_t, RecInputs>                inputsByTick;
    std::vector<RecCheckpoint>                   checkpoints;

    uint64_t lastCommittedTick = 0u;
    bool     hasAnyCommitted   = false;
    int      row = 0;
    std::string_view all = whole;

    while (!all.empty()) {
        const auto nl = all.find('\n');
        if (nl == std::string_view::npos) {
            if (row == 0) throw SessionError("RECORD_NOT", "Not a valid record.jsonl", recPath, 1);
            // Torn trailing suffix without terminating newline -> cut status.
            out.cut = true;
            break;
        }
        std::string_view line = all.substr(0u, nl);
        if (!line.empty() && line.back() == '\r') line.remove_suffix(1u);
        all.remove_prefix(nl + 1u);
        ++row;
        if (line.empty()) {
            throw SessionError("RECORD_DAMAGED", "Unexpected empty line in record.jsonl", recPath, row);
        }
        if (line.front() != '{' || line.back() != '}') {
            throw SessionError("RECORD_DAMAGED", "Malformed JSON line in record.jsonl", recPath, row);
        }

        if (row == 1) {
            std::string fmt;
            if (!extractJsonString(line, "format", fmt) || fmt != "reify-session-v3") {
                throw SessionError("RECORD_NOT", "Unexpected record format", recPath, 1);
            }
            continue;
        }

        std::string op;
        if (!extractJsonString(line, "op", op)) {
            throw SessionError("RECORD_DAMAGED", "Missing required 'op' field in record.jsonl", recPath, row);
        }
        if (op == "end") {
            std::string phase;
            if (!extractJsonString(line, "phase", phase) || phase.empty()) {
                throw SessionError("RECORD_DAMAGED", "Malformed 'end' row in record.jsonl", recPath, row);
            }
            out.closed = true;
            continue;
        }

        uint64_t tick = 0u;
        if (!extractJsonU64(line, "tick", tick)) {
            throw SessionError("RECORD_DAMAGED",
                               "Missing required 'tick' field for op '" + op + "'", recPath, row);
        }

        const uint64_t seq = static_cast<uint64_t>(row);
        if (op == "step") {
            std::string hashHex;
            uint64_t wantHash = 0u;
            uint64_t snum = 0u, sden = 0u;
            if (!extractJsonString(line, "hash", hashHex) || !parseStrictHexU64(hashHex, wantHash)) {
                throw SessionError("RECORD_DAMAGED", "Malformed or missing step hash in record.jsonl", recPath, row);
            }
            if (!extractJsonU64(line, "speed_num", snum) || !extractJsonU64(line, "speed_den", sden) ||
                snum > std::numeric_limits<uint32_t>::max() || sden > std::numeric_limits<uint32_t>::max()) {
                throw SessionError("RECORD_DAMAGED", "Malformed or missing step speed in record.jsonl", recPath, row);
            }
            const auto spErr = ae::core::validateHostSpeedV3(
                static_cast<uint32_t>(snum), static_cast<uint32_t>(sden));
            if (!spErr.ok || snum == 0u) {
                throw SessionError("RECORD_DAMAGED", "Invalid step speed in record.jsonl: " + spErr.message, recPath, row);
            }
            if (steps.count(tick) != 0u) {
                throw SessionError("RECORD_DAMAGED",
                                   "Duplicate step row for tick " + std::to_string(tick), recPath, row);
            }
            if (hasAnyCommitted && tick != lastCommittedTick + 1u) {
                throw SessionError("RECORD_DAMAGED",
                                   "Non-contiguous step tick " + std::to_string(tick) +
                                       " after " + std::to_string(lastCommittedTick),
                                   recPath, row);
            }
            RecStep rs;
            rs.seq      = seq;
            rs.wantHash = wantHash;
            rs.speed    = ae_host_speed_v3_make(static_cast<uint32_t>(snum), static_cast<uint32_t>(sden));
            steps[tick] = rs;
            lastCommittedTick = tick;
            hasAnyCommitted   = true;
        } else if (op == "paused_cmd") {
            std::string evHex, plHex;
            if (!extractJsonString(line, "ev_hex", evHex) || !extractJsonString(line, "pl_hex", plHex)) {
                throw SessionError("RECORD_DAMAGED", "Missing ev_hex/pl_hex in paused_cmd row", recPath, row);
            }
            std::vector<uint8_t> evRaw, plRaw;
            if (!detail::hexDecodeBytes(evHex, evRaw) || evRaw.size() != sizeof(AeInputEventV3) ||
                !detail::hexDecodeBytes(plHex, plRaw)) {
                throw SessionError("RECORD_DAMAGED", "Malformed hex payload in paused_cmd row", recPath, row);
            }
            RecPaused rp;
            rp.seq = seq;
            std::memcpy(&rp.ev, evRaw.data(), sizeof(AeInputEventV3));
            rp.pl = std::move(plRaw);
            pausedByTick[tick].push_back(std::move(rp));
        } else if (op == "inputs") {
            std::string evsHex, plHex;
            if (!extractJsonString(line, "evs_hex", evsHex) || !extractJsonString(line, "pl_hex", plHex)) {
                throw SessionError("RECORD_DAMAGED", "Missing evs_hex/pl_hex in inputs row", recPath, row);
            }
            std::vector<uint8_t> evsRaw, plRaw;
            if (!detail::hexDecodeBytes(evsHex, evsRaw) || evsRaw.empty() ||
                (evsRaw.size() % sizeof(AeInputEventV3)) != 0u ||
                !detail::hexDecodeBytes(plHex, plRaw)) {
                throw SessionError("RECORD_DAMAGED", "Malformed hex payload in inputs row", recPath, row);
            }
            auto& dst = inputsByTick[tick];
            constexpr size_t kMaxPayloadBytes = static_cast<size_t>(std::numeric_limits<uint32_t>::max());
            if (plRaw.size() > kMaxPayloadBytes - dst.pl.size()) {
                throw SessionError("RECORD_DAMAGED", "Aggregate inputs payload exceeds uint32 wire limit", recPath, row);
            }
            const uint32_t baseOff = static_cast<uint32_t>(dst.pl.size());
            const size_t n = evsRaw.size() / sizeof(AeInputEventV3);
            std::vector<AeInputEventV3> parsedEvs;
            parsedEvs.reserve(n);
            for (size_t i = 0u; i < n; ++i) {
                AeInputEventV3 ev{};
                std::memcpy(&ev, evsRaw.data() + i * sizeof(AeInputEventV3), sizeof(ev));
                if (ev.payload_len > 0u) {
                    if (ev.payload_offset > plRaw.size() || ev.payload_len > plRaw.size() - ev.payload_offset) {
                        throw SessionError("RECORD_DAMAGED", "Inputs event payload slice out of bounds", recPath, row);
                    }
                    ev.payload_offset += baseOff;
                } else {
                    ev.payload_offset = 0u;
                }
                parsedEvs.push_back(ev);
            }
            dst.pl.insert(dst.pl.end(), plRaw.begin(), plRaw.end());
            dst.evs.insert(dst.evs.end(), parsedEvs.begin(), parsedEvs.end());
        } else if (op == "speed") {
            uint64_t snum = 0u, sden = 0u;
            if (!extractJsonU64(line, "num", snum) || !extractJsonU64(line, "den", sden) ||
                snum > std::numeric_limits<uint32_t>::max() || sden > std::numeric_limits<uint32_t>::max()) {
                throw SessionError("RECORD_DAMAGED", "Malformed speed row in record.jsonl", recPath, row);
            }
            const auto spErr = ae::core::validateHostSpeedV3(
                static_cast<uint32_t>(snum), static_cast<uint32_t>(sden));
            if (!spErr.ok) {
                throw SessionError("RECORD_DAMAGED", "Invalid speed row in record.jsonl: " + spErr.message, recPath, row);
            }
        } else if (op == "checkpoint") {
            std::string hashHex;
            uint64_t cpHash = 0u;
            if (!extractJsonString(line, "hash", hashHex) || !parseStrictHexU64(hashHex, cpHash)) {
                throw SessionError("RECORD_DAMAGED", "Malformed checkpoint row in record.jsonl", recPath, row);
            }
            checkpoints.push_back(RecCheckpoint{seq, tick, cpHash});
        } else {
            throw SessionError("RECORD_DAMAGED", "Unknown WAL op '" + op + "' in record.jsonl", recPath, row);
        }
    }

    if (row == 0) {
        throw SessionError("RECORD_NOT", "Empty record.jsonl", recPath, 1);
    }

    SaveV3 base;
    try {
        base = SaveV3::read((std::filesystem::path(dir) / "last.ses").string());
        out.baseUsed = "last.ses";
    } catch (const SessionError& f) {
        if (f.code != "FILE_NOT_FOUND") out.corruptReason = f.what();
        base = SaveV3::read((std::filesystem::path(dir) / "start.ses").string());
        out.baseUsed = "start.ses";
    }

    // Locate the exact WAL record position of the loaded baseline save so post-checkpoint paused
    // mutations (including after the final committed step or before any step) replay exactly once.
    uint64_t checkpointSeq = 0u;
    if (out.baseUsed == "last.ses") {
        bool foundCp = false;
        for (auto it = checkpoints.rbegin(); it != checkpoints.rend(); ++it) {
            if (it->tick == base.tick && it->hash == base.state_hash_64) {
                checkpointSeq = it->seq;
                foundCp = true;
                break;
            }
        }
        if (!foundCp && base.tick > 0u) {
            auto prevStepIt = steps.find(base.tick - 1u);
            if (prevStepIt != steps.end()) {
                checkpointSeq = prevStepIt->second.seq;
            }
        }
    }

    StepperV3 stepper(plugin, base.seed, configBytes, dataPackBytes, &base);
    out.fromTick = base.tick;

    auto replayPausedAtTick = [&](uint64_t t) {
        auto pit = pausedByTick.find(t);
        if (pit == pausedByTick.end()) return;
        for (const auto& rp : pit->second) {
            if (rp.seq <= checkpointSeq) continue;
            AeCommandResultV3 cr{};
            stepper.applyPausedCommand(rp.ev,
                                       rp.pl.empty() ? nullptr : rp.pl.data(),
                                       static_cast<uint32_t>(rp.pl.size()),
                                       cr);
        }
    };

    const uint64_t endTick = hasAnyCommitted ? (lastCommittedTick + 1u) : base.tick;
    if (hasAnyCommitted && endTick < base.tick) {
        throw SessionError("RECORD_DAMAGED",
                           "WAL last committed tick (" + std::to_string(lastCommittedTick) +
                               ") precedes baseline save tick (" + std::to_string(base.tick) + ")",
                           recPath);
    }

    for (uint64_t t = base.tick; t < endTick; ++t) {
        replayPausedAtTick(t);
        auto sit = steps.find(t);
        if (sit == steps.end()) {
            throw SessionError("RECORD_DAMAGED",
                               "Missing intermediate committed step at tick " + std::to_string(t),
                               recPath);
        }
        auto iit = inputsByTick.find(t);
        const std::vector<AeInputEventV3> emptyEvs;
        const std::vector<uint8_t> emptyPl;
        stepper.begin(iit != inputsByTick.end() ? iit->second.evs : emptyEvs,
                      iit != inputsByTick.end() ? iit->second.pl : emptyPl,
                      sit->second.speed);
        CommittedStepV3 c = stepper.commit();
        if (c.summary.state_hash_64 != sit->second.wantHash) {
            throw SessionError("HASH_DIFFERENT",
                               "Recovery hash mismatch at tick " + std::to_string(t) +
                                   ": want=" + detail::hexU64(sit->second.wantHash) +
                                   " got=" + detail::hexU64(c.summary.state_hash_64),
                               recPath);
        }
        ++out.replayedTicks;
    }

    // Replay trailing post-step (or pre-first-step) paused mutations at the final boundary tick.
    replayPausedAtTick(endTick);

    HostCheckpointV3 cp = stepper.saveHostCheckpoint();
    out.save            = std::move(cp.save);
    out.pendingPaused   = std::move(cp.pending_paused);
    auto pendIt = inputsByTick.find(out.save.tick);
    out.pendingInputsCount =
        (pendIt != inputsByTick.end() ? pendIt->second.evs.size() : 0u) +
        out.pendingPaused.size();
    return out;
}

// =============================================================================
// 3. Two-Input Branch Causality Proof (O(1) RAM Lockstep Tick-by-Tick Comparator)
// =============================================================================
BranchCausalityResult proveBranchCausality(std::shared_ptr<PluginV3> plugin,
                                           const TapeV3& tapeA,
                                           const TapeV3& tapeB,
                                           uint64_t divergeTick,
                                           const std::vector<uint8_t>& configBytes,
                                           const std::vector<uint8_t>& dataPackBytes) {
    BranchCausalityResult res;
    if (!plugin) {
        res.reason = "plugin is null";
        return res;
    }

    auto makeView = [](const TapeV3& t) {
        ae::core::CanonicalTapeViewV3 v{};
        v.header        = t.header;
        v.events        = t.events.empty() ? nullptr : t.events.data();
        v.event_count   = t.events.size();
        v.payload_bytes = t.payload_bytes.empty() ? nullptr : t.payload_bytes.data();
        v.payload_size  = t.payload_bytes.size();
        v.is_legacy_v1  = false;
        return v;
    };

    ae::core::CanonicalStepperOptionsV3 opts{};
    opts.extract_step_events = true;
    opts.synth_audio         = true;
    opts.validate_header     = true;

    ae::core::CanonicalTapeStepperV3 stepA;
    ae::core::CanonicalTapeStepperV3 stepB;
    const auto errA = stepA.init(
        plugin->api(), plugin->spec(), makeView(tapeA),
        configBytes.empty() ? nullptr : configBytes.data(), configBytes.size(),
        dataPackBytes.empty() ? nullptr : dataPackBytes.data(), dataPackBytes.size(),
        opts);
    if (!errA.ok) throw SessionError(errA.code, errA.message);

    const auto errB = stepB.init(
        plugin->api(), plugin->spec(), makeView(tapeB),
        configBytes.empty() ? nullptr : configBytes.data(), configBytes.size(),
        dataPackBytes.empty() ? nullptr : dataPackBytes.data(), dataPackBytes.size(),
        opts);
    if (!errB.ok) throw SessionError(errB.code, errB.message);

    const uint64_t planned = std::min(stepA.plannedTicks(), stepB.plannedTicks());
    if (planned <= divergeTick) {
        res.reason = "Not enough ticks to observe divergence after divergeTick";
        return res;
    }

    const uint32_t entCap         = std::max<uint32_t>(1u, plugin->api()->max_entities);
    const uint32_t samplesPerTick = static_cast<uint32_t>(plugin->samplesPerTick());
    AeFrameRecorderV3 textRec     = makeTextCollectorRecorder();
    std::vector<AeEntityObsRecord> entsA(entCap), entsB(entCap);

    res.prefixBitExact = true;
    uint64_t executedTicks = 0u;

    for (uint64_t t = 0u; t < planned; ++t) {
        ae::core::CanonicalStepOutputV3 outA{}, outB{};
        const auto sA = stepA.stepNextTick(outA);
        if (!sA.ok) throw SessionError(sA.code, sA.message);
        const auto sB = stepB.stepNextTick(outB);
        if (!sB.ok) throw SessionError(sB.code, sB.message);
        if (!outA.advanced || !outB.advanced) break;
        ++executedTicks;

        auto extractEnts = [&](const ae::core::CanonicalTapeStepperV3& st,
                               std::vector<AeEntityObsRecord>& dst,
                               const char* branchName) -> bool {
            if (!plugin->api()->extract_entities) {
                dst.clear();
                return true;
            }
            AeEntityObsHeader eh{};
            dst.resize(entCap);
            const int erc = plugin->api()->extract_entities(st.state(), &eh, dst.data(), entCap);
            if (erc != AE_V3_OK) {
                res.ok     = false;
                res.reason = std::string("extract_entities failed on branch ") + branchName +
                             " at tick " + std::to_string(t) + " rc=" + std::to_string(erc);
                return false;
            }
            if (eh.entity_count > entCap) {
                res.ok     = false;
                res.reason = std::string("extract_entities entity_count overflow on branch ") + branchName +
                             " at tick " + std::to_string(t);
                return false;
            }
            dst.resize(eh.entity_count);
            return true;
        };
        if (!extractEnts(stepA, entsA, "A") || !extractEnts(stepB, entsB, "B")) {
            return res;
        }

        TextCollectorCtx tcA{}, tcB{};
        if (plugin->api()->build_frame) {
            const int frcA = plugin->api()->build_frame(stepA.state(), stepA.prevState(), 1.0, &textRec, &tcA);
            if (frcA != AE_V3_OK) {
                res.ok     = false;
                res.reason = "build_frame failed on branch A at tick " + std::to_string(t) +
                             " rc=" + std::to_string(frcA);
                return res;
            }
            const int frcB = plugin->api()->build_frame(stepB.state(), stepB.prevState(), 1.0, &textRec, &tcB);
            if (frcB != AE_V3_OK) {
                res.ok     = false;
                res.reason = "build_frame failed on branch B at tick " + std::to_string(t) +
                             " rc=" + std::to_string(frcB);
                return res;
            }
        }

        if (t < divergeTick) {
            if (std::memcmp(&outA.summary, &outB.summary, sizeof(AeStepSummaryV3)) != 0 ||
                entsA.size() != entsB.size() ||
                tcA.texts != tcB.texts) {
                res.prefixBitExact = false;
                res.reason = "Branches diverged BEFORE divergeTick at tick " + std::to_string(t);
                return res;
            }
            if (!entsA.empty() &&
                std::memcmp(entsA.data(), entsB.data(), entsA.size() * sizeof(AeEntityObsRecord)) != 0) {
                res.prefixBitExact = false;
                res.reason = "Entities diverged BEFORE divergeTick at tick " + std::to_string(t);
                return res;
            }
            const size_t tickFloats = static_cast<size_t>(samplesPerTick) * 2u;
            if (outA.audio_pcm.size() >= tickFloats && outB.audio_pcm.size() >= tickFloats &&
                tickFloats > 0u &&
                std::memcmp(outA.audio_pcm.data(), outB.audio_pcm.data(), tickFloats * sizeof(float)) != 0) {
                res.prefixBitExact = false;
                res.reason = "Audio PCM diverged BEFORE divergeTick";
                return res;
            }
        } else {
            if (res.firstStateDiffTick < 0 && outA.summary.state_hash_64 != outB.summary.state_hash_64) {
                res.firstStateDiffTick = static_cast<int64_t>(t);
            }
            if (res.firstEntityDiffTick < 0) {
                const size_t minEnts = std::min(entsA.size(), entsB.size());
                bool foundDiff = false;
                for (size_t i = 0u; i < minEnts; ++i) {
                    if (std::memcmp(&entsA[i], &entsB[i], sizeof(AeEntityObsRecord)) != 0) {
                        res.firstEntityDiffTick = static_cast<int64_t>(t);
                        res.firstDiffEntityId   = (entsA[i].entity_id != 0u) ? entsA[i].entity_id : entsB[i].entity_id;
                        foundDiff = true;
                        break;
                    }
                }
                if (!foundDiff && entsA.size() != entsB.size()) {
                    res.firstEntityDiffTick = static_cast<int64_t>(t);
                    res.firstDiffEntityId   = (entsA.size() > entsB.size())
                        ? entsA[minEnts].entity_id
                        : entsB[minEnts].entity_id;
                }
            }
            if (res.firstUiTextDiffTick < 0 && tcA.texts != tcB.texts) {
                res.firstUiTextDiffTick = static_cast<int64_t>(t);
                const size_t m = std::min(tcA.texts.size(), tcB.texts.size());
                bool foundUiDiff = false;
                for (size_t i = 0u; i < m; ++i) {
                    if (tcA.texts[i] != tcB.texts[i]) {
                        res.uiTextA = tcA.texts[i];
                        res.uiTextB = tcB.texts[i];
                        foundUiDiff = true;
                        break;
                    }
                }
                if (!foundUiDiff && tcA.texts.size() != tcB.texts.size()) {
                    res.uiTextA = (tcA.texts.size() > m) ? tcA.texts[m] : "<missing>";
                    res.uiTextB = (tcB.texts.size() > m) ? tcB.texts[m] : "<missing>";
                }
            }
            if (res.firstAudioDiffSample < 0) {
                const size_t minFrames = std::min(outA.audio_pcm.size(), outB.audio_pcm.size()) / 2u;
                for (size_t f = 0u; f < minFrames; ++f) {
                    if (outA.audio_pcm[f * 2u] != outB.audio_pcm[f * 2u] ||
                        outA.audio_pcm[f * 2u + 1u] != outB.audio_pcm[f * 2u + 1u]) {
                        const uint64_t absFrame = t * static_cast<uint64_t>(samplesPerTick) + f;
                        res.firstAudioDiffSample = static_cast<int64_t>(absFrame);
                        res.firstAudioDiffTick   = static_cast<int64_t>(absFrame / samplesPerTick);
                        break;
                    }
                }
            }
        }
    }

    if (executedTicks <= divergeTick) {
        res.reason = "Not enough ticks to observe divergence after divergeTick";
        return res;
    }

    if (res.firstStateDiffTick < 0)  res.reason += "no_state_diff;";
    if (res.firstEntityDiffTick < 0) res.reason += "no_entity_diff;";
    if (res.firstUiTextDiffTick < 0) res.reason += "no_ui_text_diff;";
    if (res.firstAudioDiffSample < 0) res.reason += "no_audio_pcm_diff;";

    res.ok = res.prefixBitExact &&
             res.firstStateDiffTick >= 0 &&
             res.firstEntityDiffTick >= 0 &&
             res.firstUiTextDiffTick >= 0 &&
             res.firstAudioDiffSample >= 0;
    return res;
}

} // namespace ae::session
