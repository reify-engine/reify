// engine/modules/verify/src/verify/obligations_verifier.cpp
// Future-Distinction Save-Pair Hyperproperty Verifier (`reify obligations`).
// Zero value scoring: deterministic `keep` / `separate` verification + 4-run cross-version check +
// exact integer-ratio Deterministic Greedy Set-Cover with lexicographical tie-breaking.

#include "ae/verify/obligations_verifier.hpp"
#include "ae/verify/deadline_analyzer.hpp"

#include "ae/core/canonical_timeline.hpp"
#include "ae/core/hash.hpp"
#include "ae/sha256.hpp"

#include <algorithm>
#include <cstring>
#include <map>
#include <set>
#include <stdexcept>
#include <utility>

namespace ae::verify {

namespace {

constexpr size_t kMaxWitnessHex = 16u;

std::string bytesToHex(const uint8_t* data, size_t len) {
    static constexpr char kHex[] = "0123456789abcdef";
    std::string out;
    out.reserve(2u + len * 2u);
    out += "0x";
    for (size_t i = 0u; i < len; ++i) {
        out.push_back(kHex[data[i] >> 4]);
        out.push_back(kHex[data[i] & 0x0Fu]);
    }
    return out;
}

std::vector<uint8_t> hexToBytes(const std::string& s) {
    size_t pos = 0u;
    if (s.size() >= 2u && s[0] == '0' && (s[1] == 'x' || s[1] == 'X')) pos = 2u;
    const size_t digits = s.size() - pos;
    if ((digits % 2u) != 0u) {
        throw std::runtime_error("obligations: hex string must have even number of nibbles: " + s);
    }
    auto nibble = [&](char c) -> uint8_t {
        if (c >= '0' && c <= '9') return static_cast<uint8_t>(c - '0');
        if (c >= 'a' && c <= 'f') return static_cast<uint8_t>(10 + (c - 'a'));
        if (c >= 'A' && c <= 'F') return static_cast<uint8_t>(10 + (c - 'A'));
        throw std::runtime_error("obligations: invalid hex character in: " + s);
    };
    std::vector<uint8_t> out;
    out.reserve(digits / 2u);
    for (size_t i = pos; i < s.size(); i += 2u) {
        out.push_back(static_cast<uint8_t>((nibble(s[i]) << 4) | nibble(s[i + 1u])));
    }
    return out;
}

void appendLe32(std::vector<uint8_t>& dst, uint32_t v) {
    dst.push_back(static_cast<uint8_t>(v & 0xFFu));
    dst.push_back(static_cast<uint8_t>((v >> 8) & 0xFFu));
    dst.push_back(static_cast<uint8_t>((v >> 16) & 0xFFu));
    dst.push_back(static_cast<uint8_t>((v >> 24) & 0xFFu));
}

void appendBytes(std::vector<uint8_t>& dst, const void* src, size_t len) {
    const auto* p = static_cast<const uint8_t*>(src);
    dst.insert(dst.end(), p, p + len);
}

// Canonical byte collector for build_frame
struct ObligationFrameCollector {
    std::vector<uint8_t> bytes;
    void reset() { bytes.clear(); }

    static int onCamera(void* ctx, const AeFrameCameraV3* cam) {
        if (!ctx || !cam) return AE_V3_ERR_INVALID_ARG;
        auto* c = static_cast<ObligationFrameCollector*>(ctx);
        appendLe32(c->bytes, 1u);
        appendBytes(c->bytes, cam, sizeof(*cam));
        return AE_V3_OK;
    }
    static int onInst3D(void* ctx, const AeFrameInstance3DV3* inst) {
        if (!ctx || !inst) return AE_V3_ERR_INVALID_ARG;
        auto* c = static_cast<ObligationFrameCollector*>(ctx);
        appendLe32(c->bytes, 2u);
        appendBytes(c->bytes, inst, sizeof(*inst));
        return AE_V3_OK;
    }
    static int onLight(void* ctx, const AeFrameLightV3* l) {
        if (!ctx || !l) return AE_V3_ERR_INVALID_ARG;
        auto* c = static_cast<ObligationFrameCollector*>(ctx);
        appendLe32(c->bytes, 3u);
        appendBytes(c->bytes, l, sizeof(*l));
        return AE_V3_OK;
    }
    static int onRect2D(void* ctx, const AeFrame2DRectV3* r) {
        if (!ctx || !r) return AE_V3_ERR_INVALID_ARG;
        auto* c = static_cast<ObligationFrameCollector*>(ctx);
        appendLe32(c->bytes, 4u);
        appendBytes(c->bytes, r, sizeof(*r));
        return AE_V3_OK;
    }
    static int onImage2D(void* ctx, const AeFrame2DImageV3* img) {
        if (!ctx || !img) return AE_V3_ERR_INVALID_ARG;
        auto* c = static_cast<ObligationFrameCollector*>(ctx);
        appendLe32(c->bytes, 5u);
        appendBytes(c->bytes, img, sizeof(*img));
        return AE_V3_OK;
    }
    static int onText2D(void* ctx, const AeFrame2DTextV3* txt, const char* utf8) {
        if (!ctx || !txt) return AE_V3_ERR_INVALID_ARG;
        auto* c = static_cast<ObligationFrameCollector*>(ctx);
        appendLe32(c->bytes, 6u);
        appendBytes(c->bytes, txt, sizeof(*txt));
        if (utf8 && txt->text_byte_len > 0u) appendBytes(c->bytes, utf8, txt->text_byte_len);
        return AE_V3_OK;
    }
    static int onAudio(void* ctx, const AeAudioEventV3* ev) {
        if (!ctx || !ev) return AE_V3_ERR_INVALID_ARG;
        auto* c = static_cast<ObligationFrameCollector*>(ctx);
        appendLe32(c->bytes, 7u);
        appendBytes(c->bytes, ev, sizeof(*ev));
        return AE_V3_OK;
    }

    AeFrameRecorderV3 makeRecorder() const {
        AeFrameRecorderV3 rec{};
        rec.recorder_version = AE_FRAME_RECORDER_V3_VER;
        rec.struct_size      = sizeof(AeFrameRecorderV3);
        rec.layout_hash      = ae_abi_v3_compute_layout_hash();
        rec.set_camera       = &onCamera;
        rec.push_instance_3d = &onInst3D;
        rec.push_light       = &onLight;
        rec.push_2d_rect     = &onRect2D;
        rec.push_2d_image    = &onImage2D;
        rec.push_2d_text_utf8 = &onText2D;
        rec.push_audio_event = &onAudio;
        return rec;
    }
};

DivergenceWitness findFirstChannelMapDiff(
    const std::map<ProjectionChannelKind, std::vector<std::vector<uint8_t>>>& map_a,
    const std::map<ProjectionChannelKind, std::vector<std::vector<uint8_t>>>& map_b) {
    DivergenceWitness best{};

    // Collect union of channel keys in deterministic enum order.
    std::set<ProjectionChannelKind> keys;
    for (const auto& [k, _] : map_a) keys.insert(k);
    for (const auto& [k, _] : map_b) keys.insert(k);

    for (ProjectionChannelKind ch : keys) {
        const auto ita = map_a.find(ch);
        const auto itb = map_b.find(ch);
        static const std::vector<std::vector<uint8_t>> kEmpty;
        const auto& sa = (ita != map_a.end()) ? ita->second : kEmpty;
        const auto& sb = (itb != map_b.end()) ? itb->second : kEmpty;
        const size_t n = std::max(sa.size(), sb.size());

        for (size_t t = 0u; t < n; ++t) {
            const bool has_a = (t < sa.size());
            const bool has_b = (t < sb.size());
            bool diff = false;
            size_t off = 0u;

            if (!has_a || !has_b) {
                diff = true;
                off = 0u;
            } else {
                const auto& ba = sa[t];
                const auto& bb = sb[t];
                const size_t m = std::min(ba.size(), bb.size());
                while (off < m && ba[off] == bb[off]) ++off;
                if (off < m || ba.size() != bb.size()) diff = true;
            }

            if (diff) {
                const uint64_t tick_u64 = static_cast<uint64_t>(t);
                const bool earlier = !best.found ||
                                     (tick_u64 < best.tick) ||
                                     (tick_u64 == best.tick && static_cast<uint8_t>(ch) < static_cast<uint8_t>(best.channel));
                if (earlier) {
                    best.found       = true;
                    best.channel     = ch;
                    best.tick        = tick_u64;
                    best.byte_offset = static_cast<uint64_t>(off);
                    if (has_a) {
                        best.digest_a = Sha256::hex(sa[t].data(), sa[t].size());
                        if (off < sa[t].size()) {
                            const size_t take = std::min(kMaxWitnessHex, sa[t].size() - off);
                            best.hex_a = bytesToHex(sa[t].data() + off, take);
                        } else {
                            best.hex_a = "0x";
                        }
                    } else {
                        best.digest_a = Sha256::hex(nullptr, 0u);
                        best.hex_a = "0x";
                    }
                    if (has_b) {
                        best.digest_b = Sha256::hex(sb[t].data(), sb[t].size());
                        if (off < sb[t].size()) {
                            const size_t take = std::min(kMaxWitnessHex, sb[t].size() - off);
                            best.hex_b = bytesToHex(sb[t].data() + off, take);
                        } else {
                            best.hex_b = "0x";
                        }
                    } else {
                        best.digest_b = Sha256::hex(nullptr, 0u);
                        best.hex_b = "0x";
                    }
                }
                break; // First differing tick on this channel found
            }
        }
    }

    return best;
}

std::vector<uint8_t> captureStateMasked(const AlignedStateBuffer& state,
                                        const std::vector<ObligationByteRange>& mask) {
    if (mask.empty()) {
        return std::vector<uint8_t>(state.data(), state.data() + state.size());
    }
    std::vector<uint8_t> out;
    for (const auto& r : mask) {
        if (r.offset >= state.size() || r.length == 0u) continue;
        const size_t len = std::min<size_t>(r.length, state.size() - r.offset);
        appendBytes(out, state.data() + r.offset, len);
    }
    return out;
}

struct ObservationOverflowError : public std::runtime_error {
    using std::runtime_error::runtime_error;
};

std::vector<uint8_t> capturePublicView(const GamePlugin& plugin,
                                       const AlignedStateBuffer& state,
                                       const AeStepSummaryV3* summary) {
    std::vector<uint8_t> out;
    const AeGameV3* api = plugin.v3Api();
    const AeGameSpecV3& spec = plugin.v3Spec();

    if (summary) {
        appendLe32(out, summary->exec_state);
        appendLe32(out, summary->outcome_id);
        appendLe32(out, summary->entity_count);
    }

    if (api && api->extract_entities) {
        constexpr uint32_t kMaxObsEntities = 4096u;
        AeEntityObsHeader hdr{};
        const uint32_t cap = std::min<uint32_t>(spec.max_entities ? spec.max_entities : 64u, kMaxObsEntities);
        if (summary && summary->entity_count > cap) {
            throw ObservationOverflowError(
                "OBSERVATION_OVERFLOW: summary entity_count (" + std::to_string(summary->entity_count) +
                ") exceeds observation cap (" + std::to_string(cap) + ")");
        }
        std::vector<AeEntityObsRecord> recs(cap);
        const int rc = plugin.extractEntitiesV3(state.data(), &hdr, recs.data(), cap);
        if (rc == AE_V3_ERR_BUFFER_TOO_SMALL || rc == AE_V3_ERR_TRUNCATION ||
            (rc == AE_V3_OK && hdr.entity_count > cap)) {
            throw ObservationOverflowError(
                "OBSERVATION_OVERFLOW: extract_entities overflowed observation buffer (rc=" +
                std::to_string(rc) + ", entity_count=" +
                std::to_string(hdr.entity_count) + ", cap=" + std::to_string(cap) + ")");
        }
        if (rc != AE_V3_OK) {
            throw std::runtime_error(
                "extract_entities failed during obligation capture (rc=" + std::to_string(rc) + ")");
        }
        {
            // Invariant: NEVER leak the unmasked global debug `state_hash_64` (offset 12+56=68) into PublicView.
            // PublicView projects ONLY public-visible channels; masked state bytes are compared on StateMask.
            hdr.state_hash_64 = 0ULL;
            appendBytes(out, &hdr, sizeof(hdr));
            if (hdr.entity_count > 0u) {
                appendBytes(out, recs.data(), static_cast<size_t>(hdr.entity_count) * sizeof(AeEntityObsRecord));
            }
        }
    }

    if (api && api->extract_step_events) {
        constexpr uint32_t kMaxObsContacts = 64u;
        constexpr uint32_t kMaxObsAudio    = 64u;
        const uint32_t hud_cap = std::max<uint32_t>(spec.max_hud_slots, 16u);
        uint32_t hud_n = hud_cap;
        uint32_t cnt_n = kMaxObsContacts;
        uint32_t aud_n = kMaxObsAudio;
        std::vector<AeHudSlotV2> hud(hud_n);
        std::vector<AeContactEventV2> contacts(cnt_n);
        std::vector<AeAudioEventV3> audio(aud_n);
        const int rc = api->extract_step_events(
            state.data(),
            hud.data(), &hud_n,
            contacts.data(), &cnt_n,
            audio.data(), &aud_n);
        if (rc == AE_V3_ERR_BUFFER_TOO_SMALL || rc == AE_V3_ERR_TRUNCATION ||
            hud_n > hud_cap || cnt_n > kMaxObsContacts || aud_n > kMaxObsAudio) {
            throw ObservationOverflowError(
                "OBSERVATION_OVERFLOW: extract_step_events exceeded observation capacity (rc=" +
                std::to_string(rc) + ", hud=" +
                std::to_string(hud_n) + "/" + std::to_string(hud_cap) +
                ", contacts=" + std::to_string(cnt_n) + "/" + std::to_string(kMaxObsContacts) +
                ", audio=" + std::to_string(aud_n) + "/" + std::to_string(kMaxObsAudio) + ")");
        }
        if (rc != AE_V3_OK) {
            throw std::runtime_error(
                "extract_step_events failed during obligation capture (rc=" + std::to_string(rc) + ")");
        }
        {
            appendLe32(out, hud_n);
            if (hud_n > 0u) appendBytes(out, hud.data(), static_cast<size_t>(hud_n) * sizeof(AeHudSlotV2));
            appendLe32(out, cnt_n);
            if (cnt_n > 0u) appendBytes(out, contacts.data(), static_cast<size_t>(cnt_n) * sizeof(AeContactEventV2));
            appendLe32(out, aud_n);
            if (aud_n > 0u) appendBytes(out, audio.data(), static_cast<size_t>(aud_n) * sizeof(AeAudioEventV3));
        }
    }

    return out;
}

void captureTickChannels(const GamePlugin& plugin,
                         const AlignedStateBuffer& state,
                         const AlignedStateBuffer& prev_state,
                         const AeStepSummaryV3* summary,
                         uint64_t sample_cursor,
                         const std::vector<ProjectionChannelKind>& channels,
                         const std::vector<ObligationByteRange>& state_mask,
                         std::map<ProjectionChannelKind, std::vector<std::vector<uint8_t>>>& dst) {
    const AeGameV3* api = plugin.v3Api();
    const uint32_t sample_hz = plugin.sampleHz();
    const uint64_t spt       = plugin.samplesPerTick();

    for (ProjectionChannelKind ch : channels) {
        switch (ch) {
            case ProjectionChannelKind::StateMask: {
                dst[ch].push_back(captureStateMasked(state, state_mask));
                break;
            }
            case ProjectionChannelKind::FrameDraw: {
                ObligationFrameCollector col;
                AeFrameRecorderV3 rec = col.makeRecorder();
                const int rc = plugin.buildFrameV3(state.data(), prev_state.data(), 1.0, &rec, &col);
                if (rc != AE_V3_OK) {
                    throw std::runtime_error("obligations: buildFrameV3 failed with code " + std::to_string(rc));
                }
                dst[ch].push_back(std::move(col.bytes));
                break;
            }
            case ProjectionChannelKind::AudioPcm: {
                std::vector<uint8_t> pcm_bytes;
                if (api && api->synth_audio_block && spt > 0ULL) {
                    std::vector<float> buf(static_cast<size_t>(spt) * 2u, 0.0f);
                    const int rc = api->synth_audio_block(
                        state.data(), sample_cursor, static_cast<uint32_t>(spt), sample_hz, buf.data());
                    if (rc != AE_V3_OK) {
                        throw std::runtime_error("obligations: synth_audio_block failed with code " + std::to_string(rc));
                    }
                    pcm_bytes.resize(buf.size() * sizeof(float));
                    std::memcpy(pcm_bytes.data(), buf.data(), pcm_bytes.size());
                }
                dst[ch].push_back(std::move(pcm_bytes));
                break;
            }
            case ProjectionChannelKind::PublicView: {
                dst[ch].push_back(capturePublicView(plugin, state, summary));
                break;
            }
            case ProjectionChannelKind::Outcome: {
                std::vector<uint8_t> ob;
                if (summary) {
                    appendLe32(ob, summary->exec_state);
                    appendLe32(ob, summary->outcome_id);
                } else {
                    appendLe32(ob, 0u);
                    appendLe32(ob, 0u);
                }
                dst[ch].push_back(std::move(ob));
                break;
            }
        }
    }
}

bool initCanonicalTapeSpeed(const AeInputTapeHeaderV3& hdr,
                            AeHostSpeedV3& out_speed,
                            std::string& out_error) {
    if (hdr.speed_den == 0u && hdr.speed_num == 0u) {
        out_speed = ae_host_speed_v3_make(1u, 1u);
        return true;
    }
    const auto serr = ae::core::validateHostSpeedV3(hdr.speed_num, hdr.speed_den, &out_speed);
    if (!serr.ok) {
        out_error = "invalid tape header speed: " + serr.formatted();
        return false;
    }
    return true;
}

struct TapeHeaderCheckResult {
    bool        ok = true;
    std::string error_code;
    std::string error_message;

    static TapeHeaderCheckResult pass() { return TapeHeaderCheckResult{}; }
    static TapeHeaderCheckResult fail(std::string code, std::string msg) {
        return TapeHeaderCheckResult{false, std::move(code), std::move(msg)};
    }
};

uint64_t computeGameIdHash(const char* raw_id, size_t max_len) noexcept {
    if (!raw_id) return 0ULL;
    const size_t n = strnlen(raw_id, max_len);
    return (n == 0u) ? 0ULL : ae::core::xxh3_64(raw_id, n, 0ULL);
}

TapeHeaderCheckResult validateTapeHeaderForPlugin(const GamePlugin& plugin,
                                                  const InputTapeV3Data& tape,
                                                  uint64_t actual_cfg_hash,
                                                  uint64_t actual_dp_hash,
                                                  const char* label) {
    const auto& hdr  = tape.header;
    const auto& spec = plugin.v3Spec();
    const bool has_magic =
        (hdr.magic[0] != 0 || hdr.magic[1] != 0 || hdr.magic[2] != 0 || hdr.magic[3] != 0);
    if (has_magic && std::memcmp(hdr.magic, "AEI3", 4u) != 0) {
        return TapeHeaderCheckResult::fail(
            "INVALID_TAPE_HEADER",
            std::string(label) + ": invalid tape magic (expected AEI3)");
    }
    if (hdr.version != 0u && hdr.version != 3u) {
        return TapeHeaderCheckResult::fail(
            "INVALID_TAPE_HEADER",
            std::string(label) + ": unsupported tape version " + std::to_string(hdr.version));
    }

    const bool is_v3_container = (!tape.is_legacy_v1) && (has_magic || hdr.version == 3u);

    if (is_v3_container && hdr.layout_hash != 0ULL &&
        hdr.layout_hash != ae_abi_v3_compute_layout_hash()) {
        return TapeHeaderCheckResult::fail(
            "ABI_VERSION_MISMATCH",
            std::string(label) + ": tape layout_hash (" + ae::hexU64(hdr.layout_hash) +
                ") mismatches ABI v3 layout_hash (" + ae::hexU64(ae_abi_v3_compute_layout_hash()) + ")");
    }
    if (!tape.is_legacy_v1 && hdr._pad0 != 0u) {
        return TapeHeaderCheckResult::fail(
            "NONZERO_BASE_TICK_UNSUPPORTED",
            std::string(label) + ": resumed WAL tail tape with non-zero base_tick (" +
                std::to_string(hdr._pad0) + ") cannot be replayed from tick 0");
    }

    ae::core::RationalClockInfo clk{};
    if (const auto clk_err = ae::core::validateRationalClock(spec.clock, &clk); !clk_err.ok) {
        return TapeHeaderCheckResult::fail(
            clk_err.code.empty() ? "CLOCK_INVALID" : clk_err.code,
            std::string(label) + ": " + clk_err.formatted());
    }
    if ((is_v3_container && hdr.tick_hz == 0u) ||
        (hdr.tick_hz != 0u && hdr.tick_hz != clk.tick_hz)) {
        return TapeHeaderCheckResult::fail(
            "TICK_HZ_MISMATCH",
            std::string(label) + ": tape tick_hz (" + std::to_string(hdr.tick_hz) +
                ") mismatches plugin tick_hz (" + std::to_string(clk.tick_hz) + ")");
    }

    if (std::memchr(spec.game_id, '\0', sizeof(spec.game_id)) == nullptr) {
        return TapeHeaderCheckResult::fail(
            "GAME_ID_MISMATCH",
            std::string(label) + ": plugin game_id is not NUL-terminated within 23 bytes");
    }
    if (is_v3_container && std::memchr(hdr.game_id, '\0', sizeof(hdr.game_id)) == nullptr) {
        return TapeHeaderCheckResult::fail(
            "GAME_ID_MISMATCH",
            std::string(label) + ": tape game_id is not NUL-terminated within 23 bytes");
    }
    if (hdr.game_id[0] != '\0') {
        const uint64_t tape_gid_hash = computeGameIdHash(hdr.game_id, sizeof(hdr.game_id));
        const uint64_t spec_gid_hash = computeGameIdHash(spec.game_id, sizeof(spec.game_id));
        if (spec.game_id[0] != '\0' &&
            (tape_gid_hash != spec_gid_hash ||
             std::strncmp(hdr.game_id, spec.game_id, sizeof(hdr.game_id)) != 0)) {
            return TapeHeaderCheckResult::fail(
                "GAME_ID_MISMATCH",
                std::string(label) + ": tape game_id mismatches plugin game_id");
        }
    }

    // Enforce strict config_hash and data_pack_hash parity for V3 traces (matching CanonicalTapeStepperV3).
    // For real AEI3 containers, reject whenever either the tape header or caller supplies a non-zero hash
    // that does not match. For default-constructed unsupplied idle tapes (!is_v3_container), only reject if
    // the synthetic header explicitly carries a mismatched non-zero hash.
    if (is_v3_container) {
        if ((hdr.config_xxh3_64 != 0ULL || actual_cfg_hash != 0ULL) &&
            hdr.config_xxh3_64 != actual_cfg_hash) {
            return TapeHeaderCheckResult::fail(
                "CONFIG_HASH_MISMATCH",
                std::string(label) + ": tape config_xxh3_64 (" + ae::hexU64(hdr.config_xxh3_64) +
                    ") does not match provided config hash (" + ae::hexU64(actual_cfg_hash) + ")");
        }
        if ((hdr.data_pack_xxh3_64 != 0ULL || actual_dp_hash != 0ULL) &&
            hdr.data_pack_xxh3_64 != actual_dp_hash) {
            return TapeHeaderCheckResult::fail(
                "DATAPACK_HASH_MISMATCH",
                std::string(label) + ": tape data_pack_xxh3_64 (" + ae::hexU64(hdr.data_pack_xxh3_64) +
                    ") does not match provided data_pack hash (" + ae::hexU64(actual_dp_hash) + ")");
        }
    } else if (!tape.is_legacy_v1) {
        if (hdr.config_xxh3_64 != 0ULL && hdr.config_xxh3_64 != actual_cfg_hash) {
            return TapeHeaderCheckResult::fail(
                "CONFIG_HASH_MISMATCH",
                std::string(label) + ": tape config_xxh3_64 (" + ae::hexU64(hdr.config_xxh3_64) +
                    ") does not match provided config hash (" + ae::hexU64(actual_cfg_hash) + ")");
        }
        if (hdr.data_pack_xxh3_64 != 0ULL && hdr.data_pack_xxh3_64 != actual_dp_hash) {
            return TapeHeaderCheckResult::fail(
                "DATAPACK_HASH_MISMATCH",
                std::string(label) + ": tape data_pack_xxh3_64 (" + ae::hexU64(hdr.data_pack_xxh3_64) +
                    ") does not match provided data_pack hash (" + ae::hexU64(actual_dp_hash) + ")");
        }
    }

    if (hdr.event_count != 0u && hdr.event_count != static_cast<uint32_t>(tape.events.size())) {
        return TapeHeaderCheckResult::fail(
            "INVALID_TAPE_HEADER",
            std::string(label) + ": tape header event_count mismatch");
    }
    if (hdr.payload_bytes != 0u && hdr.payload_bytes != static_cast<uint32_t>(tape.payload_bytes.size())) {
        return TapeHeaderCheckResult::fail(
            "INVALID_TAPE_HEADER",
            std::string(label) + ": tape header payload_bytes mismatch");
    }

    // Validate event payload bounds and tick bounds against declared tick_count (matching planReplay).
    for (const auto& ev : tape.events) {
        if (ev.payload_len > 0u) {
            const uint64_t end =
                static_cast<uint64_t>(ev.payload_offset) + static_cast<uint64_t>(ev.payload_len);
            if (end > static_cast<uint64_t>(tape.payload_bytes.size())) {
                return TapeHeaderCheckResult::fail(
                    "TAPE_DAMAGED",
                    std::string(label) + ": event payload slice out of bounds");
            }
        }
        if (is_v3_container || hdr.tick_count > 0u) {
            const bool is_host_speed =
                (ev.source == ae::core::kTapeSourceHostControl &&
                 ev.action == ae::core::kTapeHostActionSpeed);
            const bool is_paused_cmd = ((ev.flags & ae::core::kTapeFlagWhilePaused) != 0u);
            if (ev.tick > hdr.tick_count) {
                return TapeHeaderCheckResult::fail(
                    "TAPE_DAMAGED",
                    std::string(label) + ": event tick (" + std::to_string(ev.tick) +
                        ") exceeds tape tick_count (" + std::to_string(hdr.tick_count) + ")");
            }
            if (ev.tick == hdr.tick_count && !is_host_speed && !is_paused_cmd) {
                return TapeHeaderCheckResult::fail(
                    "TAPE_DAMAGED",
                    std::string(label) + ": ordinary input event at terminal tick boundary " +
                        std::to_string(ev.tick) + " cannot execute");
            }
        }
    }

    AeHostSpeedV3 spd{};
    std::string spd_err;
    if (!initCanonicalTapeSpeed(hdr, spd, spd_err)) {
        return TapeHeaderCheckResult::fail("CLOCK_INVALID", std::move(spd_err));
    }
    return TapeHeaderCheckResult::pass();
}

TapeHeaderCheckResult validatePairTraceConsistency(const InputTapeV3Data& tape_a,
                                                   const InputTapeV3Data& tape_b) {
    if (!tape_a.is_legacy_v1 && !tape_b.is_legacy_v1) {
        if (tape_a.header.config_xxh3_64 != tape_b.header.config_xxh3_64) {
            return TapeHeaderCheckResult::fail(
                "CONFIG_HASH_MISMATCH",
                "history_a config_xxh3_64 (" + ae::hexU64(tape_a.header.config_xxh3_64) +
                    ") differs from history_b config_xxh3_64 (" + ae::hexU64(tape_b.header.config_xxh3_64) + ")");
        }
        if (tape_a.header.data_pack_xxh3_64 != tape_b.header.data_pack_xxh3_64) {
            return TapeHeaderCheckResult::fail(
                "DATAPACK_HASH_MISMATCH",
                "history_a data_pack_xxh3_64 (" + ae::hexU64(tape_a.header.data_pack_xxh3_64) +
                    ") differs from history_b data_pack_xxh3_64 (" + ae::hexU64(tape_b.header.data_pack_xxh3_64) + ")");
        }
    }
    if (tape_a.header.tick_hz != 0u && tape_b.header.tick_hz != 0u &&
        tape_a.header.tick_hz != tape_b.header.tick_hz) {
        return TapeHeaderCheckResult::fail(
            "TICK_HZ_MISMATCH",
            "history_a tick_hz (" + std::to_string(tape_a.header.tick_hz) +
                ") differs from history_b tick_hz (" + std::to_string(tape_b.header.tick_hz) + ")");
    }
    if (tape_a.header.game_id[0] != '\0' && tape_b.header.game_id[0] != '\0') {
        const uint64_t ga = computeGameIdHash(tape_a.header.game_id, sizeof(tape_a.header.game_id));
        const uint64_t gb = computeGameIdHash(tape_b.header.game_id, sizeof(tape_b.header.game_id));
        if (ga != gb || std::strncmp(tape_a.header.game_id, tape_b.header.game_id, sizeof(tape_a.header.game_id)) != 0) {
            return TapeHeaderCheckResult::fail(
                "GAME_ID_MISMATCH",
                "history_a game_id differs from history_b game_id");
        }
    }
    return TapeHeaderCheckResult::pass();
}

// Computes canonical public byte ranges from AeCutDescV1 with strict SECRET > PUBLIC precedence
// on overlapping byte intervals (order-independent of field declaration order).
std::vector<ObligationByteRange> extractCutPublicRanges(const ProbedCutDescriptor& cut_desc) {
    std::vector<ObligationByteRange> out;
    if (!cut_desc.present || !cut_desc.valid) return out;

    using Interval = std::pair<uint64_t, uint64_t>; // half-open [start, end)
    std::vector<Interval> public_raw;
    std::vector<Interval> secret_raw;

    auto collectField = [](const AeStateFieldDescV1& fd, std::vector<Interval>& dst) {
        if (fd.element_count == 0u) return;
        const uint32_t elem_sz = ae_cut_v1_scalar_byte_size(fd.scalar_type);
        if (elem_sz == 0u) return;
        if (fd.stride_bytes == elem_sz) {
            const uint64_t s = static_cast<uint64_t>(fd.byte_offset);
            const uint64_t e = s + static_cast<uint64_t>(fd.element_count) * static_cast<uint64_t>(elem_sz);
            if (e > s) dst.emplace_back(s, e);
        } else {
            for (uint32_t ei = 0u; ei < fd.element_count; ++ei) {
                const uint64_t s = static_cast<uint64_t>(fd.byte_offset) +
                                   static_cast<uint64_t>(ei) * static_cast<uint64_t>(fd.stride_bytes);
                dst.emplace_back(s, s + static_cast<uint64_t>(elem_sz));
            }
        }
    };

    for (const auto& fd : cut_desc.fields) {
        const bool is_sec = (fd.flags & AE_FIELD_FLAG_SECRET_STATE) != 0u;
        const bool is_pub = (fd.flags & AE_FIELD_FLAG_PUBLIC_VIEW) != 0u;
        if (is_sec) {
            // SECRET_STATE strictly dominates PUBLIC_VIEW even when both flags are set on one field.
            collectField(fd, secret_raw);
        } else if (is_pub) {
            collectField(fd, public_raw);
        }
    }

    if (public_raw.empty()) return out;

    auto mergeIntervals = [](std::vector<Interval>& ivs) {
        if (ivs.empty()) return;
        std::sort(ivs.begin(), ivs.end());
        size_t w = 0u;
        for (size_t i = 1u; i < ivs.size(); ++i) {
            if (ivs[i].first <= ivs[w].second) {
                if (ivs[i].second > ivs[w].second) ivs[w].second = ivs[i].second;
            } else {
                ivs[++w] = ivs[i];
            }
        }
        ivs.resize(w + 1u);
    };

    mergeIntervals(public_raw);
    mergeIntervals(secret_raw);

    // Compute exact set difference: public_raw \ secret_raw
    size_t si = 0u;
    for (const auto& piv : public_raw) {
        uint64_t cur = piv.first;
        const uint64_t end = piv.second;
        while (si < secret_raw.size() && secret_raw[si].second <= cur) {
            ++si;
        }
        size_t k = si;
        while (k < secret_raw.size() && secret_raw[k].first < end) {
            if (secret_raw[k].first > cur) {
                out.push_back(ObligationByteRange{
                    static_cast<uint32_t>(cur),
                    static_cast<uint32_t>(secret_raw[k].first - cur)
                });
            }
            if (secret_raw[k].second >= end) {
                cur = end;
                break;
            }
            cur = secret_raw[k].second;
            ++k;
        }
        if (cur < end) {
            out.push_back(ObligationByteRange{
                static_cast<uint32_t>(cur),
                static_cast<uint32_t>(end - cur)
            });
        }
    }

    return out;
}

bool isOperationalObligationError(const std::string& code) noexcept {
    return code == "CLOCK_INVALID" ||
           code == "INPUT_AFTER_FINISH" ||
           code == "TAPE_DAMAGED" ||
           code == "INVALID_TAPE_HEADER" ||
           code == "ABI_VERSION_MISMATCH" ||
           code == "CONFIG_HASH_MISMATCH" ||
           code == "DATAPACK_HASH_MISMATCH" ||
           code == "GAME_ID_MISMATCH" ||
           code == "TICK_HZ_MISMATCH" ||
           code == "NONZERO_BASE_TICK_UNSUPPORTED";
}

bool extractTickEventsAndSpeed(const std::map<uint64_t, std::vector<AeInputEventV3>>& by_tick,
                               uint32_t tick,
                               AeHostSpeedV3& io_speed,
                               std::vector<AeInputEventV3>& out_paused_events,
                               std::vector<AeInputEventV3>& out_live_events,
                               std::string& out_error,
                               std::string& out_error_code) {
    out_paused_events.clear();
    out_live_events.clear();
    const auto it = by_tick.find(static_cast<uint64_t>(tick));
    if (it == by_tick.end()) return true;
    for (const auto& ev : it->second) {
        if (ev.source == ae::core::kTapeSourceHostControl) {
            if (ev.action == ae::core::kTapeHostActionSpeed) {
                AeHostSpeedV3 decoded{};
                const auto derr = ae::core::decodeTapeSpeedEventV3(ev, decoded);
                if (!derr.ok) {
                    out_error_code = derr.code.empty() ? "CLOCK_INVALID" : derr.code;
                    out_error = "invalid speed event at tick " + std::to_string(tick) + ": " + derr.formatted();
                    return false;
                }
                io_speed = decoded;
            }
            continue;
        }
        if ((ev.flags & ae::core::kTapeFlagWhilePaused) != 0u) {
            out_paused_events.push_back(ev);
        } else {
            out_live_events.push_back(ev);
        }
    }
    return true;
}

bool hasExecutableInputAfterTick(const std::map<uint64_t, std::vector<AeInputEventV3>>& by_tick,
                                 uint64_t finished_tick,
                                 uint64_t& out_bad_tick) {
    for (auto it = by_tick.upper_bound(finished_tick); it != by_tick.end(); ++it) {
        for (const auto& ev : it->second) {
            const bool is_host_speed =
                (ev.source == ae::core::kTapeSourceHostControl &&
                 ev.action == ae::core::kTapeHostActionSpeed);
            if (!is_host_speed) {
                out_bad_tick = it->first;
                return true;
            }
        }
    }
    return false;
}

bool applyPausedEventsForTick(const GamePlugin& plugin,
                              void* state_buf,
                              const std::vector<AeInputEventV3>& paused_evs,
                              const std::vector<uint8_t>& payload_bytes,
                              PausedCommandQueue& pq,
                              std::string& out_error,
                              std::string& out_error_code) {
    for (const auto& pev : paused_evs) {
        const uint8_t* pl = nullptr;
        if (pev.payload_len > 0u) {
            const uint64_t end =
                static_cast<uint64_t>(pev.payload_offset) + static_cast<uint64_t>(pev.payload_len);
            if (end > static_cast<uint64_t>(payload_bytes.size())) {
                out_error_code = "TAPE_DAMAGED";
                out_error = "paused event payload slice out of bounds";
                return false;
            }
            pl = payload_bytes.data() + pev.payload_offset;
        }
        AeInputEventV3 clean = pev;
        clean.flags &= ~ae::core::kTapeFlagWhilePaused;
        AeCommandResultV3 cres{};
        const int prc = plugin.submitPausedCommand(state_buf, clean, pl, pev.payload_len, pq, &cres);
        if (prc != AE_V3_OK && cres.status != AE_CMD_REJECTED) {
            out_error_code = "RULES_FAILED";
            out_error = "submitPausedCommand failed rc=" + std::to_string(prc);
            return false;
        }
    }
    return true;
}

bool executeHistoryToCheckpoint(const GamePlugin& plugin,
                                const InputTapeV3Data& history,
                                uint64_t seed,
                                uint32_t ticks,
                                const ObligationsRunOptions& opts,
                                AlignedStateBuffer& out_state,
                                AeStepSummaryV3& out_last_summary,
                                PausedCommandQueue& out_paused_queue,
                                std::string& out_error,
                                std::string& out_error_code) {
    out_error_code.clear();
    out_paused_queue.clear();
    out_state.resize(plugin.stateBytes(), plugin.stateAlign());
    const int crc = plugin.createV3(
        seed,
        opts.config_bytes.empty() ? nullptr : opts.config_bytes.data(),
        static_cast<uint32_t>(opts.config_bytes.size()),
        opts.data_pack_bytes.empty() ? nullptr : opts.data_pack_bytes.data(),
        static_cast<uint32_t>(opts.data_pack_bytes.size()),
        out_state.data());
    if (crc != AE_V3_OK) {
        out_error_code = "RULES_FAILED";
        out_error = "createV3 failed rc=" + std::to_string(crc);
        return false;
    }

    std::map<uint64_t, std::vector<AeInputEventV3>> by_tick;
    for (const auto& ev : history.events) {
        by_tick[ev.tick].push_back(ev);
    }

    AeHostSpeedV3 speed{};
    if (!initCanonicalTapeSpeed(history.header, speed, out_error)) {
        out_error_code = "CLOCK_INVALID";
        plugin.destroyV3(out_state.data());
        return false;
    }
    PausedCommandQueue pq;
    std::vector<AeCommandResultV3> cmd_res;
    bool halted_paused   = false;
    bool halted_finished = false;

    for (uint32_t t = 0u; t < ticks; ++t) {
        std::vector<AeInputEventV3> paused_evs;
        std::vector<AeInputEventV3> live_evs;
        if (!extractTickEventsAndSpeed(by_tick, t, speed, paused_evs, live_evs, out_error, out_error_code)) {
            plugin.destroyV3(out_state.data());
            return false;
        }
        // Apply kTapeFlagWhilePaused commands BEFORE halting on 0/1 PAUSED (matches CanonicalTapeStepperV3).
        if (!paused_evs.empty() &&
            !applyPausedEventsForTick(plugin, out_state.data(), paused_evs, history.payload_bytes,
                                      pq, out_error, out_error_code)) {
            plugin.destroyV3(out_state.data());
            return false;
        }
        if (speed.speed_num == 0u) {
            halted_paused               = true;
            out_last_summary.exec_state = AE_EXEC_PAUSED;
            out_last_summary.speed_num  = speed.speed_num;
            out_last_summary.speed_den  = speed.speed_den;
            break;
        }
        cmd_res.clear();
        const int src = plugin.stepWithPausedQueue(
            out_state.data(),
            live_evs.empty() ? nullptr : live_evs.data(),
            static_cast<uint32_t>(live_evs.size()),
            history.payload_bytes.empty() ? nullptr : history.payload_bytes.data(),
            static_cast<uint32_t>(history.payload_bytes.size()),
            speed,
            pq,
            &out_last_summary,
            cmd_res);
        if (src != AE_V3_OK) {
            plugin.destroyV3(out_state.data());
            out_error_code = "RULES_FAILED";
            out_error = "history stepV3 failed at tick " + std::to_string(t) + " rc=" + std::to_string(src);
            return false;
        }
        if (out_last_summary.exec_state == AE_EXEC_FINISHED) {
            halted_finished = true;
            uint64_t bad_tick = 0ULL;
            if (hasExecutableInputAfterTick(by_tick, t, bad_tick)) {
                plugin.destroyV3(out_state.data());
                out_error_code = "INPUT_AFTER_FINISH";
                out_error = "Executable input at tick " + std::to_string(bad_tick) +
                            " remains after simulation reached AE_EXEC_FINISHED at tick " +
                            std::to_string(out_last_summary.tick);
                return false;
            }
            break;
        }
    }

    // Apply trailing boundary events at tick == ticks (matches CanonicalTapeStepperV3::applyTrailingBoundary).
    if (!halted_paused && !halted_finished &&
        (history.header.tick_count == 0u || ticks == history.header.tick_count)) {
        std::vector<AeInputEventV3> trail_paused;
        std::vector<AeInputEventV3> trail_live;
        if (!extractTickEventsAndSpeed(by_tick, ticks, speed, trail_paused, trail_live, out_error, out_error_code)) {
            plugin.destroyV3(out_state.data());
            return false;
        }
        if (!trail_live.empty()) {
            plugin.destroyV3(out_state.data());
            out_error_code = "TAPE_DAMAGED";
            out_error = "Ordinary input event at terminal tick boundary " + std::to_string(ticks) + " cannot execute";
            return false;
        }
        if (!trail_paused.empty() &&
            !applyPausedEventsForTick(plugin, out_state.data(), trail_paused, history.payload_bytes,
                                      pq, out_error, out_error_code)) {
            plugin.destroyV3(out_state.data());
            return false;
        }
    }
    out_paused_queue = std::move(pq);
    return true;
}

// Run a follow-up tape from a cloned checkpoint state, capturing requested channels.
bool runFollowUpFromCheckpoint(const GamePlugin& plugin,
                               const AlignedStateBuffer& checkpoint_state,
                               const AeStepSummaryV3& checkpoint_summary,
                               const PausedCommandQueue& checkpoint_paused_queue,
                               const InputTapeV3Data& follow_tape,
                               uint32_t horizon_ticks,
                               bool capture_initial_tick0,
                               const std::vector<ProjectionChannelKind>& channels,
                               const std::vector<ObligationByteRange>& state_mask,
                               std::map<ProjectionChannelKind, std::vector<std::vector<uint8_t>>>& out_traces,
                               bool& out_applicable,
                               std::string* out_error = nullptr,
                               std::string* out_error_code = nullptr) {
    out_applicable = true;
    if (out_error_code) out_error_code->clear();
    AlignedStateBuffer state(checkpoint_state.size(), checkpoint_state.alignment());
    AlignedStateBuffer prev(checkpoint_state.size(), checkpoint_state.alignment());
    std::memcpy(state.data(), checkpoint_state.data(), checkpoint_state.size());
    std::memcpy(prev.data(), checkpoint_state.data(), checkpoint_state.size());

    if (capture_initial_tick0) {
        captureTickChannels(plugin, state, prev, &checkpoint_summary,
                            checkpoint_summary.audio_sample_cursor,
                            channels, state_mask, out_traces);
    }

    std::map<uint64_t, std::vector<AeInputEventV3>> by_tick;
    for (const auto& ev : follow_tape.events) {
        by_tick[ev.tick].push_back(ev);
    }

    if (checkpoint_summary.exec_state == AE_EXEC_FINISHED) {
        for (const auto& kv : by_tick) {
            for (const auto& ev : kv.second) {
                const bool is_host_speed =
                    (ev.source == ae::core::kTapeSourceHostControl &&
                     ev.action == ae::core::kTapeHostActionSpeed);
                if (!is_host_speed) {
                    out_applicable = false;
                    if (out_error_code) *out_error_code = "INPUT_AFTER_FINISH";
                    if (out_error) {
                        *out_error = "Follow-up executable input at tick " + std::to_string(kv.first) +
                                     " after checkpoint reached AE_EXEC_FINISHED";
                    }
                    return false;
                }
            }
        }
        return true;
    }

    AeHostSpeedV3 speed{};
    std::string spd_err;
    if (!initCanonicalTapeSpeed(follow_tape.header, speed, spd_err)) {
        out_applicable = false;
        if (out_error_code) *out_error_code = "CLOCK_INVALID";
        if (out_error) *out_error = spd_err;
        return false;
    }
    PausedCommandQueue pq = checkpoint_paused_queue;
    std::vector<AeCommandResultV3> cmd_res;
    const uint64_t base_samples = checkpoint_summary.audio_sample_cursor;
    const uint64_t spt          = plugin.samplesPerTick();

    for (uint32_t t = 0u; t < horizon_ticks; ++t) {
        std::vector<AeInputEventV3> paused_evs;
        std::vector<AeInputEventV3> live_evs;
        std::string err_code;
        if (!extractTickEventsAndSpeed(by_tick, t, speed, paused_evs, live_evs, spd_err, err_code)) {
            out_applicable = false;
            if (out_error_code) *out_error_code = err_code;
            if (out_error) *out_error = spd_err;
            return false;
        }
        if (!paused_evs.empty() &&
            !applyPausedEventsForTick(plugin, state.data(), paused_evs, follow_tape.payload_bytes,
                                      pq, spd_err, err_code)) {
            out_applicable = false;
            if (out_error_code) *out_error_code = err_code;
            if (out_error) *out_error = spd_err;
            return false;
        }
        if (speed.speed_num == 0u) {
            break;
        }
        std::memcpy(prev.data(), state.data(), state.size());
        AeStepSummaryV3 summary{};
        cmd_res.clear();
        const int rc = plugin.stepWithPausedQueue(
            state.data(),
            live_evs.empty() ? nullptr : live_evs.data(),
            static_cast<uint32_t>(live_evs.size()),
            follow_tape.payload_bytes.empty() ? nullptr : follow_tape.payload_bytes.data(),
            static_cast<uint32_t>(follow_tape.payload_bytes.size()),
            speed,
            pq,
            &summary,
            cmd_res);
        if (rc != AE_V3_OK || summary.exec_state == AE_EXEC_ERROR) {
            out_applicable = false;
            if (out_error_code) *out_error_code = "RULES_FAILED";
            if (out_error) {
                *out_error = "follow-up stepV3 failed at tick " + std::to_string(t) +
                             " rc=" + std::to_string(rc) +
                             " exec_state=" + std::to_string(static_cast<uint32_t>(summary.exec_state));
            }
            return false;
        }
        for (const auto& cr : cmd_res) {
            if (cr.status == AE_CMD_REJECTED) {
                out_applicable = false;
            }
        }
        captureTickChannels(plugin, state, prev, &summary,
                            base_samples + static_cast<uint64_t>(t) * spt,
                            channels, state_mask, out_traces);
        if (summary.exec_state == AE_EXEC_FINISHED) {
            uint64_t bad_tick = 0ULL;
            if (hasExecutableInputAfterTick(by_tick, t, bad_tick)) {
                out_applicable = false;
                if (out_error_code) *out_error_code = "INPUT_AFTER_FINISH";
                if (out_error) {
                    *out_error = "Executable follow-up input at tick " + std::to_string(bad_tick) +
                                 " remains after simulation reached AE_EXEC_FINISHED at tick " +
                                 std::to_string(summary.tick);
                }
                return false;
            }
            break;
        }
    }
    return true;
}

std::map<ProjectionChannelKind, std::vector<std::vector<uint8_t>>> parseChannelMapJson(const Json& obj) {
    std::map<ProjectionChannelKind, std::vector<std::vector<uint8_t>>> out;
    if (!obj.isObject()) return out;
    for (const auto& [k, v] : obj.asObject()) {
        const ProjectionChannelKind ch = parseProjectionChannelName(k);
        std::vector<std::vector<uint8_t>> samples;
        for (const auto& el : v.asArray()) {
            if (el.isString()) {
                const std::string& s = el.asString();
                if (s.size() >= 2u && s[0] == '0' && (s[1] == 'x' || s[1] == 'X')) {
                    samples.push_back(hexToBytes(s));
                } else {
                    samples.emplace_back(s.begin(), s.end());
                }
            } else if (el.isInt()) {
                std::vector<uint8_t> b;
                const int64_t iv = el.asInt();
                for (uint32_t i = 0u; i < 8u; ++i) {
                    b.push_back(static_cast<uint8_t>((static_cast<uint64_t>(iv) >> (i * 8u)) & 0xFFu));
                }
                samples.push_back(std::move(b));
            } else {
                throw std::runtime_error("obligations: trace sample must be string/hex or integer");
            }
        }
        out[ch] = std::move(samples);
    }
    return out;
}

} // namespace

// =========================================================================
// Name Helpers
// =========================================================================
const char* projectionChannelName(ProjectionChannelKind k) noexcept {
    switch (k) {
        case ProjectionChannelKind::StateMask:  return "state_mask";
        case ProjectionChannelKind::FrameDraw:  return "frame_draw";
        case ProjectionChannelKind::AudioPcm:   return "audio_pcm";
        case ProjectionChannelKind::PublicView: return "public_view";
        case ProjectionChannelKind::Outcome:    return "outcome";
        default:                                return "unknown";
    }
}

ProjectionChannelKind parseProjectionChannelName(const std::string& name) {
    if (name == "state_mask" || name == "state") return ProjectionChannelKind::StateMask;
    if (name == "frame_draw" || name == "frame") return ProjectionChannelKind::FrameDraw;
    if (name == "audio_pcm" || name == "audio") return ProjectionChannelKind::AudioPcm;
    if (name == "public_view" || name == "public") return ProjectionChannelKind::PublicView;
    if (name == "outcome") return ProjectionChannelKind::Outcome;
    throw std::runtime_error("obligations: unknown projection channel '" + name + "'");
}

const char* obligationVerdictName(ObligationVerdict v) noexcept {
    switch (v) {
        case ObligationVerdict::Matched:             return "matched";
        case ObligationVerdict::LeakDetected:        return "leak_detected";
        case ObligationVerdict::LostDistinction:     return "lost_distinction";
        case ObligationVerdict::Unreachable:         return "unreachable";
        case ObligationVerdict::Retired:             return "retired";
        case ObligationVerdict::ObservationOverflow: return "observation_overflow";
        default:                                     return "unknown";
    }
}

const char* matrixCellStatusName(MatrixCellStatus s) noexcept {
    switch (s) {
        case MatrixCellStatus::Distinguishes: return "distinguishes";
        case MatrixCellStatus::Identical:     return "identical";
        case MatrixCellStatus::Inapplicable:  return "inapplicable";
        default:                              return "unverified";
    }
}

// =========================================================================
// JSON Serializers
// =========================================================================
Json DivergenceWitness::toJson() const {
    Json o = Json::object();
    o["found"] = found;
    if (found) {
        o["channel"]     = std::string(projectionChannelName(channel));
        o["tick"]        = tick;
        o["byte_offset"] = byte_offset;
        o["digest_a"]    = digest_a;
        o["digest_b"]    = digest_b;
        o["hex_a"]       = hex_a;
        o["hex_b"]       = hex_b;
    }
    return o;
}

Json MatrixCellResult::toJson() const {
    Json o = Json::object();
    o["pair_id"]          = pair_id;
    o["policy_id"]        = policy_id;
    o["status"]           = std::string(matrixCellStatusName(status));
    o["four_run_checked"] = four_run_checked;
    if (witness.found) {
        o["witness"] = witness.toJson();
    }
    if (four_run_checked) {
        o["old_status"]             = std::string(matrixCellStatusName(old_status));
        o["regression_lost_in_new"] = regression_lost_in_new;
        if (old_witness.found) {
            o["old_witness"] = old_witness.toJson();
        }
    }
    return o;
}

Json PairVerificationResult::toJson() const {
    Json o = Json::object();
    o["pair_id"]                  = pair_id;
    o["verdict"]                  = std::string(obligationVerdictName(verdict));
    o["retired"]                  = retired;
    if (retired && !retired_reason.empty()) o["retired_reason"] = retired_reason;
    o["four_run_mode"]            = four_run_mode;
    o["reachable"]                = reachable;
    if (!reachable && !unreachable_reason.empty()) o["unreachable_reason"] = unreachable_reason;
    o["observation_overflow"]     = observation_overflow;
    if (observation_overflow && !overflow_reason.empty()) o["overflow_reason"] = overflow_reason;
    o["keep_checked"]             = keep_checked;
    o["keep_ok"]                  = keep_ok;
    if (leak_witness.found) {
        o["leak_witness"] = leak_witness.toJson();
    }
    o["separate_checked"]         = separate_checked;
    o["separate_ok"]              = separate_ok;
    o["cross_version_regression"] = cross_version_regression;

    Json dp = Json::array();
    for (const auto& pid : distinguishing_policies) dp.push(pid);
    o["distinguishing_policies"] = std::move(dp);

    Json carr = Json::array();
    for (const auto& c : cells) carr.push(c.toJson());
    o["cells"] = std::move(carr);
    return o;
}

Json SetCoverStep::toJson() const {
    Json o = Json::object();
    o["policy_id"] = policy_id;
    o["cost"]      = cost;
    Json arr = Json::array();
    for (const auto& pid : newly_covered_pairs) arr.push(pid);
    o["newly_covered_pairs"] = std::move(arr);
    return o;
}

Json GreedySetCoverResult::toJson() const {
    Json o = Json::object();
    o["algorithm"]               = "deterministic_greedy_lex_tiebreak";
    o["total_selected_cost"]     = total_selected_cost;
    o["total_active_pairs"]      = total_active_pairs;
    o["covered_pair_count"]      = covered_pair_count;
    o["all_obligations_covered"] = all_obligations_covered;

    Json pids = Json::array();
    for (const auto& pid : selected_policy_ids) pids.push(pid);
    o["selected_policy_ids"] = std::move(pids);

    Json steps = Json::array();
    for (const auto& st : selected_steps) steps.push(st.toJson());
    o["selected_steps"] = std::move(steps);

    Json uncov = Json::array();
    for (const auto& u : uncovered_pairs) uncov.push(u);
    o["uncovered_pairs"] = std::move(uncov);
    return o;
}

Json ObligationsVerifyResult::toJson() const {
    Json o = Json::object();
    o["protocol"]               = "reify.obligations/1";
    o["value_scoring"]          = "none";
    o["ok"]                     = ok;
    if (!ok) {
        o["error_code"]    = error_code;
        o["error_message"] = error_message;
    }
    o["four_run_mode"]          = four_run_mode;
    o["total_pairs"]            = total_pairs;
    o["matched_count"]          = matched_count;
    o["leak_detected_count"]    = leak_detected_count;
    o["lost_distinction_count"] = lost_distinction_count;
    o["unreachable_count"]          = unreachable_count;
    o["observation_overflow_count"] = observation_overflow_count;
    o["retired_count"]              = retired_count;

    Json parr = Json::array();
    for (const auto& p : pairs) parr.push(p.toJson());
    o["pairs"] = std::move(parr);

    o["minimal_verification_set"] = minimal_verification_set.toJson();
    return o;
}

// =========================================================================
// Deterministic Greedy Set-Cover (exact 128-bit integer ratio, lex tie-break)
// =========================================================================
GreedySetCoverResult ObligationsVerifier::solveGreedySetCover(
    const std::vector<PairVerificationResult>& pairs,
    const std::vector<SetCoverPolicyCost>& policies) {
    GreedySetCoverResult res{};

    // Build sorted policy cost map (cost >= 1)
    std::map<std::string, uint64_t> policy_cost;
    for (const auto& p : policies) {
        policy_cost[p.policy_id] = std::max<uint64_t>(1ULL, p.cost);
    }

    // Active pairs (non-retired) and policy -> covered pair_ids
    std::set<std::string> uncovered;
    std::map<std::string, std::set<std::string>> policy_covers;

    for (const auto& pr : pairs) {
        if (pr.retired || !pr.separate_enabled) continue;
        uncovered.insert(pr.pair_id);
        for (const auto& cell : pr.cells) {
            if (cell.status == MatrixCellStatus::Distinguishes) {
                policy_covers[cell.policy_id].insert(pr.pair_id);
                if (policy_cost.find(cell.policy_id) == policy_cost.end()) {
                    policy_cost[cell.policy_id] = 1ULL;
                }
            }
        }
    }

    res.total_active_pairs = static_cast<uint64_t>(uncovered.size());

    std::set<std::string> selected_set;
    while (!uncovered.empty()) {
        bool        found_candidate = false;
        std::string best_pid;
        uint64_t    best_cost = 1ULL;
        uint64_t    best_gain = 0ULL;
        std::vector<std::string> best_newly_covered;

        for (const auto& [pid, cost] : policy_cost) {
            if (selected_set.count(pid) > 0u) continue;
            const auto it = policy_covers.find(pid);
            if (it == policy_covers.end() || it->second.empty()) continue;

            std::vector<std::string> newly;
            for (const auto& pair_id : it->second) {
                if (uncovered.count(pair_id) > 0u) newly.push_back(pair_id);
            }
            if (newly.empty()) continue;

            const uint64_t gain = static_cast<uint64_t>(newly.size());
            bool better = false;
            if (!found_candidate) {
                better = true;
            } else {
                const __uint128_t lhs = static_cast<__uint128_t>(cost) * static_cast<__uint128_t>(best_gain);
                const __uint128_t rhs = static_cast<__uint128_t>(best_cost) * static_cast<__uint128_t>(gain);
                if (lhs < rhs) {
                    better = true;
                } else if (lhs == rhs && pid < best_pid) {
                    // Exact ratio tie -> strict lexicographical tie-break on policy_id
                    better = true;
                }
            }

            if (better) {
                found_candidate    = true;
                best_pid           = pid;
                best_cost          = cost;
                best_gain          = gain;
                best_newly_covered = std::move(newly);
            }
        }

        if (!found_candidate) break;

        selected_set.insert(best_pid);
        for (const auto& pair_id : best_newly_covered) {
            uncovered.erase(pair_id);
        }
        res.total_selected_cost += best_cost;
        res.selected_policy_ids.push_back(best_pid);
        res.selected_steps.push_back(SetCoverStep{best_pid, best_cost, std::move(best_newly_covered)});
    }

    for (const auto& u : uncovered) {
        res.uncovered_pairs.push_back(u);
    }
    res.covered_pair_count      = res.total_active_pairs - static_cast<uint64_t>(res.uncovered_pairs.size());
    res.all_obligations_covered = res.uncovered_pairs.empty();
    return res;
}

// =========================================================================
// Verify Canonical Pre-Collected Observations (2-run or 4-run)
// =========================================================================
ObligationsVerifyResult ObligationsVerifier::verifyCanonicalObservations(
    const std::vector<CanonicalPairObservation>& observations,
    const std::vector<SetCoverPolicyCost>& policies,
    bool enforce_old_separation) {
    ObligationsVerifyResult res{};
    res.total_pairs = static_cast<uint64_t>(observations.size());
    if (observations.empty()) {
        res.ok            = false;
        res.error_code    = "EMPTY_OBLIGATION_PAIRS";
        res.error_message = "At least one obligation pair is required";
        return res;
    }

    // Deterministic sorted policy IDs
    std::vector<std::string> policy_ids;
    policy_ids.reserve(policies.size());
    for (const auto& p : policies) policy_ids.push_back(p.policy_id);
    std::sort(policy_ids.begin(), policy_ids.end());
    policy_ids.erase(std::unique(policy_ids.begin(), policy_ids.end()), policy_ids.end());

    for (const auto& obs : observations) {
        PairVerificationResult pr{};
        pr.pair_id       = obs.pair_id;
        pr.retired       = obs.retired;
        pr.retired_reason = obs.retired_reason;
        pr.four_run_mode = obs.four_run_mode;
        if (obs.four_run_mode) res.four_run_mode = true;

        if (obs.retired) {
            pr.verdict = ObligationVerdict::Retired;
            ++res.retired_count;
            res.pairs.push_back(std::move(pr));
            continue;
        }

        if (obs.observation_overflow) {
            pr.observation_overflow = true;
            pr.overflow_reason      = obs.overflow_reason;
            pr.verdict              = ObligationVerdict::ObservationOverflow;
            ++res.observation_overflow_count;
            res.pairs.push_back(std::move(pr));
            continue;
        }

        if (!obs.reachable) {
            pr.reachable          = false;
            pr.unreachable_reason = obs.unreachable_reason;
            pr.verdict            = ObligationVerdict::Unreachable;
            ++res.unreachable_count;
            res.pairs.push_back(std::move(pr));
            continue;
        }

        // 1. Evaluate `keep` (pre-reveal non-interference)
        if (!obs.keep_a.empty() || !obs.keep_b.empty()) {
            pr.keep_checked = true;
            pr.leak_witness = findFirstChannelMapDiff(obs.keep_a, obs.keep_b);
            pr.keep_ok      = !pr.leak_witness.found;
        }

        // 2. Evaluate `separate` across all policies (only when enabled on this pair)
        pr.separate_enabled = obs.separate_enabled;
        if (!obs.separate_enabled) {
            pr.separate_checked = false;
            pr.separate_ok      = true;
        } else {
            pr.separate_checked = true;
            bool any_new_distinguishes = false;
            bool any_old_distinguishes = false;

            std::vector<std::string> eval_pids = policy_ids;
            if (eval_pids.empty()) {
                for (const auto& [pid, _] : obs.new_policy_traces) eval_pids.push_back(pid);
                std::sort(eval_pids.begin(), eval_pids.end());
            }

            for (const auto& pid : eval_pids) {
                MatrixCellResult cell{};
                cell.pair_id          = obs.pair_id;
                cell.policy_id        = pid;
                cell.four_run_checked = obs.four_run_mode;

                const auto nit = obs.new_policy_traces.find(pid);
                if (nit == obs.new_policy_traces.end()) {
                    cell.status = MatrixCellStatus::Unverified;
                } else if (!nit->second.applicable) {
                    cell.status = MatrixCellStatus::Inapplicable;
                } else {
                    cell.witness = findFirstChannelMapDiff(nit->second.trace_a, nit->second.trace_b);
                    if (cell.witness.found) {
                        cell.status = MatrixCellStatus::Distinguishes;
                        any_new_distinguishes = true;
                        pr.distinguishing_policies.push_back(pid);
                    } else {
                        cell.status = MatrixCellStatus::Identical;
                    }
                }

                if (obs.four_run_mode) {
                    const auto oit = obs.old_policy_traces.find(pid);
                    if (oit == obs.old_policy_traces.end()) {
                        cell.old_status = MatrixCellStatus::Unverified;
                    } else if (!oit->second.applicable) {
                        cell.old_status = MatrixCellStatus::Inapplicable;
                    } else {
                        cell.old_witness = findFirstChannelMapDiff(oit->second.trace_a, oit->second.trace_b);
                        if (cell.old_witness.found) {
                            cell.old_status = MatrixCellStatus::Distinguishes;
                            any_old_distinguishes = true;
                        } else {
                            cell.old_status = MatrixCellStatus::Identical;
                        }
                    }
                    if (cell.old_status == MatrixCellStatus::Distinguishes &&
                        cell.status != MatrixCellStatus::Distinguishes) {
                        cell.regression_lost_in_new = true;
                    }
                }

                pr.cells.push_back(std::move(cell));
            }

            pr.separate_ok = any_new_distinguishes &&
                             (!obs.four_run_mode || !enforce_old_separation || any_old_distinguishes);
            if (obs.four_run_mode && any_old_distinguishes && !any_new_distinguishes) {
                pr.cross_version_regression = true;
            }
        }

        if (!pr.keep_ok) {
            pr.verdict = ObligationVerdict::LeakDetected;
            ++res.leak_detected_count;
            if (!pr.separate_ok) ++res.lost_distinction_count;
        } else if (!pr.separate_ok) {
            pr.verdict = ObligationVerdict::LostDistinction;
            ++res.lost_distinction_count;
        } else {
            pr.verdict = ObligationVerdict::Matched;
            ++res.matched_count;
        }

        res.pairs.push_back(std::move(pr));
    }

    res.minimal_verification_set = solveGreedySetCover(res.pairs, policies);
    res.ok = (res.leak_detected_count == 0ULL &&
              res.lost_distinction_count == 0ULL &&
              res.unreachable_count == 0ULL &&
              res.observation_overflow_count == 0ULL);
    if (!res.ok) {
        if (res.observation_overflow_count > 0ULL) res.error_code = "OBSERVATION_OVERFLOW";
        else if (res.leak_detected_count > 0ULL) res.error_code = "LEAK_DETECTED";
        else if (res.lost_distinction_count > 0ULL) res.error_code = "LOST_DISTINCTION";
        else res.error_code = "UNREACHABLE_SAVE_PAIR";
        res.error_message = "Obligation verification detected contract violation(s)";
    }
    return res;
}

// =========================================================================
// Real ABI v3 Plugin Verifier (2-run and 4-run save+migrate)
// =========================================================================
ObligationsVerifyResult ObligationsVerifier::verifyPlugins(
    const GamePlugin& new_plugin,
    const GamePlugin* old_plugin,
    const std::vector<ObligationPairSpec>& pairs,
    const std::vector<FollowUpPolicySpec>& policies,
    const ObligationsRunOptions& opts) {
    if (!new_plugin.loaded()) {
        ObligationsVerifyResult err{};
        err.ok            = false;
        err.error_code    = "PLUGIN_NOT_LOADED";
        err.error_message = "ObligationsVerifier::verifyPlugins requires a loaded new_plugin";
        return err;
    }
    if (pairs.empty()) {
        ObligationsVerifyResult err{};
        err.ok            = false;
        err.error_code    = "EMPTY_OBLIGATION_PAIRS";
        err.error_message = "At least one obligation pair is required";
        return err;
    }

    // Discover optional ae_cut_v1_entry descriptor on loaded plugin(s) (fail-closed if invalid).
    const ProbedCutDescriptor new_cut = DeadlineAnalyzer::probePluginCutDesc(new_plugin);
    if (new_cut.present && !new_cut.valid) {
        ObligationsVerifyResult err{};
        err.ok            = false;
        err.error_code    = "CUT_DESC_INVALID";
        err.error_message = "new_plugin exported ae_cut_v1_entry but validation failed with rc=" +
                            std::to_string(new_cut.validation_rc);
        return err;
    }
    const std::vector<ObligationByteRange> cut_public_ranges = extractCutPublicRanges(new_cut);

    const bool four_run = (old_plugin != nullptr && old_plugin->loaded());
    if (four_run) {
        const ProbedCutDescriptor old_cut = DeadlineAnalyzer::probePluginCutDesc(*old_plugin);
        if (old_cut.present && !old_cut.valid) {
            ObligationsVerifyResult err{};
            err.ok            = false;
            err.error_code    = "CUT_DESC_INVALID";
            err.error_message = "old_plugin exported ae_cut_v1_entry but validation failed with rc=" +
                                std::to_string(old_cut.validation_rc);
            return err;
        }
    }

    const uint64_t actual_cfg_hash = opts.config_bytes.empty()
        ? 0ULL
        : ae::core::xxh3_64(opts.config_bytes.data(), opts.config_bytes.size(), 0ULL);
    const uint64_t actual_dp_hash = opts.data_pack_bytes.empty()
        ? 0ULL
        : ae::core::xxh3_64(opts.data_pack_bytes.data(), opts.data_pack_bytes.size(), 0ULL);

    // Validate plugin clock & cross-plugin consistency (game_id_hash and exact rational fixed_dt).
    ae::core::RationalClockInfo new_clk{};
    if (const auto clk_err = ae::core::validateRationalClock(new_plugin.v3Spec().clock, &new_clk); !clk_err.ok) {
        ObligationsVerifyResult err{};
        err.ok            = false;
        err.error_code    = clk_err.code.empty() ? "CLOCK_INVALID" : clk_err.code;
        err.error_message = "new_plugin clock invalid: " + clk_err.formatted();
        return err;
    }
    if (four_run) {
        ae::core::RationalClockInfo old_clk{};
        if (const auto clk_err = ae::core::validateRationalClock(old_plugin->v3Spec().clock, &old_clk); !clk_err.ok) {
            ObligationsVerifyResult err{};
            err.ok            = false;
            err.error_code    = clk_err.code.empty() ? "CLOCK_INVALID" : clk_err.code;
            err.error_message = "old_plugin clock invalid: " + clk_err.formatted();
            return err;
        }
        const auto& nc = new_plugin.v3Spec().clock;
        const auto& oc = old_plugin->v3Spec().clock;
        const uint64_t lhs_dt = static_cast<uint64_t>(nc.tick_num) * static_cast<uint64_t>(oc.tick_den);
        const uint64_t rhs_dt = static_cast<uint64_t>(oc.tick_num) * static_cast<uint64_t>(nc.tick_den);
        if (new_clk.tick_hz != old_clk.tick_hz || lhs_dt != rhs_dt) {
            ObligationsVerifyResult err{};
            err.ok            = false;
            err.error_code    = "TICK_HZ_MISMATCH";
            err.error_message = "old_plugin and new_plugin fixed_dt / tick_hz mismatch (" +
                                std::to_string(old_clk.tick_hz) + " vs " + std::to_string(new_clk.tick_hz) + ")";
            return err;
        }
        const uint64_t new_gid = computeGameIdHash(new_plugin.v3Spec().game_id, sizeof(new_plugin.v3Spec().game_id));
        const uint64_t old_gid = computeGameIdHash(old_plugin->v3Spec().game_id, sizeof(old_plugin->v3Spec().game_id));
        if (new_gid != 0ULL && old_gid != 0ULL && new_gid != old_gid) {
            ObligationsVerifyResult err{};
            err.ok            = false;
            err.error_code    = "GAME_ID_MISMATCH";
            err.error_message = "old_plugin and new_plugin game_id mismatch";
            return err;
        }
    }

    // Validate input tape headers up front against target plugin(s) and provided config/data_pack hashes.
    for (const auto& pair : pairs) {
        if (pair.retired) continue;
        const GamePlugin& hist_plugin = four_run ? *old_plugin : new_plugin;
        auto chk_a = validateTapeHeaderForPlugin(hist_plugin, pair.history_a, actual_cfg_hash, actual_dp_hash, "history_a");
        if (!chk_a.ok) {
            ObligationsVerifyResult err{};
            err.ok            = false;
            err.error_code    = chk_a.error_code;
            err.error_message = "pair '" + pair.pair_id + "': " + chk_a.error_message;
            return err;
        }
        auto chk_b = validateTapeHeaderForPlugin(hist_plugin, pair.history_b, actual_cfg_hash, actual_dp_hash, "history_b");
        if (!chk_b.ok) {
            ObligationsVerifyResult err{};
            err.ok            = false;
            err.error_code    = chk_b.error_code;
            err.error_message = "pair '" + pair.pair_id + "': " + chk_b.error_message;
            return err;
        }
        auto chk_pair = validatePairTraceConsistency(pair.history_a, pair.history_b);
        if (!chk_pair.ok) {
            ObligationsVerifyResult err{};
            err.ok            = false;
            err.error_code    = chk_pair.error_code;
            err.error_message = "pair '" + pair.pair_id + "': " + chk_pair.error_message;
            return err;
        }
        if (pair.keep.enabled) {
            auto chk_k = validateTapeHeaderForPlugin(
                new_plugin, pair.keep.pre_reveal_tape, actual_cfg_hash, actual_dp_hash, "keep_pre_reveal_tape");
            if (!chk_k.ok) {
                ObligationsVerifyResult err{};
                err.ok            = false;
                err.error_code    = chk_k.error_code;
                err.error_message = "pair '" + pair.pair_id + "': " + chk_k.error_message;
                return err;
            }
        }
    }
    for (const auto& pol : policies) {
        auto chk_p = validateTapeHeaderForPlugin(new_plugin, pol.tape, actual_cfg_hash, actual_dp_hash, "policy_tape");
        if (!chk_p.ok) {
            ObligationsVerifyResult err{};
            err.ok            = false;
            err.error_code    = chk_p.error_code;
            err.error_message = "policy '" + pol.policy_id + "': " + chk_p.error_message;
            return err;
        }
        if (four_run) {
            auto chk_po = validateTapeHeaderForPlugin(*old_plugin, pol.tape, actual_cfg_hash, actual_dp_hash, "policy_tape");
            if (!chk_po.ok) {
                ObligationsVerifyResult err{};
                err.ok            = false;
                err.error_code    = chk_po.error_code;
                err.error_message = "policy '" + pol.policy_id + "': " + chk_po.error_message;
                return err;
            }
        }
    }

    std::map<std::string, const FollowUpPolicySpec*> policy_map;
    std::vector<SetCoverPolicyCost> policy_costs;
    for (const auto& p : policies) {
        policy_map[p.policy_id] = &p;
        policy_costs.push_back(SetCoverPolicyCost{p.policy_id, std::max<uint64_t>(1ULL, p.cost)});
    }

    std::vector<CanonicalPairObservation> observations;
    observations.reserve(pairs.size());

    auto makeOperationalErr = [&](const std::string& pid, const std::string& code, const std::string& msg) {
        ObligationsVerifyResult err{};
        err.ok                = false;
        err.four_run_mode     = four_run;
        err.error_code        = code;
        err.error_message     = msg;
        err.total_pairs       = 1ULL;
        err.unreachable_count = 1ULL;
        PairVerificationResult rep{};
        rep.pair_id            = pid;
        rep.verdict            = ObligationVerdict::Unreachable;
        rep.four_run_mode      = four_run;
        rep.reachable          = false;
        rep.unreachable_reason = msg;
        err.pairs.push_back(std::move(rep));
        return err;
    };

    for (const auto& pair : pairs) {
        CanonicalPairObservation obs{};
        obs.pair_id       = pair.pair_id;
        obs.retired       = pair.retired;
        obs.retired_reason = pair.retired_reason;
        obs.four_run_mode = four_run;

        if (pair.retired) {
            observations.push_back(std::move(obs));
            continue;
        }

        uint32_t hist_ticks = pair.history_ticks;
        if (hist_ticks == 0u) {
            hist_ticks = std::max(pair.history_a.header.tick_count, pair.history_b.header.tick_count);
            if (hist_ticks == 0u) {
                for (const auto& ev : pair.history_a.events) {
                    if (ev.tick + 1ULL > hist_ticks) hist_ticks = static_cast<uint32_t>(ev.tick + 1ULL);
                }
                for (const auto& ev : pair.history_b.events) {
                    if (ev.tick + 1ULL > hist_ticks) hist_ticks = static_cast<uint32_t>(ev.tick + 1ULL);
                }
                if (hist_ticks == 0u) hist_ticks = 1u;
            }
        }

        const uint64_t seed_a = pair.override_seed ? pair.seed : pair.history_a.header.seed;
        const uint64_t seed_b = pair.override_seed ? pair.seed : pair.history_b.header.seed;

        AlignedStateBuffer old_state_a, old_state_b;
        AeStepSummaryV3    old_sum_a{}, old_sum_b{};
        PausedCommandQueue old_pq_a, old_pq_b;
        AlignedStateBuffer new_state_a, new_state_b;
        AeStepSummaryV3    new_sum_a{}, new_sum_b{};
        PausedCommandQueue new_pq_a, new_pq_b;

        std::string err_msg;
        std::string err_code;
        if (four_run) {
            const bool ha_ok = executeHistoryToCheckpoint(*old_plugin, pair.history_a, seed_a, hist_ticks, opts,
                                                          old_state_a, old_sum_a, old_pq_a, err_msg, err_code);
            bool hb_ok = false;
            if (ha_ok) {
                hb_ok = executeHistoryToCheckpoint(*old_plugin, pair.history_b, seed_b, hist_ticks, opts,
                                                   old_state_b, old_sum_b, old_pq_b, err_msg, err_code);
                if (!hb_ok) {
                    old_plugin->destroyV3(old_state_a.data());
                }
            }
            if (!ha_ok || !hb_ok) {
                if (isOperationalObligationError(err_code)) {
                    return makeOperationalErr(pair.pair_id, err_code,
                                              "pair '" + pair.pair_id + "': old_plugin " + err_msg);
                }
                obs.reachable          = false;
                obs.unreachable_reason = "old_plugin " + err_msg;
                observations.push_back(std::move(obs));
                continue;
            }

            // Save on old_plugin, then load/migrate atomically onto new_plugin
            const uint32_t save_cap = static_cast<uint32_t>(
                std::max<size_t>(old_plugin->stateBytes(), new_plugin.stateBytes()) * 4u + 4096u);
            std::vector<uint8_t> blob_a(save_cap, 0u);
            std::vector<uint8_t> blob_b(save_cap, 0u);
            uint32_t len_a = 0u, len_b = 0u;
            const int sa_rc = old_plugin->saveStateV3(old_state_a.data(), blob_a.data(), save_cap, &len_a);
            const int sb_rc = old_plugin->saveStateV3(old_state_b.data(), blob_b.data(), save_cap, &len_b);
            if (sa_rc != AE_V3_OK || sb_rc != AE_V3_OK) {
                old_plugin->destroyV3(old_state_a.data());
                old_plugin->destroyV3(old_state_b.data());
                obs.reachable          = false;
                obs.unreachable_reason = "old_plugin saveStateV3 failed (rc_a=" + std::to_string(sa_rc) +
                                         ", rc_b=" + std::to_string(sb_rc) + ")";
                observations.push_back(std::move(obs));
                continue;
            }

            new_state_a.resize(new_plugin.stateBytes(), new_plugin.stateAlign());
            new_state_b.resize(new_plugin.stateBytes(), new_plugin.stateAlign());
            const int ca = new_plugin.createV3(seed_a,
                                               opts.config_bytes.empty() ? nullptr : opts.config_bytes.data(),
                                               static_cast<uint32_t>(opts.config_bytes.size()),
                                               opts.data_pack_bytes.empty() ? nullptr : opts.data_pack_bytes.data(),
                                               static_cast<uint32_t>(opts.data_pack_bytes.size()),
                                               new_state_a.data());
            const int cb = new_plugin.createV3(seed_b,
                                               opts.config_bytes.empty() ? nullptr : opts.config_bytes.data(),
                                               static_cast<uint32_t>(opts.config_bytes.size()),
                                               opts.data_pack_bytes.empty() ? nullptr : opts.data_pack_bytes.data(),
                                               static_cast<uint32_t>(opts.data_pack_bytes.size()),
                                               new_state_b.data());
            if (ca != AE_V3_OK || cb != AE_V3_OK) {
                old_plugin->destroyV3(old_state_a.data());
                old_plugin->destroyV3(old_state_b.data());
                obs.reachable          = false;
                obs.unreachable_reason = "new_plugin createV3 failed prior to migration";
                observations.push_back(std::move(obs));
                continue;
            }

            const uint32_t from_ver = old_plugin->stateSchemaVersion();
            const int ma = new_plugin.loadOrMigrateV3Atomic(new_state_a.data(), from_ver, blob_a.data(), len_a);
            const int mb = new_plugin.loadOrMigrateV3Atomic(new_state_b.data(), from_ver, blob_b.data(), len_b);
            if (ma != AE_V3_OK || mb != AE_V3_OK) {
                old_plugin->destroyV3(old_state_a.data());
                old_plugin->destroyV3(old_state_b.data());
                new_plugin.destroyV3(new_state_a.data());
                new_plugin.destroyV3(new_state_b.data());
                obs.reachable          = false;
                obs.unreachable_reason = "new_plugin loadOrMigrateV3Atomic failed (rc_a=" + std::to_string(ma) +
                                         ", rc_b=" + std::to_string(mb) + ")";
                observations.push_back(std::move(obs));
                continue;
            }
            new_sum_a = old_sum_a;
            new_sum_b = old_sum_b;
            // Carry host-side queued paused commands across save/migrate matching HostCheckpointV3 semantics.
            new_pq_a  = old_pq_a;
            new_pq_b  = old_pq_b;
        } else {
            const bool ha_ok = executeHistoryToCheckpoint(new_plugin, pair.history_a, seed_a, hist_ticks, opts,
                                                          new_state_a, new_sum_a, new_pq_a, err_msg, err_code);
            bool hb_ok = false;
            if (ha_ok) {
                hb_ok = executeHistoryToCheckpoint(new_plugin, pair.history_b, seed_b, hist_ticks, opts,
                                                   new_state_b, new_sum_b, new_pq_b, err_msg, err_code);
                if (!hb_ok) {
                    new_plugin.destroyV3(new_state_a.data());
                }
            }
            if (!ha_ok || !hb_ok) {
                if (isOperationalObligationError(err_code)) {
                    return makeOperationalErr(pair.pair_id, err_code,
                                              "pair '" + pair.pair_id + "': new_plugin " + err_msg);
                }
                obs.reachable          = false;
                obs.unreachable_reason = "new_plugin " + err_msg;
                observations.push_back(std::move(obs));
                continue;
            }
        }

        obs.separate_enabled = pair.separate.enabled;

        // Evaluate `keep` on new_plugin
        try {
        if (pair.keep.enabled) {
            std::vector<ProjectionChannelKind> kch = pair.keep.channels;
            std::vector<ObligationByteRange> kmask = pair.keep.state_mask;
            if (kch.empty()) {
                kch = {ProjectionChannelKind::PublicView,
                       ProjectionChannelKind::FrameDraw,
                       ProjectionChannelKind::AudioPcm};
                if (!cut_public_ranges.empty()) {
                    kch.push_back(ProjectionChannelKind::StateMask);
                    kmask = cut_public_ranges;
                }
            } else if (kmask.empty() && !cut_public_ranges.empty()) {
                const bool has_sm = std::find(kch.begin(), kch.end(), ProjectionChannelKind::StateMask) != kch.end();
                if (!has_sm) {
                    kch.push_back(ProjectionChannelKind::StateMask);
                    kmask = cut_public_ranges;
                }
            }
            bool app_a = true, app_b = true;
            std::string keep_err_a, keep_err_b;
            std::string keep_code_a, keep_code_b;
            const bool ok_a = runFollowUpFromCheckpoint(new_plugin, new_state_a, new_sum_a, new_pq_a,
                                                        pair.keep.pre_reveal_tape, pair.keep.keep_ticks, true,
                                                        kch, kmask, obs.keep_a, app_a, &keep_err_a, &keep_code_a);
            const bool ok_b = runFollowUpFromCheckpoint(new_plugin, new_state_b, new_sum_b, new_pq_b,
                                                        pair.keep.pre_reveal_tape, pair.keep.keep_ticks, true,
                                                        kch, kmask, obs.keep_b, app_b, &keep_err_b, &keep_code_b);
            if (!ok_a || !ok_b) {
                if (four_run) {
                    old_plugin->destroyV3(old_state_a.data());
                    old_plugin->destroyV3(old_state_b.data());
                }
                new_plugin.destroyV3(new_state_a.data());
                new_plugin.destroyV3(new_state_b.data());
                const std::string op_code = !ok_a && isOperationalObligationError(keep_code_a)
                    ? keep_code_a
                    : (!ok_b && isOperationalObligationError(keep_code_b) ? keep_code_b : std::string());
                if (!op_code.empty()) {
                    return makeOperationalErr(
                        pair.pair_id, op_code,
                        "pair '" + pair.pair_id + "': keep " +
                            (!ok_a && isOperationalObligationError(keep_code_a) ? keep_err_a : keep_err_b));
                }
                obs.reachable          = false;
                obs.unreachable_reason = "keep execution failed (" +
                    (!ok_a ? ("branch_a: " + keep_err_a) : std::string()) +
                    (!ok_a && !ok_b ? "; " : "") +
                    (!ok_b ? ("branch_b: " + keep_err_b) : std::string()) + ")";
                observations.push_back(std::move(obs));
                continue;
            }
        }

        // Evaluate `separate` policies
        if (pair.separate.enabled) {
            std::vector<ProjectionChannelKind> sch = pair.separate.channels;
            std::vector<ObligationByteRange> smask = pair.separate.state_mask;
            if (sch.empty()) {
                // Default to public observation channels ONLY (never unmasked raw full-buffer state bytes).
                // When ae_cut_v1_entry declares explicit public fields, include those exact byte ranges.
                sch = {ProjectionChannelKind::PublicView,
                       ProjectionChannelKind::FrameDraw,
                       ProjectionChannelKind::AudioPcm};
                if (!smask.empty()) {
                    sch.push_back(ProjectionChannelKind::StateMask);
                } else if (!cut_public_ranges.empty()) {
                    sch.push_back(ProjectionChannelKind::StateMask);
                    smask = cut_public_ranges;
                }
            }

            std::vector<std::string> pids = pair.separate.candidate_policy_ids;
            if (pids.empty()) {
                for (const auto& p : policies) pids.push_back(p.policy_id);
            }

            for (const auto& pid : pids) {
                const auto pit = policy_map.find(pid);
                if (pit == policy_map.end()) continue;
                const FollowUpPolicySpec& pol = *pit->second;
                const uint32_t horizon = (pol.max_ticks > 0u) ? pol.max_ticks : pair.separate.horizon_ticks;

                CanonicalPairObservation::PolicyTrace new_pt{};
                bool app_a = true, app_b = true;
                std::string perr_a, perr_b, pcode_a, pcode_b;
                const bool ok_a = runFollowUpFromCheckpoint(new_plugin, new_state_a, new_sum_a, new_pq_a,
                                                            pol.tape, horizon, false,
                                                            sch, smask, new_pt.trace_a, app_a, &perr_a, &pcode_a);
                const bool ok_b = runFollowUpFromCheckpoint(new_plugin, new_state_b, new_sum_b, new_pq_b,
                                                            pol.tape, horizon, false,
                                                            sch, smask, new_pt.trace_b, app_b, &perr_b, &pcode_b);
                const std::string op_code_new = !ok_a && isOperationalObligationError(pcode_a)
                    ? pcode_a
                    : (!ok_b && isOperationalObligationError(pcode_b) ? pcode_b : std::string());
                if (!op_code_new.empty()) {
                    if (four_run) {
                        old_plugin->destroyV3(old_state_a.data());
                        old_plugin->destroyV3(old_state_b.data());
                    }
                    new_plugin.destroyV3(new_state_a.data());
                    new_plugin.destroyV3(new_state_b.data());
                    return makeOperationalErr(
                        pair.pair_id, op_code_new,
                        "pair '" + pair.pair_id + "' policy '" + pid + "': " +
                            (!ok_a && isOperationalObligationError(pcode_a) ? perr_a : perr_b));
                }
                new_pt.applicable = ok_a && ok_b && app_a && app_b;
                obs.new_policy_traces[pid] = std::move(new_pt);

                if (four_run) {
                    CanonicalPairObservation::PolicyTrace old_pt{};
                    bool oapp_a = true, oapp_b = true;
                    std::string oerr_a, oerr_b, ocode_a, ocode_b;
                    const bool ook_a = runFollowUpFromCheckpoint(*old_plugin, old_state_a, old_sum_a, old_pq_a,
                                                                 pol.tape, horizon, false,
                                                                 sch, smask, old_pt.trace_a, oapp_a, &oerr_a, &ocode_a);
                    const bool ook_b = runFollowUpFromCheckpoint(*old_plugin, old_state_b, old_sum_b, old_pq_b,
                                                                 pol.tape, horizon, false,
                                                                 sch, smask, old_pt.trace_b, oapp_b, &oerr_b, &ocode_b);
                    const std::string op_code_old = !ook_a && isOperationalObligationError(ocode_a)
                        ? ocode_a
                        : (!ook_b && isOperationalObligationError(ocode_b) ? ocode_b : std::string());
                    if (!op_code_old.empty()) {
                        old_plugin->destroyV3(old_state_a.data());
                        old_plugin->destroyV3(old_state_b.data());
                        new_plugin.destroyV3(new_state_a.data());
                        new_plugin.destroyV3(new_state_b.data());
                        ObligationsVerifyResult err{};
                        err.ok            = false;
                        err.error_code    = op_code_old;
                        err.error_message = "pair '" + pair.pair_id + "' policy '" + pid + "': " +
                                            (!ook_a && isOperationalObligationError(ocode_a) ? oerr_a : oerr_b);
                        return err;
                    }
                    old_pt.applicable = ook_a && ook_b && oapp_a && oapp_b;
                    obs.old_policy_traces[pid] = std::move(old_pt);
                }
            }
        }
        } catch (const ObservationOverflowError& ovf) {
            obs.observation_overflow = true;
            obs.overflow_reason      = ovf.what();
        }

        if (four_run) {
            old_plugin->destroyV3(old_state_a.data());
            old_plugin->destroyV3(old_state_b.data());
        }
        new_plugin.destroyV3(new_state_a.data());
        new_plugin.destroyV3(new_state_b.data());

        observations.push_back(std::move(obs));
    }

    return verifyCanonicalObservations(observations, policy_costs, opts.enforce_old_separation);
}

// =========================================================================
// Declarative JSON Spec (`reify.obligations_spec/1`)
// =========================================================================
ObligationsVerifyResult ObligationsVerifier::verifyJsonSpec(
    const Json& spec,
    const GamePlugin* /*cli_new_plugin*/,
    const GamePlugin* /*cli_old_plugin*/) {
    if (!spec.isObject()) {
        throw std::runtime_error("obligations: spec root must be a JSON object");
    }

    std::vector<SetCoverPolicyCost> policy_costs;
    if (spec.has("policies") && spec.at("policies").isArray()) {
        for (const auto& p : spec.at("policies").asArray()) {
            const std::string pid = p.at("policy_id").asString();
            const uint64_t cost   = p.has("cost") ? std::max<uint64_t>(1ULL, p.at("cost").asU64()) : 1ULL;
            policy_costs.push_back(SetCoverPolicyCost{pid, cost});
        }
    }

    if (!spec.has("pairs") || !spec.at("pairs").isArray()) {
        throw std::runtime_error("obligations: spec requires 'pairs' array");
    }
    if (spec.at("pairs").asArray().empty()) {
        throw std::runtime_error("obligations: spec 'pairs' array must not be empty");
    }

    std::vector<CanonicalPairObservation> observations;
    for (const auto& po : spec.at("pairs").asArray()) {
        CanonicalPairObservation obs{};
        obs.pair_id       = po.at("pair_id").asString();
        obs.retired       = po.has("retired") ? po.at("retired").asBool() : false;
        obs.retired_reason = po.has("retired_reason") ? po.at("retired_reason").asString() : std::string();
        obs.reachable     = po.has("reachable") ? po.at("reachable").asBool() : true;
        obs.unreachable_reason = po.has("unreachable_reason") ? po.at("unreachable_reason").asString() : std::string();
        obs.four_run_mode    = po.has("four_run_mode") ? po.at("four_run_mode").asBool() : false;
        obs.separate_enabled = po.has("separate_enabled") ? po.at("separate_enabled").asBool() : true;
        const bool pair_single_trace = po.has("single_trace") && po.at("single_trace").asBool();

        if (!pair_single_trace && (po.has("keep_a") != po.has("keep_b"))) {
            throw std::runtime_error("obligations: pair '" + obs.pair_id +
                                     "' must provide both keep_a and keep_b (or set single_trace:true)");
        }
        if (po.has("keep_a")) obs.keep_a = parseChannelMapJson(po.at("keep_a"));
        if (po.has("keep_b")) obs.keep_b = parseChannelMapJson(po.at("keep_b"));

        auto parsePolicyTraces = [&](const char* key, std::map<std::string, CanonicalPairObservation::PolicyTrace>& dst) {
            if (!po.has(key) || !po.at(key).isObject()) return;
            for (const auto& [pid, pobj] : po.at(key).asObject()) {
                CanonicalPairObservation::PolicyTrace pt{};
                pt.applicable = pobj.has("applicable") ? pobj.at("applicable").asBool() : true;
                const bool allow_single = pair_single_trace ||
                                          (pobj.has("single_trace") && pobj.at("single_trace").asBool());
                if (pt.applicable && !allow_single) {
                    if (!pobj.has("trace_a") || !pobj.has("trace_b")) {
                        throw std::runtime_error("obligations: pair '" + obs.pair_id + "' policy '" + pid +
                                                 "' requires both trace_a and trace_b (set single_trace:true for single-trace mode)");
                    }
                }
                if (pobj.has("trace_a")) pt.trace_a = parseChannelMapJson(pobj.at("trace_a"));
                if (pobj.has("trace_b")) pt.trace_b = parseChannelMapJson(pobj.at("trace_b"));
                dst[pid] = std::move(pt);
            }
        };

        parsePolicyTraces("new_policy_traces", obs.new_policy_traces);
        parsePolicyTraces("old_policy_traces", obs.old_policy_traces);
        if (!obs.old_policy_traces.empty()) obs.four_run_mode = true;

        observations.push_back(std::move(obs));
    }

    const bool enforce_old_sep = spec.has("enforce_old_separation") && spec.at("enforce_old_separation").asBool();
    return verifyCanonicalObservations(observations, policy_costs, enforce_old_sep);
}

} // namespace ae::verify
