// engine/modules/verify/src/verify/deadline_analyzer.cpp
// Latest-Feasible-Decision Deadline Back-Calculator (`reify deadline`).
// Zero aesthetic/value scoring: pure canonical 0-bit observation diff + exact L_safe / L_limit math.

#include "ae/verify/deadline_analyzer.hpp"

#include "ae/core/canonical_timeline.hpp"
#include "ae/core/hash.hpp"
#include "ae/sha256.hpp"

#include <algorithm>
#include <bit>
#include <cmath>
#include <cstring>
#include <filesystem>
#include <limits>
#include <map>
#include <set>
#include <sstream>
#include <stdexcept>
#include <utility>

#if !defined(_WIN32)
#include <dlfcn.h>
#endif

namespace ae::verify {

namespace {

constexpr size_t kMaxWitnessHexBytes = 16u;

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
        throw std::runtime_error("deadline: hex string must have even number of nibbles: " + s);
    }
    auto nibble = [&](char c) -> uint8_t {
        if (c >= '0' && c <= '9') return static_cast<uint8_t>(c - '0');
        if (c >= 'a' && c <= 'f') return static_cast<uint8_t>(10 + (c - 'a'));
        if (c >= 'A' && c <= 'F') return static_cast<uint8_t>(10 + (c - 'A'));
        throw std::runtime_error("deadline: invalid hex character in: " + s);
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

int64_t saturatingMulAdd(int64_t base, uint64_t idx, int64_t period, int64_t lead) noexcept {
    const __int128 acc = static_cast<__int128>(base)
                       + static_cast<__int128>(idx) * static_cast<__int128>(period)
                       - static_cast<__int128>(lead);
    if (acc > static_cast<__int128>(std::numeric_limits<int64_t>::max())) {
        return std::numeric_limits<int64_t>::max();
    }
    if (acc < static_cast<__int128>(std::numeric_limits<int64_t>::min())) {
        return std::numeric_limits<int64_t>::min();
    }
    return static_cast<int64_t>(acc);
}

int64_t saturatingSub(int64_t a, int64_t b) noexcept {
    const __int128 d = static_cast<__int128>(a) - static_cast<__int128>(b);
    if (d > static_cast<__int128>(std::numeric_limits<int64_t>::max())) {
        return std::numeric_limits<int64_t>::max();
    }
    if (d < static_cast<__int128>(std::numeric_limits<int64_t>::min())) {
        return std::numeric_limits<int64_t>::min();
    }
    return static_cast<int64_t>(d);
}

// Canonical byte-exact AeFrameRecorderV3 collector for build_frame channel diffs.
struct CanonicalFrameByteCollector {
    std::vector<uint8_t> bytes;

    void reset() { bytes.clear(); }

    static int onCamera(void* ctx, const AeFrameCameraV3* cam) {
        if (!ctx || !cam) return AE_V3_ERR_INVALID_ARG;
        auto* c = static_cast<CanonicalFrameByteCollector*>(ctx);
        appendLe32(c->bytes, 1u);
        appendBytes(c->bytes, cam, sizeof(*cam));
        return AE_V3_OK;
    }
    static int onInst3D(void* ctx, const AeFrameInstance3DV3* inst) {
        if (!ctx || !inst) return AE_V3_ERR_INVALID_ARG;
        auto* c = static_cast<CanonicalFrameByteCollector*>(ctx);
        appendLe32(c->bytes, 2u);
        appendBytes(c->bytes, inst, sizeof(*inst));
        return AE_V3_OK;
    }
    static int onLight(void* ctx, const AeFrameLightV3* l) {
        if (!ctx || !l) return AE_V3_ERR_INVALID_ARG;
        auto* c = static_cast<CanonicalFrameByteCollector*>(ctx);
        appendLe32(c->bytes, 3u);
        appendBytes(c->bytes, l, sizeof(*l));
        return AE_V3_OK;
    }
    static int onRect2D(void* ctx, const AeFrame2DRectV3* r) {
        if (!ctx || !r) return AE_V3_ERR_INVALID_ARG;
        auto* c = static_cast<CanonicalFrameByteCollector*>(ctx);
        appendLe32(c->bytes, 4u);
        appendBytes(c->bytes, r, sizeof(*r));
        return AE_V3_OK;
    }
    static int onImage2D(void* ctx, const AeFrame2DImageV3* img) {
        if (!ctx || !img) return AE_V3_ERR_INVALID_ARG;
        auto* c = static_cast<CanonicalFrameByteCollector*>(ctx);
        appendLe32(c->bytes, 5u);
        appendBytes(c->bytes, img, sizeof(*img));
        return AE_V3_OK;
    }
    static int onText2D(void* ctx, const AeFrame2DTextV3* txt, const char* utf8) {
        if (!ctx || !txt) return AE_V3_ERR_INVALID_ARG;
        auto* c = static_cast<CanonicalFrameByteCollector*>(ctx);
        appendLe32(c->bytes, 6u);
        appendBytes(c->bytes, txt, sizeof(*txt));
        if (utf8 && txt->text_byte_len > 0u) {
            appendBytes(c->bytes, utf8, txt->text_byte_len);
        }
        return AE_V3_OK;
    }
    static int onAudio(void* ctx, const AeAudioEventV3* ev) {
        if (!ctx || !ev) return AE_V3_ERR_INVALID_ARG;
        auto* c = static_cast<CanonicalFrameByteCollector*>(ctx);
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

std::string hashSampleStream(const std::vector<std::vector<uint8_t>>& samples) {
    Sha256 sha;
    const uint64_t cnt = static_cast<uint64_t>(samples.size());
    uint8_t hdr[8];
    for (uint32_t i = 0u; i < 8u; ++i) hdr[i] = static_cast<uint8_t>((cnt >> (i * 8u)) & 0xFFu);
    sha.update(hdr, sizeof(hdr));
    for (const auto& s : samples) {
        const uint64_t sz = static_cast<uint64_t>(s.size());
        uint8_t len_buf[8];
        for (uint32_t i = 0u; i < 8u; ++i) len_buf[i] = static_cast<uint8_t>((sz >> (i * 8u)) & 0xFFu);
        sha.update(len_buf, sizeof(len_buf));
        if (!s.empty()) sha.update(s.data(), s.size());
    }
    const auto d = sha.finalBytes();
    return Sha256::toHex(d.data(), d.size());
}

AeCutChannelKindV1 parseChannelKind(const std::string& name) {
    if (name == "state_field" || name == "state") return AE_CUT_CHANNEL_STATE_FIELD;
    if (name == "frame_draw" || name == "frame") return AE_CUT_CHANNEL_FRAME_DRAW;
    if (name == "audio_pcm" || name == "audio") return AE_CUT_CHANNEL_AUDIO_PCM;
    if (name == "net_projection" || name == "net") return AE_CUT_CHANNEL_NET_PROJECTION;
    if (name == "effect_intent" || name == "effect") return AE_CUT_CHANNEL_EFFECT_INTENT;
    if (name == "kinematic_socket" || name == "socket") return AE_CUT_CHANNEL_KINEMATIC_SOCKET;
    throw std::runtime_error("deadline: unknown channel_kind '" + name + "'");
}

AeCutZoneV1 parseZone(const std::string& name) {
    if (name == "zone_a" || name == "A" || name == "a") return AE_CUT_ZONE_A;
    if (name == "zone_b" || name == "B" || name == "b") return AE_CUT_ZONE_B;
    if (name == "zone_d" || name == "D" || name == "d") return AE_CUT_ZONE_D;
    throw std::runtime_error("deadline: unknown zone '" + name + "'");
}

struct CapturedPluginTrace {
    std::vector<std::vector<uint8_t>> state_bytes;
    std::vector<std::vector<std::vector<uint8_t>>> field_bytes; // [field_idx][tick]
    std::vector<std::vector<uint8_t>> frame_bytes;
    std::vector<float>                stereo_pcm;
    uint32_t                          tick_hz          = 60u;
    uint32_t                          sample_hz        = 48000u;
    uint64_t                          samples_per_tick = 800ULL;
    int64_t                           tick_ns          = 16666667;
};

CapturedPluginTrace runPluginTrace(const GamePlugin& plugin,
                                   const InputTapeV3Data& tape,
                                   const ProbedCutDescriptor& cut_desc,
                                   const PluginDeadlineRunOptions& opts,
                                   uint32_t total_ticks) {
    CapturedPluginTrace trace{};
    const AeGameSpecV3& spec = plugin.v3Spec();
    const AeGameV3* api = plugin.v3Api();
    if (!api) throw std::runtime_error("deadline: plugin is not loaded");

    ae::core::RationalClockInfo clk{};
    const ae::core::CanonicalError clk_err = ae::core::validateRationalClock(spec.clock, &clk);
    if (!clk_err.ok) {
        throw std::runtime_error("deadline: invalid plugin rational clock: " + clk_err.formatted());
    }
    trace.tick_hz          = clk.tick_hz;
    trace.sample_hz        = clk.sample_hz;
    trace.samples_per_tick = clk.samples_per_tick;
    trace.tick_ns          = clk.tick_ns;

    const uint64_t seed = opts.override_seed ? opts.seed : tape.header.seed;
    AlignedStateBuffer state(plugin.stateBytes(), plugin.stateAlign());
    AlignedStateBuffer prev_state(plugin.stateBytes(), plugin.stateAlign());

    const int crc = plugin.createV3(
        seed,
        opts.config_bytes.empty() ? nullptr : opts.config_bytes.data(),
        static_cast<uint32_t>(opts.config_bytes.size()),
        opts.data_pack_bytes.empty() ? nullptr : opts.data_pack_bytes.data(),
        static_cast<uint32_t>(opts.data_pack_bytes.size()),
        state.data());
    if (crc != AE_V3_OK) {
        throw std::runtime_error("deadline: createV3 failed with code " + std::to_string(crc));
    }

    if (cut_desc.present && cut_desc.valid && !cut_desc.fields.empty()) {
        trace.field_bytes.resize(cut_desc.fields.size());
    }

    // Group ALL events (including host-control speed events) by 0-based input tick,
    // matching CanonicalTapeStepperV3 (canonical_timeline.cpp:670-715).
    std::map<uint64_t, std::vector<AeInputEventV3>> by_tick;
    for (const auto& ev : tape.events) {
        by_tick[ev.tick].push_back(ev);
    }

    AeHostSpeedV3 speed = ae_host_speed_v3_make(1u, 1u);
    if (tape.header.speed_den != 0u || tape.header.speed_num != 0u) {
        const auto serr = ae::core::validateHostSpeedV3(tape.header.speed_num, tape.header.speed_den, &speed);
        if (!serr.ok) {
            plugin.destroyV3(state.data());
            throw std::runtime_error("deadline: invalid tape header speed: " + serr.formatted());
        }
    }

    PausedCommandQueue paused_queue;
    std::vector<AeCommandResultV3> cmd_results;
    CanonicalFrameByteCollector frame_col;
    std::vector<float> tick_pcm;

    for (uint32_t t = 0u; t < total_ticks; ++t) {
        std::vector<AeInputEventV3> tick_events;
        if (auto it = by_tick.find(static_cast<uint64_t>(t)); it != by_tick.end()) {
            for (const auto& ev : it->second) {
                if (ev.source == ae::core::kTapeSourceHostControl) {
                    if (ev.action == ae::core::kTapeHostActionSpeed) {
                        AeHostSpeedV3 decoded{};
                        const auto derr = ae::core::decodeTapeSpeedEventV3(ev, decoded);
                        if (!derr.ok) {
                            plugin.destroyV3(state.data());
                            throw std::runtime_error("deadline: invalid speed event at tick " +
                                                     std::to_string(t) + ": " + derr.formatted());
                        }
                        speed = decoded;
                    }
                    continue;
                }
                tick_events.push_back(ev);
            }
        }

        // Canonical 0/1 PAUSED semantics (canonical_timeline.cpp:702-714):
        // if speed remains 0/1 after host-control events at tick t, halt cleanly without fabricating 1/1.
        if (speed.speed_num == 0u) {
            break;
        }

        std::memcpy(prev_state.data(), state.data(), state.size());

        AeStepSummaryV3 summary{};
        cmd_results.clear();
        const int src = plugin.stepWithPausedQueue(
            state.data(),
            tick_events.empty() ? nullptr : tick_events.data(),
            static_cast<uint32_t>(tick_events.size()),
            tape.payload_bytes.empty() ? nullptr : tape.payload_bytes.data(),
            static_cast<uint32_t>(tape.payload_bytes.size()),
            speed,
            paused_queue,
            &summary,
            cmd_results);
        if (src != AE_V3_OK) {
            plugin.destroyV3(state.data());
            throw std::runtime_error("deadline: stepV3 failed at tick " + std::to_string(t) +
                                     " with code " + std::to_string(src));
        }

        if (opts.capture_state) {
            std::vector<uint8_t> snap(state.data(), state.data() + state.size());
            trace.state_bytes.push_back(std::move(snap));

            if (cut_desc.present && cut_desc.valid) {
                for (size_t fi = 0u; fi < cut_desc.fields.size(); ++fi) {
                    const AeStateFieldDescV1& fd = cut_desc.fields[fi];
                    const uint32_t elem_sz = ae_cut_v1_scalar_byte_size(fd.scalar_type);
                    std::vector<uint8_t> fbytes;
                    fbytes.reserve(static_cast<size_t>(fd.element_count) * static_cast<size_t>(elem_sz));
                    for (uint32_t ei = 0u; ei < fd.element_count; ++ei) {
                        const size_t off = static_cast<size_t>(fd.byte_offset) +
                                           static_cast<size_t>(ei) * static_cast<size_t>(fd.stride_bytes);
                        appendBytes(fbytes, state.data() + off, elem_sz);
                    }
                    trace.field_bytes[fi].push_back(std::move(fbytes));
                }
            }
        }

        if (opts.capture_frame) {
            frame_col.reset();
            AeFrameRecorderV3 rec = frame_col.makeRecorder();
            const int brc = plugin.buildFrameV3(state.data(), prev_state.data(), 1.0, &rec, &frame_col);
            if (brc != AE_V3_OK) {
                plugin.destroyV3(state.data());
                throw std::runtime_error("deadline: buildFrameV3 failed at tick " + std::to_string(t) +
                                         " with code " + std::to_string(brc));
            }
            trace.frame_bytes.push_back(frame_col.bytes);
        }

        if (opts.capture_audio_pcm && api->synth_audio_block && trace.samples_per_tick > 0ULL) {
            tick_pcm.assign(static_cast<size_t>(trace.samples_per_tick) * 2u, 0.0f);
            const uint64_t start_sample = static_cast<uint64_t>(t) * trace.samples_per_tick;
            const int arc = api->synth_audio_block(
                state.data(),
                start_sample,
                static_cast<uint32_t>(trace.samples_per_tick),
                trace.sample_hz,
                tick_pcm.data());
            if (arc != AE_V3_OK) {
                plugin.destroyV3(state.data());
                throw std::runtime_error("deadline: synth_audio_block failed at tick " + std::to_string(t) +
                                         " with code " + std::to_string(arc));
            }
            trace.stereo_pcm.insert(trace.stereo_pcm.end(), tick_pcm.begin(), tick_pcm.end());
        }
    }

    plugin.destroyV3(state.data());
    return trace;
}

} // namespace

// =========================================================================
// ChannelTimingConfig
// =========================================================================
int64_t ChannelTimingConfig::deadlineAt(uint64_t sample_index) const noexcept {
    if (sample_index < explicit_deadlines_ns.size()) {
        return explicit_deadlines_ns[static_cast<size_t>(sample_index)];
    }
    return saturatingMulAdd(base_deadline_ns, sample_index, sample_period_ns, submit_lead_ns);
}

int64_t ChannelTimingConfig::cMinAt(uint64_t sample_index) const noexcept {
    if (sample_index < explicit_c_min_ns.size()) {
        return explicit_c_min_ns[static_cast<size_t>(sample_index)];
    }
    return c_min_ns;
}

int64_t ChannelTimingConfig::cMaxAt(uint64_t sample_index) const noexcept {
    if (sample_index < explicit_c_max_ns.size()) {
        return explicit_c_max_ns[static_cast<size_t>(sample_index)];
    }
    return c_max_ns;
}

// =========================================================================
// ChannelStreamPair factories
// =========================================================================
ChannelStreamPair ChannelStreamPair::makeFloat32Channel(
    ChannelTimingConfig timing,
    const std::vector<float>& samples_a_f32,
    const std::vector<float>& samples_b_f32) {
    ChannelStreamPair pair{};
    pair.timing = std::move(timing);
    pair.samples_a.reserve(samples_a_f32.size());
    pair.samples_b.reserve(samples_b_f32.size());
    for (float v : samples_a_f32) {
        std::vector<uint8_t> b;
        b.reserve(4u);
        appendLe32(b, std::bit_cast<uint32_t>(v));
        pair.samples_a.push_back(std::move(b));
    }
    for (float v : samples_b_f32) {
        std::vector<uint8_t> b;
        b.reserve(4u);
        appendLe32(b, std::bit_cast<uint32_t>(v));
        pair.samples_b.push_back(std::move(b));
    }
    return pair;
}

ChannelStreamPair ChannelStreamPair::makeStereoPcmBlockChannel(
    ChannelTimingConfig timing,
    const std::vector<float>& stereo_a,
    const std::vector<float>& stereo_b,
    uint32_t block_frames) {
    if (block_frames == 0u) {
        throw std::invalid_argument("deadline: audio block_frames must be > 0");
    }
    ChannelStreamPair pair{};
    pair.timing = std::move(timing);
    const size_t floats_per_block = static_cast<size_t>(block_frames) * 2u;

    auto slice = [&](const std::vector<float>& src, std::vector<std::vector<uint8_t>>& dst) {
        for (size_t off = 0u; off < src.size(); off += floats_per_block) {
            const size_t cnt = std::min(floats_per_block, src.size() - off);
            std::vector<uint8_t> blk;
            blk.reserve(cnt * 4u);
            for (size_t i = 0u; i < cnt; ++i) {
                appendLe32(blk, std::bit_cast<uint32_t>(src[off + i]));
            }
            dst.push_back(std::move(blk));
        }
    };
    slice(stereo_a, pair.samples_a);
    slice(stereo_b, pair.samples_b);
    return pair;
}

// =========================================================================
// JSON Serializers (Deterministic RFC 8259 — exact integers & hex witnesses)
// =========================================================================
Json ChannelDivergenceReport::toJson() const {
    Json o = Json::object();
    o["port_id"]                = static_cast<int64_t>(port_id);
    o["channel_name"]           = channel_name;
    o["channel_kind"]           = std::string(ae_cut_v1_channel_kind_name(static_cast<uint8_t>(channel_kind)));
    o["zone"]                   = std::string(ae_cut_v1_zone_name(static_cast<uint8_t>(zone)));
    o["samples_a_count"]        = samples_a_count;
    o["samples_b_count"]        = samples_b_count;
    o["samples_compared"]       = samples_compared;
    o["length_mismatch"]        = length_mismatch;
    o["diverged"]               = diverged;
    o["wcet_proved"]            = wcet_proved;
    o["shared_queue"]           = shared_queue;
    o["queue_group_id"]         = static_cast<int64_t>(queue_group_id);
    o["stream_a_sha256"]        = stream_a_sha256;
    o["stream_b_sha256"]        = stream_b_sha256;
    if (diverged) {
        o["first_diff_sample"]      = first_diff_sample;
        o["last_diff_sample"]       = last_diff_sample;
        o["diff_sample_count"]      = diff_sample_count;
        o["first_diff_byte_offset"] = first_diff_byte_offset;
        o["first_diff_hex_a"]       = first_diff_hex_a;
        o["first_diff_hex_b"]       = first_diff_hex_b;
        o["first_diff_deadline_ns"] = first_diff_deadline_ns;
        o["channel_l_safe_ns"]      = channel_l_safe_ns;
        o["channel_l_limit_ns"]     = channel_l_limit_ns;
        o["critical_sample_safe"]   = critical_sample_safe;
        o["critical_sample_limit"]  = critical_sample_limit;
    }
    return o;
}

Json DeadlineAnalysisResult::toJson() const {
    Json o = Json::object();
    o["protocol"]                    = "reify.deadline/1";
    o["value_scoring"]               = "none";
    o["ok"]                          = ok;
    if (!ok) {
        o["error_code"]    = error_code;
        o["error_message"] = error_message;
    }
    o["confidence"]                  = std::string(ae_cut_v1_confidence_name(static_cast<uint32_t>(confidence)));
    o["has_cut_desc"]                = has_cut_desc;
    o["cut_rules_identity_hash"]     = hexU64(cut_rules_identity_hash);
    o["has_divergence"]              = has_divergence;
    o["unconstrained"]               = unconstrained;
    o["all_bottleneck_wcet_proved"]  = all_bottleneck_wcet_proved;
    o["guaranteed"]                  = all_bottleneck_wcet_proved;
    o["has_shared_queue_contention"] = has_shared_queue_contention;
    o["l_safe_status"]               = l_safe_status;
    if (has_divergence) {
        o["l_safe_ns"]  = l_safe_ns;
        o["l_limit_ns"] = l_limit_ns;
        Json bs = Json::object();
        bs["channel"]        = dominant_bottleneck_safe_channel;
        bs["sample_index"]   = dominant_bottleneck_safe_sample;
        bs["l_safe_ns"]      = l_safe_ns;
        o["dominant_bottleneck_safe"] = std::move(bs);

        Json bl = Json::object();
        bl["channel"]        = dominant_bottleneck_limit_channel;
        bl["sample_index"]   = dominant_bottleneck_limit_sample;
        bl["l_limit_ns"]     = l_limit_ns;
        o["dominant_bottleneck_limit"] = std::move(bl);
    }
    if (has_target_decision) {
        o["target_decision_ns"] = target_decision_ns;
        o["target_verdict"]     = target_verdict;
    }

    Json arr = Json::array();
    for (const auto& ch : channels) {
        arr.push(ch.toJson());
    }
    o["channel_count"] = static_cast<int64_t>(channels.size());
    o["channels"]      = std::move(arr);
    return o;
}

// =========================================================================
// Probe optional `ae_cut_v1_entry` symbol
// =========================================================================
ProbedCutDescriptor DeadlineAnalyzer::probePluginCutDesc(const GamePlugin& plugin) {
    ProbedCutDescriptor out{};
    if (!plugin.loaded() || plugin.path().empty()) return out;
#if !defined(_WIN32)
    std::string resolved_path = plugin.path();
    {
        std::error_code ec;
        const std::filesystem::path p(resolved_path);
        const bool has_sep = (resolved_path.find('/') != std::string::npos || resolved_path.find('\\') != std::string::npos);
        if (has_sep || std::filesystem::exists(p, ec)) {
            const std::filesystem::path abs_p = std::filesystem::absolute(p, ec);
            if (!ec) {
                std::error_code ec2;
                const std::filesystem::path can_p = std::filesystem::weakly_canonical(abs_p, ec2);
                resolved_path = (!ec2 && !can_p.empty()) ? can_p.string() : abs_p.string();
            }
        }
    }
    void* handle = ::dlopen(resolved_path.c_str(), RTLD_LAZY | RTLD_LOCAL);
    if (!handle) return out;
    void* sym = ::dlsym(handle, AE_CUT_V1_SYMBOL);
    if (!sym) {
        ::dlclose(handle);
        return out;
    }
    out.present = true;
    auto entry_fn = reinterpret_cast<AeCutV1EntryFn>(sym);
    const AeCutDescV1* desc = entry_fn ? entry_fn() : nullptr;
    out.validation_rc = ae_cut_v1_validate(desc, plugin.v3Api());
    if (out.validation_rc == AE_CUT_OK && desc) {
        out.valid                 = true;
        out.rules_identity_hash   = desc->rules_identity_hash;
        out.compiler_profile_hash = desc->compiler_profile_hash;
        out.state_schema_version  = desc->state_schema_version;
        out.state_bytes           = desc->state_bytes;
        out.default_confidence    = static_cast<AeCutConfidenceV1>(desc->default_confidence);
        if (desc->field_count > 0u && desc->fields) {
            out.fields.assign(desc->fields, desc->fields + desc->field_count);
        }
        if (desc->port_count > 0u && desc->ports) {
            out.ports.assign(desc->ports, desc->ports + desc->port_count);
        }
        if (desc->kernel_count > 0u && desc->kernels) {
            out.kernels.assign(desc->kernels, desc->kernels + desc->kernel_count);
        }
    }
    ::dlclose(handle);
#endif
    return out;
}

// =========================================================================
// Core multi-channel analyzer
// =========================================================================
DeadlineAnalysisResult DeadlineAnalyzer::analyzeStreams(
    const std::vector<ChannelStreamPair>& streams,
    const DeadlineAnalysisOptions& opts) {
    DeadlineAnalysisResult res{};
    res.confidence              = opts.confidence;
    res.has_cut_desc            = opts.has_cut_desc;
    res.cut_rules_identity_hash = opts.cut_rules_identity_hash;
    res.has_target_decision     = opts.target_decision_ns.has_value();
    if (opts.target_decision_ns.has_value()) {
        res.target_decision_ns = *opts.target_decision_ns;
    }

    // Validate timing invariants: 0 <= C_min <= C_max on every channel and explicit per-sample bound.
    for (const auto& st : streams) {
        if (st.timing.c_min_ns < 0 || st.timing.c_max_ns < 0 || st.timing.c_min_ns > st.timing.c_max_ns) {
            res.ok            = false;
            res.error_code    = "INVALID_COST_BOUNDS";
            res.error_message = "Channel '" + st.timing.channel_name + "' has negative or inverted cost bounds (require 0 <= c_min_ns <= c_max_ns)";
            res.l_safe_status = "unconstrained";
            res.target_verdict = "not_requested";
            return res;
        }
        for (int64_t v : st.timing.explicit_c_min_ns) {
            if (v < 0) {
                res.ok            = false;
                res.error_code    = "INVALID_COST_BOUNDS";
                res.error_message = "Channel '" + st.timing.channel_name + "' has negative explicit_c_min_ns";
                res.l_safe_status = "unconstrained";
                res.target_verdict = "not_requested";
                return res;
            }
        }
        for (int64_t v : st.timing.explicit_c_max_ns) {
            if (v < 0) {
                res.ok            = false;
                res.error_code    = "INVALID_COST_BOUNDS";
                res.error_message = "Channel '" + st.timing.channel_name + "' has negative explicit_c_max_ns";
                res.l_safe_status = "unconstrained";
                res.target_verdict = "not_requested";
                return res;
            }
        }
    }

    // Track shared-queue contention across diverging channels
    std::map<uint32_t, uint32_t> diverging_per_queue_group;

    bool    any_diverged = false;
    bool    any_missing_wcet_cost = false;
    int64_t global_l_safe = std::numeric_limits<int64_t>::max();
    int64_t global_l_limit = std::numeric_limits<int64_t>::max();

    std::string dom_safe_ch;
    uint64_t    dom_safe_sample = 0ULL;
    bool        dom_safe_wcet_proved = true;

    std::string dom_limit_ch;
    uint64_t    dom_limit_sample = 0ULL;

    res.channels.reserve(streams.size());

    for (const auto& st : streams) {
        ChannelDivergenceReport rep{};
        rep.port_id          = st.timing.port_id;
        rep.channel_name     = st.timing.channel_name.empty()
                                   ? std::string(ae_cut_v1_channel_kind_name(static_cast<uint8_t>(st.timing.channel_kind)))
                                   : st.timing.channel_name;
        rep.channel_kind     = st.timing.channel_kind;
        rep.zone             = st.timing.zone;
        rep.samples_a_count  = static_cast<uint64_t>(st.samples_a.size());
        rep.samples_b_count  = static_cast<uint64_t>(st.samples_b.size());
        const size_t max_cnt = std::max(st.samples_a.size(), st.samples_b.size());
        rep.samples_compared = static_cast<uint64_t>(max_cnt);
        rep.length_mismatch  = (st.samples_a.size() != st.samples_b.size());
        rep.wcet_proved      = st.timing.wcet_proved;
        rep.shared_queue     = st.timing.shared_queue;
        rep.queue_group_id   = st.timing.queue_group_id;
        rep.stream_a_sha256  = hashSampleStream(st.samples_a);
        rep.stream_b_sha256  = hashSampleStream(st.samples_b);

        int64_t ch_l_safe  = std::numeric_limits<int64_t>::max();
        int64_t ch_l_limit = std::numeric_limits<int64_t>::max();
        bool    ch_missing_wcet_cost = false;

        for (size_t i = 0u; i < max_cnt; ++i) {
            const bool has_a = (i < st.samples_a.size());
            const bool has_b = (i < st.samples_b.size());
            bool diff = false;
            size_t diff_off = 0u;

            if (!has_a || !has_b) {
                diff = true;
                diff_off = 0u;
            } else {
                const auto& ba = st.samples_a[i];
                const auto& bb = st.samples_b[i];
                const size_t min_len = std::min(ba.size(), bb.size());
                size_t k = 0u;
                while (k < min_len && ba[k] == bb[k]) ++k;
                if (k < min_len || ba.size() != bb.size()) {
                    diff = true;
                    diff_off = k;
                }
            }

            if (!diff) continue;

            const uint64_t idx = static_cast<uint64_t>(i);
            const int64_t  d_ns = st.timing.deadlineAt(idx);
            const int64_t  c_min = st.timing.cMinAt(idx);
            const int64_t  c_max = st.timing.cMaxAt(idx);
            if (c_min < 0 || c_max < 0 || c_min > c_max) {
                res.ok            = false;
                res.error_code    = "INVALID_COST_BOUNDS";
                res.error_message = "Channel '" + rep.channel_name + "' sample " + std::to_string(idx) +
                                    " has negative or inverted cost bounds (require 0 <= c_min_ns <= c_max_ns)";
                res.l_safe_status = "unconstrained";
                res.target_verdict = "not_requested";
                return res;
            }
            if (rep.wcet_proved && c_max <= 0) {
                // Invariant: unbacked wcet_proved with zero/non-positive WCET cost bound must never be trusted.
                ch_missing_wcet_cost = true;
            }
            const int64_t  ls = saturatingSub(d_ns, c_max);
            const int64_t  ll = saturatingSub(d_ns, c_min);

            if (!rep.diverged) {
                rep.diverged               = true;
                rep.first_diff_sample      = idx;
                rep.first_diff_byte_offset = static_cast<uint64_t>(diff_off);
                rep.first_diff_deadline_ns = d_ns;
                if (has_a && diff_off < st.samples_a[i].size()) {
                    const size_t take = std::min(kMaxWitnessHexBytes, st.samples_a[i].size() - diff_off);
                    rep.first_diff_hex_a = bytesToHex(st.samples_a[i].data() + diff_off, take);
                } else {
                    rep.first_diff_hex_a = "0x";
                }
                if (has_b && diff_off < st.samples_b[i].size()) {
                    const size_t take = std::min(kMaxWitnessHexBytes, st.samples_b[i].size() - diff_off);
                    rep.first_diff_hex_b = bytesToHex(st.samples_b[i].data() + diff_off, take);
                } else {
                    rep.first_diff_hex_b = "0x";
                }
            }

            rep.last_diff_sample = idx;
            ++rep.diff_sample_count;

            if (ls < ch_l_safe) {
                ch_l_safe = ls;
                rep.critical_sample_safe = idx;
            }
            if (ll < ch_l_limit) {
                ch_l_limit = ll;
                rep.critical_sample_limit = idx;
            }
        }

        if (rep.diverged) {
            if (ch_missing_wcet_cost) {
                rep.wcet_proved = false;
                any_missing_wcet_cost = true;
            }
            rep.channel_l_safe_ns  = ch_l_safe;
            rep.channel_l_limit_ns = ch_l_limit;

            if (rep.shared_queue) {
                ++diverging_per_queue_group[rep.queue_group_id];
            }

            if (!any_diverged || ch_l_safe < global_l_safe) {
                global_l_safe        = ch_l_safe;
                dom_safe_ch          = rep.channel_name;
                dom_safe_sample      = rep.critical_sample_safe;
                dom_safe_wcet_proved = rep.wcet_proved;
            } else if (ch_l_safe == global_l_safe) {
                // Order-independent symmetric AND across ALL channels tied at the minimum safe deadline,
                // plus deterministic lexicographical tie-break for the reported dominant channel.
                dom_safe_wcet_proved = dom_safe_wcet_proved && rep.wcet_proved;
                if (rep.critical_sample_safe < dom_safe_sample ||
                    (rep.critical_sample_safe == dom_safe_sample && rep.channel_name < dom_safe_ch)) {
                    dom_safe_ch     = rep.channel_name;
                    dom_safe_sample = rep.critical_sample_safe;
                }
            }

            const bool better_limit =
                !any_diverged ||
                (ch_l_limit < global_l_limit) ||
                (ch_l_limit == global_l_limit && rep.critical_sample_limit < dom_limit_sample) ||
                (ch_l_limit == global_l_limit && rep.critical_sample_limit == dom_limit_sample &&
                 rep.channel_name < dom_limit_ch);

            if (better_limit) {
                global_l_limit   = ch_l_limit;
                dom_limit_ch     = rep.channel_name;
                dom_limit_sample = rep.critical_sample_limit;
            }

            any_diverged = true;
        }

        res.channels.push_back(std::move(rep));
    }

    bool all_diverged_wcet_proved = any_diverged;
    for (const auto& chRep : res.channels) {
        if (chRep.diverged && !chRep.wcet_proved) {
            all_diverged_wcet_proved = false;
            break;
        }
    }

    for (const auto& [_, cnt] : diverging_per_queue_group) {
        if (cnt > 1u) {
            res.has_shared_queue_contention = true;
            break;
        }
    }

    res.has_divergence = any_diverged;
    res.unconstrained  = !any_diverged;

    if (!any_diverged) {
        res.l_safe_status              = "unconstrained";
        res.all_bottleneck_wcet_proved = false;
        res.target_verdict             = res.has_target_decision ? "unconstrained" : "not_requested";
    } else {
        res.l_safe_ns                        = global_l_safe;
        res.l_limit_ns                       = global_l_limit;
        res.dominant_bottleneck_safe_channel = dom_safe_ch;
        res.dominant_bottleneck_safe_sample  = dom_safe_sample;
        res.dominant_bottleneck_limit_channel = dom_limit_ch;
        res.dominant_bottleneck_limit_sample  = dom_limit_sample;
        // Every divergent channel must have verified positive WCET before guaranteeing L_safe.
        res.all_bottleneck_wcet_proved       = all_diverged_wcet_proved && dom_safe_wcet_proved && !res.has_shared_queue_contention;
        if (res.all_bottleneck_wcet_proved) {
            res.l_safe_status = "guaranteed";
        } else if (any_missing_wcet_cost) {
            res.l_safe_status = "unverified_missing_wcet_cost";
        } else {
            res.l_safe_status = "unverified_wcet";
        }

        if (!res.has_target_decision) {
            res.target_verdict = "not_requested";
        } else if (res.target_decision_ns > res.l_limit_ns) {
            res.target_verdict = "impossible_past_limit";
        } else if (res.target_decision_ns <= res.l_safe_ns) {
            if (res.all_bottleneck_wcet_proved) {
                res.target_verdict = "feasible_guaranteed";
            } else if (any_missing_wcet_cost) {
                res.target_verdict = "unverified_missing_wcet_cost";
            } else {
                res.target_verdict = "feasible_unverified_wcet";
            }
        } else {
            res.target_verdict = "indeterminate_margin";
        }
    }

    return res;
}

// =========================================================================
// Branch helper
// =========================================================================
InputTapeV3Data DeadlineAnalyzer::makeBranchedTape(
    const InputTapeV3Data& base_tape,
    uint64_t branch_tick,
    const AeInputEventV3& alt_event,
    const std::vector<uint8_t>& alt_payload) {
    InputTapeV3Data out = base_tape;

    // Remove existing non-host events at branch_tick and insert alt_event cleanly.
    std::vector<AeInputEventV3> filtered;
    filtered.reserve(out.events.size() + 1u);
    for (const auto& ev : out.events) {
        if (ev.source == ae::core::kTapeSourceHostControl || ev.tick != branch_tick) {
            filtered.push_back(ev);
        }
    }

    AeInputEventV3 ins = alt_event;
    ins.tick = branch_tick;
    if (!alt_payload.empty()) {
        ins.payload_offset = static_cast<uint32_t>(out.payload_bytes.size());
        ins.payload_len    = static_cast<uint32_t>(alt_payload.size());
        out.payload_bytes.insert(out.payload_bytes.end(), alt_payload.begin(), alt_payload.end());
    } else {
        ins.payload_offset = 0u;
        ins.payload_len    = 0u;
    }
    filtered.push_back(ins);

    std::stable_sort(filtered.begin(), filtered.end(),
                     [](const AeInputEventV3& a, const AeInputEventV3& b) {
                         if (a.tick != b.tick) return a.tick < b.tick;
                         return a.command_id < b.command_id;
                     });

    out.events              = std::move(filtered);
    out.header.event_count  = static_cast<uint32_t>(out.events.size());
    out.header.payload_bytes = static_cast<uint32_t>(out.payload_bytes.size());
    if (out.header.tick_count <= branch_tick) {
        out.header.tick_count = static_cast<uint32_t>(branch_tick + 1ULL);
    }
    return out;
}

// =========================================================================
// Plugin + Two Tapes Execution
// =========================================================================
DeadlineAnalysisResult DeadlineAnalyzer::analyzePluginTapes(
    const GamePlugin& plugin,
    const InputTapeV3Data& tape_a,
    const InputTapeV3Data& tape_b,
    const PluginDeadlineRunOptions& opts) {
    DeadlineAnalysisResult err{};
    if (!plugin.loaded()) {
        err.ok            = false;
        err.error_code    = "PLUGIN_NOT_LOADED";
        err.error_message = "DeadlineAnalyzer::analyzePluginTapes requires a loaded plugin";
        err.l_safe_status = "unconstrained";
        return err;
    }

    const ProbedCutDescriptor cut_desc = probePluginCutDesc(plugin);
    if (cut_desc.present && !cut_desc.valid) {
        // Fail-closed invariant: explicitly reject mismatched/corrupt descriptor rather than silently falling back.
        err.ok            = false;
        err.error_code    = "CUT_DESC_INVALID";
        err.error_message = "Plugin exported ae_cut_v1_entry but validation failed with rc=" +
                            std::to_string(cut_desc.validation_rc);
        err.has_cut_desc  = true;
        err.l_safe_status = "unconstrained";
        return err;
    }

    // Validate .aei3 tape headers against loaded plugin before running simulation.
    auto checkTapeHdr = [&](const InputTapeV3Data& tape, const char* label) -> bool {
        const auto& hdr = tape.header;
        const bool has_magic = (hdr.magic[0] != 0 || hdr.magic[1] != 0 || hdr.magic[2] != 0 || hdr.magic[3] != 0);
        if (has_magic && std::memcmp(hdr.magic, "AEI3", 4u) != 0) {
            err.ok = false; err.error_code = "INVALID_TAPE_HEADER";
            err.error_message = std::string(label) + ": invalid tape magic (expected AEI3)";
            err.l_safe_status = "unconstrained";
            return false;
        }
        if (hdr.version != 0u && hdr.version != 3u) {
            err.ok = false; err.error_code = "INVALID_TAPE_HEADER";
            err.error_message = std::string(label) + ": unsupported tape version " + std::to_string(hdr.version);
            err.l_safe_status = "unconstrained";
            return false;
        }
        if (hdr.tick_hz != 0u && hdr.tick_hz != plugin.tickHz()) {
            err.ok = false; err.error_code = "INVALID_TAPE_HEADER";
            err.error_message = std::string(label) + ": tape tick_hz mismatches plugin tick_hz";
            err.l_safe_status = "unconstrained";
            return false;
        }
        if (hdr.game_id[0] != '\0') {
            const char* spec_id = plugin.v3Spec().game_id;
            if (spec_id && spec_id[0] != '\0' && std::strncmp(hdr.game_id, spec_id, sizeof(hdr.game_id)) != 0) {
                err.ok = false; err.error_code = "INVALID_TAPE_HEADER";
                err.error_message = std::string(label) + ": tape game_id mismatches plugin game_id";
                err.l_safe_status = "unconstrained";
                return false;
            }
        }
        if (hdr.event_count != 0u && hdr.event_count != static_cast<uint32_t>(tape.events.size())) {
            err.ok = false; err.error_code = "INVALID_TAPE_HEADER";
            err.error_message = std::string(label) + ": tape header event_count mismatch";
            err.l_safe_status = "unconstrained";
            return false;
        }
        if (hdr.payload_bytes != 0u && hdr.payload_bytes != static_cast<uint32_t>(tape.payload_bytes.size())) {
            err.ok = false; err.error_code = "INVALID_TAPE_HEADER";
            err.error_message = std::string(label) + ": tape header payload_bytes mismatch";
            err.l_safe_status = "unconstrained";
            return false;
        }
        return true;
    };
    if (!checkTapeHdr(tape_a, "tape_a") || !checkTapeHdr(tape_b, "tape_b")) {
        return err;
    }

    // Reject negative or inverted cost bounds up front before executing traces.
    if (opts.state_c_min_ns < 0 || opts.state_c_max_ns < 0 ||
        opts.frame_c_min_ns < 0 || opts.frame_c_max_ns < 0 ||
        opts.audio_c_min_ns < 0 || opts.audio_c_max_ns < 0) {
        err.ok            = false;
        err.error_code    = "INVALID_COST_BOUNDS";
        err.error_message = "Cost bounds c_min_ns and c_max_ns must be non-negative";
        err.l_safe_status = "unconstrained";
        return err;
    }

    uint32_t total_ticks = opts.max_ticks;
    if (total_ticks == 0u) {
        total_ticks = std::max(tape_a.header.tick_count, tape_b.header.tick_count);
        for (const auto& ev : tape_a.events) {
            if (ev.tick + 1ULL > total_ticks) total_ticks = static_cast<uint32_t>(ev.tick + 1ULL);
        }
        for (const auto& ev : tape_b.events) {
            if (ev.tick + 1ULL > total_ticks) total_ticks = static_cast<uint32_t>(ev.tick + 1ULL);
        }
        if (total_ticks == 0u) total_ticks = 1u;
    }

    CapturedPluginTrace trace_a = runPluginTrace(plugin, tape_a, cut_desc, opts, total_ticks);
    CapturedPluginTrace trace_b = runPluginTrace(plugin, tape_b, cut_desc, opts, total_ticks);

    auto findPort = [&](AeCutChannelKindV1 kind) -> const AeCutPortDescV1* {
        if (!cut_desc.present || !cut_desc.valid) return nullptr;
        for (const auto& p : cut_desc.ports) {
            if (p.channel_kind == static_cast<uint8_t>(kind)) return &p;
        }
        return nullptr;
    };

    std::vector<ChannelStreamPair> streams;

    if (opts.capture_state) {
        const bool overridden = opts.state_timing_overridden ||
                                (opts.state_submit_lead_ns != 0) ||
                                (opts.state_c_min_ns != 0) ||
                                (opts.state_c_max_ns != 0);
        ChannelTimingConfig tc{};
        tc.port_id          = 0u;
        tc.channel_name     = "authoritative_state";
        tc.channel_kind     = AE_CUT_CHANNEL_STATE_FIELD;
        tc.zone             = AE_CUT_ZONE_A;
        tc.base_deadline_ns = trace_a.tick_ns;
        tc.sample_period_ns = trace_a.tick_ns;
        tc.submit_lead_ns   = opts.state_submit_lead_ns;
        tc.c_min_ns         = opts.state_c_min_ns;
        tc.c_max_ns         = opts.state_c_max_ns;
        tc.wcet_proved      = false;
        if (const AeCutPortDescV1* p = findPort(AE_CUT_CHANNEL_STATE_FIELD)) {
            tc.port_id        = p->port_id;
            tc.zone           = static_cast<AeCutZoneV1>(p->zone);
            tc.submit_lead_ns = (opts.state_submit_lead_ns != 0) ? opts.state_submit_lead_ns
                                                                 : static_cast<int64_t>(p->deadline_ns);
            tc.c_min_ns       = (opts.state_c_min_ns != 0) ? opts.state_c_min_ns : static_cast<int64_t>(p->wcet_min_ns);
            tc.c_max_ns       = (opts.state_c_max_ns != 0) ? opts.state_c_max_ns : static_cast<int64_t>(p->wcet_max_ns);
            // Clear wcet_proved whenever external unverified overrides replace the compiled port bounds.
            tc.wcet_proved    = !overridden && ((p->flags & AE_CUT_PORT_FLAG_WCET_PROVED) != 0u);
            tc.shared_queue   = (p->flags & AE_CUT_PORT_FLAG_SHARED_QUEUE) != 0u;
        }
        streams.push_back(ChannelStreamPair{tc, std::move(trace_a.state_bytes), std::move(trace_b.state_bytes)});

        if (cut_desc.present && cut_desc.valid) {
            for (size_t fi = 0u; fi < cut_desc.fields.size(); ++fi) {
                ChannelTimingConfig ftc = tc;
                ftc.port_id      = 1000u + cut_desc.fields[fi].field_id;
                ftc.channel_name = "state_field_" + std::to_string(cut_desc.fields[fi].field_id);
                streams.push_back(ChannelStreamPair{
                    ftc,
                    std::move(trace_a.field_bytes[fi]),
                    std::move(trace_b.field_bytes[fi])});
            }
        }
    }

    if (opts.capture_frame) {
        const bool overridden = opts.frame_timing_overridden ||
                                (opts.frame_submit_lead_ns != 0) ||
                                (opts.frame_c_min_ns != 0) ||
                                (opts.frame_c_max_ns != 0);
        ChannelTimingConfig tc{};
        tc.port_id          = 1u;
        tc.channel_name     = "frame_draw";
        tc.channel_kind     = AE_CUT_CHANNEL_FRAME_DRAW;
        tc.zone             = AE_CUT_ZONE_B;
        tc.base_deadline_ns = trace_a.tick_ns;
        tc.sample_period_ns = trace_a.tick_ns;
        tc.submit_lead_ns   = opts.frame_submit_lead_ns;
        tc.c_min_ns         = opts.frame_c_min_ns;
        tc.c_max_ns         = opts.frame_c_max_ns;
        tc.wcet_proved      = false;
        if (const AeCutPortDescV1* p = findPort(AE_CUT_CHANNEL_FRAME_DRAW)) {
            tc.port_id        = p->port_id;
            tc.zone           = static_cast<AeCutZoneV1>(p->zone);
            tc.submit_lead_ns = (opts.frame_submit_lead_ns != 0) ? opts.frame_submit_lead_ns
                                                                 : static_cast<int64_t>(p->deadline_ns);
            tc.c_min_ns       = (opts.frame_c_min_ns != 0) ? opts.frame_c_min_ns : static_cast<int64_t>(p->wcet_min_ns);
            tc.c_max_ns       = (opts.frame_c_max_ns != 0) ? opts.frame_c_max_ns : static_cast<int64_t>(p->wcet_max_ns);
            tc.wcet_proved    = !overridden && ((p->flags & AE_CUT_PORT_FLAG_WCET_PROVED) != 0u);
            tc.shared_queue   = (p->flags & AE_CUT_PORT_FLAG_SHARED_QUEUE) != 0u;
        }
        streams.push_back(ChannelStreamPair{tc, std::move(trace_a.frame_bytes), std::move(trace_b.frame_bytes)});
    }

    if (opts.capture_audio_pcm && (!trace_a.stereo_pcm.empty() || !trace_b.stereo_pcm.empty())) {
        const bool overridden = opts.audio_timing_overridden ||
                                (opts.audio_submit_lead_ns != 0) ||
                                (opts.audio_c_min_ns != 0) ||
                                (opts.audio_c_max_ns != 0);
        const uint32_t blk_frames = (opts.audio_block_frames > 0u) ? opts.audio_block_frames : 128u;
        // Exact integer nanosecond period for audio block: floor(blk_frames * 1e9 / sample_hz)
        const int64_t blk_ns = static_cast<int64_t>(
            (static_cast<uint64_t>(blk_frames) * 1000000000ULL) / static_cast<uint64_t>(trace_a.sample_hz));

        ChannelTimingConfig tc{};
        tc.port_id          = 2u;
        tc.channel_name     = "audio_pcm";
        tc.channel_kind     = AE_CUT_CHANNEL_AUDIO_PCM;
        tc.zone             = AE_CUT_ZONE_D;
        tc.base_deadline_ns = blk_ns;
        tc.sample_period_ns = blk_ns;
        tc.submit_lead_ns   = opts.audio_submit_lead_ns;
        tc.c_min_ns         = opts.audio_c_min_ns;
        tc.c_max_ns         = opts.audio_c_max_ns;
        tc.wcet_proved      = false;
        if (const AeCutPortDescV1* p = findPort(AE_CUT_CHANNEL_AUDIO_PCM)) {
            tc.port_id        = p->port_id;
            tc.zone           = static_cast<AeCutZoneV1>(p->zone);
            tc.submit_lead_ns = (opts.audio_submit_lead_ns != 0) ? opts.audio_submit_lead_ns
                                                                 : static_cast<int64_t>(p->deadline_ns);
            tc.c_min_ns       = (opts.audio_c_min_ns != 0) ? opts.audio_c_min_ns : static_cast<int64_t>(p->wcet_min_ns);
            tc.c_max_ns       = (opts.audio_c_max_ns != 0) ? opts.audio_c_max_ns : static_cast<int64_t>(p->wcet_max_ns);
            tc.wcet_proved    = !overridden && ((p->flags & AE_CUT_PORT_FLAG_WCET_PROVED) != 0u);
            tc.shared_queue   = (p->flags & AE_CUT_PORT_FLAG_SHARED_QUEUE) != 0u;
        }
        streams.push_back(ChannelStreamPair::makeStereoPcmBlockChannel(
            tc, trace_a.stereo_pcm, trace_b.stereo_pcm, blk_frames));
    }

    DeadlineAnalysisOptions aopts{};
    aopts.target_decision_ns      = opts.target_decision_ns;
    aopts.has_cut_desc            = cut_desc.present && cut_desc.valid;
    aopts.cut_rules_identity_hash = cut_desc.rules_identity_hash;
    aopts.confidence              = aopts.has_cut_desc ? cut_desc.default_confidence : AE_CUT_CONF_OPAQUE;

    return analyzeStreams(streams, aopts);
}

// =========================================================================
// Declarative JSON Spec (`reify.deadline_spec/1`)
// =========================================================================
DeadlineAnalysisResult DeadlineAnalyzer::analyzeJsonSpec(const Json& spec) {
    if (!spec.isObject()) {
        throw std::runtime_error("deadline: spec root must be a JSON object");
    }

    DeadlineAnalysisOptions aopts{};
    if (spec.has("target_decision_ns")) {
        aopts.target_decision_ns = spec.at("target_decision_ns").asInt();
    }
    if (spec.has("confidence")) {
        const std::string& cs = spec.at("confidence").asString();
        if (cs == "opaque") aopts.confidence = AE_CUT_CONF_OPAQUE;
        else if (cs == "observed") aopts.confidence = AE_CUT_CONF_OBSERVED;
        else if (cs == "exhausted_finite") aopts.confidence = AE_CUT_CONF_EXHAUSTED_FINITE;
        else if (cs == "proved") aopts.confidence = AE_CUT_CONF_PROVED;
        else throw std::runtime_error("deadline: unknown confidence '" + cs + "'");
    }

    if (!spec.has("channels") || !spec.at("channels").isArray()) {
        throw std::runtime_error("deadline: spec requires 'channels' array");
    }

    std::vector<ChannelStreamPair> streams;
    const auto& arr = spec.at("channels").asArray();
    streams.reserve(arr.size());

    for (size_t idx = 0u; idx < arr.size(); ++idx) {
        const Json& ch = arr[idx];
        if (!ch.isObject()) {
            throw std::runtime_error("deadline: channel[" + std::to_string(idx) + "] must be an object");
        }
        ChannelTimingConfig tc{};
        tc.port_id          = ch.has("port_id") ? static_cast<uint32_t>(ch.at("port_id").asU64())
                                                : static_cast<uint32_t>(idx);
        tc.channel_name     = ch.at("channel_name").asString();
        tc.channel_kind     = ch.has("channel_kind") ? parseChannelKind(ch.at("channel_kind").asString())
                                                     : AE_CUT_CHANNEL_STATE_FIELD;
        tc.zone             = ch.has("zone") ? parseZone(ch.at("zone").asString()) : AE_CUT_ZONE_A;
        tc.base_deadline_ns = ch.has("base_deadline_ns") ? ch.at("base_deadline_ns").asInt() : 0;
        tc.sample_period_ns = ch.has("sample_period_ns") ? ch.at("sample_period_ns").asInt() : 16666667;
        tc.submit_lead_ns   = ch.has("submit_lead_ns") ? ch.at("submit_lead_ns").asInt() : 0;
        tc.c_min_ns         = ch.has("c_min_ns") ? ch.at("c_min_ns").asInt() : 0;
        tc.c_max_ns         = ch.has("c_max_ns") ? ch.at("c_max_ns").asInt() : 0;
        tc.wcet_proved      = ch.has("wcet_proved") ? ch.at("wcet_proved").asBool() : false;
        tc.shared_queue     = ch.has("shared_queue") ? ch.at("shared_queue").asBool() : false;
        tc.queue_group_id   = ch.has("queue_group_id") ? static_cast<uint32_t>(ch.at("queue_group_id").asU64()) : 0u;

        auto readIntArray = [&](const char* key, std::vector<int64_t>& dst) {
            if (!ch.has(key)) return;
            for (const auto& el : ch.at(key).asArray()) dst.push_back(el.asInt());
        };
        readIntArray("explicit_deadlines_ns", tc.explicit_deadlines_ns);
        readIntArray("explicit_c_min_ns", tc.explicit_c_min_ns);
        readIntArray("explicit_c_max_ns", tc.explicit_c_max_ns);

        if (ch.has("samples_a_f32") && ch.has("samples_b_f32")) {
            std::vector<float> fa, fb;
            for (const auto& el : ch.at("samples_a_f32").asArray()) fa.push_back(static_cast<float>(el.asDouble()));
            for (const auto& el : ch.at("samples_b_f32").asArray()) fb.push_back(static_cast<float>(el.asDouble()));
            streams.push_back(ChannelStreamPair::makeFloat32Channel(std::move(tc), fa, fb));
        } else if (ch.has("samples_a_u32") && ch.has("samples_b_u32")) {
            ChannelStreamPair pair{};
            pair.timing = std::move(tc);
            for (const auto& el : ch.at("samples_a_u32").asArray()) {
                std::vector<uint8_t> b;
                appendLe32(b, static_cast<uint32_t>(el.asU64()));
                pair.samples_a.push_back(std::move(b));
            }
            for (const auto& el : ch.at("samples_b_u32").asArray()) {
                std::vector<uint8_t> b;
                appendLe32(b, static_cast<uint32_t>(el.asU64()));
                pair.samples_b.push_back(std::move(b));
            }
            streams.push_back(std::move(pair));
        } else if (ch.has("samples_a_hex") && ch.has("samples_b_hex")) {
            ChannelStreamPair pair{};
            pair.timing = std::move(tc);
            for (const auto& el : ch.at("samples_a_hex").asArray()) {
                pair.samples_a.push_back(hexToBytes(el.asString()));
            }
            for (const auto& el : ch.at("samples_b_hex").asArray()) {
                pair.samples_b.push_back(hexToBytes(el.asString()));
            }
            streams.push_back(std::move(pair));
        } else {
            throw std::runtime_error("deadline: channel '" + tc.channel_name +
                                     "' must provide samples_a_hex/samples_b_hex, samples_a_u32/samples_b_u32, "
                                     "or samples_a_f32/samples_b_f32");
        }
    }

    return analyzeStreams(streams, aopts);
}

} // namespace ae::verify
