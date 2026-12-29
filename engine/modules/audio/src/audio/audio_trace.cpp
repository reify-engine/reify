// engine/modules/audio/src/audio/audio_trace.cpp — Deterministic Why-Silent query & JSON line formatter.
// Zero libm transcendental calls (passes tools/lint_det_math.sh).

#include "ae/audio/audio_trace.hpp"
#include "ae/core/types.hpp"

#include <cstdio>

namespace ae::audio {

const char* audioTraceStageName(AudioTraceStage stage) noexcept {
    switch (stage) {
        case AudioTraceStage::EMIT:         return "EMIT";
        case AudioTraceStage::SCHEDULE:     return "SCHEDULE";
        case AudioTraceStage::VOICE_ALLOC:  return "VOICE_ALLOC";
        case AudioTraceStage::GAIN_SPATIAL: return "GAIN_SPATIAL";
        case AudioTraceStage::MIX_LIMITER:  return "MIX_LIMITER";
        case AudioTraceStage::RING_DEVICE:  return "RING_DEVICE";
    }
    return "EMIT";
}

const char* audioSilenceReasonName(AudioSilenceReason reason) noexcept {
    switch (reason) {
        case AudioSilenceReason::AUDIBLE:                  return "AUDIBLE";
        case AudioSilenceReason::NO_EVENT_EMITTED:         return "NO_EVENT_EMITTED";
        case AudioSilenceReason::STALE_OR_FUTURE_TICK:     return "STALE_OR_FUTURE_TICK";
        case AudioSilenceReason::EVENT_QUEUE_OVERFLOW:     return "EVENT_QUEUE_OVERFLOW";
        case AudioSilenceReason::VOICE_STOLEN:             return "VOICE_STOLEN";
        case AudioSilenceReason::POLYPHONY_CAP:            return "POLYPHONY_CAP";
        case AudioSilenceReason::DISTANCE_ATTENUATED_ZERO: return "DISTANCE_ATTENUATED_ZERO";
        case AudioSilenceReason::ZERO_GAIN_OR_MUTED:       return "ZERO_GAIN_OR_MUTED";
        case AudioSilenceReason::DEVICE_RING_DROP:         return "DEVICE_RING_DROP";
        case AudioSilenceReason::INVALID_AUDIO_EVENT:      return "INVALID_AUDIO_EVENT";
    }
    return "NO_EVENT_EMITTED";
}

namespace {

bool matchesQuery(const AudioTraceEntry& e, const WhySilentQuery& q) noexcept {
    if (q.has_cause_event_id && e.cause_event_id != q.cause_event_id) return false;
    if (q.has_cue_id && e.cue_id != q.cue_id) return false;
    if (q.has_tick && e.tick != q.tick) return false;
    return true;
}

double cleanFloat(float v) noexcept {
    if (!ae::core::is_finite_f32(v)) return 0.0;
    const float c = ae::core::canonical_zero(v);
    return (c > -0.00005f && c < 0.00005f) ? 0.0 : static_cast<double>(c);
}

std::string fmtF4(float v) {
    char buf[48];
    const double d = cleanFloat(v);
    std::snprintf(buf, sizeof(buf), "%.4f", d == 0.0 ? 0.0 : d);
    if (buf[0] == '-' && buf[1] == '0' && buf[2] == '.' &&
        buf[3] == '0' && buf[4] == '0' && buf[5] == '0' && buf[6] == '0' && buf[7] == '\0') {
        return "0.0000";
    }
    return std::string(buf);
}

} // namespace

WhySilentReport AudioTraceRing::queryWhySilent(const WhySilentQuery& q) const noexcept {
    WhySilentReport rep{};
    rep.query_tick  = q.has_tick ? q.tick : 0u;
    rep.query_cause = q.has_cause_event_id ? q.cause_event_id : 0u;
    rep.query_cue   = q.has_cue_id ? q.cue_id : 0u;
    rep.stage       = AudioTraceStage::EMIT;
    rep.reason      = AudioSilenceReason::NO_EVENT_EMITTED;
    rep.matched     = false;
    rep.audible     = false;

    const AudioTraceEntry* bestSilence = nullptr;
    const AudioTraceEntry* bestAudible = nullptr;
    uint32_t matchedCount = 0u;

    auto considerEntry = [&](const AudioTraceEntry& e) noexcept {
        if (!matchesQuery(e, q)) return;
        ++matchedCount;
        if (e.reason != AudioSilenceReason::AUDIBLE) {
            if (!bestSilence || e.reason != AudioSilenceReason::NO_EVENT_EMITTED) {
                bestSilence = &e;
            }
        } else {
            bestAudible = &e;
        }
    };

    const size_t prodN = count_;
    const size_t consN = consumerCount();
    size_t pi = 0u;
    size_t ci = 0u;
    while (pi < prodN || ci < consN) {
        if (pi < prodN && ci < consN) {
            const AudioTraceEntry& pe = entryAt(pi);
            const AudioTraceEntry& ce = consumerEntryAt(ci);
            if (pe.cursor_sample <= ce.cursor_sample) {
                considerEntry(pe);
                ++pi;
            } else {
                considerEntry(ce);
                ++ci;
            }
        } else if (pi < prodN) {
            considerEntry(entryAt(pi++));
        } else {
            considerEntry(consumerEntryAt(ci++));
        }
    }

    rep.matched_count = matchedCount;
    // If a voice later became AUDIBLE after an earlier provisional GAIN_SPATIAL silence entry
    // (for example, gain was ramped up mid-lifecycle), prefer the later AUDIBLE outcome.
    // Structural drops (RING_DEVICE, VOICE_ALLOC, SCHEDULE) always remain authoritative failures.
    const bool audibleSupersedes =
        (bestAudible != nullptr && bestSilence != nullptr &&
         bestSilence->stage == AudioTraceStage::GAIN_SPATIAL &&
         bestAudible->seq_id > bestSilence->seq_id);
    if (bestSilence != nullptr && !audibleSupersedes) {
        rep.matched = (bestSilence->reason != AudioSilenceReason::NO_EVENT_EMITTED);
        rep.audible = false;
        rep.stage   = bestSilence->stage;
        rep.reason  = bestSilence->reason;
        rep.entry   = *bestSilence;
        return rep;
    }
    if (bestAudible != nullptr) {
        rep.matched = true;
        rep.audible = true;
        rep.stage   = bestAudible->stage;
        rep.reason  = AudioSilenceReason::AUDIBLE;
        rep.entry   = *bestAudible;
        return rep;
    }

    rep.entry.tick           = rep.query_tick;
    rep.entry.cause_event_id = rep.query_cause;
    rep.entry.cue_id         = rep.query_cue;
    rep.entry.stage          = AudioTraceStage::EMIT;
    rep.entry.reason         = AudioSilenceReason::NO_EVENT_EMITTED;
    return rep;
}

std::string formatWhySilentJsonLine(const WhySilentReport& r) {
    const AudioTraceEntry& e = r.entry;
    char head[512];
    std::snprintf(
        head, sizeof(head),
        "{\"schema\":\"reify.why_silent/1\",\"domain\":\"audio\",\"audible\":%s,\"matched\":%s,"
        "\"stage\":\"%s\",\"reason\":\"%s\",\"tick\":%llu,\"cause_event_id\":%llu,\"cue_id\":%u,"
        "\"scheduled_sample\":%llu,\"cursor_sample\":%llu,\"is_future\":%s,"
        "\"active_voices\":%u,\"voice_limit\":%u,\"pending_count\":%u,\"queue_limit\":%u,"
        "\"stealer_id\":%llu,\"ring_dropped_frames\":%u,\"ring_used_frames\":%u,\"ring_capacity_frames\":%u,"
        "\"is_underrun\":%s,\"matched_entries\":%u,",
        r.audible ? "true" : "false",
        r.matched ? "true" : "false",
        audioTraceStageName(r.stage),
        audioSilenceReasonName(r.reason),
        static_cast<unsigned long long>(e.tick),
        static_cast<unsigned long long>(e.cause_event_id),
        static_cast<unsigned>(e.cue_id),
        static_cast<unsigned long long>(e.scheduled_sample),
        static_cast<unsigned long long>(e.cursor_sample),
        e.is_future ? "true" : "false",
        static_cast<unsigned>(e.active_voices),
        static_cast<unsigned>(e.voice_limit),
        static_cast<unsigned>(e.pending_count),
        static_cast<unsigned>(e.queue_limit),
        static_cast<unsigned long long>(e.stealer_id),
        static_cast<unsigned>(e.ring_dropped_frames),
        static_cast<unsigned>(e.ring_used_frames),
        static_cast<unsigned>(e.ring_capacity_frames),
        e.is_underrun ? "true" : "false",
        static_cast<unsigned>(r.matched_count));

    std::string out(head);
    out += "\"gain\":";                out += fmtF4(e.gain);
    out += ",\"bus_gain\":";           out += fmtF4(e.bus_gain);
    out += ",\"master_gain\":";        out += fmtF4(e.master_gain);
    out += ",\"stealer_gain\":";       out += fmtF4(e.stealer_gain);
    out += ",\"distance\":";           out += fmtF4(e.distance_m);
    out += ",\"cull_radius\":";        out += fmtF4(e.cull_radius_m);
    out += ",\"distance_atten\":";     out += fmtF4(e.distance_atten);
    out += ",\"voice_peak_dbfs\":";    out += fmtF4(e.voice_peak_dbfs);
    out += ",\"mix_rms_dbfs\":";       out += fmtF4(e.mix_rms_dbfs);
    out += ",\"mix_peak_dbfs\":";      out += fmtF4(e.mix_peak_dbfs);
    out += ",\"min_limiter_gain_db\":"; out += fmtF4(e.min_limiter_gain_db);
    out += "}";
    return out;
}

} // namespace ae::audio
