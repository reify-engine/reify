#pragma once
// ae/audio/audio_trace.hpp — Zero-Overhead Opt-In Reverse Causal Audio Tracer (`Why-Silent`).
// Normal runs (`trace_enabled == false`) perform 0 heap allocations and 1 branch check.
// Enabled runs use a pre-allocated fixed 256-slot POD circular ring with 0 heap allocations
// inside audio callbacks, mixer blocks, or ring buffer push/pull paths.

#include "ae/audio/common.hpp"

#include <array>
#include <atomic>
#include <cstddef>
#include <cstdint>
#include <string>
#include <type_traits>

namespace ae::audio {

enum class AudioTraceStage : uint8_t {
    EMIT         = 0,
    SCHEDULE     = 1,
    VOICE_ALLOC  = 2,
    GAIN_SPATIAL = 3,
    MIX_LIMITER  = 4,
    RING_DEVICE  = 5,
};

enum class AudioSilenceReason : uint8_t {
    AUDIBLE                  = 0,
    NO_EVENT_EMITTED         = 1,
    STALE_OR_FUTURE_TICK     = 2,
    EVENT_QUEUE_OVERFLOW     = 3,
    VOICE_STOLEN             = 4,
    POLYPHONY_CAP            = 5,
    DISTANCE_ATTENUATED_ZERO = 6,
    ZERO_GAIN_OR_MUTED       = 7,
    DEVICE_RING_DROP         = 8,
    INVALID_AUDIO_EVENT      = 9,
};

const char* audioTraceStageName(AudioTraceStage stage) noexcept;
const char* audioSilenceReasonName(AudioSilenceReason reason) noexcept;

// Fixed-size POD trace record (0 dynamic allocations, trivially copyable).
struct AudioTraceEntry {
    uint64_t           seq_id               = 0;
    uint64_t           tick                 = 0;
    uint64_t           cause_event_id       = 0;
    uint64_t           scheduled_sample     = 0;
    uint64_t           cursor_sample        = 0;
    uint64_t           stealer_id           = 0;
    uint32_t           cue_id               = 0;
    uint32_t           active_voices        = 0;
    uint32_t           voice_limit          = 0;
    uint32_t           pending_count        = 0;
    uint32_t           queue_limit          = 0;
    uint32_t           ring_dropped_frames  = 0;
    uint32_t           ring_capacity_frames = 0;
    uint32_t           ring_used_frames     = 0;
    float              gain                 = 1.0f;
    float              bus_gain             = 1.0f;
    float              master_gain          = 1.0f;
    float              stealer_gain         = 0.0f;
    float              distance_m           = 0.0f;
    float              cull_radius_m        = 0.0f;
    float              distance_atten       = 1.0f;
    float              voice_peak_dbfs      = -120.0f;
    float              mix_rms_dbfs         = -120.0f;
    float              mix_peak_dbfs        = -120.0f;
    float              min_limiter_gain_db  = 0.0f;
    AudioTraceStage    stage                = AudioTraceStage::EMIT;
    AudioSilenceReason reason               = AudioSilenceReason::AUDIBLE;
    uint8_t            is_future            = 0; // 1 if STALE_OR_FUTURE_TICK is future pending, 0 if stale past
    uint8_t            is_underrun          = 0; // 1 if DEVICE_RING_DROP was underrun, 0 if overrun
    uint8_t            schedule_status      = 0; // ScheduleStatus cast to uint8_t
    uint8_t            _pad[3]{};
};
static_assert(std::is_trivially_copyable_v<AudioTraceEntry>,
              "AudioTraceEntry must remain a fixed-size POD struct");

struct WhySilentQuery {
    bool     has_tick           = false;
    uint64_t tick               = 0;
    bool     has_cause_event_id = false;
    uint64_t cause_event_id     = 0;
    bool     has_cue_id         = false;
    uint32_t cue_id             = 0;
};

struct WhySilentReport {
    bool               matched       = false;
    bool               audible       = false;
    uint64_t           query_tick    = 0;
    uint64_t           query_cause   = 0;
    uint32_t           query_cue     = 0;
    AudioTraceStage    stage         = AudioTraceStage::EMIT;
    AudioSilenceReason reason        = AudioSilenceReason::NO_EVENT_EMITTED;
    AudioTraceEntry    entry{};
    uint32_t           matched_count = 0;
};

// Fixed 256-slot circular POD ring with dedicated SPSC producer & consumer lanes
// (0 heap allocations, 0 data races between producer mixer/push and consumer audio device pull).
class AudioTraceRing {
public:
    static constexpr size_t kCapacity        = 256u;
    static constexpr float  kSilenceFloorLin = 2.5118864e-4f; // -72.0 dBFS linear amplitude floor

    void reset() noexcept {
        writePos_      = 0u;
        count_         = 0u;
        totalRecorded_.store(0u, std::memory_order_release);
        nextSeq_       = 1u;
        consumerWrite_.store(0u, std::memory_order_release);
    }

    // Producer-thread-only trace record (mixer renderBlock / schedule / ring pushFrames).
    void record(AudioTraceEntry entry) noexcept {
        entry.seq_id = nextSeq_++;
        slots_[writePos_] = entry;
        writePos_ = (writePos_ + 1u) & (kCapacity - 1u);
        if (count_ < kCapacity) ++count_;
        totalRecorded_.fetch_add(1u, std::memory_order_release);
    }

    // Consumer-thread-only lock-free SPSC trace record (AudioRingBuffer::pullFrames underruns).
    void recordConsumer(AudioTraceEntry entry) noexcept {
        const uint64_t w = consumerWrite_.load(std::memory_order_relaxed);
        entry.seq_id = (1ULL << 63) | (w + 1u);
        consumerSlots_[static_cast<size_t>(w & (kCapacity - 1u))] = entry;
        consumerWrite_.store(w + 1u, std::memory_order_release);
    }

    size_t   capacity() const noexcept { return kCapacity; }
    size_t   count() const noexcept { return count_; }
    uint64_t totalRecorded() const noexcept { return totalRecorded_.load(std::memory_order_acquire); }
    size_t   consumerCount() const noexcept {
        const uint64_t w = consumerWrite_.load(std::memory_order_acquire);
        return static_cast<size_t>((w < kCapacity) ? w : kCapacity);
    }
    uint64_t consumerTotalRecorded() const noexcept { return consumerWrite_.load(std::memory_order_acquire); }

    // Chronological access to producer ring: index 0 is oldest retained entry, count()-1 is newest.
    const AudioTraceEntry& entryAt(size_t chronoIdx) const noexcept {
        const size_t start = (count_ < kCapacity) ? 0u : writePos_;
        return slots_[(start + chronoIdx) & (kCapacity - 1u)];
    }

    // Chronological access to consumer ring: index 0 is oldest retained consumer entry.
    const AudioTraceEntry& consumerEntryAt(size_t chronoIdx) const noexcept {
        const uint64_t w = consumerWrite_.load(std::memory_order_acquire);
        const size_t n = static_cast<size_t>((w < kCapacity) ? w : kCapacity);
        const size_t start = (n < kCapacity) ? 0u : static_cast<size_t>(w & (kCapacity - 1u));
        return consumerSlots_[(start + chronoIdx) & (kCapacity - 1u)];
    }

    // Reverse causal query: merges producer and consumer rings deterministically,
    // prioritizing silence/drop entries matching the filter; falls back to AUDIBLE
    // if matched events survived, or NO_EVENT_EMITTED if none matched.
    WhySilentReport queryWhySilent(const WhySilentQuery& q) const noexcept;

private:
    std::array<AudioTraceEntry, kCapacity> slots_{};
    size_t                writePos_ = 0u;
    size_t                count_    = 0u;
    std::atomic<uint64_t> totalRecorded_{0u};
    uint64_t              nextSeq_  = 1u;

    alignas(64) std::array<AudioTraceEntry, kCapacity> consumerSlots_{};
    alignas(64) std::atomic<uint64_t>                  consumerWrite_{0u};
};

// Formats a WhySilentReport as a deterministic single-line JSON document (`reify.why_silent/1`).
// Uses fixed-precision canonical float formatting (0-bit identical across Clang 18 & GCC 13).
std::string formatWhySilentJsonLine(const WhySilentReport& report);

} // namespace ae::audio
