#pragma once
// ae/audio/device.hpp — Promoted Real-Time Audio Device Layer & Continuous SPSC Ring Buffer.
// 2-tier separation: pure CPU deterministic DSP stays in `ae_audio`; real-time ring buffer,
// FakeSound, miniaudio SystemSound, and hotplug Speaker live in optional target `ae_audio_device`.
// Strictly excludes offline bake.cpp and contains ZERO libm transcendental calls.

#include "ae/abi_v3.h"
#include "ae/audio/mixer.hpp"

#include <atomic>
#include <cstdint>
#include <memory>
#include <mutex>
#include <string>
#include <thread>
#include <vector>

namespace ae::audio {

inline constexpr int kDeviceSampleRate       = kSampleRate;                 // 48000 Hz
inline constexpr int kDeviceBlockFrames      = kBlockFrames;                // 128 frames
inline constexpr int kLimiterLookaheadFrames = RealtimeMixer::kLimiterLookahead; // 144 frames

int64_t soundClock() noexcept;
double  soundCpuUs() noexcept;

// -----------------------------------------------------------------------------
// 1. Lock-Free SPSC Stereo Float32 Ring Buffer (Producer Cursor != Device Consumer Cursor)
// -----------------------------------------------------------------------------
class AudioRingBuffer {
public:
    static constexpr uint32_t kMinCapacityFrames = 256u;
    static constexpr uint32_t kMaxCapacityFrames = (1u << 24);

    static constexpr bool isValidCapacity(uint32_t frames) noexcept {
        return frames >= kMinCapacityFrames &&
               frames <= kMaxCapacityFrames &&
               ((frames & (frames - 1u)) == 0u);
    }

    // capacityFrames must be a power of 2 in [kMinCapacityFrames, kMaxCapacityFrames]
    // (default 16384 frames ~= 341.3 ms @ 48kHz). Non-power-of-two or out-of-range
    // requests are rounded/clamped to the nearest supported power of two and reported
    // via requestedCapacityFrames() / capacityWasAdjusted().
    explicit AudioRingBuffer(uint32_t capacityFrames = 16384u);

    void reset() noexcept;

    uint32_t capacityFrames() const noexcept { return cap_; }
    uint32_t requestedCapacityFrames() const noexcept { return requestedCap_; }
    bool     capacityWasAdjusted() const noexcept { return cap_ != requestedCap_; }
    uint32_t availableRead() const noexcept;
    uint32_t availableWrite() const noexcept;

    // Producer (DSP thread / sim-tick mixer): pushes stereo interleaved f32 frames.
    // Returns frames actually written; increments overrunDrops if full.
    uint32_t pushFrames(const float* stereoInterleaved, uint32_t frames,
                        uint64_t causeEventId = 0, uint64_t tick = 0, uint32_t cueId = 0,
                        float mixRmsDbfs = -120.0f) noexcept;

    // Consumer (audio device pull callback): lock-free, zero-alloc.
    // Zero-fills tail and increments underrunCount/underrunFrames if insufficient frames.
    uint32_t pullFrames(float* outStereoInterleaved, uint32_t frames) noexcept;

    void setTraceRing(AudioTraceRing* traceRing) noexcept { trace_ = traceRing; }
    const AudioTraceRing* traceRing() const noexcept { return trace_; }

    uint64_t producedFrames() const noexcept { return writeIdx_.load(std::memory_order_acquire); }
    uint64_t consumedFrames() const noexcept { return readIdx_.load(std::memory_order_acquire); }
    uint64_t underrunCount() const noexcept { return underrunCount_.load(std::memory_order_acquire); }
    uint64_t underrunFrames() const noexcept { return underrunFrames_.load(std::memory_order_acquire); }
    uint64_t overrunDrops() const noexcept { return overrunDrops_.load(std::memory_order_acquire); }
    uint64_t clippedSamples() const noexcept { return clippedSamples_.load(std::memory_order_acquire); }
    uint64_t nonFiniteSamples() const noexcept { return nonFiniteSamples_.load(std::memory_order_acquire); }

private:
    uint32_t           requestedCap_ = 16384u;
    uint32_t           cap_ = 16384u;
    uint32_t           mask_ = 16383u;
    std::vector<float> buf_; // cap_ * 2 floats (interleaved L, R)

    alignas(64) std::atomic<uint64_t> writeIdx_{0};
    alignas(64) std::atomic<uint64_t> readIdx_{0};
    std::atomic<uint64_t>             underrunCount_{0};
    std::atomic<uint64_t>             underrunFrames_{0};
    std::atomic<uint64_t>             overrunDrops_{0};
    std::atomic<uint64_t>             clippedSamples_{0};
    std::atomic<uint64_t>             nonFiniteSamples_{0};
    AudioTraceRing*                   trace_ = nullptr;
};

// -----------------------------------------------------------------------------
// 2. Deterministic Tick-to-Block Streaming Pipeline (6-6-6-7 remainder preservation + cause_event_id 1:1)
// -----------------------------------------------------------------------------
struct AudioCausalRecord {
    uint64_t       sample_time    = 0;
    uint64_t       cause_event_id = 0;
    uint32_t       cue_id         = 0;
    ScheduleStatus status         = ScheduleStatus::Ok;
};

class TickAudioPipeline {
public:
    static constexpr size_t kMaxCausalLogEntries = 4096u;

    explicit TickAudioPipeline(uint64_t seed = 20261227ULL,
                               uint32_t ringCapacityFrames = 16384u,
                               bool enableMusic = true);
    ~TickAudioPipeline();

    void reset(uint64_t seed = 20261227ULL, bool enableMusic = true);
    void resetAtTick(uint64_t seed, uint64_t baseTick, bool enableMusic = true);

    // Configure rational simulation clock (e.g., 1/30s @ 48kHz -> 1600 frames/tick).
    // Returns false if sampleHz != 48000, blockFrames != kDeviceBlockFrames, or samples/tick is non-integer.
    bool configureClock(uint32_t tickNum,
                        uint32_t tickDen,
                        uint32_t sampleHz = 48000u,
                        uint32_t blockFrames = kDeviceBlockFrames) noexcept;

    // Schedules an ABI v3 audio event with explicit 1:1 cause_event_id attribution.
    ScheduleStatus submitEvent(const AeAudioEventV3& ev,
                               const std::vector<float>& monoSfx,
                               float reverbSend = 0.25f,
                               bool triggerDuck = true);

    // Synthesizes a deterministic physical SFX for cue_id and schedules with 1:1 cause_event_id.
    ScheduleStatus submitCueEvent(const AeAudioEventV3& ev,
                                  uint64_t sfxSeed,
                                  float intensity = 0.75f,
                                  float reverbSend = 0.25f);

    // Advances exactly 1 simulation tick (800 samples @ 60Hz -> 6,6,6,7 blocks of 128 samples).
    // Renders blocks through RealtimeMixer::renderBlock() (with 144-sample lookahead limiter),
    // mixes optional plugin synth_audio_block stereo PCM preserving exact 6-6-6-7 remainder cadence,
    // and pushes stereo f32 frames into AudioRingBuffer while updating deterministic PCM SHA-256.
    uint32_t advanceTick(std::vector<float>* outTickPcm = nullptr,
                         const float* pluginStereoPcm = nullptr,
                         uint32_t pluginFrames = 0u);

    RealtimeMixer&       mixer() noexcept { return mixer_; }
    const RealtimeMixer& mixer() const noexcept { return mixer_; }
    AudioRingBuffer&       ring() noexcept { return ring_; }
    const AudioRingBuffer& ring() const noexcept { return ring_; }
    const AeRationalClock& clock() const noexcept { return clock_; }

    uint64_t totalTicks() const noexcept { return totalTicks_; }
    uint64_t totalBlocks() const noexcept { return totalBlocks_; }
    uint64_t totalSamplesProduced() const noexcept { return totalSamples_; }
    uint32_t audioRemainder() const noexcept { return clock_.audio_samples_remainder; }
    uint64_t clippedSamples() const noexcept { return clippedSamples_; }
    uint64_t nonFiniteSamples() const noexcept { return nonFiniteSamples_; }
    float    maxAbsSample() const noexcept { return maxAbsSample_; }

    const std::vector<AudioCausalRecord>& causalLog() const noexcept { return causalLog_; }
    uint64_t totalCausalEvents() const noexcept { return totalCausalEvents_; }
    uint64_t causalLogEvicted() const noexcept { return causalLogEvicted_; }
    size_t   causalLogAllocatedBytes() const noexcept {
        return causalLog_.capacity() * sizeof(AudioCausalRecord);
    }

    // Opt-in Why-Silent causal tracer (forwards to mixer_ and ring_; 0 allocs when disabled).
    void setTraceEnabled(bool enabled);
    void setTraceRing(AudioTraceRing* externalRing) noexcept;
    bool traceEnabled() const noexcept { return mixer_.traceEnabled(); }
    const AudioTraceRing* traceRing() const noexcept { return mixer_.traceRing(); }
    WhySilentReport queryWhySilent(const WhySilentQuery& q) const noexcept {
        return mixer_.queryWhySilent(q);
    }

    // Canonical SHA-256 over all deterministic reference stereo f32 PCM samples produced so far.
    std::string referencePcmSha256() const;

private:
    struct ShaState;
    std::unique_ptr<ShaState> sha_;

    RealtimeMixer                  mixer_;
    AudioRingBuffer                ring_;
    AeRationalClock                clock_{};
    AeRationalClock                configuredClock_{};
    bool                           hasConfiguredClock_ = false;
    uint64_t                       totalTicks_       = 0;
    uint64_t                       totalBlocks_      = 0;
    uint64_t                       totalSamples_     = 0;
    uint64_t                       clippedSamples_   = 0;
    uint64_t                       nonFiniteSamples_ = 0;
    float                          maxAbsSample_     = 0.0f;
    float                          blkL_[kDeviceBlockFrames]{};
    float                          blkR_[kDeviceBlockFrames]{};
    float                          interleaved_[kDeviceBlockFrames * 2]{};
    std::vector<AudioCausalRecord> causalLog_;
    size_t                         causalLogWritePos_ = 0;
    uint64_t                       totalCausalEvents_ = 0;
    uint64_t                       causalLogEvicted_  = 0;
    std::vector<float>             pluginPcmQueue_;
    size_t                         pluginPcmReadPos_  = 0;
};

// -----------------------------------------------------------------------------
// 3. Promoted SoundDevice / FakeSound / systemSound / Speaker (hotplug auto-reconnect)
// -----------------------------------------------------------------------------
class SoundDevice {
public:
    using Pull = void (*)(void* self, float* stereo, int frames);
    virtual ~SoundDevice() = default;
    virtual bool        open(Pull pull, void* self, int frames, int periods, std::string& why) = 0;
    virtual void        close() = 0;
    virtual bool        lost() = 0;
    virtual double      latencyMs() = 0;
    virtual std::string name() = 0;
};

// Real OS audio device backed by miniaudio (CoreAudio / WASAPI / ALSA / PulseAudio / PipeWire), 48kHz f32 stereo noClip.
std::unique_ptr<SoundDevice> systemSound();

// Headless deterministic test audio device (latency, underrun/gap tracking, disconnect/reconnect simulation).
class FakeSound : public SoundDevice {
public:
    struct Heard {
        int64_t ns = 0;
        int64_t at = 0;
        int     frames = 0;
    };

    explicit FakeSound(double keepSeconds = 0.0, bool realtimeThread = true);
    ~FakeSound() override;

    bool        open(Pull pull, void* self, int frames, int periods, std::string& why) override;
    void        close() override;
    bool        lost() override;
    double      latencyMs() override;
    std::string name() override;

    void vanish(bool tells = true);
    void comeBack(const std::string& newName = "fake 2", int newFrames = 0);

    // Virtual-clock deterministic pull pump (used when realtimeThread == false for long-duration stream tests).
    bool pumpDirect(int frames, float* outCapture = nullptr);

    int64_t gaps() const noexcept { return late_.load(std::memory_order_acquire); }
    int64_t pulls() const noexcept { return count_.load(std::memory_order_acquire); }
    uint64_t framesPulled() const noexcept { return framesPulled_.load(std::memory_order_acquire); }

    std::vector<float> kept;
    std::vector<Heard> heard;

private:
    void loop();

    std::thread           th_;
    bool                  realtimeThread_ = true;
    std::atomic<bool>     run_{false};
    std::atomic<bool>     here_{true};
    std::atomic<bool>     mute_{false};
    std::atomic<int64_t>  late_{0};
    std::atomic<int64_t>  count_{0};
    std::atomic<uint64_t> framesPulled_{0};
    Pull                  pull_ = nullptr;
    void*                 self_ = nullptr;
    int                   frames_ = 256;
    int                   periods_ = 2;
    int                   own_ = 0;
    size_t                keep_ = 0;
    std::string           label_ = "fake 1";
};

struct SpeakerRequest {
    int    frames  = 256;
    int    periods = 2;
    double retryMs = 100.0;
    double deafMs  = 250.0;
    bool   wait    = false;
};

struct SpeakerStats {
    bool               playing   = false;
    std::string        device;
    std::string        why;
    int64_t            opened    = 0;
    int64_t            lost      = 0;
    double             latencyMs = 0.0;
    uint64_t           underruns = 0;
    uint64_t           consumed  = 0;
    std::vector<float> cpuUs;
    std::vector<float> wallUs;
};

// Pulls from AudioRingBuffer on the audio device callback thread with lock-free hotplug auto-reconnect.
class Speaker {
public:
    Speaker(AudioRingBuffer& ring, std::unique_ptr<SoundDevice> device, SpeakerRequest req = {});
    ~Speaker();

    Speaker(const Speaker&) = delete;
    Speaker& operator=(const Speaker&) = delete;

    void         go() noexcept { waiting_.store(false, std::memory_order_release); }
    double       leadMs() const noexcept { return lead_.load(std::memory_order_acquire); }
    SpeakerStats stats() const;
    SoundDevice* device() const noexcept { return dev_.get(); }

private:
    void        loop();
    static void pulled(void* self, float* out, int frames);

    AudioRingBuffer&             ring_;
    std::unique_ptr<SoundDevice> dev_;
    SpeakerRequest               req_;
    std::thread                  th_;
    std::atomic<bool>            stopping_{false};
    std::atomic<bool>            feeding_{false};
    std::atomic<bool>            inside_{false};
    std::atomic<bool>            waiting_{false};
    std::atomic<int64_t>         lastPull_{0};
    std::atomic<double>          lead_{0.0};
    std::vector<float>           cpu_;
    std::vector<float>           wall_;
    std::atomic<size_t>          costs_{0};
    mutable std::mutex           m_;
    SpeakerStats                 st_{};
};

} // namespace ae::audio
