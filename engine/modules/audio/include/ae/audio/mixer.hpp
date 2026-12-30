#pragma once

#include "ae/audio/audio_trace.hpp"
#include "ae/audio/common.hpp"
#include "ae/audio/dsp_sfx.hpp"
#include "ae/audio/proc_music.hpp"
#include "ae/audio/room_acoustics.hpp"

#include <array>
#include <atomic>
#include <memory>

namespace ae::audio {

// Explicit AeAudioEventV3::flags bitmask supported by TickAudioPipeline & RealtimeMixer.
inline constexpr uint32_t kAudioEventFlagSpatial    = 1u << 0; // Explicit 3D world_pos (including origin (0,0,0))
inline constexpr uint32_t kAudioEventFlagNonSpatial = 1u << 1; // Explicit 2D stereo pan (ignores world_pos)
inline constexpr uint32_t kAudioEventFlagNoDuck     = 1u << 2; // Suppress sidechain ducking
inline constexpr uint32_t kAudioEventSupportedFlagsMask =
    kAudioEventFlagSpatial | kAudioEventFlagNonSpatial | kAudioEventFlagNoDuck;

// Controls whether moving a voice or listener overwrites explicit room acoustics source/listener positions.
enum class RoomPositionPolicy : uint8_t {
    ExplicitRoomGeometry = 0, // Preserve explicitly configured RoomAcousticsParams source/listener positions
    FollowLastMovedVoice = 1  // Legacy opt-in: mirror last moved voice relative to listener into room acoustics
};

// Generation-safe POD handle identifying an active voice inside RealtimeMixer.
// Stale handles (after voice completion, stop, or slot reuse) safely no-op and return false.
struct VoiceHandle {
    uint32_t slot       = 0u;
    uint32_t generation = 0u;

    constexpr bool valid() const noexcept { return generation != 0u; }
    constexpr explicit operator bool() const noexcept { return valid(); }
    constexpr bool operator==(const VoiceHandle& o) const noexcept {
        return slot == o.slot && generation == o.generation;
    }
    constexpr bool operator!=(const VoiceHandle& o) const noexcept {
        return !(*this == o);
    }
};

struct VoiceStartParams {
    Vec3        worldPos{};
    float       gain            = 1.0f;     // Initial linear voice gain [0.0f, 8.0f]
    float       pitch           = 1.0f;     // Initial playback pitch ratio [0.25f, 4.0f]
    float       reverbSend      = 0.25f;    // Base room acoustics wet send [0.0f, 2.0f]
    bool        loop            = false;    // Continuous seamless looping until stop_voice()
    size_t      loopStart       = 0u;       // Inclusive loop start sample index (default 0)
    size_t      loopEnd         = 0u;       // Exclusive loop end sample index (0 = full buffer size)
    bool        triggerDuck     = false;
    uint64_t    causeEventId    = 0u;
    uint32_t    cueId           = 0u;
    uint64_t    sourceTick      = 0u;
    // v0.1.2 live voice shaping & spatial parameters (all defaulted for v0.1.1 compatibility):
    float       lpfCutoffHz     = 20000.0f; // 2-pole Cytomic TPT SVF LPF cutoff [40, 20000] Hz (>=19900 = unity bypass)
    size_t      startOffset     = 0u;       // Initial playback sample offset (wraps mod size if loop, clamps if one-shot)
    PanLaw      panLaw          = PanLaw::NaturalSpatial;
    DistanceLaw distanceLaw     = DistanceLaw::InverseSquarePhysical;
    float       refDistance     = 1.0f;     // Reference distance in meters (> 0)
    float       maxDistance     = 50.0f;    // Max distance in meters (> refDistance)
    float       rolloff         = 1.0f;     // Distance rolloff factor (>= 0)
    float       smoothingTimeMs = 12.0f;    // Continuous C3 4-pole smoother 90% settling time [0, 200] ms
    bool        useMixerSpatialDefaults = false; // If true, inherits RealtimeMixer::defaultSpatialParams()
};

struct ListenerState {
    Vec3 pos{0.0f, 1.6f, 6.0f};
    Vec3 fwd{0.0f, 0.0f, -1.0f};
    Vec3 right{1.0f, 0.0f, 0.0f};
};

// Explicit deterministic scheduling status (P0-08: zero silent wraparound!)
enum class ScheduleStatus : uint8_t {
    Ok = 0,
    RejectedPastTimestamp = 1,
    RejectedQueueFull = 2,
    RejectedTooLong = 3,
    RejectedEmpty = 4,
    RejectedNonFinite = 5
};

const char* scheduleStatusName(ScheduleStatus s);

struct MixerBenchStats {
    uint64_t blocksRendered = 0;
    bool timingStatsMeasured = false;
    bool heapAllocsMeasured = false;
    double blockMedianUs = 0.0;
    double blockP95Us = 0.0;
    double blockP99Us = 0.0;
    double blockMaxUs = 0.0;
    double singleCoreBudgetPct = 0.0; // blockMedianUs / 2666.67 us * 100
    uint32_t sidechainDuckEvents = 0;
    float minSidechainGainDb = 0.0f;
    float minLimiterGainDb = 0.0f;
    uint64_t heapAllocsDuringRender = 0;

    // P0-08 explicit queue & policy counters
    uint64_t scheduledEventsAccepted = 0;
    uint64_t eventsTriggered = 0;
    uint64_t rejectedPastEvents = 0;
    uint64_t rejectedQueueFullEvents = 0;
    uint64_t rejectedTooLongEvents = 0;
    uint64_t rejectedInvalidEvents = 0;
    uint64_t droppedVoiceOverflowEvents = 0;

    // C04 fixed generational buffer slab pool telemetry
    uint64_t bufferPoolAllocations = 0;
    uint64_t bufferPoolReuses = 0;
    uint64_t bufferPoolReclaims = 0;
    uint64_t bufferPoolPeakLiveSlots = 0;
    uint64_t bufferPoolPeakBytes = 0;
};

// Real-time 48kHz stereo 128-sample block mixer (Wave 2 P0-08 & P1-08):
// - Absolute 64-bit sample timestamp sorted fixed-capacity event queue (ZERO ring-buffer wraparound!)
// - Exact sample-accurate block-level HRTF buffer voice streaming (ZERO heap allocs/frees in renderBlock)
// - 32 simultaneous real-time 12-mode HRTF voices + Procedural Adaptive Music
// - Parametric 24-tap Image-Source Early Reflections + Dynamic Eyring-Sabine 8-ch Hadamard FDN
// - -3.5 dB sidechain ducking on combat transients
// - ITU-R BS.1770-4 4x oversampled True-Peak lookahead limiter (<= -1.5 dBTP, exact 144-sample latency)
class RealtimeMixer {
public:
    static constexpr int kBlock = kBlockFrames;                         // 128
    static constexpr int kPerTick = kSamplesPerTick;                    // 800 (60 Hz)
    static constexpr int kMaxScheduledEvents = 512;                     // fixed-capacity sorted queue
    static constexpr int kMaxActiveBufferVoices = 64;                   // simultaneous streaming SFX buffers
    static constexpr int kMaxBufferSlots = kMaxScheduledEvents + kMaxActiveBufferVoices; // 576 fixed slab slots
    static constexpr int kMaxRealtimeVoices = 32;                       // live 12-mode synth voices
    static constexpr int kTotalVoiceSlots = kMaxActiveBufferVoices + kMaxRealtimeVoices; // 96 addressable voice slots
    static constexpr size_t kVoiceCmdQueueCap = 1024u;                  // lock-free power-of-2 SPSC command ring
    static constexpr int kLimiterLookahead = 144;                       // 3.0 ms lookahead @ 48kHz
    static constexpr uint64_t kDefaultMaxEventSamples = 48000ULL * 30;  // 30 s max single event length
    static constexpr uint32_t kAudioBusMusic   = 0u;
    static constexpr uint32_t kAudioBusSfx     = 1u;
    static constexpr uint32_t kAudioBusUi      = 2u;
    static constexpr uint32_t kAudioBusAmbient = 3u;
    static constexpr uint32_t kMaxAudioBuses   = 4u;                    // 0=Music, 1=SFX, 2=UI, 3=Ambient

    explicit RealtimeMixer(uint64_t seed = 20261227ULL, uint64_t epochSample = 0);
    RealtimeMixer(const RealtimeMixer&) = delete;
    RealtimeMixer& operator=(const RealtimeMixer&) = delete;

    void reset(uint64_t seed = 20261227ULL, uint64_t epochSample = 0);

    // Deterministic sample-accurate tick clock: sample = epoch + 800 * tick
    uint64_t tickToSample(uint32_t tick) const {
        return epochSample_ + static_cast<uint64_t>(kPerTick) * static_cast<uint64_t>(tick);
    }

    uint64_t cursorSample() const { return cursorSample_; }
    size_t pendingEventCount() const { return pendingCount_; }
    size_t bufferPoolAllocatedBytes() const noexcept { return bufPoolAllocatedBytes_; }
    size_t bufferPoolLiveSlots() const noexcept { return bufPoolLiveSlots_; }

    void setListener(const ListenerState& l) {
        listener_ = l;
        listenerDirty_ = true;
    }
    void setMusicIntensity(float intensity01, bool autoState = true) {
        music_.setIntensity(intensity01, autoState);
    }
    void setMusicState(MusicState st) { music_.setState(st); }
    void setMusicNoteOff(bool stopped) { music_.setNoteOff(stopped); }
    void setMusicEnabled(bool enabled) { musicEnabled_ = enabled; }
    void setMaxEventDurationSamples(uint64_t maxSamples) { maxEventDurationSamples_ = maxSamples; }
    void setMasterGainDb(double db) { masterGain_ = static_cast<float>(dbToLin(db)); }
    void setMusicBusGainDb(double db) { musicGain_ = static_cast<float>(dbToLin(db)); }
    void setSfxBusGainDb(double db) { sfxGain_ = static_cast<float>(dbToLin(db)); }
    void setMasterGainLinear(float lin) { masterGain_ = (std::isfinite(lin) && lin > 0.0f) ? lin : 0.0f; }
    void setSfxBusGainLinear(float lin) { sfxGain_ = (std::isfinite(lin) && lin > 0.0f) ? lin : 0.0f; }
    void setMusicBusGainLinear(float lin) { musicGain_ = (std::isfinite(lin) && lin > 0.0f) ? lin : 0.0f; }
    bool setBusGainLinear(uint32_t busId, float lin) noexcept;
    float busGainLinear(uint32_t busId) const noexcept;
    void setCullRadius(float radiusMeters) {
        cullRadius_ = (std::isfinite(radiusMeters) && radiusMeters > 0.0f) ? radiusMeters : 0.0f;
        listenerDirty_ = true;
    }
    float cullRadius() const noexcept { return cullRadius_; }
    void setAutoPeakDuckEnabled(bool enabled) noexcept { autoPeakDuckEnabled_ = enabled; }
    bool autoPeakDuckEnabled() const noexcept { return autoPeakDuckEnabled_; }
    void setRoomPositionPolicy(RoomPositionPolicy policy) noexcept { roomPositionPolicy_ = policy; }
    RoomPositionPolicy roomPositionPolicy() const noexcept { return roomPositionPolicy_; }

    // Mixer-level default spatial law & parameter smoothing configuration (v0.1.2).
    bool trySetDefaultSpatialParams(const VoiceSpatialParams& params) noexcept;
    void setDefaultSpatialParams(const VoiceSpatialParams& params) noexcept;
    VoiceSpatialParams defaultSpatialParams() const noexcept { return defaultSpatialParams_; }
    void setDefaultSmoothingTimeMs(float smoothingMs) noexcept;
    float defaultSmoothingTimeMs() const noexcept { return defaultSmoothingTimeMs_; }
    VoiceStartParams makeVoiceStartParams() const noexcept;

    // Parametric dynamic room acoustics (24-tap Image-Source ER + Eyring-Sabine 8ch Hadamard FDN).
    void setRoomAcoustics(const ae::acoustics::RoomAcousticsParams& params, bool immediate = false) noexcept {
        roomAcoustics_.setRoom(params, immediate);
    }
    const ae::acoustics::RoomAcousticsProcessor& roomAcoustics() const noexcept { return roomAcoustics_; }

    // Opt-in Why-Silent causal tracer (0 heap allocs & 1 branch when disabled).
    void setTraceEnabled(bool enabled);
    void setTraceRing(AudioTraceRing* externalRing) noexcept;
    bool traceEnabled() const noexcept { return trace_ != nullptr; }
    AudioTraceRing*       traceRing() noexcept { return trace_; }
    const AudioTraceRing* traceRing() const noexcept { return trace_; }
    WhySilentReport queryWhySilent(const WhySilentQuery& q) const noexcept;

    uint64_t lastBlockCauseEventId() const noexcept { return lastBlockCauseEventId_; }
    uint64_t lastBlockTick() const noexcept { return lastBlockTick_; }
    uint32_t lastBlockCueId() const noexcept { return lastBlockCueId_; }
    float    lastBlockMixRmsDbfs() const noexcept { return lastBlockMixRmsDbfs_; }

    // Trigger a live 12-mode HRTF voice directly inside the fixed 32-voice pool (zero alloc!)
    void triggerRealtimeVoice(const SfxParams& p, const Vec3& worldPos, bool triggerDuck = true,
                              uint64_t causeEventId = 0, uint32_t cueId = 0, uint64_t sourceTick = 0);

    // Start a live 12-mode HRTF voice and return its generation-safe VoiceHandle for live control.
    VoiceHandle start_realtime_voice(const SfxParams& p, const Vec3& worldPos, bool triggerDuck = true,
                                     uint64_t causeEventId = 0, uint32_t cueId = 0,
                                     uint64_t sourceTick = 0, float gain = 1.0f);

    // Start an immediate one-shot or continuous looping PCM buffer voice and return its generation-safe VoiceHandle.
    // Reuses pre-allocated generational BufferSlot slab memory (zero steady-state heap allocations).
    VoiceHandle start_buffer_voice(const std::vector<float>& mono,
                                   const VoiceStartParams& params,
                                   ScheduleStatus* outStatus = nullptr);
    VoiceHandle start_buffer_voice(const float* monoData, size_t monoFrames,
                                   const VoiceStartParams& params,
                                   ScheduleStatus* outStatus = nullptr);

    // Lock-free, zero-allocation live voice control (queued atomically for next renderBlock).
    // Returns false and safely no-ops if handle is invalid, finished, stopped, or stale after slot reuse.
    bool set_voice_position(VoiceHandle h, const Vec3& pos_m) noexcept;
    bool set_voice_position(VoiceHandle h, float x, float y, float z) noexcept {
        return set_voice_position(h, Vec3{x, y, z});
    }
    bool set_voice_gain(VoiceHandle h, float gain) noexcept;
    bool set_voice_pitch(VoiceHandle h, float pitch_ratio) noexcept;
    bool set_voice_lpf(VoiceHandle h, float cutoff_hz) noexcept;
    bool set_voice_reverb_send(VoiceHandle h, float reverb_send) noexcept;
    bool set_voice_spatial_params(VoiceHandle h, const VoiceSpatialParams& params) noexcept;
    bool set_voice_spatial_params(VoiceHandle h, PanLaw panLaw, DistanceLaw distanceLaw,
                                  float refDistance = 1.0f, float maxDistance = 50.0f,
                                  float rolloff = 1.0f) noexcept {
        return set_voice_spatial_params(h, VoiceSpatialParams{panLaw, distanceLaw, refDistance, maxDistance, rolloff});
    }
    bool set_voice_smoothing_ms(VoiceHandle h, float smoothing_ms) noexcept;
    bool stop_voice(VoiceHandle h, float fade_out_sec = 0.010f) noexcept;
    bool is_voice_active(VoiceHandle h) const noexcept;

    // Schedule a mono SFX buffer at an absolute 64-bit sample timestamp (NO ring wraparound!).
    // Enforces explicit rejection policies for past timestamps, queue overflow, and over-long tails.
    ScheduleStatus scheduleSfxBufferAt(uint64_t absSample, const std::vector<float>& mono,
                                       const Vec3& worldPos, float reverbSend, bool triggerDuck,
                                       uint64_t causeEventId = 0, uint32_t cueId = 0,
                                       float eventGain = 1.0f, uint64_t sourceTick = 0);

    // Extended scheduler carrying explicit bus routing, playback pitch, non-spatial pan, and event flags.
    ScheduleStatus scheduleSfxBufferAtEx(uint64_t absSample, const std::vector<float>& mono,
                                         const Vec3& worldPos, float reverbSend, bool triggerDuck,
                                         uint64_t causeEventId, uint32_t cueId,
                                         float eventGain, uint64_t sourceTick,
                                         uint32_t busId, float pitch, float pan,
                                         uint32_t flags, bool isSpatial);

    // Render one 128-sample block with ZERO heap allocations or frees.
    // Optional pre-limiter stereo bus (externalPreLimiterL/R, length kBlock) is summed into the
    // master bus BEFORE the DC blocker and 4x oversampled True-Peak limiter stage.
    void renderBlock(float* outL, float* outR,
                     const float* externalPreLimiterL = nullptr,
                     const float* externalPreLimiterR = nullptr);

    MixerBenchStats stats() const { return stats_; }
    ProceduralMusicEngine& music() { return music_; }

private:
    // Generational fixed-capacity PCM buffer slab slot (reclaimed immediately on voice finish/drop)
    struct BufferSlot {
        std::vector<float> samples;
        uint32_t generation = 1;
        int32_t nextFree = -1;
        bool inUse = false;
    };

    // Pending scheduled buffer event in fixed-capacity sorted queue
    struct PendingBufferEvent {
        uint64_t startSample = 0;
        uint64_t seqId = 0;
        uint64_t causeEventId = 0;
        uint64_t sourceTick = 0;
        uint32_t cueId = 0;
        uint32_t busId = kAudioBusSfx;
        uint32_t flags = 0;
        float eventGain = 1.0f;
        float pitch = 1.0f;
        float pan = 0.0f;
        bool isSpatial = true;
        const float* monoData = nullptr;
        size_t monoSize = 0;
        int32_t bufferSlot = -1;
        uint32_t bufferGen = 0;
        Vec3 worldPos{};
        float reverbSend = 0.25f;
        bool triggerDuck = false;
    };

    // Lock-free SPSC voice control command (POD, zero heap alloc)
    enum class VoiceCmdKind : uint8_t {
        SetPosition      = 0,
        SetGain          = 1,
        SetPitch         = 2,
        Stop             = 3,
        SetLpf           = 4,
        SetReverbSend    = 5,
        SetSpatialParams = 6,
        SetSmoothingMs   = 7
    };

    struct VoiceCmd {
        VoiceCmdKind kind = VoiceCmdKind::SetPosition;
        uint8_t      u0   = 0u;
        uint8_t      u1   = 0u;
        uint8_t      pad  = 0u;
        VoiceHandle  handle{};
        float        a = 0.0f;
        float        b = 0.0f;
        float        c = 0.0f;
    };

    // Active block-streaming HRTF voice (zero heap allocation/free in renderBlock!)
    struct ActiveBufferVoice {
        static constexpr int kItdBuf = 64; // power of 2 (> 32 max ITD samples)
        bool active = false;
        uint32_t generation = 0u;
        uint64_t causeEventId = 0;
        uint64_t sourceTick = 0;
        uint32_t cueId = 0;
        uint32_t busId = kAudioBusSfx;
        uint32_t flags = 0;
        bool isSpatial = true;
        float stereoPan = 0.0f;
        float eventGain = 1.0f;
        float rawDistance = 0.0f;
        float distanceAtten = 1.0f;
        const float* monoData = nullptr;
        size_t monoSize = 0;
        size_t readPos = 0;
        double readPosF = 0.0;
        int32_t bufferSlot = -1;
        uint32_t bufferGen = 0;
        Vec3 worldPos{};
        VoiceSpatialParams spatialParams{};
        float smoothAlpha = computeSmoothAlpha(12.0f);
        int delayL = 0;
        int delayR = 0;
        int maxDelay = 0;
        float curDelayL = 0.0f;
        float targetDelayL = 0.0f;
        float curDelayR = 0.0f;
        float targetDelayR = 0.0f;
        float gainL = 0.707f;
        float gainR = 0.707f;
        float targetGainL = 0.707f;
        float targetGainR = 0.707f;
        float curUserGain = 1.0f;
        float targetUserGain = 1.0f;
        float curPitch = 1.0f;
        float targetPitch = 1.0f;
        float alphaL = 0.0f;
        float alphaR = 0.0f;
        float targetAlphaL = 0.0f;
        float targetAlphaR = 0.0f;
        float stL = 0.0f;
        float stR = 0.0f;
        float baseReverbSend = 0.25f;
        float reverbSend = 0.25f;
        float targetReverbSend = 0.25f;
        bool  explicitReverbSend = false;
        bool  rearHemisphere = false;
        bool  loop = false;
        size_t loopStart = 0u;
        size_t loopEnd = 0u;
        bool  stopping = false;
        int   fadeOutRemaining = 0;
        int   fadeOutTotal = 0;
        float fadeStartEnv = 1.0f;
        float fadeEnv = 1.0f;
        bool  liveControlled = false;
        bool  tracePending = false;
        bool  traceEmittedAudible = false;
        bool  traceEmittedSilence = false;
        float maxObservedPostGainPeak = 0.0f;
        float maxObservedRawPeak = 0.0f;
        uint64_t traceScheduledSample = 0;
        BiquadF pinna;
        CytomicLpf lpf{};
        SmoothParam smGainL{};
        SmoothParam smGainR{};
        SmoothParam smUserGain{};
        SmoothParam smPitch{};
        SmoothParam smAlphaL{};
        SmoothParam smAlphaR{};
        SmoothParam smReverbSend{};
        SmoothParam smDelayL{};
        SmoothParam smDelayR{};
        SmoothParam smLpfG{};
        SmoothParam smLpfMix{};
        float itdRingL[kItdBuf]{};
        float itdRingR[kItdBuf]{};
        int itdWrite = 0;

        void start(const PendingBufferEvent& ev, const ListenerState& listener, float cullRadius,
                   const VoiceSpatialParams& defaultSpatial, float defaultSmoothMs);
        void startLive(const float* data, size_t size, int32_t slotIdx, uint32_t slotGen,
                       const VoiceStartParams& params, const ListenerState& listener, float cullRadius,
                       const VoiceSpatialParams& defaultSpatial);
        void updateSpatial(const Vec3& pos, const ListenerState& listener, float cullRadius, bool snap) noexcept;
        void setUserGain(float g, bool snap = false) noexcept;
        void setPitch(float p, bool snap = false) noexcept;
        void setLpf(float cutoffHz, bool snap = false) noexcept;
        void setReverbSend(float send, bool snap = false) noexcept;
        void setSpatialParams(const VoiceSpatialParams& sp, const ListenerState& listener,
                              float cullRadius, bool snap = false) noexcept;
        void setSmoothingTimeMs(float ms) noexcept;
        void requestStop(float fadeOutSec) noexcept;
        void renderRangeAdd(float* dryL, float* dryR, float* sendL, float* sendR, int startIdx, int endIdx,
                            float* outPeakAbs = nullptr, float* outRawPeakAbs = nullptr);
    };

    void resetBufferPool(bool releaseMemory);
    int32_t acquireBufferSlot(const float* monoData, size_t monoFrames, uint32_t& outGen);
    int32_t acquireBufferSlot(const std::vector<float>& mono, uint32_t& outGen);
    void releaseBufferSlot(int32_t slotIdx, uint32_t gen) noexcept;
    bool enqueueVoiceCmd(const VoiceCmd& cmd) noexcept;
    void drainVoiceCommands() noexcept;
    void releaseBufferVoiceSlot(int v) noexcept;
    void releaseModalVoiceSlot(int v) noexcept;
    void syncRoomAcousticsForSource(const Vec3& worldPos) noexcept;
    void processReverbBlock(const float* inL, const float* inR, float* wetL, float* wetR);
    void processLimiterBlock(float* ioL, float* ioR);
    float detectTruePeak4x(float x, int ch);

    uint64_t seed_ = 20261227ULL;
    uint64_t epochSample_ = 0;
    uint64_t cursorSample_ = 0;
    uint64_t nextSeqId_ = 1;
    uint64_t maxEventDurationSamples_ = kDefaultMaxEventSamples;
    bool musicEnabled_ = true;

    ListenerState listener_{};
    VoiceSpatialParams defaultSpatialParams_{};
    float defaultSmoothingTimeMs_ = 12.0f;
    ProceduralMusicEngine music_;
    RealtimeModalVoice voices_[kMaxRealtimeVoices]{};
    int nextVoiceSlot_ = 0;

    // Generational freelist slab pool for scheduled SFX PCM buffers (O(1) steady-state memory, zero leak!)
    std::array<BufferSlot, kMaxBufferSlots> bufPool_{};
    int32_t bufPoolFreeHead_ = -1;
    size_t bufPoolLiveSlots_ = 0;
    size_t bufPoolAllocatedBytes_ = 0;

    // Fixed-capacity sorted absolute-timestamp event queue (ascending by (startSample, seqId))
    std::array<PendingBufferEvent, kMaxScheduledEvents> pendingQueue_{};
    size_t pendingCount_ = 0;

    // Fixed-capacity active streaming SFX buffer voices (zero allocation in renderBlock)
    std::array<ActiveBufferVoice, kMaxActiveBufferVoices> activeBufVoices_{};

    // Lock-free SPSC voice control command queue + atomic generation/active shadow tables
    std::array<VoiceCmd, kVoiceCmdQueueCap>          voiceCmdQueue_{};
    alignas(64) std::atomic<uint32_t>                voiceCmdWrite_{0u};
    alignas(64) std::atomic<uint32_t>                voiceCmdRead_{0u};
    std::array<std::atomic<uint32_t>, kTotalVoiceSlots> voiceGenAtomic_{};
    std::array<std::atomic<uint8_t>, kTotalVoiceSlots>  voiceActiveAtomic_{};
    bool                                             listenerDirty_ = false;

    // Gains & Sidechain ducking (-3.5 dB target)
    float masterGain_ = 1.0f;
    float musicGain_ = 0.85f;
    float sfxGain_ = 0.95f;
    float uiBusGain_ = 1.0f;
    float ambientBusGain_ = 1.0f;
    float duckGain_ = 1.0f;
    int duckHoldCounter_ = 0;
    bool pendingVoiceDuck_ = false;
    bool autoPeakDuckEnabled_ = false;
    RoomPositionPolicy roomPositionPolicy_ = RoomPositionPolicy::ExplicitRoomGeometry;
    float duckTargetLin_ = static_cast<float>(dbToLin(-3.5));

    // DC blocker state (10 Hz 1st-order HPF)
    float dcPrevIn_[2]{};
    float dcPrevOut_[2]{};

    // Parametric 24-tap Image-Source Early Reflections + Dynamic Eyring-Sabine 8ch Hadamard FDN (zero-alloc!)
    ae::acoustics::RoomAcousticsProcessor roomAcoustics_;

    // 4x Oversampled True-Peak Lookahead Limiter (fixed-size O(1) monotonic deque, zero-alloc!)
    static constexpr int kTpTaps = 12;
    static constexpr int kMonoDequeCap = 256; // power of 2 > kLimiterLookahead
    float tpHist_[2][kTpTaps]{};
    float tpKernel_[4][kTpTaps]{};
    float limDelayL_[kLimiterLookahead]{};
    float limDelayR_[kLimiterLookahead]{};
    uint64_t limMonoIdx_[kMonoDequeCap]{};
    float limMonoVal_[kMonoDequeCap]{};
    int limMonoHead_ = 0;
    int limMonoTail_ = 0;
    uint64_t limSampleCounter_ = 0;
    int limWrite_ = 0;
    float limEnv_ = 1.0f;
    float limCeilingLin_ = static_cast<float>(dbToLin(-1.85)); // margin below -1.5 dBTP

    // Scratch block buffers (member-owned, zero stack/heap churn)
    float blkMusicL_[kBlock]{};
    float blkMusicR_[kBlock]{};
    float blkMusicSendL_[kBlock]{};
    float blkMusicSendR_[kBlock]{};
    float blkSfxDryL_[kBlock]{};
    float blkSfxDryR_[kBlock]{};
    float blkSfxSendL_[kBlock]{};
    float blkSfxSendR_[kBlock]{};
    float blkAuxDryL_[kBlock]{};
    float blkAuxDryR_[kBlock]{};
    float blkAuxSendL_[kBlock]{};
    float blkAuxSendR_[kBlock]{};
    float blkWetL_[kBlock]{};
    float blkWetR_[kBlock]{};

    // Opt-in Why-Silent causal trace state (nullptr by default -> 0 heap allocs)
    std::unique_ptr<AudioTraceRing> ownedTrace_;
    AudioTraceRing* trace_ = nullptr;
    float cullRadius_ = 0.0f;
    uint64_t lastBlockCauseEventId_ = 0;
    uint64_t lastBlockTick_ = 0;
    uint32_t lastBlockCueId_ = 0;
    float lastBlockMixRmsDbfs_ = -120.0f;

    MixerBenchStats stats_{};
};

} // namespace ae::audio
