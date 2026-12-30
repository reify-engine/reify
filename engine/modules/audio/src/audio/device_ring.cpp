// engine/modules/audio/src/audio/device_ring.cpp — Lock-free SPSC AudioRingBuffer & TickAudioPipeline.
// Zero libm transcendental calls (passes tools/lint_det_math.sh).

#include "ae/audio/device.hpp"
#include "ae/core/types.hpp"

#include <algorithm>
#include <array>
#include <cstdio>
#include <cstring>

namespace ae::audio {

namespace {

// Self-contained FIPS 180-4 SHA-256 for streaming reference PCM hashing (O(1) memory, zero OpenSSL dep).
constexpr uint32_t kSha256K[64] = {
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

uint32_t nextPow2(uint32_t v) noexcept {
    if (v <= AudioRingBuffer::kMinCapacityFrames) return AudioRingBuffer::kMinCapacityFrames;
    if (v >= AudioRingBuffer::kMaxCapacityFrames) return AudioRingBuffer::kMaxCapacityFrames;
    uint32_t p = AudioRingBuffer::kMinCapacityFrames;
    while (p < v && p < AudioRingBuffer::kMaxCapacityFrames) p <<= 1u;
    return p;
}

inline float absF(float x) noexcept {
    return (x < 0.0f) ? -x : x;
}

} // namespace

struct TickAudioPipeline::ShaState {
    uint32_t h[8]{};
    uint8_t  block[64]{};
    size_t   blockLen = 0;
    uint64_t totalBits = 0;

    ShaState() { reset(); }

    void reset() noexcept {
        h[0] = 0x6a09e667u; h[1] = 0xbb67ae85u; h[2] = 0x3c6ef372u; h[3] = 0xa54ff53au;
        h[4] = 0x510e527fu; h[5] = 0x9b05688cu; h[6] = 0x1f83d9abu; h[7] = 0x5be0cd19u;
        blockLen = 0;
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
        ShaState copy = *this;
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
            std::snprintf(out + i * 8, 9, "%08x", copy.h[i]);
        }
        out[64] = '\0';
        return std::string(out, 64);
    }
};

// =============================================================================
// AudioRingBuffer
// =============================================================================
AudioRingBuffer::AudioRingBuffer(uint32_t capacityFrames)
    : requestedCap_(capacityFrames) {
    cap_  = nextPow2(capacityFrames);
    mask_ = cap_ - 1u;
    buf_.assign(static_cast<size_t>(cap_) * 2u, 0.0f);
}

void AudioRingBuffer::reset() noexcept {
    writeIdx_.store(0, std::memory_order_release);
    readIdx_.store(0, std::memory_order_release);
    underrunCount_.store(0, std::memory_order_release);
    underrunFrames_.store(0, std::memory_order_release);
    overrunDrops_.store(0, std::memory_order_release);
    clippedSamples_.store(0, std::memory_order_release);
    nonFiniteSamples_.store(0, std::memory_order_release);
    std::fill(buf_.begin(), buf_.end(), 0.0f);
}

uint32_t AudioRingBuffer::availableRead() const noexcept {
    const uint64_t w = writeIdx_.load(std::memory_order_acquire);
    const uint64_t r = readIdx_.load(std::memory_order_acquire);
    return (w >= r) ? static_cast<uint32_t>(w - r) : 0u;
}

uint32_t AudioRingBuffer::availableWrite() const noexcept {
    const uint32_t avail = availableRead();
    return (avail < cap_) ? (cap_ - avail) : 0u;
}

uint32_t AudioRingBuffer::pushFrames(const float* stereoInterleaved, uint32_t frames,
                                     uint64_t causeEventId, uint64_t tick, uint32_t cueId,
                                     float mixRmsDbfs) noexcept {
    if (!stereoInterleaved || frames == 0u) return 0u;
    const uint64_t w = writeIdx_.load(std::memory_order_relaxed);
    const uint64_t r = readIdx_.load(std::memory_order_acquire);
    const uint32_t used = (w >= r) ? static_cast<uint32_t>(w - r) : 0u;
    const uint32_t freeFrames = (used < cap_) ? (cap_ - used) : 0u;
    const uint32_t toWrite = std::min(frames, freeFrames);
    if (toWrite < frames) {
        const uint32_t dropped = frames - toWrite;
        overrunDrops_.fetch_add(dropped, std::memory_order_relaxed);
        if (trace_ != nullptr) {
            AudioTraceEntry te{};
            te.tick                 = tick;
            te.cause_event_id       = causeEventId;
            te.cue_id               = cueId;
            te.cursor_sample        = w;
            te.ring_dropped_frames  = dropped;
            te.ring_capacity_frames = cap_;
            te.ring_used_frames     = used;
            te.mix_rms_dbfs         = mixRmsDbfs;
            te.stage                = AudioTraceStage::RING_DEVICE;
            te.reason               = AudioSilenceReason::DEVICE_RING_DROP;
            te.is_underrun          = 0u;
            trace_->record(te);
        }
    }
    uint64_t clips = 0;
    uint64_t nonFin = 0;
    for (uint32_t i = 0; i < toWrite; ++i) {
        const uint32_t slot = static_cast<uint32_t>((w + i) & mask_) * 2u;
        float l = stereoInterleaved[i * 2u];
        float rr = stereoInterleaved[i * 2u + 1u];
        if (!ae::core::is_finite_f32(l)) { ++nonFin; l = 0.0f; }
        if (!ae::core::is_finite_f32(rr)) { ++nonFin; rr = 0.0f; }
        if (absF(l) > 1.0f) ++clips;
        if (absF(rr) > 1.0f) ++clips;
        buf_[slot]      = l;
        buf_[slot + 1u] = rr;
    }
    if (clips > 0) clippedSamples_.fetch_add(clips, std::memory_order_relaxed);
    if (nonFin > 0) nonFiniteSamples_.fetch_add(nonFin, std::memory_order_relaxed);
    writeIdx_.store(w + toWrite, std::memory_order_release);
    return toWrite;
}

uint32_t AudioRingBuffer::pullFrames(float* outStereoInterleaved, uint32_t frames) noexcept {
    if (!outStereoInterleaved || frames == 0u) return 0u;
    const uint64_t r = readIdx_.load(std::memory_order_relaxed);
    const uint64_t w = writeIdx_.load(std::memory_order_acquire);
    const uint32_t avail = (w >= r) ? static_cast<uint32_t>(w - r) : 0u;
    const uint32_t toRead = std::min(frames, avail);

    for (uint32_t i = 0; i < toRead; ++i) {
        const uint32_t slot = static_cast<uint32_t>((r + i) & mask_) * 2u;
        outStereoInterleaved[i * 2u]      = buf_[slot];
        outStereoInterleaved[i * 2u + 1u] = buf_[slot + 1u];
    }
    if (toRead < frames) {
        const uint32_t missing = frames - toRead;
        std::memset(outStereoInterleaved + toRead * 2u, 0,
                    static_cast<size_t>(missing) * 2u * sizeof(float));
        underrunCount_.fetch_add(1u, std::memory_order_relaxed);
        underrunFrames_.fetch_add(missing, std::memory_order_relaxed);
        if (trace_ != nullptr) {
            AudioTraceEntry te{};
            te.cursor_sample        = r;
            te.ring_dropped_frames  = missing;
            te.ring_capacity_frames = cap_;
            te.ring_used_frames     = avail;
            te.stage                = AudioTraceStage::RING_DEVICE;
            te.reason               = AudioSilenceReason::DEVICE_RING_DROP;
            te.is_underrun          = 1u;
            trace_->recordConsumer(te);
        }
    }
    readIdx_.store(r + toRead, std::memory_order_release);
    return toRead;
}

// =============================================================================
// TickAudioPipeline
// =============================================================================
TickAudioPipeline::TickAudioPipeline(uint64_t seed, uint32_t ringCapacityFrames, bool enableMusic)
    : sha_(std::make_unique<ShaState>()), mixer_(seed, 0ULL), ring_(ringCapacityFrames) {
    reset(seed, enableMusic);
}

TickAudioPipeline::~TickAudioPipeline() = default;

void TickAudioPipeline::reset(uint64_t seed, bool enableMusic) {
    sha_->reset();
    mixer_.reset(seed, 0ULL);
    mixer_.setMusicEnabled(enableMusic);
    ring_.reset();
    if (hasConfiguredClock_) {
        clock_ = configuredClock_;
        clock_.base_tick = 0ULL;
        clock_.audio_epoch_sample = 0ULL;
        clock_.audio_samples_remainder = 0u;
    } else {
        clock_ = ae_clock_init_60hz_48khz(0ULL);
    }
    totalTicks_ = 0;
    totalBlocks_ = 0;
    totalSamples_ = 0;
    clippedSamples_ = 0;
    nonFiniteSamples_ = 0;
    maxAbsSample_ = 0.0f;
    causalLog_.clear();
    causalLog_.reserve(kMaxCausalLogEntries);
    causalLogWritePos_ = 0;
    totalCausalEvents_ = 0;
    causalLogEvicted_  = 0;
    pluginPcmQueue_.clear();
    pluginPcmReadPos_  = 0;
}

void TickAudioPipeline::resetAtTick(uint64_t seed, uint64_t baseTick, bool enableMusic) {
    reset(seed, enableMusic);
    if (baseTick == 0ULL) return;
    uint64_t spt = 0ULL;
    if (!ae_clock_samples_per_tick(&clock_, &spt) || spt == 0ULL || clock_.audio_block_frames == 0u) {
        return;
    }
    const uint64_t totalSamplesBefore = baseTick * spt;
    const uint64_t blkFrames          = static_cast<uint64_t>(clock_.audio_block_frames);
    const uint64_t blocksBefore       = totalSamplesBefore / blkFrames;
    const uint64_t remBefore          = totalSamplesBefore % blkFrames;
    const uint64_t cursorBefore       = blocksBefore * blkFrames;
    clock_.base_tick                  = baseTick;
    clock_.audio_epoch_sample         = 0ULL;
    clock_.audio_samples_remainder    = static_cast<uint32_t>(remBefore);
    mixer_.reset(seed, cursorBefore);
    mixer_.setMusicEnabled(enableMusic);
}

bool TickAudioPipeline::configureClock(uint32_t tickNum,
                                       uint32_t tickDen,
                                       uint32_t sampleHz,
                                       uint32_t blockFrames) noexcept {
    if (tickNum == 0u || tickDen == 0u || sampleHz != 48000u || blockFrames != kDeviceBlockFrames) {
        return false;
    }
    AeRationalClock clk = ae_clock_init_60hz_48khz(0ULL);
    clk.tick_num           = tickNum;
    clk.tick_den           = tickDen;
    clk.audio_sample_hz    = sampleHz;
    clk.audio_block_frames = blockFrames;
    uint64_t spt = 0ULL;
    if (!ae_clock_samples_per_tick(&clk, &spt) || spt == 0ULL) {
        return false;
    }
    configuredClock_    = clk;
    hasConfiguredClock_ = true;
    clock_              = clk;
    return true;
}

void TickAudioPipeline::setTraceEnabled(bool enabled) {
    mixer_.setTraceEnabled(enabled);
    ring_.setTraceRing(mixer_.traceRing());
}

void TickAudioPipeline::setTraceRing(AudioTraceRing* externalRing) noexcept {
    mixer_.setTraceRing(externalRing);
    ring_.setTraceRing(externalRing);
}

ScheduleStatus TickAudioPipeline::submitEvent(const AeAudioEventV3& ev,
                                              const std::vector<float>& monoSfx,
                                              float reverbSend,
                                              bool triggerDuck) {
    auto recordAndReturn = [&](ScheduleStatus st) -> ScheduleStatus {
        const AudioCausalRecord rec{ev.sample_time, ev.cause_event_id, ev.cue_id, st};
        ++totalCausalEvents_;
        if (causalLog_.size() < kMaxCausalLogEntries) {
            causalLog_.push_back(rec);
        } else {
            causalLog_[causalLogWritePos_] = rec;
            causalLogWritePos_ = (causalLogWritePos_ + 1u) % kMaxCausalLogEntries;
            ++causalLogEvicted_;
        }
        return st;
    };

    // Validate flags, bus_id, pan, pitch, gain, and world_pos before scheduling.
    const bool badFlags = ((ev.flags & ~kAudioEventSupportedFlagsMask) != 0u) ||
                          (((ev.flags & kAudioEventFlagSpatial) != 0u) &&
                           ((ev.flags & kAudioEventFlagNonSpatial) != 0u));
    const bool badFields = badFlags ||
                           ev.bus_id >= RealtimeMixer::kMaxAudioBuses ||
                           !ae::core::is_finite_f32(ev.gain) || ev.gain < 0.0f ||
                           !ae::core::is_finite_f32(ev.pan) || ev.pan < -1.0f || ev.pan > 1.0f ||
                           !ae::core::is_finite_f32(ev.pitch) || ev.pitch < 0.0f ||
                           !ae::core::is_finite_f32(ev.world_pos[0]) ||
                           !ae::core::is_finite_f32(ev.world_pos[1]) ||
                           !ae::core::is_finite_f32(ev.world_pos[2]) ||
                           !ae::core::is_finite_f32(reverbSend) || reverbSend < 0.0f;
    if (badFields) {
        if (mixer_.traceRing() != nullptr) {
            AudioTraceEntry te{};
            te.tick             = clock_.base_tick;
            te.cause_event_id   = ev.cause_event_id;
            te.cue_id           = ev.cue_id;
            te.scheduled_sample = ev.sample_time;
            te.cursor_sample    = mixer_.cursorSample();
            te.stage            = AudioTraceStage::SCHEDULE;
            te.reason           = AudioSilenceReason::INVALID_AUDIO_EVENT;
            te.schedule_status  = static_cast<uint8_t>(ScheduleStatus::RejectedNonFinite);
            mixer_.traceRing()->record(te);
        }
        return recordAndReturn(ScheduleStatus::RejectedNonFinite);
    }

    const Vec3 pos{ev.world_pos[0], ev.world_pos[1], ev.world_pos[2]};
    bool isSpatial = true;
    if ((ev.flags & kAudioEventFlagSpatial) != 0u) {
        // Explicit spatial flag preserves exact world origin (0,0,0) as a real 3D coordinate.
        isSpatial = true;
    } else if ((ev.flags & kAudioEventFlagNonSpatial) != 0u) {
        isSpatial = false;
    } else {
        // Default ABI v3 semantics when neither mode bit is set:
        // non-zero world_pos -> spatial 3D; exact (0,0,0) with non-zero pan -> 2D stereo pan;
        // exact (0,0,0) with pan == 0 -> spatial at world origin (0,0,0).
        const bool isOrigin = (pos.x == 0.0f && pos.y == 0.0f && pos.z == 0.0f);
        isSpatial = !(isOrigin && ev.pan != 0.0f);
    }

    const float effPitch = (ev.pitch == 0.0f) ? 1.0f : clampf(ev.pitch, 0.25f, 4.0f);
    const bool effDuck = triggerDuck && ((ev.flags & kAudioEventFlagNoDuck) == 0u);

    const ScheduleStatus st = mixer_.scheduleSfxBufferAtEx(
        ev.sample_time, monoSfx, pos, reverbSend, effDuck,
        ev.cause_event_id, ev.cue_id, ev.gain, clock_.base_tick,
        ev.bus_id, effPitch, ev.pan, ev.flags, isSpatial);
    return recordAndReturn(st);
}

ScheduleStatus TickAudioPipeline::submitCueEvent(const AeAudioEventV3& ev,
                                                 uint64_t sfxSeed,
                                                 float intensity,
                                                 float reverbSend) {
    SfxParams p{};
    p.kind        = static_cast<SfxKind>(ev.cue_id % 7u);
    p.eventId     = sfxSeed ^ ev.cause_event_id ^ (static_cast<uint64_t>(ev.cue_id) * 0x9E3779B97F4A7C15ULL);
    p.velocity    = clampf(intensity * (ev.gain > 0.0f ? ev.gain : 1.0f), 0.1f, 1.0f);
    p.durationSec = 0.18f;
    std::vector<float> mono = synthesizeSfxMono(p);
    return submitEvent(ev, mono, reverbSend, ev.gain > 0.0f);
}

uint32_t TickAudioPipeline::advanceTick(std::vector<float>* outTickPcm,
                                        const float* pluginStereoPcm,
                                        uint32_t pluginFrames) {
    uint32_t blocksDue = 0u;
    bool subSimDue = false;
    ae_clock_advance_tick(&clock_, &blocksDue, &subSimDue);
    (void)subSimDue;
    if (pluginStereoPcm && pluginFrames > 0u) {
        const size_t nFloats = static_cast<size_t>(pluginFrames) * 2u;
        pluginPcmQueue_.insert(pluginPcmQueue_.end(), pluginStereoPcm, pluginStereoPcm + nFloats);
    }
    if (outTickPcm) {
        outTickPcm->clear();
        outTickPcm->reserve(static_cast<size_t>(blocksDue) * kDeviceBlockFrames * 2u);
    }

    for (uint32_t b = 0; b < blocksDue; ++b) {
        float extL[kDeviceBlockFrames]{};
        float extR[kDeviceBlockFrames]{};
        bool hasExt = false;
        for (int i = 0; i < kDeviceBlockFrames; ++i) {
            if (pluginPcmReadPos_ + 1u < pluginPcmQueue_.size()) {
                float el = pluginPcmQueue_[pluginPcmReadPos_];
                float er = pluginPcmQueue_[pluginPcmReadPos_ + 1u];
                pluginPcmReadPos_ += 2u;
                if (!ae::core::is_finite_f32(el)) { ++nonFiniteSamples_; el = 0.0f; }
                if (!ae::core::is_finite_f32(er)) { ++nonFiniteSamples_; er = 0.0f; }
                extL[i] = el;
                extR[i] = er;
                hasExt  = true;
            }
        }
        mixer_.renderBlock(blkL_, blkR_, hasExt ? extL : nullptr, hasExt ? extR : nullptr);
        for (int i = 0; i < kDeviceBlockFrames; ++i) {
            float l = ae::core::canonical_zero(blkL_[i]);
            float r = ae::core::canonical_zero(blkR_[i]);
            if (!ae::core::is_finite_f32(l)) ++nonFiniteSamples_;
            if (!ae::core::is_finite_f32(r)) ++nonFiniteSamples_;
            const float al = absF(l);
            const float ar = absF(r);
            if (al > maxAbsSample_) maxAbsSample_ = al;
            if (ar > maxAbsSample_) maxAbsSample_ = ar;
            if (al > 1.0f) { ++clippedSamples_; l = clampf(l, -1.0f, 1.0f); }
            if (ar > 1.0f) { ++clippedSamples_; r = clampf(r, -1.0f, 1.0f); }
            interleaved_[i * 2]     = l;
            interleaved_[i * 2 + 1] = r;
        }
        sha_->update(interleaved_, sizeof(interleaved_));
        ring_.pushFrames(interleaved_, kDeviceBlockFrames,
                         mixer_.lastBlockCauseEventId(),
                         mixer_.lastBlockTick(),
                         mixer_.lastBlockCueId(),
                         mixer_.lastBlockMixRmsDbfs());
        if (outTickPcm) {
            outTickPcm->insert(outTickPcm->end(), interleaved_, interleaved_ + kDeviceBlockFrames * 2);
        }
        ++totalBlocks_;
        totalSamples_ += kDeviceBlockFrames;
    }
    if (pluginPcmReadPos_ >= pluginPcmQueue_.size()) {
        pluginPcmQueue_.clear();
        pluginPcmReadPos_ = 0u;
    } else if (pluginPcmReadPos_ >= 4096u) {
        pluginPcmQueue_.erase(pluginPcmQueue_.begin(),
                              pluginPcmQueue_.begin() + static_cast<std::ptrdiff_t>(pluginPcmReadPos_));
        pluginPcmReadPos_ = 0u;
    }
    ++totalTicks_;
    return blocksDue;
}

std::string TickAudioPipeline::referencePcmSha256() const {
    return sha_->hexDigest();
}

} // namespace ae::audio
