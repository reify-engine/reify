// tests/audio/ae_v011_platform_audio_test.cpp
// Reify platform wheel & live audio voice verification gate:
//   1. Platform Mouse Wheel (SDL_EVENT_MOUSE_WHEEL NORMAL & FLIPPED, fractional trackpad deltas,
//      window-normalized and point cursor coordinates, AeActionMap wheel translation).
//   2. RealtimeMixer Live Voice Control:
//      - Generation-safe VoiceHandle & stale-handle rejection after slot reuse
//      - Continuous seamless looping across buffer boundaries
//      - Live 3D position sweep (stereo pan L>R / R>L, distance attenuation near>far, room send update)
//      - Click-free per-sample gain interpolation across sudden gain steps (1.0 -> 0.15 -> 0.85)
//      - Smooth fade-out stop_voice() & Why-Silent causal tracer observability
//      - Live pitch control & modal voice pool live control
//      - Zero heap allocations (0 calls, 0 B growth) across 100,000 blocks with per-block live updates
//      - 0-bit cross-compiler (Clang 18 == GCC 13) & cross-ISA (x86_64 == ARM64) PCM SHA-256 parity

#include "ae/audio/mixer.hpp"
#include "ae/platform/action_map.hpp"
#include "ae/platform/window.hpp"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <new>
#include <string>
#include <vector>

using namespace ae::audio;
using namespace ae::platform;

// =============================================================================
// Global operator new tracker for unforgeable 0-alloc proof (disabled under ASan)
// =============================================================================
#if defined(__has_feature)
#define AE_V011_HAS_ASAN __has_feature(address_sanitizer)
#define AE_V011_HAS_UBSAN __has_feature(undefined_behavior_sanitizer)
#else
#define AE_V011_HAS_ASAN 0
#define AE_V011_HAS_UBSAN 0
#endif

#if !defined(__SANITIZE_ADDRESS__) && !AE_V011_HAS_ASAN
#define AE_V011_TRACK_NEW 1
namespace {
std::atomic<bool>     gCountAllocs{false};
std::atomic<uint64_t> gAllocCalls{0};
std::atomic<uint64_t> gAllocBytes{0};
} // namespace

#if defined(__GNUC__) || defined(__clang__)
#define AE_V011_NOINLINE __attribute__((noinline))
#else
#define AE_V011_NOINLINE
#endif

AE_V011_NOINLINE void* operator new(std::size_t sz) {
    if (gCountAllocs.load(std::memory_order_relaxed)) {
        gAllocCalls.fetch_add(1u, std::memory_order_relaxed);
        gAllocBytes.fetch_add(static_cast<uint64_t>(sz), std::memory_order_relaxed);
    }
    void* p = std::malloc(sz ? sz : 1u);
    if (!p) throw std::bad_alloc();
    return p;
}
AE_V011_NOINLINE void* operator new[](std::size_t sz) { return ::operator new(sz); }
AE_V011_NOINLINE void  operator delete(void* p) noexcept { std::free(p); }
AE_V011_NOINLINE void  operator delete[](void* p) noexcept { std::free(p); }
AE_V011_NOINLINE void  operator delete(void* p, std::size_t) noexcept { std::free(p); }
AE_V011_NOINLINE void  operator delete[](void* p, std::size_t) noexcept { std::free(p); }
#else
#define AE_V011_TRACK_NEW 0
#endif

namespace {

int gFailures = 0;

void check(bool cond, const char* msg) {
    if (!cond) {
        std::fprintf(stderr, "[v011-pa][FAIL] %s\n", msg);
        ++gFailures;
    } else {
        std::printf("[v011-pa][PASS] %s\n", msg);
    }
}

bool nearF(float a, float b, float eps = 1e-4f) {
    return std::abs(a - b) <= eps;
}

void hashBlockLe(Sha256& sha, const float* L, const float* R, int n) {
    uint8_t bytes[kBlockFrames * 8];
    for (int i = 0; i < n; ++i) {
        uint32_t bl = 0u, br = 0u;
        float fl = (L[i] == 0.0f) ? 0.0f : L[i];
        float fr = (R[i] == 0.0f) ? 0.0f : R[i];
        std::memcpy(&bl, &fl, 4u);
        std::memcpy(&br, &fr, 4u);
        bytes[i * 8 + 0] = static_cast<uint8_t>(bl & 0xFFu);
        bytes[i * 8 + 1] = static_cast<uint8_t>((bl >> 8) & 0xFFu);
        bytes[i * 8 + 2] = static_cast<uint8_t>((bl >> 16) & 0xFFu);
        bytes[i * 8 + 3] = static_cast<uint8_t>((bl >> 24) & 0xFFu);
        bytes[i * 8 + 4] = static_cast<uint8_t>(br & 0xFFu);
        bytes[i * 8 + 5] = static_cast<uint8_t>((br >> 8) & 0xFFu);
        bytes[i * 8 + 6] = static_cast<uint8_t>((br >> 16) & 0xFFu);
        bytes[i * 8 + 7] = static_cast<uint8_t>((br >> 24) & 0xFFu);
    }
    sha.update(bytes, static_cast<size_t>(n) * 8u);
}

std::vector<float> makePeriodicSineBuffer(size_t frames, int cycles) {
    std::vector<float> pcm(frames, 0.0f);
    for (size_t i = 0; i < frames; ++i) {
        const float ph = kTwoPiF * static_cast<float>(cycles) *
                         static_cast<float>(i) / static_cast<float>(frames);
        pcm[i] = 0.50f * detSinF(ph);
    }
    return pcm;
}

// =============================================================================
// Gate 1: Platform Mouse Wheel Input (NORMAL + FLIPPED + Fractional + ActionMap)
// =============================================================================
void testPlatformMouseWheel() {
    static_assert(Happen::MouseWheel == Happen::Wheel, "MouseWheel alias must equal Wheel");

    WindowRequest req{};
    req.title    = "v011-wheel-test";
    req.width    = 1000;
    req.height   = 500;
    req.headless = true;
    Window win(req);

    // Drain any initial synthetic SDL window creation events.
    Happen drain{};
    while (win.next(drain)) {}

    // Case 1: NORMAL positive X & Y with cursor at (250, 125)
    check(win.injectMouseWheel(1.5f, 2.0f, 1, 2, 250.0f, 125.0f, /*flipped=*/false),
          "injectMouseWheel normal positive");
    // Case 2: NORMAL negative fractional trackpad deltas at (800, 400)
    check(win.injectMouseWheel(-0.25f, -3.75f, 0, -3, 800.0f, 400.0f, /*flipped=*/false),
          "injectMouseWheel normal negative fractional");
    // Case 3: FLIPPED positive raw -> normalized negative X & Y at (500, 250)
    check(win.injectMouseWheel(0.5f, 1.25f, 0, 1, 500.0f, 250.0f, /*flipped=*/true),
          "injectMouseWheel flipped positive raw");
    // Case 4: FLIPPED negative raw + zero X -> normalized positive Y, +0.0f X at (100, 50)
    check(win.injectMouseWheel(0.0f, -0.375f, 0, -1, 100.0f, 50.0f, /*flipped=*/true),
          "injectMouseWheel flipped negative raw");

    std::vector<Happen> wheels;
    Happen h{};
    while (win.next(h)) {
        if (h.kind == Happen::Wheel) {
            wheels.push_back(h);
        }
    }
    check(wheels.size() == 4u, "Window::next emitted all 4 Wheel events");
    if (wheels.size() != 4u) return;

    // Verify Case 1
    check(nearF(wheels[0].wheelX, 1.5f) && nearF(wheels[0].wheelY, 2.0f) &&
          wheels[0].wheelStepsX == 1 && wheels[0].wheelStepsY == 2 && !wheels[0].wheelFlipped,
          "Wheel case 1 NORMAL positive deltas & steps exact");
    check(nearF(wheels[0].mouseX, 250.0f) && nearF(wheels[0].mouseY, 125.0f) &&
          nearF(wheels[0].x, 0.25f) && nearF(wheels[0].y, 0.25f),
          "Wheel case 1 cursor point and normalized coordinates exact");

    // Verify Case 2
    check(nearF(wheels[1].wheelX, -0.25f) && nearF(wheels[1].wheelY, -3.75f) &&
          wheels[1].wheelStepsX == 0 && wheels[1].wheelStepsY == -3 && !wheels[1].wheelFlipped,
          "Wheel case 2 NORMAL negative fractional trackpad deltas exact");
    check(nearF(wheels[1].mouseX, 800.0f) && nearF(wheels[1].mouseY, 400.0f) &&
          nearF(wheels[1].x, 0.80f) && nearF(wheels[1].y, 0.80f),
          "Wheel case 2 cursor coordinates exact");

    // Verify Case 3 (FLIPPED negates x, y, integer_x, integer_y)
    check(nearF(wheels[2].wheelX, -0.5f) && nearF(wheels[2].wheelY, -1.25f) &&
          wheels[2].wheelStepsX == 0 && wheels[2].wheelStepsY == -1 && wheels[2].wheelFlipped,
          "Wheel case 3 FLIPPED positive raw negated cleanly");
    check(nearF(wheels[2].x, 0.50f) && nearF(wheels[2].y, 0.50f),
          "Wheel case 3 cursor coordinates exact");

    // Verify Case 4 (FLIPPED negative raw -> positive, zero X has no negative zero sign bit)
    uint32_t zeroBits = 0u;
    std::memcpy(&zeroBits, &wheels[3].wheelX, sizeof(zeroBits));
    check(zeroBits == 0u && nearF(wheels[3].wheelY, 0.375f) &&
          wheels[3].wheelStepsX == 0 && wheels[3].wheelStepsY == 1 && wheels[3].wheelFlipped,
          "Wheel case 4 FLIPPED negative raw negated cleanly with +0.0f zero");

    // Verify AeActionMap optional wheel translation & unfocused guard
    AeActionMap amap;
    amap.bindWheel(/*actionId=*/42u, /*sourceId=*/1u, /*scale=*/1000);
    uint32_t cmdId = 1u;
    std::vector<AeInputEventV3> evs;
    std::vector<uint8_t> payload;
    ActionTranslateReport rep{};
    const uint32_t emitted = amap.translate(wheels[0], 10u, cmdId, evs, payload, &rep, true);
    check(emitted == 1u && evs.size() == 1u &&
          evs[0].action == 42u && evs[0].flags == 16u &&
          evs[0].v[0] == 1500 && evs[0].v[1] == 2000 &&
          evs[0].v[2] == 250 && evs[0].v[3] == 250 &&
          rep.disposition == ActionTranslateDisposition::Emitted,
          "AeActionMap translates Wheel to deterministic AeInputEventV3");

    const uint32_t blocked = amap.translate(wheels[0], 11u, cmdId, evs, payload, &rep, false);
    check(blocked == 0u && rep.disposition == ActionTranslateDisposition::WindowUnfocused,
          "AeActionMap blocks Wheel when window is unfocused");
}

// =============================================================================
// Gate 2: RealtimeMixer Live Control, Click-Free, Stale-Handle & 64-Block Hash
// =============================================================================
std::string testRealtimeMixerLiveControl() {
    RealtimeMixer mixer(20261229ULL, 0ULL);
    mixer.setMusicEnabled(false);
    mixer.setMasterGainLinear(1.0f);
    mixer.setSfxBusGainLinear(1.0f);
    mixer.setListener({{0.0f, 0.0f, 0.0f}, {0.0f, 0.0f, -1.0f}, {1.0f, 0.0f, 0.0f}});

    // Exact 440 Hz periodic buffer (4800 samples = 100 ms = 44 exact cycles) for seamless looping
    const std::vector<float> loopTone = makePeriodicSineBuffer(4800u, 44);

    VoiceStartParams vp{};
    vp.worldPos     = {-8.0f, 0.0f, -2.0f};
    vp.gain         = 1.0f;
    vp.pitch        = 1.0f;
    vp.reverbSend   = 0.25f;
    vp.loop         = true;
    vp.causeEventId = 1001u;
    vp.cueId        = 7u;

    ScheduleStatus st = ScheduleStatus::RejectedEmpty;
    const VoiceHandle h1 = mixer.start_buffer_voice(loopTone, vp, &st);
    check(st == ScheduleStatus::Ok && h1.valid() && mixer.is_voice_active(h1),
          "start_buffer_voice returns valid active VoiceHandle");

    // Note: RealtimeMixer has a 144-sample lookahead limiter (1.125 blocks latency).
    // Measure steady-state windows after the 2-block settling margin.
    double sumSqLeftFarL = 0.0, sumSqLeftFarR = 0.0;
    double sumSqNear = 0.0;
    double sumSqLowGain = 0.0;
    double sumSqHighGain = 0.0;
    double sumSqRightFarL = 0.0, sumSqRightFarR = 0.0;
    int cntLeftFar = 0, cntNear = 0, cntLowGain = 0, cntHighGain = 0, cntRightFar = 0;

    float prevL = 0.0f, prevR = 0.0f;
    bool havePrev = false;
    float maxStepDeltaGainChange = 0.0f;
    int nonFiniteCount = 0;

    Sha256 sha64;
    float outL[kBlockFrames]{}, outR[kBlockFrames]{};

    for (int blk = 0; blk < 64; ++blk) {
        if (blk == 16) {
            check(mixer.set_voice_position(h1, {0.0f, 0.0f, -1.0f}),
                  "set_voice_position to center near (0, 0, -1)");
        } else if (blk == 32) {
            check(mixer.set_voice_gain(h1, 0.15f),
                  "set_voice_gain step down 1.0 -> 0.15");
        } else if (blk == 40) {
            check(mixer.set_voice_gain(h1, 0.85f),
                  "set_voice_gain step up 0.15 -> 0.85");
            check(mixer.set_voice_position(h1, {8.0f, 0.0f, -2.0f}),
                  "set_voice_position to right far (+8, 0, -2)");
        } else if (blk == 56) {
            check(mixer.stop_voice(h1, 0.010f),
                  "stop_voice with 10 ms fade-out");
        }

        mixer.renderBlock(outL, outR);
        hashBlockLe(sha64, outL, outR, kBlockFrames);

        for (int i = 0; i < kBlockFrames; ++i) {
            if (!std::isfinite(outL[i]) || !std::isfinite(outR[i])) {
                ++nonFiniteCount;
            }
            if (havePrev && ((blk >= 32 && blk <= 34) || (blk >= 40 && blk <= 42))) {
                const float dl = std::abs(outL[i] - prevL);
                const float dr = std::abs(outR[i] - prevR);
                maxStepDeltaGainChange = std::max(maxStepDeltaGainChange, std::max(dl, dr));
            }
            prevL = outL[i];
            prevR = outR[i];
            havePrev = true;

            const double eL = static_cast<double>(outL[i]) * outL[i];
            const double eR = static_cast<double>(outR[i]) * outR[i];

            if (blk >= 4 && blk < 16) {
                sumSqLeftFarL += eL;
                sumSqLeftFarR += eR;
                ++cntLeftFar;
            } else if (blk >= 20 && blk < 32) {
                sumSqNear += 0.5 * (eL + eR);
                ++cntNear;
            } else if (blk >= 37 && blk < 40) {
                // Sample low-gain steady state after 12 ms continuous smoother + 3 ms limiter lookahead.
                sumSqLowGain += 0.5 * (eL + eR);
                ++cntLowGain;
            } else if (blk >= 44 && blk < 56) {
                sumSqHighGain += 0.5 * (eL + eR);
                sumSqRightFarL += eL;
                sumSqRightFarR += eR;
                ++cntHighGain;
                ++cntRightFar;
            }
        }
    }

    const double rmsLeftFarL  = std::sqrt(sumSqLeftFarL / static_cast<double>(cntLeftFar));
    const double rmsLeftFarR  = std::sqrt(sumSqLeftFarR / static_cast<double>(cntLeftFar));
    const double rmsLeftFar   = std::sqrt(0.5 * (sumSqLeftFarL + sumSqLeftFarR) / static_cast<double>(cntLeftFar));
    const double rmsNear      = std::sqrt(sumSqNear / static_cast<double>(cntNear));
    const double rmsLowGain   = std::sqrt(sumSqLowGain / static_cast<double>(cntLowGain));
    const double rmsHighGain  = std::sqrt(sumSqHighGain / static_cast<double>(cntHighGain));
    const double rmsRightFarL = std::sqrt(sumSqRightFarL / static_cast<double>(cntRightFar));
    const double rmsRightFarR = std::sqrt(sumSqRightFarR / static_cast<double>(cntRightFar));
    const std::string sha64Hex = sha64.hexDigest();

    std::printf("[v011-pa][METRIC] 64-block pan_left=(L=%.5f R=%.5f) near_rms=%.5f low_gain_rms=%.5f "
                "high_gain_rms=%.5f pan_right=(L=%.5f R=%.5f) max_gain_step_delta=%.5f sha256_64=%s\n",
                rmsLeftFarL, rmsLeftFarR, rmsNear, rmsLowGain, rmsHighGain,
                rmsRightFarL, rmsRightFarR, maxStepDeltaGainChange, sha64Hex.c_str());

    check(nonFiniteCount == 0, "64-block live sweep produced 0 NaN/Inf samples");
    check(rmsLeftFarL > rmsLeftFarR * 1.4, "3D pan left at (-8, 0, -2): L > 1.4 * R");
    check(rmsRightFarR > rmsRightFarL * 1.4, "3D pan right at (+8, 0, -2): R > 1.4 * L");
    check(rmsNear > rmsLeftFar * 1.8, "3D distance attenuation: near (0,0,-1) RMS > 1.8 * far (-8,0,-2) RMS");
    check(rmsLowGain < rmsNear * 0.35, "set_voice_gain(0.15) measurably attenuated voice");
    check(rmsHighGain > rmsLowGain * 1.2, "set_voice_gain(0.85) restored audible level even at far distance");
    // For a 440 Hz sine at 48 kHz, max natural sample-to-sample derivative is 2*pi*440/48000 ~= 0.0576 * peak.
    // Click-free smoothing keeps max sample delta well below 0.05 (no step discontinuity spike!).
    check(maxStepDeltaGainChange < 0.05f, "Gain transitions (1.0->0.15->0.85) are click-free (max delta < 0.05)");
    check(!mixer.is_voice_active(h1), "stop_voice(10 ms) cleanly released voice within 8 blocks");

    // Stale-Handle & Slot-Reuse Safety Check
    VoiceStartParams vp2{};
    vp2.worldPos   = {0.0f, 0.0f, -1.0f};
    vp2.gain       = 0.80f;
    vp2.reverbSend = 0.15f;
    vp2.loop       = true;
    const VoiceHandle h2 = mixer.start_buffer_voice(loopTone, vp2, &st);
    check(st == ScheduleStatus::Ok && h2.valid(), "Second voice started cleanly after first released");
    check(h2.slot == h1.slot && h2.generation != h1.generation,
          "Second voice deterministically reused slot with bumped generation");

    // Every stale-handle control call MUST return false and NOT affect h2!
    check(!mixer.set_voice_gain(h1, 0.0f), "Stale handle set_voice_gain returns false");
    check(!mixer.set_voice_position(h1, {99.0f, 0.0f, 0.0f}), "Stale handle set_voice_position returns false");
    check(!mixer.set_voice_pitch(h1, 2.0f), "Stale handle set_voice_pitch returns false");
    check(!mixer.stop_voice(h1, 0.0f), "Stale handle stop_voice returns false");
    check(!mixer.is_voice_active(h1) && mixer.is_voice_active(h2),
          "Stale handle inactive while reused slot handle remains active");

    double sumSqH2 = 0.0;
    for (int b = 0; b < 8; ++b) {
        mixer.renderBlock(outL, outR);
        if (b >= 2) {
            for (int i = 0; i < kBlockFrames; ++i) {
                sumSqH2 += 0.5 * (static_cast<double>(outL[i]) * outL[i] +
                                  static_cast<double>(outR[i]) * outR[i]);
            }
        }
    }
    const double rmsH2 = std::sqrt(sumSqH2 / static_cast<double>(6 * kBlockFrames));
    check(rmsH2 > 0.10, "Second voice remained completely audible and untouched after stale handle calls");
    check(mixer.stop_voice(h2, 0.0f), "Immediate stop_voice(0.0f) accepted");
    mixer.renderBlock(outL, outR);
    check(!mixer.is_voice_active(h2), "Immediate stop_voice(0.0f) released voice on next block");

    // Live Modal Voice Control + Stale-Handle Check
    SfxParams mp{};
    mp.kind        = SfxKind::SwordClash;
    mp.velocity    = 0.9f;
    mp.durationSec = 0.5f;
    mp.eventId     = 555u;
    const VoiceHandle mh = mixer.start_realtime_voice(mp, {-4.0f, 0.0f, -2.0f}, false, 555u, 9u, 1u, 0.9f);
    check(mh.valid() && mixer.is_voice_active(mh), "start_realtime_voice returns valid active handle");
    check(mixer.set_voice_position(mh, {4.0f, 0.0f, -2.0f}) &&
          mixer.set_voice_gain(mh, 0.5f) &&
          mixer.set_voice_pitch(mh, 1.25f),
          "Modal voice accepts live position, gain, and pitch updates");
    mixer.renderBlock(outL, outR);
    check(mixer.stop_voice(mh, 0.005f), "Modal voice accepts smooth stop_voice");
    for (int b = 0; b < 5; ++b) mixer.renderBlock(outL, outR);
    check(!mixer.is_voice_active(mh) && !mixer.set_voice_gain(mh, 1.0f),
          "Modal voice released cleanly and rejects stale handle");

    // Why-Silent Observability Check with start_buffer_voice
    mixer.setTraceEnabled(true);
    VoiceStartParams mutedVp{};
    mutedVp.worldPos     = {0.0f, 0.0f, -1.0f};
    mutedVp.gain         = 0.0f;
    mutedVp.loop         = false;
    mutedVp.causeEventId = 8001u;
    mutedVp.cueId        = 81u;
    mutedVp.sourceTick   = 10u;
    (void)mixer.start_buffer_voice(loopTone, mutedVp);
    VoiceStartParams audibleVp = mutedVp;
    audibleVp.gain         = 0.8f;
    audibleVp.causeEventId = 8002u;
    audibleVp.cueId        = 82u;
    (void)mixer.start_buffer_voice(loopTone, audibleVp);
    mixer.renderBlock(outL, outR);

    WhySilentQuery qMuted{};
    qMuted.has_cause_event_id = true;
    qMuted.cause_event_id     = 8001u;
    const WhySilentReport rMuted = mixer.queryWhySilent(qMuted);
    check(rMuted.matched && rMuted.reason == AudioSilenceReason::ZERO_GAIN_OR_MUTED,
          "Why-Silent tracer identifies zero-gain live voice as ZERO_GAIN_OR_MUTED");

    WhySilentQuery qAudible{};
    qAudible.has_cause_event_id = true;
    qAudible.cause_event_id     = 8002u;
    const WhySilentReport rAudible = mixer.queryWhySilent(qAudible);
    check(rAudible.matched && rAudible.audible && rAudible.reason == AudioSilenceReason::AUDIBLE,
          "Why-Silent tracer identifies active live voice as AUDIBLE");

    return sha64Hex;
}

// =============================================================================
// Gate 3: 100,000-Block Zero-Heap-Allocation Stress & Deterministic PCM SHA-256
// =============================================================================
std::string testZeroAlloc100kBlocks() {
    RealtimeMixer mixer(20261229ULL, 0ULL);
    mixer.setMusicEnabled(false);
    mixer.setMasterGainLinear(1.0f);
    mixer.setSfxBusGainLinear(1.0f);
    mixer.setListener({{0.0f, 1.5f, 0.0f}, {0.0f, 0.0f, -1.0f}, {1.0f, 0.0f, 0.0f}});

    const std::vector<float> loopTone = makePeriodicSineBuffer(4800u, 33); // 330 Hz seamless loop
    VoiceStartParams vp{};
    vp.worldPos   = {-6.0f, 1.5f, -2.0f};
    vp.gain       = 0.75f;
    vp.pitch      = 1.0f;
    vp.reverbSend = 0.25f;
    vp.loop       = true;

    const VoiceHandle h = mixer.start_buffer_voice(loopTone, vp);
    check(h.valid() && mixer.is_voice_active(h), "100k stress looping voice started");

    float outL[kBlockFrames]{}, outR[kBlockFrames]{};
    // Warm up 4 blocks before turning on strict allocation counting
    for (int b = 0; b < 4; ++b) {
        mixer.renderBlock(outL, outR);
    }

    const size_t poolBytesBefore = mixer.bufferPoolAllocatedBytes();
    constexpr int kTotalBlocks = 100000;
    Sha256 sha100k;
    int nonFinite = 0;
    float maxAbs = 0.0f;

#if AE_V011_TRACK_NEW
    gAllocCalls.store(0u, std::memory_order_relaxed);
    gAllocBytes.store(0u, std::memory_order_relaxed);
    gCountAllocs.store(true, std::memory_order_release);
#endif

    const auto t0 = std::chrono::steady_clock::now();
    for (int blk = 0; blk < kTotalBlocks; ++blk) {
        const float phase = static_cast<float>(blk) * 0.0025f;
        const float sx = 7.0f * detCosF(phase);
        const float sz = -3.0f - 2.5f * detSinF(phase * 0.5f);
        const float sg = 0.45f + 0.35f * detSinF(phase * 1.3f);
        (void)mixer.set_voice_position(h, {sx, 1.5f, sz});
        (void)mixer.set_voice_gain(h, sg);
        if ((blk & 255) == 0) {
            const float sp = 0.85f + 0.30f * detCosF(phase * 0.7f);
            (void)mixer.set_voice_pitch(h, sp);
        }

        mixer.renderBlock(outL, outR);
        hashBlockLe(sha100k, outL, outR, kBlockFrames);

        for (int i = 0; i < kBlockFrames; ++i) {
            const float al = std::abs(outL[i]);
            const float ar = std::abs(outR[i]);
            if (!std::isfinite(outL[i]) || !std::isfinite(outR[i])) ++nonFinite;
            if (al > maxAbs) maxAbs = al;
            if (ar > maxAbs) maxAbs = ar;
        }
    }
    const auto t1 = std::chrono::steady_clock::now();

#if AE_V011_TRACK_NEW
    gCountAllocs.store(false, std::memory_order_release);
    const uint64_t allocCalls = gAllocCalls.load(std::memory_order_acquire);
    const uint64_t allocBytes = gAllocBytes.load(std::memory_order_acquire);
#else
    const uint64_t allocCalls = 0u;
    const uint64_t allocBytes = 0u;
#endif

    const size_t poolBytesAfter = mixer.bufferPoolAllocatedBytes();
    const double totalMs = std::chrono::duration<double, std::milli>(t1 - t0).count();
    const double avgUs = (totalMs * 1000.0) / static_cast<double>(kTotalBlocks);
    const std::string sha100kHex = sha100k.hexDigest();

    std::printf("[v011-pa][METRIC] 100k_blocks=%d alloc_calls=%llu alloc_bytes=%llu pool_growth=%zu "
                "avg_block_us=%.2f max_abs=%.5f non_finite=%d sha256_100k=%s\n",
                kTotalBlocks,
                static_cast<unsigned long long>(allocCalls),
                static_cast<unsigned long long>(allocBytes),
                (poolBytesAfter >= poolBytesBefore) ? (poolBytesAfter - poolBytesBefore) : 0u,
                avgUs, maxAbs, nonFinite, sha100kHex.c_str());

    check(allocCalls == 0u && allocBytes == 0u,
          "100,000 blocks with per-block live position/gain updates performed 0 heap allocations");
    check(poolBytesAfter == poolBytesBefore,
          "100,000 blocks had 0 B buffer pool memory growth");
    check(nonFinite == 0, "100,000 blocks had 0 NaN/Inf samples");
    check(maxAbs <= 1.0f && maxAbs > 0.05f, "100,000 blocks output bounded (<= 1.0) and continuously audible");
    check(mixer.is_voice_active(h), "Looping voice stayed continuously active across all 100,000 blocks");

    return sha100kHex;
}

} // namespace

int main() {
    testPlatformMouseWheel();
    const std::string sha64   = testRealtimeMixerLiveControl();
    const std::string sha100k = testZeroAlloc100kBlocks();

    // Cross-ISA 0-bit parity lock (x86_64 Clang 18 == x86_64 GCC 13 == ARM64 AppleClang, A051 DistanceLaw fix).
    constexpr const char* kExpectedSha64 =
        "4ba7c78b9c3a490a42e6e221d7cdbf1f6474885ca8d99775b05517e98b021b41";
    constexpr const char* kExpectedSha100k =
        "c98b943bdcf475b3afdf99c18e23a7b8f8e29b406cd6f0c6cafac2ea8a0b7b1e";
    check(sha64 == kExpectedSha64,
          "64-block PCM SHA-256 matches locked cross-ISA golden hash");
    check(sha100k == kExpectedSha100k,
          "100,000-block PCM SHA-256 matches locked cross-ISA golden hash");

    std::printf("[v011-pa][SUMMARY] failures=%d sha256_64=%s sha256_100k=%s\n",
                gFailures, sha64.c_str(), sha100k.c_str());
    return (gFailures == 0) ? 0 : 1;
}
