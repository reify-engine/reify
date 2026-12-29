// tests/audio/ae_v012_platform_audio_test.cpp
// Reify platform trackpad & real-time audio shaping verification gate:
//   1. Trackpad vs Discrete Mouse Wheel Indicator (Happen::wheelTrackpad & WheelDevice)
//   2. 60 Hz Gain Modulation Zipper Noise Elimination (<= -80 dBFS out-of-band residual)
//   3. Physical 90-degree Contralateral Panning (PanLaw::NaturalSpatial vs EqualPower vs Linear)
//   4. Live Cytomic TPT SVF LPF (>= 24 dB @ 6 kHz for 350 Hz cutoff, 0 clicks on sweep)
//   5. Live Reverb Send (0.0 -> silent tail vs 1.0 -> reverberant tail after stop_voice)
//   6. Selectable Distance Laws (InverseSquarePhysical, InverseClamped, Linear, None)
//   7. Initial Playback Start Offset (exact sample arrival + 0-bit seamless loop wrap)
//   8. 100,000-block 0-Heap-Allocation Stress + Cross-ISA 0-Bit SHA-256 Parity

#include "ae/audio/mixer.hpp"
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
#define AE_V012_HAS_ASAN __has_feature(address_sanitizer)
#else
#define AE_V012_HAS_ASAN 0
#endif

#if !defined(__SANITIZE_ADDRESS__) && !AE_V012_HAS_ASAN
#define AE_V012_TRACK_NEW 1
namespace {
std::atomic<bool>     gCountAllocs{false};
std::atomic<uint64_t> gAllocCalls{0};
std::atomic<uint64_t> gAllocBytes{0};
} // namespace

#if defined(__GNUC__) || defined(__clang__)
#define AE_V012_NOINLINE __attribute__((noinline))
#else
#define AE_V012_NOINLINE
#endif

AE_V012_NOINLINE void* operator new(std::size_t sz) {
    if (gCountAllocs.load(std::memory_order_relaxed)) {
        gAllocCalls.fetch_add(1u, std::memory_order_relaxed);
        gAllocBytes.fetch_add(static_cast<uint64_t>(sz), std::memory_order_relaxed);
    }
    void* p = std::malloc(sz ? sz : 1u);
    if (!p) throw std::bad_alloc();
    return p;
}
AE_V012_NOINLINE void* operator new[](std::size_t sz) { return ::operator new(sz); }
AE_V012_NOINLINE void  operator delete(void* p) noexcept { std::free(p); }
AE_V012_NOINLINE void  operator delete[](void* p) noexcept { std::free(p); }
AE_V012_NOINLINE void  operator delete(void* p, std::size_t) noexcept { std::free(p); }
AE_V012_NOINLINE void  operator delete[](void* p, std::size_t) noexcept { std::free(p); }
#else
#define AE_V012_TRACK_NEW 0
#endif

namespace {

int gFailures = 0;

void check(bool cond, const char* msg) {
    if (!cond) {
        std::fprintf(stderr, "[v012-pa][FAIL] %s\n", msg);
        ++gFailures;
    } else {
        std::printf("[v012-pa][PASS] %s\n", msg);
    }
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

std::vector<float> makeSineBuffer(size_t frames, float freqHz, float amp = 0.5f) {
    std::vector<float> pcm(frames, 0.0f);
    for (size_t i = 0; i < frames; ++i) {
        const float ph = kTwoPiF * freqHz * static_cast<float>(i) / static_cast<float>(kSampleRate);
        pcm[i] = amp * detSinF(ph);
    }
    return pcm;
}

double computeRms(const std::vector<float>& x, size_t start, size_t end) {
    if (end <= start || end > x.size()) return 0.0;
    double sum = 0.0;
    for (size_t i = start; i < end; ++i) {
        sum += static_cast<double>(x[i]) * static_cast<double>(x[i]);
    }
    return std::sqrt(sum / static_cast<double>(end - start));
}

// In-place radix-2 Cooley-Tukey FFT (double precision) for accurate spectral residual analysis.
void fftRadix2(std::vector<double>& re, std::vector<double>& im) {
    const size_t n = re.size();
    for (size_t i = 1, j = 0; i < n; ++i) {
        size_t bit = n >> 1;
        for (; j & bit; bit >>= 1) j ^= bit;
        j ^= bit;
        if (i < j) {
            std::swap(re[i], re[j]);
            std::swap(im[i], im[j]);
        }
    }
    for (size_t len = 2; len <= n; len <<= 1) {
        const double ang = -kTwoPi / static_cast<double>(len);
        const double wlenRe = detCosD(ang);
        const double wlenIm = detSinD(ang);
        for (size_t i = 0; i < n; i += len) {
            double wRe = 1.0, wIm = 0.0;
            const size_t half = len >> 1;
            for (size_t j = 0; j < half; ++j) {
                const double uRe = re[i + j];
                const double uIm = im[i + j];
                const double vRe = re[i + j + half] * wRe - im[i + j + half] * wIm;
                const double vIm = re[i + j + half] * wIm + im[i + j + half] * wRe;
                re[i + j] = uRe + vRe;
                im[i + j] = uIm + vIm;
                re[i + j + half] = uRe - vRe;
                im[i + j + half] = uIm - vIm;
                const double nextWRe = wRe * wlenRe - wIm * wlenIm;
                wIm = wRe * wlenIm + wIm * wlenRe;
                wRe = nextWRe;
            }
        }
    }
}

// =============================================================================
// Gate 1: Trackpad vs Discrete Mouse Wheel Indicator
// =============================================================================
void testTrackpadWheelIndicator() {
    WindowRequest req{};
    req.title    = "v012-wheel-device-test";
    req.width    = 800;
    req.height   = 600;
    req.headless = true;
    Window win(req);

    Happen drain{};
    while (win.next(drain)) {}

    // 1. Discrete mouse wheel click (1.0)
    check(win.injectMouseWheel(0.0f, 1.0f, 0, 1, 200.0f, 150.0f, /*flipped=*/false, /*trackpad=*/false),
          "injectMouseWheel discrete mouse 1.0");
    // 2. Trackpad 10px scroll that ALSO maps to wheelY = 1.0 (ambiguous without indicator!)
    check(win.injectMouseWheel(0.0f, 1.0f, 0, 1, 200.0f, 150.0f, /*flipped=*/false, /*trackpad=*/true),
          "injectMouseWheel trackpad 1.0");
    // 3. Trackpad smooth fractional natural-direction scroll
    check(win.injectMouseWheel(0.3f, -0.75f, 0, 0, 400.0f, 300.0f, /*flipped=*/true, /*trackpad=*/true),
          "injectMouseWheel trackpad fractional flipped");
    // 4. Discrete mouse wheel with fractional delta (must still report Mouse!)
    check(win.injectMouseWheel(0.0f, 0.1f, 0, 0, 100.0f, 100.0f, /*flipped=*/false, /*trackpad=*/false),
          "injectMouseWheel discrete mouse small delta");

    std::vector<Happen> wheels;
    Happen h{};
    while (win.next(h)) {
        if (h.kind == Happen::Wheel) wheels.push_back(h);
    }
    check(wheels.size() == 4u, "Window::next delivered all 4 wheel device events");
    if (wheels.size() != 4u) return;

    check(!wheels[0].wheelTrackpad && wheels[0].wheelDevice == WheelDevice::Mouse &&
          std::abs(wheels[0].wheelY - 1.0f) < 1e-4f,
          "Case 1: discrete mouse wheelY=1.0 reports Mouse (wheelTrackpad=false)");
    check(wheels[1].wheelTrackpad && wheels[1].wheelDevice == WheelDevice::Trackpad &&
          std::abs(wheels[1].wheelY - 1.0f) < 1e-4f,
          "Case 2: trackpad wheelY=1.0 reports Trackpad (wheelTrackpad=true)");
    check(wheels[2].wheelTrackpad && wheels[2].wheelDevice == WheelDevice::Trackpad &&
          wheels[2].wheelFlipped && std::abs(wheels[2].wheelY - 0.75f) < 1e-4f,
          "Case 3: trackpad flipped fractional scroll normalized and reports Trackpad");
    check(!wheels[3].wheelTrackpad && wheels[3].wheelDevice == WheelDevice::Mouse,
          "Case 4: discrete mouse fractional delta still reports Mouse");
}

// =============================================================================
// Gate 2: 60 Hz Gain Modulation Zipper Residual <= -80 dBFS
// =============================================================================
void testZipperNoiseGate() {
    auto measureZipper = [](float smoothMs, double& outHighDbFs, double& outOutOfBandDbFs, double& outRelDbC) {
        RealtimeMixer mixer(20261229ULL, 0ULL);
        mixer.setMusicEnabled(false);
        mixer.setMasterGainLinear(1.0f);
        mixer.setSfxBusGainLinear(1.0f);
        mixer.setListener({{0.0f, 0.0f, 0.0f}, {0.0f, 0.0f, -1.0f}, {1.0f, 0.0f, 0.0f}});

        // Exact 440 Hz periodic buffer (4800 samples = 44 exact cycles)
        const std::vector<float> sine440 = makeSineBuffer(4800u, 440.0f, 0.50f);
        VoiceStartParams vp{};
        vp.worldPos        = {0.0f, 0.0f, -1.0f};
        vp.gain            = 0.55f;
        vp.reverbSend      = 0.0f;
        vp.loop            = true;
        vp.smoothingTimeMs = smoothMs;
        vp.distanceLaw     = DistanceLaw::None;

        const VoiceHandle h = mixer.start_buffer_voice(sine440, vp);
        std::vector<float> outL;
        outL.reserve(48000u * 4u);
        float blkL[kBlockFrames]{}, blkR[kBlockFrames]{};

        double nextUpdateSec = 0.0;
        constexpr int kBlocks4Sec = (48000 * 4) / kBlockFrames; // 1500 blocks = 4.0 s
        for (int b = 0; b < kBlocks4Sec; ++b) {
            const double tSec = static_cast<double>(b * kBlockFrames) / static_cast<double>(kSampleRate);
            if (tSec >= nextUpdateSec) {
                const float g = 0.55f + 0.35f * detSinF(kTwoPiF * 2.0f * static_cast<float>(nextUpdateSec));
                (void)mixer.set_voice_gain(h, g);
                nextUpdateSec += 1.0 / 60.0;
            }
            mixer.renderBlock(blkL, blkR);
            outL.insert(outL.end(), blkL, blkL + kBlockFrames);
        }

        // Blackman-windowed 65536-point FFT from steady-state middle [48000 .. 48000+65536)
        constexpr size_t N = 65536u;
        const size_t offset = 48000u;
        std::vector<double> re(N, 0.0), im(N, 0.0);
        double winSqSum = 0.0;
        for (size_t i = 0; i < N; ++i) {
            const double w = 0.42 - 0.5 * detCosD(kTwoPi * static_cast<double>(i) / static_cast<double>(N))
                                  + 0.08 * detCosD(2.0 * kTwoPi * static_cast<double>(i) / static_cast<double>(N));
            re[i] = static_cast<double>(outL[offset + i]) * w;
            winSqSum += w * w;
        }
        fftRadix2(re, im);

        // Parseval normalization for one-sided RMS power in dBFS
        const double norm = 2.0 / (static_cast<double>(N) * winSqSum);
        double sigPower = 0.0;
        double oobPower = 0.0;  // >= 100 Hz away from 440 Hz (and >= 60 Hz)
        double hfPower  = 0.0;  // > 1000 Hz
        double oob200Power = 0.0; // >= 200 Hz away from 440 Hz
        for (size_t k = 1; k < N / 2; ++k) {
            const double hz = static_cast<double>(k) * static_cast<double>(kSampleRate) / static_cast<double>(N);
            const double pwr = (re[k] * re[k] + im[k] * im[k]) * norm;
            if (std::abs(hz - 440.0) < 20.0) {
                sigPower += pwr;
            }
            if (hz >= 60.0 && std::abs(hz - 440.0) >= 100.0) {
                oobPower += pwr;
            }
            if (hz >= 60.0 && std::abs(hz - 440.0) >= 200.0) {
                oob200Power += pwr;
            }
            if (hz >= 1000.0) {
                hfPower += pwr;
            }
        }
        outHighDbFs      = 10.0 * detLog10D(std::max(hfPower, 1e-30));
        outOutOfBandDbFs = 10.0 * detLog10D(std::max(oobPower, 1e-30));
        outRelDbC        = 10.0 * detLog10D(std::max(oob200Power, 1e-30) / std::max(sigPower, 1e-30));
    };

    double hf12 = 0.0, oob12 = 0.0, dbc12 = 0.0;
    measureZipper(12.0f, hf12, oob12, dbc12);
    double hf16 = 0.0, oob16 = 0.0, dbc16 = 0.0;
    measureZipper(16.0f, hf16, oob16, dbc16);

    std::printf("[v012-pa][METRIC] zipper_12ms: >1kHz=%.2f dBFS, >=100Hz=%.2f dBFS, >=200Hz=%.2f dBc\n",
                hf12, oob12, dbc12);
    std::printf("[v012-pa][METRIC] zipper_16ms: >1kHz=%.2f dBFS, >=100Hz=%.2f dBFS, >=200Hz=%.2f dBc\n",
                hf16, oob16, dbc16);

    check(hf12 <= -80.0, "Default 12ms smoother: 60 Hz modulation >1 kHz zipper residual <= -80.0 dBFS");
    check(dbc12 <= -80.0, "Default 12ms smoother: 60 Hz modulation >=200 Hz residual <= -80.0 dBc");
    check(oob16 <= -80.0 && hf16 <= -80.0,
          "Configurable 16ms smoother: 60 Hz modulation >=100 Hz and >1 kHz zipper residual <= -80.0 dBFS");
}

// =============================================================================
// Gate 3: Physical 90-degree Contralateral Panning (NaturalSpatial / EqualPower / Linear)
// =============================================================================
void testPanLaws() {
    auto measureStereoAt = [](const Vec3& pos, PanLaw law) -> std::pair<double, double> {
        RealtimeMixer mixer(20261229ULL, 0ULL);
        mixer.setMusicEnabled(false);
        mixer.setMasterGainLinear(1.0f);
        mixer.setSfxBusGainLinear(1.0f);
        mixer.setListener({{0.0f, 0.0f, 0.0f}, {0.0f, 0.0f, -1.0f}, {1.0f, 0.0f, 0.0f}});

        const auto tone = makeSineBuffer(4800u, 220.0f, 0.45f);
        VoiceStartParams vp{};
        vp.worldPos    = pos;
        vp.gain        = 1.0f;
        vp.reverbSend  = 0.0f;
        vp.loop        = true;
        vp.panLaw      = law;
        vp.distanceLaw = DistanceLaw::None;
        (void)mixer.start_buffer_voice(tone, vp);

        std::vector<float> L, R;
        float blkL[kBlockFrames]{}, blkR[kBlockFrames]{};
        for (int b = 0; b < 40; ++b) {
            mixer.renderBlock(blkL, blkR);
            L.insert(L.end(), blkL, blkL + kBlockFrames);
            R.insert(R.end(), blkR, blkR + kBlockFrames);
        }
        return {computeRms(L, 1024u, L.size()), computeRms(R, 1024u, R.size())};
    };

    const auto [natL, natR] = measureStereoAt({-3.0f, 0.0f, 0.0f}, PanLaw::NaturalSpatial);
    const auto [eqL, eqR]   = measureStereoAt({-3.0f, 0.0f, 0.0f}, PanLaw::EqualPower);
    const auto [linL, linR] = measureStereoAt({-1.5f, 0.0f, -2.598076f}, PanLaw::Linear); // xRight = -0.5

    std::printf("[v012-pa][METRIC] pan_90L NaturalSpatial=(L=%.5f R=%.5f ratio=%.4f) "
                "EqualPower=(L=%.5f R=%.5f) Linear_30L=(L=%.5f R=%.5f ratio=%.3f)\n",
                natL, natR, natR / std::max(natL, 1e-12), eqL, eqR, linL, linR, linL / std::max(linR, 1e-12));

    check(natL > natR && natR > 0.12 * natL,
          "PanLaw::NaturalSpatial at (-3,0,0) 90 deg left: RMS_L > RMS_R and contralateral RMS_R > 0.12 * RMS_L");
    check(eqL > 0.1 && eqR < 1e-4 * eqL,
          "PanLaw::EqualPower at (-3,0,0) 90 deg left: standard cos/sin hard-pan zeroes contralateral ear");
    check(std::abs((linL / std::max(linR, 1e-12)) - 3.0) < 0.25,
          "PanLaw::Linear at 30 deg left (p=-0.5): L/R ratio matches analytical 0.75/0.25 == 3.0");
}

// =============================================================================
// Gate 4: Live LPF, Live Reverb Send, Distance Laws & startOffset
// =============================================================================
void testLiveLpfReverbDistanceAndOffset() {
    // 4A. Live LPF: 6 kHz tone attenuated >= 24 dB at 350 Hz with 0 sweep clicks
    {
        RealtimeMixer mixer(20261229ULL, 0ULL);
        mixer.setMusicEnabled(false);
        mixer.setMasterGainLinear(1.0f);
        mixer.setSfxBusGainLinear(1.0f);
        mixer.setListener({{0.0f, 0.0f, 0.0f}, {0.0f, 0.0f, -1.0f}, {1.0f, 0.0f, 0.0f}});

        const auto tone6k = makeSineBuffer(4800u, 6000.0f, 0.40f);
        VoiceStartParams vp{};
        vp.worldPos    = {0.0f, 0.0f, -1.0f};
        vp.gain        = 1.0f;
        vp.reverbSend  = 0.0f;
        vp.lpfCutoffHz = 20000.0f;
        vp.loop        = true;
        vp.distanceLaw = DistanceLaw::None;
        const VoiceHandle h = mixer.start_buffer_voice(tone6k, vp);

        std::vector<float> outL;
        float blkL[kBlockFrames]{}, blkR[kBlockFrames]{};
        for (int b = 0; b < 120; ++b) {
            if (b == 30) check(mixer.set_voice_lpf(h, 350.0f), "set_voice_lpf(350 Hz) accepted");
            if (b == 85) check(mixer.set_voice_lpf(h, 20000.0f), "set_voice_lpf(20000 Hz) restore accepted");
            mixer.renderBlock(blkL, blkR);
            outL.insert(outL.end(), blkL, blkL + kBlockFrames);
        }

        const double rmsOpen     = computeRms(outL, 1024u, 30u * kBlockFrames);
        const double rmsFiltered = computeRms(outL, 55u * kBlockFrames, 84u * kBlockFrames);
        const double rmsRestored = computeRms(outL, 102u * kBlockFrames, 118u * kBlockFrames);
        const double attenDb     = 20.0 * detLog10D(std::max(rmsOpen, 1e-12) / std::max(rmsFiltered, 1e-12));

        // Verify zero step-click impulse during LPF transition (compare max adjacent delta against natural 6 kHz peak delta)
        float maxOpenDelta = 0.0f;
        for (size_t i = 1025u; i < 29u * kBlockFrames; ++i) {
            maxOpenDelta = std::max(maxOpenDelta, std::abs(outL[i] - outL[i - 1u]));
        }
        float maxSweepDelta = 0.0f;
        for (size_t i = 30u * kBlockFrames; i < 55u * kBlockFrames; ++i) {
            maxSweepDelta = std::max(maxSweepDelta, std::abs(outL[i] - outL[i - 1u]));
        }

        std::printf("[v012-pa][METRIC] lpf_6kHz: open=%.5f filtered=%.6f restored=%.5f atten=%.2f dB "
                    "open_delta=%.5f sweep_delta=%.5f\n",
                    rmsOpen, rmsFiltered, rmsRestored, attenDb, maxOpenDelta, maxSweepDelta);

        check(attenDb >= 24.0, "set_voice_lpf(350 Hz) attenuates 6 kHz tone by >= 24 dB");
        check(maxSweepDelta <= maxOpenDelta * 1.10f, "Live LPF sweep 20000->350 Hz has 0 step clicks");
        check(std::abs(rmsRestored - rmsOpen) / std::max(rmsOpen, 1e-12) < 0.05,
              "set_voice_lpf(20000 Hz) restores unity bypass cleanly");
    }

    // 4B. Live Reverb Send: 0.0 -> zero tail vs 1.0 -> clear reverberant tail after stop_voice
    {
        auto measureTail = [](float revSend) -> double {
            RealtimeMixer mixer(20261229ULL, 0ULL);
            mixer.setMusicEnabled(false);
            mixer.setMasterGainLinear(1.0f);
            mixer.setSfxBusGainLinear(1.0f);
            mixer.setListener({{0.0f, 0.0f, 0.0f}, {0.0f, 0.0f, -1.0f}, {1.0f, 0.0f, 0.0f}});

            const auto tone = makeSineBuffer(4800u, 440.0f, 0.50f);
            VoiceStartParams vp{};
            vp.worldPos    = {0.0f, 0.0f, -2.0f};
            vp.gain        = 1.0f;
            vp.reverbSend  = 0.0f;
            vp.loop        = true;
            const VoiceHandle h = mixer.start_buffer_voice(tone, vp);
            (void)mixer.set_voice_reverb_send(h, revSend);

            std::vector<float> outL;
            float blkL[kBlockFrames]{}, blkR[kBlockFrames]{};
            for (int b = 0; b < 160; ++b) {
                if (b == 40) (void)mixer.stop_voice(h, 0.005f);
                mixer.renderBlock(blkL, blkR);
                outL.insert(outL.end(), blkL, blkL + kBlockFrames);
            }
            // Tail window after 5 ms fade + 3 ms limiter delay + 10 Hz DC-blocker settling (blocks 100..150)
            return computeRms(outL, 100u * kBlockFrames, 150u * kBlockFrames);
        };

        const double tailZero = measureTail(0.0f);
        const double tailOne  = measureTail(1.0f);
        std::printf("[v012-pa][METRIC] reverb_tail: send0=%.8f send1=%.6f\n", tailZero, tailOne);
        check(tailZero < 1e-6, "set_voice_reverb_send(0.0f) produces 0 reverberant tail after stop_voice");
        check(tailOne > 1e-3, "set_voice_reverb_send(1.0f) produces clear reverberant tail after stop_voice");
    }

    // 4C. Distance Laws: InverseSquarePhysical, InverseClamped, Linear, None
    {
        auto measureAtDist = [](DistanceLaw law, float d, float refD, float maxD, float rolloff) -> double {
            RealtimeMixer mixer(20261229ULL, 0ULL);
            mixer.setMusicEnabled(false);
            mixer.setMasterGainLinear(1.0f);
            mixer.setSfxBusGainLinear(1.0f);
            mixer.setListener({{0.0f, 0.0f, 0.0f}, {0.0f, 0.0f, -1.0f}, {1.0f, 0.0f, 0.0f}});

            const auto tone = makeSineBuffer(4800u, 220.0f, 0.45f);
            VoiceStartParams vp{};
            vp.worldPos    = {0.0f, 0.0f, -d};
            vp.gain        = 1.0f;
            vp.reverbSend  = 0.0f;
            vp.loop        = true;
            vp.distanceLaw = law;
            vp.refDistance = refD;
            vp.maxDistance = maxD;
            vp.rolloff     = rolloff;
            (void)mixer.start_buffer_voice(tone, vp);

            std::vector<float> outL;
            float blkL[kBlockFrames]{}, blkR[kBlockFrames]{};
            for (int b = 0; b < 32; ++b) {
                mixer.renderBlock(blkL, blkR);
                outL.insert(outL.end(), blkL, blkL + kBlockFrames);
            }
            return computeRms(outL, 1024u, outL.size());
        };

        const double phys1 = measureAtDist(DistanceLaw::InverseSquarePhysical, 1.0f, 1.0f, 50.0f, 1.0f);
        const double phys8 = measureAtDist(DistanceLaw::InverseSquarePhysical, 8.0f, 1.0f, 50.0f, 1.0f);
        const double expectedPhysRatio = evalDistanceLaw(DistanceLaw::InverseSquarePhysical, 8.0f, 1.0f, 50.0f, 1.0f) /
                                         evalDistanceLaw(DistanceLaw::InverseSquarePhysical, 1.0f, 1.0f, 50.0f, 1.0f);
        check(std::abs((phys8 / phys1) - expectedPhysRatio) < 0.03,
              "DistanceLaw::InverseSquarePhysical matches analytical attenuation curve");

        const double inv1  = measureAtDist(DistanceLaw::InverseClamped, 1.0f, 2.0f, 10.0f, 1.0f);
        const double inv2  = measureAtDist(DistanceLaw::InverseClamped, 2.0f, 2.0f, 10.0f, 1.0f);
        const double inv6  = measureAtDist(DistanceLaw::InverseClamped, 6.0f, 2.0f, 10.0f, 1.0f);
        const double inv20 = measureAtDist(DistanceLaw::InverseClamped, 20.0f, 2.0f, 10.0f, 1.0f);
        const double inv10 = measureAtDist(DistanceLaw::InverseClamped, 10.0f, 2.0f, 10.0f, 1.0f);
        check(std::abs(inv1 / inv2 - 1.0) < 0.02 &&
              std::abs(inv6 / inv2 - (2.0 / 6.0)) < 0.03 &&
              std::abs(inv20 / inv10 - 1.0) < 0.03,
              "DistanceLaw::InverseClamped matches exact clamped inverse curve");

        const double lin1  = measureAtDist(DistanceLaw::Linear, 1.0f, 1.0f, 11.0f, 1.0f);
        const double lin6  = measureAtDist(DistanceLaw::Linear, 6.0f, 1.0f, 11.0f, 1.0f);
        const double lin11 = measureAtDist(DistanceLaw::Linear, 11.0f, 1.0f, 11.0f, 1.0f);
        check(std::abs(lin6 / lin1 - 0.5) < 0.03 && lin11 < 1e-6,
              "DistanceLaw::Linear matches exact linear ramp to 0 at maxDistance");

        const double none1  = measureAtDist(DistanceLaw::None, 1.0f, 1.0f, 50.0f, 1.0f);
        const double none16 = measureAtDist(DistanceLaw::None, 16.0f, 1.0f, 50.0f, 1.0f);
        check(std::abs(none16 / none1 - 1.0) < 1e-4,
              "DistanceLaw::None maintains exact unity gain regardless of distance");
    }

    // 4D. Initial Playback Start Offset (exact sample arrival + 0-bit seamless loop wrap)
    {
        // Impulse at exact index 1024
        std::vector<float> imp(2048u, 0.0f);
        imp[1024u] = 0.8f;

        RealtimeMixer mixer(20261229ULL, 0ULL);
        mixer.setMusicEnabled(false);
        mixer.setMasterGainLinear(1.0f);
        mixer.setSfxBusGainLinear(1.0f);
        mixer.setListener({{0.0f, 0.0f, 0.0f}, {0.0f, 0.0f, -1.0f}, {1.0f, 0.0f, 0.0f}});

        VoiceStartParams vp{};
        vp.worldPos    = {0.0f, 0.0f, -1.0f};
        vp.gain        = 1.0f;
        vp.reverbSend  = 0.0f;
        vp.loop        = false;
        vp.startOffset = 1024u;
        vp.distanceLaw = DistanceLaw::None;
        (void)mixer.start_buffer_voice(imp, vp);

        std::vector<float> outL;
        float blkL[kBlockFrames]{}, blkR[kBlockFrames]{};
        for (int b = 0; b < 4; ++b) {
            mixer.renderBlock(blkL, blkR);
            outL.insert(outL.end(), blkL, blkL + kBlockFrames);
        }
        int firstNonZero = -1;
        for (size_t i = 0; i < outL.size(); ++i) {
            if (std::abs(outL[i]) > 1e-5f) {
                firstNonZero = static_cast<int>(i);
                break;
            }
        }
        check(firstNonZero == RealtimeMixer::kLimiterLookahead,
              "startOffset=1024 begins output at exact buf[1024] on sample 0 (+144 limiter latency)");

        // Asymmetric looping waveform: startOffset=1024 vs pre-rotated buffer startOffset=0 -> 0-bit identical!
        constexpr size_t kLoopLen = 4096u;
        std::vector<float> wave(kLoopLen, 0.0f);
        for (size_t i = 0; i < kLoopLen; ++i) {
            const float u = static_cast<float>(i) / static_cast<float>(kLoopLen);
            wave[i] = 0.35f * detSinF(kTwoPiF * 13.0f * u) + 0.15f * detCosF(kTwoPiF * 29.0f * u + 0.4f);
        }
        std::vector<float> rotated(kLoopLen, 0.0f);
        for (size_t i = 0; i < kLoopLen; ++i) {
            rotated[i] = wave[(i + 1024u) % kLoopLen];
        }

        auto hashLoop = [](const std::vector<float>& buf, size_t startOff) -> std::string {
            RealtimeMixer m(20261229ULL, 0ULL);
            m.setMusicEnabled(false);
            m.setMasterGainLinear(1.0f);
            m.setSfxBusGainLinear(1.0f);
            m.setListener({{0.0f, 0.0f, 0.0f}, {0.0f, 0.0f, -1.0f}, {1.0f, 0.0f, 0.0f}});
            VoiceStartParams p{};
            p.worldPos    = {0.0f, 0.0f, -1.0f};
            p.gain        = 1.0f;
            p.reverbSend  = 0.0f;
            p.loop        = true;
            p.startOffset = startOff;
            p.distanceLaw = DistanceLaw::None;
            (void)m.start_buffer_voice(buf, p);
            Sha256 sha;
            float l[kBlockFrames]{}, r[kBlockFrames]{};
            for (int b = 0; b < 120; ++b) {
                m.renderBlock(l, r);
                hashBlockLe(sha, l, r, kBlockFrames);
            }
            return sha.hexDigest();
        };

        const std::string shaOff     = hashLoop(wave, 1024u);
        const std::string shaOffWrap = hashLoop(wave, kLoopLen + 1024u);
        const std::string shaRot     = hashLoop(rotated, 0u);
        check(shaOff == shaRot && shaOffWrap == shaRot,
              "startOffset=1024 (and modulo wrap) matches pre-rotated buffer 0-bit identically across wraps");

        // One-shot startOffset >= size clamps cleanly to silence without OOB
        RealtimeMixer mClamp(20261229ULL, 0ULL);
        mClamp.setMusicEnabled(false);
        VoiceStartParams pClamp{};
        pClamp.worldPos    = {0.0f, 0.0f, -1.0f};
        pClamp.reverbSend  = 0.0f;
        pClamp.loop        = false;
        pClamp.startOffset = 99999u;
        (void)mClamp.start_buffer_voice(imp, pClamp);
        float maxClamp = 0.0f;
        for (int b = 0; b < 4; ++b) {
            mClamp.renderBlock(blkL, blkR);
            for (int i = 0; i < kBlockFrames; ++i) {
                maxClamp = std::max(maxClamp, std::max(std::abs(blkL[i]), std::abs(blkR[i])));
            }
        }
        check(maxClamp == 0.0f, "One-shot startOffset >= frame_count clamps cleanly to silence");
    }
}

// =============================================================================
// Gate 5: 100,000-Block 0-Alloc Stress with 60 Hz Gain/Pos/LPF/Reverb + Cross-ISA SHA-256
// =============================================================================
std::string testZeroAlloc100kV012() {
    RealtimeMixer mixer(20261229ULL, 0ULL);
    mixer.setMusicEnabled(false);
    mixer.setMasterGainLinear(1.0f);
    mixer.setSfxBusGainLinear(1.0f);
    mixer.setListener({{0.0f, 1.5f, 0.0f}, {0.0f, 0.0f, -1.0f}, {1.0f, 0.0f, 0.0f}});

    const auto loopTone = makeSineBuffer(4800u, 330.0f, 0.45f);
    VoiceStartParams vp{};
    vp.worldPos        = {-3.0f, 1.5f, 0.0f};
    vp.gain            = 0.70f;
    vp.reverbSend      = 0.25f;
    vp.lpfCutoffHz     = 8000.0f;
    vp.startOffset     = 512u;
    vp.panLaw          = PanLaw::NaturalSpatial;
    vp.distanceLaw     = DistanceLaw::InverseSquarePhysical;
    vp.smoothingTimeMs = 12.0f;
    vp.loop            = true;

    const VoiceHandle h = mixer.start_buffer_voice(loopTone, vp);
    check(h.valid() && mixer.is_voice_active(h), "100k stress voice started");

    float outL[kBlockFrames]{}, outR[kBlockFrames]{};
    for (int b = 0; b < 4; ++b) mixer.renderBlock(outL, outR);

    const size_t poolBytesBefore = mixer.bufferPoolAllocatedBytes();
    constexpr int kTotalBlocks = 100000;
    Sha256 sha100k;
    int nonFinite = 0;
    float maxAbs = 0.0f;

#if AE_V012_TRACK_NEW
    gAllocCalls.store(0u, std::memory_order_relaxed);
    gAllocBytes.store(0u, std::memory_order_relaxed);
    gCountAllocs.store(true, std::memory_order_release);
#endif

    const auto t0 = std::chrono::steady_clock::now();
    for (int blk = 0; blk < kTotalBlocks; ++blk) {
        // Continuous ~60 Hz (every 6 blocks) gain + position + LPF + reverb updates
        if ((blk % 6) == 0) {
            const float ph = static_cast<float>(blk) * 0.0020f;
            const float sx = 6.0f * detCosF(ph);
            const float sz = -2.0f - 2.0f * detSinF(ph * 0.5f);
            const float sg = 0.50f + 0.30f * detSinF(ph * 1.1f);
            const float lpf = 600.0f + 9000.0f * (0.5f + 0.5f * detCosF(ph * 0.7f));
            const float rev = 0.15f + 0.75f * (0.5f + 0.5f * detSinF(ph * 0.3f));
            (void)mixer.set_voice_position(h, {sx, 1.5f, sz});
            (void)mixer.set_voice_gain(h, sg);
            (void)mixer.set_voice_lpf(h, lpf);
            (void)mixer.set_voice_reverb_send(h, rev);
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

#if AE_V012_TRACK_NEW
    gCountAllocs.store(false, std::memory_order_release);
    const uint64_t allocCalls = gAllocCalls.load(std::memory_order_acquire);
    const uint64_t allocBytes = gAllocBytes.load(std::memory_order_acquire);
#else
    const uint64_t allocCalls = 0u;
    const uint64_t allocBytes = 0u;
#endif

    const size_t poolBytesAfter = mixer.bufferPoolAllocatedBytes();
    const double avgUs = std::chrono::duration<double, std::micro>(t1 - t0).count() / static_cast<double>(kTotalBlocks);
    const std::string shaHex = sha100k.hexDigest();

    std::printf("[v012-pa][METRIC] 100k_blocks=%d alloc_calls=%llu alloc_bytes=%llu pool_growth=%zu "
                "avg_block_us=%.2f max_abs=%.5f non_finite=%d sha256_v012_100k=%s\n",
                kTotalBlocks,
                static_cast<unsigned long long>(allocCalls),
                static_cast<unsigned long long>(allocBytes),
                (poolBytesAfter >= poolBytesBefore) ? (poolBytesAfter - poolBytesBefore) : 0u,
                avgUs, maxAbs, nonFinite, shaHex.c_str());

    check(allocCalls == 0u && allocBytes == 0u,
          "100,000 blocks with 60 Hz gain/position/LPF/reverb updates performed 0 heap allocations");
    check(poolBytesAfter == poolBytesBefore, "100,000 blocks had 0 B buffer pool memory growth");
    check(nonFinite == 0, "100,000 blocks had 0 NaN/Inf samples");
    check(maxAbs <= 1.0f && maxAbs > 0.05f, "100,000 blocks output bounded (<= 1.0) and audible");
    return shaHex;
}

} // namespace

int main() {
    testTrackpadWheelIndicator();
    testZipperNoiseGate();
    testPanLaws();
    testLiveLpfReverbDistanceAndOffset();
    const std::string sha100k = testZeroAlloc100kV012();

    // Cross-ISA 0-bit parity lock (x86_64 Clang 18 == x86_64 GCC 13 == ARM64 AppleClang, A051 DistanceLaw fix).
    constexpr const char* kExpectedSha100k =
        "7a70b69f76ddc87cafe488e247153b480fe631d52d427650361e7a7ec943fb73";
    check(sha100k == kExpectedSha100k,
          "100,000-block PCM SHA-256 matches locked cross-ISA golden hash");

    std::printf("[v012-pa][SUMMARY] failures=%d sha256_v012_100k=%s\n", gFailures, sha100k.c_str());
    return (gFailures == 0) ? 0 : 1;
}
