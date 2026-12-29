#pragma once

#include "ae/audio/common.hpp"
#include "ae/audio/dsp_sfx.hpp"

#include <string>
#include <vector>

namespace ae::audio {

struct AudioQaReport {
    std::string label;
    bool passed = false;
    double durationSec = 0.0;
    double samplePeakDb = -120.0;
    double truePeakDb = -120.0;       // ITU-R BS.1770-4 4x oversampled dBTP
    double integratedLufs = -120.0;   // ITU-R BS.1770-4 K-weighted gated LUFS
    double rmsDb = -120.0;
    double dcOffsetL = 0.0;
    double dcOffsetR = 0.0;
    double maxAbsDc = 0.0;
    int clippedSamples = 0;           // |x| >= 1.0 (0 dBFS)
    int overCeilingSamples = 0;       // > -1.5 dBTP
    double maxTransitionClickRatio = 0.0; // max boundary step / typical local step
    bool zeroLoopClicks = true;
    size_t transitionsEvaluated = 0;
    size_t transitionsSkipped = 0;
    bool bufferValid = true;
    std::string pcmSha256;
};

// P1-08 Spectral & Stereo Balance Analysis (1-second Hann window DFT methodology)
struct SpectralWindowMetrics {
    double startSec = 0.0;
    double endSec = 0.0;
    double sub45_75Pct = 0.0;         // 45 <= f < 75 Hz % of 20..20kHz power
    double lowMid150_400Pct = 0.0;    // 150 <= f < 400 Hz % of 20..20kHz power (target < 35%)
    double highAirOver3kPct = 0.0;    // 3000 <= f < 20000 Hz % of 20..20kHz power (target > 3%)
    double lrCorrelation = 0.0;       // Pearson L-R correlation (target < 0.78)
    double sideToMidDb = -120.0;      // 10 * log10(sum((L-R)^2) / sum((L+R)^2)) (target > -9 dB)
};

struct StereoSpectralReport {
    SpectralWindowMetrics full0_15;
    SpectralWindowMetrics win0_5;
    SpectralWindowMetrics win5_10;
    SpectralWindowMetrics win10_15;
    double tail13_2_to_13_7RmsDb = -120.0;
    double tail14_5_to_15_0RmsDb = -120.0;
    double tailNaturalDecayDb = 0.0;  // positive dB drop over final 1.8s natural reverberant decay
    bool passedAllTargets = false;
};

// ITU-R BS.1770-4 Audio QA evaluator
// strictMasterTarget = true enforces: truePeak <= -1.5 dBTP, -15.0 <= LUFS <= -13.0, |DC| <= 0.001, clips == 0
AudioQaReport evaluateAudioQa(const StereoBuffer& buf,
                              const std::string& label,
                              bool strictMasterTarget = true,
                              const std::vector<size_t>& transitionFrames = {});

// Evaluate spectral balance & stereo width on 5s windows (0-5, 5-10, 10-15) & full 0-15s
StereoSpectralReport analyzeSpectralStereo(const StereoBuffer& buf);

// Compute raw PCM SHA-256 (interleaved 24-bit little-endian frames matching WAV payload)
std::string computePcm24Sha256(const StereoBuffer& buf);

// Write 48kHz 24-bit stereo PCM WAV
bool writeWav24Stereo(const std::string& path, const StereoBuffer& buf, std::string& err);

// Measure max pairwise normalized cross-correlation across 16 sequential hits (target < 0.5)
struct CorrelationReport {
    SfxKind kind = SfxKind::SwordClash;
    int numHits = 16;
    double maxPairwiseCorr = 0.0;
    double meanPairwiseCorr = 0.0;
    bool passed = false; // maxPairwiseCorr < 0.5
};

CorrelationReport measure16HitCorrelation(SfxKind kind, SurfaceMaterial mat = SurfaceMaterial::Stone);

// Measure 32 simultaneous voices + Procedural Adaptive Music 128-sample block CPU time
struct RealtimeAudioBenchReport {
    int simultaneousSfxVoices = 32;
    int blocksMeasured = 2000;
    double blockMedianUs = 0.0;
    double blockP95Us = 0.0;
    double blockP99Us = 0.0;
    double blockMaxUs = 0.0;
    double singleCoreBudgetPct = 0.0;
    bool passedUnder200Us = false;
    bool deterministicBitExact = false;
    std::string run1Sha256;
    std::string run2Sha256;
};

RealtimeAudioBenchReport runRealtime32VoiceMusicBenchmark();

} // namespace ae::audio
