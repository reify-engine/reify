#include "ae/audio/audio_qa.hpp"
#include "ae/audio/mixer.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <complex>
#include <fstream>

namespace ae::audio {

namespace {

double computeTruePeak4xChannel(const std::vector<float>& x) {
    if (x.empty()) return 0.0;
    constexpr int kTaps = 12;
    constexpr int half = kTaps / 2;
    double kernels[4][kTaps];
    for (int p = 0; p < 4; ++p) {
        double frac = static_cast<double>(p) * 0.25;
        double sum = 0.0;
        for (int k = 0; k < kTaps; ++k) {
            double u = static_cast<double>(k - half + 1) - frac;
            double sinc = (std::abs(u) < 1e-12) ? 1.0 : detSinD(kPi * u) / (kPi * u);
            double w = 0.54 - 0.46 * detCosD(kTwoPi * (static_cast<double>(k) + 0.5) / static_cast<double>(kTaps));
            kernels[p][k] = sinc * w;
            sum += kernels[p][k];
        }
        for (int k = 0; k < kTaps; ++k) kernels[p][k] /= sum;
    }

    const int n = static_cast<int>(x.size());
    double peak = 0.0;
    for (int i = 0; i < n; ++i) {
        peak = std::max(peak, std::abs(static_cast<double>(x[i])));
        for (int p = 1; p < 4; ++p) {
            double acc = 0.0;
            for (int k = 0; k < kTaps; ++k) {
                int idx = i - k + half - 1;
                if (idx >= 0 && idx < n) {
                    acc += static_cast<double>(x[static_cast<size_t>(idx)]) * kernels[p][k];
                }
            }
            peak = std::max(peak, std::abs(acc));
        }
    }
    return peak;
}

double computeIntegratedLufs(const StereoBuffer& buf) {
    if (!buf.isValid()) return -120.0;
    const size_t n = buf.frames();
    if (n < 100) return -120.0;

    Biquad k1L = Biquad::kWeightStage1_48k(), k2L = Biquad::kWeightStage2_48k();
    Biquad k1R = Biquad::kWeightStage1_48k(), k2R = Biquad::kWeightStage2_48k();

    std::vector<double> eL(n), eR(n);
    for (size_t i = 0; i < n; ++i) {
        double yL = k2L.process(k1L.process(static_cast<double>(buf.left[i])));
        double yR = k2R.process(k1R.process(static_cast<double>(buf.right[i])));
        eL[i] = yL * yL;
        eR[i] = yR * yR;
    }

    const size_t blockLen = static_cast<size_t>(0.4 * buf.sampleRate);
    const size_t hopLen = static_cast<size_t>(0.1 * buf.sampleRate);
    if (n < blockLen) {
        double sum = 0.0;
        for (size_t i = 0; i < n; ++i) sum += eL[i] + eR[i];
        double mean = sum / static_cast<double>(n);
        return (mean > 1e-12) ? (-0.691 + 10.0 * detLog10D(mean)) : -120.0;
    }

    std::vector<double> blockEnergy;
    for (size_t start = 0; start + blockLen <= n; start += hopLen) {
        double sum = 0.0;
        for (size_t i = start; i < start + blockLen; ++i) sum += eL[i] + eR[i];
        double z = sum / static_cast<double>(blockLen);
        double lkfs = (z > 1e-12) ? (-0.691 + 10.0 * detLog10D(z)) : -120.0;
        if (lkfs > -70.0) blockEnergy.push_back(z);
    }
    if (blockEnergy.empty()) return -120.0;

    double avgAbs = 0.0;
    for (double z : blockEnergy) avgAbs += z;
    avgAbs /= static_cast<double>(blockEnergy.size());
    double relThreshDb = -0.691 + 10.0 * detLog10D(std::max(1e-12, avgAbs)) - 10.0;

    double sumRel = 0.0;
    int cntRel = 0;
    for (double z : blockEnergy) {
        double lkfs = -0.691 + 10.0 * detLog10D(std::max(1e-12, z));
        if (lkfs > relThreshDb) {
            sumRel += z;
            ++cntRel;
        }
    }
    if (cntRel == 0) return -120.0;
    return -0.691 + 10.0 * detLog10D(std::max(1e-12, sumRel / static_cast<double>(cntRel)));
}

double percentile(std::vector<double> v, double p) {
    if (v.empty()) return 0.0;
    std::sort(v.begin(), v.end());
    double idx = clampd(p, 0.0, 1.0) * static_cast<double>(v.size() - 1);
    size_t i0 = static_cast<size_t>(detFloorD(idx));
    size_t i1 = std::min(v.size() - 1, i0 + 1);
    double frac = idx - static_cast<double>(i0);
    return v[i0] * (1.0 - frac) + v[i1] * frac;
}

// Exact mixed-radix Cooley-Tukey FFT for N = 48000 (factors: 2^7 * 3 * 5^3)
// Matches NumPy np.fft.rfft(x * hanning(48000)) bin-for-bin (1 Hz exact resolution!)
using Cd = std::complex<double>;

void mixedRadixDftRecursive(const Cd* in, Cd* out, int n, int stride, Cd* scratch) {
    if (n == 1) {
        out[0] = in[0];
        return;
    }
    int r = 0;
    if ((n & 1) == 0) r = 2;
    else if (n % 3 == 0) r = 3;
    else if (n % 5 == 0) r = 5;
    else r = n;

    if (r == n) {
        for (int k = 0; k < n; ++k) {
            Cd sum(0.0, 0.0);
            for (int j = 0; j < n; ++j) {
                double ang = -kTwoPi * static_cast<double>(k * j) / static_cast<double>(n);
                double sA = 0.0, cA = 1.0;
                detSinCosD(ang, sA, cA);
                sum += in[j * stride] * Cd(cA, sA);
            }
            out[k] = sum;
        }
        return;
    }

    int m = n / r;
    for (int p = 0; p < r; ++p) {
        mixedRadixDftRecursive(in + p * stride, out + p * m, m, stride * r, scratch);
    }

    for (int k = 0; k < m; ++k) {
        Cd v[5];
        for (int p = 0; p < r; ++p) {
            double ang = -kTwoPi * static_cast<double>(p * k) / static_cast<double>(n);
            double sA = 0.0, cA = 1.0;
            detSinCosD(ang, sA, cA);
            v[p] = out[p * m + k] * Cd(cA, sA);
        }
        for (int q = 0; q < r; ++q) {
            Cd sum(0.0, 0.0);
            for (int p = 0; p < r; ++p) {
                double ang = -kTwoPi * static_cast<double>(p * q) / static_cast<double>(r);
                double sA = 0.0, cA = 1.0;
                detSinCosD(ang, sA, cA);
                sum += v[p] * Cd(cA, sA);
            }
            scratch[q * m + k] = sum;
        }
    }
    for (int i = 0; i < n; ++i) out[i] = scratch[i];
}

SpectralWindowMetrics computeWindowSpectral(const StereoBuffer& buf, int startSec, int endSec) {
    SpectralWindowMetrics m;
    m.startSec = static_cast<double>(startSec);
    m.endSec = static_cast<double>(endSec);

    const int fs = buf.sampleRate;
    const size_t iBegin = static_cast<size_t>(std::max(0, startSec)) * static_cast<size_t>(fs);
    const size_t iEnd = std::min(buf.frames(), static_cast<size_t>(endSec) * static_cast<size_t>(fs));
    if (iEnd <= iBegin) return m;

    // L-R correlation & S:M dB over exact sample span
    double sumL = 0.0, sumR = 0.0;
    const size_t count = iEnd - iBegin;
    for (size_t i = iBegin; i < iEnd; ++i) {
        sumL += buf.left[i];
        sumR += buf.right[i];
    }
    double meanL = sumL / static_cast<double>(count);
    double meanR = sumR / static_cast<double>(count);

    double cov = 0.0, varL = 0.0, varR = 0.0;
    double sideSq = 0.0, midSq = 0.0;
    for (size_t i = iBegin; i < iEnd; ++i) {
        double l = buf.left[i];
        double r = buf.right[i];
        double dl = l - meanL;
        double dr = r - meanR;
        cov += dl * dr;
        varL += dl * dl;
        varR += dr * dr;
        double diff = l - r;
        double sum = l + r;
        sideSq += diff * diff;
        midSq += sum * sum;
    }
    m.lrCorrelation = (varL > 1e-15 && varR > 1e-15) ? (cov / std::sqrt(varL * varR)) : 0.0;
    m.sideToMidDb = (midSq > 1e-15 && sideSq > 1e-15) ? (10.0 * detLog10D(sideSq / midSq)) : -120.0;

    // Exact 1-second non-overlapping Hann-windowed power spectra summed across [startSec, endSec)
    std::vector<double> hann(static_cast<size_t>(fs));
    for (int i = 0; i < fs; ++i) {
        hann[i] = 0.5 - 0.5 * detCosD(kTwoPi * static_cast<double>(i) / static_cast<double>(fs - 1));
    }
    std::vector<Cd> inC(static_cast<size_t>(fs)), outC(static_cast<size_t>(fs)), scratch(static_cast<size_t>(fs));

    double pTotal = 0.0, pSub = 0.0, pLowMid = 0.0, pHigh = 0.0;
    for (int sec = startSec; sec < endSec; ++sec) {
        size_t base = static_cast<size_t>(sec) * static_cast<size_t>(fs);
        if (base + static_cast<size_t>(fs) > buf.frames()) break;

        for (int ch = 0; ch < 2; ++ch) {
            const auto& vec = (ch == 0) ? buf.left : buf.right;
            for (int i = 0; i < fs; ++i) {
                inC[i] = Cd(static_cast<double>(vec[base + i]) * hann[i], 0.0);
            }
            mixedRadixDftRecursive(inC.data(), outC.data(), fs, 1, scratch.data());
            // Since N = fs = 48000, bin index k equals exact frequency f = k Hz!
            for (int k = 20; k < 20000; ++k) {
                double p = std::norm(outC[k]);
                pTotal += p;
                if (k >= 45 && k < 75) pSub += p;
                if (k >= 150 && k < 400) pLowMid += p;
                if (k >= 3000) pHigh += p;
            }
        }
    }

    if (pTotal > 1e-18) {
        m.sub45_75Pct = 100.0 * pSub / pTotal;
        m.lowMid150_400Pct = 100.0 * pLowMid / pTotal;
        m.highAirOver3kPct = 100.0 * pHigh / pTotal;
    }
    return m;
}

double computeRmsRangeDb(const StereoBuffer& buf, double t0Sec, double t1Sec) {
    size_t i0 = static_cast<size_t>(std::max(0.0, t0Sec) * buf.sampleRate);
    size_t i1 = std::min(buf.frames(), static_cast<size_t>(std::max(0.0, t1Sec) * buf.sampleRate));
    if (i1 <= i0) return -120.0;
    double sq = 0.0;
    for (size_t i = i0; i < i1; ++i) {
        sq += double(buf.left[i]) * buf.left[i] + double(buf.right[i]) * buf.right[i];
    }
    return linToDb(std::sqrt(sq / static_cast<double>(2 * (i1 - i0))));
}

} // namespace

StereoSpectralReport analyzeSpectralStereo(const StereoBuffer& buf) {
    StereoSpectralReport r;
    if (!buf.isValid() || buf.frames() == 0u) {
        r.passedAllTargets = false;
        return r;
    }
    r.full0_15 = computeWindowSpectral(buf, 0, 15);
    r.win0_5   = computeWindowSpectral(buf, 0, 5);
    r.win5_10  = computeWindowSpectral(buf, 5, 10);
    r.win10_15 = computeWindowSpectral(buf, 10, 15);
    r.tail13_2_to_13_7RmsDb = computeRmsRangeDb(buf, 13.2, 13.7);
    r.tail14_5_to_15_0RmsDb = computeRmsRangeDb(buf, 14.5, 15.0);
    r.tailNaturalDecayDb = r.tail13_2_to_13_7RmsDb - r.tail14_5_to_15_0RmsDb;

    auto checkWin = [](const SpectralWindowMetrics& w) {
        return (w.lowMid150_400Pct < 35.0) &&
               (w.highAirOver3kPct > 3.0) &&
               (w.lrCorrelation < 0.78) &&
               (w.sideToMidDb > -9.0);
    };
    r.passedAllTargets = checkWin(r.full0_15) && checkWin(r.win0_5) &&
                         checkWin(r.win5_10) && checkWin(r.win10_15) &&
                         (r.tailNaturalDecayDb > 8.0);
    return r;
}

std::string computePcm24Sha256(const StereoBuffer& buf) {
    if (!buf.isValid()) return {};
    Sha256 hasher;
    const size_t n = buf.frames();
    std::vector<uint8_t> chunk;
    chunk.reserve(4096 * 6);
    auto pushSample24 = [&](float x) {
        double clamped = clampd(static_cast<double>(x), -1.0, 1.0 - (1.0 / 8388608.0));
        int32_t v = static_cast<int32_t>(detRoundI64(clamped * 8388607.0));
        chunk.push_back(static_cast<uint8_t>(v & 0xFF));
        chunk.push_back(static_cast<uint8_t>((v >> 8) & 0xFF));
        chunk.push_back(static_cast<uint8_t>((v >> 16) & 0xFF));
    };
    for (size_t i = 0; i < n; ++i) {
        pushSample24(buf.left[i]);
        pushSample24(buf.right[i]);
        if (chunk.size() >= 4096 * 6) {
            hasher.update(chunk.data(), chunk.size());
            chunk.clear();
        }
    }
    if (!chunk.empty()) hasher.update(chunk.data(), chunk.size());
    return hasher.hexDigest();
}

bool writeWav24Stereo(const std::string& path, const StereoBuffer& buf, std::string& err) {
    if (!buf.isValid()) {
        err = "Invalid StereoBuffer (mismatched channel lengths or out-of-range sampleRate)";
        return false;
    }
    const uint16_t channels = 2;
    const uint16_t bitsPerSample = 24;
    const uint16_t blockAlign = channels * (bitsPerSample / 8);
    const uint64_t sampleRate64 = static_cast<uint64_t>(buf.sampleRate);
    const uint64_t byteRate64 = sampleRate64 * static_cast<uint64_t>(blockAlign);
    const uint64_t frames64 = static_cast<uint64_t>(buf.frames());
    const uint64_t dataBytes64 = frames64 * static_cast<uint64_t>(blockAlign);
    if (byteRate64 > 0xFFFFFFFFULL || dataBytes64 > (0xFFFFFFFFULL - 36ULL)) {
        err = "StereoBuffer exceeds 32-bit WAV RIFF size limit";
        return false;
    }
    for (size_t i = 0; i < buf.frames(); ++i) {
        if (!std::isfinite(buf.left[i]) || !std::isfinite(buf.right[i])) {
            err = "StereoBuffer contains non-finite samples";
            return false;
        }
    }

    std::ofstream f(path, std::ios::binary);
    if (!f) {
        err = "Cannot open WAV for write: " + path;
        return false;
    }
    const uint32_t n = static_cast<uint32_t>(frames64);
    const uint32_t sampleRate = static_cast<uint32_t>(sampleRate64);
    const uint32_t byteRate = static_cast<uint32_t>(byteRate64);
    const uint32_t dataBytes = static_cast<uint32_t>(dataBytes64);
    const uint32_t riffSize = 36u + dataBytes;

    auto writeU32 = [&](uint32_t v) {
        uint8_t b[4] = {
            static_cast<uint8_t>(v & 0xFF),
            static_cast<uint8_t>((v >> 8) & 0xFF),
            static_cast<uint8_t>((v >> 16) & 0xFF),
            static_cast<uint8_t>((v >> 24) & 0xFF)
        };
        f.write(reinterpret_cast<const char*>(b), 4);
    };
    auto writeU16 = [&](uint16_t v) {
        uint8_t b[2] = {static_cast<uint8_t>(v & 0xFF), static_cast<uint8_t>((v >> 8) & 0xFF)};
        f.write(reinterpret_cast<const char*>(b), 2);
    };

    f.write("RIFF", 4);
    writeU32(riffSize);
    f.write("WAVE", 4);
    f.write("fmt ", 4);
    writeU32(16);
    writeU16(1); // PCM
    writeU16(channels);
    writeU32(sampleRate);
    writeU32(byteRate);
    writeU16(blockAlign);
    writeU16(bitsPerSample);
    f.write("data", 4);
    writeU32(dataBytes);

    std::vector<uint8_t> raw;
    raw.reserve(dataBytes);
    auto push24 = [&](float x) {
        double clamped = clampd(static_cast<double>(x), -1.0, 1.0 - (1.0 / 8388608.0));
        int32_t v = static_cast<int32_t>(detRoundI64(clamped * 8388607.0));
        raw.push_back(static_cast<uint8_t>(v & 0xFF));
        raw.push_back(static_cast<uint8_t>((v >> 8) & 0xFF));
        raw.push_back(static_cast<uint8_t>((v >> 16) & 0xFF));
    };
    for (uint32_t i = 0; i < n; ++i) {
        push24(buf.left[i]);
        push24(buf.right[i]);
    }
    f.write(reinterpret_cast<const char*>(raw.data()), static_cast<std::streamsize>(raw.size()));
    if (!f) {
        err = "Failed writing WAV payload: " + path;
        return false;
    }
    return true;
}

AudioQaReport evaluateAudioQa(const StereoBuffer& buf,
                              const std::string& label,
                              bool strictMasterTarget,
                              const std::vector<size_t>& transitionFrames) {
    AudioQaReport r;
    r.label = label;
    if (!buf.isValid()) {
        r.bufferValid = false;
        r.passed = false;
        return r;
    }
    const size_t n = buf.frames();
    r.durationSec = buf.durationSec();
    if (n == 0) {
        r.bufferValid = false;
        r.passed = false;
        return r;
    }

    double sumL = 0.0, sumR = 0.0, sqSum = 0.0;
    double samplePeak = 0.0;
    const double ceilingLin = dbToLin(-1.5);
    bool allFinite = true;

    for (size_t i = 0; i < n; ++i) {
        double l = static_cast<double>(buf.left[i]);
        double rr = static_cast<double>(buf.right[i]);
        if (!std::isfinite(l) || !std::isfinite(rr)) {
            allFinite = false;
            continue;
        }
        sumL += l;
        sumR += rr;
        sqSum += l * l + rr * rr;
        samplePeak = std::max(samplePeak, std::max(std::abs(l), std::abs(rr)));
        if (std::abs(l) >= 1.0) ++r.clippedSamples;
        if (std::abs(rr) >= 1.0) ++r.clippedSamples;
        if (std::abs(l) > ceilingLin) ++r.overCeilingSamples;
        if (std::abs(rr) > ceilingLin) ++r.overCeilingSamples;
    }
    if (!allFinite) {
        r.bufferValid = false;
        r.passed = false;
        return r;
    }

    r.dcOffsetL = sumL / static_cast<double>(n);
    r.dcOffsetR = sumR / static_cast<double>(n);
    r.maxAbsDc = std::max(std::abs(r.dcOffsetL), std::abs(r.dcOffsetR));
    r.samplePeakDb = linToDb(samplePeak);
    r.rmsDb = linToDb(std::sqrt(sqSum / static_cast<double>(2 * n)));

    double tp = std::max(computeTruePeak4xChannel(buf.left), computeTruePeak4xChannel(buf.right));
    r.truePeakDb = linToDb(tp);
    r.integratedLufs = computeIntegratedLufs(buf);
    r.pcmSha256 = computePcm24Sha256(buf);

    r.maxTransitionClickRatio = 0.0;
    r.zeroLoopClicks = true;
    r.transitionsEvaluated = 0;
    r.transitionsSkipped = 0;
    for (size_t tf : transitionFrames) {
        // Require tf >= 257 so (tf - 256) >= 1 (safe i - 1 read) and overflow-safe upper bound tf <= n - 257.
        if (n <= 513u || tf < 257u || tf > n - 257u) {
            ++r.transitionsSkipped;
            continue;
        }
        ++r.transitionsEvaluated;
        double boundaryStep = 0.0;
        for (size_t i = tf - 4; i <= tf + 4; ++i) {
            boundaryStep = std::max(boundaryStep, std::abs(double(buf.left[i]) - double(buf.left[i - 1])));
            boundaryStep = std::max(boundaryStep, std::abs(double(buf.right[i]) - double(buf.right[i - 1])));
        }
        std::vector<double> localSteps;
        localSteps.reserve(512);
        for (size_t i = tf - 256; i < tf + 256; ++i) {
            if (i >= tf - 4 && i <= tf + 4) continue;
            localSteps.push_back(std::abs(double(buf.left[i]) - double(buf.left[i - 1])));
            localSteps.push_back(std::abs(double(buf.right[i]) - double(buf.right[i - 1])));
        }
        double p95Local = std::max(1e-4, percentile(localSteps, 0.95));
        double ratio = boundaryStep / p95Local;
        r.maxTransitionClickRatio = std::max(r.maxTransitionClickRatio, ratio);
        if (ratio > 6.0 && boundaryStep > 0.08) {
            r.zeroLoopClicks = false;
        }
    }
    if (!transitionFrames.empty() && r.transitionsEvaluated == 0u) {
        r.zeroLoopClicks = false;
    }

    bool baseOk = (r.clippedSamples == 0) &&
                  (r.truePeakDb <= -1.5) &&
                  (r.maxAbsDc <= 0.001) &&
                  r.zeroLoopClicks;
    if (strictMasterTarget) {
        r.passed = baseOk && (r.integratedLufs >= -15.0 && r.integratedLufs <= -13.0);
    } else {
        r.passed = baseOk && (r.rmsDb > -60.0);
    }
    return r;
}

CorrelationReport measure16HitCorrelation(SfxKind kind, SurfaceMaterial mat) {
    CorrelationReport rep;
    rep.kind = kind;
    rep.numHits = 16;

    std::vector<std::vector<float>> hits;
    hits.reserve(16);
    for (int i = 0; i < 16; ++i) {
        SfxParams p;
        p.kind = kind;
        p.material = mat;
        p.eventId = 1001ULL + static_cast<uint64_t>(i);
        p.velocity = 0.85f;
        p.sizeScale = 1.0f;
        p.durationSec = 0.35f;
        hits.push_back(synthesizeSfxMono(p));
    }

    double sumCorr = 0.0;
    int pairs = 0;
    double maxCorr = 0.0;
    for (int a = 0; a < 16; ++a) {
        for (int b = a + 1; b < 16; ++b) {
            const auto& x = hits[a];
            const auto& y = hits[b];
            const size_t n = std::min(x.size(), y.size());
            double dot = 0.0, nx = 0.0, ny = 0.0;
            for (size_t i = 0; i < n; ++i) {
                dot += double(x[i]) * double(y[i]);
                nx += double(x[i]) * double(x[i]);
                ny += double(y[i]) * double(y[i]);
            }
            double corr = (nx > 1e-12 && ny > 1e-12) ? std::abs(dot / std::sqrt(nx * ny)) : 0.0;
            maxCorr = std::max(maxCorr, corr);
            sumCorr += corr;
            ++pairs;
        }
    }

    rep.maxPairwiseCorr = maxCorr;
    rep.meanPairwiseCorr = (pairs > 0) ? (sumCorr / pairs) : 0.0;
    rep.passed = (rep.maxPairwiseCorr < 0.5);
    return rep;
}

RealtimeAudioBenchReport runRealtime32VoiceMusicBenchmark() {
    RealtimeAudioBenchReport rep;
    rep.simultaneousSfxVoices = 32;
    rep.blocksMeasured = 2000;

    auto runOnce = [&](bool measureTiming, std::vector<double>& blockUs) -> std::string {
        RealtimeMixer mixer(20261227ULL, 0);
        mixer.setMusicState(MusicState::Combat);
        mixer.setMusicIntensity(0.68f, false);

        for (int v = 0; v < 32; ++v) {
            SfxParams p;
            p.kind = (v & 1) ? SfxKind::SwordClash : SfxKind::ArmorImpact;
            p.eventId = 5000ULL + static_cast<uint64_t>(v);
            p.velocity = 0.78f;
            p.sizeScale = 0.85f + 0.02f * static_cast<float>(v % 10);
            p.durationSec = 6.0f;
            float ang = kTwoPiF * static_cast<float>(v) / 32.0f;
            Vec3 pos{detCosF(ang) * 4.5f, 1.4f, 6.0f + detSinF(ang) * 4.5f};
            mixer.triggerRealtimeVoice(p, pos, (v == 0));
        }

        Sha256 hasher;
        float outL[kBlockFrames], outR[kBlockFrames];
        for (int b = 0; b < 64; ++b) {
            mixer.renderBlock(outL, outR);
            hasher.update(outL, sizeof(outL));
            hasher.update(outR, sizeof(outR));
        }

        if (measureTiming) blockUs.reserve(rep.blocksMeasured);
        for (int b = 0; b < rep.blocksMeasured; ++b) {
            if ((b & 31) == 0) {
                SfxParams p;
                p.kind = ((b >> 5) & 1) ? SfxKind::SwordClash : SfxKind::ArmorImpact;
                p.eventId = 9000ULL + static_cast<uint64_t>(b);
                p.velocity = 0.85f;
                p.durationSec = 6.0f;
                float ang = kTwoPiF * static_cast<float>(b & 31) / 32.0f;
                mixer.triggerRealtimeVoice(p, {detCosF(ang) * 3.5f, 1.3f, 3.0f}, true);
            }
            auto t0 = std::chrono::steady_clock::now();
            mixer.renderBlock(outL, outR);
            auto t1 = std::chrono::steady_clock::now();
            if (measureTiming) {
                double us = std::chrono::duration<double, std::micro>(t1 - t0).count();
                blockUs.push_back(us);
            }
            hasher.update(outL, sizeof(outL));
            hasher.update(outR, sizeof(outR));
        }
        return hasher.hexDigest();
    };

    std::vector<double> blockUs;
    rep.run1Sha256 = runOnce(true, blockUs);
    std::vector<double> dummy;
    rep.run2Sha256 = runOnce(false, dummy);

    rep.blockMedianUs = percentile(blockUs, 0.50);
    rep.blockP95Us = percentile(blockUs, 0.95);
    rep.blockP99Us = percentile(blockUs, 0.99);
    rep.blockMaxUs = percentile(blockUs, 1.00);
    rep.singleCoreBudgetPct = (rep.blockMedianUs / (128.0 / 48000.0 * 1e6)) * 100.0;
    rep.passedUnder200Us = (rep.blockMedianUs < 200.0 && rep.blockP95Us < 200.0);
    rep.deterministicBitExact = (!rep.run1Sha256.empty() && rep.run1Sha256 == rep.run2Sha256);
    return rep;
}

} // namespace ae::audio
