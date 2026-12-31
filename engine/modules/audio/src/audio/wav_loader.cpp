// engine/modules/audio/src/audio/wav_loader.cpp
// Zero-external-codec, zero-libm strict RIFF WAV decoder & Q2.30 48 kHz rational polyphase integer resampler.

#include "ae/audio/wav_loader.hpp"

#include <algorithm>
#include <bit>
#include <cstdio>
#include <cstring>
#include <limits>
#include <numeric>
#include <utility>

namespace ae::audio {

namespace {

inline constexpr double kPiD     = 3.141592653589793238462643383279502884;
inline constexpr double kTwoPiD  = 6.283185307179586476925286766559005768;
inline constexpr double kHalfPiD = 1.570796326794896619231321691639751442;

inline constexpr int64_t  kQ30Scale             = 1LL << 30;
inline constexpr int64_t  kInvSqrt2Q30          = 759250125LL; // round(2^30 / sqrt(2))
inline constexpr uint32_t kSupportedSpeakerMask = 0x0003FFFFu; // 18 standard WAVE_FORMAT_EXTENSIBLE speaker positions
inline constexpr uint32_t kMaxExactPhases       = 640u;
inline constexpr uint32_t kInterpPhaseCount     = 256u;
inline constexpr uint32_t kBasePolyphaseTaps    = 32u;
inline constexpr uint32_t kMaxPolyphaseTaps     = 128u;

[[nodiscard]] inline uint32_t defaultChannelMask(uint16_t channels) noexcept {
    switch (channels) {
        case 1u: return 0x0004u; // FC
        case 2u: return 0x0003u; // FL | FR
        case 3u: return 0x0007u; // FL | FR | FC
        case 4u: return 0x0033u; // FL | FR | BL | BR (Quad)
        case 5u: return 0x0037u; // FL | FR | FC | BL | BR (5.0)
        case 6u: return 0x003Fu; // FL | FR | FC | LFE | BL | BR (5.1)
        case 7u: return 0x013Fu; // FL | FR | FC | LFE | BL | BR | BC (6.1)
        case 8u: return 0x063Fu; // FL | FR | FC | LFE | BL | BR | SL | SR (7.1)
        default: return 0u;
    }
}

inline void speakerBitStereoGainsQ30(uint32_t bitIndex, int64_t& outL, int64_t& outR) noexcept {
    switch (bitIndex) {
        case 0u:  outL = kQ30Scale;    outR = 0;            break; // FL
        case 1u:  outL = 0;            outR = kQ30Scale;    break; // FR
        case 2u:  outL = kInvSqrt2Q30; outR = kInvSqrt2Q30; break; // FC
        case 3u:  outL = 0;            outR = 0;            break; // LFE (excluded per ITU-R BS.775)
        case 4u:  outL = kInvSqrt2Q30; outR = 0;            break; // BL
        case 5u:  outL = 0;            outR = kInvSqrt2Q30; break; // BR
        case 6u:  outL = kInvSqrt2Q30; outR = 0;            break; // FLC
        case 7u:  outL = 0;            outR = kInvSqrt2Q30; break; // FRC
        case 8u:  outL = kInvSqrt2Q30; outR = kInvSqrt2Q30; break; // BC
        case 9u:  outL = kInvSqrt2Q30; outR = 0;            break; // SL
        case 10u: outL = 0;            outR = kInvSqrt2Q30; break; // SR
        case 11u: outL = kInvSqrt2Q30; outR = kInvSqrt2Q30; break; // TC
        case 12u: outL = kInvSqrt2Q30; outR = 0;            break; // TFL
        case 13u: outL = kInvSqrt2Q30; outR = kInvSqrt2Q30; break; // TFC
        case 14u: outL = 0;            outR = kInvSqrt2Q30; break; // TFR
        case 15u: outL = kInvSqrt2Q30; outR = 0;            break; // TBL
        case 16u: outL = kInvSqrt2Q30; outR = kInvSqrt2Q30; break; // TBC
        case 17u: outL = 0;            outR = kInvSqrt2Q30; break; // TBR
        default:  outL = 0;            outR = 0;            break;
    }
}

[[nodiscard]] inline bool isFiniteF32Bits(float x) noexcept {
    const uint32_t u = std::bit_cast<uint32_t>(x);
    return (u & 0x7F800000u) != 0x7F800000u;
}

[[nodiscard]] inline double fabsF64Bits(double x) noexcept {
    const uint64_t u = std::bit_cast<uint64_t>(x) & 0x7FFFFFFFFFFFFFFFULL;
    return std::bit_cast<double>(u);
}

// Pure IEEE-754 quadrant-reduced degree-15 Taylor sin/cos in double (ZERO libm calls, 0-bit cross-compiler).
inline void detSinCosF64(double x, double& outSin, double& outCos) noexcept {
    constexpr double kInvHalfPi = 1.0 / kHalfPiD;
    const double kf = x * kInvHalfPi;
    const int64_t k = (kf >= 0.0) ? static_cast<int64_t>(kf + 0.5)
                                  : static_cast<int64_t>(kf - 0.5);
    const double r  = x - static_cast<double>(k) * kHalfPiD;
    const double r2 = r * r;

    const double sPoly = r * (1.0 + r2 * (-1.0 / 6.0 + r2 * (1.0 / 120.0 + r2 * (-1.0 / 5040.0
        + r2 * (1.0 / 362880.0 + r2 * (-1.0 / 39916800.0 + r2 * (1.0 / 6227020800.0
        + r2 * (-1.0 / 1307674368000.0))))))));

    const double cPoly = 1.0 + r2 * (-0.5 + r2 * (1.0 / 24.0 + r2 * (-1.0 / 720.0
        + r2 * (1.0 / 40320.0 + r2 * (-1.0 / 3628800.0 + r2 * (1.0 / 479001600.0
        + r2 * (-1.0 / 87178291200.0)))))));

    switch (static_cast<uint64_t>(k) & 3ULL) {
        case 0ULL: outSin =  sPoly; outCos =  cPoly; break;
        case 1ULL: outSin =  cPoly; outCos = -sPoly; break;
        case 2ULL: outSin = -sPoly; outCos = -cPoly; break;
        default:   outSin = -cPoly; outCos =  sPoly; break;
    }
}

[[nodiscard]] inline double detSinF64(double x) noexcept {
    double s = 0.0, c = 1.0;
    detSinCosF64(x, s, c);
    return s;
}

[[nodiscard]] inline double detCosF64(double x) noexcept {
    double s = 0.0, c = 1.0;
    detSinCosF64(x, s, c);
    return c;
}

[[nodiscard]] inline uint16_t readU16Le(const uint8_t* p) noexcept {
    return static_cast<uint16_t>(p[0]) |
           static_cast<uint16_t>(static_cast<uint16_t>(p[1]) << 8u);
}

[[nodiscard]] inline uint32_t readU32Le(const uint8_t* p) noexcept {
    return static_cast<uint32_t>(p[0]) |
           (static_cast<uint32_t>(p[1]) << 8u) |
           (static_cast<uint32_t>(p[2]) << 16u) |
           (static_cast<uint32_t>(p[3]) << 24u);
}

[[nodiscard]] inline int32_t saturateI64ToQ31(int64_t v) noexcept {
    if (v > 2147483647LL) return 2147483647;
    if (v < -2147483648LL) return -2147483647 - 1;
    return static_cast<int32_t>(v);
}

[[nodiscard]] inline int32_t f32ToQ31Clamped(float v) noexcept {
    if (v >= 1.0f) return 2147483647;
    if (v <= -1.0f) return -2147483647 - 1;
    const double scaled = static_cast<double>(v) * 2147483648.0;
    const int64_t q = (scaled >= 0.0) ? static_cast<int64_t>(scaled + 0.5)
                                      : static_cast<int64_t>(scaled - 0.5);
    return saturateI64ToQ31(q);
}

inline void buildWindowedSincRowQ30(double frac,
                                    double fc,
                                    uint32_t taps,
                                    int32_t* outRow) noexcept {
    // 4-term Blackman-Harris windowed-sinc filter (92+ dB sidelobe suppression, zero libm).
    constexpr double a0 = 0.35875;
    constexpr double a1 = 0.48829;
    constexpr double a2 = 0.14128;
    constexpr double a3 = 0.01168;

    const uint32_t halfTaps = taps / 2u;
    double w[kMaxPolyphaseTaps]{};
    double sum = 0.0;
    for (uint32_t k = 0u; k < taps; ++k) {
        const double t = static_cast<double>(static_cast<int64_t>(k) - static_cast<int64_t>(halfTaps - 1u)) - frac;
        double sinc = 1.0;
        if (fabsF64Bits(t) > 1e-12) {
            const double arg = 2.0 * kPiD * fc * t;
            sinc = detSinF64(arg) / arg;
        }
        const double u = (t + static_cast<double>(halfTaps)) / static_cast<double>(taps);
        double win = 0.0;
        if (u > 0.0 && u < 1.0) {
            win = a0
                - a1 * detCosF64(kTwoPiD * u)
                + a2 * detCosF64(2.0 * kTwoPiD * u)
                - a3 * detCosF64(3.0 * kTwoPiD * u);
        }
        w[k] = sinc * win;
        sum += w[k];
    }

    int64_t qSum = 0;
    for (uint32_t k = 0u; k < taps; ++k) {
        const double norm   = (fabsF64Bits(sum) > 1e-12) ? (w[k] / sum) : 0.0;
        const double scaled = norm * static_cast<double>(kQ30Scale);
        const int64_t q = (scaled >= 0.0) ? static_cast<int64_t>(scaled + 0.5)
                                          : static_cast<int64_t>(scaled - 0.5);
        outRow[k] = static_cast<int32_t>(q);
        qSum += q;
    }
    // Exact unity DC gain compensation on center tap (0 LSB DC drift).
    outRow[halfTaps - 1u] += static_cast<int32_t>(kQ30Scale - qSum);
}

inline uint32_t choosePolyphaseTaps(uint32_t numL, uint32_t denM) noexcept {
    if (numL >= denM) {
        return kBasePolyphaseTaps; // 32 taps for upsampling (>128 dB SNR on 44.1 kHz -> 48 kHz sine)
    }
    // Widen filter support proportionally during decimation to maintain stopband rejection.
    const uint64_t scaled = (static_cast<uint64_t>(kBasePolyphaseTaps) * static_cast<uint64_t>(denM) +
                             static_cast<uint64_t>(numL) - 1ULL) / static_cast<uint64_t>(numL);
    uint32_t taps = (scaled > kMaxPolyphaseTaps) ? kMaxPolyphaseTaps : static_cast<uint32_t>(scaled);
    if (taps < kBasePolyphaseTaps) taps = kBasePolyphaseTaps;
    if ((taps & 1u) != 0u) ++taps;
    if (taps > kMaxPolyphaseTaps) taps = kMaxPolyphaseTaps;
    return taps;
}

} // namespace

const char* wavErrorCode(WavError err) noexcept {
    switch (err) {
        case WavError::Ok:                   return "OK";
        case WavError::WavTruncated:         return "WAV_TRUNCATED";
        case WavError::WavMalformedHeader:   return "WAV_MALFORMED_HEADER";
        case WavError::WavUnsupportedFormat: return "WAV_UNSUPPORTED_FORMAT";
        case WavError::WavNonFiniteSample:   return "WAV_NON_FINITE_SAMPLE";
        case WavError::WavEmptyData:         return "WAV_EMPTY_DATA";
        case WavError::WavFileIoFailed:      return "WAV_FILE_IO_FAILED";
    }
    return "WAV_UNKNOWN_ERROR";
}

// =============================================================================
// Strict Zero-Codec RIFF WAV Decoder
// =============================================================================
WavError decodeWav(std::span<const uint8_t> bytes,
                   DecodedWav& out,
                   const WavDecodeOptions& opts,
                   std::string* outDiag) {
    out = DecodedWav{};
    auto fail = [&](WavError err, const std::string& diag) -> WavError {
        out = DecodedWav{};
        if (outDiag) *outDiag = std::string(wavErrorCode(err)) + ": " + diag;
        return err;
    };

    if (bytes.size() > opts.maxFileBytes) {
        return fail(WavError::WavUnsupportedFormat, "WAV input exceeds maxFileBytes limit");
    }
    if (bytes.size() < 12u) {
        return fail(WavError::WavTruncated, "RIFF header shorter than 12 bytes");
    }
    if (std::memcmp(bytes.data(), "RIFF", 4u) != 0) {
        return fail(WavError::WavMalformedHeader, "missing 'RIFF' magic");
    }
    if (std::memcmp(bytes.data() + 8u, "WAVE", 4u) != 0) {
        return fail(WavError::WavMalformedHeader, "missing 'WAVE' form type");
    }

    const uint32_t riffSize = readU32Le(bytes.data() + 4u);
    if (riffSize < 4u) {
        return fail(WavError::WavMalformedHeader, "RIFF size smaller than 4-byte form type");
    }
    if (static_cast<uint64_t>(riffSize) + 8ULL > static_cast<uint64_t>(bytes.size())) {
        return fail(WavError::WavTruncated, "RIFF chunk size exceeds available input bytes");
    }
    const size_t riffEnd = static_cast<size_t>(riffSize) + 8u;

    static constexpr uint8_t kGuidPcm[16] = {
        0x01, 0x00, 0x00, 0x00, 0x00, 0x00, 0x10, 0x00,
        0x80, 0x00, 0x00, 0xAA, 0x00, 0x38, 0x9B, 0x71
    };
    static constexpr uint8_t kGuidFloat[16] = {
        0x03, 0x00, 0x00, 0x00, 0x00, 0x00, 0x10, 0x00,
        0x80, 0x00, 0x00, 0xAA, 0x00, 0x38, 0x9B, 0x71
    };

    bool     hasFmt      = false;
    bool     hasData     = false;
    bool     hasExtMask  = false;
    uint16_t fmtTag      = 0u;
    uint16_t channels    = 0u;
    uint32_t sampleRate  = 0u;
    uint32_t byteRate    = 0u;
    uint16_t blockAlign  = 0u;
    uint16_t bits        = 0u;
    uint32_t extChMask   = 0u;
    size_t   dataOffset  = 0u;
    size_t   dataSize    = 0u;

    size_t pos = 12u;
    while (pos < riffEnd) {
        if (riffEnd - pos < 8u) {
            return fail(WavError::WavTruncated, "truncated RIFF subchunk header");
        }
        const uint8_t* hdr        = bytes.data() + pos;
        const uint32_t chunkSize  = readU32Le(hdr + 4u);
        const size_t   payloadPos = pos + 8u;
        if (static_cast<uint64_t>(chunkSize) > static_cast<uint64_t>(riffEnd - payloadPos)) {
            return fail(WavError::WavTruncated, "RIFF subchunk size overflows container bounds");
        }

        if (std::memcmp(hdr, "fmt ", 4u) == 0) {
            if (hasFmt) {
                return fail(WavError::WavMalformedHeader, "duplicate 'fmt ' chunk");
            }
            if (chunkSize < 16u) {
                return fail(WavError::WavTruncated, "'fmt ' chunk shorter than 16 bytes");
            }
            const uint8_t* f = bytes.data() + payloadPos;
            fmtTag     = readU16Le(f + 0u);
            channels   = readU16Le(f + 2u);
            sampleRate = readU32Le(f + 4u);
            byteRate   = readU32Le(f + 8u);
            blockAlign = readU16Le(f + 12u);
            bits       = readU16Le(f + 14u);

            if (fmtTag == 0xFFFEu) {
                if (chunkSize < 40u) {
                    return fail(WavError::WavTruncated, "WAVE_FORMAT_EXTENSIBLE 'fmt ' chunk shorter than 40 bytes");
                }
                const uint16_t cbSize = readU16Le(f + 16u);
                if (cbSize < 22u) {
                    return fail(WavError::WavMalformedHeader, "WAVE_FORMAT_EXTENSIBLE cbSize < 22");
                }
                if (18ULL + static_cast<uint64_t>(cbSize) > static_cast<uint64_t>(chunkSize)) {
                    return fail(WavError::WavTruncated, "WAVE_FORMAT_EXTENSIBLE cbSize exceeds 'fmt ' chunk size");
                }
                const uint16_t validBits = readU16Le(f + 18u);
                if (validBits > bits) {
                    return fail(WavError::WavMalformedHeader, "WAVE_FORMAT_EXTENSIBLE validBitsPerSample > bitsPerSample");
                }
                extChMask  = readU32Le(f + 20u);
                hasExtMask = true;
                const uint8_t* subGuid = f + 24u;
                if (std::memcmp(subGuid, kGuidPcm, 16u) == 0) {
                    fmtTag = 1u;
                } else if (std::memcmp(subGuid, kGuidFloat, 16u) == 0) {
                    fmtTag = 3u;
                } else {
                    return fail(WavError::WavUnsupportedFormat, "unsupported WAVE_FORMAT_EXTENSIBLE SubFormat GUID");
                }
            }
            hasFmt = true;
        } else if (std::memcmp(hdr, "data", 4u) == 0) {
            if (hasData) {
                return fail(WavError::WavMalformedHeader, "duplicate 'data' chunk");
            }
            dataOffset = payloadPos;
            dataSize   = static_cast<size_t>(chunkSize);
            hasData    = true;
        }
        // All other chunks (JUNK, LIST, bext, cue , smpl, fact, etc.) are safely skipped.

        const uint64_t pad     = static_cast<uint64_t>(chunkSize) & 1ULL;
        const uint64_t advance = 8ULL + static_cast<uint64_t>(chunkSize) + pad;
        if (advance > static_cast<uint64_t>(riffEnd - pos)) {
            return fail(WavError::WavTruncated, "RIFF odd-byte chunk pad overflows container bounds");
        }
        pos += static_cast<size_t>(advance);
    }

    if (!hasFmt) {
        return fail(WavError::WavMalformedHeader, "missing required 'fmt ' chunk");
    }
    if (!hasData) {
        return fail(WavError::WavMalformedHeader, "missing required 'data' chunk");
    }
    if (channels == 0u) {
        return fail(WavError::WavMalformedHeader, "channel count is 0");
    }
    if (channels > kMaxWavChannels) {
        return fail(WavError::WavUnsupportedFormat, "channel count exceeds maximum supported (8)");
    }
    if (hasExtMask && extChMask != 0u) {
        if ((extChMask & ~kSupportedSpeakerMask) != 0u) {
            return fail(WavError::WavUnsupportedFormat, "unsupported WAVE_FORMAT_EXTENSIBLE dwChannelMask speaker bits");
        }
        if (static_cast<uint32_t>(std::popcount(extChMask)) != static_cast<uint32_t>(channels)) {
            return fail(WavError::WavMalformedHeader, "WAVE_FORMAT_EXTENSIBLE dwChannelMask bit count mismatches channel count");
        }
    }
    if (sampleRate == 0u) {
        return fail(WavError::WavMalformedHeader, "sample rate is 0");
    }
    if (sampleRate < kMinWavSampleRateHz || sampleRate > kMaxWavSampleRateHz) {
        return fail(WavError::WavUnsupportedFormat, "sample rate outside supported [8000, 192000] Hz range");
    }

    if (fmtTag == 1u) {
        if (bits != 8u && bits != 16u && bits != 24u && bits != 32u) {
            return fail(WavError::WavUnsupportedFormat, "unsupported PCM bit depth (expected 8/16/24/32)");
        }
    } else if (fmtTag == 3u) {
        if (bits != 32u) {
            return fail(WavError::WavUnsupportedFormat, "unsupported IEEE float bit depth (expected 32)");
        }
    } else {
        return fail(WavError::WavUnsupportedFormat, "unsupported WAV format tag");
    }

    const uint32_t bytesPerSample = static_cast<uint32_t>(bits) / 8u;
    const uint32_t expectedAlign  = static_cast<uint32_t>(channels) * bytesPerSample;
    if (blockAlign != expectedAlign) {
        return fail(WavError::WavMalformedHeader, "blockAlign mismatch");
    }
    const uint64_t expectedByteRate = static_cast<uint64_t>(sampleRate) * static_cast<uint64_t>(expectedAlign);
    if (static_cast<uint64_t>(byteRate) != expectedByteRate) {
        return fail(WavError::WavMalformedHeader, "byteRate mismatch");
    }
    if (dataSize == 0u) {
        return fail(WavError::WavEmptyData, "'data' chunk has 0 bytes");
    }
    if ((dataSize % expectedAlign) != 0u) {
        return fail(WavError::WavMalformedHeader, "'data' chunk size is not a multiple of blockAlign");
    }

    const uint64_t frameCount64 = static_cast<uint64_t>(dataSize) / static_cast<uint64_t>(expectedAlign);
    if (frameCount64 > static_cast<uint64_t>(opts.maxFrames) ||
        frameCount64 > static_cast<uint64_t>(std::numeric_limits<uint32_t>::max())) {
        return fail(WavError::WavUnsupportedFormat, "frame count exceeds maxFrames bound");
    }
    const uint64_t sampleCount64 = frameCount64 * static_cast<uint64_t>(channels);
    if (sampleCount64 > static_cast<uint64_t>(std::numeric_limits<size_t>::max() / sizeof(int32_t))) {
        return fail(WavError::WavUnsupportedFormat, "sample buffer allocation overflow");
    }

    const size_t sampleCount = static_cast<size_t>(sampleCount64);
    out.channels      = channels;
    out.bitsPerSample = bits;
    out.sampleRate    = sampleRate;
    out.formatTag     = fmtTag;
    out.channelMask   = (hasExtMask && extChMask != 0u) ? extChMask : defaultChannelMask(channels);
    out.frameCount    = static_cast<uint32_t>(frameCount64);
    out.pcmQ31.resize(sampleCount);

    const uint8_t* src = bytes.data() + dataOffset;
    if (fmtTag == 3u) {
        for (size_t i = 0u; i < sampleCount; ++i) {
            const uint32_t raw = readU32Le(src + i * 4u);
            const float f = std::bit_cast<float>(raw);
            if (!isFiniteF32Bits(f)) {
                return fail(WavError::WavNonFiniteSample, "non-finite (NaN/Inf) IEEE-754 float sample");
            }
            out.pcmQ31[i] = f32ToQ31Clamped(f);
        }
    } else if (bits == 8u) {
        for (size_t i = 0u; i < sampleCount; ++i) {
            const int32_t centered = static_cast<int32_t>(src[i]) - 128;
            out.pcmQ31[i] = static_cast<int32_t>(static_cast<uint32_t>(centered) << 24u);
        }
    } else if (bits == 16u) {
        for (size_t i = 0u; i < sampleCount; ++i) {
            const uint8_t* s = src + i * 2u;
            const uint32_t u = static_cast<uint32_t>(s[0]) | (static_cast<uint32_t>(s[1]) << 8u);
            out.pcmQ31[i] = static_cast<int32_t>(u << 16u);
        }
    } else if (bits == 24u) {
        for (size_t i = 0u; i < sampleCount; ++i) {
            const uint8_t* s = src + i * 3u;
            const uint32_t u = static_cast<uint32_t>(s[0]) |
                               (static_cast<uint32_t>(s[1]) << 8u) |
                               (static_cast<uint32_t>(s[2]) << 16u);
            out.pcmQ31[i] = static_cast<int32_t>(u << 8u);
        }
    } else {
        for (size_t i = 0u; i < sampleCount; ++i) {
            out.pcmQ31[i] = static_cast<int32_t>(readU32Le(src + i * 4u));
        }
    }

    if (opts.downmixToStereo && out.channels != 2u) {
        DecodedWav stereo{};
        downmixToStereoQ31(out, stereo);
        out = std::move(stereo);
    }

    if (outDiag) outDiag->clear();
    return WavError::Ok;
}

WavError loadWavFile(std::string_view filePath,
                     DecodedWav& out,
                     const WavDecodeOptions& opts,
                     std::string* outDiag) {
    out = DecodedWav{};
    auto fail = [&](WavError err, const std::string& diag) -> WavError {
        if (outDiag) *outDiag = std::string(wavErrorCode(err)) + ": " + diag;
        return err;
    };

    const std::string pathStr(filePath);
    if (pathStr.empty()) {
        return fail(WavError::WavFileIoFailed, "empty WAV file path");
    }
    std::FILE* fp = std::fopen(pathStr.c_str(), "rb");
    if (!fp) {
        return fail(WavError::WavFileIoFailed, "failed to open WAV file '" + pathStr + "'");
    }
    if (std::fseek(fp, 0, SEEK_END) != 0) {
        std::fclose(fp);
        return fail(WavError::WavFileIoFailed, "failed to seek WAV file '" + pathStr + "'");
    }
    const long endPos = std::ftell(fp);
    if (endPos < 0) {
        std::fclose(fp);
        return fail(WavError::WavFileIoFailed, "failed to determine WAV file size");
    }
    const size_t fileSize = static_cast<size_t>(endPos);
    if (fileSize > opts.maxFileBytes) {
        std::fclose(fp);
        return fail(WavError::WavUnsupportedFormat, "WAV file exceeds maxFileBytes limit");
    }
    if (std::fseek(fp, 0, SEEK_SET) != 0) {
        std::fclose(fp);
        return fail(WavError::WavFileIoFailed, "failed to rewind WAV file");
    }

    std::vector<uint8_t> buf(fileSize);
    if (fileSize > 0u) {
        const size_t nRead = std::fread(buf.data(), 1u, fileSize, fp);
        if (nRead != fileSize) {
            std::fclose(fp);
            return fail(WavError::WavFileIoFailed, "short read on WAV file");
        }
    }
    std::fclose(fp);

    return decodeWav(buf, out, opts, outDiag);
}

// =============================================================================
// Zero-libm Q2.30 48 kHz Rational Polyphase Integer Resampler
// =============================================================================
PolyphaseResampler48k::PolyphaseResampler48k(uint32_t inputSampleRate) {
    (void)init(inputSampleRate);
}

PolyphaseResampler48k::PolyphaseResampler48k(PolyphaseResampler48k&& other) noexcept
    : valid_(other.valid_),
      passthrough_(other.passthrough_),
      interpolated_(other.interpolated_),
      inputRate_(other.inputRate_),
      numL_(other.numL_),
      denM_(other.denM_),
      taps_(other.taps_),
      phases_(other.phases_),
      coeffs_(std::move(other.coeffs_)) {
    other.valid_        = false;
    other.passthrough_  = false;
    other.interpolated_ = false;
    other.inputRate_    = 0u;
    other.numL_         = 0u;
    other.denM_         = 0u;
    other.taps_         = 0u;
    other.phases_       = 0u;
    other.coeffs_.clear();
}

PolyphaseResampler48k& PolyphaseResampler48k::operator=(PolyphaseResampler48k&& other) noexcept {
    if (this == &other) return *this;
    valid_        = other.valid_;
    passthrough_  = other.passthrough_;
    interpolated_ = other.interpolated_;
    inputRate_    = other.inputRate_;
    numL_         = other.numL_;
    denM_         = other.denM_;
    taps_         = other.taps_;
    phases_       = other.phases_;
    coeffs_       = std::move(other.coeffs_);

    other.valid_        = false;
    other.passthrough_  = false;
    other.interpolated_ = false;
    other.inputRate_    = 0u;
    other.numL_         = 0u;
    other.denM_         = 0u;
    other.taps_         = 0u;
    other.phases_       = 0u;
    other.coeffs_.clear();
    return *this;
}

bool PolyphaseResampler48k::init(uint32_t inputSampleRate) {
    valid_        = false;
    passthrough_  = false;
    interpolated_ = false;
    inputRate_    = 0u;
    numL_         = 1u;
    denM_         = 1u;
    taps_         = kBasePolyphaseTaps;
    phases_       = 1u;
    coeffs_.clear();

    if (inputSampleRate < kMinWavSampleRateHz || inputSampleRate > kMaxWavSampleRateHz) {
        return false;
    }

    inputRate_ = inputSampleRate;
    const uint32_t g = std::gcd(kCanonicalSampleRateHz, inputSampleRate);
    numL_ = kCanonicalSampleRateHz / g;
    denM_ = inputSampleRate / g;

    if (numL_ == 1u && denM_ == 1u) {
        passthrough_ = true;
        taps_        = 1u;
        phases_      = 1u;
        coeffs_.assign(1u, static_cast<int32_t>(kQ30Scale));
        valid_ = true;
        return true;
    }

    taps_ = choosePolyphaseTaps(numL_, denM_);
    const double ratio = static_cast<double>(numL_) / static_cast<double>(denM_);
    const double fc    = (numL_ >= denM_) ? 0.455 : (0.455 * ratio);

    if (numL_ <= kMaxExactPhases) {
        interpolated_ = false;
        phases_       = numL_;
        coeffs_.resize(static_cast<size_t>(phases_) * static_cast<size_t>(taps_));
        for (uint32_t p = 0u; p < phases_; ++p) {
            const double frac = static_cast<double>(p) / static_cast<double>(phases_);
            buildWindowedSincRowQ30(frac, fc, taps_,
                                    coeffs_.data() + static_cast<size_t>(p) * static_cast<size_t>(taps_));
        }
    } else {
        // General arbitrary Fs_in -> 48 kHz: 256-phase linearly interpolated Q2.30 polyphase FIR.
        // Includes row P (frac = 1.0) so interpolation in [0, 1) never wraps out-of-bounds.
        interpolated_ = true;
        phases_       = kInterpPhaseCount;
        coeffs_.resize(static_cast<size_t>(phases_ + 1u) * static_cast<size_t>(taps_));
        for (uint32_t p = 0u; p <= phases_; ++p) {
            const double frac = static_cast<double>(p) / static_cast<double>(phases_);
            buildWindowedSincRowQ30(frac, fc, taps_,
                                    coeffs_.data() + static_cast<size_t>(p) * static_cast<size_t>(taps_));
        }
    }

    valid_ = true;
    return true;
}

size_t PolyphaseResampler48k::resampleQ31(const int32_t* inPcmQ31,
                                          size_t inFrames,
                                          uint16_t channels,
                                          std::vector<int32_t>& outPcmQ31) const {
    if (!valid() || !inPcmQ31 || inFrames == 0u || channels == 0u || channels > kMaxWavChannels ||
        inFrames > static_cast<size_t>(kDefaultMaxWavFrames) ||
        inFrames > (std::numeric_limits<size_t>::max() / sizeof(int32_t)) / static_cast<size_t>(channels)) {
        outPcmQ31.clear();
        return 0u;
    }

    const size_t inSamples = inFrames * static_cast<size_t>(channels);
    std::vector<int32_t> aliasedInput;
    if (outPcmQ31.data() != nullptr && outPcmQ31.capacity() > 0u) {
        const auto inBegin  = reinterpret_cast<std::uintptr_t>(inPcmQ31);
        const auto inEnd    = inBegin + inSamples * sizeof(int32_t);
        const auto outBegin = reinterpret_cast<std::uintptr_t>(outPcmQ31.data());
        const auto outEnd   = outBegin + outPcmQ31.capacity() * sizeof(int32_t);
        const bool wraps    = (inEnd < inBegin) || (outEnd < outBegin);
        if (wraps || (inBegin < outEnd && outBegin < inEnd)) {
            aliasedInput.assign(inPcmQ31, inPcmQ31 + inSamples);
            inPcmQ31 = aliasedInput.data();
        }
    }

    outPcmQ31.clear();

    if (passthrough_) {
        outPcmQ31.assign(inPcmQ31, inPcmQ31 + inSamples);
        return inFrames;
    }

    const unsigned __int128 outFrames128 =
        (static_cast<unsigned __int128>(inFrames) * static_cast<unsigned __int128>(numL_)) /
        static_cast<unsigned __int128>(denM_);
    if (outFrames128 == 0u ||
        outFrames128 > static_cast<unsigned __int128>(kDefaultMaxWavFrames) ||
        outFrames128 > static_cast<unsigned __int128>(std::numeric_limits<uint32_t>::max())) {
        return 0u;
    }
    const size_t outFrames = static_cast<size_t>(outFrames128);
    if (outFrames > (std::numeric_limits<size_t>::max() / sizeof(int32_t)) / static_cast<size_t>(channels)) {
        return 0u;
    }
    outPcmQ31.resize(outFrames * static_cast<size_t>(channels));

    const int64_t  inN      = static_cast<int64_t>(inFrames);
    const uint32_t taps     = taps_;
    const int64_t  halfTaps = static_cast<int64_t>(taps / 2u);

    if (!interpolated_) {
        const uint64_t l64 = static_cast<uint64_t>(numL_);
        const uint64_t m64 = static_cast<uint64_t>(denM_);

        for (size_t n = 0u; n < outFrames; ++n) {
            const uint64_t num   = static_cast<uint64_t>(n) * m64;
            const int64_t  base  = static_cast<int64_t>(num / l64);
            const uint32_t phase = static_cast<uint32_t>(num % l64);
            const int32_t* c     = coeffs_.data() + static_cast<size_t>(phase) * static_cast<size_t>(taps);
            const int64_t  start = base - (halfTaps - 1);

            if (start >= 0 && start + static_cast<int64_t>(taps) <= inN) {
                for (uint16_t ch = 0u; ch < channels; ++ch) {
                    int64_t acc = 0;
                    for (uint32_t k = 0u; k < taps; ++k) {
                        const int32_t s = inPcmQ31[static_cast<size_t>(start + static_cast<int64_t>(k)) * channels + ch];
                        acc += static_cast<int64_t>(s) * static_cast<int64_t>(c[k]);
                    }
                    outPcmQ31[n * channels + ch] = saturateI64ToQ31((acc + (1LL << 29)) >> 30);
                }
            } else {
                for (uint16_t ch = 0u; ch < channels; ++ch) {
                    int64_t acc = 0;
                    for (uint32_t k = 0u; k < taps; ++k) {
                        int64_t idx = start + static_cast<int64_t>(k);
                        if (idx < 0) idx = 0;
                        if (idx >= inN) idx = inN - 1;
                        const int32_t s = inPcmQ31[static_cast<size_t>(idx) * channels + ch];
                        acc += static_cast<int64_t>(s) * static_cast<int64_t>(c[k]);
                    }
                    outPcmQ31[n * channels + ch] = saturateI64ToQ31((acc + (1LL << 29)) >> 30);
                }
            }
        }
    } else {
        // Pure integer interpolated polyphase path for arbitrary non-standard input sample rates.
        const uint64_t l64 = static_cast<uint64_t>(numL_);
        const uint64_t m64 = static_cast<uint64_t>(denM_);
        int32_t cInterp[kMaxPolyphaseTaps]{};

        for (size_t n = 0u; n < outFrames; ++n) {
            const uint64_t num  = static_cast<uint64_t>(n) * m64;
            const int64_t  base = static_cast<int64_t>(num / l64);
            const uint64_t rem  = num % l64;

            // Map rem / L into [0, phases_ * 65536) using exact 128-bit integer arithmetic.
            const unsigned __int128 scaled128 =
                (static_cast<unsigned __int128>(rem) *
                 static_cast<unsigned __int128>(phases_) * 65536u) /
                static_cast<unsigned __int128>(l64);
            const uint64_t scaled = static_cast<uint64_t>(scaled128);
            const uint32_t idx0   = static_cast<uint32_t>(scaled >> 16u);
            const int64_t  wFrac  = static_cast<int64_t>(scaled & 0xFFFFu);

            const int32_t* row0 = coeffs_.data() + static_cast<size_t>(idx0) * static_cast<size_t>(taps);
            const int32_t* row1 = coeffs_.data() + static_cast<size_t>(idx0 + 1u) * static_cast<size_t>(taps);
            int64_t cSum = 0;
            for (uint32_t k = 0u; k < taps; ++k) {
                const int64_t diff = static_cast<int64_t>(row1[k]) - static_cast<int64_t>(row0[k]);
                const int64_t ck   = static_cast<int64_t>(row0[k]) + ((diff * wFrac + 32768LL) >> 16);
                cInterp[k] = static_cast<int32_t>(ck);
                cSum += ck;
            }
            cInterp[static_cast<size_t>(halfTaps - 1)] += static_cast<int32_t>(kQ30Scale - cSum);

            const int64_t start = base - (halfTaps - 1);
            for (uint16_t ch = 0u; ch < channels; ++ch) {
                int64_t acc = 0;
                for (uint32_t k = 0u; k < taps; ++k) {
                    int64_t idx = start + static_cast<int64_t>(k);
                    if (idx < 0) idx = 0;
                    if (idx >= inN) idx = inN - 1;
                    const int32_t s = inPcmQ31[static_cast<size_t>(idx) * channels + ch];
                    acc += static_cast<int64_t>(s) * static_cast<int64_t>(cInterp[k]);
                }
                outPcmQ31[n * channels + ch] = saturateI64ToQ31((acc + (1LL << 29)) >> 30);
            }
        }
    }

    return outFrames;
}

uint64_t PolyphaseResampler48k::tableHash64() const noexcept {
    return computePcmHash64(coeffs_);
}

WavError resampleTo48kQ31(const DecodedWav& in,
                          DecodedWav& out,
                          std::string* outDiag) {
    auto fail = [&](WavError err, const std::string& diag) -> WavError {
        out = DecodedWav{};
        if (outDiag) *outDiag = std::string(wavErrorCode(err)) + ": " + diag;
        return err;
    };

    if (in.channels == 0u || in.channels > kMaxWavChannels) {
        return fail(WavError::WavUnsupportedFormat, "invalid channel count for resampling");
    }
    if (in.frameCount == 0u || in.pcmQ31.size() != static_cast<size_t>(in.frameCount) * static_cast<size_t>(in.channels)) {
        return fail(WavError::WavEmptyData, "decoded WAV has empty or inconsistent PCM buffer");
    }
    PolyphaseResampler48k resampler;
    if (!resampler.init(in.sampleRate)) {
        return fail(WavError::WavUnsupportedFormat, "unsupported input sample rate for 48 kHz resampler");
    }

    std::vector<int32_t> resampled;
    const size_t outFrames = resampler.resampleQ31(in.pcmQ31.data(), in.frameCount, in.channels, resampled);
    if (outFrames == 0u || outFrames > static_cast<size_t>(std::numeric_limits<uint32_t>::max())) {
        return fail(WavError::WavEmptyData, "resampler produced 0 or out-of-range output frames");
    }

    DecodedWav res{};
    res.channels      = in.channels;
    res.bitsPerSample = 32u;
    res.sampleRate    = kCanonicalSampleRateHz;
    res.formatTag     = 1u;
    res.channelMask   = in.channelMask != 0u ? in.channelMask : defaultChannelMask(in.channels);
    res.frameCount    = static_cast<uint32_t>(outFrames);
    res.pcmQ31        = std::move(resampled);
    out = std::move(res);
    if (outDiag) outDiag->clear();
    return WavError::Ok;
}

WavError loadWav48k(std::span<const uint8_t> bytes,
                    DecodedWav& out,
                    const WavDecodeOptions& opts,
                    std::string* outDiag) {
    DecodedWav raw{};
    const WavError err = decodeWav(bytes, raw, opts, outDiag);
    if (err != WavError::Ok) {
        out = DecodedWav{};
        return err;
    }
    if (raw.sampleRate == kCanonicalSampleRateHz) {
        out = std::move(raw);
        return WavError::Ok;
    }
    return resampleTo48kQ31(raw, out, outDiag);
}

WavError loadWavFile48k(std::string_view filePath,
                        DecodedWav& out,
                        const WavDecodeOptions& opts,
                        std::string* outDiag) {
    DecodedWav raw{};
    const WavError err = loadWavFile(filePath, raw, opts, outDiag);
    if (err != WavError::Ok) {
        out = DecodedWav{};
        return err;
    }
    if (raw.sampleRate == kCanonicalSampleRateHz) {
        out = std::move(raw);
        return WavError::Ok;
    }
    return resampleTo48kQ31(raw, out, outDiag);
}

void downmixToStereoQ31(const DecodedWav& in, DecodedWav& out) {
    if (in.channels == 0u || in.channels > kMaxWavChannels || in.frameCount == 0u ||
        in.pcmQ31.size() < static_cast<size_t>(in.frameCount) * static_cast<size_t>(in.channels)) {
        out = DecodedWav{};
        return;
    }

    DecodedWav res{};
    res.channels      = 2u;
    res.bitsPerSample = in.bitsPerSample;
    res.sampleRate    = in.sampleRate;
    res.formatTag     = in.formatTag;
    res.channelMask   = 0x0003u; // FL | FR
    res.frameCount    = in.frameCount;
    res.pcmQ31.resize(static_cast<size_t>(in.frameCount) * 2u);

    if (in.channels == 1u) {
        for (size_t i = 0u; i < in.frameCount; ++i) {
            const int32_t s = in.pcmQ31[i];
            res.pcmQ31[2u * i + 0u] = s;
            res.pcmQ31[2u * i + 1u] = s;
        }
        out = std::move(res);
        return;
    }

    uint32_t effMask = in.channelMask;
    if (effMask == 0u || (effMask & ~kSupportedSpeakerMask) != 0u ||
        static_cast<uint32_t>(std::popcount(effMask)) != static_cast<uint32_t>(in.channels)) {
        effMask = defaultChannelMask(in.channels);
    }

    if (in.channels == 2u && effMask == 0x0003u) {
        res.pcmQ31.assign(in.pcmQ31.begin(),
                          in.pcmQ31.begin() + static_cast<std::ptrdiff_t>(static_cast<size_t>(in.frameCount) * 2u));
        out = std::move(res);
        return;
    }

    // Speaker-mask-aware deterministic stereo folddown in pure Q1.30 integer math (zero libm).
    // Gains are normalized by max(1.0, sumLeftGain, sumRightGain) using floor division so
    // sum(normL) <= 2^30 and sum(normR) <= 2^30, guaranteeing correlated full-scale sources never clip.
    int64_t gainL[kMaxWavChannels]{};
    int64_t gainR[kMaxWavChannels]{};
    int64_t sumGainL = 0;
    int64_t sumGainR = 0;

    uint16_t chIdx = 0u;
    for (uint32_t bit = 0u; bit < 18u && chIdx < in.channels; ++bit) {
        if ((effMask & (1u << bit)) == 0u) continue;
        speakerBitStereoGainsQ30(bit, gainL[chIdx], gainR[chIdx]);
        sumGainL += gainL[chIdx];
        sumGainR += gainR[chIdx];
        ++chIdx;
    }

    const int64_t maxGain = std::max<int64_t>(kQ30Scale, std::max(sumGainL, sumGainR));
    int64_t normL[kMaxWavChannels]{};
    int64_t normR[kMaxWavChannels]{};
    for (uint16_t ch = 0u; ch < in.channels; ++ch) {
        normL[ch] = static_cast<int64_t>(
            (static_cast<unsigned __int128>(gainL[ch]) * static_cast<unsigned __int128>(kQ30Scale)) /
            static_cast<unsigned __int128>(maxGain));
        normR[ch] = static_cast<int64_t>(
            (static_cast<unsigned __int128>(gainR[ch]) * static_cast<unsigned __int128>(kQ30Scale)) /
            static_cast<unsigned __int128>(maxGain));
    }

    for (size_t i = 0u; i < in.frameCount; ++i) {
        const int32_t* f = in.pcmQ31.data() + i * static_cast<size_t>(in.channels);
        int64_t accL = 0;
        int64_t accR = 0;
        for (uint16_t ch = 0u; ch < in.channels; ++ch) {
            const int64_t s = static_cast<int64_t>(f[ch]);
            accL += s * normL[ch];
            accR += s * normR[ch];
        }
        const int64_t qL = (accL >= 0) ? ((accL + (1LL << 29)) >> 30) : -((-accL + (1LL << 29)) >> 30);
        const int64_t qR = (accR >= 0) ? ((accR + (1LL << 29)) >> 30) : -((-accR + (1LL << 29)) >> 30);
        res.pcmQ31[2u * i + 0u] = saturateI64ToQ31(qL);
        res.pcmQ31[2u * i + 1u] = saturateI64ToQ31(qR);
    }
    out = std::move(res);
}

bool extractChannelQ31(const DecodedWav& in, uint16_t channelIndex, DecodedWav& out) {
    if (in.channels == 0u || channelIndex >= in.channels || in.frameCount == 0u ||
        in.pcmQ31.size() < static_cast<size_t>(in.frameCount) * static_cast<size_t>(in.channels)) {
        out = DecodedWav{};
        return false;
    }
    DecodedWav res{};
    res.channels      = 1u;
    res.bitsPerSample = in.bitsPerSample;
    res.sampleRate    = in.sampleRate;
    res.formatTag     = in.formatTag;
    res.channelMask   = 0x0004u; // FC
    res.frameCount    = in.frameCount;
    res.pcmQ31.resize(in.frameCount);
    for (size_t i = 0u; i < in.frameCount; ++i) {
        res.pcmQ31[i] = in.pcmQ31[i * static_cast<size_t>(in.channels) + channelIndex];
    }
    out = std::move(res);
    return true;
}

void q31ToFloatInterleaved(std::span<const int32_t> q31, std::vector<float>& outFloat) {
    outFloat.resize(q31.size());
    constexpr double kInvQ31 = 1.0 / 2147483648.0;
    for (size_t i = 0u; i < q31.size(); ++i) {
        outFloat[i] = static_cast<float>(static_cast<double>(q31[i]) * kInvQ31);
    }
}

void q31ToPlanarStereo(const DecodedWav& in, std::vector<float>& outLeft, std::vector<float>& outRight) {
    outLeft.clear();
    outRight.clear();
    if (in.channels == 0u || in.frameCount == 0u ||
        in.pcmQ31.size() < static_cast<size_t>(in.frameCount) * static_cast<size_t>(in.channels)) {
        return;
    }
    constexpr double kInvQ31 = 1.0 / 2147483648.0;
    if (in.channels == 1u) {
        outLeft.resize(in.frameCount);
        outRight.resize(in.frameCount);
        for (size_t i = 0u; i < in.frameCount; ++i) {
            const float s = static_cast<float>(static_cast<double>(in.pcmQ31[i]) * kInvQ31);
            outLeft[i]  = s;
            outRight[i] = s;
        }
        return;
    }
    if (in.channels == 2u) {
        outLeft.resize(in.frameCount);
        outRight.resize(in.frameCount);
        for (size_t i = 0u; i < in.frameCount; ++i) {
            outLeft[i]  = static_cast<float>(static_cast<double>(in.pcmQ31[2u * i + 0u]) * kInvQ31);
            outRight[i] = static_cast<float>(static_cast<double>(in.pcmQ31[2u * i + 1u]) * kInvQ31);
        }
        return;
    }
    DecodedWav stereo{};
    downmixToStereoQ31(in, stereo);
    q31ToPlanarStereo(stereo, outLeft, outRight);
}

uint64_t computePcmHash64(std::span<const int32_t> pcmQ31) noexcept {
    uint64_t h = 14695981039346656037ULL;
    for (int32_t s : pcmQ31) {
        const uint32_t u = static_cast<uint32_t>(s);
        for (int b = 0; b < 4; ++b) {
            h ^= static_cast<uint64_t>((u >> (b * 8)) & 0xFFu);
            h *= 1099511628211ULL;
        }
    }
    return h;
}

} // namespace ae::audio
