#pragma once
// ae/audio/wav_loader.hpp — Zero-external-codec, zero-libm strict RIFF WAV decoder
// and deterministic Q2.30 48 kHz rational polyphase integer resampler.

#include <cstddef>
#include <cstdint>
#include <span>
#include <string>
#include <string_view>
#include <vector>

namespace ae::audio {

inline constexpr uint32_t kCanonicalSampleRateHz = 48000u;
inline constexpr uint16_t kMaxWavChannels        = 8u;
inline constexpr uint32_t kMinWavSampleRateHz    = 8000u;
inline constexpr uint32_t kMaxWavSampleRateHz    = 192000u;
inline constexpr uint32_t kDefaultMaxWavFrames   = 128u * 1024u * 1024u;
inline constexpr size_t   kDefaultMaxWavFileBytes = 512u * 1024u * 1024u;

enum class WavError : uint8_t {
    Ok                   = 0,
    WavTruncated         = 1,
    WavMalformedHeader   = 2,
    WavUnsupportedFormat = 3,
    WavNonFiniteSample   = 4,
    WavEmptyData         = 5,
    WavFileIoFailed      = 6,
};

[[nodiscard]] const char* wavErrorCode(WavError err) noexcept;

struct WavDecodeOptions {
    bool     downmixToStereo = false; // If true and channels > 2 (or mono -> stereo), deterministically outputs 2ch
    uint32_t maxFrames       = kDefaultMaxWavFrames;
    size_t   maxFileBytes    = kDefaultMaxWavFileBytes;
};

struct DecodedWav {
    uint16_t             channels      = 0u;
    uint16_t             bitsPerSample = 0u;
    uint32_t             sampleRate    = 0u;
    uint16_t             formatTag     = 0u; // 1 = PCM, 3 = IEEE float (resolved from 0xFFFE when extensible)
    uint32_t             channelMask   = 0u; // Speaker mask from WAVE_FORMAT_EXTENSIBLE or canonical layout default
    uint32_t             frameCount    = 0u;
    std::vector<int32_t> pcmQ31;             // Interleaved canonical deterministic Q1.31 signed PCM
};

// Zero-libm Q2.30 rational polyphase integer resampler targeting canonical 48,000 Hz.
// Exact rational L/M polyphase FIR for all standard rates (8000, 11025, 16000, 22050, 24000,
// 32000, 44100, 48000, 88200, 96000 Hz, and any Fs_in with reduced L <= 640);
// 256-phase linearly interpolated Q2.30 polyphase FIR fallback for arbitrary non-standard rates.
class PolyphaseResampler48k {
public:
    PolyphaseResampler48k() = default;
    explicit PolyphaseResampler48k(uint32_t inputSampleRate);
    PolyphaseResampler48k(const PolyphaseResampler48k&) = default;
    PolyphaseResampler48k& operator=(const PolyphaseResampler48k&) = default;
    PolyphaseResampler48k(PolyphaseResampler48k&& other) noexcept;
    PolyphaseResampler48k& operator=(PolyphaseResampler48k&& other) noexcept;

    bool init(uint32_t inputSampleRate);

    // Resamples interleaved Q1.31 PCM from inputSampleRate() to 48,000 Hz using pure int64_t MAC.
    // Safe when inPcmQ31 aliases outPcmQ31. Returns output frame count (0 on invalid input).
    size_t resampleQ31(const int32_t* inPcmQ31,
                       size_t inFrames,
                       uint16_t channels,
                       std::vector<int32_t>& outPcmQ31) const;

    [[nodiscard]] bool valid() const noexcept {
        return valid_ && numL_ > 0u && denM_ > 0u && taps_ > 0u && (passthrough_ || !coeffs_.empty());
    }
    [[nodiscard]] uint32_t inputSampleRate() const noexcept { return inputRate_; }
    [[nodiscard]] uint32_t outputSampleRate() const noexcept { return kCanonicalSampleRateHz; }
    [[nodiscard]] uint32_t numeratorL() const noexcept { return numL_; }
    [[nodiscard]] uint32_t denominatorM() const noexcept { return denM_; }
    [[nodiscard]] uint32_t tapCount() const noexcept { return taps_; }
    [[nodiscard]] uint32_t phaseCount() const noexcept { return phases_; }
    [[nodiscard]] bool     usesInterpolatedFallback() const noexcept { return interpolated_; }
    [[nodiscard]] uint64_t tableHash64() const noexcept;

private:
    bool                 valid_        = false;
    bool                 passthrough_  = false;
    bool                 interpolated_ = false;
    uint32_t             inputRate_    = 0u;
    uint32_t             numL_         = 1u;
    uint32_t             denM_         = 1u;
    uint32_t             taps_         = 32u;
    uint32_t             phases_       = 1u;
    std::vector<int32_t> coeffs_; // Flattened [row * taps_ + k] in Q2.30 (rows = phases_ or phases_+1)
};

// Strict fail-closed RIFF WAV decoder from memory span.
// Supports PCM 8u/16s/24s/32s, IEEE-754 32f (rejecting NaN/Inf), and WAVE_FORMAT_EXTENSIBLE (0xFFFE).
// Safely skips non-audio chunks (JUNK, LIST, bext, cue , smpl, etc.) with odd-byte pad alignment.
[[nodiscard]] WavError decodeWav(std::span<const uint8_t> bytes,
                                 DecodedWav& out,
                                 const WavDecodeOptions& opts = {},
                                 std::string* outDiag = nullptr);

// Strict fail-closed RIFF WAV decoder from file path.
[[nodiscard]] WavError loadWavFile(std::string_view filePath,
                                   DecodedWav& out,
                                   const WavDecodeOptions& opts = {},
                                   std::string* outDiag = nullptr);

// Deterministic zero-libm resampling of a decoded WAV to canonical 48,000 Hz Q1.31 PCM.
[[nodiscard]] WavError resampleTo48kQ31(const DecodedWav& in,
                                        DecodedWav& out,
                                        std::string* outDiag = nullptr);

// Decode + resample directly to canonical 48,000 Hz Q1.31 PCM.
[[nodiscard]] WavError loadWav48k(std::span<const uint8_t> bytes,
                                  DecodedWav& out,
                                  const WavDecodeOptions& opts = {},
                                  std::string* outDiag = nullptr);

[[nodiscard]] WavError loadWavFile48k(std::string_view filePath,
                                      DecodedWav& out,
                                      const WavDecodeOptions& opts = {},
                                      std::string* outDiag = nullptr);

// Deterministic downmix/channel-extraction helpers (pure integer Q1.31 arithmetic, zero libm).
void downmixToStereoQ31(const DecodedWav& in, DecodedWav& out);
bool extractChannelQ31(const DecodedWav& in, uint16_t channelIndex, DecodedWav& out);

// Deterministic conversion from canonical Q1.31 PCM to normalized [-1, 1] float samples.
void q31ToFloatInterleaved(std::span<const int32_t> q31, std::vector<float>& outFloat);
void q31ToPlanarStereo(const DecodedWav& in, std::vector<float>& outLeft, std::vector<float>& outRight);

// Deterministic 64-bit FNV-1a hash of Q1.31 PCM samples (little-endian byte order, cross-ISA identical).
[[nodiscard]] uint64_t computePcmHash64(std::span<const int32_t> pcmQ31) noexcept;

} // namespace ae::audio
