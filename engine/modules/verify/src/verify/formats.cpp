// src/verify/formats.cpp — Binary format I/O & machine inspection:
//   - .aei1 input tape (single-fd read, SHA-256 integrity)
//   - .aeraw & standard PNG via libpng (RGB/RGBA/GRAY/PALETTE/16-bit/DEFLATE/color-space/alpha)
//   - .wav (16/24/32f) & .f32 pre-write PCM with same-run provenance & signal quantization correlation
//   - .aemesh & standard glTF 2.0 / .glb via MIT fastgltf (position-welded manifold, signed volume, skinning)
//   - HUD layout overlap & WCAG 2.1 contrast

#include "ae/verify.hpp"
#include "ae/core/det_math.hpp"
#include "ae/fd_io.hpp"
#include "ae/sha256.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <csetjmp>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <limits>
#include <map>
#include <set>
#include <sstream>
#include <stdexcept>
#include <tuple>
#include <unordered_map>
#include <unordered_set>

#include <png.h>
#include <fastgltf/core.hpp>
#include <fastgltf/tools.hpp>
#include <fastgltf/types.hpp>

namespace ae {
namespace fs = std::filesystem;

namespace {

// Pure IEEE-754 exact-rounded deterministic double sqrt seeded by ae::core::det_sqrt (zero libm calls).
inline double detSqrtF64(double x) noexcept {
    uint64_t bits = 0u;
    std::memcpy(&bits, &x, sizeof(bits));
    const uint64_t abs_bits = bits & 0x7FFFFFFFFFFFFFFFULL;
    if (abs_bits > 0x7FF0000000000000ULL) {
        const uint64_t qnan = 0x7FF8000000000000ULL;
        double out = 0.0;
        std::memcpy(&out, &qnan, sizeof(out));
        return out;
    }
    if ((bits & 0x8000000000000000ULL) != 0u || abs_bits == 0u) return 0.0;
    if (abs_bits == 0x7FF0000000000000ULL) return x;
    int64_t exp = static_cast<int64_t>((bits >> 52u) & 0x7FFULL) - 1023;
    if (exp == -1023) {
        x *= 18014398509481984.0;
        std::memcpy(&bits, &x, sizeof(bits));
        exp = static_cast<int64_t>((bits >> 52u) & 0x7FFULL) - 1023 - 54;
    }
    uint64_t mant = (bits & 0x000FFFFFFFFFFFFFULL) | 0x0010000000000000ULL;
    if ((exp & 1LL) != 0LL) {
        mant <<= 1u;
        exp -= 1LL;
    }
    const int64_t half_exp = exp >> 1u;
    const double m_norm = static_cast<double>(mant) * (1.0 / 4503599627370496.0);
    double y = static_cast<double>(ae::core::det_sqrt(static_cast<float>(m_norm)));
    y = 0.5 * (y + (m_norm / y));
    y = 0.5 * (y + (m_norm / y));
    const double scaled = y * 9007199254740992.0;
    uint64_t s = (scaled < 9007199254740992.0)
        ? 9007199254740992ULL
        : ((scaled >= 18014398509481984.0) ? 18014398509481983ULL : static_cast<uint64_t>(scaled));
    const unsigned __int128 n128 = static_cast<unsigned __int128>(mant) << 54u;
    while (static_cast<unsigned __int128>(s) * static_cast<unsigned __int128>(s) > n128) --s;
    while (static_cast<unsigned __int128>(s + 1ULL) * static_cast<unsigned __int128>(s + 1ULL) <= n128) ++s;
    const uint64_t q = (s >> 1u) + (s & 1ULL);
    const uint64_t out_bits = (static_cast<uint64_t>(half_exp + 1023) << 52u) | (q & 0x000FFFFFFFFFFFFFULL);
    double out = 0.0;
    std::memcpy(&out, &out_bits, sizeof(out));
    return out;
}

void writeBytesChecked(const std::string& path, const void* data, size_t len, const char* what) {
    fs::path dst(path);
    fs::path tmp = dst;
    tmp += ".tmp";
    {
        std::ofstream f(tmp, std::ios::binary | std::ios::trunc);
        if (!f) {
            throw std::runtime_error(std::string("Cannot open ") + what + " for write: " + path);
        }
        if (len > 0u) {
            f.write(reinterpret_cast<const char*>(data), static_cast<std::streamsize>(len));
        }
        f.flush();
        if (!f) {
            f.close();
            std::error_code rm_ec;
            fs::remove(tmp, rm_ec);
            throw std::runtime_error(std::string("Failed writing ") + what + ": " + path);
        }
        f.close();
        if (f.fail()) {
            std::error_code rm_ec;
            fs::remove(tmp, rm_ec);
            throw std::runtime_error(std::string("Failed closing ") + what + ": " + path);
        }
    }
    std::error_code ren_ec;
    fs::rename(tmp, dst, ren_ec);
    if (ren_ec) {
        std::error_code rm_ec;
        fs::remove(tmp, rm_ec);
        throw std::runtime_error(std::string("Failed finalizing ") + what + ": " + path +
                                 " (" + ren_ec.message() + ")");
    }
}

inline uint32_t readU32LE(const uint8_t* p) {
    return uint32_t(p[0]) | (uint32_t(p[1]) << 8) | (uint32_t(p[2]) << 16) | (uint32_t(p[3]) << 24);
}
inline uint16_t readU16LE(const uint8_t* p) {
    return uint16_t(p[0]) | uint16_t(uint16_t(p[1]) << 8);
}
inline void writeU32BE(std::vector<uint8_t>& out, uint32_t v) {
    out.push_back(static_cast<uint8_t>((v >> 24) & 0xFFu));
    out.push_back(static_cast<uint8_t>((v >> 16) & 0xFFu));
    out.push_back(static_cast<uint8_t>((v >> 8) & 0xFFu));
    out.push_back(static_cast<uint8_t>(v & 0xFFu));
}

uint32_t crc32Update(uint32_t crc, const uint8_t* data, size_t len) {
    static std::array<uint32_t, 256> table = [] {
        std::array<uint32_t, 256> t{};
        for (uint32_t i = 0; i < 256; ++i) {
            uint32_t c = i;
            for (int j = 0; j < 8; ++j) c = (c & 1u) ? (0xEDB88320u ^ (c >> 1)) : (c >> 1);
            t[i] = c;
        }
        return t;
    }();
    crc = ~crc;
    for (size_t i = 0; i < len; ++i) crc = table[(crc ^ data[i]) & 0xFFu] ^ (crc >> 8);
    return ~crc;
}

uint32_t adler32(const uint8_t* data, size_t len) {
    uint32_t a = 1, b = 0;
    constexpr uint32_t kMod = 65521u;
    for (size_t i = 0; i < len; ++i) {
        a = (a + data[i]) % kMod;
        b = (b + a) % kMod;
    }
    return (b << 16) | a;
}

void appendPngChunk(std::vector<uint8_t>& out, const char type[4], const uint8_t* data, size_t len) {
    writeU32BE(out, static_cast<uint32_t>(len));
    size_t type_pos = out.size();
    out.insert(out.end(), type, type + 4);
    if (len > 0) out.insert(out.end(), data, data + len);
    uint32_t crc = crc32Update(0, out.data() + type_pos, 4 + len);
    writeU32BE(out, crc);
}

// ITU-R BS.1770-4 Biquad filter (Direct Form II transposed)
struct Biquad {
    double b0 = 1, b1 = 0, b2 = 0, a1 = 0, a2 = 0;
    double z1 = 0, z2 = 0;
    double process(double x) {
        double y = b0 * x + z1;
        z1 = b1 * x - a1 * y + z2;
        z2 = b2 * x - a2 * y;
        return y;
    }
};

struct KWeightFilter {
    Biquad shelf{1.53512485958697, -2.69169618940638, 1.19839281085285,
                 -1.69065929318241, 0.73248077421585};
    Biquad highpass{1.0, -2.0, 1.0, -1.99004745483398, 0.99007225036621};
    double process(double x) { return highpass.process(shelf.process(x)); }
};

// Pure IEEE-754 deterministic ln, log10, exp (zero libm calls, < 1e-13 relative error).
static double detLnF64(double x) noexcept {
    if (!(x > 0.0) || !std::isfinite(x)) return -1e300;
    uint64_t bits = 0u;
    std::memcpy(&bits, &x, sizeof(bits));
    int exp2 = static_cast<int>((bits >> 52u) & 0x7FFu) - 1023;
    bits = (bits & 0x000FFFFFFFFFFFFFULL) | (1023ULL << 52u);
    double m = 1.0;
    std::memcpy(&m, &bits, sizeof(m));
    if (m > 1.4142135623730950488) {
        m *= 0.5;
        ++exp2;
    }
    const double u  = (m - 1.0) / (m + 1.0);
    const double u2 = u * u;
    double term = u;
    double sum  = u;
    for (int k = 3; k <= 15; k += 2) {
        term *= u2;
        sum  += term / static_cast<double>(k);
    }
    constexpr double kLn2 = 0.693147180559945309417232121458176568;
    return 2.0 * sum + static_cast<double>(exp2) * kLn2;
}

static double detLog10F64(double x) noexcept {
    constexpr double kInvLn10 = 0.434294481903251827651128918916605082;
    return detLnF64(x) * kInvLn10;
}

static double detExpF64(double x) noexcept {
    constexpr double kLn2    = 0.693147180559945309417232121458176568;
    constexpr double kInvLn2 = 1.442695040888963407359924681001892137;
    if (x < -700.0) return 0.0;
    if (x > 700.0)  return 1e300;
    const int k = static_cast<int>(std::floor(x * kInvLn2 + 0.5));
    const double r = x - static_cast<double>(k) * kLn2;
    double sum = 1.0;
    double term = 1.0;
    for (int n = 1; n <= 16; ++n) {
        term *= r / static_cast<double>(n);
        sum += term;
    }
    const uint64_t pow2_bits = static_cast<uint64_t>(k + 1023) << 52u;
    double pow2 = 1.0;
    std::memcpy(&pow2, &pow2_bits, sizeof(pow2));
    return sum * pow2;
}

double computeTruePeakLinear(const std::vector<float>& interleaved, uint32_t channels) {
    if (interleaved.empty() || channels == 0) return 0.0;
    const size_t frames = interleaved.size() / channels;
    constexpr int kHalf = 6;
    constexpr double kPi = 3.14159265358979323846;

    double kernels[3][2 * kHalf];

    for (int p = 0; p < 3; ++p) {
        double frac = 0.25 * (p + 1);
        double sum = 0.0;
        for (int k = -kHalf + 1; k <= kHalf; ++k) {
            double x = static_cast<double>(k) - frac;
            double sinc = (std::abs(x) < 1e-12) ? 1.0
                : static_cast<double>(ae::core::det_sin(static_cast<float>(kPi * x))) / (kPi * x);
            double w = 0.5 * (1.0 + static_cast<double>(ae::core::det_cos(
                static_cast<float>(kPi * x / static_cast<double>(kHalf)))));
            kernels[p][k + kHalf - 1] = sinc * w;
            sum += sinc * w;
        }
        for (int i = 0; i < 2 * kHalf; ++i) kernels[p][i] /= sum;
    }

    double peak = 0.0;
    for (uint32_t ch = 0; ch < channels; ++ch) {
        for (size_t i = 0; i < frames; ++i) {
            double s0 = std::abs(static_cast<double>(interleaved[i * channels + ch]));
            if (s0 > peak) peak = s0;
            for (int p = 0; p < 3; ++p) {
                double acc = 0.0;
                for (int k = -kHalf + 1; k <= kHalf; ++k) {
                    int64_t idx = static_cast<int64_t>(i) + k;
                    if (idx >= 0 && idx < static_cast<int64_t>(frames)) {
                        acc += static_cast<double>(interleaved[static_cast<size_t>(idx) * channels + ch]) *
                               kernels[p][k + kHalf - 1];
                    }
                }
                double a = std::abs(acc);
                if (a > peak) peak = a;
            }
        }
    }
    return peak;
}

double computeLufsIntegrated(const std::vector<float>& interleaved, uint32_t sample_hz, uint32_t channels) {
    if (interleaved.empty() || channels == 0 || sample_hz == 0) return -120.0;
    const size_t frames = interleaved.size() / channels;
    if (frames == 0) return -120.0;
    std::vector<KWeightFilter> filters(channels);
    std::vector<double> filtered(frames * channels, 0.0);
    for (size_t i = 0; i < frames; ++i) {
        for (uint32_t ch = 0; ch < channels; ++ch) {
            filtered[i * channels + ch] = filters[ch].process(static_cast<double>(interleaved[i * channels + ch]));
        }
    }

    const size_t win = std::max<size_t>(1, (size_t(sample_hz) * 400u) / 1000u);
    const size_t hop = std::max<size_t>(1, (size_t(sample_hz) * 100u) / 1000u);
    std::vector<double> block_energies;

    if (frames < win) {
        double sum_sq = 0.0;
        for (size_t i = 0; i < frames; ++i) {
            for (uint32_t ch = 0; ch < channels; ++ch) {
                double v = filtered[i * channels + ch];
                sum_sq += v * v;
            }
        }
        double mean_e = sum_sq / static_cast<double>(frames);
        if (mean_e <= 1e-12) return -120.0;
        return -0.691 + 10.0 * detLog10F64(mean_e);
    }

    for (size_t start = 0; start + win <= frames; start += hop) {
        double sum_sq = 0.0;
        for (size_t i = start; i < start + win; ++i) {
            for (uint32_t ch = 0; ch < channels; ++ch) {
                double v = filtered[i * channels + ch];
                sum_sq += v * v;
            }
        }
        double z = sum_sq / static_cast<double>(win);
        double l_j = (z > 1e-12) ? (-0.691 + 10.0 * detLog10F64(z)) : -120.0;
        if (l_j > -70.0) block_energies.push_back(z);
    }
    if (block_energies.empty()) return -120.0;

    double avg_abs = 0.0;
    for (double z : block_energies) avg_abs += z;
    avg_abs /= static_cast<double>(block_energies.size());
    double rel_thresh = -0.691 + 10.0 * detLog10F64(avg_abs) - 10.0;

    double avg_rel = 0.0;
    size_t count = 0;
    for (double z : block_energies) {
        double l_j = -0.691 + 10.0 * detLog10F64(z);
        if (l_j > rel_thresh) {
            avg_rel += z;
            ++count;
        }
    }
    if (count == 0) return -120.0;
    avg_rel /= static_cast<double>(count);
    return -0.691 + 10.0 * detLog10F64(avg_rel);
}

struct PngMemReader {
    const uint8_t* data = nullptr;
    size_t len = 0;
    size_t pos = 0;
    std::string error_msg;
};

void pngReadFromMemory(png_structp png_ptr, png_bytep dst, png_size_t count) {
    auto* r = static_cast<PngMemReader*>(png_get_io_ptr(png_ptr));
    if (!r || r->pos + count > r->len) {
        png_error(png_ptr, "Truncated PNG byte stream");
        return;
    }
    std::memcpy(dst, r->data + r->pos, count);
    r->pos += count;
}

void pngErrorHandler(png_structp png_ptr, png_const_charp msg) {
    auto* r = static_cast<PngMemReader*>(png_get_error_ptr(png_ptr));
    if (r) r->error_msg = msg ? std::string(msg) : "libpng decode error";
    longjmp(png_jmpbuf(png_ptr), 1);
}

void pngWarningHandler(png_structp, png_const_charp) {
    // Suppress non-fatal libpng stderr warnings so JSON stdout/stderr remains clean
}

struct PosKey {
    int64_t x, y, z;
    bool operator==(const PosKey& o) const { return x == o.x && y == o.y && z == o.z; }
};
struct PosKeyHash {
    size_t operator()(const PosKey& k) const noexcept {
        uint64_t h = 14695981039346656037ULL;
        auto mix = [&](uint64_t v) { h ^= v; h *= 1099511628211ULL; };
        mix(static_cast<uint64_t>(k.x));
        mix(static_cast<uint64_t>(k.y));
        mix(static_cast<uint64_t>(k.z));
        return static_cast<size_t>(h);
    }
};

PosKey quantizePos(double x, double y, double z) {
    // 1 micrometer welding key preserves watertight topology across GLB UV seam splits
    return PosKey{
        static_cast<int64_t>(std::llround(x * 1e6)),
        static_cast<int64_t>(std::llround(y * 1e6)),
        static_cast<int64_t>(std::llround(z * 1e6))
    };
}

} // namespace

// =========================================================================
// Input Tape (.aei1)
// =========================================================================
void writeInputTape(const std::string& path, uint64_t seed, uint32_t tick_hz,
                    const std::string& game_id, const std::vector<AeInputFrame>& inputs) {
    if (game_id.size() > sizeof(AeInputTapeHeader::game_id) - 1u) {
        throw std::runtime_error("AEI1 game_id exceeds header capacity: " + game_id);
    }
    if (inputs.size() > std::numeric_limits<uint32_t>::max()) {
        throw std::runtime_error("AEI1 tick_count exceeds uint32_t capacity");
    }
    AeInputTapeHeader hdr{};
    std::memcpy(hdr.magic, "AEI1", 4);
    hdr.version = 1;
    hdr.seed = seed;
    hdr.tick_count = static_cast<uint32_t>(inputs.size());
    hdr.tick_hz = tick_hz;
    hdr.layout_hash = ae_abi_compute_layout_hash();
    std::memcpy(hdr.game_id, game_id.data(), game_id.size());
    auto digest = Sha256::bytes(inputs.data(), inputs.size() * sizeof(AeInputFrame));
    std::memcpy(hdr.inputs_sha256, digest.data(), 32);

    const size_t payload_bytes = inputs.size() * sizeof(AeInputFrame);
    std::vector<uint8_t> raw(sizeof(hdr) + payload_bytes);
    std::memcpy(raw.data(), &hdr, sizeof(hdr));
    if (payload_bytes > 0u) {
        std::memcpy(raw.data() + sizeof(hdr), inputs.data(), payload_bytes);
    }
    writeBytesChecked(path, raw.data(), raw.size(), "AEI1 tape");
}

void readInputTapeFromBytes(const uint8_t* data, size_t len, const std::string& label,
                            AeInputTapeHeader& out_header, std::vector<AeInputFrame>& out_inputs) {
    if (!data || len < sizeof(AeInputTapeHeader)) {
        throw std::runtime_error("Truncated AEI1 tape header: " + label);
    }
    std::memcpy(&out_header, data, sizeof(AeInputTapeHeader));
    if (std::memcmp(out_header.magic, "AEI1", 4) != 0 || out_header.version != 1) {
        throw std::runtime_error("Invalid AEI1 tape header: " + label);
    }
    if (out_header.layout_hash != ae_abi_compute_layout_hash()) {
        throw std::runtime_error("AEI1 tape ABI layout_hash mismatch: " + label);
    }
    const size_t payload_bytes = static_cast<size_t>(out_header.tick_count) * sizeof(AeInputFrame);
    if (sizeof(AeInputTapeHeader) + payload_bytes != len) {
        throw std::runtime_error("AEI1 tape size mismatch (expected " +
                                 std::to_string(sizeof(AeInputTapeHeader) + payload_bytes) +
                                 " B, got " + std::to_string(len) + " B): " + label);
    }
    out_inputs.resize(out_header.tick_count);
    if (payload_bytes > 0) {
        std::memcpy(out_inputs.data(), data + sizeof(AeInputTapeHeader), payload_bytes);
    }
    auto digest = Sha256::bytes(out_inputs.data(), payload_bytes);
    if (std::memcmp(digest.data(), out_header.inputs_sha256, 32) != 0) {
        throw std::runtime_error("AEI1 tape inputs_sha256 mismatch (tampered): " + label);
    }
}

void readInputTape(const std::string& path, AeInputTapeHeader& out_header, std::vector<AeInputFrame>& out_inputs) {
    CheckedFile cf = readRegularFileOnce(path, false);
    readInputTapeFromBytes(cf.bytes.data(), cf.bytes.size(), path, out_header, out_inputs);
}

std::vector<uint8_t> serializeInputTapeV3(uint64_t seed, uint32_t tick_hz,
                                          const std::string& game_id,
                                          uint64_t config_xxh3_64, uint64_t data_pack_xxh3_64,
                                          uint32_t speed_num, uint32_t speed_den,
                                          uint32_t tick_count,
                                          const std::vector<AeInputEventV3>& events,
                                          const std::vector<uint8_t>& payload_bytes) {
    if (game_id.size() > kMaxGameIdBytes) {
        throw std::runtime_error("AEI3 game_id exceeds " + std::to_string(kMaxGameIdBytes) + " bytes: " + game_id);
    }
    if (speed_den == 0u) {
        throw std::runtime_error("AEI3 speed_den must be > 0");
    }
    if (events.size() > std::numeric_limits<uint32_t>::max()) {
        throw std::runtime_error("AEI3 event_count exceeds uint32_t capacity");
    }
    if (payload_bytes.size() > std::numeric_limits<uint32_t>::max()) {
        throw std::runtime_error("AEI3 payload_bytes exceeds uint32_t capacity");
    }
    for (size_t i = 0; i < events.size(); ++i) {
        const uint64_t off = static_cast<uint64_t>(events[i].payload_offset);
        const uint64_t len = static_cast<uint64_t>(events[i].payload_len);
        if (len > 0u && off + len > static_cast<uint64_t>(payload_bytes.size())) {
            throw std::runtime_error("AEI3 event[" + std::to_string(i) + "] payload span [" +
                                     std::to_string(off) + ".." + std::to_string(off + len) +
                                     ") exceeds payload_bytes size " + std::to_string(payload_bytes.size()));
        }
    }

    AeInputTapeHeaderV3 hdr{};
    std::memcpy(hdr.magic, AE_INPUT_TAPE_V3_MAGIC, 8);
    hdr.version           = AE_INPUT_TAPE_V3_VERSION;
    hdr.tick_hz           = tick_hz;
    hdr.seed              = seed;
    hdr.layout_hash       = ae_abi_v3_compute_layout_hash();
    hdr.config_xxh3_64    = config_xxh3_64;
    hdr.data_pack_xxh3_64 = data_pack_xxh3_64;
    hdr.tick_count        = tick_count;
    hdr.event_count       = static_cast<uint32_t>(events.size());
    hdr.payload_bytes     = static_cast<uint32_t>(payload_bytes.size());
    hdr.speed_num         = speed_num;
    hdr.speed_den         = speed_den;
    std::memcpy(hdr.game_id, game_id.data(), game_id.size());

    Sha256 h;
    if (!events.empty()) h.update(events.data(), events.size() * sizeof(AeInputEventV3));
    if (!payload_bytes.empty()) h.update(payload_bytes.data(), payload_bytes.size());
    auto digest = h.finalBytes();
    std::memcpy(hdr.events_sha256, digest.data(), 32);

    const size_t ev_bytes = events.size() * sizeof(AeInputEventV3);
    const size_t total = sizeof(hdr) + ev_bytes + payload_bytes.size();
    std::vector<uint8_t> raw(total);
    std::memcpy(raw.data(), &hdr, sizeof(hdr));
    if (ev_bytes > 0u) {
        std::memcpy(raw.data() + sizeof(hdr), events.data(), ev_bytes);
    }
    if (!payload_bytes.empty()) {
        std::memcpy(raw.data() + sizeof(hdr) + ev_bytes, payload_bytes.data(), payload_bytes.size());
    }
    return raw;
}

void writeInputTapeV3(const std::string& path,
                      uint64_t seed, uint32_t tick_hz,
                      const std::string& game_id,
                      uint64_t config_xxh3_64, uint64_t data_pack_xxh3_64,
                      uint32_t speed_num, uint32_t speed_den,
                      uint32_t tick_count,
                      const std::vector<AeInputEventV3>& events,
                      const std::vector<uint8_t>& payload_bytes) {
    const std::vector<uint8_t> raw = serializeInputTapeV3(
        seed, tick_hz, game_id, config_xxh3_64, data_pack_xxh3_64,
        speed_num, speed_den, tick_count, events, payload_bytes);
    writeBytesChecked(path, raw.data(), raw.size(), "AEI3 tape");
}

void readInputTapeV3FromBytes(const uint8_t* data, size_t len, const std::string& label,
                              InputTapeV3Data& out_data) {
    out_data = InputTapeV3Data{};
    if (!data || len < sizeof(AeInputTapeHeaderV3)) {
        throw std::runtime_error("TAPE_CUT: Truncated AEI3 tape header: " + label);
    }
    std::memcpy(&out_data.header, data, sizeof(AeInputTapeHeaderV3));
    if (std::memcmp(out_data.header.magic, AE_INPUT_TAPE_V3_MAGIC, 8) != 0) {
        throw std::runtime_error("TAPE_NOT: Invalid AEI3 tape magic: " + label);
    }
    if (out_data.header.version != AE_INPUT_TAPE_V3_VERSION) {
        throw std::runtime_error("ABI_VERSION_MISMATCH: Unsupported AEI3 tape version: " + label);
    }
    if (out_data.header.layout_hash != ae_abi_v3_compute_layout_hash()) {
        throw std::runtime_error("ABI_VERSION_MISMATCH: AEI3 tape ABI v3 layout_hash mismatch: " + label);
    }
    const size_t ev_bytes = static_cast<size_t>(out_data.header.event_count) * sizeof(AeInputEventV3);
    const size_t pl_bytes = static_cast<size_t>(out_data.header.payload_bytes);
    const size_t expected = sizeof(AeInputTapeHeaderV3) + ev_bytes + pl_bytes;
    if (expected != len) {
        throw std::runtime_error("TAPE_DAMAGED: AEI3 tape size mismatch: " + label);
    }
    out_data.events.resize(out_data.header.event_count);
    if (ev_bytes > 0u) {
        std::memcpy(out_data.events.data(), data + sizeof(AeInputTapeHeaderV3), ev_bytes);
    }
    out_data.payload_bytes.resize(pl_bytes);
    if (pl_bytes > 0u) {
        std::memcpy(out_data.payload_bytes.data(), data + sizeof(AeInputTapeHeaderV3) + ev_bytes, pl_bytes);
    }
    Sha256 h;
    if (ev_bytes > 0u) h.update(out_data.events.data(), ev_bytes);
    if (pl_bytes > 0u) h.update(out_data.payload_bytes.data(), pl_bytes);
    auto digest = h.finalBytes();
    if (std::memcmp(digest.data(), out_data.header.events_sha256, 32) != 0) {
        throw std::runtime_error("TAPE_TAMPERED: AEI3 tape events_sha256 mismatch (tampered): " + label);
    }
    out_data.is_legacy_v1 = false;
}

void readInputTapeV3(const std::string& path, InputTapeV3Data& out_data) {
    CheckedFile cf = readRegularFileOnce(path, false);
    readInputTapeV3FromBytes(cf.bytes.data(), cf.bytes.size(), path, out_data);
}

void readAnyInputTapeFromBytes(const uint8_t* data, size_t len, const std::string& label,
                               InputTapeV3Data& out_data) {
    if (data && len >= 8 && std::memcmp(data, AE_INPUT_TAPE_V3_MAGIC, 8) == 0) {
        readInputTapeV3FromBytes(data, len, label, out_data);
        return;
    }
    AeInputTapeHeader h1{};
    std::vector<AeInputFrame> v1_inputs;
    readInputTapeFromBytes(data, len, label, h1, v1_inputs);
    out_data = InputTapeV3Data{};
    std::memcpy(out_data.header.magic, AE_INPUT_TAPE_V3_MAGIC, 8);
    out_data.header.version     = AE_INPUT_TAPE_V3_VERSION;
    out_data.header.tick_hz     = h1.tick_hz;
    out_data.header.seed        = h1.seed;
    out_data.header.layout_hash = ae_abi_v3_compute_layout_hash();
    out_data.header.tick_count  = h1.tick_count;
    out_data.header.event_count = static_cast<uint32_t>(v1_inputs.size());
    out_data.header.speed_num   = 1u;
    out_data.header.speed_den   = 1u;
    std::snprintf(out_data.header.game_id, sizeof(out_data.header.game_id), "%.*s",
                  static_cast<int>(sizeof(out_data.header.game_id) - 1), h1.game_id);
    out_data.events.reserve(v1_inputs.size());
    for (size_t i = 0; i < v1_inputs.size(); ++i) {
        AeInputEventV3 ev{};
        ev.tick       = v1_inputs[i].tick;
        ev.command_id = static_cast<uint32_t>(i + 1u);
        ev.action     = v1_inputs[i].action_arg;
        ev.flags      = v1_inputs[i].buttons;
        ev.v[0]       = v1_inputs[i].move_x;
        ev.v[1]       = v1_inputs[i].move_z;
        ev.v[2]       = v1_inputs[i].cursor_x;
        ev.v[3]       = v1_inputs[i].cursor_y;
        out_data.events.push_back(ev);
    }
    out_data.is_legacy_v1 = true;
}

void readAnyInputTape(const std::string& path, InputTapeV3Data& out_data) {
    CheckedFile cf = readRegularFileOnce(path, false);
    readAnyInputTapeFromBytes(cf.bytes.data(), cf.bytes.size(), path, out_data);
}

// =========================================================================
// Frame I/O (.aeraw & standard libpng .png) and Inspection
// =========================================================================
struct AerawHeader {
    char     magic[8]; // "AERAW001"
    uint32_t width;
    uint32_t height;
    uint32_t flags;    // bit0=has_depth, bit1=has_ids
    uint32_t nan_pixels;
    uint32_t inf_pixels;
    uint32_t _pad0;
};
static_assert(sizeof(AerawHeader) == 32);

void writeAeraw(const std::string& path, const FrameImage& img) {
    if (img.width == 0u || img.height == 0u || img.width > 16384u || img.height > 16384u) {
        throw std::runtime_error("AERAW dimensions out of allowed range (1..16384)");
    }
    const size_t npix = static_cast<size_t>(img.width) * static_cast<size_t>(img.height);
    if (img.rgb.size() != npix * 3u) {
        throw std::runtime_error("AERAW rgb buffer size mismatch");
    }
    if (!img.depth.empty() && img.depth.size() != npix) {
        throw std::runtime_error("AERAW depth plane size mismatch");
    }
    if (!img.ids.empty() && img.ids.size() != npix) {
        throw std::runtime_error("AERAW object-id plane size mismatch");
    }
    AerawHeader hdr{};
    std::memcpy(hdr.magic, "AERAW001", 8);
    hdr.width = img.width;
    hdr.height = img.height;
    hdr.flags = (!img.depth.empty() ? 1u : 0u) | (!img.ids.empty() ? 2u : 0u);
    hdr.nan_pixels = img.nan_pixels;
    hdr.inf_pixels = img.inf_pixels;

    const size_t depth_bytes = img.depth.size() * sizeof(float);
    const size_t id_bytes    = img.ids.size() * sizeof(uint16_t);
    std::vector<uint8_t> raw(sizeof(hdr) + img.rgb.size() + depth_bytes + id_bytes);
    size_t pos = 0;
    std::memcpy(raw.data() + pos, &hdr, sizeof(hdr)); pos += sizeof(hdr);
    std::memcpy(raw.data() + pos, img.rgb.data(), img.rgb.size()); pos += img.rgb.size();
    if (depth_bytes > 0u) {
        std::memcpy(raw.data() + pos, img.depth.data(), depth_bytes); pos += depth_bytes;
    }
    if (id_bytes > 0u) {
        std::memcpy(raw.data() + pos, img.ids.data(), id_bytes); pos += id_bytes;
    }
    writeBytesChecked(path, raw.data(), raw.size(), "AERAW frame");
}

FrameImage readAerawFromBytes(const uint8_t* data, size_t len, const std::string& label) {
    if (!data || len < sizeof(AerawHeader)) {
        throw std::runtime_error("Truncated AERAW header: " + label);
    }
    AerawHeader hdr{};
    std::memcpy(&hdr, data, sizeof(hdr));
    if (std::memcmp(hdr.magic, "AERAW001", 8) != 0 || hdr.width == 0 || hdr.height == 0 ||
        hdr.width > 16384u || hdr.height > 16384u) {
        throw std::runtime_error("Invalid AERAW header: " + label);
    }
    FrameImage img;
    img.format = "aeraw";
    img.color_type = "RGB";
    img.color_space = "sRGB_assumed";
    img.channels = 3;
    img.bit_depth = 8;
    img.has_alpha = false;
    img.width = hdr.width;
    img.height = hdr.height;
    img.nan_pixels = hdr.nan_pixels;
    img.inf_pixels = hdr.inf_pixels;

    const size_t npix = size_t(img.width) * img.height;
    size_t pos = sizeof(AerawHeader);
    if (pos + npix * 3 > len) throw std::runtime_error("Truncated AERAW RGB payload: " + label);
    img.rgb.assign(data + pos, data + pos + npix * 3);
    pos += npix * 3;
    if (hdr.flags & 1u) {
        if (pos + npix * sizeof(float) > len) throw std::runtime_error("Truncated AERAW depth payload: " + label);
        img.depth.resize(npix);
        std::memcpy(img.depth.data(), data + pos, npix * sizeof(float));
        pos += npix * sizeof(float);
    }
    if (hdr.flags & 2u) {
        if (pos + npix * sizeof(uint16_t) > len) throw std::runtime_error("Truncated AERAW IDs payload: " + label);
        img.ids.resize(npix);
        std::memcpy(img.ids.data(), data + pos, npix * sizeof(uint16_t));
        pos += npix * sizeof(uint16_t);
    }
    return img;
}

FrameImage readAeraw(const std::string& path) {
    CheckedFile cf = readRegularFileOnce(path, false);
    return readAerawFromBytes(cf.bytes.data(), cf.bytes.size(), path);
}

void writePngRgb24(const std::string& path, uint32_t w, uint32_t h, const uint8_t* rgb) {
    std::vector<uint8_t> raw;
    const size_t row_bytes = size_t(w) * 3;
    raw.reserve(h * (1 + row_bytes));
    for (uint32_t y = 0; y < h; ++y) {
        raw.push_back(0);
        const uint8_t* row = rgb + size_t(y) * row_bytes;
        raw.insert(raw.end(), row, row + row_bytes);
    }

    std::vector<uint8_t> zstream;
    zstream.push_back(0x78);
    zstream.push_back(0x01);
    size_t pos = 0;
    while (pos < raw.size()) {
        size_t chunk = std::min<size_t>(65535, raw.size() - pos);
        bool last = (pos + chunk == raw.size());
        zstream.push_back(last ? 0x01 : 0x00);
        uint16_t len = static_cast<uint16_t>(chunk);
        uint16_t nlen = static_cast<uint16_t>(~len);
        zstream.push_back(static_cast<uint8_t>(len & 0xFFu));
        zstream.push_back(static_cast<uint8_t>((len >> 8) & 0xFFu));
        zstream.push_back(static_cast<uint8_t>(nlen & 0xFFu));
        zstream.push_back(static_cast<uint8_t>((nlen >> 8) & 0xFFu));
        zstream.insert(zstream.end(), raw.begin() + static_cast<ptrdiff_t>(pos),
                       raw.begin() + static_cast<ptrdiff_t>(pos + chunk));
        pos += chunk;
    }
    writeU32BE(zstream, adler32(raw.data(), raw.size()));

    std::vector<uint8_t> png = {0x89, 'P', 'N', 'G', 0x0D, 0x0A, 0x1A, 0x0A};
    std::vector<uint8_t> ihdr;
    writeU32BE(ihdr, w);
    writeU32BE(ihdr, h);
    ihdr.push_back(8);
    ihdr.push_back(2);
    ihdr.push_back(0);
    ihdr.push_back(0);
    ihdr.push_back(0);
    appendPngChunk(png, "IHDR", ihdr.data(), ihdr.size());
    appendPngChunk(png, "IDAT", zstream.data(), zstream.size());
    appendPngChunk(png, "IEND", nullptr, 0);

    writeBytesChecked(path, png.data(), png.size(), "PNG image");
}

// Standard PNG decoder powered by libpng (P0-10: supports RGB, RGBA, GRAY, PALETTE, 16-bit, DEFLATE, interlaced)
FrameImage readPngFromBytes(const uint8_t* data, size_t len, const std::string& label) {
    if (!data || len < 8 || png_sig_cmp(data, 0, 8) != 0) {
        throw std::runtime_error("Invalid PNG signature: " + label);
    }

    PngMemReader reader{data, len, 0, ""};
    png_structp png_ptr = png_create_read_struct(PNG_LIBPNG_VER_STRING, &reader, pngErrorHandler, pngWarningHandler);
    if (!png_ptr) throw std::runtime_error("libpng png_create_read_struct failed");
    png_infop info_ptr = png_create_info_struct(png_ptr);
    if (!info_ptr) {
        png_destroy_read_struct(&png_ptr, nullptr, nullptr);
        throw std::runtime_error("libpng png_create_info_struct failed");
    }

    // Keep decoded rows in vectors allocated outside setjmp error return
    FrameImage img;
    std::vector<uint8_t> rgba_buf;
    std::vector<png_bytep> row_ptrs;

    if (setjmp(png_jmpbuf(png_ptr))) {
        std::string err = reader.error_msg.empty() ? "libpng decode error" : reader.error_msg;
        png_destroy_read_struct(&png_ptr, &info_ptr, nullptr);
        throw std::runtime_error("PNG decode failed (" + label + "): " + err);
    }

    png_set_read_fn(png_ptr, &reader, pngReadFromMemory);
    png_read_info(png_ptr, info_ptr);

    png_uint_32 w = 0, h = 0;
    int bit_depth = 0, color_type = 0;
    png_get_IHDR(png_ptr, info_ptr, &w, &h, &bit_depth, &color_type, nullptr, nullptr, nullptr);
    if (w == 0 || h == 0 || w > 16384u || h > 16384u) {
        png_error(png_ptr, "PNG dimensions out of allowed range (1..16384)");
    }

    img.format = "png";
    img.width = static_cast<uint32_t>(w);
    img.height = static_cast<uint32_t>(h);
    img.bit_depth = static_cast<uint32_t>(bit_depth);

    switch (color_type) {
        case PNG_COLOR_TYPE_RGB:        img.color_type = "RGB";        break;
        case PNG_COLOR_TYPE_RGBA:       img.color_type = "RGBA";       break;
        case PNG_COLOR_TYPE_GRAY:       img.color_type = "GRAY";       break;
        case PNG_COLOR_TYPE_GRAY_ALPHA: img.color_type = "GRAY_ALPHA"; break;
        case PNG_COLOR_TYPE_PALETTE:    img.color_type = "PALETTE";    break;
        default:                        img.color_type = "UNKNOWN";    break;
    }

    const bool has_trns = (png_get_valid(png_ptr, info_ptr, PNG_INFO_tRNS) != 0);
    img.has_alpha = (color_type == PNG_COLOR_TYPE_RGBA || color_type == PNG_COLOR_TYPE_GRAY_ALPHA || has_trns);
    img.channels = img.has_alpha ? 4u : 3u;

    // Color space metadata detection (sRGB / ICC / gAMA)
    int srgb_intent = 0;
    png_charp icc_name = nullptr;
    int icc_comp = 0;
    png_bytep icc_prof = nullptr;
    png_uint_32 icc_len = 0;
    double file_gamma = 0.0;
    if (png_get_sRGB(png_ptr, info_ptr, &srgb_intent) != 0) {
        img.color_space = "sRGB";
    } else if (png_get_iCCP(png_ptr, info_ptr, &icc_name, &icc_comp, &icc_prof, &icc_len) != 0) {
        img.color_space = std::string("ICC:") + (icc_name ? icc_name : "embedded");
    } else if (png_get_gAMA(png_ptr, info_ptr, &file_gamma) != 0) {
        if (std::abs(file_gamma - 1.0) < 0.02) img.color_space = "linear";
        else if (std::abs(file_gamma - (1.0 / 2.2)) < 0.03) img.color_space = "sRGB";
        else {
            std::ostringstream os;
            os << "gamma:" << std::fixed << std::setprecision(4) << file_gamma;
            img.color_space = os.str();
        }
    } else {
        img.color_space = "sRGB_assumed";
    }

    // Normalize any PNG layout into 8-bit RGBA for uniform extraction
    if (bit_depth == 16) png_set_strip_16(png_ptr);
    if (color_type == PNG_COLOR_TYPE_PALETTE) png_set_palette_to_rgb(png_ptr);
    if (color_type == PNG_COLOR_TYPE_GRAY && bit_depth < 8) png_set_expand_gray_1_2_4_to_8(png_ptr);
    if (has_trns) png_set_tRNS_to_alpha(png_ptr);
    if (color_type == PNG_COLOR_TYPE_GRAY || color_type == PNG_COLOR_TYPE_GRAY_ALPHA) {
        png_set_gray_to_rgb(png_ptr);
    }
    png_set_filler(png_ptr, 0xFF, PNG_FILLER_AFTER);
    png_read_update_info(png_ptr, info_ptr);

    const size_t rowbytes = png_get_rowbytes(png_ptr, info_ptr);
    if (rowbytes != size_t(w) * 4u) {
        png_error(png_ptr, "Unexpected normalized PNG rowbytes");
    }
    rgba_buf.resize(size_t(h) * rowbytes);
    row_ptrs.resize(h);
    for (png_uint_32 y = 0; y < h; ++y) {
        row_ptrs[y] = rgba_buf.data() + size_t(y) * rowbytes;
    }

    png_read_image(png_ptr, row_ptrs.data());
    png_read_end(png_ptr, nullptr);
    png_destroy_read_struct(&png_ptr, &info_ptr, nullptr);

    const size_t npix = size_t(w) * h;
    img.rgb.resize(npix * 3);
    if (img.has_alpha) img.alpha.resize(npix);
    for (size_t i = 0; i < npix; ++i) {
        img.rgb[i * 3 + 0] = rgba_buf[i * 4 + 0];
        img.rgb[i * 3 + 1] = rgba_buf[i * 4 + 1];
        img.rgb[i * 3 + 2] = rgba_buf[i * 4 + 2];
        if (img.has_alpha) img.alpha[i] = rgba_buf[i * 4 + 3];
    }
    return img;
}

FrameImage readPngRgb24(const std::string& path) {
    CheckedFile cf = readRegularFileOnce(path, false);
    return readPngFromBytes(cf.bytes.data(), cf.bytes.size(), path);
}

FrameImage loadAnyFrameFromBytes(const uint8_t* data, size_t len, const std::string& label) {
    if (!data || len < 8) {
        throw std::runtime_error("Frame file too short (<8 bytes): " + label);
    }
    if (std::memcmp(data, "AERAW001", 8) == 0) {
        return readAerawFromBytes(data, len, label);
    }
    if (png_sig_cmp(data, 0, 8) == 0) {
        return readPngFromBytes(data, len, label);
    }
    throw std::runtime_error("Unrecognized frame format (expected .aeraw or .png): " + label);
}

FrameImage loadAnyFrame(const std::string& path) {
    CheckedFile cf = readRegularFileOnce(path, false);
    return loadAnyFrameFromBytes(cf.bytes.data(), cf.bytes.size(), path);
}

FrameInspectResult inspectFrame(const FrameImage& img, const FrameImage* ref) {
    FrameInspectResult r{};
    r.format = img.format.empty() ? "raw" : img.format;
    r.color_type = img.color_type.empty() ? "RGB" : img.color_type;
    r.color_space = img.color_space.empty() ? "sRGB_assumed" : img.color_space;
    r.width = img.width;
    r.height = img.height;
    r.channels = img.channels;
    r.bit_depth = img.bit_depth;
    r.has_alpha = img.has_alpha;
    r.nan_pixels = img.nan_pixels;
    r.inf_pixels = img.inf_pixels;

    if (img.width == 0u || img.height == 0u ||
        static_cast<uint64_t>(img.width) > std::numeric_limits<size_t>::max() / 3u / static_cast<uint64_t>(img.height)) {
        throw std::runtime_error("Invalid FrameImage dimensions");
    }
    const size_t npix = static_cast<size_t>(img.width) * static_cast<size_t>(img.height);
    if (img.rgb.size() != npix * 3u) {
        throw std::runtime_error("Invalid FrameImage rgb buffer size");
    }
    if (!img.depth.empty() && img.depth.size() != npix) {
        throw std::runtime_error("Invalid FrameImage depth plane size");
    }
    if (!img.ids.empty() && img.ids.size() != npix) {
        throw std::runtime_error("Invalid FrameImage object-id plane size");
    }
    if (img.has_alpha && img.alpha.size() != npix) {
        throw std::runtime_error("Invalid FrameImage alpha plane size");
    }

    uint64_t sum[3] = {0, 0, 0};
    uint64_t white_cnt = 0;
    uint64_t black_cnt = 0;
    // Exact 24-bit RGB bitset (2^24 bits = 2 MiB): exact unique color count with no 65,536 cap.
    std::vector<uint64_t> seen_rgb(1u << 18, 0ULL);
    uint32_t unique_color_count = 0u;
    for (size_t i = 0; i < npix; ++i) {
        uint8_t cr = img.rgb[i * 3 + 0];
        uint8_t cg = img.rgb[i * 3 + 1];
        uint8_t cb = img.rgb[i * 3 + 2];
        sum[0] += cr; sum[1] += cg; sum[2] += cb;
        if (cr >= 250 && cg >= 250 && cb >= 250) ++white_cnt;
        if (cr == 0 && cg == 0 && cb == 0) ++black_cnt;
        const uint32_t code = (uint32_t(cr) << 16) | (uint32_t(cg) << 8) | uint32_t(cb);
        const uint64_t mask = 1ULL << (code & 63u);
        uint64_t& word = seen_rgb[code >> 6];
        if ((word & mask) == 0ULL) {
            word |= mask;
            ++unique_color_count;
        }
    }
    r.unique_colors = unique_color_count;
    if (img.width >= 3 && img.height >= 3) {
        double lap_sum = 0.0;
        uint64_t lap_cnt = 0;
        for (uint32_t y = 1; y + 1 < img.height; ++y) {
            for (uint32_t x = 1; x + 1 < img.width; ++x) {
                const size_t c = (size_t(y) * img.width + x) * 3u;
                const size_t l = c - 3u;
                const size_t rt = c + 3u;
                const size_t u = c - size_t(img.width) * 3u;
                const size_t d = c + size_t(img.width) * 3u;
                for (int ch = 0; ch < 3; ++ch) {
                    const int lap = 4 * int(img.rgb[c + ch])
                                    - int(img.rgb[l + ch]) - int(img.rgb[rt + ch])
                                    - int(img.rgb[u + ch]) - int(img.rgb[d + ch]);
                    lap_sum += static_cast<double>(lap < 0 ? -lap : lap);
                }
                ++lap_cnt;
            }
        }
        r.laplacian_energy = (lap_cnt > 0) ? (lap_sum / static_cast<double>(lap_cnt * 3u)) : 0.0;
    } else {
        r.laplacian_energy = 0.0;
    }

    // Closed-form 2D linear plane fit residual RMS per channel (orthogonal centered coordinates):
    // Catches ANY solid color (RMS=0) AND ANY quantized horizontal/vertical/diagonal linear gradient (RMS<=0.5).
    if (img.width >= 2u && img.height >= 2u) {
        const double w = static_cast<double>(img.width);
        const double h = static_cast<double>(img.height);
        const double x_bar = 0.5 * (w - 1.0);
        const double y_bar = 0.5 * (h - 1.0);
        const double sxx = h * w * (w * w - 1.0) / 12.0;
        const double syy = w * h * (h * h - 1.0) / 12.0;
        double sxi[3] = {0.0, 0.0, 0.0};
        double syi[3] = {0.0, 0.0, 0.0};
        double mean[3] = {
            static_cast<double>(sum[0]) / static_cast<double>(npix),
            static_cast<double>(sum[1]) / static_cast<double>(npix),
            static_cast<double>(sum[2]) / static_cast<double>(npix)
        };
        for (uint32_t y = 0; y < img.height; ++y) {
            const double dy = static_cast<double>(y) - y_bar;
            for (uint32_t x = 0; x < img.width; ++x) {
                const double dx = static_cast<double>(x) - x_bar;
                const size_t base = (size_t(y) * img.width + x) * 3u;
                for (int c = 0; c < 3; ++c) {
                    const double v = static_cast<double>(img.rgb[base + size_t(c)]);
                    sxi[c] += dx * v;
                    syi[c] += dy * v;
                }
            }
        }
        double a[3] = {0.0, 0.0, 0.0};
        double b[3] = {0.0, 0.0, 0.0};
        for (int c = 0; c < 3; ++c) {
            a[c] = (sxx > 0.0) ? (sxi[c] / sxx) : 0.0;
            b[c] = (syy > 0.0) ? (syi[c] / syy) : 0.0;
        }
        double sq_err = 0.0;
        for (uint32_t y = 0; y < img.height; ++y) {
            const double dy = static_cast<double>(y) - y_bar;
            for (uint32_t x = 0; x < img.width; ++x) {
                const double dx = static_cast<double>(x) - x_bar;
                const size_t base = (size_t(y) * img.width + x) * 3u;
                for (int c = 0; c < 3; ++c) {
                    const double pred = mean[c] + a[c] * dx + b[c] * dy;
                    const double diff = static_cast<double>(img.rgb[base + size_t(c)]) - pred;
                    sq_err += diff * diff;
                }
            }
        }
        r.plane_residual_rms = detSqrtF64(sq_err / static_cast<double>(npix * 3u));
    } else {
        r.plane_residual_rms = 0.0;
    }
    // Solid colors (unique_colors <= 1) and linear gradients (plane residual RMS < 1.5) are degenerate!
    r.is_flat_or_gradient = (r.unique_colors <= 1u) || (r.plane_residual_rms < 1.5);

    for (int c = 0; c < 3; ++c) r.mean_rgb[c] = static_cast<double>(sum[c]) / static_cast<double>(npix);
    r.white_ratio = static_cast<double>(white_cnt) / static_cast<double>(npix);
    r.is_white = (r.white_ratio > 0.05);
    r.is_black = (black_cnt == npix);
    r.rgb_sha256 = Sha256::hex(img.rgb.data(), img.rgb.size());

    if (img.has_alpha && img.alpha.size() == npix) {
        uint32_t amin = 255, amax = 0;
        uint64_t trans = 0;
        std::vector<uint8_t> rgba(npix * 4);
        for (size_t i = 0; i < npix; ++i) {
            uint8_t a = img.alpha[i];
            if (a < amin) amin = a;
            if (a > amax) amax = a;
            if (a < 255) ++trans;
            rgba[i * 4 + 0] = img.rgb[i * 3 + 0];
            rgba[i * 4 + 1] = img.rgb[i * 3 + 1];
            rgba[i * 4 + 2] = img.rgb[i * 3 + 2];
            rgba[i * 4 + 3] = a;
        }
        r.alpha_min = amin;
        r.alpha_max = amax;
        r.transparent_pixels = trans;
        r.rgba_sha256 = Sha256::hex(rgba.data(), rgba.size());
    } else {
        r.rgba_sha256 = r.rgb_sha256;
    }

    if (!img.depth.empty()) {
        double dmin = std::numeric_limits<double>::infinity();
        double dmax = -std::numeric_limits<double>::infinity();
        for (float d : img.depth) {
            if (std::isnan(d)) ++r.nan_pixels;
            else if (std::isinf(d)) ++r.inf_pixels;
            else {
                if (d < dmin) dmin = d;
                if (d > dmax) dmax = d;
            }
        }
        if (std::isfinite(dmin)) { r.min_depth = dmin; r.max_depth = dmax; }
    }
    if (!img.ids.empty()) {
        std::unordered_set<uint16_t> uniq(img.ids.begin(), img.ids.end());
        r.unique_ids = static_cast<uint32_t>(uniq.size());
    }

    if (ref != nullptr) {
        if (ref->width != img.width || ref->height != img.height || ref->rgb.size() != npix * 3u) {
            throw std::runtime_error("Reference frame dimension or RGB buffer mismatch");
        }
        r.has_ref = true;
        uint64_t abs_sum = 0;
        uint32_t max_err = 0;
        uint32_t wx = 0, wy = 0;
        for (uint32_t y = 0; y < img.height; ++y) {
            for (uint32_t x = 0; x < img.width; ++x) {
                size_t idx = (size_t(y) * img.width + x) * 3;
                uint32_t pix_max = 0;
                for (int c = 0; c < 3; ++c) {
                    int diff = int(img.rgb[idx + c]) - int(ref->rgb[idx + c]);
                    uint32_t ad = static_cast<uint32_t>(diff < 0 ? -diff : diff);
                    abs_sum += ad;
                    if (ad > pix_max) pix_max = ad;
                }
                if (pix_max > max_err) {
                    max_err = pix_max;
                    wx = x;
                    wy = y;
                }
            }
        }
        r.rgb_mae8 = static_cast<double>(abs_sum) / static_cast<double>(npix * 3);
        r.max_pixel_err = max_err;
        r.worst_x = wx;
        r.worst_y = wy;
        r.bit_exact = (abs_sum == 0);
    }
    return r;
}

// =========================================================================
// Audio I/O (.wav PCM24 + pre-write stereo f32) and Same-Run Provenance Check
// =========================================================================
void writeWavPcm24(const std::string& path, uint32_t sample_hz, const std::vector<float>& stereo_f32) {
    constexpr uint32_t channels = 2u;
    if (sample_hz == 0u) {
        throw std::runtime_error("WAV sample_hz must be > 0");
    }
    if ((stereo_f32.size() % channels) != 0u) {
        throw std::runtime_error("WAV stereo_f32 sample count must be even (2 samples per frame)");
    }
    const uint64_t frames64 = static_cast<uint64_t>(stereo_f32.size() / channels);
    const uint64_t data_bytes64 = frames64 * static_cast<uint64_t>(channels) * 3ULL;
    if (data_bytes64 > static_cast<uint64_t>(std::numeric_limits<uint32_t>::max()) - 36ULL) {
        throw std::runtime_error("WAV payload exceeds 32-bit RIFF size limit");
    }
    const uint64_t byte_rate64 = static_cast<uint64_t>(sample_hz) * static_cast<uint64_t>(channels) * 3ULL;
    if (byte_rate64 > static_cast<uint64_t>(std::numeric_limits<uint32_t>::max())) {
        throw std::runtime_error("WAV byte rate exceeds uint32_t limit");
    }
    const uint32_t data_bytes = static_cast<uint32_t>(data_bytes64);

    std::vector<uint8_t> out;
    out.reserve(44u + data_bytes);
    auto put4 = [&](const char* s) { out.insert(out.end(), s, s + 4); };
    auto putU16 = [&](uint16_t v) {
        out.push_back(static_cast<uint8_t>(v & 0xFFu));
        out.push_back(static_cast<uint8_t>((v >> 8) & 0xFFu));
    };
    auto putU32 = [&](uint32_t v) {
        out.push_back(static_cast<uint8_t>(v & 0xFFu));
        out.push_back(static_cast<uint8_t>((v >> 8) & 0xFFu));
        out.push_back(static_cast<uint8_t>((v >> 16) & 0xFFu));
        out.push_back(static_cast<uint8_t>((v >> 24) & 0xFFu));
    };
    put4("RIFF");
    putU32(36u + data_bytes);
    put4("WAVE");
    put4("fmt ");
    putU32(16u);
    putU16(1u); // PCM
    putU16(static_cast<uint16_t>(channels));
    putU32(sample_hz);
    putU32(static_cast<uint32_t>(byte_rate64));
    putU16(static_cast<uint16_t>(channels * 3u));
    putU16(24u);
    put4("data");
    putU32(data_bytes);

    for (size_t i = 0; i < stereo_f32.size(); ++i) {
        if (!std::isfinite(stereo_f32[i])) {
            throw std::runtime_error("Non-finite audio sample in writeWavPcm24 at frame " +
                                     std::to_string(i / channels) + " channel " + std::to_string(i % channels));
        }
        double s = std::clamp(static_cast<double>(stereo_f32[i]), -1.0, 1.0);
        int32_t q = static_cast<int32_t>(std::llround(s * 8388607.0));
        q = std::clamp(q, -8388608, 8388607);
        uint32_t u = static_cast<uint32_t>(q);
        out.push_back(static_cast<uint8_t>(u & 0xFFu));
        out.push_back(static_cast<uint8_t>((u >> 8) & 0xFFu));
        out.push_back(static_cast<uint8_t>((u >> 16) & 0xFFu));
    }
    writeBytesChecked(path, out.data(), out.size(), "WAV audio");
}

struct PrewriteHeader {
    char     magic[8]; // "AEPCM32F"
    uint32_t sample_hz;
    uint32_t channels;
    uint64_t frames;
};
static_assert(sizeof(PrewriteHeader) == 24);

void writePrewriteF32(const std::string& path, uint32_t sample_hz, const std::vector<float>& stereo_f32) {
    if (sample_hz == 0u) {
        throw std::runtime_error("Prewrite AEPCM32F sample_hz must be > 0");
    }
    if ((stereo_f32.size() % 2u) != 0u) {
        throw std::runtime_error("Prewrite AEPCM32F stereo_f32 sample count must be even");
    }
    for (size_t i = 0; i < stereo_f32.size(); ++i) {
        if (!std::isfinite(stereo_f32[i])) {
            throw std::runtime_error("Non-finite audio sample in writePrewriteF32 at frame " +
                                     std::to_string(i / 2u) + " channel " + std::to_string(i % 2u));
        }
    }
    PrewriteHeader hdr{};
    std::memcpy(hdr.magic, "AEPCM32F", 8);
    hdr.sample_hz = sample_hz;
    hdr.channels = 2;
    hdr.frames = stereo_f32.size() / 2u;
    const size_t payload_bytes = stereo_f32.size() * sizeof(float);
    std::vector<uint8_t> raw(sizeof(hdr) + payload_bytes);
    std::memcpy(raw.data(), &hdr, sizeof(hdr));
    if (payload_bytes > 0u) {
        std::memcpy(raw.data() + sizeof(hdr), stereo_f32.data(), payload_bytes);
    }
    writeBytesChecked(path, raw.data(), raw.size(), "prewrite AEPCM32F");
}

AudioInspectResult inspectAudioFromBytes(const std::vector<uint8_t>* wav_bytes, const std::string& wav_label,
                                         const std::vector<uint8_t>* prewrite_bytes, const std::string& prewrite_label) {
    if (!wav_bytes && !prewrite_bytes) {
        throw std::runtime_error("inspectAudioFromBytes requires at least one audio stream");
    }
    if (wav_bytes && wav_bytes->empty()) {
        throw std::runtime_error("Empty WAV byte stream: " + wav_label);
    }
    if (prewrite_bytes && prewrite_bytes->empty()) {
        throw std::runtime_error("Empty AEPCM32F byte stream: " + prewrite_label);
    }

    AudioInspectResult r{};
    std::vector<float> wav_samples;
    std::vector<float> pre_samples;

    if (wav_bytes) {
        const auto& raw = *wav_bytes;
        if (raw.size() < 44 || std::memcmp(raw.data(), "RIFF", 4) != 0 || std::memcmp(raw.data() + 8, "WAVE", 4) != 0) {
            throw std::runtime_error("Invalid WAV RIFF/WAVE header: " + wav_label);
        }

        uint16_t audio_fmt = 0, ch = 0, bps = 0;
        uint32_t sr = 0;
        const uint8_t* pcm_ptr = nullptr;
        uint32_t pcm_len = 0;

        size_t pos = 12;
        while (pos + 8 <= raw.size()) {
            const char* id = reinterpret_cast<const char*>(raw.data() + pos);
            uint32_t sz = readU32LE(raw.data() + pos + 4);
            pos += 8;
            if (pos + sz > raw.size()) throw std::runtime_error("Truncated WAV chunk: " + wav_label);
            if (std::memcmp(id, "fmt ", 4) == 0 && sz >= 16) {
                audio_fmt = readU16LE(raw.data() + pos);
                ch = readU16LE(raw.data() + pos + 2);
                sr = readU32LE(raw.data() + pos + 4);
                bps = readU16LE(raw.data() + pos + 14);
            } else if (std::memcmp(id, "data", 4) == 0) {
                pcm_ptr = raw.data() + pos;
                pcm_len = sz;
            }
            pos += sz + (sz & 1u);
        }
        if (!pcm_ptr || ch == 0 || ch > 2 || sr == 0 || bps == 0 || (bps % 8) != 0) {
            throw std::runtime_error("Unsupported or missing WAV fmt/data chunk: " + wav_label);
        }

        r.sample_hz = sr;
        r.channels = ch;
        r.bits_per_sample = bps;
        r.pcm_sha256 = Sha256::hex(pcm_ptr, pcm_len);

        const size_t bytes_per_sample = bps / 8;
        const size_t frame_stride = bytes_per_sample * ch;
        if (frame_stride == 0) throw std::runtime_error("Invalid WAV frame stride: " + wav_label);
        if ((pcm_len % frame_stride) != 0u) {
            throw std::runtime_error("Truncated trailing WAV PCM frame (data_bytes=" +
                                     std::to_string(pcm_len) + " not divisible by frame_stride=" +
                                     std::to_string(frame_stride) + "): " + wav_label);
        }
        const size_t frames = pcm_len / frame_stride;
        r.total_frames = frames;
        r.duration_s = static_cast<double>(frames) / static_cast<double>(sr);

        wav_samples.assign(frames * ch, 0.0f);
        double dc_sum[2] = {0.0, 0.0};

        for (size_t i = 0; i < frames; ++i) {
            for (uint16_t c = 0; c < ch; ++c) {
                const uint8_t* p = pcm_ptr + (i * ch + c) * bytes_per_sample;
                double v = 0.0;
                bool near_fs = false;
                if (audio_fmt == 1 && bps == 24) {
                    int32_t q = int32_t(p[0]) | (int32_t(p[1]) << 8) | (int32_t(static_cast<int8_t>(p[2])) << 16);
                    v = static_cast<double>(q) / 8388608.0;
                    near_fs = (std::abs(q) >= 8388600);
                } else if (audio_fmt == 1 && bps == 16) {
                    int16_t q = static_cast<int16_t>(readU16LE(p));
                    v = static_cast<double>(q) / 32768.0;
                    near_fs = (std::abs(int(q)) >= 32765);
                } else if (audio_fmt == 3 && bps == 32) {
                    float fv = 0.0f;
                    std::memcpy(&fv, p, 4);
                    if (!std::isfinite(fv)) {
                        throw std::runtime_error("Non-finite float sample in WAV (" + wav_label +
                                                 ") at frame " + std::to_string(i) +
                                                 " channel " + std::to_string(c));
                    }
                    v = fv;
                    near_fs = (std::abs(v) >= 0.9999);
                } else {
                    throw std::runtime_error("Unsupported WAV sample format");
                }
                wav_samples[i * ch + c] = static_cast<float>(v);
                dc_sum[c] += v;
                if (r.first_nonzero_frame < 0 && std::abs(v) > 1e-6) {
                    r.first_nonzero_frame = static_cast<int64_t>(i);
                }
                if (near_fs) {
                    ++r.post_write_near_fullscale;
                    if (r.first_near_fullscale_frame < 0) {
                        r.first_near_fullscale_frame = static_cast<int64_t>(i);
                        r.first_near_fullscale_channel = c;
                    }
                }
            }
        }
        for (uint16_t c = 0; c < ch; ++c) {
            r.dc_offset[c] = (frames > 0) ? (dc_sum[c] / static_cast<double>(frames)) : 0.0;
        }
        r.lufs_i = computeLufsIntegrated(wav_samples, sr, ch);
        double tp = computeTruePeakLinear(wav_samples, ch);
        r.dbtp = (tp > 1e-12) ? (20.0 * detLog10F64(tp)) : -120.0;
    }

    if (prewrite_bytes) {
        const auto& raw = *prewrite_bytes;
        if (raw.size() < sizeof(PrewriteHeader)) {
            throw std::runtime_error("Truncated AEPCM32F header: " + prewrite_label);
        }
        PrewriteHeader hdr{};
        std::memcpy(&hdr, raw.data(), sizeof(hdr));
        if (std::memcmp(hdr.magic, "AEPCM32F", 8) != 0 || hdr.channels == 0 || hdr.channels > 2 || hdr.sample_hz == 0) {
            throw std::runtime_error("Invalid AEPCM32F header: " + prewrite_label);
        }
        const size_t rem_bytes = raw.size() - sizeof(PrewriteHeader);
        const size_t frame_bytes = static_cast<size_t>(hdr.channels) * sizeof(float);
        if ((rem_bytes % frame_bytes) != 0u ||
            static_cast<uint64_t>(rem_bytes / frame_bytes) != hdr.frames) {
            throw std::runtime_error("AEPCM32F payload size mismatch: " + prewrite_label);
        }
        pre_samples.resize(rem_bytes / sizeof(float));
        if (rem_bytes > 0u) {
            std::memcpy(pre_samples.data(), raw.data() + sizeof(PrewriteHeader), rem_bytes);
        }
        r.has_prewrite = true;
        r.pre_write_sample_hz = hdr.sample_hz;
        r.pre_write_channels = hdr.channels;
        r.pre_write_frames = hdr.frames;

        double peak = 0.0;
        for (uint64_t i = 0; i < hdr.frames; ++i) {
            for (uint32_t c = 0; c < hdr.channels; ++c) {
                const float sample = pre_samples[static_cast<size_t>(i) * hdr.channels + c];
                if (!std::isfinite(sample)) {
                    throw std::runtime_error("Non-finite float sample in AEPCM32F (" + prewrite_label +
                                             ") at frame " + std::to_string(i) +
                                             " channel " + std::to_string(c));
                }
                const double av = std::abs(static_cast<double>(sample));
                if (av > peak) peak = av;
                if (av >= 1.0) {
                    ++r.pre_write_clips;
                    if (r.first_pre_write_clip_frame < 0) {
                        r.first_pre_write_clip_frame = static_cast<int64_t>(i);
                        r.first_pre_write_clip_channel = static_cast<int32_t>(c);
                    }
                }
            }
        }
        r.pre_write_peak_abs = peak;
        double tp = computeTruePeakLinear(pre_samples, hdr.channels);
        r.pre_write_dbtp = (tp > 1e-12) ? (20.0 * detLog10F64(tp)) : -120.0;
    }

    // P0-11: Same-run provenance binding between pre_write (PCM32F) and post_write (WAV)
    if (wav_bytes && r.has_prewrite) {
        r.signal_correlation_checked = true;
        r.provenance_format_match = (r.channels == r.pre_write_channels) &&
                                    (r.sample_hz == r.pre_write_sample_hz) &&
                                    (r.total_frames == r.pre_write_frames);
        if (!r.provenance_format_match) {
            r.signal_correlation_ok = false;
            r.max_signal_diff = std::numeric_limits<double>::max();
            r.first_signal_mismatch_frame = 0;
            r.first_signal_mismatch_channel = 0;
        } else {
            // Quantization tolerance: PCM24 LSB = 1/8388608 (~1.19e-7), allow 1e-5; PCM16 allow 2e-4
            const double eps = (r.bits_per_sample == 16) ? 2e-4 : 1e-5;
            double max_diff = 0.0;
            double sum_sq = 0.0;
            const size_t n_samples = wav_samples.size();
            for (size_t i = 0; i < n_samples; ++i) {
                double pre_clamped = std::clamp(static_cast<double>(pre_samples[i]), -1.0, 1.0);
                double post_val = static_cast<double>(wav_samples[i]);
                double diff = std::abs(pre_clamped - post_val);
                sum_sq += diff * diff;
                if (diff > max_diff) max_diff = diff;
                if (diff > eps && r.first_signal_mismatch_frame < 0) {
                    r.first_signal_mismatch_frame = static_cast<int64_t>(i / r.channels);
                    r.first_signal_mismatch_channel = static_cast<int32_t>(i % r.channels);
                }
            }
            r.max_signal_diff = max_diff;
            r.rms_signal_diff = (n_samples > 0) ? detSqrtF64(sum_sq / static_cast<double>(n_samples)) : 0.0;
            r.signal_correlation_ok = (max_diff <= eps);
        }
    }

    return r;
}

AudioInspectResult inspectAudio(const std::string& wav_path, const std::string& prewrite_path) {
    CheckedFile wav_cf, pre_cf;
    const std::vector<uint8_t>* wav_ptr = nullptr;
    const std::vector<uint8_t>* pre_ptr = nullptr;
    if (!wav_path.empty()) {
        wav_cf = readRegularFileOnce(wav_path, false);
        wav_ptr = &wav_cf.bytes;
    }
    if (!prewrite_path.empty()) {
        pre_cf = readRegularFileOnce(prewrite_path, false);
        pre_ptr = &pre_cf.bytes;
    }
    return inspectAudioFromBytes(wav_ptr, wav_path, pre_ptr, prewrite_path);
}

// =========================================================================
// Mesh (.aemesh & glTF 2.0 / .glb via MIT fastgltf) Inspection
// =========================================================================
struct AemeshHeader {
    char     magic[8]; // "AEMESH01"
    uint32_t vertex_count;
    uint32_t triangle_count;
    uint32_t flags;    // bit0=has_ref_areas, bit1=has_ref_edges
    uint32_t _pad0;
};
static_assert(sizeof(AemeshHeader) == 24);

void writeAemesh(const std::string& path, const SimpleMesh& mesh) {
    if ((mesh.vertices.size() % 3u) != 0u) {
        throw std::runtime_error("AEMESH vertices.size() must be a multiple of 3");
    }
    if ((mesh.indices.size() % 3u) != 0u) {
        throw std::runtime_error("AEMESH indices.size() must be a multiple of 3");
    }
    const size_t nv_sz = mesh.vertices.size() / 3u;
    const size_t nt_sz = mesh.indices.size() / 3u;
    if (nv_sz > std::numeric_limits<uint32_t>::max() || nt_sz > std::numeric_limits<uint32_t>::max()) {
        throw std::runtime_error("AEMESH vertex/triangle count exceeds uint32_t capacity");
    }
    for (float v : mesh.vertices) {
        if (!std::isfinite(v)) throw std::runtime_error("AEMESH contains non-finite vertex coordinate");
    }
    for (uint32_t ix : mesh.indices) {
        if (ix >= nv_sz) throw std::runtime_error("AEMESH triangle index out of vertex bounds");
    }
    if (!mesh.ref_areas.empty() && mesh.ref_areas.size() != nt_sz) {
        throw std::runtime_error("AEMESH ref_areas.size() must equal triangle_count");
    }
    if (!mesh.ref_edges.empty() && mesh.ref_edges.size() != nt_sz * 3u) {
        throw std::runtime_error("AEMESH ref_edges.size() must equal 3 * triangle_count");
    }

    AemeshHeader hdr{};
    std::memcpy(hdr.magic, "AEMESH01", 8);
    hdr.vertex_count = static_cast<uint32_t>(nv_sz);
    hdr.triangle_count = static_cast<uint32_t>(nt_sz);
    hdr.flags = (!mesh.ref_areas.empty() ? 1u : 0u) | (!mesh.ref_edges.empty() ? 2u : 0u);

    const size_t v_bytes  = mesh.vertices.size() * sizeof(float);
    const size_t i_bytes  = mesh.indices.size() * sizeof(uint32_t);
    const size_t ra_bytes = mesh.ref_areas.size() * sizeof(float);
    const size_t re_bytes = mesh.ref_edges.size() * sizeof(float);
    std::vector<uint8_t> raw(sizeof(hdr) + v_bytes + i_bytes + ra_bytes + re_bytes);
    size_t pos = 0;
    std::memcpy(raw.data() + pos, &hdr, sizeof(hdr)); pos += sizeof(hdr);
    if (v_bytes > 0u)  { std::memcpy(raw.data() + pos, mesh.vertices.data(), v_bytes); pos += v_bytes; }
    if (i_bytes > 0u)  { std::memcpy(raw.data() + pos, mesh.indices.data(), i_bytes); pos += i_bytes; }
    if (ra_bytes > 0u) { std::memcpy(raw.data() + pos, mesh.ref_areas.data(), ra_bytes); pos += ra_bytes; }
    if (re_bytes > 0u) { std::memcpy(raw.data() + pos, mesh.ref_edges.data(), re_bytes); pos += re_bytes; }
    writeBytesChecked(path, raw.data(), raw.size(), "AEMESH");
}

void writeSimpleGlb(const std::string& path, const SimpleMesh& mesh, const std::string& name) {
    if ((mesh.vertices.size() % 3u) != 0u) {
        throw std::runtime_error("GLB vertices.size() must be a multiple of 3");
    }
    if ((mesh.indices.size() % 3u) != 0u) {
        throw std::runtime_error("GLB indices.size() must be a multiple of 3");
    }
    const size_t nv_sz = mesh.vertices.size() / 3u;
    const size_t ni_sz = mesh.indices.size();
    if (nv_sz == 0u || ni_sz == 0u) {
        throw std::runtime_error("GLB mesh must contain at least one vertex and one triangle");
    }
    if (nv_sz > std::numeric_limits<uint32_t>::max() || ni_sz > std::numeric_limits<uint32_t>::max()) {
        throw std::runtime_error("GLB vertex/index count exceeds uint32_t capacity");
    }
    const uint32_t nv = static_cast<uint32_t>(nv_sz);
    const uint32_t ni = static_cast<uint32_t>(ni_sz);
    for (uint32_t ix : mesh.indices) {
        if (ix >= nv) throw std::runtime_error("GLB triangle index out of vertex bounds");
    }
    double mn[3] = {
        std::numeric_limits<double>::infinity(),
        std::numeric_limits<double>::infinity(),
        std::numeric_limits<double>::infinity()
    };
    double mx[3] = {
        -std::numeric_limits<double>::infinity(),
        -std::numeric_limits<double>::infinity(),
        -std::numeric_limits<double>::infinity()
    };
    for (uint32_t i = 0; i < nv; ++i) {
        for (int k = 0; k < 3; ++k) {
            const float v = mesh.vertices[static_cast<size_t>(i) * 3u + static_cast<size_t>(k)];
            if (!std::isfinite(v)) throw std::runtime_error("GLB contains non-finite vertex coordinate");
            const double dv = static_cast<double>(v);
            if (dv < mn[k]) mn[k] = dv;
            if (dv > mx[k]) mx[k] = dv;
        }
    }
    const size_t pos_bytes = static_cast<size_t>(nv) * 3u * sizeof(float);
    const size_t idx_bytes = static_cast<size_t>(ni) * sizeof(uint32_t);
    std::vector<uint8_t> bin(pos_bytes + idx_bytes);
    std::memcpy(bin.data(), mesh.vertices.data(), pos_bytes);
    std::memcpy(bin.data() + pos_bytes, mesh.indices.data(), idx_bytes);
    while ((bin.size() % 4u) != 0u) bin.push_back(0u);

    Json gltf = Json::object();
    {
        Json asset = Json::object();
        asset["version"] = "2.0";
        asset["generator"] = "ae-w2-gate-sdk";
        gltf["asset"] = asset;
    }
    gltf["scene"] = 0;
    {
        Json s0 = Json::object();
        s0["nodes"] = Json(Json::Array{0});
        gltf["scenes"] = Json(Json::Array{s0});
    }
    {
        Json n0 = Json::object();
        n0["mesh"] = 0;
        n0["name"] = name;
        gltf["nodes"] = Json(Json::Array{n0});
    }
    {
        Json attrs = Json::object();
        attrs["POSITION"] = 0;
        Json prim = Json::object();
        prim["attributes"] = attrs;
        prim["indices"] = 1;
        Json m0 = Json::object();
        m0["primitives"] = Json(Json::Array{prim});
        gltf["meshes"] = Json(Json::Array{m0});
    }
    {
        Json b0 = Json::object();
        b0["byteLength"] = static_cast<int64_t>(bin.size());
        gltf["buffers"] = Json(Json::Array{b0});
    }
    {
        Json bv0 = Json::object();
        bv0["buffer"] = 0;
        bv0["byteOffset"] = 0;
        bv0["byteLength"] = static_cast<int64_t>(pos_bytes);
        bv0["target"] = 34962;
        Json bv1 = Json::object();
        bv1["buffer"] = 0;
        bv1["byteOffset"] = static_cast<int64_t>(pos_bytes);
        bv1["byteLength"] = static_cast<int64_t>(idx_bytes);
        bv1["target"] = 34963;
        gltf["bufferViews"] = Json(Json::Array{bv0, bv1});
    }
    {
        Json a0 = Json::object();
        a0["bufferView"] = 0;
        a0["componentType"] = 5126;
        a0["count"] = static_cast<int64_t>(nv);
        a0["type"] = "VEC3";
        a0["min"] = Json(Json::Array{mn[0], mn[1], mn[2]});
        a0["max"] = Json(Json::Array{mx[0], mx[1], mx[2]});
        Json a1 = Json::object();
        a1["bufferView"] = 1;
        a1["componentType"] = 5125;
        a1["count"] = static_cast<int64_t>(ni);
        a1["type"] = "SCALAR";
        gltf["accessors"] = Json(Json::Array{a0, a1});
    }
    std::string jstr = gltf.dump();
    while ((jstr.size() % 4u) != 0u) jstr.push_back(' ');

    const uint64_t total_len64 = 12ULL + 8ULL + jstr.size() + 8ULL + bin.size();
    if (total_len64 > static_cast<uint64_t>(std::numeric_limits<uint32_t>::max())) {
        throw std::runtime_error("GLB total byte length exceeds 32-bit GLB header limit");
    }
    const uint32_t total_len = static_cast<uint32_t>(total_len64);

    std::vector<uint8_t> out;
    out.reserve(total_len);
    auto putU32 = [&](uint32_t v) {
        out.push_back(static_cast<uint8_t>(v & 0xFFu));
        out.push_back(static_cast<uint8_t>((v >> 8) & 0xFFu));
        out.push_back(static_cast<uint8_t>((v >> 16) & 0xFFu));
        out.push_back(static_cast<uint8_t>((v >> 24) & 0xFFu));
    };
    putU32(0x46546C67u); // "glTF"
    putU32(2u);
    putU32(total_len);
    putU32(static_cast<uint32_t>(jstr.size()));
    putU32(0x4E4F534Au); // "JSON"
    out.insert(out.end(), jstr.begin(), jstr.end());
    putU32(static_cast<uint32_t>(bin.size()));
    putU32(0x004E4942u); // "BIN\0"
    out.insert(out.end(), bin.begin(), bin.end());
    writeBytesChecked(path, out.data(), out.size(), "GLB mesh");
}

namespace {

void analyzePrimitiveTopology(const std::vector<float>& verts,
                              const std::vector<uint32_t>& idx,
                              const std::vector<float>& ref_areas,
                              const std::vector<float>& ref_edges,
                              bool weld_by_position,
                              MeshInspectResult& r,
                              double& min_ar, double& max_ar,
                              double& min_er, double& max_er) {
    const uint32_t vcount = static_cast<uint32_t>(verts.size() / 3);
    const uint32_t tcount = static_cast<uint32_t>(idx.size() / 3);

    std::vector<uint32_t> remap(vcount);
    uint32_t unique_pos = 0;
    if (weld_by_position) {
        std::unordered_map<PosKey, uint32_t, PosKeyHash> pmap;
        pmap.reserve(vcount);
        for (uint32_t i = 0; i < vcount; ++i) {
            double px = verts[i * 3 + 0];
            double py = verts[i * 3 + 1];
            double pz = verts[i * 3 + 2];
            if (!std::isfinite(px) || !std::isfinite(py) || !std::isfinite(pz)) {
                throw std::runtime_error("Non-finite vertex position in mesh");
            }
            for (int k = 0; k < 3; ++k) {
                double v = verts[i * 3 + k];
                if (v < r.bbox_min[k]) r.bbox_min[k] = v;
                if (v > r.bbox_max[k]) r.bbox_max[k] = v;
            }
            PosKey pk = quantizePos(px, py, pz);
            auto [it, inserted] = pmap.emplace(pk, unique_pos);
            if (inserted) ++unique_pos;
            remap[i] = it->second;
        }
    } else {
        unique_pos = vcount;
        for (uint32_t i = 0; i < vcount; ++i) {
            for (int k = 0; k < 3; ++k) {
                double v = verts[i * 3 + k];
                if (!std::isfinite(v)) throw std::runtime_error("Non-finite vertex position in mesh");
                if (v < r.bbox_min[k]) r.bbox_min[k] = v;
                if (v > r.bbox_max[k]) r.bbox_max[k] = v;
            }
            remap[i] = i;
        }
    }
    r.vertex_count += vcount;
    r.unique_position_count += unique_pos;
    r.triangle_count += tcount;

    std::map<std::pair<uint32_t, uint32_t>, uint32_t> undirected_edge_counts;
    std::map<std::pair<uint32_t, uint32_t>, std::vector<uint32_t>> directed_edge_faces;
    std::vector<uint8_t> valid_face(tcount, 0u);
    double prim_signed_vol_6 = 0.0;

    for (uint32_t t = 0; t < tcount; ++t) {
        uint32_t ri0 = idx[t * 3 + 0], ri1 = idx[t * 3 + 1], ri2 = idx[t * 3 + 2];
        if (ri0 >= vcount || ri1 >= vcount || ri2 >= vcount) {
            ++r.degenerate_triangles;
            continue;
        }
        uint32_t i0 = remap[ri0], i1 = remap[ri1], i2 = remap[ri2];
        if (i0 == i1 || i1 == i2 || i2 == i0) {
            ++r.degenerate_triangles;
            continue;
        }
        valid_face[t] = 1u;
        auto v = [&](uint32_t vi, int k) -> double { return verts[vi * 3 + k]; };
        double e01[3] = {v(ri1,0)-v(ri0,0), v(ri1,1)-v(ri0,1), v(ri1,2)-v(ri0,2)};
        double e02[3] = {v(ri2,0)-v(ri0,0), v(ri2,1)-v(ri0,1), v(ri2,2)-v(ri0,2)};
        double e12[3] = {v(ri2,0)-v(ri1,0), v(ri2,1)-v(ri1,1), v(ri2,2)-v(ri1,2)};
        double cx = e01[1]*e02[2] - e01[2]*e02[1];
        double cy = e01[2]*e02[0] - e01[0]*e02[2];
        double cz = e01[0]*e02[1] - e01[1]*e02[0];
        double area = 0.5 * detSqrtF64(cx*cx + cy*cy + cz*cz);
        if (!std::isfinite(area) || area < 1e-11) ++r.degenerate_triangles;

        double c12x = v(ri1,1)*v(ri2,2) - v(ri1,2)*v(ri2,1);
        double c12y = v(ri1,2)*v(ri2,0) - v(ri1,0)*v(ri2,2);
        double c12z = v(ri1,0)*v(ri2,1) - v(ri1,1)*v(ri2,0);
        prim_signed_vol_6 += v(ri0,0)*c12x + v(ri0,1)*c12y + v(ri0,2)*c12z;

        if (!ref_areas.empty() && t < ref_areas.size() && ref_areas[t] > 1e-12f) {
            double ar = area / static_cast<double>(ref_areas[t]);
            min_ar = std::min(min_ar, ar);
            max_ar = std::max(max_ar, ar);
        }
        if (!ref_edges.empty() && (t * 3 + 2) < ref_edges.size()) {
            double elen[3] = {
                detSqrtF64(e01[0]*e01[0] + e01[1]*e01[1] + e01[2]*e01[2]),
                detSqrtF64(e12[0]*e12[0] + e12[1]*e12[1] + e12[2]*e12[2]),
                detSqrtF64(e02[0]*e02[0] + e02[1]*e02[1] + e02[2]*e02[2])
            };
            for (int e = 0; e < 3; ++e) {
                if (ref_edges[t * 3 + e] > 1e-12f) {
                    double er = elen[e] / static_cast<double>(ref_edges[t * 3 + e]);
                    min_er = std::min(min_er, er);
                    max_er = std::max(max_er, er);
                }
            }
        }

        uint32_t edges[3][2] = {{i0, i1}, {i1, i2}, {i2, i0}};
        for (auto& e : edges) {
            directed_edge_faces[{e[0], e[1]}].push_back(t);
            auto u = (e[0] < e[1]) ? std::make_pair(e[0], e[1]) : std::make_pair(e[1], e[0]);
            ++undirected_edge_counts[u];
        }
    }

    uint32_t prim_open = 0;
    for (const auto& [edge, cnt] : undirected_edge_counts) {
        if (cnt == 1) ++prim_open;
        else if (cnt > 2) ++r.non_manifold_edges;
    }
    r.open_boundary_edges += prim_open;

    std::vector<uint8_t> inverted_face(tcount, 0u);
    for (const auto& [edge, faces] : directed_edge_faces) {
        if (faces.size() > 1u) {
            ++r.orientation_conflict_edges;
            for (uint32_t fi : faces) inverted_face[fi] = 1u;
        }
    }
    double prim_vol = prim_signed_vol_6 / 6.0;
    r.signed_volume += prim_vol;
    // Closed surface with negative signed volume => every valid face has inverted winding (counted once per face).
    if (prim_open == 0 && prim_vol < -1e-9) {
        for (uint32_t t = 0; t < tcount; ++t) {
            if (valid_face[t]) inverted_face[t] = 1u;
        }
    }
    for (uint32_t t = 0; t < tcount; ++t) {
        if (inverted_face[t]) ++r.inverted_triangles;
    }
}

MeshInspectResult inspectAemeshFromBytes(const uint8_t* data, size_t len, const std::string& label,
                                         const std::string& sha) {
    if (len < sizeof(AemeshHeader)) throw std::runtime_error("Truncated AEMESH01 header: " + label);
    AemeshHeader hdr{};
    std::memcpy(&hdr, data, sizeof(hdr));
    if (std::memcmp(hdr.magic, "AEMESH01", 8) != 0) {
        throw std::runtime_error("Invalid AEMESH01 header: " + label);
    }

    size_t pos = sizeof(AemeshHeader);
    const size_t v_bytes = size_t(hdr.vertex_count) * 3 * sizeof(float);
    const size_t i_bytes = size_t(hdr.triangle_count) * 3 * sizeof(uint32_t);
    if (pos + v_bytes + i_bytes > len) throw std::runtime_error("Truncated AEMESH payload: " + label);

    std::vector<float> verts(size_t(hdr.vertex_count) * 3);
    std::vector<uint32_t> idx(size_t(hdr.triangle_count) * 3);
    std::memcpy(verts.data(), data + pos, v_bytes); pos += v_bytes;
    std::memcpy(idx.data(), data + pos, i_bytes);   pos += i_bytes;

    std::vector<float> ref_areas, ref_edges;
    if (hdr.flags & 1u) {
        const size_t ab = size_t(hdr.triangle_count) * sizeof(float);
        if (pos + ab > len) throw std::runtime_error("Truncated AEMESH ref_areas: " + label);
        ref_areas.resize(hdr.triangle_count);
        std::memcpy(ref_areas.data(), data + pos, ab);
        pos += ab;
    }
    if (hdr.flags & 2u) {
        const size_t eb = size_t(hdr.triangle_count) * 3 * sizeof(float);
        if (pos + eb > len) throw std::runtime_error("Truncated AEMESH ref_edges: " + label);
        ref_edges.resize(size_t(hdr.triangle_count) * 3);
        std::memcpy(ref_edges.data(), data + pos, eb);
        pos += eb;
    }

    MeshInspectResult r{};
    r.format = "aemesh";
    r.file_sha256 = sha;
    r.mesh_count = 1;
    r.primitive_count = 1;
    for (int k = 0; k < 3; ++k) {
        r.bbox_min[k] = std::numeric_limits<double>::infinity();
        r.bbox_max[k] = -std::numeric_limits<double>::infinity();
    }
    double min_ar = std::numeric_limits<double>::infinity(), max_ar = 0.0;
    double min_er = std::numeric_limits<double>::infinity(), max_er = 0.0;
    analyzePrimitiveTopology(verts, idx, ref_areas, ref_edges, false, r, min_ar, max_ar, min_er, max_er);
    if (std::isfinite(min_ar)) {
        r.area_ratios_measured = true;
        r.min_area_ratio = min_ar;
        r.max_area_ratio = max_ar;
    }
    if (std::isfinite(min_er)) {
        r.edge_ratios_measured = true;
        r.min_edge_ratio = min_er;
        r.max_edge_ratio = max_er;
    }
    return r;
}

// Standard glTF 2.0 (.glb binary & .gltf JSON) decoder powered by MIT fastgltf (P0-10 / P1-05)
MeshInspectResult inspectGltfFromBytes(const uint8_t* data, size_t len, const std::string& label,
                                       const std::string& sha, bool is_glb, const fs::path& base_dir) {
    auto buf_exp = fastgltf::GltfDataBuffer::FromBytes(reinterpret_cast<const std::byte*>(data), len);
    if (buf_exp.error() != fastgltf::Error::None) {
        throw std::runtime_error("fastgltf GltfDataBuffer::FromBytes failed (" + label + "): " +
                                 std::string(fastgltf::getErrorMessage(buf_exp.error())));
    }

    fastgltf::Parser parser;
    const fs::path resolved_dir = base_dir.empty() ? fs::path(".") : base_dir;
    auto asset_exp = is_glb
        ? parser.loadGltfBinary(buf_exp.get(), resolved_dir, fastgltf::Options::None)
        : parser.loadGltfJson(buf_exp.get(), resolved_dir, fastgltf::Options::LoadExternalBuffers);
    if (asset_exp.error() != fastgltf::Error::None) {
        throw std::runtime_error(std::string(is_glb ? "fastgltf loadGltfBinary failed (" : "fastgltf loadGltfJson failed (") +
                                 label + "): " + std::string(fastgltf::getErrorMessage(asset_exp.error())));
    }
    const fastgltf::Asset& asset = asset_exp.get();
    auto val_err = fastgltf::validate(asset);
    if (val_err != fastgltf::Error::None) {
        throw std::runtime_error("fastgltf validate() failed (" + label + "): " +
                                 std::string(fastgltf::getErrorMessage(val_err)));
    }
    if (asset.meshes.empty()) {
        throw std::runtime_error("glTF asset contains zero meshes: " + label);
    }

    MeshInspectResult r{};
    r.format = is_glb ? "glb" : "gltf";
    r.file_sha256 = sha;
    r.mesh_count = static_cast<uint32_t>(asset.meshes.size());
    r.primitive_count = 0;
    for (int k = 0; k < 3; ++k) {
        r.bbox_min[k] = std::numeric_limits<double>::infinity();
        r.bbox_max[k] = -std::numeric_limits<double>::infinity();
    }

    // Build per-mesh list of EVERY node skin binding in stable node order (A225).
    r.skin_count = static_cast<uint32_t>(asset.skins.size());
    r.has_skin = !asset.skins.empty();
    r.helper_joints_measured = false;
    r.helper_joint_vertex_count = 0u;
    uint32_t max_skin_joints = 0;
    for (const auto& sk : asset.skins) {
        max_skin_joints = std::max<uint32_t>(max_skin_joints, static_cast<uint32_t>(sk.joints.size()));
    }
    r.skin_joint_count = max_skin_joints;

    std::vector<std::vector<uint32_t>> mesh_skin_bindings(asset.meshes.size());
    for (const auto& node : asset.nodes) {
        if (node.meshIndex.has_value() && node.skinIndex.has_value() &&
            *node.meshIndex < asset.meshes.size() && *node.skinIndex < asset.skins.size()) {
            mesh_skin_bindings[*node.meshIndex].push_back(
                static_cast<uint32_t>(asset.skins[*node.skinIndex].joints.size()));
        }
    }

    double min_ar = std::numeric_limits<double>::infinity(), max_ar = 0.0;
    double min_er = std::numeric_limits<double>::infinity(), max_er = 0.0;
    const std::vector<float> empty_ref;

    for (size_t mi = 0; mi < asset.meshes.size(); ++mi) {
        const auto& mesh = asset.meshes[mi];
        std::vector<uint32_t> bound_skin_joints = mesh_skin_bindings[mi];
        if (bound_skin_joints.empty() && r.skin_joint_count > 0u) {
            bound_skin_joints.push_back(r.skin_joint_count);
        }

        for (const auto& prim : mesh.primitives) {
            if (prim.type != fastgltf::PrimitiveType::Triangles) continue;
            ++r.primitive_count;

            auto pos_it = prim.findAttribute("POSITION");
            if (pos_it == prim.attributes.end()) {
                throw std::runtime_error("GLB primitive missing POSITION attribute: " + label);
            }
            const auto& pos_acc = asset.accessors[pos_it->accessorIndex];
            std::vector<float> verts;
            verts.reserve(pos_acc.count * 3);
            fastgltf::iterateAccessor<fastgltf::math::fvec3>(asset, pos_acc, [&](const fastgltf::math::fvec3& p) {
                verts.push_back(p.x());
                verts.push_back(p.y());
                verts.push_back(p.z());
            });

            std::vector<uint32_t> idx;
            if (prim.indicesAccessor.has_value()) {
                const auto& idx_acc = asset.accessors[*prim.indicesAccessor];
                idx.reserve(idx_acc.count);
                fastgltf::iterateAccessor<uint32_t>(asset, idx_acc, [&](uint32_t iv) {
                    idx.push_back(iv);
                });
            } else {
                idx.resize(pos_acc.count);
                for (size_t k = 0; k < pos_acc.count; ++k) idx[k] = static_cast<uint32_t>(k);
            }

            analyzePrimitiveTopology(verts, idx, empty_ref, empty_ref, true, r, min_ar, max_ar, min_er, max_er);

            // Discover and validate ALL JOINTS_<k>/WEIGHTS_<k> sets in deterministic set order (A226).
            std::map<uint32_t, size_t> joint_sets;
            std::map<uint32_t, size_t> weight_sets;
            for (const auto& attr : prim.attributes) {
                const std::string_view aname(attr.name.data(), attr.name.size());
                auto parseSetIdx = [](std::string_view s, uint32_t& out_idx) -> bool {
                    if (s.empty()) return false;
                    uint64_t val = 0;
                    for (char c : s) {
                        if (c < '0' || c > '9') return false;
                        val = val * 10ULL + static_cast<uint64_t>(c - '0');
                        if (val > 1024ULL) return false;
                    }
                    out_idx = static_cast<uint32_t>(val);
                    return true;
                };
                uint32_t set_idx = 0u;
                if (aname.rfind("JOINTS_", 0) == 0 && parseSetIdx(aname.substr(7), set_idx)) {
                    joint_sets[set_idx] = attr.accessorIndex;
                } else if (aname.rfind("WEIGHTS_", 0) == 0 && parseSetIdx(aname.substr(8), set_idx)) {
                    weight_sets[set_idx] = attr.accessorIndex;
                }
            }

            for (const auto& [set_idx, _] : joint_sets) {
                if (weight_sets.count(set_idx) == 0u) {
                    throw std::runtime_error("GLB primitive has JOINTS_" + std::to_string(set_idx) +
                                             " without matching WEIGHTS_" + std::to_string(set_idx) + ": " + label);
                }
            }
            for (const auto& [set_idx, _] : weight_sets) {
                if (joint_sets.count(set_idx) == 0u) {
                    throw std::runtime_error("GLB primitive has WEIGHTS_" + std::to_string(set_idx) +
                                             " without matching JOINTS_" + std::to_string(set_idx) + ": " + label);
                }
            }

            if (!joint_sets.empty()) {
                struct InfluenceSet {
                    std::vector<fastgltf::math::u16vec4> joints;
                    std::vector<fastgltf::math::fvec4> weights;
                };
                std::vector<InfluenceSet> sets;
                sets.reserve(joint_sets.size());
                for (const auto& [set_idx, j_acc_idx] : joint_sets) {
                    const auto& j_acc = asset.accessors[j_acc_idx];
                    const auto& w_acc = asset.accessors[weight_sets.at(set_idx)];
                    if (j_acc.count != pos_acc.count || w_acc.count != pos_acc.count) {
                        throw std::runtime_error("GLB JOINTS_" + std::to_string(set_idx) + "/WEIGHTS_" +
                                                 std::to_string(set_idx) + " count mismatch with POSITION: " + label);
                    }
                    InfluenceSet iset;
                    iset.joints.reserve(j_acc.count);
                    fastgltf::iterateAccessor<fastgltf::math::u16vec4>(asset, j_acc, [&](const fastgltf::math::u16vec4& jv) {
                        iset.joints.push_back(jv);
                    });
                    iset.weights.reserve(w_acc.count);
                    fastgltf::iterateAccessor<fastgltf::math::fvec4>(asset, w_acc, [&](const fastgltf::math::fvec4& wv) {
                        iset.weights.push_back(wv);
                    });
                    sets.push_back(std::move(iset));
                }

                for (size_t vi = 0; vi < pos_acc.count; ++vi) {
                    double wsum = 0.0;
                    bool bad_weight = false;
                    for (const auto& iset : sets) {
                        const auto& wv = iset.weights[vi];
                        for (int k = 0; k < 4; ++k) {
                            const double wk = static_cast<double>(wv[k]);
                            if (!std::isfinite(wk) || wk < -1e-6) bad_weight = true;
                            wsum += wk;
                        }
                    }
                    if (bad_weight || !std::isfinite(wsum) || std::abs(wsum - 1.0) > 0.025) {
                        ++r.weight_sum_bad_count;
                    }
                    for (const auto& iset : sets) {
                        const auto& jv = iset.joints[vi];
                        const auto& wv = iset.weights[vi];
                        for (int k = 0; k < 4; ++k) {
                            if (wv[k] > 1e-6f) {
                                const int32_t ji = static_cast<int32_t>(jv[k]);
                                if (ji > r.max_joint_index) r.max_joint_index = ji;
                                for (uint32_t skin_joints : bound_skin_joints) {
                                    if (skin_joints > 0u && static_cast<uint32_t>(ji) >= skin_joints) {
                                        ++r.joint_index_oob_count;
                                    }
                                }
                            }
                        }
                    }
                }
            }
        }
    }

    if (r.primitive_count == 0) {
        throw std::runtime_error("GLB contains zero triangle primitives: " + label);
    }
    return r;
}

bool looksLikeJsonGltf(const uint8_t* data, size_t len) {
    size_t i = 0;
    if (len >= 3 && data[0] == 0xEFu && data[1] == 0xBBu && data[2] == 0xBFu) i = 3;
    while (i < len && (data[i] == ' ' || data[i] == '\t' || data[i] == '\r' || data[i] == '\n')) ++i;
    return (i < len && data[i] == '{');
}

} // namespace

MeshInspectResult inspectMeshFromBytes(const uint8_t* data, size_t len, const std::string& label,
                                       const std::string& precomputed_sha256) {
    if (!data || len < 8) {
        throw std::runtime_error("Mesh file too short (<8 bytes): " + label);
    }
    const std::string sha = precomputed_sha256.empty() ? Sha256::hex(data, len) : precomputed_sha256;
    if (std::memcmp(data, "AEMESH01", 8) == 0) {
        return inspectAemeshFromBytes(data, len, label, sha);
    }
    if (readU32LE(data) == 0x46546C67u) { // "glTF" GLB magic
        return inspectGltfFromBytes(data, len, label, sha, true, fs::path(label).parent_path());
    }
    if (looksLikeJsonGltf(data, len)) {
        return inspectGltfFromBytes(data, len, label, sha, false, fs::path(label).parent_path());
    }
    throw std::runtime_error("Unsupported mesh format (expected AEMESH01 or glTF 2.0 .glb/.gltf): " + label);
}

MeshInspectResult inspectMesh(const std::string& path) {
    CheckedFile cf = readRegularFileOnce(path, false);
    return inspectMeshFromBytes(cf.bytes.data(), cf.bytes.size(), path, cf.sha256);
}

// =========================================================================
// HUD Overlap & WCAG 2.1 Contrast
// =========================================================================
namespace {
double srgbToLinear(uint8_t c8) {
    double c = static_cast<double>(c8) / 255.0;
    return (c <= 0.04045) ? (c / 12.92) : detExpF64(2.4 * detLnF64((c + 0.055) / 1.055));
}
double relativeLuminance(uint32_t rgba8) {
    uint8_t r = static_cast<uint8_t>((rgba8 >> 24) & 0xFFu);
    uint8_t g = static_cast<uint8_t>((rgba8 >> 16) & 0xFFu);
    uint8_t b = static_cast<uint8_t>((rgba8 >> 8) & 0xFFu);
    return 0.2126 * srgbToLinear(r) + 0.7152 * srgbToLinear(g) + 0.0722 * srgbToLinear(b);
}
} // namespace

double wcagContrastRatio(uint32_t fg_rgba8, uint32_t bg_rgba8) {
    double l1 = relativeLuminance(fg_rgba8);
    double l2 = relativeLuminance(bg_rgba8);
    if (l1 < l2) std::swap(l1, l2);
    return (l1 + 0.05) / (l2 + 0.05);
}

HudInspectResult inspectHudSlots(const AeHudSlot* slots, uint32_t count) {
    HudInspectResult r{};
    std::vector<uint32_t> active;
    for (uint32_t i = 0; i < count; ++i) {
        if ((slots[i].flags & 1u) == 0) continue;
        active.push_back(i);
        ++r.active_slots;
        const float x = slots[i].rect_xywh[0];
        const float y = slots[i].rect_xywh[1];
        const float w = slots[i].rect_xywh[2];
        const float h = slots[i].rect_xywh[3];
        if (x < 0.0f || y < 0.0f || w <= 0.0f || h <= 0.0f || x + w > 1.0f + 1e-5f || y + h > 1.0f + 1e-5f) {
            ++r.out_of_safe_area;
        }
        double cr = wcagContrastRatio(slots[i].fg_rgba8, slots[i].bg_rgba8);
        if (cr < r.min_wcag_contrast) r.min_wcag_contrast = cr;
    }
    if (r.active_slots == 0u) {
        r.min_wcag_contrast = 0.0;
    }
    for (size_t a = 0; a < active.size(); ++a) {
        const auto& sa = slots[active[a]];
        for (size_t b = a + 1; b < active.size(); ++b) {
            const auto& sb = slots[active[b]];
            bool sep = (sa.rect_xywh[0] + sa.rect_xywh[2] <= sb.rect_xywh[0] + 1e-5f) ||
                       (sb.rect_xywh[0] + sb.rect_xywh[2] <= sa.rect_xywh[0] + 1e-5f) ||
                       (sa.rect_xywh[1] + sa.rect_xywh[3] <= sb.rect_xywh[1] + 1e-5f) ||
                       (sb.rect_xywh[1] + sb.rect_xywh[3] <= sa.rect_xywh[1] + 1e-5f);
            if (!sep) {
                ++r.overlap_pairs;
                if (r.first_overlap_a < 0) {
                    r.first_overlap_a = static_cast<int32_t>(sa.slot_id);
                    r.first_overlap_b = static_cast<int32_t>(sb.slot_id);
                }
            }
        }
    }
    return r;
}

} // namespace ae
