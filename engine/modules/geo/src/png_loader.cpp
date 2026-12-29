// engine/modules/geo/src/png_loader.cpp — Zero-Dependency Deterministic RGBA8 PNG Decoder.
// Pure C++23 RFC 1950/1951 Inflate + RFC 2083 PNG decoder (0 libm calls).

#include "ae/geo/png_loader.hpp"

#include <algorithm>
#include <array>
#include <cstdlib>
#include <cstring>
#include <fstream>

namespace ae::geo {

namespace {

inline uint32_t readBe32(const uint8_t* p) noexcept {
    return (static_cast<uint32_t>(p[0]) << 24) |
           (static_cast<uint32_t>(p[1]) << 16) |
           (static_cast<uint32_t>(p[2]) << 8)  |
            static_cast<uint32_t>(p[3]);
}

inline uint16_t readBe16(const uint8_t* p) noexcept {
    return static_cast<uint16_t>((static_cast<uint16_t>(p[0]) << 8) | p[1]);
}

struct BitReader {
    const uint8_t* data    = nullptr;
    size_t         size    = 0;
    size_t         bytePos = 0;
    uint64_t       bitBuf  = 0;
    int            bitCnt  = 0;

    bool fill(int need) noexcept {
        while (bitCnt < need && bytePos < size) {
            bitBuf |= static_cast<uint64_t>(data[bytePos++]) << bitCnt;
            bitCnt += 8;
        }
        return bitCnt >= need;
    }

    bool readBits(int n, uint32_t& out) noexcept {
        if (n == 0) { out = 0; return true; }
        if (!fill(n)) return false;
        out = static_cast<uint32_t>(bitBuf & ((1ULL << n) - 1ULL));
        bitBuf >>= n;
        bitCnt -= n;
        return true;
    }

    void alignByte() noexcept {
        const int drop = bitCnt & 7;
        bitBuf >>= drop;
        bitCnt -= drop;
    }

    bool readAlignedBytes(uint8_t* dst, size_t n) noexcept {
        alignByte();
        size_t i = 0;
        while (bitCnt >= 8 && i < n) {
            dst[i++] = static_cast<uint8_t>(bitBuf & 0xFFu);
            bitBuf >>= 8;
            bitCnt -= 8;
        }
        if (i < n) {
            const size_t rem = n - i;
            if (bytePos + rem > size) return false;
            std::memcpy(dst + i, data + bytePos, rem);
            bytePos += rem;
        }
        return true;
    }
};

struct HuffTable {
    static constexpr int kMaxBits = 15;
    std::array<int, kMaxBits + 1> count{};
    std::vector<uint16_t>         symbols;

    bool build(const uint8_t* lengths, int numSyms) {
        count.fill(0);
        for (int i = 0; i < numSyms; ++i) {
            if (lengths[i] > kMaxBits) return false;
            count[lengths[i]]++;
        }
        if (count[0] == numSyms) {
            symbols.clear();
            return true;
        }
        int left = 1;
        for (int len = 1; len <= kMaxBits; ++len) {
            left <<= 1;
            left -= count[len];
            if (left < 0) return false;
        }
        std::array<int, kMaxBits + 1> offs{};
        offs[1] = 0;
        for (int len = 1; len < kMaxBits; ++len) {
            offs[len + 1] = offs[len] + count[len];
        }
        symbols.assign(static_cast<size_t>(numSyms), 0);
        for (int sym = 0; sym < numSyms; ++sym) {
            if (lengths[sym] != 0) {
                symbols[static_cast<size_t>(offs[lengths[sym]]++)] = static_cast<uint16_t>(sym);
            }
        }
        return true;
    }

    bool decode(BitReader& br, int& outSym) const noexcept {
        int code = 0, first = 0, index = 0;
        for (int len = 1; len <= kMaxBits; ++len) {
            uint32_t bit = 0;
            if (!br.readBits(1, bit)) return false;
            code |= static_cast<int>(bit);
            const int cnt = count[len];
            if (code - cnt < first) {
                const int idx = index + (code - first);
                if (idx < 0 || static_cast<size_t>(idx) >= symbols.size()) return false;
                outSym = symbols[static_cast<size_t>(idx)];
                return true;
            }
            index += cnt;
            first += cnt;
            first <<= 1;
            code <<= 1;
        }
        return false;
    }
};

bool inflateZlib(const uint8_t* src, size_t srcLen, std::vector<uint8_t>& dst, size_t maxOutBytes) {
    if (!src || srcLen < 6u) return false;
    const uint8_t cmf = src[0];
    const uint8_t flg = src[1];
    if ((cmf & 0x0Fu) != 8u) return false;
    if (((static_cast<uint16_t>(cmf) << 8) | flg) % 31u != 0u) return false;
    if ((flg & 0x20u) != 0u) return false; // FDICT not used in PNG

    BitReader br{src + 2, srcLen - 2, 0, 0, 0};

    static constexpr int kLenBase[29] = {
        3,4,5,6,7,8,9,10,11,13,15,17,19,23,27,31,
        35,43,51,59,67,83,99,115,131,163,195,227,258
    };
    static constexpr int kLenExtra[29] = {
        0,0,0,0,0,0,0,0,1,1,1,1,2,2,2,2,
        3,3,3,3,4,4,4,4,5,5,5,5,0
    };
    static constexpr int kDistBase[30] = {
        1,2,3,4,5,7,9,13,17,25,33,49,65,97,129,193,
        257,385,513,769,1025,1537,2049,3073,4097,6145,8193,12289,16385,24577
    };
    static constexpr int kDistExtra[30] = {
        0,0,0,0,1,1,2,2,3,3,4,4,5,5,6,6,
        7,7,8,8,9,9,10,10,11,11,12,12,13,13
    };
    static constexpr int kOrder[19] = {
        16,17,18,0,8,7,9,6,10,5,11,4,12,3,13,2,14,1,15
    };

    dst.clear();
    uint32_t bfinal = 0;
    do {
        uint32_t btype = 0;
        if (!br.readBits(1, bfinal) || !br.readBits(2, btype)) return false;

        if (btype == 0u) {
            uint8_t hdr[4];
            if (!br.readAlignedBytes(hdr, 4)) return false;
            const uint16_t len  = static_cast<uint16_t>(hdr[0] | (static_cast<uint16_t>(hdr[1]) << 8));
            const uint16_t nlen = static_cast<uint16_t>(hdr[2] | (static_cast<uint16_t>(hdr[3]) << 8));
            if (static_cast<uint16_t>(len ^ 0xFFFFu) != nlen) return false;
            if (dst.size() + len > maxOutBytes) return false;
            const size_t oldSz = dst.size();
            dst.resize(oldSz + len);
            if (!br.readAlignedBytes(dst.data() + oldSz, len)) return false;
        } else if (btype == 1u || btype == 2u) {
            HuffTable litLenTab, distTab;
            if (btype == 1u) {
                std::array<uint8_t, 288> ll{};
                for (int i = 0; i <= 143; ++i) ll[static_cast<size_t>(i)] = 8;
                for (int i = 144; i <= 255; ++i) ll[static_cast<size_t>(i)] = 9;
                for (int i = 256; i <= 279; ++i) ll[static_cast<size_t>(i)] = 7;
                for (int i = 280; i <= 287; ++i) ll[static_cast<size_t>(i)] = 8;
                std::array<uint8_t, 32> dl{};
                dl.fill(5);
                if (!litLenTab.build(ll.data(), 288) || !distTab.build(dl.data(), 32)) return false;
            } else {
                uint32_t hlit = 0, hdist = 0, hclen = 0;
                if (!br.readBits(5, hlit) || !br.readBits(5, hdist) || !br.readBits(4, hclen)) return false;
                const int nLit  = static_cast<int>(hlit) + 257;
                const int nDist = static_cast<int>(hdist) + 1;
                const int nClen = static_cast<int>(hclen) + 4;
                if (nLit > 286 || nDist > 30) return false;

                std::array<uint8_t, 19> clLens{};
                for (int i = 0; i < nClen; ++i) {
                    uint32_t v = 0;
                    if (!br.readBits(3, v)) return false;
                    clLens[static_cast<size_t>(kOrder[i])] = static_cast<uint8_t>(v);
                }
                HuffTable clTab;
                if (!clTab.build(clLens.data(), 19)) return false;

                std::vector<uint8_t> lengths(static_cast<size_t>(nLit + nDist), 0);
                int idx = 0;
                while (idx < nLit + nDist) {
                    int sym = 0;
                    if (!clTab.decode(br, sym)) return false;
                    if (sym < 16) {
                        lengths[static_cast<size_t>(idx++)] = static_cast<uint8_t>(sym);
                    } else if (sym == 16) {
                        if (idx == 0) return false;
                        uint32_t rep = 0;
                        if (!br.readBits(2, rep)) return false;
                        rep += 3;
                        const uint8_t prev = lengths[static_cast<size_t>(idx - 1)];
                        if (idx + static_cast<int>(rep) > nLit + nDist) return false;
                        for (uint32_t r = 0; r < rep; ++r) lengths[static_cast<size_t>(idx++)] = prev;
                    } else if (sym == 17) {
                        uint32_t rep = 0;
                        if (!br.readBits(3, rep)) return false;
                        rep += 3;
                        if (idx + static_cast<int>(rep) > nLit + nDist) return false;
                        for (uint32_t r = 0; r < rep; ++r) lengths[static_cast<size_t>(idx++)] = 0;
                    } else if (sym == 18) {
                        uint32_t rep = 0;
                        if (!br.readBits(7, rep)) return false;
                        rep += 11;
                        if (idx + static_cast<int>(rep) > nLit + nDist) return false;
                        for (uint32_t r = 0; r < rep; ++r) lengths[static_cast<size_t>(idx++)] = 0;
                    } else {
                        return false;
                    }
                }
                if (!litLenTab.build(lengths.data(), nLit) ||
                    !distTab.build(lengths.data() + nLit, nDist)) {
                    return false;
                }
            }

            while (true) {
                int sym = 0;
                if (!litLenTab.decode(br, sym)) return false;
                if (sym < 256) {
                    if (dst.size() + 1u > maxOutBytes) return false;
                    dst.push_back(static_cast<uint8_t>(sym));
                } else if (sym == 256) {
                    break;
                } else if (sym <= 285) {
                    const int lc = sym - 257;
                    uint32_t extra = 0;
                    if (!br.readBits(kLenExtra[lc], extra)) return false;
                    const size_t length = static_cast<size_t>(kLenBase[lc]) + extra;

                    int dsym = 0;
                    if (!distTab.decode(br, dsym) || dsym >= 30) return false;
                    uint32_t dextra = 0;
                    if (!br.readBits(kDistExtra[dsym], dextra)) return false;
                    const size_t dist = static_cast<size_t>(kDistBase[dsym]) + dextra;
                    if (dist == 0 || dist > dst.size() || dst.size() + length > maxOutBytes) return false;
                    for (size_t k = 0; k < length; ++k) {
                        const uint8_t b = dst[dst.size() - dist];
                        dst.push_back(b);
                    }
                } else {
                    return false;
                }
            }
        } else {
            return false;
        }
    } while (bfinal == 0u);
    return true;
}

inline uint8_t paethPredictor(int a, int b, int c) noexcept {
    const int p  = a + b - c;
    const int pa = std::abs(p - a);
    const int pb = std::abs(p - b);
    const int pc = std::abs(p - c);
    if (pa <= pb && pa <= pc) return static_cast<uint8_t>(a);
    if (pb <= pc) return static_cast<uint8_t>(b);
    return static_cast<uint8_t>(c);
}

} // namespace

Rgba8Image decodePngRgba8(const uint8_t* bytes, size_t size) {
    Rgba8Image img;
    static constexpr uint8_t kPngSig[8] = {0x89, 0x50, 0x4E, 0x47, 0x0D, 0x0A, 0x1A, 0x0A};
    if (!bytes || size < 33u || std::memcmp(bytes, kPngSig, 8u) != 0) {
        img.error = "Invalid or truncated PNG signature";
        return img;
    }

    uint32_t w = 0, h = 0;
    uint8_t bitDepth = 0, colorType = 0, interlace = 0;
    bool gotIhdr = false;
    std::vector<uint8_t> idat, plte, trns;

    size_t pos = 8u;
    while (pos + 12u <= size) {
        const uint32_t chunkLen = readBe32(bytes + pos);
        const uint8_t* ctype    = bytes + pos + 4u;
        pos += 8u;
        if (chunkLen > size - pos || pos + chunkLen + 4u > size) {
            img.error = "Truncated PNG chunk";
            return img;
        }
        const uint8_t* cdata = bytes + pos;
        pos += chunkLen + 4u;

        if (std::memcmp(ctype, "IHDR", 4u) == 0) {
            if (chunkLen < 13u) { img.error = "Truncated IHDR chunk"; return img; }
            w = readBe32(cdata);
            h = readBe32(cdata + 4u);
            bitDepth  = cdata[8];
            colorType = cdata[9];
            const uint8_t comp = cdata[10];
            const uint8_t filt = cdata[11];
            interlace = cdata[12];
            if (w == 0u || h == 0u || w > 16384u || h > 16384u) {
                img.error = "PNG dimensions out of range";
                return img;
            }
            if (comp != 0u || filt != 0u || (interlace != 0u && interlace != 1u)) {
                img.error = "Unsupported PNG compression/filter/interlace method";
                return img;
            }
            gotIhdr = true;
        } else if (std::memcmp(ctype, "PLTE", 4u) == 0) {
            plte.assign(cdata, cdata + chunkLen);
        } else if (std::memcmp(ctype, "tRNS", 4u) == 0) {
            trns.assign(cdata, cdata + chunkLen);
        } else if (std::memcmp(ctype, "IDAT", 4u) == 0) {
            idat.insert(idat.end(), cdata, cdata + chunkLen);
        } else if (std::memcmp(ctype, "IEND", 4u) == 0) {
            break;
        }
    }
    if (!gotIhdr || idat.empty()) {
        img.error = "PNG missing IHDR or IDAT";
        return img;
    }

    uint32_t srcCh = 0;
    switch (colorType) {
        case 0: srcCh = 1u; break;
        case 2: srcCh = 3u; break;
        case 3: srcCh = 1u; break;
        case 4: srcCh = 2u; break;
        case 6: srcCh = 4u; break;
        default: img.error = "Unsupported PNG color type"; return img;
    }
    if (bitDepth != 1u && bitDepth != 2u && bitDepth != 4u && bitDepth != 8u && bitDepth != 16u) {
        img.error = "Unsupported PNG bit depth";
        return img;
    }

    const size_t bpp    = std::max<size_t>(1u, (static_cast<size_t>(srcCh) * bitDepth + 7u) / 8u);
    const size_t maxRaw = (static_cast<size_t>(w) * bpp + 16u) * static_cast<size_t>(h) + 64u;
    std::vector<uint8_t> raw;
    if (!inflateZlib(idat.data(), idat.size(), raw, maxRaw)) {
        img.error = "PNG zlib inflate failed";
        return img;
    }

    img.width          = w;
    img.height         = h;
    img.sourceChannels = (colorType == 3u) ? 4u : srcCh;
    img.sourceBitDepth = bitDepth;
    img.pixels.assign(static_cast<size_t>(w) * static_cast<size_t>(h) * 4u, 255u);

    const bool hasGrayTrns = (colorType == 0u && trns.size() >= 2u);
    const uint16_t trnsGray = hasGrayTrns ? readBe16(trns.data()) : 0u;
    const bool hasRgbTrns  = (colorType == 2u && trns.size() >= 6u);
    const uint16_t trnsR   = hasRgbTrns ? readBe16(trns.data() + 0u) : 0u;
    const uint16_t trnsG   = hasRgbTrns ? readBe16(trns.data() + 2u) : 0u;
    const uint16_t trnsB   = hasRgbTrns ? readBe16(trns.data() + 4u) : 0u;

    auto decodeScanline = [&](const uint8_t* line, uint32_t pw,
                              uint32_t xStart, uint32_t xStep, uint32_t y) {
        const uint8_t mask = static_cast<uint8_t>((1u << bitDepth) - 1u);
        auto getRawSample = [&](size_t sampleIdx) -> uint16_t {
            if (bitDepth == 8u) return line[sampleIdx];
            if (bitDepth == 16u) return readBe16(line + sampleIdx * 2u);
            const size_t bitPos = sampleIdx * bitDepth;
            const uint8_t byteVal = line[bitPos >> 3];
            const int shift = 8 - static_cast<int>(bitDepth) - static_cast<int>(bitPos & 7u);
            return static_cast<uint16_t>((byteVal >> shift) & mask);
        };
        auto to8 = [&](uint16_t rawVal) -> uint8_t {
            if (bitDepth == 8u) return static_cast<uint8_t>(rawVal);
            if (bitDepth == 16u) return static_cast<uint8_t>(rawVal >> 8);
            if (colorType == 3u) return static_cast<uint8_t>(rawVal);
            return static_cast<uint8_t>((static_cast<uint32_t>(rawVal) * 255u) / mask);
        };

        for (uint32_t px = 0; px < pw; ++px) {
            const uint32_t dstX  = xStart + px * xStep;
            const size_t   dstOff = (static_cast<size_t>(y) * w + dstX) * 4u;
            uint8_t r = 0, g = 0, b = 0, a = 255u;
            if (colorType == 0u) {
                const uint16_t rv = getRawSample(px);
                r = g = b = to8(rv);
                a = (hasGrayTrns && rv == trnsGray) ? 0u : 255u;
            } else if (colorType == 2u) {
                const uint16_t rr = getRawSample(static_cast<size_t>(px) * 3u + 0u);
                const uint16_t rg = getRawSample(static_cast<size_t>(px) * 3u + 1u);
                const uint16_t rb = getRawSample(static_cast<size_t>(px) * 3u + 2u);
                r = to8(rr); g = to8(rg); b = to8(rb);
                a = (hasRgbTrns && rr == trnsR && rg == trnsG && rb == trnsB) ? 0u : 255u;
            } else if (colorType == 3u) {
                const uint8_t idx = to8(getRawSample(px));
                if (static_cast<size_t>(idx) * 3u + 2u < plte.size()) {
                    r = plte[static_cast<size_t>(idx) * 3u + 0u];
                    g = plte[static_cast<size_t>(idx) * 3u + 1u];
                    b = plte[static_cast<size_t>(idx) * 3u + 2u];
                }
                a = (idx < trns.size()) ? trns[idx] : 255u;
            } else if (colorType == 4u) {
                r = g = b = to8(getRawSample(static_cast<size_t>(px) * 2u + 0u));
                a = to8(getRawSample(static_cast<size_t>(px) * 2u + 1u));
            } else if (colorType == 6u) {
                r = to8(getRawSample(static_cast<size_t>(px) * 4u + 0u));
                g = to8(getRawSample(static_cast<size_t>(px) * 4u + 1u));
                b = to8(getRawSample(static_cast<size_t>(px) * 4u + 2u));
                a = to8(getRawSample(static_cast<size_t>(px) * 4u + 3u));
            }
            img.pixels[dstOff + 0u] = r;
            img.pixels[dstOff + 1u] = g;
            img.pixels[dstOff + 2u] = b;
            img.pixels[dstOff + 3u] = a;
        }
    };

    auto unfilterPass = [&](size_t& rawOff, uint32_t pw, uint32_t ph,
                            uint32_t xStart, uint32_t xStep, uint32_t yStart, uint32_t yStep) -> bool {
        if (pw == 0u || ph == 0u) return true;
        const size_t stride = (static_cast<size_t>(pw) * srcCh * bitDepth + 7u) / 8u;
        std::vector<uint8_t> prev(stride, 0u);
        std::vector<uint8_t> curr(stride, 0u);
        for (uint32_t py = 0; py < ph; ++py) {
            if (rawOff + 1u + stride > raw.size()) return false;
            const uint8_t ftype = raw[rawOff++];
            const uint8_t* srcRow = raw.data() + rawOff;
            rawOff += stride;
            for (size_t i = 0; i < stride; ++i) {
                const uint8_t x = srcRow[i];
                const uint8_t a = (i >= bpp) ? curr[i - bpp] : 0u;
                const uint8_t b = prev[i];
                const uint8_t c = (i >= bpp) ? prev[i - bpp] : 0u;
                switch (ftype) {
                    case 0: curr[i] = x; break;
                    case 1: curr[i] = static_cast<uint8_t>(x + a); break;
                    case 2: curr[i] = static_cast<uint8_t>(x + b); break;
                    case 3: curr[i] = static_cast<uint8_t>(x + ((int(a) + int(b)) >> 1)); break;
                    case 4: curr[i] = static_cast<uint8_t>(x + paethPredictor(a, b, c)); break;
                    default: return false;
                }
            }
            decodeScanline(curr.data(), pw, xStart, xStep, yStart + py * yStep);
            prev.swap(curr);
        }
        return true;
    };

    size_t rawOff = 0u;
    bool ok = false;
    if (interlace == 0u) {
        ok = unfilterPass(rawOff, w, h, 0u, 1u, 0u, 1u);
    } else {
        static constexpr uint32_t kXStart[7] = {0, 4, 0, 2, 0, 1, 0};
        static constexpr uint32_t kXStep[7]  = {8, 8, 4, 4, 2, 2, 1};
        static constexpr uint32_t kYStart[7] = {0, 0, 4, 0, 2, 0, 1};
        static constexpr uint32_t kYStep[7]  = {8, 8, 8, 4, 4, 2, 2};
        ok = true;
        for (int pass = 0; pass < 7; ++pass) {
            const uint32_t pw = (w > kXStart[pass]) ? ((w - 1u - kXStart[pass]) / kXStep[pass] + 1u) : 0u;
            const uint32_t ph = (h > kYStart[pass]) ? ((h - 1u - kYStart[pass]) / kYStep[pass] + 1u) : 0u;
            if (!unfilterPass(rawOff, pw, ph, kXStart[pass], kXStep[pass], kYStart[pass], kYStep[pass])) {
                ok = false;
                break;
            }
        }
    }
    if (!ok) {
        img.pixels.clear();
        img.width = img.height = 0u;
        img.error = "PNG scanline unfilter failed";
        return img;
    }
    img.ok = true;
    return img;
}

Rgba8Image loadPngRgba8(const std::string& filePath) {
    Rgba8Image img;
    std::ifstream f(filePath, std::ios::binary | std::ios::ate);
    if (!f) {
        img.error = "Cannot open PNG file: " + filePath;
        return img;
    }
    const std::streamsize sz = f.tellg();
    if (sz <= 0) {
        img.error = "Empty or unreadable PNG file: " + filePath;
        return img;
    }
    std::vector<uint8_t> raw(static_cast<size_t>(sz));
    f.seekg(0, std::ios::beg);
    if (!f.read(reinterpret_cast<char*>(raw.data()), sz)) {
        img.error = "Failed reading PNG file: " + filePath;
        return img;
    }
    img = decodePngRgba8(raw.data(), raw.size());
    if (!img.ok && img.error.find(filePath) == std::string::npos) {
        img.error += " (" + filePath + ")";
    }
    return img;
}

bool loadPngRgba8(const std::string& filePath,
                  uint32_t& outWidth,
                  uint32_t& outHeight,
                  std::vector<uint8_t>& outRgba8,
                  std::string* outError) {
    Rgba8Image img = loadPngRgba8(filePath);
    if (!img.ok) {
        outWidth = 0u;
        outHeight = 0u;
        outRgba8.clear();
        if (outError) *outError = img.error;
        return false;
    }
    outWidth  = img.width;
    outHeight = img.height;
    outRgba8  = std::move(img.pixels);
    if (outError) outError->clear();
    return true;
}

} // namespace ae::geo
