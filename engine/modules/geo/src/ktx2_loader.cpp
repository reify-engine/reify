// engine/modules/geo/src/ktx2_loader.cpp — Standard Khronos KTX2 v2.0 / BC7 & RGBA8 Mipmap Loader.
// ZERO external decoder dependencies, ZERO libm calls.

#include "ae/geo/ktx2_loader.hpp"
#include "ae/core/hash.hpp"

#include <algorithm>
#include <cstring>
#include <fstream>
#include <limits>

namespace ae::geo {

namespace {

constexpr uint32_t kMaxTexDim = 16384u;

uint32_t getLe32(const uint8_t* p) noexcept {
    return static_cast<uint32_t>(p[0]) |
           (static_cast<uint32_t>(p[1]) << 8) |
           (static_cast<uint32_t>(p[2]) << 16) |
           (static_cast<uint32_t>(p[3]) << 24);
}

uint64_t getLe64(const uint8_t* p) noexcept {
    uint64_t v = 0;
    for (int i = 0; i < 8; ++i) {
        v |= (static_cast<uint64_t>(p[i]) << (i * 8));
    }
    return v;
}

void putLe16(std::vector<uint8_t>& out, uint16_t v) {
    out.push_back(static_cast<uint8_t>(v & 0xFFu));
    out.push_back(static_cast<uint8_t>((v >> 8) & 0xFFu));
}

void putLe32(std::vector<uint8_t>& out, uint32_t v) {
    out.push_back(static_cast<uint8_t>(v & 0xFFu));
    out.push_back(static_cast<uint8_t>((v >> 8) & 0xFFu));
    out.push_back(static_cast<uint8_t>((v >> 16) & 0xFFu));
    out.push_back(static_cast<uint8_t>((v >> 24) & 0xFFu));
}

void putLe64(std::vector<uint8_t>& out, uint64_t v) {
    for (int i = 0; i < 8; ++i) {
        out.push_back(static_cast<uint8_t>((v >> (i * 8)) & 0xFFu));
    }
}

bool isSupportedFormat(uint32_t rawFmt, Ktx2VkFormat& outFmt) noexcept {
    switch (rawFmt) {
        case 37u:  outFmt = Ktx2VkFormat::R8G8B8A8_UNORM;  return true;
        case 43u:  outFmt = Ktx2VkFormat::R8G8B8A8_SRGB;   return true;
        case 145u: outFmt = Ktx2VkFormat::BC7_UNORM_BLOCK; return true;
        case 146u: outFmt = Ktx2VkFormat::BC7_SRGB_BLOCK;  return true;
        default:   outFmt = Ktx2VkFormat::Undefined;       return false;
    }
}

uint32_t maxMipLevelsForDims(uint32_t w, uint32_t h) noexcept {
    uint32_t m = std::max(w, h);
    uint32_t levels = 1u;
    while (m > 1u) {
        m >>= 1u;
        ++levels;
    }
    return levels;
}

Ktx2LoadResult makeError(Ktx2ErrorCode code, std::string msg) {
    Ktx2LoadResult r;
    r.ok         = false;
    r.error_code = code;
    r.message    = std::move(msg);
    return r;
}

} // namespace

const char* ktx2ErrorCodeName(Ktx2ErrorCode code) noexcept {
    switch (code) {
        case Ktx2ErrorCode::Ok:                          return "OK";
        case Ktx2ErrorCode::InvalidMagic:                return "KTX2_INVALID_MAGIC";
        case Ktx2ErrorCode::TruncatedHeader:             return "KTX2_TRUNCATED_HEADER";
        case Ktx2ErrorCode::UnsupportedFormat:           return "KTX2_UNSUPPORTED_FORMAT";
        case Ktx2ErrorCode::UnsupportedSupercompression: return "KTX2_UNSUPPORTED_SUPERCOMPRESSION";
        case Ktx2ErrorCode::InvalidDimensions:           return "KTX2_INVALID_DIMENSIONS";
        case Ktx2ErrorCode::InvalidLevelCount:           return "KTX2_INVALID_LEVEL_COUNT";
        case Ktx2ErrorCode::TruncatedLevelIndex:         return "KTX2_TRUNCATED_LEVEL_INDEX";
        case Ktx2ErrorCode::InvalidDfd:                  return "KTX2_INVALID_DFD";
        case Ktx2ErrorCode::TruncatedMipData:            return "KTX2_TRUNCATED_MIP_DATA";
        case Ktx2ErrorCode::MipSizeMismatch:             return "KTX2_MIP_SIZE_MISMATCH";
        case Ktx2ErrorCode::FileReadError:               return "KTX2_FILE_READ_ERROR";
    }
    return "KTX2_ERROR";
}

const char* ktx2FormatName(Ktx2VkFormat fmt) noexcept {
    switch (fmt) {
        case Ktx2VkFormat::R8G8B8A8_UNORM:  return "VK_FORMAT_R8G8B8A8_UNORM";
        case Ktx2VkFormat::R8G8B8A8_SRGB:   return "VK_FORMAT_R8G8B8A8_SRGB";
        case Ktx2VkFormat::BC7_UNORM_BLOCK: return "VK_FORMAT_BC7_UNORM_BLOCK";
        case Ktx2VkFormat::BC7_SRGB_BLOCK:  return "VK_FORMAT_BC7_SRGB_BLOCK";
        case Ktx2VkFormat::Undefined:       return "VK_FORMAT_UNDEFINED";
    }
    return "VK_FORMAT_UNKNOWN";
}

bool ktx2FormatIsBc7(Ktx2VkFormat fmt) noexcept {
    return fmt == Ktx2VkFormat::BC7_UNORM_BLOCK || fmt == Ktx2VkFormat::BC7_SRGB_BLOCK;
}

bool ktx2FormatIsSrgb(Ktx2VkFormat fmt) noexcept {
    return fmt == Ktx2VkFormat::BC7_SRGB_BLOCK || fmt == Ktx2VkFormat::R8G8B8A8_SRGB;
}

size_t ktx2ExpectedMipBytes(Ktx2VkFormat fmt, uint32_t width, uint32_t height, uint32_t faceCount) noexcept {
    if (width == 0u || height == 0u || faceCount == 0u) return 0u;
    const uint64_t faces = static_cast<uint64_t>(faceCount);
    if (ktx2FormatIsBc7(fmt)) {
        const uint64_t bx = (static_cast<uint64_t>(width) + 3ULL) / 4ULL;
        const uint64_t by = (static_cast<uint64_t>(height) + 3ULL) / 4ULL;
        return static_cast<size_t>(bx * by * 16ULL * faces);
    }
    if (fmt == Ktx2VkFormat::R8G8B8A8_UNORM || fmt == Ktx2VkFormat::R8G8B8A8_SRGB) {
        return static_cast<size_t>(static_cast<uint64_t>(width) * static_cast<uint64_t>(height) * 4ULL * faces);
    }
    return 0u;
}

Ktx2LoadResult loadKtx2Memory(const uint8_t* data, size_t len, const std::string& label) {
    if (!data || len < 12u) {
        return makeError((!data || len == 0u) ? Ktx2ErrorCode::TruncatedHeader : Ktx2ErrorCode::InvalidMagic,
                         "KTX2 buffer too small or missing identifier: " + label);
    }
    if (std::memcmp(data, kKtx2Identifier, 12u) != 0) {
        return makeError(Ktx2ErrorCode::InvalidMagic, "Invalid KTX2 12-byte identifier in " + label);
    }
    if (len < kKtx2HeaderBytes) {
        return makeError(Ktx2ErrorCode::TruncatedHeader,
                         "Truncated KTX2 80-byte header (" + std::to_string(len) + " bytes) in " + label);
    }

    const uint32_t rawVkFmt   = getLe32(data + 12);
    const uint32_t typeSize   = getLe32(data + 16);
    const uint32_t width      = getLe32(data + 20);
    const uint32_t height     = getLe32(data + 24);
    const uint32_t depth      = getLe32(data + 28);
    const uint32_t layerCount = getLe32(data + 32);
    const uint32_t faceCount  = getLe32(data + 36);
    const uint32_t rawLevels  = getLe32(data + 40);
    const uint32_t supercomp  = getLe32(data + 44);

    const uint32_t dfdOffset  = getLe32(data + 48);
    const uint32_t dfdLength  = getLe32(data + 52);
    const uint32_t kvdOffset  = getLe32(data + 56);
    const uint32_t kvdLength  = getLe32(data + 60);
    const uint64_t sgdOffset  = getLe64(data + 64);
    const uint64_t sgdLength  = getLe64(data + 72);

    Ktx2VkFormat vkFmt = Ktx2VkFormat::Undefined;
    if (!isSupportedFormat(rawVkFmt, vkFmt)) {
        return makeError(Ktx2ErrorCode::UnsupportedFormat,
                         "Unsupported KTX2 vkFormat=" + std::to_string(rawVkFmt) + " in " + label);
    }
    if (typeSize != 1u) {
        return makeError(Ktx2ErrorCode::UnsupportedFormat,
                         "Unexpected KTX2 typeSize=" + std::to_string(typeSize) + " (expected 1) in " + label);
    }
    if (supercomp != 0u) {
        return makeError(Ktx2ErrorCode::UnsupportedSupercompression,
                         "Unsupported KTX2 supercompressionScheme=" + std::to_string(supercomp) + " in " + label);
    }
    if (width == 0u || height == 0u || width > kMaxTexDim || height > kMaxTexDim || depth > 1u) {
        return makeError(Ktx2ErrorCode::InvalidDimensions,
                         "Invalid KTX2 2D dimensions (" + std::to_string(width) + "x" +
                         std::to_string(height) + "x" + std::to_string(depth) + ") in " + label);
    }
    if (layerCount > 1u || (faceCount != 1u && faceCount != 6u)) {
        return makeError(Ktx2ErrorCode::InvalidDimensions,
                         "Unsupported KTX2 layerCount=" + std::to_string(layerCount) +
                         " faceCount=" + std::to_string(faceCount) + " in " + label);
    }

    const uint32_t levelCount = (rawLevels == 0u) ? 1u : rawLevels;
    const uint32_t maxLevels  = maxMipLevelsForDims(width, height);
    if (levelCount > maxLevels) {
        return makeError(Ktx2ErrorCode::InvalidLevelCount,
                         "KTX2 levelCount=" + std::to_string(levelCount) +
                         " exceeds max mip chain (" + std::to_string(maxLevels) + ") in " + label);
    }

    const size_t levelIndexEnd = kKtx2HeaderBytes + static_cast<size_t>(levelCount) * kKtx2LevelIndexBytes;
    if (len < levelIndexEnd) {
        return makeError(Ktx2ErrorCode::TruncatedLevelIndex,
                         "Truncated KTX2 level index table in " + label);
    }

    // Validate optional KVD/SGD ranges don't exceed file bounds
    if (kvdLength > 0u && (static_cast<uint64_t>(kvdOffset) + static_cast<uint64_t>(kvdLength) > len)) {
        return makeError(Ktx2ErrorCode::InvalidDfd, "KTX2 KVD range exceeds file bounds in " + label);
    }
    if (sgdLength > 0u && (sgdOffset > len || sgdLength > len - sgdOffset)) {
        return makeError(Ktx2ErrorCode::InvalidDfd, "KTX2 SGD range exceeds file bounds in " + label);
    }

    // Parse & validate Data Format Descriptor (DFD)
    if (dfdLength < 28u ||
        static_cast<uint64_t>(dfdOffset) < levelIndexEnd ||
        static_cast<uint64_t>(dfdOffset) + static_cast<uint64_t>(dfdLength) > len) {
        return makeError(Ktx2ErrorCode::InvalidDfd,
                         "Invalid or out-of-bounds KTX2 DFD block in " + label);
    }
    const uint8_t* dfdPtr = data + dfdOffset;
    Ktx2DfdInfo dfd{};
    dfd.totalSize = getLe32(dfdPtr + 0);
    if (dfd.totalSize != dfdLength) {
        return makeError(Ktx2ErrorCode::InvalidDfd,
                         "KTX2 DFD totalSize mismatch (" + std::to_string(dfd.totalSize) +
                         " != " + std::to_string(dfdLength) + ") in " + label);
    }
    const uint32_t w0     = getLe32(dfdPtr + 4);
    const uint32_t w1     = getLe32(dfdPtr + 8);
    const uint32_t w2     = getLe32(dfdPtr + 12);
    dfd.vendorId          = w0 & 0x1FFFFu;
    dfd.descriptorType    = (w0 >> 17) & 0x7FFFu;
    dfd.versionNumber     = w1 & 0xFFFFu;
    dfd.blockSize         = (w1 >> 16) & 0xFFFFu;
    dfd.colorModel        = w2 & 0xFFu;
    dfd.colorPrimaries    = (w2 >> 8) & 0xFFu;
    dfd.transferFunction  = (w2 >> 16) & 0xFFu;
    dfd.flags             = (w2 >> 24) & 0xFFu;
    for (int i = 0; i < 4; ++i) {
        dfd.blockDim[i] = static_cast<uint8_t>(static_cast<uint32_t>(dfdPtr[16 + i]) + 1u);
    }
    for (int i = 0; i < 8; ++i) {
        dfd.bytesPlane[i] = dfdPtr[20 + i];
    }

    if (dfd.versionNumber != 2u || dfd.blockSize < 24u || 4u + dfd.blockSize > dfd.totalSize) {
        return makeError(Ktx2ErrorCode::InvalidDfd, "Malformed KTX2 basic DFD block header in " + label);
    }

    // Cross-check DFD block against declared vkFormat
    const bool isBc7  = ktx2FormatIsBc7(vkFmt);
    const bool isSrgb = ktx2FormatIsSrgb(vkFmt);
    const uint32_t wantModel = isBc7 ? kKhrDfModelBc7 : kKhrDfModelRgbsda;
    const uint8_t  wantBdim  = isBc7 ? 4u : 1u;
    const uint8_t  wantBpl   = isBc7 ? 16u : 4u;
    const uint32_t wantXfer  = isSrgb ? kKhrDfTransferSrgb : kKhrDfTransferLinear;

    if (dfd.colorModel != wantModel ||
        dfd.blockDim[0] != wantBdim || dfd.blockDim[1] != wantBdim ||
        dfd.bytesPlane[0] != wantBpl ||
        dfd.transferFunction != wantXfer) {
        return makeError(Ktx2ErrorCode::InvalidDfd,
                         "KTX2 DFD metadata inconsistent with " + std::string(ktx2FormatName(vkFmt)) + " in " + label);
    }

    // Parse & validate every mip level entry + slice payload bytes
    Ktx2LoadResult out;
    out.texture.vkFormat               = vkFmt;
    out.texture.typeSize               = typeSize;
    out.texture.width                  = width;
    out.texture.height                 = height;
    out.texture.depth                  = depth;
    out.texture.layerCount             = layerCount;
    out.texture.faceCount              = faceCount;
    out.texture.levelCount             = levelCount;
    out.texture.supercompressionScheme = supercomp;
    out.texture.isCompressed           = isBc7;
    out.texture.isSrgb                 = isSrgb;
    out.texture.dfd                    = dfd;
    out.texture.levels.reserve(levelCount);

    std::vector<uint8_t> hashBuf;
    hashBuf.reserve(64u + levelCount * 24u);
    putLe32(hashBuf, rawVkFmt);
    putLe32(hashBuf, width);
    putLe32(hashBuf, height);
    putLe32(hashBuf, faceCount);
    putLe32(hashBuf, levelCount);

    for (uint32_t lvl = 0; lvl < levelCount; ++lvl) {
        const uint8_t* li = data + kKtx2HeaderBytes + static_cast<size_t>(lvl) * kKtx2LevelIndexBytes;
        const uint64_t bOff   = getLe64(li + 0);
        const uint64_t bLen   = getLe64(li + 8);
        const uint64_t uncLen = getLe64(li + 16);

        const uint32_t mipW = std::max(1u, width >> lvl);
        const uint32_t mipH = std::max(1u, height >> lvl);
        const size_t expectedBytes = ktx2ExpectedMipBytes(vkFmt, mipW, mipH, faceCount);

        if (bLen != uncLen || bLen != static_cast<uint64_t>(expectedBytes)) {
            return makeError(Ktx2ErrorCode::MipSizeMismatch,
                             "KTX2 mip " + std::to_string(lvl) + " byte size mismatch (got " +
                             std::to_string(bLen) + ", expected " + std::to_string(expectedBytes) + ") in " + label);
        }
        if (bOff < levelIndexEnd || bOff > len || bLen > len - bOff) {
            return makeError(Ktx2ErrorCode::TruncatedMipData,
                             "KTX2 mip " + std::to_string(lvl) + " payload out of bounds in " + label);
        }

        Ktx2MipLevel ml;
        ml.levelIndex             = lvl;
        ml.width                  = mipW;
        ml.height                 = mipH;
        ml.byteOffset             = bOff;
        ml.byteLength             = bLen;
        ml.uncompressedByteLength = uncLen;
        ml.bytes.assign(data + bOff, data + bOff + static_cast<size_t>(bLen));
        ml.dataXxh3_64            = ae::core::xxh3_64(ml.bytes.data(), ml.bytes.size(), 0x4B5458324D4950ULL ^ lvl);

        putLe32(hashBuf, mipW);
        putLe32(hashBuf, mipH);
        putLe64(hashBuf, ml.dataXxh3_64);
        out.texture.levels.push_back(std::move(ml));
    }

    out.texture.contentHashXxh3 = ae::core::xxh3_64(hashBuf.data(), hashBuf.size(), 0x4B545832544558ULL);
    out.ok         = true;
    out.error_code = Ktx2ErrorCode::Ok;
    return out;
}

Ktx2LoadResult loadKtx2File(const std::string& filePath) {
    std::ifstream f(filePath, std::ios::binary | std::ios::ate);
    if (!f) {
        return makeError(Ktx2ErrorCode::FileReadError, "Cannot open KTX2 file: " + filePath);
    }
    const std::streamsize sz = f.tellg();
    if (sz < 0) {
        return makeError(Ktx2ErrorCode::FileReadError, "Cannot stat KTX2 file: " + filePath);
    }
    std::vector<uint8_t> buf(static_cast<size_t>(sz));
    f.seekg(0, std::ios::beg);
    if (sz > 0 && !f.read(reinterpret_cast<char*>(buf.data()), sz)) {
        return makeError(Ktx2ErrorCode::FileReadError, "Failed reading KTX2 file: " + filePath);
    }
    return loadKtx2Memory(buf.data(), buf.size(), filePath);
}

std::vector<uint8_t> encodeKtx2(Ktx2VkFormat fmt,
                                uint32_t width,
                                uint32_t height,
                                const std::vector<std::vector<uint8_t>>& mipPayloads,
                                uint32_t faceCount) {
    if (fmt == Ktx2VkFormat::Undefined) return {};
    if (width == 0u || height == 0u || width > kMaxTexDim || height > kMaxTexDim) return {};
    if (faceCount != 1u && faceCount != 6u) return {};
    if (mipPayloads.empty()) return {};

    const uint32_t levelCount = static_cast<uint32_t>(mipPayloads.size());
    const uint32_t maxLevels  = maxMipLevelsForDims(width, height);
    if (levelCount > maxLevels) return {};

    for (uint32_t lvl = 0u; lvl < levelCount; ++lvl) {
        const uint32_t mipW = std::max(1u, width >> lvl);
        const uint32_t mipH = std::max(1u, height >> lvl);
        const size_t expectedBytes = ktx2ExpectedMipBytes(fmt, mipW, mipH, faceCount);
        if (expectedBytes == 0u || mipPayloads[lvl].size() != expectedBytes) {
            return {};
        }
    }

    const bool isBc7  = ktx2FormatIsBc7(fmt);
    const bool isSrgb = ktx2FormatIsSrgb(fmt);

    // Build basic DFD block: 4B dfdTotalSize + 24B basic header + sample info (16B for BC7, 64B for RGBA8)
    const uint32_t sampleCount   = isBc7 ? 1u : 4u;
    const uint32_t dfdBlockBytes = 24u + sampleCount * 16u;
    const uint32_t dfdTotalSize  = 4u + dfdBlockBytes;

    std::vector<uint8_t> dfd;
    dfd.reserve(dfdTotalSize);
    putLe32(dfd, dfdTotalSize);
    // vendorId=0, descriptorType=0
    putLe32(dfd, 0u);
    // versionNumber=2, descriptorBlockSize=dfdBlockBytes
    putLe32(dfd, 2u | (dfdBlockBytes << 16));
    // colorModel, colorPrimaries=BT709, transferFunction, flags=0
    const uint32_t colorModel = isBc7 ? kKhrDfModelBc7 : kKhrDfModelRgbsda;
    const uint32_t transfer   = isSrgb ? kKhrDfTransferSrgb : kKhrDfTransferLinear;
    putLe32(dfd, (colorModel & 0xFFu) | ((kKhrDfPrimariesBt709 & 0xFFu) << 8) | ((transfer & 0xFFu) << 16));
    // texelBlockDimension[0..3] stored as (dim - 1)
    const uint8_t bd = isBc7 ? 3u : 0u;
    dfd.push_back(bd);
    dfd.push_back(bd);
    dfd.push_back(0u);
    dfd.push_back(0u);
    // bytesPlane[0..7]
    dfd.push_back(isBc7 ? 16u : 4u);
    for (int i = 1; i < 8; ++i) dfd.push_back(0u);

    // Sample descriptors (16 bytes each)
    for (uint32_t s = 0; s < sampleCount; ++s) {
        if (isBc7) {
            putLe16(dfd, 0u);      // bitOffset
            dfd.push_back(127u);   // bitLength - 1 (128 bits)
            dfd.push_back(0u);     // channelType = BC7 color
            putLe32(dfd, 0u);      // samplePosition[0..3]
            putLe32(dfd, 0u);      // sampleLower
            putLe32(dfd, 0xFFFFFFFFu); // sampleUpper
        } else {
            putLe16(dfd, static_cast<uint16_t>(s * 8u));
            dfd.push_back(7u);     // 8 bits
            dfd.push_back(static_cast<uint8_t>(s == 3u ? 15u : s)); // R=0,G=1,B=2,A=15
            putLe32(dfd, 0u);
            putLe32(dfd, 0u);
            putLe32(dfd, 255u);
        }
    }

    const uint32_t dfdOffset = static_cast<uint32_t>(kKtx2HeaderBytes + static_cast<size_t>(levelCount) * kKtx2LevelIndexBytes);
    const size_t alignBytes  = isBc7 ? 16u : 4u;
    auto alignUp = [](size_t v, size_t a) -> size_t {
        return (v + a - 1u) & ~(a - 1u);
    };

    // Per KTX2 spec, mip payloads are stored smallest-to-largest (levelCount-1 down to 0)
    size_t cursor = alignUp(static_cast<size_t>(dfdOffset) + dfd.size(), alignBytes);
    std::vector<uint64_t> levelOffsets(levelCount, 0u);
    for (int lvl = static_cast<int>(levelCount) - 1; lvl >= 0; --lvl) {
        cursor = alignUp(cursor, alignBytes);
        levelOffsets[static_cast<size_t>(lvl)] = static_cast<uint64_t>(cursor);
        cursor += mipPayloads[static_cast<size_t>(lvl)].size();
    }

    std::vector<uint8_t> out;
    out.reserve(cursor);

    // 80-byte KTX2 header
    out.insert(out.end(), kKtx2Identifier, kKtx2Identifier + 12u);
    putLe32(out, static_cast<uint32_t>(fmt));
    putLe32(out, 1u);          // typeSize
    putLe32(out, width);
    putLe32(out, height);
    putLe32(out, 0u);          // pixelDepth
    putLe32(out, 0u);          // layerCount
    putLe32(out, faceCount);
    putLe32(out, levelCount);
    putLe32(out, 0u);          // supercompressionScheme = None
    putLe32(out, dfdOffset);
    putLe32(out, dfdTotalSize);
    putLe32(out, 0u);          // kvdByteOffset
    putLe32(out, 0u);          // kvdByteLength
    putLe64(out, 0u);          // sgdByteOffset
    putLe64(out, 0u);          // sgdByteLength

    // Level index (level 0 .. levelCount-1)
    for (uint32_t lvl = 0; lvl < levelCount; ++lvl) {
        const uint64_t blen = static_cast<uint64_t>(mipPayloads[lvl].size());
        putLe64(out, levelOffsets[lvl]);
        putLe64(out, blen);
        putLe64(out, blen);
    }

    // DFD
    out.insert(out.end(), dfd.begin(), dfd.end());

    // Mip payloads smallest-to-largest
    for (int lvl = static_cast<int>(levelCount) - 1; lvl >= 0; --lvl) {
        const size_t targetOff = static_cast<size_t>(levelOffsets[static_cast<size_t>(lvl)]);
        if (out.size() < targetOff) {
            out.resize(targetOff, 0u);
        }
        const auto& bytes = mipPayloads[static_cast<size_t>(lvl)];
        out.insert(out.end(), bytes.begin(), bytes.end());
    }

    return out;
}

} // namespace ae::geo
