#pragma once
// ae/geo/ktx2_loader.hpp — Zero-Dependency Standard Khronos KTX2 v2.0 / BC7 & RGBA8 Mipmap Loader.
// Parses & strictly validates:
//   - 80-byte KTX2 file header + 12-byte magic identifier
//   - Mip level index table (levelCount * 24 bytes)
//   - Data Format Descriptor (DFD) basic block consistency against vkFormat
//   - BC7 (UNORM/SRGB) & RGBA8 (UNORM/SRGB) mip level payload slices & bounds
//
// Invariant: ZERO external decoder libraries, ZERO libm calls, 100% deterministic XXH3-64 hashing.

#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

namespace ae::geo {

inline constexpr uint8_t kKtx2Identifier[12] = {
    0xABu, 0x4Bu, 0x54u, 0x58u, 0x20u, 0x32u,
    0x30u, 0xBBu, 0x0Du, 0x0Au, 0x1Au, 0x0Au
};

inline constexpr size_t kKtx2HeaderBytes     = 80u;
inline constexpr size_t kKtx2LevelIndexBytes = 24u;

// Supported standard Vulkan format IDs in KTX2 header.
enum class Ktx2VkFormat : uint32_t {
    Undefined          = 0u,
    R8G8B8A8_UNORM     = 37u,
    R8G8B8A8_SRGB      = 43u,
    BC7_UNORM_BLOCK    = 145u,
    BC7_SRGB_BLOCK     = 146u,
};

// Khronos DFD color model & transfer constants (KHR_DF_*).
inline constexpr uint32_t kKhrDfModelRgbsda      = 1u;
inline constexpr uint32_t kKhrDfModelBc7         = 166u;
inline constexpr uint32_t kKhrDfTransferLinear   = 1u;
inline constexpr uint32_t kKhrDfTransferSrgb     = 2u;
inline constexpr uint32_t kKhrDfPrimariesBt709   = 1u;

enum class Ktx2ErrorCode : uint8_t {
    Ok                         = 0,
    InvalidMagic               = 1,
    TruncatedHeader            = 2,
    UnsupportedFormat          = 3,
    UnsupportedSupercompression= 4,
    InvalidDimensions          = 5,
    InvalidLevelCount          = 6,
    TruncatedLevelIndex        = 7,
    InvalidDfd                 = 8,
    TruncatedMipData           = 9,
    MipSizeMismatch            = 10,
    FileReadError              = 11,
};

const char* ktx2ErrorCodeName(Ktx2ErrorCode code) noexcept;
const char* ktx2FormatName(Ktx2VkFormat fmt) noexcept;
bool        ktx2FormatIsBc7(Ktx2VkFormat fmt) noexcept;
bool        ktx2FormatIsSrgb(Ktx2VkFormat fmt) noexcept;

// Expected byte size of a single 2D mip level (per face) for supported formats.
size_t ktx2ExpectedMipBytes(Ktx2VkFormat fmt, uint32_t width, uint32_t height, uint32_t faceCount = 1u) noexcept;

struct Ktx2DfdInfo {
    uint32_t totalSize        = 0;
    uint32_t vendorId         = 0;
    uint32_t descriptorType   = 0;
    uint32_t versionNumber    = 0;
    uint32_t blockSize        = 0;
    uint32_t colorModel       = 0;
    uint32_t colorPrimaries   = 0;
    uint32_t transferFunction = 0;
    uint32_t flags            = 0;
    uint8_t  blockDim[4]{};     // Actual texel block dims (1..256), decoded from (dim - 1)
    uint8_t  bytesPlane[8]{};
};

struct Ktx2MipLevel {
    uint32_t             levelIndex             = 0;
    uint32_t             width                  = 0;
    uint32_t             height                 = 0;
    uint64_t             byteOffset             = 0;
    uint64_t             byteLength             = 0;
    uint64_t             uncompressedByteLength = 0;
    uint64_t             dataXxh3_64            = 0;
    std::vector<uint8_t> bytes;
};

struct Ktx2Texture {
    Ktx2VkFormat              vkFormat               = Ktx2VkFormat::Undefined;
    uint32_t                  typeSize               = 0;
    uint32_t                  width                  = 0;
    uint32_t                  height                 = 0;
    uint32_t                  depth                  = 0;
    uint32_t                  layerCount             = 0;
    uint32_t                  faceCount              = 1;
    uint32_t                  levelCount             = 0;
    uint32_t                  supercompressionScheme = 0;
    bool                      isCompressed           = false;
    bool                      isSrgb                 = false;
    Ktx2DfdInfo               dfd{};
    std::vector<Ktx2MipLevel> levels;
    uint64_t                  contentHashXxh3        = 0;
};

struct Ktx2LoadResult {
    bool          ok         = false;
    Ktx2ErrorCode error_code = Ktx2ErrorCode::Ok;
    std::string   message;
    Ktx2Texture   texture;
};

// Parse & validate a KTX2 texture from raw memory bytes.
Ktx2LoadResult loadKtx2Memory(const uint8_t* data, size_t len, const std::string& label = "<memory.ktx2>");

// Parse & validate a KTX2 texture from disk.
Ktx2LoadResult loadKtx2File(const std::string& filePath);

// Encode a spec-compliant KTX2 v2.0 container (80B header + level index + basic DFD + mip payloads).
// `mipPayloads[0]` is base level (width x height); each level i must match ktx2ExpectedMipBytes(fmt, mipW, mipH, faceCount).
std::vector<uint8_t> encodeKtx2(Ktx2VkFormat fmt,
                                uint32_t width,
                                uint32_t height,
                                const std::vector<std::vector<uint8_t>>& mipPayloads,
                                uint32_t faceCount = 1u);

} // namespace ae::geo
