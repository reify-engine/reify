#pragma once
// ae/geo/content_asset_cache.hpp — Content-Hash Atomic Disk Asset Cache (`ae::geo::ContentAssetCache`).
// Keyed strictly by XXH3-64 of input file bytes (+ optionsSalt), completely independent of filename/path/mtime:
//   - 1-bit change in input bytes -> immediate cache MISS & rebuild
//   - Filename rename or mtime change with identical bytes -> immediate cache HIT
//   - Corrupt/truncated/tampered cache file -> automatic rejection + clean atomic rebuild
//   - Atomic `.tmp` -> `rename` writes so partial cache files are never visible
//
// Invariant: ZERO libm calls, 100% deterministic XXH3-64 verification.

#include <cstddef>
#include <cstdint>
#include <functional>
#include <string>
#include <vector>

namespace ae::geo {

inline constexpr uint32_t kAssetCacheMagic   = 0x31434541u; // "AEC1"
inline constexpr uint32_t kAssetCacheVersion = 1u;
inline constexpr size_t   kAssetCacheHeader  = 56u;

enum class CacheAssetKind : uint32_t {
    Mesh       = 1u,
    AnimClip   = 2u,
    Texture    = 3u,
    GltfBundle = 4u,
    RawBinary  = 5u,
};

const char* cacheAssetKindName(CacheAssetKind kind) noexcept;

enum class CacheStatus : uint8_t {
    Error                  = 0,
    Hit                    = 1,
    MissBuilt              = 2,
    RebuiltAfterCorruption = 3,
};

const char* cacheStatusName(CacheStatus st) noexcept;

struct CacheLookupResult {
    bool                 ok                     = false;
    CacheStatus          status                 = CacheStatus::Error;
    uint64_t             contentKeyXxh3         = 0;
    uint64_t             payloadXxh3            = 0;
    bool                 corruptCacheRejected   = false;
    double               elapsedUs              = 0.0;
    std::string          cacheFilePath;
    std::string          message;
    std::vector<uint8_t> payload;
};

struct CacheMetrics {
    uint64_t hits            = 0;
    uint64_t misses          = 0;
    uint64_t corrupt_rejects = 0;
    uint64_t rebuilds        = 0;
    uint64_t write_errors    = 0;
};

class ContentAssetCache {
public:
    explicit ContentAssetCache(std::string cacheDir);

    // Compute canonical XXH3-64 content key directly from raw bytes (independent of filename/mtime).
    static uint64_t hashContentBytes(const uint8_t* data, size_t len, uint64_t optionsSalt = 0ULL) noexcept;

    // Read file bytes and compute content key (ignores filename/path/mtime).
    static bool hashFileContent(const std::string& filePath, uint64_t optionsSalt,
                                uint64_t& outKey, std::vector<uint8_t>* outBytes = nullptr);

    // Deterministic on-disk cache path for (kind, contentKey).
    std::string entryPath(CacheAssetKind kind, uint64_t contentKey) const;

    // Lookup or build processed asset bytes from raw input bytes.
    // `builder` receives `(inputData, inputLen, outProcessedBytes)` and returns true on success.
    using BuilderFn = std::function<bool(const uint8_t* inData, size_t inLen, std::vector<uint8_t>& outPayload)>;

    CacheLookupResult getOrBuild(CacheAssetKind kind,
                                 const uint8_t* inputBytes,
                                 size_t inputLen,
                                 uint64_t optionsSalt,
                                 const BuilderFn& builder);

    // Convenience overload reading raw bytes from `inputFilePath` (path & mtime are ignored for keying!).
    CacheLookupResult getOrBuildFile(CacheAssetKind kind,
                                     const std::string& inputFilePath,
                                     uint64_t optionsSalt,
                                     const BuilderFn& builder);

    // Direct lookup without building (for diagnostics / verification).
    CacheLookupResult tryReadEntry(CacheAssetKind kind, uint64_t contentKey, uint64_t optionsSalt) const;

    const std::string&  cacheDir() const noexcept { return cacheDir_; }
    const CacheMetrics& metrics() const noexcept { return metrics_; }
    void                resetMetrics() noexcept { metrics_ = CacheMetrics{}; }

private:
    bool writeEntryAtomic(const std::string& path,
                          CacheAssetKind kind,
                          uint64_t contentKey,
                          uint64_t optionsSalt,
                          const std::vector<uint8_t>& payload,
                          uint64_t& outPayloadHash,
                          std::string& outErr) const;

    std::string  cacheDir_;
    CacheMetrics metrics_{};
};

} // namespace ae::geo
