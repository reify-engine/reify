// engine/modules/geo/src/content_asset_cache.cpp — Multiprocess Atomic Disk Asset Cache.
// ZERO libm calls, 100% deterministic XXH3-64 keying & checksums.
// Multiprocess safety:
//   - Unique hidden temp file `.<hash>.tmp.<pid>.<tid>.<nonce>` opened with O_CREAT|O_EXCL
//   - Full write loop + fflush/fsync before close
//   - Atomic std::filesystem::rename(tmp, dst); on contention, validates existing entry
//   - Never deletes dst prior to rename (eliminates delete-before-replace race window)

#include "ae/geo/content_asset_cache.hpp"
#include "ae/core/hash.hpp"

#include <atomic>
#include <cerrno>
#include <chrono>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <functional>
#include <thread>

#if defined(_WIN32)
#include <io.h>
#include <process.h>
#else
#include <fcntl.h>
#include <sys/stat.h>
#include <unistd.h>
#endif

namespace ae::geo {

namespace {

constexpr uint64_t kCacheKeySeed     = 0x414543314B4559ULL;
constexpr uint64_t kCachePayloadSeed = 0x41454331504159ULL;
constexpr uint64_t kCacheHeaderSeed  = 0x41454331484452ULL;

std::atomic<uint64_t> g_tmpCounter{1};

uint64_t currentPid() noexcept {
#if defined(_WIN32)
    return static_cast<uint64_t>(::_getpid());
#else
    return static_cast<uint64_t>(::getpid());
#endif
}

uint64_t currentTidHash() noexcept {
    return static_cast<uint64_t>(std::hash<std::thread::id>{}(std::this_thread::get_id()));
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

std::string hexU64(uint64_t v) {
    char buf[17];
    std::snprintf(buf, sizeof(buf), "%016llx", static_cast<unsigned long long>(v));
    return std::string(buf, 16u);
}

enum class ReadStatus : uint8_t { Ok, NotFound, IoError };

ReadStatus readAllBytes(const std::string& path, std::vector<uint8_t>& out) {
    out.clear();
#if !defined(_WIN32)
    const int fd = ::open(path.c_str(), O_RDONLY);
    if (fd < 0) {
        return (errno == ENOENT) ? ReadStatus::NotFound : ReadStatus::IoError;
    }
    struct stat st{};
    if (::fstat(fd, &st) != 0 || st.st_size < 0) {
        ::close(fd);
        return ReadStatus::IoError;
    }
    const size_t total = static_cast<size_t>(st.st_size);
    out.resize(total);
    size_t off = 0;
    while (off < total) {
        const ssize_t n = ::read(fd, out.data() + off, total - off);
        if (n < 0) {
            if (errno == EINTR) continue;
            ::close(fd);
            out.clear();
            return ReadStatus::IoError;
        }
        if (n == 0) {
            ::close(fd);
            out.clear();
            return ReadStatus::IoError;
        }
        off += static_cast<size_t>(n);
    }
    ::close(fd);
    return ReadStatus::Ok;
#else
    std::ifstream f(path, std::ios::binary | std::ios::ate);
    if (!f) {
        std::error_code ec;
        return std::filesystem::exists(path, ec) ? ReadStatus::IoError : ReadStatus::NotFound;
    }
    const std::streamsize sz = f.tellg();
    if (sz < 0) return ReadStatus::IoError;
    out.resize(static_cast<size_t>(sz));
    f.seekg(0, std::ios::beg);
    if (sz > 0 && !f.read(reinterpret_cast<char*>(out.data()), sz)) {
        out.clear();
        return ReadStatus::IoError;
    }
    return ReadStatus::Ok;
#endif
}

bool writeDurableTempFile(const std::filesystem::path& tmpPath,
                          const uint8_t* data,
                          size_t size,
                          bool& outExistsCollision,
                          std::string& outErr) {
    outExistsCollision = false;
#if !defined(_WIN32)
    const int fd = ::open(tmpPath.c_str(), O_WRONLY | O_CREAT | O_EXCL, 0644);
    if (fd < 0) {
        if (errno == EEXIST) {
            outExistsCollision = true;
        } else {
            outErr = "Failed to open unique temp cache file: " + tmpPath.string();
        }
        return false;
    }
    size_t off = 0;
    while (off < size) {
        const ssize_t n = ::write(fd, data + off, size - off);
        if (n < 0) {
            if (errno == EINTR) continue;
            ::close(fd);
            std::error_code ec;
            std::filesystem::remove(tmpPath, ec);
            outErr = "Failed writing temp cache file: " + tmpPath.string();
            return false;
        }
        off += static_cast<size_t>(n);
    }
    if (::fsync(fd) != 0) {
        ::close(fd);
        std::error_code ec;
        std::filesystem::remove(tmpPath, ec);
        outErr = "fsync failed for temp cache file: " + tmpPath.string();
        return false;
    }
    if (::close(fd) != 0) {
        std::error_code ec;
        std::filesystem::remove(tmpPath, ec);
        outErr = "close failed for temp cache file: " + tmpPath.string();
        return false;
    }
    return true;
#else
    FILE* fp = std::fopen(tmpPath.string().c_str(), "wb");
    if (!fp) {
        outErr = "Failed to open temp cache file: " + tmpPath.string();
        return false;
    }
    if (size > 0u && std::fwrite(data, 1u, size, fp) != size) {
        std::fclose(fp);
        std::error_code ec;
        std::filesystem::remove(tmpPath, ec);
        outErr = "Failed writing temp cache file: " + tmpPath.string();
        return false;
    }
    if (std::fflush(fp) != 0 || ::_commit(::_fileno(fp)) != 0 || std::fclose(fp) != 0) {
        std::error_code ec;
        std::filesystem::remove(tmpPath, ec);
        outErr = "Failed flushing temp cache file: " + tmpPath.string();
        return false;
    }
    return true;
#endif
}

} // namespace

const char* cacheAssetKindName(CacheAssetKind kind) noexcept {
    switch (kind) {
        case CacheAssetKind::Mesh:       return "mesh";
        case CacheAssetKind::AnimClip:   return "anim";
        case CacheAssetKind::Texture:    return "tex";
        case CacheAssetKind::GltfBundle: return "gltf";
        case CacheAssetKind::RawBinary:  return "bin";
    }
    return "asset";
}

const char* cacheStatusName(CacheStatus st) noexcept {
    switch (st) {
        case CacheStatus::Error:                  return "error";
        case CacheStatus::Hit:                    return "hit";
        case CacheStatus::MissBuilt:              return "miss_built";
        case CacheStatus::RebuiltAfterCorruption: return "rebuilt_after_corruption";
    }
    return "error";
}

ContentAssetCache::ContentAssetCache(std::string cacheDir)
    : cacheDir_(std::move(cacheDir)) {}

uint64_t ContentAssetCache::hashContentBytes(const uint8_t* data, size_t len, uint64_t optionsSalt) noexcept {
    const uint64_t seed = kCacheKeySeed ^ optionsSalt;
    if (!data || len == 0u) return ae::core::xxh3_64("", 0u, seed);
    return ae::core::xxh3_64(data, len, seed);
}

bool ContentAssetCache::hashFileContent(const std::string& filePath,
                                        uint64_t optionsSalt,
                                        uint64_t& outKey,
                                        std::vector<uint8_t>* outBytes) {
    std::vector<uint8_t> buf;
    if (readAllBytes(filePath, buf) != ReadStatus::Ok) return false;
    outKey = hashContentBytes(buf.data(), buf.size(), optionsSalt);
    if (outBytes) *outBytes = std::move(buf);
    return true;
}

std::string ContentAssetCache::entryPath(CacheAssetKind kind, uint64_t contentKey) const {
    const std::string fname = std::string(cacheAssetKindName(kind)) + "_" + hexU64(contentKey) + ".aecache";
    return (std::filesystem::path(cacheDir_) / fname).string();
}

CacheLookupResult ContentAssetCache::tryReadEntry(CacheAssetKind kind,
                                                  uint64_t contentKey,
                                                  uint64_t optionsSalt) const {
    CacheLookupResult r;
    r.contentKeyXxh3 = contentKey;
    r.cacheFilePath  = entryPath(kind, contentKey);

    std::vector<uint8_t> raw;
    const ReadStatus rs = readAllBytes(r.cacheFilePath, raw);
    if (rs == ReadStatus::NotFound) {
        r.status  = CacheStatus::Error;
        r.message = "cache_miss";
        return r;
    }
    if (rs != ReadStatus::Ok) {
        r.corruptCacheRejected = true;
        r.status  = CacheStatus::Error;
        r.message = "cache_unreadable";
        return r;
    }
    if (raw.size() < kAssetCacheHeader) {
        r.corruptCacheRejected = true;
        r.status  = CacheStatus::Error;
        r.message = "cache_truncated_header";
        return r;
    }

    const uint32_t magic      = getLe32(raw.data() + 0);
    const uint32_t ver        = getLe32(raw.data() + 4);
    const uint32_t storedKind = getLe32(raw.data() + 8);
    const uint32_t reserved   = getLe32(raw.data() + 12);
    const uint64_t storedKey  = getLe64(raw.data() + 16);
    const uint64_t storedSalt = getLe64(raw.data() + 24);
    const uint64_t paySize    = getLe64(raw.data() + 32);
    const uint64_t wantPayH   = getLe64(raw.data() + 40);
    const uint64_t wantHdrH   = getLe64(raw.data() + 48);

    if (magic != kAssetCacheMagic || ver != kAssetCacheVersion || reserved != 0u) {
        r.corruptCacheRejected = true;
        r.status  = CacheStatus::Error;
        r.message = "cache_invalid_magic_or_version";
        return r;
    }
    const uint64_t gotHdrH = ae::core::xxh3_64(raw.data(), 48u, kCacheHeaderSeed);
    if (gotHdrH != wantHdrH) {
        r.corruptCacheRejected = true;
        r.status  = CacheStatus::Error;
        r.message = "cache_header_checksum_mismatch";
        return r;
    }
    if (storedKind != static_cast<uint32_t>(kind) || storedKey != contentKey || storedSalt != optionsSalt) {
        r.corruptCacheRejected = true;
        r.status  = CacheStatus::Error;
        r.message = "cache_key_or_kind_mismatch";
        return r;
    }
    if (paySize > raw.size() - kAssetCacheHeader || kAssetCacheHeader + paySize != raw.size()) {
        r.corruptCacheRejected = true;
        r.status  = CacheStatus::Error;
        r.message = "cache_payload_size_mismatch";
        return r;
    }

    const uint8_t* payPtr = raw.data() + kAssetCacheHeader;
    const uint64_t gotPayH = (paySize == 0u)
        ? ae::core::xxh3_64("", 0u, kCachePayloadSeed)
        : ae::core::xxh3_64(payPtr, static_cast<size_t>(paySize), kCachePayloadSeed);
    if (gotPayH != wantPayH) {
        r.corruptCacheRejected = true;
        r.status  = CacheStatus::Error;
        r.message = "cache_payload_checksum_mismatch";
        return r;
    }

    r.ok          = true;
    r.status      = CacheStatus::Hit;
    r.payloadXxh3 = gotPayH;
    r.payload.assign(payPtr, payPtr + static_cast<size_t>(paySize));
    return r;
}

bool ContentAssetCache::writeEntryAtomic(const std::string& path,
                                         CacheAssetKind kind,
                                         uint64_t contentKey,
                                         uint64_t optionsSalt,
                                         const std::vector<uint8_t>& payload,
                                         uint64_t& outPayloadHash,
                                         std::string& outErr) const {
    const std::filesystem::path dst(path);
    const std::filesystem::path parent = dst.has_parent_path() ? dst.parent_path() : std::filesystem::path(".");
    {
        std::error_code ec;
        std::filesystem::create_directories(parent, ec);
    }

    outPayloadHash = payload.empty()
        ? ae::core::xxh3_64("", 0u, kCachePayloadSeed)
        : ae::core::xxh3_64(payload.data(), payload.size(), kCachePayloadSeed);

    std::vector<uint8_t> raw;
    raw.reserve(kAssetCacheHeader + payload.size());
    putLe32(raw, kAssetCacheMagic);
    putLe32(raw, kAssetCacheVersion);
    putLe32(raw, static_cast<uint32_t>(kind));
    putLe32(raw, 0u);
    putLe64(raw, contentKey);
    putLe64(raw, optionsSalt);
    putLe64(raw, static_cast<uint64_t>(payload.size()));
    putLe64(raw, outPayloadHash);
    const uint64_t hdrHash = ae::core::xxh3_64(raw.data(), 48u, kCacheHeaderSeed);
    putLe64(raw, hdrHash);
    raw.insert(raw.end(), payload.begin(), payload.end());

    const uint64_t pid = currentPid();
    const uint64_t tid = currentTidHash();
    const std::string keyHex = hexU64(contentKey);

    for (int attempt = 0; attempt < 6; ++attempt) {
        const uint64_t nonce = g_tmpCounter.fetch_add(1u, std::memory_order_relaxed);
        const std::string tmpName =
            "." + keyHex + ".tmp." + std::to_string(pid) + "." +
            std::to_string(tid) + "." + std::to_string(nonce);
        const std::filesystem::path tmpPath = parent / tmpName;

        bool collision = false;
        if (!writeDurableTempFile(tmpPath, raw.data(), raw.size(), collision, outErr)) {
            if (collision) continue;
            return false;
        }

        std::error_code ec;
        std::filesystem::rename(tmpPath, dst, ec);
        if (!ec) {
            return true;
        }

        // Always clean up temp file on rename contention so 0 `.tmp` files are left behind
        std::error_code remEc;
        std::filesystem::remove(tmpPath, remEc);

        // If a concurrent process won the race with a valid matching entry, reuse it!
        const CacheLookupResult existing = tryReadEntry(kind, contentKey, optionsSalt);
        if (existing.ok && existing.payloadXxh3 == outPayloadHash) {
            return true;
        }
        outErr = "Atomic rename failed for cache file: " + path + " (" + ec.message() + ")";
    }
    return false;
}

CacheLookupResult ContentAssetCache::getOrBuild(CacheAssetKind kind,
                                                const uint8_t* inputBytes,
                                                size_t inputLen,
                                                uint64_t optionsSalt,
                                                const BuilderFn& builder) {
    const auto t0 = std::chrono::steady_clock::now();
    const uint64_t key = hashContentBytes(inputBytes, inputLen, optionsSalt);

    CacheLookupResult r = tryReadEntry(kind, key, optionsSalt);
    if (r.ok) {
        ++metrics_.hits;
        const auto t1 = std::chrono::steady_clock::now();
        r.elapsedUs = static_cast<double>(
            std::chrono::duration_cast<std::chrono::nanoseconds>(t1 - t0).count()) * 1e-3;
        return r;
    }

    const bool wasCorrupt = r.corruptCacheRejected;
    if (wasCorrupt) {
        ++metrics_.corrupt_rejects;
    } else {
        ++metrics_.misses;
    }

    if (!builder) {
        r.ok      = false;
        r.status  = CacheStatus::Error;
        r.message = "Missing builder callback on cache miss";
        return r;
    }

    std::vector<uint8_t> built;
    if (!builder(inputBytes, inputLen, built)) {
        r.ok      = false;
        r.status  = CacheStatus::Error;
        r.message = "Builder callback failed";
        return r;
    }

    uint64_t payHash = 0;
    std::string writeErr;
    if (!writeEntryAtomic(r.cacheFilePath, kind, key, optionsSalt, built, payHash, writeErr)) {
        ++metrics_.write_errors;
        r.ok      = false;
        r.status  = CacheStatus::Error;
        r.message = writeErr;
        return r;
    }

    ++metrics_.rebuilds;
    const auto t1 = std::chrono::steady_clock::now();
    r.ok                   = true;
    r.status               = wasCorrupt ? CacheStatus::RebuiltAfterCorruption : CacheStatus::MissBuilt;
    r.corruptCacheRejected = wasCorrupt;
    r.payloadXxh3          = payHash;
    r.payload              = std::move(built);
    r.elapsedUs            = static_cast<double>(
        std::chrono::duration_cast<std::chrono::nanoseconds>(t1 - t0).count()) * 1e-3;
    return r;
}

CacheLookupResult ContentAssetCache::getOrBuildFile(CacheAssetKind kind,
                                                    const std::string& inputFilePath,
                                                    uint64_t optionsSalt,
                                                    const BuilderFn& builder) {
    std::vector<uint8_t> inBytes;
    if (readAllBytes(inputFilePath, inBytes) != ReadStatus::Ok) {
        CacheLookupResult r;
        r.ok      = false;
        r.status  = CacheStatus::Error;
        r.message = "Cannot read input file: " + inputFilePath;
        return r;
    }
    return getOrBuild(kind, inBytes.data(), inBytes.size(), optionsSalt, builder);
}

} // namespace ae::geo
