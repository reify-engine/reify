#pragma once
// ae/core/save_format.hpp — Canonical Versioned Atomic Save Format ("LSS2") with "LSS1" Read Compatibility.
// Pure deterministic C++23 codec (ZERO libm calls, ZERO external dependencies, explicit little-endian).
//
// LSS2 Fixed Header (96 bytes):
//   [0..4)   magic                 = "LSS2" (0x3253534C LE)
//   [4..8)   format_version        = 2 (baseline, flags == 0) or 3 (extended flags != 0)
//   [8..16)  total_size            = total encoded byte length
//   [16..20) header_size           = 96
//   [20..24) state_schema_version  = game plugin ABI v3 state_schema_version
//   [24..32) game_id_hash          = XXH3-64(game_id)
//   [32..40) config_hash           = XXH3-64(config_bytes)
//   [40..48) data_pack_hash        = XXH3-64(data_pack_bytes)
//   [48..56) seed                  = deterministic simulation seed
//   [56..64) tick                  = committed simulation tick
//   [64..72) state_hash_64         = state hash at save tick
//   [72..76) elapsed_ms            = simulated elapsed milliseconds
//   [76..80) flags                 = 0 in v2 (strictly enforced); bitmask in v3:
//                                      0x1 = companion host checkpoint binding trailer present
//                                      0x2 = AE_EXEC_PAUSED
//                                      0x4 = AE_EXEC_FINISHED
//   [80..88) payload_xxh3_64       = XXH3-64(payload_bytes)
//   [88..96) header_xxh3_64        = XXH3-64(header[0..88) || identity_and_len_section [|| binding_u64])
// Variable Body:
//   [96..100)  identity_len (u32 LE)
//   [100..100+identity_len) game_identity UTF-8 ("<game_id> <version>")
//   [..+4)     payload_len  (u32 LE)
//   [..+payload_len) opaque plugin state payload bytes
//   [..+8)     host_checkpoint_binding_hash (u64 LE; v3 only, present iff flags & 0x1)

#include "ae/core/hash.hpp"

#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

namespace ae::core {

inline constexpr uint32_t kSaveMagicLss1   = 0x3153534Cu; // "LSS1"
inline constexpr uint32_t kSaveMagicLss2   = 0x3253534Cu; // "LSS2"
inline constexpr uint32_t kSaveLss1Version   = 2u;
inline constexpr uint32_t kSaveLss2Version   = 2u;
inline constexpr uint32_t kSaveLss2VersionV3 = 3u;
inline constexpr size_t   kSaveLss1Header  = 24u;
inline constexpr size_t   kSaveLss2Header  = 96u;
inline constexpr uint32_t kSaveLss2FlagHostCheckpoint = 0x00000001u;
inline constexpr uint32_t kSaveLss2FlagExecPaused     = 0x00000002u;
inline constexpr uint32_t kSaveLss2FlagExecFinished   = 0x00000004u;
inline constexpr uint32_t kSaveLss2KnownFlags =
    kSaveLss2FlagHostCheckpoint | kSaveLss2FlagExecPaused | kSaveLss2FlagExecFinished;

inline constexpr uint64_t kSaveLss1Seed        = 0x4C5353315633ULL;
inline constexpr uint64_t kSaveLss2PayloadSeed = 0x4C535332504159ULL;
inline constexpr uint64_t kSaveLss2HeaderSeed  = 0x4C535332484452ULL;
inline constexpr uint64_t kSaveGameIdHashSeed  = 0x4C535332474944ULL;

enum class SaveContainerFormat : uint8_t {
    Unknown = 0,
    Lss1    = 1,
    Lss2    = 2,
};

enum class SaveParseError : uint8_t {
    Ok                  = 0,
    InvalidMagic        = 1,
    Truncated           = 2,
    UnsupportedFormat   = 3,
    SizeMismatch        = 4,
    HeaderChecksumError = 5,
    PayloadChecksumError= 6,
    CorruptLayout       = 7,
};

inline const char* saveParseErrorCode(SaveParseError err) noexcept {
    switch (err) {
        case SaveParseError::Ok:                   return "OK";
        case SaveParseError::InvalidMagic:         return "SAVE_NOT";
        case SaveParseError::Truncated:            return "SAVE_CUT";
        case SaveParseError::UnsupportedFormat:    return "SAVE_VERSION";
        case SaveParseError::SizeMismatch:         return "SAVE_DAMAGED";
        case SaveParseError::HeaderChecksumError:  return "SAVE_DAMAGED";
        case SaveParseError::PayloadChecksumError: return "SAVE_CHECKSUM_MISMATCH";
        case SaveParseError::CorruptLayout:        return "SAVE_DAMAGED";
    }
    return "SAVE_DAMAGED";
}

// Compute canonical game_id_hash from a game_id or "<game_id> <version>" identity string.
inline uint64_t computeSaveGameIdHash(std::string_view gameIdOrIdentity) noexcept {
    const size_t sp = gameIdOrIdentity.find(' ');
    const std::string_view gid = (sp == std::string_view::npos)
        ? gameIdOrIdentity
        : gameIdOrIdentity.substr(0, sp);
    if (gid.empty()) return 0ULL;
    return xxh3_64(gid.data(), gid.size(), kSaveGameIdHashSeed);
}

struct SaveContainerData {
    SaveContainerFormat  container_format  = SaveContainerFormat::Lss2;
    std::string          game_identity;
    uint32_t             schema_version    = 0;
    uint64_t             game_id_hash      = 0;
    uint64_t             seed              = 0;
    uint64_t             config_xxh3_64    = 0;
    uint64_t             data_pack_xxh3_64 = 0;
    uint64_t             tick              = 0;
    int32_t              elapsed_ms        = 0;
    uint64_t             state_hash_64                = 0;
    uint64_t             payload_xxh3_64              = 0;
    uint64_t             host_checkpoint_binding_hash = 0;
    uint32_t             exec_state                   = 0; // 0=RUNNING, 1=PAUSED, 2=FINISHED (ABI AeExecState)
    std::vector<uint8_t> payload;
};

struct SaveParseResult {
    SaveParseError    error = SaveParseError::Ok;
    std::string       message;
    SaveContainerData data;

    [[nodiscard]] bool ok() const noexcept { return error == SaveParseError::Ok; }
};

namespace detail {

inline void putLeU32(std::vector<uint8_t>& out, uint32_t v) {
    out.push_back(static_cast<uint8_t>(v & 0xFFu));
    out.push_back(static_cast<uint8_t>((v >> 8) & 0xFFu));
    out.push_back(static_cast<uint8_t>((v >> 16) & 0xFFu));
    out.push_back(static_cast<uint8_t>((v >> 24) & 0xFFu));
}

inline void putLeU64(std::vector<uint8_t>& out, uint64_t v) {
    for (int i = 0; i < 8; ++i) {
        out.push_back(static_cast<uint8_t>((v >> (i * 8)) & 0xFFu));
    }
}

inline uint32_t getLeU32(const uint8_t* p) noexcept {
    return static_cast<uint32_t>(p[0]) |
           (static_cast<uint32_t>(p[1]) << 8) |
           (static_cast<uint32_t>(p[2]) << 16) |
           (static_cast<uint32_t>(p[3]) << 24);
}

inline uint64_t getLeU64(const uint8_t* p) noexcept {
    uint64_t v = 0;
    for (int i = 0; i < 8; ++i) {
        v |= (static_cast<uint64_t>(p[i]) << (i * 8));
    }
    return v;
}

} // namespace detail

// Checked canonical LSS2 binary save container encoder (enforces 32-bit wire bounds before allocating).
[[nodiscard]] inline bool encodeSaveLss2Checked(const SaveContainerData& s,
                                                std::vector<uint8_t>& out,
                                                std::string* outError = nullptr) {
    out.clear();
    constexpr uint64_t kMaxWireField = static_cast<uint64_t>(std::numeric_limits<uint32_t>::max());
    if (static_cast<uint64_t>(s.game_identity.size()) > kMaxWireField) {
        if (outError) *outError = "LSS2 game_identity length exceeds uint32 wire limit";
        return false;
    }
    if (static_cast<uint64_t>(s.payload.size()) > kMaxWireField) {
        if (outError) *outError = "LSS2 payload length exceeds uint32 wire limit";
        return false;
    }
    if (s.exec_state > 2u) {
        if (outError) *outError = "LSS2 exec_state exceeds supported committed state range [0..2]";
        return false;
    }
    const bool hasCpBinding = (s.host_checkpoint_binding_hash != 0ULL);
    uint32_t flags = hasCpBinding ? kSaveLss2FlagHostCheckpoint : 0u;
    if (s.exec_state == 1u) {
        flags |= kSaveLss2FlagExecPaused;
    } else if (s.exec_state == 2u) {
        flags |= kSaveLss2FlagExecFinished;
    }
    const uint64_t bindingTrailerSize = hasCpBinding ? 8ULL : 0ULL;
    const uint64_t bodySize = 8ULL + static_cast<uint64_t>(s.game_identity.size()) +
                              static_cast<uint64_t>(s.payload.size()) + bindingTrailerSize;
    const uint64_t totalSize = static_cast<uint64_t>(kSaveLss2Header) + bodySize;
    if (totalSize > static_cast<uint64_t>(std::numeric_limits<size_t>::max())) {
        if (outError) *outError = "LSS2 total encoded size exceeds host address space";
        return false;
    }

    const uint64_t gidHash = (s.game_id_hash != 0ULL)
        ? s.game_id_hash
        : computeSaveGameIdHash(s.game_identity);
    const uint64_t payloadHash = s.payload.empty()
        ? xxh3_64("", 0, kSaveLss2PayloadSeed)
        : xxh3_64(s.payload.data(), s.payload.size(), kSaveLss2PayloadSeed);

    std::vector<uint8_t> body;
    body.reserve(static_cast<size_t>(bodySize));
    detail::putLeU32(body, static_cast<uint32_t>(s.game_identity.size()));
    body.insert(body.end(), s.game_identity.begin(), s.game_identity.end());
    detail::putLeU32(body, static_cast<uint32_t>(s.payload.size()));
    body.insert(body.end(), s.payload.begin(), s.payload.end());
    if (hasCpBinding) {
        detail::putLeU64(body, s.host_checkpoint_binding_hash);
    }

    const uint32_t fmtVersion = (flags != 0u) ? kSaveLss2VersionV3 : kSaveLss2Version;
    out.reserve(static_cast<size_t>(totalSize));
    detail::putLeU32(out, kSaveMagicLss2);
    detail::putLeU32(out, fmtVersion);
    detail::putLeU64(out, totalSize);
    detail::putLeU32(out, static_cast<uint32_t>(kSaveLss2Header));
    detail::putLeU32(out, s.schema_version);
    detail::putLeU64(out, gidHash);
    detail::putLeU64(out, s.config_xxh3_64);
    detail::putLeU64(out, s.data_pack_xxh3_64);
    detail::putLeU64(out, s.seed);
    detail::putLeU64(out, s.tick);
    detail::putLeU64(out, s.state_hash_64);
    detail::putLeU32(out, static_cast<uint32_t>(s.elapsed_ms));
    detail::putLeU32(out, flags);
    detail::putLeU64(out, payloadHash);

    // Header checksum covers header[0..88) + identity section (+ optional 8-byte checkpoint binding trailer).
    const size_t idSectionLen = 4u + s.game_identity.size() + 4u;
    std::vector<uint8_t> hdrCheckBuf;
    hdrCheckBuf.reserve(88u + idSectionLen + static_cast<size_t>(bindingTrailerSize));
    hdrCheckBuf.insert(hdrCheckBuf.end(), out.begin(), out.end());
    hdrCheckBuf.insert(hdrCheckBuf.end(), body.begin(), body.begin() + static_cast<std::ptrdiff_t>(idSectionLen));
    if (hasCpBinding) {
        hdrCheckBuf.insert(hdrCheckBuf.end(),
                           body.end() - 8,
                           body.end());
    }
    const uint64_t headerHash = xxh3_64(hdrCheckBuf.data(), hdrCheckBuf.size(), kSaveLss2HeaderSeed);

    detail::putLeU64(out, headerHash);
    out.insert(out.end(), body.begin(), body.end());
    return true;
}

// Encode canonical LSS2 binary save container.
inline std::vector<uint8_t> encodeSaveLss2(const SaveContainerData& s) {
    std::vector<uint8_t> out;
    std::string err;
    if (!encodeSaveLss2Checked(s, out, &err)) {
        throw std::length_error(err);
    }
    return out;
}

// Encode legacy LSS1 binary save container (for backward-compatibility verification).
inline std::vector<uint8_t> encodeSaveLss1(const SaveContainerData& s) {
    std::vector<uint8_t> body;
    body.reserve(64u + s.game_identity.size() + s.payload.size());
    detail::putLeU32(body, s.schema_version);
    detail::putLeU32(body, static_cast<uint32_t>(s.elapsed_ms));
    detail::putLeU64(body, s.seed);
    detail::putLeU64(body, s.config_xxh3_64);
    detail::putLeU64(body, s.data_pack_xxh3_64);
    detail::putLeU64(body, s.tick);
    detail::putLeU64(body, s.state_hash_64);
    detail::putLeU64(body, static_cast<uint64_t>(s.game_identity.size()));
    body.insert(body.end(), s.game_identity.begin(), s.game_identity.end());
    detail::putLeU64(body, static_cast<uint64_t>(s.payload.size()));
    body.insert(body.end(), s.payload.begin(), s.payload.end());

    const uint64_t hash = xxh3_64(body.data(), body.size(), kSaveLss1Seed);
    std::vector<uint8_t> out;
    out.reserve(kSaveLss1Header + body.size());
    detail::putLeU32(out, kSaveMagicLss1);
    detail::putLeU32(out, kSaveLss1Version);
    detail::putLeU64(out, static_cast<uint64_t>(kSaveLss1Header + body.size()));
    detail::putLeU64(out, hash);
    out.insert(out.end(), body.begin(), body.end());
    return out;
}

// Parse either LSS2 (canonical) or LSS1 (backward-compatible) without throwing.
inline SaveParseResult parseSaveContainer(const uint8_t* data, size_t len, const std::string& label = "<memory>") {
    SaveParseResult res;
    if (!data || len < 4u) {
        res.error = (!data || len == 0u) ? SaveParseError::Truncated : SaveParseError::InvalidMagic;
        res.message = "Save buffer too small or invalid magic in " + label;
        return res;
    }

    const uint32_t magic = detail::getLeU32(data);
    if (magic == kSaveMagicLss2) {
        if (len < kSaveLss2Header) {
            res.error = SaveParseError::Truncated;
            res.message = "Truncated LSS2 header in " + label;
            return res;
        }
        const uint32_t fmtVer    = detail::getLeU32(data + 4);
        const uint64_t totalSize = detail::getLeU64(data + 8);
        const uint32_t hdrSize   = detail::getLeU32(data + 16);
        if ((fmtVer != kSaveLss2Version && fmtVer != kSaveLss2VersionV3) || hdrSize != kSaveLss2Header) {
            res.error = SaveParseError::UnsupportedFormat;
            res.message = "Unsupported LSS2 format/header version (" + std::to_string(fmtVer) + ") in " + label;
            return res;
        }
        if (len < totalSize) {
            res.error = SaveParseError::Truncated;
            res.message = "Truncated LSS2 save (expected " + std::to_string(totalSize) +
                          " bytes, got " + std::to_string(len) + ") in " + label;
            return res;
        }
        if (len > totalSize) {
            res.error = SaveParseError::SizeMismatch;
            res.message = "Trailing bytes in LSS2 save in " + label;
            return res;
        }

        const uint32_t flags       = detail::getLeU32(data + 76);
        const uint64_t wantPayHash = detail::getLeU64(data + 80);
        const uint64_t wantHdrHash = detail::getLeU64(data + 88);
        if (fmtVer == kSaveLss2Version && flags != 0u) {
            res.error = SaveParseError::UnsupportedFormat;
            res.message = "Unsupported non-zero LSS2 v2 flags in " + label;
            return res;
        }
        if (fmtVer == kSaveLss2VersionV3 && flags == 0u) {
            res.error = SaveParseError::UnsupportedFormat;
            res.message = "Unsupported zero LSS2 v3 flags (use format_version 2 for flags == 0) in " + label;
            return res;
        }
        if ((flags & ~kSaveLss2KnownFlags) != 0u) {
            res.error = SaveParseError::UnsupportedFormat;
            res.message = "Unsupported non-zero LSS2 flags in " + label;
            return res;
        }
        if ((flags & kSaveLss2FlagExecPaused) != 0u && (flags & kSaveLss2FlagExecFinished) != 0u) {
            res.error = SaveParseError::CorruptLayout;
            res.message = "Conflicting LSS2 exec_state flags in " + label;
            return res;
        }
        const bool hasCpBinding = ((flags & kSaveLss2FlagHostCheckpoint) != 0u);
        const uint32_t decodedExecState = ((flags & kSaveLss2FlagExecFinished) != 0u)
            ? 2u
            : (((flags & kSaveLss2FlagExecPaused) != 0u) ? 1u : 0u);
        const size_t bindingTrailerLen = hasCpBinding ? 8u : 0u;

        const uint8_t* body = data + kSaveLss2Header;
        const size_t bodyLen = len - kSaveLss2Header;
        if (bodyLen < 8u + bindingTrailerLen) {
            res.error = SaveParseError::Truncated;
            res.message = "Truncated LSS2 variable body in " + label;
            return res;
        }

        const uint32_t idLen = detail::getLeU32(body);
        if (static_cast<size_t>(idLen) > bodyLen - 8u - bindingTrailerLen) {
            res.error = SaveParseError::CorruptLayout;
            res.message = "Corrupt LSS2 identity length in " + label;
            return res;
        }
        const size_t payLenOff = 4u + static_cast<size_t>(idLen);
        const uint32_t payLen  = detail::getLeU32(body + payLenOff);
        const size_t payOff    = payLenOff + 4u;
        if (static_cast<size_t>(payLen) != bodyLen - payOff - bindingTrailerLen) {
            res.error = SaveParseError::CorruptLayout;
            res.message = "Corrupt LSS2 payload length in " + label;
            return res;
        }

        uint64_t cpBindingHash = 0ULL;
        if (hasCpBinding) {
            cpBindingHash = detail::getLeU64(body + payOff + payLen);
            if (cpBindingHash == 0ULL) {
                res.error = SaveParseError::CorruptLayout;
                res.message = "Zero host checkpoint binding hash in flagged LSS2 save in " + label;
                return res;
            }
        }

        // Verify header + identity (+ optional checkpoint binding trailer) integrity first
        std::vector<uint8_t> hdrCheckBuf;
        hdrCheckBuf.reserve(88u + payOff + bindingTrailerLen);
        hdrCheckBuf.insert(hdrCheckBuf.end(), data, data + 88u);
        hdrCheckBuf.insert(hdrCheckBuf.end(), body, body + payOff);
        if (hasCpBinding) {
            hdrCheckBuf.insert(hdrCheckBuf.end(), body + payOff + payLen, body + bodyLen);
        }
        const uint64_t gotHdrHash = xxh3_64(hdrCheckBuf.data(), hdrCheckBuf.size(), kSaveLss2HeaderSeed);
        if (gotHdrHash != wantHdrHash) {
            res.error = SaveParseError::HeaderChecksumError;
            res.message = "LSS2 header XXH3-64 checksum mismatch in " + label;
            return res;
        }

        // Verify payload integrity
        const uint64_t gotPayHash = (payLen == 0u)
            ? xxh3_64("", 0, kSaveLss2PayloadSeed)
            : xxh3_64(body + payOff, payLen, kSaveLss2PayloadSeed);
        if (gotPayHash != wantPayHash) {
            res.error = SaveParseError::PayloadChecksumError;
            res.message = "LSS2 payload XXH3-64 checksum mismatch in " + label;
            return res;
        }

        res.data.container_format             = SaveContainerFormat::Lss2;
        res.data.schema_version               = detail::getLeU32(data + 20);
        res.data.game_id_hash                 = detail::getLeU64(data + 24);
        res.data.config_xxh3_64               = detail::getLeU64(data + 32);
        res.data.data_pack_xxh3_64            = detail::getLeU64(data + 40);
        res.data.seed                         = detail::getLeU64(data + 48);
        res.data.tick                         = detail::getLeU64(data + 56);
        res.data.state_hash_64                = detail::getLeU64(data + 64);
        res.data.elapsed_ms                   = static_cast<int32_t>(detail::getLeU32(data + 72));
        res.data.payload_xxh3_64              = wantPayHash;
        res.data.host_checkpoint_binding_hash = cpBindingHash;
        res.data.exec_state                   = decodedExecState;
        res.data.game_identity.assign(reinterpret_cast<const char*>(body + 4u), idLen);
        res.data.payload.assign(body + payOff, body + payOff + payLen);
        res.error = SaveParseError::Ok;
        return res;
    }

    if (magic == kSaveMagicLss1) {
        if (len < kSaveLss1Header) {
            res.error = SaveParseError::Truncated;
            res.message = "Truncated LSS1 header in " + label;
            return res;
        }
        const uint32_t ver       = detail::getLeU32(data + 4);
        const uint64_t totalSize = detail::getLeU64(data + 8);
        const uint64_t wantHash  = detail::getLeU64(data + 16);
        if (ver != kSaveLss1Version) {
            res.error = SaveParseError::UnsupportedFormat;
            res.message = "Unsupported LSS1 version (" + std::to_string(ver) + ") in " + label;
            return res;
        }
        if (len < totalSize) {
            res.error = SaveParseError::Truncated;
            res.message = "Truncated LSS1 save in " + label;
            return res;
        }
        if (len > totalSize) {
            res.error = SaveParseError::SizeMismatch;
            res.message = "Trailing bytes in LSS1 save in " + label;
            return res;
        }
        const uint8_t* body = data + kSaveLss1Header;
        const size_t bodyLen = len - kSaveLss1Header;
        const uint64_t gotHash = xxh3_64(body, bodyLen, kSaveLss1Seed);
        if (gotHash != wantHash) {
            res.error = SaveParseError::PayloadChecksumError;
            res.message = "LSS1 checksum mismatch in " + label;
            return res;
        }

        size_t pos = 0;
        if (bodyLen < 4u + 4u + 8u * 5u + 8u) {
            res.error = SaveParseError::CorruptLayout;
            res.message = "Corrupt LSS1 layout in " + label;
            return res;
        }
        res.data.container_format  = SaveContainerFormat::Lss1;
        res.data.schema_version    = detail::getLeU32(body + pos); pos += 4;
        res.data.elapsed_ms        = static_cast<int32_t>(detail::getLeU32(body + pos)); pos += 4;
        res.data.seed              = detail::getLeU64(body + pos); pos += 8;
        res.data.config_xxh3_64    = detail::getLeU64(body + pos); pos += 8;
        res.data.data_pack_xxh3_64 = detail::getLeU64(body + pos); pos += 8;
        res.data.tick              = detail::getLeU64(body + pos); pos += 8;
        res.data.state_hash_64     = detail::getLeU64(body + pos); pos += 8;

        const uint64_t idLen = detail::getLeU64(body + pos); pos += 8;
        if (idLen > bodyLen - pos || (bodyLen - pos - static_cast<size_t>(idLen)) < 8u) {
            res.error = SaveParseError::CorruptLayout;
            res.message = "Corrupt LSS1 identity length in " + label;
            return res;
        }
        res.data.game_identity.assign(reinterpret_cast<const char*>(body + pos), static_cast<size_t>(idLen));
        pos += static_cast<size_t>(idLen);

        const uint64_t payLen = detail::getLeU64(body + pos); pos += 8;
        if (payLen != bodyLen - pos) {
            res.error = SaveParseError::CorruptLayout;
            res.message = "Corrupt LSS1 payload length in " + label;
            return res;
        }
        res.data.payload.assign(body + pos, body + pos + static_cast<size_t>(payLen));
        res.data.game_id_hash = computeSaveGameIdHash(res.data.game_identity);
        res.data.payload_xxh3_64 = res.data.payload.empty()
            ? xxh3_64("", 0, kSaveLss2PayloadSeed)
            : xxh3_64(res.data.payload.data(), res.data.payload.size(), kSaveLss2PayloadSeed);
        res.error = SaveParseError::Ok;
        return res;
    }

    res.error = SaveParseError::InvalidMagic;
    res.message = "Not an LSS2 or LSS1 session save: " + label;
    return res;
}

} // namespace ae::core
