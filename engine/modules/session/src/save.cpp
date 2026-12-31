// engine/modules/session/src/save.cpp — Canonical Atomic Checksummed Save ("LSS2" + "LSS1" compat) & .aei3 Tape I/O.
#include "ae/session/session.hpp"
#include "ae/core/hash.hpp"
#include "ae/core/save_format.hpp"
#include "sha256_internal.hpp"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <limits>
#include <map>
#include <memory>
#include <mutex>
#include <unordered_map>

#ifdef _WIN32
#include <process.h>
#else
#include <fcntl.h>
#include <sys/file.h>
#include <unistd.h>
#endif

namespace ae::session {

const char* saveLoadErrorCodeName(SaveLoadErrorCode c) noexcept {
    switch (c) {
        case SaveLoadErrorCode::Ok:                       return "OK";
        case SaveLoadErrorCode::FileNotFound:             return "FILE_NOT_FOUND";
        case SaveLoadErrorCode::ReadFailed:               return "READ_FAILED";
        case SaveLoadErrorCode::InvalidMagic:             return "SAVE_NOT";
        case SaveLoadErrorCode::Truncated:                return "SAVE_CUT";
        case SaveLoadErrorCode::UnsupportedFormatVersion: return "SAVE_VERSION";
        case SaveLoadErrorCode::ChecksumMismatch:         return "SAVE_CHECKSUM_MISMATCH";
        case SaveLoadErrorCode::CorruptLayout:            return "SAVE_DAMAGED";
        case SaveLoadErrorCode::GameIdMismatch:           return "GAME_ID_MISMATCH";
        case SaveLoadErrorCode::ConfigHashMismatch:       return "CONFIG_HASH_MISMATCH";
        case SaveLoadErrorCode::DataPackHashMismatch:     return "DATAPACK_HASH_MISMATCH";
        case SaveLoadErrorCode::UnsupportedSchemaVersion: return "UNSUPPORTED_SCHEMA_VERSION";
        case SaveLoadErrorCode::MigrationUnavailable:     return "MIGRATION_UNAVAILABLE";
        case SaveLoadErrorCode::PluginRejected:           return "PLUGIN_REJECTED";
        case SaveLoadErrorCode::HostCheckpointRequired:   return "CHECKPOINT_REQUIRED";
    }
    return "UNKNOWN";
}

namespace {

std::vector<uint8_t> readFileBytes(const std::string& path) {
    std::ifstream f(path, std::ios::binary | std::ios::ate);
    if (!f) throw SessionError("FILE_NOT_FOUND", "Cannot open file: " + path, path);
    const std::streamsize sz = f.tellg();
    if (sz < 0) throw SessionError("READ_FAILED", "Cannot stat file: " + path, path);
    std::vector<uint8_t> buf(static_cast<size_t>(sz));
    f.seekg(0, std::ios::beg);
    if (sz > 0 && !f.read(reinterpret_cast<char*>(buf.data()), sz)) {
        throw SessionError("READ_FAILED", "Failed reading file: " + path, path);
    }
    return buf;
}

std::filesystem::path makeUniqueSiblingTempPath(const std::filesystem::path& dst) {
    static std::atomic<uint64_t> sSeq{0u};
    const uint64_t seq = sSeq.fetch_add(1u, std::memory_order_relaxed);
#ifdef _WIN32
    const auto pid = static_cast<unsigned long long>(_getpid());
#else
    const auto pid = static_cast<unsigned long long>(::getpid());
#endif
    const auto stamp = static_cast<unsigned long long>(
        std::chrono::steady_clock::now().time_since_epoch().count());
    const std::string base = dst.filename().string();
    const std::string name = ".reify-tmp-" + (base.empty() ? std::string("out") : base) +
                             "." + std::to_string(pid) + "." + std::to_string(stamp) +
                             "." + std::to_string(seq);
    return dst.parent_path() / name;
}

void writeFileAtomic(const std::string& path, const uint8_t* data, size_t len) {
    std::filesystem::path dst(path);
    {
        std::error_code dirEc;
        if (std::filesystem::is_directory(dst, dirEc)) {
            throw SessionError("WRITE_FAILED", "Target path is a directory: " + path, path);
        }
    }
    if (dst.has_parent_path()) {
        std::error_code ec;
        std::filesystem::create_directories(dst.parent_path(), ec);
    }
    const std::filesystem::path tmpPath = makeUniqueSiblingTempPath(dst);
    {
        std::ofstream f(tmpPath, std::ios::binary | std::ios::trunc);
        if (!f) {
            throw SessionError("WRITE_FAILED", "Cannot open temporary file: " + tmpPath.string(), path);
        }
        if (len > 0) {
            f.write(reinterpret_cast<const char*>(data), static_cast<std::streamsize>(len));
        }
        f.flush();
        if (!f) {
            f.close();
            std::error_code rmEc;
            std::filesystem::remove(tmpPath, rmEc);
            throw SessionError("WRITE_FAILED", "Failed writing temporary file: " + tmpPath.string(), path);
        }
    }
    std::error_code ec;
    std::filesystem::rename(tmpPath, dst, ec);
    if (ec) {
        std::error_code rmEc;
        std::filesystem::remove(tmpPath, rmEc);
        throw SessionError("WRITE_FAILED", "Atomic rename failed: " + ec.message(), path);
    }
}

ae::core::SaveContainerData toContainerData(const SaveV3& s) {
    ae::core::SaveContainerData d;
    d.container_format  = s.container_format;
    d.game_identity     = s.game_identity;
    d.schema_version    = s.schema_version;
    d.game_id_hash      = (s.game_id_hash != 0ULL)
        ? s.game_id_hash
        : ae::core::computeSaveGameIdHash(s.game_identity);
    d.seed              = s.seed;
    d.config_xxh3_64    = s.config_xxh3_64;
    d.data_pack_xxh3_64 = s.data_pack_xxh3_64;
    d.tick              = s.tick;
    d.elapsed_ms        = s.elapsed_ms;
    d.state_hash_64                = s.state_hash_64;
    d.payload_xxh3_64              = s.payload_xxh3_64;
    d.host_checkpoint_binding_hash = s.host_checkpoint_binding_hash;
    d.exec_state                   = s.exec_state;
    d.payload                      = s.payload;
    return d;
}

SaveV3 fromContainerData(ae::core::SaveContainerData&& d) {
    SaveV3 s;
    s.container_format             = d.container_format;
    s.game_identity                = std::move(d.game_identity);
    s.schema_version               = d.schema_version;
    s.game_id_hash                 = d.game_id_hash;
    s.seed                         = d.seed;
    s.config_xxh3_64               = d.config_xxh3_64;
    s.data_pack_xxh3_64            = d.data_pack_xxh3_64;
    s.tick                         = d.tick;
    s.elapsed_ms                   = d.elapsed_ms;
    s.state_hash_64                = d.state_hash_64;
    s.payload_xxh3_64              = d.payload_xxh3_64;
    s.host_checkpoint_binding_hash = d.host_checkpoint_binding_hash;
    s.exec_state                   = d.exec_state;
    s.payload                      = std::move(d.payload);
    return s;
}

} // namespace

// =============================================================================
// SaveV3 ("LSS2" canonical + "LSS1" backward-compat read)
// =============================================================================
std::vector<uint8_t> SaveV3::encode() const {
    return ae::core::encodeSaveLss2(toContainerData(*this));
}

std::vector<uint8_t> SaveV3::encodeLss1() const {
    return ae::core::encodeSaveLss1(toContainerData(*this));
}

SaveV3 SaveV3::parse(const uint8_t* data, size_t len, const std::string& file) {
    ae::core::SaveParseResult r = ae::core::parseSaveContainer(data, len, file);
    if (!r.ok()) {
        throw SessionError(ae::core::saveParseErrorCode(r.error), r.message, file);
    }
    return fromContainerData(std::move(r.data));
}

SaveV3 SaveV3::read(const std::string& file) {
    auto b = readFileBytes(file);
    return parse(b.data(), b.size(), file);
}

void SaveV3::write(const std::string& file) const {
    auto b = encode();
    writeFileAtomic(file, b.data(), b.size());
}

// =============================================================================
// HostCheckpointV3 ("AEHC" v1 companion host pending-queue container)
// =============================================================================
namespace {

inline constexpr uint32_t kHostCheckpointMagic       = 0x43484541u; // "AEHC"
inline constexpr uint32_t kHostCheckpointVersion     = 1u;
inline constexpr size_t   kHostCheckpointHeader      = 40u;
inline constexpr uint64_t kHostCheckpointHashSeed    = 0x414548435631ULL;
inline constexpr uint64_t kHostCheckpointBindingSeed = 0x41454843424E44ULL;

uint64_t computeCompanionBindingHash(const std::vector<uint8_t>& raw) noexcept {
    const uint64_t h = raw.empty()
        ? ae::core::xxh3_64("", 0u, kHostCheckpointBindingSeed)
        : ae::core::xxh3_64(raw.data(), raw.size(), kHostCheckpointBindingSeed);
    return (h != 0ULL) ? h : 1ULL;
}

std::string canonicalizeLockKey(const std::string& lss2Path, const std::string& cpPath) {
    std::error_code ec1, ec2;
    const auto p1 = std::filesystem::weakly_canonical(std::filesystem::absolute(lss2Path, ec1), ec1);
    const auto p2 = std::filesystem::weakly_canonical(std::filesystem::absolute(cpPath, ec2), ec2);
    return p1.string() + "\n" + p2.string();
}

struct HostCheckpointLockGuard {
    std::shared_ptr<std::mutex> mu;
    std::unique_lock<std::mutex> lock;
#ifndef _WIN32
    int fd = -1;
#endif

    HostCheckpointLockGuard(const std::string& lss2Path, const std::string& cpPath, bool exclusive) {
        const std::string key = canonicalizeLockKey(lss2Path, cpPath);
        static std::mutex sMapMu;
        static std::unordered_map<std::string, std::shared_ptr<std::mutex>> sPathLocks;
        {
            std::lock_guard<std::mutex> g(sMapMu);
            auto& entry = sPathLocks[key];
            if (!entry) entry = std::make_shared<std::mutex>();
            mu = entry;
        }
        lock = std::unique_lock<std::mutex>(*mu);
#ifndef _WIN32
        const uint64_t keyHash = ae::core::xxh3_64(key.data(), key.size(), kHostCheckpointBindingSeed);
        char hexBuf[17]{};
        std::snprintf(hexBuf, sizeof(hexBuf), "%016llx", static_cast<unsigned long long>(keyHash));
        std::error_code tec;
        const std::filesystem::path lockDir = std::filesystem::temp_directory_path(tec);
        if (!tec) {
            const std::filesystem::path lockFile = lockDir / (std::string("reify_hostcp_") + hexBuf + ".lock");
            fd = ::open(lockFile.c_str(), O_CREAT | O_RDWR, 0600);
            if (fd >= 0) {
                (void)::flock(fd, exclusive ? LOCK_EX : LOCK_SH);
            }
        }
#else
        (void)exclusive;
#endif
    }

    ~HostCheckpointLockGuard() {
#ifndef _WIN32
        if (fd >= 0) {
            (void)::flock(fd, LOCK_UN);
            ::close(fd);
        }
#endif
    }
};

void putLeU32(std::vector<uint8_t>& out, uint32_t v) {
    out.push_back(static_cast<uint8_t>(v & 0xFFu));
    out.push_back(static_cast<uint8_t>((v >> 8) & 0xFFu));
    out.push_back(static_cast<uint8_t>((v >> 16) & 0xFFu));
    out.push_back(static_cast<uint8_t>((v >> 24) & 0xFFu));
}

void putLeU64(std::vector<uint8_t>& out, uint64_t v) {
    for (int i = 0; i < 8; ++i) {
        out.push_back(static_cast<uint8_t>((v >> (i * 8)) & 0xFFu));
    }
}

uint32_t getLeU32(const uint8_t* p) noexcept {
    return static_cast<uint32_t>(p[0]) |
           (static_cast<uint32_t>(p[1]) << 8) |
           (static_cast<uint32_t>(p[2]) << 16) |
           (static_cast<uint32_t>(p[3]) << 24);
}

uint64_t getLeU64(const uint8_t* p) noexcept {
    uint64_t v = 0u;
    for (int i = 0; i < 8; ++i) {
        v |= (static_cast<uint64_t>(p[i]) << (i * 8));
    }
    return v;
}

} // namespace

std::string HostCheckpointV3::defaultCompanionPath(const std::string& lss2Path) {
    return lss2Path + ".hostcp";
}

std::vector<uint8_t> HostCheckpointV3::encodePendingQueue() const {
    constexpr size_t kMaxU32 = static_cast<size_t>(std::numeric_limits<uint32_t>::max());
    if (pending_paused.size() > kMaxU32) {
        throw SessionError("CHECKPOINT_OVERFLOW", "HostCheckpointV3 pending_paused count exceeds uint32 wire limit");
    }

    std::vector<uint8_t> body;
    for (const auto& item : pending_paused) {
        if (item.payload.size() > kMaxU32) {
            throw SessionError("CHECKPOINT_OVERFLOW", "HostCheckpointV3 command payload exceeds uint32 wire limit");
        }
        AeInputEventV3 clean = item.event;
        clean.payload_offset = 0u;
        clean.payload_len    = static_cast<uint32_t>(item.payload.size());
        const auto* rawEv    = reinterpret_cast<const uint8_t*>(&clean);
        body.insert(body.end(), rawEv, rawEv + sizeof(AeInputEventV3));
        putLeU32(body, static_cast<uint32_t>(item.payload.size()));
        body.insert(body.end(), item.payload.begin(), item.payload.end());
    }

    std::vector<uint8_t> hdrPrefix;
    hdrPrefix.reserve(32u);
    putLeU32(hdrPrefix, kHostCheckpointMagic);
    putLeU32(hdrPrefix, kHostCheckpointVersion);
    putLeU64(hdrPrefix, save.tick);
    putLeU64(hdrPrefix, save.state_hash_64);
    putLeU32(hdrPrefix, static_cast<uint32_t>(pending_paused.size()));
    putLeU32(hdrPrefix, exec_state);

    std::vector<uint8_t> hashInput;
    hashInput.reserve(hdrPrefix.size() + body.size());
    hashInput.insert(hashInput.end(), hdrPrefix.begin(), hdrPrefix.end());
    hashInput.insert(hashInput.end(), body.begin(), body.end());
    const uint64_t digest = ae::core::xxh3_64(hashInput.data(), hashInput.size(), kHostCheckpointHashSeed);

    std::vector<uint8_t> out;
    out.reserve(kHostCheckpointHeader + body.size());
    out.insert(out.end(), hdrPrefix.begin(), hdrPrefix.end());
    putLeU64(out, digest);
    out.insert(out.end(), body.begin(), body.end());
    return out;
}

std::vector<PendingPausedCommandV3> HostCheckpointV3::parsePendingQueue(const uint8_t* data,
                                                                        size_t len,
                                                                        uint64_t expectedTick,
                                                                        uint64_t expectedStateHash,
                                                                        const std::string& label,
                                                                        uint32_t* outExecState) {
    if (!data || len < kHostCheckpointHeader) {
        throw SessionError("CHECKPOINT_CUT", "Truncated host checkpoint companion: " + label, label);
    }
    const uint32_t magic = getLeU32(data);
    if (magic != kHostCheckpointMagic) {
        throw SessionError("CHECKPOINT_NOT", "Invalid host checkpoint companion magic: " + label, label);
    }
    const uint32_t version = getLeU32(data + 4u);
    if (version != kHostCheckpointVersion) {
        throw SessionError("CHECKPOINT_VERSION", "Unsupported host checkpoint companion version: " + label, label);
    }
    const uint64_t tick       = getLeU64(data + 8u);
    const uint64_t stateHash  = getLeU64(data + 16u);
    const uint32_t cmdCount   = getLeU32(data + 24u);
    const uint32_t execState  = getLeU32(data + 28u);
    const uint64_t wantHash   = getLeU64(data + 32u);
    if (execState > AE_EXEC_FINISHED) {
        throw SessionError("CHECKPOINT_DAMAGED", "Invalid exec_state field in host checkpoint: " + label, label);
    }
    if (outExecState) {
        *outExecState = execState;
    }

    std::vector<uint8_t> hashInput;
    hashInput.reserve(32u + (len - kHostCheckpointHeader));
    hashInput.insert(hashInput.end(), data, data + 32u);
    hashInput.insert(hashInput.end(), data + kHostCheckpointHeader, data + len);
    const uint64_t gotHash = ae::core::xxh3_64(hashInput.data(), hashInput.size(), kHostCheckpointHashSeed);
    if (gotHash != wantHash) {
        throw SessionError("CHECKPOINT_TAMPERED", "Host checkpoint companion XXH3-64 mismatch: " + label, label);
    }
    if (tick != expectedTick || stateHash != expectedStateHash) {
        throw SessionError("CHECKPOINT_MISMATCH",
                           "Host checkpoint companion tick/state_hash does not match LSS2 save: " + label, label);
    }

    std::vector<PendingPausedCommandV3> out;
    out.reserve(cmdCount);
    size_t pos = kHostCheckpointHeader;
    for (uint32_t i = 0u; i < cmdCount; ++i) {
        if (len - pos < sizeof(AeInputEventV3) + 4u) {
            throw SessionError("CHECKPOINT_CUT", "Truncated command entry in host checkpoint: " + label, label);
        }
        PendingPausedCommandV3 item{};
        std::memcpy(&item.event, data + pos, sizeof(AeInputEventV3));
        pos += sizeof(AeInputEventV3);
        const uint32_t plLen = getLeU32(data + pos);
        pos += 4u;
        if (static_cast<size_t>(plLen) > len - pos) {
            throw SessionError("CHECKPOINT_CUT", "Truncated command payload in host checkpoint: " + label, label);
        }
        item.payload.assign(data + pos, data + pos + plLen);
        pos += plLen;
        item.event.payload_offset = 0u;
        item.event.payload_len    = plLen;
        out.push_back(std::move(item));
    }
    if (pos != len) {
        throw SessionError("CHECKPOINT_DAMAGED", "Trailing bytes in host checkpoint companion: " + label, label);
    }
    return out;
}

void HostCheckpointV3::write(const std::string& lss2Path, const std::string& companionPath) const {
    const std::string cpPath = companionPath.empty() ? defaultCompanionPath(lss2Path) : companionPath;
    HostCheckpointLockGuard guard(lss2Path, cpPath, true);
    // Always write the digest-bound companion atomically BEFORE writing LSS2 — even when
    // pending_paused is empty — and bind the exact 64-bit companion digest into LSS2 so stale
    // companions at identical (tick, state_hash) or interleaved crashes always fail closed.
    const auto raw = encodePendingQueue();
    SaveV3 boundSave = save;
    boundSave.exec_state                   = exec_state;
    boundSave.host_checkpoint_binding_hash = computeCompanionBindingHash(raw);
    writeFileAtomic(cpPath, raw.data(), raw.size());
    boundSave.write(lss2Path);
}

HostCheckpointV3 HostCheckpointV3::read(const std::string& lss2Path, const std::string& companionPath) {
    const std::string cpPath = companionPath.empty() ? defaultCompanionPath(lss2Path) : companionPath;
    HostCheckpointLockGuard guard(lss2Path, cpPath, false);
    HostCheckpointV3 cp;
    cp.save = SaveV3::read(lss2Path);
    std::error_code exEc;
    if (!std::filesystem::exists(cpPath, exEc)) {
        throw SessionError("CHECKPOINT_MISSING", "Missing host checkpoint companion: " + cpPath, cpPath);
    }
    const auto raw = readFileBytes(cpPath);
    uint32_t parsedExecState = AE_EXEC_RUNNING;
    cp.pending_paused = parsePendingQueue(
        raw.data(), raw.size(), cp.save.tick, cp.save.state_hash_64, cpPath, &parsedExecState);
    if (cp.save.exec_state != parsedExecState) {
        throw SessionError("CHECKPOINT_MISMATCH",
                           "Host checkpoint companion exec_state does not match LSS2 header: " + cpPath,
                           cpPath);
    }
    cp.exec_state = parsedExecState;
    const uint64_t gotBinding = computeCompanionBindingHash(raw);
    if (cp.save.host_checkpoint_binding_hash == 0ULL ||
        cp.save.host_checkpoint_binding_hash != gotBinding) {
        throw SessionError("CHECKPOINT_MISMATCH",
                           "Host checkpoint companion digest does not match LSS2 binding hash: " + cpPath,
                           cpPath);
    }
    return cp;
}

// =============================================================================
// TapeV3 (.aei3 binary compatible with ae_verify writeInputTapeV3 / readInputTapeV3)
// =============================================================================
void TapeV3::write(const std::string& path) const {
    constexpr size_t kMaxU32 = static_cast<size_t>(std::numeric_limits<uint32_t>::max());
    if (events.size() > kMaxU32) {
        throw SessionError("TAPE_OVERFLOW", "TapeV3::write: event_count exceeds uint32 wire limit", path);
    }
    if (payload_bytes.size() > kMaxU32) {
        throw SessionError("TAPE_OVERFLOW", "TapeV3::write: payload_bytes exceeds uint32 wire limit", path);
    }
    AeInputTapeHeaderV3 hdr = header;
    std::memcpy(hdr.magic, AE_INPUT_TAPE_V3_MAGIC, 8);
    hdr.version       = AE_INPUT_TAPE_V3_VERSION;
    hdr.layout_hash   = ae_abi_v3_compute_layout_hash();
    hdr.event_count   = static_cast<uint32_t>(events.size());
    hdr.payload_bytes = static_cast<uint32_t>(payload_bytes.size());
    if (hdr.speed_num == 0u && hdr.speed_den == 0u) {
        hdr.speed_num = 1u;
        hdr.speed_den = 1u;
    }
    const auto spErr = ae::core::validateHostSpeedV3(hdr.speed_num, hdr.speed_den);
    if (!spErr.ok) {
        throw SessionError("TAPE_DAMAGED", "TapeV3::write: invalid header speed: " + spErr.message, path);
    }

    detail::Sha256 h;
    if (!events.empty()) h.update(events.data(), events.size() * sizeof(AeInputEventV3));
    if (!payload_bytes.empty()) h.update(payload_bytes.data(), payload_bytes.size());
    auto dig = h.finalBytes();
    std::memcpy(hdr.events_sha256, dig.data(), 32);

    std::vector<uint8_t> raw;
    raw.resize(sizeof(hdr) + events.size() * sizeof(AeInputEventV3) + payload_bytes.size());
    std::memcpy(raw.data(), &hdr, sizeof(hdr));
    if (!events.empty()) {
        std::memcpy(raw.data() + sizeof(hdr), events.data(), events.size() * sizeof(AeInputEventV3));
    }
    if (!payload_bytes.empty()) {
        std::memcpy(raw.data() + sizeof(hdr) + events.size() * sizeof(AeInputEventV3),
                    payload_bytes.data(), payload_bytes.size());
    }
    writeFileAtomic(path, raw.data(), raw.size());
}

TapeV3 TapeV3::parse(const uint8_t* data, size_t len, const std::string& label) {
    if (!data || len < sizeof(AeInputTapeHeaderV3)) {
        throw SessionError("TAPE_CUT", "Truncated AEI3 tape header: " + label, label);
    }
    TapeV3 t;
    std::memcpy(&t.header, data, sizeof(AeInputTapeHeaderV3));
    if (std::memcmp(t.header.magic, AE_INPUT_TAPE_V3_MAGIC, 8) != 0) {
        throw SessionError("TAPE_NOT", "Invalid AEI3 tape magic: " + label, label);
    }
    if (t.header.version != AE_INPUT_TAPE_V3_VERSION) {
        throw SessionError("ABI_VERSION_MISMATCH", "Unsupported AEI3 tape version: " + label, label);
    }
    if (t.header.layout_hash != ae_abi_v3_compute_layout_hash()) {
        throw SessionError("ABI_VERSION_MISMATCH", "AEI3 layout_hash mismatch: " + label, label);
    }
    const auto spErr = ae::core::validateHostSpeedV3(t.header.speed_num, t.header.speed_den);
    if (!spErr.ok) {
        throw SessionError("TAPE_DAMAGED", "Invalid AEI3 tape speed (" + label + "): " + spErr.message, label);
    }
    const uint64_t evBytes64 = static_cast<uint64_t>(t.header.event_count) * sizeof(AeInputEventV3);
    const uint64_t plBytes64 = static_cast<uint64_t>(t.header.payload_bytes);
    const uint64_t wantTotal = static_cast<uint64_t>(sizeof(AeInputTapeHeaderV3)) + evBytes64 + plBytes64;
    if (wantTotal != static_cast<uint64_t>(len)) {
        throw SessionError("TAPE_DAMAGED", "AEI3 tape byte length mismatch: " + label, label);
    }
    const size_t evBytes = static_cast<size_t>(evBytes64);
    const size_t plBytes = static_cast<size_t>(plBytes64);
    t.events.resize(t.header.event_count);
    if (evBytes > 0) {
        std::memcpy(t.events.data(), data + sizeof(AeInputTapeHeaderV3), evBytes);
    }
    t.payload_bytes.resize(plBytes);
    if (plBytes > 0) {
        std::memcpy(t.payload_bytes.data(), data + sizeof(AeInputTapeHeaderV3) + evBytes, plBytes);
    }
    for (size_t i = 0; i < t.events.size(); ++i) {
        const auto& ev = t.events[i];
        if (ev.payload_len > 0u) {
            const uint64_t endOff = static_cast<uint64_t>(ev.payload_offset) + static_cast<uint64_t>(ev.payload_len);
            if (endOff > plBytes64) {
                throw SessionError("TAPE_DAMAGED",
                                   "AEI3 event payload out of bounds at event " + std::to_string(i) + ": " + label,
                                   label);
            }
        }
    }
    detail::Sha256 h;
    if (evBytes > 0) h.update(t.events.data(), evBytes);
    if (plBytes > 0) h.update(t.payload_bytes.data(), plBytes);
    auto dig = h.finalBytes();
    if (std::memcmp(dig.data(), t.header.events_sha256, 32) != 0) {
        throw SessionError("TAPE_TAMPERED", "AEI3 events_sha256 mismatch: " + label, label);
    }
    return t;
}

TapeV3 TapeV3::read(const std::string& path) {
    auto b = readFileBytes(path);
    return parse(b.data(), b.size(), path);
}

// =============================================================================
// StreamingTapeWriterV3 (O(1)-RAM fixed-chunk .aei3 writer)
// =============================================================================
StreamingTapeWriterV3::StreamingTapeWriterV3(const std::string& stagingPrefixPath)
    : evTmpPath_(stagingPrefixPath + ".events.tmp"),
      plTmpPath_(stagingPrefixPath + ".payload.tmp") {
    std::filesystem::path dst(evTmpPath_);
    if (dst.has_parent_path()) {
        std::error_code ec;
        std::filesystem::create_directories(dst.parent_path(), ec);
    }
    evFile_ = std::fopen(evTmpPath_.c_str(), "w+b");
    if (!evFile_) {
        throw SessionError("WRITE_FAILED", "Cannot open tape event staging file: " + evTmpPath_, evTmpPath_);
    }
    plFile_ = std::fopen(plTmpPath_.c_str(), "w+b");
    if (!plFile_) {
        std::fclose(evFile_);
        evFile_ = nullptr;
        cleanupTempFiles();
        throw SessionError("WRITE_FAILED", "Cannot open tape payload staging file: " + plTmpPath_, plTmpPath_);
    }
    evBuf_.assign(kChunkBufferBytes, 0u);
    plBuf_.assign(kChunkBufferBytes, 0u);
    evBuf_.clear();
    plBuf_.clear();
}

StreamingTapeWriterV3::~StreamingTapeWriterV3() {
    if (evFile_) {
        std::fclose(evFile_);
        evFile_ = nullptr;
    }
    if (plFile_) {
        std::fclose(plFile_);
        plFile_ = nullptr;
    }
    cleanupTempFiles();
}

void StreamingTapeWriterV3::cleanupTempFiles() noexcept {
    std::error_code ec;
    if (!evTmpPath_.empty()) std::filesystem::remove(evTmpPath_, ec);
    if (!plTmpPath_.empty()) std::filesystem::remove(plTmpPath_, ec);
}

size_t StreamingTapeWriterV3::bufferAllocatedBytes() const noexcept {
    return evBuf_.capacity() + plBuf_.capacity();
}

void StreamingTapeWriterV3::flushEvents() {
    if (evBuf_.empty()) return;
    if (std::fwrite(evBuf_.data(), 1u, evBuf_.size(), evFile_) != evBuf_.size()) {
        throw SessionError("WRITE_FAILED", "Failed flushing tape events staging buffer: " + evTmpPath_, evTmpPath_);
    }
    evBuf_.clear();
}

void StreamingTapeWriterV3::flushPayloads() {
    if (plBuf_.empty()) return;
    if (std::fwrite(plBuf_.data(), 1u, plBuf_.size(), plFile_) != plBuf_.size()) {
        throw SessionError("WRITE_FAILED", "Failed flushing tape payload staging buffer: " + plTmpPath_, plTmpPath_);
    }
    plBuf_.clear();
}

void StreamingTapeWriterV3::flush() {
    flushEvents();
    flushPayloads();
    if (evFile_ && std::fflush(evFile_) != 0) {
        throw SessionError("WRITE_FAILED", "Failed fflush on tape events staging file: " + evTmpPath_, evTmpPath_);
    }
    if (plFile_ && std::fflush(plFile_) != 0) {
        throw SessionError("WRITE_FAILED", "Failed fflush on tape payload staging file: " + plTmpPath_, plTmpPath_);
    }
}

void StreamingTapeWriterV3::appendEvent(const AeInputEventV3& ev, const uint8_t* payload, uint32_t payloadLen) {
    if (payloadLen > 0u && payload == nullptr) {
        throw SessionError("INPUT_INVALID",
                           "StreamingTapeWriterV3::appendEvent: null payload with non-zero length", evTmpPath_);
    }
    constexpr uint64_t kMaxU32 = static_cast<uint64_t>(std::numeric_limits<uint32_t>::max());
    if (eventCount_ >= kMaxU32) {
        throw SessionError("TAPE_OVERFLOW",
                           "StreamingTapeWriterV3::appendEvent: event_count exceeds uint32 wire limit", evTmpPath_);
    }
    if (static_cast<uint64_t>(payloadLen) > kMaxU32 - payloadBytes_) {
        throw SessionError("TAPE_OVERFLOW",
                           "StreamingTapeWriterV3::appendEvent: payload_bytes exceeds uint32 wire limit", plTmpPath_);
    }

    AeInputEventV3 stored = ev;
    if (payloadLen > 0u) {
        stored.payload_offset = static_cast<uint32_t>(payloadBytes_);
        stored.payload_len    = payloadLen;
        size_t off = 0u;
        while (off < payloadLen) {
            if (plBuf_.size() >= kChunkBufferBytes) flushPayloads();
            const size_t space = kChunkBufferBytes - plBuf_.size();
            const size_t take  = std::min(space, static_cast<size_t>(payloadLen) - off);
            plBuf_.insert(plBuf_.end(), payload + off, payload + off + take);
            off += take;
        }
        payloadBytes_ += payloadLen;
    } else {
        stored.payload_offset = 0u;
        stored.payload_len    = 0u;
    }

    if (evBuf_.size() + sizeof(AeInputEventV3) > kChunkBufferBytes) {
        flushEvents();
    }
    const auto* raw = reinterpret_cast<const uint8_t*>(&stored);
    evBuf_.insert(evBuf_.end(), raw, raw + sizeof(AeInputEventV3));
    ++eventCount_;
}

void StreamingTapeWriterV3::writeTo(const AeInputTapeHeaderV3& headerTemplate, const std::string& outPath) {
    flush();

    constexpr uint64_t kMaxU32 = static_cast<uint64_t>(std::numeric_limits<uint32_t>::max());
    if (eventCount_ > kMaxU32 || payloadBytes_ > kMaxU32) {
        throw SessionError("TAPE_OVERFLOW", "StreamingTapeWriterV3::writeTo: counts exceed uint32 wire limit", outPath);
    }

    AeInputTapeHeaderV3 hdr = headerTemplate;
    std::memcpy(hdr.magic, AE_INPUT_TAPE_V3_MAGIC, 8);
    hdr.version       = AE_INPUT_TAPE_V3_VERSION;
    hdr.layout_hash   = ae_abi_v3_compute_layout_hash();
    hdr.event_count   = static_cast<uint32_t>(eventCount_);
    hdr.payload_bytes = static_cast<uint32_t>(payloadBytes_);
    if (hdr.speed_num == 0u && hdr.speed_den == 0u) {
        hdr.speed_num = 1u;
        hdr.speed_den = 1u;
    }
    const auto spErr = ae::core::validateHostSpeedV3(hdr.speed_num, hdr.speed_den);
    if (!spErr.ok) {
        throw SessionError("TAPE_DAMAGED", "StreamingTapeWriterV3::writeTo: invalid header speed: " + spErr.message, outPath);
    }

    // Pass 1: Stream SHA-256 over staged events + payloads using fixed 64 KiB chunk buffer
    std::vector<uint8_t> ioBuf(kChunkBufferBytes);
    detail::Sha256 sha;

    auto hashFile = [&](FILE* f, uint64_t expectedBytes, const std::string& label) {
        std::rewind(f);
        uint64_t rem = expectedBytes;
        while (rem > 0u) {
            const size_t want = static_cast<size_t>(std::min<uint64_t>(ioBuf.size(), rem));
            const size_t got  = std::fread(ioBuf.data(), 1u, want, f);
            if (got != want) {
                throw SessionError("READ_FAILED", "Short read from staging file: " + label, label);
            }
            sha.update(ioBuf.data(), got);
            rem -= got;
        }
    };

    const uint64_t evTotalBytes = eventCount_ * sizeof(AeInputEventV3);
    hashFile(evFile_, evTotalBytes, evTmpPath_);
    hashFile(plFile_, payloadBytes_, plTmpPath_);
    const auto dig = sha.finalBytes();
    std::memcpy(hdr.events_sha256, dig.data(), 32u);

    // Pass 2: Atomic write [Header | Events | Payloads] via fixed 64 KiB chunks
    std::filesystem::path dst(outPath);
    {
        std::error_code dirEc;
        if (std::filesystem::is_directory(dst, dirEc)) {
            throw SessionError("WRITE_FAILED", "Target tape path is a directory: " + outPath, outPath);
        }
    }
    if (dst.has_parent_path()) {
        std::error_code ec;
        std::filesystem::create_directories(dst.parent_path(), ec);
    }
    const std::filesystem::path tmpPath = makeUniqueSiblingTempPath(dst);
    const std::string partPath = tmpPath.string();
    FILE* outF = std::fopen(partPath.c_str(), "wb");
    if (!outF) {
        throw SessionError("WRITE_FAILED", "Cannot open temporary tape file: " + partPath, outPath);
    }
    auto closeOut = [&]() {
        if (outF) {
            std::fclose(outF);
            outF = nullptr;
        }
    };
    auto abortOut = [&]() {
        closeOut();
        std::error_code rmEc;
        std::filesystem::remove(tmpPath, rmEc);
    };

    if (std::fwrite(&hdr, 1u, sizeof(hdr), outF) != sizeof(hdr)) {
        abortOut();
        throw SessionError("WRITE_FAILED", "Failed writing AEI3 header: " + partPath, outPath);
    }

    auto copyFile = [&](FILE* srcF, uint64_t totalBytes, const std::string& label) {
        std::rewind(srcF);
        uint64_t rem = totalBytes;
        while (rem > 0u) {
            const size_t want = static_cast<size_t>(std::min<uint64_t>(ioBuf.size(), rem));
            const size_t got  = std::fread(ioBuf.data(), 1u, want, srcF);
            if (got != want || std::fwrite(ioBuf.data(), 1u, got, outF) != got) {
                abortOut();
                throw SessionError("WRITE_FAILED", "Failed streaming staging file to output: " + label, outPath);
            }
            rem -= got;
        }
    };

    copyFile(evFile_, evTotalBytes, evTmpPath_);
    copyFile(plFile_, payloadBytes_, plTmpPath_);
    if (std::fflush(outF) != 0) {
        abortOut();
        throw SessionError("WRITE_FAILED", "Failed flushing temporary tape file: " + partPath, outPath);
    }
    closeOut();

    // Seek staging files back to EOF in case caller appends more events later
    std::fseek(evFile_, 0, SEEK_END);
    std::fseek(plFile_, 0, SEEK_END);

    std::error_code ec;
    std::filesystem::rename(tmpPath, dst, ec);
    if (ec) {
        std::error_code rmEc;
        std::filesystem::remove(tmpPath, rmEc);
        throw SessionError("WRITE_FAILED", "Atomic rename failed for tape: " + ec.message(), outPath);
    }
}

void StreamingTapeWriterV3::writeTailTo(const AeInputTapeHeaderV3& headerTemplate,
                                        uint64_t baseTick,
                                        const std::string& outPath) {
    flush();

    constexpr uint64_t kMaxU32 = static_cast<uint64_t>(std::numeric_limits<uint32_t>::max());
    if (baseTick > kMaxU32 || eventCount_ > kMaxU32 || payloadBytes_ > kMaxU32) {
        throw SessionError("TAPE_OVERFLOW", "StreamingTapeWriterV3::writeTailTo: counts/baseTick exceed uint32 wire limit", outPath);
    }

    AeInputTapeHeaderV3 hdr = headerTemplate;
    std::memcpy(hdr.magic, AE_INPUT_TAPE_V3_MAGIC, 8);
    hdr.version       = AE_INPUT_TAPE_V3_VERSION;
    hdr.layout_hash   = ae_abi_v3_compute_layout_hash();
    hdr.event_count   = static_cast<uint32_t>(eventCount_);
    hdr.payload_bytes = static_cast<uint32_t>(payloadBytes_);
    hdr._pad0         = static_cast<uint32_t>(baseTick);
    if (hdr.speed_num == 0u && hdr.speed_den == 0u) {
        hdr.speed_num = 1u;
        hdr.speed_den = 1u;
    }
    const auto spErr = ae::core::validateHostSpeedV3(hdr.speed_num, hdr.speed_den);
    if (!spErr.ok) {
        throw SessionError("TAPE_DAMAGED", "StreamingTapeWriterV3::writeTailTo: invalid header speed: " + spErr.message, outPath);
    }

    const uint64_t maxAbsTick = baseTick + static_cast<uint64_t>(hdr.tick_count);
    const size_t evChunkCap = std::max<size_t>(1u, kChunkBufferBytes / sizeof(AeInputEventV3));
    std::vector<AeInputEventV3> evChunk(evChunkCap);
    std::vector<AeInputEventV3> keptChunk;
    keptChunk.reserve(evChunkCap);
    std::vector<uint8_t>        plBuf(kChunkBufferBytes);

    // Pass 1: Compute SHA-256 over rebased events (tick -= baseTick) within [baseTick, maxAbsTick] + raw payloads.
    // Skip any uncommitted future host-control speed events beyond maxAbsTick so WAL replay never sees out-of-range ticks.
    detail::Sha256 sha;
    std::rewind(evFile_);
    uint64_t remEv = eventCount_;
    uint64_t keptEvCount = 0u;
    while (remEv > 0u) {
        const size_t take = static_cast<size_t>(std::min<uint64_t>(evChunkCap, remEv));
        if (std::fread(evChunk.data(), sizeof(AeInputEventV3), take, evFile_) != take) {
            throw SessionError("READ_FAILED", "Short read from event staging file: " + evTmpPath_, evTmpPath_);
        }
        keptChunk.clear();
        for (size_t i = 0u; i < take; ++i) {
            if (evChunk[i].tick < baseTick) {
                throw SessionError("TAPE_DAMAGED", "StreamingTapeWriterV3::writeTailTo: event tick < baseTick", outPath);
            }
            if (evChunk[i].tick > maxAbsTick) {
                continue;
            }
            AeInputEventV3 rel = evChunk[i];
            rel.tick -= baseTick;
            keptChunk.push_back(rel);
        }
        if (!keptChunk.empty()) {
            sha.update(keptChunk.data(), keptChunk.size() * sizeof(AeInputEventV3));
            keptEvCount += keptChunk.size();
        }
        remEv -= take;
    }
    hdr.event_count = static_cast<uint32_t>(keptEvCount);
    std::rewind(plFile_);
    uint64_t remPl = payloadBytes_;
    while (remPl > 0u) {
        const size_t take = static_cast<size_t>(std::min<uint64_t>(plBuf.size(), remPl));
        if (std::fread(plBuf.data(), 1u, take, plFile_) != take) {
            throw SessionError("READ_FAILED", "Short read from payload staging file: " + plTmpPath_, plTmpPath_);
        }
        sha.update(plBuf.data(), take);
        remPl -= take;
    }
    const auto dig = sha.finalBytes();
    std::memcpy(hdr.events_sha256, dig.data(), 32u);

    // Pass 2: Atomic write [Header | Rebased Events | Payloads]
    std::filesystem::path dst(outPath);
    {
        std::error_code dirEc;
        if (std::filesystem::is_directory(dst, dirEc)) {
            throw SessionError("WRITE_FAILED", "Target tail tape path is a directory: " + outPath, outPath);
        }
    }
    if (dst.has_parent_path()) {
        std::error_code ec;
        std::filesystem::create_directories(dst.parent_path(), ec);
    }
    const std::filesystem::path tmpPath = makeUniqueSiblingTempPath(dst);
    const std::string partPath = tmpPath.string();
    FILE* outF = std::fopen(partPath.c_str(), "wb");
    if (!outF) {
        throw SessionError("WRITE_FAILED", "Cannot open temporary tail tape file: " + partPath, outPath);
    }
    auto closeOut = [&]() {
        if (outF) {
            std::fclose(outF);
            outF = nullptr;
        }
    };
    auto abortOut = [&]() {
        closeOut();
        std::error_code rmEc;
        std::filesystem::remove(tmpPath, rmEc);
    };
    if (std::fwrite(&hdr, 1u, sizeof(hdr), outF) != sizeof(hdr)) {
        abortOut();
        throw SessionError("WRITE_FAILED", "Failed writing AEI3 tail header: " + partPath, outPath);
    }
    std::rewind(evFile_);
    remEv = eventCount_;
    while (remEv > 0u) {
        const size_t take = static_cast<size_t>(std::min<uint64_t>(evChunkCap, remEv));
        if (std::fread(evChunk.data(), sizeof(AeInputEventV3), take, evFile_) != take) {
            abortOut();
            throw SessionError("READ_FAILED", "Short read from event staging file: " + evTmpPath_, outPath);
        }
        keptChunk.clear();
        for (size_t i = 0u; i < take; ++i) {
            if (evChunk[i].tick > maxAbsTick) {
                continue;
            }
            AeInputEventV3 rel = evChunk[i];
            rel.tick -= baseTick;
            keptChunk.push_back(rel);
        }
        if (!keptChunk.empty() &&
            std::fwrite(keptChunk.data(), sizeof(AeInputEventV3), keptChunk.size(), outF) != keptChunk.size()) {
            abortOut();
            throw SessionError("WRITE_FAILED", "Failed writing rebased events: " + partPath, outPath);
        }
        remEv -= take;
    }
    std::rewind(plFile_);
    remPl = payloadBytes_;
    while (remPl > 0u) {
        const size_t take = static_cast<size_t>(std::min<uint64_t>(plBuf.size(), remPl));
        if (std::fread(plBuf.data(), 1u, take, plFile_) != take ||
            std::fwrite(plBuf.data(), 1u, take, outF) != take) {
            abortOut();
            throw SessionError("WRITE_FAILED", "Failed streaming payload to tail tape: " + partPath, outPath);
        }
        remPl -= take;
    }
    if (std::fflush(outF) != 0) {
        abortOut();
        throw SessionError("WRITE_FAILED", "Failed flushing temporary tail tape file: " + partPath, outPath);
    }
    closeOut();

    std::fseek(evFile_, 0, SEEK_END);
    std::fseek(plFile_, 0, SEEK_END);

    std::error_code ec;
    std::filesystem::rename(tmpPath, dst, ec);
    if (ec) {
        std::error_code rmEc;
        std::filesystem::remove(tmpPath, rmEc);
        throw SessionError("WRITE_FAILED", "Atomic rename failed for tail tape: " + ec.message(), outPath);
    }
}

// =============================================================================
// Atomic LSS2 Save Snapshot + .aei3 WAL Tape Tail Recovery
// =============================================================================
SaveWalReplayResult replaySaveWithWalBytesV3(std::shared_ptr<PluginV3> plugin,
                                             const uint8_t* saveBytes,
                                             size_t saveLen,
                                             const uint8_t* walBytes,
                                             size_t walLen,
                                             const std::vector<uint8_t>& configBytes,
                                             const std::vector<uint8_t>& dataPackBytes,
                                             const SaveWalReplayOptions& opts,
                                             StepperV3* liveStepper,
                                             const std::string& saveLabel,
                                             const std::string& walLabel) {
    SaveWalReplayResult out;
    auto fail = [&](std::string code, std::string msg) -> SaveWalReplayResult {
        out.ok         = false;
        out.error_code = std::move(code);
        out.message    = std::move(msg);
        return out;
    };

    if (!plugin) {
        return fail("REQUEST_BAD", "replaySaveWithWalBytesV3: plugin is null");
    }
    if (!saveBytes || saveLen == 0u) {
        return fail("SAVE_CUT", "Empty baseline save bytes: " + saveLabel);
    }
    if (!walBytes || walLen == 0u) {
        return fail("TAPE_CUT", "Empty WAL tape bytes: " + walLabel);
    }

    // 1. Parse and verify .aei3 WAL tape container & header BEFORE touching any live state.
    TapeV3 walTape;
    try {
        walTape = TapeV3::parse(walBytes, walLen, walLabel);
    } catch (const SessionError& e) {
        return fail(e.code, e.what());
    } catch (const std::exception& e) {
        return fail("TAPE_DAMAGED", e.what());
    }

    const uint64_t actualCfgHash = configBytes.empty()
        ? 0ULL : ae::core::xxh3_64(configBytes.data(), configBytes.size(), 0ULL);
    const uint64_t actualDpHash  = dataPackBytes.empty()
        ? 0ULL : ae::core::xxh3_64(dataPackBytes.data(), dataPackBytes.size(), 0ULL);

    ae::core::TapeHeaderValidationOptions hdrOpts{};
    hdrOpts.is_legacy_v1            = false;
    hdrOpts.enforce_identity_and_hz = true;
    hdrOpts.enforce_config_datapack = opts.save_opts.strictConfigAndDataPackHash;
    hdrOpts.tape_label              = walLabel;
    const auto hdrErr = ae::core::validateTapeHeaderV3(
        plugin->spec(), walTape.header, actualCfgHash, actualDpHash, hdrOpts, nullptr);
    if (!hdrErr.ok) {
        return fail(hdrErr.code, hdrErr.message);
    }

    // 2. Parse baseline save metadata and load it atomically into an ISOLATED staging StepperV3.
    SaveV3 parsedSave;
    try {
        parsedSave = SaveV3::parse(saveBytes, saveLen, saveLabel);
    } catch (const SessionError& e) {
        return fail(e.code, e.what());
    } catch (const std::exception& e) {
        return fail("SAVE_DAMAGED", e.what());
    }

    if (parsedSave.host_checkpoint_binding_hash != 0ULL) {
        return fail("CHECKPOINT_REQUIRED",
                    "Baseline save requires its bound .hostcp companion checkpoint (load via HostCheckpointV3)");
    }

    if (opts.strict_seed_match && parsedSave.seed != walTape.header.seed) {
        return fail("SEED_MISMATCH",
                    "Baseline save seed (" + std::to_string(parsedSave.seed) +
                        ") != WAL tape seed (" + std::to_string(walTape.header.seed) + ")");
    }

    const uint64_t baseTick = parsedSave.tick;
    out.base_tick           = baseTick;

    // 3. Validate WAL replay plan BEFORE allocating plugin state or invoking create_v3.
    ae::core::ReplayPlanRequest planReq{};
    planReq.header           = walTape.header;
    if (opts.has_speed_override) {
        AeHostSpeedV3 validatedOverride{};
        const auto spErr = ae::core::validateHostSpeedV3(opts.speed_override, &validatedOverride);
        if (!spErr.ok) {
            return fail(spErr.code, spErr.message);
        }
        planReq.header.speed_num = validatedOverride.speed_num;
        planReq.header.speed_den = validatedOverride.speed_den;
    }
    planReq.events           = walTape.events.empty() ? nullptr : walTape.events.data();
    planReq.event_count      = walTape.events.size();
    planReq.has_resume_save  = true;
    planReq.resume_base_tick = baseTick;
    switch (opts.tick_mode) {
        case WalTickMode::Auto:     planReq.address_mode = ae::core::ReplayAddressMode::Auto; break;
        case WalTickMode::Absolute: planReq.address_mode = ae::core::ReplayAddressMode::Absolute; break;
        case WalTickMode::Relative: planReq.address_mode = ae::core::ReplayAddressMode::Relative; break;
    }
    planReq.has_tick_limit = opts.has_tick_limit;
    planReq.tick_limit     = opts.tick_limit;
    planReq.is_legacy_v1   = false;
    planReq.tape_label     = walLabel;

    ae::core::ReplayPlan plan{};
    const auto planErr = ae::core::planReplay(planReq, plan);
    if (!planErr.ok) {
        return fail(planErr.code, planErr.message);
    }

    std::unique_ptr<StepperV3> staging;
    try {
        staging = std::make_unique<StepperV3>(plugin, parsedSave.seed, configBytes, dataPackBytes);
    } catch (const SessionError& e) {
        return fail(e.code, e.what());
    } catch (const std::exception& e) {
        return fail("RULES_FAILED", e.what());
    }

    const SaveLoadResult slr = staging->loadSaveAtomic(saveBytes, saveLen, saveLabel, opts.save_opts);
    if (!slr.ok) {
        return fail(saveLoadErrorCodeName(slr.error_code), slr.message);
    }

    out.migrated            = slr.migrated;
    out.from_schema_version = slr.from_schema_version;
    out.to_schema_version   = slr.to_schema_version;

    // Bucket normalized events by absolute tick in [baseTick .. plan.declared_end].
    struct RawEv {
        AeInputEventV3       ev{};
        std::vector<uint8_t> payload;
    };
    std::map<uint64_t, std::vector<RawEv>> byTick;
    AeHostSpeedV3 curSpeed = plan.initial_speed;

    for (const auto& srcEv : walTape.events) {
        uint64_t absTick = srcEv.tick;
        if (plan.resolved_mode == ae::core::ReplayAddressMode::Relative) {
            absTick = plan.event_offset + srcEv.tick;
        } else {
            if (srcEv.tick < baseTick) {
                // Prefix events prior to baseline save tick: still track host speed changes up to baseTick.
                if (srcEv.source == kSourceHostControl && srcEv.action == kHostActionSpeed) {
                    const auto decErr = ae::core::decodeTapeSpeedEventV3(srcEv, curSpeed);
                    if (!decErr.ok) return fail(decErr.code, decErr.message);
                }
                continue;
            }
        }
        RawEv re{};
        re.ev = srcEv;
        re.ev.tick = absTick;
        if (srcEv.payload_len > 0u) {
            re.payload.assign(walTape.payload_bytes.data() + srcEv.payload_offset,
                              walTape.payload_bytes.data() + srcEv.payload_offset + srcEv.payload_len);
        }
        byTick[absTick].push_back(std::move(re));
    }

    // 4. Canonical replay of WAL ticks [baseTick .. plan.limit_end) on the isolated staging stepper.
    detail::Sha256 stateChain;
    detail::Sha256 cmdChain;
    detail::Sha256 audioChain;
    detail::Sha256 pcmChain;
    uint64_t accepted = 0u;
    uint64_t rejected = 0u;
    uint64_t executed = 0u;

    auto hashCmdResult = [&](const AeCommandResultV3& r) {
        cmdChain.update(&r, sizeof(r));
        if (r.status == AE_CMD_ACCEPTED) ++accepted;
        else ++rejected;
        out.command_results.push_back(r);
    };

    out.summaries.reserve(static_cast<size_t>(plan.planned_ticks));
    if (opts.capture_observables) {
        out.audio_events_per_tick.reserve(static_cast<size_t>(plan.planned_ticks));
    }

    bool haltedWhilePaused = false;
    bool haltedFinished    = (staging->lastCommitted().exec_state == AE_EXEC_FINISHED);
    const AeHostSpeedV3 initialTailSpeed = curSpeed;
    std::vector<AeInputEventV3> recordedTailEvents;
    std::vector<uint8_t>        recordedTailPayload;
    auto appendRecordedTailEvent = [&](uint64_t absTick, const AeInputEventV3& ev,
                                       const std::vector<uint8_t>& pl) {
        if (!opts.capture_recorded_tail) return;
        AeInputEventV3 outEv = ev;
        outEv.tick = absTick - baseTick;
        if (!pl.empty()) {
            outEv.payload_offset = static_cast<uint32_t>(recordedTailPayload.size());
            outEv.payload_len    = static_cast<uint32_t>(pl.size());
            recordedTailPayload.insert(recordedTailPayload.end(), pl.begin(), pl.end());
        } else {
            outEv.payload_offset = 0u;
            outEv.payload_len    = 0u;
        }
        recordedTailEvents.push_back(outEv);
    };

    try {
        if (haltedFinished) {
            for (const auto& kv : byTick) {
                for (const auto& rem : kv.second) {
                    const bool isHostSpeed =
                        (rem.ev.source == kSourceHostControl && rem.ev.action == kHostActionSpeed);
                    if (!isHostSpeed) {
                        out.finished         = true;
                        out.stopped_reason   = "finished";
                        out.replayed_ticks   = 0u;
                        out.final_tick       = staging->lastCommitted().tick;
                        out.final_state_hash = staging->lastCommitted().state_hash_64;
                        return fail("INPUT_AFTER_FINISH",
                                    "Executable input at tick " + std::to_string(kv.first) +
                                        " remains after baseline save reached AE_EXEC_FINISHED at tick " +
                                        std::to_string(staging->lastCommitted().tick));
                    }
                }
            }
        }
        for (uint64_t absTick = baseTick; !haltedFinished && absTick < plan.limit_end; ++absTick) {
            std::vector<AeInputEventV3> tickEvents;
            std::vector<uint8_t>        tickPayload;
            std::vector<RawEv>          boundaryRecEvents;
            auto it = byTick.find(absTick);
            if (it != byTick.end()) {
                for (const auto& re : it->second) {
                    if (re.ev.source == kSourceHostControl && re.ev.action == kHostActionSpeed) {
                        const auto decErr = ae::core::decodeTapeSpeedEventV3(re.ev, curSpeed);
                        if (!decErr.ok) return fail(decErr.code, decErr.message);
                        if (opts.capture_recorded_tail) boundaryRecEvents.push_back(re);
                    } else if ((re.ev.flags & kFlagWhilePaused) != 0u) {
                        AeInputEventV3 clean = re.ev;
                        clean.flags &= ~kFlagWhilePaused;
                        clean.payload_offset = 0u;
                        clean.payload_len    = static_cast<uint32_t>(re.payload.size());
                        AeCommandResultV3 res{};
                        const bool appliedImmediate = staging->applyPausedCommand(
                            clean,
                            re.payload.empty() ? nullptr : re.payload.data(),
                            static_cast<uint32_t>(re.payload.size()),
                            res);
                        if (opts.capture_recorded_tail) boundaryRecEvents.push_back(re);
                        // Hash ONLY immediate outcomes here; queued commands are executed & hashed once on resume.
                        if (appliedImmediate) {
                            hashCmdResult(res);
                        }
                    } else {
                        AeInputEventV3 clean = re.ev;
                        clean.payload_offset = static_cast<uint32_t>(tickPayload.size());
                        clean.payload_len    = static_cast<uint32_t>(re.payload.size());
                        tickPayload.insert(tickPayload.end(), re.payload.begin(), re.payload.end());
                        tickEvents.push_back(clean);
                    }
                }
            }

            if (curSpeed.speed_num == 0u) {
                for (const auto& bre : boundaryRecEvents) {
                    appendRecordedTailEvent(absTick, bre.ev, bre.payload);
                }
                haltedWhilePaused = true;
                break;
            }
            if (opts.capture_recorded_tail && it != byTick.end()) {
                for (const auto& re : it->second) {
                    appendRecordedTailEvent(absTick, re.ev, re.payload);
                }
            }

            staging->begin(tickEvents, tickPayload, curSpeed);
            CommittedStepV3 committed = staging->commit();
            ++executed;

            stateChain.update(&committed.summary, sizeof(committed.summary));
            out.summaries.push_back(committed.summary);
            for (const auto& r : committed.commandResults) {
                hashCmdResult(r);
            }
            if (!committed.audioEvents.empty()) {
                audioChain.update(committed.audioEvents.data(),
                                  committed.audioEvents.size() * sizeof(AeAudioEventV3));
            }
            if (!committed.audioPcm.empty()) {
                pcmChain.update(committed.audioPcm.data(),
                                committed.audioPcm.size() * sizeof(float));
            }
            if (opts.capture_observables) {
                out.audio_events_per_tick.push_back(std::move(committed.audioEvents));
            }

            // Enforce AE_EXEC_FINISHED boundary identically to SessionV3: no further transitions allowed,
            // and any remaining executable inputs after the finished tick fail closed with INPUT_AFTER_FINISH.
            if (committed.summary.exec_state == AE_EXEC_FINISHED) {
                for (auto itRem = byTick.upper_bound(absTick); itRem != byTick.end(); ++itRem) {
                    for (const auto& rem : itRem->second) {
                        const bool isHostSpeed =
                            (rem.ev.source == kSourceHostControl && rem.ev.action == kHostActionSpeed);
                        if (!isHostSpeed) {
                            out.finished       = true;
                            out.stopped_reason = "finished";
                            out.replayed_ticks = executed;
                            out.final_tick     = committed.summary.tick;
                            out.final_state_hash = committed.summary.state_hash_64;
                            return fail("INPUT_AFTER_FINISH",
                                        "Executable input at tick " + std::to_string(itRem->first) +
                                            " remains after simulation reached AE_EXEC_FINISHED at tick " +
                                            std::to_string(committed.summary.tick));
                        }
                    }
                }
                haltedFinished = true;
                break;
            }
        }

        // Trailing boundary events at exact plan.declared_end (applied only when full declared tail completed).
        if (!haltedWhilePaused && !haltedFinished && plan.limit_end == plan.declared_end) {
            auto itEnd = byTick.find(plan.declared_end);
            if (itEnd != byTick.end()) {
                for (const auto& re : itEnd->second) {
                    if (re.ev.source == kSourceHostControl && re.ev.action == kHostActionSpeed) {
                        const auto decErr = ae::core::decodeTapeSpeedEventV3(re.ev, curSpeed);
                        if (!decErr.ok) return fail(decErr.code, decErr.message);
                        appendRecordedTailEvent(plan.declared_end, re.ev, re.payload);
                    } else if ((re.ev.flags & kFlagWhilePaused) != 0u) {
                        AeInputEventV3 clean = re.ev;
                        clean.flags &= ~kFlagWhilePaused;
                        clean.payload_offset = 0u;
                        clean.payload_len    = static_cast<uint32_t>(re.payload.size());
                        AeCommandResultV3 res{};
                        const bool appliedImmediate = staging->applyPausedCommand(
                            clean,
                            re.payload.empty() ? nullptr : re.payload.data(),
                            static_cast<uint32_t>(re.payload.size()),
                            res);
                        appendRecordedTailEvent(plan.declared_end, re.ev, re.payload);
                        if (appliedImmediate) {
                            hashCmdResult(res);
                        }
                    } else {
                        return fail("TAPE_DAMAGED",
                                    "Ordinary input event at terminal WAL boundary tick " +
                                        std::to_string(plan.declared_end) + " cannot execute");
                    }
                }
            }
        }
    } catch (const SessionError& e) {
        return fail(e.code, e.what());
    } catch (const std::exception& e) {
        return fail("WAL_REPLAY_FAILED", e.what());
    }

    // 5. Capture final staged host checkpoint and atomically commit into optional `liveStepper` ONLY on 100% success.
    // Refuse standalone SaveV3 output when unconsumed paused commands remain unless caller captures HostCheckpointV3
    // or commits directly into a liveStepper.
    HostCheckpointV3 finalCp = staging->saveHostCheckpoint();
    if (!finalCp.pending_paused.empty() && liveStepper == nullptr && !opts.allow_unconsumed_paused_queue) {
        out.pending_paused_count = finalCp.pending_paused.size();
        out.pending_paused       = finalCp.pending_paused;
        return fail("SAVE_PENDING_QUEUE_NONEMPTY",
                    "WAL replay ended with " + std::to_string(finalCp.pending_paused.size()) +
                        " unconsumed paused command(s) that cannot be represented in a standalone LSS2 save; "
                        "provide liveStepper or enable allow_unconsumed_paused_queue to capture HostCheckpointV3");
    }
    std::optional<TapeV3> recordedTail;
    if (opts.capture_recorded_tail) {
        if (baseTick > std::numeric_limits<uint32_t>::max()) {
            return fail("TAPE_DAMAGED",
                        "Base tick " + std::to_string(baseTick) +
                            " exceeds AEI3 uint32 base-tick wire limit");
        }
        if (executed > std::numeric_limits<uint32_t>::max()) {
            return fail("TAPE_DAMAGED",
                        "Executed tick count " + std::to_string(executed) +
                            " exceeds AEI3 uint32 tick_count wire limit");
        }
        if (recordedTailEvents.size() > std::numeric_limits<uint32_t>::max() ||
            recordedTailPayload.size() > std::numeric_limits<uint32_t>::max()) {
            return fail("TAPE_DAMAGED",
                        "Recorded tail events or payload exceeds AEI3 uint32 wire limit");
        }
        TapeV3 tail{};
        tail.header               = walTape.header;
        tail.header._pad0         = static_cast<uint32_t>(baseTick);
        tail.header.tick_count    = static_cast<uint32_t>(executed);
        tail.header.speed_num     = initialTailSpeed.speed_num;
        tail.header.speed_den     = initialTailSpeed.speed_den ? initialTailSpeed.speed_den : 1u;
        tail.header.event_count   = static_cast<uint32_t>(recordedTailEvents.size());
        tail.header.payload_bytes = static_cast<uint32_t>(recordedTailPayload.size());
        tail.events               = std::move(recordedTailEvents);
        tail.payload_bytes        = std::move(recordedTailPayload);
        recordedTail              = std::move(tail);
    }
    if (liveStepper != nullptr) {
        const SaveLoadResult commitRes = liveStepper->loadHostCheckpointAtomic(finalCp, opts.save_opts);
        if (!commitRes.ok) {
            return fail(saveLoadErrorCodeName(commitRes.error_code),
                        "Atomic commit into live stepper failed: " + commitRes.message);
        }
    }

    out.ok                     = true;
    out.error_code             = "OK";
    out.message                = "ok";
    out.replayed_ticks         = executed;
    out.final_tick             = staging->lastCommitted().tick;
    out.final_state_hash       = staging->lastCommitted().state_hash_64;
    out.paused                 = haltedWhilePaused || (curSpeed.speed_num == 0u);
    out.finished               = haltedFinished;
    if (haltedFinished) {
        out.stopped_reason = "finished";
    } else if (out.paused) {
        out.stopped_reason = "paused";
    } else if (plan.limit_end < plan.declared_end) {
        out.stopped_reason = "tick_limit";
    } else {
        out.stopped_reason = "completed";
    }
    out.state_chain_sha256     = stateChain.hexDigest();
    out.command_results_sha256 = cmdChain.hexDigest();
    out.audio_events_sha256    = audioChain.hexDigest();
    out.reference_pcm_sha256   = pcmChain.hexDigest();
    out.accepted_commands      = accepted;
    out.rejected_commands      = rejected;
    out.pending_paused_count   = finalCp.pending_paused.size();
    out.pending_paused         = std::move(finalCp.pending_paused);
    out.final_save             = std::move(finalCp.save);
    if (recordedTail.has_value()) {
        out.recorded_tail_tape = std::move(*recordedTail);
    }
    return out;
}

SaveWalReplayResult replaySaveWithWalFilesV3(std::shared_ptr<PluginV3> plugin,
                                             const std::string& savePath,
                                             const std::string& walPath,
                                             const std::vector<uint8_t>& configBytes,
                                             const std::vector<uint8_t>& dataPackBytes,
                                             const SaveWalReplayOptions& opts,
                                             StepperV3* liveStepper) {
    SaveWalReplayResult err;
    std::vector<uint8_t> saveBytes;
    std::vector<uint8_t> walBytes;
    try {
        saveBytes = readFileBytes(savePath);
    } catch (const SessionError& e) {
        err.ok         = false;
        err.error_code = e.code;
        err.message    = e.what();
        return err;
    }
    try {
        walBytes = readFileBytes(walPath);
    } catch (const SessionError& e) {
        err.ok         = false;
        err.error_code = e.code;
        err.message    = e.what();
        return err;
    }
    return replaySaveWithWalBytesV3(
        std::move(plugin),
        saveBytes.data(), saveBytes.size(),
        walBytes.data(), walBytes.size(),
        configBytes, dataPackBytes, opts, liveStepper, savePath, walPath);
}

} // namespace ae::session
