// engine/modules/session/src/save.cpp — Canonical Atomic Checksummed Save ("LSS2" + "LSS1" compat) & .aei3 Tape I/O.
#include "ae/session/session.hpp"
#include "ae/core/hash.hpp"
#include "ae/core/save_format.hpp"
#include "sha256_internal.hpp"

#include <algorithm>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <limits>
#include <map>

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

void writeFileAtomic(const std::string& path, const uint8_t* data, size_t len) {
    std::filesystem::path dst(path);
    if (dst.has_parent_path()) {
        std::error_code ec;
        std::filesystem::create_directories(dst.parent_path(), ec);
    }
    const std::string tmpPath = path + ".part";
    {
        std::ofstream f(tmpPath, std::ios::binary | std::ios::trunc);
        if (!f) throw SessionError("WRITE_FAILED", "Cannot open temporary file: " + tmpPath, path);
        if (len > 0) {
            f.write(reinterpret_cast<const char*>(data), static_cast<std::streamsize>(len));
        }
        f.flush();
        if (!f) throw SessionError("WRITE_FAILED", "Failed writing temporary file: " + tmpPath, path);
    }
    std::error_code ec;
    std::filesystem::rename(std::filesystem::path(tmpPath), dst, ec);
    if (ec) {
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
    d.state_hash_64     = s.state_hash_64;
    d.payload_xxh3_64   = s.payload_xxh3_64;
    d.payload           = s.payload;
    return d;
}

SaveV3 fromContainerData(ae::core::SaveContainerData&& d) {
    SaveV3 s;
    s.container_format  = d.container_format;
    s.game_identity     = std::move(d.game_identity);
    s.schema_version    = d.schema_version;
    s.game_id_hash      = d.game_id_hash;
    s.seed              = d.seed;
    s.config_xxh3_64    = d.config_xxh3_64;
    s.data_pack_xxh3_64 = d.data_pack_xxh3_64;
    s.tick              = d.tick;
    s.elapsed_ms        = d.elapsed_ms;
    s.state_hash_64     = d.state_hash_64;
    s.payload_xxh3_64   = d.payload_xxh3_64;
    s.payload           = std::move(d.payload);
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
    if (dst.has_parent_path()) {
        std::error_code ec;
        std::filesystem::create_directories(dst.parent_path(), ec);
    }
    const std::string partPath = outPath + ".part";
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

    if (std::fwrite(&hdr, 1u, sizeof(hdr), outF) != sizeof(hdr)) {
        closeOut();
        throw SessionError("WRITE_FAILED", "Failed writing AEI3 header: " + partPath, outPath);
    }

    auto copyFile = [&](FILE* srcF, uint64_t totalBytes, const std::string& label) {
        std::rewind(srcF);
        uint64_t rem = totalBytes;
        while (rem > 0u) {
            const size_t want = static_cast<size_t>(std::min<uint64_t>(ioBuf.size(), rem));
            const size_t got  = std::fread(ioBuf.data(), 1u, want, srcF);
            if (got != want || std::fwrite(ioBuf.data(), 1u, got, outF) != got) {
                closeOut();
                throw SessionError("WRITE_FAILED", "Failed streaming staging file to output: " + label, outPath);
            }
            rem -= got;
        }
    };

    copyFile(evFile_, evTotalBytes, evTmpPath_);
    copyFile(plFile_, payloadBytes_, plTmpPath_);
    if (std::fflush(outF) != 0) {
        closeOut();
        throw SessionError("WRITE_FAILED", "Failed flushing temporary tape file: " + partPath, outPath);
    }
    closeOut();

    // Seek staging files back to EOF in case caller appends more events later
    std::fseek(evFile_, 0, SEEK_END);
    std::fseek(plFile_, 0, SEEK_END);

    std::error_code ec;
    std::filesystem::rename(std::filesystem::path(partPath), dst, ec);
    if (ec) {
        throw SessionError("WRITE_FAILED", "Atomic rename failed for tape: " + ec.message(), outPath);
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

    if (opts.strict_seed_match && parsedSave.seed != walTape.header.seed) {
        return fail("SEED_MISMATCH",
                    "Baseline save seed (" + std::to_string(parsedSave.seed) +
                        ") != WAL tape seed (" + std::to_string(walTape.header.seed) + ")");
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

    const uint64_t baseTick = parsedSave.tick;
    out.migrated            = slr.migrated;
    out.from_schema_version = slr.from_schema_version;
    out.to_schema_version   = slr.to_schema_version;
    out.base_tick           = baseTick;

    // 3. Resolve WAL tick addressing mode (Absolute [baseTick..endTick] vs Relative [0..deltaTicks]).
    WalTickMode mode = opts.tick_mode;
    if (mode == WalTickMode::Auto) {
        bool anyBeforeBase = false;
        bool anyAtOrAfterBase = false;
        for (const auto& ev : walTape.events) {
            if (ev.tick < baseTick) anyBeforeBase = true;
            else anyAtOrAfterBase = true;
        }
        if (walTape.header.tick_count >= baseTick && (!anyBeforeBase || anyAtOrAfterBase)) {
            mode = WalTickMode::Absolute;
        } else {
            mode = WalTickMode::Relative;
        }
    }

    uint64_t deltaTicks = 0u;
    if (mode == WalTickMode::Absolute) {
        if (static_cast<uint64_t>(walTape.header.tick_count) < baseTick) {
            return fail("WAL_TICK_MISMATCH",
                        "WAL absolute tick_count (" + std::to_string(walTape.header.tick_count) +
                            ") < baseline save tick (" + std::to_string(baseTick) + ")");
        }
        deltaTicks = static_cast<uint64_t>(walTape.header.tick_count) - baseTick;
    } else {
        deltaTicks = static_cast<uint64_t>(walTape.header.tick_count);
    }
    const uint64_t endTick = baseTick + deltaTicks;

    // Bucket normalized events by absolute tick in [baseTick .. endTick].
    struct RawEv {
        AeInputEventV3       ev{};
        std::vector<uint8_t> payload;
    };
    std::map<uint64_t, std::vector<RawEv>> byTick;
    const auto initSpErr = ae::core::validateHostSpeedV3(walTape.header.speed_num, walTape.header.speed_den);
    if (!initSpErr.ok) {
        return fail(initSpErr.code, initSpErr.message);
    }
    AeHostSpeedV3 curSpeed = ae_host_speed_v3_make(walTape.header.speed_num, walTape.header.speed_den);

    for (const auto& srcEv : walTape.events) {
        uint64_t absTick = srcEv.tick;
        if (mode == WalTickMode::Relative) {
            if (srcEv.tick > deltaTicks) {
                return fail("WAL_TICK_OUT_OF_RANGE",
                            "Relative WAL event tick (" + std::to_string(srcEv.tick) +
                                ") exceeds WAL tick_count (" + std::to_string(deltaTicks) + ")");
            }
            absTick = baseTick + srcEv.tick;
        } else {
            if (srcEv.tick < baseTick) {
                // Prefix events prior to baseline save tick: still track host speed changes up to baseTick.
                if (srcEv.source == kSourceHostControl && srcEv.action == kHostActionSpeed) {
                    const auto decErr = ae::core::decodeTapeSpeedEventV3(srcEv, curSpeed);
                    if (!decErr.ok) return fail(decErr.code, decErr.message);
                }
                continue;
            }
            if (srcEv.tick > endTick) {
                return fail("WAL_TICK_OUT_OF_RANGE",
                            "Absolute WAL event tick (" + std::to_string(srcEv.tick) +
                                ") exceeds WAL end tick (" + std::to_string(endTick) + ")");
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

    // 4. Canonical replay of WAL ticks [baseTick .. endTick) on the isolated staging stepper.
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

    out.summaries.reserve(static_cast<size_t>(deltaTicks));
    if (opts.capture_observables) {
        out.audio_events_per_tick.reserve(static_cast<size_t>(deltaTicks));
    }

    try {
        bool haltedWhilePaused = false;
        for (uint64_t absTick = baseTick; absTick < endTick; ++absTick) {
            std::vector<AeInputEventV3> tickEvents;
            std::vector<uint8_t>        tickPayload;
            auto it = byTick.find(absTick);
            if (it != byTick.end()) {
                for (const auto& re : it->second) {
                    if (re.ev.source == kSourceHostControl && re.ev.action == kHostActionSpeed) {
                        const auto decErr = ae::core::decodeTapeSpeedEventV3(re.ev, curSpeed);
                        if (!decErr.ok) return fail(decErr.code, decErr.message);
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
                haltedWhilePaused = true;
                break;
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
        }

        // Trailing boundary events at exact endTick (e.g. pause/paused commands recorded right after final tick).
        if (!haltedWhilePaused) {
            auto itEnd = byTick.find(endTick);
            if (itEnd != byTick.end()) {
                for (const auto& re : itEnd->second) {
                    if (re.ev.source == kSourceHostControl && re.ev.action == kHostActionSpeed) {
                        const auto decErr = ae::core::decodeTapeSpeedEventV3(re.ev, curSpeed);
                        if (!decErr.ok) return fail(decErr.code, decErr.message);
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
                        if (appliedImmediate) {
                            hashCmdResult(res);
                        }
                    } else {
                        return fail("TAPE_DAMAGED",
                                    "Ordinary input event at terminal WAL boundary tick " +
                                        std::to_string(endTick) + " cannot execute");
                    }
                }
            }
        }
    } catch (const SessionError& e) {
        return fail(e.code, e.what());
    } catch (const std::exception& e) {
        return fail("WAL_REPLAY_FAILED", e.what());
    }

    // 5. Capture final staged save and atomically commit into optional `liveStepper` ONLY on 100% success.
    SaveV3 finalSave = staging->save();
    if (liveStepper != nullptr) {
        const std::vector<uint8_t> finalEncoded = finalSave.encode();
        const SaveLoadResult commitRes = liveStepper->loadSaveAtomic(
            finalEncoded.data(), finalEncoded.size(), "<wal_staged_commit>", opts.save_opts);
        if (!commitRes.ok) {
            return fail(saveLoadErrorCodeName(commitRes.error_code),
                        "Atomic commit into live stepper failed: " + commitRes.message);
        }
        liveStepper->adoptPendingPausedFrom(*staging);
    }

    out.ok                     = true;
    out.error_code             = "OK";
    out.message                = "ok";
    out.replayed_ticks         = executed;
    out.final_tick             = staging->lastCommitted().tick;
    out.final_state_hash       = staging->lastCommitted().state_hash_64;
    out.paused                 = (curSpeed.speed_num == 0u);
    out.state_chain_sha256     = stateChain.hexDigest();
    out.command_results_sha256 = cmdChain.hexDigest();
    out.audio_events_sha256    = audioChain.hexDigest();
    out.reference_pcm_sha256   = pcmChain.hexDigest();
    out.accepted_commands      = accepted;
    out.rejected_commands      = rejected;
    out.final_save             = std::move(finalSave);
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
