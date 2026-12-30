// engine/modules/session/src/stepper.cpp — Promoted PluginV3 Loader & Fixed-Step ABI v3 Stepper.
#include "ae/session/session.hpp"
#include "ae/abi_v3_dispatch.hpp"
#include "ae/core/hash.hpp"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <limits>
#include <unordered_set>

#if defined(_WIN32)
#define NOMINMAX
#include <windows.h>
#else
#include <dlfcn.h>
#endif

namespace ae::session {

int64_t nowNs() noexcept {
    return std::chrono::duration_cast<std::chrono::nanoseconds>(
               std::chrono::steady_clock::now().time_since_epoch())
        .count();
}

const char* phaseName(Phase p) noexcept {
    switch (p) {
        case Phase::Ready:   return "ready";
        case Phase::Running: return "running";
        case Phase::Paused:  return "paused";
        case Phase::Ended:   return "ended";
        case Phase::Stopped: return "stopped";
        case Phase::Failed:  return "failed";
    }
    return "unknown";
}

namespace {
std::mutex& pluginDlMutex() {
    static std::mutex mu;
    return mu;
}

struct StagedPathRegistry {
    std::mutex                      mu;
    std::unordered_set<std::string> active;
};

StagedPathRegistry& stagedPathRegistry() {
    static StagedPathRegistry reg;
    return reg;
}
} // namespace

// =============================================================================
// PluginV3
// =============================================================================
std::shared_ptr<PluginV3> PluginV3::use(const AeGameV3* table, const std::string& label) {
    std::shared_ptr<PluginV3> p(new PluginV3());
    std::string valErr;
    if (!ae::validateGameV3TableAndSpec(table, &p->spec_, &valErr)) {
        throw SessionError("PLUGIN_ABI", "Invalid AeGameV3 plugin (" + label + "): " + valErr, label);
    }
    p->api_   = table;
    p->label_ = label;
    const auto clkErr = ae::core::validateRationalClock(p->spec_.clock, &p->clockInfo_);
    if (!clkErr.ok) {
        throw SessionError(clkErr.code, clkErr.message, label);
    }
    return p;
}

void* PluginV3::lookupSymbol(const char* name) const noexcept {
    if (!dlHandle_ || !name || name[0] == '\0') return nullptr;
#if defined(_WIN32)
    return reinterpret_cast<void*>(GetProcAddress(static_cast<HMODULE>(dlHandle_), name));
#else
    return ::dlsym(dlHandle_, name);
#endif
}

std::shared_ptr<PluginV3> PluginV3::load(const std::string& path) {
    AeGameV3EntryFn entry = nullptr;
    void* handle = nullptr;
    std::string why;
    const AeGameV3* tbl = nullptr;
    AeGameV3OnHotReloadFn onHotReload = nullptr;
    {
        std::lock_guard<std::mutex> dlLock(pluginDlMutex());
#if defined(_WIN32)
        int n = MultiByteToWideChar(CP_UTF8, 0, path.c_str(), -1, nullptr, 0);
        std::wstring w(static_cast<size_t>(n), L'\0');
        MultiByteToWideChar(CP_UTF8, 0, path.c_str(), -1, w.data(), n);
        HMODULE hm = LoadLibraryW(w.c_str());
        if (hm) {
            handle = hm;
            entry = reinterpret_cast<AeGameV3EntryFn>(reinterpret_cast<void*>(GetProcAddress(hm, AE_GAME_V3_SYMBOL)));
        } else {
            why = "LoadLibraryW error " + std::to_string(GetLastError());
        }
#else
        if (!std::filesystem::exists(path)) {
            throw SessionError("PLUGIN_LOAD", "Plugin library does not exist: " + path, path);
        }
        std::string resolvedPath = path;
        {
            std::error_code ec;
            const std::filesystem::path abs_p = std::filesystem::absolute(std::filesystem::path(path), ec);
            if (!ec) {
                std::error_code ec2;
                const std::filesystem::path can_p = std::filesystem::weakly_canonical(abs_p, ec2);
                resolvedPath = (!ec2 && !can_p.empty()) ? can_p.string() : abs_p.string();
            }
        }
        handle = ::dlopen(resolvedPath.c_str(), RTLD_NOW | RTLD_LOCAL);
        if (handle) {
            entry = reinterpret_cast<AeGameV3EntryFn>(::dlsym(handle, AE_GAME_V3_SYMBOL));
            if (!entry) why = "symbol " AE_GAME_V3_SYMBOL " not found";
        } else {
            const char* e = ::dlerror();
            why = e ? e : "dlopen failed";
        }
#endif
        if (!entry) {
            if (handle) {
#if defined(_WIN32)
                FreeLibrary(static_cast<HMODULE>(handle));
#else
                ::dlclose(handle);
#endif
            }
            throw SessionError("PLUGIN_LOAD", "Failed to load ABI v3 plugin: " + why, path);
        }
        tbl = entry();
#if defined(_WIN32)
        onHotReload = reinterpret_cast<AeGameV3OnHotReloadFn>(
            reinterpret_cast<void*>(GetProcAddress(static_cast<HMODULE>(handle), "ae_game_v3_on_hot_reload")));
#else
        onHotReload = reinterpret_cast<AeGameV3OnHotReloadFn>(::dlsym(handle, "ae_game_v3_on_hot_reload"));
#endif
    }
    auto p = use(tbl, path);
    p->dlHandle_      = handle;
    p->onHotReloadFn_ = onHotReload;
    return p;
}

std::shared_ptr<PluginV3> PluginV3::loadVersioned(const std::string& libraryPath,
                                                  const std::string& avoidStagedPath) {
    namespace fs = std::filesystem;
    if (!fs::exists(libraryPath)) {
        throw SessionError("PLUGIN_LOAD", "Plugin library does not exist: " + libraryPath, libraryPath);
    }
    std::ifstream ifs(libraryPath, std::ios::binary | std::ios::ate);
    if (!ifs) {
        throw SessionError("PLUGIN_LOAD", "Cannot open plugin library for versioned staging: " + libraryPath, libraryPath);
    }
    const std::streamsize sz = ifs.tellg();
    std::vector<uint8_t> bytes(sz > 0 ? static_cast<size_t>(sz) : 0u);
    ifs.seekg(0, std::ios::beg);
    if (sz > 0) ifs.read(reinterpret_cast<char*>(bytes.data()), sz);
    const uint64_t h64 = ae::core::xxh3_64(bytes.data(), bytes.size(), 0x464F524B50415443ULL);
    char hex12[17]{};
    std::snprintf(hex12, sizeof(hex12), "%012llx",
                  static_cast<unsigned long long>(h64 & 0x0000FFFFFFFFFFFFULL));
#if defined(__APPLE__)
    const std::string ext = ".dylib";
#elif defined(_WIN32)
    const std::string ext = ".dll";
#else
    const std::string ext = ".so";
#endif
    std::error_code ec;
    fs::path dir = fs::path(libraryPath).parent_path() / ".reify_fork_cache";
    fs::create_directories(dir, ec);
    if (ec) {
        dir = fs::temp_directory_path(ec) / "reify_fork_cache";
        fs::create_directories(dir, ec);
    }
    static std::atomic<uint64_t> s_gen{0u};
    auto& reg = stagedPathRegistry();
    fs::path dst;
    {
        // Reserve an exclusive staged path so no dying PluginV3 destructor on another thread
        // can unlink the file between copy and dlopen.
        std::lock_guard<std::mutex> lg(reg.mu);
        dst = dir / (std::string("fork_") + hex12 + ext);
        while ((!avoidStagedPath.empty() && dst.string() == avoidStagedPath) ||
               reg.active.find(dst.string()) != reg.active.end()) {
            const uint64_t g = s_gen.fetch_add(1u, std::memory_order_relaxed) + 1u;
            dst = dir / (std::string("fork_") + hex12 + "_r" + std::to_string(g) + ext);
        }
        reg.active.insert(dst.string());
    }
    struct ReservationGuard {
        StagedPathRegistry& reg;
        std::string         path;
        bool                committed = false;
        ~ReservationGuard() {
            if (!committed && !path.empty()) {
                std::lock_guard<std::mutex> lg(reg.mu);
                std::error_code rec;
                fs::remove(path, rec);
                reg.active.erase(path);
            }
        }
    } guard{reg, dst.string(), false};

    const uint64_t g = s_gen.fetch_add(1u, std::memory_order_relaxed) + 1u;
    fs::path tmp = dir / (std::string(".tmp_fork_") + hex12 + "_" + std::to_string(g) + ext);
    fs::copy_file(libraryPath, tmp, fs::copy_options::overwrite_existing);
    fs::rename(tmp, dst, ec);
    if (ec) {
        fs::remove(tmp, ec);
        throw SessionError("PLUGIN_LOAD", "Failed staging versioned plugin: " + dst.string(), dst.string());
    }
    auto p = load(dst.string());
    p->label_          = libraryPath;
    p->stagedPath_     = dst.string();
    p->ownsStagedFile_ = true;
    guard.committed    = true;
    return p;
}

PluginV3::~PluginV3() {
    if (dlHandle_) {
        std::lock_guard<std::mutex> dlLock(pluginDlMutex());
#if defined(_WIN32)
        FreeLibrary(static_cast<HMODULE>(dlHandle_));
#else
        ::dlclose(dlHandle_);
#endif
        dlHandle_ = nullptr;
    }
    if (ownsStagedFile_ && !stagedPath_.empty()) {
        auto& reg = stagedPathRegistry();
        std::lock_guard<std::mutex> lg(reg.mu);
        std::error_code ec;
        std::filesystem::remove(stagedPath_, ec);
        reg.active.erase(stagedPath_);
    }
}

uint32_t PluginV3::tickHz() const noexcept {
    return clockInfo_.tick_hz;
}

int64_t PluginV3::tickNs() const noexcept {
    return clockInfo_.tick_ns;
}

double PluginV3::tickMs() const noexcept {
    return static_cast<double>(tickNs()) * 1e-6;
}

uint32_t PluginV3::sampleHz() const noexcept {
    return clockInfo_.sample_hz;
}

uint64_t PluginV3::samplesPerTick() const noexcept {
    return clockInfo_.samples_per_tick;
}

// =============================================================================
// StepperV3 — Zero-Copy Ref-Counted StateSlot Rotation + Lazy Snapshot Publish
// =============================================================================
struct StepperV3::StateSlot {
    std::shared_ptr<PluginV3> plugin;
    void*                     data        = nullptr;
    size_t                    bytes       = 0;
    bool                      initialized = false;

    StateSlot(std::shared_ptr<PluginV3> p, size_t b, size_t align)
        : plugin(std::move(p)), bytes(b) {
        data = ae_v2_alloc_state(b, align);
    }

    ~StateSlot() {
        if (data) {
            if (initialized && plugin && plugin->api() && plugin->api()->destroy) {
                plugin->api()->destroy(data);
            }
            ae_v2_free_state(data);
            data = nullptr;
        }
    }

    StateSlot(const StateSlot&) = delete;
    StateSlot& operator=(const StateSlot&) = delete;
};

const void* StepperV3::baseState() const noexcept {
    return baseSlot_ ? baseSlot_->data : nullptr;
}

const void* StepperV3::prevState() const noexcept {
    return prevSlot_ ? prevSlot_->data : (baseSlot_ ? baseSlot_->data : nullptr);
}

const void* StepperV3::liveState() const noexcept {
    return liveSlot_ ? liveSlot_->data : (baseSlot_ ? baseSlot_->data : nullptr);
}

size_t StepperV3::allocated_state_bytes() const noexcept {
    std::vector<const StateSlot*> seen;
    seen.reserve(slotPool_.size() + 3u);
    size_t total = 0u;
    auto addSlot = [&](const std::shared_ptr<StateSlot>& s) {
        if (!s || !s->data) return;
        for (const StateSlot* p : seen) {
            if (p == s.get()) return;
        }
        seen.push_back(s.get());
        total += s->bytes;
    };
    for (const auto& s : slotPool_) addSlot(s);
    addSlot(baseSlot_);
    addSlot(prevSlot_);
    addSlot(liveSlot_);
    return total;
}

size_t StepperV3::allocated_bytes() const noexcept {
    auto vecBytes = [](const auto& v) -> size_t {
        using Elem = typename std::decay_t<decltype(v)>::value_type;
        return v.capacity() * sizeof(Elem);
    };
    size_t total = allocated_state_bytes();
    total += vecBytes(configBytes_) + vecBytes(dataPackBytes_);
    total += vecBytes(slotPool_);
    total += vecBytes(openEvents_) + vecBytes(openPayload_) + vecBytes(openCmdResults_);
    total += vecBytes(pausedQueue_) + vecBytes(openDrainedPaused_);
    for (const auto& q : pausedQueue_) total += vecBytes(q.payload);
    for (const auto& q : openDrainedPaused_) total += vecBytes(q.payload);
    total += vecBytes(stepBatch_) + vecBytes(stepBatchPayload_);
    return total;
}

std::shared_ptr<StepperV3::StateSlot> StepperV3::acquireWritableSlot() {
    for (auto& slot : slotPool_) {
        if (slot &&
            slot.get() != baseSlot_.get() &&
            slot.get() != prevSlot_.get() &&
            slot.get() != liveSlot_.get() &&
            slot.use_count() == 1) {
            // Synchronize-with the last external reader's release decrement on the shared_ptr control block.
            std::atomic_thread_fence(std::memory_order_acquire);
            return slot;
        }
    }
    auto fresh = std::make_shared<StateSlot>(plugin_, stateBytes_, stateAlign_);
    if (!fresh || !fresh->data) {
        throw SessionError("OUT_OF_MEMORY", "Failed allocating aligned ABI v3 state slot");
    }
    if (slotPool_.size() < kMaxStateSlotPool) {
        slotPool_.push_back(fresh);
    }
    return fresh;
}

namespace {

struct SaveMetaView {
    const std::string&          game_identity;
    uint32_t                    schema_version    = 0u;
    uint64_t                    game_id_hash      = 0u;
    uint64_t                    config_xxh3_64    = 0u;
    uint64_t                    data_pack_xxh3_64 = 0u;
    const std::vector<uint8_t>& payload;
};

bool validateSaveMetadataForPlugin(const PluginV3& plugin,
                                   uint64_t configHash,
                                   uint64_t dataPackHash,
                                   const SaveMetaView& sd,
                                   const SaveLoadOptions& opts,
                                   SaveLoadResult& res,
                                   bool& outNeedsMigrate) {
    outNeedsMigrate = false;
    const AeGameV3* api = plugin.api();
    const uint32_t curSchema = api->state_schema_version;
    res.from_schema_version = sd.schema_version;
    res.to_schema_version   = curSchema;

    const uint64_t expectedGidHash = ae::core::computeSaveGameIdHash(plugin.gameId());
    if (expectedGidHash != 0ULL && sd.game_id_hash == 0ULL && sd.game_identity.empty()) {
        res.error_code = SaveLoadErrorCode::GameIdMismatch;
        res.message    = "Save is missing both game_id_hash and game_identity for plugin '" + plugin.gameId() + "'";
        return false;
    }
    if (sd.game_id_hash != 0ULL && sd.game_id_hash != expectedGidHash) {
        res.error_code = SaveLoadErrorCode::GameIdMismatch;
        res.message    = "Save game_id_hash mismatch for plugin '" + plugin.gameId() + "'";
        return false;
    }
    if (!sd.game_identity.empty() &&
        ae::core::computeSaveGameIdHash(sd.game_identity) != expectedGidHash) {
        res.error_code = SaveLoadErrorCode::GameIdMismatch;
        res.message    = "Save game_identity '" + sd.game_identity + "' does not match '" + plugin.gameId() + "'";
        return false;
    }
    if (opts.strictConfigAndDataPackHash) {
        if (sd.config_xxh3_64 != configHash) {
            res.error_code = SaveLoadErrorCode::ConfigHashMismatch;
            res.message    = "Save config_hash mismatch";
            return false;
        }
        if (sd.data_pack_xxh3_64 != dataPackHash) {
            res.error_code = SaveLoadErrorCode::DataPackHashMismatch;
            res.message    = "Save data_pack_hash mismatch";
            return false;
        }
    }
    if (sd.schema_version > curSchema) {
        res.error_code = SaveLoadErrorCode::UnsupportedSchemaVersion;
        res.plugin_rc  = AE_V3_ERR_UNSUPPORTED_VER;
        res.message    = "Save schema_version " + std::to_string(sd.schema_version) +
                         " exceeds plugin current schema_version " + std::to_string(curSchema);
        return false;
    }
    outNeedsMigrate = (sd.schema_version < curSchema);
    if (outNeedsMigrate && api->migrate == nullptr) {
        res.error_code = SaveLoadErrorCode::MigrationUnavailable;
        res.plugin_rc  = AE_V3_ERR_UNSUPPORTED_VER;
        res.message    = "Plugin does not implement migrate() for schema_version " +
                         std::to_string(sd.schema_version) + " -> " + std::to_string(curSchema);
        return false;
    }
    if (sd.payload.empty()) {
        res.error_code = SaveLoadErrorCode::CorruptLayout;
        res.plugin_rc  = AE_V3_ERR_CORRUPT_STATE;
        res.message    = "Save payload is empty";
        return false;
    }
    if (sd.payload.size() > std::numeric_limits<uint32_t>::max()) {
        res.error_code = SaveLoadErrorCode::CorruptLayout;
        res.plugin_rc  = AE_V3_ERR_INVALID_ARG;
        res.message    = "Save payload exceeds 32-bit ABI length limit";
        return false;
    }
    return true;
}

void captureSaveBytesForPlugin(const AeGameV3* api,
                               size_t stateBytes,
                               const void* statePtr,
                               std::vector<uint8_t>& outBytes) {
    if (!api || !api->save_state || !statePtr) {
        throw SessionError("SAVE_FAILED", "Plugin save_state callback is null");
    }
    constexpr uint32_t kMaxSaveBytes = 256u * 1024u * 1024u;
    uint32_t cap = std::max<uint32_t>(static_cast<uint32_t>(stateBytes) * 2u, 4096u);
    uint32_t probeLen = 0u;
    if (api->save_state(statePtr, nullptr, 0u, &probeLen) == AE_V3_OK && probeLen > cap) {
        if (probeLen > kMaxSaveBytes) {
            throw SessionError("SAVE_FAILED", "Plugin save_state probe length exceeds safety bound");
        }
        cap = probeLen;
    }
    outBytes.resize(cap);
    uint32_t outLen = 0u;
    int rc = api->save_state(statePtr, outBytes.data(), cap, &outLen);
    if (rc == AE_V3_ERR_BUFFER_TOO_SMALL && outLen > cap) {
        if (outLen > kMaxSaveBytes) {
            throw SessionError("SAVE_FAILED", "Plugin save_state required length exceeds safety bound");
        }
        cap = outLen;
        outBytes.resize(cap);
        outLen = 0u;
        rc = api->save_state(statePtr, outBytes.data(), cap, &outLen);
    }
    if (rc != AE_V3_OK || outLen > cap) {
        throw SessionError("SAVE_FAILED", "Plugin save_state failed rc=" + std::to_string(rc));
    }
    outBytes.resize(outLen);
}

uint64_t computeCanonicalStateHash(const AeGameV3* api,
                                   const void* statePtr,
                                   const std::vector<uint8_t>& savedBytes,
                                   uint64_t fallbackHash = 0ULL) noexcept {
    if (api && api->extract_entities && statePtr) {
        const uint32_t cap = std::max<uint32_t>(1u, api->max_entities);
        std::vector<AeEntityObsRecord> recs(cap);
        AeEntityObsHeader hdr{};
        if (api->extract_entities(statePtr, &hdr, recs.data(), cap) == AE_V3_OK &&
            hdr.state_hash_64 != 0ULL) {
            return hdr.state_hash_64;
        }
    }
    if (fallbackHash != 0ULL) return fallbackHash;
    return savedBytes.empty() ? 0ULL : ae::core::xxh3_64(savedBytes.data(), savedBytes.size(), 0ULL);
}

int loadOrMigrateIntoInitializedSlot(const AeGameV3* api,
                                     void* stateBuf,
                                     uint32_t fromSchemaVersion,
                                     const uint8_t* payload,
                                     uint32_t payloadLen) noexcept {
    if (!api || !stateBuf || (!payload && payloadLen > 0u)) {
        return AE_V3_ERR_INVALID_ARG;
    }
    if (fromSchemaVersion > api->state_schema_version) {
        return AE_V3_ERR_UNSUPPORTED_VER;
    }
    if (fromSchemaVersion < api->state_schema_version) {
        if (!api->migrate) return AE_V3_ERR_UNSUPPORTED_VER;
        return api->migrate(fromSchemaVersion, payload, payloadLen, stateBuf);
    }
    if (!api->load_state) return AE_V3_ERR_INVALID_ARG;
    return api->load_state(stateBuf, payload, payloadLen);
}

AeStepSummaryV3 makeRestoredSummary(uint64_t tick,
                                    int32_t elapsedMs,
                                    uint64_t stateHash,
                                    uint64_t configHash,
                                    uint64_t dataPackHash,
                                    uint32_t schemaVersion,
                                    uint32_t speedNum = 1u,
                                    uint32_t speedDen = 1u) noexcept {
    AeStepSummaryV3 s{};
    s.tick                 = tick;
    s.elapsed_ms           = elapsedMs;
    s.state_hash_64        = stateHash;
    s.config_xxh3_64       = configHash;
    s.data_pack_xxh3_64    = dataPackHash;
    s.state_schema_version = schemaVersion;
    s.speed_num            = speedNum;
    s.speed_den            = speedDen ? speedDen : 1u;
    return s;
}

} // namespace

StepperV3::StepperV3(std::shared_ptr<PluginV3> plugin,
                     uint64_t seed,
                     std::vector<uint8_t> configBytes,
                     std::vector<uint8_t> dataPackBytes,
                     const SaveV3* resumeSave)
    : plugin_(std::move(plugin)),
      seed_(seed),
      configBytes_(std::move(configBytes)),
      dataPackBytes_(std::move(dataPackBytes)) {
    if (!plugin_) throw SessionError("STEPPER_ARG", "Null plugin");
    if (configBytes_.size() > std::numeric_limits<uint32_t>::max() ||
        dataPackBytes_.size() > std::numeric_limits<uint32_t>::max()) {
        throw SessionError("STEPPER_ARG", "configBytes or dataPackBytes exceeds 32-bit ABI length limit");
    }
    const AeGameV3* api = plugin_->api();
    stateBytes_ = api->state_bytes;
    stateAlign_ = std::max<size_t>(64u, api->state_align);

    configHash_ = configBytes_.empty()
        ? 0ULL : ae::core::xxh3_64(configBytes_.data(), configBytes_.size(), 0ULL);
    dataPackHash_ = dataPackBytes_.empty()
        ? 0ULL : ae::core::xxh3_64(dataPackBytes_.data(), dataPackBytes_.size(), 0ULL);

    bool resumeNeedsMigrate = false;
    if (resumeSave) {
        if (resumeSave->host_checkpoint_binding_hash != 0ULL) {
            throw SessionError("CHECKPOINT_REQUIRED",
                               "Save requires its bound .hostcp companion checkpoint (load via HostCheckpointV3)");
        }
        SaveLoadResult vres{};
        const SaveMetaView mv{
            resumeSave->game_identity,
            resumeSave->schema_version,
            resumeSave->game_id_hash,
            resumeSave->config_xxh3_64,
            resumeSave->data_pack_xxh3_64,
            resumeSave->payload
        };
        const SaveLoadOptions vopts{};
        if (!validateSaveMetadataForPlugin(*plugin_, configHash_, dataPackHash_, mv, vopts, vres, resumeNeedsMigrate)) {
            throw SessionError(saveLoadErrorCodeName(vres.error_code), vres.message);
        }
        // Adopt the save's canonical seed before creating working state so resumed metadata is consistent.
        seed_ = resumeSave->seed;
    }

    baseSlot_ = std::make_shared<StateSlot>(plugin_, stateBytes_, stateAlign_);
    if (!baseSlot_ || !baseSlot_->data) {
        throw SessionError("OUT_OF_MEMORY", "Failed allocating aligned ABI v3 state buffer");
    }
    slotPool_.reserve(kMaxStateSlotPool);
    slotPool_.push_back(baseSlot_);

    const int rc = api->create_v3(
        seed_,
        configBytes_.empty() ? nullptr : configBytes_.data(),
        static_cast<uint32_t>(configBytes_.size()),
        dataPackBytes_.empty() ? nullptr : dataPackBytes_.data(),
        static_cast<uint32_t>(dataPackBytes_.size()),
        baseSlot_->data);
    if (rc != AE_V3_OK) {
        std::string msg = "Plugin create_v3() failed (rc=" + std::to_string(rc);
        if (api->get_last_error) {
            const char* err = api->get_last_error(baseSlot_->data);
            if (err && err[0] != '\0') {
                msg += ": ";
                msg += err;
            }
        }
        msg += ")";
        throw SessionError("RULES_FAILED", msg);
    }
    baseSlot_->initialized = true;

    if (resumeSave) {
        // Guard against future schema versions before loading/migrating into the freshly created slot.
        if (resumeSave->schema_version > api->state_schema_version) {
            throw SessionError("UNSUPPORTED_SCHEMA_VERSION",
                               "Save schema_version exceeds plugin schema_version");
        }
        const int lrc = loadOrMigrateIntoInitializedSlot(
            api, baseSlot_->data, resumeSave->schema_version,
            resumeSave->payload.data(), static_cast<uint32_t>(resumeSave->payload.size()));
        if (lrc != AE_V3_OK) {
            throw SessionError("SAVE_LOAD_FAILED", "Atomic load/migrate failed rc=" + std::to_string(lrc));
        }
        committedTicks_ = resumeSave->tick;
        std::vector<uint8_t> restoredBytes;
        captureSaveBytes(baseSlot_->data, restoredBytes);
        const uint64_t restoredHash = computeCanonicalStateHash(
            api, baseSlot_->data, restoredBytes,
            resumeNeedsMigrate ? 0ULL : resumeSave->state_hash_64);
        committedSummary_ = makeRestoredSummary(
            resumeSave->tick, resumeSave->elapsed_ms, restoredHash,
            configHash_, dataPackHash_, api->state_schema_version, 1u, 1u);
        if (resumeSave->exec_state <= AE_EXEC_FINISHED) {
            committedSummary_.exec_state = resumeSave->exec_state;
        }
    } else {
        std::vector<uint8_t> initBytes;
        captureSaveBytes(baseSlot_->data, initBytes);
        const uint64_t initHash = computeCanonicalStateHash(api, baseSlot_->data, initBytes);
        committedSummary_ = makeRestoredSummary(
            0u, 0, initHash, configHash_, dataPackHash_, api->state_schema_version, 1u, 1u);
    }

    // Zero-copy initial state sharing: prevSlot_ shares baseSlot_ until first commit rotation.
    prevSlot_      = baseSlot_;
    prevIsRebased_ = true;
    commitWallNs_  = nowNs();
    openSummary_   = committedSummary_;
    snapshotGeneration_.store(1u, std::memory_order_release);
}

StepperV3::~StepperV3() {
    {
        std::lock_guard<std::mutex> g(snapshotMu_);
        publishedSnapshot_.reset();
    }
    liveSlot_.reset();
    prevSlot_.reset();
    baseSlot_.reset();
    slotPool_.clear();
}

void StepperV3::ensureNotPoisoned(const char* op) const {
    if (statePoisoned_.load(std::memory_order_acquire)) {
        std::string msg = std::string(op ? op : "StepperV3") +
                          ": state slot was poisoned by a failed in-place step and must be restored via loadSaveAtomic()";
        if (!poisonReason_.empty()) {
            msg += " (" + poisonReason_ + ")";
        }
        throw SessionError("STATE_POISONED", std::move(msg));
    }
}

void StepperV3::ensureNotFinished(const char* op) const {
    if (committedSummary_.exec_state == AE_EXEC_FINISHED) {
        throw SessionError("INPUT_AFTER_FINISH",
                           std::string(op ? op : "StepperV3") +
                               ": cannot submit inputs or advance after simulation reached AE_EXEC_FINISHED at tick " +
                               std::to_string(committedSummary_.tick));
    }
}

std::string StepperV3::statePoisonReason() const {
    std::lock_guard<std::mutex> ig(inPlaceMu_);
    return poisonReason_;
}

std::vector<PendingPausedCommandV3> StepperV3::pendingPausedCommands() const {
    std::vector<PendingPausedCommandV3> out;
    out.reserve(openDrainedPaused_.size() + pausedQueue_.size());
    // Include in-flight drained paused commands from an open (uncommitted) begin() so
    // saveHostCheckpoint() between begin() and commit() never omits queued inputs.
    for (const auto& q : openDrainedPaused_) {
        out.push_back(PendingPausedCommandV3{q.ev, q.payload});
    }
    for (const auto& q : pausedQueue_) {
        out.push_back(PendingPausedCommandV3{q.ev, q.payload});
    }
    return out;
}

void StepperV3::clearPendingPaused() noexcept {
    bool doneHeadless = false;
    if (!snapshotConsumerActive_.load(std::memory_order_acquire)) {
        std::lock_guard<std::mutex> ig(inPlaceMu_);
        if (!snapshotConsumerActive_.load(std::memory_order_relaxed)) {
            pausedQueue_.clear();
            if (!isOpen_) {
                openDrainedPaused_.clear();
            }
            pendingPausedAtomic_.store(openDrainedPaused_.size(), std::memory_order_release);
            doneHeadless = true;
        }
    }
    if (!doneHeadless) {
        pausedQueue_.clear();
        if (!isOpen_) {
            openDrainedPaused_.clear();
        }
        publishCommittedSnapshot();
        pendingPausedAtomic_.store(openDrainedPaused_.size(), std::memory_order_release);
    }
}

void StepperV3::captureSaveBytes(const void* statePtr, std::vector<uint8_t>& outBytes) const {
    captureSaveBytesForPlugin(plugin_->api(), stateBytes_, statePtr, outBytes);
}

bool StepperV3::applyPausedCommand(const AeInputEventV3& ev,
                                   const uint8_t* payload,
                                   uint32_t payloadLen,
                                   AeCommandResultV3& outResult) {
    ensureNotPoisoned("applyPausedCommand");
    ensureNotFinished("applyPausedCommand");
    std::memset(&outResult, 0, sizeof(outResult));
    outResult.command_id = ev.command_id;
    if (payloadLen > 0u && payload == nullptr) {
        throw SessionError("INPUT_INVALID", "applyPausedCommand: null payload pointer with non-zero payloadLen");
    }

    AeInputEventV3 clean = ev;
    clean.flags &= ~kFlagWhilePaused;

    const AeGameV3* api = plugin_->api();
    if (api->apply_paused_command != nullptr) {
        clean.payload_offset = 0u;
        clean.payload_len    = payloadLen;

        auto applyTo = [&](void* targetState) {
            const int rc = api->apply_paused_command(targetState, &clean, payload, &outResult);
            if (rc != AE_V3_OK && outResult.status != AE_CMD_REJECTED) {
                outResult.status = AE_CMD_REJECTED;
                if (outResult.reject_code == 0u) outResult.reject_code = static_cast<uint32_t>(-rc);
            }
            // Refresh canonical state hash whenever post-call state is committed (even on AE_CMD_REJECTED)
            // so save() never pairs a stale pre-call hash with mutated state bytes.
            std::vector<uint8_t> bytes;
            captureSaveBytes(targetState, bytes);
            const uint64_t updatedHash = computeCanonicalStateHash(api, targetState, bytes);
            committedSummary_.state_hash_64 = updatedHash;
            if (!isOpen_) {
                openSummary_.state_hash_64 = updatedHash;
            }
        };

        // Preserve strict observer invariance with headless in-place execution and CanonicalTapeStepperV3:
        // always commit the post-call state slot (even when status == AE_CMD_REJECTED) so deterministic
        // plugin counters mutated inside apply_paused_command never depend on whether a snapshot reader exists.
        bool doneInPlace = false;
        if (!snapshotConsumerActive_.load(std::memory_order_acquire)) {
            std::lock_guard<std::mutex> ig(inPlaceMu_);
            if (!snapshotConsumerActive_.load(std::memory_order_relaxed)) {
                // Capture preimage before mutating baseSlot_ so a save_state failure rolls back
                // identically to the copy-on-write snapshot-observed path.
                std::vector<uint8_t> preimage(stateBytes_);
                std::memcpy(preimage.data(), baseSlot_->data, stateBytes_);
                const AeStepSummaryV3 prevCommittedSummary = committedSummary_;
                const AeStepSummaryV3 prevOpenSummary      = openSummary_;
                try {
                    applyTo(baseSlot_->data);
                } catch (...) {
                    std::memcpy(baseSlot_->data, preimage.data(), stateBytes_);
                    committedSummary_ = prevCommittedSummary;
                    openSummary_      = prevOpenSummary;
                    throw;
                }
                prevSlot_      = baseSlot_;
                prevIsRebased_ = true;
                commitWallNs_  = nowNs();
                snapshotGeneration_.fetch_add(1u, std::memory_order_release);
                doneInPlace = true;
            }
        }
        if (!doneInPlace) {
            auto nextSlot = acquireWritableSlot();
            std::memcpy(nextSlot->data, baseSlot_->data, stateBytes_);
            nextSlot->initialized = true;
            ++stateCopyCount_;
            stateCopyBytesTotal_ += stateBytes_;
            applyTo(nextSlot->data);
            baseSlot_      = std::move(nextSlot);
            prevSlot_      = baseSlot_;
            prevIsRebased_ = true;
            commitWallNs_  = nowNs();
            publishCommittedSnapshot();
        }
        return true; // Applied immediately while paused
    }

    // Fallback when apply_paused_command == NULL: deterministically queue for the next resume tick boundary.
    QueuedPaused q;
    q.ev = clean;
    if (payloadLen > 0u) {
        q.payload.assign(payload, payload + payloadLen);
    }
    q.ev.payload_offset = 0u;
    q.ev.payload_len    = static_cast<uint32_t>(q.payload.size());
    pausedQueue_.push_back(std::move(q));
    pendingPausedAtomic_.store(pausedQueue_.size() + openDrainedPaused_.size(), std::memory_order_release);
    if (snapshotConsumerActive_.load(std::memory_order_acquire)) {
        publishCommittedSnapshot();
    }
    outResult.status = AE_CMD_ACCEPTED;
    std::snprintf(outResult.diag_field, sizeof(outResult.diag_field), "paused_queue");
    std::snprintf(outResult.diag_msg, sizeof(outResult.diag_msg), "queued_for_resume_tick");
    return false; // Queued for resume tick
}

void StepperV3::adoptPendingPausedFrom(const StepperV3& src) {
    pausedQueue_ = src.pausedQueue_;
    pendingPausedAtomic_.store(pausedQueue_.size() + openDrainedPaused_.size(), std::memory_order_release);
    if (snapshotConsumerActive_.load(std::memory_order_acquire)) {
        publishCommittedSnapshot();
    }
}

void StepperV3::buildStepBatch(const std::vector<QueuedPaused>& drainedPaused,
                               const std::vector<AeInputEventV3>& events,
                               const std::vector<uint8_t>& payload,
                               std::vector<AeInputEventV3>& outBatch,
                               std::vector<uint8_t>& outBatchPayload) const {
    const AeGameV3* api = plugin_->api();
    if (drainedPaused.size() > api->max_events_per_tick ||
        events.size() > api->max_events_per_tick - drainedPaused.size()) {
        throw SessionError("INPUT_TRUNCATION", "Events per tick exceeded plugin max_events_per_tick");
    }

    constexpr size_t kMaxPayloadBytes = static_cast<size_t>(std::numeric_limits<uint32_t>::max());
    size_t totalPayloadBytes = 0u;
    for (const auto& qp : drainedPaused) {
        if (qp.payload.size() > kMaxPayloadBytes - totalPayloadBytes) {
            throw SessionError("INPUT_INVALID", "Aggregate paused payload size exceeds uint32 wire limit");
        }
        totalPayloadBytes += qp.payload.size();
    }
    for (const auto& oe : events) {
        if (oe.payload_len > 0u) {
            if (oe.payload_offset > payload.size() ||
                oe.payload_len > payload.size() - oe.payload_offset) {
                throw SessionError("INPUT_INVALID", "Event payload slice out of bounds");
            }
            if (oe.payload_len > kMaxPayloadBytes - totalPayloadBytes) {
                throw SessionError("INPUT_INVALID", "Aggregate tick payload size exceeds uint32 wire limit");
            }
            totalPayloadBytes += oe.payload_len;
        }
    }

    outBatch.clear();
    outBatchPayload.clear();
    const size_t needEvents = drainedPaused.size() + events.size();
    if (outBatch.capacity() < needEvents) {
        outBatch.reserve(needEvents);
    }
    if (outBatchPayload.capacity() < totalPayloadBytes) {
        outBatchPayload.reserve(totalPayloadBytes);
    }

    for (const auto& qp : drainedPaused) {
        AeInputEventV3 e = qp.ev;
        e.tick = committedTicks_;
        if (!qp.payload.empty()) {
            e.payload_offset = static_cast<uint32_t>(outBatchPayload.size());
            e.payload_len    = static_cast<uint32_t>(qp.payload.size());
            outBatchPayload.insert(outBatchPayload.end(), qp.payload.begin(), qp.payload.end());
        } else {
            e.payload_offset = 0u;
            e.payload_len    = 0u;
        }
        outBatch.push_back(e);
    }
    for (const auto& oe : events) {
        AeInputEventV3 e = oe;
        e.tick = committedTicks_;
        if (oe.payload_len > 0u) {
            e.payload_offset = static_cast<uint32_t>(outBatchPayload.size());
            outBatchPayload.insert(outBatchPayload.end(),
                                   payload.begin() + static_cast<std::ptrdiff_t>(oe.payload_offset),
                                   payload.begin() + static_cast<std::ptrdiff_t>(oe.payload_offset) +
                                       static_cast<std::ptrdiff_t>(oe.payload_len));
        } else {
            e.payload_offset = 0u;
            e.payload_len    = 0u;
        }
        outBatch.push_back(e);
    }
}

void StepperV3::prepareStepBatch(const std::vector<QueuedPaused>& drainedPaused,
                                 const std::vector<AeInputEventV3>& events,
                                 const std::vector<uint8_t>& payload) {
    buildStepBatch(drainedPaused, events, payload, stepBatch_, stepBatchPayload_);
}

void StepperV3::fillCommittedOutputs(const void* committedStatePtr,
                                     const std::vector<AeInputEventV3>& events,
                                     const std::vector<uint8_t>& /*payload*/,
                                     const AeHostSpeedV3& hostSpeed,
                                     const AeStepSummaryV3& summary,
                                     int32_t revision,
                                     CommittedStepV3& out) const {
    out.tick           = committedTicks_;
    out.revision       = revision;
    out.summary        = summary;
    out.speed          = hostSpeed;
    out.events.assign(events.begin(), events.end());
    out.executedEvents.assign(stepBatch_.begin(), stepBatch_.end());
    out.payload.assign(stepBatchPayload_.begin(), stepBatchPayload_.end());
    if (stepBatch_.size() >= out.events.size()) {
        const size_t drainedCount = stepBatch_.size() - out.events.size();
        for (size_t i = 0u; i < out.events.size(); ++i) {
            out.events[i].payload_offset = stepBatch_[drainedCount + i].payload_offset;
            out.events[i].payload_len    = stepBatch_[drainedCount + i].payload_len;
        }
    }
    out.commandResults.assign(openCmdResults_.begin(), openCmdResults_.end());
    out.audioEvents.clear();

    const AeGameV3* api = plugin_->api();
    if (api->extract_step_events) {
        const uint32_t hudCap          = std::max<uint32_t>(32u, plugin_->spec().max_hud_slots);
        constexpr uint32_t kContactCap = 64u;
        constexpr uint32_t kAudioCap   = 64u;
        std::vector<AeHudSlotV2> hud(hudCap);
        AeContactEventV2 contacts[kContactCap]{};
        AeAudioEventV3 audio[kAudioCap]{};
        uint32_t hc = hudCap, cc = kContactCap, ac = kAudioCap;
        const int erc = api->extract_step_events(committedStatePtr, hud.data(), &hc, contacts, &cc, audio, &ac);
        if (erc != AE_V3_OK || hc > hudCap || cc > kContactCap || ac > kAudioCap) {
            throw SessionError("RULES_FAILED",
                               "Plugin extract_step_events failed or returned out-of-range counts at tick " +
                                   std::to_string(committedTicks_));
        }
        out.audioEvents.assign(audio, audio + ac);
    }

    const uint32_t samplesPerTick = static_cast<uint32_t>(plugin_->samplesPerTick());
    const size_t pcmCount = static_cast<size_t>(samplesPerTick) * 2u;
    out.audioPcm.resize(pcmCount);
    std::fill(out.audioPcm.begin(), out.audioPcm.end(), 0.0f);
    if (api->synth_audio_block) {
        uint64_t startSample = 0u;
        if (!ae_clock_event_sample_checked(&plugin_->spec().clock, committedTicks_, 0u, &startSample)) {
            throw SessionError("CLOCK_INVALID", "Audio sample clock overflow at tick " + std::to_string(committedTicks_));
        }
        const int arc = api->synth_audio_block(
            committedStatePtr, startSample, samplesPerTick, plugin_->sampleHz(), out.audioPcm.data());
        if (arc != AE_V3_OK) {
            throw SessionError("RULES_FAILED",
                               "Plugin synth_audio_block failed rc=" + std::to_string(arc) +
                                   " at tick " + std::to_string(committedTicks_));
        }
    }
}

void StepperV3::runStepIntoLive(const std::vector<QueuedPaused>& drainedPaused,
                                const std::vector<AeInputEventV3>& events,
                                const std::vector<uint8_t>& payload,
                                const AeHostSpeedV3& hostSpeed) {
    const auto spErr = ae::core::validateHostSpeedV3(hostSpeed);
    if (!spErr.ok) {
        throw SessionError(spErr.code, spErr.message);
    }
    std::vector<AeInputEventV3> nextBatch;
    std::vector<uint8_t>        nextBatchPayload;
    buildStepBatch(drainedPaused, events, payload, nextBatch, nextBatchPayload);

    // Stage into a separate writable slot so a failed amend() leaves liveSlot_ and open state 100% intact.
    auto stagedSlot = acquireWritableSlot();
    std::memcpy(stagedSlot->data, baseSlot_->data, stateBytes_);
    stagedSlot->initialized = true;
    ++stateCopyCount_;
    stateCopyBytesTotal_ += stateBytes_;

    const AeGameV3* api = plugin_->api();
    const uint32_t evCnt = static_cast<uint32_t>(nextBatch.size());
    std::vector<AeCommandResultV3> nextCmdResults(std::max<size_t>(1u, nextBatch.size()), AeCommandResultV3{});
    uint32_t resCnt = evCnt;
    AeStepSummaryV3 sum{};
    const int rc = api->step_v3(
        stagedSlot->data,
        evCnt > 0u ? nextBatch.data() : nullptr,
        evCnt,
        nextBatchPayload.empty() ? nullptr : nextBatchPayload.data(),
        static_cast<uint32_t>(nextBatchPayload.size()),
        &hostSpeed,
        &sum,
        evCnt > 0u ? nextCmdResults.data() : nullptr,
        &resCnt);
    if (rc != AE_V3_OK) {
        const char* err = api->get_last_error ? api->get_last_error(stagedSlot->data) : "step_v3 failed";
        throw SessionError("RULES_FAILED", std::string("step_v3 failed: ") + (err ? err : "unknown"));
    }
    if (resCnt > evCnt) {
        throw SessionError("INPUT_TRUNCATION", "step_v3 returned out-of-range command_result_count");
    }
    nextCmdResults.resize(resCnt);

    liveSlot_         = std::move(stagedSlot);
    stepBatch_        = std::move(nextBatch);
    stepBatchPayload_ = std::move(nextBatchPayload);
    openCmdResults_   = std::move(nextCmdResults);
    openSummary_      = sum;
    openSpeed_        = hostSpeed;
    isOpen_           = true;
}

const AeStepSummaryV3& StepperV3::begin(const std::vector<AeInputEventV3>& events,
                                        const std::vector<uint8_t>& payload,
                                        const AeHostSpeedV3& hostSpeed) {
    ensureNotPoisoned("begin");
    ensureNotFinished("begin");
    static const std::vector<QueuedPaused> kEmptyDrained;
    const auto& stagedDrained = (hostSpeed.speed_num > 0u) ? pausedQueue_ : kEmptyDrained;

    // Validate and step BEFORE consuming pausedQueue_ so capacity/plugin failure preserves queued inputs in FIFO order.
    runStepIntoLive(stagedDrained, events, payload, hostSpeed);

    openEvents_  = events;
    openPayload_ = payload;
    openDrainedPaused_.clear();
    if (hostSpeed.speed_num > 0u && !pausedQueue_.empty()) {
        openDrainedPaused_.swap(pausedQueue_);
        // Retain pending count until commitInto() publishes the step into baseSlot_.
        pendingPausedAtomic_.store(openDrainedPaused_.size(), std::memory_order_release);
    }
    openRevision_ = 0;
    return openSummary_;
}

const AeStepSummaryV3& StepperV3::amend(const std::vector<AeInputEventV3>& moreEvents,
                                        const std::vector<uint8_t>& morePayload,
                                        const AeHostSpeedV3& hostSpeed) {
    ensureNotPoisoned("amend");
    ensureNotFinished("amend");
    if (!isOpen_) {
        return begin(moreEvents, morePayload, hostSpeed);
    }
    constexpr size_t kMaxPayloadBytes = static_cast<size_t>(std::numeric_limits<uint32_t>::max());
    if (morePayload.size() > kMaxPayloadBytes - openPayload_.size()) {
        throw SessionError("INPUT_INVALID", "amend(): combined payload exceeds uint32 wire limit");
    }
    for (const auto& ev : moreEvents) {
        if (ev.payload_len > 0u) {
            if (ev.payload_offset > morePayload.size() ||
                ev.payload_len > morePayload.size() - ev.payload_offset) {
                throw SessionError("INPUT_INVALID", "amend(): event payload slice out of bounds");
            }
        }
    }

    std::vector<AeInputEventV3> nextEvents = openEvents_;
    std::vector<uint8_t>        nextPayload = openPayload_;
    const uint32_t baseOff = static_cast<uint32_t>(nextPayload.size());
    nextPayload.insert(nextPayload.end(), morePayload.begin(), morePayload.end());
    nextEvents.reserve(nextEvents.size() + moreEvents.size());
    for (auto ev : moreEvents) {
        if (ev.payload_len > 0u) ev.payload_offset += baseOff;
        else { ev.payload_offset = 0u; }
        nextEvents.push_back(ev);
    }

    // Re-execute on staged vectors first so openEvents_/openPayload_/pausedQueue_/openDrainedPaused_
    // remain intact on failure across all speed transitions (0/1->1/1, 1/1->0/1, 1/1->1/1, 0/1->0/1).
    static const std::vector<QueuedPaused> kEmptyDrained;
    std::vector<QueuedPaused> combinedDrained;
    const std::vector<QueuedPaused>* stagedDrained = &kEmptyDrained;
    if (hostSpeed.speed_num > 0u) {
        if (pausedQueue_.empty()) {
            stagedDrained = &openDrainedPaused_;
        } else if (openDrainedPaused_.empty()) {
            stagedDrained = &pausedQueue_;
        } else {
            combinedDrained.reserve(openDrainedPaused_.size() + pausedQueue_.size());
            combinedDrained.insert(combinedDrained.end(), openDrainedPaused_.begin(), openDrainedPaused_.end());
            combinedDrained.insert(combinedDrained.end(), pausedQueue_.begin(), pausedQueue_.end());
            stagedDrained = &combinedDrained;
        }
    }

    runStepIntoLive(*stagedDrained, nextEvents, nextPayload, hostSpeed);
    if (hostSpeed.speed_num > 0u) {
        if (!pausedQueue_.empty()) {
            if (openDrainedPaused_.empty()) {
                openDrainedPaused_.swap(pausedQueue_);
            } else {
                openDrainedPaused_.insert(openDrainedPaused_.end(),
                                          std::make_move_iterator(pausedQueue_.begin()),
                                          std::make_move_iterator(pausedQueue_.end()));
                pausedQueue_.clear();
            }
        }
    } else if (!openDrainedPaused_.empty()) {
        openDrainedPaused_.insert(openDrainedPaused_.end(),
                                  std::make_move_iterator(pausedQueue_.begin()),
                                  std::make_move_iterator(pausedQueue_.end()));
        pausedQueue_.swap(openDrainedPaused_);
        openDrainedPaused_.clear();
    }
    pendingPausedAtomic_.store(pausedQueue_.size() + openDrainedPaused_.size(), std::memory_order_release);
    openEvents_  = std::move(nextEvents);
    openPayload_ = std::move(nextPayload);
    ++openRevision_;
    return openSummary_;
}

void StepperV3::commitInto(CommittedStepV3& out) {
    ensureNotPoisoned("commit");
    if (!isOpen_ || !liveSlot_) {
        throw SessionError("STEPPER_STATE", "commit() called with no open step");
    }
    fillCommittedOutputs(liveSlot_->data, openEvents_, openPayload_, openSpeed_, openSummary_, openRevision_, out);

    if (openRevision_ > 0) ++amendedFrames_;

    const AeStepSummaryV3 finalSummary = openSummary_;
    isOpen_       = false;
    openRevision_ = 0;
    openEvents_.clear();
    openPayload_.clear();
    openCmdResults_.clear();

    // Zero-copy pointer rotation: prevSlot_ <- baseSlot_ <- liveSlot_ (0 bytes memcpy!).
    // Linearizability guarantee for concurrent saveFromSnapshot():
    //   - Headless: update baseSlot_, clear openDrainedPaused_, and lower pendingPausedAtomic_
    //     all inside inPlaceMu_ so a racing first acquireCommittedSnapshot() never observes
    //     {old baseSlot_, pending == 0}.
    //   - Observed: clear openDrainedPaused_, publish new snapshot with post-step pending count,
    //     and ONLY THEN lower pendingPausedAtomic_ so saveFromSnapshot() never observes
    //     {old snapshot, pending == 0}.
    bool rotatedHeadless = false;
    if (!snapshotConsumerActive_.load(std::memory_order_acquire)) {
        std::lock_guard<std::mutex> ig(inPlaceMu_);
        if (!snapshotConsumerActive_.load(std::memory_order_relaxed)) {
            prevSlot_         = std::move(baseSlot_);
            baseSlot_         = std::move(liveSlot_);
            prevIsRebased_    = false;
            committedSummary_ = finalSummary;
            ++committedTicks_;
            commitWallNs_     = nowNs();
            openDrainedPaused_.clear();
            pendingPausedAtomic_.store(pausedQueue_.size(), std::memory_order_release);
            snapshotGeneration_.fetch_add(1u, std::memory_order_release);
            rotatedHeadless = true;
        }
    }
    if (!rotatedHeadless) {
        prevSlot_         = std::move(baseSlot_);
        baseSlot_         = std::move(liveSlot_);
        prevIsRebased_    = false;
        committedSummary_ = finalSummary;
        ++committedTicks_;
        commitWallNs_     = nowNs();
        openDrainedPaused_.clear();
        publishCommittedSnapshot();
        pendingPausedAtomic_.store(pausedQueue_.size(), std::memory_order_release);
    }
}

CommittedStepV3 StepperV3::commit() {
    CommittedStepV3 out;
    commitInto(out);
    return out;
}

void StepperV3::stepCommittedInto(const std::vector<AeInputEventV3>& events,
                                  const std::vector<uint8_t>& payload,
                                  const AeHostSpeedV3& hostSpeed,
                                  CommittedStepV3& out) {
    ensureNotPoisoned("stepCommitted");
    ensureNotFinished("stepCommitted");
    if (isOpen_) {
        throw SessionError("STEPPER_STATE", "stepCommitted() called while step is open");
    }
    const auto spErr = ae::core::validateHostSpeedV3(hostSpeed);
    if (!spErr.ok) {
        throw SessionError(spErr.code, spErr.message);
    }

    static const std::vector<QueuedPaused> kEmptyDrained;
    const auto& stagedDrained = (hostSpeed.speed_num > 0u) ? pausedQueue_ : kEmptyDrained;
    prepareStepBatch(stagedDrained, events, payload);

    const AeGameV3* api = plugin_->api();
    const uint32_t evCnt = static_cast<uint32_t>(stepBatch_.size());
    bool ranInPlace = false;
    if (!snapshotConsumerActive_.load(std::memory_order_acquire)) {
        std::lock_guard<std::mutex> ig(inPlaceMu_);
        if (!snapshotConsumerActive_.load(std::memory_order_relaxed)) {
            void* targetState = baseSlot_->data;
            openCmdResults_.assign(std::max<size_t>(1u, stepBatch_.size()), AeCommandResultV3{});
            uint32_t resCnt = evCnt;
            AeStepSummaryV3 sum{};
            try {
                const int rc = api->step_v3(
                    targetState,
                    evCnt > 0u ? stepBatch_.data() : nullptr,
                    evCnt,
                    stepBatchPayload_.empty() ? nullptr : stepBatchPayload_.data(),
                    static_cast<uint32_t>(stepBatchPayload_.size()),
                    &hostSpeed,
                    &sum,
                    evCnt > 0u ? openCmdResults_.data() : nullptr,
                    &resCnt);
                if (rc != AE_V3_OK) {
                    const char* err = api->get_last_error ? api->get_last_error(targetState) : "step_v3 failed";
                    const std::string msg = std::string("step_v3 failed: ") + (err ? err : "unknown");
                    poisonReason_ = msg;
                    statePoisoned_.store(true, std::memory_order_release);
                    openCmdResults_.clear();
                    throw SessionError("RULES_FAILED", msg);
                }
                if (resCnt > evCnt) {
                    const std::string msg = "step_v3 returned out-of-range command_result_count";
                    poisonReason_ = msg;
                    statePoisoned_.store(true, std::memory_order_release);
                    openCmdResults_.clear();
                    throw SessionError("INPUT_TRUNCATION", msg);
                }
                openCmdResults_.resize(resCnt);

                fillCommittedOutputs(targetState, events, payload, hostSpeed, sum, 0, out);
            } catch (const SessionError& e) {
                if (!statePoisoned_.load(std::memory_order_acquire)) {
                    poisonReason_ = e.what();
                    statePoisoned_.store(true, std::memory_order_release);
                }
                openCmdResults_.clear();
                throw;
            } catch (const std::exception& e) {
                if (!statePoisoned_.load(std::memory_order_acquire)) {
                    poisonReason_ = e.what();
                    statePoisoned_.store(true, std::memory_order_release);
                }
                openCmdResults_.clear();
                throw;
            }

            prevSlot_         = baseSlot_;
            prevIsRebased_    = true;
            committedSummary_ = sum;
            openSummary_      = sum;
            openSpeed_        = hostSpeed;
            ++committedTicks_;
            commitWallNs_     = nowNs();
            openCmdResults_.clear();
            if (hostSpeed.speed_num > 0u) {
                pausedQueue_.clear();
                pendingPausedAtomic_.store(0u, std::memory_order_release);
            }
            snapshotGeneration_.fetch_add(1u, std::memory_order_release);
            ranInPlace = true;
        }
    }
    if (ranInPlace) return;

    // A snapshot consumer (buildFrame / acquireCommittedSnapshot) is active:
    // preserve immutable baseSlot_ via 1-copy step into a recycled writable slot + zero-copy publish.
    auto nextSlot = acquireWritableSlot();
    std::memcpy(nextSlot->data, baseSlot_->data, stateBytes_);
    nextSlot->initialized = true;
    ++stateCopyCount_;
    stateCopyBytesTotal_ += stateBytes_;

    openCmdResults_.assign(std::max<size_t>(1u, stepBatch_.size()), AeCommandResultV3{});
    uint32_t resCnt = evCnt;
    AeStepSummaryV3 sum{};
    const int rc = api->step_v3(
        nextSlot->data,
        evCnt > 0u ? stepBatch_.data() : nullptr,
        evCnt,
        stepBatchPayload_.empty() ? nullptr : stepBatchPayload_.data(),
        static_cast<uint32_t>(stepBatchPayload_.size()),
        &hostSpeed,
        &sum,
        evCnt > 0u ? openCmdResults_.data() : nullptr,
        &resCnt);
    if (rc != AE_V3_OK) {
        const char* err = api->get_last_error ? api->get_last_error(nextSlot->data) : "step_v3 failed";
        openCmdResults_.clear();
        throw SessionError("RULES_FAILED", std::string("step_v3 failed: ") + (err ? err : "unknown"));
    }
    if (resCnt > evCnt) {
        openCmdResults_.clear();
        throw SessionError("INPUT_TRUNCATION", "step_v3 returned out-of-range command_result_count");
    }
    openCmdResults_.resize(resCnt);

    fillCommittedOutputs(nextSlot->data, events, payload, hostSpeed, sum, 0, out);

    prevSlot_         = std::move(baseSlot_);
    baseSlot_         = std::move(nextSlot);
    prevIsRebased_    = false;
    committedSummary_ = sum;
    openSummary_      = sum;
    openSpeed_        = hostSpeed;
    ++committedTicks_;
    commitWallNs_     = nowNs();
    openCmdResults_.clear();
    if (hostSpeed.speed_num > 0u) {
        pausedQueue_.clear();
    }
    publishCommittedSnapshot();
    if (hostSpeed.speed_num > 0u) {
        pendingPausedAtomic_.store(0u, std::memory_order_release);
    }
}

CommittedStepV3 StepperV3::stepCommitted(const std::vector<AeInputEventV3>& events,
                                         const std::vector<uint8_t>& payload,
                                         const AeHostSpeedV3& hostSpeed) {
    CommittedStepV3 out;
    stepCommittedInto(events, payload, hostSpeed, out);
    return out;
}

SaveV3 StepperV3::captureSaveUnchecked() const {
    SaveV3 s;
    s.container_format  = ae::core::SaveContainerFormat::Lss2;
    s.game_identity     = plugin_->identity();
    s.schema_version    = plugin_->api()->state_schema_version;
    s.game_id_hash      = ae::core::computeSaveGameIdHash(plugin_->gameId());
    s.seed              = seed_;
    s.config_xxh3_64    = configHash_;
    s.data_pack_xxh3_64 = dataPackHash_;
    s.tick              = committedTicks_;
    s.elapsed_ms        = committedSummary_.elapsed_ms;
    s.state_hash_64     = committedSummary_.state_hash_64;
    s.exec_state        = committedSummary_.exec_state;
    {
        std::lock_guard<std::mutex> ig(inPlaceMu_);
        captureSaveBytes(baseSlot_->data, s.payload);
    }
    s.payload_xxh3_64   = s.payload.empty()
        ? ae::core::xxh3_64("", 0, ae::core::kSaveLss2PayloadSeed)
        : ae::core::xxh3_64(s.payload.data(), s.payload.size(), ae::core::kSaveLss2PayloadSeed);
    return s;
}

SaveV3 StepperV3::save() const {
    ensureNotPoisoned("save");
    const size_t totalPending = pausedQueue_.size() + openDrainedPaused_.size();
    if (totalPending > 0u) {
        throw SessionError("SAVE_PENDING_QUEUE_NONEMPTY",
                           "Cannot write standalone LSS2 save while " +
                               std::to_string(totalPending) +
                               " unconsumed paused command(s) remain in host queue; step/resume, call "
                               "clearPendingPaused(), or use saveHostCheckpoint()");
    }
    return captureSaveUnchecked();
}

SaveV3 StepperV3::saveFromSnapshot() const {
    ensureNotPoisoned("saveFromSnapshot");
    const auto snap = acquireCommittedSnapshot();
    if (!snap || !snap->curr_state || !snap->plugin) {
        return save();
    }
    const size_t pendingCnt = std::max(snap->pending_paused_count,
                                       pendingPausedAtomic_.load(std::memory_order_acquire));
    if (pendingCnt > 0u) {
        throw SessionError("SAVE_PENDING_QUEUE_NONEMPTY",
                           "Cannot write standalone LSS2 save while " +
                               std::to_string(pendingCnt) +
                               " unconsumed paused command(s) remain in host queue; step/resume, call "
                               "clearPendingPaused(), or use saveHostCheckpoint()");
    }
    const PluginV3& snapPlugin = *snap->plugin;
    SaveV3 s;
    s.container_format  = ae::core::SaveContainerFormat::Lss2;
    s.game_identity     = snapPlugin.identity();
    s.schema_version    = snapPlugin.api()->state_schema_version;
    s.game_id_hash      = ae::core::computeSaveGameIdHash(snapPlugin.gameId());
    s.seed              = snap->seed;
    s.config_xxh3_64    = snap->config_xxh3_64;
    s.data_pack_xxh3_64 = snap->data_pack_xxh3_64;
    s.tick              = snap->committed_tick;
    s.elapsed_ms        = snap->elapsed_ms;
    s.state_hash_64     = snap->state_hash_64;
    s.exec_state        = snap->exec_state;
    captureSaveBytesForPlugin(snapPlugin.api(), snap->state_bytes, snap->curr_state, s.payload);
    s.payload_xxh3_64   = s.payload.empty()
        ? ae::core::xxh3_64("", 0, ae::core::kSaveLss2PayloadSeed)
        : ae::core::xxh3_64(s.payload.data(), s.payload.size(), ae::core::kSaveLss2PayloadSeed);
    return s;
}

HostCheckpointV3 StepperV3::saveHostCheckpoint() const {
    ensureNotPoisoned("saveHostCheckpoint");
    HostCheckpointV3 cp;
    cp.save           = captureSaveUnchecked();
    cp.pending_paused = pendingPausedCommands();
    cp.exec_state     = committedSummary_.exec_state;
    return cp;
}

SaveLoadResult StepperV3::loadSaveAtomicImpl(const uint8_t* rawBytes,
                                             size_t rawLen,
                                             const std::string& label,
                                             const SaveLoadOptions& opts,
                                             const std::vector<PendingPausedCommandV3>* pendingPaused,
                                             bool hasExplicitExecState,
                                             uint32_t explicitExecState) {
    SaveLoadResult res;
    const AeGameV3* api = plugin_->api();
    res.to_schema_version = api->state_schema_version;

    // 1. Container parse & checksum validation (zero mutation of live state on error)
    ae::core::SaveParseResult parsed = ae::core::parseSaveContainer(rawBytes, rawLen, label);
    if (!parsed.ok()) {
        res.message = parsed.message;
        switch (parsed.error) {
            case ae::core::SaveParseError::InvalidMagic:
                res.error_code = SaveLoadErrorCode::InvalidMagic; break;
            case ae::core::SaveParseError::Truncated:
                res.error_code = SaveLoadErrorCode::Truncated; break;
            case ae::core::SaveParseError::UnsupportedFormat:
                res.error_code = SaveLoadErrorCode::UnsupportedFormatVersion; break;
            case ae::core::SaveParseError::HeaderChecksumError:
            case ae::core::SaveParseError::PayloadChecksumError:
                res.error_code = SaveLoadErrorCode::ChecksumMismatch; break;
            case ae::core::SaveParseError::SizeMismatch:
            case ae::core::SaveParseError::CorruptLayout:
            default:
                res.error_code = SaveLoadErrorCode::CorruptLayout; break;
        }
        return res;
    }

    const auto& sd = parsed.data;
    res.container_format    = sd.container_format;
    res.from_schema_version = sd.schema_version;

    // Fail closed if this LSS2 save is bound to a companion .hostcp checkpoint and the caller
    // invoked a standalone save loader without supplying verified companion host-queue state.
    if (sd.host_checkpoint_binding_hash != 0ULL && pendingPaused == nullptr) {
        res.error_code = SaveLoadErrorCode::HostCheckpointRequired;
        res.message    = "Save requires its bound .hostcp companion checkpoint (load via loadHostCheckpointAtomic): " +
                         label;
        return res;
    }

    if (hasExplicitExecState && explicitExecState != sd.exec_state) {
        res.error_code = SaveLoadErrorCode::CorruptLayout;
        res.message    = "Host checkpoint exec_state disagrees with LSS2 header exec_state in " + label;
        return res;
    }
    const uint32_t restoredExecState = hasExplicitExecState ? explicitExecState : sd.exec_state;

    // 2 & 3. Shared game identity, header hash, and schema version validation
    bool needsMigrate = false;
    const SaveMetaView mv{
        sd.game_identity,
        sd.schema_version,
        sd.game_id_hash,
        sd.config_xxh3_64,
        sd.data_pack_xxh3_64,
        sd.payload
    };
    if (!validateSaveMetadataForPlugin(*plugin_, configHash_, dataPackHash_, mv, opts, res, needsMigrate)) {
        return res;
    }
    const uint32_t curSchema = api->state_schema_version;

    // 4. Isolated staging load / migrate (create_v3 + direct load/migrate; never mutates live slots on error!)
    auto stagingSlot = std::make_shared<StateSlot>(plugin_, stateBytes_, stateAlign_);
    if (!stagingSlot || !stagingSlot->data) {
        res.error_code = SaveLoadErrorCode::PluginRejected;
        res.plugin_rc  = AE_V3_ERR_INVALID_ARG;
        res.message    = "Failed to allocate staging state buffer";
        return res;
    }
    const int crc = api->create_v3(
        sd.seed,
        configBytes_.empty() ? nullptr : configBytes_.data(),
        static_cast<uint32_t>(configBytes_.size()),
        dataPackBytes_.empty() ? nullptr : dataPackBytes_.data(),
        static_cast<uint32_t>(dataPackBytes_.size()),
        stagingSlot->data);
    if (crc != AE_V3_OK) {
        res.error_code = SaveLoadErrorCode::PluginRejected;
        res.plugin_rc  = crc;
        res.message    = "Plugin create_v3 failed during loadSaveAtomic with rc=" + std::to_string(crc);
        return res;
    }
    stagingSlot->initialized = true;

    const int lrc = loadOrMigrateIntoInitializedSlot(
        api, stagingSlot->data, sd.schema_version,
        sd.payload.data(), static_cast<uint32_t>(sd.payload.size()));
    if (lrc != AE_V3_OK) {
        res.plugin_rc = lrc;
        if (lrc == AE_V3_ERR_UNSUPPORTED_VER) {
            res.error_code = SaveLoadErrorCode::UnsupportedSchemaVersion;
        } else {
            res.error_code = SaveLoadErrorCode::PluginRejected;
        }
        res.message = "Plugin rejected save/migrate with rc=" + std::to_string(lrc);
        return res;
    }

    // Verify upgraded state can be serialized deterministically before committing to live slots
    std::vector<uint8_t> upgradedBytes;
    try {
        captureSaveBytes(stagingSlot->data, upgradedBytes);
    } catch (const std::exception& ex) {
        res.error_code = SaveLoadErrorCode::PluginRejected;
        res.plugin_rc  = AE_V3_ERR_CORRUPT_STATE;
        res.message    = std::string("Post-load save_state validation failed: ") + ex.what();
        return res;
    }

    // 5. Commit atomically into live stepper slots via zero-copy pointer swap
    if (slotPool_.size() < kMaxStateSlotPool) {
        slotPool_.push_back(stagingSlot);
    }
    const uint64_t restoredHash = computeCanonicalStateHash(
        api, stagingSlot->data, upgradedBytes,
        needsMigrate ? 0ULL : sd.state_hash_64);
    auto applyMeta = [&]() {
        seed_           = sd.seed;
        committedTicks_ = sd.tick;
        committedSummary_ = makeRestoredSummary(
            sd.tick, sd.elapsed_ms, restoredHash,
            configHash_, dataPackHash_, curSchema, 1u, 1u);
        if (restoredExecState <= AE_EXEC_FINISHED) {
            committedSummary_.exec_state = restoredExecState;
        }
        openSummary_  = committedSummary_;
        isOpen_       = false;
        openRevision_ = 0;
        openEvents_.clear();
        openPayload_.clear();
        openCmdResults_.clear();
        openDrainedPaused_.clear();
        pausedQueue_.clear();
        if (pendingPaused != nullptr) {
            pausedQueue_.reserve(pendingPaused->size());
            for (const auto& item : *pendingPaused) {
                QueuedPaused q{};
                q.ev = item.event;
                q.ev.flags &= ~kFlagWhilePaused;
                q.payload = item.payload;
                q.ev.payload_offset = 0u;
                q.ev.payload_len    = static_cast<uint32_t>(q.payload.size());
                pausedQueue_.push_back(std::move(q));
            }
        }
        prevIsRebased_ = true;
        commitWallNs_  = nowNs();
        poisonReason_.clear();
        statePoisoned_.store(false, std::memory_order_release);
    };

    bool swappedHeadless = false;
    if (!snapshotConsumerActive_.load(std::memory_order_acquire)) {
        std::lock_guard<std::mutex> ig(inPlaceMu_);
        if (!snapshotConsumerActive_.load(std::memory_order_relaxed)) {
            baseSlot_ = stagingSlot;
            prevSlot_ = stagingSlot;
            liveSlot_.reset();
            applyMeta();
            pendingPausedAtomic_.store(pausedQueue_.size(), std::memory_order_release);
            snapshotGeneration_.fetch_add(1u, std::memory_order_release);
            swappedHeadless = true;
        }
    }
    if (!swappedHeadless) {
        baseSlot_ = stagingSlot;
        prevSlot_ = stagingSlot;
        liveSlot_.reset();
        applyMeta();
        if (!pausedQueue_.empty()) {
            pendingPausedAtomic_.store(pausedQueue_.size(), std::memory_order_release);
            publishCommittedSnapshot();
        } else {
            publishCommittedSnapshot();
            pendingPausedAtomic_.store(0u, std::memory_order_release);
        }
    }

    res.ok               = true;
    res.migrated         = needsMigrate;
    res.error_code       = SaveLoadErrorCode::Ok;
    res.plugin_rc        = AE_V3_OK;
    res.upgraded_payload = std::move(upgradedBytes);
    return res;
}

SaveLoadResult StepperV3::loadSaveAtomic(const uint8_t* rawBytes,
                                         size_t rawLen,
                                         const std::string& label,
                                         const SaveLoadOptions& opts) {
    return loadSaveAtomicImpl(rawBytes, rawLen, label, opts, nullptr, false, AE_EXEC_RUNNING);
}

SaveLoadResult StepperV3::loadHostCheckpointAtomic(const HostCheckpointV3& checkpoint,
                                                   const SaveLoadOptions& opts) {
    if (checkpoint.save.host_checkpoint_binding_hash != 0ULL) {
        constexpr uint64_t kHostCheckpointBindingSeed = 0x41454843424E44ULL;
        const auto raw = checkpoint.encodePendingQueue();
        const uint64_t h = raw.empty()
            ? ae::core::xxh3_64("", 0u, kHostCheckpointBindingSeed)
            : ae::core::xxh3_64(raw.data(), raw.size(), kHostCheckpointBindingSeed);
        const uint64_t expectedBinding = (h != 0ULL) ? h : 1ULL;
        if (checkpoint.save.host_checkpoint_binding_hash != expectedBinding) {
            SaveLoadResult r;
            r.error_code = SaveLoadErrorCode::CorruptLayout;
            r.message    = "HostCheckpointV3 pending queue digest does not match bound LSS2 save";
            return r;
        }
    }
    SaveV3 boundCopy = checkpoint.save;
    if (boundCopy.host_checkpoint_binding_hash == 0ULL) {
        boundCopy.exec_state = checkpoint.exec_state;
    }
    const std::vector<uint8_t> encoded = boundCopy.encode();
    return loadSaveAtomicImpl(encoded.data(), encoded.size(), "<host_checkpoint>", opts,
                              &checkpoint.pending_paused, true, checkpoint.exec_state);
}

SaveLoadResult StepperV3::loadSaveFileAtomic(const std::string& filePath,
                                             const SaveLoadOptions& opts) {
    std::ifstream f(filePath, std::ios::binary | std::ios::ate);
    if (!f) {
        SaveLoadResult r;
        r.error_code = SaveLoadErrorCode::FileNotFound;
        r.message    = "Cannot open save file: " + filePath;
        return r;
    }
    const std::streamsize sz = f.tellg();
    if (sz < 0) {
        SaveLoadResult r;
        r.error_code = SaveLoadErrorCode::ReadFailed;
        r.message    = "Cannot stat save file: " + filePath;
        return r;
    }
    std::vector<uint8_t> buf(static_cast<size_t>(sz));
    f.seekg(0, std::ios::beg);
    if (sz > 0 && !f.read(reinterpret_cast<char*>(buf.data()), sz)) {
        SaveLoadResult r;
        r.error_code = SaveLoadErrorCode::ReadFailed;
        r.message    = "Failed reading save file: " + filePath;
        return r;
    }
    return loadSaveAtomic(buf.data(), buf.size(), filePath, opts);
}

HotReloadResultV3 StepperV3::hotReload(const std::string& newLibraryPath) {
    using Clock = std::chrono::steady_clock;
    const auto t0 = Clock::now();
    HotReloadResultV3 res{};
    res.old_schema_version = plugin_ ? plugin_->api()->state_schema_version : 0u;

    std::lock_guard<std::mutex> ig(inPlaceMu_);
    auto failReload = [&](std::string code, std::string msg) -> HotReloadResultV3 {
        res.ok            = false;
        res.error_code    = std::move(code);
        res.error_message = res.error_code.empty() ? std::move(msg) : (res.error_code + ": " + msg);
        res.total_ms      = std::chrono::duration<double, std::milli>(Clock::now() - t0).count();
        return res;
    };

    if (statePoisoned_.load(std::memory_order_acquire)) {
        return failReload("STATE_POISONED",
                          "Cannot hot-reload while state slot is poisoned (" + poisonReason_ + ")");
    }
    if (isOpen_) {
        return failReload("STEPPER_STATE", "Cannot hot-reload while a fixed-step tick is open");
    }

    const auto tLd0 = Clock::now();
    std::shared_ptr<PluginV3> nextPlugin;
    try {
        const std::string avoid = plugin_ ? plugin_->stagedPath() : "";
        nextPlugin = PluginV3::loadVersioned(newLibraryPath, avoid);
    } catch (const SessionError& e) {
        res.load_verify_ms = std::chrono::duration<double, std::milli>(Clock::now() - tLd0).count();
        return failReload(e.code, e.what());
    } catch (const std::exception& e) {
        res.load_verify_ms = std::chrono::duration<double, std::milli>(Clock::now() - tLd0).count();
        return failReload("PLUGIN_LOAD", e.what());
    }
    res.load_verify_ms     = std::chrono::duration<double, std::milli>(Clock::now() - tLd0).count();
    res.new_schema_version = nextPlugin->api()->state_schema_version;
    res.staged_path        = nextPlugin->stagedPath();

    const AeGameV3* oldApi = plugin_->api();
    const AeGameV3* newApi = nextPlugin->api();
    const auto tHand0      = Clock::now();

    // 1. Identity validation
    if (nextPlugin->gameId() != plugin_->gameId()) {
        res.state_handoff_ms = std::chrono::duration<double, std::milli>(Clock::now() - tHand0).count();
        return failReload("GAME_ID_MISMATCH",
                          "Hot-reload game_id mismatch: '" + nextPlugin->gameId() + "' != '" + plugin_->gameId() + "'");
    }

    // 2. Clock rate & audio clock invariance validation (fixed_dt / sample_hz / block_frames MUST match)
    const AeRationalClock& oldClk = plugin_->spec().clock;
    const AeRationalClock& newClk = nextPlugin->spec().clock;
    const bool sameTickRate =
        (static_cast<uint64_t>(oldClk.tick_num) * static_cast<uint64_t>(newClk.tick_den)) ==
        (static_cast<uint64_t>(newClk.tick_num) * static_cast<uint64_t>(oldClk.tick_den));
    const bool sameAudioClk =
        (oldClk.audio_sample_hz == newClk.audio_sample_hz) &&
        (oldClk.audio_block_frames == newClk.audio_block_frames);
    if (!sameTickRate || !sameAudioClk) {
        res.state_handoff_ms = std::chrono::duration<double, std::milli>(Clock::now() - tHand0).count();
        return failReload("CLOCK_INVALID",
                          "Hot-reload cannot change tick or audio clock (" +
                              std::to_string(plugin_->tickHz()) + "Hz/" + std::to_string(oldClk.audio_sample_hz) +
                              "Hz -> " + std::to_string(nextPlugin->tickHz()) + "Hz/" +
                              std::to_string(newClk.audio_sample_hz) + "Hz)");
    }

    // 3. Schema compatibility & same-schema state layout validation
    if (res.old_schema_version > newApi->state_schema_version) {
        res.state_handoff_ms = std::chrono::duration<double, std::milli>(Clock::now() - tHand0).count();
        return failReload("UNSUPPORTED_SCHEMA_VERSION",
                          "Hot-reload cannot downgrade schema_version " +
                              std::to_string(res.old_schema_version) + " -> " +
                              std::to_string(newApi->state_schema_version));
    }
    if (res.old_schema_version < newApi->state_schema_version && !newApi->migrate) {
        res.state_handoff_ms = std::chrono::duration<double, std::milli>(Clock::now() - tHand0).count();
        return failReload("MIGRATION_UNAVAILABLE",
                          "Hot-reload target plugin does not implement migrate() for schema_version " +
                              std::to_string(res.old_schema_version) + " -> " +
                              std::to_string(newApi->state_schema_version));
    }
    const bool sameSchemaVersion = (newApi->state_schema_version == res.old_schema_version);
    if (sameSchemaVersion &&
        (newApi->state_bytes != stateBytes_ || newApi->state_align != oldApi->state_align)) {
        res.state_handoff_ms = std::chrono::duration<double, std::milli>(Clock::now() - tHand0).count();
        return failReload("STATE_LAYOUT_MISMATCH",
                          "Hot-reload same-schema plugin changed state layout (" +
                              std::to_string(stateBytes_) + "B/align " + std::to_string(oldApi->state_align) +
                              " -> " + std::to_string(newApi->state_bytes) + "B/align " +
                              std::to_string(newApi->state_align) + ")");
    }

    const uint32_t prevExecState = committedSummary_.exec_state;

    if (sameSchemaVersion && nextPlugin->onHotReloadFn() != nullptr) {
        // Copy-on-write candidate handoff: NEVER mutate committed/held baseSlot_ in place so held
        // snapshots remain immutable and rejected on_hot_reload hooks leave baseSlot_ 0-byte untouched.
        auto candidate = std::make_shared<StateSlot>(nextPlugin, stateBytes_, stateAlign_);
        if (!candidate || !candidate->data) {
            res.state_handoff_ms = std::chrono::duration<double, std::milli>(Clock::now() - tHand0).count();
            return failReload("OUT_OF_MEMORY", "Hot-reload candidate slot allocation failed");
        }
        std::memcpy(candidate->data, baseSlot_->data, stateBytes_);
        ++stateCopyCount_;
        stateCopyBytesTotal_ += stateBytes_;
        const int hrc = nextPlugin->onHotReloadFn()(
            candidate->data,
            configBytes_.empty() ? nullptr : configBytes_.data(),
            static_cast<uint32_t>(configBytes_.size()),
            dataPackBytes_.empty() ? nullptr : dataPackBytes_.data(),
            static_cast<uint32_t>(dataPackBytes_.size()));
        if (hrc != AE_V3_OK) {
            res.state_handoff_ms = std::chrono::duration<double, std::milli>(Clock::now() - tHand0).count();
            return failReload("HOT_RELOAD_REJECTED",
                              "ae_game_v3_on_hot_reload rejected rc=" + std::to_string(hrc));
        }
        candidate->initialized = true;

        std::vector<uint8_t> postSnap;
        try {
            captureSaveBytesForPlugin(newApi, stateBytes_, candidate->data, postSnap);
        } catch (const std::exception& e) {
            res.state_handoff_ms = std::chrono::duration<double, std::milli>(Clock::now() - tHand0).count();
            return failReload("SAVE_FAILED",
                              std::string("Hot-reload post-hook save_state failed: ") + e.what());
        }
        const uint64_t nextHash = computeCanonicalStateHash(newApi, candidate->data, postSnap, 0ULL);

        // Atomic commit: old slots retain their immutable oldPlugin until the last snapshot reader releases them.
        std::shared_ptr<PluginV3> oldPlugin = plugin_;
        plugin_        = std::move(nextPlugin);
        baseSlot_      = candidate;
        prevSlot_      = candidate;
        prevIsRebased_ = true;
        liveSlot_.reset();
        slotPool_.clear();
        slotPool_.push_back(candidate);
        committedSummary_ = makeRestoredSummary(
            committedTicks_,
            committedSummary_.elapsed_ms,
            nextHash,
            configHash_,
            dataPackHash_,
            newApi->state_schema_version,
            committedSummary_.speed_num,
            committedSummary_.speed_den);
        committedSummary_.exec_state = prevExecState;
        openSummary_  = committedSummary_;
        commitWallNs_ = nowNs();
        if (!snapshotConsumerActive_.load(std::memory_order_acquire)) {
            std::lock_guard<std::mutex> sg(snapshotMu_);
            publishedSnapshot_.reset();
        }
        publishCommittedSnapshot();
        res.ok                  = true;
        res.zero_copy_handoff   = false;
        res.schema_migrated     = false;
        res.config_preserved    = true;
        res.data_pack_preserved = true;
    } else {
        std::vector<uint8_t> oldSnap;
        try {
            captureSaveBytes(baseSlot_->data, oldSnap);
        } catch (const std::exception& e) {
            res.state_handoff_ms = std::chrono::duration<double, std::milli>(Clock::now() - tHand0).count();
            return failReload("SAVE_FAILED", std::string("Hot-reload save_state failed: ") + e.what());
        }
        const size_t newBytes = newApi->state_bytes;
        const size_t newAlign = std::max<size_t>(64u, newApi->state_align);
        auto shadow = std::make_shared<StateSlot>(nextPlugin, newBytes, newAlign);
        if (!shadow || !shadow->data) {
            res.state_handoff_ms = std::chrono::duration<double, std::milli>(Clock::now() - tHand0).count();
            return failReload("OUT_OF_MEMORY", "Hot-reload shadow allocation failed");
        }
        const int crc = newApi->create_v3(
            seed_,
            configBytes_.empty() ? nullptr : configBytes_.data(),
            static_cast<uint32_t>(configBytes_.size()),
            dataPackBytes_.empty() ? nullptr : dataPackBytes_.data(),
            static_cast<uint32_t>(dataPackBytes_.size()),
            shadow->data);
        if (crc != AE_V3_OK) {
            res.state_handoff_ms = std::chrono::duration<double, std::milli>(Clock::now() - tHand0).count();
            return failReload("RULES_FAILED", "Hot-reload create_v3 failed rc=" + std::to_string(crc));
        }
        shadow->initialized = true;
        const int lrc = loadOrMigrateIntoInitializedSlot(
            newApi, shadow->data, res.old_schema_version,
            oldSnap.data(), static_cast<uint32_t>(oldSnap.size()));
        if (lrc != AE_V3_OK) {
            res.state_handoff_ms = std::chrono::duration<double, std::milli>(Clock::now() - tHand0).count();
            return failReload("MIGRATION_FAILED", "Hot-reload load_or_migrate failed rc=" + std::to_string(lrc));
        }
        // Recompute canonical state hash from the shadow state before committing atomically.
        std::vector<uint8_t> migratedSnap;
        try {
            captureSaveBytesForPlugin(newApi, newBytes, shadow->data, migratedSnap);
        } catch (const std::exception& e) {
            res.state_handoff_ms = std::chrono::duration<double, std::milli>(Clock::now() - tHand0).count();
            return failReload("SAVE_FAILED",
                              std::string("Hot-reload post-migration save_state failed: ") + e.what());
        }
        const bool schemaMigrated = (newApi->state_schema_version != res.old_schema_version);
        const uint64_t nextHash = computeCanonicalStateHash(newApi, shadow->data, migratedSnap, 0ULL);

        // Atomic commit: keep oldPlugin alive until every retired slot invokes oldPlugin->api()->destroy().
        std::shared_ptr<PluginV3> oldPlugin = plugin_;
        plugin_        = std::move(nextPlugin);
        stateBytes_    = newBytes;
        stateAlign_    = newAlign;
        slotPool_.clear();
        slotPool_.push_back(shadow);
        baseSlot_      = shadow;
        prevSlot_      = shadow;
        prevIsRebased_ = true;
        liveSlot_.reset();
        committedSummary_ = makeRestoredSummary(
            committedTicks_,
            committedSummary_.elapsed_ms,
            nextHash,
            configHash_,
            dataPackHash_,
            newApi->state_schema_version,
            committedSummary_.speed_num,
            committedSummary_.speed_den);
        committedSummary_.exec_state = prevExecState;
        openSummary_  = committedSummary_;
        commitWallNs_ = nowNs();
        if (!snapshotConsumerActive_.load(std::memory_order_acquire)) {
            std::lock_guard<std::mutex> sg(snapshotMu_);
            publishedSnapshot_.reset();
        }
        publishCommittedSnapshot();
        res.ok                  = true;
        res.zero_copy_handoff   = false;
        res.schema_migrated     = schemaMigrated;
        res.config_preserved    = true;
        res.data_pack_preserved = true;
    }
    res.state_handoff_ms = std::chrono::duration<double, std::milli>(Clock::now() - tHand0).count();
    res.total_ms         = std::chrono::duration<double, std::milli>(Clock::now() - t0).count();
    return res;
}

void StepperV3::publishCommittedSnapshot() {
    const uint64_t nextGen = snapshotGeneration_.load(std::memory_order_relaxed) + 1u;
    if (!snapshotConsumerActive_.load(std::memory_order_acquire)) {
        snapshotGeneration_.store(nextGen, std::memory_order_release);
        return;
    }
    auto snap = std::make_shared<CommittedFrameSnapshotV3>();
    auto prev = prevSlot_ ? prevSlot_ : baseSlot_;
    snap->prev_owner      = prev;
    snap->curr_owner      = baseSlot_;
    snap->plugin          = plugin_;
    snap->prev_state      = prev->data;
    snap->curr_state      = baseSlot_->data;
    snap->state_bytes          = stateBytes_;
    snap->committed_tick       = committedTicks_;
    snap->elapsed_ms           = committedSummary_.elapsed_ms;
    snap->state_hash_64        = committedSummary_.state_hash_64;
    snap->seed                 = seed_;
    snap->config_xxh3_64       = configHash_;
    snap->data_pack_xxh3_64    = dataPackHash_;
    snap->exec_state           = committedSummary_.exec_state;
    snap->pending_paused_count = pausedQueue_.size() + openDrainedPaused_.size();
    snap->commit_wall_ns       = commitWallNs_;
    snap->tick_period_ns  = plugin_ ? plugin_->tickNs() : 0;
    snap->prev_is_rebased = prevIsRebased_ || (prev.get() == baseSlot_.get());
    snap->speed_num       = committedSummary_.speed_num;
    snap->speed_den       = committedSummary_.speed_den ? committedSummary_.speed_den : 1u;
    snap->generation      = nextGen;
    {
        std::lock_guard<std::mutex> g(snapshotMu_);
        publishedSnapshot_ = std::move(snap);
        snapshotGeneration_.store(nextGen, std::memory_order_release);
    }
}

uint64_t StepperV3::committedSnapshotGeneration() const noexcept {
    return snapshotGeneration_.load(std::memory_order_acquire);
}

std::shared_ptr<const CommittedFrameSnapshotV3> StepperV3::acquireCommittedSnapshot() const noexcept {
    if (statePoisoned_.load(std::memory_order_acquire)) {
        return nullptr;
    }
    {
        std::lock_guard<std::mutex> g(snapshotMu_);
        if (publishedSnapshot_) {
            return publishedSnapshot_;
        }
    }
    // First-ever snapshot reader: serialize once with inPlaceMu_, publish the current committed
    // (prevSlot_, baseSlot_) pair with 0 bytes copied, and ONLY THEN set snapshotConsumerActive_ = true.
    // Publishing the flag beforehand would let the simulation thread bypass inPlaceMu_ and move-null
    // baseSlot_ concurrently while this thread is still reading baseSlot_->data!
    std::lock_guard<std::mutex> ig(inPlaceMu_);
    if (statePoisoned_.load(std::memory_order_acquire)) {
        return nullptr;
    }
    std::lock_guard<std::mutex> sg(snapshotMu_);
    if (!publishedSnapshot_ && !snapshotConsumerActive_.load(std::memory_order_relaxed) && baseSlot_) {
        auto snap = std::make_shared<CommittedFrameSnapshotV3>();
        auto prev = prevSlot_ ? prevSlot_ : baseSlot_;
        snap->prev_owner      = prev;
        snap->curr_owner      = baseSlot_;
        snap->plugin          = plugin_;
        snap->prev_state      = prev->data;
        snap->curr_state      = baseSlot_->data;
        snap->state_bytes     = stateBytes_;
        snap->committed_tick       = committedTicks_;
        snap->elapsed_ms           = committedSummary_.elapsed_ms;
        snap->state_hash_64        = committedSummary_.state_hash_64;
        snap->seed                 = seed_;
        snap->config_xxh3_64       = configHash_;
        snap->data_pack_xxh3_64    = dataPackHash_;
        snap->exec_state           = committedSummary_.exec_state;
        snap->pending_paused_count = pendingPausedAtomic_.load(std::memory_order_acquire);
        snap->commit_wall_ns       = commitWallNs_;
        snap->tick_period_ns  = plugin_ ? plugin_->tickNs() : 0;
        snap->prev_is_rebased = prevIsRebased_ || (prev.get() == baseSlot_.get());
        snap->speed_num       = committedSummary_.speed_num;
        snap->speed_den       = committedSummary_.speed_den ? committedSummary_.speed_den : 1u;
        snap->generation      = snapshotGeneration_.load(std::memory_order_acquire);
        publishedSnapshot_    = std::move(snap);
    }
    snapshotConsumerActive_.store(true, std::memory_order_release);
    return publishedSnapshot_;
}

int StepperV3::buildFrame(double alpha, const AeFrameRecorderV3* rec, void* recCtx,
                          uint64_t* outGeneration) const {
    if (!rec) return AE_V3_ERR_INVALID_ARG;
    if (statePoisoned_.load(std::memory_order_acquire)) return AE_V3_ERR_CORRUPT_STATE;
    const auto snap = acquireCommittedSnapshot();
    if (!snap || !snap->curr_state || !snap->prev_state) return AE_V3_ERR_INVALID_ARG;
    const std::shared_ptr<PluginV3>& snapPlugin = snap->plugin;
    if (!snapPlugin || !snapPlugin->api() || !snapPlugin->api()->build_frame) return AE_V3_ERR_INVALID_ARG;
    if (outGeneration) *outGeneration = snap->generation;
    return snapPlugin->api()->build_frame(snap->curr_state, snap->prev_state, alpha, rec, recCtx);
}

int StepperV3::extractEntities(AeEntityObsHeader& outHeader, std::vector<AeEntityObsRecord>& outRecords) const {
    std::memset(&outHeader, 0, sizeof(outHeader));
    if (statePoisoned_.load(std::memory_order_acquire)) {
        outRecords.clear();
        return AE_V3_ERR_CORRUPT_STATE;
    }
    if (!plugin_ || !plugin_->api()->extract_entities || !baseSlot_ || !baseSlot_->data) {
        outRecords.clear();
        return AE_V3_ERR_INVALID_ARG;
    }
    const uint32_t cap = std::max<uint32_t>(1u, plugin_->api()->max_entities);
    outRecords.resize(cap);
    const int rc = plugin_->api()->extract_entities(baseSlot_->data, &outHeader, outRecords.data(), cap);
    if (rc != AE_V3_OK) {
        outRecords.clear();
        return rc;
    }
    if (outHeader.entity_count > cap) {
        outRecords.clear();
        return AE_V3_ERR_BUFFER_TOO_SMALL;
    }
    outRecords.resize(outHeader.entity_count);
    return AE_V3_OK;
}

} // namespace ae::session
