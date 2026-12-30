#pragma once
// ae/session/session.hpp — Promoted ABI v3 Real-Time Fixed-Step Runtime, Late-Input Amend,
// 1MB mmap WAL (AET1), Atomic Save (LSS1), Host Speed (0x/1x/2x/4x), Paused Commands & 0-Bit Replay.

#include "ae/abi_v3.h"
#include "ae/core/canonical_timeline.hpp"
#include "ae/core/save_format.hpp"
#include "ae/session/input_fate.hpp"

#include <atomic>
#include <condition_variable>
#include <cstdint>
#include <functional>
#include <map>
#include <memory>
#include <mutex>
#include <stdexcept>
#include <string>
#include <string_view>
#include <thread>
#include <vector>

namespace ae::session {

// Monotonic steady clock in nanoseconds (shared with ae::platform and ae::audio).
int64_t nowNs() noexcept;

// Reserved host-control event encoding inside standard .aei3 tapes (ABI v3 header untouched).
inline constexpr uint32_t kSourceHostControl = ae::core::kTapeSourceHostControl;
inline constexpr uint32_t kHostActionSpeed   = ae::core::kTapeHostActionSpeed;
inline constexpr uint32_t kFlagWhilePaused   = ae::core::kTapeFlagWhilePaused;

class SessionError : public std::runtime_error {
public:
    std::string code;
    std::string file;
    int         line = 0;

    SessionError(std::string c, std::string msg, std::string f = {}, int l = 0)
        : std::runtime_error(c + ": " + msg), code(std::move(c)), file(std::move(f)), line(l) {}
};

// =============================================================================
// 1. Loaded ABI v3 Plugin (dlopen or in-process table)
// =============================================================================
// Optional plugin symbol invoked after zero-copy same-schema hot-reload:
//   extern "C" int ae_game_v3_on_hot_reload(void* state, const uint8_t* cfg, uint32_t cfg_len,
//                                           const uint8_t* dp, uint32_t dp_len);
using AeGameV3OnHotReloadFn = int (*)(void* state,
                                      const uint8_t* config_bytes, uint32_t config_len,
                                      const uint8_t* data_pack_bytes, uint32_t data_pack_len);

struct HotReloadResultV3 {
    bool        ok                   = false;
    bool        zero_copy_handoff    = false;
    bool        schema_migrated      = false;
    bool        config_preserved     = false;
    bool        data_pack_preserved  = false;
    uint32_t    old_schema_version   = 0u;
    uint32_t    new_schema_version   = 0u;
    double      load_verify_ms       = 0.0;
    double      state_handoff_ms     = 0.0;
    double      total_ms             = 0.0;
    std::string staged_path;
    std::string error_code;
    std::string error_message;
};

class PluginV3 {
public:
    static std::shared_ptr<PluginV3> load(const std::string& libraryPath);
    static std::shared_ptr<PluginV3> loadVersioned(const std::string& libraryPath,
                                                   const std::string& avoidStagedPath = "");
    static std::shared_ptr<PluginV3> use(const AeGameV3* table, const std::string& label = "<in-process>");
    ~PluginV3();

    PluginV3(const PluginV3&) = delete;
    PluginV3& operator=(const PluginV3&) = delete;

    const AeGameV3*       api() const noexcept { return api_; }
    const AeGameSpecV3&   spec() const noexcept { return spec_; }
    AeGameV3OnHotReloadFn onHotReloadFn() const noexcept { return onHotReloadFn_; }
    const std::string&    stagedPath() const noexcept { return stagedPath_; }
    void*                 lookupSymbol(const char* name) const noexcept;
    uint32_t              tickHz() const noexcept;
    int64_t               tickNs() const noexcept;
    double                tickMs() const noexcept;
    uint32_t              sampleHz() const noexcept;
    uint64_t              samplesPerTick() const noexcept;
    std::string           gameId() const { return std::string(spec_.game_id); }
    std::string           version() const { return std::string(spec_.version); }
    std::string           identity() const { return gameId() + " " + version(); }

private:
    PluginV3() = default;
    void*                       dlHandle_ = nullptr;
    const AeGameV3*             api_ = nullptr;
    AeGameV3OnHotReloadFn       onHotReloadFn_ = nullptr;
    AeGameSpecV3                spec_{};
    ae::core::RationalClockInfo clockInfo_{};
    std::string                 label_;
    std::string                 stagedPath_;
    bool                        ownsStagedFile_ = false;
};

// =============================================================================
// 2. Atomic Checksummed Save ("LSS2" canonical + "LSS1" backward-compat read)
// =============================================================================
enum class SaveLoadErrorCode : uint8_t {
    Ok                       = 0,
    FileNotFound             = 1,
    ReadFailed               = 2,
    InvalidMagic             = 3,
    Truncated                = 4,
    UnsupportedFormatVersion = 5,
    ChecksumMismatch         = 6,
    CorruptLayout            = 7,
    GameIdMismatch           = 8,
    ConfigHashMismatch       = 9,
    DataPackHashMismatch     = 10,
    UnsupportedSchemaVersion = 11,
    MigrationUnavailable     = 12,
    PluginRejected           = 13,
    HostCheckpointRequired   = 14,
};

const char* saveLoadErrorCodeName(SaveLoadErrorCode c) noexcept;

struct SaveLoadOptions {
    bool strictConfigAndDataPackHash = true;
};

struct SaveLoadResult {
    bool                         ok                  = false;
    bool                         migrated            = false;
    SaveLoadErrorCode            error_code          = SaveLoadErrorCode::Ok;
    int                          plugin_rc           = AE_V3_OK;
    uint32_t                     from_schema_version = 0;
    uint32_t                     to_schema_version   = 0;
    ae::core::SaveContainerFormat container_format   = ae::core::SaveContainerFormat::Unknown;
    std::string                  message;
    std::vector<uint8_t>         upgraded_payload;
};

struct SaveV3 {
    ae::core::SaveContainerFormat container_format  = ae::core::SaveContainerFormat::Lss2;
    std::string                   game_identity; // "<game_id> <version>"
    uint32_t                      schema_version    = 0;
    uint64_t                      game_id_hash      = 0;
    uint64_t                      seed              = 0;
    uint64_t                      config_xxh3_64    = 0;
    uint64_t                      data_pack_xxh3_64 = 0;
    uint64_t                      tick              = 0;
    int32_t                       elapsed_ms        = 0;
    uint64_t                      state_hash_64     = 0;
    uint64_t                      payload_xxh3_64              = 0;
    uint64_t                      host_checkpoint_binding_hash = 0;
    uint32_t                      exec_state                   = AE_EXEC_RUNNING;
    std::vector<uint8_t>          payload;

    std::vector<uint8_t> encode() const;     // Canonical "LSS2"
    std::vector<uint8_t> encodeLss1() const; // Legacy "LSS1" (backward-compat testing)
    static SaveV3        parse(const uint8_t* data, size_t len, const std::string& file);
    static SaveV3        read(const std::string& file);
    void                 write(const std::string& file) const; // Atomic unique-sibling temp -> rename
};

struct PendingPausedCommandV3 {
    AeInputEventV3       event{};
    std::vector<uint8_t> payload;
};

// Companion host-state checkpoint combining a canonical LSS2 SaveV3 with any unconsumed
// paused commands queued outside plugin state bytes. Always persists both the LSS2 file and
// its digest-bound `.hostcp` companion serialized under a per-path lock (companion written
// before LSS2, with the 64-bit companion digest bound into LSS2) so empty queues round-trip
// cleanly and missing, truncated, stale, or mismatched companions fail closed.
struct HostCheckpointV3 {
    SaveV3                              save;
    std::vector<PendingPausedCommandV3> pending_paused;
    uint32_t                            exec_state = AE_EXEC_RUNNING;

    std::vector<uint8_t>                       encodePendingQueue() const;
    static std::vector<PendingPausedCommandV3> parsePendingQueue(const uint8_t* data, size_t len,
                                                                 uint64_t expectedTick,
                                                                 uint64_t expectedStateHash,
                                                                 const std::string& label = "<memory>",
                                                                 uint32_t* outExecState = nullptr);
    static std::string                         defaultCompanionPath(const std::string& lss2Path);
    void                                       write(const std::string& lss2Path,
                                                     const std::string& companionPath = {}) const;
    static HostCheckpointV3                    read(const std::string& lss2Path,
                                                    const std::string& companionPath = {});
};

// =============================================================================
// 3. 1MB mmap Write-Ahead Log ("AET1") — Promoted from engine/session/tail.cpp
// =============================================================================
class Tail {
public:
    explicit Tail(const std::string& path);
    ~Tail();

    Tail(const Tail&) = delete;
    Tail& operator=(const Tail&) = delete;

    struct Head {
        int32_t               magic;
        int32_t               reserved;
        std::atomic<uint64_t> base;
        std::atomic<uint64_t> len;
    };
    static constexpr size_t kSize = 1u << 20; // 1 MiB
    static constexpr size_t kRoom = kSize - sizeof(Head);

    void     reset(uint64_t base);
    [[nodiscard]] bool tryAdd(std::string_view text) noexcept;
    void     add(std::string_view text);
    uint64_t left() const noexcept { return kRoom - head_->len.load(std::memory_order_acquire); }

    // Reads record.jsonl and stitches any un-flushed tail.log WAL suffix after a crash.
    static std::string whole(const std::string& recordJsonlPath);

private:
    std::string path_;
    Head*       head_ = nullptr;
};

// Fixed-capacity circular ring buffer with O(1) steady-state heap footprint & cumulative counters.
template <typename T>
class BoundedRingBuffer {
public:
    explicit BoundedRingBuffer(size_t capacity = 0u) { reset(capacity); }

    void reset(size_t capacity) {
        buf_.clear();
        buf_.shrink_to_fit();
        cap_          = capacity;
        writePos_     = 0u;
        count_        = 0u;
        totalCount_   = 0u;
        evictedCount_ = 0u;
        if (cap_ > 0u) {
            buf_.resize(cap_);
        }
    }

    void push(const T& v) {
        ++totalCount_;
        if (cap_ == 0u) {
            ++evictedCount_;
            return;
        }
        buf_[writePos_] = v;
        writePos_       = (writePos_ + 1u) % cap_;
        if (count_ < cap_) {
            ++count_;
        } else {
            ++evictedCount_;
        }
    }

    void push(T&& v) {
        ++totalCount_;
        if (cap_ == 0u) {
            ++evictedCount_;
            return;
        }
        buf_[writePos_] = std::move(v);
        writePos_       = (writePos_ + 1u) % cap_;
        if (count_ < cap_) {
            ++count_;
        } else {
            ++evictedCount_;
        }
    }

    std::vector<T> snapshot() const {
        std::vector<T> out;
        out.reserve(count_);
        if (count_ == 0u || cap_ == 0u) return out;
        const size_t start = (count_ < cap_) ? 0u : writePos_;
        for (size_t i = 0u; i < count_; ++i) {
            out.push_back(buf_[(start + i) % cap_]);
        }
        return out;
    }

    size_t   size() const noexcept { return count_; }
    size_t   capacity() const noexcept { return cap_; }
    uint64_t totalCount() const noexcept { return totalCount_; }
    uint64_t evictedCount() const noexcept { return evictedCount_; }
    size_t   allocatedBytes() const noexcept { return buf_.capacity() * sizeof(T); }

private:
    std::vector<T> buf_;
    size_t         cap_          = 0u;
    size_t         writePos_     = 0u;
    size_t         count_        = 0u;
    uint64_t       totalCount_   = 0u;
    uint64_t       evictedCount_ = 0u;
};

// =============================================================================
// 4. Native .aei3 Binary Input Tape (100% binary compatible with AeInputTapeHeaderV3)
// =============================================================================
struct TapeV3 {
    AeInputTapeHeaderV3         header{};
    std::vector<AeInputEventV3> events;
    std::vector<uint8_t>        payload_bytes;

    void          write(const std::string& path) const;
    static TapeV3 parse(const uint8_t* data, size_t len, const std::string& label = "<memory>");
    static TapeV3 read(const std::string& path);
};

// O(1)-RAM streaming .aei3 tape writer (fixed 64 KiB event + 64 KiB payload write buffers).
class StreamingTapeWriterV3 {
public:
    static constexpr size_t kChunkBufferBytes = 64u * 1024u;

    explicit StreamingTapeWriterV3(const std::string& stagingPrefixPath);
    ~StreamingTapeWriterV3();

    StreamingTapeWriterV3(const StreamingTapeWriterV3&) = delete;
    StreamingTapeWriterV3& operator=(const StreamingTapeWriterV3&) = delete;

    void appendEvent(const AeInputEventV3& ev, const uint8_t* payload, uint32_t payloadLen);
    void flush();
    void writeTo(const AeInputTapeHeaderV3& headerTemplate, const std::string& outPath);
    void writeTailTo(const AeInputTapeHeaderV3& headerTemplate, uint64_t baseTick, const std::string& outPath);

    uint64_t eventCount() const noexcept { return eventCount_; }
    uint64_t payloadBytes() const noexcept { return payloadBytes_; }
    size_t   bufferAllocatedBytes() const noexcept;

private:
    void flushEvents();
    void flushPayloads();
    void cleanupTempFiles() noexcept;

    std::string          evTmpPath_;
    std::string          plTmpPath_;
    FILE*                evFile_ = nullptr;
    FILE*                plFile_ = nullptr;
    std::vector<uint8_t> evBuf_;
    std::vector<uint8_t> plBuf_;
    uint64_t             eventCount_   = 0u;
    uint64_t             payloadBytes_ = 0u;
};

// =============================================================================
// 5. Fixed-Step ABI v3 Stepper (begin / amend / commit + paused commands)
// =============================================================================
struct CommittedStepV3 {
    uint64_t                       tick = 0;
    int32_t                        revision = 0; // >0 means late input triggered amend()
    AeStepSummaryV3                summary{};
    AeHostSpeedV3                  speed{};
    std::vector<AeInputEventV3>    events;
    std::vector<AeInputEventV3>    executedEvents; // Exact batch passed to step_v3 (rebased ticks + drained paused)
    std::vector<uint8_t>           payload;
    std::vector<AeCommandResultV3> commandResults;
    std::vector<AeAudioEventV3>    audioEvents;
    std::vector<float>             audioPcm; // 48kHz stereo f32 reference PCM for this tick
};

struct CommittedFrameSnapshotV3 {
    uint64_t                    generation           = 0;
    uint64_t                    committed_tick       = 0;
    int32_t                     elapsed_ms           = 0;
    uint64_t                    state_hash_64        = 0;
    uint64_t                    seed                 = 0;
    uint64_t                    config_xxh3_64       = 0;
    uint64_t                    data_pack_xxh3_64    = 0;
    uint32_t                    exec_state           = AE_EXEC_RUNNING;
    size_t                      pending_paused_count = 0;
    int64_t                     commit_wall_ns  = 0;    // Monotonic steady_clock commit timestamp (presentation only)
    int64_t                     tick_period_ns  = 0;    // Base simulation tick period in nanoseconds
    bool                        prev_is_rebased = true; // True when prev_state == curr_state (init, restore, hotReload, or headless in-place)
    uint32_t                    speed_num       = 1u;
    uint32_t                    speed_den       = 1u;
    void*                       prev_state      = nullptr; // Immutable read-only state at tick k-1 (or k when prev_is_rebased)
    void*                       curr_state      = nullptr; // Immutable read-only state at tick k
    size_t                      state_bytes     = 0;
    std::shared_ptr<const void> prev_owner;                // Zero-copy StateSlot lifetime anchor
    std::shared_ptr<const void> curr_owner;                // Zero-copy StateSlot lifetime anchor
    std::shared_ptr<PluginV3>   plugin;                    // Immutable plugin owning prev_state/curr_state

    CommittedFrameSnapshotV3() = default;
    ~CommittedFrameSnapshotV3() {
        if (!prev_owner) ae_v2_free_state(prev_state);
        if (!curr_owner) ae_v2_free_state(curr_state);
    }
    CommittedFrameSnapshotV3(const CommittedFrameSnapshotV3&) = delete;
    CommittedFrameSnapshotV3& operator=(const CommittedFrameSnapshotV3&) = delete;
};

class StepperV3 {
public:
    StepperV3(std::shared_ptr<PluginV3> plugin,
              uint64_t seed,
              std::vector<uint8_t> configBytes = {},
              std::vector<uint8_t> dataPackBytes = {},
              const SaveV3* resumeSave = nullptr);
    ~StepperV3();

    StepperV3(const StepperV3&) = delete;
    StepperV3& operator=(const StepperV3&) = delete;

    // Submit a command while host is at 0x (PAUSED).
    // Uses plugin->apply_paused_command if provided, else queues deterministically to resume tick.
    bool applyPausedCommand(const AeInputEventV3& ev,
                            const uint8_t* payload,
                            uint32_t payloadLen,
                            AeCommandResultV3& outResult);

    // Fixed-step open/amend/commit cycle.
    const AeStepSummaryV3& begin(const std::vector<AeInputEventV3>& events,
                                 const std::vector<uint8_t>& payload,
                                 const AeHostSpeedV3& hostSpeed);

    const AeStepSummaryV3& amend(const std::vector<AeInputEventV3>& moreEvents,
                                 const std::vector<uint8_t>& morePayload,
                                 const AeHostSpeedV3& hostSpeed);

    CommittedStepV3 commit();
    void            commitInto(CommittedStepV3& out);

    // Zero-copy single-step commit path (when late-input amend is not used, e.g. headless stepping).
    // Executes in-place (0 bytes state memcpy) when no snapshot reader is active, and automatically
    // switches to zero-copy ref-counted slot rotation if buildFrame()/acquireCommittedSnapshot() is called.
    CommittedStepV3 stepCommitted(const std::vector<AeInputEventV3>& events,
                                  const std::vector<uint8_t>& payload,
                                  const AeHostSpeedV3& hostSpeed);
    void            stepCommittedInto(const std::vector<AeInputEventV3>& events,
                                      const std::vector<uint8_t>& payload,
                                      const AeHostSpeedV3& hostSpeed,
                                      CommittedStepV3& out);

    SaveV3           save() const;
    SaveV3           saveFromSnapshot() const;
    HostCheckpointV3 saveHostCheckpoint() const;

    // Atomically parse, validate, migrate (if schema_version < current), and load a save into live state.
    // On ANY failure, live state (baseState_, prevState_, liveState_, summaries, tick) is untouched (0 bytes modified).
    // On success, clears any prior in-place step poison state.
    SaveLoadResult loadSaveAtomic(const uint8_t* rawBytes,
                                  size_t rawLen,
                                  const std::string& label = "<memory>",
                                  const SaveLoadOptions& opts = {});
    SaveLoadResult loadSaveFileAtomic(const std::string& filePath,
                                      const SaveLoadOptions& opts = {});
    SaveLoadResult loadHostCheckpointAtomic(const HostCheckpointV3& checkpoint,
                                            const SaveLoadOptions& opts = {});

    bool                                isStatePoisoned() const noexcept { return statePoisoned_.load(std::memory_order_acquire); }
    std::string                         statePoisonReason() const;
    std::vector<PendingPausedCommandV3> pendingPausedCommands() const;
    void                                clearPendingPaused() noexcept;

    // Host-owned plugin hot-swap (preserves immutable configBytes_/dataPackBytes_ and seed_).
    // Loads via content-addressed `fork_<sha12>.so` staging.
    // Same-schema plugins exporting `ae_game_v3_on_hot_reload` use copy-on-write staging into a
    // candidate slot (`zero_copy_handoff = false`) so held snapshots remain immutable and rejected
    // hooks roll back with 0-byte mutation; plugins without `on_hot_reload` or with a schema upgrade
    // run atomic `save_state` -> `create_v3` -> `load_state`/`migrate` handoff (`zero_copy_handoff = false`).
    HotReloadResultV3 hotReload(const std::string& newLibraryPath);

    const std::vector<uint8_t>& configBytes() const noexcept { return configBytes_; }
    const std::vector<uint8_t>& dataPackBytes() const noexcept { return dataPackBytes_; }

    int buildFrame(double alpha, const AeFrameRecorderV3* rec, void* recCtx,
                   uint64_t* outGeneration = nullptr) const;
    uint64_t committedSnapshotGeneration() const noexcept;
    std::shared_ptr<const CommittedFrameSnapshotV3> acquireCommittedSnapshot() const noexcept;
    int extractEntities(AeEntityObsHeader& outHeader, std::vector<AeEntityObsRecord>& outRecords) const;

    const AeStepSummaryV3& lastCommitted() const noexcept { return committedSummary_; }
    const AeStepSummaryV3& currentOpen() const noexcept { return openSummary_; }
    bool                   isOpen() const noexcept { return isOpen_; }
    int32_t                openRevision() const noexcept { return openRevision_; }
    uint64_t               amendedFrames() const noexcept { return amendedFrames_; }
    uint64_t               configHash() const noexcept { return configHash_; }
    uint64_t               dataPackHash() const noexcept { return dataPackHash_; }
    uint64_t               seed() const noexcept { return seed_; }
    const PluginV3&        plugin() const noexcept { return *plugin_; }
    const void*            baseState() const noexcept;
    const void*            liveState() const noexcept;
    const void*            prevState() const noexcept;
    size_t                 stateBytes() const noexcept { return stateBytes_; }
    size_t                 allocated_state_bytes() const noexcept;
    size_t                 allocated_bytes() const noexcept;
    uint64_t               stateCopyCount() const noexcept { return stateCopyCount_; }
    uint64_t               stateCopyBytesTotal() const noexcept { return stateCopyBytesTotal_; }
    size_t                 pendingPausedCount() const noexcept { return pendingPausedAtomic_.load(std::memory_order_acquire); }
    size_t                 pendingInputCount() const noexcept { return pendingPausedAtomic_.load(std::memory_order_acquire); }
    void                   adoptPendingPausedFrom(const StepperV3& src);

private:
    struct StateSlot;
    struct QueuedPaused {
        AeInputEventV3       ev{};
        std::vector<uint8_t> payload;
    };

    std::shared_ptr<StateSlot> acquireWritableSlot();
    void buildStepBatch(const std::vector<QueuedPaused>& drainedPaused,
                        const std::vector<AeInputEventV3>& events,
                        const std::vector<uint8_t>& payload,
                        std::vector<AeInputEventV3>& outBatch,
                        std::vector<uint8_t>& outBatchPayload) const;
    void prepareStepBatch(const std::vector<QueuedPaused>& drainedPaused,
                          const std::vector<AeInputEventV3>& events,
                          const std::vector<uint8_t>& payload);
    void fillCommittedOutputs(const void* committedStatePtr,
                              const std::vector<AeInputEventV3>& events,
                              const std::vector<uint8_t>& payload,
                              const AeHostSpeedV3& hostSpeed,
                              const AeStepSummaryV3& summary,
                              int32_t revision,
                              CommittedStepV3& out) const;
    void runStepIntoLive(const std::vector<QueuedPaused>& drainedPaused,
                         const std::vector<AeInputEventV3>& events,
                         const std::vector<uint8_t>& payload,
                         const AeHostSpeedV3& hostSpeed);
    void   captureSaveBytes(const void* statePtr, std::vector<uint8_t>& outBytes) const;
    SaveV3 captureSaveUnchecked() const;
    void   ensureNotPoisoned(const char* op) const;
    void   ensureNotFinished(const char* op) const;
    void   publishCommittedSnapshot();
    SaveLoadResult loadSaveAtomicImpl(const uint8_t* rawBytes,
                                      size_t rawLen,
                                      const std::string& label,
                                      const SaveLoadOptions& opts,
                                      const std::vector<PendingPausedCommandV3>* pendingPaused,
                                      bool hasExplicitExecState,
                                      uint32_t explicitExecState);

    std::shared_ptr<PluginV3>      plugin_;
    uint64_t                       seed_ = 0;
    std::vector<uint8_t>           configBytes_;
    std::vector<uint8_t>           dataPackBytes_;
    uint64_t                       configHash_ = 0;
    uint64_t                       dataPackHash_ = 0;

    std::shared_ptr<StateSlot>              baseSlot_; // Committed state at tick k
    std::shared_ptr<StateSlot>              prevSlot_; // Committed state at tick k-1 (for build_frame alpha)
    std::shared_ptr<StateSlot>              liveSlot_; // Open candidate state at tick k+1
    std::vector<std::shared_ptr<StateSlot>> slotPool_;
    size_t                                  stateBytes_ = 0;
    size_t                                  stateAlign_ = 64u;
    uint64_t                                stateCopyCount_ = 0;
    uint64_t                                stateCopyBytesTotal_ = 0;

    static constexpr size_t                                 kMaxStateSlotPool = 6u;
    mutable std::mutex                                      inPlaceMu_;
    mutable std::atomic<bool>                               snapshotConsumerActive_{false};
    mutable std::mutex                                      snapshotMu_;
    mutable std::shared_ptr<const CommittedFrameSnapshotV3> publishedSnapshot_;
    std::atomic<uint64_t>                                   snapshotGeneration_{0};
    std::atomic<bool>                                       statePoisoned_{false};
    std::atomic<size_t>                                     pendingPausedAtomic_{0u};
    std::string                                             poisonReason_;
    int64_t                                                 commitWallNs_  = 0;
    bool                                                    prevIsRebased_ = true;

    AeStepSummaryV3                committedSummary_{};
    AeStepSummaryV3                openSummary_{};
    AeHostSpeedV3                  openSpeed_{};
    bool                           isOpen_ = false;
    int32_t                        openRevision_ = 0;
    uint64_t                       amendedFrames_ = 0;
    uint64_t                       committedTicks_ = 0;

    std::vector<AeInputEventV3>    openEvents_;
    std::vector<uint8_t>           openPayload_;
    std::vector<AeCommandResultV3> openCmdResults_;
    std::vector<QueuedPaused>      pausedQueue_;
    std::vector<QueuedPaused>      openDrainedPaused_; // Preserved across amend() within same tick
    std::vector<AeInputEventV3>    stepBatch_;
    std::vector<uint8_t>           stepBatchPayload_;
};

// =============================================================================
// 6. Crash-Safe Background WAL Recorder (record.jsonl + tail.log + start/last.ses)
// =============================================================================
class RecorderV3 {
public:
    RecorderV3(const std::string& dir,
               const char* kind,
               const PluginV3& plugin,
               const SaveV3& startSave,
               uint64_t initialHash);
    ~RecorderV3();

    RecorderV3(const RecorderV3&) = delete;
    RecorderV3& operator=(const RecorderV3&) = delete;

    void recordSpeedChange(uint64_t tick, uint32_t speedNum, uint32_t speedDen);
    void recordPausedCommand(uint64_t tick, const AeInputEventV3& ev,
                             const uint8_t* payload, uint32_t payloadLen,
                             const AeCommandResultV3& res);
    void recordInputs(uint64_t tick, const std::vector<AeInputEventV3>& events,
                      const std::vector<uint8_t>& payload, bool late);
    void recordStep(const CommittedStepV3& step);
    void keepSave(const SaveV3& save);
    std::string end(const std::string& phase, const std::string& failureMsg = {});

    // Test hook: stops I/O thread without flushing pending queue or deleting tail.log (simulates abrupt crash).
    void abortForCrashTest();

private:
    void note(std::string line);
    void loop();

    std::string                 dir_;
    FILE*                       recordFile_ = nullptr;
    std::unique_ptr<Tail>       tail_;
    uint64_t                    noted_ = 0;
    uint64_t                    flushed_ = 0;
    std::unique_ptr<SaveV3>     latestSave_;
    std::mutex                  m_;
    std::condition_variable     cv_;
    std::vector<std::string>    queue_;
    bool                        done_ = false;
    bool                        aborted_ = false;
    std::string                 broken_;
    std::thread                 th_;
};

// =============================================================================
// 7. Real-Time Fixed-Step SessionV3 (wall-clock + 0x/1x/2x/4x + lateMs amend)
// =============================================================================
enum class Phase : uint8_t {
    Ready = 0,
    Running,
    Paused,
    Ended,
    Stopped,
    Failed
};
const char* phaseName(Phase p) noexcept;

struct SessionRequestV3 {
    std::shared_ptr<PluginV3> plugin;
    uint64_t                  seed = 20261227ULL;
    std::vector<uint8_t>      configBytes;
    std::vector<uint8_t>      dataPackBytes;
    const SaveV3*             resumeSave = nullptr;
    std::string               recordDir;     // Optional WAL/record folder
    int                       lateMs = -1;   // <0 defaults to half tick (~8ms @ 60Hz)
    uint64_t                  maxSteps = 0;  // 0 = unlimited until stop()/ended
    uint32_t                  keepSteps = 300;
    AeHostSpeedV3             initialSpeed = ae_host_speed_v3_make(1u, 1u);
    bool                      paced = true;  // false = accelerated headless stepping without wall-clock sleep
    std::string               tapeStreamPath; // Optional: stream tape events/payload to disk in O(1) RAM
    bool                      retainTapeInMemory = true;
    uint32_t                  maxInMemoryTapeEvents = 4096u;
    uint32_t                  maxInMemoryTapePayloadBytes = 262144u; // 256 KiB cap when not streaming to disk
    uint32_t                  statsRingCapacity = 4096u;
    uint32_t                  cmdResultsRingCapacity = 4096u;
};

struct SessionStatsV3 {
    std::vector<float> stepMs;  // Most recent <= statsRingCapacity samples (chronological)
    std::vector<float> amendMs; // Most recent <= statsRingCapacity samples (chronological)
    std::vector<float> lateMs;  // Most recent <= statsRingCapacity samples (chronological)
    uint64_t           slips = 0;
    uint64_t           amendedFrames = 0;
    uint64_t           ticksCommitted = 0;
    uint64_t           pausedCommands = 0;
    uint64_t           totalStepSamples = 0;
    uint64_t           totalAmendSamples = 0;
    uint64_t           totalLateSamples = 0;
    uint64_t           totalCommandResults = 0;
    uint64_t           totalTapeEvents = 0;
    uint64_t           droppedInMemoryTapeEvents = 0;
};

struct SessionMemoryUsageV3 {
    size_t keptRingBytes       = 0;
    size_t statsRingBytes      = 0;
    size_t cmdResultsRingBytes = 0;
    size_t tapeBufferBytes     = 0;
    size_t queueBytes          = 0;
    size_t totalBytes() const noexcept {
        return keptRingBytes + statsRingBytes + cmdResultsRingBytes + tapeBufferBytes + queueBytes;
    }
};

struct SessionDigestV3 {
    uint64_t    ticksCommitted = 0;
    uint64_t    amendedFrames = 0;
    uint64_t    finalStateHash = 0;
    bool        finished = false;
    std::string stateChainSha256;
    std::string commandResultsSha256;
    std::string audioEventsSha256;
    std::string referencePcmSha256;
    uint64_t    totalCommandResults = 0;
    uint64_t    acceptedCommands = 0;
    uint64_t    rejectedCommands = 0;
};

class SessionV3 {
public:
    static std::unique_ptr<SessionV3> open(SessionRequestV3 req);
    ~SessionV3();

    SessionV3(const SessionV3&) = delete;
    SessionV3& operator=(const SessionV3&) = delete;

    void start();
    void stop();
    bool wait(double ms) const;

    // Host speed control: 0/1 = PAUSED, 1/1 = 1x, 2/1 = 2x, 4/1 = 4x.
    void setSpeed(uint32_t num, uint32_t den = 1u);
    AeHostSpeedV3 currentSpeed() const;

    // Push player/device input (handled immediately if 0x PAUSED, else queued for begin/amend).
    uint64_t pushInput(AeInputEventV3 ev, std::vector<uint8_t> payload = {});
    size_t   pendingInputCount() const;

    // Opt-in Why-Ignored causal input fate tracer (0 heap allocs & 1 branch when disabled).
    void setInputFateTraceEnabled(bool enabled);
    void setInputFateRing(InputFateRing* externalRing);
    bool inputFateTraceEnabled() const;
    const InputFateRing* inputFateRing() const;
    WhyIgnoredReport queryWhyIgnored(const WhyIgnoredQuery& q) const;

    Phase                        phase() const;
    std::string                  failureReason() const;
    SessionStatsV3               stats() const;
    SessionMemoryUsageV3         memoryUsage() const;
    size_t                       allocated_bytes() const noexcept;
    SessionDigestV3              digest() const;
    std::vector<CommittedStepV3> committed(uint64_t afterTick) const;
    std::vector<AeCommandResultV3> allCommandResults() const;

    // Exports complete .aei3 tape pinning config_xxh3_64, data_pack_xxh3_64, speed changes & paused commands.
    TapeV3           buildTape() const;
    void             writeTape(const std::string& path) const;
    // Exports a relative WAL tail tape (`header._pad0 = baseTick()`) for resumed sessions while preserving
    // `writeTape()`'s full-from-0 invariant.
    TapeV3           buildWalTail() const;
    void             writeWalTail(const std::string& path) const;
    uint64_t         baseTick() const;
    uint64_t         advancedTicks() const;
    void             save(const std::string& path) const;
    HostCheckpointV3 buildHostCheckpoint() const;
    void             saveHostCheckpoint(const std::string& lss2Path, const std::string& companionPath = {}) const;
    HotReloadResultV3 hotReload(const std::string& newLibraryPath);
    int    buildFrame(double alpha, const AeFrameRecorderV3* rec, void* recCtx,
                      uint64_t* outGeneration = nullptr) const;
    uint64_t committedSnapshotGeneration() const noexcept;
    std::shared_ptr<const CommittedFrameSnapshotV3> acquireCommittedSnapshot() const noexcept;

private:
    explicit SessionV3(SessionRequestV3 req);
    struct WaitingInput {
        uint64_t             ticket = 0;
        AeInputEventV3       ev{};
        std::vector<uint8_t> payload;
        int64_t              arrivedNs = 0;
    };
    struct DigestHasher;

    void loop();
    size_t queueMemoryBytesLocked() const noexcept;
    void appendTapeEventLocked(const AeInputEventV3& ev, const uint8_t* payload, uint32_t payloadLen);
    void appendCmdResultLocked(const AeCommandResultV3& r);
    uint32_t finalizeCommittedStep();
    uint32_t commitOpenStep();
    void finish(Phase p, std::string failMsg = {});

    SessionRequestV3             req_;
    std::unique_ptr<StepperV3>   stepper_;
    std::unique_ptr<RecorderV3>  rec_;
    std::unique_ptr<DigestHasher> hasher_;
    std::thread                  th_;

    mutable std::mutex                      m_;
    mutable std::condition_variable         cv_;
    std::vector<WaitingInput>               queue_;
    std::vector<CommittedStepV3>            keptRing_;
    CommittedStepV3                         scratchCommit_; // Worker-thread-only reusable commit buffer (0 allocs/tick)
    size_t                                  keptWritePos_ = 0u;
    size_t                                  keptCount_    = 0u;
    std::unique_ptr<StreamingTapeWriterV3>  tapeStream_;
    std::vector<AeInputEventV3>             tapeEvents_;
    std::vector<uint8_t>                    tapePayload_;
    uint64_t                                totalTapeEvents_           = 0u;
    uint64_t                                droppedInMemoryTapeEvents_ = 0u;
    uint64_t                                firstDroppedTapeEventIdx_  = 0u;
    BoundedRingBuffer<AeCommandResultV3>    cmdResultsRing_;
    BoundedRingBuffer<float>                stepMsRing_;
    BoundedRingBuffer<float>                amendMsRing_;
    BoundedRingBuffer<float>                lateMsRing_;
    SaveV3                                  latestSave_;
    AeHostSpeedV3                           speed_{};
    Phase                                   phase_ = Phase::Ready;
    std::string                             failure_;
    bool                                    stopping_ = false;
    bool                                    finishedCommitted_ = false;
    bool                                    stepInProgress_ = false;
    bool                                    pauseTransitioning_ = false;
    bool                                    hotReloading_ = false;
    mutable uint32_t                        quiesceWaiters_ = 0u;
    bool                                    resumedFromSave_ = false;
    uint64_t                                initialTick_ = 0u;
    uint64_t                                nextTicket_ = 0;
    uint64_t                                slips_ = 0;
    uint64_t                                amendedFrames_ = 0;
    uint64_t                                ticksCommitted_ = 0;
    uint64_t                                pausedCommands_ = 0;
    uint64_t                                totalCmdResults_ = 0;
    uint64_t                                acceptedCmds_ = 0;
    uint64_t                                rejectedCmds_ = 0;
    std::unique_ptr<InputFateRing>          ownedInputFateRing_;
    InputFateRing*                          inputFateRing_ = nullptr;
};

// =============================================================================
// 8. Headless Deterministic Replay (<= 8 MiB Streaming + Legacy In-Memory),
//    Crash Recovery & Branch Causality Proof
// =============================================================================
inline constexpr size_t kDefaultReplayStreamWindowBytes = 8u * 1024u * 1024u; // 8 MiB hard ceiling

struct ReplayStreamOptionsV3 {
    size_t   maxWindowBytes            = kDefaultReplayStreamWindowBytes; // Strictly <= 8 MiB default
    bool     verifyTapeSha256          = true;
    bool     extractStepEvents         = true;
    bool     synthAudio                = true;
    bool     validateHeader            = true;
    bool     hasTickLimit              = false;
    uint32_t tickLimit                 = 0u;
    size_t   retainRecentSummariesCap  = 0u; // 0 = O(1) streaming without storing summary array
    size_t   retainRecentCmdResultsCap = 0u; // 0 = O(1) streaming without storing cmd result array
};

struct StreamingReplayStatsV3 {
    size_t   configuredWindowBytes    = 0u;
    size_t   peakStreamBufferBytes    = 0u;
    uint64_t chunksRead               = 0u;
    uint64_t payloadWindowMisses      = 0u;
    uint64_t eventsStreamed           = 0u;
    uint64_t payloadBytesStreamed     = 0u;
    bool     eventsAreMonotonicByTick = true;
};

struct StreamingReplayResultV3 {
    uint64_t                       ticksExecuted = 0;
    uint64_t                       finalStateHash = 0;
    bool                           paused = false;
    bool                           finished = false;
    AeStepSummaryV3                lastSummary{};
    AeHostSpeedV3                  finalSpeed{};
    std::string                    stateChainSha256;
    std::string                    commandResultsSha256;
    std::string                    audioEventsSha256;
    std::string                    referencePcmSha256;
    uint64_t                       acceptedCommands = 0;
    uint64_t                       rejectedCommands = 0;
    StreamingReplayStatsV3         streamStats{};
    std::vector<AeStepSummaryV3>   recentSummaries;
    std::vector<AeCommandResultV3> recentCommandResults;
};

using ReplayTickCallbackV3 = std::function<void(uint32_t tickIndex,
                                                const AeStepSummaryV3& summary,
                                                const std::vector<AeCommandResultV3>& stepCmdResults,
                                                const std::vector<AeAudioEventV3>& audioEvents,
                                                const std::vector<float>& audioPcm,
                                                const void* state,
                                                const void* prevState)>;

StreamingReplayResultV3 replayTapeFileStreamingV3(std::shared_ptr<PluginV3> plugin,
                                                  const std::string& tapePath,
                                                  const std::vector<uint8_t>& configBytes = {},
                                                  const std::vector<uint8_t>& dataPackBytes = {},
                                                  const ReplayStreamOptionsV3& opts = {},
                                                  const ReplayTickCallbackV3& onTick = {},
                                                  const AeFrameRecorderV3* finalFrameRec = nullptr,
                                                  void* finalFrameCtx = nullptr);

struct ReplayResultV3 {
    uint64_t                       ticksExecuted = 0;
    uint64_t                       finalStateHash = 0;
    bool                           paused = false;
    std::string                    stateChainSha256;
    std::string                    commandResultsSha256;
    std::string                    audioEventsSha256;
    std::string                    referencePcmSha256;
    std::vector<AeStepSummaryV3>   summaries;
    std::vector<AeCommandResultV3> commandResults;
    std::vector<std::vector<AeEntityObsRecord>> entitiesPerTick;
    std::vector<std::vector<std::string>>       uiTextsPerTick;
    std::vector<std::vector<AeAudioEventV3>>    audioEventsPerTick;
    std::vector<float>             pcmStereoF32; // Full 48kHz stereo f32 PCM
    uint64_t                       acceptedCommands = 0;
    uint64_t                       rejectedCommands = 0;
};

ReplayResultV3 replayTapeV3(std::shared_ptr<PluginV3> plugin,
                            const TapeV3& tape,
                            const std::vector<uint8_t>& configBytes = {},
                            const std::vector<uint8_t>& dataPackBytes = {},
                            bool captureObservables = false,
                            const AeFrameRecorderV3* finalFrameRec = nullptr,
                            void* finalFrameCtx = nullptr);

struct RecoveredV3 {
    SaveV3                      save;
    bool                        closed = false;
    bool                        cut = false;
    uint64_t                    fromTick = 0;
    uint64_t                    replayedTicks = 0;
    uint64_t                    pendingInputsCount = 0;
    std::string                         baseUsed;      // "last.ses" or "start.ses"
    std::string                         corruptReason; // Non-empty if last.ses was damaged and fell back to start.ses
    std::vector<PendingPausedCommandV3> pendingPaused;
};

RecoveredV3 recoverV3(const std::string& dir,
                      std::shared_ptr<PluginV3> plugin,
                      const std::vector<uint8_t>& configBytes = {},
                      const std::vector<uint8_t>& dataPackBytes = {});

struct BranchCausalityResult {
    bool        ok = false;
    bool        prefixBitExact = false;
    int64_t     firstStateDiffTick = -1;
    int64_t     firstEntityDiffTick = -1;
    uint32_t    firstDiffEntityId = 0;
    int64_t     firstUiTextDiffTick = -1;
    std::string uiTextA;
    std::string uiTextB;
    int64_t     firstAudioDiffSample = -1;
    int64_t     firstAudioDiffTick = -1;
    std::string reason;
};

BranchCausalityResult proveBranchCausality(std::shared_ptr<PluginV3> plugin,
                                           const TapeV3& tapeA,
                                           const TapeV3& tapeB,
                                           uint64_t divergeTick,
                                           const std::vector<uint8_t>& configBytes = {},
                                           const std::vector<uint8_t>& dataPackBytes = {});

// =============================================================================
// 9. Atomic LSS2 Save Snapshot + .aei3 WAL Tape Tail Recovery
// =============================================================================
enum class WalTickMode : uint8_t {
    Auto     = 0, // Infer from WAL header.tick_count and event ticks (>= base_tick => Absolute, else Relative)
    Absolute = 1, // WAL header.tick_count is end_tick (> base_tick), event ticks are in [base_tick, end_tick]
    Relative = 2, // WAL header.tick_count is delta_ticks, event ticks are in [0, delta_ticks] offset from base_tick
};

struct SaveWalReplayOptions {
    SaveLoadOptions save_opts{};
    WalTickMode     tick_mode                     = WalTickMode::Auto;
    bool            strict_seed_match             = true;
    bool            capture_observables           = false;
    bool            allow_unconsumed_paused_queue = false;
    bool            has_tick_limit                = false;
    uint64_t        tick_limit                    = 0u;
    bool            has_speed_override            = false;
    AeHostSpeedV3   speed_override                = ae_host_speed_v3_make(1u, 1u);
    bool            capture_recorded_tail         = false;
};

struct SaveWalReplayResult {
    bool                           ok                  = false;
    std::string                    error_code;
    std::string                    message;
    bool                           migrated            = false;
    uint32_t                       from_schema_version = 0;
    uint32_t                       to_schema_version   = 0;
    uint64_t                       base_tick           = 0;
    uint64_t                       replayed_ticks      = 0;
    uint64_t                       final_tick          = 0;
    uint64_t                       final_state_hash    = 0;
    bool                           paused              = false;
    bool                           finished            = false;
    std::string                    stopped_reason;
    std::string                    state_chain_sha256;
    std::string                    command_results_sha256;
    std::string                    audio_events_sha256;
    std::string                    reference_pcm_sha256;
    uint64_t                       accepted_commands    = 0;
    uint64_t                       rejected_commands    = 0;
    uint64_t                       pending_paused_count = 0;
    std::vector<AeStepSummaryV3>   summaries;
    std::vector<AeCommandResultV3> command_results;
    std::vector<std::vector<AeAudioEventV3>> audio_events_per_tick;
    std::vector<PendingPausedCommandV3>      pending_paused;
    SaveV3                         final_save;
    TapeV3                         recorded_tail_tape;
};

// Atomically loads a baseline LSS2/LSS1 save into an isolated staging StepperV3, replays the .aei3 WAL
// tape tail canonically, and commits into optional `liveStepper` ONLY on 100% success.
// On ANY save or WAL corruption, truncation, foreign game_id, or schema mismatch, `liveStepper` is
// guaranteed untouched (0 bytes modified).
SaveWalReplayResult replaySaveWithWalBytesV3(std::shared_ptr<PluginV3> plugin,
                                             const uint8_t* saveBytes,
                                             size_t saveLen,
                                             const uint8_t* walBytes,
                                             size_t walLen,
                                             const std::vector<uint8_t>& configBytes = {},
                                             const std::vector<uint8_t>& dataPackBytes = {},
                                             const SaveWalReplayOptions& opts = {},
                                             StepperV3* liveStepper = nullptr,
                                             const std::string& saveLabel = "<save>",
                                             const std::string& walLabel = "<wal>");

SaveWalReplayResult replaySaveWithWalFilesV3(std::shared_ptr<PluginV3> plugin,
                                             const std::string& savePath,
                                             const std::string& walPath,
                                             const std::vector<uint8_t>& configBytes = {},
                                             const std::vector<uint8_t>& dataPackBytes = {},
                                             const SaveWalReplayOptions& opts = {},
                                             StepperV3* liveStepper = nullptr);

} // namespace ae::session
