#pragma once

#include "ae/world/aepak.hpp"

#include <atomic>
#include <condition_variable>
#include <cstdint>
#include <deque>
#include <memory>
#include <mutex>
#include <string>
#include <thread>
#include <vector>

namespace ae::world {

enum class StreamIoMode : uint8_t {
    ColdPread = 0, // posix_fadvise(POSIX_FADV_DONTNEED) + async pread() worker pool
    WarmPread = 1, // hot OS page cache + async pread() worker pool
    ColdMmap  = 2, // posix_fadvise(DONTNEED) + mmap() + async madvise(WILLNEED) page-fault worker pool
    WarmMmap  = 3  // hot OS page cache + mmap() zero-copy async worker verification
};

const char* streamIoModeName(StreamIoMode m);

// P0-09 Explicit Chunk Lifecycle States
enum class ZoneResState : uint8_t {
    Unloaded = 0,
    Queued   = 1,
    Resident = 2,
    Failed   = 3
};

const char* zoneResStateName(ZoneResState s);

enum class ChunkErrorCode : uint8_t {
    None = 0,
    FileOpenFailed = 1,
    HeaderInvalid = 2,
    ReadTruncatedEof = 3,
    ReadIoError = 4,
    MmapBoundsExceeded = 5,
    ChecksumMismatch = 6,
    DecodeFailed = 7,
    BudgetExceeded = 8,
    InvalidZoneId = 9,
    ZoneNotRequested = 10,
    StreamerClosed = 11
};

const char* chunkErrorCodeName(ChunkErrorCode c);

struct ChunkError {
    ChunkErrorCode code = ChunkErrorCode::None;
    uint16_t zoneId = 0;
    uint64_t fileOffset = 0;
    uint64_t expectedBytes = 0;
    uint64_t actualBytes = 0;
    uint64_t expectedChecksum = 0;
    uint64_t actualChecksum = 0;
    std::string detail;
};

struct StagedChunk {
    uint16_t zoneId = 0;
    bool ok = false; // TRUE iff Gate 1 (full read) && Gate 2 (checksum) && Gate 3 (real decode) ALL pass!
    uint64_t diskBytes = 0;
    uint64_t decodedBytes = 0;
    uint64_t verifiedChecksum = 0;
    double ioReadMs = 0.0;
    double decodeMs = 0.0;
    double totalLatencyMs = 0.0;
    std::unique_ptr<DecodedZonePayload> decoded;
    ChunkError error;
};

// P0-09 & P1-07 Real-Disk NVMe Async Chunk Streamer:
// - Owns its own fd_ & mmapBase_; destructor enforces: stop signal -> join ALL workers -> munmap -> close(fd).
// - 3-Gate atomic publication: Full Byte Read -> FNV-1a Checksum -> Real Binary Payload Decode.
// - Failure transitions state to Failed, propagates ChunkError to waiters, adds 0 to residentBytes_.
// - Offloads evicted payload disposal to background workers for < 1ms main-thread hitch.
class RealDiskAsyncStreamer {
public:
    RealDiskAsyncStreamer(const std::string& aepakPath,
                          const AepakHeader& header,
                          const std::vector<AepakZoneTocEntry>& toc,
                          StreamIoMode mode,
                          uint64_t budgetBytes,
                          int workerCount);

    ~RealDiskAsyncStreamer();

    RealDiskAsyncStreamer(const RealDiskAsyncStreamer&) = delete;
    RealDiskAsyncStreamer& operator=(const RealDiskAsyncStreamer&) = delete;

    bool isOpen() const { return !shutDownDone_ && fd_ >= 0; }
    bool isClosed() const { return shutDownDone_; }
    int fd() const { return fd_; }
    uint64_t actualFileSize() const { return actualFileSize_; }

    // Explicit safe shutdown (terminal closed state; also invoked automatically in destructor)
    void shutdown();

    bool hasZone(uint16_t zid) const noexcept { return resolveZoneSlot(zid) >= 0; }
    void requestZone(uint16_t zid, int frame);

    ZoneResState state(uint16_t zid) const noexcept {
        if (shutDownDone_) return ZoneResState::Unloaded;
        const int32_t slot = resolveZoneSlot(zid);
        return (slot >= 0) ? states_[static_cast<size_t>(slot)] : ZoneResState::Unloaded;
    }
    bool isResident(uint16_t zid) const noexcept {
        if (shutDownDone_) return false;
        const int32_t slot = resolveZoneSlot(zid);
        return (slot >= 0) && states_[static_cast<size_t>(slot)] == ZoneResState::Resident;
    }
    bool isFailed(uint16_t zid) const noexcept {
        if (shutDownDone_) return false;
        const int32_t slot = resolveZoneSlot(zid);
        return (slot >= 0) && states_[static_cast<size_t>(slot)] == ZoneResState::Failed;
    }

    // Returns pointer to live disk-decoded zone ONLY when open and Resident (nullptr otherwise)
    const DecodedZonePayload* getResidentZone(uint16_t zid) const noexcept {
        if (shutDownDone_) return nullptr;
        const int32_t slot = resolveZoneSlot(zid);
        if (slot < 0 || static_cast<size_t>(slot) >= residentZones_.size()) return nullptr;
        return (states_[static_cast<size_t>(slot)] == ZoneResState::Resident)
                   ? residentZones_[static_cast<size_t>(slot)].get()
                   : nullptr;
    }

    ChunkError lastError(uint16_t zid) const {
        if (shutDownDone_) {
            ChunkError e{};
            e.code = ChunkErrorCode::StreamerClosed;
            e.zoneId = zid;
            e.detail = "Streamer has been shut down";
            return e;
        }
        const int32_t slot = resolveZoneSlot(zid);
        if (slot < 0) {
            ChunkError e{};
            e.code = ChunkErrorCode::InvalidZoneId;
            e.zoneId = zid;
            e.detail = "Zone ID is not present in .aepak TOC";
            return e;
        }
        return errors_[static_cast<size_t>(slot)];
    }

    // Wait until all target zones settle (either Resident or Failed).
    // Returns true iff ALL target zones became Resident; returns false and populates outFirstError on any failure!
    bool waitUntilSettled(const std::vector<uint16_t>& targetZones,
                          int frame,
                          int& outLoads,
                          int& outEvictions,
                          ChunkError& outFirstError);

    // Bounded main-thread commit (O(1) pointer move; NEVER publishes failed chunks!)
    int commitStagedMainThread(int frame, int maxCommits, int& outLoads, int& outEvictions);

    void evictFarZones(float px, float pz, float unloadRadius, int& outEvictions);
    void waitForPendingDisposals();

    uint64_t totalDiskBytesRead() const { return totalBytesRead_.load(std::memory_order_relaxed); }
    double totalWorkerIoSec() const { return static_cast<double>(totalWorkerIoNs_.load(std::memory_order_relaxed)) * 1e-9; }
    double totalWorkerDecodeSec() const { return static_cast<double>(totalWorkerDecodeNs_.load(std::memory_order_relaxed)) * 1e-9; }
    uint64_t budgetBytes() const { return budgetBytes_; }
    uint64_t currentResidentBytes() const { return residentBytes_; }
    uint64_t peakResidentBytes() const { return peakResidentBytes_; }
    double peakResidentMiB() const { return static_cast<double>(peakResidentBytes_) / (1024.0 * 1024.0); }
    int verifiedLoads() const { return verifiedLoads_; }
    int loadFailures() const { return loadFailures_; }
    uint64_t overBudgetPublishes() const { return overBudgetPublishes_; }
    uint64_t budgetRejections() const { return budgetRejections_; }
    size_t latencyBufferAllocatedBytes() const;

    static constexpr size_t kMaxLatencySamples = 4096u;

    void copyLatenciesMs(std::vector<double>& outIoMs,
                         std::vector<double>& outDecodeMs,
                         std::vector<double>& outTotalMs);

private:
    int32_t resolveZoneSlot(uint16_t zid) const noexcept {
        return (zid < zoneIdToSlot_.size()) ? zoneIdToSlot_[zid] : -1;
    }
    int findLruZone(int currentFrame, int excludeSlot = -1) const;
    void evictSlotInternal(size_t slot, int& outEvictions);
    void workerLoop();

    int fd_ = -1;
    uint64_t actualFileSize_ = 0;
    AepakHeader header_{};
    std::vector<AepakZoneTocEntry> toc_;
    bool useMmap_ = false;
    bool isCold_ = false;
    const uint8_t* mmapBase_ = nullptr;

    uint64_t budgetBytes_ = 0;
    uint64_t maxZoneDiskBytes_ = 0;
    uint64_t residentBytes_ = 0;
    uint64_t peakResidentBytes_ = 0;
    uint64_t overBudgetPublishes_ = 0;
    uint64_t budgetRejections_ = 0;
    int verifiedLoads_ = 0;
    int loadFailures_ = 0;

    std::vector<ZoneResState> states_;
    std::vector<int> lastUsedFrame_;
    std::vector<std::unique_ptr<DecodedZonePayload>> residentZones_;
    std::vector<ChunkError> errors_;
    std::vector<Vec2> zoneCenters_;
    std::vector<int32_t> zoneIdToSlot_;

    std::mutex reqMu_;
    std::condition_variable reqCv_;
    std::deque<uint16_t> reqQueue_;
    std::deque<uint16_t> evictAdviceQueue_;
    std::deque<std::unique_ptr<DecodedZonePayload>> disposalQueue_;
    bool stop_ = false;
    bool shutDownDone_ = false;

    std::mutex stageMu_;
    std::condition_variable stageCv_;
    std::deque<StagedChunk> stagedQueue_;

    std::mutex poolMu_;
    std::vector<std::vector<uint8_t>> freeBuffers_;
    std::vector<std::unique_ptr<DecodedZonePayload>> freeDecodedPayloads_;
    uint64_t pooledDecodedBytes_ = 0;

    std::atomic<int> activeWorkersBusy_{0};

    mutable std::mutex latMu_;
    std::vector<double> ioReadLatMs_;
    std::vector<double> decodeLatMs_;
    std::vector<double> totalLatMs_;
    size_t latWritePos_ = 0;
    size_t latCount_ = 0;

    std::atomic<uint64_t> totalBytesRead_{0};
    std::atomic<uint64_t> totalWorkerIoNs_{0};
    std::atomic<uint64_t> totalWorkerDecodeNs_{0};
    std::vector<std::thread> workers_;
};

// P0-09 Corrupt/Truncated Chunk Rejection Suite Result
struct CorruptCaseResult {
    std::string caseName;
    int loads = 0;
    int verified = 0;
    int failures = 0;
    int resident = 0;
    uint64_t countedBytes = 0;
    std::string finalState;
    std::string errorCode;
    std::string errorDetail;
    bool errorPropagatedToWaiter = false;
    bool passed = false;
};

struct CorruptSuiteReport {
    std::vector<CorruptCaseResult> cases;
    bool allPassed = false;
};

// Runs 3 corrupt/truncated cases (8,192B truncated, 1B flipped, mid-chunk early EOF) + Gate-3 corrupt decode
CorruptSuiteReport runCorruptChunkRejectionSuite(const std::string& validAepakPath,
                                                 const std::string& scratchDir);

struct StreamingBenchConfig {
    StreamIoMode mode = StreamIoMode::ColdPread;
    int workerThreads = 4;
    int simFrames = 18000;                // 5 min @ 60 Hz
    double memoryBudgetMiB = 128.0;       // strict 128 MiB decoded-memory LRU budget (~35% of 100-zone footprint!)
    int maxCommitsPerFrame = 2;
    int tickPacingUs = 250;               // wall-clock pacing between ticks (250us = 66x faster than 60Hz)
    bool verifyPageCacheResidency = true; // mincore() page-cache residency check
};

struct StreamingBenchReport {
    std::string modeName;
    bool passed = false;

    int totalZones = 100;
    int zonesVisited = 0;
    int simFrames = 18000;

    // OS page-cache residency via mincore()
    double pageCacheResidencyBeforePct = -1.0;
    double pageCacheResidencyAfterPct = -1.0;

    // Real Linux kernel process counters (/proc/self/io & /proc/self/status)
    int64_t procIoReadBytesDelta = -1; // actual block-layer storage read_bytes delta (-1 if unavailable)
    int64_t procIoRcharDelta = -1;     // syscall read/pread rchar delta
    double procVmRssBeforeMiB = -1.0;
    double procVmRssAfterMiB = -1.0;
    double procVmHwmPeakMiB = -1.0;    // process high-water-mark RSS (VmHWM)

    // Main-thread frame hitch metrics (ms, excluding inter-tick pacing sleep)
    double frameHitchP50Ms = 0.0;
    double frameHitchP95Ms = 0.0;
    double frameHitchP99Ms = 0.0;
    double frameHitchMaxMs = 0.0;
    int framesOver1ms = 0;
    bool passHitchUnder1ms = false;

    // Real NVMe I/O + Binary Decode Latency Breakdown
    uint64_t totalDiskBytesRead = 0;
    double totalDiskMiBRead = 0.0;
    double totalWorkerIoSec = 0.0;
    double totalWorkerDecodeSec = 0.0;
    double ioWallSec = 0.0;
    double effectiveDiskBandwidthMBs = 0.0;
    double perWorkerReadBandwidthMBs = 0.0;

    double chunkIoReadP50Ms = 0.0;
    double chunkIoReadP95Ms = 0.0;
    double chunkIoReadP99Ms = 0.0;
    double chunkDecodeP50Ms = 0.0;
    double chunkDecodeP95Ms = 0.0;
    double chunkDecodeP99Ms = 0.0;
    double chunkTotalP50Ms = 0.0;
    double chunkTotalP95Ms = 0.0;
    double chunkTotalP99Ms = 0.0;

    // Prefetch, Border Wait & LRU metrics
    int totalChunkLoads = 0;
    int totalChunkEvictions = 0;
    int checksumVerifiedLoads = 0;
    int checksumFailures = 0;
    int prefetchHits = 0;
    int borderStalls = 0;
    double totalBorderWaitMs = 0.0;
    double maxBorderWaitMs = 0.0;
    double prefetchHitRatePct = 0.0;
    double peakResidentMiB = 0.0;
    double memoryBudgetMiB = 128.0;
    uint64_t peakResidentBytes = 0;
    uint64_t budgetBytes = 0;
    uint64_t overBudgetPublishes = 0;
    uint64_t budgetRejections = 0;
    bool passMemoryBudget = false;

    // Strict 4-Zone Contract separation:
    //   zoneAPassed: deterministic integrity (TOC, checksums, decoded bytes, simHash, strict budget <= budgetBytes, 0 fatal stalls)
    //   zoneDPassed: wall-clock OS I/O & hitch distribution targets (telemetry only under concurrent I/O contention!)
    bool zoneAPassed = false;
    bool zoneDPassed = false;

    // Real disk-decoded runtime consumption counters (proving world.allEntities is NOT used!)
    uint64_t totalSpatialQueriesFromDisk = 0;
    uint64_t totalColliderQueriesFromDisk = 0;
    uint64_t totalNavPolyQueriesFromDisk = 0;
    uint64_t totalEntitiesMatchedFromDisk = 0;

    double totalRunWallSec = 0.0;
    double effectiveSpeedupVs60Hz = 0.0;

    // Deterministic world + disk-decoded query simulation hash (100% identical Cold/Warm/Mmap!)
    std::string deterministicSimHash;
    std::string payloadAggregateHash;
};

// P1-07: Pure disk-only streaming benchmark — notice GeneratedWorld is NOT even passed!
StreamingBenchReport runDiskOnlyStreamingBenchmark(const std::string& aepakPath,
                                                   const StreamingBenchConfig& cfg);

} // namespace ae::world
