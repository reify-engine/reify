#include "ae/world/streamer.hpp"
#include "ae/world/spatial_index.hpp"

#include <algorithm>
#include <chrono>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <limits>
#include <sstream>

#if !defined(_WIN32)
#  include <fcntl.h>
#  include <sys/mman.h>
#  include <sys/stat.h>
#  include <unistd.h>
#endif

namespace fs = std::filesystem;

namespace ae::world {

const char* streamIoModeName(StreamIoMode m) {
    switch (m) {
        case StreamIoMode::ColdPread: return "cold_pread_nvme";
        case StreamIoMode::WarmPread: return "warm_pread_pagecache";
        case StreamIoMode::ColdMmap:  return "cold_mmap_nvme";
        case StreamIoMode::WarmMmap:  return "warm_mmap_pagecache";
    }
    return "unknown";
}

const char* zoneResStateName(ZoneResState s) {
    switch (s) {
        case ZoneResState::Unloaded: return "unloaded";
        case ZoneResState::Queued:   return "queued";
        case ZoneResState::Resident: return "resident";
        case ZoneResState::Failed:   return "failed";
    }
    return "unknown";
}

const char* chunkErrorCodeName(ChunkErrorCode c) {
    switch (c) {
        case ChunkErrorCode::None:               return "none";
        case ChunkErrorCode::FileOpenFailed:     return "file_open_failed";
        case ChunkErrorCode::HeaderInvalid:      return "header_invalid";
        case ChunkErrorCode::ReadTruncatedEof:   return "read_truncated_eof";
        case ChunkErrorCode::ReadIoError:        return "read_io_error";
        case ChunkErrorCode::MmapBoundsExceeded: return "mmap_bounds_exceeded";
        case ChunkErrorCode::ChecksumMismatch:   return "checksum_mismatch";
        case ChunkErrorCode::DecodeFailed:       return "decode_failed";
        case ChunkErrorCode::BudgetExceeded:     return "budget_exceeded";
        case ChunkErrorCode::InvalidZoneId:      return "invalid_zone_id";
        case ChunkErrorCode::ZoneNotRequested:   return "zone_not_requested";
        case ChunkErrorCode::StreamerClosed:     return "streamer_closed";
    }
    return "unknown";
}

namespace {

// Measure OS page-cache residency (%) of a file using mincore()
double measurePageCacheResidencyPct(int fd, uint64_t fileBytes) {
#if defined(_WIN32)
    (void)fd;
    (void)fileBytes;
    return -1.0;
#else
    if (fd < 0 || fileBytes == 0) return -1.0;
    long pageSz = ::sysconf(_SC_PAGESIZE);
    if (pageSz <= 0) pageSz = 4096;

    void* map = ::mmap(nullptr, fileBytes, PROT_READ, MAP_SHARED, fd, 0);
    if (map == MAP_FAILED) return -1.0;

    size_t numPages = (fileBytes + static_cast<size_t>(pageSz) - 1) / static_cast<size_t>(pageSz);
    std::vector<unsigned char> vec(numPages, 0);
#ifdef __APPLE__
    int rc = ::mincore(map, fileBytes, reinterpret_cast<char*>(vec.data()));
#else
    int rc = ::mincore(map, fileBytes, vec.data());
#endif
    ::munmap(map, fileBytes);
    if (rc != 0) return -1.0;

    size_t resident = 0;
    for (unsigned char b : vec) {
        if (b & 1u) ++resident;
    }
    return 100.0 * static_cast<double>(resident) / static_cast<double>(numPages);
#endif
}

void dropPageCache(int fd, uint64_t fileBytes) {
#if defined(_WIN32)
    (void)fd;
    (void)fileBytes;
#else
    if (fd < 0 || fileBytes == 0) return;
    ::fsync(fd);
#if defined(POSIX_FADV_DONTNEED)
    ::posix_fadvise(fd, 0, static_cast<off_t>(fileBytes), POSIX_FADV_DONTNEED);
#endif
#endif
}

void warmPageCache(int fd, uint64_t fileBytes) {
#if defined(_WIN32)
    (void)fd;
    (void)fileBytes;
#else
    if (fd < 0 || fileBytes == 0) return;
#if defined(POSIX_FADV_WILLNEED)
    ::posix_fadvise(fd, 0, static_cast<off_t>(fileBytes), POSIX_FADV_WILLNEED);
#endif
    constexpr size_t kChunk = 4ULL * 1024ULL * 1024ULL;
    std::vector<uint8_t> tmp(kChunk);
    uint64_t off = 0;
    while (off < fileBytes) {
        size_t toRead = static_cast<size_t>(std::min<uint64_t>(kChunk, fileBytes - off));
        ssize_t n = ::pread(fd, tmp.data(), toRead, static_cast<off_t>(off));
        if (n <= 0) break;
        off += static_cast<uint64_t>(n);
    }
#endif
}

struct ProcIoSnap {
    bool valid = false;
    int64_t rchar = 0;
    int64_t readBytes = 0;
};

ProcIoSnap readProcSelfIo() {
    ProcIoSnap s;
#ifdef __linux__
    std::ifstream f("/proc/self/io");
    if (!f) return s;
    std::string line;
    while (std::getline(f, line)) {
        if (line.rfind("rchar:", 0) == 0) {
            s.rchar = std::stoll(line.substr(6));
            s.valid = true;
        } else if (line.rfind("read_bytes:", 0) == 0) {
            s.readBytes = std::stoll(line.substr(11));
            s.valid = true;
        }
    }
#endif
    return s;
}

struct ProcMemSnap {
    bool valid = false;
    double vmRssMiB = -1.0;
    double vmHwmMiB = -1.0;
};

ProcMemSnap readProcSelfStatusMem() {
    ProcMemSnap s;
#ifdef __linux__
    std::ifstream f("/proc/self/status");
    if (!f) return s;
    std::string line;
    while (std::getline(f, line)) {
        if (line.rfind("VmRSS:", 0) == 0) {
            std::istringstream iss(line.substr(6));
            double kb = 0.0;
            if (iss >> kb) { s.vmRssMiB = kb / 1024.0; s.valid = true; }
        } else if (line.rfind("VmHWM:", 0) == 0) {
            std::istringstream iss(line.substr(6));
            double kb = 0.0;
            if (iss >> kb) { s.vmHwmMiB = kb / 1024.0; s.valid = true; }
        }
    }
#endif
    return s;
}

enum class PreadStatus : uint8_t {
    Ok = 0,
    PrematureEof = 1,
    IoError = 2
};

PreadStatus preadExactCounted(int fd, uint8_t* dst, uint64_t len, uint64_t fileOff, uint64_t& outBytesRead) {
#if defined(_WIN32)
    (void)fd; (void)dst; (void)len; (void)fileOff;
    outBytesRead = 0;
    return PreadStatus::IoError;
#else
    outBytesRead = 0;
    while (outBytesRead < len) {
        ssize_t n = ::pread(fd, dst + outBytesRead,
                            static_cast<size_t>(len - outBytesRead),
                            static_cast<off_t>(fileOff + outBytesRead));
        if (n < 0) return PreadStatus::IoError;
        if (n == 0) return PreadStatus::PrematureEof;
        outBytesRead += static_cast<uint64_t>(n);
    }
    return PreadStatus::Ok;
#endif
}

} // namespace

// --- RealDiskAsyncStreamer (P0-09 3-Gate Atomic Publication + Strict RAII Shutdown) ---

RealDiskAsyncStreamer::RealDiskAsyncStreamer(const std::string& aepakPath,
                                             const AepakHeader& header,
                                             const std::vector<AepakZoneTocEntry>& toc,
                                             StreamIoMode mode,
                                             uint64_t budgetBytes,
                                             int workerCount)
    : header_(header), toc_(toc), budgetBytes_(budgetBytes),
      states_(toc.size(), ZoneResState::Unloaded),
      lastUsedFrame_(toc.size(), 0),
      residentZones_(toc.size()),
      errors_(toc.size()),
      zoneCenters_(toc.size()) {
    ioReadLatMs_.assign(kMaxLatencySamples, 0.0);
    decodeLatMs_.assign(kMaxLatencySamples, 0.0);
    totalLatMs_.assign(kMaxLatencySamples, 0.0);
    ioReadLatMs_.clear();
    decodeLatMs_.clear();
    totalLatMs_.clear();
    useMmap_ = (mode == StreamIoMode::ColdMmap || mode == StreamIoMode::WarmMmap);
    isCold_ = (mode == StreamIoMode::ColdPread || mode == StreamIoMode::ColdMmap);

    const uint32_t G = std::max<uint32_t>(1, header_.gridN);
    uint16_t maxZid = 0;
    for (const auto& e : toc_) {
        if (e.zoneId > maxZid) maxZid = e.zoneId;
    }
    if (!toc_.empty()) {
        zoneIdToSlot_.assign(static_cast<size_t>(maxZid) + 1u, -1);
    }
    for (size_t i = 0; i < toc_.size(); ++i) {
        maxZoneDiskBytes_ = std::max(maxZoneDiskBytes_, toc_[i].diskBytes);
        const uint16_t zid = toc_[i].zoneId;
        if (zid < zoneIdToSlot_.size() && zoneIdToSlot_[zid] < 0) {
            zoneIdToSlot_[zid] = static_cast<int32_t>(i);
        }
        uint32_t gx = static_cast<uint32_t>(zid) % G;
        uint32_t gz = static_cast<uint32_t>(zid) / G;
        zoneCenters_[i] = {
            (static_cast<float>(gx) + 0.5f) * header_.zoneSizeM,
            (static_cast<float>(gz) + 0.5f) * header_.zoneSizeM
        };
    }

#if !defined(_WIN32)
    fd_ = ::open(aepakPath.c_str(), O_RDONLY);
    if (fd_ >= 0) {
        struct stat st{};
        if (::fstat(fd_, &st) == 0 && st.st_size > 0) {
            actualFileSize_ = static_cast<uint64_t>(st.st_size);
        }
        if (useMmap_ && actualFileSize_ > 0) {
            void* m = ::mmap(nullptr, actualFileSize_, PROT_READ, MAP_SHARED, fd_, 0);
            if (m != MAP_FAILED) {
                mmapBase_ = static_cast<const uint8_t*>(m);
            }
        }
    }
#else
    (void)aepakPath;
#endif

    for (int i = 0; i < std::max(1, workerCount); ++i) {
        workers_.emplace_back([this]() { workerLoop(); });
    }
}

RealDiskAsyncStreamer::~RealDiskAsyncStreamer() {
    shutdown();
}

void RealDiskAsyncStreamer::shutdown() {
    if (shutDownDone_) return;
    shutDownDone_ = true;

    // P0-09 Mandatory Safe Teardown Order:
    //  1) Signal stop to all workers
    {
        std::lock_guard<std::mutex> lk(reqMu_);
        stop_ = true;
    }
    reqCv_.notify_all();

    //  2) Join ALL worker threads to completion BEFORE touching mmap or fd!
    for (auto& th : workers_) {
        if (th.joinable()) th.join();
    }
    workers_.clear();

    // Release recycled pools & resident zones cleanly on shutdown
    {
        std::lock_guard<std::mutex> lk(poolMu_);
        freeDecodedPayloads_.clear();
        pooledDecodedBytes_ = 0;
        freeBuffers_.clear();
    }
    {
        std::lock_guard<std::mutex> lk(reqMu_);
        reqQueue_.clear();
        evictAdviceQueue_.clear();
        disposalQueue_.clear();
    }
    {
        std::lock_guard<std::mutex> lk(stageMu_);
        stagedQueue_.clear();
    }
    residentZones_.clear();
    std::fill(states_.begin(), states_.end(), ZoneResState::Unloaded);
    residentBytes_ = 0;

    //  3) Release mmap AFTER all workers have exited
    if (mmapBase_) {
#if !defined(_WIN32)
        ::munmap(const_cast<uint8_t*>(mmapBase_), actualFileSize_);
#endif
        mmapBase_ = nullptr;
    }

    //  4) Close fd AFTER munmap & all worker joins have completed!
    if (fd_ >= 0) {
#if !defined(_WIN32)
        ::close(fd_);
#endif
        fd_ = -1;
    }
}

void RealDiskAsyncStreamer::requestZone(uint16_t zid, int frame) {
    if (shutDownDone_) return;
    const int32_t slot = resolveZoneSlot(zid);
    if (slot < 0) return;
    const size_t s = static_cast<size_t>(slot);
    lastUsedFrame_[s] = frame;
    if (states_[s] != ZoneResState::Unloaded) return;
    states_[s] = ZoneResState::Queued;
    {
        std::lock_guard<std::mutex> lk(reqMu_);
        if (stop_) {
            states_[s] = ZoneResState::Unloaded;
            return;
        }
        reqQueue_.push_back(zid);
    }
    reqCv_.notify_one();
}

bool RealDiskAsyncStreamer::waitUntilSettled(const std::vector<uint16_t>& targetZones,
                                             int frame,
                                             int& outLoads,
                                             int& outEvictions,
                                             ChunkError& outFirstError) {
    outFirstError = ChunkError{};
    if (shutDownDone_) {
        outFirstError.code = ChunkErrorCode::StreamerClosed;
        outFirstError.zoneId = targetZones.empty() ? 0 : targetZones.front();
        outFirstError.detail = "Streamer is closed; cannot wait for zones after shutdown()";
        return false;
    }

    const int initialEvictions = outEvictions;
    while (true) {
        if (shutDownDone_) {
            outFirstError.code = ChunkErrorCode::StreamerClosed;
            outFirstError.detail = "Streamer shut down while waiting for zones";
            return false;
        }
        commitStagedMainThread(frame, 32, outLoads, outEvictions);

        bool anyQueued = false;
        bool anyFailed = false;
        bool allResident = true;
        bool hasInvalidId = false;
        uint16_t firstInvalidZone = 0;
        bool hasMissingUnloaded = false;
        uint16_t firstMissingZone = 0;

        for (uint16_t z : targetZones) {
            const int32_t slot = resolveZoneSlot(z);
            if (slot < 0) {
                if (!hasInvalidId) {
                    hasInvalidId = true;
                    firstInvalidZone = z;
                }
                allResident = false;
                continue;
            }
            const size_t s = static_cast<size_t>(slot);
            if (states_[s] == ZoneResState::Queued) {
                anyQueued = true;
                allResident = false;
            } else if (states_[s] == ZoneResState::Failed) {
                if (!anyFailed) outFirstError = errors_[s];
                anyFailed = true;
                allResident = false;
            } else if (states_[s] != ZoneResState::Resident) {
                if (!hasMissingUnloaded) {
                    hasMissingUnloaded = true;
                    firstMissingZone = z;
                }
                allResident = false;
            }
        }
        if (!anyQueued) {
            if (!allResident && !anyFailed && outFirstError.code == ChunkErrorCode::None) {
                if (hasInvalidId) {
                    outFirstError.code = ChunkErrorCode::InvalidZoneId;
                    outFirstError.zoneId = firstInvalidZone;
                    outFirstError.detail = "Requested target zone ID does not exist in .aepak TOC";
                } else if (hasMissingUnloaded) {
                    const bool evictedUnderBudget = (outEvictions > initialEvictions);
                    outFirstError.code = evictedUnderBudget
                        ? ChunkErrorCode::BudgetExceeded
                        : ChunkErrorCode::ZoneNotRequested;
                    outFirstError.zoneId = firstMissingZone;
                    outFirstError.expectedBytes = budgetBytes_;
                    outFirstError.actualBytes = residentBytes_;
                    outFirstError.detail = evictedUnderBudget
                        ? "Target zones could not all remain resident simultaneously within streamer memory budget"
                        : "Target zone is not resident after settling (never requested)";
                }
            }
            return allResident && !anyFailed;
        }
        std::unique_lock<std::mutex> lk(stageMu_);
        stageCv_.wait_for(lk, std::chrono::milliseconds(1), [&]() { return shutDownDone_ || !stagedQueue_.empty(); });
    }
}

int RealDiskAsyncStreamer::commitStagedMainThread(int frame, int maxCommits, int& outLoads, int& outEvictions) {
    if (shutDownDone_) return 0;
    int committed = 0;
    while (committed < maxCommits) {
        StagedChunk item;
        {
            std::lock_guard<std::mutex> lk(stageMu_);
            if (stagedQueue_.empty()) break;
            item = std::move(stagedQueue_.front());
            stagedQueue_.pop_front();
        }
        ++committed;

        const int32_t slotIdx = resolveZoneSlot(item.zoneId);
        if (slotIdx < 0) {
            if (item.decoded) {
                std::lock_guard<std::mutex> lk(reqMu_);
                disposalQueue_.push_back(std::move(item.decoded));
                reqCv_.notify_one();
            }
            continue;
        }
        const size_t s = static_cast<size_t>(slotIdx);

        // P0-09 Gate Enforcement: NEVER publish Failed chunks to Resident, NEVER bump residentBytes_!
        if (!item.ok || !item.decoded) {
            states_[s] = ZoneResState::Failed;
            errors_[s] = item.error;
            residentZones_[s].reset();
            ++loadFailures_;
            continue;
        }

        const uint64_t existingSz = (states_[s] == ZoneResState::Resident && residentZones_[s])
            ? residentZones_[s]->actualDecodedBytes()
            : 0ULL;

        auto rejectOverBudget = [&]() {
            ChunkError berr{};
            berr.code = ChunkErrorCode::BudgetExceeded;
            berr.zoneId = item.zoneId;
            berr.fileOffset = toc_[s].fileOffset;
            berr.expectedBytes = budgetBytes_;
            berr.actualBytes = item.decodedBytes;
            berr.detail = "Decoded zone bytes (" + std::to_string(item.decodedBytes) +
                          ") exceeds streamer budget (" + std::to_string(budgetBytes_) + ")";
            if (states_[s] != ZoneResState::Resident) {
                states_[s] = ZoneResState::Failed;
                residentZones_[s].reset();
            }
            errors_[s] = std::move(berr);
            ++loadFailures_;
            ++budgetRejections_;
            {
                std::lock_guard<std::mutex> lk(reqMu_);
                disposalQueue_.push_back(std::move(item.decoded));
            }
            reqCv_.notify_one();
        };

        // C04 Hard Budget Entry Gate: NEVER evict healthy zones for a single chunk that exceeds total budgetBytes_!
        if (item.decodedBytes > budgetBytes_) {
            rejectOverBudget();
            continue;
        }

        // Enforce strict decoded-memory LRU budget before publishing
        while ((residentBytes_ - existingSz) + item.decodedBytes > budgetBytes_) {
            int evictSlot = findLruZone(frame, slotIdx);
            if (evictSlot < 0) break;
            evictSlotInternal(static_cast<size_t>(evictSlot), outEvictions);
        }

        // C04 Final Hard Invariant Gate: active residentBytes_ MUST NEVER exceed budgetBytes_!
        if ((residentBytes_ - existingSz) + item.decodedBytes > budgetBytes_) {
            rejectOverBudget();
            continue;
        }

        // If replacing an already-resident zone, offload its previous payload and adjust residentBytes_
        if (existingSz > 0ULL) {
            residentBytes_ = (residentBytes_ >= existingSz) ? (residentBytes_ - existingSz) : 0ULL;
            std::unique_ptr<DecodedZonePayload> oldPayload = std::move(residentZones_[s]);
            if (oldPayload) {
                std::lock_guard<std::mutex> lk(reqMu_);
                disposalQueue_.push_back(std::move(oldPayload));
                reqCv_.notify_one();
            }
        }

        // Atomic publication of fully read + checksum-verified + decoded zone strictly within budgetBytes_!
        residentZones_[s] = std::move(item.decoded);
        states_[s] = ZoneResState::Resident;
        errors_[s] = ChunkError{};
        lastUsedFrame_[s] = frame;
        residentBytes_ += item.decodedBytes;
        if (residentBytes_ > budgetBytes_) {
            ++overBudgetPublishes_;
        }
        peakResidentBytes_ = std::max(peakResidentBytes_, residentBytes_);
        ++verifiedLoads_;
        ++outLoads;
    }
    return committed;
}

void RealDiskAsyncStreamer::evictFarZones(float px, float pz, float unloadRadius, int& outEvictions) {
    if (shutDownDone_) return;
    float r2 = unloadRadius * unloadRadius;
    for (size_t i = 0; i < states_.size(); ++i) {
        if (states_[i] != ZoneResState::Resident) continue;
        float dx = zoneCenters_[i].x - px;
        float dz = zoneCenters_[i].z - pz;
        if (dx * dx + dz * dz > r2) {
            evictSlotInternal(i, outEvictions);
        }
    }
}

void RealDiskAsyncStreamer::waitForPendingDisposals() {
    if (shutDownDone_) return;
    while (true) {
        if (shutDownDone_) return;
        {
            std::lock_guard<std::mutex> lk(reqMu_);
            if (stop_ || (disposalQueue_.empty() && evictAdviceQueue_.empty() && reqQueue_.empty() &&
                          activeWorkersBusy_.load(std::memory_order_acquire) == 0)) {
                return;
            }
        }
        std::this_thread::sleep_for(std::chrono::milliseconds(1));
    }
}

size_t RealDiskAsyncStreamer::latencyBufferAllocatedBytes() const {
    std::lock_guard<std::mutex> lk(latMu_);
    return (ioReadLatMs_.capacity() + decodeLatMs_.capacity() + totalLatMs_.capacity()) * sizeof(double);
}

void RealDiskAsyncStreamer::copyLatenciesMs(std::vector<double>& outIoMs,
                                            std::vector<double>& outDecodeMs,
                                            std::vector<double>& outTotalMs) {
    std::lock_guard<std::mutex> lk(latMu_);
    outIoMs.clear();
    outDecodeMs.clear();
    outTotalMs.clear();
    if (latCount_ == 0u) return;
    outIoMs.reserve(latCount_);
    outDecodeMs.reserve(latCount_);
    outTotalMs.reserve(latCount_);
    const size_t cap = ioReadLatMs_.size();
    const size_t start = (latCount_ < cap) ? 0u : latWritePos_;
    for (size_t i = 0u; i < latCount_; ++i) {
        const size_t idx = (start + i) % cap;
        outIoMs.push_back(ioReadLatMs_[idx]);
        outDecodeMs.push_back(decodeLatMs_[idx]);
        outTotalMs.push_back(totalLatMs_[idx]);
    }
}

int RealDiskAsyncStreamer::findLruZone(int /*currentFrame*/, int excludeSlot) const {
    int best = -1;
    int oldest = std::numeric_limits<int>::max();
    for (size_t i = 0; i < states_.size(); ++i) {
        if (static_cast<int>(i) == excludeSlot) continue;
        if (states_[i] == ZoneResState::Resident && (best < 0 || lastUsedFrame_[i] < oldest)) {
            oldest = lastUsedFrame_[i];
            best = static_cast<int>(i);
        }
    }
    return best;
}

void RealDiskAsyncStreamer::evictSlotInternal(size_t slot, int& outEvictions) {
    if (slot >= states_.size() || states_[slot] != ZoneResState::Resident) return;
    uint64_t sz = residentZones_[slot] ? residentZones_[slot]->actualDecodedBytes() : 0;
    residentBytes_ = (residentBytes_ >= sz) ? (residentBytes_ - sz) : 0;
    states_[slot] = ZoneResState::Unloaded;

    // Offload decoded payload deallocation & optional DONTNEED advice to worker thread -> 0 main-thread stall!
    std::unique_ptr<DecodedZonePayload> oldPayload = std::move(residentZones_[slot]);
    const uint16_t zid = toc_[slot].zoneId;
    {
        std::lock_guard<std::mutex> lk(reqMu_);
        if (oldPayload) disposalQueue_.push_back(std::move(oldPayload));
        if (isCold_) evictAdviceQueue_.push_back(zid);
    }
    reqCv_.notify_one();
    ++outEvictions;
}

void RealDiskAsyncStreamer::workerLoop() {
    auto decodedCapacityBytes = [](const DecodedZonePayload& d) -> uint64_t {
        return d.terrainVertices.capacity() * sizeof(PackedVertex) +
               d.terrainIndices.capacity() * sizeof(uint32_t) +
               d.propVertices.capacity() * sizeof(PackedVertex) +
               d.propIndices.capacity() * sizeof(uint32_t) +
               d.colliders.capacity() * sizeof(PropCollider) +
               d.bvhNodes.capacity() * sizeof(BvhNode) +
               d.navVertices.capacity() * sizeof(NavVertex) +
               d.navPolys.capacity() * sizeof(NavPoly) +
               d.entities.capacity() * sizeof(WorldEntity) +
               d.portals.capacity() * sizeof(PackedPortal);
    };
    auto recycleDecodedPayload = [&](std::unique_ptr<DecodedZonePayload> payload) {
        if (!payload) return;
        const uint64_t capBytes = decodedCapacityBytes(*payload);
        const uint64_t maxPoolBytes = std::min<uint64_t>(
            budgetBytes_ * 2u, 16ULL * 1024ULL * 1024ULL);
        payload->terrainVertices.clear();
        payload->terrainIndices.clear();
        payload->propVertices.clear();
        payload->propIndices.clear();
        payload->colliders.clear();
        payload->bvhNodes.clear();
        payload->navVertices.clear();
        payload->navPolys.clear();
        payload->entities.clear();
        payload->portals.clear();
        std::lock_guard<std::mutex> lk(poolMu_);
        if (freeDecodedPayloads_.size() < 12u && pooledDecodedBytes_ + capBytes <= maxPoolBytes) {
            pooledDecodedBytes_ += capBytes;
            freeDecodedPayloads_.push_back(std::move(payload));
        }
    };

    while (true) {
        uint16_t zid = 0;
        bool isEvictAdvice = false;
        std::unique_ptr<DecodedZonePayload> toDispose;
        {
            std::unique_lock<std::mutex> lk(reqMu_);
            reqCv_.wait(lk, [&]() {
                return stop_ || !reqQueue_.empty() || !evictAdviceQueue_.empty() || !disposalQueue_.empty();
            });
            if (stop_) {
                return;
            }
            activeWorkersBusy_.fetch_add(1, std::memory_order_acq_rel);
            if (!disposalQueue_.empty()) {
                toDispose = std::move(disposalQueue_.front());
                disposalQueue_.pop_front();
            } else if (!reqQueue_.empty()) {
                zid = reqQueue_.front();
                reqQueue_.pop_front();
            } else if (!evictAdviceQueue_.empty()) {
                zid = evictAdviceQueue_.front();
                evictAdviceQueue_.pop_front();
                isEvictAdvice = true;
            }
        }
        struct BusyGuard {
            std::atomic<int>& counter;
            ~BusyGuard() { counter.fetch_sub(1, std::memory_order_release); }
        } busyGuard{activeWorkersBusy_};

        if (toDispose) {
            recycleDecodedPayload(std::move(toDispose));
            continue;
        }

        if (isEvictAdvice) {
            const int32_t advSlot = resolveZoneSlot(zid);
            if (advSlot < 0) {
                continue;
            }
            const auto& entry = toc_[static_cast<size_t>(advSlot)];
            if (entry.fileOffset + entry.diskBytes <= actualFileSize_) {
#if !defined(_WIN32)
                if (useMmap_ && mmapBase_) {
                    ::madvise(const_cast<uint8_t*>(mmapBase_ + entry.fileOffset),
                              static_cast<size_t>(entry.diskBytes), MADV_DONTNEED);
                }
#if defined(POSIX_FADV_DONTNEED)
                if (fd_ >= 0) {
                    ::posix_fadvise(fd_, static_cast<off_t>(entry.fileOffset),
                                    static_cast<off_t>(entry.diskBytes), POSIX_FADV_DONTNEED);
                }
#endif
#endif
            }
            continue;
        }

        const int32_t reqSlot = resolveZoneSlot(zid);
        if (reqSlot < 0) {
            StagedChunk oobItem;
            oobItem.zoneId = zid;
            oobItem.ok = false;
            oobItem.error.code = ChunkErrorCode::InvalidZoneId;
            oobItem.error.zoneId = zid;
            oobItem.error.detail = "Zone ID not found in .aepak TOC";
            {
                std::lock_guard<std::mutex> lk(stageMu_);
                stagedQueue_.push_back(std::move(oobItem));
            }
            stageCv_.notify_all();
            continue;
        }
        const auto& entry = toc_[static_cast<size_t>(reqSlot)];
        StagedChunk item;
        item.zoneId = zid;
        item.diskBytes = entry.diskBytes;
        item.ok = false;

        auto makeErr = [&](ChunkErrorCode code, uint64_t actualBytes, uint64_t actualCsum, const std::string& detail) {
            item.ok = false;
            item.error.code = code;
            item.error.zoneId = zid;
            item.error.fileOffset = entry.fileOffset;
            item.error.expectedBytes = entry.diskBytes;
            item.error.actualBytes = actualBytes;
            item.error.expectedChecksum = entry.payloadChecksum;
            item.error.actualChecksum = actualCsum;
            item.error.detail = detail;
        };

        auto tStart = std::chrono::steady_clock::now();

        if (fd_ < 0) {
            makeErr(ChunkErrorCode::FileOpenFailed, 0, 0, "File descriptor not open");
        } else {
            // --- GATE 1: Full Byte Read & File Bounds Check ---
            std::vector<uint8_t> buf;
            const uint8_t* rawPtr = nullptr;
            bool gate1Ok = false;

            if (useMmap_) {
                if (!mmapBase_ || entry.fileOffset > actualFileSize_ ||
                    entry.diskBytes > actualFileSize_ - entry.fileOffset) {
                    uint64_t avail = (actualFileSize_ > entry.fileOffset) ? (actualFileSize_ - entry.fileOffset) : 0;
                    makeErr(ChunkErrorCode::MmapBoundsExceeded, avail, 0,
                            "mmap range exceeds actual file size (prevents SIGBUS on truncated .aepak)");
                } else {
                    rawPtr = mmapBase_ + entry.fileOffset;
#if !defined(_WIN32)
                    ::madvise(const_cast<uint8_t*>(rawPtr), static_cast<size_t>(entry.diskBytes), MADV_WILLNEED);
#endif
                    gate1Ok = true;
                }
            } else {
                {
                    std::lock_guard<std::mutex> lk(poolMu_);
                    if (!freeBuffers_.empty()) {
                        buf = std::move(freeBuffers_.back());
                        freeBuffers_.pop_back();
                    }
                }
                if (buf.capacity() < maxZoneDiskBytes_) {
                    buf.reserve(static_cast<size_t>(maxZoneDiskBytes_));
                }
                buf.resize(static_cast<size_t>(entry.diskBytes));
                uint64_t bytesRead = 0;
                PreadStatus st = preadExactCounted(fd_, buf.data(), entry.diskBytes, entry.fileOffset, bytesRead);
                if (st == PreadStatus::Ok && bytesRead == entry.diskBytes) {
                    rawPtr = buf.data();
                    gate1Ok = true;
                } else if (st == PreadStatus::PrematureEof) {
                    makeErr(ChunkErrorCode::ReadTruncatedEof, bytesRead, 0,
                            "Premature EOF while reading zone chunk from .aepak");
                } else {
                    makeErr(ChunkErrorCode::ReadIoError, bytesRead, 0,
                            "pread() I/O error while reading zone chunk");
                }
            }

            auto tAfterRead = std::chrono::steady_clock::now();

            // --- GATE 2: FNV-1a 64-bit Checksum Verification ---
            bool gate2Ok = false;
            if (gate1Ok) {
                uint64_t csum = fnv1a64(rawPtr, static_cast<size_t>(entry.diskBytes));
                item.verifiedChecksum = csum;
                if (csum == entry.payloadChecksum) {
                    gate2Ok = true;
                } else {
                    makeErr(ChunkErrorCode::ChecksumMismatch, entry.diskBytes, csum,
                            "FNV-1a 64-bit checksum mismatch on zone chunk");
                }
            }

            auto tAfterChecksum = std::chrono::steady_clock::now();

            // --- GATE 3: Full Structured Binary Payload Decode + Structural Validation ---
            if (gate1Ok && gate2Ok) {
                std::unique_ptr<DecodedZonePayload> decoded;
                {
                    std::lock_guard<std::mutex> lk(poolMu_);
                    if (!freeDecodedPayloads_.empty()) {
                        decoded = std::move(freeDecodedPayloads_.back());
                        freeDecodedPayloads_.pop_back();
                        const uint64_t capBytes = decodedCapacityBytes(*decoded);
                        pooledDecodedBytes_ = (pooledDecodedBytes_ >= capBytes) ? (pooledDecodedBytes_ - capBytes) : 0ULL;
                    }
                }
                if (!decoded) {
                    // Steal directly from disposalQueue_ before hitting the OS allocator
                    std::lock_guard<std::mutex> lk(reqMu_);
                    if (!disposalQueue_.empty()) {
                        decoded = std::move(disposalQueue_.front());
                        disposalQueue_.pop_front();
                    }
                }
                if (!decoded) {
                    decoded = std::make_unique<DecodedZonePayload>();
                }
                std::string decodeErr;
                if (decodeZoneChunk(rawPtr, static_cast<size_t>(entry.diskBytes),
                                    entry.zoneId, entry.entityCount, *decoded, decodeErr)) {
                    item.decodedBytes = decoded->actualDecodedBytes();
                    item.decoded = std::move(decoded);
                    item.ok = true;
                } else {
                    recycleDecodedPayload(std::move(decoded));
                    makeErr(ChunkErrorCode::DecodeFailed, entry.diskBytes, item.verifiedChecksum,
                            "Binary payload decode failed: " + decodeErr);
                }
            }

            // Recycle raw pread scratch buffer immediately (never held in resident memory!)
            if (!useMmap_ && !buf.empty()) {
                std::lock_guard<std::mutex> lk(poolMu_);
                if (freeBuffers_.size() < 8) {
                    freeBuffers_.push_back(std::move(buf));
                }
            }

            auto tEnd = std::chrono::steady_clock::now();
            uint64_t ioNs = static_cast<uint64_t>(
                std::chrono::duration_cast<std::chrono::nanoseconds>(tAfterChecksum - tStart).count());
            uint64_t decNs = static_cast<uint64_t>(
                std::chrono::duration_cast<std::chrono::nanoseconds>(tEnd - tAfterChecksum).count());
            uint64_t totNs = static_cast<uint64_t>(
                std::chrono::duration_cast<std::chrono::nanoseconds>(tEnd - tStart).count());
            (void)tAfterRead;

            item.ioReadMs = static_cast<double>(ioNs) * 1e-6;
            item.decodeMs = static_cast<double>(decNs) * 1e-6;
            item.totalLatencyMs = static_cast<double>(totNs) * 1e-6;

            if (gate1Ok) {
                totalBytesRead_.fetch_add(entry.diskBytes, std::memory_order_relaxed);
            }
            totalWorkerIoNs_.fetch_add(ioNs, std::memory_order_relaxed);
            totalWorkerDecodeNs_.fetch_add(decNs, std::memory_order_relaxed);

            {
                std::lock_guard<std::mutex> lk(latMu_);
                if (ioReadLatMs_.size() < kMaxLatencySamples) {
                    ioReadLatMs_.push_back(item.ioReadMs);
                    decodeLatMs_.push_back(item.decodeMs);
                    totalLatMs_.push_back(item.totalLatencyMs);
                    latCount_ = ioReadLatMs_.size();
                    latWritePos_ = latCount_ % kMaxLatencySamples;
                } else {
                    ioReadLatMs_[latWritePos_] = item.ioReadMs;
                    decodeLatMs_[latWritePos_] = item.decodeMs;
                    totalLatMs_[latWritePos_] = item.totalLatencyMs;
                    latWritePos_ = (latWritePos_ + 1u) % kMaxLatencySamples;
                    latCount_ = kMaxLatencySamples;
                }
            }
        }

        {
            std::lock_guard<std::mutex> lk(stageMu_);
            stagedQueue_.push_back(std::move(item));
        }
        stageCv_.notify_all();
    }
}

// --- Corrupt/Truncated Chunk Rejection Suite (3 Corrupt Cases + Gate 3 Corrupt Decode) ---

CorruptSuiteReport runCorruptChunkRejectionSuite(const std::string& validAepakPath,
                                                 const std::string& scratchDir) {
    CorruptSuiteReport suite;
    fs::create_directories(scratchDir);

    AepakHeader hdr;
    std::vector<AepakZoneTocEntry> toc;
    std::string err;
    if (!readAepakIndex(validAepakPath, hdr, toc, err) || toc.empty()) {
        suite.allPassed = false;
        return suite;
    }

    auto runCase = [&](const std::string& name, const std::string& corruptPath, ChunkErrorCode expectedCode) {
        CorruptCaseResult r;
        r.caseName = name;

        AepakHeader ch;
        std::vector<AepakZoneTocEntry> ctoc;
        std::string cerr;
        if (!readAepakIndex(corruptPath, ch, ctoc, cerr)) {
            r.errorDetail = "Index read failed: " + cerr;
            r.passed = false;
            suite.cases.push_back(r);
            return;
        }

        int loads = 0, evictions = 0;
        ChunkError waitErr;
        bool settledOk = false;
        {
            RealDiskAsyncStreamer streamer(corruptPath, ch, ctoc, StreamIoMode::WarmPread,
                                           128ULL * 1024ULL * 1024ULL, 1);
            streamer.requestZone(0, 0);
            settledOk = streamer.waitUntilSettled({0}, 0, loads, evictions, waitErr);

            r.loads = loads;
            r.verified = streamer.verifiedLoads();
            r.failures = streamer.loadFailures();
            r.resident = streamer.isResident(0) ? 1 : 0;
            r.countedBytes = streamer.currentResidentBytes();
            r.finalState = zoneResStateName(streamer.state(0));
            r.errorCode = chunkErrorCodeName(waitErr.code);
            r.errorDetail = waitErr.detail;
            r.errorPropagatedToWaiter = (!settledOk && waitErr.code != ChunkErrorCode::None);
            // Explicitly exercise safe teardown order on exit of scope!
        }

        r.passed = (!settledOk) &&
                   (r.resident == 0) &&
                   (r.countedBytes == 0) &&
                   (r.failures == 1) &&
                   (r.verified == 0) &&
                   (r.loads == 0) &&
                   (r.finalState == "failed") &&
                   (waitErr.code == expectedCode) &&
                   r.errorPropagatedToWaiter;
        suite.cases.push_back(r);
    };

    const uint64_t z0Off = toc[0].fileOffset;
    const uint64_t z0Len = toc[0].diskBytes;

    // Helper: copy prefix of valid .aepak into a scratch file
    auto copyPrefix = [&](const std::string& dstPath, uint64_t maxBytes) -> bool {
        std::ifstream in(validAepakPath, std::ios::binary);
        std::ofstream out(dstPath, std::ios::binary | std::ios::trunc);
        if (!in || !out) return false;
        std::vector<char> buf(65536);
        uint64_t rem = maxBytes;
        while (rem > 0 && in) {
            size_t chunk = static_cast<size_t>(std::min<uint64_t>(buf.size(), rem));
            in.read(buf.data(), static_cast<std::streamsize>(chunk));
            std::streamsize got = in.gcount();
            if (got <= 0) break;
            out.write(buf.data(), got);
            rem -= static_cast<uint64_t>(got);
        }
        return static_cast<bool>(out);
    };

    // Case 1: 8,192 B truncated .aepak (header + TOC intact, 0 payload bytes!)
    std::string p1 = (fs::path(scratchDir) / "corrupt_truncated_8192B.aepak").string();
    copyPrefix(p1, 8192);
    runCase("truncated_8192B", p1, ChunkErrorCode::ReadTruncatedEof);
    fs::remove(p1);

    // Case 2: 1-byte bitflip inside zone 0 payload (full zone 0 bytes present, checksum fails!)
    std::string p2 = (fs::path(scratchDir) / "corrupt_1B_bitflip_zone0.aepak").string();
    copyPrefix(p2, z0Off + z0Len);
    {
        std::fstream f(p2, std::ios::binary | std::ios::in | std::ios::out);
        f.seekg(static_cast<std::streamoff>(z0Off + 256));
        char b = 0;
        f.read(&b, 1);
        b ^= 0x01;
        f.seekp(static_cast<std::streamoff>(z0Off + 256));
        f.write(&b, 1);
    }
    runCase("bitflip_1B_zone0", p2, ChunkErrorCode::ChecksumMismatch);
    fs::remove(p2);

    // Case 3: Early EOF halfway through zone 0 payload (fileOffset + diskBytes / 2)
    std::string p3 = (fs::path(scratchDir) / "corrupt_early_eof_mid_zone0.aepak").string();
    copyPrefix(p3, z0Off + z0Len / 2);
    runCase("early_eof_mid_zone0", p3, ChunkErrorCode::ReadTruncatedEof);
    fs::remove(p3);

    // Case 4 (Bonus Gate 3 proof): Corrupt ZoneChunkHeader magic + recomputed valid FNV-1a TOC checksum
    // Proves Gate 3 (real binary payload decode) independently blocks resident publication even if checksum matches!
    std::string p4 = (fs::path(scratchDir) / "corrupt_decode_valid_csum.aepak").string();
    copyPrefix(p4, z0Off + z0Len);
    {
        std::fstream f(p4, std::ios::binary | std::ios::in | std::ios::out);
        std::vector<uint8_t> z0(static_cast<size_t>(z0Len));
        f.seekg(static_cast<std::streamoff>(z0Off));
        f.read(reinterpret_cast<char*>(z0.data()), static_cast<std::streamsize>(z0Len));
        std::memcpy(z0.data(), "BADMAGIC", 8);
        uint64_t newCsum = fnv1a64(z0.data(), z0.size());
        f.seekp(static_cast<std::streamoff>(z0Off));
        f.write(reinterpret_cast<const char*>(z0.data()), static_cast<std::streamsize>(z0Len));
        // Update TOC[0].payloadChecksum so Gate 1 & Gate 2 pass and Gate 3 catches it!
        AepakZoneTocEntry e0 = toc[0];
        e0.payloadChecksum = newCsum;
        f.seekp(static_cast<std::streamoff>(hdr.tocOffset));
        f.write(reinterpret_cast<const char*>(&e0), sizeof(e0));
    }
    runCase("corrupt_decode_gate3", p4, ChunkErrorCode::DecodeFailed);
    fs::remove(p4);

    suite.allPassed = !suite.cases.empty();
    for (const auto& c : suite.cases) {
        if (!c.passed) suite.allPassed = false;
    }
    return suite;
}

// --- P1-07 Pure Disk-Only Streaming Benchmark (ZERO world.allEntities, real decode + /proc/self/io + VmHWM!) ---

StreamingBenchReport runDiskOnlyStreamingBenchmark(const std::string& aepakPath,
                                                   const StreamingBenchConfig& cfg) {
    StreamingBenchReport rep;
    rep.modeName = streamIoModeName(cfg.mode);
    rep.simFrames = cfg.simFrames;
    rep.memoryBudgetMiB = cfg.memoryBudgetMiB;

    // Validate benchmark configuration before touching disk or dividing by (simFrames - 1).
    if (aepakPath.empty() ||
        cfg.workerThreads <= 0 ||
        cfg.maxCommitsPerFrame <= 0 ||
        cfg.simFrames < 1 ||
        cfg.tickPacingUs < 0 ||
        !std::isfinite(cfg.memoryBudgetMiB) || cfg.memoryBudgetMiB <= 0.0) {
        rep.passed = false;
        return rep;
    }

    AepakHeader hdr;
    std::vector<AepakZoneTocEntry> toc;
    std::string err;
    if (!readAepakIndex(aepakPath, hdr, toc, err, /*requireFullFileSize=*/true)) {
        rep.passed = false;
        return rep;
    }
    rep.totalZones = static_cast<int>(hdr.zoneCount);

    // Prepare Cold vs Warm OS page-cache state & verify with Linux mincore()
    const bool isCold = (cfg.mode == StreamIoMode::ColdPread || cfg.mode == StreamIoMode::ColdMmap);
#if !defined(_WIN32)
    {
        int prepFd = ::open(aepakPath.c_str(), O_RDONLY);
        if (prepFd < 0) {
            rep.passed = false;
            return rep;
        }
        if (isCold) dropPageCache(prepFd, hdr.totalFileBytes);
        else        warmPageCache(prepFd, hdr.totalFileBytes);
        if (cfg.verifyPageCacheResidency) {
            rep.pageCacheResidencyBeforePct = measurePageCacheResidencyPct(prepFd, hdr.totalFileBytes);
        }
        ::close(prepFd);
    }
#else
    (void)isCold;
#endif

    const int G = static_cast<int>(hdr.gridN);
    const float zoneSizeM = hdr.zoneSizeM;
    const float worldSpanM = static_cast<float>(G) * zoneSizeM;

    // Serpentine path covering all 100 zone centers (computed purely from header gridN & zoneSizeM!)
    std::vector<Vec2> waypoints;
    waypoints.reserve(hdr.zoneCount);
    for (int gz = 0; gz < G; ++gz) {
        for (int s = 0; s < G; ++s) {
            int gx = (gz % 2 == 0) ? s : (G - 1 - s);
            waypoints.push_back({(static_cast<float>(gx) + 0.5f) * zoneSizeM,
                                 (static_cast<float>(gz) + 0.5f) * zoneSizeM});
        }
    }

    // Snapshot /proc/self/io & /proc/self/status right before streaming begins!
    ProcIoSnap ioBefore = readProcSelfIo();
    ProcMemSnap memBefore = readProcSelfStatusMem();
    if (memBefore.valid) rep.procVmRssBeforeMiB = memBefore.vmRssMiB;

    uint64_t budgetBytes = static_cast<uint64_t>(cfg.memoryBudgetMiB * 1024.0 * 1024.0);

    std::vector<double> ioLats, decLats, totLats;
    std::vector<double> frameTimesMs;
    frameTimesMs.reserve(cfg.simFrames);

    std::vector<bool> visited(hdr.zoneCount, false);
    std::vector<uint32_t> localQueryEnts;
    localQueryEnts.reserve(256);

    uint16_t prevZoneId = 0;
    uint64_t simHash = 14695981039346656037ULL;
    bool fatalChunkFailure = false;

    auto tRunStart = std::chrono::steady_clock::now();

    {
        RealDiskAsyncStreamer streamer(aepakPath, hdr, toc, cfg.mode, budgetBytes, cfg.workerThreads);
        if (!streamer.isOpen()) {
            rep.passed = false;
            return rep;
        }

        // Pre-warm initial neighborhood (up to 2x2) around Zone 0
        std::vector<uint16_t> initZones;
        for (int dz = 0; dz <= 1 && dz < G; ++dz) {
            for (int dx = 0; dx <= 1 && dx < G; ++dx) {
                uint16_t zid = static_cast<uint16_t>(dz * G + dx);
                initZones.push_back(zid);
                streamer.requestZone(zid, 0);
            }
        }
        ChunkError initErr;
        if (!streamer.waitUntilSettled(initZones, 0, rep.totalChunkLoads, rep.totalChunkEvictions, initErr)) {
            rep.passed = false;
            return rep;
        }

        for (int f = 0; f < cfg.simFrames; ++f) {
            auto ft0 = std::chrono::steady_clock::now();

            float pathU = 0.0f;
            if (cfg.simFrames > 1 && waypoints.size() > 1u) {
                pathU = (static_cast<float>(f) / static_cast<float>(cfg.simFrames - 1)) *
                        static_cast<float>(waypoints.size() - 1u);
            }
            size_t w0 = static_cast<size_t>(std::floor(pathU));
            size_t w1 = std::min(waypoints.size() - 1u, w0 + 1u);
            float frac = pathU - static_cast<float>(w0);
            Vec2 pos{lerpf(waypoints[w0].x, waypoints[w1].x, frac),
                     lerpf(waypoints[w0].z, waypoints[w1].z, frac)};
            Vec2 vel{(waypoints[w1].x - waypoints[w0].x) * 0.40f,
                     (waypoints[w1].z - waypoints[w0].z) * 0.40f};

            int curGx = static_cast<int>(clampf(std::floor(pos.x / zoneSizeM), 0.0f, float(G - 1)));
            int curGz = static_cast<int>(clampf(std::floor(pos.z / zoneSizeM), 0.0f, float(G - 1)));
            uint16_t curZid = static_cast<uint16_t>(curGz * G + curGx);
            visited[curZid] = true;

            if (curZid != prevZoneId) {
                if (streamer.isResident(curZid)) {
                    ++rep.prefetchHits;
                } else {
                    ++rep.borderStalls;
                }
                prevZoneId = curZid;
            }

            // Predictive velocity-vector prefetch (3.5 s lookahead + 3x3 active ring)
            float predX = clampf(pos.x + vel.x * 3.5f, 0.0f, worldSpanM - 1.0f);
            float predZ = clampf(pos.z + vel.z * 3.5f, 0.0f, worldSpanM - 1.0f);
            int pGx = static_cast<int>(std::floor(predX / zoneSizeM));
            int pGz = static_cast<int>(std::floor(predZ / zoneSizeM));

            for (int dz = -1; dz <= 1; ++dz) {
                for (int dx = -1; dx <= 1; ++dx) {
                    int nx = curGx + dx, nz = curGz + dz;
                    if (nx >= 0 && nx < G && nz >= 0 && nz < G) {
                        streamer.requestZone(static_cast<uint16_t>(nz * G + nx), f);
                    }
                    int px2 = pGx + dx, pz2 = pGz + dz;
                    if (px2 >= 0 && px2 < G && pz2 >= 0 && pz2 < G) {
                        streamer.requestZone(static_cast<uint16_t>(pz2 * G + px2), f);
                    }
                }
            }

            // Bounded main-thread commit + hysteresis far-zone eviction
            streamer.commitStagedMainThread(f, cfg.maxCommitsPerFrame, rep.totalChunkLoads, rep.totalChunkEvictions);
            if ((f & 15) == 0) {
                streamer.evictFarZones(pos.x, pos.z, zoneSizeM * 3.60f, rep.totalChunkEvictions);
            }

            // P1-07 Real Border Wait: if current zone is NOT resident yet, wait until decoded & published!
            const DecodedZonePayload* curZone = streamer.getResidentZone(curZid);
            if (!curZone) {
                auto bw0 = std::chrono::steady_clock::now();
                streamer.requestZone(curZid, f);
                ChunkError bwErr;
                if (!streamer.waitUntilSettled({curZid}, f, rep.totalChunkLoads, rep.totalChunkEvictions, bwErr)) {
                    fatalChunkFailure = true;
                    break;
                }
                auto bw1 = std::chrono::steady_clock::now();
                double waitMs = std::chrono::duration<double, std::milli>(bw1 - bw0).count();
                rep.totalBorderWaitMs += waitMs;
                rep.maxBorderWaitMs = std::max(rep.maxBorderWaitMs, waitMs);
                curZone = streamer.getResidentZone(curZid);
                if (!curZone) {
                    fatalChunkFailure = true;
                    break;
                }
            }

            // --- P1-07 REAL DISK-DECODED CONSUMPTION (ZERO pre-built world.allEntities!) ---
            // 1) SpatialHash radius query over active decoded resident zone + its immediate decoded neighbors
            int nearbyTaggedEnts = 0;
            for (int dz = -1; dz <= 1; ++dz) {
                for (int dx = -1; dx <= 1; ++dx) {
                    int nx = curGx + dx, nz = curGz + dz;
                    if (nx < 0 || nx >= G || nz < 0 || nz >= G) continue;
                    // Only check neighbor if query circle (r=28m) can intersect that neighbor's bounds!
                    float zMinX = static_cast<float>(nx) * zoneSizeM;
                    float zMaxX = zMinX + zoneSizeM;
                    float zMinZ = static_cast<float>(nz) * zoneSizeM;
                    float zMaxZ = zMinZ + zoneSizeM;
                    float clX = clampf(pos.x, zMinX, zMaxX);
                    float clZ = clampf(pos.z, zMinZ, zMaxZ);
                    float ddx = pos.x - clX, ddz = pos.z - clZ;
                    if (ddx * ddx + ddz * ddz > 28.0f * 28.0f) continue;

                    uint16_t nzid = static_cast<uint16_t>(nz * G + nx);
                    const DecodedZonePayload* nzPtr = streamer.getResidentZone(nzid);
                    if (!nzPtr) {
                        // Ensure deterministic cross-border spatial query: wait if overlapping neighbor isn't ready
                        auto nbw0 = std::chrono::steady_clock::now();
                        streamer.requestZone(nzid, f);
                        ChunkError nbErr;
                        if (!streamer.waitUntilSettled({nzid}, f, rep.totalChunkLoads, rep.totalChunkEvictions, nbErr)) {
                            fatalChunkFailure = true;
                            break;
                        }
                        auto nbw1 = std::chrono::steady_clock::now();
                        double nbWaitMs = std::chrono::duration<double, std::milli>(nbw1 - nbw0).count();
                        rep.totalBorderWaitMs += nbWaitMs;
                        rep.maxBorderWaitMs = std::max(rep.maxBorderWaitMs, nbWaitMs);
                        nzPtr = streamer.getResidentZone(nzid);
                    }
                    if (!nzPtr) continue;
                    nzPtr->spatialHash.queryRadius(nzPtr->entities, pos.x, pos.z, 28.0f, localQueryEnts);
                    ++rep.totalSpatialQueriesFromDisk;
                    rep.totalEntitiesMatchedFromDisk += localQueryEnts.size();
                    for (uint32_t idx : localQueryEnts) {
                        auto k = nzPtr->entities[idx].kind;
                        if (k == EntityKind::SpawnMob || k == EntityKind::SpawnElite || k == EntityKind::SpawnApex) {
                            ++nearbyTaggedEnts;
                        }
                    }
                }
                if (fatalChunkFailure) break;
            }
            if (fatalChunkFailure) break;

            // 2) Terrain height lookup from disk-decoded 161x161 triangle mesh
            float groundY = curZone->sampleTerrainHeightWorld(pos.x, pos.z);

            // 3) Real BVH + OBB/AABB nearest obstacle collision query from disk-decoded colliders
            uint32_t nearestColEnt = 0;
            float colDist = curZone->queryNearestColliderDist2D(pos.x, pos.z, nearestColEnt);
            ++rep.totalColliderQueriesFromDisk;

            // 4) Real NavMesh polygon lookup (every 4 ticks to represent pathfinder sampling)
            int32_t navPoly = -1;
            if ((f & 3) == 0) {
                navPoly = curZone->findNavPolyAtWorld(pos.x, pos.z);
                ++rep.totalNavPolyQueriesFromDisk;
            }

            // Deterministic simulation hash folding ALL disk-decoded runtime outputs!
            int32_t qHeightMm = static_cast<int32_t>(std::llround(groundY * 1000.0f));
            int32_t qColMm = static_cast<int32_t>(std::llround(std::min(colDist, 999.0f) * 1000.0f));
            uint64_t words[3] = {
                (uint64_t(curZid) << 32) ^ (uint64_t(curZone->entities.size()) << 16) ^ uint64_t(curZone->archetype),
                (uint64_t(static_cast<uint32_t>(qHeightMm)) << 32) ^ uint64_t(static_cast<uint32_t>(qColMm)),
                (uint64_t(static_cast<uint32_t>(navPoly)) << 32) ^ (uint64_t(nearbyTaggedEnts) << 16) ^ uint64_t(nearestColEnt & 0xFFFFu)
            };
            simHash = fnv1a64(words, sizeof(words), simHash);

            auto ft1 = std::chrono::steady_clock::now();
            double fMs = std::chrono::duration<double, std::milli>(ft1 - ft0).count();
            frameTimesMs.push_back(fMs);
            if (fMs >= 1.0) ++rep.framesOver1ms;

            if (cfg.tickPacingUs > 0) {
                auto target = ft0 + std::chrono::microseconds(cfg.tickPacingUs);
                auto now = std::chrono::steady_clock::now();
                if (now < target) {
                    std::this_thread::sleep_until(target);
                }
            }
        }

        // Capture streamer stats BEFORE clean RAII shutdown (workers join -> munmap -> close(fd))
        rep.totalDiskBytesRead = streamer.totalDiskBytesRead();
        rep.totalWorkerIoSec = streamer.totalWorkerIoSec();
        rep.totalWorkerDecodeSec = streamer.totalWorkerDecodeSec();
        rep.checksumVerifiedLoads = streamer.verifiedLoads();
        rep.checksumFailures = streamer.loadFailures();
        rep.peakResidentBytes = streamer.peakResidentBytes();
        rep.budgetBytes = budgetBytes;
        rep.overBudgetPublishes = streamer.overBudgetPublishes();
        rep.budgetRejections = streamer.budgetRejections();
        rep.peakResidentMiB = streamer.peakResidentMiB();
        streamer.copyLatenciesMs(ioLats, decLats, totLats);
        // Safe explicit shutdown
        streamer.shutdown();
    }

    auto tRunEnd = std::chrono::steady_clock::now();
    rep.totalRunWallSec = std::chrono::duration<double>(tRunEnd - tRunStart).count();
    rep.effectiveSpeedupVs60Hz = (static_cast<double>(cfg.simFrames) / 60.0) / std::max(1e-6, rep.totalRunWallSec);

    // Snapshot /proc/self/io & /proc/self/status after run
    ProcIoSnap ioAfter = readProcSelfIo();
    ProcMemSnap memAfter = readProcSelfStatusMem();
    if (ioBefore.valid && ioAfter.valid) {
        rep.procIoReadBytesDelta = ioAfter.readBytes - ioBefore.readBytes;
        rep.procIoRcharDelta = ioAfter.rchar - ioBefore.rchar;
    }
    if (memAfter.valid) {
        rep.procVmRssAfterMiB = memAfter.vmRssMiB;
        rep.procVmHwmPeakMiB = memAfter.vmHwmMiB;
    }

    if (cfg.verifyPageCacheResidency) {
#if !defined(_WIN32)
        int postFd = ::open(aepakPath.c_str(), O_RDONLY);
        if (postFd >= 0) {
            rep.pageCacheResidencyAfterPct = measurePageCacheResidencyPct(postFd, hdr.totalFileBytes);
            ::close(postFd);
        }
#endif
    }

    rep.zonesVisited = static_cast<int>(std::count(visited.begin(), visited.end(), true));
    rep.frameHitchP50Ms = percentile(frameTimesMs, 0.50);
    rep.frameHitchP95Ms = percentile(frameTimesMs, 0.95);
    rep.frameHitchP99Ms = percentile(frameTimesMs, 0.99);
    rep.frameHitchMaxMs = percentile(frameTimesMs, 1.00);
    rep.passHitchUnder1ms = (rep.frameHitchMaxMs < 1.0 && rep.framesOver1ms == 0);

    rep.totalDiskMiBRead = static_cast<double>(rep.totalDiskBytesRead) / (1024.0 * 1024.0);
    rep.ioWallSec = rep.totalRunWallSec;
    rep.perWorkerReadBandwidthMBs = (rep.totalWorkerIoSec > 1e-6)
                                        ? (static_cast<double>(rep.totalDiskBytesRead) / 1e6 / rep.totalWorkerIoSec)
                                        : 0.0;
    rep.effectiveDiskBandwidthMBs = (rep.ioWallSec > 1e-6)
                                        ? (static_cast<double>(rep.totalDiskBytesRead) / 1e6 / rep.ioWallSec)
                                        : 0.0;

    rep.chunkIoReadP50Ms = percentile(ioLats, 0.50);
    rep.chunkIoReadP95Ms = percentile(ioLats, 0.95);
    rep.chunkIoReadP99Ms = percentile(ioLats, 0.99);
    rep.chunkDecodeP50Ms = percentile(decLats, 0.50);
    rep.chunkDecodeP95Ms = percentile(decLats, 0.95);
    rep.chunkDecodeP99Ms = percentile(decLats, 0.99);
    rep.chunkTotalP50Ms  = percentile(totLats, 0.50);
    rep.chunkTotalP95Ms  = percentile(totLats, 0.95);
    rep.chunkTotalP99Ms  = percentile(totLats, 0.99);

    int totalTransitions = rep.prefetchHits + rep.borderStalls;
    rep.prefetchHitRatePct = (totalTransitions > 0)
                                 ? (100.0 * static_cast<double>(rep.prefetchHits) / static_cast<double>(totalTransitions))
                                 : 100.0;
    rep.passMemoryBudget = (rep.overBudgetPublishes == 0ULL && rep.peakResidentBytes <= rep.budgetBytes);

    uint64_t payH = 14695981039346656037ULL;
    for (const auto& e : toc) payH = fnv1a64(&e.payloadChecksum, sizeof(e.payloadChecksum), payH);
    rep.payloadAggregateHash = hexU64(payH);
    rep.deterministicSimHash = hexU64(simHash);

    // Strict Zone A (Deterministic Integrity) vs Zone D (Wall-Clock Latency Telemetry) separation:
    rep.zoneAPassed = (!fatalChunkFailure) &&
                      (rep.zonesVisited == rep.totalZones) &&
                      rep.passMemoryBudget &&
                      (rep.overBudgetPublishes == 0ULL) &&
                      (rep.checksumFailures == 0) &&
                      (rep.totalSpatialQueriesFromDisk > 0) &&
                      (rep.totalColliderQueriesFromDisk > 0) &&
                      (rep.totalNavPolyQueriesFromDisk > 0);
    rep.zoneDPassed = rep.passHitchUnder1ms && (rep.prefetchHitRatePct >= 95.0);
    rep.passed      = rep.zoneAPassed && rep.zoneDPassed;

    return rep;
}

} // namespace ae::world
