// engine/modules/session/src/session.cpp — Promoted Fixed-Step Real-Time SessionV3 (0x/1x/2x/4x + lateMs amend).
#include "ae/session/session.hpp"
#include "sha256_internal.hpp"

#include <algorithm>
#include <chrono>
#include <cstring>
#include <limits>

#if defined(__APPLE__)
#include <pthread/qos.h>
#endif

namespace ae::session {

namespace {

using Clock = std::chrono::steady_clock;

Clock::time_point tpFromNs(int64_t ns) {
    return Clock::time_point(std::chrono::duration_cast<Clock::duration>(std::chrono::nanoseconds(ns)));
}

} // namespace

struct SessionV3::DigestHasher {
    detail::Sha256 stateChain;
    detail::Sha256 cmdResults;
    detail::Sha256 audioEvents;
    detail::Sha256 refPcm;
    uint64_t       finalStateHash = 0;
};

std::unique_ptr<SessionV3> SessionV3::open(SessionRequestV3 req) {
    return std::unique_ptr<SessionV3>(new SessionV3(std::move(req)));
}

SessionV3::SessionV3(SessionRequestV3 req)
    : req_(std::move(req)),
      hasher_(std::make_unique<DigestHasher>()),
      cmdResultsRing_(req_.cmdResultsRingCapacity),
      stepMsRing_(req_.statsRingCapacity),
      amendMsRing_(req_.statsRingCapacity),
      lateMsRing_(req_.statsRingCapacity) {
    if (!req_.plugin) throw SessionError("REQUEST_BAD", "SessionRequestV3.plugin is null");
    const int tickMsInt = std::max(1, static_cast<int>(req_.plugin->tickMs()));
    if (!req_.paced) {
        req_.lateMs = 0;
    } else {
        if (req_.lateMs < 0) req_.lateMs = std::max(1, tickMsInt / 2);
        if (req_.lateMs >= tickMsInt) {
            req_.lateMs = std::max(0, tickMsInt - 1);
        }
    }
    const auto initSpeedErr = ae::core::validateHostSpeedV3(req_.initialSpeed);
    if (!initSpeedErr.ok) {
        throw SessionError("REQUEST_BAD", "Invalid SessionRequestV3.initialSpeed: " + initSpeedErr.message);
    }
    speed_ = req_.initialSpeed;

    const size_t evReserve = std::clamp<size_t>(
        static_cast<size_t>(req_.plugin->api()->max_events_per_tick), 1u, 64u);
    constexpr size_t kAudioEventsReserve = 64u;
    const size_t pcmReserve = static_cast<size_t>(req_.plugin->samplesPerTick()) * 2u;

    queue_.reserve(evReserve);
    if (req_.keepSteps > 0u) {
        keptRing_.resize(req_.keepSteps);
        for (auto& slot : keptRing_) {
            slot.events.reserve(evReserve);
            slot.executedEvents.reserve(evReserve);
            slot.commandResults.reserve(evReserve);
            slot.audioEvents.reserve(kAudioEventsReserve);
            slot.audioPcm.reserve(pcmReserve);
        }
    }
    scratchCommit_.events.reserve(evReserve);
    scratchCommit_.executedEvents.reserve(evReserve);
    scratchCommit_.commandResults.reserve(evReserve);
    scratchCommit_.audioEvents.reserve(kAudioEventsReserve);
    scratchCommit_.audioPcm.reserve(pcmReserve);
    if (!req_.tapeStreamPath.empty()) {
        tapeStream_ = std::make_unique<StreamingTapeWriterV3>(req_.tapeStreamPath);
    }

    stepper_ = std::make_unique<StepperV3>(
        req_.plugin, req_.seed, req_.configBytes, req_.dataPackBytes, req_.resumeSave);
    hasher_->finalStateHash = stepper_->lastCommitted().state_hash_64;
    const uint64_t initTick = stepper_->lastCommitted().tick;
    initialTick_            = initTick;
    ticksCommitted_         = initTick;
    resumedFromSave_        = (req_.resumeSave != nullptr);
    finishedCommitted_      = (stepper_->lastCommitted().exec_state == AE_EXEC_FINISHED);
    req_.seed               = stepper_->seed();

    if (!req_.recordDir.empty()) {
        latestSave_ = stepper_->save();
        rec_ = std::make_unique<RecorderV3>(
            req_.recordDir, "live", *req_.plugin, latestSave_, hasher_->finalStateHash);
    }

    // Record initial host speed if not default 1/1
    if (speed_.speed_num != 1u || speed_.speed_den != 1u) {
        AeInputEventV3 sp{};
        sp.tick   = initTick;
        sp.source = kSourceHostControl;
        sp.action = kHostActionSpeed;
        sp.v[0]   = speed_.speed_num;
        sp.v[1]   = speed_.speed_den;
        appendTapeEventLocked(sp, nullptr, 0u);
        if (rec_) rec_->recordSpeedChange(initTick, speed_.speed_num, speed_.speed_den);
    }
}

SessionV3::~SessionV3() {
    stop();
}

void SessionV3::appendTapeEventLocked(const AeInputEventV3& ev, const uint8_t* payload, uint32_t payloadLen) {
    ++totalTapeEvents_;
    if (tapeStream_) {
        tapeStream_->appendEvent(ev, payload, payloadLen);
        return;
    }
    if (!req_.retainTapeInMemory ||
        tapeEvents_.size() >= req_.maxInMemoryTapeEvents ||
        payloadLen > req_.maxInMemoryTapePayloadBytes ||
        tapePayload_.size() > req_.maxInMemoryTapePayloadBytes - static_cast<size_t>(payloadLen)) {
        if (droppedInMemoryTapeEvents_ == 0u) {
            firstDroppedTapeEventIdx_ = totalTapeEvents_;
        }
        ++droppedInMemoryTapeEvents_;
        return;
    }
    AeInputEventV3 stored = ev;
    if (payload && payloadLen > 0u) {
        stored.payload_offset = static_cast<uint32_t>(tapePayload_.size());
        stored.payload_len    = payloadLen;
        tapePayload_.insert(tapePayload_.end(), payload, payload + payloadLen);
    } else {
        stored.payload_offset = 0u;
        stored.payload_len    = 0u;
    }
    tapeEvents_.push_back(stored);
}

void SessionV3::appendCmdResultLocked(const AeCommandResultV3& r) {
    cmdResultsRing_.push(r);
    ++totalCmdResults_;
    hasher_->cmdResults.update(&r, sizeof(r));
    if (r.status == AE_CMD_ACCEPTED) ++acceptedCmds_;
    else ++rejectedCmds_;
}

void SessionV3::start() {
    if (th_.joinable()) return;
    {
        std::lock_guard<std::mutex> g(m_);
        if (finishedCommitted_) {
            phase_ = Phase::Ended;
            cv_.notify_all();
            return;
        }
        phase_ = (speed_.speed_num == 0u) ? Phase::Paused : Phase::Running;
    }
    th_ = std::thread([this] { loop(); });
}

void SessionV3::stop() {
    {
        std::lock_guard<std::mutex> g(m_);
        stopping_ = true;
    }
    cv_.notify_all();
    if (th_.joinable()) {
        th_.join();
    } else if (rec_) {
        rec_->end("stopped");
        rec_.reset();
    }
}

bool SessionV3::wait(double ms) const {
    std::unique_lock<std::mutex> l(m_);
    return cv_.wait_for(l, std::chrono::duration<double, std::milli>(ms), [&] {
        return phase_ == Phase::Ended || phase_ == Phase::Stopped || phase_ == Phase::Failed;
    });
}

void SessionV3::setSpeed(uint32_t num, uint32_t den) {
    const auto spErr = ae::core::validateHostSpeedV3(num, den);
    if (!spErr.ok) throw SessionError("REQUEST_BAD", spErr.message);
    const AeHostSpeedV3 next = ae_host_speed_v3_make(num, den);
    {
        std::unique_lock<std::mutex> l(m_);
        // Serialize concurrent pause transitions and hot-reloads so speed publication shares one boundary.
        cv_.wait(l, [&] {
            return (!pauseTransitioning_ && !hotReloading_) || stopping_ || finishedCommitted_ ||
                   phase_ == Phase::Ended || phase_ == Phase::Stopped || phase_ == Phase::Failed;
        });
        if (stopping_ || finishedCommitted_ ||
            phase_ == Phase::Ended || phase_ == Phase::Stopped || phase_ == Phase::Failed) {
            return;
        }
        if (speed_.speed_num == next.speed_num && speed_.speed_den == next.speed_den) return;
        if (next.speed_num == 0u) {
            if (stepInProgress_) {
                // Signal the worker loop to exit any lateWindow wait without publishing speed_=0 yet,
                // blocking concurrent pushInput until the active step commits cleanly.
                pauseTransitioning_ = true;
                cv_.notify_all();
                cv_.wait(l, [&] {
                    return !stepInProgress_ || stopping_ || finishedCommitted_ ||
                           phase_ == Phase::Ended || phase_ == Phase::Stopped || phase_ == Phase::Failed;
                });
                pauseTransitioning_ = false;
                if (stopping_ || finishedCommitted_ ||
                    phase_ == Phase::Ended || phase_ == Phase::Stopped || phase_ == Phase::Failed) {
                    cv_.notify_all();
                    return;
                }
            }
            speed_ = next;
        } else {
            speed_ = next;
        }
        const uint64_t boundaryTick = ticksCommitted_ + (stepInProgress_ ? 1u : 0u);
        AeInputEventV3 sp{};
        sp.tick   = boundaryTick;
        sp.source = kSourceHostControl;
        sp.action = kHostActionSpeed;
        sp.v[0]   = next.speed_num;
        sp.v[1]   = next.speed_den;
        appendTapeEventLocked(sp, nullptr, 0u);
        if (rec_) rec_->recordSpeedChange(boundaryTick, next.speed_num, next.speed_den);
        if (phase_ == Phase::Running && next.speed_num == 0u) phase_ = Phase::Paused;
        else if (phase_ == Phase::Paused && next.speed_num > 0u) phase_ = Phase::Running;
    }
    cv_.notify_all();
}

AeHostSpeedV3 SessionV3::currentSpeed() const {
    std::lock_guard<std::mutex> g(m_);
    return speed_;
}

uint64_t SessionV3::pushInput(AeInputEventV3 ev, std::vector<uint8_t> payload) {
    const int64_t arrived = nowNs();
    std::unique_lock<std::mutex> l(m_);
    // Wait out any in-flight pause transition or hot-reload so paused commands never race an active step.
    cv_.wait(l, [&] {
        return (!pauseTransitioning_ && !hotReloading_) || stopping_ || finishedCommitted_ ||
               phase_ == Phase::Ended || phase_ == Phase::Stopped || phase_ == Phase::Failed;
    });
    if (finishedCommitted_ || phase_ == Phase::Ended || phase_ == Phase::Stopped || phase_ == Phase::Failed) {
        throw SessionError("SESSION_OVER",
                           std::string("Session already ended: ") +
                               (finishedCommitted_ ? "ended" : phaseName(phase_)));
    }
    const uint64_t ticket = ++nextTicket_;
    if (ev.command_id == 0u) ev.command_id = static_cast<uint32_t>(ticket);

    // If currently 0x PAUSED, apply/queue paused command deterministically right away at current tick boundary!
    if (speed_.speed_num == 0u) {
        ev.tick  = ticksCommitted_;
        ev.flags |= kFlagWhilePaused;
        const uint64_t prevHash = stepper_->lastCommitted().state_hash_64;
        AeCommandResultV3 res{};
        const bool appliedImmediate = stepper_->applyPausedCommand(
            ev,
            payload.empty() ? nullptr : payload.data(),
            static_cast<uint32_t>(payload.size()),
            res);
        appendTapeEventLocked(ev, payload.empty() ? nullptr : payload.data(),
                              static_cast<uint32_t>(payload.size()));
        if (appliedImmediate) {
            appendCmdResultLocked(res);
            hasher_->finalStateHash = stepper_->lastCommitted().state_hash_64;
        }
        if (inputFateRing_ != nullptr) {
            if (!appliedImmediate) {
                inputFateRing_->recordQueuedWhilePaused(ev.tick, ev, prevHash);
            } else {
                const uint64_t currHash = stepper_->lastCommitted().state_hash_64;
                const bool changed = (currHash != prevHash);
                inputFateRing_->recordPluginCommandOutcome(
                    ev.tick, ev, res, prevHash, currHash, 0u, 1u, changed,
                    changed ? kStateDiffBytesUnknown : 0u);
            }
        }
        ++pausedCommands_;
        if (rec_) {
            rec_->recordPausedCommand(ev.tick, ev,
                                      payload.empty() ? nullptr : payload.data(),
                                      static_cast<uint32_t>(payload.size()),
                                      res);
        }
        cv_.notify_all();
        return ticket;
    }

    queue_.push_back(WaitingInput{ticket, ev, std::move(payload), arrived});
    cv_.notify_all();
    return ticket;
}

size_t SessionV3::pendingInputCount() const {
    std::lock_guard<std::mutex> g(m_);
    return queue_.size() + (stepper_ ? stepper_->pendingPausedCount() : 0u);
}

void SessionV3::setInputFateTraceEnabled(bool enabled) {
    std::lock_guard<std::mutex> g(m_);
    if (enabled) {
        if (!ownedInputFateRing_) {
            ownedInputFateRing_ = std::make_unique<InputFateRing>();
        }
        inputFateRing_ = ownedInputFateRing_.get();
    } else {
        inputFateRing_ = nullptr;
        ownedInputFateRing_.reset();
    }
}

void SessionV3::setInputFateRing(InputFateRing* externalRing) {
    std::lock_guard<std::mutex> g(m_);
    ownedInputFateRing_.reset();
    inputFateRing_ = externalRing;
}

bool SessionV3::inputFateTraceEnabled() const {
    std::lock_guard<std::mutex> g(m_);
    return inputFateRing_ != nullptr;
}

const InputFateRing* SessionV3::inputFateRing() const {
    std::lock_guard<std::mutex> g(m_);
    return inputFateRing_;
}

WhyIgnoredReport SessionV3::queryWhyIgnored(const WhyIgnoredQuery& q) const {
    std::lock_guard<std::mutex> g(m_);
    if (inputFateRing_ != nullptr) {
        return inputFateRing_->queryWhyIgnored(q);
    }
    WhyIgnoredReport rep{};
    rep.query_tick    = q.has_tick ? q.tick : 0u;
    rep.query_command = q.has_command_id ? q.command_id : 0u;
    return rep;
}

Phase SessionV3::phase() const {
    std::lock_guard<std::mutex> g(m_);
    return phase_;
}

std::string SessionV3::failureReason() const {
    std::lock_guard<std::mutex> g(m_);
    return failure_;
}

SessionStatsV3 SessionV3::stats() const {
    std::lock_guard<std::mutex> g(m_);
    SessionStatsV3 out;
    out.stepMs                    = stepMsRing_.snapshot();
    out.amendMs                   = amendMsRing_.snapshot();
    out.lateMs                    = lateMsRing_.snapshot();
    out.slips                     = slips_;
    out.amendedFrames             = amendedFrames_;
    out.ticksCommitted            = ticksCommitted_;
    out.pausedCommands            = pausedCommands_;
    out.totalStepSamples          = stepMsRing_.totalCount();
    out.totalAmendSamples         = amendMsRing_.totalCount();
    out.totalLateSamples          = lateMsRing_.totalCount();
    out.totalCommandResults       = totalCmdResults_;
    out.totalTapeEvents           = totalTapeEvents_;
    out.droppedInMemoryTapeEvents = droppedInMemoryTapeEvents_;
    return out;
}

size_t SessionV3::queueMemoryBytesLocked() const noexcept {
    size_t total = queue_.capacity() * sizeof(WaitingInput);
    for (const auto& w : queue_) {
        total += w.payload.capacity();
    }
    return total;
}

SessionMemoryUsageV3 SessionV3::memoryUsage() const {
    std::lock_guard<std::mutex> g(m_);
    SessionMemoryUsageV3 u;
    u.keptRingBytes = keptRing_.capacity() * sizeof(CommittedStepV3);
    for (size_t i = 0; i < keptCount_; ++i) {
        const auto& k = keptRing_[i];
        u.keptRingBytes += k.events.capacity() * sizeof(AeInputEventV3) +
                           k.executedEvents.capacity() * sizeof(AeInputEventV3) +
                           k.payload.capacity() +
                           k.commandResults.capacity() * sizeof(AeCommandResultV3) +
                           k.audioEvents.capacity() * sizeof(AeAudioEventV3) +
                           k.audioPcm.capacity() * sizeof(float);
    }
    u.statsRingBytes = stepMsRing_.allocatedBytes() + amendMsRing_.allocatedBytes() + lateMsRing_.allocatedBytes();
    u.cmdResultsRingBytes = cmdResultsRing_.allocatedBytes();
    u.tapeBufferBytes = tapeStream_
        ? tapeStream_->bufferAllocatedBytes()
        : (tapeEvents_.capacity() * sizeof(AeInputEventV3) + tapePayload_.capacity());
    u.queueBytes = queueMemoryBytesLocked();
    return u;
}

size_t SessionV3::allocated_bytes() const noexcept {
    try {
        std::lock_guard<std::mutex> g(m_);
        size_t total = keptRing_.capacity() * sizeof(CommittedStepV3);
        for (size_t i = 0; i < keptCount_; ++i) {
            const auto& k = keptRing_[i];
            total += k.events.capacity() * sizeof(AeInputEventV3) +
                     k.executedEvents.capacity() * sizeof(AeInputEventV3) +
                     k.payload.capacity() +
                     k.commandResults.capacity() * sizeof(AeCommandResultV3) +
                     k.audioEvents.capacity() * sizeof(AeAudioEventV3) +
                     k.audioPcm.capacity() * sizeof(float);
        }
        total += stepMsRing_.allocatedBytes() + amendMsRing_.allocatedBytes() + lateMsRing_.allocatedBytes();
        total += cmdResultsRing_.allocatedBytes();
        total += tapeStream_
            ? tapeStream_->bufferAllocatedBytes()
            : (tapeEvents_.capacity() * sizeof(AeInputEventV3) + tapePayload_.capacity());
        total += queueMemoryBytesLocked();
        if (stepper_) total += stepper_->allocated_bytes();
        return total;
    } catch (...) {
        return 0u;
    }
}

SessionDigestV3 SessionV3::digest() const {
    std::lock_guard<std::mutex> g(m_);
    SessionDigestV3 d;
    d.ticksCommitted       = ticksCommitted_;
    d.amendedFrames        = amendedFrames_;
    d.finalStateHash       = hasher_->finalStateHash;
    d.finished             = (phase_ == Phase::Ended);
    d.stateChainSha256     = hasher_->stateChain.hexDigest();
    d.commandResultsSha256 = hasher_->cmdResults.hexDigest();
    d.audioEventsSha256    = hasher_->audioEvents.hexDigest();
    d.referencePcmSha256   = hasher_->refPcm.hexDigest();
    d.totalCommandResults  = totalCmdResults_;
    d.acceptedCommands     = acceptedCmds_;
    d.rejectedCommands     = rejectedCmds_;
    return d;
}

std::vector<CommittedStepV3> SessionV3::committed(uint64_t afterTick) const {
    std::lock_guard<std::mutex> g(m_);
    std::vector<CommittedStepV3> out;
    if (keptCount_ == 0u || keptRing_.empty()) return out;
    const size_t cap = keptRing_.size();
    const size_t start = (keptCount_ < cap) ? 0u : keptWritePos_;
    for (size_t i = 0; i < keptCount_; ++i) {
        const auto& step = keptRing_[(start + i) % cap];
        if (step.tick >= afterTick) out.push_back(step);
    }
    return out;
}

std::vector<AeCommandResultV3> SessionV3::allCommandResults() const {
    std::lock_guard<std::mutex> g(m_);
    return cmdResultsRing_.snapshot();
}

TapeV3 SessionV3::buildTape() const {
    std::lock_guard<std::mutex> g(m_);
    if (tapeStream_) {
        throw SessionError("TAPE_STREAMING",
                           "SessionV3 is streaming tape directly to disk; use writeTape(path) instead of buildTape()");
    }
    if (resumedFromSave_ && initialTick_ > 0u) {
        throw SessionError("TAPE_INCOMPLETE",
                           "Cannot export complete standalone tape from resumed session starting at tick " +
                               std::to_string(initialTick_) + " without prior input history");
    }
    if (!req_.retainTapeInMemory || droppedInMemoryTapeEvents_ > 0u) {
        throw SessionError("TAPE_INCOMPLETE",
                           "Cannot export complete tape: in-memory retention disabled or dropped " +
                               std::to_string(droppedInMemoryTapeEvents_) + " events (first lost event #" +
                               std::to_string(firstDroppedTapeEventIdx_) + ")");
    }
    constexpr uint64_t kMaxU32 = static_cast<uint64_t>(std::numeric_limits<uint32_t>::max());
    if (ticksCommitted_ > kMaxU32 || tapeEvents_.size() > kMaxU32 || tapePayload_.size() > kMaxU32) {
        throw SessionError("TAPE_OVERFLOW", "Tape tick/event/payload counts exceed uint32 wire limits");
    }
    TapeV3 t;
    std::memcpy(t.header.magic, AE_INPUT_TAPE_V3_MAGIC, 8);
    t.header.version           = AE_INPUT_TAPE_V3_VERSION;
    t.header.tick_hz           = req_.plugin->tickHz();
    t.header.seed              = stepper_->seed();
    t.header.layout_hash       = ae_abi_v3_compute_layout_hash();
    t.header.config_xxh3_64    = stepper_->configHash();
    t.header.data_pack_xxh3_64 = stepper_->dataPackHash();
    t.header.tick_count        = static_cast<uint32_t>(ticksCommitted_);
    t.header.event_count       = static_cast<uint32_t>(tapeEvents_.size());
    t.header.payload_bytes     = static_cast<uint32_t>(tapePayload_.size());
    t.header.speed_num         = req_.initialSpeed.speed_num;
    t.header.speed_den         = req_.initialSpeed.speed_den;
    const std::string gid      = req_.plugin->gameId();
    std::memset(t.header.game_id, 0, sizeof(t.header.game_id));
    std::memcpy(t.header.game_id, gid.data(), gid.size());
    t.events        = tapeEvents_;
    t.payload_bytes = tapePayload_;
    return t;
}

void SessionV3::writeTape(const std::string& path) const {
    std::lock_guard<std::mutex> g(m_);
    if (resumedFromSave_ && initialTick_ > 0u) {
        throw SessionError("TAPE_INCOMPLETE",
                           "Cannot export complete standalone tape from resumed session starting at tick " +
                               std::to_string(initialTick_) + " without prior input history");
    }
    constexpr uint64_t kMaxU32 = static_cast<uint64_t>(std::numeric_limits<uint32_t>::max());
    if (ticksCommitted_ > kMaxU32) {
        throw SessionError("TAPE_OVERFLOW", "Tape tick_count exceeds uint32 wire limit");
    }
    const std::string gid = req_.plugin->gameId();
    if (tapeStream_) {
        if (tapeStream_->eventCount() > kMaxU32 || tapeStream_->payloadBytes() > kMaxU32) {
            throw SessionError("TAPE_OVERFLOW", "Streaming tape counts exceed uint32 wire limits");
        }
        AeInputTapeHeaderV3 hdr{};
        std::memcpy(hdr.magic, AE_INPUT_TAPE_V3_MAGIC, 8);
        hdr.version           = AE_INPUT_TAPE_V3_VERSION;
        hdr.tick_hz           = req_.plugin->tickHz();
        hdr.seed              = stepper_->seed();
        hdr.layout_hash       = ae_abi_v3_compute_layout_hash();
        hdr.config_xxh3_64    = stepper_->configHash();
        hdr.data_pack_xxh3_64 = stepper_->dataPackHash();
        hdr.tick_count        = static_cast<uint32_t>(ticksCommitted_);
        hdr.event_count       = static_cast<uint32_t>(tapeStream_->eventCount());
        hdr.payload_bytes     = static_cast<uint32_t>(tapeStream_->payloadBytes());
        hdr.speed_num         = req_.initialSpeed.speed_num;
        hdr.speed_den         = req_.initialSpeed.speed_den;
        std::memset(hdr.game_id, 0, sizeof(hdr.game_id));
        std::memcpy(hdr.game_id, gid.data(), gid.size());
        tapeStream_->writeTo(hdr, path);
        return;
    }
    if (!req_.retainTapeInMemory || droppedInMemoryTapeEvents_ > 0u) {
        throw SessionError("TAPE_INCOMPLETE",
                           "Cannot export complete tape: in-memory retention disabled or dropped " +
                               std::to_string(droppedInMemoryTapeEvents_) + " events (first lost event #" +
                               std::to_string(firstDroppedTapeEventIdx_) + ")");
    }
    if (tapeEvents_.size() > kMaxU32 || tapePayload_.size() > kMaxU32) {
        throw SessionError("TAPE_OVERFLOW", "Tape event/payload counts exceed uint32 wire limits");
    }
    TapeV3 t;
    std::memcpy(t.header.magic, AE_INPUT_TAPE_V3_MAGIC, 8);
    t.header.version           = AE_INPUT_TAPE_V3_VERSION;
    t.header.tick_hz           = req_.plugin->tickHz();
    t.header.seed              = stepper_->seed();
    t.header.layout_hash       = ae_abi_v3_compute_layout_hash();
    t.header.config_xxh3_64    = stepper_->configHash();
    t.header.data_pack_xxh3_64 = stepper_->dataPackHash();
    t.header.tick_count        = static_cast<uint32_t>(ticksCommitted_);
    t.header.event_count       = static_cast<uint32_t>(tapeEvents_.size());
    t.header.payload_bytes     = static_cast<uint32_t>(tapePayload_.size());
    t.header.speed_num         = req_.initialSpeed.speed_num;
    t.header.speed_den         = req_.initialSpeed.speed_den;
    std::memset(t.header.game_id, 0, sizeof(t.header.game_id));
    std::memcpy(t.header.game_id, gid.data(), gid.size());
    t.events        = tapeEvents_;
    t.payload_bytes = tapePayload_;
    t.write(path);
}

uint64_t SessionV3::baseTick() const {
    std::lock_guard<std::mutex> g(m_);
    return initialTick_;
}

uint64_t SessionV3::advancedTicks() const {
    std::lock_guard<std::mutex> g(m_);
    return (ticksCommitted_ >= initialTick_) ? (ticksCommitted_ - initialTick_) : 0u;
}

TapeV3 SessionV3::buildWalTail() const {
    std::unique_lock<std::mutex> g(m_);
    ++quiesceWaiters_;
    struct QuiesceGuard {
        const SessionV3* self;
        ~QuiesceGuard() {
            --self->quiesceWaiters_;
            self->cv_.notify_all();
        }
    } qg{this};
    cv_.wait(g, [&] {
        return !stepInProgress_ ||
               phase_ == Phase::Ended || phase_ == Phase::Stopped || phase_ == Phase::Failed;
    });
    if (tapeStream_) {
        throw SessionError("TAPE_STREAMING",
                           "SessionV3 is streaming tape directly to disk; use writeWalTail(path) instead of buildWalTail()");
    }
    if (!req_.retainTapeInMemory || droppedInMemoryTapeEvents_ > 0u) {
        throw SessionError("TAPE_INCOMPLETE",
                           "Cannot export complete WAL tail tape: in-memory retention disabled or dropped " +
                               std::to_string(droppedInMemoryTapeEvents_) + " events (first lost event #" +
                               std::to_string(firstDroppedTapeEventIdx_) + ")");
    }
    if (ticksCommitted_ < initialTick_) {
        throw SessionError("TAPE_DAMAGED", "Committed tick precedes initial base tick");
    }
    const uint64_t deltaTicks = ticksCommitted_ - initialTick_;
    constexpr uint64_t kMaxU32 = static_cast<uint64_t>(std::numeric_limits<uint32_t>::max());
    if (initialTick_ > kMaxU32 || deltaTicks > kMaxU32 ||
        tapeEvents_.size() > kMaxU32 || tapePayload_.size() > kMaxU32) {
        throw SessionError("TAPE_OVERFLOW", "WAL tail tape base_tick/tick/event/payload counts exceed uint32 wire limits");
    }
    TapeV3 t;
    std::memcpy(t.header.magic, AE_INPUT_TAPE_V3_MAGIC, 8);
    t.header.version           = AE_INPUT_TAPE_V3_VERSION;
    t.header.tick_hz           = req_.plugin->tickHz();
    t.header.seed              = stepper_->seed();
    t.header.layout_hash       = ae_abi_v3_compute_layout_hash();
    t.header.config_xxh3_64    = stepper_->configHash();
    t.header.data_pack_xxh3_64 = stepper_->dataPackHash();
    t.header.tick_count        = static_cast<uint32_t>(deltaTicks);
    t.header.payload_bytes     = static_cast<uint32_t>(tapePayload_.size());
    t.header.speed_num         = req_.initialSpeed.speed_num;
    t.header.speed_den         = req_.initialSpeed.speed_den;
    t.header._pad0             = static_cast<uint32_t>(initialTick_);
    const std::string gid      = req_.plugin->gameId();
    std::memset(t.header.game_id, 0, sizeof(t.header.game_id));
    std::memcpy(t.header.game_id, gid.data(), gid.size());
    t.events.reserve(tapeEvents_.size());
    for (const auto& srcEv : tapeEvents_) {
        if (srcEv.tick < initialTick_) {
            throw SessionError("TAPE_DAMAGED", "Recorded WAL tail event tick precedes session base_tick");
        }
        if (srcEv.tick > ticksCommitted_) {
            continue;
        }
        AeInputEventV3 relEv = srcEv;
        relEv.tick           = srcEv.tick - initialTick_;
        t.events.push_back(relEv);
    }
    t.header.event_count = static_cast<uint32_t>(t.events.size());
    t.payload_bytes = tapePayload_;
    return t;
}

void SessionV3::writeWalTail(const std::string& path) const {
    std::unique_lock<std::mutex> g(m_);
    ++quiesceWaiters_;
    struct QuiesceGuard {
        const SessionV3* self;
        ~QuiesceGuard() {
            --self->quiesceWaiters_;
            self->cv_.notify_all();
        }
    } qg{this};
    cv_.wait(g, [&] {
        return !stepInProgress_ ||
               phase_ == Phase::Ended || phase_ == Phase::Stopped || phase_ == Phase::Failed;
    });
    if (ticksCommitted_ < initialTick_) {
        throw SessionError("TAPE_DAMAGED", "Committed tick precedes initial base tick");
    }
    const uint64_t deltaTicks  = ticksCommitted_ - initialTick_;
    constexpr uint64_t kMaxU32 = static_cast<uint64_t>(std::numeric_limits<uint32_t>::max());
    if (initialTick_ > kMaxU32 || deltaTicks > kMaxU32) {
        throw SessionError("TAPE_OVERFLOW", "WAL tail tape base_tick or tick_count exceeds uint32 wire limit");
    }
    const std::string gid = req_.plugin->gameId();
    if (tapeStream_) {
        if (tapeStream_->eventCount() > kMaxU32 || tapeStream_->payloadBytes() > kMaxU32) {
            throw SessionError("TAPE_OVERFLOW", "Streaming WAL tail tape counts exceed uint32 wire limits");
        }
        AeInputTapeHeaderV3 hdr{};
        std::memcpy(hdr.magic, AE_INPUT_TAPE_V3_MAGIC, 8);
        hdr.version           = AE_INPUT_TAPE_V3_VERSION;
        hdr.tick_hz           = req_.plugin->tickHz();
        hdr.seed              = stepper_->seed();
        hdr.layout_hash       = ae_abi_v3_compute_layout_hash();
        hdr.config_xxh3_64    = stepper_->configHash();
        hdr.data_pack_xxh3_64 = stepper_->dataPackHash();
        hdr.tick_count        = static_cast<uint32_t>(deltaTicks);
        hdr.event_count       = static_cast<uint32_t>(tapeStream_->eventCount());
        hdr.payload_bytes     = static_cast<uint32_t>(tapeStream_->payloadBytes());
        hdr.speed_num         = req_.initialSpeed.speed_num;
        hdr.speed_den         = req_.initialSpeed.speed_den;
        hdr._pad0             = static_cast<uint32_t>(initialTick_);
        std::memset(hdr.game_id, 0, sizeof(hdr.game_id));
        std::memcpy(hdr.game_id, gid.data(), gid.size());
        tapeStream_->writeTailTo(hdr, initialTick_, path);
        return;
    }
    if (!req_.retainTapeInMemory || droppedInMemoryTapeEvents_ > 0u) {
        throw SessionError("TAPE_INCOMPLETE",
                           "Cannot export complete WAL tail tape: in-memory retention disabled or dropped " +
                               std::to_string(droppedInMemoryTapeEvents_) + " events (first lost event #" +
                               std::to_string(firstDroppedTapeEventIdx_) + ")");
    }
    if (tapeEvents_.size() > kMaxU32 || tapePayload_.size() > kMaxU32) {
        throw SessionError("TAPE_OVERFLOW", "WAL tail tape event/payload counts exceed uint32 wire limits");
    }
    TapeV3 t;
    std::memcpy(t.header.magic, AE_INPUT_TAPE_V3_MAGIC, 8);
    t.header.version           = AE_INPUT_TAPE_V3_VERSION;
    t.header.tick_hz           = req_.plugin->tickHz();
    t.header.seed              = stepper_->seed();
    t.header.layout_hash       = ae_abi_v3_compute_layout_hash();
    t.header.config_xxh3_64    = stepper_->configHash();
    t.header.data_pack_xxh3_64 = stepper_->dataPackHash();
    t.header.tick_count        = static_cast<uint32_t>(deltaTicks);
    t.header.payload_bytes     = static_cast<uint32_t>(tapePayload_.size());
    t.header.speed_num         = req_.initialSpeed.speed_num;
    t.header.speed_den         = req_.initialSpeed.speed_den;
    t.header._pad0             = static_cast<uint32_t>(initialTick_);
    std::memset(t.header.game_id, 0, sizeof(t.header.game_id));
    std::memcpy(t.header.game_id, gid.data(), gid.size());
    t.events.reserve(tapeEvents_.size());
    for (const auto& srcEv : tapeEvents_) {
        if (srcEv.tick < initialTick_) {
            throw SessionError("TAPE_DAMAGED", "Recorded WAL tail event tick precedes session base_tick");
        }
        if (srcEv.tick > ticksCommitted_) {
            continue;
        }
        AeInputEventV3 relEv = srcEv;
        relEv.tick           = srcEv.tick - initialTick_;
        t.events.push_back(relEv);
    }
    t.header.event_count = static_cast<uint32_t>(t.events.size());
    t.payload_bytes = tapePayload_;
    t.write(path);
}

void SessionV3::save(const std::string& path) const {
    if (stepper_) {
        stepper_->saveFromSnapshot().write(path);
        return;
    }
    SaveV3 s;
    {
        std::lock_guard<std::mutex> g(m_);
        s = latestSave_;
    }
    s.write(path);
}

HostCheckpointV3 SessionV3::buildHostCheckpoint() const {
    std::unique_lock<std::mutex> l(m_);
    // Quiesce the worker at the next step boundary so unpaced loops cannot starve checkpointing,
    // and never wake early on stopping_ while the worker is still mutating baseSlot_ in place.
    ++quiesceWaiters_;
    struct QuiesceGuard {
        const SessionV3* self;
        ~QuiesceGuard() {
            --self->quiesceWaiters_;
            self->cv_.notify_all();
        }
    } qg{this};
    cv_.wait(l, [&] {
        return !stepInProgress_ ||
               phase_ == Phase::Ended || phase_ == Phase::Stopped || phase_ == Phase::Failed;
    });
    if (stepper_) {
        return stepper_->saveHostCheckpoint();
    }
    HostCheckpointV3 cp;
    cp.save = latestSave_;
    return cp;
}

void SessionV3::saveHostCheckpoint(const std::string& lss2Path, const std::string& companionPath) const {
    buildHostCheckpoint().write(lss2Path, companionPath);
}

HotReloadResultV3 SessionV3::hotReload(const std::string& newLibraryPath) {
    std::unique_lock<std::mutex> l(m_);
    cv_.wait(l, [&] {
        return (!hotReloading_ && !pauseTransitioning_) || stopping_ ||
               phase_ == Phase::Ended || phase_ == Phase::Stopped || phase_ == Phase::Failed;
    });
    if (!stepper_) {
        HotReloadResultV3 r{};
        r.error_message = "SessionV3 has no active stepper";
        return r;
    }
    hotReloading_ = true;
    struct HotReloadReset {
        bool& flag;
        std::condition_variable& cv;
        ~HotReloadReset() {
            flag = false;
            cv.notify_all();
        }
    } guard{hotReloading_, cv_};

    // Wake any paced wait or late-input amend window and wait until any in-flight step commits.
    cv_.notify_all();
    cv_.wait(l, [&] {
        return !stepInProgress_ ||
               phase_ == Phase::Ended || phase_ == Phase::Stopped || phase_ == Phase::Failed;
    });
    const HotReloadResultV3 r = stepper_->hotReload(newLibraryPath);
    if (r.ok && hasher_) {
        hasher_->finalStateHash = stepper_->lastCommitted().state_hash_64;
    }
    return r;
}

int SessionV3::buildFrame(double alpha, const AeFrameRecorderV3* rec, void* recCtx,
                          uint64_t* outGeneration) const {
    if (!stepper_ || !rec) return AE_V3_ERR_INVALID_ARG;
    return stepper_->buildFrame(alpha, rec, recCtx, outGeneration);
}

uint64_t SessionV3::committedSnapshotGeneration() const noexcept {
    return stepper_ ? stepper_->committedSnapshotGeneration() : 0u;
}

std::shared_ptr<const CommittedFrameSnapshotV3> SessionV3::acquireCommittedSnapshot() const noexcept {
    return stepper_ ? stepper_->acquireCommittedSnapshot() : nullptr;
}

uint32_t SessionV3::finalizeCommittedStep() {
    CommittedStepV3& c = scratchCommit_;
    const uint32_t committedExecState = c.summary.exec_state;
    if (rec_) {
        rec_->recordStep(c);
        const uint32_t keepEvery = std::max<uint32_t>(1u, req_.plugin->tickHz());
        if ((c.tick + 1u) % keepEvery == 0u) {
            SaveV3 sv = stepper_->save();
            rec_->keepSave(sv);
        }
    }

    std::lock_guard<std::mutex> g(m_);
    // Append final combined tick events (from begin + any amend) into .aei3 tape in exact order
    for (const auto& ev : c.events) {
        const uint8_t* pl = (ev.payload_len > 0u && ev.payload_offset + ev.payload_len <= c.payload.size())
            ? (c.payload.data() + ev.payload_offset) : nullptr;
        AeInputEventV3 te = ev;
        te.tick = c.tick;
        appendTapeEventLocked(te, pl, ev.payload_len);
    }
    const uint64_t prevHash = hasher_->finalStateHash;
    hasher_->stateChain.update(&c.summary, sizeof(c.summary));
    hasher_->finalStateHash = c.summary.state_hash_64;
    if (inputFateRing_ != nullptr && !c.commandResults.empty()) {
        const bool changed = (c.summary.state_hash_64 != prevHash);
        const auto& execBatch = !c.executedEvents.empty() ? c.executedEvents : c.events;
        for (size_t i = 0u; i < c.commandResults.size(); ++i) {
            const auto& cr = c.commandResults[i];
            AeInputEventV3 matchedEv{};
            matchedEv.tick       = c.tick;
            matchedEv.command_id = cr.command_id;
            bool found = false;
            for (const auto& ev : execBatch) {
                if (ev.command_id == cr.command_id) {
                    matchedEv = ev;
                    found = true;
                    break;
                }
            }
            if (!found && i < execBatch.size()) {
                matchedEv = execBatch[i];
            }
            inputFateRing_->recordPluginCommandOutcome(
                c.tick, matchedEv, cr, prevHash, c.summary.state_hash_64,
                c.speed.speed_num, c.speed.speed_den, changed,
                changed ? kStateDiffBytesUnknown : 0u);
        }
    }
    for (const auto& cr : c.commandResults) appendCmdResultLocked(cr);
    if (!c.audioEvents.empty()) {
        hasher_->audioEvents.update(c.audioEvents.data(), c.audioEvents.size() * sizeof(AeAudioEventV3));
    }
    if (!c.audioPcm.empty()) {
        hasher_->refPcm.update(c.audioPcm.data(), c.audioPcm.size() * sizeof(float));
    }

    ticksCommitted_ = c.tick + 1u;
    amendedFrames_  = stepper_->amendedFrames();
    if (committedExecState == AE_EXEC_FINISHED) {
        finishedCommitted_ = true;
    }
    stepInProgress_ = false;
    if (!keptRing_.empty()) {
        std::swap(keptRing_[keptWritePos_], scratchCommit_);
        keptWritePos_ = (keptWritePos_ + 1u) % keptRing_.size();
        if (keptCount_ < keptRing_.size()) ++keptCount_;
    }
    cv_.notify_all();
    return committedExecState;
}

uint32_t SessionV3::commitOpenStep() {
    stepper_->commitInto(scratchCommit_);
    return finalizeCommittedStep();
}

void SessionV3::finish(Phase p, std::string failMsg) {
    if (rec_) {
        const std::string bad = rec_->end(phaseName(p), failMsg);
        rec_.reset();
        if (!bad.empty() && failMsg.empty()) {
            p = Phase::Failed;
            failMsg = "WRITE_FAILED: " + bad;
        }
    }
    {
        std::lock_guard<std::mutex> g(m_);
        pauseTransitioning_ = false;
        phase_   = p;
        failure_ = std::move(failMsg);
    }
    cv_.notify_all();
}

void SessionV3::loop() {
#if defined(__APPLE__)
    pthread_set_qos_class_self_np(QOS_CLASS_USER_INTERACTIVE, 0);
#endif
    const int64_t baseTickNs = req_.plugin->tickNs();
    int64_t edge = nowNs();
    uint64_t stepsRun = 0;

    try {
        const size_t evReserve = std::clamp<size_t>(
            static_cast<size_t>(req_.plugin->api()->max_events_per_tick), 1u, 64u);
        std::vector<WaitingInput>   got;
        std::vector<AeInputEventV3> batchEvs;
        std::vector<uint8_t>        batchPl;
        std::vector<WaitingInput>   lateGot;
        std::vector<AeInputEventV3> moreEvs;
        std::vector<uint8_t>        morePl;
        got.reserve(evReserve);
        batchEvs.reserve(evReserve);
        lateGot.reserve(evReserve);
        moreEvs.reserve(evReserve);

        while (true) {
            got.clear();
            AeHostSpeedV3 curSpeed{};
            uint64_t stepTick = 0u;
            int64_t wallStepNs = baseTickNs;
            int64_t lateWindowNs = static_cast<int64_t>(req_.lateMs) * 1000000LL;

            {
                std::unique_lock<std::mutex> l(m_);
                // Wait while 0x PAUSED, pause transition, hot-reload, or checkpoint/WAL quiesce is settling
                while ((speed_.speed_num == 0u || pauseTransitioning_ || hotReloading_ || quiesceWaiters_ > 0u) && !stopping_) {
                    if (speed_.speed_num == 0u || pauseTransitioning_) {
                        phase_ = Phase::Paused;
                    }
                    cv_.notify_all();
                    cv_.wait(l, [&] {
                        return (speed_.speed_num > 0u && !pauseTransitioning_ && !hotReloading_ && quiesceWaiters_ == 0u) || stopping_;
                    });
                }
                if (stopping_) break;
                phase_ = Phase::Running;
                curSpeed = speed_;
                wallStepNs = std::max<int64_t>(
                    500000LL,
                    (baseTickNs * static_cast<int64_t>(curSpeed.speed_den)) /
                        static_cast<int64_t>(curSpeed.speed_num));
                lateWindowNs = std::min<int64_t>(lateWindowNs, wallStepNs / 2);

                if (req_.paced) {
                    cv_.wait_until(l, tpFromNs(edge), [&] {
                        return stopping_ || speed_.speed_num == 0u || pauseTransitioning_ || hotReloading_;
                    });
                    if (stopping_) break;
                    if (speed_.speed_num == 0u || pauseTransitioning_ || hotReloading_) {
                        edge = nowNs();
                        continue;
                    }
                    curSpeed = speed_;
                    wallStepNs = std::max<int64_t>(
                        500000LL,
                        (baseTickNs * static_cast<int64_t>(curSpeed.speed_den)) /
                            static_cast<int64_t>(curSpeed.speed_num));
                    lateWindowNs = std::min<int64_t>(static_cast<int64_t>(req_.lateMs) * 1000000LL, wallStepNs / 2);
                    const int64_t now = nowNs();
                    if (const int64_t behind = now - edge; behind > 3 * wallStepNs) {
                        slips_ += static_cast<uint64_t>(behind / wallStepNs);
                        edge = now;
                    }
                } else {
                    lateWindowNs = 0;
                    edge = nowNs();
                }
                stepTick        = ticksCommitted_;
                stepInProgress_ = true;
                got.swap(queue_);
            }

            batchEvs.clear();
            batchPl.clear();
            if (batchEvs.capacity() < got.size()) batchEvs.reserve(got.size());
            for (auto& w : got) {
                if (!w.payload.empty()) {
                    w.ev.payload_offset = static_cast<uint32_t>(batchPl.size());
                    w.ev.payload_len    = static_cast<uint32_t>(w.payload.size());
                    batchPl.insert(batchPl.end(), w.payload.begin(), w.payload.end());
                } else {
                    w.ev.payload_offset = 0u;
                    w.ev.payload_len    = 0u;
                }
                batchEvs.push_back(w.ev);
            }
            if (rec_ && !batchEvs.empty()) {
                rec_->recordInputs(stepTick, batchEvs, batchPl, false);
            }

            uint32_t committedExecState = AE_EXEC_RUNNING;
            if (lateWindowNs <= 0) {
                const int64_t tA = nowNs();
                stepper_->stepCommittedInto(batchEvs, batchPl, curSpeed, scratchCommit_);
                const int64_t tB = nowNs();
                {
                    std::lock_guard<std::mutex> g(m_);
                    stepMsRing_.push(static_cast<float>(static_cast<double>(tB - tA) * 1e-6));
                    lateMsRing_.push(static_cast<float>(static_cast<double>(tB - edge) * 1e-6));
                }
                committedExecState = finalizeCommittedStep();
            } else {
                const int64_t tA = nowNs();
                stepper_->begin(batchEvs, batchPl, curSpeed);
                const int64_t tB = nowNs();
                {
                    std::lock_guard<std::mutex> g(m_);
                    stepMsRing_.push(static_cast<float>(static_cast<double>(tB - tA) * 1e-6));
                    lateMsRing_.push(static_cast<float>(static_cast<double>(tB - edge) * 1e-6));
                }

                // Late-arrival amend() window [edge, edge + lateWindowNs)
                while (lateWindowNs > 0) {
                    lateGot.clear();
                    {
                        std::unique_lock<std::mutex> l(m_);
                        cv_.wait_until(l, tpFromNs(edge + lateWindowNs), [&] {
                            return stopping_ || speed_.speed_num == 0u || pauseTransitioning_ ||
                                   hotReloading_ || !queue_.empty();
                        });
                        if (stopping_ || speed_.speed_num == 0u || pauseTransitioning_ ||
                            hotReloading_ || queue_.empty() || nowNs() >= edge + lateWindowNs) {
                            break;
                        }
                        lateGot.swap(queue_);
                    }
                    moreEvs.clear();
                    morePl.clear();
                    for (auto& w : lateGot) {
                        if (!w.payload.empty()) {
                            w.ev.payload_offset = static_cast<uint32_t>(morePl.size());
                            w.ev.payload_len    = static_cast<uint32_t>(w.payload.size());
                            morePl.insert(morePl.end(), w.payload.begin(), w.payload.end());
                        } else {
                            w.ev.payload_offset = 0u;
                            w.ev.payload_len    = 0u;
                        }
                        moreEvs.push_back(w.ev);
                    }
                    if (rec_ && !moreEvs.empty()) {
                        rec_->recordInputs(stepTick, moreEvs, morePl, true);
                    }
                    const int64_t aA = nowNs();
                    stepper_->amend(moreEvs, morePl, curSpeed);
                    const int64_t aB = nowNs();
                    {
                        std::lock_guard<std::mutex> g(m_);
                        amendMsRing_.push(static_cast<float>(static_cast<double>(aB - aA) * 1e-6));
                    }
                }

                committedExecState = commitOpenStep();
            }
            ++stepsRun;
            edge += wallStepNs;

            if (committedExecState == AE_EXEC_FINISHED) {
                finish(Phase::Ended);
                return;
            }
            if (req_.maxSteps > 0u && stepsRun >= req_.maxSteps) {
                break;
            }
        }
        finish(Phase::Stopped);
    } catch (const SessionError& f) {
        {
            std::lock_guard<std::mutex> g(m_);
            stepInProgress_ = false;
        }
        finish(Phase::Failed, f.what());
    } catch (const std::exception& e) {
        {
            std::lock_guard<std::mutex> g(m_);
            stepInProgress_ = false;
        }
        finish(Phase::Failed, std::string("ENGINE_FAILED: ") + e.what());
    }
}

} // namespace ae::session
