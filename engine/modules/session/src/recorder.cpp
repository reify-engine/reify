// engine/modules/session/src/recorder.cpp — Promoted Background WAL Recorder (record.jsonl + tail.log + LSS1 saves).
#include "ae/session/session.hpp"
#include "sha256_internal.hpp"

#include <cstdio>
#include <filesystem>
#include <sstream>

#if defined(__APPLE__)
#include <pthread/qos.h>
#endif

namespace ae::session {

namespace {

std::string jsonEscape(std::string_view s) {
    std::string out;
    out.reserve(s.size() + 4);
    for (char c : s) {
        if (c == '"' || c == '\\') { out.push_back('\\'); out.push_back(c); }
        else if (c == '\n') out += "\\n";
        else if (c == '\r') out += "\\r";
        else if (c == '\t') out += "\\t";
        else out.push_back(c);
    }
    return out;
}

} // namespace

RecorderV3::RecorderV3(const std::string& dir,
                       const char* kind,
                       const PluginV3& plugin,
                       const SaveV3& startSave,
                       uint64_t initialHash)
    : dir_(dir) {
    std::filesystem::path at(dir_);
    std::filesystem::create_directories(at);
    std::error_code ec;
    for (const char* f : {"last.ses", "tail.log", "record.jsonl"}) {
        std::filesystem::remove(at / f, ec);
    }
    startSave.write((at / "start.ses").string());

    const std::string recPath = (at / "record.jsonl").string();
    recordFile_ = std::fopen(recPath.c_str(), "wb");
    if (!recordFile_) {
        throw SessionError("WRITE_FAILED", "Cannot open record.jsonl: " + recPath, recPath);
    }
    tail_ = std::make_unique<Tail>((at / "tail.log").string());

    std::ostringstream hdr;
    hdr << "{\"format\":\"reify-session-v3\",\"version\":3,\"kind\":\"" << jsonEscape(kind)
        << "\",\"game\":\"" << jsonEscape(plugin.identity())
        << "\",\"tickHz\":" << plugin.tickHz()
        << ",\"seed\":" << startSave.seed
        << ",\"tick\":" << startSave.tick
        << ",\"hash\":\"" << detail::hexU64(initialHash) << "\"}\n";
    note(hdr.str());
    th_ = std::thread([this] { loop(); });
}

RecorderV3::~RecorderV3() {
    {
        std::lock_guard<std::mutex> g(m_);
        done_ = true;
    }
    cv_.notify_all();
    if (th_.joinable()) th_.join();
    if (recordFile_) {
        std::fclose(recordFile_);
        recordFile_ = nullptr;
    }
}

void RecorderV3::note(std::string s) {
    std::unique_lock<std::mutex> l(m_);
    if (!broken_.empty()) {
        throw SessionError("WRITE_FAILED", broken_, dir_);
    }
    if (aborted_) {
        throw SessionError("WRITE_FAILED", "Recorder already aborted", dir_);
    }
    if (s.size() > Tail::kRoom) {
        // Oversized WAL entry: drain all prior queued records first, then durably write & flush directly
        // to record.jsonl before acknowledging so ordering and crash durability are strictly preserved.
        cv_.notify_all();
        cv_.wait(l, [&] { return flushed_ == noted_ || !broken_.empty() || aborted_; });
        if (!broken_.empty()) throw SessionError("WRITE_FAILED", broken_, dir_);
        if (aborted_) throw SessionError("WRITE_FAILED", "Recorder aborted during oversized WAL flush", dir_);
        if (!recordFile_ ||
            std::fwrite(s.data(), 1u, s.size(), recordFile_) != s.size() ||
            std::fflush(recordFile_) != 0) {
            broken_ = "Failed writing oversized WAL record to record.jsonl";
            throw SessionError("WRITE_FAILED", broken_, dir_);
        }
        noted_   += s.size();
        flushed_ += s.size();
        tail_->reset(noted_);
        return;
    }

    if (flushed_ == noted_) tail_->reset(noted_);
    if (s.size() > tail_->left()) {
        cv_.notify_all();
        cv_.wait(l, [&] { return flushed_ == noted_ || !broken_.empty() || aborted_; });
        if (!broken_.empty()) throw SessionError("WRITE_FAILED", broken_, dir_);
        if (aborted_) throw SessionError("WRITE_FAILED", "Recorder aborted while waiting for WAL flush", dir_);
        tail_->reset(noted_);
    }
    tail_->add(s);
    noted_ += s.size();
    queue_.push_back(std::move(s));
    l.unlock();
    cv_.notify_all();
}

void RecorderV3::recordSpeedChange(uint64_t tick, uint32_t speedNum, uint32_t speedDen) {
    std::ostringstream os;
    os << "{\"op\":\"speed\",\"tick\":" << tick
       << ",\"num\":" << speedNum
       << ",\"den\":" << speedDen << "}\n";
    note(os.str());
}

void RecorderV3::recordPausedCommand(uint64_t tick,
                                     const AeInputEventV3& ev,
                                     const uint8_t* payload,
                                     uint32_t payloadLen,
                                     const AeCommandResultV3& res) {
    std::ostringstream os;
    os << "{\"op\":\"paused_cmd\",\"tick\":" << tick
       << ",\"ev_hex\":\"" << detail::hexEncodeBytes(reinterpret_cast<const uint8_t*>(&ev), sizeof(ev))
       << "\",\"pl_hex\":\"" << (payload && payloadLen ? detail::hexEncodeBytes(payload, payloadLen) : "")
       << "\",\"status\":" << res.status
       << ",\"reject_code\":" << res.reject_code << "}\n";
    note(os.str());
}

void RecorderV3::recordInputs(uint64_t tick,
                              const std::vector<AeInputEventV3>& events,
                              const std::vector<uint8_t>& payload,
                              bool late) {
    if (events.empty()) return;
    std::ostringstream os;
    os << "{\"op\":\"inputs\",\"tick\":" << tick
       << ",\"late\":" << (late ? 1 : 0)
       << ",\"count\":" << events.size()
       << ",\"evs_hex\":\""
       << detail::hexEncodeBytes(reinterpret_cast<const uint8_t*>(events.data()),
                                 events.size() * sizeof(AeInputEventV3))
       << "\",\"pl_hex\":\""
       << (payload.empty() ? "" : detail::hexEncodeBytes(payload.data(), payload.size()))
       << "\"}\n";
    note(os.str());
}

void RecorderV3::recordStep(const CommittedStepV3& step) {
    std::ostringstream os;
    os << "{\"op\":\"step\",\"tick\":" << step.tick
       << ",\"rev\":" << step.revision
       << ",\"ms\":" << step.summary.elapsed_ms
       << ",\"hash\":\"" << detail::hexU64(step.summary.state_hash_64)
       << "\",\"speed_num\":" << step.speed.speed_num
       << ",\"speed_den\":" << step.speed.speed_den << "}\n";
    note(os.str());
}

void RecorderV3::keepSave(const SaveV3& save) {
    // Emit checkpoint marker at the exact record boundary when the save snapshot was captured
    // so crash recovery knows precisely which paused commands occurred before vs after last.ses.
    std::ostringstream os;
    os << "{\"op\":\"checkpoint\",\"tick\":" << save.tick
       << ",\"hash\":\"" << detail::hexU64(save.state_hash_64) << "\"}\n";
    note(os.str());

    auto p = std::make_unique<SaveV3>(save);
    {
        std::lock_guard<std::mutex> g(m_);
        latestSave_.swap(p);
    }
    cv_.notify_all();
}

std::string RecorderV3::end(const std::string& phase, const std::string& failureMsg) {
    try {
        std::ostringstream os;
        os << "{\"op\":\"end\",\"phase\":\"" << jsonEscape(phase) << "\"";
        if (!failureMsg.empty()) {
            os << ",\"failure\":\"" << jsonEscape(failureMsg) << "\"";
        }
        os << "}\n";
        note(os.str());
    } catch (const SessionError&) {
    }
    {
        std::lock_guard<std::mutex> g(m_);
        done_ = true;
    }
    cv_.notify_all();
    if (th_.joinable()) th_.join();
    if (recordFile_) {
        std::fclose(recordFile_);
        recordFile_ = nullptr;
    }
    if (broken_.empty() && !aborted_) {
        tail_.reset();
        std::error_code ec;
        std::filesystem::remove(std::filesystem::path(dir_) / "tail.log", ec);
    }
    return broken_;
}

void RecorderV3::abortForCrashTest() {
    {
        std::lock_guard<std::mutex> g(m_);
        aborted_ = true;
        done_    = true;
    }
    cv_.notify_all();
    if (th_.joinable()) th_.join();
    // Deliberately keep tail.log on disk and do NOT flush remaining queue_ to record.jsonl!
    if (recordFile_) {
        std::fclose(recordFile_);
        recordFile_ = nullptr;
    }
    tail_.reset();
}

void RecorderV3::loop() {
#if defined(__APPLE__)
    pthread_set_qos_class_self_np(QOS_CLASS_USER_INITIATED, 0);
#endif
    while (true) {
        std::vector<std::string> q;
        std::unique_ptr<SaveV3> save;
        bool last = false;
        bool abortNow = false;
        {
            std::unique_lock<std::mutex> l(m_);
            cv_.wait(l, [&] { return done_ || aborted_ || latestSave_ || !queue_.empty(); });
            abortNow = aborted_;
            if (abortNow) return;
            q.swap(queue_);
            save.swap(latestSave_);
            last = done_;
        }

        std::string bad;
        uint64_t sent = 0;
        for (const auto& line : q) {
            if (std::fwrite(line.data(), 1, line.size(), recordFile_) != line.size()) {
                bad = "fwrite failed on record.jsonl";
                break;
            }
            sent += line.size();
        }
        if (bad.empty() && std::fflush(recordFile_) != 0) {
            bad = "fflush failed on record.jsonl";
        }
        {
            std::lock_guard<std::mutex> g(m_);
            if (bad.empty()) flushed_ += sent;
            else if (broken_.empty()) broken_ = bad;
        }
        cv_.notify_all();

        if (save) {
            try {
                save->write((std::filesystem::path(dir_) / "last.ses").string());
            } catch (const SessionError& f) {
                std::lock_guard<std::mutex> g(m_);
                if (broken_.empty()) broken_ = f.what();
            }
        }
        if (last) return;
    }
}

} // namespace ae::session
