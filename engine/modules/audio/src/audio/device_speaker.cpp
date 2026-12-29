// engine/modules/audio/src/audio/device_speaker.cpp — Promoted Speaker (hotplug auto-reconnect) & FakeSound.
// Zero libm transcendental calls (passes tools/lint_det_math.sh).

#include "ae/audio/device.hpp"

#include <algorithm>
#include <chrono>
#include <cstring>
#include <ctime>

#if defined(__APPLE__)
#include <mach/mach.h>
#include <mach/mach_time.h>
#include <pthread.h>
#include <pthread/qos.h>
#endif

namespace ae::audio {

using Clock = std::chrono::steady_clock;

int64_t soundClock() noexcept {
    return std::chrono::duration_cast<std::chrono::nanoseconds>(
               Clock::now().time_since_epoch())
        .count();
}

static void sleepUntilNs(int64_t ns) {
    std::this_thread::sleep_until(
        Clock::time_point(std::chrono::duration_cast<Clock::duration>(std::chrono::nanoseconds(ns))));
}

static int64_t framesToNs(int64_t frames) noexcept {
    return frames * 1000000000LL / kDeviceSampleRate;
}

double soundCpuUs() noexcept {
#if defined(CLOCK_THREAD_CPUTIME_ID)
    timespec c{};
    clock_gettime(CLOCK_THREAD_CPUTIME_ID, &c);
    return static_cast<double>(c.tv_sec) * 1e6 + static_cast<double>(c.tv_nsec) * 1e-3;
#else
    return 0.0;
#endif
}

// =============================================================================
// Speaker (Lock-Free Ring Consumer + Hotplug Auto-Reconnect)
// =============================================================================
Speaker::Speaker(AudioRingBuffer& ring, std::unique_ptr<SoundDevice> device, SpeakerRequest req)
    : ring_(ring), dev_(std::move(device)), req_(req), cpu_(1u << 14), wall_(1u << 14) {
    waiting_.store(req_.wait, std::memory_order_release);
    th_ = std::thread([this] { loop(); });
}

Speaker::~Speaker() {
    stopping_.store(true, std::memory_order_release);
    if (th_.joinable()) th_.join();
}

SpeakerStats Speaker::stats() const {
    SpeakerStats r;
    {
        std::lock_guard<std::mutex> g(m_);
        r = st_;
    }
    r.playing   = feeding_.load(std::memory_order_acquire);
    r.latencyMs = lead_.load(std::memory_order_acquire);
    r.underruns = ring_.underrunCount();
    r.consumed  = ring_.consumedFrames();
    const size_t n = std::min(costs_.load(std::memory_order_acquire), cpu_.size());
    r.cpuUs.assign(cpu_.begin(), cpu_.begin() + static_cast<std::ptrdiff_t>(n));
    r.wallUs.assign(wall_.begin(), wall_.begin() + static_cast<std::ptrdiff_t>(n));
    return r;
}

void Speaker::pulled(void* self, float* out, int frames) {
    auto& s = *static_cast<Speaker*>(self);
    const int64_t now = soundClock();
    s.lastPull_.store(now, std::memory_order_relaxed);
    s.inside_.store(true, std::memory_order_release);

    if (s.feeding_.load(std::memory_order_acquire) && !s.waiting_.load(std::memory_order_acquire)) {
        const double cpuA = soundCpuUs();
        const int64_t wallA = soundClock();
        s.ring_.pullFrames(out, static_cast<uint32_t>(frames));
        const size_t idx = s.costs_.load(std::memory_order_relaxed);
        if (out && idx < s.cpu_.size()) {
            s.cpu_[idx]  = static_cast<float>(soundCpuUs() - cpuA);
            s.wall_[idx] = static_cast<float>(static_cast<double>(soundClock() - wallA) * 1e-3);
            s.costs_.store(idx + 1u, std::memory_order_release);
        }
    } else if (out && frames > 0) {
        std::memset(out, 0, static_cast<size_t>(frames) * 2u * sizeof(float));
    }

    s.inside_.store(false, std::memory_order_release);
}

void Speaker::loop() {
#if defined(__APPLE__)
    pthread_set_qos_class_self_np(QOS_CLASS_USER_INTERACTIVE, 0);
#endif
    int64_t tryAt = 0;
    double retryWait = req_.retryMs;

    while (!stopping_.load(std::memory_order_acquire)) {
        const int64_t now = soundClock();
        if (feeding_.load(std::memory_order_acquire)) {
            const int64_t sincePull = now - lastPull_.load(std::memory_order_relaxed);
            if (!dev_->lost() && sincePull < static_cast<int64_t>(req_.deafMs * 1e6)) {
                sleepUntilNs(now + 10000000LL); // 10 ms health poll
                continue;
            }
            const bool deaf = !dev_->lost();
            feeding_.store(false, std::memory_order_release);
            while (inside_.load(std::memory_order_acquire)) {
                std::this_thread::yield();
            }
            {
                std::lock_guard<std::mutex> g(m_);
                st_.lost++;
                st_.why = deaf ? "device_stalled_deaf" : "device_lost";
            }
            dev_->close();
            lead_.store(0.0, std::memory_order_release);
            tryAt = soundClock() + 20000000LL; // 20 ms quick retry for hotplug swap
            retryWait = req_.retryMs;
            continue;
        }

        if (dev_ && now >= tryAt) {
            std::string why;
            lastPull_.store(now, std::memory_order_relaxed);
            if (dev_->open(pulled, this, req_.frames, req_.periods, why)) {
                const double totalLead =
                    dev_->latencyMs() +
                    static_cast<double>(kLimiterLookaheadFrames - 1) * 1000.0 /
                        static_cast<double>(kDeviceSampleRate);
                lead_.store(totalLead, std::memory_order_release);
                {
                    std::lock_guard<std::mutex> g(m_);
                    st_.opened++;
                    st_.device = dev_->name();
                    st_.why.clear();
                }
                lastPull_.store(soundClock(), std::memory_order_relaxed);
                feeding_.store(true, std::memory_order_release);
                continue;
            }
            {
                std::lock_guard<std::mutex> g(m_);
                st_.why = why;
            }
            tryAt = soundClock() + static_cast<int64_t>(retryWait * 1e6);
            retryWait = std::min(retryWait * 2.0, 1000.0);
        }
        sleepUntilNs(now + 5000000LL);
    }

    feeding_.store(false, std::memory_order_release);
    while (inside_.load(std::memory_order_acquire)) {
        std::this_thread::yield();
    }
    if (dev_) dev_->close();
}

// =============================================================================
// FakeSound (Headless Real-Time & Virtual-Clock Test Device)
// =============================================================================
FakeSound::FakeSound(double keepSeconds, bool realtimeThread)
    : realtimeThread_(realtimeThread),
      keep_(static_cast<size_t>(keepSeconds * static_cast<double>(kDeviceSampleRate))) {
    if (keep_ > 0) {
        kept.reserve(keep_ * 2u);
        heard.reserve(std::max<size_t>(16u, keep_ / 64u));
    }
}

FakeSound::~FakeSound() {
    close();
}

bool FakeSound::open(Pull p, void* o, int f, int n, std::string& why) {
    if (!here_.load(std::memory_order_acquire)) {
        why = "no_audio_device";
        return false;
    }
    pull_    = p;
    self_    = o;
    frames_  = own_ ? own_ : f;
    periods_ = n;
    mute_.store(false, std::memory_order_release);
    run_.store(true, std::memory_order_release);
    if (realtimeThread_) {
        th_ = std::thread([this] { loop(); });
    }
    return true;
}

void FakeSound::close() {
    run_.store(false, std::memory_order_release);
    if (th_.joinable()) th_.join();
}

bool FakeSound::lost() {
    return !here_.load(std::memory_order_acquire) && !mute_.load(std::memory_order_acquire);
}

double FakeSound::latencyMs() {
    return static_cast<double>(frames_ * periods_) * 1000.0 / static_cast<double>(kDeviceSampleRate);
}

std::string FakeSound::name() {
    return label_;
}

void FakeSound::vanish(bool tells) {
    mute_.store(!tells, std::memory_order_release);
    here_.store(false, std::memory_order_release);
}

void FakeSound::comeBack(const std::string& newName, int newFrames) {
    label_ = newName;
    own_   = newFrames;
    mute_.store(false, std::memory_order_release);
    here_.store(true, std::memory_order_release);
}

bool FakeSound::pumpDirect(int frames, float* outCapture) {
    if (!run_.load(std::memory_order_acquire) || !here_.load(std::memory_order_acquire) || !pull_ || frames <= 0) {
        return false;
    }
    std::vector<float> scratch;
    float* dst = outCapture;
    if (!dst) {
        scratch.resize(static_cast<size_t>(frames) * 2u, 0.0f);
        dst = scratch.data();
    }
    pull_(self_, dst, frames);
    count_.fetch_add(1, std::memory_order_relaxed);
    framesPulled_.fetch_add(static_cast<uint64_t>(frames), std::memory_order_relaxed);
    if (keep_ > 0 && kept.size() + static_cast<size_t>(frames) * 2u <= kept.capacity()) {
        heard.push_back({soundClock(), static_cast<int64_t>(kept.size() / 2u), frames});
        kept.insert(kept.end(), dst, dst + static_cast<size_t>(frames) * 2u);
    }
    return true;
}

void FakeSound::loop() {
#if defined(__APPLE__)
    mach_timebase_info_data_t tb{};
    mach_timebase_info(&tb);
    auto ticks = [&](double ns) { return static_cast<uint32_t>(ns * tb.denom / tb.numer); };
    thread_time_constraint_policy_data_t pol{
        ticks(static_cast<double>(framesToNs(frames_))),
        ticks(static_cast<double>(framesToNs(frames_)) * 0.3),
        ticks(static_cast<double>(framesToNs(frames_)) * 0.8),
        1
    };
    thread_policy_set(pthread_mach_thread_np(pthread_self()),
                      THREAD_TIME_CONSTRAINT_POLICY,
                      reinterpret_cast<thread_policy_t>(&pol),
                      THREAD_TIME_CONSTRAINT_POLICY_COUNT);
#endif
    std::vector<float> b(static_cast<size_t>(frames_) * 2u, 0.0f);
    int64_t edge = soundClock();
    int64_t i = 0;
    const int64_t one = framesToNs(frames_);

    while (run_.load(std::memory_order_acquire)) {
        sleepUntilNs(edge + i * one);
        if (!here_.load(std::memory_order_acquire)) {
            sleepUntilNs(soundClock() + 5000000LL);
            continue;
        }
        pull_(self_, b.data(), frames_);
        count_.fetch_add(1, std::memory_order_relaxed);
        framesPulled_.fetch_add(static_cast<uint64_t>(frames_), std::memory_order_relaxed);
        int64_t due = edge + (i + periods_) * one;
        const int64_t now = soundClock();
        if (now > due) {
            late_.fetch_add(1, std::memory_order_relaxed);
            edge += now - due;
            due = now;
        }
        if (keep_ > 0 && kept.size() + b.size() <= kept.capacity() && heard.size() < heard.capacity()) {
            heard.push_back({due, static_cast<int64_t>(kept.size() / 2u), frames_});
            kept.insert(kept.end(), b.begin(), b.end());
        }
        ++i;
    }
}

} // namespace ae::audio
