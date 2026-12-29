// engine/modules/audio/src/audio/device_system.cpp — Promoted miniaudio 48kHz f32 stereo noClip playback wrapper.
// Strictly playback-only (MA_NO_DECODING/ENCODING/GENERATION/ENGINE/NODE_GRAPH/RESOURCE_MANAGER).
// Zero libm transcendental calls in this file.

#define MA_NO_DECODING
#define MA_NO_ENCODING
#define MA_NO_GENERATION
#define MA_NO_ENGINE
#define MA_NO_NODE_GRAPH
#define MA_NO_RESOURCE_MANAGER
#define MINIAUDIO_IMPLEMENTATION
#include "miniaudio.h"

#include "ae/audio/device.hpp"

namespace ae::audio {

namespace {

class SystemSound final : public SoundDevice {
public:
    ~SystemSound() override { close(); }

    bool open(Pull p, void* o, int frames, int periods, std::string& why) override {
        close();
        pull_ = p;
        self_ = o;
        gone_.store(false, std::memory_order_release);

        ma_device_config c = ma_device_config_init(ma_device_type_playback);
        c.playback.format       = ma_format_f32;
        c.playback.channels     = 2;
        c.playback.pDeviceID    = nullptr;
        c.sampleRate            = static_cast<ma_uint32>(kDeviceSampleRate);
        c.periodSizeInFrames    = static_cast<ma_uint32>(frames);
        c.periods               = static_cast<ma_uint32>(periods);
        c.performanceProfile    = ma_performance_profile_low_latency;
        c.noClip                = MA_TRUE;
        c.pUserData             = this;
        c.dataCallback = [](ma_device* d, void* out, const void*, ma_uint32 n) {
            auto* s = static_cast<SystemSound*>(d->pUserData);
            s->pull_(s->self_, static_cast<float*>(out), static_cast<int>(n));
        };
        c.notificationCallback = [](const ma_device_notification* n) {
            if (n->type == ma_device_notification_type_stopped) {
                static_cast<SystemSound*>(n->pDevice->pUserData)->gone_.store(true, std::memory_order_release);
            }
        };

        ma_result r = ma_device_init(nullptr, &c, &dev_);
        if (r != MA_SUCCESS) {
            why = std::string("audio_device_init_failed: ") + ma_result_description(r);
            return false;
        }
        live_ = true;
        r = ma_device_start(&dev_);
        if (r != MA_SUCCESS) {
            why = std::string("audio_device_start_failed: ") + ma_result_description(r);
            close();
            return false;
        }
        return true;
    }

    void close() override {
        if (live_) {
            live_ = false;
            ma_device_uninit(&dev_);
        }
    }

    bool lost() override {
        return gone_.load(std::memory_order_acquire);
    }

    double latencyMs() override {
        if (!live_ || dev_.playback.internalSampleRate == 0) return 0.0;
        return static_cast<double>(dev_.playback.internalPeriodSizeInFrames) *
               static_cast<double>(dev_.playback.internalPeriods) * 1000.0 /
               static_cast<double>(dev_.playback.internalSampleRate);
    }

    std::string name() override {
        return live_ ? std::string(dev_.playback.name) : std::string();
    }

private:
    ma_device         dev_{};
    bool              live_ = false;
    std::atomic<bool> gone_{false};
    Pull              pull_ = nullptr;
    void*             self_ = nullptr;
};

} // namespace

std::unique_ptr<SoundDevice> systemSound() {
    return std::make_unique<SystemSound>();
}

} // namespace ae::audio
