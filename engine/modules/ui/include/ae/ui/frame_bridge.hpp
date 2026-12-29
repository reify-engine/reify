#pragma once
// ae/ui/frame_bridge.hpp — Direct Bridge between ae::ui, ABI v3 build_frame (AeFrameRecorderV3),
// and ae::platform events (zero SDL3 dependency inside ae_ui; zero libm calls).

#include "ae/abi_v3.h"
#include "ae/ui/draw_cmd.hpp"
#include "ae/ui/font_atlas.hpp"
#include "ae/ui/input_ui.hpp"
#include "ae/ui/layout.hpp"

#include <cstdint>
#include <string>
#include <string_view>
#include <vector>

namespace ae::ui {

struct RecordedTextCmdV3 {
    AeFrame2DTextV3 desc{};
    std::string     utf8;
};

struct RecordedFrameV3 {
    bool                             has_camera = false;
    AeFrameCameraV3                  camera{};
    std::vector<AeFrameInstance3DV3> instances_3d;
    std::vector<AeFrameLightV3>      lights_3d;
    std::vector<AeFrame2DRectV3>     rects_2d;
    std::vector<AeFrame2DImageV3>    images_2d;
    std::vector<RecordedTextCmdV3>   texts_2d;
    std::vector<AeAudioEventV3>      audio_events;
    AeUiDrawList                     draw_list;

    void clear(uint32_t vpW = 1280u, uint32_t vpH = 720u, float dpiScale = 1.0f) {
        has_camera = false;
        camera = AeFrameCameraV3{};
        instances_3d.clear();
        lights_3d.clear();
        rects_2d.clear();
        images_2d.clear();
        texts_2d.clear();
        audio_events.clear();
        draw_list.clear(vpW, vpH, dpiScale);
    }
};

// Implements ABI v3 AeFrameRecorderV3 callbacks and populates both RecordedFrameV3 and AeUiDrawList.
class UiFrameRecorderBridge {
public:
    void reset(uint32_t vpW, uint32_t vpH, float dpiScale = 1.0f, const FontAtlas* atlas = nullptr);

    // Produces an ABI v3 AeFrameRecorderV3 whose rec_ctx is `this`.
    AeFrameRecorderV3 makeV3Recorder() noexcept;

    RecordedFrameV3&       frame() noexcept { return frame_; }
    const RecordedFrameV3& frame() const noexcept { return frame_; }

private:
    static int cbSetCamera(void* ctx, const AeFrameCameraV3* cam);
    static int cbPushInstance3D(void* ctx, const AeFrameInstance3DV3* inst);
    static int cbPushLight(void* ctx, const AeFrameLightV3* light);
    static int cbPush2DRect(void* ctx, const AeFrame2DRectV3* rect);
    static int cbPush2DImage(void* ctx, const AeFrame2DImageV3* img);
    static int cbPush2DTextUtf8(void* ctx, const AeFrame2DTextV3* desc, const char* utf8Bytes);
    static int cbPushAudioEvent(void* ctx, const AeAudioEventV3* ev);

    const FontAtlas* atlas_ = nullptr;
    RecordedFrameV3  frame_{};
};

// Emits a solved ae::ui LayoutResult + UiTree directly into an ABI v3 build_frame AeFrameRecorderV3.
int emitLayoutToV3Recorder(const UiTree& tree,
                           const LayoutResult& layout,
                           const AeFrameRecorderV3* rec,
                           void* recCtx);

// Maps normalized physical button names (matching ae::platform::buttonNames()) to ae::ui::KeyCode.
KeyCode keyCodeFromPlatformName(std::string_view name) noexcept;
bool    mouseButtonFromPlatformName(std::string_view name, MouseButton& outBtn) noexcept;
bool    gamepadButtonFromPlatformName(std::string_view name, GamepadButton& outBtn) noexcept;

} // namespace ae::ui
