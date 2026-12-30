#pragma once
// ae/platform/window.hpp — Promoted SDL3 OS Window, Physical Input, Hangul IME & Surface Extraction.
// Strictly excludes SDL_GPUDevice: provides SDL_Window*, Vulkan surface / CAMetalLayer hooks, and DPI scale only.

#include <cstdint>
#include <functional>
#include <memory>
#include <string>
#include <string_view>
#include <vector>

namespace ae::platform {

// Monotonic steady clock in nanoseconds (shared with ae::session and ae::audio).
int64_t nowNs() noexcept;

// Wheel input source classification populated on Happen::Wheel (v0.1.2).
enum class WheelDevice : uint8_t {
    Mouse    = 0, // Discrete notched physical mouse wheel
    Trackpad = 1  // Continuous precision trackpad / multi-touch scroll
};

// Deterministic 4-state cursor capture state machine for relative mouse mode.
enum class RelativeMouseState : uint8_t {
    Unlocked             = 0,
    Locked               = 1,
    PausedByEscape       = 2,
    SuspendedByFocusLoss = 3
};

struct Happen {
    enum Kind : uint8_t {
        Button = 0,
        Point,
        Stick,
        Resized,
        Hidden,
        Shown,
        Focus,
        Blur,
        Close,
        TextInput,
        TextEditing,
        Wheel
    } kind = Button;

    // Ergonomic alias matching SDL_EVENT_MOUSE_WHEEL terminology.
    static constexpr Kind MouseWheel = Wheel;

    std::string name;        // Button: "A".."Z","0".."9","Space","MouseLeft","PadSouth"...; Stick: "PadLeft"...
    bool        down = false;
    float       x = 0.0f;    // Point/Button/Wheel: normalized [0,1] in window (or -1 if non-positional); Stick: [-1,1]
    float       y = 0.0f;
    int64_t     ns = 0;      // Event timestamp on steady clock

    // Mouse wheel scroll payload (populated on Wheel; sign-normalized against SDL_MOUSEWHEEL_FLIPPED
    // so +wheelY is always scrolling away from the user / zoom-in and +wheelX is scrolling right).
    float       wheelX       = 0.0f;
    float       wheelY       = 0.0f;
    int32_t     wheelStepsX  = 0;
    int32_t     wheelStepsY  = 0;
    float       mouseX        = 0.0f; // Cursor position in window points (Point/Wheel/mouse Button)
    float       mouseY        = 0.0f;
    float       relX          = 0.0f; // Relative pointer motion delta in window points (unclamped)
    float       relY          = 0.0f;
    bool        relativeMouse = false; // True when relative mouse mode is active on the source window
    bool        wheelFlipped  = false; // True if OS reported natural/flipped direction (already normalized)
    bool        wheelTrackpad = false; // True for continuous trackpad/precision scroll, false for discrete mouse wheel
    WheelDevice wheelDevice   = WheelDevice::Mouse;

    // UTF-8 IME / Text input fields (SDL_EVENT_TEXT_INPUT / SDL_EVENT_TEXT_EDITING)
    std::string text;
    int32_t     editStart  = 0;
    int32_t     editLength = 0;
    bool        imeActive  = false; // True when text input / IME composition is active (blocks game shortcuts)
    bool        windowFocused = true; // False when window has lost OS focus (blocks game input)

    // Window geometry fields (populated on Resized)
    int32_t     width       = 0;
    int32_t     height      = 0;
    int32_t     pixelWidth  = 0;
    int32_t     pixelHeight = 0;
    float       dpiScale    = 1.0f;
};

const std::vector<std::string>& buttonNames();

struct WindowRequest {
    std::string title         = "Reify";
    int         width         = 1280;
    int         height        = 720;
    bool        quiet         = false; // Non-intrusive background window (no focus steal)
    bool        headless      = false; // Uses SDL dummy video driver when no OS display is available
    bool        vulkanSurface = false; // Adds SDL_WINDOW_VULKAN flag (never creates SDL_GPUDevice)
};

class Window {
public:
    explicit Window(const WindowRequest& req);
    ~Window();

    Window(const Window&) = delete;
    Window& operator=(const Window&) = delete;

    // Polls next OS/input event (also drains synthetic focus-lost button releases).
    bool next(Happen& out);
    void wait(double ms);

    bool   visible() const;
    bool   minimized() const;
    bool   focused() const;
    double refreshHz() const;
    float  dpiScale() const;
    void   size(int& points_w, int& points_h, int& pixels_w, int& pixels_h) const;
    void   resize(int points_w, int points_h);
    void   minimize();
    void   restore();
    void   whileDragging(std::function<void()> draw);

    // Relative pointer mode (SDL_SetWindowRelativeMouseMode) for unbounded 3D/free-look cameras.
    // setRelativeMouseMode() wraps the 4-state capture machine (without flushing initial motion on
    // legacy callers); setRelativeMouseRequested() enables full first-frame warp-spike flushing.
    bool               setRelativeMouseMode(bool enabled);
    bool               relativeMouseMode() const;
    bool               setRelativeMouseRequested(bool requested, bool flushWarpSpikeOnLock = true);
    bool               relativeMouseRequested() const;
    RelativeMouseState relativeMouseState() const;
    void               setRelativeMouseUnlockKey(std::string_view keyName);

    // UTF-8 / Korean IME control (SDL_StartTextInput / SDL_StopTextInput / SDL_SetTextInputArea)
    bool startTextInput(int x, int y, int w, int h, int cursor = 0);
    bool stopTextInput();
    bool textInputActive() const;

    // Currently held physical button names (cleared automatically on SDL_EVENT_WINDOW_FOCUS_LOST).
    std::vector<std::string> heldButtons() const;

    // Raw SDL_Window* handle and renderer surface extraction hooks (ZERO SDL_GPUDevice!).
    void* handle() const;
    void* nativeCocoaWindow() const;
    void* createMetalLayer() const;
    std::vector<std::string> requiredVulkanInstanceExtensions() const;
    bool createVulkanSurface(void* vkInstance,
                             const void* vkAllocationCallbacks,
                             void* outVkSurfaceKhr,
                             std::string* outError = nullptr) const;

    // Headless / automated test event injection through real SDL_PushEvent -> SDL_PollEvent pipeline.
    bool injectKey(std::string_view buttonName, bool down);
    bool injectMouseButton(std::string_view buttonName, bool down, float px_x, float px_y);
    bool injectMouseMotion(float px_x, float px_y);
    bool injectMouseMotion(float px_x, float px_y, float rel_x, float rel_y);
    bool injectGamepadButton(std::string_view buttonName, bool down);
    bool injectGamepadAxis(std::string_view stickName, float x, float y);
    bool injectMouseWheel(float wheel_x, float wheel_y,
                          float px_x = 0.0f, float px_y = 0.0f,
                          bool flipped = false,
                          bool trackpad = false);
    bool injectMouseWheel(float wheel_x, float wheel_y,
                          int32_t integer_x, int32_t integer_y,
                          float px_x, float px_y,
                          bool flipped = false,
                          bool trackpad = false);
    bool injectTextEditing(std::string_view utf8, int32_t start, int32_t length);
    bool injectTextInput(std::string_view utf8);
    bool injectFocusLost();
    bool injectFocusGained();
    bool injectResize(int points_w, int points_h);
    bool injectClose();

private:
    struct Impl;
    std::unique_ptr<Impl> m;
};

int  frontApp();
bool inFront();

} // namespace ae::platform
