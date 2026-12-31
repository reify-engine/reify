// engine/modules/platform/src/window.cpp — Promoted SDL3 Window + Input + IME + Focus-Lost Release.
// Strictly ZERO SDL_GPUDevice / SDL_CreateGPUDevice / SDL_ClaimWindowForGPUDevice usage.

#include "ae/platform/window.hpp"

#include <SDL3/SDL.h>
#include <SDL3/SDL_vulkan.h>
#if defined(__APPLE__)
#include <SDL3/SDL_metal.h>
#endif

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <limits>
#include <mutex>
#include <stdexcept>
#include <unordered_map>

namespace ae::platform {

void noDocuments();
void quietApp();
void quietWindow(void* window);
void installCocoaWheelHook(void* nsWindow);
bool currentCocoaWheelPrecise(bool& outPrecise) noexcept;

namespace {
// Distinct from SDL_GLOBAL_MOUSE_ID (0) and SDL_TOUCH_MOUSEID (0xFFFFFFFFu) to tag explicit discrete mouse wheel events.
constexpr SDL_MouseID kWheelExplicitMouseId = static_cast<SDL_MouseID>(0xFFFFFFFEu);
} // namespace

int64_t nowNs() noexcept {
    return std::chrono::duration_cast<std::chrono::nanoseconds>(
               std::chrono::steady_clock::now().time_since_epoch())
        .count();
}

namespace {

[[noreturn]] void sdlFail(const char* what) {
    const char* err = SDL_GetError();
    throw std::runtime_error(std::string("PLATFORM_WINDOW_FAILED: ") + what + ": " + (err ? err : "unknown"));
}

struct Named {
    const char* name;
    int         code;
};

constexpr Named kKeys[] = {
    {"A", SDL_SCANCODE_A}, {"B", SDL_SCANCODE_B}, {"C", SDL_SCANCODE_C}, {"D", SDL_SCANCODE_D},
    {"E", SDL_SCANCODE_E}, {"F", SDL_SCANCODE_F}, {"G", SDL_SCANCODE_G}, {"H", SDL_SCANCODE_H},
    {"I", SDL_SCANCODE_I}, {"J", SDL_SCANCODE_J}, {"K", SDL_SCANCODE_K}, {"L", SDL_SCANCODE_L},
    {"M", SDL_SCANCODE_M}, {"N", SDL_SCANCODE_N}, {"O", SDL_SCANCODE_O}, {"P", SDL_SCANCODE_P},
    {"Q", SDL_SCANCODE_Q}, {"R", SDL_SCANCODE_R}, {"S", SDL_SCANCODE_S}, {"T", SDL_SCANCODE_T},
    {"U", SDL_SCANCODE_U}, {"V", SDL_SCANCODE_V}, {"W", SDL_SCANCODE_W}, {"X", SDL_SCANCODE_X},
    {"Y", SDL_SCANCODE_Y}, {"Z", SDL_SCANCODE_Z},
    {"1", SDL_SCANCODE_1}, {"2", SDL_SCANCODE_2}, {"3", SDL_SCANCODE_3}, {"4", SDL_SCANCODE_4},
    {"5", SDL_SCANCODE_5}, {"6", SDL_SCANCODE_6}, {"7", SDL_SCANCODE_7}, {"8", SDL_SCANCODE_8},
    {"9", SDL_SCANCODE_9}, {"0", SDL_SCANCODE_0},
    {"Space", SDL_SCANCODE_SPACE}, {"Enter", SDL_SCANCODE_RETURN}, {"Escape", SDL_SCANCODE_ESCAPE},
    {"Tab", SDL_SCANCODE_TAB}, {"Backspace", SDL_SCANCODE_BACKSPACE},
    {"Shift", SDL_SCANCODE_LSHIFT}, {"RShift", SDL_SCANCODE_RSHIFT},
    {"Ctrl", SDL_SCANCODE_LCTRL}, {"RCtrl", SDL_SCANCODE_RCTRL},
    {"Alt", SDL_SCANCODE_LALT}, {"RAlt", SDL_SCANCODE_RALT},
    {"Up", SDL_SCANCODE_UP}, {"Down", SDL_SCANCODE_DOWN}, {"Left", SDL_SCANCODE_LEFT}, {"Right", SDL_SCANCODE_RIGHT},
    {"F1", SDL_SCANCODE_F1}, {"F2", SDL_SCANCODE_F2}, {"F3", SDL_SCANCODE_F3}, {"F4", SDL_SCANCODE_F4},
    {"F5", SDL_SCANCODE_F5}, {"F6", SDL_SCANCODE_F6}, {"F7", SDL_SCANCODE_F7}, {"F8", SDL_SCANCODE_F8},
    {"F9", SDL_SCANCODE_F9}, {"F10", SDL_SCANCODE_F10}, {"F11", SDL_SCANCODE_F11}, {"F12", SDL_SCANCODE_F12}
};

constexpr Named kMice[] = {
    {"MouseLeft", SDL_BUTTON_LEFT},
    {"MouseMiddle", SDL_BUTTON_MIDDLE},
    {"MouseRight", SDL_BUTTON_RIGHT},
    {"MouseBack", SDL_BUTTON_X1},
    {"MouseForward", SDL_BUTTON_X2}
};

constexpr Named kPads[] = {
    {"PadSouth", SDL_GAMEPAD_BUTTON_SOUTH},
    {"PadEast", SDL_GAMEPAD_BUTTON_EAST},
    {"PadWest", SDL_GAMEPAD_BUTTON_WEST},
    {"PadNorth", SDL_GAMEPAD_BUTTON_NORTH},
    {"PadLeftShoulder", SDL_GAMEPAD_BUTTON_LEFT_SHOULDER},
    {"PadRightShoulder", SDL_GAMEPAD_BUTTON_RIGHT_SHOULDER},
    {"PadStart", SDL_GAMEPAD_BUTTON_START},
    {"PadBack", SDL_GAMEPAD_BUTTON_BACK},
    {"PadUp", SDL_GAMEPAD_BUTTON_DPAD_UP},
    {"PadDown", SDL_GAMEPAD_BUTTON_DPAD_DOWN},
    {"PadLeftSide", SDL_GAMEPAD_BUTTON_DPAD_LEFT},
    {"PadRightSide", SDL_GAMEPAD_BUTTON_DPAD_RIGHT}
};

template <size_t N>
const char* nameOf(const Named (&t)[N], int code) {
    for (const auto& e : t) {
        if (e.code == code) return e.name;
    }
    return nullptr;
}

template <size_t N>
int codeOf(const Named (&t)[N], std::string_view name) {
    for (const auto& e : t) {
        if (name == e.name) return e.code;
    }
    return -1;
}

struct BufferedSdlEvent {
    SDL_Event   ev{};
    std::string textCopy;
};

BufferedSdlEvent makeBufferedEvent(const SDL_Event& e) {
    BufferedSdlEvent b{};
    b.ev = e;
    if (e.type == SDL_EVENT_TEXT_INPUT && e.text.text != nullptr) {
        b.textCopy = e.text.text;
        b.ev.text.text = nullptr;
    } else if (e.type == SDL_EVENT_TEXT_EDITING && e.edit.text != nullptr) {
        b.textCopy = e.edit.text;
        b.ev.edit.text = nullptr;
    }
    return b;
}

SDL_WindowID classifySdlEvent(const SDL_Event& e, bool& outWindowTargeted, bool& outGlobal) noexcept {
    outWindowTargeted = false;
    outGlobal = false;
    switch (e.type) {
        case SDL_EVENT_KEY_DOWN:
        case SDL_EVENT_KEY_UP:
            outWindowTargeted = true;
            return e.key.windowID;
        case SDL_EVENT_MOUSE_BUTTON_DOWN:
        case SDL_EVENT_MOUSE_BUTTON_UP:
            outWindowTargeted = true;
            return e.button.windowID;
        case SDL_EVENT_MOUSE_MOTION:
            outWindowTargeted = true;
            return e.motion.windowID;
        case SDL_EVENT_MOUSE_WHEEL:
            outWindowTargeted = true;
            return e.wheel.windowID;
        case SDL_EVENT_TEXT_INPUT:
            outWindowTargeted = true;
            return e.text.windowID;
        case SDL_EVENT_TEXT_EDITING:
            outWindowTargeted = true;
            return e.edit.windowID;
        case SDL_EVENT_QUIT:
        case SDL_EVENT_GAMEPAD_ADDED:
        case SDL_EVENT_GAMEPAD_REMOVED:
        case SDL_EVENT_GAMEPAD_BUTTON_DOWN:
        case SDL_EVENT_GAMEPAD_BUTTON_UP:
        case SDL_EVENT_GAMEPAD_AXIS_MOTION:
            outGlobal = true;
            return 0u;
        default:
            if (e.type >= SDL_EVENT_WINDOW_FIRST && e.type <= SDL_EVENT_WINDOW_LAST) {
                outWindowTargeted = true;
                return e.window.windowID;
            }
            return 0u;
    }
}

} // namespace

const std::vector<std::string>& buttonNames() {
    static const std::vector<std::string> all = [] {
        std::vector<std::string> v;
        v.reserve(std::size(kKeys) + std::size(kMice) + std::size(kPads));
        for (const auto& e : kKeys) v.emplace_back(e.name);
        for (const auto& e : kMice) v.emplace_back(e.name);
        for (const auto& e : kPads) v.emplace_back(e.name);
        return v;
    }();
    return all;
}

struct Window::Impl {
    SDL_Window*                  w = nullptr;
    SDL_WindowID                 windowId = 0u;
#if defined(__APPLE__)
    SDL_MetalView                metalView = nullptr;
#endif
    bool                         quiet = false;
    bool                         headless = false;
    bool                         focused = true;
    bool                         imeActive = false;
    bool                         relativeMouse = false;
    bool                         relativeMouseRequested = false;
    bool                         flushWarpSpikeOnLock = true;
    RelativeMouseState           relState = RelativeMouseState::Unlocked;
    bool                         suppressNextRelMotion = false;
    bool                         consumeRelockMouseUp = false;
    std::string                  relUnlockKey = "Escape";
    std::vector<SDL_Gamepad*>    pads;
    float                        stick[2][2]{};
    std::function<void()>        draw;
    bool                         drawing = false;
    std::vector<std::string>     held;
    std::deque<Happen>           pending;
    std::deque<BufferedSdlEvent> routedEvents;
    std::deque<std::string>      injectedStrings; // Keeps c_str lifetime alive for SDL_PushEvent text pointers

    struct Registry {
        std::mutex                                  mu;
        std::unordered_map<SDL_WindowID, Impl*>     byId;
    };

    static Registry& registry() {
        static Registry reg;
        return reg;
    }

    static bool SDLCALL watch(void* me, SDL_Event* e) {
        auto& m = *static_cast<Impl*>(me);
        if (e->type == SDL_EVENT_MOUSE_WHEEL &&
            e->wheel.windowID == m.windowId &&
            e->wheel.which != SDL_TOUCH_MOUSEID &&
            e->wheel.which != kWheelExplicitMouseId) {
            bool precise = false;
            if (currentCocoaWheelPrecise(precise)) {
                e->wheel.which = precise ? SDL_TOUCH_MOUSEID : kWheelExplicitMouseId;
            }
        }
        if (e->type == SDL_EVENT_WINDOW_EXPOSED &&
            e->window.windowID == m.windowId &&
            e->window.data1 && m.draw && !m.drawing) {
            m.drawing = true;
            m.draw();
            m.drawing = false;
        }
        return true;
    }

    void place(float x, float y, Happen& h) const {
        int a = 1, b = 1;
        SDL_GetWindowSize(w, &a, &b);
        h.mouseX = x;
        h.mouseY = y;
        h.x = x / static_cast<float>(std::max(1, a));
        h.y = y / static_cast<float>(std::max(1, b));
    }

    void trackButton(const std::string& name, bool down) {
        auto it = std::find(held.begin(), held.end(), name);
        if (down) {
            if (it == held.end()) held.push_back(name);
        } else {
            if (it != held.end()) held.erase(it);
        }
    }

    void releaseAllHeld(int64_t tsNs) {
        for (const auto& btn : held) {
            Happen rel{};
            rel.kind      = Happen::Button;
            rel.name      = btn;
            rel.down      = false;
            rel.x         = -1.0f;
            rel.y         = -1.0f;
            rel.ns        = tsNs;
            rel.imeActive = false;
            pending.push_back(std::move(rel));
        }
        held.clear();
    }

    bool applyOsRelativeCapture(bool enable) {
        if (!w) {
            relativeMouse = false;
            return false;
        }
        bool ok = false;
        if (SDL_SetWindowRelativeMouseMode(w, enable)) {
            relativeMouse = SDL_GetWindowRelativeMouseMode(w);
            ok = (relativeMouse == enable);
        } else if (headless) {
            relativeMouse = enable;
            ok = true;
        } else {
            relativeMouse = SDL_GetWindowRelativeMouseMode(w);
            ok = (relativeMouse == enable);
        }
        if (enable && relativeMouse) {
            (void)SDL_GetRelativeMouseState(nullptr, nullptr);
        }
        return ok;
    }

    bool enterLocked(bool flushNextMotion) {
        if (!applyOsRelativeCapture(true)) {
            return false;
        }
        relState = RelativeMouseState::Locked;
        suppressNextRelMotion = flushNextMotion;
        return true;
    }

    void exitLockedTo(RelativeMouseState nextState) {
        (void)applyOsRelativeCapture(false);
        relState = nextState;
        suppressNextRelMotion = false;
    }

    bool isInsideClientRect(float x, float y) const {
        int a = 0, b = 0;
        if (w) SDL_GetWindowSize(w, &a, &b);
        if (a <= 0 || b <= 0) return false;
        return (x >= 0.0f && y >= 0.0f &&
                x < static_cast<float>(a) && y < static_cast<float>(b));
    }

    bool isImeActive() const {
        return (w != nullptr) && SDL_TextInputActive(w) && imeActive;
    }

    float currentDpiScale() const {
        if (!w) return 1.0f;
        float s = SDL_GetWindowDisplayScale(w);
        if (s > 0.0f) return s;
        int pw = 1, ph = 1, rw = 1, rh = 1;
        SDL_GetWindowSize(w, &pw, &ph);
        SDL_GetWindowSizeInPixels(w, &rw, &rh);
        if (pw > 0 && rw > 0) return static_cast<float>(rw) / static_cast<float>(pw);
        return 1.0f;
    }

    bool read(const SDL_Event& e, Happen& h) {
        h = Happen{};
        h.windowFocused = focused;
        const int64_t curNs = nowNs();
        const int64_t sdlNow = static_cast<int64_t>(SDL_GetTicksNS());
        const int64_t evTs = static_cast<int64_t>(e.common.timestamp);
        h.ns = (evTs > 0) ? (curNs - sdlNow + evTs) : curNs;
        const char* n = nullptr;

        switch (e.type) {
            case SDL_EVENT_KEY_DOWN:
            case SDL_EVENT_KEY_UP:
                if (e.key.repeat || !(n = nameOf(kKeys, e.key.scancode))) return false;
                if (e.key.down && relState == RelativeMouseState::Locked &&
                    !relUnlockKey.empty() && relUnlockKey == n) {
                    exitLockedTo(RelativeMouseState::PausedByEscape);
                }
                h.kind          = Happen::Button;
                h.name          = n;
                h.down          = e.key.down;
                h.x             = -1.0f;
                h.y             = -1.0f;
                h.imeActive     = isImeActive();
                h.relativeMouse = (relState == RelativeMouseState::Locked && relativeMouse);
                trackButton(h.name, h.down);
                return true;

            case SDL_EVENT_MOUSE_BUTTON_DOWN:
            case SDL_EVENT_MOUSE_BUTTON_UP:
                if (!(n = nameOf(kMice, e.button.button))) return false;
                if (e.button.button == SDL_BUTTON_LEFT) {
                    if (e.button.down && focused && relativeMouseRequested &&
                        (relState == RelativeMouseState::PausedByEscape ||
                         relState == RelativeMouseState::SuspendedByFocusLoss) &&
                        isInsideClientRect(e.button.x, e.button.y)) {
                        if (enterLocked(flushWarpSpikeOnLock)) {
                            consumeRelockMouseUp = true;
                            return false;
                        }
                    } else if (!e.button.down && consumeRelockMouseUp) {
                        consumeRelockMouseUp = false;
                        return false;
                    } else if (e.button.down) {
                        consumeRelockMouseUp = false;
                    }
                }
                h.kind          = Happen::Button;
                h.name          = n;
                h.down          = e.button.down;
                h.imeActive     = isImeActive();
                h.relativeMouse = (relState == RelativeMouseState::Locked && relativeMouse);
                place(e.button.x, e.button.y, h);
                trackButton(h.name, h.down);
                return true;

            case SDL_EVENT_MOUSE_MOTION:
                h.kind          = Happen::Point;
                h.imeActive     = isImeActive();
                if (relState == RelativeMouseState::Locked && relativeMouse) {
                    if (suppressNextRelMotion) {
                        suppressNextRelMotion = false;
                        h.relX = 0.0f;
                        h.relY = 0.0f;
                    } else {
                        h.relX = e.motion.xrel;
                        h.relY = e.motion.yrel;
                    }
                    h.relativeMouse = true;
                } else if (relState == RelativeMouseState::PausedByEscape ||
                           relState == RelativeMouseState::SuspendedByFocusLoss) {
                    h.relX          = 0.0f;
                    h.relY          = 0.0f;
                    h.relativeMouse = false;
                } else {
                    h.relX          = e.motion.xrel;
                    h.relY          = e.motion.yrel;
                    h.relativeMouse = false;
                }
                place(e.motion.x, e.motion.y, h);
                return true;

            case SDL_EVENT_MOUSE_WHEEL: {
                h.kind         = Happen::Wheel;
                h.imeActive    = isImeActive();
                const bool flipped = (e.wheel.direction == SDL_MOUSEWHEEL_FLIPPED);
                h.wheelFlipped = flipped;
                // SDL3 does NOT negate x/y/integer_x/integer_y when direction == SDL_MOUSEWHEEL_FLIPPED;
                // normalize sign here so +wheelY is always away from user and +wheelX is right.
                const float sign = flipped ? -1.0f : 1.0f;
                const float wx   = e.wheel.x * sign;
                const float wy   = e.wheel.y * sign;
                h.wheelX         = (wx == 0.0f) ? 0.0f : wx;
                h.wheelY         = (wy == 0.0f) ? 0.0f : wy;
                auto normalizeInt = [&](Sint32 v) noexcept -> int32_t {
                    if (!flipped) return static_cast<int32_t>(v);
                    if (v == std::numeric_limits<Sint32>::min()) {
                        return std::numeric_limits<int32_t>::max();
                    }
                    return -static_cast<int32_t>(v);
                };
                h.wheelStepsX = normalizeInt(e.wheel.integer_x);
                h.wheelStepsY = normalizeInt(e.wheel.integer_y);
                bool isTrackpad = false;
                if (e.wheel.which == SDL_TOUCH_MOUSEID) {
                    isTrackpad = true;
                } else if (e.wheel.which == kWheelExplicitMouseId) {
                    isTrackpad = false;
                } else {
                    const float ax = std::abs(e.wheel.x);
                    const float ay = std::abs(e.wheel.y);
                    const float fx = std::abs(ax - std::round(ax));
                    const float fy = std::abs(ay - std::round(ay));
                    isTrackpad = (fx > 1e-4f) || (fy > 1e-4f);
                }
                h.wheelTrackpad = isTrackpad;
                h.wheelDevice   = isTrackpad ? WheelDevice::Trackpad : WheelDevice::Mouse;
                place(e.wheel.mouse_x, e.wheel.mouse_y, h);
                return true;
            }

            case SDL_EVENT_TEXT_INPUT:
                h.kind      = Happen::TextInput;
                h.text      = e.text.text ? e.text.text : "";
                h.imeActive = true;
                return true;

            case SDL_EVENT_TEXT_EDITING:
                h.kind       = Happen::TextEditing;
                h.text       = e.edit.text ? e.edit.text : "";
                h.editStart  = e.edit.start;
                h.editLength = e.edit.length;
                h.imeActive  = true;
                return true;

            case SDL_EVENT_GAMEPAD_ADDED:
                if (auto* p = SDL_OpenGamepad(e.gdevice.which)) pads.push_back(p);
                return false;

            case SDL_EVENT_GAMEPAD_REMOVED:
                std::erase_if(pads, [&](SDL_Gamepad* p) {
                    if (SDL_GetGamepadID(p) != e.gdevice.which) return false;
                    SDL_CloseGamepad(p);
                    return true;
                });
                releaseAllHeld(h.ns);
                h.kind = Happen::Blur;
                return true;

            case SDL_EVENT_GAMEPAD_BUTTON_DOWN:
            case SDL_EVENT_GAMEPAD_BUTTON_UP:
                if (!(n = nameOf(kPads, e.gbutton.button))) return false;
                h.kind      = Happen::Button;
                h.name      = n;
                h.down      = e.gbutton.down;
                h.x         = -1.0f;
                h.y         = -1.0f;
                h.imeActive = isImeActive();
                trackButton(h.name, h.down);
                return true;

            case SDL_EVENT_GAMEPAD_AXIS_MOTION: {
                const int a = e.gaxis.axis;
                const float v = std::clamp(static_cast<float>(e.gaxis.value) / 32767.0f, -1.0f, 1.0f);
                h.kind = Happen::Stick;
                if (a <= SDL_GAMEPAD_AXIS_RIGHTY) {
                    stick[a / 2][a % 2] = v;
                    h.name = (a / 2) ? "PadRight" : "PadLeft";
                    h.x = stick[a / 2][0];
                    h.y = stick[a / 2][1];
                } else {
                    h.name = (a == SDL_GAMEPAD_AXIS_LEFT_TRIGGER) ? "PadLeftTrigger" : "PadRightTrigger";
                    h.x = v;
                }
                return true;
            }

            case SDL_EVENT_WINDOW_RESIZED:
            case SDL_EVENT_WINDOW_PIXEL_SIZE_CHANGED:
                h.kind = Happen::Resized;
                if (!SDL_GetWindowSize(w, &h.width, &h.height)) {
                    h.width = e.window.data1;
                    h.height = e.window.data2;
                }
                if (!SDL_GetWindowSizeInPixels(w, &h.pixelWidth, &h.pixelHeight)) {
                    h.pixelWidth = h.width;
                    h.pixelHeight = h.height;
                }
                h.dpiScale = currentDpiScale();
                return true;

            case SDL_EVENT_WINDOW_MINIMIZED:
                if (relativeMouseRequested && relState != RelativeMouseState::SuspendedByFocusLoss) {
                    exitLockedTo(RelativeMouseState::SuspendedByFocusLoss);
                    releaseAllHeld(h.ns);
                }
                consumeRelockMouseUp = false;
                h.kind = Happen::Hidden;
                return true;

            case SDL_EVENT_WINDOW_RESTORED:
                h.kind = Happen::Shown;
                return true;

            case SDL_EVENT_WINDOW_FOCUS_GAINED:
                focused = true;
                h.windowFocused = true;
                h.kind = Happen::Focus;
                return true;

            case SDL_EVENT_WINDOW_FOCUS_LOST:
                // Mandatory contract: immediately release cursor capture and synthesize releases
                // for EVERY currently held key/button.
                focused = false;
                h.windowFocused = false;
                if (relativeMouseRequested) {
                    exitLockedTo(RelativeMouseState::SuspendedByFocusLoss);
                }
                consumeRelockMouseUp = false;
                releaseAllHeld(h.ns);
                h.kind = Happen::Blur;
                return true;

            case SDL_EVENT_WINDOW_CLOSE_REQUESTED:
            case SDL_EVENT_QUIT:
                h.kind = Happen::Close;
                return true;

            default:
                return false;
        }
    }
};

Window::Window(const WindowRequest& r) : m(new Impl) {
    if (r.headless && r.vulkanSurface) {
        throw std::runtime_error(
            "PLATFORM_WINDOW_FAILED: incompatible WindowRequest: headless=true cannot be combined with vulkanSurface=true");
    }

    m->quiet    = r.quiet;
    m->headless = r.headless;

    const char* quietStr = r.quiet ? "1" : "0";
    SDL_SetHint(SDL_HINT_NO_SIGNAL_HANDLERS, "1");
    SDL_SetHint(SDL_HINT_MAC_BACKGROUND_APP, quietStr);
    SDL_SetHint(SDL_HINT_VIDEO_ALLOW_SCREENSAVER, quietStr);
    SDL_SetHint(SDL_HINT_WINDOW_ACTIVATE_WHEN_SHOWN, r.quiet ? "0" : "1");
    SDL_SetHint(SDL_HINT_WINDOW_ACTIVATE_WHEN_RAISED, r.quiet ? "0" : "1");

    if (r.headless) {
        const char* envDriver = std::getenv("SDL_VIDEODRIVER");
        if (!envDriver || envDriver[0] == '\0') {
            SDL_SetHint(SDL_HINT_VIDEO_DRIVER, "dummy");
        }
    }

    const SDL_InitFlags sub = (r.quiet || r.headless)
        ? SDL_INIT_VIDEO
        : (SDL_INIT_VIDEO | SDL_INIT_GAMEPAD);
    if (!SDL_InitSubSystem(sub)) {
        sdlFail("SDL_InitSubSystem failed");
    }

    noDocuments();
    if (r.quiet) quietApp();

    SDL_WindowFlags flags = SDL_WINDOW_HIDDEN | SDL_WINDOW_RESIZABLE | SDL_WINDOW_HIGH_PIXEL_DENSITY;
    if (r.quiet) flags |= SDL_WINDOW_NOT_FOCUSABLE;
    if (r.vulkanSurface) flags |= SDL_WINDOW_VULKAN;

    m->w = SDL_CreateWindow(r.title.c_str(), r.width, r.height, flags);
    if (!m->w) {
        SDL_QuitSubSystem(sub);
        sdlFail("SDL_CreateWindow failed");
    }
    m->windowId = SDL_GetWindowID(m->w);
    {
        auto& reg = Impl::registry();
        std::lock_guard<std::mutex> lk(reg.mu);
        reg.byId[m->windowId] = m.get();
    }
    SDL_SetWindowMinimumSize(m->w, 320, 200);

    if (r.quiet && !r.headless) {
        SDL_Rect a{};
        int top = 0, left = 0, bottom = 0, right = 0;
        SDL_GetWindowBordersSize(m->w, &top, &left, &bottom, &right);
        if (SDL_GetDisplayUsableBounds(SDL_GetPrimaryDisplay(), &a)) {
            SDL_SetWindowPosition(m->w, a.x + a.w - r.width - right - 16, a.y + a.h - r.height - bottom - 16);
        }
    }

    if (!r.headless) {
        installCocoaWheelHook(SDL_GetPointerProperty(
            SDL_GetWindowProperties(m->w), SDL_PROP_WINDOW_COCOA_WINDOW_POINTER, nullptr));
        SDL_ShowWindow(m->w);
        if (r.quiet) {
            quietWindow(SDL_GetPointerProperty(
                SDL_GetWindowProperties(m->w), SDL_PROP_WINDOW_COCOA_WINDOW_POINTER, nullptr));
        }
    }
    SDL_AddEventWatch(Impl::watch, m.get());
}

Window::~Window() {
    if (!m) return;
    SDL_RemoveEventWatch(Impl::watch, m.get());
    if (m->windowId != 0u) {
        auto& reg = Impl::registry();
        std::lock_guard<std::mutex> lk(reg.mu);
        auto it = reg.byId.find(m->windowId);
        if (it != reg.byId.end() && it->second == m.get()) {
            reg.byId.erase(it);
        }
        m->windowId = 0u;
    }
    if (m->w && (m->imeActive || SDL_TextInputActive(m->w))) {
        SDL_StopTextInput(m->w);
        m->imeActive = false;
    }
    for (auto* p : m->pads) SDL_CloseGamepad(p);
    m->pads.clear();
#if defined(__APPLE__)
    if (m->metalView) {
        SDL_Metal_DestroyView(m->metalView);
        m->metalView = nullptr;
    }
#endif
    if (m->w) {
        SDL_DestroyWindow(m->w);
        m->w = nullptr;
    }
    SDL_PumpEvents();
    const SDL_InitFlags sub = (m->quiet || m->headless)
        ? SDL_INIT_VIDEO
        : (SDL_INIT_VIDEO | SDL_INIT_GAMEPAD);
    SDL_QuitSubSystem(sub);
}

bool Window::next(Happen& h) {
    if (!m->pending.empty()) {
        h = std::move(m->pending.front());
        m->pending.pop_front();
        return true;
    }
    while (true) {
        BufferedSdlEvent queued{};
        bool hasQueued = false;
        {
            auto& reg = Impl::registry();
            std::lock_guard<std::mutex> lk(reg.mu);
            if (!m->routedEvents.empty()) {
                queued = std::move(m->routedEvents.front());
                m->routedEvents.pop_front();
                hasQueued = true;
            }
        }
        if (!hasQueued) break;
        SDL_Event ev = queued.ev;
        if (ev.type == SDL_EVENT_TEXT_INPUT) {
            ev.text.text = queued.textCopy.c_str();
        } else if (ev.type == SDL_EVENT_TEXT_EDITING) {
            ev.edit.text = queued.textCopy.c_str();
        }
        if (m->read(ev, h)) return true;
        if (!m->pending.empty()) {
            h = std::move(m->pending.front());
            m->pending.pop_front();
            return true;
        }
    }
    SDL_Event e;
    while (SDL_PollEvent(&e)) {
        bool targeted = false;
        bool global = false;
        const SDL_WindowID targetId = classifySdlEvent(e, targeted, global);
        if (targeted) {
            if (targetId == m->windowId) {
                if (m->read(e, h)) return true;
                if (!m->pending.empty()) {
                    h = std::move(m->pending.front());
                    m->pending.pop_front();
                    return true;
                }
            } else if (targetId != 0u) {
                auto& reg = Impl::registry();
                std::lock_guard<std::mutex> lk(reg.mu);
                auto it = reg.byId.find(targetId);
                if (it != reg.byId.end() && it->second != nullptr && it->second != m.get()) {
                    it->second->routedEvents.push_back(makeBufferedEvent(e));
                }
            } else {
                // Windowless targeted event: deliver to focused window (or sole active window).
                bool deliverHere = false;
                {
                    auto& reg = Impl::registry();
                    std::lock_guard<std::mutex> lk(reg.mu);
                    if (reg.byId.size() <= 1u || m->focused) {
                        deliverHere = true;
                    } else {
                        for (auto& [id, peer] : reg.byId) {
                            if (peer != nullptr && peer != m.get() && peer->focused) {
                                peer->routedEvents.push_back(makeBufferedEvent(e));
                                break;
                            }
                        }
                    }
                }
                if (deliverHere && m->read(e, h)) return true;
            }
        } else if (global) {
            {
                auto& reg = Impl::registry();
                std::lock_guard<std::mutex> lk(reg.mu);
                for (auto& [id, peer] : reg.byId) {
                    if (peer != nullptr && peer != m.get()) {
                        peer->routedEvents.push_back(makeBufferedEvent(e));
                    }
                }
            }
            if (m->read(e, h)) return true;
            if (!m->pending.empty()) {
                h = std::move(m->pending.front());
                m->pending.pop_front();
                return true;
            }
        }
    }
    return false;
}

void Window::wait(double ms) {
    if (!m->pending.empty()) return;
    {
        auto& reg = Impl::registry();
        std::lock_guard<std::mutex> lk(reg.mu);
        if (!m->routedEvents.empty()) return;
    }
    SDL_WaitEventTimeout(nullptr, std::max(1, static_cast<int>(ms)));
}

bool Window::minimized() const {
    return (SDL_GetWindowFlags(m->w) & SDL_WINDOW_MINIMIZED) != 0;
}

bool Window::visible() const {
    const SDL_WindowFlags f = SDL_GetWindowFlags(m->w);
    return (f & (SDL_WINDOW_MINIMIZED | SDL_WINDOW_OCCLUDED | SDL_WINDOW_HIDDEN)) == 0;
}

double Window::refreshHz() const {
    const SDL_DisplayMode* d = SDL_GetCurrentDisplayMode(SDL_GetDisplayForWindow(m->w));
    return d ? static_cast<double>(d->refresh_rate) : 0.0;
}

float Window::dpiScale() const {
    return m->currentDpiScale();
}

void Window::size(int& points_w, int& points_h, int& pixels_w, int& pixels_h) const {
    SDL_GetWindowSize(m->w, &points_w, &points_h);
    SDL_GetWindowSizeInPixels(m->w, &pixels_w, &pixels_h);
}

void Window::resize(int points_w, int points_h) {
    if (!SDL_SetWindowSize(m->w, points_w, points_h)) {
        sdlFail("SDL_SetWindowSize failed");
    }
}

void Window::minimize() {
    if (!SDL_MinimizeWindow(m->w)) sdlFail("SDL_MinimizeWindow failed");
}

void Window::restore() {
    if (!SDL_RestoreWindow(m->w)) sdlFail("SDL_RestoreWindow failed");
}

void Window::whileDragging(std::function<void()> draw) {
    m->draw = std::move(draw);
}

bool Window::setRelativeMouseMode(bool enabled) {
    return setRelativeMouseRequested(enabled, /*flushWarpSpikeOnLock=*/false);
}

bool Window::relativeMouseMode() const {
    if (!m) return false;
    return (m->relState == RelativeMouseState::Locked) && m->relativeMouse;
}

bool Window::setRelativeMouseRequested(bool requested, bool flushWarpSpikeOnLock) {
    if (!m || !m->w) return false;
    if (!requested) {
        m->relativeMouseRequested = false;
        m->exitLockedTo(RelativeMouseState::Unlocked);
        return !m->relativeMouse;
    }
    m->relativeMouseRequested = true;
    m->flushWarpSpikeOnLock   = flushWarpSpikeOnLock;
    if (m->relState == RelativeMouseState::Locked && m->relativeMouse) {
        return true;
    }
    if (m->focused && !minimized()) {
        return m->enterLocked(m->flushWarpSpikeOnLock);
    }
    m->exitLockedTo(RelativeMouseState::SuspendedByFocusLoss);
    return true;
}

bool Window::relativeMouseRequested() const {
    if (!m) return false;
    return m->relativeMouseRequested;
}

RelativeMouseState Window::relativeMouseState() const {
    if (!m) return RelativeMouseState::Unlocked;
    return m->relState;
}

void Window::setRelativeMouseUnlockKey(std::string_view keyName) {
    if (!m || keyName.empty()) return;
    m->relUnlockKey = std::string(keyName);
}

bool Window::startTextInput(int x, int y, int w, int h, int cursor) {
    if (!m || !m->w) return false;
    SDL_Rect area{x, y, std::max(1, w), std::max(1, h)};
    SDL_SetTextInputArea(m->w, &area, cursor);
    if (!SDL_StartTextInput(m->w)) {
        m->imeActive = SDL_TextInputActive(m->w);
        return false;
    }
    m->imeActive = SDL_TextInputActive(m->w);
    return m->imeActive;
}

bool Window::stopTextInput() {
    if (!m || !m->w) return false;
    const bool ok = SDL_StopTextInput(m->w);
    m->imeActive = SDL_TextInputActive(m->w);
    return ok && !m->imeActive;
}

bool Window::textInputActive() const {
    return m->isImeActive();
}

bool Window::focused() const {
    return m->focused;
}

std::vector<std::string> Window::heldButtons() const {
    return m->held;
}

void* Window::handle() const {
    return m->w;
}

void* Window::nativeCocoaWindow() const {
    if (!m->w) return nullptr;
    return SDL_GetPointerProperty(
        SDL_GetWindowProperties(m->w), SDL_PROP_WINDOW_COCOA_WINDOW_POINTER, nullptr);
}

void* Window::createMetalLayer() const {
#if defined(__APPLE__)
    if (!m->w) return nullptr;
    if (!m->metalView) {
        m->metalView = SDL_Metal_CreateView(m->w);
    }
    return m->metalView ? SDL_Metal_GetLayer(m->metalView) : nullptr;
#else
    return nullptr;
#endif
}

std::vector<std::string> Window::requiredVulkanInstanceExtensions() const {
    std::vector<std::string> out;
    Uint32 count = 0;
    const char* const* exts = SDL_Vulkan_GetInstanceExtensions(&count);
    if (!exts || count == 0) return out;
    out.reserve(count);
    for (Uint32 i = 0; i < count; ++i) {
        if (exts[i]) out.emplace_back(exts[i]);
    }
    return out;
}

bool Window::createVulkanSurface(void* vkInstance,
                                 const void* vkAllocationCallbacks,
                                 void* outVkSurfaceKhr,
                                 std::string* outError) const {
    if (!m->w || !vkInstance || !outVkSurfaceKhr) {
        if (outError) *outError = "createVulkanSurface: invalid argument";
        return false;
    }
    const bool ok = SDL_Vulkan_CreateSurface(
        m->w,
        reinterpret_cast<VkInstance>(vkInstance),
        reinterpret_cast<const VkAllocationCallbacks*>(vkAllocationCallbacks),
        reinterpret_cast<VkSurfaceKHR*>(outVkSurfaceKhr));
    if (!ok && outError) {
        const char* err = SDL_GetError();
        *outError = err ? err : "SDL_Vulkan_CreateSurface failed";
    }
    return ok;
}

bool Window::injectKey(std::string_view buttonName, bool down) {
    int sc = codeOf(kKeys, buttonName);
    if (sc < 0) {
        if (buttonName == "LShift" || buttonName == "LeftShift") sc = SDL_SCANCODE_LSHIFT;
        else if (buttonName == "RightShift") sc = SDL_SCANCODE_RSHIFT;
        else if (buttonName == "LCtrl" || buttonName == "LeftCtrl") sc = SDL_SCANCODE_LCTRL;
        else if (buttonName == "RightCtrl") sc = SDL_SCANCODE_RCTRL;
        else if (buttonName == "LAlt" || buttonName == "LeftAlt") sc = SDL_SCANCODE_LALT;
        else if (buttonName == "RightAlt") sc = SDL_SCANCODE_RALT;
    }
    if (sc < 0) return false;
    SDL_Event e{};
    e.type             = down ? SDL_EVENT_KEY_DOWN : SDL_EVENT_KEY_UP;
    e.key.timestamp    = SDL_GetTicksNS();
    e.key.windowID     = SDL_GetWindowID(m->w);
    e.key.scancode     = static_cast<SDL_Scancode>(sc);
    e.key.down         = down;
    e.key.repeat       = false;
    return SDL_PushEvent(&e);
}

bool Window::injectMouseButton(std::string_view buttonName, bool down, float px_x, float px_y) {
    const int btn = codeOf(kMice, buttonName);
    if (btn < 0) return false;
    SDL_Event e{};
    e.type             = down ? SDL_EVENT_MOUSE_BUTTON_DOWN : SDL_EVENT_MOUSE_BUTTON_UP;
    e.button.timestamp = SDL_GetTicksNS();
    e.button.windowID  = SDL_GetWindowID(m->w);
    e.button.button    = static_cast<Uint8>(btn);
    e.button.down      = down;
    e.button.x         = px_x;
    e.button.y         = px_y;
    return SDL_PushEvent(&e);
}

bool Window::injectMouseMotion(float px_x, float px_y) {
    return injectMouseMotion(px_x, px_y, 0.0f, 0.0f);
}

bool Window::injectMouseMotion(float px_x, float px_y, float rel_x, float rel_y) {
    SDL_Event e{};
    e.type             = SDL_EVENT_MOUSE_MOTION;
    e.motion.timestamp = SDL_GetTicksNS();
    e.motion.windowID  = SDL_GetWindowID(m->w);
    e.motion.x         = px_x;
    e.motion.y         = px_y;
    e.motion.xrel      = rel_x;
    e.motion.yrel      = rel_y;
    return SDL_PushEvent(&e);
}

bool Window::injectGamepadButton(std::string_view buttonName, bool down) {
    const int btn = codeOf(kPads, buttonName);
    if (btn < 0) return false;
    SDL_Event e{};
    e.type              = down ? SDL_EVENT_GAMEPAD_BUTTON_DOWN : SDL_EVENT_GAMEPAD_BUTTON_UP;
    e.gbutton.timestamp = SDL_GetTicksNS();
    e.gbutton.button    = static_cast<Uint8>(btn);
    e.gbutton.down      = down;
    return SDL_PushEvent(&e);
}

bool Window::injectGamepadAxis(std::string_view stickName, float x, float y) {
    auto toS16 = [](float v) noexcept -> Sint16 {
        const float c = std::clamp(v, -1.0f, 1.0f);
        const float scaled = c * 32767.0f;
        return static_cast<Sint16>(scaled >= 0.0f ? (scaled + 0.5f) : (scaled - 0.5f));
    };
    auto pushAxis = [&](SDL_GamepadAxis axis, Sint16 val) -> bool {
        SDL_Event e{};
        e.type            = SDL_EVENT_GAMEPAD_AXIS_MOTION;
        e.gaxis.timestamp = SDL_GetTicksNS();
        e.gaxis.axis      = static_cast<Uint8>(axis);
        e.gaxis.value     = val;
        return SDL_PushEvent(&e);
    };
    if (stickName == "PadLeft") {
        // Pre-populate both axes so the single emitted event reflects (x, y) cleanly.
        m->stick[0][0] = std::clamp(x, -1.0f, 1.0f);
        return pushAxis(SDL_GAMEPAD_AXIS_LEFTY, toS16(y));
    }
    if (stickName == "PadRight") {
        m->stick[1][0] = std::clamp(x, -1.0f, 1.0f);
        return pushAxis(SDL_GAMEPAD_AXIS_RIGHTY, toS16(y));
    }
    if (stickName == "PadLeftTrigger") {
        return pushAxis(SDL_GAMEPAD_AXIS_LEFT_TRIGGER, toS16(std::clamp(x, 0.0f, 1.0f)));
    }
    if (stickName == "PadRightTrigger") {
        return pushAxis(SDL_GAMEPAD_AXIS_RIGHT_TRIGGER, toS16(std::clamp(x, 0.0f, 1.0f)));
    }
    return false;
}

bool Window::injectMouseWheel(float wheel_x, float wheel_y,
                              float px_x, float px_y,
                              bool flipped,
                              bool trackpad) {
    return injectMouseWheel(wheel_x, wheel_y,
                            static_cast<int32_t>(wheel_x),
                            static_cast<int32_t>(wheel_y),
                            px_x, px_y, flipped, trackpad);
}

bool Window::injectMouseWheel(float wheel_x, float wheel_y,
                              int32_t integer_x, int32_t integer_y,
                              float px_x, float px_y,
                              bool flipped,
                              bool trackpad) {
    SDL_Event e{};
    e.type            = SDL_EVENT_MOUSE_WHEEL;
    e.wheel.timestamp = SDL_GetTicksNS();
    e.wheel.windowID  = SDL_GetWindowID(m->w);
    e.wheel.which     = trackpad ? SDL_TOUCH_MOUSEID : kWheelExplicitMouseId;
    e.wheel.x         = wheel_x;
    e.wheel.y         = wheel_y;
    e.wheel.direction = flipped ? SDL_MOUSEWHEEL_FLIPPED : SDL_MOUSEWHEEL_NORMAL;
    e.wheel.mouse_x   = px_x;
    e.wheel.mouse_y   = px_y;
    e.wheel.integer_x = static_cast<Sint32>(integer_x);
    e.wheel.integer_y = static_cast<Sint32>(integer_y);
    return SDL_PushEvent(&e);
}

bool Window::injectTextEditing(std::string_view utf8, int32_t start, int32_t length) {
    m->injectedStrings.emplace_back(utf8);
    if (m->injectedStrings.size() > 256) m->injectedStrings.pop_front();
    SDL_Event e{};
    e.type           = SDL_EVENT_TEXT_EDITING;
    e.edit.timestamp = SDL_GetTicksNS();
    e.edit.windowID  = SDL_GetWindowID(m->w);
    e.edit.text      = m->injectedStrings.back().c_str();
    e.edit.start     = start;
    e.edit.length    = length;
    return SDL_PushEvent(&e);
}

bool Window::injectTextInput(std::string_view utf8) {
    m->injectedStrings.emplace_back(utf8);
    if (m->injectedStrings.size() > 256) m->injectedStrings.pop_front();
    SDL_Event e{};
    e.type           = SDL_EVENT_TEXT_INPUT;
    e.text.timestamp = SDL_GetTicksNS();
    e.text.windowID  = SDL_GetWindowID(m->w);
    e.text.text      = m->injectedStrings.back().c_str();
    return SDL_PushEvent(&e);
}

bool Window::injectFocusLost() {
    SDL_Event e{};
    e.type             = SDL_EVENT_WINDOW_FOCUS_LOST;
    e.window.timestamp = SDL_GetTicksNS();
    e.window.windowID  = SDL_GetWindowID(m->w);
    return SDL_PushEvent(&e);
}

bool Window::injectFocusGained() {
    SDL_Event e{};
    e.type             = SDL_EVENT_WINDOW_FOCUS_GAINED;
    e.window.timestamp = SDL_GetTicksNS();
    e.window.windowID  = SDL_GetWindowID(m->w);
    return SDL_PushEvent(&e);
}

bool Window::injectResize(int points_w, int points_h) {
    if (!m || !m->w || points_w <= 0 || points_h <= 0) return false;
    if (!SDL_SetWindowSize(m->w, points_w, points_h)) {
        return false;
    }
    int confirmedW = 0;
    int confirmedH = 0;
    if (!SDL_GetWindowSize(m->w, &confirmedW, &confirmedH) || confirmedW <= 0 || confirmedH <= 0) {
        return false;
    }
    SDL_Event e{};
    e.type             = SDL_EVENT_WINDOW_PIXEL_SIZE_CHANGED;
    e.window.timestamp = SDL_GetTicksNS();
    e.window.windowID  = SDL_GetWindowID(m->w);
    e.window.data1     = confirmedW;
    e.window.data2     = confirmedH;
    return SDL_PushEvent(&e);
}

bool Window::injectClose() {
    SDL_Event e{};
    e.type             = SDL_EVENT_WINDOW_CLOSE_REQUESTED;
    e.window.timestamp = SDL_GetTicksNS();
    e.window.windowID  = SDL_GetWindowID(m->w);
    return SDL_PushEvent(&e);
}

#if !defined(__APPLE__)
void noDocuments() {}
void quietApp() {}
void quietWindow(void*) {}
void installCocoaWheelHook(void*) {}
bool currentCocoaWheelPrecise(bool&) noexcept { return false; }
int  frontApp() { return 0; }
bool inFront() { return false; }
#endif

} // namespace ae::platform
