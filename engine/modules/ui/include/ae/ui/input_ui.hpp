#pragma once
// ae/ui/input_ui.hpp — Deterministic Hit-Testing, Focus Navigation, IME Text Buffer & Action Mapping

#include "ae/ui/layout.hpp"

#include <cstdint>
#include <string>
#include <string_view>
#include <vector>

namespace ae::ui {

// =========================================================================
// 1. Physical Input Codes & Modifiers
// =========================================================================
enum class InputDevice : uint32_t {
    KEYBOARD = 0u,
    MOUSE    = 1u,
    GAMEPAD  = 2u
};

enum class KeyCode : uint32_t {
    NONE       = 0u,
    TAB        = 1u,
    ENTER      = 2u,
    ESCAPE     = 3u,
    SPACE      = 4u,
    BACKSPACE  = 5u,
    DELETE_KEY = 6u,
    LEFT       = 7u,
    RIGHT      = 8u,
    UP         = 9u,
    DOWN       = 10u,
    KEY_W      = 20u,
    KEY_A      = 21u,
    KEY_S      = 22u,
    KEY_D      = 23u,
    KEY_E      = 24u,
    KEY_Q      = 25u,
    KEY_1      = 31u,
    KEY_2      = 32u,
    KEY_3      = 33u
};

enum class MouseButton : uint32_t {
    LEFT   = 0u,
    RIGHT  = 1u,
    MIDDLE = 2u
};

enum class GamepadButton : uint32_t {
    DPAD_UP    = 0u,
    DPAD_DOWN  = 1u,
    DPAD_LEFT  = 2u,
    DPAD_RIGHT = 3u,
    SOUTH      = 4u,
    EAST       = 5u,
    WEST       = 6u,
    NORTH      = 7u,
    START      = 8u
};

inline constexpr uint32_t AE_MOD_NONE  = 0u;
inline constexpr uint32_t AE_MOD_SHIFT = 1u << 0u;
inline constexpr uint32_t AE_MOD_CTRL  = 1u << 1u;
inline constexpr uint32_t AE_MOD_ALT   = 1u << 2u;

enum class FocusMoveDir : uint32_t {
    NEXT  = 0u,
    PREV  = 1u,
    UP    = 2u,
    DOWN  = 3u,
    LEFT  = 4u,
    RIGHT = 5u
};

// =========================================================================
// 2. UI Pointer & Focus Events
// =========================================================================
enum class UiEventKind : uint32_t {
    HOVER_ENTER  = 0u,
    HOVER_LEAVE  = 1u,
    POINTER_DOWN = 2u,
    POINTER_UP   = 3u,
    CLICK        = 4u,
    DRAG_BEGIN   = 5u,
    DRAG_MOVE    = 6u,
    DRAG_END     = 7u,
    FOCUS_CHANGE = 8u,
    FOCUS_LOST   = 9u
};

struct UiEvent {
    UiEventKind kind    = UiEventKind::CLICK;
    uint32_t    node_id = kInvalidNodeId;
    uint32_t    prev_id = kInvalidNodeId;
    float       x_px    = 0.0f;
    float       y_px    = 0.0f;
};

// =========================================================================
// 3. IME / UTF-8 Text Input Buffer
// =========================================================================
class ImeTextBuffer {
public:
    void clear() noexcept {
        committed_.clear();
        composition_.clear();
        cursor_byte_ = 0u;
    }

    // Updates live IME pre-edit string (e.g. CJK multi-key composition sequence).
    void set_composition(std::string_view utf8);

    // Commits validated UTF-8 text at cursor and clears composition.
    void commit_text(std::string_view utf8);

    // Cancels active IME composition without modifying committed text.
    void cancel_composition() noexcept { composition_.clear(); }

    // Safe UTF-8 codepoint backspace: if composing, pops last composition codepoint;
    // otherwise deletes the exact UTF-8 codepoint before cursor_byte_.
    bool backspace();

    // Safe UTF-8 codepoint forward delete at cursor_byte_.
    bool delete_forward();

    void move_cursor_left() noexcept;
    void move_cursor_right() noexcept;
    void move_cursor_home() noexcept { cursor_byte_ = 0u; }
    void move_cursor_end() noexcept { cursor_byte_ = committed_.size(); }

    [[nodiscard]] const std::string& committed() const noexcept { return committed_; }
    [[nodiscard]] const std::string& composition() const noexcept { return composition_; }
    [[nodiscard]] size_t             cursor_byte() const noexcept { return cursor_byte_; }
    [[nodiscard]] bool               is_composing() const noexcept { return !composition_.empty(); }

    // Returns combined text for display + byte span of active composition underline.
    [[nodiscard]] std::string display_text(size_t* out_comp_start = nullptr, size_t* out_comp_len = nullptr) const;

private:
    std::string committed_;
    std::string composition_;
    size_t      cursor_byte_ = 0u;
};

// =========================================================================
// 4. Deterministic Action Mapping Table (Game Action ID <-> Physical Input)
// =========================================================================
enum class ActionPhase : uint32_t {
    PRESSED  = 0u,
    HELD     = 1u,
    RELEASED = 2u
};

struct ActionBinding {
    uint32_t    action_id = 0u;
    InputDevice device    = InputDevice::KEYBOARD;
    uint32_t    code      = 0u; // KeyCode / MouseButton / GamepadButton cast to uint32_t
    uint32_t    mod_mask  = AE_MOD_NONE;
};

struct AeUiActionEvent {
    uint32_t    action_id = 0u;
    ActionPhase phase     = ActionPhase::PRESSED;
    float       value     = 1.0f;
    InputDevice device    = InputDevice::KEYBOARD;
    uint32_t    code      = 0u;
};

class ActionMapper {
public:
    void clear_bindings() noexcept { bindings_.clear(); }
    void bind(ActionBinding binding);

    // Feed physical button press/release; appends normalized deterministic AeUiActionEvents.
    void on_physical_input(
        InputDevice device,
        uint32_t    code,
        bool        pressed,
        uint32_t    mod_mask,
        std::vector<AeUiActionEvent>& out_events
    );

    // Contract: window focus lost releases EVERY pressed physical input and emits RELEASED for active actions.
    void on_window_focus_lost(std::vector<AeUiActionEvent>& out_events);

    [[nodiscard]] bool is_action_active(uint32_t action_id) const noexcept;
    [[nodiscard]] size_t active_physical_count() const noexcept { return pressed_inputs_.size(); }

private:
    struct PressedKey {
        InputDevice device = InputDevice::KEYBOARD;
        uint32_t    code   = 0u;
    };
    std::vector<ActionBinding> bindings_;
    std::vector<PressedKey>    pressed_inputs_;
    std::vector<uint32_t>      active_actions_;
};

// =========================================================================
// 5. Pointer Hit-Test & Focus State Controller
// =========================================================================
class UiInputState {
public:
    // Top-most visible clickable node at `(x_px, y_px)` respecting z_order and clip_rect.
    [[nodiscard]] static uint32_t hit_test(const LayoutResult& layout, float x_px, float y_px) noexcept;

    void on_pointer_move(const LayoutResult& layout, float x_px, float y_px, std::vector<UiEvent>& out_events);
    void on_pointer_button(const LayoutResult& layout, float x_px, float y_px, bool down,
                           std::vector<UiEvent>& out_events,
                           uint32_t* out_consumed_widget_id = nullptr);

    // Returns true if a focused UI widget currently intercepts keyboard input (zero alloc).
    [[nodiscard]] bool consumes_keyboard_input(uint32_t* out_focused_widget_id = nullptr) const noexcept;

    // Deterministic Tab / Shift+Tab / Directional focus traversal across visible focusable nodes.
    uint32_t move_focus(const LayoutResult& layout, FocusMoveDir dir, std::vector<UiEvent>& out_events);
    void set_focus(uint32_t node_id, std::vector<UiEvent>& out_events);

    // Window Focus Lost contract: releases all held keys, pointer press/drag, and active IME composition.
    void on_window_focus_lost(
        ActionMapper& action_mapper,
        ImeTextBuffer& ime_buffer,
        std::vector<UiEvent>& out_ui_events,
        std::vector<AeUiActionEvent>& out_action_events
    );

    [[nodiscard]] uint32_t hovered_node() const noexcept { return hovered_node_; }
    [[nodiscard]] uint32_t pressed_node() const noexcept { return pressed_node_; }
    [[nodiscard]] uint32_t focused_node() const noexcept { return focused_node_; }
    [[nodiscard]] bool     is_dragging() const noexcept { return dragging_; }

private:
    uint32_t hovered_node_  = kInvalidNodeId;
    uint32_t pressed_node_  = kInvalidNodeId;
    uint32_t focused_node_  = kInvalidNodeId;
    float    press_x_px_    = 0.0f;
    float    press_y_px_    = 0.0f;
    bool     dragging_      = false;
};

} // namespace ae::ui
