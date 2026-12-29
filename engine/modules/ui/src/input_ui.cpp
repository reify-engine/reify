// ae/ui/input_ui.cpp — Deterministic Hit-Testing, Focus Navigation, IME Text Buffer & Action Mapping
// Zero <cmath>, zero libm transcendentals.

#include "ae/ui/input_ui.hpp"
#include "ae/ui/utf8.hpp"

#include <algorithm>
#include <vector>

namespace ae::ui {

// =========================================================================
// 1. ImeTextBuffer
// =========================================================================
void ImeTextBuffer::set_composition(std::string_view utf8) {
    composition_ = utf8_sanitize(utf8);
}

void ImeTextBuffer::commit_text(std::string_view utf8) {
    composition_.clear();
    const std::string clean = utf8_sanitize(utf8);
    if (cursor_byte_ > committed_.size()) {
        cursor_byte_ = committed_.size();
    }
    committed_.insert(cursor_byte_, clean);
    cursor_byte_ += clean.size();
}

bool ImeTextBuffer::backspace() {
    if (!composition_.empty()) {
        return utf8_pop_last_codepoint(composition_);
    }
    if (cursor_byte_ == 0u || committed_.empty()) {
        return false;
    }
    if (cursor_byte_ > committed_.size()) {
        cursor_byte_ = committed_.size();
    }
    const size_t prev = utf8_prev_boundary(committed_, cursor_byte_);
    committed_.erase(prev, cursor_byte_ - prev);
    cursor_byte_ = prev;
    return true;
}

bool ImeTextBuffer::delete_forward() {
    if (!composition_.empty()) {
        composition_.clear();
        return true;
    }
    if (cursor_byte_ >= committed_.size()) {
        return false;
    }
    const size_t next = utf8_next_boundary(committed_, cursor_byte_);
    committed_.erase(cursor_byte_, next - cursor_byte_);
    return true;
}

void ImeTextBuffer::move_cursor_left() noexcept {
    if (cursor_byte_ > 0u) {
        cursor_byte_ = utf8_prev_boundary(committed_, cursor_byte_);
    }
}

void ImeTextBuffer::move_cursor_right() noexcept {
    if (cursor_byte_ < committed_.size()) {
        cursor_byte_ = utf8_next_boundary(committed_, cursor_byte_);
    }
}

std::string ImeTextBuffer::display_text(size_t* out_comp_start, size_t* out_comp_len) const {
    const size_t pos = cursor_byte_ <= committed_.size() ? cursor_byte_ : committed_.size();
    std::string out;
    out.reserve(committed_.size() + composition_.size());
    out.append(committed_, 0u, pos);
    if (out_comp_start) *out_comp_start = pos;
    if (out_comp_len)   *out_comp_len   = composition_.size();
    out.append(composition_);
    out.append(committed_, pos, committed_.size() - pos);
    return out;
}

// =========================================================================
// 2. ActionMapper
// =========================================================================
void ActionMapper::bind(ActionBinding binding) {
    bindings_.push_back(binding);
}

bool ActionMapper::is_action_active(uint32_t action_id) const noexcept {
    return std::find(active_actions_.begin(), active_actions_.end(), action_id) != active_actions_.end();
}

void ActionMapper::on_physical_input(
    InputDevice device,
    uint32_t    code,
    bool        pressed,
    uint32_t    mod_mask,
    std::vector<AeUiActionEvent>& out_events
) {
    auto pit = std::find_if(pressed_inputs_.begin(), pressed_inputs_.end(), [&](const PressedKey& pk) {
        return pk.device == device && pk.code == code;
    });
    const bool was_pressed = (pit != pressed_inputs_.end());

    if (pressed) {
        if (!was_pressed) {
            pressed_inputs_.push_back({device, code});
        }
        for (const auto& b : bindings_) {
            if (b.device == device && b.code == code && (mod_mask & b.mod_mask) == b.mod_mask) {
                const bool already_active = is_action_active(b.action_id);
                if (!already_active) {
                    active_actions_.push_back(b.action_id);
                    out_events.push_back({b.action_id, ActionPhase::PRESSED, 1.0f, device, code});
                } else {
                    out_events.push_back({b.action_id, ActionPhase::HELD, 1.0f, device, code});
                }
            }
        }
    } else {
        if (was_pressed) {
            pressed_inputs_.erase(pit);
        }
        for (const auto& b : bindings_) {
            if (b.device == device && b.code == code) {
                auto ait = std::find(active_actions_.begin(), active_actions_.end(), b.action_id);
                if (ait != active_actions_.end()) {
                    active_actions_.erase(ait);
                    out_events.push_back({b.action_id, ActionPhase::RELEASED, 0.0f, device, code});
                }
            }
        }
    }
}

void ActionMapper::on_window_focus_lost(std::vector<AeUiActionEvent>& out_events) {
    // Emit deterministic RELEASED for every currently active action, then clear all held inputs
    std::sort(active_actions_.begin(), active_actions_.end());
    active_actions_.erase(std::unique(active_actions_.begin(), active_actions_.end()), active_actions_.end());
    for (uint32_t aid : active_actions_) {
        out_events.push_back({aid, ActionPhase::RELEASED, 0.0f, InputDevice::KEYBOARD, 0u});
    }
    active_actions_.clear();
    pressed_inputs_.clear();
}

// =========================================================================
// 3. UiInputState (Hit-Testing & Deterministic Focus Navigation)
// =========================================================================
uint32_t UiInputState::hit_test(const LayoutResult& layout, float x_px, float y_px) noexcept {
    uint32_t best_id    = kInvalidNodeId;
    int32_t  best_z     = -2147483647;
    uint32_t best_order = 0u;

    for (const auto& n : layout.nodes) {
        if (!n.visible || !n.clickable) continue;
        // Must be inside BOTH the node's own rect AND its active scissor clip_rect
        if (!n.rect_px.contains(x_px, y_px) || !n.clip_rect_px.contains(x_px, y_px)) {
            continue;
        }
        if (best_id == kInvalidNodeId || n.z_order > best_z ||
            (n.z_order == best_z && n.tree_order >= best_order)) {
            best_id    = n.node_id;
            best_z     = n.z_order;
            best_order = n.tree_order;
        }
    }
    return best_id;
}

void UiInputState::on_pointer_move(
    const LayoutResult& layout,
    float x_px,
    float y_px,
    std::vector<UiEvent>& out_events
) {
    const uint32_t hit = hit_test(layout, x_px, y_px);
    if (hit != hovered_node_) {
        if (hovered_node_ != kInvalidNodeId) {
            out_events.push_back({UiEventKind::HOVER_LEAVE, hovered_node_, hit, x_px, y_px});
        }
        if (hit != kInvalidNodeId) {
            out_events.push_back({UiEventKind::HOVER_ENTER, hit, hovered_node_, x_px, y_px});
        }
        hovered_node_ = hit;
    }

    if (pressed_node_ != kInvalidNodeId) {
        const float dx = x_px - press_x_px_;
        const float dy = y_px - press_y_px_;
        if (!dragging_ && (dx * dx + dy * dy) >= 16.0f) { // 4px deterministic drag threshold
            dragging_ = true;
            out_events.push_back({UiEventKind::DRAG_BEGIN, pressed_node_, kInvalidNodeId, x_px, y_px});
        }
        if (dragging_) {
            out_events.push_back({UiEventKind::DRAG_MOVE, pressed_node_, kInvalidNodeId, x_px, y_px});
        }
    }
}

void UiInputState::on_pointer_button(
    const LayoutResult& layout,
    float x_px,
    float y_px,
    bool down,
    std::vector<UiEvent>& out_events,
    uint32_t* out_consumed_widget_id
) {
    const uint32_t hit = hit_test(layout, x_px, y_px);
    if (out_consumed_widget_id != nullptr) {
        *out_consumed_widget_id = hit;
    }
    if (down) {
        pressed_node_ = hit;
        press_x_px_   = x_px;
        press_y_px_   = y_px;
        dragging_     = false;
        if (hit != kInvalidNodeId) {
            out_events.push_back({UiEventKind::POINTER_DOWN, hit, kInvalidNodeId, x_px, y_px});
            const LayoutNodeResult* node = layout.find_node(hit);
            if (node != nullptr && node->focusable && focused_node_ != hit) {
                set_focus(hit, out_events);
            }
        }
    } else {
        const uint32_t was_pressed = pressed_node_;
        const bool was_dragging = dragging_;
        if (out_consumed_widget_id != nullptr && *out_consumed_widget_id == kInvalidNodeId) {
            *out_consumed_widget_id = was_pressed;
        }
        pressed_node_ = kInvalidNodeId;
        dragging_     = false;
        if (was_dragging && was_pressed != kInvalidNodeId) {
            out_events.push_back({UiEventKind::DRAG_END, was_pressed, kInvalidNodeId, x_px, y_px});
        }
        if (was_pressed != kInvalidNodeId) {
            out_events.push_back({UiEventKind::POINTER_UP, was_pressed, hit, x_px, y_px});
            if (hit == was_pressed && !was_dragging) {
                out_events.push_back({UiEventKind::CLICK, hit, kInvalidNodeId, x_px, y_px});
            }
        }
    }
}

bool UiInputState::consumes_keyboard_input(uint32_t* out_focused_widget_id) const noexcept {
    if (out_focused_widget_id != nullptr) {
        *out_focused_widget_id = focused_node_;
    }
    return focused_node_ != kInvalidNodeId;
}

void UiInputState::set_focus(uint32_t node_id, std::vector<UiEvent>& out_events) {
    if (focused_node_ == node_id) return;
    const uint32_t prev = focused_node_;
    focused_node_ = node_id;
    out_events.push_back({UiEventKind::FOCUS_CHANGE, focused_node_, prev, 0.0f, 0.0f});
}

uint32_t UiInputState::move_focus(
    const LayoutResult& layout,
    FocusMoveDir dir,
    std::vector<UiEvent>& out_events
) {
    std::vector<const LayoutNodeResult*> focusables;
    focusables.reserve(layout.nodes.size());
    for (const auto& n : layout.nodes) {
        if (n.visible && n.focusable && !n.clip_rect_px.empty()) {
            focusables.push_back(&n);
        }
    }
    if (focusables.empty()) {
        set_focus(kInvalidNodeId, out_events);
        return kInvalidNodeId;
    }

    // Canonical deterministic Tab order: (tab_index, tree_order, node_id)
    std::sort(focusables.begin(), focusables.end(), [](const LayoutNodeResult* a, const LayoutNodeResult* b) {
        if (a->tab_index != b->tab_index) return a->tab_index < b->tab_index;
        if (a->tree_order != b->tree_order) return a->tree_order < b->tree_order;
        return a->node_id < b->node_id;
    });

    auto cur_it = std::find_if(focusables.begin(), focusables.end(), [&](const LayoutNodeResult* n) {
        return n->node_id == focused_node_;
    });

    if (dir == FocusMoveDir::NEXT || dir == FocusMoveDir::PREV) {
        size_t next_idx = 0u;
        if (cur_it == focusables.end()) {
            next_idx = (dir == FocusMoveDir::NEXT) ? 0u : (focusables.size() - 1u);
        } else {
            const size_t cur_idx = static_cast<size_t>(cur_it - focusables.begin());
            if (dir == FocusMoveDir::NEXT) {
                next_idx = (cur_idx + 1u) % focusables.size();
            } else {
                next_idx = (cur_idx + focusables.size() - 1u) % focusables.size();
            }
        }
        set_focus(focusables[next_idx]->node_id, out_events);
        return focused_node_;
    }

    // Spatial directional navigation (UP / DOWN / LEFT / RIGHT)
    if (cur_it == focusables.end()) {
        set_focus(focusables[0u]->node_id, out_events);
        return focused_node_;
    }
    const LayoutNodeResult* cur = *cur_it;
    const float cx = cur->rect_px.x + cur->rect_px.w * 0.5f;
    const float cy = cur->rect_px.y + cur->rect_px.h * 0.5f;

    const LayoutNodeResult* best = nullptr;
    float best_score = 1.0e30f;

    for (const LayoutNodeResult* cand : focusables) {
        if (cand->node_id == cur->node_id) continue;
        const float tx = cand->rect_px.x + cand->rect_px.w * 0.5f;
        const float ty = cand->rect_px.y + cand->rect_px.h * 0.5f;
        const float dx = tx - cx;
        const float dy = ty - cy;

        float primary = 0.0f;
        float secondary = 0.0f;
        if (dir == FocusMoveDir::RIGHT) { primary =  dx; secondary = det_abs(dy); }
        else if (dir == FocusMoveDir::LEFT)  { primary = -dx; secondary = det_abs(dy); }
        else if (dir == FocusMoveDir::DOWN)  { primary =  dy; secondary = det_abs(dx); }
        else if (dir == FocusMoveDir::UP)    { primary = -dy; secondary = det_abs(dx); }

        if (primary <= 1.0f) continue; // Strictly in requested half-plane
        // Weighted squared metric favors aligned candidates along axis
        const float score = primary * primary + 4.0f * secondary * secondary;
        if (best == nullptr || score < best_score || (score == best_score && cand->node_id < best->node_id)) {
            best = cand;
            best_score = score;
        }
    }

    if (best != nullptr) {
        set_focus(best->node_id, out_events);
    }
    return focused_node_;
}

void UiInputState::on_window_focus_lost(
    ActionMapper& action_mapper,
    ImeTextBuffer& ime_buffer,
    std::vector<UiEvent>& out_ui_events,
    std::vector<AeUiActionEvent>& out_action_events
) {
    if (dragging_ && pressed_node_ != kInvalidNodeId) {
        out_ui_events.push_back({UiEventKind::DRAG_END, pressed_node_, kInvalidNodeId, 0.0f, 0.0f});
    }
    if (pressed_node_ != kInvalidNodeId) {
        out_ui_events.push_back({UiEventKind::POINTER_UP, pressed_node_, kInvalidNodeId, 0.0f, 0.0f});
    }
    pressed_node_ = kInvalidNodeId;
    dragging_     = false;

    if (hovered_node_ != kInvalidNodeId) {
        out_ui_events.push_back({UiEventKind::HOVER_LEAVE, hovered_node_, kInvalidNodeId, 0.0f, 0.0f});
        hovered_node_ = kInvalidNodeId;
    }

    ime_buffer.cancel_composition();
    action_mapper.on_window_focus_lost(out_action_events);
    out_ui_events.push_back({UiEventKind::FOCUS_LOST, focused_node_, kInvalidNodeId, 0.0f, 0.0f});
}

} // namespace ae::ui
