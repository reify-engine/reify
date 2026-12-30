// engine/modules/ui/src/frame_bridge.cpp — ABI v3 build_frame <-> ae::ui 2D DrawList & Platform Input Bridge.
// Zero <cmath>, zero libm transcendental calls (passes tools/lint_det_math.sh).

#include "ae/ui/frame_bridge.hpp"

#include <cstring>

namespace ae::ui {

void UiFrameRecorderBridge::reset(uint32_t vpW, uint32_t vpH, float dpiScale, const FontAtlas* atlas) {
    atlas_ = atlas;
    frame_.clear(vpW, vpH, dpiScale);
}

AeFrameRecorderV3 UiFrameRecorderBridge::makeV3Recorder() noexcept {
    AeFrameRecorderV3 r{};
    r.recorder_version  = AE_FRAME_RECORDER_V3_VER;
    r.struct_size       = sizeof(AeFrameRecorderV3);
    r.layout_hash       = ae_abi_v3_compute_layout_hash();
    r.set_camera        = cbSetCamera;
    r.push_instance_3d  = cbPushInstance3D;
    r.push_light        = cbPushLight;
    r.push_2d_rect      = cbPush2DRect;
    r.push_2d_image     = cbPush2DImage;
    r.push_2d_text_utf8 = cbPush2DTextUtf8;
    r.push_audio_event  = cbPushAudioEvent;
    return r;
}

int UiFrameRecorderBridge::cbSetCamera(void* ctx, const AeFrameCameraV3* cam) {
    if (!ctx || !cam) return AE_V3_ERR_INVALID_ARG;
    auto* self = static_cast<UiFrameRecorderBridge*>(ctx);
    self->frame_.camera     = *cam;
    self->frame_.has_camera = true;
    return AE_V3_OK;
}

int UiFrameRecorderBridge::cbPushInstance3D(void* ctx, const AeFrameInstance3DV3* inst) {
    if (!ctx || !inst) return AE_V3_ERR_INVALID_ARG;
    static_cast<UiFrameRecorderBridge*>(ctx)->frame_.instances_3d.push_back(*inst);
    return AE_V3_OK;
}

int UiFrameRecorderBridge::cbPushLight(void* ctx, const AeFrameLightV3* light) {
    if (!ctx || !light) return AE_V3_ERR_INVALID_ARG;
    static_cast<UiFrameRecorderBridge*>(ctx)->frame_.lights_3d.push_back(*light);
    return AE_V3_OK;
}

int UiFrameRecorderBridge::cbPush2DRect(void* ctx, const AeFrame2DRectV3* rect) {
    if (!ctx || !rect) return AE_V3_ERR_INVALID_ARG;
    auto* self = static_cast<UiFrameRecorderBridge*>(ctx);
    self->frame_.rects_2d.push_back(*rect);
    const AeUiRect fullClip{
        0.0f, 0.0f,
        static_cast<float>(self->frame_.draw_list.viewport_w_px),
        static_cast<float>(self->frame_.draw_list.viewport_h_px)
    };
    self->frame_.draw_list.push_2d_rect(
        rect->elem_id,
        static_cast<int32_t>(rect->clip_id),
        AeUiRect{rect->x, rect->y, rect->w, rect->h},
        fullClip,
        rect->fill_rgba8,
        rect->border_rgba8,
        rect->border_px,
        rect->corner_radius_px);
    return AE_V3_OK;
}

int UiFrameRecorderBridge::cbPush2DImage(void* ctx, const AeFrame2DImageV3* img) {
    if (!ctx || !img) return AE_V3_ERR_INVALID_ARG;
    auto* self = static_cast<UiFrameRecorderBridge*>(ctx);
    self->frame_.images_2d.push_back(*img);
    const AeUiRect fullClip{
        0.0f, 0.0f,
        static_cast<float>(self->frame_.draw_list.viewport_w_px),
        static_cast<float>(self->frame_.draw_list.viewport_h_px)
    };
    const AeUiRect uv{
        img->uv_min[0], img->uv_min[1],
        img->uv_max[0] - img->uv_min[0],
        img->uv_max[1] - img->uv_min[1]
    };
    self->frame_.draw_list.push_2d_image(
        img->elem_id,
        static_cast<int32_t>(img->clip_id),
        AeUiRect{img->x, img->y, img->w, img->h},
        fullClip,
        img->image_id,
        uv,
        img->tint_rgba8);
    return AE_V3_OK;
}

int UiFrameRecorderBridge::cbPush2DTextUtf8(void* ctx, const AeFrame2DTextV3* desc, const char* utf8Bytes) {
    if (!ctx || !desc) return AE_V3_ERR_INVALID_ARG;
    auto* self = static_cast<UiFrameRecorderBridge*>(ctx);
    RecordedTextCmdV3 rec{};
    rec.desc = *desc;
    if (utf8Bytes && desc->text_byte_len > 0u) {
        rec.utf8.assign(utf8Bytes, desc->text_byte_len);
    }
    if (self->atlas_ && !rec.utf8.empty()) {
        const AeUiRect clip{
            desc->x, desc->y,
            desc->max_w > 0.0f ? desc->max_w : static_cast<float>(self->frame_.draw_list.viewport_w_px),
            desc->max_h > 0.0f ? desc->max_h : static_cast<float>(self->frame_.draw_list.viewport_h_px)
        };
        const float fontPx = (desc->font_px > 0.0f) ? desc->font_px : 16.0f;
        const bool wrap = (desc->layout_flags & 1u) != 0u && desc->max_w > 1.0f;
        const TextAlign align = static_cast<TextAlign>(desc->align_flags);
        if (wrap || align != TextAlign::LEFT) {
            const TextLayoutMetrics tm = layout_text_utf8(
                *self->atlas_, rec.utf8, fontPx, desc->max_w > 1.0f ? desc->max_w : clip.w, wrap, 1.3f);
            float lineY = desc->y + fontPx;
            for (const auto& wl : tm.lines) {
                float ox = desc->x;
                if (align == TextAlign::CENTER && desc->max_w > 1.0f) {
                    ox = desc->x + (desc->max_w - wl.width_px) * 0.5f;
                } else if (align == TextAlign::RIGHT && desc->max_w > 1.0f) {
                    ox = desc->x + (desc->max_w - wl.width_px);
                }
                if (!wl.text.empty()) {
                    self->frame_.draw_list.push_2d_text_utf8(
                        *self->atlas_,
                        desc->elem_id,
                        static_cast<int32_t>(desc->clip_id),
                        ox,
                        lineY,
                        fontPx,
                        clip,
                        desc->color_rgba8,
                        wl.text);
                }
                lineY += tm.line_height_px;
            }
        } else {
            self->frame_.draw_list.push_2d_text_utf8(
                *self->atlas_,
                desc->elem_id,
                static_cast<int32_t>(desc->clip_id),
                desc->x,
                desc->y + fontPx,
                fontPx,
                clip,
                desc->color_rgba8,
                rec.utf8);
        }
    }
    self->frame_.texts_2d.push_back(std::move(rec));
    return AE_V3_OK;
}

int UiFrameRecorderBridge::cbPushAudioEvent(void* ctx, const AeAudioEventV3* ev) {
    if (!ctx || !ev) return AE_V3_ERR_INVALID_ARG;
    static_cast<UiFrameRecorderBridge*>(ctx)->frame_.audio_events.push_back(*ev);
    return AE_V3_OK;
}

int emitLayoutToV3Recorder(const UiTree& tree,
                           const LayoutResult& layout,
                           const AeFrameRecorderV3* rec,
                           void* recCtx) {
    if (!rec || !rec->push_2d_rect || !rec->push_2d_text_utf8) {
        return AE_V3_ERR_INVALID_ARG;
    }
    for (const auto& nr : layout.nodes) {
        if (!nr.visible) continue;
        const UiNode* src = nullptr;
        for (const auto& n : tree.nodes()) {
            if (n.id == nr.node_id) { src = &n; break; }
        }
        if (!src) continue;

        const uint32_t effBorderRgba8 = src->is_focused ? src->focus_ring_rgba8 : src->border_rgba8;
        const float    effBorderPx    = src->is_focused ? src->focus_ring_width : src->border_width;
        if ((rgba8_a(src->bg_rgba8) != 0u) || (effBorderPx > 0.0f && rgba8_a(effBorderRgba8) != 0u)) {
            AeFrame2DRectV3 r{};
            r.elem_id          = nr.node_id;
            r.focus_id         = src->focusable ? nr.node_id : 0u;
            r.clip_id          = static_cast<uint32_t>(nr.z_order > 0 ? nr.z_order : 0);
            r.flags            = src->is_focused ? 1u : 0u;
            r.x                = nr.rect_px.x;
            r.y                = nr.rect_px.y;
            r.w                = nr.rect_px.w;
            r.h                = nr.rect_px.h;
            r.fill_rgba8       = src->bg_rgba8;
            r.border_rgba8     = effBorderRgba8;
            r.border_px        = effBorderPx;
            r.corner_radius_px = src->corner_radius;
            const int rc = rec->push_2d_rect(recCtx, &r);
            if (rc != AE_V3_OK) return rc;
        }

        if (src->image_texture_id != 0u && rec->push_2d_image) {
            AeFrame2DImageV3 img{};
            img.elem_id    = nr.node_id;
            img.focus_id   = src->focusable ? nr.node_id : 0u;
            img.clip_id    = static_cast<uint32_t>(nr.z_order > 0 ? nr.z_order : 0);
            img.image_id   = src->image_texture_id;
            img.x          = nr.rect_px.x;
            img.y          = nr.rect_px.y;
            img.w          = nr.rect_px.w;
            img.h          = nr.rect_px.h;
            img.uv_min[0]  = 0.0f; img.uv_min[1] = 0.0f;
            img.uv_max[0]  = 1.0f; img.uv_max[1] = 1.0f;
            img.tint_rgba8 = src->image_tint_rgba8;
            const int rc = rec->push_2d_image(recCtx, &img);
            if (rc != AE_V3_OK) return rc;
        }

        if (!src->text_utf8.empty()) {
            AeFrame2DTextV3 td{};
            td.elem_id       = nr.node_id;
            td.focus_id      = src->focusable ? nr.node_id : 0u;
            td.clip_id       = static_cast<uint32_t>(nr.z_order > 0 ? nr.z_order : 0);
            td.font_id       = 0u;
            td.x             = nr.rect_px.x + src->padding.left * layout.dpi_scale;
            td.y             = nr.rect_px.y + src->padding.top * layout.dpi_scale;
            td.max_w         = nr.rect_px.w;
            td.max_h         = nr.rect_px.h;
            td.font_px       = src->font_size * layout.dpi_scale;
            td.color_rgba8   = src->text_rgba8;
            td.bg_rgba8      = nr.effective_bg_rgba8;
            td.align_flags   = static_cast<uint32_t>(src->text_align);
            td.text_byte_len = static_cast<uint32_t>(src->text_utf8.size());
            td.layout_flags  = src->text_wrap ? 1u : 0u;
            const int rc = rec->push_2d_text_utf8(recCtx, &td, src->text_utf8.data());
            if (rc != AE_V3_OK) return rc;
        }
    }
    return AE_V3_OK;
}

KeyCode keyCodeFromPlatformName(std::string_view n) noexcept {
    if (n == "Tab")       return KeyCode::TAB;
    if (n == "Enter")     return KeyCode::ENTER;
    if (n == "Escape")    return KeyCode::ESCAPE;
    if (n == "Space")     return KeyCode::SPACE;
    if (n == "Backspace") return KeyCode::BACKSPACE;
    if (n == "Left")      return KeyCode::LEFT;
    if (n == "Right")     return KeyCode::RIGHT;
    if (n == "Up")        return KeyCode::UP;
    if (n == "Down")      return KeyCode::DOWN;
    if (n == "W")         return KeyCode::KEY_W;
    if (n == "A")         return KeyCode::KEY_A;
    if (n == "S")         return KeyCode::KEY_S;
    if (n == "D")         return KeyCode::KEY_D;
    if (n == "E")         return KeyCode::KEY_E;
    if (n == "Q")         return KeyCode::KEY_Q;
    if (n == "1")         return KeyCode::KEY_1;
    if (n == "2")         return KeyCode::KEY_2;
    if (n == "3")         return KeyCode::KEY_3;
    return KeyCode::NONE;
}

bool mouseButtonFromPlatformName(std::string_view n, MouseButton& outBtn) noexcept {
    if (n == "MouseLeft")   { outBtn = MouseButton::LEFT;   return true; }
    if (n == "MouseRight")  { outBtn = MouseButton::RIGHT;  return true; }
    if (n == "MouseMiddle") { outBtn = MouseButton::MIDDLE; return true; }
    return false;
}

bool gamepadButtonFromPlatformName(std::string_view n, GamepadButton& outBtn) noexcept {
    if (n == "PadUp")        { outBtn = GamepadButton::DPAD_UP;    return true; }
    if (n == "PadDown")      { outBtn = GamepadButton::DPAD_DOWN;  return true; }
    if (n == "PadLeftSide")  { outBtn = GamepadButton::DPAD_LEFT;  return true; }
    if (n == "PadRightSide") { outBtn = GamepadButton::DPAD_RIGHT; return true; }
    if (n == "PadSouth")     { outBtn = GamepadButton::SOUTH;      return true; }
    if (n == "PadEast")      { outBtn = GamepadButton::EAST;       return true; }
    if (n == "PadWest")      { outBtn = GamepadButton::WEST;       return true; }
    if (n == "PadNorth")     { outBtn = GamepadButton::NORTH;      return true; }
    if (n == "PadStart")     { outBtn = GamepadButton::START;      return true; }
    return false;
}

} // namespace ae::ui
