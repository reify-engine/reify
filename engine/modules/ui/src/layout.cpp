// ae/ui/layout.cpp — Deterministic 2D UI Layout Solver, UTF-8 Hangul Text Wrapper & Draw List Builder
// Zero <cmath>, zero libm transcendentals.

#include "ae/ui/layout.hpp"
#include "ae/ui/utf8.hpp"

#include <algorithm>
#include <vector>

namespace ae::ui {

// =========================================================================
// 1. AeUiDrawList Methods
// =========================================================================
uint32_t AeUiDrawList::push_2d_text_utf8(
    const FontAtlas& atlas,
    uint32_t         node_id,
    int32_t          z_order,
    float            origin_x_px,
    float            baseline_y_px,
    float            font_size_px,
    AeUiRect         clip_rect,
    uint32_t         color_rgba8,
    std::string_view text_utf8
) {
    if (text_utf8.empty() || atlas.em_size_px() <= 0.0f) return 0u;
    const float scale = font_size_px / atlas.em_size_px();
    const uint32_t fmt_flag = (atlas.format() == AtlasFormat::MSDF_RGB8)
        ? AE_UI_CMD_FLAG_MSDF_RGB8
        : AE_UI_CMD_FLAG_SDF_R8;

    const float line_step_px = det_max(
        font_size_px,
        det_ceil((atlas.line_height_px() > 0.0f ? atlas.line_height_px() : atlas.em_size_px() * 1.25f) * scale)
    );
    float pen_x = origin_x_px;
    float cur_baseline_y = baseline_y_px;
    uint32_t missing_here = 0u;
    size_t off = 0u;
    while (off < text_utf8.size()) {
        const uint32_t cp = utf8_decode_next(text_utf8, off);
        if (cp == '\r') continue;
        if (cp == '\n') {
            pen_x = origin_x_px;
            cur_baseline_y += line_step_px;
            continue;
        }

        bool is_missing = false;
        const GlyphMetric& gm = atlas.lookup_or_tofu(cp, &is_missing);
        if (is_missing) {
            ++missing_here;
            ++missing_glyph_count;
        }

        if ((gm.flags & AE_GLYPH_FLAG_EMPTY) == 0u && gm.atlas_w > 0u && gm.atlas_h > 0u) {
            AeUiDrawCmd cmd{};
            cmd.kind      = AE_UI_DRAW_TEXT_GLYPH;
            cmd.node_id   = node_id;
            cmd.z_order   = z_order;
            cmd.flags     = fmt_flag | (is_missing ? AE_UI_CMD_FLAG_MISSING_GLYPH : 0u);
            cmd.rect.x    = pen_x + gm.bearing_x * scale;
            cmd.rect.y    = cur_baseline_y - gm.bearing_y * scale;
            cmd.rect.w    = gm.width * scale;
            cmd.rect.h    = gm.height * scale;
            cmd.clip_rect = clip_rect;
            cmd.uv_rect   = {gm.u0, gm.v0, gm.u1 - gm.u0, gm.v1 - gm.v0};
            cmd.color_rgba8      = color_rgba8;
            cmd.texture_id       = 0u; // Font atlas
            cmd.codepoint        = cp;
            cmd.sdf_px_range     = atlas.sdf_px_range() * scale;
            cmd.submission_order = static_cast<uint32_t>(commands.size());
            commands.push_back(cmd);
        }

        pen_x += gm.advance_x * scale;
    }
    return missing_here;
}

void AeUiDrawList::sort_deterministic() noexcept {
    std::stable_sort(commands.begin(), commands.end(), [](const AeUiDrawCmd& a, const AeUiDrawCmd& b) {
        if (a.z_order != b.z_order) return a.z_order < b.z_order;
        return a.submission_order < b.submission_order;
    });
}

std::string AeUiDrawList::compute_sha256() const noexcept {
    Sha256 h;
    h.update_u32_le(viewport_w_px);
    h.update_u32_le(viewport_h_px);
    h.update_f32_le(dpi_scale);
    h.update_u32_le(missing_glyph_count);
    h.update_u32_le(static_cast<uint32_t>(commands.size()));
    for (const auto& c : commands) {
        h.update_u32_le(c.kind);
        h.update_u32_le(c.node_id);
        h.update_u32_le(static_cast<uint32_t>(c.z_order));
        h.update_u32_le(c.flags);
        h.update_f32_le(c.rect.x);
        h.update_f32_le(c.rect.y);
        h.update_f32_le(c.rect.w);
        h.update_f32_le(c.rect.h);
        h.update_f32_le(c.clip_rect.x);
        h.update_f32_le(c.clip_rect.y);
        h.update_f32_le(c.clip_rect.w);
        h.update_f32_le(c.clip_rect.h);
        h.update_f32_le(c.uv_rect.x);
        h.update_f32_le(c.uv_rect.y);
        h.update_f32_le(c.uv_rect.w);
        h.update_f32_le(c.uv_rect.h);
        h.update_u32_le(c.color_rgba8);
        h.update_u32_le(c.border_rgba8);
        h.update_f32_le(c.border_width_px);
        h.update_f32_le(c.corner_radius_px);
        h.update_u32_le(c.texture_id);
        h.update_u32_le(c.codepoint);
        h.update_f32_le(c.sdf_px_range);
        h.update_u32_le(c.submission_order);
    }
    return h.final_hex();
}

// =========================================================================
// 2. UTF-8 Hangul/ASCII Text Measurement & Auto Line-Wrapping
// =========================================================================
TextLayoutMetrics layout_text_utf8(
    const FontAtlas& atlas,
    std::string_view text_utf8,
    float            font_size_px,
    float            max_width_px,
    bool             wrap,
    float            line_height_mul
) {
    TextLayoutMetrics out{};
    const float scale = (atlas.em_size_px() > 0.0f) ? (font_size_px / atlas.em_size_px()) : 1.0f;
    out.line_height_px = det_ceil(font_size_px * line_height_mul);
    if (out.line_height_px < font_size_px) out.line_height_px = font_size_px;

    if (text_utf8.empty()) {
        out.height_px = out.line_height_px;
        return out;
    }

    struct CpToken {
        uint32_t cp         = 0u;
        size_t   byte_start = 0u;
        size_t   byte_end   = 0u;
        float    adv_px     = 0.0f;
        bool     is_missing = false;
    };

    std::vector<CpToken> tokens;
    tokens.reserve(text_utf8.size());
    size_t off = 0u;
    while (off < text_utf8.size()) {
        const size_t b0 = off;
        const uint32_t cp = utf8_decode_next(text_utf8, off);
        if (cp == '\r') continue;
        CpToken tok{};
        tok.cp         = cp;
        tok.byte_start = b0;
        tok.byte_end   = off;
        if (cp != '\n') {
            bool miss = false;
            const GlyphMetric& gm = atlas.lookup_or_tofu(cp, &miss);
            tok.adv_px     = gm.advance_x * scale;
            tok.is_missing = miss;
        }
        tokens.push_back(tok);
    }

    const float limit_w = (wrap && max_width_px > 1.0f) ? max_width_px : 1.0e12f;

    auto emit_line = [&](size_t t0, size_t t1) {
        WrappedLine wl{};
        if (t0 < t1) {
            // Trim trailing spaces on wrapped lines
            while (t1 > t0 && is_whitespace(tokens[t1 - 1u].cp)) {
                --t1;
            }
        }
        if (t0 < t1) {
            wl.byte_start = tokens[t0].byte_start;
            wl.byte_end   = tokens[t1 - 1u].byte_end;
            wl.text.assign(text_utf8.substr(wl.byte_start, wl.byte_end - wl.byte_start));
            for (size_t i = t0; i < t1; ++i) {
                wl.width_px += tokens[i].adv_px;
                ++wl.glyph_count;
                if (tokens[i].is_missing) ++wl.missing_glyph_count;
            }
        } else {
            wl.byte_start = (t0 < tokens.size()) ? tokens[t0].byte_start : text_utf8.size();
            wl.byte_end   = wl.byte_start;
        }
        if (wl.width_px > out.width_px) out.width_px = wl.width_px;
        if (max_width_px > 1.0f && wl.width_px > max_width_px + 0.5f) out.overflowed_x = true;
        out.total_glyphs   += wl.glyph_count;
        out.missing_glyphs += wl.missing_glyph_count;
        out.lines.push_back(std::move(wl));
    };

    size_t line_start = 0u;
    float  line_w     = 0.0f;
    size_t last_break = 0u;
    bool   has_break  = false;

    for (size_t i = 0u; i < tokens.size(); ) {
        const CpToken& tk = tokens[i];
        if (tk.cp == '\n') {
            emit_line(line_start, i);
            line_start = i + 1u;
            line_w     = 0.0f;
            has_break  = false;
            ++i;
            continue;
        }

        // Skip leading ASCII spaces on newly wrapped line (not on explicit first/newline start)
        if (i == line_start && line_start > 0u && tokens[line_start - 1u].cp != '\n' && is_whitespace(tk.cp)) {
            line_start = i + 1u;
            ++i;
            continue;
        }

        if (wrap && i > line_start && (line_w + tk.adv_px > limit_w)) {
            if (has_break && last_break > line_start) {
                emit_line(line_start, last_break);
                line_start = last_break;
                while (line_start < tokens.size() && is_whitespace(tokens[line_start].cp)) {
                    ++line_start;
                }
                i = line_start;
            } else {
                // Hard character break (Hangul syllables or overlong ASCII word)
                emit_line(line_start, i);
                line_start = i;
            }
            line_w    = 0.0f;
            has_break = false;
            continue;
        }

        line_w += tk.adv_px;
        // Record valid break opportunity AFTER whitespace or AFTER Hangul syllable/punctuation
        if (is_whitespace(tk.cp)) {
            last_break = i + 1u;
            has_break  = true;
        } else if (is_hangul_breakable(tk.cp) || tk.cp == '/' || tk.cp == '-' || tk.cp == ',' || tk.cp == '.') {
            last_break = i + 1u;
            has_break  = true;
        }
        ++i;
    }

    if (line_start < tokens.size() || out.lines.empty() || (!tokens.empty() && tokens.back().cp == '\n')) {
        emit_line(line_start, tokens.size());
    }

    out.height_px = static_cast<float>(out.lines.size()) * out.line_height_px;
    return out;
}

// =========================================================================
// 3. Deterministic Minimal 2D Layout Solver
// =========================================================================
const LayoutNodeResult* LayoutResult::find_node(uint32_t node_id) const noexcept {
    for (const auto& n : nodes) {
        if (n.node_id == node_id) return &n;
    }
    return nullptr;
}

namespace {

struct SolveNode {
    const UiNode* spec = nullptr;
    int32_t       parent_idx = -1;
    std::vector<int32_t> children;
    uint32_t      tree_order = 0u;

    // Solved physical-pixel metrics
    float pad_l = 0.0f, pad_r = 0.0f, pad_t = 0.0f, pad_b = 0.0f;
    float gap_px = 0.0f;
    float min_w = 0.0f, max_w = 1.0e9f;
    float min_h = 0.0f, max_h = 1.0e9f;

    float intrinsic_w = 0.0f;
    float intrinsic_h = 0.0f;
    AeUiRect rect_px{};
    AeUiRect clip_px{};
    uint32_t effective_bg = 0u;
    TextLayoutMetrics text_layout{};
};

static void measure_pass(
    std::vector<SolveNode>& tree,
    int32_t idx,
    const FontAtlas& atlas,
    float dpi,
    float avail_w_hint
) {
    SolveNode& n = tree[static_cast<size_t>(idx)];
    const UiNode& s = *n.spec;
    if (!s.visible) {
        n.intrinsic_w = 0.0f;
        n.intrinsic_h = 0.0f;
        return;
    }

    n.pad_l  = det_round(s.padding.left   * dpi);
    n.pad_r  = det_round(s.padding.right  * dpi);
    n.pad_t  = det_round(s.padding.top    * dpi);
    n.pad_b  = det_round(s.padding.bottom * dpi);
    n.gap_px = det_round(s.gap * dpi);
    n.min_w  = s.min_width  * dpi;
    n.max_w  = (s.max_width  < 1.0e8f) ? (s.max_width  * dpi) : 1.0e9f;
    n.min_h  = s.min_height * dpi;
    n.max_h  = (s.max_height < 1.0e8f) ? (s.max_height * dpi) : 1.0e9f;

    const float pad_x = n.pad_l + n.pad_r;
    const float pad_y = n.pad_t + n.pad_b;

    float inner_w_hint = avail_w_hint;
    if (s.width_mode == SizeMode::FIXED) {
        inner_w_hint = det_max(0.0f, det_round(s.width * dpi) - pad_x);
    } else if (avail_w_hint > 0.0f) {
        inner_w_hint = det_max(0.0f, det_min(avail_w_hint, n.max_w) - pad_x);
    }

    // Measure children first
    float child_sum_w = 0.0f, child_max_w = 0.0f;
    float child_sum_h = 0.0f, child_max_h = 0.0f;
    uint32_t vis_children = 0u;

    for (int32_t cidx : n.children) {
        if (!tree[static_cast<size_t>(cidx)].spec->visible) continue;
        measure_pass(tree, cidx, atlas, dpi, (s.dir == LayoutDir::ROW) ? 0.0f : inner_w_hint);
        const SolveNode& c = tree[static_cast<size_t>(cidx)];
        child_sum_w += c.intrinsic_w;
        child_sum_h += c.intrinsic_h;
        if (c.intrinsic_w > child_max_w) child_max_w = c.intrinsic_w;
        if (c.intrinsic_h > child_max_h) child_max_h = c.intrinsic_h;
        ++vis_children;
    }

    const float total_gap = (vis_children > 1u) ? (n.gap_px * static_cast<float>(vis_children - 1u)) : 0.0f;

    float content_w = 0.0f;
    float content_h = 0.0f;
    if (s.dir == LayoutDir::ROW) {
        content_w = child_sum_w + total_gap;
        content_h = child_max_h;
    } else if (s.dir == LayoutDir::COLUMN) {
        content_w = child_max_w;
        content_h = child_sum_h + total_gap;
    } else { // STACK
        content_w = child_max_w;
        content_h = child_max_h;
    }

    // Measure text content if present
    if (!s.text_utf8.empty()) {
        const float font_px = s.font_size * dpi;
        const float wrap_w = (s.text_wrap && inner_w_hint > 1.0f) ? inner_w_hint : 0.0f;
        n.text_layout = layout_text_utf8(atlas, s.text_utf8, font_px, wrap_w, s.text_wrap && wrap_w > 1.0f, s.line_height_mul);
        if (n.text_layout.width_px  > content_w) content_w = det_ceil(n.text_layout.width_px);
        if (n.text_layout.height_px > content_h) content_h = det_ceil(n.text_layout.height_px);
    }

    float w = (s.width_mode == SizeMode::FIXED) ? det_round(s.width * dpi) : (content_w + pad_x);
    float h = (s.height_mode == SizeMode::FIXED) ? det_round(s.height * dpi) : (content_h + pad_y);

    n.intrinsic_w = det_clamp(w, n.min_w, n.max_w);
    n.intrinsic_h = det_clamp(h, n.min_h, n.max_h);
}

static void arrange_pass(
    std::vector<SolveNode>& tree,
    int32_t idx,
    AeUiRect assigned_rect,
    AeUiRect parent_clip,
    uint32_t parent_bg,
    const FontAtlas& atlas,
    float dpi
) {
    SolveNode& n = tree[static_cast<size_t>(idx)];
    const UiNode& s = *n.spec;
    n.rect_px = assigned_rect;
    n.effective_bg = rgba8_blend_over(parent_bg, s.bg_rgba8);

    // Scissor intersection
    n.clip_px = s.clip_children
        ? AeUiRect::intersect(parent_clip, assigned_rect)
        : parent_clip;

    const float inner_x = assigned_rect.x + n.pad_l;
    const float inner_y = assigned_rect.y + n.pad_t;
    const float inner_w = det_max(0.0f, assigned_rect.w - (n.pad_l + n.pad_r));
    const float inner_h = det_max(0.0f, assigned_rect.h - (n.pad_t + n.pad_b));

    // Re-wrap text accurately against final resolved inner width!
    if (!s.text_utf8.empty()) {
        const float font_px = s.font_size * dpi;
        n.text_layout = layout_text_utf8(atlas, s.text_utf8, font_px, inner_w, s.text_wrap, s.line_height_mul);
    }

    // Collect visible children
    std::vector<int32_t> vis;
    vis.reserve(n.children.size());
    for (int32_t cidx : n.children) {
        if (tree[static_cast<size_t>(cidx)].spec->visible) {
            vis.push_back(cidx);
        }
    }
    if (vis.empty()) return;

    if (s.dir == LayoutDir::STACK) {
        for (int32_t cidx : vis) {
            SolveNode& c = tree[static_cast<size_t>(cidx)];
            const UiNode& cs = *c.spec;
            float cw = (cs.width_mode == SizeMode::FLEX_GROW) ? inner_w : c.intrinsic_w;
            float ch = (cs.height_mode == SizeMode::FLEX_GROW) ? inner_h : c.intrinsic_h;
            cw = det_clamp(cw, c.min_w, c.max_w);
            ch = det_clamp(ch, c.min_h, c.max_h);
            float cx = inner_x + det_round(cs.offset_x * dpi);
            float cy = inner_y + det_round(cs.offset_y * dpi);
            if (cs.offset_x == 0.0f && s.align_items == Align::CENTER) {
                cx = inner_x + det_floor((inner_w - cw) * 0.5f);
            } else if (cs.offset_x == 0.0f && s.align_items == Align::END) {
                cx = inner_x + (inner_w - cw);
            }
            if (cs.offset_y == 0.0f && s.justify == Justify::CENTER) {
                cy = inner_y + det_floor((inner_h - ch) * 0.5f);
            } else if (cs.offset_y == 0.0f && s.justify == Justify::END) {
                cy = inner_y + (inner_h - ch);
            }
            arrange_pass(tree, cidx, {cx, cy, cw, ch}, n.clip_px, n.effective_bg, atlas, dpi);
        }
        return;
    }

    const bool is_row = (s.dir == LayoutDir::ROW);
    const float main_avail  = is_row ? inner_w : inner_h;
    const float cross_avail = is_row ? inner_h : inner_w;
    const float total_gap   = (vis.size() > 1u) ? (n.gap_px * static_cast<float>(vis.size() - 1u)) : 0.0f;

    float fixed_main_sum = 0.0f;
    float total_flex     = 0.0f;
    for (int32_t cidx : vis) {
        const SolveNode& c = tree[static_cast<size_t>(cidx)];
        const SizeMode main_mode = is_row ? c.spec->width_mode : c.spec->height_mode;
        if (main_mode == SizeMode::FLEX_GROW) {
            total_flex += det_max(0.01f, c.spec->flex_grow);
        } else {
            // Re-measure COLUMN child height against resolved container width `cross_avail`
            if (!is_row && c.spec->height_mode == SizeMode::FIT_CONTENT) {
                measure_pass(tree, cidx, atlas, dpi, cross_avail);
            }
            fixed_main_sum += is_row ? tree[static_cast<size_t>(cidx)].intrinsic_w
                                     : tree[static_cast<size_t>(cidx)].intrinsic_h;
        }
    }

    const float rem_main = det_max(0.0f, main_avail - fixed_main_sum - total_gap);

    std::vector<float> child_main(vis.size(), 0.0f);
    std::vector<float> child_cross(vis.size(), 0.0f);
    float used_main = total_gap;

    for (size_t i = 0u; i < vis.size(); ++i) {
        SolveNode& c = tree[static_cast<size_t>(vis[i])];
        const SizeMode main_mode  = is_row ? c.spec->width_mode  : c.spec->height_mode;
        const SizeMode cross_mode = is_row ? c.spec->height_mode : c.spec->width_mode;

        float m_sz = 0.0f;
        if (main_mode == SizeMode::FLEX_GROW && total_flex > 0.0f) {
            m_sz = det_floor(rem_main * (det_max(0.01f, c.spec->flex_grow) / total_flex));
        } else {
            m_sz = is_row ? c.intrinsic_w : c.intrinsic_h;
        }
        m_sz = is_row ? det_clamp(m_sz, c.min_w, c.max_w) : det_clamp(m_sz, c.min_h, c.max_h);

        float cr_sz = 0.0f;
        if (cross_mode == SizeMode::FLEX_GROW || s.align_items == Align::STRETCH) {
            cr_sz = cross_avail;
        } else {
            cr_sz = is_row ? c.intrinsic_h : c.intrinsic_w;
        }
        cr_sz = is_row ? det_clamp(cr_sz, c.min_h, c.max_h) : det_clamp(cr_sz, c.min_w, c.max_w);

        // If ROW child got a flex width and its height is FIT_CONTENT with wrapped text, update its cross height!
        if (is_row && c.spec->height_mode == SizeMode::FIT_CONTENT && !c.spec->text_utf8.empty()) {
            const float c_inner_w = det_max(0.0f, m_sz - (c.pad_l + c.pad_r));
            const float font_px = c.spec->font_size * dpi;
            auto tl = layout_text_utf8(atlas, c.spec->text_utf8, font_px, c_inner_w, c.spec->text_wrap, c.spec->line_height_mul);
            cr_sz = det_clamp(det_ceil(tl.height_px) + c.pad_t + c.pad_b, c.min_h, c.max_h);
        }

        child_main[i]  = m_sz;
        child_cross[i] = cr_sz;
        used_main     += m_sz;
    }

    float start_offset = 0.0f;
    float extra_gap    = 0.0f;
    const float free_space = det_max(0.0f, main_avail - used_main);
    if (s.justify == Justify::CENTER) {
        start_offset = det_floor(free_space * 0.5f);
    } else if (s.justify == Justify::END) {
        start_offset = free_space;
    } else if (s.justify == Justify::SPACE_BETWEEN && vis.size() > 1u) {
        extra_gap = det_floor(free_space / static_cast<float>(vis.size() - 1u));
    }

    float cursor = start_offset;
    for (size_t i = 0u; i < vis.size(); ++i) {
        const float m_sz  = child_main[i];
        const float cr_sz = child_cross[i];
        float cross_off = 0.0f;
        if (s.align_items == Align::CENTER) {
            cross_off = det_floor((cross_avail - cr_sz) * 0.5f);
        } else if (s.align_items == Align::END) {
            cross_off = cross_avail - cr_sz;
        }

        AeUiRect crect{};
        if (is_row) {
            crect = {inner_x + cursor, inner_y + cross_off, m_sz, cr_sz};
        } else {
            crect = {inner_x + cross_off, inner_y + cursor, cr_sz, m_sz};
        }
        arrange_pass(tree, vis[i], crect, n.clip_px, n.effective_bg, atlas, dpi);
        cursor += m_sz + n.gap_px + extra_gap;
    }
}

static void emit_draw_pass(
    const std::vector<SolveNode>& tree,
    int32_t idx,
    const FontAtlas& atlas,
    float dpi,
    AeUiDrawList& draw_list,
    std::vector<LayoutNodeResult>& out_nodes
) {
    const SolveNode& n = tree[static_cast<size_t>(idx)];
    const UiNode& s = *n.spec;
    if (!s.visible) return;

    const float border_px = s.border_width * dpi;
    const float radius_px = s.corner_radius * dpi;

    // 1. Background / Border RECT primitive
    if (rgba8_a(s.bg_rgba8) > 0u || (rgba8_a(s.border_rgba8) > 0u && border_px > 0.0f)) {
        draw_list.push_2d_rect(
            s.id, s.z_order, n.rect_px, n.clip_px,
            s.bg_rgba8, s.border_rgba8, border_px, radius_px
        );
    }

    // 2. IMAGE primitive
    if (s.image_texture_id != 0u) {
        const AeUiRect img_rect{
            n.rect_px.x + n.pad_l,
            n.rect_px.y + n.pad_t,
            det_max(0.0f, n.rect_px.w - (n.pad_l + n.pad_r)),
            det_max(0.0f, n.rect_px.h - (n.pad_t + n.pad_b))
        };
        draw_list.push_2d_image(
            s.id, s.z_order, img_rect, n.clip_px,
            s.image_texture_id, {0.0f, 0.0f, 1.0f, 1.0f}, s.image_tint_rgba8, radius_px
        );
    }

    // 3. TEXT_GLYPH primitive (UTF-8 Hangul/ASCII lines + optional IME composition underline)
    uint32_t missing_here = 0u;
    bool overflow_y = false;
    if (!s.text_utf8.empty()) {
        const float font_px = s.font_size * dpi;
        const float scale = (atlas.em_size_px() > 0.0f) ? (font_px / atlas.em_size_px()) : 1.0f;
        const float ascent = atlas.ascent_px() * scale;
        const float inner_x = n.rect_px.x + n.pad_l;
        const float inner_y = n.rect_px.y + n.pad_t;
        const float inner_w = det_max(0.0f, n.rect_px.w - (n.pad_l + n.pad_r));
        const float inner_h = det_max(0.0f, n.rect_px.h - (n.pad_t + n.pad_b));
        const float lh = n.text_layout.line_height_px;
        const float baseline_offset = det_floor((lh - font_px) * 0.5f) + ascent;

        // Vertical centering for single-line button labels if box is taller than text
        float start_y = inner_y;
        if (n.text_layout.lines.size() == 1u && inner_h > lh + 1.0f && s.align_items == Align::CENTER) {
            start_y = inner_y + det_floor((inner_h - lh) * 0.5f);
        }

        if (n.text_layout.height_px > inner_h + 0.5f) {
            overflow_y = true;
        }

        for (size_t li = 0u; li < n.text_layout.lines.size(); ++li) {
            const WrappedLine& wl = n.text_layout.lines[li];
            float lx = inner_x;
            if (s.text_align == TextAlign::CENTER) {
                lx = inner_x + det_floor((inner_w - wl.width_px) * 0.5f);
            } else if (s.text_align == TextAlign::RIGHT) {
                lx = inner_x + (inner_w - wl.width_px);
            }
            const float baseline_y = start_y + static_cast<float>(li) * lh + baseline_offset;
            missing_here += draw_list.push_2d_text_utf8(
                atlas, s.id, s.z_order, lx, baseline_y, font_px, n.clip_px, s.text_rgba8, wl.text
            );

            // Draw IME composition underline if composition span overlaps this line
            if (s.ime_comp_len > 0u) {
                const size_t cs = s.ime_comp_start;
                const size_t ce = s.ime_comp_start + s.ime_comp_len;
                const size_t ov_s = (cs > wl.byte_start) ? cs : wl.byte_start;
                const size_t ov_e = (ce < wl.byte_end) ? ce : wl.byte_end;
                if (ov_s < ov_e) {
                    auto exact_advance = [&](std::string_view sv) -> float {
                        float w_sum = 0.0f;
                        size_t o = 0u;
                        while (o < sv.size()) {
                            const uint32_t cp = utf8_decode_next(sv, o);
                            if (cp == '\n' || cp == '\r') continue;
                            w_sum += atlas.lookup_or_tofu(cp, nullptr).advance_x * scale;
                        }
                        return w_sum;
                    };
                    const std::string_view prefix(wl.text.data(), ov_s - wl.byte_start);
                    const std::string_view comp(wl.text.data() + (ov_s - wl.byte_start), ov_e - ov_s);
                    const float pre_w = exact_advance(prefix);
                    const float cmp_w = exact_advance(comp);
                    const float ul_h = det_max(2.0f, det_round(2.0f * dpi));
                    const AeUiRect ul_rect{
                        lx + pre_w,
                        baseline_y + det_round(4.0f * dpi),
                        det_max(4.0f, cmp_w),
                        ul_h
                    };
                    draw_list.push_2d_rect(
                        s.id, s.z_order + 1, ul_rect, n.clip_px, s.ime_underline_rgba8
                    );
                }
            }
        }
    }

    // 4. Optional Focus Ring overlay (drawn slightly above node)
    if (s.is_focused && rgba8_a(s.focus_ring_rgba8) > 0u) {
        const float fw = det_max(2.0f, det_round(s.focus_ring_width * dpi));
        const AeUiRect ring_rect{
            n.rect_px.x - fw,
            n.rect_px.y - fw,
            n.rect_px.w + 2.0f * fw,
            n.rect_px.h + 2.0f * fw
        };
        draw_list.push_2d_rect(
            s.id, s.z_order + 2, ring_rect, n.clip_px,
            rgba8_pack(0, 0, 0, 0), s.focus_ring_rgba8, fw, radius_px + fw
        );
    }

    LayoutNodeResult res{};
    res.node_id            = s.id;
    res.parent_id          = s.parent_id;
    res.tree_order         = n.tree_order;
    res.z_order            = s.z_order;
    res.tab_index          = s.tab_index;
    res.dir                = s.dir;
    res.rect_px            = n.rect_px;
    res.clip_rect_px       = n.clip_px;
    res.visible            = s.visible;
    res.clickable          = s.clickable;
    res.focusable          = s.focusable;
    res.has_text           = !s.text_utf8.empty();
    res.text_overflow_x    = n.text_layout.overflowed_x;
    res.text_overflow_y    = overflow_y;
    res.missing_glyphs     = missing_here;
    res.bg_rgba8           = s.bg_rgba8;
    res.effective_bg_rgba8 = n.effective_bg;
    res.text_rgba8         = s.text_rgba8;
    res.child_count        = static_cast<uint32_t>(n.children.size());
    out_nodes.push_back(res);

    for (int32_t cidx : n.children) {
        emit_draw_pass(tree, cidx, atlas, dpi, draw_list, out_nodes);
    }
}

} // namespace

LayoutResult UiTree::solve_and_build(
    const FontAtlas& atlas,
    uint32_t         viewport_w_px,
    uint32_t         viewport_h_px,
    float            dpi_scale,
    uint32_t         root_backdrop_rgba8
) const {
    LayoutResult result{};
    result.viewport_w_px = viewport_w_px;
    result.viewport_h_px = viewport_h_px;
    result.dpi_scale     = dpi_scale > 0.1f ? dpi_scale : 1.0f;
    result.draw_list.clear(viewport_w_px, viewport_h_px, result.dpi_scale);

    if (nodes_.empty()) return result;

    std::vector<SolveNode> tree(nodes_.size());
    for (size_t i = 0u; i < nodes_.size(); ++i) {
        tree[i].spec = &nodes_[i];
        tree[i].tree_order = static_cast<uint32_t>(i);
    }

    // Link parent-child edges deterministically
    std::vector<int32_t> roots;
    for (size_t i = 0u; i < nodes_.size(); ++i) {
        const uint32_t pid = nodes_[i].parent_id;
        if (pid == kInvalidNodeId) {
            roots.push_back(static_cast<int32_t>(i));
        } else {
            int32_t found = -1;
            for (size_t j = 0u; j < nodes_.size(); ++j) {
                if (nodes_[j].id == pid) {
                    found = static_cast<int32_t>(j);
                    break;
                }
            }
            if (found >= 0 && found != static_cast<int32_t>(i)) {
                tree[i].parent_idx = found;
                tree[static_cast<size_t>(found)].children.push_back(static_cast<int32_t>(i));
            } else {
                roots.push_back(static_cast<int32_t>(i));
            }
        }
    }

    const AeUiRect vp_rect{
        0.0f, 0.0f,
        static_cast<float>(viewport_w_px),
        static_cast<float>(viewport_h_px)
    };

    for (int32_t ridx : roots) {
        if (!tree[static_cast<size_t>(ridx)].spec->visible) continue;
        measure_pass(tree, ridx, atlas, result.dpi_scale, vp_rect.w);

        const SolveNode& rn = tree[static_cast<size_t>(ridx)];
        AeUiRect rrect = vp_rect;
        if (rn.spec->width_mode == SizeMode::FIXED)  rrect.w = rn.intrinsic_w;
        if (rn.spec->height_mode == SizeMode::FIXED) rrect.h = rn.intrinsic_h;
        rrect.x = det_round(rn.spec->offset_x * result.dpi_scale);
        rrect.y = det_round(rn.spec->offset_y * result.dpi_scale);

        arrange_pass(tree, ridx, rrect, vp_rect, root_backdrop_rgba8, atlas, result.dpi_scale);
        emit_draw_pass(tree, ridx, atlas, result.dpi_scale, result.draw_list, result.nodes);
    }

    result.draw_list.sort_deterministic();
    return result;
}

} // namespace ae::ui
