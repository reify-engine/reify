// ae/ui/font_atlas.cpp — Pure C++23 TrueType Parser + Deterministic SDF/MSDF Font Atlas Builder
// Zero external dependencies, zero <cmath>, zero libm transcendentals.

#include "ae/ui/font_atlas.hpp"
#include "ae/ui/det_util.hpp"

#include <algorithm>
#include <array>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <limits>
#include <vector>

#if defined(_WIN32)
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#include <windows.h>
#elif defined(__APPLE__)
#include <mach-o/dyld.h>
#elif defined(__linux__)
#include <unistd.h>
#endif

namespace ae::ui {

namespace {

// =========================================================================
// 1. Safe Big-Endian Binary Reader for TrueType Files
// =========================================================================
struct BeReader {
    const uint8_t* data = nullptr;
    size_t         size = 0u;

    [[nodiscard]] bool has(size_t off, size_t len) const noexcept {
        return off <= size && len <= (size - off);
    }

    [[nodiscard]] uint8_t u8(size_t off, bool& ok) const noexcept {
        if (!has(off, 1u)) { ok = false; return 0u; }
        return data[off];
    }

    [[nodiscard]] uint16_t u16(size_t off, bool& ok) const noexcept {
        if (!has(off, 2u)) { ok = false; return 0u; }
        return static_cast<uint16_t>((static_cast<uint16_t>(data[off]) << 8u) | data[off + 1u]);
    }

    [[nodiscard]] int16_t i16(size_t off, bool& ok) const noexcept {
        return static_cast<int16_t>(u16(off, ok));
    }

    [[nodiscard]] uint32_t u32(size_t off, bool& ok) const noexcept {
        if (!has(off, 4u)) { ok = false; return 0u; }
        return (static_cast<uint32_t>(data[off + 0u]) << 24u)
             | (static_cast<uint32_t>(data[off + 1u]) << 16u)
             | (static_cast<uint32_t>(data[off + 2u]) << 8u)
             |  static_cast<uint32_t>(data[off + 3u]);
    }
};

struct TableSpan {
    uint32_t offset = 0u;
    uint32_t length = 0u;
    bool     found  = false;
};

struct Vec2 {
    float x = 0.0f;
    float y = 0.0f;
};

struct RawPoint {
    float x        = 0.0f;
    float y        = 0.0f;
    bool  on_curve = true;
};

struct Segment {
    float ax = 0.0f, ay = 0.0f;
    float bx = 0.0f, by = 0.0f;
    float dx = 0.0f, dy = 0.0f;
    float inv_len2 = 0.0f;
    float tx = 0.0f, ty = 0.0f; // Unit tangent A -> B
    float nx = 0.0f, ny = 0.0f; // Inward unit normal (points into filled region for CW outer / CCW hole)
    float min_x = 0.0f, max_x = 0.0f;
    float min_y = 0.0f, max_y = 0.0f;
    uint8_t color_mask = 7u;    // Bitmask: 1=R, 2=G, 4=B
};

struct GlyphOutline {
    std::vector<Segment> segments;
    float advance_units = 0.0f;
    float lsb_units     = 0.0f;
    bool  is_composite  = false;
};

// =========================================================================
// 2. Pure C++23 TrueType Parser (head, maxp, hhea, hmtx, cmap 4/12, loca, glyf)
// =========================================================================
struct TtfFont {
    BeReader r{};
    TableSpan tbl_head{};
    TableSpan tbl_maxp{};
    TableSpan tbl_hhea{};
    TableSpan tbl_hmtx{};
    TableSpan tbl_cmap{};
    TableSpan tbl_loca{};
    TableSpan tbl_glyf{};

    uint16_t units_per_em      = 1000u;
    int16_t  index_to_loc_fmt  = 0;
    uint16_t num_glyphs        = 0u;
    int16_t  ascent            = 800;
    int16_t  descent           = -200;
    int16_t  line_gap          = 0;
    uint16_t num_hmetrics      = 0u;

    uint32_t cmap_subtable_off = 0u;
    uint16_t cmap_format       = 0u;

    bool init(std::span<const uint8_t> bytes, std::string& err) {
        r.data = bytes.data();
        r.size = bytes.size();
        if (r.size < 12u) {
            err = "TTF buffer too small";
            return false;
        }
        bool ok = true;
        const uint32_t sfnt = r.u32(0u, ok);
        if (!ok || (sfnt != 0x00010000u && sfnt != 0x74727565u)) { // TrueType 1.0 or 'true'
            err = "Unsupported sfnt signature (expected TrueType glyf)";
            return false;
        }
        const uint16_t num_tables = r.u16(4u, ok);
        if (!ok || !r.has(12u, static_cast<size_t>(num_tables) * 16u)) {
            err = "Truncated TTF table directory";
            return false;
        }

        auto match_tag = [&](size_t off, const char tag[4]) -> bool {
            return r.data[off + 0u] == static_cast<uint8_t>(tag[0])
                && r.data[off + 1u] == static_cast<uint8_t>(tag[1])
                && r.data[off + 2u] == static_cast<uint8_t>(tag[2])
                && r.data[off + 3u] == static_cast<uint8_t>(tag[3]);
        };

        for (uint16_t i = 0u; i < num_tables; ++i) {
            const size_t rec = 12u + static_cast<size_t>(i) * 16u;
            const uint32_t off = r.u32(rec + 8u, ok);
            const uint32_t len = r.u32(rec + 12u, ok);
            if (!ok || !r.has(off, len)) continue;
            const TableSpan sp{off, len, true};
            if      (match_tag(rec, "head")) tbl_head = sp;
            else if (match_tag(rec, "maxp")) tbl_maxp = sp;
            else if (match_tag(rec, "hhea")) tbl_hhea = sp;
            else if (match_tag(rec, "hmtx")) tbl_hmtx = sp;
            else if (match_tag(rec, "cmap")) tbl_cmap = sp;
            else if (match_tag(rec, "loca")) tbl_loca = sp;
            else if (match_tag(rec, "glyf")) tbl_glyf = sp;
        }

        if (!tbl_head.found || !tbl_maxp.found || !tbl_hhea.found ||
            !tbl_hmtx.found || !tbl_cmap.found || !tbl_loca.found || !tbl_glyf.found) {
            err = "Missing required TrueType table(s)";
            return false;
        }

        units_per_em     = r.u16(tbl_head.offset + 18u, ok);
        index_to_loc_fmt = r.i16(tbl_head.offset + 50u, ok);
        num_glyphs       = r.u16(tbl_maxp.offset + 4u, ok);
        ascent           = r.i16(tbl_hhea.offset + 4u, ok);
        descent          = r.i16(tbl_hhea.offset + 6u, ok);
        line_gap         = r.i16(tbl_hhea.offset + 8u, ok);
        num_hmetrics     = r.u16(tbl_hhea.offset + 34u, ok);

        if (!ok || units_per_em == 0u || num_glyphs == 0u || num_hmetrics == 0u ||
            (index_to_loc_fmt != 0 && index_to_loc_fmt != 1)) {
            err = "Invalid TrueType header parameters";
            return false;
        }

        // Select best Unicode cmap subtable (Format 12 > Format 4)
        const uint16_t nsub = r.u16(tbl_cmap.offset + 2u, ok);
        if (!ok) { err = "Invalid cmap table"; return false; }
        int best_prio = -1;
        for (uint16_t i = 0u; i < nsub; ++i) {
            const size_t rec = tbl_cmap.offset + 4u + static_cast<size_t>(i) * 8u;
            const uint16_t pid = r.u16(rec + 0u, ok);
            const uint16_t eid = r.u16(rec + 2u, ok);
            const uint32_t soff = r.u32(rec + 4u, ok);
            if (!ok || soff >= tbl_cmap.length) continue;
            const uint32_t abs_off = tbl_cmap.offset + soff;
            const uint16_t fmt = r.u16(abs_off, ok);
            if (!ok) continue;

            int prio = -1;
            if (fmt == 12u && ((pid == 3u && eid == 10u) || (pid == 0u && eid == 4u))) {
                prio = 4;
            } else if (fmt == 4u && (pid == 3u && eid == 1u)) {
                prio = 3;
            } else if (fmt == 4u && (pid == 0u && eid == 3u)) {
                prio = 2;
            } else if (fmt == 4u && pid == 0u) {
                prio = 1;
            }
            if (prio > best_prio) {
                best_prio = prio;
                cmap_subtable_off = abs_off;
                cmap_format = fmt;
            }
        }
        if (best_prio < 0) {
            err = "No Unicode cmap format 4/12 subtable found";
            return false;
        }
        return true;
    }

    [[nodiscard]] uint32_t lookup_glyph_index(uint32_t cp) const noexcept {
        bool ok = true;
        if (cmap_format == 12u) {
            const uint32_t ngroups = r.u32(cmap_subtable_off + 12u, ok);
            if (!ok) return 0u;
            uint32_t lo = 0u, hi = ngroups;
            while (lo < hi) {
                const uint32_t mid = lo + (hi - lo) / 2u;
                const size_t goff = cmap_subtable_off + 16u + static_cast<size_t>(mid) * 12u;
                const uint32_t start_cp = r.u32(goff + 0u, ok);
                const uint32_t end_cp   = r.u32(goff + 4u, ok);
                if (!ok) return 0u;
                if (cp < start_cp) {
                    hi = mid;
                } else if (cp > end_cp) {
                    lo = mid + 1u;
                } else {
                    const uint32_t start_gid = r.u32(goff + 8u, ok);
                    return ok ? (start_gid + (cp - start_cp)) : 0u;
                }
            }
            return 0u;
        }

        if (cmap_format == 4u) {
            if (cp > 0xFFFFu) return 0u;
            const uint16_t seg_count_x2 = r.u16(cmap_subtable_off + 6u, ok);
            if (!ok || (seg_count_x2 & 1u) != 0u || seg_count_x2 == 0u) return 0u;
            const uint16_t seg_count = seg_count_x2 / 2u;
            const size_t end_off   = cmap_subtable_off + 14u;
            const size_t start_off = end_off + seg_count_x2 + 2u;
            const size_t delta_off = start_off + seg_count_x2;
            const size_t range_off = delta_off + seg_count_x2;

            // Binary search endCode[]
            uint16_t lo = 0u, hi = seg_count;
            while (lo < hi) {
                const uint16_t mid = static_cast<uint16_t>(lo + (hi - lo) / 2u);
                const uint16_t ec = r.u16(end_off + static_cast<size_t>(mid) * 2u, ok);
                if (!ok) return 0u;
                if (cp > ec) lo = static_cast<uint16_t>(mid + 1u);
                else hi = mid;
            }
            if (lo >= seg_count) return 0u;
            const size_t idx_bytes = static_cast<size_t>(lo) * 2u;
            const uint16_t sc = r.u16(start_off + idx_bytes, ok);
            if (!ok || cp < sc) return 0u;
            const int16_t id_delta = r.i16(delta_off + idx_bytes, ok);
            const uint16_t id_ro   = r.u16(range_off + idx_bytes, ok);
            if (!ok) return 0u;
            if (id_ro == 0u) {
                return static_cast<uint16_t>(static_cast<uint32_t>(cp) + static_cast<uint32_t>(id_delta));
            }
            const size_t gid_addr = range_off + idx_bytes + static_cast<size_t>(id_ro) + static_cast<size_t>(cp - sc) * 2u;
            const uint16_t raw_gid = r.u16(gid_addr, ok);
            if (!ok || raw_gid == 0u) return 0u;
            return static_cast<uint16_t>(static_cast<uint32_t>(raw_gid) + static_cast<uint32_t>(id_delta));
        }
        return 0u;
    }

    void read_hmetrics(uint32_t gid, float& out_adv, float& out_lsb) const noexcept {
        bool ok = true;
        if (gid < num_hmetrics) {
            out_adv = static_cast<float>(r.u16(tbl_hmtx.offset + static_cast<size_t>(gid) * 4u, ok));
            out_lsb = static_cast<float>(r.i16(tbl_hmtx.offset + static_cast<size_t>(gid) * 4u + 2u, ok));
        } else {
            out_adv = static_cast<float>(r.u16(tbl_hmtx.offset + static_cast<size_t>(num_hmetrics - 1u) * 4u, ok));
            const size_t lsb_off = tbl_hmtx.offset + static_cast<size_t>(num_hmetrics) * 4u
                                 + static_cast<size_t>(gid - num_hmetrics) * 2u;
            out_lsb = static_cast<float>(r.i16(lsb_off, ok));
        }
        if (!ok) {
            out_adv = static_cast<float>(units_per_em) * 0.5f;
            out_lsb = 0.0f;
        }
    }

    bool glyph_data_range(uint32_t gid, uint32_t& out_start, uint32_t& out_end) const noexcept {
        if (gid >= num_glyphs) return false;
        bool ok = true;
        if (index_to_loc_fmt == 0) {
            out_start = static_cast<uint32_t>(r.u16(tbl_loca.offset + static_cast<size_t>(gid) * 2u, ok)) * 2u;
            out_end   = static_cast<uint32_t>(r.u16(tbl_loca.offset + static_cast<size_t>(gid + 1u) * 2u, ok)) * 2u;
        } else {
            out_start = r.u32(tbl_loca.offset + static_cast<size_t>(gid) * 4u, ok);
            out_end   = r.u32(tbl_loca.offset + static_cast<size_t>(gid + 1u) * 4u, ok);
        }
        return ok && out_start <= out_end && out_end <= tbl_glyf.length;
    }

    struct RawContour {
        std::vector<RawPoint> pts;
    };

    bool extract_raw_contours(
        uint32_t gid,
        float m00, float m01, float m10, float m11,
        float tx,  float ty,
        int depth,
        std::vector<RawContour>& out_contours,
        bool& out_composite
    ) const {
        if (depth > 8) return false;
        uint32_t g0 = 0u, g1 = 0u;
        if (!glyph_data_range(gid, g0, g1)) return false;
        if (g0 == g1) return true; // Empty glyph (space)

        bool ok = true;
        const size_t base = tbl_glyf.offset + g0;
        const int16_t num_contours = r.i16(base, ok);
        if (!ok) return false;

        if (num_contours > 0) {
            const size_t nc = static_cast<size_t>(num_contours);
            std::vector<uint16_t> end_pts(nc);
            size_t pos = base + 10u;
            for (size_t i = 0u; i < nc; ++i) {
                end_pts[i] = r.u16(pos, ok);
                pos += 2u;
            }
            if (!ok || end_pts.empty()) return false;
            const size_t num_pts = static_cast<size_t>(end_pts.back()) + 1u;
            if (num_pts > 16384u) return false;

            const uint16_t instr_len = r.u16(pos, ok);
            pos += 2u + static_cast<size_t>(instr_len);
            if (!ok || pos > tbl_glyf.offset + g1) return false;

            std::vector<uint8_t> flags(num_pts, 0u);
            for (size_t i = 0u; i < num_pts; ) {
                const uint8_t f = r.u8(pos++, ok);
                if (!ok) return false;
                flags[i++] = f;
                if ((f & 0x08u) != 0u) {
                    const uint8_t rep = r.u8(pos++, ok);
                    if (!ok) return false;
                    for (uint8_t k = 0u; k < rep && i < num_pts; ++k) {
                        flags[i++] = f;
                    }
                }
            }

            std::vector<int32_t> xs(num_pts, 0);
            int32_t cx = 0;
            for (size_t i = 0u; i < num_pts; ++i) {
                const uint8_t f = flags[i];
                if ((f & 0x02u) != 0u) {
                    const int32_t d = static_cast<int32_t>(r.u8(pos++, ok));
                    cx += ((f & 0x10u) != 0u) ? d : -d;
                } else if ((f & 0x10u) == 0u) {
                    cx += static_cast<int32_t>(r.i16(pos, ok));
                    pos += 2u;
                }
                xs[i] = cx;
            }

            std::vector<int32_t> ys(num_pts, 0);
            int32_t cy = 0;
            for (size_t i = 0u; i < num_pts; ++i) {
                const uint8_t f = flags[i];
                if ((f & 0x04u) != 0u) {
                    const int32_t d = static_cast<int32_t>(r.u8(pos++, ok));
                    cy += ((f & 0x20u) != 0u) ? d : -d;
                } else if ((f & 0x20u) == 0u) {
                    cy += static_cast<int32_t>(r.i16(pos, ok));
                    pos += 2u;
                }
                ys[i] = cy;
            }
            if (!ok) return false;

            size_t start_idx = 0u;
            for (size_t c = 0u; c < nc; ++c) {
                const size_t end_idx = static_cast<size_t>(end_pts[c]);
                if (end_idx >= num_pts || end_idx < start_idx) return false;
                RawContour rc;
                rc.pts.reserve(end_idx - start_idx + 1u);
                for (size_t p = start_idx; p <= end_idx; ++p) {
                    const float rx = static_cast<float>(xs[p]);
                    const float ry = static_cast<float>(ys[p]);
                    RawPoint rp;
                    rp.x = m00 * rx + m01 * ry + tx;
                    rp.y = m10 * rx + m11 * ry + ty;
                    rp.on_curve = (flags[p] & 0x01u) != 0u;
                    rc.pts.push_back(rp);
                }
                if (rc.pts.size() >= 2u) {
                    out_contours.push_back(std::move(rc));
                }
                start_idx = end_idx + 1u;
            }
            return true;
        }

        if (num_contours < 0) {
            out_composite = true;
            size_t pos = base + 10u;
            constexpr uint16_t ARG_1_AND_2_ARE_WORDS    = 0x0001u;
            constexpr uint16_t ARGS_ARE_XY_VALUES       = 0x0002u;
            constexpr uint16_t WE_HAVE_A_SCALE          = 0x0008u;
            constexpr uint16_t MORE_COMPONENTS          = 0x0020u;
            constexpr uint16_t WE_HAVE_AN_X_AND_Y_SCALE = 0x0040u;
            constexpr uint16_t WE_HAVE_A_TWO_BY_TWO     = 0x0080u;

            for (int guard = 0; guard < 64; ++guard) {
                const uint16_t cflags = r.u16(pos, ok); pos += 2u;
                const uint16_t sub_gid = r.u16(pos, ok); pos += 2u;
                if (!ok) return false;

                float dx = 0.0f, dy = 0.0f;
                if ((cflags & ARG_1_AND_2_ARE_WORDS) != 0u) {
                    const int16_t a1 = r.i16(pos, ok); pos += 2u;
                    const int16_t a2 = r.i16(pos, ok); pos += 2u;
                    if ((cflags & ARGS_ARE_XY_VALUES) != 0u) {
                        dx = static_cast<float>(a1);
                        dy = static_cast<float>(a2);
                    }
                } else {
                    const int8_t a1 = static_cast<int8_t>(r.u8(pos++, ok));
                    const int8_t a2 = static_cast<int8_t>(r.u8(pos++, ok));
                    if ((cflags & ARGS_ARE_XY_VALUES) != 0u) {
                        dx = static_cast<float>(a1);
                        dy = static_cast<float>(a2);
                    }
                }

                float s00 = 1.0f, s01 = 0.0f, s10 = 0.0f, s11 = 1.0f;
                if ((cflags & WE_HAVE_A_SCALE) != 0u) {
                    const float s = static_cast<float>(r.i16(pos, ok)) / 16384.0f; pos += 2u;
                    s00 = s; s11 = s;
                } else if ((cflags & WE_HAVE_AN_X_AND_Y_SCALE) != 0u) {
                    s00 = static_cast<float>(r.i16(pos, ok)) / 16384.0f; pos += 2u;
                    s11 = static_cast<float>(r.i16(pos, ok)) / 16384.0f; pos += 2u;
                } else if ((cflags & WE_HAVE_A_TWO_BY_TWO) != 0u) {
                    s00 = static_cast<float>(r.i16(pos, ok)) / 16384.0f; pos += 2u;
                    s01 = static_cast<float>(r.i16(pos, ok)) / 16384.0f; pos += 2u;
                    s10 = static_cast<float>(r.i16(pos, ok)) / 16384.0f; pos += 2u;
                    s11 = static_cast<float>(r.i16(pos, ok)) / 16384.0f; pos += 2u;
                }
                if (!ok) return false;

                // Compose affine transform: M_total = M_parent * M_sub
                const float c00 = m00 * s00 + m01 * s10;
                const float c01 = m00 * s01 + m01 * s11;
                const float c10 = m10 * s00 + m11 * s10;
                const float c11 = m10 * s01 + m11 * s11;
                const float ctx = m00 * dx + m01 * dy + tx;
                const float cty = m10 * dx + m11 * dy + ty;

                (void)extract_raw_contours(sub_gid, c00, c01, c10, c11, ctx, cty, depth + 1, out_contours, out_composite);

                if ((cflags & MORE_COMPONENTS) == 0u) break;
            }
            return true;
        }
        return true;
    }
};

// =========================================================================
// 3. Outline Flattening + MSDF Corner Coloring
// =========================================================================
struct CurveEdge {
    Vec2 p0{};
    Vec2 p1{};
    Vec2 p2{};
    bool is_quad = false;
    uint8_t color_mask = 7u;
};

static Vec2 unit_dir(Vec2 a, Vec2 b) noexcept {
    const float dx = b.x - a.x;
    const float dy = b.y - a.y;
    const float len2 = dx * dx + dy * dy;
    if (len2 <= 1e-12f) return {1.0f, 0.0f};
    const float inv = 1.0f / det_sqrt(len2);
    return {dx * inv, dy * inv};
}

static void contours_to_segments(
    const std::vector<TtfFont::RawContour>& raw_contours,
    float scale,
    uint32_t subdiv,
    std::vector<Segment>& out_segs
) {
    out_segs.clear();
    const uint32_t steps = subdiv < 1u ? 1u : (subdiv > 16u ? 16u : subdiv);

    for (const auto& rc : raw_contours) {
        const size_t n = rc.pts.size();
        if (n < 2u) continue;

        // Reconstruct explicit quadratic/linear curve edges for this closed contour
        std::vector<CurveEdge> edges;
        edges.reserve(n);

        auto scaled_pt = [&](size_t idx) -> Vec2 {
            return {rc.pts[idx].x * scale, rc.pts[idx].y * scale};
        };

        // Determine starting on-curve point
        Vec2 cur{};
        size_t start_i = 0u;
        if (rc.pts[0u].on_curve) {
            cur = scaled_pt(0u);
            start_i = 1u;
        } else if (rc.pts[n - 1u].on_curve) {
            cur = scaled_pt(n - 1u);
            start_i = 0u;
        } else {
            const Vec2 a = scaled_pt(n - 1u);
            const Vec2 b = scaled_pt(0u);
            cur = {(a.x + b.x) * 0.5f, (a.y + b.y) * 0.5f};
            start_i = 0u;
        }
        const Vec2 first_on = cur;

        size_t count = (rc.pts[0u].on_curve) ? (n - 1u) : n;
        for (size_t k = 0u; k < count; ) {
            const size_t idx = (start_i + k) % n;
            const Vec2 p = scaled_pt(idx);
            if (rc.pts[idx].on_curve) {
                if ((p.x - cur.x) * (p.x - cur.x) + (p.y - cur.y) * (p.y - cur.y) > 1e-10f) {
                    edges.push_back({cur, p, p, false, 7u});
                }
                cur = p;
                ++k;
            } else {
                // Off-curve control point `p`
                Vec2 next_on{};
                if (k + 1u < count) {
                    const size_t nidx = (start_i + k + 1u) % n;
                    const Vec2 np = scaled_pt(nidx);
                    if (rc.pts[nidx].on_curve) {
                        next_on = np;
                        k += 2u;
                    } else {
                        next_on = {(p.x + np.x) * 0.5f, (p.y + np.y) * 0.5f};
                        k += 1u;
                    }
                } else {
                    next_on = first_on;
                    k += 1u;
                }
                edges.push_back({cur, p, next_on, true, 7u});
                cur = next_on;
            }
        }
        // Close back to first_on if needed
        if ((first_on.x - cur.x) * (first_on.x - cur.x) + (first_on.y - cur.y) * (first_on.y - cur.y) > 1e-10f) {
            edges.push_back({cur, first_on, first_on, false, 7u});
        }
        if (edges.empty()) continue;

        // Assign MSDF edge colors based on sharp corners (dot(t_out, t_in) < 0.5 -> >60 deg)
        const size_t ne = edges.size();
        std::vector<size_t> corners;
        for (size_t i = 0u; i < ne; ++i) {
            const CurveEdge& prev = edges[(i + ne - 1u) % ne];
            const CurveEdge& curr = edges[i];
            const Vec2 t_prev = prev.is_quad ? unit_dir(prev.p1, prev.p2) : unit_dir(prev.p0, prev.p1);
            const Vec2 t_curr = curr.is_quad ? unit_dir(curr.p0, curr.p1) : unit_dir(curr.p0, curr.p1);
            const float d = t_prev.x * t_curr.x + t_prev.y * t_curr.y;
            if (d < 0.5f) {
                corners.push_back(i);
            }
        }

        constexpr uint8_t kCycle[3] = {3u, 6u, 5u}; // YELLOW (RG), CYAN (GB), MAGENTA (RB)
        if (corners.empty()) {
            for (auto& e : edges) e.color_mask = 7u; // Smooth loop -> WHITE
        } else if (corners.size() == 1u) {
            const size_t c0 = corners[0u];
            for (size_t k = 0u; k < ne; ++k) {
                const size_t idx = (c0 + k) % ne;
                edges[idx].color_mask = kCycle[(k * 3u / ne) % 3u];
            }
        } else {
            const size_t nc_corners = corners.size();
            for (size_t ci = 0u; ci < nc_corners; ++ci) {
                const size_t a = corners[ci];
                const size_t b = corners[(ci + 1u) % nc_corners];
                uint8_t col = kCycle[ci % 3u];
                // Avoid last segment matching first segment color when corner count % 3 == 1
                if (ci == nc_corners - 1u && col == kCycle[0u]) {
                    col = kCycle[1u];
                }
                size_t idx = a;
                for (size_t guard = 0u; guard < ne; ++guard) {
                    edges[idx].color_mask = col;
                    idx = (idx + 1u) % ne;
                    if (idx == b) break;
                }
            }
        }

        // Flatten edges into linear segments
        auto push_seg = [&](Vec2 a, Vec2 b, uint8_t mask) {
            const float dx = b.x - a.x;
            const float dy = b.y - a.y;
            const float len2 = dx * dx + dy * dy;
            if (len2 <= 1e-10f) return;
            const float inv_len = 1.0f / det_sqrt(len2);
            Segment s{};
            s.ax = a.x; s.ay = a.y;
            s.bx = b.x; s.by = b.y;
            s.dx = dx;  s.dy = dy;
            s.inv_len2 = 1.0f / len2;
            s.tx = dx * inv_len;
            s.ty = dy * inv_len;
            // TrueType outer contour is CW in +Y-up => interior is to the RIGHT of A->B: (dy, -dx)
            s.nx =  s.ty;
            s.ny = -s.tx;
            s.min_x = det_min(a.x, b.x);
            s.max_x = det_max(a.x, b.x);
            s.min_y = det_min(a.y, b.y);
            s.max_y = det_max(a.y, b.y);
            s.color_mask = mask;
            out_segs.push_back(s);
        };

        for (const auto& e : edges) {
            if (!e.is_quad) {
                push_seg(e.p0, e.p1, e.color_mask);
            } else {
                Vec2 prev = e.p0;
                const float inv_steps = 1.0f / static_cast<float>(steps);
                for (uint32_t s = 1u; s <= steps; ++s) {
                    const float t = static_cast<float>(s) * inv_steps;
                    const float u = 1.0f - t;
                    const Vec2 cur_p{
                        (u * u * e.p0.x + 2.0f * u * t * e.p1.x) + t * t * e.p2.x,
                        (u * u * e.p0.y + 2.0f * u * t * e.p1.y) + t * t * e.p2.y
                    };
                    push_seg(prev, cur_p, e.color_mask);
                    prev = cur_p;
                }
            }
        }
    }
}

// =========================================================================
// 4. Built-in Deterministic Vector Fallback Outlines (Zero External Font Needed)
// =========================================================================
static void add_rect_contour(
    std::vector<TtfFont::RawContour>& out,
    float x0, float y0, float x1, float y1,
    bool clockwise
) {
    TtfFont::RawContour c;
    if (clockwise) {
        // CW in +Y-up: (x0,y0) -> (x0,y1) -> (x1,y1) -> (x1,y0)
        c.pts = {{x0, y0, true}, {x0, y1, true}, {x1, y1, true}, {x1, y0, true}};
    } else {
        // CCW hole in +Y-up: (x0,y0) -> (x1,y0) -> (x1,y1) -> (x0,y1)
        c.pts = {{x0, y0, true}, {x1, y0, true}, {x1, y1, true}, {x0, y1, true}};
    }
    out.push_back(std::move(c));
}

// Generates a clean hollow framed tofu glyph (U+FFFD / missing glyph box) in 1000-em units.
static void build_tofu_contours(std::vector<TtfFont::RawContour>& out) {
    out.clear();
    add_rect_contour(out, 90.0f, 40.0f, 610.0f, 740.0f, true);
    add_rect_contour(out, 175.0f, 125.0f, 525.0f, 655.0f, false);
    // Inner center dot to distinguish tofu clearly
    add_rect_contour(out, 305.0f, 345.0f, 395.0f, 435.0f, true);
}

// Minimal deterministic vector fallback glyph when no TTF is available.
static void build_fallback_glyph_contours(uint32_t cp, std::vector<TtfFont::RawContour>& out, float& out_adv) {
    out.clear();
    if (cp == 0x20u || cp == 0x3000u) {
        out_adv = (cp == 0x3000u) ? 900.0f : 320.0f;
        return;
    }
    out_adv = (cp >= 0xAC00u && cp <= 0xD7A3u) ? 920.0f : 640.0f;
    // Outer frame + deterministic inner bar signature derived from codepoint bits
    const float w = out_adv - 120.0f;
    add_rect_contour(out, 60.0f, 40.0f, 60.0f + w, 740.0f, true);
    add_rect_contour(out, 130.0f, 110.0f, 60.0f + w - 70.0f, 670.0f, false);
    const uint32_t sig = (cp * 2654435761u) >> 24u;
    if ((sig & 1u) != 0u) add_rect_contour(out, 180.0f, 500.0f, 60.0f + w - 120.0f, 590.0f, true);
    if ((sig & 2u) != 0u) add_rect_contour(out, 180.0f, 340.0f, 60.0f + w - 120.0f, 430.0f, true);
    if ((sig & 4u) != 0u) add_rect_contour(out, 180.0f, 180.0f, 60.0f + w - 120.0f, 270.0f, true);
}

// =========================================================================
// 5. Deterministic Shelf Atlas Packer & SDF/MSDF Rasterizer
// =========================================================================
struct ShelfPacker {
    uint32_t atlas_w = 0u;
    uint32_t atlas_h = 0u;
    uint32_t gutter  = 1u;
    uint32_t cur_x   = 1u;
    uint32_t cur_y   = 1u;
    uint32_t row_h   = 0u;
    uint32_t used_h  = 0u;

    bool alloc(uint32_t w, uint32_t h, uint32_t& out_x, uint32_t& out_y) noexcept {
        if (w == 0u || h == 0u) {
            out_x = 0u; out_y = 0u;
            return true;
        }
        if (w + gutter * 2u > atlas_w || h + gutter * 2u > atlas_h) {
            return false;
        }
        if (cur_x + w + gutter > atlas_w) {
            cur_x = gutter;
            cur_y += row_h + gutter;
            row_h = 0u;
        }
        if (cur_y + h + gutter > atlas_h) {
            return false;
        }
        out_x = cur_x;
        out_y = cur_y;
        cur_x += w + gutter;
        if (h > row_h) row_h = h;
        const uint32_t bot = cur_y + row_h + gutter;
        if (bot > used_h) used_h = bot;
        return true;
    }
};

static uint8_t encode_sd(float signed_dist, float px_range) noexcept {
    const float norm = det_clamp(0.5f + signed_dist / (2.0f * px_range), 0.0f, 1.0f);
    const float q = det_round(norm * 255.0f);
    return static_cast<uint8_t>(det_clamp(q, 0.0f, 255.0f));
}

static void render_glyph_sdf_msdf(
    const std::vector<Segment>& segs,
    float cell_x0,
    float cell_y_top,
    uint32_t cell_w,
    uint32_t cell_h,
    uint32_t dst_x,
    uint32_t dst_y,
    uint32_t atlas_w,
    AtlasFormat format,
    float sdf_px_range,
    std::vector<uint8_t>& atlas_pixels
) {
    const uint32_t ch = static_cast<uint32_t>(format);
    const float inv_range_guard = sdf_px_range > 0.25f ? sdf_px_range : 0.25f;

    for (uint32_t iy = 0u; iy < cell_h; ++iy) {
        const float py = cell_y_top - (static_cast<float>(iy) + 0.5f);
        const size_t row_off = static_cast<size_t>(dst_y + iy) * static_cast<size_t>(atlas_w);

        for (uint32_t ix = 0u; ix < cell_w; ++ix) {
            const float px = cell_x0 + (static_cast<float>(ix) + 0.5f);

            // Exact non-zero winding test (horizontal ray +X)
            int32_t winding = 0;
            float best_all_d2 = 1.0e20f;

            // Per-channel tracking for MSDF
            float   best_ch_d2[3]     = {1.0e20f, 1.0e20f, 1.0e20f};
            float   best_ch_ortho[3]  = {-1.0f, -1.0f, -1.0f};
            float   best_ch_pseudo[3] = {-1.0e9f, -1.0e9f, -1.0e9f};
            float   best_ch_sign[3]   = {-1.0f, -1.0f, -1.0f};

            for (const auto& s : segs) {
                // Non-zero winding contribution
                if (s.ay <= py) {
                    if (s.by > py) {
                        const float cross = s.dx * (py - s.ay) - s.dy * (px - s.ax);
                        if (cross > 0.0f) ++winding;
                    }
                } else {
                    if (s.by <= py) {
                        const float cross = s.dx * (py - s.ay) - s.dy * (px - s.ax);
                        if (cross < 0.0f) --winding;
                    }
                }

                // Fast AABB lower bound check against global worst bound
                const float rx = (px < s.min_x) ? (s.min_x - px) : ((px > s.max_x) ? (px - s.max_x) : 0.0f);
                const float ry = (py < s.min_y) ? (s.min_y - py) : ((py > s.max_y) ? (py - s.max_y) : 0.0f);
                const float box_d2 = rx * rx + ry * ry;

                if (format == AtlasFormat::SDF_R8) {
                    if (box_d2 >= best_all_d2) continue;
                } else {
                    float worst_needed = best_all_d2;
                    if ((s.color_mask & 1u) != 0u && best_ch_d2[0] > worst_needed) worst_needed = best_ch_d2[0];
                    if ((s.color_mask & 2u) != 0u && best_ch_d2[1] > worst_needed) worst_needed = best_ch_d2[1];
                    if ((s.color_mask & 4u) != 0u && best_ch_d2[2] > worst_needed) worst_needed = best_ch_d2[2];
                    if (box_d2 > worst_needed + 1e-4f) continue;
                }

                const float apx = px - s.ax;
                const float apy = py - s.ay;
                const float t_raw = (apx * s.dx + apy * s.dy) * s.inv_len2;
                const float t = det_clamp(t_raw, 0.0f, 1.0f);
                const float qx = s.ax + t * s.dx;
                const float qy = s.ay + t * s.dy;
                const float vx = px - qx;
                const float vy = py - qy;
                const float d2 = vx * vx + vy * vy;

                if (d2 < best_all_d2) {
                    best_all_d2 = d2;
                }

                if (format == AtlasFormat::MSDF_RGB8) {
                    // Signed perpendicular distance to infinite edge line (positive on inward/right side)
                    const float pseudo = apx * s.nx + apy * s.ny;
                    const float edge_sign = (pseudo >= 0.0f) ? 1.0f : -1.0f;
                    // Orthogonality tie-breaker for pixels near shared vertices
                    float ortho = 0.0f;
                    if (d2 > 1e-12f) {
                        const float inv_d = 1.0f / det_sqrt(d2);
                        ortho = det_abs(s.tx * (vy * inv_d) - s.ty * (vx * inv_d));
                    } else {
                        ortho = 1.0f;
                    }

                    for (int c = 0; c < 3; ++c) {
                        if ((s.color_mask & (1u << c)) == 0u) continue;
                        const bool strictly_closer = (d2 + 1e-5f < best_ch_d2[c]);
                        const bool tie_better_ortho = (det_abs(d2 - best_ch_d2[c]) <= 1e-5f) && (ortho > best_ch_ortho[c]);
                        if (strictly_closer || tie_better_ortho) {
                            best_ch_d2[c]     = d2;
                            best_ch_ortho[c]  = ortho;
                            best_ch_pseudo[c] = pseudo;
                            best_ch_sign[c]   = edge_sign;
                        }
                    }
                }
            }

            const bool inside = (winding != 0);
            const float global_dist = det_sqrt(best_all_d2);
            const float global_sd = inside ? global_dist : -global_dist;
            const size_t pix_off = (row_off + static_cast<size_t>(dst_x + ix)) * static_cast<size_t>(ch);

            if (format == AtlasFormat::SDF_R8) {
                atlas_pixels[pix_off] = encode_sd(global_sd, inv_range_guard);
            } else {
                float sd[3];
                for (int c = 0; c < 3; ++c) {
                    if (best_ch_d2[c] >= 1.0e19f) {
                        sd[c] = global_sd;
                    } else {
                        // Use pseudo-distance clamped in magnitude to true distance for razor-sharp corners
                        const float d = det_sqrt(best_ch_d2[c]);
                        const float p = best_ch_pseudo[c];
                        // If pseudo-distance is consistent with segment side, use it for crisp corner miter
                        if ((p >= 0.0f) == (best_ch_sign[c] >= 0.0f)) {
                            sd[c] = det_clamp(p, -d, d);
                        } else {
                            sd[c] = best_ch_sign[c] * d;
                        }
                    }
                }

                // Exact non-zero winding consistency guard (prevents any seam artifact on overlapping TTF strokes)
                const float med = det_median3(sd[0], sd[1], sd[2]);
                if ((med >= 0.0f) != inside) {
                    sd[0] = global_sd;
                    sd[1] = global_sd;
                    sd[2] = global_sd;
                }

                atlas_pixels[pix_off + 0u] = encode_sd(sd[0], inv_range_guard);
                atlas_pixels[pix_off + 1u] = encode_sd(sd[1], inv_range_guard);
                atlas_pixels[pix_off + 2u] = encode_sd(sd[2], inv_range_guard);
            }
        }
    }
}

} // namespace

// =========================================================================
// 6. FontAtlas Public Implementation
// =========================================================================
bool FontAtlas::build_from_ttf_memory(
    std::span<const uint8_t> ttf_bytes,
    std::span<const uint32_t> codepoints,
    const FontAtlasConfig& cfg
) {
    width_        = cfg.atlas_width;
    height_       = cfg.atlas_height;
    format_       = cfg.format;
    em_size_px_   = cfg.em_size_px > 4.0f ? cfg.em_size_px : 28.0f;
    sdf_px_range_ = cfg.sdf_px_range > 0.5f ? cfg.sdf_px_range : 3.0f;
    glyphs_.clear();
    stats_ = {};
    stats_.requested_codepoints = static_cast<uint32_t>(codepoints.size());

    const uint32_t ch = static_cast<uint32_t>(format_);
    pixels_.assign(static_cast<size_t>(width_) * static_cast<size_t>(height_) * static_cast<size_t>(ch), 0u);

    TtfFont ttf;
    std::string ttf_err;
    const bool has_ttf = !ttf_bytes.empty() && ttf.init(ttf_bytes, ttf_err);
    stats_.used_ttf_source = has_ttf;
    if (!has_ttf) {
        stats_.source_error = ttf_bytes.empty() ? "No TTF supplied (using built-in fallback)" : ttf_err;
    }

    const float scale = has_ttf
        ? (em_size_px_ / static_cast<float>(ttf.units_per_em))
        : (em_size_px_ / 1000.0f);

    if (has_ttf) {
        ascent_px_      = static_cast<float>(ttf.ascent) * scale;
        descent_px_     = static_cast<float>(ttf.descent) * scale;
        line_height_px_ = static_cast<float>(ttf.ascent - ttf.descent + ttf.line_gap) * scale;
        if (line_height_px_ < em_size_px_ * 1.05f) {
            line_height_px_ = em_size_px_ * 1.25f;
        }
    } else {
        ascent_px_      = em_size_px_ * 0.80f;
        descent_px_     = -em_size_px_ * 0.20f;
        line_height_px_ = em_size_px_ * 1.25f;
    }

    // Deduplicate & sort codepoints deterministically in ascending order
    std::vector<uint32_t> sorted_cps(codepoints.begin(), codepoints.end());
    std::sort(sorted_cps.begin(), sorted_cps.end());
    sorted_cps.erase(std::unique(sorted_cps.begin(), sorted_cps.end()), sorted_cps.end());

    const float pad = det_ceil(sdf_px_range_) + 1.0f;

    struct PreparedGlyph {
        uint32_t             cp           = 0u;
        uint32_t             gid          = 0u;
        float                adv_units    = 700.0f;
        uint32_t             flags        = AE_GLYPH_FLAG_NONE;
        bool                 missing_ttf  = false;
        std::vector<Segment> segs;
        float                cell_x0      = 0.0f;
        float                cell_y_top   = 0.0f;
        uint32_t             cw           = 0u;
        uint32_t             ch_px        = 0u;
    };

    auto prepare_outline = [&](
        uint32_t cp,
        uint32_t gid,
        const std::vector<TtfFont::RawContour>& raw_contours,
        float adv_units,
        uint32_t flags,
        PreparedGlyph& out_pg
    ) {
        out_pg = {};
        out_pg.cp        = cp;
        out_pg.gid       = gid;
        out_pg.adv_units = adv_units;
        out_pg.flags     = flags;
        contours_to_segments(raw_contours, scale, cfg.curve_subdiv, out_pg.segs);
        if (out_pg.segs.empty()) {
            out_pg.flags |= AE_GLYPH_FLAG_EMPTY;
            return;
        }
        float min_x =  1.0e20f, max_x = -1.0e20f;
        float min_y =  1.0e20f, max_y = -1.0e20f;
        for (const auto& s : out_pg.segs) {
            if (s.min_x < min_x) min_x = s.min_x;
            if (s.max_x > max_x) max_x = s.max_x;
            if (s.min_y < min_y) min_y = s.min_y;
            if (s.max_y > max_y) max_y = s.max_y;
        }
        const float cx0  = det_floor(min_x) - pad;
        const float cx1  = det_ceil(max_x)  + pad;
        const float cy_t = det_ceil(max_y)  + pad;
        const float cy_b = det_floor(min_y) - pad;
        out_pg.cell_x0    = cx0;
        out_pg.cell_y_top = cy_t;
        out_pg.cw         = static_cast<uint32_t>(det_max(1.0f, cx1 - cx0));
        out_pg.ch_px      = static_cast<uint32_t>(det_max(1.0f, cy_t - cy_b));
    };

    PreparedGlyph tofu_pg{};
    {
        std::vector<TtfFont::RawContour> tofu_c;
        build_tofu_contours(tofu_c);
        prepare_outline(0xFFFDu, 0u, tofu_c, 700.0f, AE_GLYPH_FLAG_MISSING | AE_GLYPH_FLAG_FALLBACK, tofu_pg);
    }

    std::vector<PreparedGlyph> prepared;
    prepared.reserve(sorted_cps.size());
    std::vector<TtfFont::RawContour> raw_contours;
    for (uint32_t cp : sorted_cps) {
        raw_contours.clear();
        float adv_units = 700.0f;
        uint32_t gid = 0u;
        uint32_t gflags = AE_GLYPH_FLAG_NONE;

        if (has_ttf) {
            gid = ttf.lookup_glyph_index(cp);
            if (gid == 0u) {
                PreparedGlyph pg{};
                pg.cp          = cp;
                pg.gid         = 0u;
                pg.missing_ttf = true;
                prepared.push_back(std::move(pg));
                continue;
            }
            float lsb = 0.0f;
            ttf.read_hmetrics(gid, adv_units, lsb);
            bool is_comp = false;
            (void)ttf.extract_raw_contours(gid, 1.0f, 0.0f, 0.0f, 1.0f, 0.0f, 0.0f, 0, raw_contours, is_comp);
            if (is_comp) {
                gflags |= AE_GLYPH_FLAG_COMPOSITE;
                ++stats_.composite_glyphs;
            }
        } else {
            build_fallback_glyph_contours(cp, raw_contours, adv_units);
            gflags |= AE_GLYPH_FLAG_FALLBACK;
            ++stats_.fallback_glyphs;
        }

        PreparedGlyph pg{};
        prepare_outline(cp, gid, raw_contours, adv_units, gflags, pg);
        prepared.push_back(std::move(pg));
    }

    if (cfg.auto_expand) {
        const uint32_t max_w = (cfg.max_atlas_width  >= width_)  ? cfg.max_atlas_width  : width_;
        const uint32_t max_h = (cfg.max_atlas_height >= height_) ? cfg.max_atlas_height : height_;
        auto fits_in = [&](uint32_t tw, uint32_t th) -> bool {
            ShelfPacker dry{tw, th, cfg.gutter_px, cfg.gutter_px, cfg.gutter_px, 0u, 0u};
            uint32_t dx = 0u, dy = 0u;
            if (!dry.alloc(tofu_pg.cw, tofu_pg.ch_px, dx, dy)) return false;
            for (const auto& pg : prepared) {
                if (pg.missing_ttf || pg.cw == 0u || pg.ch_px == 0u) continue;
                if (!dry.alloc(pg.cw, pg.ch_px, dx, dy)) return false;
            }
            return true;
        };
        while (!fits_in(width_, height_) && (width_ < max_w || height_ < max_h)) {
            if (width_ <= height_ && width_ < max_w) {
                const uint32_t next_w = (width_ <= max_w / 2u) ? (width_ * 2u) : max_w;
                if (next_w == width_) break;
                width_ = next_w;
            } else if (height_ < max_h) {
                const uint32_t next_h = (height_ <= max_h / 2u) ? (height_ * 2u) : max_h;
                if (next_h == height_) break;
                height_ = next_h;
            } else {
                const uint32_t next_w = (width_ <= max_w / 2u) ? (width_ * 2u) : max_w;
                if (next_w == width_) break;
                width_ = next_w;
            }
        }
        pixels_.assign(static_cast<size_t>(width_) * static_cast<size_t>(height_) * static_cast<size_t>(ch), 0u);
    }

    ShelfPacker packer{width_, height_, cfg.gutter_px, cfg.gutter_px, cfg.gutter_px, 0u, 0u};
    const float inv_w = 1.0f / static_cast<float>(width_);
    const float inv_h = 1.0f / static_cast<float>(height_);

    auto pack_prepared = [&](const PreparedGlyph& pg, GlyphMetric& out_m) -> bool {
        out_m = {};
        out_m.codepoint   = pg.cp;
        out_m.glyph_index = pg.gid;
        out_m.advance_x   = pg.adv_units * scale;
        out_m.flags       = pg.flags;
        if (pg.segs.empty()) {
            out_m.flags |= AE_GLYPH_FLAG_EMPTY;
            return true;
        }
        uint32_t ax = 0u, ay = 0u;
        if (!packer.alloc(pg.cw, pg.ch_px, ax, ay)) {
            ++stats_.atlas_overflow_count;
            return false;
        }
        render_glyph_sdf_msdf(
            pg.segs, pg.cell_x0, pg.cell_y_top, pg.cw, pg.ch_px, ax, ay, width_, format_, sdf_px_range_, pixels_
        );
        out_m.atlas_x   = ax;
        out_m.atlas_y   = ay;
        out_m.atlas_w   = pg.cw;
        out_m.atlas_h   = pg.ch_px;
        out_m.u0        = static_cast<float>(ax) * inv_w;
        out_m.v0        = static_cast<float>(ay) * inv_h;
        out_m.u1        = static_cast<float>(ax + pg.cw) * inv_w;
        out_m.v1        = static_cast<float>(ay + pg.ch_px) * inv_h;
        out_m.bearing_x = pg.cell_x0;
        out_m.bearing_y = pg.cell_y_top;
        out_m.width     = static_cast<float>(pg.cw);
        out_m.height    = static_cast<float>(pg.ch_px);
        return true;
    };

    // Always pack the canonical tofu fallback glyph first
    (void)pack_prepared(tofu_pg, tofu_glyph_);

    glyphs_.reserve(prepared.size());
    for (const auto& pg : prepared) {
        if (pg.missing_ttf) {
            ++stats_.missing_glyphs;
            ++stats_.fallback_glyphs;
            GlyphMetric m = tofu_glyph_;
            m.codepoint = pg.cp;
            m.glyph_index = 0u;
            m.flags = AE_GLYPH_FLAG_MISSING | AE_GLYPH_FLAG_FALLBACK;
            glyphs_.push_back(m);
            continue;
        }

        GlyphMetric m{};
        if (pack_prepared(pg, m)) {
            glyphs_.push_back(m);
            ++stats_.packed_glyphs;
        } else {
            // Atlas full -> record tofu metric for safe lookup, but fail explicitly below
            GlyphMetric fm = tofu_glyph_;
            fm.codepoint = pg.cp;
            fm.flags = AE_GLYPH_FLAG_MISSING | AE_GLYPH_FLAG_FALLBACK;
            glyphs_.push_back(fm);
            ++stats_.missing_glyphs;
        }
    }

    stats_.used_height_px = packer.used_h;
    stats_.occupancy_ratio = (height_ > 0u)
        ? (static_cast<float>(packer.used_h) / static_cast<float>(height_))
        : 0.0f;
    if (stats_.atlas_overflow_count > 0u) {
        stats_.source_error = "Font atlas capacity overflow: " +
            std::to_string(stats_.atlas_overflow_count) + " glyph(s) exceeded " +
            std::to_string(width_) + "x" + std::to_string(height_) + " atlas";
        return false;
    }
    return has_ttf;
}

namespace {

std::filesystem::path current_exe_dir() noexcept {
    namespace fs = std::filesystem;
    std::error_code ec;
#if defined(_WIN32)
    char buf[4096]{};
    const DWORD n = ::GetModuleFileNameA(nullptr, buf, static_cast<DWORD>(sizeof(buf) - 1u));
    if (n > 0u && n < sizeof(buf)) {
        return fs::path(buf).parent_path();
    }
#elif defined(__APPLE__)
    char buf[4096]{};
    uint32_t sz = static_cast<uint32_t>(sizeof(buf));
    if (_NSGetExecutablePath(buf, &sz) == 0) {
        fs::path p = fs::weakly_canonical(fs::path(buf), ec);
        return (ec ? fs::path(buf) : p).parent_path();
    }
#elif defined(__linux__)
    char buf[4096]{};
    const ssize_t n = ::readlink("/proc/self/exe", buf, sizeof(buf) - 1u);
    if (n > 0) {
        buf[n] = '\0';
        return fs::path(buf).parent_path();
    }
#endif
    return fs::current_path(ec);
}

bool is_existing_regular_file(const std::filesystem::path& p) noexcept {
    std::error_code ec;
    return !p.empty() && std::filesystem::is_regular_file(p, ec);
}

} // namespace

std::string FontAtlas::default_sdk_font_path_impl(const char* compile_time_fallback) noexcept {
    namespace fs = std::filesystem;
    try {
        if (const char* env_p = std::getenv("REIFY_FONT_PATH"); env_p && env_p[0] != '\0') {
            const fs::path ep(env_p);
            if (is_existing_regular_file(ep)) return ep.string();
        }

        const fs::path exe_dir = current_exe_dir();
        if (!exe_dir.empty()) {
            const std::array<fs::path, 5> rel_candidates = {
                exe_dir / ".." / "share" / "reify" / "fonts" / "NanumGothic.ttf",
                exe_dir / "share" / "reify" / "fonts" / "NanumGothic.ttf",
                exe_dir / ".." / ".." / "engine" / "assets" / "fonts" / "NanumGothic.ttf",
                exe_dir / ".." / "engine" / "assets" / "fonts" / "NanumGothic.ttf",
                exe_dir / "NanumGothic.ttf"
            };
            std::error_code ec;
            for (const auto& cand : rel_candidates) {
                if (is_existing_regular_file(cand)) {
                    const fs::path canon = fs::weakly_canonical(cand, ec);
                    return (ec ? cand : canon).string();
                }
            }
        }

        if (compile_time_fallback && compile_time_fallback[0] != '\0') {
            const fs::path fb(compile_time_fallback);
            if (is_existing_regular_file(fb)) return fb.string();
        }

        const std::array<const char*, 3> sys_candidates = {
            "/usr/share/fonts/truetype/nanum/NanumGothic.ttf",
            "/usr/local/share/reify/fonts/NanumGothic.ttf",
            "/Library/Fonts/NanumGothic.ttf"
        };
        for (const char* sc : sys_candidates) {
            const fs::path sp(sc);
            if (is_existing_regular_file(sp)) return sp.string();
        }
    } catch (...) {
    }
    return {};
}

bool FontAtlas::build_from_ttf_file(
    const std::string& ttf_path,
    std::span<const uint32_t> codepoints,
    const FontAtlasConfig& cfg
) {
    std::ifstream ifs(ttf_path, std::ios::binary | std::ios::ate);
    if (!ifs.is_open()) {
        build_fallback_only(codepoints, cfg);
        stats_.source_error = "Failed to open TTF file: " + ttf_path;
        return false;
    }
    const std::streamsize sz = ifs.tellg();
    if (sz <= 0 || sz > 64 * 1024 * 1024) {
        build_fallback_only(codepoints, cfg);
        stats_.source_error = "Invalid TTF file size: " + ttf_path;
        return false;
    }
    ifs.seekg(0, std::ios::beg);
    std::vector<uint8_t> buf(static_cast<size_t>(sz));
    if (!ifs.read(reinterpret_cast<char*>(buf.data()), sz)) {
        build_fallback_only(codepoints, cfg);
        stats_.source_error = "Failed to read TTF file: " + ttf_path;
        return false;
    }
    return build_from_ttf_memory(buf, codepoints, cfg);
}

void FontAtlas::build_fallback_only(
    std::span<const uint32_t> codepoints,
    const FontAtlasConfig& cfg
) {
    (void)build_from_ttf_memory({}, codepoints, cfg);
}

const GlyphMetric* FontAtlas::find_glyph(uint32_t codepoint) const noexcept {
    auto it = std::lower_bound(
        glyphs_.begin(), glyphs_.end(), codepoint,
        [](const GlyphMetric& g, uint32_t cp) { return g.codepoint < cp; }
    );
    if (it != glyphs_.end() && it->codepoint == codepoint) {
        return &(*it);
    }
    return nullptr;
}

const GlyphMetric& FontAtlas::lookup_or_tofu(uint32_t codepoint, bool* out_is_missing) const noexcept {
    const GlyphMetric* g = find_glyph(codepoint);
    if (g != nullptr) {
        if (out_is_missing) {
            *out_is_missing = ((g->flags & AE_GLYPH_FLAG_MISSING) != 0u);
        }
        return *g;
    }
    if (out_is_missing) {
        *out_is_missing = true;
    }
    return tofu_glyph_;
}

std::string FontAtlas::compute_sha256() const noexcept {
    Sha256 h;
    h.update_u32_le(width_);
    h.update_u32_le(height_);
    h.update_u32_le(static_cast<uint32_t>(format_));
    h.update_f32_le(em_size_px_);
    h.update_f32_le(sdf_px_range_);
    h.update_f32_le(ascent_px_);
    h.update_f32_le(descent_px_);
    h.update_f32_le(line_height_px_);
    h.update_u32_le(static_cast<uint32_t>(glyphs_.size()));
    for (const auto& g : glyphs_) {
        h.update_u32_le(g.codepoint);
        h.update_u32_le(g.glyph_index);
        h.update_f32_le(g.u0);
        h.update_f32_le(g.v0);
        h.update_f32_le(g.u1);
        h.update_f32_le(g.v1);
        h.update_f32_le(g.advance_x);
        h.update_f32_le(g.bearing_x);
        h.update_f32_le(g.bearing_y);
        h.update_f32_le(g.width);
        h.update_f32_le(g.height);
        h.update_u32_le(g.atlas_x);
        h.update_u32_le(g.atlas_y);
        h.update_u32_le(g.atlas_w);
        h.update_u32_le(g.atlas_h);
        h.update_u32_le(g.flags);
    }
    if (!pixels_.empty()) {
        h.update(pixels_.data(), pixels_.size());
    }
    return h.final_hex();
}

} // namespace ae::ui
