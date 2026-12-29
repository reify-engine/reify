// engine/modules/vfx/src/vfx_why.cpp — Wave 4 C22 VFX `Why-Invisible` & Translucent Causal Provenance
// Zero libm transcendental calls (lint_det_math.sh clean).

#include "ae/vfx/vfx_why.hpp"
#include "ae/core/det_math.hpp"

#include <algorithm>
#include <iomanip>
#include <sstream>
#include <unordered_map>

namespace ae::vfx {

namespace {

const char* vfx_kind_str(VfxItemKind k) noexcept {
    switch (k) {
        case VfxItemKind::ParticleEmitter: return "particle_emitter";
        case VfxItemKind::RibbonTrail:     return "ribbon_trail";
        case VfxItemKind::ProjectedDecal:  return "projected_decal";
    }
    return "unknown";
}

std::string json_escape(const std::string& s) {
    std::string out;
    out.reserve(s.size() + 8u);
    for (char c : s) {
        switch (c) {
            case '"':  out += "\\\""; break;
            case '\\': out += "\\\\"; break;
            case '\n': out += "\\n";  break;
            case '\r': out += "\\r";  break;
            case '\t': out += "\\t";  break;
            default:   out += c;      break;
        }
    }
    return out;
}

void project_sphere_bbox(const float vp[16], const float c[3], float r,
                         uint32_t w, uint32_t h,
                         uint32_t& out_x0, uint32_t& out_y0,
                         uint32_t& out_x1, uint32_t& out_y1,
                         bool& out_valid) noexcept {
    out_valid = false;
    if (w == 0u || h == 0u) return;
    float min_u = 1e30f, min_v = 1e30f, max_u = -1e30f, max_v = -1e30f;
    static constexpr float kOff[8][3] = {
        {-1,-1,-1},{1,-1,-1},{-1,1,-1},{1,1,-1},
        {-1,-1, 1},{1,-1, 1},{-1,1, 1},{1,1, 1}
    };
    int valid_pts = 0;
    for (int i = 0; i < 8; ++i) {
        const float px = c[0] + kOff[i][0] * r;
        const float py = c[1] + kOff[i][1] * r;
        const float pz = c[2] + kOff[i][2] * r;
        const float cx = vp[0]*px + vp[4]*py + vp[8]*pz  + vp[12];
        const float cy = vp[1]*px + vp[5]*py + vp[9]*pz  + vp[13];
        const float cw = vp[3]*px + vp[7]*py + vp[11]*pz + vp[15];
        if (cw <= 1e-4f) continue;
        const float u = (cx / cw) * 0.5f + 0.5f;
        const float v = (cy / cw) * 0.5f + 0.5f;
        if (u < min_u) min_u = u;
        if (v < min_v) min_v = v;
        if (u > max_u) max_u = u;
        if (v > max_v) max_v = v;
        ++valid_pts;
    }
    if (valid_pts == 0) return;
    if (max_u < 0.0f || max_v < 0.0f || min_u > 1.0f || min_v > 1.0f) return;
    const float cu0 = (min_u < 0.0f) ? 0.0f : (min_u > 1.0f ? 1.0f : min_u);
    const float cv0 = (min_v < 0.0f) ? 0.0f : (min_v > 1.0f ? 1.0f : min_v);
    const float cu1 = (max_u < 0.0f) ? 0.0f : (max_u > 1.0f ? 1.0f : max_u);
    const float cv1 = (max_v < 0.0f) ? 0.0f : (max_v > 1.0f ? 1.0f : max_v);
    out_x0 = static_cast<uint32_t>(cu0 * static_cast<float>(w - 1u));
    out_y0 = static_cast<uint32_t>(cv0 * static_cast<float>(h - 1u));
    out_x1 = static_cast<uint32_t>(cu1 * static_cast<float>(w - 1u));
    out_y1 = static_cast<uint32_t>(cv1 * static_cast<float>(h - 1u));
    out_valid = true;
}

} // namespace

void extract_vfx_frustum_planes(const float vp[16], float out_planes[6][4]) noexcept {
    // Column-major Vulkan clip space: x in [-w, w], y in [-w, w], Reversed-Z z in [0, w] (0=far, w=near)
    auto row = [&](int r, float out[4]) {
        out[0] = vp[0 + r];
        out[1] = vp[4 + r];
        out[2] = vp[8 + r];
        out[3] = vp[12 + r];
    };
    float r0[4], r1[4], r2[4], r3[4];
    row(0, r0); row(1, r1); row(2, r2); row(3, r3);

    auto set_plane = [&](int idx, float a, float b, float c, float d) {
        const float len = ae::core::det_sqrt((a * a + b * b) + c * c);
        const float inv = (len > 1e-8f) ? (1.0f / len) : 1.0f;
        out_planes[idx][0] = a * inv;
        out_planes[idx][1] = b * inv;
        out_planes[idx][2] = c * inv;
        out_planes[idx][3] = d * inv;
    };

    set_plane(0, r3[0] + r0[0], r3[1] + r0[1], r3[2] + r0[2], r3[3] + r0[3]); // LEFT
    set_plane(1, r3[0] - r0[0], r3[1] - r0[1], r3[2] - r0[2], r3[3] - r0[3]); // RIGHT
    set_plane(2, r3[0] + r1[0], r3[1] + r1[1], r3[2] + r1[2], r3[3] + r1[3]); // TOP (Vulkan Y-down)
    set_plane(3, r3[0] - r1[0], r3[1] - r1[1], r3[2] - r1[2], r3[3] - r1[3]); // BOTTOM
    set_plane(4, r2[0],         r2[1],         r2[2],         r2[3]);         // FAR  (z >= 0)
    set_plane(5, r3[0] - r2[0], r3[1] - r2[1], r3[2] - r2[2], r3[3] - r2[3]); // NEAR (z <= w)
}

namespace {

VfxWhyReport query_single_vfx_slot(
    const VfxInspectLog& log,
    uint32_t found_slot,
    const uint32_t* scene_packed_id,
    uint32_t scene_w,
    uint32_t scene_h,
    const std::vector<uint32_t>* draw_idx_to_entity_id) {

    const VfxCausalSlotEntry& slot = log.slots[found_slot];
    VfxWhyReport rep{};
    rep.entity_id       = slot.entity_id;
    rep.kind            = slot.kind;
    rep.item_id         = slot.item_id;
    rep.causal_slot     = found_slot;
    rep.cause_event_id  = slot.cause_event_id;
    rep.cause_tick      = slot.cause_tick;
    rep.draw_index      = log.base_vfx_draw_index + found_slot;
    rep.active_elements = slot.active_elements;
    rep.max_alpha       = slot.max_alpha;
    rep.matched_slot_count = 1u;

    // Count visible translucent pixels in trans_packed_id
    const uint32_t target_packed = (rep.draw_index + 1u) & 0x7FFFFFFFu;
    uint32_t vis_px = 0u;
    for (uint32_t p : log.trans_packed_id) {
        if (p == target_packed) ++vis_px;
    }
    rep.visible_pixels = vis_px;

    if (found_slot < log.gpu_slot_stats.size()) {
        const auto& gs = log.gpu_slot_stats[found_slot];
        rep.depth_passed_frags = gs.depth_passed_frags;
        rep.depth_failed_frags = gs.depth_failed_frags;
        rep.visible_frags      = gs.visible_frags;
        rep.soft_faded_frags   = gs.soft_faded_frags;
    }

    if (vis_px > 0u) {
        rep.visible = true;
        rep.visible_slot_count = 1u;
        rep.stage   = "VISIBLE";
        rep.reason  = "VISIBLE";
        rep.summary = "VFX entity is visible with " + std::to_string(vis_px) + " translucent pixels";
        return rep;
    }

    // Stage A-1: Zero particles / ribbon vertices / expired decal
    if (slot.active_elements == 0u) {
        rep.stage   = "SIMULATION";
        rep.reason  = "VFX_ZERO_PARTICLES";
        rep.summary = std::string(vfx_kind_str(slot.kind)) + " has 0 active elements at this tick";
        return rep;
    }

    // Stage A-2: Alpha zero
    if (slot.max_alpha <= 1e-4f) {
        rep.stage   = "MATERIAL";
        rep.reason  = "VFX_ALPHA_ZERO";
        rep.summary = std::string(vfx_kind_str(slot.kind)) + " has effective alpha 0";
        return rep;
    }

    // Stage A-3: 6-plane Reversed-Z Frustum check
    static constexpr const char* kPlaneNames[6] = {"LEFT", "RIGHT", "TOP", "BOTTOM", "FAR", "NEAR"};
    float min_signed_dist = 1e30f;
    for (int p = 0; p < 6; ++p) {
        const float d = ((log.frustum_planes[p][0] * slot.bound_center[0] +
                          log.frustum_planes[p][1] * slot.bound_center[1]) +
                          log.frustum_planes[p][2] * slot.bound_center[2]) +
                          log.frustum_planes[p][3];
        if (d < min_signed_dist) min_signed_dist = d;
        if (d < -slot.bound_radius) {
            rep.failed_frustum_planes.emplace_back(kPlaneNames[p]);
        }
    }
    rep.signed_distance_m = min_signed_dist;
    rep.in_frustum = rep.failed_frustum_planes.empty();
    if (!rep.in_frustum) {
        rep.stage   = "FRUSTUM_CULL";
        rep.reason  = "VFX_OUT_OF_FRUSTUM";
        rep.summary = std::string(vfx_kind_str(slot.kind)) + " bounding sphere is outside camera frustum";
        return rep;
    }

    // Stage B-1: Depth occluded by opaque geometry
    if (rep.depth_failed_frags > 0u && rep.depth_passed_frags == 0u) {
        rep.stage   = "DEPTH_TEST";
        rep.reason  = "VFX_DEPTH_OCCLUDED";
        rep.summary = std::string(vfx_kind_str(slot.kind)) + " completely occluded by opaque scene depth ("
                    + std::to_string(rep.depth_failed_frags) + " depth-failed fragments)";

        // Identify top opaque occluders from scene_packed_id inside projected bounding box
        if (scene_packed_id != nullptr && scene_w > 0u && scene_h > 0u) {
            uint32_t x0 = 0u, y0 = 0u, x1 = 0u, y1 = 0u;
            bool ok = false;
            project_sphere_bbox(log.view_proj, slot.bound_center, slot.bound_radius,
                                scene_w, scene_h, x0, y0, x1, y1, ok);
            if (ok) {
                std::unordered_map<uint32_t, uint32_t> counts;
                uint32_t total_px = 0u;
                for (uint32_t y = y0; y <= y1; ++y) {
                    for (uint32_t x = x0; x <= x1; ++x) {
                        const uint32_t pk = scene_packed_id[static_cast<size_t>(y) * scene_w + x];
                        const uint32_t d1 = pk & 0x7FFFFFFFu;
                        if (d1 != 0u && (pk & 0x80000000u) == 0u) {
                            counts[d1 - 1u]++;
                            ++total_px;
                        }
                    }
                }
                if (total_px > 0u) {
                    std::vector<VfxWhyOccluder> occs;
                    occs.reserve(counts.size());
                    for (const auto& kv : counts) {
                        VfxWhyOccluder o{};
                        o.draw_index  = kv.first;
                        o.occluded_px = kv.second;
                        o.share       = static_cast<double>(kv.second) / static_cast<double>(total_px);
                        if (draw_idx_to_entity_id && kv.first < draw_idx_to_entity_id->size()) {
                            o.entity_id = (*draw_idx_to_entity_id)[kv.first];
                        }
                        occs.push_back(o);
                    }
                    std::sort(occs.begin(), occs.end(), [](const VfxWhyOccluder& a, const VfxWhyOccluder& b) {
                        if (a.occluded_px != b.occluded_px) return a.occluded_px > b.occluded_px;
                        return a.draw_index < b.draw_index;
                    });
                    if (occs.size() > 4u) occs.resize(4u);
                    rep.occluders = std::move(occs);
                }
            }
        }
        return rep;
    }

    // Stage B-2: Passed depth or soft-faded / normal-angle attenuated / subpixel
    if (rep.soft_faded_frags > 0u) {
        rep.stage   = "FRAGMENT_ALPHA";
        rep.reason  = "VFX_SOFT_OR_NORMAL_FADED";
        rep.summary = std::string(vfx_kind_str(slot.kind)) + " faded to zero by soft-particle or normal-angle threshold";
        return rep;
    }

    rep.stage   = "RASTER";
    rep.reason  = "VFX_SUBPIXEL_OR_OVERWRITTEN";
    rep.summary = std::string(vfx_kind_str(slot.kind)) + " produced 0 winning translucent pixels";
    return rep;
}

int reason_priority(const std::string& reason) noexcept {
    if (reason == "VISIBLE")                     return 100;
    if (reason == "VFX_DEPTH_OCCLUDED")          return 60;
    if (reason == "VFX_SOFT_OR_NORMAL_FADED")    return 50;
    if (reason == "VFX_SUBPIXEL_OR_OVERWRITTEN") return 40;
    if (reason == "VFX_OUT_OF_FRUSTUM")          return 30;
    if (reason == "VFX_ALPHA_ZERO")              return 20;
    if (reason == "VFX_ZERO_PARTICLES")          return 10;
    return 0;
}

} // namespace

std::vector<VfxWhyReport> query_vfx_why_invisible_all(
    const VfxInspectLog& log,
    uint32_t entity_id,
    const uint32_t* scene_packed_id,
    uint32_t scene_w,
    uint32_t scene_h,
    const std::vector<uint32_t>* draw_idx_to_entity_id) {

    std::vector<VfxWhyReport> results;
    for (uint32_t i = 0u; i < static_cast<uint32_t>(log.slots.size()); ++i) {
        if (log.slots[i].entity_id == entity_id) {
            results.push_back(query_single_vfx_slot(
                log, i, scene_packed_id, scene_w, scene_h, draw_idx_to_entity_id));
        }
    }
    return results;
}

VfxWhyReport query_vfx_why_invisible(
    const VfxInspectLog& log,
    uint32_t entity_id,
    const uint32_t* scene_packed_id,
    uint32_t scene_w,
    uint32_t scene_h,
    const std::vector<uint32_t>* draw_idx_to_entity_id) {

    std::vector<VfxWhyReport> all = query_vfx_why_invisible_all(
        log, entity_id, scene_packed_id, scene_w, scene_h, draw_idx_to_entity_id);

    if (all.empty()) {
        VfxWhyReport rep{};
        rep.entity_id = entity_id;
        rep.visible = false;
        rep.stage   = "SUBMISSION";
        rep.reason  = "VFX_NOT_FOUND";
        rep.summary = "No VFX emitter, ribbon, or decal registered with entity_id=" + std::to_string(entity_id);
        return rep;
    }

    if (all.size() == 1u) {
        return all[0];
    }

    // Aggregate across all matching sibling VFX primitives (emitters/ribbons/decals)
    uint32_t total_vis_px = 0u;
    uint32_t vis_slots = 0u;
    uint32_t total_active = 0u;
    uint32_t total_dp = 0u, total_df = 0u, total_vf = 0u, total_sf = 0u;
    float max_alpha = 0.0f;
    size_t best_idx = 0u;
    int best_prio = -1;

    for (size_t i = 0u; i < all.size(); ++i) {
        const auto& r = all[i];
        total_vis_px += r.visible_pixels;
        if (r.visible) ++vis_slots;
        total_active += r.active_elements;
        total_dp += r.depth_passed_frags;
        total_df += r.depth_failed_frags;
        total_vf += r.visible_frags;
        total_sf += r.soft_faded_frags;
        if (r.max_alpha > max_alpha) max_alpha = r.max_alpha;
        const int prio = reason_priority(r.reason);
        if (prio > best_prio) {
            best_prio = prio;
            best_idx = i;
        }
    }

    VfxWhyReport agg = all[best_idx];
    agg.matched_slot_count = static_cast<uint32_t>(all.size());
    agg.visible_slot_count = vis_slots;
    agg.visible            = (vis_slots > 0u);
    agg.visible_pixels     = total_vis_px;
    agg.active_elements    = total_active;
    agg.max_alpha          = max_alpha;
    agg.depth_passed_frags = total_dp;
    agg.depth_failed_frags = total_df;
    agg.visible_frags      = total_vf;
    agg.soft_faded_frags   = total_sf;
    agg.summary += " (" + std::to_string(vis_slots) + "/" + std::to_string(all.size()) + " slots visible)";
    agg.slot_reports = std::move(all);
    return agg;
}

#if defined(AE_VFX_HAS_VULKAN)
VfxWhyReport query_vfx_why_invisible_with_capture(
    const VfxInspectLog& log,
    const ae::gfx::InspectCapture& capture,
    uint32_t entity_id) {
    std::vector<uint32_t> draw_to_ent;
    draw_to_ent.reserve(capture.draw_table_3d.size());
    for (const auto& rec : capture.draw_table_3d) {
        draw_to_ent.push_back(rec.entity_id);
    }
    return query_vfx_why_invisible(
        log,
        entity_id,
        capture.scene_packed_id.empty() ? nullptr : capture.scene_packed_id.data(),
        capture.width,
        capture.height,
        &draw_to_ent);
}
#endif

std::string VfxWhyReport::to_json(bool pretty) const {
    const char* nl  = pretty ? "\n" : "";
    const char* ind = pretty ? "  " : "";
    std::ostringstream oss;
    oss << std::fixed << std::setprecision(4);
    oss << "{" << nl;
    oss << ind << "\"schema\": \"reify.why_missing/1\"," << nl;
    oss << ind << "\"domain\": \"visual\"," << nl;
    oss << ind << "\"subsystem\": \"vfx\"," << nl;
    oss << ind << "\"vfx_kind\": \"" << vfx_kind_str(kind) << "\"," << nl;
    oss << ind << "\"entity_id\": " << entity_id << "," << nl;
    oss << ind << "\"cause_event_id\": " << cause_event_id << "," << nl;
    oss << ind << "\"cause_tick\": " << cause_tick << "," << nl;
    oss << ind << "\"visible\": " << (visible ? "true" : "false") << "," << nl;
    oss << ind << "\"visible_pixels\": " << visible_pixels << "," << nl;
    oss << ind << "\"matched_slot_count\": " << matched_slot_count << "," << nl;
    oss << ind << "\"visible_slot_count\": " << visible_slot_count << "," << nl;
    oss << ind << "\"stage\": \"" << json_escape(stage) << "\"," << nl;
    oss << ind << "\"reason\": \"" << json_escape(reason) << "\"," << nl;
    oss << ind << "\"summary\": \"" << json_escape(summary) << "\"," << nl;
    oss << ind << "\"metrics\": {" << nl;
    oss << ind << ind << "\"active_elements\": " << active_elements << "," << nl;
    oss << ind << ind << "\"max_alpha\": " << max_alpha << "," << nl;
    oss << ind << ind << "\"in_frustum\": " << (in_frustum ? "true" : "false") << "," << nl;
    oss << ind << ind << "\"signed_distance_m\": " << signed_distance_m << "," << nl;
    oss << ind << ind << "\"depth_passed_frags\": " << depth_passed_frags << "," << nl;
    oss << ind << ind << "\"depth_failed_frags\": " << depth_failed_frags << "," << nl;
    oss << ind << ind << "\"soft_faded_frags\": " << soft_faded_frags << nl;
    oss << ind << "}," << nl;
    oss << ind << "\"occluders\": [";
    for (size_t i = 0u; i < occluders.size(); ++i) {
        if (i > 0u) oss << ", ";
        oss << "{\"entity_id\": " << occluders[i].entity_id
            << ", \"draw_index\": " << occluders[i].draw_index
            << ", \"occluded_px\": " << occluders[i].occluded_px
            << ", \"share\": " << occluders[i].share << "}";
    }
    oss << "]" << nl << "}";
    return oss.str();
}

} // namespace ae::vfx
