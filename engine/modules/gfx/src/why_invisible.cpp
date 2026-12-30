// engine/modules/gfx/src/why_invisible.cpp
// Wave 3 C12: 2-Stage Reverse Non-Visibility Tracker (`reify.why_missing/1`, domain="visual").
// - Zero normal-path overhead (`enable_inspect == false` => 0 B / 0 dispatches).
// - Stage A: CPU submission boundary, 6-plane Vulkan Y-down Reversed-Z frustum, and 2D UI clip/alpha/texture audit.
// - Stage B: T2/T3 GPU culling bitmask + single-pass hardware raster occlusion probe (`why_invisible_probe.frag`).

#include "ae/gfx/why_invisible.hpp"
#if !defined(__APPLE__)
#include "ae/gfx/t1_renderer.hpp"
#endif

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <sstream>

namespace ae::gfx {

namespace {

inline double clean_zero(double v) noexcept {
    if (!std::isfinite(v)) return 0.0;
    return (std::fabs(v) < 1e-12) ? 0.0 : v;
}

inline std::string fmt_f6(double v) {
    char buf[64];
    std::snprintf(buf, sizeof(buf), "%.6f", clean_zero(v));
    return std::string(buf);
}

inline std::string fmt_f4(double v) {
    char buf[64];
    std::snprintf(buf, sizeof(buf), "%.4f", clean_zero(v));
    return std::string(buf);
}

inline std::string fmt_f3(double v) {
    char buf[64];
    std::snprintf(buf, sizeof(buf), "%.3f", clean_zero(v));
    return std::string(buf);
}

std::string json_escape_str(const std::string& s) {
    std::string out;
    out.reserve(s.size() + 4u);
    for (unsigned char c : s) {
        switch (c) {
            case '\"': out += "\\\""; break;
            case '\\': out += "\\\\"; break;
            case '\n': out += "\\n";  break;
            case '\r': out += "\\r";  break;
            case '\t': out += "\\t";  break;
            default:
                if (c < 0x20u) {
                    char buf[8];
                    std::snprintf(buf, sizeof(buf), "\\u%04x", static_cast<unsigned>(c));
                    out += buf;
                } else {
                    out.push_back(static_cast<char>(c));
                }
                break;
        }
    }
    return out;
}

const char* tier_name_str(QualityTier t) noexcept {
    switch (t) {
        case QualityTier::T1: return "T1";
        case QualityTier::T2: return "T2";
        case QualityTier::T3: return "T3";
    }
    return "T1";
}

const char* target_kind_str(WhyTargetKind k) noexcept {
    switch (k) {
        case WhyTargetKind::Entity: return "entity";
        case WhyTargetKind::Draw:   return "draw";
        case WhyTargetKind::Ui:     return "ui";
    }
    return "entity";
}

bool parse_u32_strict(const std::string& s, uint32_t& out) noexcept {
    if (s.empty()) return false;
    char* end = nullptr;
    const unsigned long long v = std::strtoull(s.c_str(), &end, 0);
    if (!end || *end != '\0' || v > 0xFFFFFFFFULL) return false;
    out = static_cast<uint32_t>(v);
    return true;
}

#if !defined(__APPLE__)
void decode_scene_packed_to_draw(const InspectCapture& cap,
                                 uint32_t packed_id,
                                 uint32_t& out_entity_id,
                                 uint32_t& out_draw_index,
                                 uint32_t& out_mesh_id) noexcept {
    out_entity_id  = 0u;
    out_draw_index = T1_INVALID_INDEX;
    out_mesh_id    = T1_INVALID_INDEX;
    const UnpackedInspectId uid = unpack_inspect_id(packed_id);
    if (!uid.valid || uid.is_ui_pass) return;
    out_draw_index = uid.draw_index;
    if (uid.draw_index < cap.draw_table_3d.size()) {
        const auto& rec = cap.draw_table_3d[uid.draw_index];
        out_entity_id   = (rec.entity_id != 0u) ? rec.entity_id : rec.object_id;
        out_mesh_id     = rec.mesh_id;
    }
}

void append_occ_list(const InspectCapture& cap,
                     const WhyProbeResultGpu& gpu,
                     std::vector<WhyOccluderEntry>& out_occ) {
    struct RawOcc {
        uint32_t packed_id = 0u;
        uint32_t frags     = 0u;
        uint64_t gap_mm    = 0u;
    };
    std::vector<RawOcc> raw;
    raw.reserve(kWhyProbeOccSlots);
    uint64_t total_occ_frags = 0u;
    for (uint32_t i = 0u; i < kWhyProbeOccSlots; ++i) {
        const auto& slot = gpu.occ[i];
        if (slot.scene_packed_id == 0u || slot.occluded_frags == 0u) continue;
        const uint64_t mm = (static_cast<uint64_t>(slot.gap_mm_sum_hi) << 32) |
                            static_cast<uint64_t>(slot.gap_mm_sum_lo);
        raw.push_back(RawOcc{slot.scene_packed_id, slot.occluded_frags, mm});
        total_occ_frags += slot.occluded_frags;
    }
    if (raw.empty()) return;

    // 100% deterministic sort independent of GPU warp scheduling order
    std::sort(raw.begin(), raw.end(), [](const RawOcc& a, const RawOcc& b) {
        if (a.frags != b.frags) return a.frags > b.frags;
        return a.packed_id < b.packed_id;
    });

    const double denom = static_cast<double>(std::max<uint64_t>(1u, gpu.depth_failed_frags > 0u ? gpu.depth_failed_frags : total_occ_frags));
    const size_t keep = std::min<size_t>(4u, raw.size());
    out_occ.clear();
    out_occ.reserve(keep);
    for (size_t i = 0u; i < keep; ++i) {
        WhyOccluderEntry e{};
        decode_scene_packed_to_draw(cap, raw[i].packed_id, e.entity_id, e.draw_index, e.mesh_id);
        e.occluded_frags   = raw[i].frags;
        e.share            = static_cast<double>(raw[i].frags) / denom;
        e.mean_depth_gap_m = (static_cast<double>(raw[i].gap_mm) / 1000.0) / static_cast<double>(raw[i].frags);
        out_occ.push_back(e);
    }
}

void collect_hiz_projected_occluders(const InspectCapture& cap,
                                     const SubmissionAuditLog& audit,
                                     const SubmissionAuditEntry3D& entry,
                                     std::vector<WhyOccluderEntry>& out_occ,
                                     uint32_t out_bbox[4]) {
    out_occ.clear();
    out_bbox[0] = out_bbox[1] = out_bbox[2] = out_bbox[3] = 0u;
    if (cap.width == 0u || cap.height == 0u || cap.scene_packed_id.size() < static_cast<size_t>(cap.width) * cap.height) {
        return;
    }

    const float cx = entry.world_bound_center[0];
    const float cy = entry.world_bound_center[1];
    const float cz = entry.world_bound_center[2];
    const float r  = std::max(entry.world_bound_radius, 0.05f);

    float min_nx =  1e9f, max_nx = -1e9f;
    float min_ny =  1e9f, max_ny = -1e9f;
    bool any_in_front = false;

    const float* vp = audit.view_proj;
    for (int dx = -1; dx <= 1; dx += 2) {
        for (int dy = -1; dy <= 1; dy += 2) {
            for (int dz = -1; dz <= 1; dz += 2) {
                const float wx = cx + static_cast<float>(dx) * r;
                const float wy = cy + static_cast<float>(dy) * r;
                const float wz = cz + static_cast<float>(dz) * r;
                const float clip_x = vp[0] * wx + vp[4] * wy + vp[8]  * wz + vp[12];
                const float clip_y = vp[1] * wx + vp[5] * wy + vp[9]  * wz + vp[13];
                const float clip_w = vp[3] * wx + vp[7] * wy + vp[11] * wz + vp[15];
                if (clip_w <= 1e-4f) continue;
                any_in_front = true;
                const float nx = clip_x / clip_w;
                const float ny = clip_y / clip_w;
                min_nx = std::min(min_nx, nx);
                max_nx = std::max(max_nx, nx);
                min_ny = std::min(min_ny, ny);
                max_ny = std::max(max_ny, ny);
            }
        }
    }
    if (!any_in_front) return;

    const float u0 = std::clamp(min_nx * 0.5f + 0.5f, 0.0f, 1.0f);
    const float u1 = std::clamp(max_nx * 0.5f + 0.5f, 0.0f, 1.0f);
    const float v0 = std::clamp(min_ny * 0.5f + 0.5f, 0.0f, 1.0f);
    const float v1 = std::clamp(max_ny * 0.5f + 0.5f, 0.0f, 1.0f);
    const uint32_t x0 = std::min(cap.width  - 1u, static_cast<uint32_t>(u0 * static_cast<float>(cap.width)));
    const uint32_t x1 = std::min(cap.width  - 1u, static_cast<uint32_t>(u1 * static_cast<float>(cap.width)));
    const uint32_t y0 = std::min(cap.height - 1u, static_cast<uint32_t>(v0 * static_cast<float>(cap.height)));
    const uint32_t y1 = std::min(cap.height - 1u, static_cast<uint32_t>(v1 * static_cast<float>(cap.height)));
    if (x1 < x0 || y1 < y0) return;

    out_bbox[0] = x0;
    out_bbox[1] = y0;
    out_bbox[2] = x1 - x0 + 1u;
    out_bbox[3] = y1 - y0 + 1u;

    struct CountAcc {
        uint32_t packed_id = 0u;
        uint32_t count     = 0u;
        double   gap_sum   = 0.0;
    };
    std::vector<CountAcc> accs;

    const double target_dist = std::sqrt(
        static_cast<double>(cx - audit.cam_pos[0]) * (cx - audit.cam_pos[0]) +
        static_cast<double>(cy - audit.cam_pos[1]) * (cy - audit.cam_pos[1]) +
        static_cast<double>(cz - audit.cam_pos[2]) * (cz - audit.cam_pos[2]));

    const uint32_t step_x = std::max(1u, (x1 - x0 + 1u) / 64u);
    const uint32_t step_y = std::max(1u, (y1 - y0 + 1u) / 64u);
    uint64_t total_hits = 0u;
    for (uint32_t y = y0; y <= y1; y += step_y) {
        for (uint32_t x = x0; x <= x1; x += step_x) {
            const size_t idx = static_cast<size_t>(y) * cap.width + x;
            const uint32_t pk = cap.scene_packed_id[idx];
            const UnpackedInspectId uid = unpack_inspect_id(pk);
            if (!uid.valid || uid.is_ui_pass) continue;
            const uint32_t d_idx = uid.draw_index;
            if (d_idx == entry.accepted_draw_index) continue;

            double gap_m = 0.0;
            if (idx < cap.depth_revz.size()) {
                const float sd = cap.depth_revz[idx];
                if (sd > 1e-6f) {
                    const float u = (static_cast<float>(x) + 0.5f) / static_cast<float>(cap.width);
                    const float v = (static_cast<float>(y) + 0.5f) / static_cast<float>(cap.height);
                    const float nx = u * 2.0f - 1.0f;
                    const float ny = v * 2.0f - 1.0f;
                    const float* ivp = cap.inv_view_proj;
                    const float wx = ivp[0] * nx + ivp[4] * ny + ivp[8]  * sd + ivp[12];
                    const float wy = ivp[1] * nx + ivp[5] * ny + ivp[9]  * sd + ivp[13];
                    const float wz = ivp[2] * nx + ivp[6] * ny + ivp[10] * sd + ivp[14];
                    const float ww = ivp[3] * nx + ivp[7] * ny + ivp[11] * sd + ivp[15];
                    if (std::fabs(ww) > 1e-6f) {
                        const double ox = static_cast<double>(wx / ww) - audit.cam_pos[0];
                        const double oy = static_cast<double>(wy / ww) - audit.cam_pos[1];
                        const double oz = static_cast<double>(wz / ww) - audit.cam_pos[2];
                        const double occ_dist = std::sqrt(ox * ox + oy * oy + oz * oz);
                        gap_m = std::max(0.0, target_dist - occ_dist);
                    }
                }
            }

            ++total_hits;
            bool found = false;
            for (auto& a : accs) {
                if (a.packed_id == pk) {
                    ++a.count;
                    a.gap_sum += gap_m;
                    found = true;
                    break;
                }
            }
            if (!found) {
                accs.push_back(CountAcc{pk, 1u, gap_m});
            }
        }
    }

    if (accs.empty() || total_hits == 0u) return;
    std::sort(accs.begin(), accs.end(), [](const CountAcc& a, const CountAcc& b) {
        if (a.count != b.count) return a.count > b.count;
        return a.packed_id < b.packed_id;
    });
    const size_t keep = std::min<size_t>(4u, accs.size());
    for (size_t i = 0u; i < keep; ++i) {
        WhyOccluderEntry e{};
        decode_scene_packed_to_draw(cap, accs[i].packed_id, e.entity_id, e.draw_index, e.mesh_id);
        e.occluded_frags   = accs[i].count;
        e.share            = static_cast<double>(accs[i].count) / static_cast<double>(total_hits);
        e.mean_depth_gap_m = accs[i].gap_sum / static_cast<double>(accs[i].count);
        out_occ.push_back(e);
    }
}
#endif // !defined(__APPLE__)

} // namespace

bool parse_why_invisible_target(const std::string& spec, WhyInvisibleTarget& out_target) {
    out_target = WhyInvisibleTarget{};
    out_target.raw_spec = spec;
    if (spec.empty()) return false;

    const size_t colon = spec.find(':');
    if (colon == std::string::npos) {
        uint32_t id = 0u;
        if (!parse_u32_strict(spec, id)) return false;
        out_target.kind = WhyTargetKind::Entity;
        out_target.id   = id;
        return true;
    }

    const std::string prefix = spec.substr(0u, colon);
    const std::string rhs    = spec.substr(colon + 1u);
    uint32_t id = 0u;
    if (!parse_u32_strict(rhs, id)) return false;

    if (prefix == "entity") {
        out_target.kind = WhyTargetKind::Entity;
    } else if (prefix == "draw") {
        out_target.kind = WhyTargetKind::Draw;
    } else if (prefix == "ui") {
        out_target.kind = WhyTargetKind::Ui;
    } else {
        return false;
    }
    out_target.id = id;
    return true;
}

std::string WhyInvisibleReport::to_json(bool pretty) const {
    const char* nl = pretty ? "\n" : "";
    const char* i1 = pretty ? "  " : "";
    const char* i2 = pretty ? "    " : "";
    const char* i3 = pretty ? "      " : "";
    const char* sp = pretty ? " " : "";

    std::ostringstream oss;
    oss << "{" << nl;
    oss << i1 << "\"schema\":" << sp << "\"reify.why_missing/1\"," << nl;
    oss << i1 << "\"domain\":" << sp << "\"visual\"," << nl;
    if (!asset_binding.empty()) {
        oss << i1 << "\"asset_binding\":" << sp << "\"" << json_escape_str(asset_binding) << "\"," << nl;
    }
    oss << i1 << "\"tier\":" << sp << "\"" << tier_name_str(tier) << "\"," << nl;
    oss << i1 << "\"tick\":" << sp << tick << "," << nl;
    oss << i1 << "\"visible\":" << sp << (visible ? "true" : "false") << "," << nl;
    oss << i1 << "\"visible_pixels\":" << sp << visible_pixels << "," << nl;
    oss << i1 << "\"stage\":" << sp << "\"" << json_escape_str(stage) << "\"," << nl;
    oss << i1 << "\"reason\":" << sp << "\"" << json_escape_str(reason) << "\"," << nl;
    oss << i1 << "\"summary\":" << sp << "\"" << json_escape_str(summary) << "\"," << nl;

    oss << i1 << "\"query\":" << sp << "{" << nl;
    oss << i2 << "\"kind\":" << sp << "\"" << target_kind_str(query.kind) << "\"," << nl;
    oss << i2 << "\"id\":" << sp << query.id << "," << nl;
    oss << i2 << "\"raw_spec\":" << sp << "\"" << json_escape_str(query.raw_spec) << "\"" << nl;
    oss << i1 << "}," << nl;

    oss << i1 << "\"resolved\":" << sp << "{" << nl;
    oss << i2 << "\"entity_id\":" << sp << resolved_entity_id << "," << nl;
    if (resolved_draw_index == T1_INVALID_INDEX) {
        oss << i2 << "\"draw_index\":" << sp << "null," << nl;
    } else {
        oss << i2 << "\"draw_index\":" << sp << resolved_draw_index << "," << nl;
    }
    if (resolved_ui_index == T1_INVALID_INDEX) {
        oss << i2 << "\"ui_index\":" << sp << "null" << nl;
    } else {
        oss << i2 << "\"ui_index\":" << sp << resolved_ui_index << nl;
    }
    oss << i1 << "}," << nl;

    oss << i1 << "\"metrics\":" << sp << "{" << nl;
    oss << i2 << "\"submitted_draws\":" << sp << submitted_draws << "," << nl;
    oss << i2 << "\"entity_present_in_sim\":" << sp << (entity_present_in_sim ? "true" : "false") << "," << nl;
    oss << i2 << "\"sim_pos_m\":" << sp << "[" << fmt_f4(sim_pos_m[0]) << "," << sp << fmt_f4(sim_pos_m[1]) << "," << sp << fmt_f4(sim_pos_m[2]) << "]," << nl;
    oss << i2 << "\"submitted_index\":" << sp << submitted_index << "," << nl;
    oss << i2 << "\"max_instances\":" << sp << max_instances << "," << nl;
    if (mesh_id == T1_INVALID_INDEX) oss << i2 << "\"mesh_id\":" << sp << "null," << nl;
    else                             oss << i2 << "\"mesh_id\":" << sp << mesh_id << "," << nl;
    oss << i2 << "\"registered_mesh_count\":" << sp << registered_mesh_count << "," << nl;
    oss << i2 << "\"mesh_index_count\":" << sp << mesh_index_count << "," << nl;
    if (material_id == T1_INVALID_INDEX) oss << i2 << "\"material_id\":" << sp << "null," << nl;
    else                                 oss << i2 << "\"material_id\":" << sp << material_id << "," << nl;
    oss << i2 << "\"registered_material_count\":" << sp << registered_material_count << "," << nl;
    oss << i2 << "\"det_3x3\":" << sp << fmt_f6(det_3x3) << "," << nl;
    oss << i2 << "\"axis_scales\":" << sp << "[" << fmt_f4(axis_scales[0]) << "," << sp << fmt_f4(axis_scales[1]) << "," << sp << fmt_f4(axis_scales[2]) << "]," << nl;
    oss << i2 << "\"has_nan_inf\":" << sp << (has_nan_inf ? "true" : "false") << "," << nl;
    oss << i2 << "\"effective_alpha\":" << sp << fmt_f4(effective_alpha) << "," << nl;
    oss << i2 << "\"alpha_cutoff\":" << sp << fmt_f4(alpha_cutoff) << "," << nl;
    if (skin_pose_offset == T1_INVALID_INDEX) oss << i2 << "\"skin_pose_offset\":" << sp << "null," << nl;
    else                                      oss << i2 << "\"skin_pose_offset\":" << sp << skin_pose_offset << "," << nl;
    oss << i2 << "\"bone_count\":" << sp << bone_count << "," << nl;
    oss << i2 << "\"submitted_bones\":" << sp << submitted_bones << "," << nl;
    oss << i2 << "\"meshlet_count\":" << sp << meshlet_count << "," << nl;
    oss << i2 << "\"meshlet_budget_used\":" << sp << meshlet_budget_used << "," << nl;
    oss << i2 << "\"max_global_meshlets\":" << sp << max_global_meshlets << "," << nl;
    oss << i2 << "\"in_frustum\":" << sp << (in_frustum ? "true" : "false") << "," << nl;
    oss << i2 << "\"failed_frustum_planes\":" << sp << "[";
    for (size_t i = 0u; i < failed_frustum_planes.size(); ++i) {
        if (i > 0u) oss << "," << sp;
        oss << "\"" << json_escape_str(failed_frustum_planes[i]) << "\"";
    }
    oss << "]," << nl;
    oss << i2 << "\"signed_distance_m\":" << sp << fmt_f4(signed_distance_m) << "," << nl;
    oss << i2 << "\"angle_from_cam_fwd_deg\":" << sp << fmt_f3(angle_from_cam_fwd_deg) << "," << nl;
    oss << i2 << "\"world_pos_m\":" << sp << "[" << fmt_f4(world_pos_m[0]) << "," << sp << fmt_f4(world_pos_m[1]) << "," << sp << fmt_f4(world_pos_m[2]) << "]," << nl;
    oss << i2 << "\"cam_pos_m\":" << sp << "[" << fmt_f4(cam_pos_m[0]) << "," << sp << fmt_f4(cam_pos_m[1]) << "," << sp << fmt_f4(cam_pos_m[2]) << "]," << nl;
    oss << i2 << "\"is_ui_target\":" << sp << (is_ui_target ? "true" : "false") << "," << nl;
    oss << i2 << "\"rect_px\":" << sp << "[" << fmt_f3(rect_px[0]) << "," << sp << fmt_f3(rect_px[1]) << "," << sp << fmt_f3(rect_px[2]) << "," << sp << fmt_f3(rect_px[3]) << "]," << nl;
    oss << i2 << "\"clip_rect_px\":" << sp << "[" << fmt_f3(clip_rect_px[0]) << "," << sp << fmt_f3(clip_rect_px[1]) << "," << sp << fmt_f3(clip_rect_px[2]) << "," << sp << fmt_f3(clip_rect_px[3]) << "]," << nl;
    oss << i2 << "\"viewport_px\":" << sp << "[" << viewport_px[0] << "," << sp << viewport_px[1] << "]," << nl;
    oss << i2 << "\"fill_rgba8\":" << sp << fill_rgba8 << "," << nl;
    oss << i2 << "\"border_rgba8\":" << sp << border_rgba8 << "," << nl;
    oss << i2 << "\"image_id\":" << sp << image_id << "," << nl;
    oss << i2 << "\"max_ui_textures\":" << sp << max_ui_textures << "," << nl;
    oss << i2 << "\"ui_slot_uploaded\":" << sp << (ui_slot_uploaded ? "true" : "false") << "," << nl;
    oss << i2 << "\"max_ui_cmds\":" << sp << max_ui_cmds << "," << nl;
    oss << i2 << "\"gpu_probe_executed\":" << sp << (gpu_probe_executed ? "true" : "false") << "," << nl;
    oss << i2 << "\"projected_bbox_px\":" << sp << "[" << projected_bbox_px[0] << "," << sp << projected_bbox_px[1] << "," << sp << projected_bbox_px[2] << "," << sp << projected_bbox_px[3] << "]," << nl;
    oss << i2 << "\"rasterized_frags\":" << sp << rasterized_frags << "," << nl;
    oss << i2 << "\"front_facing_frags\":" << sp << front_facing_frags << "," << nl;
    oss << i2 << "\"back_facing_frags\":" << sp << back_facing_frags << "," << nl;
    oss << i2 << "\"alpha_discarded_frags\":" << sp << alpha_discarded_frags << "," << nl;
    oss << i2 << "\"surviving_alpha_frags\":" << sp << surviving_alpha_frags << "," << nl;
    oss << i2 << "\"depth_passed_frags\":" << sp << depth_passed_frags << "," << nl;
    oss << i2 << "\"depth_failed_frags\":" << sp << depth_failed_frags << "," << nl;
    oss << i2 << "\"occluded_ratio\":" << sp << fmt_f4(occluded_ratio) << "," << nl;
    oss << i2 << "\"t2_cull_flags\":" << sp << "[";
    for (size_t i = 0u; i < t2_cull_flags.size(); ++i) {
        if (i > 0u) oss << "," << sp;
        oss << "\"" << json_escape_str(t2_cull_flags[i]) << "\"";
    }
    oss << "]" << nl;
    oss << i1 << "}," << nl;

    oss << i1 << "\"occluders\":" << sp << "[";
    if (!occluders.empty()) oss << nl;
    for (size_t i = 0u; i < occluders.size(); ++i) {
        const auto& oc = occluders[i];
        oss << i2 << "{" << nl;
        oss << i3 << "\"occluder_entity_id\":" << sp << oc.entity_id << "," << nl;
        oss << i3 << "\"entity_id\":" << sp << oc.entity_id << "," << nl;
        oss << i3 << "\"draw_index\":" << sp << oc.draw_index << "," << nl;
        if (oc.mesh_id == T1_INVALID_INDEX) oss << i3 << "\"mesh_id\":" << sp << "null," << nl;
        else                                oss << i3 << "\"mesh_id\":" << sp << oc.mesh_id << "," << nl;
        oss << i3 << "\"occluded_frags\":" << sp << oc.occluded_frags << "," << nl;
        oss << i3 << "\"share\":" << sp << fmt_f4(oc.share) << "," << nl;
        oss << i3 << "\"mean_depth_gap_m\":" << sp << fmt_f4(oc.mean_depth_gap_m) << nl;
        oss << i2 << "}" << ((i + 1u < occluders.size()) ? "," : "") << nl;
    }
    oss << (occluders.empty() ? "" : i1) << "]" << nl;
    oss << "}";
    return oss.str();
}

#if !defined(__APPLE__)
bool T1Renderer::run_why_invisible_probe(
    const std::vector<uint32_t>& draw_indices,
    std::vector<WhyProbeResultGpu>& out_results) {
    out_results.clear();
    if (!initialized_ || !inspect_ready_ || !dev_ ||
        pipe_why_probe_ == VK_NULL_HANDLE || rp_why_probe_ == VK_NULL_HANDLE ||
        fb_why_probe_ == VK_NULL_HANDLE || !buf_why_probe_) {
        return false;
    }
    if (draw_indices.empty()) return true;

    const auto& audit_entries = last_audit_log_.entries_3d;
    auto resolve_mesh_id = [&](uint32_t draw_idx) -> uint32_t {
        for (const auto& e : audit_entries) {
            if (e.accepted_draw_index == draw_idx) return e.mesh_id;
        }
        if (draw_idx < scratch_draw_table_3d_.size()) return scratch_draw_table_3d_[draw_idx].mesh_id;
        if (draw_idx < soa_draw_table_3d_.size())     return soa_draw_table_3d_[draw_idx].mesh_id;
        return T1_INVALID_INDEX;
    };

    out_results.resize(draw_indices.size());
    const uint32_t ring_s = (last_ring_s_ < ds_raster_.size()) ? last_ring_s_ : 0u;
    auto* mapped_probes = static_cast<WhyProbeResultGpu*>(dev_->get_buffer(buf_why_probe_).mapped);
    if (!mapped_probes) return false;

    VkBuffer vbo_h = dev_->get_buffer(unified_vbo_).buf;
    VkBuffer ibo_h = dev_->get_buffer(unified_ibo_).buf;
    VkDeviceSize zero_off = 0;

    for (size_t base = 0u; base < draw_indices.size(); base += kMaxWhyInvisibleProbes) {
        const uint32_t batch_n = static_cast<uint32_t>(
            std::min<size_t>(kMaxWhyInvisibleProbes, draw_indices.size() - base));

        for (uint32_t s = 0u; s < batch_n; ++s) {
            WhyProbeResultGpu init_slot{};
            init_slot.bbox_min_x = 0xFFFFFFFFu;
            init_slot.bbox_min_y = 0xFFFFFFFFu;
            mapped_probes[s] = init_slot;
        }

        VkCommandBuffer cmd = dev_->begin_setup_cmd();

        if (!probe_targets_in_shader_read_) {
            T1VulkanDevice::cmd_transition_image(
                cmd, dev_->get_texture(rt_depth_).img,
                VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, VK_IMAGE_LAYOUT_DEPTH_STENCIL_READ_ONLY_OPTIMAL,
                VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT,
                VK_ACCESS_TRANSFER_READ_BIT, VK_ACCESS_SHADER_READ_BIT,
                VK_IMAGE_ASPECT_DEPTH_BIT);
            T1VulkanDevice::cmd_transition_image(
                cmd, dev_->get_texture(rt_inspect_packed_id_).img,
                VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
                VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT,
                VK_ACCESS_TRANSFER_READ_BIT, VK_ACCESS_SHADER_READ_BIT,
                VK_IMAGE_ASPECT_COLOR_BIT);
            probe_targets_in_shader_read_ = true;
        }

        T1VulkanDevice::cmd_buffer_barrier(
            cmd, dev_->get_buffer(buf_why_probe_).buf,
            VK_PIPELINE_STAGE_HOST_BIT, VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT,
            VK_ACCESS_HOST_WRITE_BIT, VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT);

        VkRenderPassBeginInfo rpbi{};
        rpbi.sType             = VK_STRUCTURE_TYPE_RENDER_PASS_BEGIN_INFO;
        rpbi.renderPass        = rp_why_probe_;
        rpbi.framebuffer       = fb_why_probe_;
        rpbi.renderArea.extent = {cfg_.width, cfg_.height};
        vkCmdBeginRenderPass(cmd, &rpbi, VK_SUBPASS_CONTENTS_INLINE);

        vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, pipe_why_probe_);
        VkDescriptorSet sets[2] = {ds_raster_[ring_s], ds_why_probe_};
        vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, pl_why_probe_, 0, 2, sets, 0, nullptr);
        vkCmdBindVertexBuffers(cmd, 0, 1, &vbo_h, &zero_off);
        vkCmdBindIndexBuffer(cmd, ibo_h, 0, VK_INDEX_TYPE_UINT32);

        for (uint32_t s = 0u; s < batch_n; ++s) {
            const uint32_t d_idx   = draw_indices[base + s];
            const uint32_t mesh_id = resolve_mesh_id(d_idx);
            if (mesh_id >= meshes_.size()) continue;
            const auto& mesh = meshes_[mesh_id];
            if (mesh.index_count == 0u) continue;

            const uint32_t pc[2] = {d_idx, s};
            vkCmdPushConstants(cmd, pl_why_probe_,
                               VK_SHADER_STAGE_VERTEX_BIT | VK_SHADER_STAGE_FRAGMENT_BIT,
                               0, sizeof(pc), pc);
            vkCmdDrawIndexed(cmd, mesh.index_count, 1u, mesh.index_offset,
                             static_cast<int32_t>(mesh.vertex_offset), 0u);
        }

        vkCmdEndRenderPass(cmd);

        T1VulkanDevice::cmd_buffer_barrier(
            cmd, dev_->get_buffer(buf_why_probe_).buf,
            VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT, VK_PIPELINE_STAGE_HOST_BIT,
            VK_ACCESS_SHADER_WRITE_BIT, VK_ACCESS_HOST_READ_BIT);

        dev_->end_setup_cmd(cmd);

        for (uint32_t s = 0u; s < batch_n; ++s) {
            out_results[base + s] = mapped_probes[s];
        }
    }
    return true;
}

WhyInvisibleReport T1Renderer::query_why_invisible(
    const InspectCapture& capture,
    const WhyInvisibleTarget& target,
    uint64_t tick,
    const std::vector<WhySimEntitySnapshot>& sim_entities) {

    WhyInvisibleReport rep{};
    rep.tier                   = capture.active_tier;
    rep.tick                   = tick;
    rep.query                  = target;
    rep.max_instances          = last_audit_log_.max_instances;
    rep.max_ui_cmds            = last_audit_log_.max_ui_cmds;
    rep.max_global_meshlets    = last_audit_log_.max_global_meshlets;
    rep.registered_mesh_count  = last_audit_log_.registered_mesh_count;
    rep.registered_material_count = last_audit_log_.registered_material_count;
    rep.submitted_bones        = last_audit_log_.submitted_bones;
    rep.viewport_px[0]         = last_audit_log_.output_width  ? last_audit_log_.output_width  : capture.output_width;
    rep.viewport_px[1]         = last_audit_log_.output_height ? last_audit_log_.output_height : capture.output_height;
    std::memcpy(rep.cam_pos_m, last_audit_log_.cam_pos, sizeof(float) * 3);
    std::memcpy(rep.cam_fwd,   last_audit_log_.cam_fwd, sizeof(float) * 3);

    auto populate_sim_entity = [&](uint32_t eid) {
        if (eid == 0u) return;
        for (const auto& se : sim_entities) {
            if (se.entity_id == eid) {
                rep.entity_present_in_sim = true;
                rep.sim_pos_m[0] = se.pos[0];
                rep.sim_pos_m[1] = se.pos[1];
                rep.sim_pos_m[2] = se.pos[2];
                return;
            }
        }
    };

    auto diagnose_ui_entry = [&](const SubmissionAuditEntry2D& u) -> WhyInvisibleReport {
        rep.is_ui_target       = true;
        rep.submitted_draws    = 1u;
        rep.submitted_index    = u.submitted_index;
        rep.resolved_entity_id = u.entity_id;
        populate_sim_entity(u.entity_id != 0u ? u.entity_id
                                              : (target.kind == WhyTargetKind::Entity ? target.id : 0u));
        rep.resolved_ui_index  = u.accepted_ui_index;
        rep.image_id           = u.texture_id;
        rep.ui_slot_uploaded   = u.slot_uploaded;
        rep.fill_rgba8         = u.fill_rgba8;
        rep.border_rgba8       = u.border_rgba8;
        rep.viewport_px[0]     = u.viewport_px[0];
        rep.viewport_px[1]     = u.viewport_px[1];
        std::memcpy(rep.rect_px,      u.rect_px,      sizeof(float) * 4);
        std::memcpy(rep.clip_rect_px, u.clip_rect_px, sizeof(float) * 4);

        if (!u.drop_reason.empty()) {
            rep.visible = false;
            rep.stage   = u.drop_stage;
            rep.reason  = u.drop_reason;
            rep.summary = "2D UI command dropped at submission (" + u.drop_reason + ").";
            return rep;
        }

        const uint32_t want_ui_packed = 0x80000000u | ((u.accepted_ui_index + 1u) & 0x7FFFFFFFu);
        uint32_t vis_px = 0u;
        for (uint32_t pk : capture.ui_packed_id) {
            if (pk == want_ui_packed) ++vis_px;
        }
        rep.visible_pixels = vis_px;
        if (vis_px > 0u) {
            rep.visible = true;
            rep.stage   = "UI_OVERLAY";
            rep.reason  = "VISIBLE";
            rep.summary = "2D UI command is visible on screen.";
            return rep;
        }

        if ((u.kind == T1_UI_CMD_IMAGE || u.kind == T1_UI_CMD_TEXT_GLYPH) &&
            (u.texture_id >= T1_MAX_UI_TEXTURES || !u.slot_uploaded)) {
            rep.stage   = "UI_OVERLAY";
            rep.reason  = "UI_TEXTURE_SLOT_OOB";
            rep.summary = "2D UI image/text references an out-of-range or unuploaded UI texture slot.";
            return rep;
        }

        const uint32_t fill_a   = (u.fill_rgba8   >> 24) & 0xFFu;
        const uint32_t border_a = (u.border_rgba8 >> 24) & 0xFFu;
        if (fill_a == 0u && (u.border_width_px <= 0.0f || border_a == 0u)) {
            rep.stage   = "UI_OVERLAY";
            rep.reason  = "UI_ALPHA_ZERO";
            rep.summary = "2D UI element fill and border alpha are both 0.";
            return rep;
        }

        const float rx0 = u.rect_px[0];
        const float ry0 = u.rect_px[1];
        const float rx1 = u.rect_px[0] + u.rect_px[2];
        const float ry1 = u.rect_px[1] + u.rect_px[3];
        const float cx0 = u.clip_rect_px[0];
        const float cy0 = u.clip_rect_px[1];
        const float cx1 = u.clip_rect_px[0] + u.clip_rect_px[2];
        const float cy1 = u.clip_rect_px[1] + u.clip_rect_px[3];
        const float vw  = static_cast<float>(u.viewport_px[0]);
        const float vh  = static_cast<float>(u.viewport_px[1]);

        const float ix0 = std::max({0.0f, rx0, cx0});
        const float iy0 = std::max({0.0f, ry0, cy0});
        const float ix1 = std::min({vw,   rx1, cx1});
        const float iy1 = std::min({vh,   ry1, cy1});
        if (u.rect_px[2] <= 0.0f || u.rect_px[3] <= 0.0f || ix1 <= ix0 || iy1 <= iy0) {
            rep.stage   = "UI_OVERLAY";
            rep.reason  = "UI_CLIPPED_OR_OUT_OF_VIEWPORT";
            rep.summary = "2D UI rectangle has non-positive area, lies outside viewport, or is fully clipped.";
            return rep;
        }

        // Check if covered by a later 2D UI element
        if (capture.output_width > 0u && capture.output_height > 0u &&
            capture.ui_packed_id.size() >= static_cast<size_t>(capture.output_width) * capture.output_height) {
            const uint32_t bx0 = std::min(capture.output_width  - 1u, static_cast<uint32_t>(std::floor(ix0)));
            const uint32_t by0 = std::min(capture.output_height - 1u, static_cast<uint32_t>(std::floor(iy0)));
            const uint32_t bx1 = std::min(capture.output_width  - 1u, static_cast<uint32_t>(std::ceil(ix1) - 1.0f));
            const uint32_t by1 = std::min(capture.output_height - 1u, static_cast<uint32_t>(std::ceil(iy1) - 1.0f));
            rep.projected_bbox_px[0] = bx0;
            rep.projected_bbox_px[1] = by0;
            rep.projected_bbox_px[2] = (bx1 >= bx0) ? (bx1 - bx0 + 1u) : 0u;
            rep.projected_bbox_px[3] = (by1 >= by0) ? (by1 - by0 + 1u) : 0u;

            struct UiOcc { uint32_t ui_idx = 0u; uint32_t frags = 0u; };
            std::vector<UiOcc> occs;
            uint64_t total_cov = 0u;
            for (uint32_t y = by0; y <= by1; ++y) {
                for (uint32_t x = bx0; x <= bx1; ++x) {
                    const uint32_t pk = capture.ui_packed_id[static_cast<size_t>(y) * capture.output_width + x];
                    const UnpackedInspectId uip = unpack_inspect_id(pk);
                    if (!uip.valid || !uip.is_ui_pass) continue;
                    const uint32_t uidx = uip.draw_index;
                    if (uidx == u.accepted_ui_index) continue;
                    ++total_cov;
                    bool found = false;
                    for (auto& o : occs) {
                        if (o.ui_idx == uidx) { ++o.frags; found = true; break; }
                    }
                    if (!found) occs.push_back(UiOcc{uidx, 1u});
                }
            }
            if (!occs.empty() && total_cov > 0u) {
                std::sort(occs.begin(), occs.end(), [](const UiOcc& a, const UiOcc& b) {
                    if (a.frags != b.frags) return a.frags > b.frags;
                    return a.ui_idx < b.ui_idx;
                });
                const size_t keep = std::min<size_t>(4u, occs.size());
                for (size_t i = 0u; i < keep; ++i) {
                    WhyOccluderEntry oe{};
                    oe.draw_index     = occs[i].ui_idx;
                    oe.mesh_id        = T1_INVALID_INDEX;
                    oe.occluded_frags = occs[i].frags;
                    oe.share          = static_cast<double>(occs[i].frags) / static_cast<double>(total_cov);
                    if (occs[i].ui_idx < capture.draw_table_ui.size()) {
                        oe.entity_id = capture.draw_table_ui[occs[i].ui_idx].entity_id;
                    }
                    rep.occluders.push_back(oe);
                }
                rep.stage   = "UI_OVERLAY";
                rep.reason  = "UI_OCCLUDED_BY_UI";
                rep.summary = "2D UI element was fully covered by a higher-order UI element.";
                return rep;
            }
        }

        rep.stage   = "UI_OVERLAY";
        rep.reason  = "UI_CLIPPED_OR_OUT_OF_VIEWPORT";
        rep.summary = "2D UI element produced zero visible pixels (subpixel or clipped).";
        return rep;
    };

    // 1. Direct UI target lookup
    if (target.kind == WhyTargetKind::Ui) {
        const SubmissionAuditEntry2D* matched_ui = nullptr;
        for (const auto& u : last_audit_log_.entries_2d) {
            if (u.accepted_ui_index == target.id) { matched_ui = &u; break; }
        }
        if (!matched_ui) {
            for (const auto& u : last_audit_log_.entries_2d) {
                if (u.submitted_index == target.id) { matched_ui = &u; break; }
            }
        }
        if (!matched_ui) {
            rep.is_ui_target = true;
            rep.stage        = "SUBMISSION";
            rep.reason       = "NOT_SUBMITTED";
            rep.summary      = "Queried 2D UI command index was not submitted in this frame.";
            return rep;
        }
        return diagnose_ui_entry(*matched_ui);
    }

    // 2. 3D Target lookup (entity:<id> or draw:<idx>)
    std::vector<const SubmissionAuditEntry3D*> matches_3d;
    for (const auto& e : last_audit_log_.entries_3d) {
        if (target.kind == WhyTargetKind::Draw) {
            if (e.accepted_draw_index == target.id) {
                matches_3d.push_back(&e);
            }
        } else {
            if (e.entity_id == target.id || e.object_id == target.id) {
                matches_3d.push_back(&e);
            }
        }
    }
    if (matches_3d.empty() && target.kind == WhyTargetKind::Draw) {
        for (const auto& e : last_audit_log_.entries_3d) {
            if (e.submitted_index == target.id) {
                matches_3d.push_back(&e);
                break;
            }
        }
    }

    // Entity fallback to 2D UI elements if no 3D draw matches
    if (matches_3d.empty() && target.kind == WhyTargetKind::Entity) {
        for (const auto& u : last_audit_log_.entries_2d) {
            if (u.entity_id == target.id) {
                return diagnose_ui_entry(u);
            }
        }
    }

    if (matches_3d.empty()) {
        rep.submitted_draws    = 0u;
        rep.resolved_entity_id = (target.kind == WhyTargetKind::Entity) ? target.id : 0u;
        populate_sim_entity(rep.resolved_entity_id);
        rep.stage   = "SUBMISSION";
        rep.reason  = "NOT_SUBMITTED";
        rep.summary = rep.entity_present_in_sim
            ? "Entity exists in simulation state but submitted 0 draws in build_frame()."
            : "Target was not submitted as any 3D draw or 2D UI command in this frame.";
        return rep;
    }

    rep.submitted_draws = static_cast<uint32_t>(matches_3d.size());
    const SubmissionAuditEntry3D& e = *matches_3d[0];
    rep.resolved_entity_id   = e.entity_id;
    populate_sim_entity(e.entity_id != 0u ? e.entity_id
                                          : (target.kind == WhyTargetKind::Entity ? target.id : 0u));
    rep.resolved_draw_index  = e.accepted_draw_index;
    rep.submitted_index      = e.submitted_index;
    rep.mesh_id              = e.mesh_id;
    rep.mesh_index_count     = e.mesh_index_count;
    rep.material_id          = (e.resolved_material_id != T1_INVALID_INDEX) ? e.resolved_material_id : e.material_id;
    rep.mat_flags            = e.mat_flags;
    rep.det_3x3              = e.det_3x3;
    rep.has_nan_inf          = e.has_nan_inf;
    rep.effective_alpha      = e.effective_alpha;
    rep.alpha_cutoff         = e.alpha_cutoff;
    rep.skin_pose_offset     = e.skin_pose_offset;
    rep.bone_count           = e.bone_count;
    rep.meshlet_count        = e.meshlet_count;
    rep.meshlet_budget_used  = e.meshlet_budget_used;
    std::memcpy(rep.axis_scales, e.axis_scales, sizeof(float) * 3);
    std::memcpy(rep.world_pos_m, e.world_pos,   sizeof(float) * 3);

    // Count visible pixels across all matched accepted draws (opaque + T3 translucent)
    uint32_t total_vis_opaque = 0u;
    uint32_t total_vis_trans  = 0u;
    for (const auto* m : matches_3d) {
        if (m->accepted_draw_index == T1_INVALID_INDEX) continue;
        const uint32_t want_pk = (m->accepted_draw_index + 1u) & kInspectDrawIndexMask;
        for (uint32_t pk : capture.scene_packed_id) {
            if (pk == want_pk) ++total_vis_opaque;
        }
        for (uint32_t tpk : capture.trans_packed_id) {
            if (tpk == want_pk) ++total_vis_trans;
        }
    }
    rep.visible_pixels = total_vis_opaque + total_vis_trans;
    if (rep.visible_pixels > 0u) {
        rep.visible = true;
        rep.stage   = (total_vis_opaque == 0u && total_vis_trans > 0u) ? "T3_TRANSLUCENT" : "RASTER";
        rep.reason  = (total_vis_opaque == 0u && total_vis_trans > 0u) ? "VISIBLE_TRANSLUCENT" : "VISIBLE";
        rep.summary = "Target is visible on screen.";
        return rep;
    }

    // Stage A — CPU submission drops & degenerate state checks
    if (!e.drop_reason.empty()) {
        rep.stage   = e.drop_stage;
        rep.reason  = e.drop_reason;
        rep.summary = "Draw was rejected during Stage-A CPU submission audit (" + e.drop_reason + ").";
        return rep;
    }
    if (e.has_nan_inf || e.zero_or_degenerate_xform) {
        rep.stage   = "SUBMISSION";
        rep.reason  = "NON_FINITE_OR_ZERO_TRANSFORM";
        rep.summary = "Draw transform contains NaN/Inf or has zero/degenerate 3x3 scale.";
        return rep;
    }
    if (e.material_alpha_zero) {
        rep.stage   = "SUBMISSION";
        rep.reason  = "MATERIAL_ALPHA_ZERO";
        rep.summary = "Material effective alpha is zero or permanently below alpha cutoff.";
        return rep;
    }
    if (e.is_skinned && (e.skin_pose_offset == T1_INVALID_INDEX ||
                         static_cast<uint64_t>(e.skin_pose_offset) + static_cast<uint64_t>(e.bone_count) > e.submitted_bones)) {
        rep.stage   = "SUBMISSION";
        rep.reason  = "SKIN_POSE_MISSING_OR_OOB";
        rep.summary = "Skinned draw is missing a valid bone pose palette or skin_pose_offset is out of bounds.";
        return rep;
    }

    // Stage A — 6-Plane Vulkan Y-down Reversed-Z Frustum Audit
    // For skinned actors, recompute world bounds from the actual GPU-deformed vertices so
    // off-screen translations applied via `ae_rig_pose_v1` are classified as OUT_OF_FRUSTUM.
    static constexpr const char* kPlaneNames[6] = {"LEFT", "RIGHT", "TOP", "BOTTOM", "FAR", "NEAR"};
    float cx = e.world_bound_center[0];
    float cy = e.world_bound_center[1];
    float cz = e.world_bound_center[2];
    float r  = e.world_bound_radius;
    if (e.is_skinned && e.mesh_id < meshes_.size()) {
        std::vector<ReifyVertex> deformed;
        if (readback_skinned_vertices(e.mesh_id, deformed) && !deformed.empty()) {
            const float* m = e.model_mat;
            float mn[3] = { 1e30f,  1e30f,  1e30f};
            float mx[3] = {-1e30f, -1e30f, -1e30f};
            bool any_fin = false;
            for (const auto& v : deformed) {
                const float wx = m[0] * v.pos[0] + m[4] * v.pos[1] + m[8]  * v.pos[2] + m[12];
                const float wy = m[1] * v.pos[0] + m[5] * v.pos[1] + m[9]  * v.pos[2] + m[13];
                const float wz = m[2] * v.pos[0] + m[6] * v.pos[1] + m[10] * v.pos[2] + m[14];
                if (!std::isfinite(wx) || !std::isfinite(wy) || !std::isfinite(wz)) continue;
                any_fin = true;
                mn[0] = std::min(mn[0], wx); mx[0] = std::max(mx[0], wx);
                mn[1] = std::min(mn[1], wy); mx[1] = std::max(mx[1], wy);
                mn[2] = std::min(mn[2], wz); mx[2] = std::max(mx[2], wz);
            }
            if (any_fin) {
                cx = 0.5f * (mn[0] + mx[0]);
                cy = 0.5f * (mn[1] + mx[1]);
                cz = 0.5f * (mn[2] + mx[2]);
                float r2 = 0.0f;
                for (const auto& v : deformed) {
                    const float wx = m[0] * v.pos[0] + m[4] * v.pos[1] + m[8]  * v.pos[2] + m[12];
                    const float wy = m[1] * v.pos[0] + m[5] * v.pos[1] + m[9]  * v.pos[2] + m[13];
                    const float wz = m[2] * v.pos[0] + m[6] * v.pos[1] + m[10] * v.pos[2] + m[14];
                    if (!std::isfinite(wx) || !std::isfinite(wy) || !std::isfinite(wz)) continue;
                    const float dx = wx - cx, dy = wy - cy, dz = wz - cz;
                    r2 = std::max(r2, dx * dx + dy * dy + dz * dz);
                }
                r = std::max(std::sqrt(r2), 0.05f);
                rep.world_pos_m[0] = cx;
                rep.world_pos_m[1] = cy;
                rep.world_pos_m[2] = cz;
            }
        }
    }

    float worst_signed = 0.0f;
    for (int p = 0; p < 6; ++p) {
        const float* pl = last_audit_log_.frustum_planes[p];
        const float dist = pl[0] * cx + pl[1] * cy + pl[2] * cz + pl[3];
        if (dist < -r) {
            rep.failed_frustum_planes.emplace_back(kPlaneNames[p]);
            const float margin = dist + r; // negative meters outside plane
            if (rep.failed_frustum_planes.size() == 1u || margin < worst_signed) {
                worst_signed = margin;
            }
        }
    }
    {
        const double dx = static_cast<double>(e.world_pos[0]) - last_audit_log_.cam_pos[0];
        const double dy = static_cast<double>(e.world_pos[1]) - last_audit_log_.cam_pos[1];
        const double dz = static_cast<double>(e.world_pos[2]) - last_audit_log_.cam_pos[2];
        const double len = std::sqrt(dx * dx + dy * dy + dz * dz);
        if (len > 1e-6) {
            const double dot_fwd = (dx * last_audit_log_.cam_fwd[0] +
                                    dy * last_audit_log_.cam_fwd[1] +
                                    dz * last_audit_log_.cam_fwd[2]) / len;
            const double clamped = std::clamp(dot_fwd, -1.0, 1.0);
            rep.angle_from_cam_fwd_deg = static_cast<float>(std::acos(clamped) * (180.0 / 3.14159265358979323846));
        }
    }
    if (!rep.failed_frustum_planes.empty()) {
        rep.in_frustum        = false;
        rep.signed_distance_m = worst_signed;
        rep.stage             = "FRUSTUM_CULL";
        rep.reason            = "OUT_OF_FRUSTUM";
        rep.summary           = "Bounding sphere lies outside the Reversed-Z camera frustum.";
        return rep;
    }

    // Stage B — T2/T3 GPU Culling Bitmask Inspection
    const uint32_t draw_idx = e.accepted_draw_index;
    if (capture.active_tier >= QualityTier::T2 && !e.is_translucent && draw_idx < capture.t2_cull_flags.size()) {
        const uint32_t cf = capture.t2_cull_flags[draw_idx];
        if ((cf & kInspectCullBitFrustum)  != 0u) rep.t2_cull_flags.emplace_back("FRUSTUM");
        if ((cf & kInspectCullBitCone)     != 0u) rep.t2_cull_flags.emplace_back("CONE");
        if ((cf & kInspectCullBitHizPass1) != 0u) rep.t2_cull_flags.emplace_back("HIZ_P1");
        if ((cf & kInspectCullBitHizFinal) != 0u) rep.t2_cull_flags.emplace_back("HIZ_FINAL");
        if ((cf & kInspectCullBitEmitted)  != 0u) rep.t2_cull_flags.emplace_back("EMITTED");

        if (cf != 0u && (cf & kInspectCullBitEmitted) == 0u) {
            if ((cf & kInspectCullBitHizFinal) != 0u) {
                std::vector<WhyProbeResultGpu> hiz_probe;
                if (run_why_invisible_probe({draw_idx}, hiz_probe) && !hiz_probe.empty()) {
                    const auto& pr = hiz_probe[0];
                    rep.gpu_probe_executed    = true;
                    rep.rasterized_frags      = pr.rasterized_frags;
                    rep.front_facing_frags    = pr.front_facing_frags;
                    rep.back_facing_frags     = pr.back_facing_frags;
                    rep.alpha_discarded_frags = pr.alpha_discarded_frags;
                    rep.surviving_alpha_frags = pr.surviving_alpha_frags;
                    rep.depth_passed_frags    = pr.depth_passed_frags;
                    rep.depth_failed_frags    = pr.depth_failed_frags;
                    if (pr.rasterized_frags > 0u && pr.bbox_max_x >= pr.bbox_min_x && pr.bbox_max_y >= pr.bbox_min_y) {
                        rep.projected_bbox_px[0] = pr.bbox_min_x;
                        rep.projected_bbox_px[1] = pr.bbox_min_y;
                        rep.projected_bbox_px[2] = pr.bbox_max_x - pr.bbox_min_x + 1u;
                        rep.projected_bbox_px[3] = pr.bbox_max_y - pr.bbox_min_y + 1u;
                    }
                    if (pr.surviving_alpha_frags > 0u) {
                        rep.occluded_ratio = static_cast<double>(pr.depth_failed_frags) /
                                             static_cast<double>(pr.surviving_alpha_frags);
                    }
                    append_occ_list(capture, pr, rep.occluders);
                }
                if (rep.occluders.empty()) {
                    collect_hiz_projected_occluders(capture, last_audit_log_, e, rep.occluders, rep.projected_bbox_px);
                }
                rep.stage   = "GPU_CULL";
                rep.reason  = "T2_GPU_HIZ_CULLED";
                rep.summary = "All meshlets were occluded by the T2/T3 2-pass Hi-Z pyramid.";
                return rep;
            }
            if ((cf & kInspectCullBitCone) != 0u) {
                rep.stage   = "GPU_CULL";
                rep.reason  = "T2_GPU_CONE_CULLED";
                rep.summary = "All meshlets were rejected by T2/T3 GPU backface normal-cone culling.";
                return rep;
            }
            if ((cf & kInspectCullBitFrustum) != 0u) {
                rep.in_frustum = false;
                rep.stage      = "FRUSTUM_CULL";
                rep.reason     = "OUT_OF_FRUSTUM";
                rep.summary    = "All meshlets were rejected by T2/T3 GPU per-meshlet frustum culling.";
                return rep;
            }
        }
    }

    // Stage B — Single-Pass Hardware Raster Occlusion Probe (T1/T2/T3 shared)
    std::vector<WhyProbeResultGpu> probe_out;
    if (run_why_invisible_probe({draw_idx}, probe_out) && !probe_out.empty()) {
        const auto& pr = probe_out[0];
        rep.gpu_probe_executed    = true;
        rep.rasterized_frags      = pr.rasterized_frags;
        rep.front_facing_frags    = pr.front_facing_frags;
        rep.back_facing_frags     = pr.back_facing_frags;
        rep.alpha_discarded_frags = pr.alpha_discarded_frags;
        rep.surviving_alpha_frags = pr.surviving_alpha_frags;
        rep.depth_passed_frags    = pr.depth_passed_frags;
        rep.depth_failed_frags    = pr.depth_failed_frags;
        if (pr.rasterized_frags > 0u && pr.bbox_max_x >= pr.bbox_min_x && pr.bbox_max_y >= pr.bbox_min_y) {
            rep.projected_bbox_px[0] = pr.bbox_min_x;
            rep.projected_bbox_px[1] = pr.bbox_min_y;
            rep.projected_bbox_px[2] = pr.bbox_max_x - pr.bbox_min_x + 1u;
            rep.projected_bbox_px[3] = pr.bbox_max_y - pr.bbox_min_y + 1u;
        }
        if (pr.surviving_alpha_frags > 0u) {
            rep.occluded_ratio = static_cast<double>(pr.depth_failed_frags) /
                                 static_cast<double>(pr.surviving_alpha_frags);
        }
        append_occ_list(capture, pr, rep.occluders);

        if (pr.rasterized_frags == 0u) {
            rep.stage   = "RASTER";
            rep.reason  = "DEGENERATE_OR_SUBPIXEL";
            rep.summary = "Draw was inside the frustum but produced 0 rasterized fragments (subpixel or degenerate triangles).";
            return rep;
        }
        if (pr.front_facing_frags == 0u && pr.back_facing_frags > 0u &&
            (e.mat_flags & T1_MAT_FLAG_DOUBLE_SIDED) == 0u &&
            ((e.mat_flags & T1_MAT_FLAG_SURF_PROGRAM) != 0u || pr.depth_failed_frags == 0u)) {
            rep.stage   = "RASTER";
            rep.reason  = "ALL_BACKFACING_WINDING";
            rep.summary = "All rasterized fragments were back-facing on a single-sided material (winding inverted).";
            return rep;
        }
        if (pr.surviving_alpha_frags == 0u && pr.alpha_discarded_frags > 0u) {
            rep.stage   = "FRAGMENT_ALPHA";
            rep.reason  = "ALPHA_MASK_DISCARDED";
            rep.summary = "All rasterized fragments were discarded by alpha-mask cutout threshold.";
            return rep;
        }
        if (pr.depth_failed_frags > 0u) {
            rep.stage   = "DEPTH_TEST";
            rep.reason  = "DEPTH_OCCLUDED";
            rep.summary = "Surviving fragments failed the Reversed-Z depth test against closer scene geometry.";
            return rep;
        }
    }

    rep.stage   = "DEPTH_TEST";
    rep.reason  = "DEPTH_OCCLUDED";
    rep.summary = "Target produced zero visible pixels in the final scene ID buffer.";
    return rep;
}
#endif // !defined(__APPLE__)

} // namespace ae::gfx
