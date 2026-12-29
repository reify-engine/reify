#include "ae/scene/renderer_bridge.hpp"

#include "ae/core/det_math.hpp"
#include "ae/core/hash.hpp"
#include <meshoptimizer.h>

#include <algorithm>
#include <cstring>

namespace ae::scene {

namespace {

inline float clampf(float v, float lo, float hi) noexcept {
    return (v < lo) ? lo : ((v > hi) ? hi : v);
}

inline float detAbs(float v) noexcept {
    return (v < 0.0f) ? -v : v;
}

struct V3 { float x, y, z; };

inline V3 v3Sub(V3 a, V3 b) noexcept { return {a.x - b.x, a.y - b.y, a.z - b.z}; }
inline float v3Dot(V3 a, V3 b) noexcept { return (a.x * b.x + a.y * b.y) + a.z * b.z; }
inline V3 v3Cross(V3 a, V3 b) noexcept {
    return {a.y * b.z - a.z * b.y, a.z * b.x - a.x * b.z, a.x * b.y - a.y * b.x};
}
inline V3 v3Norm(V3 a) noexcept {
    const float l2 = v3Dot(a, a);
    if (l2 <= 1e-12f) return {0.0f, 1.0f, 0.0f};
    const float inv = 1.0f / ae::core::det_sqrt(l2);
    return {a.x * inv, a.y * inv, a.z * inv};
}

void buildLookAtMat(const float eye[3], const float tgt[3], const float up[3], float out[16]) noexcept {
    const V3 e{eye[0], eye[1], eye[2]};
    const V3 t{tgt[0], tgt[1], tgt[2]};
    const V3 u_in{up[0], up[1], up[2]};
    const V3 f = v3Norm(v3Sub(t, e));
    const V3 s = v3Norm(v3Cross(f, u_in));
    const V3 u = v3Cross(s, f);

    std::memset(out, 0, sizeof(float) * 16);
    out[0] = s.x;  out[4] = s.y;  out[8]  = s.z;  out[12] = -v3Dot(s, e);
    out[1] = u.x;  out[5] = u.y;  out[9]  = u.z;  out[13] = -v3Dot(u, e);
    out[2] = -f.x; out[6] = -f.y; out[10] = -f.z; out[14] =  v3Dot(f, e);
    out[15] = 1.0f;
}

void buildRevZProjMat(float fov_deg, float aspect, float zn, float zf, float out[16]) noexcept {
    const float half_rad = 0.5f * fov_deg * (ae::core::kPi / 180.0f);
    float s = 0.0f, c = 1.0f;
    ae::core::det_sincos(half_rad, s, c);
    const float f = (detAbs(s) > 1e-6f) ? (c / s) : 1.0f;
    std::memset(out, 0, sizeof(float) * 16);
    out[0]  = f / (aspect > 1e-4f ? aspect : 1.0f);
    out[5]  = -f;
    out[10] = zn / (zf - zn);
    out[11] = -1.0f;
    out[14] = (zn * zf) / (zf - zn);
}

const AeMaterialDesc* findMaterialDesc(const std::vector<AeMaterialDesc>& mats, AeMaterialId id) noexcept {
    for (const auto& m : mats) {
        if (m.material_id == id) return &m;
    }
    return nullptr;
}

// Reconstruct an actor's local [0..vertex_count) index slice regardless of whether pkt.indices
// was already globally rebased (vertex_offset + local) or supplied as raw local indices.
void extractActorLocalAndGlobalIndices(
    const SceneFramePacket& pkt,
    const AeSceneActorHeader& ah,
    std::vector<uint32_t>& out_local,
    std::vector<uint32_t>& out_global) {

    out_local.clear();
    out_global.clear();
    if (ah.vertex_count == 0u || ah.index_count == 0u) return;
    if (ah.vertex_offset > pkt.vertices.size() ||
        ah.vertex_count > pkt.vertices.size() - ah.vertex_offset) {
        return;
    }
    if (ah.index_offset > pkt.indices.size() ||
        ah.index_count > pkt.indices.size() - ah.index_offset) {
        return;
    }

    const uint32_t base_v = ah.vertex_offset;
    const uint32_t end_v  = ah.vertex_offset + ah.vertex_count;

    // Detect if indices are already globally rebased in [base_v, end_v)
    bool all_in_global_range = (base_v > 0u);
    if (all_in_global_range) {
        for (uint32_t k = 0; k < ah.index_count; ++k) {
            const uint32_t idx = pkt.indices[ah.index_offset + k];
            if (idx < base_v || idx >= end_v) {
                all_in_global_range = false;
                break;
            }
        }
    }

    out_local.reserve(ah.index_count);
    out_global.reserve(ah.index_count);
    for (uint32_t k = 0; k < ah.index_count; ++k) {
        const uint32_t raw = pkt.indices[ah.index_offset + k];
        uint32_t local = 0u;
        if (all_in_global_range) {
            local = raw - base_v;
        } else {
            local = (raw < ah.vertex_count) ? raw : 0u;
        }
        out_local.push_back(local);
        out_global.push_back(base_v + local);
    }
}

} // namespace

uint32_t appendPackedMeshletTris(
    std::vector<uint32_t>& dst_words,
    const uint8_t* tri_bytes,
    uint32_t tri_count) {

    const uint32_t byte_count = tri_count * 3u;
    const uint32_t word_count = (byte_count + 3u) / 4u;
    const uint32_t base_word = static_cast<uint32_t>(dst_words.size());
    dst_words.resize(base_word + word_count, 0u);
    for (uint32_t b = 0; b < byte_count; ++b) {
        dst_words[base_word + (b >> 2u)] |= static_cast<uint32_t>(tri_bytes[b]) << ((b & 3u) * 8u);
    }
    return base_word;
}

void exportToGfxBridge(const SceneFramePacket& pkt, GfxBridgePacket& out_gfx) {
    out_gfx = GfxBridgePacket{};
    out_gfx.materials = pkt.materials;

    out_gfx.vertices.resize(pkt.vertices.size());
    for (size_t i = 0; i < pkt.vertices.size(); ++i) {
        const auto& v = pkt.vertices[i];
        const AeMaterialId mat_id = (v.material_id != AE_MATERIAL_ID_INVALID)
                                        ? v.material_id
                                        : AE_MATERIAL_ID_DEFAULT_ACTOR;
        GfxBridgeVertex gv{};
        gv.px = v.pos[0]; gv.py = v.pos[1]; gv.pz = v.pos[2]; gv.u = v.u;
        gv.nx = v.norm[0]; gv.ny = v.norm[1]; gv.nz = v.norm[2]; gv.v = v.v;
        gv.tx = v.tangent[0]; gv.ty = v.tangent[1]; gv.tz = v.tangent[2];
        gv.mat_id = static_cast<float>(mat_id);
        out_gfx.vertices[i] = gv;
    }
    out_gfx.bone_dqs = pkt.bone_dqs;

    out_gfx.lights.resize(pkt.lights.size());
    for (size_t i = 0; i < pkt.lights.size(); ++i) {
        const auto& l = pkt.lights[i];
        GfxBridgeLight gl{};
        gl.pos_radius[0] = l.position[0];
        gl.pos_radius[1] = l.position[1];
        gl.pos_radius[2] = l.position[2];
        gl.pos_radius[3] = l.radius;
        gl.color_intensity[0] = l.color[0];
        gl.color_intensity[1] = l.color[1];
        gl.color_intensity[2] = l.color[2];
        gl.color_intensity[3] = l.intensity;
        out_gfx.lights[i] = gl;
    }

    buildLookAtMat(pkt.camera.position, pkt.camera.target, pkt.camera.up, out_gfx.view_mat);
    buildRevZProjMat(pkt.camera.fov_y_deg, pkt.camera.aspect,
                     pkt.camera.z_near, pkt.camera.z_far, out_gfx.proj_revz_mat);

    const size_t max_verts = 64;
    const size_t max_tris  = 124;

    auto buildMeshletsForSlice = [&](uint32_t base_vertex, uint32_t vertex_count,
                                     const std::vector<uint32_t>& local_indices,
                                     uint32_t& out_ml_offset, uint32_t& out_ml_count) {
        out_ml_offset = static_cast<uint32_t>(out_gfx.meshlets.size());
        out_ml_count = 0u;
        if (vertex_count == 0u || local_indices.size() < 3u) return;

        const size_t max_ml = meshopt_buildMeshletsBound(local_indices.size(), max_verts, max_tris);
        std::vector<meshopt_Meshlet> ml(max_ml);
        std::vector<unsigned int> ml_verts(max_ml * max_verts);
        std::vector<unsigned char> ml_tris(max_ml * max_tris * 3);

        const float* pos_ptr = &out_gfx.vertices[base_vertex].px;
        const size_t ml_count = meshopt_buildMeshlets(
            ml.data(), ml_verts.data(), ml_tris.data(),
            local_indices.data(), local_indices.size(),
            pos_ptr, vertex_count, sizeof(GfxBridgeVertex),
            max_verts, max_tris, 0.25f);

        ml.resize(ml_count);
        out_gfx.meshlets.reserve(out_gfx.meshlets.size() + ml_count);
        for (size_t i = 0; i < ml_count; ++i) {
            const auto& m = ml[i];
            const meshopt_Bounds b = meshopt_computeMeshletBounds(
                &ml_verts[m.vertex_offset], &ml_tris[m.triangle_offset], m.triangle_count,
                pos_ptr, vertex_count, sizeof(GfxBridgeVertex));

            GfxBridgeMeshlet gm{};
            gm.vertex_offset = static_cast<uint32_t>(out_gfx.meshlet_vertices.size());
            gm.vertex_count  = m.vertex_count;
            gm.tri_count     = m.triangle_count;

            for (unsigned int k = 0; k < m.vertex_count; ++k) {
                // Global vertex index = explicit actor base_vertex + actor-local vertex index
                out_gfx.meshlet_vertices.push_back(base_vertex + ml_verts[m.vertex_offset + k]);
            }
            // Exact 3-byte contiguous packing matching mesh_visbuf.mesh & visbuf_resolve.comp!
            gm.tri_word_offset = appendPackedMeshletTris(
                out_gfx.meshlet_tris_packed,
                &ml_tris[m.triangle_offset],
                m.triangle_count);

            gm.bound_sphere[0] = b.center[0];
            gm.bound_sphere[1] = b.center[1];
            gm.bound_sphere[2] = b.center[2];
            gm.bound_sphere[3] = b.radius;
            gm.cone_apex[0] = b.cone_apex[0];
            gm.cone_apex[1] = b.cone_apex[1];
            gm.cone_apex[2] = b.cone_apex[2];
            gm.cone_apex[3] = 0.0f;
            gm.cone_axis_cut[0] = b.cone_axis[0];
            gm.cone_axis_cut[1] = b.cone_axis[1];
            gm.cone_axis_cut[2] = b.cone_axis[2];
            gm.cone_axis_cut[3] = b.cone_cutoff;
            out_gfx.meshlets.push_back(gm);
        }
        out_ml_count = static_cast<uint32_t>(ml_count);
    };

    if (!pkt.actors.empty()) {
        std::vector<uint32_t> actor_local, actor_global;
        out_gfx.actor_ranges.reserve(pkt.actors.size());
        for (const auto& ah : pkt.actors) {
            extractActorLocalAndGlobalIndices(pkt, ah, actor_local, actor_global);
            out_gfx.indices.insert(out_gfx.indices.end(), actor_global.begin(), actor_global.end());

            uint32_t ml_off = 0u, ml_cnt = 0u;
            buildMeshletsForSlice(ah.vertex_offset, ah.vertex_count, actor_local, ml_off, ml_cnt);

            GfxActorDrawRange dr{};
            dr.actor_id = ah.actor_id;
            dr.base_vertex = ah.vertex_offset;
            dr.vertex_count = ah.vertex_count;
            dr.meshlet_offset = ml_off;
            dr.meshlet_count = ml_cnt;
            dr.material_id = (ah.vertex_count > 0u && ah.vertex_offset < pkt.vertices.size())
                                 ? pkt.vertices[ah.vertex_offset].material_id
                                 : AE_MATERIAL_ID_DEFAULT_ACTOR;
            if (dr.material_id == AE_MATERIAL_ID_INVALID) dr.material_id = AE_MATERIAL_ID_DEFAULT_ACTOR;
            out_gfx.actor_ranges.push_back(dr);
        }
    } else if (!out_gfx.vertices.empty() && pkt.indices.size() >= 3u) {
        out_gfx.indices = pkt.indices;
        uint32_t ml_off = 0u, ml_cnt = 0u;
        buildMeshletsForSlice(0u, static_cast<uint32_t>(out_gfx.vertices.size()),
                              out_gfx.indices, ml_off, ml_cnt);
    }

    uint64_t h = ae::core::xxh3_64(out_gfx.vertices.data(),
                                   out_gfx.vertices.size() * sizeof(GfxBridgeVertex),
                                   0x1122334455667788ULL);
    h = ae::core::xxh3_64(out_gfx.bone_dqs.data(),
                          out_gfx.bone_dqs.size() * sizeof(AeDualQuat32), h);
    h = ae::core::xxh3_64(out_gfx.meshlets.data(),
                          out_gfx.meshlets.size() * sizeof(GfxBridgeMeshlet), h);
    h = ae::core::xxh3_64(out_gfx.meshlet_tris_packed.data(),
                          out_gfx.meshlet_tris_packed.size() * sizeof(uint32_t), h);
    out_gfx.bridge_xxh3_64 = h;
}

void exportToRtGfxBridge(const SceneFramePacket& pkt, RtGfxBridgePacket& out_rt) {
    out_rt = RtGfxBridgePacket{};
    out_rt.materials = pkt.materials;

    out_rt.vertices.resize(pkt.vertices.size());
    for (size_t i = 0; i < pkt.vertices.size(); ++i) {
        const auto& v = pkt.vertices[i];
        const AeMaterialId mat_id = (v.material_id != AE_MATERIAL_ID_INVALID)
                                        ? v.material_id
                                        : AE_MATERIAL_ID_DEFAULT_ACTOR;
        const AeMaterialDesc* mdesc = findMaterialDesc(pkt.materials, mat_id);
        const float ao = clampf(v.contact_ao, 0.0f, 1.0f);

        RtGfxBridgeVertex rv{};
        rv.pos[0] = v.pos[0]; rv.pos[1] = v.pos[1]; rv.pos[2] = v.pos[2];
        rv.u = v.u;
        rv.norm[0] = v.norm[0]; rv.norm[1] = v.norm[1]; rv.norm[2] = v.norm[2];
        rv.v = v.v;
        if (mdesc) {
            const float ao_eff = 1.0f - mdesc->ao_strength * (1.0f - ao);
            rv.color[0] = mdesc->base_color[0] * ao_eff;
            rv.color[1] = mdesc->base_color[1] * ao_eff;
            rv.color[2] = mdesc->base_color[2] * ao_eff;
            rv.color[3] = mdesc->base_color[3];
            rv.rough_scale = (v.roughness > 0.0f) ? v.roughness : mdesc->roughness;
            rv.metal_scale = (v.metallic > 0.0f) ? v.metallic : mdesc->metallic;
        } else {
            rv.color[0] = 0.72f * ao;
            rv.color[1] = 0.74f * ao;
            rv.color[2] = 0.78f * ao;
            rv.color[3] = 1.0f;
            rv.rough_scale = v.roughness;
            rv.metal_scale = v.metallic;
        }
        rv.mat_id = mat_id;
        rv.aux_param = ao;
        out_rt.vertices[i] = rv;
    }

    if (!pkt.actors.empty()) {
        std::vector<uint32_t> actor_local, actor_global;
        out_rt.actor_ranges.reserve(pkt.actors.size());
        for (const auto& ah : pkt.actors) {
            extractActorLocalAndGlobalIndices(pkt, ah, actor_local, actor_global);
            out_rt.indices.insert(out_rt.indices.end(), actor_global.begin(), actor_global.end());

            GfxActorDrawRange dr{};
            dr.actor_id = ah.actor_id;
            dr.base_vertex = ah.vertex_offset;
            dr.vertex_count = ah.vertex_count;
            dr.material_id = (ah.vertex_count > 0u && ah.vertex_offset < pkt.vertices.size())
                                 ? pkt.vertices[ah.vertex_offset].material_id
                                 : AE_MATERIAL_ID_DEFAULT_ACTOR;
            if (dr.material_id == AE_MATERIAL_ID_INVALID) dr.material_id = AE_MATERIAL_ID_DEFAULT_ACTOR;
            out_rt.actor_ranges.push_back(dr);
        }
    } else {
        out_rt.indices = pkt.indices;
    }

    out_rt.lights.resize(pkt.lights.size());
    for (size_t i = 0; i < pkt.lights.size(); ++i) {
        const auto& l = pkt.lights[i];
        RtGfxBridgeLight rl{};
        rl.pos[0] = l.position[0]; rl.pos[1] = l.position[1]; rl.pos[2] = l.position[2];
        rl.radius = l.radius;
        rl.dir[0] = l.direction[0]; rl.dir[1] = l.direction[1]; rl.dir[2] = l.direction[2];
        rl.range = l.range;
        rl.color[0] = l.color[0]; rl.color[1] = l.color[1]; rl.color[2] = l.color[2];
        rl.intensity = l.intensity;
        rl.cos_inner = l.cos_inner;
        rl.cos_outer = l.cos_outer;
        rl.type = l.light_type;
        rl.volumetric = l.volumetric;
        rl.area_size[0] = 0.5f;
        rl.area_size[1] = 0.5f;
        out_rt.lights[i] = rl;
    }

    for (int k = 0; k < 3; ++k) {
        out_rt.cam_pos[k] = pkt.camera.position[k];
        out_rt.cam_target[k] = pkt.camera.target[k];
        out_rt.cam_up[k] = pkt.camera.up[k];
    }
    out_rt.cam_fov_deg = pkt.camera.fov_y_deg;

    uint64_t h = ae::core::xxh3_64(out_rt.vertices.data(),
                                   out_rt.vertices.size() * sizeof(RtGfxBridgeVertex),
                                   0x8877665544332211ULL);
    h = ae::core::xxh3_64(out_rt.indices.data(),
                          out_rt.indices.size() * sizeof(uint32_t), h);
    h = ae::core::xxh3_64(out_rt.lights.data(),
                          out_rt.lights.size() * sizeof(RtGfxBridgeLight), h);
    out_rt.bridge_xxh3_64 = h;
}

void renderGroundContactObservation(
    const SceneFramePacket& pkt,
    const GroundField& ground,
    bool /*enable_contact_shadow*/,
    uint32_t width,
    uint32_t height,
    GroundContactObservationFrame& out_obs,
    std::vector<AeFootContactTelemetry>* io_update_telemetry) {

    // NOTE: Synthetic 2D circular darkening blob (strength=0.62) has been permanently deleted!
    // Without an attached real GPU renderer, this CPU terrain-only observer explicitly marks
    // render_source = AE_RENDER_SOURCE_UNOBSERVED.
    out_obs = GroundContactObservationFrame{};
    out_obs.width = (width >= 64) ? width : 256;
    out_obs.height = (height >= 64) ? height : 256;
    out_obs.ortho_half_extent_m = 1.20f;
    out_obs.render_source = AE_RENDER_SOURCE_UNOBSERVED;
    out_obs.rgb8.assign(static_cast<size_t>(out_obs.width) * out_obs.height * 3u, 0u);

    if (!pkt.actors.empty()) {
        out_obs.world_center_x = pkt.actors[0].root_pos[0];
        out_obs.world_center_z = pkt.actors[0].root_pos[2];
    }

    const V3 key_dir = v3Norm({0.35f, 0.88f, 0.32f});
    const float span = 2.0f * out_obs.ortho_half_extent_m;

    for (uint32_t py = 0; py < out_obs.height; ++py) {
        const float v = (static_cast<float>(py) + 0.5f) / static_cast<float>(out_obs.height);
        const float wz = out_obs.world_center_z + (v - 0.5f) * span;
        for (uint32_t px = 0; px < out_obs.width; ++px) {
            const float u = (static_cast<float>(px) + 0.5f) / static_cast<float>(out_obs.width);
            const float wx = out_obs.world_center_x + (u - 0.5f) * span;

            const GroundSample gs = ground.sample_ground(wx, wz);
            float base_r = 0.58f, base_g = 0.60f, base_b = 0.63f;
            switch (gs.surface_kind) {
                case AE_SURFACE_FLAT:   base_r = 0.58f; base_g = 0.60f; base_b = 0.63f; break;
                case AE_SURFACE_SLOPE:  base_r = 0.56f; base_g = 0.57f; base_b = 0.59f; break;
                case AE_SURFACE_STAIRS: base_r = 0.54f; base_g = 0.55f; base_b = 0.58f; break;
                case AE_SURFACE_GRATE:  base_r = 0.44f; base_g = 0.48f; base_b = 0.52f; break;
                case AE_SURFACE_SNOW:   base_r = 0.78f; base_g = 0.82f; base_b = 0.88f; break;
                case AE_SURFACE_MUD:    base_r = 0.42f; base_g = 0.36f; base_b = 0.30f; break;
                default: break;
            }

            const V3 gn{gs.normal[0], gs.normal[1], gs.normal[2]};
            const float ndl = clampf(v3Dot(gn, key_dir), 0.15f, 1.0f);
            const float lit = 0.30f + 0.70f * ndl;

            const float cr = clampf(base_r * lit, 0.0f, 1.0f);
            const float cg = clampf(base_g * lit, 0.0f, 1.0f);
            const float cb = clampf(base_b * lit, 0.0f, 1.0f);

            const size_t idx = (static_cast<size_t>(py) * out_obs.width + px) * 3u;
            out_obs.rgb8[idx + 0] = static_cast<uint8_t>(cr * 255.0f + 0.5f);
            out_obs.rgb8[idx + 1] = static_cast<uint8_t>(cg * 255.0f + 0.5f);
            out_obs.rgb8[idx + 2] = static_cast<uint8_t>(cb * 255.0f + 0.5f);
        }
    }

    // Measure actual observed luminance (strictly requires non-empty inner & outer ROIs!)
    auto measureFootRoi = [&](uint32_t actor_id, uint32_t side, const float foot_world[3]) -> FootShadowPixelRoi {
        FootShadowPixelRoi roi{};
        roi.actor_id = actor_id;
        roi.foot_side = side;

        const float u = (foot_world[0] - out_obs.world_center_x) / span + 0.5f;
        const float v = (foot_world[2] - out_obs.world_center_z) / span + 0.5f;
        if (u < 0.0f || u >= 1.0f || v < 0.0f || v >= 1.0f) {
            roi.valid = false;
            return roi;
        }
        const int cx = static_cast<int>(u * static_cast<float>(out_obs.width));
        const int cy = static_cast<int>(v * static_cast<float>(out_obs.height));
        const float px_per_m = static_cast<float>(out_obs.width) / span;
        const int r_in = std::max(3, static_cast<int>(0.085f * px_per_m));
        const int r_out_lo = std::max(r_in + 4, static_cast<int>(0.24f * px_per_m));
        const int r_out_hi = std::max(r_out_lo + 4, static_cast<int>(0.36f * px_per_m));

        roi.center_px = static_cast<uint32_t>(cx);
        roi.center_py = static_cast<uint32_t>(cy);
        roi.inner_radius_px = static_cast<uint32_t>(r_in);
        roi.outer_radius_px = static_cast<uint32_t>(r_out_hi);

        double sum_in = 0.0, sum_ring = 0.0;
        uint64_t cnt_in = 0, cnt_ring = 0;

        const int y0 = std::max(0, cy - r_out_hi);
        const int y1 = std::min(static_cast<int>(out_obs.height) - 1, cy + r_out_hi);
        const int x0 = std::max(0, cx - r_out_hi);
        const int x1 = std::min(static_cast<int>(out_obs.width) - 1, cx + r_out_hi);

        for (int y = y0; y <= y1; ++y) {
            for (int x = x0; x <= x1; ++x) {
                const int dx = x - cx;
                const int dy = y - cy;
                const int d2 = dx * dx + dy * dy;
                const size_t idx = (static_cast<size_t>(y) * out_obs.width + static_cast<size_t>(x)) * 3u;
                const double lum = (0.2126 * out_obs.rgb8[idx + 0] +
                                    0.7152 * out_obs.rgb8[idx + 1] +
                                    0.0722 * out_obs.rgb8[idx + 2]) / 255.0;
                if (d2 <= r_in * r_in) {
                    sum_in += lum;
                    ++cnt_in;
                } else if (d2 >= r_out_lo * r_out_lo && d2 <= r_out_hi * r_out_hi) {
                    sum_ring += lum;
                    ++cnt_ring;
                }
            }
        }
        roi.inner_valid_pixels = static_cast<uint32_t>(cnt_in);
        roi.ring_valid_pixels  = static_cast<uint32_t>(cnt_ring);
        roi.valid = (cnt_in > 0 && cnt_ring > 0);
        if (!roi.valid) {
            roi.lum_under = 0.0f;
            roi.lum_ring = 0.0f;
            roi.attenuation = 0.0f;
            return roi;
        }
        roi.lum_under = static_cast<float>(sum_in / static_cast<double>(cnt_in));
        roi.lum_ring  = static_cast<float>(sum_ring / static_cast<double>(cnt_ring));
        roi.attenuation = (roi.lum_ring > 1e-5f)
                              ? clampf(1.0f - (roi.lum_under / roi.lum_ring), 0.0f, 1.0f)
                              : 0.0f;
        return roi;
    };

    for (size_t i = 0; i < pkt.foot_telemetry.size(); ++i) {
        const auto& ft = pkt.foot_telemetry[i];
        const auto roi_l = measureFootRoi(ft.actor_id, 0u, ft.foot_l_lowest_world);
        const auto roi_r = measureFootRoi(ft.actor_id, 1u, ft.foot_r_lowest_world);
        out_obs.foot_rois.push_back(roi_l);
        out_obs.foot_rois.push_back(roi_r);

        if (io_update_telemetry && i < io_update_telemetry->size()) {
            auto& dst = (*io_update_telemetry)[i];
            dst.foot_l_obs_lum_under = roi_l.lum_under;
            dst.foot_l_obs_lum_ring = roi_l.lum_ring;
            dst.foot_l_contact_attenuation = roi_l.attenuation;
            dst.foot_r_obs_lum_under = roi_r.lum_under;
            dst.foot_r_obs_lum_ring = roi_r.lum_ring;
            dst.foot_r_contact_attenuation = roi_r.attenuation;
            // Never set AE_ACTOR_FLAG_CONTACT_SHADOW without real renderer shadow pass
            dst.topology_flags &= ~AE_ACTOR_FLAG_CONTACT_SHADOW;
        }
    }

    out_obs.rgb_xxh3_64 = ae::core::xxh3_64(out_obs.rgb8.data(), out_obs.rgb8.size(), 0x3C6EF372FE94F82BULL);
}

} // namespace ae::scene
