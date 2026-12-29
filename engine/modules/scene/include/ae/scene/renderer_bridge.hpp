#pragma once
// ae::scene::renderer_bridge — Zero-bloat bridge converting a single SceneFramePacket into:
//   1. ae::gfx-compatible Meshlet (3-byte packed triangles matching mesh_visbuf.mesh/visbuf_resolve.comp)
//      + per-actor base_vertex table + 32-bone DualQuat + GpuVertex(48B) + GpuLight(32B) + PBR materials
//   2. engine/rt_gfx-compatible HW Ray Query RTGI Vertex(64B) + Light(80B) + PBR materials + Camera
//   3. Truthful offscreen terrain observation frame (NO fake 2D darkening blobs; marks UNOBSERVED when
//      no real GPU Depth+ObjectID+shadow-pass differential renderer is attached).

#include "ae/abi_v3.h"
#include "ae/scene/frame_packet.hpp"
#include "ae/scene/ground_field.hpp"

#include <cstdint>
#include <string>
#include <vector>

namespace ae::scene {

// Exact 1:1 binary mirror of ae::gfx::GpuVertex (48 bytes)
struct alignas(16) GfxBridgeVertex {
    float px, py, pz, u;
    float nx, ny, nz, v;
    float tx, ty, tz, mat_id;
};
static_assert(sizeof(GfxBridgeVertex) == 48, "Must match ae::gfx::GpuVertex");

// Exact 1:1 binary mirror of ae::gfx::GpuMeshlet (64 bytes)
struct alignas(16) GfxBridgeMeshlet {
    uint32_t vertex_offset;
    uint32_t tri_word_offset;
    uint32_t vertex_count;
    uint32_t tri_count;
    float    bound_sphere[4];
    float    cone_apex[4];
    float    cone_axis_cut[4];
};
static_assert(sizeof(GfxBridgeMeshlet) == 64, "Must match ae::gfx::GpuMeshlet");

// Exact 1:1 binary mirror of ae::gfx::GpuLight (32 bytes)
struct alignas(16) GfxBridgeLight {
    float pos_radius[4];
    float color_intensity[4];
};
static_assert(sizeof(GfxBridgeLight) == 32, "Must match ae::gfx::GpuLight");

// Explicit per-actor draw range & base-vertex table for multi-actor restoration
struct GfxActorDrawRange {
    uint32_t     actor_id = 0;
    uint32_t     base_vertex = 0;
    uint32_t     vertex_count = 0;
    uint32_t     meshlet_offset = 0;
    uint32_t     meshlet_count = 0;
    AeMaterialId material_id = AE_MATERIAL_ID_INVALID;
};

struct GfxBridgePacket {
    std::vector<GfxBridgeVertex>  vertices;
    std::vector<uint32_t>         indices;            // Globally rebased vertex indices
    std::vector<GfxBridgeMeshlet> meshlets;
    std::vector<uint32_t>         meshlet_vertices;   // Global vertex indices (base_vertex + local_v)
    std::vector<uint32_t>         meshlet_tris_packed;// 3-byte contiguous packed local indices
    std::vector<GfxActorDrawRange> actor_ranges;
    std::vector<AeMaterialDesc>   materials;
    std::vector<AeDualQuat32>     bone_dqs;
    std::vector<GfxBridgeLight>   lights;
    float view_mat[16] = {};
    float proj_revz_mat[16] = {};
    uint64_t bridge_xxh3_64 = 0;
};

// Exact 1:1 binary mirror of ae::rt_gfx::Vertex (64 bytes)
struct alignas(16) RtGfxBridgeVertex {
    float        pos[3];
    float        u;
    float        norm[3];
    float        v;
    float        color[4];
    AeMaterialId mat_id;
    float        rough_scale;
    float        metal_scale;
    float        aux_param;
};
static_assert(sizeof(RtGfxBridgeVertex) == 64, "Must match ae::rt_gfx::Vertex");

// Exact 1:1 binary mirror of ae::rt_gfx::Light (80 bytes)
struct alignas(16) RtGfxBridgeLight {
    float    pos[3];
    float    radius;
    float    dir[3];
    float    range;
    float    color[3];
    float    intensity;
    float    cos_inner;
    float    cos_outer;
    uint32_t type;
    float    volumetric;
    float    area_size[2];
    float    pad[2];
};
static_assert(sizeof(RtGfxBridgeLight) == 80, "Must match ae::rt_gfx::Light");

struct RtGfxBridgePacket {
    std::vector<RtGfxBridgeVertex> vertices;
    std::vector<uint32_t>          indices; // Globally rebased vertex indices
    std::vector<GfxActorDrawRange> actor_ranges;
    std::vector<AeMaterialDesc>    materials;
    std::vector<RtGfxBridgeLight>  lights;
    float cam_pos[3] = {};
    float cam_target[3] = {};
    float cam_up[3] = {};
    float cam_fov_deg = 32.0f;
    uint64_t bridge_xxh3_64 = 0;
};

// Shared 3-byte contiguous meshlet triangle packer & unpacker (100% bit-exact with
// engine/modules/gfx/shaders/mesh_visbuf.mesh and visbuf_resolve.comp).
[[nodiscard]] uint32_t appendPackedMeshletTris(
    std::vector<uint32_t>& dst_words,
    const uint8_t* tri_bytes,
    uint32_t tri_count);

[[nodiscard]] inline uint8_t unpackMeshletTriByte(
    const std::vector<uint32_t>& words,
    uint32_t base_word,
    uint32_t byte_idx) noexcept {
    const size_t wi = static_cast<size_t>(base_word) + static_cast<size_t>(byte_idx >> 2u);
    if (wi >= words.size()) return 0u;
    return static_cast<uint8_t>((words[wi] >> ((byte_idx & 3u) * 8u)) & 0xFFu);
}

// Export single SceneFramePacket to ae::gfx (Meshlet+Hi-Z+VisBuf+32-bone DQS) payload
void exportToGfxBridge(const SceneFramePacket& pkt, GfxBridgePacket& out_gfx);

// Export single SceneFramePacket to engine/rt_gfx (Vulkan 1.4 HW Ray Query RTGI) payload
void exportToRtGfxBridge(const SceneFramePacket& pkt, RtGfxBridgePacket& out_rt);

// Truthful Offscreen Ground-Contact Observer Frame (zero fake 2D darkening blobs!)
struct FootShadowPixelRoi {
    uint32_t actor_id = 0;
    uint32_t foot_side = 0; // 0 = Left, 1 = Right
    uint32_t center_px = 0;
    uint32_t center_py = 0;
    uint32_t inner_radius_px = 0;
    uint32_t outer_radius_px = 0;
    uint32_t inner_valid_pixels = 0;
    uint32_t ring_valid_pixels = 0;
    bool     valid = false;
    float    lum_under = 0.0f;
    float    lum_ring = 0.0f;
    float    attenuation = 0.0f; // 1.0 - lum_under / lum_ring (only when valid)
};

struct GroundContactObservationFrame {
    uint32_t width = 256;
    uint32_t height = 256;
    float    world_center_x = 0.0f;
    float    world_center_z = 0.0f;
    float    ortho_half_extent_m = 1.25f;
    uint32_t render_source = AE_RENDER_SOURCE_UNOBSERVED; // Real GPU renderer required for real pixel observation
    std::vector<uint8_t> rgb8; // width * height * 3
    std::vector<FootShadowPixelRoi> foot_rois;
    uint64_t rgb_xxh3_64 = 0;
};

// Render terrain-only CPU reference observation frame (NO fake 2D shadow blobs!).
// Sets render_source = AE_RENDER_SOURCE_UNOBSERVED (CPU reference only; use GPU `reify inspect` for real pixels).
void renderGroundContactObservation(
    const SceneFramePacket& pkt,
    const GroundField& ground,
    bool enable_contact_shadow,
    uint32_t width,
    uint32_t height,
    GroundContactObservationFrame& out_obs,
    std::vector<AeFootContactTelemetry>* io_update_telemetry = nullptr);

} // namespace ae::scene
