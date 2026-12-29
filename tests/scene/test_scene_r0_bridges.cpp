// tests/scene/test_scene_r0_bridges.cpp — Pillar B & Multi-Layer Surface Unit Tests:
//   1. Multi-actor base-vertex restoration (2 positions, 2 materials; Actor B never indexes Actor A)
//   2. 3-byte contiguous meshlet triangle packing roundtrip ([0,1,2] and [2,1,3])
//   3. Neutral AeMaterialId (0 = INVALID never collides; data-driven PBR AeMaterialDesc preserved)
//   4. Multi-layer query_surface (B1..B4 stacked floors) & N-point SupportContact serialization
//   5. Truthful offscreen observation: zero fake 2D shadow blob + render_source == AE_RENDER_SOURCE_UNOBSERVED

#include "ae/scene/frame_packet.hpp"
#include "ae/scene/ground_field.hpp"
#include "ae/scene/renderer_bridge.hpp"

#include <cmath>
#include <cstdio>
#include <cstring>
#include <string>
#include <vector>

namespace {

int g_failures = 0;

void expect(bool cond, const char* msg) {
    if (!cond) {
        std::fprintf(stderr, "[FAIL] %s\n", msg);
        ++g_failures;
    }
}

AeSceneVertex makeVert(float x, float y, float z, AeMaterialId mat_id) {
    AeSceneVertex v{};
    v.pos[0] = x; v.pos[1] = y; v.pos[2] = z;
    v.norm[1] = 1.0f;
    v.tangent[0] = 1.0f; v.tangent[3] = 1.0f;
    v.material_id = mat_id;
    v.roughness = 0.5f;
    v.metallic = 0.2f;
    v.contact_ao = 1.0f;
    return v;
}

void testThreeByteTrianglePackingRoundtrip() {
    // Two triangles: [0, 1, 2] and [2, 1, 3] => 6 bytes across 2 u32 words:
    //   word[0] = 0x02_02_01_00 (bytes: 0, 1, 2, 2)
    //   word[1] = 0x00_00_03_01 (bytes: 1, 3, 0, 0)
    const uint8_t tri_bytes[6] = {0u, 1u, 2u, 2u, 1u, 3u};
    std::vector<uint32_t> words;
    const uint32_t base = ae::scene::appendPackedMeshletTris(words, tri_bytes, 2u);
    expect(base == 0u, "pack: base_word == 0");
    expect(words.size() == 2u, "pack: 2 triangles occupy 6 bytes => 2 u32 words (NOT 2 words/2 tris 4B-per-tri)");
    expect(words[0] == 0x02020100u, "pack: word[0] == 0x02020100");
    expect(words[1] == 0x00000301u, "pack: word[1] == 0x00000301");

    // Roundtrip every single byte using the exact shader bit-extraction formula
    for (uint32_t b = 0; b < 6u; ++b) {
        const uint8_t got = ae::scene::unpackMeshletTriByte(words, base, b);
        expect(got == tri_bytes[b], "pack: unpacked byte matches input");
    }

    // Appending a second batch starts cleanly at word offset 2
    const uint8_t tri_bytes2[3] = {4u, 5u, 6u};
    const uint32_t base2 = ae::scene::appendPackedMeshletTris(words, tri_bytes2, 1u);
    expect(base2 == 2u, "pack: second batch base_word == 2");
    expect(words.size() == 3u, "pack: total words == 3");
    expect(words[2] == 0x00060504u, "pack: word[2] == 0x00060504");
}

void testMultiActorBaseVertexAndMaterials() {
    ae::scene::SceneFramePacket pkt;
    AeSceneCamera cam{};
    cam.position[0] = 0.0f; cam.position[1] = 4.0f; cam.position[2] = -6.0f;
    cam.target[0] = 5.0f;   cam.target[1] = 0.0f;   cam.target[2] = 0.0f;
    cam.up[1] = 1.0f;
    cam.fov_y_deg = 45.0f;
    cam.z_near = 0.1f; cam.z_far = 100.0f;
    cam.width = 640u; cam.height = 360u;
    cam.aspect = 640.0f / 360.0f;
    pkt.beginFrame(1u, 1u, 0.016f, 0.016f, cam);

    // Two distinct data-driven PBR materials (non-zero IDs 10 and 20)
    AeMaterialDesc mat_a{};
    mat_a.material_id = 10u;
    mat_a.base_color[0] = 0.8f; mat_a.base_color[1] = 0.1f; mat_a.base_color[2] = 0.1f; mat_a.base_color[3] = 1.0f;
    mat_a.roughness = 0.35f; mat_a.metallic = 0.85f;
    pkt.addMaterial(mat_a);

    AeMaterialDesc mat_b{};
    mat_b.material_id = 20u;
    mat_b.base_color[0] = 0.1f; mat_b.base_color[1] = 0.2f; mat_b.base_color[2] = 0.9f; mat_b.base_color[3] = 1.0f;
    mat_b.roughness = 0.70f; mat_b.metallic = 0.05f;
    pkt.addMaterial(mat_b);

    // Actor A at X ~ 0.0 (4 vertices, 2 triangles: [0,1,2], [2,1,3], material 10)
    std::vector<AeSceneVertex> verts_a = {
        makeVert(0.0f, 0.0f, 0.0f, 10u),
        makeVert(1.0f, 0.0f, 0.0f, 10u),
        makeVert(0.0f, 1.0f, 0.0f, 10u),
        makeVert(1.0f, 1.0f, 0.0f, 10u)
    };
    std::vector<uint32_t> idx_a = {0u, 1u, 2u, 2u, 1u, 3u};

    // Actor B at X ~ 100.0 (4 vertices, LOCAL indices [0,1,2], [2,1,3], material 20)
    std::vector<AeSceneVertex> verts_b = {
        makeVert(100.0f, 0.0f, 0.0f, 20u),
        makeVert(101.0f, 0.0f, 0.0f, 20u),
        makeVert(100.0f, 1.0f, 0.0f, 20u),
        makeVert(101.0f, 1.0f, 0.0f, 20u)
    };
    std::vector<uint32_t> idx_b = {0u, 1u, 2u, 2u, 1u, 3u};

    const float root_a[3] = {0.0f, 0.0f, 0.0f};
    const float bound_a[4] = {0.5f, 0.5f, 0.0f, 1.0f};
    const float root_b[3] = {100.0f, 0.0f, 0.0f};
    const float bound_b[4] = {100.5f, 0.5f, 0.0f, 1.0f};

    pkt.addRawActor(1u, verts_a, idx_a, {}, 0u, root_a, 0.0f, bound_a);
    pkt.addRawActor(2u, verts_b, idx_b, {}, 0u, root_b, 0.0f, bound_b);

    // Verify serialize -> deserialize roundtrip preserves base_vertex, materials, and support contacts
    AeSupportContact sc{};
    sc.entity_id = 2u;
    sc.effector_id = 3u;
    sc.support_id = 7u;
    sc.contact_pos[0] = 100.5f; sc.contact_pos[1] = 0.0f; sc.contact_pos[2] = 0.0f;
    sc.vertical_err_mm = 0.1f;
    sc.normal[0] = 0.0f; sc.normal[1] = 1.0f; sc.normal[2] = 0.0f;
    sc.expected_interval_s = 0.5f;
    sc.flags = AE_SUPPORT_CONTACT_ACTIVE;
    pkt.addSupportContact(sc);

    std::vector<uint8_t> bytes;
    std::string err;
    expect(pkt.serialize(bytes, err), "packet serialize succeeded");

    ae::scene::SceneFramePacket rt;
    expect(ae::scene::SceneFramePacket::deserialize(bytes.data(), bytes.size(), rt, err),
           "packet deserialize succeeded");
    expect(rt.actors.size() == 2u, "2 actors roundtripped");
    expect(rt.materials.size() == 2u, "2 PBR materials roundtripped");
    expect(rt.support_contacts.size() == 1u, "N-point support contact roundtripped");
    expect(rt.support_contacts[0].entity_id == 2u && rt.support_contacts[0].effector_id == 3u,
           "support contact entity/effector IDs intact");

    // Verify GfxBridgePacket: Actor B's meshlets & indices resolve strictly to X >= 100.0 & mat 20!
    ae::scene::GfxBridgePacket gfx;
    ae::scene::exportToGfxBridge(rt, gfx);

    expect(gfx.actor_ranges.size() == 2u, "gfx: 2 actor draw ranges");
    expect(gfx.actor_ranges[0].base_vertex == 0u, "gfx: actor A base_vertex == 0");
    expect(gfx.actor_ranges[1].base_vertex == 4u, "gfx: actor B base_vertex == 4");
    expect(gfx.actor_ranges[0].material_id == 10u, "gfx: actor A material_id == 10");
    expect(gfx.actor_ranges[1].material_id == 20u, "gfx: actor B material_id == 20");
    expect(gfx.meshlets.size() == 2u, "gfx: 2 separate meshlets (one per actor)");

    // Check every triangle vertex decoded from Actor B's meshlet via 3-byte unpacking
    const auto& mb = gfx.meshlets[gfx.actor_ranges[1].meshlet_offset];
    expect(mb.tri_count == 2u, "gfx: actor B meshlet has 2 tris");
    for (uint32_t t = 0; t < mb.tri_count; ++t) {
        for (uint32_t k = 0; k < 3u; ++k) {
            const uint8_t lv = ae::scene::unpackMeshletTriByte(gfx.meshlet_tris_packed, mb.tri_word_offset, t * 3u + k);
            const uint32_t gv = gfx.meshlet_vertices[mb.vertex_offset + lv];
            expect(gv >= 4u && gv < 8u, "gfx: actor B decoded global vertex index in [4..7] (never Actor A!)");
            expect(gfx.vertices[gv].px >= 99.5f, "gfx: actor B decoded vertex X >= 100.0");
            expect(static_cast<uint32_t>(gfx.vertices[gv].mat_id) == 20u, "gfx: actor B decoded vertex mat_id == 20");
        }
    }

    // Verify RtGfxBridgePacket also preserves rebased indices and non-zero material IDs
    ae::scene::RtGfxBridgePacket rt_gfx;
    ae::scene::exportToRtGfxBridge(rt, rt_gfx);
    expect(rt_gfx.vertices.size() == 8u, "rt_gfx: 8 vertices");
    expect(rt_gfx.indices.size() == 12u, "rt_gfx: 12 globally rebased indices");
    for (size_t i = 0; i < 6u; ++i) {
        expect(rt_gfx.indices[i] < 4u, "rt_gfx: actor A indices in [0..3]");
        expect(rt_gfx.vertices[rt_gfx.indices[i]].mat_id == 10u, "rt_gfx: actor A mat_id == 10");
    }
    for (size_t i = 6u; i < 12u; ++i) {
        expect(rt_gfx.indices[i] >= 4u && rt_gfx.indices[i] < 8u, "rt_gfx: actor B indices in [4..7]");
        expect(rt_gfx.vertices[rt_gfx.indices[i]].mat_id == 20u, "rt_gfx: actor B mat_id == 20");
        expect(rt_gfx.vertices[rt_gfx.indices[i]].pos[0] >= 99.5f, "rt_gfx: actor B vertex X >= 100.0");
    }

    // Verify zero material ID is never passed through (reassigned to AE_MATERIAL_ID_DEFAULT_ACTOR)
    ae::scene::SceneFramePacket zero_mat_pkt;
    zero_mat_pkt.beginFrame(2u, 2u, 0.032f, 0.016f, cam);
    std::vector<AeSceneVertex> zverts = {
        makeVert(0.0f, 0.0f, 0.0f, AE_MATERIAL_ID_INVALID),
        makeVert(1.0f, 0.0f, 0.0f, AE_MATERIAL_ID_INVALID),
        makeVert(0.0f, 1.0f, 0.0f, AE_MATERIAL_ID_INVALID)
    };
    std::vector<uint32_t> zidx = {0u, 1u, 2u};
    zero_mat_pkt.addRawActor(9u, zverts, zidx, {}, 0u, root_a, 0.0f, bound_a);
    expect(zero_mat_pkt.vertices[0].material_id != AE_MATERIAL_ID_INVALID,
           "material_id 0 collision eliminated (promoted to default non-zero material ID)");
}

void testMultiLayerQuerySurfaceAndNoFakeBlob() {
    // Multi-layer structure: B1..B4 (4 stacked basement floors at -3.5m, -7.0m, -10.5m, -14.0m)
    const auto bldg = ae::scene::GroundField::makeMultiFloorStructure(4u, 3.5f);
    const float origin[3] = {0.0f, 0.0f, 0.0f};
    const float dir[3]    = {0.0f, -1.0f, 0.0f};
    AeSurfaceHit hits[8]{};
    const uint32_t n_hits = bldg.query_surface(origin, dir, 30.0f, hits, 8u);
    expect(n_hits == 4u, "query_surface: 4 floors (B1..B4) returned");
    if (n_hits == 4u) {
        // Sorted nearest-first along ray downward from y=0: B1(-3.5), B2(-7.0), B3(-10.5), B4(-14.0)
        expect(std::fabs(hits[0].hit_pos[1] - (-3.5f))  < 1e-4f, "query_surface: hit 0 at B1 (y=-3.5)");
        expect(std::fabs(hits[1].hit_pos[1] - (-7.0f))  < 1e-4f, "query_surface: hit 1 at B2 (y=-7.0)");
        expect(std::fabs(hits[2].hit_pos[1] - (-10.5f)) < 1e-4f, "query_surface: hit 2 at B3 (y=-10.5)");
        expect(std::fabs(hits[3].hit_pos[1] - (-14.0f)) < 1e-4f, "query_surface: hit 3 at B4 (y=-14.0)");
        expect(hits[0].support_id != hits[1].support_id && hits[1].support_id != hits[2].support_id &&
               hits[2].support_id != hits[3].support_id,
               "query_surface: distinct support_id per floor");
        expect(hits[0].layer_index == 1u && hits[3].layer_index == 4u,
               "query_surface: layer_index B1..B4 == 1..4");
    }

    // Truthful observation: enable_contact_shadow=true must NOT paint a fake 2D blob
    // and MUST mark render_source = AE_RENDER_SOURCE_UNOBSERVED
    ae::scene::SceneFramePacket pkt;
    AeSceneCamera cam{};
    cam.up[1] = 1.0f; cam.width = 128u; cam.height = 128u; cam.aspect = 1.0f;
    pkt.beginFrame(0u, 0u, 0.0f, 1.0f / 60.0f, cam);
    AeFootContactTelemetry ft{};
    ft.actor_id = 1u;
    ft.stance_mask = AE_STANCE_LEFT | AE_STANCE_RIGHT;
    ft.foot_l_lowest_world[0] = -0.15f; ft.foot_l_lowest_world[1] = 0.0f; ft.foot_l_lowest_world[2] = 0.0f;
    ft.foot_r_lowest_world[0] =  0.15f; ft.foot_r_lowest_world[1] = 0.0f; ft.foot_r_lowest_world[2] = 0.0f;
    std::vector<AeSceneVertex> v = {makeVert(0.0f, 0.0f, 0.0f, 1u), makeVert(0.2f, 0.0f, 0.0f, 1u), makeVert(0.0f, 0.2f, 0.0f, 1u)};
    std::vector<uint32_t> ix = {0u, 1u, 2u};
    const float r0[3] = {0.0f, 0.0f, 0.0f};
    const float b0[4] = {0.0f, 0.1f, 0.0f, 0.5f};
    pkt.addRawActor(1u, v, ix, {}, 0u, r0, 0.0f, b0);
    pkt.foot_telemetry.push_back(ft);

    ae::scene::GroundContactObservationFrame obs_on{}, obs_off{};
    ae::scene::renderGroundContactObservation(pkt, bldg, true, 64u, 64u, obs_on, nullptr);
    ae::scene::renderGroundContactObservation(pkt, bldg, false, 64u, 64u, obs_off, nullptr);
    expect(obs_on.render_source == AE_RENDER_SOURCE_UNOBSERVED, "obs: render_source is AE_RENDER_SOURCE_UNOBSERVED");
    expect(obs_on.rgb8 == obs_off.rgb8, "obs: enable_contact_shadow no longer paints a fake 2D blob");
}

} // namespace

int main() {
    testThreeByteTrianglePackingRoundtrip();
    testMultiActorBaseVertexAndMaterials();
    testMultiLayerQuerySurfaceAndNoFakeBlob();
    if (g_failures != 0) {
        std::fprintf(stderr, "test_scene_r0_bridges FAILED (%d failures)\n", g_failures);
        return 1;
    }
    std::printf("test_scene_r0_bridges PASS (all Pillar B + multi-layer surface checks verified)\n");
    return 0;
}
