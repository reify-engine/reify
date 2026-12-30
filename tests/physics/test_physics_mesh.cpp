// Track R1C Pillar B Verification: ae_r1c_physics_mesh_test
// Tests Jolt v5.7.0 Static Triangle Mesh (directly from glTF/GLB import) + Convex Hull +
// Heightfield + Multi-Layer Surface Query (querySurfaceMulti & raycastAll):
//   1. Imports a genuine GLB multi-story 3-floor stairs/bridge + B1~B4 4-layer overlapping structure
//      via ae::geo::importGlbMemory -> extractWorldCollisionMesh -> PhysicsWorld::addStaticTriangleMesh
//   2. Adds Convex Hull pillars (addStaticConvexHull) + wavy Terrain Heightfield (addStaticHeightfield,
//      both 32x32 square and 18x12 non-square padded)
//   3. Verifies B1~B4 4-layer + heightfield overlapping querySurfaceMulti exact height order,
//      normals, body handles, user_ids, triangle_indices, distances + horizontal raycastAll
//   4. Runs 100 dynamic rigid bodies + per-tick querySurfaceMulti for 600 ticks:
//      - 1T == 4T == 8T 0-bit exact determinism (both Layer-A physics hash & querySurfaceMulti hash!)
//      - Tick 300 snapshot -> Tick 600 -> Restore Tick 300 -> Re-run Tick 600: 0-bit exact match!
//      - Atomic topology mismatch rejection for TriangleMesh, ConvexHull, and HeightField (0 bits mutated!)

#include "ae/core/det_math.hpp"
#include "ae/core/hash.hpp"
#include "ae/core/le_codec.hpp"
#include "ae/geo/gltf_importer.hpp"
#include "ae/physics/physics_world.hpp"

#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <iomanip>
#include <sstream>
#include <string>
#include <vector>

using namespace ae::core;
using namespace ae::physics;

namespace {

// Pack raw glTF 2.0 binary GLB containing a 3-story stairs/bridge + B1~B4 4-layer deck level
std::vector<uint8_t> buildMultiLevelArenaGlb(float extraOffset = 0.0f) {
    std::vector<ae::geo::Vec3> verts;
    std::vector<uint32_t>      tris;

    auto addQuadUp = [&](float x0, float x1, float z0, float z1, float y) {
        const uint32_t b = static_cast<uint32_t>(verts.size());
        verts.push_back({x0, y, z0});
        verts.push_back({x0, y, z1});
        verts.push_back({x1, y, z1});
        verts.push_back({x1, y, z0});
        // Counter-clockwise when viewed from +Y -> normal = (0, +1, 0)
        tris.push_back(b + 0); tris.push_back(b + 1); tris.push_back(b + 2);
        tris.push_back(b + 0); tris.push_back(b + 2); tris.push_back(b + 3);
    };

    auto addSlopedRampUp = [&](float x0, float x1, float z0, float y0, float z1, float y1) {
        const uint32_t b = static_cast<uint32_t>(verts.size());
        verts.push_back({x0, y0, z0});
        verts.push_back({x0, y1, z1});
        verts.push_back({x1, y1, z1});
        verts.push_back({x1, y0, z0});
        tris.push_back(b + 0); tris.push_back(b + 1); tris.push_back(b + 2);
        tris.push_back(b + 0); tris.push_back(b + 2); tris.push_back(b + 3);
    };

    // 4 overlapping decks at (x in [-4, 4], z in [-4, 4]): B1 (+6m), B2 (+3m), B3 (0m), B4 (-3m)
    addQuadUp(-4.0f, 4.0f, -4.0f, 4.0f,  6.0f + extraOffset); // B1 / Floor 3 bridge
    addQuadUp(-5.0f, 5.0f, -5.0f, 5.0f,  3.0f);               // B2 / Floor 2
    addQuadUp(-6.0f, 6.0f, -6.0f, 6.0f,  0.0f);               // B3 / Floor 1
    addQuadUp(-7.0f, 7.0f, -7.0f, 7.0f, -3.0f);               // B4 / Basement

    // Connecting stairs (6 steps from y=0 to y=3) + upper ramp bridge (y=3 to y=6)
    for (int s = 0; s < 6; ++s) {
        const float yStep = 0.5f * static_cast<float>(s + 1);
        const float xA = 5.0f + 0.7f * static_cast<float>(s);
        const float xB = xA + 0.75f;
        addQuadUp(xA, xB, -2.0f, 2.0f, yStep);
    }
    addSlopedRampUp(-2.0f, 2.0f, 4.0f, 6.0f, 9.0f, 3.0f);

    std::vector<uint8_t> bin;
    const size_t posBytes = verts.size() * sizeof(ae::geo::Vec3);
    const size_t idxBytes = tris.size() * sizeof(uint32_t);
    bin.resize(posBytes + idxBytes);
    std::memcpy(bin.data(), verts.data(), posBytes);
    std::memcpy(bin.data() + posBytes, tris.data(), idxBytes);
    while ((bin.size() % 4u) != 0u) bin.push_back(0u);

    std::ostringstream js;
    js << "{\"asset\":{\"version\":\"2.0\",\"generator\":\"r1c-physics-arena-glb\"},"
       << "\"scene\":0,\"scenes\":[{\"nodes\":[0]}],"
       << "\"nodes\":[{\"name\":\"multi_level_arena\",\"mesh\":0}],"
       << "\"meshes\":[{\"name\":\"arena_mesh\",\"primitives\":[{\"attributes\":{\"POSITION\":0},\"indices\":1}]}],"
       << "\"buffers\":[{\"byteLength\":" << bin.size() << "}],"
       << "\"bufferViews\":["
       << "{\"buffer\":0,\"byteOffset\":0,\"byteLength\":" << posBytes << ",\"target\":34962},"
       << "{\"buffer\":0,\"byteOffset\":" << posBytes << ",\"byteLength\":" << idxBytes << ",\"target\":34963}],"
       << "\"accessors\":["
       << "{\"bufferView\":0,\"componentType\":5126,\"count\":" << verts.size() << ",\"type\":\"VEC3\"},"
       << "{\"bufferView\":1,\"componentType\":5125,\"count\":" << tris.size() << ",\"type\":\"SCALAR\"}]}";

    std::string jsStr = js.str();
    while ((jsStr.size() % 4u) != 0u) jsStr.push_back(' ');

    const uint32_t totalLen = 12u + 8u + static_cast<uint32_t>(jsStr.size()) + 8u + static_cast<uint32_t>(bin.size());
    std::vector<uint8_t> glb;
    glb.reserve(totalLen);
    auto pushU32 = [&](uint32_t v) {
        glb.push_back(static_cast<uint8_t>(v & 0xFFu));
        glb.push_back(static_cast<uint8_t>((v >> 8) & 0xFFu));
        glb.push_back(static_cast<uint8_t>((v >> 16) & 0xFFu));
        glb.push_back(static_cast<uint8_t>((v >> 24) & 0xFFu));
    };
    pushU32(0x46546C67u);
    pushU32(2u);
    pushU32(totalLen);
    pushU32(static_cast<uint32_t>(jsStr.size()));
    pushU32(0x4E4F534Au);
    glb.insert(glb.end(), jsStr.begin(), jsStr.end());
    pushU32(static_cast<uint32_t>(bin.size()));
    pushU32(0x004E4942u);
    glb.insert(glb.end(), bin.begin(), bin.end());
    return glb;
}

std::vector<Vec3> buildHexPillarHullPoints(float radius, float height) {
    std::vector<Vec3> pts;
    pts.reserve(12);
    for (int i = 0; i < 6; ++i) {
        const float ang = static_cast<float>(i) * (kTwoPi / 6.0f);
        float s = 0.0f, c = 1.0f;
        det_sincos(ang, s, c);
        pts.push_back({c * radius, 0.0f,   s * radius});
        pts.push_back({c * radius, height, s * radius});
    }
    return pts;
}

std::vector<f32> buildTerrainSamples(u32 gw, u32 gh, float bump = 0.0f) {
    std::vector<f32> samples(static_cast<usize>(gw) * gh, 0.0f);
    for (u32 z = 0; z < gh; ++z) {
        for (u32 x = 0; x < gw; ++x) {
            float sx = 0.0f, cx = 1.0f, sz = 0.0f, cz = 1.0f;
            det_sincos(static_cast<f32>(x) * 0.25f, sx, cx);
            det_sincos(static_cast<f32>(z) * 0.25f, sz, cz);
            samples[static_cast<usize>(z) * gw + x] = 0.4f * sx * cz + ((x == 5 && z == 5) ? bump : 0.0f);
        }
    }
    return samples;
}

u64 hashSurfaceHits(const std::vector<SurfaceHit>& hits) {
    std::vector<u8> buf;
    buf.reserve(hits.size() * 48 + 8);
    LeWriter w(buf);
    w.write_u32(static_cast<u32>(hits.size()));
    for (const auto& h : hits) {
        w.write_u32(h.body.index);
        w.write_u32(h.body.generation);
        w.write_u64(h.user_id);
        w.write_f32(h.hit_y);
        w.write_f32(h.distance);
        w.write_f32(h.normal.x);
        w.write_f32(h.normal.y);
        w.write_f32(h.normal.z);
        w.write_u32(h.triangle_index);
    }
    return xxh3_64(buf.data(), buf.size(), 0x5155455259344CULL);
}

struct SimResult {
    bool ok = false;
    u64  final_phys_hash  = 0;
    u64  query_chain_hash = 0;
    u64  rb_phys_hash     = 0;
    u64  rb_query_hash    = 0;
    bool rollback_match   = false;
    f64  elapsed_ms       = 0.0;
    u32  multi_layer_hits = 0;
    u32  horiz_ray_hits   = 0;
    bool layer_order_ok   = false;
    bool hf_height_ok     = false;
    bool non_sq_hf_ok     = false;
};

SimResult runArenaSimulation(u32 num_threads, bool test_rollback) {
    SimResult res{};

    // 1. Import GLB -> extract world collision mesh -> PhysicsWorld::addStaticTriangleMesh
    const auto glbBytes = buildMultiLevelArenaGlb(0.0f);
    const ae::geo::ImportedGltfAsset glb = ae::geo::importGlbMemory(glbBytes.data(), glbBytes.size(), "arena.glb");
    if (!glb.ok) return res;

    std::vector<ae::geo::Vec3> geoVerts;
    std::vector<uint32_t>      geoIndices;
    ae::geo::extractWorldCollisionMesh(glb, geoVerts, geoIndices);
    std::vector<Vec3> physVerts(geoVerts.size());
    for (size_t i = 0; i < geoVerts.size(); ++i) {
        physVerts[i] = {geoVerts[i].x, geoVerts[i].y, geoVerts[i].z};
    }

    PhysicsWorld pw;
    PhysicsWorldConfig cfg{};
    cfg.num_threads = num_threads;
    cfg.max_bodies  = 2048;
    if (!pw.init(cfg)) return res;

    constexpr u64 kArenaMeshUid = 1001ULL;
    constexpr u64 kPillarBaseUid = 2000ULL;
    constexpr u64 kTerrainUid   = 3001ULL;
    constexpr u64 kSideTerrainUid = 3002ULL;

    const BodyHandle meshBody = pw.addStaticTriangleMesh(physVerts, geoIndices, StaticTransform{}, kArenaMeshUid);
    if (!meshBody.valid() || pw.get_body_user_id(meshBody) != kArenaMeshUid) return res;

    // 2. Add 4 Static Convex Hull pillars (rotated & scaled)
    const auto pillarPts = buildHexPillarHullPoints(0.6f, 4.0f);
    const Vec3 pillarPos[4] = {
        {-2.5f, 0.0f,  0.0f},
        { 0.0f, 0.0f,  0.0f},
        { 2.5f, 0.0f,  0.0f},
        { 5.0f, 0.0f,  0.0f}
    };
    for (int i = 0; i < 4; ++i) {
        StaticTransform tr{};
        tr.pos   = pillarPos[i];
        tr.rot   = Quat::from_axis_angle({0.0f, 1.0f, 0.0f}, static_cast<f32>(i) * 0.35f);
        tr.scale = {1.0f, 1.0f, 1.0f};
        const BodyHandle hb = pw.addStaticConvexHull(pillarPts, tr, kPillarBaseUid + static_cast<u64>(i));
        if (!hb.valid()) return res;
    }

    // 3. Add 32x32 wavy Terrain Heightfield underneath the B1..B4 structure (y around -6.5m)
    const u32 kHfW = 32, kHfH = 32;
    const auto hfSamples = buildTerrainSamples(kHfW, kHfH);
    const Vec3 hfScale{1.0f, 1.0f, 1.0f};
    const Vec3 hfOffset{-16.0f, -6.5f, -16.0f};
    const BodyHandle hfBody = pw.addStaticHeightfield(hfSamples, kHfW, kHfH, hfScale, hfOffset, kTerrainUid);
    if (!hfBody.valid()) return res;

    // Also test non-square heightfield (18x12) off to the side
    const auto nonSqSamples = buildTerrainSamples(18, 12);
    const BodyHandle nonSqBody = pw.addStaticHeightfield(nonSqSamples, 18, 12, {0.5f, 1.0f, 0.5f}, {20.0f, -2.0f, -3.0f}, kSideTerrainUid);
    if (!nonSqBody.valid()) return res;

    // 4. Spawn 100 dynamic rigid bodies across all 3 levels, stairs, and heightfield
    std::vector<BodyHandle> dynBodies;
    dynBodies.reserve(100);
    for (int i = 0; i < 100; ++i) {
        const int col = i % 10;
        const int row = i / 10;
        const f32 x = -3.2f + static_cast<f32>(col) * 0.72f;
        const f32 z = -3.2f + static_cast<f32>(row) * 0.72f;
        const f32 y = (i % 3 == 0) ? 7.2f : ((i % 3 == 1) ? 4.2f : 1.2f);
        if ((i & 1) == 0) {
            dynBodies.push_back(pw.add_dynamic_box({x, y, z}, {0.18f, 0.18f, 0.18f}, 8.0f, false));
        } else {
            dynBodies.push_back(pw.add_dynamic_sphere({x, y, z}, 0.18f, 6.0f, false));
        }
    }

    pw.optimize_broad_phase();

    // 5. Verify B1~B4 4-layer + heightfield overlapping querySurfaceMulti at (x=1.25, z=1.25)
    //    (avoids the pillars on z=0 so it cleanly pierces B1=+6, B2=+3, B3=0, B4=-3, Terrain~-6.5)
    const auto multiHits = pw.querySurfaceMulti(1.25f, 1.25f, 12.0f, -12.0f, true);
    res.multi_layer_hits = static_cast<u32>(multiHits.size());
    if (multiHits.size() == 5) {
        const f32 expY[4] = {6.0f, 3.0f, 0.0f, -3.0f};
        bool ok = true;
        for (size_t i = 0; i < 4; ++i) {
            if (std::fabs(multiHits[i].hit_y - expY[i]) > 1e-3f) ok = false;
            if (multiHits[i].normal.y < 0.99f) ok = false;
            if (multiHits[i].user_id != kArenaMeshUid) ok = false;
            if (multiHits[i].triangle_index == 0xFFFFFFFFu) ok = false;
            if (std::fabs(multiHits[i].distance - (12.0f - multiHits[i].hit_y)) > 1e-3f) ok = false;
        }
        // 5th hit = heightfield underneath!
        if (multiHits[4].user_id != kTerrainUid || multiHits[4].hit_y > -5.5f || multiHits[4].hit_y < -7.5f) {
            ok = false;
        }
        // Strictly descending height
        for (size_t i = 1; i < multiHits.size(); ++i) {
            if (!(multiHits[i - 1].hit_y > multiHits[i].hit_y)) ok = false;
        }
        res.layer_order_ok = ok;
    }

    // Verify exact heightfield sample accuracy at grid vertex (x=-10, z=-10 -> gx=6, gz=6)
    const auto hfProbe = pw.querySurfaceMulti(-10.0f, -10.0f, 5.0f, -12.0f, true);
    if (!hfProbe.empty()) {
        const f32 expHfY = hfOffset.y + hfSamples[6u * kHfW + 6u];
        res.hf_height_ok = (hfProbe[0].user_id == kTerrainUid) &&
                           (std::fabs(hfProbe[0].hit_y - expHfY) < 0.01f);
    }

    // Verify non-square heightfield (hit inside [20..28.5, -3..2.5], miss outside!)
    const auto nsIn  = pw.querySurfaceMulti(22.0f, 0.0f, 5.0f, -10.0f, true);
    const auto nsOut = pw.querySurfaceMulti(22.0f, 5.0f, 5.0f, -10.0f, true); // z=5 > 2.5 -> cNoCollisionValue!
    res.non_sq_hf_ok = (nsIn.size() == 1 && nsIn[0].user_id == kSideTerrainUid) && nsOut.empty();

    // Verify horizontal raycastAll piercing all 4 convex hull pillars along z=0, y=1.5
    const auto horizHits = pw.raycastAll({-8.0f, 1.5f, 0.0f}, {1.0f, 0.0f, 0.0f}, 20.0f, true);
    res.horiz_ray_hits = static_cast<u32>(horizHits.size());
    bool horizOk = (horizHits.size() == 4);
    for (size_t i = 0; i < horizHits.size(); ++i) {
        if (horizHits[i].user_id != kPillarBaseUid + static_cast<u64>(i)) horizOk = false;
        if (i > 0 && !(horizHits[i - 1].distance < horizHits[i].distance)) horizOk = false;
    }

    // 6. Run 600 ticks of 100 dynamic bodies + per-tick multi-layer queries (with optional tick-300 rollback!)
    constexpr u32 kTotalTicks = 600;
    constexpr u32 kSnapTick   = 300;
    constexpr f32 kDt         = 1.0f / 60.0f;

    StateHashChain queryChain{};
    PhysicsSnapshot snap300{};
    StateHashChain  queryChainAt300{};

    const auto t0 = std::chrono::steady_clock::now();
    auto stepTick = [&](u32 t, StateHashChain& qChain) {
        if (t % 40 == 0) {
            const usize idx = static_cast<usize>((t * 7u) % dynBodies.size());
            (void)pw.apply_impulse(dynBodies[idx], {12.0f, 18.0f, -9.0f});
        }
        pw.step(kDt);
        const f32 qx = -2.0f + static_cast<f32>(t % 9u) * 0.5f;
        const f32 qz = -2.0f + static_cast<f32>((t / 9u) % 9u) * 0.5f;
        const auto qh = pw.querySurfaceMulti(qx, qz, 12.0f, -12.0f, false);
        (void)qChain.push(t, hashSurfaceHits(qh));
    };

    for (u32 t = 0; t < kTotalTicks; ++t) {
        if (test_rollback && t == kSnapTick) {
            if (!pw.save_snapshot(snap300)) return res;
            queryChainAt300 = queryChain;
        }
        stepTick(t, queryChain);
    }
    const auto t1 = std::chrono::steady_clock::now();

    res.elapsed_ms       = std::chrono::duration<f64, std::milli>(t1 - t0).count();
    res.final_phys_hash  = pw.compute_layer_a_hash();
    res.query_chain_hash = queryChain.chain_hash;

    if (test_rollback) {
        if (!pw.restore_snapshot(snap300)) return res;
        StateHashChain rbChain = queryChainAt300;
        for (u32 t = kSnapTick; t < kTotalTicks; ++t) {
            stepTick(t, rbChain);
        }
        res.rb_phys_hash   = pw.compute_layer_a_hash();
        res.rb_query_hash  = rbChain.chain_hash;
        res.rollback_match = (res.rb_phys_hash == res.final_phys_hash) &&
                             (res.rb_query_hash == res.query_chain_hash);
    } else {
        res.rollback_match = true;
    }

    res.ok = res.layer_order_ok && res.hf_height_ok && res.non_sq_hf_ok &&
             horizOk && res.rollback_match && (res.final_phys_hash != 0ULL);
    return res;
}

bool testAtomicShapeTopologyRejection() {
    auto buildWorld = [](float meshOffset, float hullRadius, float hfBump, PhysicsWorld& pw) -> bool {
        if (!pw.init({})) return false;
        const auto glbBytes = buildMultiLevelArenaGlb(meshOffset);
        const auto glb = ae::geo::importGlbMemory(glbBytes.data(), glbBytes.size(), "topo.glb");
        if (!glb.ok) return false;
        std::vector<ae::geo::Vec3> gv;
        std::vector<uint32_t> gi;
        ae::geo::extractWorldCollisionMesh(glb, gv, gi);
        std::vector<Vec3> pv(gv.size());
        for (size_t i = 0; i < gv.size(); ++i) pv[i] = {gv[i].x, gv[i].y, gv[i].z};
        if (!pw.addStaticTriangleMesh(pv, gi, {}, 1001ULL).valid()) return false;
        if (!pw.addStaticConvexHull(buildHexPillarHullPoints(hullRadius, 3.0f), {}, 2001ULL).valid()) return false;
        if (!pw.addStaticHeightfield(buildTerrainSamples(16, 16, hfBump), 16, 16, {1,1,1}, {-8,-6,-8}, 3001ULL).valid()) return false;
        (void)pw.add_dynamic_box({0.0f, 8.0f, 0.0f}, {0.3f, 0.3f, 0.3f}, 10.0f, false);
        pw.optimize_broad_phase();
        pw.step(1.0f / 60.0f);
        return true;
    };

    PhysicsWorld src;
    if (!buildWorld(0.0f, 0.6f, 0.0f, src)) return false;
    const u64 hSrc = src.compute_layer_a_hash();
    PhysicsSnapshot snap{};
    if (!src.save_snapshot(snap)) return false;

    auto verifyReject = [&](float meshOff, float hullR, float hfB) -> bool {
        PhysicsWorld dst;
        if (!buildWorld(meshOff, hullR, hfB, dst)) return false;
        const u64 hBefore = dst.compute_layer_a_hash();
        PhysicsSnapshot sBefore{}, sAfter{};
        if (!dst.save_snapshot(sBefore)) return false;
        // Strict mode must reject topology mismatch with 0-bit mutation
        if (dst.restore_snapshot(snap, nullptr, false)) return false;
        if (!dst.save_snapshot(sAfter)) return false;
        if ((dst.compute_layer_a_hash() != hBefore) || (sBefore.bytes != sAfter.bytes)) return false;
        // Default U3 mode must rebuild mesh/hull/heightfield topology & restore 0-bit identical Layer A hash
        if (!dst.restore_snapshot(snap)) return false;
        return dst.compute_layer_a_hash() == hSrc;
    };

    const bool rejMesh = verifyReject(0.05f, 0.6f, 0.0f);
    const bool rejHull = verifyReject(0.0f, 0.7f, 0.0f);
    const bool rejHf   = verifyReject(0.0f, 0.6f, 0.1f);
    return rejMesh && rejHull && rejHf;
}

} // namespace

int main() {
    const SimResult r1 = runArenaSimulation(1, true);
    const SimResult r4 = runArenaSimulation(4, false);
    const SimResult r8 = runArenaSimulation(8, false);

    const bool mtMatch = r1.ok && r4.ok && r8.ok &&
                         (r1.final_phys_hash == r4.final_phys_hash) &&
                         (r1.final_phys_hash == r8.final_phys_hash) &&
                         (r1.query_chain_hash == r4.query_chain_hash) &&
                         (r1.query_chain_hash == r8.query_chain_hash);

    const bool atomicTopoRejectOk = testAtomicShapeTopologyRejection();
    const bool allOk = mtMatch && r1.rollback_match && atomicTopoRejectOk;

    std::printf(
        "{\"test\":\"ae_r1c_physics_mesh_test\","
        "\"dynamic_bodies\":100,\"ticks\":600,"
        "\"multi_layer_hits\":%u,\"layer_order_ok\":%s,"
        "\"horiz_pillar_hits\":%u,\"hf_height_ok\":%s,\"non_sq_hf_ok\":%s,"
        "\"jolt_1t_4t_8t_match\":%s,"
        "\"ms\":{\"1T\":%.3f,\"4T\":%.3f,\"8T\":%.3f},"
        "\"rollback_300_to_600_match\":%s,"
        "\"atomic_topo_reject_mesh_hull_hf\":%s,"
        "\"phys_hash_xxh3\":\"0x%016llx\","
        "\"rb_phys_hash_xxh3\":\"0x%016llx\","
        "\"query_chain_hash_xxh3\":\"0x%016llx\","
        "\"rb_query_chain_hash_xxh3\":\"0x%016llx\","
        "\"ok\":%s}\n",
        r1.multi_layer_hits, r1.layer_order_ok ? "true" : "false",
        r1.horiz_ray_hits, r1.hf_height_ok ? "true" : "false", r1.non_sq_hf_ok ? "true" : "false",
        mtMatch ? "true" : "false",
        r1.elapsed_ms, r4.elapsed_ms, r8.elapsed_ms,
        r1.rollback_match ? "true" : "false",
        atomicTopoRejectOk ? "true" : "false",
        static_cast<unsigned long long>(r1.final_phys_hash),
        static_cast<unsigned long long>(r1.rb_phys_hash),
        static_cast<unsigned long long>(r1.query_chain_hash),
        static_cast<unsigned long long>(r1.rb_query_hash),
        allOk ? "true" : "false"
    );
    return allOk ? 0 : 1;
}
