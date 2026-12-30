// tests/r4_platform/ae_r4a_physics_tick_parity.cpp
// Track R4-A Pillar B: Honest Per-Tick (tick 1..600) Zone B Physics ON (`Jolt v5.7.0` + `Recast/Detour`)
// Determinism & Cross-ISA (`x86_64` <-> `ARM64`) Measurement Harness.
//
// Measures TWO workloads tick-by-tick (ticks 1..600) with zero smoothing or hiding:
//   1. Arena100: Exact `ae_r1c_physics_mesh_test` workload (GLB multi-level B1~B4 triangle mesh +
//      4 rotated convex hull pillars + 32x32 & 18x12 heightfields + 100 dynamic bodies x 600 ticks +
//      per-tick `querySurfaceMulti` + 1T==4T==8T + 300->600 rollback).
//   2. Stress1000x100: Full-scale Zone B stress workload (1,000 dynamic rigid bodies colliding in a
//      walled arena with convex hull obstacles + 100 Recast/Detour `dtCrowd` agents navigating a
//      baked navmesh for 600 ticks + 1T==4T==8T + 300->600 unified Physics+Nav rollback).
//
// CLI:
//   ae_r4a_physics_tick_parity [--dump-ticks <dir>] [--compare-ticks <ref_dir>]

#include "ae/core/det_math.hpp"
#include "ae/core/hash.hpp"
#include "ae/core/le_codec.hpp"
#include "ae/geo/gltf_importer.hpp"
#include "ae/physics/nav_world.hpp"
#include "ae/physics/physics_world.hpp"

#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <sstream>
#include <string>
#include <vector>

using namespace ae::core;
using namespace ae::physics;
namespace fs = std::filesystem;

namespace {

constexpr u32 kTotalTicks = 600u;
constexpr u32 kSnapTick   = 300u;
constexpr f32 kDt         = 1.0f / 60.0f;

std::vector<uint8_t> buildMultiLevelArenaGlb() {
    std::vector<ae::geo::Vec3> verts;
    std::vector<uint32_t>      tris;

    auto addQuadUp = [&](float x0, float x1, float z0, float z1, float y) {
        const uint32_t b = static_cast<uint32_t>(verts.size());
        verts.push_back({x0, y, z0});
        verts.push_back({x0, y, z1});
        verts.push_back({x1, y, z1});
        verts.push_back({x1, y, z0});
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

    addQuadUp(-4.0f, 4.0f, -4.0f, 4.0f,  6.0f);
    addQuadUp(-5.0f, 5.0f, -5.0f, 5.0f,  3.0f);
    addQuadUp(-6.0f, 6.0f, -6.0f, 6.0f,  0.0f);
    addQuadUp(-7.0f, 7.0f, -7.0f, 7.0f, -3.0f);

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

std::vector<f32> buildTerrainSamples(u32 gw, u32 gh) {
    std::vector<f32> samples(static_cast<usize>(gw) * gh, 0.0f);
    for (u32 z = 0; z < gh; ++z) {
        for (u32 x = 0; x < gw; ++x) {
            float sx = 0.0f, cx = 1.0f, sz = 0.0f, cz = 1.0f;
            det_sincos(static_cast<f32>(x) * 0.25f, sx, cx);
            det_sincos(static_cast<f32>(z) * 0.25f, sz, cz);
            samples[static_cast<usize>(z) * gw + x] = 0.4f * sx * cz;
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

struct TickPair {
    u32 tick = 0; // 1-based tick index (1..600)
    u64 a    = 0; // phys_hash
    u64 b    = 0; // query_hash or nav_hash
};

struct WorkloadResult {
    bool                  ok = false;
    u64                   final_a = 0;
    u64                   final_b = 0;
    u64                   chain_a = 0;
    u64                   chain_b = 0;
    bool                  rollback_match = false;
    f64                   elapsed_ms = 0.0;
    std::vector<TickPair> ticks;
};

WorkloadResult runArena100(u32 num_threads, bool record_ticks, bool test_rollback) {
    WorkloadResult res{};
    const auto glbBytes = buildMultiLevelArenaGlb();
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

    if (!pw.addStaticTriangleMesh(physVerts, geoIndices, StaticTransform{}, 1001ULL).valid()) return res;

    const auto pillarPts = buildHexPillarHullPoints(0.6f, 4.0f);
    const Vec3 pillarPos[4] = {
        {-2.5f, 0.0f, 0.0f}, {0.0f, 0.0f, 0.0f}, {2.5f, 0.0f, 0.0f}, {5.0f, 0.0f, 0.0f}
    };
    for (int i = 0; i < 4; ++i) {
        StaticTransform tr{};
        tr.pos   = pillarPos[i];
        tr.rot   = Quat::from_axis_angle({0.0f, 1.0f, 0.0f}, static_cast<f32>(i) * 0.35f);
        tr.scale = {1.0f, 1.0f, 1.0f};
        if (!pw.addStaticConvexHull(pillarPts, tr, 2000ULL + static_cast<u64>(i)).valid()) return res;
    }

    const auto hfSamples = buildTerrainSamples(32, 32);
    if (!pw.addStaticHeightfield(hfSamples, 32, 32, {1.0f, 1.0f, 1.0f}, {-16.0f, -6.5f, -16.0f}, 3001ULL).valid()) return res;
    const auto nonSqSamples = buildTerrainSamples(18, 12);
    if (!pw.addStaticHeightfield(nonSqSamples, 18, 12, {0.5f, 1.0f, 0.5f}, {20.0f, -2.0f, -3.0f}, 3002ULL).valid()) return res;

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

    StateHashChain physChain{};
    StateHashChain queryChain{};
    PhysicsSnapshot snap300{};
    StateHashChain  physChain300{};
    StateHashChain  queryChain300{};
    if (record_ticks) res.ticks.reserve(kTotalTicks);

    auto stepTick = [&](u32 t, StateHashChain& pCh, StateHashChain& qCh, bool capture) {
        if (t % 40u == 0u) {
            const usize idx = static_cast<usize>((t * 7u) % dynBodies.size());
            (void)pw.apply_impulse(dynBodies[idx], {12.0f, 18.0f, -9.0f});
        }
        pw.step(kDt);
        const f32 qx = -2.0f + static_cast<f32>(t % 9u) * 0.5f;
        const f32 qz = -2.0f + static_cast<f32>((t / 9u) % 9u) * 0.5f;
        const auto qh = pw.querySurfaceMulti(qx, qz, 12.0f, -12.0f, false);
        const u64 qHash = hashSurfaceHits(qh);
        const u64 pHash = pw.compute_layer_a_hash();
        (void)pCh.push(t, pHash);
        (void)qCh.push(t, qHash);
        if (capture) res.ticks.push_back({t + 1u, pHash, qHash});
    };

    const auto t0 = std::chrono::steady_clock::now();
    for (u32 t = 0; t < kTotalTicks; ++t) {
        if (test_rollback && t == kSnapTick) {
            if (!pw.save_snapshot(snap300)) return res;
            physChain300  = physChain;
            queryChain300 = queryChain;
        }
        stepTick(t, physChain, queryChain, record_ticks);
    }
    const auto t1 = std::chrono::steady_clock::now();

    res.elapsed_ms = std::chrono::duration<f64, std::milli>(t1 - t0).count();
    res.final_a    = pw.compute_layer_a_hash();
    res.final_b    = queryChain.chain_hash;
    res.chain_a    = physChain.chain_hash;
    res.chain_b    = queryChain.chain_hash;

    if (test_rollback) {
        if (!pw.restore_snapshot(snap300)) return res;
        StateHashChain rbP = physChain300;
        StateHashChain rbQ = queryChain300;
        for (u32 t = kSnapTick; t < kTotalTicks; ++t) {
            stepTick(t, rbP, rbQ, false);
        }
        res.rollback_match = (pw.compute_layer_a_hash() == res.final_a) &&
                             (rbP.chain_hash == res.chain_a) &&
                             (rbQ.chain_hash == res.chain_b);
    } else {
        res.rollback_match = true;
    }

    res.ok = res.rollback_match && (res.final_a != 0ULL) && (res.final_b != 0ULL);
    return res;
}

WorkloadResult runStress1000Bodies100Agents(u32 num_threads, bool record_ticks, bool test_rollback) {
    WorkloadResult res{};

    PhysicsWorld pw;
    PhysicsWorldConfig cfg{};
    cfg.num_threads = num_threads;
    cfg.max_bodies  = 4096;
    if (!pw.init(cfg)) return res;

    const f32 half_ext = 28.0f;
    pw.build_perimeter_walls(half_ext, 8.0f);

    const auto pillarPts = buildHexPillarHullPoints(1.2f, 5.0f);
    const Vec3 obsPos[4] = {{-8.0f, 0.0f, -8.0f}, {8.0f, 0.0f, -8.0f}, {-8.0f, 0.0f, 8.0f}, {8.0f, 0.0f, 8.0f}};
    for (int i = 0; i < 4; ++i) {
        StaticTransform tr{};
        tr.pos = obsPos[i];
        tr.rot = Quat::from_axis_angle({0.0f, 1.0f, 0.0f}, static_cast<f32>(i) * 0.5f);
        if (!pw.addStaticConvexHull(pillarPts, tr, 9000ULL + static_cast<u64>(i)).valid()) return res;
    }

    const CharHandle hero = pw.add_character({0.0f, 1.1f, -14.0f}, 0.45f, 0.65f, 80.0f);

    std::vector<BodyHandle> dynBodies;
    dynBodies.reserve(1000);
    for (int i = 0; i < 1000; ++i) {
        const int gx = i % 10;
        const int gz = (i / 10) % 10;
        const int gy = i / 100; // 0..9
        const f32 x = -5.4f + static_cast<f32>(gx) * 1.2f + static_cast<f32>(gy & 1) * 0.15f;
        const f32 z = -5.4f + static_cast<f32>(gz) * 1.2f;
        const f32 y = 1.0f + static_cast<f32>(gy) * 0.95f;
        if ((i & 1) == 0) {
            dynBodies.push_back(pw.add_dynamic_box({x, y, z}, {0.32f, 0.32f, 0.32f}, 12.0f, false));
        } else {
            dynBodies.push_back(pw.add_dynamic_sphere({x, y, z}, 0.32f, 10.0f, false));
        }
    }
    pw.optimize_broad_phase();

    NavWorld nav;
    const ObstacleFieldMesh navMesh = generate_obstacle_field_mesh(half_ext, 5);
    const NavBakeStats bstats = nav.bake_from_mesh(navMesh.verts.data(), navMesh.verts.size() / 3u,
                                                   navMesh.tris.data(), navMesh.tris.size() / 3u);
    if (!bstats.ok || !nav.init_crowd(128, 0.6f)) return res;

    std::vector<i32> agents;
    agents.reserve(100);
    for (int i = 0; i < 100; ++i) {
        const f32 ang = static_cast<f32>(i) * (kTwoPi / 100.0f);
        const f32 rad = 11.0f + static_cast<f32>(i % 5) * 2.2f;
        f32 s = 0.0f, c = 1.0f;
        det_sincos(ang, s, c);
        const i32 aid = nav.add_agent({c * rad, 0.0f, s * rad}, 0.45f, 1.8f, 4.2f, 10.0f);
        if (aid < 0) return res;
        agents.push_back(aid);
    }

    StateHashChain physChain{};
    StateHashChain navChain{};
    PhysicsSnapshot snap300{};
    StateHashChain  physChain300{};
    StateHashChain  navChain300{};
    if (record_ticks) res.ticks.reserve(kTotalTicks);

    auto stepTick = [&](u32 t, StateHashChain& pCh, StateHashChain& nCh, bool capture) {
        f32 s = 0.0f, c = 1.0f;
        det_sincos(static_cast<f32>(t) * 0.035f, s, c);
        pw.set_character_velocity(hero, {c * 5.0f, 0.0f, s * 5.0f});
        if (t % 20u == 0u) {
            for (u32 k = 0; k < 5u; ++k) {
                const usize idx = static_cast<usize>((t * 13u + k * 71u) % dynBodies.size());
                (void)pw.apply_impulse(dynBodies[idx], {c * 60.0f, 45.0f, s * 60.0f});
            }
        }
        if (t % 30u == 0u) {
            const Vec3 tgt = pw.get_character_position(hero);
            for (i32 aid : agents) {
                (void)nav.set_agent_target(aid, tgt);
            }
        }
        nav.step_crowd(kDt);
        pw.step(kDt);
        const u64 pHash = pw.compute_layer_a_hash();
        const u64 nHash = nav.compute_crowd_hash();
        (void)pCh.push(t, pHash);
        (void)nCh.push(t, nHash);
        if (capture) res.ticks.push_back({t + 1u, pHash, nHash});
    };

    const auto t0 = std::chrono::steady_clock::now();
    for (u32 t = 0; t < kTotalTicks; ++t) {
        if (test_rollback && t == kSnapTick) {
            if (!pw.save_snapshot(snap300, &nav)) return res;
            physChain300 = physChain;
            navChain300  = navChain;
        }
        stepTick(t, physChain, navChain, record_ticks);
    }
    const auto t1 = std::chrono::steady_clock::now();

    res.elapsed_ms = std::chrono::duration<f64, std::milli>(t1 - t0).count();
    res.final_a    = pw.compute_layer_a_hash();
    res.final_b    = nav.compute_crowd_hash();
    res.chain_a    = physChain.chain_hash;
    res.chain_b    = navChain.chain_hash;

    if (test_rollback) {
        if (!pw.restore_snapshot(snap300, &nav)) return res;
        StateHashChain rbP = physChain300;
        StateHashChain rbN = navChain300;
        for (u32 t = kSnapTick; t < kTotalTicks; ++t) {
            stepTick(t, rbP, rbN, false);
        }
        res.rollback_match = (pw.compute_layer_a_hash() == res.final_a) &&
                             (nav.compute_crowd_hash() == res.final_b) &&
                             (rbP.chain_hash == res.chain_a) &&
                             (rbN.chain_hash == res.chain_b);
    } else {
        res.rollback_match = true;
    }

    res.ok = res.rollback_match && (res.final_a != 0ULL) && (res.final_b != 0ULL);
    return res;
}

bool writeTicksTsv(const fs::path& path, const std::vector<TickPair>& ticks) {
    std::ofstream ofs(path, std::ios::trunc);
    if (!ofs) return false;
    char buf[96];
    for (const auto& tp : ticks) {
        std::snprintf(buf, sizeof(buf), "%u\t0x%016llx\t0x%016llx\n",
                      tp.tick,
                      static_cast<unsigned long long>(tp.a),
                      static_cast<unsigned long long>(tp.b));
        ofs << buf;
    }
    return static_cast<bool>(ofs);
}

bool readTicksTsv(const fs::path& path, std::vector<TickPair>& out) {
    std::ifstream ifs(path);
    if (!ifs) return false;
    out.clear();
    std::string line;
    while (std::getline(ifs, line)) {
        if (line.empty()) continue;
        unsigned int tk = 0;
        unsigned long long ha = 0, hb = 0;
        if (std::sscanf(line.c_str(), "%u\t0x%llx\t0x%llx", &tk, &ha, &hb) == 3) {
            out.push_back({static_cast<u32>(tk), static_cast<u64>(ha), static_cast<u64>(hb)});
        }
    }
    return !out.empty();
}

struct DiffSummary {
    bool compared = false;
    u32  total_ticks = 0;
    u32  matched_a = 0;
    u32  matched_b = 0;
    i32  first_div_a = -1;
    i32  first_div_b = -1;
    u64  ref_a_at_div = 0;
    u64  got_a_at_div = 0;
    u64  ref_b_at_div = 0;
    u64  got_b_at_div = 0;
};

DiffSummary compareTicks(const std::vector<TickPair>& ref, const std::vector<TickPair>& got) {
    DiffSummary d{};
    const size_t n = std::min(ref.size(), got.size());
    d.compared = (n == kTotalTicks);
    d.total_ticks = static_cast<u32>(n);
    for (size_t i = 0; i < n; ++i) {
        if (ref[i].a == got[i].a) {
            ++d.matched_a;
        } else if (d.first_div_a < 0) {
            d.first_div_a  = static_cast<i32>(got[i].tick);
            d.ref_a_at_div = ref[i].a;
            d.got_a_at_div = got[i].a;
        }
        if (ref[i].b == got[i].b) {
            ++d.matched_b;
        } else if (d.first_div_b < 0) {
            d.first_div_b  = static_cast<i32>(got[i].tick);
            d.ref_b_at_div = ref[i].b;
            d.got_b_at_div = got[i].b;
        }
    }
    return d;
}

const char* hostArchTag() {
#if defined(__aarch64__) || defined(_M_ARM64)
    return "arm64";
#elif defined(__x86_64__) || defined(_M_X64)
    return "x86_64";
#else
    return "unknown";
#endif
}

} // namespace

int main(int argc, char** argv) {
    std::string dumpDir;
    std::string compareDir;
    for (int i = 1; i < argc; ++i) {
        if (std::strcmp(argv[i], "--dump-ticks") == 0 && i + 1 < argc) {
            dumpDir = argv[++i];
        } else if (std::strcmp(argv[i], "--compare-ticks") == 0 && i + 1 < argc) {
            compareDir = argv[++i];
        }
    }

    const bool needTicks = !dumpDir.empty() || !compareDir.empty();

    // Workload 1: Arena 100 bodies x 600 ticks (exact ae_r1c_physics_mesh_test workload)
    const WorkloadResult a1 = runArena100(1, needTicks, true);
    const WorkloadResult a4 = runArena100(4, false, false);
    const WorkloadResult a8 = runArena100(8, false, false);
    const bool arenaMtMatch = a1.ok && a4.ok && a8.ok &&
                              (a1.final_a == a4.final_a) && (a1.final_a == a8.final_a) &&
                              (a1.chain_a == a4.chain_a) && (a1.chain_a == a8.chain_a) &&
                              (a1.chain_b == a4.chain_b) && (a1.chain_b == a8.chain_b);

    // Workload 2: Stress 1,000 bodies + 100 dtCrowd agents x 600 ticks
    const WorkloadResult s1 = runStress1000Bodies100Agents(1, needTicks, true);
    const WorkloadResult s4 = runStress1000Bodies100Agents(4, false, false);
    const WorkloadResult s8 = runStress1000Bodies100Agents(8, false, false);
    const bool stressMtMatch = s1.ok && s4.ok && s8.ok &&
                               (s1.final_a == s4.final_a) && (s1.final_a == s8.final_a) &&
                               (s1.chain_a == s4.chain_a) && (s1.chain_a == s8.chain_a) &&
                               (s1.final_b == s4.final_b) && (s1.final_b == s8.final_b) &&
                               (s1.chain_b == s4.chain_b) && (s1.chain_b == s8.chain_b);

    if (!dumpDir.empty()) {
        fs::create_directories(dumpDir);
        if (!writeTicksTsv(fs::path(dumpDir) / "arena_100b_600t.tsv", a1.ticks) ||
            !writeTicksTsv(fs::path(dumpDir) / "stress_1000b_100a_600t.tsv", s1.ticks)) {
            std::fprintf(stderr, "Failed writing tick TSVs to %s\n", dumpDir.c_str());
            return 2;
        }
    }

    DiffSummary cmpArena{};
    DiffSummary cmpStress{};
    if (!compareDir.empty()) {
        std::vector<TickPair> refArena, refStress;
        if (readTicksTsv(fs::path(compareDir) / "arena_100b_600t.tsv", refArena)) {
            cmpArena = compareTicks(refArena, a1.ticks);
        }
        if (readTicksTsv(fs::path(compareDir) / "stress_1000b_100a_600t.tsv", refStress)) {
            cmpStress = compareTicks(refStress, s1.ticks);
        }
    }

    const bool sameIsaOk = arenaMtMatch && stressMtMatch;
    bool crossIsaOk = true;
    if (!compareDir.empty()) {
        const bool arenaCrossOk =
            cmpArena.compared &&
            cmpArena.total_ticks == kTotalTicks &&
            cmpArena.matched_a == kTotalTicks &&
            cmpArena.matched_b == kTotalTicks &&
            cmpArena.first_div_a < 0 &&
            cmpArena.first_div_b < 0;
        const bool stressCrossOk =
            cmpStress.compared &&
            cmpStress.total_ticks == kTotalTicks &&
            cmpStress.matched_a == kTotalTicks &&
            cmpStress.matched_b == kTotalTicks &&
            cmpStress.first_div_a < 0 &&
            cmpStress.first_div_b < 0;
        crossIsaOk = arenaCrossOk && stressCrossOk;
    }

    std::printf(
        "{\n"
        "  \"test\": \"ae_r4a_physics_tick_parity\",\n"
        "  \"arch\": \"%s\",\n"
        "  \"ticks\": %u,\n"
        "  \"same_isa_determinism_ok\": %s,\n"
        "  \"arena_100b\": {\n"
        "    \"1t_4t_8t_match\": %s,\n"
        "    \"rollback_300_to_600_match\": %s,\n"
        "    \"ms\": {\"1T\": %.3f, \"4T\": %.3f, \"8T\": %.3f},\n"
        "    \"final_phys_hash\": \"0x%016llx\",\n"
        "    \"phys_chain_600t_hash\": \"0x%016llx\",\n"
        "    \"query_chain_600t_hash\": \"0x%016llx\"\n"
        "  },\n"
        "  \"stress_1000b_100a\": {\n"
        "    \"dynamic_bodies\": 1000,\n"
        "    \"crowd_agents\": 100,\n"
        "    \"1t_4t_8t_match\": %s,\n"
        "    \"rollback_300_to_600_match\": %s,\n"
        "    \"ms\": {\"1T\": %.3f, \"4T\": %.3f, \"8T\": %.3f},\n"
        "    \"final_phys_hash\": \"0x%016llx\",\n"
        "    \"phys_chain_600t_hash\": \"0x%016llx\",\n"
        "    \"final_nav_hash\": \"0x%016llx\",\n"
        "    \"nav_chain_600t_hash\": \"0x%016llx\"\n"
        "  }",
        hostArchTag(),
        kTotalTicks,
        sameIsaOk ? "true" : "false",
        arenaMtMatch ? "true" : "false",
        a1.rollback_match ? "true" : "false",
        a1.elapsed_ms, a4.elapsed_ms, a8.elapsed_ms,
        static_cast<unsigned long long>(a1.final_a),
        static_cast<unsigned long long>(a1.chain_a),
        static_cast<unsigned long long>(a1.chain_b),
        stressMtMatch ? "true" : "false",
        s1.rollback_match ? "true" : "false",
        s1.elapsed_ms, s4.elapsed_ms, s8.elapsed_ms,
        static_cast<unsigned long long>(s1.final_a),
        static_cast<unsigned long long>(s1.chain_a),
        static_cast<unsigned long long>(s1.final_b),
        static_cast<unsigned long long>(s1.chain_b)
    );

    if (!compareDir.empty()) {
        std::printf(
            ",\n"
            "  \"cross_isa_parity_ok\": %s,\n"
            "  \"cross_isa_comparison\": {\n"
            "    \"arena_100b_phys\": {\"compared\": %s, \"matched_ticks\": %u, \"total_ticks\": %u, \"first_divergent_tick\": %d, \"ref_hash\": \"0x%016llx\", \"got_hash\": \"0x%016llx\"},\n"
            "    \"arena_100b_query\": {\"compared\": %s, \"matched_ticks\": %u, \"total_ticks\": %u, \"first_divergent_tick\": %d, \"ref_hash\": \"0x%016llx\", \"got_hash\": \"0x%016llx\"},\n"
            "    \"stress_1000b_jolt\": {\"compared\": %s, \"matched_ticks\": %u, \"total_ticks\": %u, \"first_divergent_tick\": %d, \"ref_hash\": \"0x%016llx\", \"got_hash\": \"0x%016llx\"},\n"
            "    \"stress_100a_recast\": {\"compared\": %s, \"matched_ticks\": %u, \"total_ticks\": %u, \"first_divergent_tick\": %d, \"ref_hash\": \"0x%016llx\", \"got_hash\": \"0x%016llx\"}\n"
            "  }\n",
            crossIsaOk ? "true" : "false",
            cmpArena.compared ? "true" : "false", cmpArena.matched_a, cmpArena.total_ticks, cmpArena.first_div_a,
            static_cast<unsigned long long>(cmpArena.ref_a_at_div), static_cast<unsigned long long>(cmpArena.got_a_at_div),
            cmpArena.compared ? "true" : "false", cmpArena.matched_b, cmpArena.total_ticks, cmpArena.first_div_b,
            static_cast<unsigned long long>(cmpArena.ref_b_at_div), static_cast<unsigned long long>(cmpArena.got_b_at_div),
            cmpStress.compared ? "true" : "false", cmpStress.matched_a, cmpStress.total_ticks, cmpStress.first_div_a,
            static_cast<unsigned long long>(cmpStress.ref_a_at_div), static_cast<unsigned long long>(cmpStress.got_a_at_div),
            cmpStress.compared ? "true" : "false", cmpStress.matched_b, cmpStress.total_ticks, cmpStress.first_div_b,
            static_cast<unsigned long long>(cmpStress.ref_b_at_div), static_cast<unsigned long long>(cmpStress.got_b_at_div)
        );
    } else {
        std::printf("\n");
    }
    std::printf("}\n");

    return (sameIsaOk && crossIsaOk) ? 0 : 1;
}
