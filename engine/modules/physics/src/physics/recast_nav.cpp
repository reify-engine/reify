// Real Recast/Detour + dtCrowd NavMesh baking and deterministic pathfinding with full snapshot/rollback.
// Compiled ONLY when ae_physics is requested by a game/test.

#include "ae/physics/nav_world.hpp"
#include "ae/core/hash.hpp"
#include "ae/core/le_codec.hpp"

#include "Recast.h"
#include "DetourNavMesh.h"
#include "DetourNavMeshBuilder.h"
#include "DetourNavMeshQuery.h"
#include "DetourCrowd.h"

#include <chrono>
#include <cmath>
#include <cstring>
#include <vector>

namespace ae::physics {

namespace {

struct RcCleanup {
    rcHeightfield*        solid    = nullptr;
    unsigned char*        triareas = nullptr;
    rcCompactHeightfield* chf      = nullptr;
    rcContourSet*         cset     = nullptr;
    rcPolyMesh*           pmesh    = nullptr;
    rcPolyMeshDetail*     dmesh    = nullptr;

    ~RcCleanup() {
        rcFreeHeightField(solid);
        delete[] triareas;
        rcFreeCompactHeightfield(chf);
        rcFreeContourSet(cset);
        rcFreePolyMesh(pmesh);
        rcFreePolyMeshDetail(dmesh);
    }
};

void append_box_mesh(ObstacleFieldMesh& out, core::Vec3 center, core::Vec3 half) noexcept {
    const core::i32 base = static_cast<core::i32>(out.verts.size() / 3);
    const core::f32 x0 = center.x - half.x, x1 = center.x + half.x;
    const core::f32 y0 = center.y - half.y, y1 = center.y + half.y;
    const core::f32 z0 = center.z - half.z, z1 = center.z + half.z;

    const core::f32 v[8][3] = {
        {x0, y0, z0}, {x1, y0, z0}, {x1, y0, z1}, {x0, y0, z1},
        {x0, y1, z0}, {x1, y1, z0}, {x1, y1, z1}, {x0, y1, z1},
    };
    for (int i = 0; i < 8; ++i) {
        out.verts.push_back(v[i][0]);
        out.verts.push_back(v[i][1]);
        out.verts.push_back(v[i][2]);
    }
    const core::i32 idx[36] = {
        4, 7, 6,  4, 6, 5,
        0, 1, 2,  0, 2, 3,
        3, 2, 6,  3, 6, 7,
        1, 0, 4,  1, 4, 5,
        2, 1, 5,  2, 5, 6,
        0, 3, 7,  0, 7, 4,
    };
    for (int i = 0; i < 36; ++i) out.tris.push_back(base + idx[i]);
}

constexpr core::usize kNavHeaderBytes = 4 + 4 + 4 + 4 + 8 + 8 + 8 + 8 + 8; // 56 bytes (includes navmesh_hash_64)

} // namespace

ObstacleFieldMesh generate_obstacle_field_mesh(core::f32 half_extent, core::i32 pillar_grid) noexcept {
    ObstacleFieldMesh buf;
    append_box_mesh(buf, {0.0f, -0.5f, 0.0f}, {half_extent, 0.5f, half_extent});
    append_box_mesh(buf, {0.0f, 0.25f, 0.0f}, {4.0f, 0.25f, 4.0f});

    if (pillar_grid > 0) {
        const core::f32 span = half_extent * 1.4f;
        const core::f32 step = (pillar_grid > 1) ? (span / static_cast<core::f32>(pillar_grid - 1)) : 0.0f;
        for (core::i32 ix = 0; ix < pillar_grid; ++ix) {
            for (core::i32 iz = 0; iz < pillar_grid; ++iz) {
                const core::f32 px = -span * 0.5f + static_cast<core::f32>(ix) * step;
                const core::f32 pz = -span * 0.5f + static_cast<core::f32>(iz) * step;
                if (std::fabs(px) < 5.2f && std::fabs(pz) < 5.2f) continue;
                append_box_mesh(buf, {px, 2.0f, pz}, {1.2f, 2.0f, 1.2f});
            }
        }
    }
    return buf;
}

struct NavWorld::Impl {
    dtNavMesh*      nav_mesh         = nullptr;
    dtNavMeshQuery* nav_query        = nullptr;
    dtCrowd*        crowd            = nullptr;
    core::i32       max_agents       = 0;
    core::f32       max_agent_radius = 0.6f;
    core::u64       navmesh_hash_64  = 0u;

    ~Impl() {
        if (crowd) dtFreeCrowd(crowd);
        if (nav_query) dtFreeNavMeshQuery(nav_query);
        if (nav_mesh) dtFreeNavMesh(nav_mesh);
    }

    struct StagedAgent {
        core::u8 active = 0, state = 0, partial = 0, targetState = 0, targetReplan = 0;
        core::f32 topologyOptTime = 0, desiredSpeed = 0, targetReplanTime = 0;
        core::f32 npos[3]{}, disp[3]{}, dvel[3]{}, nvel[3]{}, vel[3]{}, targetPos[3]{};
        core::u64 targetRef = 0;
        core::u32 targetPathqRef = 0;
        dtCrowdAgentParams params{};
        core::i32 ncorners = 0;
        core::f32 cornerVerts[DT_CROWDAGENT_MAX_CORNERS * 3]{};
        core::u8  cornerFlags[DT_CROWDAGENT_MAX_CORNERS]{};
        dtPolyRef cornerPolys[DT_CROWDAGENT_MAX_CORNERS]{};
        core::f32 cpos[3]{}, ctgt[3]{};
        std::vector<dtPolyRef> path;
    };

    [[nodiscard]] bool parse_and_stage_snapshot(const core::u8* data, core::usize size,
                                                std::vector<StagedAgent>& out_staged) const noexcept {
        out_staged.clear();
        if (!crowd || data == nullptr || size < kNavHeaderBytes) return false;

        core::LeReader hr(data, size);
        core::u32 magic = 0, version = 0, max_ag = 0, act_ag = 0;
        core::u64 topo_hash = 0, nav_hash = 0, total_len = 0, xh = 0, fh = 0;
        if (!hr.read_u32(magic) || !hr.read_u32(version) ||
            !hr.read_u32(max_ag) || !hr.read_u32(act_ag) ||
            !hr.read_u64(topo_hash) || !hr.read_u64(nav_hash) || !hr.read_u64(total_len) ||
            !hr.read_u64(xh) || !hr.read_u64(fh)) {
            return false;
        }

        if (magic != kNavSnapMagic || version != kNavSnapVersion) return false;
        if (total_len != size) return false;
        if (static_cast<core::i32>(max_ag) != max_agents) return false;
        if (nav_hash != navmesh_hash_64) return false;
        if (topo_hash != compute_agent_topology_hash()) return false;

        core::i32 cur_active = 0;
        for (core::i32 i = 0; i < crowd->getAgentCount(); ++i) {
            const dtCrowdAgent* ag = crowd->getAgent(i);
            if (ag && ag->active) ++cur_active;
        }
        if (static_cast<core::i32>(act_ag) != cur_active) return false;

        const core::u8* payload_ptr = data + kNavHeaderBytes;
        const core::usize payload_len = size - kNavHeaderBytes;
        if (core::xxh3_64(payload_ptr, payload_len, topo_hash ^ nav_hash) != xh) return false;
        if (core::fnv1a64(payload_ptr, payload_len) != fh) return false;

        out_staged.resize(static_cast<core::usize>(max_ag));
        core::LeReader pr(payload_ptr, payload_len);
        core::u32 parsed_active = 0u;

        auto finite3 = [](const core::f32 v[3]) noexcept -> bool {
            return core::is_finite_f32(v[0]) && core::is_finite_f32(v[1]) && core::is_finite_f32(v[2]);
        };

        for (core::u32 i = 0; i < max_ag; ++i) {
            StagedAgent& s = out_staged[i];
            if (!pr.read_u8(s.active)) return false;
            if (s.active > 1u) return false;
            const dtCrowdAgent* cur_ag = crowd->getAgent(static_cast<core::i32>(i));
            const bool cur_is_active = (cur_ag != nullptr && cur_ag->active);
            if ((s.active != 0u) != cur_is_active) return false;
            if (!s.active) continue;
            ++parsed_active;

            if (!pr.read_u8(s.state) || !pr.read_u8(s.partial) ||
                !pr.read_u8(s.targetState) || !pr.read_u8(s.targetReplan) ||
                !pr.read_f32(s.topologyOptTime) || !pr.read_f32(s.desiredSpeed) ||
                !pr.read_f32(s.targetReplanTime)) {
                return false;
            }
            if (!core::is_finite_f32(s.topologyOptTime) || !core::is_finite_f32(s.desiredSpeed) ||
                !core::is_finite_f32(s.targetReplanTime)) {
                return false;
            }
            for (int k = 0; k < 3; ++k) if (!pr.read_f32(s.npos[k])) return false;
            for (int k = 0; k < 3; ++k) if (!pr.read_f32(s.disp[k])) return false;
            for (int k = 0; k < 3; ++k) if (!pr.read_f32(s.dvel[k])) return false;
            for (int k = 0; k < 3; ++k) if (!pr.read_f32(s.nvel[k])) return false;
            for (int k = 0; k < 3; ++k) if (!pr.read_f32(s.vel[k])) return false;
            for (int k = 0; k < 3; ++k) if (!pr.read_f32(s.targetPos[k])) return false;
            if (!finite3(s.npos) || !finite3(s.disp) || !finite3(s.dvel) ||
                !finite3(s.nvel) || !finite3(s.vel) || !finite3(s.targetPos)) {
                return false;
            }

            if (!pr.read_u64(s.targetRef) || !pr.read_u32(s.targetPathqRef)) return false;
            // Reject unsupported unserializable async path-queue wait states (A013)
            if (s.targetState == DT_CROWDAGENT_TARGET_WAITING_FOR_PATH ||
                s.targetPathqRef != static_cast<core::u32>(DT_PATHQ_INVALID)) {
                return false;
            }

            if (!pr.read_f32(s.params.radius) || !pr.read_f32(s.params.height) ||
                !pr.read_f32(s.params.maxAcceleration) || !pr.read_f32(s.params.maxSpeed) ||
                !pr.read_f32(s.params.collisionQueryRange) || !pr.read_f32(s.params.pathOptimizationRange) ||
                !pr.read_f32(s.params.separationWeight) ||
                !pr.read_u8(s.params.updateFlags) ||
                !pr.read_u8(s.params.obstacleAvoidanceType) ||
                !pr.read_u8(s.params.queryFilterType)) {
                return false;
            }

            if (!pr.read_i32(s.ncorners) || s.ncorners < 0 || s.ncorners > DT_CROWDAGENT_MAX_CORNERS) return false;
            for (int k = 0; k < DT_CROWDAGENT_MAX_CORNERS * 3; ++k) {
                if (!pr.read_f32(s.cornerVerts[k]) || !core::is_finite_f32(s.cornerVerts[k])) return false;
            }
            for (int k = 0; k < DT_CROWDAGENT_MAX_CORNERS; ++k) if (!pr.read_u8(s.cornerFlags[k])) return false;
            for (int k = 0; k < DT_CROWDAGENT_MAX_CORNERS; ++k) {
                core::u64 cp = 0;
                if (!pr.read_u64(cp)) return false;
                s.cornerPolys[k] = static_cast<dtPolyRef>(cp);
            }

            for (int k = 0; k < 3; ++k) if (!pr.read_f32(s.cpos[k])) return false;
            for (int k = 0; k < 3; ++k) if (!pr.read_f32(s.ctgt[k])) return false;
            if (!finite3(s.cpos) || !finite3(s.ctgt)) return false;

            core::i32 npath = 0;
            if (!pr.read_i32(npath) || npath < 0 || npath > 4096) return false;
            s.path.resize(static_cast<core::usize>(npath));
            for (core::i32 p = 0; p < npath; ++p) {
                core::u64 prf = 0;
                if (!pr.read_u64(prf)) return false;
                s.path[static_cast<core::usize>(p)] = static_cast<dtPolyRef>(prf);
            }
        }

        if (parsed_active != act_ag) return false;
        if (!pr.eof()) return false;
        return true;
    }

    [[nodiscard]] core::u64 compute_agent_topology_hash() const noexcept {
        if (!crowd) return 0;
        std::vector<core::u8> buf;
        buf.reserve(static_cast<core::usize>(max_agents) * 16 + 16);
        core::LeWriter w(buf);
        w.write_u64(navmesh_hash_64);
        w.write_i32(max_agents);
        for (core::i32 i = 0; i < max_agents; ++i) {
            const dtCrowdAgent* ag = crowd->getAgent(i);
            const core::u8 act = (ag && ag->active) ? 1u : 0u;
            w.write_u8(act);
            if (act != 0u) {
                w.write_f32(ag->params.radius);
                w.write_f32(ag->params.height);
                w.write_f32(ag->params.maxSpeed);
                w.write_f32(ag->params.maxAcceleration);
            }
        }
        return core::xxh3_64(buf.data(), buf.size(), 0x4E4156544F504FULL);
    }
};

NavWorld::NavWorld() : impl_(std::make_unique<Impl>()) {}
NavWorld::~NavWorld() = default;
NavWorld::NavWorld(NavWorld&&) noexcept = default;
NavWorld& NavWorld::operator=(NavWorld&&) noexcept = default;

NavBakeStats NavWorld::bake_from_mesh(const core::f32* verts_xyz, core::usize num_verts,
                                      const core::i32* tris_ijk, core::usize num_tris,
                                      const NavBakeConfig& cfg_in) noexcept {
    NavBakeStats stats{};
    if (!verts_xyz || !tris_ijk || num_verts == 0 || num_tris == 0) return stats;

    const auto t0 = std::chrono::steady_clock::now();

    rcContext ctx(false);
    rcConfig cfg{};
    cfg.cs = cfg_in.cell_size;
    cfg.ch = cfg_in.cell_height;
    cfg.walkableSlopeAngle = cfg_in.agent_max_slope_deg;
    cfg.walkableHeight = static_cast<int>(std::ceil(cfg_in.agent_height / cfg.ch));
    cfg.walkableClimb  = static_cast<int>(std::floor(cfg_in.agent_max_climb / cfg.ch));
    cfg.walkableRadius = static_cast<int>(std::ceil(cfg_in.agent_radius / cfg.cs));
    cfg.maxEdgeLen     = static_cast<int>(cfg_in.edge_max_len / cfg.cs);
    cfg.maxSimplificationError = cfg_in.edge_max_error;
    cfg.minRegionArea   = cfg_in.region_min_size * cfg_in.region_min_size;
    cfg.mergeRegionArea = cfg_in.region_merge_size * cfg_in.region_merge_size;
    cfg.maxVertsPerPoly = cfg_in.verts_per_poly;
    cfg.detailSampleDist = cfg_in.detail_sample_dist < 0.9f ? 0.0f : cfg.cs * cfg_in.detail_sample_dist;
    cfg.detailSampleMaxError = cfg.ch * cfg_in.detail_sample_max_err;

    rcCalcBounds(verts_xyz, static_cast<int>(num_verts), cfg.bmin, cfg.bmax);
    rcCalcGridSize(cfg.bmin, cfg.bmax, cfg.cs, &cfg.width, &cfg.height);

    RcCleanup rc;
    rc.solid = rcAllocHeightfield();
    if (!rc.solid || !rcCreateHeightfield(&ctx, *rc.solid, cfg.width, cfg.height, cfg.bmin, cfg.bmax, cfg.cs, cfg.ch)) {
        return stats;
    }

    rc.triareas = new unsigned char[num_tris]();
    rcMarkWalkableTriangles(&ctx, cfg.walkableSlopeAngle, verts_xyz, static_cast<int>(num_verts),
                            tris_ijk, static_cast<int>(num_tris), rc.triareas);
    if (!rcRasterizeTriangles(&ctx, verts_xyz, static_cast<int>(num_verts),
                              tris_ijk, rc.triareas, static_cast<int>(num_tris), *rc.solid, cfg.walkableClimb)) {
        return stats;
    }

    rcFilterLowHangingWalkableObstacles(&ctx, cfg.walkableClimb, *rc.solid);
    rcFilterLedgeSpans(&ctx, cfg.walkableHeight, cfg.walkableClimb, *rc.solid);
    rcFilterWalkableLowHeightSpans(&ctx, cfg.walkableHeight, *rc.solid);

    rc.chf = rcAllocCompactHeightfield();
    if (!rc.chf || !rcBuildCompactHeightfield(&ctx, cfg.walkableHeight, cfg.walkableClimb, *rc.solid, *rc.chf)) {
        return stats;
    }
    if (!rcErodeWalkableArea(&ctx, cfg.walkableRadius, *rc.chf)) return stats;
    if (!rcBuildDistanceField(&ctx, *rc.chf)) return stats;
    if (!rcBuildRegions(&ctx, *rc.chf, 0, cfg.minRegionArea, cfg.mergeRegionArea)) return stats;

    rc.cset = rcAllocContourSet();
    if (!rc.cset || !rcBuildContours(&ctx, *rc.chf, cfg.maxSimplificationError, cfg.maxEdgeLen, *rc.cset)) {
        return stats;
    }

    rc.pmesh = rcAllocPolyMesh();
    if (!rc.pmesh || !rcBuildPolyMesh(&ctx, *rc.cset, cfg.maxVertsPerPoly, *rc.pmesh)) {
        return stats;
    }

    rc.dmesh = rcAllocPolyMeshDetail();
    if (!rc.dmesh || !rcBuildPolyMeshDetail(&ctx, *rc.pmesh, *rc.chf, cfg.detailSampleDist, cfg.detailSampleMaxError, *rc.dmesh)) {
        return stats;
    }

    for (int i = 0; i < rc.pmesh->npolys; ++i) {
        if (rc.pmesh->areas[i] == RC_WALKABLE_AREA) {
            rc.pmesh->flags[i] = 1;
        }
    }

    dtNavMeshCreateParams params{};
    params.verts            = rc.pmesh->verts;
    params.vertCount        = rc.pmesh->nverts;
    params.polys            = rc.pmesh->polys;
    params.polyAreas        = rc.pmesh->areas;
    params.polyFlags        = rc.pmesh->flags;
    params.polyCount        = rc.pmesh->npolys;
    params.nvp              = rc.pmesh->nvp;
    params.detailMeshes     = rc.dmesh->meshes;
    params.detailVerts      = rc.dmesh->verts;
    params.detailVertsCount = rc.dmesh->nverts;
    params.detailTris       = rc.dmesh->tris;
    params.detailTriCount   = rc.dmesh->ntris;
    params.walkableHeight   = cfg_in.agent_height;
    params.walkableRadius   = cfg_in.agent_radius;
    params.walkableClimb    = cfg_in.agent_max_climb;
    rcVcopy(params.bmin, rc.pmesh->bmin);
    rcVcopy(params.bmax, rc.pmesh->bmax);
    params.cs               = cfg.cs;
    params.ch               = cfg.ch;
    params.buildBvTree      = true;

    unsigned char* nav_data = nullptr;
    int nav_data_size = 0;
    if (!dtCreateNavMeshData(&params, &nav_data, &nav_data_size)) return stats;

    const core::u64 baked_nav_hash =
        core::xxh3_64(nav_data, static_cast<core::usize>(nav_data_size), 0x4E41564D45534836ULL);

    // Stage replacement navmesh and query atomically before tearing down existing state (A015).
    dtNavMesh* new_mesh = dtAllocNavMesh();
    if (!new_mesh || dtStatusFailed(new_mesh->init(nav_data, nav_data_size, DT_TILE_FREE_DATA))) {
        if (new_mesh) {
            dtFreeNavMesh(new_mesh);
        } else {
            dtFree(nav_data);
        }
        return stats;
    }

    dtNavMeshQuery* new_query = dtAllocNavMeshQuery();
    if (!new_query || dtStatusFailed(new_query->init(new_mesh, 2048))) {
        if (new_query) dtFreeNavMeshQuery(new_query);
        dtFreeNavMesh(new_mesh);
        return stats;
    }

    if (impl_->crowd) { dtFreeCrowd(impl_->crowd); impl_->crowd = nullptr; }
    impl_->max_agents = 0;
    if (impl_->nav_query) { dtFreeNavMeshQuery(impl_->nav_query); impl_->nav_query = nullptr; }
    if (impl_->nav_mesh) { dtFreeNavMesh(impl_->nav_mesh); impl_->nav_mesh = nullptr; }

    impl_->nav_mesh        = new_mesh;
    impl_->nav_query       = new_query;
    impl_->navmesh_hash_64 = baked_nav_hash;

    const auto t1 = std::chrono::steady_clock::now();
    stats.ok           = 1u;
    stats.poly_count   = rc.pmesh->npolys;
    stats.vert_count   = rc.pmesh->nverts;
    stats.nav_bytes    = static_cast<core::usize>(nav_data_size);
    stats.bake_time_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
    return stats;
}

bool NavWorld::init_crowd(core::i32 max_agents, core::f32 max_agent_radius) noexcept {
    if (!impl_->nav_mesh || max_agents <= 0) return false;
    if (!core::is_finite_f32(max_agent_radius) || max_agent_radius <= 0.0f) return false;

    // Stage replacement crowd and swap pointer + capacity atomically on success (A015).
    dtCrowd* new_crowd = dtAllocCrowd();
    if (!new_crowd || !new_crowd->init(max_agents, max_agent_radius, impl_->nav_mesh)) {
        if (new_crowd) dtFreeCrowd(new_crowd);
        return false;
    }
    dtObstacleAvoidanceParams params{};
    params.velBias       = 0.4f;
    params.weightDesVel  = 2.0f;
    params.weightCurVel  = 0.75f;
    params.weightSide    = 0.75f;
    params.weightToi     = 2.5f;
    params.horizTime     = 2.5f;
    params.gridSize      = 33;
    params.adaptiveDivs  = 7;
    params.adaptiveRings = 2;
    params.adaptiveDepth = 5;
    new_crowd->setObstacleAvoidanceParams(0, &params);

    if (impl_->crowd) dtFreeCrowd(impl_->crowd);
    impl_->crowd            = new_crowd;
    impl_->max_agents       = max_agents;
    impl_->max_agent_radius = max_agent_radius;
    return true;
}

core::i32 NavWorld::add_agent(core::Vec3 pos, core::f32 radius, core::f32 height,
                              core::f32 max_speed, core::f32 max_accel) noexcept {
    if (!impl_->crowd) return -1;
    dtCrowdAgentParams ap{};
    ap.radius                = radius;
    ap.height                = height;
    ap.maxAcceleration       = max_accel;
    ap.maxSpeed              = max_speed;
    ap.collisionQueryRange   = radius * 12.0f;
    ap.pathOptimizationRange = radius * 30.0f;
    ap.updateFlags           = DT_CROWD_ANTICIPATE_TURNS | DT_CROWD_OPTIMIZE_VIS |
                               DT_CROWD_OPTIMIZE_TOPO | DT_CROWD_OBSTACLE_AVOIDANCE |
                               DT_CROWD_SEPARATION;
    ap.obstacleAvoidanceType = 0;
    ap.separationWeight      = 2.0f;
    const float p[3] = {pos.x, pos.y, pos.z};
    return impl_->crowd->addAgent(p, &ap);
}

bool NavWorld::set_agent_target(core::i32 agent_id, core::Vec3 target) noexcept {
    if (!impl_->crowd || !impl_->nav_query || agent_id < 0) return false;
    const dtQueryFilter* filter = impl_->crowd->getFilter(0);
    const float ext[3] = {4.0f, 4.0f, 4.0f};
    const float tpos[3] = {target.x, target.y, target.z};
    dtPolyRef nearest_ref = 0;
    float nearest_pt[3] = {0.0f, 0.0f, 0.0f};
    const dtStatus st = impl_->nav_query->findNearestPoly(tpos, ext, filter, &nearest_ref, nearest_pt);
    if (dtStatusFailed(st) || nearest_ref == 0) return false;
    return impl_->crowd->requestMoveTarget(agent_id, nearest_ref, nearest_pt);
}

void NavWorld::step_crowd(core::f32 dt) noexcept {
    if (!impl_->crowd) return;
    // Eliminate hidden cross-tick local boundary cache drift so dtCrowd rollback is 100% bit-exact.
    for (core::i32 i = 0; i < impl_->max_agents; ++i) {
        dtCrowdAgent* ag = impl_->crowd->getEditableAgent(i);
        if (ag && ag->active) {
            ag->boundary.reset();
        }
    }
    impl_->crowd->update(dt, nullptr);
}

bool NavWorld::is_agent_active(core::i32 agent_id) const noexcept {
    if (!impl_->crowd || agent_id < 0 || agent_id >= impl_->max_agents) return false;
    const dtCrowdAgent* ag = impl_->crowd->getAgent(agent_id);
    return (ag != nullptr && ag->active);
}

bool NavWorld::try_get_agent_position(core::i32 agent_id, core::Vec3& out) const noexcept {
    if (!impl_->crowd || agent_id < 0 || agent_id >= impl_->max_agents) return false;
    const dtCrowdAgent* ag = impl_->crowd->getAgent(agent_id);
    if (!ag || !ag->active) return false;
    out = {ag->npos[0], ag->npos[1], ag->npos[2]};
    return true;
}

bool NavWorld::try_get_agent_velocity(core::i32 agent_id, core::Vec3& out) const noexcept {
    if (!impl_->crowd || agent_id < 0 || agent_id >= impl_->max_agents) return false;
    const dtCrowdAgent* ag = impl_->crowd->getAgent(agent_id);
    if (!ag || !ag->active) return false;
    out = {ag->vel[0], ag->vel[1], ag->vel[2]};
    return true;
}

core::Vec3 NavWorld::get_agent_position(core::i32 agent_id) const noexcept {
    core::Vec3 out{};
    (void)try_get_agent_position(agent_id, out);
    return out;
}

core::Vec3 NavWorld::get_agent_velocity(core::i32 agent_id) const noexcept {
    core::Vec3 out{};
    (void)try_get_agent_velocity(agent_id, out);
    return out;
}

core::i32 NavWorld::active_agent_count() const noexcept {
    if (!impl_->crowd) return 0;
    core::i32 cnt = 0;
    for (core::i32 i = 0; i < impl_->crowd->getAgentCount(); ++i) {
        const dtCrowdAgent* ag = impl_->crowd->getAgent(i);
        if (ag && ag->active) ++cnt;
    }
    return cnt;
}

core::i32 NavWorld::max_agent_count() const noexcept {
    return impl_->crowd ? impl_->max_agents : 0;
}

bool NavWorld::has_pending_path_requests() const noexcept {
    if (!impl_->crowd) return false;
    for (core::i32 i = 0; i < impl_->max_agents; ++i) {
        const dtCrowdAgent* ag = impl_->crowd->getAgent(i);
        if (!ag || !ag->active) continue;
        if (ag->targetState == DT_CROWDAGENT_TARGET_WAITING_FOR_PATH ||
            ag->targetPathqRef != DT_PATHQ_INVALID) {
            return true;
        }
    }
    return false;
}

bool NavWorld::save_snapshot(NavSnapshot& out) const noexcept {
    out.clear();
    if (!impl_->crowd || impl_->max_agents <= 0) return false;
    // Reject snapshots with unserializable private dtPathQueue pending work (A013).
    if (has_pending_path_requests()) return false;

    const core::u32 active_cnt = static_cast<core::u32>(active_agent_count());
    const core::u64 topo_hash  = impl_->compute_agent_topology_hash();

    std::vector<core::u8> payload;
    payload.reserve(static_cast<core::usize>(impl_->max_agents) * 256);
    core::LeWriter pw(payload);

    for (core::i32 i = 0; i < impl_->max_agents; ++i) {
        const dtCrowdAgent* ag = impl_->crowd->getAgent(i);
        const core::u8 is_active = (ag && ag->active) ? 1u : 0u;
        pw.write_u8(is_active);
        if (!is_active) continue;

        pw.write_u8(ag->state);
        pw.write_u8(ag->partial ? 1u : 0u);
        pw.write_u8(ag->targetState);
        pw.write_u8(ag->targetReplan ? 1u : 0u);
        pw.write_f32(ag->topologyOptTime);
        pw.write_f32(ag->desiredSpeed);
        pw.write_f32(ag->targetReplanTime);

        for (int k = 0; k < 3; ++k) pw.write_f32(ag->npos[k]);
        for (int k = 0; k < 3; ++k) pw.write_f32(ag->disp[k]);
        for (int k = 0; k < 3; ++k) pw.write_f32(ag->dvel[k]);
        for (int k = 0; k < 3; ++k) pw.write_f32(ag->nvel[k]);
        for (int k = 0; k < 3; ++k) pw.write_f32(ag->vel[k]);
        for (int k = 0; k < 3; ++k) pw.write_f32(ag->targetPos[k]);

        pw.write_u64(static_cast<core::u64>(ag->targetRef));
        pw.write_u32(static_cast<core::u32>(ag->targetPathqRef));

        // Agent parameters
        pw.write_f32(ag->params.radius);
        pw.write_f32(ag->params.height);
        pw.write_f32(ag->params.maxAcceleration);
        pw.write_f32(ag->params.maxSpeed);
        pw.write_f32(ag->params.collisionQueryRange);
        pw.write_f32(ag->params.pathOptimizationRange);
        pw.write_f32(ag->params.separationWeight);
        pw.write_u8(ag->params.updateFlags);
        pw.write_u8(ag->params.obstacleAvoidanceType);
        pw.write_u8(ag->params.queryFilterType);

        // Corners
        pw.write_i32(ag->ncorners);
        for (int k = 0; k < DT_CROWDAGENT_MAX_CORNERS * 3; ++k) pw.write_f32(ag->cornerVerts[k]);
        for (int k = 0; k < DT_CROWDAGENT_MAX_CORNERS; ++k) pw.write_u8(ag->cornerFlags[k]);
        for (int k = 0; k < DT_CROWDAGENT_MAX_CORNERS; ++k) pw.write_u64(static_cast<core::u64>(ag->cornerPolys[k]));

        // Path corridor
        const float* cpos = ag->corridor.getPos();
        const float* ctgt = ag->corridor.getTarget();
        for (int k = 0; k < 3; ++k) pw.write_f32(cpos[k]);
        for (int k = 0; k < 3; ++k) pw.write_f32(ctgt[k]);
        const core::i32 npath = ag->corridor.getPathCount();
        const dtPolyRef* path = ag->corridor.getPath();
        pw.write_i32(npath);
        for (core::i32 p = 0; p < npath; ++p) {
            pw.write_u64(static_cast<core::u64>(path[p]));
        }
    }

    const core::u64 total_len = kNavHeaderBytes + payload.size();
    const core::u64 xh = core::xxh3_64(payload.data(), payload.size(), topo_hash ^ impl_->navmesh_hash_64);
    const core::u64 fh = core::fnv1a64(payload.data(), payload.size());

    out.bytes.reserve(total_len);
    core::LeWriter hw(out.bytes);
    hw.write_u32(kNavSnapMagic);
    hw.write_u32(kNavSnapVersion);
    hw.write_u32(static_cast<core::u32>(impl_->max_agents));
    hw.write_u32(active_cnt);
    hw.write_u64(topo_hash);
    hw.write_u64(impl_->navmesh_hash_64);
    hw.write_u64(total_len);
    hw.write_u64(xh);
    hw.write_u64(fh);
    hw.write_bytes(payload.data(), payload.size());

    out.topology_hash   = topo_hash;
    out.navmesh_hash_64 = impl_->navmesh_hash_64;
    out.xxh3_hash       = xh;
    out.fnv1a_hash      = fh;
    out.max_agents      = static_cast<core::u32>(impl_->max_agents);
    out.active_agents   = active_cnt;
    return true;
}

core::u64 NavWorld::navmesh_hash_64() const noexcept {
    return impl_->navmesh_hash_64;
}

bool NavWorld::validate_snapshot_bytes(const core::u8* data, core::usize size) const noexcept {
    std::vector<Impl::StagedAgent> staged;
    return impl_->parse_and_stage_snapshot(data, size, staged);
}

bool NavWorld::restore_snapshot(const NavSnapshot& in) noexcept {
    std::vector<Impl::StagedAgent> staged;
    if (!impl_->parse_and_stage_snapshot(in.bytes.data(), in.bytes.size(), staged)) {
        return false;
    }

    // Commit staged state into dtCrowd (cannot fail after full validation).
    for (core::i32 i = 0; i < impl_->max_agents; ++i) {
        dtCrowdAgent* ag = impl_->crowd->getEditableAgent(i);
        const Impl::StagedAgent& s = staged[static_cast<core::usize>(i)];
        ag->active = (s.active != 0u);
        if (!ag->active) continue;

        ag->state            = s.state;
        ag->partial          = (s.partial != 0u);
        ag->targetState      = s.targetState;
        ag->targetReplan     = (s.targetReplan != 0u);
        ag->topologyOptTime  = s.topologyOptTime;
        ag->desiredSpeed     = s.desiredSpeed;
        ag->targetReplanTime = s.targetReplanTime;

        std::memcpy(ag->npos, s.npos, sizeof(ag->npos));
        std::memcpy(ag->disp, s.disp, sizeof(ag->disp));
        std::memcpy(ag->dvel, s.dvel, sizeof(ag->dvel));
        std::memcpy(ag->nvel, s.nvel, sizeof(ag->nvel));
        std::memcpy(ag->vel, s.vel, sizeof(ag->vel));
        std::memcpy(ag->targetPos, s.targetPos, sizeof(ag->targetPos));

        ag->targetRef      = static_cast<dtPolyRef>(s.targetRef);
        ag->targetPathqRef = static_cast<dtPathQueueRef>(s.targetPathqRef);
        ag->params         = s.params;
        ag->ncorners       = s.ncorners;
        std::memcpy(ag->cornerVerts, s.cornerVerts, sizeof(ag->cornerVerts));
        std::memcpy(ag->cornerFlags, s.cornerFlags, sizeof(ag->cornerFlags));
        std::memcpy(ag->cornerPolys, s.cornerPolys, sizeof(ag->cornerPolys));

        if (!s.path.empty()) {
            ag->corridor.reset(s.path[0], s.cpos);
            ag->corridor.setCorridor(s.ctgt, s.path.data(), static_cast<int>(s.path.size()));
        } else {
            ag->corridor.reset(0, s.cpos);
        }
        ag->boundary.reset();
        ag->nneis = 0;
    }

    return true;
}

core::u64 NavWorld::compute_crowd_hash() const noexcept {
    if (!impl_->crowd) return 0;
    std::vector<core::u8> buf;
    buf.reserve(static_cast<core::usize>(impl_->crowd->getAgentCount()) * 96);
    core::LeWriter w(buf);
    w.write_u32(2u); // Hash schema v2: includes full corridor position, target, and polygon sequence (A014)
    for (core::i32 i = 0; i < impl_->crowd->getAgentCount(); ++i) {
        const dtCrowdAgent* ag = impl_->crowd->getAgent(i);
        if (!ag || !ag->active) continue;
        w.write_i32(i);
        w.write_u8(ag->state);
        w.write_u8(ag->targetState);
        w.write_f32(ag->npos[0]);
        w.write_f32(ag->npos[1]);
        w.write_f32(ag->npos[2]);
        w.write_f32(ag->vel[0]);
        w.write_f32(ag->vel[1]);
        w.write_f32(ag->vel[2]);
        w.write_f32(ag->targetPos[0]);
        w.write_f32(ag->targetPos[1]);
        w.write_f32(ag->targetPos[2]);
        w.write_u64(static_cast<core::u64>(ag->targetRef));

        const float* cpos = ag->corridor.getPos();
        const float* ctgt = ag->corridor.getTarget();
        w.write_f32(cpos[0]);
        w.write_f32(cpos[1]);
        w.write_f32(cpos[2]);
        w.write_f32(ctgt[0]);
        w.write_f32(ctgt[1]);
        w.write_f32(ctgt[2]);
        const core::i32 npath = ag->corridor.getPathCount();
        const dtPolyRef* path = ag->corridor.getPath();
        w.write_i32(npath);
        for (core::i32 p = 0; p < npath; ++p) {
            w.write_u64(static_cast<core::u64>(path[p]));
        }
    }
    return core::xxh3_64(buf.data(), buf.size(), 0x445443524F574432ULL);
}

} // namespace ae::physics
