// examples/v3_playable_3d/game.cpp — Reify v0.3.2 Pure SDK-Consumer Playable 3D Reference Game.
// Exports: ae_game_v3_entry (ABI v3), ae_rig_pose_v1_entry (shared-mesh dual rigs),
//          ae_cut_v1_entry (public/secret boundary), ae_dynamic_mesh_v1_entry (Dual-Contouring cleaved mesh).
#include "ae/abi_v3.h"
#include "ae/continuum/matter_cleave.hpp"
#include "ae/core/det_math.hpp"
#include "ae/core/hash.hpp"
#include "ae/cut_desc_v1.h"
#include "ae/physics/physics_world.hpp"
#include "ae/rig_pose_v1.h"
#include "ae/sim/eikonal_crowd.hpp"

#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <type_traits>

namespace {

constexpr uint64_t kMagic               = 0xAE03504C41593344ULL;
constexpr uint32_t kSchemaVersion       = 1u;
constexpr uint32_t kMaxProj             = 4u;
constexpr uint32_t kProjTtlTicks        = 42u;
constexpr uint32_t kMaxStepContacts     = 8u;
constexpr uint32_t kActionTriggerTrap   = 22u;
constexpr uint32_t kActionSetSecretSeed = 23u;
constexpr uint32_t kBoneCount           = 8u;
constexpr uint32_t kMorphCount          = 3u;
constexpr uint32_t kPhysSnapCap         = 24576u;
constexpr uint32_t kMaxCleavedVerts     = 3072u;
constexpr uint32_t kMaxCleavedIndices   = 18432u;
constexpr uint32_t kPublicPageBytes     = 303104u; // 74 * 4096 bytes
constexpr uint32_t kStateTotalBytes     = kPublicPageBytes + 4096u; // 75 * 4096 bytes
constexpr uint32_t kGridDim             = 32u;
constexpr uint32_t kCleavedMeshSlotId   = 4u;
constexpr float    kArenaHalfX          = 7.0f;
constexpr float    kArenaHalfZ          = 5.0f;
constexpr float    kDt                  = 1.0f / 60.0f;

// Canonical ae::ui memory-order RGBA8 colors (`0xAABBGGRR`: R=[7:0], G=[15:8], B=[23:16], A=[31:24]).
// Shared directly between g_build_frame() and g_extract_step_events() via ae_hud_rgba_to_argb().
constexpr uint32_t kHudPanelBgRgba8     = 0xFF201610u; // #101620 dark navy backing
constexpr uint32_t kHudTextFgRgba8      = 0xFFFCF8F8u; // #F8F8FC high-contrast primary HUD text
constexpr uint32_t kHudSubFgRgba8       = 0xFFF5E8DCu; // #DCE8F5 high-contrast control legend text

inline float fclamp(float v, float lo, float hi) noexcept { return (v < lo) ? lo : ((v > hi) ? hi : v); }
inline float fabsDet(float v) noexcept { return (v < 0.0f) ? -v : v; }
inline float flerp(float a, float b, float t) noexcept { return a + (b - a) * t; }

// Exact 64-byte trivial POD layout matching ae::gfx::ReifyVertex (zero gfx header coupling in game plugin).
struct alignas(16) PackedReifyVertex {
    float    pos[3];
    float    u;
    float    norm[3];
    float    v;
    float    tangent[4];
    uint32_t material_index;
    float    rough_scale;
    float    metal_scale;
    float    ao;
};
static_assert(sizeof(PackedReifyVertex) == 64u);
static_assert(alignof(PackedReifyVertex) == 16u);
static_assert(std::is_trivial_v<PackedReifyVertex>);
static_assert(std::is_standard_layout_v<PackedReifyVertex>);

struct ProjSlot {
    uint32_t active, ttl, body_idx, body_gen;
    float    pos[3], prev_pos[3], vel[3];
};

struct StoredContact {
    uint32_t entity_a, entity_b, kind, pad0;
    float    world_pos[3], world_normal[3], impulse;
};

struct alignas(16) PublicFieldsHeader {
    uint64_t magic;
    uint32_t schema_version, breached;
    uint64_t seed, tick, breach_tick;
    int32_t  score, hp, move_x, move_z;
    float    player_pos[3], prev_player_pos[3], player_vel[3];
    uint32_t player_grounded;
    float    player_phase, prev_player_phase;
    float    pursuer_pos[3], prev_pursuer_pos[3], pursuer_grid[2], pursuer_vel[2];
    float    pursuer_cohesion, pursuer_phase, prev_pursuer_phase;
    uint32_t pursuer_arrived, pursuer_body_idx, pursuer_body_gen;
    uint32_t barrier_body_idx, barrier_body_gen;
    uint32_t cleaved_body_idx[2], cleaved_body_gen[2];
    uint32_t active_proj_count, phys_body_count;
    ProjSlot proj[kMaxProj];
    uint32_t wall_frag_count, wall_frag_tris;
    uint32_t cleaved_vert_count, cleaved_index_count;
    float    cleaved_box_center[2][3];
    float    cleaved_box_half[2][3];
    uint32_t step_contact_count, _pad_c;
    StoredContact step_contacts[kMaxStepContacts];
    uint64_t wall_cleave_hash, crowd_hash, phys_layer_a_hash;
    uint32_t trap_triggered, trap_damage_public, audio_bits, audio_phase_q16, phys_snap_len, _pad0;
    uint64_t config_xxh3_64, data_pack_xxh3_64, public_hash_64, full_state_hash_64;
    AeRationalClock clock;
    char     last_error[128];
};

constexpr size_t kPublicUsedBytes =
    sizeof(PublicFieldsHeader) +
    kPhysSnapCap +
    sizeof(PackedReifyVertex) * kMaxCleavedVerts +
    sizeof(uint32_t) * kMaxCleavedIndices;
static_assert(kPublicUsedBytes <= kPublicPageBytes);

struct alignas(64) PlayableState {
    // --- Pages 0..73 [0 .. 303103]: PUBLIC_VIEW (100% self-contained POD) ---
    PublicFieldsHeader           h;
    uint8_t                      phys_snap[kPhysSnapCap];
    alignas(16) PackedReifyVertex cleaved_verts[kMaxCleavedVerts];
    uint32_t                     cleaved_indices[kMaxCleavedIndices];
    uint8_t                      pub_pad[kPublicPageBytes - kPublicUsedBytes];

    // --- Page 74 [303104 .. 307199]: SECRET_STATE ---
    uint64_t arena_secret_seed;
    uint8_t  secret_pad[4096u - 8u];
};

static_assert(sizeof(PlayableState) == kStateTotalBytes);
static_assert(offsetof(PlayableState, arena_secret_seed) == kPublicPageBytes);
static_assert(alignof(PlayableState) >= 64u);
static_assert(std::is_trivial_v<PlayableState>);
static_assert(std::is_standard_layout_v<PlayableState>);

uint32_t worldToCell(float w, float halfExt) noexcept {
    return static_cast<uint32_t>(fclamp((w + halfExt) / (2.0f * halfExt), 0.02f, 0.98f) * float(kGridDim - 1u));
}

float cellToWorld(float c, float halfExt) noexcept {
    return (c / float(kGridDim - 1u)) * (2.0f * halfExt) - halfExt;
}

bool initPhysicsArena(ae::physics::PhysicsWorld& pw,
                      uint32_t& outBarIdx, uint32_t& outBarGen,
                      uint32_t& outPurIdx, uint32_t& outPurGen) {
    ae::physics::PhysicsWorldConfig cfg{};
    cfg.temp_allocator_bytes = 2u * 1024u * 1024u;
    cfg.num_threads = 1u; cfg.max_bodies = 64u;
    cfg.max_body_pairs = 256u; cfg.max_contact_constraints = 256u;
    cfg.gravity = {0.0f, -9.81f, 0.0f};
    if (!pw.init(cfg)) return false;
    const auto flr = pw.add_static_box({0.0f, -0.5f, 0.0f}, {8.0f, 0.5f, 6.0f});
    pw.set_body_entity_material(flr, 1u, 1u);
    const auto wn = pw.add_static_box({0.0f, 1.5f, -5.6f}, {8.0f, 1.5f, 0.4f});
    pw.set_body_entity_material(wn, 2u, 5u);
    const auto ws = pw.add_static_box({0.0f, 1.5f,  5.6f}, {8.0f, 1.5f, 0.4f});
    pw.set_body_entity_material(ws, 3u, 5u);
    const auto ww = pw.add_static_box({-7.6f, 1.5f, 0.0f}, {0.4f, 1.5f, 6.0f});
    pw.set_body_entity_material(ww, 4u, 5u);
    const auto we = pw.add_static_box({ 7.6f, 1.5f, 0.0f}, {0.4f, 1.5f, 6.0f});
    pw.set_body_entity_material(we, 5u, 5u);
    const auto bar = pw.add_static_box({0.0f, 1.25f, 0.0f}, {0.35f, 1.25f, 5.2f});
    pw.set_body_entity_material(bar, 10u, 2u);
    outBarIdx = bar.index; outBarGen = bar.generation;
    const auto pur = pw.add_kinematic_box({3.4f, 0.9f, -0.6f}, {0.50f, 0.95f, 0.50f});
    pw.set_body_entity_material(pur, 102u, 4u);
    outPurIdx = pur.index; outPurGen = pur.generation;
    pw.optimize_broad_phase();
    return true;
}

void configureCrowd(ae::sim::crowd::EikonalCrowdWorld& cw, const PlayableState& s) {
    ae::sim::crowd::CrowdConfig cc{};
    cc.dt = kDt; cc.max_speed = 9.0f; cc.surround_radius = 6.0f; cc.arrival_radius = 1.6f;
    cc.eikonal_sweeps = 2u; cc.replan_interval_ticks = 1u; cc.enable_surround = 1u;
    cw.init(kGridDim, kGridDim, 1u, cc);
    cw.fill_base_cost(1.0f);
    const uint32_t mid = kGridDim / 2u;
    cw.set_obstacle_rect(mid - 1u, 0u, mid, kGridDim - 1u);
    if (s.h.breached != 0u) {
        for (uint32_t y = 11u; y <= 21u; ++y) {
            cw.set_cell_cost(mid - 1u, y, 1.0f);
            cw.set_cell_cost(mid,      y, 1.0f);
        }
    }
    cw.clear_targets();
    cw.add_target(worldToCell(s.h.player_pos[0], kArenaHalfX), worldToCell(s.h.player_pos[2], kArenaHalfZ));
    cw.set_agent(0u, s.h.pursuer_grid[0], s.h.pursuer_grid[1], s.h.pursuer_vel[0], s.h.pursuer_vel[1], s.h.pursuer_cohesion);
    cw.solve_eikonal(1u);
}

uint64_t computeCrowdStateHash(const PlayableState& s) noexcept {
    struct CrowdDigest { float gx, gz, vx, vz, coh; uint32_t arr, br; } d{
        s.h.pursuer_grid[0], s.h.pursuer_grid[1],
        s.h.pursuer_vel[0], s.h.pursuer_vel[1],
        s.h.pursuer_cohesion,
        s.h.pursuer_arrived, s.h.breached
    };
    return ae::core::xxh3_64(&d, sizeof(d), 0x43524F5744563033ULL);
}

void cleaveBarrierMatterIntoState(PlayableState& s) {
    using namespace ae::continuum::matter;
    MatterVolume mv;
    MatterVolumeConfig cfg{};
    cfg.max_active_bricks = 128u; cfg.cell_size_m = 2.0f / 23.0f; cfg.origin_local = {-1.0f, -1.0f, -1.0f};
    mv.init(cfg);
    (void)mv.populate_chamfered_pillar({0.28f, 0.72f, 0.72f}, 0.04f, 2u);
    CleaveBladeBox blade{};
    blade.center = {0.0f, 0.0f, 0.0f}; blade.half_extents = {0.42f, 0.85f, 0.24f};
    blade.seed = static_cast<uint32_t>(s.h.seed & 0xFFFFFFFFu);
    (void)mv.apply_blade_box_cleave(blade);
    (void)mv.resolve_checkerboard_saddles();
    (void)mv.extract_dirty_bricks(1u);
    const FragmentAssembly fa = mv.assemble_fragments();

    s.h.wall_frag_count     = static_cast<uint32_t>(fa.fragments.size());
    s.h.wall_frag_tris      = fa.total_tris;
    s.h.wall_cleave_hash    = fa.assembly_hash;
    s.h.cleaved_vert_count  = 0u;
    s.h.cleaved_index_count = 0u;
    std::memset(s.cleaved_verts, 0, sizeof(s.cleaved_verts));
    std::memset(s.cleaved_indices, 0, sizeof(s.cleaved_indices));

    // Map local Dual-Contouring pillar coordinates (half_extents 0.28 x 0.72 x 0.72) into the
    // arena barrier volume (0.65m thick x 2.40m tall x 10.0m wide) centered at (0, 1.2, 0).
    constexpr float kSx = 0.325f / 0.28f;
    constexpr float kSy = 1.200f / 0.72f;
    constexpr float kSz = 5.000f / 0.72f;
    constexpr float kTy = 1.200f;

    for (size_t fi = 0u; fi < fa.fragments.size(); ++fi) {
        const auto& frag = fa.fragments[fi];
        float minP[3] = { 1e9f,  1e9f,  1e9f};
        float maxP[3] = {-1e9f, -1e9f, -1e9f};
        const uint32_t baseV = s.h.cleaved_vert_count;

        for (size_t vi = 0u; vi < frag.verts.size(); ++vi) {
            if (s.h.cleaved_vert_count >= kMaxCleavedVerts) break;
            const auto& mvtx = frag.verts[vi];
            const float wx = mvtx.local_pos.x * kSx;
            const float wy = mvtx.local_pos.y * kSy + kTy;
            const float wz = mvtx.local_pos.z * kSz;

            if (wx < minP[0]) minP[0] = wx;
            if (wy < minP[1]) minP[1] = wy;
            if (wz < minP[2]) minP[2] = wz;
            if (wx > maxP[0]) maxP[0] = wx;
            if (wy > maxP[1]) maxP[1] = wy;
            if (wz > maxP[2]) maxP[2] = wz;

            // Inverse-transpose normal transform for non-uniform scale (kSx, kSy, kSz).
            float nx = mvtx.normal.x / kSx;
            float ny = mvtx.normal.y / kSy;
            float nz = mvtx.normal.z / kSz;
            const float nlen = ae::core::det_sqrt(nx * nx + ny * ny + nz * nz);
            if (nlen > 1e-6f) {
                nx /= nlen; ny /= nlen; nz /= nlen;
            } else {
                nx = 0.0f; ny = 1.0f; nz = 0.0f;
            }
            // Deterministic tangent orthogonal to normal.
            float tx = (fabsDet(ny) < 0.9f) ? -nz : 0.0f;
            float ty = (fabsDet(ny) < 0.9f) ? 0.0f : -nz;
            float tz = (fabsDet(ny) < 0.9f) ? nx : ny;
            const float tlen = ae::core::det_sqrt(tx * tx + ty * ty + tz * tz);
            if (tlen > 1e-6f) { tx /= tlen; ty /= tlen; tz /= tlen; }
            else { tx = 1.0f; ty = 0.0f; tz = 0.0f; }

            PackedReifyVertex pv{};
            pv.pos[0]         = wx;
            pv.pos[1]         = wy;
            pv.pos[2]         = wz;
            pv.u              = wz * 0.15f + 0.5f;
            pv.v              = wy * 0.40f;
            pv.norm[0]        = nx;
            pv.norm[1]        = ny;
            pv.norm[2]        = nz;
            pv.tangent[0]     = tx;
            pv.tangent[1]     = ty;
            pv.tangent[2]     = tz;
            pv.tangent[3]     = 1.0f;
            pv.material_index = 2u;
            // Newly exposed interior cleavage faces carry distinct roughness & cavity AO.
            pv.rough_scale    = (mvtx.cut_exposed != 0u) ? 1.25f : 1.0f;
            pv.metal_scale    = (mvtx.cut_exposed != 0u) ? 0.50f : 1.0f;
            pv.ao             = (mvtx.cut_exposed != 0u) ? 0.68f : 1.0f;
            s.cleaved_verts[s.h.cleaved_vert_count++] = pv;
        }

        const uint32_t fragVertLimit = s.h.cleaved_vert_count - baseV;
        for (const auto& tri : frag.tris) {
            if (s.h.cleaved_index_count + 3u > kMaxCleavedIndices) break;
            if (tri.v[0] >= fragVertLimit || tri.v[1] >= fragVertLimit || tri.v[2] >= fragVertLimit) continue;
            s.cleaved_indices[s.h.cleaved_index_count++] = baseV + tri.v[0];
            s.cleaved_indices[s.h.cleaved_index_count++] = baseV + tri.v[1];
            s.cleaved_indices[s.h.cleaved_index_count++] = baseV + tri.v[2];
        }

        if (fi < 2u && maxP[0] > minP[0]) {
            for (int k = 0; k < 3; ++k) {
                s.h.cleaved_box_center[fi][k] = 0.5f * (minP[k] + maxP[k]);
                s.h.cleaved_box_half[fi][k]   = fclamp(0.5f * (maxP[k] - minP[k]), 0.10f, 6.0f);
            }
        }
    }
}

bool capturePhysicsIntoState(const ae::physics::PhysicsWorld& pw, PlayableState& s) {
    ae::physics::PhysicsSnapshot snap{};
    if (!pw.save_snapshot(snap) || snap.bytes.size() > kPhysSnapCap) return false;
    s.h.phys_snap_len = static_cast<uint32_t>(snap.bytes.size());
    std::memcpy(s.phys_snap, snap.bytes.data(), snap.bytes.size());
    if (snap.bytes.size() < kPhysSnapCap) std::memset(s.phys_snap + snap.bytes.size(), 0, kPhysSnapCap - snap.bytes.size());
    s.h.phys_body_count   = static_cast<uint32_t>(pw.layer_a_body_count());
    s.h.phys_layer_a_hash = pw.compute_layer_a_hash();
    return true;
}

bool restorePhysicsFromState(ae::physics::PhysicsWorld& pw, const PlayableState& s) {
    uint32_t dI = 0u, dG = 0u, pI = 0u, pG = 0u;
    if (!initPhysicsArena(pw, dI, dG, pI, pG)) return false;
    if (s.h.phys_snap_len == 0u || s.h.phys_snap_len > kPhysSnapCap) return false;
    ae::physics::PhysicsSnapshot snap{};
    snap.bytes.assign(s.phys_snap, s.phys_snap + s.h.phys_snap_len);
    return pw.restore_snapshot(snap, nullptr, /*allow_topology_rebuild=*/true);
}

uint64_t computePublicHash(const PlayableState& s) noexcept {
    return ae::core::xxh3_64(&s.h, offsetof(PublicFieldsHeader, public_hash_64), 0xAE031001ULL);
}

uint64_t computeFullHash(const PlayableState& s) noexcept {
    const uint64_t h0 = computePublicHash(s);
    return ae::core::xxh3_64(&s.arena_secret_seed, sizeof(s.arena_secret_seed), h0 ^ 0xAE031002ULL);
}

void setMat4(float m[16], float sx, float sy, float sz, float tx, float ty, float tz) noexcept {
    std::memset(m, 0, sizeof(float) * 16u);
    m[0] = sx; m[5] = sy; m[10] = sz; m[15] = 1.0f;
    m[12] = tx; m[13] = ty; m[14] = tz;
}

AeRigDualQuatV1 makeDQ(float ax, float ay, float az, float ang, float tx, float ty, float tz) noexcept {
    const float hs = ae::core::det_sin(0.5f * ang), hc = ae::core::det_cos(0.5f * ang);
    const float rx = ax * hs, ry = ay * hs, rz = az * hs, rw = hc;
    AeRigDualQuatV1 q{};
    q.real[0] = rx; q.real[1] = ry; q.real[2] = rz; q.real[3] = rw;
    q.dual[0] = 0.5f * ( tx * rw + ty * rz - tz * ry);
    q.dual[1] = 0.5f * (-tx * rz + ty * rw + tz * rx);
    q.dual[2] = 0.5f * ( tx * ry - ty * rx + tz * rw);
    q.dual[3] = 0.5f * (-tx * rx - ty * ry - tz * rz);
    return q;
}

void g_get_spec(AeGameSpecV3* out) {
    if (!out) return;
    std::memset(out, 0, sizeof(*out));
    out->abi_version = AE_ABI_VERSION_3; out->struct_size = sizeof(AeGameSpecV3);
    out->layout_hash = ae_abi_v3_compute_layout_hash(); out->default_seed = 20261230ULL;
    out->state_bytes = sizeof(PlayableState); out->state_align = alignof(PlayableState);
    out->state_schema_version = kSchemaVersion; out->max_entities = 32u; out->max_hud_slots = 4u;
    out->max_events_per_tick = 32u; out->render_width = 1280u; out->render_height = 720u;
    out->l3_required_cells = 1u; out->hash_algorithm = AE_HASH_ALGO_XXH3_64; out->endianness = AE_ENDIAN_LITTLE;
    out->capability_flags = AE_CAP_BIT_3D_SCENE | AE_CAP_BIT_TEXT_UI | AE_CAP_BIT_AUDIO | AE_CAP_BIT_CUSTOM_INVARIANTS;
    out->coords = ae_coord_contract_default(); out->clock = ae_clock_init_60hz_48khz(0ULL);
    std::memcpy(out->game_id, "v3_playable_3d", 15u);
    std::memcpy(out->version, "0.3.2", 6u);
}

int g_create(uint64_t seed, const uint8_t* cfg, uint32_t cfg_len, const uint8_t* dp, uint32_t dp_len, void* buf) {
    if (!buf) return AE_V3_ERR_INVALID_ARG;
    auto* s = static_cast<PlayableState*>(buf);
    std::memset(s, 0, sizeof(*s));
    s->h.magic = kMagic; s->h.schema_version = kSchemaVersion; s->h.seed = seed; s->h.hp = 100;
    s->h.player_pos[0] = -3.4f; s->h.player_pos[2] = 0.8f; s->h.player_grounded = 1u;
    std::memcpy(s->h.prev_player_pos, s->h.player_pos, sizeof(s->h.player_pos));
    s->h.pursuer_pos[0] = 3.4f; s->h.pursuer_pos[2] = -0.6f;
    std::memcpy(s->h.prev_pursuer_pos, s->h.pursuer_pos, sizeof(s->h.pursuer_pos));
    s->h.pursuer_grid[0] = fclamp((s->h.pursuer_pos[0] + kArenaHalfX) / (2.0f * kArenaHalfX) * float(kGridDim - 1u), 1.0f, float(kGridDim - 2u));
    s->h.pursuer_grid[1] = fclamp((s->h.pursuer_pos[2] + kArenaHalfZ) / (2.0f * kArenaHalfZ) * float(kGridDim - 1u), 1.0f, float(kGridDim - 2u));
    s->h.pursuer_cohesion = 0.85f;
    s->h.cleaved_body_idx[0] = 0xFFFFFFFFu;
    s->h.cleaved_body_idx[1] = 0xFFFFFFFFu;
    s->h.clock = ae_clock_init_60hz_48khz(0ULL);
    s->h.config_xxh3_64 = (cfg && cfg_len > 0u) ? ae::core::xxh3_64(cfg, cfg_len, 0ULL) : 0ULL;
    s->h.data_pack_xxh3_64 = (dp && dp_len > 0u) ? ae::core::xxh3_64(dp, dp_len, 0ULL) : 0ULL;
    if (cfg && cfg_len >= 8u) std::memcpy(&s->arena_secret_seed, cfg, 8u);
    else s->arena_secret_seed = seed ^ 0x5EC4E7A120261230ULL;

    ae::physics::PhysicsWorld physics;
    if (!initPhysicsArena(physics,
                          s->h.barrier_body_idx, s->h.barrier_body_gen,
                          s->h.pursuer_body_idx, s->h.pursuer_body_gen)) {
        return AE_V3_ERR_CORRUPT_STATE;
    }
    ae::sim::crowd::EikonalCrowdWorld crowd;
    configureCrowd(crowd, *s);
    if (!capturePhysicsIntoState(physics, *s)) return AE_V3_ERR_CORRUPT_STATE;
    s->h.crowd_hash = computeCrowdStateHash(*s);
    s->h.public_hash_64 = computePublicHash(*s);
    s->h.full_state_hash_64 = computeFullHash(*s);
    return AE_V3_OK;
}

void g_destroy(void* buf) {
    if (!buf) return;
    std::memset(buf, 0, sizeof(PlayableState));
}

int g_step(void* buf, const AeInputEventV3* evs, uint32_t ev_cnt,
           const uint8_t*, uint32_t, const AeHostSpeedV3*,
           AeStepSummaryV3* out_sum, AeCommandResultV3* out_cr, uint32_t* io_cr) {
    if (!buf || !out_sum) return AE_V3_ERR_INVALID_ARG;
    auto* s = static_cast<PlayableState*>(buf);
    if (s->h.magic != kMagic) return AE_V3_ERR_CORRUPT_STATE;

    ae::physics::PhysicsWorld physics;
    if (!restorePhysicsFromState(physics, *s)) return AE_V3_ERR_CORRUPT_STATE;
    ae::sim::crowd::EikonalCrowdWorld crowd;
    configureCrowd(crowd, *s);

    // Snapshot pre-step poses for sub-tick visual interpolation (alpha in [0, 1]).
    std::memcpy(s->h.prev_player_pos, s->h.player_pos, sizeof(s->h.player_pos));
    std::memcpy(s->h.prev_pursuer_pos, s->h.pursuer_pos, sizeof(s->h.pursuer_pos));
    s->h.prev_player_phase  = s->h.player_phase;
    s->h.prev_pursuer_phase = s->h.pursuer_phase;
    for (uint32_t p = 0u; p < kMaxProj; ++p) {
        std::memcpy(s->h.proj[p].prev_pos, s->h.proj[p].pos, sizeof(s->h.proj[p].pos));
    }

    s->h.audio_bits         = 0u;
    s->h.step_contact_count = 0u;
    uint32_t written = 0u;
    const uint32_t cap = io_cr ? *io_cr : 0u;
    for (uint32_t i = 0u; i < ev_cnt; ++i) {
        const auto& ev = evs[i];
        AeCommandResultV3 cr{}; cr.command_id = ev.command_id; cr.status = AE_CMD_ACCEPTED;
        const bool isMoveKey = ((ev.action == 1u || ev.action == 2u) && ev.v[2] != 0);
        if (isMoveKey) {
            s->h.move_x = (ev.v[0] > 0) ? 1 : ((ev.v[0] < 0) ? -1 : 0);
            s->h.move_z = (ev.v[1] > 0) ? -1 : ((ev.v[1] < 0) ? 1 : 0);
        } else if (ev.action == 7u && (ev.flags & 1u) != 0u) {
            if (s->h.player_grounded != 0u) {
                s->h.player_vel[1] = 5.8f;
                s->h.player_grounded = 0u;
                s->h.audio_bits |= 1u;
            }
        } else if (((ev.action == 1u && ev.v[2] == 0) || ev.action == 10u) && (ev.flags & 1u) != 0u) {
            for (uint32_t p = 0u; p < kMaxProj; ++p) {
                if (s->h.proj[p].active == 0u) {
                    const ae::core::Vec3 sp{s->h.player_pos[0] + 0.7f, s->h.player_pos[1] + 1.15f, s->h.player_pos[2]};
                    const auto bh = physics.add_dynamic_sphere(sp, 0.22f, 1.5f);
                    if (bh.valid()) {
                        physics.set_body_entity_material(bh, 201u + p, 3u);
                        physics.set_body_linear_velocity(bh, {11.5f, 1.4f, 0.0f});
                        s->h.proj[p] = {
                            1u, kProjTtlTicks, bh.index, bh.generation,
                            {sp.x, sp.y, sp.z}, {sp.x, sp.y, sp.z}, {11.5f, 1.4f, 0.0f}
                        };
                        s->h.audio_bits |= 2u;
                    }
                    break;
                }
            }
        } else if (ev.action == 16u && (ev.flags & 1u) != 0u && s->h.breached == 0u) {
            s->h.breached = 1u; s->h.breach_tick = s->h.tick;
            cleaveBarrierMatterIntoState(*s);
            (void)physics.remove_body({s->h.barrier_body_idx, s->h.barrier_body_gen});
            s->h.barrier_body_idx = 0xFFFFFFFFu; s->h.barrier_body_gen = 0u;
            // Register real Jolt static colliders matching the Dual-Contouring cleaved fragment bounds.
            for (uint32_t fi = 0u; fi < 2u && fi < s->h.wall_frag_count; ++fi) {
                const auto fbh = physics.add_static_box(
                    {s->h.cleaved_box_center[fi][0], s->h.cleaved_box_center[fi][1], s->h.cleaved_box_center[fi][2]},
                    {s->h.cleaved_box_half[fi][0],   s->h.cleaved_box_half[fi][1],   s->h.cleaved_box_half[fi][2]});
                if (fbh.valid()) {
                    physics.set_body_entity_material(fbh, 11u + fi, 2u);
                    s->h.cleaved_body_idx[fi] = fbh.index;
                    s->h.cleaved_body_gen[fi] = fbh.generation;
                }
            }
            physics.optimize_broad_phase();
            const uint32_t mid = kGridDim / 2u;
            for (uint32_t y = 11u; y <= 21u; ++y) {
                crowd.set_cell_cost(mid - 1u, y, 1.0f);
                crowd.set_cell_cost(mid,      y, 1.0f);
            }
            crowd.solve_eikonal(1u);
            s->h.score += 25; s->h.audio_bits |= 4u;
        } else if (ev.action == kActionTriggerTrap) {
            s->h.trap_triggered = 1u;
            s->h.trap_damage_public = static_cast<uint32_t>(10ULL + (s->arena_secret_seed % 30ULL));
            s->h.hp = (s->h.hp > static_cast<int32_t>(s->h.trap_damage_public))
                ? (s->h.hp - static_cast<int32_t>(s->h.trap_damage_public)) : 1;
        } else if (ev.action == kActionSetSecretSeed) {
            s->arena_secret_seed = static_cast<uint64_t>(ev.v[0]);
        }
        if (out_cr && written < cap) out_cr[written++] = cr;
    }
    if (io_cr) *io_cr = written;

    // 1. Player WASD movement resolved against real Jolt PhysicsWorld via cast_capsule_sweep.
    float mx = float(s->h.move_x), mz = float(s->h.move_z);
    const float mlen = ae::core::det_sqrt(mx * mx + mz * mz);
    if (mlen > 0.01f) { mx /= mlen; mz /= mlen; }
    s->h.player_vel[0] = mx * 4.4f;
    s->h.player_vel[2] = mz * 4.4f;
    float stepDx = s->h.player_vel[0] * kDt;
    float stepDz = s->h.player_vel[2] * kDt;
    if (fabsDet(stepDx) > 1e-5f || fabsDet(stepDz) > 1e-5f) {
        ae::physics::SweepHit sweepHits[8]{};
        const ae::core::Vec3 capsuleStart{
            s->h.player_pos[0], s->h.player_pos[1] + 0.90f, s->h.player_pos[2]
        };
        const ae::core::usize hitCnt = physics.cast_capsule_sweep(
            capsuleStart, {stepDx, 0.0f, stepDz}, 0.36f, 0.45f, sweepHits, 8u);
        for (ae::core::usize hi = 0u; hi < hitCnt; ++hi) {
            const auto& sh = sweepHits[hi];
            if (sh.object_layer != ae::physics::ObjectLayers::kStaticWorld) continue;
            if (sh.fraction < 1.0f) {
                const float safeFrac = fclamp(sh.fraction - 0.02f, 0.0f, 1.0f);
                const float remFrac  = 1.0f - safeFrac;
                const float remX = stepDx * remFrac;
                const float remZ = stepDz * remFrac;
                const float dotN = remX * sh.normal.x + remZ * sh.normal.z;
                const float slideX = (dotN < 0.0f) ? (remX - dotN * sh.normal.x) : remX;
                const float slideZ = (dotN < 0.0f) ? (remZ - dotN * sh.normal.z) : remZ;
                stepDx = stepDx * safeFrac + slideX;
                stepDz = stepDz * safeFrac + slideZ;
                break;
            }
        }
    }
    s->h.player_pos[0] = fclamp(s->h.player_pos[0] + stepDx, -6.4f, 6.4f);
    s->h.player_pos[2] = fclamp(s->h.player_pos[2] + stepDz, -4.4f, 4.4f);
    if (s->h.player_grounded == 0u || s->h.player_vel[1] > 0.0f) {
        s->h.player_pos[1] += s->h.player_vel[1] * kDt;
        s->h.player_vel[1] -= 15.0f * kDt;
        if (s->h.player_pos[1] <= 0.0f) {
            s->h.player_pos[1] = 0.0f;
            s->h.player_vel[1] = 0.0f;
            s->h.player_grounded = 1u;
        }
    }
    if (mlen > 0.01f) {
        s->h.player_phase += 0.045f;
        if (s->h.player_phase >= 1.0f) { s->h.player_phase -= 1.0f; s->h.audio_bits |= 1u; }
    }

    // 2. Step EikonalCrowdWorld pursuer and drive its real Jolt kinematic body velocity.
    crowd.clear_targets();
    crowd.add_target(worldToCell(s->h.player_pos[0], kArenaHalfX), worldToCell(s->h.player_pos[2], kArenaHalfZ));
    crowd.step(1u, 1u);
    s->h.pursuer_grid[0] = crowd.pos_x()[0];
    s->h.pursuer_grid[1] = crowd.pos_y()[0];
    const float nextPurX = fclamp(cellToWorld(s->h.pursuer_grid[0], kArenaHalfX), -6.4f, 6.4f);
    const float nextPurZ = fclamp(cellToWorld(s->h.pursuer_grid[1], kArenaHalfZ), -4.4f, 4.4f);
    const ae::physics::BodyHandle purBh{s->h.pursuer_body_idx, s->h.pursuer_body_gen};
    ae::physics::BodyTransform purTf{};
    if (physics.try_get_body_transform(purBh, purTf)) {
        physics.set_body_linear_velocity(
            purBh,
            {(nextPurX - purTf.pos.x) / kDt, (0.9f - purTf.pos.y) / kDt, (nextPurZ - purTf.pos.z) / kDt});
    }

    // 3. Step Jolt PhysicsWorld and process real PhysicsContactEvent records (zero 2D distance hacks).
    physics.step(kDt);
    ae::physics::PhysicsContactEvent physContacts[32]{};
    const ae::core::usize physContactCnt = physics.poll_contact_events(physContacts, 32u);

    bool projHitPursuer[kMaxProj]{};
    for (ae::core::usize ci = 0u; ci < physContactCnt; ++ci) {
        const auto& pc = physContacts[ci];
        if (s->h.step_contact_count < kMaxStepContacts) {
            auto& dst = s->h.step_contacts[s->h.step_contact_count++];
            dst.entity_a        = pc.entity_a;
            dst.entity_b        = pc.entity_b;
            dst.kind            = pc.kind;
            dst.pad0            = 0u;
            dst.world_pos[0]    = pc.world_pos[0];
            dst.world_pos[1]    = pc.world_pos[1];
            dst.world_pos[2]    = pc.world_pos[2];
            dst.world_normal[0] = pc.world_normal[0];
            dst.world_normal[1] = pc.world_normal[1];
            dst.world_normal[2] = pc.world_normal[2];
            dst.impulse         = pc.normal_impulse;
        }
        const bool aIsPur = (pc.entity_a == 102u);
        const bool bIsPur = (pc.entity_b == 102u);
        if (aIsPur && pc.entity_b >= 201u && pc.entity_b < 201u + kMaxProj) {
            projHitPursuer[pc.entity_b - 201u] = true;
        } else if (bIsPur && pc.entity_a >= 201u && pc.entity_a < 201u + kMaxProj) {
            projHitPursuer[pc.entity_a - 201u] = true;
        }
    }

    if (physics.try_get_body_transform(purBh, purTf)) {
        s->h.pursuer_pos[0] = fclamp(purTf.pos.x, -6.4f, 6.4f);
        s->h.pursuer_pos[1] = 0.0f;
        s->h.pursuer_pos[2] = fclamp(purTf.pos.z, -4.4f, 4.4f);
    } else {
        s->h.pursuer_pos[0] = nextPurX;
        s->h.pursuer_pos[2] = nextPurZ;
    }
    s->h.pursuer_vel[0] = crowd.vel_x()[0];
    s->h.pursuer_vel[1] = crowd.vel_y()[0];
    s->h.pursuer_cohesion = crowd.cohesion()[0];
    s->h.pursuer_arrived = (crowd.flags()[0] & ae::sim::crowd::kAgentFlagArrived) ? 1u : 0u;
    s->h.pursuer_phase += 0.032f;
    if (s->h.pursuer_phase >= 1.0f) s->h.pursuer_phase -= 1.0f;

    uint32_t liveProj = 0u;
    for (uint32_t p = 0u; p < kMaxProj; ++p) {
        auto& pr = s->h.proj[p];
        if (pr.active == 0u) continue;
        const ae::physics::BodyHandle bh{pr.body_idx, pr.body_gen};
        ae::physics::BodyTransform bt{};
        bool expired = (pr.ttl == 0u);
        if (projHitPursuer[p]) {
            s->h.score += 10;
            s->h.audio_bits |= 8u;
            expired = true;
        } else if (!expired && physics.try_get_body_transform(bh, bt)) {
            pr.pos[0] = bt.pos.x; pr.pos[1] = bt.pos.y; pr.pos[2] = bt.pos.z;
            pr.vel[0] = bt.lin_vel.x; pr.vel[1] = bt.lin_vel.y; pr.vel[2] = bt.lin_vel.z;
            if (pr.ttl > 0u) --pr.ttl;
        } else {
            expired = true;
        }
        if (expired) {
            (void)physics.remove_body(bh);
            std::memset(&pr, 0, sizeof(pr));
        } else {
            ++liveProj;
        }
    }
    s->h.active_proj_count = liveProj;

    // 4. Advance clock & commit deterministic hashes + embedded physics snapshot
    uint32_t ab = 0u; bool sub = false;
    (void)ae_clock_advance_tick(&s->h.clock, &ab, &sub);
    s->h.tick += 1u;
    if (!capturePhysicsIntoState(physics, *s)) return AE_V3_ERR_CORRUPT_STATE;
    s->h.crowd_hash = computeCrowdStateHash(*s);
    s->h.public_hash_64 = computePublicHash(*s);
    s->h.full_state_hash_64 = computeFullHash(*s);

    std::memset(out_sum, 0, sizeof(*out_sum));
    out_sum->tick = s->h.tick;
    out_sum->state_hash_64 = s->h.full_state_hash_64;
    out_sum->audio_sample_cursor = ae_clock_event_sample(&s->h.clock, s->h.tick, 0u);
    out_sum->l3_event_mask = 1ULL | (s->h.breached ? 2ULL : 0ULL) | (liveProj ? 4ULL : 0ULL);
    out_sum->config_xxh3_64 = s->h.config_xxh3_64;
    out_sum->data_pack_xxh3_64 = s->h.data_pack_xxh3_64;
    out_sum->exec_state = AE_EXEC_RUNNING;
    out_sum->entity_count = 2u + liveProj;
    out_sum->audio_blocks_due = ab;
    out_sum->command_result_count = written;
    out_sum->speed_num = 1u;
    out_sum->speed_den = 1u;
    return AE_V3_OK;
}

void g_bot_policy(const void* buf, uint32_t, AeInputEventV3* out_ev) {
    if (!buf || !out_ev) return;
    std::memset(out_ev, 0, sizeof(*out_ev));
    const auto* s = static_cast<const PlayableState*>(buf);
    const uint64_t tick = s->h.tick;
    out_ev->tick = tick; out_ev->command_id = static_cast<uint32_t>(tick + 1u);
    if      (tick == 4u)  { out_ev->action = 1u;  out_ev->flags = 1u; out_ev->v[0] =  0; out_ev->v[1] = 1; out_ev->v[2] = 'W'; }
    else if (tick == 12u) { out_ev->action = 1u;  out_ev->flags = 1u; out_ev->v[0] = -1; out_ev->v[1] = 1; out_ev->v[2] = 'A'; }
    else if (tick == 20u) { out_ev->action = 1u;  out_ev->flags = 0u; out_ev->v[0] = -1; out_ev->v[1] = 0; out_ev->v[2] = 'W'; }
    else if (tick == 26u) { out_ev->action = 1u;  out_ev->flags = 0u; out_ev->v[0] =  0; out_ev->v[1] = 0; out_ev->v[2] = 'A'; }
    else if (tick == 30u) { out_ev->action = 7u;  out_ev->flags = 1u; out_ev->v[0] =  1; }
    else if (tick == 34u) { out_ev->action = 16u; out_ev->flags = 1u; out_ev->v[0] =  1; }
    else if (tick == 40u || tick == 60u || tick == 80u) { out_ev->action = 1u; out_ev->flags = 1u; out_ev->v[0] = 1; }
}

void g_fuzz_event(const void* buf, uint64_t rng, uint32_t, AeInputEventV3* out_ev) {
    if (!buf || !out_ev) return;
    std::memset(out_ev, 0, sizeof(*out_ev));
    const auto* s = static_cast<const PlayableState*>(buf);
    out_ev->tick = s->h.tick; out_ev->command_id = static_cast<uint32_t>(s->h.tick + 1u);
    const uint32_t pick = static_cast<uint32_t>(rng % 7u);
    if      (pick == 0u) { out_ev->action = 1u;  out_ev->flags = 1u; out_ev->v[0] =  1; out_ev->v[1] = 0; out_ev->v[2] = 'D'; }
    else if (pick == 1u) { out_ev->action = 1u;  out_ev->flags = 1u; out_ev->v[0] = -1; out_ev->v[1] = 1; out_ev->v[2] = 'A'; }
    else if (pick == 2u) { out_ev->action = 1u;  out_ev->flags = 0u; out_ev->v[0] =  0; out_ev->v[1] = 0; out_ev->v[2] = 'W'; }
    else if (pick == 3u) { out_ev->action = 7u;  out_ev->flags = 1u; out_ev->v[0] =  1; }
    else if (pick == 4u) { out_ev->action = 1u;  out_ev->flags = 1u; out_ev->v[0] =  1; }
    else if (pick == 5u) { out_ev->action = 16u; out_ev->flags = 1u; out_ev->v[0] =  1; }
}

int g_check_invariants(const void* buf, const AeStepSummaryV3*, const AeStepSummaryV3*,
                       char* out_id, uint32_t cap) {
    if (!buf) return AE_V3_ERR_INVALID_ARG;
    const auto* s = static_cast<const PlayableState*>(buf);
    auto fail = [&](const char* code) {
        if (out_id && cap > 0u) std::snprintf(out_id, cap, "%s", code);
        return 1;
    };
    if (s->h.magic != kMagic) return fail("INV_CORRUPT_MAGIC");
    if (s->h.hp < 0 || s->h.hp > 100) return fail("INV_HP_OOB");
    if (fabsDet(s->h.player_pos[0]) > 7.2f || fabsDet(s->h.player_pos[2]) > 5.2f) return fail("INV_PLAYER_OOB");
    if (s->h.active_proj_count > kMaxProj || s->h.phys_body_count > 12u) return fail("INV_PHYSICS_BODY_LEAK");
    if (s->h.breached != 0u && (s->h.wall_frag_count < 2u || s->h.wall_frag_tris == 0u)) return fail("INV_CLEAVE_FRAGMENTS");
    return 0;
}

int g_build_frame(const void* cur_buf, const void* prev_buf, double alpha,
                  const AeFrameRecorderV3* rec, void* ctx) {
    if (!cur_buf || !rec || !ctx) return AE_V3_ERR_INVALID_ARG;
    const auto* s = static_cast<const PlayableState*>(cur_buf);
    const auto* p = prev_buf ? static_cast<const PlayableState*>(prev_buf) : nullptr;
    const float a = fclamp(static_cast<float>(alpha), 0.0f, 1.0f);

    const float* prevPl = p ? p->h.player_pos  : s->h.prev_player_pos;
    const float* prevPu = p ? p->h.pursuer_pos : s->h.prev_pursuer_pos;

    const float plX = flerp(prevPl[0], s->h.player_pos[0], a);
    const float plY = flerp(prevPl[1], s->h.player_pos[1], a);
    const float plZ = flerp(prevPl[2], s->h.player_pos[2], a);

    const float puX = flerp(prevPu[0], s->h.pursuer_pos[0], a);
    const float puY = flerp(prevPu[1], s->h.pursuer_pos[1], a);
    const float puZ = flerp(prevPu[2], s->h.pursuer_pos[2], a);

    if (rec->set_camera) {
        AeFrameCameraV3 cam{};
        cam.position[0] = -2.0f; cam.position[1] = 7.2f; cam.position[2] = 9.6f;
        cam.target[0] = 0.0f; cam.target[1] = 0.9f; cam.target[2] = 0.0f;
        cam.up[1] = 1.0f; cam.fov_y_deg = 46.0f; cam.z_near = 0.1f; cam.z_far = 80.0f;
        cam.aspect = 1280.0f / 720.0f; cam.exposure = 1.15f; cam.width = 1280u; cam.height = 720u;
        rec->set_camera(ctx, &cam);
    }
    if (rec->push_light) {
        AeFrameLightV3 sun{};
        sun.direction[0] = -0.42f; sun.direction[1] = -0.82f; sun.direction[2] = -0.38f;
        sun.color[0] = 1.0f; sun.color[1] = 0.95f; sun.color[2] = 0.88f;
        sun.intensity = 3.2f; sun.light_type = 0u;
        rec->push_light(ctx, &sun);
    }
    if (rec->push_instance_3d) {
        auto pushInst = [&](uint32_t id, uint32_t mesh, uint32_t mat,
                            float sx, float sy, float sz, float x, float y, float z,
                            float px, float py, float pz) {
            AeFrameInstance3DV3 inst{};
            inst.instance_id = id; inst.mesh_id = mesh; inst.material_id = mat;
            inst.skin_pose_offset = 0xFFFFFFFFu; inst.flags = 3u;
            setMat4(inst.transform, sx, sy, sz, x, y, z);
            setMat4(inst.prev_transform, sx, sy, sz, px, py, pz);
            rec->push_instance_3d(ctx, &inst);
        };
        pushInst(1u, 1u, 1u, 1.0f, 1.0f, 1.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f);
        pushInst(2u, 2u, 5u, 15.2f, 2.2f, 0.5f, 0.0f, 1.1f, -5.4f, 0.0f, 1.1f, -5.4f);
        if (s->h.breached == 0u) {
            pushInst(10u, 2u, 2u, 0.65f, 2.4f, 10.0f, 0.0f, 1.2f, 0.0f, 0.0f, 1.2f, 0.0f);
        } else {
            // Draw the real Dual-Contouring cleaved barrier triangles uploaded into mesh slot 4.
            pushInst(11u, kCleavedMeshSlotId, 2u, 1.0f, 1.0f, 1.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f);
        }
        pushInst(101u, 0u, 0u, 1.05f, 1.05f, 1.05f,
                 plX, plY, plZ, prevPl[0], prevPl[1], prevPl[2]);
        pushInst(102u, 0u, 4u, 1.05f, 1.05f, 1.05f,
                 puX, puY, puZ, prevPu[0], prevPu[1], prevPu[2]);
        for (uint32_t i = 0u; i < kMaxProj; ++i) {
            if (s->h.proj[i].active != 0u) {
                const auto& pr = s->h.proj[i];
                const float* prevPr = (p && p->h.proj[i].active != 0u) ? p->h.proj[i].pos : pr.prev_pos;
                const float rx = flerp(prevPr[0], pr.pos[0], a);
                const float ry = flerp(prevPr[1], pr.pos[1], a);
                const float rz = flerp(prevPr[2], pr.pos[2], a);
                pushInst(201u + i, 3u, 3u, 0.44f, 0.44f, 0.44f,
                         rx, ry, rz, prevPr[0], prevPr[1], prevPr[2]);
            }
        }
    }
    if (rec->push_2d_text_utf8) {
        char line1[128];
        std::snprintf(line1, sizeof(line1), "SCORE:%03d  HP:%03d  WALL:%s  TICK:%04llu",
                      s->h.score, s->h.hp, s->h.breached ? "BREACHED" : "INTACT",
                      static_cast<unsigned long long>(s->h.tick));
        AeFrame2DTextV3 t1{};
        t1.elem_id = 1u; t1.x = 16.0f; t1.y = 14.0f; t1.max_w = 520.0f; t1.max_h = 24.0f;
        t1.font_px = 18.0f;
        t1.color_rgba8 = kHudTextFgRgba8;
        t1.bg_rgba8    = kHudPanelBgRgba8;
        t1.text_byte_len = static_cast<uint32_t>(std::strlen(line1));
        rec->push_2d_text_utf8(ctx, &t1, line1);
        static constexpr const char* kCtrl = "WASD:MOVE  SPACE:JUMP  1:FIRE  R:CLEAVE";
        AeFrame2DTextV3 t2{};
        t2.elem_id = 2u; t2.x = 16.0f; t2.y = 46.0f; t2.max_w = 560.0f; t2.max_h = 22.0f;
        t2.font_px = 15.0f;
        t2.color_rgba8 = kHudSubFgRgba8;
        t2.bg_rgba8    = kHudPanelBgRgba8;
        t2.text_byte_len = static_cast<uint32_t>(std::strlen(kCtrl));
        rec->push_2d_text_utf8(ctx, &t2, kCtrl);
    }
    if (rec->push_2d_rect) {
        AeFrame2DRectV3 hpBar{};
        hpBar.elem_id = 3u; hpBar.x = 556.0f; hpBar.y = 16.0f;
        hpBar.w = fclamp(float(s->h.hp) * 1.6f, 4.0f, 160.0f); hpBar.h = 18.0f;
        hpBar.fill_rgba8 = 0xFF38D460u; hpBar.border_rgba8 = 0xFFFFFFFFu;
        hpBar.border_px = 1.5f; hpBar.corner_radius_px = 3.0f;
        rec->push_2d_rect(ctx, &hpBar);
        AeFrame2DRectV3 brBadge{};
        brBadge.elem_id = 4u; brBadge.x = 736.0f; brBadge.y = 16.0f; brBadge.w = 88.0f; brBadge.h = 18.0f;
        brBadge.fill_rgba8 = s->h.breached ? 0xFF28B8F5u : 0xFF3B6BE8u;
        brBadge.border_rgba8 = 0xFFFFFFFFu; brBadge.border_px = 1.5f; brBadge.corner_radius_px = 3.0f;
        rec->push_2d_rect(ctx, &brBadge);
    }
    return AE_V3_OK;
}

// Phase-continuous subtle ambient bed (spatial SFX cues are rendered cleanly via AeAudioEventV3).
int g_synth_audio(const void* buf, uint64_t start_sample, uint32_t frames, uint32_t sample_hz, float* pcm) {
    if (!buf || !pcm) return AE_V3_ERR_INVALID_ARG;
    const uint64_t sr = (sample_hz > 0u) ? static_cast<uint64_t>(sample_hz) : 48000ULL;
    // Exact integer-wrapped phase at 120 Hz (period = sr / 120 samples) => zero block-boundary clicks.
    const uint64_t period = (sr >= 120ULL) ? (sr / 120ULL) : 400ULL;
    const float invPeriod = 1.0f / static_cast<float>(period);
    for (uint32_t i = 0u; i < frames; ++i) {
        const uint64_t idx = (start_sample + static_cast<uint64_t>(i)) % period;
        const float ph = ae::core::kTwoPi * (static_cast<float>(idx) * invPeriod);
        const float sample = 0.025f * ae::core::det_sin(ph);
        pcm[2u * i]      = sample;
        pcm[2u * i + 1u] = sample;
    }
    return AE_V3_OK;
}

int g_extract_entities(const void* buf, AeEntityObsHeader* hdr, AeEntityObsRecord* recs, uint32_t cap) {
    if (!buf || !hdr) return AE_V3_ERR_INVALID_ARG;
    const auto* s = static_cast<const PlayableState*>(buf);
    const AeCoordContract cc = ae_coord_contract_default();
    std::memset(hdr, 0, sizeof(*hdr));
    hdr->magic = AE_ENTITY_OBS_MAGIC; hdr->version = AE_ENTITY_OBS_VERSION;
    hdr->record_stride = sizeof(AeEntityObsRecord); hdr->entity_count = 2u; hdr->entity_capacity = cap;
    hdr->coord_handedness = cc.handedness; hdr->coord_up_axis = cc.up_axis; hdr->coord_cam_fwd = cc.camera_forward;
    hdr->tick = s->h.tick; hdr->total_byte_len = sizeof(*hdr) + 2u * sizeof(AeEntityObsRecord);
    hdr->state_hash_64 = s->h.full_state_hash_64;
    if (!recs || cap < 2u) return AE_V3_ERR_BUFFER_TOO_SMALL;
    std::memset(recs, 0, 2u * sizeof(AeEntityObsRecord));
    recs[0].entity_id = 101u; recs[0].group_id = 1u; recs[0].health = s->h.hp; recs[0].max_health = 100;
    for (int k = 0; k < 3; ++k) recs[0].pos_um[k] = static_cast<int64_t>(s->h.player_pos[k] * 1000000.0f);
    recs[0].rot_xyzw[3] = 1.0f;
    recs[1].entity_id = 102u; recs[1].group_id = 2u; recs[1].health = 100; recs[1].max_health = 100;
    for (int k = 0; k < 3; ++k) recs[1].pos_um[k] = static_cast<int64_t>(s->h.pursuer_pos[k] * 1000000.0f);
    recs[1].rot_xyzw[3] = 1.0f; recs[1].flags = s->h.breached | (s->h.pursuer_arrived << 1u);
    return AE_V3_OK;
}

int g_extract_step_events(const void* buf, AeHudSlotV2* hud, uint32_t* io_hud,
                          AeContactEventV2* contacts, uint32_t* io_contacts,
                          AeAudioEventV3* audio, uint32_t* io_audio) {
    if (!buf) return AE_V3_ERR_INVALID_ARG;
    const auto* s = static_cast<const PlayableState*>(buf);
    const uint64_t pre_step_tick = (s->h.tick > 0ULL) ? (s->h.tick - 1ULL) : 0ULL;
    const uint64_t ev_sample_time = ae_clock_event_sample(&s->h.clock, pre_step_tick, 0u);

    if (io_hud) {
        if (hud && *io_hud >= 2u) {
            std::memset(hud, 0, 2u * sizeof(AeHudSlotV2));
            hud[0].slot_id  = 1u;
            hud[0].flags    = 1u; // active
            hud[0].x_px     = 16; hud[0].y_px = 14; hud[0].w_px = 520; hud[0].h_px = 24;
            hud[0].fg_rgba8 = ae_hud_rgba_to_argb(kHudTextFgRgba8);
            hud[0].bg_rgba8 = ae_hud_rgba_to_argb(kHudPanelBgRgba8);
            hud[0].hp       = static_cast<uint32_t>(s->h.hp > 0 ? s->h.hp : 0);
            hud[0].max_hp   = 100u;

            hud[1].slot_id  = 2u;
            hud[1].flags    = 1u; // active
            hud[1].x_px     = 16; hud[1].y_px = 46; hud[1].w_px = 560; hud[1].h_px = 22;
            hud[1].fg_rgba8 = ae_hud_rgba_to_argb(kHudSubFgRgba8);
            hud[1].bg_rgba8 = ae_hud_rgba_to_argb(kHudPanelBgRgba8);
            *io_hud = 2u;
        } else {
            *io_hud = 0u;
        }
    }
    if (io_contacts) {
        const uint32_t ccap = contacts ? *io_contacts : 0u;
        const uint32_t ccnt = (s->h.step_contact_count < ccap) ? s->h.step_contact_count : ccap;
        for (uint32_t ci = 0u; ci < ccnt; ++ci) {
            const auto& sc = s->h.step_contacts[ci];
            AeContactEventV2& dst = contacts[ci];
            std::memset(&dst, 0, sizeof(dst));
            dst.tick         = static_cast<uint32_t>(pre_step_tick);
            dst.attacker_id  = sc.entity_a;
            dst.defender_id  = sc.entity_b;
            dst.flags        = sc.kind;
            dst.damage       = ((sc.entity_a == 102u || sc.entity_b == 102u) &&
                                (sc.entity_a >= 201u || sc.entity_b >= 201u)) ? 10 : 0;
            dst.knockback_um = static_cast<int32_t>(fclamp(sc.impulse, -1000.0f, 1000.0f) * 1000.0f);
            dst.hit_x_um     = static_cast<int32_t>(fclamp(sc.world_pos[0], -100.0f, 100.0f) * 1000000.0f);
            dst.hit_y_um     = static_cast<int32_t>(fclamp(sc.world_pos[2], -100.0f, 100.0f) * 1000000.0f);
        }
        *io_contacts = ccnt;
    }
    if (io_audio) {
        uint32_t acnt = 0u;
        const uint32_t cap = audio ? *io_audio : 0u;
        const uint32_t bits = s->h.audio_bits;
        for (uint32_t b = 0u; b < 4u; ++b) {
            if (((bits >> b) & 1u) == 0u || acnt >= cap) continue;
            AeAudioEventV3& ev = audio[acnt++];
            std::memset(&ev, 0, sizeof(ev));
            ev.sample_time    = ev_sample_time;
            ev.cause_event_id = (pre_step_tick << 4u) | (b + 1u);
            ev.cue_id         = 100u + b;
            ev.bus_id         = 1u;
            ev.gain           = (b == 2u) ? 0.90f : 0.70f;
            ev.pitch          = 1.0f;
            ev.world_pos[0]   = s->h.player_pos[0];
            ev.world_pos[1]   = s->h.player_pos[1];
            ev.world_pos[2]   = s->h.player_pos[2];
        }
        *io_audio = acnt;
    }
    return AE_V3_OK;
}

int g_save_state(const void* buf, uint8_t* dst, uint32_t cap, uint32_t* out_len) {
    if (!buf || !out_len) return AE_V3_ERR_INVALID_ARG;
    *out_len = sizeof(PlayableState);
    if (!dst || cap < sizeof(PlayableState)) return AE_V3_ERR_BUFFER_TOO_SMALL;
    std::memcpy(dst, buf, sizeof(PlayableState));
    return AE_V3_OK;
}

int g_load_state(void* buf, const uint8_t* src, uint32_t len) {
    if (!buf || !src || len != sizeof(PlayableState)) return AE_V3_ERR_INVALID_ARG;
    const auto* cand = reinterpret_cast<const PlayableState*>(src);
    if (cand->h.magic != kMagic || cand->h.schema_version != kSchemaVersion ||
        cand->h.phys_snap_len == 0u || cand->h.phys_snap_len > kPhysSnapCap ||
        cand->h.cleaved_vert_count > kMaxCleavedVerts ||
        cand->h.cleaved_index_count > kMaxCleavedIndices) {
        return AE_V3_ERR_CORRUPT_STATE;
    }
    ae::physics::PhysicsWorld probe;
    if (!restorePhysicsFromState(probe, *cand)) {
        return AE_V3_ERR_CORRUPT_STATE;
    }
    std::memcpy(buf, src, sizeof(PlayableState));
    return AE_V3_OK;
}

int g_migrate(uint32_t from_v, const uint8_t* src, uint32_t len, void* dst) {
    return (from_v == kSchemaVersion) ? g_load_state(dst, src, len) : AE_V3_ERR_UNSUPPORTED_VER;
}

const char* g_last_error(const void* buf) { return buf ? static_cast<const PlayableState*>(buf)->h.last_error : ""; }
const char* g_outcome_name(uint32_t id) { return (id == 0u) ? "ongoing" : "completed"; }
const char* g_l3_name(uint32_t idx) { return (idx == 0u) ? "arena_active" : "unknown"; }
uint64_t    g_l3_mask(void) { return 1ULL; }

struct RigScratch {
    AeRigInstanceOverrideV1 ov[2];
    AeRigDualQuatV1         cb[2 * kBoneCount], pb[2 * kBoneCount];
    float                   cm[2 * kMorphCount], pm[2 * kMorphCount];
};

int g_query_rig(const void* cur, const void* prv, double alpha, AeRigFrameDescV1* out, void* scratch, uint32_t bytes) {
    if (!cur || !out || !scratch) return AE_RIG_POSE_ERR_NULL;
    if (bytes < sizeof(RigScratch)) return AE_RIG_POSE_ERR_BUFFER_TOO_SMALL;
    const auto* s = static_cast<const PlayableState*>(cur);
    const auto* p = prv ? static_cast<const PlayableState*>(prv) : nullptr;
    const float a = fclamp(static_cast<float>(alpha), 0.0f, 1.0f);
    const float prevP1 = p ? p->h.player_phase  : s->h.prev_player_phase;
    const float prevP2 = p ? p->h.pursuer_phase : s->h.prev_pursuer_phase;
    const float interpP1 = flerp(prevP1, s->h.player_phase, a);
    const float interpP2 = flerp(prevP2, s->h.pursuer_phase, a);

    auto* lay = reinterpret_cast<RigScratch*>(scratch);
    std::memset(lay, 0, sizeof(*lay));
    const float a1c = 0.25f * ae::core::det_sin(interpP1 * ae::core::kTwoPi);
    const float a1p = 0.25f * ae::core::det_sin(prevP1   * ae::core::kTwoPi);
    const float a2c = -0.35f * ae::core::det_cos(interpP2 * ae::core::kTwoPi);
    const float a2p = -0.35f * ae::core::det_cos(prevP2   * ae::core::kTwoPi);
    for (uint32_t b = 0u; b < kBoneCount; ++b) {
        const float w = 0.15f + 0.08f * float(b);
        lay->cb[b] = makeDQ(0.0f, 0.0f, 1.0f, a1c * w, 0.0f, 0.02f * w, 0.0f);
        lay->pb[b] = makeDQ(0.0f, 0.0f, 1.0f, a1p * w, 0.0f, 0.02f * w, 0.0f);
        lay->cb[kBoneCount + b] = makeDQ(0.0f, 1.0f, 0.0f, a2c * w, 0.0f, 0.03f * w, 0.0f);
        lay->pb[kBoneCount + b] = makeDQ(0.0f, 1.0f, 0.0f, a2p * w, 0.0f, 0.03f * w, 0.0f);
    }
    const uint32_t prevGrounded = p ? p->h.player_grounded : s->h.player_grounded;
    lay->cm[0] = 0.45f + 0.30f * fabsDet(a1c); lay->cm[1] = 0.35f; lay->cm[2] = s->h.player_grounded ? 0.10f : 0.75f;
    lay->pm[0] = 0.45f + 0.30f * fabsDet(a1p); lay->pm[1] = 0.35f; lay->pm[2] = prevGrounded ? 0.10f : 0.75f;
    lay->cm[3] = 0.20f; lay->cm[4] = 0.80f; lay->cm[5] = 0.35f;
    lay->pm[3] = 0.20f; lay->pm[4] = 0.80f; lay->pm[5] = 0.35f;
    constexpr uint32_t kRigFlags = AE_RIG_OVERRIDE_HAS_EXPLICIT_PALETTE |
                                   AE_RIG_OVERRIDE_HAS_PREV_PALETTE |
                                   AE_RIG_OVERRIDE_HAS_MORPH_WEIGHTS |
                                   AE_RIG_OVERRIDE_HAS_PREV_MORPH;
    lay->ov[0] = {101u, AE_RIG_POSE_INVALID_INDEX, 0u, kRigFlags,
                  0u, 0u, kBoneCount, -1, 0u, 0u,
                  0u, 0u, static_cast<uint16_t>(kMorphCount), 0u};
    lay->ov[1] = {102u, AE_RIG_POSE_INVALID_INDEX, 0u, kRigFlags,
                  kBoneCount, kBoneCount, kBoneCount, -1, 0u, 0u,
                  static_cast<uint16_t>(kMorphCount), static_cast<uint16_t>(kMorphCount),
                  static_cast<uint16_t>(kMorphCount), 0u};
    std::memset(out, 0, sizeof(*out));
    out->override_count     = 2u;
    out->curr_bone_count    = 2u * kBoneCount;
    out->prev_bone_count    = 2u * kBoneCount;
    out->morph_weight_count = 2u * kMorphCount;
    out->prev_morph_count   = 2u * kMorphCount;
    out->pose_hash_64       = ae::core::xxh3_64(lay->cb, sizeof(lay->cb));
    out->overrides          = lay->ov;
    out->curr_bones         = lay->cb;
    out->prev_bones         = lay->pb;
    out->morph_weights      = lay->cm;
    out->prev_morph_weights = lay->pm;
    return AE_RIG_POSE_OK;
}

AeGameV3 makeGameApi() noexcept {
    AeGameV3 api{};
    api.abi_version = AE_ABI_VERSION_3; api.struct_size = sizeof(AeGameV3);
    api.layout_hash = ae_abi_v3_compute_layout_hash();
    api.state_bytes = sizeof(PlayableState); api.state_align = alignof(PlayableState);
    api.state_schema_version = kSchemaVersion; api.max_entities = 32u;
    api.max_events_per_tick = 32u; api.l3_cell_count = 1u;
    api.get_spec = g_get_spec; api.create_v3 = g_create; api.destroy = g_destroy;
    api.step_v3 = g_step; api.build_frame = g_build_frame;
    api.extract_entities = g_extract_entities; api.save_state = g_save_state;
    api.load_state = g_load_state; api.migrate = g_migrate;
    api.check_invariants = g_check_invariants; api.get_outcome_name = g_outcome_name;
    api.get_l3_cell_name = g_l3_name; api.get_l3_required_mask = g_l3_mask;
    api.bot_policy = g_bot_policy; api.generate_fuzz_event = g_fuzz_event;
    api.extract_step_events = g_extract_step_events; api.synth_audio_block = g_synth_audio;
    api.get_last_error = g_last_error;
    return api;
}

AeRigPoseV1 makeRigApi() noexcept {
    AeRigPoseV1 rig{};
    rig.rig_version     = AE_RIG_POSE_V1_VERSION;
    rig.struct_size     = sizeof(AeRigPoseV1);
    rig.layout_hash     = ae_rig_pose_v1_compute_layout_hash();
    rig.v3_layout_hash  = ae_abi_v3_compute_layout_hash();
    rig.max_bones       = 2u * kBoneCount;
    rig.scratch_bytes   = static_cast<uint32_t>(sizeof(RigScratch));
    rig.query_frame_rig = g_query_rig;
    return rig;
}

AeCutDescV1 makeCutDesc(const AeStateFieldDescV1* fields, const AeCutPortDescV1* ports) noexcept {
    AeCutDescV1 cut{};
    cut.cut_version           = AE_CUT_DESC_VERSION_1;
    cut.struct_size           = sizeof(AeCutDescV1);
    cut.layout_hash           = ae_cut_v1_compute_layout_hash();
    cut.v3_layout_hash        = ae_abi_v3_compute_layout_hash();
    cut.rules_identity_hash   = 0x5633504C41593344ULL;
    cut.compiler_profile_hash = 0x5245494659303330ULL;
    cut.state_schema_version  = kSchemaVersion;
    cut.state_bytes           = sizeof(PlayableState);
    cut.field_count           = 4u;
    cut.port_count            = 2u;
    cut.kernel_count          = 0u;
    cut.default_confidence    = AE_CUT_CONF_PROVED;
    cut.fields                = fields;
    cut.ports                 = ports;
    cut.kernels               = nullptr;
    return cut;
}

} // namespace

extern "C" const AeGameV3* ae_game_v3_entry(void) {
    static const AeGameV3 kApi = makeGameApi();
    return &kApi;
}

extern "C" const AeRigPoseV1* ae_rig_pose_v1_entry(void) {
    static const AeRigPoseV1 kRig = makeRigApi();
    return &kRig;
}

extern "C" int ae_dynamic_mesh_v1_entry(const void* state_buf,
                                        uint32_t* out_mesh_id,
                                        uint64_t* out_version_hash,
                                        const void** out_verts_64b,
                                        uint32_t* out_vert_count,
                                        const uint32_t** out_indices,
                                        uint32_t* out_index_count) {
    if (!state_buf || !out_mesh_id || !out_version_hash ||
        !out_verts_64b || !out_vert_count || !out_indices || !out_index_count) {
        return -1;
    }
    const auto* s = static_cast<const PlayableState*>(state_buf);
    if (s->h.magic != kMagic || s->h.breached == 0u ||
        s->h.cleaved_vert_count == 0u || s->h.cleaved_index_count == 0u ||
        s->h.cleaved_vert_count > kMaxCleavedVerts || s->h.cleaved_index_count > kMaxCleavedIndices) {
        return 0;
    }
    *out_mesh_id      = kCleavedMeshSlotId;
    *out_version_hash = s->h.wall_cleave_hash;
    *out_verts_64b    = s->cleaved_verts;
    *out_vert_count   = s->h.cleaved_vert_count;
    *out_indices      = s->cleaved_indices;
    *out_index_count  = s->h.cleaved_index_count;
    return 1;
}

extern "C" const AeCutDescV1* ae_cut_v1_entry(void) {
    static const AeStateFieldDescV1 kFields[4] = {
        {1u, static_cast<uint32_t>(offsetof(PlayableState, h) + offsetof(PublicFieldsHeader, breached)),           1u, 4u, AE_SCALAR_U32, 0u, AE_FIELD_FLAG_PUBLIC_VIEW,  0.0f, 1.0f},
        {2u, static_cast<uint32_t>(offsetof(PlayableState, h) + offsetof(PublicFieldsHeader, score)),              1u, 4u, AE_SCALAR_I32, 0u, AE_FIELD_FLAG_PUBLIC_VIEW,  0.0f, 10000.0f},
        {3u, static_cast<uint32_t>(offsetof(PlayableState, h) + offsetof(PublicFieldsHeader, trap_damage_public)), 1u, 4u, AE_SCALAR_U32, 0u, AE_FIELD_FLAG_PUBLIC_VIEW,  0.0f, 100.0f},
        {4u, static_cast<uint32_t>(offsetof(PlayableState, arena_secret_seed)),                                    1u, 8u, AE_SCALAR_U64, 0u, AE_FIELD_FLAG_SECRET_STATE, 0.0f, 0.0f},
    };
    static const AeCutPortDescV1 kPorts[2] = {
        {1u, static_cast<uint8_t>(AE_CUT_CHANNEL_STATE_FIELD), static_cast<uint8_t>(AE_CUT_ZONE_A),
         AE_CUT_PORT_FLAG_WCET_PROVED | AE_CUT_PORT_FLAG_PUBLIC_OBSERVABLE, 16666667ULL, 100000ULL, 250000ULL},
        {2u, static_cast<uint8_t>(AE_CUT_CHANNEL_FRAME_DRAW),  static_cast<uint8_t>(AE_CUT_ZONE_B),
         AE_CUT_PORT_FLAG_PUBLIC_OBSERVABLE, 16666667ULL, 500000ULL, 2000000ULL},
    };
    static const AeCutDescV1 kCut = makeCutDesc(kFields, kPorts);
    return &kCut;
}
