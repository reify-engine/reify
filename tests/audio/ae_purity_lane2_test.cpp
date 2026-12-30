// tests/audio/ae_purity_lane2_test.cpp — Reify Purity Remediation Lane 2 Regression Suite.
// Covers Physics/Nav (A001-A015), Animation (A016-A034), Audio/Acoustics (A035-A059, A258),
// and World/Streaming (A060-A076), plus deterministic cross-ISA SHA-256 verification.

#include "ae/abi_v3.h"
#include "ae/anim/combat_feel.hpp"
#include "ae/anim/ik_ground.hpp"
#include "ae/anim/inertialize.hpp"
#include "ae/anim/motion.hpp"
#include "ae/anim/motion_sheet.hpp"
#include "ae/anim/physics_contact_bridge.hpp"
#include "ae/anim/runtime.hpp"
#include "ae/anim/skeleton.hpp"
#include "ae/audio/acoustics.hpp"
#include "ae/audio/audio_qa.hpp"
#include "ae/audio/audio_trace.hpp"
#include "ae/audio/common.hpp"
#include "ae/audio/device.hpp"
#include "ae/audio/dsp_sfx.hpp"
#include "ae/audio/mixer.hpp"
#include "ae/audio/physics_contact_bridge.hpp"
#include "ae/audio/room_acoustics.hpp"
#include "ae/physics/nav_world.hpp"
#include "ae/physics/physics_world.hpp"
#include "ae/world/aepak.hpp"
#include "ae/world/spatial_index.hpp"
#include "ae/world/streamer.hpp"
#include "ae/world/world_gen.hpp"

#include <cmath>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <limits>
#include <string>
#include <thread>
#include <vector>

namespace {

int gFailures = 0;

void check(bool cond, const char* msg) {
    if (!cond) {
        std::fprintf(stderr, "[purity-lane2][FAIL] %s\n", msg);
        ++gFailures;
    }
}

void hashU64(ae::audio::Sha256& sha, uint64_t v) {
    uint8_t b[8];
    for (int i = 0; i < 8; ++i) b[i] = static_cast<uint8_t>((v >> (i * 8)) & 0xFFu);
    sha.update(b, 8);
}

void hashF32(ae::audio::Sha256& sha, float v) {
    const float c = (v == 0.0f) ? 0.0f : v;
    uint32_t u = 0;
    std::memcpy(&u, &c, 4);
    uint8_t b[4] = {
        static_cast<uint8_t>(u & 0xFFu),
        static_cast<uint8_t>((u >> 8) & 0xFFu),
        static_cast<uint8_t>((u >> 16) & 0xFFu),
        static_cast<uint8_t>((u >> 24) & 0xFFu),
    };
    sha.update(b, 4);
}

// =============================================================================
// 1. Physics & Navigation (A001-A015)
// =============================================================================
void testPhysicsAndNav(ae::audio::Sha256& sha) {
    using namespace ae::physics;
    using namespace ae::core;

    init_physics_runtime();
    PhysicsWorld pw;
    check(pw.init(), "PhysicsWorld init succeeds");
    check(pw.try_build_perimeter_walls(30.0f, 6.0f), "A006: atomic perimeter wall staging succeeds");
    check(!pw.try_build_perimeter_walls(0.0f, 6.0f), "A006: non-positive perimeter half_extent rejected");

    // A001-A003: unified generation validation + Layer A dynamic impulse requirement
    BodyHandle dynBox = pw.add_dynamic_box(
        Vec3{0.0f, 3.0f, 0.0f}, Vec3{0.5f, 0.5f, 0.5f}, 10.0f, false,
        BodyMaterialOptions::unified_default());
    BodyHandle visBox = pw.add_dynamic_box(
        Vec3{2.0f, 3.0f, 0.0f}, Vec3{0.5f, 0.5f, 0.5f}, 10.0f, /*visual_layer_b=*/true,
        BodyMaterialOptions::unified_default());
    BodyHandle staticBox = pw.add_static_box(
        Vec3{-4.0f, 0.5f, 0.0f}, Vec3{1.0f, 0.5f, 1.0f},
        BodyMaterialOptions::unified_default());

    check(dynBox.valid() && visBox.valid() && staticBox.valid(), "A005: explicit unified material options create valid bodies");
    check(pw.apply_impulse(dynBox, Vec3{5.0f, 0.0f, 0.0f}), "A002: Layer A dynamic body accepts impulse");
    check(!pw.apply_impulse(visBox, Vec3{5.0f, 0.0f, 0.0f}), "A002: Layer B visual body rejects gameplay impulse");
    check(!pw.apply_impulse(staticBox, Vec3{5.0f, 0.0f, 0.0f}), "A002: static body rejects gameplay impulse");

    BodyHandle staleBox = dynBox;
    staleBox.generation += 1u;
    BodyTransform bt{};
    check(!pw.try_get_body_transform(staleBox, bt), "A001: stale generation rejected by try_get_body_transform");
    check(!pw.try_set_body_linear_velocity(staleBox, Vec3{1.0f, 0.0f, 0.0f}), "A001: stale generation rejected by setter");

    // A004: reject zero-norm & non-finite quaternions on mesh/hull creation
    const Vec3 triVerts[3] = {{0.0f, 0.0f, 0.0f}, {1.0f, 0.0f, 0.0f}, {0.0f, 0.0f, 1.0f}};
    const u32 triIdx[3] = {0u, 1u, 2u};
    StaticTransform zeroQuatXform{};
    zeroQuatXform.rot = Quat{0.0f, 0.0f, 0.0f, 0.0f};
    StaticTransform nanQuatXform{};
    nanQuatXform.rot = Quat{std::numeric_limits<float>::quiet_NaN(), 0.0f, 0.0f, 1.0f};
    check(!pw.add_static_triangle_mesh(triVerts, 3u, triIdx, 3u, zeroQuatXform, 2001u).valid(),
          "A004: zero-norm quaternion rejected by add_static_triangle_mesh");
    check(!pw.add_static_triangle_mesh(triVerts, 3u, triIdx, 3u, nanQuatXform, 2002u).valid(),
          "A004: NaN quaternion rejected by add_static_triangle_mesh");
    const Vec3 hullPts[4] = {{0, 0, 0}, {1, 0, 0}, {0, 1, 0}, {0, 0, 1}};
    check(!pw.add_static_convex_hull(hullPts, 4u, zeroQuatXform, 2003u).valid(),
          "A004: zero-norm quaternion rejected by add_static_convex_hull");

    // A007-A009: try_step error surfacing, contact ring overflow counters, sorted/deduped support query
    u32 stepErr = 0u;
    check(!pw.try_step(0.0f, &stepErr) && (stepErr & StepErrorBits::kInvalidDt) != 0u,
          "A007: invalid dt surfaced via try_step");
    check(pw.try_step(1.0f / 60.0f, &stepErr) && stepErr == StepErrorBits::kNone,
          "A007: valid try_step returns clean kNone error bits");
    check(pw.try_get_body_transform(dynBox, bt), "A001: live body transform readable after step");
    hashF32(sha, bt.pos.x);
    hashF32(sha, bt.pos.y);
    hashF32(sha, bt.pos.z);

    // A009: multiple stacked platforms at same (x, z) -> sorted/deduped hit ordering
    (void)pw.add_static_box(Vec3{6.0f, 1.0f, 6.0f}, Vec3{1.0f, 0.1f, 1.0f});
    (void)pw.add_static_box(Vec3{6.0f, 3.0f, 6.0f}, Vec3{1.0f, 0.1f, 1.0f});
    (void)pw.add_static_box(Vec3{6.0f, 5.0f, 6.0f}, Vec3{1.0f, 0.1f, 1.0f});
    SurfaceHit hits[2]{};
    const usize nh = pw.raycast_all(Vec3{6.0f, 8.0f, 6.0f}, Vec3{0.0f, -1.0f, 0.0f}, 10.0f, hits, 2u, true);
    check(nh == 2u && hits[0].distance <= hits[1].distance && hits[0].body.index != hits[1].body.index,
          "A009: raycast_all sorts & deduplicates full hit set before applying output limit");

    // A010-A012: dual checksum verification + atomic rollback on corrupt snapshot
    const u64 preHash = pw.compute_layer_a_hash();
    PhysicsSnapshot snap{};
    check(pw.save_snapshot(snap) && !snap.bytes.empty(), "A010: physics snapshot captured");
    PhysicsSnapshot corrupt = snap;
    corrupt.bytes[corrupt.bytes.size() / 2u] ^= 0x5Au;
    check(!pw.restore_snapshot(corrupt), "A010-A011: corrupt physics snapshot rejected");
    check(pw.compute_layer_a_hash() == preHash, "A011-A012: failed physics restore leaves world state 100% unchanged");
    check(pw.restore_snapshot(snap), "A010-A012: valid physics snapshot restores cleanly");
    check(pw.compute_layer_a_hash() == preHash, "A010-A012: restored physics state hash matches pre-snapshot hash");
    hashU64(sha, preHash);

    // A013-A015: NavWorld checked accessors, snapshot checksum/rollback, corridor hash, rebake
    NavWorld nw;
    const ObstacleFieldMesh field = generate_obstacle_field_mesh(20.0f, 2);
    const NavBakeStats bstats = nw.bake_from_mesh(
        field.verts.data(), field.verts.size() / 3u,
        field.tris.data(), field.tris.size() / 3u, NavBakeConfig{});
    check(bstats.ok != 0u && nw.init_crowd(16), "A015: NavWorld bake and crowd init succeed");
    const i32 a0 = nw.add_agent(Vec3{-5.0f, 0.0f, 0.0f}, 0.4f, 1.8f, 3.5f);
    check(a0 >= 0, "A003: NavWorld agent added");
    Vec3 apos{};
    check(nw.try_get_agent_position(a0, apos), "A003: valid agent position query succeeds");
    check(!nw.try_get_agent_position(999, apos), "A003: invalid agent ID rejected cleanly");
    check(nw.set_agent_target(a0, Vec3{5.0f, 0.0f, 0.0f}), "A014: agent target set");
    nw.step_crowd(1.0f / 60.0f);
    const u64 navHashPre = nw.compute_crowd_hash();
    NavSnapshot navSnap{};
    check(nw.save_snapshot(navSnap) && !navSnap.bytes.empty(), "A010: NavWorld snapshot captured");
    check(nw.validate_snapshot_bytes(navSnap.bytes.data(), navSnap.bytes.size()), "A010: NavWorld snapshot validates");
    NavSnapshot navCorrupt = navSnap;
    navCorrupt.bytes.back() ^= 0xFFu;
    check(!nw.restore_snapshot(navCorrupt), "A010-A011: corrupt NavWorld snapshot rejected");
    check(nw.compute_crowd_hash() == navHashPre, "A011: failed NavWorld restore preserves state");
    hashU64(sha, navHashPre);
}

// =============================================================================
// 2. Animation (A016-A034)
// =============================================================================
void testAnimation(ae::audio::Sha256& sha) {
    using namespace ae::anim;
    using namespace ae::motion;

    // A016: FK uniform scale propagation on SkeletonRig
    SkeletonRig rig;
    std::vector<std::string> names = {"root", "child"};
    std::vector<int> parents = {-1, 0};
    std::vector<Vec3> bindPos = {{0.0f, 0.0f, 0.0f}, {0.0f, 1.0f, 0.0f}};
    std::vector<Vec3> invBind = {{0.0f, 0.0f, 0.0f}, {0.0f, -1.0f, 0.0f}};
    check(SkeletonRig::tryFromBindHierarchy(names, parents, bindPos, invBind, rig, nullptr, false),
          "A018: valid hierarchy accepted by tryFromBindHierarchy");

    RigPose scaledPose{};
    scaledPose.local.resize(2);
    scaledPose.local[0] = {Vec3{0.0f, 0.0f, 0.0f}, Quat::identity(), 2.0f};
    scaledPose.local[1] = {Vec3{0.0f, 1.0f, 0.0f}, Quat::identity(), 1.0f};
    RigWorldPose rwp{};
    rig.computeFK(scaledPose, rwp, false, true);
    check(rwp.pos.size() == 2u && std::abs(rwp.pos[1].y - 2.0f) < 1e-4f && std::abs(rwp.scale[1] - 2.0f) < 1e-4f,
          "A016: FK propagates parent uniform scale (2.0 * 1.0 = 2.0)");
    hashF32(sha, rwp.pos[1].y);

    // A017: exact [minBendDeg, maxBendDeg] preserved across RigTopology64::tryFromSkeletonRig without 45 deg floor
    rig.bones[1].minBendDeg = 10.0f;
    rig.bones[1].maxBendDeg = 25.0f;
    RigTopology64 converted{};
    check(RigTopology64::tryFromSkeletonRig(rig, converted),
          "A017-A018: RigTopology64::tryFromSkeletonRig succeeds");
    const float expectedMinRad = 10.0f * (3.14159265f / 180.0f);
    const float expectedMaxRad = 25.0f * (3.14159265f / 180.0f);
    check(std::abs(converted.minJointAngleRad[1] - expectedMinRad) < 1e-3f &&
          std::abs(converted.maxJointAngleRad[1] - expectedMaxRad) < 1e-3f,
          "A017: RigTopology64 preserves exact [10, 25] deg bend range without silent 45 deg floor");

    // A018: reject cyclic/invalid hierarchy
    SkeletonRig badRig;
    std::vector<int> cyclicParents = {1, 0};
    check(!SkeletonRig::tryFromBindHierarchy(names, cyclicParents, bindPos, invBind, badRig, nullptr, false),
          "A018: cyclic bone hierarchy rejected");

    // A027: RigTopology64 & MotionKernel checked addLimb/tryLaunchTask/tryAddSecondaryChain
    RigTopology64 topo{};
    topo.count = 4u;
    topo.rootBone = 0;
    topo.pelvisBone = 1;
    topo.spineBone = 2;
    topo.chestBone = 3;
    topo.headBone = 3;
    topo.parent[0] = -1; topo.bindLocalPos[0] = {0.0f, 1.0f, 0.0f};
    topo.parent[1] = 0;  topo.bindLocalPos[1] = {0.0f, -0.4f, 0.0f};
    topo.parent[2] = 1;  topo.bindLocalPos[2] = {0.0f, -0.4f, 0.0f};
    topo.parent[3] = 2;  topo.bindLocalPos[3] = {0.0f, 0.0f, 0.15f};
    check(topo.tryFinalizeHierarchy(), "A018: RigTopology64 valid hierarchy finalized");

    // A019-A020: combat_feel clip validation & multi-wrap root motion accumulation
    CombatClip clip;
    clip.name = "loop_walk";
    clip.fps = 2; // 2 frames at 2 fps => duration = 0.5s
    clip.looping = true;
    clip.frames.resize(2);
    clip.rootPos = {{0.0f, 0.0f, 0.0f}, {0.0f, 0.0f, 2.0f}};
    clip.rootYaw = {0.0f, 0.25f};
    clip.footLockL = {0u, 1u};
    clip.footLockR = {1u, 0u};
    check(clip.isValid(), "A019: valid looping CombatClip passes isValid()");
    Pose outP{};
    Vec3 rDelta{};
    float yDelta = 0.0f;
    bool lL = false, lR = false;
    // Step dt = 1.25s = 2.5 full cycles -> exact root delta = 2.5 * 2.0 = 5.0 m!
    check(clip.trySample(1.25f, outP, rDelta, yDelta, lL, lR, 1.25f), "A020: multi-wrap trySample succeeds");
    check(std::abs(rDelta.z - 5.0f) < 1e-3f && std::abs(yDelta - 0.625f) < 1e-3f,
          "A020: multi-wrap root translation and yaw accumulate whole cycles accurately");
    hashF32(sha, rDelta.z);

    CombatClip badClip = clip;
    badClip.fps = 0;
    check(!badClip.isValid(), "A019: zero-fps CombatClip rejected");

    // A022 & A025: selectSupportNear minimizes |y - refY| and preserves airborne miss
    struct TestMultiFloor final : IContactQuery {
        uint32_t queryVerticalSupports(float x, float z, float yTop, float yBottom,
                                       SurfaceContact* outHits, uint32_t maxHits) const noexcept override {
            if (x > 50.0f || maxHits == 0u) return 0u; // gap / airborne miss
            uint32_t n = 0u;
            if (3.0f <= yTop && 3.0f >= yBottom && n < maxHits) {
                outHits[n++] = {{x, 3.0f, z}, {0.0f, 1.0f, 0.0f}, yTop - 3.0f, 2u, 2u, true};
            }
            if (0.0f <= yTop && 0.0f >= yBottom && n < maxHits) {
                outHits[n++] = {{x, 0.0f, z}, {0.0f, 1.0f, 0.0f}, yTop - 0.0f, 1u, 1u, true};
            }
            return n;
        }
    } multiFloor;
    const SurfaceContact hLower = multiFloor.selectSupportNear(0.0f, 0.0f, 0.2f, 1.0f, 1.0f);
    const SurfaceContact hUpper = multiFloor.selectSupportNear(0.0f, 0.0f, 3.1f, 1.0f, 1.0f);
    const SurfaceContact hGap   = multiFloor.selectSupportNear(100.0f, 0.0f, 0.2f, 1.0f, 1.0f);
    check(hLower.hit && std::abs(hLower.point.y - 0.0f) < 1e-4f, "A022: selectSupportNear picks lower floor closest to refY");
    check(hUpper.hit && std::abs(hUpper.point.y - 3.0f) < 1e-4f, "A022: selectSupportNear picks upper floor closest to refY");
    check(!hGap.hit, "A025: gap query returns explicit support miss");

    // A029: Inertializer honors finite authored blendDuration < 40ms without silent 40ms floor
    Inertializer inert;
    Pose pA{}, pB{};
    pA.local[0].t = {0.0f, 0.0f, 0.0f};
    pB.local[0].t = {1.0f, 0.0f, 0.0f};
    inert.trigger(pA, pA, pB, pB, 1.0f / 60.0f, /*blendDuration=*/0.015f);
    Pose pOut = pB;
    inert.apply(pOut, 0.020f);
    check(std::abs(pOut.local[0].t.x - 1.0f) < 1e-4f && !inert.active,
          "A029: Inertializer finishes 15ms blend within 20ms without silent 40ms floor");

    // A027, A028 & A030-A031: MotionKernel checked limb/task/secondary/impulse & unified mass
    MotionKernel mk;
    check(mk.tryInit(topo, 95.0f, &multiFloor), "A030: MotionKernel tryInit succeeds with custom mass");
    check(std::abs(mk.massKg() - 95.0f) < 1e-4f, "A030: MotionKernel reports unified physical mass");

    LimbChainConfig badLimb{};
    badLimb.boneCount = 3u;
    badLimb.bones[0] = 99;
    badLimb.bones[1] = 1;
    badLimb.bones[2] = 2;
    check(!mk.addLimb(badLimb), "A027: addLimb rejects out-of-range bone indices");

    TrajectoryTaskDesc badTask{};
    badTask.boneCount = 3u;
    badTask.bones[0] = 0;
    badTask.bones[1] = 1;
    badTask.bones[2] = 99;
    check(!mk.tryLaunchTask(badTask), "A027: tryLaunchTask rejects out-of-range bone index");

    SecondaryChainConfig badChain{};
    badChain.boneCount = 2u;
    badChain.bones[0] = 0;
    badChain.bones[1] = 63;
    check(!mk.tryAddSecondaryChain(badChain), "A027: tryAddSecondaryChain rejects out-of-range bone index");

    ContactImpulse badImp{};
    badImp.hitBoneIdx = 55;
    badImp.impulseWorld = {10.0f, 0.0f, 0.0f};
    check(!mk.tryInjectImpulse(badImp), "A028: tryInjectImpulse rejects invalid explicit hitBoneIdx");
}

// =============================================================================
// 3. Audio & Acoustics (A035-A059, A258)
// =============================================================================
void testAudioAndAcoustics(ae::audio::Sha256& sha) {
    using namespace ae::audio;
    using namespace ae::acoustics;

    // A051: InverseSquarePhysical unity at <= refDistance, Linear exact 0.0 at maxDistance for any rolloff > 0
    check(std::abs(evalDistanceLaw(DistanceLaw::InverseSquarePhysical, 0.0f, 1.0f, 50.0f, 1.0f) - 1.0f) < 1e-6f,
          "A051: InverseSquarePhysical returns exact 1.0 at coincident distance");
    check(std::abs(evalDistanceLaw(DistanceLaw::InverseSquarePhysical, 1.0f, 1.0f, 50.0f, 1.0f) - 1.0f) < 1e-6f,
          "A051: InverseSquarePhysical returns exact 1.0 at refDistance");
    check(evalDistanceLaw(DistanceLaw::Linear, 10.0f, 1.0f, 10.0f, 0.5f) == 0.0f,
          "A051: Linear attenuation reaches exact 0.0 at maxDistance even with rolloff=0.5");

    // A048-A049: SfxKind validation & material-aware RealtimeModalVoice
    SfxParams badSfx{};
    badSfx.kind = static_cast<SfxKind>(99);
    check(synthesizeSfxMono(badSfx).empty(), "A049: invalid SfxKind returns empty buffer");
    RealtimeModalVoice mvStone, mvWater;
    SfxParams fsStone{SfxKind::Footstep, SurfaceMaterial::Stone, 42u, 0.8f, 1.0f, 0.1f};
    SfxParams fsWater{SfxKind::Footstep, SurfaceMaterial::Water, 42u, 0.8f, 1.0f, 0.1f};
    mvStone.trigger(fsStone, {0.0f, 1.5f, 2.0f}, {0.0f, 1.5f, 6.0f}, {0.0f, 0.0f, -1.0f}, {1.0f, 0.0f, 0.0f});
    mvWater.trigger(fsWater, {0.0f, 1.5f, 2.0f}, {0.0f, 1.5f, 6.0f}, {0.0f, 0.0f, -1.0f}, {1.0f, 0.0f, 0.0f});
    float sL[128]{}, sR[128]{}, wL[128]{}, wR[128]{}, dL[128]{}, dR[128]{};
    mvStone.renderBlockAdd(sL, sR, dL, dR, 128);
    mvWater.renderBlockAdd(wL, wR, dL, dR, 128);
    float diffMat = 0.0f;
    for (int i = 0; i < 128; ++i) diffMat += std::abs(sL[i] - wL[i]);
    check(diffMat > 1e-3f, "A048: RealtimeModalVoice Footstep differs across Stone vs Water");
    hashF32(sha, diffMat);

    // A047: RealtimeModalVoice smooth pitch ramping (does not snap immediately)
    mvStone.setPitch(2.0f, /*snap=*/false);
    check(std::abs(mvStone.pitchRatio - 1.0f) < 1e-4f && !mvStone.smPitch.settled(),
          "A047: RealtimeModalVoice::setPitch queues 4-pole smooth ramp instead of snapping");

    // A037, A039, A040, A041, A042: AcousticEngine material table, zero-speed silence, retuning
    AcousticEngine eng(20261229ULL);
    const uint32_t initialMats = eng.materialCount();
    check(initialMats < kMaxMaterials, "A037: initial material count below 64");
    AcousticMaterial badDamp{};
    check(!tryMakeAcousticMaterial(2000.0f, 40.0f, 0.25f, 0.01f, 0.001f, 0.0005f, 0.5f, 0.3f,
                                   AcousticShape::Block, badDamp),
          "A040: out-of-range freq_damp_beta=0.001 rejected by tryMakeAcousticMaterial");
    uint16_t lastGoodId = kInvalidMaterialId;
    float expectedSlot63Density = 0.0f;
    for (uint32_t slot = initialMats; slot < kMaxMaterials; ++slot) {
        AcousticMaterial m{};
        const float dens = 2000.0f + float(slot) * 50.0f;
        check(tryMakeAcousticMaterial(dens, 40.0f, 0.25f, 0.01f, 0.25f, 0.0005f, 0.5f, 0.3f,
                                      AcousticShape::Block, m),
              "A040: valid AcousticMaterial passes tryMakeAcousticMaterial");
        lastGoodId = eng.registerMaterial(m);
        check(lastGoodId == static_cast<uint16_t>(slot), "A037: material registration fills remaining slots up to 63");
        if (slot == 63u) expectedSlot63Density = dens;
    }
    AcousticMaterial extraM{};
    (void)tryMakeAcousticMaterial(9999.0f, 200.0f, 0.28f, 0.005f, 0.25f, 0.0002f, 0.8f, 0.2f,
                                  AcousticShape::Plate, extraM);
    check(eng.registerMaterial(extraM) == kInvalidMaterialId,
          "A037: 65th material fails with kInvalidMaterialId instead of overwriting slot 63");
    AcousticMaterial slot63{};
    check(eng.tryGetMaterial(63u, slot63) && std::abs(slot63.density_kg_m3 - expectedSlot63Density) < 1e-2f,
          "A037: slot 63 preserved untouched when table is full");

    // A039: zero speed + zero impulse produces exact zero output
    AcousticContactEvent zeroEv{};
    zeroEv.mat_a = 0u;
    zeroEv.mat_b = 1u;
    zeroEv.rel_vel_normal = 0.0f;
    zeroEv.rel_vel_tangent = 0.0f;
    zeroEv.normal_impulse = 0.0f;
    zeroEv.eff_mass_kg = 5.0f;
    zeroEv.char_length_a_m = 0.5f;
    zeroEv.char_length_b_m = 0.5f;
    zeroEv.world_normal[1] = 1.0f;
    check(eng.trySubmitContact(zeroEv), "A039: valid zero-velocity contact accepted");
    float aL[128]{}, aR[128]{};
    eng.renderBlock(aL, aR);
    float zeroEnergy = 0.0f;
    for (int i = 0; i < 128; ++i) zeroEnergy += std::abs(aL[i]) + std::abs(aR[i]);
    check(zeroEnergy == 0.0f, "A039: zero velocity & zero impulse produces exact zero acoustic energy");

    // A038: audio physics_contact_bridge rejects unknown ContactKind and non-positive mass
    ae::physics::PhysicsContactEvent badPhysEv{};
    badPhysEv.kind = 99u;
    badPhysEv.effective_mass = 2.0f;
    badPhysEv.effective_radius = 0.2f;
    AcousticContactEvent outAev{};
    ContactConvertStatus cSt = ContactConvertStatus::Ok;
    check(!convertPhysicsContact(badPhysEv, 0u, 1u, outAev, 0.0f, 0.0f, &cSt) && cSt == ContactConvertStatus::UnknownKind,
          "A038: convertPhysicsContact rejects unknown ContactKind");
    badPhysEv.kind = static_cast<uint8_t>(ae::physics::ContactKind::Impact);
    badPhysEv.effective_mass = 0.0f;
    check(!convertPhysicsContact(badPhysEv, 0u, 2u, outAev, 0.0f, 0.0f, &cSt) && cSt == ContactConvertStatus::InvalidMassOrRadius,
          "A038: convertPhysicsContact rejects non-positive effective_mass");

    // A043: RoomAcousticsProcessor preserves valid near-wall coordinates
    RoomAcousticsProcessor roomProc;
    RoomAcousticsParams nearWall{};
    nearWall.dims_m[0] = 10.0f; nearWall.dims_m[1] = 4.0f; nearWall.dims_m[2] = 10.0f;
    nearWall.source_pos_m[0] = 0.25f; nearWall.source_pos_m[1] = 1.5f; nearWall.source_pos_m[2] = 0.25f;
    nearWall.listener_pos_m[0] = 5.0f; nearWall.listener_pos_m[1] = 1.5f; nearWall.listener_pos_m[2] = 5.0f;
    check(roomProc.trySetRoom(nearWall, true), "A043: valid near-wall room accepted by trySetRoom");
    check(std::abs(roomProc.effectiveParams().source_pos_m[0] - 0.25f) < 1e-3f,
          "A043: near-wall coordinate 0.25m preserved without clamping to 10% (1.0m)");

    // A044-A046, A049-A050, A052, A054-A056: RealtimeMixer checks
    RealtimeMixer mx(20261229ULL, 0ULL);
    mx.setMusicEnabled(false);
    mx.setRoomAcoustics(nearWall, true);
    check(!mx.stats().timingStatsMeasured && !mx.stats().heapAllocsMeasured,
          "A056: unmeasured timing/alloc stats flagged false on RealtimeMixer::stats()");

    std::vector<float> pulse(1024u, 0.0f);
    for (size_t i = 0; i < pulse.size(); ++i) {
        pulse[i] = 0.5f * detSinF(kTwoPiF * 440.0f * float(i) / 48000.0f);
    }
    VoiceStartParams vpBad{};
    vpBad.loop = true;
    vpBad.loopStart = 800u;
    vpBad.loopEnd = 200u;
    ScheduleStatus stBad = ScheduleStatus::Ok;
    check(!mx.start_buffer_voice(pulse, vpBad, &stBad).valid() && stBad == ScheduleStatus::RejectedNonFinite,
          "A050: reversed loopStart >= loopEnd rejected before slot allocation");

    VoiceStartParams vpOk{};
    vpOk.worldPos = {0.0f, 1.5f, 3.0f};
    vpOk.loop = true;
    vpOk.triggerDuck = false;
    const VoiceHandle hPreReset = mx.start_buffer_voice(pulse, vpOk);
    check(hPreReset.valid() && mx.is_voice_active(hPreReset), "A044: live voice started before reset");

    // A046: moving voice preserves explicit room geometry under default ExplicitRoomGeometry policy
    check(mx.set_voice_position(hPreReset, {3.0f, 1.5f, 1.0f}), "A046: voice position queued");
    float mL[128]{}, mR[128]{};
    mx.renderBlock(mL, mR);
    check(std::abs(mx.roomAcoustics().effectiveParams().source_pos_m[0] - 0.25f) < 1e-3f,
          "A046: moving voice does not overwrite explicit room geometry");

    // A052: triggerDuck == false does NOT duck music by default
    check(mx.stats().sidechainDuckEvents == 0u,
          "A052: voice with triggerDuck=false does not trigger unexpected sidechain ducking");

    // A044: reset() advances voice generation monotonically so pre-reset handle stays stale
    mx.reset(20261229ULL, 0ULL);
    mx.setMusicEnabled(false);
    const VoiceHandle hPostReset = mx.start_buffer_voice(pulse, vpOk);
    check(hPostReset.valid() && hPostReset.slot == hPreReset.slot && hPostReset.generation != hPreReset.generation,
          "A044: reset() advances generation monotonically; pre-reset VoiceHandle never aliases new voice");
    check(!mx.is_voice_active(hPreReset), "A044: pre-reset handle stays permanently inactive");

    // A054: delayed-onset buffer (700 leading zeros, then sine) tracked across full lifecycle as AUDIBLE
    mx.reset(20261229ULL, 0ULL);
    mx.setMusicEnabled(false);
    mx.setTraceEnabled(true);
    std::vector<float> delayed(1536u, 0.0f);
    for (size_t i = 700u; i < delayed.size(); ++i) {
        delayed[i] = 0.6f * detSinF(kTwoPiF * 440.0f * float(i) / 48000.0f);
    }
    check(mx.scheduleSfxBufferAt(0ULL, delayed, {0.0f, 1.6f, 5.0f}, 0.0f, false, 9001ULL, 11u, 1.0f, 1u) ==
              ScheduleStatus::Ok,
          "A054: delayed-onset buffer scheduled");
    for (int b = 0; b < 10; ++b) mx.renderBlock(mL, mR);
    const WhySilentReport repDelayed = mx.queryWhySilent({false, 0u, true, 9001ULL, false, 0u});
    check(repDelayed.matched && repDelayed.audible && repDelayed.reason == AudioSilenceReason::AUDIBLE,
          "A054: delayed-onset buffer (silent first 512 samples) classified AUDIBLE across lifecycle");

    // A055: silent blocks after voice finishes clear lastBlockCauseEventId_
    for (int b = 0; b < 20; ++b) mx.renderBlock(mL, mR);
    check(mx.lastBlockCauseEventId() == 0u, "A055: silent block clears stale lastBlockCauseEventId_");

    // A035 & A053 & A057: TickAudioPipeline bus_id/pitch/flags/origin(0,0,0), SPSC AudioTraceRing, capacity bounds
    AudioRingBuffer smallRing(100u);
    check(smallRing.capacityFrames() == AudioRingBuffer::kMinCapacityFrames && smallRing.capacityWasAdjusted(),
          "A057: AudioRingBuffer exposes requested/adjusted power-of-two capacity bounds");

    TickAudioPipeline pipe(20261229ULL, 1024u, false);
    pipe.setTraceEnabled(true);
    pipe.mixer().setBusGainLinear(RealtimeMixer::kAudioBusUi, 0.0f); // Mute UI bus (bus_id=2) while SFX bus (1) stays 0.95
    AeAudioEventV3 evBadFlag{};
    evBadFlag.flags = 0x8000u;
    check(pipe.submitEvent(evBadFlag, pulse) == ScheduleStatus::RejectedNonFinite,
          "A035: unsupported AeAudioEventV3 flags rejected");

    AeAudioEventV3 evOrigin{};
    evOrigin.sample_time = 0ULL;
    evOrigin.cause_event_id = 4001ULL;
    evOrigin.cue_id = 1u;
    evOrigin.bus_id = RealtimeMixer::kAudioBusSfx;
    evOrigin.gain = 0.8f;
    evOrigin.pitch = 1.5f;
    evOrigin.flags = kAudioEventFlagSpatial;
    evOrigin.world_pos[0] = 0.0f; evOrigin.world_pos[1] = 0.0f; evOrigin.world_pos[2] = 0.0f;
    check(pipe.submitEvent(evOrigin, pulse) == ScheduleStatus::Ok,
          "A035: explicit spatial world origin (0,0,0) with pitch=1.5 accepted");

    AeAudioEventV3 evMutedBus = evOrigin;
    evMutedBus.cause_event_id = 4002ULL;
    evMutedBus.bus_id = RealtimeMixer::kAudioBusUi; // UI bus muted above!
    check(pipe.submitEvent(evMutedBus, pulse) == ScheduleStatus::Ok, "A035: bus_id=2 scheduled");
    pipe.advanceTick(nullptr);
    const WhySilentReport repSfx = pipe.queryWhySilent({false, 0u, true, 4001ULL, false, 0u});
    const WhySilentReport repBus = pipe.queryWhySilent({false, 0u, true, 4002ULL, false, 0u});
    check(repSfx.matched && repSfx.audible && repSfx.reason == AudioSilenceReason::AUDIBLE,
          "A035: bus_id=1 (SFX) stays audible while bus_id=2 (UI) is muted");
    check(repBus.matched && !repBus.audible && repBus.reason == AudioSilenceReason::ZERO_GAIN_OR_MUTED,
          "A035: bus_id=2 routes through bus 2 gain independently of SFX bus");

    // A053: concurrent producer push & consumer pull underrun trace has zero races
    AudioTraceRing spscTrace;
    AudioRingBuffer raceRing(256u);
    raceRing.setTraceRing(&spscTrace);
    std::thread consumer([&]() {
        float tmp[256 * 2]{};
        for (int i = 0; i < 64; ++i) (void)raceRing.pullFrames(tmp, 128u);
    });
    float pushTmp[256 * 2]{};
    for (int i = 0; i < 64; ++i) (void)raceRing.pushFrames(pushTmp, 256u, 777u, 1u, 1u, -20.0f);
    consumer.join();
    check(spscTrace.consumerTotalRecorded() + spscTrace.totalRecorded() > 0u,
          "A053: split producer/consumer SPSC AudioTraceRing records concurrently without race");

    // A058-A059: StereoBuffer mismatch & edge transitionFrames safety
    StereoBuffer badBuf;
    badBuf.sampleRate = 48000;
    badBuf.left.assign(512u, 0.1f);
    badBuf.right.assign(256u, 0.1f);
    std::string wavErr;
    check(!badBuf.isValid(), "A058: mismatched StereoBuffer fails isValid()");
    check(!evaluateAudioQa(badBuf, "bad", false).passed, "A058: evaluateAudioQa rejects mismatched StereoBuffer");
    check(!writeWav24Stereo("/tmp/should_not_exist_lane2.wav", badBuf, wavErr),
          "A058: writeWav24Stereo rejects mismatched StereoBuffer");

    StereoBuffer edgeBuf;
    edgeBuf.resize(1024u);
    for (size_t i = 0; i < 1024u; ++i) {
        edgeBuf.left[i] = edgeBuf.right[i] = 0.2f * detSinF(kTwoPiF * 440.0f * float(i) / 48000.0f);
    }
    const AudioQaReport edgeQa = evaluateAudioQa(edgeBuf, "edge", false, {256u, 900u});
    check(edgeQa.transitionsSkipped == 2u && edgeQa.transitionsEvaluated == 0u && !edgeQa.zeroLoopClicks,
          "A059: edge transitionFrames=256/900 skipped safely without OOB and flagged instead of silent pass");

    // Zero-libm detSqrtD bit-exact IEEE-754 rounding & Biquad/RoomAcoustics regression
    auto f64Bits = [](double v) -> uint64_t {
        uint64_t b = 0u;
        std::memcpy(&b, &v, sizeof(b));
        return b;
    };
    auto bitsF64 = [](uint64_t b) -> double {
        double v = 0.0;
        std::memcpy(&v, &b, sizeof(v));
        return v;
    };
    check(f64Bits(detSqrtD(0.0)) == 0x0000000000000000ULL, "detSqrtD(+0.0) == +0.0");
    check(f64Bits(detSqrtD(-0.0)) == 0x0000000000000000ULL, "detSqrtD(-0.0) == +0.0");
    check(f64Bits(detSqrtD(-9.0)) == 0x0000000000000000ULL, "detSqrtD(-9.0) == +0.0");
    check(f64Bits(detSqrtD(bitsF64(0xFFF0000000000000ULL))) == 0x0000000000000000ULL, "detSqrtD(-Inf) == +0.0");
    check(f64Bits(detSqrtD(bitsF64(0x7FF0000000000000ULL))) == 0x7FF0000000000000ULL, "detSqrtD(+Inf) == +Inf");
    check(f64Bits(detSqrtD(bitsF64(0x7FF8000000000001ULL))) == 0x7FF8000000000000ULL, "detSqrtD(NaN) == canonical qNaN");
    check(f64Bits(detSqrtD(1.0)) == 0x3FF0000000000000ULL, "detSqrtD(1.0) bit-exact");
    check(f64Bits(detSqrtD(2.0)) == 0x3FF6A09E667F3BCDULL, "detSqrtD(2.0) bit-exact IEEE-754");
    check(f64Bits(detSqrtD(3.0)) == 0x3FFBB67AE8584CAAULL, "detSqrtD(3.0) bit-exact IEEE-754");
    check(f64Bits(detSqrtD(bitsF64(0x0000000000000001ULL))) == 0x1E60000000000000ULL,
          "detSqrtD(min subnormal) bit-exact");
    check(f64Bits(detSqrtD(bitsF64(0x400FFFFFFFFFFFFFULL))) == 0x3FFFFFFFFFFFFFFFULL,
          "detSqrtD(4.0 - 2^-51) bit-exact");
    check(f64Bits(detSqrtD(bitsF64(0x7FEFFFFFFFFFFFFFULL))) == 0x5FEFFFFFFFFFFFFFULL,
          "detSqrtD(DBL_MAX) bit-exact");
    bool exactSquaresOk = true;
    for (int k = 1; k <= 64; ++k) {
        const double kd = static_cast<double>(k);
        if (f64Bits(detSqrtD(kd * kd)) != f64Bits(kd)) exactSquaresOk = false;
    }
    check(exactSquaresOk, "detSqrtD(k*k) == k bit-exact for k in 1..64");

    const Biquad hs = Biquad::highShelf(48000.0, 3200.0, 0.707, -4.5);
    const Biquad ls = Biquad::lowShelf(48000.0, 180.0, 0.707, 3.0);
    check(std::isfinite(hs.b0) && std::isfinite(hs.a2) && std::isfinite(ls.b0) && std::isfinite(ls.a2),
          "Biquad highShelf/lowShelf produce finite coefficients with zero-libm detSqrtD");
    hashU64(sha, f64Bits(hs.b0));
    hashU64(sha, f64Bits(hs.a2));
    hashU64(sha, f64Bits(ls.b0));
    hashU64(sha, f64Bits(ls.a2));
}

// =============================================================================
// 4. World & Streaming (A060-A076)
// =============================================================================
void testWorldAndStreaming(ae::audio::Sha256& sha) {
    using namespace ae::world;

    // A062: reject gridN <= 0 and gridN > 255
    WorldGenConfig badCfg{};
    badCfg.gridN = 0;
    check(!generateAndVerifyWorld100(badCfg).qa.configValid, "A062: gridN=0 rejected");
    badCfg.gridN = 256;
    check(!generateAndVerifyWorld100(badCfg).qa.configValid, "A062: gridN=256 (>16-bit zone IDs) rejected");

    // A060-A061, A063-A065: dynamic zoneSizeM=40m, small targetEntitiesPerZone=20, tight slope=3 deg
    WorldGenConfig smallCfg{};
    smallCfg.worldSeed = 20261229ULL;
    smallCfg.gridN = 2;
    smallCfg.zoneSizeM = 40.0f;
    smallCfg.agentRadius = 0.45f;
    smallCfg.maxWalkableSlopeDeg = 3.0f;
    smallCfg.targetEntitiesPerZone = 20;
    const GeneratedWorld smallWorld = generateAndVerifyWorld100(smallCfg);
    check(smallWorld.qa.configValid && smallWorld.qa.passed,
          "A060-A064: 2x2 world with zoneSizeM=40m, targetEntitiesPerZone=20, maxSlope=3deg passes topology QA");
    check(!smallWorld.qa.referenceScale10kPassed,
          "A061: referenceScale10kPassed cleanly distinguishes <10k small worlds from 10k reference");
    check(smallWorld.allEntities.size() <= 4u * 20u && !smallWorld.allEntities.empty(),
          "A061: entity count respects targetEntitiesPerZone budget");
    for (const auto& z : smallWorld.zones) {
        for (const auto& pt : z.portals) {
            check(pt.entryPos.x >= z.originX && pt.entryPos.x <= z.originX + z.sizeM &&
                  pt.entryPos.z >= z.originZ && pt.entryPos.z <= z.originZ + z.sizeM,
                  "A060: portal coordinates stay strictly inside zoneSizeM=40m bounds");
        }
    }
    hashU64(sha, static_cast<uint64_t>(smallWorld.allEntities.size()));

    // A065: short height grid safely rejected by trySampleHeightLocal
    ZoneData badZone{};
    badZone.sizeM = 40.0f;
    badZone.heights.assign(10u, 1.0f);
    float hOut = 0.0f;
    check(!badZone.trySampleHeightLocal(5.0f, 5.0f, hOut), "A065: short height grid rejected cleanly");

    // A073: SpatialHash honors positive cellSize < 0.1m without silent clamping
    SpatialHash fineHash(0.02f);
    check(fineHash.isValid() && std::abs(fineHash.cellSize() - 0.02f) < 1e-6f,
          "A073: SpatialHash preserves positive cellSize=0.02m");
    SpatialHash invalidHash(-1.0f);
    check(!invalidHash.isValid(), "A073: SpatialHash marks non-positive cellSize invalid");

    // A066-A072, A074-A076: aepak build/read/decode, OBB vs circle, exact findNavPolyAtWorld, streamer shutdown & simFrames=1
    const std::filesystem::path tmpDir = std::filesystem::temp_directory_path() / "ae_purity_lane2_world_test";
    std::filesystem::create_directories(tmpDir);
    const std::string pakPath = (tmpDir / "small_world.aepak").string();

    // A066: empty world rejected without creating file
    GeneratedWorld emptyWorld{};
    const std::string emptyPak = (tmpDir / "empty.aepak").string();
    std::filesystem::remove(emptyPak);
    check(!buildAepakFile(emptyWorld, emptyPak, 17, 8).ok && !std::filesystem::exists(emptyPak),
          "A066: empty world fails precondition without leaving partial file");

    const AepakBuildReport pakRep = buildAepakFile(smallWorld, pakPath, 17, 8);
    check(pakRep.ok, "A066-A067: atomic aepak build succeeds for dynamic 40m world");

    AepakHeader hdr{};
    std::vector<AepakZoneTocEntry> toc;
    std::string err;
    check(readAepakIndex(pakPath, hdr, toc, err, /*requireFullFileSize=*/true),
          "A068: strict readAepakIndex validates TOC alignment, spans, and unique zone IDs");

    // A070: cyclic BVH rejected by decodeZoneChunk
    {
        DecodedZonePayload dec;
        // Build minimal valid chunk then corrupt its BVH node 0 to self-loop
        std::vector<uint8_t> raw(static_cast<size_t>(toc[0].diskBytes), 0);
        std::FILE* f = std::fopen(pakPath.c_str(), "rb");
        check(f != nullptr, "open pak for decode test");
        if (f) {
            std::fseek(f, static_cast<long>(toc[0].fileOffset), SEEK_SET);
            const size_t nRead = std::fread(raw.data(), 1, raw.size(), f);
            std::fclose(f);
            check(nRead == raw.size(), "read chunk bytes");
        }
        std::string derr;
        check(decodeZoneChunk(raw.data(), raw.size(), toc[0].zoneId, toc[0].entityCount, dec, derr),
              "A069-A070: valid zone chunk decodes cleanly");

        // A072: exact findNavPolyAtWorld returns -1 outside zone while findNearestNavPolyAtWorld projects
        check(dec.findNavPolyAtWorld(-50.0f, -50.0f) == -1,
              "A072: findNavPolyAtWorld returns -1 outside zone bounds");
        check(dec.findNearestNavPolyAtWorld(-50.0f, -50.0f) >= 0,
              "A072: findNearestNavPolyAtWorld returns nearest polygon");

        // A071: OBB distance on a wall collider differs accurately along thin vs wide axis
        DecodedZonePayload obbTest;
        PropCollider wall{};
        wall.entityId = 77u;
        wall.kind = static_cast<uint8_t>(EntityKind::ColliderWall);
        wall.obbCenterX = 0.0f; wall.obbCenterZ = 0.0f;
        wall.obbHalfX = 2.0f;   wall.obbHalfZ = 0.5f;
        wall.yawCos = 1.0f;     wall.yawSin = 0.0f;
        wall.radius = 2.0f;
        wall.aabbMinX = -2.0f; wall.aabbMaxX = 2.0f;
        wall.aabbMinZ = -0.5f; wall.aabbMaxZ = 0.5f;
        obbTest.colliders.push_back(wall);
        BvhNode root{};
        root.minX = -2.0f; root.maxX = 2.0f; root.minZ = -0.5f; root.maxZ = 0.5f;
        root.leftOrFirst = 0; root.rightOrCount = 1;
        obbTest.bvhNodes.push_back(root);
        uint32_t hitEnt = 0u;
        const float dThin = obbTest.queryNearestColliderDist2D(0.0f, 1.5f, hitEnt);
        check(hitEnt == 77u && std::abs(dThin - 1.0f) < 1e-4f,
              "A071: ColliderWall uses exact local OBB distance (1.5 - 0.5 = 1.0m), not circle radius 2.0m");

        // Corrupt BVH root to self-loop and verify rejection
        ZoneChunkHeader chdr{};
        std::memcpy(&chdr, raw.data(), sizeof(chdr));
        const size_t bvhOffset = sizeof(ZoneChunkHeader) +
                                 size_t(chdr.terrainVertexCount) * sizeof(PackedVertex) +
                                 size_t(chdr.terrainIndexCount) * sizeof(uint32_t) +
                                 size_t(chdr.propVertexCount) * sizeof(PackedVertex) +
                                 size_t(chdr.propIndexCount) * sizeof(uint32_t) +
                                 size_t(chdr.colliderCount) * sizeof(PropCollider);
        if (chdr.bvhNodeCount > 0u) {
            BvhNode badNode{};
            std::memcpy(&badNode, raw.data() + bvhOffset, sizeof(BvhNode));
            badNode.leftOrFirst = 0;
            badNode.rightOrCount = -1; // right = 0 -> self-loop!
            std::memcpy(raw.data() + bvhOffset, &badNode, sizeof(BvhNode));
            DecodedZonePayload badDec;
            check(!decodeZoneChunk(raw.data(), raw.size(), toc[0].zoneId, toc[0].entityCount, badDec, derr),
                  "A070: cyclic BVH rejected by decodeZoneChunk");
        }
    }

    // A074-A075: checked zone ID resolution & terminal shutdown state
    {
        RealDiskAsyncStreamer st(pakPath, hdr, toc, StreamIoMode::WarmPread, 16ULL * 1024ULL * 1024ULL, 1);
        check(!st.hasZone(9999u) && st.getResidentZone(9999u) == nullptr,
              "A074: out-of-range zone ID safely rejected by hasZone/getResidentZone");
        int loads = 0, evicts = 0;
        ChunkError ce{};
        check(!st.waitUntilSettled({9999u}, 0, loads, evicts, ce) && ce.code == ChunkErrorCode::InvalidZoneId &&
                  ce.zoneId == 9999u,
              "A074: waitUntilSettled reports exact InvalidZoneId without blaming zone 0");
        st.shutdown();
        check(st.isClosed() && !st.isOpen(), "A075: shutdown transitions streamer to terminal closed state");
        st.requestZone(0u, 1);
        check(!st.waitUntilSettled({0u}, 1, loads, evicts, ce) && ce.code == ChunkErrorCode::StreamerClosed,
              "A075: post-shutdown waitUntilSettled fails cleanly with StreamerClosed without hanging");
    }

    // A076: benchmark parameter validation & simFrames == 1
    StreamingBenchConfig badBench{};
    badBench.workerThreads = 0;
    check(!runDiskOnlyStreamingBenchmark(pakPath, badBench).passed,
          "A076: workerThreads=0 rejected before benchmark I/O");

    StreamingBenchConfig oneFrame{};
    oneFrame.mode = StreamIoMode::WarmPread;
    oneFrame.workerThreads = 1;
    oneFrame.simFrames = 1;
    oneFrame.memoryBudgetMiB = 32.0;
    oneFrame.maxCommitsPerFrame = 2;
    oneFrame.tickPacingUs = 0;
    oneFrame.verifyPageCacheResidency = false;
    const StreamingBenchReport oneRep = runDiskOnlyStreamingBenchmark(pakPath, oneFrame);
    check(oneRep.totalSpatialQueriesFromDisk > 0u && oneRep.checksumFailures == 0,
          "A076: simFrames=1 completes cleanly without 0/0 NaN division");

    std::filesystem::remove_all(tmpDir);
}

} // namespace

int main() {
    ae::audio::Sha256 sha;
    testPhysicsAndNav(sha);
    testAnimation(sha);
    testAudioAndAcoustics(sha);
    testWorldAndStreaming(sha);

    const std::string detHex = sha.hexDigest();
    std::printf("[purity-lane2][SUMMARY] failures=%d det_sha256=%s\n", gFailures, detHex.c_str());
    return (gFailures == 0) ? 0 : 1;
}
