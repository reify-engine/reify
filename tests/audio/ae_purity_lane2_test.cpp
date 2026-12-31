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
#include "ae/audio/wav_loader.hpp"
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

// =============================================================================
// 5. Zero-libm Strict RIFF WAV Decoder & Q2.30 48 kHz Polyphase Resampler
// =============================================================================
void testWavLoaderAndResampler(ae::audio::Sha256& sha) {
    using namespace ae::audio;

    auto buildTestWav = [](uint16_t formatTag, uint16_t channels, uint32_t sampleRate,
                           uint16_t bits, const std::vector<double>& samplesNorm,
                           bool useExtensible, bool includeExtraChunks) -> std::vector<uint8_t> {
        const uint32_t bps      = bits / 8u;
        const uint16_t align    = static_cast<uint16_t>(channels * bps);
        const uint32_t byteRate = sampleRate * align;
        const uint32_t fmtSize  = useExtensible ? 40u : 16u;
        const uint32_t dataSize = static_cast<uint32_t>(samplesNorm.size() * bps);
        const uint32_t dataPad  = dataSize & 1u;

        // Extra non-audio chunks with odd sizes to verify RIFF skip & pad alignment:
        // JUNK (3B + 1 pad), LIST (5B + 1 pad), bext (4B), cue  (7B + 1 pad), smpl (4B)
        const uint32_t extraBefore = includeExtraChunks
            ? ((8u + 3u + 1u) + (8u + 5u + 1u) + (8u + 4u))
            : 0u;
        const uint32_t extraAfter  = includeExtraChunks
            ? ((8u + 7u + 1u) + (8u + 4u))
            : 0u;
        const uint32_t riffSize = 4u + (8u + fmtSize) + extraBefore + (8u + dataSize + dataPad) + extraAfter;

        std::vector<uint8_t> b;
        b.reserve(8u + riffSize);
        auto pushU16 = [&](uint16_t v) {
            b.push_back(static_cast<uint8_t>(v & 0xFFu));
            b.push_back(static_cast<uint8_t>((v >> 8u) & 0xFFu));
        };
        auto pushU32 = [&](uint32_t v) {
            b.push_back(static_cast<uint8_t>(v & 0xFFu));
            b.push_back(static_cast<uint8_t>((v >> 8u) & 0xFFu));
            b.push_back(static_cast<uint8_t>((v >> 16u) & 0xFFu));
            b.push_back(static_cast<uint8_t>((v >> 24u) & 0xFFu));
        };
        auto pushFourCC = [&](const char* s) {
            for (int i = 0; i < 4; ++i) b.push_back(static_cast<uint8_t>(s[i]));
        };
        auto pushDummyChunk = [&](const char* id, uint32_t sz, uint8_t fill) {
            pushFourCC(id);
            pushU32(sz);
            for (uint32_t i = 0u; i < sz; ++i) b.push_back(fill);
            if ((sz & 1u) != 0u) b.push_back(0x00u);
        };

        pushFourCC("RIFF");
        pushU32(riffSize);
        pushFourCC("WAVE");
        pushFourCC("fmt ");
        pushU32(fmtSize);
        pushU16(useExtensible ? 0xFFFEu : formatTag);
        pushU16(channels);
        pushU32(sampleRate);
        pushU32(byteRate);
        pushU16(align);
        pushU16(bits);
        if (useExtensible) {
            pushU16(22u);
            pushU16(bits);
            pushU32(channels == 2u ? 3u : 4u);
            const uint8_t guid[16] = {
                static_cast<uint8_t>(formatTag), 0x00, 0x00, 0x00,
                0x00, 0x00, 0x10, 0x00,
                0x80, 0x00, 0x00, 0xAA,
                0x00, 0x38, 0x9B, 0x71
            };
            for (uint8_t g : guid) b.push_back(g);
        }
        if (includeExtraChunks) {
            pushDummyChunk("JUNK", 3u, 0xAAu);
            pushDummyChunk("LIST", 5u, 0xBBu);
            pushDummyChunk("bext", 4u, 0xCCu);
        }
        pushFourCC("data");
        pushU32(dataSize);
        for (double x : samplesNorm) {
            if (x > 1.0) x = 1.0;
            if (x < -1.0) x = -1.0;
            if (formatTag == 3u) {
                const float f = static_cast<float>(x);
                uint32_t u = 0u;
                std::memcpy(&u, &f, sizeof(u));
                pushU32(u);
            } else if (bits == 8u) {
                int32_t q = static_cast<int32_t>(x * 127.0 + (x >= 0.0 ? 0.5 : -0.5)) + 128;
                if (q < 0) q = 0;
                if (q > 255) q = 255;
                b.push_back(static_cast<uint8_t>(q));
            } else if (bits == 16u) {
                int32_t q = static_cast<int32_t>(x * 32767.0 + (x >= 0.0 ? 0.5 : -0.5));
                if (q < -32768) q = -32768;
                if (q > 32767) q = 32767;
                pushU16(static_cast<uint16_t>(static_cast<int16_t>(q)));
            } else if (bits == 24u) {
                int32_t q = static_cast<int32_t>(x * 8388607.0 + (x >= 0.0 ? 0.5 : -0.5));
                if (q < -8388608) q = -8388608;
                if (q > 8388607) q = 8388607;
                const uint32_t u = static_cast<uint32_t>(q);
                b.push_back(static_cast<uint8_t>(u & 0xFFu));
                b.push_back(static_cast<uint8_t>((u >> 8u) & 0xFFu));
                b.push_back(static_cast<uint8_t>((u >> 16u) & 0xFFu));
            } else {
                int64_t q = static_cast<int64_t>(x * 2147483647.0 + (x >= 0.0 ? 0.5 : -0.5));
                if (q < -2147483648LL) q = -2147483648LL;
                if (q > 2147483647LL) q = 2147483647LL;
                pushU32(static_cast<uint32_t>(static_cast<int32_t>(q)));
            }
        }
        if (dataPad != 0u) b.push_back(0x00u);
        if (includeExtraChunks) {
            pushDummyChunk("cue ", 7u, 0xDDu);
            pushDummyChunk("smpl", 4u, 0xEEu);
        }
        return b;
    };

    // 5a. Format matrix: 8u/16s/24s/32s PCM, 32f IEEE, 0xFFFE PCM/Float, mono/stereo/4ch + JUNK/LIST/bext/cue/smpl
    std::vector<double> stereoShort(441u * 2u);
    for (size_t i = 0u; i < 441u; ++i) {
        const double ph = kTwoPi * 1000.0 * static_cast<double>(i) / 44100.0;
        stereoShort[2u * i + 0u] = 0.8 * detSinD(ph);
        stereoShort[2u * i + 1u] = 0.6 * detCosD(ph);
    }
    struct FormatCase {
        const char* name;
        uint16_t    tag;
        uint16_t    bits;
        bool        ext;
        bool        extraChunks;
    };
    const FormatCase cases[] = {
        {"pcm8_stereo",   1u,  8u, false, false},
        {"pcm16_stereo",  1u, 16u, false, true },
        {"pcm24_stereo",  1u, 24u, false, true },
        {"pcm32_stereo",  1u, 32u, false, false},
        {"f32_stereo",    3u, 32u, false, true },
        {"ext_pcm24",     1u, 24u, true,  true },
        {"ext_f32",       3u, 32u, true,  false},
    };
    uint64_t formatMatrixHash = 14695981039346656037ULL;
    for (const auto& fc : cases) {
        const auto buf = buildTestWav(fc.tag, 2u, 44100u, fc.bits, stereoShort, fc.ext, fc.extraChunks);
        DecodedWav dw{};
        std::string diag;
        const WavError err = decodeWav(buf, dw, {}, &diag);
        check(err == WavError::Ok && dw.frameCount == 441u && dw.channels == 2u && dw.sampleRate == 44100u,
              fc.name);
        const uint64_t h = computePcmHash64(dw.pcmQ31);
        formatMatrixHash ^= h;
        formatMatrixHash *= 1099511628211ULL;
    }
    hashU64(sha, formatMatrixHash);

    // Mono + 4-channel preservation & deterministic downmix/channel extraction
    {
        std::vector<double> monoTone(128u);
        for (size_t i = 0u; i < 128u; ++i) monoTone[i] = 0.5 * detSinD(kTwoPi * 440.0 * static_cast<double>(i) / 48000.0);
        const auto monoBuf = buildTestWav(1u, 1u, 48000u, 16u, monoTone, false, true);
        DecodedWav monoDec{};
        check(decodeWav(monoBuf, monoDec) == WavError::Ok && monoDec.channels == 1u && monoDec.frameCount == 128u,
              "WAV mono 16-bit PCM decodes cleanly with non-audio chunks skipped");

        std::vector<double> quadTone(64u * 4u, 0.0);
        for (size_t i = 0u; i < 64u; ++i) {
            quadTone[4u * i + 0u] = 0.4;
            quadTone[4u * i + 1u] = -0.4;
            quadTone[4u * i + 2u] = 0.2;
            quadTone[4u * i + 3u] = 0.1;
        }
        const auto quadBuf = buildTestWav(1u, 4u, 48000u, 16u, quadTone, false, false);
        DecodedWav quadPreserved{}, quadDownmixed{}, quadCh0{};
        check(decodeWav(quadBuf, quadPreserved) == WavError::Ok && quadPreserved.channels == 4u,
              "WAV 4-channel preserves explicit channel count");
        WavDecodeOptions dmOpts{};
        dmOpts.downmixToStereo = true;
        check(decodeWav(quadBuf, quadDownmixed, dmOpts) == WavError::Ok && quadDownmixed.channels == 2u,
              "WAV 4-channel deterministic downmix to stereo succeeds");
        check(extractChannelQ31(quadPreserved, 0u, quadCh0) && quadCh0.channels == 1u && quadCh0.frameCount == 64u,
              "WAV extractChannelQ31 extracts single channel cleanly");
    }

    // File path roundtrip (loadWavFile & loadWavFile48k)
    {
        const std::filesystem::path tmpWav =
            std::filesystem::temp_directory_path() / "ae_purity_lane2_wav_roundtrip.wav";
        const auto wavBytes = buildTestWav(1u, 2u, 44100u, 24u, stereoShort, false, true);
        {
            std::FILE* fp = std::fopen(tmpWav.string().c_str(), "wb");
            check(fp != nullptr, "open temp WAV file for write");
            if (fp) {
                (void)std::fwrite(wavBytes.data(), 1u, wavBytes.size(), fp);
                std::fclose(fp);
            }
        }
        DecodedWav fileRaw{}, file48k{};
        std::string diag;
        check(loadWavFile(tmpWav.string(), fileRaw, {}, &diag) == WavError::Ok && fileRaw.sampleRate == 44100u,
              "loadWavFile decodes 24-bit WAV from disk");
        check(loadWavFile48k(tmpWav.string(), file48k, {}, &diag) == WavError::Ok &&
                  file48k.sampleRate == 48000u && file48k.frameCount == 480u,
              "loadWavFile48k decodes and resamples 44.1kHz -> 48kHz from disk");
        std::filesystem::remove(tmpWav);
        check(loadWavFile("/tmp/nonexistent_reify_wav_file_12345.wav", fileRaw) == WavError::WavFileIoFailed,
              "loadWavFile fails closed on missing path");
    }

    // 5b. Targeted adversarial / malformed negative cases + 1,000-case deterministic PRNG fuzz suite
    {
        const auto refWav = buildTestWav(3u, 2u, 44100u, 32u, stereoShort, false, false);
        DecodedWav sink{};
        std::string diag;

        check(decodeWav({}, sink, {}, &diag) == WavError::WavTruncated &&
                  std::string(wavErrorCode(WavError::WavTruncated)) == "WAV_TRUNCATED",
              "WAV empty input rejected as WAV_TRUNCATED");
        check(decodeWav(std::vector<uint8_t>(11u, 0u), sink) == WavError::WavTruncated,
              "WAV 11-byte header rejected as WAV_TRUNCATED");
        { auto b = refWav; b[0] = 'X'; check(decodeWav(b, sink) == WavError::WavMalformedHeader, "bad RIFF magic rejected"); }
        { auto b = refWav; b[8] = 'X'; check(decodeWav(b, sink) == WavError::WavMalformedHeader, "bad WAVE magic rejected"); }
        {
            auto b = refWav;
            b[4] = 0xFFu; b[5] = 0xFFu; b[6] = 0xFFu; b[7] = 0xFFu;
            check(decodeWav(b, sink) == WavError::WavTruncated, "RIFF u32 size overflow rejected");
        }
        {
            auto b = refWav;
            b[16] = 0xFFu; b[17] = 0xFFu; b[18] = 0xFFu; b[19] = 0x7Fu;
            check(decodeWav(b, sink) == WavError::WavTruncated, "chunk size overflow rejected");
        }
        { auto b = refWav; b[12] = 'x'; check(decodeWav(b, sink) == WavError::WavMalformedHeader, "missing fmt rejected"); }
        { auto b = refWav; b[36] = 'x'; check(decodeWav(b, sink) == WavError::WavMalformedHeader, "missing data rejected"); }
        { auto b = refWav; b[22] = 0u; b[23] = 0u; check(decodeWav(b, sink) == WavError::WavMalformedHeader, "0 channels rejected"); }
        { auto b = refWav; b[22] = 16u; b[23] = 0u; check(decodeWav(b, sink) == WavError::WavUnsupportedFormat, "16 channels rejected"); }
        {
            auto b = refWav;
            b[24] = 0u; b[25] = 0u; b[26] = 0u; b[27] = 0u;
            check(decodeWav(b, sink) == WavError::WavMalformedHeader, "0 sample rate rejected");
        }
        { auto b = refWav; b[34] = 13u; b[35] = 0u; check(decodeWav(b, sink) == WavError::WavUnsupportedFormat, "13-bit depth rejected"); }
        { auto b = refWav; b[32] = 0u; b[33] = 0u; check(decodeWav(b, sink) == WavError::WavMalformedHeader, "mismatched blockAlign rejected"); }
        {
            // Valid even RIFF chunk size (no missing pad), but dataSize not a multiple of blockAlign (8)
            auto b = refWav;
            b.resize(b.size() - 2u);
            const uint32_t newRiff = static_cast<uint32_t>(b.size() - 8u);
            const uint32_t newData = static_cast<uint32_t>(b.size() - 44u);
            b[4]  = static_cast<uint8_t>(newRiff & 0xFFu);
            b[5]  = static_cast<uint8_t>((newRiff >> 8u) & 0xFFu);
            b[6]  = static_cast<uint8_t>((newRiff >> 16u) & 0xFFu);
            b[7]  = static_cast<uint8_t>((newRiff >> 24u) & 0xFFu);
            b[40] = static_cast<uint8_t>(newData & 0xFFu);
            b[41] = static_cast<uint8_t>((newData >> 8u) & 0xFFu);
            b[42] = static_cast<uint8_t>((newData >> 16u) & 0xFFu);
            b[43] = static_cast<uint8_t>((newData >> 24u) & 0xFFu);
            check(decodeWav(b, sink) == WavError::WavMalformedHeader, "misaligned data chunk rejected");
        }
        {
            // Strict RIFF odd-byte pad: odd-sized final chunk missing trailing pad byte MUST fail as WAV_TRUNCATED
            auto oddValid = buildTestWav(1u, 1u, 48000u, 8u, {0.0, 0.25, -0.25}, false, false);
            check(decodeWav(oddValid, sink) == WavError::Ok && sink.frameCount == 3u,
                  "odd-sized RIFF chunk with trailing pad byte decodes cleanly");
            auto oddMissingPad = oddValid;
            oddMissingPad.pop_back(); // strip trailing RIFF pad byte
            const uint32_t truncRiff = static_cast<uint32_t>(oddMissingPad.size() - 8u);
            oddMissingPad[4] = static_cast<uint8_t>(truncRiff & 0xFFu);
            oddMissingPad[5] = static_cast<uint8_t>((truncRiff >> 8u) & 0xFFu);
            oddMissingPad[6] = static_cast<uint8_t>((truncRiff >> 16u) & 0xFFu);
            oddMissingPad[7] = static_cast<uint8_t>((truncRiff >> 24u) & 0xFFu);
            check(decodeWav(oddMissingPad, sink) == WavError::WavTruncated,
                  "odd-sized final RIFF chunk missing trailing pad byte rejected as WAV_TRUNCATED");
        }
        {
            // WAVE_FORMAT_EXTENSIBLE cbSize overflow (e.g. cbSize=65535 in a 40-byte fmt chunk) MUST fail closed
            auto b = buildTestWav(1u, 2u, 48000u, 16u, {0.1, -0.1, 0.2, -0.2}, true, false);
            b[36] = 0xFFu; b[37] = 0xFFu; // cbSize = 65535 at payload offset 16 (file offset 20+16=36)
            check(decodeWav(b, sink) == WavError::WavTruncated,
                  "WAVE_FORMAT_EXTENSIBLE cbSize=65535 exceeding fmt chunk rejected as WAV_TRUNCATED");
        }
        {
            // WAVE_FORMAT_EXTENSIBLE invalid dwChannelMask (popcount mismatch & unsupported bits)
            auto bPop = buildTestWav(1u, 2u, 48000u, 16u, {0.1, -0.1}, true, false);
            bPop[40] = 0x07u; bPop[41] = 0x00u; bPop[42] = 0x00u; bPop[43] = 0x00u; // 3 bits for 2 channels
            check(decodeWav(bPop, sink) == WavError::WavMalformedHeader,
                  "WAVE_FORMAT_EXTENSIBLE dwChannelMask popcount mismatch rejected");
            auto bBit = buildTestWav(1u, 2u, 48000u, 16u, {0.1, -0.1}, true, false);
            bBit[40] = 0x01u; bBit[41] = 0x00u; bBit[42] = 0x00u; bBit[43] = 0x80u; // unsupported bit 31
            check(decodeWav(bBit, sink) == WavError::WavUnsupportedFormat,
                  "WAVE_FORMAT_EXTENSIBLE unsupported speaker mask bit rejected");
        }
        {
            // maxFileBytes enforced identically on span entry points decodeWav and loadWav48k
            WavDecodeOptions limOpts{};
            limOpts.maxFileBytes = refWav.size() - 1u;
            check(decodeWav(refWav, sink, limOpts) == WavError::WavUnsupportedFormat,
                  "decodeWav enforces opts.maxFileBytes on memory spans");
            check(loadWav48k(refWav, sink, limOpts) == WavError::WavUnsupportedFormat,
                  "loadWav48k enforces opts.maxFileBytes on memory spans");
        }
        {
            // Exact Q1.31 float scaling: +0.75f == 0x60000000 (bit-identical to PCM16 0x6000)
            const auto fWav = buildTestWav(3u, 1u, 48000u, 32u, {0.75, -0.75}, false, false);
            const auto i16Wav = buildTestWav(1u, 1u, 48000u, 16u, {0.75 * 32768.0 / 32767.0, -0.75 * 32768.0 / 32767.0}, false, false);
            DecodedWav df{}, di{};
            check(decodeWav(fWav, df) == WavError::Ok && df.pcmQ31.size() == 2u, "decode +0.75f/-0.75f float WAV");
            check(decodeWav(i16Wav, di) == WavError::Ok && di.pcmQ31.size() == 2u, "decode PCM16 0x6000 WAV");
            check(df.pcmQ31[0] == 0x60000000 && df.pcmQ31[1] == -0x60000000 &&
                  df.pcmQ31[0] == di.pcmQ31[0] && df.pcmQ31[1] == di.pcmQ31[1],
                  "IEEE float +0.75f decodes to exact 0x60000000 matching PCM16 0x6000");
        }
        {
            // Speaker-mask-aware non-clipping stereo downmix: Quad (4ch), 5.0 (5ch), 5.1 (6ch), 7.1 (8ch)
            // Quad: FL(0), FR(1), BL(2), BR(3) -> BR alone must route purely to R (never dropped as LFE!)
            const auto quadBr = buildTestWav(1u, 4u, 48000u, 16u, {0.0, 0.0, 0.0, 0.8}, false, false);
            const auto quadBl = buildTestWav(1u, 4u, 48000u, 16u, {0.0, 0.0, 0.8, 0.0}, false, false);
            WavDecodeOptions dmOpts{};
            dmOpts.downmixToStereo = true;
            DecodedWav dmBr{}, dmBl{};
            check(decodeWav(quadBr, dmBr, dmOpts) == WavError::Ok && dmBr.pcmQ31.size() == 2u &&
                  dmBr.pcmQ31[0] == 0 && dmBr.pcmQ31[1] > 500000000,
                  "4ch quad BR channel routes purely to stereo Right without loss");
            check(decodeWav(quadBl, dmBl, dmOpts) == WavError::Ok && dmBl.pcmQ31.size() == 2u &&
                  dmBl.pcmQ31[0] > 500000000 && dmBl.pcmQ31[1] == 0,
                  "4ch quad BL channel routes purely to stereo Left without loss");

            // 5.0 (5ch): FL(0), FR(1), FC(2), BL(3), BR(4) -> BL (ch3) must NOT be dropped as LFE!
            const auto five0Bl = buildTestWav(1u, 5u, 48000u, 16u, {0.0, 0.0, 0.0, 0.8, 0.0}, false, false);
            DecodedWav dm50{};
            check(decodeWav(five0Bl, dm50, dmOpts) == WavError::Ok && dm50.pcmQ31.size() == 2u &&
                  dm50.pcmQ31[0] > 300000000 && dm50.pcmQ31[1] == 0,
                  "5ch 5.0 BL channel (index 3) routes purely to stereo Left without loss");

            // 7.1 (8ch): correlated full-scale +0.85 across all 8 channels must NEVER clip (< INT32_MAX)
            const auto seven1All = buildTestWav(1u, 8u, 48000u, 16u, {0.85, 0.85, 0.85, 0.85, 0.85, 0.85, 0.85, 0.85}, false, false);
            const auto seven1Sl  = buildTestWav(1u, 8u, 48000u, 16u, {0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.8, 0.0}, false, false);
            const auto seven1Sr  = buildTestWav(1u, 8u, 48000u, 16u, {0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.8}, false, false);
            DecodedWav dm71All{}, dm71Sl{}, dm71Sr{};
            check(decodeWav(seven1All, dm71All, dmOpts) == WavError::Ok && dm71All.pcmQ31.size() == 2u &&
                  dm71All.pcmQ31[0] > 1500000000 && dm71All.pcmQ31[0] < 2147483647 &&
                  dm71All.pcmQ31[1] > 1500000000 && dm71All.pcmQ31[1] < 2147483647,
                  "8ch 7.1 correlated +0.85 downmix is energy-normalized without clipping");
            check(decodeWav(seven1Sl, dm71Sl, dmOpts) == WavError::Ok &&
                  dm71Sl.pcmQ31[0] > 200000000 && dm71Sl.pcmQ31[1] == 0,
                  "8ch 7.1 SL channel routes purely to stereo Left");
            check(decodeWav(seven1Sr, dm71Sr, dmOpts) == WavError::Ok &&
                  dm71Sr.pcmQ31[0] == 0 && dm71Sr.pcmQ31[1] > 200000000,
                  "8ch 7.1 SR channel routes purely to stereo Right");

            // In-place aliasing on downmixToStereoQ31 & extractChannelQ31
            DecodedWav inplaceWav{};
            check(decodeWav(quadBr, inplaceWav) == WavError::Ok, "decode quad for in-place test");
            downmixToStereoQ31(inplaceWav, inplaceWav);
            check(inplaceWav.channels == 2u && inplaceWav.pcmQ31 == dmBr.pcmQ31,
                  "downmixToStereoQ31 handles in-place (&in == &out) aliasing cleanly");
            check(extractChannelQ31(inplaceWav, 1u, inplaceWav) && inplaceWav.channels == 1u &&
                  inplaceWav.pcmQ31.size() == 1u && inplaceWav.pcmQ31[0] == dmBr.pcmQ31[1],
                  "extractChannelQ31 handles in-place (&in == &out) aliasing cleanly");
        }
        {
            // Aliased input/output buffer in PolyphaseResampler48k::resampleQ31 & moved-from safety
            PolyphaseResampler48k rSrc(44100u);
            check(rSrc.valid(), "source resampler valid before move");
            std::vector<int32_t> inBuf(441u * 2u, 0);
            for (size_t i = 0u; i < 441u; ++i) {
                const double s = 0.7 * detSinD(kTwoPi * 1000.0 * static_cast<double>(i) / 44100.0);
                inBuf[2u * i + 0u] = static_cast<int32_t>(s * 2147483000.0);
                inBuf[2u * i + 1u] = -inBuf[2u * i + 0u];
            }
            std::vector<int32_t> expectedOut;
            const size_t nExpected = rSrc.resampleQ31(inBuf.data(), 441u, 2u, expectedOut);
            std::vector<int32_t> aliasedBuf = inBuf;
            const size_t nAliased = rSrc.resampleQ31(aliasedBuf.data(), 441u, 2u, aliasedBuf);
            check(nExpected == 480u && nAliased == nExpected && aliasedBuf == expectedOut,
                  "PolyphaseResampler48k::resampleQ31 handles aliased inPcmQ31/outPcmQ31 bit-identically");

            // Move-construct and move-assign invalidate moved-from instances
            PolyphaseResampler48k rMoved(std::move(rSrc));
            std::vector<int32_t> sinkVec;
            check(!rSrc.valid() && rSrc.resampleQ31(inBuf.data(), 441u, 2u, sinkVec) == 0u,
                  "moved-from PolyphaseResampler48k (move-ctor) is invalid and returns 0");
            PolyphaseResampler48k rAssigned;
            rAssigned = std::move(rMoved);
            check(!rMoved.valid() && rMoved.resampleQ31(inBuf.data(), 441u, 2u, sinkVec) == 0u,
                  "moved-from PolyphaseResampler48k (move-assign) is invalid and returns 0");
            std::vector<int32_t> movedOut;
            const size_t nMoved = rAssigned.resampleQ31(inBuf.data(), 441u, 2u, movedOut);
            check(rAssigned.valid() && nMoved == nExpected && movedOut == expectedOut,
                  "moved-to PolyphaseResampler48k produces bit-identical output");

            // In-place resampleTo48kQ31(&in == &out)
            DecodedWav inPlace441{};
            check(decodeWav(buildTestWav(1u, 2u, 44100u, 24u, stereoShort, false, false), inPlace441) == WavError::Ok,
                  "decode 44.1kHz WAV for in-place resample");
            DecodedWav ref48{};
            check(resampleTo48kQ31(inPlace441, ref48) == WavError::Ok, "out-of-place resampleTo48kQ31");
            check(resampleTo48kQ31(inPlace441, inPlace441) == WavError::Ok &&
                  inPlace441.pcmQ31 == ref48.pcmQ31,
                  "resampleTo48kQ31 handles in-place (&in == &out) aliasing cleanly");
        }
        {
            auto b = refWav;
            b[44] = 0x00u; b[45] = 0x00u; b[46] = 0xC0u; b[47] = 0x7Fu; // +qNaN
            check(decodeWav(b, sink) == WavError::WavNonFiniteSample, "NaN IEEE-754 float sample rejected");
        }
        {
            auto b = refWav;
            b[44] = 0x00u; b[45] = 0x00u; b[46] = 0x80u; b[47] = 0x7Fu; // +Inf
            check(decodeWav(b, sink) == WavError::WavNonFiniteSample, "+Inf IEEE-754 float sample rejected");
        }
        {
            auto b = buildTestWav(1u, 1u, 44100u, 16u, {0.1, 0.2}, true, false);
            b[44] = 0x99u; // corrupt SubFormat GUID
            check(decodeWav(b, sink) == WavError::WavUnsupportedFormat, "corrupt 0xFFFE SubFormat GUID rejected");
        }

        // 1,000-case deterministic PRNG mutation & truncation fuzz test (zero crashes, zero UB/ASan/LSan)
        uint64_t rng = 0x20261230B301ULL;
        auto nextU64 = [&]() noexcept -> uint64_t {
            rng ^= rng << 13u;
            rng ^= rng >> 7u;
            rng ^= rng << 17u;
            return rng;
        };
        uint32_t fuzzRejected = 0u;
        uint32_t fuzzAccepted = 0u;
        for (uint32_t f = 0u; f < 1000u; ++f) {
            std::vector<uint8_t> mut = refWav;
            if ((f & 3u) == 0u) {
                mut.resize(static_cast<size_t>(nextU64() % (mut.size() + 1u)));
            } else if ((f & 3u) == 1u) {
                // Corrupt header bytes directly
                const size_t pos = static_cast<size_t>(nextU64() % std::min<size_t>(48u, mut.size()));
                mut[pos] ^= static_cast<uint8_t>(1u + (nextU64() % 255u));
            } else {
                for (uint32_t m = 0u; m < 4u && !mut.empty(); ++m) {
                    mut[static_cast<size_t>(nextU64() % mut.size())] ^=
                        static_cast<uint8_t>(nextU64() & 0xFFu);
                }
            }
            DecodedWav fOut{};
            if (decodeWav(mut, fOut) == WavError::Ok) ++fuzzAccepted;
            else ++fuzzRejected;
        }
        check(fuzzRejected + fuzzAccepted == 1000u && fuzzRejected > 200u,
              "1,000-case malformed/fuzz WAV negative test completed cleanly");

        // Reject 0 Hz, sub-8 kHz, and huge sample rates in PolyphaseResampler48k directly
        PolyphaseResampler48k badRes;
        std::vector<int32_t> badOut;
        const int32_t dummyPcm[4] = {0, 0, 0, 0};
        check(!badRes.init(0u) && !badRes.valid() && badRes.resampleQ31(dummyPcm, 2u, 2u, badOut) == 0u,
              "PolyphaseResampler48k rejects 0 Hz sample rate");
        check(!badRes.init(4000u) && !badRes.init(0xFFFFFFFFu) && !badRes.valid(),
              "PolyphaseResampler48k rejects out-of-range and huge sample rates");
    }

    // 5c. Zero-libm 44.1 kHz -> 48 kHz 1 kHz & 10 kHz full-scale sine wave SNR (> 120 dB) + 0-bit hash
    {
        PolyphaseResampler48k resampler(44100u);
        check(resampler.valid() && resampler.numeratorL() == 160u && resampler.denominatorM() == 147u &&
                  !resampler.usesInterpolatedFallback(),
              "PolyphaseResampler48k(44100) uses exact L=160/M=147 rational table");

        constexpr size_t kInFrames = 44100u;
        std::vector<double> sine441(kInFrames * 2u);
        for (size_t i = 0u; i < kInFrames; ++i) {
            const double t = static_cast<double>(i) / 44100.0;
            sine441[2u * i + 0u] = 0.85 * detSinD(kTwoPi * 1000.0 * t);
            sine441[2u * i + 1u] = 0.85 * detSinD(kTwoPi * 10000.0 * t);
        }
        const auto wav441 = buildTestWav(1u, 2u, 44100u, 24u, sine441, false, false);
        DecodedWav out48k{};
        check(loadWav48k(wav441, out48k) == WavError::Ok && out48k.sampleRate == 48000u &&
                  out48k.frameCount == 48000u && out48k.channels == 2u,
              "loadWav48k resamples 1s 44.1 kHz 24-bit WAV -> exact 48,000 frames");

        double sigPow1k = 0.0, errPow1k = 0.0;
        double sigPow10k = 0.0, errPow10k = 0.0;
        for (size_t n = 64u; n + 64u < out48k.frameCount; ++n) {
            const double t    = static_cast<double>(n) / 48000.0;
            const double refL = 0.85 * detSinD(kTwoPi * 1000.0 * t);
            const double refR = 0.85 * detSinD(kTwoPi * 10000.0 * t);
            const double gotL = static_cast<double>(out48k.pcmQ31[2u * n + 0u]) / 2147483648.0;
            const double gotR = static_cast<double>(out48k.pcmQ31[2u * n + 1u]) / 2147483648.0;
            const double dL   = gotL - refL;
            const double dR   = gotR - refR;
            sigPow1k  += refL * refL;
            errPow1k  += dL * dL;
            sigPow10k += refR * refR;
            errPow10k += dR * dR;
        }
        const double snr1kDb  = 10.0 * std::log10(sigPow1k / (errPow1k + 1e-30));
        const double snr10kDb = 10.0 * std::log10(sigPow10k / (errPow10k + 1e-30));
        const uint64_t tblHash = resampler.tableHash64();
        const uint64_t pcmHash = computePcmHash64(out48k.pcmQ31);
        std::printf("[purity-lane2][WAV-441-48K] table_hash=0x%016llx pcm_hash=0x%016llx snr_1k_db=%.2f snr_10k_db=%.2f\n",
                    static_cast<unsigned long long>(tblHash),
                    static_cast<unsigned long long>(pcmHash),
                    snr1kDb, snr10kDb);
        check(snr1kDb > 120.0, "44.1 kHz -> 48 kHz 1 kHz sine wave SNR > 120 dB");
        check(snr10kDb > 110.0, "44.1 kHz -> 48 kHz 10 kHz sine wave SNR > 110 dB");
        hashU64(sha, tblHash);
        hashU64(sha, pcmHash);
    }

    // 5d. All standard sample rates + arbitrary interpolated fallback (44101 Hz -> 48000 Hz)
    {
        const uint32_t rates[] = {
            8000u, 11025u, 16000u, 22050u, 24000u, 32000u, 44100u, 48000u, 88200u, 96000u, 44101u
        };
        uint64_t multiRateHash = 14695981039346656037ULL;
        for (uint32_t rate : rates) {
            const size_t inFrames = rate / 10u; // 0.1s clip
            std::vector<double> tone(inFrames);
            for (size_t i = 0u; i < inFrames; ++i) {
                const double t = static_cast<double>(i) / static_cast<double>(rate);
                tone[i] = 0.8 * detSinD(kTwoPi * 1000.0 * t);
            }
            const auto wav = buildTestWav(1u, 1u, rate, 24u, tone, false, false);
            DecodedWav out48{};
            const WavError err = loadWav48k(wav, out48);
            const size_t expectedFrames = (inFrames * 48000u) / rate;
            check(err == WavError::Ok && out48.sampleRate == 48000u && out48.frameCount == expectedFrames,
                  "standard/arbitrary rate resamples to 48 kHz with exact frame count");

            double sigPow = 0.0, errPow = 0.0;
            const size_t margin = 128u;
            for (size_t n = margin; n + margin < out48.frameCount; ++n) {
                const double t   = static_cast<double>(n) / 48000.0;
                const double ref = 0.8 * detSinD(kTwoPi * 1000.0 * t);
                const double got = static_cast<double>(out48.pcmQ31[n]) / 2147483648.0;
                const double d   = got - ref;
                sigPow += ref * ref;
                errPow += d * d;
            }
            const double snrDb = 10.0 * std::log10(sigPow / (errPow + 1e-30));
            check(snrDb > 100.0, "1 kHz sine wave SNR > 100 dB across all supported input sample rates");
            const uint64_t h = computePcmHash64(out48.pcmQ31);
            multiRateHash ^= h;
            multiRateHash *= 1099511628211ULL;
        }
        std::printf("[purity-lane2][WAV-ALL-RATES] multi_rate_hash=0x%016llx\n",
                    static_cast<unsigned long long>(multiRateHash));
        hashU64(sha, multiRateHash);
    }
}

} // namespace

int main() {
    ae::audio::Sha256 sha;
    testPhysicsAndNav(sha);
    testAnimation(sha);
    testAudioAndAcoustics(sha);
    testWorldAndStreaming(sha);
    testWavLoaderAndResampler(sha);

    const std::string detHex = sha.hexDigest();
    std::printf("[purity-lane2][SUMMARY] failures=%d det_sha256=%s\n", gFailures, detHex.c_str());
    return (gFailures == 0) ? 0 : 1;
}
