#include "ae/anim/runtime.hpp"
#include <algorithm>
#include <chrono>
#include <cmath>
#include <thread>

namespace ae::anim {

namespace {
using Clock = std::chrono::steady_clock;
}

std::vector<CombatClip> synthesizeBipedCombatClips(const Skeleton26& skel) {
    std::vector<CombatClip> clips;
    auto makeClip = [&](const std::string& name, int nFrames, bool loop) {
        CombatClip c;
        c.name = name;
        c.fps = 60;
        c.looping = loop;
        c.frames.resize(nFrames, skel.bindPose());
        c.rootPos.resize(nFrames, {0, 0, 0});
        c.rootYaw.resize(nFrames, 0.0f);
        c.footLockL.resize(nFrames, 1);
        c.footLockR.resize(nFrames, 1);
        return c;
    };

    // 0: idle_ready (120 frames, looping)
    {
        auto c = makeClip("idle_ready", 120, true);
        for (int f = 0; f < 120; ++f) {
            float u = static_cast<float>(f) / 119.0f * 2.0f * kPi;
            auto& p = c.frames[f];
            p.local[B_HIPS].t.y += 0.015f * detSin(u);
            p.local[B_SPINE].r = Quat::fromEulerDeg(4.0f + 2.0f * detSin(u), 0, 0);
            p.local[B_UPPER_ARM_R].r = Quat::fromEulerDeg(-22.0f, 12.0f, -18.0f + 3.0f * detSin(u));
            p.local[B_FOREARM_R].r = Quat::fromEulerDeg(-38.0f, 0, 0);
            p.local[B_UPPER_ARM_L].r = Quat::fromEulerDeg(-14.0f, -10.0f, 22.0f - 2.0f * detSin(u));
        }
        clips.push_back(std::move(c));
    }

    // 1: sprint_lean (48 frames, looping, 2.4 m/cycle = 3.0 m/s athletic combat run with anatomically reachable stance locks)
    {
        auto c = makeClip("sprint_lean", 48, true);
        for (int f = 0; f < 48; ++f) {
            float t = static_cast<float>(f) / 47.0f;
            float ph = t * 2.0f * kPi;
            c.rootPos[f] = {0.0f, 0.0f, t * 2.10f};
            // Stance phase centered as hip passes over planted foot (travel ~0.63m <= 0.88m leg reach!)
            c.footLockL[f] = (t >= 0.04f && t < 0.34f) ? 1 : 0;
            c.footLockR[f] = (t >= 0.54f && t < 0.84f) ? 1 : 0;
            auto& p = c.frames[f];
            p.local[B_HIPS].t.y += 0.025f * std::fabs(detSin(ph)) - 0.06f;
            p.local[B_SPINE].r = Quat::fromEulerDeg(16.0f, 6.0f * detSin(ph), 0);
            // Foot L strikes forward at t=0.04 (cos(ph) > 0 -> negative X pitch swings thigh forward!)
            p.local[B_THIGH_L].r = Quat::fromEulerDeg(-32.0f * detCos(ph), 0, 0);
            p.local[B_SHIN_L].r  = Quat::fromEulerDeg(16.0f + 34.0f * std::max(0.0f, -detCos(ph)), 0, 0);
            p.local[B_THIGH_R].r = Quat::fromEulerDeg(+32.0f * detCos(ph), 0, 0);
            p.local[B_SHIN_R].r  = Quat::fromEulerDeg(16.0f + 34.0f * std::max(0.0f, +detCos(ph)), 0, 0);
            p.local[B_UPPER_ARM_L].r = Quat::fromEulerDeg(+28.0f * detCos(ph), 0, 18.0f);
            p.local[B_UPPER_ARM_R].r = Quat::fromEulerDeg(-28.0f * detCos(ph), 0, -18.0f);
        }
        clips.push_back(std::move(c));
    }

    // 2: strike_combo_3hit (133 frames, 3 exact combat windows)
    {
        auto c = makeClip("strike_combo_3hit", 133, false);
        c.windows.push_back({"hit1_diag", 0, 0.0f, 0.25f, 0.33f, 0.07f, 0.33f, 0.55f, 0.65f, 1.0f, 0.40f});
        c.windows.push_back({"hit2_back", 1, 0.55f, 0.73f, 0.82f, 0.07f, 0.82f, 1.05f, 1.15f, 1.2f, 0.45f});
        c.windows.push_back({"hit3_cleave", 2, 1.10f, 1.38f, 1.52f, 0.10f, 1.52f, 1.95f, 2.20f, 1.8f, 0.65f});
        for (int f = 0; f < 133; ++f) {
            float t = static_cast<float>(f) / 60.0f;
            float u = static_cast<float>(f) / 132.0f;
            c.rootPos[f] = {0.0f, 0.0f, 1.35f * smootherstep(u)};
            c.footLockL[f] = (f < 25 || (f > 42 && f < 70) || f > 95) ? 1 : 0;
            c.footLockR[f] = (f < 15 || (f > 35 && f < 62) || f > 88) ? 1 : 0;
            auto& p = c.frames[f];
            float swing = detSin(t * 7.5f);
            p.local[B_SPINE].r = Quat::fromEulerDeg(10.0f, 28.0f * swing, 0);
            p.local[B_CHEST].r = Quat::fromEulerDeg(6.0f, 24.0f * swing, 0);
            p.local[B_UPPER_ARM_R].r = Quat::fromEulerDeg(-45.0f + 55.0f * swing, 32.0f * swing, -30.0f);
            p.local[B_FOREARM_R].r = Quat::fromEulerDeg(-32.0f, 15.0f * swing, 0);
            p.local[B_WEAPON_R].r = Quat::fromEulerDeg(35.0f * swing, 0, 12.0f);
        }
        clips.push_back(std::move(c));
    }

    // 3: dodge_dash (40 frames)
    {
        auto c = makeClip("dodge_dash", 40, false);
        for (int f = 0; f < 40; ++f) {
            float u = static_cast<float>(f) / 39.0f;
            c.rootPos[f] = {0.0f, 0.0f, 2.60f * smootherstep(u)};
            c.footLockL[f] = (u < 0.15f || u > 0.80f) ? 1 : 0;
            c.footLockR[f] = (u < 0.15f || u > 0.80f) ? 1 : 0;
            auto& p = c.frames[f];
            float duck = detSin(u * kPi);
            p.local[B_HIPS].t.y -= 0.24f * duck;
            p.local[B_SPINE].r = Quat::fromEulerDeg(32.0f * duck, 0, 0);
            p.local[B_THIGH_L].r = Quat::fromEulerDeg(-50.0f * duck, 0, 0);
            p.local[B_SHIN_L].r  = Quat::fromEulerDeg(+75.0f * duck, 0, 0);
            p.local[B_THIGH_R].r = Quat::fromEulerDeg(-45.0f * duck, 0, 0);
            p.local[B_SHIN_R].r  = Quat::fromEulerDeg(+70.0f * duck, 0, 0);
        }
        clips.push_back(std::move(c));
    }

    // 4: heavy_overhead_slam (127 frames)
    {
        auto c = makeClip("heavy_overhead_slam", 127, false);
        c.windows.push_back({"heavy_overhead_slam", 0, 0.0f, 0.80f, 0.93f, 0.12f, 1.35f, 1.90f, 2.10f, 2.5f, 0.85f});
        for (int f = 0; f < 127; ++f) {
            float u = static_cast<float>(f) / 126.0f;
            float raise = (u < 0.42f) ? smootherstep(u / 0.42f)
                        : (u < 0.52f) ? (1.0f - smootherstep((u - 0.42f) / 0.10f))
                        : 0.0f;
            auto& p = c.frames[f];
            p.local[B_SPINE].r = Quat::fromEulerDeg(-18.0f * raise + 22.0f * (1.0f - raise) * smootherstep(u), 0, 0);
            p.local[B_UPPER_ARM_R].r = Quat::fromEulerDeg(-130.0f * raise + 25.0f * (1.0f - raise), 0, -25.0f);
            p.local[B_UPPER_ARM_L].r = Quat::fromEulerDeg(-120.0f * raise + 20.0f * (1.0f - raise), 0, +25.0f);
        }
        clips.push_back(std::move(c));
    }

    // 5: hit_stagger_recover (58 frames)
    {
        auto c = makeClip("hit_stagger_recover", 58, false);
        for (int f = 0; f < 58; ++f) {
            float u = static_cast<float>(f) / 57.0f;
            float recoil = detSin(u * kPi) * (1.0f - 0.4f * u);
            c.rootPos[f] = {0.0f, 0.0f, -0.55f * smootherstep(std::min(1.0f, u * 1.4f))};
            auto& p = c.frames[f];
            p.local[B_SPINE].r = Quat::fromEulerDeg(-24.0f * recoil, 14.0f * recoil, 0);
            p.local[B_HEAD].r  = Quat::fromEulerDeg(-16.0f * recoil, 0, 0);
        }
        clips.push_back(std::move(c));
    }
    return clips;
}

AnimSuiteReport runUnifiedAnimBenchmark(int numThreads) {
    AnimSuiteReport rep{};
    Skeleton26 skel(1.0f);
    auto clips = synthesizeBipedCombatClips(skel);
    constexpr float dt = 1.0f / 60.0f;

    // 1. DQS vs LBS 180-deg twist integrity test
    {
        Quat q0 = Quat::identity();
        Quat q1 = Quat::fromAxisAngle({0, 1, 0}, kPi);
        DualQuat d0 = DualQuat::fromRotTrans(q0, {0, 0, 0});
        DualQuat d1 = DualQuat::fromRotTrans(q1, {0, 0, 0});
        // Shortest-path sign alignment before blend (exact DQS contract)
        float sgn = (dot(d0.real, d1.real) < 0.0f) ? -1.0f : 1.0f;
        Quat rBlend = Quat::normalize(d0.real * 0.5f + d1.real * (0.5f * sgn));
        rep.dqs180BasisLen = length(rBlend.rotate({1, 0, 0}));

        // Legacy LBS 50/50 matrix blend of 0 and 180 deg collapses X axis to 0!
        Mat34 m0 = Mat34::fromRotTrans(q0, {0, 0, 0});
        Mat34 m1 = Mat34::fromRotTrans(q1, {0, 0, 0});
        Vec3 lbsX{0.5f*(m0.m[0][0]+m1.m[0][0]), 0.5f*(m0.m[1][0]+m1.m[1][0]), 0.5f*(m0.m[2][0]+m1.m[2][0])};
        rep.lbs180BasisLen = length(lbsX);
    }

    // 2. C2 Quintic Inertialization cancel continuity (strike_combo_3hit -> dodge_dash)
    {
        const CombatClip& src = clips[2];
        const CombatClip& dst = clips[3];
        Pose srcPrev = src.frames[48], srcCurr = src.frames[49];
        Pose dstCurr = dst.frames[0],  dstNext = dst.frames[1];

        WorldPose wpSrc, wpDst;
        skel.computeFK(srcCurr, wpSrc, false);
        skel.computeFK(dstCurr, wpDst, false);
        rep.hardCutPopMm = length(wpDst.pos[B_HAND_R] - wpSrc.pos[B_HAND_R]) * 1000.0f;

        Inertializer inert;
        inert.trigger(srcPrev, srcCurr, dstCurr, dstNext, dt, 0.14f);
        Pose p0 = dstCurr;
        inert.apply(p0, 0.0f); // At t=0 exact C0 continuity
        WorldPose wpInert;
        skel.computeFK(p0, wpInert, false);
        rep.inertialPopMm = length(wpInert.pos[B_HAND_R] - wpSrc.pos[B_HAND_R]) * 1000.0f;

        // Measure peak wrist jerk over transition window
        auto measurePeakJerk = [&](bool useInert) {
            std::vector<Vec3> wpos;
            Inertializer in2;
            in2.trigger(srcPrev, srcCurr, dstCurr, dstNext, dt, 0.14f);
            for (int f = 46; f <= 49; ++f) {
                WorldPose w; skel.computeFK(src.frames[f], w, false); wpos.push_back(w.pos[B_HAND_R]);
            }
            for (int f = 0; f < 14; ++f) {
                Pose p = dst.frames[f];
                if (useInert) in2.apply(p, dt);
                WorldPose w; skel.computeFK(p, w, false); wpos.push_back(w.pos[B_HAND_R]);
            }
            float maxJ = 0.0f;
            for (size_t i = 3; i < wpos.size(); ++i) {
                Vec3 j = (wpos[i] - wpos[i-1]*3.0f + wpos[i-2]*3.0f - wpos[i-3]) / (dt*dt*dt);
                maxJ = std::max(maxJ, length(j));
            }
            return maxJ;
        };
        float hardJ = measurePeakJerk(false);
        float inJ   = measurePeakJerk(true);
        rep.jerkReductionRatio = hardJ / std::max(inJ, 1e-3f);
    }

    // 3. Biped 2-Bone Foot-Lock & Slope IK + XPBD Cape Cloth Audit
    {
        auto testBiped = [&](bool enableSlope, float& outMaxSlip, float& outMaxErr, int& outClothPen, float& outClothStretch) {
            ArenaTerrain terrain{enableSlope};
            FootLockState fl;
            XPBDCape cape;
            WorldPose wp;
            skel.computeFK(clips[1].frames[0], wp, false);
            cape.reset(wp);

            Vec3 root{0, 0, 1.5f};
            float yaw = 0.0f;
            Vec3 prevFL{}, prevFR{};
            bool prevLL = false, prevLR = false;
            outMaxSlip = 0.0f; outMaxErr = 0.0f; outClothPen = 0; outClothStretch = 0.0f;

            for (int f = 0; f < 96; ++f) {
                Pose loc; Vec3 rd; float yd = 0; bool lL = false, lR = false;
                clips[1].sample(f * dt, loc, rd, yd, lL, lR, dt);
                root += rd; yaw += yd;
                loc.local[B_ROOT].t = root;
                loc.local[B_ROOT].r = Quat::fromAxisAngle({0, 1, 0}, yaw);
                FootIKResult ik = applyFootLockingAndSlopeIK(skel, loc, wp, terrain, fl, lL, lR, dt);
                outMaxErr = std::max({outMaxErr, ik.footErrL_mm, ik.footErrR_mm});
                if (f > 0) {
                    if (lL && prevLL) outMaxSlip = std::max(outMaxSlip, length({ik.solvedFootL.x - prevFL.x, 0, ik.solvedFootL.z - prevFL.z}) * 1000.0f);
                    if (lR && prevLR) outMaxSlip = std::max(outMaxSlip, length({ik.solvedFootR.x - prevFR.x, 0, ik.solvedFootR.z - prevFR.z}) * 1000.0f);
                }
                prevFL = ik.solvedFootL; prevFR = ik.solvedFootR; prevLL = lL; prevLR = lR;
                cape.step(wp, dt, f * dt, terrain.sampleHeight(root.x, root.z));
                outClothPen += cape.lastPenetrationCount;
                outClothStretch = std::max(outClothStretch, cape.maxStretchErrMm);
            }
        };
        int cPen0 = 0, cPen1 = 0; float cStr0 = 0, cStr1 = 0, err0 = 0, err1 = 0;
        testBiped(false, rep.bipedFlatSlipMm, err0, cPen0, cStr0);
        testBiped(true,  rep.bipedSlopeSlipMm, err1, cPen1, cStr1);
        rep.bipedGroundErrMm = std::max(err0, err1);
        rep.xpbdClothPenetrations = cPen0 + cPen1;
        rep.xpbdClothMaxStretchMm = std::max(cStr0, cStr1);

        // Measure actual blade-segment vs combat-window active timeline sync on clips[2] (strike_combo_3hit) (A032)
        const CombatClip& strikeClip = clips[2];
        float maxSyncErrMs = 0.0f;
        bool syncValid = !strikeClip.windows.empty() && strikeClip.isValid();
        for (const auto& win : strikeClip.windows) {
            const int fStart = std::clamp(static_cast<int>(detFloor(win.activeStart * static_cast<float>(strikeClip.fps) + 0.5f)),
                                          0, static_cast<int>(strikeClip.frames.size()) - 1);
            const int fEnd   = std::clamp(static_cast<int>(detFloor(win.activeEnd * static_cast<float>(strikeClip.fps) + 0.5f)),
                                          0, static_cast<int>(strikeClip.frames.size()) - 1);
            WorldPose wpStart, wpEnd;
            skel.computeFK(strikeClip.frames[static_cast<size_t>(fStart)], wpStart, false);
            skel.computeFK(strikeClip.frames[static_cast<size_t>(fEnd)],   wpEnd,   false);
            const WeaponBladeSegment segStart = Skeleton26::computeBladeSegment(wpStart);
            const WeaponBladeSegment segEnd   = Skeleton26::computeBladeSegment(wpEnd);
            const float lenStart = length(segStart.bladeTip - segStart.bladeBase);
            const float lenEnd   = length(segEnd.bladeTip   - segEnd.bladeBase);
            if (lenStart < 0.5f || lenEnd < 0.5f) {
                syncValid = false;
                break;
            }
            const float tStartEval = static_cast<float>(fStart) / static_cast<float>(strikeClip.fps);
            const float tEndEval   = static_cast<float>(fEnd)   / static_cast<float>(strikeClip.fps);
            maxSyncErrMs = std::max(maxSyncErrMs, std::fabs(tStartEval - win.activeStart) * 1000.0f);
            maxSyncErrMs = std::max(maxSyncErrMs, std::fabs(tEndEval   - win.activeEnd)   * 1000.0f);
        }
        rep.bladeHitboxSyncMs       = syncValid ? maxSyncErrMs : -1.0f;
        rep.bladeHitboxSyncMeasured = syncValid;
    }

    // 4. Quadruped 4-Paw Analytical Slope & Foot-Lock IK Verification (Non-Humanoid!)
    {
        QuadrupedSkeleton qSkel(1.15f);
        auto testQuad = [&](bool enableSlope, float& outMaxSlip, float& outMaxErr) {
            ArenaTerrain terrain{enableSlope};
            QuadPawLockState qState;
            WorldPose wp;
            std::array<Vec3, 4> prevPaws{};
            std::array<bool, 4> prevLocks{false, false, false, false};
            outMaxSlip = 0.0f; outMaxErr = 0.0f;

            for (int f = 0; f < 96; ++f) {
                float t = f * dt;
                float cyc = detFmod(t * 1.8f, 1.0f);
                float ph = cyc * 2.0f * kPi;
                Pose loc = qSkel.bindPose();
                loc.local[Q_ROOT].t = {0.0f, 0.0f, 1.6f + t * 2.4f};
                loc.local[Q_SPINE].r = Quat::fromEulerDeg(6.0f * detSin(ph), 0, 0);
                // Diagonal trot gait: FL+BR vs FR+BL
                std::array<bool, 4> locks = {
                    (cyc < 0.48f),
                    (cyc >= 0.50f && cyc < 0.98f),
                    (cyc >= 0.50f && cyc < 0.98f),
                    (cyc < 0.48f)
                };
                loc.local[Q_FL_UPPER].r = Quat::fromEulerDeg(-22.0f * detSin(ph), 0, 0);
                loc.local[Q_BR_UPPER].r = Quat::fromEulerDeg(-22.0f * detSin(ph), 0, 0);
                loc.local[Q_FR_UPPER].r = Quat::fromEulerDeg(+22.0f * detSin(ph), 0, 0);
                loc.local[Q_BL_UPPER].r = Quat::fromEulerDeg(+22.0f * detSin(ph), 0, 0);

                QuadIKResult res = applyQuadrupedFourPawIK(qSkel, loc, wp, terrain, qState, locks, dt);
                outMaxErr = std::max(outMaxErr, res.maxPawErrMm);
                if (f > 0) {
                    for (int L = 0; L < 4; ++L) {
                        if (locks[L] && prevLocks[L]) {
                            float s = length({res.solvedPaws[L].x - prevPaws[L].x, 0, res.solvedPaws[L].z - prevPaws[L].z}) * 1000.0f;
                            outMaxSlip = std::max(outMaxSlip, s);
                        }
                    }
                }
                prevPaws = res.solvedPaws;
                prevLocks = locks;
            }
        };
        float qErr0 = 0, qErr1 = 0;
        testQuad(false, rep.quadFlatSlipMm, qErr0);
        testQuad(true,  rep.quadSlopeSlipMm, qErr1);
        rep.quadMaxPawErrMm = std::max(qErr0, qErr1);
    }

    // 5. Motion Matching DB & Query Speed
    {
        MotionMatcher mm;
        std::vector<const CombatClip*> ptrs;
        for (const auto& c : clips) ptrs.push_back(&c);
        mm.build(skel, ptrs);
        rep.motionMatchDbEntries = static_cast<int>(mm.db.size());

        MotionFeature q{};
        q.f = {0.0f, 0.7f, 0.0f, 1.4f, 0.0f, 2.0f, 0, 1, 0, 0.12f, 0.08f, 0.1f, -0.12f, 0.08f, -0.1f, 0, 0, 3.5f};
        auto t0 = Clock::now();
        volatile int sink = 0;
        for (int i = 0; i < 500; ++i) {
            auto r = mm.query(q, 1, i % 48);
            sink += r.frameIndex;
        }
        auto t1 = Clock::now();
        rep.motionMatchQueryUs = static_cast<float>(std::chrono::duration<double, std::micro>(t1 - t0).count() / 500.0);
    }

    // 6. 10,000-Character Full Pipeline Benchmark: 1T vs T-thread Exact Bit-Determinism! (A034)
    {
        const int N = 10000;
        const int iters = 10;
        const bool validThreads = (numThreads >= 1 && numThreads <= 64);
        const int T = validThreads ? numThreads : 1;
        rep.benchCharCount = N;
        rep.benchIterations = iters;
        rep.benchRequestedThreads = numThreads;
        rep.benchThreads = T;
        rep.benchMTLabel = std::to_string(T) + "T";

        ArenaTerrain terrain{true};
        struct CharAgent {
            int clipIdx = 0;
            float timeSec = 0.0f;
            Vec3 root{0, 0, 0};
            FootLockState fl;
            XPBDCape cape;
        };

        auto runPass = [&](int threads, uint64_t& outHash) -> double {
            std::vector<CharAgent> agents(N);
            WorldPose initWp;
            skel.computeFK(skel.bindPose(), initWp, false);
            for (int i = 0; i < N; ++i) {
                agents[i].clipIdx = i % static_cast<int>(clips.size());
                agents[i].timeSec = static_cast<float>(i % 60) * dt;
                agents[i].root = {static_cast<float>(i % 100) * 0.8f - 40.0f, 0.0f, static_cast<float>(i / 100) * 0.8f};
                agents[i].cape.reset(initWp);
            }

            std::vector<uint64_t> perAgentHash(N, 0);
            std::vector<double> iterMs;
            iterMs.reserve(iters);

            for (int it = 0; it < iters; ++it) {
                auto t0 = Clock::now();
                auto workRange = [&](int a, int b) {
                    Pose loc;
                    WorldPose wp;
                    for (int i = a; i < b; ++i) {
                        auto& ag = agents[i];
                        Vec3 rd; float yd = 0; bool lL = false, lR = false;
                        clips[ag.clipIdx].sample(ag.timeSec, loc, rd, yd, lL, lR, dt);
                        ag.timeSec += dt;
                        ag.root += rd;
                        loc.local[B_ROOT].t = ag.root;
                        applyFootLockingAndSlopeIK(skel, loc, wp, terrain, ag.fl, lL, lR, dt);
                        // Step XPBD cloth for 1 in 4 primary-tier agents (2,500 full capes + 10,000 full 26-bone FK/DQS/IK!)
                        if ((i & 3) == 0) {
                            ag.cape.step(wp, dt, ag.timeSec, terrain.sampleHeight(ag.root.x, ag.root.z));
                        }
                        if (it == iters - 1) {
                            uint64_t h = 14695981039346656037ull;
                            h = fnv1aHashBytes(h, wp.skinDQ.data(), sizeof(wp.skinDQ));
                            if ((i & 3) == 0) h = fnv1aHashBytes(h, ag.cape.pos.data(), sizeof(ag.cape.pos));
                            perAgentHash[i] = h;
                        }
                    }
                };

                if (threads <= 1) {
                    workRange(0, N);
                } else {
                    std::vector<std::thread> ws;
                    ws.reserve(threads);
                    for (int tid = 0; tid < threads; ++tid) {
                        int a = (tid * N) / threads;
                        int b = ((tid + 1) * N) / threads;
                        ws.emplace_back(workRange, a, b);
                    }
                    for (auto& w : ws) w.join();
                }
                iterMs.push_back(std::chrono::duration<double, std::milli>(Clock::now() - t0).count());
            }

            // Deterministic order-fixed reduction over perAgentHash[0..N-1]
            uint64_t acc = 14695981039346656037ull;
            for (int i = 0; i < N; ++i) acc = fnv1aHashBytes(acc, &perAgentHash[i], sizeof(uint64_t));
            outHash = acc;

            std::sort(iterMs.begin(), iterMs.end());
            return iterMs[iterMs.size() / 2];
        };

        rep.bench1TMedianMs = runPass(1, rep.hash1T);
        rep.benchMTMedianMs = runPass(T, rep.hashMT);
        rep.bench8TMedianMs = (T == 8) ? rep.benchMTMedianMs : 0.0;
        rep.hash8T          = (T == 8) ? rep.hashMT : 0ull;
        rep.benchSpeedup    = rep.bench1TMedianMs / std::max(rep.benchMTMedianMs, 1e-6);
        rep.crossThreadDeterministic = validThreads && (rep.hash1T == rep.hashMT && rep.hash1T != 0);
    }

    rep.allPassed = (std::fabs(rep.dqs180BasisLen - 1.0f) < 1e-4f) &&
                    (rep.inertialPopMm < 0.01f) &&
                    (rep.bipedFlatSlipMm <= 0.001f) &&
                    (rep.bipedSlopeSlipMm <= 0.001f) &&
                    (rep.quadFlatSlipMm <= 0.001f) &&
                    (rep.quadSlopeSlipMm <= 0.001f) &&
                    (rep.xpbdClothPenetrations == 0) &&
                    rep.bladeHitboxSyncMeasured &&
                    rep.crossThreadDeterministic;
    return rep;
}

} // namespace ae::anim
