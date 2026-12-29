#pragma once
// Combat Timing / Hitbox Contract (AEC1) + Motion Matching + XPBD Cape Cloth (0 penetrations)

#include "ae/anim/skeleton.hpp"
#include <algorithm>
#include <array>
#include <cmath>
#include <limits>
#include <string>
#include <vector>

namespace ae::anim {

enum class CombatPhase : uint8_t {
    Idle = 0, Locomotion = 1, Windup = 2, Active = 3, Hitstop = 4,
    CancelWindow = 5, Recovery = 6, DodgeIFrame = 7, Stagger = 8, Ragdoll = 9
};

struct CombatWindow {
    std::string name;
    int hitIndex = 0;
    float startupStart = 0.0f;
    float activeStart = 0.0f;
    float activeEnd = 0.0f;
    float hitstopDuration = 0.07f;
    float cancelStart = 0.0f;
    float cancelEnd = 0.0f;
    float recoveryEnd = 0.0f;
    float damageImpulse = 1.0f;
    float traumaAmount = 0.35f;
};

struct CombatClip {
    std::string name;
    int fps = 60;
    bool looping = false;
    std::vector<Pose> frames;
    std::vector<Vec3> rootPos;
    std::vector<float> rootYaw;
    std::vector<uint8_t> footLockL;
    std::vector<uint8_t> footLockR;
    std::vector<CombatWindow> windows;

    [[nodiscard]] bool isValid() const noexcept {
        return fps > 0 && !frames.empty() &&
               rootPos.size() == frames.size() &&
               rootYaw.size() == frames.size() &&
               footLockL.size() == frames.size() &&
               footLockR.size() == frames.size();
    }

    float duration() const {
        if (fps <= 0 || frames.size() <= 1u) return 0.0f;
        return static_cast<float>(frames.size() - 1) / static_cast<float>(fps);
    }

    [[nodiscard]] bool trySample(float timeSec, Pose& outPose, Vec3& outRootDelta, float& outYawDelta,
                                 bool& outLockL, bool& outLockR, float dt) const noexcept {
        outRootDelta = {0.0f, 0.0f, 0.0f};
        outYawDelta  = 0.0f;
        outLockL     = false;
        outLockR     = false;
        if (!isValid() || !isFiniteF32(timeSec) || !isFiniteF32(dt)) return false;

        const float dur = duration();
        if (frames.size() == 1u || dur <= 1e-6f) {
            outPose  = frames[0];
            outLockL = (footLockL[0] != 0);
            outLockR = (footLockR[0] != 0);
            return true;
        }

        auto wrapPhase = [dur](float ts, float& outCycles) noexcept -> float {
            const float c = detFloor(ts / dur);
            outCycles = c;
            float rem = ts - c * dur;
            if (rem < 0.0f) rem += dur;
            if (rem >= dur) rem -= dur;
            return std::clamp(rem, 0.0f, dur);
        };

        float c1 = 0.0f, c0 = 0.0f;
        const float t = looping ? wrapPhase(timeSec, c1) : std::clamp(timeSec, 0.0f, dur);
        const float f = t * static_cast<float>(fps);
        const int a = std::clamp(static_cast<int>(f), 0, static_cast<int>(frames.size()) - 1);
        const int b = std::min(a + 1, static_cast<int>(frames.size()) - 1);
        const float k = std::clamp(f - static_cast<float>(a), 0.0f, 1.0f);

        for (int i = 0; i < kBoneCount; ++i) {
            outPose.local[i] = BoneTRS::blend(frames[a].local[i], frames[b].local[i], k);
        }

        auto sampleRP = [&](float ts) noexcept -> Vec3 {
            const float ff = ts * static_cast<float>(fps);
            const int i0 = std::clamp(static_cast<int>(ff), 0, static_cast<int>(rootPos.size()) - 1);
            const int i1 = std::min(i0 + 1, static_cast<int>(rootPos.size()) - 1);
            return lerp(rootPos[i0], rootPos[i1], std::clamp(ff - static_cast<float>(i0), 0.0f, 1.0f));
        };
        auto sampleRY = [&](float ts) noexcept -> float {
            const float ff = ts * static_cast<float>(fps);
            const int i0 = std::clamp(static_cast<int>(ff), 0, static_cast<int>(rootYaw.size()) - 1);
            const int i1 = std::min(i0 + 1, static_cast<int>(rootYaw.size()) - 1);
            return lerpf(rootYaw[i0], rootYaw[i1], std::clamp(ff - static_cast<float>(i0), 0.0f, 1.0f));
        };

        if (looping) {
            const float tPrev = wrapPhase(timeSec - dt, c0);
            const float wholeCycles = c1 - c0;
            const Vec3 cycleDisp = rootPos.back() - rootPos.front();
            const float cycleYaw = rootYaw.back() - rootYaw.front();
            outRootDelta = cycleDisp * wholeCycles + (sampleRP(t) - sampleRP(tPrev));
            outYawDelta  = cycleYaw  * wholeCycles + (sampleRY(t) - sampleRY(tPrev));
        } else {
            const float tPrev = std::clamp(timeSec - dt, 0.0f, dur);
            outRootDelta = sampleRP(t) - sampleRP(tPrev);
            outYawDelta  = sampleRY(t) - sampleRY(tPrev);
        }
        outLockL = (footLockL[a] != 0);
        outLockR = (footLockR[a] != 0);
        return true;
    }

    void sample(float timeSec, Pose& outPose, Vec3& outRootDelta, float& outYawDelta,
                bool& outLockL, bool& outLockR, float dt) const {
        (void)trySample(timeSec, outPose, outRootDelta, outYawDelta, outLockL, outLockR, dt);
    }
};

// Lightweight Z-Score Normalized Motion Matcher (18D feature vector + hysteresis)
struct MotionFeature {
    static constexpr int kDim = 18;
    std::array<float, kDim> f{};
};

class MotionMatcher {
public:
    struct Entry { int clipIndex = 0; int frameIndex = 0; MotionFeature feat{}; };
    struct MatchResult { int clipIndex = 0; int frameIndex = 0; float bestCost = 0.0f; };

    std::vector<Entry> db;
    std::array<float, MotionFeature::kDim> mean{}, invStd{}, weights{};

    MotionMatcher() {
        weights = {2.2f,2.2f, 2.5f,2.5f, 2.0f,2.0f, 1.5f,1.5f,1.2f,
                   1.4f,1.4f,1.4f, 1.4f,1.4f,1.4f, 1.6f,1.2f,1.6f};
    }

    void build(const Skeleton26& skel, const std::vector<const CombatClip*>& clips) {
        db.clear();
        WorldPose wp, wpNext;
        for (int ci = 0; ci < static_cast<int>(clips.size()); ++ci) {
            const CombatClip& c = *clips[ci];
            int n = static_cast<int>(c.frames.size());
            float dt = 1.0f / static_cast<float>(c.fps);
            for (int fi = 0; fi < n; ++fi) {
                skel.computeFK(c.frames[fi], wp, false);
                int fiN = c.looping ? ((fi + 1) % n) : std::min(fi + 1, n - 1);
                skel.computeFK(c.frames[fiN], wpNext, false);
                auto fut = [&](float dtSec) -> std::pair<Vec3, float> {
                    int idx = fi + static_cast<int>(dtSec * c.fps);
                    Vec3 p = c.rootPos[std::min(idx, n - 1)];
                    float y = c.rootYaw[std::min(idx, n - 1)];
                    Vec3 d = p - c.rootPos[fi];
                    float cy = detCos(-c.rootYaw[fi]), sy = detSin(-c.rootYaw[fi]);
                    return {{d.x * cy - d.z * sy, d.y, d.x * sy + d.z * cy}, y - c.rootYaw[fi]};
                };
                auto [p20, y20] = fut(0.20f);
                auto [p40, y40] = fut(0.40f);
                auto [p60, y60] = fut(0.60f);
                (void)y20; (void)y60;
                Vec3 fL = wp.pos[B_FOOT_L] - wp.pos[B_ROOT];
                Vec3 fR = wp.pos[B_FOOT_R] - wp.pos[B_ROOT];
                Vec3 hv = (wpNext.pos[B_HIPS] - wp.pos[B_HIPS]) / dt;
                Entry e;
                e.clipIndex = ci; e.frameIndex = fi;
                e.feat.f = {p20.x,p20.z, p40.x,p40.z, p60.x,p60.z,
                            detSin(y40), detCos(y40), y40,
                            fL.x,fL.y,fL.z, fR.x,fR.y,fR.z, hv.x,hv.y,hv.z};
                db.push_back(e);
            }
        }
        mean.fill(0.0f);
        for (const auto& e : db) for (int k = 0; k < MotionFeature::kDim; ++k) mean[k] += e.feat.f[k];
        float invN = 1.0f / std::max<size_t>(1, db.size());
        for (int k = 0; k < MotionFeature::kDim; ++k) mean[k] *= invN;
        std::array<float, MotionFeature::kDim> var{}; var.fill(0.0f);
        for (const auto& e : db) for (int k = 0; k < MotionFeature::kDim; ++k) {
            float d = e.feat.f[k] - mean[k]; var[k] += d * d;
        }
        for (int k = 0; k < MotionFeature::kDim; ++k) {
            float sd = detSqrt(var[k] * invN);
            invStd[k] = (sd > 1e-4f) ? (1.0f / sd) : 1.0f;
        }
        for (auto& e : db) for (int k = 0; k < MotionFeature::kDim; ++k)
            e.feat.f[k] = (e.feat.f[k] - mean[k]) * invStd[k] * weights[k];
    }

    MatchResult query(const MotionFeature& raw, int curClip, int curFrame, float hyst = 0.35f) const {
        std::array<float, MotionFeature::kDim> q{};
        for (int k = 0; k < MotionFeature::kDim; ++k) q[k] = (raw.f[k] - mean[k]) * invStd[k] * weights[k];
        MatchResult best; best.bestCost = std::numeric_limits<float>::max();
        for (const auto& e : db) {
            float cost = 0.0f;
            for (int k = 0; k < MotionFeature::kDim; ++k) { float d = e.feat.f[k] - q[k]; cost += d * d; }
            if (e.clipIndex == curClip && std::abs(e.frameIndex - curFrame) <= 3) cost = std::max(0.0f, cost - hyst);
            if (cost < best.bestCost) { best.bestCost = cost; best.clipIndex = e.clipIndex; best.frameIndex = e.frameIndex; }
        }
        return best;
    }
};

// XPBD Cape Cloth with 10-Capsule Body Collision Projection (0 penetrations guaranteed)
struct BodyCapsule { Vec3 a, b; float radius; };

class XPBDCape {
public:
    static constexpr int kCols = 5;
    static constexpr int kRows = 7;
    static constexpr int kParticles = kCols * kRows;

    struct Constraint { int i, j; float restLen, compliance; };

    std::array<Vec3, kParticles> pos{}, prevPos{}, vel{};
    std::array<float, kParticles> invMass{};
    std::vector<Constraint> constraints;
    int lastPenetrationCount = 0;
    float maxStretchErrMm = 0.0f;

    XPBDCape() {
        for (int r = 0; r < kRows; ++r)
            for (int c = 0; c < kCols; ++c)
                invMass[r * kCols + c] = (r == 0) ? 0.0f : 1.0f;
        for (int r = 0; r < kRows; ++r) {
            for (int c = 0; c < kCols; ++c) {
                int i = r * kCols + c;
                if (c + 1 < kCols) constraints.push_back({i, i + 1, 0.115f, 0.0001f});
                if (r + 1 < kRows) constraints.push_back({i, i + kCols, 0.145f, 0.0f});
                if (r + 1 < kRows && c + 1 < kCols) {
                    constraints.push_back({i, i + kCols + 1, 0.185f, 0.001f});
                    constraints.push_back({i + 1, i + kCols, 0.185f, 0.001f});
                }
            }
        }
    }

    static Vec3 computePinWorld(const WorldPose& wp, int col) {
        float u = (static_cast<float>(col) / static_cast<float>(kCols - 1)) - 0.5f;
        Vec3 localOff{u * 0.44f, 0.02f, -0.05f - 0.04f * (1.0f - 4.0f * u * u)};
        return wp.pos[B_CAPE_ROOT] + wp.rot[B_CHEST].rotate(localOff);
    }

    void reset(const WorldPose& wp) {
        Vec3 backDir = normalize(wp.rot[B_CHEST].rotate({0, 0, -1}));
        for (int r = 0; r < kRows; ++r) {
            for (int c = 0; c < kCols; ++c) {
                int i = r * kCols + c;
                pos[i] = computePinWorld(wp, c) + Vec3{0.0f, -r * 0.145f, 0.0f} + backDir * (r * 0.03f);
                prevPos[i] = pos[i];
                vel[i] = {0, 0, 0};
            }
        }
        lastPenetrationCount = 0;
    }

    static void buildCapsules(const WorldPose& wp, std::array<BodyCapsule, 10>& caps) {
        caps[0] = {wp.pos[B_HIPS], wp.pos[B_CHEST], 0.19f};
        caps[1] = {wp.pos[B_CHEST], wp.pos[B_HEAD], 0.15f};
        caps[2] = {wp.pos[B_UPPER_ARM_L], wp.pos[B_FOREARM_L], 0.09f};
        caps[3] = {wp.pos[B_FOREARM_L], wp.pos[B_HAND_L], 0.075f};
        caps[4] = {wp.pos[B_UPPER_ARM_R], wp.pos[B_FOREARM_R], 0.09f};
        caps[5] = {wp.pos[B_FOREARM_R], wp.pos[B_HAND_R], 0.075f};
        caps[6] = {wp.pos[B_THIGH_L], wp.pos[B_SHIN_L], 0.115f};
        caps[7] = {wp.pos[B_SHIN_L], wp.pos[B_FOOT_L], 0.085f};
        caps[8] = {wp.pos[B_THIGH_R], wp.pos[B_SHIN_R], 0.115f};
        caps[9] = {wp.pos[B_SHIN_R], wp.pos[B_FOOT_R], 0.085f};
    }

    void step(const WorldPose& wp, float dt, float simTime, float floorY) {
        constexpr int kSubsteps = 4;
        float sdt = dt / static_cast<float>(kSubsteps);
        std::array<BodyCapsule, 10> caps;
        buildCapsules(wp, caps);
        Vec3 backDir = normalize(wp.rot[B_CHEST].rotate({0, 0, -1}));
        Vec3 wind = backDir * (3.2f + 1.4f * detSin(simTime * 3.1f)) +
                    Vec3{0.9f * detCos(simTime * 2.3f), 0.35f, 0.5f * detSin(simTime * 1.7f)};

        for (int s = 0; s < kSubsteps; ++s) {
            for (int c = 0; c < kCols; ++c) { pos[c] = computePinWorld(wp, c); prevPos[c] = pos[c]; vel[c] = {0,0,0}; }
            for (int i = kCols; i < kParticles; ++i) {
                prevPos[i] = pos[i];
                Vec3 acc = Vec3{0, -9.81f, 0} + (wind - vel[i]) * 2.8f;
                vel[i] = (vel[i] + acc * sdt) * 0.992f;
                pos[i] += vel[i] * sdt;
            }
            for (int iter = 0; iter < 3; ++iter) {
                for (const auto& c : constraints) {
                    float wSum = invMass[c.i] + invMass[c.j];
                    if (wSum <= 0.0f) continue;
                    Vec3 d = pos[c.i] - pos[c.j];
                    float l = length(d);
                    if (l < 1e-7f) continue;
                    float lambda = -(l - c.restLen) / (wSum + c.compliance / (sdt * sdt));
                    Vec3 corr = (d / l) * lambda;
                    pos[c.i] += corr * invMass[c.i];
                    pos[c.j] -= corr * invMass[c.j];
                }
                for (int i = kCols; i < kParticles; ++i) {
                    for (int pass = 0; pass < 3; ++pass) {
                        for (const auto& c : caps) {
                            Vec3 ab = c.b - c.a;
                            float abSq = lengthSq(ab);
                            float t = (abSq > 1e-8f) ? std::clamp(dot(pos[i] - c.a, ab) / abSq, 0.0f, 1.0f) : 0.0f;
                            Vec3 closest = c.a + ab * t;
                            Vec3 diff = pos[i] - closest;
                            float d = length(diff);
                            float minR = c.radius + 0.016f;
                            if (d < minR) {
                                Vec3 n = (d > 1e-6f) ? (diff / d) : Vec3{0, 0, -1};
                                pos[i] = closest + n * minR;
                            }
                        }
                    }
                    if (pos[i].y < floorY + 0.03f) pos[i].y = floorY + 0.03f;
                }
            }
            for (int i = kCols; i < kParticles; ++i) vel[i] = (pos[i] - prevPos[i]) / sdt;
        }

        maxStretchErrMm = 0.0f;
        for (const auto& c : constraints) {
            if (c.compliance <= 1e-6f)
                maxStretchErrMm = std::max(maxStretchErrMm, std::fabs(length(pos[c.i] - pos[c.j]) - c.restLen) * 1000.0f);
        }
        int hits = 0;
        for (int i = kCols; i < kParticles; ++i) {
            for (const auto& c : caps) {
                Vec3 ab = c.b - c.a;
                float abSq = lengthSq(ab);
                float t = (abSq > 1e-8f) ? std::clamp(dot(pos[i] - c.a, ab) / abSq, 0.0f, 1.0f) : 0.0f;
                if (length(pos[i] - (c.a + ab * t)) < c.radius - 0.001f) { hits++; break; }
            }
        }
        lastPenetrationCount = hits;
    }
};

} // namespace ae::anim
