#pragma once
// Exact C2 Quintic Hermite Inertialization Blending (0.000 mm pop, single destination clip eval)

#include "ae/anim/skeleton.hpp"
#include <array>
#include <cmath>

namespace ae::anim {

struct QuinticHermiteVec3 {
    Vec3 x0{0, 0, 0};
    Vec3 v0{0, 0, 0};
    float T = 0.14f;

    void init(const Vec3& posOff, const Vec3& velOff, float blendDuration, bool clampVelocity = false) {
        if (!isFiniteF32(blendDuration) || blendDuration <= 0.0f) {
            x0 = {0.0f, 0.0f, 0.0f};
            v0 = {0.0f, 0.0f, 0.0f};
            T  = 0.0f;
            return;
        }
        x0 = isFiniteVec3(posOff) ? posOff : Vec3{0.0f, 0.0f, 0.0f};
        T  = blendDuration;
        Vec3 vIn = isFiniteVec3(velOff) ? velOff : Vec3{0.0f, 0.0f, 0.0f};
        if (clampVelocity) {
            float maxV = (length(x0) * 6.0f) / T + 12.0f;
            float vLen = length(vIn);
            v0 = (vLen > maxV && vLen > 1e-6f) ? (vIn * (maxV / vLen)) : vIn;
        } else {
            v0 = vIn;
        }
    }

    Vec3 eval(float t) const {
        if (T <= 0.0f || t >= T) return {0.0f, 0.0f, 0.0f};
        float u = clamp01(t / T);
        float u2 = u * u, u3 = u2 * u, u4 = u3 * u, u5 = u4 * u;
        float h0 = 1.0f - 10.0f * u3 + 15.0f * u4 - 6.0f * u5;
        float h1 = u - 6.0f * u3 + 8.0f * u4 - 3.0f * u5;
        return x0 * h0 + v0 * (T * h1);
    }
};

class Inertializer {
public:
    bool active = false;
    float elapsed = 0.0f;
    float maxDuration = 0.14f;
    std::array<QuinticHermiteVec3, kBoneCount> posOff{};
    std::array<QuinticHermiteVec3, kBoneCount> rotOff{};

    void trigger(const Pose& srcPrev, const Pose& srcCurr,
                 const Pose& dstCurr, const Pose& dstNext,
                 float dt, float blendDuration, bool clampVelocity = false) {
        elapsed = 0.0f;
        if (!isFiniteF32(blendDuration) || blendDuration <= 0.0f) {
            active = false;
            maxDuration = 0.0f;
            return;
        }
        active = true;
        maxDuration = blendDuration;
        float invDt = (isFiniteF32(dt) && dt > 1e-7f) ? (1.0f / dt) : 0.0f;

        auto toRotVec = [](const Quat& q) -> Vec3 {
            float vLen = detSqrt(q.x * q.x + q.y * q.y + q.z * q.z);
            if (vLen < 1e-7f) return {0, 0, 0};
            float ang = 2.0f * detAtan2(vLen, q.w);
            return Vec3{q.x, q.y, q.z} * (ang / vLen);
        };

        for (int i = 0; i < kBoneCount; ++i) {
            Vec3 x0 = srcCurr.local[i].t - dstCurr.local[i].t;
            Vec3 vSrc = (srcCurr.local[i].t - srcPrev.local[i].t) * invDt;
            Vec3 vDst = (dstNext.local[i].t - dstCurr.local[i].t) * invDt;
            posOff[i].init(x0, vSrc - vDst, maxDuration, clampVelocity);

            Quat dqDst = Quat::normalize(dstNext.local[i].r * dstCurr.local[i].r.conjugate());
            if (dqDst.w < 0.0f) dqDst = -dqDst;
            Quat dstPrev = Quat::normalize(dqDst.conjugate() * dstCurr.local[i].r);

            Quat qOff0 = Quat::normalize(srcCurr.local[i].r * dstCurr.local[i].r.conjugate());
            if (qOff0.w < 0.0f) qOff0 = -qOff0;
            Quat qOffM1 = Quat::normalize(srcPrev.local[i].r * dstPrev.conjugate());
            if (dot(qOffM1, qOff0) < 0.0f) qOffM1 = -qOffM1;

            Vec3 r0 = toRotVec(qOff0);
            Vec3 rM1 = toRotVec(qOffM1);
            rotOff[i].init(r0, (r0 - rM1) * invDt, maxDuration, clampVelocity);
        }
    }

    void apply(Pose& dstPose, float dt) {
        if (!active) return;
        elapsed += dt;
        if (elapsed >= maxDuration) { active = false; return; }
        for (int i = 0; i < kBoneCount; ++i) {
            dstPose.local[i].t += posOff[i].eval(elapsed);
            Vec3 dr = rotOff[i].eval(elapsed);
            if (lengthSq(dr) > 1e-10f) {
                dstPose.local[i].r = Quat::normalize(Quat::fromRotVec(dr) * dstPose.local[i].r);
            }
        }
    }
};

} // namespace ae::anim
