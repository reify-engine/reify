#include "ae/anim/viscera.hpp"

#include <algorithm>
#include <bit>

namespace ae::anim::viscera {

namespace {

inline constexpr double kTwoPow32    = 4294967296.0;
inline constexpr double kInvTwoPow32 = 1.0 / 4294967296.0;

inline float sanitizeF32(float x, float fallback = 0.0f) noexcept {
    return isFiniteF32(x) ? x : fallback;
}

inline Vec3 sanitizeVec3(const Vec3& v, const Vec3& fallback = {0.0f, 0.0f, 0.0f}) noexcept {
    return isFiniteVec3(v) ? v : fallback;
}

inline Quat sanitizeQuat(const Quat& q) noexcept {
    if (!isFiniteQuat(q)) return Quat::identity();
    const float l2 = ((q.x * q.x + q.y * q.y) + q.z * q.z) + q.w * q.w;
    if (!isFiniteF32(l2) || l2 <= 1e-12f) return Quat::identity();
    const float inv = 1.0f / ae::core::det_sqrt(l2);
    return {q.x * inv, q.y * inv, q.z * inv, q.w * inv};
}

inline Vec3 normalizeSafe(const Vec3& v, const Vec3& fallback) noexcept {
    if (!isFiniteVec3(v)) return fallback;
    const float l2 = lengthSq(v);
    if (!isFiniteF32(l2) || l2 <= 1e-12f) return fallback;
    const float inv = 1.0f / ae::core::det_sqrt(l2);
    return {v.x * inv, v.y * inv, v.z * inv};
}

// Closed-form constant-acceleration + optional exponential drag over subDt:
//   dv/dt + drag * v = accel
inline void integrateLinearSegment(Vec3& pos, Vec3& vel, const Vec3& accel, float drag, float h) noexcept {
    if (!(h > 0.0f) || !isFiniteF32(h)) return;
    const float d = (isFiniteF32(drag) && drag > 0.0f) ? drag : 0.0f;
    if (d <= 0.0f) {
        pos += vel * h + accel * (0.5f * h * h);
        vel += accel * h;
        return;
    }
    const float dh = d * h;
    const float e  = det_exp_f32(-dh);
    // Compute (1 - e) / d accurately even for tiny dh
    float oneMinusEOverD = 0.0f;
    if (dh < 1e-3f) {
        oneMinusEOverD = h * (1.0f - 0.5f * dh + (1.0f / 6.0f) * dh * dh);
    } else {
        oneMinusEOverD = (1.0f - e) / d;
    }
    // Integral of v(s) ds = v0 * ((1-e)/d) + accel * ((h - (1-e)/d) / d)
    float accelPosCoeff = 0.0f;
    if (dh < 1e-3f) {
        accelPosCoeff = 0.5f * h * h * (1.0f - (1.0f / 3.0f) * dh + (1.0f / 12.0f) * dh * dh);
    } else {
        accelPosCoeff = (h - oneMinusEOverD) / d;
    }
    pos += vel * oneMinusEOverD + accel * accelPosCoeff;
    vel  = vel * e + accel * oneMinusEOverD;
}

// Closed-form angular velocity + SO(3) orientation integration over subDt.
inline void integrateAngularSegment(Quat& q, Vec3& omega, const Vec3& angAccel, float drag, float h) noexcept {
    if (!(h > 0.0f) || !isFiniteF32(h)) return;
    Vec3 deltaTheta{0.0f, 0.0f, 0.0f};
    integrateLinearSegment(deltaTheta, omega, angAccel, drag, h);
    if (lengthSq(deltaTheta) > 0.0f) {
        q = sanitizeQuat(so3Exp(deltaTheta) * q);
    }
}

// Exact closed-form return step with zeta >= 1.0 (critically damped or overdamped).
// Guarantees 0.0 overshoot whenever initial velocity does not drive across zero faster than critical rate.
inline void stepReturnDamped(float& q, float& v, float omegaR, float zetaR, float h) noexcept {
    if (!isFiniteF32(h) || !(h > 0.0f)) return;
    const float w = clampf(sanitizeF32(omegaR, 1e-4f), 1e-4f, 1e6f);
    // Clamp extreme zeta to avoid z*z overflow and float32 underflow freeze while preserving
    // strong overdamping behavior; rationalized root r1 = -w / (z + disc) eliminates cancellation.
    const float z = isFiniteF32(zetaR) ? clampf(zetaR, 1.0f, 1e4f) : 1.0f;
    const float q0 = sanitizeF32(q);
    const float v0 = sanitizeF32(v);
    const float sign0 = (q0 >= 0.0f) ? 1.0f : -1.0f;

    float qNext = 0.0f;
    float vNext = 0.0f;

    if (z <= 1.0001f) {
        // Critically damped (zeta == 1.0): exact closed form
        const float e  = det_exp_f32(-w * h);
        const float j1 = v0 + w * q0;
        qNext = (q0 + j1 * h) * e;
        vNext = (v0 - w * j1 * h) * e;
    } else {
        // Overdamped (zeta > 1.0): rationalized negative real roots r1 > r2 without cancellation
        const float disc     = ae::core::det_sqrt(std::max(0.0f, (z - 1.0f) * (z + 1.0f)));
        const float zPlusD   = z + disc;
        const float r1       = -w / zPlusD;
        const float r2       = -w * zPlusD;
        const float inv2Disc = 0.5f / std::max(1e-12f, disc);
        const float c1       = (v0 / std::max(1e-12f, 2.0f * w * disc)) + q0 * (zPlusD * inv2Disc);
        const float c2       = q0 - c1;
        const float e1       = det_exp_f32(r1 * h);
        const float e2       = det_exp_f32(r2 * h);
        qNext = c1 * e1 + c2 * e2;
        vNext = c1 * r1 * e1 + c2 * r2 * e2;
        // Prevent float32 underflow freeze when r1 * h is nonzero but exp(r1 * h) rounds to 1.0
        if (qNext == q0 && q0 != 0.0f && r1 * h < 0.0f) {
            const float linStep = q0 * (r1 * h);
            qNext = (detAbs(linStep) > 0.0f) ? (q0 + linStep) : (q0 * 0.999999f);
        }
    }

    if (!isFiniteF32(qNext) || !isFiniteF32(vNext)) {
        qNext = 0.0f;
        vNext = 0.0f;
    }
    // Enforce strict 0-overshoot boundary if floating-point rounding touches zero
    if (qNext * sign0 < 0.0f) {
        qNext = 0.0f;
        vNext = 0.0f;
    }
    q = qNext;
    v = vNext;
}

// Exact closed-form outbound elastic step with zeta in [0, 1).
// Splits analytically at the exact turning point t_peak where v(t_peak) == 0 if t_peak < h.
inline void stepOutboundElastic(float& q, float& v,
                                float omegaOut, float zetaOut,
                                float omegaRet, float zetaRet,
                                float h) noexcept {
    if (!isFiniteF32(h) || !(h > 0.0f)) return;
    const float w  = clampf(sanitizeF32(omegaOut, 1e-4f), 1e-4f, 1e6f);
    const float z  = clampf(sanitizeF32(zetaOut, 0.0f), 0.0f, 0.995f);
    const float wd = w * ae::core::det_sqrt(std::max(1e-6f, 1.0f - z * z));

    const float q0 = q;
    const float v0 = v;
    const float a  = q0;
    const float b  = (v0 + z * w * q0) / wd;

    // Velocity v(t) = e^(-z*w*t) * (v0 * cos(wd*t) - ((z*w*v0 + w*w*q0)/wd) * sin(wd*t))
    // Zero crossing (turning point): tan(wd * t_peak) = (wd * v0) / (z*w*v0 + w*w*q0)
    const float num = wd * v0;
    const float den = z * w * v0 + w * w * q0;

    float tPeak = h + 1.0f; // sentinel > h
    if (detAbs(num) > 1e-12f || detAbs(den) > 1e-12f) {
        float ang = ae::core::det_atan2(num, den);
        if (ang <= 0.0f) ang += kPi;
        tPeak = ang / wd;
    }

    if (tPeak > 0.0f && tPeak < h) {
        // Advance strictly to turning point (peak displacement, v == 0)
        float sP = 0.0f, cP = 1.0f;
        ae::core::det_sincos(wd * tPeak, sP, cP);
        const float eP = det_exp_f32(-z * w * tPeak);
        q = eP * (a * cP + b * sP);
        v = 0.0f;
        // Continue remaining (h - tPeak) in critically/over-damped return regime (0 overshoot)
        stepReturnDamped(q, v, omegaRet, zetaRet, h - tPeak);
    } else {
        float sH = 0.0f, cH = 1.0f;
        ae::core::det_sincos(wd * h, sH, cH);
        const float eH = det_exp_f32(-z * w * h);
        q = eH * (a * cH + b * sH);
        v = eH * (v0 * cH - ((z * w * v0 + w * w * q0) / wd) * sH);
    }
}

} // namespace

// =============================================================================
// Shared Deterministic Helpers
// =============================================================================

Vec3 so3Log(const Quat& qIn) noexcept {
    Quat q = sanitizeQuat(qIn);
    if (q.w < 0.0f) q = -q;
    const float vLen = ae::core::det_sqrt((q.x * q.x + q.y * q.y) + q.z * q.z);
    if (vLen < 1e-7f) {
        return {detCanonicalZero(2.0f * q.x),
                detCanonicalZero(2.0f * q.y),
                detCanonicalZero(2.0f * q.z)};
    }
    const float ang   = 2.0f * ae::core::det_atan2(vLen, q.w);
    const float scale = ang / vLen;
    return {q.x * scale, q.y * scale, q.z * scale};
}

Quat so3Exp(const Vec3& rvIn) noexcept {
    const Vec3 rv = sanitizeVec3(rvIn);
    const float ang = ae::core::det_sqrt(lengthSq(rv));
    if (!isFiniteF32(ang) || ang < 1e-7f) {
        return sanitizeQuat({0.5f * rv.x, 0.5f * rv.y, 0.5f * rv.z, 1.0f});
    }
    float s = 0.0f, c = 1.0f;
    ae::core::det_sincos(0.5f * ang, s, c);
    const float scale = s / ang;
    return sanitizeQuat({rv.x * scale, rv.y * scale, rv.z * scale, c});
}

uint64_t hashCanonicalF32(uint64_t h, float v) noexcept {
    const float clean = isFiniteF32(v) ? detCanonicalZero(v) : 0.0f;
    const uint32_t bits = std::bit_cast<uint32_t>(clean);
    uint8_t le[4] = {
        static_cast<uint8_t>(bits & 0xFFu),
        static_cast<uint8_t>((bits >> 8u) & 0xFFu),
        static_cast<uint8_t>((bits >> 16u) & 0xFFu),
        static_cast<uint8_t>((bits >> 24u) & 0xFFu)
    };
    return fnv1aHashBytes(h, le, 4u);
}

uint64_t hashCanonicalVec3(uint64_t h, const Vec3& v) noexcept {
    h = hashCanonicalF32(h, v.x);
    h = hashCanonicalF32(h, v.y);
    h = hashCanonicalF32(h, v.z);
    return h;
}

uint64_t hashCanonicalQuat(uint64_t h, const Quat& qIn) noexcept {
    Quat q = sanitizeQuat(qIn);
    if (q.w < 0.0f) q = -q;
    h = hashCanonicalF32(h, q.x);
    h = hashCanonicalF32(h, q.y);
    h = hashCanonicalF32(h, q.z);
    h = hashCanonicalF32(h, q.w);
    return h;
}

// =============================================================================
// 1. SubframeInputIntegrator
// =============================================================================

float SubframeInputIntegrator::fracToTheta(uint32_t subframe_frac_q32) noexcept {
    const double d = static_cast<double>(subframe_frac_q32) * kInvTwoPow32;
    const float f = static_cast<float>(d);
    return (f >= 1.0f) ? kMaxSubframeThetaF32 : ((f < 0.0f) ? 0.0f : f);
}

uint32_t SubframeInputIntegrator::secondsToFracQ32(float offsetSec, float dt) noexcept {
    if (!isFiniteF32(offsetSec) || !isFiniteF32(dt) || dt <= 0.0f || offsetSec <= 0.0f) {
        return 0u;
    }
    const double ratio = static_cast<double>(offsetSec) / static_cast<double>(dt);
    if (ratio >= 1.0) return 0xFFFFFFFFu;
    const double scaled = ae::core::det_floor_f64(ratio * kTwoPow32);
    if (scaled <= 0.0) return 0u;
    if (scaled >= kTwoPow32 - 1.0) return 0xFFFFFFFFu;
    return static_cast<uint32_t>(scaled);
}

void SubframeInputIntegrator::splitTickDt(uint32_t subframe_frac_q32, float dt,
                                          float& outPreDt, float& outPostDt) noexcept {
    if (!isFiniteF32(dt) || dt <= 0.0f) {
        outPreDt  = 0.0f;
        outPostDt = 0.0f;
        return;
    }
    const double dtD   = static_cast<double>(dt);
    const double fracD = static_cast<double>(subframe_frac_q32) * kInvTwoPow32;
    const double remD  = (kTwoPow32 - static_cast<double>(subframe_frac_q32)) * kInvTwoPow32;
    outPreDt  = static_cast<float>(dtD * fracD);
    outPostDt = static_cast<float>(dtD * remD);
}

void SubframeInputIntegrator::advanceSubinterval(SubframeKinematicState& state,
                                                 const Vec3& linearAccel,
                                                 const Vec3& angularAccel,
                                                 float linearDrag,
                                                 float angularDrag,
                                                 float subDt) noexcept {
    if (!isFiniteF32(subDt) || subDt <= 0.0f) return;
    state.position        = sanitizeVec3(state.position);
    state.velocity        = sanitizeVec3(state.velocity);
    state.orientation     = sanitizeQuat(state.orientation);
    state.angularVelocity = sanitizeVec3(state.angularVelocity);

    integrateLinearSegment(state.position, state.velocity, sanitizeVec3(linearAccel), linearDrag, subDt);
    integrateAngularSegment(state.orientation, state.angularVelocity, sanitizeVec3(angularAccel), angularDrag, subDt);
    state.phaseElapsedSec = sanitizeF32(state.phaseElapsedSec) + subDt;
}

SubframeStepResult SubframeInputIntegrator::integrateEvent(const SubframeKinematicState& initial,
                                                           const SubframeImpulseEvent& ev,
                                                           float dt) noexcept {
    SubframeStepResult out{};
    out.state = initial;
    out.state.position        = sanitizeVec3(out.state.position);
    out.state.velocity        = sanitizeVec3(out.state.velocity);
    out.state.orientation     = sanitizeQuat(out.state.orientation);
    out.state.angularVelocity = sanitizeVec3(out.state.angularVelocity);
    out.state.phaseElapsedSec = sanitizeF32(out.state.phaseElapsedSec);

    if (!isFiniteF32(dt) || dt <= 0.0f) {
        out.valid = false;
        return out;
    }

    out.theta = fracToTheta(ev.subframe_frac_q32);
    splitTickDt(ev.subframe_frac_q32, dt, out.preDtSec, out.postDtSec);

    // 1. Pre-event subinterval [0, theta * dt]
    if (out.preDtSec > 0.0f) {
        advanceSubinterval(out.state, ev.preLinearAccel, ev.preAngularAccel,
                           ev.linearDrag, ev.angularDrag, out.preDtSec);
    }

    // 2. Instantaneous impulse & transition onset at t = theta * dt
    out.state.velocity        += sanitizeVec3(ev.instantDeltaVel);
    out.state.angularVelocity += sanitizeVec3(ev.instantDeltaAngVel);
    if (ev.resetPhaseClock) {
        out.state.phaseElapsedSec = 0.0f;
    }

    // 3. Post-event subinterval [theta * dt, dt] of exact duration (1 - theta) * dt
    if (out.postDtSec > 0.0f) {
        advanceSubinterval(out.state, ev.postLinearAccel, ev.postAngularAccel,
                           ev.linearDrag, ev.angularDrag, out.postDtSec);
    }

    out.valid = isFiniteVec3(out.state.position) && isFiniteVec3(out.state.velocity) &&
                isFiniteQuat(out.state.orientation) && isFiniteVec3(out.state.angularVelocity);
    return out;
}

SubframeStepResult SubframeInputIntegrator::integrateEventBatch(const SubframeKinematicState& initial,
                                                                const SubframeImpulseEvent* events,
                                                                uint32_t eventCount,
                                                                float dt) noexcept {
    SubframeStepResult out{};
    out.state = initial;
    out.state.position        = sanitizeVec3(out.state.position);
    out.state.velocity        = sanitizeVec3(out.state.velocity);
    out.state.orientation     = sanitizeQuat(out.state.orientation);
    out.state.angularVelocity = sanitizeVec3(out.state.angularVelocity);
    out.state.phaseElapsedSec = sanitizeF32(out.state.phaseElapsedSec);

    if (!isFiniteF32(dt) || dt <= 0.0f) {
        out.valid = false;
        return out;
    }
    if (eventCount > kMaxSubframeEvents) {
        out.valid    = false;
        out.overflow = true;
        return out;
    }
    if (eventCount == 0u) {
        out.postDtSec = dt;
        advanceSubinterval(out.state, {}, {}, 0.0f, 0.0f, dt);
        return out;
    }
    if (!events) {
        out.valid = false;
        return out;
    }

    const uint32_t n = eventCount;
    std::array<uint32_t, kMaxSubframeEvents> order{};
    for (uint32_t i = 0u; i < n; ++i) order[i] = i;

    // Deterministic insertion sort by subframe_frac_q32 (stable on index)
    for (uint32_t i = 1u; i < n; ++i) {
        const uint32_t key = order[i];
        const uint32_t keyFrac = events[key].subframe_frac_q32;
        uint32_t j = i;
        while (j > 0u && events[order[j - 1u]].subframe_frac_q32 > keyFrac) {
            order[j] = order[j - 1u];
            --j;
        }
        order[j] = key;
    }

    double cursorFracD = 0.0;
    const double dtD = static_cast<double>(dt);
    Vec3 curLinAccel = sanitizeVec3(events[order[0u]].preLinearAccel);
    Vec3 curAngAccel = sanitizeVec3(events[order[0u]].preAngularAccel);
    float curLinDrag = events[order[0u]].linearDrag;
    float curAngDrag = events[order[0u]].angularDrag;

    for (uint32_t i = 0u; i < n; ++i) {
        const SubframeImpulseEvent& ev = events[order[i]];
        const double evFracD = static_cast<double>(ev.subframe_frac_q32) * kInvTwoPow32;
        const float segDt = static_cast<float>(std::max(0.0, evFracD - cursorFracD) * dtD);
        if (segDt > 0.0f) {
            advanceSubinterval(out.state, curLinAccel, curAngAccel, curLinDrag, curAngDrag, segDt);
        }
        out.state.velocity        += sanitizeVec3(ev.instantDeltaVel);
        out.state.angularVelocity += sanitizeVec3(ev.instantDeltaAngVel);
        if (ev.resetPhaseClock) {
            out.state.phaseElapsedSec = 0.0f;
        }
        curLinAccel = sanitizeVec3(ev.postLinearAccel);
        curAngAccel = sanitizeVec3(ev.postAngularAccel);
        curLinDrag  = ev.linearDrag;
        curAngDrag  = ev.angularDrag;
        cursorFracD = evFracD;
    }

    const float tailDt = static_cast<float>(std::max(0.0, 1.0 - cursorFracD) * dtD);
    if (tailDt > 0.0f) {
        advanceSubinterval(out.state, curLinAccel, curAngAccel, curLinDrag, curAngDrag, tailDt);
    }

    out.theta     = fracToTheta(events[order[n - 1u]].subframe_frac_q32);
    out.preDtSec  = static_cast<float>(cursorFracD * dtD);
    out.postDtSec = tailDt;
    out.valid     = isFiniteVec3(out.state.position) && isFiniteVec3(out.state.velocity) &&
                    isFiniteQuat(out.state.orientation) && isFiniteVec3(out.state.angularVelocity);
    return out;
}

// =============================================================================
// 2. TransitionWindowAutomaton & InputHorizonBuffer
// =============================================================================

bool TransitionStateDesc::addInterval(const PhaseChannelInterval& iv) noexcept {
    if (intervalCount >= kMaxIntervals) return false;
    PhaseChannelInterval clean = iv;
    clean.uStart = clamp01(sanitizeF32(iv.uStart, 0.0f));
    clean.uEnd   = clamp01(sanitizeF32(iv.uEnd, 1.0f));
    if (clean.uEnd < clean.uStart) std::swap(clean.uStart, clean.uEnd);
    intervals[intervalCount++] = clean;
    return true;
}

void InputHorizonBuffer::clear() noexcept {
    for (auto& s : slots) s = BufferedCommand{};
}

bool InputHorizonBuffer::push(const BufferedCommand& cmdIn) noexcept {
    if (!isFiniteF32(cmdIn.horizonRemainingSec) || cmdIn.horizonRemainingSec <= 0.0f) {
        return false;
    }
    BufferedCommand cmd = cmdIn;
    cmd.valid           = true;
    cmd.arrivedThisTick = true;
    cmd.enqueueSeq      = nextSeq++;

    uint32_t targetIdx = kCapacity;
    for (uint32_t i = 0u; i < kCapacity; ++i) {
        if (!slots[i].valid) {
            targetIdx = i;
            break;
        }
    }
    if (targetIdx == kCapacity) {
        // Evict strictly lowest priority (oldest enqueueSeq on tie)
        targetIdx = 0u;
        for (uint32_t i = 1u; i < kCapacity; ++i) {
            const bool lowerPrio = (slots[i].cancel_priority < slots[targetIdx].cancel_priority);
            const bool sameOlder = (slots[i].cancel_priority == slots[targetIdx].cancel_priority) &&
                                   (slots[i].enqueueSeq < slots[targetIdx].enqueueSeq);
            if (lowerPrio || sameOlder) targetIdx = i;
        }
        // Only evict if incoming command has >= evicted priority
        if (cmd.cancel_priority < slots[targetIdx].cancel_priority) {
            return false;
        }
    }
    slots[targetIdx] = cmd;
    return true;
}

void InputHorizonBuffer::consume(uint32_t slotIndex) noexcept {
    if (slotIndex < kCapacity) {
        slots[slotIndex].valid = false;
    }
}

void InputHorizonBuffer::advanceTick(float tickDt) noexcept {
    if (!isFiniteF32(tickDt) || tickDt <= 0.0f) return;
    for (auto& s : slots) {
        if (!s.valid) continue;
        float ageDt = tickDt;
        if (s.arrivedThisTick) {
            float preDt = 0.0f, postDt = 0.0f;
            SubframeInputIntegrator::splitTickDt(s.subframe_frac_q32, tickDt, preDt, postDt);
            ageDt = postDt;
            s.arrivedThisTick   = false;
            s.subframe_frac_q32 = 0u;
        }
        s.horizonRemainingSec -= ageDt;
        if (!isFiniteF32(s.horizonRemainingSec) || s.horizonRemainingSec <= 0.0f) {
            s.valid = false;
        }
    }
}

uint32_t InputHorizonBuffer::activeCount() const noexcept {
    uint32_t c = 0u;
    for (const auto& s : slots) {
        if (s.valid) ++c;
    }
    return c;
}

void TransitionWindowAutomaton::reset() noexcept {
    stateDefined.fill(false);
    inputBuffer.clear();
    currentStateId  = 0u;
    stateElapsedSec = 0.0f;
    initialized     = false;
}

bool TransitionWindowAutomaton::registerState(const TransitionStateDesc& desc) noexcept {
    if (desc.stateId >= kMaxStates) return false;
    if (!isFiniteF32(desc.durationSec) || desc.durationSec <= 1e-6f) return false;
    if (desc.parentStateId >= static_cast<int16_t>(kMaxStates)) return false;
    if (desc.parentStateId == static_cast<int16_t>(desc.stateId)) return false;

    // Cycle check if parent already defined
    int16_t p = desc.parentStateId;
    for (uint32_t depth = 0u; p >= 0 && depth < kMaxStates; ++depth) {
        if (p == static_cast<int16_t>(desc.stateId)) return false;
        if (!stateDefined[static_cast<uint32_t>(p)]) break;
        p = states[static_cast<uint32_t>(p)].parentStateId;
    }

    TransitionStateDesc clean = desc;
    clean.defaultBlendSec = (isFiniteF32(desc.defaultBlendSec) && desc.defaultBlendSec >= 0.0f)
                                ? desc.defaultBlendSec
                                : 0.12f;
    clean.intervalCount = std::min(desc.intervalCount, TransitionStateDesc::kMaxIntervals);
    states[desc.stateId]       = clean;
    stateDefined[desc.stateId] = true;
    return true;
}

bool TransitionWindowAutomaton::enterState(uint16_t stateId, float initialElapsedSec) noexcept {
    if (stateId >= kMaxStates || !stateDefined[stateId]) return false;
    currentStateId  = stateId;
    stateElapsedSec = (isFiniteF32(initialElapsedSec) && initialElapsedSec >= 0.0f)
                          ? initialElapsedSec
                          : 0.0f;
    initialized = true;
    return true;
}

bool TransitionWindowAutomaton::bufferCommand(const BufferedCommand& cmd) noexcept {
    return inputBuffer.push(cmd);
}

float TransitionWindowAutomaton::currentPhaseU() const noexcept {
    if (!initialized || currentStateId >= kMaxStates || !stateDefined[currentStateId]) return 0.0f;
    const TransitionStateDesc& st = states[currentStateId];
    if (st.durationSec <= 1e-6f) return 0.0f;
    if (st.looping) {
        const float cycles = ae::core::det_floor(stateElapsedSec / st.durationSec);
        const float rem = stateElapsedSec - cycles * st.durationSec;
        return clamp01(rem / st.durationSec);
    }
    return clamp01(stateElapsedSec / st.durationSec);
}

uint32_t TransitionWindowAutomaton::gatherHierarchyIntervals(uint16_t stateId,
                                                             PhaseChannelInterval* outIntervals,
                                                             uint32_t maxOut) const noexcept {
    uint32_t count = 0u;
    int16_t cur = static_cast<int16_t>(stateId);
    for (uint32_t depth = 0u; cur >= 0 && depth < 8u; ++depth) {
        const uint32_t idx = static_cast<uint32_t>(cur);
        if (idx >= kMaxStates || !stateDefined[idx]) break;
        const TransitionStateDesc& st = states[idx];
        for (uint32_t i = 0u; i < st.intervalCount && count < maxOut; ++i) {
            outIntervals[count++] = st.intervals[i];
        }
        cur = st.parentStateId;
    }
    return count;
}

uint64_t TransitionWindowAutomaton::queryChannelMask(uint16_t stateId, float u) const noexcept {
    if (stateId >= kMaxStates || !stateDefined[stateId]) return kChannelMaskNone;
    const float uc = clamp01(sanitizeF32(u, 0.0f));
    std::array<PhaseChannelInterval, 64u> ivs{};
    const uint32_t n = gatherHierarchyIntervals(stateId, ivs.data(), static_cast<uint32_t>(ivs.size()));
    uint64_t mask = kChannelMaskNone;
    for (uint32_t i = 0u; i < n; ++i) {
        if (uc >= ivs[i].uStart && uc <= ivs[i].uEnd) {
            mask |= ivs[i].channel_mask;
        }
    }
    return mask;
}

uint64_t TransitionWindowAutomaton::currentChannelMask() const noexcept {
    if (!initialized) return kChannelMaskNone;
    return queryChannelMask(currentStateId, currentPhaseU());
}

TransitionStepResult TransitionWindowAutomaton::step(float dt) noexcept {
    TransitionStepResult res{};
    if (!initialized || currentStateId >= kMaxStates || !stateDefined[currentStateId]) {
        return res;
    }
    res.fromStateId = currentStateId;
    res.toStateId   = currentStateId;

    if (!isFiniteF32(dt) || dt <= 0.0f) {
        res.phaseU            = currentPhaseU();
        res.activeChannelMask = currentChannelMask();
        return res;
    }

    const TransitionStateDesc& st = states[currentStateId];
    const float dur = st.durationSec;

    // Gather all active phase intervals from current state + ancestors
    std::array<PhaseChannelInterval, 64u> ivs{};
    const uint32_t ivCount = gatherHierarchyIntervals(currentStateId, ivs.data(), static_cast<uint32_t>(ivs.size()));

    // Base elapsed time within current cycle
    float baseElapsed = stateElapsedSec;
    if (st.looping && dur > 1e-6f) {
        baseElapsed = stateElapsedSec - ae::core::det_floor(stateElapsedSec / dur) * dur;
        if (baseElapsed < 0.0f) baseElapsed += dur;
    }

    // Evaluate earliest continuous firing instant t_fire in [0, dt] across all buffered commands
    bool     foundFire      = false;
    float    bestFireOffset = dt + 1.0f;
    uint16_t bestPriority   = 0u;
    uint64_t bestSeq        = ~0ull;
    uint32_t bestSlot       = InputHorizonBuffer::kCapacity;

    const float stateEndOffset = st.looping ? dt : std::max(0.0f, dur - baseElapsed);

    for (uint32_t si = 0u; si < InputHorizonBuffer::kCapacity; ++si) {
        const BufferedCommand& cmd = inputBuffer.slots[si];
        if (!cmd.valid) continue;
        if (cmd.targetStateId >= kMaxStates || !stateDefined[cmd.targetStateId]) continue;

        float cmdArrOffset = 0.0f;
        if (cmd.arrivedThisTick) {
            float preDt = 0.0f, postDt = 0.0f;
            SubframeInputIntegrator::splitTickDt(cmd.subframe_frac_q32, dt, preDt, postDt);
            cmdArrOffset = preDt;
        }
        const float cmdExpOffset = std::min(dt, cmdArrOffset + cmd.horizonRemainingSec);
        if (cmdExpOffset < cmdArrOffset) continue;

        // Check every interval in hierarchy (including next loop cycle if looping crosses boundary)
        const int maxCycleChecks = st.looping ? 2 : 1;
        for (int cyc = 0; cyc < maxCycleChecks; ++cyc) {
            const float cycleShift = static_cast<float>(cyc) * dur;
            for (uint32_t ii = 0u; ii < ivCount; ++ii) {
                const PhaseChannelInterval& iv = ivs[ii];
                if ((cmd.channel_mask & iv.cancel_allow_mask) == 0ull) continue;
                if (cmd.cancel_priority < iv.cancel_priority) continue;

                const float winStartOff = cycleShift + iv.uStart * dur - baseElapsed;
                const float winEndOff   = cycleShift + iv.uEnd   * dur - baseElapsed;

                const float lo = std::max({0.0f, cmdArrOffset, winStartOff});
                const float hi = std::min({dt, cmdExpOffset, winEndOff, st.looping ? dt : stateEndOffset});
                if (lo <= hi + 1e-7f) {
                    const float tFire = clampf(lo, 0.0f, dt);
                    const bool earlier   = (!foundFire) || (tFire < bestFireOffset - 1e-7f);
                    const bool tiedTime  = foundFire && (detAbs(tFire - bestFireOffset) <= 1e-7f);
                    const bool higherPr  = tiedTime && (cmd.cancel_priority > bestPriority);
                    const bool fifoTie   = tiedTime && (cmd.cancel_priority == bestPriority) &&
                                           (cmd.enqueueSeq < bestSeq);
                    if (earlier || higherPr || fifoTie) {
                        foundFire      = true;
                        bestFireOffset = tFire;
                        bestPriority   = cmd.cancel_priority;
                        bestSeq        = cmd.enqueueSeq;
                        bestSlot       = si;
                    }
                }
            }
        }
    }

    if (foundFire && bestSlot < InputHorizonBuffer::kCapacity) {
        const BufferedCommand fired = inputBuffer.slots[bestSlot];
        inputBuffer.consume(bestSlot);

        const float postElapsed = std::max(0.0f, dt - bestFireOffset);
        const uint16_t dstId = fired.targetStateId;
        const float blendSec = (isFiniteF32(fired.blendDurationSec) && fired.blendDurationSec >= 0.0f)
                                   ? fired.blendDurationSec
                                   : states[dstId].defaultBlendSec;

        currentStateId  = dstId;
        stateElapsedSec = postElapsed;

        // Age remaining commands cleanly
        inputBuffer.advanceTick(dt);

        res.transitioned             = true;
        res.completedNaturally       = false;
        res.toStateId                = dstId;
        res.firedCommandId           = fired.commandId;
        res.firedCancelPriority      = fired.cancel_priority;
        res.fireOffsetSec            = bestFireOffset;
        res.fireSubframeFracQ32      = SubframeInputIntegrator::secondsToFracQ32(bestFireOffset, dt);
        res.postTransitionElapsedSec = postElapsed;
        res.blendDurationSec         = blendSec;
        res.phaseU                   = currentPhaseU();
        res.activeChannelMask        = currentChannelMask();
        return res;
    }

    // No buffered cancel fired: advance state clock normally
    stateElapsedSec += dt;
    if (!st.looping && stateElapsedSec >= dur) {
        const float overshoot = stateElapsedSec - dur;
        const float fireOff   = std::max(0.0f, dt - overshoot);
        if (st.naturalNextStateId < kMaxStates && stateDefined[st.naturalNextStateId] &&
            st.naturalNextStateId != currentStateId) {
            const uint16_t nextId = st.naturalNextStateId;
            currentStateId  = nextId;
            stateElapsedSec = overshoot;
            res.transitioned             = true;
            res.completedNaturally       = true;
            res.toStateId                = nextId;
            res.fireOffsetSec            = fireOff;
            res.fireSubframeFracQ32      = SubframeInputIntegrator::secondsToFracQ32(fireOff, dt);
            res.postTransitionElapsedSec = overshoot;
            res.blendDurationSec         = states[nextId].defaultBlendSec;
        } else {
            stateElapsedSec        = dur;
            res.completedNaturally = true;
        }
    }

    inputBuffer.advanceTick(dt);
    res.phaseU            = currentPhaseU();
    res.activeChannelMask = currentChannelMask();
    return res;
}

void TransitionWindowAutomaton::syncInertializer(const TransitionStepResult& res,
                                                 Inertializer& inert,
                                                 const Pose& srcPrev, const Pose& srcCurr,
                                                 const Pose& dstCurr, const Pose& dstNext,
                                                 float dt, bool clampVelocity) noexcept {
    if (!res.transitioned) return;
    inert.trigger(srcPrev, srcCurr, dstCurr, dstNext, dt, res.blendDurationSec, clampVelocity);
}

void TransitionWindowAutomaton::syncInertializer64(const TransitionStepResult& res,
                                                   ae::motion::Inertializer64& inert,
                                                   const ae::motion::Pose64& srcPrev,
                                                   const ae::motion::Pose64& srcCurr,
                                                   const ae::motion::Pose64& dstCurr,
                                                   const ae::motion::Pose64& dstNext,
                                                   float dt, bool clampVelocity) noexcept {
    if (!res.transitioned) return;
    inert.trigger(srcPrev, srcCurr, dstCurr, dstNext, dt, res.blendDurationSec, clampVelocity);
}

// =============================================================================
// 3. MomentumConservingHitstop
// =============================================================================

void MomentumConservingHitstop::reset() noexcept {
    active           = false;
    elapsedSec       = 0.0f;
    contactNormal    = {0.0f, 0.0f, 1.0f};
    totalImpulseX    = 0.0;
    totalImpulseY    = 0.0;
    totalImpulseZ    = 0.0;
    releasedImpulseX = 0.0;
    releasedImpulseY = 0.0;
    releasedImpulseZ = 0.0;
    vibAmplitudeM    = 0.0f;
}

void MomentumConservingHitstop::trigger(const Vec3& impulseNsIn,
                                        const Vec3& contactNormalOverride,
                                        const HitstopConfig* cfgOverride) noexcept {
    if (cfgOverride) {
        config = *cfgOverride;
    }
    const Vec3 imp = sanitizeVec3(impulseNsIn);

    // Conserve any unreleased remainder from an already-active hitstop!
    const double remX = active ? (totalImpulseX - releasedImpulseX) : 0.0;
    const double remY = active ? (totalImpulseY - releasedImpulseY) : 0.0;
    const double remZ = active ? (totalImpulseZ - releasedImpulseZ) : 0.0;

    totalImpulseX    = remX + static_cast<double>(imp.x);
    totalImpulseY    = remY + static_cast<double>(imp.y);
    totalImpulseZ    = remZ + static_cast<double>(imp.z);
    releasedImpulseX = 0.0;
    releasedImpulseY = 0.0;
    releasedImpulseZ = 0.0;
    elapsedSec       = 0.0f;

    const Vec3 ov = sanitizeVec3(contactNormalOverride);
    if (lengthSq(ov) > 1e-12f) {
        contactNormal = normalizeSafe(ov, {0.0f, 0.0f, 1.0f});
    } else if (lengthSq(imp) > 1e-12f) {
        contactNormal = normalizeSafe(imp, {0.0f, 0.0f, 1.0f});
    } else {
        contactNormal = {0.0f, 0.0f, 1.0f};
    }

    const float jMag = ae::core::det_sqrt(
        static_cast<float>(totalImpulseX * totalImpulseX +
                           totalImpulseY * totalImpulseY +
                           totalImpulseZ * totalImpulseZ));
    vibAmplitudeM = clampf(jMag * sanitizeF32(config.vibMetersPerNs, 0.00035f),
                           0.0f,
                           std::max(0.0f, sanitizeF32(config.maxVibAmplitudeM, 0.025f)));
    active = true;
}

float MomentumConservingHitstop::evaluateTimeScaleCurve(float s, float minScale, float holdFrac) noexcept {
    const float sc   = clamp01(sanitizeF32(s, 1.0f));
    const float aMin = clampf(sanitizeF32(minScale, 0.05f), 0.001f, 1.0f);
    const float hf   = clampf(sanitizeF32(holdFrac, 0.60f), 0.0f, 0.99f);
    if (sc <= hf) return aMin;
    if (sc >= 1.0f) return 1.0f;
    const float u = clamp01((sc - hf) / (1.0f - hf));
    return aMin + (1.0f - aMin) * smootherstep(u);
}

float MomentumConservingHitstop::evaluateReleaseCdf(float s) const noexcept {
    const float sc = clamp01(sanitizeF32(s, 1.0f));
    if (sc <= 0.0f) return 0.0f;
    if (sc >= 1.0f) return 1.0f;
    const float rh   = clampf(sanitizeF32(config.releaseHoldFrac, 0.60f), 0.0f, 0.99f);
    const float pre  = clampf(sanitizeF32(config.preReleaseFraction, 0.0f), 0.0f, 0.99f);
    const float ramp = (sc <= rh) ? 0.0f : smootherstep(clamp01((sc - rh) / (1.0f - rh)));
    return clamp01(pre * sc + (1.0f - pre) * ramp);
}

Vec3 MomentumConservingHitstop::withheldImpulse() const noexcept {
    if (!active) return {0.0f, 0.0f, 0.0f};
    return {
        static_cast<float>(totalImpulseX - releasedImpulseX),
        static_cast<float>(totalImpulseY - releasedImpulseY),
        static_cast<float>(totalImpulseZ - releasedImpulseZ)
    };
}

HitstopStepOutput MomentumConservingHitstop::step(float dt) noexcept {
    HitstopStepOutput out{};
    // Guard against non-finite, non-positive, or subnormal dt (prevents 1/dt -> +inf -> NaN force).
    if (!isFiniteF32(dt) || !(dt >= 1e-9f)) {
        out.active = active;
        if (!active) {
            out.alphaA = 1.0f;
            out.alphaB = 1.0f;
        }
        out.remainingImpulseNs = withheldImpulse();
        return out;
    }

    if (!active) {
        out.alphaA   = 1.0f;
        out.alphaB   = 1.0f;
        out.localDtA = dt;
        out.localDtB = dt;
        return out;
    }

    const float durA = std::max(1e-5f, sanitizeF32(config.durationASec, 0.040f));
    const float durB = std::max(1e-5f, sanitizeF32(config.durationBSec, 0.065f));
    const float horizon = std::max(durA, durB);

    const float tMid  = elapsedSec + 0.5f * dt;
    const float tNext = elapsedSec + dt;
    elapsedSec = tNext;

    const float sA = clamp01(tMid / durA);
    const float sB = clamp01(tMid / durB);

    out.alphaA   = (tMid >= durA) ? 1.0f : evaluateTimeScaleCurve(sA, config.minTimeScaleA, config.holdFracA);
    out.alphaB   = (tMid >= durB) ? 1.0f : evaluateTimeScaleCurve(sB, config.minTimeScaleB, config.holdFracB);
    out.localDtA = dt * out.alphaA;
    out.localDtB = dt * out.alphaB;

    // Recipient damped high-frequency oscillation along contact normal (0-libm, smooth 0 at sB == 1)
    if (tNext < durB && vibAmplitudeM > 0.0f) {
        const float omegaV = kTwoPi * std::max(1.0f, sanitizeF32(config.vibFreqHz, 42.0f));
        const float zetaV  = std::max(0.0f, sanitizeF32(config.vibDampingRatio, 0.22f));
        const float env    = det_exp_f32(-zetaV * omegaV * tNext) * (1.0f - smootherstep(clamp01(tNext / durB)));
        const float disp   = vibAmplitudeM * env * ae::core::det_sin(omegaV * tNext);
        out.recipientVibOffsetM = contactNormal * disp;
    } else {
        out.recipientVibOffsetM = {0.0f, 0.0f, 0.0f};
    }

    // Exact telescoping momentum-conserving release kernel with final residual flush
    double dJx = 0.0, dJy = 0.0, dJz = 0.0;
    if (tNext >= durB) {
        // Final tick of release horizon: flush exact residual so sum(Delta_J) === J_total!
        dJx = totalImpulseX - releasedImpulseX;
        dJy = totalImpulseY - releasedImpulseY;
        dJz = totalImpulseZ - releasedImpulseZ;
        releasedImpulseX = totalImpulseX;
        releasedImpulseY = totalImpulseY;
        releasedImpulseZ = totalImpulseZ;
    } else {
        const double cNext = static_cast<double>(evaluateReleaseCdf(tNext / durB));
        const double targetX = totalImpulseX * cNext;
        const double targetY = totalImpulseY * cNext;
        const double targetZ = totalImpulseZ * cNext;
        dJx = targetX - releasedImpulseX;
        dJy = targetY - releasedImpulseY;
        dJz = targetZ - releasedImpulseZ;
        releasedImpulseX += dJx;
        releasedImpulseY += dJy;
        releasedImpulseZ += dJz;
    }

    out.releasedImpulseNs = {
        static_cast<float>(dJx),
        static_cast<float>(dJy),
        static_cast<float>(dJz)
    };
    const float invDt = 1.0f / dt;
    out.releaseForceN = sanitizeVec3(out.releasedImpulseNs * invDt);

    if (tNext >= horizon) {
        active           = false;
        out.active       = false;
        out.justFinished = true;
        out.remainingImpulseNs = {0.0f, 0.0f, 0.0f};
    } else {
        out.active             = true;
        out.justFinished       = false;
        out.remainingImpulseNs = withheldImpulse();
    }
    return out;
}

// =============================================================================
// 4. InertialCameraImpulse6D
// =============================================================================

void InertialCameraImpulse6D::reset() noexcept {
    linearPos  = {0.0f, 0.0f, 0.0f};
    linearVel  = {0.0f, 0.0f, 0.0f};
    angularPos = {0.0f, 0.0f, 0.0f};
    angularVel = {0.0f, 0.0f, 0.0f};
}

void InertialCameraImpulse6D::injectLocalImpulse(const Vec3& impulseLocalNs,
                                                 const Vec3& momentArmLocalM) noexcept {
    const Vec3 J = sanitizeVec3(impulseLocalNs);
    const Vec3 r = sanitizeVec3(momentArmLocalM);
    const float invM = 1.0f / std::max(1e-4f, sanitizeF32(config.linearMassKg, 10.0f));
    const float invI = 1.0f / std::max(1e-4f, sanitizeF32(config.angularInertiaKgM2, 3.5f));

    linearVel  += J * invM;
    angularVel += cross(r, J) * invI;
}

void InertialCameraImpulse6D::injectWorldImpulse(const Vec3& impulseWorldNs,
                                                 const Vec3& momentArmWorldM,
                                                 const Quat& cameraWorldRot) noexcept {
    const Quat invCam = sanitizeQuat(cameraWorldRot).conjugate();
    const Vec3 jLocal = invCam.rotate(sanitizeVec3(impulseWorldNs));
    const Vec3 rLocal = invCam.rotate(sanitizeVec3(momentArmWorldM));
    injectLocalImpulse(jLocal, rLocal);
}

void InertialCameraImpulse6D::stepAxisAsymmetric(float& q, float& v,
                                                 float omegaOut, float zetaOut,
                                                 float omegaRet, float zetaRet,
                                                 float maxAbsQ, float dt) noexcept {
    q = sanitizeF32(q);
    v = sanitizeF32(v);
    if (!isFiniteF32(dt) || dt <= 0.0f) return;
    if (detAbs(q) < 1e-8f && detAbs(v) < 1e-8f) {
        q = 0.0f;
        v = 0.0f;
        return;
    }

    const float qv = q * v;
    const bool outbound = (qv > 0.0f) || (detAbs(q) <= 1e-9f && detAbs(v) > 0.0f);
    if (outbound) {
        stepOutboundElastic(q, v, omegaOut, zetaOut, omegaRet, zetaRet, dt);
    } else {
        stepReturnDamped(q, v, omegaRet, zetaRet, dt);
    }

    const float lim = std::max(1e-5f, sanitizeF32(maxAbsQ, 0.35f));
    if (q > lim) {
        q = lim;
        if (v > 0.0f) v = 0.0f;
    } else if (q < -lim) {
        q = -lim;
        if (v < 0.0f) v = 0.0f;
    }

    if (detAbs(q) < 1e-7f && detAbs(v) < 1e-7f) {
        q = 0.0f;
        v = 0.0f;
    }
    q = detCanonicalZero(q);
    v = detCanonicalZero(v);
}

CameraImpulse6DOutput InertialCameraImpulse6D::step(float dt) noexcept {
    if (isFiniteF32(dt) && dt > 0.0f) {
        stepAxisAsymmetric(linearPos.x, linearVel.x,
                           config.linearOmegaOut, config.linearZetaOut,
                           config.linearOmegaReturn, config.linearZetaReturn,
                           config.maxLinearOffsetM, dt);
        stepAxisAsymmetric(linearPos.y, linearVel.y,
                           config.linearOmegaOut, config.linearZetaOut,
                           config.linearOmegaReturn, config.linearZetaReturn,
                           config.maxLinearOffsetM, dt);
        stepAxisAsymmetric(linearPos.z, linearVel.z,
                           config.linearOmegaOut, config.linearZetaOut,
                           config.linearOmegaReturn, config.linearZetaReturn,
                           config.maxLinearOffsetM, dt);

        stepAxisAsymmetric(angularPos.x, angularVel.x,
                           config.angularOmegaOut, config.angularZetaOut,
                           config.angularOmegaReturn, config.angularZetaReturn,
                           config.maxAngularOffsetRad, dt);
        stepAxisAsymmetric(angularPos.y, angularVel.y,
                           config.angularOmegaOut, config.angularZetaOut,
                           config.angularOmegaReturn, config.angularZetaReturn,
                           config.maxAngularOffsetRad, dt);
        stepAxisAsymmetric(angularPos.z, angularVel.z,
                           config.angularOmegaOut, config.angularZetaOut,
                           config.angularOmegaReturn, config.angularZetaReturn,
                           config.maxAngularOffsetRad, dt);
    }
    return currentOutput();
}

CameraImpulse6DOutput InertialCameraImpulse6D::currentOutput() const noexcept {
    CameraImpulse6DOutput out{};
    out.linearOffsetM    = linearPos;
    out.linearVelMps     = linearVel;
    out.angularOffsetRad = angularPos;
    out.angularVelRadSec = angularVel;
    out.rotationOffset   = so3Exp(angularPos);
    out.localDelta       = {linearPos, out.rotationOffset};
    return out;
}

// =============================================================================
// 5. ActiveRagdollImpedance
// =============================================================================

void ActiveRagdollImpedance::reset(uint32_t numJoints) noexcept {
    jointCount = std::min(numJoints, kMaxJoints);
    for (uint32_t i = 0u; i < kMaxJoints; ++i) {
        params[i] = JointImpedanceParams{};
        states[i] = JointImpedanceState{};
    }
}

void ActiveRagdollImpedance::initFromPose(const ae::motion::Pose64& bindPose) noexcept {
    const uint32_t n = std::min(bindPose.count, kMaxJoints);
    jointCount = n;
    for (uint32_t i = 0u; i < n; ++i) {
        states[i].orientation          = sanitizeQuat(bindPose.local[i].r);
        states[i].angularVelocity      = {0.0f, 0.0f, 0.0f};
        states[i].pendingAngImpulseNms = {0.0f, 0.0f, 0.0f};
    }
}

bool ActiveRagdollImpedance::configureJoint(uint32_t jointIdx, const JointImpedanceParams& p) noexcept {
    if (jointIdx >= kMaxJoints) return false;
    JointImpedanceParams clean = p;
    clean.kpNmPerRad       = std::max(0.0f, sanitizeF32(p.kpNmPerRad, 160.0f));
    clean.kdNmsPerRad      = std::max(0.0f, sanitizeF32(p.kdNmsPerRad, 18.0f));
    clean.inertiaKgM2      = std::max(1e-4f, sanitizeF32(p.inertiaKgM2, 0.25f));
    clean.maxTorqueNm      = sanitizeF32(p.maxTorqueNm, 1200.0f);
    clean.limitRestitution = clamp01(sanitizeF32(p.limitRestitution, 0.0f));
    params[jointIdx] = clean;
    if (jointIdx >= jointCount) jointCount = jointIdx + 1u;
    return true;
}

void ActiveRagdollImpedance::setMuscleTone(uint32_t jointIdx, float tone01) noexcept {
    if (jointIdx < kMaxJoints) {
        states[jointIdx].muscleTone01 = clamp01(sanitizeF32(tone01, 1.0f));
    }
}

void ActiveRagdollImpedance::setAllMuscleTone(float tone01) noexcept {
    const float g = clamp01(sanitizeF32(tone01, 1.0f));
    for (uint32_t i = 0u; i < kMaxJoints; ++i) {
        states[i].muscleTone01 = g;
    }
}

JointTorqueSample ActiveRagdollImpedance::computeJointTorque(const JointImpedanceParams& p,
                                                             const Quat& qTargetIn,
                                                             const Quat& qCurrentIn,
                                                             const Vec3& omegaCurrentIn,
                                                             float muscleTone01) noexcept {
    JointTorqueSample out{};
    const Quat qTgt = sanitizeQuat(qTargetIn);
    const Quat qCur = sanitizeQuat(qCurrentIn);
    const Vec3 wCur = sanitizeVec3(omegaCurrentIn);
    const float g   = clamp01(sanitizeF32(muscleTone01, 1.0f));
    const float kp  = std::max(0.0f, sanitizeF32(p.kpNmPerRad, 160.0f));
    const float kd  = std::max(0.0f, sanitizeF32(p.kdNmsPerRad, 18.0f));

    // q_err = q_target * q_current^-1  (shortest-path SO(3) tangent error)
    const Quat qErr = sanitizeQuat(qTgt * qCur.conjugate());
    const Vec3 errVec = so3Log(qErr);
    Vec3 tau = errVec * (g * kp) - wCur * kd;
    if (isFiniteF32(p.maxTorqueNm) && p.maxTorqueNm > 0.0f) {
        tau = clampVecLen(tau, p.maxTorqueNm);
    }

    out.torqueNm        = tau;
    out.errorRotVecRad  = errVec;
    out.angularErrorRad = ae::core::det_sqrt(lengthSq(errVec));
    out.finite          = isFiniteVec3(tau) && isFiniteVec3(errVec) && isFiniteF32(out.angularErrorRad);
    return out;
}

JointStepResult ActiveRagdollImpedance::stepSingleJoint(const JointImpedanceParams& p,
                                                        JointImpedanceState& state,
                                                        const Quat& qTargetIn,
                                                        const Vec3& externalTorqueNmIn,
                                                        float dt) noexcept {
    JointStepResult res{};
    state.orientation          = sanitizeQuat(state.orientation);
    state.angularVelocity      = sanitizeVec3(state.angularVelocity);
    state.muscleTone01         = clamp01(sanitizeF32(state.muscleTone01, 1.0f));
    state.pendingAngImpulseNms = sanitizeVec3(state.pendingAngImpulseNms);

    const Quat qTgt = sanitizeQuat(qTargetIn);
    const Vec3 extT = sanitizeVec3(externalTorqueNmIn);

    const JointTorqueSample pdSample = computeJointTorque(p, qTgt, state.orientation,
                                                          state.angularVelocity, state.muscleTone01);
    res.pdTorqueNm = pdSample.torqueNm;

    if (!isFiniteF32(dt) || dt <= 0.0f) {
        if (p.limit.enabled) {
            const SwingTwistClampResult cr = clampSwingTwist(state.orientation, p.limit);
            state.orientation          = cr.clampedQuat;
            res.limitExcessBeforeRad   = cr.excessAngleRad;
            res.wasClamped             = cr.wasClamped;
            res.limitExcessAfterRad    = clampSwingTwist(state.orientation, p.limit).excessAngleRad;
        }
        res.orientation     = state.orientation;
        res.angularVelocity = state.angularVelocity;
        res.finite          = isFiniteQuat(res.orientation) && isFiniteVec3(res.angularVelocity);
        return res;
    }

    const float inertia = std::max(1e-4f, sanitizeF32(p.inertiaKgM2, 0.25f));
    const float kpEff   = state.muscleTone01 * std::max(0.0f, sanitizeF32(p.kpNmPerRad, 160.0f));
    const float kd      = std::max(0.0f, sanitizeF32(p.kdNmsPerRad, 18.0f));

    // Apply queued external angular impulse first (L / I)
    Vec3 omega = state.angularVelocity + state.pendingAngImpulseNms * (1.0f / inertia);
    state.pendingAngImpulseNms = {0.0f, 0.0f, 0.0f};

    // Unconditionally stable backward-Euler linearized SO(3) PD velocity update:
    //   I * (w_next - w) / dt = g*Kp*(e - dt*w_next) - Kd*w_next + extT
    // => (1 + (Kd*dt + g*Kp*dt^2)/I) * w_next = w + (g*Kp*e + extT)*(dt/I)
    Vec3 driveTorque = pdSample.errorRotVecRad * kpEff;
    if (isFiniteF32(p.maxTorqueNm) && p.maxTorqueNm > 0.0f) {
        driveTorque = clampVecLen(driveTorque, p.maxTorqueNm);
    }
    const float denom = 1.0f + (kd * dt + kpEff * dt * dt) / inertia;
    Vec3 omegaNext = (omega + (driveTorque + extT) * (dt / inertia)) * (1.0f / denom);
    if (!isFiniteVec3(omegaNext)) {
        omegaNext = {0.0f, 0.0f, 0.0f};
    }

    // Integrate orientation on SO(3)
    Quat qNext = sanitizeQuat(so3Exp(omegaNext * dt) * state.orientation);

    // Direct sharing of kinematics.hpp 3-axis asymmetric clampSwingTwist
    if (p.limit.enabled) {
        const SwingTwistClampResult cr = clampSwingTwist(qNext, p.limit);
        res.limitExcessBeforeRad = cr.excessAngleRad;
        res.wasClamped           = cr.wasClamped;
        if (cr.wasClamped) {
            const Quat qClamped = sanitizeQuat(cr.clampedQuat);
            // Project out the violating velocity component along the constraint normal
            const Vec3 violAxis = so3Log(sanitizeQuat(qNext * qClamped.conjugate()));
            const float violLen = ae::core::det_sqrt(lengthSq(violAxis));
            if (violLen > 1e-6f) {
                const Vec3 nViol = violAxis * (1.0f / violLen);
                const float vn = dot(omegaNext, nViol);
                if (vn > 0.0f) {
                    const float eLim = clamp01(sanitizeF32(p.limitRestitution, 0.0f));
                    omegaNext -= nViol * ((1.0f + eLim) * vn);
                }
            }
            qNext = qClamped;
        }
        res.limitExcessAfterRad = clampSwingTwist(qNext, p.limit).excessAngleRad;
    }

    state.orientation     = qNext;
    state.angularVelocity = omegaNext;

    res.orientation     = qNext;
    res.angularVelocity = omegaNext;
    res.finite          = isFiniteQuat(qNext) && isFiniteVec3(omegaNext) && isFiniteVec3(res.pdTorqueNm);
    return res;
}

void ActiveRagdollImpedance::injectLocalAngularImpulse(uint32_t jointIdx, const Vec3& angImpulseNms) noexcept {
    if (jointIdx < kMaxJoints) {
        states[jointIdx].pendingAngImpulseNms += sanitizeVec3(angImpulseNms);
    }
}

void ActiveRagdollImpedance::applyWorldContactImpulse(const ae::motion::RigTopology64& rig,
                                                      const ae::motion::WorldPose64& worldPose,
                                                      int16_t hitBoneIdx,
                                                      const Vec3& contactPointWorld,
                                                      const Vec3& impulseWorldNs,
                                                      float ancestorDecay) noexcept {
    if (!rig.valid() || hitBoneIdx < 0 || static_cast<uint32_t>(hitBoneIdx) >= rig.count) return;
    const Vec3 cPt   = sanitizeVec3(contactPointWorld);
    const Vec3 impW  = sanitizeVec3(impulseWorldNs);
    const float dec  = clampf(sanitizeF32(ancestorDecay, 0.65f), 0.0f, 1.0f);

    float weight = 1.0f;
    int16_t cur  = hitBoneIdx;
    for (uint32_t hop = 0u; cur >= 0 && static_cast<uint32_t>(cur) < rig.count && hop < kMaxJoints; ++hop) {
        const uint32_t idx = static_cast<uint32_t>(cur);
        const Vec3 rWorld  = cPt - worldPose.pos[idx];
        const Vec3 lWorld  = cross(rWorld, impW) * weight;

        // Transform world angular impulse into parent/local joint frame
        const int16_t par = rig.parent[idx];
        const Quat frameRot = (par >= 0 && static_cast<uint32_t>(par) < rig.count)
                                  ? sanitizeQuat(worldPose.rot[static_cast<uint32_t>(par)])
                                  : Quat::identity();
        const Vec3 lLocal = frameRot.conjugate().rotate(lWorld);
        states[idx].pendingAngImpulseNms += lLocal;

        weight *= dec;
        if (weight < 1e-4f) break;
        cur = par;
    }
}

uint32_t ActiveRagdollImpedance::stepPose(const ae::motion::Pose64& targetLocalPose,
                                          float dt,
                                          ae::motion::Pose64& outLocalPose,
                                          float* outMaxLimitExcessRad) noexcept {
    const uint32_t n = std::min({jointCount, targetLocalPose.count, kMaxJoints});
    outLocalPose.count = targetLocalPose.count;
    uint32_t nonFiniteCount = 0u;
    float maxExcess = 0.0f;

    for (uint32_t i = 0u; i < targetLocalPose.count && i < kMaxJoints; ++i) {
        outLocalPose.local[i] = targetLocalPose.local[i];
    }

    for (uint32_t i = 0u; i < n; ++i) {
        const JointStepResult r = stepSingleJoint(params[i], states[i],
                                                  targetLocalPose.local[i].r,
                                                  {0.0f, 0.0f, 0.0f}, dt);
        outLocalPose.local[i].r = r.orientation;
        if (!r.finite) ++nonFiniteCount;
        if (r.limitExcessAfterRad > maxExcess) maxExcess = r.limitExcessAfterRad;
    }

    if (outMaxLimitExcessRad) *outMaxLimitExcessRad = maxExcess;
    return nonFiniteCount;
}

// =============================================================================
// 6. Genre-Neutral Sampled Clip, Feature Matcher & XPBD Surface Sheet
// =============================================================================

bool KineticClipBase::trySample(float timeSec, Pose& outPose, Vec3& outRootDelta, float& outYawDelta,
                                bool& outLockL, bool& outLockR, float dt) const noexcept {
    outRootDelta = {0.0f, 0.0f, 0.0f};
    outYawDelta  = 0.0f;
    outLockL     = false;
    outLockR     = false;
    if (!isValid() || !isFiniteF32(timeSec) || !isFiniteF32(dt)) return false;

    const float dur = duration();
    if (frames.size() == 1u || dur <= 1e-6f) {
        outPose  = frames[0];
        outLockL = (footLockL[0] != 0u);
        outLockR = (footLockR[0] != 0u);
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
        outPose.local[i] = BoneTRS::blend(frames[static_cast<size_t>(a)].local[i],
                                          frames[static_cast<size_t>(b)].local[i], k);
    }

    auto sampleRP = [&](float ts) noexcept -> Vec3 {
        const float ff = ts * static_cast<float>(fps);
        const int i0 = std::clamp(static_cast<int>(ff), 0, static_cast<int>(rootPos.size()) - 1);
        const int i1 = std::min(i0 + 1, static_cast<int>(rootPos.size()) - 1);
        return lerp(rootPos[static_cast<size_t>(i0)], rootPos[static_cast<size_t>(i1)],
                    std::clamp(ff - static_cast<float>(i0), 0.0f, 1.0f));
    };
    auto sampleRY = [&](float ts) noexcept -> float {
        const float ff = ts * static_cast<float>(fps);
        const int i0 = std::clamp(static_cast<int>(ff), 0, static_cast<int>(rootYaw.size()) - 1);
        const int i1 = std::min(i0 + 1, static_cast<int>(rootYaw.size()) - 1);
        return lerpf(rootYaw[static_cast<size_t>(i0)], rootYaw[static_cast<size_t>(i1)],
                     std::clamp(ff - static_cast<float>(i0), 0.0f, 1.0f));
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
    outLockL = (footLockL[static_cast<size_t>(a)] != 0u);
    outLockR = (footLockR[static_cast<size_t>(a)] != 0u);
    return true;
}

void PoseFeatureMatcher::buildFromClips(const Skeleton26& skel,
                                        const std::vector<const KineticClipBase*>& clips) {
    db.clear();
    WorldPose wp{}, wpNext{};
    for (int ci = 0; ci < static_cast<int>(clips.size()); ++ci) {
        const KineticClipBase& c = *clips[static_cast<size_t>(ci)];
        if (!c.isValid()) continue;
        const int n = static_cast<int>(c.frames.size());
        const float dt = 1.0f / static_cast<float>(c.fps);
        for (int fi = 0; fi < n; ++fi) {
            skel.computeFK(c.frames[static_cast<size_t>(fi)], wp, false);
            const int fiN = c.looping ? ((fi + 1) % n) : std::min(fi + 1, n - 1);
            skel.computeFK(c.frames[static_cast<size_t>(fiN)], wpNext, false);
            auto fut = [&](float dtSec) noexcept -> std::pair<Vec3, float> {
                const int idx = fi + static_cast<int>(dtSec * static_cast<float>(c.fps));
                const Vec3 p = c.rootPos[static_cast<size_t>(std::min(idx, n - 1))];
                const float y = c.rootYaw[static_cast<size_t>(std::min(idx, n - 1))];
                const Vec3 d = p - c.rootPos[static_cast<size_t>(fi)];
                float sy = 0.0f, cy = 1.0f;
                ae::core::det_sincos(-c.rootYaw[static_cast<size_t>(fi)], sy, cy);
                return {{d.x * cy - d.z * sy, d.y, d.x * sy + d.z * cy},
                        y - c.rootYaw[static_cast<size_t>(fi)]};
            };
            const auto [p20, y20] = fut(0.20f);
            const auto [p40, y40] = fut(0.40f);
            const auto [p60, y60] = fut(0.60f);
            (void)y20;
            (void)y60;
            const Vec3 fL = wp.pos[B_FOOT_L] - wp.pos[B_ROOT];
            const Vec3 fR = wp.pos[B_FOOT_R] - wp.pos[B_ROOT];
            const Vec3 hv = (wpNext.pos[B_HIPS] - wp.pos[B_HIPS]) / dt;
            float sy40 = 0.0f, cy40 = 1.0f;
            ae::core::det_sincos(y40, sy40, cy40);
            Entry e{};
            e.clipIndex  = ci;
            e.frameIndex = fi;
            e.feat.f = {p20.x, p20.z, p40.x, p40.z, p60.x, p60.z,
                        sy40, cy40, y40,
                        fL.x, fL.y, fL.z, fR.x, fR.y, fR.z, hv.x, hv.y, hv.z};
            db.push_back(e);
        }
    }
    mean.fill(0.0f);
    for (const auto& e : db) {
        for (int k = 0; k < FeatureVector18::kDim; ++k) mean[static_cast<size_t>(k)] += e.feat.f[static_cast<size_t>(k)];
    }
    const float invN = 1.0f / static_cast<float>(std::max<size_t>(1u, db.size()));
    for (int k = 0; k < FeatureVector18::kDim; ++k) mean[static_cast<size_t>(k)] *= invN;
    std::array<float, FeatureVector18::kDim> var{};
    var.fill(0.0f);
    for (const auto& e : db) {
        for (int k = 0; k < FeatureVector18::kDim; ++k) {
            const float d = e.feat.f[static_cast<size_t>(k)] - mean[static_cast<size_t>(k)];
            var[static_cast<size_t>(k)] += d * d;
        }
    }
    for (int k = 0; k < FeatureVector18::kDim; ++k) {
        const float sd = ae::core::det_sqrt(var[static_cast<size_t>(k)] * invN);
        invStd[static_cast<size_t>(k)] = (sd > 1e-4f) ? (1.0f / sd) : 1.0f;
    }
    for (auto& e : db) {
        for (int k = 0; k < FeatureVector18::kDim; ++k) {
            e.feat.f[static_cast<size_t>(k)] =
                (e.feat.f[static_cast<size_t>(k)] - mean[static_cast<size_t>(k)]) *
                invStd[static_cast<size_t>(k)] * weights[static_cast<size_t>(k)];
        }
    }
}

PoseFeatureMatcher::MatchResult PoseFeatureMatcher::query(const FeatureVector18& raw,
                                                          int curClip, int curFrame,
                                                          float hyst) const noexcept {
    std::array<float, FeatureVector18::kDim> q{};
    for (int k = 0; k < FeatureVector18::kDim; ++k) {
        q[static_cast<size_t>(k)] =
            (raw.f[static_cast<size_t>(k)] - mean[static_cast<size_t>(k)]) *
            invStd[static_cast<size_t>(k)] * weights[static_cast<size_t>(k)];
    }
    MatchResult best{};
    best.bestCost = std::numeric_limits<float>::max();
    for (const auto& e : db) {
        float cost = 0.0f;
        for (int k = 0; k < FeatureVector18::kDim; ++k) {
            const float d = e.feat.f[static_cast<size_t>(k)] - q[static_cast<size_t>(k)];
            cost += d * d;
        }
        const int df = e.frameIndex - curFrame;
        if (e.clipIndex == curClip && df >= -3 && df <= 3) {
            cost = std::max(0.0f, cost - hyst);
        }
        if (cost < best.bestCost) {
            best.bestCost   = cost;
            best.clipIndex  = e.clipIndex;
            best.frameIndex = e.frameIndex;
        }
    }
    return best;
}

XPBDSurfaceSheet::XPBDSurfaceSheet() {
    for (int r = 0; r < kRows; ++r) {
        for (int c = 0; c < kCols; ++c) {
            invMass[static_cast<size_t>(r * kCols + c)] = (r == 0) ? 0.0f : 1.0f;
        }
    }
    for (int r = 0; r < kRows; ++r) {
        for (int c = 0; c < kCols; ++c) {
            const int i = r * kCols + c;
            if (c + 1 < kCols) constraints.push_back({i, i + 1, 0.115f, 0.0001f});
            if (r + 1 < kRows) constraints.push_back({i, i + kCols, 0.145f, 0.0f});
            if (r + 1 < kRows && c + 1 < kCols) {
                constraints.push_back({i, i + kCols + 1, 0.185f, 0.001f});
                constraints.push_back({i + 1, i + kCols, 0.185f, 0.001f});
            }
        }
    }
}

Vec3 XPBDSurfaceSheet::computePinWorld(const WorldPose& wp, int col) noexcept {
    const float u = (static_cast<float>(col) / static_cast<float>(kCols - 1)) - 0.5f;
    const Vec3 localOff{u * 0.44f, 0.02f, -0.05f - 0.04f * (1.0f - 4.0f * u * u)};
    return wp.pos[B_CAPE_ROOT] + wp.rot[B_CHEST].rotate(localOff);
}

void XPBDSurfaceSheet::reset(const WorldPose& wp) noexcept {
    const Vec3 backDir = normalize(wp.rot[B_CHEST].rotate({0.0f, 0.0f, -1.0f}));
    for (int r = 0; r < kRows; ++r) {
        for (int c = 0; c < kCols; ++c) {
            const size_t i = static_cast<size_t>(r * kCols + c);
            pos[i] = computePinWorld(wp, c) +
                     Vec3{0.0f, -static_cast<float>(r) * 0.145f, 0.0f} +
                     backDir * (static_cast<float>(r) * 0.03f);
            prevPos[i] = pos[i];
            vel[i]     = {0.0f, 0.0f, 0.0f};
        }
    }
    lastPenetrationCount = 0;
}

void XPBDSurfaceSheet::buildCapsules(const WorldPose& wp, std::array<CollisionCapsule, 10>& caps) noexcept {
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

void XPBDSurfaceSheet::step(const WorldPose& wp, float dt, float simTime, float floorY) noexcept {
    // Reject non-finite, non-positive, or subnormal dt BEFORE mutating state or dividing by sdt.
    if (!isFiniteF32(dt) || !(dt >= 1e-6f)) {
        return;
    }
    // Clamp per-step dt so explicit drag/wind velocity updates never explode on large dt spikes.
    const float safeDt = clampf(dt, 1e-6f, 0.1f);
    const float safeSimTime = isFiniteF32(simTime) ? simTime : 0.0f;
    const float safeFloorY  = isFiniteF32(floorY) ? floorY : -1e6f;

    constexpr int kSubsteps = 4;
    const float sdt = safeDt / static_cast<float>(kSubsteps);
    std::array<CollisionCapsule, 10> caps{};
    buildCapsules(wp, caps);
    const Vec3 backDir = normalize(sanitizeQuat(wp.rot[B_CHEST]).rotate({0.0f, 0.0f, -1.0f}));
    const Vec3 wind = backDir * (3.2f + 1.4f * ae::core::det_sin(safeSimTime * 3.1f)) +
                      Vec3{0.9f * ae::core::det_cos(safeSimTime * 2.3f), 0.35f,
                           0.5f * ae::core::det_sin(safeSimTime * 1.7f)};

    for (int s = 0; s < kSubsteps; ++s) {
        for (int c = 0; c < kCols; ++c) {
            const size_t ci = static_cast<size_t>(c);
            pos[ci]     = sanitizeVec3(computePinWorld(wp, c));
            prevPos[ci] = pos[ci];
            vel[ci]     = {0.0f, 0.0f, 0.0f};
        }
        for (int i = kCols; i < kParticles; ++i) {
            const size_t idx = static_cast<size_t>(i);
            prevPos[idx] = pos[idx];
            const Vec3 acc = Vec3{0.0f, -9.81f, 0.0f} + (wind - vel[idx]) * 2.8f;
            vel[idx] = sanitizeVec3((vel[idx] + acc * sdt) * 0.992f);
            pos[idx] = sanitizeVec3(pos[idx] + vel[idx] * sdt, prevPos[idx]);
        }
        for (int iter = 0; iter < 3; ++iter) {
            for (const auto& c : constraints) {
                const size_t ii = static_cast<size_t>(c.i);
                const size_t jj = static_cast<size_t>(c.j);
                const float wSum = invMass[ii] + invMass[jj];
                if (wSum <= 0.0f) continue;
                const Vec3 d = pos[ii] - pos[jj];
                const float l = ae::core::det_sqrt(lengthSq(d));
                if (l < 1e-7f) continue;
                const float lambda = -(l - c.restLen) / (wSum + c.compliance / (sdt * sdt));
                const Vec3 corr = (d / l) * lambda;
                pos[ii] += corr * invMass[ii];
                pos[jj] -= corr * invMass[jj];
            }
            for (int i = kCols; i < kParticles; ++i) {
                const size_t idx = static_cast<size_t>(i);
                for (int pass = 0; pass < 3; ++pass) {
                    for (const auto& c : caps) {
                        const Vec3 ab = c.b - c.a;
                        const float abSq = lengthSq(ab);
                        const float t = (abSq > 1e-8f) ? std::clamp(dot(pos[idx] - c.a, ab) / abSq, 0.0f, 1.0f) : 0.0f;
                        const Vec3 closest = c.a + ab * t;
                        const Vec3 diff = pos[idx] - closest;
                        const float d = ae::core::det_sqrt(lengthSq(diff));
                        const float minR = c.radius + 0.016f;
                        if (d < minR) {
                            const Vec3 n = (d > 1e-6f) ? (diff / d) : Vec3{0.0f, 0.0f, -1.0f};
                            pos[idx] = closest + n * minR;
                        }
                    }
                }
                if (pos[idx].y < safeFloorY + 0.03f) pos[idx].y = safeFloorY + 0.03f;
            }
        }
        for (int i = kCols; i < kParticles; ++i) {
            const size_t idx = static_cast<size_t>(i);
            vel[idx] = sanitizeVec3((pos[idx] - prevPos[idx]) / sdt);
        }
    }

    maxStretchErrMm = 0.0f;
    for (const auto& c : constraints) {
        if (c.compliance <= 1e-6f) {
            const float l = ae::core::det_sqrt(lengthSq(pos[static_cast<size_t>(c.i)] - pos[static_cast<size_t>(c.j)]));
            maxStretchErrMm = std::max(maxStretchErrMm, detAbs(l - c.restLen) * 1000.0f);
        }
    }
    int hits = 0;
    for (int i = kCols; i < kParticles; ++i) {
        const size_t idx = static_cast<size_t>(i);
        for (const auto& c : caps) {
            const Vec3 ab = c.b - c.a;
            const float abSq = lengthSq(ab);
            const float t = (abSq > 1e-8f) ? std::clamp(dot(pos[idx] - c.a, ab) / abSq, 0.0f, 1.0f) : 0.0f;
            if (ae::core::det_sqrt(lengthSq(pos[idx] - (c.a + ab * t))) < c.radius - 0.001f) {
                ++hits;
                break;
            }
        }
    }
    lastPenetrationCount = hits;
}

} // namespace ae::anim::viscera
