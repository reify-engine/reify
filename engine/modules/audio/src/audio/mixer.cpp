#include "ae/audio/mixer.hpp"

#include <algorithm>
#include <cmath>
#include <cstring>

namespace ae::audio {

const char* scheduleStatusName(ScheduleStatus s) {
    switch (s) {
        case ScheduleStatus::Ok:                    return "ok";
        case ScheduleStatus::RejectedPastTimestamp: return "rejected_past_timestamp";
        case ScheduleStatus::RejectedQueueFull:     return "rejected_queue_full";
        case ScheduleStatus::RejectedTooLong:       return "rejected_too_long";
        case ScheduleStatus::RejectedEmpty:         return "rejected_empty";
        case ScheduleStatus::RejectedNonFinite:     return "rejected_non_finite";
    }
    return "unknown";
}

// --- ActiveBufferVoice: Exact Sample-Accurate Block-Streaming 3D HRTF Voice ---

void RealtimeMixer::ActiveBufferVoice::updateSpatial(const Vec3& pos,
                                                     const ListenerState& listener,
                                                     float cullRadius,
                                                     bool snap) noexcept {
    worldPos = pos;
    if (!isSpatial) {
        rawDistance = 0.0f;
        distanceAtten = 1.0f;
        delayL = 0;
        delayR = 0;
        maxDelay = 0;
        targetDelayL = 0.0f;
        targetDelayR = 0.0f;
        float panL = 0.70710678f;
        float panR = 0.70710678f;
        evalPanLaw(spatialParams.panLaw, stereoPan, panL, panR);
        targetGainL = (eventGain > 0.0f) ? panL : 0.0f;
        targetGainR = (eventGain > 0.0f) ? panR : 0.0f;
        targetAlphaL = 0.0f;
        targetAlphaR = 0.0f;
        targetReverbSend = baseReverbSend;
        if (snap) {
            rearHemisphere = false;
            pinna.fromDouble(Biquad::peaking(kSampleRate, 8400.0, 3.0, 0.0));
            pinna.reset();
            gainL = targetGainL;
            gainR = targetGainR;
            alphaL = 0.0f;
            alphaR = 0.0f;
            reverbSend = targetReverbSend;
            curDelayL = 0.0f;
            curDelayR = 0.0f;
            smGainL.snap(targetGainL);
            smGainR.snap(targetGainR);
            smAlphaL.snap(0.0f);
            smAlphaR.snap(0.0f);
            smReverbSend.snap(targetReverbSend);
            smDelayL.snap(0.0f);
            smDelayR.snap(0.0f);
        } else {
            smGainL.setTarget(targetGainL);
            smGainR.setTarget(targetGainR);
            smAlphaL.setTarget(0.0f);
            smAlphaR.setTarget(0.0f);
            smReverbSend.setTarget(targetReverbSend);
            smDelayL.setTarget(0.0f);
            smDelayR.setTarget(0.0f);
            liveControlled = true;
        }
        return;
    }

    Vec3 rel = pos - listener.pos;
    rawDistance = length3(rel);
    float dist = std::max(0.75f, rawDistance);
    float distAtten = evalDistanceLaw(spatialParams.distanceLaw, rawDistance,
                                      spatialParams.refDistance, spatialParams.maxDistance,
                                      spatialParams.rolloff);
    distanceAtten = distAtten;
    float invD = 1.0f / dist;
    float xRight = clampf(dot3(rel, listener.right) * invD, -1.0f, 1.0f);
    float zFwd = clampf(dot3(rel, listener.fwd) * invD, -1.0f, 1.0f);
    float az = detAsinF(xRight);

    // Woodworth-Schlosberg ITD: closer ear has exact 0-sample delay -> exact arrival at startSample!
    float itdSec = (0.0875f / 343.0f) * (std::abs(az) + std::abs(detSinF(az)));
    int itdSamps = static_cast<int>(clampf(static_cast<float>(detRoundI64(itdSec * kSampleRate)), 0.0f, 30.0f));
    int nextDelayL = (az >= 0.0f) ? itdSamps : 0;
    int nextDelayR = (az < 0.0f)  ? itdSamps : 0;
    delayL = nextDelayL;
    delayR = nextDelayR;
    maxDelay = std::max(delayL, delayR);
    targetDelayL = static_cast<float>(nextDelayL);
    targetDelayR = static_cast<float>(nextDelayR);

    float panL = 0.70710678f;
    float panR = 0.70710678f;
    evalPanLaw(spatialParams.panLaw, xRight, panL, panR);
    float rearTint = (zFwd < 0.0f) ? (1.0f + 0.16f * zFwd) : 1.0f;
    const bool culled = (cullRadius > 0.0f && rawDistance > cullRadius);
    float nextGainL = 0.0f;
    float nextGainR = 0.0f;
    if (eventGain > 0.0f && !culled) {
        nextGainL = panL * distAtten * rearTint;
        nextGainR = panR * distAtten * rearTint;
    }
    targetGainL = nextGainL;
    targetGainR = nextGainR;

    const float airAlpha = (spatialParams.distanceLaw == DistanceLaw::None)
        ? 0.0f
        : clampf(0.03f * dist, 0.0f, 0.55f);
    targetAlphaL = clampf(((xRight > 0.0f) ? 0.45f * std::abs(xRight) : 0.0f) + airAlpha, 0.0f, 0.78f);
    targetAlphaR = clampf(((xRight < 0.0f) ? 0.45f * std::abs(xRight) : 0.0f) + airAlpha, 0.0f, 0.78f);

    // Distance-aware room acoustics wet send on live position updates unless explicitly overridden or DistanceLaw::None.
    if (snap || explicitReverbSend || spatialParams.distanceLaw == DistanceLaw::None) {
        targetReverbSend = baseReverbSend;
    } else {
        targetReverbSend = clampf(baseReverbSend * (0.75f + 0.08f * dist), 0.0f, 2.0f);
    }

    const bool nextRear = (zFwd < 0.0f);
    if (snap || nextRear != rearHemisphere) {
        rearHemisphere = nextRear;
        pinna.fromDouble(Biquad::peaking(kSampleRate, (nextRear ? 6200.0 : 8400.0), 3.0, (nextRear ? -4.5 : 1.5)));
        if (snap) {
            pinna.reset();
        }
    }

    if (snap) {
        gainL = targetGainL;
        gainR = targetGainR;
        alphaL = targetAlphaL;
        alphaR = targetAlphaR;
        reverbSend = targetReverbSend;
        curDelayL = targetDelayL;
        curDelayR = targetDelayR;
        smGainL.snap(targetGainL);
        smGainR.snap(targetGainR);
        smAlphaL.snap(targetAlphaL);
        smAlphaR.snap(targetAlphaR);
        smReverbSend.snap(targetReverbSend);
        smDelayL.snap(targetDelayL);
        smDelayR.snap(targetDelayR);
    } else {
        smGainL.setTarget(targetGainL);
        smGainR.setTarget(targetGainR);
        smAlphaL.setTarget(targetAlphaL);
        smAlphaR.setTarget(targetAlphaR);
        smReverbSend.setTarget(targetReverbSend);
        smDelayL.setTarget(targetDelayL);
        smDelayR.setTarget(targetDelayR);
        liveControlled = true;
    }
}

void RealtimeMixer::ActiveBufferVoice::setUserGain(float g, bool snap) noexcept {
    float clamped = clampf(g, 0.0f, 8.0f);
    targetUserGain = clamped;
    if (snap) {
        curUserGain = clamped;
        smUserGain.snap(clamped);
    } else {
        smUserGain.setTarget(clamped);
        liveControlled = true;
    }
}

void RealtimeMixer::ActiveBufferVoice::setPitch(float p, bool snap) noexcept {
    float clamped = clampf(p, 0.25f, 4.0f);
    targetPitch = clamped;
    if (snap) {
        curPitch = clamped;
        smPitch.snap(clamped);
    } else {
        smPitch.setTarget(clamped);
        liveControlled = true;
    }
}

void RealtimeMixer::ActiveBufferVoice::setLpf(float cutoffHz, bool snap) noexcept {
    const float fc = clampf(cutoffHz, 40.0f, 20000.0f);
    const bool bypass = (fc >= CytomicLpf::kBypassCutoffHz);
    const float g = computeLpfTanG(bypass ? CytomicLpf::kBypassCutoffHz : fc);
    const float mix = bypass ? 0.0f : 1.0f;
    if (snap) {
        smLpfG.snap(g);
        smLpfMix.snap(mix);
        if (bypass) lpf.reset();
    } else {
        smLpfG.setTarget(g);
        smLpfMix.setTarget(mix);
        liveControlled = true;
    }
}

void RealtimeMixer::ActiveBufferVoice::setReverbSend(float send, bool snap) noexcept {
    const float clamped = clampf(send, 0.0f, 2.0f);
    baseReverbSend = clamped;
    explicitReverbSend = true;
    targetReverbSend = clamped;
    if (snap) {
        reverbSend = clamped;
        smReverbSend.snap(clamped);
    } else {
        smReverbSend.setTarget(clamped);
        liveControlled = true;
    }
}

void RealtimeMixer::ActiveBufferVoice::setSpatialParams(const VoiceSpatialParams& sp,
                                                        const ListenerState& listener,
                                                        float cullRadius, bool snap) noexcept {
    spatialParams = sp;
    updateSpatial(worldPos, listener, cullRadius, snap);
}

void RealtimeMixer::ActiveBufferVoice::setSmoothingTimeMs(float ms) noexcept {
    smoothAlpha = computeSmoothAlpha(ms);
}

void RealtimeMixer::ActiveBufferVoice::requestStop(float fadeOutSec) noexcept {
    float sec = clampf(fadeOutSec, 0.0f, 10.0f);
    int samples = static_cast<int>(detRoundI64(static_cast<double>(sec) * static_cast<double>(kSampleRate)));
    if (samples <= 0) {
        active = false;
        stopping = false;
        fadeEnv = 0.0f;
        return;
    }
    stopping = true;
    fadeOutTotal = samples;
    fadeOutRemaining = samples;
    fadeStartEnv = fadeEnv;
    liveControlled = true;
}

void RealtimeMixer::ActiveBufferVoice::start(const PendingBufferEvent& ev, const ListenerState& listener,
                                             float cullRadius, const VoiceSpatialParams& defaultSpatial,
                                             float defaultSmoothMs) {
    active = true;
    causeEventId = ev.causeEventId;
    sourceTick = ev.sourceTick;
    cueId = ev.cueId;
    busId = ev.busId;
    flags = ev.flags;
    isSpatial = ev.isSpatial;
    stereoPan = ev.pan;
    eventGain = ev.eventGain;
    monoData = ev.monoData;
    monoSize = ev.monoSize;
    readPos = 0;
    readPosF = 0.0;
    bufferSlot = ev.bufferSlot;
    bufferGen = ev.bufferGen;
    spatialParams = defaultSpatial;
    smoothAlpha = computeSmoothAlpha(defaultSmoothMs);
    baseReverbSend = ev.reverbSend;
    explicitReverbSend = false;
    reverbSend = ev.reverbSend;
    targetReverbSend = ev.reverbSend;
    curUserGain = (ev.eventGain > 0.0f) ? clampf(ev.eventGain, 0.0f, 8.0f) : 0.0f;
    targetUserGain = curUserGain;
    smUserGain.snap(curUserGain);
    curPitch = clampf(ev.pitch, 0.25f, 4.0f);
    targetPitch = curPitch;
    smPitch.snap(curPitch);
    lpf.reset();
    smLpfG.snap(computeLpfTanG(CytomicLpf::kBypassCutoffHz));
    smLpfMix.snap(0.0f);
    loop = false;
    loopStart = 0u;
    loopEnd = monoSize;
    stopping = false;
    fadeOutRemaining = 0;
    fadeOutTotal = 0;
    fadeStartEnv = 1.0f;
    fadeEnv = 1.0f;
    liveControlled = false;
    tracePending = false;
    traceEmittedAudible = false;
    traceEmittedSilence = false;
    maxObservedPostGainPeak = 0.0f;
    maxObservedRawPeak = 0.0f;
    traceScheduledSample = ev.startSample;
    stL = 0.0f;
    stR = 0.0f;

    updateSpatial(ev.worldPos, listener, cullRadius, /*snap=*/true);

    for (int i = 0; i < kItdBuf; ++i) {
        itdRingL[i] = 0.0f;
        itdRingR[i] = 0.0f;
    }
    itdWrite = 0;
}

void RealtimeMixer::ActiveBufferVoice::startLive(const float* data, size_t size,
                                                 int32_t slotIdx, uint32_t slotGen,
                                                 const VoiceStartParams& params,
                                                 const ListenerState& listener,
                                                 float cullRadius,
                                                 const VoiceSpatialParams& defaultSpatial) {
    active = true;
    causeEventId = params.causeEventId;
    sourceTick = params.sourceTick;
    cueId = params.cueId;
    busId = kAudioBusSfx;
    flags = 0u;
    isSpatial = true;
    stereoPan = 0.0f;
    eventGain = 1.0f;
    monoData = data;
    monoSize = size;
    loop = params.loop;
    const size_t lEnd = (params.loopEnd == 0u) ? size : params.loopEnd;
    loopStart = params.loopStart;
    loopEnd = lEnd;

    size_t initPos = 0u;
    if (size > 0u) {
        if (params.loop) {
            initPos = params.startOffset % size;
        } else {
            initPos = (params.startOffset < size) ? params.startOffset : size;
        }
    }
    readPos = initPos;
    readPosF = static_cast<double>(initPos);

    bufferSlot = slotIdx;
    bufferGen = slotGen;
    if (params.useMixerSpatialDefaults) {
        spatialParams = defaultSpatial;
    } else {
        spatialParams.panLaw      = params.panLaw;
        spatialParams.distanceLaw = params.distanceLaw;
        spatialParams.refDistance = (params.refDistance > 0.01f) ? params.refDistance : 0.01f;
        spatialParams.maxDistance = (params.maxDistance > spatialParams.refDistance + 0.01f)
            ? params.maxDistance
            : (spatialParams.refDistance + 0.01f);
        spatialParams.rolloff     = (params.rolloff >= 0.0f) ? params.rolloff : 0.0f;
    }
    smoothAlpha = computeSmoothAlpha(params.smoothingTimeMs);
    baseReverbSend = clampf(params.reverbSend, 0.0f, 2.0f);
    explicitReverbSend = false;
    reverbSend = baseReverbSend;
    targetReverbSend = baseReverbSend;
    curUserGain = clampf(params.gain, 0.0f, 8.0f);
    targetUserGain = curUserGain;
    smUserGain.snap(curUserGain);
    curPitch = clampf(params.pitch, 0.25f, 4.0f);
    targetPitch = curPitch;
    smPitch.snap(curPitch);
    lpf.reset();
    setLpf(params.lpfCutoffHz, /*snap=*/true);
    stopping = false;
    fadeOutRemaining = 0;
    fadeOutTotal = 0;
    fadeStartEnv = 1.0f;
    fadeEnv = 1.0f;
    liveControlled = true;
    tracePending = false;
    traceEmittedAudible = false;
    traceEmittedSilence = false;
    maxObservedPostGainPeak = 0.0f;
    maxObservedRawPeak = 0.0f;
    traceScheduledSample = 0u;
    stL = 0.0f;
    stR = 0.0f;

    updateSpatial(params.worldPos, listener, cullRadius, /*snap=*/true);

    for (int i = 0; i < kItdBuf; ++i) {
        itdRingL[i] = 0.0f;
        itdRingR[i] = 0.0f;
    }
    itdWrite = 0;
}

void RealtimeMixer::ActiveBufferVoice::renderRangeAdd(float* dryL, float* dryR,
                                                      float* sendL, float* sendR,
                                                      int startIdx, int endIdx,
                                                      float* outPeakAbs,
                                                      float* outRawPeakAbs) {
    if (!active) return;
    constexpr int kMask = kItdBuf - 1;
    float peakAbs = 0.0f;
    float rawPeakAbs = 0.0f;

    const bool simpleFast = !liveControlled && !loop && !stopping &&
                            smPitch.settled() && smPitch.target == 1.0f &&
                            smUserGain.settled() && smUserGain.target == 1.0f &&
                            smGainL.settled() && smGainR.settled() &&
                            smAlphaL.settled() && smAlphaR.settled() &&
                            smReverbSend.settled() &&
                            smDelayL.settled() && smDelayR.settled() &&
                            smLpfMix.settled() && smLpfMix.target == 0.0f;

    if (simpleFast) {
        const size_t totalEnd = monoSize + static_cast<size_t>(maxDelay);
        for (int i = startIdx; i < endIdx; ++i) {
            if (readPos >= totalEnd) {
                active = false;
                if (outPeakAbs) *outPeakAbs = peakAbs;
                if (outRawPeakAbs) *outRawPeakAbs = rawPeakAbs;
                return;
            }
            float raw = (readPos < monoSize) ? monoData[readPos] : 0.0f;
            if (outRawPeakAbs) {
                const float araw = (raw < 0.0f) ? -raw : raw;
                if (araw > rawPeakAbs) rawPeakAbs = araw;
            }
            ++readPos;
            readPosF = static_cast<double>(readPos);

            float x = pinna.process(raw);
            stL += (1.0f - alphaL) * (x - stL);
            stR += (1.0f - alphaR) * (x - stR);

            itdRingL[itdWrite] = stL * gainL;
            itdRingR[itdWrite] = stR * gainR;

            float vL = itdRingL[(itdWrite - delayL) & kMask];
            float vR = itdRingR[(itdWrite - delayR) & kMask];
            itdWrite = (itdWrite + 1) & kMask;

            if (outPeakAbs) {
                const float al = (vL < 0.0f) ? -vL : vL;
                const float ar = (vR < 0.0f) ? -vR : vR;
                if (al > peakAbs) peakAbs = al;
                if (ar > peakAbs) peakAbs = ar;
            }

            dryL[i] += vL;
            dryR[i] += vR;
            sendL[i] += vL * reverbSend;
            sendR[i] += vR * reverbSend;
        }

        if (outPeakAbs) *outPeakAbs = peakAbs;
        if (outRawPeakAbs) *outRawPeakAbs = rawPeakAbs;
        if (readPos >= totalEnd) {
            active = false;
        }
        return;
    }

    // Continuous cross-block C3 cascaded per-sample smoother + Cytomic TPT SVF LPF path:
    // eliminates 60 Hz block-boundary zipper distortion while staying 0-alloc and 0-libm.
    const float alpha      = smoothAlpha;
    const bool rampGainL   = !smGainL.settled();
    const bool rampGainR   = !smGainR.settled();
    const bool rampUserG   = !smUserGain.settled();
    const bool rampPitch   = !smPitch.settled();
    const bool rampAlphaL  = !smAlphaL.settled();
    const bool rampAlphaR  = !smAlphaR.settled();
    const bool rampRevSend = !smReverbSend.settled();
    const bool rampDelayL  = !smDelayL.settled();
    const bool rampDelayR  = !smDelayR.settled();
    const bool rampLpfG    = !smLpfG.settled();
    const bool rampLpfMix  = !smLpfMix.settled();
    const bool useLpf      = (smLpfMix.target > 0.0f) || rampLpfMix;

    const double loopStartD = static_cast<double>(loopStart);
    const double loopEndD   = static_cast<double>(loopEnd);
    const double loopLenD   = (loopEnd > loopStart) ? static_cast<double>(loopEnd - loopStart) : 1.0;
    const double totalEndD  = static_cast<double>(monoSize + static_cast<size_t>(std::max(maxDelay, 30)));

    for (int i = startIdx; i < endIdx; ++i) {
        if (stopping && fadeOutRemaining <= 0) {
            active = false;
            if (outPeakAbs) *outPeakAbs = peakAbs;
            if (outRawPeakAbs) *outRawPeakAbs = rawPeakAbs;
            return;
        }
        if (!loop && readPosF >= totalEndD) {
            active = false;
            if (outPeakAbs) *outPeakAbs = peakAbs;
            if (outRawPeakAbs) *outRawPeakAbs = rawPeakAbs;
            return;
        }

        gainL       = rampGainL   ? smGainL.step(alpha)      : smGainL.target;
        gainR       = rampGainR   ? smGainR.step(alpha)      : smGainR.target;
        curUserGain = rampUserG   ? smUserGain.step(alpha)   : smUserGain.target;
        curPitch    = rampPitch   ? smPitch.step(alpha)      : smPitch.target;
        alphaL      = rampAlphaL  ? smAlphaL.step(alpha)     : smAlphaL.target;
        alphaR      = rampAlphaR  ? smAlphaR.step(alpha)     : smAlphaR.target;
        reverbSend  = rampRevSend ? smReverbSend.step(alpha) : smReverbSend.target;
        curDelayL   = rampDelayL  ? smDelayL.step(alpha)     : smDelayL.target;
        curDelayR   = rampDelayR  ? smDelayR.step(alpha)     : smDelayR.target;

        float raw = 0.0f;
        if (monoData && monoSize > 0u) {
            if (loop && readPosF >= loopEndD) {
                const double wraps = detFloorD((readPosF - loopStartD) / loopLenD);
                readPosF -= wraps * loopLenD;
                if (readPosF < loopStartD) readPosF = loopStartD;
                if (readPosF >= loopEndD)  readPosF = loopStartD;
            }
            const double floorPos = detFloorD(readPosF);
            const size_t idx0 = static_cast<size_t>(floorPos);
            const float frac = static_cast<float>(readPosF - floorPos);
            if (idx0 < monoSize) {
                const float s0 = monoData[idx0];
                size_t idx1 = idx0 + 1u;
                float s1 = 0.0f;
                if (loop && idx1 >= loopEnd) {
                    idx1 = loopStart;
                    s1 = (idx1 < monoSize) ? monoData[idx1] : 0.0f;
                } else if (idx1 < monoSize) {
                    s1 = monoData[idx1];
                }
                raw = s0 + (s1 - s0) * frac;
            }
        }
        if (outRawPeakAbs) {
            const float araw = (raw < 0.0f) ? -raw : raw;
            if (araw > rawPeakAbs) rawPeakAbs = araw;
        }
        readPosF += static_cast<double>(curPitch);
        readPos = static_cast<size_t>(detFloorD(readPosF));

        if (stopping) {
            fadeEnv = fadeStartEnv * (static_cast<float>(fadeOutRemaining) / static_cast<float>(fadeOutTotal));
            --fadeOutRemaining;
        }

        const float envGain = curUserGain * fadeEnv;
        float xIn = raw * envGain;
        if (useLpf) {
            const float g   = rampLpfG   ? smLpfG.step(alpha)   : smLpfG.target;
            const float mix = rampLpfMix ? smLpfMix.step(alpha) : smLpfMix.target;
            const float lp  = lpf.process(xIn, g);
            xIn = xIn + mix * (lp - xIn);
        }
        float x = pinna.process(xIn);
        stL += (1.0f - alphaL) * (x - stL);
        stR += (1.0f - alphaR) * (x - stR);

        itdRingL[itdWrite] = stL * gainL;
        itdRingR[itdWrite] = stR * gainR;

        const float clL = clampf(curDelayL, 0.0f, 30.0f);
        const int dL0 = static_cast<int>(detFloorF(clL));
        const float fL = clL - static_cast<float>(dL0);
        const float vL = itdRingL[(itdWrite - dL0) & kMask] * (1.0f - fL) +
                         itdRingL[(itdWrite - dL0 - 1) & kMask] * fL;

        const float clR = clampf(curDelayR, 0.0f, 30.0f);
        const int dR0 = static_cast<int>(detFloorF(clR));
        const float fR = clR - static_cast<float>(dR0);
        const float vR = itdRingR[(itdWrite - dR0) & kMask] * (1.0f - fR) +
                         itdRingR[(itdWrite - dR0 - 1) & kMask] * fR;

        itdWrite = (itdWrite + 1) & kMask;

        if (outPeakAbs) {
            const float al = (vL < 0.0f) ? -vL : vL;
            const float ar = (vR < 0.0f) ? -vR : vR;
            if (al > peakAbs) peakAbs = al;
            if (ar > peakAbs) peakAbs = ar;
        }

        dryL[i] += vL;
        dryR[i] += vR;
        sendL[i] += vL * reverbSend;
        sendR[i] += vR * reverbSend;

        if (stopping && fadeOutRemaining <= 0) {
            active = false;
            break;
        }
    }

    if (rampGainL)   smGainL.snapIfSettled();
    if (rampGainR)   smGainR.snapIfSettled();
    if (rampUserG)   smUserGain.snapIfSettled();
    if (rampPitch)   smPitch.snapIfSettled();
    if (rampAlphaL)  smAlphaL.snapIfSettled();
    if (rampAlphaR)  smAlphaR.snapIfSettled();
    if (rampRevSend) smReverbSend.snapIfSettled();
    if (rampDelayL)  smDelayL.snapIfSettled();
    if (rampDelayR)  smDelayR.snapIfSettled();
    if (rampLpfG)    smLpfG.snapIfSettled();
    if (rampLpfMix)  smLpfMix.snapIfSettled();
    if (useLpf) {
        if (smLpfMix.settled() && smLpfMix.target == 0.0f) {
            lpf.reset();
        } else {
            lpf.flushDenormals();
        }
    }

    gainL       = smGainL.s4;
    gainR       = smGainR.s4;
    curUserGain = smUserGain.s4;
    curPitch    = smPitch.s4;
    alphaL      = smAlphaL.s4;
    alphaR      = smAlphaR.s4;
    reverbSend  = smReverbSend.s4;
    curDelayL   = smDelayL.s4;
    curDelayR   = smDelayR.s4;

    if (outPeakAbs) *outPeakAbs = peakAbs;
    if (outRawPeakAbs) *outRawPeakAbs = rawPeakAbs;
    if (!loop && readPosF >= totalEndD) {
        active = false;
    }
}

// --- RealtimeMixer ---

RealtimeMixer::RealtimeMixer(uint64_t seed, uint64_t epochSample)
    : music_(seed) {
    // Precompute ITU-R BS.1770-4 4x polyphase windowed-sinc FIR kernel (12 taps x 4 phases)
    constexpr int half = kTpTaps / 2;
    for (int p = 0; p < 4; ++p) {
        double frac = static_cast<double>(p) * 0.25;
        double sum = 0.0;
        for (int k = 0; k < kTpTaps; ++k) {
            double x = static_cast<double>(k - half + 1) - frac;
            double sinc = (std::abs(x) < 1e-12) ? 1.0 : detSinD(kPi * x) / (kPi * x);
            double w = 0.54 - 0.46 * detCosD(kTwoPi * (static_cast<double>(k) + 0.5) / static_cast<double>(kTpTaps));
            double v = sinc * w;
            tpKernel_[p][k] = static_cast<float>(v);
            sum += v;
        }
        for (int k = 0; k < kTpTaps; ++k) {
            tpKernel_[p][k] = static_cast<float>(tpKernel_[p][k] / sum);
        }
    }

    reset(seed, epochSample);
}

void RealtimeMixer::reset(uint64_t seed, uint64_t epochSample) {
    seed_ = seed;
    epochSample_ = epochSample;
    cursorSample_ = epochSample;
    nextSeqId_ = 1;
    music_.reset(seed);

    resetBufferPool(true);
    pendingCount_ = 0;
    voiceCmdWrite_.store(0u, std::memory_order_release);
    voiceCmdRead_.store(0u, std::memory_order_release);
    listenerDirty_ = false;
    for (int v = 0; v < kMaxActiveBufferVoices; ++v) {
        auto& av = activeBufVoices_[static_cast<size_t>(v)];
        uint32_t nextGen = av.generation + 1u;
        if (nextGen == 0u) nextGen = 1u;
        av.active = false;
        av.generation = nextGen;
        av.monoData = nullptr;
        av.monoSize = 0;
        av.readPos = 0;
        av.readPosF = 0.0;
        av.bufferSlot = -1;
        av.bufferGen = 0;
        av.loop = false;
        av.stopping = false;
        av.liveControlled = false;
        av.tracePending = false;
        av.traceEmittedAudible = false;
        av.traceEmittedSilence = false;
        av.maxObservedPostGainPeak = 0.0f;
        av.maxObservedRawPeak = 0.0f;
        voiceActiveAtomic_[static_cast<size_t>(v)].store(0u, std::memory_order_release);
        voiceGenAtomic_[static_cast<size_t>(v)].store(nextGen, std::memory_order_release);
    }
    for (int v = 0; v < kMaxRealtimeVoices; ++v) {
        uint32_t nextGen = voices_[v].generation + 1u;
        if (nextGen == 0u) nextGen = 1u;
        voices_[v].active = false;
        voices_[v].generation = nextGen;
        voices_[v].stopping = false;
        voices_[v].liveControlled = false;
        voices_[v].tracePending = false;
        voices_[v].traceEmittedAudible = false;
        voices_[v].traceEmittedSilence = false;
        voices_[v].maxObservedPostGainPeak = 0.0f;
        voices_[v].maxObservedRawPeak = 0.0f;
        const size_t globalSlot = static_cast<size_t>(kMaxActiveBufferVoices + v);
        voiceActiveAtomic_[globalSlot].store(0u, std::memory_order_release);
        voiceGenAtomic_[globalSlot].store(nextGen, std::memory_order_release);
    }
    nextVoiceSlot_ = 0;
    lastBlockCauseEventId_ = 0;
    lastBlockTick_ = 0;
    lastBlockCueId_ = 0;
    lastBlockMixRmsDbfs_ = -120.0f;
    if (trace_) trace_->reset();

    uiBusGain_ = 1.0f;
    ambientBusGain_ = 1.0f;
    duckGain_ = 1.0f;
    duckHoldCounter_ = 0;
    pendingVoiceDuck_ = false;
    autoPeakDuckEnabled_ = false;
    roomPositionPolicy_ = RoomPositionPolicy::ExplicitRoomGeometry;
    dcPrevIn_[0] = dcPrevIn_[1] = 0.0f;
    dcPrevOut_[0] = dcPrevOut_[1] = 0.0f;

    // Default neutral medium-hall parametric acoustic room (~1.25 s Eyring-Sabine RT60)
    ae::acoustics::RoomAcousticsParams defaultRoom{};
    defaultRoom.dims_m[0]           = 14.0f;
    defaultRoom.dims_m[1]           = 6.5f;
    defaultRoom.dims_m[2]           = 18.0f;
    defaultRoom.absorption_3band[0] = 0.14f;
    defaultRoom.absorption_3band[1] = 0.18f;
    defaultRoom.absorption_3band[2] = 0.28f;
    defaultRoom.air_damp            = 0.0012f;
    defaultRoom.outdoor_openness_01 = 0.0f;
    roomAcoustics_.reset(defaultRoom);

    std::memset(tpHist_, 0, sizeof(tpHist_));
    std::memset(limDelayL_, 0, sizeof(limDelayL_));
    std::memset(limDelayR_, 0, sizeof(limDelayR_));
    limMonoHead_ = 0;
    limMonoTail_ = 0;
    limSampleCounter_ = 0;
    limWrite_ = 0;
    limEnv_ = 1.0f;

    stats_ = MixerBenchStats{};
}

void RealtimeMixer::resetBufferPool(bool releaseMemory) {
    for (int32_t i = 0; i < kMaxBufferSlots; ++i) {
        auto& slot = bufPool_[static_cast<size_t>(i)];
        if (releaseMemory) {
            std::vector<float>().swap(slot.samples);
        } else {
            slot.samples.clear();
        }
        slot.generation = 1u;
        slot.inUse = false;
        slot.nextFree = (i + 1 < kMaxBufferSlots) ? (i + 1) : -1;
    }
    bufPoolFreeHead_ = 0;
    bufPoolLiveSlots_ = 0;
    if (releaseMemory) {
        bufPoolAllocatedBytes_ = 0;
    }
}

int32_t RealtimeMixer::acquireBufferSlot(const float* monoData, size_t monoFrames, uint32_t& outGen) {
    if (bufPoolFreeHead_ < 0 || bufPoolFreeHead_ >= kMaxBufferSlots) {
        return -1;
    }
    const int32_t idx = bufPoolFreeHead_;
    BufferSlot& slot = bufPool_[static_cast<size_t>(idx)];
    bufPoolFreeHead_ = slot.nextFree;
    slot.nextFree = -1;
    slot.inUse = true;

    const size_t prevCapBytes = slot.samples.capacity() * sizeof(float);
    slot.samples.assign(monoData, monoData + monoFrames);
    const size_t newCapBytes = slot.samples.capacity() * sizeof(float);
    if (newCapBytes > prevCapBytes) {
        bufPoolAllocatedBytes_ += (newCapBytes - prevCapBytes);
        ++stats_.bufferPoolAllocations;
    } else if (prevCapBytes > 0u) {
        ++stats_.bufferPoolReuses;
    }

    ++bufPoolLiveSlots_;
    if (bufPoolLiveSlots_ > stats_.bufferPoolPeakLiveSlots) {
        stats_.bufferPoolPeakLiveSlots = bufPoolLiveSlots_;
    }
    if (bufPoolAllocatedBytes_ > stats_.bufferPoolPeakBytes) {
        stats_.bufferPoolPeakBytes = bufPoolAllocatedBytes_;
    }

    outGen = slot.generation;
    return idx;
}

int32_t RealtimeMixer::acquireBufferSlot(const std::vector<float>& mono, uint32_t& outGen) {
    return acquireBufferSlot(mono.data(), mono.size(), outGen);
}

void RealtimeMixer::releaseBufferSlot(int32_t slotIdx, uint32_t gen) noexcept {
    if (slotIdx < 0 || slotIdx >= kMaxBufferSlots) return;
    BufferSlot& slot = bufPool_[static_cast<size_t>(slotIdx)];
    if (!slot.inUse || slot.generation != gen) return;
    slot.inUse = false;
    ++slot.generation;
    if (slot.generation == 0u) slot.generation = 1u;
    slot.nextFree = bufPoolFreeHead_;
    bufPoolFreeHead_ = slotIdx;
    if (bufPoolLiveSlots_ > 0u) --bufPoolLiveSlots_;
    ++stats_.bufferPoolReclaims;
}

void RealtimeMixer::setTraceEnabled(bool enabled) {
    if (enabled) {
        if (!ownedTrace_) {
            ownedTrace_ = std::make_unique<AudioTraceRing>();
        }
        trace_ = ownedTrace_.get();
    } else {
        trace_ = nullptr;
        ownedTrace_.reset();
    }
}

void RealtimeMixer::setTraceRing(AudioTraceRing* externalRing) noexcept {
    ownedTrace_.reset();
    trace_ = externalRing;
}

WhySilentReport RealtimeMixer::queryWhySilent(const WhySilentQuery& q) const noexcept {
    WhySilentReport rep{};
    if (trace_ != nullptr) {
        rep = trace_->queryWhySilent(q);
    } else {
        rep.query_tick  = q.has_tick ? q.tick : 0u;
        rep.query_cause = q.has_cause_event_id ? q.cause_event_id : 0u;
        rep.query_cue   = q.has_cue_id ? q.cue_id : 0u;
        rep.stage       = AudioTraceStage::EMIT;
        rep.reason      = AudioSilenceReason::NO_EVENT_EMITTED;
        rep.entry.tick           = rep.query_tick;
        rep.entry.cause_event_id = rep.query_cause;
        rep.entry.cue_id         = rep.query_cue;
        rep.entry.stage          = AudioTraceStage::EMIT;
        rep.entry.reason         = AudioSilenceReason::NO_EVENT_EMITTED;
    }

    if (!rep.matched || rep.reason == AudioSilenceReason::NO_EVENT_EMITTED) {
        for (size_t i = 0u; i < pendingCount_; ++i) {
            const auto& pe = pendingQueue_[i];
            if (q.has_cause_event_id && pe.causeEventId != q.cause_event_id) continue;
            if (q.has_cue_id && pe.cueId != q.cue_id) continue;
            if (q.has_tick && pe.sourceTick != q.tick) continue;
            if (pe.startSample >= cursorSample_) {
                AudioTraceEntry fe{};
                fe.tick             = pe.sourceTick;
                fe.cause_event_id   = pe.causeEventId;
                fe.cue_id           = pe.cueId;
                fe.scheduled_sample = pe.startSample;
                fe.cursor_sample    = cursorSample_;
                fe.pending_count    = static_cast<uint32_t>(pendingCount_);
                fe.queue_limit      = static_cast<uint32_t>(kMaxScheduledEvents);
                fe.gain             = pe.eventGain;
                fe.bus_gain         = sfxGain_;
                fe.master_gain      = masterGain_;
                fe.cull_radius_m    = cullRadius_;
                fe.stage            = AudioTraceStage::SCHEDULE;
                fe.reason           = AudioSilenceReason::STALE_OR_FUTURE_TICK;
                fe.is_future        = 1u;
                rep.matched         = true;
                rep.audible         = false;
                rep.stage           = AudioTraceStage::SCHEDULE;
                rep.reason          = AudioSilenceReason::STALE_OR_FUTURE_TICK;
                rep.entry           = fe;
                rep.matched_count   = 1u;
                return rep;
            }
        }
    }
    return rep;
}

bool RealtimeMixer::setBusGainLinear(uint32_t busId, float lin) noexcept {
    if (busId >= kMaxAudioBuses || !std::isfinite(lin) || lin < 0.0f) return false;
    switch (busId) {
        case kAudioBusMusic:   musicGain_      = lin; return true;
        case kAudioBusSfx:     sfxGain_        = lin; return true;
        case kAudioBusUi:      uiBusGain_      = lin; return true;
        case kAudioBusAmbient: ambientBusGain_ = lin; return true;
    }
    return false;
}

float RealtimeMixer::busGainLinear(uint32_t busId) const noexcept {
    switch (busId) {
        case kAudioBusMusic:   return musicGain_;
        case kAudioBusSfx:     return sfxGain_;
        case kAudioBusUi:      return uiBusGain_;
        case kAudioBusAmbient: return ambientBusGain_;
    }
    return 0.0f;
}

bool RealtimeMixer::trySetDefaultSpatialParams(const VoiceSpatialParams& params) noexcept {
    if (!params.isValid()) return false;
    defaultSpatialParams_ = params;
    return true;
}

void RealtimeMixer::setDefaultSpatialParams(const VoiceSpatialParams& params) noexcept {
    if (!trySetDefaultSpatialParams(params)) return;
}

void RealtimeMixer::setDefaultSmoothingTimeMs(float smoothingMs) noexcept {
    if (!std::isfinite(smoothingMs)) return;
    defaultSmoothingTimeMs_ = clampf(smoothingMs, 0.0f, 200.0f);
}

VoiceStartParams RealtimeMixer::makeVoiceStartParams() const noexcept {
    VoiceStartParams p{};
    p.panLaw          = defaultSpatialParams_.panLaw;
    p.distanceLaw     = defaultSpatialParams_.distanceLaw;
    p.refDistance     = defaultSpatialParams_.refDistance;
    p.maxDistance     = defaultSpatialParams_.maxDistance;
    p.rolloff         = defaultSpatialParams_.rolloff;
    p.smoothingTimeMs = defaultSmoothingTimeMs_;
    return p;
}

void RealtimeMixer::triggerRealtimeVoice(const SfxParams& p, const Vec3& worldPos, bool triggerDuck,
                                         uint64_t causeEventId, uint32_t cueId, uint64_t sourceTick) {
    (void)start_realtime_voice(p, worldPos, triggerDuck, causeEventId, cueId, sourceTick, 1.0f);
}

VoiceHandle RealtimeMixer::start_realtime_voice(const SfxParams& p, const Vec3& worldPos, bool triggerDuck,
                                                uint64_t causeEventId, uint32_t cueId,
                                                uint64_t sourceTick, float gain) {
    if (!validateSfxParams(p) ||
        !std::isfinite(worldPos.x) || !std::isfinite(worldPos.y) || !std::isfinite(worldPos.z) ||
        !std::isfinite(gain) || gain < 0.0f) {
        ++stats_.rejectedInvalidEvents;
        return VoiceHandle{};
    }

    int slot = nextVoiceSlot_ % kMaxRealtimeVoices;
    ++nextVoiceSlot_;

    const uint64_t effCause = (causeEventId != 0u) ? causeEventId : p.eventId;
    const uint64_t effTick  = (sourceTick != 0u)
        ? sourceTick
        : ((cursorSample_ >= epochSample_) ? ((cursorSample_ - epochSample_) / static_cast<uint64_t>(kPerTick)) : 0u);

    const bool wasActive = voices_[slot].active;
    if (trace_ != nullptr && wasActive) {
        uint32_t liveCount = 0u;
        for (int v = 0; v < kMaxRealtimeVoices; ++v) {
            if (voices_[v].active) ++liveCount;
        }
        AudioTraceEntry te{};
        te.tick             = voices_[slot].sourceTick;
        te.cause_event_id   = voices_[slot].causeEventId;
        te.cue_id           = voices_[slot].cueId;
        te.scheduled_sample = cursorSample_;
        te.cursor_sample    = cursorSample_;
        te.stealer_id       = effCause;
        te.stealer_gain     = (p.velocity <= 0.0f) ? 0.0f : (0.28f * clampf(p.velocity, 0.1f, 1.0f));
        te.gain             = voices_[slot].gain;
        te.bus_gain         = sfxGain_;
        te.master_gain      = masterGain_;
        te.active_voices    = liveCount;
        te.voice_limit      = static_cast<uint32_t>(kMaxRealtimeVoices);
        te.distance_m       = voices_[slot].rawDistance;
        te.cull_radius_m    = cullRadius_;
        te.distance_atten   = voices_[slot].distanceAtten;
        te.stage            = AudioTraceStage::VOICE_ALLOC;
        te.reason           = AudioSilenceReason::VOICE_STOLEN;
        trace_->record(te);
    }

    if (wasActive) {
        uint32_t nextGen = voices_[slot].generation + 1u;
        if (nextGen == 0u) nextGen = 1u;
        voices_[slot].generation = nextGen;
    }
    const uint32_t gen = (voices_[slot].generation == 0u) ? 1u : voices_[slot].generation;
    voices_[slot].generation = gen;

    voices_[slot].spatialParams = defaultSpatialParams_;
    voices_[slot].smoothAlpha   = computeSmoothAlpha(defaultSmoothingTimeMs_);
    voices_[slot].trigger(p, worldPos, listener_.pos, listener_.fwd, listener_.right);
    if (gain != 1.0f) {
        voices_[slot].setUserGain(std::isfinite(gain) ? gain : 1.0f, /*snap=*/true);
        voices_[slot].liveControlled = true;
    }
    voices_[slot].causeEventId = effCause;
    voices_[slot].cueId        = cueId;
    voices_[slot].sourceTick   = effTick;
    voices_[slot].tracePending = (trace_ != nullptr);

    if (cullRadius_ > 0.0f && voices_[slot].rawDistance > cullRadius_) {
        voices_[slot].gainL = 0.0f;
        voices_[slot].gainR = 0.0f;
        voices_[slot].targetGainL = 0.0f;
        voices_[slot].targetGainR = 0.0f;
        voices_[slot].smGainL.snap(0.0f);
        voices_[slot].smGainR.snap(0.0f);
    }

    const size_t globalSlot = static_cast<size_t>(kMaxActiveBufferVoices + slot);
    voiceGenAtomic_[globalSlot].store(gen, std::memory_order_release);
    voiceActiveAtomic_[globalSlot].store(1u, std::memory_order_release);

    if (triggerDuck && voices_[slot].gain > 0.0f && voices_[slot].curUserGain > 0.0f &&
        (voices_[slot].gainL > 0.0f || voices_[slot].gainR > 0.0f)) {
        pendingVoiceDuck_ = true;
    }
    return VoiceHandle{static_cast<uint32_t>(globalSlot), gen};
}

VoiceHandle RealtimeMixer::start_buffer_voice(const std::vector<float>& mono,
                                              const VoiceStartParams& params,
                                              ScheduleStatus* outStatus) {
    return start_buffer_voice(mono.data(), mono.size(), params, outStatus);
}

VoiceHandle RealtimeMixer::start_buffer_voice(const float* monoData, size_t monoFrames,
                                              const VoiceStartParams& params,
                                              ScheduleStatus* outStatus) {
    auto fail = [&](ScheduleStatus st) -> VoiceHandle {
        if (outStatus) *outStatus = st;
        return VoiceHandle{};
    };

    if (!monoData || monoFrames == 0u) {
        ++stats_.rejectedInvalidEvents;
        return fail(ScheduleStatus::RejectedEmpty);
    }
    if (static_cast<uint64_t>(monoFrames) > maxEventDurationSamples_) {
        ++stats_.rejectedTooLongEvents;
        return fail(ScheduleStatus::RejectedTooLong);
    }
    if (!std::isfinite(params.worldPos.x) || !std::isfinite(params.worldPos.y) ||
        !std::isfinite(params.worldPos.z) || !std::isfinite(params.gain) ||
        !std::isfinite(params.pitch) || !std::isfinite(params.reverbSend) ||
        !std::isfinite(params.lpfCutoffHz) || !std::isfinite(params.refDistance) ||
        !std::isfinite(params.maxDistance) || !std::isfinite(params.rolloff) ||
        !std::isfinite(params.smoothingTimeMs) ||
        params.gain < 0.0f || params.pitch <= 0.0f || params.reverbSend < 0.0f ||
        params.lpfCutoffHz <= 0.0f || params.smoothingTimeMs < 0.0f) {
        ++stats_.rejectedInvalidEvents;
        return fail(ScheduleStatus::RejectedNonFinite);
    }
    if (!params.useMixerSpatialDefaults) {
        VoiceSpatialParams checkSp{};
        checkSp.panLaw      = params.panLaw;
        checkSp.distanceLaw = params.distanceLaw;
        checkSp.refDistance = params.refDistance;
        checkSp.maxDistance = params.maxDistance;
        checkSp.rolloff     = params.rolloff;
        if (!checkSp.isValid()) {
            ++stats_.rejectedInvalidEvents;
            return fail(ScheduleStatus::RejectedNonFinite);
        }
    }
    if (params.loopEnd > monoFrames) {
        ++stats_.rejectedInvalidEvents;
        return fail(ScheduleStatus::RejectedNonFinite);
    }
    const size_t effLoopEnd = (params.loopEnd == 0u) ? monoFrames : params.loopEnd;
    if (params.loopStart >= effLoopEnd) {
        ++stats_.rejectedInvalidEvents;
        return fail(ScheduleStatus::RejectedNonFinite);
    }
    for (size_t i = 0u; i < monoFrames; ++i) {
        if (!std::isfinite(monoData[i])) {
            ++stats_.rejectedInvalidEvents;
            return fail(ScheduleStatus::RejectedNonFinite);
        }
    }

    int freeSlot = -1;
    for (int v = 0; v < kMaxActiveBufferVoices; ++v) {
        if (!activeBufVoices_[static_cast<size_t>(v)].active) {
            freeSlot = v;
            break;
        }
    }
    if (freeSlot < 0) {
        ++stats_.droppedVoiceOverflowEvents;
        if (trace_ != nullptr) {
            AudioTraceEntry te{};
            te.tick             = params.sourceTick;
            te.cause_event_id   = params.causeEventId;
            te.cue_id           = params.cueId;
            te.scheduled_sample = cursorSample_;
            te.cursor_sample    = cursorSample_;
            te.active_voices    = static_cast<uint32_t>(kMaxActiveBufferVoices);
            te.voice_limit      = static_cast<uint32_t>(kMaxActiveBufferVoices);
            te.gain             = params.gain;
            te.bus_gain         = sfxGain_;
            te.master_gain      = masterGain_;
            te.distance_m       = length3(params.worldPos - listener_.pos);
            te.cull_radius_m    = cullRadius_;
            te.stage            = AudioTraceStage::VOICE_ALLOC;
            te.reason           = AudioSilenceReason::POLYPHONY_CAP;
            trace_->record(te);
        }
        return fail(ScheduleStatus::RejectedQueueFull);
    }

    uint32_t bufGen = 0u;
    const int32_t bufSlot = acquireBufferSlot(monoData, monoFrames, bufGen);
    if (bufSlot < 0) {
        ++stats_.rejectedQueueFullEvents;
        return fail(ScheduleStatus::RejectedQueueFull);
    }

    const auto& stored = bufPool_[static_cast<size_t>(bufSlot)].samples;
    auto& av = activeBufVoices_[static_cast<size_t>(freeSlot)];
    if (av.generation == 0u) av.generation = 1u;
    const uint32_t gen = av.generation;

    av.startLive(stored.data(), stored.size(), bufSlot, bufGen, params, listener_, cullRadius_,
                 defaultSpatialParams_);
    av.tracePending = (trace_ != nullptr);

    voiceGenAtomic_[static_cast<size_t>(freeSlot)].store(gen, std::memory_order_release);
    voiceActiveAtomic_[static_cast<size_t>(freeSlot)].store(1u, std::memory_order_release);

    ++stats_.eventsTriggered;
    if (params.triggerDuck && params.gain > 0.0f && (av.gainL > 0.0f || av.gainR > 0.0f)) {
        pendingVoiceDuck_ = true;
    }
    if (outStatus) *outStatus = ScheduleStatus::Ok;
    return VoiceHandle{static_cast<uint32_t>(freeSlot), gen};
}

bool RealtimeMixer::is_voice_active(VoiceHandle h) const noexcept {
    if (!h.valid() || h.slot >= static_cast<uint32_t>(kTotalVoiceSlots)) return false;
    const uint8_t act = voiceActiveAtomic_[h.slot].load(std::memory_order_acquire);
    if (act == 0u) return false;
    return voiceGenAtomic_[h.slot].load(std::memory_order_acquire) == h.generation;
}

bool RealtimeMixer::enqueueVoiceCmd(const VoiceCmd& cmd) noexcept {
    if (!is_voice_active(cmd.handle)) return false;
    constexpr uint32_t kMask = static_cast<uint32_t>(kVoiceCmdQueueCap - 1u);
    const uint32_t w = voiceCmdWrite_.load(std::memory_order_relaxed);
    const uint32_t r = voiceCmdRead_.load(std::memory_order_acquire);
    if (static_cast<uint32_t>(w - r) >= static_cast<uint32_t>(kVoiceCmdQueueCap - 1u)) {
        return false;
    }
    voiceCmdQueue_[w & kMask] = cmd;
    voiceCmdWrite_.store(w + 1u, std::memory_order_release);
    return true;
}

bool RealtimeMixer::set_voice_position(VoiceHandle h, const Vec3& pos_m) noexcept {
    if (!std::isfinite(pos_m.x) || !std::isfinite(pos_m.y) || !std::isfinite(pos_m.z)) {
        return false;
    }
    VoiceCmd cmd{};
    cmd.kind   = VoiceCmdKind::SetPosition;
    cmd.handle = h;
    cmd.a      = pos_m.x;
    cmd.b      = pos_m.y;
    cmd.c      = pos_m.z;
    return enqueueVoiceCmd(cmd);
}

bool RealtimeMixer::set_voice_gain(VoiceHandle h, float gain) noexcept {
    if (!std::isfinite(gain) || gain < 0.0f) return false;
    VoiceCmd cmd{};
    cmd.kind   = VoiceCmdKind::SetGain;
    cmd.handle = h;
    cmd.a      = gain;
    return enqueueVoiceCmd(cmd);
}

bool RealtimeMixer::set_voice_pitch(VoiceHandle h, float pitch_ratio) noexcept {
    if (!std::isfinite(pitch_ratio) || pitch_ratio <= 0.0f) return false;
    VoiceCmd cmd{};
    cmd.kind   = VoiceCmdKind::SetPitch;
    cmd.handle = h;
    cmd.a      = pitch_ratio;
    return enqueueVoiceCmd(cmd);
}

bool RealtimeMixer::set_voice_lpf(VoiceHandle h, float cutoff_hz) noexcept {
    if (!std::isfinite(cutoff_hz) || cutoff_hz <= 0.0f) return false;
    VoiceCmd cmd{};
    cmd.kind   = VoiceCmdKind::SetLpf;
    cmd.handle = h;
    cmd.a      = cutoff_hz;
    return enqueueVoiceCmd(cmd);
}

bool RealtimeMixer::set_voice_reverb_send(VoiceHandle h, float reverb_send) noexcept {
    if (!std::isfinite(reverb_send) || reverb_send < 0.0f) return false;
    VoiceCmd cmd{};
    cmd.kind   = VoiceCmdKind::SetReverbSend;
    cmd.handle = h;
    cmd.a      = reverb_send;
    return enqueueVoiceCmd(cmd);
}

bool RealtimeMixer::set_voice_spatial_params(VoiceHandle h, const VoiceSpatialParams& params) noexcept {
    if (!params.isValid()) {
        return false;
    }
    VoiceCmd cmd{};
    cmd.kind   = VoiceCmdKind::SetSpatialParams;
    cmd.u0     = static_cast<uint8_t>(params.panLaw);
    cmd.u1     = static_cast<uint8_t>(params.distanceLaw);
    cmd.handle = h;
    cmd.a      = params.refDistance;
    cmd.b      = params.maxDistance;
    cmd.c      = params.rolloff;
    return enqueueVoiceCmd(cmd);
}

bool RealtimeMixer::set_voice_smoothing_ms(VoiceHandle h, float smoothing_ms) noexcept {
    if (!std::isfinite(smoothing_ms) || smoothing_ms < 0.0f) return false;
    VoiceCmd cmd{};
    cmd.kind   = VoiceCmdKind::SetSmoothingMs;
    cmd.handle = h;
    cmd.a      = smoothing_ms;
    return enqueueVoiceCmd(cmd);
}

bool RealtimeMixer::stop_voice(VoiceHandle h, float fade_out_sec) noexcept {
    if (!std::isfinite(fade_out_sec) || fade_out_sec < 0.0f) return false;
    VoiceCmd cmd{};
    cmd.kind   = VoiceCmdKind::Stop;
    cmd.handle = h;
    cmd.a      = fade_out_sec;
    return enqueueVoiceCmd(cmd);
}

void RealtimeMixer::releaseBufferVoiceSlot(int v) noexcept {
    auto& av = activeBufVoices_[static_cast<size_t>(v)];
    av.active = false;
    releaseBufferSlot(av.bufferSlot, av.bufferGen);
    av.bufferSlot = -1;
    av.bufferGen = 0u;
    av.monoData = nullptr;
    av.monoSize = 0u;
    av.loop = false;
    av.stopping = false;
    av.liveControlled = false;
    uint32_t nextGen = av.generation + 1u;
    if (nextGen == 0u) nextGen = 1u;
    av.generation = nextGen;
    voiceActiveAtomic_[static_cast<size_t>(v)].store(0u, std::memory_order_release);
    voiceGenAtomic_[static_cast<size_t>(v)].store(nextGen, std::memory_order_release);
}

void RealtimeMixer::releaseModalVoiceSlot(int v) noexcept {
    auto& mv = voices_[v];
    mv.active = false;
    mv.stopping = false;
    mv.liveControlled = false;
    uint32_t nextGen = mv.generation + 1u;
    if (nextGen == 0u) nextGen = 1u;
    mv.generation = nextGen;
    const size_t globalSlot = static_cast<size_t>(kMaxActiveBufferVoices + v);
    voiceActiveAtomic_[globalSlot].store(0u, std::memory_order_release);
    voiceGenAtomic_[globalSlot].store(nextGen, std::memory_order_release);
}

void RealtimeMixer::syncRoomAcousticsForSource(const Vec3& worldPos) noexcept {
    ae::acoustics::RoomAcousticsParams rp = roomAcoustics_.params();
    const float cx = rp.dims_m[0] * 0.5f;
    const float cy = clampf(listener_.pos.y, 0.15f * rp.dims_m[1], 0.85f * rp.dims_m[1]);
    const float cz = rp.dims_m[2] * 0.5f;
    const Vec3 rel = worldPos - listener_.pos;
    rp.listener_pos_m[0] = cx;
    rp.listener_pos_m[1] = cy;
    rp.listener_pos_m[2] = cz;
    rp.listener_fwd[0]   = listener_.fwd.x;
    rp.listener_fwd[1]   = listener_.fwd.y;
    rp.listener_fwd[2]   = listener_.fwd.z;
    rp.listener_right[0] = listener_.right.x;
    rp.listener_right[1] = listener_.right.y;
    rp.listener_right[2] = listener_.right.z;
    rp.source_pos_m[0]   = cx + rel.x;
    rp.source_pos_m[1]   = cy + rel.y;
    rp.source_pos_m[2]   = cz + rel.z;
    roomAcoustics_.setRoom(rp, /*immediate=*/false);
}

void RealtimeMixer::drainVoiceCommands() noexcept {
    constexpr uint32_t kMask = static_cast<uint32_t>(kVoiceCmdQueueCap - 1u);
    uint32_t r = voiceCmdRead_.load(std::memory_order_relaxed);
    const uint32_t w = voiceCmdWrite_.load(std::memory_order_acquire);

    bool hadPosUpdate = false;
    Vec3 lastMovedPos{};

    while (r != w) {
        const VoiceCmd cmd = voiceCmdQueue_[r & kMask];
        ++r;

        if (!cmd.handle.valid() || cmd.handle.slot >= static_cast<uint32_t>(kTotalVoiceSlots)) {
            continue;
        }
        if (cmd.handle.slot < static_cast<uint32_t>(kMaxActiveBufferVoices)) {
            const int v = static_cast<int>(cmd.handle.slot);
            auto& av = activeBufVoices_[static_cast<size_t>(v)];
            if (!av.active || av.generation != cmd.handle.generation) continue;
            switch (cmd.kind) {
                case VoiceCmdKind::SetPosition:
                    av.updateSpatial(Vec3{cmd.a, cmd.b, cmd.c}, listener_, cullRadius_, /*snap=*/false);
                    lastMovedPos = Vec3{cmd.a, cmd.b, cmd.c};
                    hadPosUpdate = true;
                    break;
                case VoiceCmdKind::SetGain:
                    av.setUserGain(cmd.a, /*snap=*/false);
                    break;
                case VoiceCmdKind::SetPitch:
                    av.setPitch(cmd.a, /*snap=*/false);
                    break;
                case VoiceCmdKind::SetLpf:
                    av.setLpf(cmd.a, /*snap=*/false);
                    break;
                case VoiceCmdKind::SetReverbSend:
                    av.setReverbSend(cmd.a, /*snap=*/false);
                    break;
                case VoiceCmdKind::SetSpatialParams: {
                    VoiceSpatialParams sp{};
                    sp.panLaw      = static_cast<PanLaw>(cmd.u0);
                    sp.distanceLaw = static_cast<DistanceLaw>(cmd.u1);
                    sp.refDistance = cmd.a;
                    sp.maxDistance = cmd.b;
                    sp.rolloff     = cmd.c;
                    av.setSpatialParams(sp, listener_, cullRadius_, /*snap=*/false);
                    break;
                }
                case VoiceCmdKind::SetSmoothingMs:
                    av.setSmoothingTimeMs(cmd.a);
                    break;
                case VoiceCmdKind::Stop:
                    av.requestStop(cmd.a);
                    if (!av.active) {
                        releaseBufferVoiceSlot(v);
                    }
                    break;
            }
        } else {
            const int v = static_cast<int>(cmd.handle.slot) - kMaxActiveBufferVoices;
            auto& mv = voices_[v];
            if (!mv.active || mv.generation != cmd.handle.generation) continue;
            switch (cmd.kind) {
                case VoiceCmdKind::SetPosition:
                    mv.updateSpatial(Vec3{cmd.a, cmd.b, cmd.c}, listener_.pos, listener_.fwd, listener_.right,
                                     cullRadius_, /*snap=*/false);
                    lastMovedPos = Vec3{cmd.a, cmd.b, cmd.c};
                    hadPosUpdate = true;
                    break;
                case VoiceCmdKind::SetGain:
                    mv.setUserGain(cmd.a, /*snap=*/false);
                    break;
                case VoiceCmdKind::SetPitch:
                    mv.setPitch(cmd.a);
                    break;
                case VoiceCmdKind::SetLpf:
                    mv.setLpf(cmd.a, /*snap=*/false);
                    break;
                case VoiceCmdKind::SetReverbSend:
                    mv.setReverbSend(cmd.a, /*snap=*/false);
                    break;
                case VoiceCmdKind::SetSpatialParams: {
                    VoiceSpatialParams sp{};
                    sp.panLaw      = static_cast<PanLaw>(cmd.u0);
                    sp.distanceLaw = static_cast<DistanceLaw>(cmd.u1);
                    sp.refDistance = cmd.a;
                    sp.maxDistance = cmd.b;
                    sp.rolloff     = cmd.c;
                    mv.setSpatialParams(sp, listener_.pos, listener_.fwd, listener_.right,
                                        cullRadius_, /*snap=*/false);
                    break;
                }
                case VoiceCmdKind::SetSmoothingMs:
                    mv.setSmoothingTimeMs(cmd.a);
                    break;
                case VoiceCmdKind::Stop:
                    mv.requestStop(cmd.a);
                    if (!mv.active) {
                        releaseModalVoiceSlot(v);
                    }
                    break;
            }
        }
    }
    voiceCmdRead_.store(r, std::memory_order_release);

    if (listenerDirty_) {
        listenerDirty_ = false;
        for (int v = 0; v < kMaxActiveBufferVoices; ++v) {
            auto& av = activeBufVoices_[static_cast<size_t>(v)];
            if (av.active && av.isSpatial) {
                av.updateSpatial(av.worldPos, listener_, cullRadius_, /*snap=*/false);
                if (!hadPosUpdate) {
                    lastMovedPos = av.worldPos;
                    hadPosUpdate = true;
                }
            }
        }
        for (int v = 0; v < kMaxRealtimeVoices; ++v) {
            auto& mv = voices_[v];
            if (mv.active) {
                mv.updateSpatial(mv.worldPos, listener_.pos, listener_.fwd, listener_.right,
                                 cullRadius_, /*snap=*/false);
                if (!hadPosUpdate) {
                    lastMovedPos = mv.worldPos;
                    hadPosUpdate = true;
                }
            }
        }
    }

    if (hadPosUpdate && roomPositionPolicy_ == RoomPositionPolicy::FollowLastMovedVoice) {
        syncRoomAcousticsForSource(lastMovedPos);
    }
}

ScheduleStatus RealtimeMixer::scheduleSfxBufferAt(uint64_t absSample, const std::vector<float>& mono,
                                                  const Vec3& worldPos, float reverbSend, bool triggerDuck,
                                                  uint64_t causeEventId, uint32_t cueId,
                                                  float eventGain, uint64_t sourceTick) {
    return scheduleSfxBufferAtEx(absSample, mono, worldPos, reverbSend, triggerDuck,
                                 causeEventId, cueId, eventGain, sourceTick,
                                 kAudioBusSfx, 1.0f, 0.0f, 0u, true);
}

ScheduleStatus RealtimeMixer::scheduleSfxBufferAtEx(uint64_t absSample, const std::vector<float>& mono,
                                                    const Vec3& worldPos, float reverbSend, bool triggerDuck,
                                                    uint64_t causeEventId, uint32_t cueId,
                                                    float eventGain, uint64_t sourceTick,
                                                    uint32_t busId, float pitch, float pan,
                                                    uint32_t flags, bool isSpatial) {
    const uint64_t effTick = (sourceTick != 0u)
        ? sourceTick
        : ((absSample >= epochSample_) ? ((absSample - epochSample_) / static_cast<uint64_t>(kPerTick)) : 0u);

    auto recordScheduleReject = [&](AudioSilenceReason reason, ScheduleStatus st) {
        if (trace_ == nullptr) return;
        AudioTraceEntry te{};
        te.tick             = effTick;
        te.cause_event_id   = causeEventId;
        te.cue_id           = cueId;
        te.scheduled_sample = absSample;
        te.cursor_sample    = cursorSample_;
        te.pending_count    = static_cast<uint32_t>(pendingCount_);
        te.queue_limit      = static_cast<uint32_t>(kMaxScheduledEvents);
        te.gain             = std::isfinite(eventGain) ? eventGain : 0.0f;
        te.bus_gain         = busGainLinear(busId);
        te.master_gain      = masterGain_;
        te.distance_m       = (std::isfinite(worldPos.x) && std::isfinite(worldPos.y) && std::isfinite(worldPos.z))
                                  ? length3(worldPos - listener_.pos)
                                  : 0.0f;
        te.cull_radius_m    = cullRadius_;
        te.stage            = AudioTraceStage::SCHEDULE;
        te.reason           = reason;
        te.is_future        = 0u;
        te.schedule_status  = static_cast<uint8_t>(st);
        trace_->record(te);
    };

    if (mono.empty()) {
        ++stats_.rejectedInvalidEvents;
        recordScheduleReject(AudioSilenceReason::INVALID_AUDIO_EVENT, ScheduleStatus::RejectedEmpty);
        return ScheduleStatus::RejectedEmpty;
    }
    if (!std::isfinite(worldPos.x) || !std::isfinite(worldPos.y) || !std::isfinite(worldPos.z) ||
        !std::isfinite(reverbSend) || reverbSend < 0.0f ||
        !std::isfinite(eventGain) || eventGain < 0.0f ||
        !std::isfinite(pitch) || pitch <= 0.0f ||
        !std::isfinite(pan) || pan < -1.0f || pan > 1.0f ||
        busId >= kMaxAudioBuses ||
        (flags & ~kAudioEventSupportedFlagsMask) != 0u) {
        ++stats_.rejectedInvalidEvents;
        recordScheduleReject(AudioSilenceReason::INVALID_AUDIO_EVENT, ScheduleStatus::RejectedNonFinite);
        return ScheduleStatus::RejectedNonFinite;
    }
    if (absSample < cursorSample_) {
        ++stats_.rejectedPastEvents;
        recordScheduleReject(AudioSilenceReason::STALE_OR_FUTURE_TICK, ScheduleStatus::RejectedPastTimestamp);
        return ScheduleStatus::RejectedPastTimestamp;
    }
    if (static_cast<uint64_t>(mono.size()) > maxEventDurationSamples_) {
        ++stats_.rejectedTooLongEvents;
        recordScheduleReject(AudioSilenceReason::INVALID_AUDIO_EVENT, ScheduleStatus::RejectedTooLong);
        return ScheduleStatus::RejectedTooLong;
    }
    if (pendingCount_ >= static_cast<size_t>(kMaxScheduledEvents)) {
        ++stats_.rejectedQueueFullEvents;
        recordScheduleReject(AudioSilenceReason::EVENT_QUEUE_OVERFLOW, ScheduleStatus::RejectedQueueFull);
        return ScheduleStatus::RejectedQueueFull;
    }
    for (float s : mono) {
        if (!std::isfinite(s)) {
            ++stats_.rejectedInvalidEvents;
            recordScheduleReject(AudioSilenceReason::INVALID_AUDIO_EVENT, ScheduleStatus::RejectedNonFinite);
            return ScheduleStatus::RejectedNonFinite;
        }
    }

    uint32_t slotGen = 0u;
    const int32_t slotIdx = acquireBufferSlot(mono, slotGen);
    if (slotIdx < 0) {
        ++stats_.rejectedQueueFullEvents;
        recordScheduleReject(AudioSilenceReason::EVENT_QUEUE_OVERFLOW, ScheduleStatus::RejectedQueueFull);
        return ScheduleStatus::RejectedQueueFull;
    }
    const auto& stored = bufPool_[static_cast<size_t>(slotIdx)].samples;

    PendingBufferEvent ev;
    ev.startSample = absSample;
    ev.seqId = nextSeqId_++;
    ev.causeEventId = causeEventId;
    ev.sourceTick = effTick;
    ev.cueId = cueId;
    ev.busId = busId;
    ev.flags = flags;
    ev.eventGain = eventGain;
    ev.pitch = clampf(pitch, 0.25f, 4.0f);
    ev.pan = pan;
    ev.isSpatial = isSpatial;
    ev.monoData = stored.data();
    ev.monoSize = stored.size();
    ev.bufferSlot = slotIdx;
    ev.bufferGen = slotGen;
    ev.worldPos = worldPos;
    ev.reverbSend = clampf(reverbSend, 0.0f, 2.0f);
    ev.triggerDuck = triggerDuck && ((flags & kAudioEventFlagNoDuck) == 0u);

    // Maintain deterministic ascending order by (startSample, seqId) inside fixed-capacity array
    size_t ins = pendingCount_;
    while (ins > 0) {
        const auto& prev = pendingQueue_[ins - 1];
        bool prevGreater = (prev.startSample > ev.startSample) ||
                           (prev.startSample == ev.startSample && prev.seqId > ev.seqId);
        if (!prevGreater) break;
        pendingQueue_[ins] = prev;
        --ins;
    }
    pendingQueue_[ins] = ev;
    ++pendingCount_;
    ++stats_.scheduledEventsAccepted;
    return ScheduleStatus::Ok;
}

void RealtimeMixer::processReverbBlock(const float* inL, const float* inR, float* wetL, float* wetR) {
    roomAcoustics_.processBlock(inL, inR, wetL, wetR, kBlock);
}

float RealtimeMixer::detectTruePeak4x(float x, int ch) {
    float* h = tpHist_[ch];
    for (int k = kTpTaps - 1; k > 0; --k) h[k] = h[k - 1];
    h[0] = x;

    float peak = std::abs(x);
    for (int p = 1; p < 4; ++p) {
        const float* ker = tpKernel_[p];
        float acc = 0.0f;
        for (int k = 0; k < kTpTaps; ++k) acc += h[k] * ker[k];
        peak = std::max(peak, std::abs(acc));
    }
    return peak;
}

void RealtimeMixer::processLimiterBlock(float* ioL, float* ioR) {
    constexpr float kDcR = 0.9987f; // ~10 Hz HPF @ 48 kHz
    constexpr float kReleaseCoeff = 1.0f / (0.085f * kSampleRate);
    constexpr float kAttackCoeff = 1.0f / (0.0020f * kSampleRate);

    for (int i = 0; i < kBlock; ++i) {
        float xL = ioL[i];
        float xR = ioR[i];
        float yL = xL - dcPrevIn_[0] + kDcR * dcPrevOut_[0];
        float yR = xR - dcPrevIn_[1] + kDcR * dcPrevOut_[1];
        dcPrevIn_[0] = xL; dcPrevOut_[0] = yL;
        dcPrevIn_[1] = xR; dcPrevOut_[1] = yR;

        float tpL = detectTruePeak4x(yL, 0);
        float tpR = detectTruePeak4x(yR, 1);
        float tp = std::max(tpL, tpR);
        float neededGain = (tp > limCeilingLin_) ? (limCeilingLin_ / tp) : 1.0f;

        int readIdx = limWrite_;
        float delayedL = limDelayL_[readIdx];
        float delayedR = limDelayR_[readIdx];

        limDelayL_[limWrite_] = yL;
        limDelayR_[limWrite_] = yR;
        limWrite_ = (limWrite_ + 1) % kLimiterLookahead;

        constexpr int kMask = kMonoDequeCap - 1;
        uint64_t idxNow = limSampleCounter_++;
        while (limMonoTail_ != limMonoHead_ &&
               limMonoVal_[(limMonoTail_ - 1) & kMask] >= neededGain) {
            limMonoTail_ = (limMonoTail_ - 1) & kMask;
        }
        limMonoIdx_[limMonoTail_] = idxNow;
        limMonoVal_[limMonoTail_] = neededGain;
        limMonoTail_ = (limMonoTail_ + 1) & kMask;

        while (limMonoHead_ != limMonoTail_ &&
               idxNow >= static_cast<uint64_t>(kLimiterLookahead) &&
               limMonoIdx_[limMonoHead_] <= idxNow - static_cast<uint64_t>(kLimiterLookahead)) {
            limMonoHead_ = (limMonoHead_ + 1) & kMask;
        }

        float minWinGain = (limMonoHead_ != limMonoTail_) ? limMonoVal_[limMonoHead_] : 1.0f;

        if (minWinGain < limEnv_) {
            limEnv_ = std::max(minWinGain, limEnv_ - (limEnv_ - minWinGain) * (kAttackCoeff * 18.0f + 0.08f));
            if (minWinGain < limEnv_) limEnv_ = minWinGain;
        } else {
            limEnv_ = std::min(1.0f, limEnv_ + (minWinGain - limEnv_) * kReleaseCoeff);
        }

        float outL = delayedL * limEnv_;
        float outR = delayedR * limEnv_;

        outL = clampf(outL, -limCeilingLin_, limCeilingLin_);
        outR = clampf(outR, -limCeilingLin_, limCeilingLin_);

        ioL[i] = outL;
        ioR[i] = outR;

        float limDb = static_cast<float>(linToDb(limEnv_));
        if (limDb < stats_.minLimiterGainDb) stats_.minLimiterGainDb = limDb;
    }
}

void RealtimeMixer::renderBlock(float* outL, float* outR,
                                const float* externalPreLimiterL,
                                const float* externalPreLimiterR) {
    // 0. Clear per-block causal attribution at block start (no stale carryover across silent blocks)
    lastBlockCauseEventId_ = 0;
    lastBlockTick_         = 0;
    lastBlockCueId_        = 0;

    // Drain lock-free SPSC live voice position/gain/pitch/stop commands (zero alloc!)
    drainVoiceCommands();

    // 1. Render Procedural Adaptive Music (zero alloc!)
    if (musicEnabled_) {
        music_.renderBlock(blkMusicL_, blkMusicR_, blkMusicSendL_, blkMusicSendR_, kBlock);
    } else {
        std::memset(blkMusicL_, 0, sizeof(blkMusicL_));
        std::memset(blkMusicR_, 0, sizeof(blkMusicR_));
        std::memset(blkMusicSendL_, 0, sizeof(blkMusicSendL_));
        std::memset(blkMusicSendR_, 0, sizeof(blkMusicSendR_));
    }

    std::memset(blkSfxDryL_, 0, sizeof(blkSfxDryL_));
    std::memset(blkSfxDryR_, 0, sizeof(blkSfxDryR_));
    std::memset(blkSfxSendL_, 0, sizeof(blkSfxSendL_));
    std::memset(blkSfxSendR_, 0, sizeof(blkSfxSendR_));
    std::memset(blkAuxDryL_, 0, sizeof(blkAuxDryL_));
    std::memset(blkAuxDryR_, 0, sizeof(blkAuxDryR_));
    std::memset(blkAuxSendL_, 0, sizeof(blkAuxSendL_));
    std::memset(blkAuxSendR_, 0, sizeof(blkAuxSendR_));

    bool blockHasDuckTrigger = pendingVoiceDuck_;
    pendingVoiceDuck_ = false;

    const uint64_t blockStart = cursorSample_;
    const uint64_t blockEnd = blockStart + static_cast<uint64_t>(kBlock);

    // Fixed stack staging for opt-in Why-Silent entries (0 heap allocs; untouched when trace_ == nullptr).
    constexpr size_t kMaxBlockTraces = static_cast<size_t>(kMaxActiveBufferVoices + kMaxRealtimeVoices);
    AudioTraceEntry blockTraces[kMaxBlockTraces];
    size_t blockTraceCount = 0u;

    auto renderBufferVoiceIntoBus = [&](ActiveBufferVoice& av, int startIdx, int endIdx,
                                        float* outPeak, float* outRawPeak) {
        if (av.busId == kAudioBusSfx) {
            av.renderRangeAdd(blkSfxDryL_, blkSfxDryR_, blkSfxSendL_, blkSfxSendR_,
                              startIdx, endIdx, outPeak, outRawPeak);
        } else {
            float tmpDryL[kBlock]{};
            float tmpDryR[kBlock]{};
            float tmpSendL[kBlock]{};
            float tmpSendR[kBlock]{};
            av.renderRangeAdd(tmpDryL, tmpDryR, tmpSendL, tmpSendR,
                              startIdx, endIdx, outPeak, outRawPeak);
            const float bg = busGainLinear(av.busId);
            for (int i = startIdx; i < endIdx; ++i) {
                blkAuxDryL_[i]  += tmpDryL[i] * bg;
                blkAuxDryR_[i]  += tmpDryR[i] * bg;
                blkAuxSendL_[i] += tmpSendL[i] * bg;
                blkAuxSendR_[i] += tmpSendR[i] * bg;
            }
        }
    };

    auto evaluateBufferVoiceTrace = [&](ActiveBufferVoice& av, float livePeak, float rawPeak,
                                        uint64_t schedSample) {
        if (trace_ == nullptr || !av.tracePending) return;
        const float bg = busGainLinear(av.busId);
        const float effPeak = livePeak * bg * masterGain_;
        if (effPeak > av.maxObservedPostGainPeak) av.maxObservedPostGainPeak = effPeak;
        if (rawPeak > av.maxObservedRawPeak) av.maxObservedRawPeak = rawPeak;

        auto pushEntry = [&](AudioTraceStage stage, AudioSilenceReason reason, float peakLin) {
            if (blockTraceCount >= kMaxBlockTraces) return;
            uint32_t liveBufs = 0u;
            for (int k = 0; k < kMaxActiveBufferVoices; ++k) {
                if (activeBufVoices_[k].active) ++liveBufs;
            }
            AudioTraceEntry te{};
            te.tick             = av.sourceTick;
            te.cause_event_id   = av.causeEventId;
            te.cue_id           = av.cueId;
            te.scheduled_sample = schedSample;
            te.cursor_sample    = blockStart;
            te.gain             = av.liveControlled ? av.targetUserGain : av.eventGain;
            te.bus_gain         = bg;
            te.master_gain      = masterGain_;
            te.distance_m       = av.rawDistance;
            te.cull_radius_m    = cullRadius_;
            te.distance_atten   = av.distanceAtten;
            te.voice_peak_dbfs  = static_cast<float>(linToDb(static_cast<double>(peakLin)));
            te.active_voices    = liveBufs;
            te.voice_limit      = static_cast<uint32_t>(kMaxActiveBufferVoices);
            te.stage            = stage;
            te.reason           = reason;
            blockTraces[blockTraceCount++] = te;
        };

        if (!av.traceEmittedAudible && effPeak >= AudioTraceRing::kSilenceFloorLin) {
            av.traceEmittedAudible = true;
            pushEntry(AudioTraceStage::MIX_LIMITER, AudioSilenceReason::AUDIBLE, effPeak);
            return;
        }
        if (!av.traceEmittedAudible && !av.traceEmittedSilence) {
            const float reqGain = av.liveControlled ? av.targetUserGain : av.eventGain;
            if (reqGain <= 0.0f || bg <= 1e-6f || masterGain_ <= 1e-6f) {
                av.traceEmittedSilence = true;
                pushEntry(AudioTraceStage::GAIN_SPATIAL, AudioSilenceReason::ZERO_GAIN_OR_MUTED, effPeak);
            } else if (av.isSpatial && cullRadius_ > 0.0f && av.rawDistance > cullRadius_) {
                av.traceEmittedSilence = true;
                pushEntry(AudioTraceStage::GAIN_SPATIAL, AudioSilenceReason::DISTANCE_ATTENUATED_ZERO, effPeak);
            } else if (rawPeak > 1e-9f && effPeak < AudioTraceRing::kSilenceFloorLin) {
                av.traceEmittedSilence = true;
                pushEntry(AudioTraceStage::GAIN_SPATIAL, AudioSilenceReason::DISTANCE_ATTENUATED_ZERO, effPeak);
            } else if (!av.active) {
                av.traceEmittedSilence = true;
                const AudioSilenceReason finReason = (av.maxObservedRawPeak <= 1e-9f)
                    ? AudioSilenceReason::ZERO_GAIN_OR_MUTED
                    : AudioSilenceReason::DISTANCE_ATTENUATED_ZERO;
                pushEntry(AudioTraceStage::GAIN_SPATIAL, finReason, av.maxObservedPostGainPeak);
            }
        }
    };

    // 2. Render already-active streaming SFX buffer voices over [0, kBlock) (zero alloc/free!)
    for (int v = 0; v < kMaxActiveBufferVoices; ++v) {
        if (activeBufVoices_[v].active) {
            auto& av = activeBufVoices_[v];
            if (av.causeEventId != 0u) {
                lastBlockCauseEventId_ = av.causeEventId;
                lastBlockTick_         = av.sourceTick;
                lastBlockCueId_        = av.cueId;
            }
            float livePeak = 0.0f;
            float rawPeak  = 0.0f;
            const bool wantTrace = (trace_ != nullptr && av.tracePending);
            renderBufferVoiceIntoBus(av, 0, kBlock,
                                     wantTrace ? &livePeak : nullptr,
                                     wantTrace ? &rawPeak : nullptr);
            if (wantTrace) {
                evaluateBufferVoiceTrace(av, livePeak, rawPeak,
                                         av.traceScheduledSample != 0u ? av.traceScheduledSample : blockStart);
            }
            if (!av.active) {
                releaseBufferVoiceSlot(v);
            }
        }
    }

    // 3. P0-08: Trigger scheduled 64-bit timestamp events falling in [cursorSample_, cursorSample_ + kBlock)

    size_t consumed = 0;
    while (consumed < pendingCount_ && pendingQueue_[consumed].startSample < blockEnd) {
        const auto& ev = pendingQueue_[consumed];
        ++consumed;

        int offsetInBlock = (ev.startSample >= blockStart)
                                ? static_cast<int>(ev.startSample - blockStart)
                                : 0;

        int freeSlot = -1;
        for (int v = 0; v < kMaxActiveBufferVoices; ++v) {
            if (!activeBufVoices_[v].active) {
                freeSlot = v;
                break;
            }
        }
        if (freeSlot < 0) {
            if (trace_ != nullptr) {
                uint64_t winnerId = 0u;
                float winnerGain = -1.0f;
                for (int v = 0; v < kMaxActiveBufferVoices; ++v) {
                    const float g = std::max(activeBufVoices_[v].gainL, activeBufVoices_[v].gainR);
                    if (g > winnerGain) {
                        winnerGain = g;
                        winnerId   = activeBufVoices_[v].causeEventId;
                    }
                }
                AudioTraceEntry te{};
                te.tick             = ev.sourceTick;
                te.cause_event_id   = ev.causeEventId;
                te.cue_id           = ev.cueId;
                te.scheduled_sample = ev.startSample;
                te.cursor_sample    = blockStart;
                te.stealer_id       = winnerId;
                te.stealer_gain     = (winnerGain > 0.0f) ? winnerGain : 0.0f;
                te.active_voices    = static_cast<uint32_t>(kMaxActiveBufferVoices);
                te.voice_limit      = static_cast<uint32_t>(kMaxActiveBufferVoices);
                te.gain             = ev.eventGain;
                te.bus_gain         = busGainLinear(ev.busId);
                te.master_gain      = masterGain_;
                te.distance_m       = ev.isSpatial ? length3(ev.worldPos - listener_.pos) : 0.0f;
                te.cull_radius_m    = cullRadius_;
                te.stage            = AudioTraceStage::VOICE_ALLOC;
                te.reason           = AudioSilenceReason::POLYPHONY_CAP;
                trace_->record(te);
            }
            releaseBufferSlot(ev.bufferSlot, ev.bufferGen);
            ++stats_.droppedVoiceOverflowEvents;
            continue;
        }

        auto& av = activeBufVoices_[freeSlot];
        av.start(ev, listener_, cullRadius_, defaultSpatialParams_, defaultSmoothingTimeMs_);
        av.tracePending = (trace_ != nullptr);
        if (av.generation == 0u) av.generation = 1u;
        voiceGenAtomic_[static_cast<size_t>(freeSlot)].store(av.generation, std::memory_order_release);
        voiceActiveAtomic_[static_cast<size_t>(freeSlot)].store(1u, std::memory_order_release);

        if (ev.causeEventId != 0u) {
            lastBlockCauseEventId_ = ev.causeEventId;
            lastBlockTick_         = ev.sourceTick;
            lastBlockCueId_        = ev.cueId;
        }

        float voicePeak = 0.0f;
        float rawPeak   = 0.0f;
        renderBufferVoiceIntoBus(av, offsetInBlock, kBlock,
                                 (trace_ != nullptr) ? &voicePeak : nullptr,
                                 (trace_ != nullptr) ? &rawPeak : nullptr);

        if (trace_ != nullptr) {
            evaluateBufferVoiceTrace(av, voicePeak, rawPeak, ev.startSample);
        }

        if (!av.active) {
            releaseBufferVoiceSlot(freeSlot);
        }
        ++stats_.eventsTriggered;
        if (ev.triggerDuck && ev.eventGain > 0.0f && (ev.flags & kAudioEventFlagNoDuck) == 0u) {
            blockHasDuckTrigger = true;
        }
    }
    if (consumed > 0) {
        size_t remain = pendingCount_ - consumed;
        for (size_t i = 0; i < remain; ++i) {
            pendingQueue_[i] = pendingQueue_[i + consumed];
        }
        pendingCount_ = remain;
    }

    // 4. Render up to 32 simultaneous live 12-mode HRTF voices (zero alloc!)
    for (int v = 0; v < kMaxRealtimeVoices; ++v) {
        if (voices_[v].active) {
            auto& mv = voices_[v];
            if (mv.causeEventId != 0u) {
                lastBlockCauseEventId_ = mv.causeEventId;
                lastBlockTick_         = mv.sourceTick;
                lastBlockCueId_        = mv.cueId;
            }
            float rtPeak = 0.0f;
            const bool wantTrace = (trace_ != nullptr && mv.tracePending);
            mv.renderBlockAdd(blkSfxDryL_, blkSfxDryR_, blkSfxSendL_, blkSfxSendR_, kBlock,
                              wantTrace ? &rtPeak : nullptr);
            if (wantTrace) {
                const float effPeak = rtPeak * sfxGain_ * masterGain_;
                if (effPeak > mv.maxObservedPostGainPeak) mv.maxObservedPostGainPeak = effPeak;

                auto pushModalTrace = [&](AudioTraceStage stage, AudioSilenceReason reason, float peakLin) {
                    if (blockTraceCount >= kMaxBlockTraces) return;
                    uint32_t liveRt = 0u;
                    for (int k = 0; k < kMaxRealtimeVoices; ++k) {
                        if (voices_[k].active) ++liveRt;
                    }
                    AudioTraceEntry te{};
                    te.tick             = mv.sourceTick;
                    te.cause_event_id   = mv.causeEventId;
                    te.cue_id           = mv.cueId;
                    te.scheduled_sample = blockStart;
                    te.cursor_sample    = blockStart;
                    te.gain             = mv.requestedGain;
                    te.bus_gain         = sfxGain_;
                    te.master_gain      = masterGain_;
                    te.distance_m       = mv.rawDistance;
                    te.cull_radius_m    = cullRadius_;
                    te.distance_atten   = mv.distanceAtten;
                    te.voice_peak_dbfs  = static_cast<float>(linToDb(static_cast<double>(peakLin)));
                    te.active_voices    = liveRt;
                    te.voice_limit      = static_cast<uint32_t>(kMaxRealtimeVoices);
                    te.stage            = stage;
                    te.reason           = reason;
                    blockTraces[blockTraceCount++] = te;
                };

                if (!mv.traceEmittedAudible && effPeak >= AudioTraceRing::kSilenceFloorLin) {
                    mv.traceEmittedAudible = true;
                    pushModalTrace(AudioTraceStage::MIX_LIMITER, AudioSilenceReason::AUDIBLE, effPeak);
                } else if (!mv.traceEmittedAudible && !mv.traceEmittedSilence) {
                    if (mv.requestedGain <= 0.0f || mv.targetUserGain <= 0.0f ||
                        sfxGain_ <= 1e-6f || masterGain_ <= 1e-6f) {
                        mv.traceEmittedSilence = true;
                        pushModalTrace(AudioTraceStage::GAIN_SPATIAL, AudioSilenceReason::ZERO_GAIN_OR_MUTED, effPeak);
                    } else if ((cullRadius_ > 0.0f && mv.rawDistance > cullRadius_) ||
                               effPeak < AudioTraceRing::kSilenceFloorLin) {
                        mv.traceEmittedSilence = true;
                        pushModalTrace(AudioTraceStage::GAIN_SPATIAL, AudioSilenceReason::DISTANCE_ATTENUATED_ZERO, effPeak);
                    }
                }
            }
            if (!mv.active) {
                releaseModalVoiceSlot(v);
            }
        }
    }

    float sfxPeak = 0.0f;
    if (autoPeakDuckEnabled_) {
        for (int i = 0; i < kBlock; ++i) {
            const float dl = std::abs(blkSfxDryL_[i] * sfxGain_ + blkAuxDryL_[i]);
            const float dr = std::abs(blkSfxDryR_[i] * sfxGain_ + blkAuxDryR_[i]);
            sfxPeak = std::max(sfxPeak, std::max(dl, dr));
        }
    }
    if (blockHasDuckTrigger || (autoPeakDuckEnabled_ && sfxPeak > 0.30f)) {
        if (duckHoldCounter_ <= 0) ++stats_.sidechainDuckEvents;
        duckHoldCounter_ = static_cast<int>(0.12f * kSampleRate);
    }

    // 5. Shared Hybrid Partitioned FFT Convolution + Decorrelated FDN Hall Reverb
    float totalSendL[kBlock], totalSendR[kBlock];
    for (int i = 0; i < kBlock; ++i) {
        totalSendL[i] = blkMusicSendL_[i] * musicGain_ * duckGain_ + blkSfxSendL_[i] * sfxGain_ + blkAuxSendL_[i];
        totalSendR[i] = blkMusicSendR_[i] * musicGain_ * duckGain_ + blkSfxSendR_[i] * sfxGain_ + blkAuxSendR_[i];
    }
    processReverbBlock(totalSendL, totalSendR, blkWetL_, blkWetR_);

    // 6. Sum Music (with -3.5 dB sidechain ducking) + Dry SFX + Aux Bus + Wet Reverb -> Master Bus
    constexpr float kDuckAtk = 1.0f / (0.012f * kSampleRate);
    constexpr float kDuckRel = 1.0f / (0.280f * kSampleRate);

    for (int i = 0; i < kBlock; ++i) {
        if (duckHoldCounter_ > 0) {
            --duckHoldCounter_;
            duckGain_ += (duckTargetLin_ - duckGain_) * (kDuckAtk * 4.0f);
            if (duckGain_ < duckTargetLin_) duckGain_ = duckTargetLin_;
        } else {
            duckGain_ += (1.0f - duckGain_) * (kDuckRel * 3.0f);
            if (duckGain_ > 1.0f) duckGain_ = 1.0f;
        }
        float dDb = static_cast<float>(linToDb(duckGain_));
        if (dDb < stats_.minSidechainGainDb) stats_.minSidechainGainDb = dDb;

        float mL = blkMusicL_[i] * musicGain_ * duckGain_;
        float mR = blkMusicR_[i] * musicGain_ * duckGain_;
        float sL = blkSfxDryL_[i] * sfxGain_ + blkAuxDryL_[i];
        float sR = blkSfxDryR_[i] * sfxGain_ + blkAuxDryR_[i];
        float eL = (externalPreLimiterL && ae::core::is_finite_f32(externalPreLimiterL[i]))
                       ? externalPreLimiterL[i] : 0.0f;
        float eR = (externalPreLimiterR && ae::core::is_finite_f32(externalPreLimiterR[i]))
                       ? externalPreLimiterR[i] : 0.0f;

        outL[i] = (mL + sL + eL + blkWetL_[i] * 0.44f) * masterGain_;
        outR[i] = (mR + sR + eR + blkWetR_[i] * 0.44f) * masterGain_;
    }

    // Capture time-aligned master-bus RMS/peak for traces emitted in this block BEFORE the
    // 144-sample lookahead limiter delay shifts this block's audio into future output blocks.
    float preMixRmsDbfs  = -120.0f;
    float preMixPeakDbfs = -120.0f;
    if (trace_ != nullptr && blockTraceCount > 0u) {
        double preSumSq = 0.0;
        float prePeak = 0.0f;
        for (int i = 0; i < kBlock; ++i) {
            const float l = outL[i];
            const float r = outR[i];
            preSumSq += static_cast<double>(l) * l + static_cast<double>(r) * r;
            const float al = (l < 0.0f) ? -l : l;
            const float ar = (r < 0.0f) ? -r : r;
            if (al > prePeak) prePeak = al;
            if (ar > prePeak) prePeak = ar;
        }
        const double preRms = std::sqrt(preSumSq / static_cast<double>(kBlock * 2));
        preMixRmsDbfs  = static_cast<float>(linToDb(preRms));
        preMixPeakDbfs = static_cast<float>(linToDb(static_cast<double>(prePeak)));
    }

    // 7. DC Blocker + ITU-R BS.1770-4 4x True-Peak Lookahead Limiter (<= -1.5 dBTP, exact 144-sample latency)
    processLimiterBlock(outL, outR);

    if (trace_ != nullptr) {
        double sumSq = 0.0;
        for (int i = 0; i < kBlock; ++i) {
            const float l = outL[i];
            const float r = outR[i];
            sumSq += static_cast<double>(l) * l + static_cast<double>(r) * r;
        }
        const double postRms = std::sqrt(sumSq / static_cast<double>(kBlock * 2));
        lastBlockMixRmsDbfs_ = static_cast<float>(linToDb(postRms));
        for (size_t ti = 0u; ti < blockTraceCount; ++ti) {
            blockTraces[ti].mix_rms_dbfs        = preMixRmsDbfs;
            blockTraces[ti].mix_peak_dbfs       = preMixPeakDbfs;
            blockTraces[ti].min_limiter_gain_db = stats_.minLimiterGainDb;
            trace_->record(blockTraces[ti]);
        }
    }

    cursorSample_ += kBlock;
    ++stats_.blocksRendered;
}

} // namespace ae::audio
